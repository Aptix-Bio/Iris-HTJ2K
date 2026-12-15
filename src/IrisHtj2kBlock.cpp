/**
 * @file IrisHtj2kBlock.cpp
 * @brief The HT block decoder: one code block's cleanup pass (ITU-T T.814 clause 7.3) to reversible samples.
 *
 * RTM BlockDecode_01
 *
 * The cleanup segment holds three bitstreams: MagSgn read forward from its first byte, MEL read forward from
 * byte Lcup - Scup, and VLC read backward from byte Lcup - 2. The decode is two steps, as T.814 lays it out.
 * Step 1 walks the quads in pairs along each quad row: each quad's context picks its CxtVLC codeword (or,
 * where the context is 0, a MEL event says whether it has one), and each pair's U-VLC gives its quads' u.
 * Each quad's context depends on the quads decoded before it, so this step is serial by the standard's design.
 * Step 2 reads each significant sample's magnitude and sign from MagSgn, its bit count U_q - e_k found from
 * the exponent predictor kappa over the row above. Step 2 is a Highway kernel (magsgn_row), compiled for every
 * attainable target and chosen at run time: a lane a quad, a quad row a vector of quads at a time, each lane's
 * bits gathered from the destuffed MagSgn bitstream at its absolute bit position, and the row's top and bottom
 * samples stored interleaved. A block whose samples may hold more than VECTOR_COUNT_MAX MagSgn bits, past what a
 * lane's 32-bit gather reaches, is refused by name: 8-bit frames never hold one (decided 2026-12-14 by the
 * maintainer, one path for step 2).
 *
 * The method, its bit readers, its scratch layout and its tables follow OpenJPH's scalar decoder
 * (https://github.com/aous72/OpenJPH, src/core/coding/ojph_block_decoder32.cpp and ojph_block_common.cpp at
 * commit 27f647d8ef494a95cfa03669a7ef93821f59112d), ported under its BSD 2-Clause licence (CONTRIBUTING.md
 * rule 5; the notice is in IrisHtj2kVlcTables.hpp). Unlike it, every read is bounded by the segment, a block
 * with refinement passes is not decoded here, and the samples are written as two's complement integers
 * straight into the caller's plane.
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#ifndef HWY_COMPILE_ALL_ATTAINABLE
#define HWY_COMPILE_ALL_ATTAINABLE
#endif
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "IrisHtj2kBlock.cpp"
#include <hwy/foreach_target.h>   // must come before highway.h
#include <hwy/highway.h>

#include "IrisHtj2kBlock.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <string>

#include "IrisHtj2kVlcTables.hpp"

#ifndef IRIS_HTJ2K_BLOCK_ONCE
#define IRIS_HTJ2K_BLOCK_ONCE
namespace Iris::Htj2k::Detail {
/// The most MagSgn bits a sample's lane reads in the kernel: its count plus its position within a byte (up to 7)
/// must fit the 32 bits gathered at that byte.
constexpr std::uint32_t VECTOR_COUNT_MAX = 25;
/// What magsgn_row returns in place of the row's end bit: a U_q past the block's limit, or bits past MagSgn's end.
constexpr std::uint32_t ROW_REFUSED = 0xFFFFFFFFu, ROW_OVERRUN = 0xFFFFFFFEu;
/// The most lanes the kernel's vectors take (MagSgnTag caps them), AVX-512's 16 32-bit lanes: the step-1 scratch and
/// RowScratch are sized for them, so a wider vector (SVE allows up to 64 such lanes) runs capped.
constexpr std::size_t MAGSGN_LANES_MAX = 16;
/// A bit position's byte and its bit within that byte: a right shift by 3 and the low 3 bits.
constexpr int           BYTE_SHIFT = 3;
constexpr std::uint32_t BIT_IN_BYTE = 7;
/// A 32-bit lane's highest bit, LeadingZeroCount's complement: 31 - LZC(e) is e's highest set bit.
constexpr std::uint32_t LANE_TOP_BIT = 31;
/// T.814 7.3.7: the exponent predictor's E_max is at least 2, so E_max - 1 is at least 1.
constexpr std::uint32_t EMAX_MIN = 2;
/// T.814 7.3.8: a sample's magnitude is (v + 2) shifted, its MagSgn value biased by 2.
constexpr std::uint32_t MAGNITUDE_BIAS = 2;
/// T.814 7.3.6, the first quad row: a first prefix whose value passes this makes the second quad's u 1 plus one bit, and a
/// MEL event adds UVLC_MEL_BIAS to each quad's u.
constexpr std::uint32_t UVLC_LONG_PREFIX = 2, UVLC_MEL_BIAS = 2;
/// A quad is 2 x 2 samples, and step 1 keeps 2 entries a quad (its VLC entry and its u), so a pair of quads takes 4.
constexpr std::uint32_t QUAD_SIDE = 2, QUAD_PAIR_ENTRIES = 4;
/// The backward VLC reader takes a 32-bit word at a time, READ_WORD_BYTES bytes; the segment's last SCUP_BYTES bytes hold
/// Scup, so the VLC bytes start before them (T.814 7.1.4).
constexpr std::uint32_t READER_BITS = 32, SCUP_BYTES = 2;
constexpr std::int64_t  READ_WORD_BYTES = 4;
/// rho's bits of a quad's right samples (2 and 3) and of its bottom samples (1 and 3), cleared where they lie outside
/// the block, and its whole field.
constexpr std::uint32_t RHO_RIGHT = 0xCu << VLC_RHO_SHIFT, RHO_BOTTOM = 0xAu << VLC_RHO_SHIFT, RHO_ALL = 0xFu << VLC_RHO_SHIFT;
/// One quad row for magsgn_row. Each array it reads is readable, and each it writes writable, to `count` rounded up
/// to whole vectors of MAGSGN_LANES_MAX lanes, and the above arrays one entry before and after.
struct RowJob {
    const std::uint16_t* quads = nullptr;        ///< step 1's entry and u, two a quad
    std::uint32_t        count = 0, width = 0;   ///< quads in the row; the block's width
    bool                 first_row = false, second_row = false;
    std::uint32_t        u_limit = 0, below = 0, position = 0, position_limit = 0;
    const std::uint8_t*  magsgn = nullptr;       ///< destuffed, padded with 1s
    const std::uint32_t* above_left = nullptr;   ///< v of the row above's bottom-left samples, a quad each, from index -1
    const std::uint32_t* above_right = nullptr;  ///< and bottom-right
    std::uint32_t*       left_v = nullptr;       ///< this row's, for the next
    std::uint32_t*       right_v = nullptr;
    std::uint32_t*       entries = nullptr;      ///< scratch: each quad's entry, its samples outside the block cleared
    std::uint32_t*       u_q = nullptr;          ///< scratch
    std::uint32_t*       starts = nullptr;       ///< scratch: each quad's first MagSgn bit
    std::int32_t*        top = nullptr;          ///< the row's samples, two a quad
    std::int32_t*        bottom = nullptr;
};
} // namespace Iris::Htj2k::Detail
#endif

HWY_BEFORE_NAMESPACE();
namespace Iris {
namespace Htj2k {
namespace Detail {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;
/// The kernel's vectors: a lane a quad, 32 bits a lane, at most MAGSGN_LANES_MAX lanes.
using MagSgnTag = hn::CappedTag<std::uint32_t, MAGSGN_LANES_MAX>;
using MagSgnVec = hn::Vec<MagSgnTag>;

/// Sample n of every quad in the vector (0 top-left, 1 bottom-left, 2 top-right, 3 bottom-right): its value as the
/// reversible path reconstructs it, its v_n into `v_n`, and `at` moved past its bits. A function of its own, called
/// once a sample, since a vector of a scalable target (SVE) can be no array's element.
HWY_INLINE MagSgnVec magsgn_sample (MagSgnTag d, MagSgnVec entry, MagSgnVec u, int n, const std::uint32_t* words, std::uint32_t below,
                                    MagSgnVec& at, MagSgnVec& v_n)
{
    const hn::RebindToSigned<MagSgnTag> di;
    const auto zero = hn::Zero(d), one = hn::Set(d, 1u);
    const auto mask = hn::Sub(zero, hn::And(hn::ShiftRightSame(entry, VLC_RHO_SHIFT + n), one));
    const auto count = hn::And(hn::Sub(u, hn::And(hn::ShiftRightSame(entry, VLC_E_K_SHIFT + n), one)), mask);
    const auto word = hn::GatherOffset(d, words, hn::BitCast(di, hn::ShiftRight<BYTE_SHIFT>(at)));
    const auto bits = hn::Shr(word, hn::And(at, hn::Set(d, BIT_IN_BYTE)));
    const auto low = hn::And(bits, hn::Sub(hn::Shl(one, count), one));
    const auto e_1 = hn::And(hn::ShiftRightSame(entry, VLC_E_1_SHIFT + n), one);
    v_n = hn::And(hn::Or(hn::Or(low, hn::Shl(e_1, count)), one), mask);
    const auto plus_2 = hn::Add(v_n, hn::Set(d, MAGNITUDE_BIAS));
    const auto magnitude = below == 0 ? hn::ShiftRight<1>(plus_2) : hn::ShiftLeftSame(plus_2, static_cast<int>(below - 1));
    const auto negative = hn::Sub(zero, hn::And(bits, one));
    at = hn::Add(at, count);
    return hn::And(hn::Sub(hn::Xor(magnitude, negative), negative), mask);
}

/// Step 2 of one quad row (T.814 7.3.7 and 7.3.8), a lane a quad: U_q from each quad's u and the exponent
/// predictor over the row above, each quad's first bit from a running sum of their bit counts, then, sample by
/// sample, each lane's bits gathered at its position. Returns the row's end bit, ROW_REFUSED or ROW_OVERRUN.
std::uint32_t magsgn_row (const RowJob& job)   // not noexcept: HWY_EXPORT's table holds plain function types
{
    const MagSgnTag d;
    const hn::RebindToSigned<MagSgnTag> di;
    const hn::Rebind<std::uint16_t, MagSgnTag> d16;
    const auto lanes = static_cast<std::uint32_t>(hn::Lanes(d));
    const auto zero = hn::Zero(d), one = hn::Set(d, 1u);
    const auto lane = hn::Iota(d, 0u);
    const auto outside_down = hn::Set(d, job.second_row ? 0u : RHO_BOTTOM);
    // Pass A: each quad's entry (its samples outside the block cleared), U_q and bit count.
    for (std::uint32_t q = 0; q < job.count; q += lanes) {
        hn::Vec<decltype(d16)> entry16, u16;
        hn::LoadInterleaved2(d16, job.quads + 2 * std::size_t{q}, entry16, u16);
        const auto quad = hn::Add(lane, hn::Set(d, q));
        const auto valid = hn::Lt(quad, hn::Set(d, job.count));
        const auto decoded = hn::IfThenElseZero(valid, hn::PromoteTo(d, entry16));
        auto u = hn::IfThenElseZero(valid, hn::PromoteTo(d, u16));
        if (!job.first_row) {
            const auto emax = hn::Or(hn::Or(hn::LoadU(d, job.above_right + q - 1), hn::LoadU(d, job.above_left + q)),
                                     hn::Or(hn::LoadU(d, job.above_right + q), hn::Or(hn::LoadU(d, job.above_left + q + 1), hn::Set(d, EMAX_MIN))));
            const auto emax_less_1 = hn::Sub(hn::Set(d, LANE_TOP_BIT), hn::LeadingZeroCount(emax));   // 1 at least
            const auto rho = hn::And(decoded, hn::Set(d, RHO_ALL));
            const auto gamma = hn::Ne(hn::And(rho, hn::Sub(rho, hn::Set(d, 1u << VLC_RHO_SHIFT))), zero);   // two or more significant
            u = hn::Add(u, hn::IfThenElse(gamma, emax_less_1, one));
        }
        if (!hn::AllFalse(d, hn::And(hn::Gt(u, hn::Set(d, job.u_limit)), valid))) return ROW_REFUSED;
        // Only the samples inside the block are read, as the scalar path and the GPU stage read them.
        const auto right_outside = hn::Ge(hn::Add(hn::ShiftLeft<1>(quad), one), hn::Set(d, job.width));
        const auto entry = hn::AndNot(hn::Or(hn::IfThenElseZero(right_outside, hn::Set(d, RHO_RIGHT)), outside_down), decoded);
        auto total = zero;
        for (int n = 0; n < 4; ++n) {
            const auto significant = hn::And(hn::ShiftRightSame(entry, VLC_RHO_SHIFT + n), one);
            const auto e_k = hn::And(hn::ShiftRightSame(entry, VLC_E_K_SHIFT + n), one);
            total = hn::Add(total, hn::And(hn::Sub(u, e_k), hn::Sub(zero, significant)));
        }
        hn::StoreU(entry, d, job.entries + q);
        hn::StoreU(u, d, job.u_q + q);
        hn::StoreU(total, d, job.starts + q);
    }
    // Each quad's first bit: a running sum of the counts; the lanes past the row start at its end and read nothing.
    std::uint32_t position = job.position;
    const std::uint32_t rounded = (job.count + lanes - 1) / lanes * lanes;
    for (std::uint32_t q = 0; q < rounded; ++q) {
        const std::uint32_t count = q < job.count ? job.starts[q] : 0;
        job.starts[q] = position;
        position += count;
    }
    if (position > job.position_limit) return ROW_OVERRUN;
    // Pass B: sample n of every quad in the vector at once (0 top-left, 1 bottom-left, 2 top-right, 3 bottom-right).
    const auto* words = reinterpret_cast<const std::uint32_t*>(job.magsgn);
    for (std::uint32_t q = 0; q < job.count; q += lanes) {
        const auto entry = hn::LoadU(d, job.entries + q);
        const auto u = hn::LoadU(d, job.u_q + q);
        auto at = hn::LoadU(d, job.starts + q);
        auto v_top_left = zero, v_bottom_left = zero, v_top_right = zero, v_bottom_right = zero;
        const auto top_left = magsgn_sample(d, entry, u, 0, words, job.below, at, v_top_left);
        const auto bottom_left = magsgn_sample(d, entry, u, 1, words, job.below, at, v_bottom_left);
        const auto top_right = magsgn_sample(d, entry, u, 2, words, job.below, at, v_top_right);
        const auto bottom_right = magsgn_sample(d, entry, u, 3, words, job.below, at, v_bottom_right);
        hn::StoreInterleaved2(hn::BitCast(di, top_left), hn::BitCast(di, top_right), di, job.top + 2 * std::size_t{q});
        hn::StoreInterleaved2(hn::BitCast(di, bottom_left), hn::BitCast(di, bottom_right), di, job.bottom + 2 * std::size_t{q});
        hn::StoreU(v_bottom_left, d, job.left_v + q);
        hn::StoreU(v_bottom_right, d, job.right_v + q);
    }
    return position;
}

} // namespace HWY_NAMESPACE
} // namespace Detail
} // namespace Htj2k
} // namespace Iris
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace Iris {
namespace Htj2k {
namespace Detail {
HWY_EXPORT(magsgn_row);
namespace {

/// Scup's bits in the second-last byte as a mask (SCUP_LOW_BITS, IrisHtj2kBlock.hpp).
constexpr std::uint32_t SCUP_LOW_MASK = (1u << SCUP_LOW_BITS) - 1;

Result refuse (const std::string& why)
{
    return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT, "HT code block: " + why);
}

/// A CxtVLC table: indexed by a quad's context (T.814 7.3.5, 0 to 7) << VLC_CODEWORD_BITS | the next
/// VLC_CODEWORD_BITS bits of the VLC bitstream, which hold its codeword; each entry packed with the fields at
/// VLC_LENGTH_MASK and the VLC_*_SHIFT offsets, 0 for a codeword the table does not hold.
using VlcTable = std::array<std::uint16_t, VLC_TABLE_ENTRIES>;

template <std::size_t N>
VlcTable build_vlc (const Vlc::Codeword (&rows)[N]) noexcept
{
    VlcTable table {};
    for (const Vlc::Codeword& row : rows) {
        // Every VLC_CODEWORD_BITS-bit pattern whose low `length` bits are the codeword, read least significant bit first.
        for (std::uint32_t high = 0; high < (1u << (VLC_CODEWORD_BITS - row.length)); ++high) {
            const std::uint32_t index = (std::uint32_t{row.context} << VLC_CODEWORD_BITS) | (high << row.length) | row.bits;
            table[index] = static_cast<std::uint16_t>(row.length | (row.u_off << VLC_U_OFF_SHIFT) | (row.rho << VLC_RHO_SHIFT) |
                                                      (row.e_1 << VLC_E_1_SHIFT) | (row.e_k << VLC_E_K_SHIFT));
        }
    }
    return table;
}

/// A pair of quads' U-VLC (T.814 7.3.6): the prefix bits and suffix bits they take together, the first quad's
/// suffix bits, and each quad's u before its suffix. Indexed by mode << UVLC_INDEX_BITS | the next UVLC_INDEX_BITS
/// VLC bits, the mode being u_off of the first quad, plus 2 for the second's, plus 1 more where both send u and the
/// first quad row's MEL event is 1 (UVLC_MODES modes).
struct Uvlc {
    std::uint8_t prefix_bits, suffix_bits, first_suffix_bits, u0, u1;
};
using UvlcTable = std::array<Uvlc, UVLC_TABLE_ENTRIES>;

/// A U-VLC prefix (T.814 Table 3) from the next 3 bits: its length, its suffix's length and u_pfx.
struct Prefix { std::uint8_t length, suffix, value; };
constexpr Prefix prefix_of (std::uint32_t bits) noexcept
{
    if (bits & 1) return {1, 0, 1};   // "1"
    if (bits & 2) return {2, 0, 2};   // "01"
    if (bits & 4) return {3, 1, 3};   // "001"
    return {3, 5, 5};                 // "000"
}

UvlcTable build_uvlc (bool initial_row) noexcept
{
    UvlcTable table {};
    for (std::uint32_t index = 0; index < table.size(); ++index) {
        const std::uint32_t mode = index >> UVLC_INDEX_BITS;
        std::uint32_t bits = index & ((1u << UVLC_INDEX_BITS) - 1);
        Uvlc& entry = table[index];
        if (mode == UVLC_MODE_FIRST || mode == UVLC_MODE_SECOND) {   // one quad sends u
            const Prefix prefix = prefix_of(bits);
            entry = {prefix.length, prefix.suffix, static_cast<std::uint8_t>(mode == UVLC_MODE_FIRST ? prefix.suffix : 0),
                     static_cast<std::uint8_t>(mode == UVLC_MODE_FIRST ? prefix.value : 0), static_cast<std::uint8_t>(mode == UVLC_MODE_SECOND ? prefix.value : 0)};
        } else if (mode >= UVLC_MODE_BOTH) {         // both quads send u
            const Prefix first = prefix_of(bits);
            bits >>= first.length;
            const Prefix second = prefix_of(bits);
            if (initial_row && mode == UVLC_MODE_BOTH && first.value > UVLC_LONG_PREFIX) {
                // First quad row, MEL event 0, a long first prefix: the second quad's u is 1 plus one bit, read
                // straight after the first prefix (T.814 7.3.6).
                entry = {static_cast<std::uint8_t>(first.length + 1), first.suffix, first.suffix, first.value,
                         static_cast<std::uint8_t>((bits & 1) + 1)};
            } else {
                const auto bias = static_cast<std::uint8_t>(mode == UVLC_MODE_BOTH_MEL ? UVLC_MEL_BIAS : 0);   // first quad row, MEL event 1
                entry = {static_cast<std::uint8_t>(first.length + second.length), static_cast<std::uint8_t>(first.suffix + second.suffix),
                         first.suffix, static_cast<std::uint8_t>(first.value + bias), static_cast<std::uint8_t>(second.value + bias)};
            }
        }
    }
    return table;
}

struct Tables {
    VlcTable  vlc_initial = build_vlc(Vlc::INITIAL_ROW);
    VlcTable  vlc_other   = build_vlc(Vlc::OTHER_ROWS);
    UvlcTable uvlc_initial = build_uvlc(true);
    UvlcTable uvlc_other   = build_uvlc(false);
};
const Tables& tables () noexcept
{
    static const Tables built;
    return built;
}

inline std::uint32_t load_le32 (const std::uint8_t* bytes) noexcept
{
    return std::uint32_t{bytes[0]} | (std::uint32_t{bytes[1]} << 8) | (std::uint32_t{bytes[2]} << 16) | (std::uint32_t{bytes[3]} << 24);
}

using Words = std::array<std::uint32_t, TABLE_WORDS>;
static_assert(TABLE_WORDS == 2 * std::tuple_size_v<VlcTable> + 2 * std::tuple_size_v<UvlcTable>);
Words build_words () noexcept
{
    const Tables& table = tables();
    Words words {};
    std::size_t at = 0;
    for (const std::uint16_t entry : table.vlc_initial) words[at++] = entry;
    for (const std::uint16_t entry : table.vlc_other) words[at++] = entry;
    for (const UvlcTable* uvlc : {&table.uvlc_initial, &table.uvlc_other})
        for (const Uvlc& entry : *uvlc)
            words[at++] = std::uint32_t{entry.prefix_bits} | (std::uint32_t{entry.suffix_bits} << UVLC_SUFFIX_SHIFT) |
                          (std::uint32_t{entry.first_suffix_bits} << UVLC_FIRST_SUFFIX_SHIFT) |
                          (std::uint32_t{entry.u0} << UVLC_U0_SHIFT) | (std::uint32_t{entry.u1} << UVLC_U1_SHIFT);
    return words;
}

inline std::uint64_t load_le64 (const std::uint8_t* bytes) noexcept
{
    std::uint64_t value = 0;
    for (int at = 7; at >= 0; --at) value = (value << 8) | bytes[at];
    return value;
}

/// The longest cleanup segment a packet header can give (T.800 B.10.7.2 with T.814's 16-bit Lcup).
constexpr std::size_t SEGMENT_BYTES_MAX = 65535;
/// The bytes of 1s after the destuffed MagSgn bitstream, and the most bytes one read takes from a bit position.
constexpr std::uint32_t MAGSGN_PADDING = 24, MAGSGN_READ_BYTES = 8;
/// The MagSgn bitstream (T.814 7.3.2) with its stuffing taken out: forward, least significant bit first, after a
/// byte 0xFF the next giving its 7 low bits, 1s past its end. Laid out flat so that a sample's bits are read at
/// their absolute bit position, each quad's four independently, as OpenJPH's AVX2 decoder reads them.
struct MagSgn {
    std::array<std::uint8_t, SEGMENT_BYTES_MAX + MAGSGN_PADDING> bytes;
};
/// destuff's fast path: where none of the 8 bytes at `from` is 0xFF, stores them after the `held_bits` bits held,
/// moves `out` past them, keeps the bits they push out in `held` and returns true; else stores nothing and returns
/// false.
bool store_unstuffed_run (const std::uint8_t* from, std::uint8_t*& out, std::uint64_t& held, std::uint32_t held_bits) noexcept
{
    // A byte 0xFF is a zero byte of ~run, found by the borrow out of each byte's low bits into its high bit.
    constexpr std::uint64_t BYTE_LOW_BITS = 0x0101010101010101ull, BYTE_HIGH_BITS = 0x8080808080808080ull;
    constexpr int RUN_BYTES = 8, BITS_A_BYTE = 8, RUN_BITS = RUN_BYTES * BITS_A_BYTE;
    const std::uint64_t run = load_le64(from);
    const std::uint64_t ones = ~run;
    if (((ones - BYTE_LOW_BITS) & ~ones & BYTE_HIGH_BITS) != 0) return false;
    const std::uint64_t stored = held | (run << held_bits);   // 64 bits out; the held ones stay held
    for (int byte = 0; byte < RUN_BYTES; ++byte) out[byte] = static_cast<std::uint8_t>(stored >> (BITS_A_BYTE * byte));
    out += RUN_BYTES;
    held = held_bits ? run >> (RUN_BITS - held_bits) : 0;
    return true;
}
/// Takes the stuffing out of `count` bytes; whole 8-byte runs with no 0xFF in them are copied as they are.
void destuff (const std::uint8_t* from, std::uint32_t count, MagSgn& to) noexcept
{
    std::uint8_t* out = to.bytes.data();
    std::uint64_t held = 0;      // bits not yet stored, the next at bit `held_bits`
    std::uint32_t held_bits = 0;
    bool after_ff = false;
    const auto put = [&held, &held_bits, &out](std::uint64_t value, std::uint32_t bits) noexcept {   // bits <= 57 - held_bits after a store
        held |= value << held_bits;
        held_bits += bits;
        while (held_bits >= 8) { *out++ = static_cast<std::uint8_t>(held); held >>= 8; held_bits -= 8; }
    };
    std::uint32_t at = 0;
    while (at < count) {
        if (!after_ff && count - at >= 8) {
            const bool stored = store_unstuffed_run(from + at, out, held, held_bits);
            if (stored) { at += 8; continue; }
        }
        const std::uint32_t byte = from[at++];
        put(byte, after_ff ? STUFFED_BYTE_BITS : BYTE_BITS);
        after_ff = byte == STUFFING_BYTE;
    }
    for (std::uint32_t pad = 0; pad < MAGSGN_PADDING; ++pad) put(STUFFING_BYTE, BYTE_BITS);   // 1s past the end
}

/// The VLC bitstream (T.814 7.3.4): backward from byte Lcup - 2, least significant bit first; a byte whose 7 low
/// bits are all 1s, read after a byte above VLC_STUFFING_AFTER, gives those 7 bits; arbitrary bits past its end, which a valid
/// segment never uses.
struct Backward {
    const std::uint8_t* bytes   = nullptr;   // the segment
    std::int64_t        next    = 0;         // the index of the next byte read
    std::int64_t        last    = 0;         // the index of the last byte the stream owns
    std::uint64_t       held    = 0;
    std::uint32_t       count   = 0;
    bool                after_high = false;  // the last byte read was above VLC_STUFFING_AFTER
};
inline void backward_take (Backward& stream, std::uint32_t byte) noexcept
{
    stream.held |= std::uint64_t{byte} << stream.count;
    stream.count += (stream.after_high && (byte & VLC_STUFFED_LSBS) == VLC_STUFFED_LSBS) ? STUFFED_BYTE_BITS : BYTE_BITS;
    stream.after_high = byte > VLC_STUFFING_AFTER;
}
inline void backward_read (Backward& stream) noexcept   // 28 to 32 more bits where `count` is at most 32
{
    if (stream.count > READER_BITS) return;
    std::uint32_t value = 0;
    if (stream.next - stream.last >= READ_WORD_BYTES - 1) {
        value = load_le32(stream.bytes + stream.next - (READ_WORD_BYTES - 1));
        stream.next -= READ_WORD_BYTES;
    } else {
        for (std::uint32_t shift = READER_BITS - BYTE_BITS; stream.next >= stream.last; shift -= BYTE_BITS)
            value |= std::uint32_t{stream.bytes[stream.next--]} << shift;
    }
    for (std::uint32_t shift = READER_BITS; shift > 0; shift -= BYTE_BITS) backward_take(stream, (value >> (shift - BYTE_BITS)) & STUFFING_BYTE);
}
inline std::uint32_t backward_fetch (Backward& stream) noexcept
{
    if (stream.count < 32) {
        backward_read(stream);
        if (stream.count < 32) backward_read(stream);
    }
    return static_cast<std::uint32_t>(stream.held);
}
inline std::uint32_t backward_advance (Backward& stream, std::uint32_t bits) noexcept
{
    stream.held >>= bits;
    stream.count -= bits;
    return static_cast<std::uint32_t>(stream.held);
}

/// The MEL bitstream (T.814 7.3.3): forward from byte Lcup - Scup, most significant bit first, its last byte's low
/// nibble (Scup's) read as 1s; after a byte 0xFF the next gives its 7 low bits; 0xFF past its end. Decoded into
/// runs of events: each run is twice its zero events, plus 1 where a 1 event ends it.
struct Mel {
    const std::uint8_t* bytes   = nullptr;
    std::uint32_t       left    = 0;
    std::uint64_t       held    = 0;   // the next bit at bit 63
    std::uint32_t       count   = 0;
    bool                stuffed = false;
    std::uint32_t       state   = 0;   // k, 0 to MEL_STATE_MAX
    std::uint32_t       runs_held = 0;
    std::uint64_t       runs    = 0;   // MEL_RUN_BITS a run
};
/// The bits a decoded run takes in Mel::runs: a run is at most 2 (2^5 - 1) + 1 = 63.
constexpr std::uint32_t MEL_RUN_BITS = 7;
/// MEL_E for each state k (T.814 Table 2).
constexpr std::uint32_t MEL_STATE_MAX = 12;
constexpr std::array<std::uint32_t, MEL_STATE_MAX + 1> MEL_EXPONENTS {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5};

inline void mel_fill (Mel& mel) noexcept
{
    while (mel.count <= 56) {
        std::uint32_t byte = 0xFF;
        if (mel.left > 0) {
            byte = *mel.bytes++;
            --mel.left;
            if (mel.left == 0) byte |= SCUP_LOW_MASK;   // the byte it shares with Scup
        }
        const std::uint32_t bits = mel.stuffed ? STUFFED_BYTE_BITS : BYTE_BITS;
        mel.held |= std::uint64_t{byte} << (64 - mel.count - bits);
        mel.count += bits;
        mel.stuffed = byte == 0xFF;
    }
}
inline std::int32_t mel_next_run (Mel& mel) noexcept
{
    if (mel.runs_held == 0) {
        mel_fill(mel);
        while (mel.runs_held < 8) {   // each run takes at most 6 bits, and the fill left at least 56
            const std::uint32_t exponent = MEL_EXPONENTS[mel.state];
            std::uint32_t run;
            if (mel.held >> 63) {   // a full run of 2^exponent zero events
                run = ((1u << exponent) - 1) << 1;
                mel.state = std::min(mel.state + 1, MEL_STATE_MAX);
                mel.held <<= 1;
                mel.count -= 1;
            } else {                // a shorter run, ended by a 1 event
                run = exponent ? static_cast<std::uint32_t>(mel.held >> (63 - exponent)) & ((1u << exponent) - 1) : 0;
                run = (run << 1) + 1;
                mel.state = mel.state > 0 ? mel.state - 1 : 0;
                mel.held <<= exponent + 1;
                mel.count -= exponent + 1;
            }
            mel.runs |= std::uint64_t{run} << (MEL_RUN_BITS * mel.runs_held);
            ++mel.runs_held;
        }
    }
    const auto run = static_cast<std::int32_t>(mel.runs & ((1u << MEL_RUN_BITS) - 1));
    mel.runs >>= MEL_RUN_BITS;
    --mel.runs_held;
    return run;
}

/// A pair of quads' U-VLC mode before the first quad row's MEL event: u_off of the first quad, plus 2 for the
/// second's.
constexpr std::uint32_t u_off_mode (std::uint32_t first_entry, std::uint32_t second_entry) noexcept
{
    return ((first_entry >> VLC_U_OFF_SHIFT) & 1u) | (((second_entry >> VLC_U_OFF_SHIFT) & 1u) << 1);
}

/// The bits of a quad's context c_q (T.814 7.3.5) that carry its terms weighted 1, 2 and 4, where a CxtVLC table index
/// holds them (c_q << VLC_CODEWORD_BITS).
constexpr std::uint32_t CONTEXT_WEIGHT_1 = VLC_CODEWORD_BITS, CONTEXT_WEIGHT_2 = VLC_CODEWORD_BITS + 1, CONTEXT_WEIGHT_4 = VLC_CODEWORD_BITS + 2;
/// The significance sigma of sample `sample` of a quad's packed entry, its rho bit, moved to context bit `weight`.
constexpr std::uint32_t significance_at (std::uint32_t entry, int sample, std::uint32_t weight) noexcept
{
    return ((entry >> (VLC_RHO_SHIFT + sample)) & 1u) << weight;
}
/// T.814 eq. (1), a quad of the first quad row: c_q = (sigma^f | sigma^sf) + 2 sigma^w + 4 sigma^sw, all four from
/// the quad to its left: f its top-left sample, sf its bottom-left, w its top-right, sw its bottom-right.
constexpr std::uint32_t initial_context (std::uint32_t left) noexcept
{
    return significance_at(left, SAMPLE_TOP_LEFT, CONTEXT_WEIGHT_1) | significance_at(left, SAMPLE_BOTTOM_LEFT, CONTEXT_WEIGHT_1) |
           significance_at(left, SAMPLE_TOP_RIGHT, CONTEXT_WEIGHT_2) | significance_at(left, SAMPLE_BOTTOM_RIGHT, CONTEXT_WEIGHT_4);
}
/// T.814 eq. (2), a quad of any other row: c_q = (sigma^nw | sigma^n) + 2 (sigma^w | sigma^sw) + 4 (sigma^ne | sigma^nf),
/// made of the three terms below. 2 (sigma^w | sigma^sw): the top-right and bottom-right samples of the quad to its left.
constexpr std::uint32_t west_context (std::uint32_t left) noexcept
{
    return significance_at(left, SAMPLE_TOP_RIGHT, CONTEXT_WEIGHT_2) | significance_at(left, SAMPLE_BOTTOM_RIGHT, CONTEXT_WEIGHT_2);
}
/// sigma^nw: the bottom-right sample of the quad above and to its left.
constexpr std::uint32_t northwest_context (std::uint32_t above_left) noexcept
{
    return significance_at(above_left, SAMPLE_BOTTOM_RIGHT, CONTEXT_WEIGHT_1);
}
/// sigma^n + 4 (sigma^ne | sigma^nf): the bottom-left and bottom-right samples of the quad above it, and the bottom-left
/// sample of the quad above and to its right.
constexpr std::uint32_t north_context (std::uint32_t above, std::uint32_t above_right) noexcept
{
    return significance_at(above, SAMPLE_BOTTOM_LEFT, CONTEXT_WEIGHT_1) | significance_at(above, SAMPLE_BOTTOM_RIGHT, CONTEXT_WEIGHT_4) |
           significance_at(above_right, SAMPLE_BOTTOM_LEFT, CONTEXT_WEIGHT_4);
}

/// The scratch step 1 fills: each quad's VLC entry and u, two entries a quad, a row of quads `scratch_pitch`
/// entries apart with a zero entry after its last quad.
constexpr std::size_t scratch_pitch (std::uint32_t width) noexcept
{
    // A quad of 2 samples a row takes 2 entries, so a row's quads take `width` entries, and the zero entry after them 2
    // more; rounded up to SCRATCH_ALIGN entries so each row starts aligned for the kernel's loads.
    constexpr std::size_t ZERO_ENTRY_WORDS = 2, SCRATCH_ALIGN = 8;
    return (std::size_t{width} + ZERO_ENTRY_WORDS + SCRATCH_ALIGN - 1) & ~(SCRATCH_ALIGN - 1);
}
/// The entries of the scratch a block of `width` x `height` samples reaches: its last quad row's start, plus that
/// row's entries as step 1 writes them (a pair of quads at a time, then the zero entry) or as the kernel loads them
/// (whole vectors of up to MAGSGN_LANES_MAX quads), whichever reach further. It grows with each side.
constexpr std::size_t scratch_reach (std::uint32_t width, std::uint32_t height) noexcept
{
    const std::size_t last_row = (std::size_t{height} + 1) / 2 - 1;
    const std::size_t quads = (std::size_t{width} + 1) / 2;
    const std::size_t written = 4 * ((std::size_t{width} + 3) / 4) + 2;
    const std::size_t loaded = 2 * ((quads + MAGSGN_LANES_MAX - 1) / MAGSGN_LANES_MAX * MAGSGN_LANES_MAX);
    return last_row * scratch_pitch(width) + std::max(written, loaded);
}
/// The scratch for every block decode_cleanup accepts: a nominal code block of T.800 A.6.1 (each side a power of two
/// up to BLOCK_SIDE_MAX, at most BLOCK_SAMPLES_MAX samples) or one clipped from it. As the reach grows with each
/// side, each nominal width at its tallest bounds the rest.
constexpr std::size_t scratch_entries () noexcept
{
    std::size_t entries = 0;
    for (std::uint32_t width = 1; width <= BLOCK_SIDE_MAX; width *= 2)
        entries = std::max(entries, scratch_reach(width, std::min(BLOCK_SIDE_MAX, BLOCK_SAMPLES_MAX / width)));
    return entries;
}
constexpr std::size_t SCRATCH_ENTRIES = scratch_entries();

} // namespace

std::span<const std::uint32_t> table_words () noexcept
{
    static const Words words = build_words();
    return words;
}

Result decode_cleanup (std::span<const std::uint8_t> segment, std::uint32_t missing_msbs, std::uint32_t kmax,
                       std::uint32_t width, std::uint32_t height, std::int32_t* out, std::size_t stride) noexcept
{
    // 1. The block's arguments and its segment's lengths (T.814 A.4 and 7.3.1). The block is a nominal code block of
    //    T.800 A.6.1 or one clipped from it: its sides, rounded up to powers of two, make one, the shapes the step-1
    //    scratch holds.
    const bool nominal = width > 0 && height > 0 && width <= BLOCK_SIDE_MAX && height <= BLOCK_SIDE_MAX &&
                         std::bit_ceil(width) * std::bit_ceil(height) <= BLOCK_SAMPLES_MAX;
    if (!nominal)
        return refuse("a block of " + std::to_string(width) + " x " + std::to_string(height) +
                      " samples, which no code block of T.800 A.6.1 holds");
    if (kmax > KMAX_MAX || missing_msbs >= kmax)
        return refuse(std::to_string(missing_msbs) + " missing bit-planes of " + std::to_string(kmax));
    const auto lcup = static_cast<std::uint32_t>(segment.size());
    if (lcup < 2) return refuse("a cleanup segment of " + std::to_string(lcup) + " bytes, below 2");
    const std::uint32_t scup = (std::uint32_t{segment[lcup - 1]} << SCUP_LOW_BITS) | (segment[lcup - 2] & SCUP_LOW_MASK);
    if (scup < 2 || scup > lcup || scup > SCUP_MAX)
        return refuse("Scup " + std::to_string(scup) + " in a cleanup segment of " + std::to_string(lcup) + " bytes");
    const Tables& table = tables();
    const std::uint32_t u_limit = missing_msbs + 2;           // U_q above this is a corrupt segment
    if (u_limit > VECTOR_COUNT_MAX)
        return refuse(std::to_string(missing_msbs) + " missing bit-planes: a sample may hold " + std::to_string(u_limit) +
                      " MagSgn bits, past the " + std::to_string(VECTOR_COUNT_MAX) + " a lane gathers");
    const std::uint32_t below = kmax - 1 - missing_msbs;      // the cleanup's bit-plane above the samples' bit 0

    // 2. Step 1: the MEL and VLC bitstreams to each quad's VLC entry and u (T.814 7.3.4 to 7.3.6).
    std::array<std::uint16_t, SCRATCH_ENTRIES> scratch;
    const std::size_t pitch = scratch_pitch(width);
    {
        Mel mel {.bytes = segment.data() + lcup - scup, .left = scup - 1};
        Backward vlc {.bytes = segment.data(), .next = std::int64_t{lcup} - SCUP_BYTES - 1, .last = std::int64_t{lcup} - scup};
        // The bits above Scup's in byte Lcup - 2 start the VLC bitstream (T.814 7.1.4, initVLC). Byte Lcup - 1 reads as
        // 0xFF, so its most significant bit is a stuffing bit where its low bits, Scup's read as 1s, are all 1s.
        const std::uint32_t first = segment[lcup - 2] | SCUP_LOW_MASK;
        const bool stuffed = (first & VLC_STUFFED_LSBS) == VLC_STUFFED_LSBS;
        vlc.held = first >> SCUP_LOW_BITS;
        vlc.count = BYTE_BITS - SCUP_LOW_BITS - (stuffed ? 1 : 0);
        vlc.after_high = first > VLC_STUFFING_AFTER;
        backward_read(vlc);
        std::int32_t run = mel_next_run(mel);
        // The MEL event a context-0 quad (or a first-row pair sending two u) takes where `takes`: 1 when its run ends
        // here. Where it takes none, the stream is left as it is and the answer is 0.
        const auto mel_event = [&run, &mel](bool takes) noexcept {
            if (!takes) return false;
            run -= 2;
            const bool event = run == -1;
            if (run < 0) run = mel_next_run(mel);
            return event;
        };

        constexpr std::uint32_t codeword_mask = (1u << VLC_CODEWORD_BITS) - 1, uvlc_index_mask = (1u << UVLC_INDEX_BITS) - 1;

        // 2a. The first quad row: a quad's context is its left neighbour's significance (T.814 eq. 1).
        std::uint16_t* quad = scratch.data();
        std::uint32_t context = 0;   // c_q << VLC_CODEWORD_BITS
        for (std::uint32_t x = 0; x < width; quad += QUAD_PAIR_ENTRIES) {
            std::uint32_t bits = backward_fetch(vlc);
            std::uint16_t first_entry = table.vlc_initial[context + (bits & codeword_mask)];
            const bool first_takes = context == 0;
            const bool first_event = mel_event(first_takes);
            if (first_takes && !first_event) first_entry = 0;
            quad[0] = first_entry;
            x += QUAD_SIDE;
            context = initial_context(first_entry);
            bits = backward_advance(vlc, first_entry & VLC_LENGTH_MASK);
            std::uint16_t second_entry = table.vlc_initial[context + (bits & codeword_mask)];
            const bool second_takes = context == 0 && x < width;
            const bool second_event = mel_event(second_takes);
            if (second_takes && !second_event) second_entry = 0;
            if (x >= width) second_entry = 0;
            quad[2] = second_entry;
            x += QUAD_SIDE;
            context = initial_context(second_entry);
            bits = backward_advance(vlc, second_entry & VLC_LENGTH_MASK);
            std::uint32_t mode = u_off_mode(first_entry, second_entry);
            const bool pair_event = mel_event(mode == UVLC_MODE_BOTH);
            if (pair_event) mode = UVLC_MODE_BOTH_MEL;
            const Uvlc& u = table.uvlc_initial[(mode << UVLC_INDEX_BITS) + (bits & uvlc_index_mask)];
            bits = backward_advance(vlc, u.prefix_bits);
            const std::uint32_t suffix = bits & ((1u << u.suffix_bits) - 1);
            backward_advance(vlc, u.suffix_bits);
            quad[1] = static_cast<std::uint16_t>(1 + u.u0 + (suffix & ((1u << u.first_suffix_bits) - 1)));   // kappa is 1 here
            quad[3] = static_cast<std::uint16_t>(1 + u.u1 + (suffix >> u.first_suffix_bits));
        }
        quad[0] = quad[1] = 0;

        // 2b. Every other quad row: a quad's context is its left and upper neighbours' significance (T.814 eq. 2).
        for (std::uint32_t y = 2; y < height; y += 2) {
            context = 0;
            quad = scratch.data() + (y >> 1) * pitch;
            const auto above = [&quad, pitch](std::ptrdiff_t at) noexcept { return std::uint32_t{quad[at - static_cast<std::ptrdiff_t>(pitch)]}; };
            for (std::uint32_t x = 0; x < width; quad += QUAD_PAIR_ENTRIES) {
                context |= north_context(above(0), above(2));
                std::uint32_t bits = backward_fetch(vlc);
                std::uint16_t first_entry = table.vlc_other[context + (bits & codeword_mask)];
                const bool first_takes = context == 0;
                const bool first_event = mel_event(first_takes);
                if (first_takes && !first_event) first_entry = 0;
                quad[0] = first_entry;
                x += QUAD_SIDE;
                context = west_context(first_entry) | northwest_context(above(0)) | north_context(above(2), above(4));
                bits = backward_advance(vlc, first_entry & VLC_LENGTH_MASK);
                std::uint16_t second_entry = table.vlc_other[context + (bits & codeword_mask)];
                const bool second_takes = context == 0 && x < width;
                const bool second_event = mel_event(second_takes);
                if (second_takes && !second_event) second_entry = 0;
                if (x >= width) second_entry = 0;
                quad[2] = second_entry;
                x += QUAD_SIDE;
                context = west_context(second_entry) | northwest_context(above(2));
                bits = backward_advance(vlc, second_entry & VLC_LENGTH_MASK);
                const std::uint32_t mode = u_off_mode(first_entry, second_entry);
                const Uvlc& u = table.uvlc_other[(mode << UVLC_INDEX_BITS) + (bits & uvlc_index_mask)];
                bits = backward_advance(vlc, u.prefix_bits);
                const std::uint32_t suffix = bits & ((1u << u.suffix_bits) - 1);
                backward_advance(vlc, u.suffix_bits);
                quad[1] = static_cast<std::uint16_t>(u.u0 + (suffix & ((1u << u.first_suffix_bits) - 1)));
                quad[3] = static_cast<std::uint16_t>(u.u1 + (suffix >> u.first_suffix_bits));
            }
            quad[0] = quad[1] = 0;
        }
    }

    // 3. Step 2: each significant sample's magnitude and sign from MagSgn (T.814 7.3.7 and 7.3.8), a quad at a time
    //    with no branch on its samples. `emax` holds, for each quad column, the v_n of its bottom-left sample and of
    //    the bottom-right of the quad before it, the samples the next quad row's exponent predictor reads.
    if (lcup - scup > SEGMENT_BYTES_MAX) return refuse("a MagSgn bitstream of " + std::to_string(lcup - scup) + " bytes");
    thread_local MagSgn thread_magsgn;   // each thread's own, 64 KiB
    MagSgn& magsgn = thread_magsgn;
    destuff(segment.data(), lcup - scup, magsgn);
    std::uint32_t position = 0;
    // A valid stream reads at most a little of the 1s past its end; a corrupt one is stopped before its reads leave
    // the padding (each read takes MAGSGN_READ_BYTES bytes from bit `position`).
    const std::uint32_t position_limit = 8 * (lcup - scup + MAGSGN_PADDING - MAGSGN_READ_BYTES);
    // The kernel, a quad row at a time.
    constexpr std::size_t QUADS = BLOCK_SIDE_MAX / 2 + 2 * MAGSGN_LANES_MAX;
    struct RowScratch {
        std::array<std::array<std::uint32_t, QUADS + 2>, 4> v;   // two rows' bottom-left and bottom-right v, from index -1
        std::array<std::uint32_t, QUADS> entries, u_q, starts;
        std::array<std::int32_t, 2 * QUADS> top, bottom;
    };
    thread_local RowScratch thread_rows;
    RowScratch& rows = thread_rows;
    const std::uint32_t quads = (width + 1) / 2;
    for (auto& v : rows.v) {   // the entries before the first quad and past the last read as 0
        v[0] = 0;
        std::fill_n(v.begin() + static_cast<std::ptrdiff_t>(quads) + 1, 2 * MAGSGN_LANES_MAX, 0u);
    }
    std::size_t current = 0;
    for (std::uint32_t y = 0; y < height; y += 2) {
        const bool second_row = y + 1 < height;
        const std::size_t above = current ^ 1;
        const RowJob job {.quads = scratch.data() + (y >> 1) * pitch, .count = quads, .width = width, .first_row = y == 0,
                          .second_row = second_row, .u_limit = u_limit, .below = below, .position = position,
                          .position_limit = position_limit, .magsgn = magsgn.bytes.data(),
                          .above_left = rows.v[2 * above].data() + 1, .above_right = rows.v[2 * above + 1].data() + 1,
                          .left_v = rows.v[2 * current].data() + 1, .right_v = rows.v[2 * current + 1].data() + 1,
                          .entries = rows.entries.data(), .u_q = rows.u_q.data(), .starts = rows.starts.data(),
                          .top = rows.top.data(), .bottom = rows.bottom.data()};
        position = HWY_DYNAMIC_DISPATCH(magsgn_row)(job);
        if (position == ROW_REFUSED) return refuse("a U_q above the " + std::to_string(u_limit) + " its missing bit-planes allow");
        if (position == ROW_OVERRUN) return refuse("a MagSgn bitstream of " + std::to_string(lcup - scup) + " bytes read past its end");
        std::memcpy(out + std::size_t{y} * stride, rows.top.data(), width * sizeof(std::int32_t));
        if (second_row) std::memcpy(out + (std::size_t{y} + 1) * stride, rows.bottom.data(), width * sizeof(std::int32_t));
        current ^= 1;
    }
    return Result::success();
}

} // namespace Detail
} // namespace Htj2k
} // namespace Iris
#endif // HWY_ONCE
