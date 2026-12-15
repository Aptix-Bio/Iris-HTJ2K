/**
 * @file IrisHtj2kBlock.hpp
 * @brief The HT block decoder (ITU-T T.814 clause 7), private to the library: what the frame decoder calls for
 * each code block it finds.
 *
 * RTM BlockDecode_01
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#ifndef IrisHtj2kBlock_hpp
#define IrisHtj2kBlock_hpp

#include <cstddef>
#include <array>
#include <cstdint>
#include <span>

#include <IrisTypes.hpp>

namespace Iris {
namespace Htj2k {
namespace Detail {

/// The widest and tallest code block T.800 allows (A.6.1: xcb, ycb <= 10, xcb + ycb <= 12).
constexpr std::uint32_t BLOCK_SIDE_MAX    = 1024;
constexpr std::uint32_t BLOCK_SAMPLES_MAX = 4096;
/// The most magnitude bit-planes a reversible sample is decoded to in an int32_t (T.800 Kmax).
constexpr std::uint32_t KMAX_MAX          = 30;

// The block decoder's packing and limits that its GPU form (ht_cleanup.slang) reads. The build hands the shader the same
// values from one list (CMakeLists.txt, iris_htj2k_shader), and IrisHtj2kCleanupStage.cpp holds each value here equal
// to the build's at compile time, so the two sides cannot disagree.

/// A packed CxtVLC entry's fields, as OpenJPH packs them: the codeword's length in bits 0-2 (VLC_LENGTH_MASK), u_off
/// at bit VLC_U_OFF_SHIFT, then a bit a sample n (0 to 3) of rho, e_1 and e_k at their offset plus n. The shifts are
/// `int`, the type Highway's ShiftRightSame takes.
constexpr std::uint32_t VLC_LENGTH_MASK = 0x7;
constexpr int VLC_U_OFF_SHIFT = 3, VLC_RHO_SHIFT = 4, VLC_E_1_SHIFT = 8, VLC_E_K_SHIFT = 12;
/// A quad's samples n in T.814's order (7.3.2): rho's bit for sample n is VLC_RHO_SHIFT + n.
constexpr int SAMPLE_TOP_LEFT = 0, SAMPLE_BOTTOM_LEFT = 1, SAMPLE_TOP_RIGHT = 2, SAMPLE_BOTTOM_RIGHT = 3;
/// A CxtVLC table's index: a quad's context (T.814 7.3.5, 0 to 7) << VLC_CODEWORD_BITS | the next VLC_CODEWORD_BITS
/// bits of the VLC bitstream; VLC_TABLE_ENTRIES entries a table.
constexpr std::uint32_t VLC_CODEWORD_BITS = 7, VLC_CONTEXTS = 8, VLC_TABLE_ENTRIES = VLC_CONTEXTS << VLC_CODEWORD_BITS;
/// A U-VLC table's index (T.814 7.3.6): a mode (0 to 4) << UVLC_INDEX_BITS | the next UVLC_INDEX_BITS VLC bits;
/// UVLC_TABLE_ENTRIES entries a table.
constexpr std::uint32_t UVLC_INDEX_BITS = 6, UVLC_MODES = 5, UVLC_TABLE_ENTRIES = UVLC_MODES << UVLC_INDEX_BITS;
/// A U-VLC entry's word for the GPU form (table_words): a nibble a field (UVLC_FIELD_MASK), from these offsets.
constexpr std::uint32_t UVLC_FIELD_MASK = 0xF;
constexpr int UVLC_SUFFIX_SHIFT = 4, UVLC_FIRST_SUFFIX_SHIFT = 8, UVLC_U0_SHIFT = 12, UVLC_U1_SHIFT = 16;
/// The longest Scup T.814 allows (A.4: the MEL and VLC bytes together).
constexpr std::uint32_t SCUP_MAX = 4079;
/// Scup's bits in the cleanup segment's second-last byte (T.814 A.4: Scup = 16 Dcup[Lcup-1] + (Dcup[Lcup-2] & 0x0F)),
/// which the MEL and VLC bitstreams read as 1s (modDcup).
constexpr std::uint32_t SCUP_LOW_BITS = 4;
/// The VLC bitstream's unstuffing (T.814 7.1.4, importVLCBit): after a byte above VLC_STUFFING_AFTER, a byte whose
/// low bits VLC_STUFFED_LSBS are all 1s holds a stuffing bit in its most significant bit, and gives 7 bits.
constexpr std::uint32_t VLC_STUFFING_AFTER = 0x8F, VLC_STUFFED_LSBS = 0x7F;

/**
 * @brief Decodes one HT code block's cleanup pass (T.814 7.3: the MEL, VLC, U-VLC and MagSgn bitstreams) into
 * reversible samples.
 *
 * @param segment The cleanup segment's bytes, Lcup of them; Scup is read from its last two.
 * @param missing_msbs The block's missing most significant bit-planes, placeholder passes included.
 * @param kmax The band's magnitude bit-planes (T.800 E.1, Mb), at most KMAX_MAX and above missing_msbs.
 * @param width, height The block's size: a nominal code block of T.800 A.6.1 or one clipped from it, so each is 1 to
 * BLOCK_SIDE_MAX and the two rounded up to powers of two make at most BLOCK_SAMPLES_MAX samples.
 * @param out The block's first sample in its plane; each sample written, row after row `stride` apart, as the
 * two's complement integer the reversible path reconstructs: the magnitude decoded above the cleanup's
 * bit-plane, with the half bit below it where that bit-plane is above 0.
 * @return Success, or a failure with HeadersError::SIMD_INVALID_ARGUMENT naming what the segment breaks.
 */
[[nodiscard]] Result decode_cleanup (std::span<const std::uint8_t> segment, std::uint32_t missing_msbs, std::uint32_t kmax,
                                     std::uint32_t width, std::uint32_t height, std::int32_t* out, std::size_t stride) noexcept;

/// The words of the block decoder's tables, for its GPU form (ht_cleanup.slang): the first quad row's CxtVLC
/// entries, the other rows', then the first row's and the other rows' U-VLC entries, each U-VLC entry packed at
/// the UVLC_*_SHIFT offsets.
constexpr std::size_t TABLE_WORDS = 2 * VLC_TABLE_ENTRIES + 2 * UVLC_TABLE_ENTRIES;
[[nodiscard]] std::span<const std::uint32_t> table_words () noexcept;

/// A codestream byte's bits; after a stuffing byte 0xFF a byte gives its low STUFFED_BYTE_BITS (T.814 7.3.2 to 7.3.4).
constexpr std::uint32_t BYTE_BITS = 8, STUFFED_BYTE_BITS = 7;
constexpr std::uint8_t  STUFFING_BYTE = 0xFF;
/// T.814 7.3.6's U-VLC modes for a pair of quads: the first quad alone sends u, the second alone, both, and both after a
/// MEL event in the first quad row, whose prefixes are coded apart.
constexpr std::uint32_t UVLC_MODE_FIRST = 1, UVLC_MODE_SECOND = 2, UVLC_MODE_BOTH = 3, UVLC_MODE_BOTH_MEL = 4;

/// T.814 7.3.7: the exponent predictor's E_max is at least 2, so E_max - 1 is at least 1.
constexpr std::uint32_t EMAX_MIN = 2;
/// rho's bits of a quad's right samples (2 and 3) and of its bottom samples (1 and 3), before VLC_RHO_SHIFT, and its whole
/// field; the bits a sample outside the block clears.
constexpr std::uint32_t RHO_RIGHT_BITS = 0xC, RHO_BOTTOM_BITS = 0xA, RHO_ALL_BITS = 0xF;
constexpr std::uint32_t RHO_RIGHT = RHO_RIGHT_BITS << VLC_RHO_SHIFT, RHO_BOTTOM = RHO_BOTTOM_BITS << VLC_RHO_SHIFT,
                        RHO_ALL = RHO_ALL_BITS << VLC_RHO_SHIFT;
/// MagSgn's bytes are padded with MAGSGN_PADDING bytes of 1s, and a read takes MAGSGN_READ_BYTES, so a read may start at
/// most MAGSGN_PADDING - MAGSGN_READ_BYTES bytes past the segment's MagSgn bytes.
constexpr std::uint32_t MAGSGN_PADDING = 24, MAGSGN_READ_BYTES = 8;
/// MEL (T.814 7.3.3): its state k runs 0 to MEL_STATE_MAX, and MEL_E (T.814 Table 2) is k's exponent.
constexpr std::uint32_t MEL_STATE_MAX = 12;
constexpr std::array<std::uint32_t, MEL_STATE_MAX + 1> MEL_EXPONENTS {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5};

} // namespace Detail
} // namespace Htj2k
} // namespace Iris
#endif // IrisHtj2kBlock_hpp
