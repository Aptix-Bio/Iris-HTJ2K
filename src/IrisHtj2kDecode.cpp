/**
 * @file IrisHtj2kDecode.cpp
 * @brief A lossless HTJ2K frame decoded to 8-bit RGB: its codestream's markers (T.800 Annex A), its packets
 * (tier 2, T.800 Annex B with T.814's HT segments), each code block (IrisHtj2kBlock.cpp), then the inverse 5/3
 * wavelet and the inverse reversible color transform (IrisHtj2kTransforms.cpp).
 *
 * RTM Codestream_01, Tier2_01, FrameDecode_01
 *
 * The subset decoded is the one whole-slide DICOM frames use, the rest refused by name (ARCHITECTURE.md §2,
 * ScopeQuestion_4): one tile in one tile-part, one quality layer, one precinct a resolution, the reversible 5/3
 * wavelet, three 8-bit unsigned components joined by the reversible color transform, HT code blocks of a
 * cleanup pass alone, any number of decomposition levels, any progression order, SOP and EPH markers or none.
 *
 * Each code block is decoded straight into its band's place in its component's plane, in the layout
 * Iris::SIMD::inverse_reversible_53 reads (IrisHtj2k.hpp, WaveletPlane), so no sample is copied between the
 * stages. The planes and the tier-2 state are each thread's own and kept between frames, so a thread decoding
 * a slide's frames allocates only for its first.
 *
 * Every size derived from SIZ is bounded before it sizes an allocation: the main header refuses a resolution of
 * more than one precinct, which holds each side of the frame to 2^15 samples, and the frame's samples, counted in
 * 64 bits, are checked against the caller's pixels (decode_frame) or plane capacity (read_frame) before tier 2
 * lays out its blocks and tag trees.
 *
 * Written from T.800 and T.814; the tier-2 design also follows OpenJPEG's t2.c and tgt.c and OpenJPH's
 * ojph_precinct.cpp (both BSD 2-Clause), read for the method and not copied.
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#include "IrisHtj2k.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "IrisHtj2kBlock.hpp"
#include "IrisHtj2kFrame.hpp"

namespace Iris {
namespace Htj2k {
namespace {

// The markers (T.800 Table A.2, T.814 Table A.1).
constexpr std::uint16_t SOC = 0xFF4F, CAP = 0xFF50, SIZ = 0xFF51, COD = 0xFF52, COC = 0xFF53, TLM = 0xFF55,
                        PLM = 0xFF57, PLT = 0xFF58, CPF = 0xFF59, QCD = 0xFF5C, QCC = 0xFF5D, RGN = 0xFF5E,
                        POC = 0xFF5F, PPM = 0xFF60, CRG = 0xFF63, COM = 0xFF64, SOT = 0xFF90,
                        SOP = 0xFF91, EPH = 0xFF92, SOD = 0xFF93, EOC = 0xFFD9;
constexpr std::uint32_t BYTE_BITS    = 8;
/// The most bytes a codestream may hold: a code block's segment is kept at a 32-bit offset into it.
constexpr std::uint64_t CODESTREAM_BYTES_MAX = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t MARKER_BYTES = 2;   // a marker's code, and a marker segment's length field, which counts itself
constexpr int           MARKER_BITS = 16, NIBBLE_BITS = 4;
constexpr std::uint32_t NIBBLE_MASK = 0xF;
constexpr std::uint32_t SOP_BYTES = 6;   // SOP, Lsop and Nsop (T.800 A.8.1)
// SOT (T.800 A.4.2): Lsot counts Lsot, Isot, Psot, TPsot and TNsot; the shortest tile-part is SOT's segment and SOD.
constexpr std::uint32_t LSOT     = 10;
constexpr std::uint32_t PSOT_MIN = MARKER_BYTES + LSOT + MARKER_BYTES;
// SIZ (T.800 A.5.1): Rsiz, Xsiz to YTOsiz and Csiz, then Ssiz, XRsiz and YRsiz a component.
constexpr std::uint32_t SIZ_FIXED_BYTES     = 36;
constexpr std::uint32_t LSIZ_FIXED          = MARKER_BYTES + SIZ_FIXED_BYTES;
constexpr std::uint32_t SIZ_COMPONENT_BYTES = 3;
constexpr std::uint32_t SSIZ_DEPTH = 0x7F, SSIZ_SIGNED = 0x80;   // Ssiz: the depth less one, and the sign
// COD (T.800 A.6.1, T.814 A.2): Scod, SGcod's four bytes and SPcod's five before any precinct size.
constexpr std::uint32_t COD_FIXED_BYTES = 10;
constexpr std::uint32_t SCOD_PRECINCTS = 1, SCOD_SOP = 2, SCOD_EPH = 4;
constexpr std::uint32_t BLOCK_EXPONENT_OFFSET = 2;   // SPcod gives xcb - 2 and ycb - 2
// The code-block exponents' limits (A.6.1: xcb, ycb <= 10, xcb + ycb <= 12), the block decoder's sizes as exponents.
constexpr std::uint32_t BLOCK_EXPONENT_MAX = 10, BLOCK_EXPONENTS_SUM_MAX = 12;
static_assert((1u << BLOCK_EXPONENT_MAX) == Detail::BLOCK_SIDE_MAX && (1u << BLOCK_EXPONENTS_SUM_MAX) == Detail::BLOCK_SAMPLES_MAX);
constexpr std::uint32_t PRECINCT_EXPONENT_BITS = 4, PRECINCT_EXPONENT_MASK = 0xF;   // SPcod's PPx | PPy << 4
constexpr std::uint8_t  PRECINCTS_DEFAULT = 0xFF;   // no precinct sizes in COD: 2^15 a side at every resolution
constexpr std::uint32_t WAVELET_REVERSIBLE = 1;     // SPcod's transformation: the reversible 5/3 (T.800 Table A.20)
constexpr std::uint8_t  STYLE_HT = 0x40, STYLE_MIXED = 0x80;   // COD's code-block style (T.814 A.2)
// QCD (T.800 A.6.4): Sqcd's style and guard bits; each SPqcd's exponent above its three reserved bits.
constexpr std::uint32_t SQCD_STYLE = 0x1F, SQCD_GUARD_SHIFT = 5, SPQCD_EXPONENT_SHIFT = 3;
// COD's progression orders (T.800 Table A.16): LRCP, RLCP and RPCL loop resolutions first, PCRL and CPRL components.
constexpr std::uint32_t PROGRESSION_PCRL = 3, PROGRESSION_CPRL = 4;
// The subset this decoder writes: three 8-bit components joined by the reversible color transform (COD's MCT 1).
constexpr std::uint32_t COMPONENTS = 3, DEPTH_DECODED = 8, MCT_REVERSIBLE = 1;
constexpr std::uint32_t BANDS_A_LEVEL   = 3;                                          // HL, LH and HH
constexpr std::uint32_t RESOLUTIONS_MAX = SIMD::WAVELET_LEVELS_MAX + 1;               // a resolution each level, and the lowest
constexpr std::uint32_t BANDS_MAX       = BANDS_A_LEVEL * SIMD::WAVELET_LEVELS_MAX + 1;   // three detail bands a level, and the lowest
// A band's kind, by its place in its level (T.800 B.5): the bits say which half of the plane it starts in.
constexpr std::uint32_t BAND_LL = 0, BAND_HL = 1, BAND_HH = 3;
constexpr std::uint32_t BAND_HIGH_X = 1, BAND_HIGH_Y = 2;
// Tier 2 (T.800 B.10, T.814 B.3).
constexpr std::uint32_t LBLOCK_INITIAL      = 3;    // B.10.7.1
constexpr std::uint32_t LENGTH_BITS_MAX     = 32;   // a segment's length is read into 32 bits
constexpr std::uint32_t INCLUSION_THRESHOLD = 1;    // one quality layer: a block is in layer 0 when its value is below 1
constexpr std::uint32_t HT_SET_PASSES       = 3;    // a placeholder set, and an HT set, is three coding passes
constexpr std::uint32_t BIT_STUFF_BYTE      = 0xFF; // B.10.1: the byte after it gives only its 7 low bits
constexpr std::uint32_t BITS_AFTER_STUFF    = 7;
constexpr std::uint32_t TREE_UNKNOWN        = std::numeric_limits<std::uint32_t>::max();   // no value yet; as a threshold, the whole value
constexpr std::uint32_t NO_NODE             = std::numeric_limits<std::uint32_t>::max();   // a tag tree's root has no parent
constexpr std::size_t   TREE_DEPTH_MAX      = 32;   // the levels of a tag tree over at most 2^31 leaves a side

Result refuse (const std::string& why)
{
    return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT, "HTJ2K codestream: " + why);
}

Result out_of_memory (const std::string& why)
{
    return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, "HTJ2K frame: " + why);
}

std::string hex (std::uint32_t value)
{
    static constexpr char DIGITS[] = "0123456789ABCDEF";
    std::string text = "0x";
    for (int shift = MARKER_BITS - NIBBLE_BITS; shift >= 0; shift -= NIBBLE_BITS) text += DIGITS[(value >> shift) & NIBBLE_MASK];
    return text;
}

/// Big-endian fields of a marker segment, each read only where the bytes remain.
struct Bytes {
    std::span<const std::uint8_t> data;
    std::size_t                   at = 0;
    [[nodiscard]] bool has (std::size_t count) const noexcept { return data.size() - at >= count; }
    [[nodiscard]] std::size_t remaining () const noexcept { return data.size() - at; }
    [[nodiscard]] std::uint32_t u8 () noexcept { return data[at++]; }
    [[nodiscard]] std::uint32_t u16 () noexcept { const std::uint32_t value = (std::uint32_t{data[at]} << BYTE_BITS) | data[at + 1]; at += sizeof(std::uint16_t); return value; }
    [[nodiscard]] std::uint32_t u32 () noexcept { const std::uint32_t high = u16(); return (high << (2 * BYTE_BITS)) | u16(); }
};

/// The marker code at byte `at` of `data` (at most data.size()), or 0, which is no marker, where fewer than two bytes remain.
std::uint32_t marker_at (std::span<const std::uint8_t> data, std::size_t at) noexcept
{
    if (data.size() - at < MARKER_BYTES) return 0;
    return (std::uint32_t{data[at]} << BYTE_BITS) | data[at + 1];
}

std::int64_t ceil_div (std::int64_t value, std::int64_t divisor) noexcept   // divisor > 0
{
    return value >= 0 ? (value + divisor - 1) / divisor : -((-value) / divisor);
}
std::int64_t floor_div (std::int64_t value, std::int64_t divisor) noexcept
{
    return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}

/// What the main header says (T.800 A.5 and A.6), in the subset decoded.
struct Header {
    std::uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;         // the image, which is the tile
    std::uint32_t components = 0, depth = 0;
    bool          is_signed = false;
    std::uint32_t progression = 0, layers = 0, transform = 0, mct = 0, levels = 0;
    std::uint32_t xcb = 0, ycb = 0, style = 0;             // exponents
    bool          sop = false, eph = false, has_precincts = false;
    std::array<std::uint8_t, RESOLUTIONS_MAX> precincts {};   // PPx | PPy << 4, a resolution each
    std::uint32_t guard_bits = 0, quantized_bands = 0;
    std::array<std::uint8_t, BANDS_MAX> exponents {};         // epsilon_b, a band each
    std::size_t   tile_part = 0;                           // the first SOT
};

std::string depth_text (std::uint32_t depth, bool is_signed)
{
    return std::to_string(depth) + (is_signed ? " bits, signed" : " bits, unsigned");
}

/// SIZ's components (T.800 A.5.1): one depth for all, none subsampled.
Result read_siz_components (Bytes body, Header& header)
{
    for (std::uint32_t component = 0; component < header.components; ++component) {
        const std::uint32_t ssiz = body.u8(), x_step = body.u8(), y_step = body.u8();
        const std::uint32_t depth = (ssiz & SSIZ_DEPTH) + 1;
        const bool is_signed = (ssiz & SSIZ_SIGNED) != 0;
        if (component == 0) { header.depth = depth; header.is_signed = is_signed; }
        if (depth != header.depth || is_signed != header.is_signed)
            return refuse("components of differing depths: component 0 of " + depth_text(header.depth, header.is_signed) +
                          ", component " + std::to_string(component) + " of " + depth_text(depth, is_signed));
        if (x_step != 1 || y_step != 1) return refuse("a subsampled component (XRsiz " + std::to_string(x_step) + ", YRsiz " + std::to_string(y_step) + ")");
    }
    return Result::success();
}

/// SIZ (T.800 A.5.1): the image, which must be one tile, and its components. `length` is Lsiz.
Result read_siz (Bytes body, std::uint32_t length, Header& header)
{
    if (!body.has(SIZ_FIXED_BYTES)) return refuse("a SIZ marker of Lsiz " + std::to_string(length));
    (void)body.u16();   // Rsiz: CAP and COD say what this decoder needs
    header.x1 = body.u32(); header.y1 = body.u32(); header.x0 = body.u32(); header.y0 = body.u32();
    const std::uint32_t tile_width = body.u32(), tile_height = body.u32(), tile_x0 = body.u32(), tile_y0 = body.u32();
    header.components = body.u16();
    const std::string image = "Xsiz " + std::to_string(header.x1) + ", XOsiz " + std::to_string(header.x0) + ", Ysiz " +
                              std::to_string(header.y1) + ", YOsiz " + std::to_string(header.y0);
    if (header.x0 >= header.x1 || header.y0 >= header.y1) return refuse("an empty image in SIZ: " + image);
    if (tile_width == 0 || tile_height == 0 || tile_x0 > header.x0 || tile_y0 > header.y0 ||
        std::uint64_t{tile_x0} + tile_width < header.x1 || std::uint64_t{tile_y0} + tile_height < header.y1)
        return refuse("an image of more than one tile: XTsiz " + std::to_string(tile_width) + ", YTsiz " + std::to_string(tile_height) +
                      ", XTOsiz " + std::to_string(tile_x0) + ", YTOsiz " + std::to_string(tile_y0) + " for " + image);
    if (header.components == 0 || !body.has(SIZ_COMPONENT_BYTES * std::size_t{header.components}) ||
        length != LSIZ_FIXED + SIZ_COMPONENT_BYTES * header.components)
        return refuse("SIZ of " + std::to_string(header.components) + " components in " + std::to_string(length) + " bytes");
    return read_siz_components(body, header);
}

/// COD (T.800 A.6.1, T.814 A.2): the coding style, in the subset decoded. `length` is Lcod.
Result read_cod (Bytes body, std::uint32_t length, Header& header)
{
    if (!body.has(COD_FIXED_BYTES)) return refuse("a COD marker of Lcod " + std::to_string(length));
    const std::uint32_t scod = body.u8();
    header.has_precincts = (scod & SCOD_PRECINCTS) != 0; header.sop = (scod & SCOD_SOP) != 0; header.eph = (scod & SCOD_EPH) != 0;
    header.progression = body.u8(); header.layers = body.u16(); header.mct = body.u8();
    header.levels = body.u8(); header.xcb = body.u8() + BLOCK_EXPONENT_OFFSET; header.ycb = body.u8() + BLOCK_EXPONENT_OFFSET;
    header.style = body.u8(); header.transform = body.u8();
    if (header.progression > PROGRESSION_CPRL) return refuse("progression order " + std::to_string(header.progression));
    if (header.layers != 1) return refuse(std::to_string(header.layers) + " quality layers; one is decoded");
    if (header.levels > SIMD::WAVELET_LEVELS_MAX)
        return refuse(std::to_string(header.levels) + " decomposition levels, above " + std::to_string(SIMD::WAVELET_LEVELS_MAX));
    if (header.xcb > BLOCK_EXPONENT_MAX || header.ycb > BLOCK_EXPONENT_MAX || header.xcb + header.ycb > BLOCK_EXPONENTS_SUM_MAX)
        return refuse("code blocks of 2^" + std::to_string(header.xcb) + " x 2^" + std::to_string(header.ycb));
    if ((header.style & (STYLE_HT | STYLE_MIXED)) != STYLE_HT) return refuse("code-block style " + hex(header.style) + ": not every block is HT");
    if (header.transform != WAVELET_REVERSIBLE)
        return refuse("transformation " + std::to_string(header.transform) + ", the irreversible 9/7 or reserved; the reversible 5/3 is decoded");
    if (!header.has_precincts) {
        header.precincts.fill(PRECINCTS_DEFAULT);
        return Result::success();
    }
    if (!body.has(header.levels + 1))
        return refuse("COD names " + std::to_string(body.remaining()) + " precinct sizes for " + std::to_string(header.levels + 1) + " resolutions");
    for (std::uint32_t r = 0; r <= header.levels; ++r) header.precincts[r] = static_cast<std::uint8_t>(body.u8());
    return Result::success();
}

/// QCD (T.800 A.6.4): no quantization, and each band's exponent. `length` is Lqcd.
Result read_qcd (Bytes body, std::uint32_t length, Header& header)
{
    if (!body.has(1)) return refuse("a QCD marker of Lqcd " + std::to_string(length) + " without Sqcd");
    const std::uint32_t sqcd = body.u8();
    if ((sqcd & SQCD_STYLE) != 0) return refuse("quantization style " + std::to_string(sqcd & SQCD_STYLE) + "; the reversible path has none");
    header.guard_bits = sqcd >> SQCD_GUARD_SHIFT;
    const std::size_t count = body.remaining();
    if (count > header.exponents.size()) return refuse("QCD of " + std::to_string(count) + " bands");
    for (std::size_t band = 0; band < count; ++band) header.exponents[band] = static_cast<std::uint8_t>(body.u8() >> SPQCD_EXPONENT_SHIFT);
    header.quantized_bands = static_cast<std::uint32_t>(count);   // checked against COD by read_header
    return Result::success();
}

/// One precinct a resolution (T.800 B.6): each resolution within one precinct of 2^PPx x 2^PPy. At the full
/// resolution PPx and PPy are at most 15, so this holds each side of the frame to 2^15 samples and every size
/// derived from SIZ, counted in 64 bits, to its bound.
Result check_precincts (const Header& header)
{
    for (std::uint32_t r = 0; r <= header.levels; ++r) {
        const std::uint32_t ppx = header.precincts[r] & PRECINCT_EXPONENT_MASK, ppy = header.precincts[r] >> PRECINCT_EXPONENT_BITS;
        const SIMD::Detail::ResolutionRange columns = SIMD::Detail::resolution_range(header.x0, header.x1, header.levels - r);
        const SIMD::Detail::ResolutionRange rows    = SIMD::Detail::resolution_range(header.y0, header.y1, header.levels - r);
        const auto rx0 = static_cast<std::int64_t>(columns.first), rx1 = static_cast<std::int64_t>(columns.end);
        const auto ry0 = static_cast<std::int64_t>(rows.first), ry1 = static_cast<std::int64_t>(rows.end);
        const std::int64_t across = ceil_div(rx1, std::int64_t{1} << ppx) - floor_div(rx0, std::int64_t{1} << ppx);
        const std::int64_t down = ceil_div(ry1, std::int64_t{1} << ppy) - floor_div(ry0, std::int64_t{1} << ppy);
        if (rx1 > rx0 && ry1 > ry0 && (across > 1 || down > 1))
            return refuse("resolution " + std::to_string(r) + " of " + std::to_string(rx1 - rx0) + " x " + std::to_string(ry1 - ry0) +
                          " samples in more than one precinct: " + std::to_string(across) + " x " + std::to_string(down) + " precincts of 2^" +
                          std::to_string(ppx) + " x 2^" + std::to_string(ppy));
    }
    return Result::success();
}

/// The main header up to the first SOT, its fields checked against T.800's limits and the subset decoded.
Result read_header (std::span<const std::uint8_t> codestream, Header& header)
{
    // A code block's segment is kept at a 32-bit offset into the tile's data, on the CPU and on the GPU, so a codestream
    // those offsets cannot address is refused before any is kept.
    if (std::uint64_t {codestream.size()} > CODESTREAM_BYTES_MAX) {
        return refuse("a codestream of " + std::to_string(codestream.size()) + " bytes, past the " + std::to_string(CODESTREAM_BYTES_MAX) +
                      " a code block's 32-bit offset addresses");
    }
    Bytes bytes {codestream};
    if (!bytes.has(MARKER_BYTES)) return refuse("no SOC marker in its " + std::to_string(codestream.size()) + " bytes");
    const std::uint32_t first = bytes.u16();
    if (first != SOC) return refuse("no SOC marker at its start: " + hex(first));
    bool has_siz = false, has_cod = false, has_qcd = false;
    while (true) {
        if (!bytes.has(MARKER_BYTES)) return refuse("its main header ends at byte " + std::to_string(bytes.at) + " before an SOT marker");
        const std::size_t marker_start = bytes.at;
        const std::uint32_t marker = bytes.u16();
        if (marker == SOT) { header.tile_part = marker_start; break; }
        if (!bytes.has(MARKER_BYTES)) return refuse("marker " + hex(marker) + " has no length");
        const std::uint32_t length = bytes.u16();
        if (length < MARKER_BYTES || !bytes.has(length - MARKER_BYTES))
            return refuse("marker " + hex(marker) + " of length " + std::to_string(length) + " runs past its end");
        const Bytes body {codestream.subspan(bytes.at, length - MARKER_BYTES)};
        bytes.at += length - MARKER_BYTES;
        if (!has_siz && marker != SIZ) return refuse("marker " + hex(marker) + " before SIZ");
        Result read = Result::success();
        switch (marker) {
            case SIZ: read = read_siz(body, length, header); has_siz = true; break;
            case COD: read = read_cod(body, length, header); has_cod = true; break;
            case QCD: read = read_qcd(body, length, header); has_qcd = true; break;
            case CAP: case CPF: case COM: case TLM: case PLM: case CRG:
                break;   // nothing the decode needs: COD's style says every block is HT
            case COC: case QCC: case RGN: case POC: case PPM:
                return refuse("marker " + hex(marker) + ", which this decoder does not read");
            default:
                return refuse("unknown marker " + hex(marker) + " in the main header");
        }
        if (read.failed()) return read;
    }
    if (!has_siz || !has_cod || !has_qcd)
        return refuse(std::string("a main header without") + (has_siz ? "" : " SIZ") + (has_cod ? "" : " COD") + (has_qcd ? "" : " QCD"));
    if (header.quantized_bands != BANDS_A_LEVEL * header.levels + 1)
        return refuse("QCD of " + std::to_string(header.quantized_bands) + " bands for " + std::to_string(header.levels) + " levels");
    return check_precincts(header);
}

// ---------------------------------------------------------------------------------------------------------------
// Tier 2.
// ---------------------------------------------------------------------------------------------------------------

/// One band of a component (T.800 B.5) and its code-block grid (B.7): its rectangle in band coordinates, where
/// its first sample lies in the component's plane, its Kmax, and its blocks, numbered from `first_block`.
struct Band {
    std::int64_t  x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    std::uint32_t plane_x = 0, plane_y = 0;
    std::uint32_t kmax = 0, xcb = 0, ycb = 0;
    std::uint32_t across = 0, down = 0, first_block = 0;
    std::uint32_t inclusion = 0, msbs = 0;   // its tag trees' first nodes
};

/// One code block as tier 2 leaves it.
struct Block {
    std::uint32_t lblock = LBLOCK_INITIAL;
    std::uint32_t missing_msbs = 0;
    std::uint32_t offset = 0, length = 0;
    bool          included = false;
};

/// A tag tree's node (T.800 B.10.2): the lower bound found so far, and the value once known.
struct Node {
    std::uint32_t low = 0, value = TREE_UNKNOWN;
    std::uint32_t parent = NO_NODE;
};

/// The bits of a packet header (T.800 B.10.1): most significant first; after a byte 0xFF, the next gives its 7 low.
struct HeaderBits {
    std::span<const std::uint8_t> data;
    std::size_t   at = 0;
    std::uint32_t byte = 0, left = 0;
    bool          after_ff = false;
    [[nodiscard]] bool bit (std::uint32_t& value) noexcept
    {
        if (left == 0) {
            if (at >= data.size()) return false;
            left = after_ff ? BITS_AFTER_STUFF : BYTE_BITS;
            byte = data[at++];
            after_ff = byte == BIT_STUFF_BYTE;
        }
        --left;
        value = (byte >> left) & 1;
        return true;
    }
    [[nodiscard]] bool bits (std::uint32_t count, std::uint32_t& value) noexcept
    {
        value = 0;
        for (std::uint32_t taken = 0; taken < count; ++taken) {
            std::uint32_t next = 0;
            const bool has_bit = bit(next);
            if (!has_bit) return false;
            value = (value << 1) | next;
        }
        return true;
    }
    /// The header's end: a byte 0xFF read last is followed by the byte stuffed after it, which the header owns.
    [[nodiscard]] bool align () noexcept
    {
        left = 0;
        if (after_ff) {
            if (at >= data.size()) return false;
            ++at;
            after_ff = false;
        }
        return true;
    }
};

/// What a thread keeps between frames: the bands, blocks and tag trees of tier 2, and the planes.
struct Scratch {
    std::vector<Band>         bands;      // a component's, LL first, then HL, LH, HH from the lowest resolution up
    std::vector<std::uint32_t> resolution_bands;   // each resolution's first band, and one past the last
    std::vector<Block>        blocks;     // every component's, component after component
    std::vector<Node>         nodes;      // every component's tag trees
    std::vector<std::int32_t> planes;     // the components' samples, plane after plane
    std::vector<std::array<std::uint32_t, 2>> packet_blocks;   // a packet's included blocks and their lengths
};

/// Adds a tag tree over a grid of `across` x `down` leaves, its leaves first in raster order, then each level
/// above, to the root; returns its first node.
std::uint32_t add_tree (std::vector<Node>& nodes, std::uint32_t across, std::uint32_t down)
{
    const auto first = static_cast<std::uint32_t>(nodes.size());
    std::uint32_t level_first = first;
    while (true) {
        const std::uint32_t count = across * down;
        nodes.resize(nodes.size() + count);
        if (count == 1) break;
        const std::uint32_t parent_first = level_first + count;
        const std::uint32_t parent_across = (across + 1) / 2;
        for (std::uint32_t row = 0; row < down; ++row)
            for (std::uint32_t column = 0; column < across; ++column)
                nodes[level_first + row * across + column].parent = parent_first + (row / 2) * parent_across + column / 2;
        level_first = parent_first;
        across = parent_across;
        down = (down + 1) / 2;
    }
    return first;
}

/// Decodes a tag tree's leaf against `threshold` (T.800 B.10.2), root first: true when its value is below it.
[[nodiscard]] bool decode_tree (std::vector<Node>& nodes, std::uint32_t leaf, std::uint32_t threshold, HeaderBits& bits, bool& is_below)
{
    std::array<std::uint32_t, TREE_DEPTH_MAX> path;
    std::uint32_t depth = 0;
    for (std::uint32_t node = leaf; node != NO_NODE; node = nodes[node].parent) path[depth++] = node;
    std::uint32_t low = 0;
    while (depth > 0) {
        Node& node = nodes[path[--depth]];
        if (low > node.low) node.low = low; else low = node.low;
        while (low < threshold && low < node.value) {
            std::uint32_t bit = 0;
            const bool has_bit = bits.bit(bit);
            if (!has_bit) return false;
            if (bit) node.value = low; else ++low;
        }
        node.low = low;
    }
    is_below = nodes[leaf].value < threshold;
    return true;
}

/// The codewords of the number of coding passes (T.800 Table B.4), a row each: a suffix of `bits` bits adds to
/// `first` passes, and a suffix of all ones, below the last row, goes on to the next row.
struct PassCode { std::uint32_t bits, first; };
constexpr std::array<PassCode, 5> PASS_CODES {{{1, 1}, {1, 2}, {2, 3}, {5, 6}, {7, 37}}};

/// The number of coding passes (T.800 Table B.4).
[[nodiscard]] bool read_passes (HeaderBits& bits, std::uint32_t& passes)
{
    for (const PassCode& code : PASS_CODES) {
        std::uint32_t value = 0;
        const bool has_bits = bits.bits(code.bits, value);
        if (!has_bits) return false;
        passes = code.first + value;
        if (value != (1u << code.bits) - 1) return true;
    }
    return true;   // the last row's suffix of all ones, its largest count
}

std::uint32_t floor_log2 (std::uint32_t value) noexcept
{
    std::uint32_t log = 0;
    while (value > 1) {
        value >>= 1;
        ++log;
    }
    return log;
}

/// A resolution's code-block exponent (T.800 B.7): COD's, at most the precinct's exponent, and above resolution
/// 0, whose band is the resolution itself, at most one below it, since each band there is half the resolution.
std::uint32_t block_exponent (std::uint32_t cod_exponent, std::uint32_t precinct_exponent, std::uint32_t resolution) noexcept
{
    std::uint32_t limit = precinct_exponent;
    if (resolution > 0 && limit > 0) limit -= 1;
    return std::min(cod_exponent, limit);
}

/// Lays out one component's bands and their code-block grids, and the tag trees of every component.
Result lay_out (const Header& header, Scratch& scratch)
{
    // Pre: read_header has held every resolution to one precinct, so each side is at most 2^15 samples and no
    // count below passes 32 bits.
    scratch.bands.clear();
    scratch.resolution_bands.clear();
    const std::int64_t tx0 = header.x0, ty0 = header.y0, tx1 = header.x1, ty1 = header.y1;
    const std::uint32_t levels = header.levels;
    std::uint32_t blocks = 0;
    for (std::uint32_t r = 0; r <= levels; ++r) {
        scratch.resolution_bands.push_back(static_cast<std::uint32_t>(scratch.bands.size()));
        const std::uint32_t xcb = block_exponent(header.xcb, header.precincts[r] & PRECINCT_EXPONENT_MASK, r);
        const std::uint32_t ycb = block_exponent(header.ycb, header.precincts[r] >> PRECINCT_EXPONENT_BITS, r);
        const std::uint32_t level = r == 0 ? levels : levels - r + 1;   // n_b
        const std::int64_t band_scale = std::int64_t{1} << level, half = band_scale / 2;
        // The low samples' count at this level, where the high bands' samples start in the plane.
        const SIMD::Detail::ResolutionRange low_columns = SIMD::Detail::resolution_range(header.x0, header.x1, level);
        const SIMD::Detail::ResolutionRange low_rows    = SIMD::Detail::resolution_range(header.y0, header.y1, level);
        const auto low_across = static_cast<std::uint32_t>(low_columns.end - low_columns.first);
        const auto low_down = static_cast<std::uint32_t>(low_rows.end - low_rows.first);
        const std::uint32_t first_kind = r == 0 ? BAND_LL : BAND_HL, last_kind = r == 0 ? BAND_LL : BAND_HH;
        for (std::uint32_t kind = first_kind; kind <= last_kind; ++kind) {
            const bool high_x = (kind & BAND_HIGH_X) != 0, high_y = (kind & BAND_HIGH_Y) != 0;
            const std::int64_t x_offset = high_x ? half : 0, y_offset = high_y ? half : 0;
            Band band;
            band.x0 = ceil_div(tx0 - x_offset, band_scale); band.x1 = ceil_div(tx1 - x_offset, band_scale);
            band.y0 = ceil_div(ty0 - y_offset, band_scale); band.y1 = ceil_div(ty1 - y_offset, band_scale);
            band.plane_x = high_x ? low_across : 0;
            band.plane_y = high_y ? low_down : 0;
            const std::uint32_t index = r == 0 ? 0 : BANDS_A_LEVEL * (r - 1) + kind;   // QCD's order (T.800 A.6.4)
            band.kmax = header.guard_bits + header.exponents[index] - 1;   // Mb (T.800 E.1.1.1)
            if (header.guard_bits + header.exponents[index] == 0 || band.kmax > Detail::KMAX_MAX)
                return refuse("band " + std::to_string(index) + " of " + std::to_string(band.kmax) + " bit-planes, above " + std::to_string(Detail::KMAX_MAX));
            band.xcb = xcb; band.ycb = ycb;
            if (band.x1 > band.x0 && band.y1 > band.y0) {
                band.across = static_cast<std::uint32_t>(ceil_div(band.x1, std::int64_t{1} << xcb) - floor_div(band.x0, std::int64_t{1} << xcb));
                band.down = static_cast<std::uint32_t>(ceil_div(band.y1, std::int64_t{1} << ycb) - floor_div(band.y0, std::int64_t{1} << ycb));
            }
            band.first_block = blocks;
            blocks += band.across * band.down;
            scratch.bands.push_back(band);
        }
    }
    scratch.resolution_bands.push_back(static_cast<std::uint32_t>(scratch.bands.size()));
    // Every component's blocks and tag trees, all fresh for this frame.
    scratch.blocks.assign(std::size_t{blocks} * header.components, Block {});
    scratch.nodes.clear();
    for (std::uint32_t component = 0; component < header.components; ++component)
        for (Band& band : scratch.bands) {
            if (band.across == 0 || band.down == 0) continue;
            const std::uint32_t inclusion = add_tree(scratch.nodes, band.across, band.down);
            const std::uint32_t msbs = add_tree(scratch.nodes, band.across, band.down);
            if (component == 0) { band.inclusion = inclusion; band.msbs = msbs; }
        }
    return Result::success();
}

/// The geometry of block `index` of `band`: its rectangle in band coordinates.
struct BlockRect { std::int64_t x0, y0, x1, y1; };
BlockRect rect_of (const Band& band, std::uint32_t index) noexcept
{
    const std::int64_t column = floor_div(band.x0, std::int64_t{1} << band.xcb) + index % band.across;
    const std::int64_t row = floor_div(band.y0, std::int64_t{1} << band.ycb) + index / band.across;
    return {std::max(band.x0, column << band.xcb), std::max(band.y0, row << band.ycb),
            std::min(band.x1, (column + 1) << band.xcb), std::min(band.y1, (row + 1) << band.ycb)};
}

/// Where a packet's state lies in the scratch: its component's first block and first tag-tree node, and the
/// component and resolution its refusals name.
struct PacketPlace {
    std::uint32_t component = 0, resolution = 0;
    std::size_t   first_block = 0;
    std::uint32_t first_node = 0;
};

Result truncated_header (const PacketPlace& place)
{
    return refuse("a packet header of component " + std::to_string(place.component) + ", resolution " + std::to_string(place.resolution) +
                  " runs past the tile's data");
}

/// One code block's part of a packet header (T.800 B.10.4 to B.10.7, T.814 B.3): its inclusion, then on its
/// first inclusion its missing bit-planes, its pass count, Lblock's increment and its segment's length.
/// `included` says whether the packet holds a segment of the block, `length` bytes long.
Result read_block_header (Scratch& scratch, const PacketPlace& place, const Band& band, std::uint32_t index, HeaderBits& bits,
                          bool& included, std::uint32_t& length)
{
    Block& block = scratch.blocks[place.first_block + band.first_block + index];
    bool is_included = false;
    if (!block.included) {   // its first inclusion, through the tag tree
        const bool has_bits = decode_tree(scratch.nodes, place.first_node + band.inclusion + index, INCLUSION_THRESHOLD, bits, is_included);
        if (!has_bits) return truncated_header(place);
    } else {
        std::uint32_t bit = 0;
        const bool has_bit = bits.bit(bit);
        if (!has_bit) return truncated_header(place);
        is_included = bit != 0;
    }
    included = is_included;
    if (!is_included) return Result::success();
    if (block.included)
        return refuse("code block " + std::to_string(band.first_block + index) + " of component " + std::to_string(place.component) +
                      " included twice in one quality layer");
    block.included = true;
    bool known = false;
    const std::uint32_t leaf = place.first_node + band.msbs + index;
    const bool has_msbs = decode_tree(scratch.nodes, leaf, TREE_UNKNOWN, bits, known);
    if (!has_msbs) return truncated_header(place);
    std::uint32_t passes = 0;
    const bool has_passes = read_passes(bits, passes);
    if (!has_passes) return truncated_header(place);
    std::uint32_t more = 0;
    do {   // Lblock's comma code (T.800 B.10.7.1)
        const bool has_bit = bits.bit(more);
        if (!has_bit) return truncated_header(place);
        block.lblock += more;
    } while (more != 0 && block.lblock < LENGTH_BITS_MAX);
    // T.814 B.3: placeholder passes come in threes before the HT set, each adding a missing bit-plane; the HT set
    // decoded is its cleanup pass alone.
    const std::uint32_t placeholders = (passes - 1) / HT_SET_PASSES;
    const std::uint32_t real_passes = passes - HT_SET_PASSES * placeholders;
    if (real_passes > 1)
        return refuse("a code block of " + std::to_string(real_passes) + " HT passes; its refinement passes are not decoded");
    const std::uint32_t length_bits = block.lblock + floor_log2(HT_SET_PASSES * placeholders + 1);
    if (length_bits > LENGTH_BITS_MAX) return refuse("a code-block length of " + std::to_string(length_bits) + " bits");
    std::uint32_t segment_length = 0;
    const bool has_length = bits.bits(length_bits, segment_length);
    if (!has_length) return truncated_header(place);
    block.missing_msbs = scratch.nodes[leaf].value + placeholders;
    if (block.missing_msbs >= band.kmax)
        return refuse(std::to_string(block.missing_msbs) + " missing bit-planes in a band of " + std::to_string(band.kmax));
    length = segment_length;
    return Result::success();
}

/// The blocks a present packet includes, in its header's order (T.800 B.10), each with its segment's length.
Result read_included_blocks (Scratch& scratch, const PacketPlace& place, HeaderBits& bits)
{
    for (std::uint32_t band_index = scratch.resolution_bands[place.resolution]; band_index < scratch.resolution_bands[place.resolution + 1]; ++band_index) {
        const Band& band = scratch.bands[band_index];
        for (std::uint32_t index = 0; index < band.across * band.down; ++index) {
            bool included = false;
            std::uint32_t length = 0;
            const Result read = read_block_header(scratch, place, band, index, bits, included, length);
            if (read.failed()) return read;
            if (included) scratch.packet_blocks.push_back({band.first_block + index, length});
        }
    }
    return Result::success();
}

/// One packet (T.800 B.9 and B.10, T.814 B.3): its header read, each block it includes given its cleanup
/// segment's place in the tile's data, the data passed over.
Result read_packet (const Header& header, Scratch& scratch, std::uint32_t component, std::uint32_t resolution,
                    std::span<const std::uint8_t> data, std::size_t& at)
{
    const PacketPlace place {.component = component, .resolution = resolution,
                             .first_block = std::size_t{component} * (scratch.blocks.size() / header.components),
                             .first_node = component * static_cast<std::uint32_t>(scratch.nodes.size() / header.components)};
    const bool has_sop = header.sop && data.size() - at >= SOP_BYTES && marker_at(data, at) == SOP;
    if (has_sop) at += SOP_BYTES;
    HeaderBits bits {.data = data, .at = at};
    std::uint32_t present = 0;
    const bool has_bit = bits.bit(present);
    if (!has_bit) return truncated_header(place);
    scratch.packet_blocks.clear();
    if (present != 0) {
        const Result read = read_included_blocks(scratch, place, bits);
        if (read.failed()) return read;
    }
    const bool is_aligned = bits.align();
    if (!is_aligned) return truncated_header(place);
    at = bits.at;
    if (header.eph) {
        const std::uint32_t marker = marker_at(data, at);
        if (marker != EPH)
            return refuse("a packet of component " + std::to_string(component) + ", resolution " + std::to_string(resolution) +
                          " without the EPH marker COD promises: " + hex(marker) + " at byte " + std::to_string(at) + " of the tile's data");
        at += MARKER_BYTES;
    }
    // The packet's body: each included block's segment, in the header's order.
    for (const auto& [index, length] : scratch.packet_blocks) {
        if (data.size() - at < length)
            return refuse("a code block's " + std::to_string(length) + " bytes run past the tile's data, of which " + std::to_string(data.size() - at) + " remain");
        Block& block = scratch.blocks[place.first_block + index];
        block.offset = static_cast<std::uint32_t>(at);
        block.length = length;
        at += length;
    }
    return Result::success();
}

/// The tile's packets in its progression order (T.800 B.12), one layer and one precinct a resolution, so each
/// order is a nest of resolution and component loops.
Result read_packets (const Header& header, Scratch& scratch, std::span<const std::uint8_t> data)
{
    std::size_t at = 0;
    const std::uint32_t resolutions = header.levels + 1;
    const bool component_first = header.progression >= PROGRESSION_PCRL;
    for (std::uint32_t outer = 0; outer < (component_first ? header.components : resolutions); ++outer)
        for (std::uint32_t inner = 0; inner < (component_first ? resolutions : header.components); ++inner) {
            const Result read = component_first ? read_packet(header, scratch, outer, inner, data, at)
                                                : read_packet(header, scratch, inner, outer, data, at);
            if (read.failed()) return read;
        }
    return Result::success();
}

/// The tile-part (T.800 A.4.2): the one SOT, its markers to SOD, and its data's bytes.
Result read_tile_part (std::span<const std::uint8_t> codestream, const Header& header, std::span<const std::uint8_t>& data)
{
    Bytes bytes {codestream, header.tile_part + MARKER_BYTES};
    if (!bytes.has(LSOT)) return refuse("an SOT marker cut short: " + std::to_string(bytes.remaining()) + " of its " + std::to_string(LSOT) + " bytes");
    const std::uint32_t lsot = bytes.u16();
    if (lsot != LSOT) return refuse("an SOT marker of Lsot " + std::to_string(lsot) + "; it is " + std::to_string(LSOT));
    const std::uint32_t tile = bytes.u16(), length = bytes.u32(), part = bytes.u8(), parts = bytes.u8();
    if (tile != 0 || part != 0 || parts > 1) return refuse("tile " + std::to_string(tile) + ", part " + std::to_string(part) + " of " +
                                                           std::to_string(parts) + "; one tile in one tile-part is decoded");
    std::size_t end = codestream.size();
    if (length != 0) {
        if (length < PSOT_MIN || codestream.size() - header.tile_part < length)
            return refuse("an SOT of Psot " + std::to_string(length) + ", outside " + std::to_string(PSOT_MIN) + " to the " +
                          std::to_string(codestream.size() - header.tile_part) + " bytes from its SOT to the codestream's end");
        end = header.tile_part + length;
    } else {   // to EOC, past any zero padding
        while (end > 0 && codestream[end - 1] == 0) --end;
        const std::uint32_t last = end < MARKER_BYTES ? 0 : marker_at(codestream, end - MARKER_BYTES);
        if (last != EOC) return refuse("no EOC marker at its end: its last two bytes before any zero padding read " + hex(last));
        end -= MARKER_BYTES;
    }
    while (true) {
        if (bytes.at + MARKER_BYTES > end) return refuse("its tile-part ends at byte " + std::to_string(end) + " before SOD");
        const std::uint32_t marker = bytes.u16();
        if (marker == SOD) break;
        if (bytes.at + MARKER_BYTES > end) return refuse("marker " + hex(marker) + " has no length");
        const std::uint32_t marker_length = bytes.u16();
        if (marker_length < MARKER_BYTES || bytes.at + marker_length - MARKER_BYTES > end)
            return refuse("marker " + hex(marker) + " of length " + std::to_string(marker_length) + " runs past its tile-part");
        if (marker != COM && marker != PLT) return refuse("marker " + hex(marker) + " in a tile-part header, which this decoder does not read");
        bytes.at += marker_length - MARKER_BYTES;
    }
    data = codestream.subspan(bytes.at, end - bytes.at);
    // After the tile-part: EOC, or another tile-part.
    if (length != 0 && marker_at(codestream, end) == SOT) return refuse("a second tile-part at byte " + std::to_string(end));
    return Result::success();
}

Scratch& thread_scratch ()
{
    thread_local Scratch scratch;
    return scratch;
}

/// The main header, and the subset this decoder writes: three 8-bit unsigned components joined by the reversible
/// color transform.
Result read_decoded_header (std::span<const std::uint8_t> codestream, Header& header)
{
    const Result read = read_header(codestream, header);
    if (read.failed()) return read;
    if (header.components != COMPONENTS || header.mct != MCT_REVERSIBLE || header.depth != DEPTH_DECODED || header.is_signed)
        return refuse(std::to_string(header.components) + " components of " + std::to_string(header.depth) + " bits" +
                      (header.is_signed ? ", signed," : "") + (header.mct == MCT_REVERSIBLE ? "" : " without the color transform") +
                      "; three 8-bit unsigned components joined by the reversible color transform are decoded");
    return Result::success();
}

/// The samples of a frame's planes, its components' together, counted in 64 bits.
std::uint64_t plane_samples (const Header& header) noexcept
{
    return std::uint64_t{header.x1 - header.x0} * (header.y1 - header.y0) * COMPONENTS;
}

/// Reads the tile-part of `header`'s frame to its code blocks, in `layout`.
Result lay_out_frame (std::span<const std::uint8_t> codestream, const Header& header, Detail::FrameLayout& layout)
{
    // Pre: the caller has bounded plane_samples(header) by its own size, so tier 2 allocates only for a frame it
    // can take, and every size below, at most 3 x 2^30 samples, fits a 32-bit size_t.
    std::span<const std::uint8_t> data;
    Result read = read_tile_part(codestream, header, data);
    if (read.failed()) return read;

    // Tier 2: every packet's header, so every block's segment is known.
    Scratch& scratch = thread_scratch();
    read = lay_out(header, scratch);
    if (read.failed()) return read;
    read = read_packets(header, scratch, data);
    if (read.failed()) return read;

    // Each block's size, segment and place in its component's plane.
    layout.width = header.x1 - header.x0;
    layout.height = header.y1 - header.y0;
    layout.x0 = header.x0;
    layout.y0 = header.y0;
    layout.levels = header.levels;
    layout.components = COMPONENTS;
    layout.blocks.clear();
    const std::size_t samples = std::size_t{layout.width} * layout.height;
    const auto data_offset = static_cast<std::uint32_t>(data.data() - codestream.data());
    const std::size_t blocks_a_component = scratch.blocks.size() / COMPONENTS;
    for (std::uint32_t component = 0; component < COMPONENTS; ++component)
        for (const Band& band : scratch.bands)
            for (std::uint32_t index = 0; index < band.across * band.down; ++index) {
                const Block& block = scratch.blocks[component * blocks_a_component + band.first_block + index];
                const BlockRect rect = rect_of(band, index);
                const std::size_t top = band.plane_y + static_cast<std::size_t>(rect.y0 - band.y0);
                const std::size_t left = band.plane_x + static_cast<std::size_t>(rect.x0 - band.x0);
                const bool has_bytes = block.included && block.length > 0;
                layout.blocks.push_back({.width = static_cast<std::uint32_t>(rect.x1 - rect.x0), .height = static_cast<std::uint32_t>(rect.y1 - rect.y0),
                                         .missing_msbs = block.missing_msbs, .kmax = band.kmax,
                                         .offset = has_bytes ? data_offset + block.offset : 0, .length = has_bytes ? block.length : 0,
                                         .first_sample = component * samples + top * layout.width + left});
            }
    return Result::success();
}

Result decode (std::span<const std::uint8_t> codestream, std::span<std::uint8_t> pixels, SIMD::PixelLayout pixel_layout)
{
    const std::uint32_t channels = SIMD::channels_of(pixel_layout);
    if (pixel_layout != SIMD::PixelLayout::RGB && pixel_layout != SIMD::PixelLayout::RGBA)
        return refuse(std::to_string(channels) + " channels; " + std::to_string(SIMD::channels_of(SIMD::PixelLayout::RGB)) + " (RGB) or " +
                      std::to_string(SIMD::channels_of(SIMD::PixelLayout::RGBA)) + " (RGBA) are written");
    // 1. The headers, and the frame's size, counted in 64 bits, against the caller's pixels and the planes' most,
    // before anything sized from SIZ is allocated.
    Header header;
    Result read = read_decoded_header(codestream, header);
    if (read.failed()) return read;
    const std::uint32_t width = header.x1 - header.x0, height = header.y1 - header.y0;
    const std::uint64_t pixel_bytes = std::uint64_t{width} * height * channels;
    if (pixel_bytes != pixels.size())
        return refuse("pixels of " + std::to_string(pixels.size()) + " bytes for a " + std::to_string(width) + " x " + std::to_string(height) +
                      " frame of " + std::to_string(channels) + " channels, which takes " + std::to_string(pixel_bytes) + " bytes");
    Scratch& scratch = thread_scratch();
    if (plane_samples(header) > scratch.planes.max_size())
        return out_of_memory("a " + std::to_string(width) + " x " + std::to_string(height) + " frame's " + std::to_string(plane_samples(header)) +
                             " plane samples, above the " + std::to_string(scratch.planes.max_size()) + " its working memory holds");

    // 2. Tier 2, to every block's segment and place.
    thread_local Detail::FrameLayout layout;
    read = lay_out_frame(codestream, header, layout);
    if (read.failed()) return read;
    const std::size_t samples = std::size_t{width} * height;   // within the planes' most, checked above

    // 3. Each block decoded into its place in its component's plane, a block no packet includes left as zeros.
    scratch.planes.resize(samples * COMPONENTS);
    for (const Detail::CodeBlock& block : layout.blocks) {
        std::int32_t* first = scratch.planes.data() + block.first_sample;
        if (block.length == 0) {
            for (std::uint32_t row = 0; row < block.height; ++row) std::fill_n(first + std::size_t{row} * width, block.width, 0);
            continue;
        }
        read = Detail::decode_cleanup(codestream.subspan(block.offset, block.length), block.missing_msbs, block.kmax,
                                      block.width, block.height, first, width);
        if (read.failed()) return read;
    }
    // 4. Each component's inverse wavelet (T.800 F.3), in place.
    for (std::uint32_t component = 0; component < COMPONENTS; ++component) {
        read = SIMD::inverse_reversible_53({.samples = std::span(scratch.planes.data() + component * samples, samples), .width = width,
                                            .height = height, .x0 = layout.x0, .y0 = layout.y0}, layout.levels);
        if (read.failed()) return read;
    }
    // 5. The inverse color transform and level shift (T.800 G.2.2, G.1.2), into the caller's pixels.
    const std::span<const std::int32_t> all(scratch.planes);
    return SIMD::inverse_reversible_color(all.subspan(0, samples), all.subspan(samples, samples), all.subspan(2 * samples, samples),
                                           pixels, pixel_layout);
}

} // namespace

Result Detail::read_frame (std::span<const std::uint8_t> codestream, std::uint64_t samples_max, FrameLayout& layout) noexcept
{
    try {
        Header header;
        const Result read = read_decoded_header(codestream, header);
        if (read.failed()) return read;
        if (plane_samples(header) > samples_max)
            return refuse("a " + std::to_string(header.x1 - header.x0) + " x " + std::to_string(header.y1 - header.y0) + " frame of " +
                          std::to_string(plane_samples(header)) + " plane samples, above the " + std::to_string(samples_max) + " its planes may hold");
        return lay_out_frame(codestream, header, layout);
    } catch (const std::bad_alloc&) {
        return out_of_memory("its code blocks could not be allocated");
    } catch (const std::length_error&) {
        return out_of_memory("its code blocks pass what a vector holds");
    }
}

Result read_frame_info (std::span<const std::uint8_t> codestream, FrameInfo& info) noexcept
{
    try {
        Header header;
        const Result read = read_header(codestream, header);
        if (read.failed()) return read;
        info = {.width = header.x1 - header.x0, .height = header.y1 - header.y0, .components = header.components,
                .bit_depth = header.depth, .levels = header.levels};
        return Result::success();
    } catch (const std::bad_alloc&) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, "HTJ2K codestream: out of memory");
    } catch (const std::length_error&) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, "HTJ2K codestream: a refusal's text passes what a string holds");
    }
}

Result decode_frame (std::span<const std::uint8_t> codestream, std::span<std::uint8_t> pixels, SIMD::PixelLayout pixel_layout) noexcept
{
    try {
        return decode(codestream, pixels, pixel_layout);
    } catch (const std::bad_alloc&) {
        return out_of_memory("its working memory could not be allocated");
    } catch (const std::length_error&) {
        return out_of_memory("its working memory passes what a vector holds");
    }
}

} // namespace Htj2k
} // namespace Iris
