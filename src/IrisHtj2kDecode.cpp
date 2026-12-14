/**
 * @file IrisHtj2kDecode.cpp
 * @brief A lossless HTJ2K frame decoded to 8-bit RGB: its codestream's markers (T.800 Annex A), its packets
 * (tier 2, T.800 Annex B with T.814's HT segments), each code block (IrisHtj2kBlock.cpp), then the inverse 5/3
 * wavelet and the inverse reversible colour transform (IrisHtj2kTransforms.cpp).
 *
 * RTM Codestream_01, Tier2_01, FrameDecode_01
 *
 * The subset decoded is the one whole-slide DICOM frames use, the rest refused by name (ARCHITECTURE.md §2,
 * ScopeQuestion_4): one tile in one tile-part, one quality layer, one precinct a resolution, the reversible 5/3
 * wavelet, three 8-bit unsigned components joined by the reversible colour transform, HT code blocks of a
 * cleanup pass alone, any number of decomposition levels, any progression order, SOP and EPH markers or none.
 *
 * Each code block is decoded straight into its band's place in its component's plane, in the layout
 * Iris::SIMD::inverse_reversible_53 reads (IrisHtj2k.hpp, WaveletPlane), so no sample is copied between the
 * stages. The planes and the tier-2 state are each thread's own and kept between frames, so a thread decoding
 * a slide's frames allocates only for its first.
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
constexpr std::uint8_t  STYLE_HT = 0x40, STYLE_MIXED = 0x80;   // COD's code-block style (T.814 A.2)
constexpr std::uint32_t COMPONENTS = 3;                       // the components this decoder writes as RGB
// COD's progression orders (T.800 Table A.16): LRCP, RLCP and RPCL loop resolutions first, PCRL and CPRL components.
constexpr std::uint32_t PROGRESSION_PCRL = 3, PROGRESSION_CPRL = 4;
constexpr std::uint32_t RESOLUTIONS_MAX = SIMD::WAVELET_LEVELS_MAX + 1;           // a resolution each level, and the lowest
constexpr std::uint32_t BANDS_MAX = 3 * SIMD::WAVELET_LEVELS_MAX + 1;             // three detail bands a level, and the lowest

Result refuse (const std::string& why)
{
    return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT, "HTJ2K codestream: " + why);
}

std::string hex (std::uint32_t value)
{
    static constexpr char DIGITS[] = "0123456789ABCDEF";
    std::string text = "0x";
    for (int shift = 12; shift >= 0; shift -= 4) text += DIGITS[(value >> shift) & 0xF];
    return text;
}

/// Big-endian fields of a marker segment, each read only where the bytes remain.
struct Bytes {
    std::span<const std::uint8_t> data;
    std::size_t                   at = 0;
    [[nodiscard]] bool has (std::size_t count) const noexcept { return data.size() - at >= count; }
    [[nodiscard]] std::uint32_t u8 () noexcept { return data[at++]; }
    [[nodiscard]] std::uint32_t u16 () noexcept { const std::uint32_t value = (std::uint32_t{data[at]} << 8) | data[at + 1]; at += 2; return value; }
    [[nodiscard]] std::uint32_t u32 () noexcept { const std::uint32_t high = u16(); return (high << 16) | u16(); }
};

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

/// The main header up to the first SOT, its fields checked against T.800's limits and the subset decoded.
Result read_header (std::span<const std::uint8_t> codestream, Header& header)
{
    Bytes bytes {codestream};
    if (!bytes.has(2) || bytes.u16() != SOC) return refuse("no SOC marker at its start");
    bool has_siz = false, has_cod = false, has_qcd = false;
    while (true) {
        if (!bytes.has(2)) return refuse("its main header ends before an SOT marker");
        const std::size_t marker_at = bytes.at;
        const std::uint32_t marker = bytes.u16();
        if (marker == SOT) { header.tile_part = marker_at; break; }
        if (!bytes.has(2)) return refuse("marker " + hex(marker) + " has no length");
        const std::uint32_t length = bytes.u16();
        if (length < 2 || !bytes.has(length - 2)) return refuse("marker " + hex(marker) + " of length " + std::to_string(length) + " runs past its end");
        Bytes body {codestream.subspan(bytes.at, length - 2)};
        bytes.at += length - 2;
        if (!has_siz && marker != SIZ) return refuse("marker " + hex(marker) + " before SIZ");
        switch (marker) {
            case SIZ: {   // T.800 A.5.1
                if (!body.has(36)) return refuse("a SIZ marker of " + std::to_string(length) + " bytes");
                (void)body.u16();   // Rsiz: CAP and COD say what this decoder needs
                header.x1 = body.u32(); header.y1 = body.u32(); header.x0 = body.u32(); header.y0 = body.u32();
                const std::uint32_t tile_width = body.u32(), tile_height = body.u32(), tile_x0 = body.u32(), tile_y0 = body.u32();
                header.components = body.u16();
                if (header.x0 >= header.x1 || header.y0 >= header.y1) return refuse("an empty image in SIZ");
                if (tile_width == 0 || tile_height == 0 || tile_x0 > header.x0 || tile_y0 > header.y0 ||
                    std::uint64_t{tile_x0} + tile_width < header.x1 || std::uint64_t{tile_y0} + tile_height < header.y1)
                    return refuse("an image of more than one tile");
                if (header.components == 0 || !body.has(3 * std::size_t{header.components}) || length != 38 + 3 * header.components)
                    return refuse("SIZ of " + std::to_string(header.components) + " components in " + std::to_string(length) + " bytes");
                for (std::uint32_t component = 0; component < header.components; ++component) {
                    const std::uint32_t precision = body.u8(), x_step = body.u8(), y_step = body.u8();
                    const std::uint32_t depth = (precision & 0x7F) + 1;
                    const bool is_signed = (precision & 0x80) != 0;
                    if (component == 0) { header.depth = depth; header.is_signed = is_signed; }
                    if (depth != header.depth || is_signed != header.is_signed) return refuse("components of differing depths");
                    if (x_step != 1 || y_step != 1) return refuse("a subsampled component (XRsiz " + std::to_string(x_step) + ", YRsiz " + std::to_string(y_step) + ")");
                }
                has_siz = true;
                break;
            }
            case COD: {   // T.800 A.6.1, T.814 A.2
                if (!body.has(10)) return refuse("a COD marker of " + std::to_string(length) + " bytes");
                const std::uint32_t scod = body.u8();
                header.has_precincts = (scod & 1) != 0; header.sop = (scod & 2) != 0; header.eph = (scod & 4) != 0;
                header.progression = body.u8(); header.layers = body.u16(); header.mct = body.u8();
                header.levels = body.u8(); header.xcb = body.u8() + 2; header.ycb = body.u8() + 2;
                header.style = body.u8(); header.transform = body.u8();
                if (header.progression > PROGRESSION_CPRL) return refuse("progression order " + std::to_string(header.progression));
                if (header.layers != 1) return refuse(std::to_string(header.layers) + " quality layers; one is decoded");
                if (header.levels > SIMD::WAVELET_LEVELS_MAX)
                    return refuse(std::to_string(header.levels) + " decomposition levels, above " + std::to_string(SIMD::WAVELET_LEVELS_MAX));
                if (header.xcb > 10 || header.ycb > 10 || header.xcb + header.ycb > 12)
                    return refuse("code blocks of 2^" + std::to_string(header.xcb) + " x 2^" + std::to_string(header.ycb));
                if ((header.style & (STYLE_HT | STYLE_MIXED)) != STYLE_HT) return refuse("code-block style " + hex(header.style) + ": not every block is HT");
                if (header.transform != 1) return refuse("the irreversible 9/7 wavelet; the reversible 5/3 is decoded");
                if (header.has_precincts) {
                    if (!body.has(header.levels + 1)) return refuse("COD names fewer precinct sizes than its resolutions");
                    for (std::uint32_t r = 0; r <= header.levels; ++r) header.precincts[r] = static_cast<std::uint8_t>(body.u8());
                } else {
                    header.precincts.fill(0xFF);   // 2^15 a side: one precinct a resolution
                }
                has_cod = true;
                break;
            }
            case QCD: {   // T.800 A.6.4
                if (!body.has(1)) return refuse("an empty QCD marker");
                const std::uint32_t sqcd = body.u8();
                if ((sqcd & 0x1F) != 0) return refuse("quantization style " + std::to_string(sqcd & 0x1F) + "; the reversible path has none");
                header.guard_bits = sqcd >> 5;
                const std::size_t count = body.data.size() - body.at;
                if (count > header.exponents.size()) return refuse("QCD of " + std::to_string(count) + " bands");
                for (std::size_t band = 0; band < count; ++band) header.exponents[band] = static_cast<std::uint8_t>(body.u8() >> 3);
                header.quantized_bands = static_cast<std::uint32_t>(count);   // checked against COD below
                has_qcd = true;
                break;
            }
            case CAP: case CPF: case COM: case TLM: case PLM: case CRG:
                break;   // nothing the decode needs: COD's style says every block is HT
            case COC: case QCC: case RGN: case POC: case PPM:
                return refuse("marker " + hex(marker) + ", which this decoder does not read");
            default:
                return refuse("unknown marker " + hex(marker) + " in the main header");
        }
    }
    if (!has_siz || !has_cod || !has_qcd) return refuse("a main header without SIZ, COD and QCD");
    if (header.quantized_bands != 3 * header.levels + 1)
        return refuse("QCD of " + std::to_string(header.quantized_bands) + " bands for " + std::to_string(header.levels) + " levels");
    return Result::success();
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
    std::uint32_t lblock = 3;
    std::uint32_t missing_msbs = 0;
    std::uint32_t offset = 0, length = 0;
    bool          included = false;
};

/// A tag tree's node (T.800 B.10.2): the lower bound found so far, and the value once known.
struct Node {
    std::uint32_t low = 0, value = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t parent = std::numeric_limits<std::uint32_t>::max();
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
            left = after_ff ? 7 : 8;
            byte = data[at++];
            after_ff = byte == 0xFF;
        }
        value = (byte >> --left) & 1;
        return true;
    }
    [[nodiscard]] bool bits (std::uint32_t count, std::uint32_t& value) noexcept
    {
        value = 0;
        for (std::uint32_t taken = 0; taken < count; ++taken) {
            std::uint32_t next;
            if (!bit(next)) return false;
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
    std::array<std::uint32_t, 32> path;
    std::uint32_t depth = 0;
    for (std::uint32_t node = leaf; node != std::numeric_limits<std::uint32_t>::max(); node = nodes[node].parent) path[depth++] = node;
    std::uint32_t low = 0;
    while (depth > 0) {
        Node& node = nodes[path[--depth]];
        if (low > node.low) node.low = low; else low = node.low;
        while (low < threshold && low < node.value) {
            std::uint32_t bit;
            if (!bits.bit(bit)) return false;
            if (bit) node.value = low; else ++low;
        }
        node.low = low;
    }
    is_below = nodes[leaf].value < threshold;
    return true;
}

/// The number of coding passes (T.800 Table B.4).
[[nodiscard]] bool read_passes (HeaderBits& bits, std::uint32_t& passes)
{
    std::uint32_t value;
    if (!bits.bit(value)) return false;
    if (value == 0) { passes = 1; return true; }
    if (!bits.bit(value)) return false;
    if (value == 0) { passes = 2; return true; }
    if (!bits.bits(2, value)) return false;
    if (value != 3) { passes = 3 + value; return true; }
    if (!bits.bits(5, value)) return false;
    if (value != 31) { passes = 6 + value; return true; }
    if (!bits.bits(7, value)) return false;
    passes = 37 + value;
    return true;
}

std::uint32_t floor_log2 (std::uint32_t value) noexcept
{
    std::uint32_t log = 0;
    while (value >>= 1) ++log;
    return log;
}

/// Lays out one component's bands and their code-block grids, and the tag trees of every component.
Result lay_out (const Header& header, Scratch& scratch)
{
    scratch.bands.clear();
    scratch.resolution_bands.clear();
    const std::int64_t tx0 = header.x0, ty0 = header.y0, tx1 = header.x1, ty1 = header.y1;
    const std::uint32_t levels = header.levels;
    std::uint32_t blocks = 0;
    for (std::uint32_t r = 0; r <= levels; ++r) {
        scratch.resolution_bands.push_back(static_cast<std::uint32_t>(scratch.bands.size()));
        // One precinct a resolution (T.800 B.6): the resolution within one precinct of 2^PPx x 2^PPy.
        const std::uint32_t ppx = header.precincts[r] & 0xF, ppy = header.precincts[r] >> 4;
        const std::int64_t scale = std::int64_t{1} << (levels - r);
        const std::int64_t rx0 = ceil_div(tx0, scale), rx1 = ceil_div(tx1, scale), ry0 = ceil_div(ty0, scale), ry1 = ceil_div(ty1, scale);
        if (rx1 > rx0 && ry1 > ry0 &&
            ((ceil_div(rx1, std::int64_t{1} << ppx) - floor_div(rx0, std::int64_t{1} << ppx)) > 1 ||
             (ceil_div(ry1, std::int64_t{1} << ppy) - floor_div(ry0, std::int64_t{1} << ppy)) > 1))
            return refuse("resolution " + std::to_string(r) + " of more than one precinct");
        const std::uint32_t xcb = std::min(header.xcb, r > 0 ? (ppx > 0 ? ppx - 1 : 0) : ppx);
        const std::uint32_t ycb = std::min(header.ycb, r > 0 ? (ppy > 0 ? ppy - 1 : 0) : ppy);
        const std::uint32_t level = r == 0 ? levels : levels - r + 1;   // n_b
        const std::int64_t band_scale = std::int64_t{1} << level, half = band_scale / 2;
        // The low samples' count at this level, where the high bands' samples start in the plane.
        const auto low_across = static_cast<std::uint32_t>(ceil_div(tx1, band_scale) - ceil_div(tx0, band_scale));
        const auto low_down = static_cast<std::uint32_t>(ceil_div(ty1, band_scale) - ceil_div(ty0, band_scale));
        for (std::uint32_t kind = r == 0 ? 0 : 1; kind <= (r == 0 ? 0u : 3u); ++kind) {   // 0 LL; 1 HL, 2 LH, 3 HH
            const std::int64_t x_offset = (kind & 1) ? half : 0, y_offset = (kind & 2) ? half : 0;
            Band band;
            band.x0 = ceil_div(tx0 - x_offset, band_scale); band.x1 = ceil_div(tx1 - x_offset, band_scale);
            band.y0 = ceil_div(ty0 - y_offset, band_scale); band.y1 = ceil_div(ty1 - y_offset, band_scale);
            band.plane_x = (kind & 1) ? low_across : 0;
            band.plane_y = (kind & 2) ? low_down : 0;
            const std::uint32_t index = r == 0 ? 0 : 3 * (r - 1) + kind;   // QCD's order (T.800 A.6.4)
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

/// One packet (T.800 B.9 and B.10, T.814 B.3): its header read, each block it includes given its cleanup
/// segment's place in the tile's data, the data passed over.
Result read_packet (const Header& header, Scratch& scratch, std::uint32_t component, std::uint32_t resolution,
                    std::span<const std::uint8_t> data, std::size_t& at)
{
    const std::uint32_t blocks_a_component = static_cast<std::uint32_t>(scratch.blocks.size() / header.components);
    const std::uint32_t nodes_a_component = static_cast<std::uint32_t>(scratch.nodes.size() / header.components);
    if (header.sop && data.size() - at >= 6 && data[at] == 0xFF && data[at + 1] == (SOP & 0xFF)) at += 6;
    HeaderBits bits {.data = data, .at = at};
    const auto truncated = [component, resolution]() { return refuse("a packet header of component " + std::to_string(component) + ", resolution " +
                                                 std::to_string(resolution) + " runs past the tile's data"); };
    std::uint32_t present;
    if (!bits.bit(present)) return truncated();
    // The blocks the header includes, in its order, and their lengths.
    scratch.packet_blocks.clear();
    if (present) {
        for (std::uint32_t band_index = scratch.resolution_bands[resolution]; band_index < scratch.resolution_bands[resolution + 1]; ++band_index) {
            const Band& band = scratch.bands[band_index];
            const std::uint32_t count = band.across * band.down;
            for (std::uint32_t index = 0; index < count; ++index) {
                Block& block = scratch.blocks[std::size_t{component} * blocks_a_component + band.first_block + index];
                bool is_included;
                if (!block.included) {   // its first inclusion, through the tag tree (one layer: threshold 1)
                    if (!decode_tree(scratch.nodes, component * nodes_a_component + band.inclusion + index, 1, bits, is_included)) return truncated();
                } else {
                    std::uint32_t bit;
                    if (!bits.bit(bit)) return truncated();
                    is_included = bit != 0;
                }
                if (!is_included) continue;
                if (block.included) return refuse("a code block included twice in one quality layer");
                block.included = true;
                bool known;
                const std::uint32_t leaf = component * nodes_a_component + band.msbs + index;
                if (!decode_tree(scratch.nodes, leaf, std::numeric_limits<std::uint32_t>::max(), bits, known)) return truncated();
                std::uint32_t passes;
                if (!read_passes(bits, passes)) return truncated();
                std::uint32_t more;
                do {   // Lblock's comma code (T.800 B.10.7.1)
                    if (!bits.bit(more)) return truncated();
                    block.lblock += more;
                } while (more && block.lblock < 32);
                // T.814 B.3: placeholder passes come in threes before the HT set, each adding a missing bit-plane.
                const std::uint32_t placeholders = (passes - 1) / 3;
                const std::uint32_t real_passes = passes - 3 * placeholders;
                if (real_passes > 1)
                    return refuse("a code block of " + std::to_string(real_passes) + " HT passes; its refinement passes are not decoded");
                const std::uint32_t length_bits = block.lblock + floor_log2(3 * placeholders + 1);
                if (length_bits > 32) return refuse("a code-block length of " + std::to_string(length_bits) + " bits");
                std::uint32_t length;
                if (!bits.bits(length_bits, length)) return truncated();
                block.missing_msbs = scratch.nodes[leaf].value + placeholders;
                if (block.missing_msbs >= band.kmax)
                    return refuse(std::to_string(block.missing_msbs) + " missing bit-planes in a band of " + std::to_string(band.kmax));
                scratch.packet_blocks.push_back({band.first_block + index, length});
            }
        }
    }
    if (!bits.align()) return truncated();
    at = bits.at;
    if (header.eph) {
        if (data.size() - at < 2 || data[at] != 0xFF || data[at + 1] != (EPH & 0xFF)) return refuse("a packet without the EPH marker COD promises");
        at += 2;
    }
    // The packet's body: each included block's segment, in the header's order.
    for (const auto& [index, length] : scratch.packet_blocks) {
        if (data.size() - at < length) return refuse("a code block's " + std::to_string(length) + " bytes run past the tile's data");
        Block& block = scratch.blocks[std::size_t{component} * blocks_a_component + index];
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
    Bytes bytes {codestream, header.tile_part + 2};
    if (!bytes.has(10) || bytes.u16() != 10) return refuse("an SOT marker of the wrong length");
    const std::uint32_t tile = bytes.u16(), length = bytes.u32(), part = bytes.u8(), parts = bytes.u8();
    if (tile != 0 || part != 0 || parts > 1) return refuse("tile " + std::to_string(tile) + ", part " + std::to_string(part) + " of " +
                                                           std::to_string(parts) + "; one tile in one tile-part is decoded");
    std::size_t end = codestream.size();
    if (length != 0) {
        if (length < 14 || codestream.size() - header.tile_part < length) return refuse("an SOT of " + std::to_string(length) + " bytes runs past its end");
        end = header.tile_part + length;
    } else {   // to EOC, past any zero padding
        while (end > 0 && codestream[end - 1] == 0) --end;
        if (end < 2 || codestream[end - 2] != 0xFF || codestream[end - 1] != (EOC & 0xFF)) return refuse("no EOC marker at its end");
        end -= 2;
    }
    while (true) {
        if (bytes.at + 2 > end) return refuse("its tile-part ends before SOD");
        const std::uint32_t marker = bytes.u16();
        if (marker == SOD) break;
        if (bytes.at + 2 > end) return refuse("marker " + hex(marker) + " has no length");
        const std::uint32_t marker_length = bytes.u16();
        if (marker_length < 2 || bytes.at + marker_length - 2 > end) return refuse("marker " + hex(marker) + " runs past its tile-part");
        if (marker != COM && marker != PLT) return refuse("marker " + hex(marker) + " in a tile-part header, which this decoder does not read");
        bytes.at += marker_length - 2;
    }
    data = codestream.subspan(bytes.at, end - bytes.at);
    if (length != 0 && end < codestream.size()) {   // after the tile-part: EOC, or another tile-part
        if (codestream.size() - end >= 2 && codestream[end] == 0xFF && codestream[end + 1] == (SOT & 0xFF))
            return refuse("a second tile-part");
    }
    return Result::success();
}

Scratch& thread_scratch ()
{
    thread_local Scratch scratch;
    return scratch;
}

/// Reads `codestream` to its code blocks, in `layout`.
Result read_layout (std::span<const std::uint8_t> codestream, Detail::FrameLayout& layout)
{
    // 1. The headers, and the subset this decoder writes.
    Header header;
    Result read = read_header(codestream, header);
    if (read.failed()) return read;
    if (header.components != COMPONENTS || header.mct != 1 || header.depth != 8 || header.is_signed)
        return refuse(std::to_string(header.components) + " components of " + std::to_string(header.depth) + " bits" +
                      (header.is_signed ? ", signed," : "") + (header.mct == 1 ? "" : " without the colour transform") +
                      "; three 8-bit unsigned components joined by the reversible colour transform are decoded");
    std::span<const std::uint8_t> data;
    read = read_tile_part(codestream, header, data);
    if (read.failed()) return read;

    // 2. Tier 2: every packet's header, so every block's segment is known.
    Scratch& scratch = thread_scratch();
    read = lay_out(header, scratch);
    if (read.failed()) return read;
    read = read_packets(header, scratch, data);
    if (read.failed()) return read;

    // 3. Each block's size, segment and place in its component's plane.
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

Result decode (std::span<const std::uint8_t> codestream, std::span<std::uint8_t> pixels, std::uint32_t channels)
{
    if (channels != SIMD::COLOUR_CHANNELS_RGB && channels != SIMD::COLOUR_CHANNELS_RGBA)
        return refuse(std::to_string(channels) + " channels; 3 (RGB) or 4 (RGBA) are written");
    thread_local Detail::FrameLayout layout;
    Result read = read_layout(codestream, layout);
    if (read.failed()) return read;
    const std::uint32_t width = layout.width, height = layout.height;
    const std::size_t samples = std::size_t{width} * height;
    if (pixels.size() < samples * channels)
        return refuse("pixels of " + std::to_string(pixels.size()) + " bytes for a " + std::to_string(width) + " x " + std::to_string(height) + " frame");

    // 4. Each block decoded into its place in its component's plane, a block no packet includes left as zeros.
    Scratch& scratch = thread_scratch();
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
    // 5. Each component's inverse wavelet (T.800 F.3), in place.
    for (std::uint32_t component = 0; component < COMPONENTS; ++component) {
        read = SIMD::inverse_reversible_53({.samples = std::span(scratch.planes.data() + component * samples, samples), .width = width,
                                            .height = height, .x0 = layout.x0, .y0 = layout.y0}, layout.levels);
        if (read.failed()) return read;
    }
    // 6. The inverse colour transform and level shift (T.800 G.2.2, G.1.2), into the caller's pixels.
    const std::span<const std::int32_t> all(scratch.planes);
    return SIMD::inverse_reversible_colour(all.subspan(0, samples), all.subspan(samples, samples), all.subspan(2 * samples, samples),
                                           pixels.first(samples * channels), channels);
}

} // namespace

Result Detail::read_frame (std::span<const std::uint8_t> codestream, FrameLayout& layout)
{
    return read_layout(codestream, layout);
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
    }
}

Result decode_frame (std::span<const std::uint8_t> codestream, std::span<std::uint8_t> pixels, std::uint32_t channels) noexcept
{
    try {
        return decode(codestream, pixels, channels);
    } catch (const std::bad_alloc&) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, "HTJ2K frame: its working memory could not be allocated");
    }
}

} // namespace Htj2k
} // namespace Iris
