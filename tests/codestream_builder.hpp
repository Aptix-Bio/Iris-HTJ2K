/**
 * @file codestream_builder.hpp
 * @brief The tests' HTJ2K codestreams, built by the test (CONTRIBUTING.md rule 14), with each field a test may
 * break. By default every packet is empty (T.800 B.10.3: a first header bit of 0), so the frame holds only zero
 * coefficients. A test that needs code blocks writes their packets with encode_packet, an encoder of T.800 B.10's
 * packet header written from the clauses, so that the decoder's tier 2 meets an oracle of the standard's procedure.
 * Shared by the decoder's tests and the GPU stages' batch tests.
 *
 * RTM Codestream_01, Tier2_01, FrameDecode_01
 */
#ifndef IrisHtj2kCodestreamBuilder_hpp
#define IrisHtj2kCodestreamBuilder_hpp
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;

// The markers written beside the main header's (T.800 Table A.2).
constexpr std::uint32_t MARKER_COD = 0xFF52, MARKER_PLT = 0xFF58, MARKER_COM = 0xFF64, MARKER_SOT = 0xFF90,
                        MARKER_SOP = 0xFF91, MARKER_EPH = 0xFF92, MARKER_SOD = 0xFF93;
/// T.800 A.8.1: SOP's length, Lsop. A.6.1: Scod's flags, user-defined precincts, SOP and EPH.
constexpr std::uint16_t LSOP = 4;
constexpr std::uint8_t  SCOD_PRECINCTS = 1, SCOD_SOP = 2, SCOD_EPH = 4;
/// QCD's guard bits and every band's exponent epsilon_b, so every band's Mb is G + epsilon_b - 1 (T.800 E.1.1.1).
constexpr std::uint32_t GUARD_BITS = 1, BAND_EXPONENT = 10;
/// COD's progression orders whose outer loop is the component (T.800 Table A.16): PCRL and CPRL.
constexpr std::uint32_t PROGRESSION_PCRL = 3;

void put16 (Bytes& to, std::uint32_t value) { to.push_back(static_cast<std::uint8_t>(value >> 8)); to.push_back(static_cast<std::uint8_t>(value)); }
void put32 (Bytes& to, std::uint32_t value) { put16(to, value >> 16); put16(to, value & 0xFFFF); }

/// A packet (T.800 B.9): its header's bytes and its body, the segments of the code blocks it includes. The
/// default is an empty packet: one header bit 0, then aligned.
struct Packet {
    Bytes header {0x00}, body {};
};

/// What a built frame says; each field one a test may break.
struct Frame {
    std::uint32_t width = 240, height = 240, levels = 2, progression = 2, layers = 1, components = 3;
    std::uint32_t style = 0x40, transform = 1, tiles_across = 1, quantization = 0;
    bool          add_coc = false;
    std::uint32_t x0 = 0, y0 = 0;                 ///< the image's origin on the reference grid (SIZ's XOsiz, YOsiz)
    std::uint32_t block_exponent = 4;             ///< COD's xcb - 2 and ycb - 2: 64 x 64 code blocks
    std::uint32_t precincts = 0;                  ///< COD's PPx | PPy << 4 for every resolution; 0 signals none
    bool          sop = false, eph = false;       ///< COD's Scod: an SOP marker segment before each packet, EPH after its header
    std::vector<std::uint32_t> tile_part_markers {}; ///< marker segments between SOT and SOD: COM and PLT with their bodies, any other with two bytes
    std::uint32_t tile_parts = 1;                 ///< SOT's TNsot
    bool          second_tile_part = false;       ///< a second SOT, TPsot 1 and no data, after the first tile-part
    std::vector<Packet> packets {};               ///< component * (levels + 1) + resolution's packet; none: every packet empty
};

/// A length in PLT's Iplt (T.800 A.7.3): 7 bits a byte, most significant first, each byte but the last with bit 7 set.
inline void put_packet_length (Bytes& to, std::uint32_t length)
{
    constexpr std::uint32_t GROUP_BITS = 7, GROUPS_MAX = 5, MORE = 0x80, GROUP = 0x7F;
    std::uint32_t groups = 1;
    while (groups < GROUPS_MAX && (length >> (GROUP_BITS * groups)) != 0) ++groups;
    for (std::uint32_t group = groups; group > 0; --group)
        to.push_back(static_cast<std::uint8_t>(((length >> (GROUP_BITS * (group - 1))) & GROUP) | (group > 1 ? MORE : 0)));
}

/// A marker segment of a tile-part header: COM with a Latin text (A.9.2), PLT with each packet's length (A.7.3),
/// any other marker with a body of two bytes, which the decoder must refuse before reading.
inline void put_tile_part_marker (Bytes& to, std::uint32_t marker, const std::vector<std::uint32_t>& packet_lengths)
{
    Bytes body {0x00, 0x00};
    if (marker == MARKER_COM) body = {0x00, 0x01, 'I', 'r', 'i', 's'};   // Rcom 1: Latin text
    if (marker == MARKER_PLT) {
        body = {0x00};                                                   // Zplt 0
        for (const std::uint32_t length : packet_lengths) put_packet_length(body, length);
    }
    put16(to, marker);
    put16(to, static_cast<std::uint32_t>(2 + body.size()));
    to.insert(to.end(), body.begin(), body.end());
}

/// The packets of `frame` in its progression order (T.800 B.12), each length into `lengths`. With one quality
/// layer and one precinct a resolution, LRCP, RLCP and RPCL put each resolution's components together, and PCRL
/// and CPRL each component's resolutions.
inline Bytes tile_data (const Frame& frame, std::vector<std::uint32_t>& lengths)
{
    const std::uint32_t resolutions = frame.levels + 1;
    const bool component_first = frame.progression >= PROGRESSION_PCRL;
    Bytes out;
    std::uint32_t sequence = 0;
    for (std::uint32_t outer = 0; outer < (component_first ? frame.components : resolutions); ++outer)
        for (std::uint32_t inner = 0; inner < (component_first ? resolutions : frame.components); ++inner) {
            const std::uint32_t component = component_first ? outer : inner, resolution = component_first ? inner : outer;
            const Packet packet = frame.packets.empty() ? Packet {} : frame.packets[std::size_t{component} * resolutions + resolution];
            const std::size_t start = out.size();
            if (frame.sop) { put16(out, MARKER_SOP); put16(out, LSOP); put16(out, sequence & 0xFFFF); }   // A.8.1: Nsop
            out.insert(out.end(), packet.header.begin(), packet.header.end());
            if (frame.eph) put16(out, MARKER_EPH);
            out.insert(out.end(), packet.body.begin(), packet.body.end());
            lengths.push_back(static_cast<std::uint32_t>(out.size() - start));
            ++sequence;
        }
    return out;
}

/// A codestream of `frame`: SOC, SIZ, CAP, COD, QCD, SOT, the tile-part's markers, SOD, its packets, then a second
/// tile-part where asked, and EOC.
Bytes build (const Frame& frame)
{
    std::vector<std::uint32_t> lengths;
    const Bytes data = tile_data(frame, lengths);
    Bytes out;
    put16(out, 0xFF4F);                                                  // SOC
    put16(out, 0xFF51); put16(out, 38 + 3 * frame.components);           // SIZ
    put16(out, 0x4000);
    put32(out, frame.x0 + frame.width); put32(out, frame.y0 + frame.height); put32(out, frame.x0); put32(out, frame.y0);
    put32(out, (frame.x0 + frame.width + frame.tiles_across - 1) / frame.tiles_across); put32(out, frame.y0 + frame.height); put32(out, 0); put32(out, 0);
    put16(out, frame.components);
    for (std::uint32_t c = 0; c < frame.components; ++c) { out.push_back(0x07); out.push_back(1); out.push_back(1); }
    put16(out, 0xFF50); put16(out, 8); put32(out, 0x00020000); put16(out, 0x0003);   // CAP: Part 15, HT only
    const std::uint32_t precinct_bytes = frame.precincts != 0 ? frame.levels + 1 : 0;
    put16(out, MARKER_COD); put16(out, 12 + precinct_bytes);
    out.push_back(static_cast<std::uint8_t>((frame.precincts != 0 ? SCOD_PRECINCTS : 0) | (frame.sop ? SCOD_SOP : 0) | (frame.eph ? SCOD_EPH : 0)));   // Scod
    out.push_back(static_cast<std::uint8_t>(frame.progression)); put16(out, frame.layers); out.push_back(1);
    out.push_back(static_cast<std::uint8_t>(frame.levels));
    out.push_back(static_cast<std::uint8_t>(frame.block_exponent)); out.push_back(static_cast<std::uint8_t>(frame.block_exponent));
    out.push_back(static_cast<std::uint8_t>(frame.style)); out.push_back(static_cast<std::uint8_t>(frame.transform));
    out.insert(out.end(), precinct_bytes, static_cast<std::uint8_t>(frame.precincts));
    if (frame.add_coc) { put16(out, 0xFF53); put16(out, 9); out.push_back(0); out.push_back(0); out.push_back(2); out.push_back(4); out.push_back(4); out.push_back(0x40); out.push_back(1); }
    put16(out, 0xFF5C); put16(out, 3 + 3 * frame.levels + 1);            // QCD: no quantization
    out.push_back(static_cast<std::uint8_t>((GUARD_BITS << 5) | frame.quantization));
    for (std::uint32_t band = 0; band < 3 * frame.levels + 1; ++band) out.push_back(static_cast<std::uint8_t>(BAND_EXPONENT << 3));
    Bytes markers;
    for (const std::uint32_t marker : frame.tile_part_markers) put_tile_part_marker(markers, marker, lengths);
    put16(out, MARKER_SOT); put16(out, 10); put16(out, 0);
    put32(out, static_cast<std::uint32_t>(12 + markers.size() + 2 + data.size()));   // Psot: SOT to the data's end
    out.push_back(0); out.push_back(static_cast<std::uint8_t>(frame.tile_parts));
    out.insert(out.end(), markers.begin(), markers.end());
    put16(out, MARKER_SOD);
    out.insert(out.end(), data.begin(), data.end());
    if (frame.second_tile_part) {
        put16(out, MARKER_SOT); put16(out, 10); put16(out, 0); put32(out, 12 + 2);
        out.push_back(1); out.push_back(static_cast<std::uint8_t>(frame.tile_parts));
        put16(out, MARKER_SOD);
    }
    put16(out, 0xFFD9);                                                  // EOC
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Packet headers that include code blocks (T.800 B.10), for one quality layer and one precinct a resolution.
// ---------------------------------------------------------------------------------------------------------------

/// One code block's part in its packet (T.800 B.10.4 to B.10.7).
struct CodeBlock {
    bool          included = true;
    std::uint32_t zero_bitplanes = 0;   ///< B.10.5; its tag tree's leaf as well where the block is not included
    std::uint32_t passes = 1;           ///< B.10.6
    std::uint32_t lblock_extra = 0;     ///< Lblock's increments above the fewest its segment's length needs (B.10.7.1)
    Bytes         segment {};           ///< its codeword segment: here an HT cleanup segment
};

/// A band's code blocks in the precinct, in raster order, `across` a row (T.800 B.7).
struct BandBlocks {
    std::uint32_t          across = 1;
    std::vector<CodeBlock> blocks {};
};

/// The bits of a packet header (T.800 B.10.1): most significant first, and a byte after a byte 0xFF holds 7 bits,
/// its most significant bit a stuffed 0.
struct HeaderWriter {
    Bytes         bytes;
    std::uint32_t used = 0, capacity = 0;   // the last byte's bits written, and the bits it holds
    void bit (std::uint32_t value)
    {
        if (used == capacity) {
            capacity = (!bytes.empty() && bytes.back() == 0xFF) ? 7 : 8;
            bytes.push_back(0);
            used = 0;
        }
        ++used;
        bytes.back() = static_cast<std::uint8_t>(bytes.back() | (value << (capacity - used)));
    }
    void bits (std::uint32_t value, std::uint32_t count)
    {
        for (std::uint32_t at = count; at > 0; --at) bit((value >> (at - 1)) & 1);
    }
    /// The header's end: its last byte's free bits 0, and after a last byte 0xFF the byte its stuffed bit begins,
    /// since a packet header may not end in 0xFF.
    Bytes finish ()
    {
        if (!bytes.empty() && bytes.back() == 0xFF) bytes.push_back(0);
        return bytes;
    }
};

/// A tag tree (T.800 B.10.2) over `across` x `down` leaves: its leaves in raster order, then each coarser level
/// to the root, each node above a leaf holding the least value of the nodes below it.
struct TagTree {
    static constexpr std::size_t NONE = std::numeric_limits<std::size_t>::max();
    struct Node {
        std::uint32_t value = std::numeric_limits<std::uint32_t>::max(), low = 0;
        bool          known = false;
        std::size_t   parent = NONE;
    };
    std::vector<Node> nodes;

    TagTree (const std::vector<std::uint32_t>& leaves, std::uint32_t across)
    {
        auto down = static_cast<std::uint32_t>(leaves.size() / across);
        for (const std::uint32_t value : leaves) nodes.push_back({.value = value});
        std::size_t level_first = 0;
        while (across * down > 1) {
            const std::size_t parent_first = nodes.size();
            const std::uint32_t parent_across = (across + 1) / 2, parent_down = (down + 1) / 2;
            nodes.resize(parent_first + std::size_t{parent_across} * parent_down);
            for (std::uint32_t index = 0; index < across * down; ++index) {
                const std::size_t parent = parent_first + std::size_t{index / across / 2} * parent_across + index % across / 2;
                nodes[level_first + index].parent = parent;
                nodes[parent].value = std::min(nodes[parent].value, nodes[level_first + index].value);
            }
            level_first = parent_first;
            across = parent_across;
            down = parent_down;
        }
    }

    /// Codes `leaf` against `threshold`, from the root down: at each node, a 0 for each value the node is shown to
    /// exceed and a 1 where its value is reached, a node's start the value its parent reached.
    void encode (std::size_t leaf, std::uint32_t threshold, HeaderWriter& out)
    {
        std::vector<std::size_t> path;
        for (std::size_t node = leaf; node != NONE; node = nodes[node].parent) path.push_back(node);
        std::uint32_t low = 0;
        for (auto at = path.rbegin(); at != path.rend(); ++at) {
            Node& node = nodes[*at];
            low = std::max(low, node.low);
            while (low < threshold && !node.known) {
                const bool reached = low >= node.value;
                out.bit(reached ? 1u : 0u);
                node.known = reached;
                low += reached ? 0u : 1u;
            }
            node.low = low;
        }
    }
};

/// The number of coding passes (T.800 Table B.4).
inline void put_passes (HeaderWriter& out, std::uint32_t passes)
{
    if (passes == 1) { out.bit(0); return; }
    if (passes == 2) { out.bits(0b10, 2); return; }
    if (passes <= 5) { out.bits(0b11, 2); out.bits(passes - 3, 2); return; }
    if (passes <= 36) { out.bits(0b1111, 4); out.bits(passes - 6, 5); return; }
    out.bits(0x1FF, 9);
    out.bits(passes - 37, 7);
}

inline std::uint32_t floor_log2 (std::uint32_t value)
{
    std::uint32_t log = 0;
    for (; value > 1; value >>= 1) ++log;
    return log;
}

/// One block's part of a packet header: its inclusion in layer 0 (B.10.4, threshold 1), and for a block included
/// its zero bit-planes (B.10.5, coded until known), its passes (B.10.6), Lblock's comma code and its segment's
/// length in Lblock + floor(log2(passes)) bits (B.10.7.1); its segment joins the body.
inline void put_block (const CodeBlock& block, std::size_t index, TagTree& inclusion, TagTree& zero_bitplanes, HeaderWriter& out, Bytes& body)
{
    constexpr std::uint32_t LBLOCK_INITIAL = 3, LAYER_THRESHOLD = 1;
    inclusion.encode(index, LAYER_THRESHOLD, out);
    if (!block.included) return;
    zero_bitplanes.encode(index, std::numeric_limits<std::uint32_t>::max(), out);
    put_passes(out, block.passes);
    const std::uint32_t pass_bits = floor_log2(block.passes);
    std::uint32_t lblock = LBLOCK_INITIAL;
    while ((block.segment.size() >> (lblock + pass_bits)) != 0) ++lblock;
    lblock += block.lblock_extra;
    for (std::uint32_t increment = LBLOCK_INITIAL; increment < lblock; ++increment) out.bit(1);
    out.bit(0);
    out.bits(static_cast<std::uint32_t>(block.segment.size()), lblock + pass_bits);
    body.insert(body.end(), block.segment.begin(), block.segment.end());
}

/// A packet of the first quality layer over `bands`, in the resolution's band order (T.800 B.10): a header bit 1,
/// then each band's blocks in raster order against that band's inclusion and zero bit-plane tag trees; its body
/// the included blocks' segments in the header's order. A packet that includes no block is empty (B.10.3).
inline Packet encode_packet (const std::vector<BandBlocks>& bands)
{
    const bool includes_any = std::any_of(bands.begin(), bands.end(), [](const BandBlocks& band) {
        return std::any_of(band.blocks.begin(), band.blocks.end(), [](const CodeBlock& block) { return block.included; });
    });
    if (!includes_any) return Packet {};
    Packet packet {.header = {}, .body = {}};
    HeaderWriter out;
    out.bit(1);
    for (const BandBlocks& band : bands) {
        std::vector<std::uint32_t> first_layers, zero_bitplanes;
        for (const CodeBlock& block : band.blocks) {
            first_layers.push_back(block.included ? 0u : 1u);
            zero_bitplanes.push_back(block.zero_bitplanes);
        }
        TagTree inclusion_tree(first_layers, band.across), zero_bitplane_tree(zero_bitplanes, band.across);
        for (std::size_t index = 0; index < band.blocks.size(); ++index)
            put_block(band.blocks[index], index, inclusion_tree, zero_bitplane_tree, out, packet.body);
    }
    packet.header = out.finish();
    return packet;
}
} // namespace
#endif // IrisHtj2kCodestreamBuilder_hpp
