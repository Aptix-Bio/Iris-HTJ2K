/**
 * @file packet_test.cpp
 * @brief Tier 2 with packets that include code blocks, against T.800 Annex B, through Iris::Htj2k::decode_frame.
 *
 * RTM Tier2_01, Codestream_01, FrameDecode_01, BlockDecode_01
 *
 * Every codestream here is built by the test (CONTRIBUTING.md rule 14), its packet headers by encode_packet
 * (codestream_builder.hpp), an encoder written from T.800 B.10's clauses: tag trees (B.10.2), inclusion (B.10.4),
 * zero bit-planes (B.10.5), the number of passes (B.10.6), Lblock and the segment's length (B.10.7). The blocks'
 * data are the cleanup segments decode_test.cpp works by hand from T.814 7.3: a 2 x 2 block whose top-left sample
 * alone is significant, at the cleanup's bit-plane, with its sign the first MagSgn bit, and a segment of no
 * significant sample, which serves a block of any size. A sample's value follows from its block's zero bit-planes,
 * so a zero bit-plane tag tree misread gives another magnitude, a misplaced block puts its sample elsewhere, and a
 * segment taken from the wrong place in the tile's data gives another sign or a refusal. The expected pixels are
 * computed here from T.800 G.2's inverse colour transform and G.1.2's level shift, and where a frame has a level
 * from F.3's inverse 5/3 wavelet, and checked sample for sample.
 */
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "IrisHtj2k.hpp"
#include "codestream_builder.hpp"

namespace {
using Samples = std::vector<std::int32_t>;

/// Every band's magnitude bit-planes, Mb = G + epsilon_b - 1 (T.800 E.1.1.1), as the builder's QCD writes them.
constexpr std::uint32_t KMAX = GUARD_BITS + BAND_EXPONENT - 1;
/// The first MagSgn byte of the significant segment: its first bit the sample's sign (T.814 7.3.8).
constexpr std::uint8_t POSITIVE = 0x00, NEGATIVE = 0x01;
/// The level shift of 8-bit unsigned components (T.800 G.1.2): 2^(8 - 1).
constexpr std::int32_t LEVEL_SHIFT = 128, PIXEL_MAX = 255;
constexpr std::uint32_t RGB = 3;
/// The samples of a 2 x 2 frame, the size of the hand-worked segment's block.
constexpr std::size_t QUAD_SAMPLES = 4;
/// COD's progression orders, LRCP to CPRL (T.800 Table A.16).
constexpr std::uint32_t PROGRESSION_ORDERS = 5;

/// The frame decoded, or the refusal's message.
std::string decode (const Bytes& codestream, Bytes& pixels)
{
    Iris::Htj2k::FrameInfo info;
    const Iris::Result read = Iris::Htj2k::read_frame_info(codestream, info);
    if (read.failed()) return read.message;
    pixels.assign(std::size_t{info.width} * info.height * RGB, 0);
    const Iris::Result decoded = Iris::Htj2k::decode_frame(codestream, pixels, RGB);
    return decoded.failed() ? decoded.message : std::string();
}

bool contains (const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

std::int32_t floor_div (std::int32_t value, std::int32_t by)   // by > 0
{
    const std::int32_t quotient = value / by;
    return (value % by != 0 && value < 0) ? quotient - 1 : quotient;
}

/// decode_test.cpp's hand-worked segment (T.814 7.3): a 2 x 2 block, one quad of the first quad row, whose MEL
/// event 1 and CxtVLC codeword 0110 make its top-left sample alone significant with U_q = 1, so one MagSgn bit, its
/// sign, is read from byte 0. `unread` more MagSgn bytes follow that bit, which no sample reads; they lengthen the
/// segment so that its length needs more Lblock bits.
Bytes significant_segment (std::uint8_t sign, std::size_t unread = 0)
{
    Bytes segment {sign};
    segment.insert(segment.end(), unread, 0x00);
    segment.push_back(0x62);   // MEL's high bit 0 and the codeword 0110; Scup's low nibble 2
    segment.push_back(0x00);   // Scup's high bits
    return segment;
}

/// decode_test.cpp's segment of no significant sample: Scup 2 and a MEL byte of 1s, so every quad's MEL event is 0
/// and no codeword or MagSgn bit is read, whatever the block's size. `unread` MagSgn bytes come before it.
Bytes zero_segment (std::size_t unread = 0)
{
    Bytes segment(unread, 0x00);
    segment.push_back(0xF2);
    segment.push_back(0x00);
    return segment;
}

/// The value of significant_segment's sample in a block of `zero_bitplanes` (T.814 7.3.8 and T.800 E.1.1.2): its one
/// magnitude bit at the cleanup's bit-plane p = Mb - 1 - zero bit-planes, and where p > 0, half the bit-plane below
/// it, the reconstruction at r = 1/2 of the bit-planes the block does not hold.
std::int32_t significant_value (std::uint8_t sign, std::uint32_t zero_bitplanes)
{
    const std::uint32_t plane = KMAX - 1 - zero_bitplanes;
    const std::int32_t magnitude = (1 << plane) + (plane > 0 ? 1 << (plane - 1) : 0);
    return sign == NEGATIVE ? -magnitude : magnitude;
}

/// T.800 G.2.2's inverse reversible colour transform and G.1.2's level shift: Y0, Y1, Y2 to R, G, B, each sample.
Bytes rgb_of (const Samples& y, const Samples& cb, const Samples& cr)
{
    Bytes pixels;
    for (std::size_t sample = 0; sample < y.size(); ++sample) {
        const std::int32_t green = y[sample] - floor_div(cr[sample] + cb[sample], 4);
        for (const std::int32_t value : {cr[sample] + green, green, cb[sample] + green}) {
            REQUIRE(value + LEVEL_SHIFT >= 0);   // each case stays in range, so no clamp is in question
            REQUIRE(value + LEVEL_SHIFT <= PIXEL_MAX);
            pixels.push_back(static_cast<std::uint8_t>(value + LEVEL_SHIFT));
        }
    }
    return pixels;
}

void check_pixels (const Bytes& pixels, const Bytes& expected)
{
    REQUIRE(pixels.size() == expected.size());
    for (std::size_t at = 0; at < expected.size(); ++at) {
        CAPTURE(at);
        CHECK(int{pixels[at]} == int{expected[at]});
    }
}

// The frame of three components, one 2 x 2 code block each, at no decomposition level: Y +6 (two bit-planes above
// 0, so the half bit applies), Cb -1, Cr -6, at the top-left sample; G = 6 - floor(-7 / 4) = 8, where a division
// rounding toward zero would give 7.
constexpr std::array<std::uint8_t, 3> THREE_SIGNS {POSITIVE, NEGATIVE, NEGATIVE};
constexpr std::array<std::uint32_t, 3> THREE_ZERO_BITPLANES {KMAX - 3, KMAX - 1, KMAX - 3};

Frame three_block_frame ()
{
    Frame frame {.width = 2, .height = 2, .levels = 0};
    for (std::size_t component = 0; component < RGB; ++component)
        frame.packets.push_back(encode_packet({{.across = 1, .blocks = {{.zero_bitplanes = THREE_ZERO_BITPLANES[component],
                                                                          .segment = significant_segment(THREE_SIGNS[component])}}}}));
    return frame;
}

Bytes three_block_pixels ()
{
    std::array<Samples, RGB> planes {Samples(QUAD_SAMPLES, 0), Samples(QUAD_SAMPLES, 0), Samples(QUAD_SAMPLES, 0)};
    for (std::size_t component = 0; component < RGB; ++component)
        planes[component][0] = significant_value(THREE_SIGNS[component], THREE_ZERO_BITPLANES[component]);
    return rgb_of(planes[0], planes[1], planes[2]);
}

/// T.800 F.3.8 (1D_FILTR_5-3R) on a signal of two samples from an even index, its low-pass then its high-pass
/// sample; F.3.7's extension gives Y(-1) = Y(1) and X(2) = X(0).
std::array<std::int32_t, 2> inverse_53_pair (std::int32_t low, std::int32_t high)
{
    const std::int32_t even = low - floor_div(high + high + 2, 4);
    return {even, high + floor_div(even + even, 2)};
}
} // namespace

TEST_CASE("A packet each component including its one code block decodes to its segment's samples through the colour transform", "[Tier2_01][FrameDecode_01]")
{
    Bytes pixels;
    REQUIRE(decode(build(three_block_frame()), pixels) == std::string());
    check_pixels(pixels, three_block_pixels());
}

TEST_CASE("Packets with SOP marker segments and EPH markers decode as those without", "[Tier2_01][FrameDecode_01]")
{
    for (const bool sop : {false, true})
        for (const bool eph : {false, true}) {
            CAPTURE(sop, eph);
            Frame frame = three_block_frame();
            frame.sop = sop;
            frame.eph = eph;
            Bytes pixels;
            REQUIRE(decode(build(frame), pixels) == std::string());
            check_pixels(pixels, three_block_pixels());
        }
}

TEST_CASE("A packet without the EPH marker COD promises is refused, naming it", "[Tier2_01]")
{
    Frame frame = three_block_frame();
    frame.eph = true;
    Bytes codestream = build(frame);
    constexpr std::array<std::uint8_t, 2> EPH {MARKER_EPH >> 8, MARKER_EPH & 0xFF};
    const auto eph = std::search(codestream.begin(), codestream.end(), EPH.begin(), EPH.end());
    REQUIRE(eph != codestream.end());
    *(eph + 1) = 0x00;   // the first packet's EPH marker broken, so its header is followed by no EPH
    Bytes pixels;
    CHECK(contains(decode(codestream, pixels), "EPH"));
}

TEST_CASE("COM and PLT marker segments in the tile-part header are passed over", "[Codestream_01][FrameDecode_01]")
{
    const std::vector<std::vector<std::uint32_t>> marker_sets {{MARKER_COM}, {MARKER_PLT}, {MARKER_PLT, MARKER_COM}};
    for (const std::vector<std::uint32_t>& markers : marker_sets) {
        CAPTURE(markers);
        Frame frame = three_block_frame();
        frame.tile_part_markers = markers;
        Bytes pixels;
        REQUIRE(decode(build(frame), pixels) == std::string());
        check_pixels(pixels, three_block_pixels());
    }
}

TEST_CASE("Another marker segment in the tile-part header is refused, naming its marker", "[Codestream_01]")
{
    Frame frame = three_block_frame();
    frame.tile_part_markers = {MARKER_COM, MARKER_COD};
    Bytes pixels;
    CHECK(contains(decode(build(frame), pixels), "0xFF52"));
}

// T.800 B.5 and B.7: an image from (2, 2) to (6, 6) with 4 x 4 code blocks puts its one band across the grid lines
// at 4, so the band holds 2 x 2 blocks, each clipped to 2 x 2 samples and each able to hold a hand-worked segment.
// Component Y includes three of the four, each with its own zero bit-planes. Its first block, of 2 zero bit-planes,
// makes its header's first byte 1 (a packet of blocks), 1 1 (its inclusion: root, leaf), 0 0 1 1 (its zero
// bit-planes: root, leaf) and 0 (one pass), and its Lblock, signalled 8 above what its length needs, makes the next
// byte 0xFF, so the bit after it is a stuffed 0 (B.10.1). Component Cb includes two, one a segment 10 bytes long,
// whose length needs Lblock 4; Cr's packet is empty.
TEST_CASE("The code blocks of a band smaller than its blocks' grid each decode into their place", "[Tier2_01][FrameDecode_01]")
{
    static constexpr std::uint32_t ORIGIN = 2, SIDE = 4, BLOCK = 4, ACROSS = 2, FIRST_ZERO_BITPLANES = 2, STUFFING_LBLOCK = 8;
    const CodeBlock not_included {.included = false, .zero_bitplanes = KMAX - 1, .segment = {}};
    const Packet y_packet = encode_packet({{.across = ACROSS, .blocks = {
        {.zero_bitplanes = FIRST_ZERO_BITPLANES, .lblock_extra = STUFFING_LBLOCK, .segment = zero_segment()},
        {.zero_bitplanes = KMAX - 1, .segment = significant_segment(POSITIVE)},
        not_included,
        {.zero_bitplanes = KMAX - 3, .segment = significant_segment(NEGATIVE)}}}});
    const Packet cb_packet = encode_packet({{.across = ACROSS, .blocks = {
        {.zero_bitplanes = KMAX - 1, .segment = significant_segment(POSITIVE)},
        not_included,
        {.zero_bitplanes = KMAX - 2, .segment = zero_segment(8)},
        not_included}}});
    REQUIRE(y_packet.header.size() > 2);
    CHECK(y_packet.header[1] == 0xFF);
    Frame frame {.width = SIDE, .height = SIDE, .levels = 0, .x0 = ORIGIN, .y0 = ORIGIN, .block_exponent = 0};
    frame.packets = {y_packet, cb_packet, Packet {}};

    // Each block's first sample in the image (B.7): its grid cell's corner, clipped to the image's origin.
    std::array<Samples, RGB> planes {Samples(SIDE * SIDE, 0), Samples(SIDE * SIDE, 0), Samples(SIDE * SIDE, 0)};
    const auto place = [&planes](std::size_t component, std::uint32_t index, std::int32_t value) {
        const std::uint32_t first_column = ORIGIN / BLOCK, first_row = ORIGIN / BLOCK;
        const std::uint32_t column = std::max(ORIGIN, (first_column + index % ACROSS) * BLOCK) - ORIGIN;
        const std::uint32_t row = std::max(ORIGIN, (first_row + index / ACROSS) * BLOCK) - ORIGIN;
        planes[component][std::size_t{row} * SIDE + column] = value;
    };
    place(0, 1, significant_value(POSITIVE, KMAX - 1));
    place(0, 3, significant_value(NEGATIVE, KMAX - 3));
    place(1, 0, significant_value(POSITIVE, KMAX - 1));
    Bytes pixels;
    REQUIRE(decode(build(frame), pixels) == std::string());
    check_pixels(pixels, rgb_of(planes[0], planes[1], planes[2]));
}

// T.800 B.10 and B.12 with one decomposition level: a 2 x 2 image has four 1 x 1 bands, resolution 0's packet holds
// LL and resolution 1's holds HL, LH and HH in that order, each band one block whose segment's quad keeps only its
// top-left sample. Each band's sample differs, so bands read in another order, or packets in another progression,
// give other pixels. With Cb and Cr zero, every channel is the inverse wavelet of Y, level-shifted.
TEST_CASE("A frame of one level decodes each band's block in its packet's band order, in every progression order", "[Tier2_01][FrameDecode_01]")
{
    static constexpr std::array<std::uint8_t, 4> signs {POSITIVE, NEGATIVE, POSITIVE, NEGATIVE};    // LL, HL, LH, HH
    static constexpr std::array<std::uint32_t, 4> zero_bitplanes {KMAX - 3, KMAX - 1, KMAX - 1, KMAX - 3};
    const auto band = [](std::size_t index) {
        return BandBlocks {.across = 1, .blocks = {{.zero_bitplanes = zero_bitplanes[index], .segment = significant_segment(signs[index])}}};
    };
    // F.3.2's 2D_SR: interleaved, LL at (0, 0), HL at (1, 0), LH at (0, 1), HH at (1, 1); each row, then each column.
    std::array<std::int32_t, 4> value {};
    for (std::size_t index = 0; index < value.size(); ++index) value[index] = significant_value(signs[index], zero_bitplanes[index]);
    const std::array<std::int32_t, 2> top = inverse_53_pair(value[0], value[1]), bottom = inverse_53_pair(value[2], value[3]);
    const std::array<std::int32_t, 2> left = inverse_53_pair(top[0], bottom[0]), right = inverse_53_pair(top[1], bottom[1]);
    const Samples y {left[0], right[0], left[1], right[1]}, zero(QUAD_SAMPLES, 0);
    const Bytes expected = rgb_of(y, zero, zero);

    for (std::uint32_t progression = 0; progression < PROGRESSION_ORDERS; ++progression) {
        CAPTURE(progression);
        Frame frame {.width = 2, .height = 2, .levels = 1, .progression = progression};
        frame.packets = {encode_packet({band(0)}), encode_packet({band(1), band(2), band(3)}), Packet {}, Packet {}, Packet {}, Packet {}};
        Bytes pixels;
        REQUIRE(decode(build(frame), pixels) == std::string());
        check_pixels(pixels, expected);
    }
}

TEST_CASE("A code block of more than one HT pass is refused, naming its passes", "[Tier2_01][BlockDecode_01]")
{
    for (const std::uint32_t passes : {2u, 3u}) {
        CAPTURE(passes);
        Frame frame = three_block_frame();
        frame.packets[0] = encode_packet({{.across = 1, .blocks = {{.zero_bitplanes = KMAX - 1, .passes = passes, .segment = significant_segment(POSITIVE)}}}});
        Bytes pixels;
        CHECK(contains(decode(build(frame), pixels), std::to_string(passes) + " HT passes"));
    }
}

TEST_CASE("A resolution of more than one precinct is refused, naming the resolution; one precinct is decoded", "[Tier2_01][Codestream_01]")
{
    constexpr std::uint32_t PRECINCT_32 = 0x55, PRECINCT_256 = 0x88;   // PPx | PPy << 4
    Bytes pixels;
    CHECK(contains(decode(build({.width = 33, .height = 32, .levels = 0, .precincts = PRECINCT_32}), pixels), "resolution 0 of 33 x 32 samples in more than one precinct"));
    CHECK(contains(decode(build({.precincts = PRECINCT_32}), pixels), "samples in more than one precinct"));
    for (const auto& [width, precincts] : {std::array<std::uint32_t, 2>{32, PRECINCT_32}, std::array<std::uint32_t, 2>{240, PRECINCT_256}}) {
        CAPTURE(width, precincts);
        REQUIRE(decode(build({.width = width, .height = width, .levels = 0, .precincts = precincts}), pixels) == std::string());
        CHECK(std::all_of(pixels.begin(), pixels.end(), [](std::uint8_t sample) { return sample == LEVEL_SHIFT; }));
    }
}

TEST_CASE("A frame of more than one tile-part is refused, naming it", "[Codestream_01]")
{
    Bytes pixels;
    CHECK(contains(decode(build({.tile_parts = 2}), pixels), "part 0 of 2"));
    CHECK(contains(decode(build({.tile_parts = 0, .second_tile_part = true}), pixels), "a second tile-part"));
}
