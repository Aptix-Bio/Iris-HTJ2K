/**
 * @file decode_test.cpp
 * @brief The HTJ2K frame decoder: its codestream parse, tier 2 and HT block decoder against T.800 and T.814.
 *
 * RTM Codestream_01, Tier2_01, BlockDecode_01, FrameDecode_01
 *
 * Every codestream here is built by the test (CONTRIBUTING.md rule 14). A frame whose packets are all empty
 * (T.800 B.10.3: a first header bit of 0) holds only zero coefficients, so it decodes to the colour transform's
 * mid-grey whatever its size, levels and progression order: that case runs the parse, the band and code-block
 * geometry, tier 2 and the transforms together. The block decoder's known answers are cleanup segments worked
 * by hand from T.814 7.3 and its Table C.1, each chosen so that a misplaced stream, a lost sign or a misread
 * bit-plane gives another sample.
 */
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "IrisHtj2k.hpp"
#include "../src/IrisHtj2kBlock.hpp"

namespace {
using Bytes = std::vector<std::uint8_t>;

void put16 (Bytes& to, std::uint32_t value) { to.push_back(static_cast<std::uint8_t>(value >> 8)); to.push_back(static_cast<std::uint8_t>(value)); }
void put32 (Bytes& to, std::uint32_t value) { put16(to, value >> 16); put16(to, value & 0xFFFF); }

/// What a built frame says; each field one a test may break.
struct Frame {
    std::uint32_t width = 240, height = 240, levels = 2, progression = 2, layers = 1, components = 3;
    std::uint32_t style = 0x40, transform = 1, tiles_across = 1, quantization = 0;
    bool          add_coc = false;
};

/// A codestream of `frame` whose every packet is empty: SOC, SIZ, CAP, COD, QCD, SOT, SOD, a byte 0x00 a packet
/// (its one header bit 0, then aligned), EOC.
Bytes build (const Frame& frame)
{
    Bytes out;
    put16(out, 0xFF4F);                                                  // SOC
    put16(out, 0xFF51); put16(out, 38 + 3 * frame.components);           // SIZ
    put16(out, 0x4000);
    put32(out, frame.width); put32(out, frame.height); put32(out, 0); put32(out, 0);
    put32(out, (frame.width + frame.tiles_across - 1) / frame.tiles_across); put32(out, frame.height); put32(out, 0); put32(out, 0);
    put16(out, frame.components);
    for (std::uint32_t c = 0; c < frame.components; ++c) { out.push_back(0x07); out.push_back(1); out.push_back(1); }
    put16(out, 0xFF50); put16(out, 8); put32(out, 0x00020000); put16(out, 0x0003);   // CAP: Part 15, HT only
    put16(out, 0xFF52); put16(out, 12);                                  // COD
    out.push_back(0); out.push_back(static_cast<std::uint8_t>(frame.progression)); put16(out, frame.layers); out.push_back(1);
    out.push_back(static_cast<std::uint8_t>(frame.levels)); out.push_back(4); out.push_back(4);
    out.push_back(static_cast<std::uint8_t>(frame.style)); out.push_back(static_cast<std::uint8_t>(frame.transform));
    if (frame.add_coc) { put16(out, 0xFF53); put16(out, 9); out.push_back(0); out.push_back(0); out.push_back(2); out.push_back(4); out.push_back(4); out.push_back(0x40); out.push_back(1); }
    put16(out, 0xFF5C); put16(out, 3 + 3 * frame.levels + 1);            // QCD: no quantization, 1 guard bit
    out.push_back(static_cast<std::uint8_t>(0x20 | frame.quantization));
    for (std::uint32_t band = 0; band < 3 * frame.levels + 1; ++band) out.push_back(10 << 3);
    const std::uint32_t packets = (frame.levels + 1) * frame.components;
    put16(out, 0xFF90); put16(out, 10); put16(out, 0); put32(out, 12 + 2 + packets); out.push_back(0); out.push_back(1);   // SOT
    put16(out, 0xFF93);                                                  // SOD
    out.insert(out.end(), packets, 0x00);
    put16(out, 0xFFD9);                                                  // EOC
    return out;
}

/// The frame decoded, or the refusal's message.
std::string decode (const Bytes& codestream, Bytes& pixels, std::uint32_t channels = 3)
{
    Iris::Htj2k::FrameInfo info;
    const Iris::Result read = Iris::Htj2k::read_frame_info(codestream, info);
    if (read.failed()) return read.message;
    pixels.assign(std::size_t{info.width} * info.height * channels, 0);
    const Iris::Result decoded = Iris::Htj2k::decode_frame(codestream, pixels, channels);
    return decoded.failed() ? decoded.message : std::string();
}

bool contains (const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }
} // namespace

TEST_CASE("A frame's main header is read: its size, components, depth and levels", "[Codestream_01]")
{
    const Bytes codestream = build({.width = 61, .height = 37, .levels = 5});
    Iris::Htj2k::FrameInfo info;
    REQUIRE(Iris::Htj2k::read_frame_info(codestream, info).succeeded());
    CHECK(info.width == 61);
    CHECK(info.height == 37);
    CHECK(info.components == 3);
    CHECK(info.bit_depth == 8);
    CHECK(info.levels == 5);
}

TEST_CASE("A frame of empty packets decodes to mid-grey at every size, level count and progression order", "[Tier2_01][FrameDecode_01]")
{
    for (const auto& [width, height] : {std::pair{240u, 240u}, std::pair{61u, 37u}, std::pair{1u, 1u}, std::pair{300u, 7u}})
        for (const std::uint32_t levels : {0u, 1u, 2u, 5u})
            for (std::uint32_t progression = 0; progression <= 4; ++progression) {
                CAPTURE(width, height, levels, progression);
                Bytes pixels;
                REQUIRE(decode(build({.width = width, .height = height, .levels = levels, .progression = progression}), pixels).empty());
                CHECK(std::all_of(pixels.begin(), pixels.end(), [](std::uint8_t value) { return value == 128; }));
            }
}

TEST_CASE("A frame decodes to RGBA with its alpha opaque", "[FrameDecode_01]")
{
    Bytes pixels;
    REQUIRE(decode(build({.width = 9, .height = 5}), pixels, 4).empty());
    for (std::size_t pixel = 0; pixel < 45; ++pixel) {
        CHECK(pixels[pixel * 4] == 128);
        CHECK(pixels[pixel * 4 + 3] == 255);
    }
}

TEST_CASE("A frame outside the subset decoded is refused, naming what it holds", "[Codestream_01][FrameDecode_01]")
{
    Bytes pixels;
    CHECK(contains(decode(build({.layers = 2}), pixels), "quality layers"));
    CHECK(contains(decode(build({.transform = 0}), pixels), "9/7"));
    CHECK(contains(decode(build({.style = 0x00}), pixels), "not every block is HT"));
    CHECK(contains(decode(build({.style = 0xC0}), pixels), "not every block is HT"));
    CHECK(contains(decode(build({.tiles_across = 2}), pixels), "more than one tile"));
    CHECK(contains(decode(build({.quantization = 2}), pixels), "quantization style"));
    CHECK(contains(decode(build({.add_coc = true}), pixels), "0xFF53"));
    CHECK(contains(decode(build({.components = 1}), pixels), "1 components"));
    CHECK(contains(decode(build({.levels = 33}), pixels), "33 decomposition levels"));
}

TEST_CASE("A truncated or malformed codestream is refused, never read past its end", "[Codestream_01][Tier2_01]")
{
    const Bytes whole = build({});
    Bytes pixels(240 * 240 * 3);
    CHECK(contains(Iris::Htj2k::decode_frame(Bytes {0x00, 0x01}, pixels, 3).message, "no SOC"));
    for (std::size_t length = 0; length < whole.size() - 2; ++length) {   // every cut short of EOC
        CAPTURE(length);
        const Bytes cut(whole.begin(), whole.begin() + static_cast<std::ptrdiff_t>(length));
        CHECK(Iris::Htj2k::decode_frame(cut, pixels, 3).failed());
    }
    CHECK(contains(Iris::Htj2k::decode_frame(whole, pixels, 5).message, "5 channels"));
    Bytes small(16);
    CHECK(contains(Iris::Htj2k::decode_frame(whole, small, 3).message, "pixels of 16 bytes"));
}

// Block decoder known answers (T.814 7.3). A 2 x 2 block is one quad in the first quad row. Its context is 0, so
// one MEL event says whether it is significant; Table C.1's codeword 0x6 (4 bits) for context 0 gives rho = 1
// (the top-left sample alone), u_off = 0, e_k = 0 and e_1 = 0, so U_q = kappa = 1 and the sample sends one
// MagSgn bit, its sign. The segment: byte 0 MagSgn; byte 1 MEL (its high bit 0: an event 1 in state 0) sharing
// its high nibble with the VLC codeword 0110 and its low nibble with Scup = 2; byte 2 Scup's high bits.
TEST_CASE("The block decoder's known answers: one significant sample, its sign and its bit-plane", "[BlockDecode_01]")
{
    using Iris::Htj2k::Detail::decode_cleanup;
    std::int32_t samples[4];
    const auto decode_quad = [&samples](std::uint8_t magsgn, std::uint32_t missing_msbs, std::uint32_t kmax) {
        const std::uint8_t segment[] = {magsgn, 0x62, 0x00};
        for (std::int32_t& sample : samples) sample = 99;
        return decode_cleanup(segment, missing_msbs, kmax, 2, 2, samples, 2).succeeded();
    };
    REQUIRE(decode_quad(0x01, 0, 1));   // sign bit 1: -1 at bit-plane 0
    CHECK(samples[0] == -1);
    CHECK(samples[1] == 0);
    CHECK(samples[2] == 0);
    CHECK(samples[3] == 0);
    REQUIRE(decode_quad(0x00, 0, 1));   // sign bit 0: +1
    CHECK(samples[0] == 1);
    REQUIRE(decode_quad(0x01, 0, 3));   // the cleanup two bit-planes up: 1 there, with the half bit below, is 6
    CHECK(samples[0] == -6);
}

TEST_CASE("A block of no significant sample decodes to zeros", "[BlockDecode_01]")
{
    // Scup = 2 and a MEL byte of 1s: every quad's MEL event is 0, so no codeword and no MagSgn bit is read.
    const std::uint8_t segment[] = {0xF2, 0x00};
    std::vector<std::int32_t> samples(64 * 64, 7);
    REQUIRE(Iris::Htj2k::Detail::decode_cleanup(segment, 9, 10, 64, 64, samples.data(), 64).succeeded());
    CHECK(std::all_of(samples.begin(), samples.end(), [](std::int32_t value) { return value == 0; }));
}

TEST_CASE("A malformed block is refused, naming what it breaks", "[BlockDecode_01]")
{
    using Iris::Htj2k::Detail::decode_cleanup;
    std::vector<std::int32_t> samples(64 * 64);
    const std::uint8_t one[] = {0x00};
    CHECK(contains(decode_cleanup(one, 0, 1, 4, 4, samples.data(), 4).message, "below 2"));
    const std::uint8_t long_scup[] = {0x00, 0x0F, 0x01};   // Scup = 31, longer than the segment
    CHECK(contains(decode_cleanup(long_scup, 0, 1, 4, 4, samples.data(), 4).message, "Scup 31"));
    const std::uint8_t quad[] = {0x01, 0x62, 0x00};
    CHECK(contains(decode_cleanup(quad, 1, 1, 2, 2, samples.data(), 2).message, "missing bit-planes"));
    CHECK(contains(decode_cleanup(quad, 0, 31, 2, 2, samples.data(), 2).message, "missing bit-planes"));
    CHECK(contains(decode_cleanup(quad, 0, 1, 2048, 2, samples.data(), 2048).message, "2048 x 2"));
}
