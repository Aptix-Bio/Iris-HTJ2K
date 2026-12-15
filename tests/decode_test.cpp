/**
 * @file decode_test.cpp
 * @brief The HTJ2K frame decoder: its codestream parse, tier 2 and HT block decoder against T.800 and T.814.
 *
 * RTM Codestream_01, Tier2_01, BlockDecode_01, FrameDecode_01
 *
 * Every codestream here is built by the test (CONTRIBUTING.md rule 14). A frame whose packets are all empty
 * (T.800 B.10.3: a first header bit of 0) holds only zero coefficients, so it decodes to the color transform's
 * mid-gray whatever its size, levels and progression order: that case runs the parse, the band and code-block
 * geometry, tier 2 and the transforms together. The block decoder's known answers are cleanup segments worked
 * by hand from T.814 7.3 and its Table C.1, each chosen so that a misplaced stream, a lost sign or a misread
 * bit-plane gives another sample. A refusal's test breaks one field of a built codestream, or cuts it after SOD to
 * show that a bound on the frame's size is applied before tier 2 reads the tile-part.
 */
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "IrisHtj2k.hpp"
#include "codestream_builder.hpp"
#include "../src/IrisHtj2kBlock.hpp"
#include "../src/IrisHtj2kFrame.hpp"
#include "decode_checks.hpp"

namespace {
using DecodeChecks::contains;
using DecodeChecks::decode;

/// The SOT and SOD markers' bytes (T.800 Table A.2), to find them in a built codestream.
/// A pixel layout no PixelLayout enumerator names, as an integer cast by a caller arrives.
constexpr std::uint32_t FIVE_CHANNELS = 5;
constexpr std::array<std::uint8_t, 2> SOT_MARKER {0xFF, 0x90}, SOD_MARKER {0xFF, 0x93};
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

TEST_CASE("A frame of empty packets decodes to mid-gray at every size, level count and progression order", "[Tier2_01][FrameDecode_01]")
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
    using Iris::SIMD::PixelLayout;
    constexpr std::uint32_t WIDTH = 9, HEIGHT = 5, RGBA = Iris::SIMD::channels_of(PixelLayout::RGBA);
    constexpr std::uint32_t ALPHA = Iris::SIMD::channels_of(PixelLayout::RGB);   // alpha follows R, G and B
    Bytes pixels;
    REQUIRE(decode(build({.width = WIDTH, .height = HEIGHT}), pixels, PixelLayout::RGBA).empty());
    for (std::size_t pixel = 0; pixel < std::size_t{WIDTH} * HEIGHT; ++pixel) {
        CHECK(pixels[pixel * RGBA] == Iris::SIMD::COLOR_LEVEL_SHIFT);   // an empty frame's samples are 0, level-shifted
        CHECK(pixels[pixel * RGBA + ALPHA] == Iris::SIMD::COLOR_OPAQUE);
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

TEST_CASE("A truncated or malformed codestream is refused by name, each read within its bytes", "[Codestream_01][Tier2_01]")
{
    const Bytes whole = build({});
    Bytes pixels(240 * 240 * 3);
    CHECK(contains(Iris::Htj2k::decode_frame(Bytes {0x00, 0x01}, pixels, Iris::SIMD::PixelLayout::RGB).message, "no SOC"));
    for (std::size_t length = 0; length < whole.size() - 2; ++length) {   // every cut short of EOC
        CAPTURE(length);
        const Bytes cut(whole.begin(), whole.begin() + static_cast<std::ptrdiff_t>(length));
        CHECK(Iris::Htj2k::decode_frame(cut, pixels, Iris::SIMD::PixelLayout::RGB).failed());
    }
    CHECK(contains(Iris::Htj2k::decode_frame(whole, pixels, static_cast<Iris::SIMD::PixelLayout>(FIVE_CHANNELS)).message, "5 channels"));
    Bytes small(16);
    CHECK(contains(Iris::Htj2k::decode_frame(whole, small, Iris::SIMD::PixelLayout::RGB).message, "pixels of 16 bytes"));
}

TEST_CASE("A refusal of the main or tile-part header names the field and the value read", "[Codestream_01]")
{
    Bytes pixels;
    CHECK(contains(Iris::Htj2k::decode_frame(Bytes {0x00, 0x01}, pixels, Iris::SIMD::PixelLayout::RGB).message, "0x0001"));
    CHECK(contains(decode(build({.width = 0}), pixels), "Xsiz 0"));
    CHECK(contains(decode(build({.tiles_across = 2}), pixels), "XTsiz 120"));
    // SIZ's second component given 12 bits (Ssiz 0x0B), after SOC, SIZ, Lsiz, Rsiz, the eight sizes and Csiz.
    constexpr std::size_t SECOND_SSIZ = 2 + 2 + 2 + 2 + 8 * 4 + 2 + 3;
    Bytes depths = build({});
    depths[SECOND_SSIZ] = 0x0B;
    const std::string differing = decode(depths, pixels);
    CHECK(contains(differing, "component 0 of 8 bits"));
    CHECK(contains(differing, "component 1 of 12 bits"));
    // Lsot given 11, past the 10 bytes an SOT marker holds.
    Bytes lsot = build({});
    const auto sot = std::search(lsot.begin(), lsot.end(), SOT_MARKER.begin(), SOT_MARKER.end());
    REQUIRE(sot != lsot.end());
    *(sot + 3) = 11;
    CHECK(contains(decode(lsot, pixels), "Lsot 11"));
}

TEST_CASE("read_frame_info refuses a resolution of more than one precinct, so the size it returns is bounded", "[Codestream_01]")
{
    Iris::Htj2k::FrameInfo info;
    const Iris::Result wide = Iris::Htj2k::read_frame_info(build({.width = 32769, .height = 7}), info);
    CHECK(wide.failed());
    CHECK(contains(wide.message, "more than one precinct"));
    const Iris::Result widest = Iris::Htj2k::read_frame_info(build({.width = 0xFFFFFFFF, .height = 0xFFFFFFFF}), info);
    CHECK(widest.failed());
    CHECK(contains(widest.message, "more than one precinct"));
    REQUIRE(Iris::Htj2k::read_frame_info(build({.width = 32768, .height = 7}), info).succeeded());   // one precinct of 2^15
    CHECK(info.width == 32768);
}

TEST_CASE("A pixel span of any size other than SIZ's width x height x channels is refused, naming both", "[FrameDecode_01]")
{
    const Bytes codestream = build({});
    Bytes longer(240 * 240 * 3 + 1);
    const Iris::Result refused = Iris::Htj2k::decode_frame(codestream, longer, Iris::SIMD::PixelLayout::RGB);
    CHECK(refused.failed());
    CHECK(contains(refused.message, "pixels of 172801 bytes"));
    CHECK(contains(refused.message, "172800 bytes"));
    Bytes exact(240 * 240 * 4);
    CHECK(Iris::Htj2k::decode_frame(codestream, exact, Iris::SIMD::PixelLayout::RGBA).succeeded());
}

TEST_CASE("A frame's pixel bytes are counted in 64 bits, so a count of 2^32 is refused naming it", "[FrameDecode_01]")
{
    // 32768 x 32768 RGBA is 2^32 bytes, which a 32-bit size_t wraps to 0, the size of the span given.
    Bytes none;
    const Iris::Result refused = Iris::Htj2k::decode_frame(build({.width = 32768, .height = 32768}), none, Iris::SIMD::PixelLayout::RGBA);
    CHECK(refused.failed());
    CHECK(contains(refused.message, "4294967296 bytes"));
}

TEST_CASE("decode_frame checks the pixel span against SIZ before it reads the tile-part and lays out tier 2", "[Tier2_01][FrameDecode_01]")
{
    // The tile-part cut after SOD: tier 2 would refuse it, but the span is refused first.
    const Bytes whole = build({});
    const auto sod = std::search(whole.begin(), whole.end(), SOD_MARKER.begin(), SOD_MARKER.end());
    REQUIRE(sod != whole.end());
    const Bytes cut(whole.begin(), sod + 2);
    Bytes small(16);
    CHECK(contains(Iris::Htj2k::decode_frame(cut, small, Iris::SIMD::PixelLayout::RGB).message, "pixels of 16 bytes"));
}

TEST_CASE("read_frame refuses a frame whose planes pass the caller's samples before tier 2 lays it out", "[Tier2_01]")
{
    // 240 x 240 x 3 components: 172,800 plane samples. The tile-part cut after SOD shows that the bound comes first.
    const Bytes whole = build({});
    const auto sod = std::search(whole.begin(), whole.end(), SOD_MARKER.begin(), SOD_MARKER.end());
    REQUIRE(sod != whole.end());
    const Bytes cut(whole.begin(), sod + 2);
    Iris::Htj2k::Detail::FrameLayout layout;
    const Iris::Result refused = Iris::Htj2k::Detail::read_frame(cut, 172799, layout);
    CHECK(refused.failed());
    CHECK(contains(refused.message, "172800 plane samples"));
    CHECK(contains(refused.message, "172799"));
    REQUIRE(Iris::Htj2k::Detail::read_frame(whole, 172800, layout).succeeded());
    CHECK(layout.width == 240);
    CHECK(layout.height == 240);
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

// The step-2 kernel's lanes gather at most 25 MagSgn bits a sample (missing bit-planes + 2), which 8-bit frames never
// reach; a block that may hold more is refused by name, as the decoder's other unsupported options are (decided
// 2026-12-14 by the maintainer: one path, no scalar step 2 beside the kernel).
TEST_CASE("A block whose samples may hold more MagSgn bits than the kernel's lanes gather is refused, naming its bit-planes", "[BlockDecode_01]")
{
    using Iris::Htj2k::Detail::decode_cleanup;
    std::int32_t samples[4];
    const std::uint8_t quad[] = {0x01, 0x62, 0x00};
    REQUIRE(decode_cleanup(quad, 23, 25, 2, 2, samples, 2).succeeded());   // 25 bits: the kernel's
    const Iris::Result refused = decode_cleanup(quad, 24, 25, 2, 2, samples, 2);
    CHECK(refused.failed());
    CHECK(contains(refused.message, "24 missing bit-planes"));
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
