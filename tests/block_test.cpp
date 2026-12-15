/**
 * @file block_test.cpp
 * @brief The HT block decoder's contract on a code block's shape (ITU-T T.800 A.6.1), apart from the frame decoder.
 *
 * RTM BlockDecode_01
 *
 * T.800 A.6.1 sets a code block's nominal size to 2^xcb x 2^ycb with xcb, ycb <= 10 and xcb + ycb <= 12; a block
 * at the edge of its band or precinct is that size clipped. The decoder's step-1 scratch is sized for those shapes,
 * so a shape that fits no nominal block is refused naming its size, even where it holds at most 4096 samples
 * (7 x 585 needs a nominal 8 x 1024), and every clipped nominal shape decodes. The segment is built by the test
 * (CONTRIBUTING.md rule 14).
 */
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../src/IrisHtj2kBlock.hpp"

TEST_CASE("A block shape that fits no nominal code block is refused, naming its size, and every clipped nominal shape decodes", "[BlockDecode_01]")
{
    using Iris::Htj2k::Detail::decode_cleanup;
    // Scup = 2 and a MEL byte of 1s: every quad's MEL event is 0, so no codeword and no MagSgn bit is read and the
    // block decodes to zeros.
    const std::uint8_t segment[] = {0xF2, 0x00};
    std::vector<std::int32_t> samples(Iris::Htj2k::Detail::BLOCK_SAMPLES_MAX);
    // The shapes that reach furthest into the scratch: each power-of-two width at its tallest, and narrower ones.
    for (const auto& [width, height] : {std::pair{1u, 1024u}, std::pair{3u, 1024u}, std::pair{4u, 1024u}, std::pair{7u, 512u},
                                        std::pair{8u, 512u}, std::pair{63u, 63u}, std::pair{64u, 64u}, std::pair{1024u, 3u},
                                        std::pair{1024u, 4u}, std::pair{1u, 1u}}) {
        CAPTURE(width, height);
        std::fill(samples.begin(), samples.end(), 7);
        REQUIRE(decode_cleanup(segment, 9, 10, width, height, samples.data(), width).succeeded());
        CHECK(std::all_of(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(width * height), [](std::int32_t value) { return value == 0; }));
    }
    // At most 4096 samples each, yet past every nominal block: 585 x 7 and 63 x 65 need 1024 x 8 and 64 x 128, and
    // 7 x 585 needs 8 x 1024, whose quad rows run past the scratch.
    for (const auto& [width, height] : {std::pair{585u, 7u}, std::pair{63u, 65u}, std::pair{7u, 585u}}) {
        CAPTURE(width, height);
        const Iris::Result refused = decode_cleanup(segment, 9, 10, width, height, samples.data(), width);
        CHECK(refused.failed());
        CHECK(refused.message.find(std::to_string(width) + " x " + std::to_string(height)) != std::string::npos);
    }
}
