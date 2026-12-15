/**
 * @file roundtrip_checks.hpp
 * @brief The round trip's checks, shared by the unit and integration tests: a frame decoded by OpenJPEG, and by this
 * library on every Highway target the build compiled, equals its image.
 *
 * RTM RoundTrip_01, RoundTrip_02, RoundTrip_03, FrameDecode_01
 *
 * Each SIMD target the build compiled and the CPU runs is chosen in turn through Iris::SIMD (simd_targets,
 * choose_simd_target), so the dispatched kernels are each held to the images, and a kernel wrong on one target only
 * fails naming it.
 */
#ifndef IrisHtj2kRoundTripChecks_hpp
#define IrisHtj2kRoundTripChecks_hpp

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "IrisHtj2k.hpp"
#include "roundtrip_frames.hpp"

namespace RoundTrip {

using Iris::Htj2k::decode_frame;

constexpr std::uint32_t RGB  = Iris::SIMD::COLOUR_CHANNELS_RGB;
constexpr std::uint32_t RGBA = Iris::SIMD::COLOUR_CHANNELS_RGBA;

/// Where `decoded` first differs from `image`, both `channels` bytes a pixel `width` pixels a row: the pixel, the channel
/// and both values, or their sizes where those differ; empty where they are equal. A failing check quotes this instead of
/// two whole images.
inline std::string first_difference (std::span<const std::uint8_t> decoded, std::span<const std::uint8_t> image, std::uint32_t width,
                              std::uint32_t channels)
{
    if (decoded.size() != image.size()) return std::to_string(decoded.size()) + " bytes decoded against the image's " + std::to_string(image.size());
    for (std::size_t at = 0; at < image.size(); ++at) {
        if (decoded[at] == image[at]) continue;
        const std::size_t pixel = at / channels;
        return "pixel (" + std::to_string(pixel % width) + ", " + std::to_string(pixel / width) + ") channel " + std::to_string(at % channels) +
               ": decoded " + std::to_string(decoded[at]) + ", the image " + std::to_string(image[at]);
    }
    return {};
}

/// The frame's image with an opaque alpha after each pixel, as decode_frame writes RGBA.
inline std::vector<std::uint8_t> with_alpha (const std::vector<std::uint8_t>& rgb)
{
    std::vector<std::uint8_t> rgba;
    rgba.reserve(rgb.size() / RGB * RGBA);
    for (std::size_t at = 0; at < rgb.size(); at += RGB) {
        rgba.insert(rgba.end(), rgb.begin() + static_cast<std::ptrdiff_t>(at), rgb.begin() + static_cast<std::ptrdiff_t>(at + RGB));
        rgba.push_back(Iris::SIMD::COLOUR_OPAQUE);
    }
    return rgba;
}

/// Each frame decoded by OpenJPEG to its image.
inline void check_openjpeg (const std::vector<Frame>& frames)
{
    for (const Frame& frame : frames) {
        INFO(frame.name);
        std::vector<std::uint8_t> decoded;
        std::uint32_t width = 0, height = 0;
        const std::string why = openjpeg_decode(frame.codestream, decoded, width, height);
        INFO(why);
        CHECK(first_difference(decoded, frame.pixels, frame.width, RGB) == "");
    }
}

/// Each frame decoded by this library to its image, RGB and RGBA, on every Highway target built; RGBA on the best target
/// alone where `rgba_every_target` is false, for a set too large to decode twice on each.
inline void check_every_target (const std::vector<Frame>& frames, bool rgba_every_target)
{
    std::vector<Iris::SIMD::SimdTarget> targets;
    REQUIRE(Iris::SIMD::simd_targets(targets).succeeded());
    REQUIRE_FALSE(targets.empty());
    std::string names;
    for (const Iris::SIMD::SimdTarget& target : targets) {
        names += (names.empty() ? "" : " ") + target.name;
        REQUIRE(Iris::SIMD::choose_simd_target(target.bit).succeeded());
        INFO("SIMD target " << target.name);
        const bool rgba = rgba_every_target || target.bit == targets.front().bit;
        for (const Frame& frame : frames) {
            INFO(frame.name);
            std::vector<std::uint8_t> rgb(frame.pixels.size());
            const Iris::Result decoded = decode_frame(frame.codestream, rgb, RGB);
            INFO(decoded.message);
            CHECK(decoded.succeeded());   // each refused frame named, and the rest still decoded
            if (decoded.failed()) continue;
            CHECK(first_difference(rgb, frame.pixels, frame.width, RGB) == "");
            if (!rgba) continue;
            std::vector<std::uint8_t> with(frame.pixels.size() / RGB * RGBA);
            REQUIRE(decode_frame(frame.codestream, with, RGBA).succeeded());
            CHECK(first_difference(with, with_alpha(frame.pixels), frame.width, RGBA) == "");
        }
    }
    REQUIRE(Iris::SIMD::choose_simd_target(0).succeeded());   // the best runnable target again
    INFO("SIMD targets run: " << names << "; frames: " << frames.size());   // shown under --success, the evidence
    CHECK(names.size() > 0);
}

} // namespace RoundTrip
#endif // IrisHtj2kRoundTripChecks_hpp
