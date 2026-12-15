/**
 * @file roundtrip_test.cpp
 * @brief The lossless round trip on the CPU: frames encoded by OpenJPH come back as the images encoded, through OpenJPEG
 * 2.5.4 and through this library's decoder on every Highway target the build compiled.
 *
 * RTM RoundTrip_01, RoundTrip_02, FrameDecode_01
 *
 * A lossless frame's oracle is its own image: T.800's reversible path returns every sample exactly, so a decode equal to
 * the image the encoder was given is right, whatever implementation is asked. OpenJPEG decodes each frame as well, a
 * second implementation beside the oracle (the review item Htj2kExactAgainstTheStandard).
 *
 * Two sets of frames: synthetic images in many shapes and codings (RoundTrip_01), and the J2K chain, 8 x 8 tiles of
 * noise made JPEG 2000 lossless by OpenJPEG and HTJ2K from its decode, the CI's stand-in for a slide (RoundTrip_02). A
 * real slide's frames, read through libdicom, are the integration tests' (rms_case_test.cpp, RoundTrip_03).
 *
 * Each SIMD target the build compiled and the CPU runs is chosen in turn through Iris::SIMD (simd_targets,
 * choose_simd_target), so the dispatched kernels are each held to the images, and a kernel wrong on one target only
 * fails naming it.
 */
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "IrisHtj2k.hpp"
#include "roundtrip_checks.hpp"
#include "roundtrip_frames.hpp"

using namespace RoundTrip;


TEST_CASE("OpenJPEG decodes every synthetic round-trip frame to the image OpenJPH encoded", "[RoundTrip_01]")
{
    check_openjpeg(frames());
}

TEST_CASE("Every synthetic round-trip frame decodes to the image OpenJPH encoded, RGB and RGBA, on every SIMD target built",
          "[RoundTrip_01][FrameDecode_01]")
{
    check_every_target(frames(), true);
}

TEST_CASE("The J2K chain's 8 x 8 noise tiles, JPEG 2000 lossless to HTJ2K, decode to the noise on every SIMD target built",
          "[RoundTrip_02][FrameDecode_01]")
{
    check_openjpeg(j2k_chain_frames());
    check_every_target(j2k_chain_frames(), false);
}

TEST_CASE("Iris::SIMD chooses each target it lists, refuses one this CPU does not run naming it, and BEST restores them all",
          "[RoundTrip_01]")
{
    using Iris::SIMD::SimdTarget;
    std::vector<Iris::SIMD::RunnableTarget> targets;
    REQUIRE(Iris::SIMD::simd_targets(targets).succeeded());
    REQUIRE_FALSE(targets.empty());
    for (const Iris::SIMD::RunnableTarget& target : targets) CHECK(Iris::SIMD::choose_simd_target(target.target).succeeded());
    // A named target no CPU runs alongside this one's: Arm's SVE where x86 targets are listed, x86's SSE2 elsewhere.
    const auto listed = [&targets](SimdTarget wanted) {
        return std::any_of(targets.begin(), targets.end(),
                           [wanted](const Iris::SIMD::RunnableTarget& target) { return target.target == wanted; });
    };
    const SimdTarget absent = listed(SimdTarget::SSE2) ? SimdTarget::SVE : SimdTarget::SSE2;
    REQUIRE_FALSE(listed(absent));
    const Iris::Result refused = Iris::SIMD::choose_simd_target(absent);
    CHECK(refused.failed());
    const std::string absent_name = absent == SimdTarget::SVE ? "SVE" : "SSE2";   // Highway's spelling
    CHECK(refused.message.find(absent_name + " (bit " + std::to_string(static_cast<std::int64_t>(absent)) + ")") != std::string::npos);
    // A value no enumerator holds, as a caller's cast integer arrives: refused, its bit named.
    constexpr std::int64_t UNNAMED_BIT = 1;
    const Iris::Result unnamed = Iris::SIMD::choose_simd_target(static_cast<SimdTarget>(UNNAMED_BIT));
    CHECK(unnamed.failed());
    CHECK(unnamed.message.find("an unnamed target (bit 1)") != std::string::npos);
    std::vector<Iris::SIMD::RunnableTarget> again;
    REQUIRE(Iris::SIMD::simd_targets(again).succeeded());
    CHECK(again.size() == targets.size());   // the refusal left every target runnable
}
