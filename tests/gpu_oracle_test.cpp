/**
 * @file gpu_oracle_test.cpp
 * @brief The GPU stages' shaders, run on the tests' Vulkan device, against T.800's equations and the lossless round trip.
 *
 * RTM Device_02, Device_03, Device_04, Device_06, Device_07, RoundTrip_01, RoundTrip_02
 *
 * Each stage is held to an oracle, and none to the CPU kernel it mirrors (the review item Htj2kExactAgainstTheStandard):
 * the inverse color stage to T.800 G.1.2 and G.2.1 over every pixel it writes, the inverse 5/3 stage to F.3.7 and F.4.8
 * (t800_oracle.hpp, the CPU kernels' oracle too), and the HT cleanup stage, with the other two behind it, to the images
 * the round trip's frames were encoded from (roundtrip_frames.hpp): a lossless frame decoded by any right decoder equals
 * its image. The device (vulkan_test_device.hpp) is Mesa's lavapipe on the Linux CI cells and a machine's GPU where it
 * has one; its validation layer, where installed, reports no error in any case.
 *
 * Built only with IRIS_HTJ2K_TEST_VULKAN, in its own executable, so a cell without a Vulkan driver builds and runs the
 * rest; where it is built, a missing driver fails every case naming what is missing.
 */
#define VOLK_IMPLEMENTATION
#include "gpu_checks.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "IrisHtj2k.hpp"
#include "IrisHtj2kDevice.hpp"
#include "roundtrip_frames.hpp"
#include "t800_oracle.hpp"

using namespace Iris::Htj2k;
using TestVulkan::Device;
using namespace GpuChecks;

namespace {

constexpr std::uint32_t SEED = 20261215;

struct WaveletShape { std::uint32_t width, height; };
struct WaveletOrigin { std::uint32_t x0, y0; };
constexpr WaveletShape  WAVELET_SHAPES[]  = {{1, 1}, {2, 1}, {1, 2}, {3, 5}, {7, 1}, {13, 9}, {64, 3}, {240, 17}, {257, 31}};
constexpr WaveletOrigin WAVELET_ORIGINS[] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {3, 5}};
constexpr std::uint32_t WAVELET_LEVELS[]  = {1, 2, 3, 5};
constexpr std::uint32_t WAVELET_PLANES    = 2;   // two planes a dispatch, so a plane's stride is checked

/// Two planes of level-shifted samples taken to T.800's forward subbands by the oracle, then returned by the stage.
void check_inverse_53 (Device& device, const Device::Pipeline& pipeline, WaveletShape shape, WaveletOrigin origin, std::uint32_t levels,
                       std::mt19937& draw)
{
    INFO(shape.width << " x " << shape.height << " at (" << origin.x0 << ", " << origin.y0 << "), " << levels << " levels");
    std::uniform_int_distribution<std::int32_t> level_shifted(-128, 127);
    const std::size_t samples = std::size_t {shape.width} * shape.height;
    T800Oracle::Samples source(samples * WAVELET_PLANES), subbands;
    for (std::int32_t& value : source) value = level_shifted(draw);
    for (std::uint32_t plane = 0; plane < WAVELET_PLANES; ++plane) {
        const auto first = source.begin() + static_cast<std::ptrdiff_t>(plane * samples);
        const T800Oracle::Samples one = T800Oracle::oracle_2d(T800Oracle::Samples(first, first + static_cast<std::ptrdiff_t>(samples)),
                                                              shape.width, shape.height, origin.x0, origin.y0, levels);
        subbands.insert(subbands.end(), one.begin(), one.end());
    }
    const auto planes = buffer_of<std::int32_t>(device, subbands);
    std::optional<Device::Buffer> scratch;
    REQUIRE(device.create_buffer(BufferDesc {.bytes = planes->bytes()}, scratch).succeeded());
    REQUIRE(record_inverse_53(device, pipeline,
                              WaveletBuffers<Device> {*planes, *scratch, WAVELET_PLANES, shape.width, shape.height, origin.x0, origin.y0, levels})
                .succeeded());
    REQUIRE(device.run().succeeded());
    CHECK(read_values<std::int32_t>(device, *planes, source.size()) == source);
}

} // namespace

TEST_CASE("The tests' Vulkan device opens, offers the stages' operations and makes their pipelines", "[Device_07]")
{
    Device& device = test_device();
    INFO("device " << device.name());
    FrameStages<Device> stages;
    REQUIRE(make_frame_stages(device, stages).succeeded());
    CHECK(device.validation_errors() == 0);
}

TEST_CASE("The inverse color stage on the GPU equals T.800's G.1.2 and G.2.1 at every pixel count", "[Device_02][Device_07]")
{
    Device& device = test_device();
    INFO("device " << device.name());
    std::optional<Device::Pipeline> pipeline;
    REQUIRE(make_inverse_color(device, pipeline).succeeded());
    std::mt19937 draw(SEED);
    std::uniform_int_distribution<int> sample(0, 255);
    // Below, at and past a workgroup's pixels, a partial invocation, and past one dispatch's x groups of a workgroup.
    for (const std::uint32_t pixels : {1u, 3u, 4u, 255u, 256u, 257u, 65539u}) {
        INFO(pixels << " pixels");
        std::vector<std::uint8_t> image(std::size_t {pixels} * RGB);
        for (std::uint8_t& value : image) value = static_cast<std::uint8_t>(sample(draw));
        std::vector<std::int32_t> y0(pixels), y1(pixels), y2(pixels);
        for (std::uint32_t at = 0; at < pixels; ++at) {
            std::int32_t y[3];
            T800Oracle::oracle_color(image[at * RGB], image[at * RGB + 1], image[at * RGB + 2], y);
            y0[at] = y[0];
            y1[at] = y[1];
            y2[at] = y[2];
        }
        const auto b0 = buffer_of<std::int32_t>(device, y0), b1 = buffer_of<std::int32_t>(device, y1), b2 = buffer_of<std::int32_t>(device, y2);
        std::optional<Device::Buffer> rgb;
        REQUIRE(device.create_buffer(BufferDesc {.bytes = static_cast<std::uint32_t>(inverse_color_rgb_bytes(pixels))}, rgb).succeeded());
        REQUIRE(record_inverse_color(device, *pipeline, ColorBuffers<Device> {*b0, *b1, *b2, *rgb, pixels}).succeeded());
        REQUIRE(device.run().succeeded());
        const std::vector<std::uint8_t> decoded = read_values<std::uint8_t>(device, *rgb, image.size());
        CHECK(RoundTrip::first_difference(decoded, image, pixels, Iris::SIMD::PixelLayout::RGB) == "");
    }
    INFO(device.last_validation_error());
    CHECK(device.validation_errors() == 0);
}

TEST_CASE("The inverse 5/3 stage on the GPU returns T.800's forward subbands to their samples, every shape, parity and level",
          "[Device_04][Device_07]")
{
    Device& device = test_device();
    INFO("device " << device.name());
    std::optional<Device::Pipeline> pipeline;
    REQUIRE(make_inverse_53(device, pipeline).succeeded());
    std::mt19937 draw(SEED);
    for (const WaveletShape shape : WAVELET_SHAPES) {
        for (const WaveletOrigin origin : WAVELET_ORIGINS) {
            for (const std::uint32_t levels : WAVELET_LEVELS) check_inverse_53(device, *pipeline, shape, origin, levels, draw);
        }
    }
    INFO(device.last_validation_error());
    CHECK(device.validation_errors() == 0);
}

TEST_CASE("Every synthetic round-trip frame decodes on the GPU, through the HT cleanup, inverse 5/3 and color stages, to its image",
          "[Device_03][Device_06][Device_07][RoundTrip_01]")
{
    Device& device = test_device();
    INFO("device " << device.name());
    for (const RoundTrip::Frame& frame : RoundTrip::frames()) {
        INFO(frame.name);
        check_batch(device, {&frame});
    }
}

TEST_CASE("The J2K chain's 8 x 8 noise tiles decode on the GPU as one batch, each to its noise", "[Device_03][Device_06][Device_07][RoundTrip_02]")
{
    Device& device = test_device();
    INFO("device " << device.name());
    std::vector<const RoundTrip::Frame*> tiles;
    for (const RoundTrip::Frame& frame : RoundTrip::j2k_chain_frames()) tiles.push_back(&frame);
    check_batch(device, tiles);
}
