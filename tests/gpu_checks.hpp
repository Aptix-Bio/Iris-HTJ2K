/**
 * @file gpu_checks.hpp
 * @brief The GPU stages' checks on the tests' Vulkan device, shared by the unit tests (gpu_oracle_test.cpp) and the
 * integration tests (rms_case_test.cpp): the device opened once a process, buffers made and read, and a batch of frames
 * decoded through the three stages, each equal to its image.
 *
 * RTM Device_06, Device_07, RoundTrip_01, RoundTrip_02, RoundTrip_03
 *
 * Include it in one source of an executable, after defining VOLK_IMPLEMENTATION there (vulkan_test_device.hpp).
 */
#ifndef IrisHtj2kGpuChecks_hpp
#define IrisHtj2kGpuChecks_hpp

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "IrisHtj2kDevice.hpp"
#include "roundtrip_checks.hpp"
#include "roundtrip_frames.hpp"
#include "vulkan_test_device.hpp"

namespace GpuChecks {

using namespace Iris::Htj2k;
using TestVulkan::Device;

constexpr std::uint32_t RGB = Iris::SIMD::channels_of(Iris::SIMD::PixelLayout::RGB);
/// The planes a batch may take: far more than any batch here needs.
constexpr std::uint64_t PLANE_BYTES_MAX = std::uint64_t {1} << 30;

/// The device every case runs on, opened once a process; the case fails naming what kept it closed.
inline Device& test_device ()
{
    // Emptied by a handler registered after open() returns, opened or not (resetting an empty optional does nothing),
    // so after the loader and its driver are loaded: exit runs the handler before their static destructors, as a
    // driver (MoltenVK) needs. The optional's own destructor, registered before the driver loaded, runs after them
    // and finds it empty; a device still open there would lock a mutex the driver had already destroyed.
    static std::optional<Device> device;
    static const std::string why = [] {
        const Iris::Result opened = Device::open(device);
        std::atexit([] { device.reset(); });
        return opened.succeeded() ? std::string() : opened.message;
    }();
    INFO(why);
    REQUIRE(device.has_value());
    return *device;
}

/// A buffer of `values` made and written.
template <class Value>
    requires std::is_trivially_copyable_v<Value>
inline std::optional<Device::Buffer> buffer_of (Device& device, std::span<const Value> values)
{
    std::optional<Device::Buffer> made;
    const auto bytes = static_cast<std::uint32_t>(std::max<std::size_t>(values.size_bytes(), WORD_BYTES));
    REQUIRE(device.create_buffer(BufferDesc {.bytes = (bytes + WORD_BYTES - 1) / WORD_BYTES * WORD_BYTES}, made).succeeded());
    if (!values.empty()) REQUIRE(device.write_buffer(*made, 0, std::as_bytes(values)).succeeded());
    return made;
}

/// A buffer's first `count` values, read after run().
template <class Value>
    requires std::is_trivially_copyable_v<Value>
inline std::vector<Value> read_values (const Device& device, const Device::Buffer& buffer, std::size_t count)
{
    const std::span<const std::byte> bytes = device.read(buffer);
    REQUIRE(bytes.size() >= count * sizeof(Value));
    std::vector<Value> values(count);
    std::memcpy(values.data(), bytes.data(), count * sizeof(Value));
    return values;
}

/// `frames`, of one shape, decoded as one batch through the three stages; each checked equal to its image.
inline void check_batch (Device& device, const std::vector<const RoundTrip::Frame*>& frames)
{
    FrameStages<Device> stages;
    REQUIRE(make_frame_stages(device, stages).succeeded());
    FrameBatchLayout batch;
    batch.width = frames.front()->width;
    batch.height = frames.front()->height;
    std::vector<std::span<const std::uint8_t>> offered, taken;
    for (const RoundTrip::Frame* frame : frames) offered.emplace_back(frame->codestream);
    REQUIRE(take_frames(batch, offered, PLANE_BYTES_MAX, taken).succeeded());
    REQUIRE(taken.size() == frames.size());

    FrameRun<Device> run;
    REQUIRE(grow_frame_run(device, run, batch).succeeded());
    // The codestreams laid out as the batch says, each followed by the zeros the stage may read past its end.
    std::vector<std::uint8_t> codestreams(batch.codestream_bytes, 0);
    for (std::size_t at = 0; at < taken.size(); ++at) std::copy(taken[at].begin(), taken[at].end(), codestreams.begin() + batch.offsets[at]);
    REQUIRE(device.write_buffer(*run.codestream, 0, std::as_bytes(std::span(codestreams))).succeeded());
    REQUIRE(device.write_buffer(*run.blocks, 0, std::as_bytes(std::span(batch.blocks))).succeeded());
    REQUIRE(record_frames(device, stages, run, batch).succeeded());
    REQUIRE(device.run().succeeded());

    FrameBufferSizes sizes;
    REQUIRE(frame_buffer_sizes(batch, sizes).succeeded());
    const std::vector<std::uint32_t> statuses = read_values<std::uint32_t>(device, *run.status, batch.blocks.size());
    const std::vector<std::uint8_t> rgb = read_values<std::uint8_t>(device, *run.rgb, sizes.rgb);
    std::vector<std::span<const std::uint8_t>> decoded;
    REQUIRE(decoded_frames(batch, statuses, rgb, decoded).succeeded());
    for (std::size_t at = 0; at < frames.size(); ++at) {
        INFO(frames[at]->name);
        CHECK(RoundTrip::first_difference(decoded[at], frames[at]->pixels, frames[at]->width, Iris::SIMD::PixelLayout::RGB) == "");
    }
    INFO(device.last_validation_error());
    CHECK(device.validation_errors() == 0);
}

} // namespace GpuChecks
#endif // IrisHtj2kGpuChecks_hpp
