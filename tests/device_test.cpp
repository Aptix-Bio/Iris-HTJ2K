/**
 * @file device_test.cpp
 * @brief The device layer (IrisHtj2kDevice.hpp) on the Vulkan device this machine offers.
 *
 * RTM Device_01, Device_02, Device_03
 *
 * Every case but the last makes the rudimentary Vulkan device with the Khronos validation layer and
 * requires that it reported no error. A machine with no Vulkan device, or without the layer, fails
 * each such case naming what is missing (CONTRIBUTING.md rule 10: no test is skipped).
 *
 * The inverse colour stage is held to the CPU kernel, Iris::SIMD::inverse_reversible_colour, byte
 * for byte: on components the CPU's forward transform made from random pixels, so every value is
 * one a lossless codestream carries, and on components past that range, which both hold to 0..255.
 * Pixel counts on either side of the shader's invocations and workgroups reach its tail paths.
 */
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "IrisHtj2k.hpp"
#include "IrisHtj2kDevice.hpp"
#include "../src/IrisHtj2kBlock.hpp"

using namespace Iris::Htj2k;
using Device = VulkanDevice_t;

namespace {

constexpr auto          FLUSH_BOUND = std::chrono::seconds(10);
constexpr std::uint32_t RANDOM_SEED = 20261212;

/// A type that offers none of the operations, which the concepts must refuse.
struct NoDevice {
    struct Pipeline {};
    struct Buffer {};
};
static_assert(RecordingDevice<VulkanDevice_t> && ComputeDevice<VulkanDevice_t>);
static_assert(!RecordingDevice<NoDevice> && !ComputeDevice<NoDevice>, "a type without the operations is no device");

VulkanDevice made_device ()
{
    VulkanDevice device;
    const Iris::Result made = create_vulkan_device(VulkanDeviceDesc{.validation = true}, device);
    INFO(made.message);
    REQUIRE(made.succeeded());
    REQUIRE(device != nullptr);  // a warning made no device: this machine offers none to test
    return device;
}

Device::Buffer made_buffer (Device& device, std::uint32_t bytes, Memory memory)
{
    std::optional<Device::Buffer> buffer;
    const Iris::Result made = device.create_buffer(BufferDesc{.bytes = bytes, .memory = memory}, buffer);
    INFO(made.message);
    REQUIRE(made.succeeded());
    return std::move(*buffer);
}

void require_flushed (Device& device)
{
    Ticket ticket = 0;
    const Iris::Result submitted = device.submit(ticket);
    INFO(submitted.message);
    REQUIRE(submitted.succeeded());
    const Iris::Result flushed = device.flush(FLUSH_BOUND);
    INFO(flushed.message);
    REQUIRE(flushed.succeeded());
    REQUIRE(device.is_complete(ticket));
}

std::vector<std::byte> bytes_of (std::span<const std::int32_t> values)
{
    std::vector<std::byte> bytes(values.size_bytes());
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

/// The inverse colour stage run on `device` over `y0`, `y1` and `y2`, its pixels read back.
std::vector<std::uint8_t> gpu_inverse_colour (Device& device, const Device::Pipeline& pipeline, const std::vector<std::int32_t>& y0,
                                              const std::vector<std::int32_t>& y1, const std::vector<std::int32_t>& y2)
{
    const auto pixels          = static_cast<std::uint32_t>(y0.size());
    const auto component_bytes = static_cast<std::uint32_t>(pixels * sizeof(std::int32_t));
    const auto rgb_bytes       = static_cast<std::uint32_t>(inverse_colour_rgb_bytes(pixels));
    const Device::Buffer b0   = made_buffer(device, component_bytes, Memory::DEVICE_LOCAL);
    const Device::Buffer b1   = made_buffer(device, component_bytes, Memory::DEVICE_LOCAL);
    const Device::Buffer b2   = made_buffer(device, component_bytes, Memory::DEVICE_LOCAL);
    const Device::Buffer rgb  = made_buffer(device, rgb_bytes, Memory::DEVICE_LOCAL);
    const Device::Buffer host = made_buffer(device, rgb_bytes, Memory::HOST_COHERENT);
    REQUIRE(device.write_buffer(b0, 0, bytes_of(y0)).succeeded());
    REQUIRE(device.write_buffer(b1, 0, bytes_of(y1)).succeeded());
    REQUIRE(device.write_buffer(b2, 0, bytes_of(y2)).succeeded());
    const Iris::Result recorded = record_inverse_colour(device, pipeline, ColourBuffers<Device>{b0, b1, b2, rgb, pixels});
    INFO(recorded.message);
    REQUIRE(recorded.succeeded());
    REQUIRE(device.copy_buffer(rgb, host).succeeded());
    require_flushed(device);
    std::span<const std::byte> read;
    REQUIRE(device.mapped(host, read).succeeded());
    std::vector<std::uint8_t> gpu(std::size_t{pixels} * Iris::SIMD::COLOUR_CHANNELS_RGB);
    std::memcpy(gpu.data(), read.data(), gpu.size());
    return gpu;
}

} // namespace

TEST_CASE("A buffer written on the device and copied to host memory reads back as written", "[Device_01]")
{
    const VulkanDevice device = made_device();
    INFO(device->name());
    const std::vector<std::int32_t> values{-7, 0, 1, 255, 65536, -2147483647, 42, 3};
    const std::vector<std::byte> written = bytes_of(values);
    const auto bytes = static_cast<std::uint32_t>(written.size());
    const Device::Buffer local = made_buffer(*device, bytes, Memory::DEVICE_LOCAL);
    const Device::Buffer host  = made_buffer(*device, bytes, Memory::HOST_COHERENT);
    REQUIRE(device->write_buffer(local, 0, written).succeeded());
    REQUIRE(device->copy_buffer(local, host).succeeded());
    require_flushed(*device);
    std::span<const std::byte> read;
    REQUIRE(device->mapped(host, read).succeeded());
    REQUIRE(std::vector<std::byte>(read.begin(), read.end()) == written);
    REQUIRE(device->validation_errors() == 0);
}

TEST_CASE("The device refuses what no stage may ask of it, naming the value", "[Device_01]")
{
    const VulkanDevice device = made_device();
    const Device::Buffer local = made_buffer(*device, 16, Memory::DEVICE_LOCAL);
    const std::vector<std::byte> twenty(20);
    const Iris::Result past = device->write_buffer(local, 0, twenty);
    REQUIRE(past.failed());
    REQUIRE(past.message.find("20 bytes") != std::string::npos);
    std::span<const std::byte> read;
    REQUIRE(device->mapped(local, read).failed());
    REQUIRE(device->copy_buffer(local, local).failed());
    std::optional<Device::Buffer> odd;
    REQUIRE(device->create_buffer(BufferDesc{.bytes = 6}, odd).failed());
    REQUIRE(!odd.has_value());
    std::optional<Device::Pipeline> pipeline;
    REQUIRE(make_inverse_colour(*device, pipeline).succeeded());
    const std::array<const Device::Buffer*, 1> one{&local};
    const std::uint32_t pixels = 1;
    const Iris::Result short_of_buffers = device->dispatch(Dispatch<Device>{.pipeline = *pipeline, .push_constants = std::as_bytes(std::span(&pixels, 1)), .buffers = one});
    REQUIRE(short_of_buffers.failed());
    REQUIRE(short_of_buffers.message.find("1 buffers for a pipeline that binds 4") != std::string::npos);
    REQUIRE(record_inverse_colour(*device, *pipeline, ColourBuffers<Device>{local, local, local, local, 5}).failed());
    const std::array<const Device::Buffer*, 4> with_null{&local, &local, nullptr, &local};
    const Iris::Result null_buffer = device->dispatch(Dispatch<Device>{.pipeline = *pipeline, .push_constants = std::as_bytes(std::span(&pixels, 1)), .buffers = with_null});
    REQUIRE(null_buffer.failed());
    REQUIRE(null_buffer.message.find("no buffer at binding 3") != std::string::npos);

    const VulkanDevice other = made_device();
    const Device::Buffer foreign = made_buffer(*other, 16, Memory::DEVICE_LOCAL);
    const Iris::Result crossed = device->copy_buffer(local, foreign);
    REQUIRE(crossed.failed());
    REQUIRE(crossed.message.find("another device") != std::string::npos);
    require_flushed(*device);
    REQUIRE(device->validation_errors() == 0);
    REQUIRE(other->validation_errors() == 0);
}

TEST_CASE("A device and its resources are freed whichever of them is dropped first", "[Device_01]")
{
    // Each order of dropping the device's owner, a buffer used in a submission still recording,
    // and a pipeline: the device lives while any of them does, and is freed once all are gone.
    for (const std::array<int, 3>& order : {std::array{0, 1, 2}, std::array{0, 2, 1}, std::array{1, 0, 2},
                                           std::array{1, 2, 0}, std::array{2, 0, 1}, std::array{2, 1, 0}}) {
        INFO("order " << order[0] << order[1] << order[2]);
        VulkanDevice device = made_device();
        const std::weak_ptr<VulkanDevice_t> watched = device;
        std::optional<Device::Buffer> buffer = made_buffer(*device, 16, Memory::DEVICE_LOCAL);
        std::optional<Device::Pipeline> pipeline;
        REQUIRE(make_inverse_colour(*device, pipeline).succeeded());
        const std::vector<std::int32_t> values{1, 2, 3, 4};
        REQUIRE(device->write_buffer(*buffer, 0, bytes_of(values)).succeeded());  // recorded, never submitted
        for (std::size_t step = 0; step < order.size(); ++step) {
            REQUIRE(!watched.expired());
            if (order[step] == 0) device.reset();
            if (order[step] == 1) buffer.reset();
            if (order[step] == 2) pipeline.reset();
        }
        REQUIRE(watched.expired());
    }
}

TEST_CASE("More dispatches than a descriptor pool holds, between two submissions, each run", "[Device_01]")
{
    const VulkanDevice device = made_device();
    std::optional<Device::Pipeline> pipeline;
    REQUIRE(make_inverse_colour(*device, pipeline).succeeded());
    constexpr std::uint32_t DISPATCHES = 150;  // past two pools of 64 sets
    const std::vector<std::int32_t> grey{0};
    std::vector<Device::Buffer> buffers;
    for (std::uint32_t at = 0; at < DISPATCHES; ++at) {
        const Device::Buffer component = made_buffer(*device, sizeof(std::int32_t), Memory::DEVICE_LOCAL);
        REQUIRE(device->write_buffer(component, 0, bytes_of(grey)).succeeded());
        Device::Buffer rgb = made_buffer(*device, WORD_BYTES, Memory::DEVICE_LOCAL);
        REQUIRE(record_inverse_colour(*device, *pipeline, ColourBuffers<Device>{component, component, component, rgb, 1}).succeeded());
        buffers.push_back(std::move(rgb));  // the component is dropped here, before its submission
    }
    // The first dispatch, the first of the second pool, and the last, each read back.
    const std::array<std::size_t, 3> read_back{0, 64, DISPATCHES - 1};
    std::vector<Device::Buffer> hosts;
    for (const std::size_t at : read_back) {
        hosts.push_back(made_buffer(*device, WORD_BYTES, Memory::HOST_COHERENT));
        REQUIRE(device->copy_buffer(buffers[at], hosts.back()).succeeded());
    }
    require_flushed(*device);
    const std::array<std::uint8_t, 3> mid_grey{128, 128, 128};
    for (const Device::Buffer& host : hosts) {
        std::span<const std::byte> read;
        REQUIRE(device->mapped(host, read).succeeded());
        REQUIRE(std::memcmp(read.data(), mid_grey.data(), mid_grey.size()) == 0);
    }
    REQUIRE(device->validation_errors() == 0);
}

TEST_CASE("The inverse colour stage on the GPU equals the CPU kernel byte for byte", "[Device_02]")
{
    const VulkanDevice device = made_device();
    std::optional<Device::Pipeline> pipeline;
    REQUIRE(make_inverse_colour(*device, pipeline).succeeded());
    std::mt19937 random(RANDOM_SEED);
    std::uniform_int_distribution<int> byte(0, 255);
    for (const std::uint32_t pixels : {1U, 2U, 3U, 4U, 5U, 255U, 256U, 257U, 1023U, 65536U + 3U}) {
        INFO("pixels " << pixels);
        std::vector<std::uint8_t> source(std::size_t{pixels} * Iris::SIMD::COLOUR_CHANNELS_RGB);
        for (std::uint8_t& value : source) value = static_cast<std::uint8_t>(byte(random));
        std::vector<std::int32_t> y0(pixels), y1(pixels), y2(pixels);
        REQUIRE(Iris::SIMD::forward_reversible_colour(source, Iris::SIMD::COLOUR_CHANNELS_RGB, y0, y1, y2).succeeded());
        std::vector<std::uint8_t> cpu(source.size());
        REQUIRE(Iris::SIMD::inverse_reversible_colour(y0, y1, y2, cpu, Iris::SIMD::COLOUR_CHANNELS_RGB).succeeded());
        const std::vector<std::uint8_t> gpu = gpu_inverse_colour(*device, *pipeline, y0, y1, y2);
        REQUIRE(gpu == cpu);
        REQUIRE(gpu == source);
    }
    REQUIRE(device->validation_errors() == 0);
}

TEST_CASE("The inverse colour stage holds components past 8 bits to 0..255 as the CPU kernel does", "[Device_02]")
{
    // Components no lossless 8-bit codestream carries, whose results fall below 0 and above 255.
    const VulkanDevice device = made_device();
    std::optional<Device::Pipeline> pipeline;
    REQUIRE(make_inverse_colour(*device, pipeline).succeeded());
    constexpr std::int32_t REACH  = 1 << 20;
    constexpr std::uint32_t PIXELS = 4099;
    std::mt19937 random(RANDOM_SEED);
    std::uniform_int_distribution<std::int32_t> wide(-REACH, REACH);
    std::vector<std::int32_t> y0(PIXELS), y1(PIXELS), y2(PIXELS);
    for (std::uint32_t at = 0; at < PIXELS; ++at) {
        y0[at] = wide(random);
        y1[at] = wide(random);
        y2[at] = wide(random);
    }
    std::vector<std::uint8_t> cpu(std::size_t{PIXELS} * Iris::SIMD::COLOUR_CHANNELS_RGB);
    REQUIRE(Iris::SIMD::inverse_reversible_colour(y0, y1, y2, cpu, Iris::SIMD::COLOUR_CHANNELS_RGB).succeeded());
    REQUIRE(gpu_inverse_colour(*device, *pipeline, y0, y1, y2) == cpu);
    REQUIRE(device->validation_errors() == 0);
}

// Registered apart from the others (CMakeLists.txt), hidden from their discovery, and run with the
// loader pointed at a driver manifest that does not exist (VK_DRIVER_FILES, and VK_ICD_FILENAMES for
// loaders before 1.3.234), so it finds no driver on any machine, a GPU's included. A system with no
// Vulkan loader at all is the same outcome by another branch, which no test can arrange portably,
// since it needs the loader library itself absent; that branch is untested.
TEST_CASE("With no Vulkan driver the device is not made and a warning says why", "[Device_01][.]")
{
    VulkanDevice device;
    const Iris::Result made = create_vulkan_device(VulkanDeviceDesc{}, device);
    INFO(made.message);
    REQUIRE(made.is_warning());
    REQUIRE(device == nullptr);
    REQUIRE(made.message.find("no Vulkan") != std::string::npos);
}

// RTM Device_03: the HT cleanup stage against the CPU block decoder. The segments are decode_test.cpp's known
// answers: a 2 x 2 block of one significant sample at bit-plane 2 (so -6), a 64 x 64 block whose MEL events are
// all 0, and a block no packet includes, each written over samples that start as 7 so every write shows.
namespace {
struct CleanupCase {
    std::vector<std::uint8_t> codestream;   // the segments back to back, padded to a word
    std::vector<CleanupBlock> blocks;
    std::uint32_t             samples = 0;
};
CleanupCase cleanup_case ()
{
    CleanupCase made;
    made.codestream = {0x01, 0x62, 0x00, 0xF2, 0x00, 0x00, 0x00, 0x00};
    made.blocks.push_back({.offset = 0, .length = 3, .size = 2 | (2u << 16), .bit_planes = 0 | (3u << 8), .first_sample = 0, .stride = 2});
    made.blocks.push_back({.offset = 3, .length = 2, .size = 64 | (64u << 16), .bit_planes = 9 | (10u << 8), .first_sample = 4, .stride = 64});
    made.blocks.push_back({.offset = 0, .length = 0, .size = 5 | (3u << 16), .bit_planes = 9 | (10u << 8), .first_sample = 4 + 4096, .stride = 5});
    made.samples = 4 + 4096 + 15;
    return made;
}
std::vector<std::byte> raw_bytes (const void* data, std::size_t size)
{
    std::vector<std::byte> bytes((size + 3) / 4 * 4);
    std::memcpy(bytes.data(), data, size);
    return bytes;
}
/// The stage run on `device`: the planes and each block's status, read back.
std::pair<std::vector<std::int32_t>, std::vector<std::uint32_t>> gpu_cleanup (Device& device, const CleanupCase& test)
{
    std::optional<Device::Pipeline> pipeline;
    REQUIRE(make_ht_cleanup(device, pipeline).succeeded());
    const auto count = static_cast<std::uint32_t>(test.blocks.size());
    const auto plane_bytes = test.samples * static_cast<std::uint32_t>(sizeof(std::int32_t));
    const Device::Buffer codestream = made_buffer(device, static_cast<std::uint32_t>(test.codestream.size()), Memory::DEVICE_LOCAL);
    const Device::Buffer blocks = made_buffer(device, count * static_cast<std::uint32_t>(sizeof(CleanupBlock)), Memory::DEVICE_LOCAL);
    const Device::Buffer tables = made_buffer(device, static_cast<std::uint32_t>(ht_cleanup_tables().size_bytes()), Memory::DEVICE_LOCAL);
    const Device::Buffer planes = made_buffer(device, plane_bytes, Memory::DEVICE_LOCAL);
    const Device::Buffer status = made_buffer(device, count * WORD_BYTES, Memory::DEVICE_LOCAL);
    const Device::Buffer planes_host = made_buffer(device, plane_bytes, Memory::HOST_COHERENT);
    const Device::Buffer status_host = made_buffer(device, count * WORD_BYTES, Memory::HOST_COHERENT);
    REQUIRE(device.write_buffer(codestream, 0, raw_bytes(test.codestream.data(), test.codestream.size())).succeeded());
    REQUIRE(device.write_buffer(blocks, 0, raw_bytes(test.blocks.data(), test.blocks.size() * sizeof(CleanupBlock))).succeeded());
    REQUIRE(device.write_buffer(tables, 0, raw_bytes(ht_cleanup_tables().data(), ht_cleanup_tables().size_bytes())).succeeded());
    REQUIRE(device.write_buffer(planes, 0, bytes_of(std::vector<std::int32_t>(test.samples, 7))).succeeded());
    const Iris::Result recorded = record_ht_cleanup(device, *pipeline, CleanupBuffers<Device>{codestream, blocks, tables, planes, status, count});
    INFO(recorded.message);
    REQUIRE(recorded.succeeded());
    REQUIRE(device.copy_buffer(planes, planes_host).succeeded());
    REQUIRE(device.copy_buffer(status, status_host).succeeded());
    require_flushed(device);
    std::span<const std::byte> read;
    std::vector<std::int32_t> samples(test.samples);
    REQUIRE(device.mapped(planes_host, read).succeeded());
    std::memcpy(samples.data(), read.data(), samples.size() * sizeof(std::int32_t));
    std::vector<std::uint32_t> statuses(count);
    REQUIRE(device.mapped(status_host, read).succeeded());
    std::memcpy(statuses.data(), read.data(), statuses.size() * sizeof(std::uint32_t));
    return {samples, statuses};
}
} // namespace

TEST_CASE("The HT cleanup stage on the GPU equals the CPU block decoder sample for sample", "[Device_03]")
{
    const VulkanDevice device = made_device();
    const CleanupCase test = cleanup_case();
    // The CPU's samples: each block decoded where it lies, the block with no bytes left as zeros.
    std::vector<std::int32_t> expected(test.samples, 0);
    for (const CleanupBlock& block : test.blocks) {
        if (block.length == 0) continue;
        const std::span<const std::uint8_t> segment(test.codestream.data() + block.offset, block.length);
        REQUIRE(Iris::Htj2k::Detail::decode_cleanup(segment, block.bit_planes & 0xFF, block.bit_planes >> 8, block.size & 0xFFFF,
                                                    block.size >> 16, expected.data() + block.first_sample, block.stride).succeeded());
    }
    REQUIRE(expected[0] == -6);
    const auto [samples, statuses] = gpu_cleanup(*device, test);
    CHECK(samples == expected);
    CHECK(statuses == std::vector<std::uint32_t>(test.blocks.size(), static_cast<std::uint32_t>(CleanupStatus::DECODED)));
    CHECK(device->validation_errors() == 0);
}

TEST_CASE("The HT cleanup stage reports a block the CPU refuses, and why", "[Device_03]")
{
    const VulkanDevice device = made_device();
    CleanupCase test = cleanup_case();
    test.codestream = {0x00, 0x0F, 0x01, 0x00};   // Scup 31 in a segment of 3 bytes
    test.blocks.resize(2);
    test.blocks[0].length = 3;
    test.blocks[1] = {.offset = 0, .length = 3, .size = 2 | (2u << 16), .bit_planes = 3 | (3u << 8), .first_sample = 4, .stride = 2};
    test.samples = 8;
    const auto [samples, statuses] = gpu_cleanup(*device, test);
    CHECK(statuses[0] == static_cast<std::uint32_t>(CleanupStatus::SEGMENT));
    CHECK(statuses[1] == static_cast<std::uint32_t>(CleanupStatus::BLOCK));   // 3 missing bit-planes of 3
    CHECK(device->validation_errors() == 0);
}
