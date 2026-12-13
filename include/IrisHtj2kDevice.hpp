/**
 * @file IrisHtj2kDevice.hpp
 * @brief Iris-HTJ2K's GPU stages: what a device must offer to run them, the stages themselves, and
 * the rudimentary Vulkan device that runs them in an open build.
 *
 * RTM Device_01, Device_02
 *
 * A GPU stage is its SPIR-V and a recording function, a lambda templated on the device type: it
 * names the buffers and the dispatches the stage needs through the device's operations, and holds
 * no queue, batching or memory policy, which are the device's. A stage needs only the operations
 * RecordingDevice lists; ComputeDevice adds those a host needs to fill buffers, submit and read the
 * results. VulkanDevice_t below offers both, and so may any other device type, which then runs the
 * same stages.
 *
 * A stage's output stays where its buffer lies: device-local memory, where the next stage on the
 * same device reads it, or host-coherent memory, which the caller reads once the submission that
 * wrote it has completed. Shaders write device-local buffers; a host-coherent result is filled by
 * one copy recorded after them (copy_buffer), since a shader writing host memory across PCIe ran
 * several times slower (measured 2026-12-12 on a discrete GPU without resizable BAR).
 *
 * No Vulkan header is included here: the device's Vulkan objects live in src/IrisHtj2kVulkan.cpp,
 * which loads Vulkan at run time, so a consumer links nothing of Vulkan. The stages' SPIR-V is in
 * the generated header included below (CONTRIBUTING.md rule 7).
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#ifndef IrisHtj2kDevice_hpp
#define IrisHtj2kDevice_hpp

#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <IrisTypes.hpp>

#include "IrisHtj2k.hpp"
#include "IrisHtj2kShaderHtCleanup.hpp"
#include "IrisHtj2kShaderInverseColour.hpp"

namespace Iris {
namespace Htj2k {

/// Where a buffer's bytes lie: device-local memory, which the GPU reads and writes at its own
/// speed and the CPU reaches only through copies; or host-coherent memory, which the CPU reads
/// mapped once the submission that wrote it has completed.
enum class Memory : std::uint8_t { DEVICE_LOCAL, HOST_COHERENT };

/// The limits a stage is held to, so a stage written within them runs on any device that offers
/// RecordingDevice and these limits. A device whose own limit is lower refuses the pipeline, naming it.
constexpr std::uint32_t PUSH_CONSTANT_BYTES_MAX = 64;
constexpr std::uint32_t WORD_BYTES              = 4;      ///< Push constants and buffers come in 32-bit words.
constexpr std::uint32_t BUFFERS_MAX             = 8;
constexpr std::uint32_t WORKGROUPS_MAX          = 65535;  ///< Workgroups along one axis of a dispatch.
/// A stage's first buffer is at binding 1 of set 0, binding 0 being left to a device's own use.
constexpr std::uint32_t FIRST_BUFFER_BINDING    = 1;

/// A buffer: its size in bytes, a positive number of whole words, and where it lies.
struct BufferDesc {
    std::uint32_t bytes  = 0;
    Memory        memory = Memory::DEVICE_LOCAL;
};

/// A compute pipeline: its SPIR-V, its entry point, how many buffers it binds (from
/// FIRST_BUFFER_BINDING, at most BUFFERS_MAX) and its push constants in bytes (whole words, at
/// most PUSH_CONSTANT_BYTES_MAX).
struct PipelineDesc {
    std::span<const std::uint32_t> spirv;
    std::string_view               entry;
    std::uint32_t                  buffers             = 0;
    std::uint32_t                  push_constant_bytes = 0;
};

/// A submission's place in its device's order: submissions complete in the order they were made,
/// so one ticket complete means every earlier one is.
using Ticket = std::uint64_t;

/// A device's resource types: a pipeline and a buffer, each a move-only handle.
template <class Device>
concept DeviceTypes = std::movable<typename Device::Pipeline> && std::movable<typename Device::Buffer>;

/// One dispatch: its pipeline, its workgroups along x, y and z (each 1 to WORKGROUPS_MAX), its
/// push constants (exactly the pipeline's), and its buffers in binding order (exactly the
/// pipeline's count). The device copies what it needs while recording, so the spans need outlive
/// only the call.
template <DeviceTypes Device>
struct Dispatch {
    const typename Device::Pipeline&                pipeline;
    std::array<std::uint32_t, 3>                    groups{1, 1, 1};
    std::span<const std::byte>                      push_constants;
    std::span<const typename Device::Buffer* const> buffers;
};

/**
 * @brief What a device offers a stage's recording function.
 *
 * Each operation is noexcept and returns an Iris::Result naming the offending value on failure.
 * - create_pipeline: a pipeline into the optional, a handle that holds its device and is released
 *   once the GPU has finished with it.
 * - buffer.bytes(), buffer.memory(): a buffer's size and where it lies.
 * - dispatch: one dispatch, recorded after what was recorded before it and seeing what that wrote,
 *   checked against its pipeline and the limits above.
 */
template <class Device>
concept RecordingDevice = DeviceTypes<Device>
    && requires(Device& device, const typename Device::Buffer& buffer,
                std::optional<typename Device::Pipeline>& made, const Dispatch<Device>& dispatch) {
    { device.create_pipeline(PipelineDesc{}, made) } noexcept -> std::same_as<Result>;
    { buffer.bytes() } noexcept -> std::same_as<std::uint32_t>;
    { buffer.memory() } noexcept -> std::same_as<Memory>;
    { device.dispatch(dispatch) } noexcept -> std::same_as<Result>;
};

/**
 * @brief What a host needs of a device besides recording: buffers made, filled and read, and
 * submissions handed to the GPU. No operation waits for the GPU but flush, which is for cold paths
 * (shutdown, tests) and waits at most its bound.
 *
 * - create_buffer: a buffer into the optional, released as a pipeline is.
 * - write_buffer(buffer, offset, bytes): `bytes` copied in at byte `offset`, both whole words.
 * - copy_buffer(from, to): all of `from` copied to the start of another buffer `to`, at least as
 *   large; into a host-coherent buffer, readable by the host once the submission completes.
 * - submit(ticket): the recorded work handed to the GPU, its ticket written; with nothing
 *   recorded, the ticket of the last submission.
 * - is_complete(ticket): whether that submission has completed, read without waiting.
 * - poll(): releases what completed submissions no longer need, without waiting.
 * - mapped(buffer, bytes): a host-coherent buffer's bytes as the host reads them.
 * - flush(bound): waits at most `bound` for every submission, then polls.
 * A device that is lost fails its next call that returns a Result, naming the loss.
 */
template <class Device>
concept ComputeDevice = RecordingDevice<Device>
    && requires(Device& device, const typename Device::Buffer& buffer,
                std::optional<typename Device::Buffer>& made, std::span<const std::byte> bytes,
                std::span<const std::byte>& read, Ticket& ticket, std::chrono::nanoseconds bound) {
    { device.create_buffer(BufferDesc{}, made) } noexcept -> std::same_as<Result>;
    { device.write_buffer(buffer, std::size_t{}, bytes) } noexcept -> std::same_as<Result>;
    { device.copy_buffer(buffer, buffer) } noexcept -> std::same_as<Result>;
    { device.submit(ticket) } noexcept -> std::same_as<Result>;
    { device.is_complete(Ticket{}) } noexcept -> std::same_as<bool>;
    { device.poll() } noexcept;
    { device.mapped(buffer, read) } noexcept -> std::same_as<Result>;
    { device.flush(bound) } noexcept -> std::same_as<Result>;
};

/// The buffers of the inverse colour stage: the three components, one int32_t a pixel, and the
/// interleaved 8-bit RGB pixels it writes, `pixels` of them, packed three bytes a pixel and
/// padded to a whole word.
template <DeviceTypes Device>
struct ColourBuffers {
    const typename Device::Buffer& y0;
    const typename Device::Buffer& y1;
    const typename Device::Buffer& y2;
    const typename Device::Buffer& rgb;
    std::uint32_t                  pixels = 0;
};

/// The pixels one workgroup of the inverse colour shader writes, and the most one dispatch covers;
/// the shader's workgroup and pixels an invocation come from its build, in its header.
constexpr std::uint32_t INVERSE_COLOUR_PIXELS_A_GROUP =
    Shaders::INVERSE_COLOUR_WORKGROUP * Shaders::INVERSE_COLOUR_PIXELS_AN_INVOCATION;
constexpr std::uint32_t INVERSE_COLOUR_PIXELS_MAX = INVERSE_COLOUR_PIXELS_A_GROUP * WORKGROUPS_MAX;
/// The stage's buffers: y0, y1, y2 and rgb (ColourBuffers).
constexpr std::size_t   INVERSE_COLOUR_BUFFERS    = 4;
static_assert(Shaders::INVERSE_COLOUR_PIXELS_AN_INVOCATION * SIMD::COLOUR_CHANNELS_RGB % WORD_BYTES == 0,
              "an invocation's pixels fill whole words, so no two invocations write one word");

/// The bytes the inverse colour stage writes for `pixels` pixels: three a pixel, rounded up to a word.
[[nodiscard]] constexpr std::uint64_t inverse_colour_rgb_bytes (std::uint64_t pixels) noexcept
{
    return (pixels * SIMD::COLOUR_CHANNELS_RGB + WORD_BYTES - 1) / WORD_BYTES * WORD_BYTES;
}

/// The inverse colour stage's pipeline, made once per device.
inline constexpr auto make_inverse_colour =
    []<RecordingDevice Device>(Device& device, std::optional<typename Device::Pipeline>& pipeline) noexcept -> Result {
    return device.create_pipeline(PipelineDesc{.spirv               = Shaders::INVERSE_COLOUR,
                                               .entry               = "main",
                                               .buffers             = INVERSE_COLOUR_BUFFERS,
                                               .push_constant_bytes = WORD_BYTES},
                                  pipeline);
};

/**
 * @brief Records the reversible colour transform's inverse with the inverse level shift
 * (T.800 G.2.2 and G.1.2), the GPU form of Iris::SIMD::inverse_reversible_colour with three
 * channels, which it equals byte for byte.
 *
 * @param device The device recording it. @param pipeline From make_inverse_colour on `device`.
 * @param buffers Made by `device`. Each component holds at least `pixels` int32_t values; `rgb` at
 * least inverse_colour_rgb_bytes(pixels); `pixels` from 1 to INVERSE_COLOUR_PIXELS_MAX.
 * @return Success; a failure with HeadersError::SIMD_INVALID_ARGUMENT naming the value when a
 * buffer is too short or `pixels` is out of range, or the device's failure.
 */
inline constexpr auto record_inverse_colour =
    []<RecordingDevice Device>(Device& device, const typename Device::Pipeline& pipeline,
                               const ColourBuffers<Device>& buffers) noexcept -> Result {
    const std::uint32_t pixels = buffers.pixels;
    if (pixels == 0 || pixels > INVERSE_COLOUR_PIXELS_MAX) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                               "inverse colour of " + std::to_string(pixels) + " pixels, outside 1 to " +
                               std::to_string(INVERSE_COLOUR_PIXELS_MAX));
    }
    const std::uint64_t component_bytes = std::uint64_t{pixels} * sizeof(std::int32_t);
    const std::array<const typename Device::Buffer*, INVERSE_COLOUR_BUFFERS> bound{&buffers.y0, &buffers.y1, &buffers.y2, &buffers.rgb};
    const std::array<std::uint64_t, INVERSE_COLOUR_BUFFERS> needed{component_bytes, component_bytes, component_bytes, inverse_colour_rgb_bytes(pixels)};
    for (std::size_t at = 0; at < bound.size(); ++at) {
        if (bound[at]->bytes() >= needed[at]) continue;
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                               "inverse colour buffer " + std::to_string(at) + " of " + std::to_string(bound[at]->bytes()) +
                               " bytes, below the " + std::to_string(needed[at]) + " that " + std::to_string(pixels) + " pixels need");
    }
    const std::uint32_t groups = (pixels + INVERSE_COLOUR_PIXELS_A_GROUP - 1) / INVERSE_COLOUR_PIXELS_A_GROUP;
    return device.dispatch(Dispatch<Device>{.pipeline       = pipeline,
                                            .groups         = {groups, 1, 1},
                                            .push_constants = std::as_bytes(std::span(&pixels, 1)),
                                            .buffers        = bound});
};

// ---------------------------------------------------------------------------------------------------
// The HT cleanup stage (RTM Device_03): every code block of a batch of frames, one invocation each.
// ---------------------------------------------------------------------------------------------------

/// One code block as the HT cleanup shader reads it: its cleanup segment (a byte offset into the codestream
/// buffer and Lcup, 0 for a block no packet includes, whose samples are written 0), its size, its band's
/// bit-planes, its first sample in the plane buffer (in samples) and the plane's row pitch (in samples).
struct CleanupBlock {
    std::uint32_t offset       = 0;
    std::uint32_t length       = 0;
    std::uint32_t size         = 0;   ///< width | height << 16
    std::uint32_t bit_planes   = 0;   ///< missing MSBs | Kmax << 8
    std::uint32_t first_sample = 0;
    std::uint32_t stride       = 0;
    std::uint32_t reserved[2]  = {0, 0};
};
static_assert(sizeof(CleanupBlock) == 8 * WORD_BYTES, "a block is the shader's BLOCK_WORDS words");

/// What the shader writes for each block: decoded, or why not, as Detail::decode_cleanup would refuse it.
enum class CleanupStatus : std::uint32_t { DECODED = 0, SEGMENT = 1, EXPONENT = 2, OVERRUN = 3, BLOCK = 4 };

/// The CxtVLC and U-VLC tables the shader reads (T.814 Annex C, Table 3), the CPU decoder's own, as words:
/// the first quad row's 1024 VLC entries, the other rows' 1024, then each U-VLC table's 320.
[[nodiscard]] std::span<const std::uint32_t> ht_cleanup_tables () noexcept;

/// A frame's size, origin and levels, as the stages after the cleanup need them.
struct CleanupFrame {
    std::uint32_t width = 0, height = 0, x0 = 0, y0 = 0, levels = 0;
};

/**
 * @brief Appends a frame's code blocks (the subset decode_frame decodes) to `blocks`, for a codestream that lies
 * at byte `codestream_offset` of the codestream buffer and planes that start at sample `plane_offset` of the plane
 * buffer: its three components' planes one after another, `width` samples a row, in the wavelet's layout.
 * @return Success with `frame` filled; a failure as decode_frame's, with `blocks` unchanged.
 */
[[nodiscard]] Result append_cleanup_blocks (std::span<const std::uint8_t> codestream, std::uint32_t codestream_offset,
                                            std::uint32_t plane_offset, std::vector<CleanupBlock>& blocks,
                                            CleanupFrame& frame) noexcept;

/// The buffers of the HT cleanup stage: the codestreams (bytes, four a word), `block_count` CleanupBlock
/// entries, the words of ht_cleanup_tables(), the planes (int32_t samples), and a CleanupStatus a block.
template <DeviceTypes Device>
struct CleanupBuffers {
    const typename Device::Buffer& codestream;
    const typename Device::Buffer& blocks;
    const typename Device::Buffer& tables;
    const typename Device::Buffer& planes;
    const typename Device::Buffer& status;
    std::uint32_t                  block_count = 0;
};
/// The most blocks one dispatch decodes, and the stage's buffers.
constexpr std::uint32_t HT_CLEANUP_BLOCKS_MAX = Shaders::HT_CLEANUP_WORKGROUP * WORKGROUPS_MAX;
constexpr std::size_t   HT_CLEANUP_BUFFERS    = 5;

/// The HT cleanup stage's pipeline, made once per device.
inline constexpr auto make_ht_cleanup =
    []<RecordingDevice Device>(Device& device, std::optional<typename Device::Pipeline>& pipeline) noexcept -> Result {
    return device.create_pipeline(PipelineDesc{.spirv               = Shaders::HT_CLEANUP,
                                               .entry               = "main",
                                               .buffers             = HT_CLEANUP_BUFFERS,
                                               .push_constant_bytes = WORD_BYTES},
                                  pipeline);
};

/**
 * @brief Records the HT cleanup pass (T.814 7.3) of `block_count` code blocks, the GPU form of the CPU block
 * decoder, which it equals sample for sample: each block's samples written into the planes, and its CleanupStatus.
 *
 * @param device The device recording it. @param pipeline From make_ht_cleanup on `device`.
 * @param buffers Made by `device`. Every block's segment lies within `codestream` and its samples within `planes`,
 * as append_cleanup_blocks lays them out; `blocks` holds `block_count` blocks, `tables` the words of
 * ht_cleanup_tables(), `status` a word a block; `block_count` from 1 to HT_CLEANUP_BLOCKS_MAX.
 * @return Success; a failure with HeadersError::SIMD_INVALID_ARGUMENT naming the value when a buffer is too short
 * or `block_count` is out of range, or the device's failure.
 */
inline constexpr auto record_ht_cleanup =
    []<RecordingDevice Device>(Device& device, const typename Device::Pipeline& pipeline,
                               const CleanupBuffers<Device>& buffers) noexcept -> Result {
    const std::uint32_t count = buffers.block_count;
    if (count == 0 || count > HT_CLEANUP_BLOCKS_MAX) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                               "HT cleanup of " + std::to_string(count) + " blocks, outside 1 to " + std::to_string(HT_CLEANUP_BLOCKS_MAX));
    }
    const std::array<const typename Device::Buffer*, HT_CLEANUP_BUFFERS> bound{&buffers.codestream, &buffers.blocks, &buffers.tables,
                                                                             &buffers.planes, &buffers.status};
    const std::array<std::uint64_t, HT_CLEANUP_BUFFERS> needed{WORD_BYTES, std::uint64_t{count} * sizeof(CleanupBlock),
                                                               ht_cleanup_tables().size_bytes(), WORD_BYTES,
                                                               std::uint64_t{count} * WORD_BYTES};
    for (std::size_t at = 0; at < bound.size(); ++at) {
        if (bound[at]->bytes() >= needed[at]) continue;
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                               "HT cleanup buffer " + std::to_string(at) + " of " + std::to_string(bound[at]->bytes()) +
                               " bytes, below the " + std::to_string(needed[at]) + " that " + std::to_string(count) + " blocks need");
    }
    const std::uint32_t groups = (count + Shaders::HT_CLEANUP_WORKGROUP - 1) / Shaders::HT_CLEANUP_WORKGROUP;
    return device.dispatch(Dispatch<Device>{.pipeline       = pipeline,
                                            .groups         = {groups, 1, 1},
                                            .push_constants = std::as_bytes(std::span(&count, 1)),
                                            .buffers        = bound});
};

// ---------------------------------------------------------------------------------------------------
// The rudimentary Vulkan device.
// ---------------------------------------------------------------------------------------------------

/// What a VulkanDevice is made with. `validation` enables the Khronos validation layer and counts
/// the errors it reports (validation_errors); creation fails naming the layer when it is absent.
struct VulkanDeviceDesc {
    bool validation = false;
};

class VulkanDevice_t;
/// The device, held by every caller and by every resource it made, so it outlives the last of them.
using VulkanDevice = std::shared_ptr<VulkanDevice_t>;

/**
 * @brief A device on the system's Vulkan loader, loaded at run time: a discrete GPU first, then
 * an integrated one, then any other with Vulkan 1.3 and a compute queue. Called on one thread at a
 * time, since the loader's instance entry points it loads are shared by every device.
 * @return Success with `device` made. A warning with `device` empty when the system has no Vulkan
 * loader, no driver, or no device with Vulkan 1.3 and a compute queue: an expected outcome, on
 * which the caller runs the CPU kernels; its message says which. A failure, with `device` empty,
 * naming the validation layer asked for and absent, or the Vulkan call that failed, with
 * HeadersError::SIMD_INVALID_ARGUMENT, or SIMD_ALLOCATION_FAILED when out of memory.
 */
[[nodiscard]] Result create_vulkan_device (const VulkanDeviceDesc& desc, VulkanDevice& device) noexcept;

/**
 * @brief The rudimentary device: one compute queue, plain submissions, one memory allocation a
 * buffer (so at most the driver's maxMemoryAllocationCount buffers live at once, at least 4096). It
 * offers ComputeDevice's operations and nothing more. One thread uses it at a time.
 */
class VulkanDevice_t : public std::enable_shared_from_this<VulkanDevice_t> {
    struct Key {
        explicit Key () = default;
    };
public:
    /// The device's Vulkan objects, defined in src/IrisHtj2kVulkan.cpp, where Vulkan is included.
    struct State;

    /// What a buffer and a pipeline share: their device, held so it outlives them, and their slot
    /// in it, retired when the handle goes and destroyed once the GPU has finished every
    /// submission that used it.
    class Resource {
    public:
        Resource (const Resource&) = delete;
        Resource& operator= (const Resource&) = delete;
        Resource (Resource&& other) noexcept;
        Resource& operator= (Resource&& other) noexcept;
        ~Resource ();
    protected:
        enum class Kind : std::uint8_t { BUFFER, PIPELINE };
        Resource (VulkanDevice device, Kind kind, std::uint32_t slot) noexcept;
    private:
        friend class VulkanDevice_t;
        void retire () noexcept;
        VulkanDevice  _device;
        Kind          _kind = Kind::BUFFER;
        std::uint32_t _slot = 0;
    };

    class Buffer : public Resource {
    public:
        [[nodiscard]] std::uint32_t bytes () const noexcept { return _bytes; }
        [[nodiscard]] Memory memory () const noexcept { return _memory; }
    private:
        friend class VulkanDevice_t;
        Buffer (VulkanDevice device, std::uint32_t slot, std::uint32_t bytes, Memory memory) noexcept
            : Resource(std::move(device), Kind::BUFFER, slot), _bytes(bytes), _memory(memory) {}
        std::uint32_t _bytes  = 0;
        Memory        _memory = Memory::DEVICE_LOCAL;
    };

    class Pipeline : public Resource {
    private:
        friend class VulkanDevice_t;
        Pipeline (VulkanDevice device, std::uint32_t slot) noexcept : Resource(std::move(device), Kind::PIPELINE, slot) {}
    };

    VulkanDevice_t (Key key, std::unique_ptr<State> state) noexcept;
    VulkanDevice_t (const VulkanDevice_t&) = delete;
    VulkanDevice_t& operator= (const VulkanDevice_t&) = delete;
    VulkanDevice_t (VulkanDevice_t&&) = delete;
    VulkanDevice_t& operator= (VulkanDevice_t&&) = delete;
    /// Runs once the last owner and the last resource are gone: waits for the GPU to finish (a
    /// cold path), then frees every Vulkan object. Work recorded and never submitted is dropped.
    ~VulkanDevice_t ();

    [[nodiscard]] Result create_pipeline (const PipelineDesc& desc, std::optional<Pipeline>& pipeline) noexcept;
    [[nodiscard]] Result create_buffer (const BufferDesc& desc, std::optional<Buffer>& buffer) noexcept;
    [[nodiscard]] Result write_buffer (const Buffer& buffer, std::size_t offset, std::span<const std::byte> bytes) noexcept;
    [[nodiscard]] Result copy_buffer (const Buffer& from, const Buffer& to) noexcept;
    [[nodiscard]] Result dispatch (const Dispatch<VulkanDevice_t>& dispatch) noexcept;
    [[nodiscard]] Result submit (Ticket& ticket) noexcept;
    [[nodiscard]] bool is_complete (Ticket ticket) noexcept;
    void poll () noexcept;
    [[nodiscard]] Result mapped (const Buffer& buffer, std::span<const std::byte>& bytes) noexcept;
    [[nodiscard]] Result flush (std::chrono::nanoseconds bound) noexcept;

    /// The name the driver gives the physical device.
    [[nodiscard]] std::string_view name () const noexcept;
    /// The errors the validation layer has reported since the device was made; 0 without validation.
    [[nodiscard]] std::uint64_t validation_errors () const noexcept;

private:
    friend Result create_vulkan_device (const VulkanDeviceDesc& desc, VulkanDevice& device) noexcept;
    std::unique_ptr<State> _state;
};

static_assert(ComputeDevice<VulkanDevice_t>, "the rudimentary device offers every operation a stage and a host use");

} // namespace Htj2k
} // namespace Iris
#endif // IrisHtj2kDevice_hpp
