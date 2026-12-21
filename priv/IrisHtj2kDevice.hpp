/**
 * @file IrisHtj2kDevice.hpp
 * @brief Iris-HTJ2K's GPU stages: what a device must offer to run them, and the stages themselves.
 *
 * RTM Device_01, Device_02, Device_03, Device_04, Device_05, Device_06
 *
 * A GPU stage is its SPIR-V and a recording function, a function templated on the device type: it
 * names the buffers and the dispatches the stage needs through the device's operations, and holds
 * no queue, submission or memory policy, which are the device's; how many frames a batch holds and the
 * memory it may take are the caller's. A stage needs only the operations
 * RecordingDevice lists; ComputeDevice adds those a host needs to fill buffers, submit and read the
 * results. The consumer supplies the device (DeviceQuestion_8, amended 2026-12-13): Iris-Slide's open
 * Vulkan device, or Iris-Core's, so a program runs every GPU stage it has, these among them, on one device.
 *
 * A stage's output stays where its buffer lies: device-local memory, where the next stage on the
 * same device reads it, or host-coherent memory, which the caller reads once the submission that
 * wrote it has completed. Shaders write device-local buffers; a host-coherent result is filled by
 * one copy the host records after them, since a shader writing host memory across PCIe ran several
 * times slower (measured 2026-12-12 on a discrete GPU without resizable BAR).
 *
 * No Vulkan header is included here, and the library holds no Vulkan code: the stages' SPIR-V is in
 * the generated headers included below. This header is the device layer's, in priv/ (CONTRIBUTING.md rule 15):
 * the types and declarations a program writes come first, and the recording functions' bodies follow below a
 * divider.
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#ifndef IrisHtj2kDevice_hpp
#define IrisHtj2kDevice_hpp

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <IrisTypes.hpp>

#include "IrisHtj2k.hpp"
#include "IrisHtj2kShaderHtCleanup.hpp"
#include "IrisHtj2kShaderInverse53.hpp"
#include "IrisHtj2kShaderInverseColor.hpp"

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
 * - buffer.bytes(): a buffer's size, which each stage checks against what it reads and writes.
 * - dispatch: one dispatch, recorded after what was recorded before it and seeing what that wrote,
 *   checked against its pipeline and the limits above.
 */
template <class Device>
concept RecordingDevice = DeviceTypes<Device>
    && requires(Device& device, const typename Device::Buffer& buffer,
                std::optional<typename Device::Pipeline>& made, const Dispatch<Device>& dispatch) {
    { device.create_pipeline(PipelineDesc{}, made) } noexcept -> std::same_as<Result>;
    { buffer.bytes() } noexcept -> std::same_as<std::uint32_t>;
    { device.dispatch(dispatch) } noexcept -> std::same_as<Result>;
};

/**
 * @brief What the batch functions below need of a device besides recording: its buffers made and filled. Each
 * operation is noexcept and returns an Iris::Result naming the offending value on failure. Submission, read-back and
 * waiting are the host's, as its own device offers them.
 * - create_buffer: a buffer into the optional, released as a pipeline is; where the device cannot allocate the buffer
 *   or its memory, HeadersError::GPU_ALLOCATION_FAILED naming the bytes it could not allocate (RTM Device_07, GpuAllocationCode_3.13).
 * - write_buffer(buffer, offset, bytes): `bytes` copied in at byte `offset`, both whole words, ahead of what is
 *   recorded after it.
 */
template <class Device>
concept ComputeDevice = RecordingDevice<Device>
    && requires(Device& device, const typename Device::Buffer& buffer,
                std::optional<typename Device::Buffer>& made, std::span<const std::byte> bytes) {
    { device.create_buffer(BufferDesc{}, made) } noexcept -> std::same_as<Result>;
    { device.write_buffer(buffer, std::size_t{}, bytes) } noexcept -> std::same_as<Result>;
};

/// The buffers of the inverse color stage: the three components, one int32_t a pixel, and the
/// interleaved 8-bit RGB pixels it writes, `pixels` of them, packed three bytes a pixel and
/// padded to a whole word.
template <DeviceTypes Device>
struct ColorBuffers {
    const typename Device::Buffer& y0;
    const typename Device::Buffer& y1;
    const typename Device::Buffer& y2;
    const typename Device::Buffer& rgb;
    std::uint32_t                  pixels = 0;
    /// A batch of frames (RTM Device_05): `frame_samples` pixels a frame, its components `frame_stride` samples
    /// from the next frame's, the second and third `y1_offset` and `y2_offset` samples after the first in their
    /// buffers (the planes the HT cleanup stage and the inverse wavelet leave: one buffer, bound as all three, with
    /// a frame's planes one after another). 0 frame_samples: one frame, each component from its buffer's start.
    std::uint32_t                  frame_samples = 0;
    std::uint32_t                  frame_stride  = 0;
    std::uint32_t                  y1_offset     = 0;
    std::uint32_t                  y2_offset     = 0;
};

/// The pixels one workgroup of the inverse color shader writes, and the most one dispatch covers;
/// the shader's workgroup and pixels an invocation come from its build, in its header.
constexpr std::uint32_t INVERSE_COLOR_PIXELS_A_GROUP =
    Shaders::INVERSE_COLOR_WORKGROUP * Shaders::INVERSE_COLOR_PIXELS_AN_INVOCATION;
constexpr std::uint32_t INVERSE_COLOR_PIXELS_MAX = INVERSE_COLOR_PIXELS_A_GROUP * WORKGROUPS_MAX;
/// The stage's buffers: y0, y1, y2 and rgb (ColorBuffers).
constexpr std::size_t   INVERSE_COLOR_BUFFERS    = 4;
constexpr std::size_t   INVERSE_COLOR_WORDS      = 5;   ///< the shader's Pass: pixels, frame samples, frame stride, y1 and y2 offsets
static_assert(Shaders::INVERSE_COLOR_PIXELS_AN_INVOCATION * SIMD::channels_of(SIMD::PixelLayout::RGB) % WORD_BYTES == 0,
              "an invocation's pixels fill whole words, so no two invocations write one word");

/// The bytes the inverse color stage writes for `pixels` pixels: three a pixel, rounded up to a word.
[[nodiscard]] constexpr std::uint64_t inverse_color_rgb_bytes (std::uint64_t pixels) noexcept
{
    return (pixels * SIMD::channels_of(SIMD::PixelLayout::RGB) + WORD_BYTES - 1) / WORD_BYTES * WORD_BYTES;
}

/// The inverse color stage's pipeline, made once per device.
template <RecordingDevice Device>
[[nodiscard]] Result make_inverse_color (Device& device, std::optional<typename Device::Pipeline>& pipeline) noexcept;

/**
 * @brief Records the reversible color transform's inverse with the inverse level shift
 * (T.800 G.2.2 and G.1.2), the GPU form of Iris::SIMD::inverse_reversible_color with three
 * channels, which it equals byte for byte.
 *
 * @param device The device recording it. @param pipeline From make_inverse_color on `device`.
 * @param buffers Made by `device`. Each component holds every sample its pixels read (`pixels` int32_t values for
 * one frame; for a batch, through its last frame's last pixel at its offset); `rgb` at least
 * inverse_color_rgb_bytes(pixels); `pixels` from 1 to INVERSE_COLOR_PIXELS_MAX.
 * @return Success; a failure with HeadersError::SIMD_INVALID_ARGUMENT naming the value when a
 * buffer is too short or `pixels` is out of range, or the device's failure.
 */
template <RecordingDevice Device>
[[nodiscard]] Result record_inverse_color (Device& device, const typename Device::Pipeline& pipeline, const ColorBuffers<Device>& buffers) noexcept;

// ---------------------------------------------------------------------------------------------------
// The inverse wavelet stage (RTM Device_04): every plane of a batch, a level's pass at a time.
// ---------------------------------------------------------------------------------------------------

/// The buffers of the inverse wavelet stage: a batch's planes (int32_t samples, in the wavelet's layout, as the HT
/// cleanup stage leaves them) and a scratch buffer as large; and the batch's shape: `plane_count` planes of `width` x
/// `height` samples one after another, each a tile-component at origin (x0, y0) decomposed `levels` times.
template <DeviceTypes Device>
struct WaveletBuffers {
    const typename Device::Buffer& planes;
    const typename Device::Buffer& scratch;
    std::uint32_t                  plane_count = 0;
    std::uint32_t                  width = 0, height = 0, x0 = 0, y0 = 0, levels = 0;
};
constexpr std::size_t INVERSE_53_BUFFERS = 2;
constexpr std::size_t INVERSE_53_WORDS   = 6;   ///< the shader's Pass: plane samples, stride, width, height, odd, vertical
/// Each level's two lifting passes: its rows, then its columns.
constexpr std::uint32_t LIFTING_PASSES = 2;

/// The inverse wavelet stage's pipeline, made once per device.
template <RecordingDevice Device>
[[nodiscard]] Result make_inverse_53 (Device& device, std::optional<typename Device::Pipeline>& pipeline) noexcept;

/**
 * @brief Records the reversible 5/3 wavelet's inverse (T.800 F.3.8, 2D_SR) of every plane of a batch, the GPU form
 * of Iris::SIMD::inverse_reversible_53, which it equals sample for sample: at each level from the lowest resolution
 * up, a pass over the level's region's rows from `planes` into `scratch`, then one over its columns back, so the
 * planes hold the samples when the recording's last pass completes.
 *
 * @param device The device recording it. @param pipeline From make_inverse_53 on `device`.
 * @param buffers Made by `device`, each at least plane_count x width x height int32_t values; `plane_count` from 1 to
 * WORKGROUPS_MAX, `levels` at most SIMD::WAVELET_LEVELS_MAX, and a plane's samples within a workgroup grid.
 * @return Success; a failure with HeadersError::SIMD_INVALID_ARGUMENT naming the value when a buffer is too short or
 * a count is out of range, or the device's failure.
 */
template <RecordingDevice Device>
[[nodiscard]] Result record_inverse_53 (Device& device, const typename Device::Pipeline& pipeline, const WaveletBuffers<Device>& buffers) noexcept;

// ---------------------------------------------------------------------------------------------------
// The HT cleanup stage (RTM Device_03): every code block of a batch of frames, one invocation each.
// ---------------------------------------------------------------------------------------------------

/// One code block as the HT cleanup shader reads it: its cleanup segment (a byte offset into the codestream
/// buffer and Lcup, 0 for a block no packet includes, whose samples are written 0), its size, its band's
/// bit-planes, its first sample in the plane buffer (in samples) and the plane's row pitch (in samples).
struct CleanupBlock {
    std::uint32_t offset       = 0;
    std::uint32_t length       = 0;
    std::uint32_t size         = 0;   ///< width | height << Shaders::HT_CLEANUP_BLOCK_HEIGHT_SHIFT
    std::uint32_t bit_planes   = 0;   ///< missing MSBs | Kmax << Shaders::HT_CLEANUP_BLOCK_KMAX_SHIFT
    std::uint32_t first_sample = 0;
    std::uint32_t stride       = 0;
    std::array<std::uint32_t, 2> reserved {};
};
static_assert(sizeof(CleanupBlock) == Shaders::HT_CLEANUP_BLOCK_WORDS * WORD_BYTES, "a block is the shader's BLOCK_WORDS words");
static_assert(offsetof(CleanupBlock, offset) == Shaders::HT_CLEANUP_BLOCK_WORD_OFFSET * WORD_BYTES &&
              offsetof(CleanupBlock, length) == Shaders::HT_CLEANUP_BLOCK_WORD_LENGTH * WORD_BYTES &&
              offsetof(CleanupBlock, size) == Shaders::HT_CLEANUP_BLOCK_WORD_SIZE * WORD_BYTES &&
              offsetof(CleanupBlock, bit_planes) == Shaders::HT_CLEANUP_BLOCK_WORD_PLANES * WORD_BYTES &&
              offsetof(CleanupBlock, first_sample) == Shaders::HT_CLEANUP_BLOCK_WORD_FIRST * WORD_BYTES &&
              offsetof(CleanupBlock, stride) == Shaders::HT_CLEANUP_BLOCK_WORD_STRIDE * WORD_BYTES,
              "each field of a block at the word the shader reads it from (CMakeLists.txt, BLOCK_WORD_*)");

/// What the shader writes for each block: decoded, or why not, as Detail::decode_cleanup would refuse it.
/// The values are the build's, which the shader writes (CMakeLists.txt, iris_htj2k_shader).
enum class CleanupStatus : std::uint32_t {
    DECODED  = Shaders::HT_CLEANUP_STATUS_DECODED,
    SEGMENT  = Shaders::HT_CLEANUP_STATUS_SEGMENT,
    EXPONENT = Shaders::HT_CLEANUP_STATUS_EXPONENT,
    OVERRUN  = Shaders::HT_CLEANUP_STATUS_OVERRUN,
    BLOCK    = Shaders::HT_CLEANUP_STATUS_BLOCK,
};

/// Sets `tables` to the CxtVLC and U-VLC tables the shader reads (T.814 Annex C, Table 3), the CPU decoder's own, as
/// words: the first quad row's 1024 VLC entries, the other rows' 1024, then each U-VLC table's 320. They live as long
/// as the program. @return Success.
[[nodiscard]] Result ht_cleanup_tables (std::span<const std::uint32_t>& tables) noexcept;

/// A frame's size, origin and levels, as the stages after the cleanup need them.
struct CleanupFrame {
    std::uint32_t width = 0, height = 0, x0 = 0, y0 = 0, levels = 0;
};

/// The buffers of the HT cleanup stage: the codestreams (bytes, four a word), `block_count` CleanupBlock
/// entries, the words of ht_cleanup_tables, the planes (int32_t samples), and a CleanupStatus a block.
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
template <RecordingDevice Device>
[[nodiscard]] Result make_ht_cleanup (Device& device, std::optional<typename Device::Pipeline>& pipeline) noexcept;

/**
 * @brief Records the HT cleanup pass (T.814 7.3) of `block_count` code blocks, the GPU form of the CPU block
 * decoder, which it equals sample for sample: each block's samples written into the planes, and its CleanupStatus.
 *
 * @param device The device recording it. @param pipeline From make_ht_cleanup on `device`.
 * @param buffers Made by `device`. Every block's segment lies within `codestream` and its samples within `planes`,
 * as take_frames lays them out; `blocks` holds `block_count` blocks, `tables` the words of
 * ht_cleanup_tables, `status` a word a block; `block_count` from 1 to HT_CLEANUP_BLOCKS_MAX.
 * @return Success; a failure with HeadersError::SIMD_INVALID_ARGUMENT naming the value when a buffer is too short
 * or `block_count` is out of range, or the device's failure.
 */
template <RecordingDevice Device>
[[nodiscard]] Result record_ht_cleanup (Device& device, const typename Device::Pipeline& pipeline, const CleanupBuffers<Device>& buffers) noexcept;

// ---------------------------------------------------------------------------------------------------
// A batch of frames through the three stages (RTM Device_06): the layout, the stages and the buffers, the recording
// and each frame's outcome, so every host that batches frames shares them and keeps its own memory, submission and
// read-back, and chooses how many frames a batch holds and the memory its planes may take.
// ---------------------------------------------------------------------------------------------------

/// Zero bytes after each codestream in the codestream buffer, so a stage reading a word past a segment's last
/// byte reads zeros.
constexpr std::uint32_t CODESTREAM_PAD = WORD_BYTES;
/// A frame's components, joined by the reversible color transform: the subset the stages decode.
constexpr std::uint32_t COMPONENTS_RGB = 3;
/// A frame's planes in a batch's planes buffer: Y0, then Y1 and Y2, each a frame's samples after the one before.
constexpr std::uint32_t Y1_PLANE = 1, Y2_PLANE = 2;

/// A batch of frames laid out for the stages (take_frames): the frames offered, and of those the frames taken (each
/// `width` x `height`, the batch's shape), each one's place among the frames offered, its first block, its
/// codestream's byte offset in the codestream buffer (word-aligned, CODESTREAM_PAD zeros after it) and its planes
/// after the frame before's; the blocks of them all.
struct FrameBatchLayout {
    std::uint32_t              width = 0, height = 0;
    std::uint32_t              offered = 0;
    std::vector<CleanupBlock>  blocks;
    std::vector<std::uint32_t> taken;
    std::vector<std::uint32_t> first_block;
    std::vector<std::uint32_t> offsets;
    CleanupFrame               shape {};
    std::uint32_t              codestream_bytes = 0;
    std::uint32_t              plane_samples    = 0;
};

/**
 * @brief Lays `codestreams` out as `batch`'s frames, taking each the stages decode: the subset decode_frame decodes,
 * `batch.width` x `batch.height` with the origin and levels of the frames taken before it, its planes within
 * `plane_bytes_max` with theirs, and every size frame_buffer_sizes gives within 32 bits. A frame left out, one the
 * stages do not decode or whose tier 2 the CPU refuses, is its host's to decode on the CPU, whose decode names why.
 * @param taken Set to the codestreams taken, in order.
 * @return Success; SIMD_ALLOCATION_FAILED where the layout's vectors cannot grow, `batch` and `taken` then empty.
 */
[[nodiscard]] Result take_frames (FrameBatchLayout& batch, std::span<const std::span<const std::uint8_t>> codestreams,
                                  std::uint64_t plane_bytes_max, std::vector<std::span<const std::uint8_t>>& taken) noexcept;

/// The bytes each buffer of a batch needs: the codestreams, the blocks, the planes (the wavelet's scratch as many), a
/// status word a block, and the frames' pixels, RGB8 frame after frame in the order taken.
struct FrameBufferSizes {
    std::uint32_t codestream = 0, blocks = 0, planes = 0, status = 0, rgb = 0;
};
/// Sets `sizes` to the bytes each of `batch`'s buffers needs.
/// @return Success; SIMD_INVALID_ARGUMENT naming the buffer and its bytes where one passes 32 bits, which take_frames
/// never lays out, `sizes` then unchanged.
[[nodiscard]] Result frame_buffer_sizes (const FrameBatchLayout& batch, FrameBufferSizes& sizes) noexcept;

/// Sets `decoded` to whether taken frame `at` of `batch` (its place in the order taken) decoded: its every block's status
/// in `statuses`, the cleanup stage's, read back, DECODED. For a host whose frames stay on the device, where
/// decoded_frames needs them read back.
/// @return Success; SIMD_INVALID_ARGUMENT naming the values where `at` is past the frames taken or `statuses` ends
/// before the frame's last block, `decoded` then unchanged.
[[nodiscard]] Result is_frame_decoded (const FrameBatchLayout& batch, std::size_t at, std::span<const std::uint32_t> statuses,
                                       bool& decoded) noexcept;

/// Sets `frames` to each frame offered to `batch`: its pixels within `rgb` (the batch's pixels as record_frames wrote
/// them, read back) where its every block decoded (is_frame_decoded), else empty, the CPU's to decode.
/// @return Success; SIMD_INVALID_ARGUMENT naming both sizes where `rgb` is short of the frames taken or `statuses` of
/// their blocks, and SIMD_ALLOCATION_FAILED where `frames` cannot grow, `frames` then empty.
[[nodiscard]] Result decoded_frames (const FrameBatchLayout& batch, std::span<const std::uint32_t> statuses, std::span<const std::uint8_t> rgb,
                                     std::vector<std::span<const std::uint8_t>>& frames) noexcept;

/// The three stages' pipelines and the cleanup's tables, made once a device (make_frame_stages).
template <RecordingDevice Device>
struct FrameStages {
    std::optional<typename Device::Pipeline> cleanup, wavelet, color;
    std::optional<typename Device::Buffer>   tables;
};
/// A batch's device-local buffers, grown to the batches they serve (grow_frame_run).
template <RecordingDevice Device>
struct FrameRun {
    std::optional<typename Device::Buffer> codestream, blocks, planes, scratch, status, rgb;
};

/// The three stages' pipelines and the cleanup's tables on `device`, the tables written.
template <ComputeDevice Device>
[[nodiscard]] Result make_frame_stages (Device& device, FrameStages<Device>& stages) noexcept;

/// Each of `run`'s buffers made anew where it holds fewer bytes than `batch` needs (frame_buffer_sizes, whose refusal it
/// returns). Pre: no submission that reads one is outstanding, since the old one is released (as the device releases a
/// buffer).
template <ComputeDevice Device>
[[nodiscard]] Result grow_frame_run (Device& device, FrameRun<Device>& run, const FrameBatchLayout& batch) noexcept;

/**
 * @brief Records a batch's three stages on `run`: the HT cleanup of every block, the inverse wavelet of every plane and
 * the inverse color transform of every frame into `run.rgb`, interleaved RGB8 frame after frame in the order taken.
 * Pre: `run` grown to the batch, its codestream and blocks written as the layout says.
 * @return Success; a failure naming the value when `batch` takes no frame, or a stage's failure.
 */
template <RecordingDevice Device>
[[nodiscard]] Result record_frames (Device& device, const FrameStages<Device>& stages, const FrameRun<Device>& run, const FrameBatchLayout& batch) noexcept;

// ===================================================================================================
// The recording functions' bodies, below what a program writes (CONTRIBUTING.md rule 15). Each is declared above
// with its doc comment.
// ===================================================================================================

template <RecordingDevice Device>
Result make_inverse_color (Device& device, std::optional<typename Device::Pipeline>& pipeline) noexcept
{
    return device.create_pipeline(PipelineDesc{.spirv               = Shaders::INVERSE_COLOR,
                                               .entry               = "main",
                                               .buffers             = INVERSE_COLOR_BUFFERS,
                                               .push_constant_bytes = INVERSE_COLOR_WORDS * WORD_BYTES},
                                  pipeline);
}

template <RecordingDevice Device>
Result record_inverse_color (Device& device, const typename Device::Pipeline& pipeline, const ColorBuffers<Device>& buffers) noexcept
{
    const std::uint32_t pixels = buffers.pixels;
    if (pixels == 0 || pixels > INVERSE_COLOR_PIXELS_MAX) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                               "inverse color of " + std::to_string(pixels) + " pixels, outside 1 to " +
                               std::to_string(INVERSE_COLOR_PIXELS_MAX));
    }
    // The samples each component reads: through the last pixel's, at its frame and offset.
    std::uint64_t reach = pixels;
    if (buffers.frame_samples != 0) {
        const std::uint64_t last = pixels - 1, frame = last / buffers.frame_samples;
        reach = frame * buffers.frame_stride + (last - frame * buffers.frame_samples) + 1;
    }
    const std::array<const typename Device::Buffer*, INVERSE_COLOR_BUFFERS> bound{&buffers.y0, &buffers.y1, &buffers.y2, &buffers.rgb};
    const std::array<std::uint64_t, INVERSE_COLOR_BUFFERS> needed{reach * sizeof(std::int32_t), (reach + buffers.y1_offset) * sizeof(std::int32_t),
                                                                   (reach + buffers.y2_offset) * sizeof(std::int32_t), inverse_color_rgb_bytes(pixels)};
    for (std::size_t at = 0; at < bound.size(); ++at) {
        if (bound[at]->bytes() >= needed[at]) continue;
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                               "inverse color buffer " + std::to_string(at) + " of " + std::to_string(bound[at]->bytes()) +
                               " bytes, below the " + std::to_string(needed[at]) + " that " + std::to_string(pixels) + " pixels need");
    }
    const std::uint32_t groups = (pixels + INVERSE_COLOR_PIXELS_A_GROUP - 1) / INVERSE_COLOR_PIXELS_A_GROUP;
    const std::array<std::uint32_t, INVERSE_COLOR_WORDS> constants{pixels, buffers.frame_samples, buffers.frame_stride, buffers.y1_offset, buffers.y2_offset};
    return device.dispatch(Dispatch<Device>{.pipeline       = pipeline,
                                            .groups         = {groups, 1, 1},
                                            .push_constants = std::as_bytes(std::span(constants)),
                                            .buffers        = bound});
}

template <RecordingDevice Device>
Result make_inverse_53 (Device& device, std::optional<typename Device::Pipeline>& pipeline) noexcept
{
    return device.create_pipeline(PipelineDesc{.spirv               = Shaders::INVERSE_53,
                                               .entry               = "main",
                                               .buffers             = INVERSE_53_BUFFERS,
                                               .push_constant_bytes = INVERSE_53_WORDS * WORD_BYTES},
                                  pipeline);
}

template <RecordingDevice Device>
Result record_inverse_53 (Device& device, const typename Device::Pipeline& pipeline, const WaveletBuffers<Device>& buffers) noexcept
{
    const auto refuse = [](const std::string& why) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT, "inverse wavelet: " + why);
    };
    const std::uint64_t plane_samples = std::uint64_t{buffers.width} * buffers.height;
    if (buffers.plane_count == 0 || buffers.plane_count > WORKGROUPS_MAX)
        return refuse(std::to_string(buffers.plane_count) + " planes, outside 1 to " + std::to_string(WORKGROUPS_MAX));
    if (buffers.levels > SIMD::WAVELET_LEVELS_MAX) return refuse(std::to_string(buffers.levels) + " levels");
    if (plane_samples == 0 || (plane_samples + Shaders::INVERSE_53_WORKGROUP - 1) / Shaders::INVERSE_53_WORKGROUP > WORKGROUPS_MAX)
        return refuse("planes of " + std::to_string(buffers.width) + " x " + std::to_string(buffers.height) + " samples");
    const std::uint64_t needed = plane_samples * buffers.plane_count * sizeof(std::int32_t);
    if (buffers.planes.bytes() < needed || buffers.scratch.bytes() < needed)
        return refuse("buffers of " + std::to_string(buffers.planes.bytes()) + " and " + std::to_string(buffers.scratch.bytes()) +
                      " bytes, below the " + std::to_string(needed) + " the planes need");
    for (std::uint32_t level = buffers.levels; level >= 1; --level) {
        // Level k's region: the plane's at 2^(k-1) times coarser sampling.
        const SIMD::Detail::ResolutionRange across = SIMD::Detail::resolution_range(buffers.x0, std::uint64_t{buffers.x0} + buffers.width, level - 1);
        const SIMD::Detail::ResolutionRange down = SIMD::Detail::resolution_range(buffers.y0, std::uint64_t{buffers.y0} + buffers.height, level - 1);
        const auto width = static_cast<std::uint32_t>(across.end - across.first), height = static_cast<std::uint32_t>(down.end - down.first);
        if (width == 0 || height == 0) continue;
        const std::uint32_t groups = (width * height + Shaders::INVERSE_53_WORKGROUP - 1) / Shaders::INVERSE_53_WORKGROUP;
        for (std::uint32_t vertical = 0; vertical < LIFTING_PASSES; ++vertical) {   // the rows, then the columns (T.800 F.3.2)
            const std::array<std::uint32_t, INVERSE_53_WORDS> pass{static_cast<std::uint32_t>(plane_samples), buffers.width, width, height,
                                                                   static_cast<std::uint32_t>((vertical ? down.first : across.first) & 1), vertical};
            const std::array<const typename Device::Buffer*, INVERSE_53_BUFFERS> bound{vertical ? &buffers.scratch : &buffers.planes,
                                                                                     vertical ? &buffers.planes : &buffers.scratch};
            const Result recorded = device.dispatch(Dispatch<Device>{.pipeline       = pipeline,
                                                                     .groups         = {groups, buffers.plane_count, 1},
                                                                     .push_constants = std::as_bytes(std::span(pass)),
                                                                     .buffers        = bound});
            if (recorded.failed()) return recorded;
        }
    }
    return Result::success();
}

template <RecordingDevice Device>
Result make_ht_cleanup (Device& device, std::optional<typename Device::Pipeline>& pipeline) noexcept
{
    return device.create_pipeline(PipelineDesc{.spirv               = Shaders::HT_CLEANUP,
                                               .entry               = "main",
                                               .buffers             = HT_CLEANUP_BUFFERS,
                                               .push_constant_bytes = WORD_BYTES},
                                  pipeline);
}

template <RecordingDevice Device>
Result record_ht_cleanup (Device& device, const typename Device::Pipeline& pipeline, const CleanupBuffers<Device>& buffers) noexcept
{
    const std::uint32_t count = buffers.block_count;
    if (count == 0 || count > HT_CLEANUP_BLOCKS_MAX) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                               "HT cleanup of " + std::to_string(count) + " blocks, outside 1 to " + std::to_string(HT_CLEANUP_BLOCKS_MAX));
    }
    std::span<const std::uint32_t> tables;
    const Result listed = ht_cleanup_tables(tables);
    if (listed.failed()) return listed;
    const std::array<const typename Device::Buffer*, HT_CLEANUP_BUFFERS> bound{&buffers.codestream, &buffers.blocks, &buffers.tables,
                                                                             &buffers.planes, &buffers.status};
    const std::array<std::uint64_t, HT_CLEANUP_BUFFERS> needed{WORD_BYTES, std::uint64_t{count} * sizeof(CleanupBlock),
                                                               tables.size_bytes(), WORD_BYTES, std::uint64_t{count} * WORD_BYTES};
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
}

template <ComputeDevice Device>
Result make_frame_stages (Device& device, FrameStages<Device>& stages) noexcept
{
    std::span<const std::uint32_t> tables;
    Result made = ht_cleanup_tables(tables);
    if (made.succeeded()) made = make_ht_cleanup(device, stages.cleanup);
    if (made.succeeded()) made = make_inverse_53(device, stages.wavelet);
    if (made.succeeded()) made = make_inverse_color(device, stages.color);
    if (made.succeeded()) made = device.create_buffer(BufferDesc{.bytes = static_cast<std::uint32_t>(tables.size_bytes())}, stages.tables);
    if (made.succeeded()) made = device.write_buffer(*stages.tables, 0, std::as_bytes(tables));
    return made;
}

template <ComputeDevice Device>
Result grow_frame_run (Device& device, FrameRun<Device>& run, const FrameBatchLayout& batch) noexcept
{
    FrameBufferSizes sizes;
    const Result sized = frame_buffer_sizes(batch, sizes);
    if (sized.failed()) return sized;
    const std::array<std::pair<std::optional<typename Device::Buffer>*, std::uint32_t>, 6> needs{
        {{&run.codestream, sizes.codestream}, {&run.blocks, sizes.blocks}, {&run.planes, sizes.planes},
         {&run.scratch, sizes.planes}, {&run.status, sizes.status}, {&run.rgb, sizes.rgb}}};
    for (const auto& [buffer, bytes] : needs) {
        if (*buffer && (*buffer)->bytes() >= bytes) continue;
        buffer->reset();
        const Result made = device.create_buffer(BufferDesc{.bytes = std::max(bytes, WORD_BYTES)}, *buffer);
        if (made.failed()) return made;
    }
    return Result::success();
}

template <RecordingDevice Device>
Result record_frames (Device& device, const FrameStages<Device>& stages, const FrameRun<Device>& run, const FrameBatchLayout& batch) noexcept
{
    if (batch.taken.empty()) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT, "a batch of frames that takes none");
    }
    const auto frames = static_cast<std::uint32_t>(batch.taken.size());
    const std::uint32_t frame_samples = batch.width * batch.height;
    Result recorded = record_ht_cleanup(device, *stages.cleanup,
                                        CleanupBuffers<Device>{*run.codestream, *run.blocks, *stages.tables, *run.planes, *run.status,
                                                               static_cast<std::uint32_t>(batch.blocks.size())});
    if (recorded.failed()) return recorded;
    recorded = record_inverse_53(device, *stages.wavelet,
                                 WaveletBuffers<Device>{*run.planes, *run.scratch, frames * COMPONENTS_RGB, batch.width, batch.height,
                                                        batch.shape.x0, batch.shape.y0, batch.shape.levels});
    if (recorded.failed()) return recorded;
    return record_inverse_color(device, *stages.color,
                                 ColorBuffers<Device>{*run.planes, *run.planes, *run.planes, *run.rgb, frames * frame_samples,
                                                       frame_samples, COMPONENTS_RGB * frame_samples, Y1_PLANE * frame_samples, Y2_PLANE * frame_samples});
}

} // namespace Htj2k
} // namespace Iris
#endif // IrisHtj2kDevice_hpp
