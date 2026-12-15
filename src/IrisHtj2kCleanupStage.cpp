/**
 * @file IrisHtj2kCleanupStage.cpp
 * @brief The host's side of the HT cleanup stage and of a batch of frames (IrisHtj2kDevice.hpp): the cleanup's
 * tables and block descriptors, and a batch's layout, buffer sizes and outcome.
 *
 * RTM Device_03, Device_06
 *
 * Built with the device layer (IRIS_HTJ2K_GPU). The tables are the CPU block decoder's own, so the two read every
 * codeword alike; the descriptors come from the same tier 2 the CPU's frame decoder runs.
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#include "IrisHtj2kDevice.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>

#include "IrisHtj2kBlock.hpp"
#include "IrisHtj2kFrame.hpp"

namespace Iris {
namespace Htj2k {
namespace {
/// Whether a constant of the CPU decoder (IrisHtj2kBlock.hpp) equals the build's value the shader takes.
constexpr bool same_as_shader (std::uint64_t cpu, std::uint32_t shader) noexcept { return cpu == shader; }
// The CPU decoder's packing and limits, which the shader reads from the build's list (CMakeLists.txt): a value changed
// on one side alone stops the build here.
static_assert(same_as_shader(Detail::BLOCK_SIDE_MAX, Shaders::HT_CLEANUP_SIDE_MAX) &&
              same_as_shader(Detail::BLOCK_SAMPLES_MAX, Shaders::HT_CLEANUP_SAMPLES_MAX) &&
              same_as_shader(Detail::KMAX_MAX, Shaders::HT_CLEANUP_KMAX_MAX) &&
              same_as_shader(Detail::SCUP_MAX, Shaders::HT_CLEANUP_SCUP_MAX) &&
              same_as_shader(Detail::SCUP_LOW_BITS, Shaders::HT_CLEANUP_SCUP_LOW_BITS),
              "the block decoder's limits and the shader's differ");
static_assert(same_as_shader(Detail::VLC_LENGTH_MASK, Shaders::HT_CLEANUP_VLC_LENGTH_MASK) &&
              same_as_shader(Detail::VLC_U_OFF_SHIFT, Shaders::HT_CLEANUP_VLC_U_OFF_SHIFT) &&
              same_as_shader(Detail::VLC_RHO_SHIFT, Shaders::HT_CLEANUP_VLC_RHO_SHIFT) &&
              same_as_shader(Detail::VLC_E_1_SHIFT, Shaders::HT_CLEANUP_VLC_E_1_SHIFT) &&
              same_as_shader(Detail::VLC_E_K_SHIFT, Shaders::HT_CLEANUP_VLC_E_K_SHIFT) &&
              same_as_shader(Detail::VLC_CODEWORD_BITS, Shaders::HT_CLEANUP_VLC_CODEWORD_BITS) &&
              same_as_shader(Detail::VLC_TABLE_ENTRIES, Shaders::HT_CLEANUP_VLC_TABLE_ENTRIES) &&
              same_as_shader(Detail::VLC_STUFFING_AFTER, Shaders::HT_CLEANUP_VLC_STUFFING_AFTER) &&
              same_as_shader(Detail::VLC_STUFFED_LSBS, Shaders::HT_CLEANUP_VLC_STUFFED_LSBS),
              "the CxtVLC packing and the shader's differ");
static_assert(same_as_shader(Detail::UVLC_INDEX_BITS, Shaders::HT_CLEANUP_UVLC_INDEX_BITS) &&
              same_as_shader(Detail::UVLC_TABLE_ENTRIES, Shaders::HT_CLEANUP_UVLC_TABLE_ENTRIES) &&
              same_as_shader(Detail::UVLC_FIELD_MASK, Shaders::HT_CLEANUP_UVLC_FIELD_MASK) &&
              same_as_shader(Detail::UVLC_SUFFIX_SHIFT, Shaders::HT_CLEANUP_UVLC_SUFFIX_SHIFT) &&
              same_as_shader(Detail::UVLC_FIRST_SUFFIX_SHIFT, Shaders::HT_CLEANUP_UVLC_FIRST_SUFFIX_SHIFT) &&
              same_as_shader(Detail::UVLC_U0_SHIFT, Shaders::HT_CLEANUP_UVLC_U0_SHIFT) &&
              same_as_shader(Detail::UVLC_U1_SHIFT, Shaders::HT_CLEANUP_UVLC_U1_SHIFT),
              "the U-VLC packing and the shader's differ");
static_assert(same_as_shader(Detail::SAMPLE_TOP_LEFT, Shaders::HT_CLEANUP_SAMPLE_TOP_LEFT) &&
              same_as_shader(Detail::SAMPLE_BOTTOM_LEFT, Shaders::HT_CLEANUP_SAMPLE_BOTTOM_LEFT) &&
              same_as_shader(Detail::SAMPLE_TOP_RIGHT, Shaders::HT_CLEANUP_SAMPLE_TOP_RIGHT) &&
              same_as_shader(Detail::SAMPLE_BOTTOM_RIGHT, Shaders::HT_CLEANUP_SAMPLE_BOTTOM_RIGHT),
              "a quad's sample order and the shader's differ");
static_assert(same_as_shader(Detail::UVLC_MODE_FIRST, Shaders::HT_CLEANUP_UVLC_MODE_FIRST) &&
              same_as_shader(Detail::UVLC_MODE_SECOND, Shaders::HT_CLEANUP_UVLC_MODE_SECOND) &&
              same_as_shader(Detail::UVLC_MODE_BOTH, Shaders::HT_CLEANUP_UVLC_MODE_BOTH) &&
              same_as_shader(Detail::UVLC_MODE_BOTH_MEL, Shaders::HT_CLEANUP_UVLC_MODE_BOTH_MEL) &&
              same_as_shader(Detail::BYTE_BITS, Shaders::HT_CLEANUP_BYTE_BITS) &&
              same_as_shader(Detail::STUFFED_BYTE_BITS, Shaders::HT_CLEANUP_STUFFED_BYTE_BITS),
              "the U-VLC modes or the bytes' bits and the shader's differ");
static_assert(same_as_shader(Detail::EMAX_MIN, Shaders::HT_CLEANUP_EMAX_MIN) &&
              same_as_shader(Detail::RHO_RIGHT_BITS, Shaders::HT_CLEANUP_RHO_RIGHT_BITS) &&
              same_as_shader(Detail::RHO_BOTTOM_BITS, Shaders::HT_CLEANUP_RHO_BOTTOM_BITS) &&
              same_as_shader(Detail::RHO_ALL_BITS, Shaders::HT_CLEANUP_RHO_ALL_BITS) &&
              same_as_shader(Detail::MAGSGN_PADDING - Detail::MAGSGN_READ_BYTES, Shaders::HT_CLEANUP_MAGSGN_SLACK_BYTES) &&
              same_as_shader(Detail::MEL_STATE_MAX, Shaders::HT_CLEANUP_MEL_STATE_MAX),
              "the exponent predictor's floor, rho's masks, MagSgn's slack or MEL's states and the shader's differ");
/// MEL_EXPONENTS packed MEL_NIBBLE_BITS a state, from state `first` on, as the shader reads MEL_E_LOW and MEL_E_HIGH.
constexpr std::uint32_t mel_nibbles (std::size_t first, std::size_t count)
{
    std::uint32_t packed = 0;
    for (std::size_t state = 0; state < count; ++state)
        packed |= Detail::MEL_EXPONENTS[first + state] << (Shaders::HT_CLEANUP_MEL_NIBBLE_BITS * state);
    return packed;
}
constexpr std::size_t MEL_LOW_STATES = Shaders::HT_CLEANUP_MEL_LOW_STATES;
constexpr std::size_t WORD_BITS = 32;
static_assert(MEL_LOW_STATES * Shaders::HT_CLEANUP_MEL_NIBBLE_BITS <= WORD_BITS &&
                  (Detail::MEL_STATE_MAX + 1 - MEL_LOW_STATES) * Shaders::HT_CLEANUP_MEL_NIBBLE_BITS <= WORD_BITS,
              "MEL_E_LOW's and MEL_E_HIGH's states fit their words");
static_assert(mel_nibbles(0, MEL_LOW_STATES) == Shaders::HT_CLEANUP_MEL_E_LOW &&
                  mel_nibbles(MEL_LOW_STATES, Detail::MEL_STATE_MAX + 1 - MEL_LOW_STATES) == Shaders::HT_CLEANUP_MEL_E_HIGH,
              "MEL_E's nibbles and the shader's differ");
static_assert(Detail::BLOCK_SIDE_MAX <= Shaders::HT_CLEANUP_BLOCK_SIDE_MASK && Detail::KMAX_MAX <= Shaders::HT_CLEANUP_BLOCK_PLANES_MASK,
              "a block's side and Kmax fit their fields of CleanupBlock");

/// The refusal of working memory that cannot be had: an allocation refused (std::bad_alloc), or a vector grown past its
/// max_size (std::length_error), which a 32-bit size_t reaches first.
Result out_of_memory (const std::string& what)
{
    return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, what + ": out of memory");
}

/// Appends a frame's code blocks (the subset decode_frame decodes) to `blocks`, for a codestream that lies at byte
/// `codestream_offset` of the codestream buffer and planes that start at sample `plane_offset` of the plane buffer: its
/// three components' planes one after another, `width` samples a row, in the wavelet's layout. A frame whose SIZ
/// declares more than `samples_max` samples (the batch's frame shape) is refused before tier 2 lays it out, so a
/// codestream of a few bytes cannot size the blocks and tag trees of a far larger frame.
/// @return Success with `frame` filled; a failure as decode_frame's, with `blocks` unchanged.
Result append_cleanup_blocks (std::span<const std::uint8_t> codestream, std::uint32_t codestream_offset, std::uint32_t plane_offset,
                              std::uint64_t samples_max, std::vector<CleanupBlock>& blocks, CleanupFrame& frame) noexcept
{
    try {
        thread_local Detail::FrameLayout layout;
        const Result read = Detail::read_frame(codestream, samples_max, layout);
        if (read.failed()) return read;
        const std::uint64_t samples = std::uint64_t{layout.width} * layout.height * layout.components;
        if (std::uint64_t{codestream_offset} + codestream.size() > std::numeric_limits<std::uint32_t>::max() ||
            std::uint64_t{plane_offset} + samples > std::numeric_limits<std::uint32_t>::max())
            return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                                   "a frame at codestream byte " + std::to_string(codestream_offset) + " and plane sample " +
                                   std::to_string(plane_offset) + " passes the stage's 32-bit offsets");
        blocks.reserve(blocks.size() + layout.blocks.size());
        for (const Detail::CodeBlock& block : layout.blocks)
            blocks.push_back({.offset       = block.length ? codestream_offset + block.offset : 0,
                              .length       = block.length,
                              .size         = block.width | (block.height << Shaders::HT_CLEANUP_BLOCK_HEIGHT_SHIFT),
                              .bit_planes   = block.missing_msbs | (block.kmax << Shaders::HT_CLEANUP_BLOCK_KMAX_SHIFT),
                              .first_sample = plane_offset + static_cast<std::uint32_t>(block.first_sample),
                              .stride       = layout.width});
        frame = {.width = layout.width, .height = layout.height, .x0 = layout.x0, .y0 = layout.y0, .levels = layout.levels};
        return Result::success();
    } catch (const std::bad_alloc&) {
        return out_of_memory("HT cleanup blocks");
    } catch (const std::length_error&) {
        return out_of_memory("HT cleanup blocks");
    }
}
} // namespace

Result ht_cleanup_tables (std::span<const std::uint32_t>& tables) noexcept
{
    tables = Detail::table_words();
    return Result::success();
}


namespace {
/// take_frames for one frame: whether `codestream`, frame `index` of those offered, was taken.
bool take_frame (FrameBatchLayout& batch, std::span<const std::uint8_t> codestream, std::uint32_t index, std::uint64_t plane_bytes_max)
{
    // Pre: batch.width and batch.height are the batch's shape. Every size the batch's buffers take is held within 32
    // bits here (frame_buffer_sizes computes them in 32), as is a codestream's offset in its buffer.
    constexpr std::uint64_t BYTES_MAX = std::numeric_limits<std::uint32_t>::max();
    const std::uint64_t frame_samples = std::uint64_t {batch.width} * batch.height * COMPONENTS_RGB;
    const std::uint64_t planes = (batch.plane_samples + frame_samples) * sizeof(std::int32_t);
    const std::uint64_t codestreams = std::uint64_t {batch.codestream_bytes} + codestream.size() + CODESTREAM_PAD + WORD_BYTES;
    const std::uint64_t pixels = (batch.taken.size() + 1) * std::uint64_t {batch.width} * batch.height;
    if (codestream.empty() || planes > std::min(plane_bytes_max, BYTES_MAX) || codestreams > BYTES_MAX ||
        inverse_colour_rgb_bytes(pixels) > BYTES_MAX)
        return false;
    const std::size_t blocks_before = batch.blocks.size();
    CleanupFrame layout {};
    // A frame whose tier 2 is refused, or whose blocks cannot be held, is left to the host's CPU decode, which reads
    // it again and names why it fails, so the reason here is not kept.
    const Result appended = append_cleanup_blocks(codestream, batch.codestream_bytes, batch.plane_samples, frame_samples, batch.blocks, layout);
    if (appended.failed()) return false;
    const bool same_shape = layout.width == batch.width && layout.height == batch.height &&
                            (batch.taken.empty() || (layout.x0 == batch.shape.x0 && layout.y0 == batch.shape.y0 && layout.levels == batch.shape.levels));
    if (!same_shape || batch.blocks.size() * sizeof(CleanupBlock) > BYTES_MAX) {
        batch.blocks.resize(blocks_before);
        return false;
    }
    batch.shape = layout;
    batch.taken.push_back(index);
    batch.first_block.push_back(static_cast<std::uint32_t>(blocks_before));
    batch.offsets.push_back(batch.codestream_bytes);
    batch.codestream_bytes += static_cast<std::uint32_t>((codestream.size() + CODESTREAM_PAD + WORD_BYTES - 1) / WORD_BYTES * WORD_BYTES);
    batch.plane_samples += static_cast<std::uint32_t>(frame_samples);
    return true;
}
} // namespace

Result take_frames (FrameBatchLayout& batch, std::span<const std::span<const std::uint8_t>> codestreams, std::uint64_t plane_bytes_max,
                    std::vector<std::span<const std::uint8_t>>& taken) noexcept
{
    taken.clear();
    // On a failure the batch and the codestreams taken are emptied, so no half-laid batch is recorded.
    const auto abandon = [&batch, &taken, &codestreams] {
        batch = {};
        taken.clear();
        return out_of_memory("a batch of " + std::to_string(codestreams.size()) + " frames");
    };
    try {
        batch.offered = static_cast<std::uint32_t>(codestreams.size());
        for (std::size_t frame = 0; frame < codestreams.size(); ++frame) {
            const bool took = take_frame(batch, codestreams[frame], static_cast<std::uint32_t>(frame), plane_bytes_max);
            if (took) taken.push_back(codestreams[frame]);
        }
        return Result::success();
    } catch (const std::bad_alloc&) {
        return abandon();
    } catch (const std::length_error&) {
        return abandon();
    }
}

Result frame_buffer_sizes (const FrameBatchLayout& batch, FrameBufferSizes& sizes) noexcept
{
    // The stages' buffers are sized in 32 bits; a layout take_frames made always fits, one built otherwise may not.
    constexpr std::uint64_t BYTES_MAX = std::numeric_limits<std::uint32_t>::max();
    // The buffers in FrameBufferSizes' order, each named by its index here and in NAMES.
    enum Buffer : std::size_t { AT_CODESTREAM, AT_BLOCKS, AT_PLANES, AT_STATUS, AT_RGB, BUFFER_COUNT };
    constexpr std::array<std::string_view, BUFFER_COUNT> NAMES {"codestream", "blocks", "planes", "status", "rgb"};
    const std::uint64_t blocks = batch.blocks.size(), pixels = std::uint64_t {batch.taken.size()} * batch.width * batch.height;
    const std::array<std::uint64_t, NAMES.size()> bytes {batch.codestream_bytes, blocks * sizeof(CleanupBlock),
                                                         std::uint64_t {batch.plane_samples} * sizeof(std::int32_t), blocks * WORD_BYTES,
                                                         inverse_colour_rgb_bytes(pixels)};
    for (std::size_t at = 0; at < bytes.size(); ++at) {
        if (bytes[at] <= BYTES_MAX) continue;
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                               "a batch's " + std::string(NAMES[at]) + " buffer of " + std::to_string(bytes[at]) + " bytes, past the " +
                               std::to_string(BYTES_MAX) + " the stages address");
    }
    sizes = {.codestream = static_cast<std::uint32_t>(bytes[AT_CODESTREAM]), .blocks = static_cast<std::uint32_t>(bytes[AT_BLOCKS]),
             .planes = static_cast<std::uint32_t>(bytes[AT_PLANES]), .status = static_cast<std::uint32_t>(bytes[AT_STATUS]),
             .rgb = static_cast<std::uint32_t>(bytes[AT_RGB])};
    return Result::success();
}

Result is_frame_decoded (const FrameBatchLayout& batch, std::size_t at, std::span<const std::uint32_t> statuses, bool& decoded) noexcept
{
    if (at >= batch.taken.size())
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                               "frame " + std::to_string(at) + " of a batch that took " + std::to_string(batch.taken.size()));
    const std::size_t first = batch.first_block[at];
    const std::size_t end = at + 1 < batch.taken.size() ? batch.first_block[at + 1] : batch.blocks.size();
    if (end > statuses.size())
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                               std::to_string(statuses.size()) + " block statuses, short of the " + std::to_string(end) +
                               " through frame " + std::to_string(at) + "'s last block");
    const std::span<const std::uint32_t> frame = statuses.subspan(first, end - first);
    decoded = std::all_of(frame.begin(), frame.end(),
                          [](std::uint32_t status) { return status == static_cast<std::uint32_t>(CleanupStatus::DECODED); });
    return Result::success();
}

Result decoded_frames (const FrameBatchLayout& batch, std::span<const std::uint32_t> statuses, std::span<const std::uint8_t> rgb,
                       std::vector<std::span<const std::uint8_t>>& frames) noexcept
{
    frames.clear();
    const std::uint64_t frame_bytes = std::uint64_t {batch.width} * batch.height * COMPONENTS_RGB;
    const std::uint64_t needed = frame_bytes * batch.taken.size();
    if (rgb.size() < needed)
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                               "pixels of " + std::to_string(rgb.size()) + " bytes, short of the " + std::to_string(needed) + " that " +
                               std::to_string(batch.taken.size()) + " frames of " + std::to_string(batch.width) + " x " +
                               std::to_string(batch.height) + " take");
    try {
        frames.resize(batch.offered);
    } catch (const std::bad_alloc&) {
        return out_of_memory("the outcome of " + std::to_string(batch.offered) + " frames");
    } catch (const std::length_error&) {
        return out_of_memory("the outcome of " + std::to_string(batch.offered) + " frames");
    }
    // Every frame's pixels lie within `rgb`, so a frame's size and offset fit a size_t.
    const auto frame_size = static_cast<std::size_t>(frame_bytes);
    for (std::size_t at = 0; at < batch.taken.size(); ++at) {
        bool decoded = false;
        const Result checked = is_frame_decoded(batch, at, statuses, decoded);
        if (checked.failed()) {
            frames.clear();
            return checked;
        }
        if (decoded) frames[batch.taken[at]] = rgb.subspan(at * frame_size, frame_size);
    }
    return Result::success();
}

} // namespace Htj2k
} // namespace Iris
