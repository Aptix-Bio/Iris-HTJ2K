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

#include <limits>
#include <new>
#include <string>

#include "IrisHtj2kBlock.hpp"
#include "IrisHtj2kFrame.hpp"

namespace Iris {
namespace Htj2k {

std::span<const std::uint32_t> ht_cleanup_tables () noexcept
{
    return Detail::table_words();
}

Result append_cleanup_blocks (std::span<const std::uint8_t> codestream, std::uint32_t codestream_offset, std::uint32_t plane_offset,
                              std::vector<CleanupBlock>& blocks, CleanupFrame& frame) noexcept
{
    try {
        thread_local Detail::FrameLayout layout;
        const Result read = Detail::read_frame(codestream, layout);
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
                              .size         = block.width | (block.height << 16),
                              .bit_planes   = block.missing_msbs | (block.kmax << 8),
                              .first_sample = plane_offset + static_cast<std::uint32_t>(block.first_sample),
                              .stride       = layout.width});
        frame = {.width = layout.width, .height = layout.height, .x0 = layout.x0, .y0 = layout.y0, .levels = layout.levels};
        return Result::success();
    } catch (const std::bad_alloc&) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, "HT cleanup blocks: out of memory");
    }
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
    if (append_cleanup_blocks(codestream, batch.codestream_bytes, batch.plane_samples, batch.blocks, layout).failed()) return false;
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

bool is_frame_decoded (const FrameBatchLayout& batch, std::size_t at, std::span<const std::uint32_t> statuses) noexcept
{
    if (at >= batch.taken.size()) return false;
    const std::size_t first = batch.first_block[at];
    const std::size_t end = at + 1 < batch.taken.size() ? batch.first_block[at + 1] : batch.blocks.size();
    if (end > statuses.size()) return false;
    for (std::size_t block = first; block < end; ++block)
        if (statuses[block] != static_cast<std::uint32_t>(CleanupStatus::DECODED)) return false;
    return true;
}

Result take_frames (FrameBatchLayout& batch, std::span<const std::span<const std::uint8_t>> codestreams, std::uint64_t plane_bytes_max,
                    std::vector<std::span<const std::uint8_t>>& taken) noexcept
{
    taken.clear();
    try {
        batch.offered = static_cast<std::uint32_t>(codestreams.size());
        for (std::size_t frame = 0; frame < codestreams.size(); ++frame)
            if (take_frame(batch, codestreams[frame], static_cast<std::uint32_t>(frame), plane_bytes_max)) taken.push_back(codestreams[frame]);
        return Result::success();
    } catch (const std::bad_alloc&) {
        batch = {};
        taken.clear();
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, "a batch of " + std::to_string(codestreams.size()) + " frames: out of memory");
    }
}

FrameBufferSizes frame_buffer_sizes (const FrameBatchLayout& batch) noexcept
{
    const auto block_count = static_cast<std::uint32_t>(batch.blocks.size());
    const auto pixels = static_cast<std::uint64_t>(batch.taken.size()) * batch.width * batch.height;
    return {.codestream = batch.codestream_bytes,
            .blocks     = block_count * static_cast<std::uint32_t>(sizeof(CleanupBlock)),
            .planes     = batch.plane_samples * static_cast<std::uint32_t>(sizeof(std::int32_t)),
            .status     = block_count * WORD_BYTES,
            .rgb        = static_cast<std::uint32_t>(inverse_colour_rgb_bytes(pixels))};
}

Result decoded_frames (const FrameBatchLayout& batch, std::span<const std::uint32_t> statuses, std::span<const std::uint8_t> rgb,
                       std::vector<std::span<const std::uint8_t>>& frames) noexcept
{
    const std::size_t frame_bytes = std::size_t {batch.width} * batch.height * COMPONENTS_RGB;
    frames.clear();
    try {
        frames.resize(batch.offered);
    } catch (const std::bad_alloc&) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, "the outcome of " + std::to_string(batch.offered) + " frames: out of memory");
    }
    for (std::size_t at = 0; at < batch.taken.size(); ++at)
        if (rgb.size() >= (at + 1) * frame_bytes && is_frame_decoded(batch, at, statuses)) frames[batch.taken[at]] = rgb.subspan(at * frame_bytes, frame_bytes);
    return Result::success();
}

} // namespace Htj2k
} // namespace Iris
