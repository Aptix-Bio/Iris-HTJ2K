/**
 * @file IrisHtj2kCleanupStage.cpp
 * @brief The host's side of the HT cleanup stage (IrisHtj2kDevice.hpp): its tables and its block descriptors.
 *
 * RTM Device_03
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

} // namespace Htj2k
} // namespace Iris
