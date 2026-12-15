/**
 * @file IrisHtj2kFrame.hpp
 * @brief A frame's code blocks, private to the library: what tier 2 finds, for the CPU's block decoder and for the
 * GPU stage's block descriptors alike.
 *
 * RTM Tier2_01
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#ifndef IrisHtj2kFrame_hpp
#define IrisHtj2kFrame_hpp

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <IrisTypes.hpp>

namespace Iris {
namespace Htj2k {
namespace Detail {

/// One code block: its size, its band's bit-planes, its cleanup segment (bytes from the codestream's start; no
/// bytes for a block no packet includes, whose samples are zeros) and its first sample in the frame's planes,
/// which lie component after component, each `width` samples a row in the wavelet's layout.
struct CodeBlock {
    std::uint32_t width = 0, height = 0;
    std::uint32_t missing_msbs = 0, kmax = 0;
    std::uint32_t offset = 0, length = 0;
    std::size_t   first_sample = 0;
};

/// A frame's tile and its code blocks, component after component.
struct FrameLayout {
    std::uint32_t          width = 0, height = 0, x0 = 0, y0 = 0, levels = 0, components = 0;
    std::vector<CodeBlock> blocks;
};

/**
 * @brief Reads a frame's headers and packets (T.800 Annexes A and B, T.814 B.3) to its code blocks, in the subset
 * decode_frame decodes (IrisHtj2k.hpp).
 * @param codestream The frame's codestream, from its SOC marker.
 * @param samples_max The most samples the caller's planes take for this frame, its three components' together. A
 * frame whose SIZ declares more is refused before tier 2 allocates its blocks and tag trees.
 * @param layout The frame's tile and code blocks; on failure it holds no defined values.
 * @return Success; a failure with HeadersError::SIMD_INVALID_ARGUMENT naming what the frame breaks, what it holds
 * outside the subset, or its samples above samples_max; or with SIMD_ALLOCATION_FAILED when its blocks cannot be
 * allocated.
 */
[[nodiscard]] Result read_frame (std::span<const std::uint8_t> codestream, std::uint64_t samples_max, FrameLayout& layout) noexcept;

} // namespace Detail
} // namespace Htj2k
} // namespace Iris
#endif // IrisHtj2kFrame_hpp
