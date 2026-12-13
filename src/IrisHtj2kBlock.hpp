/**
 * @file IrisHtj2kBlock.hpp
 * @brief The HT block decoder (ITU-T T.814 clause 7), private to the library: what the frame decoder calls for
 * each code block it finds.
 *
 * RTM BlockDecode_01
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#ifndef IrisHtj2kBlock_hpp
#define IrisHtj2kBlock_hpp

#include <cstddef>
#include <cstdint>
#include <span>

#include <IrisTypes.hpp>

namespace Iris {
namespace Htj2k {
namespace Detail {

/// The widest and tallest code block T.800 allows (A.6.1: xcb, ycb <= 10, xcb + ycb <= 12).
constexpr std::uint32_t BLOCK_SIDE_MAX    = 1024;
constexpr std::uint32_t BLOCK_SAMPLES_MAX = 4096;
/// The most magnitude bit-planes a reversible sample is decoded to in an int32_t (T.800 Kmax).
constexpr std::uint32_t KMAX_MAX          = 30;

/**
 * @brief Decodes one HT code block's cleanup pass (T.814 7.3: the MEL, VLC, U-VLC and MagSgn bitstreams) into
 * reversible samples.
 *
 * @param segment The cleanup segment's bytes, Lcup of them; Scup is read from its last two.
 * @param missing_msbs The block's missing most significant bit-planes, placeholder passes included.
 * @param kmax The band's magnitude bit-planes (T.800 E.1, Mb), at most KMAX_MAX and above missing_msbs.
 * @param width, height The block's size, each 1 to BLOCK_SIDE_MAX, at most BLOCK_SAMPLES_MAX samples.
 * @param out The block's first sample in its plane; each sample written, row after row `stride` apart, as the
 * two's complement integer the reversible path reconstructs: the magnitude decoded above the cleanup's
 * bit-plane, with the half bit below it where that bit-plane is above 0.
 * @return Success, or a failure with HeadersError::SIMD_INVALID_ARGUMENT naming what the segment breaks.
 */
[[nodiscard]] Result decode_cleanup (std::span<const std::uint8_t> segment, std::uint32_t missing_msbs, std::uint32_t kmax,
                                     std::uint32_t width, std::uint32_t height, std::int32_t* out, std::size_t stride) noexcept;

/// The words of the block decoder's tables, for its GPU form (ht_cleanup.slang): the first quad row's 1024 CxtVLC
/// entries, the other rows' 1024, then the first row's and the other rows' 320 U-VLC entries, each packed as its
/// prefix bits | suffix bits << 4 | first quad's suffix bits << 8 | u0 << 12 | u1 << 16.
constexpr std::size_t TABLE_WORDS = 2 * 1024 + 2 * 320;
[[nodiscard]] std::span<const std::uint32_t> table_words () noexcept;

} // namespace Detail
} // namespace Htj2k
} // namespace Iris
#endif // IrisHtj2kBlock_hpp
