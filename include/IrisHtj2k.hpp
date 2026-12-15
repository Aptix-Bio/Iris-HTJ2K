/**
 * @file IrisHtj2k.hpp
 * @brief Iris-HTJ2K's interface: the HTJ2K codec on the CPU, its kernels in Highway.
 *
 * RTM Transform_01, Transform_02, Codestream_01, FrameDecode_01
 *
 * The reversible stages of a JPEG 2000 Part 1 and Part 15 (HTJ2K) codestream: the 5/3 wavelet
 * (ITU-T T.800 Annex F) and the reversible color transform with its DC level shift (Annex G).
 * Every result is exact: integer arithmetic alone, with floor division done by an arithmetic
 * right shift, as T.800 specifies, so a forward transform followed by its inverse returns the
 * samples it was given. Then a whole frame: read_frame_info and decode_frame (Iris::Htj2k). The
 * sources that include Google Highway are src/IrisHtj2kTransforms.cpp and src/IrisHtj2kBlock.cpp; this
 * header includes only the standard library and Iris-Headers.
 *
 * The transforms were moved 2026-12-12 (KernelsMoved_1.2) from Iris-Headers, where they were written as
 * priv/IrisSIMDHtj2k.hpp, src/IrisSIMDHtj2k.cpp and tests/simd_htj2k_test.cpp (merged in its commit
 * ce9b5ee73adc8260567c3ac2e5808fb80accf4ab, whose history records their red and green runs). Their names, these
 * banners and their requirement IDs (its rows Simd 01 and Simd 02) changed in the move; what the kernels have
 * changed since is stated in src/IrisHtj2kTransforms.cpp.
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#ifndef IrisHtj2k_hpp
#define IrisHtj2k_hpp

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <IrisTypes.hpp>

namespace Iris {
namespace SIMD {

/// T.800's limit on a tile-component's decomposition levels (Annex A.6.1, COD's SPcod).
constexpr std::uint32_t WAVELET_LEVELS_MAX = 32;
/// The color transform's sample depth: 8-bit channels, level-shifted by half their range.
constexpr std::int32_t  COLOR_LEVEL_SHIFT = 128;
/// The color transform's pixel layouts, each enumerator's value its 8-bit channels a pixel: interleaved RGB, or RGBA
/// whose alpha the forward transform reads past and the inverse writes COLOR_OPAQUE.
enum class PixelLayout : std::uint32_t {
    RGB  = 3,
    RGBA = 4,
};
/// A layout's channels, and so its bytes, a pixel.
constexpr std::uint32_t channels_of (PixelLayout layout) noexcept
{
    return static_cast<std::uint32_t>(layout);
}
/// The alpha the inverse color transform writes into an RGBA pixel.
constexpr std::uint8_t  COLOR_OPAQUE        = 255;

/// A SIMD target the kernels can be compiled for, each the bit Highway 1.2.0 gives it, so that a test or a measurement
/// names the target it asks for (IrisHtj2kTargets.cpp holds each equal to Highway's, and fails the build on a target
/// Highway compiles that this list lacks). BEST asks dynamic dispatch for the best target this CPU runs.
enum class SimdTarget : std::int64_t {
    BEST             = 0,
    AVX3_SPR         = 1LL << 4,
    AVX3_ZEN4        = 1LL << 6,
    AVX3_DL          = 1LL << 7,
    AVX3             = 1LL << 8,
    AVX2             = 1LL << 9,
    SSE4             = 1LL << 11,
    SSSE3            = 1LL << 12,
    SSE2             = 1LL << 14,
    SVE2_128         = 1LL << 18,
    SVE_256          = 1LL << 19,
    SVE2             = 1LL << 23,
    SVE              = 1LL << 24,
    NEON_BF16        = 1LL << 26,
    NEON             = 1LL << 28,
    NEON_WITHOUT_AES = 1LL << 29,
    RVV              = 1LL << 37,
    PPC10            = 1LL << 47,
    PPC9             = 1LL << 48,
    PPC8             = 1LL << 49,
    Z15              = 1LL << 50,
    Z14              = 1LL << 51,
    WASM_EMU256      = 1LL << 58,
    WASM             = 1LL << 59,
    EMU128           = 1LL << 61,
    SCALAR           = 1LL << 62,
};

/// A SIMD target this CPU runs that the kernels were compiled for, and its name in Highway's spelling.
struct RunnableTarget {
    SimdTarget  target = SimdTarget::BEST;
    std::string name;
};

/**
 * @brief Sets `targets` to each SIMD target the kernels were compiled for that this CPU runs, best first. RTM RoundTrip_01
 *
 * A test holds every kernel to its oracle on each of them, and a measurement reports which ran (FasterThanOpenJpeg_2.5).
 * @return Success; SIMD_ALLOCATION_FAILED when the list cannot be held, `targets` then empty.
 */
[[nodiscard]] Result simd_targets (std::vector<RunnableTarget>& targets) noexcept;

/**
 * @brief Makes every kernel dispatch to `target` from its next call, on every thread; SimdTarget::BEST dispatches to the
 * best runnable target again. For tests and per-target measurements: a decode running on another thread while the target changes may
 * run either target. RTM RoundTrip_01
 *
 * @param target A target simd_targets gives, or SimdTarget::BEST.
 * @return Success; SIMD_INVALID_ARGUMENT naming the target and its bit when it is neither BEST nor one simd_targets
 * gives, every runnable target then dispatched to again.
 */
[[nodiscard]] Result choose_simd_target (SimdTarget target) noexcept;

/**
 * @brief One tile-component of samples, transformed in place.
 *
 * Its samples are row-major with a row length of `width`. `x0` and `y0` are the tile-component's
 * origin in its component's coordinates (T.800 B.2, tcx0 and tcy0): their parity, and that of
 * each lower resolution's origin, decides whether a row or column starts with a low-pass or a
 * high-pass sample (T.800 F.3, i0's parity).
 *
 * After a forward transform of L levels the plane holds the subbands in Mallat order: each
 * level's region, starting from the whole plane, holds its low-pass rows above its high-pass
 * rows, and in every row its low-pass samples before its high-pass ones; the next level
 * transforms the low-low corner. Level k's region spans [ceil(x0 / 2^(k-1)), ceil((x0 + width) /
 * 2^(k-1))) across, and the same down.
 */
struct WaveletPlane {
    std::span<std::int32_t> samples;
    std::uint32_t           width   = 0;
    std::uint32_t           height  = 0;
    std::uint32_t           x0      = 0;
    std::uint32_t           y0      = 0;
};

/**
 * @brief The reversible 5/3 wavelet's forward transform (T.800 F.4.8, 2D_FDWT with 2D_SD):
 * at each level the vertical pass, then the horizontal one.
 *
 * @param plane The samples, transformed in place into the subbands described at WaveletPlane.
 * @param levels Decomposition levels, 0 to WAVELET_LEVELS_MAX; 0 leaves the plane unchanged.
 * @return Success; a failure with HeadersError::SIMD_INVALID_ARGUMENT naming the value when
 * `samples` holds fewer than width x height values or `levels` exceeds WAVELET_LEVELS_MAX, and
 * with HeadersError::SIMD_ALLOCATION_FAILED when the working rows cannot be allocated. The plane
 * is unchanged on failure only when the arguments were refused.
 */
[[nodiscard]] Result forward_reversible_53 (const WaveletPlane& plane, std::uint32_t levels) noexcept;

/**
 * @brief The reversible 5/3 wavelet's inverse (T.800 F.3.8, 2D_IDWT with 2D_SR): at each level,
 * from the lowest resolution up, the horizontal pass, then the vertical one. It returns exactly
 * the samples forward_reversible_53 was given.
 *
 * @param plane The subbands, in the layout forward_reversible_53 writes; reconstructed in place.
 * @param levels The decomposition levels the subbands were made with.
 * @return As forward_reversible_53.
 */
[[nodiscard]] Result inverse_reversible_53 (const WaveletPlane& plane, std::uint32_t levels) noexcept;

/**
 * @brief The reversible color transform (T.800 G.2.1) of 8-bit pixels, each level-shifted by
 * COLOR_LEVEL_SHIFT first (G.1.2): Y0 = floor((R + 2G + B) / 4), Y1 = B - G, Y2 = R - G.
 *
 * @param pixels Interleaved pixels, R, G and B first in each; an alpha channel is read past.
 * @param layout PixelLayout::RGB or PixelLayout::RGBA.
 * @param y0, y1, y2 The three components, one value a pixel; each holds at least
 * pixels.size() / channels_of(layout) values.
 * @return Success; a failure with HeadersError::SIMD_INVALID_ARGUMENT naming the value when
 * `layout` is neither RGB nor RGBA, `pixels` is not whole pixels, or a component is too short.
 */
[[nodiscard]] Result forward_reversible_color (std::span<const std::uint8_t> pixels, PixelLayout layout,
                                               std::span<std::int32_t> y0, std::span<std::int32_t> y1,
                                               std::span<std::int32_t> y2) noexcept;

/**
 * @brief The reversible color transform's inverse (T.800 G.2.2) and the inverse level shift:
 * G = Y0 - floor((Y1 + Y2) / 4), R = Y2 + G, B = Y1 + G, each plus COLOR_LEVEL_SHIFT and held
 * to 0..255, which a lossless stream never reaches past. A fourth channel is written COLOR_OPAQUE.
 *
 * @param y0, y1, y2 The three components, at least pixels.size() / channels_of(layout) values each.
 * @param pixels The interleaved pixels written.
 * @param layout PixelLayout::RGB or PixelLayout::RGBA.
 * @return As forward_reversible_color.
 */
[[nodiscard]] Result inverse_reversible_color (std::span<const std::int32_t> y0, std::span<const std::int32_t> y1,
                                               std::span<const std::int32_t> y2, std::span<std::uint8_t> pixels,
                                               PixelLayout layout) noexcept;

} // namespace SIMD

namespace Htj2k {

/// What a frame's main header says (T.800 A.5 and A.6).
struct FrameInfo {
    std::uint32_t width      = 0;
    std::uint32_t height     = 0;
    std::uint32_t components = 0;
    std::uint32_t bit_depth  = 0;
    std::uint32_t levels     = 0;   ///< Decomposition levels.
};

/**
 * @brief Reads a codestream's main header. RTM Codestream_01
 *
 * @param codestream The frame's codestream, from its SOC marker.
 * @param info Its size, components, depth and decomposition levels. Since each resolution lies in one precinct
 * of at most 2^15 samples a side, the width and height are each at most 32768.
 * @return Success; a failure with HeadersError::SIMD_INVALID_ARGUMENT naming the marker or field the header
 * breaks and its value, or one decode_frame refuses before its data: more than one tile, quality layer or
 * precinct a resolution, a subsampled component, a code block that is not HT, the 9/7 wavelet, quantization, or
 * COC, QCC, RGN, POC or PPM.
 */
[[nodiscard]] Result read_frame_info (std::span<const std::uint8_t> codestream, FrameInfo& info) noexcept;

/**
 * @brief Decodes a lossless HTJ2K frame (ITU-T T.814) to interleaved 8-bit pixels. RTM FrameDecode_01
 *
 * The frame is the subset whole-slide DICOM frames use: one tile in one tile-part, one quality layer, one
 * precinct a resolution, three 8-bit unsigned components joined by the reversible color transform, the 5/3
 * wavelet at any number of levels, any progression order, and HT code blocks of a cleanup pass alone. Each
 * thread keeps its working memory between frames.
 *
 * @param codestream The frame's codestream, from its SOC marker; zero bytes may follow its EOC.
 * @param pixels The frame's pixels, row after row, channels_of(layout) bytes a pixel: exactly width x height x
 * channels_of(layout) bytes for the width and height its SIZ declares (read_frame_info). A span of any other size is
 * refused, naming both sizes, before any working memory is sized from SIZ.
 * @param layout PixelLayout::RGB, or PixelLayout::RGBA with its alpha written COLOR_OPAQUE.
 * @return Success; a failure with HeadersError::SIMD_INVALID_ARGUMENT naming the marker, field or code block
 * the frame breaks or that lies outside the subset, or a pixel span of another size, or with
 * SIMD_ALLOCATION_FAILED when working memory cannot be had. On failure the pixels hold no defined values.
 */
[[nodiscard]] Result decode_frame (std::span<const std::uint8_t> codestream, std::span<std::uint8_t> pixels,
                                   SIMD::PixelLayout layout) noexcept;

} // namespace Htj2k

// ===================================================================================================
// Below what a caller writes (CONTRIBUTING.md rule 7): a helper the kernels, the frame decoder and the device layer
// share, so the region of a level is computed in one place.
// ===================================================================================================
namespace SIMD {
namespace Detail {

/**
 * @brief One axis of a region at 2^shift times coarser sampling (T.800 B.5): the samples [first, end) become
 * [ceil(first / 2^shift), ceil(end / 2^shift)). The wavelet's level k takes shift k - 1 (WaveletPlane), and
 * resolution r of a tile-component decomposed L times takes L - r.
 *
 * @param first, end The region's first sample and the one past its last, end at least first and below 2^63.
 * @param shift At most WAVELET_LEVELS_MAX.
 */
struct ResolutionRange { std::uint64_t first = 0, end = 0; };
[[nodiscard]] constexpr ResolutionRange resolution_range (std::uint64_t first, std::uint64_t end, std::uint32_t shift) noexcept
{
    const std::uint64_t scale = std::uint64_t{1} << shift;
    return {(first + scale - 1) / scale, (end + scale - 1) / scale};
}

} // namespace Detail
} // namespace SIMD
} // namespace Iris
#endif // IrisHtj2k_hpp
