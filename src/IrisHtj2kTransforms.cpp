/**
 * @file IrisHtj2kTransforms.cpp
 * @brief The HTJ2K codec's CPU kernels in Highway: the reversible 5/3 wavelet and the reversible
 * color transform.
 *
 * RTM Transform_01, Transform_02
 *
 * The wavelet lifts each row or column as two arrays, its low-pass (even) samples and its
 * high-pass (odd) samples, each with one slot before and after it. Those slots hold T.800's
 * whole-sample symmetric extension (F.3.7) of the signal at its two ends, so every sample, the
 * edges included, is lifted by the same vector code, and the arrays are padded to whole vectors
 * so no lane is handled apart. A step reads only the other array, so each loop has no carried
 * dependency. Floor division is an arithmetic right shift (Highway's ShiftRight on signed lanes),
 * never a division, which would round a negative value toward zero.
 *
 * Compiled for every attainable target (foreach_target.h) and chosen at run time (HWY_DYNAMIC_DISPATCH), so a
 * build for a baseline CPU runs its widest vectors on the CPU it finds (DynamicDispatch_1.4).
 *
 * Moved 2026-12-12 (KernelsMoved_1.2) from Iris-Headers, where they were written as
 * priv/IrisSIMDHtj2k.hpp, src/IrisSIMDHtj2k.cpp and tests/simd_htj2k_test.cpp (merged in its commit
 * ce9b5ee73adc8260567c3ac2e5808fb80accf4ab, whose history records their red and green runs), with their names,
 * these banners and their requirement IDs (its rows Simd 01 and Simd 02) changed. Their arithmetic is as moved; since
 * the move, each kernel is compiled for every attainable target and exported without noexcept to Highway's dispatch
 * tables, and called through HWY_DYNAMIC_DISPATCH in place of HWY_STATIC_DISPATCH (DynamicDispatch_1.4); a level's
 * width and height are converted to size_t explicitly, since size_t is 32 bits on wasm32; and a level's region comes
 * from Detail::resolution_range in IrisHtj2k.hpp, which the device layer's inverse wavelet shares.
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#ifndef HWY_COMPILE_ALL_ATTAINABLE
#define HWY_COMPILE_ALL_ATTAINABLE
#endif
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "IrisHtj2kTransforms.cpp"
#include <hwy/foreach_target.h>   // must come before highway.h

#include "IrisHtj2k.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <string>

#include "hwy/aligned_allocator.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace Iris {
namespace SIMD {
namespace HWY_NAMESPACE {
namespace {   // file-local, as CONTRIBUTING.md rule 7 asks: no other source's helper can meet these
namespace hn = hwy::HWY_NAMESPACE;
using D32 = hn::ScalableTag<std::int32_t>;
using D8  = hn::Rebind<std::uint8_t, D32>;

/// A row of `samples` split into its two halves: each half's length rounded up to whole
/// vectors (`pairs`), the values a half's array holds with its two extension slots (`half`), and
/// the interleaved copy's length, whole vector pairs (`interleaved`).
struct RowLayout { std::size_t pairs, half, interleaved; };
inline RowLayout row_layout (std::size_t samples) noexcept
{
    const std::size_t lanes = hn::Lanes(D32());
    const std::size_t pairs = (samples + 2 * lanes - 1) / (2 * lanes) * lanes;
    return {pairs, pairs + 2, 2 * pairs};
}
/// The scratch one row's transform takes: its interleaved copy, then its two halves.
inline std::size_t row_values (std::size_t samples) noexcept
{
    const RowLayout layout = row_layout(samples);
    return layout.interleaved + 2 * layout.half;
}

/// The low-pass and high-pass counts of a signal of `n` samples whose first is odd (`odd`)
/// or even (T.800 F.3: i0's parity).
struct Split { std::size_t low, high; };
inline Split split_of (std::size_t n, bool odd) noexcept
{
    const std::size_t low = odd ? n / 2 : (n + 1) / 2;
    return {low, n - low};
}

/// The predict step over whole vectors: each high-pass sample less the floor of the mean of its
/// two low-pass neighbors, which are E[k] and E[k + 1] for an even first sample, E[k - 1] and
/// E[k] for an odd one. `sign` is -1 forward and +1 inverse.
template <int Sign>
inline void predict (std::int32_t* HWY_RESTRICT low, std::int32_t* HWY_RESTRICT high, std::size_t count, bool odd) noexcept
{
    const D32 d;
    const std::ptrdiff_t left = odd ? -1 : 0;
    for (std::size_t k = 0; k < count; k += hn::Lanes(d)) {
        const auto sum = hn::Add(hn::LoadU(d, low + static_cast<std::ptrdiff_t>(k) + left),
                                 hn::LoadU(d, low + static_cast<std::ptrdiff_t>(k) + left + 1));
        const auto step = hn::ShiftRight<1>(sum);
        const auto value = hn::LoadU(d, high + k);
        hn::StoreU(Sign < 0 ? hn::Sub(value, step) : hn::Add(value, step), d, high + k);
    }
}

/// The update step over whole vectors: each low-pass sample plus the floor of a quarter of its
/// two high-pass neighbors and 2, which are H[k - 1] and H[k] for an even first sample, H[k] and
/// H[k + 1] for an odd one. `sign` is +1 forward and -1 inverse.
template <int Sign>
inline void update (std::int32_t* HWY_RESTRICT low, const std::int32_t* HWY_RESTRICT high, std::size_t count, bool odd) noexcept
{
    const D32 d;
    const std::ptrdiff_t left = odd ? 0 : -1;
    const auto two = hn::Set(d, 2);
    for (std::size_t k = 0; k < count; k += hn::Lanes(d)) {
        const auto sum = hn::Add(hn::Add(hn::LoadU(d, high + static_cast<std::ptrdiff_t>(k) + left),
                                         hn::LoadU(d, high + static_cast<std::ptrdiff_t>(k) + left + 1)), two);
        const auto step = hn::ShiftRight<2>(sum);
        const auto value = hn::LoadU(d, low + k);
        hn::StoreU(Sign > 0 ? hn::Add(value, step) : hn::Sub(value, step), d, low + k);
    }
}

/// The extension slots of a low-pass or high-pass half (F.3.7), each an element of `width` values
/// (1 for a row's samples, a row's pitch for a stack of rows): the element before the half is its
/// first, and the element past its end is its last, the ones whole-sample symmetric extension
/// places there.
inline void extend (std::int32_t* half, std::size_t count, std::size_t width) noexcept
{
    std::memcpy(half - width, half, width * sizeof(std::int32_t));
    std::memcpy(half + count * width, half + (count - 1) * width, width * sizeof(std::int32_t));
}

/// One row's forward 1D transform (T.800 F.4.8.2, 1D_SD), in place: low-pass samples first.
/// `scratch` holds row_values(n) values.
void forward_row (std::int32_t* row, std::size_t n, bool odd, std::int32_t* scratch) noexcept
{
    if (n == 1) {                                    // F.4.8.2: a lone odd sample is doubled
        if (odd) row[0] *= 2;
        return;
    }
    const D32 d;
    const std::size_t lanes = hn::Lanes(d);
    const RowLayout layout = row_layout(n);
    std::int32_t* interleaved = scratch;
    std::int32_t* low = scratch + layout.interleaved + 1;
    std::int32_t* high = low + layout.half;
    std::fill(interleaved, interleaved + layout.interleaved, 0);
    std::memcpy(interleaved, row, n * sizeof(std::int32_t));
    std::int32_t* first = odd ? high : low;
    std::int32_t* second = odd ? low : high;
    for (std::size_t at = 0, pair = 0; at < n; at += 2 * lanes, pair += lanes) {
        hn::Vec<D32> a, b;
        hn::LoadInterleaved2(d, interleaved + at, a, b);
        hn::StoreU(a, d, first + pair);
        hn::StoreU(b, d, second + pair);
    }
    const Split split = split_of(n, odd);
    extend(low, split.low, 1);
    predict<-1>(low, high, split.high, odd);
    extend(high, split.high, 1);
    update<+1>(low, high, split.low, odd);
    std::memcpy(row, low, split.low * sizeof(std::int32_t));
    std::memcpy(row + split.low, high, split.high * sizeof(std::int32_t));
}

/// One row's inverse 1D transform (T.800 F.3.8, 1D_SR), in place: low-pass samples first in.
void inverse_row (std::int32_t* row, std::size_t n, bool odd, std::int32_t* scratch) noexcept
{
    if (n == 1) {                                    // F.3.8: a lone odd sample is halved, exactly
        if (odd) row[0] >>= 1;
        return;
    }
    const D32 d;
    const std::size_t lanes = hn::Lanes(d);
    const RowLayout layout = row_layout(n);
    std::int32_t* interleaved = scratch;
    std::int32_t* low = scratch + layout.interleaved + 1;
    std::int32_t* high = low + layout.half;
    const Split split = split_of(n, odd);
    std::fill(low, low + layout.pairs, 0);
    std::fill(high, high + layout.pairs, 0);
    std::memcpy(low, row, split.low * sizeof(std::int32_t));
    std::memcpy(high, row + split.low, split.high * sizeof(std::int32_t));
    extend(high, split.high, 1);
    update<-1>(low, high, split.low, odd);
    extend(low, split.low, 1);
    predict<+1>(low, high, split.high, odd);
    const std::int32_t* first = odd ? high : low;
    const std::int32_t* second = odd ? low : high;
    for (std::size_t at = 0, pair = 0; at < n; at += 2 * lanes, pair += lanes)
        hn::StoreInterleaved2(hn::LoadU(d, first + pair), hn::LoadU(d, second + pair), d, interleaved + at);
    std::memcpy(row, interleaved, n * sizeof(std::int32_t));
}

/// A region's rows as two stacks of rows, low-pass and high-pass, each row `width` values padded
/// to whole vectors, with an extension row before and after each stack.
struct RowStacks {
    std::int32_t* low;     // row 0 of the low-pass stack; row -1 its extension
    std::int32_t* high;
    std::size_t   pitch;   // values a scratch row holds
};

/// Every column of a stack's row pair lifted together: the predict and update steps of 1D_SD or
/// 1D_SR applied across the region's width, a vector of columns at a time.
template <int Sign>
inline void predict_rows (const RowStacks& stacks, std::size_t count, bool odd) noexcept
{
    const D32 d;
    const std::ptrdiff_t left = odd ? -1 : 0, pitch = static_cast<std::ptrdiff_t>(stacks.pitch);
    for (std::size_t k = 0; k < count; ++k) {
        const std::int32_t* a = stacks.low + (static_cast<std::ptrdiff_t>(k) + left) * pitch;
        const std::int32_t* b = a + pitch;
        std::int32_t* h = stacks.high + static_cast<std::ptrdiff_t>(k) * pitch;
        for (std::size_t x = 0; x < stacks.pitch; x += hn::Lanes(d)) {
            const auto step = hn::ShiftRight<1>(hn::Add(hn::Load(d, a + x), hn::Load(d, b + x)));
            const auto value = hn::Load(d, h + x);
            hn::Store(Sign < 0 ? hn::Sub(value, step) : hn::Add(value, step), d, h + x);
        }
    }
}
template <int Sign>
inline void update_rows (const RowStacks& stacks, std::size_t count, bool odd) noexcept
{
    const D32 d;
    const std::ptrdiff_t left = odd ? 0 : -1, pitch = static_cast<std::ptrdiff_t>(stacks.pitch);
    const auto two = hn::Set(d, 2);
    for (std::size_t k = 0; k < count; ++k) {
        const std::int32_t* a = stacks.high + (static_cast<std::ptrdiff_t>(k) + left) * pitch;
        const std::int32_t* b = a + pitch;
        std::int32_t* l = stacks.low + static_cast<std::ptrdiff_t>(k) * pitch;
        for (std::size_t x = 0; x < stacks.pitch; x += hn::Lanes(d)) {
            const auto step = hn::ShiftRight<2>(hn::Add(hn::Add(hn::Load(d, a + x), hn::Load(d, b + x)), two));
            const auto value = hn::Load(d, l + x);
            hn::Store(Sign > 0 ? hn::Add(value, step) : hn::Sub(value, step), d, l + x);
        }
    }
}

/// The pitch of a region `width` values wide: whole vectors.
inline std::size_t pitch_of (std::size_t width) noexcept
{
    const std::size_t lanes = hn::Lanes(D32());
    return (width + lanes - 1) / lanes * lanes;
}

/// A lone row of an odd-first column signal doubled (forward) or halved (inverse), a vector of
/// columns at a time; the row is copied through `scratch` so the tail is a whole vector too.
template <int Sign>
void scale_row (std::int32_t* row, std::size_t width, std::int32_t* scratch) noexcept
{
    const D32 d;
    const std::size_t pitch = pitch_of(width);
    std::fill(scratch, scratch + pitch, 0);
    std::memcpy(scratch, row, width * sizeof(std::int32_t));
    for (std::size_t x = 0; x < pitch; x += hn::Lanes(d)) {
        const auto value = hn::LoadU(d, scratch + x);
        hn::StoreU(Sign > 0 ? hn::ShiftLeft<1>(value) : hn::ShiftRight<1>(value), d, scratch + x);
    }
    std::memcpy(row, scratch, width * sizeof(std::int32_t));
}

/// The rows of a region `width` x `height` at `rows` (row length `stride`) split into stacks in
/// `scratch` (aligned, see stack_values) and lifted vertically, forward (1D_SD on every column).
void forward_columns (std::int32_t* rows, std::size_t stride, std::size_t width, std::size_t height, bool odd,
                      std::int32_t* scratch) noexcept
{
    if (height == 1) {
        if (odd) scale_row<+1>(rows, width, scratch);
        return;
    }
    const std::size_t pitch = pitch_of(width);
    const Split split = split_of(height, odd);
    const RowStacks stacks {.low = scratch + pitch, .high = scratch + (split.low + 3) * pitch, .pitch = pitch};
    std::fill(scratch, scratch + (height + 4) * pitch, 0);
    for (std::size_t y = 0; y < height; ++y) {
        const bool is_low = ((y & 1U) == 0) != odd;
        std::int32_t* to = (is_low ? stacks.low : stacks.high) + (y / 2) * pitch;
        std::memcpy(to, rows + y * stride, width * sizeof(std::int32_t));
    }
    extend(stacks.low, split.low, pitch);
    predict_rows<-1>(stacks, split.high, odd);
    extend(stacks.high, split.high, pitch);
    update_rows<+1>(stacks, split.low, odd);
    for (std::size_t y = 0; y < split.low; ++y)
        std::memcpy(rows + y * stride, stacks.low + y * pitch, width * sizeof(std::int32_t));
    for (std::size_t y = 0; y < split.high; ++y)
        std::memcpy(rows + (split.low + y) * stride, stacks.high + y * pitch, width * sizeof(std::int32_t));
}

/// The inverse: the low-pass rows above the high-pass rows in, the interleaved rows out (1D_SR).
void inverse_columns (std::int32_t* rows, std::size_t stride, std::size_t width, std::size_t height, bool odd,
                      std::int32_t* scratch) noexcept
{
    if (height == 1) {
        if (odd) scale_row<-1>(rows, width, scratch);
        return;
    }
    const std::size_t pitch = pitch_of(width);
    const Split split = split_of(height, odd);
    const RowStacks stacks {.low = scratch + pitch, .high = scratch + (split.low + 3) * pitch, .pitch = pitch};
    std::fill(scratch, scratch + (height + 4) * pitch, 0);
    for (std::size_t y = 0; y < split.low; ++y)
        std::memcpy(stacks.low + y * pitch, rows + y * stride, width * sizeof(std::int32_t));
    for (std::size_t y = 0; y < split.high; ++y)
        std::memcpy(stacks.high + y * pitch, rows + (split.low + y) * stride, width * sizeof(std::int32_t));
    extend(stacks.high, split.high, pitch);
    update_rows<-1>(stacks, split.low, odd);
    extend(stacks.low, split.low, pitch);
    predict_rows<+1>(stacks, split.high, odd);
    for (std::size_t y = 0; y < height; ++y) {
        const bool is_low = ((y & 1U) == 0) != odd;
        const std::int32_t* from = (is_low ? stacks.low : stacks.high) + (y / 2) * pitch;
        std::memcpy(rows + y * stride, from, width * sizeof(std::int32_t));
    }
}

/// The values the column stacks of a region of `width` x `height` take, and a row's scratch.
inline std::size_t stack_values (std::size_t width, std::size_t height) noexcept
{
    return std::max((height + 4) * pitch_of(width), row_values(width));
}

// Level k's region (WaveletPlane) is the plane's at 2^(k-1) times coarser sampling.
void forward_53 (const WaveletPlane& plane, std::uint32_t levels, std::int32_t* scratch)
{
    for (std::uint32_t level = 1; level <= levels; ++level) {
        const Detail::ResolutionRange across = Detail::resolution_range(plane.x0, std::uint64_t{plane.x0} + plane.width, level - 1);
        const Detail::ResolutionRange down = Detail::resolution_range(plane.y0, std::uint64_t{plane.y0} + plane.height, level - 1);
        // A level's span lies within the plane, whose sides are 32-bit, so each fits a size_t on every target.
        const auto width = static_cast<std::size_t>(across.end - across.first), height = static_cast<std::size_t>(down.end - down.first);
        if (width == 0 || height == 0) continue;
        forward_columns(plane.samples.data(), plane.width, width, height, (down.first & 1U) != 0, scratch);
        for (std::size_t y = 0; y < height; ++y)
            forward_row(plane.samples.data() + y * plane.width, width, (across.first & 1U) != 0, scratch);
    }
}

void inverse_53 (const WaveletPlane& plane, std::uint32_t levels, std::int32_t* scratch)
{
    for (std::uint32_t level = levels; level >= 1; --level) {
        const Detail::ResolutionRange across = Detail::resolution_range(plane.x0, std::uint64_t{plane.x0} + plane.width, level - 1);
        const Detail::ResolutionRange down = Detail::resolution_range(plane.y0, std::uint64_t{plane.y0} + plane.height, level - 1);
        // A level's span lies within the plane, whose sides are 32-bit, so each fits a size_t on every target.
        const auto width = static_cast<std::size_t>(across.end - across.first), height = static_cast<std::size_t>(down.end - down.first);
        if (width == 0 || height == 0) continue;
        for (std::size_t y = 0; y < height; ++y)
            inverse_row(plane.samples.data() + y * plane.width, width, (across.first & 1U) != 0, scratch);
        inverse_columns(plane.samples.data(), plane.width, width, height, (down.first & 1U) != 0, scratch);
    }
}

/// One vector of pixels' forward color transform: `pixels` holds Lanes(D32) whole pixels.
template <PixelLayout Layout>
inline void forward_color_block (const std::uint8_t* pixels, std::int32_t* y0, std::int32_t* y1, std::int32_t* y2) noexcept
{
    const D32 d;
    const D8 d8;
    hn::Vec<D8> r8, g8, b8, a8;
    if constexpr (Layout == PixelLayout::RGBA) hn::LoadInterleaved4(d8, pixels, r8, g8, b8, a8);
    else hn::LoadInterleaved3(d8, pixels, r8, g8, b8);
    const auto shift = hn::Set(d, COLOR_LEVEL_SHIFT);
    const auto r = hn::Sub(hn::PromoteTo(d, r8), shift);
    const auto g = hn::Sub(hn::PromoteTo(d, g8), shift);
    const auto b = hn::Sub(hn::PromoteTo(d, b8), shift);
    hn::StoreU(hn::ShiftRight<2>(hn::Add(hn::Add(r, hn::Add(g, g)), b)), d, y0);
    hn::StoreU(hn::Sub(b, g), d, y1);
    hn::StoreU(hn::Sub(r, g), d, y2);
}

/// One vector of pixels' inverse color transform.
template <PixelLayout Layout>
inline void inverse_color_block (const std::int32_t* y0, const std::int32_t* y1, const std::int32_t* y2, std::uint8_t* pixels) noexcept
{
    const D32 d;
    const D8 d8;
    const auto c0 = hn::LoadU(d, y0), c1 = hn::LoadU(d, y1), c2 = hn::LoadU(d, y2);
    const auto g = hn::Sub(c0, hn::ShiftRight<2>(hn::Add(c1, c2)));
    const auto shift = hn::Set(d, COLOR_LEVEL_SHIFT);
    const auto r8 = hn::DemoteTo(d8, hn::Add(hn::Add(c2, g), shift));   // saturating: held to 0..255
    const auto g8 = hn::DemoteTo(d8, hn::Add(g, shift));
    const auto b8 = hn::DemoteTo(d8, hn::Add(hn::Add(c1, g), shift));
    if constexpr (Layout == PixelLayout::RGBA) hn::StoreInterleaved4(r8, g8, b8, hn::Set(d8, COLOR_OPAQUE), d8, pixels);
    else hn::StoreInterleaved3(r8, g8, b8, d8, pixels);
}

/// Every pixel, a vector at a time; the last partial vector through a zeroed copy.
template <PixelLayout Layout>
void forward_color (const std::uint8_t* pixels, std::size_t count, std::int32_t* y0, std::int32_t* y1, std::int32_t* y2) noexcept
{
    constexpr std::uint32_t CHANNELS = channels_of(Layout);
    const std::size_t lanes = hn::Lanes(D32()), whole = count - count % lanes;
    for (std::size_t at = 0; at < whole; at += lanes)
        forward_color_block<Layout>(pixels + at * CHANNELS, y0 + at, y1 + at, y2 + at);
    if (whole == count) return;
    const std::size_t rest = count - whole;
    HWY_ALIGN std::uint8_t in[hn::MaxLanes(D32()) * CHANNELS] = {};
    HWY_ALIGN std::int32_t out[3][hn::MaxLanes(D32())] = {};
    std::memcpy(in, pixels + whole * CHANNELS, rest * CHANNELS);
    forward_color_block<Layout>(in, out[0], out[1], out[2]);
    std::memcpy(y0 + whole, out[0], rest * sizeof(std::int32_t));
    std::memcpy(y1 + whole, out[1], rest * sizeof(std::int32_t));
    std::memcpy(y2 + whole, out[2], rest * sizeof(std::int32_t));
}

template <PixelLayout Layout>
void inverse_color (const std::int32_t* y0, const std::int32_t* y1, const std::int32_t* y2, std::uint8_t* pixels, std::size_t count) noexcept
{
    constexpr std::uint32_t CHANNELS = channels_of(Layout);
    const std::size_t lanes = hn::Lanes(D32()), whole = count - count % lanes;
    for (std::size_t at = 0; at < whole; at += lanes)
        inverse_color_block<Layout>(y0 + at, y1 + at, y2 + at, pixels + at * CHANNELS);
    if (whole == count) return;
    const std::size_t rest = count - whole;
    HWY_ALIGN std::int32_t in[3][hn::MaxLanes(D32())] = {};
    HWY_ALIGN std::uint8_t out[hn::MaxLanes(D32()) * CHANNELS] = {};
    std::memcpy(in[0], y0 + whole, rest * sizeof(std::int32_t));
    std::memcpy(in[1], y1 + whole, rest * sizeof(std::int32_t));
    std::memcpy(in[2], y2 + whole, rest * sizeof(std::int32_t));
    inverse_color_block<Layout>(in[0], in[1], in[2], out);
    std::memcpy(pixels + whole * CHANNELS, out, rest * CHANNELS);
}

void forward_color_rgb (const std::uint8_t* p, std::size_t n, std::int32_t* a, std::int32_t* b, std::int32_t* c) { forward_color<PixelLayout::RGB>(p, n, a, b, c); }
void forward_color_rgba (const std::uint8_t* p, std::size_t n, std::int32_t* a, std::int32_t* b, std::int32_t* c) { forward_color<PixelLayout::RGBA>(p, n, a, b, c); }
void inverse_color_rgb (const std::int32_t* a, const std::int32_t* b, const std::int32_t* c, std::uint8_t* p, std::size_t n) { inverse_color<PixelLayout::RGB>(a, b, c, p, n); }
void inverse_color_rgba (const std::int32_t* a, const std::int32_t* b, const std::int32_t* c, std::uint8_t* p, std::size_t n) { inverse_color<PixelLayout::RGBA>(a, b, c, p, n); }
std::size_t scratch_values (std::size_t width, std::size_t height) { return stack_values(width, height); }

} // namespace
} // namespace HWY_NAMESPACE
} // namespace SIMD
} // namespace Iris
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace Iris {
namespace SIMD {
HWY_EXPORT(forward_53);
HWY_EXPORT(inverse_53);
HWY_EXPORT(forward_color_rgb);
HWY_EXPORT(forward_color_rgba);
HWY_EXPORT(inverse_color_rgb);
HWY_EXPORT(inverse_color_rgba);
HWY_EXPORT(scratch_values);
namespace {
Result refused (const std::string& message) noexcept
{
    return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT, message);
}

/// The plane's arguments checked: enough samples for its rows, and no more levels than T.800 allows.
Result check_plane (const WaveletPlane& plane, std::uint32_t levels) noexcept
{
    const std::uint64_t needed = std::uint64_t{plane.width} * plane.height;
    if (plane.samples.size() < needed)
        return refused("a wavelet plane of " + std::to_string(plane.width) + " x " + std::to_string(plane.height) + " needs " +
                       std::to_string(needed) + " samples; " + std::to_string(plane.samples.size()) + " were given");
    if (levels > WAVELET_LEVELS_MAX)
        return refused("a wavelet of " + std::to_string(levels) + " levels; T.800 allows at most " + std::to_string(WAVELET_LEVELS_MAX));
    return Result::success();
}

/// The working memory of the plane's largest (first) level, aligned for whole-vector loads.
template <std::invocable<std::int32_t*> Transform>
Result with_scratch (const WaveletPlane& plane, std::uint32_t levels, Transform&& transform) noexcept
{
    const Result checked = check_plane(plane, levels);
    if (checked.failed() || levels == 0 || plane.width == 0 || plane.height == 0) return checked;
    const std::size_t values = HWY_DYNAMIC_DISPATCH(scratch_values)(plane.width, plane.height);
    const auto scratch = hwy::AllocateAligned<std::int32_t>(values);   // null, not a throw, when refused
    if (!scratch)
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED,
                               "the wavelet's working rows for a plane of " + std::to_string(plane.width) + " x " +
                               std::to_string(plane.height) + " (" + std::to_string(values) + " values) could not be allocated");
    transform(scratch.get());
    return Result::success();
}

/// The color transform's arguments checked; the pixel count through `count`.
Result check_color (std::size_t bytes, PixelLayout layout, std::size_t components, std::size_t& count) noexcept
{
    const std::uint32_t channels = channels_of(layout);
    if (layout != PixelLayout::RGB && layout != PixelLayout::RGBA)
        return refused("a color transform of " + std::to_string(channels) + " channels; " + std::to_string(channels_of(PixelLayout::RGB)) +
                       " (RGB) or " + std::to_string(channels_of(PixelLayout::RGBA)) + " (RGBA)");
    if (bytes % channels != 0)
        return refused(std::to_string(bytes) + " bytes are not whole pixels of " + std::to_string(channels) + " channels");
    count = bytes / channels;
    if (components < count)
        return refused("a color component of " + std::to_string(components) + " values for " + std::to_string(count) + " pixels");
    return Result::success();
}
} // namespace

// RTM Transform_01
Result forward_reversible_53 (const WaveletPlane& plane, std::uint32_t levels) noexcept
{
    return with_scratch(plane, levels, [&plane, levels](std::int32_t* scratch) {
        HWY_DYNAMIC_DISPATCH(forward_53)(plane, levels, scratch);
    });
}

// RTM Transform_01
Result inverse_reversible_53 (const WaveletPlane& plane, std::uint32_t levels) noexcept
{
    return with_scratch(plane, levels, [&plane, levels](std::int32_t* scratch) {
        HWY_DYNAMIC_DISPATCH(inverse_53)(plane, levels, scratch);
    });
}

// RTM Transform_02
Result forward_reversible_color (std::span<const std::uint8_t> pixels, PixelLayout layout, std::span<std::int32_t> y0,
                                 std::span<std::int32_t> y1, std::span<std::int32_t> y2) noexcept
{
    std::size_t count = 0;
    const Result checked = check_color(pixels.size(), layout, std::min({y0.size(), y1.size(), y2.size()}), count);
    if (checked.failed()) return checked;
    if (layout == PixelLayout::RGBA) HWY_DYNAMIC_DISPATCH(forward_color_rgba)(pixels.data(), count, y0.data(), y1.data(), y2.data());
    else HWY_DYNAMIC_DISPATCH(forward_color_rgb)(pixels.data(), count, y0.data(), y1.data(), y2.data());
    return Result::success();
}

// RTM Transform_02
Result inverse_reversible_color (std::span<const std::int32_t> y0, std::span<const std::int32_t> y1,
                                 std::span<const std::int32_t> y2, std::span<std::uint8_t> pixels, PixelLayout layout) noexcept
{
    std::size_t count = 0;
    const Result checked = check_color(pixels.size(), layout, std::min({y0.size(), y1.size(), y2.size()}), count);
    if (checked.failed()) return checked;
    if (layout == PixelLayout::RGBA) HWY_DYNAMIC_DISPATCH(inverse_color_rgba)(y0.data(), y1.data(), y2.data(), pixels.data(), count);
    else HWY_DYNAMIC_DISPATCH(inverse_color_rgb)(y0.data(), y1.data(), y2.data(), pixels.data(), count);
    return Result::success();
}
} // namespace SIMD
} // namespace Iris
#endif // HWY_ONCE
