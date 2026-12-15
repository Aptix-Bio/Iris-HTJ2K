/**
 * @file t800_oracle.hpp
 * @brief The T.800 oracle the reversible transforms are held to: the 5/3 wavelet (F.3.7, F.4.8) and the reversible
 * colour transform (G.1.2, G.2.1), written from the equations as they read.
 *
 * RTM Transform_01, Transform_02, Device_02, Device_04
 *
 * Shared by the CPU kernels' test (transforms_test.cpp) and the GPU stages' test (gpu_oracle_test.cpp), so both paths
 * are held to one oracle. The signal is extended by F.3.7's periodic symmetric extension through an index function,
 * every floor is an integer floor division, and the levels' regions come from B.5's ceilings.
 */
#ifndef IrisHtj2kT800Oracle_hpp
#define IrisHtj2kT800Oracle_hpp

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace T800Oracle {
using Samples = std::vector<std::int32_t>;

inline std::int64_t floor_div (std::int64_t value, std::int64_t by)
{
    const std::int64_t quotient = value / by;
    return (value % by != 0 && (value < 0) != (by < 0)) ? quotient - 1 : quotient;
}
inline std::int64_t ceil_div (std::int64_t value, std::int64_t by) { return -floor_div(-value, by); }

/// F.3.7: the index of the sample whole-sample symmetric extension puts at i, for a signal
/// spanning [i0, i1) of at least two samples.
inline std::int64_t extended_index (std::int64_t i, std::int64_t i0, std::int64_t i1)
{
    const std::int64_t period = 2 * (i1 - i0 - 1);
    const std::int64_t m = ((i - i0) % period + period) % period;
    return i0 + std::min(m, period - m);
}

/// F.4.8.2 (1D_SD) on X spanning [i0, i0 + X.size()), returning the low-pass samples then the
/// high-pass ones.
inline Samples oracle_1d (const Samples& x, std::int64_t i0)
{
    const std::int64_t n = static_cast<std::int64_t>(x.size()), i1 = i0 + n;
    if (n == 1) return {i0 % 2 == 0 ? x[0] : 2 * x[0]};
    const auto at = [&x, i0, i1](std::int64_t i) { return static_cast<std::int64_t>(x[static_cast<std::size_t>(extended_index(i, i0, i1) - i0)]); };
    std::vector<std::int64_t> y(static_cast<std::size_t>(n + 4));   // Y(i) at y[i - i0 + 2], i0 - 2 <= i < i1 + 2
    const auto slot = [i0](std::int64_t i) { return static_cast<std::size_t>(i - i0 + 2); };
    for (std::int64_t i = i0 - 1; i < i1 + 1; ++i)
        if (i % 2 != 0) y[slot(i)] = at(i) - floor_div(at(i - 1) + at(i + 1), 2);
    for (std::int64_t i = i0; i < i1; ++i)
        if (i % 2 == 0) y[slot(i)] = at(i) + floor_div(y[slot(i - 1)] + y[slot(i + 1)] + 2, 4);
    Samples low, high;
    for (std::int64_t i = i0; i < i1; ++i) ((i % 2 == 0) ? low : high).push_back(static_cast<std::int32_t>(y[slot(i)]));
    low.insert(low.end(), high.begin(), high.end());
    return low;
}

/// F.4.8: every level's columns, then its rows, over B.5's regions.
inline Samples oracle_2d (Samples plane, std::uint32_t width, std::uint32_t height, std::int64_t x0, std::int64_t y0, std::uint32_t levels)
{
    for (std::uint32_t level = 1; level <= levels; ++level) {
        const std::int64_t scale = std::int64_t{1} << (level - 1);
        const std::int64_t ax = ceil_div(x0, scale), bx = ceil_div(x0 + width, scale);
        const std::int64_t ay = ceil_div(y0, scale), by = ceil_div(y0 + height, scale);
        const std::int64_t w = bx - ax, h = by - ay;
        if (w == 0 || h == 0) continue;
        for (std::int64_t x = 0; x < w; ++x) {
            Samples column;
            for (std::int64_t y = 0; y < h; ++y) column.push_back(plane[static_cast<std::size_t>(y * width + x)]);
            const Samples out = oracle_1d(column, ay);
            for (std::int64_t y = 0; y < h; ++y) plane[static_cast<std::size_t>(y * width + x)] = out[static_cast<std::size_t>(y)];
        }
        for (std::int64_t y = 0; y < h; ++y) {
            // Explicit, since the iterator's difference_type is 32 bits on wasm32.
            const auto row = plane.begin() + static_cast<std::ptrdiff_t>(y * width);
            const Samples out = oracle_1d(Samples(row, row + static_cast<std::ptrdiff_t>(w)), ax);
            std::copy(out.begin(), out.end(), row);
        }
    }
    return plane;
}

/// G.1.2 and G.2.1 as written.
inline void oracle_colour (std::int64_t r, std::int64_t g, std::int64_t b, std::int32_t (&y)[3])
{
    r -= 128; g -= 128; b -= 128;
    y[0] = static_cast<std::int32_t>(floor_div(r + 2 * g + b, 4));
    y[1] = static_cast<std::int32_t>(b - g);
    y[2] = static_cast<std::int32_t>(r - g);
}


} // namespace T800Oracle
#endif // IrisHtj2kT800Oracle_hpp
