/**
 * @file transforms_test.cpp
 * @brief The HTJ2K kernels in Iris::SIMD against T.800's equations.
 *
 * RTM Transform_01, Transform_02
 *
 * The oracle here is written from ITU-T T.800 as its equations read, apart from the kernels'
 * lifting arrays: the signal is extended by F.3.7's periodic symmetric extension through an index
 * function, every floor is an integer floor division, and the levels' regions come from B.5's
 * ceilings. The known answers were worked by hand from F.4.8.2 and G.2, and each one is chosen so
 * that a division rounding toward zero, in place of the floor, gives another value.
 *
 * Built with the library's tests (IRIS_HTJ2K_BUILD_TESTS, on by default in a standalone build).
 *
 * Moved 2026-12-12 (KernelsMoved_1.2) from Iris-Headers, where they were written as
 * priv/IrisSIMDHtj2k.hpp, src/IrisSIMDHtj2k.cpp and tests/simd_htj2k_test.cpp (merged in its commit
 * ce9b5ee73adc8260567c3ac2e5808fb80accf4ab, whose history records their red and green runs), unchanged
 * apart from their names, these banners and their requirement IDs (Simd_01 and Simd_02 there).
 */
#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "IrisHtj2k.hpp"

using Iris::SIMD::COLOUR_CHANNELS_RGB;
using Iris::SIMD::COLOUR_CHANNELS_RGBA;
using Iris::SIMD::COLOUR_OPAQUE;

namespace {
using Samples = std::vector<std::int32_t>;

std::int64_t floor_div (std::int64_t value, std::int64_t by)
{
    const std::int64_t quotient = value / by;
    return (value % by != 0 && (value < 0) != (by < 0)) ? quotient - 1 : quotient;
}
std::int64_t ceil_div (std::int64_t value, std::int64_t by) { return -floor_div(-value, by); }

/// F.3.7: the index of the sample whole-sample symmetric extension puts at i, for a signal
/// spanning [i0, i1) of at least two samples.
std::int64_t extended_index (std::int64_t i, std::int64_t i0, std::int64_t i1)
{
    const std::int64_t period = 2 * (i1 - i0 - 1);
    const std::int64_t m = ((i - i0) % period + period) % period;
    return i0 + std::min(m, period - m);
}

/// F.4.8.2 (1D_SD) on X spanning [i0, i0 + X.size()), returning the low-pass samples then the
/// high-pass ones.
Samples oracle_1d (const Samples& x, std::int64_t i0)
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
Samples oracle_2d (Samples plane, std::uint32_t width, std::uint32_t height, std::int64_t x0, std::int64_t y0, std::uint32_t levels)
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
            const auto row = plane.begin() + y * width;
            const Samples out = oracle_1d(Samples(row, row + w), ax);
            std::copy(out.begin(), out.end(), row);
        }
    }
    return plane;
}

Samples random_samples (std::size_t count, std::uint32_t seed)
{
    std::mt19937 draw(seed);
    std::uniform_int_distribution<std::int32_t> level_shifted(-128, 127);
    Samples samples(count);
    for (auto& sample : samples) sample = level_shifted(draw);
    return samples;
}

struct Shape { std::uint32_t width, height; };
constexpr Shape SHAPES[] = {{1, 1}, {2, 1}, {1, 2}, {2, 2}, {3, 5}, {7, 1}, {1, 7}, {8, 8}, {13, 9}, {64, 3}, {240, 17}, {257, 31}};
struct Origin { std::uint32_t x0, y0; };
constexpr Origin ORIGINS[] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {3, 5}, {240, 481}};
constexpr std::uint32_t LEVELS[] = {1, 2, 3, 5};

Samples forward (Samples samples, Shape shape, Origin origin, std::uint32_t levels)
{
    const Iris::Result result = Iris::SIMD::forward_reversible_53({samples, shape.width, shape.height, origin.x0, origin.y0}, levels);
    REQUIRE(result.succeeded());
    return samples;
}
} // namespace

TEST_CASE("the forward 5/3 wavelet gives T.800's subbands for every shape, origin parity and level", "[Transform_01]")
{
    std::uint32_t seed = 1;
    for (const Shape shape : SHAPES)
        for (const Origin origin : ORIGINS)
            for (const std::uint32_t levels : LEVELS) {
                const Samples source = random_samples(std::size_t{shape.width} * shape.height, seed++);
                INFO("shape " << shape.width << " x " << shape.height << ", origin (" << origin.x0 << ", " << origin.y0 << "), " << levels << " levels");
                CHECK(forward(source, shape, origin, levels) == oracle_2d(source, shape.width, shape.height, origin.x0, origin.y0, levels));
            }
}

TEST_CASE("the inverse 5/3 wavelet returns exactly the samples the forward transform was given", "[Transform_01]")
{
    std::uint32_t seed = 1000;
    for (const Shape shape : SHAPES)
        for (const Origin origin : ORIGINS)
            for (const std::uint32_t levels : LEVELS) {
                const Samples source = random_samples(std::size_t{shape.width} * shape.height, seed++);
                Samples coefficients = forward(source, shape, origin, levels);
                INFO("shape " << shape.width << " x " << shape.height << ", origin (" << origin.x0 << ", " << origin.y0 << "), " << levels << " levels");
                REQUIRE(Iris::SIMD::inverse_reversible_53({coefficients, shape.width, shape.height, origin.x0, origin.y0}, levels).succeeded());
                CHECK(coefficients == source);
            }
    // A frame as a scanner writes one: 1,000 x 1,024, five levels, every origin parity.
    for (const Origin origin : ORIGINS) {
        const Samples source = random_samples(std::size_t{1000} * 1024, seed++);
        Samples coefficients = forward(source, {1000, 1024}, origin, 5);
        REQUIRE(Iris::SIMD::inverse_reversible_53({coefficients, 1000, 1024, origin.x0, origin.y0}, 5).succeeded());
        CHECK(coefficients == source);
    }
}

TEST_CASE("the 5/3 wavelet's known answers: floors and both parities", "[Transform_01]")
{
    struct Known { Samples x; std::uint32_t x0; Samples y; };
    const Known known[] = {
        {{1, 2, 3, 4}, 0, {1, 3, 0, 1}},
        {{1, 2, 3, 4}, 1, {2, 4, -1, 0}},
        {{0, -2, 0, -3}, 0, {-1, -1, -2, -3}},    // update floors of -2/4 and -3/4: -1, where rounding toward zero gives 0
        {{-1, 5, 0, 7}, 0, {2, 3, 6, 7}},          // predict floor of -1/2: -1, where rounding toward zero gives 0
        {{5}, 0, {5}},                             // F.4.8.2: a lone even sample unchanged
        {{5}, 1, {10}},                            // a lone odd sample doubled
    };
    for (const Known& k : known) {
        const auto width = static_cast<std::uint32_t>(k.x.size());
        INFO("x0 " << k.x0 << ", " << width << " samples");
        const Samples y = forward(k.x, {width, 1}, {k.x0, 0}, 1);
        CHECK(y == k.y);
        Samples back = y;
        REQUIRE(Iris::SIMD::inverse_reversible_53({back, width, 1, k.x0, 0}, 1).succeeded());
        CHECK(back == k.x);
    }
}

TEST_CASE("the 5/3 wavelet refuses a plane short of samples and more than 32 levels, naming the value", "[Transform_01]")
{
    Samples samples(11);
    const Iris::Result short_plane = Iris::SIMD::forward_reversible_53({samples, 4, 3, 0, 0}, 1);
    CHECK(short_plane.failed());
    CHECK(short_plane.code_as<Iris::HeadersError>() == Iris::HeadersError::SIMD_INVALID_ARGUMENT);
    CHECK(short_plane.message.find("11 were given") != std::string::npos);
    Samples whole(12);
    const Iris::Result too_deep = Iris::SIMD::inverse_reversible_53({whole, 4, 3, 0, 0}, 33);
    CHECK(too_deep.failed());
    CHECK(too_deep.message.find("33 levels") != std::string::npos);
    CHECK(Iris::SIMD::forward_reversible_53({whole, 4, 3, 0, 0}, 0).succeeded());   // 0 levels: unchanged
    CHECK(Iris::SIMD::inverse_reversible_53({whole, 4, 3, 0, 0}, 0).succeeded());
    CHECK(whole == Samples(12));
}

TEST_CASE("the 5/3 wavelet leaves an empty plane as it is, at any level count", "[Transform_01]")
{
    Samples none;
    for (const auto& [width, height] : {std::pair{0U, 5U}, std::pair{5U, 0U}, std::pair{0U, 0U}}) {
        INFO(width << " x " << height);
        CHECK(Iris::SIMD::forward_reversible_53({none, width, height, 1, 1}, 3).succeeded());
        CHECK(Iris::SIMD::inverse_reversible_53({none, width, height, 1, 1}, 3).succeeded());
    }
}

namespace {
/// G.1.2 and G.2.1 as written.
void oracle_colour (std::int64_t r, std::int64_t g, std::int64_t b, std::int32_t (&y)[3])
{
    r -= 128; g -= 128; b -= 128;
    y[0] = static_cast<std::int32_t>(floor_div(r + 2 * g + b, 4));
    y[1] = static_cast<std::int32_t>(b - g);
    y[2] = static_cast<std::int32_t>(r - g);
}

/// Every 8-bit triple, one chunk of reds at a time, through `channels` channels.
void every_triple (std::uint32_t channels)
{
    constexpr std::size_t PER_RED = 256 * 256;
    std::vector<std::uint8_t> pixels(PER_RED * channels), back(PER_RED * channels);
    Samples y0(PER_RED), y1(PER_RED), y2(PER_RED);
    for (std::uint32_t r = 0; r < 256; ++r) {
        for (std::size_t at = 0; at < PER_RED; ++at) {
            std::uint8_t* pixel = &pixels[at * channels];
            pixel[0] = static_cast<std::uint8_t>(r);
            pixel[1] = static_cast<std::uint8_t>(at / 256);
            pixel[2] = static_cast<std::uint8_t>(at % 256);
            if (channels == COLOUR_CHANNELS_RGBA) pixel[COLOUR_CHANNELS_RGB] = static_cast<std::uint8_t>(at % 7);   // an alpha the transform reads past
        }
        REQUIRE(Iris::SIMD::forward_reversible_colour(pixels, channels, y0, y1, y2).succeeded());
        std::size_t wrong = 0;
        for (std::size_t at = 0; at < PER_RED; ++at) {
            std::int32_t y[3];
            oracle_colour(r, static_cast<std::int64_t>(at / 256), static_cast<std::int64_t>(at % 256), y);
            if (y0[at] != y[0] || y1[at] != y[1] || y2[at] != y[2]) ++wrong;
        }
        INFO("red " << r << ", " << channels << " channels");
        REQUIRE(wrong == 0);
        REQUIRE(Iris::SIMD::inverse_reversible_colour(y0, y1, y2, back, channels).succeeded());
        for (std::size_t at = 0; at < PER_RED; ++at) {
            for (std::uint32_t c = 0; c < COLOUR_CHANNELS_RGB; ++c) REQUIRE(back[at * channels + c] == pixels[at * channels + c]);
            if (channels == COLOUR_CHANNELS_RGBA) REQUIRE(back[at * channels + COLOUR_CHANNELS_RGB] == COLOUR_OPAQUE);
        }
    }
}
} // namespace

TEST_CASE("the reversible colour transform gives T.800's components for every 8-bit triple and returns it", "[Transform_02]")
{
    every_triple(COLOUR_CHANNELS_RGB);
    every_triple(COLOUR_CHANNELS_RGBA);
}

TEST_CASE("the reversible colour transform's known answer: a floor of a negative quarter", "[Transform_02]")
{
    const std::vector<std::uint8_t> red {255, 0, 0};
    Samples y0(1), y1(1), y2(1);
    REQUIRE(Iris::SIMD::forward_reversible_colour(red, COLOUR_CHANNELS_RGB, y0, y1, y2).succeeded());
    CHECK(y0[0] == -65);   // floor(-257 / 4); rounding toward zero gives -64
    CHECK(y1[0] == 0);
    CHECK(y2[0] == 255);
}

TEST_CASE("the reversible colour transform handles every pixel count, the last partial vector included", "[Transform_02]")
{
    for (const std::uint32_t channels : {COLOUR_CHANNELS_RGB, COLOUR_CHANNELS_RGBA})
        for (std::size_t count = 1; count <= 67; ++count) {
            std::vector<std::uint8_t> pixels(count * channels), back(count * channels);
            std::mt19937 draw(static_cast<std::uint32_t>(count));
            for (auto& value : pixels) value = static_cast<std::uint8_t>(draw());
            if (channels == COLOUR_CHANNELS_RGBA)
                for (std::size_t at = COLOUR_CHANNELS_RGB; at < pixels.size(); at += COLOUR_CHANNELS_RGBA) pixels[at] = COLOUR_OPAQUE;   // what the inverse writes
            Samples y0(count), y1(count), y2(count);
            REQUIRE(Iris::SIMD::forward_reversible_colour(pixels, channels, y0, y1, y2).succeeded());
            REQUIRE(Iris::SIMD::inverse_reversible_colour(y0, y1, y2, back, channels).succeeded());
            INFO(count << " pixels of " << channels << " channels");
            CHECK(back == pixels);
        }
}

TEST_CASE("the reversible colour transform refuses other channel counts, part pixels and short components", "[Transform_02]")
{
    const std::vector<std::uint8_t> six(6);
    Samples two(2), one(1);
    const Iris::Result channels = Iris::SIMD::forward_reversible_colour(six, COLOUR_CHANNELS_RGB - 1, two, two, two);
    CHECK(channels.code_as<Iris::HeadersError>() == Iris::HeadersError::SIMD_INVALID_ARGUMENT);
    CHECK(channels.message.find("2 channels") != std::string::npos);
    CHECK(Iris::SIMD::forward_reversible_colour(six, COLOUR_CHANNELS_RGBA, two, two, two).message.find("6 bytes") != std::string::npos);
    std::vector<std::uint8_t> out(6);
    CHECK(Iris::SIMD::inverse_reversible_colour(two, one, two, out, COLOUR_CHANNELS_RGB).message.find("1 values for 2 pixels") != std::string::npos);
}
