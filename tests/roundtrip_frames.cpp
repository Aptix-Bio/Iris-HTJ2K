/**
 * @file roundtrip_frames.cpp
 * @brief The round trip's frames, encoded losslessly by OpenJPH 0.33.0 (BSD 2-Clause).
 *
 * RTM RoundTrip_01, RoundTrip_02, RoundTrip_03, Device_07
 *
 * The one source that includes OpenJPH's headers (CONTRIBUTING.md rules 1 and 4: a codec library in a test target alone,
 * in one translation unit). OpenJPH is the HTJ2K encoder the decoder's design is ported from, so a frame it writes is
 * the kind of frame the slides this library reads were written by; OpenJPEG has no HTJ2K encoder to make them with.
 *
 * Each frame's image is synthetic, from a fixed seed, and mixes what the block decoder's paths need: uniform noise
 * (many bit-planes, multi-bit MagSgn, the U-VLC's larger exponents), gradients (small residuals, the exponent
 * predictor), flat runs (empty code blocks, MEL runs) and the extremes 0 and 255 (the colour transform's range).
 */
#include "roundtrip_frames.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <ojph_codestream.h>
#include <ojph_file.h>
#include <ojph_mem.h>
#include <ojph_params.h>

namespace RoundTrip {
namespace {

constexpr std::uint32_t CHANNELS  = 3;
constexpr std::uint32_t BIT_DEPTH = 8;
constexpr std::uint64_t SEED      = 0x1215'2026'0000'4A32ull;
/// xorshift64*'s multiplier (Vigna, 2016), and the shift that keeps its top byte.
constexpr std::uint64_t XORSHIFT_MULTIPLIER = 0x2545F4914F6CDD1Dull;
constexpr std::uint32_t TOP_BYTE_SHIFT      = 56;
constexpr std::uint8_t  SAMPLE_MAX          = 255;
/// Whole-slide DICOM frames: 240 x 240, 64 x 64 code blocks, the lowest resolution at most 64 a side.
constexpr std::uint32_t SLIDE_FRAME_SIDE        = 240;
constexpr std::uint32_t SLIDE_BLOCK_SIDE        = 64;
constexpr std::uint32_t SLIDE_LOWEST_RESOLUTION = 64;
/// The J2K chain: a side of 8 tiles, and a seed of its own, so its noise is independent of the synthetic frames'.
constexpr std::uint32_t J2K_CHAIN_SIDE = 8;
constexpr std::uint64_t J2K_CHAIN_SEED = 0x0008'0008'0240'4A32ull;

/// The image's regions, a quarter of its rows each, top to bottom.
enum class Region : std::uint32_t { NOISE, GRADIENT, FLAT_RUNS, EXTREMES, COUNT };
/// The flat runs' length in pixels and the level step between them and between channels, primes so that neighbouring
/// runs and channels differ; the extremes' checker square, small enough that a code block holds many.
constexpr std::uint32_t RUN          = 13;
constexpr std::uint32_t RUN_STEP     = 37;
constexpr std::uint32_t CHANNEL_STEP = 91;
constexpr std::uint32_t CHECKER      = 3;

/// One shape and coding: the image's size, the origin of its grid (SIZ's XOsiz, YOsiz), the decomposition levels, the
/// progression order and the code block's size. Every row stays in the subset decode_frame decodes.
struct Shape {
    std::uint32_t width, height, x0, y0, levels;
    const char*   progression;
    std::uint32_t block_width, block_height;
};
constexpr std::array<Shape, 7> SHAPES {{
    {240, 240, 0, 0, 2, "RPCL", 64, 64},   // a whole-slide DICOM frame's coding (OpenJPH 0.33, RPCL, 2 levels, 64 x 64)
    {256, 256, 0, 0, 5, "LRCP", 32, 32},
    {97, 61, 0, 0, 3, "CPRL", 64, 16},
    {1000, 37, 0, 0, 4, "PCRL", 16, 64},
    {33, 200, 3, 5, 1, "RLCP", 8, 8},      // an odd origin, so each level's parity starts with a high-pass sample
    {1, 1, 0, 0, 0, "LRCP", 64, 64},
    {512, 384, 0, 0, 6, "RPCL", 64, 64},
}};

/// xorshift64*: a fixed sequence, the same on every platform.
struct Random {
    std::uint64_t state = SEED;   // xorshift's state is never zero
    std::uint8_t next ()
    {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return static_cast<std::uint8_t>((state * XORSHIFT_MULTIPLIER) >> TOP_BYTE_SHIFT);
    }
};

std::uint8_t region_sample (Region region, std::uint32_t x, std::uint32_t y, std::uint32_t channel, Random& random)
{
    switch (region) {
    case Region::NOISE:     return random.next();
    case Region::GRADIENT:  return static_cast<std::uint8_t>((x * (channel + 1) + y) & SAMPLE_MAX);
    case Region::FLAT_RUNS: return static_cast<std::uint8_t>(((x / RUN) * RUN_STEP + channel * CHANNEL_STEP) & SAMPLE_MAX);
    case Region::EXTREMES:  return ((x / CHECKER + y / CHECKER + channel) % 2 == 0) ? std::uint8_t {0} : SAMPLE_MAX;
    case Region::COUNT:     break;
    }
    throw std::logic_error("a region past Region::COUNT");
}

std::vector<std::uint8_t> make_image (const Shape& shape, Random& random)
{
    std::vector<std::uint8_t> pixels(std::size_t {shape.width} * shape.height * CHANNELS);
    std::size_t at = 0;
    for (std::uint32_t y = 0; y < shape.height; ++y) {
        const auto region = static_cast<Region>(y * static_cast<std::uint32_t>(Region::COUNT) / shape.height);
        for (std::uint32_t x = 0; x < shape.width; ++x) {
            for (std::uint32_t channel = 0; channel < CHANNELS; ++channel) pixels[at++] = region_sample(region, x, y, channel, random);
        }
    }
    return pixels;
}

/// The image `pixels` of `shape` encoded losslessly: the reversible 5/3 wavelet and colour transform, HT code blocks,
/// one tile, one layer, one precinct a resolution (OpenJPH's default precinct, 2^15 a side).
std::vector<std::uint8_t> encode (const Shape& shape, const std::vector<std::uint8_t>& pixels)
{
    ojph::codestream codestream;
    ojph::param_siz siz = codestream.access_siz();
    siz.set_image_extent(ojph::point(shape.x0 + shape.width, shape.y0 + shape.height));
    siz.set_image_offset(ojph::point(shape.x0, shape.y0));
    siz.set_tile_offset(ojph::point(0, 0));
    siz.set_tile_size(ojph::size(shape.x0 + shape.width, shape.y0 + shape.height));
    siz.set_num_components(CHANNELS);
    for (std::uint32_t c = 0; c < CHANNELS; ++c) siz.set_component(c, ojph::point(1, 1), BIT_DEPTH, false);
    ojph::param_cod cod = codestream.access_cod();
    cod.set_num_decomposition(shape.levels);
    cod.set_block_dims(shape.block_width, shape.block_height);
    cod.set_progression_order(shape.progression);
    cod.set_color_transform(true);
    cod.set_reversible(true);
    codestream.set_planar(false);

    ojph::mem_outfile file;
    file.open();
    codestream.write_headers(&file);
    std::uint32_t component = 0;
    ojph::line_buf* line = codestream.exchange(nullptr, component);
    for (std::uint32_t y = 0; y < shape.height; ++y) {
        for (std::uint32_t c = 0; c < CHANNELS; ++c) {
            const std::uint8_t* row = pixels.data() + (std::size_t {y} * shape.width) * CHANNELS + component;
            for (std::uint32_t x = 0; x < shape.width; ++x) line->i32[x] = row[std::size_t {x} * CHANNELS];
            line = codestream.exchange(line, component);
        }
    }
    codestream.flush();
    codestream.close();
    return {file.get_data(), file.get_data() + file.get_used_size()};
}

/// The image encoded as make_frames and the slides' frames do, OpenJPH's refusal named with `name`.
std::vector<std::uint8_t> encode_named (const Shape& shape, const std::vector<std::uint8_t>& pixels, const std::string& name)
{
    try {
        return encode(shape, pixels);
    } catch (const std::exception& error) {
        throw std::runtime_error("OpenJPH refused the round trip's frame " + name + ": " + error.what());
    }
}

/// The coding whole-slide frames use for a frame of this size: reversible, RPCL, 64 x 64 blocks, at its origin, and as
/// many levels as leave the lowest resolution at most SLIDE_LOWEST_RESOLUTION a side (DICOM PS3.5 10.18's RPCL rule,
/// which the RMS slides' HTJ2K transcode follows).
Shape slide_shape (std::uint32_t width, std::uint32_t height)
{
    std::uint32_t levels = 0;
    while ((std::max(width, height) - 1) >> levels >= SLIDE_LOWEST_RESOLUTION) ++levels;
    return {width, height, 0, 0, levels, "RPCL", SLIDE_BLOCK_SIDE, SLIDE_BLOCK_SIDE};
}

std::vector<Frame> make_j2k_chain ()
{
    Random random {J2K_CHAIN_SEED};
    std::vector<Frame> made;
    const Shape shape = slide_shape(SLIDE_FRAME_SIDE, SLIDE_FRAME_SIDE);
    for (std::uint32_t tile = 0; tile < J2K_CHAIN_SIDE * J2K_CHAIN_SIDE; ++tile) {
        const std::string name = "tile (" + std::to_string(tile % J2K_CHAIN_SIDE) + ", " + std::to_string(tile / J2K_CHAIN_SIDE) + ") of the J2K chain";
        std::vector<std::uint8_t> noise(std::size_t {shape.width} * shape.height * CHANNELS);
        for (std::uint8_t& sample : noise) sample = random.next();
        std::vector<std::uint8_t> j2k, pixels;
        std::uint32_t width = 0, height = 0;
        std::string why = openjpeg_encode(noise, shape.width, shape.height, shape.levels, j2k);
        if (why.empty()) why = openjpeg_decode(j2k, pixels, width, height);
        if (why.empty() && pixels != noise) why = "OpenJPEG's JPEG 2000 lossless round trip changed the noise";
        if (!why.empty()) throw std::runtime_error(name + ": " + why);
        Frame frame {name, shape.width, shape.height, shape.levels, std::move(pixels), {}};
        frame.codestream = encode_named(shape, frame.pixels, name);
        made.push_back(std::move(frame));
    }
    return made;
}

std::vector<Frame> make_frames ()
{
    Random random;
    std::vector<Frame> made;
    for (const Shape& shape : SHAPES) {
        Frame frame {std::to_string(shape.width) + "x" + std::to_string(shape.height) + " at (" + std::to_string(shape.x0) + ", " +
                         std::to_string(shape.y0) + "), " + std::to_string(shape.levels) + " levels, " + shape.progression + ", " +
                         std::to_string(shape.block_width) + "x" + std::to_string(shape.block_height) + " blocks",
                     shape.width, shape.height, shape.levels, make_image(shape, random), {}};
        frame.codestream = encode_named(shape, frame.pixels, frame.name);
        made.push_back(std::move(frame));
    }
    return made;
}

} // namespace

const std::vector<Frame>& frames ()
{
    static const std::vector<Frame> made = make_frames();
    return made;
}

const std::vector<Frame>& j2k_chain_frames ()
{
    static const std::vector<Frame> made = make_j2k_chain();
    return made;
}

Frame transcoded_frame (std::string name, std::span<const std::uint8_t> j2k)
{
    std::vector<std::uint8_t> pixels;
    std::uint32_t width = 0, height = 0;
    const std::string why = openjpeg_decode(j2k, pixels, width, height);
    if (!why.empty()) throw std::runtime_error(name + ": " + why);
    const Shape shape = slide_shape(width, height);
    Frame frame {std::move(name), width, height, shape.levels, std::move(pixels), {}};
    frame.codestream = encode_named(shape, frame.pixels, frame.name);
    return frame;
}

} // namespace RoundTrip
