/**
 * @file openjpeg_codec.cpp
 * @brief OpenJPEG 2.5.4 (BSD 2-Clause) over codestreams in memory: the round trip's independent decoder, and the JPEG 2000
 * lossless encoder of the frames the J2K chain starts from.
 *
 * RTM RoundTrip_01, RoundTrip_02, RoundTrip_03
 *
 * The one source that includes OpenJPEG's header (CONTRIBUTING.md rules 1 and 4). It decodes the round trip's HTJ2K
 * frames beside this library's decoder, a second implementation beside the oracle (the review item
 * Htj2kExactAgainstTheStandard); it encodes the J2K chain's noise frames as JPEG 2000 lossless (Part 1, the 5/3 wavelet
 * and the reversible colour transform), the coding NCI's RMS slides store their frames in, and decodes those frames.
 */
#include "roundtrip_frames.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <openjpeg.h>

namespace RoundTrip {
namespace {

constexpr std::uint32_t CHANNELS = 3;
constexpr std::uint32_t DEPTH    = 8;
constexpr int           BLOCK_SIDE = 64;   ///< The code block whole-slide frames use, 64 x 64.

/// OpenJPEG's stream over a codestream in memory: a read cursor and the bytes left.
struct MemoryStream {
    std::span<const std::uint8_t> bytes;
    std::size_t                   at = 0;
};

OPJ_SIZE_T read_stream (void* buffer, OPJ_SIZE_T bytes, void* user)
{
    auto& stream = *static_cast<MemoryStream*>(user);
    const std::size_t left = stream.bytes.size() - stream.at;
    if (left == 0) return static_cast<OPJ_SIZE_T>(-1);   // OpenJPEG's end of stream
    const std::size_t taken = bytes < left ? bytes : left;
    std::memcpy(buffer, stream.bytes.data() + stream.at, taken);
    stream.at += taken;
    return taken;
}

OPJ_OFF_T skip_stream (OPJ_OFF_T bytes, void* user)
{
    auto& stream = *static_cast<MemoryStream*>(user);
    const auto left = static_cast<OPJ_OFF_T>(stream.bytes.size() - stream.at);
    const OPJ_OFF_T skipped = bytes < left ? bytes : left;
    stream.at += static_cast<std::size_t>(skipped);
    return skipped;
}

OPJ_BOOL seek_stream (OPJ_OFF_T to, void* user)
{
    auto& stream = *static_cast<MemoryStream*>(user);
    if (to < 0 || static_cast<std::size_t>(to) > stream.bytes.size()) return OPJ_FALSE;
    stream.at = static_cast<std::size_t>(to);
    return OPJ_TRUE;
}

/// OpenJPEG's write stream into a growing byte vector.
OPJ_SIZE_T write_stream (void* buffer, OPJ_SIZE_T bytes, void* user)
{
    auto& out = *static_cast<std::vector<std::uint8_t>*>(user);
    const auto* begin = static_cast<const std::uint8_t*>(buffer);
    out.insert(out.end(), begin, begin + bytes);
    return bytes;
}

/// OpenJPEG's objects, each released by its own destroy function at scope exit.
struct StreamRelease { void operator() (opj_stream_t* stream) const noexcept { opj_stream_destroy(stream); } };
struct CodecRelease  { void operator() (opj_codec_t* codec) const noexcept { opj_destroy_codec(codec); } };
struct ImageRelease  { void operator() (opj_image_t* image) const noexcept { opj_image_destroy(image); } };

/// Why `image` is not three 8-bit unsigned components of one size; empty where it is.
std::string unlike_rgb8 (const opj_image_t& image)
{
    if (image.numcomps != CHANNELS) return "OpenJPEG decoded " + std::to_string(image.numcomps) + " components";
    for (std::uint32_t c = 0; c < CHANNELS; ++c) {
        const opj_image_comp_t& component = image.comps[c];
        if (component.prec != DEPTH || component.sgnd != 0) {
            return "component " + std::to_string(c) + " of " + std::to_string(component.prec) + " bits, signed " + std::to_string(component.sgnd);
        }
        if (component.w != image.comps[0].w || component.h != image.comps[0].h) {
            return "component " + std::to_string(c) + " of " + std::to_string(component.w) + " x " + std::to_string(component.h);
        }
    }
    return {};
}

} // namespace

std::string openjpeg_encode (std::span<const std::uint8_t> pixels, std::uint32_t width, std::uint32_t height, std::uint32_t levels,
                             std::vector<std::uint8_t>& codestream)
{
    codestream.clear();
    if (pixels.size() != std::size_t {width} * height * CHANNELS) {
        return std::to_string(pixels.size()) + " bytes for a " + std::to_string(width) + " x " + std::to_string(height) + " RGB8 image";
    }
    std::array<opj_image_cmptparm_t, CHANNELS> components {};
    for (opj_image_cmptparm_t& component : components) {
        component.dx = component.dy = 1;
        component.w = width;
        component.h = height;
        component.prec = DEPTH;
        component.sgnd = 0;
    }
    const std::unique_ptr<opj_image_t, ImageRelease> image(opj_image_create(CHANNELS, components.data(), OPJ_CLRSPC_SRGB));
    if (!image) return "OpenJPEG made no image";
    image->x1 = width;
    image->y1 = height;
    const std::size_t samples = std::size_t {width} * height;
    for (std::size_t at = 0; at < samples; ++at) {
        for (std::uint32_t c = 0; c < CHANNELS; ++c) image->comps[c].data[at] = pixels[at * CHANNELS + c];
    }
    opj_cparameters_t parameters;
    opj_set_default_encoder_parameters(&parameters);   // reversible 5/3, one layer, lossless
    parameters.numresolution = static_cast<int>(levels + 1);
    parameters.cblockw_init = parameters.cblockh_init = BLOCK_SIDE;
    parameters.tcp_mct = 1;                            // the reversible colour transform
    const std::unique_ptr<opj_codec_t, CodecRelease> codec(opj_create_compress(OPJ_CODEC_J2K));
    const std::unique_ptr<opj_stream_t, StreamRelease> stream(opj_stream_create(OPJ_J2K_STREAM_CHUNK_SIZE, OPJ_FALSE));
    if (!codec || !stream) return "OpenJPEG made no stream or codec";
    opj_stream_set_user_data(stream.get(), &codestream, nullptr);
    opj_stream_set_write_function(stream.get(), write_stream);
    // Each step only once the one before it succeeded, each result read into a variable before it is tested.
    const std::string refused = "OpenJPEG refused to encode a " + std::to_string(width) + " x " + std::to_string(height) + " image at " +
                                std::to_string(levels) + " levels: ";
    const bool set_up = opj_setup_encoder(codec.get(), &parameters, image.get());
    if (!set_up) return refused + "its parameters";
    const bool started = opj_start_compress(codec.get(), image.get(), stream.get());
    if (!started) return refused + "its start";
    const bool coded = opj_encode(codec.get(), stream.get());
    if (!coded) {
        codestream.clear();
        return refused + "its data";
    }
    const bool ended = opj_end_compress(codec.get(), stream.get());
    if (!ended) {
        codestream.clear();
        return refused + "its end";
    }
    return {};
}

std::string openjpeg_decode (std::span<const std::uint8_t> codestream, std::vector<std::uint8_t>& pixels, std::uint32_t& width,
                             std::uint32_t& height)
{
    pixels.clear();
    MemoryStream source {codestream};
    const std::unique_ptr<opj_stream_t, StreamRelease> stream(opj_stream_create(OPJ_J2K_STREAM_CHUNK_SIZE, OPJ_TRUE));
    const std::unique_ptr<opj_codec_t, CodecRelease> codec(opj_create_decompress(OPJ_CODEC_J2K));
    if (!stream || !codec) return "OpenJPEG made no stream or codec";
    opj_stream_set_user_data(stream.get(), &source, nullptr);
    opj_stream_set_user_data_length(stream.get(), codestream.size());
    opj_stream_set_read_function(stream.get(), read_stream);
    opj_stream_set_skip_function(stream.get(), skip_stream);
    opj_stream_set_seek_function(stream.get(), seek_stream);
    opj_dparameters_t parameters;
    opj_set_default_decoder_parameters(&parameters);
    const bool set_up = opj_setup_decoder(codec.get(), &parameters);
    if (!set_up) return "OpenJPEG refused its default decoder parameters";
    opj_image_t* read = nullptr;
    const bool header = opj_read_header(stream.get(), codec.get(), &read);
    const std::unique_ptr<opj_image_t, ImageRelease> image(read);
    if (!header) return "OpenJPEG refused the codestream's main header";
    const bool decoded = opj_decode(codec.get(), stream.get(), image.get());
    if (!decoded) return "OpenJPEG refused the codestream's data";
    const bool ended = opj_end_decompress(codec.get(), stream.get());
    if (!ended) return "OpenJPEG refused the codestream's end";
    const std::string unlike = unlike_rgb8(*image);
    if (!unlike.empty()) return unlike;
    width = image->comps[0].w;
    height = image->comps[0].h;
    const std::size_t samples = std::size_t {width} * height;
    pixels.resize(samples * CHANNELS);
    for (std::size_t at = 0; at < samples; ++at) {
        for (std::uint32_t c = 0; c < CHANNELS; ++c) pixels[at * CHANNELS + c] = static_cast<std::uint8_t>(image->comps[c].data[at]);
    }
    return {};
}

} // namespace RoundTrip
