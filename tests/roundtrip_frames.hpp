/**
 * @file roundtrip_frames.hpp
 * @brief The round trip's frames as plain types: images and their lossless HTJ2K codestreams, made by OpenJPH, and
 * JPEG 2000 lossless frames encoded and decoded by OpenJPEG.
 *
 * RTM RoundTrip_01, RoundTrip_02, RoundTrip_03, Device_07
 *
 * Each second implementation's headers are included by one source alone (CONTRIBUTING.md rules 1 and 4): OpenJPH's by
 * roundtrip_frames.cpp, OpenJPEG's by openjpeg_codec.cpp. The tests read both through this header, which includes
 * neither library.
 */
#ifndef IrisHtj2kRoundTripFrames_hpp
#define IrisHtj2kRoundTripFrames_hpp

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace RoundTrip {

/// One frame of the round trip: what it is, its image, and the lossless HTJ2K codestream OpenJPH made of the image.
struct Frame {
    std::string                name;        ///< Its source and coding, for a failing check's message.
    std::uint32_t              width  = 0;
    std::uint32_t              height = 0;
    std::uint32_t              levels = 0;  ///< Decomposition levels.
    std::vector<std::uint8_t>  pixels;      ///< The image, interleaved RGB8, row after row.
    std::vector<std::uint8_t>  codestream;  ///< Its lossless HTJ2K codestream, from SOC to EOC.
};

/// The synthetic frames, made once a process: each shape and coding in roundtrip_frames.cpp's table, its image noise,
/// gradients, flat runs and the extremes 0 and 255, from a fixed seed. Throws std::runtime_error naming the frame where
/// OpenJPH refuses it, which fails the test that asked.
[[nodiscard]] const std::vector<Frame>& frames ();

/// The J2K chain, the CI's stand-in for a slide (RTM RoundTrip_02), made once a process: 8 x 8 tiles of noise, each a
/// 240 x 240 frame (as whole-slide DICOM frames are) encoded JPEG 2000 lossless by OpenJPEG, as NCI's RMS slides store
/// their frames, decoded by OpenJPEG to `pixels` (held equal to the noise), and encoded HTJ2K by OpenJPH from those pixels
/// in the slides' coding. Throws std::runtime_error naming the tile where a step fails.
[[nodiscard]] const std::vector<Frame>& j2k_chain_frames ();

/// A JPEG 2000 lossless frame, `j2k`, decoded by OpenJPEG to its image, which is encoded by OpenJPH in the coding
/// whole-slide frames use (reversible, RPCL, 64 x 64 blocks, the lowest resolution at most 64 a side): the frame a slide's
/// transcode to HTJ2K makes (the integration tests' RMS case, RTM RoundTrip_03). Throws std::runtime_error naming `name`
/// where a step fails.
[[nodiscard]] Frame transcoded_frame (std::string name, std::span<const std::uint8_t> j2k);

/// `pixels`, a `width` x `height` interleaved RGB8 image, encoded by OpenJPEG 2.5.4 as a JPEG 2000 lossless codestream into
/// `codestream`: the 5/3 wavelet at `levels` levels, the reversible colour transform, 64 x 64 code blocks, one layer.
/// Returns empty where it encodes; else why not, `codestream` then empty.
[[nodiscard]] std::string openjpeg_encode (std::span<const std::uint8_t> pixels, std::uint32_t width, std::uint32_t height,
                                           std::uint32_t levels, std::vector<std::uint8_t>& codestream);

/// `codestream`, a JPEG 2000 codestream of three 8-bit components, decoded by OpenJPEG 2.5.4 to interleaved RGB8 into
/// `pixels`, its size into `width` and `height`. Returns empty where it decodes; else why not, `pixels` then empty.
[[nodiscard]] std::string openjpeg_decode (std::span<const std::uint8_t> codestream, std::vector<std::uint8_t>& pixels,
                                           std::uint32_t& width, std::uint32_t& height);

} // namespace RoundTrip
#endif // IrisHtj2kRoundTripFrames_hpp
