/**
 * @file decode_checks.hpp
 * @brief The decoder tests' shared checks: a frame decoded to its pixels or its refusal's message, and a message's part.
 *
 * RTM Codestream_01, Tier2_01, BlockDecode_01, FrameDecode_01
 *
 * Shared by decode_test.cpp, packet_test.cpp and stages_test.cpp, so each check is written once.
 */
#ifndef IrisHtj2kDecodeChecks_hpp
#define IrisHtj2kDecodeChecks_hpp

#include <cstddef>
#include <cstdint>
#include <string>

#include "IrisHtj2k.hpp"
#include "codestream_builder.hpp"

namespace DecodeChecks {

/// `codestream` decoded into `pixels`, sized from its SIZ in `layout`: empty where it decodes, else the refusal's
/// message.
inline std::string decode (const Bytes& codestream, Bytes& pixels, Iris::SIMD::PixelLayout layout = Iris::SIMD::PixelLayout::RGB)
{
    Iris::Htj2k::FrameInfo info;
    const Iris::Result read = Iris::Htj2k::read_frame_info(codestream, info);
    if (read.failed()) return read.message;
    pixels.assign(std::size_t{info.width} * info.height * Iris::SIMD::channels_of(layout), 0);
    const Iris::Result decoded = Iris::Htj2k::decode_frame(codestream, pixels, layout);
    return decoded.failed() ? decoded.message : std::string();
}

/// Whether `text` holds `part`: a refusal names its value.
inline bool contains (const std::string& text, const std::string& part)
{
    return text.find(part) != std::string::npos;
}

} // namespace DecodeChecks
#endif // IrisHtj2kDecodeChecks_hpp
