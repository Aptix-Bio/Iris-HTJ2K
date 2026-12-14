/**
 * @file codestream_builder.hpp
 * @brief The tests' HTJ2K codestreams, built by the test (CONTRIBUTING.md rule 14): a frame whose every packet is
 * empty (T.800 B.10.3: a first header bit of 0), so it holds only zero coefficients, with each field a test may
 * break. Shared by the decoder's tests and the GPU stages' batch tests.
 */
#ifndef IrisHtj2kCodestreamBuilder_hpp
#define IrisHtj2kCodestreamBuilder_hpp
#include <cstdint>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;

void put16 (Bytes& to, std::uint32_t value) { to.push_back(static_cast<std::uint8_t>(value >> 8)); to.push_back(static_cast<std::uint8_t>(value)); }
void put32 (Bytes& to, std::uint32_t value) { put16(to, value >> 16); put16(to, value & 0xFFFF); }

/// What a built frame says; each field one a test may break.
struct Frame {
    std::uint32_t width = 240, height = 240, levels = 2, progression = 2, layers = 1, components = 3;
    std::uint32_t style = 0x40, transform = 1, tiles_across = 1, quantization = 0;
    bool          add_coc = false;
};

/// A codestream of `frame` whose every packet is empty: SOC, SIZ, CAP, COD, QCD, SOT, SOD, a byte 0x00 a packet
/// (its one header bit 0, then aligned), EOC.
Bytes build (const Frame& frame)
{
    Bytes out;
    put16(out, 0xFF4F);                                                  // SOC
    put16(out, 0xFF51); put16(out, 38 + 3 * frame.components);           // SIZ
    put16(out, 0x4000);
    put32(out, frame.width); put32(out, frame.height); put32(out, 0); put32(out, 0);
    put32(out, (frame.width + frame.tiles_across - 1) / frame.tiles_across); put32(out, frame.height); put32(out, 0); put32(out, 0);
    put16(out, frame.components);
    for (std::uint32_t c = 0; c < frame.components; ++c) { out.push_back(0x07); out.push_back(1); out.push_back(1); }
    put16(out, 0xFF50); put16(out, 8); put32(out, 0x00020000); put16(out, 0x0003);   // CAP: Part 15, HT only
    put16(out, 0xFF52); put16(out, 12);                                  // COD
    out.push_back(0); out.push_back(static_cast<std::uint8_t>(frame.progression)); put16(out, frame.layers); out.push_back(1);
    out.push_back(static_cast<std::uint8_t>(frame.levels)); out.push_back(4); out.push_back(4);
    out.push_back(static_cast<std::uint8_t>(frame.style)); out.push_back(static_cast<std::uint8_t>(frame.transform));
    if (frame.add_coc) { put16(out, 0xFF53); put16(out, 9); out.push_back(0); out.push_back(0); out.push_back(2); out.push_back(4); out.push_back(4); out.push_back(0x40); out.push_back(1); }
    put16(out, 0xFF5C); put16(out, 3 + 3 * frame.levels + 1);            // QCD: no quantization, 1 guard bit
    out.push_back(static_cast<std::uint8_t>(0x20 | frame.quantization));
    for (std::uint32_t band = 0; band < 3 * frame.levels + 1; ++band) out.push_back(10 << 3);
    const std::uint32_t packets = (frame.levels + 1) * frame.components;
    put16(out, 0xFF90); put16(out, 10); put16(out, 0); put32(out, 12 + 2 + packets); out.push_back(0); out.push_back(1);   // SOT
    put16(out, 0xFF93);                                                  // SOD
    out.insert(out.end(), packets, 0x00);
    put16(out, 0xFFD9);                                                  // EOC
    return out;
}
} // namespace
#endif // IrisHtj2kCodestreamBuilder_hpp
