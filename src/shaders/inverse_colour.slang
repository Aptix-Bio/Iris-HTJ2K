// RTM Device_02
//
// The reversible colour transform's inverse and the inverse level shift (ITU-T T.800 G.2.2 and
// G.1.2), the GPU form of Iris::SIMD::inverse_reversible_colour with three channels:
// G = Y0 - floor((Y1 + Y2) / 4), R = Y2 + G, B = Y1 + G, each plus 128 and held to 0..255.
// The floor is an arithmetic right shift by 2, as on the CPU, since a division would round a
// negative sum toward zero.
//
// Each invocation writes PIXELS_AN_INVOCATION pixels, which are whole words of the packed RGB
// output, so no two invocations write one word and no byte store is needed; the last invocation
// writes only the words its pixels reach.
//
// A batch of frames (RTM Device_05) binds one buffer of planes to all three components: each frame's three planes one
// after another, `frame_stride` samples from one frame to the next, the second and third components `y1_offset` and
// `y2_offset` samples after the first; pixel g is then sample g mod frame_samples of frame g / frame_samples. With
// frame_samples 0 the components are three buffers read from their start, as for one frame.
//
// WORKGROUP and PIXELS_AN_INVOCATION are defined by the
// build (CMakeLists.txt), which writes the same values into the shader's C++ header. Buffers from
// binding 1, push constants as the entry point's uniform parameter (IrisHtj2kDevice.hpp,
// FIRST_BUFFER_BINDING).
//
// Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.

[[vk::binding(1, 0)]] StructuredBuffer<int> y0;
[[vk::binding(2, 0)]] StructuredBuffer<int> y1;
[[vk::binding(3, 0)]] StructuredBuffer<int> y2;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> rgb;

static const uint CHANNELS            = 3;
static const uint BYTES_A_WORD        = 4;
static const uint BITS_A_BYTE         = 8;
static const uint WORDS_AN_INVOCATION = PIXELS_AN_INVOCATION * CHANNELS / BYTES_A_WORD;
static const int  LEVEL_SHIFT         = 128;
static const int  SAMPLE_MAX          = 255;
static const int  FLOOR_QUARTER       = 2;  // a right shift by 2: floor of a quarter
// An invocation's pixels fill whole words: IrisHtj2kDevice.hpp asserts it of the same build values.

uint channel(int value)
{
    return uint(clamp(value + LEVEL_SHIFT, 0, SAMPLE_MAX));
}

struct Colour {
    uint pixels;
    uint frame_samples, frame_stride, y1_offset, y2_offset;
};

[shader("compute")]
[numthreads(WORKGROUP, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uniform Colour colour)
{
    const uint pixels = colour.pixels;
    const uint first = id.x * PIXELS_AN_INVOCATION;
    if (first >= pixels) return;
    uint words[WORDS_AN_INVOCATION];
    for (uint w = 0; w < WORDS_AN_INVOCATION; ++w) words[w] = 0;
    for (uint at = 0; at < PIXELS_AN_INVOCATION; ++at) {
        const uint pixel = first + at;
        if (pixel >= pixels) break;
        uint index = pixel;
        if (colour.frame_samples != 0) {
            const uint frame = pixel / colour.frame_samples;
            index = frame * colour.frame_stride + (pixel - frame * colour.frame_samples);
        }
        const int c0 = y0[index], c1 = y1[index + colour.y1_offset], c2 = y2[index + colour.y2_offset];
        const int g = c0 - ((c1 + c2) >> FLOOR_QUARTER);
        const uint values[CHANNELS] = { channel(c2 + g), channel(g), channel(c1 + g) };
        for (uint c = 0; c < CHANNELS; ++c) {
            const uint byte = at * CHANNELS + c;
            words[byte / BYTES_A_WORD] |= values[c] << ((byte % BYTES_A_WORD) * BITS_A_BYTE);
        }
    }
    const uint reached = min(pixels - first, PIXELS_AN_INVOCATION) * CHANNELS;
    for (uint w = 0; w * BYTES_A_WORD < reached; ++w) {
        rgb[id.x * WORDS_AN_INVOCATION + w] = words[w];
    }
}
