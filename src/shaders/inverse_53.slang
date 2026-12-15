// RTM Device_04
//
// One pass of the reversible 5/3 wavelet's inverse (ITU-T T.800 F.3.8, 1D_SR) over a level's region of every plane
// of a batch: the GPU form of a level of Iris::SIMD::inverse_reversible_53, which runs, at each level from the lowest
// resolution up, the horizontal pass then the vertical one; the host records them in that order
// (IrisHtj2kDevice.hpp, record_inverse_53).
//
// A pass reads a line (a row, or a column) of the region from `source`, its low-pass samples before its high-pass
// ones, and writes the line interleaved to `target`, the other buffer, so no invocation reads a sample another
// writes. Each invocation makes one output sample from at most seven input samples: the update step
// X(2n) = L(n) - floor((H(n-1) + H(n) + 2) / 4), then the predict step X(2n+1) = H(n) + floor((X(2n) + X(2n+2)) / 2),
// each half extended at either end by its edge sample (T.800 F.3.7's whole-sample symmetric extension, the slots the
// CPU kernel fills), and every floor an arithmetic right shift. A line of one sample whose first coordinate is odd
// is halved.
//
// Buffers from binding 1; push constants as the entry point's uniform parameter. WORKGROUP is defined by the build.
//
// Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.

[[vk::binding(1, 0)]] StructuredBuffer<int> source;
[[vk::binding(2, 0)]] RWStructuredBuffer<int> target;

struct Pass {
    uint plane_samples;   // samples from one plane to the next
    uint stride;          // samples from one row of a plane to the next
    uint width, height;   // the region's
    uint odd;             // 1 where the line's first coordinate is odd
    uint vertical;        // 1 for the columns' pass
};

// One line of the region: where it starts, how its samples are spaced, its halves and the lifting steps' offsets.
struct Line {
    uint base, step;
    int low_count, high_count, update_left, predict_left;
};

int stored(Line line, int m)   // the line's m-th sample as stored: the low-pass half, then the high-pass half
{
    return source[line.base + uint(m) * line.step];
}
int low_in(Line line, int m)   // L(m), extended by its edge sample
{
    return stored(line, clamp(m, 0, line.low_count - 1));
}
int high_in(Line line, int m)  // H(m), extended by its edge sample
{
    return stored(line, line.low_count + clamp(m, 0, line.high_count - 1));
}
int low_out(Line line, int m)  // X(2m) after the update step, extended by its edge sample
{
    const int k = clamp(m, 0, line.low_count - 1);
    return low_in(line, k) - ((high_in(line, k + line.update_left) + high_in(line, k + line.update_left + 1) + 2) >> 2);
}

[shader("compute")]
[numthreads(WORKGROUP, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uniform Pass pass)
{
    if (id.x >= pass.width * pass.height) return;
    const uint y = id.x / pass.width, x = id.x - y * pass.width;
    const uint plane = id.y * pass.plane_samples;
    const bool vertical = pass.vertical != 0;
    const bool odd = pass.odd != 0;
    // The line through (x, y), its length, and this sample's place along it.
    const int n = int(vertical ? pass.height : pass.width);
    const int i = int(vertical ? y : x);
    Line line;
    line.base = vertical ? plane + x : plane + y * pass.stride;
    line.step = vertical ? pass.stride : 1;
    line.low_count = odd ? n / 2 : (n + 1) / 2;
    line.high_count = n - line.low_count;
    line.update_left = odd ? 0 : -1;
    line.predict_left = odd ? -1 : 0;
    int value;
    if (n == 1) {
        value = stored(line, 0);
        if (odd) value >>= 1;
    } else {
        const int k = i >> 1;
        const bool is_low = ((i + int(pass.odd)) & 1) == 0;
        if (is_low) value = low_out(line, k);
        else value = high_in(line, k) + ((low_out(line, k + line.predict_left) + low_out(line, k + line.predict_left + 1)) >> 1);
    }
    target[plane + y * pass.stride + x] = value;
}
