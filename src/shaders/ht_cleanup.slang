// RTM Device_03
//
// The HT block decoder's cleanup pass (ITU-T T.814 7.3) on the GPU, one invocation a code block: the GPU form of
// Iris::Htj2k::Detail::decode_cleanup (src/IrisHtj2kBlock.cpp), which it equals sample for sample.
//
// Step 1 reads the MEL and VLC bitstreams to each quad's VLC entry and u, and keeps them in the block's own place in
// the plane: quad (row qy, column q) in the sample at row 2 qy, column 2 q, as its entry | u << 16. Step 2 reads
// each quad's entry back, then MagSgn, and writes the quad's four samples over it. The exponent predictor of a quad
// row reads the bottom samples of the row above, already written: a sample's v_n = 2 (mu - 1) + 1 is found again
// from its value. So the invocation keeps no array of its own, only its three bit readers.
//
// The readers are 32-bit (no Int64 capability): each holds up to 32 bits, refilled a byte at a time with the
// stuffing T.814 7.3.2 to 7.3.4 sets out, exactly as the CPU readers take the same bytes. Codestream bytes are read
// from words, four a word, least significant first, so no 8-bit storage is needed.
//
// Buffers from binding 1 (IrisHtj2kDevice.hpp, FIRST_BUFFER_BINDING); push constants: the block count. WORKGROUP is
// defined by the build (CMakeLists.txt), which writes it into the shader's C++ header too.
//
// Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.

[[vk::binding(1, 0)]] StructuredBuffer<uint> codestream;   // the frames' codestreams, bytes four a word
[[vk::binding(2, 0)]] StructuredBuffer<uint> blocks;       // BLOCK_WORDS a block (IrisHtj2kDevice.hpp, CleanupBlock)
[[vk::binding(3, 0)]] StructuredBuffer<uint> tables;       // the CxtVLC and U-VLC tables (ht_cleanup_tables)
[[vk::binding(4, 0)]] RWStructuredBuffer<int> plane;       // the samples
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> status;     // a block's: STATUS_*

static const uint BLOCK_WORDS = 8;
static const uint VLC_INITIAL = 0, VLC_OTHER = 1024, UVLC_INITIAL = 2048, UVLC_OTHER = 2048 + 320;
static const uint STATUS_DECODED = 0, STATUS_SEGMENT = 1, STATUS_EXPONENT = 2, STATUS_OVERRUN = 3, STATUS_BLOCK = 4;
static const uint SCUP_MAX = 4079, KMAX_MAX = 30, SIDE_MAX = 1024, SAMPLES_MAX = 4096;

uint byte_at(uint index)
{
    return (codestream[index >> 2] >> ((index & 3) * 8)) & 0xFF;
}
uint low_bits(uint value, uint count)
{
    return count >= 32 ? value : value & ((1u << count) - 1);
}

// MEL (T.814 7.3.3): forward, most significant bit first, its last byte's low nibble read as 1s, 0xFF past its end.
struct Mel {
    uint at, left, held, count, state;
    bool stuffed;
    int run;
};
void mel_fill(inout Mel mel)
{
    while (mel.count <= 24) {
        uint byte = 0xFF;
        if (mel.left > 0) {
            byte = byte_at(mel.at++);
            mel.left -= 1;
            if (mel.left == 0) byte |= 0x0F;
        }
        const uint bits = mel.stuffed ? 7 : 8;
        mel.held |= byte << (32 - mel.count - bits);
        mel.count += bits;
        mel.stuffed = byte == 0xFF;
    }
}
int mel_next_run(inout Mel mel)
{
    mel_fill(mel);
    // MEL_E (T.814 Table 2), a nibble a state: 0,0,0,1,1,1,2,2 then 2,3,3,4,5.
    const uint exponent = mel.state < 8 ? (0x22111000u >> (4 * mel.state)) & 0xF : (0x54332u >> (4 * (mel.state - 8))) & 0xF;
    int run;
    if ((mel.held >> 31) != 0) {
        run = int(((1u << exponent) - 1) << 1);
        mel.state = min(mel.state + 1, 12u);
        mel.held <<= 1;
        mel.count -= 1;
    } else {
        const uint value = exponent > 0 ? (mel.held >> (31 - exponent)) & ((1u << exponent) - 1) : 0;
        run = int((value << 1) + 1);
        mel.state = mel.state > 0 ? mel.state - 1 : 0;
        mel.held <<= exponent + 1;
        mel.count -= exponent + 1;
    }
    return run;
}
bool mel_event(inout Mel mel)
{
    mel.run -= 2;
    const bool event = mel.run == -1;
    if (mel.run < 0) mel.run = mel_next_run(mel);
    return event;
}

// VLC (T.814 7.3.4): backward, least significant bit first; a byte whose 7 low bits are 0x7F after a byte above 0x8F
// gives 7 bits; 0s past its end.
struct Backward {
    int next, last;
    uint base, held, count;
    bool after_high;
};
uint backward_peek(inout Backward vlc)
{
    while (vlc.count <= 24) {
        const uint byte = vlc.next >= vlc.last ? byte_at(vlc.base + uint(vlc.next)) : 0;
        vlc.next -= 1;
        vlc.held |= byte << vlc.count;
        vlc.count += (vlc.after_high && (byte & 0x7F) == 0x7F) ? 7 : 8;
        vlc.after_high = byte > 0x8F;
    }
    return vlc.held;
}
void backward_advance(inout Backward vlc, uint bits)
{
    vlc.held = bits >= 32 ? 0 : vlc.held >> bits;
    vlc.count -= bits;
}

// MagSgn (T.814 7.3.2): forward, least significant bit first; after a byte 0xFF the next gives 7 bits; 0xFF past its end.
struct Forward {
    uint at, left, held, count;
    bool stuffed;
};
void forward_fill(inout Forward magsgn)
{
    while (magsgn.count <= 24) {
        uint byte = 0xFF;
        if (magsgn.left > 0) { byte = byte_at(magsgn.at++); magsgn.left -= 1; }
        magsgn.held |= byte << magsgn.count;
        magsgn.count += magsgn.stuffed ? 7 : 8;
        magsgn.stuffed = byte == 0xFF;
    }
}
// The next `bits` bits (at most 31) taken, and the first bit after the taken ones' start in `first` (the sign).
uint forward_take(inout Forward magsgn, uint bits, out uint first)
{
    forward_fill(magsgn);
    first = magsgn.held & 1;
    if (bits <= magsgn.count) {
        const uint value = low_bits(magsgn.held, bits);
        magsgn.held = bits >= 32 ? 0 : magsgn.held >> bits;
        magsgn.count -= bits;
        return value;
    }
    const uint taken = magsgn.count;
    uint value = magsgn.held;
    magsgn.held = 0;
    magsgn.count = 0;
    forward_fill(magsgn);
    value |= low_bits(magsgn.held, bits - taken) << taken;
    magsgn.held >>= bits - taken;
    magsgn.count -= bits - taken;
    return value;
}

// v_n of a sample already written, found again from its value: value = ((v_n + 2) << below) >> 1.
uint v_of(int value, uint below)
{
    if (value == 0) return 0;
    const uint magnitude = uint(abs(value));
    return below == 0 ? 2 * magnitude - 1 : (magnitude >> (below - 1)) - 2;
}

[shader("compute")]
[numthreads(WORKGROUP, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uniform uint block_count)
{
    const uint index = id.x;
    if (index >= block_count) return;
    const uint word = index * BLOCK_WORDS;
    const uint offset = blocks[word], lcup = blocks[word + 1];
    const uint width = blocks[word + 2] & 0xFFFF, height = blocks[word + 2] >> 16;
    const uint missing_msbs = blocks[word + 3] & 0xFF, kmax = (blocks[word + 3] >> 8) & 0xFF;
    const uint first = blocks[word + 4], stride = blocks[word + 5];

    // A block with no bytes is zeros.
    if (lcup == 0) {
        for (uint y = 0; y < height; ++y)
            for (uint x = 0; x < width; ++x) plane[first + y * stride + x] = 0;
        status[index] = STATUS_DECODED;
        return;
    }
    // 1. The block and its segment's lengths, as the CPU checks them.
    if (width == 0 || height == 0 || width > SIDE_MAX || height > SIDE_MAX || width * height > SAMPLES_MAX ||
        kmax > KMAX_MAX || missing_msbs >= kmax) { status[index] = STATUS_BLOCK; return; }
    if (lcup < 2) { status[index] = STATUS_SEGMENT; return; }
    const uint scup = (byte_at(offset + lcup - 1) << 4) | (byte_at(offset + lcup - 2) & 0x0F);
    if (scup < 2 || scup > lcup || scup > SCUP_MAX) { status[index] = STATUS_SEGMENT; return; }
    const uint u_limit = missing_msbs + 2, below = kmax - 1 - missing_msbs;

    // 2. Step 1: each quad's VLC entry and u, kept at its top-left sample.
    Mel mel = { offset + lcup - scup, scup - 1, 0, 0, 0, false, 0 };
    const uint top = byte_at(offset + lcup - 2);
    Backward vlc = { int(lcup) - 3, int(lcup - scup), offset, top >> 4, ((top >> 4) & 7) == 7 ? 3u : 4u, (top | 0x0F) > 0x8F };
    mel.run = mel_next_run(mel);
    const uint quads = (width + 1) / 2;
    // The entry of quad q in the quad row above row qy, 0 past the row's last quad.
    for (uint qy = 0; 2 * qy < height; ++qy) {
        const bool initial = qy == 0;
        const uint vlc_table = initial ? VLC_INITIAL : VLC_OTHER;
        const uint row = first + 2 * qy * stride;
        uint context = 0;
        for (uint q = 0; q < quads; q += 2) {
            uint above0 = 0, above1 = 0, above2 = 0;
            if (!initial) {
                const uint above_row = row - 2 * stride;
                above0 = uint(plane[above_row + 2 * q]) & 0xFFFF;
                above1 = q + 1 < quads ? uint(plane[above_row + 2 * q + 2]) & 0xFFFF : 0;
                above2 = q + 2 < quads ? uint(plane[above_row + 2 * q + 4]) & 0xFFFF : 0;
                context |= ((above0 & 0xA0u) << 2) | ((above1 & 0x20u) << 4);
            }
            uint bits = backward_peek(vlc);
            uint first_entry = tables[vlc_table + context + (bits & 0x7F)];
            if (context == 0 && !mel_event(mel)) first_entry = 0;
            if (initial) context = ((first_entry & 0x10u) << 3) | ((first_entry & 0xE0u) << 2);
            else context = ((first_entry & 0x40u) << 2) | ((first_entry & 0x80u) << 1) | (above0 & 0x80u) |
                           ((above1 & 0xA0u) << 2) | ((above2 & 0x20u) << 4);
            backward_advance(vlc, first_entry & 0x7);
            const bool has_second = q + 1 < quads;
            bits = backward_peek(vlc);
            uint second_entry = tables[vlc_table + context + (bits & 0x7F)];
            if (context == 0 && has_second && !mel_event(mel)) second_entry = 0;
            if (!has_second) second_entry = 0;
            if (initial) context = ((second_entry & 0x10u) << 3) | ((second_entry & 0xE0u) << 2);
            else context = ((second_entry & 0x40u) << 2) | ((second_entry & 0x80u) << 1) | (above1 & 0x80u);
            backward_advance(vlc, second_entry & 0x7);
            uint mode = ((first_entry & 0x8u) >> 3) | ((second_entry & 0x8u) >> 2);
            if (initial && mode == 3 && mel_event(mel)) mode = 4;
            bits = backward_peek(vlc);
            const uint u = tables[(initial ? UVLC_INITIAL : UVLC_OTHER) + (mode << 6) + (bits & 0x3F)];
            const uint prefix_bits = u & 0xF, suffix_bits = (u >> 4) & 0xF, first_suffix_bits = (u >> 8) & 0xF;
            backward_advance(vlc, prefix_bits);
            const uint suffix = low_bits(backward_peek(vlc), suffix_bits);
            backward_advance(vlc, suffix_bits);
            const uint kappa = initial ? 1 : 0;   // the first row's kappa; the others' is added in step 2
            const uint u0 = kappa + ((u >> 12) & 0xF) + low_bits(suffix, first_suffix_bits);
            const uint u1 = kappa + ((u >> 16) & 0xF) + (suffix >> first_suffix_bits);
            plane[row + 2 * q] = int(first_entry | (u0 << 16));
            if (has_second) plane[row + 2 * q + 2] = int(second_entry | (u1 << 16));
        }
    }

    // 3. Step 2: MagSgn, a quad at a time, its samples written over its entry.
    Forward magsgn = { offset, lcup - scup, 0, 0, false };
    uint position = 0;
    const uint position_limit = 8 * (lcup - scup + 16);
    for (uint qy = 0; 2 * qy < height; ++qy) {
        const uint y = 2 * qy;
        const uint row = first + y * stride;
        const bool has_second_row = y + 1 < height;
        for (uint q = 0; q < quads; ++q) {
            const uint x = 2 * q;
            const uint stored = uint(plane[row + x]);
            const uint decoded = stored & 0xFFFF;
            uint u_q = stored >> 16;
            if (qy > 0) {
                const uint rho = decoded & 0xF0;
                const bool gamma = (rho & (rho - 0x10)) != 0;
                const uint above = row - stride;   // the bottom sample row of the quad row above
                uint emax = 2;
                if (x >= 1) emax |= v_of(plane[above + x - 1], below);
                emax |= v_of(plane[above + x], below);
                if (x + 1 < width) emax |= v_of(plane[above + x + 1], below);
                if (x + 2 < width) emax |= v_of(plane[above + x + 2], below);
                u_q += gamma ? firstbithigh(emax) : 1;
            }
            if (u_q > u_limit) { status[index] = STATUS_EXPONENT; return; }
            const uint outside = (x + 1 < width ? 0u : 0xC0u) | (has_second_row ? 0u : 0xA0u);
            const uint entry = decoded & ~outside;
            int values[4];
            for (uint n = 0; n < 4; ++n) {
                values[n] = 0;
                if (((entry >> (4 + n)) & 1) == 0) continue;
                const uint count = u_q - ((entry >> (12 + n)) & 1);
                position += count;
                uint sign;
                const uint v = forward_take(magsgn, count, sign) | (((entry >> (8 + n)) & 1) << count) | 1;
                const uint magnitude = below == 0 ? (v + 2) >> 1 : (v + 2) << (below - 1);
                values[n] = sign != 0 ? -int(magnitude) : int(magnitude);
            }
            if (position > position_limit) { status[index] = STATUS_OVERRUN; return; }
            plane[row + x] = values[0];
            if (has_second_row) plane[row + stride + x] = values[1];
            if (x + 1 < width) {
                plane[row + x + 1] = values[2];
                if (has_second_row) plane[row + stride + x + 1] = values[3];
            }
        }
    }
    status[index] = STATUS_DECODED;
}
