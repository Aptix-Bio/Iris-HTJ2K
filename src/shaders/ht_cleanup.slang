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
// The method, its bit readers, its walk over the quads in pairs, and the CxtVLC and U-VLC tables it reads (built
// by IrisHtj2kBlock.cpp) follow OpenJPH's scalar decoder (https://github.com/aous72/OpenJPH,
// src/core/coding/ojph_block_decoder32.cpp and ojph_block_common.cpp at commit
// 27f647d8ef494a95cfa03669a7ef93821f59112d), ported under its BSD 2-Clause licence (CONTRIBUTING.md rule 5; the
// notice is in IrisHtj2kVlcTables.hpp).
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

// Defined by the build from one list (CMakeLists.txt, iris_htj2k_shader), which writes each into this shader's C++
// header too: WORKGROUP; a block's BLOCK_WORDS words and their fields (BLOCK_HEIGHT_SHIFT, BLOCK_SIDE_MASK,
// BLOCK_KMAX_SHIFT, BLOCK_PLANES_MASK); the STATUS_* a block's word takes (IrisHtj2kDevice.hpp, CleanupStatus); and
// the CPU decoder's limits and packing (IrisHtj2kBlock.hpp: SIDE_MAX, SAMPLES_MAX, KMAX_MAX, SCUP_MAX, SCUP_LOW_BITS,
// the CxtVLC entry's VLC_* fields, the U-VLC entry's UVLC_* fields, a quad's SAMPLE_* order and each table's entries),
// which IrisHtj2kCleanupStage.cpp holds equal to the list at compile time.
//
// A CxtVLC table is indexed by the quad's context << VLC_CODEWORD_BITS | its next VLC_CODEWORD_BITS bits, a U-VLC
// table by mode << UVLC_INDEX_BITS | the next UVLC_INDEX_BITS bits; the tables lie in the buffer in this order.
static const uint VLC_INITIAL = 0, VLC_OTHER = VLC_TABLE_ENTRIES, UVLC_INITIAL = 2 * VLC_TABLE_ENTRIES;
static const uint UVLC_OTHER = UVLC_INITIAL + UVLC_TABLE_ENTRIES;
// The bits of a quad's context c_q (T.814 7.3.5) that carry its terms weighted 1, 2 and 4, where a CxtVLC table index
// holds them (c_q << VLC_CODEWORD_BITS).
static const int CONTEXT_WEIGHT_1 = VLC_CODEWORD_BITS, CONTEXT_WEIGHT_2 = VLC_CODEWORD_BITS + 1, CONTEXT_WEIGHT_4 = VLC_CODEWORD_BITS + 2;
// rho's bits of a quad's right samples (2 and 3) and of its bottom samples (1 and 3), cleared where they lie outside
// the block, and its whole field.
static const uint RHO_RIGHT = 0xCu << VLC_RHO_SHIFT, RHO_BOTTOM = 0xAu << VLC_RHO_SHIFT, RHO_ALL = 0xFu << VLC_RHO_SHIFT;
// A quad's entry as step 1 keeps it in the plane: its VLC entry in the low ENTRY_BITS, its u above them.
static const uint ENTRY_BITS = 16, ENTRY_MASK = (1u << ENTRY_BITS) - 1;
// A quad: 2 x 2 samples, its four in SAMPLE_* order.
static const uint QUAD_SIDE = 2, QUAD_SAMPLES = 4;
// MEL_E (T.814 Table 2), a nibble a state: states 0 to 7 in MEL_E_LOW (0,0,0,1,1,1,2,2), 8 to MEL_STATE_MAX in MEL_E_HIGH
// (2,3,3,4,5), as IrisHtj2kBlock.cpp's MEL_EXPONENTS.
static const uint MEL_E_LOW = 0x22111000u, MEL_E_HIGH = 0x54332u, MEL_NIBBLE_BITS = 4, MEL_NIBBLE_MASK = 0xF;
static const uint MEL_LOW_STATES = 8, MEL_STATE_MAX = 12, MEL_TOP_BIT = 31;
// T.814 7.3.7: the exponent predictor's E_max is at least 2. T.814 7.3.8: a magnitude is (v + 2) shifted.
static const uint EMAX_MIN = 2, MAGNITUDE_BIAS = 2;
// MagSgn may read this many bytes past Lcup - Scup, the CPU decoder's padding less its last read
// (IrisHtj2kBlock.cpp, MAGSGN_PADDING - MAGSGN_READ_BYTES); bits a byte.
static const uint MAGSGN_SLACK_BYTES = 16;
// Each bit reader holds up to READER_BITS bits, refilled a byte at a time while it holds at most READER_REFILL_AT, so a
// byte always fits; its top bit is READER_TOP_BIT. Scup's SCUP_BYTES bytes end the segment, the VLC bytes before them.
static const uint READER_BITS = 32, READER_REFILL_AT = READER_BITS - BYTE_BITS, READER_TOP_BIT = READER_BITS - 1, SCUP_BYTES = 2;
// A codestream word holds 4 bytes, least significant first: a byte's word is its index >> WORD_BYTE_SHIFT.
static const uint WORD_BYTE_SHIFT = 2, BYTE_IN_WORD = 3, BYTE_MASK = 0xFF;
// T.814 7.3.2 to 7.3.4: a byte 0xFF is followed by a stuffed byte, and every reader reads 0xFF past its end.
static const uint STUFFING_BYTE = 0xFF;
// T.814 7.1: Lcup and Scup each at least 2 bytes (Scup's two bytes end the segment); U_q at most the block's missing
// MSBs plus 2 (T.814 7.3.6).
static const uint SEGMENT_MIN_BYTES = 2, U_OVER_MISSING_MAX = 2;
// Scup's bits in the cleanup segment's second-last byte (T.814 A.4), which the MEL and VLC bitstreams read as 1s.
static const uint SCUP_LOW_MASK = (1u << SCUP_LOW_BITS) - 1;

// A pair of quads' U-VLC mode: the first quad's u_off, plus 2 for the second's (UVLC_MODE_*), as IrisHtj2kBlock.cpp's.
uint u_off_mode(uint first_entry, uint second_entry)
{
    const uint first_sends = (first_entry >> VLC_U_OFF_SHIFT) & 1u, second_sends = (second_entry >> VLC_U_OFF_SHIFT) & 1u;
    return first_sends * UVLC_MODE_FIRST + second_sends * UVLC_MODE_SECOND;
}
uint byte_at(uint index)
{
    return (codestream[index >> WORD_BYTE_SHIFT] >> ((index & BYTE_IN_WORD) * BYTE_BITS)) & BYTE_MASK;
}
uint low_bits(uint value, uint count)
{
    return count >= READER_BITS ? value : value & ((1u << count) - 1);
}
// The smallest power of two at least `value`, for `value` of 1 or more.
uint bit_ceil(uint value)
{
    return value <= 1 ? 1u : 2u << firstbithigh(value - 1);
}

// The significance sigma of sample `sample` of a quad's packed entry, its rho bit, moved to context bit `weight`.
uint significance_at(uint entry, int sample, int weight)
{
    return ((entry >> (VLC_RHO_SHIFT + sample)) & 1u) << weight;
}
// T.814 eq. (1), a quad of the first quad row: c_q = (sigma^f | sigma^sf) + 2 sigma^w + 4 sigma^sw, all four from the
// quad to its left: f its top-left sample, sf its bottom-left, w its top-right, sw its bottom-right.
uint initial_context(uint left)
{
    return significance_at(left, SAMPLE_TOP_LEFT, CONTEXT_WEIGHT_1) | significance_at(left, SAMPLE_BOTTOM_LEFT, CONTEXT_WEIGHT_1) |
           significance_at(left, SAMPLE_TOP_RIGHT, CONTEXT_WEIGHT_2) | significance_at(left, SAMPLE_BOTTOM_RIGHT, CONTEXT_WEIGHT_4);
}
// T.814 eq. (2), a quad of any other row: c_q = (sigma^nw | sigma^n) + 2 (sigma^w | sigma^sw) + 4 (sigma^ne | sigma^nf),
// made of the three terms below. 2 (sigma^w | sigma^sw): the top-right and bottom-right samples of the quad to its left.
uint west_context(uint left)
{
    return significance_at(left, SAMPLE_TOP_RIGHT, CONTEXT_WEIGHT_2) | significance_at(left, SAMPLE_BOTTOM_RIGHT, CONTEXT_WEIGHT_2);
}
// sigma^nw: the bottom-right sample of the quad above and to its left.
uint northwest_context(uint above_left)
{
    return significance_at(above_left, SAMPLE_BOTTOM_RIGHT, CONTEXT_WEIGHT_1);
}
// sigma^n + 4 (sigma^ne | sigma^nf): the bottom-left and bottom-right samples of the quad above it, and the bottom-left
// sample of the quad above and to its right.
uint north_context(uint above, uint above_right)
{
    return significance_at(above, SAMPLE_BOTTOM_LEFT, CONTEXT_WEIGHT_1) | significance_at(above, SAMPLE_BOTTOM_RIGHT, CONTEXT_WEIGHT_4) |
           significance_at(above_right, SAMPLE_BOTTOM_LEFT, CONTEXT_WEIGHT_4);
}

// MEL (T.814 7.3.3): forward, most significant bit first, its last byte's low nibble read as 1s, 0xFF past its end.
struct Mel {
    uint at, left, held, count, state;
    bool stuffed;
    int run;
};
void mel_fill(inout Mel mel)
{
    while (mel.count <= READER_REFILL_AT) {
        uint byte = STUFFING_BYTE;
        if (mel.left > 0) {
            byte = byte_at(mel.at++);
            mel.left -= 1;
            if (mel.left == 0) byte |= SCUP_LOW_MASK;   // the byte it shares with Scup
        }
        const uint bits = mel.stuffed ? STUFFED_BYTE_BITS : BYTE_BITS;
        mel.held |= byte << (READER_BITS - mel.count - bits);
        mel.count += bits;
        mel.stuffed = byte == STUFFING_BYTE;
    }
}
int mel_next_run(inout Mel mel)
{
    mel_fill(mel);
    const uint exponent = mel.state < MEL_LOW_STATES ? (MEL_E_LOW >> (MEL_NIBBLE_BITS * mel.state)) & MEL_NIBBLE_MASK
                                                     : (MEL_E_HIGH >> (MEL_NIBBLE_BITS * (mel.state - MEL_LOW_STATES))) & MEL_NIBBLE_MASK;
    int run;
    if ((mel.held >> MEL_TOP_BIT) != 0) {
        run = int(((1u << exponent) - 1) << 1);
        mel.state = min(mel.state + 1, MEL_STATE_MAX);
        mel.held <<= 1;
        mel.count -= 1;
    } else {
        const uint value = exponent > 0 ? (mel.held >> (READER_TOP_BIT - exponent)) & ((1u << exponent) - 1) : 0;
        run = int((value << 1) + 1);
        mel.state = mel.state > 0 ? mel.state - 1 : 0;
        mel.held <<= exponent + 1;
        mel.count -= exponent + 1;
    }
    return run;
}
// The MEL event a context-0 quad (or a first-row pair sending two u) takes where `takes`: 1 when its run ends here.
// Where it takes none, the stream is left as it is and the answer is 0.
bool mel_event(inout Mel mel, bool takes)
{
    if (!takes) return false;
    mel.run -= 2;
    const bool event = mel.run == -1;
    if (mel.run < 0) mel.run = mel_next_run(mel);
    return event;
}

// VLC (T.814 7.3.4): backward, least significant bit first; a byte whose 7 low bits are all 1s after a byte above
// VLC_STUFFING_AFTER gives 7 bits; 0s past its end.
struct Backward {
    int next, last;
    uint base, held, count;
    bool after_high;
};
uint backward_peek(inout Backward vlc)
{
    while (vlc.count <= READER_REFILL_AT) {
        const uint byte = vlc.next >= vlc.last ? byte_at(vlc.base + uint(vlc.next)) : 0;
        vlc.next -= 1;
        vlc.held |= byte << vlc.count;
        vlc.count += (vlc.after_high && (byte & VLC_STUFFED_LSBS) == VLC_STUFFED_LSBS) ? STUFFED_BYTE_BITS : BYTE_BITS;
        vlc.after_high = byte > VLC_STUFFING_AFTER;
    }
    return vlc.held;
}
void backward_advance(inout Backward vlc, uint bits)
{
    vlc.held = bits >= READER_BITS ? 0 : vlc.held >> bits;
    vlc.count -= bits;
}

// MagSgn (T.814 7.3.2): forward, least significant bit first; after a byte 0xFF the next gives 7 bits; 0xFF past its end.
struct Forward {
    uint at, left, held, count;
    bool stuffed;
};
void forward_fill(inout Forward magsgn)
{
    while (magsgn.count <= READER_REFILL_AT) {
        uint byte = STUFFING_BYTE;
        if (magsgn.left > 0) { byte = byte_at(magsgn.at++); magsgn.left -= 1; }
        magsgn.held |= byte << magsgn.count;
        magsgn.count += magsgn.stuffed ? STUFFED_BYTE_BITS : BYTE_BITS;
        magsgn.stuffed = byte == STUFFING_BYTE;
    }
}
// The next `bits` bits (at most 31) taken, and the first bit after the taken ones' start in `first` (the sign).
uint forward_take(inout Forward magsgn, uint bits, out uint first)
{
    forward_fill(magsgn);
    first = magsgn.held & 1;
    if (bits <= magsgn.count) {
        const uint value = low_bits(magsgn.held, bits);
        magsgn.held = bits >= READER_BITS ? 0 : magsgn.held >> bits;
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

// The block's place in the plane and the limits its segment gave, for step 2.
struct Step2 {
    uint first, stride, width, height, u_limit, below, position_limit;
};

// Step 2 of the quad at row `y`, column `x` (T.814 7.3.7 and 7.3.8): its U_q from its u and, below the first quad
// row, the exponent predictor over the bottom samples of the row above; then each significant sample's magnitude
// and sign from MagSgn; then its four samples written over its entry. Returns STATUS_DECODED, or STATUS_EXPONENT or
// STATUS_OVERRUN with nothing written.
uint magsgn_quad(Step2 block, uint y, uint x, inout Forward magsgn, inout uint position)
{
    const uint row = block.first + y * block.stride;
    const bool has_second_row = y + 1 < block.height;
    const uint stored = uint(plane[row + x]);
    const uint decoded = stored & ENTRY_MASK;
    uint u_q = stored >> ENTRY_BITS;
    if (y > 0) {
        const uint rho = decoded & RHO_ALL;
        const bool gamma = (rho & (rho - (1u << VLC_RHO_SHIFT))) != 0;
        const uint above = row - block.stride;   // the bottom sample row of the quad row above
        uint emax = EMAX_MIN;
        if (x >= 1) emax |= v_of(plane[above + x - 1], block.below);
        emax |= v_of(plane[above + x], block.below);
        if (x + 1 < block.width) emax |= v_of(plane[above + x + 1], block.below);
        if (x + 2 < block.width) emax |= v_of(plane[above + x + 2], block.below);
        u_q += gamma ? firstbithigh(emax) : 1;
    }
    if (u_q > block.u_limit) return STATUS_EXPONENT;
    const uint outside = (x + 1 < block.width ? 0u : RHO_RIGHT) | (has_second_row ? 0u : RHO_BOTTOM);
    const uint entry = decoded & ~outside;
    int values[QUAD_SAMPLES];
    for (uint n = 0; n < QUAD_SAMPLES; ++n) {
        values[n] = 0;
        if (((entry >> (VLC_RHO_SHIFT + n)) & 1) == 0) continue;
        const uint count = u_q - ((entry >> (VLC_E_K_SHIFT + n)) & 1);
        position += count;
        uint sign;
        const uint v = forward_take(magsgn, count, sign) | (((entry >> (VLC_E_1_SHIFT + n)) & 1) << count) | 1;
        const uint magnitude = block.below == 0 ? (v + MAGNITUDE_BIAS) >> 1 : (v + MAGNITUDE_BIAS) << (block.below - 1);
        values[n] = sign != 0 ? -int(magnitude) : int(magnitude);
    }
    if (position > block.position_limit) return STATUS_OVERRUN;
    plane[row + x] = values[0];
    if (has_second_row) plane[row + block.stride + x] = values[1];
    if (x + 1 < block.width) {
        plane[row + x + 1] = values[2];
        if (has_second_row) plane[row + block.stride + x + 1] = values[3];
    }
    return STATUS_DECODED;
}

[shader("compute")]
[numthreads(WORKGROUP, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uniform uint block_count)
{
    const uint index = id.x;
    if (index >= block_count) return;
    const uint word = index * BLOCK_WORDS;
    const uint offset = blocks[word + BLOCK_WORD_OFFSET], lcup = blocks[word + BLOCK_WORD_LENGTH];
    const uint size = blocks[word + BLOCK_WORD_SIZE], bit_planes = blocks[word + BLOCK_WORD_PLANES];
    const uint width = size & BLOCK_SIDE_MASK, height = size >> BLOCK_HEIGHT_SHIFT;
    const uint missing_msbs = bit_planes & BLOCK_PLANES_MASK, kmax = (bit_planes >> BLOCK_KMAX_SHIFT) & BLOCK_PLANES_MASK;
    const uint first = blocks[word + BLOCK_WORD_FIRST], stride = blocks[word + BLOCK_WORD_STRIDE];

    // A block with no bytes is zeros.
    if (lcup == 0) {
        for (uint y = 0; y < height; ++y)
            for (uint x = 0; x < width; ++x) plane[first + y * stride + x] = 0;
        status[index] = STATUS_DECODED;
        return;
    }
    // 1. The block and its segment's lengths, as the CPU checks them: the block is a nominal code block of T.800 A.6.1
    //    or one clipped from it, its sides rounded up to powers of two making one.
    const bool nominal = width > 0 && height > 0 && width <= SIDE_MAX && height <= SIDE_MAX &&
                         bit_ceil(width) * bit_ceil(height) <= SAMPLES_MAX;
    if (!nominal || kmax > KMAX_MAX || missing_msbs >= kmax) { status[index] = STATUS_BLOCK; return; }
    if (lcup < SEGMENT_MIN_BYTES) { status[index] = STATUS_SEGMENT; return; }
    const uint scup = (byte_at(offset + lcup - 1) << SCUP_LOW_BITS) | (byte_at(offset + lcup - 2) & SCUP_LOW_MASK);
    if (scup < SEGMENT_MIN_BYTES || scup > lcup || scup > SCUP_MAX) { status[index] = STATUS_SEGMENT; return; }
    const uint u_limit = missing_msbs + U_OVER_MISSING_MAX, below = kmax - 1 - missing_msbs;

    // 2. Step 1: each quad's VLC entry and u, kept at its top-left sample.
    Mel mel = { offset + lcup - scup, scup - 1, 0, 0, 0, false, 0 };
    // The bits above Scup's in byte Lcup - 2 start the VLC bitstream (T.814 7.1.4, initVLC). Byte Lcup - 1 reads as
    // 0xFF, so its most significant bit is a stuffing bit where its low bits, Scup's read as 1s, are all 1s.
    const uint top = byte_at(offset + lcup - 2) | SCUP_LOW_MASK;
    const bool stuffed = (top & VLC_STUFFED_LSBS) == VLC_STUFFED_LSBS;
    Backward vlc = { int(lcup) - int(SCUP_BYTES) - 1, int(lcup - scup), offset, top >> SCUP_LOW_BITS, BYTE_BITS - SCUP_LOW_BITS - (stuffed ? 1u : 0u),
                     top > VLC_STUFFING_AFTER };
    mel.run = mel_next_run(mel);
    const uint quads = (width + QUAD_SIDE - 1) / QUAD_SIDE;
    const uint codeword_mask = (1u << VLC_CODEWORD_BITS) - 1, uvlc_index_mask = (1u << UVLC_INDEX_BITS) - 1;
    // The entry of quad q in the quad row above row qy, 0 past the row's last quad.
    for (uint qy = 0; QUAD_SIDE * qy < height; ++qy) {
        const bool initial = qy == 0;
        const uint vlc_table = initial ? VLC_INITIAL : VLC_OTHER;
        const uint row = first + QUAD_SIDE * qy * stride;
        uint context = 0;
        for (uint q = 0; q < quads; q += 2) {
            uint above0 = 0, above1 = 0, above2 = 0;
            if (!initial) {
                const uint above_row = row - QUAD_SIDE * stride;
                above0 = uint(plane[above_row + QUAD_SIDE * q]) & ENTRY_MASK;
                above1 = q + 1 < quads ? uint(plane[above_row + QUAD_SIDE * (q + 1)]) & ENTRY_MASK : 0;
                above2 = q + 2 < quads ? uint(plane[above_row + QUAD_SIDE * (q + 2)]) & ENTRY_MASK : 0;
                context |= north_context(above0, above1);
            }
            uint bits = backward_peek(vlc);
            uint first_entry = tables[vlc_table + context + (bits & codeword_mask)];
            const bool first_takes = context == 0;
            const bool first_event = mel_event(mel, first_takes);
            if (first_takes && !first_event) first_entry = 0;
            if (initial) context = initial_context(first_entry);
            else context = west_context(first_entry) | northwest_context(above0) | north_context(above1, above2);
            backward_advance(vlc, first_entry & VLC_LENGTH_MASK);
            const bool has_second = q + 1 < quads;
            bits = backward_peek(vlc);
            uint second_entry = tables[vlc_table + context + (bits & codeword_mask)];
            const bool second_takes = context == 0 && has_second;
            const bool second_event = mel_event(mel, second_takes);
            if (second_takes && !second_event) second_entry = 0;
            if (!has_second) second_entry = 0;
            if (initial) context = initial_context(second_entry);
            else context = west_context(second_entry) | northwest_context(above1);
            backward_advance(vlc, second_entry & VLC_LENGTH_MASK);
            uint mode = u_off_mode(first_entry, second_entry);
            const bool pair_event = mel_event(mel, initial && mode == UVLC_MODE_BOTH);
            if (pair_event) mode = UVLC_MODE_BOTH_MEL;
            bits = backward_peek(vlc);
            const uint u = tables[(initial ? UVLC_INITIAL : UVLC_OTHER) + (mode << UVLC_INDEX_BITS) + (bits & uvlc_index_mask)];
            const uint prefix_bits = u & UVLC_FIELD_MASK, suffix_bits = (u >> UVLC_SUFFIX_SHIFT) & UVLC_FIELD_MASK;
            const uint first_suffix_bits = (u >> UVLC_FIRST_SUFFIX_SHIFT) & UVLC_FIELD_MASK;
            backward_advance(vlc, prefix_bits);
            const uint suffix = low_bits(backward_peek(vlc), suffix_bits);
            backward_advance(vlc, suffix_bits);
            const uint kappa = initial ? 1 : 0;   // the first row's kappa; the others' is added in step 2
            const uint u0 = kappa + ((u >> UVLC_U0_SHIFT) & UVLC_FIELD_MASK) + low_bits(suffix, first_suffix_bits);
            const uint u1 = kappa + ((u >> UVLC_U1_SHIFT) & UVLC_FIELD_MASK) + (suffix >> first_suffix_bits);
            plane[row + QUAD_SIDE * q] = int(first_entry | (u0 << ENTRY_BITS));
            if (has_second) plane[row + QUAD_SIDE * (q + 1)] = int(second_entry | (u1 << ENTRY_BITS));
        }
    }

    // 3. Step 2: MagSgn, a quad at a time, its samples written over its entry.
    Forward magsgn = { offset, lcup - scup, 0, 0, false };
    uint position = 0;
    const Step2 block = { first, stride, width, height, u_limit, below, BYTE_BITS * (lcup - scup + MAGSGN_SLACK_BYTES) };
    for (uint y = 0; y < height; y += 2) {
        for (uint q = 0; q < quads; ++q) {
            const uint quad_status = magsgn_quad(block, y, 2 * q, magsgn, position);
            if (quad_status != STATUS_DECODED) { status[index] = quad_status; return; }
        }
    }
    status[index] = STATUS_DECODED;
}
