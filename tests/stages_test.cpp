/**
 * @file stages_test.cpp
 * @brief The GPU stages' recording functions (IrisHtj2kDevice.hpp) on a device that records what they ask of it.
 *
 * RTM Device_01, Device_02, Device_03, Device_04, Device_05, Device_06
 *
 * Iris-HTJ2K holds no device (DeviceQuestion_8): the consumer supplies one, and holds the stages to the CPU kernels
 * on its GPU. Here a device that offers RecordingDevice's operations and keeps each pipeline and dispatch shows what
 * every stage records: its shader, buffers and push constants, the dispatches in their order (the wavelet's rows
 * before its columns at each level, lowest level first, an empty region skipped), and each refusal before anything
 * is recorded.
 */
#include <concepts>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "IrisHtj2k.hpp"
#include "IrisHtj2kDevice.hpp"
#include "codestream_builder.hpp"
#include "decode_checks.hpp"

using namespace Iris::Htj2k;

namespace {
/// A device that records: each pipeline's description, and each dispatch's pipeline, groups, push constants and buffers.
struct Recorder {
    struct Pipeline { std::uint32_t id = 0; };
    struct Buffer {
        std::uint32_t size = 0;
        [[nodiscard]] std::uint32_t bytes () const noexcept { return size; }
    };
    struct Recorded {
        std::uint32_t                pipeline;
        std::array<std::uint32_t, 3> groups;
        std::vector<std::uint32_t>   constants;
        std::vector<const Buffer*>   buffers;
    };
    std::vector<PipelineDesc> pipelines;
    std::vector<Recorded>     dispatches;
    [[nodiscard]] Iris::Result create_pipeline (const PipelineDesc& desc, std::optional<Pipeline>& made) noexcept
    {
        pipelines.push_back(desc);
        made = Pipeline{static_cast<std::uint32_t>(pipelines.size() - 1)};
        return Iris::Result::success();
    }
    [[nodiscard]] Iris::Result dispatch (const Dispatch<Recorder>& recorded) noexcept
    {
        std::vector<std::uint32_t> constants(recorded.push_constants.size() / WORD_BYTES);
        std::memcpy(constants.data(), recorded.push_constants.data(), constants.size() * WORD_BYTES);
        dispatches.push_back({recorded.pipeline.id, recorded.groups, constants, {recorded.buffers.begin(), recorded.buffers.end()}});
        return Iris::Result::success();
    }
};
static_assert(RecordingDevice<Recorder>, "the recorder offers what a stage records through");
static_assert(!ComputeDevice<Recorder>, "and nothing a host needs, which the stages never ask for");

template <std::invocable<Recorder&, std::optional<Recorder::Pipeline>&> Make>
Recorder::Pipeline made (Recorder& device, Make&& make)
{
    std::optional<Recorder::Pipeline> pipeline;
    REQUIRE(make(device, pipeline).succeeded());
    return *pipeline;
}

using DecodeChecks::contains;

/// A batch of two 240 x 240 frames, as take_frames lays them out.
FrameBatchLayout two_frames (const Bytes& first, const Bytes& second)
{
    const std::span<const std::uint8_t> offered[] {first, second};
    FrameBatchLayout batch;
    batch.width = batch.height = 240;
    std::vector<std::span<const std::uint8_t>> taken;
    REQUIRE(take_frames(batch, offered, std::uint64_t {1} << 40, taken).succeeded());
    REQUIRE(taken.size() == 2);
    return batch;
}

/// The cleanup's tables, as ht_cleanup_tables lists them.
std::span<const std::uint32_t> cleanup_tables ()
{
    std::span<const std::uint32_t> tables;
    REQUIRE(ht_cleanup_tables(tables).succeeded());
    return tables;
}
} // namespace

TEST_CASE("Each stage's pipeline names its shader, its buffers and its push constants", "[Device_01]")
{
    Recorder device;
    (void)made(device, make_inverse_color<Recorder>);
    (void)made(device, make_ht_cleanup<Recorder>);
    (void)made(device, make_inverse_53<Recorder>);
    REQUIRE(device.pipelines.size() == 3);
    CHECK(device.pipelines[0].buffers == INVERSE_COLOR_BUFFERS);
    CHECK(device.pipelines[0].push_constant_bytes == 5 * WORD_BYTES);
    CHECK(device.pipelines[1].buffers == HT_CLEANUP_BUFFERS);
    CHECK(device.pipelines[1].push_constant_bytes == WORD_BYTES);
    CHECK(device.pipelines[2].buffers == INVERSE_53_BUFFERS);
    CHECK(device.pipelines[2].push_constant_bytes == INVERSE_53_WORDS * WORD_BYTES);
    for (const PipelineDesc& pipeline : device.pipelines) {
        CHECK(pipeline.entry == "main");
        REQUIRE(pipeline.spirv.size() > 5);
        CHECK(pipeline.spirv[0] == 0x07230203u);   // SPIR-V's magic number (SPIR-V specification 3.1)
        CHECK(pipeline.push_constant_bytes <= PUSH_CONSTANT_BYTES_MAX);
    }
}

TEST_CASE("The HT cleanup stage records one dispatch over its blocks, and refuses what does not fit", "[Device_03]")
{
    Recorder device;
    const Recorder::Pipeline pipeline = made(device, make_ht_cleanup<Recorder>);
    const Recorder::Buffer codestream{64}, blocks{100 * sizeof(CleanupBlock)}, tables{static_cast<std::uint32_t>(cleanup_tables().size_bytes())},
                           planes{4096}, status{400};
    REQUIRE(record_ht_cleanup(device, pipeline, CleanupBuffers<Recorder>{codestream, blocks, tables, planes, status, 100}).succeeded());
    REQUIRE(device.dispatches.size() == 1);
    CHECK(device.dispatches[0].groups[0] == (100 + Shaders::HT_CLEANUP_WORKGROUP - 1) / Shaders::HT_CLEANUP_WORKGROUP);
    CHECK(device.dispatches[0].constants == std::vector<std::uint32_t>{100});
    CHECK(device.dispatches[0].buffers == std::vector<const Recorder::Buffer*>{&codestream, &blocks, &tables, &planes, &status});
    CHECK(record_ht_cleanup(device, pipeline, CleanupBuffers<Recorder>{codestream, blocks, tables, planes, status, 0}).failed());
    CHECK(record_ht_cleanup(device, pipeline, CleanupBuffers<Recorder>{codestream, blocks, tables, planes, status, 101}).failed());
    const Recorder::Buffer short_tables{16};
    CHECK(record_ht_cleanup(device, pipeline, CleanupBuffers<Recorder>{codestream, blocks, short_tables, planes, status, 100}).failed());
    CHECK(device.dispatches.size() == 1);   // a refusal records nothing
    CHECK(cleanup_tables().size() == 2 * Shaders::HT_CLEANUP_VLC_TABLE_ENTRIES + 2 * Shaders::HT_CLEANUP_UVLC_TABLE_ENTRIES);   // both rows' CxtVLC tables, then both U-VLC tables
}

TEST_CASE("The inverse wavelet stage records each level's rows then its columns, lowest level first", "[Device_04]")
{
    Recorder device;
    const Recorder::Pipeline pipeline = made(device, make_inverse_53<Recorder>);
    constexpr std::uint32_t planes_count = 6, side = 240;
    const Recorder::Buffer planes{planes_count * side * side * 4}, scratch{planes_count * side * side * 4};
    REQUIRE(record_inverse_53(device, pipeline, WaveletBuffers<Recorder>{planes, scratch, planes_count, side, side, 0, 0, 2}).succeeded());
    REQUIRE(device.dispatches.size() == 4);
    // Pass: plane samples, stride, region width, region height, odd, vertical.
    CHECK(device.dispatches[0].constants == std::vector<std::uint32_t>{side * side, side, 120, 120, 0, 0});
    CHECK(device.dispatches[1].constants == std::vector<std::uint32_t>{side * side, side, 120, 120, 0, 1});
    CHECK(device.dispatches[2].constants == std::vector<std::uint32_t>{side * side, side, 240, 240, 0, 0});
    CHECK(device.dispatches[3].constants == std::vector<std::uint32_t>{side * side, side, 240, 240, 0, 1});
    for (std::size_t at = 0; at < 4; ++at) {   // rows from the planes into scratch, columns back
        const bool rows = at % 2 == 0;
        CHECK(device.dispatches[at].buffers[0] == (rows ? &planes : &scratch));
        CHECK(device.dispatches[at].buffers[1] == (rows ? &scratch : &planes));
        CHECK(device.dispatches[at].groups[1] == planes_count);
    }
    // An origin's parity reaches the pass; a level whose region is empty is skipped (1 sample at x0 = 1, level 2).
    device.dispatches.clear();
    REQUIRE(record_inverse_53(device, pipeline, WaveletBuffers<Recorder>{planes, scratch, 1, 1, 9, 1, 3, 2}).succeeded());
    REQUIRE(device.dispatches.size() == 2);
    CHECK(device.dispatches[0].constants == std::vector<std::uint32_t>{9, 1, 1, 9, 1, 0});
    CHECK(device.dispatches[1].constants == std::vector<std::uint32_t>{9, 1, 1, 9, 1, 1});
    // Refusals, before anything is recorded.
    device.dispatches.clear();
    const Recorder::Buffer small{64};
    CHECK(record_inverse_53(device, pipeline, WaveletBuffers<Recorder>{small, scratch, planes_count, side, side, 0, 0, 2}).failed());
    CHECK(record_inverse_53(device, pipeline, WaveletBuffers<Recorder>{planes, scratch, 0, side, side, 0, 0, 2}).failed());
    CHECK(record_inverse_53(device, pipeline, WaveletBuffers<Recorder>{planes, scratch, 1, side, side, 0, 0, 33}).failed());
    CHECK(device.dispatches.empty());
}

TEST_CASE("The inverse color stage pushes a batch's layout and checks each component's reach", "[Device_02][Device_05]")
{
    Recorder device;
    const Recorder::Pipeline pipeline = made(device, make_inverse_color<Recorder>);
    constexpr std::uint32_t frames = 5, frame_samples = 35, pixels = frames * frame_samples;
    constexpr std::uint32_t SAMPLE_BYTES = sizeof(std::int32_t), FRAME_STRIDE = COMPONENTS_RGB * frame_samples;
    constexpr std::uint32_t Y1_OFFSET = Y1_PLANE * frame_samples, Y2_OFFSET = Y2_PLANE * frame_samples;
    const Recorder::Buffer planes{frames * FRAME_STRIDE * SAMPLE_BYTES}, rgb{static_cast<std::uint32_t>(inverse_color_rgb_bytes(pixels))};
    REQUIRE(record_inverse_color(device, pipeline, ColorBuffers<Recorder>{planes, planes, planes, rgb, pixels, frame_samples, FRAME_STRIDE,
                                                                            Y1_OFFSET, Y2_OFFSET}).succeeded());
    REQUIRE(device.dispatches.size() == 1);
    CHECK(device.dispatches[0].constants == std::vector<std::uint32_t>{pixels, frame_samples, FRAME_STRIDE, Y1_OFFSET, Y2_OFFSET});
    // One frame from three buffers, as before batches: the layout's words are 0.
    const Recorder::Buffer component{pixels * SAMPLE_BYTES};
    REQUIRE(record_inverse_color(device, pipeline, ColorBuffers<Recorder>{component, component, component, rgb, pixels}).succeeded());
    CHECK(device.dispatches[1].constants == std::vector<std::uint32_t>{pixels, 0, 0, 0, 0});
    // The third component's reach passes the buffer by its offset: refused.
    const Recorder::Buffer short_planes{(frames * FRAME_STRIDE - 1) * SAMPLE_BYTES};
    CHECK(record_inverse_color(device, pipeline, ColorBuffers<Recorder>{short_planes, short_planes, short_planes, rgb, pixels, frame_samples,
                                                                          FRAME_STRIDE, Y1_OFFSET, Y2_OFFSET}).failed());
    CHECK(device.dispatches.size() == 2);
}

TEST_CASE("A batch lays its frames out word-aligned after each other, takes only its own shape, and records the three stages", "[Device_06]")
{
    constexpr std::uint64_t ROOM = std::uint64_t {1} << 40;
    const Bytes first = build(Frame {}), second = build(Frame {.progression = 0});
    const std::vector<Bytes> offered {first, build(Frame {.width = 256}), build(Frame {.levels = 1}), build(Frame {.transform = 0}), Bytes {}, second};
    std::vector<std::span<const std::uint8_t>> spans(offered.begin(), offered.end());
    FrameBatchLayout batch;
    batch.width = batch.height = 240;
    // Another size, other levels than the frame taken before, a part the stages do not decode and an empty codestream
    // are left out; the frames taken lie word-aligned after each other, each its pad after it.
    std::vector<std::span<const std::uint8_t>> taken;
    REQUIRE(take_frames(batch, spans, ROOM, taken).succeeded());
    REQUIRE(taken.size() == 2);
    CHECK(taken[0].data() == offered[0].data());
    CHECK(taken[1].data() == offered[5].data());
    CHECK(batch.offered == offered.size());
    CHECK(batch.taken == std::vector<std::uint32_t> {0, 5});
    const auto padded = [](std::size_t bytes) { return static_cast<std::uint32_t>((bytes + CODESTREAM_PAD + WORD_BYTES - 1) / WORD_BYTES * WORD_BYTES); };
    CHECK(batch.offsets == std::vector<std::uint32_t> {0, padded(first.size())});
    CHECK(batch.codestream_bytes == padded(first.size()) + padded(second.size()));
    CHECK(batch.plane_samples == 2 * 240 * 240 * COMPONENTS_RGB);
    const std::size_t first_blocks = batch.first_block[1];
    CHECK(batch.blocks[first_blocks].first_sample >= 240 * 240 * COMPONENTS_RGB);   // the second frame's planes after the first's
    // No room for a third frame's planes: it is left out, the batch as it was.
    FrameBatchLayout full = batch;
    const std::span<const std::uint8_t> one[] {first};
    std::vector<std::span<const std::uint8_t>> none_taken;
    REQUIRE(take_frames(full, one, std::uint64_t {batch.plane_samples} * sizeof(std::int32_t), none_taken).succeeded());
    CHECK(none_taken.empty());
    CHECK(full.blocks.size() == batch.blocks.size());
    CHECK(full.taken.size() == 2);

    FrameBufferSizes sizes;
    REQUIRE(frame_buffer_sizes(batch, sizes).succeeded());
    CHECK(sizes.codestream == batch.codestream_bytes);
    CHECK(sizes.blocks == batch.blocks.size() * sizeof(CleanupBlock));
    CHECK(sizes.planes == batch.plane_samples * sizeof(std::int32_t));
    CHECK(sizes.status == batch.blocks.size() * WORD_BYTES);
    CHECK(sizes.rgb == inverse_color_rgb_bytes(2 * 240 * 240));

    Recorder device;
    FrameStages<Recorder> stages;
    REQUIRE(make_ht_cleanup(device, stages.cleanup).succeeded());
    REQUIRE(make_inverse_53(device, stages.wavelet).succeeded());
    REQUIRE(make_inverse_color(device, stages.color).succeeded());
    stages.tables = Recorder::Buffer {static_cast<std::uint32_t>(cleanup_tables().size_bytes())};
    FrameRun<Recorder> run;
    run.codestream = Recorder::Buffer {sizes.codestream};
    run.blocks = Recorder::Buffer {sizes.blocks};
    run.planes = Recorder::Buffer {sizes.planes};
    run.scratch = Recorder::Buffer {sizes.planes};
    run.status = Recorder::Buffer {sizes.status};
    run.rgb = Recorder::Buffer {sizes.rgb};
    REQUIRE(record_frames(device, stages, run, batch).succeeded());
    REQUIRE(device.dispatches.size() == 1 + 2 * 2 + 1);   // the cleanup, each level's rows and columns, the color transform
    CHECK(device.dispatches.front().pipeline == stages.cleanup->id);
    CHECK(device.dispatches.front().constants == std::vector<std::uint32_t> {static_cast<std::uint32_t>(batch.blocks.size())});
    CHECK(device.dispatches[1].pipeline == stages.wavelet->id);
    CHECK(device.dispatches[1].groups[1] == 2 * COMPONENTS_RGB);   // every plane of both frames
    CHECK(device.dispatches.back().pipeline == stages.color->id);
    CHECK(device.dispatches.back().buffers.back() == &*run.rgb);

    // Each frame offered, its pixels where every block of it decoded, else none, for its host's CPU decode.
    const std::size_t frame_bytes = std::size_t {240} * 240 * 3;
    const std::vector<std::uint8_t> rgb(2 * frame_bytes);
    std::vector<std::uint32_t> statuses(batch.blocks.size(), static_cast<std::uint32_t>(CleanupStatus::DECODED));
    std::vector<std::span<const std::uint8_t>> decoded;
    REQUIRE(decoded_frames(batch, statuses, rgb, decoded).succeeded());
    REQUIRE(decoded.size() == offered.size());
    CHECK(decoded[0].data() == rgb.data());
    CHECK(decoded[5].data() == rgb.data() + frame_bytes);
    CHECK(decoded[1].empty());
    statuses.back() = static_cast<std::uint32_t>(CleanupStatus::SEGMENT);
    REQUIRE(decoded_frames(batch, statuses, rgb, decoded).succeeded());
    CHECK(decoded[0].size() == frame_bytes);
    CHECK(decoded[5].empty());

    FrameBatchLayout none;
    none.width = none.height = 240;
    CHECK(record_frames(device, stages, run, none).failed());
}

TEST_CASE("A batch's outcome refuses statuses or pixels short of its frames, naming both sizes", "[Device_06]")
{
    const Bytes first = build(Frame {}), second = build(Frame {.progression = 0});
    const FrameBatchLayout batch = two_frames(first, second);
    const std::size_t frame_bytes = std::size_t {240} * 240 * COMPONENTS_RGB;
    const std::vector<std::uint8_t> rgb(2 * frame_bytes);
    const std::vector<std::uint32_t> statuses(batch.blocks.size(), static_cast<std::uint32_t>(CleanupStatus::DECODED));
    std::vector<std::span<const std::uint8_t>> decoded;
    // Pixels a byte short of the second frame's: refused, naming both sizes, so the caller sees its own mistake named
    // where a frame left to the CPU would have hidden it.
    const Iris::Result short_rgb = decoded_frames(batch, statuses, std::span(rgb).first(rgb.size() - 1), decoded);
    CHECK(short_rgb.failed());
    CHECK(contains(short_rgb.message, std::to_string(rgb.size() - 1)));
    CHECK(contains(short_rgb.message, std::to_string(rgb.size())));
    CHECK(decoded.empty());
    // Statuses one short of the second frame's blocks: refused, naming both counts.
    const Iris::Result short_statuses = decoded_frames(batch, std::span(statuses).first(statuses.size() - 1), rgb, decoded);
    CHECK(short_statuses.failed());
    CHECK(contains(short_statuses.message, std::to_string(statuses.size() - 1)));
    CHECK(contains(short_statuses.message, std::to_string(statuses.size())));
    CHECK(decoded.empty());
}

TEST_CASE("A frame's outcome refuses a frame past the batch and statuses short of its blocks, naming the values", "[Device_06]")
{
    const Bytes first = build(Frame {}), second = build(Frame {.progression = 0});
    const FrameBatchLayout batch = two_frames(first, second);
    std::vector<std::uint32_t> statuses(batch.blocks.size(), static_cast<std::uint32_t>(CleanupStatus::DECODED));
    bool decoded = false;
    REQUIRE(is_frame_decoded(batch, 1, statuses, decoded).succeeded());
    CHECK(decoded);
    statuses.back() = static_cast<std::uint32_t>(CleanupStatus::OVERRUN);
    REQUIRE(is_frame_decoded(batch, 1, statuses, decoded).succeeded());
    CHECK_FALSE(decoded);
    REQUIRE(is_frame_decoded(batch, 0, statuses, decoded).succeeded());
    CHECK(decoded);   // the first frame's blocks all decoded
    // Frame 2 of a batch that took 2: refused, naming both, so a wrong index is named where a frame left to the CPU would hide it.
    decoded = true;
    const Iris::Result past = is_frame_decoded(batch, 2, statuses, decoded);
    CHECK(past.failed());
    CHECK(contains(past.message, "frame 2 of a batch that took 2"));
    CHECK(decoded);   // unchanged
    // Statuses that end before the second frame's last block: refused, naming both counts.
    const Iris::Result short_statuses = is_frame_decoded(batch, 1, std::span(statuses).first(statuses.size() - 1), decoded);
    CHECK(short_statuses.failed());
    CHECK(contains(short_statuses.message, std::to_string(statuses.size() - 1)));
    CHECK(contains(short_statuses.message, std::to_string(statuses.size())));
}

TEST_CASE("A batch's buffer sizes are refused past 32 bits, naming the buffer and its bytes", "[Device_06]")
{
    // Two frames of 65535 x 65535 take 25,769,017,350 bytes of RGB, past what a 32-bit size holds; take_frames never lays
    // such a batch out, a layout built otherwise may.
    FrameBatchLayout batch;
    batch.width = batch.height = 65535;
    batch.taken = {0, 1};
    FrameBufferSizes sizes {.rgb = 7};
    const Iris::Result refused = frame_buffer_sizes(batch, sizes);
    CHECK(refused.failed());
    CHECK(contains(refused.message, "rgb buffer of " + std::to_string(inverse_color_rgb_bytes(std::uint64_t {2} * 65535 * 65535)) + " bytes"));
    CHECK(sizes.rgb == 7);   // unchanged
}
