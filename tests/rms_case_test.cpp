/**
 * @file rms_case_test.cpp
 * @brief The integration tests' RMS case: a whole slide of NCI's RMS-Mutation-Prediction collection (Imaging Data
 * Commons, CC BY 4.0), its JPEG 2000 lossless frames read through libdicom, decoded by OpenJPEG, transcoded to HTJ2K by
 * OpenJPH and decoded by this library on every SIMD target built, each frame equal to its JPEG 2000 pixels.
 *
 * RTM RoundTrip_03, FrameDecode_01, Device_07
 *
 * Built only with IRIS_HTJ2K_INTEGRATION_TESTS (cmake/integration_tests.cmake), which finds libdicom for these tests
 * alone; the library never links it. The slide stays on the machine that downloaded it: the environment variable
 * IRIS_HTJ2K_RMS_SLIDE names its .dcm file, and an unset variable fails the case naming it. With IRIS_HTJ2K_TEST_VULKAN,
 * the frames also decode through the GPU stages on the tests' Vulkan device, in batches of one shape. The one source that includes
 * libdicom's header (CONTRIBUTING.md rule 4). The slide is mapped read-only through Iris-Headers' Iris::Memory, the file
 * access every Iris repository shares, and libdicom reads the mapping.
 */
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
// libdicom is C, and its header declares no C linkage of its own.
extern "C" {
#include <dicom/dicom.h>
}

#if defined(IRIS_HTJ2K_TEST_VULKAN)
#define VOLK_IMPLEMENTATION
#include "gpu_checks.hpp"
#endif
#include "IrisMemory.hpp"
#include "roundtrip_checks.hpp"
#include "roundtrip_frames.hpp"

namespace {

constexpr const char* SLIDE_VARIABLE = "IRIS_HTJ2K_RMS_SLIDE";
/// DICOM PS3.5 A.4.4: JPEG 2000 Image Compression (Lossless Only).
constexpr const char* JPEG2000_LOSSLESS = "1.2.840.10008.1.2.4.90";
/// DICOM's Number of Frames, (0028,0008).
constexpr std::uint32_t NUMBER_OF_FRAMES = 0x00280008;
/// Frames a GPU batch holds: enough that the batch's layout is exercised at scale, few enough for a small device.
constexpr std::size_t GPU_BATCH_FRAMES = 256;

/// libdicom's objects, each released by its own destroy function at scope exit.
struct FileRelease  { void operator() (DcmFilehandle* file) const noexcept { dcm_filehandle_destroy(file); } };
struct FrameRelease { void operator() (DcmFrame* frame) const noexcept { dcm_frame_destroy(frame); } };
struct CopyRelease  { void operator() (char* copy) const noexcept { std::free(copy); } };

/// libdicom's error as text, the error released.
std::string message (DcmError*& error)
{
    std::string text = error != nullptr ? std::string(dcm_error_get_summary(error)) + ": " + dcm_error_get_message(error) : "no error given";
    dcm_error_clear(&error);
    return text;
}

std::string slide_path ()
{
    std::string value;
#if defined(_MSC_VER)
    char* found = nullptr;
    std::size_t length = 0;
    const errno_t read = _dupenv_s(&found, &length, SLIDE_VARIABLE);
    const std::unique_ptr<char, CopyRelease> copy(found);   // _dupenv_s's copy, released by std::free
    if (read == 0 && copy) value = copy.get();
#else
    const char* found = std::getenv(SLIDE_VARIABLE);
    if (found != nullptr) value = found;
#endif
    return value;
}

/// The slide named by SLIDE_VARIABLE opened through libdicom, and each of its frames handed to `on_frame` in order, as its
/// name and its JPEG 2000 codestream; the frames handed over are returned. The case fails naming the variable, the file,
/// its transfer syntax or the frame where any is refused.
template <class OnFrame>
    requires std::invocable<OnFrame&, std::string, std::span<const std::uint8_t>>
std::uint32_t read_slide (OnFrame on_frame)
{
    const std::string path = slide_path();
    INFO(SLIDE_VARIABLE << " = '" << path << "'");
    REQUIRE_FALSE(path.empty());
    // The slide mapped read-only through Iris-Headers' Iris::Memory, as Iris-Slide reads its slides, and libdicom reading
    // the mapping; the map outlives the file handle, which reads it.
    Iris::Memory map;
    const Iris::Result mapped = Iris::create_memory(Iris::MemoryCreateInfo {.filepath = path, .read_only = true}, map);
    INFO(mapped.message);
    REQUIRE(mapped.succeeded());
    DcmError* error = nullptr;
    const std::unique_ptr<DcmFilehandle, FileRelease> file(dcm_filehandle_create_from_memory(
        &error, reinterpret_cast<const char*>(map.base()), static_cast<std::int64_t>(map.capacity())));
    INFO((file ? std::string() : message(error)));
    REQUIRE(file);
    // The transfer syntax is known once the metadata is read.
    const DcmDataSet* metadata = dcm_filehandle_get_metadata_subset(&error, file.get());
    INFO((metadata ? std::string() : message(error)));
    REQUIRE(metadata);
    const char* syntax = dcm_filehandle_get_transfer_syntax_uid(file.get());
    INFO("transfer syntax " << (syntax != nullptr ? syntax : "none"));
    REQUIRE(syntax);
    REQUIRE(std::string(syntax) == JPEG2000_LOSSLESS);
    const DcmElement* frames_element = dcm_dataset_get(&error, metadata, NUMBER_OF_FRAMES);
    REQUIRE(frames_element);
    // Number of Frames is an Integer String (IS): its digits, as text.
    const char* frames_text = nullptr;
    const bool frames_read = dcm_element_get_value_string(&error, frames_element, 0, &frames_text);
    REQUIRE(frames_read);
    INFO("Number of Frames '" << frames_text << "'");
    const std::int64_t frames = std::stoll(frames_text);
    REQUIRE(frames > 0);
    const bool prepared = dcm_filehandle_prepare_read_frame(&error, file.get());
    REQUIRE(prepared);
    std::uint32_t handed = 0;
    for (std::uint32_t number = 1; number <= static_cast<std::uint32_t>(frames); ++number) {
        const std::unique_ptr<DcmFrame, FrameRelease> frame(dcm_filehandle_read_frame(&error, file.get(), number));
        INFO("frame " << number << ": " << (frame ? std::string() : message(error)));
        REQUIRE(frame);
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(dcm_frame_get_value(frame.get()));
        on_frame("frame " + std::to_string(number), std::span<const std::uint8_t>(bytes, dcm_frame_get_length(frame.get())));
        ++handed;
    }
    CHECK(handed == static_cast<std::uint32_t>(frames));
    return handed;
}

} // namespace

TEST_CASE("An RMS slide's JPEG 2000 lossless frames, transcoded to HTJ2K, decode to their pixels on every SIMD target built",
          "[RoundTrip_03][FrameDecode_01]")
{
    const std::uint32_t frames = read_slide([](std::string name, std::span<const std::uint8_t> j2k) {
        RoundTrip::check_every_target({RoundTrip::transcoded_frame(std::move(name), j2k)}, false);
    });
    INFO("RMS frames transcoded and decoded: " << frames);   // shown under --success, the evidence
    CHECK(frames > 0);
}

#if defined(IRIS_HTJ2K_TEST_VULKAN)
TEST_CASE("An RMS slide's JPEG 2000 lossless frames, transcoded to HTJ2K, decode to their pixels on the GPU stages",
          "[RoundTrip_03][Device_07]")
{
    TestVulkan::Device& device = GpuChecks::test_device();
    INFO("device " << device.name());
    std::vector<RoundTrip::Frame> batch;
    const auto decode_batch = [&device, &batch] {
        std::vector<const RoundTrip::Frame*> frames;
        for (const RoundTrip::Frame& frame : batch) frames.push_back(&frame);
        GpuChecks::check_batch(device, frames);
        batch.clear();
    };
    const std::uint32_t frames = read_slide([&batch, &decode_batch](std::string name, std::span<const std::uint8_t> j2k) {
        batch.push_back(RoundTrip::transcoded_frame(std::move(name), j2k));
        // A batch holds frames of one shape: a frame of another closes the batch before it.
        const bool other_shape = batch.front().width != batch.back().width || batch.front().height != batch.back().height;
        if (other_shape) {
            RoundTrip::Frame last = std::move(batch.back());
            batch.pop_back();
            decode_batch();
            batch.push_back(std::move(last));
        }
        if (batch.size() == GPU_BATCH_FRAMES) decode_batch();
    });
    if (!batch.empty()) decode_batch();
    INFO("RMS frames decoded on the GPU: " << frames);
    CHECK(frames > 0);
}
#endif
