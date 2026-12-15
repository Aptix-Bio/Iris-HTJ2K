# Iris-HTJ2K

The HTJ2K codec (ITU-T T.814, High-Throughput JPEG 2000) of the Iris family, written for speed: the wavelet, the
color transform and the block decoder's MagSgn step run as vectorized kernels through
[Google Highway](https://github.com/google/highway), chosen at run time for the CPU it runs on; the block decoder's
MEL and VLC step is serial, as T.814 defines it. Built with `IRIS_HTJ2K_GPU`, its GPU stages are also
compute shaders and the functions that record them, run on the device the consumer supplies (Iris-Slide's, or
Iris-Core's), each equal to its CPU kernel byte for byte.
Iris-Slide decodes the HTJ2K frames of whole-slide images through it; a planned open-source scanner library will encode and decode with it, and Iris-Core, Aptix's private
rendering engine, will take its GPU path.

**Status (2026-12-14):** a whole lossless frame of the subset whole-slide DICOM frames use decodes on the CPU:
the markers and tier 2, the HT block decoder, the inverse 5/3 wavelet (T.800 Annex F) and the inverse reversible
color transform with its level shift (Annex G), byte for byte as OpenJPEG 2.5.4 decodes it, in fewer
thread-seconds. The HT cleanup, the inverse wavelet and the color transform also run as GPU stages.

```mermaid
flowchart LR
    CS["codestream<br/>(a DICOM frame)"] --> T2["tier 2<br/>markers, packets"]
    T2 --> T1["HT block decoder<br/>MEL · VLC · MagSgn"]
    T1 --> DWT["inverse 5/3 wavelet"]
    DWT --> RCT["inverse color transform<br/>level shift, pack"]
    RCT --> OUT["pixels"]
    T1 -.->|"GPU"| GPU["priv/IrisHtj2kDevice.hpp<br/>HT cleanup · inverse 5/3 · color<br/>on the consumer's device"]
```

Every stage is built. The HT cleanup, the inverse wavelet and the color transform also run on the GPU, on a
device the consumer supplies; this repository holds no Vulkan code.

## Build and test

C++20, CMake 3.24 or later.

```bash
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure --no-tests=error
```

The GPU stages (`-DIRIS_HTJ2K_GPU=ON`, off by default) need Slang's compiler, `slangc` 2025.17.2, the release the Vulkan
SDK 1.4.328.0 ships. Their tests here need no GPU: they run on a device that records what each stage asks of it.

A configure that names no build type builds Release. Iris-Headers, Highway and (for the tests) Catch2 are taken
from installed packages when CMake finds them, and are otherwise fetched at the commits and releases
`cmake/dependencies.cmake` pins, each checked by its SHA-256.

## Use

```cmake
find_package(IrisHtj2k CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE Iris::Htj2k)
```

```cpp
#include <IrisHtj2k.hpp>

Iris::Htj2k::FrameInfo info;
Iris::Result result = Iris::Htj2k::read_frame_info(codestream, info);
constexpr auto RGB = Iris::SIMD::PixelLayout::RGB;   // 8-bit RGB
std::vector<std::uint8_t> pixels(std::size_t {info.width} * info.height * Iris::SIMD::channels_of(RGB));
if (result.succeeded()) result = Iris::Htj2k::decode_frame(codestream, pixels, RGB);

Iris::SIMD::WaveletPlane plane {samples, width, height, x0, y0};
result = Iris::SIMD::inverse_reversible_53(plane, levels);   // a kernel on its own
if (result.failed()) { /* result.message names the offending value */ }
```

Every call returns an `Iris::Result` from [Iris-Headers](https://github.com/Aptix-Bio/Iris-Headers) and throws
nothing; the header documents each argument.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) lists the rules a pull request is held to;
[development/](development/README.md) holds the design and the pipeline's rules.

## License

MIT, © 2026 Aptix Bio. See [LICENSE](LICENSE).
