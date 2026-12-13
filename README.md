# Iris-HTJ2K

The HTJ2K codec (ITU-T T.814, High-Throughput JPEG 2000) of the Iris family, written for speed: every stage
runs as a vectorised kernel through [Google Highway](https://github.com/google/highway), in the `Iris::SIMD`
namespace, on whatever CPU it is built for. Built with `IRIS_HTJ2K_GPU`, its GPU stages also run as compute
shaders on a Vulkan 1.3 device where the system offers one, each equal to its CPU kernel byte for byte.
Iris-Slide decodes the HTJ2K frames of whole-slide images through it; a planned open-source scanner library will encode and decode with it, and Iris-Core, Aptix's private
rendering engine, will take its GPU path.

**Status (2026-12-12):** the reversible stages every lossless codestream shares, the 5/3 wavelet (T.800 Annex F)
and the reversible colour transform with its level shift (Annex G), forward and inverse, exact against the
standard's equations. The HT block decoder and tier 2 follow, so a whole frame decodes; the measure the decoder
is held to is fewer thread-seconds than OpenJPEG 2.5.4 on the same frames.

```mermaid
flowchart LR
    CS["codestream<br/>(a DICOM frame)"] --> T2["tier 2<br/>markers, packets"]
    T2 --> T1["HT block decoder<br/>MEL · VLC · MagSgn"]
    T1 --> DWT["inverse 5/3 wavelet"]
    DWT --> RCT["inverse colour transform<br/>level shift, pack"]
    RCT --> OUT["pixels"]
    RCT -.->|"GPU: built"| GPU["IrisHtj2kDevice.hpp<br/>the stages' shaders on a ComputeDevice"]
    classDef done fill:#d8f0d8,stroke:#2a7a2a
    class DWT,RCT,GPU done
```

The stages shaded are built; the others are planned. The inverse colour transform also runs on the GPU.

## Build and test

C++20, CMake 3.24 or later.

```bash
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure --no-tests=error
```

The GPU stages (`-DIRIS_HTJ2K_GPU=ON`, off by default) need Slang's compiler, `slangc` 2025.17.2, the release the Vulkan
SDK 1.4.328.0 ships, and a Vulkan 1.3 driver to run their tests, which run under
the Khronos validation layer, the Vulkan SDK's where `VULKAN_SDK` names one, and fail naming what is missing on a
machine with no Vulkan device.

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

Iris::SIMD::WaveletPlane plane {samples, width, height, x0, y0};
Iris::Result result = Iris::SIMD::inverse_reversible_53(plane, levels);
if (result.failed()) { /* result.message names the offending value */ }
```

Every call returns an `Iris::Result` from [Iris-Headers](https://github.com/Aptix-Bio/Iris-Headers) and throws
nothing; the header documents each argument.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) lists the rules a pull request is held to;
[development/](development/README.md) holds the design and the pipeline's rules.

## Licence

MIT, © 2026 Aptix Bio. See [LICENSE](LICENSE).
