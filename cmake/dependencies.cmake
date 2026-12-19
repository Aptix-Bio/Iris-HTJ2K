# Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
#
# The pinned versions of Iris-HTJ2K's dependencies (development/PIPELINE.md, rule 6; CONTRIBUTING.md rule 8).
# Each is found as an installed package first, since a vcpkg port's build may not download; otherwise its
# archive is fetched and checked by SHA-256. Each is under a permissive license.

# Iris-Headers (MIT): Result and Buffer, the Iris::SIMD error codes and GPU_ALLOCATION_FAILED. The commit of its pull
# request 25 that adds GPU_ALLOCATION_FAILED (c2d380f, GpuAllocationCode_3.13; moved 2026-12-19 from ce9b5ee, main's
# merge of its pull request 24), to move to that pull request's merge once it lands. The archive's SHA-256 computed
# 2026-12-19 from two downloads of GitHub's archive of that commit.
set(IRIS_HTJ2K_DEP_HEADERS_COMMIT "c2d380f25e73cbd6a301f576be3866580c153ea2")
set(IRIS_HTJ2K_DEP_HEADERS_SHA256 "d6b40e15bb64a561cdd2fa59f8a694a93da6ea002c60c2248ff2ac3beb822e21")

# Google Highway (Apache-2.0): the kernels' SIMD backend, the release Iris-Headers and Iris-Slide pin
# (its archive's SHA-256 as Iris-Headers' cmake/dependencies.cmake records it).
set(IRIS_HTJ2K_DEP_HWY_MIN    "1.2")
set(IRIS_HTJ2K_DEP_HWY        "1.2.0")
set(IRIS_HTJ2K_DEP_HWY_SHA256 "7e0be78b8318e8bdbf6fa545d2ecb4c90f947df03f7aadc42c1967f019e63343")

# Catch2 (BSL-1.0): the tests alone, at the release Iris-Headers' tests use.
set(IRIS_HTJ2K_DEP_CATCH2        "3.15.1")
set(IRIS_HTJ2K_DEP_CATCH2_SHA256 "be23a52b85cf04cd9587612147a10b023d59ed9757fa1843cc99e615d6c0893c")

# The tests' second implementations (RTM RoundTrip_01), fetched only when the tests are built and linked into the test
# target alone, each library's headers included by one test source: OpenJPH's by tests/roundtrip_frames.cpp, OpenJPEG's by
# tests/openjpeg_codec.cpp (CONTRIBUTING.md rules 1 and 4). Never
# found as installed packages, since no port's build builds the tests. Each archive's SHA-256 read 2026-12-15 from
# GitHub's archive of the release's tag.
# OpenJPH (BSD 2-Clause): the HTJ2K encoder the tests' frames are made with, the release whose decoder design
# src/IrisHtj2kBlock.cpp ports. OpenJPEG has an HTJ2K decoder since 2.5.0 and no HTJ2K encoder through 2.5.4 (its
# NEWS.md at v2.5.4, read 2026-12-15).
set(IRIS_HTJ2K_DEP_OPENJPH        "0.33.0")
set(IRIS_HTJ2K_DEP_OPENJPH_SHA256 "3437f296ff8531b35558650b0ed7fde45cad39394329eef4064a3d4900cf101f")
# OpenJPEG (BSD 2-Clause): the independent decoder every round-tripped frame is also decoded by, the release Iris-Slide
# reads HTJ2K slides through and FrameDecode_01 is measured against.
set(IRIS_HTJ2K_DEP_OPENJPEG        "2.5.4")
set(IRIS_HTJ2K_DEP_OPENJPEG_SHA256 "a695fbe19c0165f295a8531b1e4e855cd94d0875d2f88ec4b61080677e27188a")

# The test device's (IRIS_HTJ2K_TEST_VULKAN; RTM Device_07): Vulkan-Headers (Apache-2.0 and MIT), the API's
# declarations, and volk (MIT), the run-time loader of its entry points, compiled into each test executable that runs the
# shaders, by the one source of it that defines VOLK_IMPLEMENTATION (tests/gpu_oracle_test.cpp, tests/rms_case_test.cpp).
# The release the device built here at abb5c29 used; SHA-256 as recorded then (2026-12-12).
set(IRIS_HTJ2K_DEP_VULKAN_HEADERS        "vulkan-sdk-1.4.328.0")
set(IRIS_HTJ2K_DEP_VULKAN_HEADERS_SHA256 "ff6d96541fe836f4f18a0db71c4957cdfcdbbf4d2eca1e55ca05a0a2d3483d6b")
set(IRIS_HTJ2K_DEP_VOLK                  "vulkan-sdk-1.4.328.0")
set(IRIS_HTJ2K_DEP_VOLK_SHA256           "048161dd5c099cc52e7bd48b9131a05ff96e379e26236132a7db66424e98cafa")

# The GPU stages' (IRIS_HTJ2K_GPU; RTM Device_01), built on every CI cell (RTM Build_02).
# Slang's compiler, slangc (Apache-2.0 with LLVM exception), the host tool that compiles the stages'
# shaders to SPIR-V at build time: the release the Vulkan SDK 1.4.328.0 ships, refused at any other version,
# since another release may emit other SPIR-V. Found in dependencies/ where cmake/fetch_slang.cmake put it (the CI
# cells), else as an installed program (that SDK, or a package of the same release). Each archive's SHA-256 is the
# digest GitHub gives for the release's asset (read 2026-12-14).
set(IRIS_HTJ2K_DEP_SLANG "2025.17.2")
set(IRIS_HTJ2K_DEP_SLANG_LINUX_X64_SHA256   "663cf5ea54da685b5b31e8fd2d2904e55936174b2901055e33fffbe249dd9ce3")
set(IRIS_HTJ2K_DEP_SLANG_LINUX_ARM64_SHA256 "505cf966cc6d3f8735f7c0cd002bec0b379eddd7f169e2a87a489bc8bd962c19")
set(IRIS_HTJ2K_DEP_SLANG_MACOS_ARM64_SHA256 "0d16bafa512ff707805330f80d3ad8a008cfa977b819c6ee4bfea56eb3dbf873")
set(IRIS_HTJ2K_DEP_SLANG_WINDOWS_X64_SHA256 "08faa31d1efa6ce69f9ec3bccd6ea5419cb2729a11df4e9e109a3932ab1d0940")

# The Emscripten SDK (MIT; emscripten itself MIT and University of Illinois/NCSA), a host toolchain for the CI cell
# that compiles the library for wasm32, as Iris-Slide's JavaScript module builds it: the release Iris-Slide pins
# (6.0.13), checked to be its tag's commit, fetched into dependencies/ by cmake/fetch_emsdk.cmake.
set(IRIS_HTJ2K_DEP_EMSDK        "6.0.13")
set(IRIS_HTJ2K_DEP_EMSDK_COMMIT "35659964bc2762fffec0d257997fb61475f765b7")
