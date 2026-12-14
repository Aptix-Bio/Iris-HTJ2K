# The pinned versions of Iris-HTJ2K's dependencies (development/PIPELINE.md, rule 6; CONTRIBUTING.md rule 8).
# Each is found as an installed package first, since a vcpkg port's build may not download; otherwise its
# archive is fetched and checked by SHA-256. All three are under permissive licences.

# Iris-Headers (MIT): Result and Buffer, and the Iris::SIMD error codes. Its main at the merge of its pull
# request 24 (ce9b5ee). The archive's SHA-256 read 2026-12-12 from GitHub's archive of that commit.
set(IRIS_HTJ2K_DEP_HEADERS_COMMIT "ce9b5ee73adc8260567c3ac2e5808fb80accf4ab")
set(IRIS_HTJ2K_DEP_HEADERS_SHA256 "39f47259068d4489a72e38b0e65d6acc2c385e6bb767ef76bb5682e537968fe9")

# Google Highway (Apache-2.0): the kernels' SIMD backend, the release Iris-Headers and Iris-Slide pin
# (its archive's SHA-256 as Iris-Headers' cmake/dependencies.cmake records it).
set(IRIS_HTJ2K_DEP_HWY_MIN    "1.2")
set(IRIS_HTJ2K_DEP_HWY        "1.2.0")
set(IRIS_HTJ2K_DEP_HWY_SHA256 "7e0be78b8318e8bdbf6fa545d2ecb4c90f947df03f7aadc42c1967f019e63343")

# Catch2 (BSL-1.0): the tests alone, at the release Iris-Headers' tests use.
set(IRIS_HTJ2K_DEP_CATCH2        "3.15.1")
set(IRIS_HTJ2K_DEP_CATCH2_SHA256 "be23a52b85cf04cd9587612147a10b023d59ed9757fa1843cc99e615d6c0893c")

# The GPU stages' (IRIS_HTJ2K_GPU; RTM Device_01).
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
