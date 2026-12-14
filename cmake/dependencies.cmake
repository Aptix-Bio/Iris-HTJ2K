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
# shaders to SPIR-V at build time: the release the Vulkan SDK 1.4.328.0 ships, found as an installed
# program (that SDK, or a package of the same release), and refused at any other version, since another
# release may emit other SPIR-V.
set(IRIS_HTJ2K_DEP_SLANG "2025.17.2")
