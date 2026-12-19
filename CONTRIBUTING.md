# Contributing to Iris-HTJ2K

Iris-HTJ2K is the HTJ2K codec of the Iris family: one public header, `include/IrisHtj2k.hpp`, its kernels under
`src/`, their tests under `tests/`, and a CMake build. This page lists the rules a pull request is held to, as
facts of this codebase. The design they serve, and every decision with its date, is
[development/ARCHITECTURE.md](development/ARCHITECTURE.md); the pipeline's rules are
[development/PIPELINE.md](development/PIPELINE.md). The family's general conventions for code, plans and CI are
kept privately by the maintainers; the review bot's findings name the rule they apply.

These rules were written 2026-12-12, with the repository. Each is numbered, so that a review or a commit can
cite it.

## Build and test

```bash
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=clang++
cmake --build build
ctest --test-dir build --output-on-failure --no-tests=error
cmake -P cmake/check_runner_labels.cmake          # the pipeline checks (PIPELINE.md)
cmake -P cmake/check_review_configuration.cmake
```

## The codec

1. **One vectorized path.** Every stage is a Highway kernel in `Iris::SIMD`. A CPU without vector units runs the
   same source through Highway's scalar and EMU128 targets, so no hand-written scalar version of a stage exists
   beside its kernel, and no codec library (OpenJPEG, OpenJPH, Kakadu, Grok) is linked into the library.
2. **Exact against the standard.** Each stage is tested against an oracle written from the ITU-T T.800 or T.814
   clause it implements, cited in the test. A reversible stage uses integer arithmetic alone, floor division by
   an arithmetic right shift, and equals its oracle sample for sample; no tolerance is applied to it.
3. **Bounded input.** A codestream is untrusted. Every length, offset and count read from it is checked against
   the bytes that remain and the standard's limits before it indexes memory, sizes an allocation or bounds a
   loop, and a refusal names the marker or field and its value.
4. **Highway stays inside `src/`.** The public header includes only the standard library and Iris-Headers, so a
   consumer compiles none of Highway's headers and its build flags cannot disagree with the library's. A
   library a test compares against is included by one test source alone. A test reaches Highway's targets through
   `Iris::SIMD` (`simd_targets`, `choose_simd_target`).
5. **A design ported from another implementation names it and its license** in the source that ports it, and is
   under a permissive license (BSD, MIT, Apache); copyleft code is never read for a port. Patents are avoided
   where the design allows: the method followed is the standard's published one.

## Errors and the interface

6. **Every public function returns an `Iris::Result` and is `noexcept`.** A value it produces is written
   through a span or an output reference. A refusal carries `Iris::Domain::IRIS_HEADERS` with
   `HeadersError::SIMD_INVALID_ARGUMENT` (or `SIMD_ALLOCATION_FAILED` when working memory cannot be had), the
   codes Iris-Headers holds for `Iris::SIMD` kernels, and the offending value in its message. A device's buffer or
   memory it cannot allocate is `GPU_ALLOCATION_FAILED` (amended 2026-12-19, DeviceErrorQuestion_9). Nothing is printed
   in place of returning the failure.
7. **The public header is short.** It holds what a caller writes, each declaration with its doc comment stating
   every argument's contract; helpers are file-local in an anonymous namespace in their source. No GPU API and
   no Highway type appears in it. The GPU stages' header is the device layer's, in `priv/` (rule 15).
8. **Dependencies are pinned** in `cmake/dependencies.cmake`, by commit or release and SHA-256, under permissive
   licenses, and are found as installed packages first, since a vcpkg port's build may not download.

## Tests

9. **New behavior is shown red first.** A new stage's test is run against a mutated kernel (a division rounding
   toward zero in place of the floor, an extension applied at an internal seam, a parity ignored) and shown
   failing before the pull request quotes its green run.
10. **Every test runs on every CI cell** (PIPELINE.md, rule 3), the shaders' tests on each cell with a Vulkan driver
    (rule 16) and the integration tests on a machine that holds their slide (PIPELINE.md, rule 11), and every test name, Catch2 tags included, is
    printable ASCII, since ctest passes the name to Catch2 as a filter and Windows mangles other characters.

17. **A lossless frame's oracle is its image** (decided 2026-12-15 by the maintainer, OracleQuestion_7). The round
    trip encodes images with OpenJPH (BSD 2-Clause, the HTJ2K encoder; OpenJPEG has none) and decodes each frame with
    OpenJPEG 2.5.4 and with this library on every Highway target built; each decode equals the image, which T.800's
    reversible path guarantees of any right decoder. Its CI case, the J2K chain, makes 8 x 8 tiles of noise JPEG 2000
    lossless with OpenJPEG first, as slides store their frames. Each library's headers are included by one test source
    alone (rule 4).

## Identifiers and pull requests

11. **Identifiers are spelled out and stable.** Work items and requirement rows follow the scheme in
    [development/README.md](development/README.md); an ID is never renumbered or reused. Code carries
    `// RTM <ID>` (C++) or `# RTM <ID>` (CMake, workflows), and a Catch2 test the tag `[<ID>]`.
12. **One open pull request at a time.** Its branch is `<kind>/<WorkPackage>_<n>`, named before the first push,
    since renaming a pull request's head branch closes the pull request; further work goes onto that branch while
    it is open.
13. **The description follows `.github/pull_request_template.md`.** It names the work items and requirement rows
    the change advances; their ticks, each linking the commit that did the work, are kept privately with the
    work breakdown, and the review bot checks every link. The "Agent review" boxes are the bot's.
14. **Nothing private, nothing personal.** This repository is public under MIT: no private product, repository,
    host or cloud project is named, no one is quoted, no path on a contributor's machine appears, and no patient
    data, slide file or secret is committed. A test builds the codestream it needs.

## The device layer

15. **The device layer lives in `priv/`** (DeviceQuestion_8, amended 2026-12-15). `priv/IrisHtj2kDevice.hpp`, built
    with `IRIS_HTJ2K_GPU` and installed for the programs that plug their device into the GPU stages, holds the
    concepts that list the operations a device offers, the stages' types and the recording functions templated on a
    device type, and includes the stages' SPIR-V from headers the build generates. What a program writes comes first,
    each declaration with its doc comment stating every argument's contract; the recording functions' bodies follow
    below a divider. Neither it nor the generated headers include a Vulkan header, and the library holds no Vulkan code:
    the consumer supplies the device. The tests alone hold one (rule 16).
16. **The tests run the shaders on a device of their own** (decided 2026-12-15 by the maintainer, DeviceQuestion_8's
    amendment). `tests/vulkan_test_device.hpp` is the plainest Vulkan compute device the stages' concepts admit, written
    for these tests from the Vulkan specification and kept only as far as they need: one queue, host-visible buffers, a submission waited on. The GPU stages'
    tests run each shader on it against the oracle its CPU kernel is held to, on Mesa's software driver on the Linux CI
    cells and on a GPU where one is present (PIPELINE.md, rule 3). It is no model for a consumer's device, and nothing
    outside `tests/` includes it.
