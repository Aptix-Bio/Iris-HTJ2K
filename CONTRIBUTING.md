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

1. **One vectorised path.** Every stage is a Highway kernel in `Iris::SIMD`. A CPU without vector units runs the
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
   library a test compares against is included by one test source alone.
5. **A design ported from another implementation names it and its licence** in the source that ports it, and is
   under a permissive licence (BSD, MIT, Apache); copyleft code is never read for a port. Patents are avoided
   where the design allows: the method followed is the standard's published one.

## Errors and the interface

6. **Every public function returns an `Iris::Result` and is `noexcept`.** A value it produces is written
   through a span or an output reference. A refusal carries `Iris::Domain::IRIS_HEADERS` with
   `HeadersError::SIMD_INVALID_ARGUMENT` (or `SIMD_ALLOCATION_FAILED` when working memory cannot be had), the
   codes Iris-Headers holds for `Iris::SIMD` kernels, and the offending value in its message. Nothing is printed
   in place of returning the failure.
7. **The public header is short.** It holds what a caller writes, each declaration with its doc comment stating
   every argument's contract; helpers are file-local in an anonymous namespace in their source. No GPU API and
   no Highway type appears in it. The exception is the device layer (DeviceQuestion_8), built with
   `IRIS_HTJ2K_GPU`: `include/IrisHtj2kDevice.hpp` holds the GPU stages' recording functions templated on a
   device type, the concepts that list the operations a device offers, and the rudimentary Vulkan device's
   declaration, and includes the stages' SPIR-V from a header the build generates. Neither includes a Vulkan
   header (neither `IrisHtj2kDevice.hpp` nor the generated `IrisHtj2kShaderInverseColour.hpp`), so a consumer
   compiles and links nothing of Vulkan, which is loaded at run time.
8. **Dependencies are pinned** in `cmake/dependencies.cmake`, by commit or release and SHA-256, under permissive
   licences, and are found as installed packages first, since a vcpkg port's build may not download.

## Tests

9. **New behaviour is shown red first.** A new stage's test is run against a mutated kernel (a division rounding
   toward zero in place of the floor, an extension applied at an internal seam, a parity ignored) and shown
   failing before the pull request quotes its green run.
10. **Every test runs on every CI cell** (PIPELINE.md, rule 3), and every test name, Catch2 tags included, is
    printable ASCII, since ctest passes the name to Catch2 as a filter and Windows mangles other characters.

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
