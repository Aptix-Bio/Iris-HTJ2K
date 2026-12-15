# PIPELINE.md — Iris-HTJ2K's pipeline rules

The rules of this repository's workflows, their checks, pins and settings, numbered so that a commit or a review
can cite them. The family's general CI conventions are kept privately by the maintainers, and the review bot's
findings name the rule they apply. Written 2026-12-12, with the repository, from the rules Iris-Headers' pipeline
follows.

```mermaid
flowchart LR
    PR["pull request<br/>(not a draft)"] --> CI["ci.yml"]
    PR --> RV["review.yml<br/>pull_request_target"]
    CI --> RULES["workflow rules<br/>runner labels · review configuration"]
    RULES --> LINUX["_tests.yml: Linux<br/>x64 clang · gcc<br/>arm64 clang (SVE)<br/>the shaders on Mesa's lavapipe"]
    LINUX --> OTHERS["_tests.yml: macOS clang<br/>Windows ClangCL · cl"]
    RULES --> WASM["wasm32<br/>Emscripten, the tests under Node"]
    RV --> BOT["1. Aptix Review Agent"] --> UPD["2. Update PR from Agent"]
```

## Rules

1. **Two workflows, and one they share.** `ci.yml` builds and tests every pull request that is not a draft, and
   runs by hand, its test cells through the reusable `_tests.yml` (rule 3); a new commit cancels the running run of the same ref. It runs on no branch push, since runner minutes are
   billed and a pull request is where a result is wanted. `review.yml` runs the review bot on every pull request
   that is not a draft (rules 8 and 9).
2. **Every job runs on a pinned Blacksmith label**: Linux x64 on `blacksmith-2vcpu-ubuntu-2404`, Linux arm64 on
   `blacksmith-4vcpu-ubuntu-2404-arm` (added 2026-12-14 for Highway's SVE targets), Windows
   on `blacksmith-2vcpu-windows-2025` (Visual Studio Build Tools 2022 with the
   ClangCL toolset and MSVC's `cl`), macOS on `blacksmith-6vcpu-macos-15`, from
   [Blacksmith's runner overview](https://docs.blacksmith.sh/blacksmith-runners/overview) (read 2026-11-24 for
   Iris-Headers' identical rule, whose labels include the `-arm` images; the arm64 cell ran green on it at 88be330).
   `cmake/check_runner_labels.cmake` fails on any label outside Blacksmith's documented forms, and
   `.github/actionlint.yaml` declares these four so actionlint knows them.
3. **Every test runs on every cell** (RTM Build_01, Build_02, Build_03). One reusable workflow, `_tests.yml`,
   configures, builds and runs every test with the GPU stages on, one job a cell; `ci.yml` calls it for the Linux
   cells, x64 with Ninja and `clang++` and with `g++` and arm64 with `clang++` (Highway's scalable SVE targets compile
   there alone), and, once those pass, for macOS with Ninja and `clang++` and Windows with the default Visual Studio
   generator under `-T ClangCL` and under `cl`, since users build open-source consumers with either. The `wasm` job
   compiles the library and its tests for wasm32 with Emscripten, as Iris-Slide's JavaScript module compiles the
   library, where `size_t` is 32 bits, and runs every test under Node, the emulator Emscripten's toolchain names to
   ctest. The dependencies are fetched at their pins (rule 6), as no cell has them installed. The Linux cells also run
   the GPU stages' shaders against their oracles (RTM Device_07), with `-DIRIS_HTJ2K_TEST_VULKAN=ON`, on Mesa's software
   Vulkan driver, lavapipe, and Vulkan's loader, installed from the runner's package index (`mesa-vulkan-drivers`,
   `libvulkan1`, Ubuntu 24.04's Mesa 25.2). The macOS and Windows cells run the rest, the
   shaders' tests excepted: their runner images carry no Vulkan driver, Mesa publishes no Windows build of lavapipe for a
   package index to install, and macOS would need MoltenVK and the Vulkan SDK set up on its runner, which is not done
   yet. Every cell compiles the shaders with the same pinned slangc release, so the SPIR-V the Linux cells run is
   the SPIR-V every platform's build carries. Every cell runs the lossless round trip (RTM RoundTrip_01, RoundTrip_02):
   frames encoded by OpenJPH, the J2K chain's by OpenJPEG first, decoded by OpenJPEG and by every SIMD target the cell
   built.
4. **A `run:` step calls CMake**, and its logic lives in CMake or a `cmake -P` script under `cmake/`, which runs
   the same on every operating system's shell and locally. The `workflow-rules` job runs
   `check_runner_labels.cmake` and `check_review_configuration.cmake` (RTM Pipeline_01). The steps that remain
   shell are the installs of Ninja and ccache (Linux), of Mesa's software Vulkan driver (the Linux cells) and of ccache
   (macOS), and the configure, build and test lines.
5. **Release by default.** A single-configuration configure that names no build type builds Release, so a
   kernel is never measured or shipped at -O0.
6. **Pin what can move.** Every action is pinned by its full commit SHA with its version in a comment; the review
   bot at `GOVERNANCE_COMMIT`; Iris-Headers by commit, Highway and Catch2 by release, each with the SHA-256 of
   its archive, in `cmake/dependencies.cmake`; Slang's compiler, a host tool, by its release and the SHA-256 of
   each platform's archive (Linux x64 and arm64, macOS arm64, Windows x64), fetched into `dependencies/` by
   `cmake/fetch_slang.cmake` on the CI cells and found installed elsewhere, the configure checking its version
   (RTM Build_02); the Emscripten SDK by its release, 6.0.13, and its tag's commit, fetched into `dependencies/emsdk`
   by `cmake/fetch_emsdk.cmake` for the wasm32 job (RTM Build_03); the tests' second implementations, OpenJPH 0.33.0 and
   OpenJPEG 2.5.4, by release and the SHA-256 of their archives, fetched only when the tests are built and linked into
   the test targets alone (RTM RoundTrip_01); and the test device's Vulkan-Headers and volk, by the Vulkan SDK tag
   1.4.328.0 and their archives' SHA-256, fetched only with `IRIS_HTJ2K_TEST_VULKAN` (RTM Device_07).
7. **Least privilege, bounded.** Every workflow starts from `permissions: {}` and each job grants what it uses;
   every checkout has `persist-credentials: false`; text a pull request's author chose reaches a script only
   through `env:`; every job has `timeout-minutes`. A job that needs a variable or secret names each missing one
   in its first step, `cmake -P cmake/require_settings.cmake`, which receives only `true` or `false` for each.
   `review.yml` needs the secrets `ANTHROPIC_KEY` and `GOVERNANCE_READ_TOKEN`; `ci.yml` needs none.
8. **The review workflow is safe under `pull_request_target`.** No step checks out, builds or runs the pull
   request's head: each job checks out the default branch's commit (`github.sha`), and the head reaches the bot
   only as `HEAD_SHA`. The `review` job holds `ANTHROPIC_KEY` with `contents: read` and `pull-requests: read`,
   and alone declares `cache-mode: write` for its conversation; the `code-review` job holds
   `pull-requests: write` and no key; both run only for a pull request from a branch of this repository, and
   `fork-skipped` states why a fork's gets no model review. The bot is checked out from Aptix-Bio/governance at
   `GOVERNANCE_COMMIT` with `GOVERNANCE_READ_TOKEN`, which reaches that checkout step and, as `planning-token`,
   the bot's action, which fetches the privately kept rules and plans read-only; no other step receives it.
   `cmake/check_review_configuration.cmake` fails naming each broken property.
9. **The rubric is read from the default branch.** `.github/review/rubric.toml` names the family's shared items,
   with this repository's guidance for each, and this repository's own documents, read from the default branch
   so that a pull request cannot change the rules it is judged by. The shared rules and items, this repository's
   own review items, and its work breakdown, requirement rows and errata are kept privately and named by file
   name only. The rubric, `review.yml`, CODEOWNERS and `cmake/` are code-owner files.
10. **Cheapest first, and everything restorable cached** (decided 2026-12-15 by the maintainer; RTM Pipeline_02). The macOS and
    Windows cells start only once the Linux cells pass, since their minutes bill at a multiple of Linux's. Each job
    restores its caches at the top and saves each straight after the step that fills it: Slang's compiler and the
    Emscripten SDK keyed by the hash of the files that pin them, saved after their fetch; on the cells that build with
    Ninja (Linux, macOS), ccache's objects keyed by the cell and the commit with a restore prefix of the cell, saved
    after the build whatever its outcome, so a failing test keeps them. The Windows cells' Visual Studio generator
    takes no compiler launcher, so they cache Slang's compiler alone, and Emscripten's compiler is left out of ccache,
    whose support of it is unconfirmed. Iris-Headers, Highway and Catch2 are small archives fetched by FetchContent at
    each configure; their builds are cached through ccache where it runs.
11. **Integration tests run on a machine that holds their data** (decided 2026-12-15 by the maintainer; RTM
    RoundTrip_03). `-DIRIS_HTJ2K_INTEGRATION_TESTS=ON` builds `IrisHtj2kIntegrationTests` through
    `cmake/integration_tests.cmake`, a function that finds libdicom (MIT) for these tests alone, as the vcpkg port's
    CMake package `unofficial-libdicom` (named by `unofficial-libdicom_DIR`) or pkg-config's `libdicom`, since libdicom
    builds with Meson, which FetchContent cannot build. Its one case reads a whole slide of NCI's RMS-Mutation-Prediction
    collection (Imaging Data Commons, CC BY 4.0), named by the environment variable `IRIS_HTJ2K_RMS_SLIDE` and mapped
    read-only through Iris-Headers' `Iris::Memory` (its source compiled into the test, as Iris-Slide compiles it): each JPEG
    2000 lossless frame decoded by OpenJPEG, transcoded to HTJ2K by OpenJPH and decoded by every SIMD target built,
    equal to its JPEG 2000 pixels. No CI cell builds them, and no slide is committed or hosted for them; their test is
    labelled `integration`, so `ctest -LE integration` leaves it out of a run that has no slide.
