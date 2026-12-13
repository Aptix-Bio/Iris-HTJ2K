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
    CI --> TEST["tests<br/>Linux clang · gcc<br/>macOS clang<br/>Windows ClangCL · cl"]
    RV --> BOT["1. Aptix Review Agent"] --> UPD["2. Update PR from Agent"]
```

## Rules

1. **Two workflows.** `ci.yml` builds and tests every pull request that is not a draft, and runs by hand; a
   new commit cancels the running run of the same ref. It runs on no branch push, since runner minutes are
   billed and a pull request is where a result is wanted. `review.yml` runs the review bot on every pull request
   that is not a draft (rules 8 and 9).
2. **Every job runs on a pinned Blacksmith label**: Linux on `blacksmith-2vcpu-ubuntu-2404`, Windows on
   `blacksmith-2vcpu-windows-2025` (Visual Studio Build Tools 2022 with the ClangCL toolset and MSVC's `cl`),
   macOS on `blacksmith-6vcpu-macos-15`, from
   [Blacksmith's runner overview](https://docs.blacksmith.sh/blacksmith-runners/overview) (read 2026-11-24 for
   Iris-Headers' identical rule). `cmake/check_runner_labels.cmake` fails on any other label, and
   `.github/actionlint.yaml` declares these three so actionlint knows them.
3. **Every test runs on every cell** (RTM Build_01). The `tests` cells configure, build and run every test:
   Linux with Ninja and `clang++` and with `g++`, macOS with Ninja and `clang++`, Windows with the default Visual
   Studio generator under `-T ClangCL` and under `cl`, since users build open-source consumers with either. The
   dependencies are fetched at their pins (rule 6), as no cell has them installed.
4. **A `run:` step calls CMake**, and its logic lives in CMake or a `cmake -P` script under `cmake/`, which runs
   the same on every operating system's shell and locally. The `workflow-rules` job runs
   `check_runner_labels.cmake` and `check_review_configuration.cmake` (RTM Pipeline_01). The steps that remain
   shell are Ninja's install on Linux and the configure, build and test lines.
5. **Release by default.** A single-configuration configure that names no build type builds Release, so a
   kernel is never measured or shipped at -O0.
6. **Pin what can move.** Every action is pinned by its full commit SHA with its version in a comment; the review
   bot at `GOVERNANCE_COMMIT`; Iris-Headers by commit, Highway and Catch2 by release, Vulkan-Headers and volk by
   tag, each with the SHA-256 of its archive, in `cmake/dependencies.cmake`; Slang's compiler, a host tool
   found installed, by its release, which the configure checks.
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
