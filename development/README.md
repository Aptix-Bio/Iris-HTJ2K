# development/

How Iris-HTJ2K is designed and built. The design contract is [ARCHITECTURE.md](ARCHITECTURE.md); the
pipeline's rules are [PIPELINE.md](PIPELINE.md); the rules a pull request is held to are the repository's
[CONTRIBUTING.md](../CONTRIBUTING.md).

The maintainers keep the family's general conventions for code, planning and CI privately, and with them this
repository's work breakdown, requirement rows and errata; the review bot reads them from its own checkout, and
its findings name the rule they apply. The IDs below name their entries in ARCHITECTURE.md, in the code and in
pull requests.

| File | Use it to… |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | know what Iris-HTJ2K is for, how it is built, and every decision and open question (§3) |
| [PIPELINE.md](PIPELINE.md) | the numbered rules of the workflows: the test cells, the CMake checks, pins, settings and the review workflow |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | the numbered rules a pull request is held to |
| README.md (this file) | the files of this folder and the ID scheme |

```mermaid
flowchart LR
    ARCH["ARCHITECTURE.md<br/>design · decisions · questions"] --> CON["CONTRIBUTING.md<br/>the rules a pull request is held to"]
    ARCH --> PIPE["PIPELINE.md<br/>workflows · checks · settings"]
    CON --> PR["pull request<br/>names its work items and rows"]
    PIPE --> PR
    PR -->|"reviewed against the rubric"| BOT["review bot<br/>also reads the privately kept<br/>conventions and work breakdown"]
    BOT -->|"a decision changed"| ARCH
```

## Identifiers

Every ID says what it is and is spelled out; no abbreviations.

| Kind | Form | Example |
|---|---|---|
| WBS package | `PascalCaseName_<n>` | `Scaffold_1` |
| WBS item | `PascalCaseName_<n>.<m>` | `KernelsMoved_1.2` |
| Decision or question | `PascalCaseNameQuestion_<n>`, numbered across ARCHITECTURE.md §3 | `LicenceQuestion_2` |
| RTM row | `PascalCaseArea_<nn>` | `Transform_01` |
| Goal | `Goal_<nn>` | `Goal_01` |

Code carries `// RTM <ID>` (C++) or `# RTM <ID>` (CMake, workflows); a Catch2 test carries `[<ID>]`.

**Identifiers are stable.** An ID is never renumbered or reused, because commits, pull requests, code comments
and other repositories refer to it. New work takes the next free number in its package or area; dropped work
keeps its ID, struck through, with its reason; a retired requirement row keeps its ID with the status `Retired`.

## Tracing a change

A pull request's description names the work items it completes or advances and the requirement rows it touches;
the ticks and statuses, each linking the commit that did the work,
`[1234567](https://github.com/Aptix-Bio/Iris-HTJ2K/commit/<full hash>)`, are kept privately with the work
breakdown, and the review bot checks every link without the model. A decision is recorded, dated, in its
ARCHITECTURE.md §3 row. Commits are staged by explicit path.
