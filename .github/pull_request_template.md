<!--
Iris-HTJ2K pull request. CONTRIBUTING.md gives the rules it is held to; the decisions are in
development/ARCHITECTURE.md (§3) and the ID scheme in development/README.md. Write "None" in a
section that does not apply; never delete one. The review bot reads this description as data and
checks it against the diff (.github/review/rubric.toml).

"Agent review" at the bottom is not yours to tick: the review bot rewrites it on every run. A pull
request from a fork gets no model review; a maintainer reviews it.
Branch name: <kind>/<WorkPackage>_<n>, e.g. feature/Scaffold_1.
-->

## Summary

<!-- Two or three sentences: what this delivers, and why. -->

## WBS

<!-- Name the work items this change completes or advances, spelled out, with the evidence for
each; the ticks, each linking the commit that did the work, are kept privately with the work
breakdown, and the review bot checks every link. -->

- **_WorkPackage_n.n_**: _what this change does for it_ — _evidence_

## RTM

<!-- Name the requirement rows this change adds or moves, with the evidence; the rows' status, each
linking the commit that did the work, is kept privately with the work breakdown. A mistake that
reached main, a consumer or a measurement is named under "Failures fixed". "None" if none. -->

| Row | Change | Evidence |
|---|---|---|
| _Area_nn_ | _Planned → Implemented → Verified_ | _test tagged `[Area_nn]` or `// RTM Area_nn`, file_ |

## Decisions

<!-- Decisions made or changed, one line each, dated, each stated as a plain requirement, with
the consequence; recorded in ARCHITECTURE.md §3 (e.g. LicenceQuestion_2). "None" if none. -->

## Measurements

<!-- Numbers this change was decided on (throughput, latency, size), with the machine, the
compiler and the date; anything unmeasured marked (to measure). "None" if none. -->

## Test results

<!-- Per CI cell from the final run of this branch, with links. -->

| Cell | Result | Run |
|---|---|---|
| _tests (Linux, clang)_ | _n / n_ | _link_ |

## Red first

<!-- The run that failed before the change made it pass: the command, its failing output, and the
commit it ran at. A test that records existing behaviour says so. -->

## Failures fixed

<!-- Every test or CI failure met while doing this work that needed a change: symptom, root cause,
fix, and why the fix is right. "None" if none. -->

| Cell / step | Symptom | Root cause | Fix | Commit |
|---|---|---|---|---|

## Clinical impact

<!-- A change to what a decode produces (a sample, a colour, a size, an orientation) changes what a
pathologist sees in every slide decoded through it: say what changes and why, and the evidence that
a reversible decode is still exact. "None: no decoded output changes" if so. -->

## Consumer impact

<!-- What a consumer must change for a change to the public header, the CMake package or a pin,
and the commits a moved pin goes between. A change that needs a consumer's change names its pull
request and the order of the merges, this repository first. "None: no consumer compiles anything
this changes" if so. -->

- Iris-Slide: _none / what changes, its pull request_
- Merge order: _none / e.g. this, then Iris-Slide#n_

## Security impact

- New input parsed from a codestream, a file or the network? _no / yes: where, and how every length is bounded_
- New or upgraded dependency? _no / yes: name, version, licence, pinned hash_
- New permission, secret, variable, environment or token? _no / yes: which, and why_
- Patient data, slide metadata, secrets or local paths anywhere in the diff or logs? _no_

## AI authorship

<!-- Required. Which parts an AI agent wrote, with which tool and model, and what the human did
(directed, reviewed line by line, rewrote). -->

- Written by: _the maintainer / an AI agent (tool, model) / both — which parts_

## Agent review

<!-- Owned by the review bot. Hand edits are overwritten on its next run. -->
<!-- review-bot:begin -->
- [ ] **Traceability** — work items named; ticks carry evidence and a link to the work commit
- [ ] **StyleGuide** — the style guide and CONTRIBUTING.md followed
- [ ] **MinimumSurface** — no near-duplicates, Iris-Headers' types reused, nothing ahead of its work package
- [ ] **TestsFirst** — new behaviour tested, shown red first; per-cell results; no test weakened
- [ ] **AbiAndConsumers** — consumer impact stated; a coordinated change names its merge order
- [ ] **PublicRepository** — nothing private named, no quotations, no local paths, no patient data
- [ ] **SecurityImpact** — section above filled in and matches the diff
- [ ] **Pipeline** — SHA pins, `permissions: {}`, untrusted input via `env:`, CMake scripts, bounded jobs
- [ ] **DataProtection** — no slides, patient data, secrets, keys or binaries
- [ ] **Documentation** — Mermaid diagrams match the code; decisions recorded (advisory)
- [ ] **ClinicalIntegrity** — a change to decoded output listed under Clinical impact with its reason
- [ ] **AgentDisclosure** — AI authorship disclosed and specific
- [ ] **Htj2kExactAgainstTheStandard** — every stage tested against the ITU-T equations on every cell, red against a broken kernel
- [ ] **Htj2kOnePath** — every stage in Highway through Iris::SIMD; no serial codec, no linked codec
- [ ] **Htj2kBoundedInput** — every length, offset and count from a codestream checked before use

_Not yet reviewed._
<!-- review-bot:end -->
