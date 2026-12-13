# ARCHITECTURE.md — Iris-HTJ2K: the HTJ2K codec of the Iris family

**Status:** started 2026-12-12; decisions in §3. **Owner:** the maintainer.

This document is the design contract: what Iris-HTJ2K is for, how it is built, and its decisions and open
questions. The work that carries it out, the requirements it implies and the record of mistakes are kept
privately by the maintainers; their IDs appear here, in the code and in pull requests. The rules a pull request
is held to are [CONTRIBUTING.md](../CONTRIBUTING.md), and the pipeline's are [PIPELINE.md](PIPELINE.md).

## 1. Purpose

Iris-HTJ2K decodes, and later encodes, HTJ2K (ITU-T T.814) codestreams, the frames whole-slide scanners and
DICOM archives store, as fast as the CPU it runs on allows. Iris-Slide decodes HTJ2K-encoded slides through it
when it re-encodes them; a planned open-source scanner library, whose plan is kept privately, will encode and
decode with it; and Iris-Core, Aptix's private rendering engine, will take its GPU path. None of them holds an
HTJ2K codec of its own.

```mermaid
flowchart LR
    H["Iris-Headers<br/>Result · Buffer"] --> HTJ["Iris-HTJ2K<br/>include/IrisHtj2k.hpp<br/>Iris::SIMD kernels (Highway)"]
    HWY["Google Highway 1.2.0"] -->|"inside src/ only"| HTJ
    HTJ -->|"vcpkg overlay port"| S["Iris-Slide<br/>HTJ2K frames decoded for its encoder"]
    HTJ -.->|"planned"| SC["a planned open-source<br/>scanner library"]
    HTJ -.->|"planned: the GPU path"| C["Iris-Core"]
```

## 2. How it is built

- **One vectorised path.** Every stage is a Highway kernel in the `Iris::SIMD` namespace; Highway's scalar and
  EMU128 targets serve a CPU without vector units, so no serial codec exists beside the kernels (CONTRIBUTING.md
  rule 1).
- **The decode, stage by stage** (T.814 and T.800):

  | Stage | Clauses | Built |
  |---|---|---|
  | codestream markers (CAP, CPF, SIZ, COD, QCD, TLM, PLT, SOT, SOD) and tier 2 | T.800 Annex A and B | yes, for the subset below |
  | HT block decoder: the cleanup pass (MEL, VLC, U-VLC, MagSgn) | T.814 clause 7.3 | yes |
  | HT block decoder: the refinement passes (SigProp, MagRef) | T.814 clauses 7.4 and 7.5 | refused by name until a consumer's frames hold them |
  | inverse 5/3 wavelet | T.800 F.3 | yes |
  | inverse reversible colour transform and level shift | T.800 G.1.2, G.2 | yes |

- **The wavelet's layout.** A tile-component is one plane of `int32_t` samples, transformed in place. After a
  forward transform of L levels it holds the subbands in Mallat order: each level's region holds its low-pass
  rows above its high-pass rows, and in every row its low-pass samples before its high-pass ones. The origin's
  parity, and each lower resolution's, decides whether a row or column starts with a low-pass sample (T.800
  F.3). Each row or column is lifted as two arrays, its even and its odd samples, each with one slot at either
  end that holds T.800's whole-sample symmetric extension, so the edges run the same vector code as the
  interior.
- **The frame decoder** (`Iris::Htj2k::decode_frame`, `src/IrisHtj2kDecode.cpp`). It decodes the subset
  whole-slide DICOM frames use and refuses the rest by name: one tile in one tile-part, one quality layer, one
  precinct a resolution, three 8-bit unsigned components joined by the reversible colour transform, the 5/3
  wavelet at any number of levels, any progression order, SOP and EPH or none, and HT code blocks of a cleanup
  pass alone. The fourteen lossless HTJ2K slides read in December 2026 all write that subset (OpenJPH 0.33, RPCL,
  2 levels, 64 x 64 blocks, one pass a block). Each code block is decoded straight into its band's place in its
  component's plane, in the wavelet's layout below, so no sample is copied between stages; the planes and the
  tier-2 state are each thread's own and kept between frames.
- **The HT block decoder** (`src/IrisHtj2kBlock.cpp`) ports OpenJPH's scalar decoder and its CxtVLC tables
  (BSD 2-Clause, named in the source, CONTRIBUTING.md rule 5), with every read bounded by the segment. Step 1
  (MEL, VLC and U-VLC) walks the quads in order, since each quad's context needs the quads before it. Step 2
  (MagSgn) destuffs its bitstream once into a flat buffer and runs a Highway kernel a quad row at a time, a lane a
  quad: U_q from the exponent predictor over the row above, each quad's first bit from a running sum, then each
  sample's bits gathered at its absolute bit position and the row's top and bottom samples stored interleaved. A
  block whose samples may hold more than 25 MagSgn bits (Kmax above 24, past what a lane's 32-bit gather reaches)
  takes the same steps a quad at a time in 64-bit words.
- **The interface.** One header, `include/IrisHtj2k.hpp`, which includes only the standard library and
  Iris-Headers' `IrisTypes.hpp`. Each function takes spans or a plain struct and returns an `Iris::Result`.
- **The GPU stages** (DeviceQuestion_8). A stage that runs on a GPU is its shader, written in Slang under
  `src/shaders/` and compiled to SPIR-V by the build, and a recording function: a lambda templated on a device
  type that names the stage's buffers and dispatches through the device's operations, and holds no queue,
  batching or memory policy. `include/IrisHtj2kDevice.hpp` lists the operations a stage records through as the
  C++ concept `RecordingDevice`, and those a host adds as `ComputeDevice`, so any device type that offers them
  runs the stages: the rudimentary Vulkan device this repository builds (`src/IrisHtj2kVulkan.cpp`: Vulkan 1.3
  loaded at run time through volk, one compute queue, plain submissions ordered by a timeline semaphore), or
  another a consumer supplies. The device layer is built with `IRIS_HTJ2K_GPU`, off by default until the CI
  cells carry Slang's compiler and a Vulkan driver.
  A stage writes device-local buffers; a result the host reads is copied once into a
  host-coherent buffer after the stage, since a shader writing host memory across PCIe was measured several
  times slower (2026-12-12, on a discrete GPU without resizable BAR). Each GPU stage is held to its CPU kernel
  byte for byte. Built: the inverse colour transform (RTM Device_02); the HT cleanup pass (RTM Device_03,
  `src/shaders/ht_cleanup.slang`), one invocation a code block, whose host side lays out a batch's blocks from the
  same tier 2 the CPU runs (`append_cleanup_blocks`) and hands it the CPU decoder's own tables. The cleanup stage
  keeps each quad's step-1 entry in its block's own place in the plane, and finds the exponent predictor's v_n
  again from the samples already written, so an invocation holds no array; its bit readers are 32-bit, so no
  device needs Int64. On a discrete GPU (2026-12-13, RTX 5070) it decoded every code block of a 34,953-frame slide
  in 0.69 s of dispatch, each equal to the CPU's sample for sample. Planned, in order: the inverse wavelet, the last
  level fused with the colour transform into RGB8, a persistent upload ring (the device's `write_buffer` makes a
  staging buffer each call), and a subgroup per block for MagSgn.
- **Dispatch.** Every kernel is compiled for each attainable target (`foreach_target.h`) and the running CPU's
  best is chosen at run time (`HWY_DYNAMIC_DISPATCH`, DynamicDispatch_1.4), as Iris-Slide's tensor kernels are.
- **The build.** The static library `IrisHtj2k` (alias `Iris::Htj2k`), installed as the CMake package
  `IrisHtj2k`; its dependencies are found as installed packages first, else fetched by SHA-256
  (`cmake/dependencies.cmake`).

## 3. Decisions and questions

Each answer changes only by a dated amendment in its row.

| Q | Question | Answer |
|---|---|---|
| HomeQuestion_1 | Where does the family's HTJ2K codec live? | **Decided 2026-12-11: here**, one public repository for decode and encode, CPU and GPU, since three codebases use it and it is larger than any primitive Iris-Headers carries. The reversible transforms Iris-Headers' `Iris::SIMD` held move here (KernelsMoved_1.2) |
| LicenceQuestion_2 | Which licence? | **Decided 2026-12-12: MIT**, as every Iris repository beside it is; the moved kernels were MIT already |
| VocabularyQuestion_3 | Does Iris-Headers change for this codec? | **Decided 2026-12-12: no.** This repository's API is its own header, included only by its consumers, and it uses Iris-Headers' shared types (`Result`, `Buffer`). Its refusals carry Iris-Headers' existing `Iris::SIMD` codes, `HeadersError::SIMD_INVALID_ARGUMENT` and `SIMD_ALLOCATION_FAILED`, under `Domain::IRIS_HEADERS`, so no domain or code is added there |
| ScopeQuestion_4 | How much codec? | **Decided 2026-12-12: minimal functionality, maximal efficiency.** Decode first, and only what a consumer calls; the decoder is held to fewer thread-seconds than OpenJPEG 2.5.4 on the same frames (FasterThanOpenJpeg_2.5); the encoder is added when a consumer needs it |
| PatentQuestion_5 | How are patents handled? | **Decided 2026-12-12:** they are avoided where the design allows, and the decoder follows T.814's published method, as OpenJPEG's decoder does |
| SerialPathQuestion_6 | Is there a scalar codec beside the kernels? | **Decided 2026-12-11: no.** Every stage is a Highway kernel (CONTRIBUTING.md rule 1) |
| DeviceQuestion_8 | How do the GPU stages reach a device, and does an open build run them? | **Decided 2026-12-12:** a stage is its SPIR-V and a recording function templated on the device type, and a device is any type that offers the operations of the concepts `RecordingDevice` and `ComputeDevice`; a template argument is the seam, so this repository depends on no device's runtime type. An open build runs the stages on the rudimentary Vulkan device built here, where the system offers Vulkan 1.3, and on the CPU kernels otherwise. The device layer's header, `IrisHtj2kDevice.hpp`, and the generated header of the stages' SPIR-V it includes, are the installed headers that name a GPU (CONTRIBUTING.md rule 7); neither includes a Vulkan header. Each call's contract names where its result lies, device-local or host-coherent |

### Open questions

| Q | Question | Facts |
|---|---|---|
| DeviceErrorQuestion_9 | Which code does a device failure carry? | A refusal of a stage's arguments carries `SIMD_INVALID_ARGUMENT`, as the CPU kernels' do (VocabularyQuestion_3), and a device out of memory `SIMD_ALLOCATION_FAILED`. A system with no Vulkan loader, or no device with Vulkan 1.3 and a compute queue, is an expected outcome: `create_vulkan_device` returns a warning with no device, its message naming which, and the caller runs the CPU kernels, telling it apart by severity alone. Proposed answer, to confirm: a Vulkan call that fails on a device that exists carries `SIMD_INVALID_ARGUMENT` naming the call and its `VkResult`, since no existing code names a device's failure and Iris-Headers gains none |
| OracleQuestion_7 | Which whole-frame fixtures does the block decoder's test use? | OpenJPEG 2.5.4 decodes HTJ2K but does not encode it; OpenJPH encodes it. A fixture is a stub the test builds or a small committed codestream, never a slide. Today the test builds frames of empty packets and cleanup segments worked by hand from T.814; a codestream with real code blocks needs an encoder, OpenJPH's or one in the test. Outside the repository, every frame of fourteen local slides (306,168 frames) decoded byte for byte as OpenJPEG 2.5.4 decodes them, in 2.32 times fewer thread-seconds with the Highway kernels dispatched to AVX2 (2026-12-13) |
| BlockSerialQuestion_10 | Is the HT cleanup's step 1 within rule 1? | Step 1 (MEL, VLC, U-VLC) is serial by T.814's design: each quad's codeword is read with a context made from the quads decoded before it, so no lane can start before the one beside it. It is scalar code inside the block decoder's source, with no second version beside it. Step 2, the wavelet and the colour transform are where vectors apply, and each is a Highway kernel. Proposed answer, to confirm: rule 1 reads "every stage is a Highway kernel where the stage has lanes to give"; the serial walk is named in the source as the exception |
