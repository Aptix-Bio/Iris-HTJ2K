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
    H["Iris-Headers<br/>Result · Buffer"] --> HTJ["Iris-HTJ2K<br/>include/IrisHtj2k.hpp: Iris::SIMD kernels (Highway)<br/>priv/IrisHtj2kDevice.hpp: the GPU stages"]
    HWY["Google Highway 1.2.0"] -->|"inside src/ only"| HTJ
    HTJ -->|"vcpkg overlay port: the CPU decode,<br/>and the GPU stages on its open Vulkan device"| S["Iris-Slide<br/>HTJ2K frames decoded for its encoder"]
    HTJ -.->|"planned"| SC["a planned open-source<br/>scanner library"]
    HTJ -->|"the GPU stages on its own device"| C["Iris-Core"]
```

## 2. How it is built

- **One vectorized path.** Every stage is a Highway kernel in the `Iris::SIMD` namespace; Highway's scalar and
  EMU128 targets serve a CPU without vector units, so no serial codec exists beside the kernels (CONTRIBUTING.md
  rule 1).
- **The decode, stage by stage** (T.814 and T.800):

  | Stage | Clauses | Built |
  |---|---|---|
  | codestream markers (CAP, CPF, SIZ, COD, QCD, TLM, PLT, SOT, SOD) and tier 2 | T.800 Annex A and B | yes, for the subset below |
  | HT block decoder: the cleanup pass (MEL, VLC, U-VLC, MagSgn) | T.814 clause 7.3 | yes |
  | HT block decoder: the refinement passes (SigProp, MagRef) | T.814 clauses 7.4 and 7.5 | refused by name until a consumer's frames hold them |
  | inverse 5/3 wavelet | T.800 F.3 | yes |
  | inverse reversible color transform and level shift | T.800 G.1.2, G.2 | yes |

- **The wavelet's layout.** A tile-component is one plane of `int32_t` samples, transformed in place. After a
  forward transform of L levels it holds the subbands in Mallat order: each level's region holds its low-pass
  rows above its high-pass rows, and in every row its low-pass samples before its high-pass ones. The origin's
  parity, and each lower resolution's, decides whether a row or column starts with a low-pass sample (T.800
  F.3). Each row or column is lifted as two arrays, its even and its odd samples, each with one slot at either
  end that holds T.800's whole-sample symmetric extension, so the edges run the same vector code as the
  interior.
- **The frame decoder** (`Iris::Htj2k::decode_frame`, `src/IrisHtj2kDecode.cpp`). It decodes the subset
  whole-slide DICOM frames use and refuses the rest by name: one tile in one tile-part, one quality layer, one
  precinct a resolution, three 8-bit unsigned components joined by the reversible color transform, the 5/3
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
  block whose samples may hold more than 25 MagSgn bits (more than 23 missing bit-planes, past what a lane's 32-bit
  gather reaches) is refused by name, as 8-bit frames never hold one (decided 2026-12-14 by the maintainer: one path
  for step 2, SerialPathQuestion_6).
- **The interface.** One public header, `include/IrisHtj2k.hpp`, which includes only the standard library and
  Iris-Headers' `IrisTypes.hpp`. Each function takes spans or a plain struct and returns an `Iris::Result`. The GPU
  stages' header, `priv/IrisHtj2kDevice.hpp`, is installed beside it for the programs that plug a device into the
  stages (DeviceQuestion_8's amendment of 2026-12-15).
- **The GPU stages** (DeviceQuestion_8). A stage that runs on a GPU is its shader, written in Slang under
  `src/shaders/` and compiled to SPIR-V by the build, and a recording function: a function templated on a device
  type that names the stage's buffers and dispatches through the device's operations, and holds no queue,
  submission or memory policy; a batch's layout is the codec's, and how many frames a batch holds and the memory
  its planes may take are the caller's (decided 2026-12-14 by the maintainer). `priv/IrisHtj2kDevice.hpp` lists the operations a stage records through as the
  C++ concept `RecordingDevice`, and those a host adds as `ComputeDevice`, so any device type that offers them
  runs the stages. The repository holds no device and no Vulkan code: the consumer supplies its device,
  Iris-Slide's open one or Iris-Core's, so a program runs these stages on the one device it runs everything on
  (DeviceQuestion_8, amended 2026-12-13). The stages are built with `IRIS_HTJ2K_GPU`, off by default, since a
  consumer's build needs Slang's compiler for them; every CI cell builds them with Slang's compiler at its pin
  (RTM Build_02). Their recording is tested on a device that keeps what they ask of it, and their shaders run on
  a Vulkan device of the tests' own, `tests/vulkan_test_device.hpp` (CONTRIBUTING.md rule 16), against the oracles the
  CPU kernels are held to: T.800's equations for the wavelet and the color transform, and for the HT cleanup the
  images the round trip's frames were encoded from (rule 17). It runs on Mesa's software driver, lavapipe, on the Linux
  cells, and on a GPU where one is present (decided 2026-12-15 by the maintainer, GpuOracleOnCi_3.8).

  ```mermaid
  classDiagram
      class RecordingDevice {
          <<concept>>
          Pipeline
          Buffer
          create_pipeline(PipelineDesc, optional~Pipeline~) Result
          dispatch(Dispatch) Result
      }
      class ComputeDevice {
          <<concept>>
          create_buffer(BufferDesc, optional~Buffer~) Result
          write_buffer(Buffer, offset, bytes) Result
      }
      class Dispatch~Device~ {
          pipeline
          groups
          push_constants
          buffers
      }
      class FrameBatchLayout {
          width, height
          taken, first_block, offsets
          blocks: CleanupBlock[]
          codestream_bytes, plane_samples
      }
      class FrameBufferSizes {
          codestream, blocks, planes, status, rgb
      }
      class FrameStages~Device~ {
          cleanup, wavelet, color pipelines
          tables buffer
      }
      class FrameRun~Device~ {
          codestream, blocks, planes, scratch, status, rgb buffers
      }
      RecordingDevice <|-- ComputeDevice : refines
      RecordingDevice ..> Dispatch : records
      FrameStages ..> ComputeDevice : made by make_frame_stages
      FrameRun ..> ComputeDevice : grown by grow_frame_run
      FrameBatchLayout ..> FrameBufferSizes : frame_buffer_sizes
      FrameRun ..> FrameBufferSizes : sized to
      FrameStages --> FrameRun : record_frames
  ```
  A stage writes device-local buffers; a result the host reads is copied once into a
  host-coherent buffer after the stage, since a shader writing host memory across PCIe was measured several
  times slower (2026-12-12, on a discrete GPU without resizable BAR). Each GPU stage is held to its CPU kernel
  byte for byte. Built, so that a batch of frames decodes wholly on the GPU into 8-bit RGB:
  - the HT cleanup pass (RTM Device_03, `src/shaders/ht_cleanup.slang`), one invocation a code block, whose host
    side lays out a batch's blocks from the same tier 2 the CPU runs (`take_frames`) and hands it the CPU
    decoder's own tables. It keeps each quad's step-1 entry in its block's own place in the plane, and finds the
    exponent predictor's v_n again from the samples already written, so an invocation holds no array beyond one quad's four samples; its bit
    readers are 32-bit, so no device needs Int64;
  - the inverse 5/3 wavelet (RTM Device_04, `src/shaders/inverse_53.slang`), every plane of the batch a level's
    pass at a time, rows then columns as the CPU kernel lifts them, each invocation one output sample made from at
    most seven input samples, between the planes and a scratch buffer as large, so no barrier is needed;
  - the inverse color transform (RTM Device_02), which reads one frame from three buffers or, with a frame
    stride and component offsets (RTM Device_05), a whole batch's planes from one buffer.

  On a discrete GPU (2026-12-13, RTX 5070) the three stages decoded every frame of fourteen slides, each byte for
  byte as OpenJPEG 2.5.4 decodes it; a 34,953-frame slide took 0.99 s of dispatch against OpenJPEG's 5.8 s on 16
  threads; its upload took 2.2 s more through a device that made and waited on a staging buffer each write, which the
  consumer's device answers by writing a batch's codestreams once into staging memory it keeps, claimed as a batch is
  handed over, returned as the batch completes and grown when none is free, so nothing waits for it. Next here: a
  subgroup per block for MagSgn.
- **Dispatch.** Every kernel is compiled for each attainable target (`foreach_target.h`) and the running CPU's
  best is chosen at run time (`HWY_DYNAMIC_DISPATCH`, DynamicDispatch_1.4), as Iris-Slide's tensor kernels are.
  `Iris::SIMD::simd_targets` lists the targets compiled that the CPU runs, and `choose_simd_target` dispatches to one,
  so a test or a measurement reaches Highway's dispatch through `Iris::SIMD` alone (decided 2026-12-15 by the
  maintainer); the round trip runs every kernel on each.
- **The build.** The static library `IrisHtj2k` (alias `Iris::Htj2k`), installed as the CMake package
  `IrisHtj2k`; its dependencies are found as installed packages first, else fetched by SHA-256
  (`cmake/dependencies.cmake`).

## 3. Decisions and questions

Each answer changes only by a dated amendment in its row.

| Q | Question | Answer |
|---|---|---|
| HomeQuestion_1 | Where does the family's HTJ2K codec live? | **Decided 2026-12-11: here**, one public repository for decode and encode, CPU and GPU, since three codebases use it and it is larger than any primitive Iris-Headers carries. The reversible transforms Iris-Headers' `Iris::SIMD` held move here (KernelsMoved_1.2) |
| LicenceQuestion_2 | Which license? | **Decided 2026-12-12: MIT**, as every Iris repository beside it is; the moved kernels were MIT already |
| VocabularyQuestion_3 | Does Iris-Headers change for this codec? | **Decided 2026-12-12: no.** This repository's API is its own header, included only by its consumers, and it uses Iris-Headers' shared types (`Result`, `Buffer`). Its refusals carry Iris-Headers' existing `Iris::SIMD` codes, `HeadersError::SIMD_INVALID_ARGUMENT` and `SIMD_ALLOCATION_FAILED`, under `Domain::IRIS_HEADERS`, so no domain or code is added there. *Amended 2026-12-19 (the maintainer, GpuAllocationCode_3.13):* one code is added there, `HeadersError::GPU_ALLOCATION_FAILED`, appended on Iris-Headers' pull request 25, for a GPU device's buffer or memory it cannot allocate, so a GPU's failed allocation is told apart from a kernel's working memory on the CPU (`SIMD_ALLOCATION_FAILED`); Iris-HTJ2K still adds no domain |
| ScopeQuestion_4 | How much codec? | **Decided 2026-12-12: minimal functionality, maximal efficiency.** Decode first, and only what a consumer calls; the decoder is held to fewer thread-seconds than OpenJPEG 2.5.4 on the same frames (FasterThanOpenJpeg_2.5); the encoder is added when a consumer needs it |
| PatentQuestion_5 | How are patents handled? | **Decided 2026-12-12:** they are avoided where the design allows, and the decoder follows T.814's published method, as OpenJPEG's decoder does |
| SerialPathQuestion_6 | Is there a scalar codec beside the kernels? | **Decided 2026-12-11: no.** Every stage is a Highway kernel (CONTRIBUTING.md rule 1). *Amended 2026-12-14 (the maintainer):* the block decoder's step 2 has the kernel alone; a block whose samples may hold more MagSgn bits than a lane gathers is refused by name, never decoded by a second path |
| DeviceQuestion_8 | How do the GPU stages reach a device, and does an open build run them? | *Amended again 2026-12-15 (the maintainer):* the tests hold a Vulkan device of their own, `tests/vulkan_test_device.hpp`, kept only as far as the tests need, so each shader runs against its oracle in this repository; the library still holds none. *Amended 2026-12-15 (the maintainer):* the device layer's header is `priv/IrisHtj2kDevice.hpp`, installed for the programs that plug their device into the stages (Iris-Slide's open device, Iris-Core's), and `include/IrisHtj2k.hpp` is the one public header a caller of the codec writes against, so CONTRIBUTING.md rule 7 holds without an exception and rule 15 states the device layer's. **Amended 2026-12-13: the consumer supplies the device.** Iris-HTJ2K is a source of kernels, shaders and recording functions, as Iris-Headers is of types: it holds no Vulkan device, so a program never opens one beside its own. Iris-Slide's open build runs the stages on its own Vulkan device, the one it encodes AV1 on, and Iris-Core's on its own; each holds the stages to the CPU kernels on its GPU. The rudimentary device built 2026-12-12 moved to Iris-Slide. The rest of the 2026-12-12 answer stands where it does not name that device. **Decided 2026-12-12:** a stage is its SPIR-V and a recording function templated on the device type, and a device is any type that offers the operations of the concepts `RecordingDevice` and `ComputeDevice`; a template argument is the seam, so this repository depends on no device's runtime type. An open build runs the stages on the rudimentary Vulkan device built here, where the system offers Vulkan 1.3, and on the CPU kernels otherwise. The device layer's header, `IrisHtj2kDevice.hpp`, and the generated header of the stages' SPIR-V it includes, are the installed headers that name a GPU (CONTRIBUTING.md rule 7); neither includes a Vulkan header. Each call's contract names where its result lies, device-local or host-coherent |
| DeviceErrorQuestion_9 | Which code does a device failure carry? | **Decided 2026-12-13 with DeviceQuestion_8:** the consumer supplies the device and reports its failures as its device makes them; a stage's refusal of its arguments carries `SIMD_INVALID_ARGUMENT`, and a batch whose layout cannot grow `SIMD_ALLOCATION_FAILED`, as the CPU kernels' do (VocabularyQuestion_3). *Amended 2026-12-19 (the maintainer, GpuAllocationCode_3.13):* a device's `create_buffer` that cannot allocate the buffer or its memory returns `GPU_ALLOCATION_FAILED`, as the tests' Vulkan device does; a batch's layout on the host that cannot grow keeps `SIMD_ALLOCATION_FAILED` |
| OracleQuestion_7 | Which whole-frame fixtures does the block decoder's test use? | **Decided 2026-12-15 (the maintainer): a lossless frame's oracle is its image** (CONTRIBUTING.md rule 17). The tests build their frames: synthetic images in many shapes and codings, and 8 x 8 tiles of noise made JPEG 2000 lossless by OpenJPEG as slides store their frames, each encoded HTJ2K by OpenJPH (OpenJPEG 2.5.4 decodes HTJ2K and encodes none) and decoded by OpenJPEG and by every Highway target built (RoundTrip_01, RoundTrip_02); a whole slide of NCI's RMS collection, read through libdicom, runs the same way as an integration test on a machine that holds it (RoundTrip_03). Nothing is committed or hosted for them |
| BlockSerialQuestion_10 | Is the HT cleanup's step 1 within rule 1? | **Decided 2026-12-15 (the maintainer): rule 1 holds as written**, every stage a Highway kernel, with no exception for a serial walk. Step 1 (MEL, VLC, U-VLC) is serial by T.814's design: each quad's codeword is read with a context made from the quads decoded before it, so no lane can start before the one beside it. It is scalar code inside the block decoder's source, with no second version beside it. Step 2, the wavelet and the color transform are where vectors apply, and each is a Highway kernel. Step 1 and tier 2's walk are to become Highway kernels (VectorStepOne_2.7), for example a code block a lane, since a precinct's code blocks decode independently of each other |

### Open questions

None is open (OracleQuestion_7 decided 2026-12-15).
