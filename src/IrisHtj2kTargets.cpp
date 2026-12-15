/**
 * @file IrisHtj2kTargets.cpp
 * @brief Iris::SIMD's targets: the ones the kernels were compiled for that this CPU runs, and the choice of one for
 * dynamic dispatch (IrisHtj2k.hpp, simd_targets and choose_simd_target).
 *
 * RTM RoundTrip_01
 *
 * Highway's target list and its dispatch choice stay inside src/ (CONTRIBUTING.md rule 4): the tests and any measurement
 * reach them through Iris::SIMD alone. This source is compiled with the kernels' flags, so the targets it lists are the
 * ones the kernels' sources compiled.
 *
 * Copyright (c) 2026 Aptix Bio. Licensed under the MIT license.
 */
#include <algorithm>
#include <cstdint>
#include <new>
#include <string>
#include <vector>

#include <hwy/targets.h>

#include "IrisHtj2k.hpp"

namespace Iris {
namespace SIMD {
namespace {

constexpr std::int64_t bit_of (SimdTarget target) noexcept
{
    return static_cast<std::int64_t>(target);
}

// Each SimdTarget is Highway's bit for it, so a target crosses to Highway as its value.
static_assert(bit_of(SimdTarget::AVX3_SPR) == HWY_AVX3_SPR && bit_of(SimdTarget::AVX3_ZEN4) == HWY_AVX3_ZEN4 &&
                  bit_of(SimdTarget::AVX3_DL) == HWY_AVX3_DL && bit_of(SimdTarget::AVX3) == HWY_AVX3 &&
                  bit_of(SimdTarget::AVX2) == HWY_AVX2 && bit_of(SimdTarget::SSE4) == HWY_SSE4 &&
                  bit_of(SimdTarget::SSSE3) == HWY_SSSE3 && bit_of(SimdTarget::SSE2) == HWY_SSE2,
              "SimdTarget's x86 targets and Highway's bits differ");
static_assert(bit_of(SimdTarget::SVE2_128) == HWY_SVE2_128 && bit_of(SimdTarget::SVE_256) == HWY_SVE_256 &&
                  bit_of(SimdTarget::SVE2) == HWY_SVE2 && bit_of(SimdTarget::SVE) == HWY_SVE &&
                  bit_of(SimdTarget::NEON_BF16) == HWY_NEON_BF16 && bit_of(SimdTarget::NEON) == HWY_NEON &&
                  bit_of(SimdTarget::NEON_WITHOUT_AES) == HWY_NEON_WITHOUT_AES,
              "SimdTarget's Arm targets and Highway's bits differ");
static_assert(bit_of(SimdTarget::RVV) == HWY_RVV && bit_of(SimdTarget::PPC10) == HWY_PPC10 &&
                  bit_of(SimdTarget::PPC9) == HWY_PPC9 && bit_of(SimdTarget::PPC8) == HWY_PPC8 &&
                  bit_of(SimdTarget::Z15) == HWY_Z15 && bit_of(SimdTarget::Z14) == HWY_Z14 &&
                  bit_of(SimdTarget::WASM_EMU256) == HWY_WASM_EMU256 && bit_of(SimdTarget::WASM) == HWY_WASM &&
                  bit_of(SimdTarget::EMU128) == HWY_EMU128 && bit_of(SimdTarget::SCALAR) == HWY_SCALAR,
              "SimdTarget's other targets and Highway's bits differ");
// Every target this build compiles is a SimdTarget, so simd_targets never lists a bit without a name.
constexpr std::int64_t NAMED_TARGETS = HWY_AVX3_SPR | HWY_AVX3_ZEN4 | HWY_AVX3_DL | HWY_AVX3 | HWY_AVX2 | HWY_SSE4 |
                                       HWY_SSSE3 | HWY_SSE2 | HWY_SVE2_128 | HWY_SVE_256 | HWY_SVE2 | HWY_SVE |
                                       HWY_NEON_BF16 | HWY_NEON | HWY_NEON_WITHOUT_AES | HWY_RVV | HWY_PPC10 | HWY_PPC9 |
                                       HWY_PPC8 | HWY_Z15 | HWY_Z14 | HWY_WASM_EMU256 | HWY_WASM | HWY_EMU128 | HWY_SCALAR;
static_assert((HWY_TARGETS & ~NAMED_TARGETS) == 0, "Highway compiles a target SimdTarget does not name");

/// A target's name, Highway's for it, on every architecture: Highway's own TargetName names only the targets of the
/// architecture compiled for, so a refusal of another's would read "Unknown". A value no enumerator holds has none.
std::string name_of (SimdTarget target)
{
    switch (target) {
        case SimdTarget::BEST: return "BEST";
        case SimdTarget::AVX3_SPR: return "AVX3_SPR";
        case SimdTarget::AVX3_ZEN4: return "AVX3_ZEN4";
        case SimdTarget::AVX3_DL: return "AVX3_DL";
        case SimdTarget::AVX3: return "AVX3";
        case SimdTarget::AVX2: return "AVX2";
        case SimdTarget::SSE4: return "SSE4";
        case SimdTarget::SSSE3: return "SSSE3";
        case SimdTarget::SSE2: return "SSE2";
        case SimdTarget::SVE2_128: return "SVE2_128";
        case SimdTarget::SVE_256: return "SVE_256";
        case SimdTarget::SVE2: return "SVE2";
        case SimdTarget::SVE: return "SVE";
        case SimdTarget::NEON_BF16: return "NEON_BF16";
        case SimdTarget::NEON: return "NEON";
        case SimdTarget::NEON_WITHOUT_AES: return "NEON_WITHOUT_AES";
        case SimdTarget::RVV: return "RVV";
        case SimdTarget::PPC10: return "PPC10";
        case SimdTarget::PPC9: return "PPC9";
        case SimdTarget::PPC8: return "PPC8";
        case SimdTarget::Z15: return "Z15";
        case SimdTarget::Z14: return "Z14";
        case SimdTarget::WASM_EMU256: return "WASM_EMU256";
        case SimdTarget::WASM: return "WASM";
        case SimdTarget::EMU128: return "EMU128";
        case SimdTarget::SCALAR: return "SCALAR";
    }
    return "an unnamed target";
}

// Highway declares SupportedAndGeneratedTargets __forceinline, and cl declines to inline it into this function and warns
// so (C4714) at the caller, which /WX makes an error: a choice of cl's about a vendor function that changes nothing
// here, so the warning is off for this function alone, under cl alone.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4714)
#endif
std::vector<std::int64_t> runnable_bits ()
{
    return hwy::SupportedAndGeneratedTargets();
}
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

} // namespace

Result simd_targets (std::vector<RunnableTarget>& targets) noexcept
{
    try {
        targets.clear();
        for (const std::int64_t bit : runnable_bits()) targets.push_back(RunnableTarget {SimdTarget {bit}, name_of(SimdTarget {bit})});
        return Result::success();
    } catch (const std::bad_alloc&) {
        targets.clear();
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, "the list of SIMD targets");
    }
}

Result choose_simd_target (SimdTarget target) noexcept
{
    try {
        // Every runnable target again first: once one is chosen, Highway lists that one alone as supported.
        hwy::SetSupportedTargetsForTest(bit_of(SimdTarget::BEST));
        const std::int64_t              bit  = bit_of(target);
        const std::vector<std::int64_t> bits = runnable_bits();
        const bool runnable = target == SimdTarget::BEST || std::find(bits.begin(), bits.end(), bit) != bits.end();
        if (!runnable) {
            return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                                   "SIMD target " + name_of(target) + " (bit " + std::to_string(bit) +
                                       "), which this build did not compile or this CPU does not run");
        }
        if (target != SimdTarget::BEST) hwy::SetSupportedTargetsForTest(bit);
        return Result::success();
    } catch (const std::bad_alloc&) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, "the list of SIMD targets");
    }
}

} // namespace SIMD
} // namespace Iris
