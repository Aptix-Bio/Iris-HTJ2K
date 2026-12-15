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

Result simd_targets (std::vector<SimdTarget>& targets) noexcept
{
    try {
        targets.clear();
        for (const std::int64_t bit : runnable_bits()) targets.push_back(SimdTarget {bit, hwy::TargetName(bit)});
        return Result::success();
    } catch (const std::bad_alloc&) {
        targets.clear();
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, "the list of SIMD targets");
    }
}

Result choose_simd_target (std::int64_t target) noexcept
{
    try {
        // Every runnable target again first: once one is chosen, Highway lists that one alone as supported.
        hwy::SetSupportedTargetsForTest(0);
        const std::vector<std::int64_t> bits = runnable_bits();
        const bool runnable = target == 0 || std::find(bits.begin(), bits.end(), target) != bits.end();
        if (!runnable) {
            return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_INVALID_ARGUMENT,
                                   "SIMD target " + std::to_string(target) + ", which this build did not compile or this CPU does not run");
        }
        if (target != 0) hwy::SetSupportedTargetsForTest(target);
        return Result::success();
    } catch (const std::bad_alloc&) {
        return Result::failure(Domain::IRIS_HEADERS, HeadersError::SIMD_ALLOCATION_FAILED, "the list of SIMD targets");
    }
}

} // namespace SIMD
} // namespace Iris
