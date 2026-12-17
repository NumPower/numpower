/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: ISO/IEC 9899:2011 (N1570) 6.10.2 (source file inclusion); Clang Static Analyzer,
 *             GCC -fanalyzer and MSVC /analyze documentation
 */

/*
 * Amalgamation of the core for the static analysers: one translation unit that includes every
 * C file of src/core and every kernel translation unit, so an analyser follows paths across files
 * (a block allocated in one file and released in another is visible).
 *
 * Use:
 *   - CMake builds it as the object library nd_core_all when ND_ANALYSIS is on;
 *   - the Clang Static Analyzer job runs "clang --analyze" on this file directly.
 * It is analysis input only: it is never linked into a product.
 *
 * Rules for this file:
 *   - The include guard of nd_common.h makes the first includer decide whether raw allocation is
 *     allowed for the whole translation unit. nd_platform.c is the only file that sets
 *     ND_ALLOW_RAW_ALLOC before its first include, so it must stay first. (Later, nd_mem.c sets
 *     the same value, which is a harmless identical redefinition.)
 *   - Add every new C file of src/core below, in alphabetical order after nd_platform.c.
 *   - Kernel translation units refuse to compile without the flags of their tier. A tier is
 *     included only when the compiler runs with those flags, which the CMake target arranges by
 *     passing the flags of the highest tier; a bare "clang --analyze" run includes the tiers its
 *     default flags allow.
 *   - ND_ANALYSIS is 1 for this file by definition.
 */

#if defined(ND_ANALYSIS) && ND_ANALYSIS != 1
#error "nd_core_all.c is the analysis amalgamation: ND_ANALYSIS must be 1"
#endif
#ifndef ND_ANALYSIS
#define ND_ANALYSIS 1
#endif

/* The platform layer first: it sets the feature-test macros and ND_ALLOW_RAW_ALLOC. */
#include "../../src/core/nd_platform.c"

#include "../../src/core/dispatch.c"

/* Kernel translation units. Each defines ND_KERN_SUFFIX for its own tier. */

#include "../../src/kernels/x86_64/nd_kern_x86_64.c"
#undef ND_KERN_SUFFIX

/* x86-64-v2: SSE4.2 and POPCNT. cl has no flag test for this tier. */
#if ND_ARCH_X86_64 && (ND_CC_MSVC || (defined(__SSE4_2__) && defined(__POPCNT__)))
#include "../../src/kernels/x86_64_v2/nd_kern_x86_64_v2.c"
#undef ND_KERN_SUFFIX
#endif

/* x86-64-v3: AVX2, FMA, BMI2 (cl: /arch:AVX2 defines __AVX2__ only). */
#if ND_ARCH_X86_64 && \
    ((ND_CC_MSVC && defined(__AVX2__)) || \
     (!ND_CC_MSVC && defined(__AVX2__) && defined(__FMA__) && defined(__BMI2__)))
#include "../../src/kernels/x86_64_v3/nd_kern_x86_64_v3.c"
#undef ND_KERN_SUFFIX
#endif

/* x86-64-v4: AVX-512 F, BW, DQ, VL (cl: /arch:AVX512 defines __AVX512F__ only). */
#if ND_ARCH_X86_64 && \
    ((ND_CC_MSVC && defined(__AVX512F__)) || \
     (!ND_CC_MSVC && defined(__AVX512F__) && defined(__AVX512BW__) && \
      defined(__AVX512DQ__) && defined(__AVX512VL__)))
#include "../../src/kernels/x86_64_v4/nd_kern_x86_64_v4.c"
#undef ND_KERN_SUFFIX
#endif

#include "../../src/kernels/aarch64/nd_kern_aarch64.c"
#undef ND_KERN_SUFFIX
