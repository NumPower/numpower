/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#isa-tiers
 * References: System V x86-64 psABI (micro-architecture levels); GCC, Clang, MSVC and clang-cl
 *             documentation of the predefined architecture macros
 */

/*
 * Kernels of the x86-64-v3 tier (v2 plus AVX, AVX2, BMI1, BMI2, F16C, FMA, LZCNT, MOVBE). Built
 * with -march=x86-64-v3 (GCC, Clang), /arch:AVX2 (cl) or /clang:-march=x86-64-v3 (clang-cl). The
 * TU is empty on other architectures.
 *
 * FMA instructions are available to the compiler here, but the floating-point policy forbids
 * contraction (nd_fp.h and -ffp-contract=off), so no a*b+c is ever fused implicitly.
 */

#include "../../core/nd_fp.h"
#include "../nd_kern.h"

#if ND_ARCH_X86_64

/* A TU built without the tier's flags must not compile. */
#if ND_CC_MSVC
#if !defined(__AVX2__)
#error "nd_kern_x86_64_v3.c must be compiled with /arch:AVX2"
#endif
#else
#if !defined(__AVX2__) || !defined(__FMA__) || !defined(__BMI2__)
#error "nd_kern_x86_64_v3.c must be compiled with the x86-64-v3 flags (-march=x86-64-v3)"
#endif
#endif

#define ND_KERN_SUFFIX x86_64_v3
#include "../nd_kern_body.h"

#endif /* ND_ARCH_X86_64 */
