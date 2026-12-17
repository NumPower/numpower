/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#isa-tiers
 * References: System V x86-64 psABI (micro-architecture levels); GCC, Clang, MSVC and clang-cl
 *             documentation of the predefined architecture macros
 */

/*
 * Kernels of the x86-64-v4 tier (v3 plus AVX-512 F, BW, CD, DQ, VL). Built with -march=x86-64-v4
 * (GCC, Clang), /arch:AVX512 (cl) or /clang:-march=x86-64-v4 (clang-cl). The TU is empty on
 * other architectures. Not every machine can run this code: dispatch selects it only when the
 * CPU and the operating system support AVX-512.
 */

#include "../../core/nd_fp.h"
#include "../nd_kern.h"

#if ND_ARCH_X86_64

/* A TU built without the tier's flags must not compile. */
#if ND_CC_MSVC
#if !defined(__AVX512F__)
#error "nd_kern_x86_64_v4.c must be compiled with /arch:AVX512"
#endif
#else
#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512DQ__) || \
    !defined(__AVX512VL__)
#error "nd_kern_x86_64_v4.c must be compiled with the x86-64-v4 flags (-march=x86-64-v4)"
#endif
#endif

#define ND_KERN_SUFFIX x86_64_v4
#include "../nd_kern_body.h"

#endif /* ND_ARCH_X86_64 */
