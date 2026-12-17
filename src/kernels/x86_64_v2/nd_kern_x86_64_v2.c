/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#isa-tiers
 * References: System V x86-64 psABI (micro-architecture levels); GCC, Clang, MSVC and clang-cl
 *             documentation of the predefined architecture macros
 */

/*
 * Kernels of the x86-64-v2 tier (SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, CMPXCHG16B, LAHF). Built with
 * -march=x86-64-v2 (GCC, Clang), /arch:SSE4.2 (cl) or /clang:-march=x86-64-v2 (clang-cl). The TU
 * is empty on other architectures.
 */

#include "../../core/nd_fp.h"
#include "../nd_kern.h"

#if ND_ARCH_X86_64

/*
 * A TU built without the tier's flags must not compile. cl defines no macro for /arch:SSE4.2, so
 * the build log is the only evidence there (tools/ci/check_fp_flags.php --isa checks it).
 */
#if !ND_CC_MSVC
#if !defined(__SSE4_2__) || !defined(__POPCNT__)
#error "nd_kern_x86_64_v2.c must be compiled with the x86-64-v2 flags (-march=x86-64-v2)"
#endif
#endif

#define ND_KERN_SUFFIX x86_64_v2
#include "../nd_kern_body.h"

#endif /* ND_ARCH_X86_64 */
