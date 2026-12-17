/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#isa-tiers
 * References: Arm Architecture Reference Manual (Advanced SIMD is part of the base AArch64
 *             architecture); Arm C Language Extensions (the __ARM_NEON feature macro); MSVC
 *             documentation of the predefined ARM64 macros
 */

/*
 * Kernels of the AArch64 tier. Advanced SIMD (NEON) is architectural, so the target default is
 * the tier and no flag is added. The TU is empty on other architectures.
 */

#include "../../core/nd_fp.h"
#include "../nd_kern.h"

#if ND_ARCH_AARCH64

/*
 * A TU built without NEON (for example -mgeneral-regs-only, or an architecture string with
 * +nosimd) must not compile. cl for ARM64 always has it; the ARM64 predefined macros stand for
 * the feature macro there.
 */
#if ND_CC_MSVC
#if !defined(__ARM_NEON) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
#error "nd_kern_aarch64.c needs Advanced SIMD (NEON)"
#endif
#else
#if !defined(__ARM_NEON)
#error "nd_kern_aarch64.c needs Advanced SIMD (NEON): __ARM_NEON is not defined"
#endif
#endif

#define ND_KERN_SUFFIX aarch64
#include "../nd_kern_body.h"

#endif /* ND_ARCH_AARCH64 */
