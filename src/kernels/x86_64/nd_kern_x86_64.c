/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#isa-tiers
 * References: System V x86-64 psABI (micro-architecture levels)
 */

/*
 * Kernels of the baseline x86-64 tier (the x86-64 base ISA, SSE2). GCC and Clang build this TU
 * with -march=x86-64 -mtune=generic; cl and clang-cl need no flag. The TU is empty on other
 * architectures.
 */

#include "../../core/nd_fp.h"
#include "../nd_kern.h"

#if ND_ARCH_X86_64

#define ND_KERN_SUFFIX x86_64
#include "../nd_kern_body.h"

#endif /* ND_ARCH_X86_64 */
