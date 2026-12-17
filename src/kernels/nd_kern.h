/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#isa-tiers
 * References: ISO/IEC 9899:2011 (N1570) 6.7.3.1 (restrict), 6.10.3.3 (the ## operator),
 *             6.10.3.1 (argument substitution); MSVC documentation (__restrict)
 */

/*
 * Declarations shared by the per-tier kernel translation units (src/kernels/<dir>/nd_kern_<dir>.c)
 * and the dispatch code.
 *
 * Every tier TU defines ND_KERN_SUFFIX and includes nd_kern_body.h, which defines each kernel
 * under the name <kernel>_<suffix>. The names of all of them are declared here, so a kernel that
 * is missing or misspelt shows up as a missing prototype (-Wmissing-prototypes) or as an
 * undefined symbol in the dispatch code.
 *
 * P1 spike (removed when the kernel phase lands): the only kernel is nd_spike_add_f64.
 */

#ifndef ND_KERN_H
#define ND_KERN_H

#include "../core/nd_common.h"
/* ND_RESTRICT and the kernel function pointer types. */
#include "../core/dispatch.h"

/* ND_KERN_NAME(f) is f_<ND_KERN_SUFFIX>. The suffix is expanded before the paste. */
#define ND_KERN_PASTE_(base, suffix) base##_##suffix
#define ND_KERN_PASTE(base, suffix) ND_KERN_PASTE_(base, suffix)
#define ND_KERN_NAME(base) ND_KERN_PASTE(base, ND_KERN_SUFFIX)

#if ND_ARCH_X86_64

void nd_spike_add_f64_x86_64(int64_t n, const double *ND_RESTRICT a, const double *ND_RESTRICT b,
                             double *ND_RESTRICT out);
void nd_spike_add_f64_x86_64_v2(int64_t n, const double *ND_RESTRICT a,
                                const double *ND_RESTRICT b, double *ND_RESTRICT out);
void nd_spike_add_f64_x86_64_v3(int64_t n, const double *ND_RESTRICT a,
                                const double *ND_RESTRICT b, double *ND_RESTRICT out);
void nd_spike_add_f64_x86_64_v4(int64_t n, const double *ND_RESTRICT a,
                                const double *ND_RESTRICT b, double *ND_RESTRICT out);

#endif /* ND_ARCH_X86_64 */

#if ND_ARCH_AARCH64

void nd_spike_add_f64_aarch64(int64_t n, const double *ND_RESTRICT a, const double *ND_RESTRICT b,
                              double *ND_RESTRICT out);

#endif /* ND_ARCH_AARCH64 */

#endif /* ND_KERN_H */
