/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#isa-tiers
 * References: ISO/IEC 9899:2011 (N1570) 6.7.3.1 (restrict)
 */

/*
 * The kernel bodies, written once and instantiated by every tier TU under its own name.
 *
 * Include this file from a kernel TU (src/kernels/<dir>/nd_kern_<dir>.c) after nd_fp.h and
 * nd_kern.h, with ND_KERN_SUFFIX defined to the tier suffix (x86_64, x86_64_v2, x86_64_v3,
 * x86_64_v4 or aarch64). It has no include guard on purpose: each inclusion defines one more set
 * of kernels, and a TU that includes it twice changes ND_KERN_SUFFIX in between.
 *
 * The bodies are plain C loops. What differs between tiers is only the code the compiler
 * generates under that tier's ISA flags, and floating-point results must not change with it
 * (docs/spec/build.md#fp-policy): nothing here may rely on contraction, reassociation or
 * flush-to-zero.
 *
 * P1 spike (removed when the kernel phase lands): the only kernel is nd_spike_add_f64.
 */

#if !defined(ND_KERN_SUFFIX)
#error "nd_kern_body.h: define ND_KERN_SUFFIX before including this file"
#endif

/* out[i] = a[i] + b[i] for 0 <= i < n. The arrays must not overlap (a and b may be equal). */
void ND_KERN_NAME(nd_spike_add_f64)(int64_t n, const double *ND_RESTRICT a,
                                    const double *ND_RESTRICT b, double *ND_RESTRICT out) {
    int64_t i = 0;

    for (i = 0; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}
