/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: Clang Static Analyzer (unix.Malloc), cppcheck (memleak), MSVC /analyze (C6014)
 */

/*
 * Analyser fixture, deliberately buggy: a block from nd_platform_aligned_alloc is not released
 * on the success path, so the function leaks it. Every analyser that is available must report
 * a leak here (tools/analysis/selftest.php). This file is analysis input, not product code.
 */

#include "nd_platform.h"

/* Fills a block and forgets to release it. */
int nd_fx_leak(size_t n) {
    unsigned char *p = (unsigned char *)nd_platform_aligned_alloc(n, 64);

    if (p == NULL) {
        return -1;
    }
    p[0] = 1;
    return (int)p[0];
}
