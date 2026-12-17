/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: Clang Static Analyzer (unix.Malloc), cppcheck (deallocuse), MSVC /analyze
 */

/*
 * Analyser fixture, deliberately buggy: the block is read after it was released. Every analyser
 * that is available must report a use after free here (tools/analysis/selftest.php). This file
 * is analysis input, not product code.
 */

#include "nd_platform.h"

/* Releases the block and then reads from it. */
int nd_fx_use_after_free(size_t n) {
    unsigned char *p = (unsigned char *)nd_platform_aligned_alloc(n, 64);
    int first = 0;

    if (p == NULL) {
        return -1;
    }
    p[0] = 7;
    nd_platform_aligned_free(p);
    first = (int)p[0];
    return first;
}
