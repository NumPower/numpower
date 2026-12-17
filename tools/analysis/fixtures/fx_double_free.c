/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: Clang Static Analyzer (unix.Malloc), cppcheck (doubleFree), MSVC /analyze
 */

/*
 * Analyser fixture, deliberately buggy: the same block is released twice on one path. Every
 * analyser that is available must report a double free here (tools/analysis/selftest.php).
 * This file is analysis input, not product code.
 */

#include "nd_platform.h"

/* Releases the block, then releases it again when the flag is set. */
void nd_fx_double_free(size_t n, int again) {
    unsigned char *p = (unsigned char *)nd_platform_aligned_alloc(n, 64);

    if (p == NULL) {
        return;
    }
    p[0] = 1;
    nd_platform_aligned_free(p);
    if (again != 0) {
        nd_platform_aligned_free(p);
    }
}
