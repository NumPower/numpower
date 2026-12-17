/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: Clang Static Analyzer (unix.Malloc), cppcheck (memleak), MSVC /analyze (C6014)
 */

/*
 * Analyser fixture, correct code: the single-owner out-parameter pattern. An initialiser fills a
 * caller-owned struct with a block, and the caller releases the block through a second function.
 * No analyser may report anything here (tools/analysis/selftest.php records that the pattern is
 * modelled as an ownership transfer into the struct). This file is analysis input, not product
 * code.
 */

#include "nd_platform.h"

typedef struct nd_fx_buf {
    unsigned char *data;
    size_t size;
} nd_fx_buf;

/* Allocates `size` bytes into *out. On failure *out is left empty and false is returned. */
ND_NODISCARD bool nd_fx_buf_init(nd_fx_buf *out, size_t size) {
    unsigned char *p = (unsigned char *)nd_platform_aligned_alloc(size, 64);

    out->data = NULL;
    out->size = 0;
    if (p == NULL) {
        return false;
    }
    out->data = p;
    out->size = size;
    return true;
}

/* Releases the block of an initialised struct and empties it. */
void nd_fx_buf_release(nd_fx_buf *b) {
    nd_platform_aligned_free(b->data);
    b->data = NULL;
    b->size = 0;
}

/* The caller owns the struct: init, use, release on every path. */
int nd_fx_out_param(size_t size) {
    nd_fx_buf b;
    int result = 0;

    if (!nd_fx_buf_init(&b, size)) {
        return -1;
    }
    b.data[0] = 3;
    result = (int)b.data[0];
    nd_fx_buf_release(&b);
    return result;
}
