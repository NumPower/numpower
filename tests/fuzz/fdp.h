/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#fuzzing
 * References: ISO/IEC 9899:2011 (N1570) 6.2.5 (unsigned integer types), 6.5.7 (shifts);
 *             LLVM libFuzzer documentation (LLVMFuzzerTestOneInput)
 */

/*
 * Byte consumer for fuzz targets: hands out typed values from the front of the input.
 *
 * The consumer never fails and never reads past the end. A request that finds the input exhausted
 * yields zero (or no bytes), so a target needs no length checks of its own. The functions are
 * static inline: a target includes this header and nothing else is linked.
 *
 *   nd_fdp in = {data, size};
 *   uint8_t selector = nd_fdp_u8(&in);
 *   size_t got;
 *   const uint8_t *rest = nd_fdp_bytes(&in, nd_fdp_remaining(&in), &got);
 */

#ifndef ND_FUZZ_FDP_H
#define ND_FUZZ_FDP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct nd_fdp {
    const uint8_t *p; /* next unread byte; may be NULL when n is 0 */
    size_t n;         /* bytes left */
} nd_fdp;

/* Bytes left to consume. */
static inline size_t nd_fdp_remaining(const nd_fdp *f) {
    return f->n;
}

/* The next byte, or 0 when the input is exhausted. */
static inline uint8_t nd_fdp_u8(nd_fdp *f) {
    uint8_t v;

    if (f->n == 0) {
        return 0;
    }
    v = f->p[0];
    f->p++;
    f->n--;
    return v;
}

/*
 * The next four bytes as a little-endian value, or 0 when the input is exhausted. When fewer than
 * four bytes are left, the missing high bytes are zero (the value is still built from the bytes
 * that exist, and the input is then exhausted).
 */
static inline uint32_t nd_fdp_u32(nd_fdp *f) {
    uint32_t v = 0;
    unsigned shift;

    for (shift = 0; shift < 32; shift += 8) {
        v |= (uint32_t)nd_fdp_u8(f) << shift;
    }
    return v;
}

/* The low bit of the next byte (false when the input is exhausted). */
static inline bool nd_fdp_bool(nd_fdp *f) {
    return (nd_fdp_u8(f) & 1u) != 0;
}

/*
 * Take up to `want` bytes. Returns a pointer into the input (borrowed: it stays valid exactly as
 * long as the input does, and the bytes are not copied) and stores the number actually taken in
 * *got, which is min(want, bytes left); `got` may be NULL. When *got is 0 the pointer must not
 * be dereferenced: it can be one past the end of the input, or NULL.
 */
static inline const uint8_t *nd_fdp_bytes(nd_fdp *f, size_t want, size_t *got) {
    const uint8_t *start = f->p;
    size_t take = want < f->n ? want : f->n;

    if (take != 0) {
        f->p += take;
        f->n -= take;
    }
    if (got != NULL) {
        *got = take;
    }
    return start;
}

#endif /* ND_FUZZ_FDP_H */
