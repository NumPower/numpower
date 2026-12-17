/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#warnings
 * References: none
 */

/*
 * Negative compile test: this file must NOT compile. It calls malloc after nd_common.h, which
 * is banned in core files. GCC and clang reject the poisoned name; cl reports warning C4995,
 * which the build turns into an error with /we4995.
 */

#include "../../../src/core/nd_common.h"

void *nd_neg_raw_alloc_unreachable(size_t n);
void *nd_neg_raw_alloc_unreachable(size_t n) {
    return malloc(n);
}
