/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#fp-policy
 * References: none
 */

/*
 * Negative compile test: this file must NOT compile when the build uses fast-math.
 * It is expected to fail under -ffast-math (GCC, clang), /fp:fast and /fp:contract (cl).
 * The build system registers it as a compile test that is expected to fail.
 */

#include "../../../src/core/nd_fp.h"

int nd_neg_fastmath_unreachable;
