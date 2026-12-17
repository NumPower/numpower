/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#warnings
 * References: none
 */

/*
 * Negative compile test: this file must NOT compile. A feature macro with a value other than
 * 0 or 1 has to hit the #error in nd_common.h.
 */

#define ND_DEBUG 2
#include "../../../src/core/nd_common.h"

int nd_neg_macro_value_unreachable;
