/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: none
 */

/*
 * Negative compile test: this file must NOT compile. nd_annot.h is a part of nd_common.h and
 * must refuse a direct include with an #error that names nd_common.h.
 */

#include "../../../src/core/nd_annot.h"

int nd_neg_annot_direct_unreachable;
