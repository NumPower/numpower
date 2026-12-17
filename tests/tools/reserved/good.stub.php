<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#provenance-checks
 * References: none
 */

// Fixture for tools/stub/check_reserved.php: every declared name is acceptable.
// Expected result: the check passes.

namespace NumPower;

const EPSILON = 1;

function sum(int $value): int {}

interface Shape {}

trait Helper {}

final class NDArray implements Shape {
    use Helper;

    // Methods may be named after keywords; only top-level names are checked.
    public function list(): array {}
}

enum Mode: string {
    case Fast = 'fast';
    case Exact = 'exact';
}
