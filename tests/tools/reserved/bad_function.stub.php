<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#provenance-checks
 * References: none
 */

// Fixture for tools/stub/check_reserved.php: "var" is a PHP keyword.
// Expected result: the PHP parser rejects the file (syntax error).

namespace NumPower;

function var(): void {}
