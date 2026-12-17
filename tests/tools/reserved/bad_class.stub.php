<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#provenance-checks
 * References: none
 */

// Fixture for tools/stub/check_reserved.php: "mixed" is a type name that PHP reserves.
// Expected result: the file is rejected; PHP-Parser accepts it, so the word list catches it.

namespace NumPower;

class Mixed {}
