<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#provenance-checks
 * References: none
 */

// Fixture for tools/stub/check_reserved.php: "resource" is only soft-reserved by PHP.
// Expected result: the file parses, and the word list rejects the name.

namespace NumPower;

class Resource {}
