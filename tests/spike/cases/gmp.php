<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * ($a + $b) * $gmp: a GMP number as the consumer's other operand. The engine hands the multiplication to the
 * GMP handler (through NumPower's delegation), which refuses an array. SKIP without the gmp extension.
 * Open check S2 (rule 5 of the fusion predicate).
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

sp_probe_ready('gmp');
if (!extension_loaded('gmp')) {
    sp_skip('gmp is not loaded');
}

/** The class of the exception the multiplication throws, or "none". */
function gmpcase_fn(NDArray $a, NDArray $b, object $g): string
{
    try {
        $r = ($a + $b) * $g;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

foreach ([1, 8192] as $n) {
    $outcome = 'none';
    $first = [];
    $last = [];
    $a = sp_array($n, 1.5);
    $b = sp_array($n, 0.25);
    $g = gmp_init(3);
    for ($i = 0; $i < SP_ITER; $i++) {
        \NumPower\Spike\probeReset();
        $outcome = gmpcase_fn($a, $b, $g);
        $last = \NumPower\Spike\probeLog();
        if ($i === 0) {
            $first = $last;
        }
    }
    sp_emit("gmp:func:$n:cold", $first);
    sp_emit("gmp:func:$n:hot", $last);
    sp_data("gmp:outcome:$n", $outcome);
}
unset($a, $b, $g, $first, $last);

sp_finish();
