<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * ($a + $b) ?: $c and ($a + $b) ?? $c: the sum is tested by a jump, not consumed by an operator.
 * An NDArray has no truth value, so the first one throws; the second one only tests for null.
 * Open check S2.
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

sp_probe_ready('branches');

/** The class of the exception thrown, or "none". */
function br_elvis(NDArray $a, NDArray $b, NDArray $c): string
{
    try {
        $r = ($a + $b) ?: $c;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function br_coalesce(NDArray $a, NDArray $b, NDArray $c): string
{
    try {
        $r = ($a + $b) ?? $c;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

foreach (['elvis' => 'br_elvis', 'coalesce' => 'br_coalesce'] as $name => $fn) {
    foreach ([1, 8192] as $n) {
        $a = sp_array($n, 1.5);
        $b = sp_array($n, 0.25);
        $c = sp_array($n, 2.0);
        $outcome = 'none';
        $first = [];
        $last = [];
        for ($i = 0; $i < SP_ITER; $i++) {
            \NumPower\Spike\probeReset();
            $outcome = $fn($a, $b, $c);
            $last = \NumPower\Spike\probeLog();
            if ($i === 0) {
                $first = $last;
            }
        }
        sp_emit("branches:$name:$n:cold", $first);
        sp_emit("branches:$name:$n:hot", $last);
        sp_data("branches:$name:outcome:$n", $outcome);
    }
}
unset($a, $b, $c, $first, $last);

sp_finish();
