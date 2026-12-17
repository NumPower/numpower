<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * The 8-operation chain ((((((((a + b) * a) - b) * 0.5) + a) * b) - 1.0) * a), at the top level (the
 * pseudo-main op_array) and inside a function, with 1-element and 8192-element arrays.
 * Open checks S1 to S4 and S8 (docs/spec/binding.md#fusion-probe).
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

sp_probe_ready('chain8');

function chain8_fn(NDArray $a, NDArray $b): NDArray
{
    return (((((((($a + $b) * $a) - $b) * 0.5) + $a) * $b) - 1.0) * $a);
}

foreach ([1, 8192] as $n) {
    $a = sp_array($n, 1.5);
    $b = sp_array($n, 0.25);

    sp_series("chain8:func:$n", 'chain8_fn', [$a, $b]);

    // The same chain in the main script. The loop is at the top level too, so the tracing JIT sees a hot loop.
    $first = [];
    $last = [];
    for ($i = 0; $i < SP_ITER; $i++) {
        \NumPower\Spike\probeReset();
        $r = (((((((($a + $b) * $a) - $b) * 0.5) + $a) * $b) - 1.0) * $a);
        $last = \NumPower\Spike\probeLog();
        if ($i === 0) {
            $first = $last;
        }
    }
    sp_emit("chain8:main:$n:cold", $first);
    sp_emit("chain8:main:$n:hot", $last);
}
unset($a, $b, $r, $first, $last);

sp_finish();
