<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * ($a + $b) * Fiber::suspend($x): a call (and a fiber switch) sits between the sum and the product.
 * Open check S2.
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

sp_probe_ready('fiber');

/** Start a fiber that computes ($a + $b) * Fiber::suspend($x), resume it with $c, return its result. */
function fiber_run(NDArray $a, NDArray $b, NDArray $c, NDArray $x): NDArray
{
    $f = new Fiber(function (NDArray $a, NDArray $b, NDArray $x): NDArray {
        return ($a + $b) * Fiber::suspend($x);
    });
    $f->start($a, $b, $x);
    $f->resume($c);
    return $f->getReturn();
}

foreach ([1, 8192] as $n) {
    sp_series("fiber:$n", 'fiber_run', [sp_array($n, 1.5), sp_array($n, 0.25), sp_array($n, 2.0), sp_array($n, 3.0)]);
}

sp_finish();
