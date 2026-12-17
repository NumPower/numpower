<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * ($a + $b) * yield, inside a generator: the sum is held across the suspension, so the multiplication is not
 * the next opline. Open check S2.
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

sp_probe_ready('generator');

function generator_body(NDArray $a, NDArray $b): Generator
{
    $r = ($a + $b) * (yield 'ready');
    return $r;
}

/** Run the generator to its end: the sum first, then the product with the value that is sent in. */
function generator_run(NDArray $a, NDArray $b, NDArray $c): NDArray
{
    $g = generator_body($a, $b);
    $g->current();
    $g->send($c);
    return $g->getReturn();
}

foreach ([1, 8192] as $n) {
    sp_series("generator:$n", 'generator_run', [sp_array($n, 1.5), sp_array($n, 0.25), sp_array($n, 2.0)]);
}

sp_finish();
