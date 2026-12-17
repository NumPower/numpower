<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * ($a + $b) * ($c + $d): the producer whose next opline is another producer, and the one that is adjacent to its
 * consumer. At the top level with 1-element arrays, in a function with 1-element and 8192-element arrays.
 * Open checks S2 and S3.
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

sp_probe_ready('pair');

function pair_fn(NDArray $a, NDArray $b, NDArray $c, NDArray $d): NDArray
{
    return ($a + $b) * ($c + $d);
}

foreach ([1, 8192] as $n) {
    sp_series("pair:func:$n", 'pair_fn', [sp_array($n, 1.5), sp_array($n, 0.25), sp_array($n, 2.0), sp_array($n, 4.0)]);
}

$a = sp_array(1, 1.5);
$b = sp_array(1, 0.25);
$c = sp_array(1, 2.0);
$d = sp_array(1, 4.0);
$first = [];
$last = [];
for ($i = 0; $i < SP_ITER; $i++) {
    \NumPower\Spike\probeReset();
    $r = ($a + $b) * ($c + $d);
    $last = \NumPower\Spike\probeLog();
    if ($i === 0) {
        $first = $last;
    }
}
sp_emit('pair:main:1:cold', $first);
sp_emit('pair:main:1:hot', $last);
unset($a, $b, $c, $d, $r, $first, $last);

sp_finish();
