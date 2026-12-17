<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * @($a + $b) * $c: the silence operator puts BEGIN_SILENCE and END_SILENCE between the sum and the product.
 * Open check S2.
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

sp_probe_ready('silence');

function silence_fn(NDArray $a, NDArray $b, NDArray $c): NDArray
{
    return @($a + $b) * $c;
}

foreach ([1, 8192] as $n) {
    sp_series("silence:func:$n", 'silence_fn', [sp_array($n, 1.5), sp_array($n, 0.25), sp_array($n, 2.0)]);
}

$a = sp_array(1, 1.5);
$b = sp_array(1, 0.25);
$c = sp_array(1, 2.0);
$first = [];
$last = [];
for ($i = 0; $i < SP_ITER; $i++) {
    \NumPower\Spike\probeReset();
    $r = @($a + $b) * $c;
    $last = \NumPower\Spike\probeLog();
    if ($i === 0) {
        $first = $last;
    }
}
sp_emit('silence:main:1:cold', $first);
sp_emit('silence:main:1:hot', $last);
unset($a, $b, $c, $r, $first, $last);

sp_finish();
