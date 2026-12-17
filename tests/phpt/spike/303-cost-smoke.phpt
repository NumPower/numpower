--TEST--
numpower spike: a forced predicate evaluation (spike_predicate_reps=-3) runs and changes no result
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#fusion-probe
References: none
--SKIPIF--
<?php
if (!extension_loaded('numpower')) {
    die('skip numpower is not loaded');
}
--INI--
numpower.spike_predicate_reps=-3
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

/** Three operations. */
function three(NDArray $a, NDArray $b): NDArray
{
    return (($a + $b) * $a) - $b;
}

function check_cost(): void
{
    $a = new NDArray([1.5]);
    $b = new NDArray([0.5]);
    $big = new NDArray(array_fill(0, 5000, 2.0));
    $one = new NDArray(array_fill(0, 5000, 1.0));

    echo "--- results\n";
    echo 'one element: ', three($a, $b)->toArray()[0], "\n";
    echo 'many elements: ', three($big, $one)->toArray()[4999], "\n";

    echo "--- three evaluations per operation, whatever the size\n";
    $before = \NumPower\Spike\counters()['predicate_evals'];
    $ok = true;
    for ($i = 0; $i < 300; $i++) {
        $ok = $ok && three($a, $b)->toArray() === [2.5] && three($big, $one)->toArray()[0] === 5.0;
    }
    $evals = \NumPower\Spike\counters()['predicate_evals'] - $before;
    echo 'results stay right: ', var_export($ok, true), "\n";
    echo 'evaluations: ', $evals, ' expected: ', 300 * 2 * 3 * 3, "\n";
}

check_cost();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- results
one element: 2.5
many elements: 5
--- three evaluations per operation, whatever the size
results stay right: true
evaluations: 5400 expected: 5400
int(0)
