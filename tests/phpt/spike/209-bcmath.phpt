--TEST--
numpower spike: a BcMath\Number on the right is served by the BcMath handler through delegation (PHP 8.4 and later)
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#do-operation
References: none
--SKIPIF--
<?php
if (!extension_loaded('numpower')) {
    die('skip numpower is not loaded');
}
if (!class_exists('BcMath\Number')) {
    die('skip BcMath\Number does not exist (PHP 8.4 and later with bcmath)');
}
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';

use NumPower\NDArray;

function check_bcmath(): void
{
    $many = new NDArray([1, 2, 3]);
    $one = new NDArray([4]);
    $bc = new BcMath\Number('2.5');

    echo "--- BcMath\\Number with an array on either side: the BcMath handler answers, and it refuses the array\n";
    $ops = [
        '+' => fn($x, $y) => $x + $y,
        '-' => fn($x, $y) => $x - $y,
        '*' => fn($x, $y) => $x * $y,
        '/' => fn($x, $y) => $x / $y,
        '%' => fn($x, $y) => $x % $y,
        '**' => fn($x, $y) => $x ** $y,
    ];
    foreach ($ops as $symbol => $op) {
        echo str_pad($symbol, 3), 'many,bc ', ops_t_run(fn() => $op($many, $bc)), ' | bc,many ', ops_t_run(fn() => $op($bc, $many)),
            ' | one,bc ', ops_t_run(fn() => $op($one, $bc)), ' | bc,one ', ops_t_run(fn() => $op($bc, $one)), "\n";
    }
    echo ops_t_chain(fn() => $many + $bc), "\n";
    echo ops_t_chain(fn() => $bc + $many), "\n";
    echo ops_t_chain(fn() => $one * $bc), "\n";

    echo "--- compound assignment: the target keeps its object and its values\n";
    $id = spl_object_id($many);
    echo ops_t_run(function () use ($many, $bc) {
        $many += $bc;
    }), ' ', spl_object_id($many) === $id ? 'same' : 'REBOUND', ' ', $many, "\n";

    echo "--- BcMath on its own side still works\n";
    echo $bc + 1, ' ', 3 * $bc, ' ', $bc ** 2, "\n";

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($many, $one, $bc) {
        foreach ([fn() => $many + $bc, fn() => $bc - $many, fn() => ($many + $many) * $bc, fn() => $one / $bc] as $f) {
            try {
                $f();
            } catch (\TypeError $e) {
            }
        }
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $caught = 0;
    for ($i = 0; $i < 300; $i++) {
        try {
            $x = $many + $bc;
        } catch (\TypeError $e) {
            $caught++;
        }
        try {
            $x = $bc * $many;
        } catch (\TypeError $e) {
            $caught++;
        }
        try {
            $x = ($many + $many) - $bc;
        } catch (\TypeError $e) {
            $caught++;
        }
    }
    echo $caught, ' ', $many, ' ', $bc, "\n";
}

check_bcmath();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- BcMath\Number with an array on either side: the BcMath handler answers, and it refuses the array
+  many,bc TypeError | bc,many TypeError | one,bc TypeError | bc,one TypeError
-  many,bc TypeError | bc,many TypeError | one,bc TypeError | bc,one TypeError
*  many,bc TypeError | bc,many TypeError | one,bc TypeError | bc,one TypeError
/  many,bc TypeError | bc,many TypeError | one,bc TypeError | bc,one TypeError
%  many,bc TypeError | bc,many TypeError | one,bc TypeError | bc,one TypeError
** many,bc TypeError | bc,many TypeError | one,bc TypeError | bc,one TypeError
TypeError: NDArray with 3 elements cannot be converted to a number
TypeError: Unsupported operand types: BcMath\Number + NumPower\NDArray
TypeError: Unsupported operand types: NumPower\NDArray * BcMath\Number
--- compound assignment: the target keeps its object and its values
TypeError same [1, 2, 3]
--- BcMath on its own side still works
3.5 7.5 6.25
--- leaks
0
900 [1, 2, 3] 2.5
int(0)
