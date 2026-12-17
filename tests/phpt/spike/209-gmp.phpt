--TEST--
numpower spike: a GMP number on the right is served by the GMP handler through delegation, and nothing leaks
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
if (!extension_loaded('gmp')) {
    die('skip gmp is not loaded');
}
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';

use NumPower\NDArray;

function check_gmp(): void
{
    $a = new NDArray([1, 2, 3]);
    $b = new NDArray([10, 20, 30]);
    $g = gmp_init(2);

    echo "--- every binary operator, array first then GMP first: the GMP handler answers both (it cannot use an array)\n";
    $ops = [
        '+' => fn($x, $y) => $x + $y,
        '-' => fn($x, $y) => $x - $y,
        '*' => fn($x, $y) => $x * $y,
        '/' => fn($x, $y) => $x / $y,
        '%' => fn($x, $y) => $x % $y,
        '**' => fn($x, $y) => $x ** $y,
        '<<' => fn($x, $y) => $x << $y,
        '>>' => fn($x, $y) => $x >> $y,
        '&' => fn($x, $y) => $x & $y,
        '|' => fn($x, $y) => $x | $y,
        '^' => fn($x, $y) => $x ^ $y,
    ];
    foreach ($ops as $symbol => $op) {
        echo str_pad($symbol, 3), 'nd,gmp ', ops_t_chain(fn() => $op($a, $g)), "\n";
        echo str_pad('', 3), 'gmp,nd ', ops_t_chain(fn() => $op($g, $a)), "\n";
    }

    echo "--- the array is a temporary, and the GMP number is first or last\n";
    $live = ops_t_live();
    echo ops_t_chain(fn() => ($a + $b) * $g), "\n";
    echo ops_t_chain(fn() => $g * ($a + $b)), "\n";
    echo ops_t_chain(fn() => ($a + $b) - $g), "\n";
    echo ops_t_chain(fn() => $g - ($a + $b)), "\n";
    echo ops_t_chain(fn() => ($a * 2) % $g), "\n";
    echo 'temporaries freed: ', ops_t_live() - $live, "\n";

    echo "--- compound assignment: the target keeps its object and its values\n";
    $id = spl_object_id($a);
    echo ops_t_chain(function () use ($a, $g) {
        $a += $g;
    }), ' ', spl_object_id($a) === $id ? 'same' : 'REBOUND', ' ', $a, "\n";
    echo ops_t_chain(function () use ($a, $g) {
        $a %= $g;
    }), ' ', $a, "\n";
    $other = gmp_init(10);
    echo ops_t_chain(function () use ($other, $a) {
        $other += $a;
    }), ' ', $other, "\n";

    echo "--- references, and a property that holds the GMP number\n";
    $gr = &$g;
    echo ops_t_chain(fn() => $a % $gr), "\n";
    echo ops_t_chain(fn() => $a - $gr), "\n";
    echo ops_t_chain(fn() => $gr - $a), "\n";
    $holder = new stdClass();
    $holder->g = $g;
    echo ops_t_chain(function () use ($a, $holder) {
        $a *= $holder->g;
    }), "\n";
    unset($gr, $holder);

    echo "--- . leaves the work to the conversions\n";
    echo $a . $g, ' ', $g . $a, "\n";

    echo "--- GMP on its own side still works\n";
    echo $g + 3, ' ', 2 ** $g, ' ', $g * $g, "\n";

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($a, $b, $g) {
        foreach ([fn() => $a + $g, fn() => $g * $a, fn() => ($a + $b) * $g, fn() => $a ** $g, fn() => $a % $g] as $f) {
            try {
                $f();
            } catch (\TypeError $e) {
            }
        }
        $c = $a;
        try {
            $c += $g;
        } catch (\TypeError $e) {
        }
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $caught = 0;
    for ($i = 0; $i < 300; $i++) {
        try {
            $x = $a + $g;
        } catch (\TypeError $e) {
            $caught++;
        }
        try {
            $x = ($a + $b) * $g;
        } catch (\TypeError $e) {
            $caught++;
        }
        try {
            $x = $g - $a;
        } catch (\TypeError $e) {
            $caught++;
        }
        $c = $a;
        try {
            $c %= $g;
        } catch (\TypeError $e) {
            $caught++;
        }
    }
    echo $caught, ' ', $a, ' ', $g, "\n";
}

check_gmp();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- every binary operator, array first then GMP first: the GMP handler answers both (it cannot use an array)
+  nd,gmp TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
   gmp,nd TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
-  nd,gmp TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
   gmp,nd TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
*  nd,gmp TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
   gmp,nd TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
/  nd,gmp TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
   gmp,nd TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
%  nd,gmp TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
   gmp,nd TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
** nd,gmp TypeError: Unsupported operand types: NumPower\NDArray ** GMP
   gmp,nd TypeError: Unsupported operand types: GMP ** NumPower\NDArray
<< nd,gmp TypeError: Unsupported operand types: NumPower\NDArray << GMP
   gmp,nd TypeError: Unsupported operand types: GMP << NumPower\NDArray
>> nd,gmp TypeError: Unsupported operand types: NumPower\NDArray >> GMP
   gmp,nd TypeError: Unsupported operand types: GMP >> NumPower\NDArray
&  nd,gmp TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
   gmp,nd TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
|  nd,gmp TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
   gmp,nd TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
^  nd,gmp TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
   gmp,nd TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
--- the array is a temporary, and the GMP number is first or last
TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
temporaries freed: 0
--- compound assignment: the target keeps its object and its values
TypeError: Number must be of type GMP|string|int, NumPower\NDArray given same [1, 2, 3]
TypeError: Number must be of type GMP|string|int, NumPower\NDArray given [1, 2, 3]
TypeError: Number must be of type GMP|string|int, NumPower\NDArray given 10
--- references, and a property that holds the GMP number
TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
TypeError: Number must be of type GMP|string|int, NumPower\NDArray given
--- . leaves the work to the conversions
[1, 2, 3]2 2[1, 2, 3]
--- GMP on its own side still works
5 4 4
--- leaks
0
1200 [1, 2, 3] 2
int(0)
