--TEST--
numpower spike: compound assignment with a number on the left makes a new array
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#compound-assignment
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';

use NumPower\NDArray;

final class Slots
{
    public $plain = 1.5;
    public int|float|NDArray $union = 2;
    public static $shared = 3;
}

function check_scalar_lhs(): void
{
    $nd = new NDArray([2, 4, 5]);
    $ndid = spl_object_id($nd);

    echo "--- a float or an int variable becomes an array\n";
    $s = 1.5;
    $s += $nd;
    echo get_debug_type($s), ' ', $s, "\n";
    $i = 2;
    $i *= $nd;
    echo get_debug_type($i), ' ', $i, "\n";
    var_dump($s !== $nd, $i !== $nd, $s !== $i, spl_object_id($nd) === $ndid);
    echo $nd, "\n";

    echo "--- every operator\n";
    $line = '';
    foreach ([
        '+=' => function (mixed $x, NDArray $y): mixed { $x += $y; return $x; },
        '-=' => function (mixed $x, NDArray $y): mixed { $x -= $y; return $x; },
        '*=' => function (mixed $x, NDArray $y): mixed { $x *= $y; return $x; },
        '/=' => function (mixed $x, NDArray $y): mixed { $x /= $y; return $x; },
        '%=' => function (mixed $x, NDArray $y): mixed { $x %= $y; return $x; },
        '**=' => function (mixed $x, NDArray $y): mixed { $x **= $y; return $x; },
        '<<=' => function (mixed $x, NDArray $y): mixed { $x <<= $y; return $x; },
        '|=' => function (mixed $x, NDArray $y): mixed { $x |= $y; return $x; },
    ] as $symbol => $apply) {
        $line .= $symbol . ' ' . ops_t_run(fn() => $apply(3, $nd)) . ' | ';
    }
    echo rtrim($line, ' |'), "\n";

    echo "--- a refused operator keeps the number\n";
    $i = 7;
    echo ops_t_msg(function () use (&$i, $nd) {
        $i <<= $nd;
    }), ' ', var_export($i, true), "\n";
    $f = 7.0;
    echo ops_t_msg(function () use (&$f, $nd) {
        $f ^= $nd;
    }), ' ', var_export($f, true), "\n";

    echo "--- the value of the expression and the old value\n";
    $s = 10;
    $t = ($s -= $nd);
    var_dump($t === $s);
    echo $t, "\n";
    $s = 10.0;
    $u = &$s;
    $u /= $nd;
    echo get_debug_type($s), ' ', $s, "\n";
    unset($u);

    echo "--- a concatenation uses the string form\n";
    $text = 'n=';
    $text .= $nd;
    echo $text, "\n";

    echo "--- a property that holds a number\n";
    $o = new Slots();
    $o->plain += $nd;
    $o->union *= $nd;
    echo get_debug_type($o->plain), ' ', $o->plain, ' ', get_debug_type($o->union), ' ', $o->union, "\n";
    $before = spl_object_id($o->union);
    $o->union += 1;
    var_dump(spl_object_id($o->union) === $before);
    Slots::$shared += $nd;
    echo get_debug_type(Slots::$shared), ' ', Slots::$shared, "\n";
    Slots::$shared = null;

    echo "--- sizes\n";
    $one = new NDArray([4]);
    $n = 2;
    $n **= $one;
    echo $n, ' ';
    $n = 2;
    $n -= new NDArray([]);
    echo $n, ' ';
    $n = 1;
    echo ops_t_msg(function () use (&$n, $nd) {
        $n += new NDArray([1, 2]) + $nd;
    }), ' ', $n, "\n";

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($nd) {
        $x = 1.5;
        $x += $nd;
        $x -= 1;
        $y = 2;
        $y /= $nd;
        $z = 2;
        try {
            $z <<= $nd;
        } catch (\TypeError $e) {
        }
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $sum = 0.0;
    for ($k = 0; $k < 300; $k++) {
        $s = 1.5 + $k;
        $s += $nd;
        $i = $k;
        $i *= $nd;
        $sum += $s[0] + $i[2];
    }
    echo $sum, "\n";
}

check_scalar_lhs();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- a float or an int variable becomes an array
NumPower\NDArray [3.5, 5.5, 6.5]
NumPower\NDArray [4, 8, 10]
bool(true)
bool(true)
bool(true)
bool(true)
[2, 4, 5]
--- every operator
+= [5, 7, 8] | -= [1, -1, -2] | *= [6, 12, 15] | /= [1.5, 0.75, 0.6] | %= [1, 3, 3] | **= [9, 81, 243] | <<= TypeError | |= TypeError
--- a refused operator keeps the number
TypeError: operator << is not supported for float64 arrays 7
TypeError: operator ^ is not supported for float64 arrays 7.0
--- the value of the expression and the old value
bool(true)
[8, 6, 5]
NumPower\NDArray [5, 2.5, 2]
--- a concatenation uses the string form
n=[2, 4, 5]
--- a property that holds a number
NumPower\NDArray [3.5, 5.5, 6.5] NumPower\NDArray [4, 8, 10]
bool(true)
NumPower\NDArray [5, 7, 8]
--- sizes
[16] [] ValueError: operands of size 2 and 3 cannot be broadcast together 1
--- leaks
0
270150
int(0)
