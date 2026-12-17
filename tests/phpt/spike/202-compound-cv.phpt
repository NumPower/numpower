--TEST--
numpower spike: compound assignment on a variable computes in place and keeps the object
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

/** The array and whether it is still the object with this id. */
function cv_line(NDArray $a, int $id): string
{
    return $a . (spl_object_id($a) === $id ? ' same' : ' REBOUND');
}

function check_compound_cv(): void
{
    $b = new NDArray([2, 4, 5]);
    $cases = [
        '+=' => [function (NDArray $x, mixed $y): void { $x += $y; }, 2.5],
        '-=' => [function (NDArray $x, mixed $y): void { $x -= $y; }, 2.5],
        '*=' => [function (NDArray $x, mixed $y): void { $x *= $y; }, 2.5],
        '/=' => [function (NDArray $x, mixed $y): void { $x /= $y; }, 2.5],
        '%=' => [function (NDArray $x, mixed $y): void { $x %= $y; }, 2.0],
        '**=' => [function (NDArray $x, mixed $y): void { $x **= $y; }, 2.0],
    ];

    echo "--- every operator with an array, an int and a float on the right\n";
    foreach ($cases as $symbol => [$apply, $f]) {
        $line = str_pad($symbol, 4);
        foreach (['nd' => $b, 'int' => 2, 'float' => $f] as $kind => $rhs) {
            $a = new NDArray([7, 8, 9]);
            $id = spl_object_id($a);
            $apply($a, $rhs);
            $line .= $kind . ' ' . cv_line($a, $id) . ' | ';
        }
        echo rtrim($line, ' |'), "\n";
    }

    echo "--- written out in the function body (a variable on the left)\n";
    $a = new NDArray([7, 8, 9]);
    $id = spl_object_id($a);
    $a += $b;
    $a *= 0.5;
    $a -= $b;
    $a **= 2;
    $a /= $b;
    $a %= 3;
    echo cv_line($a, $id), "\n";

    echo "--- the value of the expression is the same object\n";
    $a = new NDArray([1, 2, 3]);
    $z = ($a += 10);
    var_dump($z === $a);
    $z += 1;
    echo $a, ' ', $z, "\n";

    echo "--- aliases see the change: a reference, and a second variable\n";
    $a = new NDArray([1, 2, 3]);
    $id = spl_object_id($a);
    $r = &$a;
    $r += $b;
    echo cv_line($a, $id), ' ', cv_line($r, $id), "\n";
    unset($r);
    $c = $a;
    $a += 1;
    echo cv_line($a, $id), ' ', cv_line($c, $id), "\n";
    $c *= 2;
    echo cv_line($a, $id), ' ', cv_line($c, $id), "\n";
    $list = [$a, $a];
    $a -= 100;
    echo $list[0], ' ', $list[1], ' ', $c, "\n";
    unset($list);

    echo "--- the same array on both sides is elementwise\n";
    $a = new NDArray([1, 2, 3]);
    $a += $a;
    echo $a, ' ';
    $a *= $a;
    echo $a, ' ';
    $a -= $a;
    echo $a, ' ';
    $a = new NDArray([4, 8]);
    $a /= $a;
    echo $a, "\n";

    echo "--- a one-element right side is repeated; a result that does not fit throws and changes nothing\n";
    $a = new NDArray([1, 2, 3]);
    $one = new NDArray([10]);
    $a += $one;
    echo $a, "\n";
    echo ops_t_msg(function () use ($a) {
        $a += new NDArray([1, 2]);
    }), ' ', $a, "\n";
    echo ops_t_msg(function () use ($one, $a) {
        $one += $a;
    }), ' ', $one, "\n";
    $one *= $one;
    echo $one, "\n";
    $none = new NDArray([]);
    $none += $one;
    echo $none, "\n";

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($b) {
        $t = new NDArray([1, 2, 3]);
        $t += $b;
        $t *= $t;
        $t -= 1.5;
        $t %= 2.0;
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $acc = new NDArray([0, 0, 0]);
    $id = spl_object_id($acc);
    $step = new NDArray([1, 2, 3]);
    $sum = 0.0;
    for ($i = 0; $i < 300; $i++) {
        $acc += $step;
        $acc *= 1.5;
        $acc -= 0.5;
        $acc /= 1.5;
        $sum += $acc[2];
    }
    echo cv_line($acc, $id), ' ', $sum, "\n";
    $counter = 0;
    for ($i = 0; $i < 300; $i++) {
        $d = new NDArray([$i, $i, $i]);
        $e = $d;
        $d += $step;
        $counter += $e[1] === $d[1] ? 1 : 0;
    }
    echo $counter, "\n";
}

check_compound_cv();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- every operator with an array, an int and a float on the right
+=  nd [9, 12, 14] same | int [9, 10, 11] same | float [9.5, 10.5, 11.5] same
-=  nd [5, 4, 4] same | int [5, 6, 7] same | float [4.5, 5.5, 6.5] same
*=  nd [14, 32, 45] same | int [14, 16, 18] same | float [17.5, 20, 22.5] same
/=  nd [3.5, 2, 1.8] same | int [3.5, 4, 4.5] same | float [2.8, 3.2, 3.6] same
%=  nd [1, 0, 4] same | int [1, 0, 1] same | float [1, 0, 1] same
**= nd [49, 4096, 59049] same | int [49, 64, 81] same | float [49, 64, 81] same
--- written out in the function body (a variable on the left)
[0.125, 1, 0.8] same
--- the value of the expression is the same object
bool(true)
[12, 13, 14] [12, 13, 14]
--- aliases see the change: a reference, and a second variable
[3, 6, 8] same [3, 6, 8] same
[4, 7, 9] same [4, 7, 9] same
[8, 14, 18] same [8, 14, 18] same
[-92, -86, -82] [-92, -86, -82] [-92, -86, -82]
--- the same array on both sides is elementwise
[2, 4, 6] [4, 16, 36] [0, 0, 0] [1, 1]
--- a one-element right side is repeated; a result that does not fit throws and changes nothing
[11, 12, 13]
ValueError: operands of size 3 and 2 cannot be broadcast together [11, 12, 13]
ValueError: the result of size 3 does not fit the target of size 1; a compound assignment never grows an array [10]
[100]
[]
--- leaks
0
[200.00000000000003, 500, 800.0000000000001] same 120400
300
int(0)
