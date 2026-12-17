--TEST--
numpower spike: binary operators on NDArray, int and float operands
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#do-operation
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';

use NumPower\NDArray;

function check_binary(): void
{
    $a = new NDArray([7, 8, 9]);
    $b = new NDArray([2, 4, 5]);

    echo "--- every operator with every operand pairing (array a, array b, int 2, float f)\n";
    /* The float is 2.0 where the engine converts a float operand to int first (% << >> & | ^) and where a
     * result must be exact (**), so that no deprecation is raised and no libm rounding shows. */
    $ops = [
        '+' => [fn($x, $y) => $x + $y, 2.5],
        '-' => [fn($x, $y) => $x - $y, 2.5],
        '*' => [fn($x, $y) => $x * $y, 2.5],
        '/' => [fn($x, $y) => $x / $y, 2.5],
        '%' => [fn($x, $y) => $x % $y, 2.0],
        '**' => [fn($x, $y) => $x ** $y, 2.0],
        '<<' => [fn($x, $y) => $x << $y, 2.0],
        '>>' => [fn($x, $y) => $x >> $y, 2.0],
        '&' => [fn($x, $y) => $x & $y, 2.0],
        '|' => [fn($x, $y) => $x | $y, 2.0],
        '^' => [fn($x, $y) => $x ^ $y, 2.0],
    ];
    foreach ($ops as $symbol => [$op, $f]) {
        echo str_pad($symbol, 3), 'nd,nd ', ops_t_run(fn() => $op($a, $b)),
            ' | nd,int ', ops_t_run(fn() => $op($a, 2)),
            ' | nd,float ', ops_t_run(fn() => $op($a, $f)),
            ' | int,nd ', ops_t_run(fn() => $op(2, $b)),
            ' | float,nd ', ops_t_run(fn() => $op($f, $b)), "\n";
    }

    echo "--- the same through literals, so that the operand kinds differ (constant, temporary, variable)\n";
    echo ops_t_show($a + 2), ' ', ops_t_show(2 + $a), ' ', ops_t_show($a * 2), ' ', ops_t_show(2 * $a), ' ',
        ops_t_show(2.5 * $a), ' ', ops_t_show($a * 2.5), "\n";
    echo ops_t_show(($a + $b) * $a), ' ', ops_t_show($a * ($a + $b)), ' ', ops_t_show(10 - ($a + $b)), ' ',
        ops_t_show(($a + $b) - 10), ' ', ops_t_show(100 / ($a * $b)), "\n";
    echo ops_t_show(-$a), ' ', ops_t_show(+$a), ' ', ops_t_show(-(-$a)), ' ', ops_t_show(-($a + $b)), "\n";

    echo "--- division by zero and special values give IEEE results, with no exception\n";
    echo ops_t_show($a / 0), ' ', ops_t_show(-$a / 0), ' ', ops_t_show(new NDArray([0, 0]) / 0), ' ',
        ops_t_show(1 / new NDArray([0, 2])), ' ', ops_t_show($a % 0), ' ', ops_t_show((new NDArray([-1])) ** 0.5), "\n";

    echo "--- a one-element array repeats; other size mismatches throw\n";
    $one = new NDArray([10]);
    $none = new NDArray([]);
    echo ops_t_show($a + $one), ' ', ops_t_show($one + $a), ' ', ops_t_show($one * $one), ' ',
        ops_t_show($none + $one), ' ', ops_t_show($one - $none), ' ', ops_t_show($none * $none), "\n";
    echo ops_t_msg(fn() => $a + new NDArray([1, 2])), "\n";
    echo ops_t_msg(fn() => new NDArray([1, 2]) * $a), "\n";
    echo ops_t_msg(fn() => $a / $none), "\n";
    echo ops_t_msg(fn() => $none ** $a), "\n";

    echo "--- an operation returns a fresh object that nothing else holds\n";
    $c = $a + $b;
    $d = $a + $b;
    var_dump($c !== $a, $c !== $b, $c !== $d, spl_object_id($c) !== spl_object_id($d));
    echo 'a ', $a, ' b ', $b, ' c ', $c, "\n";
    $live = ops_t_live();
    $e = $c * 2;
    echo 'one more object: ', ops_t_live() - $live, "\n";
    unset($e);
    echo 'freed at once: ', ops_t_live() - $live, "\n";
    echo 'a statement that drops its result: ', ops_t_leak(function () use ($a, $b) {
        $a + $b;
        $a * 2;
        $a - 1.5;
        2 / $b;
    }), "\n";
    $live = ops_t_live();
    $c = $c + $a;
    echo 'the old value of the target is freed, the object count stays: ', ops_t_live() - $live, ' ', $c, "\n";
    $sum = new NDArray([1, 2, 3]);
    $live = ops_t_live();
    $sum = $sum + $sum;
    echo 'a = a + a: ', ops_t_live() - $live, ' ', $sum, "\n";

    echo "--- chains\n";
    echo ops_t_show((($a + $b) * $a - $b) * 0.5), "\n";
    echo ops_t_show(((((((($a + $b) * $a) - $b) * 0.5) + $a) * $b) - 1.0) * $a), "\n";
    echo ops_t_show(($a + $b) * ($a - $b) / ($a + 1)), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $acc = new NDArray([0, 0, 0]);
    $checksum = 0.0;
    for ($i = 0; $i < 300; $i++) {
        $t = ((($a + $b) * $a - $b) * 0.5 + $i) / 2;
        $acc = $acc + $t;
        $m = $a * $b - $i;
        $checksum += $m[0] + $t[2] + 2 * $b[1] + $a[1] / 4;
    }
    echo $acc, ' ', $checksum, "\n";
}

check_binary();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- every operator with every operand pairing (array a, array b, int 2, float f)
+  nd,nd [9, 12, 14] | nd,int [9, 10, 11] | nd,float [9.5, 10.5, 11.5] | int,nd [4, 6, 7] | float,nd [4.5, 6.5, 7.5]
-  nd,nd [5, 4, 4] | nd,int [5, 6, 7] | nd,float [4.5, 5.5, 6.5] | int,nd [0, -2, -3] | float,nd [0.5, -1.5, -2.5]
*  nd,nd [14, 32, 45] | nd,int [14, 16, 18] | nd,float [17.5, 20, 22.5] | int,nd [4, 8, 10] | float,nd [5, 10, 12.5]
/  nd,nd [3.5, 2, 1.8] | nd,int [3.5, 4, 4.5] | nd,float [2.8, 3.2, 3.6] | int,nd [1, 0.5, 0.4] | float,nd [1.25, 0.625, 0.5]
%  nd,nd [1, 0, 4] | nd,int [1, 0, 1] | nd,float [1, 0, 1] | int,nd [0, 2, 2] | float,nd [0, 2, 2]
** nd,nd [49, 4096, 59049] | nd,int [49, 64, 81] | nd,float [49, 64, 81] | int,nd [4, 16, 32] | float,nd [4, 16, 32]
<< nd,nd TypeError | nd,int TypeError | nd,float TypeError | int,nd TypeError | float,nd TypeError
>> nd,nd TypeError | nd,int TypeError | nd,float TypeError | int,nd TypeError | float,nd TypeError
&  nd,nd TypeError | nd,int TypeError | nd,float TypeError | int,nd TypeError | float,nd TypeError
|  nd,nd TypeError | nd,int TypeError | nd,float TypeError | int,nd TypeError | float,nd TypeError
^  nd,nd TypeError | nd,int TypeError | nd,float TypeError | int,nd TypeError | float,nd TypeError
--- the same through literals, so that the operand kinds differ (constant, temporary, variable)
[9, 10, 11] [9, 10, 11] [14, 16, 18] [14, 16, 18] [17.5, 20, 22.5] [17.5, 20, 22.5]
[63, 96, 126] [63, 96, 126] [1, -2, -4] [-1, 2, 4] [7.142857142857143, 3.125, 2.2222222222222223]
[-7, -8, -9] [7, 8, 9] [7, 8, 9] [-9, -12, -14]
--- division by zero and special values give IEEE results, with no exception
[INF, INF, INF] [-INF, -INF, -INF] [NAN, NAN] [INF, 0.5] [NAN, NAN, NAN] [NAN]
--- a one-element array repeats; other size mismatches throw
[17, 18, 19] [17, 18, 19] [100] [] [] []
ValueError: operands of size 3 and 2 cannot be broadcast together
ValueError: operands of size 3 and 2 cannot be broadcast together
ValueError: operands of size 3 and 0 cannot be broadcast together
ValueError: operands of size 0 and 3 cannot be broadcast together
--- an operation returns a fresh object that nothing else holds
bool(true)
bool(true)
bool(true)
bool(true)
a [7, 8, 9] b [2, 4, 5] c [9, 12, 14]
one more object: 1
freed at once: 0
a statement that drops its result: 0
the old value of the target is freed, the object count stays: 0 [16, 20, 23]
a = a + a: 0 [2, 4, 6]
--- chains
[30.5, 46, 60.5]
[518, 1720, 3118.5]
[5.625, 5.333333333333333, 5.6]
[27000, 29325, 31500] -6150
int(0)
