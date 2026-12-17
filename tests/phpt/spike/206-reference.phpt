--TEST--
numpower spike: operators and compound assignment with references on either side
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

final class Cell
{
    public $plain;
    public NDArray $typed;
    public int $count = 1;

    public function __construct(NDArray $x)
    {
        $this->plain = $x;
        $this->typed = $x;
    }
}

/** A function whose parameter is a reference. */
function add_to(NDArray &$target, mixed $by): void
{
    $target += $by;
}

/** The array and whether it is still the object with this id. */
function ref_line(NDArray $a, int $id): string
{
    return $a . (spl_object_id($a) === $id ? ' same' : ' REBOUND');
}

function check_reference(): void
{
    $nd = new NDArray([7, 8, 9]);
    $id = spl_object_id($nd);

    echo "--- a reference on the right: % and << pass the reference itself to the handler\n";
    $x = 4;
    $ref = &$x;
    echo ops_t_show($nd % $ref), ' ', ops_t_show($ref % $nd), ' ', ops_t_run(fn() => $nd << $ref), ' ',
        ops_t_run(fn() => $ref << $nd), ' ', ops_t_run(fn() => $nd >> $ref), "\n";
    echo ops_t_msg(function () use ($nd, &$ref) {
        $nd << $ref;
    }), "\n";
    $y = 2.0;
    $fref = &$y;
    echo ops_t_show($nd + $fref), ' ', ops_t_show($fref * $nd), ' ', ops_t_show($nd ** $fref), ' ', ops_t_show($fref % $nd), "\n";
    $other = new NDArray([1, 2, 3]);
    $oref = &$other;
    echo ops_t_show($nd % $oref), ' ', ops_t_show($oref % $nd), ' ', ops_t_show($nd - $oref), ' ', ops_t_show($oref - $nd), "\n";
    echo ops_t_msg(function () use ($nd, &$oref) {
        $nd << $oref;
    }), "\n";
    $text = 'abc';
    $tref = &$text;
    echo ops_t_msg(function () use ($nd, &$tref) {
        $nd % $tref;
    }), "\n";
    unset($ref, $fref, $oref, $tref);

    echo "--- a reference to an array on the left of a compound assignment: in place\n";
    $r = &$nd;
    $r += $other;
    $r %= 4;
    echo ref_line($nd, $id), ' ', ref_line($r, $id), "\n";
    $arr = [&$nd, 'k' => &$nd];
    $arr[0] *= 2;
    $arr['k'] -= 1;
    echo ref_line($nd, $id), ' ', ref_line($arr[0], $id), "\n";
    add_to($nd, 100);
    echo ref_line($nd, $id), "\n";
    $both = [new NDArray([1, 1, 1]), new NDArray([2, 2, 2])];
    foreach ($both as &$item) {
        $item *= 3;
        $item += $nd;
    }
    unset($item);
    echo $both[0], ' ', $both[1], "\n";
    unset($r, $arr, $both);

    echo "--- a reference to a number on the left: the number is replaced for everyone\n";
    $n = 5;
    $m = &$n;
    $m += $other;
    echo get_debug_type($n), ' ', $n, ' ', get_debug_type($m), ' ', $m, ' ', var_export($n === $m, true), "\n";
    $q = 2;
    $qq = &$q;
    echo ops_t_msg(function () use (&$qq, $other) {
        $qq <<= $other;
    }), ' ', var_export($q, true), ' ', var_export($qq, true), "\n";
    unset($m, $qq);

    echo "--- references to properties, typed and untyped\n";
    $a = new NDArray([1, 2, 3]);
    $aid = spl_object_id($a);
    $c = new Cell($a);
    $p = &$c->plain;
    $p += $other;
    $t = &$c->typed;
    $t *= 2;
    echo ref_line($c->plain, $aid), ' ', ref_line($c->typed, $aid), ' ', ref_line($a, $aid), "\n";
    $k = &$c->count;
    echo ops_t_msg(function () use (&$k, $other) {
        $k += $other;
    }), ' ', $c->count, ' ', $k, "\n";
    $k += 4;
    echo $c->count, "\n";
    unset($p, $t, $k);

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($other) {
        $z = 3;
        $zr = &$z;
        $zr += $other;
        $nd = new NDArray([1, 2, 3]);
        $nr = &$nd;
        $nr %= $nd;
        $nr += $zr;
        try {
            $nr <<= $nd;
        } catch (\TypeError $e) {
        }
        $w = 2;
        $wr = &$w;
        try {
            $nd % ($wr << $nd);
        } catch (\TypeError $e) {
        }
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $nd = new NDArray([1, 2, 3]);
    $nid = spl_object_id($nd);
    $v = 3;
    $vr = &$v;
    $sum = 0.0;
    $errors = 0;
    $rn = &$nd;
    for ($i = 0; $i < 300; $i++) {
        $tmp = $nd % $vr;
        $sum += $tmp[2];
        try {
            $nd << $vr;
        } catch (\TypeError $e) {
            $errors++;
        }
        $rn += 1;
        $rn -= 1;
        $s = $i;
        $sr = &$s;
        $sr += $nd;
        $sum += $s[0];
        unset($sr);
    }
    echo $sum, ' ', $errors, ' ', ref_line($nd, $nid), "\n";
}

check_reference();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- a reference on the right: % and << pass the reference itself to the handler
[3, 0, 1] [4, 4, 4] TypeError TypeError TypeError
TypeError: operator << is not supported for float64 arrays
[9, 10, 11] [14, 16, 18] [49, 64, 81] [2, 2, 2]
[0, 0, 0] [1, 2, 3] [6, 6, 6] [-6, -6, -6]
TypeError: operator << is not supported for float64 arrays
TypeError: cannot apply % to NumPower\NDArray and string
--- a reference to an array on the left of a compound assignment: in place
[0, 2, 0] same [0, 2, 0] same
[-1, 3, -1] same [-1, 3, -1] same
[99, 103, 99] same
[102, 106, 102] [105, 109, 105]
--- a reference to a number on the left: the number is replaced for everyone
NumPower\NDArray [6, 7, 8] NumPower\NDArray [6, 7, 8] true
TypeError: operator << is not supported for float64 arrays 2 2
--- references to properties, typed and untyped
[4, 8, 12] same [4, 8, 12] same [4, 8, 12] same
TypeError: Cannot assign NumPower\NDArray to reference held by property Cell::$count of type int 1 1
5
--- leaks
0
45150 300 [1, 2, 3] same
int(0)
