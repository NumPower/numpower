--TEST--
numpower spike: compound assignment on an element of an NDArray, of an array and of an ArrayAccess object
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

/** An ArrayAccess container that records every call the engine makes. */
final class Bag implements ArrayAccess
{
    public array $items = [];
    public array $log = [];
    public bool $fresh = false;

    public function offsetExists(mixed $offset): bool
    {
        $this->log[] = 'exists ' . $offset;
        return isset($this->items[$offset]);
    }

    public function offsetGet(mixed $offset): mixed
    {
        $this->log[] = 'get ' . $offset;
        $item = $this->items[$offset] ?? null;
        return $this->fresh && $item instanceof NDArray ? clone $item : $item;
    }

    public function offsetSet(mixed $offset, mixed $value): void
    {
        $this->log[] = 'set ' . $offset . ' ' . (is_object($value) ? 'object' : var_export($value, true));
        $this->items[$offset] = $value;
    }

    public function offsetUnset(mixed $offset): void
    {
        unset($this->items[$offset]);
    }
}

/** The array and whether it is still the object with this id. */
function dim_line(NDArray $a, int $id): string
{
    return $a . (spl_object_id($a) === $id ? ' same' : ' REBOUND');
}

function check_compound_dim(): void
{
    $b = new NDArray([2, 4, 5]);

    echo "--- an element of an NDArray: read through read_dimension, written through write_dimension\n";
    $nd = new NDArray([10, 20, 30]);
    $nd[0] += 5;
    $nd[1] *= 2.5;
    $nd[2] /= 4;
    $nd[-1] **= 2;
    $nd[0] -= $b[0];
    echo $nd, "\n";
    $one = new NDArray([100]);
    $nd[0] += $one;
    $nd[1] -= $one;
    $nd[2] *= $one;
    echo $nd, "\n";
    echo ops_t_msg(function () use ($nd, $b) {
        $nd[0] += $b;
    }), ' ', $nd, "\n";
    $before = ops_t_live();
    echo ops_t_msg(function () use ($nd, $b) {
        $nd[1] *= $b;
    }), ' ', ops_t_live() - $before, "\n";

    echo "--- an element of an array that is an NDArray: in place\n";
    $x = new NDArray([1, 2, 3]);
    $id = spl_object_id($x);
    $arr = ['k' => $x, 'n' => ['m' => $x], 5 => $x];
    $arr['k'] += $b;
    $arr['n']['m'] *= 2;
    $arr[5] -= 1;
    echo dim_line($arr['k'], $id), ' ', dim_line($arr['n']['m'], $id), ' ', dim_line($arr[5], $id), ' ', dim_line($x, $id), "\n";
    $copy = $arr;
    $copy['k'] += 1000;
    echo dim_line($arr['k'], $id), ' ', dim_line($copy['k'], $id), "\n";
    $list = [new NDArray([1, 1, 1])];
    $lid = spl_object_id($list[0]);
    foreach ($list as $key => $item) {
        $item += $b;
        $list[$key] += 1;
    }
    echo dim_line($list[0], $lid), "\n";
    $scalars = ['s' => 1.5, 'i' => 2];
    $scalars['s'] += $b;
    $scalars['i'] *= $b;
    echo $scalars['s'], ' ', $scalars['i'], "\n";
    unset($arr, $copy, $list, $item, $scalars);

    echo "--- an ArrayAccess element: offsetGet returns the array, offsetSet stores it back\n";
    $bag = new Bag();
    $y = new NDArray([1, 2, 3]);
    $yid = spl_object_id($y);
    $bag['k'] = $y;
    $bag['k'] += $b;
    $bag['k'] *= 2;
    echo dim_line($bag['k'], $yid), ' ', dim_line($y, $yid), ' ', json_encode($bag->log), "\n";
    $bag->log = [];
    $bag['k'] **= 1;
    $bag['k'] -= $bag['k'];
    echo $y, ' ', json_encode($bag->log), "\n";

    echo "--- an ArrayAccess whose offsetGet returns a new copy: the copy is changed and stored\n";
    $fresh = new Bag();
    $fresh->fresh = true;
    $fresh->items['k'] = new NDArray([1, 2, 3]);
    $original = $fresh->items['k'];
    $fresh['k'] += $b;
    echo $original, ' ', $fresh->items['k'], ' ', var_export($original === $fresh->items['k'], true), "\n";
    $fresh['k'] += 1;
    echo $fresh->items['k'], ' ', json_encode($fresh->log), "\n";

    echo "--- an ArrayAccess element that is a number: the result is a new array, stored back\n";
    $nums = new Bag();
    $nums['s'] = 1.5;
    $nums['s'] += $b;
    echo $nums->items['s'], ' ', json_encode($nums->log), "\n";
    unset($nums, $fresh, $original, $y);

    echo "--- a refused result and a missing element leave the container alone\n";
    $bag->log = [];
    echo ops_t_msg(function () use ($bag) {
        $bag['k'] <<= 2;
    }), ' ', json_encode($bag->log), "\n";
    $mixed = new Bag();
    $mixed['v'] = new NDArray([1]);
    echo ops_t_msg(function () use ($mixed, $b) {
        $mixed['v'] += $b;
    }), ' ', $mixed->items['v'], ' ', json_encode($mixed->log), "\n";

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($b) {
        $nd = new NDArray([1, 2, 3]);
        $nd[0] += 1;
        $arr = ['k' => new NDArray([1, 2, 3])];
        $arr['k'] += $b;
        $bag = new Bag();
        $bag['k'] = new NDArray([1, 2, 3]);
        $bag['k'] *= $b;
        try {
            $nd[1] += $b;
        } catch (\TypeError $e) {
        }
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $nd = new NDArray([0, 0, 0]);
    $arr = ['k' => new NDArray([0, 0, 0])];
    $aid = spl_object_id($arr['k']);
    $hot = new Bag();
    $hot['k'] = new NDArray([0, 0, 0]);
    $hid = spl_object_id($hot['k']);
    $step = new NDArray([1, 2, 3]);
    for ($i = 0; $i < 300; $i++) {
        $nd[$i % 3] += 1;
        $nd[1] *= 1.0;
        $arr['k'] += $step;
        $arr['k'] *= 1.0;
        $hot['k'] += $step;
    }
    echo $nd, ' ', dim_line($arr['k'], $aid), ' ', dim_line($hot['k'], $hid), ' ', count($hot->log), "\n";
}

check_compound_dim();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- an element of an NDArray: read through read_dimension, written through write_dimension
[13, 50, 56.25]
[113, -50, 5625]
TypeError: NDArray element must be int, float or a one-element NDArray, NumPower\NDArray given [113, -50, 5625]
TypeError: NDArray element must be int, float or a one-element NDArray, NumPower\NDArray given 0
--- an element of an array that is an NDArray: in place
[5, 11, 15] same [5, 11, 15] same [5, 11, 15] same [5, 11, 15] same
[1005, 1011, 1015] same [1005, 1011, 1015] same
[4, 6, 7] same
[3.5, 5.5, 6.5] [4, 8, 10]
--- an ArrayAccess element: offsetGet returns the array, offsetSet stores it back
[6, 12, 16] same [6, 12, 16] same ["set k object","get k","set k object","get k","set k object","get k"]
[0, 0, 0] ["get k","set k object","get k","get k","set k object"]
--- an ArrayAccess whose offsetGet returns a new copy: the copy is changed and stored
[1, 2, 3] [3, 6, 8] false
[4, 7, 9] ["get k","set k object","get k","set k object"]
--- an ArrayAccess element that is a number: the result is a new array, stored back
[3.5, 5.5, 6.5] ["set s 1.5","get s","set s object"]
--- a refused result and a missing element leave the container alone
TypeError: operator << is not supported for float64 arrays ["get k"]
ValueError: the result of size 3 does not fit the target of size 1; a compound assignment never grows an array [1] ["set v object","get v"]
--- leaks
0
[100, 100, 100] [300, 600, 900] same [300, 600, 900] same 603
int(0)
