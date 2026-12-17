--TEST--
numpower spike: constructor (embedded and heap storage, validation, refusal of a second construction)
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#handler-contract
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

function check_construct(): void
{
    // Up to 8 elements live inside the object (no block); more than 8 take exactly one heap block.
    foreach ([0, 1, 2, 7, 8, 9, 10, 100] as $n) {
        $before = spike_t_alloc();
        $a = new NDArray($n === 0 ? [] : range(1, $n));
        $during = spike_t_alloc();
        echo "n=$n count=", count($a), ' blocks=', $during['total'] - $before['total'],
            ' live=', $during['live'] - $before['live'],
            ' bytes=', $during['bytes'] - $before['bytes'], "\n";
        unset($a);
        $after = spike_t_alloc();
        echo '  after unset: live=', $after['live'] - $before['live'], ' bytes=', $after['bytes'] - $before['bytes'], "\n";
    }

    // The empty array.
    $e = new NDArray([]);
    var_dump(count($e), $e->toArray(), (string) $e);

    // Ints become floats; floats stay; keys are ignored and iteration order is kept.
    var_dump((new NDArray([1, 2.5, -3]))->toArray());
    var_dump((new NDArray(['b' => 1, 'a' => 2.5, 7 => 3]))->toArray());
    var_dump((new NDArray([3 => 10, 1 => 20, 2 => 30]))->toArray());
    var_dump((new NDArray([PHP_INT_MAX, PHP_INT_MIN]))->toArray());
    var_dump((new NDArray([NAN, INF, -INF, -0.0]))->toArray());

    // Reference elements are read through.
    $x = 4;
    $with_ref = new NDArray([&$x, 5]);
    $x = 99;
    var_dump($with_ref->toArray());

    // A second construction is refused and leaves the array alone.
    $a = new NDArray([1, 2, 3]);
    echo spike_t_throws(fn() => $a->__construct([9])), "\n";
    var_dump($a->toArray());

    // Bad element types name the index; nothing is allocated before every element is checked.
    $bad = [
        'string' => ['x'],
        'null at 1' => [1, null],
        'bool at 2' => [1, 2, true],
        'array at 0' => [[1]],
        'object at 3' => [1, 2, 3, new stdClass()],
        'numeric string' => [1, '2'],
        'late bad in a big list' => array_merge(range(1, 20), ['oops']),
    ];
    foreach ($bad as $label => $input) {
        $before = spike_t_alloc();
        echo $label, ': ', spike_t_throws(fn() => new NDArray($input)), "\n";
        $after = spike_t_alloc();
        echo '  blocks=', $after['total'] - $before['total'], ' live=', $after['live'] - $before['live'], "\n";
    }

    // Wrong argument shapes are refused by the engine.
    echo explode(':', spike_t_throws(fn() => new NDArray('abc')))[0], "\n";
    try {
        new NDArray();
    } catch (\ArgumentCountError $e) {
        echo 'ArgumentCountError', "\n";
    }

    // Repeated so that the tracing JIT compiles the loop.
    $sum = 0.0;
    for ($i = 0; $i < 300; $i++) {
        $t = new NDArray([$i, $i + 1, $i + 2]);
        $sum += $t[1];
        $h = new NDArray(range($i, $i + 9));
        $sum += $h[9];
    }
    var_dump($sum);
}

check_construct();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
n=0 count=0 blocks=0 live=0 bytes=0
  after unset: live=0 bytes=0
n=1 count=1 blocks=0 live=0 bytes=0
  after unset: live=0 bytes=0
n=2 count=2 blocks=0 live=0 bytes=0
  after unset: live=0 bytes=0
n=7 count=7 blocks=0 live=0 bytes=0
  after unset: live=0 bytes=0
n=8 count=8 blocks=0 live=0 bytes=0
  after unset: live=0 bytes=0
n=9 count=9 blocks=1 live=1 bytes=72
  after unset: live=0 bytes=0
n=10 count=10 blocks=1 live=1 bytes=80
  after unset: live=0 bytes=0
n=100 count=100 blocks=1 live=1 bytes=800
  after unset: live=0 bytes=0
int(0)
array(0) {
}
string(2) "[]"
array(3) {
  [0]=>
  float(1)
  [1]=>
  float(2.5)
  [2]=>
  float(-3)
}
array(3) {
  [0]=>
  float(1)
  [1]=>
  float(2.5)
  [2]=>
  float(3)
}
array(3) {
  [0]=>
  float(10)
  [1]=>
  float(20)
  [2]=>
  float(30)
}
array(2) {
  [0]=>
  float(9.223372036854776E+18)
  [1]=>
  float(-9.223372036854776E+18)
}
array(4) {
  [0]=>
  float(NAN)
  [1]=>
  float(INF)
  [2]=>
  float(-INF)
  [3]=>
  float(-0)
}
array(2) {
  [0]=>
  float(4)
  [1]=>
  float(5)
}
Error: NDArray is already initialized
array(3) {
  [0]=>
  float(1)
  [1]=>
  float(2)
  [2]=>
  float(3)
}
string: TypeError: NumPower\NDArray::__construct(): element at index 0 must be int|float, string given
  blocks=0 live=0
null at 1: TypeError: NumPower\NDArray::__construct(): element at index 1 must be int|float, null given
  blocks=0 live=0
bool at 2: TypeError: NumPower\NDArray::__construct(): element at index 2 must be int|float, bool given
  blocks=0 live=0
array at 0: TypeError: NumPower\NDArray::__construct(): element at index 0 must be int|float, array given
  blocks=0 live=0
object at 3: TypeError: NumPower\NDArray::__construct(): element at index 3 must be int|float, stdClass given
  blocks=0 live=0
numeric string: TypeError: NumPower\NDArray::__construct(): element at index 1 must be int|float, string given
  blocks=0 live=0
late bad in a big list: TypeError: NumPower\NDArray::__construct(): element at index 20 must be int|float, string given
  blocks=0 live=0
TypeError
ArgumentCountError
float(92700)
int(0)
