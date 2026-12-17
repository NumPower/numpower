--TEST--
numpower spike: clone makes an independent deep copy, also when the array is empty or on the heap
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#handler-contract
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

function check_clone(): void
{
    // Embedded array: the copy has its own storage inside its own object, so no block is taken.
    $a = new NDArray([1, 2, 3]);
    $before = spike_t_alloc();
    $b = clone $a;
    $after = spike_t_alloc();
    echo 'embedded clone: blocks=', $after['total'] - $before['total'], "\n";
    var_dump($a !== $b, spl_object_id($a) !== spl_object_id($b));
    $b[0] = 100;
    $a[2] = -1;
    var_dump($a->toArray(), $b->toArray());

    // Heap array: the copy takes a block of its own and the originals stay independent.
    $base = spike_t_alloc();
    $big = new NDArray(range(1, 50));
    $copy = clone $big;
    $mid = spike_t_alloc();
    echo 'heap pair: blocks=', $mid['total'] - $base['total'], ' live=', $mid['live'] - $base['live'],
        ' bytes=', $mid['bytes'] - $base['bytes'], "\n";
    $copy[49] = 0;
    $big[0] = 0;
    var_dump($big[0], $big[49], $copy[0], $copy[49]);
    unset($big);
    var_dump($copy->toArray() === array_merge([1.0], array_map('floatval', range(2, 49)), [0.0]));
    unset($copy);
    $end = spike_t_alloc();
    echo 'blocks and bytes back to the start: ', var_export($end['live'] === $base['live'] && $end['bytes'] === $base['bytes'], true), "\n";

    // Empty array.
    $empty = new NDArray([]);
    $empty_copy = clone $empty;
    var_dump(count($empty_copy), $empty_copy->toArray());

    // A clone of a clone; the data survives the death of the original.
    $c = clone (clone $a);
    unset($a, $b);
    var_dump($c->toArray());

    // Special values are copied bit for bit.
    $special = new NDArray([NAN, -0.0, INF, 1.5e300]);
    $s2 = clone $special;
    var_dump($s2->toArray());

    // The virtual properties follow the copy.
    var_dump($s2->size, $s2->shape);

    // Repeated so that the tracing JIT compiles the loop.
    $sum = 0.0;
    $src = new NDArray([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    for ($i = 0; $i < 300; $i++) {
        $t = clone $src;
        $t[$i % 10] = $i;
        $sum += $t[$i % 10] + $src[$i % 10];
    }
    var_dump($sum);
}

check_clone();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
embedded clone: blocks=0
bool(true)
bool(true)
array(3) {
  [0]=>
  float(1)
  [1]=>
  float(2)
  [2]=>
  float(-1)
}
array(3) {
  [0]=>
  float(100)
  [1]=>
  float(2)
  [2]=>
  float(3)
}
heap pair: blocks=2 live=2 bytes=800
float(0)
float(50)
float(1)
float(0)
bool(true)
blocks and bytes back to the start: true
int(0)
array(0) {
}
array(3) {
  [0]=>
  float(1)
  [1]=>
  float(2)
  [2]=>
  float(-1)
}
array(4) {
  [0]=>
  float(NAN)
  [1]=>
  float(-0)
  [2]=>
  float(INF)
  [3]=>
  float(1.5E+300)
}
int(4)
array(1) {
  [0]=>
  int(4)
}
float(46500)
int(0)
