--TEST--
numpower spike: the spike allocator uses the fallible allocator; heap arrays take one block, embedded arrays none
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#version-gates
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

function check_femalloc(): void
{
    $found = \NumPower\Spike\engineInfo()['femalloc'] !== null;
    $start = \NumPower\Spike\counters();
    echo 'counters at the start: ', json_encode([$start['alloc_live_blocks'], $start['alloc_live_bytes']]), "\n";

    // Embedded arrays (8 elements or fewer) take no block from the allocator.
    $before = \NumPower\Spike\counters();
    $small = [new NDArray([]), new NDArray([1]), new NDArray(range(1, 8))];
    $after = \NumPower\Spike\counters();
    echo 'embedded: total=', $after['alloc_total'] - $before['alloc_total'],
        ' fallible=', $after['alloc_fallible'] - $before['alloc_fallible'],
        ' live=', $after['alloc_live_blocks'] - $before['alloc_live_blocks'], "\n";

    // Every heap array takes exactly one block of 8 bytes per element.
    $before = \NumPower\Spike\counters();
    $big = [new NDArray(range(1, 9)), new NDArray(range(1, 64)), new NDArray(range(1, 1000))];
    $after = \NumPower\Spike\counters();
    echo 'heap: total=', $after['alloc_total'] - $before['alloc_total'],
        ' live=', $after['alloc_live_blocks'] - $before['alloc_live_blocks'],
        ' bytes=', $after['alloc_live_bytes'] - $before['alloc_live_bytes'], "\n";

    // Every one of those blocks came from the fallible allocator, which every supported PHP exports.
    $fallible = $after['alloc_fallible'] - $before['alloc_fallible'];
    $total = $after['alloc_total'] - $before['alloc_total'];
    var_dump($found && $fallible === $total);

    // The blocks go back when the arrays die.
    unset($small, $big);
    $end = \NumPower\Spike\counters();
    echo 'after release: live=', $end['alloc_live_blocks'] - $start['alloc_live_blocks'],
        ' bytes=', $end['alloc_live_bytes'] - $start['alloc_live_bytes'], "\n";

    // A construction that is refused takes nothing from the allocator.
    $before = \NumPower\Spike\counters();
    echo spike_t_throws(fn() => new NDArray(array_merge(range(1, 50), ['x']))), "\n";
    $after = \NumPower\Spike\counters();
    echo 'refused: total=', $after['alloc_total'] - $before['alloc_total'], ' live=', $after['alloc_live_blocks'] - $before['alloc_live_blocks'], "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $before = \NumPower\Spike\counters();
    $sum = 0.0;
    for ($i = 0; $i < 300; $i++) {
        $x = new NDArray(range(1, 20));
        $y = clone $x;
        $z = new NDArray([1, 2]);
        $sum += $x[19] + $y[0] + $z[1];
    }
    $after = \NumPower\Spike\counters();
    unset($x, $y, $z);
    $end = \NumPower\Spike\counters();
    echo 'loop: total=', $after['alloc_total'] - $before['alloc_total'],
        ' fallible-equals-total=', var_export($found && $after['alloc_fallible'] - $before['alloc_fallible'] === $after['alloc_total'] - $before['alloc_total'], true),
        ' live after=', $end['alloc_live_blocks'] - $start['alloc_live_blocks'], "\n";
    var_dump($sum);
}

check_femalloc();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
counters at the start: [0,0]
embedded: total=0 fallible=0 live=0
heap: total=3 live=3 bytes=8584
bool(true)
after release: live=0 bytes=0
TypeError: NumPower\NDArray::__construct(): element at index 50 must be int|float, string given
refused: total=0 live=0
loop: total=600 fallible-equals-total=true live after=0
float(6900)
int(0)
