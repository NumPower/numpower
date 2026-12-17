--TEST--
numpower spike: foreach by value, by reference refused, nested loops, an iterator that outlives its array
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#handler-contract
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

function pairs(iterable $it): string
{
    $out = [];
    foreach ($it as $k => $v) {
        $out[] = $k . '=>' . var_export($v, true);
    }
    return implode(' ', $out);
}

function relay(NDArray $a): Generator
{
    yield from $a;
}

function check_iterate(): void
{
    $a = new NDArray([10, 20, 30]);
    $e = new NDArray([]);
    $h = new NDArray(range(1, 40));

    echo "--- by value\n";
    echo pairs($a), "\n";
    echo '[', pairs($e), "]\n";
    echo count(iterator_to_array($h)), ' ', array_sum(iterator_to_array($h)), "\n";
    $values = [];
    foreach ($a as $v) {
        $values[] = $v;
    }
    echo json_encode($values), "\n";

    echo "--- by reference is refused\n";
    echo spike_t_throws(function () use ($a) {
        foreach ($a as &$v) {
            echo "never\n";
        }
    }), "\n";
    echo spike_t_throws(function () use ($a) {
        foreach ($a as $k => &$v) {
            echo "never\n";
        }
    }), "\n";

    echo "--- nested loops\n";
    $grid = [];
    foreach ($a as $i => $x) {
        foreach ($a as $j => $y) {
            $grid[] = $x * $y;
        }
    }
    echo json_encode($grid), "\n";

    echo "--- stopping early and a second loop\n";
    foreach ($a as $v) {
        if ($v > 10) {
            break;
        }
    }
    echo pairs($a), "\n";

    echo "--- writes are visible to a running loop\n";
    $w = new NDArray([1, 2, 3]);
    $seen = [];
    foreach ($w as $k => $v) {
        $seen[] = $v;
        if ($k === 0) {
            $w[2] = 30;
        }
    }
    echo json_encode($seen), "\n";

    echo "--- getIterator and an iterator that outlives its array\n";
    $it = $a->getIterator();
    echo get_class($it), "\n";
    unset($a);
    echo pairs($it), "\n";
    echo var_export($it->valid(), true), ' ', var_export($it->current(), true), "\n";
    $it->rewind();
    echo var_export($it->valid(), true), ' ', var_export($it->key(), true), ' ', var_export($it->current(), true), "\n";
    $it->next();
    $it->next();
    echo var_export($it->key(), true), ' ', var_export($it->current(), true), "\n";
    $it->next();
    echo var_export($it->valid(), true), "\n";
    unset($it);
    // An iterator over a temporary array keeps it alive.
    $tmp = (new NDArray([7, 8, 9]))->getIterator();
    echo pairs($tmp), "\n";

    echo "--- two iterators over one array, a generator, iterator functions\n";
    $p = new NDArray([1, 2, 3]);
    $first = $p->getIterator();
    $second = $p->getIterator();
    $first->rewind();
    $second->rewind();
    $first->next();
    echo $first->key(), $second->key(), ' ', $first->current(), $second->current(), "\n";
    echo json_encode(iterator_to_array(relay($p))), ' ', iterator_count($p), "\n";
    echo json_encode(iterator_to_array($p, false)), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $sum = 0.0;
    for ($i = 0; $i < 300; $i++) {
        foreach ($p as $k => $v) {
            $sum += $v * $k;
        }
        foreach ($h as $v) {
            $sum += $v;
        }
        $sum += iterator_count($e);
    }
    var_dump($sum);
}

check_iterate();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- by value
0=>10.0 1=>20.0 2=>30.0
[]
40 820
[10,20,30]
--- by reference is refused
Error: NDArray cannot be iterated by reference
Error: NDArray cannot be iterated by reference
--- nested loops
[100,200,300,200,400,600,300,600,900]
--- stopping early and a second loop
0=>10.0 1=>20.0 2=>30.0
--- writes are visible to a running loop
[1,2,30]
--- getIterator and an iterator that outlives its array
InternalIterator
0=>10.0 1=>20.0 2=>30.0
false NULL
true 0 10.0
2 30.0
false
0=>7.0 1=>8.0 2=>9.0
--- two iterators over one array, a generator, iterator functions
10 21
[1,2,3] 3
[1,2,3]
float(248400)
int(0)
