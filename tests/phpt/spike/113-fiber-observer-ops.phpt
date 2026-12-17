--TEST--
numpower spike: operators inside a fiber, also with a suspension inside an operand (S18, part 3)
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#fiber-observer
References: none
--SKIPIF--
<?php
if (!extension_loaded('numpower')) {
    die('skip numpower is not loaded');
}
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

/** Counter changes around $fn: [switches, switches into the main context, destroys]. */
function fiber_delta(callable $fn): array
{
    $before = spike_t_fibers();
    $fn();
    return spike_t_diff(spike_t_fibers(), $before);
}

function check_fiber_operators(): void
{
    $a = new NDArray([1, 2, 3]);
    $b = new NDArray([10, 20, 30]);

    echo "--- an operator inside a fiber\n";
    $out = null;
    $delta = fiber_delta(function () use ($a, $b, &$out) {
        $f = new Fiber(function () use ($a, $b): NDArray {
            $sum = $a + $b;
            Fiber::suspend($sum->toArray());
            return $sum * 2;
        });
        echo '  suspended with ', json_encode($f->start()), "\n";
        $f->resume();
        $out = $f->getReturn();
    });
    echo '  result ', json_encode($out->toArray()), ' ', json_encode($delta), "\n";

    echo "--- a suspension inside an operand\n";
    $delta = fiber_delta(function () use ($a, $b) {
        $f = new Fiber(function () use ($a): array {
            $first = $a + Fiber::suspend('first');
            $second = Fiber::suspend('second') + $a;
            $third = $a * Fiber::suspend('third');
            return [$first->toArray(), $second->toArray(), $third->toArray()];
        });
        echo '  ', $f->start(), ' ', $f->resume(new NDArray([10, 20, 30])), ' ', $f->resume(100), ' ';
        $f->resume(2);
        echo json_encode($f->getReturn()), "\n";
    });
    echo '  ', json_encode($delta), "\n";

    echo "--- a compound assignment whose right side suspends\n";
    $delta = fiber_delta(function () {
        $f = new Fiber(function (): array {
            $acc = new NDArray([1, 1, 1]);
            $acc += Fiber::suspend('step');
            return $acc->toArray();
        });
        $f->start();
        $f->resume(new NDArray([1, 2, 3]));
        echo '  ', json_encode($f->getReturn()), "\n";
    });
    echo '  ', json_encode($delta), "\n";

    echo "--- a fiber destroyed while it is suspended inside an operand\n";
    $before = \NumPower\Debug\liveObjects();
    $delta = fiber_delta(function () use ($a) {
        $g = new Fiber(function () use ($a): void {
            $local = new NDArray([5, 6, 7]);
            $x = $local + Fiber::suspend('waiting');
            echo "  never reached\n";
        });
        echo '  ', $g->start(), "\n";
        unset($g);
    });
    echo '  ', json_encode($delta), ' live objects change: ', \NumPower\Debug\liveObjects() - $before, "\n";

    echo "--- an exception thrown into a fiber that is suspended inside an operand\n";
    $delta = fiber_delta(function () use ($a) {
        $h = new Fiber(function () use ($a): string {
            try {
                $r = $a + Fiber::suspend('waiting');
            } catch (RuntimeException $e) {
                return 'caught ' . $e->getMessage();
            }
            return 'not caught';
        });
        $h->start();
        $h->throw(new RuntimeException('boom'));
        echo '  ', $h->getReturn(), "\n";
    });
    echo '  ', json_encode($delta), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $sum = 0.0;
    for ($i = 0; $i < 250; $i++) {
        $f = new Fiber(function () use ($a): float {
            $r = $a + Fiber::suspend(0);
            return $r[2];
        });
        $f->start();
        $f->resume(new NDArray([$i, $i, $i]));
        $sum += $f->getReturn();
    }
    var_dump($sum);
}

check_fiber_operators();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- an operator inside a fiber
  suspended with [11,22,33]
  result [22,44,66] [4,2,1]
--- a suspension inside an operand
  first second third [[11,22,33],[101,102,103],[2,4,6]]
  [8,4,1]
--- a compound assignment whose right side suspends
  [2,3,4]
  [4,2,1]
--- a fiber destroyed while it is suspended inside an operand
  waiting
  [4,2,1] live objects change: 0
--- an exception thrown into a fiber that is suspended inside an operand
  caught boom
  [4,2,1]
float(31875)
int(0)
