--TEST--
numpower spike: the fiber observers fire on every switch and on every fiber destruction (S18)
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#fiber-observer
References: none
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

function check_fiber_observer(): void
{
    echo "--- fiber A: start, suspend, resume, suspend, resume, return\n";
    $delta = fiber_delta(function () {
        $a = new Fiber(function (): int {
            $x = Fiber::suspend(1);
            $y = Fiber::suspend($x + 1);
            return $y + 1;
        });
        $a->start();
        $a->resume(10);
        $a->resume(20);
        echo '  result ', $a->getReturn(), "\n";
    });
    echo '  [switches, to main, destroys] = ', json_encode($delta), "\n";

    echo "--- fiber B: start, suspend, then unset while suspended\n";
    $delta = fiber_delta(function () {
        $b = new Fiber(function (): void {
            Fiber::suspend(1);
            echo "  never reached\n";
        });
        $b->start();
        unset($b);
    });
    echo '  [switches, to main, destroys] = ', json_encode($delta), ' switches = 2 x to main: ',
        var_export($delta[0] === 2 * $delta[1], true), "\n";

    echo "--- fiber C: never started, then dropped\n";
    $delta = fiber_delta(function () {
        $c = new Fiber(function (): void {
        });
        unset($c);
    });
    echo '  [switches, to main, destroys] = ', json_encode($delta), "\n";

    echo "--- fiber D: a fiber that throws\n";
    $delta = fiber_delta(function () {
        $d = new Fiber(function (): void {
            Fiber::suspend(1);
            throw new RuntimeException('from the fiber');
        });
        $d->start();
        try {
            $d->resume();
        } catch (RuntimeException $e) {
            echo '  caught ', $e->getMessage(), "\n";
        }
    });
    echo '  [switches, to main, destroys] = ', json_encode($delta), "\n";

    // Repeated so that the tracing JIT compiles the loop: every round is one fiber like A (6 switches, 3 into
    // the main context, 1 destroy) and one fiber like B (4, 2 and 1).
    $total = fiber_delta(function () {
        for ($i = 0; $i < 250; $i++) {
            $f = new Fiber(function () use ($i): int {
                $x = Fiber::suspend($i);
                Fiber::suspend($x);
                return $x;
            });
            $f->start();
            $f->resume($i);
            $f->resume($i);
            $g = new Fiber(function (): void {
                Fiber::suspend(1);
            });
            $g->start();
            unset($g);
        }
    });
    echo '250 rounds: ', json_encode($total), ' expected ', json_encode([250 * 10, 250 * 5, 250 * 2]), "\n";
}

check_fiber_observer();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- fiber A: start, suspend, resume, suspend, resume, return
  result 21
  [switches, to main, destroys] = [6,3,1]
--- fiber B: start, suspend, then unset while suspended
  [switches, to main, destroys] = [4,2,1] switches = 2 x to main: true
--- fiber C: never started, then dropped
  [switches, to main, destroys] = [0,0,0]
--- fiber D: a fiber that throws
  caught from the fiber
  [switches, to main, destroys] = [4,2,1]
250 rounds: [2500,1250,500] expected [2500,1250,500]
int(0)
