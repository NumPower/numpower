--TEST--
numpower spike: the move experiment gives bit-identical results, and moves buffers when the engine allows it
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#elision-predicate
References: none
--SKIPIF--
<?php
if (!extension_loaded('numpower')) {
    die('skip numpower is not loaded');
}
--INI--
numpower.spike_move=1
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

/** Elements per array: more than the embedded payload holds, so that every result owns a heap buffer. */
const ELEMENTS = 64;

/** The 8-operation chain in one expression: every result is consumed by the next operation. */
function chain_fused(NDArray $a, NDArray $b): NDArray
{
    return (((((((($a + $b) * $a) - $b) * 0.5) + $a) * $b) - 1.0) * $a);
}

/** The same chain statement by statement: a named variable sits between the operations, nothing is moved. */
function chain_split(NDArray $a, NDArray $b): NDArray
{
    $t = $a + $b;
    $t = $t * $a;
    $t = $t - $b;
    $t = $t * 0.5;
    $t = $t + $a;
    $t = $t * $b;
    $t = $t - 1.0;
    return $t * $a;
}

/** The same chain on plain floats: the reference. */
function chain_reference(array $a, array $b): array
{
    $out = [];
    foreach ($a as $i => $x) {
        $y = $b[$i];
        $out[] = (((((((($x + $y) * $x) - $y) * 0.5) + $x) * $y) - 1.0) * $x);
    }
    return $out;
}

/** The elements as the bytes of their doubles. */
function bits(array $values): string
{
    return bin2hex(pack('d*', ...$values));
}

/** True when opcache is on and its JIT is off: the engine keeps every temporary in its own slot. */
function opcache_without_jit(): bool
{
    if (!function_exists('opcache_get_status')) {
        return false;
    }
    $status = @opcache_get_status(false);
    return is_array($status) && !($status['jit']['on'] ?? false);
}

function check_move(): void
{
    $xs = [];
    $ys = [];
    for ($i = 0; $i < ELEMENTS; $i++) {
        $xs[] = 1.0 + $i / 64;
        $ys[] = 0.25 + $i / 128;
    }
    $a = new NDArray($xs);
    $b = new NDArray($ys);
    $reference = bits(chain_reference($xs, $ys));

    echo "--- one run\n";
    $fused = chain_fused($a, $b);
    $split = chain_split($a, $b);
    echo 'fused equals the reference: ', var_export(bits($fused->toArray()) === $reference, true), "\n";
    echo 'split equals the reference: ', var_export(bits($split->toArray()) === $reference, true), "\n";
    echo 'inputs untouched: ', var_export(bits($a->toArray()) === bits($xs) && bits($b->toArray()) === bits($ys), true), "\n";

    echo "--- hot\n";
    $before = \NumPower\Spike\counters();
    $blocks = $before['alloc_live_blocks'];
    $same = true;
    for ($i = 0; $i < 400; $i++) {
        $fused = chain_fused($a, $b);
        $same = $same && bits($fused->toArray()) === $reference;
    }
    $after = \NumPower\Spike\counters();
    echo 'all fused runs equal the reference: ', var_export($same, true), "\n";
    $created = $after['shells_created'] - $before['shells_created'];
    $moved = $after['shells_moved'] - $before['shells_moved'];
    echo 'a result is never moved twice: ', var_export($moved <= $created, true), "\n";
    echo 'moved when opcache is on and the JIT is off: ', var_export(!opcache_without_jit() || $moved > 0, true), "\n";
    echo 'no buffer leaked or freed twice: ', var_export($after['alloc_live_blocks'] === $blocks, true), "\n";
}

check_move();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- one run
fused equals the reference: true
split equals the reference: true
inputs untouched: true
--- hot
all fused runs equal the reference: true
a result is never moved twice: true
moved when opcache is on and the JIT is off: true
no buffer leaked or freed twice: true
int(0)
