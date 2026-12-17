<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#elision-predicate
 * References: none
 */

/*
 * The move experiment under load: 100,000 iterations of the 8-operation chain, in a function and in the main
 * script, with numpower.spike_move=1 (the runner also runs it with 0 to get the reference). Prints the
 * counters, a checksum of everything the loop computed, and the live-object count. A result with the move on
 * must be bit-identical to the one with it off, with no leak and no sanitizer report (open check S7).
 *
 * Run it under the tracing JIT with all four hot counters at 1, on a debug PHP and on an ASan PHP.
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

if (!extension_loaded('numpower')) {
    sp_skip('numpower is not loaded');
}

/** The iterations of each loop; the first argument of the script overrides it. */
const MOVE_ITERATIONS = 100000;

/** Elements per array: more than the embedded payload holds, so that the arrays own a heap buffer. */
const MOVE_ELEMENTS = 64;

function move_chain(NDArray $a, NDArray $b): NDArray
{
    return (((((((($a + $b) * $a) - $b) * 0.5) + $a) * $b) - 1.0) * $a);
}

/** The bits of a float, as hex. */
function move_bits(float $value): string
{
    return bin2hex(pack('d', $value));
}

/** The bits of all elements of an array, hashed. */
function move_digest(NDArray $a): string
{
    return md5(pack('d*', ...$a->toArray()));
}

function move_inputs(): array
{
    $a = [];
    $b = [];
    for ($i = 0; $i < MOVE_ELEMENTS; $i++) {
        $a[] = 1.0 + $i / 64;
        $b[] = 0.25 + $i / 128;
    }
    return [new NDArray($a), new NDArray($b)];
}

function move_loop_in_function(int $iterations): array
{
    [$a, $b] = move_inputs();
    $sum = 0.0;
    $r = $a;
    for ($i = 0; $i < $iterations; $i++) {
        $r = move_chain($a, $b);
        $sum += $r[0] + $r[MOVE_ELEMENTS - 1];
    }
    return ['sum' => move_bits($sum), 'digest' => move_digest($r)];
}

$iterations = isset($argv[1]) ? (int) $argv[1] : MOVE_ITERATIONS;

$inFunction = move_loop_in_function($iterations);

[$a, $b] = move_inputs();
$sum = 0.0;
$r = $a;
for ($i = 0; $i < $iterations; $i++) {
    $r = (((((((($a + $b) * $a) - $b) * 0.5) + $a) * $b) - 1.0) * $a);
    $sum += $r[0] + $r[MOVE_ELEMENTS - 1];
}
$inMain = ['sum' => move_bits($sum), 'digest' => move_digest($r)];
unset($a, $b, $r);

sp_data('env', [
    'php_version' => PHP_VERSION,
    'iterations' => $iterations,
    'spike_move' => (int) ini_get('numpower.spike_move'),
    'jit' => function_exists('opcache_get_status') ? (@opcache_get_status(false)['jit']['on'] ?? false) : false,
]);
sp_data('checksum', ['function' => $inFunction, 'main' => $inMain]);
sp_finish();
