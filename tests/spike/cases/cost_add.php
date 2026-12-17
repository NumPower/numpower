<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * One timed run of the predicate cost measurement (open check S8). It is not a probe case: tests/spike/run_probe.php
 * starts it once per setting of numpower.spike_predicate_reps and takes the minimum of several runs.
 *
 *   php cost_add.php <variant> <iterations>
 *
 * Variants (every one on 1-element arrays):
 *   add     $c = $a + $b;               the statement that docs/spec/binding.md#fusion-probe specifies
 *   chain   $c = ($a + $b) * $b;        two operations, the first one passes every rule of the fusion predicate
 *   assign  $a += $b;                   an ASSIGN_OP, which the fusion predicate refuses at rule 2
 *
 * Prints one line of JSON: nanoseconds per statement, spike allocations per statement, change of
 * memory_get_usage() per statement, and the predicate evaluations per statement.
 */

declare(strict_types=1);

use NumPower\NDArray;

if (!extension_loaded('numpower')) {
    echo json_encode(['error' => 'numpower is not loaded']), "\n";
    exit(1);
}

function cost_add(NDArray $a, NDArray $b, int $n): void
{
    for ($i = 0; $i < $n; $i++) {
        $c = $a + $b;
    }
}

function cost_chain(NDArray $a, NDArray $b, int $n): void
{
    for ($i = 0; $i < $n; $i++) {
        $c = ($a + $b) * $b;
    }
}

function cost_assign(NDArray $a, NDArray $b, int $n): void
{
    for ($i = 0; $i < $n; $i++) {
        $a += $b;
    }
}

$variant = $argv[1] ?? 'add';
$iterations = (int) ($argv[2] ?? 2000000);
$fn = ['add' => 'cost_add', 'chain' => 'cost_chain', 'assign' => 'cost_assign'][$variant] ?? null;
if ($fn === null || $iterations < 1) {
    fwrite(STDERR, "usage: php cost_add.php <add|chain|assign> <iterations>\n");
    exit(2);
}

$a = new NDArray([1.5]);
$b = new NDArray([1.0e-9]);

// Warm-up: the code is compiled and the allocator caches are filled before anything is measured.
$fn($a, $b, 200000);

$before = \NumPower\Spike\counters();
$memory = memory_get_usage();
$t0 = hrtime(true);
$fn($a, $b, $iterations);
$t1 = hrtime(true);
$memory = memory_get_usage() - $memory;
$after = \NumPower\Spike\counters();

echo json_encode([
    'variant' => $variant,
    'iterations' => $iterations,
    'ns_per_op' => ($t1 - $t0) / $iterations,
    'alloc_per_op' => ($after['alloc_total'] - $before['alloc_total']) / $iterations,
    'memory_delta_per_op' => $memory / $iterations,
    'evals_per_op' => ($after['predicate_evals'] - $before['predicate_evals']) / $iterations,
    'reps' => (int) ini_get('numpower.spike_predicate_reps'),
]), "\n";
