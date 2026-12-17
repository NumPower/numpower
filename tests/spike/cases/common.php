<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * Helpers shared by the probe cases (spike, removed when the binding lands). A case calls
 * sp_probe_ready(), runs its statements under sp_series() (or its own loop at the top level), and ends
 * with sp_finish().
 *
 * What a case prints is read by tests/spike/run_probe.php. Output is made of sections:
 *
 *     ===PROBE <label>===
 *     <one line of JSON: the list that NumPower\Spike\probeLog() returned>
 *     ===END===
 *
 *     ===DATA <label>===
 *     <one line of JSON: any value the case wants to report>
 *     ===END===
 *
 * or, for a case that cannot run in this environment, the single line "===SKIP <reason>===".
 *
 * Every function name starts with sp_ so that it cannot clash with the code of a case.
 */

declare(strict_types=1);

use NumPower\NDArray;

/** How many times sp_series() runs the statement: enough for the tracing JIT to compile it with hot counters at 1. */
const SP_ITER = 40;

/** One line of JSON. */
function sp_json(mixed $value): string
{
    $text = json_encode($value, JSON_UNESCAPED_SLASHES | JSON_INVALID_UTF8_SUBSTITUTE | JSON_PARTIAL_OUTPUT_ON_ERROR);
    return $text === false ? 'null' : $text;
}

/** Print a probe log section. */
function sp_emit(string $label, array $records): void
{
    echo "===PROBE $label===\n", sp_json($records), "\n===END===\n";
}

/** Print a data section. */
function sp_data(string $label, mixed $value): void
{
    echo "===DATA $label===\n", sp_json($value), "\n===END===\n";
}

/** Stop this case with a SKIP line. */
function sp_skip(string $reason): never
{
    echo "===SKIP $reason===\n";
    exit(0);
}

/** Check the environment and describe it (data section "env"). Call it first. */
function sp_probe_ready(string $case): void
{
    if (!extension_loaded('numpower')) {
        sp_skip('numpower is not loaded');
    }
    if ((int) ini_get('numpower.spike_probe') !== 1) {
        sp_skip('numpower.spike_probe is not 1');
    }
    $jit = null;
    if (function_exists('opcache_get_status')) {
        $status = @opcache_get_status(false);
        if (is_array($status)) {
            $jit = $status['jit'] ?? ['on' => false];
        }
    }
    sp_data('env', [
        'case' => $case,
        'php_version' => PHP_VERSION,
        'zts' => (bool) PHP_ZTS,
        'sapi' => PHP_SAPI,
        'opcache' => $jit !== null,
        'jit' => $jit,
        'opcache_jit_ini' => ini_get('opcache.jit'),
        'engine' => \NumPower\Spike\engineInfo(),
        'xdebug' => extension_loaded('xdebug'),
        'pcov' => extension_loaded('pcov'),
    ]);
}

/** A one-dimensional array of $n elements, each $value. */
function sp_array(int $n, float $value): NDArray
{
    return new NDArray(array_fill(0, $n, $value));
}

/**
 * Run $fn(...$args) SP_ITER times. Before each run the probe is reset and after it the log is taken. The log of
 * the first run (cold: the code is not compiled yet) and of the last one (hot) are printed.
 */
function sp_series(string $label, callable $fn, array $args = []): void
{
    $first = [];
    $last = [];
    for ($i = 0; $i < SP_ITER; $i++) {
        \NumPower\Spike\probeReset();
        $fn(...$args);
        $last = \NumPower\Spike\probeLog();
        if ($i === 0) {
            $first = $last;
        }
    }
    sp_emit($label . ':cold', $first);
    sp_emit($label . ':hot', $last);
}

/** The last output of a case: the counters and the live-object count. */
function sp_finish(): void
{
    gc_collect_cycles();
    sp_data('counters', \NumPower\Spike\counters());
    sp_data('live', \NumPower\Debug\liveObjects());
}
