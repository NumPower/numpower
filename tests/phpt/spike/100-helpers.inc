<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#handler-contract
 * References: none
 */

/*
 * Helpers shared by the spike phpt files of tests/phpt/spike (spike, removed when the binding lands).
 * Every function name starts with spike_t_ so that it cannot clash with the helpers of other files.
 */

/** Run $fn; return "Class: message" of the exception it throws, or "no exception". */
function spike_t_throws(callable $fn): string
{
    try {
        $fn();
    } catch (\Throwable $e) {
        return get_class($e) . ': ' . $e->getMessage();
    }
    return 'no exception';
}

/** Allocation counters of the spike allocator: total blocks handed out, blocks and bytes alive. */
function spike_t_alloc(): array
{
    $c = \NumPower\Spike\counters();
    return [
        'total' => $c['alloc_total'],
        'live' => $c['alloc_live_blocks'],
        'bytes' => $c['alloc_live_bytes'],
    ];
}

/** The three fiber counters, as a list: switches, switches into the main context, destroys. */
function spike_t_fibers(): array
{
    $c = \NumPower\Spike\counters();
    return [$c['fiber_switches'], $c['fiber_switches_to_main'], $c['fiber_destroys']];
}

/** Element-wise difference of two lists of the same length. */
function spike_t_diff(array $after, array $before): array
{
    $out = [];
    foreach ($after as $k => $v) {
        $out[$k] = $v - $before[$k];
    }
    return $out;
}
