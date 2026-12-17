--TEST--
numpower spike: the probe log has the expected keys on a two-operation chain, the ring drops and counts
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#fusion-probe
References: none
--SKIPIF--
<?php
if (!extension_loaded('numpower')) {
    die('skip numpower is not loaded');
}
--INI--
numpower.spike_probe=1
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;
use function NumPower\Spike\counters;
use function NumPower\Spike\probeLog;
use function NumPower\Spike\probeReset;
use function NumPower\Spike\userHandlers;

/** The keys of one record, in the order of docs/spec/binding.md#fusion-probe. */
const PROBE_KEYS = [
    'op', 'frame_user', 'file', 'func',
    'ex_opcode', 'ex_extended_value', 'ex_lineno', 'ex_op1_type', 'ex_op2_type', 'ex_result_type',
    'opline_current', 'op1_is_slot', 'op2_is_slot', 'result_is_slot', 'swapped',
    'next_opcode', 'next_extended_value', 'next_op1_type', 'next_op1_var', 'next_op2_type', 'next_op2_var',
    'next_consumes', 'user_handler_cur', 'user_handler_next', 'sapi_phpdbg', 'fusion_pred', 'elision_pred',
    'op1_rc', 'op2_rc',
];

const PROBE_BOOLS = [
    'frame_user', 'opline_current', 'op1_is_slot', 'op2_is_slot', 'result_is_slot', 'swapped', 'next_consumes',
    'user_handler_cur', 'user_handler_next', 'sapi_phpdbg', 'fusion_pred', 'elision_pred',
];

/** A two-operation chain; returns the probe log of it. */
function probe_chain(): array
{
    $a = new NDArray([1.5, 2.5]);
    $b = new NDArray([0.5, 0.25]);
    probeReset();
    $r = ($a + $b) * $a;
    $log = probeLog();
    if ($r->toArray() !== [3.0, 6.875]) {
        echo "wrong result\n";
    }
    return $log;
}

/** Does every record carry the keys, in order, with the right types? */
function probe_shape_ok(array $log): bool
{
    foreach ($log as $record) {
        if (array_slice(array_keys($record), 0, count(PROBE_KEYS)) !== PROBE_KEYS) {
            return false;
        }
        foreach (PROBE_BOOLS as $key) {
            if (!is_bool($record[$key])) {
                return false;
            }
        }
        if (!is_string($record['op']) || !is_string($record['file']) || !is_string($record['func'])) {
            return false;
        }
        if ($record['frame_user'] && !is_string($record['ex_opcode'])) {
            return false;
        }
    }
    return true;
}

function check_probe(): void
{
    echo "--- a two-operation chain\n";
    $log = probe_chain();
    echo 'records: ', count($log), "\n";
    echo 'ops: ', implode(',', array_column($log, 'op')), "\n";
    echo 'shape ok: ', var_export(probe_shape_ok($log), true), "\n";
    echo 'user frame: ', var_export($log[0]['frame_user'] && $log[1]['frame_user'], true), "\n";
    echo 'func: ', $log[0]['func'], ' ', $log[1]['func'], "\n";
    echo 'file: ', basename($log[0]['file']), "\n";
    echo 'not phpdbg: ', var_export(!$log[0]['sapi_phpdbg'] && !$log[1]['sapi_phpdbg'], true), "\n";

    echo "--- the same chain, hot\n";
    $ok = true;
    for ($i = 0; $i < 300; $i++) {
        $log = probe_chain();
        $ok = $ok && count($log) === 2 && probe_shape_ok($log) && $log[0]['op'] === 'ADD' && $log[1]['op'] === 'MUL';
    }
    echo 'all runs ok: ', var_export($ok, true), "\n";

    echo "--- probeReset empties the log\n";
    probeReset();
    echo 'after reset: ', count(probeLog()), "\n";

    echo "--- a full ring drops records and counts them\n";
    $a = new NDArray([1.0]);
    $b = new NDArray([2.0]);
    probeReset();
    for ($i = 0; $i < 5000; $i++) {
        $c = $a + $b;
    }
    $c = counters();
    echo 'kept: ', count(probeLog()), ' dropped: ', $c['probe_dropped'], "\n";
    probeReset();
    echo 'dropped after reset: ', counters()['probe_dropped'], "\n";

    echo "--- the counters and the user handler table\n";
    $c = counters();
    foreach (['probe_dropped', 'predicate_evals', 'shells_created', 'shells_moved'] as $key) {
        echo $key, ': ', var_export(is_int($c[$key] ?? null), true), "\n";
    }
    $h = userHandlers();
    echo implode(' ', array_keys($h)), "\n";
    echo 'all bool: ', var_export(count(array_filter($h, 'is_bool')) === count($h), true), "\n";
}

check_probe();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- a two-operation chain
records: 2
ops: ADD,MUL
shape ok: true
user frame: true
func: probe_chain probe_chain
file: 301-probe-smoke.php
not phpdbg: true
--- the same chain, hot
all runs ok: true
--- probeReset empties the log
after reset: 0
--- a full ring drops records and counts them
kept: 4096 dropped: 904
dropped after reset: 0
--- the counters and the user handler table
probe_dropped: true
predicate_evals: true
shells_created: true
shells_moved: true
ADD SUB MUL DIV MOD POW SL SR BW_AND BW_OR BW_XOR BW_NOT ASSIGN_OP ASSIGN_DIM_OP ASSIGN_OBJ_OP ASSIGN_STATIC_PROP_OP
all bool: true
int(0)
