<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * An expression over four lines. Run with numpower.spike_warn=1: after writing each result the spike raises
 * zend_error_at(E_WARNING, <executing file>, <line of the executing opline>, "spike producer warning").
 * A user error handler records the line it receives, the line of the frame as the engine reports it
 * (the call site of the handler in debug_backtrace(), which is what zend_get_executed_lineno() reads),
 * and the probe records give the line of the opline that the handler saw. Open check S16.
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

sp_probe_ready('multiline');

/** The line of the first operand of the expression below (the source lines are this one and the next three). */
const ML_FIRST_LINE = __LINE__ + 5;

function multiline_fn(NDArray $a, NDArray $b, NDArray $c, NDArray $d): NDArray
{
    // a is on line ML_FIRST_LINE, b on the next, c on the one after, d on the last.
    return $a
        + $b
        * $c
        - $d;
}

/** @var list<array<string, mixed>> $events what the error handler saw during the run in progress */
$events = [];
set_error_handler(static function (int $no, string $str, string $file, int $line) use (&$events): bool {
    $frame = debug_backtrace(DEBUG_BACKTRACE_IGNORE_ARGS, 1);
    $events[] = [
        'errno' => $no,
        'errstr' => $str,
        'errline' => $line,
        'frame_line' => $frame[0]['line'] ?? null,
    ];
    return true;
});

foreach ([1, 8192] as $n) {
    $a = sp_array($n, 1.5);
    $b = sp_array($n, 0.25);
    $c = sp_array($n, 2.0);
    $d = sp_array($n, 4.0);
    $firstEvents = [];
    $lastEvents = [];
    $first = [];
    $last = [];
    for ($i = 0; $i < SP_ITER; $i++) {
        $events = [];
        \NumPower\Spike\probeReset();
        $r = multiline_fn($a, $b, $c, $d);
        $last = \NumPower\Spike\probeLog();
        $lastEvents = $events;
        if ($i === 0) {
            $first = $last;
            $firstEvents = $events;
        }
    }
    sp_emit("multiline:$n:cold", $first);
    sp_emit("multiline:$n:hot", $last);
    sp_data("multiline:events:$n", ['source_first_line' => ML_FIRST_LINE, 'cold' => $firstEvents, 'hot' => $lastEvents]);
}
restore_error_handler();
unset($a, $b, $c, $d, $r, $first, $last);

sp_finish();
