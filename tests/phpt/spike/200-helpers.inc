<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#do-operation
 * References: none
 */

/*
 * Helpers shared by the operator phpt files of tests/phpt/spike (spike, removed when the binding lands).
 * They come on top of 100-helpers.inc. Every function name starts with ops_t_ so that it cannot clash
 * with the helpers of other files. None of them keeps an exception: a caught exception holds its stack
 * trace, and the trace holds the arguments, which would keep arrays alive and disturb the leak counts.
 */

/** A value as one short word: an NDArray as its list, a float or an int as written, anything else by class. */
function ops_t_show(mixed $value): string
{
    if ($value instanceof \NumPower\NDArray) {
        return (string) $value;
    }
    if (is_object($value)) {
        return get_class($value);
    }
    return var_export($value, true);
}

/** Run $fn; describe the value it returns (ops_t_show), or the class of the exception it throws. */
function ops_t_run(callable $fn): string
{
    try {
        return ops_t_show($fn());
    } catch (\Throwable $e) {
        return get_class($e);
    }
}

/** Run $fn; "Class: message" of the exception it throws, or "no exception". */
function ops_t_msg(callable $fn): string
{
    try {
        $fn();
    } catch (\Throwable $e) {
        return get_class($e) . ': ' . $e->getMessage();
    }
    return 'no exception';
}

/** Run $fn; every exception it throws, outermost first, as "Class: message <- Class: message", or "no exception". */
function ops_t_chain(callable $fn): string
{
    try {
        $fn();
    } catch (\Throwable $e) {
        $parts = [];
        for ($x = $e; $x !== null; $x = $x->getPrevious()) {
            $parts[] = get_class($x) . ': ' . $x->getMessage();
        }
        return implode(' <- ', $parts);
    }
    return 'no exception';
}

/** Objects alive in this thread now. */
function ops_t_live(): int
{
    return \NumPower\Debug\liveObjects();
}

/** The change of the live-object count caused by $fn, which must not keep any object alive. */
function ops_t_leak(callable $fn): int
{
    $before = ops_t_live();
    $fn();
    return ops_t_live() - $before;
}
