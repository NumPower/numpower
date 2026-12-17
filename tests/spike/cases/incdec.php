<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * The opline that do_operation sees for ++ and -- on a variable, an array element, an untyped property, a
 * typed property and a static property: every one of the twelve increment and decrement opcodes of
 * docs/spec/binding.md#do-operation (step 3). NDArray refuses ++ and -- with a \TypeError, so every statement
 * is in a try block; the probe hook runs before the refusal. Open check S1.
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

sp_probe_ready('incdec');

final class IncDecSlot
{
    public $plain;
    public NDArray $typed;
    public static $splain;
    public static ?NDArray $stype = null;
}

/*
 * One statement per function, so that every opcode has its own compiled code. Each function returns the class of
 * the exception it caught, or "none".
 */

function incdec_cv_pre_inc(NDArray $a): string
{
    try {
        ++$a;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_cv_post_inc(NDArray $a): string
{
    try {
        $x = $a++;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_cv_pre_dec(NDArray $a): string
{
    try {
        --$a;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_cv_post_dec(NDArray $a): string
{
    try {
        $x = $a--;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_dim_post_inc(NDArray $a): string
{
    try {
        $list = [$a];
        $list[0]++;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_obj_pre_inc(IncDecSlot $o): string
{
    try {
        ++$o->plain;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_obj_post_inc(IncDecSlot $o): string
{
    try {
        $x = $o->plain++;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_obj_pre_dec(IncDecSlot $o): string
{
    try {
        --$o->plain;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_obj_post_dec(IncDecSlot $o): string
{
    try {
        $x = $o->plain--;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_typed_obj_pre_dec(IncDecSlot $o): string
{
    try {
        --$o->typed;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_static_pre_inc(): string
{
    try {
        ++IncDecSlot::$splain;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_static_post_inc(): string
{
    try {
        $x = IncDecSlot::$splain++;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_static_pre_dec(): string
{
    try {
        --IncDecSlot::$splain;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_static_post_dec(): string
{
    try {
        $x = IncDecSlot::$splain--;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

function incdec_typed_static_pre_inc(): string
{
    try {
        ++IncDecSlot::$stype;
    } catch (\Throwable $e) {
        return get_class($e);
    }
    return 'none';
}

foreach ([1, 8192] as $n) {
    $a = sp_array($n, 1.5);
    $o = new IncDecSlot();
    $o->plain = sp_array($n, 1.5);
    $o->typed = sp_array($n, 1.5);
    IncDecSlot::$splain = sp_array($n, 1.5);
    IncDecSlot::$stype = sp_array($n, 1.5);

    $outcomes = [];
    foreach ([
        'cv_pre_inc' => ['incdec_cv_pre_inc', [$a]],
        'cv_post_inc' => ['incdec_cv_post_inc', [$a]],
        'cv_pre_dec' => ['incdec_cv_pre_dec', [$a]],
        'cv_post_dec' => ['incdec_cv_post_dec', [$a]],
        'dim_post_inc' => ['incdec_dim_post_inc', [$a]],
        'obj_pre_inc' => ['incdec_obj_pre_inc', [$o]],
        'obj_post_inc' => ['incdec_obj_post_inc', [$o]],
        'obj_pre_dec' => ['incdec_obj_pre_dec', [$o]],
        'obj_post_dec' => ['incdec_obj_post_dec', [$o]],
        'typed_obj_pre_dec' => ['incdec_typed_obj_pre_dec', [$o]],
        'static_pre_inc' => ['incdec_static_pre_inc', []],
        'static_post_inc' => ['incdec_static_post_inc', []],
        'static_pre_dec' => ['incdec_static_pre_dec', []],
        'static_post_dec' => ['incdec_static_post_dec', []],
        'typed_static_pre_inc' => ['incdec_typed_static_pre_inc', []],
    ] as $name => [$fn, $args]) {
        $outcome = 'none';
        $first = [];
        $last = [];
        for ($i = 0; $i < SP_ITER; $i++) {
            \NumPower\Spike\probeReset();
            $outcome = $fn(...$args);
            $last = \NumPower\Spike\probeLog();
            if ($i === 0) {
                $first = $last;
            }
        }
        sp_emit("incdec:$name:$n:cold", $first);
        sp_emit("incdec:$name:$n:hot", $last);
        $outcomes[$name] = $outcome;
    }
    sp_data("incdec:outcomes:$n", $outcomes);
}
IncDecSlot::$splain = null;
IncDecSlot::$stype = null;
unset($a, $o, $first, $last);

sp_finish();
