<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * The compound assignments whose value is a product: $a += $b * $c (ASSIGN_OP with a CV), $a[0] += $b * $c
 * (ASSIGN_DIM_OP, the value in OP_DATA) and $o->p += $b * $c (ASSIGN_OBJ_OP). They run in place on the target.
 * Extra forms show which pointers the engine hands to do_operation when the target is not a plain variable: an
 * untyped property, a static property (ASSIGN_STATIC_PROP_OP) and a reference. Open checks S1 to S3 (the fusion
 * predicate accepts ASSIGN_OP on a CV only).
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

sp_probe_ready('assign_op');

final class AssignOpHolder
{
    public ?NDArray $p = null;
    public $plain = null;
    public static $shared = null;
}

function assign_op_cv(NDArray $a, NDArray $b, NDArray $c): void
{
    $a += $b * $c;
}

function assign_op_dim(array $list, NDArray $b, NDArray $c): void
{
    $list[0] += $b * $c;
}

function assign_op_prop(AssignOpHolder $o, NDArray $b, NDArray $c): void
{
    $o->p += $b * $c;
}

function assign_op_plain_prop(AssignOpHolder $o, NDArray $b, NDArray $c): void
{
    $o->plain += $b * $c;
}

function assign_op_static_prop(NDArray $b, NDArray $c): void
{
    AssignOpHolder::$shared += $b * $c;
}

function assign_op_ref(NDArray $a, NDArray $b, NDArray $c): void
{
    $r = &$a;
    $r += $b * $c;
}

foreach ([1, 8192] as $n) {
    $target = sp_array($n, 1.0);
    $b = sp_array($n, 0.5);
    $c = sp_array($n, 0.25);
    $holder = new AssignOpHolder();
    $holder->p = sp_array($n, 1.0);
    $holder->plain = sp_array($n, 1.0);
    AssignOpHolder::$shared = sp_array($n, 1.0);

    sp_series("assign_op:cv:$n", 'assign_op_cv', [$target, $b, $c]);
    sp_series("assign_op:dim:$n", 'assign_op_dim', [[sp_array($n, 1.0)], $b, $c]);
    sp_series("assign_op:prop:$n", 'assign_op_prop', [$holder, $b, $c]);
    sp_series("assign_op:plain_prop:$n", 'assign_op_plain_prop', [$holder, $b, $c]);
    sp_series("assign_op:static_prop:$n", 'assign_op_static_prop', [$b, $c]);
    sp_series("assign_op:ref:$n", 'assign_op_ref', [$target, $b, $c]);
    sp_data("assign_op:values:$n", [$target[0], $holder->p[0], $holder->plain[0], AssignOpHolder::$shared[0]]);
}
AssignOpHolder::$shared = null;
unset($target, $b, $c, $holder);

sp_finish();
