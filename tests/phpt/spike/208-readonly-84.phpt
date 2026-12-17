--TEST--
numpower spike: compound assignment on asymmetric-visibility and hooked properties (PHP 8.4 and later)
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#compound-assignment
References: none
--SKIPIF--
<?php
if (!extension_loaded('numpower')) {
    die('skip numpower is not loaded');
}
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';
require __DIR__ . '/208-readonly-84.inc';

use NumPower\NDArray;

/** The array and whether it is still the object with this id. */
function asym_line(NDArray $a, int $id): string
{
    return $a . (spl_object_id($a) === $id ? ' same' : ' REBOUND');
}

function check_asymmetric_and_hooks(): void
{
    $b = new NDArray([2, 4, 5]);

    echo "--- private(set): from outside the engine throws and nothing changes; inside the class it is in place\n";
    $a = new NDArray([7, 8, 9]);
    $id = spl_object_id($a);
    $o = new Guarded($a);
    echo ops_t_msg(function () use ($o, $b) {
        $o->priv += $b;
    }), ' | ', asym_line($o->priv, $id), "\n";
    echo ops_t_msg(function () use ($o) {
        $o->priv *= 2;
    }), ' | ', asym_line($o->priv, $id), "\n";
    echo ops_t_msg(function () use ($o, $b) {
        $name = 'priv';
        $o->$name -= $b;
    }), ' | ', asym_line($o->priv, $id), "\n";
    $o->addPriv($b);
    echo asym_line($o->priv, $id), ' ', asym_line($a, $id), "\n";
    $o->scale('priv', 2);
    echo asym_line($o->priv, $id), "\n";
    $o->priv[0] += 1000;
    echo asym_line($o->priv, $id), "\n";

    echo "--- protected(set): the class and a subclass may set it, other code may not\n";
    $a = new NDArray([1, 2, 3]);
    $id = spl_object_id($a);
    $g = new Child($a);
    echo ops_t_msg(function () use ($g, $b) {
        $g->prot += $b;
    }), ' | ', asym_line($g->prot, $id), "\n";
    $g->addProt($b);
    echo asym_line($g->prot, $id), "\n";
    $g->addFromChild(1);
    echo asym_line($g->prot, $id), "\n";
    $base = new Guarded($a);
    echo ops_t_msg(function () use ($base, $b) {
        $base->prot -= $b;
    }), ' | ', asym_line($base->prot, $id), "\n";

    echo "--- a property without a restriction is plain\n";
    $a = new NDArray([1, 2, 3]);
    $id = spl_object_id($a);
    $guarded = new Guarded($a);
    $guarded->open += $b;
    echo asym_line($guarded->open, $id), "\n";

    echo "--- a hooked property: the new array goes to the set hook, the old array is left alone\n";
    $a = new NDArray([1, 2, 3]);
    $id = spl_object_id($a);
    $h = new Hooked($a);
    $h->value += $b;
    echo asym_line($h->value, $id), ' ', asym_line($a, $id), ' ', json_encode($h->log), "\n";
    $h->log = [];
    $h->value *= 2;
    echo $h->value, ' ', json_encode($h->log), "\n";
    $h->log = [];
    $name = 'value';
    $h->$name -= 1;
    echo $h->value, ' ', json_encode($h->log), "\n";
    $h->log = [];
    echo ops_t_msg(function () use ($h) {
        $h->value <<= 1;
    }), ' ', json_encode($h->log), "\n";

    echo "--- a hook that refuses the value: the engine's error, the old array stays\n";
    $picky = new Picky(new NDArray([1, 2, 3]));
    $before = $picky->value;
    echo ops_t_msg(function () use ($picky, $b) {
        $picky->value += $b;
    }), ' | ', $picky->value, ' ', var_export($picky->value === $before, true), "\n";
    unset($before);

    echo "--- a virtual property that has only a get hook\n";
    $v = new Virtual(new NDArray([1, 2, 3]));
    echo ops_t_run(function () use ($v, $b) {
        $v->doubled += $b;
    }), ' ', $v->doubled, "\n";
    echo $v->base, "\n";

    echo "--- a hooked property of a class whose subclass redeclares it\n";
    $s = new Sub(new NDArray([1, 1, 1]));
    $s->value += $b;
    echo $s->value, ' ', json_encode($s->log), "\n";

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($b) {
        $o = new Guarded(new NDArray([1, 2, 3]));
        try {
            $o->priv += $b;
        } catch (\Error $e) {
        }
        $o->addPriv($b);
        $h = new Hooked(new NDArray([1, 2, 3]));
        $h->value += $b;
        $p = new Picky(new NDArray([1, 2, 3]));
        try {
            $p->value += $b;
        } catch (\Throwable $e) {
        }
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $o = new Guarded(new NDArray([0, 0, 0]));
    $oid = spl_object_id($o->priv);
    $h = new Hooked(new NDArray([0, 0, 0]));
    $caught = 0;
    for ($i = 0; $i < 300; $i++) {
        try {
            $o->priv += $b;
        } catch (\Error $e) {
            $caught++;
        }
        $o->addPriv($b);
        $h->value += $b;
    }
    echo $caught, ' ', asym_line($o->priv, $oid), ' ', $h->value, ' ', count($h->log), "\n";
}

check_asymmetric_and_hooks();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- private(set): from outside the engine throws and nothing changes; inside the class it is in place
Error: Cannot modify private(set) property Guarded::$priv from global scope | [7, 8, 9] same
Error: Cannot modify private(set) property Guarded::$priv from global scope | [7, 8, 9] same
Error: Cannot modify private(set) property Guarded::$priv from global scope | [7, 8, 9] same
[9, 12, 14] same [9, 12, 14] same
[18, 24, 28] same
[1018, 24, 28] same
--- protected(set): the class and a subclass may set it, other code may not
Error: Cannot modify protected(set) property Guarded::$prot from global scope | [1, 2, 3] same
[3, 6, 8] same
[4, 7, 9] same
Error: Cannot modify protected(set) property Guarded::$prot from global scope | [4, 7, 9] same
--- a property without a restriction is plain
[3, 6, 8] same
--- a hooked property: the new array goes to the set hook, the old array is left alone
[3, 6, 8] REBOUND [1, 2, 3] same ["set [3, 6, 8]"]
[6, 12, 16] ["set [6, 12, 16]"]
[5, 11, 15] ["set [5, 11, 15]"]
TypeError: operator << is not supported for float64 arrays []
--- a hook that refuses the value: the engine's error, the old array stays
DomainException: refused [3, 6, 8] | [1, 2, 3] true
--- a virtual property that has only a get hook
Error [2, 4, 6]
[1, 2, 3]
--- a hooked property of a class whose subclass redeclares it
[3, 5, 6] ["sub set [1, 1, 1]","sub set [3, 5, 6]"]
--- leaks
0
300 [600, 1200, 1500] same [600, 1200, 1500] 300
int(0)
