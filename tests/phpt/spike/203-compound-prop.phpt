--TEST--
numpower spike: compound assignment on untyped, typed and static properties
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#compound-assignment
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';

use NumPower\NDArray;

final class Holder
{
    public $plain;
    public NDArray $typed;
    public int $count = 1;
    public ?NDArray $nullable = null;
    public static $splain;
    public static ?NDArray $stype = null;
    public ?Holder $child = null;

    public function __construct(NDArray $x)
    {
        $this->plain = $x;
        $this->typed = $x;
    }

    /** Compound assignment on $this: the object operand of the opline is the implicit one. */
    public function inside(NDArray $b): void
    {
        $this->plain += $b;
        $this->typed *= 2;
    }
}

/** The array and whether it is still the object with this id. */
function prop_line(NDArray $a, int $id): string
{
    return $a . (spl_object_id($a) === $id ? ' same' : ' REBOUND');
}

function check_compound_prop(): void
{
    $b = new NDArray([2, 4, 5]);

    echo "--- an untyped property\n";
    $a = new NDArray([7, 8, 9]);
    $id = spl_object_id($a);
    $o = new Holder($a);
    $o->plain += $b;
    echo prop_line($o->plain, $id), ' ', prop_line($a, $id), "\n";
    $o->plain -= 1;
    $o->plain *= 0.5;
    $o->plain /= $b;
    echo prop_line($o->plain, $id), ' ', prop_line($o->typed, $id), "\n";

    echo "--- a typed NDArray property (the result goes through the engine's type check)\n";
    $a = new NDArray([7, 8, 9]);
    $id = spl_object_id($a);
    $o = new Holder($a);
    $o->typed += $b;
    $o->typed *= 2;
    $o->typed **= 2.0;
    echo prop_line($o->typed, $id), ' ', prop_line($a, $id), "\n";
    $z = ($o->typed -= 1);
    var_dump($z === $o->typed);
    echo "--- a nullable typed property that holds an array, and one that holds null\n";
    $o->nullable = new NDArray([1, 2]);
    $nid = spl_object_id($o->nullable);
    $o->nullable += 1;
    echo prop_line($o->nullable, $nid), "\n";
    $o->nullable = null;
    echo ops_t_msg(function () use ($o, $b) {
        $o->nullable += $b;
    }), ' ', var_export($o->nullable, true), "\n";

    echo "--- a typed int property: the array result is refused by the engine, the value stays\n";
    $live = ops_t_live();
    echo ops_t_msg(function () use ($o, $b) {
        $o->count += $b;
    }), "\n";
    echo ops_t_msg(function () use ($o, $b) {
        $o->count *= $b;
    }), ' ', $o->count, "\n";
    $o->count += 2;
    echo $o->count, ' ', ops_t_live() - $live, "\n";

    echo '--- $this inside a method, and a property of a property', "\n";
    $a = new NDArray([1, 2, 3]);
    $id = spl_object_id($a);
    $o = new Holder($a);
    $o->inside($b);
    echo prop_line($o->plain, $id), ' ', prop_line($o->typed, $id), "\n";
    $o->child = new Holder($a);
    $o->child->plain += 100;
    $o->child->typed -= 1;
    echo prop_line($o->child->plain, $id), ' ', prop_line($a, $id), "\n";
    $list = [new Holder($a)];
    $list[0]->plain *= 2;
    echo prop_line($a, $id), "\n";

    echo "--- a static property, untyped and typed\n";
    $a = new NDArray([1, 2, 3]);
    $id = spl_object_id($a);
    Holder::$splain = $a;
    Holder::$stype = $a;
    Holder::$splain += $b;
    Holder::$stype *= 2;
    echo prop_line(Holder::$splain, $id), ' ', prop_line(Holder::$stype, $id), ' ', prop_line($a, $id), "\n";
    $name = 'splain';
    Holder::$$name -= 1;
    echo prop_line($a, $id), "\n";

    echo "--- a nullsafe read, then an assignment to the variable that holds the result\n";
    $a = new NDArray([1, 2, 3]);
    $id = spl_object_id($a);
    $o = new Holder($a);
    $none = null;
    $v = $o?->plain;
    $v += $b;
    echo prop_line($v, $id), ' ', prop_line($o->plain, $id), "\n";
    $w = $none?->plain;
    echo ops_t_msg(function () use ($w, $b) {
        $w += $b;
    }), ' ', var_export($w, true), "\n";
    $nullsafe = $o?->plain;
    $nullsafe *= 2;
    echo prop_line($o->plain, $id), "\n";

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($b) {
        $h = new Holder(new NDArray([1, 2, 3]));
        $h->plain += $b;
        $h->typed *= $b;
        $h->child = new Holder(new NDArray([4, 5, 6]));
        $h->child->plain -= 1;
        try {
            $h->count += $b;
        } catch (\TypeError $e) {
        }
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $a = new NDArray([0, 0, 0]);
    $id = spl_object_id($a);
    $o = new Holder($a);
    Holder::$splain = new NDArray([0, 0, 0]);
    Holder::$stype = new NDArray([1, 1, 1]);
    $sid = spl_object_id(Holder::$stype);
    $step = new NDArray([1, 2, 3]);
    $errors = 0;
    for ($i = 0; $i < 300; $i++) {
        $o->plain += $step;
        $o->typed *= 1.0;
        $o->typed -= 0.5;
        $o->typed += 0.5;
        Holder::$splain += $step;
        Holder::$stype *= 1.0;
        try {
            $o->count += $step;
        } catch (\TypeError $e) {
            $errors++;
        }
    }
    echo prop_line($o->plain, $id), ' ', prop_line(Holder::$splain, spl_object_id(Holder::$splain)), ' ',
        prop_line(Holder::$stype, $sid), ' ', $errors, ' ', $o->count, "\n";
    // Static properties outlive the function: empty them, so that the epilogue counts zero.
    Holder::$splain = null;
    Holder::$stype = null;
}

check_compound_prop();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- an untyped property
[9, 12, 14] same [9, 12, 14] same
[2, 1.375, 1.3] same [2, 1.375, 1.3] same
--- a typed NDArray property (the result goes through the engine's type check)
[324, 576, 784] same [324, 576, 784] same
bool(true)
--- a nullable typed property that holds an array, and one that holds null
[2, 3] same
TypeError: cannot apply + to null and NumPower\NDArray NULL
--- a typed int property: the array result is refused by the engine, the value stays
TypeError: Cannot assign NumPower\NDArray to property Holder::$count of type int
TypeError: Cannot assign NumPower\NDArray to property Holder::$count of type int 1
3 0
--- $this inside a method, and a property of a property
[6, 12, 16] same [6, 12, 16] same
[105, 111, 115] same [105, 111, 115] same
[210, 222, 230] same
--- a static property, untyped and typed
[6, 12, 16] same [6, 12, 16] same [6, 12, 16] same
[5, 11, 15] same
--- a nullsafe read, then an assignment to the variable that holds the result
[3, 6, 8] same [3, 6, 8] same
TypeError: cannot apply + to null and NumPower\NDArray NULL
[6, 12, 16] same
--- leaks
0
[300, 600, 900] same [300, 600, 900] same [1, 1, 1] same 300 1
int(0)
