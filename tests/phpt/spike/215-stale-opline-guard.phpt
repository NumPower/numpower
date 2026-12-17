--TEST--
numpower spike: a stale opline never runs a plain operation in place or hides ++ and --; compound assignments and additions of 1 still work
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

use NumPower\NDArray;

/*
 * Part one: ++ and -- on an NDArray after a statement that leaves an opline of a compound assignment behind.
 *
 * The function JIT of some PHP releases calls its helper for ++ and -- on a property without storing EX(opline)
 * (seen on 8.4.26 and 8.4.27, and on 8.5.11 and 8.5.12; not on 8.4.28, 8.5.13 or 8.6.0; the module refuses to start on
 * the earlier releases, so this test shows that the guard holds on the releases it supports). The
 * handler then reads an older opline of the same function, or none, and when that is a compound assignment with the
 * same operator the in-place trigger of docs/spec/binding.md#compound-assignment (conditions 1 to 4 only) would fire
 * for a plain operation. Condition 5, the identity of the operands, makes it fail closed. The ++ and -- rule fails
 * closed in the same way: the handlers take an ADD or SUB of the integer 1 for ++ or -- unless the opline names that
 * operand (docs/spec/binding.md#do-operation, step 3). The function bodies are written out so that opcache and the JIT
 * compile them with the rest of the file.
 *
 * Required everywhere: the array that the increment was aimed at, held through an alias, never changes (it shows
 * the values it had after the statement before the increment), and the increment throws the \TypeError.
 */
final class Stale
{
    public $p;
    public $q;
    public static $sq;
}

/* The target is the property p of $s, which is typed: the JIT knows the class. */
function st_none_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $s->p++;
}

function st_none_dec(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $s->p--;
}

function st_same_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $s->p += $y;
    $s->p++;
}

function st_same_dec(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $s->p -= $y;
    $s->p--;
}

function st_cv_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $x += $y;
    $s->p++;
}

function st_cv_dec(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $x -= $y;
    $s->p--;
}

function st_used_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $w = ($x += $y);
    $s->p++;
}

function st_used_dec(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $w = ($x -= $y);
    $s->p--;
}

function st_dim_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $d[0] += $y;
    $s->p++;
}

function st_dim_dec(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $d[0] -= $y;
    $s->p--;
}

function st_obj_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $t->q += $y;
    $s->p++;
}

function st_obj_dec(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $t->q -= $y;
    $s->p--;
}

function st_static_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    Stale::$sq += $y;
    $s->p++;
}

function st_static_dec(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    Stale::$sq -= $y;
    $s->p--;
}

function st_inline_cv_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $w = ($x += $y) + $s->p++;
}

function st_inline_dim_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $w = ($d[0] += $y) + $s->p++;
}

function st_inline_obj_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $w = ($t->q += $y) + $s->p++;
}

function st_binary_add_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $z = $x + $y;
    $s->p++;
}

function st_binary_sub_dec(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $z = $x - $y;
    $s->p--;
}

/* The same statements before the increment, with a parameter that has no type. */
function su_same_inc($s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $s->p += $y;
    $s->p++;
}

function su_same_dec($s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $s->p -= $y;
    $s->p--;
}

function su_cv_inc($s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $x += $y;
    $s->p++;
}

function su_cv_dec($s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $x -= $y;
    $s->p--;
}

function su_dim_inc($s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $d[0] += $y;
    $s->p++;
}

function su_obj_inc($s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $t->q += $y;
    $s->p++;
}

function su_static_dec($s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    Stale::$sq -= $y;
    $s->p--;
}

/* The target is the property q of another object, $t. */
function so_same_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $t->q += $y;
    $t->q++;
}

function so_cv_dec(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $x -= $y;
    $t->q--;
}

/* Targets that the engine always reaches through a handler (the opline is current): the error is required everywhere. */
function sv_cv_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $x += $y;
    $x++;
}

function sv_cv_dec(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $x -= $y;
    $x--;
}

function sv_dim_inc(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    $d[0] += $y;
    $d[0]++;
}

function sv_static_dec(Stale $s, NDArray $x, NDArray $y, array $d, Stale $t): void
{
    Stale::$sq -= $y;
    Stale::$sq--;
}

/**
 * Every variant: the array that the increment is aimed at (prop: $s->p, obj: $t->q, cv: $x, dim: $d[0], static:
 * Stale::$sq) and the values that array holds once the statement before the increment has run (the arrays start as
 * [1, 2] and $y is [0.5, 0.5]; a statement on that very array adds or subtracts $y once).
 */
const STALE_VARIANTS = [
    'st_none_inc' => ['prop', [1.0, 2.0]],
    'st_none_dec' => ['prop', [1.0, 2.0]],
    'st_same_inc' => ['prop', [1.5, 2.5]],
    'st_same_dec' => ['prop', [0.5, 1.5]],
    'st_cv_inc' => ['prop', [1.0, 2.0]],
    'st_cv_dec' => ['prop', [1.0, 2.0]],
    'st_used_inc' => ['prop', [1.0, 2.0]],
    'st_used_dec' => ['prop', [1.0, 2.0]],
    'st_dim_inc' => ['prop', [1.0, 2.0]],
    'st_dim_dec' => ['prop', [1.0, 2.0]],
    'st_obj_inc' => ['prop', [1.0, 2.0]],
    'st_obj_dec' => ['prop', [1.0, 2.0]],
    'st_static_inc' => ['prop', [1.0, 2.0]],
    'st_static_dec' => ['prop', [1.0, 2.0]],
    'st_inline_cv_inc' => ['prop', [1.0, 2.0]],
    'st_inline_dim_inc' => ['prop', [1.0, 2.0]],
    'st_inline_obj_inc' => ['prop', [1.0, 2.0]],
    'st_binary_add_inc' => ['prop', [1.0, 2.0]],
    'st_binary_sub_dec' => ['prop', [1.0, 2.0]],
    'su_same_inc' => ['prop', [1.5, 2.5]],
    'su_same_dec' => ['prop', [0.5, 1.5]],
    'su_cv_inc' => ['prop', [1.0, 2.0]],
    'su_cv_dec' => ['prop', [1.0, 2.0]],
    'su_dim_inc' => ['prop', [1.0, 2.0]],
    'su_obj_inc' => ['prop', [1.0, 2.0]],
    'su_static_dec' => ['prop', [1.0, 2.0]],
    'so_same_inc' => ['obj', [1.5, 2.5]],
    'so_cv_dec' => ['obj', [1.0, 2.0]],
    'sv_cv_inc' => ['cv', [1.5, 2.5]],
    'sv_cv_dec' => ['cv', [0.5, 1.5]],
    'sv_dim_inc' => ['dim', [1.5, 2.5]],
    'sv_static_dec' => ['static', [0.5, 1.5]],
];

/**
 * Run $fn 40 times on fresh arrays and say what happened: [calls that threw a \TypeError, calls that went through,
 * calls after which the watched array (held through an alias) no longer had the values $expected].
 *
 * @return array{int, int, int}
 */
function stale_runs(string $fn, string $watch, array $expected): array
{
    $threw = 0;
    $silent = 0;
    $changed = 0;

    for ($i = 0; $i < 40; $i++) {
        $s = new Stale();
        $s->p = new NDArray([1.0, 2.0]);
        $x = new NDArray([1.0, 2.0]);
        $y = new NDArray([0.5, 0.5]);
        $d = [new NDArray([1.0, 2.0])];
        $t = new Stale();
        $t->q = new NDArray([1.0, 2.0]);
        Stale::$sq = new NDArray([1.0, 2.0]);
        $alias = match ($watch) {
            'prop' => $s->p,
            'obj' => $t->q,
            'cv' => $x,
            'dim' => $d[0],
            default => Stale::$sq,
        };
        try {
            $fn($s, $x, $y, $d, $t);
            $silent++;
        } catch (\TypeError $e) {
            $threw++;
        }
        if ($alias->toArray() !== $expected) {
            $changed++;
        }
    }
    Stale::$sq = null;
    return [$threw, $silent, $changed];
}

function check_stale(): void
{
    echo "--- ++ and -- after a compound assignment: 40 calls each, the aimed-at array is never changed\n";
    foreach (STALE_VARIANTS as $fn => [$watch, $expected]) {
        [$threw, $silent, $changed] = stale_runs($fn, $watch, $expected);
        $error_ok = $silent === 0;
        echo str_pad($fn, 20), ' ', $threw + $silent, ' calls, changed in place: ', $changed,
            ', error as required: ', $error_ok ? 'yes' : 'NO', "\n";
    }
}

/*
 * Part two: every legitimate in-place compound assignment still runs in place. Each function receives the array
 * to change ($a, [1, 2, 3]) and one to add ($y, [1, 1, 1]); the compound assignment names $a through a variable,
 * a reference, a property, a static property or an array element, and the caller then checks what an alias of $a
 * shows. The right-hand side takes every operand kind the engine names in the OP_DATA line: a literal, a temporary,
 * a call result, a variable and a variable that holds a reference.
 */
final class Target implements ArrayAccess
{
    public $plain;
    public NDArray $typed;
    public ?Target $child = null;
    public array $items = [];
    public static $splain;
    public static ?NDArray $stype = null;

    public function addInside(NDArray $y): void
    {
        $this->plain += $y;
    }

    public function offsetExists(mixed $offset): bool
    {
        return isset($this->items[$offset]);
    }

    public function offsetGet(mixed $offset): mixed
    {
        return $this->items[$offset] ?? null;
    }

    public function offsetSet(mixed $offset, mixed $value): void
    {
        $this->items[$offset] = $value;
    }

    public function offsetUnset(mixed $offset): void
    {
        unset($this->items[$offset]);
    }
}

function lf_make(): NDArray
{
    return new NDArray([1.0, 1.0, 1.0]);
}

function lf_byref(NDArray &$target, NDArray $y): void
{
    $target += $y;
}

function lf_var_cv(NDArray $a, NDArray $y): void
{
    $v = $a;
    $v += $y;
}

function lf_var_const(NDArray $a, NDArray $y): void
{
    $v = $a;
    $v += 1;
}

function lf_var_tmp(NDArray $a, NDArray $y): void
{
    $v = $a;
    $v += $y * 1;
}

function lf_var_call(NDArray $a, NDArray $y): void
{
    $v = $a;
    $v += lf_make();
}

function lf_var_ref_operand(NDArray $a, NDArray $y): void
{
    $v = $a;
    $ry = &$y;
    $v += $ry;
}

function lf_var_reference(NDArray $a, NDArray $y): void
{
    $v = $a;
    $r = &$v;
    $r += $y;
}

function lf_var_by_ref_param(NDArray $a, NDArray $y): void
{
    $v = $a;
    lf_byref($v, $y);
}

function lf_var_closure_use(NDArray $a, NDArray $y): void
{
    $v = $a;
    $f = function () use (&$v, $y): void {
        $v += $y;
    };
    $f();
}

function lf_var_static(NDArray $a, NDArray $y): void
{
    static $kept = null;
    $kept = $a;
    $kept += $y;
    $kept = null;
}

function lf_var_global(NDArray $a, NDArray $y): void
{
    global $lf_global;
    $lf_global = $a;
    $lf_global += $y;
    $lf_global = null;
}

function lf_var_foreach_ref(NDArray $a, NDArray $y): void
{
    $list = [$a];
    foreach ($list as &$item) {
        $item += $y;
    }
    unset($item);
}

function lf_var_dynamic_name(NDArray $a, NDArray $y): void
{
    $name = 'lf_dynamic';
    $$name = $a;
    $$name += $y;
}

function lf_obj_cv(NDArray $a, NDArray $y): void
{
    $o = new Target();
    $o->plain = $a;
    $o->plain += $y;
}

function lf_obj_const(NDArray $a, NDArray $y): void
{
    $o = new Target();
    $o->plain = $a;
    $o->plain += 1;
}

function lf_obj_tmp(NDArray $a, NDArray $y): void
{
    $o = new Target();
    $o->plain = $a;
    $o->plain += $y * 1;
}

function lf_obj_call(NDArray $a, NDArray $y): void
{
    $o = new Target();
    $o->plain = $a;
    $o->plain += lf_make();
}

function lf_obj_ref_operand(NDArray $a, NDArray $y): void
{
    $o = new Target();
    $o->plain = $a;
    $ry = &$y;
    $o->plain += $ry;
}

function lf_obj_typed(NDArray $a, NDArray $y): void
{
    $o = new Target();
    $o->typed = $a;
    $o->typed += $y;
}

function lf_obj_typed_reference(NDArray $a, NDArray $y): void
{
    $o = new Target();
    $o->typed = $a;
    $r = &$o->typed;
    $r += $y;
}

function lf_obj_dynamic_name(NDArray $a, NDArray $y): void
{
    $o = new Target();
    $o->plain = $a;
    $name = 'plain';
    $o->$name += $y;
}

function lf_obj_this(NDArray $a, NDArray $y): void
{
    $o = new Target();
    $o->plain = $a;
    $o->addInside($y);
}

function lf_obj_nested(NDArray $a, NDArray $y): void
{
    $o = new Target();
    $o->child = new Target();
    $o->child->plain = $a;
    $o->child->plain += $y;
}

function lf_static_cv(NDArray $a, NDArray $y): void
{
    Target::$splain = $a;
    Target::$splain += $y;
    Target::$splain = null;
}

function lf_static_const(NDArray $a, NDArray $y): void
{
    Target::$splain = $a;
    Target::$splain += 1;
    Target::$splain = null;
}

function lf_static_tmp(NDArray $a, NDArray $y): void
{
    Target::$splain = $a;
    Target::$splain += $y * 1;
    Target::$splain = null;
}

function lf_static_call(NDArray $a, NDArray $y): void
{
    Target::$splain = $a;
    Target::$splain += lf_make();
    Target::$splain = null;
}

function lf_static_ref_operand(NDArray $a, NDArray $y): void
{
    Target::$splain = $a;
    $ry = &$y;
    Target::$splain += $ry;
    Target::$splain = null;
}

function lf_static_typed(NDArray $a, NDArray $y): void
{
    Target::$stype = $a;
    Target::$stype += $y;
    Target::$stype = null;
}

function lf_static_dynamic_name(NDArray $a, NDArray $y): void
{
    Target::$splain = $a;
    $name = 'splain';
    Target::$$name += $y;
    Target::$splain = null;
}

function lf_dim_cv(NDArray $a, NDArray $y): void
{
    $arr = ['k' => $a];
    $arr['k'] += $y;
}

function lf_dim_const(NDArray $a, NDArray $y): void
{
    $arr = ['k' => $a];
    $arr['k'] += 1;
}

function lf_dim_tmp(NDArray $a, NDArray $y): void
{
    $arr = ['k' => $a];
    $arr['k'] += $y * 1;
}

function lf_dim_call(NDArray $a, NDArray $y): void
{
    $arr = ['k' => $a];
    $arr['k'] += lf_make();
}

function lf_dim_ref_operand(NDArray $a, NDArray $y): void
{
    $arr = ['k' => $a];
    $ry = &$y;
    $arr['k'] += $ry;
}

function lf_dim_nested(NDArray $a, NDArray $y): void
{
    $arr = ['n' => ['m' => $a]];
    $arr['n']['m'] += $y;
}

function lf_dim_of_property(NDArray $a, NDArray $y): void
{
    $o = new Target();
    $o->items = [7 => $a];
    $o->items[7] += $y;
}

function lf_dim_array_access(NDArray $a, NDArray $y): void
{
    $bag = new Target();
    $bag['k'] = $a;
    $bag['k'] += $y;
}

function lf_dim_array_access_const(NDArray $a, NDArray $y): void
{
    $bag = new Target();
    $bag['k'] = $a;
    $bag['k'] += 1;
}

function lf_dim_array_access_tmp(NDArray $a, NDArray $y): void
{
    $bag = new Target();
    $bag['k'] = $a;
    $bag['k'] += $y * 1;
}

const LEGIT_FORMS = [
    'lf_var_cv', 'lf_var_const', 'lf_var_tmp', 'lf_var_call', 'lf_var_ref_operand', 'lf_var_reference',
    'lf_var_by_ref_param', 'lf_var_closure_use', 'lf_var_static', 'lf_var_global', 'lf_var_foreach_ref',
    'lf_var_dynamic_name',
    'lf_obj_cv', 'lf_obj_const', 'lf_obj_tmp', 'lf_obj_call', 'lf_obj_ref_operand', 'lf_obj_typed',
    'lf_obj_typed_reference', 'lf_obj_dynamic_name', 'lf_obj_this', 'lf_obj_nested',
    'lf_static_cv', 'lf_static_const', 'lf_static_tmp', 'lf_static_call', 'lf_static_ref_operand',
    'lf_static_typed', 'lf_static_dynamic_name',
    'lf_dim_cv', 'lf_dim_const', 'lf_dim_tmp', 'lf_dim_call', 'lf_dim_ref_operand', 'lf_dim_nested',
    'lf_dim_of_property', 'lf_dim_array_access', 'lf_dim_array_access_const', 'lf_dim_array_access_tmp',
];

function check_legit(): void
{
    echo "--- compound assignments that must run in place: 300 calls each, the alias of the target sees the change\n";
    foreach (LEGIT_FORMS as $fn) {
        $in_place = 0;
        for ($i = 0; $i < 300; $i++) {
            $a = new NDArray([1.0, 2.0, 3.0]);
            $alias = $a;
            $y = new NDArray([1.0, 1.0, 1.0]);
            $fn($a, $y);
            if ($alias->toArray() === [2.0, 3.0, 4.0] && $a->toArray() === [2.0, 3.0, 4.0]) {
                $in_place++;
            }
        }
        echo str_pad($fn, 26), ' ', $in_place, " of 300\n";
    }
}

/*
 * Part three: an addition or subtraction of the integer 1 is never taken for ++ or --. The handlers tell the two
 * apart without trusting the opline: ++ and -- offer a value that lives on the C stack, while an addition names a slot
 * or a literal of its opline (or the value inside a reference that a slot holds). The right operand takes every form
 * the engine names: a literal, a variable, a variable that holds a reference, a temporary, a call result, a property
 * and an array element, in the plain operators and in the four compound assignments. A parameter default that adds or
 * subtracts 1 to an object made with new is evaluated by the engine itself: its operands live on the C stack as well,
 * but the result is not the left operand, which tells it from ++ and --. A wrong classification would throw the
 * \TypeError of ++ and -- (NDArray) or refuse the result false (ArithmeticOperand, which accepts false for + and -
 * but only an object for ++ and --).
 */
final class PlainOperand extends \NumPower\ArithmeticOperand
{
    public function operate(\NumPower\Operator $op, mixed $other, bool $reflected): object|int|float|false
    {
        return false;
    }
}

final class Bag
{
    public $p;
    public $ao;
    public int $one = 1;
    public static $sp;
    public static $sao;
}

function pl_one(): int
{
    return 1;
}

function pl_default_add(NDArray $v = new NDArray([1.0, 2.0]) + 1): NDArray
{
    return $v;
}

function pl_default_sub(NDArray $v = new NDArray([1.0, 2.0]) - 1): NDArray
{
    return $v;
}

function pl_nd_add_const(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $a + 1;
}

function pl_nd_sub_const(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $a - 1;
}

function pl_nd_add_cv(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $a + $one;
}

function pl_nd_sub_cv(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $a - $one;
}

function pl_nd_add_ref(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $a + $ref;
}

function pl_nd_sub_ref(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $a - $ref;
}

function pl_nd_add_tmp(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $a + ($one * 1);
}

function pl_nd_sub_call(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $a - pl_one();
}

function pl_nd_add_prop(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $a + $h->one;
}

function pl_nd_sub_dim(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $a - $d[1];
}

function pl_nd_cv_add_const(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $a += 1;
    return $a;
}

function pl_nd_cv_sub_cv(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $a -= $one;
    return $a;
}

function pl_nd_cv_add_ref(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $a += $ref;
    return $a;
}

function pl_nd_cv_sub_tmp(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $a -= $one * 1;
    return $a;
}

function pl_nd_prop_add_const(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $h->p += 1;
    return $h->p;
}

function pl_nd_prop_sub_cv(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $h->p -= $one;
    return $h->p;
}

function pl_nd_prop_add_ref(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $h->p += $ref;
    return $h->p;
}

function pl_nd_dim_add_const(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $d[0] += 1;
    return $d[0];
}

function pl_nd_dim_sub_cv(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $d[0] -= $one;
    return $d[0];
}

function pl_nd_dim_add_ref(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $d[0] += $ref;
    return $d[0];
}

function pl_nd_static_add_const(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    Bag::$sp += 1;
    return Bag::$sp;
}

function pl_nd_static_sub_cv(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    Bag::$sp -= $one;
    return Bag::$sp;
}

function pl_nd_static_add_ref(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    Bag::$sp += $ref;
    return Bag::$sp;
}

function pl_ao_add_const(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $ao + 1;
}

function pl_ao_sub_cv(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $ao - $one;
}

function pl_ao_add_ref(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    return $ao + $ref;
}

function pl_ao_cv_add_const(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $ao += 1;
    return $ao;
}

function pl_ao_cv_sub_ref(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $ao -= $ref;
    return $ao;
}

function pl_ao_prop_add_const(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $h->ao += 1;
    return $h->ao;
}

function pl_ao_prop_sub_cv(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $h->ao -= $one;
    return $h->ao;
}

function pl_ao_dim_add_ref(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    $d[2] += $ref;
    return $d[2];
}

function pl_ao_static_sub_const(NDArray $a, PlainOperand $ao, int $one, int &$ref, array $d, Bag $h): mixed
{
    Bag::$sao -= 1;
    return Bag::$sao;
}

/** Every form and the value it must give: the two arrays after + 1 and - 1, or false for the ArithmeticOperand. */
const PLAIN_FORMS = [
    'pl_nd_add_const' => [2.0, 3.0],
    'pl_nd_sub_const' => [0.0, 1.0],
    'pl_nd_add_cv' => [2.0, 3.0],
    'pl_nd_sub_cv' => [0.0, 1.0],
    'pl_nd_add_ref' => [2.0, 3.0],
    'pl_nd_sub_ref' => [0.0, 1.0],
    'pl_nd_add_tmp' => [2.0, 3.0],
    'pl_nd_sub_call' => [0.0, 1.0],
    'pl_nd_add_prop' => [2.0, 3.0],
    'pl_nd_sub_dim' => [0.0, 1.0],
    'pl_nd_cv_add_const' => [2.0, 3.0],
    'pl_nd_cv_sub_cv' => [0.0, 1.0],
    'pl_nd_cv_add_ref' => [2.0, 3.0],
    'pl_nd_cv_sub_tmp' => [0.0, 1.0],
    'pl_nd_prop_add_const' => [2.0, 3.0],
    'pl_nd_prop_sub_cv' => [0.0, 1.0],
    'pl_nd_prop_add_ref' => [2.0, 3.0],
    'pl_nd_dim_add_const' => [2.0, 3.0],
    'pl_nd_dim_sub_cv' => [0.0, 1.0],
    'pl_nd_dim_add_ref' => [2.0, 3.0],
    'pl_nd_static_add_const' => [2.0, 3.0],
    'pl_nd_static_sub_cv' => [0.0, 1.0],
    'pl_nd_static_add_ref' => [2.0, 3.0],
    'pl_ao_add_const' => false,
    'pl_ao_sub_cv' => false,
    'pl_ao_add_ref' => false,
    'pl_ao_cv_add_const' => false,
    'pl_ao_cv_sub_ref' => false,
    'pl_ao_prop_add_const' => false,
    'pl_ao_prop_sub_cv' => false,
    'pl_ao_dim_add_ref' => false,
    'pl_ao_static_sub_const' => false,
];

function check_plain(): void
{
    echo "--- additions and subtractions of the integer 1 are not taken for ++ and --: 40 calls each, no error, the right value\n";
    foreach (PLAIN_FORMS as $fn => $expected) {
        $good = 0;
        for ($i = 0; $i < 40; $i++) {
            $a = new NDArray([1.0, 2.0]);
            $ao = new PlainOperand();
            $one = 1;
            $ref = 1;
            $d = [new NDArray([1.0, 2.0]), 1, new PlainOperand()];
            $h = new Bag();
            $h->p = new NDArray([1.0, 2.0]);
            $h->ao = new PlainOperand();
            Bag::$sp = new NDArray([1.0, 2.0]);
            Bag::$sao = new PlainOperand();
            try {
                $value = $fn($a, $ao, $one, $ref, $d, $h);
                if (($value instanceof NDArray ? $value->toArray() : $value) === $expected) {
                    $good++;
                }
            } catch (\Throwable $e) {
                // counted as wrong
            }
        }
        echo str_pad($fn, 26), ' ', $good, " of 40\n";
    }
    foreach (['pl_default_add' => [2.0, 3.0], 'pl_default_sub' => [0.0, 1.0]] as $fn => $expected) {
        try {
            $word = $fn()->toArray() === $expected ? 'ok' : 'wrong';
        } catch (\Throwable $e) {
            $word = get_class($e);
        }
        echo str_pad($fn, 26), ' ', $word, "\n";
    }
    Bag::$sp = null;
    Bag::$sao = null;
}

check_stale();
check_legit();
check_plain();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- ++ and -- after a compound assignment: 40 calls each, the aimed-at array is never changed
st_none_inc          40 calls, changed in place: 0, error as required: yes
st_none_dec          40 calls, changed in place: 0, error as required: yes
st_same_inc          40 calls, changed in place: 0, error as required: yes
st_same_dec          40 calls, changed in place: 0, error as required: yes
st_cv_inc            40 calls, changed in place: 0, error as required: yes
st_cv_dec            40 calls, changed in place: 0, error as required: yes
st_used_inc          40 calls, changed in place: 0, error as required: yes
st_used_dec          40 calls, changed in place: 0, error as required: yes
st_dim_inc           40 calls, changed in place: 0, error as required: yes
st_dim_dec           40 calls, changed in place: 0, error as required: yes
st_obj_inc           40 calls, changed in place: 0, error as required: yes
st_obj_dec           40 calls, changed in place: 0, error as required: yes
st_static_inc        40 calls, changed in place: 0, error as required: yes
st_static_dec        40 calls, changed in place: 0, error as required: yes
st_inline_cv_inc     40 calls, changed in place: 0, error as required: yes
st_inline_dim_inc    40 calls, changed in place: 0, error as required: yes
st_inline_obj_inc    40 calls, changed in place: 0, error as required: yes
st_binary_add_inc    40 calls, changed in place: 0, error as required: yes
st_binary_sub_dec    40 calls, changed in place: 0, error as required: yes
su_same_inc          40 calls, changed in place: 0, error as required: yes
su_same_dec          40 calls, changed in place: 0, error as required: yes
su_cv_inc            40 calls, changed in place: 0, error as required: yes
su_cv_dec            40 calls, changed in place: 0, error as required: yes
su_dim_inc           40 calls, changed in place: 0, error as required: yes
su_obj_inc           40 calls, changed in place: 0, error as required: yes
su_static_dec        40 calls, changed in place: 0, error as required: yes
so_same_inc          40 calls, changed in place: 0, error as required: yes
so_cv_dec            40 calls, changed in place: 0, error as required: yes
sv_cv_inc            40 calls, changed in place: 0, error as required: yes
sv_cv_dec            40 calls, changed in place: 0, error as required: yes
sv_dim_inc           40 calls, changed in place: 0, error as required: yes
sv_static_dec        40 calls, changed in place: 0, error as required: yes
--- compound assignments that must run in place: 300 calls each, the alias of the target sees the change
lf_var_cv                  300 of 300
lf_var_const               300 of 300
lf_var_tmp                 300 of 300
lf_var_call                300 of 300
lf_var_ref_operand         300 of 300
lf_var_reference           300 of 300
lf_var_by_ref_param        300 of 300
lf_var_closure_use         300 of 300
lf_var_static              300 of 300
lf_var_global              300 of 300
lf_var_foreach_ref         300 of 300
lf_var_dynamic_name        300 of 300
lf_obj_cv                  300 of 300
lf_obj_const               300 of 300
lf_obj_tmp                 300 of 300
lf_obj_call                300 of 300
lf_obj_ref_operand         300 of 300
lf_obj_typed               300 of 300
lf_obj_typed_reference     300 of 300
lf_obj_dynamic_name        300 of 300
lf_obj_this                300 of 300
lf_obj_nested              300 of 300
lf_static_cv               300 of 300
lf_static_const            300 of 300
lf_static_tmp              300 of 300
lf_static_call             300 of 300
lf_static_ref_operand      300 of 300
lf_static_typed            300 of 300
lf_static_dynamic_name     300 of 300
lf_dim_cv                  300 of 300
lf_dim_const               300 of 300
lf_dim_tmp                 300 of 300
lf_dim_call                300 of 300
lf_dim_ref_operand         300 of 300
lf_dim_nested              300 of 300
lf_dim_of_property         300 of 300
lf_dim_array_access        300 of 300
lf_dim_array_access_const  300 of 300
lf_dim_array_access_tmp    300 of 300
--- additions and subtractions of the integer 1 are not taken for ++ and --: 40 calls each, no error, the right value
pl_nd_add_const            40 of 40
pl_nd_sub_const            40 of 40
pl_nd_add_cv               40 of 40
pl_nd_sub_cv               40 of 40
pl_nd_add_ref              40 of 40
pl_nd_sub_ref              40 of 40
pl_nd_add_tmp              40 of 40
pl_nd_sub_call             40 of 40
pl_nd_add_prop             40 of 40
pl_nd_sub_dim              40 of 40
pl_nd_cv_add_const         40 of 40
pl_nd_cv_sub_cv            40 of 40
pl_nd_cv_add_ref           40 of 40
pl_nd_cv_sub_tmp           40 of 40
pl_nd_prop_add_const       40 of 40
pl_nd_prop_sub_cv          40 of 40
pl_nd_prop_add_ref         40 of 40
pl_nd_dim_add_const        40 of 40
pl_nd_dim_sub_cv           40 of 40
pl_nd_dim_add_ref          40 of 40
pl_nd_static_add_const     40 of 40
pl_nd_static_sub_cv        40 of 40
pl_nd_static_add_ref       40 of 40
pl_ao_add_const            40 of 40
pl_ao_sub_cv               40 of 40
pl_ao_add_ref              40 of 40
pl_ao_cv_add_const         40 of 40
pl_ao_cv_sub_ref           40 of 40
pl_ao_prop_add_const       40 of 40
pl_ao_prop_sub_cv          40 of 40
pl_ao_dim_add_ref          40 of 40
pl_ao_static_sub_const     40 of 40
pl_default_add             ok
pl_default_sub             ok
int(0)
