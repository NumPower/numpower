--TEST--
numpower spike: ++ and -- on an NDArray throw from all twelve opcodes and change nothing
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#do-operation
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';

use NumPower\NDArray;

final class Slot
{
    public $plain;
    public NDArray $typed;
    public static $splain;
    public static ?NDArray $stype = null;
    public ?Slot $next = null;
}

/** Where the array is and what it holds: the object id and the elements. */
function inc_state(NDArray $a): string
{
    return spl_object_id($a) . ' ' . $a;
}

/**
 * Run the operation, which has to throw. Print the exception chain and whether the target is as it was.
 * $state returns the state of the target as a string.
 */
function inc_case(string $label, callable $operation, callable $state): void
{
    $before = $state();
    $live = ops_t_live();
    $chain = ops_t_chain($operation);
    echo str_pad($label, 18), $chain, ' | ', $state() === $before ? 'unchanged' : 'CHANGED ' . $state(), ' | ',
        ops_t_live() - $live, "\n";
}

function check_incdec(): void
{
    $a = new NDArray([1, 2, 3]);
    $o = new Slot();
    $o->plain = $a;
    $o->typed = $a;
    Slot::$splain = $a;
    Slot::$stype = $a;
    $arr = ['k' => $a];
    $name = 'plain';
    $typedName = 'typed';

    echo "--- a variable: ZEND_PRE_INC, POST_INC, PRE_DEC and POST_DEC\n";
    $st = fn() => inc_state($a);
    inc_case('$a++', function () use (&$a) {
        $a++;
    }, $st);
    inc_case('++$a', function () use (&$a) {
        ++$a;
    }, $st);
    inc_case('$a--', function () use (&$a) {
        $a--;
    }, $st);
    inc_case('--$a', function () use (&$a) {
        --$a;
    }, $st);
    inc_case('$x = $a++', function () use (&$a) {
        $x = $a++;
    }, $st);
    inc_case('echo --$a', function () use (&$a) {
        echo --$a;
    }, $st);
    $r = &$a;
    inc_case('$r++ (reference)', function () use (&$r) {
        $r++;
    }, $st);
    unset($r);

    echo "--- an untyped property: the four _OBJ opcodes\n";
    $st = fn() => inc_state($o->plain);
    inc_case('$o->p++', function () use ($o) {
        $o->plain++;
    }, $st);
    inc_case('++$o->p', function () use ($o) {
        ++$o->plain;
    }, $st);
    inc_case('$o->p--', function () use ($o) {
        $o->plain--;
    }, $st);
    inc_case('--$o->p', function () use ($o) {
        --$o->plain;
    }, $st);

    echo "--- a typed NDArray property\n";
    $st = fn() => inc_state($o->typed);
    inc_case('$o->t++', function () use ($o) {
        $o->typed++;
    }, $st);
    inc_case('++$o->t', function () use ($o) {
        ++$o->typed;
    }, $st);
    inc_case('$o->t--', function () use ($o) {
        $o->typed--;
    }, $st);
    inc_case('--$o->t', function () use ($o) {
        --$o->typed;
    }, $st);
    $tr = &$o->typed;
    inc_case('$ref++ (typed)', function () use (&$tr) {
        $tr++;
    }, $st);
    unset($tr);

    echo "--- a property whose name is read at run time\n";
    $st = fn() => inc_state($o->plain);
    inc_case('$o->$n++', function () use ($o, $name) {
        $o->$name++;
    }, $st);
    inc_case('--$o->$n', function () use ($o, $name) {
        --$o->$name;
    }, $st);
    $st = fn() => inc_state($o->typed);
    inc_case('$o->$n++ (typed)', function () use ($o, $typedName) {
        $o->$typedName++;
    }, $st);
    $o->next = new Slot();
    $o->next->plain = $a;
    $st = fn() => inc_state($o->next->plain);
    inc_case('$o->next->p++', function () use ($o) {
        $o->next->plain++;
    }, $st);
    inc_case('--$o->next->p', function () use ($o) {
        --$o->next->plain;
    }, $st);
    $o->next = null;

    echo "--- static properties: the four _STATIC_PROP opcodes\n";
    $st = fn() => inc_state(Slot::$splain);
    inc_case('++A::$p', function () {
        ++Slot::$splain;
    }, $st);
    inc_case('--A::$p', function () {
        --Slot::$splain;
    }, $st);
    inc_case('A::$p++', function () {
        Slot::$splain++;
    }, $st);
    inc_case('A::$p--', function () {
        Slot::$splain--;
    }, $st);
    $st = fn() => inc_state(Slot::$stype);
    inc_case('A::$t++ (typed)', function () {
        Slot::$stype++;
    }, $st);
    inc_case('--A::$t (typed)', function () {
        --Slot::$stype;
    }, $st);

    echo "--- an array element\n";
    $st = fn() => inc_state($arr['k']);
    inc_case('$arr[k]--', function () use (&$arr) {
        $arr['k']--;
    }, $st);
    inc_case('--$arr[k]', function () use (&$arr) {
        --$arr['k'];
    }, $st);
    inc_case('$arr[k]++', function () use (&$arr) {
        $arr['k']++;
    }, $st);
    inc_case('++$arr[k]', function () use (&$arr) {
        ++$arr['k'];
    }, $st);

    echo "--- the supported spellings still work\n";
    $a += 1;
    $a -= 1;
    $o->plain += 1;
    $o->plain -= 1;
    $a[0] += 1;
    $a[1] -= 1;
    Slot::$splain += 1;
    Slot::$splain -= 1;
    echo $a, ' ', $o->plain, ' ', $o->typed, ' ', Slot::$splain, "\n";

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($a, $o, $name) {
        $b = $a;
        try {
            $b++;
        } catch (\TypeError $e) {
        }
        try {
            --$o->plain;
        } catch (\TypeError $e) {
        }
        try {
            $o->typed++;
        } catch (\TypeError $e) {
        }
        try {
            $o->$name--;
        } catch (\TypeError $e) {
        }
        try {
            ++Slot::$splain;
        } catch (\TypeError $e) {
        }
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $id = spl_object_id($a);
    $caught = 0;
    for ($i = 0; $i < 300; $i++) {
        try {
            $a++;
        } catch (\TypeError $e) {
            $caught++;
        }
        try {
            --$a;
        } catch (\TypeError $e) {
            $caught++;
        }
        try {
            $o->plain++;
        } catch (\TypeError $e) {
            $caught++;
        }
        try {
            --$o->typed;
        } catch (\TypeError $e) {
            $caught++;
        }
        try {
            Slot::$splain--;
        } catch (\TypeError $e) {
            $caught++;
        }
        try {
            ++$arr['k'];
        } catch (\TypeError $e) {
            $caught++;
        }
    }
    echo $caught, ' ', spl_object_id($a) === $id ? 'same' : 'REBOUND', ' ', $a, "\n";
    Slot::$splain = null;
    Slot::$stype = null;
}

check_incdec();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- a variable: ZEND_PRE_INC, POST_INC, PRE_DEC and POST_DEC
$a++              TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
++$a              TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
$a--              TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--$a              TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
$x = $a++         TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
echo --$a         TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
$r++ (reference)  TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--- an untyped property: the four _OBJ opcodes
$o->p++           TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
++$o->p           TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
$o->p--           TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--$o->p           TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--- a typed NDArray property
$o->t++           TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
++$o->t           TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
$o->t--           TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--$o->t           TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
$ref++ (typed)    TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--- a property whose name is read at run time
$o->$n++          TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--$o->$n          TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
$o->$n++ (typed)  TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
$o->next->p++     TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--$o->next->p     TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--- static properties: the four _STATIC_PROP opcodes
++A::$p           TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--A::$p           TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
A::$p++           TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
A::$p--           TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
A::$t++ (typed)   TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--A::$t (typed)   TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--- an array element
$arr[k]--         TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--$arr[k]         TypeError: Cannot decrement NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
$arr[k]++         TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
++$arr[k]         TypeError: Cannot increment NumPower\NDArray <- TypeError: NDArray does not support ++ and --; use += 1 or -= 1 | unchanged | 0
--- the supported spellings still work
[2, 1, 3] [2, 1, 3] [2, 1, 3] [2, 1, 3]
--- leaks
0
1800 same [2, 1, 3]
int(0)
