--TEST--
numpower spike: ArithmeticOperand receives the operators, on either side, and its result replaces the value
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#do-operation
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';

use NumPower\ArithmeticOperand;
use NumPower\NDArray;
use NumPower\Operator;

/** An ArithmeticOperand that records every call and does what the test tells it to. */
final class Probe extends ArithmeticOperand
{
    public array $log = [];
    public mixed $return = false;
    public ?Closure $during = null;
    public bool $throw = false;

    public function operate(Operator $op, mixed $other, bool $reflected): object|int|float|false
    {
        $this->log[] = $op->name . ' ' . self::describe($other) . ($reflected ? ' reflected' : ' direct');
        if ($this->during !== null) {
            ($this->during)($other);
        }
        if ($this->throw) {
            throw new DomainException('operate refused');
        }
        // An object result is a copy: the optimiser and the JIT take it for an object that nothing else holds, so
        // operate() never returns one that it still holds (214-operate-result-incdec-shared covers the refusal).
        return is_object($this->return) ? clone $this->return : $this->return;
    }

    public static function describe(mixed $value): string
    {
        return is_object($value) ? get_class($value) : var_export($value, true);
    }

    /** The calls so far, emptied. */
    public function take(): string
    {
        $log = implode('; ', $this->log);
        $this->log = [];
        return $log === '' ? '(no call)' : $log;
    }
}

/** An ArithmeticOperand whose operate() returns by reference. */
final class RefProbe extends ArithmeticOperand
{
    public NDArray $held;

    public function &operate(Operator $op, mixed $other, bool $reflected): object|int|float|false
    {
        $copy = clone $this->held;
        return $copy;
    }
}

final class Box
{
    public $plain;
    public mixed $typed = null;
    public int $number = 1;
}

function check_arithmetic_operand(): void
{
    $nd = new NDArray([1, 2, 3]);
    $p = new Probe();

    echo "--- every operator with the ArithmeticOperand on the left\n";
    $ops = [
        '+' => fn($x) => $x + 5,
        '-' => fn($x) => $x - 5,
        '*' => fn($x) => $x * 5,
        '/' => fn($x) => $x / 5,
        '%' => fn($x) => $x % 5,
        '**' => fn($x) => $x ** 5,
        '<<' => fn($x) => $x << 5,
        '>>' => fn($x) => $x >> 5,
        '&' => fn($x) => $x & 5,
        '|' => fn($x) => $x | 5,
        '^' => fn($x) => $x ^ 5,
        '~' => fn($x) => ~$x,
    ];
    // An int result is what every operator of this table may return (the right side is the int 5).
    $p->return = 12;
    foreach ($ops as $symbol => $op) {
        echo str_pad($symbol, 3), ops_t_run(fn() => $op($p)), ' ', $p->take(), "\n";
    }
    $p->return = false;

    echo "--- on the right (reflected), with a number and with an array on the other side\n";
    echo ops_t_run(fn() => 2 - $p), ' ', $p->take(), "\n";
    echo ops_t_run(fn() => 2.5 / $p), ' ', $p->take(), "\n";
    echo ops_t_run(fn() => $nd - $p), ' ', $p->take(), "\n";
    echo ops_t_run(fn() => $nd ** $p), ' ', $p->take(), "\n";
    echo ops_t_run(fn() => $nd % $p), ' ', $p->take(), "\n";
    echo ops_t_run(fn() => $nd << $p), ' ', $p->take(), "\n";
    echo ops_t_run(fn() => $nd + $p), ' ', $p->take(), "\n";
    echo ops_t_run(fn() => ($nd + $nd) - $p), ' ', $p->take(), "\n";
    echo ops_t_run(fn() => $p - $nd), ' ', $p->take(), "\n";
    echo ops_t_run(fn() => $p . 'x'), ' ', $p->take(), "\n";
    echo var_export($p xor true, true), ' ', $p->take(), "\n";

    echo "--- the other operand is the very array\n";
    $seen = null;
    $p->during = function ($other) use (&$seen) {
        $seen = $other;
    };
    $p - $nd;
    var_dump($seen === $nd);
    $nd - $p;
    var_dump($seen === $nd);
    $p->during = null;
    $seen = null;
    $p->take();

    echo "--- what operate returns is the value of the expression\n";
    // The optimiser describes an overloaded operator as returning an object, false or a number (it was written for
    // GMP), and the tracing JIT of a debug PHP asserts on any other type of result. operate() therefore returns
    // only an object, false, an int where the operator takes ints, or a float where it takes numbers (the declared
    // type is object|int|float|false; 214-operate-result-types covers every result that is refused).
    $p->return = new NDArray([7, 7]);
    $r = $p + 1;
    echo $r, ' ', $p->take(), "\n";
    $p->return = false;
    var_dump($p + 1, 1 - $p, $nd * $p, $p << 2);
    $p->return = 12;
    var_dump($p % 4, $p - 1, $nd - $p, $p << 1, ~$p);
    $p->return = 2.5;
    var_dump($p + 1, $p + 1.5, 1.5 * $p, $p ** 2, $nd / $p);
    $p->return = false;
    $p->take();

    echo "--- a compound assignment rebinds the variable and never works in place\n";
    $nd2 = new NDArray([1, 2, 3]);
    $p->return = $nd2;
    $v = $p;
    $v += $nd;
    var_dump($v === $nd2, $v === $p, (string) $v === (string) $nd2);
    echo $p->take(), "\n";
    $p->return = new NDArray([5, 5, 5]);
    $v = $nd;
    $before = spl_object_id($v);
    $v += $p;
    echo $v, ' ', spl_object_id($v) === $before ? 'REUSED' : 'rebound', ' ', $nd, ' ', $p->take(), "\n";
    $p->return = false;
    $x = $p;
    $x -= 3;
    $y = $p;
    $y **= $nd;
    echo var_export($x, true), ' ', var_export($y, true), ' ', $p->take(), "\n";
    $z = 2;
    $z -= $p;
    echo var_export($z, true), ' ', $p->take(), "\n";

    echo "--- compound assignment on a property, an element and a reference\n";
    $box = new Box();
    $box->plain = $p;
    $box->typed = $p;
    $box->plain += 1;
    $box->typed *= 2;
    echo var_export($box->plain, true), ' ', var_export($box->typed, true), ' ', $p->take(), "\n";
    $p->return = new NDArray([1]);
    echo ops_t_msg(function () use ($box, $p) {
        $box->number += $p;
    }), ' ', $box->number, ' ', $p->take(), "\n";
    $p->return = false;
    $arr = ['k' => $p];
    $arr['k'] /= 4;
    $ref = &$arr['k'];
    $ref = $p;
    $ref %= 3;
    echo var_export($arr['k'], true), ' ', $p->take(), "\n";
    unset($ref, $arr);

    echo "--- operate throws: the error path, nothing is changed\n";
    $p->throw = true;
    echo ops_t_msg(fn() => $p + 1), ' ', $p->take(), "\n";
    echo ops_t_msg(fn() => 1 - $p), ' ', $p->take(), "\n";
    echo ops_t_msg(fn() => $nd * $p), ' ', $p->take(), "\n";
    echo ops_t_msg(fn() => ~$p), ' ', $p->take(), "\n";
    $c = $p;
    echo ops_t_msg(function () use (&$c) {
        $c += 1;
    }), ' ', var_export($c === $p, true), ' ', $p->take(), "\n";
    $d = 5;
    echo ops_t_msg(function () use (&$d, $p) {
        $d *= $p;
    }), ' ', var_export($d, true), ' ', $p->take(), "\n";
    $p->throw = false;

    echo "--- operate unsets the array it was given: the operand is pinned for the call\n";
    $victim = new NDArray([4, 5, 6]);
    $live = ops_t_live();
    $p->during = function ($other) use (&$victim) {
        $victim = null;
    };
    $p->return = false;
    echo var_export($p + $victim, true), ' ', var_export($victim, true), ' ', ops_t_live() - $live, ' ', $p->take(), "\n";
    $victim = new NDArray([4, 5, 6]);
    $live = ops_t_live();
    echo var_export($victim - $p, true), ' ', var_export($victim, true), ' ', ops_t_live() - $live, ' ', $p->take(), "\n";
    $victim = new NDArray([4, 5, 6]);
    $live = ops_t_live();
    $victim -= $p;
    echo var_export($victim, true), ' ', ops_t_live() - $live, ' ', $p->take(), "\n";

    echo "--- operate unsets the ArithmeticOperand itself\n";
    $mine = new Probe();
    $mine->during = function () use (&$mine) {
        $mine = null;
    };
    $live = ops_t_live();
    echo var_export($mine + 1, true), ' ', var_export($mine, true), ' ', ops_t_live() - $live, "\n";
    $mine = new Probe();
    $mine->during = function () use (&$mine) {
        $mine = null;
    };
    $mine->return = new NDArray([3]);
    $mine += 1;
    echo $mine, ' ', var_export($mine instanceof Probe, true), "\n";
    $mine = new Probe();
    $mine->during = function () use (&$mine) {
        $mine = 'replaced';
    };
    $mine->return = 7;
    $mine -= 2;
    echo var_export($mine, true), "\n";
    $p->during = null;

    echo "--- operate returns by reference: the expression gets the value\n";
    $ref = new RefProbe();
    $ref->held = new NDArray([8, 9]);
    $r = $ref + 1;
    var_dump($r === $ref->held, $r instanceof NDArray, (string) $r === (string) $ref->held);
    $x = $ref;
    $x -= $nd;
    var_dump($x === $ref->held, (string) $x === (string) $ref->held);
    $ref->held = new NDArray([1]);
    var_dump($x === $ref->held, (string) $x === (string) $ref->held);
    unset($ref, $r, $x);

    echo "--- leaks\n";
    $p->return = new NDArray([1, 1]);
    echo ops_t_leak(function () use ($p, $nd) {
        $p + $nd;
        $nd - $p;
        $q = $p;
        $q += $nd;
        $q -= 1;
        $w = new NDArray([2, 2]);
        $w **= 2;
        $p->throw = true;
        try {
            $nd * $p;
        } catch (\DomainException $e) {
        }
        $p->throw = false;
    }), "\n";
    $p->return = false;
    $p->take();

    // Repeated so that the tracing JIT compiles the loop.
    $count = 0;
    for ($i = 0; $i < 300; $i++) {
        $p->return = (float) $i;
        $a = $p + $nd;
        $b = $nd - $p;
        $c = 1.5 / $p;
        $x = $p;
        $x *= 2;
        $count += $a + $b + $c + $x;
    }
    echo $count, ' ', count($p->log), "\n";
}

check_arithmetic_operand();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- every operator with the ArithmeticOperand on the left
+  12 Add 5 direct
-  12 Subtract 5 direct
*  12 Multiply 5 direct
/  12 Divide 5 direct
%  12 Modulo 5 direct
** 12 Power 5 direct
<< 12 ShiftLeft 5 direct
>> 12 ShiftRight 5 direct
&  12 BitwiseAnd 5 direct
|  12 BitwiseOr 5 direct
^  12 BitwiseXor 5 direct
~  12 BitwiseNot NULL direct
--- on the right (reflected), with a number and with an array on the other side
false Subtract 2 reflected
false Divide 2.5 reflected
false Subtract NumPower\NDArray reflected
false Power NumPower\NDArray reflected
false Modulo NumPower\NDArray reflected
false ShiftLeft NumPower\NDArray reflected
false Add NumPower\NDArray reflected
false Subtract NumPower\NDArray reflected
false Subtract NumPower\NDArray direct
Error (no call)
false (no call)
--- the other operand is the very array
bool(true)
bool(true)
--- what operate returns is the value of the expression
[7, 7] Add 1 direct
bool(false)
bool(false)
bool(false)
bool(false)
int(12)
int(12)
int(12)
int(12)
int(12)
float(2.5)
float(2.5)
float(2.5)
float(2.5)
float(2.5)
--- a compound assignment rebinds the variable and never works in place
bool(false)
bool(false)
bool(true)
Add NumPower\NDArray direct
[5, 5, 5] rebound [1, 2, 3] Add NumPower\NDArray reflected
false false Subtract 3 direct; Power NumPower\NDArray direct
false Subtract 2 reflected
--- compound assignment on a property, an element and a reference
false false Add 1 direct; Multiply 2 direct
TypeError: Cannot assign NumPower\NDArray to property Box::$number of type int 1 Add 1 reflected
false Divide 4 direct; Modulo 3 direct
--- operate throws: the error path, nothing is changed
DomainException: operate refused Add 1 direct
DomainException: operate refused Subtract 1 reflected
DomainException: operate refused Multiply NumPower\NDArray reflected
DomainException: operate refused BitwiseNot NULL direct
DomainException: operate refused true Add 1 direct
DomainException: operate refused 5 Multiply 5 reflected
--- operate unsets the array it was given: the operand is pinned for the call
false NULL -1 Add NumPower\NDArray direct
false NULL -1 Subtract NumPower\NDArray reflected
false -1 Subtract NumPower\NDArray reflected
--- operate unsets the ArithmeticOperand itself
false NULL 0
[3] false
7
--- operate returns by reference: the expression gets the value
bool(false)
bool(true)
bool(true)
bool(false)
bool(true)
bool(false)
bool(false)
--- leaks
0
179400 1200
int(0)
