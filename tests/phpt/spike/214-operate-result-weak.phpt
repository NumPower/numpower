--TEST--
numpower spike: in a weak-mode file the engine converts the result of operate() first, and the table applies to the converted value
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
use NumPower\Operator;

/** Returns what the test put in $return; this file is weak, so true and numeric strings are converted on return. */
final class Weak extends ArithmeticOperand
{
    public mixed $return = false;

    public function operate(Operator $op, mixed $other, bool $reflected): object|int|float|false
    {
        return $this->return;
    }
}

function check_weak_results(): void
{
    $p = new Weak();

    echo "--- true becomes the int 1, a numeric string becomes an int or a float\n";
    $p->return = true;
    var_dump($p + 2, $p % 2, ~$p);
    echo ops_t_msg(fn() => $p + 2.5), "\n";
    $p->return = '5';
    var_dump($p - 2, $p << 1, ~$p);
    echo ops_t_msg(fn() => 2.5 * $p), "\n";
    $p->return = '2.5';
    var_dump($p + 2.5, $p * 2, $p ** 0.5);
    echo ops_t_msg(fn() => $p % 2), "\n";
    echo ops_t_msg(fn() => $p ^ 2), "\n";
    echo ops_t_msg(fn() => ~$p), "\n";

    echo "--- what cannot be converted is refused by the declared type\n";
    foreach (['text', [], null] as $value) {
        $p->return = $value;
        echo ops_t_msg(fn() => $p + 1), "\n";
    }

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($p) {
        $p->return = true;
        $p + 2;
        try {
            $p + 2.5;
        } catch (\TypeError $e) {
        }
        unset($e);
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $refused = 0;
    $sum = 0.0;
    for ($i = 0; $i < 200; $i++) {
        $p->return = $i % 2 === 0 ? true : '2.5';
        $sum += $p + 2;
        try {
            $sum += $p % 3;
        } catch (\TypeError $e) {
            $refused++;
        }
        $p->return = true;
        try {
            $sum += $p * 2.5;
        } catch (\TypeError $e) {
            $refused++;
        }
    }
    unset($e);
    echo $sum, ' ', $refused, "\n";
}

check_weak_results();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- true becomes the int 1, a numeric string becomes an int or a float
int(1)
int(1)
int(1)
TypeError: ArithmeticOperand::operate() returned int for operator +; allowed: object, false or float (the other operand is a float)
int(5)
int(5)
int(5)
TypeError: ArithmeticOperand::operate() returned int for operator *; allowed: object, false or float (the other operand is a float)
float(2.5)
float(2.5)
float(2.5)
TypeError: ArithmeticOperand::operate() returned float for operator %; allowed: object, false or int
TypeError: ArithmeticOperand::operate() returned float for operator ^; allowed: object, false or int
TypeError: ArithmeticOperand::operate() returned float for operator ~; allowed: object or int
--- what cannot be converted is refused by the declared type
TypeError: Weak::operate(): Return value must be of type object|int|float|false, string returned
TypeError: Weak::operate(): Return value must be of type object|int|float|false, array returned
TypeError: Weak::operate(): Return value must be of type object|int|float|false, null returned
--- leaks
0
450 300
int(0)
