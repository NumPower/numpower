--TEST--
numpower spike: operate() may return only the result types of the operator, and a refusal leaks nothing
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#do-operation
References: none
--FILE--
<?php

declare(strict_types=1);

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';

use NumPower\ArithmeticOperand;
use NumPower\NDArray;
use NumPower\Operator;

/**
 * Returns what the test put in $return. The declared type is the one of the abstract method, so the engine
 * itself refuses a string, an array, null and true (this file is strict: a weak file would turn true into the int 1,
 * which 214-operate-result-weak covers); the handler refuses the rest of what the table excludes.
 */
final class Typed extends ArithmeticOperand
{
    public mixed $return = false;

    /**
     * An object result is a copy. The optimiser and the JIT take the object that an overloaded operator returns for
     * a new one that nothing else refers to, and free it on that assumption.
     */
    public function operate(Operator $op, mixed $other, bool $reflected): object|int|float|false
    {
        return is_object($this->return) ? clone $this->return : $this->return;
    }
}

/** A child that narrows the declared type to int. */
final class OnlyInt extends ArithmeticOperand
{
    public function operate(Operator $op, mixed $other, bool $reflected): int
    {
        return 4;
    }
}

/** A child that narrows the declared type to float. */
final class OnlyFloat extends ArithmeticOperand
{
    public function operate(Operator $op, mixed $other, bool $reflected): float
    {
        return 0.5;
    }
}

final class Box
{
    public $plain;
}

/**
 * Every expression of the table, as a closure that takes the operand. A float on the other side matters for
 * + - * / **, so those are written with a float, an int, an array, a numeric string and a bool.
 *
 * @return array<string, Closure>
 */
function expressions(NDArray $nd): array
{
    return [
        // + - * / ** with a PHP float on the other side: an int result is refused
        '+ 2.5' => fn(Typed $p) => $p + 2.5,
        '2.5 +' => fn(Typed $p) => 2.5 + $p,
        '- 2.5' => fn(Typed $p) => $p - 2.5,
        '2.5 -' => fn(Typed $p) => 2.5 - $p,
        '* 2.5' => fn(Typed $p) => $p * 2.5,
        '2.5 *' => fn(Typed $p) => 2.5 * $p,
        '/ 2.5' => fn(Typed $p) => $p / 2.5,
        '2.5 /' => fn(Typed $p) => 2.5 / $p,
        '** 2.5' => fn(Typed $p) => $p ** 2.5,
        '2.5 **' => fn(Typed $p) => 2.5 ** $p,
        '+ 2.0' => fn(Typed $p) => $p + 2.0,
        '+ NAN' => fn(Typed $p) => $p + NAN,
        // the same with something that is not a PHP float on the other side: every result of the group is allowed
        '+ 2' => fn(Typed $p) => $p + 2,
        '2 +' => fn(Typed $p) => 2 + $p,
        '- 2' => fn(Typed $p) => $p - 2,
        '2 -' => fn(Typed $p) => 2 - $p,
        '* 2' => fn(Typed $p) => $p * 2,
        '2 *' => fn(Typed $p) => 2 * $p,
        '/ 2' => fn(Typed $p) => $p / 2,
        '2 /' => fn(Typed $p) => 2 / $p,
        '** 2' => fn(Typed $p) => $p ** 2,
        '2 **' => fn(Typed $p) => 2 ** $p,
        '+ array' => fn(Typed $p) => $p + $nd,
        'array +' => fn(Typed $p) => $nd + $p,
        '- array' => fn(Typed $p) => $p - $nd,
        'array -' => fn(Typed $p) => $nd - $p,
        '* array' => fn(Typed $p) => $p * $nd,
        '** array' => fn(Typed $p) => $p ** $nd,
        '+ "2.5"' => fn(Typed $p) => $p + '2.5',
        '+ true' => fn(Typed $p) => $p + true,
        '* null' => fn(Typed $p) => $p * null,
        '+ operand' => fn(Typed $p) => $p + new Typed(),
        // % << >> & | ^: an int, false or an object; never a float
        '% 5' => fn(Typed $p) => $p % 5,
        '5 %' => fn(Typed $p) => 5 % $p,
        '% 2.5' => fn(Typed $p) => $p % 2.5,
        '<< 1' => fn(Typed $p) => $p << 1,
        '1 <<' => fn(Typed $p) => 1 << $p,
        '>> 1' => fn(Typed $p) => $p >> 1,
        '1 >>' => fn(Typed $p) => 1 >> $p,
        '& 5' => fn(Typed $p) => $p & 5,
        '5 &' => fn(Typed $p) => 5 & $p,
        '| 5' => fn(Typed $p) => $p | 5,
        '5 |' => fn(Typed $p) => 5 | $p,
        '^ 5' => fn(Typed $p) => $p ^ 5,
        '5 ^' => fn(Typed $p) => 5 ^ $p,
        '& array' => fn(Typed $p) => $p & $nd,
        '% array' => fn(Typed $p) => $nd % $p,
        // ~: an int or an object; neither false nor a float
        '~' => fn(Typed $p) => ~$p,
        // compound assignments
        '+= 2.5' => function (Typed $p) {
            $v = $p;
            $v += 2.5;
            return $v;
        },
        '2.5 -=' => function (Typed $p) {
            $v = 2.5;
            $v -= $p;
            return $v;
        },
        '*= 2' => function (Typed $p) {
            $v = $p;
            $v *= 2;
            return $v;
        },
        '%= 2.5' => function (Typed $p) {
            $v = $p;
            $v %= 2.5;
            return $v;
        },
    ];
}

/** "ok" when the expression produced a value, "refused" when the handler refused the result, else the message. */
function cell(Closure $fn, Typed $p, mixed $value): string
{
    $p->return = $value;
    try {
        $fn($p);
    } catch (\TypeError $e) {
        if (str_starts_with($e->getMessage(), 'ArithmeticOperand::operate() returned ')) {
            return 'refused';
        }
        return 'other: ' . $e->getMessage();
    }
    return 'ok';
}

/** One line per expression: what the handler does with an int, a float, false and an object as the result. */
function grid(NDArray $nd): array
{
    $p = new Typed();
    $values = ['int' => 7, 'float' => 2.5, 'false' => false, 'object' => $nd];
    $lines = [];
    foreach (expressions($nd) as $label => $fn) {
        $row = [];
        foreach ($values as $name => $value) {
            $row[] = $name . '=' . cell($fn, $p, $value);
        }
        $lines[] = str_pad($label, 10) . implode(' ', $row);
    }
    return $lines;
}

/** The type word of the engine's refusal of a result of the declared type, or the whole message. */
function engine_word(Closure $fn, Typed $p, mixed $value): string
{
    $p->return = $value;
    try {
        $fn($p);
    } catch (\TypeError $e) {
        $prefix = 'Typed::operate(): Return value must be of type object|int|float|false, ';
        $message = $e->getMessage();
        if (str_starts_with($message, $prefix) && str_ends_with($message, ' returned')) {
            return substr($message, strlen($prefix), -strlen(' returned'));
        }
        return $message;
    }
    return 'no exception';
}

/**
 * ++ and -- in their four forms on an ArithmeticOperand whose operate() returns a new array object. The optimiser
 * models the variable after ++ or -- on an object as still an object, so an object is the one result used here.
 */
function incdec_objects(Typed $p): string
{
    $p->return = new NDArray([5]);
    $words = [];
    $v = $p;
    $v++;
    $words[] = get_debug_type($v);
    $v = $p;
    $v--;
    $words[] = get_debug_type($v);
    $v = $p;
    ++$v;
    $words[] = get_debug_type($v);
    $v = $p;
    --$v;
    $words[] = get_debug_type($v);
    return implode(' ', $words);
}

function check_result_types(): void
{
    $nd = new NDArray([1, 2, 3]);
    $p = new Typed();

    echo "--- the declared type of operate() refuses a string, an array, null and true in every operator\n";
    $operators = [
        '+' => fn(Typed $p) => $p + 1,
        '-' => fn(Typed $p) => $p - 1,
        '*' => fn(Typed $p) => $p * 1,
        '/' => fn(Typed $p) => $p / 1,
        '%' => fn(Typed $p) => $p % 1,
        '**' => fn(Typed $p) => $p ** 1,
        '<<' => fn(Typed $p) => $p << 1,
        '>>' => fn(Typed $p) => $p >> 1,
        '&' => fn(Typed $p) => $p & 1,
        '|' => fn(Typed $p) => $p | 1,
        '^' => fn(Typed $p) => $p ^ 1,
        '~' => fn(Typed $p) => ~$p,
    ];
    $bad = ['string' => 'text', 'array' => [1], 'null' => null, 'true' => true];
    foreach ($operators as $symbol => $fn) {
        $words = [];
        foreach ($bad as $name => $value) {
            $words[] = $name . '=' . engine_word($fn, $p, $value);
        }
        echo str_pad($symbol, 3), implode(' ', $words), "\n";
    }

    echo "--- what the handler allows, by expression and result\n";
    foreach (grid($nd) as $line) {
        echo $line, "\n";
    }

    echo "--- the message of a refusal\n";
    $messages = [
        [7, fn(Typed $p) => $p + 2.5],
        [7, fn(Typed $p) => 1.5 ** $p],
        [2.5, fn(Typed $p) => $p % 5],
        [2.5, fn(Typed $p) => $p << 1],
        [false, fn(Typed $p) => ~$p],
        [2.5, fn(Typed $p) => ~$p],
    ];
    foreach ($messages as [$value, $fn]) {
        $p->return = $value;
        echo ops_t_msg(fn() => $fn($p)), "\n";
    }

    echo "--- a refused operation produces no value and changes nothing\n";
    $p->return = 7;
    $x = 'unchanged';
    echo ops_t_msg(function () use ($p, &$x) {
        $x = $p + 2.5;
    }), ' ', var_export($x, true), "\n";
    $p->return = false;
    $x = 'unchanged';
    echo ops_t_msg(function () use ($p, &$x) {
        $x = ~$p;
    }), ' ', var_export($x, true), "\n";
    $p->return = 7;
    $v = $p;
    echo ops_t_msg(function () use (&$v) {
        $v *= 2.5;
    }), ' ', var_export($v === $p, true), "\n";
    $d = 1.5;
    echo ops_t_msg(function () use (&$d, $p) {
        $d -= $p;
    }), ' ', var_export($d, true), "\n";
    $box = new Box();
    $box->plain = $p;
    echo ops_t_msg(function () use ($box) {
        $box->plain /= 4.0;
    }), ' ', var_export($box->plain === $p, true), "\n";
    $arr = ['k' => $p];
    echo ops_t_msg(function () use (&$arr) {
        $arr['k'] **= 0.5;
    }), ' ', var_export($arr['k'] === $p, true), "\n";
    unset($v, $box, $arr);

    echo "--- ++ and -- hand the variable the array object that operate() returned\n";
    echo incdec_objects($p), "\n";

    echo "--- a child that narrows the declared type\n";
    $int = new OnlyInt();
    $float = new OnlyFloat();
    var_dump($int + 2, $int + new NDArray([1]), $int % 2.5, ~$int, $float + 2, $float * 2.5);
    echo ops_t_msg(fn() => $int + 2.5), "\n";
    echo ops_t_msg(fn() => 2.5 * $int), "\n";
    echo ops_t_msg(fn() => $float % 2), "\n";
    echo ops_t_msg(fn() => $float << 2), "\n";
    echo ops_t_msg(fn() => ~$float), "\n";

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($nd) {
        grid($nd);
        $p = new Typed();
        $p->return = new NDArray([4, 4]);
        $p + 1;
        $p - 2.5;
        $q = $p;
        $q += 1;
        $q -= 1.5;
        $p->return = 3;
        try {
            $p + 2.5;
        } catch (\TypeError $e) {
        }
        unset($e);
    }), "\n";

    // Repeated so that the tracing JIT compiles the closures and the loops; a debug PHP asserted here on a result
    // type that the optimiser does not model. Every round must give the table of the first one.
    $first = grid($nd);
    $first_incdec = incdec_objects($p);
    $different = 0;
    $refused = 0;
    for ($i = 0; $i < 200; $i++) {
        if (grid($nd) !== $first || incdec_objects($p) !== $first_incdec) {
            $different++;
        }
        foreach ($operators as $fn) {
            $p->return = 'text';
            try {
                $fn($p);
            } catch (\TypeError $e) {
                $refused++;
            }
        }
    }
    unset($e);
    echo count($first), ' ', $different, ' ', $refused, "\n";
}

check_result_types();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- the declared type of operate() refuses a string, an array, null and true in every operator
+  string=string array=array null=null true=true
-  string=string array=array null=null true=true
*  string=string array=array null=null true=true
/  string=string array=array null=null true=true
%  string=string array=array null=null true=true
** string=string array=array null=null true=true
<< string=string array=array null=null true=true
>> string=string array=array null=null true=true
&  string=string array=array null=null true=true
|  string=string array=array null=null true=true
^  string=string array=array null=null true=true
~  string=string array=array null=null true=true
--- what the handler allows, by expression and result
+ 2.5     int=refused float=ok false=ok object=ok
2.5 +     int=refused float=ok false=ok object=ok
- 2.5     int=refused float=ok false=ok object=ok
2.5 -     int=refused float=ok false=ok object=ok
* 2.5     int=refused float=ok false=ok object=ok
2.5 *     int=refused float=ok false=ok object=ok
/ 2.5     int=refused float=ok false=ok object=ok
2.5 /     int=refused float=ok false=ok object=ok
** 2.5    int=refused float=ok false=ok object=ok
2.5 **    int=refused float=ok false=ok object=ok
+ 2.0     int=refused float=ok false=ok object=ok
+ NAN     int=refused float=ok false=ok object=ok
+ 2       int=ok float=ok false=ok object=ok
2 +       int=ok float=ok false=ok object=ok
- 2       int=ok float=ok false=ok object=ok
2 -       int=ok float=ok false=ok object=ok
* 2       int=ok float=ok false=ok object=ok
2 *       int=ok float=ok false=ok object=ok
/ 2       int=ok float=ok false=ok object=ok
2 /       int=ok float=ok false=ok object=ok
** 2      int=ok float=ok false=ok object=ok
2 **      int=ok float=ok false=ok object=ok
+ array   int=ok float=ok false=ok object=ok
array +   int=ok float=ok false=ok object=ok
- array   int=ok float=ok false=ok object=ok
array -   int=ok float=ok false=ok object=ok
* array   int=ok float=ok false=ok object=ok
** array  int=ok float=ok false=ok object=ok
+ "2.5"   int=ok float=ok false=ok object=ok
+ true    int=ok float=ok false=ok object=ok
* null    int=ok float=ok false=ok object=ok
+ operand int=ok float=ok false=ok object=ok
% 5       int=ok float=refused false=ok object=ok
5 %       int=ok float=refused false=ok object=ok
% 2.5     int=ok float=refused false=ok object=ok
<< 1      int=ok float=refused false=ok object=ok
1 <<      int=ok float=refused false=ok object=ok
>> 1      int=ok float=refused false=ok object=ok
1 >>      int=ok float=refused false=ok object=ok
& 5       int=ok float=refused false=ok object=ok
5 &       int=ok float=refused false=ok object=ok
| 5       int=ok float=refused false=ok object=ok
5 |       int=ok float=refused false=ok object=ok
^ 5       int=ok float=refused false=ok object=ok
5 ^       int=ok float=refused false=ok object=ok
& array   int=ok float=refused false=ok object=ok
% array   int=ok float=refused false=ok object=ok
~         int=ok float=refused false=refused object=ok
+= 2.5    int=refused float=ok false=ok object=ok
2.5 -=    int=refused float=ok false=ok object=ok
*= 2      int=ok float=ok false=ok object=ok
%= 2.5    int=ok float=refused false=ok object=ok
--- the message of a refusal
TypeError: ArithmeticOperand::operate() returned int for operator +; allowed: object, false or float (the other operand is a float)
TypeError: ArithmeticOperand::operate() returned int for operator **; allowed: object, false or float (the other operand is a float)
TypeError: ArithmeticOperand::operate() returned float for operator %; allowed: object, false or int
TypeError: ArithmeticOperand::operate() returned float for operator <<; allowed: object, false or int
TypeError: ArithmeticOperand::operate() returned bool for operator ~; allowed: object or int
TypeError: ArithmeticOperand::operate() returned float for operator ~; allowed: object or int
--- a refused operation produces no value and changes nothing
TypeError: ArithmeticOperand::operate() returned int for operator +; allowed: object, false or float (the other operand is a float) 'unchanged'
TypeError: ArithmeticOperand::operate() returned bool for operator ~; allowed: object or int 'unchanged'
TypeError: ArithmeticOperand::operate() returned int for operator *; allowed: object, false or float (the other operand is a float) true
TypeError: ArithmeticOperand::operate() returned int for operator -; allowed: object, false or float (the other operand is a float) 1.5
TypeError: ArithmeticOperand::operate() returned int for operator /; allowed: object, false or float (the other operand is a float) true
TypeError: ArithmeticOperand::operate() returned int for operator **; allowed: object, false or float (the other operand is a float) true
--- ++ and -- hand the variable the array object that operate() returned
NumPower\NDArray NumPower\NDArray NumPower\NDArray NumPower\NDArray
--- a child that narrows the declared type
int(4)
int(4)
int(4)
int(4)
float(0.5)
float(0.5)
TypeError: ArithmeticOperand::operate() returned int for operator +; allowed: object, false or float (the other operand is a float)
TypeError: ArithmeticOperand::operate() returned int for operator *; allowed: object, false or float (the other operand is a float)
TypeError: ArithmeticOperand::operate() returned float for operator %; allowed: object, false or int
TypeError: ArithmeticOperand::operate() returned float for operator <<; allowed: object, false or int
TypeError: ArithmeticOperand::operate() returned float for operator ~; allowed: object or int
--- leaks
0
52 0 2400
int(0)
