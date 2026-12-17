--TEST--
numpower spike: the old value of op1 is released after the result is written, so a destructor sees the new value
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

/**
 * Where the destructors report. An operator that writes into its left operand drops the old value while the engine
 * still names the variable; the destructor of that old value runs there, and may read or reassign the variable.
 */
final class Seen
{
    /** What the destructor of an armed object does; set by each check. */
    public static ?Closure $act = null;
    /** What the destructor found in the variable. */
    public static string $found = '';
    /** Destructors of armed objects that have run. */
    public static int $fired = 0;

    public static function fire(): void
    {
        self::$fired++;
        (self::$act)();
    }
}

/** Where the destructors find a variable that the checks cannot name in a function: a property, a static, an array. */
final class Holder
{
    public $p = null;
    public static $sp = null;
    public static array $arr = [];
    public static ?Holder $obj = null;
}

/** An ArithmeticOperand that answers every operator with a new Cell, and runs the hook when an armed one dies. */
final class Cell extends ArithmeticOperand
{
    public function __construct(public int $n, public bool $armed = false)
    {
    }

    public function operate(Operator $op, mixed $other, bool $reflected): object|int|float|false
    {
        $by = is_int($other) ? $other : 0;
        return new Cell($op === Operator::Subtract ? $this->n - $by : $this->n + $by);
    }

    public function __destruct()
    {
        if ($this->armed) {
            Seen::fire();
        }
    }
}

/** A plain object that has a destructor and no operator handler of its own. */
final class Plain
{
    public function __construct(public bool $armed = false)
    {
    }

    public function __destruct()
    {
        if ($this->armed) {
            Seen::fire();
        }
    }
}

/** A value as one short word. */
function seen(mixed $value): string
{
    if ($value instanceof Cell) {
        return 'Cell(' . $value->n . ')';
    }
    if ($value instanceof NDArray) {
        return (string) $value;
    }
    return is_object($value) ? get_class($value) : (is_array($value) ? 'array' : var_export($value, true));
}

/** The hook for a variable of the global scope: report what it holds; with $reassign, then give it another value. */
function on_global(string $name, bool $reassign): Closure
{
    return function () use ($name, $reassign): void {
        Seen::$found = seen($GLOBALS[$name]);
        if ($reassign) {
            $GLOBALS[$name] = 'reassigned';
        }
    };
}

/** The hook for the property, the static property or the array element of Holder. */
function on_holder(string $where, bool $reassign): Closure
{
    return function () use ($where, $reassign): void {
        switch ($where) {
            case 'prop':
                Seen::$found = seen(Holder::$obj->p);
                if ($reassign) {
                    Holder::$obj->p = 'reassigned';
                }
                break;
            case 'static':
                Seen::$found = seen(Holder::$sp);
                if ($reassign) {
                    Holder::$sp = 'reassigned';
                }
                break;
            default:
                Seen::$found = seen(Holder::$arr[0]);
                if ($reassign) {
                    Holder::$arr[0] = 'reassigned';
                }
                break;
        }
    };
}

/**
 * Run $once $times times; $once returns a word. Print the label and every word with its count, then the number of
 * destructors that ran (one per call, when the destructor of the old value runs at all).
 */
function tally(string $label, int $times, callable $once): void
{
    $fired = Seen::$fired;
    $counts = [];
    for ($i = 0; $i < $times; $i++) {
        $word = $once();
        $counts[$word] = ($counts[$word] ?? 0) + 1;
    }
    ksort($counts);
    $parts = [];
    foreach ($counts as $word => $count) {
        $parts[] = $count . ' x ' . $word;
    }
    echo str_pad($label, 26), implode('; ', $parts), ' | destructors ', Seen::$fired - $fired, "\n";
}

function check_release_after_write(): void
{
    $times = 250;

    echo "--- ++ and -- on an ArithmeticOperand held by a variable: the destructor of the old object\n";
    foreach ([false, true] as $reassign) {
        $mode = $reassign ? 'reassigns' : 'reads';
        Seen::$act = on_global('g', $reassign);
        tally('++$g, ' . $mode, $times, function (): string {
            global $g;
            $g = new Cell(0, true);
            Seen::$found = 'not run';
            ++$g;
            return Seen::$found . ' -> ' . seen($g);
        });
        tally('--$g, ' . $mode, $times, function (): string {
            global $g;
            $g = new Cell(0, true);
            Seen::$found = 'not run';
            --$g;
            return Seen::$found . ' -> ' . seen($g);
        });
        tally('$o = $g++, ' . $mode, $times, function (): string {
            global $g;
            $g = new Cell(0, true);
            Seen::$found = 'not run';
            $old = $g++;
            $found = Seen::$found;
            $old = null;
            return $found . ' then ' . Seen::$found . ' -> ' . seen($g);
        });
    }

    echo "--- a compound assignment on an ArithmeticOperand\n";
    foreach ([false, true] as $reassign) {
        $mode = $reassign ? 'reassigns' : 'reads';
        Seen::$act = on_global('g', $reassign);
        tally('$g += 5, ' . $mode, $times, function (): string {
            global $g;
            $g = new Cell(0, true);
            Seen::$found = 'not run';
            $g += 5;
            return Seen::$found . ' -> ' . seen($g);
        });
        tally('$g -= 2, ' . $mode, $times, function (): string {
            global $g;
            $g = new Cell(0, true);
            Seen::$found = 'not run';
            $g -= 2;
            return Seen::$found . ' -> ' . seen($g);
        });
    }

    echo "--- the same through a property, a static property and an array element\n";
    Holder::$obj = new Holder();
    foreach ([false, true] as $reassign) {
        $mode = $reassign ? 'reassigns' : 'reads';
        Seen::$act = on_holder('prop', $reassign);
        tally('++$h->p, ' . $mode, $times, function (): string {
            Holder::$obj->p = new Cell(0, true);
            Seen::$found = 'not run';
            ++Holder::$obj->p;
            return Seen::$found . ' -> ' . seen(Holder::$obj->p);
        });
        tally('$h->p += 5, ' . $mode, $times, function (): string {
            Holder::$obj->p = new Cell(0, true);
            Seen::$found = 'not run';
            Holder::$obj->p += 5;
            return Seen::$found . ' -> ' . seen(Holder::$obj->p);
        });
        Seen::$act = on_holder('static', $reassign);
        tally('--H::$sp, ' . $mode, $times, function (): string {
            Holder::$sp = new Cell(0, true);
            Seen::$found = 'not run';
            --Holder::$sp;
            return Seen::$found . ' -> ' . seen(Holder::$sp);
        });
        tally('H::$sp -= 2, ' . $mode, $times, function (): string {
            Holder::$sp = new Cell(0, true);
            Seen::$found = 'not run';
            Holder::$sp -= 2;
            return Seen::$found . ' -> ' . seen(Holder::$sp);
        });
        Seen::$act = on_holder('element', $reassign);
        tally('++$a[0], ' . $mode, $times, function (): string {
            Holder::$arr = [new Cell(0, true)];
            Seen::$found = 'not run';
            ++Holder::$arr[0];
            return Seen::$found . ' -> ' . seen(Holder::$arr[0]);
        });
        tally('$a[0] += 5, ' . $mode, $times, function (): string {
            Holder::$arr = [new Cell(0, true)];
            Seen::$found = 'not run';
            Holder::$arr[0] += 5;
            return Seen::$found . ' -> ' . seen(Holder::$arr[0]);
        });
    }
    Holder::$obj = null;
    Holder::$sp = null;
    Holder::$arr = [];

    echo "--- reflected: an array or a plain object on the left of += with an ArithmeticOperand on the right\n";
    foreach ([false, true] as $reassign) {
        $mode = $reassign ? 'reassigns' : 'reads';
        Seen::$act = on_global('x', $reassign);
        tally('$arr += $ao, ' . $mode, $times, function (): string {
            global $x;
            $x = [new Plain(true)];
            Seen::$found = 'not run';
            $x += new Cell(7);
            return Seen::$found . ' -> ' . seen($x);
        });
        tally('$arr -= $ao, ' . $mode, $times, function (): string {
            global $x;
            $x = [1, new Plain(true), 3];
            Seen::$found = 'not run';
            $x -= new Cell(7);
            return Seen::$found . ' -> ' . seen($x);
        });
        tally('$obj += $ao, ' . $mode, $times, function (): string {
            global $x;
            $x = new Plain(true);
            Seen::$found = 'not run';
            $x += new Cell(7);
            return Seen::$found . ' -> ' . seen($x);
        });
        tally('$obj *= $ao, ' . $mode, $times, function (): string {
            global $x;
            $x = new Plain(true);
            Seen::$found = 'not run';
            $x *= new Cell(7);
            return Seen::$found . ' -> ' . seen($x);
        });
    }

    echo "--- controls: the NDArray handler\n";
    Seen::$act = null;
    tally('$s += $nd', $times, function (): string {
        $s = 5;
        $nd = new NDArray([1, 2]);
        $s += $nd;
        return seen($s);
    });
    tally('$s -= $nd (float)', $times, function (): string {
        $s = 10.5;
        $nd = new NDArray([1, 2]);
        $s -= $nd;
        return seen($s);
    });
    tally('$nd += $nd', $times, function (): string {
        $nd = new NDArray([1, 2]);
        $nd += $nd;
        return seen($nd);
    });
    echo 'objects kept by the controls: ', ops_t_leak(function () use ($times): void {
        for ($i = 0; $i < $times; $i++) {
            $s = 5;
            $nd = new NDArray([1, 2, 3]);
            $s += $nd;
            $nd += $nd;
            $t = $nd * 2;
            $u = $nd - $s;
        }
    }), "\n";
}

check_release_after_write();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- ++ and -- on an ArithmeticOperand held by a variable: the destructor of the old object
++$g, reads               250 x Cell(1) -> Cell(1) | destructors 250
--$g, reads               250 x Cell(-1) -> Cell(-1) | destructors 250
$o = $g++, reads          250 x not run then Cell(1) -> Cell(1) | destructors 250
++$g, reassigns           250 x Cell(1) -> 'reassigned' | destructors 250
--$g, reassigns           250 x Cell(-1) -> 'reassigned' | destructors 250
$o = $g++, reassigns      250 x not run then Cell(1) -> 'reassigned' | destructors 250
--- a compound assignment on an ArithmeticOperand
$g += 5, reads            250 x Cell(5) -> Cell(5) | destructors 250
$g -= 2, reads            250 x Cell(-2) -> Cell(-2) | destructors 250
$g += 5, reassigns        250 x Cell(5) -> 'reassigned' | destructors 250
$g -= 2, reassigns        250 x Cell(-2) -> 'reassigned' | destructors 250
--- the same through a property, a static property and an array element
++$h->p, reads            250 x Cell(1) -> Cell(1) | destructors 250
$h->p += 5, reads         250 x Cell(5) -> Cell(5) | destructors 250
--H::$sp, reads           250 x Cell(-1) -> Cell(-1) | destructors 250
H::$sp -= 2, reads        250 x Cell(-2) -> Cell(-2) | destructors 250
++$a[0], reads            250 x Cell(1) -> Cell(1) | destructors 250
$a[0] += 5, reads         250 x Cell(5) -> Cell(5) | destructors 250
++$h->p, reassigns        250 x Cell(1) -> 'reassigned' | destructors 250
$h->p += 5, reassigns     250 x Cell(5) -> 'reassigned' | destructors 250
--H::$sp, reassigns       250 x Cell(-1) -> 'reassigned' | destructors 250
H::$sp -= 2, reassigns    250 x Cell(-2) -> 'reassigned' | destructors 250
++$a[0], reassigns        250 x Cell(1) -> 'reassigned' | destructors 250
$a[0] += 5, reassigns     250 x Cell(5) -> 'reassigned' | destructors 250
--- reflected: an array or a plain object on the left of += with an ArithmeticOperand on the right
$arr += $ao, reads        250 x Cell(7) -> Cell(7) | destructors 250
$arr -= $ao, reads        250 x Cell(7) -> Cell(7) | destructors 250
$obj += $ao, reads        250 x Cell(7) -> Cell(7) | destructors 250
$obj *= $ao, reads        250 x Cell(7) -> Cell(7) | destructors 250
$arr += $ao, reassigns    250 x Cell(7) -> 'reassigned' | destructors 250
$arr -= $ao, reassigns    250 x Cell(7) -> 'reassigned' | destructors 250
$obj += $ao, reassigns    250 x Cell(7) -> 'reassigned' | destructors 250
$obj *= $ao, reassigns    250 x Cell(7) -> 'reassigned' | destructors 250
--- controls: the NDArray handler
$s += $nd                 250 x [6, 7] | destructors 0
$s -= $nd (float)         250 x [9.5, 8.5] | destructors 0
$nd += $nd                250 x [2, 4] | destructors 0
objects kept by the controls: 0
int(0)
