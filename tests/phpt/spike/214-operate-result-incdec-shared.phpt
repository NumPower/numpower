--TEST--
numpower spike: ++ and -- need an object from operate(), and an object that operate() returns must be a new one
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
 * An ArithmeticOperand whose result the test picks with $mode. The optimiser and the JIT take the object that an
 * overloaded operator returns for a new one that nothing else holds, and a debug PHP aborts when they free one that
 * is still held (the results 'prop', 'this' and 'other'); the other modes return objects that are new.
 */
final class Probe extends ArithmeticOperand
{
    public mixed $return = false;
    public string $mode = 'copy';
    public ?NDArray $cache = null;

    public function operate(Operator $op, mixed $other, bool $reflected): object|int|float|false
    {
        switch ($this->mode) {
            case 'prop':
                return $this->return;
            case 'this':
                return $this;
            case 'other':
                return $other;
            case 'cache':
                $this->cache = new NDArray([6, 6]);
                $made = $this->cache;
                return $made;
            case 'fresh':
                return new NDArray([1, 2]);
            case 'local':
                $local = new NDArray([3, 3]);
                return $local;
            case 'cloneThis':
                return clone $this;
            case 'cloneProp':
                return clone $this->return;
            case 'computed':
                $left = new NDArray([1, 1]);
                $right = new NDArray([2, 2]);
                return $left + $right;
            default:
                return is_object($this->return) ? clone $this->return : $this->return;
        }
    }
}

/** The places that a form finds its operand in: an untyped property, a typed one, and a static property. */
final class Slot
{
    public $plain;
    public ArithmeticOperand|NDArray|null $typed = null;
    public static $splain;
}

/**
 * The forms of ++ and -- on a variable and on a static property, each as post-increment, post-decrement,
 * pre-increment and pre-decrement (eight of the twelve opcodes; the property forms are in
 * 214-operate-result-incdec-props). The closure works on what the slot holds and returns the value of the expression;
 * the variable forms store the target back into the slot, also when the operation throws.
 *
 * @return array<string, Closure>
 */
function incdec_forms(): array
{
    return [
        '$v++' => function ($s) {
            $v = $s->plain;
            try {
                $r = $v++;
            } catch (\TypeError $e) {
                $s->plain = $v;
                throw $e;
            }
            $s->plain = $v;
            return $r;
        },
        '$v--' => function ($s) {
            $v = $s->plain;
            try {
                $r = $v--;
            } catch (\TypeError $e) {
                $s->plain = $v;
                throw $e;
            }
            $s->plain = $v;
            return $r;
        },
        '++$v' => function ($s) {
            $v = $s->plain;
            try {
                $r = ++$v;
            } catch (\TypeError $e) {
                $s->plain = $v;
                throw $e;
            }
            $s->plain = $v;
            return $r;
        },
        '--$v' => function ($s) {
            $v = $s->plain;
            try {
                $r = --$v;
            } catch (\TypeError $e) {
                $s->plain = $v;
                throw $e;
            }
            $s->plain = $v;
            return $r;
        },
        'S::$p++' => fn($s) => Slot::$splain++,
        'S::$p--' => fn($s) => Slot::$splain--,
        '++S::$p' => fn($s) => ++Slot::$splain,
        '--S::$p' => fn($s) => --Slot::$splain,
    ];
}

/**
 * The message of the exception that the handler threw. For ++ and -- the engine adds its own TypeError ("Cannot
 * increment ...") on top and keeps the handler's as the previous one.
 */
function innermost_message(\Throwable $e): string
{
    while ($e->getPrevious() !== null) {
        $e = $e->getPrevious();
    }
    return $e->getMessage();
}

/** The operator of a form of ++ and --, as the messages name it. */
function form_symbol(string $label): string
{
    return str_contains($label, '--') ? '--' : '++';
}

/**
 * Run one form with the three places of a Slot (the untyped and the typed property, the static property) all holding
 * $p. Returns [message of the TypeError or "ok", state, kind, text]: the state says whether the target ended as it
 * should (unchanged after a refusal; after a success exactly one place holds another object), the kind says what the
 * expression gave (the operand, as a post-increment does, or another object) and the text is the string form of
 * the object that the target holds now.
 */
function form_outcome(Closure $form, Probe $p): array
{
    $s = new Slot();
    $s->plain = $p;
    $s->typed = $p;
    Slot::$splain = $p;
    $error = null;
    $value = null;
    try {
        $value = $form($s);
    } catch (\TypeError $e) {
        $error = innermost_message($e);
    }
    $places = [$s->plain, $s->typed, Slot::$splain];
    Slot::$splain = null;
    $moved = [];
    foreach ($places as $place) {
        if ($place !== $p) {
            $moved[] = $place;
        }
    }
    if ($error !== null) {
        return [$error, $moved === [] ? 'unchanged' : 'CHANGED'];
    }
    $target = $moved[0] ?? null;
    $text = $target instanceof NDArray ? (string) $target : get_debug_type($target);
    $kind = $value === $p ? 'operand' : (is_object($value) ? 'new' : 'NOT-AN-OBJECT');
    return ['ok', count($moved) === 1 && is_object($target) ? 'moved' : 'MISPLACED', $kind, $text];
}

/** The word of an outcome for the grid: "ok" or "refused" (the refusal begins with $expectedStart), else the message. */
function outcome_word(array $outcome, string $expectedStart): string
{
    if ($outcome[0] === 'ok') {
        return $outcome[1] === 'moved' ? 'ok' : 'ok-but-' . $outcome[1];
    }
    $word = str_starts_with($outcome[0], $expectedStart) ? 'refused' : 'other: ' . $outcome[0];
    return $outcome[1] === 'unchanged' ? $word : $word . '-but-' . $outcome[1];
}

/** One line per form: what the handler does with an int, a float, false and an object as the result of ++ or --. */
function incdec_grid(NDArray $nd): array
{
    $p = new Probe();
    $values = ['int' => 7, 'float' => 2.5, 'false' => false, 'object' => $nd];
    $lines = [];
    foreach (incdec_forms() as $label => $form) {
        $row = [];
        foreach ($values as $name => $value) {
            $p->return = $value;
            $start = 'ArithmeticOperand::operate() returned ' . get_debug_type($value) . ' for operator '
                . form_symbol($label) . '; allowed: object';
            $row[] = $name . '=' . outcome_word(form_outcome($form, $p), $start);
        }
        $lines[] = str_pad($label, 10) . implode(' ', $row);
    }
    return $lines;
}

/**
 * The expressions that run an operator with the Probe, as [operator, closure over the probe, whether the other
 * operand is the array $nd]. Where it is not (an int, a float, nothing for ~), a result of 'other' is a number or
 * null, which is a different refusal.
 *
 * @return array<string, array{0: string, 1: Closure, 2: bool}>
 */
function operator_expressions(NDArray $nd): array
{
    return [
        '+' => ['+', fn(Probe $p) => $p + $nd, true],
        '-' => ['-', fn(Probe $p) => $p - $nd, true],
        '*' => ['*', fn(Probe $p) => $p * $nd, true],
        '/' => ['/', fn(Probe $p) => $p / $nd, true],
        '%' => ['%', fn(Probe $p) => $p % $nd, true],
        '**' => ['**', fn(Probe $p) => $p ** $nd, true],
        '<<' => ['<<', fn(Probe $p) => $p << $nd, true],
        '>>' => ['>>', fn(Probe $p) => $p >> $nd, true],
        '&' => ['&', fn(Probe $p) => $p & $nd, true],
        '|' => ['|', fn(Probe $p) => $p | $nd, true],
        '^' => ['^', fn(Probe $p) => $p ^ $nd, true],
        '~' => ['~', fn(Probe $p) => ~$p, false],
        'nd +' => ['+', fn(Probe $p) => $nd + $p, true],
        'nd -' => ['-', fn(Probe $p) => $nd - $p, true],
        'nd %' => ['%', fn(Probe $p) => $nd % $p, true],
        'tmp *' => ['*', fn(Probe $p) => ($nd + 1) * $p, true],
        '+ int' => ['+', fn(Probe $p) => $p + 3, false],
        '3 -' => ['-', fn(Probe $p) => 3 - $p, false],
        '* float' => ['*', fn(Probe $p) => $p * 2.5, false],
        '+=' => ['+', function (Probe $p) use ($nd) {
            $v = $p;
            $v += $nd;
            return $v;
        }, true],
        '-= int' => ['-', function (Probe $p) {
            $v = $p;
            $v -= 2;
            return $v;
        }, false],
        '%=' => ['%', function (Probe $p) use ($nd) {
            $v = $p;
            $v %= $nd;
            return $v;
        }, true],
        '$o->p *=' => ['*', function (Probe $p) use ($nd) {
            $o = new Slot();
            $o->plain = $p;
            $o->plain *= $nd;
            return $o->plain;
        }, true],
        '$o->t /=' => ['/', function (Probe $p) use ($nd) {
            $o = new Slot();
            $o->typed = $p;
            $o->typed /= $nd;
            return $o->typed;
        }, true],
        '$a[k] **=' => ['**', function (Probe $p) use ($nd) {
            $a = ['k' => $p];
            $a['k'] **= $nd;
            return $a['k'];
        }, true],
    ];
}

/** "ok" when the expression gave an object, "refused" for the TypeError of a shared object, else what happened. */
function shared_word(Closure $fn, Probe $p, string $symbol): string
{
    try {
        $value = $fn($p);
    } catch (\TypeError $e) {
        $expected = 'ArithmeticOperand::operate() must return a new object; return a clone (operator ' . $symbol . ')';
        return innermost_message($e) === $expected ? 'refused' : 'other: ' . innermost_message($e);
    }
    return is_object($value) ? 'ok' : 'NOT-AN-OBJECT: ' . get_debug_type($value);
}

/**
 * The grid of what the handler does with the result of each mode, by expression: the operators, then the forms of
 * ++ and --. 'other' is no result for the expressions whose other operand is not the array $nd (see
 * operator_expressions), and none for ++ and -- (the other operand is the int 1).
 *
 * @param list<string> $modes
 * @return list<string>
 */
function mode_grid(NDArray $nd, array $modes): array
{
    $p = new Probe();
    $p->return = $nd;
    $lines = [];
    foreach (operator_expressions($nd) as $label => [$symbol, $fn, $otherIsArray]) {
        $row = [];
        foreach ($modes as $mode) {
            $p->mode = $mode;
            $row[] = $mode . '=' . ($mode === 'other' && !$otherIsArray ? 'n/a' : shared_word($fn, $p, $symbol));
        }
        $lines[] = str_pad($label, 10) . implode(' ', $row);
        $p->cache = null;
    }
    foreach (incdec_forms() as $label => $form) {
        $expected = 'ArithmeticOperand::operate() must return a new object; return a clone (operator '
            . form_symbol($label) . ')';
        $row = [];
        foreach ($modes as $mode) {
            $p->mode = $mode;
            if ($mode === 'other') {
                $row[] = $mode . '=n/a';
                continue;
            }
            $outcome = form_outcome($form, $p);
            if ($outcome[0] === 'ok') {
                $word = $outcome[1] === 'moved' ? 'ok' : 'ok-but-' . $outcome[1];
            } else {
                $word = $outcome[0] === $expected ? 'refused' : 'other: ' . $outcome[0];
                $word = $outcome[1] === 'unchanged' ? $word : $word . '-but-' . $outcome[1];
            }
            $row[] = $mode . '=' . $word;
        }
        $lines[] = str_pad($label, 10) . implode(' ', $row);
        $p->cache = null;
    }
    return $lines;
}

/** Call the closure for its side effects only, so that the engine frees the result, as in a statement. */
function discard(Closure $fn, Probe $p): void
{
    $fn($p);
}

/** Like discard, with the TypeError of a refused result swallowed; returns how many were refused. */
function discard_refused(Closure $fn, Probe $p): int
{
    try {
        $fn($p);
    } catch (\TypeError $e) {
        return 1;
    }
    return 0;
}

/** An ArithmeticOperand whose operate() returns by reference: a new array, or the one that it holds. */
final class RefProbe extends ArithmeticOperand
{
    public NDArray $held;
    public bool $fresh = false;

    public function &operate(Operator $op, mixed $other, bool $reflected): object|int|float|false
    {
        if ($this->fresh) {
            $made = new NDArray([8, 9]);
            return $made;
        }
        return $this->held;
    }
}

const NEW_ONLY = ['fresh', 'local', 'cloneThis', 'cloneProp', 'computed'];

function check_incdec_and_shared(): void
{
    $nd = new NDArray([1, 2, 3]);
    $p = new Probe();

    echo "--- ++ and -- need an object: an int, a float and false are refused in every form, an object works\n";
    $p->return = $nd;
    foreach (incdec_grid($nd) as $line) {
        echo $line, "\n";
    }

    echo "--- the message of a refusal of ++ and --, and what is left behind\n";
    $forms = incdec_forms();
    foreach ([['$v++', 7], ['--$v', 2.5], ['++S::$p', false], ['S::$p--', 0], ['$v--', 1.5]] as [$label, $value]) {
        $p->return = $value;
        $outcome = form_outcome($forms[$label], $p);
        echo str_pad($label, 10), $outcome[0], ' | ', $outcome[1], "\n";
        $s = new Slot();
        $s->plain = $p;
        $s->typed = $p;
        Slot::$splain = $p;
        echo '          ', ops_t_chain(fn() => $forms[$label]($s)), "\n";
        Slot::$splain = null;
        unset($s);
    }

    echo "--- an object result of ++ and --: the target holds the new array, a post form gives back the operand\n";
    $p->return = new NDArray([5]);
    foreach ($forms as $label => $form) {
        $outcome = form_outcome($form, $p);
        $post = str_ends_with($label, '++') || str_ends_with($label, '--');
        $consistent = $outcome[0] === 'ok' && $outcome[1] === 'moved' && $outcome[3] === '[5]'
            && $outcome[2] === ($post ? 'operand' : 'new');
        echo str_pad($label, 10), $consistent ? 'consistent' : 'WRONG ' . implode(' ', $outcome), "\n";
    }

    echo "--- a shared result is refused: \$this, a property and the other operand, by expression\n";
    $p->return = $nd;
    foreach (mode_grid($nd, ['this', 'prop', 'other']) as $line) {
        echo $line, "\n";
    }

    echo "--- a result that is new is never refused: new, a local, clone of \$this, clone of a property, computed inside\n";
    foreach (mode_grid($nd, NEW_ONLY) as $line) {
        echo $line, "\n";
    }

    echo "--- the message of a refusal\n";
    $p->return = $nd;
    foreach (['this', 'prop', 'other'] as $mode) {
        $p->mode = $mode;
        echo str_pad($mode, 6), ops_t_msg(fn() => $p + $nd), "\n";
    }
    foreach (['this', 'prop'] as $mode) {
        $p->mode = $mode;
        echo str_pad($mode, 6), ops_t_chain(function () use ($p) {
            $v = $p;
            $v++;
        }), "\n";
        echo str_pad($mode, 6), ops_t_chain(function () use ($p) {
            $v = $p;
            --$v;
        }), "\n";
    }

    echo "--- a refusal changes nothing, and the object that was returned stays whole and usable\n";
    $p->mode = 'prop';
    $x = 'unchanged';
    echo ops_t_msg(function () use ($p, &$x) {
        $x = $p + 1;
    }), "\n";
    echo var_export($x, true), ' ', $nd, ' ', $nd + 1, ' ', var_export($p->return === $nd, true), "\n";
    $v = $p;
    echo ops_t_msg(function () use (&$v) {
        $v += 1;
    }), ' ', var_export($v === $p, true), ' ', $nd, "\n";
    $v = $p;
    echo ops_t_chain(function () use (&$v) {
        $v++;
    }), ' ', var_export($v === $p, true), ' ', $nd, "\n";
    unset($v);
    $p->mode = 'this';
    echo ops_t_msg(fn() => $p - $nd), ' ', var_export($p instanceof Probe, true), ' ', $p->mode, "\n";
    $p->mode = 'other';
    echo ops_t_msg(fn() => $nd * $p), ' ', $nd, ' ', $nd + 0, "\n";
    echo ops_t_msg(fn() => ($nd + 1) * $p), "\n";
    echo "the operator works again once it returns a new object\n";
    $p->mode = 'copy';
    $p->return = $nd;
    $r = $p + 1;
    echo $r, ' ', var_export($r === $nd, true), ' ', $nd, "\n";
    unset($r);
    $p->return = false;

    echo "--- an object that the operator keeps for itself is shared, one that it only made is not\n";
    $p->mode = 'cache';
    echo ops_t_msg(fn() => $p + 1), ' ', $p->cache, "\n";
    $p->cache = null;
    $p->mode = 'local';
    $r = $p + 1;
    echo $r, ' ', var_export($p->cache, true), "\n";
    unset($r);

    echo "--- operate() that returns by reference: a new array works, the array that the object holds is refused\n";
    $ref = new RefProbe();
    $ref->held = new NDArray([7, 7]);
    $ref->fresh = true;
    $r = $ref + 1;
    echo $r, ' ', var_export($r === $ref->held, true), "\n";
    $x = $ref;
    $x -= $nd;
    echo $x, "\n";
    unset($r, $x);
    $ref->fresh = false;
    echo ops_t_msg(fn() => $ref + 1), ' ', $ref->held, "\n";
    $x = $ref;
    echo ops_t_chain(function () use (&$x) {
        $x++;
    }), ' ', var_export($x === $ref, true), ' ', $ref->held, "\n";
    unset($x, $ref);

    echo "--- leaks\n";
    $p->return = $nd;
    foreach (array_merge(['this', 'prop', 'other', 'cache'], NEW_ONLY, ['copy']) as $mode) {
        $p->mode = $mode;
        $leak = ops_t_leak(function () use ($p, $nd) {
            foreach (operator_expressions($nd) as [, $fn]) {
                try {
                    $fn($p);
                } catch (\TypeError $e) {
                }
            }
            foreach (incdec_forms() as $form) {
                form_outcome($form, $p);
            }
            $v = $p;
            try {
                $v++;
            } catch (\TypeError $e) {
            }
            unset($e, $v);
            $p->cache = null;
        });
        echo str_pad($mode, 10), $leak, "\n";
    }

    // Repeated so that the tracing and the function JIT compile the closures and the loops, with the result thrown
    // away as well as used (the old code handed a shared result on and a debug PHP asserted). Every round must give
    // the grids of the first one.
    $p->return = $nd;
    $first = [incdec_grid($nd), mode_grid($nd, ['this', 'prop', 'other']), mode_grid($nd, NEW_ONLY)];
    $plus = fn(Probe $q) => $q + $nd;
    $minus = fn(Probe $q) => $nd - $q;
    $different = 0;
    $refused = 0;
    $discarded = 0;
    for ($i = 0; $i < 150; $i++) {
        $round = [incdec_grid($nd), mode_grid($nd, ['this', 'prop', 'other']), mode_grid($nd, NEW_ONLY)];
        if ($round !== $first) {
            $different++;
        }
        foreach (['this', 'prop', 'other'] as $mode) {
            $p->mode = $mode;
            $refused += discard_refused($plus, $p);
            $refused += discard_refused($minus, $p);
        }
        foreach (array_merge(NEW_ONLY, ['copy']) as $mode) {
            $p->mode = $mode;
            discard($plus, $p);
            discard($minus, $p);
            $discarded += 2;
        }
    }
    unset($plus, $minus);
    echo count($first[0]), ' ', count($first[1]), ' ', count($first[2]), ' ', $different, ' ', $refused, ' ', $discarded, "\n";
}

check_incdec_and_shared();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- ++ and -- need an object: an int, a float and false are refused in every form, an object works
$v++      int=refused float=refused false=refused object=ok
$v--      int=refused float=refused false=refused object=ok
++$v      int=refused float=refused false=refused object=ok
--$v      int=refused float=refused false=refused object=ok
S::$p++   int=refused float=refused false=refused object=ok
S::$p--   int=refused float=refused false=refused object=ok
++S::$p   int=refused float=refused false=refused object=ok
--S::$p   int=refused float=refused false=refused object=ok
--- the message of a refusal of ++ and --, and what is left behind
$v++      ArithmeticOperand::operate() returned int for operator ++; allowed: object (a variable keeps an object after ++ and --) | unchanged
          TypeError: Cannot increment Probe <- TypeError: ArithmeticOperand::operate() returned int for operator ++; allowed: object (a variable keeps an object after ++ and --)
--$v      ArithmeticOperand::operate() returned float for operator --; allowed: object (a variable keeps an object after ++ and --) | unchanged
          TypeError: Cannot decrement Probe <- TypeError: ArithmeticOperand::operate() returned float for operator --; allowed: object (a variable keeps an object after ++ and --)
++S::$p   ArithmeticOperand::operate() returned bool for operator ++; allowed: object (a variable keeps an object after ++ and --) | unchanged
          TypeError: Cannot increment Probe <- TypeError: ArithmeticOperand::operate() returned bool for operator ++; allowed: object (a variable keeps an object after ++ and --)
S::$p--   ArithmeticOperand::operate() returned int for operator --; allowed: object (a variable keeps an object after ++ and --) | unchanged
          TypeError: Cannot decrement Probe <- TypeError: ArithmeticOperand::operate() returned int for operator --; allowed: object (a variable keeps an object after ++ and --)
$v--      ArithmeticOperand::operate() returned float for operator --; allowed: object (a variable keeps an object after ++ and --) | unchanged
          TypeError: Cannot decrement Probe <- TypeError: ArithmeticOperand::operate() returned float for operator --; allowed: object (a variable keeps an object after ++ and --)
--- an object result of ++ and --: the target holds the new array, a post form gives back the operand
$v++      consistent
$v--      consistent
++$v      consistent
--$v      consistent
S::$p++   consistent
S::$p--   consistent
++S::$p   consistent
--S::$p   consistent
--- a shared result is refused: $this, a property and the other operand, by expression
+         this=refused prop=refused other=refused
-         this=refused prop=refused other=refused
*         this=refused prop=refused other=refused
/         this=refused prop=refused other=refused
%         this=refused prop=refused other=refused
**        this=refused prop=refused other=refused
<<        this=refused prop=refused other=refused
>>        this=refused prop=refused other=refused
&         this=refused prop=refused other=refused
|         this=refused prop=refused other=refused
^         this=refused prop=refused other=refused
~         this=refused prop=refused other=n/a
nd +      this=refused prop=refused other=refused
nd -      this=refused prop=refused other=refused
nd %      this=refused prop=refused other=refused
tmp *     this=refused prop=refused other=refused
+ int     this=refused prop=refused other=n/a
3 -       this=refused prop=refused other=n/a
* float   this=refused prop=refused other=n/a
+=        this=refused prop=refused other=refused
-= int    this=refused prop=refused other=n/a
%=        this=refused prop=refused other=refused
$o->p *=  this=refused prop=refused other=refused
$o->t /=  this=refused prop=refused other=refused
$a[k] **= this=refused prop=refused other=refused
$v++      this=refused prop=refused other=n/a
$v--      this=refused prop=refused other=n/a
++$v      this=refused prop=refused other=n/a
--$v      this=refused prop=refused other=n/a
S::$p++   this=refused prop=refused other=n/a
S::$p--   this=refused prop=refused other=n/a
++S::$p   this=refused prop=refused other=n/a
--S::$p   this=refused prop=refused other=n/a
--- a result that is new is never refused: new, a local, clone of $this, clone of a property, computed inside
+         fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
-         fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
*         fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
/         fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
%         fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
**        fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
<<        fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
>>        fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
&         fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
|         fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
^         fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
~         fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
nd +      fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
nd -      fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
nd %      fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
tmp *     fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
+ int     fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
3 -       fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
* float   fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
+=        fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
-= int    fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
%=        fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
$o->p *=  fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
$o->t /=  fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
$a[k] **= fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
$v++      fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
$v--      fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
++$v      fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
--$v      fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
S::$p++   fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
S::$p--   fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
++S::$p   fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
--S::$p   fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
--- the message of a refusal
this  TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator +)
prop  TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator +)
other TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator +)
this  TypeError: Cannot increment Probe <- TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator ++)
this  TypeError: Cannot decrement Probe <- TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator --)
prop  TypeError: Cannot increment Probe <- TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator ++)
prop  TypeError: Cannot decrement Probe <- TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator --)
--- a refusal changes nothing, and the object that was returned stays whole and usable
TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator +)
'unchanged' [1, 2, 3] [2, 3, 4] true
TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator +) true [1, 2, 3]
TypeError: Cannot increment Probe <- TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator ++) true [1, 2, 3]
TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator -) true this
TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator *) [1, 2, 3] [1, 2, 3]
TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator *)
the operator works again once it returns a new object
[1, 2, 3] false [1, 2, 3]
--- an object that the operator keeps for itself is shared, one that it only made is not
TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator +) [6, 6]
[3, 3] NULL
--- operate() that returns by reference: a new array works, the array that the object holds is refused
[8, 9] false
[8, 9]
TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator +) [7, 7]
TypeError: Cannot increment RefProbe <- TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator ++) true [7, 7]
--- leaks
this      0
prop      0
other     0
cache     0
fresh     0
local     0
cloneThis 0
cloneProp 0
computed  0
copy      0
8 33 33 0 900 1800
int(0)
