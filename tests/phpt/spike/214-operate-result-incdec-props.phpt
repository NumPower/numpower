--TEST--
numpower spike: ++ and -- of a property (untyped and typed) need an object from operate(), and it must be a new one
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#do-operation
References: none
--SKIPIF--
<?php
if (!extension_loaded('numpower')) {
    die('skip numpower is not loaded');
}
--FILE--
<?php

declare(strict_types=1);

// The function JIT of some PHP releases calls its helper for ++ and -- of a property without storing the current
// opline: seen on 8.4.26 and 8.4.27, and on 8.5.11 and 8.5.12; none was seen on 8.4.28, 8.5.13 or 8.6.0 (the module
// refuses to start on the earlier releases, and PHP 8.3, which has the defect in every release, is not supported). The
// handler then sees an older opline of the same function, or none, and classifies ++ and -- without it
// (spike_is_incdec). When the handler throws for a property ++ or --, the tracing JIT of 8.4.26 and 8.4.27 leaks an
// object, and on 8.5.11 and 8.5.12 the engine faults while the handler builds its exception in a frame whose opline is
// NULL. These are defects of those PHP releases, not of the extension. 214-operate-result-incdec-shared covers the
// other forms (a variable and a static property).

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';

use NumPower\ArithmeticOperand;
use NumPower\NDArray;
use NumPower\Operator;

/**
 * An ArithmeticOperand whose result the test picks with $mode. 'prop' and 'this' return an object that something else
 * holds, which the handler refuses; the other modes return objects that are new.
 */
final class Probe extends ArithmeticOperand
{
    public mixed $return = false;
    public string $mode = 'copy';

    public function operate(Operator $op, mixed $other, bool $reflected): object|int|float|false
    {
        switch ($this->mode) {
            case 'prop':
                return $this->return;
            case 'this':
                return $this;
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

/** The places that a form finds its operand in: an untyped property and a typed one. */
final class Slot
{
    public $plain;
    public ArithmeticOperand|NDArray|null $typed = null;
}

/**
 * The forms of ++ and -- on a property, untyped and typed, each as post-increment, post-decrement, pre-increment and
 * pre-decrement (the four opcodes ZEND_POST_INC_OBJ, ZEND_POST_DEC_OBJ, ZEND_PRE_INC_OBJ and ZEND_PRE_DEC_OBJ). The
 * closure returns the value of the expression. Its parameter is untyped so that the JIT does not know the class.
 *
 * @return array<string, Closure>
 */
function property_forms(): array
{
    return [
        '$o->p++' => fn($s) => $s->plain++,
        '$o->p--' => fn($s) => $s->plain--,
        '++$o->p' => fn($s) => ++$s->plain,
        '--$o->p' => fn($s) => --$s->plain,
        '$o->t++' => fn($s) => $s->typed++,
        '$o->t--' => fn($s) => $s->typed--,
        '++$o->t' => fn($s) => ++$s->typed,
        '--$o->t' => fn($s) => --$s->typed,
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

/** The operator of a form, as the messages name it. */
function form_symbol(string $label): string
{
    return str_contains($label, '--') ? '--' : '++';
}

/**
 * Run one form on a slot whose two properties hold $p. Returns [message of the TypeError or "ok", state, kind, text]:
 * the state says whether the target ended as it should (unchanged after a refusal; after a success exactly one
 * property holds another object), the kind says what the expression gave (the operand, as a post-increment does, or
 * another object) and the text is the string form of the object that the target holds now.
 */
function form_outcome(Closure $form, Probe $p): array
{
    $s = new Slot();
    $s->plain = $p;
    $s->typed = $p;
    $error = null;
    $value = null;
    try {
        $value = $form($s);
    } catch (\TypeError $e) {
        $error = innermost_message($e);
    }
    $moved = [];
    foreach ([$s->plain, $s->typed] as $place) {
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

/** "ok", "refused" (the refusal begins with $expectedStart), or the message; plus the state when it is not the right one. */
function outcome_word(array $outcome, string $expectedStart): string
{
    if ($outcome[0] === 'ok') {
        return $outcome[1] === 'moved' ? 'ok' : 'ok-but-' . $outcome[1];
    }
    $word = str_starts_with($outcome[0], $expectedStart) ? 'refused' : 'other: ' . $outcome[0];
    return $outcome[1] === 'unchanged' ? $word : $word . '-but-' . $outcome[1];
}

/** One line per form: what the handler does with an int, a float, false and an object as the result of ++ or --. */
function type_grid(NDArray $nd): array
{
    $p = new Probe();
    $values = ['int' => 7, 'float' => 2.5, 'false' => false, 'object' => $nd];
    $lines = [];
    foreach (property_forms() as $label => $form) {
        $row = [];
        foreach ($values as $name => $value) {
            $p->return = $value;
            $start = 'ArithmeticOperand::operate() returned ' . get_debug_type($value) . ' for operator '
                . form_symbol($label) . '; allowed: object';
            $row[] = $name . '=' . outcome_word(form_outcome($form, $p), $start);
        }
        $lines[] = str_pad($label, 9) . implode(' ', $row);
    }
    return $lines;
}

/** One line per form: what the handler does with each mode as the result ("refused" is the refusal of a shared object). */
function mode_grid(NDArray $nd, array $modes): array
{
    $p = new Probe();
    $p->return = $nd;
    $lines = [];
    foreach (property_forms() as $label => $form) {
        $expected = 'ArithmeticOperand::operate() must return a new object; return a clone (operator '
            . form_symbol($label) . ')';
        $row = [];
        foreach ($modes as $mode) {
            $p->mode = $mode;
            $outcome = form_outcome($form, $p);
            if ($outcome[0] === 'ok') {
                $word = $outcome[1] === 'moved' ? 'ok' : 'ok-but-' . $outcome[1];
            } else {
                $word = $outcome[0] === $expected ? 'refused' : 'other: ' . $outcome[0];
                $word = $outcome[1] === 'unchanged' ? $word : $word . '-but-' . $outcome[1];
            }
            $row[] = $mode . '=' . $word;
        }
        $lines[] = str_pad($label, 9) . implode(' ', $row);
    }
    return $lines;
}

const SHARED = ['this', 'prop'];
const NEW_ONLY = ['fresh', 'local', 'cloneThis', 'cloneProp', 'computed'];

function check_property_forms(): void
{
    $nd = new NDArray([1, 2, 3]);
    $p = new Probe();

    echo "--- ++ and -- of a property need an object: an int, a float and false are refused in every form\n";
    $p->return = $nd;
    foreach (type_grid($nd) as $line) {
        echo $line, "\n";
    }

    echo "--- the message of a refusal, and what is left behind\n";
    $forms = property_forms();
    foreach ([['$o->p++', 7], ['--$o->p', 2.5], ['++$o->t', false], ['$o->t--', 0]] as [$label, $value]) {
        $p->return = $value;
        $outcome = form_outcome($forms[$label], $p);
        echo str_pad($label, 9), $outcome[0], ' | ', $outcome[1], "\n";
        $s = new Slot();
        $s->plain = $p;
        $s->typed = $p;
        echo '         ', ops_t_chain(fn() => $forms[$label]($s)), "\n";
        unset($s);
    }

    echo "--- an object result: the property holds the new array, a post form gives back the operand\n";
    $p->return = new NDArray([5]);
    foreach ($forms as $label => $form) {
        $outcome = form_outcome($form, $p);
        $post = str_ends_with($label, '++') || str_ends_with($label, '--');
        $consistent = $outcome[0] === 'ok' && $outcome[1] === 'moved' && $outcome[3] === '[5]'
            && $outcome[2] === ($post ? 'operand' : 'new');
        echo str_pad($label, 9), $consistent ? 'consistent' : 'WRONG ' . implode(' ', $outcome), "\n";
    }

    echo "--- a shared result is refused: \$this and a property\n";
    $p->return = $nd;
    foreach (mode_grid($nd, SHARED) as $line) {
        echo $line, "\n";
    }

    echo "--- a result that is new is never refused\n";
    foreach (mode_grid($nd, NEW_ONLY) as $line) {
        echo $line, "\n";
    }

    echo "--- a refusal changes nothing, and the object that was returned stays whole and usable\n";
    $p->mode = 'prop';
    $p->return = $nd;
    $o = new Slot();
    $o->plain = $p;
    echo ops_t_chain(function () use ($o) {
        $o->plain++;
    }), ' ', var_export($o->plain === $p, true), ' ', $nd, ' ', $nd + 1, "\n";
    $p->mode = 'this';
    echo ops_t_chain(function () use ($o) {
        --$o->plain;
    }), ' ', var_export($o->plain === $p, true), "\n";
    $p->mode = 'copy';
    $o->plain++;
    echo $o->plain, ' ', var_export($o->plain === $p, true), ' ', $nd, "\n";
    unset($o);

    echo "--- leaks\n";
    $p->return = $nd;
    foreach (array_merge(SHARED, NEW_ONLY, ['copy']) as $mode) {
        $p->mode = $mode;
        $leak = ops_t_leak(function () use ($p) {
            foreach (property_forms() as $form) {
                form_outcome($form, $p);
            }
        });
        echo str_pad($mode, 10), $leak, "\n";
    }

    // Repeated so that the tracing and the function JIT compile the closures and the loops. Every round must give the
    // grids of the first one.
    $p->return = $nd;
    $first = [type_grid($nd), mode_grid($nd, SHARED), mode_grid($nd, NEW_ONLY)];
    $different = 0;
    for ($i = 0; $i < 150; $i++) {
        if ([type_grid($nd), mode_grid($nd, SHARED), mode_grid($nd, NEW_ONLY)] !== $first) {
            $different++;
        }
    }
    echo count($first[0]), ' ', count($first[1]), ' ', count($first[2]), ' ', $different, "\n";
}

check_property_forms();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- ++ and -- of a property need an object: an int, a float and false are refused in every form
$o->p++  int=refused float=refused false=refused object=ok
$o->p--  int=refused float=refused false=refused object=ok
++$o->p  int=refused float=refused false=refused object=ok
--$o->p  int=refused float=refused false=refused object=ok
$o->t++  int=refused float=refused false=refused object=ok
$o->t--  int=refused float=refused false=refused object=ok
++$o->t  int=refused float=refused false=refused object=ok
--$o->t  int=refused float=refused false=refused object=ok
--- the message of a refusal, and what is left behind
$o->p++  ArithmeticOperand::operate() returned int for operator ++; allowed: object (a variable keeps an object after ++ and --) | unchanged
         TypeError: Cannot increment Probe <- TypeError: ArithmeticOperand::operate() returned int for operator ++; allowed: object (a variable keeps an object after ++ and --)
--$o->p  ArithmeticOperand::operate() returned float for operator --; allowed: object (a variable keeps an object after ++ and --) | unchanged
         TypeError: Cannot decrement Probe <- TypeError: ArithmeticOperand::operate() returned float for operator --; allowed: object (a variable keeps an object after ++ and --)
++$o->t  ArithmeticOperand::operate() returned bool for operator ++; allowed: object (a variable keeps an object after ++ and --) | unchanged
         TypeError: Cannot increment Probe <- TypeError: ArithmeticOperand::operate() returned bool for operator ++; allowed: object (a variable keeps an object after ++ and --)
$o->t--  ArithmeticOperand::operate() returned int for operator --; allowed: object (a variable keeps an object after ++ and --) | unchanged
         TypeError: Cannot decrement Probe <- TypeError: ArithmeticOperand::operate() returned int for operator --; allowed: object (a variable keeps an object after ++ and --)
--- an object result: the property holds the new array, a post form gives back the operand
$o->p++  consistent
$o->p--  consistent
++$o->p  consistent
--$o->p  consistent
$o->t++  consistent
$o->t--  consistent
++$o->t  consistent
--$o->t  consistent
--- a shared result is refused: $this and a property
$o->p++  this=refused prop=refused
$o->p--  this=refused prop=refused
++$o->p  this=refused prop=refused
--$o->p  this=refused prop=refused
$o->t++  this=refused prop=refused
$o->t--  this=refused prop=refused
++$o->t  this=refused prop=refused
--$o->t  this=refused prop=refused
--- a result that is new is never refused
$o->p++  fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
$o->p--  fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
++$o->p  fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
--$o->p  fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
$o->t++  fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
$o->t--  fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
++$o->t  fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
--$o->t  fresh=ok local=ok cloneThis=ok cloneProp=ok computed=ok
--- a refusal changes nothing, and the object that was returned stays whole and usable
TypeError: Cannot increment Probe <- TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator ++) true [1, 2, 3] [2, 3, 4]
TypeError: Cannot decrement Probe <- TypeError: ArithmeticOperand::operate() must return a new object; return a clone (operator --) true
[1, 2, 3] false [1, 2, 3]
--- leaks
this      0
prop      0
fresh     0
local     0
cloneThis 0
cloneProp 0
computed  0
copy      0
8 8 8 0
int(0)
