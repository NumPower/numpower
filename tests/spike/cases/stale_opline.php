<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * Can EX(opline) be stale inside do_operation, and what does a stale opline name?
 *
 * The function JIT of some PHP releases (seen on 8.4.26 and 8.4.27, 8.5.11 and 8.5.12; not on 8.4.28, 8.5.13 or
 * 8.6.0, the first supported releases; PHP 8.3, no longer supported, showed it on 8.3.35 and 8.3.37) calls its helper
 * for ++ and -- of a property without storing the opline; the handler then sees an older opline of the same
 * function, or none (NULL). This case runs `$s->p++` and `$s->p--` on an NDArray
 * property, in a function whose parameter is typed and in one whose parameter is not, directly after a statement that
 * leaves a known opline behind: nothing, an ASSIGN_OP with the same operator or another one, a plain binary operation
 * (assigned or not), and the dimension, property and static property forms of compound assignment.
 *
 * For each variant it reports what the operation did (threw a \TypeError, as it must, or went through silently,
 * in place or on a new array) together with the probe records, from which the runner reads the opline that was
 * seen and the slot facts. Open check S1; the answer feeds the identity guard of the in-place trigger and of
 * the elision predicate.
 *
 * The functions are written to a temporary file and included, so that opcache (and the JIT) compile them like
 * any other file of the script.
 */

declare(strict_types=1);

use NumPower\NDArray;

require __DIR__ . '/common.php';

sp_probe_ready('stale_opline');

final class StaleSlot
{
    public $p;
    public $q;
    public static $sq;
}

/**
 * The statement that runs before the increment: the opline it leaves behind is the one a stale read would find. $d
 * is a list that holds an NDArray, $t an object whose property q holds one. {target} stands for the thing that
 * is incremented, {e} for the increment itself.
 */
const STALE_BEFORE = [
    'none' => '',
    'same' => '{target} += $y;',
    'assign_other' => '$x *= $y;',
    'assign_sub' => '$x -= $y;',
    'assign_used' => '$w = ($x += $y);',
    'binary_mul' => '$z = $x * $y;',
    'binary_add' => '$z = $x + $y;',
    'expr_mul' => '$x * $y;',
    'expr_add' => '$x + $y;',
    'dim_op' => '$d[0] += $y;',
    'obj_op' => '$t->q += $y;',
    'static_op' => 'StaleSlot::$sq += $y;',
    // The increment inside an expression, right after an operation whose result is used.
    'inline_mul' => '$w = ($x * $y) + {e};',
    'inline_assign_op' => '$w = ($x += $y) + {e};',
    'inline_assign_mul' => '$w = ($x *= $y) + {e};',
    'inline_dim_op' => '$w = ($d[0] += $y) + {e};',
    'inline_obj_op' => '$w = ($t->q += $y) + {e};',
];

/** What is incremented. Every target but the property of $s is tried with the shorter list of statements below. */
const STALE_TARGETS = [
    'prop' => '$s->p',
    'cv' => '$x',
    'dim' => '$d[0]',
    'obj' => '$t->q',
    'static' => 'StaleSlot::$sq',
];

/** The statements run before the increment of the other targets. */
const STALE_SHORT_BEFORE = ['none', 'same', 'assign_other', 'binary_add', 'expr_mul'];

/** The parameter type of $s: a class type lets the JIT know the class of $s->p. */
const STALE_KINDS = ['typed' => 'StaleSlot ', 'untyped' => ''];
const STALE_STEPS = ['inc' => '++', 'dec' => '--'];

/**
 * Whether the increment sits in a try block of its own function. The JIT needs the opline inside a try block (the
 * handler of an exception must find it), so the variant without one is the one that can show a stale opline; the
 * exception is then caught by the caller.
 */
const STALE_TRY = ['notry' => false, 'try' => true];

/** Every variant: [name, parameter type of $s, statement before, step, try, target code, position of the increment's call]. */
function stale_variants(): array
{
    $variants = [];
    foreach (STALE_TARGETS as $target => $code) {
        $kinds = $target === 'prop' ? STALE_KINDS : ['untyped' => ''];
        $befores = $target === 'prop' ? array_keys(STALE_BEFORE) : STALE_SHORT_BEFORE;
        foreach ($kinds as $kind => $type) {
            foreach ($befores as $before) {
                foreach (STALE_STEPS as $step => $operator) {
                    foreach (STALE_TRY as $try => $inside) {
                        $statement = STALE_BEFORE[$before];
                        $name = "stale_{$target}_{$kind}_{$before}_{$step}_{$try}";
                        $variants[] = [$name, $type, str_replace('{target}', $code, $statement), $code . $operator, $inside, $code, $statement === '' ? 1 : 2];
                    }
                }
            }
        }
    }
    return $variants;
}

$code = "<?php\n";
foreach (stale_variants() as [$name, $type, $statement, $expression, $inside, $target]) {
    // A statement without {e} runs before the increment; one with it contains the increment.
    $head = str_contains($statement, '{e}') ? '' : $statement;
    $core = str_contains($statement, '{e}') ? str_replace('{e}', $expression, $statement) : $expression . ';';
    $body = $inside
        ? "    $head\n    try {\n        $core\n    } catch (\\TypeError \$e) {\n        return 'TypeError';\n    }\n"
        : "    $head\n    $core\n";
    $code .= "function $name({$type}\$s, \\NumPower\\NDArray \$x, \\NumPower\\NDArray \$y, \\NumPower\\NDArray \$z, "
        . "array \$d, \\StaleSlot \$t): string\n{\n" . (str_contains($statement, '$w') ? "    \$w = null;\n" : '')
        . "$body    return (string) spl_object_id($target);\n}\n";
}
$file = sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'np_stale_' . getmypid() . '.php';
if (@file_put_contents($file, $code) === false) {
    sp_skip('cannot write the generated functions');
}
@touch($file, time() - 3600);
try {
    require $file;
} finally {
    @unlink($file);
}

/**
 * What the operation did to its target: "TypeError" (the right answer), "in_place" (no error, the elements changed),
 * "rebound" (no error, the target is a new object) or "unchanged" (no error, nothing visible changed).
 */
function stale_run(string $fn, string $target): string
{
    $s = new StaleSlot();
    $s->p = new NDArray([1.0, 2.0]);
    $x = new NDArray([1.0, 2.0]);
    $y = new NDArray([0.5, 0.5]);
    $z = new NDArray([0.0, 0.0]);
    $d = [new NDArray([1.0, 2.0])];
    $t = new StaleSlot();
    $t->q = new NDArray([1.0, 2.0]);
    StaleSlot::$sq = new NDArray([1.0, 2.0]);
    $watch = match ($target) {
        'prop' => $s->p,
        'cv' => $x,
        'dim' => $d[0],
        'obj' => $t->q,
        default => StaleSlot::$sq,
    };
    $id = (string) spl_object_id($watch);
    $values = $watch->toArray();
    try {
        $said = $fn($s, $x, $y, $z, $d, $t);
    } catch (\TypeError $e) {
        $said = 'TypeError';
    }
    if ($said === 'TypeError') {
        return 'TypeError';
    }
    if ($said !== $id) {
        return 'rebound';
    }
    return $watch->toArray() !== $values ? 'in_place' : 'unchanged';
}

foreach (stale_variants() as [$name, $type, $statement, $expression, $inside, $target, $position]) {
    $tally = ['position' => $position];
    $first = [];
    $last = [];
    $outcome = '';
    for ($i = 0; $i < SP_ITER; $i++) {
        \NumPower\Spike\probeReset();
        $outcome = stale_run($name, array_search($target, STALE_TARGETS, true));
        $last = \NumPower\Spike\probeLog();
        if ($i === 0) {
            $first = $last;
            $tally['first'] = $outcome;
        }
        $tally[$outcome] = ($tally[$outcome] ?? 0) + 1;
    }
    $tally['last'] = $outcome;
    $label = substr($name, strlen('stale_'));
    sp_emit('stale:' . $label . ':cold', $first);
    sp_emit('stale:' . $label . ':hot', $last);
    sp_data('stale:' . $label . ':outcome', $tally);
}
StaleSlot::$sq = null;

sp_finish();
