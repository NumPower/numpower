--TEST--
numpower spike: an operation started by an internal function (array_sum, array_product, pow) is refused, never answered with an array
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

/** An ArithmeticOperand that counts the calls of operate(). */
final class Counter extends ArithmeticOperand
{
    public int $calls = 0;

    public function operate(Operator $op, mixed $other, bool $reflected): object|int|float|false
    {
        $this->calls++;
        return 5;
    }
}

/** The array and whether it is still the object with this id. */
function frame_line(NDArray $a, int $id): string
{
    return $a . (spl_object_id($a) === $id ? ' same' : ' other');
}

/** The result as one word: its type and its value. */
function number_line(mixed $value): string
{
    return get_debug_type($value) . ' ' . var_export($value, true);
}

function check_internal_frame_refs(): void
{
    $notes = [];
    set_error_handler(function (int $no, string $str) use (&$notes): bool {
        $notes[] = $str;
        return true;
    });

    $a = new NDArray([1, 2, 3]);
    $b = new NDArray([10, 20, 30]);
    $one = new NDArray([4]);
    $two = new NDArray([5]);
    $aid = spl_object_id($a);
    $bid = spl_object_id($b);

    // array_sum() and array_product() give an entry that is a reference to the operator of the object, from their
    // own (internal) frame. The handler refuses there. Both functions declare an int or float result, which a
    // debug PHP checks and an opcache build trusts, so no array may ever come back. They catch the exception that
    // the refusal throws and report it as a warning, so what is seen here is the warning and a plain number.
    echo "--- entries that are references reach the operator from the internal frame: refused, a plain number comes back\n";
    $list = [&$a, &$b];
    $sum = array_sum($list);
    $product = array_product($list);
    echo number_line($sum), ' ', number_line($product), ' ', json_encode($notes), "\n";
    echo frame_line($a, $aid), ' ', frame_line($b, $bid), "\n";
    $notes = [];
    $mixed = [1, &$a, 2.5, &$b];
    echo number_line(array_sum($mixed)), ' ', number_line(array_product($mixed)), ' ', count($notes), "\n";
    echo frame_line($a, $aid), ' ', frame_line($b, $bid), "\n";
    $notes = [];
    $single = [&$a];
    echo number_line(array_sum($single)), ' ', number_line(array_product($single)), ' ', json_encode($notes), "\n";
    $sizes = [&$one, &$two];
    echo number_line(array_sum($sizes)), ' ', number_line(array_product($sizes)), "\n";
    $short = new NDArray([1, 2]);
    $uneven = [&$a, &$short, &$b];
    $notes = [];
    echo number_line(array_sum($uneven)), ' ', count($notes), ' ', frame_line($a, $aid), "\n";
    $bad = [&$a, 'x'];
    $notes = [];
    echo number_line(array_sum($bad)), ' ', json_encode($notes), ' ', frame_line($a, $aid), "\n";
    unset($mixed, $single, $sizes, $uneven, $bad, $short);

    echo "--- an internal function that does not catch the exception shows the refusal\n";
    echo ops_t_msg(fn() => pow($a, 2)), "\n";
    echo ops_t_msg(fn() => pow(2.5, $a)), "\n";
    echo ops_t_msg(fn() => pow($a, $b)), "\n";
    echo ops_t_msg(fn() => array_map('pow', [$a], [2])), "\n";
    echo frame_line($a, $aid), ' ', frame_line($b, $bid), "\n";

    echo "--- the same for an ArithmeticOperand, which is never asked\n";
    $op = new Counter();
    $ops = [&$op];
    $notes = [];
    echo number_line(array_sum($ops)), ' ', $op->calls, ' ', json_encode($notes), "\n";
    echo ops_t_msg(fn() => pow($op, 2)), ' ', $op->calls, "\n";
    echo ops_t_msg(fn() => pow($a, $op)), ' ', $op->calls, "\n";
    var_dump($a + $op, $op->calls);
    unset($ops);

    echo "--- a compound assignment in user code around such a call is still in place\n";
    $c = new NDArray([1, 1, 1]);
    $cid = spl_object_id($c);
    $holder = [&$c];
    $notes = [];
    $c += array_sum($holder) + 1;
    echo frame_line($c, $cid), ' ', count($notes), "\n";
    $c *= array_product($holder) + 2;
    echo frame_line($c, $cid), ' ', count($notes), "\n";
    unset($holder);

    echo "--- leaks\n";
    echo ops_t_leak(function () use (&$a, &$b, $op) {
        $l = [&$a, &$b];
        $x = array_sum($l);
        $y = array_product($l);
        try {
            pow($a, $b);
        } catch (\TypeError $e) {
        }
        try {
            pow($op, $a);
        } catch (\TypeError $e) {
        }
        unset($e);
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop: the results must stay numbers.
    $list = [&$a, &$b];
    $notes = [];
    $checksum = 0;
    $refused = 0;
    $numbers = 0;
    for ($i = 0; $i < 300; $i++) {
        $s = array_sum($list);
        $p = array_product($list);
        $checksum += $s + $p;
        if (is_int($s) && is_int($p)) {
            $numbers++;
        }
        try {
            pow($a, $i);
        } catch (\TypeError $e) {
            $refused++;
        }
    }
    unset($e);
    echo $checksum, ' ', $numbers, ' ', $refused, ' ', count($notes), ' ', frame_line($a, $aid), ' ', frame_line($b, $bid), "\n";
    restore_error_handler();
}

check_internal_frame_refs();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- entries that are references reach the operator from the internal frame: refused, a plain number comes back
int 0 int 1 ["array_sum(): Addition is not supported on type NumPower\\NDArray","array_sum(): Addition is not supported on type NumPower\\NDArray","array_product(): Multiplication is not supported on type NumPower\\NDArray","array_product(): Multiplication is not supported on type NumPower\\NDArray"]
[1, 2, 3] same [10, 20, 30] same
float 3.5 float 2.5 4
[1, 2, 3] same [10, 20, 30] same
int 0 int 1 ["array_sum(): Addition is not supported on type NumPower\\NDArray","array_product(): Multiplication is not supported on type NumPower\\NDArray"]
int 0 int 1
int 0 3 [1, 2, 3] same
int 0 ["array_sum(): Addition is not supported on type NumPower\\NDArray","array_sum(): Addition is not supported on type string"] [1, 2, 3] same
--- an internal function that does not catch the exception shows the refusal
TypeError: pow() cannot combine NumPower\NDArray values; use the NumPower reductions instead
TypeError: pow() cannot combine NumPower\NDArray values; use the NumPower reductions instead
TypeError: pow() cannot combine NumPower\NDArray values; use the NumPower reductions instead
TypeError: pow() cannot combine NumPower\NDArray values; use the NumPower reductions instead
[1, 2, 3] same [10, 20, 30] same
--- the same for an ArithmeticOperand, which is never asked
int 0 0 ["array_sum(): Addition is not supported on type Counter"]
TypeError: pow() cannot combine NumPower\ArithmeticOperand values; use the NumPower reductions instead 0
TypeError: pow() cannot combine NumPower\ArithmeticOperand values; use the NumPower reductions instead 0
int(5)
int(1)
--- a compound assignment in user code around such a call is still in place
[2, 2, 2] same 1
[6, 6, 6] same 2
--- leaks
0
300 300 300 1200 [1, 2, 3] same [10, 20, 30] same
int(0)
