--TEST--
numpower spike: comparison (one-element arrays against numbers, NaN, many elements throw, sort with a pending exception)
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#handler-contract
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

function b(bool $value): string
{
    return $value ? 'T' : 'F';
}

function check_compare(): void
{
    $two = new NDArray([2]);
    $two_b = new NDArray([2.0]);
    $five = new NDArray([5]);
    $nan = new NDArray([NAN]);
    $zero = new NDArray([0.0]);
    $neg_zero = new NDArray([-0.0]);

    echo "--- one-element arrays against each other\n";
    echo b($two == $two_b), b($two == $five), b($two != $five), b($two < $five), b($five < $two), b($two <= $two_b), b($five > $two), b($two >= $five), "\n";
    echo $two <=> $five, ' ', $five <=> $two, ' ', $two <=> $two_b, ' ', $zero <=> $neg_zero, "\n";
    echo b($two == $two), b($two === $two_b), "\n";

    echo "--- against int and float, on either side\n";
    echo b($two == 2), b($two == 2.0), b($two == 3), b($two < 3), b($two > 1.5), b(2 == $two), b(3 > $two), b(1 >= $two), "\n";
    echo $two <=> 3, ' ', 3 <=> $two, ' ', 2.0 <=> $two, ' ', $five <=> 5, "\n";
    echo b($zero == 0), b($neg_zero == 0), b($zero == -0.0), "\n";
    echo b(new NDArray([PHP_INT_MAX]) > PHP_INT_MAX - 1), "\n";

    echo "--- NaN is uncomparable\n";
    // The first answer is the engine's own: the same object is equal to itself without a handler call.
    echo b($nan == $nan), b($nan == new NDArray([NAN])), b($nan == 1), b($nan < 1), b($nan > 1), b($nan <= 1), b(1 < $nan), b($two == NAN), b($two < NAN), b($two > NAN), "\n";
    echo $nan <=> 1, ' ', 1 <=> $nan, "\n";

    echo "--- other operand types are uncomparable, with no exception\n";
    echo b($two == 'abc'), b($two == '2'), b($two == [2]), b($two == new stdClass()), b($two != 'abc'), "\n";
    echo $two <=> 'abc', ' ', 'abc' <=> $two, "\n";
    echo 'null: ', spike_t_throws(fn() => $two == null), "\n";

    echo "--- arrays of other sizes throw, against anything\n";
    $three = new NDArray([1, 2, 3]);
    $empty = new NDArray([]);
    foreach (['three == 2' => fn() => $three == 2, '2 == three' => fn() => 2 == $three,
              'three < two' => fn() => $three < $two, 'two < three' => fn() => $two < $three,
              'three == three-copy' => fn() => $three == new NDArray([1, 2, 3]),
              'empty == 0' => fn() => $empty == 0, 'three == string' => fn() => $three == 'abc',
              'three == array' => fn() => $three == [1], 'string == three' => fn() => 'abc' == $three,
              'three <=> 1.5' => fn() => $three <=> 1.5, 'two == three-copy' => fn() => $two == $three] as $label => $fn) {
        echo $label, ': ', spike_t_throws($fn), "\n";
    }
    // The engine answers these two without asking the handler: the same object on both sides is equal,
    // and an object is never equal to null.
    echo 'three == three: ', b($three == $three), "\n";
    echo 'three == null: ', spike_t_throws(fn() => $three == null), "\n";

    echo "--- sort() with an exception raised in the middle\n";
    $mixed = [new NDArray([2]), 1, new NDArray([1, 2]), 3, new NDArray([0])];
    echo spike_t_throws(function () use ($mixed) {
        sort($mixed);
    }), "\n";
    var_dump(count($mixed));
    $fine = [new NDArray([3]), new NDArray([1]), 2, new NDArray([2.5])];
    sort($fine);
    echo implode(' ', array_map(fn($x) => is_object($x) ? (string) $x : (string) $x, $fine)), "\n";
    $maxed = max(new NDArray([4]), new NDArray([9]), 6);
    echo 'max: ', $maxed, "\n";
    echo 'in_array: ', b(in_array(2, [new NDArray([1]), new NDArray([2])])), b(in_array(7, [new NDArray([1])])), "\n";
    echo 'array_search: ', var_export(array_search(5, [new NDArray([4]), new NDArray([5])]), true), "\n";
    echo 'usort with a pending exception: ', spike_t_throws(function () use ($mixed) {
        usort($mixed, fn($x, $y) => $x <=> $y);
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $eq = 0;
    $lt = 0;
    $thrown = 0;
    for ($i = 0; $i < 300; $i++) {
        $x = new NDArray([$i % 7]);
        $eq += $x == $i % 7 ? 1 : 0;
        $lt += $x < $five ? 1 : 0;
        try {
            $eq += $three == $x ? 1 : 0;
        } catch (\ValueError $e) {
            $thrown++;
        }
    }
    var_dump($eq, $lt, $thrown);
}

check_compare();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- one-element arrays against each other
TFTTFTTF
-1 1 0 0
TF
--- against int and float, on either side
TTFTTTTF
-1 1 0 0
TTT
F
--- NaN is uncomparable
TFFFFFFFFF
1 1
--- other operand types are uncomparable, with no exception
FFFFT
1 1
null: no exception
--- arrays of other sizes throw, against anything
three == 2: ValueError: NDArray with 3 elements cannot be compared; compare element by element
2 == three: ValueError: NDArray with 3 elements cannot be compared; compare element by element
three < two: ValueError: NDArray with 3 elements cannot be compared; compare element by element
two < three: ValueError: NDArray with 3 elements cannot be compared; compare element by element
three == three-copy: ValueError: NDArray with 3 elements cannot be compared; compare element by element
empty == 0: ValueError: NDArray with 0 elements cannot be compared; compare element by element
three == string: ValueError: NDArray with 3 elements cannot be compared; compare element by element
three == array: ValueError: NDArray with 3 elements cannot be compared; compare element by element
string == three: ValueError: NDArray with 3 elements cannot be compared; compare element by element
three <=> 1.5: ValueError: NDArray with 3 elements cannot be compared; compare element by element
two == three-copy: ValueError: NDArray with 3 elements cannot be compared; compare element by element
three == three: T
three == null: no exception
--- sort() with an exception raised in the middle
ValueError: NDArray with 2 elements cannot be compared; compare element by element
int(5)
[1] 2 [2.5] [3]
max: [9]
in_array: TF
array_search: 1
usort with a pending exception: ValueError: NDArray with 2 elements cannot be compared; compare element by element
int(300)
int(215)
int(300)
int(0)
