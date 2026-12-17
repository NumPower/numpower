--TEST--
numpower spike: casts (bool throws, int and float for one element, string form, truth tests)
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#handler-contract
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

function check_cast(): void
{
    // After a failed cast the engine adds a warning; with an exception pending it never reaches a handler.
    $warnings = [];
    set_error_handler(function (int $no, string $str) use (&$warnings): bool {
        $warnings[] = $str;
        return true;
    });

    $one = new NDArray([2.75]);
    $whole = new NDArray([3]);
    $three = new NDArray([1, 2, 3]);
    $empty = new NDArray([]);

    echo "--- bool\n";
    echo '(bool): ', spike_t_throws(fn() => (bool) $three), "\n";
    echo '(bool) of one element: ', spike_t_throws(fn() => (bool) $one), "\n";
    echo '(bool) of empty: ', spike_t_throws(fn() => (bool) $empty), "\n";
    echo 'boolval: ', spike_t_throws(fn() => boolval($one)), "\n";
    echo 'if: ', spike_t_throws(function () use ($one) {
        if ($one) {
            echo "never\n";
        }
    }), "\n";
    echo 'not: ', spike_t_throws(fn() => !$one), "\n";
    echo 'ternary: ', spike_t_throws(fn() => $one ? 1 : 2), "\n";
    echo 'and: ', spike_t_throws(fn() => $one && true), "\n";
    // Against a bool the engine casts the array to bool first (measured on 8.4, 8.5 and 8.6).
    echo 'array == true: ', spike_t_throws(fn() => $one == true), "\n";
    echo 'false == array: ', spike_t_throws(fn() => false == $one), "\n";
    echo '=== true: ', spike_t_throws(fn() => $one === true), "\n";

    echo "--- int and float\n";
    var_dump((int) $one, (float) $one, intval($one), floatval($one), (int) $whole, (float) $whole);
    var_dump((int) new NDArray([-2.75]), (int) new NDArray([-0.0]), (float) new NDArray([-0.0]));
    var_dump((int) new NDArray([-9223372036854775808]));
    echo '(int) of 3: ', spike_t_throws(fn() => (int) $three), "\n";
    echo '(float) of 3: ', spike_t_throws(fn() => (float) $three), "\n";
    echo '(int) of empty: ', spike_t_throws(fn() => (int) $empty), "\n";
    foreach (['NAN' => NAN, 'INF' => INF, '-INF' => -INF, '1e30' => 1e30, '2^63' => 9223372036854775808.0] as $label => $value) {
        $x = new NDArray([$value]);
        echo '(int) of ', $label, ': ', spike_t_throws(fn() => (int) $x), ' | (float): ', var_export((float) $x, true), "\n";
    }

    echo "--- string\n";
    echo (string) $three, ' ', strval($one), ' ', "$empty", ' ', $three->__toString(), "\n";
    echo new NDArray([1.5, 2, -0.0]), "\n";
    echo new NDArray([NAN, INF, -INF, 1e100, 0.1 + 0.2, 1 / 3, 1e-7, 123456789012345678]), "\n";
    ini_set('serialize_precision', '5');
    echo new NDArray([1 / 3, 2, 12345.678]), "\n";
    ini_set('serialize_precision', '-1');
    echo new NDArray([1 / 3, 2, 12345.678]), "\n";
    var_dump(implode(',', [new NDArray([1]), new NDArray([2, 3])]));
    var_dump(str_contains('x' . new NDArray([7]) . 'y', '[7]'));

    // Repeated so that the tracing JIT compiles the loop.
    $thrown = 0;
    $len = 0;
    $sum = 0.0;
    for ($i = 0; $i < 300; $i++) {
        try {
            if ($three) {
                $sum += 1;
            }
        } catch (\ValueError $e) {
            $thrown++;
        }
        $len += strlen((string) $three);
        $sum += (float) $one + (int) $whole;
    }
    var_dump($thrown, $len, $sum);

    restore_error_handler();
    echo 'warnings: ', json_encode($warnings), "\n";
}

check_cast();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- bool
(bool): ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
(bool) of one element: ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
(bool) of empty: ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
boolval: ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
if: ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
not: ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
ternary: ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
and: ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
array == true: ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
false == array: ValueError: NDArray has no truth value; compare it explicitly (for example against a scalar)
=== true: no exception
--- int and float
int(2)
float(2.75)
int(2)
float(2.75)
int(3)
float(3)
int(-2)
int(0)
float(-0)
int(-9223372036854775808)
(int) of 3: TypeError: NDArray with 3 elements cannot be converted to a number
(float) of 3: TypeError: NDArray with 3 elements cannot be converted to a number
(int) of empty: TypeError: NDArray with 0 elements cannot be converted to a number
(int) of NAN: ValueError: NDArray element does not fit in an int | (float): NAN
(int) of INF: ValueError: NDArray element does not fit in an int | (float): INF
(int) of -INF: ValueError: NDArray element does not fit in an int | (float): -INF
(int) of 1e30: ValueError: NDArray element does not fit in an int | (float): 1.0E+30
(int) of 2^63: ValueError: NDArray element does not fit in an int | (float): 9.223372036854776E+18
--- string
[1, 2, 3] [2.75] [] [1, 2, 3]
[1.5, 2, -0]
[NAN, INF, -INF, 1.0E+100, 0.30000000000000004, 0.3333333333333333, 1.0E-7, 1.2345678901234568E+17]
[0.33333, 2, 12346]
[0.3333333333333333, 2, 12345.678]
string(10) "[1],[2, 3]"
bool(true)
int(300)
int(2700)
float(1725)
warnings: []
int(0)
