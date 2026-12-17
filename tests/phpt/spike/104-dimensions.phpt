--TEST--
numpower spike: element access with [] (read, write, isset, empty, unset, negative index, null offset, ??)
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#handler-contract
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

function v(mixed $value): string
{
    return var_export($value, true);
}

function check_dimensions(): void
{
    $a = new NDArray([10, 20, 30]);

    echo "--- reads\n";
    echo v($a[0]), ' ', v($a[1]), ' ', v($a[2]), ' ', v($a[-1]), ' ', v($a[-2]), ' ', v($a[-3]), "\n";
    echo v($a->offsetGet(1)), ' ', v($a->offsetGet(-1)), "\n";

    echo "--- reads out of range and of the wrong type\n";
    echo spike_t_throws(fn() => $a[3]), "\n";
    echo spike_t_throws(fn() => $a[-4]), "\n";
    echo spike_t_throws(fn() => $a[PHP_INT_MAX]), "\n";
    echo spike_t_throws(fn() => $a[PHP_INT_MIN]), "\n";
    foreach (['x' => 'x', 'numeric string' => '1', 'float' => 1.0, 'null' => null, 'bool' => true, 'array' => [0]] as $label => $offset) {
        echo $label, ': ', spike_t_throws(fn() => $a[$offset]), "\n";
    }
    echo spike_t_throws(fn() => $a->offsetGet(9)), "\n";

    echo "--- writes\n";
    $a[0] = 5;
    $a[1] = 2.5;
    $a[-1] = -7;
    echo json_encode($a->toArray()), "\n";
    $a->offsetSet(1, 8);
    echo json_encode($a->toArray()), "\n";
    $a[0] = new NDArray([42]);
    echo json_encode($a->toArray()), "\n";
    $z = new NDArray([4]);
    $z[0] = $z;
    echo 'self write: ', v($z[0]), "\n";
    $a[2] = $a[0];
    echo json_encode($a->toArray()), "\n";

    echo "--- writes that are refused\n";
    echo spike_t_throws(fn() => $a[3] = 1), "\n";
    echo spike_t_throws(fn() => $a[-4] = 1), "\n";
    echo spike_t_throws(fn() => $a['x'] = 1), "\n";
    foreach (['string' => 'abc', 'null' => null, 'bool' => false, 'array' => [1], 'NDArray of 3' => new NDArray([1, 2, 3]),
              'NDArray of 0' => new NDArray([]), 'object' => new stdClass()] as $label => $value) {
        echo $label, ': ', spike_t_throws(function () use ($a, $value) {
            $a[0] = $value;
        }), "\n";
    }
    echo json_encode($a->toArray()), "\n";

    echo "--- append is not supported\n";
    echo spike_t_throws(function () use ($a) {
        $a[] = 1;
    }), "\n";
    echo spike_t_throws(function () use ($a) {
        $a[]['x'] = 1;
    }), "\n";
    echo spike_t_throws(fn() => $a->offsetSet(null, 1)), "\n";

    echo "--- isset and empty never throw\n";
    $q = new NDArray([0, 1, NAN, -0.0]);
    echo v(isset($q[0])), v(isset($q[3])), v(isset($q[4])), v(isset($q[-1])), v(isset($q[-5])), v(isset($q['x'])), v(isset($q[1.0])), "\n";
    echo v(empty($q[0])), v(empty($q[1])), v(empty($q[2])), v(empty($q[3])), v(empty($q[4])), v(empty($q['x'])), "\n";
    echo v($q->offsetExists(1)), v($q->offsetExists(4)), v($q->offsetExists('x')), v($q->offsetExists(-4)), "\n";

    echo "--- ?? only silences an index that is out of range\n";
    echo v($q[1] ?? 'none'), ' ', v($q[9] ?? 'none'), ' ', v($q[-9] ?? 'none'), ' ', v($q[0] ?? 'none'), "\n";
    echo spike_t_throws(fn() => $q['x'] ?? 'none'), "\n";

    echo "--- unset\n";
    echo spike_t_throws(function () use ($q) {
        unset($q[0]);
    }), "\n";
    echo spike_t_throws(fn() => $q->offsetUnset(0)), "\n";

    echo "--- compound assignment on an element reads, computes and writes back\n";
    $c = new NDArray([1, 2, 3]);
    $c[1] += 2.5;
    $c[0] *= 10;
    $c[2] -= 1;
    $c[2] **= 3;
    echo json_encode($c->toArray()), "\n";

    echo "--- write and read-write fetches behave like reads (no views exist yet)\n";
    $notes = [];
    set_error_handler(function (int $no, string $str) use (&$notes): bool {
        $notes[] = $str;
        return true;
    });
    $r = &$c[0];
    $r = 99;
    restore_error_handler();
    echo json_encode($notes), ' ', json_encode($c->toArray()), "\n";

    echo "--- heap array\n";
    $h = new NDArray(range(1, 100));
    $h[99] = -1;
    $h[-100] = -2;
    echo v($h[0]), ' ', v($h[99]), ' ', v($h[-1]), ' ', v($h[50]), ' ', v(isset($h[100])), v(isset($h[99])), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $sum = 0.0;
    $hits = 0;
    $arr = new NDArray([1, 2, 3, 4, 5, 6, 7, 8, 9]);
    for ($i = 0; $i < 300; $i++) {
        $arr[$i % 9] = $i;
        $sum += $arr[$i % 9] + $arr[-1];
        $hits += isset($arr[$i % 12]) ? 1 : 0;
        $hits += empty($arr[$i % 9]) ? 1 : 0;
        $sum += $arr[100] ?? 1;
    }
    var_dump($sum, $hits);
}

check_dimensions();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- reads
10.0 20.0 30.0 30.0 20.0 10.0
20.0 30.0
--- reads out of range and of the wrong type
OutOfBoundsException: NDArray offset 3 is out of range for a size of 3
OutOfBoundsException: NDArray offset -4 is out of range for a size of 3
OutOfBoundsException: NDArray offset 9223372036854775807 is out of range for a size of 3
OutOfBoundsException: NDArray offset -9223372036854775808 is out of range for a size of 3
x: TypeError: NDArray offset must be int, string given
numeric string: TypeError: NDArray offset must be int, string given
float: TypeError: NDArray offset must be int, float given
null: TypeError: NDArray offset must be int, null given
bool: TypeError: NDArray offset must be int, bool given
array: TypeError: NDArray offset must be int, array given
OutOfBoundsException: NDArray offset 9 is out of range for a size of 3
--- writes
[5,2.5,-7]
[5,8,-7]
[42,8,-7]
self write: 4.0
[42,8,42]
--- writes that are refused
OutOfBoundsException: NDArray offset 3 is out of range for a size of 3
OutOfBoundsException: NDArray offset -4 is out of range for a size of 3
TypeError: NDArray offset must be int, string given
string: TypeError: NDArray element must be int, float or a one-element NDArray, string given
null: TypeError: NDArray element must be int, float or a one-element NDArray, null given
bool: TypeError: NDArray element must be int, float or a one-element NDArray, bool given
array: TypeError: NDArray element must be int, float or a one-element NDArray, array given
NDArray of 3: TypeError: NDArray element must be int, float or a one-element NDArray, NumPower\NDArray given
NDArray of 0: TypeError: NDArray element must be int, float or a one-element NDArray, NumPower\NDArray given
object: TypeError: NDArray element must be int, float or a one-element NDArray, stdClass given
[42,8,42]
--- append is not supported
Error: NDArray does not support appending with $a[] = ...
Error: NDArray does not support the append syntax $a[] for fetching
Error: NDArray does not support appending with $a[] = ...
--- isset and empty never throw
truetruefalsetruefalsefalsefalse
truefalsefalsetruetruetrue
truefalsefalsetrue
--- ?? only silences an index that is out of range
1.0 'none' 'none' 0.0
TypeError: NDArray offset must be int, string given
--- unset
Error: NDArray elements cannot be unset
Error: NDArray elements cannot be unset
--- compound assignment on an element reads, computes and writes back
[10,4.5,8]
--- write and read-write fetches behave like reads (no views exist yet)
["Indirect modification of overloaded element of NumPower\\NDArray has no effect"] [10,4.5,8]
--- heap array
-2.0 -1.0 -1.0 51.0 falsetrue
float(88886)
int(226)
int(0)
