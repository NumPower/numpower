--TEST--
numpower spike: array_sum and array_product convert array objects with cast_object and leave them alone
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#compound-assignment
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';
require __DIR__ . '/200-helpers.inc';

use NumPower\NDArray;

/** The array and whether it is still the object with this id. */
function frame_line(NDArray $a, int $id): string
{
    return $a . (spl_object_id($a) === $id ? ' same' : ' other');
}

function check_internal_frame(): void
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

    // On every supported PHP (8.4 to 8.6) these two functions give an object that is a plain entry of the list to
    // cast_object(_IS_NUMBER) and add or multiply the number; they do not call the operator of the object. An entry
    // that is a reference does reach the operator (212-internal-frame-ref).
    echo "--- an array of many elements has no number to add: the conversion throws, nothing else happens\n";
    echo ops_t_msg(fn() => array_sum([$a, $b])), "\n";
    echo ops_t_msg(fn() => array_product([$a, $b])), "\n";
    echo ops_t_msg(fn() => array_sum([1, $a])), "\n";
    echo frame_line($a, $aid), ' ', frame_line($b, $bid), ' ', json_encode($notes), "\n";

    echo "--- arrays of one element are numbers\n";
    var_dump(array_sum([$one, $two]), array_product([$one, $two]), array_sum([1, $one, 2.5]), array_product([2, $two]));
    echo frame_line($one, spl_object_id($one)), ' ', frame_line($two, spl_object_id($two)), ' ', json_encode($notes), "\n";

    echo "--- a compound assignment in user code that uses the sum is still in place\n";
    $c = new NDArray([1, 1, 1]);
    $cid = spl_object_id($c);
    $c += array_sum([$one]);
    $c *= array_product([$two, 2]);
    echo frame_line($c, $cid), "\n";

    echo "--- leaks\n";
    echo ops_t_leak(function () use ($a, $b, $one, $two) {
        try {
            array_sum([$a, $b]);
        } catch (\TypeError $e) {
        }
        try {
            array_product([$b]);
        } catch (\TypeError $e) {
        }
        array_sum([$one, $two]);
    }), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $checksum = 0.0;
    $errors = 0;
    for ($i = 0; $i < 300; $i++) {
        $checksum += array_sum([$one, $two, $i]) + array_product([$one, 2]);
        try {
            $checksum += array_sum([$a]);
        } catch (\TypeError $e) {
            $errors++;
        }
    }
    echo $checksum, ' ', $errors, ' ', frame_line($a, $aid), ' ', frame_line($b, $bid), ' ', json_encode($notes), "\n";
    restore_error_handler();
}

check_internal_frame();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- an array of many elements has no number to add: the conversion throws, nothing else happens
TypeError: NDArray with 3 elements cannot be converted to a number
TypeError: NDArray with 3 elements cannot be converted to a number
TypeError: NDArray with 3 elements cannot be converted to a number
[1, 2, 3] same [10, 20, 30] same []
--- arrays of one element are numbers
float(9)
float(20)
float(7.5)
float(10)
[4] same [5] same []
--- a compound assignment in user code that uses the sum is still in place
[50, 50, 50] same
--- leaks
0
49950 300 [1, 2, 3] same [10, 20, 30] same []
int(0)
