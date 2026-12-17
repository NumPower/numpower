--TEST--
numpower spike: virtual read-only properties size and shape, no dynamic properties
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#handler-contract
References: none
--FILE--
<?php

require __DIR__ . '/100-helpers.inc';

use NumPower\NDArray;

function t(mixed $value): string
{
    return var_export($value, true);
}

function check_properties(): void
{
    $a = new NDArray([1, 2, 3]);
    $e = new NDArray([]);
    $h = new NDArray(range(1, 20));

    echo "--- reads\n";
    echo t($a->size), ' ', json_encode($a->shape), ' ', t($e->size), ' ', json_encode($e->shape), ' ', t($h->size), ' ', json_encode($h->shape), "\n";
    $s = $a->shape;
    $s[] = 99;
    echo json_encode($s), ' ', json_encode($a->shape), "\n";

    echo "--- reads of a name that does not exist\n";
    echo spike_t_throws(fn() => $a->nothing), "\n";
    echo t($a->nothing ?? 'default'), ' ', t($a->size ?? 'default'), "\n";

    echo "--- writes, dynamic properties and unset\n";
    echo spike_t_throws(function () use ($a) {
        $a->size = 5;
    }), "\n";
    echo spike_t_throws(function () use ($a) {
        $a->shape = [5];
    }), "\n";
    echo spike_t_throws(function () use ($a) {
        $a->dynamic = 1;
    }), "\n";
    echo spike_t_throws(function () use ($a) {
        $a->size += 1;
    }), "\n";
    echo spike_t_throws(function () use ($a) {
        $a->size++;
    }), "\n";
    echo spike_t_throws(function () use ($a) {
        $a->shape[] = 1;
    }), "\n";
    echo spike_t_throws(function () use ($a) {
        $a->shape[0] = 1;
    }), "\n";
    echo spike_t_throws(function () use ($a) {
        unset($a->size);
    }), "\n";
    echo spike_t_throws(function () use ($a) {
        unset($a->dynamic);
    }), "\n";
    echo spike_t_throws(function () use ($a) {
        $r = &$a->size;
    }), "\n";
    echo t($a->size), ' ', json_encode($a->shape), "\n";

    echo "--- isset, empty, property_exists\n";
    echo t(isset($a->size)), t(isset($a->shape)), t(isset($a->nothing)), t(isset($e->size)), t(isset($e->shape)), "\n";
    echo t(empty($a->size)), t(empty($a->shape)), t(empty($e->size)), t(empty($e->shape)), t(empty($a->nothing)), "\n";
    echo t(property_exists($a, 'size')), t(property_exists($a, 'shape')), t(property_exists($a, 'nothing')), t(property_exists(NDArray::class, 'size')), "\n";
    echo t(isset($a->shape[0])), t(isset($a->shape[1])), "\n";

    echo "--- the engine's own view\n";
    echo json_encode(get_class_vars(NDArray::class)), ' ', json_encode(count((new ReflectionClass(NDArray::class))->getProperties())), "\n";

    // Repeated so that the tracing JIT compiles the loop.
    $sum = 0;
    $caught = 0;
    for ($i = 0; $i < 300; $i++) {
        $sum += $a->size + $h->shape[0] + (isset($a->size) ? 1 : 0);
        try {
            $a->size = $i;
        } catch (\Error $err) {
            $caught++;
        }
    }
    var_dump($sum, $caught);
}

check_properties();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
--- reads
3 [3] 0 [0] 20 [20]
[3,99] [3]
--- reads of a name that does not exist
Error: Undefined property: NumPower\NDArray::$nothing
'default' 3
--- writes, dynamic properties and unset
Error: NDArray properties are read-only: $size cannot be written
Error: NDArray properties are read-only: $shape cannot be written
Error: NDArray does not accept dynamic properties: $dynamic cannot be created
Error: NDArray properties are read-only: $size cannot be written
Error: NDArray properties are read-only: $size cannot be written
Error: NDArray properties are read-only: $shape cannot be modified
Error: NDArray properties are read-only: $shape cannot be modified
Error: NDArray properties cannot be unset: $size
Error: NDArray properties cannot be unset: $dynamic
Error: NDArray properties are read-only: $size cannot be modified
3 [3]
--- isset, empty, property_exists
truetruefalsetruetrue
falsefalsetruefalsetrue
truetruefalsefalse
truefalse
--- the engine's own view
[] 0
int(7200)
int(300)
int(0)
