--TEST--
numpower: the extension loads, reports its version and registers its classes
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#lifecycle
References: none
--FILE--
<?php

function check_load(): void
{
    var_dump(extension_loaded('numpower'));
    var_dump(phpversion('numpower') === '1.0.0-dev');

    // The classes and functions come from the generated arginfo.
    var_dump(class_exists(\NumPower\NDArray::class));
    $nd = new ReflectionClass(\NumPower\NDArray::class);
    var_dump($nd->isFinal());
    var_dump($nd->implementsInterface(\ArrayAccess::class));
    var_dump($nd->implementsInterface(\IteratorAggregate::class));
    var_dump($nd->implementsInterface(\Countable::class));
    var_dump($nd->implementsInterface(\Stringable::class));
    var_dump(enum_exists(\NumPower\Operator::class));
    var_dump(count(\NumPower\Operator::cases()));
    var_dump((new ReflectionClass(\NumPower\ArithmeticOperand::class))->isAbstract());
    var_dump(function_exists('NumPower\Debug\liveObjects'));
    var_dump(function_exists('NumPower\Spike\engineInfo'));

    // Repeated so that the tracing JIT compiles the loop.
    $same = true;
    for ($i = 0; $i < 300; $i++) {
        $same = $same && phpversion('numpower') === '1.0.0-dev';
    }
    var_dump($same);
}

check_load();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
bool(true)
bool(true)
bool(true)
bool(true)
bool(true)
bool(true)
bool(true)
bool(true)
bool(true)
int(12)
bool(true)
bool(true)
bool(true)
bool(true)
int(0)
