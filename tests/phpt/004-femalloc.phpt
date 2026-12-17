--TEST--
numpower: the fallible allocator is found and the out-of-memory flag is readable on every supported release
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#version-gates
References: none
--FILE--
<?php

function check_femalloc(): void
{
    $info = \NumPower\Spike\engineInfo();

    // Every release the module accepts (8.4.28 and later on 8.4, 8.5.13 and later on 8.5, 8.6 and later; the
    // module refuses to start on any other, see 006-version-floor) exports the fallible allocator, so the lookup
    // finds it and the out-of-memory flag of the executor globals is readable.
    var_dump($info['femalloc'] !== null);

    // The name is the plain symbol or its vectorcall decoration (8 bytes: release, 40: debug).
    var_dump(is_string($info['femalloc']) && preg_match('/^_femalloc(@@(8|40))?$/', $info['femalloc']) === 1);

    var_dump($info['oom_flag_readable'] === true);

    // Repeated so that the tracing JIT compiles the loop.
    $stable = true;
    for ($i = 0; $i < 300; $i++) {
        $stable = $stable && (\NumPower\Spike\engineInfo()['femalloc'] === $info['femalloc']);
    }
    var_dump($stable);
}

check_femalloc();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
bool(true)
bool(true)
bool(true)
bool(true)
int(0)
