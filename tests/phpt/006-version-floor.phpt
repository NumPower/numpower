--TEST--
numpower: the minimum patch release check ran and the running PHP passed it
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#version-gates
References: none
--FILE--
<?php

function check_version_floor(): void
{
    $info = \NumPower\Spike\engineInfo();

    // The module refuses to start on PHP before 8.4, on PHP 8.4 below 8.4.28 and on PHP 8.5 below
    // 8.5.13, so a module that is loaded here means the check ran and this engine passed it.
    var_dump(extension_loaded('numpower'));
    var_dump($info['php_version_floor_ok']);

    // The check reads the running engine; the id it saw is the one this script runs on.
    var_dump($info['php_version_id'] === PHP_VERSION_ID);

    // First release of each branch the module accepts; 0 for a branch without a floor.
    $minimum = [804 => 80428, 805 => 80513][intdiv(PHP_VERSION_ID, 100)] ?? 0;
    var_dump($info['php_version_id'] >= $minimum);

    // Repeated so that the tracing JIT compiles the loop.
    $stable = true;
    for ($i = 0; $i < 300; $i++) {
        $stable = $stable && \NumPower\Spike\engineInfo()['php_version_floor_ok'] === true;
    }
    var_dump($stable);
}

check_version_floor();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
bool(true)
bool(true)
bool(true)
bool(true)
bool(true)
int(0)
