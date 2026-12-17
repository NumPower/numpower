--TEST--
numpower: a request above what the CPU supports is capped, with the startup warning
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/build.md#isa-override
References: none
--SKIPIF--
<?php
if (!extension_loaded('numpower')) {
    die('skip numpower is not loaded');
}
$info = \NumPower\Spike\engineInfo();
if (!in_array('x86-64-v4', $info['isa_compiled'], true)) {
    die('skip the x86-64-v4 tier is not compiled for this architecture');
}
// The ENV section applies to this script as well, so the cap shows here. A CPU that has the tier is not capped and
// prints no warning: 002-isa-uncapped covers that side.
if (!$info['isa_capped']) {
    die('skip this CPU supports the x86-64-v4 tier, so the request is not capped');
}
--ENV--
NUMPOWER_ISA=x86-64-v4
--FILE--
<?php

function check_isa_capped(): void
{
    $info = \NumPower\Spike\engineInfo();

    var_dump($info['isa_requested']);
    var_dump($info['isa_source']);
    var_dump($info['isa_capped']);
    // The tier in use is a lower one, and one whose kernels are compiled in.
    var_dump($info['isa'] !== 'x86-64-v4');
    var_dump(in_array($info['isa'], $info['isa_compiled'], true));

    // Repeated so that the tracing JIT compiles the loop.
    $stable = true;
    for ($i = 0; $i < 300; $i++) {
        $stable = $stable && \NumPower\Spike\engineInfo()['isa'] === $info['isa'];
    }
    var_dump($stable);
}

check_isa_capped();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECTF--
%AWarning: PHP Startup: ISA tier x86-64-v4 was requested but this CPU or operating system supports at most %s; using %s in Unknown on line 0
string(9) "x86-64-v4"
string(3) "env"
bool(true)
bool(true)
bool(true)
bool(true)
int(0)
