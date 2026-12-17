--TEST--
numpower: a request that the CPU supports is used as asked, with no cap and no startup warning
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
// The ENV section applies to this script as well, so the cap shows here. A CPU without the tier is capped and prints
// the startup warning: 002-isa-capped covers that side.
if ($info['isa_capped']) {
    die('skip this CPU does not support the x86-64-v4 tier, so the request is capped');
}
--ENV--
NUMPOWER_ISA=x86-64-v4
--FILE--
<?php

function check_isa_uncapped(): void
{
    $info = \NumPower\Spike\engineInfo();

    var_dump($info['isa_requested']);
    var_dump($info['isa_source']);
    var_dump($info['isa']);
    var_dump($info['isa_capped']);

    // Repeated so that the tracing JIT compiles the loop.
    $stable = true;
    for ($i = 0; $i < 300; $i++) {
        $stable = $stable && \NumPower\Spike\engineInfo()['isa'] === 'x86-64-v4';
    }
    var_dump($stable);
}

check_isa_uncapped();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
string(9) "x86-64-v4"
string(3) "env"
string(9) "x86-64-v4"
bool(false)
bool(true)
int(0)
