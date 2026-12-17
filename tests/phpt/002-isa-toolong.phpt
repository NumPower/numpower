--TEST--
numpower: a NUMPOWER_ISA value of 100 characters is reported cut to 60 and selects auto
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/build.md#isa-override
References: none
--ENV--
NUMPOWER_ISA=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
--FILE--
<?php

function check_isa_toolong(): void
{
    $info = \NumPower\Spike\engineInfo();

    var_dump($info['isa_requested']);
    var_dump($info['isa_source']);
    var_dump($info['isa_capped']);
    var_dump(in_array($info['isa'], $info['isa_compiled'], true));

    // Repeated so that the tracing JIT compiles the loop.
    $stable = true;
    for ($i = 0; $i < 300; $i++) {
        $stable = $stable && \NumPower\Spike\engineInfo()['isa_requested'] === 'auto';
    }
    var_dump($stable);
}

check_isa_toolong();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECTF--
%AWarning: PHP Startup: Invalid ISA tier "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa..." in the environment variable NUMPOWER_ISA; using auto in Unknown on line 0
string(4) "auto"
string(3) "env"
bool(false)
bool(true)
bool(true)
int(0)
