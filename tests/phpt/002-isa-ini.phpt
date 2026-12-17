--TEST--
numpower: numpower.isa selects the tier when NUMPOWER_ISA is empty
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/build.md#isa-override
References: none
--ENV--
NUMPOWER_ISA=
--INI--
numpower.isa=Baseline
--FILE--
<?php

function check_isa_ini(): void
{
    $info = \NumPower\Spike\engineInfo();
    $baseline = $info['isa_compiled'][0];

    var_dump($info['isa'] === $baseline);
    var_dump($info['isa_requested'] === $baseline);
    var_dump($info['isa_source']);
    var_dump($info['isa_capped']);
    var_dump(ini_get('numpower.isa'));

    // Repeated so that the tracing JIT compiles the loop.
    $stable = true;
    for ($i = 0; $i < 300; $i++) {
        $stable = $stable && \NumPower\Spike\engineInfo()['isa'] === $baseline;
    }
    var_dump($stable);
}

check_isa_ini();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
bool(true)
bool(true)
string(3) "ini"
bool(false)
string(8) "Baseline"
bool(true)
int(0)
