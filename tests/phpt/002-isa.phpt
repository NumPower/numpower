--TEST--
numpower: NUMPOWER_ISA=baseline selects the baseline tier and is reported
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/build.md#isa-override
References: none
--ENV--
NUMPOWER_ISA=baseline
--FILE--
<?php

function check_isa(): void
{
    $info = \NumPower\Spike\engineInfo();
    $compiled = $info['isa_compiled'];

    // The compiled tiers are listed lowest first, so the first one is the baseline.
    var_dump(is_array($compiled) && $compiled !== [] && array_is_list($compiled));
    $baseline = $compiled[0];
    var_dump(in_array($info['isa'], $compiled, true));
    var_dump($info['isa'] === $baseline);
    var_dump($info['isa_requested'] === $baseline);
    var_dump($info['isa_source']);
    var_dump($info['isa_capped']);

    // Repeated so that the tracing JIT compiles the loop.
    $stable = true;
    for ($i = 0; $i < 300; $i++) {
        $stable = $stable && \NumPower\Spike\engineInfo()['isa'] === $baseline;
    }
    var_dump($stable);
}

check_isa();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
bool(true)
bool(true)
bool(true)
bool(true)
string(3) "env"
bool(false)
bool(true)
int(0)
