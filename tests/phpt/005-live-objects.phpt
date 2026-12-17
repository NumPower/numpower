--TEST--
numpower: the live-object counter starts at zero
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#leak-checks
References: none
--FILE--
<?php

function check_live_objects(): void
{
    var_dump(\NumPower\Debug\liveObjects());

    // Repeated so that the tracing JIT compiles the loop.
    $last = -1;
    for ($i = 0; $i < 300; $i++) {
        $last = \NumPower\Debug\liveObjects();
    }
    var_dump($last);
}

check_live_objects();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
int(0)
int(0)
int(0)
