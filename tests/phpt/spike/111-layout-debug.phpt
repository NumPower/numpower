--TEST--
numpower spike: object layout of a debug build (408 bytes, 392 allocated)
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#object-layout
References: none
--SKIPIF--
<?php
if (!extension_loaded('numpower')) {
    die('skip numpower is not loaded');
}
if (!\NumPower\Spike\engineInfo()['nd_debug']) {
    die('skip this build has ND_DEBUG=0; the release layout is checked by 111-layout-release');
}
--FILE--
<?php

function check_layout_debug(): void
{
    $info = \NumPower\Spike\engineInfo();

    // Debug builds add the magic and owner fields of the storage header (16 bytes) and the canary (8 bytes).
    var_dump($info['object_size']);
    var_dump($info['object_alloc_size']);
    var_dump($info['nd_debug']);
    var_dump($info['object_size'] - $info['object_alloc_size']);

    // Repeated so that the tracing JIT compiles the loop.
    $same = true;
    for ($i = 0; $i < 300; $i++) {
        $now = \NumPower\Spike\engineInfo();
        $same = $same && $now['object_size'] === 408 && $now['object_alloc_size'] === 392;
    }
    var_dump($same);
}

check_layout_debug();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
int(408)
int(392)
bool(true)
int(16)
bool(true)
int(0)
