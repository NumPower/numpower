--TEST--
numpower spike: object layout of a release build (384 bytes, 368 allocated)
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
if (\NumPower\Spike\engineInfo()['nd_debug']) {
    die('skip this build has ND_DEBUG=1; the debug layout is checked by 111-layout-debug');
}
--FILE--
<?php

function check_layout_release(): void
{
    $info = \NumPower\Spike\engineInfo();

    // sizeof(php_ndarray) and the allocation without the unused property slot of zend_object. Exact values,
    // so that a change of the layout fails loudly; the bin of the memory manager for 368 bytes is 384.
    var_dump($info['object_size']);
    var_dump($info['object_alloc_size']);
    var_dump($info['nd_debug']);
    var_dump($info['object_size'] - $info['object_alloc_size']);

    // Repeated so that the tracing JIT compiles the loop.
    $same = true;
    for ($i = 0; $i < 300; $i++) {
        $now = \NumPower\Spike\engineInfo();
        $same = $same && $now['object_size'] === 384 && $now['object_alloc_size'] === 368;
    }
    var_dump($same);
}

check_layout_release();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
int(384)
int(368)
bool(false)
int(16)
bool(true)
int(0)
