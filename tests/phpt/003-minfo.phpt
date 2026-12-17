--TEST--
numpower: phpinfo() shows the module information table
--DESCRIPTION--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#lifecycle
References: none
--FILE--
<?php

function check_minfo(): void
{
    $info = \NumPower\Spike\engineInfo();

    ob_start();
    phpinfo(INFO_MODULES);
    $text = (string) ob_get_clean();

    $at = strpos($text, "\nnumpower\n");
    var_dump($at !== false);
    $section = $at === false ? '' : substr($text, $at);

    $rows = [
        'numpower support => enabled',
        'version => 1.0.0-dev',
        'ISA tier used => ' . $info['isa'],
        'ISA tier requested => ' . $info['isa_requested'],
        'ISA override source => ' . $info['isa_source'],
        'ISA tiers compiled => ' . implode(', ', $info['isa_compiled']),
        '_femalloc symbol => ' . ($info['femalloc'] ?? 'not found'),
        'out-of-memory flag readable => ' . ($info['oom_flag_readable'] ? 'yes' : 'no'),
        'ND_DEBUG => ' . ($info['nd_debug'] ? 'yes' : 'no'),
        'ZEND_DEBUG => ' . ($info['zend_debug'] ? 'yes' : 'no'),
        'ZTS => ' . ($info['zts'] ? 'yes' : 'no'),
        'numpower.isa =>',
    ];
    $missing = [];
    foreach ($rows as $row) {
        if (!str_contains($section, $row)) {
            $missing[] = $row;
        }
    }
    var_dump($missing);

    // The overloading warning row only appears when opcache.optimization_level has bit 16 set.
    var_dump(str_contains($section, 'ignore overloading'));
}

check_minfo();
gc_collect_cycles();
var_dump(\NumPower\Debug\liveObjects());
--EXPECT--
bool(true)
array(0) {
}
bool(false)
int(0)
