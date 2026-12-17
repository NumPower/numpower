<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: none
 */

/*
 * NumPower\Spike\userHandlers(): for each arithmetic and compound assignment opcode, whether a user opcode
 * handler is installed. Run it with a tool that may install handlers (Xdebug in each mode, PCOV) to learn
 * which opcodes the tool takes over. Open check S5.
 */

declare(strict_types=1);

require __DIR__ . '/common.php';

sp_probe_ready('user_handlers');

$tools = [];
foreach (['xdebug', 'pcov', 'Zend OPcache', 'Zend Debugger', 'blackfire', 'tideways_xhprof', 'xhprof'] as $name) {
    if (extension_loaded($name)) {
        $tools[$name] = true;
    }
}
$settings = [];
foreach (['xdebug.mode', 'pcov.enabled', 'pcov.directory'] as $key) {
    $value = ini_get($key);
    if ($value !== false) {
        $settings[$key] = $value;
    }
}
sp_data('tools', ['loaded' => $tools, 'settings' => $settings, 'xdebug_env' => getenv('XDEBUG_MODE') ?: null]);
sp_data('userHandlers', \NumPower\Spike\userHandlers());

sp_finish();
