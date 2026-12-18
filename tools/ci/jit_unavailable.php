<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#ci-matrix
 * References: PHP manual: opcache_get_status(), opcache.jit, opcache.log_verbosity_level; PHP 8.4 to 8.6 NEWS and UPGRADING notes on the JIT for Apple Silicon with ZTS
 */
declare(strict_types=1);

/*
 * Prove that the JIT of this PHP is unavailable for the documented reason, so that a CI row that leaves the
 * JIT modes out (macOS arm64 with ZTS) notices when they become possible.
 *
 *   php -n tools/ci/jit_unavailable.php [--ext-dir <dir>]
 *   php -n tools/ci/jit_unavailable.php --self-test
 *
 * The check starts a child PHP with opcache on, opcache.jit=tracing, a 64M JIT buffer and the opcache log level
 * raised to 4, and reads what opcache reports. The documented reasons:
 *
 *   PHP 8.4 and 8.5  opcache is built without a JIT for Apple Silicon with ZTS, so opcache_get_status() has no "jit"
 *                    member at all.
 *   PHP 8.6          the JIT exists there, but it needs pthread_jit_write_protect_np(), which the macOS virtual
 *                    machines of GitHub-hosted runners do not support. Opcache turns the JIT off at startup and logs
 *                    the reason (a warning, hidden at the default log level): the "jit" member reports enabled and
 *                    on as false and a buffer of 0 bytes, and the log names pthread_jit_write_protect_np().
 *
 * --ext-dir is the extension_dir of that PHP; PHP 8.4 loads opcache from it (8.5 and later have opcache built in).
 * Prints one line of JSON and exits 0 (unavailable, for the documented reason) or 1 (anything else, in particular a
 * working JIT: then the JIT rows of this platform can be switched on again). --self-test checks the verdicts on
 * made-up reports and exits 0 or 1.
 */

/**
 * The verdict on what a PHP reported.
 *
 * @param array<string, mixed>|null $jit the "jit" member of opcache_get_status(), null when there is none
 * @return array{ok: bool, reason: string}
 */
function ju_judge(int $versionId, bool $opcacheActive, ?array $jit, string $log): array
{
    if (!$opcacheActive) {
        return ['ok' => false, 'reason' => 'opcache is not active, so nothing is known about its JIT'];
    }
    if ($jit === null) {
        if ($versionId >= 80600) {
            return ['ok' => false, 'reason' => 'opcache reports no JIT member, but PHP 8.6 builds the JIT for this platform: not the documented reason'];
        }
        return ['ok' => true, 'reason' => 'this opcache is built without a JIT (PHP 8.4 and 8.5 do not build it for Apple Silicon with ZTS)'];
    }
    $size = $jit['buffer_size'] ?? 0;
    if (($jit['enabled'] ?? false) || ($jit['on'] ?? false) || (is_int($size) && $size > 0)) {
        return ['ok' => false, 'reason' => 'the JIT is available: enable the JIT modes for this platform again'];
    }
    if ($versionId < 80600) {
        return ['ok' => false, 'reason' => 'opcache reports an inactive JIT member: PHP 8.4 and 8.5 are documented to have none here'];
    }
    if (!str_contains($log, 'pthread_jit_write_protect_np')) {
        return ['ok' => false, 'reason' => 'the JIT is off, but opcache does not name pthread_jit_write_protect_np() as the reason'];
    }
    return ['ok' => true, 'reason' => 'opcache turned the JIT off because pthread_jit_write_protect_np() is not supported (PHP 8.6, Apple Silicon with ZTS)'];
}

/** @return int the number of failed cases */
function ju_self_test(): int
{
    $off = ['enabled' => false, 'on' => false, 'kind' => 5, 'buffer_size' => 0, 'buffer_free' => 0];
    $running = ['enabled' => true, 'on' => true, 'kind' => 5, 'buffer_size' => 67108848, 'buffer_free' => 67000000];
    $named = "Warning: Apple Silicon ZTS JIT requires pthread_jit_write_protect_np() support. JIT disabled.\n";
    $cases = [
        ['8.5 without a JIT member', 80514, true, null, '', true],
        ['8.4 without a JIT member', 80429, true, null, '', true],
        ['8.6 off, reason logged', 80601, true, $off, $named, true],
        ['8.6 off, no reason in the log', 80601, true, $off, '', false],
        ['8.6 off, another reason logged', 80601, true, $off, "Warning: something else. JIT disabled.\n", false],
        ['8.6 with a working JIT', 80601, true, $running, '', false],
        ['8.5 with a working JIT', 80514, true, $running, '', false],
        ['8.6 without a JIT member', 80601, true, null, '', false],
        ['8.5 with an inactive JIT member', 80514, true, $off, $named, false],
        ['opcache not active', 80601, false, null, '', false],
    ];
    $failed = 0;
    foreach ($cases as [$name, $id, $active, $jit, $log, $want]) {
        $got = ju_judge($id, $active, $jit, $log)['ok'];
        if ($got !== $want) {
            fwrite(STDERR, "jit_unavailable self-test FAIL: $name: expected " . ($want ? 'ok' : 'not ok') . "\n");
            $failed++;
        }
    }
    echo 'jit_unavailable self-test: ', count($cases) - $failed, ' passed, ', $failed, " failed\n";
    return $failed;
}

/** What the child PHP reports about opcache, as one line of JSON. */
function ju_child(): never
{
    $loaded = function_exists('opcache_get_status');
    $status = $loaded ? @opcache_get_status(false) : false;
    echo json_encode([
        'php' => PHP_VERSION,
        'id' => PHP_VERSION_ID,
        'zts' => (bool) PHP_ZTS,
        'opcache_loaded' => $loaded,
        'opcache_active' => is_array($status),
        'jit' => is_array($status) ? ($status['jit'] ?? null) : null,
    ], JSON_UNESCAPED_SLASHES), "\n";
    exit(0);
}

/**
 * The zend_extension value that loads opcache on PHP 8.4: the plain name when the given extension directory has
 * it (Linux packages), else the path in the extension directory compiled into PHP (Homebrew keeps it there and
 * points php-config at its pecl directory). The caller runs with -n, so ini_get() gives the compiled-in directory.
 */
function ju_opcache_zend_extension(?string $extDir): string
{
    $names = ['opcache.so', 'php_opcache.dll', 'opcache.dll'];
    foreach ($names as $name) {
        if ($extDir !== null && is_file($extDir . DIRECTORY_SEPARATOR . $name)) {
            return 'opcache';
        }
    }
    $builtin = (string) ini_get('extension_dir');
    foreach ($names as $name) {
        if ($builtin !== '' && is_file($builtin . DIRECTORY_SEPARATOR . $name)) {
            return $builtin . DIRECTORY_SEPARATOR . $name;
        }
    }
    return 'opcache';
}

/** @return array{exit: int, out: string, err: string} */
function ju_run(array $cmd): array
{
    $outFile = tempnam(sys_get_temp_dir(), 'jue');
    $errFile = tempnam(sys_get_temp_dir(), 'juf');
    if ($outFile === false || $errFile === false) {
        fwrite(STDERR, "jit_unavailable.php: cannot create temporary files\n");
        exit(2);
    }
    $proc = proc_open($cmd, [0 => ['pipe', 'r'], 1 => ['file', $outFile, 'w'], 2 => ['file', $errFile, 'w']], $pipes);
    $exit = -1;
    if (is_resource($proc)) {
        fclose($pipes[0]);
        $exit = proc_close($proc);
    }
    $out = (string) file_get_contents($outFile);
    $err = (string) file_get_contents($errFile);
    @unlink($outFile);
    @unlink($errFile);
    return ['exit' => $exit, 'out' => $out, 'err' => $err];
}

function ju_main(array $argv): int
{
    $extDir = null;
    for ($i = 1; $i < count($argv); $i++) {
        $arg = $argv[$i];
        if ($arg === '--self-test') {
            return ju_self_test() === 0 ? 0 : 1;
        }
        if ($arg === '--child') {
            ju_child();
        }
        if ($arg === '--ext-dir' && isset($argv[$i + 1])) {
            $extDir = $argv[++$i];
            continue;
        }
        fwrite(STDERR, "usage: php -n jit_unavailable.php [--ext-dir <dir>] | --self-test\n");
        return 2;
    }

    $ini = [];
    if ($extDir !== null) {
        $ini[] = 'extension_dir=' . $extDir;
    }
    // PHP 8.4 loads opcache as a zend_extension; 8.5 and later have it built in and must not load it.
    if (PHP_VERSION_ID < 80500) {
        $ini[] = 'zend_extension=' . ju_opcache_zend_extension($extDir);
    }
    array_push(
        $ini,
        'opcache.enable=1',
        'opcache.enable_cli=1',
        'opcache.file_update_protection=0',
        'opcache.jit=tracing',
        'opcache.jit_buffer_size=64M',
        'opcache.log_verbosity_level=4',
    );
    $cmd = [PHP_BINARY, '-n'];
    foreach ($ini as $setting) {
        $cmd[] = '-d';
        $cmd[] = $setting;
    }
    $cmd[] = __FILE__;
    $cmd[] = '--child';
    $run = ju_run($cmd);
    // A startup warning can precede the report on standard output: the report is the last line.
    $lines = array_values(array_filter(array_map('trim', explode("\n", $run['out'])), 'strlen'));
    $report = json_decode($lines === [] ? '' : $lines[count($lines) - 1], true);
    if ($run['exit'] !== 0 || !is_array($report)) {
        echo json_encode(['ok' => false, 'reason' => 'the child PHP did not report', 'exit' => $run['exit'],
            'stdout' => substr($run['out'], 0, 500), 'stderr' => substr($run['err'], 0, 1500)], JSON_UNESCAPED_SLASHES), "\n";
        return 1;
    }
    $jit = $report['jit'] ?? null;
    $verdict = ju_judge((int) ($report['id'] ?? 0), (bool) ($report['opcache_active'] ?? false), is_array($jit) ? $jit : null, $run['err'] . $run['out']);
    $report['ok'] = $verdict['ok'];
    $report['reason'] = $verdict['reason'];
    if (!$verdict['ok']) {
        $report['stderr'] = substr($run['err'], 0, 1500);
    }
    echo json_encode($report, JSON_UNESCAPED_SLASHES), "\n";
    return $verdict['ok'] ? 0 : 1;
}

exit(ju_main($argv));
