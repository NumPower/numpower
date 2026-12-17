<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: none
 * References: PHP manual: opcache_get_status(), opcache.jit
 */
declare(strict_types=1);

/*
 * Prove that the JIT state of this PHP process is the requested one, so that a
 * test run labelled "tracing" or "function" really ran with that JIT.
 *
 *   php [-n -d <ini> ...] tools/ci/jit_assert.php <off|tracing|function>
 *
 * Prints one line of JSON and exits 0 (state confirmed) or 1 (not confirmed).
 *
 * off:      passes when opcache is not loaded, not enabled for this SAPI, or its
 *           JIT is not on.
 * tracing / function:
 *           the JIT must be enabled and on, of the requested kind (trigger 5 for
 *           tracing, 0 for function; opcache.jit is accepted as a fallback), this
 *           script must show up in the opcache script cache, and compiling and
 *           running a hot float loop must consume JIT buffer space.
 *
 * The loop lives in a throw-away file that is required after the first buffer
 * reading: with the function JIT, code is compiled when its file is loaded, so a
 * loop inside this very script would already be compiled before the first
 * reading.
 */

const NP_JIT_KIND = ['tracing' => 5, 'function' => 0];
const NP_JIT_INI = ['tracing' => ['tracing', '1254'], 'function' => ['function', '1205']];

function np_finish(array $result, bool $ok): never
{
    $result['ok'] = $ok;
    echo json_encode($result, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE), "\n";
    exit($ok ? 0 : 1);
}

function np_norm_path(string $path): string
{
    return strtolower(str_replace('/', '\\', $path));
}

/** @param array<int|string, mixed> $scripts */
function np_script_cached(array $scripts, string $file): bool
{
    $real = realpath($file);
    if ($real === false) {
        return false;
    }
    $want = np_norm_path($real);
    foreach (array_keys($scripts) as $key) {
        if (np_norm_path((string) $key) === $want) {
            return true;
        }
    }
    return false;
}

$mode = $argv[1] ?? '';
if (!in_array($mode, ['off', 'tracing', 'function'], true)) {
    fwrite(STDERR, "usage: php jit_assert.php <off|tracing|function>\n");
    np_finish(['mode' => $mode, 'error' => 'usage'], false);
}

$result = ['mode' => $mode, 'php' => PHP_VERSION, 'zts' => (bool) PHP_ZTS];
$haveOpcache = function_exists('opcache_get_status');
$status = $haveOpcache ? @opcache_get_status(false) : false;
$result['opcache_loaded'] = $haveOpcache;
$result['opcache_enabled'] = is_array($status);

if ($mode === 'off') {
    if (!is_array($status)) {
        $result['reason'] = 'opcache is not active';
        np_finish($result, true);
    }
    $jit = $status['jit'] ?? [];
    $on = (bool) ($jit['on'] ?? false);
    $result['jit_on'] = $on;
    if ($on) {
        $result['reason'] = 'the JIT is on';
    }
    np_finish($result, !$on);
}

// tracing or function
$fail = [];
if (!$haveOpcache) {
    $fail[] = 'opcache is not loaded';
    np_finish($result + ['fail' => $fail], false);
}
if (!is_array($status)) {
    $fail[] = 'opcache is not enabled for this SAPI (opcache.enable_cli=1 missing?)';
    np_finish($result + ['fail' => $fail], false);
}
$jit = $status['jit'] ?? null;
if (!is_array($jit)) {
    $fail[] = 'opcache reports no JIT section';
    np_finish($result + ['fail' => $fail], false);
}

$result['jit_enabled'] = (bool) ($jit['enabled'] ?? false);
$result['jit_on'] = (bool) ($jit['on'] ?? false);
$result['jit_kind'] = $jit['kind'] ?? null;
$result['jit_ini'] = (string) ini_get('opcache.jit');
$result['buffer_size'] = $jit['buffer_size'] ?? null;
if (!$result['jit_enabled']) {
    $fail[] = 'jit.enabled is false';
}
if (!$result['jit_on']) {
    $fail[] = 'jit.on is false';
}

$kindOk = false;
if (is_int($result['jit_kind'])) {
    $kindOk = $result['jit_kind'] === NP_JIT_KIND[$mode];
} else {
    $kindOk = in_array(strtolower($result['jit_ini']), NP_JIT_INI[$mode], true);
}
$result['kind_ok'] = $kindOk;
if (!$kindOk) {
    $fail[] = 'jit kind does not match "' . $mode . '"';
}

// The probe file is made to look old so that opcache.file_update_protection cannot keep it out of the cache.
$probe = sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'np_jit_probe_' . getmypid() . '.php';
$code = <<<'PHP'
<?php
function np_jit_probe(int $n): float
{
    $x = 1.0;
    $acc = 0.0;
    for ($i = 0; $i < $n; $i++) {
        $x = $x * 1.0000001 + 0.5;
        $acc += $x * 0.25 - $acc * 0.001;
    }
    return $acc;
}
PHP;
if (@file_put_contents($probe, $code) === false) {
    $fail[] = 'cannot write the probe file ' . $probe;
    np_finish($result + ['fail' => $fail], false);
}
@touch($probe, time() - 3600);

try {
    $before = $jit['buffer_free'] ?? null;
    require $probe;
    $value = np_jit_probe(200000);
    $after = (@opcache_get_status(false)['jit']['buffer_free'] ?? null);
    $full = @opcache_get_status(true);
    $scripts = is_array($full) && isset($full['scripts']) && is_array($full['scripts']) ? $full['scripts'] : [];
    $result['probe_value_finite'] = is_finite($value);
    $result['buffer_free_before'] = $before;
    $result['buffer_free_after'] = $after;
    $result['script_cached'] = np_script_cached($scripts, __FILE__);
    $result['probe_cached'] = np_script_cached($scripts, $probe);
} finally {
    @unlink($probe);
}

if (!$result['script_cached']) {
    $fail[] = 'this script is not in the opcache script cache';
}
if (!$result['probe_cached']) {
    $fail[] = 'the probe file is not in the opcache script cache';
}
if (!is_int($before) || !is_int($after) || !($after < $before)) {
    $fail[] = 'jit.buffer_free did not decrease: nothing was compiled';
}
if (!$result['probe_value_finite']) {
    $fail[] = 'the hot loop produced a non-finite value';
}

if ($fail !== []) {
    $result['fail'] = $fail;
}
np_finish($result, $fail === []);
