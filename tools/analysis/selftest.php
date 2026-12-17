<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: Clang Static Analyzer, clang-tidy, cppcheck and MSVC /analyze command-line and output
 *             documentation; SARIF 2.1.0 (OASIS); PHP manual (proc_open, json_decode)
 *
 * Analyser self-test. For every analyser that is installed on this machine it checks two things:
 *
 *   1. The fixtures in tools/analysis/fixtures/ are caught or left alone as designed:
 *        fx_leak.c           a leak must be reported
 *        fx_double_free.c    a double free must be reported
 *        fx_use_after_free.c a use after free must be reported
 *        fx_out_param.c      the single-owner out-parameter pattern (an initialiser fills a
 *                            caller-owned struct, the caller releases it) must give no finding
 *   2. The core (src/core, src/kernels) gives zero findings.
 *
 * The analysers (an analyser that is not installed is reported as SKIP):
 *   csa       clang --analyze (LLVM 23), run on the fixtures and on the amalgamation
 *   tidy      clang-tidy (LLVM 23) with the root .clang-tidy, per file
 *   cppcheck  cppcheck with tools/analysis/numpower.cfg
 *   msvc      cl /analyze with tools/analysis/numpower.ruleset (Windows; SARIF is parsed)
 *   gcc       gcc -fanalyzer; runs only when named with --analyzers
 *
 * Usage (no argument is required):
 *   php tools/analysis/selftest.php [--analyzers=csa,tidy,cppcheck,msvc] [--skip-fixtures]
 *                                   [--skip-core] [--llvm-bin=DIR] [--vcvars=FILE]
 *                                   [--vcvars-args=ARGS] [--require=NAMES] [--keep=DIR] [--verbose]
 *
 *   --llvm-bin     directory of clang and clang-tidy (default: environment variable ND_LLVM_BIN,
 *                  then PATH). Only LLVM 23 is accepted; another version is reported as SKIP.
 *   --vcvars       a vcvars64.bat or vcvarsall.bat; its environment is imported (Windows), so the
 *                  script can run outside a developer command prompt (default: ND_VCVARS)
 *   --vcvars-args  arguments for vcvarsall.bat, for example "x64 -vcvars_ver=14.41"
 *   --require      comma-separated analysers that must not be SKIP (a SKIP then fails the run)
 *   --keep         keep the working files (logs, SARIF) in this directory
 *
 * Exit status: 0 no failure (SKIP is not a failure), 1 at least one FAIL, 2 usage error.
 */

declare(strict_types=1);

if (PHP_VERSION_ID < 80100) {
    fwrite(STDERR, "selftest.php needs PHP 8.1 or newer\n");
    exit(2);
}

error_reporting(E_ALL);
set_error_handler(static function (int $no, string $msg, string $file, int $line): bool {
    if ((error_reporting() & $no) === 0) {
        return false;
    }
    throw new ErrorException($msg, 0, $no, $file, $line);
});

const ST_LLVM_MAJOR = 23;
const ST_TIMEOUT = 900;
const ST_FIXTURES = ['fx_leak.c', 'fx_double_free.c', 'fx_use_after_free.c', 'fx_out_param.c'];

/** What each fixture must produce: the defect kind, or '' for "nothing". */
const ST_FIXTURE_KIND = [
    'fx_leak.c' => 'leak',
    'fx_double_free.c' => 'double_free',
    'fx_use_after_free.c' => 'use_after_free',
    'fx_out_param.c' => '',
];

/**
 * Expected finding per analyser and defect kind: the rule ids that may appear and a pattern for
 * the message ('' = any message). At least one finding must match, and every finding in the
 * fixture file must carry one of the ids.
 */
const ST_EXPECT = [
    'csa' => [
        'leak' => [['unix.Malloc'], '/leak/i'],
        'double_free' => [['unix.Malloc'], '/already (released|freed)|double/i'],
        'use_after_free' => [['unix.Malloc'], '/after it is (released|freed)/i'],
    ],
    'tidy' => [
        'leak' => [['clang-analyzer-unix.Malloc'], '/leak/i'],
        'double_free' => [['clang-analyzer-unix.Malloc'], '/already (released|freed)|double/i'],
        'use_after_free' => [['clang-analyzer-unix.Malloc'], '/after it is (released|freed)/i'],
    ],
    'cppcheck' => [
        'leak' => [['memleak'], ''],
        'double_free' => [['doubleFree'], ''],
        'use_after_free' => [['deallocuse'], ''],
    ],
    // MSVC reports a freed pointer as "uninitialized memory" (C6001); a leak is C6014.
    'msvc' => [
        'leak' => [['C6014'], ''],
        'double_free' => [['C6001', 'C6011', 'C28182', 'C6387', 'C6388'], ''],
        'use_after_free' => [['C6001', 'C6011', 'C28182', 'C6387', 'C6388'], ''],
    ],
    'gcc' => [
        'leak' => [['-Wanalyzer-malloc-leak'], ''],
        'double_free' => [['-Wanalyzer-double-free'], ''],
        'use_after_free' => [['-Wanalyzer-use-after-free'], ''],
    ],
];

const ST_NAMES = [
    'csa' => 'clang --analyze',
    'tidy' => 'clang-tidy',
    'cppcheck' => 'cppcheck',
    'msvc' => 'cl /analyze',
    'gcc' => 'gcc -fanalyzer',
];

// ---------------------------------------------------------------------------------------------
// Small helpers.
// ---------------------------------------------------------------------------------------------

function st_say(string $line = ''): void
{
    fwrite(STDOUT, $line . "\n");
}

function st_is_windows(): bool
{
    return PHP_OS_FAMILY === 'Windows';
}

function st_arch(): string
{
    $m = strtolower(php_uname('m'));
    if ($m === 'x86_64' || $m === 'amd64') {
        return 'x86_64';
    }
    if ($m === 'aarch64' || $m === 'arm64') {
        return 'aarch64';
    }
    return $m;
}

function st_norm(string $path): string
{
    return str_replace('\\', '/', $path);
}

function st_rel(string $path, string $root): string
{
    $p = st_norm($path);
    $r = rtrim(st_norm($root), '/') . '/';
    if (strncasecmp($p, $r, strlen($r)) === 0) {
        return substr($p, strlen($r));
    }
    return $p;
}

/** @return list<string> */
function st_list_c_files(string $dir): array
{
    $out = [];
    if (!is_dir($dir)) {
        return $out;
    }
    $it = new RecursiveIteratorIterator(new RecursiveDirectoryIterator($dir, FilesystemIterator::SKIP_DOTS));
    foreach ($it as $f) {
        if ($f->isFile() && strtolower($f->getExtension()) === 'c') {
            $out[] = st_norm($f->getPathname());
        }
    }
    sort($out);
    return $out;
}

/**
 * Find a program in the given directories first, then on the PATH of the environment the tools
 * will run in (the keys of the environment are compared without regard to case: Windows spells
 * it Path).
 *
 * @param list<string>         $dirs
 * @param array<string,string> $env
 */
function st_find_exe(string $name, array $dirs, array $env): ?string
{
    $names = st_is_windows() ? [$name . '.exe', $name . '.cmd', $name . '.bat'] : [$name];
    $path = '';
    foreach ($env as $k => $v) {
        if (strcasecmp((string) $k, 'PATH') === 0) {
            $path = $v;
        }
    }
    $all = $dirs;
    if ($path !== '') {
        foreach (explode(PATH_SEPARATOR, $path) as $d) {
            if ($d !== '') {
                $all[] = $d;
            }
        }
    }
    foreach ($all as $d) {
        foreach ($names as $n) {
            $p = rtrim($d, '/\\') . DIRECTORY_SEPARATOR . $n;
            if (is_file($p)) {
                return $p;
            }
        }
    }
    return null;
}

/**
 * Run a command (no shell) and capture its output.
 *
 * @param list<string>          $cmd
 * @param array<string,string>  $env
 * @return array{code:int,out:string}
 */
function st_run(array $cmd, string $cwd, array $env, string $logDir, string $tag, int $timeout = ST_TIMEOUT): array
{
    $outFile = $logDir . '/' . $tag . '.stdout.txt';
    $errFile = $logDir . '/' . $tag . '.stderr.txt';
    $desc = [0 => ['pipe', 'r'], 1 => ['file', $outFile, 'w'], 2 => ['file', $errFile, 'w']];
    $proc = proc_open($cmd, $desc, $pipes, $cwd, $env, ['bypass_shell' => true]);
    if (!is_resource($proc)) {
        return ['code' => 127, 'out' => 'cannot start ' . $cmd[0]];
    }
    fclose($pipes[0]);
    $start = time();
    $code = -1;
    while (true) {
        $st = proc_get_status($proc);
        if (!$st['running']) {
            $code = $st['exitcode'];
            break;
        }
        if (time() - $start > $timeout) {
            proc_terminate($proc);
            $code = 124;
            break;
        }
        usleep(20000);
    }
    $rc = proc_close($proc);
    if ($code === -1) {
        $code = $rc;
    }
    $text = (string) @file_get_contents($outFile) . (string) @file_get_contents($errFile);
    return ['code' => $code, 'out' => $text];
}

/**
 * Import the environment of a vcvars batch file (Windows).
 *
 * @return array<string,string>|null
 */
function st_import_vcvars(string $bat, string $args, string $logDir): ?array
{
    if (!st_is_windows() || !is_file($bat)) {
        return null;
    }
    $cmdline = 'cmd.exe /d /s /c ""' . $bat . '" ' . $args . ' >nul 2>nul && set"';
    $desc = [0 => ['pipe', 'r'], 1 => ['pipe', 'w'], 2 => ['pipe', 'w']];
    $proc = proc_open($cmdline, $desc, $pipes);
    if (!is_resource($proc)) {
        return null;
    }
    fclose($pipes[0]);
    $text = (string) stream_get_contents($pipes[1]);
    stream_get_contents($pipes[2]);
    fclose($pipes[1]);
    fclose($pipes[2]);
    proc_close($proc);
    $env = [];
    foreach (preg_split('/\R/', $text) ?: [] as $line) {
        $i = strpos($line, '=');
        if ($i !== false && $i > 0) {
            $env[substr($line, 0, $i)] = substr($line, $i + 1);
        }
    }
    file_put_contents($logDir . '/vcvars-env.txt', $text);
    return $env === [] ? null : $env;
}

// ---------------------------------------------------------------------------------------------
// Finding parsers. A finding is ['file' => string, 'line' => int, 'id' => string, 'msg' => string].
// A tool error is a string (the analyser could not run; that is a FAIL, never a pass).
// ---------------------------------------------------------------------------------------------

/**
 * Parse Clang diagnostics ("file:line:col: warning|error: text [id]"). Notes are skipped; a
 * diagnostic with a -W id is a compiler warning, not a finding of the analyser.
 *
 * @return array{findings:list<array>,errors:list<string>}
 */
function st_parse_clang(string $text): array
{
    $findings = [];
    $errors = [];
    foreach (preg_split('/\R/', $text) ?: [] as $line) {
        if (preg_match('/^(.+?):(\d+):(\d+): (warning|error): (.*?) \[([A-Za-z0-9_.,\-]+)\]\s*$/', $line, $m) === 1) {
            $ids = array_values(array_filter(explode(',', $m[6]), static fn(string $i): bool => $i !== '' && $i[0] !== '-'));
            $id = $ids[0] ?? $m[6];
            if (str_starts_with($m[6], '-W') || str_starts_with($id, '-W')) {
                continue;
            }
            if (str_starts_with($id, 'clang-diagnostic-')) {
                $errors[] = trim($line);
                continue;
            }
            $findings[] = ['file' => st_norm($m[1]), 'line' => (int) $m[2], 'id' => $id, 'msg' => $m[5]];
        } elseif (preg_match('/^(?:.+?:\d+:\d+: )?(?:fatal )?error: /', $line) === 1) {
            $errors[] = trim($line);
        }
    }
    return ['findings' => $findings, 'errors' => $errors];
}

/** @return array{findings:list<array>,errors:list<string>} */
function st_parse_cppcheck(string $text): array
{
    $findings = [];
    $errors = [];
    foreach (preg_split('/\R/', $text) ?: [] as $line) {
        if (preg_match('/^(.*)\|(\d+)\|([A-Za-z0-9_\-]+)\|([a-z]+)\|(.*)$/', $line, $m) === 1) {
            if ($m[3] === 'toomanyconfigs' || $m[4] === 'information') {
                continue;
            }
            $findings[] = ['file' => st_norm($m[1]), 'line' => (int) $m[2], 'id' => $m[3], 'msg' => $m[5]];
        } elseif (preg_match('/^(cppcheck: error|Bailing out)/', $line) === 1) {
            $errors[] = trim($line);
        }
    }
    return ['findings' => $findings, 'errors' => $errors];
}

/**
 * Parse an MSVC SARIF log.
 *
 * @return array{findings:list<array>,errors:list<string>,overrides:list<string>}
 */
function st_parse_sarif(string $path): array
{
    $findings = [];
    $errors = [];
    $overrides = [];
    $raw = is_file($path) ? file_get_contents($path) : false;
    if ($raw === false) {
        return ['findings' => [], 'errors' => ['no SARIF file: ' . $path], 'overrides' => []];
    }
    try {
        $doc = json_decode($raw, true, 512, JSON_THROW_ON_ERROR);
    } catch (JsonException $e) {
        return ['findings' => [], 'errors' => ['bad SARIF: ' . $e->getMessage()], 'overrides' => []];
    }
    foreach ($doc['runs'] ?? [] as $run) {
        $uris = [];
        foreach ($run['artifacts'] ?? [] as $i => $a) {
            $uris[$i] = rawurldecode((string) ($a['location']['uri'] ?? ''));
        }
        foreach ($run['invocations'] ?? [] as $inv) {
            foreach ($inv['ruleConfigurationOverrides'] ?? [] as $o) {
                $overrides[] = (string) ($o['descriptor']['id'] ?? '');
            }
        }
        foreach ($run['results'] ?? [] as $r) {
            $loc = $r['locations'][0]['physicalLocation'] ?? [];
            $idx = $loc['artifactLocation']['index'] ?? null;
            $uri = $loc['artifactLocation']['uri'] ?? ($idx !== null ? ($uris[$idx] ?? '') : '');
            $uri = (string) preg_replace('#^file:///#', '', (string) $uri);
            $findings[] = [
                'file' => st_norm($uri),
                'line' => (int) ($loc['region']['startLine'] ?? 0),
                'id' => (string) ($r['ruleId'] ?? '?'),
                'msg' => (string) ($r['message']['text'] ?? ''),
            ];
        }
    }
    return ['findings' => $findings, 'errors' => $errors, 'overrides' => $overrides];
}

/** @return array{findings:list<array>,errors:list<string>} */
function st_parse_gcc(string $text): array
{
    $findings = [];
    $errors = [];
    foreach (preg_split('/\R/', $text) ?: [] as $line) {
        if (preg_match('/^(.+?):(\d+):(\d+): (warning|error): (.*?) \[(-W[A-Za-z0-9_\-]+)(?:=[^\]]*)?\]\s*$/', $line, $m) === 1) {
            if (str_starts_with($m[6], '-Wanalyzer-')) {
                $findings[] = ['file' => st_norm($m[1]), 'line' => (int) $m[2], 'id' => $m[6], 'msg' => $m[5]];
            }
        } elseif (preg_match('/^(?:.+?:\d+:\d+: )?(?:fatal )?error: /', $line) === 1) {
            $errors[] = trim($line);
        }
    }
    return ['findings' => $findings, 'errors' => $errors];
}

// ---------------------------------------------------------------------------------------------
// The analysers. Each one provides:
//   fixture(string $file): array{findings, errors, note}        analyse one fixture file
//   core(): list<array{label, findings, errors}>                analyse the core, one entry per run
// ---------------------------------------------------------------------------------------------

final class StCtx
{
    /** @var array<string,string> */
    public array $env = [];
    public string $root = '';
    public string $work = '';
    public string $llvmBin = '';
    public bool $verbose = false;
    public string $arch = '';
}

/** Preprocessor macros that the CMake build defines for every translation unit. */
function st_build_defines(StCtx $c, bool $msvcStyle): array
{
    $defs = ['ND_ANALYSIS=1', 'ND_DEBUG=1', 'ND_HAVE_ATTR_MALLOC_DEALLOC=0'];
    if ($c->arch === 'x86_64') {
        array_push($defs, 'ND_HAVE_ISA_X86_64_V2=1', 'ND_HAVE_ISA_X86_64_V3=1', 'ND_HAVE_ISA_X86_64_V4=1');
    } elseif ($c->arch === 'aarch64') {
        $defs[] = 'ND_HAVE_ISA_AARCH64=1';
    }
    return array_map(static fn(string $d): string => ($msvcStyle ? '/D' : '-D') . $d, $defs);
}

/** The -march flag of a kernel directory (GNU and Clang command lines). */
function st_tier_flag(string $file): array
{
    if (preg_match('#/kernels/(x86_64_v[234])/#', $file, $m) === 1) {
        return ['-march=' . str_replace('_', '-', $m[1])];
    }
    return [];
}

function st_clang_tool(StCtx $c, string $name): ?string
{
    return st_find_exe($name, $c->llvmBin !== '' ? [$c->llvmBin] : [], $c->env);
}

/** @return array{ok:bool,path:string,version:string,why:string} */
function st_probe_llvm(StCtx $c, string $tool): array
{
    $exe = st_clang_tool($c, $tool);
    if ($exe === null) {
        return ['ok' => false, 'path' => '', 'version' => '', 'why' => $tool . ' not found'];
    }
    $r = st_run([$exe, '--version'], $c->root, $c->env, $c->work, 'ver-' . $tool);
    $m = [];
    if (preg_match('/(?:clang version|LLVM version) (\d+)\.(\d+)\.(\d+)/', $r['out'], $m) !== 1) {
        return ['ok' => false, 'path' => $exe, 'version' => '?', 'why' => $tool . ' did not report a version'];
    }
    $v = $m[1] . '.' . $m[2] . '.' . $m[3];
    if ((int) $m[1] !== ST_LLVM_MAJOR) {
        return ['ok' => false, 'path' => $exe, 'version' => $v, 'why' => $tool . ' ' . $v . ' found, LLVM ' . ST_LLVM_MAJOR . ' needed (set --llvm-bin or ND_LLVM_BIN)'];
    }
    return ['ok' => true, 'path' => $exe, 'version' => $v, 'why' => ''];
}

// ---- csa: clang --analyze ----------------------------------------------------------------

function st_csa_args(StCtx $c): array
{
    return [
        '--analyze', '-std=c11', ...st_build_defines($c, false),
        '-I', $c->root . '/src/core', '-I', $c->root . '/src/kernels', '-I', $c->root . '/tools/analysis',
        '-Xclang', '-analyzer-werror',
        '-Xclang', '-analyzer-config', '-Xclang', 'unix.DynamicMemoryModeling:Optimistic=true',
        '-Xclang', '-analyzer-output=text',
    ];
}

function st_csa_run(StCtx $c, string $exe, string $file, array $extra, string $tag): array
{
    $cmd = [$exe, ...st_csa_args($c), ...$extra, $file];
    $r = st_run($cmd, $c->root, $c->env, $c->work, $tag);
    $p = st_parse_clang($r['out']);
    if ($r['code'] !== 0 && $p['findings'] === [] && $p['errors'] === []) {
        $p['errors'][] = 'clang exited with ' . $r['code'] . ' and no diagnostic; see ' . $c->work . '/' . $tag . '.*.txt';
    }
    return $p;
}

// ---- tidy: clang-tidy --------------------------------------------------------------------

function st_tidy_run(StCtx $c, string $exe, string $file, string $tag): array
{
    $cmd = [$exe, '--quiet', '--use-color=false', $file, '--', '-std=c11', ...st_build_defines($c, false),
        '-I', $c->root . '/src/core', ...st_tier_flag($file)];
    $r = st_run($cmd, $c->root, $c->env, $c->work, $tag);
    $p = st_parse_clang($r['out']);
    if ($r['code'] !== 0 && $p['findings'] === [] && $p['errors'] === []) {
        $p['errors'][] = 'clang-tidy exited with ' . $r['code'] . ' and no diagnostic; see ' . $c->work . '/' . $tag . '.*.txt';
    }
    return $p;
}

// ---- cppcheck ----------------------------------------------------------------------------

function st_cppcheck_run(StCtx $c, string $exe, array $targets, string $tag): array
{
    $cmd = [$exe, '--library=' . $c->root . '/tools/analysis/numpower.cfg', '--check-level=exhaustive',
        '--error-exitcode=1', '--enable=warning,portability,performance', '--inline-suppr',
        '--language=c', '--std=c11', '--quiet', '--template={file}|{line}|{id}|{severity}|{message}',
        '-I', $c->root . '/src/core', '-I', $c->root . '/src/kernels', '-I', $c->root . '/src/generated',
        ...$targets];
    $r = st_run($cmd, $c->root, $c->env, $c->work, $tag);
    $p = st_parse_cppcheck($r['out']);
    if ($r['code'] !== 0 && $p['findings'] === [] && $p['errors'] === []) {
        $p['errors'][] = 'cppcheck exited with ' . $r['code'] . ' and no finding; see ' . $c->work . '/' . $tag . '.*.txt';
    }
    return $p;
}

// ---- msvc: cl /analyze -------------------------------------------------------------------

function st_msvc_run(StCtx $c, string $cl, string $file, array $extra, string $tag): array
{
    $sarif = $c->work . '/' . $tag . '.sarif';
    @unlink($sarif);
    $cmd = [$cl, '/nologo', '/c', '/analyze', '/analyze:external-',
        '/analyze:ruleset', $c->root . '/tools/analysis/numpower.ruleset',
        '/analyze:log:format:sarif', '/analyze:log', $sarif,
        '/std:c11', '/Zc:preprocessor', '/W4', '/utf-8', ...st_build_defines($c, true),
        '/I', $c->root . '/src/core', '/I', $c->root . '/src/kernels', ...$extra,
        '/Fo' . $c->work . '/' . $tag . '.obj', $file];
    $r = st_run($cmd, $c->root, $c->env, $c->work, $tag);
    $p = st_parse_sarif($sarif);
    if ($r['code'] !== 0) {
        $p['errors'][] = 'cl exited with ' . $r['code'] . '; see ' . $c->work . '/' . $tag . '.stdout.txt';
    }
    // C6800: the rule set could not be parsed and cl ignored it (the localised text is not matched).
    if (preg_match('/C6800/', $r['out']) === 1) {
        $p['errors'][] = 'warning C6800: cl could not load tools/analysis/numpower.ruleset';
    }
    return $p;
}

// ---- gcc: -fanalyzer (opt-in) --------------------------------------------------------------

function st_gcc_run(StCtx $c, string $gcc, string $file, array $extra, string $tag): array
{
    $cmd = [$gcc, '-std=c11', '-c', '-o', $c->work . '/' . $tag . '.o', '-fanalyzer',
        ...st_build_defines($c, false), '-I', $c->root . '/src/core', '-I', $c->root . '/src/kernels',
        '-ffp-contract=off', ...$extra, $file];
    $r = st_run($cmd, $c->root, $c->env, $c->work, $tag);
    $p = st_parse_gcc($r['out']);
    if ($r['code'] !== 0 && $p['findings'] === [] && $p['errors'] === []) {
        $p['errors'][] = 'gcc exited with ' . $r['code'] . ' and no analyzer finding; see ' . $c->work . '/' . $tag . '.*.txt';
    }
    return $p;
}

// ---------------------------------------------------------------------------------------------
// Evaluation and reporting.
// ---------------------------------------------------------------------------------------------

/**
 * Judge the findings of one fixture run.
 *
 * @param list<array> $findings
 * @param list<string> $errors
 * @return array{status:string,detail:string}
 */
function st_judge_fixture(string $analyzer, string $fixture, array $findings, array $errors): array
{
    if ($errors !== []) {
        return ['status' => 'FAIL', 'detail' => 'tool error: ' . $errors[0]];
    }
    $mine = array_values(array_filter($findings, static fn(array $f): bool => basename($f['file']) === $fixture));
    $kind = ST_FIXTURE_KIND[$fixture];
    if ($kind === '') {
        if ($mine === []) {
            return ['status' => 'PASS', 'detail' => 'no finding'];
        }
        return ['status' => 'FAIL', 'detail' => 'unexpected finding: ' . $mine[0]['id'] . ' line ' . $mine[0]['line'] . ': ' . $mine[0]['msg']];
    }
    [$ids, $pattern] = ST_EXPECT[$analyzer][$kind];
    $hit = null;
    foreach ($mine as $f) {
        if (in_array($f['id'], $ids, true) && ($pattern === '' || preg_match($pattern, $f['msg']) === 1)) {
            $hit = $f;
            break;
        }
    }
    if ($hit === null) {
        if ($mine === []) {
            return ['status' => 'FAIL', 'detail' => 'not caught: expected ' . implode(' or ', $ids) . ', got no finding in the fixture'];
        }
        return ['status' => 'FAIL', 'detail' => 'not caught: expected ' . implode(' or ', $ids) . ', got ' . $mine[0]['id'] . ': ' . $mine[0]['msg']];
    }
    foreach ($mine as $f) {
        if (!in_array($f['id'], $ids, true)) {
            return ['status' => 'FAIL', 'detail' => 'caught, but also unexpected ' . $f['id'] . ' line ' . $f['line'] . ': ' . $f['msg']];
        }
    }
    return ['status' => 'PASS', 'detail' => $hit['id'] . ' line ' . $hit['line']];
}

/**
 * @param list<array> $findings
 * @param list<string> $errors
 * @return array{status:string,detail:string}
 */
function st_judge_core(array $findings, array $errors, string $root): array
{
    if ($errors !== []) {
        return ['status' => 'FAIL', 'detail' => 'tool error: ' . $errors[0]];
    }
    if ($findings === []) {
        return ['status' => 'PASS', 'detail' => 'zero findings'];
    }
    $f = $findings[0];
    return ['status' => 'FAIL', 'detail' => count($findings) . ' finding(s); first: ' . $f['id'] . ' ' . st_rel($f['file'], $root) . ':' . $f['line'] . ': ' . $f['msg']];
}

function st_usage(string $why): void
{
    fwrite(STDERR, $why . "\nusage: php tools/analysis/selftest.php [--analyzers=csa,tidy,cppcheck,msvc] [--skip-fixtures] [--skip-core]\n"
        . "       [--llvm-bin=DIR] [--vcvars=FILE] [--vcvars-args=ARGS] [--require=NAMES] [--keep=DIR] [--verbose]\n");
    exit(2);
}

function st_rmtree(string $dir): void
{
    if (!is_dir($dir)) {
        return;
    }
    $it = new RecursiveIteratorIterator(new RecursiveDirectoryIterator($dir, FilesystemIterator::SKIP_DOTS), RecursiveIteratorIterator::CHILD_FIRST);
    foreach ($it as $f) {
        $f->isDir() ? @rmdir($f->getPathname()) : @unlink($f->getPathname());
    }
    @rmdir($dir);
}

function st_main(array $argv): int
{
    $opt = ['analyzers' => '', 'skip-fixtures' => false, 'skip-core' => false, 'llvm-bin' => '', 'vcvars' => '',
        'vcvars-args' => '', 'require' => '', 'keep' => '', 'verbose' => false];
    for ($i = 1; $i < count($argv); $i++) {
        $a = $argv[$i];
        if (!str_starts_with($a, '--')) {
            st_usage('unexpected argument: ' . $a);
        }
        $a = substr($a, 2);
        $val = null;
        if (str_contains($a, '=')) {
            [$a, $val] = explode('=', $a, 2);
        }
        if (!array_key_exists($a, $opt)) {
            st_usage('unknown option: --' . $a);
        }
        if (is_bool($opt[$a])) {
            $opt[$a] = true;
        } else {
            if ($val === null) {
                $i++;
                $val = $argv[$i] ?? null;
                if ($val === null) {
                    st_usage('--' . $a . ' needs a value');
                }
            }
            $opt[$a] = $val;
        }
    }

    $c = new StCtx();
    $c->root = st_norm(dirname(__DIR__, 2));
    $c->arch = st_arch();
    $c->verbose = (bool) $opt['verbose'];
    $env = getenv();
    $c->env = is_array($env) ? $env : [];

    $keep = (string) $opt['keep'];
    $c->work = st_norm($keep !== '' ? $keep : sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'nd-selftest-' . getmypid());
    if (!is_dir($c->work) && !mkdir($c->work, 0777, true)) {
        st_usage('cannot create the working directory ' . $c->work);
    }

    $c->llvmBin = (string) $opt['llvm-bin'];
    if ($c->llvmBin === '') {
        $e = getenv('ND_LLVM_BIN');
        $c->llvmBin = is_string($e) ? $e : '';
    }
    $vcvars = (string) $opt['vcvars'];
    if ($vcvars === '') {
        $e = getenv('ND_VCVARS');
        $vcvars = is_string($e) ? $e : '';
    }
    $vcvarsArgs = (string) $opt['vcvars-args'];
    if ($vcvars !== '') {
        $imported = st_import_vcvars($vcvars, $vcvarsArgs, $c->work);
        if ($imported === null) {
            st_usage('could not import the environment of ' . $vcvars . ' (Windows only, the file must exist)');
        }
        $c->env = $imported;
    }

    $wanted = $opt['analyzers'] === '' ? ['csa', 'tidy', 'cppcheck', 'msvc'] : array_values(array_filter(explode(',', (string) $opt['analyzers'])));
    foreach ($wanted as $w) {
        if (!isset(ST_NAMES[$w])) {
            st_usage('unknown analyser: ' . $w . ' (known: ' . implode(', ', array_keys(ST_NAMES)) . ')');
        }
    }
    $required = $opt['require'] === '' ? [] : explode(',', (string) $opt['require']);

    $fixtureDir = $c->root . '/tools/analysis/fixtures';
    foreach (ST_FIXTURES as $f) {
        if (!is_file($fixtureDir . '/' . $f)) {
            st_usage('missing fixture ' . $fixtureDir . '/' . $f);
        }
    }
    $coreFiles = [...st_list_c_files($c->root . '/src/core'), ...st_list_c_files($c->root . '/src/kernels'),
        ...st_list_c_files($c->root . '/src/generated')];
    $amalgamation = $c->root . '/tools/analysis/nd_core_all.c';

    st_say('NumPower analyser self-test (' . PHP_OS_FAMILY . ', ' . $c->arch . ', PHP ' . PHP_VERSION . ')');
    st_say('repository: ' . $c->root);
    st_say('');

    /** @var list<array{analyzer:string,item:string,status:string,detail:string}> $rows */
    $rows = [];
    $record = static function (string $status, string $an, string $item, string $detail) use (&$rows): void {
        $rows[] = ['analyzer' => $an, 'item' => $item, 'status' => $status, 'detail' => $detail];
        st_say(sprintf('%-5s %-10s %-34s %s', $status, $an, $item, $detail));
    };
    $skipped = [];

    foreach ($wanted as $an) {
        $title = ST_NAMES[$an];
        // ---- availability -------------------------------------------------------------------
        $exe = null;
        $version = '';
        $why = '';
        switch ($an) {
            case 'csa':
                $p = st_probe_llvm($c, 'clang');
                $exe = $p['ok'] ? $p['path'] : null;
                $version = $p['version'];
                $why = $p['why'];
                break;
            case 'tidy':
                $p = st_probe_llvm($c, 'clang-tidy');
                $exe = $p['ok'] ? $p['path'] : null;
                $version = $p['version'];
                $why = $p['why'];
                break;
            case 'cppcheck':
                $exe = st_find_exe('cppcheck', [], $c->env);
                if ($exe === null) {
                    $why = 'cppcheck not found';
                } else {
                    $r = st_run([$exe, '--version'], $c->root, $c->env, $c->work, 'ver-cppcheck');
                    $version = preg_match('/Cppcheck (\S+)/', $r['out'], $m) === 1 ? $m[1] : '?';
                }
                break;
            case 'msvc':
                if (!st_is_windows()) {
                    $why = 'cl exists on Windows only';
                } else {
                    $exe = st_find_exe('cl', [], $c->env);
                    if ($exe === null) {
                        $why = 'cl not found (run from a developer command prompt or pass --vcvars)';
                    } else {
                        $r = st_run([$exe], $c->root, $c->env, $c->work, 'ver-cl');
                        $version = preg_match('/\b(19\.\d+\.\d+)/', $r['out'], $m) === 1 ? $m[1] : '?';
                    }
                }
                break;
            case 'gcc':
                $exe = st_find_exe('gcc-14', [], $c->env) ?? st_find_exe('gcc', [], $c->env);
                if ($exe === null) {
                    $why = 'gcc not found';
                } else {
                    $r = st_run([$exe, '-dumpfullversion'], $c->root, $c->env, $c->work, 'ver-gcc');
                    $version = trim($r['out']);
                }
                break;
        }
        if ($exe === null) {
            $record('SKIP', $an, $title, $why);
            $skipped[] = $an;
            continue;
        }
        st_say('--- ' . $title . ' ' . $version . ' (' . st_rel($exe, $c->root) . ')');

        // ---- fixtures -----------------------------------------------------------------------
        if (!$opt['skip-fixtures']) {
            foreach (ST_FIXTURES as $fx) {
                $file = $fixtureDir . '/' . $fx;
                $tag = $an . '-' . pathinfo($fx, PATHINFO_FILENAME);
                $res = match ($an) {
                    'csa' => st_csa_run($c, $exe, $file, [], $tag),
                    'tidy' => st_tidy_run($c, $exe, $file, $tag),
                    'cppcheck' => st_cppcheck_run($c, $exe, [$file], $tag),
                    'msvc' => st_msvc_run($c, $exe, $file, [], $tag),
                    'gcc' => st_gcc_run($c, $exe, $file, [], $tag),
                };
                $j = st_judge_fixture($an, $fx, $res['findings'], $res['errors']);
                $record($j['status'], $an, 'fixtures/' . $fx, $j['detail']);
            }
        }

        // ---- core ---------------------------------------------------------------------------
        if (!$opt['skip-core']) {
            $runs = [];
            switch ($an) {
                case 'csa':
                    $tiers = $c->arch === 'x86_64' ? ['-march=x86-64-v4'] : [];
                    $a1 = st_csa_run($c, $exe, $amalgamation, [], 'csa-core-default');
                    $runs[] = ['nd_core_all.c (default flags)', $a1['findings'], $a1['errors']];
                    $a2 = st_csa_run($c, $exe, $amalgamation, $tiers, 'csa-core-alltiers');
                    $runs[] = ['nd_core_all.c (all tiers)', $a2['findings'], $a2['errors']];
                    break;
                case 'tidy':
                    $all = [];
                    $errs = [];
                    foreach ($coreFiles as $k => $f) {
                        $t = st_tidy_run($c, $exe, $f, 'tidy-core-' . $k);
                        $all = [...$all, ...$t['findings']];
                        $errs = [...$errs, ...$t['errors']];
                    }
                    $runs[] = [count($coreFiles) . ' core files', $all, $errs];
                    break;
                case 'cppcheck':
                    $t = st_cppcheck_run($c, $exe, array_values(array_filter([$c->root . '/src/core', $c->root . '/src/kernels', is_dir($c->root . '/src/generated') ? $c->root . '/src/generated' : ''])), 'cppcheck-core');
                    $runs[] = ['src/core src/kernels', $t['findings'], $t['errors']];
                    break;
                case 'msvc':
                    $extra = $c->arch === 'x86_64' ? ['/arch:AVX512'] : [];
                    $t = st_msvc_run($c, $exe, $amalgamation, $extra, 'msvc-core');
                    $runs[] = ['nd_core_all.c (/arch:AVX512)', $t['findings'], $t['errors']];
                    break;
                case 'gcc':
                    $tiers = $c->arch === 'x86_64' ? ['-march=x86-64-v4'] : [];
                    $t = st_gcc_run($c, $exe, $amalgamation, $tiers, 'gcc-core');
                    $runs[] = ['nd_core_all.c (all tiers)', $t['findings'], $t['errors']];
                    break;
            }
            foreach ($runs as [$label, $findings, $errors]) {
                $j = st_judge_core($findings, $errors, $c->root);
                $record($j['status'], $an, 'core: ' . $label, $j['detail']);
            }
        }
    }

    // ---- summary --------------------------------------------------------------------------
    $count = ['PASS' => 0, 'FAIL' => 0, 'SKIP' => 0];
    foreach ($rows as $r) {
        $count[$r['status']]++;
    }
    foreach ($required as $name) {
        if (in_array($name, $skipped, true)) {
            $count['FAIL']++;
            st_say('FAIL ' . $name . ' is required (--require) but was skipped');
        }
    }
    st_say('');
    foreach ($rows as $r) {
        if ($r['analyzer'] === 'cppcheck' && $r['item'] === 'fixtures/fx_out_param.c' && $r['status'] === 'PASS') {
            st_say('note: cppcheck models the in-place out-parameter (fx_out_param.c gives no finding).');
        }
    }
    st_say(sprintf('summary: %d PASS, %d FAIL, %d SKIP', $count['PASS'], $count['FAIL'], $count['SKIP']));
    if ($keep === '') {
        st_rmtree($c->work);
    } else {
        st_say('working files kept in ' . $c->work);
    }
    return $count['FAIL'] > 0 ? 1 : 0;
}

exit(st_main($argv));
