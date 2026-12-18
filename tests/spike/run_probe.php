<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#fusion-probe
 * References: PHP manual: proc_open(), opcache.jit, phpdbg command line options
 */

/*
 * The probe runner (spike, removed when the binding lands).
 *
 *   php run_probe.php --php <php.exe> [--ext <dll|so>] [--ext-dir <dir>] [--opcache-zend-ext]
 *                     [--modes off,function,tracing,nocache] [--phpdbg <phpdbg.exe>] [--out <json>]
 *                     [--cost] [--extra-ini k=v,...]
 *   further options: --cases a,b,c  --cost-modes m1,m2  --cost-rounds N  --cost-iterations N
 *                    --cost-variants add,chain,assign  --move-iterations N  --keep-going  --timeout seconds
 *                    --jit-unavailable
 *   php run_probe.php --from-json <json>   prints the summary of a document that an earlier run wrote
 *
 * For every mode it runs every case of tests/spike/cases in a fresh process and parses the sections that the
 * case prints (see cases/common.php). The modes:
 *
 *   off      opcache on, JIT disabled
 *   function opcache on, JIT function, opcache.jit_buffer_size=64M
 *   tracing  opcache on, JIT tracing, opcache.jit_buffer_size=64M, the four hot counters at 1
 *   nocache  opcache.enable_cli=0
 *
 * each with opcache.file_update_protection=0. Before the cases of a mode the JIT state is asserted with
 * tools/ci/jit_assert.php; a mode whose assertion fails is reported and not run. With --phpdbg every case also
 * runs under "phpdbg -qrr". With --cost the predicate cost of cases/cost_add.php is measured.
 *
 * --jit-unavailable says that this PHP has no usable JIT for a documented reason (Apple Silicon with ZTS, see
 * docs/spec/build.md#ci-matrix): a function or tracing mode whose assertion fails is then reported as unavailable
 * and does not count as a failure. A mode whose assertion passes runs as usual, and every other failure still counts.
 * Whether the JIT really is unavailable for the documented reason is checked by tools/ci/jit_unavailable.php.
 *
 * Output: one JSON document at --out (always outside the repository) and a Markdown summary on standard output.
 * tests/spike/README.md explains how the numbers map to the decision rules.
 */

declare(strict_types=1);

if (PHP_VERSION_ID < 80400) {
    fwrite(STDERR, "run_probe.php needs PHP 8.4 or newer\n");
    exit(2);
}

error_reporting(E_ALL);

const RP_ALL_MODES = ['off', 'function', 'tracing', 'nocache'];

/** The cases, in the order they run. cost_add.php, common.php and property_kinds_84.php are not cases. */
const RP_CASES = [
    'chain8', 'pair', 'gmp', 'branches', 'silence', 'generator', 'fiber', 'assign_op', 'multiline',
    'user_handlers', 'property_kinds', 'incdec', 'stale_opline', 'move_hot',
];

/** Bytes of standard error that are kept per run in the JSON document. */
const RP_STDERR_KEEP = 3000;

/** The strings in the output of a run that mean something went wrong in the engine or the sanitizers. */
const RP_PROBLEM_PATTERNS = [
    'AddressSanitizer', 'LeakSanitizer', 'runtime error:', 'memory leaks detected', 'LEAKED', 'Segmentation fault',
    'Fatal error', 'Assertion', 'zend_mm_heap corrupted', 'numpower: ', 'ERROR: ',
];

// ---------------------------------------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------------------------------------

/** @return array<string, mixed> */
function rp_parse_args(array $argv): array
{
    $opts = [
        'php' => null, 'ext' => null, 'ext-dir' => null, 'opcache-zend-ext' => false,
        'modes' => RP_ALL_MODES, 'phpdbg' => null, 'out' => null, 'cost' => false, 'extra-ini' => [],
        'cases' => RP_CASES, 'cost-modes' => null, 'cost-rounds' => 7, 'cost-iterations' => 2000000,
        'cost-variants' => ['add', 'chain', 'assign'], 'move-iterations' => 100000, 'keep-going' => false,
        'timeout' => 900, 'from-json' => null, 'jit-unavailable' => false,
    ];
    $valued = ['php', 'ext', 'ext-dir', 'modes', 'phpdbg', 'out', 'extra-ini', 'cases', 'cost-modes', 'cost-rounds',
        'cost-iterations', 'cost-variants', 'move-iterations', 'timeout', 'from-json'];
    $flags = ['opcache-zend-ext', 'cost', 'keep-going', 'jit-unavailable'];
    for ($i = 1; $i < count($argv); $i++) {
        $arg = $argv[$i];
        if (!str_starts_with($arg, '--')) {
            rp_usage("unexpected argument: $arg");
        }
        $name = substr($arg, 2);
        $value = null;
        if (($eq = strpos($name, '=')) !== false) {
            $value = substr($name, $eq + 1);
            $name = substr($name, 0, $eq);
        }
        if (in_array($name, $flags, true)) {
            $opts[$name] = true;
            continue;
        }
        if (!in_array($name, $valued, true)) {
            rp_usage("unknown option: --$name");
        }
        if ($value === null) {
            $value = $argv[++$i] ?? null;
            if ($value === null) {
                rp_usage("--$name needs a value");
            }
        }
        $opts[$name] = $value;
    }
    foreach (['modes', 'cases', 'cost-modes', 'cost-variants', 'extra-ini'] as $listed) {
        if (is_string($opts[$listed])) {
            $opts[$listed] = array_values(array_filter(array_map('trim', explode(',', $opts[$listed])), 'strlen'));
        }
    }
    foreach (['cost-rounds', 'cost-iterations', 'move-iterations', 'timeout'] as $number) {
        $opts[$number] = (int) $opts[$number];
    }
    if ($opts['php'] === null && $opts['from-json'] === null) {
        rp_usage('--php is required');
    }
    foreach ($opts['modes'] as $mode) {
        if (!in_array($mode, RP_ALL_MODES, true)) {
            rp_usage("unknown mode: $mode");
        }
    }
    foreach ($opts['cases'] as $case) {
        if (!in_array($case, RP_CASES, true)) {
            rp_usage("unknown case: $case");
        }
    }
    if ($opts['cost-modes'] === null) {
        $opts['cost-modes'] = array_values(array_diff($opts['modes'], ['nocache']));
    }
    return $opts;
}

function rp_usage(string $error): never
{
    fwrite(STDERR, "run_probe.php: $error\n");
    fwrite(STDERR, "usage: php run_probe.php --php <php> [--ext <dll|so>] [--ext-dir <dir>] [--opcache-zend-ext]\n"
        . "       [--modes off,function,tracing,nocache] [--phpdbg <phpdbg>] [--out <json>] [--cost]\n"
        . "       [--extra-ini k=v,...] [--cases a,b] [--cost-modes m1,m2] [--cost-rounds N] [--cost-iterations N]\n"
        . "       [--cost-variants add,chain,assign] [--move-iterations N] [--keep-going] [--timeout seconds]\n"
        . "       [--jit-unavailable]\n"
        . "       php run_probe.php --from-json <json>\n");
    exit(2);
}

// ---------------------------------------------------------------------------------------------------------
// Running PHP
// ---------------------------------------------------------------------------------------------------------

/** The command that runs a script: the binary, its fixed options, the ini settings, the script and its arguments. */
function rp_command(string $binary, bool $debugger, array $ini, string $script, array $args): array
{
    $cmd = $debugger ? [$binary, '-qrr', '-n'] : [$binary, '-n'];
    foreach ($ini as $setting) {
        $cmd[] = '-d';
        $cmd[] = $setting;
    }
    $cmd[] = $script;
    foreach ($args as $arg) {
        $cmd[] = (string) $arg;
    }
    return $cmd;
}

/**
 * Run a command, wait for it, collect its output through temporary files (no pipe can fill up and block it).
 *
 * @return array{exit: int, out: string, err: string, seconds: float, timed_out: bool}
 */
function rp_exec(array $cmd, int $timeout): array
{
    $outFile = tempnam(sys_get_temp_dir(), 'rpo');
    $errFile = tempnam(sys_get_temp_dir(), 'rpe');
    if ($outFile === false || $errFile === false) {
        fwrite(STDERR, "run_probe.php: cannot create temporary files\n");
        exit(2);
    }
    $start = microtime(true);
    $spec = [0 => ['pipe', 'r'], 1 => ['file', $outFile, 'w'], 2 => ['file', $errFile, 'w']];
    $proc = proc_open($cmd, $spec, $pipes);
    $timedOut = false;
    $exit = -1;
    if (is_resource($proc)) {
        fclose($pipes[0]);
        while (true) {
            $status = proc_get_status($proc);
            if (!$status['running']) {
                $exit = $status['exitcode'];
                break;
            }
            if (microtime(true) - $start > $timeout) {
                proc_terminate($proc);
                $timedOut = true;
                usleep(200000);
                break;
            }
            usleep(2000);
        }
        $closed = proc_close($proc);
        if ($exit < 0 && !$timedOut) {
            $exit = $closed;
        }
    }
    $out = (string) file_get_contents($outFile);
    $err = (string) file_get_contents($errFile);
    @unlink($outFile);
    @unlink($errFile);
    return [
        'exit' => $timedOut ? -9 : $exit, 'out' => str_replace("\r\n", "\n", $out),
        'err' => str_replace("\r\n", "\n", $err), 'seconds' => microtime(true) - $start, 'timed_out' => $timedOut,
    ];
}

/** What the PHP under test is. @return array<string, mixed> */
function rp_php_info(string $php): array
{
    $code = 'echo json_encode(["version" => PHP_VERSION, "id" => PHP_VERSION_ID, "zts" => (bool) PHP_ZTS, '
        . '"debug" => (bool) PHP_DEBUG, "sapi" => PHP_SAPI, "os_family" => PHP_OS_FAMILY, "os" => PHP_OS, '
        . '"uname_s" => php_uname("s"), "uname_r" => php_uname("r"), "uname_m" => php_uname("m"), '
        . '"extension_dir" => ini_get("extension_dir")]);';
    $run = rp_exec([$php, '-n', '-r', $code], 60);
    $info = json_decode($run['out'], true);
    if (!is_array($info)) {
        fwrite(STDERR, "run_probe.php: cannot run $php: " . trim($run['err']) . "\n");
        exit(2);
    }
    return $info;
}

/**
 * The zend_extension value that loads opcache on PHP 8.4: the plain name when --ext-dir has it (Linux packages, Windows),
 * else the path in the extension directory compiled into that PHP (Homebrew keeps it there and points php-config at its
 * pecl directory).
 */
function rp_opcache_zend_extension(array $php, ?string $extDir): string
{
    $names = ['opcache.so', 'php_opcache.dll', 'opcache.dll'];
    foreach ($names as $name) {
        if ($extDir !== null && is_file($extDir . DIRECTORY_SEPARATOR . $name)) {
            return 'opcache';
        }
    }
    $builtin = (string) ($php['extension_dir'] ?? '');
    foreach ($names as $name) {
        if ($builtin !== '' && is_file($builtin . DIRECTORY_SEPARATOR . $name)) {
            return $builtin . DIRECTORY_SEPARATOR . $name;
        }
    }
    return 'opcache';
}

/** The ini settings of a mode (docs/spec/binding.md#fusion-probe, "Modes"). @return list<string> */
function rp_mode_ini(string $mode, array $php, array $opts): array
{
    $ini = [];
    if ($opts['ext-dir'] !== null) {
        $ini[] = 'extension_dir=' . $opts['ext-dir'];
    }
    $opcacheLoaded = $mode !== 'nocache';
    // 8.4 loads opcache as a zend_extension; 8.5 and later have it built in and must not load it.
    if ($opcacheLoaded && $php['id'] < 80500) {
        $ini[] = 'zend_extension=' . rp_opcache_zend_extension($php, $opts['ext-dir']);
    }
    if ($opts['ext'] !== null) {
        $ini[] = 'extension=' . $opts['ext'];
    }
    $gmp = rp_gmp_name($opts['ext-dir'], $php);
    if ($gmp !== null) {
        $ini[] = 'extension=' . $gmp;
    }
    $ini[] = 'opcache.file_update_protection=0';
    switch ($mode) {
        case 'off':
            array_push($ini, 'opcache.enable=1', 'opcache.enable_cli=1', 'opcache.jit_buffer_size=64M', 'opcache.jit=disable');
            break;
        case 'function':
            array_push($ini, 'opcache.enable=1', 'opcache.enable_cli=1', 'opcache.jit_buffer_size=64M', 'opcache.jit=function');
            break;
        case 'tracing':
            array_push(
                $ini,
                'opcache.enable=1',
                'opcache.enable_cli=1',
                'opcache.jit_buffer_size=64M',
                'opcache.jit=tracing',
                'opcache.jit_hot_loop=1',
                'opcache.jit_hot_func=1',
                'opcache.jit_hot_return=1',
                'opcache.jit_hot_side_exit=1',
            );
            break;
        default:
            $ini[] = 'opcache.enable_cli=0';
            break;
    }
    return array_merge($ini, $opts['extra-ini']);
}

/** The name to load the gmp extension by, when it sits in the extension directory; otherwise null. */
function rp_gmp_name(?string $extDir, array $php): ?string
{
    if ($extDir === null) {
        return null;
    }
    foreach (['php_gmp.dll', 'gmp.so'] as $file) {
        if (is_file(rtrim($extDir, '/\\') . DIRECTORY_SEPARATOR . $file)) {
            return 'gmp';
        }
    }
    return null;
}

// ---------------------------------------------------------------------------------------------------------
// Parsing what a case prints
// ---------------------------------------------------------------------------------------------------------

/**
 * @return array{sections: array<string, list<array<string, mixed>>>, data: array<string, mixed>, skip: ?string}
 */
function rp_parse_output(string $out): array
{
    $sections = [];
    $data = [];
    $skip = null;
    if (preg_match('/^===SKIP (.*)===$/m', $out, $m) === 1) {
        $skip = $m[1];
    }
    if (preg_match_all('/^===(PROBE|DATA) (.+?)===\n(.*?)\n===END===$/ms', $out, $all, PREG_SET_ORDER) > 0) {
        foreach ($all as $match) {
            $value = json_decode($match[3], true);
            if ($match[1] === 'PROBE') {
                $sections[$match[2]] = is_array($value) ? $value : [];
            } else {
                $data[$match[2]] = $value;
            }
        }
    }
    return ['sections' => $sections, 'data' => $data, 'skip' => $skip];
}

/** Lines of a run's output that look like a sanitizer report, a leak line or a fatal error. @return list<string> */
function rp_problems(string $out, string $err): array
{
    $found = [];
    foreach (explode("\n", $out . "\n" . $err) as $line) {
        foreach (RP_PROBLEM_PATTERNS as $pattern) {
            if (str_contains($line, $pattern)) {
                $found[] = trim(substr($line, 0, 300));
                break;
            }
        }
        if (count($found) >= 8) {
            break;
        }
    }
    return $found;
}

/** Extra ini settings and arguments of a case (the runs it needs). @return list<array{name: string, ini: list<string>, args: list<string>}> */
function rp_case_runs(string $case, array $opts): array
{
    $probe = 'numpower.spike_probe=1';
    switch ($case) {
        case 'multiline':
            return [['name' => $case, 'ini' => [$probe, 'numpower.spike_warn=1'], 'args' => []]];
        case 'move_hot':
            $args = [(string) $opts['move-iterations']];
            return [
                ['name' => 'move_hot', 'ini' => ['numpower.spike_probe=0', 'numpower.spike_move=1'], 'args' => $args],
                ['name' => 'move_hot_off', 'ini' => ['numpower.spike_probe=0', 'numpower.spike_move=0'], 'args' => $args],
            ];
        default:
            return [['name' => $case, 'ini' => [$probe], 'args' => []]];
    }
}

/**
 * Run one case once (one setting of the move experiment, for move_hot) and reduce it to what the document keeps.
 *
 * @return array<string, mixed>
 */
function rp_run_one(string $binary, bool $debugger, array $modeIni, array $run, string $casesDir, string $case, int $timeout): array
{
    $cmd = rp_command($binary, $debugger, array_merge($modeIni, $run['ini']), $casesDir . DIRECTORY_SEPARATOR . $case . '.php', $run['args']);
    $res = rp_exec($cmd, $timeout);
    $parsed = rp_parse_output($res['out']);
    $records = [];
    foreach ($parsed['sections'] as $label => $list) {
        foreach ($list as $record) {
            $record['section'] = $label;
            $records[] = $record;
        }
    }
    $counters = $parsed['data']['counters'] ?? null;
    unset($parsed['data']['counters']);
    $problems = rp_problems($res['out'], $res['err']);
    // The expected failures of a run are not problems: a skip line is not one either.
    return [
        'exit' => $res['exit'], 'seconds' => round($res['seconds'], 3), 'timed_out' => $res['timed_out'],
        'skip' => $parsed['skip'], 'records' => $records, 'data' => $parsed['data'], 'counters' => $counters,
        'problems' => $problems, 'stderr' => substr($res['err'], 0, RP_STDERR_KEEP),
        'stdout_tail' => $parsed['sections'] === [] && $parsed['data'] === [] ? substr($res['out'], 0, RP_STDERR_KEEP) : '',
    ];
}

// ---------------------------------------------------------------------------------------------------------
// The cost measurement
// ---------------------------------------------------------------------------------------------------------

/**
 * Minimum of $rounds timed runs for each setting of numpower.spike_predicate_reps, one fresh process per run,
 * the settings interleaved so that a drift of the machine hits all of them alike.
 *
 * @return array<string, mixed>
 */
function rp_cost(string $php, array $modeIni, string $casesDir, string $variant, array $opts): array
{
    $repsList = [0, 1, 101, -1, -101];
    $times = array_fill_keys($repsList, []);
    $extra = [];
    $problems = [];
    for ($round = 0; $round < $opts['cost-rounds']; $round++) {
        foreach ($repsList as $reps) {
            $ini = array_merge($modeIni, ['numpower.spike_probe=0', 'numpower.spike_move=0', 'numpower.spike_warn=0', 'numpower.spike_predicate_reps=' . $reps]);
            $cmd = rp_command($php, false, $ini, $casesDir . DIRECTORY_SEPARATOR . 'cost_add.php', [$variant, $opts['cost-iterations']]);
            $res = rp_exec($cmd, $opts['timeout']);
            $json = json_decode(trim($res['out']), true);
            if (!is_array($json) || !isset($json['ns_per_op'])) {
                $problems[] = "reps $reps: " . trim(substr($res['out'] . $res['err'], 0, 300));
                continue;
            }
            $times[$reps][] = (float) $json['ns_per_op'];
            $extra[$reps] = $json;
        }
    }
    $min = [];
    foreach ($times as $reps => $list) {
        $min[$reps] = $list === [] ? null : min($list);
    }
    $ops = $variant === 'chain' ? 2 : 1;
    $sub = static fn(?float $a, ?float $b): ?float => $a === null || $b === null ? null : $a - $b;
    $perEval = $sub($min[-101], $min[-1]);
    $perGate = $sub($min[101], $min[1]);
    return [
        'variant' => $variant, 'statement_ops' => $ops, 'rounds' => $opts['cost-rounds'], 'iterations' => $opts['cost-iterations'],
        'min_ns' => $min, 'all_ns' => $times,
        'gate_overhead_ns' => $sub($min[1], $min[0]),
        'per_gate_evaluation_ns' => $perGate === null ? null : $perGate / 100,
        'forced_single_evaluation_ns' => $sub($min[-1], $min[0]),
        'per_full_evaluation_ns' => $perEval === null ? null : $perEval / 100,
        'per_full_evaluation_per_op_ns' => $perEval === null ? null : $perEval / 100 / $ops,
        'alloc_per_op' => $extra[0]['alloc_per_op'] ?? null,
        'memory_delta_per_op' => $extra[0]['memory_delta_per_op'] ?? null,
        'evals_per_op_reps_minus_101' => $extra[-101]['evals_per_op'] ?? null,
        'problems' => $problems,
    ];
}

// ---------------------------------------------------------------------------------------------------------
// The summary
// ---------------------------------------------------------------------------------------------------------

/** T/F per record for one boolean key, as a string. */
function rp_letters(array $records, string $key): string
{
    $out = '';
    foreach ($records as $record) {
        $out .= ($record[$key] ?? false) === true ? 'T' : 'F';
    }
    return $out;
}

/** The records of one case run, grouped by section label. @return array<string, list<array<string, mixed>>> */
function rp_by_section(array $caseRun): array
{
    $groups = [];
    foreach ($caseRun['records'] as $record) {
        $groups[$record['section']][] = $record;
    }
    return $groups;
}

/**
 * What the rules of docs/spec/binding.md#fusion-probe say about the sections of the cases that have
 * an expectation, record by record in the order the engine calls do_operation: T true, F false, - not specified.
 * `consumes` is next_consumes (the next opline reads this result as a TMP, whatever that opline is); `fusion` is
 * fusion_pred (the consumer must be an arithmetic operator or ASSIGN_OP on a CV, and the other operand usable).
 * The specification expects no adjacency for ?: and ??, but the jump that follows reads the TMP, so next_consumes is
 * true there by its own definition; the fusion predicate is false either way.
 *
 * @return array{consumes: string, fusion: string}|null
 */
function rp_expected(string $label): ?array
{
    $parts = explode(':', $label);
    $kind = $parts[1] ?? '';
    return match ($parts[0]) {
        'chain8' => ['consumes' => 'TTTTTTT-', 'fusion' => 'TTTTTTTF'],
        'pair' => ['consumes' => 'FT-', 'fusion' => 'FTF'],
        'gmp' => ['consumes' => '-', 'fusion' => 'F'],
        'multiline' => ['consumes' => 'TT-', 'fusion' => 'TTF'],
        'branches' => ['consumes' => 'F', 'fusion' => 'F'],
        'silence', 'generator', 'fiber' => ['consumes' => 'F-', 'fusion' => 'FF'],
        'assign_op' => in_array($kind, ['cv', 'ref'], true) ? ['consumes' => 'T-', 'fusion' => 'TF'] : ['consumes' => 'F-', 'fusion' => 'FF'],
        default => null,
    };
}

/** Positions where $observed has T and $expected has F, and where it has F and $expected has T. @return array{0: int, 1: int} */
function rp_differences(string $observed, string $expected): array
{
    $extra = 0;
    $missing = 0;
    if (strlen($observed) !== strlen($expected)) {
        return [0, 0];
    }
    for ($i = 0; $i < strlen($observed); $i++) {
        $extra += $observed[$i] === 'T' && $expected[$i] === 'F' ? 1 : 0;
        $missing += $observed[$i] === 'F' && $expected[$i] === 'T' ? 1 : 0;
    }
    return [$extra, $missing];
}

function rp_rank(string $type): int
{
    return ['CONST' => 0, 'TMP' => 1, 'VAR' => 2, 'UNUSED' => 3, 'CV' => 4][$type] ?? 5;
}

/** A markdown table row. */
function rp_row(array $cells): string
{
    return '| ' . implode(' | ', array_map('strval', $cells)) . ' |';
}

/** S1 to S4 for one mode. @return list<string> */
function rp_summary_records(string $mode, array $cases): array
{
    $lines = [];
    $lines[] = '#### Opline currency (S1)';
    $lines[] = rp_row(['case', 'records', 'opline_current false', 'all current']);
    $lines[] = rp_row(['---', '---', '---', '---']);
    $total = 0;
    $stale = 0;
    foreach ($cases as $name => $run) {
        if ($name === 'stale_opline' || $run['records'] === []) {
            continue;
        }
        $n = count($run['records']);
        $bad = count(array_filter($run['records'], static fn($r) => ($r['opline_current'] ?? false) !== true));
        $total += $n;
        $stale += $bad;
        $lines[] = rp_row([$name, $n, $bad, $bad === 0 ? 'yes' : 'no']);
    }
    $lines[] = rp_row(['**all cases except stale_opline**', $total, $stale, $stale === 0 ? 'yes' : 'no']);
    $lines[] = '';

    $lines[] = '#### Adjacency (S2) and result slot (S3), hot sections';
    $lines[] = 'One letter per call of do_operation, in call order: T true, F false. `consumes` is next_consumes, `fusion` is fusion_pred, `slot` is result_is_slot.';
    $lines[] = '';
    $lines[] = rp_row(['section', 'consumes', 'expected', 'fusion', 'expected', 'slot', 'op1 slot', 'op2 slot', 'swapped', 'elision']);
    $lines[] = rp_row(['---', '---', '---', '---', '---', '---', '---', '---', '---', '---']);
    $counts = ['consumes_extra' => 0, 'consumes_missing' => 0, 'fusion_extra' => 0, 'fusion_missing' => 0];
    foreach ($cases as $name => $run) {
        if (in_array($name, ['stale_opline', 'incdec', 'property_kinds', 'user_handlers', 'move_hot', 'move_hot_off'], true)) {
            continue;
        }
        foreach (rp_by_section($run) as $label => $records) {
            if (!str_ends_with($label, ':hot')) {
                continue;
            }
            $consumes = rp_letters($records, 'next_consumes');
            $fusion = rp_letters($records, 'fusion_pred');
            $expected = rp_expected($label);
            if ($expected !== null) {
                [$e, $m] = rp_differences($consumes, $expected['consumes']);
                $counts['consumes_extra'] += $e;
                $counts['consumes_missing'] += $m;
                [$e, $m] = rp_differences($fusion, $expected['fusion']);
                $counts['fusion_extra'] += $e;
                $counts['fusion_missing'] += $m;
            }
            $lines[] = rp_row([
                substr($label, 0, -4), $consumes, $expected['consumes'] ?? '-', $fusion, $expected['fusion'] ?? '-',
                rp_letters($records, 'result_is_slot'), rp_letters($records, 'op1_is_slot'),
                rp_letters($records, 'op2_is_slot'), rp_letters($records, 'swapped'), rp_letters($records, 'elision_pred'),
            ]);
        }
    }
    $lines[] = '';
    $lines[] = "next_consumes true where expected false: {$counts['consumes_extra']}; false where expected true: {$counts['consumes_missing']}. "
        . "fusion_pred true where expected false: {$counts['fusion_extra']}; false where expected true: {$counts['fusion_missing']}.";
    $lines[] = '';

    $lines[] = '#### Operand swap (S4)';
    $lines[] = 'For the opline types of every record of the commutative operators: how many have the lower-ranked type first (CONST < TMP < VAR < CV), and how many records had the handler operands crossed.';
    $lines[] = '';
    $lines[] = rp_row(['op', 'records', 'op1 type ranks lower', 'op1 type ranks equal or higher', 'swapped true']);
    $lines[] = rp_row(['---', '---', '---', '---', '---']);
    $by = [];
    foreach ($cases as $name => $run) {
        foreach ($run['records'] as $record) {
            if (!in_array($record['op'], ['MUL', 'BW_AND', 'BW_OR', 'BW_XOR', 'ADD'], true) || ($record['ex_opcode'] ?? null) !== $record['op']) {
                continue;
            }
            $op = $record['op'];
            $by[$op]['n'] = ($by[$op]['n'] ?? 0) + 1;
            $lower = rp_rank((string) $record['ex_op1_type']) < rp_rank((string) $record['ex_op2_type']);
            $by[$op][$lower ? 'lower' : 'higher'] = ($by[$op][$lower ? 'lower' : 'higher'] ?? 0) + 1;
            $by[$op]['swapped'] = ($by[$op]['swapped'] ?? 0) + ($record['swapped'] ? 1 : 0);
        }
    }
    foreach ($by as $op => $c) {
        $lines[] = rp_row([$op, $c['n'], $c['lower'] ?? 0, $c['higher'] ?? 0, $c['swapped'] ?? 0]);
    }
    $lines[] = '';
    return $lines;
}

/** S5: the user opcode handlers. @return list<string> */
function rp_summary_handlers(array $cases): array
{
    $run = $cases['user_handlers'] ?? null;
    if ($run === null || !isset($run['data']['userHandlers'])) {
        return [];
    }
    $set = array_keys(array_filter($run['data']['userHandlers']));
    $tools = $run['data']['tools'] ?? [];
    return [
        '#### User opcode handlers (S5)',
        'Tools loaded: ' . (($tools['loaded'] ?? []) === [] ? 'none' : implode(', ', array_keys($tools['loaded']))) . '; settings: ' . json_encode($tools['settings'] ?? []),
        'Opcodes with a handler: ' . ($set === [] ? 'none' : implode(' ', $set)),
        '',
    ];
}

/** S7: the move experiment. @return list<string> */
function rp_summary_move(array $cases): array
{
    $on = $cases['move_hot'] ?? null;
    $off = $cases['move_hot_off'] ?? null;
    if ($on === null || $off === null || isset($on['skip']) && $on['skip'] !== null) {
        return [];
    }
    $sumOn = $on['data']['checksum'] ?? null;
    $sumOff = $off['data']['checksum'] ?? null;
    $lines = ['#### Refcount-1 move (S7)'];
    $lines[] = 'checksums equal (move on / move off): ' . ($sumOn !== null && $sumOn === $sumOff ? 'yes' : 'NO') . ' '
        . json_encode($sumOn);
    $c = $on['counters'] ?? [];
    $lines[] = 'move on: shells_created ' . ($c['shells_created'] ?? '?') . ', shells_moved ' . ($c['shells_moved'] ?? '?')
        . ', alloc_total ' . ($c['alloc_total'] ?? '?') . ', alloc_live_blocks ' . ($c['alloc_live_blocks'] ?? '?')
        . ', liveObjects ' . json_encode($on['data']['live'] ?? null) . ', exit ' . $on['exit'] . ', seconds ' . $on['seconds'];
    $o = $off['counters'] ?? [];
    $lines[] = 'move off: shells_moved ' . ($o['shells_moved'] ?? '?') . ', alloc_total ' . ($o['alloc_total'] ?? '?')
        . ', liveObjects ' . json_encode($off['data']['live'] ?? null) . ', exit ' . $off['exit'];
    foreach (['move_hot' => $on, 'move_hot_off' => $off] as $label => $run) {
        if ($run['problems'] !== []) {
            $lines[] = "$label problems: " . implode(' // ', $run['problems']);
        }
    }
    $lines[] = '';
    return $lines;
}

/** S15 and S16 and the stale opline answers. @return list<string> */
function rp_summary_details(array $cases): array
{
    $lines = [];
    $pk = $cases['property_kinds'] ?? null;
    if ($pk !== null && isset($pk['data']['property_kinds:hot'])) {
        $lines[] = '#### Compound assignment on special properties (S15), hot';
        $lines[] = rp_row(['kind', 'do_operation ran', 'opline seen', 'op1 mutated', 'exception']);
        $lines[] = rp_row(['---', '---', '---', '---', '---']);
        foreach ($pk['data']['property_kinds:hot'] as $kind => $row) {
            $first = $row['records'][0] ?? null;
            $seen = $first === null ? '-' : $first['ex_opcode'] . '/' . $first['ex_extended_value'] . ($first['opline_current'] ? '' : ' (stale)');
            $lines[] = rp_row([$kind, $row['ran'], $seen, $row['op1_mutated'] ? 'yes' : 'no', $row['exception'] ?? 'none']);
        }
        $lines[] = '';
    }
    $ml = $cases['multiline'] ?? null;
    if ($ml !== null && $ml['data'] !== []) {
        $lines[] = '#### Multi-line zend_error_at (S16)';
        $lines[] = rp_row(['size', 'run', 'producer lines (ex_lineno)', 'handler errline', 'frame line (debug_backtrace)']);
        $lines[] = rp_row(['---', '---', '---', '---', '---']);
        foreach ([1, 8192] as $n) {
            $events = $ml['data']["multiline:events:$n"] ?? null;
            if ($events === null) {
                continue;
            }
            foreach (['cold', 'hot'] as $when) {
                $records = array_values(array_filter($ml['records'], static fn($r) => $r['section'] === "multiline:$n:$when"));
                $lines[] = rp_row([
                    $n, $when, implode(',', array_map(static fn($r) => $r['ex_lineno'] ?? 'null', $records)),
                    implode(',', array_column($events[$when], 'errline')), implode(',', array_column($events[$when], 'frame_line')),
                ]);
            }
        }
        $lines[] = '';
    }
    $inc = $cases['incdec'] ?? null;
    if ($inc !== null && $inc['records'] !== []) {
        $seen = [];
        foreach ($inc['records'] as $r) {
            $seen[$r['op'] . ' under ' . ($r['ex_opcode'] ?? 'null')][($r['opline_current'] ?? false) ? 'current' : 'stale'] = true;
        }
        $lines[] = '#### Opline seen for ++ and -- (S1)';
        $lines[] = 'Outcomes: ' . json_encode($inc['data']['incdec:outcomes:1'] ?? null);
        $parts = [];
        foreach ($seen as $key => $flags) {
            $parts[] = $key . ' (' . implode('+', array_keys($flags)) . ')';
        }
        $lines[] = implode('; ', $parts);
        $lines[] = '';
    }
    return array_merge($lines, rp_summary_guard($cases), rp_summary_stale($cases['stale_opline'] ?? null));
}

/** The twelve opcodes that make an ++ or -- (the opline a correct run sees in the stale opline case). */
const RP_INCDEC = [
    'PRE_INC', 'PRE_DEC', 'POST_INC', 'POST_DEC', 'PRE_INC_OBJ', 'PRE_DEC_OBJ', 'POST_INC_OBJ', 'POST_DEC_OBJ',
    'PRE_INC_STATIC_PROP', 'PRE_DEC_STATIC_PROP', 'POST_INC_STATIC_PROP', 'POST_DEC_STATIC_PROP',
];

/**
 * Whether the identity guard (the pointers the handler got are the slots of the opline it read) would accept a call:
 * ASSIGN_OP on the variable or its reference, the opcodes with an OP_DATA line by that line's value, an arithmetic
 * opcode by both operand slots.
 */
function rp_guard_accepts(array $record): bool
{
    $opcode = (string) ($record['ex_opcode'] ?? '');
    return match (true) {
        $opcode === 'ASSIGN_OP' => ($record['op1_is_slot'] ?? false) || ($record['op1_is_ref_target'] ?? false),
        in_array($opcode, ['ASSIGN_DIM_OP', 'ASSIGN_OBJ_OP', 'ASSIGN_STATIC_PROP_OP'], true) => $record['op2_is_data_slot'] ?? false,
        in_array($opcode, ['ADD', 'SUB', 'MUL', 'DIV', 'MOD', 'POW'], true) => ($record['op1_is_slot'] ?? false) && ($record['op2_is_slot'] ?? false),
        default => false,
    };
}

/** The stale opline case. @return list<string> */
function rp_summary_stale(?array $run): array
{
    if ($run === null || $run['records'] === []) {
        return [];
    }
    $lines = ['#### Stale opline (S1): ++ and -- on an NDArray target after a statement that leaves a known opline'];
    $variants = 0;
    $silent = 0;
    $stale = 0;
    $coincide = 0;
    $guardPasses = 0;
    $names = [];
    $rows = [];
    foreach (rp_by_section($run) as $label => $records) {
        if (!str_ends_with($label, ':hot')) {
            continue;
        }
        $base = substr($label, 0, -4);
        $outcome = $run['data'][$base . ':outcome'] ?? [];
        // The call that the increment makes: its position is in the outcome, the last record otherwise.
        $at = $records[min(count($records), (int) ($outcome['position'] ?? count($records))) - 1];
        $variants++;
        // A correct run sees one of the twelve ++/-- opcodes; anything else is a stale opline, even when it
        // happens to name the operator (and then opline_current is true, by its definition, without being right).
        $isStale = !in_array($at['ex_opcode'] ?? '', RP_INCDEC, true);
        $wrong = ($outcome['last'] ?? 'TypeError') !== 'TypeError' || ($outcome['first'] ?? 'TypeError') !== 'TypeError';
        $silent += $wrong ? 1 : 0;
        if ($isStale) {
            $stale++;
            $coincide += ($at['opline_current'] ?? false) === true ? 1 : 0;
            $key = ($at['ex_opcode'] ?? 'null') . '/' . ($at['ex_extended_value'] ?? 'null');
            $names[$key] = ($names[$key] ?? 0) + 1;
            $guardPasses += rp_guard_accepts($at) ? 1 : 0;
        }
        if ($isStale || $wrong) {
            $rows[] = rp_row([
                substr($base, 6), ($outcome['first'] ?? '?') . ' / ' . ($outcome['last'] ?? '?'),
                ($at['ex_opcode'] ?? 'null') . '/' . ($at['ex_extended_value'] ?? 'null'), ($at['opline_current'] ?? false) ? 'yes' : 'no',
                ($at['op1_is_slot'] ?? false) ? 'yes' : 'no', ($at['op2_is_data_slot'] ?? false) ? 'yes' : 'no',
                rp_guard_accepts($at) ? 'ACCEPTS' : 'rejects',
            ]);
        }
    }
    $arith = ['ADD', 'SUB', 'MUL', 'DIV', 'MOD', 'POW', 'ASSIGN_OP', 'ASSIGN_DIM_OP', 'ASSIGN_OBJ_OP', 'ASSIGN_STATIC_PROP_OP'];
    $different = 0;
    foreach ($names as $key => $count) {
        $different += in_array(explode('/', $key)[0], $arith, true) ? $count : 0;
    }
    $lines[] = "Variants: $variants. The increment's call saw an opline that is not one of the twelve ++/-- opcodes (stale): $stale; "
        . "of these opline_current is true by its definition: $coincide. Runs whose first or last call did not throw: $silent.";
    $lines[] = 'Stale opline seen (opcode/extended_value: count): ' . ($names === [] ? 'none' : json_encode($names)) . ". Naming an arithmetic or ASSIGN_*_OP opcode: $different.";
    $lines[] = "The identity guard would accept $guardPasses of the $stale stale calls.";
    if ($rows !== []) {
        $lines[] = '';
        $lines[] = rp_row(['variant', 'first / last outcome', 'opline seen by the increment', 'current (definition)', 'op1 slot', 'op2 is data slot', 'identity guard']);
        $lines[] = rp_row(['---', '---', '---', '---', '---', '---', '---']);
        $lines = array_merge($lines, $rows);
    }
    $lines[] = '';
    return $lines;
}

/**
 * The pointer relations of the handler's arguments per opcode family, over every record of every case but
 * stale_opline whose opline is current: the inputs of the identity guard of the in-place trigger.
 *
 * @return list<string>
 */
function rp_summary_guard(array $cases): array
{
    $facts = ['op1_is_slot', 'op2_is_slot', 'result_is_slot', 'result_is_op1', 'op1_is_ref_target', 'op2_is_data_slot'];
    $table = [];
    foreach ($cases as $name => $run) {
        if ($name === 'stale_opline') {
            continue;
        }
        foreach ($run['records'] as $r) {
            if (($r['opline_current'] ?? false) !== true) {
                continue;
            }
            $family = (string) $r['ex_opcode'];
            $family = in_array($family, ['ADD', 'SUB', 'MUL', 'DIV', 'MOD', 'POW'], true) ? 'arithmetic' : $family;
            $table[$family]['n'] = ($table[$family]['n'] ?? 0) + 1;
            foreach ($facts as $fact) {
                $table[$family][$fact] = ($table[$family][$fact] ?? 0) + (($r[$fact] ?? false) === true ? 1 : 0);
            }
        }
    }
    if ($table === []) {
        return [];
    }
    ksort($table);
    $lines = ['#### Pointer relations by opcode family (identity guard inputs), current records'];
    $lines[] = rp_row(array_merge(['opline opcode', 'calls'], $facts));
    $lines[] = rp_row(array_fill(0, 2 + count($facts), '---'));
    foreach ($table as $family => $c) {
        $lines[] = rp_row(array_merge([$family, $c['n']], array_map(static fn($f) => $c[$f] ?? 0, $facts)));
    }
    $lines[] = '';
    return $lines;
}

/** @return list<string> */
function rp_summary_cost(array $cost): array
{
    $lines = ['### Predicate cost (S8)'];
    foreach ($cost as $mode => $variants) {
        foreach ($variants as $variant => $c) {
            $fmt = static fn($v) => $v === null ? 'n/a' : sprintf('%.3f', $v);
            $lines[] = "- mode $mode, `$variant` ({$c['statement_ops']} operation(s) per statement, min of {$c['rounds']} runs of {$c['iterations']}): "
                . 'ns/statement for R = 0, 1, 101, -1, -101: ' . implode(', ', array_map($fmt, $c['min_ns'])) . '; '
                . 'gate-only overhead t(1) - t(0) = ' . $fmt($c['gate_overhead_ns']) . ' ns; '
                . 'closed gate, per evaluation (t(101) - t(1)) / 100 = ' . $fmt($c['per_gate_evaluation_ns']) . ' ns; '
                . 'per full predicate evaluation (t(-101) - t(-1)) / 100 = ' . $fmt($c['per_full_evaluation_ns']) . ' ns'
                . ($c['statement_ops'] > 1 ? ' (' . $fmt($c['per_full_evaluation_per_op_ns']) . ' per operation)' : '') . '; '
                . 'spike allocations per statement ' . json_encode($c['alloc_per_op']) . '; '
                . 'memory_get_usage() delta per statement ' . json_encode($c['memory_delta_per_op']) . ' bytes; '
                . 'evaluations per statement at R = -101: ' . json_encode($c['evals_per_op_reps_minus_101'])
                . ($c['problems'] === [] ? '' : '; problems: ' . implode(' // ', $c['problems']));
        }
    }
    $lines[] = '';
    return $lines;
}

/** The phpdbg runs (S6). @return list<string> */
function rp_summary_phpdbg(array $phpdbg): array
{
    $lines = ['### phpdbg (S6)'];
    foreach ($phpdbg as $mode => $cases) {
        $total = 0;
        $flagged = 0;
        $fusion = 0;
        $failed = [];
        foreach ($cases as $name => $run) {
            foreach ($run['records'] as $r) {
                $total++;
                $flagged += ($r['sapi_phpdbg'] ?? false) ? 1 : 0;
                $fusion += ($r['fusion_pred'] ?? false) ? 1 : 0;
            }
            if ($run['exit'] !== 0 || $run['problems'] !== []) {
                $failed[] = $name;
            }
        }
        $lines[] = "- mode $mode: $total records, sapi_phpdbg true in $flagged, fusion_pred true in $fusion" . ($failed === [] ? '' : '; runs with a non-zero exit or a problem line: ' . implode(' ', $failed));
    }
    $lines[] = '';
    return $lines;
}

// ---------------------------------------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------------------------------------

/** The whole summary of a result document. @return list<string> */
function rp_build_summary(array $result): array
{
    $php = $result['php'];
    $summary = ['# NumPower spike probe', ''];
    $summary[] = "PHP {$php['version']} ({$php['uname_s']} {$php['uname_m']}, " . ($php['zts'] ? 'ZTS' : 'NTS') . ', '
        . ($php['debug'] ? 'debug' : 'release') . '), extension ' . ($php['extension'] ?? 'from the ini files');
    $summary[] = '';
    foreach ($result['modes'] as $mode => $cases) {
        $assert = $result['jit_assert'][$mode] ?? ['ok' => false, 'output' => ''];
        $summary[] = "## Mode `$mode`";
        $summary[] = '';
        $assertText = $assert['ok'] ? 'ok' : (($assert['expected_unavailable'] ?? false) ? 'unavailable, as expected' : 'FAILED');
        $summary[] = 'JIT assertion: ' . $assertText . ' ' . $assert['output'];
        $summary[] = '';
        if (isset($cases['error'])) {
            $summary[] = $cases['error'];
            $summary[] = '';
            continue;
        }
        foreach ($cases as $name => $run) {
            if ($run['skip'] !== null) {
                $summary[] = "- case `$name`: skipped ({$run['skip']})";
            } elseif ($run['exit'] !== 0 || ($run['problems'] !== [] && $name !== 'stale_opline')) {
                $summary[] = "- case `$name`: exit {$run['exit']}" . ($run['problems'] === [] ? '' : ', ' . implode(' // ', $run['problems']));
            }
        }
        $summary[] = '';
        $summary = array_merge($summary, rp_summary_records($mode, $cases), rp_summary_handlers($cases), rp_summary_move($cases), rp_summary_details($cases));
    }
    if ($result['phpdbg'] !== []) {
        $summary = array_merge($summary, rp_summary_phpdbg($result['phpdbg']));
    }
    if ($result['cost'] !== []) {
        $summary = array_merge($summary, rp_summary_cost($result['cost']));
    }
    return $summary;
}

/**
 * The number of failed runs in a result document (a case that exited non-zero or printed a problem line, or a mode
 * whose JIT assertion failed; not a mode that --jit-unavailable declared unavailable).
 */
function rp_count_failures(array $result): int
{
    $failures = 0;
    foreach ($result['modes'] as $cases) {
        if (isset($cases['error'])) {
            if (!($cases['expected'] ?? false)) {
                $failures++;
            }
            continue;
        }
        foreach ($cases as $name => $run) {
            if ($run['skip'] === null && ($run['exit'] !== 0 || ($run['problems'] !== [] && $name !== 'stale_opline'))) {
                $failures++;
            }
        }
    }
    return $failures;
}

function rp_main(array $argv): int
{
    $opts = rp_parse_args($argv);
    if ($opts['from-json'] !== null) {
        $result = json_decode((string) file_get_contents($opts['from-json']), true);
        if (!is_array($result) || !isset($result['modes'])) {
            rp_usage('--from-json: not a result document');
        }
        echo implode("\n", rp_build_summary($result)), "\n";
        return 0;
    }
    $repo = realpath(dirname(__DIR__, 2));
    $casesDir = __DIR__ . DIRECTORY_SEPARATOR . 'cases';
    $jitAssert = $repo . DIRECTORY_SEPARATOR . 'tools' . DIRECTORY_SEPARATOR . 'ci' . DIRECTORY_SEPARATOR . 'jit_assert.php';
    if ($opts['out'] !== null) {
        $outDir = realpath(dirname($opts['out']));
        if ($outDir === false || ($repo !== false && str_starts_with(strtolower($outDir . DIRECTORY_SEPARATOR), strtolower($repo . DIRECTORY_SEPARATOR)))) {
            rp_usage('--out must be in an existing directory outside the repository');
        }
    }
    $php = rp_php_info($opts['php']);
    $result = [
        'php' => $php + ['binary' => $opts['php'], 'extension' => $opts['ext'], 'extra_ini' => $opts['extra-ini']],
        'os' => ['family' => $php['os_family'], 'name' => $php['uname_s'], 'release' => $php['uname_r'], 'machine' => $php['uname_m']],
        'modes' => [], 'phpdbg' => [], 'cost' => [], 'jit_assert' => [],
    ];

    foreach ($opts['modes'] as $mode) {
        $modeIni = rp_mode_ini($mode, $php, $opts);
        $assert = rp_exec(rp_command($opts['php'], false, $modeIni, $jitAssert, [$mode === 'nocache' ? 'off' : $mode]), 120);
        $assertOk = $assert['exit'] === 0;
        $result['jit_assert'][$mode] = ['ok' => $assertOk, 'output' => trim($assert['out']), 'stderr' => trim(substr($assert['err'], 0, 500))];
        if (!$assertOk) {
            $expected = $opts['jit-unavailable'] && ($mode === 'function' || $mode === 'tracing');
            $result['jit_assert'][$mode]['expected_unavailable'] = $expected;
            $result['modes'][$mode] = $expected
                ? ['error' => 'the JIT is unavailable on this PHP (--jit-unavailable); the mode was not run', 'expected' => true]
                : ['error' => 'the JIT state is not the requested one; the mode was not run'];
            continue;
        }
        $cases = [];
        foreach ($opts['cases'] as $case) {
            foreach (rp_case_runs($case, $opts) as $run) {
                $cases[$run['name']] = rp_run_one($opts['php'], false, $modeIni, $run, $casesDir, $case, $opts['timeout']);
            }
        }
        $result['modes'][$mode] = $cases;

        if ($opts['phpdbg'] !== null) {
            $debuggerCases = [];
            foreach (array_diff($opts['cases'], ['move_hot', 'user_handlers']) as $case) {
                foreach (rp_case_runs($case, $opts) as $run) {
                    $debuggerCases[$run['name']] = rp_run_one($opts['phpdbg'], true, $modeIni, $run, $casesDir, $case, $opts['timeout']);
                }
            }
            $result['phpdbg'][$mode] = $debuggerCases;
        }
    }
    if ($opts['cost']) {
        foreach ($opts['cost-modes'] as $mode) {
            if (!($result['jit_assert'][$mode]['ok'] ?? true)) {
                continue;
            }
            $modeIni = rp_mode_ini($mode, $php, $opts);
            foreach ($opts['cost-variants'] as $variant) {
                $result['cost'][$mode][$variant] = rp_cost($opts['php'], $modeIni, $casesDir, $variant, $opts);
            }
        }
    }
    $summary = rp_build_summary($result);
    if ($opts['out'] !== null) {
        $json = json_encode($result, JSON_UNESCAPED_SLASHES | JSON_INVALID_UTF8_SUBSTITUTE | JSON_PARTIAL_OUTPUT_ON_ERROR);
        file_put_contents($opts['out'], $json . "\n");
        $summary[] = 'Raw results: ' . basename($opts['out']) . ' (' . strlen((string) $json) . ' bytes).';
    }
    echo implode("\n", $summary), "\n";
    return rp_count_failures($result) === 0 || $opts['keep-going'] ? 0 : 1;
}

exit(rp_main($argv));
