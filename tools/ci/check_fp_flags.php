<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#fp-policy
 * References: GCC, Clang, clang-cl and MSVC floating-point option documentation; GNU libtool and nmake
 *             command echo formats; JSON compilation database format
 *
 * Floating-point and instruction-set flag check for every translation unit under src/.
 *
 *   php tools/ci/check_fp_flags.php (--compile-db <file> | --build-log <file> | --makefile <file>)...
 *                                   [--toolset msvc|clang|gcc] [--isa] [--root <dir>]
 *   php tools/ci/check_fp_flags.php --self-test
 *
 * Every TU under src/ must carry -ffp-contract=off (clang-cl may spell it /clang:-ffp-contract=off) or
 * /fp:precise, and none may carry -ffast-math, -Ofast, -funsafe-math-optimizations, -ffp-contract=fast,
 * -ffp-contract=on, /fp:fast or /fp:contract. Inputs: compile_commands.json, phpize logs (libtool
 * --mode=compile lines and nmake cl / clang-cl lines) and, for nmake, the generated Makefile whose
 * $(CFLAGS_BD_*) style macros are resolved before the flags are read.
 *
 * With --isa each TU under src/kernels/<dir>/ must carry exactly the flag of its tier and no other TU under
 * src/ may carry an instruction-set flag:
 *
 *   dir          GCC/Clang           cl            clang-cl
 *   x86_64       -march=x86-64       none          none
 *   x86_64_v2    -march=x86-64-v2    /arch:SSE4.2  /clang:-march=x86-64-v2
 *   x86_64_v3    -march=x86-64-v3    /arch:AVX2    /clang:-march=x86-64-v3
 *   x86_64_v4    -march=x86-64-v4    /arch:AVX512  /clang:-march=x86-64-v4
 *
 * Exit status: 0 clean, 1 findings, 2 usage error or unreadable input.
 */

declare(strict_types=1);

if (PHP_VERSION_ID < 80300) {
    fwrite(STDERR, "check_fp_flags.php needs PHP 8.3 or newer\n");
    exit(2);
}

ini_set('memory_limit', '1024M');
error_reporting(E_ALL);
set_error_handler(static function (int $no, string $msg, string $file, int $line): bool {
    if ((error_reporting() & $no) === 0) {
        return false;
    }
    if (($no & (E_WARNING | E_USER_WARNING | E_NOTICE | E_USER_NOTICE)) !== 0) {
        throw new ErrorException($msg, 0, $no, $file, $line);
    }
    return false;
});

final class FpError extends RuntimeException
{
}

/** One compiler invocation: the compiler token, its arguments and the sources it compiles. */
final class FpCommand
{
    /** @param list<string> $args @param list<string> $sources */
    public function __construct(public string $compiler, public array $args, public array $sources)
    {
    }
}

const FP_SRC_EXT = ['c', 'cc', 'cpp', 'cxx'];
const FP_FORBIDDEN = ['-ffast-math', '-Ofast', '-funsafe-math-optimizations', '-ffp-contract=fast', '-ffp-contract=on'];
const FP_FORBIDDEN_CL = ['/fp:fast', '/fp:contract'];
/** tier directory => [gcc/clang, cl, clang-cl] (null = no flag) */
const FP_TIERS = [
    'x86_64' => ['-march=x86-64', null, null],
    'x86_64_v2' => ['-march=x86-64-v2', '/arch:SSE4.2', '-march=x86-64-v2'],
    'x86_64_v3' => ['-march=x86-64-v3', '/arch:AVX2', '-march=x86-64-v3'],
    'x86_64_v4' => ['-march=x86-64-v4', '/arch:AVX512', '-march=x86-64-v4'],
];

/** Shell-like split: double and single quotes group, backslash is literal except before a double quote. */
function fp_split(string $s): array
{
    $out = [];
    $cur = '';
    $have = false;
    $q = '';
    $n = strlen($s);
    for ($i = 0; $i < $n; $i++) {
        $c = $s[$i];
        if ($q !== '') {
            if ($c === $q) {
                $q = '';
            } elseif ($c === '\\' && $q === '"' && $i + 1 < $n && $s[$i + 1] === '"') {
                $cur .= '"';
                $i++;
            } else {
                $cur .= $c;
            }
            continue;
        }
        if ($c === '"' || $c === "'") {
            $q = $c;
            $have = true;
        } elseif ($c === ' ' || $c === "\t" || $c === "\r" || $c === "\n") {
            if ($have || $cur !== '') {
                $out[] = $cur;
                $cur = '';
                $have = false;
            }
        } elseif ($c === '\\' && $i + 1 < $n && $s[$i + 1] === '"') {
            $cur .= '"';
            $i++;
        } else {
            $cur .= $c;
        }
    }
    if ($have || $cur !== '') {
        $out[] = $cur;
    }
    return $out;
}

/** Compiler family from the executable token: cl, clangcl, clang, gcc or '' when it is not a compiler. */
function fp_kind(string $tok): string
{
    $b = strtolower(basename(str_replace('\\', '/', $tok)));
    $b = preg_replace('/\.exe$/', '', $b) ?? $b;
    if ($b === 'cl') {
        return 'cl';
    }
    if (preg_match('/^(?:[\w.+]+-)*clang-cl(?:-\d+)?$/', $b) === 1) {
        return 'clangcl';
    }
    if (preg_match('/^(?:[\w.+]+-)*clang(?:\+\+)?(?:-\d+)?$/', $b) === 1) {
        return 'clang';
    }
    if (preg_match('/^(?:[\w.+]+-)*(?:gcc|g\+\+|cc|c\+\+)(?:-\d+)?$/', $b) === 1) {
        return 'gcc';
    }
    return '';
}

function fp_is_source(string $tok): bool
{
    if ($tok === '' || $tok[0] === '-') {
        return false;
    }
    if ($tok[0] === '/' && preg_match('~^/[A-Za-z]{1,3}[^/]*$~', $tok) === 1 && !str_contains($tok, '.')) {
        return false;
    }
    $ext = strtolower(pathinfo($tok, PATHINFO_EXTENSION));
    return in_array($ext, FP_SRC_EXT, true);
}

/** Build a command from a token list; null when it is not a compile of a C-family source. */
function fp_command(array $tokens): ?FpCommand
{
    $idx = null;
    foreach ($tokens as $i => $t) {
        if (fp_kind($t) !== '') {
            $idx = $i;
            break;
        }
    }
    if ($idx === null) {
        return null;
    }
    $args = array_slice($tokens, $idx + 1);
    $isCompile = false;
    foreach ($args as $a) {
        if ($a === '-c' || $a === '/c' || $a === '-S') {
            $isCompile = true;
        }
    }
    if (!$isCompile) {
        return null;
    }
    $src = [];
    foreach ($args as $a) {
        if (fp_is_source($a)) {
            $src[] = str_replace('\\', '/', $a);
        }
    }
    return $src === [] ? null : new FpCommand($tokens[$idx], $args, $src);
}

/** @return list<FpCommand> */
function fp_from_compile_db(string $json): array
{
    $db = json_decode($json, true);
    if (!is_array($db)) {
        throw new FpError('compile_commands.json is not valid JSON');
    }
    $out = [];
    foreach ($db as $e) {
        if (!is_array($e)) {
            continue;
        }
        $tokens = isset($e['arguments']) && is_array($e['arguments']) ? array_map('strval', $e['arguments']) : fp_split((string) ($e['command'] ?? ''));
        $cmd = fp_command($tokens);
        if ($cmd === null && isset($e['file'])) {
            $kind = $tokens !== [] ? fp_kind($tokens[0]) : '';
            if ($kind !== '') {
                $cmd = new FpCommand($tokens[0], array_slice($tokens, 1), [str_replace('\\', '/', (string) $e['file'])]);
            }
        }
        if ($cmd === null) {
            continue;
        }
        // The "file" key is authoritative for the TU; relative names are relative to "directory".
        if (isset($e['file'])) {
            $f = str_replace('\\', '/', (string) $e['file']);
            if (!str_starts_with($f, '/') && preg_match('~^[A-Za-z]:/~', $f) !== 1 && isset($e['directory'])) {
                $f = rtrim(str_replace('\\', '/', (string) $e['directory']), '/') . '/' . $f;
            }
            $cmd = new FpCommand($cmd->compiler, $cmd->args, [$f]);
        }
        $out[] = $cmd;
    }
    return $out;
}

/** @return array<string,string> */
function fp_macros(string $makefile): array
{
    $m = [];
    foreach (preg_split('/\r\n|\n|\r/', $makefile) ?: [] as $l) {
        if (preg_match('/^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/', $l, $mm) === 1) {
            $m[$mm[1]] = $mm[2];
        }
    }
    return $m;
}

/** @param array<string,string> $macros */
function fp_expand(string $s, array $macros, int $depth = 0): string
{
    if ($depth > 12 || !str_contains($s, '$(')) {
        return $s;
    }
    $r = preg_replace_callback('/\$\(([A-Za-z_][A-Za-z0-9_]*)\)/', static fn(array $m): string => $macros[$m[1]] ?? '', $s);
    return fp_expand((string) $r, $macros, $depth + 1);
}

/**
 * Compile commands found in a text log: phpize/libtool lines, ninja and make echoes, nmake echoes.
 *
 * @param array<string,string> $macros
 * @return list<FpCommand>
 */
function fp_from_log(string $text, array $macros = [], bool $isMakefile = false): array
{
    $out = [];
    foreach (preg_split('/\r\n|\n|\r/', $text) ?: [] as $l) {
        $t = trim($l);
        if ($t === '' || $t[0] === '#') {
            continue;
        }
        if ($isMakefile && $l[0] !== "\t") {
            continue;
        }
        $t = ltrim($t, '@-+ ');
        if (str_contains($t, '$(')) {
            $t = fp_expand($t, $macros);
        }
        $tokens = fp_split($t);
        $cmd = fp_command($tokens);
        if ($cmd !== null) {
            $out[] = $cmd;
        }
    }
    return $out;
}

/** Strip the clang-cl pass-through prefix. */
function fp_norm_flag(string $f): string
{
    return str_starts_with($f, '/clang:') ? substr($f, 7) : $f;
}

/** @param list<string> $args */
function fp_isa_flags(array $args): array
{
    $out = [];
    foreach ($args as $a) {
        $f = fp_norm_flag($a);
        if (preg_match('/^-march=/', $f) === 1
            || preg_match('/^-m(?:sse3|ssse3|sse4(?:\.[12]|a)?|avx\w*|fma\w*|f16c|bmi2?|popcnt|lzcnt|movbe|xsave\w*|aes|pclmul|sha|vaes|gfni|vpclmulqdq|cx16|abm|adx|rdrnd|rdseed|clmul)$/', $f) === 1
            || preg_match('~^/arch:~i', $f) === 1) {
            $out[] = $f;
        }
    }
    return array_values(array_unique($out));
}

/** Remove "." and ".." segments (no filesystem access). */
function fp_collapse(string $p): string
{
    $abs = str_starts_with($p, '/');
    $drive = '';
    if (preg_match('~^([A-Za-z]:)/(.*)$~', $p, $m) === 1) {
        $drive = $m[1];
        $p = '/' . $m[2];
        $abs = true;
    }
    $out = [];
    foreach (explode('/', $p) as $seg) {
        if ($seg === '' || $seg === '.') {
            continue;
        }
        if ($seg === '..' && $out !== [] && end($out) !== '..') {
            array_pop($out);
            continue;
        }
        $out[] = $seg;
    }
    return $drive . ($abs ? '/' : '') . implode('/', $out);
}

/** @return string path relative to the repository where possible */
function fp_rel(string $p, string $root): string
{
    $p = fp_collapse(str_replace('\\', '/', $p));
    $root = rtrim(str_replace('\\', '/', $root), '/');
    if ($root !== '' && strncasecmp($p, $root . '/', strlen($root) + 1) === 0) {
        return substr($p, strlen($root) + 1);
    }
    if (preg_match('~(?:^|/)(src/(?:core|kernels|generated|php)/.*)$~', $p, $m) === 1) {
        return $m[1];
    }
    return $p;
}

function fp_under_src(string $rel): bool
{
    if (str_starts_with($rel, 'src/')) {
        return true;
    }
    if (str_starts_with($rel, '/') || preg_match('~^[A-Za-z]:/~', $rel) === 1) {
        return false;
    }
    return preg_match('~(^|/)src/(?:core|kernels|generated|php)/~', $rel) === 1;
}

/**
 * @param list<FpCommand> $cmds
 * @return array{0:list<array{0:string,1:string}>,1:int,2:int} findings (tu, message), commands seen, TUs under src/
 */
function fp_check(array $cmds, string $root, ?string $toolset, bool $isa): array
{
    $findings = [];
    $seenTu = 0;
    foreach ($cmds as $c) {
        $kind = fp_kind($c->compiler);
        if ($toolset === 'msvc') {
            $kind = 'cl';
        } elseif ($toolset === 'gcc') {
            $kind = 'gcc';
        } elseif ($toolset === 'clang' && $kind !== 'clangcl') {
            $kind = 'clang';
        }
        $flags = array_map('fp_norm_flag', $c->args);
        $lower = array_map('strtolower', $c->args);
        foreach ($c->sources as $src) {
            $rel = fp_rel($src, $root);
            if (!fp_under_src($rel)) {
                continue;
            }
            $seenTu++;
            $add = static function (string $msg) use (&$findings, $rel): void {
                $findings[$rel . "\0" . $msg] = [$rel, $msg];
            };
            // Required contraction / precision flag.
            $off = in_array('-ffp-contract=off', $flags, true);
            $precise = in_array('/fp:precise', $lower, true);
            $ok = match ($kind) {
                'cl' => $precise,
                'clang', 'gcc' => $off,
                default => $off || $precise,
            };
            if (!$ok) {
                $need = match ($kind) {
                    'cl' => '/fp:precise',
                    'clang', 'gcc' => '-ffp-contract=off',
                    'clangcl' => '-ffp-contract=off (or /clang:-ffp-contract=off, or /fp:precise)',
                    default => '-ffp-contract=off or /fp:precise',
                };
                $add("missing $need");
            }
            foreach ($flags as $i => $f) {
                if (in_array($f, FP_FORBIDDEN, true) || in_array(strtolower($lower[$i]), FP_FORBIDDEN_CL, true)) {
                    $add("forbidden flag $f");
                }
            }
            if (!$isa) {
                continue;
            }
            $found = fp_isa_flags($c->args);
            $tier = null;
            if (preg_match('~(?:^|/)src/kernels/([^/]+)/~', $rel, $m) === 1) {
                $tier = $m[1];
            }
            if ($tier !== null && isset(FP_TIERS[$tier])) {
                $col = match ($kind) {
                    'cl' => 1,
                    'clangcl' => 2,
                    default => 0,
                };
                $want = FP_TIERS[$tier][$col];
                if ($want === null) {
                    if ($found !== []) {
                        $add("tier $tier must carry no instruction-set flag, found " . implode(' ', $found));
                    }
                } else {
                    $foundNorm = $kind === 'cl' ? array_map('strtolower', $found) : $found;
                    $wantNorm = $kind === 'cl' ? strtolower($want) : $want;
                    if (!in_array($wantNorm, $foundNorm, true)) {
                        $add("tier $tier needs $want");
                    }
                    $extra = array_values(array_filter($foundNorm, static fn(string $x): bool => $x !== $wantNorm));
                    if ($extra !== []) {
                        $add("tier $tier carries extra instruction-set flag(s): " . implode(' ', $extra));
                    }
                }
            } elseif ($found !== []) {
                $where = $tier !== null ? "unknown kernel directory $tier" : 'a TU outside the kernel tiers';
                $add("$where must not carry instruction-set flags, found " . implode(' ', $found));
            }
        }
    }
    return [array_values($findings), count($cmds), $seenTu];
}

/** @param list<string> $argv */
function fp_main(array $argv): int
{
    $db = [];
    $logs = [];
    $makefiles = [];
    $toolset = null;
    $isa = false;
    $root = null;
    $n = count($argv);
    try {
        for ($i = 1; $i < $n; $i++) {
            $a = $argv[$i];
            if ($a === '--self-test') {
                return fp_self_test();
            }
            if ($a === '--isa') {
                $isa = true;
                continue;
            }
            if (!str_starts_with($a, '--')) {
                throw new FpError("unexpected argument $a");
            }
            $name = substr($a, 2);
            $val = null;
            if (($eq = strpos($name, '=')) !== false) {
                $val = substr($name, $eq + 1);
                $name = substr($name, 0, $eq);
            }
            if (!in_array($name, ['compile-db', 'build-log', 'makefile', 'toolset', 'root'], true)) {
                throw new FpError("unknown option --$name");
            }
            $val ??= $argv[++$i] ?? throw new FpError("option --$name needs a value");
            match ($name) {
                'compile-db' => $db[] = $val,
                'build-log' => $logs[] = $val,
                'makefile' => $makefiles[] = $val,
                'toolset' => $toolset = $val,
                'root' => $root = $val,
            };
        }
        if ($toolset !== null && !in_array($toolset, ['msvc', 'clang', 'gcc'], true)) {
            throw new FpError('--toolset must be msvc, clang or gcc');
        }
        if ($db === [] && $logs === [] && $makefiles === []) {
            throw new FpError('usage: check_fp_flags.php (--compile-db <file> | --build-log <file>) [--toolset msvc|clang|gcc] [--isa]');
        }
        $root = (string) ($root ?? dirname(__DIR__, 2));
        $macros = [];
        foreach ($makefiles as $mf) {
            $macros = array_merge($macros, fp_macros(fp_read($mf)));
        }
        $cmds = [];
        foreach ($db as $f) {
            $cmds = array_merge($cmds, fp_from_compile_db(fp_read($f)));
        }
        foreach ($logs as $f) {
            $cmds = array_merge($cmds, fp_from_log(fp_read($f), $macros));
        }
        foreach ($makefiles as $f) {
            $cmds = array_merge($cmds, fp_from_log(fp_read($f), $macros, true));
        }
        if ($cmds === []) {
            throw new FpError('no compile commands recognised in the input (wrong file or unsupported log format)');
        }
        [$findings, $count, $tus] = fp_check($cmds, $root, $toolset, $isa);
        foreach ($findings as [$tu, $msg]) {
            echo "$tu: [fp-flags] $msg\n";
        }
        if ($findings !== []) {
            fwrite(STDERR, 'check_fp_flags.php: ' . count($findings) . " finding(s) in $tus TU(s)\n");
            return 1;
        }
        fwrite(STDERR, "check_fp_flags.php: $count command(s), $tus TU(s) under src/, clean\n");
        return 0;
    } catch (FpError $e) {
        fwrite(STDERR, 'check_fp_flags.php: ' . $e->getMessage() . "\n");
        return 2;
    }
}

function fp_read(string $f): string
{
    if (!is_file($f)) {
        throw new FpError("file not found: $f");
    }
    return (string) file_get_contents($f);
}

function fp_self_test(): int
{
    $total = 0;
    $failed = 0;
    $root = '/r';
    $run = static function (string $label, string $log, bool|string $expect, array $o = []) use (&$total, &$failed, $root): void {
        $total++;
        $cmds = fp_from_log($log, $o['macros'] ?? []);
        [$f, , $tus] = fp_check($cmds, $root, $o['toolset'] ?? null, (bool) ($o['isa'] ?? false));
        if ($expect === true) {
            $ok = $f === [] && $tus > 0;
        } else {
            $ok = false;
            foreach ($f as [, $m]) {
                if (str_contains($m, (string) $expect)) {
                    $ok = true;
                }
            }
        }
        if (!$ok) {
            $failed++;
            echo "FAIL $label (got " . ($f === [] ? "no findings, $tus TU(s)" : $f[0][1]) . ")\n";
        }
    };

    // GCC / Clang through libtool, as phpize prints it.
    $lt = static fn(string $flags, string $file = '/r/src/core/nd_a.c', string $cc = 'cc'): string
        => "/bin/bash /r/libtool --mode=compile $cc -I. -I/r -DHAVE_CONFIG_H $flags -c $file -o src/core/nd_a.lo\n";
    $run('gcc: -ffp-contract=off', $lt('-O2 -ffp-contract=off'), true);
    $run('gcc: flag missing', $lt('-O2'), 'missing -ffp-contract=off');
    $run('gcc: -ffast-math', $lt('-O2 -ffp-contract=off -ffast-math'), 'forbidden flag -ffast-math');
    $run('gcc: -Ofast', $lt('-Ofast -ffp-contract=off'), 'forbidden flag -Ofast');
    $run('gcc: -funsafe-math-optimizations', $lt('-ffp-contract=off -funsafe-math-optimizations'), 'forbidden flag -funsafe-math-optimizations');
    $run('gcc: -ffp-contract=fast', $lt('-ffp-contract=off -ffp-contract=fast'), 'forbidden flag -ffp-contract=fast');
    $run('gcc: -ffp-contract=on', $lt('-ffp-contract=on'), 'forbidden flag -ffp-contract=on');
    $run('gcc: /fp:precise is not a gcc flag', $lt('/fp:precise'), 'missing -ffp-contract=off');
    $run('TU outside src is not checked', $lt('-O2', '/r/tests/c/t.c') . $lt('-ffp-contract=off'), true);
    $run('quoted source with spaces is split correctly', $lt('-ffp-contract=off', '"/r/src/core/nd_a.c"'), true);
    $run('ninja prefix and ccache wrapper', "[3/9] ccache /usr/bin/clang-23 -O2 -ffp-contract=off -c /r/src/core/nd_a.c -o x.o\n", true);
    $run('ninja line without the flag', "[3/9] /usr/bin/clang -O2 -c /r/src/core/nd_a.c -o x.o\n", 'missing');
    $run('direct libtool second line', "cc -I. -ffp-contract=off -fPIC -DPIC -c /r/src/php/numpower.c -o src/php/.libs/numpower.o\n", true);
    $run('link lines are ignored', "cc -shared -o x.so a.o b.o\n" . $lt('-ffp-contract=off'), true);
    $total++;
    [$none, , $noTus] = fp_check(fp_from_log($lt('-O2', '/r/tests/c/t.c')), '/r', null, false);
    if ($none !== [] || $noTus !== 0) {
        $failed++;
        echo "FAIL commands outside src/ are not counted as TUs\n";
    }

    // MSVC cl and clang-cl, as nmake echoes them.
    $cl = static fn(string $flags, string $src = 'src\\core\\nd_a.c', string $exe = '"cl.exe"'): string
        => "\t$exe /nologo /I C:\\php\\include /D ZEND_WIN32=1 $flags /c $src /FoRelease\\\n";
    $run('cl: /fp:precise', $cl('/MD /O2 /fp:precise'), true);
    $run('cl: case-insensitive /FP:PRECISE', $cl('/FP:PRECISE'), true);
    $run('cl: flag missing', $cl('/MD /O2'), 'missing /fp:precise');
    $run('cl: -ffp-contract=off does not satisfy cl', $cl('-ffp-contract=off'), 'missing /fp:precise');
    $run('cl: /fp:fast', $cl('/fp:precise /fp:fast'), 'forbidden flag /fp:fast');
    $run('cl: /fp:contract', $cl('/fp:precise /fp:contract'), 'forbidden flag /fp:contract');
    $run('cl: several sources on one line', "\t\"cl.exe\" /nologo /fp:precise /c src\\core\\a.c src\\core\\b.c /FoRelease\\\n", true);
    $run('cl: a non-src source first, the src source second is still judged', "\t\"cl.exe\" /nologo /c tests\\c\\t.c src\\core\\b.c /FoRelease\\\n", 'missing /fp:precise');
    $run('cl: several sources, flag missing', "\t\"cl.exe\" /nologo /c src\\core\\a.c src\\core\\b.c /FoRelease\\\n", 'missing /fp:precise');
    $cc = static fn(string $flags, string $src = 'src\\core\\nd_a.c'): string => $cl($flags, $src, '"clang-cl.exe"');
    $run('clang-cl: -ffp-contract=off', $cc('-ffp-contract=off'), true);
    $run('clang-cl: /clang:-ffp-contract=off', $cc('/clang:-ffp-contract=off'), true);
    $run('clang-cl: /fp:precise', $cc('/fp:precise'), true);
    $run('clang-cl: missing', $cc('-msse2'), 'missing -ffp-contract=off');
    $run('clang-cl: /clang:-ffast-math', $cc('/fp:precise /clang:-ffast-math'), 'forbidden flag -ffast-math');
    $run('clang-cl: /clang:-ffp-contract=fast', $cc('/clang:-ffp-contract=off /clang:-ffp-contract=fast'), 'forbidden flag -ffp-contract=fast');
    $run('--toolset msvc on an unlabelled compiler', "\tcc /fp:precise -c src/core/a.c\n", true, ['toolset' => 'msvc']);
    $run('--toolset gcc rejects /fp:precise', "\tcc /fp:precise -c src/core/a.c\n", 'missing -ffp-contract=off', ['toolset' => 'gcc']);

    // nmake with macros resolved from the Makefile.
    $mk = fp_macros("CC=\"cl.exe\"\nCFLAGS_NUMPOWER=/D ZEND_WIN32=1 /fp:precise\nCFLAGS_BD_EXT_NUMPOWER_SRC_KERNELS_X86_64_V3=/arch:AVX2\nCFLAGS=/nologo\n");
    $run('nmake macros resolved', "\t\$(CC) \$(CFLAGS_NUMPOWER) \$(CFLAGS) \$(CFLAGS_BD_EXT_NUMPOWER_SRC_KERNELS_X86_64_V3) /c src\\kernels\\x86_64_v3\\k.c\n", true, ['macros' => $mk, 'isa' => true]);
    $mk2 = fp_macros("CC=\"cl.exe\"\nCFLAGS_NUMPOWER=/D ZEND_WIN32=1\nCFLAGS=/nologo\n");
    $run('nmake macros without the flag', "\t\$(CC) \$(CFLAGS_NUMPOWER) \$(CFLAGS) /c src\\core\\k.c\n", 'missing /fp:precise', ['macros' => $mk2]);
    $mkNested = fp_macros("CC=cl.exe\nBASE=/fp:precise\nCFLAGS_X=\$(BASE) /O2\n");
    $run('nested macros', "\t\$(CC) \$(CFLAGS_X) /c src\\core\\k.c\n", true, ['macros' => $mkNested]);

    // ISA tiers.
    $g = static fn(string $dir, string $flags): string => $lt("-ffp-contract=off $flags", "/r/src/kernels/$dir/k.c");
    $run('isa gcc: x86_64 with -march=x86-64', $g('x86_64', '-march=x86-64'), true, ['isa' => true]);
    $run('isa gcc: x86_64 without a flag', $g('x86_64', ''), 'needs -march=x86-64', ['isa' => true]);
    $run('isa gcc: x86_64_v2', $g('x86_64_v2', '-march=x86-64-v2'), true, ['isa' => true]);
    $run('isa gcc: x86_64_v3', $g('x86_64_v3', '-march=x86-64-v3'), true, ['isa' => true]);
    $run('isa gcc: x86_64_v4', $g('x86_64_v4', '-march=x86-64-v4'), true, ['isa' => true]);
    $run('isa gcc: v3 directory with the v2 flag', $g('x86_64_v3', '-march=x86-64-v2'), 'tier x86_64_v3 needs -march=x86-64-v3', ['isa' => true]);
    $run('isa gcc: v3 with an extra flag', $g('x86_64_v3', '-march=x86-64-v3 -mavx512f'), 'extra instruction-set flag', ['isa' => true]);
    $run('isa gcc: v3 with -mfma only', $g('x86_64_v3', '-mfma'), 'needs -march=x86-64-v3', ['isa' => true]);
    $run('isa gcc: v4 with native', $g('x86_64_v4', '-march=x86-64-v4 -march=native'), 'extra instruction-set flag', ['isa' => true]);
    $run('isa gcc: core TU with -march', $lt('-ffp-contract=off -march=x86-64-v3'), 'must not carry instruction-set flags', ['isa' => true]);
    $run('isa gcc: core TU with -mavx2', $lt('-ffp-contract=off -mavx2'), 'must not carry instruction-set flags', ['isa' => true]);
    $run('isa gcc: core TU with -msse2 is baseline', $lt('-ffp-contract=off -msse2 -mtune=generic'), true, ['isa' => true]);
    $run('isa gcc: unknown kernel directory with a flag', $g('generic', '-march=x86-64-v2'), 'unknown kernel directory', ['isa' => true]);
    $run('isa gcc: unknown kernel directory without a flag', $g('generic', ''), true, ['isa' => true]);
    $run('isa off: flags are not looked at', $lt('-ffp-contract=off -march=native'), true);
    $k = static fn(string $dir, string $flags, string $exe = '"cl.exe"', string $fp = '/fp:precise'): string
        => "\t$exe /nologo $fp $flags /c src\\kernels\\$dir\\k.c\n";
    $run('isa cl: x86_64 without arch', $k('x86_64', ''), true, ['isa' => true]);
    $run('isa cl: x86_64 with /arch:AVX2', $k('x86_64', '/arch:AVX2'), 'must carry no instruction-set flag', ['isa' => true]);
    $run('isa cl: v2', $k('x86_64_v2', '/arch:SSE4.2'), true, ['isa' => true]);
    $run('isa cl: v3', $k('x86_64_v3', '/arch:AVX2'), true, ['isa' => true]);
    $run('isa cl: v3 case-insensitive', $k('x86_64_v3', '/arch:avx2'), true, ['isa' => true]);
    $run('isa cl: v4', $k('x86_64_v4', '/arch:AVX512'), true, ['isa' => true]);
    $run('isa cl: v4 with the v3 flag', $k('x86_64_v4', '/arch:AVX2'), 'tier x86_64_v4 needs /arch:AVX512', ['isa' => true]);
    $run('isa cl: other TU with /arch', "\t\"cl.exe\" /fp:precise /arch:AVX2 /c src\\core\\a.c\n", 'must not carry instruction-set flags', ['isa' => true]);
    $cck = static fn(string $dir, string $flags): string => $k($dir, $flags, '"clang-cl.exe"', '-ffp-contract=off');
    $run('isa clang-cl: x86_64 with -msse2 only', $cck('x86_64', '-msse2'), true, ['isa' => true]);
    $run('isa clang-cl: v3 /clang:-march', $cck('x86_64_v3', '/clang:-march=x86-64-v3'), true, ['isa' => true]);
    $run('isa clang-cl: v3 missing', $cck('x86_64_v3', ''), 'needs -march=x86-64-v3', ['isa' => true]);
    $run('isa clang-cl: v2 with the v4 flag', $cck('x86_64_v2', '/clang:-march=x86-64-v4'), 'tier x86_64_v2 needs', ['isa' => true]);
    $run('isa clang-cl: x86_64 with a march', $cck('x86_64', '/clang:-march=x86-64-v2'), 'must carry no instruction-set flag', ['isa' => true]);

    // compile_commands.json.
    $total++;
    $json = json_encode([
        ['directory' => '/r/out/gcc', 'command' => '/usr/bin/cc -O2 -ffp-contract=off -c /r/src/core/a.c -o a.o', 'file' => '/r/src/core/a.c'],
        ['directory' => '/r/out/gcc', 'arguments' => ['/usr/bin/cc', '-O2', '-c', '../../src/core/b.c', '-o', 'b.o'], 'file' => '../../src/core/b.c'],
        ['directory' => '/r/out/gcc', 'command' => '/usr/bin/cc -O2 -c /r/tests/c/t.c', 'file' => '/r/tests/c/t.c'],
        ['directory' => 'C:/w/out/clangcl', 'command' => 'C:\\llvm\\bin\\clang-cl.exe /nologo /c C:\\w\\src\\core\\c.c /clang:-ffast-math -ffp-contract=off', 'file' => 'C:\\w\\src\\core\\c.c'],
    ]);
    $dbc = fp_from_compile_db((string) $json);
    [$f, $cnt, $tus] = fp_check($dbc, '/r', null, false);
    $msgs = array_map(static fn(array $x): string => $x[0] . '=' . $x[1], $f);
    $want = ['src/core/b.c=missing -ffp-contract=off', 'src/core/c.c=forbidden flag -ffast-math'];
    $ok = $cnt === 4 && $tus === 3 && $msgs === $want;
    if (!$ok) {
        $failed++;
        echo 'FAIL compile_commands.json handling (got ' . implode('; ', $msgs) . ")\n";
    }
    $total++;
    try {
        fp_from_compile_db('{not json');
        $failed++;
        echo "FAIL compile_commands.json: invalid JSON must be an error\n";
    } catch (FpError) {
    }

    echo "check_fp_flags self-test: " . ($total - $failed) . " passed, $failed failed\n";
    return $failed === 0 ? 0 : 1;
}

exit(fp_main($argv));
