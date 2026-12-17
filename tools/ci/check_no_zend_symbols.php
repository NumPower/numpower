<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: GNU binutils nm and LLVM llvm-nm output formats; PHP symbol naming conventions (public headers only)
 *
 * The core library must not depend on the PHP engine: no undefined symbol may name an engine
 * function, allocator wrapper or global.
 *
 *   php tools/ci/check_no_zend_symbols.php --lib <ndcore lib>... [--nm <path>]
 *   php tools/ci/check_no_zend_symbols.php --self-test
 *
 * Forbidden undefined symbols: zend_*, _emalloc*, _ecalloc*, _erealloc*, _safe_e*, _efree*, _estr*,
 * _femalloc*, php_*, executor_globals, compiler_globals, sapi_*, tsrm_*. Platform decoration is removed
 * before matching: a leading __imp_ (COFF import thunk), one or more leading underscores (Mach-O and
 * 32-bit COFF), and a trailing @@VERSION, @VERSION or @N decoration.
 * Exit status: 0 clean, 1 findings, 2 usage or tool error.
 */

declare(strict_types=1);

if (PHP_VERSION_ID < 80300) {
    fwrite(STDERR, "check_no_zend_symbols.php needs PHP 8.3 or newer\n");
    exit(2);
}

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

final class ZsError extends RuntimeException
{
}

const ZS_PATTERN = '/^(?:zend_|_emalloc|_ecalloc|_erealloc|_safe_e|_efree|_estr|_femalloc|php_|executor_globals|compiler_globals|sapi_|tsrm_)/';

/** Remove platform decoration; the result is the candidate list to test. */
function zs_candidates(string $raw): array
{
    $n = $raw;
    if (str_starts_with($n, '__imp_')) {
        $n = substr($n, 6);
    }
    $n = preg_replace('/@@?[A-Za-z0-9_.]+$/', '', $n) ?? $n;
    $n = ltrim($n, '@');
    $out = [$n];
    if (str_starts_with($n, '_')) {
        $out[] = substr($n, 1);
        $all = ltrim($n, '_');
        if ($all !== '') {
            $out[] = $all;
        }
    }
    return array_values(array_unique($out));
}

function zs_forbidden(string $raw): bool
{
    foreach (zs_candidates($raw) as $c) {
        if (preg_match(ZS_PATTERN, $c) === 1) {
            return true;
        }
    }
    return false;
}

/**
 * Parse "nm -u" output.
 *
 * @return list<array{0:string,1:string}> member label and raw symbol name
 */
function zs_parse(string $text, string $default): array
{
    $out = [];
    $member = $default;
    foreach (preg_split('/\r\n|\n|\r/', $text) ?: [] as $l) {
        $t = trim($l);
        if ($t === '') {
            continue;
        }
        if (preg_match('/^(?:[0-9A-Fa-f]+\s+)?[UuWwVv]\s+(\S+)$/', $t, $m) === 1) {
            $out[] = [$member, $m[1]];
            continue;
        }
        if (str_ends_with($t, ':') && !str_contains($t, ' ')) {
            $member = substr($t, 0, -1);
            continue;
        }
        if (preg_match('/^\S+$/', $t) === 1) {
            $out[] = [$member, $t];
        }
    }
    return $out;
}

/** @param list<string> $argv */
function zs_main(array $argv): int
{
    $libs = [];
    $nm = null;
    $n = count($argv);
    try {
        for ($i = 1; $i < $n; $i++) {
            $a = $argv[$i];
            if ($a === '--self-test') {
                return zs_self_test();
            }
            if (!str_starts_with($a, '--')) {
                throw new ZsError("unexpected argument $a");
            }
            $name = substr($a, 2);
            $val = null;
            if (($eq = strpos($name, '=')) !== false) {
                $val = substr($name, $eq + 1);
                $name = substr($name, 0, $eq);
            }
            if ($name !== 'lib' && $name !== 'nm') {
                throw new ZsError("unknown option --$name");
            }
            $val ??= $argv[++$i] ?? throw new ZsError("option --$name needs a value");
            if ($name === 'lib') {
                foreach (explode(',', $val) as $one) {
                    if (trim($one) !== '') {
                        $libs[] = trim($one);
                    }
                }
            } else {
                $nm = $val;
            }
        }
        if ($libs === []) {
            throw new ZsError('usage: check_no_zend_symbols.php --lib <ndcore lib> [--nm <path>]');
        }
        foreach ($libs as $l) {
            if (!is_file($l)) {
                throw new ZsError("library not found: $l");
            }
        }
        $nm ??= DIRECTORY_SEPARATOR === '\\' ? 'llvm-nm' : 'nm';
        $bad = 0;
        foreach ($libs as $lib) {
            [$code, $out, $err] = zs_run([$nm, '-u', $lib]);
            if ($code !== 0) {
                throw new ZsError("$nm -u failed for $lib: " . trim($err));
            }
            foreach (zs_parse($out, $lib) as [$member, $sym]) {
                if (zs_forbidden($sym)) {
                    $bad++;
                    echo "$member: $sym: [no-zend-symbols] the core library must not reference this engine symbol\n";
                }
            }
        }
        if ($bad > 0) {
            fwrite(STDERR, "check_no_zend_symbols.php: $bad forbidden undefined symbol(s)\n");
            return 1;
        }
        fwrite(STDERR, "check_no_zend_symbols.php: no engine symbols referenced\n");
        return 0;
    } catch (ZsError $e) {
        fwrite(STDERR, 'check_no_zend_symbols.php: ' . $e->getMessage() . "\n");
        return 2;
    }
}

/** @return array{0:int,1:string,2:string} */
function zs_run(array $cmd): array
{
    $out = tempnam(sys_get_temp_dir(), 'zso');
    $err = tempnam(sys_get_temp_dir(), 'zse');
    if ($out === false || $err === false) {
        throw new ZsError('cannot create a temporary file');
    }
    try {
        $run = $cmd;
        if (DIRECTORY_SEPARATOR === '\\' && preg_match('/\.(cmd|bat)$/i', $cmd[0]) === 1) {
            $q = [];
            foreach ($cmd as $k => $a) {
                $q[] = preg_match('/[\s&|<>()^"%!,;=]/', $a) === 1 || $k === 0 ? '"' . str_replace('"', '""', $a) . '"' : $a;
            }
            $run = 'cmd /d /s /c "' . implode(' ', $q) . '"';
        }
        $pipes = [];
        $proc = @proc_open($run, [0 => ['pipe', 'r'], 1 => ['file', $out, 'w'], 2 => ['file', $err, 'w']], $pipes);
        if (!is_resource($proc)) {
            throw new ZsError('cannot start ' . $cmd[0]);
        }
        fclose($pipes[0]);
        $code = proc_close($proc);
        return [$code, (string) file_get_contents($out), (string) file_get_contents($err)];
    } finally {
        @unlink($out);
        @unlink($err);
    }
}

function zs_self_test(): int
{
    $total = 0;
    $failed = 0;
    $t = static function (string $label, bool $ok) use (&$total, &$failed): void {
        $total++;
        if (!$ok) {
            $failed++;
            echo "FAIL $label\n";
        }
    };

    $bad = [
        'zend_throw_exception', 'zend_hash_find', '_emalloc', '_emalloc_56', '_ecalloc', '_erealloc', '_erealloc2', '_safe_emalloc',
        '_safe_erealloc', '_efree', '_estrdup', '_estrndup', '_femalloc', 'php_printf', 'php_error_docref', 'executor_globals',
        'executor_globals_offset', 'compiler_globals', 'sapi_module', 'tsrm_get_ls_cache', '__imp_zend_hash_find', '__imp__emalloc',
        '__imp_php_printf', '_zend_hash_find', '__emalloc', '__zend_malloc', '_php_error_docref', 'zend_hash_find@@PHP_8', 'zend_foo@16',
        '_zend_foo@8', '@zend_foo@8', '__imp__zend_foo', '__imp_executor_globals',
    ];
    foreach ($bad as $s) {
        $t("forbidden: $s", zs_forbidden($s));
    }
    $good = [
        'memcpy', 'memset', 'strlen', 'malloc', 'free', '_aligned_malloc', '__imp_malloc', '_memcpy', 'nd_alloc', 'nd_zend_free', 'pthread_create',
        'memcpy@GLIBC_2.14', 'aligned_alloc', '__stack_chk_fail', '_ZSt4cout', 'emalloc_like', 'myphp_printf', 'sapiens', 'estrdup', 'nd_php_helper',
        '__acrt_iob_func', '__imp_fprintf', 'zendesk',
    ];
    foreach ($good as $s) {
        // "zendesk" is the one deliberate near miss: it has no underscore after "zend", so it is allowed.
        $t("allowed: $s", !zs_forbidden($s));
    }

    $elf = "\nlibndcore.a:\n\nnd_a.c.o:\n                 U memcpy\n                 U zend_hash_find\n                 w __gmon_start__\n\nnd_b.c.o:\n                 U _efree\n                 U strlen@GLIBC_2.2.5\n";
    $p = zs_parse($elf, 'libndcore.a');
    $hits = array_filter($p, static fn(array $x): bool => zs_forbidden($x[1]));
    $t('nm output: members and symbols', count($p) === 5 && count($hits) === 2 && array_values($hits)[0][0] === 'nd_a.c.o' && array_values($hits)[1][0] === 'nd_b.c.o');
    $mach = "libndcore.a(nd_a.o):\n                 U _memcpy\n                 U __emalloc\n                 U _php_printf\n";
    $mh = array_filter(zs_parse($mach, 'x'), static fn(array $x): bool => zs_forbidden($x[1]));
    $t('Mach-O style output', count($mh) === 2 && array_values($mh)[0][0] === 'libndcore.a(nd_a.o)');
    $coff = "\nnd_a.obj:\n         U __imp_malloc\n         U __imp_zend_foo\n         U memcpy\n\nnd_b.obj:\n         U _emalloc\n";
    $ch = array_filter(zs_parse($coff, 'x'), static fn(array $x): bool => zs_forbidden($x[1]));
    $t('COFF style output', count($ch) === 2);
    $bare = zs_parse("memcpy\nzend_foo\n", 'lib');
    $t('bare symbol list', count($bare) === 2 && zs_forbidden($bare[1][1]) && !zs_forbidden($bare[0][1]));
    $t('empty output', zs_parse("\n\n", 'lib') === []);
    $t('defined symbols are not parsed as undefined', zs_parse("00000000 T zend_ok\n00000000 D php_data\n", 'lib') === []);

    echo "check_no_zend_symbols self-test: " . ($total - $failed) . " passed, $failed failed\n";
    return $failed === 0 ? 0 : 1;
}

exit(zs_main($argv));
