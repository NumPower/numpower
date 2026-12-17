<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: C11 (N1570) lexical rules for comments and literals; PHP internals headers (names only)
 *
 * Memory and engine-boundary bans for the C sources and the phpt tests.
 *
 *   php tools/ci/check_bans.php [--root <dir>] [<path>...]
 *   php tools/ci/check_bans.php --self-test
 *
 * Core (src/core, src/kernels, src/generated, except nd_mem.c and nd_platform.c): no raw allocation calls
 * and no Zend or PHP header includes.
 * Binding (src/php): no zend_try, no persistent pemalloc, no GC_REFCOUNT in a free_obj handler, no
 * brace-initialised zend_object_handlers, no unguarded ZVAL_COPY(result, op1), no ZEND_ASSERT, no
 * zend_error with E_WARNING / E_NOTICE / E_DEPRECATED, no GC_ADDREF on a zend_array pointer.
 * Engine internals (EX, EX_VAR, current_execute_data, opline, user opcode handlers) only in
 * src/php/php_elide.c and, during P1, src/php/spike/.
 * phpt: no report_memleaks=0, no XLEAK section, no lowered error_reporting.
 *
 * A reviewed exception is written as a block comment "ban-allow: <reason>" on the same line.
 * tools/analysis/fixtures/ is deliberately buggy analyser input and is skipped.
 * Exit status: 0 clean, 1 findings, 2 usage error.
 */

declare(strict_types=1);

if (PHP_VERSION_ID < 80300) {
    fwrite(STDERR, "check_bans.php needs PHP 8.3 or newer\n");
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

const BANS_C_EXT = ['c', 'h', 'cc', 'cpp', 'cxx', 'hh', 'hpp'];
const BANS_CORE_DIRS = ['src/core/', 'src/kernels/', 'src/generated/'];
const BANS_CORE_EXEMPT = ['nd_mem.c', 'nd_platform.c'];
const BANS_ELIDE_OK = ['src/php/php_elide.c', 'src/php/spike/'];

/**
 * Blank out comments and literals while keeping every offset and newline in place.
 *
 * @return array{0:string,1:string} [comments blanked, comments and literal contents blanked]
 */
function bans_strip(string $s): array
{
    $n = strlen($s);
    $a = $s;
    $b = $s;
    $i = 0;
    while ($i < $n) {
        $c = $s[$i];
        $d = $i + 1 < $n ? $s[$i + 1] : '';
        if ($c === '/' && $d === '/') {
            while ($i < $n) {
                if ($s[$i] === "\n") {
                    $j = $i - 1;
                    if ($j >= 0 && $s[$j] === "\r") {
                        $j--;
                    }
                    if ($j >= 0 && $s[$j] === '\\') {
                        $i++;
                        continue;
                    }
                    break;
                }
                if ($s[$i] !== "\r") {
                    $a[$i] = ' ';
                    $b[$i] = ' ';
                }
                $i++;
            }
            continue;
        }
        if ($c === '/' && $d === '*') {
            $a[$i] = $a[$i + 1] = ' ';
            $b[$i] = $b[$i + 1] = ' ';
            $i += 2;
            while ($i < $n && !($s[$i] === '*' && $i + 1 < $n && $s[$i + 1] === '/')) {
                if ($s[$i] !== "\n" && $s[$i] !== "\r") {
                    $a[$i] = ' ';
                    $b[$i] = ' ';
                }
                $i++;
            }
            if ($i < $n) {
                $a[$i] = $a[$i + 1] = ' ';
                $b[$i] = $b[$i + 1] = ' ';
                $i += 2;
            }
            continue;
        }
        if ($c === '"' || $c === "'") {
            $q = $c;
            $i++;
            while ($i < $n && $s[$i] !== $q) {
                if ($s[$i] === "\n") {
                    break;
                }
                if ($s[$i] === '\\' && $i + 1 < $n) {
                    $b[$i] = ' ';
                    $i++;
                }
                if ($s[$i] !== "\n" && $s[$i] !== "\r") {
                    $b[$i] = ' ';
                }
                $i++;
            }
            if ($i < $n && $s[$i] === $q) {
                $i++;
            }
            continue;
        }
        $i++;
    }
    return [$a, $b];
}

/** Offset of the bracket that closes the one at $open, or -1. */
function bans_match(string $s, int $open): int
{
    $pairs = ['(' => ')', '{' => '}', '[' => ']'];
    $o = $s[$open];
    $c = $pairs[$o];
    $depth = 0;
    $n = strlen($s);
    for ($i = $open; $i < $n; $i++) {
        if ($s[$i] === $o) {
            $depth++;
        } elseif ($s[$i] === $c) {
            $depth--;
            if ($depth === 0) {
                return $i;
            }
        }
    }
    return -1;
}

/** @return list<string> top-level comma separated arguments inside the brackets at $open */
function bans_args(string $s, int $open): array
{
    $close = bans_match($s, $open);
    if ($close < 0) {
        return [];
    }
    $args = [];
    $depth = 0;
    $cur = '';
    for ($i = $open + 1; $i < $close; $i++) {
        $ch = $s[$i];
        if ($ch === '(' || $ch === '[' || $ch === '{') {
            $depth++;
        } elseif ($ch === ')' || $ch === ']' || $ch === '}') {
            $depth--;
        }
        if ($ch === ',' && $depth === 0) {
            $args[] = trim($cur);
            $cur = '';
        } else {
            $cur .= $ch;
        }
    }
    $args[] = trim($cur);
    return $args;
}

function bans_line(string $s, int $off): int
{
    return substr_count($s, "\n", 0, $off) + 1;
}

function bans_zend_header(string $inc): bool
{
    $inc = str_replace('\\', '/', $inc);
    $base = strtolower(basename($inc));
    if (preg_match('~^(zend|php|tsrm|sapi)~', $base) === 1 || in_array($base, ['snprintf.h', 'spprintf.h'], true)) {
        return true;
    }
    return preg_match('~(^|/)(Zend|TSRM|main|ext|sapi)/~', $inc) === 1;
}

/** Last identifier in an expression such as "obj->ht" or "&x" ("" when there is none). */
function bans_last_ident(string $e): string
{
    if (preg_match_all('/[A-Za-z_]\w*/', $e, $m) > 0) {
        return end($m[0]);
    }
    return '';
}

/**
 * Check one C source. $path decides which rule groups apply.
 *
 * @return list<array{0:int,1:string}> line and message
 */
function bans_check_c(string $path, string $text): array
{
    $out = [];
    $core = false;
    foreach (BANS_CORE_DIRS as $d) {
        if (str_starts_with($path, $d)) {
            $core = !in_array(basename($path), BANS_CORE_EXEMPT, true);
        }
    }
    $binding = str_starts_with($path, 'src/php/');
    $engineOk = false;
    foreach (BANS_ELIDE_OK as $e) {
        if ($path === $e || (str_ends_with($e, '/') && str_starts_with($path, $e))) {
            $engineOk = true;
        }
    }
    $inSrc = str_starts_with($path, 'src/');
    if (!$core && !$binding && !($inSrc && !$engineOk)) {
        return [];
    }
    [$noc, $code] = bans_strip($text);

    if ($core) {
        if (preg_match_all('/(?<![A-Za-z0-9_])(malloc|calloc|realloc|free|aligned_alloc|posix_memalign|_aligned_malloc|alloca|_alloca|emalloc|efree|pemalloc)\s*\(/', $code, $m, PREG_OFFSET_CAPTURE) > 0) {
            foreach ($m[1] as [$name, $off]) {
                $out[] = [bans_line($code, (int) $off), "raw allocation call $name( is not allowed in core code"];
            }
        }
        if (preg_match_all('/^[ \t]*#[ \t]*include[ \t]*[<"]([^>"\r\n]+)[>"]/m', $noc, $m, PREG_OFFSET_CAPTURE) > 0) {
            foreach ($m[1] as [$inc, $off]) {
                if (bans_zend_header((string) $inc)) {
                    $out[] = [bans_line($noc, (int) $off), 'core code must not include Zend or PHP headers'];
                }
            }
        }
    }

    if ($binding) {
        $simple = [
            ['/(?<![A-Za-z0-9_])zend_try(?![A-Za-z0-9_])/', 'zend_try is not allowed in the binding'],
            ['/(?<![A-Za-z0-9_])ZEND_ASSERT\s*\(/', 'ZEND_ASSERT( is not allowed in the binding'],
            ['/(?<![A-Za-z0-9_])zend_error\s*\(\s*(?:E_WARNING|E_NOTICE|E_DEPRECATED)(?![A-Za-z0-9_])/', 'zend_error with E_WARNING, E_NOTICE or E_DEPRECATED is not allowed; throw instead'],
            ['/(?<![A-Za-z0-9_])zend_object_handlers\s+\**\s*\w+\s*(?:\[[^\]]*\])?\s*=\s*\{/', 'zend_object_handlers must be copied from the standard handlers, not brace-initialised'],
            ['/\(\s*zend_object_handlers\s*\)\s*\{/', 'zend_object_handlers must be copied from the standard handlers, not brace-initialised'],
        ];
        foreach ($simple as [$re, $msg]) {
            if (preg_match_all($re, $code, $m, PREG_OFFSET_CAPTURE) > 0) {
                foreach ($m[0] as [, $off]) {
                    $out[] = [bans_line($code, (int) $off), $msg];
                }
            }
        }
        if (preg_match_all('/(?<![A-Za-z0-9_])pemalloc\s*\(/', $code, $m, PREG_OFFSET_CAPTURE) > 0) {
            foreach ($m[0] as [$tok, $off]) {
                $args = bans_args($code, (int) $off + strlen((string) $tok) - 1);
                if (isset($args[1]) && preg_match('/^\(*\s*(?:1|true)\s*\)*$/i', $args[1]) === 1) {
                    $out[] = [bans_line($code, (int) $off), 'persistent pemalloc is not allowed in the binding'];
                }
            }
        }
        if (preg_match_all('/(?<![A-Za-z0-9_])(\w*free_obj)\s*\(/', $code, $m, PREG_OFFSET_CAPTURE) > 0) {
            foreach ($m[0] as $k => [$tok, $off]) {
                $open = (int) $off + strlen((string) $tok) - 1;
                $close = bans_match($code, $open);
                if ($close < 0) {
                    continue;
                }
                $j = $close + 1;
                while ($j < strlen($code) && strpos(" \t\r\n\f\v", $code[$j]) !== false) {
                    $j++;
                }
                if (!isset($code[$j]) || $code[$j] !== '{') {
                    continue;
                }
                $end = bans_match($code, $j);
                if ($end < 0) {
                    continue;
                }
                $body = substr($code, $j, $end - $j);
                if (preg_match_all('/(?<![A-Za-z0-9_])GC_REFCOUNT\s*\(/', $body, $mm, PREG_OFFSET_CAPTURE) > 0) {
                    foreach ($mm[0] as [, $o2]) {
                        $out[] = [bans_line($code, $j + (int) $o2), 'GC_REFCOUNT( inside ' . $m[1][$k][0] . ' (a free_obj handler); use the object lifecycle macros'];
                    }
                }
            }
        }
        if (preg_match_all('/(?<![A-Za-z0-9_])ZVAL_COPY\s*\(\s*result\s*,\s*op1\s*\)/', $code, $m, PREG_OFFSET_CAPTURE) > 0) {
            $lines = explode("\n", $code);
            foreach ($m[0] as [, $off]) {
                $ln = bans_line($code, (int) $off);
                $guard = '/\bif\s*\(\s*result\s*!=\s*op1\s*\)/';
                $ok = preg_match($guard, $lines[$ln - 1]) === 1;
                for ($k = $ln - 2; !$ok && $k >= 0; $k--) {
                    if (trim($lines[$k]) === '') {
                        continue;
                    }
                    $ok = preg_match($guard, $lines[$k]) === 1;
                    break;
                }
                if (!$ok) {
                    $out[] = [$ln, 'ZVAL_COPY(result, op1) needs an "if (result != op1)" guard on the same or the previous line'];
                }
            }
        }
        if (preg_match_all('/(?<![A-Za-z0-9_])GC_ADDREF\s*\(/', $code, $m, PREG_OFFSET_CAPTURE) > 0) {
            foreach ($m[0] as [$tok, $off]) {
                $args = bans_args($code, (int) $off + strlen((string) $tok) - 1);
                $arg = $args[0] ?? '';
                $ident = bans_last_ident($arg);
                $arr = preg_match('/^(?:Z_ARR|Z_ARRVAL)(?:_P)?\s*\(/', ltrim($arg, '&* ('))  === 1
                    || preg_match('/(?<!g)ht$|arr$|array$/i', $ident) === 1;
                if ($arr) {
                    $out[] = [bans_line($code, (int) $off), 'GC_ADDREF( on a zend_array pointer; arrays are copied or separated, never shared by hand'];
                }
            }
        }
    }

    if ($inSrc && !$engineOk) {
        $internals = [
            ['/(?<![A-Za-z0-9_])EX\s*\(/', 'EX('],
            ['/(?<![A-Za-z0-9_])EX_VAR\s*\(/', 'EX_VAR('],
            ['/(?<![A-Za-z0-9_])EG\s*\(\s*current_execute_data\s*\)/', 'EG(current_execute_data)'],
            ['/->\s*opline(?![A-Za-z0-9_])/', '->opline'],
            ['/(?<![A-Za-z0-9_])zend_get_user_opcode_handler(?![A-Za-z0-9_])/', 'zend_get_user_opcode_handler'],
            ['/(?<![A-Za-z0-9_])ZEND_USER_CODE\s*\(/', 'ZEND_USER_CODE('],
        ];
        foreach ($internals as [$re, $what]) {
            if (preg_match_all($re, $code, $m, PREG_OFFSET_CAPTURE) > 0) {
                foreach ($m[0] as [, $off]) {
                    $out[] = [bans_line($code, (int) $off), "engine internal $what is only allowed in src/php/php_elide.c"];
                }
            }
        }
    }

    // Reviewed exceptions.
    $raw = explode("\n", $text);
    $kept = [];
    foreach ($out as [$ln, $msg]) {
        if (preg_match('~/\*\s*ban-allow:\s*\S.*?\*/~', $raw[$ln - 1] ?? '') === 1) {
            continue;
        }
        $kept[] = [$ln, $msg];
    }
    usort($kept, static fn(array $x, array $y): int => $x[0] <=> $y[0]);
    return $kept;
}

/** @return list<array{0:int,1:string}> */
function bans_check_phpt(string $text): array
{
    $out = [];
    foreach (explode("\n", $text) as $i => $raw) {
        $l = rtrim($raw, "\r");
        if (preg_match('~/\*\s*ban-allow:\s*\S.*?\*/~', $l) === 1) {
            continue;
        }
        $n = $i + 1;
        if (preg_match('/^--XLEAK--\s*$/', $l) === 1) {
            $out[] = [$n, '--XLEAK-- sections are not allowed'];
        }
        if (preg_match('/report_memleaks[\'"]?\s*[=,]\s*[\'"]?\s*(?:0|off|false|no)\b/i', $l) === 1) {
            $out[] = [$n, 'report_memleaks must stay enabled'];
        }
        $ok = static fn(string $v): bool => in_array(strtoupper(trim($v, " \t'\"")), ['E_ALL', '-1', '32767'], true);
        if (preg_match('/^\s*error_reporting\s*=\s*(.*)$/', $l, $m) === 1 && !$ok($m[1])) {
            $out[] = [$n, 'error_reporting must not be lowered'];
        }
        if (preg_match_all('/\berror_reporting\s*\(\s*([^)]*)\)/', $l, $mm) > 0) {
            foreach ($mm[1] as $arg) {
                if (trim($arg) !== '' && !$ok($arg)) {
                    $out[] = [$n, 'error_reporting must not be lowered'];
                }
            }
        }
        if (preg_match('/ini_set\s*\(\s*[\'"]error_reporting[\'"]\s*,\s*([^)]*)\)/', $l, $m) === 1 && !$ok($m[1])) {
            $out[] = [$n, 'error_reporting must not be lowered'];
        }
    }
    return $out;
}

/** Decide which checker applies to a repository path; null when none. */
function bans_check_file(string $path, string $text): ?array
{
    if (str_starts_with($path, 'tools/analysis/fixtures/') || str_starts_with($path, 'legacy/')
        || preg_match('~(^|/)third_party/~', $path) === 1) {
        return null;
    }
    $ext = strtolower(pathinfo($path, PATHINFO_EXTENSION));
    if (str_starts_with($path, 'src/') && in_array($ext, BANS_C_EXT, true)) {
        return bans_check_c($path, $text);
    }
    if (str_starts_with($path, 'tests/') && ($ext === 'phpt' || $ext === 'inc')) {
        return bans_check_phpt($text);
    }
    return null;
}

/** @return list<string> repo-relative files */
function bans_files(string $root, array $only): array
{
    $list = [];
    $viaGit = false;
    if (file_exists($root . '/.git')) {
        $one = bans_git($root, ['ls-files', '-z']);
        $two = bans_git($root, ['ls-files', '-z', '--others', '--exclude-standard']);
        if ($one !== null && $two !== null) {
            $viaGit = true;
            foreach (explode("\0", $one . "\0" . $two) as $p) {
                if ($p !== '') {
                    $list[$p] = true;
                }
            }
        }
    }
    if (!$viaGit) {
        $it = new RecursiveIteratorIterator(new RecursiveCallbackFilterIterator(
            new RecursiveDirectoryIterator($root, FilesystemIterator::SKIP_DOTS),
            static fn(SplFileInfo $f): bool => $f->getFilename() !== '.git' && $f->getFilename() !== 'out',
        ));
        $plen = strlen($root) + 1;
        foreach ($it as $f) {
            if ($f->isFile()) {
                $list[str_replace('\\', '/', substr($f->getPathname(), $plen))] = true;
            }
        }
    }
    $out = [];
    foreach (array_keys($list) as $p) {
        $p = (string) $p;
        if (!is_file($root . '/' . $p)) {
            continue;
        }
        if ($only !== []) {
            $hit = false;
            foreach ($only as $o) {
                if ($p === $o || str_starts_with($p, rtrim($o, '/') . '/')) {
                    $hit = true;
                }
            }
            if (!$hit) {
                continue;
            }
        }
        $out[] = $p;
    }
    sort($out, SORT_STRING);
    return $out;
}

function bans_git(string $root, array $args): ?string
{
    $out = tempnam(sys_get_temp_dir(), 'cbo');
    $err = tempnam(sys_get_temp_dir(), 'cbe');
    if ($out === false || $err === false) {
        return null;
    }
    $pipes = [];
    $proc = @proc_open(array_merge(['git', '-C', $root], $args), [0 => ['pipe', 'r'], 1 => ['file', $out, 'w'], 2 => ['file', $err, 'w']], $pipes);
    $res = null;
    if (is_resource($proc)) {
        fclose($pipes[0]);
        if (proc_close($proc) === 0) {
            $res = (string) file_get_contents($out);
        }
    }
    @unlink($out);
    @unlink($err);
    return $res;
}

/** @param list<string> $argv */
function bans_main(array $argv): int
{
    $root = null;
    $only = [];
    $n = count($argv);
    for ($i = 1; $i < $n; $i++) {
        $a = $argv[$i];
        if ($a === '--self-test') {
            return bans_self_test();
        }
        if ($a === '--root') {
            $root = $argv[++$i] ?? null;
        } elseif (str_starts_with($a, '--root=')) {
            $root = substr($a, 7);
        } elseif (str_starts_with($a, '--')) {
            fwrite(STDERR, "check_bans.php: unknown option $a\n");
            return 2;
        } else {
            $only[] = trim(str_replace('\\', '/', $a), '/');
        }
    }
    $root = rtrim(str_replace('\\', '/', (string) ($root ?? dirname(__DIR__, 2))), '/');
    if (!is_dir($root)) {
        fwrite(STDERR, "check_bans.php: root not found: $root\n");
        return 2;
    }
    $bad = 0;
    $seen = 0;
    foreach (bans_files($root, $only) as $p) {
        $text = (string) file_get_contents($root . '/' . $p);
        if (str_contains(substr($text, 0, 8192), "\0")) {
            continue;
        }
        $res = bans_check_file($p, $text);
        if ($res === null) {
            continue;
        }
        $seen++;
        foreach ($res as [$line, $msg]) {
            $bad++;
            echo "$p:$line: [bans] $msg\n";
        }
    }
    if ($bad > 0) {
        fwrite(STDERR, "check_bans.php: $bad finding(s)\n");
        return 1;
    }
    fwrite(STDERR, "check_bans.php: $seen file(s) checked, clean\n");
    return 0;
}

function bans_self_test(): int
{
    $total = 0;
    $failed = 0;
    // expect: true = clean, string = a message fragment that must be reported
    $t = static function (string $label, string $path, string $text, bool|string $expect) use (&$total, &$failed): void {
        $total++;
        $res = bans_check_file($path, $text) ?? [];
        if ($expect === true) {
            $ok = $res === [];
        } else {
            $ok = false;
            foreach ($res as [, $msg]) {
                if (str_contains($msg, (string) $expect)) {
                    $ok = true;
                }
            }
        }
        if (!$ok) {
            $failed++;
            echo "FAIL $label (got " . ($res === [] ? 'nothing' : $res[0][1]) . ")\n";
        }
    };

    $core = 'src/core/nd_x.c';
    foreach (['malloc', 'calloc', 'realloc', 'free', 'aligned_alloc', 'posix_memalign', '_aligned_malloc', 'alloca', '_alloca', 'emalloc', 'efree', 'pemalloc'] as $fn) {
        $t("core: $fn call", $core, "void f(void) {\n  x = $fn (1);\n}\n", $fn . '(');
    }
    $t('core: nd_free is a different word', $core, "void f(void) { nd_free(p); my_malloc(1); xfree(p); }\n", true);
    $t('core: mention in a comment', $core, "/* never call malloc(n) here */\n// free(p)\nint x;\n", true);
    $t('core: mention in a string', $core, "const char *s = \"free(p) and malloc(1)\";\n", true);
    $t('core: mention in a char-heavy line', $core, "char c = '\"'; int y = 1; /* free(p) */\n", true);
    $t('core: comment-like text in a string does not hide a call', $core, "const char *s = \"/*\"; void f(void){ free(p); } const char *t = \"*/\";\n", 'free(');
    $t('core: exempt nd_mem.c', 'src/core/nd_mem.c', "void f(void){ free(p); }\n", true);
    $t('core: exempt nd_platform.c', 'src/core/nd_platform.c', "void f(void){ p = malloc(1); }\n", true);
    $t('kernels: raw alloc', 'src/kernels/x86_64/k.c', "void f(void){ free(p); }\n", 'free(');
    $t('generated: raw alloc', 'src/generated/g.c', "void f(void){ p = malloc(3); }\n", 'malloc(');
    $t('core: opt-out marker', $core, "void f(void){ free(p); /* ban-allow: platform shim reviewed */ }\n", true);
    $t('core: opt-out without reason', $core, "void f(void){ free(p); /* ban-allow: */ }\n", 'free(');
    $t('core: opt-out on another line', $core, "/* ban-allow: x */\nvoid f(void){\n free(p);\n}\n", 'free(');
    $t('core: zend include', $core, "#include \"zend.h\"\n", 'Zend or PHP headers');
    $t('core: php include', $core, "# include <php.h>\n", 'Zend or PHP headers');
    $t('core: php_ header include', $core, "#include \"php_numpower.h\"\n", 'Zend or PHP headers');
    $t('core: Zend directory include', $core, "#include <Zend/zend_API.h>\n", 'Zend or PHP headers');
    $t('core: ext directory include', $core, "#include <ext/standard/info.h>\n", 'Zend or PHP headers');
    $t('core: plain include is fine', $core, "#include <stdint.h>\n#include \"nd_common.h\"\n", true);
    $t('core: include in a comment', $core, "/* #include \"zend.h\" */\n", true);
    $t('tests are not core', 'tests/c/test_x.c', "int main(void){ free(p); }\n", true);
    $t('analysis fixtures are skipped', 'tools/analysis/fixtures/x.c', "int main(void){ free(p); }\n", true);

    $b = 'src/php/numpower.c';
    $t('binding: zend_try', $b, "void f(void){ zend_try { a(); } zend_catch { } zend_end_try(); }\n", 'zend_try');
    $t('binding: zend_try as a part of a longer name', $b, "void zend_try_thing(void);\n", true);
    $t('binding: persistent pemalloc 1', $b, "p = pemalloc(n, 1);\n", 'persistent pemalloc');
    $t('binding: persistent pemalloc true', $b, "p = pemalloc(sizeof(x), true);\n", 'persistent pemalloc');
    $t('binding: persistent pemalloc over two lines', $b, "p = pemalloc(\n  n,\n  1);\n", 'persistent pemalloc');
    $t('binding: persistent pemalloc with nested call', $b, "p = pemalloc(f(a, b), 1);\n", 'persistent pemalloc');
    $t('binding: non-persistent pemalloc', $b, "p = pemalloc(n, 0);\n", true);
    $t('binding: GC_REFCOUNT in free_obj', $b, "static void nd_free_obj(zend_object *o)\n{\n    if (GC_REFCOUNT(o) > 1) { return; }\n}\n", 'GC_REFCOUNT');
    $t('binding: GC_REFCOUNT in other function', $b, "static void other(zend_object *o)\n{\n    int r = GC_REFCOUNT(o);\n}\n", true);
    $t('binding: free_obj prototype and call', $b, "static void nd_free_obj(zend_object *o);\nvoid g(void){ nd_free_obj(o); int r = GC_REFCOUNT(o); }\n", true);
    $t('binding: brace-initialised handlers', $b, "static const zend_object_handlers h = { 0 };\n", 'brace-initialised');
    $t('binding: brace-initialised handlers array', $b, "zend_object_handlers hs[2] = {\n};\n", 'brace-initialised');
    $t('binding: handlers compound literal', $b, "x = (zend_object_handlers){ 0 };\n", 'brace-initialised');
    $t('binding: handlers copied', $b, "static zend_object_handlers h;\nmemcpy(&h, &std_object_handlers, sizeof(h));\n", true);
    $t('binding: ZVAL_COPY unguarded', $b, "ZVAL_COPY(result, op1);\n", 'ZVAL_COPY');
    $t('binding: ZVAL_COPY guarded on the same line', $b, "if (result != op1) ZVAL_COPY(result, op1);\n", true);
    $t('binding: ZVAL_COPY guarded on the previous line', $b, "if (result != op1)\n    ZVAL_COPY(result, op1);\n", true);
    $t('binding: ZVAL_COPY guard two lines up with a blank between', $b, "if (result != op1)\n\n    ZVAL_COPY(result, op1);\n", true);
    $t('binding: ZVAL_COPY guarded by something else', $b, "if (a != b)\n    ZVAL_COPY(result, op1);\n", 'ZVAL_COPY');
    $t('binding: ZVAL_COPY with other operands', $b, "ZVAL_COPY(dst, src);\n", true);
    $t('binding: ZEND_ASSERT', $b, "ZEND_ASSERT(x);\n", 'ZEND_ASSERT');
    $t('binding: ZEND_ASSERT_EXPR is another macro', $b, "ZEND_ASSERT_X(x);\n", true);
    foreach (['E_WARNING', 'E_NOTICE', 'E_DEPRECATED'] as $lvl) {
        $t("binding: zend_error $lvl", $b, "zend_error($lvl, \"x\");\n", 'zend_error');
    }
    $t('binding: zend_error E_ERROR is not covered', $b, "zend_error(E_ERROR, \"x\");\n", true);
    $t('binding: zend_error warning in a string', $b, "const char *s = \"zend_error(E_WARNING\";\n", true);
    foreach (['ht', 'arr', 'array', 'obj->ht', 'my_array', 'tmpArr', '&this->ht', 'Z_ARRVAL_P(zv)', 'Z_ARR(z)'] as $arg) {
        $t("binding: GC_ADDREF($arg)", $b, "GC_ADDREF($arg);\n", 'GC_ADDREF');
    }
    foreach (['obj', 'right', 'height', 'Z_OBJ_P(zv)', '&obj->std', 'str'] as $arg) {
        $t("binding: GC_ADDREF($arg) is fine", $b, "GC_ADDREF($arg);\n", true);
    }
    $t('binding rules do not apply outside src/php', 'src/misc/k.c', "p = pemalloc(n, 1);\n", true);

    foreach (['EX(opline)', 'EX_VAR(x)', 'EG(current_execute_data)', 'EG( current_execute_data )', 'p->opline', 'zend_get_user_opcode_handler(1)', 'ZEND_USER_CODE(x)'] as $e) {
        $t("engine: $e in binding", $b, "x = $e;\n", 'engine internal');
        $t("engine: $e in core", $core, "x = $e;\n", 'engine internal');
        $t("engine: $e allowed in php_elide.c", 'src/php/php_elide.c', "x = $e;\n", true);
        $t("engine: $e allowed in the spike", 'src/php/spike/s.c', "x = $e;\n", true);
    }
    $t('engine: names that only contain EX', $b, "int NEX(1); int FLEX(2); x = EXIT(3); y = a.opline;\n", true);
    $t('engine: reviewed opt-out', $b, "x = EX(opline); /* ban-allow: documented in the spec */\n", true);

    $hdr = "--TEST--\nx\n--DESCRIPTION--\nSPDX-License-Identifier: MIT\n";
    $p = 'tests/phpt/a.phpt';
    $t('phpt: clean', $p, $hdr . "--FILE--\n<?php\n--EXPECT--\nint(0)\n", true);
    $t('phpt: XLEAK', $p, $hdr . "--XLEAK--\nbug\n", 'XLEAK');
    $t('phpt: report_memleaks=0', $p, $hdr . "--INI--\nreport_memleaks=0\n", 'report_memleaks');
    $t('phpt: report_memleaks = Off', $p, $hdr . "--INI--\nreport_memleaks = Off\n", 'report_memleaks');
    $t('phpt: ini_set report_memleaks', $p, $hdr . "--FILE--\n<?php ini_set('report_memleaks', 0);\n", 'report_memleaks');
    $t('phpt: report_memleaks=1', $p, $hdr . "--INI--\nreport_memleaks=1\n", true);
    $t('phpt: lowered error_reporting INI', $p, $hdr . "--INI--\nerror_reporting=E_ALL & ~E_NOTICE\n", 'error_reporting');
    $t('phpt: error_reporting(0)', $p, $hdr . "--FILE--\n<?php error_reporting(0);\n", 'error_reporting');
    $t('phpt: ini_set error_reporting', $p, $hdr . "--FILE--\n<?php ini_set('error_reporting', E_ERROR);\n", 'error_reporting');
    $t('phpt: error_reporting(E_ALL)', $p, $hdr . "--FILE--\n<?php error_reporting(E_ALL);\n", true);
    $t('phpt: opt-out', $p, $hdr . "--FILE--\n<?php error_reporting(0); /* ban-allow: tests the silence operator */\n", true);
    $t('phpt include file', 'tests/phpt/inc/h.inc', "<?php error_reporting(0);\n", 'error_reporting');
    $t('other files are ignored', 'docs/a.md', "free(p) report_memleaks=0\n", true);

    echo "check_bans self-test: " . ($total - $failed) . " passed, $failed failed\n";
    return $failed === 0 ? 0 : 1;
}

exit(bans_main($argv));
