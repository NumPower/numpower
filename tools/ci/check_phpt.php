<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/binding.md#leak-checks
 * References: PHP run-tests.php phpt format documentation (section names and meaning)
 *
 * Structure and hygiene check for phpt files.
 *
 *   php tools/ci/check_phpt.php [<dir|file>...] [--root <dir>]
 *   php tools/ci/check_phpt.php --self-test
 *
 * Every phpt must
 *   - start with --TEST-- and carry the file header inside --DESCRIPTION--;
 *   - contain no banned item (report_memleaks=0, an XLEAK section, a lowered error_reporting);
 *   - end its --FILE-- section with gc_collect_cycles(); followed by the live-object epilogue
 *     (before an optional closing tag);
 *   - have an --EXPECT-- or --EXPECTF-- section that ends with int(0).
 *
 * A test that must end in an uncaught fatal error is not allowed in P1; report it instead.
 * Exit status: 0 clean, 1 findings, 2 usage error.
 */

declare(strict_types=1);

/**
 * Epilogue form. When true every test ends with the plain live-object dump; when false the dump is
 * guarded by function_exists(). NumPower\Debug\liveObjects() exists in every build of the extension
 * (docs/spec/binding.md#leak-checks), release builds included, so the plain form is the one required.
 */
const NP_LIVEOBJECTS_ALWAYS = true;

if (PHP_VERSION_ID < 80300) {
    fwrite(STDERR, "check_phpt.php needs PHP 8.3 or newer\n");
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

/** @return string the exact epilogue line for the chosen form */
function phpt_epilogue(bool $always): string
{
    return $always
        ? 'var_dump(\NumPower\Debug\liveObjects());'
        : 'var_dump(\function_exists(\'NumPower\Debug\liveObjects\') ? \NumPower\Debug\liveObjects() : 0);';
}

/**
 * Split a phpt into sections.
 *
 * @return list<array{name:string,line:int,lines:list<string>,first:int}> line is the 1-based line of the
 *         section marker, first the 1-based line of the first body line
 */
function phpt_sections(string $text): array
{
    $out = [];
    $cur = null;
    foreach (explode("\n", $text) as $i => $raw) {
        $l = rtrim($raw, "\r");
        if (preg_match('/^--([A-Z_]+)--\s*$/', $l, $m) === 1) {
            if ($cur !== null) {
                $out[] = $cur;
            }
            $cur = ['name' => $m[1], 'line' => $i + 1, 'lines' => [], 'first' => $i + 2];
            continue;
        }
        if ($cur !== null) {
            $cur['lines'][] = $l;
        }
    }
    if ($cur !== null) {
        $out[] = $cur;
    }
    return $out;
}

/** True when the line carries the reviewer opt-out marker. */
function phpt_opted_out(string $line): bool
{
    return preg_match('~/\*\s*ban-allow:\s*\S.*?\*/~', $line) === 1;
}

/** error_reporting values that do not lower the reporting level. */
function phpt_level_ok(string $v): bool
{
    $v = trim($v, " \t'\"");
    return in_array(strtoupper($v), ['E_ALL', '-1', '32767'], true);
}

/**
 * Check one phpt text.
 *
 * @return list<array{0:int,1:string}> line (0 when not tied to a line) and message
 */
function phpt_check_text(string $text, bool $always): array
{
    $out = [];
    $adapted = preg_match('~Adapted from ' . 'php-src\s+\S+@[0-9a-f]{7,40}\b~', $text) === 1;
    $secs = phpt_sections($text);
    if ($secs === []) {
        return [[0, 'no sections found; not a phpt file']];
    }
    if ($secs[0]['name'] !== 'TEST') {
        $out[] = [$secs[0]['line'], '--TEST-- must be the first section'];
    }
    $byName = [];
    foreach ($secs as $s) {
        $byName[$s['name']][] = $s;
    }

    // Header inside --DESCRIPTION--.
    if (!isset($byName['DESCRIPTION'])) {
        $out[] = [0, 'missing --DESCRIPTION-- section that carries the file header'];
    } else {
        $desc = $byName['DESCRIPTION'][0];
        $found = [];
        foreach ($desc['lines'] as $i => $l) {
            foreach (['SPDX-License-Identifier', 'SPDX-FileCopyrightText', 'Provenance'] as $tag) {
                if (!isset($found[$tag]) && preg_match('/(?<![A-Za-z0-9_-])' . $tag . ':[ \t]*(\S.*)$/', $l, $m) === 1) {
                    $found[$tag] = [trim($m[1]), $desc['first'] + $i];
                }
            }
        }
        $want = $adapted ? 'MIT AND BSD-3-Clause' : 'MIT';
        foreach (['SPDX-License-Identifier', 'SPDX-FileCopyrightText', 'Provenance'] as $tag) {
            if (!isset($found[$tag])) {
                $out[] = [$desc['line'], "header line '$tag' missing inside --DESCRIPTION--"];
            }
        }
        if (isset($found['SPDX-License-Identifier'])) {
            $got = (string) preg_replace('/\s+/', ' ', $found['SPDX-License-Identifier'][0]);
            if ($got !== $want) {
                $out[] = [$found['SPDX-License-Identifier'][1], "SPDX-License-Identifier is '$got', expected '$want'"];
            }
        }
    }

    // Banned items.
    if (isset($byName['XLEAK'])) {
        $out[] = [$byName['XLEAK'][0]['line'], '--XLEAK-- sections are not allowed'];
    }
    foreach (explode("\n", $text) as $i => $raw) {
        $l = rtrim($raw, "\r");
        if (phpt_opted_out($l)) {
            continue;
        }
        $n = $i + 1;
        if (preg_match('/report_memleaks[\'"]?\s*[=,]\s*[\'"]?\s*(?:0|off|false|no)\b/i', $l) === 1) {
            $out[] = [$n, 'report_memleaks must stay enabled'];
        }
        if (preg_match('/^\s*error_reporting\s*=\s*(.*)$/', $l, $m) === 1 && !phpt_level_ok($m[1])) {
            $out[] = [$n, 'error_reporting must not be lowered'];
        }
        if (preg_match_all('/\berror_reporting\s*\(\s*([^)]*)\)/', $l, $mm) > 0) {
            foreach ($mm[1] as $arg) {
                if (trim($arg) !== '' && !phpt_level_ok($arg)) {
                    $out[] = [$n, 'error_reporting must not be lowered'];
                }
            }
        }
        if (preg_match('/ini_set\s*\(\s*[\'"]error_reporting[\'"]\s*,\s*([^)]*)\)/', $l, $m) === 1 && !phpt_level_ok($m[1])) {
            $out[] = [$n, 'error_reporting must not be lowered'];
        }
    }

    // --FILE-- tail.
    if (!isset($byName['FILE'])) {
        $out[] = [0, 'missing --FILE-- section'];
    } else {
        $f = $byName['FILE'][0];
        $rows = [];
        foreach ($f['lines'] as $i => $l) {
            if (trim($l) !== '') {
                $rows[] = [$f['first'] + $i, trim($l)];
            }
        }
        if ($rows !== [] && end($rows)[1] === '?>') {
            array_pop($rows);
        }
        $epi = phpt_epilogue($always);
        $n = count($rows);
        if ($n < 2 || $rows[$n - 1][1] !== $epi) {
            $out[] = [$n > 0 ? $rows[$n - 1][0] : $f['line'], 'last statement of --FILE-- must be ' . $epi];
        }
        if ($n < 2 || $rows[$n - 2][1] !== 'gc_collect_cycles();') {
            $out[] = [$n > 1 ? $rows[$n - 2][0] : $f['line'], 'the statement before the epilogue must be gc_collect_cycles();'];
        }
    }

    // Expectation.
    $exp = $byName['EXPECT'][0] ?? ($byName['EXPECTF'][0] ?? null);
    if ($exp === null) {
        $out[] = [0, 'needs an --EXPECT-- or --EXPECTF-- section'];
    } else {
        $last = null;
        foreach ($exp['lines'] as $l) {
            if (trim($l) !== '') {
                $last = trim($l);
            }
        }
        if ($last !== 'int(0)') {
            $out[] = [$exp['line'], 'the expected output must end with int(0)'];
        }
    }
    return $out;
}

/** @return list<string> */
function phpt_collect(string $path): array
{
    if (is_file($path)) {
        return [$path];
    }
    if (!is_dir($path)) {
        throw new InvalidArgumentException("not found: $path");
    }
    $out = [];
    $it = new RecursiveIteratorIterator(new RecursiveDirectoryIterator($path, FilesystemIterator::SKIP_DOTS));
    foreach ($it as $f) {
        if ($f->isFile() && str_ends_with($f->getFilename(), '.phpt')) {
            $out[] = str_replace('\\', '/', $f->getPathname());
        }
    }
    sort($out, SORT_STRING);
    return $out;
}

/** @param list<string> $argv */
function phpt_main(array $argv): int
{
    $paths = [];
    $root = null;
    $n = count($argv);
    for ($i = 1; $i < $n; $i++) {
        $a = $argv[$i];
        if ($a === '--self-test') {
            return phpt_self_test();
        }
        if ($a === '--root') {
            $root = $argv[++$i] ?? null;
        } elseif (str_starts_with($a, '--root=')) {
            $root = substr($a, 7);
        } elseif (str_starts_with($a, '--')) {
            fwrite(STDERR, "check_phpt.php: unknown option $a\n");
            return 2;
        } else {
            $paths[] = $a;
        }
    }
    $root = rtrim(str_replace('\\', '/', $root ?? dirname(__DIR__, 2)), '/');
    if ($paths === []) {
        $paths[] = $root . '/tests/phpt';
    }
    $bad = 0;
    $count = 0;
    foreach ($paths as $p) {
        try {
            $files = phpt_collect($p);
        } catch (InvalidArgumentException $e) {
            fwrite(STDERR, 'check_phpt.php: ' . $e->getMessage() . "\n");
            return 2;
        }
        foreach ($files as $f) {
            $count++;
            $text = (string) file_get_contents($f);
            $norm = str_replace('\\', '/', $f);
            $rel = str_starts_with($norm, $root . '/') ? substr($norm, strlen($root) + 1) : $norm;
            foreach (phpt_check_text($text, NP_LIVEOBJECTS_ALWAYS) as [$line, $msg]) {
                $bad++;
                echo $rel . ($line > 0 ? ':' . $line : '') . ': [phpt] ' . $msg . "\n";
            }
        }
    }
    if ($bad > 0) {
        fwrite(STDERR, "check_phpt.php: $bad finding(s) in $count file(s)\n");
        return 1;
    }
    fwrite(STDERR, "check_phpt.php: $count file(s) clean\n");
    return 0;
}

function phpt_self_test(): int
{
    $hdr = "SPDX-License-Identifier: MIT\nSPDX-FileCopyrightText: 2026 The NumPower contributors\nProvenance: original        Spec: none\nReferences: none\n";
    $good = static function (string $file = "echo 1;\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n", string $expect = "int(1)\nint(0)\n", string $desc = '', string $extra = '') use ($hdr): string {
        return "--TEST--\nsample\n--DESCRIPTION--\n" . ($desc === '' ? $hdr : $desc) . $extra . "--FILE--\n<?php\n$file--EXPECT--\n$expect";
    };
    $failed = 0;
    $total = 0;
    $check = static function (string $label, string $text, bool $always, bool $mustPass, ?string $needle = null) use (&$failed, &$total): void {
        $total++;
        $res = phpt_check_text($text, $always);
        $ok = $mustPass ? $res === [] : $res !== [];
        if ($ok && !$mustPass && $needle !== null) {
            $ok = false;
            foreach ($res as [, $msg]) {
                if (str_contains($msg, $needle)) {
                    $ok = true;
                }
            }
        }
        if (!$ok) {
            $failed++;
            echo "FAIL $label" . ($res !== [] ? ' (got: ' . $res[0][1] . ')' : ' (no findings)') . "\n";
        }
    };

    $check('clean test, always form', $good(), true, true);
    $check('clean test with closing tag', $good("echo 1;\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n?>\n"), true, true);
    $check('clean test with blank lines before the closing tag', $good("echo 1;\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n\n?>\n\n"), true, true);
    $guarded = "echo 1;\ngc_collect_cycles();\nvar_dump(\\function_exists('NumPower\\Debug\\liveObjects') ? \\NumPower\\Debug\\liveObjects() : 0);\n";
    $check('clean test, guarded form', $good($guarded), false, true);
    $check('guarded form is rejected when the variable says always', $good($guarded), true, false, 'last statement');
    $check('plain form is rejected when the variable says guarded', $good(), false, false, 'last statement');
    $check('EXPECTF is accepted', str_replace('--EXPECT--', '--EXPECTF--', $good()), true, true);
    $check('BSD header with adapted marker', $good("// Adapted from " . "php-src Zend/zend_foo.c@0123456789abcdef0123456789abcdef01234567, BSD-3-Clause\necho 1;\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n", "int(1)\nint(0)\n", str_replace('MIT', 'MIT AND BSD-3-Clause', $hdr)), true, true);

    $check('TEST not first', "--DESCRIPTION--\n$hdr--TEST--\nx\n--FILE--\n<?php\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n--EXPECT--\nint(0)\n", true, false, '--TEST-- must be the first');
    $check('no DESCRIPTION', "--TEST--\nx\n--FILE--\n<?php\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n--EXPECT--\nint(0)\n", true, false, '--DESCRIPTION--');
    $check('header lacks provenance', $good("echo 1;\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n", "int(0)\n", "SPDX-License-Identifier: MIT\nSPDX-FileCopyrightText: x\n"), true, false, 'Provenance');
    $check('header lacks license', $good("echo 1;\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n", "int(0)\n", "SPDX-FileCopyrightText: x\nProvenance: original\n"), true, false, 'SPDX-License-Identifier');
    $check('wrong license', $good("echo 1;\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n", "int(0)\n", str_replace('MIT', 'GPL-2.0', $hdr)), true, false, 'expected');  // provenance-allow: self-test fixture, foreign license text on purpose
    $check('adapted marker needs BSD license', $good("// Adapted from " . "php-src a/b.c@0123456789abcdef, BSD-3-Clause\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n"), true, false, 'expected');
    $check('XLEAK section', $good("echo 1;\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n", "int(0)\n", '', '') . "--XLEAK--\nbug\n", true, false, 'XLEAK');
    $check('report_memleaks=0 in INI', "--TEST--\nx\n--DESCRIPTION--\n$hdr--INI--\nreport_memleaks=0\n--FILE--\n<?php\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n--EXPECT--\nint(0)\n", true, false, 'report_memleaks');
    $check('report_memleaks off via ini_set', $good("ini_set('report_memleaks', 0);\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n"), true, false, 'report_memleaks');
    $check('report_memleaks=1 is fine', "--TEST--\nx\n--DESCRIPTION--\n$hdr--INI--\nreport_memleaks=1\n--FILE--\n<?php\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n--EXPECT--\nint(0)\n", true, true);
    $check('lowered error_reporting in INI', "--TEST--\nx\n--DESCRIPTION--\n$hdr--INI--\nerror_reporting=E_ALL & ~E_NOTICE\n--FILE--\n<?php\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n--EXPECT--\nint(0)\n", true, false, 'error_reporting');
    $check('error_reporting=E_ALL is fine', "--TEST--\nx\n--DESCRIPTION--\n$hdr--INI--\nerror_reporting=E_ALL\n--FILE--\n<?php\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n--EXPECT--\nint(0)\n", true, true);
    $check('error_reporting(0) call', $good("error_reporting(0);\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n"), true, false, 'error_reporting');
    $check('error_reporting(E_ALL & ~E_DEPRECATED) call', $good("error_reporting(E_ALL & ~E_DEPRECATED);\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n"), true, false, 'error_reporting');
    $check('ini_set lowering error_reporting', $good("ini_set('error_reporting', '0');\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n"), true, false, 'error_reporting');
    $check('error_reporting(E_ALL) call is fine', $good("error_reporting(E_ALL);\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n"), true, true);
    $check('error_reporting() getter is fine', $good("\$old = error_reporting();\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n"), true, true);
    $check('opt-out marker', $good("error_reporting(0); /* ban-allow: legacy warning under test */\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n"), true, true);
    $check('opt-out without a reason does not count', $good("error_reporting(0); /* ban-allow: */\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n"), true, false, 'error_reporting');

    $check('no gc_collect_cycles', $good("echo 1;\nvar_dump(\\NumPower\\Debug\\liveObjects());\n"), true, false, 'gc_collect_cycles');
    $check('wrong order', $good("echo 1;\nvar_dump(\\NumPower\\Debug\\liveObjects());\ngc_collect_cycles();\n"), true, false, 'last statement');
    $check('no epilogue', $good("echo 1;\ngc_collect_cycles();\n"), true, false, 'last statement');
    $check('statement after the epilogue', $good("gc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\necho 2;\n"), true, false, 'last statement');
    $check('epilogue with a different argument', $good("gc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects(), 1);\n"), true, false, 'last statement');
    $check('empty FILE', "--TEST--\nx\n--DESCRIPTION--\n$hdr--FILE--\n--EXPECT--\nint(0)\n", true, false, 'last statement');
    $check('no FILE', "--TEST--\nx\n--DESCRIPTION--\n$hdr--EXPECT--\nint(0)\n", true, false, 'missing --FILE--');
    $check('expect does not end with int(0)', $good("echo 1;\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n", "int(0)\nextra\n"), true, false, 'int(0)');
    $check('no expect section', "--TEST--\nx\n--DESCRIPTION--\n$hdr--FILE--\n<?php\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n", true, false, 'EXPECT');
    $check('EXPECTREGEX is not accepted', str_replace('--EXPECT--', '--EXPECTREGEX--', $good()), true, false, 'EXPECT');
    $check('not a phpt', "just text\n", true, false, 'not a phpt');
    $check('CRLF line endings', str_replace("\n", "\r\n", $good()), true, true);

    echo "check_phpt self-test: " . ($total - $failed) . " passed, $failed failed\n";
    return $failed === 0 ? 0 : 1;
}

exit(phpt_main($argv));
