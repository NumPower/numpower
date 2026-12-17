<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#provenance-checks
 * References: Python lexical conventions for string literals (public language reference);
 *             C11 (N1570) string literal rules; PHPDoc comment layout
 *
 * Text similarity gate (CI only: it needs a checkout of the upstream project to compare against).
 *
 *   php tools/ci/similarity.php --numpy-src <dir> [--root <dir>] [--max-findings <n>]
 *   php tools/ci/similarity.php --self-test
 *
 * Upstream side: every *.py file of the checkout is scanned generically. Triple-quoted strings and the
 * string arguments of add_newdoc(...) calls are collected, split into sentences and normalised
 * (lower case, letters and digits only, one space between words).
 *
 * NumPower side: PHPDoc blocks in stubs/**.php, quoted message strings in src/php/**.{c,h} and the
 * text of docs/**.md.
 *
 * A hit is an exact normalised sentence of at least 5 words, or an 8-word shingle (8 consecutive words
 * of one sentence). The report names the NumPower path:line and the upstream file name only; it never
 * prints text from either side.
 * Exit status: 0 clean, 1 hits, 2 usage error.
 */

declare(strict_types=1);

if (PHP_VERSION_ID < 80300) {
    fwrite(STDERR, "similarity.php needs PHP 8.3 or newer\n");
    exit(2);
}

ini_set('memory_limit', '3072M');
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

final class SimError extends RuntimeException
{
}

const SIM_MIN_SENTENCE = 5;
const SIM_SHINGLE = 8;

/**
 * Split text into sentences of normalised words.
 *
 * @return list<array{0:list<string>,1:int}> words and the line of the first word (relative to $firstLine)
 */
function sim_sentences(string $text, int $firstLine = 1): array
{
    $out = [];
    $cur = [];
    $curLine = 0;
    $flush = static function () use (&$out, &$cur, &$curLine): void {
        if ($cur !== []) {
            $out[] = [$cur, $curLine];
        }
        $cur = [];
        $curLine = 0;
    };
    foreach (explode("\n", $text) as $i => $line) {
        $ln = $firstLine + $i;
        $t = trim($line);
        if ($t === '' || preg_match('/^[-=~_*#`]{3,}$/', $t) === 1 || $t[0] === '#') {
            $flush();
            if ($t === '' || $t[0] !== '#') {
                continue;
            }
        }
        $n = @preg_match_all('/[\p{L}\p{N}][\p{L}\p{N}\'_]*|[.!?](?=\s|$)/u', $line, $m);
        if ($n === false) {
            $n = preg_match_all('/[A-Za-z0-9][A-Za-z0-9\'_]*|[.!?](?=\s|$)/', $line, $m);
        }
        foreach ($m[0] as $tok) {
            if ($tok === '.' || $tok === '!' || $tok === '?') {
                $flush();
                continue;
            }
            if ($cur === []) {
                $curLine = $ln;
            }
            $cur[] = strtolower($tok);
        }
    }
    $flush();
    return $out;
}

function sim_hash(string $s): int
{
    $u = unpack('q', substr(hash('xxh3', $s, true), 0, 8));
    return (int) $u[1];
}

/**
 * Python string literals: every triple-quoted string, plus every string literal inside an add_newdoc( call.
 *
 * @return list<array{0:string,1:int}> text and starting line
 */
function sim_py_strings(string $src): array
{
    $out = [];
    $n = strlen($src);
    $i = 0;
    $line = 1;
    $depth = 0;       // parenthesis depth inside add_newdoc(...)
    $inDoc = false;
    while ($i < $n) {
        $c = $src[$i];
        if ($c === "\n") {
            $line++;
            $i++;
            continue;
        }
        if ($c === '#') {
            while ($i < $n && $src[$i] !== "\n") {
                $i++;
            }
            continue;
        }
        if ($c === '"' || $c === "'") {
            $triple = $i + 2 < $n && $src[$i + 1] === $c && $src[$i + 2] === $c;
            $start = $line;
            $j = $i + ($triple ? 3 : 1);
            $buf = '';
            while ($j < $n) {
                $d = $src[$j];
                if ($d === '\\' && $j + 1 < $n) {
                    $buf .= $d . $src[$j + 1];
                    if ($src[$j + 1] === "\n") {
                        $line++;
                    }
                    $j += 2;
                    continue;
                }
                if ($triple) {
                    if ($d === $c && $j + 2 < $n && $src[$j + 1] === $c && $src[$j + 2] === $c) {
                        $j += 3;
                        break;
                    }
                } elseif ($d === $c || $d === "\n") {
                    $j++;
                    break;
                }
                if ($d === "\n") {
                    $line++;
                }
                $buf .= $d;
                $j++;
            }
            if ($triple || $inDoc) {
                $out[] = [str_replace(['\\n', '\\t'], ["\n", ' '], $buf), $start];
            }
            $i = $j;
            continue;
        }
        if ($c === 'a' && substr($src, $i, 11) === 'add_newdoc(' && ($i === 0 || preg_match('/[\w.]/', $src[$i - 1]) !== 1)) {
            $inDoc = true;
            $depth = 1;
            $i += 11;
            continue;
        }
        if ($inDoc) {
            if ($c === '(' || $c === '[') {
                $depth++;
            } elseif ($c === ')' || $c === ']') {
                $depth--;
                if ($depth <= 0) {
                    $inDoc = false;
                }
            }
        }
        $i++;
    }
    return $out;
}

/**
 * Quoted strings of a C source (comments skipped, adjacent literals joined, #include operands skipped).
 *
 * @return list<array{0:string,1:int}>
 */
function sim_c_strings(string $src): array
{
    $out = [];
    $n = strlen($src);
    $i = 0;
    $line = 1;
    $cur = null;
    $curLine = 0;
    $lineStart = true;
    $skipLine = false;
    while ($i < $n) {
        $c = $src[$i];
        if ($c === "\n") {
            $line++;
            $i++;
            $lineStart = true;
            $skipLine = false;
            continue;
        }
        if ($c === ' ' || $c === "\t" || $c === "\r") {
            $i++;
            continue;
        }
        if ($lineStart && $c === '#') {
            $skipLine = preg_match('/\G#\s*(?:include|include_next|import)\b/', $src, $m, 0, $i) === 1;
        }
        $lineStart = false;
        if ($c === '/' && $i + 1 < $n && $src[$i + 1] === '/') {
            while ($i < $n && $src[$i] !== "\n") {
                $i++;
            }
            continue;
        }
        if ($c === '/' && $i + 1 < $n && $src[$i + 1] === '*') {
            $i += 2;
            while ($i + 1 < $n && !($src[$i] === '*' && $src[$i + 1] === '/')) {
                if ($src[$i] === "\n") {
                    $line++;
                }
                $i++;
            }
            $i += 2;
            continue;
        }
        if ($c === "'") {
            $i++;
            while ($i < $n && $src[$i] !== "'" && $src[$i] !== "\n") {
                $i += $src[$i] === '\\' ? 2 : 1;
            }
            $i++;
            continue;
        }
        if ($c === '"') {
            $start = $line;
            $j = $i + 1;
            $buf = '';
            while ($j < $n && $src[$j] !== '"' && $src[$j] !== "\n") {
                if ($src[$j] === '\\' && $j + 1 < $n) {
                    $e = $src[$j + 1];
                    $buf .= $e === 'n' || $e === 't' ? ' ' : $e;
                    $j += 2;
                    continue;
                }
                $buf .= $src[$j];
                $j++;
            }
            $i = $j + 1;
            if ($skipLine) {
                continue;
            }
            if ($cur === null) {
                $cur = $buf;
                $curLine = $start;
            } else {
                $cur .= $buf;
            }
            // Peek: another literal directly after this one continues the message.
            $k = $i;
            while ($k < $n && ($src[$k] === ' ' || $src[$k] === "\t" || $src[$k] === "\r" || $src[$k] === "\n")) {
                $k++;
            }
            if ($k < $n && $src[$k] === '"') {
                for ($q = $i; $q < $k; $q++) {
                    if ($src[$q] === "\n") {
                        $line++;
                    }
                }
                $i = $k;
                continue;
            }
            $out[] = [$cur, $curLine];
            $cur = null;
            continue;
        }
        $i++;
    }
    return $out;
}

/**
 * PHPDoc blocks: text without the leading asterisks, with the line of the block start.
 *
 * @return list<array{0:string,1:int}>
 */
function sim_phpdoc(string $src): array
{
    $out = [];
    if (preg_match_all('~/\*\*(.*?)\*/~s', $src, $m, PREG_OFFSET_CAPTURE) > 0) {
        foreach ($m[1] as [$body, $off]) {
            $startLine = substr_count($src, "\n", 0, (int) $off) + 1;
            $lines = explode("\n", (string) $body);
            foreach ($lines as $k => $l) {
                $lines[$k] = (string) preg_replace('/^\s*\*\s?/', '', $l);
            }
            $out[] = [implode("\n", $lines), $startLine];
        }
    }
    return $out;
}

/** @return array{0:array<int,int>,1:array<int,int>,2:list<string>} sentence index, shingle index, file names */
function sim_index_upstream(string $dir): array
{
    $sent = [];
    $shingle = [];
    $files = [];
    if (!is_dir($dir)) {
        throw new SimError("upstream checkout not found: $dir");
    }
    $root = rtrim(str_replace('\\', '/', (string) realpath($dir)), '/');
    $it = new RecursiveIteratorIterator(new RecursiveCallbackFilterIterator(
        new RecursiveDirectoryIterator($dir, FilesystemIterator::SKIP_DOTS),
        static fn(SplFileInfo $f): bool => $f->getFilename() !== '.git' && $f->getFilename() !== 'node_modules',
    ));
    $paths = [];
    foreach ($it as $f) {
        if ($f->isFile() && str_ends_with($f->getFilename(), '.py') && $f->getSize() < 8 * 1024 * 1024) {
            $paths[] = str_replace('\\', '/', $f->getPathname());
        }
    }
    sort($paths, SORT_STRING);
    foreach ($paths as $p) {
        $src = (string) file_get_contents($p);
        $idx = count($files);
        $files[] = str_starts_with($p, $root . '/') ? substr($p, strlen($root) + 1) : $p;
        foreach (sim_py_strings($src) as [$text]) {
            foreach (sim_sentences($text) as [$words]) {
                $cnt = count($words);
                if ($cnt >= SIM_MIN_SENTENCE) {
                    $sent[sim_hash(implode(' ', $words))] ??= $idx;
                }
                for ($k = 0; $k + SIM_SHINGLE <= $cnt; $k++) {
                    $shingle[sim_hash(implode(' ', array_slice($words, $k, SIM_SHINGLE)))] ??= $idx;
                }
            }
        }
    }
    return [$sent, $shingle, $files];
}

/**
 * @param list<array{0:string,1:int}> $units text and first line
 * @param array<int,int> $sent
 * @param array<int,int> $shingle
 * @return list<array{0:int,1:string,2:int}> line, kind, upstream file index
 */
function sim_match(array $units, array $sent, array $shingle): array
{
    $hits = [];
    foreach ($units as [$text, $first]) {
        foreach (sim_sentences($text, $first) as [$words, $line]) {
            $cnt = count($words);
            if ($cnt >= SIM_MIN_SENTENCE) {
                $h = sim_hash(implode(' ', $words));
                if (isset($sent[$h])) {
                    $hits[$line . ':sentence'] = [$line, 'sentence', $sent[$h]];
                }
            }
            for ($k = 0; $k + SIM_SHINGLE <= $cnt; $k++) {
                $h = sim_hash(implode(' ', array_slice($words, $k, SIM_SHINGLE)));
                if (isset($shingle[$h]) && !isset($hits[$line . ':sentence'])) {
                    $hits[$line . ':shingle'] = [$line, 'shingle', $shingle[$h]];
                    break;
                }
            }
        }
    }
    return array_values($hits);
}

/** @return list<string> repo-relative files of the three scanned areas */
function sim_files(string $root): array
{
    $out = [];
    foreach (['stubs' => ['php'], 'src/php' => ['c', 'h'], 'docs' => ['md']] as $dir => $exts) {
        $base = $root . '/' . $dir;
        if (!is_dir($base)) {
            continue;
        }
        $it = new RecursiveIteratorIterator(new RecursiveDirectoryIterator($base, FilesystemIterator::SKIP_DOTS));
        foreach ($it as $f) {
            if (!$f->isFile()) {
                continue;
            }
            $p = str_replace('\\', '/', $f->getPathname());
            $rel = substr($p, strlen($root) + 1);
            if (preg_match('~(^|/)third_party/~', $rel) === 1) {
                continue;
            }
            if (in_array(strtolower($f->getExtension()), $exts, true)) {
                $out[] = $rel;
            }
        }
    }
    sort($out, SORT_STRING);
    return $out;
}

/** @return list<array{0:string,1:int,2:string,3:string}> path, line, kind, upstream file */
function sim_scan(string $root, array $sent, array $shingle, array $files): array
{
    $found = [];
    foreach (sim_files($root) as $rel) {
        $src = (string) file_get_contents($root . '/' . $rel);
        if (str_contains(substr($src, 0, 8192), "\0")) {
            continue;
        }
        $units = match (true) {
            str_ends_with($rel, '.php') => sim_phpdoc($src),
            str_ends_with($rel, '.md') => [[$src, 1]],
            default => sim_c_strings($src),
        };
        foreach (sim_match($units, $sent, $shingle) as [$line, $kind, $fi]) {
            $found[] = [$rel, $line, $kind, $files[$fi] ?? '?'];
        }
    }
    return $found;
}

/** @param list<string> $argv */
function sim_main(array $argv): int
{
    $numpy = null;
    $root = null;
    $max = 500;
    $n = count($argv);
    try {
        for ($i = 1; $i < $n; $i++) {
            $a = $argv[$i];
            if ($a === '--self-test') {
                return sim_self_test();
            }
            if (!str_starts_with($a, '--')) {
                throw new SimError("unexpected argument $a");
            }
            $name = substr($a, 2);
            $val = null;
            if (($eq = strpos($name, '=')) !== false) {
                $val = substr($name, $eq + 1);
                $name = substr($name, 0, $eq);
            }
            if (!in_array($name, ['numpy-src', 'root', 'max-findings'], true)) {
                throw new SimError("unknown option --$name");
            }
            $val ??= $argv[++$i] ?? throw new SimError("option --$name needs a value");
            match ($name) {
                'numpy-src' => $numpy = $val,
                'root' => $root = $val,
                'max-findings' => $max = max(1, (int) $val),
            };
        }
        if ($numpy === null) {
            throw new SimError('usage: similarity.php --numpy-src <dir> [--root <dir>]');
        }
        $root = rtrim(str_replace('\\', '/', (string) ($root ?? dirname(__DIR__, 2))), '/');
        [$sent, $shingle, $files] = sim_index_upstream($numpy);
        $hits = sim_scan($root, $sent, $shingle, $files);
        fwrite(STDERR, 'similarity.php: indexed ' . count($files) . ' upstream file(s), ' . count($sent) . ' sentence(s), ' . count($shingle) . " shingle(s)\n");
        $shown = 0;
        foreach ($hits as [$path, $line, $kind, $up]) {
            if (++$shown > $max) {
                break;
            }
            echo "$path:$line: [similarity] $kind match with upstream file $up\n";
        }
        if ($hits !== []) {
            fwrite(STDERR, 'similarity.php: ' . count($hits) . " hit(s)\n");
            return 1;
        }
        fwrite(STDERR, "similarity.php: no hits\n");
        return 0;
    } catch (SimError $e) {
        fwrite(STDERR, 'similarity.php: ' . $e->getMessage() . "\n");
        return 2;
    }
}

function sim_rm(string $d): void
{
    if (!is_dir($d)) {
        return;
    }
    foreach (scandir($d) ?: [] as $e) {
        if ($e === '.' || $e === '..') {
            continue;
        }
        is_dir($d . '/' . $e) ? sim_rm($d . '/' . $e) : @unlink($d . '/' . $e);
    }
    @rmdir($d);
}

function sim_self_test(): int
{
    $total = 0;
    $failed = 0;
    $tmp = str_replace('\\', '/', sys_get_temp_dir()) . '/simself' . bin2hex(random_bytes(4));
    $put = static function (string $p, string $c) use ($tmp): void {
        @mkdir(dirname($tmp . '/' . $p), 0777, true);
        file_put_contents($tmp . '/' . $p, $c);
    };

    // The "upstream" side is invented text, written for this test only.
    $put('up/pkg/core.py', <<<'PY'
"""Module level text that nobody quotes anywhere in the repository."""

def mean_like(a):
    """Compute the velvet harmonic ratio along the chosen axis and hand back a float.

    Parameters
    ----------
    a : array_like

        Mauve quartz resonates beyond the nine copper towers tonight.
    """
    return a

add_newdoc('pkg.core', 'thing', ('T', """The transposed lattice of the original sample data, shared and never copied around."""))
add_newdoc('pkg.core', 'other', 'single quoted argument describing how orbiting lanterns drift sideways')
x = 'plain strings outside of a call are never collected by the scanner at all'
# a comment: """not a docstring at all, just a comment holding some text words here"""
PY);
    $put('up/pkg/short.py', "def f():\n    \"\"\"Return the sum.\"\"\"\n    \"\"\"Four word sentence here. Seven words in this other sentence only. Five whole words stand here.\"\"\"\n");
    $put('up/.git/hooks/skip.py', "\"\"\"Hidden sentence about glass bridges over frozen rivers tonight.\"\"\"\n");
    [$sent, $shingle, $files] = sim_index_upstream($tmp . '/up');
    $total++;
    if (count($files) !== 2) {
        $failed++;
        echo 'FAIL upstream index: .git is skipped and every .py is read (' . count($files) . " files)\n";
    }

    $check = static function (string $label, string $path, string $content, ?string $kind, ?string $upfile = null) use (&$total, &$failed, $put, $tmp, $sent, $shingle, $files): void {
        $total++;
        $put($path, $content);
        $hits = array_values(array_filter(sim_scan($tmp, $sent, $shingle, $files), static fn(array $h): bool => $h[0] === $path));
        $ok = $kind === null ? $hits === [] : ($hits !== [] && $hits[0][2] === $kind && ($upfile === null || $hits[0][3] === $upfile));
        if (!$ok) {
            $failed++;
            echo "FAIL $label (got " . ($hits === [] ? 'no hits' : $hits[0][2] . ' ' . $hits[0][3]) . ")\n";
        }
        @unlink($tmp . '/' . $path);
    };

    $check('docstring sentence in a markdown file', 'docs/a.md', "# Title\n\nCompute the velvet harmonic ratio along the chosen axis and hand back a float.\n", 'sentence', 'pkg/core.py');
    $check('normalisation: case, wrapping and punctuation', 'docs/a.md', "COMPUTE the velvet,\nharmonic ratio -- along the chosen axis\nand hand back a float!\n", 'sentence');
    $check('sentence inside a PHPDoc block', 'stubs/a.php', "<?php\n/**\n * Mauve quartz resonates beyond the nine copper towers tonight.\n * @param int \$x\n */\nfunction f(int \$x): void {}\n", 'sentence');
    $check('message string in C source', 'src/php/a.c', "void f(void){ zend_throw_error(NULL, \"Compute the velvet harmonic ratio along the chosen axis and hand back a float\"); }\n", 'sentence');
    $check('message string split over two literals', 'src/php/a.c', "void f(void){ x(\"Compute the velvet harmonic \"\n  \"ratio along the chosen axis and hand back a float\"); }\n", 'sentence');
    $check('add_newdoc triple-quoted argument', 'docs/a.md', "The transposed lattice of the original sample data, shared and never copied around.\n", 'sentence');
    $check('add_newdoc single-quoted argument', 'docs/a.md', "single quoted argument describing how orbiting lanterns drift sideways\n", 'sentence');
    $check('8-word shingle inside a different sentence', 'docs/a.md', "Our own long text says that the transposed lattice of the original sample data is fine.\n", 'shingle');
    $check('shingle in a PHPDoc line', 'stubs/b.php', "<?php\n/** Note: the transposed lattice of the original sample data is returned. */\nfunction g(): void {}\n", 'shingle');
    $check('7 shared words are not enough', 'docs/a.md', "Our text says the transposed lattice of the original sample only and then continues differently.\n", null);
    $check('short sentence of 4 words', 'docs/a.md', "Four word sentence here.\n", null);
    $check('exactly five words is a sentence match', 'docs/a.md', "Five whole words stand here.\n", 'sentence');
    $check('three words, like a one-line docstring', 'docs/a.md', "Return the sum.\n", null);
    $check('a 7-word sentence matches as a sentence (5 words or more)', 'docs/a.md', "Seven words in this other sentence only.\n", 'sentence');
    $check('plain strings outside add_newdoc are not indexed', 'docs/a.md', "plain strings outside of a call are never collected by the scanner at all\n", null);
    $check('comments are not indexed', 'docs/a.md', "not a docstring at all, just a comment holding some text words here\n", null);
    $check('skipped upstream directory is not indexed', 'docs/a.md', "Hidden sentence about glass bridges over frozen rivers tonight.\n", null);
    $check('unrelated text', 'docs/a.md', "A completely different paragraph about something else entirely, written from scratch.\n", null);
    $check('include operand is not a message', 'src/php/b.c', "#include \"compute the velvet harmonic ratio along the chosen axis and hand back a float\"\n", null);
    $check('comments in C are not messages', 'src/php/b.c', "/* Compute the velvet harmonic ratio along the chosen axis and hand back a float */\nint x;\n", null);
    $check('files in other directories are not scanned', 'src/core/a.c', "const char *s = \"Compute the velvet harmonic ratio along the chosen axis and hand back a float\";\n", null);
    $check('third-party directories are not scanned', 'docs/third_party/a.md', "Compute the velvet harmonic ratio along the chosen axis and hand back a float.\n", null);

    $total++;
    $units = sim_py_strings("x = 1\ny = '''first line\nsecond line'''\nz = \"\"\"after\"\"\"\n");
    if (count($units) !== 2 || $units[0][1] !== 2 || $units[1][1] !== 4) {
        $failed++;
        echo 'FAIL python string lines (' . json_encode($units) . ")\n";
    }
    $total++;
    $sc = sim_sentences("One two three four five. Six seven\neight nine ten eleven.\n\nTwelve thirteen", 10);
    if (count($sc) !== 3 || $sc[0][1] !== 10 || $sc[1][1] !== 10 || $sc[1][0][2] !== 'eight' || $sc[2][1] !== 13) {
        $failed++;
        echo 'FAIL sentence splitting (' . json_encode($sc) . ")\n";
    }

    sim_rm($tmp);
    echo "similarity self-test: " . ($total - $failed) . " passed, $failed failed\n";
    return $failed === 0 ? 0 : 1;
}

exit(sim_main($argv));
