<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#provenance-checks
 * References: Git documentation (ls-files, archive, show); REUSE specification (REUSE.toml, glob syntax);
 *             jscpd command line documentation; ScanCode Toolkit JSON output documentation
 *
 * Provenance and hygiene gate. Usage:
 *
 *   php tools/ci/provenance.php <subcommand>... [options]
 *   php tools/ci/provenance.php --self-test
 *
 * Subcommands: headers manifest bans localref private jscpd similarity scancode generator
 *              legacy-isolation archive [<tree-ish>] arginfo actions phpt all
 *
 * Options: --root <dir>  --host <name> (repeatable)  --names <file>  --baseline <tree-ish>
 *          --email-exempt <glob> (repeatable)  --jscpd <bin>  --numpy-src <dir>  --min-tokens <n>
 *          --scancode-json <file>  --report-dir <dir>  --strict  --php <bin>  --blocklist <file>
 *
 * A line-based finding (bans, localref, private, legacy-isolation, generator, actions) is silenced by the
 * text "provenance-allow: <reason>" on the same line, in any comment syntax; a reviewer signs it off.
 *
 * Exit status: 0 clean, 1 findings, 2 usage or tool error. Reports name NumPower files as
 * path:line and upstream files by name only; they never print upstream text.
 */

declare(strict_types=1);

if (PHP_VERSION_ID < 80300) {
    fwrite(STDERR, "provenance.php needs PHP 8.3 or newer\n");
    exit(2);
}

ini_set('memory_limit', '2048M');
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

/** Raised for usage and environment problems (exit status 2). */
final class PvError extends RuntimeException
{
}

/** One reported problem. */
final class PvFinding
{
    public function __construct(
        public string $rule,
        public string $path,
        public int $line,
        public string $msg,
    ) {
    }

    public function render(): string
    {
        if ($this->path === '' && $this->rule === '') {
            return $this->msg;
        }
        $loc = $this->path !== '' ? $this->path . ($this->line > 0 ? ':' . $this->line : '') : '-';
        return $loc . ': [' . $this->rule . '] ' . $this->msg;
    }
}

/** Outcome of one subcommand. */
final class PvResult
{
    /** @var list<PvFinding> */
    public array $findings = [];
    public ?string $skip = null;
    /** @var list<string> */
    public array $notes = [];

    public function add(string $rule, string $path, int $line, string $msg): void
    {
        $this->findings[] = new PvFinding($rule, $path, $line, $msg);
    }

    public static function skipped(string $why): self
    {
        $r = new self();
        $r->skip = $why;
        return $r;
    }
}

/** Small helpers shared by the checks. */
final class PvU
{
    public static function norm(string $p): string
    {
        $p = str_replace('\\', '/', $p);
        while (str_starts_with($p, './')) {
            $p = substr($p, 2);
        }
        return $p;
    }

    public static function isBinary(string $s): bool
    {
        return str_contains(substr($s, 0, 8192), "\0");
    }

    /** @return list<string> lines without their line terminators */
    public static function lines(string $s): array
    {
        $out = explode("\n", $s);
        foreach ($out as $i => $l) {
            if ($l !== '' && $l[strlen($l) - 1] === "\r") {
                $out[$i] = substr($l, 0, -1);
            }
        }
        return $out;
    }

    /** True for directories whose files are binary data (fuzz corpora and regressions). */
    public static function isBinaryData(string $p): bool
    {
        return str_starts_with($p, 'tests/fuzz/corpus/') || str_starts_with($p, 'tests/fuzz/regressions/');
    }

    public static function isLegacy(string $p): bool
    {
        return str_starts_with($p, 'legacy/');
    }

    public static function isThirdParty(string $p): bool
    {
        return preg_match('~(^|/)third_party/~', $p) === 1;
    }

    public static function isCiTools(string $p): bool
    {
        return str_starts_with($p, 'tools/ci/');
    }

    /**
     * Run a command without a shell. Output goes through temporary files so that no pipe can fill up
     * (stream_select does not work on process pipes under Windows).
     *
     * @param list<string> $cmd
     * @param array<string,string>|null $env extra variables, merged over the current environment
     * @return array{0:int,1:string,2:string} exit status, stdout, stderr
     */
    public static function run(array $cmd, ?string $cwd = null, ?array $env = null): array
    {
        $out = tempnam(sys_get_temp_dir(), 'pvo');
        $err = tempnam(sys_get_temp_dir(), 'pve');
        if ($out === false || $err === false) {
            throw new PvError('cannot create a temporary file');
        }
        try {
            $spec = [0 => ['pipe', 'r'], 1 => ['file', $out, 'w'], 2 => ['file', $err, 'w']];
            $procEnv = null;
            if ($env !== null) {
                $procEnv = array_merge(getenv(), $env);
            }
            $pipes = [];
            $proc = @proc_open(self::winCmd($cmd), $spec, $pipes, $cwd, $procEnv);
            if (!is_resource($proc)) {
                return [127, '', 'cannot start ' . ($cmd[0] ?? '?')];
            }
            fclose($pipes[0]);
            $code = proc_close($proc);
            return [$code, (string) file_get_contents($out), (string) file_get_contents($err)];
        } finally {
            @unlink($out);
            @unlink($err);
        }
    }

    /**
     * Batch files cannot be started directly with an argument vector, so route them through cmd.exe.
     *
     * @param list<string> $cmd
     * @return list<string>|string
     */
    private static function winCmd(array $cmd): array|string
    {
        if (DIRECTORY_SEPARATOR !== '\\' || $cmd === []) {
            return $cmd;
        }
        $first = strtolower($cmd[0]);
        if (!str_ends_with($first, '.cmd') && !str_ends_with($first, '.bat')) {
            return $cmd;
        }
        $parts = [];
        foreach ($cmd as $a) {
            $parts[] = preg_match('/[\s&|<>()^"%!,;=]/', $a) === 1 || $parts === [] ? '"' . str_replace('"', '""', $a) . '"' : $a;
        }
        return 'cmd /d /s /c "' . implode(' ', $parts) . '"';
    }

    /** @return array{0:int,1:string,2:string} */
    public static function git(string $root, array $args): array
    {
        return self::run(array_merge(['git', '-C', $root], $args));
    }

    /** Binary-safe case-insensitive substring search returning all offsets. */
    public static function allOffsets(string $hay, string $needle): array
    {
        $out = [];
        if ($needle === '') {
            return $out;
        }
        $off = 0;
        while (($p = stripos($hay, $needle, $off)) !== false) {
            $out[] = $p;
            $off = $p + 1;
        }
        return $out;
    }
}

/** Maps byte offsets to line numbers. */
final class PvLineIndex
{
    /** @var list<int> */
    private array $nl = [];

    public function __construct(string $s)
    {
        $off = 0;
        while (($p = strpos($s, "\n", $off)) !== false) {
            $this->nl[] = $p;
            $off = $p + 1;
        }
    }

    public function line(int $offset): int
    {
        $lo = 0;
        $hi = count($this->nl);
        while ($lo < $hi) {
            $mid = ($lo + $hi) >> 1;
            if ($this->nl[$mid] < $offset) {
                $lo = $mid + 1;
            } else {
                $hi = $mid;
            }
        }
        return $lo + 1;
    }
}

/** Reader for the small TOML subset that REUSE.toml uses. */
final class PvToml
{
    /**
     * @return array{top:array<string,mixed>,tables:array<string,list<array<string,mixed>>>}
     */
    public static function parse(string $src): array
    {
        $lines = preg_split('/\r\n|\n|\r/', $src);
        if ($lines === false) {
            throw new PvError('REUSE.toml: cannot split lines');
        }
        $top = [];
        $tables = [];
        $target = null;
        $n = count($lines);
        for ($i = 0; $i < $n; $i++) {
            $t = trim(self::stripComment($lines[$i]));
            if ($t === '') {
                continue;
            }
            if (preg_match('/^\[\[\s*([A-Za-z0-9_.-]+)\s*\]\]$/', $t, $m) === 1) {
                $tables[$m[1]][] = [];
                $target = $m[1];
                continue;
            }
            if (preg_match('/^\[\s*([A-Za-z0-9_.-]+)\s*\]$/', $t, $m) === 1) {
                throw new PvError('REUSE.toml: plain tables are not supported (line ' . ($i + 1) . ')');
            }
            if (preg_match('/^([A-Za-z0-9_.-]+|"[^"]*")\s*=\s*(.*)$/', $t, $m) !== 1) {
                throw new PvError('REUSE.toml: cannot parse line ' . ($i + 1));
            }
            $key = trim($m[1], '"');
            $val = $m[2];
            while (self::depth($val) > 0) {
                $i++;
                if ($i >= $n) {
                    throw new PvError('REUSE.toml: unterminated array');
                }
                $val .= ' ' . trim(self::stripComment($lines[$i]));
            }
            $pos = 0;
            $parsed = self::value(trim($val), $pos);
            if ($target === null) {
                $top[$key] = $parsed;
            } else {
                $idx = count($tables[$target]) - 1;
                $tables[$target][$idx][$key] = $parsed;
            }
        }
        return ['top' => $top, 'tables' => $tables];
    }

    private static function stripComment(string $line): string
    {
        $q = '';
        $len = strlen($line);
        for ($i = 0; $i < $len; $i++) {
            $c = $line[$i];
            if ($q === '"') {
                if ($c === '\\') {
                    $i++;
                } elseif ($c === '"') {
                    $q = '';
                }
            } elseif ($q === "'") {
                if ($c === "'") {
                    $q = '';
                }
            } elseif ($c === '"' || $c === "'") {
                $q = $c;
            } elseif ($c === '#') {
                return substr($line, 0, $i);
            }
        }
        return $line;
    }

    /** Bracket depth outside strings. */
    private static function depth(string $s): int
    {
        $d = 0;
        $q = '';
        $len = strlen($s);
        for ($i = 0; $i < $len; $i++) {
            $c = $s[$i];
            if ($q === '"') {
                if ($c === '\\') {
                    $i++;
                } elseif ($c === '"') {
                    $q = '';
                }
            } elseif ($q === "'") {
                if ($c === "'") {
                    $q = '';
                }
            } elseif ($c === '"' || $c === "'") {
                $q = $c;
            } elseif ($c === '[') {
                $d++;
            } elseif ($c === ']') {
                $d--;
            }
        }
        return $d;
    }

    private static function isSpace(string $c): bool
    {
        return $c === ' ' || $c === "\t" || $c === "\r" || $c === "\n";
    }

    private static function value(string $s, int &$i): mixed
    {
        $len = strlen($s);
        while ($i < $len && self::isSpace($s[$i])) {
            $i++;
        }
        if ($i >= $len) {
            throw new PvError('REUSE.toml: missing value');
        }
        $c = $s[$i];
        if ($c === '"') {
            $i++;
            $out = '';
            while ($i < $len && $s[$i] !== '"') {
                if ($s[$i] === '\\' && $i + 1 < $len) {
                    $i++;
                    $e = $s[$i];
                    if ($e === 'n') {
                        $out .= "\n";
                    } elseif ($e === 't') {
                        $out .= "\t";
                    } elseif ($e === 'r') {
                        $out .= "\r";
                    } elseif ($e === 'u' && $i + 4 < $len && preg_match('/^[0-9A-Fa-f]{4}$/', substr($s, $i + 1, 4)) === 1) {
                        $out .= html_entity_decode('&#x' . substr($s, $i + 1, 4) . ';', ENT_QUOTES | ENT_HTML5, 'UTF-8');
                        $i += 4;
                    } else {
                        $out .= $e;
                    }
                } else {
                    $out .= $s[$i];
                }
                $i++;
            }
            $i++;
            return $out;
        }
        if ($c === "'") {
            $end = strpos($s, "'", $i + 1);
            if ($end === false) {
                throw new PvError('REUSE.toml: unterminated string');
            }
            $out = substr($s, $i + 1, $end - $i - 1);
            $i = $end + 1;
            return $out;
        }
        if ($c === '[') {
            $i++;
            $arr = [];
            while (true) {
                while ($i < $len && (self::isSpace($s[$i]) || $s[$i] === ',')) {
                    $i++;
                }
                if ($i >= $len) {
                    throw new PvError('REUSE.toml: unterminated array');
                }
                if ($s[$i] === ']') {
                    $i++;
                    return $arr;
                }
                $arr[] = self::value($s, $i);
            }
        }
        if (preg_match('/\G(true|false)\b/', $s, $m, 0, $i) === 1) {
            $i += strlen($m[1]);
            return $m[1] === 'true';
        }
        if (preg_match('/\G-?\d+/', $s, $m, 0, $i) === 1) {
            $i += strlen($m[0]);
            return (int) $m[0];
        }
        throw new PvError('REUSE.toml: unsupported value');
    }
}

/** REUSE.toml annotations with compiled globs. */
final class PvReuse
{
    /** @var list<array{globs:list<string>,regex:list<string>,override:bool,license:string,copyright:list<string>}> */
    public array $ann = [];

    public static function fromText(string $text): self
    {
        $r = new self();
        $doc = PvToml::parse($text);
        foreach ($doc['tables']['annotations'] ?? [] as $a) {
            $paths = $a['path'] ?? [];
            $paths = is_array($paths) ? $paths : [$paths];
            $paths = array_values(array_filter($paths, 'is_string'));
            $cp = $a['SPDX-FileCopyrightText'] ?? [];
            $cp = is_array($cp) ? $cp : [$cp];
            $lic = $a['SPDX-License-Identifier'] ?? '';
            $r->ann[] = [
                'globs' => $paths,
                'regex' => array_map([self::class, 'glob'], $paths),
                'override' => ($a['precedence'] ?? '') === 'override',
                'license' => is_string($lic) ? $lic : '',
                'copyright' => array_values(array_filter($cp, 'is_string')),
            ];
        }
        return $r;
    }

    public static function load(string $file): self
    {
        if (!is_file($file)) {
            return new self();
        }
        return self::fromText((string) file_get_contents($file));
    }

    /** REUSE glob: "*" stays inside a directory, "**" crosses directories, "**" followed by "/" may match nothing. */
    public static function glob(string $g): string
    {
        $g = ltrim(PvU::norm($g), '/');
        $re = '';
        $n = strlen($g);
        for ($i = 0; $i < $n; $i++) {
            $ch = $g[$i];
            if ($ch === '*') {
                if (($g[$i + 1] ?? '') === '*') {
                    $i++;
                    if (($g[$i + 1] ?? '') === '/') {
                        $re .= '(?:.*/)?';
                        $i++;
                    } else {
                        $re .= '.*';
                    }
                } else {
                    $re .= '[^/]*';
                }
            } elseif ($ch === '?') {
                $re .= '[^/]';
            } elseif ($ch === '\\' && $i + 1 < $n) {
                $i++;
                $re .= preg_quote($g[$i], '~');
            } else {
                $re .= preg_quote($ch, '~');
            }
        }
        return '~^' . $re . '$~s';
    }

    /** @return list<array{globs:list<string>,regex:list<string>,override:bool,license:string,copyright:list<string>}> */
    public function covering(string $path): array
    {
        $out = [];
        foreach ($this->ann as $a) {
            foreach ($a['regex'] as $re) {
                if (preg_match($re, $path) === 1) {
                    $out[] = $a;
                    break;
                }
            }
        }
        return $out;
    }

    public function covered(string $path): bool
    {
        return $this->covering($path) !== [];
    }

    public function overridden(string $path): bool
    {
        foreach ($this->covering($path) as $a) {
            if ($a['override']) {
                return true;
            }
        }
        return false;
    }
}

/** Run context: repository root, options and the file list. */
final class PvCtx
{
    /** @var list<string>|null */
    private ?array $files = null;
    private ?PvReuse $reuse = null;

    /** @param array<string,mixed> $opt */
    public function __construct(public string $root, public array $opt = [])
    {
        $this->root = rtrim(PvU::norm($root), '/');
    }

    public function opt(string $name, mixed $default = null): mixed
    {
        return $this->opt[$name] ?? $default;
    }

    public function abs(string $rel): string
    {
        return $this->root . '/' . $rel;
    }

    public function read(string $rel): ?string
    {
        $f = $this->abs($rel);
        if (!is_file($f)) {
            return null;
        }
        $s = @file_get_contents($f);
        return $s === false ? null : $s;
    }

    public function reuse(): PvReuse
    {
        return $this->reuse ??= PvReuse::load($this->abs('REUSE.toml'));
    }

    public function hasGit(): bool
    {
        return file_exists($this->root . '/.git');
    }

    /** Tracked plus untracked-not-ignored files (or a directory walk when there is no repository). */
    public function files(): array
    {
        if ($this->files !== null) {
            return $this->files;
        }
        $list = [];
        $viaGit = false;
        if ($this->hasGit()) {
            [$c1, $o1] = PvU::git($this->root, ['ls-files', '-z']);
            [$c2, $o2] = PvU::git($this->root, ['ls-files', '-z', '--others', '--exclude-standard']);
            if ($c1 === 0 && $c2 === 0) {
                $viaGit = true;
                foreach (explode("\0", $o1 . "\0" . $o2) as $p) {
                    if ($p !== '') {
                        $list[PvU::norm($p)] = true;
                    }
                }
            }
        }
        if (!$viaGit) {
            $it = new RecursiveIteratorIterator(new RecursiveCallbackFilterIterator(
                new RecursiveDirectoryIterator($this->root, FilesystemIterator::SKIP_DOTS),
                static fn(SplFileInfo $f): bool => $f->getFilename() !== '.git',
            ));
            $plen = strlen($this->root) + 1;
            foreach ($it as $f) {
                if ($f->isFile()) {
                    $list[PvU::norm(substr(PvU::norm($f->getPathname()), $plen))] = true;
                }
            }
        }
        $out = [];
        foreach (array_keys($list) as $p) {
            $p = (string) $p;
            if (is_file($this->abs($p))) {
                $out[] = $p;
            }
        }
        sort($out, SORT_STRING);
        return $this->files = $out;
    }
}

/** Checks that read the file tree (headers, manifest, bans, local-only references, private data). */
final class PvChecks
{
    public const HEADER_LINES = 15;

    /** Well-formed marker of code adapted from php-src (see the clean-room rules). */
    private const ADAPTED_RE = '~Adapted from ' . 'php-src\s+\S+@[0-9a-f]{7,40}\b~';
    private const ADAPTED_LOOSE = 'Adapted from ' . 'php-src';

    /** Identifiers and strings that must not appear outside the quarantined and third-party trees. */
    public const BANNED = [
        'npy_', 'NPY_', 'PyArray', 'PyUFunc', 'NpyIter', 'nd_m1', 'dims_m1', 'backstrides', '@TYPE@',
        'conv_template', 'generate_umath', '0x5f3759df', 'Mystery kernel',
    ];
    private const BANNED_RE = ['~/\*\*\s*begin\s+repeat~i' => '/**begin repeat'];

    /** Community files that keep the project contact address and the maintainer handle. */
    public const COMMUNITY_EXEMPT = ['CODE_OF_CONDUCT.md', 'SECURITY.md', '.github/ISSUE_TEMPLATE/',
        // verbatim upstream license texts keep their authors' public addresses unchanged
        'legacy/LICENSES/'];
    // Patterns of the check for personal data.
    private const RE_EMAIL = '~[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}~';
    private const RE_WIN_USERS = '~[A-Za-z]:[\\\\/]+Users[\\\\/]+(?!runneradmin(?![\w.-]))~i';
    private const RE_HOME = '#(?<![\w.~-])/home/(?!runner(?![\w.-]))[^\s/\'"]+#';
    private const RE_USERS = '#(?<![\w.~-])/Users/(?!runner(?![\w.-]))[^\s/\'"]+#';
    private const RE_NPC = '~[A-Za-z]:[\\\\/]+npc~i';
    private const RE_COPYRIGHT_LINE = '~^\s*(?:[A-Za-z][\w.-]*\.\s+)?Copyright\s*(?:\(c\)|\xC2\xA9)?\s*\d{4}~i';

    /**
     * A reviewed exception: the line carries "provenance-allow: <reason>" in any comment syntax.
     */
    public static function silenced(string $text, int $line): bool
    {
        $off = 0;
        for ($i = 1; $i < $line; $i++) {
            $p = strpos($text, "\n", $off);
            if ($p === false) {
                return false;
            }
            $off = $p + 1;
        }
        $end = strpos($text, "\n", $off);
        $l = $end === false ? substr($text, $off) : substr($text, $off, $end - $off);
        return preg_match('/provenance-allow:[ \t]*\S/', $l) === 1;
    }

    public static function isAdapted(string $text): bool
    {
        return preg_match(self::ADAPTED_RE, $text) === 1;
    }

    // ---------------------------------------------------------------- headers

    /**
     * @param list<string> $lines
     * @return array<string,array{0:string,1:int}> tag => [value, line]
     */
    public static function headerTags(array $lines): array
    {
        $found = [];
        foreach ($lines as $i => $l) {
            foreach (['SPDX-License-Identifier', 'SPDX-FileCopyrightText', 'Provenance'] as $tag) {
                if (isset($found[$tag])) {
                    continue;
                }
                if (preg_match('/(?<![A-Za-z0-9_-])' . $tag . ':[ \t]*(.*)$/', $l, $m) === 1) {
                    $v = trim($m[1]);
                    $v = trim((string) preg_replace('~\s*(?:\*/|-->|\?>)\s*$~', '', $v));
                    $found[$tag] = [$v, $i + 1];
                }
            }
        }
        return $found;
    }

    /**
     * Validate the three required tags. $licenseOnly checks the license value of a file that may omit the header.
     *
     * @param array<string,array{0:string,1:int}> $tags
     * @return list<array{0:int,1:string}> line and message
     */
    public static function headerProblems(array $tags, bool $adapted, bool $licenseOnly, string $where): array
    {
        $out = [];
        $missing = [];
        $want = $adapted ? 'MIT AND BSD-3-Clause' : 'MIT';
        if (isset($tags['SPDX-License-Identifier'])) {
            [$v, $ln] = $tags['SPDX-License-Identifier'];
            $got = (string) preg_replace('/\s+/', ' ', $v);
            if ($got === '') {
                $out[] = [$ln, 'SPDX-License-Identifier has no value'];
            } elseif ($got !== $want) {
                $why = $adapted ? ' (the file carries an adapted php-src marker)' : '';
                $out[] = [$ln, "SPDX-License-Identifier is '$got', expected '$want'$why"];
            }
        } elseif (!$licenseOnly) {
            $missing[] = 'SPDX-License-Identifier';
        }
        if (!$licenseOnly) {
            foreach (['SPDX-FileCopyrightText', 'Provenance'] as $t) {
                if (!isset($tags[$t])) {
                    $missing[] = $t;
                } elseif ($tags[$t][0] === '') {
                    $out[] = [$tags[$t][1], "$t has no value"];
                }
            }
        }
        if ($missing !== []) {
            array_unshift($out, [0, 'missing ' . implode(', ', $missing) . ' ' . $where]);
        }
        return $out;
    }

    /** Licence texts and REUSE metadata files: the REUSE specification itself does not ask them for a header. */
    public static function isLicenseMetadata(string $p): bool
    {
        return preg_match('~^LICEN[CS]E([-.].*)?$|^COPYING([-.].*)?$~', basename($p)) === 1
            || $p === 'REUSE.toml' || $p === '.reuse/dep5' || str_starts_with($p, 'LICENSES/');
    }

    /** @return array{0:list<string>,1:int}|null lines of the DESCRIPTION section of a phpt file and the file line of the first one */
    public static function phptDescription(string $text): ?array
    {
        $lines = PvU::lines($text);
        $in = false;
        $first = 0;
        $out = [];
        foreach ($lines as $i => $l) {
            if (preg_match('/^--([A-Z_]+)--\s*$/', $l, $m) === 1) {
                if ($in) {
                    break;
                }
                if ($m[1] === 'DESCRIPTION') {
                    $in = true;
                    $first = $i + 2;
                }
                continue;
            }
            if ($in) {
                $out[] = $l;
            }
        }
        return $in ? [$out, $first] : null;
    }

    public static function headers(PvCtx $c): PvResult
    {
        $r = new PvResult();
        $reuse = $c->reuse();
        foreach ($c->files() as $p) {
            if (PvU::isLegacy($p) || PvU::isThirdParty($p) || self::isLicenseMetadata($p)) {
                continue;
            }
            $s = $c->read($p);
            if ($s === null || $s === '') {
                continue;
            }
            $cov = $reuse->covering($p);
            foreach ($cov as $a) {
                if ($a['override']) {
                    continue 2;
                }
            }
            if (PvU::isBinary($s)) {
                if ($cov === []) {
                    $r->add('headers', $p, 0, 'binary file without a REUSE.toml annotation');
                }
                continue;
            }
            $adapted = self::isAdapted($s);
            $isDoc = str_ends_with($p, '.md') || str_starts_with($p, 'docs/');
            if (!$adapted && !$isDoc && $cov === [] && str_contains($s, self::ADAPTED_LOOSE)) {
                $r->add('headers', $p, 0, 'mentions the adapted php-src marker without a well-formed "path@commit" reference');
            }
            if (str_ends_with($p, '.phpt')) {
                $desc = self::phptDescription($s);
                if ($desc === null) {
                    if ($cov === []) {
                        $r->add('headers', $p, 0, 'phpt file has no --DESCRIPTION-- section for the header');
                    }
                    continue;
                }
                [$head, $firstLine] = $desc;
                $where = 'inside --DESCRIPTION--';
            } else {
                $head = array_slice(PvU::lines($s), 0, self::HEADER_LINES);
                $firstLine = 1;
                $where = 'within the first ' . self::HEADER_LINES . ' lines';
            }
            $tags = self::headerTags($head);
            $licenseOnly = $cov !== [];
            foreach (self::headerProblems($tags, $adapted, $licenseOnly, $where) as [$ln, $msg]) {
                $r->add('headers', $p, $ln > 0 ? $ln + $firstLine - 1 : 0, $msg);
            }
            if (!$adapted && isset($tags['SPDX-License-Identifier'])
                && preg_replace('/\s+/', ' ', $tags['SPDX-License-Identifier'][0]) === 'MIT AND BSD-3-Clause') {
                $r->add('headers', $p, $tags['SPDX-License-Identifier'][1] + $firstLine - 1, 'license says MIT AND BSD-3-Clause but the file has no adapted php-src marker');
            }
        }
        return $r;
    }

    // --------------------------------------------------------------- manifest

    public static function manifest(PvCtx $c): PvResult
    {
        $r = new PvResult();
        $mf = 'third_party/MANIFEST.json';
        $s = $c->read($mf);
        if ($s === null) {
            foreach ($c->files() as $p) {
                if (PvU::isThirdParty($p) && !PvU::isLegacy($p)) {
                    $r->add('manifest', $mf, 0, 'vendored files exist but the manifest is missing (first: ' . $p . ')');
                    return $r;
                }
            }
            return PvResult::skipped($mf . ' is absent and nothing is vendored');
        }
        $idx = new PvLineIndex($s);
        $j = json_decode($s, true);
        if (!is_array($j) || !array_is_list($j)) {
            $r->add('manifest', $mf, 1, 'must be a JSON array of component entries');
            return $r;
        }
        $reuse = $c->reuse();
        foreach ($j as $i => $e) {
            if (!is_array($e)) {
                $r->add('manifest', $mf, 1, "entry $i is not an object");
                continue;
            }
            $name = is_string($e['name'] ?? null) ? $e['name'] : "#$i";
            $path = $e['path'] ?? null;
            $ln = 1;
            if (is_string($path) && ($pos = strpos($s, json_encode($path, JSON_UNESCAPED_SLASHES) ?: "\0")) !== false) {
                $ln = $idx->line($pos);
            }
            if (($e['vendored'] ?? true) === false) {
                continue;
            }
            if (!is_string($path) || $path === '') {
                $r->add('manifest', $mf, $ln, "entry '$name' has no path");
                continue;
            }
            $rel = PvU::norm($path);
            if (str_starts_with($rel, '/') || preg_match('~(^|/)\.\.(/|$)~', $rel) === 1 || preg_match('~^[A-Za-z]:~', $rel) === 1) {
                $r->add('manifest', $mf, $ln, "entry '$name' has an unsafe path");
                continue;
            }
            $sha = strtolower((string) ($e['sha256'] ?? ''));
            if (preg_match('/^[0-9a-f]{64}$/', $sha) !== 1) {
                $r->add('manifest', $mf, $ln, "entry '$name' has no valid sha256");
            }
            $abs = $c->abs($rel);
            if (is_dir($abs)) {
                $r->add('manifest', $mf, $ln, "entry '$name' names a directory; list files individually");
            } elseif (!is_file($abs)) {
                $r->add('manifest', $mf, $ln, "vendored file '$rel' does not exist");
            } else {
                $h = hash_file('sha256', $abs);
                if ($sha !== '' && $h !== $sha) {
                    $r->add('manifest', $rel, 0, "sha256 differs from third_party/MANIFEST.json (entry '$name')");
                }
            }
            if (!$reuse->overridden($rel)) {
                $r->add('manifest', $mf, $ln, "'$rel' is not covered by a REUSE.toml annotation with precedence = override");
            }
        }
        return $r;
    }

    // ------------------------------------------------------------------- bans

    /** @return list<string> */
    public static function blocklist(PvCtx $c): array
    {
        $file = (string) $c->opt('blocklist', $c->abs('tools/ci/phrase-blocklist.txt'));
        $out = [];
        if (is_file($file)) {
            foreach (PvU::lines((string) file_get_contents($file)) as $l) {
                $t = trim($l);
                if ($t !== '' && $t[0] !== '#') {
                    $out[] = $t;
                }
            }
        }
        return $out;
    }

    public static function bans(PvCtx $c): PvResult
    {
        $r = new PvResult();
        $needles = array_values(array_unique(array_merge(self::BANNED, self::blocklist($c))));
        foreach ($c->files() as $p) {
            if (PvU::isLegacy($p) || PvU::isThirdParty($p) || PvU::isCiTools($p) || PvU::isBinaryData($p)) {
                continue;
            }
            $s = $c->read($p);
            if ($s === null || $s === '' || PvU::isBinary($s)) {
                continue;
            }
            $li = new PvLineIndex($s);
            foreach ($needles as $k => $n) {
                foreach (PvU::allOffsets($s, $n) as $off) {
                    if (!self::silenced($s, $li->line($off))) {
                        $r->add('bans', $p, $li->line($off), "banned text '" . $n . "'");
                    }
                }
            }
            foreach (self::BANNED_RE as $re => $label) {
                if (preg_match_all($re, $s, $m, PREG_OFFSET_CAPTURE) > 0) {
                    foreach ($m[0] as [$txt, $off]) {
                        if (!self::silenced($s, $li->line((int) $off))) {
                            $r->add('bans', $p, $li->line((int) $off), "banned text '" . $label . "'");
                        }
                    }
                }
            }
        }
        return $r;
    }

    // --------------------------------------------------------------- localref

    public static function localref(PvCtx $c): PvResult
    {
        $r = new PvResult();
        $doc = 'ARCHITECTURE' . '.md';
        $sign = "\u{00A7}";
        foreach ($c->files() as $p) {
            if (PvU::isLegacy($p) || PvU::isBinaryData($p)) {
                continue;
            }
            $s = $c->read($p);
            if ($s === null || $s === '' || PvU::isBinary($s)) {
                continue;
            }
            $li = new PvLineIndex($s);
            foreach (PvU::allOffsets($s, $doc) as $off) {
                if (substr($s, $off, strlen($doc)) === $doc && !self::silenced($s, $li->line($off))) {
                    $r->add('localref', $p, $li->line($off), 'mentions the local-only planning document');
                }
            }
            $off = 0;
            while (($pos = strpos($s, $sign, $off)) !== false) {
                if (!self::silenced($s, $li->line($pos))) {
                    $r->add('localref', $p, $li->line($pos), 'contains the section sign character');
                }
                $off = $pos + 1;
            }
        }
        return $r;
    }

    // ---------------------------------------------------------------- private

    /** @return list<string> */
    public static function readNames(?string $file): array
    {
        if ($file === null || $file === '') {
            return [];
        }
        if (!is_file($file)) {
            throw new PvError("names file not found: $file");
        }
        $out = [];
        foreach (PvU::lines((string) file_get_contents($file)) as $l) {
            $t = trim($l);
            if ($t !== '' && $t[0] !== '#') {
                $out[] = $t;
            }
        }
        return $out;
    }

    public static function privateData(PvCtx $c): PvResult
    {
        $r = new PvResult();
        $hosts = [];
        foreach ((array) $c->opt('host', []) as $h) {
            foreach (explode(',', (string) $h) as $one) {
                if (trim($one) !== '') {
                    $hosts[] = trim($one);
                }
            }
        }
        $names = self::readNames($c->opt('names'));
        if ($hosts === []) {
            $r->notes[] = 'no --host given: the host name is not checked';
        }
        if ($names === []) {
            $r->notes[] = 'no --names given: personal names are not checked';
        }
        $emailExempt = [];
        foreach ((array) $c->opt('email-exempt', []) as $g) {
            $emailExempt[] = PvReuse::glob((string) $g);
        }
        $baseline = $c->opt('baseline');
        $copyrightAllowed = [];
        if ($names !== []) {
            foreach (['LICENSE', 'NOTICE'] as $f) {
                $allow = null;
                if (is_string($baseline) && $baseline !== '') {
                    [$code, $out] = PvU::git($c->root, ['show', $baseline . ':' . $f]);
                    if ($code !== 0) {
                        throw new PvError("cannot read $f from baseline '$baseline'");
                    }
                    $allow = [];
                    foreach (PvU::lines($out) as $l) {
                        $allow[trim($l)] = true;
                    }
                }
                $copyrightAllowed[$f] = $allow;
            }
        }
        foreach ($c->files() as $p) {
            $legacy = PvU::isLegacy($p);
            if (PvU::isThirdParty($p) || PvU::isCiTools($p) || PvU::isBinaryData($p)) {
                continue;
            }
            $s = $c->read($p);
            if ($s === null || $s === '' || PvU::isBinary($s)) {
                continue;
            }
            $li = new PvLineIndex($s);
            $community = false;
            foreach (self::COMMUNITY_EXEMPT as $e) {
                if ($p === $e || (str_ends_with($e, '/') && str_starts_with($p, $e))) {
                    $community = true;
                }
            }
            foreach ($emailExempt as $re) {
                if (preg_match($re, $p) === 1) {
                    $community = true;
                }
            }
            $report = static function (int $off, string $msg) use ($r, $p, $li, $s): void {
                if (!self::silenced($s, $li->line($off))) {
                    $r->add('private', $p, $li->line($off), $msg);
                }
            };
            if (!$community && preg_match_all(self::RE_EMAIL, $s, $m, PREG_OFFSET_CAPTURE) > 0) {
                foreach ($m[0] as [, $off]) {
                    $report((int) $off, 'e-mail address');
                }
            }
            $patterns = [
                [self::RE_WIN_USERS, 'Windows user profile path'],
                [self::RE_HOME, 'Linux home directory path'],
                [self::RE_USERS, 'macOS home directory path'],
                [self::RE_NPC, 'local tool directory path'],
            ];
            foreach ($patterns as [$re, $what]) {
                if (preg_match_all($re, $s, $m, PREG_OFFSET_CAPTURE) > 0) {
                    foreach ($m[0] as [, $off]) {
                        $report((int) $off, $what);
                    }
                }
            }
            foreach (['AppData' => 'AppData directory name', 'scratchpad' => 'scratchpad directory name'] as $needle => $what) {
                foreach (PvU::allOffsets($s, $needle) as $off) {
                    $report($off, $what);
                }
            }
            foreach ($hosts as $h) {
                foreach (PvU::allOffsets($s, $h) as $off) {
                    $report($off, 'local host name');
                }
            }
            if ($legacy || $community || $names === []) {
                continue;
            }
            foreach ($names as $k => $n) {
                foreach (PvU::allOffsets($s, $n) as $off) {
                    $ln = $li->line($off);
                    if (array_key_exists($p, $copyrightAllowed)) {
                        $line = PvU::lines($s)[$ln - 1] ?? '';
                        $allow = $copyrightAllowed[$p];
                        if (preg_match(self::RE_COPYRIGHT_LINE, $line) === 1 && ($allow === null || isset($allow[trim($line)]))) {
                            continue;
                        }
                    }
                    $report($off, 'personal name from the names list (entry ' . ($k + 1) . ')');
                }
            }
        }
        return $r;
    }

    // -------------------------------------------------------- legacy-isolation

    public static function legacyIsolation(PvCtx $c): PvResult
    {
        $r = new PvResult();
        foreach ($c->files() as $p) {
            if (PvU::isLegacy($p)) {
                continue;
            }
            $base = basename($p);
            $isBuild = in_array($base, ['config.m4', 'config.w32', 'CMakeLists.txt'], true)
                || (str_starts_with($p, 'cmake/') && str_ends_with($p, '.cmake'))
                || str_ends_with($p, '.cmake');
            $isSource = preg_match('~^(src|tests|tools)/~', $p) === 1;
            if (!$isBuild && !$isSource) {
                continue;
            }
            $s = $c->read($p);
            if ($s === null || $s === '' || PvU::isBinary($s)) {
                continue;
            }
            foreach (PvU::lines($s) as $i => $l) {
                if (preg_match('/provenance-allow:[ \t]*\S/', $l) === 1) {
                    continue;
                }
                if ($isBuild && preg_match('~legacy[/\\\\]~i', $l) === 1) {
                    $r->add('legacy-isolation', $p, $i + 1, 'build file refers to legacy/');
                } elseif ($isSource && preg_match('~^\s*#\s*include\s*[<"][^>"]*legacy[/\\\\]~', $l) === 1) {
                    $r->add('legacy-isolation', $p, $i + 1, 'include of a header under legacy/');
                }
            }
        }
        return $r;
    }

    // ---------------------------------------------------------------- actions

    public static function actions(PvCtx $c): PvResult
    {
        $r = new PvResult();
        $any = false;
        foreach ($c->files() as $p) {
            if (preg_match('~^\.github/workflows/[^/]+\.ya?ml$~', $p) !== 1) {
                continue;
            }
            $any = true;
            $s = $c->read($p);
            if ($s === null) {
                continue;
            }
            foreach (PvU::lines($s) as $i => $l) {
                if (preg_match('~^\s*(?:-\s+)*uses\s*:\s*(.*)$~', $l, $m) !== 1
                    || preg_match('/provenance-allow:[ \t]*\S/', $l) === 1) {
                    continue;
                }
                $v = trim($m[1]);
                if (preg_match('~^(?:"([^"]*)"|\'([^\']*)\'|([^\s#]+))\s*(?:#\s*(.*))?$~', $v, $mm) !== 1) {
                    $r->add('actions', $p, $i + 1, 'cannot parse the uses: value');
                    continue;
                }
                $ref = $mm[1] !== '' ? $mm[1] : ($mm[2] !== '' ? $mm[2] : ($mm[3] ?? ''));
                $tag = trim($mm[4] ?? '');
                if (str_starts_with($ref, './')) {
                    continue;
                }
                if (str_starts_with($ref, 'docker://')) {
                    if (preg_match('~^docker://\S+@sha256:[0-9a-f]{64}$~', $ref) !== 1) {
                        $r->add('actions', $p, $i + 1, 'docker reference is not pinned by @sha256:<64 hex>');
                    }
                    continue;
                }
                if (preg_match('~^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[^@\s]+)?@[0-9a-f]{40}$~', $ref) !== 1) {
                    $r->add('actions', $p, $i + 1, 'action is not pinned as owner/repo[/path]@<40 hex>');
                } elseif ($tag === '') {
                    $r->add('actions', $p, $i + 1, 'pinned action needs a trailing "# <tag>" comment');
                }
            }
        }
        if (!$any) {
            $r->notes[] = 'no workflow files';
        }
        return $r;
    }

    // --------------------------------------------------------------- generator

    /** @return array{0:int,1:string,2:string} */
    private static function phpRun(PvCtx $c, array $args): array
    {
        $php = (string) $c->opt('php', PHP_BINARY);
        return PvU::run(array_merge([$php], $args), $c->root);
    }

    public static function generator(PvCtx $c): PvResult
    {
        if (!is_dir($c->abs('tools/codegen'))) {
            return PvResult::skipped('tools/codegen/ is absent');
        }
        $r = new PvResult();
        $gen = $c->abs('tools/codegen/generate.php');
        if (!is_file($gen)) {
            $r->add('generator', 'tools/codegen/generate.php', 0, 'missing');
        } else {
            [$code, $out, $err] = self::phpRun($c, [$gen, '--check']);
            if ($code !== 0) {
                $r->add('generator', 'tools/codegen/generate.php', 0, "--check failed with status $code: " . self::firstLine($out . $err));
            }
        }
        $tokens = ['proc_open', 'shell_exec', 'exec(', 'system(', 'passthru', 'popen', 'curl_', 'http://', 'https://'];
        foreach ($c->files() as $p) {
            if ($p !== 'tools/codegen/generate.php'
                && !str_starts_with($p, 'tools/codegen/src/') && !str_starts_with($p, 'tools/codegen/templates/')) {
                continue;
            }
            $s = $c->read($p);
            if ($s === null || PvU::isBinary($s)) {
                continue;
            }
            $li = new PvLineIndex($s);
            foreach ($tokens as $t) {
                foreach (PvU::allOffsets($s, $t) as $off) {
                    if (!self::silenced($s, $li->line($off))) {
                        $r->add('generator', $p, $li->line($off), "generator must stay offline and process-free: '$t'");
                    }
                }
            }
        }
        return $r;
    }

    private static function firstLine(string $s): string
    {
        $s = trim($s);
        $nl = strpos($s, "\n");
        return $nl === false ? $s : substr($s, 0, $nl);
    }

    // ----------------------------------------------------------------- arginfo

    public static function arginfo(PvCtx $c): PvResult
    {
        $script = $c->abs('tools/stub/gen_arginfo.php');
        if (!is_file($script)) {
            return PvResult::skipped('tools/stub/gen_arginfo.php is absent');
        }
        if (!is_file($c->abs('stubs/numpower.stub.php'))) {
            return PvResult::skipped('stubs/numpower.stub.php is absent');
        }
        $r = new PvResult();
        [$code, $out, $err] = self::phpRun($c, [$script, '--check']);
        if ($code !== 0) {
            $r->add('arginfo', 'src/php/numpower_arginfo.h', 0, "gen_arginfo.php --check failed with status $code: " . self::firstLine($out . $err));
        }
        return $r;
    }

    // -------------------------------------------------------------------- phpt

    public static function phpt(PvCtx $c): PvResult
    {
        $dir = $c->abs('tests/phpt');
        if (!is_dir($dir)) {
            return PvResult::skipped('tests/phpt/ is absent');
        }
        return self::runChecker($c, 'phpt', 'check_phpt.php', [$dir, '--root', $c->root]);
    }

    /**
     * Run a sibling checker script. Status 0 is clean, 1 carries findings (one per output line), anything else is a tool error.
     *
     * @param list<string> $args
     */
    private static function runChecker(PvCtx $c, string $rule, string $script, array $args): PvResult
    {
        $file = __DIR__ . '/' . $script;
        if (!is_file($file)) {
            throw new PvError("$script is missing next to provenance.php");
        }
        $r = new PvResult();
        [$code, $out, $err] = self::phpRun($c, array_merge([$file], $args));
        if ($code === 0) {
            return $r;
        }
        if ($code !== 1) {
            throw new PvError("$script failed (status $code): " . self::firstLine($err . "\n" . $out));
        }
        foreach (PvU::lines(trim($out)) as $l) {
            if ($l !== '') {
                $r->findings[] = new PvFinding('', '', 0, $l);
            }
        }
        if ($r->findings === []) {
            $r->add($rule, '', 0, "$script reported findings without details");
        }
        return $r;
    }

    // ------------------------------------------------------------ similarity

    public static function similarity(PvCtx $c): PvResult
    {
        return self::delegate($c, 'similarity', 'similarity.php', ['--numpy-src' => 'numpy-src']);
    }

    public static function scancode(PvCtx $c): PvResult
    {
        return self::delegate($c, 'scancode', 'scancode_gate.php', ['--scancode-json' => 'scancode-json']);
    }

    /**
     * @param array<string,string> $required script option => provenance option
     */
    private static function delegate(PvCtx $c, string $rule, string $script, array $required): PvResult
    {
        $args = ['--root', $c->root];
        foreach ($required as $flag => $opt) {
            $v = $c->opt($opt);
            if (!is_string($v) || $v === '') {
                $msg = '--' . $opt . ' is required for ' . $rule;
                if ($c->opt('_explicit_' . $rule, false)) {
                    throw new PvError($msg);
                }
                return PvResult::skipped($msg . ' (CI only)');
            }
            $args[] = $flag;
            $args[] = $v;
        }
        return self::runChecker($c, $rule, $script, $args);
    }

    // ------------------------------------------------------------------ jscpd

    /** Default window for cross-tree clone detection (the tuned value, see docs/spec/build.md#open-checks). */
    public const JSCPD_MIN_TOKENS = 30;

    /**
     * @param array<string,mixed> $report decoded jscpd JSON report
     * @param array<string,string> $trees tree name => absolute directory (no trailing slash)
     * @return list<array{0:string,1:int,2:string,3:string,4:int,5:int}> src file, start line, other tree, other file, lines, tokens
     */
    public static function jscpdCross(array $report, array $trees, string $cwd): array
    {
        $classify = static function (string $name) use ($trees, $cwd): array {
            $n = PvU::norm($name);
            if (str_starts_with($n, '//?/')) {
                $n = substr($n, 4);
            }
            if (!str_starts_with($n, '/') && preg_match('~^[A-Za-z]:/~', $n) !== 1) {
                $n = rtrim(PvU::norm($cwd), '/') . '/' . $n;
            }
            foreach ($trees as $tn => $dir) {
                $d = rtrim(PvU::norm($dir), '/') . '/';
                if (strncasecmp($n, $d, strlen($d)) === 0) {
                    return [$tn, substr($n, strlen($d))];
                }
            }
            return ['', $n];
        };
        $out = [];
        foreach ($report['duplicates'] ?? [] as $d) {
            $a = $d['firstFile'] ?? null;
            $b = $d['secondFile'] ?? null;
            if (!is_array($a) || !is_array($b) || !isset($a['name'], $b['name'])) {
                continue;
            }
            [$ta, $fa] = $classify((string) $a['name']);
            [$tb, $fb] = $classify((string) $b['name']);
            if ($ta === $tb || $ta === '' || $tb === '' || ($ta !== 'src' && $tb !== 'src')) {
                continue;
            }
            $srcFirst = $ta === 'src';
            $src = $srcFirst ? $fa : $fb;
            $srcLine = (int) (($srcFirst ? $a : $b)['start'] ?? 0);
            $other = $srcFirst ? [$tb, $fb] : [$ta, $fa];
            $out[] = [$src, $srcLine, $other[0], $other[1], (int) ($d['lines'] ?? 0), (int) ($d['tokens'] ?? 0)];
        }
        return $out;
    }

    public static function jscpd(PvCtx $c): PvResult
    {
        $bin = $c->opt('jscpd');
        if (!is_string($bin) || $bin === '') {
            if ($c->opt('_explicit_jscpd', false)) {
                throw new PvError('--jscpd <bin> is required for jscpd');
            }
            return PvResult::skipped('--jscpd <bin> not given');
        }
        $min = (int) $c->opt('min-tokens', (string) self::JSCPD_MIN_TOKENS);
        if ($min < 5) {
            throw new PvError('--min-tokens must be at least 5');
        }
        $trees = [];
        foreach (['src', 'legacy'] as $t) {
            if (is_dir($c->abs($t))) {
                $trees[$t] = $c->abs($t);
            }
        }
        $numpy = $c->opt('numpy-src');
        if (is_string($numpy) && $numpy !== '') {
            if (!is_dir($numpy)) {
                throw new PvError("--numpy-src directory not found: $numpy");
            }
            $trees['numpy'] = rtrim(PvU::norm((string) realpath($numpy)), '/');
        }
        $r = new PvResult();
        if (!isset($trees['src'])) {
            $r->notes[] = 'no src/ directory: nothing to compare';
            return $r;
        }
        if (count($trees) < 2) {
            $r->notes[] = 'no tree to compare src/ against';
            return $r;
        }
        $reportDir = $c->opt('report-dir');
        $made = false;
        if (is_string($reportDir) && $reportDir !== '') {
            $outDir = rtrim(PvU::norm($reportDir), '/') . '/jscpd';
        } else {
            $outDir = sys_get_temp_dir() . '/pvjscpd' . bin2hex(random_bytes(4));
            $made = true;
        }
        if (!is_dir($outDir) && !mkdir($outDir, 0777, true) && !is_dir($outDir)) {
            throw new PvError("cannot create $outDir");
        }
        $cmd = [
            $bin, '--min-tokens', (string) $min, '--reporters', 'json', '--silent', '--output', $outDir,
            '--absolute', '--format', 'c', '--formats-exts', 'c:c,h,src', '--ignore', '**/numpower_arginfo.h',
        ];
        $cfg = $c->abs('tools/ci/jscpd.json');
        if (is_file($cfg)) {
            $cmd[] = '--config';
            $cmd[] = $cfg;
        }
        foreach ($trees as $dir) {
            $cmd[] = $dir;
        }
        try {
            [$code, $out, $err] = PvU::run($cmd, $c->root);
            $rep = $outDir . '/jscpd-report.json';
            if ($code !== 0 || !is_file($rep)) {
                throw new PvError("jscpd failed (status $code): " . self::firstLine($err . "\n" . $out));
            }
            $json = json_decode((string) file_get_contents($rep), true);
            if (!is_array($json)) {
                throw new PvError('jscpd report is not valid JSON');
            }
            $clones = self::jscpdCross($json, $trees, $c->root);
            foreach ($clones as [$src, $line, $tree, $file, $lines, $tokens]) {
                $r->add('jscpd', 'src/' . $src, $line, "clone of $tree/$file ($lines lines, $tokens tokens, min-tokens $min)");
            }
            $r->notes[] = 'compared trees: ' . implode(', ', array_keys($trees)) . "; min-tokens $min; "
                . count($json['duplicates'] ?? []) . ' clone(s) in total, ' . count($clones) . ' across trees';
        } finally {
            if ($made) {
                foreach (glob($outDir . '/*') ?: [] as $f) {
                    @unlink($f);
                }
                @rmdir($outDir);
            }
        }
        return $r;
    }

    // ----------------------------------------------------------------- archive

    /** Release archives must not contain these trees. */
    public const ARCHIVE_FORBIDDEN = [
        'legacy', 'benchmarks', 'tools/third_party', 'tools/ci', 'tools/dev', 'tests/spike', '.clusterfuzzlite',
    ];

    /** @return list<string> member names of a tar file (ustar, pax and GNU long names) */
    public static function tarNames(string $file): array
    {
        $fh = fopen($file, 'rb');
        if ($fh === false) {
            throw new PvError("cannot open $file");
        }
        $names = [];
        $pending = null;
        $zero = 0;
        while (true) {
            $h = fread($fh, 512);
            if ($h === false || strlen($h) < 512) {
                break;
            }
            if (trim($h, "\0") === '') {
                if (++$zero >= 2) {
                    break;
                }
                continue;
            }
            $zero = 0;
            $name = rtrim(substr($h, 0, 100), "\0");
            $prefix = rtrim(substr($h, 345, 155), "\0");
            $size = (int) octdec(trim(substr($h, 124, 12), "\0 "));
            $type = $h[156];
            $padded = (int) (intdiv($size + 511, 512) * 512);
            if ($type === 'x' || $type === 'g' || $type === 'L') {
                $data = $padded > 0 ? (string) fread($fh, $padded) : '';
                $data = substr($data, 0, $size);
                if ($type === 'x') {
                    $pos = 0;
                    while ($pos < strlen($data)) {
                        $sp = strpos($data, ' ', $pos);
                        if ($sp === false) {
                            break;
                        }
                        $len = (int) substr($data, $pos, $sp - $pos);
                        if ($len <= 0) {
                            break;
                        }
                        $rec = substr($data, $sp + 1, $len - ($sp - $pos) - 2);
                        if (str_starts_with($rec, 'path=')) {
                            $pending = substr($rec, 5);
                        }
                        $pos += $len;
                    }
                } elseif ($type === 'L') {
                    $pending = rtrim($data, "\0");
                }
                continue;
            }
            $full = $pending ?? (($prefix !== '' && substr($h, 257, 5) === 'ustar') ? $prefix . '/' . $name : $name);
            $pending = null;
            $names[] = PvU::norm($full);
            if ($padded > 0) {
                fseek($fh, $padded, SEEK_CUR);
            }
        }
        fclose($fh);
        return $names;
    }

    public static function archive(PvCtx $c): PvResult
    {
        $tree = (string) $c->opt('tree', 'HEAD');
        if (!$c->hasGit()) {
            throw new PvError('archive needs a git repository');
        }
        $tmp = tempnam(sys_get_temp_dir(), 'pvtar');
        if ($tmp === false) {
            throw new PvError('cannot create a temporary file');
        }
        try {
            $errf = tempnam(sys_get_temp_dir(), 'pvte');
            $spec = [0 => ['pipe', 'r'], 1 => ['file', $tmp, 'wb'], 2 => ['file', (string) $errf, 'w']];
            $pipes = [];
            $proc = @proc_open(['git', '-C', $c->root, 'archive', '--format=tar', $tree], $spec, $pipes);
            if (!is_resource($proc)) {
                throw new PvError('cannot start git');
            }
            fclose($pipes[0]);
            $code = proc_close($proc);
            $err = (string) @file_get_contents((string) $errf);
            @unlink((string) $errf);
            if ($code !== 0) {
                throw new PvError("git archive $tree failed: " . self::firstLine($err));
            }
            $r = new PvResult();
            $count = 0;
            foreach (self::tarNames($tmp) as $n) {
                $count++;
                $m = rtrim($n, '/');
                foreach (self::ARCHIVE_FORBIDDEN as $f) {
                    if ($m === $f || str_starts_with($m, $f . '/')) {
                        $r->add('archive', $n, 0, "must not be in the release archive of '$tree' (check export-ignore in .gitattributes)");
                        break;
                    }
                }
            }
            $r->notes[] = "archive of '$tree' lists $count entries";
            return $r;
        } finally {
            @unlink($tmp);
        }
    }
}

/** Command line front end. */
final class PvMain
{
    /** @var list<string> subcommands run by "all", in order */
    public const ALL = [
        'headers', 'manifest', 'bans', 'localref', 'private', 'jscpd', 'similarity', 'scancode',
        'generator', 'legacy-isolation', 'archive', 'arginfo', 'actions', 'phpt',
    ];

    private const VALUE_OPTS = [
        'root', 'names', 'baseline', 'jscpd', 'numpy-src', 'min-tokens', 'scancode-json', 'report-dir',
        'php', 'blocklist', 'tree',
    ];
    private const REPEAT_OPTS = ['host', 'email-exempt'];

    public static function usage(): string
    {
        return <<<'TXT'
usage: php tools/ci/provenance.php <subcommand>... [options]
       php tools/ci/provenance.php --self-test

subcommands:
  headers manifest bans localref private jscpd similarity scancode generator
  legacy-isolation archive [<tree-ish>] arginfo actions phpt all

options:
  --root <dir>            repository root (default: the repository that holds this script)
  --host <name>           local host name to look for (repeatable)
  --names <file>          personal names, one per line (a local file that is never committed)
  --baseline <tree-ish>   only copyright lines that already exist there may carry a name
  --email-exempt <glob>   extra paths that may hold an e-mail address (repeatable)
  --jscpd <bin>           jscpd executable (pinned by the caller)
  --min-tokens <n>        jscpd clone size (default 30)
  --numpy-src <dir>       checkout used by jscpd and similarity (CI only)
  --scancode-json <file>  ScanCode JSON report (CI only)
  --tree <tree-ish>       tree checked by archive (default HEAD)
  --report-dir <dir>      write one report file per subcommand there
  --php <bin>             PHP used to run sibling scripts (default: this PHP)
  --blocklist <file>      phrase blocklist (default tools/ci/phrase-blocklist.txt)
  --strict                treat a skipped subcommand as a failure
  --quiet                 print findings and the summary only
  --self-test             run the built-in self test

a line-based finding is silenced by "provenance-allow: <reason>" on the same line (reviewer sign-off)
exit status: 0 clean, 1 findings, 2 usage or tool error
TXT;
    }

    /**
     * @param list<string> $argv
     * @return array{0:list<string>,1:array<string,mixed>}
     */
    public static function parse(array $argv): array
    {
        $subs = [];
        $opt = [];
        $n = count($argv);
        for ($i = 1; $i < $n; $i++) {
            $a = $argv[$i];
            if (str_starts_with($a, '--')) {
                $name = substr($a, 2);
                $val = null;
                if (($eq = strpos($name, '=')) !== false) {
                    $val = substr($name, $eq + 1);
                    $name = substr($name, 0, $eq);
                }
                if (in_array($name, self::VALUE_OPTS, true) || in_array($name, self::REPEAT_OPTS, true)) {
                    if ($val === null) {
                        if ($i + 1 >= $n) {
                            throw new PvError("option --$name needs a value");
                        }
                        $val = $argv[++$i];
                    }
                    if (in_array($name, self::REPEAT_OPTS, true)) {
                        $opt[$name][] = $val;
                    } else {
                        $opt[$name] = $val;
                    }
                } elseif (in_array($name, ['strict', 'quiet', 'self-test', 'help'], true)) {
                    $opt[$name] = true;
                } else {
                    throw new PvError("unknown option --$name");
                }
                continue;
            }
            $known = array_merge(self::ALL, ['all']);
            if (in_array($a, $known, true)) {
                $subs[] = $a;
            } elseif ($subs !== [] && end($subs) === 'archive' && !isset($opt['tree'])) {
                $opt['tree'] = $a;
            } else {
                throw new PvError("unknown subcommand '$a'");
            }
        }
        return [$subs, $opt];
    }

    public static function dispatch(string $sub, PvCtx $c): PvResult
    {
        return match ($sub) {
            'headers' => PvChecks::headers($c),
            'manifest' => PvChecks::manifest($c),
            'bans' => PvChecks::bans($c),
            'localref' => PvChecks::localref($c),
            'private' => PvChecks::privateData($c),
            'jscpd' => PvChecks::jscpd($c),
            'similarity' => PvChecks::similarity($c),
            'scancode' => PvChecks::scancode($c),
            'generator' => PvChecks::generator($c),
            'legacy-isolation' => PvChecks::legacyIsolation($c),
            'archive' => PvChecks::archive($c),
            'arginfo' => PvChecks::arginfo($c),
            'actions' => PvChecks::actions($c),
            'phpt' => PvChecks::phpt($c),
            default => throw new PvError("unknown subcommand '$sub'"),
        };
    }

    /** @param list<string> $argv */
    public static function main(array $argv): int
    {
        try {
            [$subs, $opt] = self::parse($argv);
            if (isset($opt['help'])) {
                echo self::usage(), "\n";
                return 0;
            }
            if (isset($opt['self-test'])) {
                return PvSelfTest::run();
            }
            if ($subs === []) {
                fwrite(STDERR, self::usage() . "\n");
                return 2;
            }
            $root = isset($opt['root']) ? (string) $opt['root'] : dirname(__DIR__, 2);
            $real = realpath($root);
            if ($real === false || !is_dir($real)) {
                throw new PvError("root directory not found: $root");
            }
            $ctx = new PvCtx($real, $opt);
            $explicit = $subs;
            if (in_array('all', $subs, true)) {
                $subs = self::ALL;
                $explicit = [];
            }
            foreach ($explicit as $e) {
                $ctx->opt['_explicit_' . $e] = true;
            }
            $strict = isset($opt['strict']);
            $quiet = isset($opt['quiet']);
            $reportDir = isset($opt['report-dir']) ? rtrim(PvU::norm((string) $opt['report-dir']), '/') : null;
            if ($reportDir !== null && !is_dir($reportDir) && !mkdir($reportDir, 0777, true) && !is_dir($reportDir)) {
                throw new PvError("cannot create report dir $reportDir");
            }
            $status = 0;
            $summary = [];
            foreach ($subs as $s) {
                echo "== $s ==\n";
                try {
                    $res = self::dispatch($s, $ctx);
                } catch (PvError $e) {
                    echo "$s: ERROR " . $e->getMessage() . "\n";
                    $summary[] = "$s: error";
                    $status = max($status, 2);
                    continue;
                }
                $lines = [];
                foreach ($res->findings as $f) {
                    $lines[] = $f->render();
                }
                foreach ($lines as $l) {
                    echo $l, "\n";
                }
                if (!$quiet) {
                    foreach ($res->notes as $note) {
                        echo "  note: $note\n";
                    }
                }
                if ($reportDir !== null) {
                    file_put_contents($reportDir . '/' . $s . '.txt', implode("\n", $lines) . ($lines === [] ? '' : "\n"));
                }
                if ($res->skip !== null) {
                    echo "$s: SKIP ({$res->skip})\n";
                    $summary[] = "$s: skip";
                    if ($strict) {
                        echo "$s: FAIL (skipped under --strict)\n";
                        $status = max($status, 1);
                    }
                } elseif ($res->findings !== []) {
                    echo "$s: FAIL (" . count($res->findings) . " finding(s))\n";
                    $summary[] = "$s: fail";
                    $status = max($status, 1);
                } else {
                    echo "$s: OK\n";
                    $summary[] = "$s: ok";
                }
            }
            echo "summary: " . implode('; ', $summary) . "\n";
            return $status;
        } catch (PvError $e) {
            fwrite(STDERR, 'provenance.php: ' . $e->getMessage() . "\n");
            return 2;
        }
    }
}

/** Built-in self test: every seeded violation must be reported, every clean control must pass. */
final class PvSelfTest
{
    private int $pass = 0;
    private int $fail = 0;
    private string $tmp;
    private int $seq = 0;

    public static function run(): int
    {
        $t = new self();
        return $t->go();
    }

    private function __construct()
    {
        $this->tmp = PvU::norm(sys_get_temp_dir()) . '/pvself' . bin2hex(random_bytes(4));
        mkdir($this->tmp, 0777, true);
    }

    private static function rmrf(string $d): void
    {
        if (!is_dir($d)) {
            return;
        }
        foreach (scandir($d) ?: [] as $e) {
            if ($e === '.' || $e === '..') {
                continue;
            }
            $p = $d . '/' . $e;
            if (is_dir($p) && !is_link($p)) {
                self::rmrf($p);
            } else {
                @chmod($p, 0666);
                @unlink($p);
            }
        }
        @rmdir($d);
    }

    private static function hc(string $license = 'MIT'): string
    {
        return "/*\n * SPDX-License-Identifier: $license\n * SPDX-FileCopyrightText: 2026 The Example Team\n"  // provenance-allow: self-test fixture, foreign holder text on purpose
            . " * Provenance: original        Spec: none\n * References: none\n */\n";
    }

    private static function hash(string $license = 'MIT'): string
    {
        return "# SPDX-License-Identifier: $license\n# SPDX-FileCopyrightText: 2026 The Example Team\n"  // provenance-allow: self-test fixture, foreign holder text on purpose
            . "# Provenance: original        Spec: none\n# References: none\n";
    }

    private static function phpt(string $desc, string $file = "echo 1;\ngc_collect_cycles();\nvar_dump(\\NumPower\\Debug\\liveObjects());\n", string $expect = "int(1)\nint(0)\n"): string
    {
        return "--TEST--\nsample\n--DESCRIPTION--\n$desc--FILE--\n<?php\n$file--EXPECT--\n$expect";
    }

    private static function descOk(): string
    {
        return "SPDX-License-Identifier: MIT\nSPDX-FileCopyrightText: 2026 The Example Team\nProvenance: original        Spec: none\nReferences: none\n";  // provenance-allow: self-test fixture, foreign holder text on purpose
    }

    /** @return array<string,string> */
    private static function base(): array
    {
        $reuse = "version = 1\n\n"
            . "[[annotations]]\npath = [\"**/*.md\", \"**/*.json\", \"**/*.jsonl\"]\n"
            . "SPDX-FileCopyrightText = \"2026 The Example Team\"\nSPDX-License-Identifier = \"MIT\"\n\n"  // provenance-allow: self-test fixture, foreign holder text on purpose
            . "[[annotations]]\npath = [\n  \"tests/fuzz/corpus/**\",\n  \"tests/fuzz/regressions/**\", # trailing comment\n  \"src/php/numpower_arginfo.h\",\n]\n"
            . "SPDX-FileCopyrightText = \"2026 The Example Team\"\nSPDX-License-Identifier = \"MIT\"\n\n"  // provenance-allow: self-test fixture, foreign holder text on purpose
            . "[[annotations]]\npath = [\"NOTICE\", \"LICENSE\"]\nprecedence = \"override\"\n"
            . "SPDX-FileCopyrightText = \"2026 The Example Team\"\nSPDX-License-Identifier = \"MIT\"\n\n"  // provenance-allow: self-test fixture, foreign holder text on purpose
            . "[[annotations]]\npath = \"tools/third_party/lib/*\"\nprecedence = \"override\"\n"
            . "SPDX-FileCopyrightText = \"Lib authors\"\nSPDX-License-Identifier = \"BSD-3-Clause\"\n";  // provenance-allow: self-test fixture, foreign holder and license text on purpose
        return [
            'REUSE.toml' => $reuse,
            'LICENSE' => "MIT License\n\nCopyright (c) 2023 The Example Team\nCopyright (c) 2023 Zed Quux\n\nPermission is granted.\n",  // provenance-allow: self-test fixture, foreign holder text on purpose
            'NOTICE' => "Example. Copyright (c) 2023-2026 The Example Team, Zed Quux. MIT License (see LICENSE).\nSecond line.\n",  // provenance-allow: self-test fixture, foreign holder text on purpose
            'README.md' => "# Readme\n",
            'src/core/a.c' => self::hc() . "int a;\n",
            'stubs/x.php' => "<?php\n" . self::hc() . "function f(): void {}\n",
            'tests/phpt/a.phpt' => self::phpt(self::descOk()),
            'data/a.json' => "{}\n",
            'tests/fuzz/corpus/c1' => "\0\1\2",
            'src/php/numpower_arginfo.h' => "/* generated */\n",
            'tools/third_party/lib/f.txt' => "third party text\n",
            'third_party/skip.c' => "int no_header;\n",
            'legacy/old.c' => "int old;\n",
        ];
    }

    /**
     * @param array<string,string|null> $files overrides and additions (null deletes)
     * @param array<string,mixed> $opt
     */
    private function make(array $files, array $opt = [], bool $git = false): PvCtx
    {
        $dir = $this->tmp . '/c' . (++$this->seq);
        mkdir($dir, 0777, true);
        $all = array_merge(self::base(), $files);
        foreach ($opt as $k => $v) {
            if ($v === '__LIST__') {
                $opt[$k] = $dir . '/tools/ci/list.txt';
            }
        }
        foreach ($all as $p => $content) {
            if ($content === null) {
                continue;
            }
            $f = $dir . '/' . $p;
            if (!is_dir(dirname($f))) {
                mkdir(dirname($f), 0777, true);
            }
            file_put_contents($f, $content);
        }
        if ($git) {
            PvU::git($dir, ['init', '-q']);
        }
        return new PvCtx($dir, $opt);
    }

    /**
     * @param array<string,string|null> $files
     * @param array<string,mixed> $opt
     * @param string $expect "pass", "skip" or the repo path that must appear in a finding
     */
    private function case(string $label, string $sub, array $files, string $expect, array $opt = [], bool $git = false): void
    {
        try {
            $ctx = $this->make($files, $opt, $git);
            if (!array_key_exists('_explicit_' . $sub, $ctx->opt)) {
                $ctx->opt['_explicit_' . $sub] = true;
            }
            $res = PvMain::dispatch($sub, $ctx);
            $got = 'pass';
            if ($res->skip !== null) {
                $got = 'skip';
            } elseif ($res->findings !== []) {
                $got = 'fail';
            }
            $ok = false;
            if ($expect === 'pass' || $expect === 'skip' || $expect === 'fail') {
                $ok = $got === $expect;
            } elseif ($got === 'fail') {
                foreach ($res->findings as $f) {
                    if ($f->path === $expect) {
                        $ok = true;
                    }
                }
            }
            $why = '';
            if (!$ok) {
                $why = ' (got ' . $got . ($res->findings !== [] ? ': ' . $res->findings[0]->render() : '') . ')';
            }
            $this->report($ok, "$sub: $label$why");
        } catch (Throwable $e) {
            $this->report(false, "$sub: $label (exception " . $e->getMessage() . ')');
        }
    }

    private function report(bool $ok, string $msg): void
    {
        if ($ok) {
            $this->pass++;
        } else {
            $this->fail++;
            echo "FAIL $msg\n";
        }
    }

    private function go(): int
    {
        try {
            $this->headerCases();
            $this->manifestCases();
            $this->banCases();
            $this->localrefCases();
            $this->privateCases();
            $this->isolationCases();
            $this->actionCases();
            $this->generatorCases();
            $this->allowCases();
            $this->misc();
            $this->archiveCases();
        } finally {
            self::rmrf($this->tmp);
        }
        echo "provenance self-test: {$this->pass} passed, {$this->fail} failed\n";
        return $this->fail === 0 ? 0 : 1;
    }

    private function headerCases(): void
    {
        $h = self::hc();
        $this->case('clean tree passes', 'headers', [], 'pass');
        $this->case('no header at all', 'headers', ['src/core/b.c' => "int b;\n"], 'src/core/b.c');
        $this->case('wrong license', 'headers', ['src/core/b.c' => self::hc('Apache-2.0') . "int b;\n"], 'src/core/b.c');
        $this->case('missing copyright line', 'headers', ['tools/x.sh' => "# SPDX-License-Identifier: MIT\n# Provenance: original\n"], 'tools/x.sh');
        $this->case('missing provenance line', 'headers', ['tools/x.sh' => "# SPDX-License-Identifier: MIT\n# SPDX-FileCopyrightText: 2026 The Example Team\n"], 'tools/x.sh');  // provenance-allow: self-test fixture, foreign holder text on purpose
        $this->case('empty provenance value', 'headers', ['tools/x.sh' => "# SPDX-License-Identifier: MIT\n# SPDX-FileCopyrightText: 2026 The Example Team\n# Provenance:\n"], 'tools/x.sh');  // provenance-allow: self-test fixture, foreign holder text on purpose
        $this->case('comment-style headers of every kind', 'headers', ['tools/x.sh' => self::hash(), 'tools/y.xml' => "<?xml version=\"1.0\"?>\n<!--\n  SPDX-License-Identifier: MIT\n  SPDX-FileCopyrightText: 2026 The Example Team\n  Provenance: original\n-->\n<a/>\n"], 'pass');  // provenance-allow: self-test fixture, foreign holder text on purpose
        $this->case('header beyond line 15', 'headers', ['src/core/b.c' => str_repeat("\n", 20) . $h . "int b;\n"], 'src/core/b.c');
        $adapted = "/* Adapted from " . "php-src Zend/zend_foo.c@0123456789abcdef0123456789abcdef01234567, BSD-3-Clause */\n";
        $this->case('adapted marker with MIT only', 'headers', ['src/php/b.c' => $h . $adapted], 'src/php/b.c');
        $this->case('adapted marker with MIT AND BSD-3-Clause', 'headers', ['src/php/b.c' => self::hc('MIT AND BSD-3-Clause') . $adapted], 'pass');
        $this->case('BSD license without marker', 'headers', ['src/php/b.c' => self::hc('MIT AND BSD-3-Clause') . "int b;\n"], 'src/php/b.c');
        $this->case('loose marker without commit in code', 'headers', ['src/php/b.c' => $h . '/* Adapted from ' . "php-src somewhere */\n"], 'src/php/b.c');
        $this->case('loose marker in a doc is allowed', 'headers', ['docs/rule.md' => "Mark code as Adapted from " . "php-src <path>@<commit>.\n"], 'pass');
        $this->case('phpt without DESCRIPTION', 'headers', ['tests/phpt/b.phpt' => "--TEST--\nx\n--FILE--\n<?php\n--EXPECT--\nint(0)\n"], 'tests/phpt/b.phpt');
        $this->case('phpt header incomplete', 'headers', ['tests/phpt/b.phpt' => self::phpt("SPDX-License-Identifier: MIT\n")], 'tests/phpt/b.phpt');
        $this->case('phpt header outside DESCRIPTION', 'headers', ['tests/phpt/b.phpt' => "--TEST--\nSPDX-License-Identifier: MIT\nSPDX-FileCopyrightText: x\nProvenance: original\n--DESCRIPTION--\nnothing\n--FILE--\n<?php\n--EXPECT--\nint(0)\n"], 'tests/phpt/b.phpt');
        $this->case('phpt: wrong license reports the file line', 'headers', ['tests/phpt/b.phpt' => self::phpt(str_replace('MIT', 'GPL-2.0', self::descOk()))], 'tests/phpt/b.phpt');  // provenance-allow: self-test fixture, foreign license text on purpose
        $this->lineCase();
        $this->case('binary file without annotation', 'headers', ['tests/data/x.bin' => "\0\0\0\1"], 'tests/data/x.bin');
        $this->case('PHP file with block comment header', 'headers', ['stubs/y.php' => "<?php\n" . $h . "const X = 1;\n"], 'pass');
        $this->case('HTML comment header in a doc', 'headers', ['docs/a.md' => "<!-- SPDX-License-Identifier: MIT -->\nbody\n"], 'pass');
        $this->case('wrong license in an optional header', 'headers', ['docs/a.md' => "<!-- SPDX-License-Identifier: GPL-3.0 -->\nbody\n"], 'docs/a.md');  // provenance-allow: self-test fixture, foreign license text on purpose
        $this->case('third-party and legacy files are skipped', 'headers', ['tests/c/third_party/u/u.h' => "int u;\n", 'legacy/x/y.c' => "int y;\n"], 'pass');
        $this->case('REUSE override file needs no header', 'headers', ['tools/third_party/lib/g.txt' => "x\n"], 'pass');
        $this->case('licence text and REUSE.toml need no header', 'headers', ['LICENSE' => "MIT License\n", 'LICENSE.txt' => "x\n", 'COPYING' => "x\n", 'LICENSES/MIT.txt' => "x\n"], 'pass');
        $this->case('other root files still need one', 'headers', ['.gitignore' => "out/\n"], '.gitignore');
        $this->case('missing header in a nested YAML', 'headers', ['.github/workflows/w.yml' => "name: x\n"], '.github/workflows/w.yml');
    }

    private function manifestCases(): void
    {
        $sha = hash('sha256', "third party text\n");
        $entry = static fn(array $over = []): string => json_encode([array_merge([
            'name' => 'lib', 'url' => 'https://example.invalid', 'commit' => 'abc', 'spdx' => 'BSD-3-Clause',
            'sha256' => hash('sha256', "third party text\n"), 'path' => 'tools/third_party/lib/f.txt', 'role' => 'x',
            'shipped' => false, 'vendored' => true, 'decision' => 'x',
        ], $over)], JSON_UNESCAPED_SLASHES) . "\n";
        $this->case('manifest matches', 'manifest', ['third_party/MANIFEST.json' => $entry()], 'pass');
        $this->case('hash mismatch', 'manifest', ['third_party/MANIFEST.json' => $entry(['sha256' => str_repeat('0', 64)])], 'tools/third_party/lib/f.txt');
        $this->case('vendored file missing', 'manifest', ['third_party/MANIFEST.json' => $entry(['path' => 'tools/third_party/lib/none.txt'])], 'third_party/MANIFEST.json');
        $this->case('no override annotation', 'manifest', [
            'third_party/MANIFEST.json' => $entry(['path' => 'third_party/skip.c', 'sha256' => hash('sha256', "int no_header;\n")]),
        ], 'third_party/MANIFEST.json');
        $this->case('not an array', 'manifest', ['third_party/MANIFEST.json' => "{\"a\":1}\n"], 'third_party/MANIFEST.json');
        $this->case('invalid sha256', 'manifest', ['third_party/MANIFEST.json' => $entry(['sha256' => 'zz'])], 'third_party/MANIFEST.json');
        $this->case('unsafe path', 'manifest', ['third_party/MANIFEST.json' => $entry(['path' => '../x'])], 'third_party/MANIFEST.json');
        $this->case('directory path', 'manifest', ['third_party/MANIFEST.json' => $entry(['path' => 'tools/third_party/lib'])], 'third_party/MANIFEST.json');
        $this->case('vendored false is skipped', 'manifest', ['third_party/MANIFEST.json' => $entry(['vendored' => false, 'path' => 'vendor/x', 'sha256' => 'bad'])], 'pass');
        $this->case('vendored files without a manifest', 'manifest', [], 'third_party/MANIFEST.json');
        $this->case('nothing vendored, no manifest', 'manifest', ['third_party/skip.c' => null, 'tools/third_party/lib/f.txt' => null], 'skip');
        unset($sha);
    }

    private function banCases(): void
    {
        $h = self::hc();
        $this->case('clean tree passes', 'bans', [], 'pass');
        foreach (PvChecks::BANNED as $i => $needle) {
            $this->case("banned text #$i", 'bans', ['src/core/b.c' => $h . "int x; /* " . $needle . " */\n"], 'src/core/b.c');
        }
        $this->case('banned repeat marker', 'bans', ['src/core/b.c' => $h . "/**begin repeat\n"], 'src/core/b.c');
        $this->case('banned repeat marker with a space', 'bans', ['src/core/b.c' => $h . "/** begin repeat\n"], 'src/core/b.c');
        $this->case('matching is case-insensitive', 'bans', ['src/core/b.c' => $h . "int " . strtolower('PYARRAY') . ";\n"], 'src/core/b.c');
        $this->case('blocklist phrase', 'bans', ['src/core/b.c' => $h . "// the Odd Phrase here\n", 'tools/ci/list.txt' => "# header\nodd phrase\n"], 'src/core/b.c', ['blocklist' => '__LIST__']);
        $this->case('quarantined and excluded trees', 'bans', [
            'legacy/b.c' => "npy_x\n", 'third_party/b.c' => "npy_x\n", 'tools/ci/b.php' => "npy_x\n", 'tests/fuzz/corpus/c2' => "npy_x",
        ], 'pass');
        $this->case('markdown is scanned', 'bans', ['docs/a.md' => "uses NpyIter here\n"], 'docs/a.md');
    }

    private function localrefCases(): void
    {
        $doc = 'ARCHITECTURE' . '.md';
        $this->case('clean tree passes', 'localref', [], 'pass');
        $this->case('planning document name', 'localref', ['docs/a.md' => "see $doc for more\n"], 'docs/a.md');
        $this->case('section sign', 'localref', ['docs/a.md' => "see \u{00A7}4.7\n"], 'docs/a.md');
        $this->case('legacy is not scanned', 'localref', ['legacy/a.txt' => "$doc \u{00A7}\n"], 'pass');
        $this->case('third-party files are scanned', 'localref', ['third_party/a.txt' => "$doc\n"], 'third_party/a.txt');
        $this->case('other accented letters are fine', 'localref', ['docs/a.md' => "ni\u{00E7}e caf\u{00E9}\n"], 'pass');
    }

    private function privateCases(): void
    {
        $h = self::hc();
        $names = $this->tmp . '/names.txt';
        file_put_contents($names, "# private names\nZed Quux\nzed.quux\n");
        $o = ['names' => $names, 'host' => ['devbox-77']];
        $this->case('clean tree passes', 'private', [], 'pass', $o);
        $this->case('e-mail address', 'private', ['docs/a.md' => "mail someone@example.org\n"], 'docs/a.md', $o);
        $this->case('version pins are not e-mail', 'private', ['docs/a.md' => "uses: a/b@v4.2.1 and c/d@0123456789abcdef0123456789abcdef01234567\n"], 'pass', $o);
        $this->case('windows profile path', 'private', ['docs/a.md' => 'at C:\\Users\\bob\\x' . "\n"], 'docs/a.md', $o);
        $this->case('windows profile path, forward slashes, lower case', 'private', ['docs/a.md' => 'at c:/users/bob/x' . "\n"], 'docs/a.md', $o);
        $this->case('windows profile path in JSON escapes', 'private', ['data/a.json' => '{"p":"C:\\\\Users\\\\bob"}' . "\n"], 'data/a.json', $o);
        $this->case('runner profile is allowed', 'private', ['docs/a.md' => 'C:\\Users\\runneradmin\\x /home/runner/work /Users/runner/x' . "\n"], 'pass', $o);
        $this->case('runner-like name is not the runner', 'private', ['docs/a.md' => '/home/runnerx/y' . "\n"], 'docs/a.md', $o);
        $this->case('linux home path', 'private', ['docs/a.md' => 'in /home/bob/src' . "\n"], 'docs/a.md', $o);
        $this->case('relative home directory is not a path', 'private', ['docs/a.md' => 'see docs/home/page and ./home/x' . "\n"], 'pass', $o);
        $this->case('macOS home path', 'private', ['docs/a.md' => 'in /Users/bob/src' . "\n"], 'docs/a.md', $o);
        $this->case('AppData', 'private', ['docs/a.md' => "under appdata\n"], 'docs/a.md', $o);
        $this->case('scratchpad', 'private', ['docs/a.md' => "the Scratchpad dir\n"], 'docs/a.md', $o);
        $this->case('local tool dir, backslash', 'private', ['docs/a.md' => 'use C:\\npc\\tools' . "\n"], 'docs/a.md', $o);
        $this->case('local tool dir, forward slash', 'private', ['docs/a.md' => 'use c:/npc/tools' . "\n"], 'docs/a.md', $o);
        $this->case('host name', 'private', ['docs/a.md' => "built on DEVBOX-77 today\n"], 'docs/a.md', $o);
        $this->case('personal name in source', 'private', ['src/core/b.c' => $h . "/* by Zed Quux */\n"], 'src/core/b.c', $o);
        $this->case('personal name, other spelling', 'private', ['src/core/b.c' => $h . "/* zed.quux */\n"], 'src/core/b.c', $o);
        $this->case('name on the LICENSE copyright line', 'private', [], 'pass', $o);
        $this->case('name on another NOTICE line', 'private', ['NOTICE' => "Example. Copyright (c) 2023-2026 The Example Team, Zed Quux.\nThanks to Zed Quux for help.\n"], 'NOTICE', $o);  // provenance-allow: self-test fixture, foreign holder text on purpose
        $this->case('name on a new copyright-looking line in LICENSE without baseline', 'private', ['LICENSE' => "Copyright (c) 2026 Zed Quux\n"], 'pass', $o);  // provenance-allow: self-test fixture, foreign holder text on purpose
        $this->case('e-mail in LICENSE', 'private', ['LICENSE' => "Copyright (c) 2023 The Example Team <a@example.org>\n"], 'LICENSE', $o);  // provenance-allow: self-test fixture, foreign holder text on purpose (and an e-mail address)
        $this->case('e-mail in legacy', 'private', ['legacy/a.txt' => "x a@example.org\n"], 'legacy/a.txt', $o);
        $this->case('path in legacy', 'private', ['legacy/a.txt' => 'C:\\Users\\bob' . "\n"], 'legacy/a.txt', $o);
        $this->case('name in legacy is not scanned', 'private', ['legacy/a.txt' => "Zed Quux\n"], 'pass', $o);
        $this->case('e-mail in the community files', 'private', [
            'SECURITY.md' => "mail ops@example.org\n", 'CODE_OF_CONDUCT.md' => "ops@example.org\n", '.github/ISSUE_TEMPLATE/b.md' => "assignees: Zed Quux ops@example.org\n",
        ], 'pass', $o);
        $this->case('path in a community file', 'private', ['SECURITY.md' => 'C:\\Users\\bob' . "\n"], 'SECURITY.md', $o);
        $this->case('host in a community file', 'private', ['.github/ISSUE_TEMPLATE/b.md' => "devbox-77\n"], '.github/ISSUE_TEMPLATE/b.md', $o);
        $this->case('--email-exempt glob', 'private', ['docs/lic/x.txt' => "a@example.org\n"], 'pass', array_merge($o, ['email-exempt' => ['docs/lic/*']]));
        $this->case('without a list nothing but patterns', 'private', ['src/core/b.c' => $h . "/* Zed Quux */\n"], 'pass');
        $this->case('tools/ci is excluded', 'private', ['tools/ci/x.php' => "a@example.org C:\\Users\\bob\n"], 'pass', $o);
        $this->case('third-party files are excluded', 'private', ['third_party/x.c' => "a@example.org\n"], 'pass', $o);
        if ($this->haveGit()) {
            $files = ['.gitignore' => "ignored.txt\n", 'ignored.txt' => "a@example.org\n"];
            $this->case('git file list honours .gitignore', 'private', $files, 'pass', $o, true);
            $this->baselineCase($o);
        }
    }

    /** @param array<string,mixed> $o */
    private function baselineCase(array $o): void
    {
        try {
            $ctx = $this->make([], $o, true);
            PvU::git($ctx->root, ['add', '-A']);
            [$code] = PvU::git($ctx->root, ['-c', 'user.name=selftest', '-c', 'user.email=selftest@example.invalid', 'commit', '-q', '-m', 'base']);
            if ($code !== 0) {
                $this->report(false, 'private: baseline case could not commit');
                return;
            }
            $lic = (string) file_get_contents($ctx->abs('LICENSE')) . "Copyright (c) 2026 Zed Quux Junior\n";  // provenance-allow: self-test fixture, foreign holder text on purpose
            file_put_contents($ctx->abs('LICENSE'), $lic);
            $ctx->opt['baseline'] = 'HEAD';
            $res = PvChecks::privateData($ctx);
            $hit = array_map(static fn(PvFinding $f): string => $f->path . ':' . $f->line, $res->findings);
            $this->report(count($hit) === 1 && str_starts_with($hit[0], 'LICENSE:'), 'baseline of the check for personal data accepts old copyright lines only (got ' . implode(',', $hit) . ')');
            $ctx->opt['baseline'] = null;
            $res = PvChecks::privateData($ctx);
            $this->report($res->findings === [], 'private: without a baseline the structural rule applies');
        } catch (Throwable $e) {
            $this->report(false, 'private: baseline case (exception ' . $e->getMessage() . ')');
        }
    }

    private function haveGit(): bool
    {
        [$code] = PvU::run(['git', '--version']);
        return $code === 0;
    }

    private function isolationCases(): void
    {
        $inc = '#' . 'include';
        $this->case('clean tree passes', 'legacy-isolation', [], 'pass');
        $this->case('CMakeLists refers to legacy', 'legacy-isolation', ['CMakeLists.txt' => "add_subdirectory(legacy/src)\n"], 'CMakeLists.txt');
        $this->case('config.m4 refers to legacy', 'legacy-isolation', ['config.m4' => "PHP_NEW_EXTENSION(x, legacy/numpower.c)\n"], 'config.m4');
        $this->case('config.w32 refers to legacy', 'legacy-isolation', ['config.w32' => "ADD_SOURCES(\"legacy\\\\x\")\n"], 'config.w32');
        $this->case('cmake module refers to legacy', 'legacy-isolation', ['cmake/a.cmake' => "include(legacy/x.cmake)\n"], 'cmake/a.cmake');
        $this->case('include under src', 'legacy-isolation', ['src/core/b.c' => "$inc \"../../legacy/x.h\"\n"], 'src/core/b.c');
        $this->case('include under tests', 'legacy-isolation', ['tests/c/t.c' => "  $inc <legacy/x.h>\n"], 'tests/c/t.c');
        $this->case('include under tools', 'legacy-isolation', ['tools/x/t.c' => "$inc \"legacy/x.h\"\n"], 'tools/x/t.c');
        $this->case('other includes are fine', 'legacy-isolation', ['src/core/b.c' => "$inc \"nd_common.h\"\n"], 'pass');
        $this->case('prose may mention legacy', 'legacy-isolation', ['docs/a.md' => "legacy/ is quarantined\n", 'src/core/b.c' => "/* see legacy/ */\n"], 'pass');
        $this->case('legacy files are not scanned', 'legacy-isolation', ['legacy/CMakeLists.txt' => "legacy/x\n"], 'pass');
    }

    private function actionCases(): void
    {
        $sha = str_repeat('a1', 20);
        $wf = static fn(string $uses): array => ['.github/workflows/w.yml' => "name: x\njobs:\n  j:\n    steps:\n      - $uses\n"];
        $this->case('no workflows', 'actions', [], 'pass');
        $this->case('pinned with tag comment', 'actions', $wf("uses: actions/checkout@$sha # v4.2.2"), 'pass');
        $this->case('pinned, quoted', 'actions', $wf("uses: \"actions/checkout@$sha\" # v4"), 'pass');
        $this->case('pinned with path', 'actions', $wf("uses: github/codeql-action/init@$sha # v3"), 'pass');
        $this->case('local action', 'actions', $wf('uses: ./.github/actions/x'), 'pass');
        $this->case('docker by digest', 'actions', $wf('uses: docker://alpine@sha256:' . str_repeat('b2', 32)), 'pass');
        $this->case('tag instead of sha', 'actions', $wf('uses: actions/checkout@v4'), '.github/workflows/w.yml');
        $this->case('short sha', 'actions', $wf('uses: actions/checkout@' . substr($sha, 0, 12) . ' # v4'), '.github/workflows/w.yml');
        $this->case('missing tag comment', 'actions', $wf("uses: actions/checkout@$sha"), '.github/workflows/w.yml');
        $this->case('empty tag comment', 'actions', $wf("uses: actions/checkout@$sha #"), '.github/workflows/w.yml');
        $this->case('docker by tag', 'actions', $wf('uses: docker://alpine:3.20'), '.github/workflows/w.yml');
        $this->case('branch ref', 'actions', $wf('uses: actions/checkout@main'), '.github/workflows/w.yml');
        $this->case('reusable workflow unpinned', 'actions', ['.github/workflows/w.yml' => "jobs:\n  j:\n    uses: o/r/.github/workflows/x.yml@main\n"], '.github/workflows/w.yml');
    }

    private function generatorCases(): void
    {
        $php = '<?php' . "\n";
        $this->case('absent codegen skips', 'generator', [], 'skip');
        $this->case('clean generator passes', 'generator', ['tools/codegen/generate.php' => $php . "exit(0);\n"], 'pass');
        $this->case('failing --check', 'generator', ['tools/codegen/generate.php' => $php . "exit(1);\n"], 'tools/codegen/generate.php');
        foreach (['proc_open', 'shell_exec', 'exec(', 'system(', 'passthru', 'popen', 'curl_init', 'http://x', 'https://x'] as $tok) {
            $this->case("token $tok in src", 'generator', [
                'tools/codegen/generate.php' => $php . "exit(0);\n", 'tools/codegen/src/a.php' => $php . "// $tok\n",
            ], 'tools/codegen/src/a.php');
        }
        $this->case('token in a template', 'generator', ['tools/codegen/generate.php' => $php . "exit(0);\n", 'tools/codegen/templates/t.tpl' => "http://x\n"], 'tools/codegen/templates/t.tpl');
        $this->case('token in generate.php', 'generator', ['tools/codegen/generate.php' => $php . "// popen\nexit(0);\n"], 'tools/codegen/generate.php');
        $this->case('arginfo absent skips', 'arginfo', [], 'skip');
        $stub = ['stubs/numpower.stub.php' => "<?php\n"];
        $this->case('arginfo --check passes', 'arginfo', $stub + ['tools/stub/gen_arginfo.php' => $php . "exit(0);\n"], 'pass');
        $this->case('arginfo --check fails', 'arginfo', $stub + ['tools/stub/gen_arginfo.php' => $php . "exit(3);\n"], 'src/php/numpower_arginfo.h');
    }

    private function lineCase(): void
    {
        $ctx = $this->make(['tests/phpt/b.phpt' => self::phpt(str_replace('MIT', 'GPL-2.0', self::descOk()))]);  // provenance-allow: self-test fixture, foreign license text on purpose
        $res = PvChecks::headers($ctx);
        $line = $res->findings[0]->line ?? -1;
        $this->report($line === 4, "headers: phpt finding carries the absolute file line (got $line)");
    }

    private function allowCases(): void
    {
        $h = self::hc();
        $inc = '#' . 'include';
        $this->case('bans: reviewed exception', 'bans', ['src/core/b.c' => $h . "int x; // provenance-allow: fixture mentions the word on purpose\nint " . PvChecks::BANNED[0] . "y;\n"], 'src/core/b.c');
        $this->case('bans: exception on the same line', 'bans', ['src/core/b.c' => $h . 'int ' . PvChecks::BANNED[0] . "y; // provenance-allow: reviewed\n"], 'pass');
        $this->case('bans: exception without a reason', 'bans', ['src/core/b.c' => $h . 'int ' . PvChecks::BANNED[0] . "y; // provenance-allow:\n"], 'src/core/b.c');
        $this->case('localref: reviewed exception', 'localref', ['docs/a.md' => 'see ARCHITECTURE' . ".md <!-- provenance-allow: quoted rule -->\n"], 'pass');
        $this->case('localref: reviewed section sign', 'localref', ['docs/a.md' => "x \u{00A7} # provenance-allow: quoted rule\n"], 'pass');
        $this->case('private: reviewed exception', 'private', ['docs/a.md' => "mail a@example.org // provenance-allow: public contact\n"], 'pass');
        $this->case('legacy-isolation: reviewed exception', 'legacy-isolation', ['config.m4' => "x legacy/y # provenance-allow: migration note\n"], 'pass');
        $this->case('legacy-isolation: marker on another line', 'legacy-isolation', ['config.m4' => "# provenance-allow: x\nx legacy/y\n"], 'config.m4');
        $this->case('actions: reviewed exception', 'actions', ['.github/workflows/w.yml' => "jobs:\n  j:\n    steps:\n      - uses: a/b@main # provenance-allow: pinned by the mirror\n"], 'pass');
        $this->case('generator: reviewed exception', 'generator', ['tools/codegen/generate.php' => "<?php\n// popen provenance-allow: documented\nexit(0);\n"], 'pass');
    }

    private function misc(): void
    {
        $this->case('phpt: clean', 'phpt', [], 'pass');
        $this->case('phpt: bad test', 'phpt', ['tests/phpt/bad.phpt' => "--TEST--\nx\n--FILE--\n<?php\necho 1;\n--EXPECT--\n1\n"], 'fail');
        $this->case('similarity without option skips (all)', 'similarity', [], 'skip', ['_explicit_similarity' => false]);
        $ctx = $this->make([], []);
        $ctx->opt['_explicit_similarity'] = true;
        try {
            PvChecks::similarity($ctx);
            $this->report(false, 'similarity: explicit call without --numpy-src must be an error');
        } catch (PvError) {
            $this->report(true, '');
        }
        $ctx = $this->make([], []);
        $ctx->opt['_explicit_scancode'] = true;
        try {
            PvChecks::scancode($ctx);
            $this->report(false, 'scancode: explicit call without --scancode-json must be an error');
        } catch (PvError) {
            $this->report(true, '');
        }
        $this->case('jscpd without binary skips', 'jscpd', [], 'skip', ['_explicit_jscpd' => false]);

        $report = ['duplicates' => [
            ['lines' => 12, 'tokens' => 80, 'firstFile' => ['name' => '/r/src/core/a.c', 'start' => 5], 'secondFile' => ['name' => '/r/legacy/x/b.c', 'start' => 9]],
            ['lines' => 12, 'tokens' => 80, 'firstFile' => ['name' => 'legacy/a.c', 'start' => 5], 'secondFile' => ['name' => 'legacy/b.c', 'start' => 9]],
            ['lines' => 12, 'tokens' => 80, 'firstFile' => ['name' => 'src/a.c', 'start' => 5], 'secondFile' => ['name' => 'src/b.c', 'start' => 9]],
            ['lines' => 7, 'tokens' => 40, 'firstFile' => ['name' => '/np/numpy/core/k.c.src', 'start' => 1], 'secondFile' => ['name' => '/r/src/core/c.c', 'start' => 20]],
            ['lines' => 7, 'tokens' => 40, 'firstFile' => ['name' => '/np/numpy/core/k.c.src', 'start' => 1], 'secondFile' => ['name' => '/r/legacy/c.c', 'start' => 20]],
            ['lines' => 7, 'tokens' => 40, 'firstFile' => ['name' => '/elsewhere/q.c', 'start' => 1], 'secondFile' => ['name' => '/r/src/core/d.c', 'start' => 2]],
        ]];
        $hits = PvChecks::jscpdCross($report, ['src' => '/r/src', 'legacy' => '/r/legacy', 'numpy' => '/np/numpy'], '/r');
        $this->report(count($hits) === 2 && $hits[0][0] === 'core/a.c' && $hits[0][2] === 'legacy' && $hits[1][2] === 'numpy' && $hits[1][0] === 'core/c.c',
            'jscpd: only src-vs-legacy and src-vs-numpy clones count (got ' . count($hits) . ')');
        $none = PvChecks::jscpdCross(['duplicates' => []], ['src' => '/r/src'], '/r');
        $this->report($none === [], 'jscpd: empty report has no clones');
    }

    private function archiveCases(): void
    {
        if (!$this->haveGit()) {
            echo "note: git not found, archive and git-listing cases skipped\n";
            return;
        }
        $names = [
            'legacy/a.txt', 'benchmarks/a.txt', 'tools/third_party/x/a.txt', 'tools/ci/a.txt', 'tools/dev/a.txt', 'tests/spike/a.txt', '.clusterfuzzlite/a.txt',
        ];
        foreach ($names as $n) {
            $this->archiveCase("forbidden path $n is archived", [$n => "x\n", 'src/core/a.c' => "x\n"], $n, false);
        }
        $attrs = '';
        foreach (PvChecks::ARCHIVE_FORBIDDEN as $f) {
            $attrs .= "/$f export-ignore\n";
        }
        $files = ['.gitattributes' => $attrs, 'src/core/a.c' => "x\n"];
        foreach ($names as $n) {
            $files[$n] = "x\n";
        }
        $this->archiveCase('everything export-ignored passes', $files, '', true);
        $long = 'legacy/' . str_repeat('d', 60) . '/' . str_repeat('e', 60) . '/' . str_repeat('f', 60) . '.txt';
        $this->archiveCase('long paths (pax headers) are read', [$long => "x\n", 'src/core/a.c' => "x\n"], $long, false);
    }

    /** @param array<string,string> $files */
    private function archiveCase(string $label, array $files, string $expectPath, bool $mustPass): void
    {
        try {
            $dir = $this->tmp . '/g' . (++$this->seq);
            mkdir($dir, 0777, true);
            foreach ($files as $p => $c) {
                if (!is_dir(dirname($dir . '/' . $p))) {
                    mkdir(dirname($dir . '/' . $p), 0777, true);
                }
                file_put_contents($dir . '/' . $p, $c);
            }
            PvU::git($dir, ['init', '-q']);
            PvU::git($dir, ['add', '-A']);
            [$code, $tree] = PvU::git($dir, ['write-tree']);
            if ($code !== 0) {
                $this->report(false, "archive: $label (git write-tree failed)");
                return;
            }
            $ctx = new PvCtx($dir, ['tree' => trim($tree)]);
            $res = PvChecks::archive($ctx);
            $ok = false;
            if ($mustPass) {
                $ok = $res->findings === [];
            } else {
                foreach ($res->findings as $f) {
                    if ($f->path === $expectPath) {
                        $ok = true;
                    }
                }
            }
            $this->report($ok, "archive: $label" . ($ok ? '' : ' (got ' . ($res->findings[0] ?? new PvFinding('', '', 0, 'no findings'))->render() . ')'));
        } catch (Throwable $e) {
            $this->report(false, "archive: $label (exception " . $e->getMessage() . ')');
        }
    }
}

exit(PvMain::main($argv));
