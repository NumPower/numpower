<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#provenance-checks
 * References: ScanCode Toolkit JSON output documentation (file entries, license detections, rule references,
 *             holders); SPDX license expression syntax; REUSE specification (REUSE.toml)
 *
 * License and copyright gate over a ScanCode JSON report (CI only; ScanCode itself is pinned by the workflow).
 *
 *   php tools/ci/scancode_gate.php --scancode-json <file> [--root <dir>] [--strip-prefix <dir>]
 *   php tools/ci/scancode_gate.php --self-test
 *
 * The report must come from a ScanCode run with --license-references: only then does it say which matched rules are
 * references, notices, tags or texts. A rule without that information counts as a claim (the gate stays strict).
 *
 * Policy P1-32, claims versus mentions (docs/spec/build.md#provenance-checks has the full text):
 *   1. A license detection counts only when it is a claim about the file: an SPDX identifier tag, a license notice or
 *      the license text. A detection whose matched rule ScanCode classes as a reference (a name mentioned in prose),
 *      an introduction or a clue is ignored. A holder counts only when its line is a copyright statement.
 *   2. The attribution registers (REUSE.toml, NOTICE, LICENSE, third_party/MANIFEST.json, legacy/NOTICE and
 *      legacy/LICENSES/) are judged against the licenses of the intake rules plus those REUSE.toml declares for the
 *      legacy tree; they may name every holder that REUSE.toml declares.
 *   3. Community files are exempt (the same list as in provenance.php).
 *   4. A line that carries a provenance-allow marker with a reason is not a finding.
 *   5. Everything else stays strict: MIT only (plus BSD-3-Clause in a file with a well-formed adapted php-src
 *      marker, plus the license of a REUSE.toml override annotation for its own paths), and only holders that
 *      LICENSE, NOTICE or the plain REUSE.toml annotations name.
 *
 * Files under legacy/, vendor/ and any third_party directory are not judged. Only files that belong to the
 * repository are judged: tracked files plus untracked files that git does not ignore (git ls-files, run in --root).
 * ScanCode walks the whole directory, so tool output such as composer.lock or vendor/ trees appears in its report;
 * those entries are skipped. A --root that is not a git checkout (no .git entry) judges every file of the report.
 * ScanCode extends a holder name over the line break, so the project's own header yields "The NumPower contributors
 * Provenance original Spec" (the next line starts with "Provenance:"); the gate cuts that tail only when the file
 * on disk really has a Provenance line right after the copyright line.
 * Both the older (licenses, license_expressions) and the newer (license_detections, detected_license_expression_spdx)
 * report layouts are read. Low-confidence license clues are not judged. Holder names are not printed.
 * The run ends with a table that says how many detections each policy rule ignored (standard error).
 * Exit status: 0 clean, 1 findings, 2 usage error or unreadable report.
 */

declare(strict_types=1);

if (PHP_VERSION_ID < 80300) {
    fwrite(STDERR, "scancode_gate.php needs PHP 8.3 or newer\n");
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

final class ScError extends RuntimeException
{
}

/** SPDX ids and ScanCode keys that count as MIT. */
const SC_MIT = ['mit'];
const SC_BSD3 = ['bsd-3-clause', 'bsd-new'];

/** Case-folded alias table from ScanCode license keys to SPDX ids. */
const SC_ALIASES = ['bsd-new' => 'bsd-3-clause', 'bsd-simplified' => 'bsd-2-clause', 'cc-by-4.0' => 'cc-by-4.0', 'unlicense' => 'unlicense'];

/** Licenses the intake rules accept for third-party code (lower case; public domain as ScanCode names it). */
const SC_INTAKE = ['mit', 'bsd-2-clause', 'bsd-3-clause', 'apache-2.0', 'bsl-1.0', 'zlib', 'unlicense', 'licenseref-scancode-public-domain', 'public-domain'];

/** The attribution registers: exact paths, or directories when the entry ends with a slash. */
const SC_REGISTERS = ['REUSE.toml', 'NOTICE', 'LICENSE', 'third_party/MANIFEST.json', 'legacy/NOTICE', 'legacy/LICENSES/'];

/** Community files, exempt as they are for e-mail addresses (COMMUNITY_EXEMPT in provenance.php, minus the legacy tree). */
const SC_COMMUNITY = ['CODE_OF_CONDUCT.md', 'SECURITY.md', '.github/ISSUE_TEMPLATE/'];

/** What ScanCode reports for an SPDX tag whose value is not a license identifier it knows. */
const SC_UNKNOWN_SPDX = 'licenseref-scancode-unknown-spdx';

/** Class name => flag of a rule in the report's license_rule_references (or in an older matched_rule). */
const SC_CLASS_KEYS = [
    'text' => 'is_license_text', 'notice' => 'is_license_notice', 'tag' => 'is_license_tag',
    'reference' => 'is_license_reference', 'intro' => 'is_license_intro', 'clue' => 'is_license_clue',
];

/** The value of an SPDX tag: an identifier, optionally joined to more identifiers by AND, OR, WITH. */
const SC_TAG_RE = '/SPDX-License-Identifier\s*[:=]\s*["\']?\(?\s*([A-Za-z0-9][A-Za-z0-9.+-]*(?:\s+(?:AND|OR|WITH)\s+\(?\s*[A-Za-z0-9][A-Za-z0-9.+-]*)*)/i';

/** @param list<string> $list exact paths, or directories when the entry ends with a slash */
function sc_path_in(string $path, array $list): bool
{
    foreach ($list as $e) {
        if ($path === $e || (str_ends_with($e, '/') && str_starts_with($path, $e))) {
            return true;
        }
    }
    return false;
}

/** @return list<string> lower-case license ids of an SPDX expression or ScanCode key expression */
function sc_license_ids(string $expr): array
{
    $out = [];
    foreach (preg_split('/[\s()]+/', trim($expr)) ?: [] as $tok) {
        $t = strtolower($tok);
        if ($t === '' || $t === 'and' || $t === 'or' || $t === 'with') {
            continue;
        }
        $out[] = SC_ALIASES[$t] ?? $t;
    }
    return $out;
}

/**
 * The class flags of a rule record (an entry of license_rule_references, or an older matched_rule).
 *
 * @param array<mixed> $r
 * @return array<string,true>
 */
function sc_flags_of(array $r): array
{
    $out = [];
    foreach (SC_CLASS_KEYS as $class => $key) {
        if (($r[$key] ?? false) === true) {
            $out[$class] = true;
        }
    }
    return $out;
}

/**
 * Rule identifier => class flags, from the report's license_rule_references (written by --license-references).
 * When an identifier appears twice the flags are merged.
 *
 * @param array<string,mixed> $report
 * @return array<string,array<string,true>>
 */
function sc_rule_classes(array $report): array
{
    $out = [];
    foreach ($report['license_rule_references'] ?? [] as $r) {
        if (is_array($r) && is_string($r['identifier'] ?? null)) {
            $out[$r['identifier']] = ($out[$r['identifier']] ?? []) + sc_flags_of($r);
        }
    }
    return $out;
}

/**
 * The class of one match. An SPDX identifier tag matched by ScanCode's tag matcher is a tag by construction; any
 * other match takes the class of its rule. A match whose rule has no class is "unclassified" and counts as a claim.
 *
 * @param array<string,true>|null $flags
 */
function sc_class(?array $flags, string $matcher): string
{
    if ($matcher === '1-spdx-id') {
        return 'tag';
    }
    foreach (['text', 'notice', 'tag', 'reference', 'intro', 'clue'] as $c) {
        if (isset($flags[$c])) {
            return $c;
        }
    }
    return 'unclassified';
}

/**
 * Every license match of a ScanCode file entry, in the newer and the older layout.
 *
 * @param array<string,mixed> $f
 * @param array<string,array<string,true>> $rules
 * @return list<array{ids:list<string>,start:int,end:int,matcher:string,flags:array<string,true>|null}>
 */
function sc_file_matches(array $f, array $rules): array
{
    $out = [];
    $add = static function (string $expr, int $start, int $end, string $matcher, ?array $flags) use (&$out): void {
        $ids = sc_license_ids($expr);
        if ($ids !== []) {
            $out[] = ['ids' => $ids, 'start' => $start, 'end' => $end, 'matcher' => $matcher, 'flags' => $flags];
        }
    };
    foreach ($f['license_detections'] ?? [] as $d) {
        if (!is_array($d)) {
            continue;
        }
        $n = count($out);
        foreach ($d['matches'] ?? [] as $m) {
            if (is_array($m)) {
                $add((string) ($m['license_expression_spdx'] ?? ''), (int) ($m['start_line'] ?? 0), (int) ($m['end_line'] ?? 0),
                    (string) ($m['matcher'] ?? ''), $rules[(string) ($m['rule_identifier'] ?? '')] ?? null);
            }
        }
        if (count($out) === $n) {
            $add((string) ($d['license_expression_spdx'] ?? ''), 0, 0, '', null);
        }
    }
    foreach ($f['licenses'] ?? [] as $l) {
        if (is_array($l)) {
            $mr = is_array($l['matched_rule'] ?? null) ? $l['matched_rule'] : null;
            $add((string) ($l['spdx_license_key'] ?? ($l['key'] ?? '')), (int) ($l['start_line'] ?? 0), (int) ($l['end_line'] ?? 0),
                $mr === null ? '' : (string) ($mr['matcher'] ?? ''), $mr === null ? null : sc_flags_of($mr));
        }
    }
    // Ids that only the file-level expressions name (no match record): judged as unclassified claims.
    $seen = [];
    foreach ($out as $m) {
        foreach ($m['ids'] as $id) {
            $seen[$id] = true;
        }
    }
    $file = [(string) ($f['detected_license_expression_spdx'] ?? '')];
    foreach ($f['license_expressions'] ?? [] as $e) {
        $file[] = (string) $e;
    }
    foreach ($file as $expr) {
        $left = array_diff(sc_license_ids($expr), array_keys($seen));
        if ($left !== []) {
            $add(implode(' ', $left), 0, 0, '', null);
            foreach ($left as $id) {
                $seen[$id] = true;
            }
        }
    }
    return $out;
}

/**
 * Lower-case ids written as the value of an SPDX tag in the given lines (what ScanCode could not map to a license).
 *
 * @param list<string> $lines
 * @return list<string>
 */
function sc_written_ids(array $lines): array
{
    $out = [];
    foreach ($lines as $l) {
        if (preg_match_all(SC_TAG_RE, $l, $m) > 0) {
            foreach ($m[1] as $expr) {
                foreach (sc_license_ids($expr) as $id) {
                    $out[rtrim($id, '.')] = true;
                }
            }
        }
    }
    return array_map('strval', array_keys($out));
}

/** @param list<string> $lines true when one of the lines carries a provenance-allow marker with a reason */
function sc_has_marker(array $lines): bool
{
    foreach ($lines as $l) {
        if (preg_match('/provenance-allow:[ \t]*\S/', $l) === 1) {
            return true;
        }
    }
    return false;
}

/** @param list<string> $lines true when one of the lines is a copyright statement (an unreadable line counts as one) */
function sc_is_statement(array $lines): bool
{
    foreach ($lines as $l) {
        if (preg_match('/copyright|\(c\)|\x{00A9}/iu', $l) !== 0) {
            return true;
        }
    }
    return false;
}

/** Normalise a holder name for comparison. */
function sc_norm_holder(string $h): string
{
    $h = strtolower($h);
    $h = (string) preg_replace('/\(c\)|copyright|\x{00A9}/u', ' ', $h);
    $h = (string) preg_replace('/\b\d{4}(?:\s*-\s*\d{4})?\b/', ' ', $h);
    $h = (string) preg_replace('/[^a-z0-9]+/', ' ', $h);
    $h = trim($h);
    return (string) preg_replace('/^the /', '', $h);
}

/** @return list<string> normalised holder names of a copyright line or SPDX-FileCopyrightText value */
function sc_holders_of_line(string $line): array
{
    $t = trim($line);
    if (preg_match('/Copyright\s*(?:\(c\)|\x{00A9})?\s*(?:\d{4}(?:\s*[-,]\s*\d{4})*\s+)?(.*)$/iu', $t, $m) === 1) {
        $t = $m[1];
    } else {
        $t = (string) preg_replace('/^\d{4}(?:\s*-\s*\d{4})?\s+/', '', $t);
    }
    if (($p = strpos($t, '. ')) !== false) {
        $t = substr($t, 0, $p);
    }
    $t = rtrim($t, '. ');
    $out = [];
    foreach (preg_split('/\s*,\s*|\s+and\s+|\s*&\s*/i', $t) ?: [] as $part) {
        $n = sc_norm_holder($part);
        if ($n !== '') {
            $out[] = $n;
        }
    }
    return $out;
}

/** Allowlist from the copyright lines of LICENSE and NOTICE and from the plain REUSE annotations. */
function sc_allowlist(string $root, ?ScReuse $reuse): array
{
    $out = [];
    foreach (['LICENSE', 'NOTICE'] as $f) {
        $p = $root . '/' . $f;
        if (!is_file($p)) {
            continue;
        }
        foreach (preg_split('/\r\n|\n|\r/', (string) file_get_contents($p)) ?: [] as $l) {
            if (preg_match('/Copyright\s*(?:\(c\)|\x{00A9})?\s*\d{4}/iu', $l) === 1) {
                foreach (sc_holders_of_line($l) as $h) {
                    $out[$h] = true;
                }
            }
        }
    }
    if ($reuse !== null) {
        foreach ($reuse->ann as $a) {
            if (!$a['override'] && strtolower($a['license']) === 'mit') {
                foreach ($a['copyright'] as $c) {
                    foreach (sc_holders_of_line($c) as $h) {
                        $out[$h] = true;
                    }
                }
            }
        }
    }
    return array_map('strval', array_keys($out));
}

/** Minimal reader for REUSE.toml annotations (path, precedence, license, copyright). */
final class ScReuse
{
    /** @var list<array{paths:list<string>,regex:list<string>,override:bool,license:string,copyright:list<string>}> */
    public array $ann = [];

    public static function load(string $file): self
    {
        $r = new self();
        if (!is_file($file)) {
            return $r;
        }
        $cur = null;
        $lines = preg_split('/\r\n|\n|\r/', (string) file_get_contents($file)) ?: [];
        $n = count($lines);
        for ($i = 0; $i < $n; $i++) {
            $t = trim(self::strip($lines[$i]));
            if ($t === '') {
                continue;
            }
            if ($t === '[[annotations]]') {
                if ($cur !== null) {
                    $r->ann[] = self::finish($cur);
                }
                $cur = [];
                continue;
            }
            if ($cur === null || preg_match('/^([A-Za-z0-9_.-]+)\s*=\s*(.*)$/', $t, $m) !== 1) {
                continue;
            }
            $val = $m[2];
            while (substr_count($val, '[') > substr_count($val, ']') && $i + 1 < $n) {
                $val .= ' ' . trim(self::strip($lines[++$i]));
            }
            $cur[$m[1]] = self::values($val);
        }
        if ($cur !== null) {
            $r->ann[] = self::finish($cur);
        }
        return $r;
    }

    private static function strip(string $l): string
    {
        $q = '';
        for ($i = 0, $len = strlen($l); $i < $len; $i++) {
            $c = $l[$i];
            if ($q !== '') {
                if ($c === '\\' && $q === '"') {
                    $i++;
                } elseif ($c === $q) {
                    $q = '';
                }
            } elseif ($c === '"' || $c === "'") {
                $q = $c;
            } elseif ($c === '#') {
                return substr($l, 0, $i);
            }
        }
        return $l;
    }

    /** @return list<string> */
    private static function values(string $v): array
    {
        $out = [];
        if (preg_match_all('/"((?:[^"\\\\]|\\\\.)*)"|\'([^\']*)\'/', $v, $m, PREG_SET_ORDER) > 0) {
            foreach ($m as $x) {
                $out[] = isset($x[2]) && $x[2] !== '' ? $x[2] : stripcslashes($x[1]);
            }
        }
        return $out;
    }

    /** @param array<string,list<string>> $a */
    private static function finish(array $a): array
    {
        return [
            'paths' => $a['path'] ?? [],
            'regex' => array_map([self::class, 'glob'], $a['path'] ?? []),
            'override' => ($a['precedence'][0] ?? '') === 'override',
            'license' => $a['SPDX-License-Identifier'][0] ?? '',
            'copyright' => $a['SPDX-FileCopyrightText'] ?? [],
        ];
    }

    public static function glob(string $g): string
    {
        $g = ltrim(str_replace('\\', '/', $g), '/');
        $re = '';
        for ($i = 0, $n = strlen($g); $i < $n; $i++) {
            $c = $g[$i];
            if ($c === '*') {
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
            } elseif ($c === '?') {
                $re .= '[^/]';
            } else {
                $re .= preg_quote($c, '~');
            }
        }
        return '~^' . $re . '$~s';
    }

    /** @return list<array{paths:list<string>,regex:list<string>,override:bool,license:string,copyright:list<string>}> */
    public function overrides(string $path): array
    {
        $out = [];
        foreach ($this->ann as $a) {
            if (!$a['override']) {
                continue;
            }
            foreach ($a['regex'] as $re) {
                if (preg_match($re, $path) === 1) {
                    $out[] = $a;
                    break;
                }
            }
        }
        return $out;
    }

    /** @return list<string> lower-case license ids that annotations for paths under legacy/ declare */
    public function legacyLicenses(): array
    {
        $out = [];
        foreach ($this->ann as $a) {
            foreach ($a['paths'] as $g) {
                if (str_starts_with(ltrim(str_replace('\\', '/', $g), '/'), 'legacy/')) {
                    foreach (sc_license_ids($a['license']) as $id) {
                        $out[$id] = true;
                    }
                    break;
                }
            }
        }
        return array_map('strval', array_keys($out));
    }

    /** @return list<string> every copyright text that an annotation declares */
    public function holders(): array
    {
        $out = [];
        foreach ($this->ann as $a) {
            foreach ($a['copyright'] as $c) {
                $out[] = $c;
            }
        }
        return $out;
    }
}

/** Drop the scan root directory name that ScanCode puts in front of every path. */
function sc_strip_prefix(array $files, ?string $forced): array
{
    $prefix = $forced !== null ? trim(str_replace('\\', '/', $forced), '/') : null;
    if ($prefix === null) {
        $first = null;
        foreach ($files as $f) {
            $p = str_replace('\\', '/', (string) ($f['path'] ?? ''));
            $seg = explode('/', $p, 2);
            if (($f['type'] ?? '') === 'directory' && !str_contains($p, '/')) {
                $first ??= $seg[0];
            }
        }
        if ($first !== null) {
            $all = true;
            foreach ($files as $f) {
                $p = str_replace('\\', '/', (string) ($f['path'] ?? ''));
                if ($p !== $first && !str_starts_with($p, $first . '/')) {
                    $all = false;
                    break;
                }
            }
            $prefix = $all ? $first : null;
        }
    }
    $out = [];
    foreach ($files as $f) {
        $p = str_replace('\\', '/', (string) ($f['path'] ?? ''));
        if ($prefix !== null && $prefix !== '') {
            if ($p === $prefix) {
                continue;
            }
            if (str_starts_with($p, $prefix . '/')) {
                $p = substr($p, strlen($prefix) + 1);
            }
        }
        $f['path'] = $p;
        $out[] = $f;
    }
    return $out;
}

/**
 * Paths that belong to the repository: tracked files plus untracked files that git does not ignore.
 * ScanCode walks the whole directory, so build and tool output (composer.lock, vendor/, caches) shows up in its
 * report; only files of this set are judged. A root without a .git entry is not a checkout: the result is null and
 * every reported file is judged.
 *
 * @return array<string,true>|null path (forward slashes, relative to the root) => true
 */
function sc_repo_files(string $root): ?array
{
    if (!file_exists($root . '/.git')) {
        return null;
    }
    $set = [];
    foreach ([['ls-files', '-z'], ['ls-files', '-z', '--others', '--exclude-standard']] as $args) {
        $cmd = array_merge(['git', '-C', $root], $args);
        $proc = @proc_open($cmd, [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes);
        if (!is_resource($proc)) {
            throw new ScError('cannot start git to list the repository files');
        }
        $out = (string) stream_get_contents($pipes[1]);
        $err = (string) stream_get_contents($pipes[2]);
        fclose($pipes[1]);
        fclose($pipes[2]);
        if (proc_close($proc) !== 0) {
            throw new ScError('git ' . implode(' ', $args) . ' failed: ' . trim($err));
        }
        foreach (explode("\0", $out) as $p) {
            if ($p !== '') {
                $set[str_replace('\\', '/', $p)] = true;
            }
        }
    }
    return $set;
}

/**
 * ScanCode continues a holder name over the line break: for the project's own header it reads
 * "The NumPower contributors Provenance original Spec", because the line after the copyright line starts with
 * "Provenance:". True when a holder that spans start_line to end_line of the file is exactly that case: it ends on
 * the next line and that line is the header's provenance line. The same happens for a header kept in one string
 * literal: there the "\n" escape that ends the copyright line is followed by "Provenance:" on the same line.
 */
function sc_spills_into_provenance(string $disk, int $start, int $end): bool
{
    if ($start < 1 || ($end !== $start && $end !== $start + 1) || !is_file($disk)) {
        return false;
    }
    $lines = preg_split('/\r\n|\n|\r/', (string) file_get_contents($disk)) ?: [];
    if (isset($lines[$start - 1]) && preg_match('/\\\\n\s*Provenance:/', $lines[$start - 1]) === 1) {
        return true;
    }
    return $end === $start + 1 && isset($lines[$start]) && preg_match('/^\s*\S{0,6}\s*Provenance:/', $lines[$start]) === 1;
}

/** Counters of one judging run (what each policy rule ignored). */
function sc_stats_new(): array
{
    return [
        'lic' => ['total' => 0, 'accepted' => 0, 'ignored' => [], 'findings' => 0],
        'holder' => ['total' => 0, 'accepted' => 0, 'ignored' => [], 'findings' => 0],
        'unclassified' => 0,
        'has_rule_classes' => false,
        'legacy_licenses' => [],
    ];
}

/**
 * Judges the files of a report. The self-test passes $mutants to switch single policy rules off and so proves that
 * its cases notice each of them; the production path passes none.
 */
final class ScJudge
{
    /** @var list<array{0:string,1:int,2:string}> path, line, message */
    public array $findings = [];
    /** @var array<string,mixed> */
    public array $stats;
    /** @var array<string,list<string>|null> */
    private array $cache = [];
    /** @var array<string,true> */
    private array $reported = [];
    /** @var array<string,int> */
    private array $allowSet;
    /** @var list<string> */
    private array $registerLic;
    /** @var list<string> */
    private array $registerHolders;

    /**
     * @param list<string> $allow
     * @param array<string,array<string,true>> $rules
     * @param list<string> $mutants
     */
    public function __construct(private string $root, private ScReuse $reuse, array $allow, private array $rules, private array $mutants)
    {
        $this->allowSet = array_flip($allow);
        $legacy = $this->mutant('no-legacy-licenses') ? [] : $reuse->legacyLicenses();
        $this->registerLic = array_values(array_unique(array_merge(SC_INTAKE, $legacy)));
        $this->registerHolders = [];
        if (!$this->mutant('no-register-holders')) {
            foreach ($reuse->holders() as $h) {
                $n = sc_norm_holder($h);
                if ($n !== '') {
                    $this->registerHolders[] = $n;
                }
            }
        }
        $this->stats = sc_stats_new();
        $this->stats['has_rule_classes'] = $rules !== [];
        $this->stats['legacy_licenses'] = $legacy;
    }

    private function mutant(string $m): bool
    {
        return in_array($m, $this->mutants, true);
    }

    /** @return list<string>|null the lines of a repository file; null when it is not on disk */
    private function lines(string $path): ?array
    {
        if (!array_key_exists($path, $this->cache)) {
            $disk = $this->root . '/' . $path;
            // Split where ScanCode counts lines: CRLF, CR, LF, and the other separators of Python's splitlines().
            $this->cache[$path] = is_file($disk)
                ? (preg_split('/\r\n|[\n\r\x0b\x0c\x1c-\x1e]|\xC2\x85|\xE2\x80[\xA8\xA9]/', (string) file_get_contents($disk)) ?: [])
                : null;
        }
        return $this->cache[$path];
    }

    /** @return list<string>|null lines start..end (1-based, inclusive); null when unknown or unreadable */
    private function span(string $path, int $start, int $end): ?array
    {
        $all = $this->lines($path);
        if ($all === null || $start < 1) {
            return null;
        }
        $end = max($start, $end);
        $out = [];
        for ($n = $start; $n <= $end && $n <= count($all); $n++) {
            $out[] = $all[$n - 1];
        }
        return $out === [] ? null : $out;
    }

    private function marked(string $path, int $start, int $end): bool
    {
        if ($this->mutant('no-marker')) {
            return false;
        }
        if ($this->mutant('marker-anywhere')) {
            return sc_has_marker($this->lines($path) ?? []);
        }
        $span = $this->span($path, $start, $end);
        return $span !== null && sc_has_marker($span);
    }

    private function ignore(string $kind, string $reason): void
    {
        $this->stats[$kind]['ignored'][$reason] = ($this->stats[$kind]['ignored'][$reason] ?? 0) + 1;
    }

    private function report(string $path, int $line, string $msg): void
    {
        $key = "$path\0$line\0$msg";
        if (!isset($this->reported[$key])) {
            $this->reported[$key] = true;
            $this->findings[] = [$path, $line, $msg];
        }
    }

    /** @param array<string,mixed> $f */
    public function file(array $f, string $p): void
    {
        $community = !$this->mutant('no-community') && sc_path_in($p, SC_COMMUNITY);
        $register = !$this->mutant('no-register') && sc_path_in($p, SC_REGISTERS);
        $disk = $this->root . '/' . $p;
        $adapted = is_file($disk) && preg_match('~Adapted from ' . 'php-src\s+\S+@[0-9a-f]{7,40}\b~', (string) file_get_contents($disk)) === 1;
        $allowedLic = $register ? $this->registerLic : SC_MIT;
        if ($adapted) {
            $allowedLic = array_merge($allowedLic, SC_BSD3);
        }
        $extraHolders = $register ? $this->registerHolders : [];
        foreach ($this->reuse->overrides($p) as $a) {
            $allowedLic = array_merge($allowedLic, sc_license_ids($a['license']));
            foreach ($a['copyright'] as $c) {
                $extraHolders[] = sc_norm_holder($c);
            }
        }
        $this->licenses($f, $p, $community, $register, $adapted, $allowedLic);
        $this->holders($f, $p, $community, $extraHolders);
    }

    /**
     * @param array<string,mixed> $f
     * @param list<string> $allowedLic
     */
    private function licenses(array $f, string $p, bool $community, bool $register, bool $adapted, array $allowedLic): void
    {
        foreach (sc_file_matches($f, $this->rules) as $m) {
            $this->stats['lic']['total']++;
            if ($community) {
                $this->ignore('lic', 'community file');
                continue;
            }
            if ($this->marked($p, $m['start'], $m['end'])) {
                $this->ignore('lic', 'provenance-allow marker');
                continue;
            }
            $class = sc_class($m['flags'], $m['matcher']);
            if (in_array($class, ['reference', 'intro', 'clue'], true) && !$this->mutant('no-reference')) {
                $this->ignore('lic', 'rule is a license ' . $class);
                continue;
            }
            if ($class !== 'unclassified' && $this->mutant('classes-ignored')) {
                $this->ignore('lic', 'mutant');
                continue;
            }
            if ($class === 'unclassified') {
                if ($this->mutant('unclassified-ignored')) {
                    $this->ignore('lic', 'mutant');
                    continue;
                }
                if ($m['matcher'] !== '') {
                    $this->stats['unclassified']++;
                }
            }
            $ids = $m['ids'];
            if ($m['matcher'] === '1-spdx-id' && in_array(SC_UNKNOWN_SPDX, $ids, true) && !$this->mutant('no-tag-name')) {
                // ScanCode could not map the value of the tag to a license. Read what the line really says: a tag name
                // quoted in code or prose has no identifier after it and is not a claim.
                $span = $this->span($p, $m['start'], $m['end']);
                if ($span !== null) {
                    $ids = array_values(array_unique(array_merge(array_diff($ids, [SC_UNKNOWN_SPDX]), sc_written_ids($span))));
                    if ($ids === []) {
                        $this->ignore('lic', 'SPDX tag name without an identifier');
                        continue;
                    }
                }
            }
            $bad = false;
            foreach ($ids as $id) {
                if ($register && $this->mutant('register-open')) {
                    continue;
                }
                if (!in_array($id, $allowedLic, true)) {
                    $bad = true;
                    $this->report($p, $m['start'], "license '$id' is not allowed here (" . ($register
                        ? 'register: the licenses of the intake rules and those REUSE.toml declares for legacy/'
                        : 'only MIT' . ($adapted ? ' and BSD-3-Clause for adapted php-src code' : '')) . ')');
                }
            }
            $this->stats['lic'][$bad ? 'findings' : 'accepted']++;
        }
    }

    /**
     * @param array<string,mixed> $f
     * @param list<string> $extraHolders
     */
    private function holders(array $f, string $p, bool $community, array $extraHolders): void
    {
        $disk = $this->root . '/' . $p;
        foreach ($f['holders'] ?? [] as $h) {
            $name = is_array($h) ? (string) ($h['holder'] ?? '') : (string) $h;
            $line = is_array($h) ? (int) ($h['start_line'] ?? 0) : 0;
            $end = is_array($h) ? (int) ($h['end_line'] ?? 0) : 0;
            $this->stats['holder']['total']++;
            if ($community) {
                $this->ignore('holder', 'community file');
                continue;
            }
            if ($this->mutant('holders-ignored')) {
                $this->ignore('holder', 'mutant');
                continue;
            }
            if ($this->marked($p, $line, $end)) {
                $this->ignore('holder', 'provenance-allow marker');
                continue;
            }
            $span = $this->span($p, $line, $end);
            if ($span !== null && !$this->mutant('no-prose') && !sc_is_statement($span)) {
                $this->ignore('holder', 'name in prose, not a copyright statement');
                continue;
            }
            if (is_array($h) && sc_spills_into_provenance($disk, $line, $end)) {
                $name = (string) preg_replace('/\s+Provenance\b.*$/s', '', $name);
            }
            $okAll = true;
            foreach (preg_split('/\s*,\s*|\s+and\s+|\s*&\s*/i', $name) ?: [$name] as $part) {
                $n = sc_norm_holder($part);
                if ($n === '') {
                    continue;
                }
                $ok = isset($this->allowSet[$n]);
                foreach ($extraHolders as $e) {
                    if ($e !== '' && ((strlen($n) >= 3 && str_contains($e, $n)) || (strlen($e) >= 3 && str_contains($n, $e)))) {
                        $ok = true;
                    }
                }
                if (!$ok) {
                    $okAll = false;
                }
            }
            if ($okAll) {
                $this->stats['holder']['accepted']++;
            } else {
                $this->stats['holder']['findings']++;
                $this->report($p, $line, 'copyright holder is not in the allowlist built from LICENSE and NOTICE (name not printed)');
            }
        }
    }
}

/**
 * Judge a decoded ScanCode report.
 *
 * @param array<string,mixed> $report
 * @param array<string,true>|null $members repository files (see sc_repo_files); null judges every file of the report
 * @param array<string,mixed>|null $stats receives the counters of the run (what each policy rule ignored)
 * @param list<string> $mutants policy rules to switch off (self-test only)
 * @return list<array{0:string,1:int,2:string}> path, line, message
 */
function sc_judge(array $report, string $root, ?string $forcedPrefix = null, ?array $members = null, ?array &$stats = null, array $mutants = []): array
{
    if (!isset($report['files']) || !is_array($report['files']) || $report['files'] === []) {
        throw new ScError('the report has no "files" list');
    }
    $reuse = ScReuse::load($root . '/REUSE.toml');
    $allow = sc_allowlist($root, $reuse);
    if ($allow === []) {
        throw new ScError('no copyright holder could be read from LICENSE and NOTICE under ' . $root);
    }
    $judge = new ScJudge($root, $reuse, $allow, sc_rule_classes($report), $mutants);
    foreach (sc_strip_prefix($report['files'], $forcedPrefix) as $f) {
        if (!is_array($f) || ($f['type'] ?? 'file') !== 'file') {
            continue;
        }
        $p = (string) ($f['path'] ?? '');
        if ($p === '' || str_starts_with($p, 'legacy/') || str_starts_with($p, 'vendor/') || str_starts_with($p, '.git/')
            || preg_match('~(^|/)third_party/~', $p) === 1) {
            continue;
        }
        if ($members !== null && !isset($members[$p])) {
            continue;
        }
        $judge->file($f, $p);
    }
    $stats = $judge->stats;
    return $judge->findings;
}

/** The table of what each policy rule ignored, for standard error. */
function sc_summary(array $s): string
{
    $out = '';
    foreach (['lic' => 'license detections', 'holder' => 'holder detections'] as $k => $label) {
        $ign = $s[$k]['ignored'];
        ksort($ign);
        $out .= sprintf("scancode_gate.php: %s: %d judged, %d accepted, %d ignored, %d with findings\n", $label,
            $s[$k]['total'], $s[$k]['accepted'], array_sum($ign), $s[$k]['findings']);
        foreach ($ign as $reason => $n) {
            $out .= sprintf("scancode_gate.php:   ignored %5d  %s\n", $n, $reason);
        }
    }
    $declared = implode(', ', $s['legacy_licenses']);
    $out .= 'scancode_gate.php: register licenses: the intake set (' . implode(', ', SC_INTAKE) . ') plus, declared by REUSE.toml for legacy/: '
        . ($declared === '' ? '(nothing declared)' : $declared) . "\n";
    if ($s['unclassified'] > 0) {
        $out .= sprintf("scancode_gate.php: %d match(es) had no rule class and were judged as claims%s\n", $s['unclassified'],
            $s['has_rule_classes'] ? '' : ' (the report has no license_rule_references: run ScanCode with --license-references)');
    }
    return $out;
}

/** @param list<string> $argv */
function sc_main(array $argv): int
{
    $json = null;
    $root = null;
    $prefix = null;
    $n = count($argv);
    try {
        for ($i = 1; $i < $n; $i++) {
            $a = $argv[$i];
            if ($a === '--self-test') {
                return sc_self_test();
            }
            if (!str_starts_with($a, '--')) {
                throw new ScError("unexpected argument $a");
            }
            $name = substr($a, 2);
            $val = null;
            if (($eq = strpos($name, '=')) !== false) {
                $val = substr($name, $eq + 1);
                $name = substr($name, 0, $eq);
            }
            if (!in_array($name, ['scancode-json', 'root', 'strip-prefix'], true)) {
                throw new ScError("unknown option --$name");
            }
            $val ??= $argv[++$i] ?? throw new ScError("option --$name needs a value");
            match ($name) {
                'scancode-json' => $json = $val,
                'root' => $root = $val,
                'strip-prefix' => $prefix = $val,
            };
        }
        if ($json === null) {
            throw new ScError('usage: scancode_gate.php --scancode-json <file> [--root <dir>]');
        }
        if (!is_file($json)) {
            throw new ScError("report not found: $json");
        }
        $report = json_decode((string) file_get_contents($json), true);
        if (!is_array($report)) {
            throw new ScError('the report is not valid JSON');
        }
        $root = rtrim(str_replace('\\', '/', (string) ($root ?? dirname(__DIR__, 2))), '/');
        $stats = null;
        $findings = sc_judge($report, $root, $prefix, sc_repo_files($root), $stats);
        foreach ($findings as [$p, $line, $msg]) {
            echo $p . ($line > 0 ? ":$line" : '') . ": [scancode] $msg\n";
        }
        if (is_array($stats)) {
            fwrite(STDERR, sc_summary($stats));
        }
        if ($findings !== []) {
            fwrite(STDERR, 'scancode_gate.php: ' . count($findings) . " finding(s)\n");
            return 1;
        }
        fwrite(STDERR, "scancode_gate.php: clean\n");
        return 0;
    } catch (ScError $e) {
        fwrite(STDERR, 'scancode_gate.php: ' . $e->getMessage() . "\n");
        return 2;
    }
}

function sc_rm(string $d): void
{
    if (!is_dir($d)) {
        return;
    }
    foreach (scandir($d) ?: [] as $e) {
        if ($e !== '.' && $e !== '..') {
            is_dir($d . '/' . $e) ? sc_rm($d . '/' . $e) : @unlink($d . '/' . $e);
        }
    }
    @rmdir($d);
}

function sc_self_test(): int
{
    $total = 0;
    $failed = 0;
    $tmp = str_replace('\\', '/', sys_get_temp_dir()) . '/scself' . bin2hex(random_bytes(4));
    mkdir($tmp, 0777, true);

    // Fixture builders. The foreign license and holder text of the fixtures lives in these few lines.
    $copyright = static fn(string $text): string => "Copyright (c) $text"; // provenance-allow: fixture builder, foreign holder text on purpose
    $tag = static fn(string $license): string => "SPDX-License-Identifier = \"$license\"\n"; // provenance-allow: fixture builder, foreign license text on purpose
    $annotation = static fn(string $path, string $license, string $holder, bool $override): string => "[[annotations]]\npath = \"$path\"\n"
        . ($override ? "precedence = \"override\"\n" : '') . "SPDX-FileCopyrightText = \"$holder\"\n" . $tag($license); // provenance-allow: fixture builder, foreign holder text on purpose
    $header = static fn(string $holder, string $second): string => "/*\n * SPDX-License-Identifier: MIT\n * SPDX-FileCopyrightText: 2026 $holder\n" . " * $second\n */\n"; // provenance-allow: fixture builder, foreign holder text on purpose

    file_put_contents($tmp . '/LICENSE', "MIT License\n\n" . $copyright('2023 The Example Community') . "\n" . $copyright('2023 Zed Quux') . "\n");
    file_put_contents($tmp . '/NOTICE', 'Example. ' . $copyright('2023-2026 The Example Community, Zed Quux') . ". MIT License (see LICENSE).\n");
    file_put_contents($tmp . '/REUSE.toml', "version = 1\n"
        . $annotation('**/*.md', 'MIT', '2026 The Example contributors', false) . "\n"
        . $annotation('docs/special.md', 'CC-BY-4.0', 'Special authors (version 2.0)', true) . "\n"
        . $annotation('legacy/LICENSES/Old-GD.txt', 'GD', '1994-2008 Old Graphics Lab and the other authors', true) . "\n"
        . $annotation('legacy/LICENSES/Old-PD.txt', 'LicenseRef-Old-Public-Domain', 'Old dedicators (no upstream notice)', true) . "\n"
        . $annotation('tools/third_party/lib/x.php', 'BSD-2-Clause', '2014 Lib Authors', true));
    @mkdir($tmp . '/src', 0777, true);
    file_put_contents($tmp . '/src/adapted.c', '/* Adapted from ' . "php-src Zend/zend_x.c@0123456789abcdef0123456789abcdef01234567, BSD-3-Clause */\n");
    file_put_contents($tmp . '/src/plain.c', "int x;\n");
    // The project's own header: the line after the copyright line starts with "Provenance:".
    file_put_contents($tmp . '/src/hdr.c', "/*\n * SPDX-License-Identifier: MIT\n * SPDX-FileCopyrightText: 2026 The Example contributors\n"  // provenance-allow: fixture, foreign holder text on purpose
        . " * Provenance: original        Spec: none\n * References: none\n */\nint y;\n");
    file_put_contents($tmp . '/src/nohdr.c', $header('The Example contributors', 'Written by somebody else') . "int z;\n");
    // A header inside one string literal: the escape \n that ends the copyright text is followed by the Provenance key.
    file_put_contents($tmp . '/src/oneline.c', 'const char *h = "SPDX-FileCopyrightText: 2026 The Example contributors\\nProvenance: original        Spec: none\\n";' . "\n"  // provenance-allow: fixture, foreign holder text on purpose
        . 'const char *g = "SPDX-FileCopyrightText: 2026 The Example contributors\\nWritten by somebody else\\n";' . "\n");  // provenance-allow: fixture, foreign holder text on purpose
    // Marker fixtures: line 2 carries a marker with a reason, line 3 does not, line 4 has a marker without a reason.
    file_put_contents($tmp . '/src/marked.c', "int a;\nint b; /* provenance-allow: reviewed fixture */\nint c;\nint d; // provenance-allow:\n");
    // Holder fixtures: a statement (line 1), a name mentioned in prose (line 2), a statement with a marker (line 3).
    file_put_contents($tmp . '/src/stmt.c', '/* ' . $copyright('2023 Some Other Corp') . " */\nTested together with Some Other Corp.\n"
        . '/* ' . $copyright('2023 Some Other Corp') . ' */ /* provenance-allow: reviewed fixture */' . "\n");
    // SPDX tag fixtures: a tag name quoted in code (line 1), a tag with a placeholder value (line 2), real tags (lines 3, 4).
    file_put_contents($tmp . '/src/tags.c', "static const char *k = \"SPDX-License-Identifier\";\n// SPDX-License-Identifier: \$license\n"
        . "// SPDX-License-Identifier: MIT AND Foo-1.0 */\n// SPDX-License-Identifier: LicenseRef-Old-Public-Domain\n");  // provenance-allow: fixture, foreign license text on purpose
    // The register as it is on disk: line numbers of the tags of the legacy annotations.
    $regLine = static function (string $needle) use ($tmp): int {
        foreach (preg_split('/\r\n|\n|\r/', (string) file_get_contents($tmp . '/REUSE.toml')) ?: [] as $i => $l) {
            if (str_contains($l, $needle)) {
                return $i + 1;
            }
        }
        return 0;
    };
    $communityDirs = ['CODE_OF_CONDUCT.md' => 'covenant text', 'SECURITY.md' => 'policy', '.github/ISSUE_TEMPLATE/bug.md' => 'template'];
    foreach ($communityDirs as $path => $text) {
        @mkdir(dirname($tmp . '/' . $path), 0777, true);
        file_put_contents($tmp . '/' . $path, "$text\n");
    }

    $entry = static fn(string $path, array $extra = []): array => array_merge(['path' => $path, 'type' => 'file'], $extra);
    $new = static fn(string $spdx, array $holders = []): array => [
        'detected_license_expression_spdx' => $spdx,
        'license_detections' => [['license_expression_spdx' => $spdx, 'matches' => [['license_expression_spdx' => $spdx, 'start_line' => 2]]]],
        'holders' => array_map(static fn(string $h): array => ['holder' => $h, 'start_line' => 3], $holders),
    ];
    // A file whose single match was made by a given rule, line and matcher.
    $by = static fn(string $spdx, string $rule, int $start = 2, string $matcher = '2-aho', ?int $end = null): array => [
        'detected_license_expression_spdx' => $spdx,
        'license_detections' => [['license_expression_spdx' => $spdx, 'matches' => [[
            'license_expression_spdx' => $spdx, 'start_line' => $start, 'end_line' => $end ?? $start, 'matcher' => $matcher, 'rule_identifier' => $rule,
        ]]]],
    ];
    $ruleTable = [];
    foreach (['ref' => 'reference', 'tagrule' => 'tag', 'noticerule' => 'notice', 'textrule' => 'text', 'intro' => 'intro', 'clue' => 'clue'] as $id => $class) {
        $ruleTable[] = ['identifier' => "$id.RULE", 'is_license_' . $class => true];
    }
    $holderAt = static fn(string $name, int $start, ?int $end = null): array => ['holders' => [['holder' => $name, 'start_line' => $start, 'end_line' => $end ?? $start]]];

    /** @var list<array{string,list<array<string,mixed>>,bool|string,?string,?array<string,true>,list<array<string,mixed>>}> $cases */
    $cases = [];
    $run = static function (string $label, array $files, bool|string $expect, ?string $prefix = null, ?array $members = null, ?array $rules = null) use (&$cases, $ruleTable): void {
        $cases[] = [$label, $files, $expect, $prefix, $members, $rules ?? $ruleTable];
    };

    $run('MIT with project holders', [$entry('src/a.c', $new('MIT', ['The Example Community', 'Zed Quux']))], true);
    $run('MIT with the project contributors holder from REUSE.toml', [$entry('src/a.c', $new('MIT', ['The Example contributors']))], true);
    $run('combined holder string', [$entry('src/a.c', $new('MIT', ['The Example Community, Zed Quux']))], true);
    $run('holder with years and Copyright prefix', [$entry('src/a.c', $new('MIT', [$copyright('2026 The Example Community')]))], true);
    $run('no license detected', [$entry('src/a.c', ['holders' => []])], true);
    $run('GPL-2.0-only', [$entry('src/a.c', $new('GPL-2.0-only'))], 'src/a.c');
    $run('MIT AND GPL', [$entry('src/a.c', $new('MIT AND GPL-3.0-or-later'))], 'gpl-3.0-or-later');
    $run('MIT OR Apache', [$entry('src/a.c', $new('MIT OR Apache-2.0'))], 'apache-2.0');  // provenance-allow: fixture, foreign license text on purpose
    $run('unknown reference', [$entry('src/a.c', $new('LicenseRef-scancode-unknown-license-reference'))], 'licenseref-scancode-unknown-license-reference');
    $run('BSD-3-Clause in an ordinary file', [$entry('src/plain.c', $new('BSD-3-Clause'))], 'bsd-3-clause');
    $run('BSD-3-Clause in an adapted file', [$entry('src/adapted.c', $new('MIT AND BSD-3-Clause'))], true);
    $run('GPL in an adapted file', [$entry('src/adapted.c', $new('MIT AND GPL-2.0-only'))], 'gpl-2.0-only');
    $run('foreign holder', [$entry('src/a.c', $new('MIT', ['Some Other Corp']))], 'allowlist');
    $run('one foreign holder among good ones', [$entry('src/a.c', $new('MIT', ['Zed Quux, Some Other Corp']))], 'allowlist');
    $run('holder as a bare string list', [$entry('src/a.c', ['holders' => ['Some Other Corp']])], 'allowlist');
    $run('older layout: licenses list', [$entry('src/a.c', ['licenses' => [['key' => 'gpl-3.0', 'spdx_license_key' => 'GPL-3.0-only', 'start_line' => 5]], 'holders' => []])], 'gpl-3.0-only');
    $run('older layout: MIT key', [$entry('src/a.c', ['licenses' => [['key' => 'mit', 'spdx_license_key' => 'MIT']], 'license_expressions' => ['mit'], 'holders' => [['holder' => 'Zed Quux']]])], true);
    $run('older layout: bsd-new key is not MIT', [$entry('src/a.c', ['license_expressions' => ['bsd-new']])], 'bsd-3-clause');
    $run('legacy is not judged', [$entry('legacy/x.c', $new('GPL-2.0-only', ['Someone']))], true);
    $run('third-party directories are not judged', [$entry('tools/third_party/x/y.php', $new('BSD-3-Clause', ['The PHP Group'])), $entry('third_party/z.c', $new('Apache-2.0'))], true);
    $run('vendor is not judged', [$entry('vendor/a/b.php', $new('Apache-2.0'))], true);
    $run('override annotation: CC-BY-4.0 and its copyright text', [$entry('docs/special.md', $new('CC-BY-4.0', ['Special authors']))], true);
    $run('override annotation does not cover other files', [$entry('README.md', $new('CC-BY-4.0'))], 'cc-by-4.0');
    $run('override annotation does not allow other licenses', [$entry('docs/special.md', $new('GPL-3.0-only'))], 'gpl-3.0-only');
    $run('override annotation does not allow foreign holders', [$entry('docs/special.md', $new('CC-BY-4.0', ['Some Other Corp']))], 'allowlist');
    $run('override annotation holders are not allowed in other files', [$entry('README.md', $new('MIT', ['Special authors']))], 'allowlist');
    $run('directory entries are ignored', [['path' => 'src', 'type' => 'directory'], $entry('src/a.c', $new('MIT'))], true);
    $run('scan root prefix is stripped automatically', [['path' => 'repo', 'type' => 'directory'], $entry('repo/legacy/x.c', $new('GPL-2.0-only')), $entry('repo/src/a.c', $new('GPL-2.0-only'))], 'src/a.c');
    $run('scan root prefix given explicitly', [$entry('ws/src/a.c', $new('GPL-2.0-only'))], 'src/a.c', 'ws');
    $run('line numbers come from the first match', [$entry('src/a.c', $new('GPL-2.0-only'))], 'src/a.c');

    // A holder that ScanCode continued onto the Provenance line of the header.
    $spill = static fn(string $name, int $start = 3, int $end = 4): array => ['holders' => [['holder' => $name, 'start_line' => $start, 'end_line' => $end]]];
    $run('holder continued onto the Provenance line', [$entry('src/hdr.c', $spill('The Example contributors Provenance original Spec'))], true);
    $run('holder continued onto the Provenance line (bare word)', [$entry('src/hdr.c', $spill('The Example contributors Provenance'))], true);
    $run('a foreign holder before the Provenance line is still foreign', [$entry('src/hdr.c', $spill('Some Other Corp Provenance original Spec'))], 'allowlist');
    $run('the continuation is cut only after a real Provenance line', [$entry('src/nohdr.c', $spill('The Example contributors Provenance original Spec'))], 'allowlist');
    $run('the continuation must be exactly the next line', [$entry('src/hdr.c', $spill('The Example contributors Provenance original Spec', 3, 5))], 'allowlist');
    $run('holder continued onto a Provenance key in the same string literal', [$entry('src/oneline.c', $spill('The Example contributors Provenance original Spec', 1, 1))], true);
    $run('a foreign holder before a Provenance key in the same string literal is still foreign', [$entry('src/oneline.c', $spill('Some Other Corp Provenance original Spec', 1, 1))], 'allowlist');
    $run('the same-line continuation needs a Provenance key after the escape', [$entry('src/oneline.c', $spill('The Example contributors Provenance original Spec', 2, 2))], 'allowlist');
    $run('a holder on the header line itself needs no cut', [$entry('src/hdr.c', $spill('The Example contributors', 3, 3))], true);

    // Only files of the repository are judged (members); output of tools run in the checkout is not.
    $members = ['src/a.c' => true, 'src/plain.c' => true];
    $run('a file outside the repository set is not judged', [$entry('composer.lock', $new('BSD-3-Clause', ['Some Other Corp']))], true, null, $members);
    $run('a file of the repository set is judged', [$entry('src/a.c', $new('GPL-2.0-only'))], 'src/a.c', null, $members);
    $run('no repository set: every file is judged', [$entry('composer.lock', $new('BSD-3-Clause'))], 'composer.lock');
    $run('the repository set is matched after the scan root prefix is stripped', [['path' => 'ws', 'type' => 'directory'], $entry('ws/composer.lock', $new('BSD-3-Clause')), $entry('ws/src/a.c', $new('GPL-2.0-only'))], 'src/a.c', null, $members);

    // Policy P1-32 rule 1: claims versus mentions.
    $run('P1-32 mention: a license reference rule is ignored', [$entry('src/a.c', $by('GPL-2.0-only', 'ref.RULE'))], true);
    $run('P1-32 claim: a tag rule in a src file fails', [$entry('src/a.c', $by('GPL-2.0-only', 'tagrule.RULE'))], 'gpl-2.0-only');
    $run('P1-32 claim: a notice rule in a src file fails', [$entry('src/a.c', $by('GPL-2.0-only', 'noticerule.RULE'))], 'gpl-2.0-only');
    $run('P1-32 claim: a text rule in a src file fails', [$entry('src/a.c', $by('GPL-2.0-only', 'textrule.RULE'))], 'gpl-2.0-only');
    $run('P1-32 claim: the SPDX tag matcher is a claim without rule data', [$entry('src/a.c', $by('GPL-2.0-only', 'synthetic-id', 2, '1-spdx-id'))], 'gpl-2.0-only');
    $run('P1-32 mention: an introduction is not a claim', [$entry('src/a.c', $by('GPL-2.0-only', 'intro.RULE'))], true);
    $run('P1-32 mention: a clue is not a claim', [$entry('src/a.c', $by('GPL-2.0-only', 'clue.RULE'))], true);
    $run('P1-32 strict: a rule without a class counts as a claim', [$entry('src/a.c', $by('GPL-2.0-only', 'other.RULE'))], 'gpl-2.0-only');
    $run('P1-32 strict: a report without rule classes counts every rule as a claim', [$entry('src/a.c', $by('GPL-2.0-only', 'ref.RULE'))], 'gpl-2.0-only', null, null, []);
    $run('P1-32 older layout: the matched rule says reference', [$entry('src/a.c', ['licenses' => [['spdx_license_key' => 'GPL-2.0-only', 'start_line' => 2, 'matched_rule' => ['is_license_reference' => true]]]])], true);
    $run('P1-32 older layout: the matched rule says notice', [$entry('src/a.c', ['licenses' => [['spdx_license_key' => 'GPL-2.0-only', 'start_line' => 2, 'matched_rule' => ['is_license_notice' => true]]]])], 'gpl-2.0-only');
    $run('P1-32 a file-level expression that no match explains is judged', [$entry('src/a.c', ['detected_license_expression_spdx' => 'MIT AND GPL-2.0-only', 'license_detections' => [['matches' => [['license_expression_spdx' => 'MIT', 'start_line' => 2, 'rule_identifier' => 'ref.RULE']]]]])], 'gpl-2.0-only');
    $run('P1-32 tag name: a quoted tag name has no identifier and is ignored', [$entry('src/tags.c', $by('LicenseRef-scancode-unknown-spdx', 'synthetic-id', 1, '1-spdx-id'))], true);
    $run('P1-32 tag name: a placeholder value is ignored', [$entry('src/tags.c', $by('LicenseRef-scancode-unknown-spdx', 'synthetic-id', 2, '1-spdx-id'))], true);
    $run('P1-32 tag name: a written identifier is judged', [$entry('src/tags.c', $by('LicenseRef-scancode-unknown-spdx', 'synthetic-id', 3, '1-spdx-id'))], 'foo-1.0');
    $run('P1-32 tag name: the known part of a mixed expression is judged too', [$entry('src/tags.c', $by('GPL-2.0-only OR LicenseRef-scancode-unknown-spdx', 'synthetic-id', 1, '1-spdx-id'))], 'gpl-2.0-only');
    $run('P1-32 holder: a name in prose is not a copyright statement', [$entry('src/stmt.c', $holderAt('Some Other Corp', 2))], true);
    $run('P1-32 holder: a foreign copyright statement fails', [$entry('src/stmt.c', $holderAt('Some Other Corp', 1))], 'allowlist');
    $run('P1-32 holder: a project holder in a statement passes', [$entry('src/stmt.c', $holderAt('Zed Quux', 1))], true);

    // Rule 2: the attribution registers.
    $run('P1-32 register: an intake license is allowed in REUSE.toml', [$entry('REUSE.toml', $by('Apache-2.0', 'tagrule.RULE', $regLine('BSD-2-Clause'), '1-spdx-id'))], true);
    $run('P1-32 register: BSD-2-Clause in REUSE.toml', [$entry('REUSE.toml', $by('BSD-2-Clause', 'tagrule.RULE', $regLine('BSD-2-Clause'), '1-spdx-id'))], true);
    $run('P1-32 register: a license declared for legacy/ is allowed', [$entry('REUSE.toml', $by('GD', 'tagrule.RULE', $regLine('"GD"'), '1-spdx-id'))], true);
    $run('P1-32 register: a license declared for legacy/ is not allowed in a src file', [$entry('src/a.c', $by('GD', 'tagrule.RULE', 2, '1-spdx-id'))], 'gd');
    $run('P1-32 register: an unknown tag value is resolved from the line', [$entry('REUSE.toml', $by('LicenseRef-scancode-unknown-spdx', 'tagrule.RULE', $regLine('LicenseRef-Old-Public-Domain'), '1-spdx-id'))], true);
    $run('P1-32 register: a license nobody declared fails in REUSE.toml', [$entry('REUSE.toml', $by('GPL-3.0-only', 'tagrule.RULE', $regLine('BSD-2-Clause'), '1-spdx-id'))], 'gpl-3.0-only');
    $run('P1-32 register: a license that REUSE.toml declares only outside legacy/ fails', [$entry('REUSE.toml', $by('CC-BY-4.0', 'tagrule.RULE', $regLine('CC-BY-4.0'), '1-spdx-id'))], 'cc-by-4.0');
    $run('P1-32 register: the licenses declared for legacy/ stay forbidden in a src file (unknown tag value)', [$entry('src/tags.c', $by('LicenseRef-scancode-unknown-spdx', 'tagrule.RULE', 4, '1-spdx-id'))], 'licenseref-old-public-domain');
    $run('P1-32 register: NOTICE may carry a notice of an intake license', [$entry('NOTICE', $by('Unlicense', 'noticerule.RULE'))], true);
    $run('P1-32 register: NOTICE may not carry a GPL notice', [$entry('NOTICE', $by('GPL-2.0-only', 'noticerule.RULE'))], 'gpl-2.0-only');
    $run('P1-32 register: LICENSE keeps the MIT text', [$entry('LICENSE', $by('MIT', 'textrule.RULE', 6))], true);
    $run('P1-32 register: a holder that REUSE.toml declares is allowed in REUSE.toml', [$entry('REUSE.toml', $holderAt('Old Graphics Lab', $regLine('Old Graphics Lab')))], true);
    $run('P1-32 register: a holder that nothing declares fails in REUSE.toml', [$entry('REUSE.toml', $holderAt('Unlisted Holder Inc', $regLine('Old Graphics Lab')))], 'allowlist');
    $run('P1-32 register: the holders of REUSE.toml are not allowed in a src file', [$entry('src/stmt.c', $holderAt('Old Graphics Lab', 1))], 'allowlist');

    // Rule 3: community files.
    foreach (array_keys($communityDirs) as $path) {
        $run("P1-32 community: $path is exempt", [$entry($path, $by('GPL-2.0-only', 'tagrule.RULE') + $holderAt('Some Other Corp', 1))], true);
    }
    $run('P1-32 community: a look-alike path is not exempt', [$entry('docs/SECURITY.md', $by('GPL-2.0-only', 'tagrule.RULE'))], 'gpl-2.0-only');

    // Rule 4: line markers.
    $run('P1-32 marker: a marker with a reason on the match line is honoured', [$entry('src/marked.c', $by('GPL-2.0-only', 'tagrule.RULE', 2))], true);
    $run('P1-32 marker: the marker must be on the line of the match', [$entry('src/marked.c', $by('GPL-2.0-only', 'tagrule.RULE', 3))], 'gpl-2.0-only');
    $run('P1-32 marker: a marker without a reason is not honoured', [$entry('src/marked.c', $by('GPL-2.0-only', 'tagrule.RULE', 4))], 'gpl-2.0-only');
    $run('P1-32 marker: a multi-line match is honoured when one of its lines has the marker', [$entry('src/marked.c', $by('GPL-2.0-only', 'tagrule.RULE', 1, '2-aho', 2))], true);
    $run('P1-32 marker: a copyright statement with a marker is honoured', [$entry('src/stmt.c', $holderAt('Some Other Corp', 3))], true);
    $run('P1-32 marker: a copyright statement without a marker fails', [$entry('src/stmt.c', $holderAt('Some Other Corp', 1))], 'allowlist');

    $runCases = static function (array $mutants) use (&$cases, $tmp): array {
        $bad = [];
        foreach ($cases as [$label, $files, $expect, $prefix, $members, $rules]) {
            try {
                $res = sc_judge(['files' => $files, 'license_rule_references' => $rules], $tmp, $prefix, $members, $unused, $mutants);
            } catch (ScError $e) {
                $bad[] = "$label (error: " . $e->getMessage() . ')';
                continue;
            }
            if ($expect === true) {
                $ok = $res === [];
            } else {
                $ok = false;
                foreach ($res as [$p, , $m]) {
                    if ($p === $expect || str_contains($m, $expect)) {
                        $ok = true;
                    }
                }
            }
            if (!$ok) {
                $bad[] = "$label (got " . ($res === [] ? 'no findings' : $res[0][0] . ' ' . $res[0][2]) . ')';
            }
        }
        return $bad;
    };

    $total += count($cases);
    foreach ($runCases([]) as $msg) {
        $failed++;
        echo "FAIL $msg\n";
    }

    // Mutation checks: with one policy rule switched off at a time, some case must fail.
    $mutants = ['no-reference', 'classes-ignored', 'unclassified-ignored', 'no-register', 'register-open', 'no-legacy-licenses',
        'no-register-holders', 'no-community', 'no-marker', 'marker-anywhere', 'no-prose', 'holders-ignored', 'no-tag-name'];
    foreach ($mutants as $m) {
        $total++;
        if ($runCases([$m]) === []) {
            $failed++;
            echo "FAIL mutation '$m' is not noticed by any case\n";
        }
    }

    // The counters of a run: what each rule ignored.
    $total++;
    $stats = null;
    $res = sc_judge(['files' => [
        $entry('src/a.c', $by('GPL-2.0-only', 'ref.RULE')),
        $entry('src/plain.c', $by('GPL-2.0-only', 'ref.RULE', 1)),
        $entry('src/marked.c', $by('GPL-2.0-only', 'tagrule.RULE', 2)),
        $entry('SECURITY.md', $by('GPL-2.0-only', 'tagrule.RULE')),
        $entry('src/stmt.c', $holderAt('Some Other Corp', 2)),
        $entry('src/b.c', $by('MIT', 'tagrule.RULE')),
        $entry('src/c.c', $by('GPL-2.0-only', 'tagrule.RULE')),
    ], 'license_rule_references' => $ruleTable], $tmp, null, null, $stats);
    $ign = $stats['lic']['ignored'] ?? [];
    if (count($res) !== 1 || ($ign['rule is a license reference'] ?? 0) !== 2 || ($ign['provenance-allow marker'] ?? 0) !== 1
        || ($ign['community file'] ?? 0) !== 1 || ($stats['lic']['accepted'] ?? 0) !== 1 || ($stats['lic']['total'] ?? 0) !== 6
        || ($stats['holder']['ignored']['name in prose, not a copyright statement'] ?? 0) !== 1) {
        $failed++;
        echo 'FAIL counters of a run (' . json_encode($stats) . ")\n";
    }

    $total++;
    $res = sc_judge(['files' => [$entry('src/a.c', $new('GPL-2.0-only'))]], $tmp);
    if ($res === [] || $res[0][1] !== 2) {
        $failed++;
        echo "FAIL finding carries the match line\n";
    }
    $total++;
    $threw = false;
    try {
        sc_judge(['files' => []], $tmp);
    } catch (ScError) {
        $threw = true;
    }
    if (!$threw) {
        $failed++;
        echo "FAIL an empty report must be an error\n";
    }
    $total++;
    $names = sc_holders_of_line('Example. ' . $copyright('2023-2026 The Example Community, Zed Quux') . '. MIT License (see LICENSE).');
    if ($names !== ['example community', 'zed quux']) {
        $failed++;
        echo 'FAIL copyright line parsing (' . json_encode($names) . ")\n";
    }
    $total++;
    if (sc_written_ids(['/* SPDX-License-Identifier: (MIT OR Apache-2.0) */', '# SPDX-License-Identifier = "GD"', "'SPDX-License-Identifier',"]) !== ['mit', 'apache-2.0', 'gd']) {  // provenance-allow: fixture, foreign license text on purpose
        $failed++;
        echo "FAIL reading written identifiers\n";
    }

    // The community list must not drift from the one in provenance.php (which also names the legacy license texts).
    $pv = __DIR__ . '/provenance.php';
    if (is_file($pv)) {
        $total++;
        $src = (string) preg_replace('~//[^\n]*~', '', (string) file_get_contents($pv));
        $theirs = [];
        if (preg_match('/COMMUNITY_EXEMPT\s*=\s*\[(.*?)\];/s', $src, $m) === 1 && preg_match_all("/'([^']+)'/", $m[1], $q) > 0) {
            $theirs = array_values(array_diff($q[1], ['legacy/LICENSES/']));
        }
        $mine = SC_COMMUNITY;
        sort($mine);
        sort($theirs);
        if ($mine !== $theirs) {
            $failed++;
            echo 'FAIL the community list differs from COMMUNITY_EXEMPT in provenance.php (' . json_encode($theirs) . ")\n";
        }
    }

    // sc_repo_files against a real git checkout: tracked, untracked and ignored files.
    $total++;
    $repo = $tmp . '/checkout';
    mkdir($repo . '/sub', 0777, true);
    file_put_contents($repo . '/tracked.txt', "t\n");
    file_put_contents($repo . '/sub/untracked.txt', "u\n");
    file_put_contents($repo . '/composer.lock', "{}\n");
    file_put_contents($repo . '/.gitignore', "composer.lock\nvendor/\n");
    @mkdir($repo . '/vendor', 0777, true);
    file_put_contents($repo . '/vendor/x.php', "<?php\n");
    $git = static function (array $args) use ($repo): bool {
        $proc = @proc_open(array_merge(['git', '-C', $repo], $args), [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes);
        if (!is_resource($proc)) {
            return false;
        }
        stream_get_contents($pipes[1]);
        stream_get_contents($pipes[2]);
        fclose($pipes[1]);
        fclose($pipes[2]);
        return proc_close($proc) === 0;
    };
    if (!$git(['init', '--quiet']) || !$git(['add', 'tracked.txt'])) {
        echo "SKIP sc_repo_files (git is not available)\n";
        $total--;
    } else {
        $set = sc_repo_files($repo);
        $want = ['.gitignore', 'sub/untracked.txt', 'tracked.txt'];
        $got = $set === null ? [] : array_keys($set);
        sort($got);
        if ($got !== $want) {
            $failed++;
            echo 'FAIL repository file set (' . json_encode($got) . ")\n";
        }
    }
    $total++;
    if (sc_repo_files($tmp . '/src') !== null) {
        $failed++;
        echo "FAIL a directory without .git has no repository file set\n";
    }

    sc_rm($tmp);
    echo "scancode_gate self-test: " . ($total - $failed) . " passed, $failed failed\n";
    return $failed === 0 ? 0 : 1;
}

exit(sc_main($argv));
