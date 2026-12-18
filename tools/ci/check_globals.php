<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#static-analysis
 * References: GNU binutils readelf and nm output formats; LLVM llvm-nm and llvm-objdump output formats;
 *             Apple nm -m output format; ELF, Mach-O and COFF section naming conventions
 *
 * Writable-data check for the core library. libndcore must define no objects in writable sections:
 * all state lives in explicit contexts, not in globals.
 *
 *   php tools/ci/check_globals.php --obj <files|lib> --format elf|macho|coff [--allow <file>]
 *                                  [--readelf <path>] [--nm <path>] [--objdump <path>]
 *   php tools/ci/check_globals.php --self-test
 *
 * ELF:    readelf -SW and readelf -sW; sections .data*, .bss*, .tdata*, .tbss* (the read-only-after-relocation
 *         sections .data.rel.ro* are not writable at run time and are not flagged).
 * Mach-O: nm -m; sections __DATA,__data, __DATA,__bss, __DATA,__common, __thread_*, and common symbols. The
 *         linker-private section labels "ltmpN" that LLVM emits for arm64 mark sections, not objects: they are
 *         ignored when a named symbol defines the section and reported as "<no symbol>" when none does.
 * COFF:   llvm-nm type letters D d B b (and C), plus the .tls$ thread-local section (read through llvm-objdump -t).
 *
 * Exceptions come from an allow file with one entry per line: "symbol section reason ref". The symbol and the
 * section are fnmatch patterns (section "tls" stands for every thread-local section). The reason may hold
 * several words; the last word is the reference, a specification anchor such as docs/spec/build.md#static-analysis
 * that justifies the entry. Lines starting with # are comments.
 * Exit status: 0 clean, 1 findings, 2 usage or tool error.
 */

declare(strict_types=1);

if (PHP_VERSION_ID < 80300) {
    fwrite(STDERR, "check_globals.php needs PHP 8.3 or newer\n");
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

final class GlobalsError extends RuntimeException
{
}

/** One writable definition. */
final class GlobalsHit
{
    public function __construct(
        public string $member,
        public string $symbol,
        public string $section,
        public bool $tls,
    ) {
    }
}

/** @return list<array{symbol:string,section:string,reason:string,ref:string,used:bool}> */
function globals_parse_allow(string $text): array
{
    $out = [];
    foreach (preg_split('/\r\n|\n|\r/', $text) ?: [] as $n => $line) {
        $t = trim($line);
        if ($t === '' || $t[0] === '#') {
            continue;
        }
        $parts = preg_split('/\s+/', $t);
        if ($parts === false || count($parts) < 4) {
            throw new GlobalsError('allow file line ' . ($n + 1) . ': need "symbol section reason ref"');
        }
        $ref = array_pop($parts);
        $symbol = array_shift($parts);
        $section = array_shift($parts);
        $out[] = ['symbol' => (string) $symbol, 'section' => (string) $section, 'reason' => implode(' ', $parts), 'ref' => (string) $ref, 'used' => false];
    }
    return $out;
}

/** Strip platform decoration so one allow entry covers every format. */
function globals_norm_symbol(string $s): string
{
    $s = preg_replace('/\$tlv\$init$/', '', $s) ?? $s;
    $s = preg_replace('/@@?[A-Za-z0-9_.]+$/', '', $s) ?? $s;
    return $s;
}

/**
 * @param list<GlobalsHit> $hits
 * @param list<array{symbol:string,section:string,reason:string,ref:string,used:bool}> $allow
 * @return list<GlobalsHit> hits that no allow entry covers
 */
function globals_filter(array $hits, array &$allow, bool $stripUnderscore): array
{
    $out = [];
    foreach ($hits as $h) {
        $names = [globals_norm_symbol($h->symbol)];
        if ($stripUnderscore && str_starts_with($names[0], '_')) {
            $names[] = substr($names[0], 1);
        }
        $covered = false;
        foreach ($allow as $i => $a) {
            $secOk = $a['section'] === 'tls' ? $h->tls : fnmatch($a['section'], $h->section);
            if (!$secOk) {
                continue;
            }
            foreach ($names as $nm) {
                if (fnmatch($a['symbol'], $nm)) {
                    $allow[$i]['used'] = true;
                    $covered = true;
                    break;
                }
            }
            if ($covered) {
                break;
            }
        }
        if (!$covered) {
            $out[] = $h;
        }
    }
    return $out;
}

// ------------------------------------------------------------------ ELF

function globals_elf_writable(string $section): bool
{
    if (preg_match('/^\.data\.rel\.ro(\.|$)/', $section) === 1) {
        return false;
    }
    return preg_match('/^\.(data|bss|tdata|tbss|sdata|sbss|ldata|lbss)(\.|$)/', $section) === 1;
}

function globals_elf_tls(string $section): bool
{
    return preg_match('/^\.(tdata|tbss)(\.|$)/', $section) === 1;
}

/**
 * Split readelf output into blocks per archive member ("File: lib(member)" lines); the empty key is a single object.
 *
 * @return array<string,string>
 */
function globals_split_members(string $text): array
{
    $blocks = [];
    $cur = '';
    $buf = [];
    foreach (preg_split('/\r\n|\n|\r/', $text) ?: [] as $l) {
        if (preg_match('/^File:\s+(.+?)\s*$/', $l, $m) === 1) {
            $blocks[$cur] = ($blocks[$cur] ?? '') . implode("\n", $buf) . "\n";
            $cur = $m[1];
            $buf = [];
            continue;
        }
        $buf[] = $l;
    }
    $blocks[$cur] = ($blocks[$cur] ?? '') . implode("\n", $buf) . "\n";
    return $blocks;
}

/**
 * @return list<GlobalsHit>
 */
function globals_parse_elf(string $sectionsText, string $symbolsText, int &$seen = 0): array
{
    $secBlocks = globals_split_members($sectionsText);
    $symBlocks = globals_split_members($symbolsText);
    $hits = [];
    foreach ($secBlocks as $member => $block) {
        $sections = [];
        foreach (explode("\n", $block) as $l) {
            if (preg_match('/^\s*\[\s*(\d+)\]\s+(\S+)\s+(\S+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s*([A-Za-z]*)\s+(\d+)\s+(\d+)\s+(\d+)\s*$/', $l, $m) === 1 && (int) $m[1] > 0) {
                $sections[(int) $m[1]] = ['name' => $m[2], 'type' => $m[3], 'size' => (int) hexdec($m[6]), 'flags' => $m[8]];
                $seen++;
            }
        }
        $flagged = [];
        foreach (explode("\n", $symBlocks[$member] ?? '') as $l) {
            if (preg_match('/^\s*\d+:\s+[0-9a-f]+\s+(?:\d+|0x[0-9a-f]+)\s+(\w+)\s+(\w+)\s+\w+\s+(\S+)(?:\s+(\S.*))?$/', $l, $m) !== 1) {
                continue;
            }
            [, $type, , $ndx] = $m;
            $name = trim($m[4] ?? '');
            if ($type === 'FILE' || $type === 'SECTION' || $type === 'FUNC') {
                continue;
            }
            if ($ndx === 'COM') {
                $hits[] = new GlobalsHit($member, $name, 'COMMON', false);
                continue;
            }
            if (preg_match('/^\d+$/', $ndx) !== 1 || !isset($sections[(int) $ndx])) {
                continue;
            }
            $sec = $sections[(int) $ndx];
            if (globals_elf_writable($sec['name'])) {
                $hits[] = new GlobalsHit($member, $name, $sec['name'], globals_elf_tls($sec['name']) || $type === 'TLS');
                $flagged[(int) $ndx] = true;
            }
        }
        foreach ($sections as $idx => $sec) {
            if (globals_elf_writable($sec['name']) && $sec['size'] > 0 && !isset($flagged[$idx])) {
                $hits[] = new GlobalsHit($member, '<no symbol>', $sec['name'], globals_elf_tls($sec['name']));
            }
        }
    }
    return $hits;
}

// ---------------------------------------------------------------- Mach-O

/**
 * Classify the section field of an nm -m line ("segment,section" or "common").
 *
 * @return array{0:bool,1:bool} writable, thread-local
 */
function globals_macho_section(string $sect): array
{
    $sec = str_contains($sect, ',') ? trim(explode(',', $sect, 2)[1]) : $sect;
    $tls = str_starts_with($sec, '__thread_');
    $writable = $sect === '__DATA,__data' || $sect === '__DATA,__bss' || $sect === '__DATA,__common'
        || $sect === 'common' || $tls;
    return [$writable, $tls];
}

/** @return list<GlobalsHit> */
function globals_parse_macho(string $text, int &$seen = 0): array
{
    $hits = [];
    $labelled = [];
    $named = [];
    $member = '';
    foreach (preg_split('/\r\n|\n|\r/', $text) ?: [] as $l) {
        if (preg_match('/^(.+?):$/', $l, $m) === 1 && !str_contains($l, ' ')) {
            $member = $m[1];
            continue;
        }
        if (preg_match('/^\s*(?:[0-9a-f]+\s+)?\(([^)]*)\)\s+(?:\([^)]*\)\s+)*(external|non-external)\s+(?:\[[^\]]*\]\s+)*(\S.*?)\s*$/', $l, $m) !== 1) {
            continue;
        }
        $sect = $m[1];
        $name = $m[3];
        $seen++;
        // LLVM's arm64 Mach-O assembler puts a linker-private label "ltmpN" at the start of every section so
        // that relocations name a symbol rather than a section. It marks the section, not an object (a C
        // symbol is "_ltmpN"): note the section and report it below only when no named symbol defines it.
        if ($m[2] === 'non-external' && preg_match('/^ltmp\d+$/', $name) === 1) {
            $labelled[$member][$sect] = true;
            continue;
        }
        $named[$member][$sect] = true;
        [$writable, $tls] = globals_macho_section($sect);
        if ($writable) {
            $hits[] = new GlobalsHit($member, $name, $sect === 'common' ? '__DATA,__common' : $sect, $tls);
        }
    }
    foreach ($labelled as $mem => $sections) {
        foreach (array_keys($sections) as $sect) {
            [$writable, $tls] = globals_macho_section((string) $sect);
            if ($writable && !isset($named[$mem][$sect])) {
                $hits[] = new GlobalsHit((string) $mem, '<no symbol>', (string) $sect, $tls);
            }
        }
    }
    return $hits;
}

// ------------------------------------------------------------------ COFF

/**
 * @return array<string,array<string,string>> member => (symbol => section name), from llvm-objdump -t
 */
function globals_parse_objdump(string $text): array
{
    $out = [];
    $member = '';
    $secNames = [];
    foreach (preg_split('/\r\n|\n|\r/', $text) ?: [] as $l) {
        if (preg_match('/^(.+?):\s+file format\s/', $l, $m) === 1) {
            $member = globals_member_label($m[1]);
            $secNames = [];
            continue;
        }
        if (preg_match('/^\[\s*\d+\]\(sec\s+(-?\d+)\)\(fl\s+0x[0-9a-f]+\)\(ty\s+\d+\)\(scl\s+(\d+)\)\s+\(nx\s+(\d+)\)\s+0x[0-9a-f]+\s+(.+?)\s*$/', $l, $m) !== 1) {
            continue;
        }
        $sec = (int) $m[1];
        $name = $m[4];
        if ((int) $m[2] === 3 && (int) $m[3] >= 1 && $name !== '' && $name[0] === '.' && !isset($secNames[$sec])) {
            $secNames[$sec] = $name;
            continue;
        }
        if ($sec > 0 && isset($secNames[$sec])) {
            $out[$member][$name] = $secNames[$sec];
        }
    }
    return $out;
}

/** "lib.lib(member.obj)" and "member.obj:" both become "member.obj"; a plain path stays as is. */
function globals_member_label(string $s): string
{
    $s = trim($s);
    if (preg_match('/\(([^()]+)\)$/', $s, $m) === 1) {
        return $m[1];
    }
    return $s;
}

/**
 * @param array<string,array<string,string>> $sections symbol => section from objdump (may be empty)
 * @return list<GlobalsHit>
 */
function globals_parse_coff(string $nmText, array $sections, int &$seen = 0): array
{
    $hits = [];
    $member = '';
    foreach (preg_split('/\r\n|\n|\r/', $nmText) ?: [] as $l) {
        if ($l === '') {
            continue;
        }
        if (preg_match('/^(\S.*):$/', $l, $m) === 1) {
            $member = globals_member_label($m[1]);
            continue;
        }
        if (preg_match('/^(?:[0-9a-fA-F]+)?\s+([A-Za-z?-])\s+(\S.*?)\s*$/', $l, $m) !== 1) {
            continue;
        }
        [, $letter, $name] = $m;
        $seen++;
        if (!in_array($letter, ['D', 'd', 'B', 'b', 'C'], true) || $name[0] === '.') {
            continue;
        }
        $sec = $sections[$member][$name] ?? ($letter === 'D' || $letter === 'd' ? '.data' : '.bss');
        $hits[] = new GlobalsHit($member, $name, $sec, str_starts_with($sec, '.tls'));
    }
    return $hits;
}

// ------------------------------------------------------------------- CLI

/** @return array{0:int,1:string,2:string} */
function globals_run(array $cmd): array
{
    $out = tempnam(sys_get_temp_dir(), 'cgo');
    $err = tempnam(sys_get_temp_dir(), 'cge');
    if ($out === false || $err === false) {
        throw new GlobalsError('cannot create a temporary file');
    }
    try {
        $pipes = [];
        $run = $cmd;
        if (DIRECTORY_SEPARATOR === '\\' && preg_match('/\.(cmd|bat)$/i', $cmd[0]) === 1) {
            $q = [];
            foreach ($cmd as $a) {
                $q[] = preg_match('/[\s&|<>()^"%!,;=]/', $a) === 1 ? '"' . str_replace('"', '""', $a) . '"' : $a;
            }
            $run = 'cmd /d /s /c "' . implode(' ', $q) . '"';
        }
        $proc = @proc_open($run, [0 => ['pipe', 'r'], 1 => ['file', $out, 'w'], 2 => ['file', $err, 'w']], $pipes);
        if (!is_resource($proc)) {
            throw new GlobalsError('cannot start ' . $cmd[0]);
        }
        fclose($pipes[0]);
        $code = proc_close($proc);
        return [$code, (string) file_get_contents($out), (string) file_get_contents($err)];
    } finally {
        @unlink($out);
        @unlink($err);
    }
}

/** @param list<string> $argv */
function globals_main(array $argv): int
{
    $objs = [];
    $opt = ['format' => null, 'allow' => null, 'readelf' => 'readelf', 'nm' => null, 'objdump' => null];
    $n = count($argv);
    try {
        for ($i = 1; $i < $n; $i++) {
            $a = $argv[$i];
            if ($a === '--self-test') {
                return globals_self_test();
            }
            if (!str_starts_with($a, '--')) {
                throw new GlobalsError("unexpected argument $a");
            }
            $name = substr($a, 2);
            $val = null;
            if (($eq = strpos($name, '=')) !== false) {
                $val = substr($name, $eq + 1);
                $name = substr($name, 0, $eq);
            }
            if (!in_array($name, ['obj', 'format', 'allow', 'readelf', 'nm', 'objdump'], true)) {
                throw new GlobalsError("unknown option --$name");
            }
            $val ??= $argv[++$i] ?? throw new GlobalsError("option --$name needs a value");
            if ($name === 'obj') {
                foreach (explode(',', $val) as $one) {
                    $one = trim($one);
                    if ($one === '') {
                        continue;
                    }
                    $g = str_contains($one, '*') ? (glob($one) ?: []) : [$one];
                    foreach ($g as $f) {
                        $objs[] = $f;
                    }
                }
            } else {
                $opt[$name] = $val;
            }
        }
        if ($objs === [] || !in_array($opt['format'], ['elf', 'macho', 'coff'], true)) {
            throw new GlobalsError('usage: check_globals.php --obj <files|lib> --format elf|macho|coff [--allow <file>]');
        }
        foreach ($objs as $o) {
            if (!is_file($o)) {
                throw new GlobalsError("object file not found: $o");
            }
        }
        $allowFile = $opt['allow'] ?? __DIR__ . '/globals-allow.txt';
        $allow = [];
        if (is_file($allowFile)) {
            $allow = globals_parse_allow((string) file_get_contents($allowFile));
        } elseif ($opt['allow'] !== null) {
            throw new GlobalsError("allow file not found: $allowFile");
        }

        $hits = [];
        $seen = 0;
        $strip = false;
        if ($opt['format'] === 'elf') {
            [$c1, $secs, $e1] = globals_run(array_merge([(string) $opt['readelf'], '-SW'], $objs));
            [$c2, $syms, $e2] = globals_run(array_merge([(string) $opt['readelf'], '-sW'], $objs));
            if ($c1 !== 0 || $c2 !== 0) {
                throw new GlobalsError('readelf failed: ' . trim($e1 . $e2));
            }
            $hits = globals_parse_elf($secs, $syms, $seen);
        } elseif ($opt['format'] === 'macho') {
            $strip = true;
            [$c, $out, $e] = globals_run(array_merge([$opt['nm'] ?? 'nm', '-m'], $objs));
            if ($c !== 0) {
                throw new GlobalsError('nm -m failed: ' . trim($e));
            }
            $hits = globals_parse_macho($out, $seen);
        } else {
            $nm = (string) ($opt['nm'] ?? 'llvm-nm');
            [$c, $out, $e] = globals_run(array_merge([$nm], $objs));
            if ($c !== 0) {
                throw new GlobalsError('llvm-nm failed: ' . trim($e));
            }
            $objdump = $opt['objdump'];
            if ($objdump === null) {
                $dir = dirname($nm);
                $cand = ($dir === '.' ? '' : $dir . '/') . 'llvm-objdump' . (DIRECTORY_SEPARATOR === '\\' ? '.exe' : '');
                $objdump = ($dir !== '.' && is_file($cand)) ? $cand : 'llvm-objdump';
            }
            $sections = [];
            [$c2, $dump] = globals_run(array_merge([(string) $objdump, '-t'], $objs));
            if ($c2 === 0) {
                $sections = globals_parse_objdump($dump);
            } else {
                fwrite(STDERR, "check_globals.php: llvm-objdump unavailable; section names come from the nm letters\n");
            }
            $hits = globals_parse_coff($out, $sections, $seen);
        }
        if ($seen === 0) {
            throw new GlobalsError('the tool output held no sections or symbols; wrong --format or tool?');
        }
        $bad = globals_filter($hits, $allow, $strip);
        foreach ($allow as $a) {
            if (!$a['used']) {
                fwrite(STDERR, "check_globals.php: note: allow entry '{$a['symbol']}' matched nothing\n");
            }
        }
        $single = count($objs) === 1 ? $objs[0] : null;
        foreach ($bad as $h) {
            $where = $h->member !== '' ? $h->member : ($single ?? '?');
            echo "$where: $h->symbol: [globals] defined in writable section $h->section\n";
        }
        if ($bad !== []) {
            fwrite(STDERR, 'check_globals.php: ' . count($bad) . " writable definition(s)\n");
            return 1;
        }
        fwrite(STDERR, "check_globals.php: no writable definitions\n");
        return 0;
    } catch (GlobalsError $e) {
        fwrite(STDERR, 'check_globals.php: ' . $e->getMessage() . "\n");
        return 2;
    }
}

function globals_self_test(): int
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
    $syms = static fn(array $hits): array => array_map(static fn(GlobalsHit $h): string => $h->symbol, $hits);

    // ELF: a section table plus symbol table per member, in readelf layout.
    $elfSec = <<<'TXT'
There are 9 section headers, starting at offset 0x400:

Section Headers:
  [Nr] Name              Type            Address          Off    Size   ES Flg Lk Inf Al
  [ 0]                   NULL            0000000000000000 000000 000000 00      0   0  0
  [ 1] .text             PROGBITS        0000000000000000 000040 000080 00  AX  0   0  1
  [ 2] .data             PROGBITS        0000000000000000 0000c0 000004 00  WA  0   0  4
  [ 3] .bss              NOBITS          0000000000000000 0000c4 00000c 00  WA  0   0  4
  [ 4] .tbss             NOBITS          0000000000000000 0000c5 000001 00 WAT  0   0  1
  [ 5] .data.rel.ro      PROGBITS        0000000000000000 0000d0 000010 00  WA  0   0 16
  [ 6] .rodata           PROGBITS        0000000000000000 0000e0 000020 00   A  0   0 16
  [ 7] .tdata            PROGBITS        0000000000000000 0000f0 000001 00 WAT  0   0  1
  [ 8] .symtab           SYMTAB          0000000000000000 0001b0 0001e0 18      9  10  8
Key to Flags:
  W (write), A (alloc)
TXT;
    $elfSym = <<<'TXT'

Symbol table '.symtab' contains 12 entries:
   Num:    Value          Size Type    Bind   Vis      Ndx Name
     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND
     1: 0000000000000000     0 FILE    LOCAL  DEFAULT  ABS g.c
     2: 0000000000000000     0 SECTION LOCAL  DEFAULT    1 .text
     3: 0000000000000000     6 OBJECT  LOCAL  DEFAULT    6 only_const
     4: 0000000000000000    16 OBJECT  LOCAL  DEFAULT    5 fn_table
     5: 0000000000000004     4 OBJECT  LOCAL  DEFAULT    3 calls.0
     6: 0000000000000000     4 OBJECT  GLOBAL DEFAULT    2 writable_counter
     7: 0000000000000000     1 TLS     GLOBAL DEFAULT    4 tls_byte
     8: 0000000000000000     0 NOTYPE  GLOBAL DEFAULT  UND ext_symbol
     9: 0000000000000000    12 FUNC    GLOBAL DEFAULT    1 some_function
    10: 0000000000000008     4 OBJECT  GLOBAL DEFAULT  COM common_counter
    11: 0000000000000000     1 TLS     GLOBAL DEFAULT    7 tls_init
TXT;
    $hits = globals_parse_elf($elfSec, $elfSym);
    $names = $syms($hits);
    sort($names);
    $t('elf: writable symbols found', $names === ['calls.0', 'common_counter', 'tls_byte', 'tls_init', 'writable_counter']);
    $t('elf: const data and functions are fine', !in_array('only_const', $names, true) && !in_array('fn_table', $names, true) && !in_array('some_function', $names, true));
    $elfClean = globals_parse_elf(
        str_replace(['.data  ', '.bss   ', '.tbss  ', '.tdata '], ['.xdata ', '.xbss  ', '.xtbs  ', '.xtda  '], $elfSec),
        "Symbol table '.symtab' contains 2 entries:\n   Num:    Value          Size Type    Bind   Vis      Ndx Name\n     1: 0000000000000000     6 OBJECT  LOCAL  DEFAULT    6 only_const\n",
    );
    $t('elf: a table without writable sections is clean', $elfClean === []);
    $noSym = globals_parse_elf($elfSec, "Symbol table '.symtab' contains 1 entries:\n   Num:    Value          Size Type    Bind   Vis      Ndx Name\n     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND\n");
    $t('elf: writable section without a symbol is reported', count($noSym) === 4);
    $archSec = "\nFile: lib.a(a.o)\n" . $elfSec . "\n\nFile: lib.a(b.o)\n" . $elfSec . "\n";
    $archSym = "\nFile: lib.a(a.o)\n" . $elfSym . "\n\nFile: lib.a(b.o)\nSymbol table '.symtab' contains 2 entries:\n   Num:    Value          Size Type    Bind   Vis      Ndx Name\n     1: 0000000000000000     6 OBJECT  LOCAL  DEFAULT    6 only_const\n";
    $arch = globals_parse_elf($archSec, $archSym);
    $members = array_unique(array_map(static fn(GlobalsHit $h): string => $h->member, $arch));
    sort($members);
    $t('elf: archive members are separated', $members === ['lib.a(a.o)', 'lib.a(b.o)']);

    // Mach-O: nm -m layout.
    $mach = <<<'TXT'
0000000000000000 (__TEXT,__text) external _nd_func
0000000000000010 (__TEXT,__const) non-external _only_const
0000000000000020 (__DATA_CONST,__const) non-external _fn_table
0000000000000030 (__DATA,__const) non-external _fn_table2
0000000000000040 (__DATA,__data) external _writable_counter
0000000000000044 (__DATA,__bss) non-external _static_state
0000000000000048 (common) (alignment 2^2) external _common_counter
0000000000000050 (__DATA,__thread_vars) external _nd_platform_thread_token_byte
0000000000000060 (__DATA,__thread_bss) non-external _nd_platform_thread_token_byte$tlv$init
                 (undefined) external _malloc
0000000000000070 (__DATA,__common) external _legacy_common
TXT;
    $mh = globals_parse_macho($mach);
    $mn = $syms($mh);
    sort($mn);
    $t('macho: writable symbols found', $mn === ['_common_counter', '_legacy_common', '_nd_platform_thread_token_byte', '_nd_platform_thread_token_byte$tlv$init', '_static_state', '_writable_counter']);
    $t('macho: read-only sections and undefined are fine', !in_array('_only_const', $mn, true) && !in_array('_fn_table', $mn, true) && !in_array('_fn_table2', $mn, true) && !in_array('_malloc', $mn, true));
    $mArch = "lib.a(a.o):\n0000000000000040 (__DATA,__data) external _x\nlib.a(b.o):\n0000000000000040 (__TEXT,__text) external _y\n";
    $ma = globals_parse_macho($mArch);
    $t('macho: archive member header', count($ma) === 1 && $ma[0]->member === 'lib.a(a.o)');

    // Mach-O from real objects: llvm-nm -m of an archive built with clang --target=arm64-apple-macos15 from three
    // tiny C files. LLVM starts every arm64 section with a non-external label "ltmpN"; x86_64 objects have none.
    // tls.o: a thread-local byte (the allowed thread token); lone.o: __DATA,__data defined only through inline
    // assembly, so the section holds the label and no named symbol; named.o: a C global called ltmp1, whose symbol
    // is "_ltmp1" next to the label "ltmp1".
    $arm = <<<'TXT'
tls.o:
                 (undefined) external __tlv_bootstrap
0000000000000020 (__TEXT,__text) external _get
0000000000000000 (__TEXT,__text) external _nd_platform_thread_token
0000000000000030 (__DATA,__thread_vars) non-external _nd_platform_thread_token_byte
0000000000000098 (__DATA,__thread_bss) non-external _nd_platform_thread_token_byte$tlv$init
0000000000000048 (__TEXT,__const) non-external _table
0000000000000000 (__TEXT,__text) non-external ltmp0
0000000000000098 (__DATA,__thread_bss) non-external ltmp1
0000000000000030 (__DATA,__thread_vars) non-external ltmp2
0000000000000048 (__TEXT,__const) non-external ltmp3
0000000000000058 (__LD,__compact_unwind) non-external ltmp4

lone.o:
0000000000000000 (__TEXT,__text) external _get
0000000000000000 (__TEXT,__text) non-external ltmp0
0000000000000008 (__DATA,__data) non-external ltmp1
0000000000000010 (__LD,__compact_unwind) non-external ltmp2

named.o:
0000000000000000 (__TEXT,__text) external _get
000000000000000c (__DATA,__data) external _ltmp1
0000000000000000 (__TEXT,__text) non-external ltmp0
000000000000000c (__DATA,__data) non-external ltmp1
0000000000000010 (__LD,__compact_unwind) non-external ltmp2
TXT;
    $x64 = <<<'TXT'
                 (undefined) external __tlv_bootstrap
0000000000000010 (__TEXT,__text) external _get
0000000000000000 (__TEXT,__text) external _nd_platform_thread_token
0000000000000023 (__DATA,__thread_vars) non-external _nd_platform_thread_token_byte
00000000000000f0 (__DATA,__thread_bss) non-external _nd_platform_thread_token_byte$tlv$init
000000000000003c (__TEXT,__const) non-external _table
TXT;
    $tokenAllow = 'nd_platform_thread_token_byte tls debug-only-thread-token docs/spec/build.md#static-analysis';
    $armSeen = 0;
    $armHits = globals_parse_macho($arm, $armSeen);
    $armNames = array_map(static fn(GlobalsHit $h): string => $h->member . ' ' . $h->symbol . ' ' . $h->section, $armHits);
    sort($armNames);
    $t('macho arm64: labels are not objects; a writable section with only a label is reported', $armNames === [
        'lone.o <no symbol> __DATA,__data',
        'named.o _ltmp1 __DATA,__data',
        'tls.o _nd_platform_thread_token_byte __DATA,__thread_vars',
        'tls.o _nd_platform_thread_token_byte$tlv$init __DATA,__thread_bss',
    ]);
    $t('macho arm64: labels still count as symbols seen', $armSeen === 20);
    $armAllow = globals_parse_allow($tokenAllow . "\n");
    $armLeft = $syms(globals_filter($armHits, $armAllow, true));
    sort($armLeft);
    $t('macho arm64: a label next to an allowed symbol is ignored', $armLeft === ['<no symbol>', '_ltmp1'] && $armAllow[0]['used']);
    $armTls = array_values(array_filter($armHits, static fn(GlobalsHit $h): bool => $h->tls));
    $t('macho arm64: thread-local sections are recognised', count($armTls) === 2 && $armTls[0]->member === 'tls.o' && $armTls[1]->member === 'tls.o');
    $armNoLabels = globals_parse_macho(preg_replace('/^.*non-external ltmp\d+(?:\R|\z)/m', '', $arm) ?? '');
    $t('macho arm64: without the labels only the named symbols remain', count($armNoLabels) === 3);
    $x64Hits = globals_parse_macho($x64);
    $x64Allow = globals_parse_allow($tokenAllow . "\n");
    $t('macho x86_64: the same two thread symbols and no labels', count($x64Hits) === 2 && globals_filter($x64Hits, $x64Allow, true) === []);

    // COFF: llvm-nm letters and llvm-objdump -t sections.
    $nm = <<<'TXT'

g.obj:
00000000 a @feat.00
00000000 T nd_bump
00000000 b nd_bump.calls
00000000 R nd_const_table
00000010 r nd_msg
00000004 b nd_static_state
00000000 D nd_tls_byte
00000000 D nd_writable_counter
00000008 B nd_zero_counter
         U ext_func

h.obj:
00000000 T f2
00000000 R only_const
00000000 C common_one
TXT;
    $dump = <<<'TXT'

t.lib(g.obj):	file format coff-x86-64

SYMBOL TABLE:
[ 2](sec  2)(fl 0x00)(ty   0)(scl   3) (nx 1) 0x00000000 .data
AUX scnlen 0x4 nreloc 0 nlnno 0 checksum 0x37def032 assoc 2 comdat 0
[ 4](sec  3)(fl 0x00)(ty   0)(scl   3) (nx 1) 0x00000000 .bss
AUX scnlen 0xc nreloc 0 nlnno 0 checksum 0x0 assoc 3 comdat 0
[14](sec  7)(fl 0x00)(ty   0)(scl   3) (nx 1) 0x00000000 .tls$
AUX scnlen 0x1 nreloc 0 nlnno 0 checksum 0x0 assoc 7 comdat 0
[24](sec  3)(fl 0x00)(ty   0)(scl   3) (nx 0) 0x00000000 nd_bump.calls
[26](sec  2)(fl 0x00)(ty   0)(scl   2) (nx 0) 0x00000000 nd_writable_counter
[29](sec  7)(fl 0x00)(ty   0)(scl   2) (nx 0) 0x00000000 nd_tls_byte
[27](sec  3)(fl 0x00)(ty   0)(scl   2) (nx 0) 0x00000008 nd_zero_counter
TXT;
    $sec = globals_parse_objdump($dump);
    $t('coff: objdump maps symbols to sections', ($sec['g.obj']['nd_tls_byte'] ?? '') === '.tls$' && ($sec['g.obj']['nd_writable_counter'] ?? '') === '.data');
    $ch = globals_parse_coff($nm, $sec);
    $cn = $syms($ch);
    sort($cn);
    $t('coff: writable symbols found', $cn === ['common_one', 'nd_bump.calls', 'nd_static_state', 'nd_tls_byte', 'nd_writable_counter', 'nd_zero_counter']);
    $t('coff: const data, code, absolute and undefined are fine', !in_array('nd_const_table', $cn, true) && !in_array('nd_msg', $cn, true) && !in_array('@feat.00', $cn, true) && !in_array('nd_bump', $cn, true));
    $tls = array_values(array_filter($ch, static fn(GlobalsHit $h): bool => $h->tls));
    $t('coff: .tls$ is thread-local', count($tls) === 1 && $tls[0]->symbol === 'nd_tls_byte');
    $noObjdump = globals_parse_coff($nm, []);
    $t('coff: without objdump the letters decide the section', count($noObjdump) === 6);

    // Allow file.
    $allowText = "# comment\n\nnd_platform_thread_token_byte tls debug-only thread token byte docs/spec/build.md#static-analysis\n";
    $allow = globals_parse_allow($allowText);
    $t('allow: entry parsed', count($allow) === 1 && $allow[0]['ref'] === 'docs/spec/build.md#static-analysis' && $allow[0]['reason'] === 'debug-only thread token byte');
    $threw = false;
    try {
        globals_parse_allow("sym sec reason\n");
    } catch (GlobalsError) {
        $threw = true;
    }
    $t('allow: three fields are rejected', $threw);
    $mAllow = globals_parse_allow($allowText);
    $left = globals_filter($mh, $mAllow, true);
    $leftNames = $syms($left);
    sort($leftNames);
    $t('allow: the thread token (and its $tlv$init twin) is covered on Mach-O', $leftNames === ['_common_counter', '_legacy_common', '_static_state', '_writable_counter'] && $mAllow[0]['used']);
    $eAllow = globals_parse_allow("tls_byte tls reason ref\n");
    $leftElf = $syms(globals_filter($hits, $eAllow, false));
    sort($leftElf);
    $t('allow: ELF thread-local entry', $leftElf === ['calls.0', 'common_counter', 'tls_init', 'writable_counter']);
    $cAllow = globals_parse_allow("nd_tls_byte tls reason ref\n");
    $leftCoff = $syms(globals_filter($ch, $cAllow, false));
    $t('allow: COFF thread-local entry needs the .tls$ section', !in_array('nd_tls_byte', $leftCoff, true) && count($leftCoff) === 5);
    $wrongSec = globals_parse_allow("nd_writable_counter tls reason ref\n");
    $t('allow: a "tls" entry does not cover ordinary data', count(globals_filter($ch, $wrongSec, false)) === 6);
    $globAllow = globals_parse_allow("nd_* .data reason ref\n");
    $t('allow: glob entry with a section name', count(globals_filter($ch, $globAllow, false)) === 5);
    $unused = globals_parse_allow("nothing_here .bss reason ref\n");
    globals_filter($ch, $unused, false);
    $t('allow: unused entries are noticed', $unused[0]['used'] === false);

    echo "check_globals self-test: " . ($total - $failed) . " passed, $failed failed\n";
    return $failed === 0 ? 0 : 1;
}

exit(globals_main($argv));
