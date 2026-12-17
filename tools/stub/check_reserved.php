<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#provenance-checks
 * References: PHP manual pages "List of Keywords" and "Other reserved words"; nikic/PHP-Parser 5.x public API
 */

declare(strict_types=1);

/*
 * Rejects stub files that declare a function, class, interface, trait, enum or
 * namespaced constant whose last name segment is a PHP keyword or reserved word.
 *
 * Usage: php tools/stub/check_reserved.php [--self-test] <file.stub.php>...
 *
 * Exit codes: 0 all checks passed, 1 at least one stub (or self-test case) failed,
 * 2 usage error or missing dependency (run "composer install" first).
 *
 * The parser comes from vendor/ (nikic/php-parser). A parse error is a failure.
 * Note that PHP-Parser only rejects words that the PHP grammar itself forbids as
 * identifiers (for example "var" or "list"). Words that PHP rejects later, while
 * compiling (class Mixed), or only reserves softly (class Resource) parse fine and
 * are caught by the word list below.
 */

use PhpParser\Node;
use PhpParser\Node\Stmt;

const CR_EXIT_OK = 0;
const CR_EXIT_FAIL = 1;
const CR_EXIT_USAGE = 2;

/*
 * Written from the PHP manual pages "List of Keywords" and "Other reserved words".
 * Keys are lower case; the value says which page the word comes from.
 */
const CR_KEYWORD = 'keyword';
const CR_OTHER = 'reserved word';
const CR_RESERVED_WORDS = [
    // Reserved keywords.
    '__halt_compiler' => CR_KEYWORD,
    'abstract' => CR_KEYWORD,
    'and' => CR_KEYWORD,
    'array' => CR_KEYWORD,
    'as' => CR_KEYWORD,
    'break' => CR_KEYWORD,
    'callable' => CR_KEYWORD,
    'case' => CR_KEYWORD,
    'catch' => CR_KEYWORD,
    'class' => CR_KEYWORD,
    'clone' => CR_KEYWORD,
    'const' => CR_KEYWORD,
    'continue' => CR_KEYWORD,
    'declare' => CR_KEYWORD,
    'default' => CR_KEYWORD,
    'die' => CR_KEYWORD,
    'do' => CR_KEYWORD,
    'echo' => CR_KEYWORD,
    'else' => CR_KEYWORD,
    'elseif' => CR_KEYWORD,
    'empty' => CR_KEYWORD,
    'enddeclare' => CR_KEYWORD,
    'endfor' => CR_KEYWORD,
    'endforeach' => CR_KEYWORD,
    'endif' => CR_KEYWORD,
    'endswitch' => CR_KEYWORD,
    'endwhile' => CR_KEYWORD,
    'enum' => CR_KEYWORD,
    'eval' => CR_KEYWORD,
    'exit' => CR_KEYWORD,
    'extends' => CR_KEYWORD,
    'final' => CR_KEYWORD,
    'finally' => CR_KEYWORD,
    'fn' => CR_KEYWORD,
    'for' => CR_KEYWORD,
    'foreach' => CR_KEYWORD,
    'function' => CR_KEYWORD,
    'global' => CR_KEYWORD,
    'goto' => CR_KEYWORD,
    'if' => CR_KEYWORD,
    'implements' => CR_KEYWORD,
    'include' => CR_KEYWORD,
    'include_once' => CR_KEYWORD,
    'instanceof' => CR_KEYWORD,
    'insteadof' => CR_KEYWORD,
    'interface' => CR_KEYWORD,
    'isset' => CR_KEYWORD,
    'list' => CR_KEYWORD,
    'match' => CR_KEYWORD,
    'namespace' => CR_KEYWORD,
    'new' => CR_KEYWORD,
    'or' => CR_KEYWORD,
    'print' => CR_KEYWORD,
    'private' => CR_KEYWORD,
    'protected' => CR_KEYWORD,
    'public' => CR_KEYWORD,
    'readonly' => CR_KEYWORD,
    'require' => CR_KEYWORD,
    'require_once' => CR_KEYWORD,
    'return' => CR_KEYWORD,
    'static' => CR_KEYWORD,
    'switch' => CR_KEYWORD,
    'throw' => CR_KEYWORD,
    'trait' => CR_KEYWORD,
    'try' => CR_KEYWORD,
    'unset' => CR_KEYWORD,
    'use' => CR_KEYWORD,
    'var' => CR_KEYWORD,
    'while' => CR_KEYWORD,
    'xor' => CR_KEYWORD,
    'yield' => CR_KEYWORD,
    // Compile-time constants listed with the keywords.
    '__class__' => CR_KEYWORD,
    '__compiler_halt_offset__' => CR_KEYWORD,
    '__dir__' => CR_KEYWORD,
    '__file__' => CR_KEYWORD,
    '__function__' => CR_KEYWORD,
    '__line__' => CR_KEYWORD,
    '__method__' => CR_KEYWORD,
    '__namespace__' => CR_KEYWORD,
    '__trait__' => CR_KEYWORD,
    // Other reserved words: type names, relative class names, future reservations.
    'int' => CR_OTHER,
    'float' => CR_OTHER,
    'bool' => CR_OTHER,
    'string' => CR_OTHER,
    'true' => CR_OTHER,
    'false' => CR_OTHER,
    'null' => CR_OTHER,
    'void' => CR_OTHER,
    'iterable' => CR_OTHER,
    'object' => CR_OTHER,
    'mixed' => CR_OTHER,
    'never' => CR_OTHER,
    'resource' => CR_OTHER,
    'numeric' => CR_OTHER,
    'parent' => CR_OTHER,
    'self' => CR_OTHER,
];

/** Words the reserved-name list must contain (checked by the self-test). */
const CR_REQUIRED_WORDS = [
    'array', 'empty', 'var', 'list', 'print', 'echo', 'isset', 'unset', 'eval', 'exit', 'die',
    'include', 'require', 'fn', 'match', 'readonly', 'enum', 'int', 'float', 'bool', 'string',
    'true', 'false', 'null', 'void', 'iterable', 'object', 'mixed', 'never', 'resource',
    'numeric', 'parent', 'self', 'static',
];

function cr_repo_root(): string
{
    return dirname(__DIR__, 2);
}

function cr_load_parser(): void
{
    $autoload = cr_repo_root() . '/vendor/autoload.php';
    if (!is_file($autoload)) {
        fwrite(STDERR, "check_reserved: vendor/autoload.php is missing; run \"composer install\" first\n");
        exit(CR_EXIT_USAGE);
    }
    require_once $autoload;
    if (!class_exists(\PhpParser\ParserFactory::class)) {
        fwrite(STDERR, "check_reserved: nikic/php-parser is not installed; run \"composer install\" first\n");
        exit(CR_EXIT_USAGE);
    }
}

/**
 * Checks one stub source text.
 *
 * @return array{kind: string, problems: list<string>} kind is "ok", "parse" or "reserved"
 */
function cr_check_source(string $code, string $label): array
{
    $parser = (new \PhpParser\ParserFactory())->createForNewestSupportedVersion();
    try {
        $stmts = $parser->parse($code);
    } catch (\PhpParser\Error $e) {
        return ['kind' => 'parse', 'problems' => ["$label: parse error: " . $e->getMessage()]];
    }
    if ($stmts === null) {
        return ['kind' => 'parse', 'problems' => ["$label: parse error: the parser returned no syntax tree"]];
    }

    $finder = new \PhpParser\NodeFinder();
    $nodes = $finder->find($stmts, static function (Node $node): bool {
        return $node instanceof Stmt\Function_
            || $node instanceof Stmt\ClassLike
            || $node instanceof Stmt\Const_;
    });

    $problems = [];
    foreach ($nodes as $node) {
        $declared = [];
        if ($node instanceof Stmt\Function_) {
            $declared[] = ['function', $node->name->toString()];
        } elseif ($node instanceof Stmt\Const_) {
            foreach ($node->consts as $const) {
                $declared[] = ['constant', $const->name->toString()];
            }
        } elseif ($node instanceof Stmt\ClassLike) {
            if ($node->name === null) {
                continue; // anonymous class
            }
            $what = 'class';
            if ($node instanceof Stmt\Interface_) {
                $what = 'interface';
            } elseif ($node instanceof Stmt\Trait_) {
                $what = 'trait';
            } elseif ($node instanceof Stmt\Enum_) {
                $what = 'enum';
            }
            $declared[] = [$what, $node->name->toString()];
        }
        foreach ($declared as [$what, $name]) {
            $segments = explode('\\', $name);
            $last = (string) end($segments);
            $source = CR_RESERVED_WORDS[strtolower($last)] ?? null;
            if ($source !== null) {
                $problems[] = sprintf(
                    '%s:%d: %s name "%s" is a PHP %s ("%s" is not allowed as the last name segment)',
                    $label,
                    $node->getStartLine(),
                    $what,
                    $name,
                    $source,
                    $last
                );
            }
        }
    }

    return ['kind' => $problems === [] ? 'ok' : 'reserved', 'problems' => $problems];
}

/** @return array{kind: string, problems: list<string>} */
function cr_check_file(string $path): array
{
    $code = is_file($path) ? file_get_contents($path) : false;
    if ($code === false) {
        return ['kind' => 'parse', 'problems' => ["$path: cannot read the file"]];
    }
    return cr_check_source($code, $path);
}

/** @return bool true when every self-test case behaved as expected */
function cr_self_test(): bool
{
    $failures = 0;
    $report = static function (bool $pass, string $what) use (&$failures): void {
        echo ($pass ? 'PASS ' : 'FAIL '), $what, "\n";
        if (!$pass) {
            $failures++;
        }
    };

    // The list must cover every word of CR_REQUIRED_WORDS.
    $missing = [];
    foreach (CR_REQUIRED_WORDS as $word) {
        if (!isset(CR_RESERVED_WORDS[$word])) {
            $missing[] = $word;
        }
    }
    $report($missing === [], 'word list covers the required words' . ($missing ? ' (missing: ' . implode(', ', $missing) . ')' : ''));
    $report(array_keys(CR_RESERVED_WORDS) === array_map('strtolower', array_keys(CR_RESERVED_WORDS)), 'word list keys are lower case');

    // Fixture files: the accepted outcome kinds per file.
    $dir = cr_repo_root() . '/tests/tools/reserved';
    $fixtures = [
        'good.stub.php' => ['ok'],
        'bad_function.stub.php' => ['parse'],
        // PHP-Parser accepts "class Mixed" (PHP rejects it while compiling), so the word list
        // is what catches it today; a parser that rejects it earlier is equally acceptable.
        'bad_class.stub.php' => ['parse', 'reserved'],
        'bad_soft.stub.php' => ['reserved'],
    ];
    foreach ($fixtures as $file => $accepted) {
        $result = cr_check_file($dir . '/' . $file);
        $report(
            in_array($result['kind'], $accepted, true),
            sprintf('fixture %s -> %s (expected %s)', $file, $result['kind'], implode(' or ', $accepted))
        );
    }

    // Inline cases covering each declaration kind, case folding and namespaces.
    $cases = [
        'plain function, class, final class, interface, trait, enum, const' => [
            "<?php namespace NumPower;\nfunction sum(): void {}\nfinal class NDArray {}\ninterface Shape {}\n"
            . "trait Helper {}\nenum Mode: string { case Fast = 'fast'; }\nconst EPSILON = 1;\n",
            'ok',
        ],
        'anonymous class and methods named like keywords are not checked' => [
            "<?php namespace NumPower;\nfinal class Box { public function list(): void {} public function print(): void {} }\n"
            . "function make(): object { return new class {}; }\n",
            'ok',
        ],
        'function named int' => ["<?php namespace NumPower;\nfunction int(): void {}\n", 'reserved'],
        'function named Enum (case is ignored)' => ["<?php namespace NumPower;\nfunction Enum(): void {}\n", 'reserved'],
        'class named MIXED' => ["<?php namespace NumPower;\nclass MIXED {}\n", 'reserved'],
        'interface named Numeric' => ["<?php namespace NumPower;\ninterface Numeric {}\n", 'reserved'],
        'trait named Self' => ["<?php namespace NumPower;\ntrait Self {}\n", 'reserved'],
        'enum named Never' => ["<?php namespace NumPower;\nenum Never {}\n", 'reserved'],
        'namespaced constant named Void' => ["<?php namespace NumPower;\nconst Void = 1;\n", 'reserved'],
        'function named match' => ["<?php namespace NumPower;\nfunction match(): void {}\n", 'parse'],
        'class named list' => ["<?php namespace NumPower;\nclass List {}\n", 'parse'],
        'syntax error' => ["<?php namespace NumPower;\nfunction (\n", 'parse'],
    ];
    foreach ($cases as $title => [$code, $expected]) {
        $result = cr_check_source($code, 'inline');
        $report($result['kind'] === $expected, sprintf('case "%s" -> %s (expected %s)', $title, $result['kind'], $expected));
    }

    echo $failures === 0 ? "self-test: all checks passed\n" : "self-test: $failures check(s) failed\n";
    return $failures === 0;
}

function cr_usage(): string
{
    return "Usage: php tools/stub/check_reserved.php [--self-test] <file.stub.php>...\n";
}

function cr_main(array $argv): int
{
    $selfTest = false;
    $files = [];
    foreach (array_slice($argv, 1) as $arg) {
        if ($arg === '--self-test') {
            $selfTest = true;
        } elseif ($arg === '-h' || $arg === '--help') {
            echo cr_usage();
            return CR_EXIT_OK;
        } elseif ($arg !== '' && $arg[0] === '-') {
            fwrite(STDERR, "check_reserved: unknown option $arg\n" . cr_usage());
            return CR_EXIT_USAGE;
        } else {
            $files[] = $arg;
        }
    }
    if (!$selfTest && $files === []) {
        fwrite(STDERR, cr_usage());
        return CR_EXIT_USAGE;
    }

    cr_load_parser();

    $ok = true;
    if ($selfTest) {
        $ok = cr_self_test();
    }
    foreach ($files as $file) {
        $result = cr_check_file($file);
        if ($result['kind'] === 'ok') {
            echo "OK $file\n";
            continue;
        }
        $ok = false;
        foreach ($result['problems'] as $problem) {
            fwrite(STDERR, $problem . "\n");
        }
    }
    return $ok ? CR_EXIT_OK : CR_EXIT_FAIL;
}

exit(cr_main($_SERVER['argv'] ?? [__FILE__]));
