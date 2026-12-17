<?php
/*
 * SPDX-License-Identifier: MIT
 * SPDX-FileCopyrightText: 2026 The NumPower contributors
 * Provenance: original        Spec: docs/spec/build.md#stub-pipeline
 * References: php-src build/gen_stub.php (vendored under tools/third_party/php-src); nikic/PHP-Parser 5.x
 */

declare(strict_types=1);

/*
 * Generates the arginfo header from the extension stub with the vendored php-src
 * gen_stub.php, without ever touching the network.
 *
 * Usage: php tools/stub/gen_arginfo.php [--check] [--stub <path>] [--out <path>]
 *
 *   --stub <path>  stub file to read (default: stubs/numpower.stub.php in the repository)
 *   --out <path>   header to write (default: src/php/numpower_arginfo.h in the repository)
 *   --check        write nothing; compare the fresh output with --out byte for byte
 *
 * Exit codes: 0 success (or --check found the header up to date), 1 --check found a
 * difference, 2 usage error, 3 the pipeline failed an integrity check (parser missing or
 * changed, gen_stub failed or tried to download), 4 gen_stub wrote a file other than the
 * arginfo header (for example a legacy header), which needs a human decision.
 *
 * How the "no download" guarantee works: gen_stub only downloads PHP-Parser when the
 * directory PHP-Parser-<version> next to it is missing. This script mirrors the
 * composer-installed copy (vendor/nikic/php-parser) into that directory first, checks
 * that the mirror is complete, runs gen_stub in a child process with proxy variables that
 * point at a closed local port (so a download attempt fails and gen_stub throws), and
 * finally checks that the mirror is unchanged and that no tarball appeared.
 *
 * Tree hash: sha256 over the text made of one line "<sha256 of file>  <relative path>"
 * per regular file, relative paths use "/" and are sorted bytewise. Equivalent shell:
 *   find . -type f | sed 's|^\./||' | LC_ALL=C sort | while read f; do sha256sum "$f"; done | sha256sum
 */

const GA_EXIT_OK = 0;
const GA_EXIT_DIFF = 1;
const GA_EXIT_USAGE = 2;
const GA_EXIT_PIPELINE = 3;
const GA_EXIT_EXTRA_OUTPUT = 4;

/** Address that refuses connections: a download attempt through it fails at once. */
const GA_DEAD_PROXY = 'http://127.0.0.1:9';

const GA_PROXY_VARIABLES = ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY'];

final class GaError extends RuntimeException
{
    public function __construct(string $message, private readonly int $exitCode)
    {
        parent::__construct($message);
    }

    public function exitCode(): int
    {
        return $this->exitCode;
    }
}

function ga_fail(string $message, int $exitCode = GA_EXIT_PIPELINE): never
{
    throw new GaError($message, $exitCode);
}

function ga_norm(string $path): string
{
    return str_replace('\\', '/', $path);
}

/** @return list<string> relative paths ("/" separated, sorted bytewise) of all regular files below $dir */
function ga_list_files(string $dir): array
{
    $files = [];
    $base = rtrim(ga_norm($dir), '/') . '/';
    $iterator = new RecursiveIteratorIterator(
        new RecursiveDirectoryIterator($dir, FilesystemIterator::SKIP_DOTS)
    );
    foreach ($iterator as $entry) {
        if ($entry->isFile()) {
            $files[] = substr(ga_norm($entry->getPathname()), strlen($base));
        }
    }
    sort($files, SORT_STRING);
    return $files;
}

function ga_tree_hash(string $dir): string
{
    $text = '';
    foreach (ga_list_files($dir) as $relative) {
        $hash = hash_file('sha256', $dir . '/' . $relative);
        if ($hash === false) {
            ga_fail("cannot hash $dir/$relative");
        }
        $text .= $hash . '  ' . $relative . "\n";
    }
    return hash('sha256', $text);
}

function ga_remove_tree(string $dir): void
{
    if (!is_dir($dir)) {
        return;
    }
    $iterator = new RecursiveIteratorIterator(
        new RecursiveDirectoryIterator($dir, FilesystemIterator::SKIP_DOTS),
        RecursiveIteratorIterator::CHILD_FIRST
    );
    foreach ($iterator as $entry) {
        $path = $entry->getPathname();
        if ($entry->isDir() && !$entry->isLink()) {
            @rmdir($path);
        } else {
            @chmod($path, 0666);
            @unlink($path);
        }
    }
    @rmdir($dir);
}

function ga_copy_tree(string $from, string $to): void
{
    if (!mkdir($to, 0777, true) && !is_dir($to)) {
        ga_fail("cannot create $to");
    }
    foreach (ga_list_files($from) as $relative) {
        $target = $to . '/' . $relative;
        $targetDir = dirname($target);
        if (!is_dir($targetDir) && !mkdir($targetDir, 0777, true) && !is_dir($targetDir)) {
            ga_fail("cannot create $targetDir");
        }
        if (!copy($from . '/' . $relative, $target)) {
            ga_fail("cannot copy $from/$relative");
        }
    }
}

/** The PHP-Parser version gen_stub loads, read from gen_stub itself so the two cannot drift. */
function ga_parser_version(string $genStub): string
{
    $source = file_get_contents($genStub);
    if ($source === false
        || !preg_match('/function\s+initPhpParser\s*\([^)]*\)\s*\{.*?\$version\s*=\s*"(\d+\.\d+\.\d+)"\s*;/s', $source, $m)) {
        ga_fail("cannot find the PHP-Parser version in $genStub");
    }
    return $m[1];
}

function ga_read_json(string $path): array
{
    $text = is_file($path) ? file_get_contents($path) : false;
    if ($text === false) {
        ga_fail("cannot read $path (run \"composer install\" first)");
    }
    $data = json_decode($text, true);
    if (!is_array($data)) {
        ga_fail("$path is not valid JSON");
    }
    return $data;
}

/** Step 1: composer.json pins the version gen_stub wants, and vendor/ really holds it. */
function ga_check_installed_parser(string $root, string $version): string
{
    $composer = ga_read_json($root . '/composer.json');
    $pinned = $composer['require-dev']['nikic/php-parser'] ?? ($composer['require']['nikic/php-parser'] ?? null);
    if ($pinned !== $version) {
        ga_fail('composer.json must pin nikic/php-parser to exactly "' . $version . '" (found '
            . json_encode($pinned) . '), because gen_stub loads PHP-Parser-' . $version);
    }

    $installed = ga_read_json($root . '/vendor/composer/installed.json');
    $packages = $installed['packages'] ?? $installed;
    $found = null;
    foreach ($packages as $package) {
        if (is_array($package) && ($package['name'] ?? null) === 'nikic/php-parser') {
            $found = $package;
            break;
        }
    }
    if ($found === null) {
        ga_fail('vendor/composer/installed.json does not list nikic/php-parser (run "composer install")');
    }
    $installedVersion = ltrim((string) ($found['version'] ?? ''), 'vV');
    if ($installedVersion !== $version) {
        ga_fail("vendor/ has nikic/php-parser $installedVersion but gen_stub needs $version (run \"composer install\")");
    }

    $source = $root . '/vendor/nikic/php-parser';
    if (!is_file($source . '/lib/PhpParser/Parser.php')) {
        ga_fail("$source/lib/PhpParser/Parser.php is missing (run \"composer install\")");
    }
    return $source;
}

/** Step 2: make PHP-Parser-<version> next to gen_stub an exact copy of the composer copy. */
function ga_mirror_parser(string $source, string $mirror): string
{
    $sourceHash = ga_tree_hash($source);
    if (is_dir($mirror) && ga_tree_hash($mirror) !== $sourceHash) {
        ga_remove_tree($mirror);
    }
    if (!is_dir($mirror)) {
        // Copy beside the target and rename, so a parallel run never sees a half-copied directory.
        $staging = $mirror . '.stage-' . bin2hex(random_bytes(4));
        ga_copy_tree($source, $staging);
        if (!@rename($staging, $mirror)) {
            ga_remove_tree($staging);
            if (!is_dir($mirror)) {
                ga_fail("cannot create $mirror");
            }
        }
    }
    if (!is_file($mirror . '/lib/PhpParser/Parser.php')) {
        ga_fail("$mirror/lib/PhpParser/Parser.php is missing after mirroring");
    }
    $hash = ga_tree_hash($mirror);
    if ($hash !== $sourceHash) {
        ga_fail("the mirrored parser at $mirror does not match vendor/nikic/php-parser");
    }
    return $hash;
}

/** @return list<string> */
function ga_tarballs(string $dir): array
{
    return glob($dir . '/*.tar.gz') ?: [];
}

function ga_child_environment(): array
{
    $env = [];
    foreach (getenv() as $name => $value) {
        $lower = strtolower((string) $name);
        if (in_array($lower, ['http_proxy', 'https_proxy', 'no_proxy'], true)) {
            continue; // replaced or dropped below; names are case-insensitive on Windows
        }
        $env[$name] = $value;
    }
    foreach (GA_PROXY_VARIABLES as $name) {
        $env[$name] = GA_DEAD_PROXY;
    }
    return $env;
}

/** @return array{0: int, 1: string} exit code and combined output of gen_stub */
function ga_run_gen_stub(string $genStub, string $stub, string $workDir, string $logFile): array
{
    $command = [PHP_BINARY];
    $ini = php_ini_loaded_file();
    if ($ini !== false) {
        array_push($command, '-c', $ini);
    }
    array_push($command, $genStub, '-f', $stub);

    $spec = [
        0 => ['pipe', 'r'],
        1 => ['file', $logFile, 'w'],
        2 => ['redirect', 1],
    ];
    $pipes = [];
    $process = proc_open($command, $spec, $pipes, $workDir, ga_child_environment());
    if (!is_resource($process)) {
        ga_fail('cannot start ' . PHP_BINARY);
    }
    fclose($pipes[0]);

    $deadline = microtime(true) + 300.0;
    $exitCode = -1;
    while (true) {
        $status = proc_get_status($process);
        if (!$status['running']) {
            $exitCode = (int) $status['exitcode'];
            break;
        }
        if (microtime(true) > $deadline) {
            proc_terminate($process);
            proc_close($process);
            ga_fail('gen_stub did not finish within 300 seconds');
        }
        usleep(20000);
    }
    proc_close($process);

    $output = is_file($logFile) ? (string) file_get_contents($logFile) : '';
    return [$exitCode, $output];
}

function ga_first_difference(string $expected, string $actual): string
{
    $left = explode("\n", $expected);
    $right = explode("\n", $actual);
    $count = max(count($left), count($right));
    for ($i = 0; $i < $count; $i++) {
        if (($left[$i] ?? null) !== ($right[$i] ?? null)) {
            return sprintf(
                "first difference at line %d:\n  fresh:  %s\n  on disk: %s",
                $i + 1,
                json_encode($left[$i] ?? '(end of file)'),
                json_encode($right[$i] ?? '(end of file)')
            );
        }
    }
    return 'no line differs; the files differ only in line endings or in a final newline';
}

function ga_usage(): string
{
    return "Usage: php tools/stub/gen_arginfo.php [--check] [--stub <path>] [--out <path>]\n";
}

/**
 * @param list<string> $argv
 * @return array{check: bool, stub: string|null, out: string|null, help: bool}
 */
function ga_parse_arguments(array $argv): array
{
    $options = ['check' => false, 'stub' => null, 'out' => null, 'help' => false];
    $args = array_slice($argv, 1);
    for ($i = 0; $i < count($args); $i++) {
        $arg = $args[$i];
        if ($arg === '--check') {
            $options['check'] = true;
        } elseif ($arg === '-h' || $arg === '--help') {
            $options['help'] = true;
        } elseif ($arg === '--stub' || $arg === '--out') {
            $name = substr($arg, 2);
            if ($i + 1 >= count($args) || $args[$i + 1] === '') {
                ga_fail("option $arg needs a value", GA_EXIT_USAGE);
            }
            $options[$name] = $args[++$i];
        } elseif (str_starts_with($arg, '--stub=') || str_starts_with($arg, '--out=')) {
            [$name, $value] = explode('=', substr($arg, 2), 2);
            if ($value === '') {
                ga_fail("option --$name needs a value", GA_EXIT_USAGE);
            }
            $options[$name] = $value;
        } else {
            ga_fail("unexpected argument $arg\n" . ga_usage(), GA_EXIT_USAGE);
        }
    }
    return $options;
}

function ga_main(array $argv): int
{
    $options = ga_parse_arguments($argv);
    if ($options['help']) {
        echo ga_usage();
        return GA_EXIT_OK;
    }

    $root = ga_norm(dirname(__DIR__, 2));
    $stub = $options['stub'] ?? $root . '/stubs/numpower.stub.php';
    $out = $options['out'] ?? $root . '/src/php/numpower_arginfo.h';
    $check = $options['check'];

    $stubName = basename($stub);
    if (!str_ends_with($stubName, '.stub.php') || strlen($stubName) <= strlen('.stub.php')) {
        ga_fail("the stub file name must end in .stub.php: $stub", GA_EXIT_USAGE);
    }
    if (!is_file($stub)) {
        ga_fail("stub file not found: $stub", GA_EXIT_USAGE);
    }
    $stem = substr($stubName, 0, -strlen('.stub.php'));
    $headerName = $stem . '_arginfo.h';

    $genStub = $root . '/tools/third_party/php-src/gen_stub.php';
    if (!is_file($genStub)) {
        ga_fail("vendored gen_stub.php not found: $genStub");
    }
    $genStubDir = dirname($genStub);

    // Steps 1 and 2: the parser gen_stub will load, verified and mirrored.
    $version = ga_parser_version($genStub);
    $source = ga_check_installed_parser($root, $version);
    $mirror = $genStubDir . '/PHP-Parser-' . $version;
    $parserHashBefore = ga_mirror_parser($source, $mirror);
    echo "gen_arginfo: PHP-Parser $version, tree hash $parserHashBefore\n";

    if (ga_tarballs($genStubDir) !== []) {
        ga_fail("a tarball already sits next to gen_stub.php; remove it first: " . implode(', ', ga_tarballs($genStubDir)));
    }

    // Step 3: run gen_stub on a private copy of the stub.
    $tmp = ga_norm(sys_get_temp_dir()) . '/numpower-arginfo-' . bin2hex(random_bytes(6));
    $work = $tmp . '/work';
    try {
        if (!mkdir($work, 0700, true) && !is_dir($work)) {
            ga_fail("cannot create $work");
        }
        if (!copy($stub, $work . '/' . $stubName)) {
            ga_fail("cannot copy $stub to $work");
        }
        [$exitCode, $log] = ga_run_gen_stub($genStub, $work . '/' . $stubName, $work, $tmp . '/gen_stub.log');

        // Step 4: integrity checks.
        if ($exitCode !== 0) {
            ga_fail("gen_stub exited with status $exitCode:\n" . rtrim($log));
        }
        $parserHashAfter = ga_tree_hash($mirror);
        if ($parserHashAfter !== $parserHashBefore) {
            ga_fail("the PHP-Parser directory changed during the gen_stub run ($parserHashBefore -> $parserHashAfter)");
        }
        $tarballs = ga_tarballs($genStubDir);
        if ($tarballs !== []) {
            ga_fail('gen_stub tried to download PHP-Parser; a tarball appeared: ' . implode(', ', $tarballs));
        }
        echo "gen_arginfo: gen_stub finished, parser tree hash unchanged, no tarball appeared\n";
        $extra = array_values(array_diff(scandir($work) ?: [], ['.', '..', $stubName, $headerName]));
        if ($extra !== []) {
            $legacy = array_values(array_filter($extra, static fn(string $f): bool => str_ends_with($f, '_legacy_arginfo.h')));
            $note = $legacy !== []
                ? 'gen_stub also wrote a legacy arginfo header (the @generate-legacy-arginfo version is below 80000); '
                : 'gen_stub wrote files other than the arginfo header; ';
            ga_fail($note . 'stop and report to the owner: ' . implode(', ', $extra), GA_EXIT_EXTRA_OUTPUT);
        }
        $fresh = is_file($work . '/' . $headerName) ? file_get_contents($work . '/' . $headerName) : false;
        if ($fresh === false || $fresh === '') {
            ga_fail("gen_stub did not write $headerName:\n" . rtrim($log));
        }

        // Step 5: write or compare.
        if ($check) {
            $current = is_file($out) ? file_get_contents($out) : false;
            if ($current === false) {
                fwrite(STDERR, "gen_arginfo: $out does not exist; run tools/stub/gen_arginfo.php to create it\n");
                return GA_EXIT_DIFF;
            }
            if ($current !== $fresh) {
                fwrite(STDERR, "gen_arginfo: $out is out of date with $stub; run tools/stub/gen_arginfo.php\n"
                    . ga_first_difference($fresh, $current) . "\n");
                return GA_EXIT_DIFF;
            }
            echo "gen_arginfo: $out is up to date\n";
            return GA_EXIT_OK;
        }

        $outDir = dirname($out);
        if (!is_dir($outDir) && !mkdir($outDir, 0777, true) && !is_dir($outDir)) {
            ga_fail("cannot create $outDir");
        }
        if (file_put_contents($out, $fresh) !== strlen($fresh)) {
            ga_fail("cannot write $out");
        }
        echo "gen_arginfo: wrote $out\n";
        return GA_EXIT_OK;
    } finally {
        ga_remove_tree($tmp);
    }
}

try {
    exit(ga_main($_SERVER['argv'] ?? [__FILE__]));
} catch (GaError $e) {
    fwrite(STDERR, 'gen_arginfo: ' . $e->getMessage() . "\n");
    exit($e->exitCode());
}
