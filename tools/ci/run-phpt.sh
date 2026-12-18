#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#ci-matrix
# References: php-src run-tests.php --help; PHP manual (opcache and JIT settings)
#
# Run the phpt suite against a built extension under one JIT mode. This is the
# Unix twin of run-phpt-windows.ps1 and keeps the same contract:
#   * ini: extension_dir and the extension under test, always; every --with-ext
#     extension is loaded before it, unless the PHP has that extension built in;
#   * opcache on: file_update_protection=0, a 64M JIT buffer and opcache.jit set
#     to disable, tracing or function; on PHP 8.3 and 8.4 opcache is a shared
#     zend_extension and is loaded from php-config --extension-dir, or from the
#     extension directory compiled into PHP when that is where it lives (Homebrew;
#     8.5 and later link it in, so it must never be loaded);
#   * opcache off: opcache.enable_cli=0;
#   * jit_assert.php proves the requested mode really is active before any test runs;
#     when it fails, it is run once more with the opcache log level raised, so that the
#     reason opcache gives for a JIT that stays off is in the log;
#   * the run fails on a non-zero runner status, on leak or sanitizer reports,
#     on borked tests, and when no test passed at all.
#
# Usage:
#   run-phpt.sh --php-config <path> --out <build-ext.sh out dir> [--jit off|tracing|function]
#               [--opcache on|off] [--asan] [--repeat N] [--tests "<paths>"]
#               [--extra-ini "<ini>"]... [--with-ext <name>]... [--report-dir <dir>] [--jobs N]

set -euo pipefail

PROG=$(basename "$0")
HERE=$(cd "$(dirname "$0")" && pwd -P)

usage() {
  cat <<EOF
Usage: $PROG [options]

Where to find things (give --php-config or --php; --out or --ext and --run-tests):
  --php-config <path>   php-config of the PHP under test (php binary and extension dir)
  --php <path>          php binary (default: php-config --php-binary, else php on PATH)
  --out <dir>           output directory of build-ext.sh: supplies modules/numpower.so
                        and the run-tests.php that phpize copied there
  --ext <file>          extension to load (default: <out>/modules/numpower.so)
  --ext-dir <dir>       extension_dir for opcache (default: php-config --extension-dir)
  --run-tests <file>    run-tests.php (default: <out>/run-tests.php)
  --src <repo>          repository root (default: the checkout holding this script)

What to run:
  --jit off|tracing|function   JIT mode (default: off)
  --opcache on|off             default: off with --jit off, on otherwise
  --asan                       sanitizer PHP: run-tests --asan, ZEND_DONT_UNLOAD_MODULES=1
  --repeat N                   run-tests --repeat N (same process, last run is checked)
  --tests "<paths>"            test paths, space separated (default: <repo>/tests/phpt)
  --extra-ini "<ini>"          extra php arguments, repeatable; "-d key=value" or "key=value"
  --with-ext <name>            make an extension available to the tests (repeatable): nothing
                               happens when the PHP has it built in, else it is loaded from the
                               extension directory; neither way possible stops the run (a missing
                               gmp or bcmath would turn their tests into silent skips)
  --jobs N                     run-tests -jN
  --report-dir <dir>           log and the .diff/.out files of failed tests go here
                               (default: <out>/phpt-report, else a temporary directory)
  -h, --help
EOF
}

die() {
  echo "$PROG: error: $*" >&2
  exit 1
}

php_config=""
php_bin=""
out=""
ext=""
ext_dir=""
run_tests=""
src=""
jit="off"
opcache=""
asan=0
repeat=""
tests=""
jobs=""
report_dir=""
extra_ini=()
with_ext=()

while [ $# -gt 0 ]; do
  opt="$1"
  case "$opt" in
    -h|--help)
      usage
      exit 0
      ;;
    --asan)
      asan=1
      shift
      continue
      ;;
    --php-config|--php|--out|--ext|--ext-dir|--run-tests|--src|--jit|--opcache|--repeat|--tests|--extra-ini|--with-ext|--jobs|--report-dir)
      [ $# -ge 2 ] || die "option $opt needs a value"
      val="$2"
      shift 2
      ;;
    --php-config=*|--php=*|--out=*|--ext=*|--ext-dir=*|--run-tests=*|--src=*|--jit=*|--opcache=*|--repeat=*|--tests=*|--extra-ini=*|--with-ext=*|--jobs=*|--report-dir=*)
      val="${opt#*=}"
      opt="${opt%%=*}"
      shift
      ;;
    *)
      usage >&2
      die "unknown argument: $opt"
      ;;
  esac
  case "$opt" in
    --php-config) php_config="$val" ;;
    --php) php_bin="$val" ;;
    --out) out="$val" ;;
    --ext) ext="$val" ;;
    --ext-dir) ext_dir="$val" ;;
    --run-tests) run_tests="$val" ;;
    --src) src="$val" ;;
    --jit) jit="$val" ;;
    --opcache) opcache="$val" ;;
    --repeat) repeat="$val" ;;
    --tests) tests="$val" ;;
    --extra-ini) extra_ini+=("$val") ;;
    --with-ext) with_ext+=("$val") ;;
    --jobs) jobs="$val" ;;
    --report-dir) report_dir="$val" ;;
  esac
done

case "$jit" in
  off|tracing|function) ;;
  *) die "--jit must be off, tracing or function (got: $jit)" ;;
esac
if [ -z "$opcache" ]; then
  if [ "$jit" = "off" ]; then opcache="off"; else opcache="on"; fi
fi
case "$opcache" in
  on|off) ;;
  *) die "--opcache must be on or off (got: $opcache)" ;;
esac
if [ "$opcache" = "off" ] && [ "$jit" != "off" ]; then
  die "--jit $jit needs opcache on"
fi
if [ -n "$repeat" ]; then
  case "$repeat" in
    ''|*[!0-9]*) die "--repeat needs a positive integer (got: $repeat)" ;;
  esac
  [ "$repeat" -ge 1 ] || die "--repeat needs a positive integer (got: $repeat)"
fi
if [ -n "$jobs" ]; then
  case "$jobs" in
    ''|*[!0-9]*) die "--jobs needs a positive integer (got: $jobs)" ;;
  esac
fi

# --- locate the pieces ---------------------------------------------------------
if [ -n "$php_config" ]; then
  case "$php_config" in
    */*) ;;
    *) php_config=$(command -v "$php_config" || true) ;;
  esac
  [ -n "$php_config" ] && [ -x "$php_config" ] || die "php-config not found or not executable"
fi
if [ -z "$php_bin" ] && [ -n "$php_config" ]; then
  php_bin=$("$php_config" --php-binary 2>/dev/null || true)
fi
if [ -z "$php_bin" ] || [ ! -x "$php_bin" ]; then
  php_bin=$(command -v php || true)
fi
[ -n "$php_bin" ] && [ -x "$php_bin" ] || die "cannot locate a php binary (use --php-config or --php)"

if [ -z "$ext_dir" ] && [ -n "$php_config" ]; then
  ext_dir=$("$php_config" --extension-dir)
fi
if [ -z "$ext_dir" ]; then
  ext_dir=$("$php_bin" -n -r 'echo ini_get("extension_dir");')
fi

if [ -z "$src" ]; then
  src=$(cd "$HERE/../.." && pwd -P)
fi
if [ -z "$ext" ] && [ -n "$out" ]; then
  ext="$out/modules/numpower.so"
fi
[ -n "$ext" ] || die "give --out or --ext"
[ -f "$ext" ] || die "extension not found: $ext"
ext=$(cd "$(dirname "$ext")" && pwd -P)/$(basename "$ext")
if [ -z "$run_tests" ] && [ -n "$out" ]; then
  run_tests="$out/run-tests.php"
fi
[ -n "$run_tests" ] && [ -f "$run_tests" ] || die "run-tests.php not found (give --run-tests, or --out of a phpize build)"
[ -n "$tests" ] || tests="$src/tests/phpt"
if [ -z "$report_dir" ]; then
  if [ -n "$out" ]; then report_dir="$out/phpt-report"; else report_dir=$(mktemp -d "${TMPDIR:-/tmp}/np-phpt.XXXXXX"); fi
fi
mkdir -p "$report_dir"
report_dir=$(cd "$report_dir" && pwd -P)
log="$report_dir/run-tests.log"

php_ver=$("$php_bin" -n -r 'echo PHP_MAJOR_VERSION, ".", PHP_MINOR_VERSION;')

# --- ini arguments -------------------------------------------------------------
# opcache of PHP 8.3 and 8.4 is a shared zend_extension. Linux packages and source builds keep it in the
# directory that php-config names. Homebrew keeps it in the extension directory compiled into PHP and points
# php-config at its pecl directory, which holds only what pecl installs. Print the zend_extension value that
# loads it: the plain name when php-config's directory has it, else the path in the compiled-in directory.
opcache_zend_extension() {
  local builtin
  if [ -f "$ext_dir/opcache.so" ]; then
    echo opcache
    return 0
  fi
  builtin=$("$php_bin" -n -r 'echo ini_get("extension_dir");' 2>/dev/null || true)
  if [ -n "$builtin" ] && [ -f "$builtin/opcache.so" ]; then
    echo "$builtin/opcache.so"
    return 0
  fi
  echo opcache
}

ini=(-d "extension_dir=$ext_dir")
for name in ${with_ext[@]+"${with_ext[@]}"}; do
  case "$name" in
    ''|*[!a-z0-9_]*) die "--with-ext needs a lower-case extension name (got: $name)" ;;
  esac
  probe="exit(extension_loaded('$name') ? 0 : 3);"
  if "$php_bin" -n -d "extension_dir=$ext_dir" -r "$probe" >/dev/null 2>&1; then
    echo "== extension $name: built in"
    continue
  fi
  probe_rc=0
  probe_out=$("$php_bin" -n -d "extension_dir=$ext_dir" -d "extension=$name" -r "$probe" 2>&1) || probe_rc=$?
  if [ "$probe_rc" -ne 0 ] || [ -n "$probe_out" ]; then
    die "extension $name is neither built in nor loadable from $ext_dir${probe_out:+: $probe_out}"
  fi
  ini+=(-d "extension=$name")
  echo "== extension $name: loaded from $ext_dir"
done
ini+=(-d "extension=$ext")
if [ "$opcache" = "on" ]; then
  case "$php_ver" in
    8.3|8.4) ini+=(-d "zend_extension=$(opcache_zend_extension)") ;;
  esac
  if [ "$jit" = "off" ]; then jit_ini="disable"; else jit_ini="$jit"; fi
  ini+=(-d opcache.enable=1 -d opcache.enable_cli=1 -d opcache.file_update_protection=0
        -d opcache.jit_buffer_size=64M -d "opcache.jit=$jit_ini")
else
  ini+=(-d opcache.enable_cli=0)
fi

# Extra ini: accept "-d key=value" as well as bare "key=value".
for chunk in ${extra_ini[@]+"${extra_ini[@]}"}; do
  want_value=0
  for word in $chunk; do
    if [ "$want_value" -eq 1 ]; then
      ini+=("$word")
      want_value=0
    elif [ "$word" = "-d" ]; then
      ini+=("$word")
      want_value=1
    else
      case "$word" in
        -*) ini+=("$word") ;;
        *) ini+=(-d "$word") ;;
      esac
    fi
  done
done

echo "== $PROG: php $php_ver ($php_bin) jit=$jit opcache=$opcache asan=$asan"
echo "== extension: $ext"

# --- the JIT mode must really be active before any test is trusted --------------
echo "== jit_assert $jit"
if ! "$php_bin" -n ${ini[@]+"${ini[@]}"} "$HERE/jit_assert.php" "$jit"; then
  # Opcache logs why it turned the JIT off at a level that is hidden by default; ask once more,
  # for this check only (never for the suite), so that the reason is in the log.
  echo "== jit_assert $jit again with opcache.log_verbosity_level=4" >&2
  "$php_bin" -n ${ini[@]+"${ini[@]}"} -d opcache.log_verbosity_level=4 "$HERE/jit_assert.php" "$jit" >&2 || true
  die "jit_assert.php $jit failed"
fi

# --- run the suite -------------------------------------------------------------
export REPORT_EXIT_STATUS=1
export NO_INTERACTION=1
export SKIP_ONLINE_TESTS=1
if [ "$asan" -eq 1 ]; then
  export ZEND_DONT_UNLOAD_MODULES=1
fi

rt_args=(-q --show-diff)
if [ "$asan" -eq 1 ]; then rt_args+=(--asan); fi
if [ -n "$repeat" ]; then rt_args+=(--repeat "$repeat"); fi
if [ -n "$jobs" ]; then rt_args+=("-j$jobs"); fi

echo "== run-tests ($tests)"
set +e
# shellcheck disable=SC2086  # --tests is a space separated list of paths
"$php_bin" -n "$run_tests" -p "$php_bin" -n ${ini[@]+"${ini[@]}"} "${rt_args[@]}" $tests 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
set -e

# --- verdict -------------------------------------------------------------------
fail=0
note() {
  echo "$PROG: FAIL: $*" >&2
  fail=1
}

[ "$rc" -eq 0 ] || note "run-tests exited with status $rc"

if grep -E -q 'memory leaks detected|LEAKED' "$log"; then
  note "leak report in the output"
  grep -E -n 'memory leaks detected|LEAKED' "$log" | head -n 20 >&2 || true
fi
if grep -E -q 'ERROR: (Address|Leak)Sanitizer|SUMMARY: (Address|Leak|Undefined)Sanitizer|runtime error:' "$log"; then
  note "sanitizer report in the output"
  grep -E -n 'ERROR: (Address|Leak)Sanitizer|SUMMARY: (Address|Leak|Undefined)Sanitizer|runtime error:' "$log" | head -n 20 >&2 || true
fi
if grep -E -q '^BORK |^Tests borked' "$log"; then
  note "borked tests"
  grep -E -n '^BORK ' "$log" | head -n 20 >&2 || true
fi
passed=$(awk '$1 == "Tests" && $2 == "passed" { print $4; exit }' "$log")
case "${passed:-}" in
  ''|*[!0-9]*) note "no test summary found (zero tests ran?)" ;;
  0) note "zero tests passed" ;;
  *) echo "== tests passed: $passed" ;;
esac

# --- collect what a failed test left behind ------------------------------------
if [ "$fail" -ne 0 ]; then
  for t in $tests; do
    [ -d "$t" ] || continue
    find "$t" -type f \( -name '*.diff' -o -name '*.out' -o -name '*.exp' -o -name '*.mem' \) |
      while IFS= read -r f; do
        rel=${f#"$src"/}
        mkdir -p "$report_dir/$(dirname "$rel")"
        cp "$f" "$report_dir/$rel"
      done
  done
  echo "$PROG: failure evidence copied to $report_dir" >&2
  exit 1
fi
echo "== $PROG: OK"
