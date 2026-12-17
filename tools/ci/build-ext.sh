#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#ci-matrix
# References: PHP internals book (phpize, php-config); GNU Make manual
#
# Build the NumPower extension out of tree with phpize and prove that it loads.
#
# Only config.m4 and src/ are copied into the output directory, so phpize and
# configure never write into the working tree. Works on Linux and macOS (bash
# 3.2 compatible, no GNU-only options).
#
# Usage:
#   build-ext.sh --php-config <path> --out <dir> [--src <repo>] [--cc <compiler>]
#                [--configure-args "<args>"] [--cflags "<flags>"] [--ldflags "<flags>"]
#
# On success prints one JSON line on stdout; the module is <out>/modules/numpower.so
# and the full build log is <out>/build.log.

set -euo pipefail

PROG=$(basename "$0")

usage() {
  cat <<EOF
Usage: $PROG --php-config <path> --out <dir> [options]

Required:
  --php-config <path>       php-config of the PHP to build against; phpize is
                            taken from the same directory
  --out <dir>               build directory; must be empty or absent and must
                            lie outside the repository

Options:
  --src <repo>              repository root (default: the checkout holding this script)
  --cc <compiler>           C compiler (default: \$CC, else cc)
  --configure-args "<args>" arguments for ./configure
                            (default: --enable-numpower --enable-numpower-dev)
  --cflags "<flags>"        exported as CFLAGS (sanitizer builds)
  --ldflags "<flags>"       exported as LDFLAGS (sanitizer builds)
  -h, --help                show this text
EOF
}

die() {
  echo "$PROG: error: $*" >&2
  exit 1
}

abs_dir() {
  (cd "$1" && pwd -P)
}

json_escape() {
  printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'
}

php_config=""
src=""
out=""
cc="${CC:-cc}"
configure_args="--enable-numpower --enable-numpower-dev"
cflags=""
ldflags=""
have_cflags=0
have_ldflags=0

while [ $# -gt 0 ]; do
  opt="$1"
  case "$opt" in
    -h|--help)
      usage
      exit 0
      ;;
    --php-config|--src|--out|--cc|--configure-args|--cflags|--ldflags)
      [ $# -ge 2 ] || die "option $opt needs a value"
      val="$2"
      shift 2
      ;;
    --php-config=*|--src=*|--out=*|--cc=*|--configure-args=*|--cflags=*|--ldflags=*)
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
    --src) src="$val" ;;
    --out) out="$val" ;;
    --cc) cc="$val" ;;
    --configure-args) configure_args="$val" ;;
    --cflags) cflags="$val"; have_cflags=1 ;;
    --ldflags) ldflags="$val"; have_ldflags=1 ;;
  esac
done

[ -n "$php_config" ] || { usage >&2; die "--php-config is required"; }
[ -n "$out" ] || { usage >&2; die "--out is required"; }

# php-config: a path, or a bare name found on PATH.
case "$php_config" in
  */*) ;;
  *) php_config=$(command -v "$php_config" || true) ;;
esac
[ -n "$php_config" ] && [ -x "$php_config" ] || die "php-config not found or not executable"
php_config_dir=$(abs_dir "$(dirname "$php_config")")
php_config_name=$(basename "$php_config")
php_config="$php_config_dir/$php_config_name"

# phpize sits next to php-config; keep a version suffix (php-config8.3 -> phpize8.3).
phpize="$php_config_dir/${php_config_name/php-config/phpize}"
[ -x "$phpize" ] || die "phpize not found next to php-config: $phpize"

php_bin=$("$php_config" --php-binary 2>/dev/null || true)
if [ -z "$php_bin" ] || [ ! -x "$php_bin" ]; then
  php_bin="$php_config_dir/${php_config_name/php-config/php}"
fi
[ -x "$php_bin" ] || die "cannot locate the php binary for $php_config"

# Repository root.
if [ -z "$src" ]; then
  src=$(abs_dir "$(dirname "$0")/../..")
else
  [ -d "$src" ] || die "--src is not a directory: $src"
  src=$(abs_dir "$src")
fi
[ -f "$src/config.m4" ] || die "config.m4 not found in $src"
[ -d "$src/src" ] || die "src/ not found in $src"

# Output directory: new or empty, and outside the repository.
out_created=0
if [ ! -d "$out" ]; then
  mkdir -p "$out"
  out_created=1
fi
out=$(abs_dir "$out")
out_misplaced=""
case "$out/" in
  "$src"/*) out_misplaced="--out must be outside the repository ($out is inside $src)" ;;
esac
case "$src/" in
  "$out"/*) out_misplaced="--out must not contain the repository ($src is inside $out)" ;;
esac
if [ -n "$out_misplaced" ]; then
  [ "$out_created" -eq 0 ] || rmdir "$out" 2>/dev/null || true
  die "$out_misplaced"
fi
if [ -n "$(ls -A "$out")" ]; then
  die "--out must be empty (stale objects would hide configure-time changes): $out"
fi

cc_path=$(command -v "$cc" || true)
[ -n "$cc_path" ] || die "compiler not found: $cc"

jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)

if [ "$have_cflags" -eq 1 ]; then export CFLAGS="$cflags"; fi
if [ "$have_ldflags" -eq 1 ]; then export LDFLAGS="$ldflags"; fi
export CC="$cc_path"

# configure test programs and the build itself must not trip LeakSanitizer.
case "${CFLAGS:-} ${LDFLAGS:-}" in
  *sanitize*) export ASAN_OPTIONS="detect_leaks=0${ASAN_OPTIONS:+:$ASAN_OPTIONS}" ;;
esac

started=$(date +%s)

echo "== $PROG: php-config=$php_config cc=$CC out=$out"
"$php_bin" -n -r 'printf("PHP %s %s\n", PHP_VERSION, PHP_ZTS ? "ZTS" : "NTS");'

cp "$src/config.m4" "$out/config.m4"
cp -R "$src/src" "$out/src"

cd "$out"

echo "== phpize"
"$phpize" || die "phpize failed"

echo "== configure $configure_args"
# shellcheck disable=SC2086  # the argument string is split on purpose
if ! ./configure --with-php-config="$php_config" $configure_args 2>&1 | tee "$out/configure.log"; then
  die "configure failed, see $out/configure.log"
fi

echo "== make -j$jobs V=1"
if ! make -j"$jobs" V=1 2>&1 | tee "$out/build.log"; then
  die "make failed, see $out/build.log"
fi

so="$out/modules/numpower.so"
[ -f "$so" ] || die "build finished without producing $so"

# Load check: the extension must load into a bare PHP without a single message.
echo "== load check"
load_out=$("$php_bin" -n -d "extension=$so" -r 'exit(extension_loaded("numpower")?0:3);' 2>&1) \
  && load_rc=0 || load_rc=$?
if [ "$load_rc" -ne 0 ]; then
  [ -z "$load_out" ] || echo "$load_out" >&2
  die "load check failed (exit status $load_rc)"
fi
if [ -n "$load_out" ]; then
  echo "$load_out" >&2
  die "load check printed output (warnings count as failures)"
fi

finished=$(date +%s)
php_version=$("$php_bin" -n -r 'echo PHP_VERSION;')
php_zts=$("$php_bin" -n -r 'echo (int) PHP_ZTS;')

printf '{"so":"%s","php_version":"%s","zts":%s,"cc":"%s","configure_args":"%s","seconds":%s,"load_check":"ok"}\n' \
  "$(json_escape "$so")" "$(json_escape "$php_version")" "${php_zts:-0}" \
  "$(json_escape "$CC")" "$(json_escape "$configure_args")" "$((finished - started))"
