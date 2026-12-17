#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#ci-matrix, docs/spec/build.md#sanitizer-presets, docs/spec/binding.md#leak-checks
# References: php-src build documentation (configure --help, make targets), php.net releases JSON API, GitHub tag archives, Homebrew formulae bison/re2c/gmp
#
# Builds PHP from source (release, debug or ASan) on Linux or macOS, installs it into a
# prefix and records build-info.json. The prefix is what CI caches; the extension is then
# built against php-config of that prefix.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: build-php.sh --version 8.x.y [options]

  --version V      PHP version to build (required), for example 8.6.0
  --ts T           nts (default) or zts
  --variant V      release (default), debug or asan
  --prefix DIR     install prefix (default: out/php-<version>-<ts>-<variant> in the repository)
  --src-cache DIR  where downloaded source archives are kept (default: out/php-src-cache)
  --jobs N         parallel make jobs (default: number of CPUs)
  --cc CC          gcc or clang (default: gcc on Linux, clang on macOS)

The source archive comes from php.net and is checked against the sha256 published in the
releases JSON. If that is not possible the GitHub tag archive is used and its hash is pinned
on first use (a warning is printed). On macOS, bison, re2c and gmp must come from Homebrew.
A prefix left by an earlier run of this script (build-info.json or build-logs) is replaced; any other non-empty prefix is
refused. Set NP_KEEP_WORK=1 to keep the temporary source tree.
EOF
}

log() { printf 'build-php: %s\n' "$*"; }
warn() { printf 'build-php: warning: %s\n' "$*" >&2; }
die() { printf 'build-php: error: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# arguments
# ---------------------------------------------------------------------------
version=""
ts="nts"
variant="release"
prefix=""
src_cache=""
jobs=""
cc=""

need_value() {
    # $1 = option name, $2 = number of remaining words
    [ "$2" -ge 2 ] || die "option $1 needs a value"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --version) need_value "$1" $#; version=$2; shift 2 ;;
        --version=*) version=${1#*=}; shift ;;
        --ts) need_value "$1" $#; ts=$2; shift 2 ;;
        --ts=*) ts=${1#*=}; shift ;;
        --variant) need_value "$1" $#; variant=$2; shift 2 ;;
        --variant=*) variant=${1#*=}; shift ;;
        --prefix) need_value "$1" $#; prefix=$2; shift 2 ;;
        --prefix=*) prefix=${1#*=}; shift ;;
        --src-cache) need_value "$1" $#; src_cache=$2; shift 2 ;;
        --src-cache=*) src_cache=${1#*=}; shift ;;
        --jobs) need_value "$1" $#; jobs=$2; shift 2 ;;
        --jobs=*) jobs=${1#*=}; shift ;;
        --cc) need_value "$1" $#; cc=$2; shift 2 ;;
        --cc=*) cc=${1#*=}; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown option: $1" ;;
    esac
done

[ -n "$version" ] || { usage >&2; die "--version is required"; }
printf '%s' "$version" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+([A-Za-z][A-Za-z0-9.]*)?$' \
    || die "--version must look like 8.x.y, got: $version"
case "$ts" in nts|zts) ;; *) die "--ts must be nts or zts, got: $ts" ;; esac
case "$variant" in release|debug|asan) ;; *) die "--variant must be release, debug or asan, got: $variant" ;; esac

os=$(uname -s)
arch=$(uname -m)
case "$os" in
    Linux|Darwin) ;;
    *) die "unsupported operating system: $os (use build-php-windows.ps1 on Windows)" ;;
esac

if [ -z "$cc" ]; then
    if [ "$os" = Darwin ]; then cc=clang; else cc=gcc; fi
fi
case "$cc" in gcc|clang) ;; *) die "--cc must be gcc or clang, got: $cc" ;; esac
command -v "$cc" >/dev/null 2>&1 || die "compiler not found: $cc"

if [ -z "$jobs" ]; then
    if command -v nproc >/dev/null 2>&1; then
        jobs=$(nproc)
    else
        jobs=$(sysctl -n hw.ncpu 2>/dev/null || echo 2)
    fi
fi
printf '%s' "$jobs" | grep -Eq '^[1-9][0-9]*$' || die "--jobs must be a positive integer, got: $jobs"

script_dir=$(cd "$(dirname "$0")" && pwd)
repo_root=$(cd "$script_dir/../.." && pwd)
[ -n "$prefix" ] || prefix="$repo_root/out/php-$version-$ts-$variant"
[ -n "$src_cache" ] || src_cache="$repo_root/out/php-src-cache"

# ---------------------------------------------------------------------------
# helpers (no GNU-only tools: sha256sum, readlink -f, sed -i and grep -P are avoided)
# ---------------------------------------------------------------------------
sha256_stdin() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum | awk '{print $1}'
    else
        shasum -a 256 | awk '{print $1}'
    fi
}

sha256_file() {
    sha256_stdin <"$1"
}

# JSON string body of stdin (no surrounding quotes)
json_escape() {
    sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' | awk 'BEGIN { ORS = "" } NR > 1 { printf "\\n" } { print }'
}

abs_dir() {
    mkdir -p "$1"
    (cd "$1" && pwd)
}

SECONDS=0
work=""
cleanup() {
    if [ -n "$work" ] && [ -d "$work" ] && [ "${NP_KEEP_WORK:-0}" != 1 ]; then
        rm -rf "$work"
    fi
}
trap cleanup EXIT

script_sha=$(tr -d '\r' <"$0" | sha256_stdin)
cache_key="php-$version-$ts-$variant-$cc-$os-$arch-$script_sha"

log "version $version, $ts, $variant, cc $cc, $os $arch, jobs $jobs"

# ---------------------------------------------------------------------------
# prefix and source cache
# ---------------------------------------------------------------------------
if [ -e "$prefix" ] && [ -n "$(ls -A "$prefix" 2>/dev/null || true)" ]; then
    # build-logs is created by this script at the start of a run, so it also marks failed runs
    { [ -f "$prefix/build-info.json" ] || [ -d "$prefix/build-logs" ]; } \
        || die "refusing to reuse a non-empty prefix that is not the output of this script: $prefix"
    rm -rf "$prefix"
fi
prefix=$(abs_dir "$prefix")
src_cache=$(abs_dir "$src_cache")
logdir="$prefix/build-logs"
mkdir -p "$logdir"

# ---------------------------------------------------------------------------
# source archive
# ---------------------------------------------------------------------------
fetch() {
    # $1 url, $2 destination
    curl -fsSL --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -o "$2" "$1"
}

published_sha256() {
    local json esc
    json=$(curl -fsSL --proto '=https' --tlsv1.2 --retry 2 \
        "https://www.php.net/releases/index.php?json&version=$version") || return 1
    esc=$(printf '%s' "$version" | sed 's/\./\\./g')
    printf '%s' "$json" | tr '{}' '\n\n' \
        | grep -E "\"filename\" *: *\"php-$esc\.tar\.xz\"" \
        | sed -n -E 's/.*"sha256" *: *"([0-9a-fA-F]{64})".*/\1/p' \
        | head -n 1 || true
}

source_origin=""
source_sha=""
tarball=""

fetch_from_phpnet() {
    local expected got
    expected=$(published_sha256 || true)
    if [ -z "$expected" ]; then
        warn "no published sha256 for php-$version.tar.xz on php.net"
        return 1
    fi
    tarball="$src_cache/php-$version.tar.xz"
    if [ -f "$tarball" ] && [ "$(sha256_file "$tarball")" = "$expected" ]; then
        log "using cached $tarball"
    else
        log "downloading php-$version.tar.xz from php.net"
        rm -f "$tarball"
        if ! fetch "https://www.php.net/distributions/php-$version.tar.xz" "$tarball"; then
            warn "download from php.net failed"
            rm -f "$tarball"
            return 1
        fi
    fi
    got=$(sha256_file "$tarball")
    if [ "$got" != "$expected" ]; then
        rm -f "$tarball"
        die "sha256 mismatch for php-$version.tar.xz: published $expected, got $got"
    fi
    source_origin="php.net"
    source_sha=$got
    return 0
}

fetch_from_github() {
    local pin got
    tarball="$src_cache/php-$version.github.tar.gz"
    pin="$tarball.sha256"
    if [ ! -f "$tarball" ]; then
        log "downloading the php-$version tag archive from GitHub"
        fetch "https://github.com/php/php-src/archive/refs/tags/php-$version.tar.gz" "$tarball" \
            || { rm -f "$tarball"; die "could not download the GitHub tag archive for php-$version"; }
    fi
    got=$(sha256_file "$tarball")
    if [ -f "$pin" ]; then
        [ "$(cat "$pin")" = "$got" ] \
            || die "GitHub archive hash changed since it was pinned (pin: $(cat "$pin"), now: $got)"
    else
        printf '%s\n' "$got" >"$pin"
        warn "no published hash was available: pinned $got on first use (trust on first use)"
    fi
    source_origin="github-tag-tofu"
    source_sha=$got
}

if ! fetch_from_phpnet; then
    warn "falling back to the GitHub tag archive; its integrity is not verified against php.net"
    fetch_from_github
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/np-php-build.XXXXXX")
srcdir="$work/src"
mkdir -p "$srcdir"
log "extracting the sources"
tar -xf "$tarball" -C "$srcdir" --strip-components=1

# ---------------------------------------------------------------------------
# tools and libraries
# ---------------------------------------------------------------------------
gmp_arg="--with-gmp"
if [ "$os" = Darwin ]; then
    command -v brew >/dev/null 2>&1 || die "Homebrew is required on macOS (brew install bison re2c gmp)"
    for formula in bison re2c gmp; do
        brew list --versions "$formula" >/dev/null 2>&1 \
            || die "Homebrew formula missing: brew install $formula"
    done
    bison_prefix=$(brew --prefix bison)
    re2c_prefix=$(brew --prefix re2c)
    gmp_prefix=$(brew --prefix gmp)
    # the system bison is too old for php-src; put the Homebrew tools first
    PATH="$bison_prefix/bin:$re2c_prefix/bin:$PATH"
    export PATH
    gmp_arg="--with-gmp=$gmp_prefix"
fi

CC=$cc
export CC
ubsan_ignorelist_path=""
ubsan_ignorelist_text=""
case "$variant" in
    asan)
        asan_cflags="-DZEND_TRACK_ARENA_ALLOC"
        if [ "$cc" = clang ]; then
            asan_cflags="$asan_cflags -fno-sanitize=function"
            # UBSan ignore list for PHP's own JIT sources (clang only; gcc has no such list and keeps
            # full UBSan, and gcc 14 reports nothing on 8.3.37). The 8.3 JIT backend
            # (ext/opcache/jit/zend_jit_x86.dasc, compiled through zend_jit.c) forms a member access
            # through a null zend_op pointer; with -fno-sanitize-recover that aborts the first opcache
            # script. It is an upstream defect, so the "undefined" section below switches off the UBSan
            # checks, and only those, for code defined in files under ext/opcache/jit/. ASan still covers
            # those files; functions that the JIT files merely include from other directories (the Zend
            # headers) and every other file keep full UBSan.
            # The list is applied for every version, not only 8.3. Measured with clang 23, only 8.3.37
            # aborts without it (8.4.28, 8.5.13 and 8.6.0 pass either way), but the JIT sources are PHP
            # code that this project neither owns nor tests, a one-line load check exercises little of
            # the JIT, and one rule for all branches is easier to audit than a per-branch table that a
            # later patch release can invalidate.
            # The pattern is *ext/opcache/jit/* so that it matches absolute and relative compiler paths.
            # The file must outlive the configure step (the flags are baked into the Makefiles) and must be
            # one word of CFLAGS, so it lives in build-logs and its path may not contain blanks.
            ubsan_ignorelist_path="$logdir/ubsan-ignorelist.txt"
            case "$ubsan_ignorelist_path" in
                *[[:space:]]*) die "the prefix path must not contain blanks (the sanitizer ignore list is passed through CFLAGS): $ubsan_ignorelist_path" ;;
            esac
            ubsan_ignorelist_text='# Generated by build-php.sh for variant asan with clang. Do not edit.
# Drops UBSan (and nothing else) for the JIT sources of PHP itself.
[undefined]
src:*ext/opcache/jit/*'
            printf '%s\n' "$ubsan_ignorelist_text" >"$ubsan_ignorelist_path"
            asan_cflags="$asan_cflags -fsanitize-ignorelist=$ubsan_ignorelist_path"
        fi
        CFLAGS=$asan_cflags
        export CFLAGS
        # configure probes and generator tools run instrumented code and must not fail on leaks
        ASAN_OPTIONS="detect_leaks=0${ASAN_OPTIONS:+:$ASAN_OPTIONS}"
        export ASAN_OPTIONS
        ;;
esac

# ---------------------------------------------------------------------------
# build steps; each one runs in its own subshell, so every function is a single && chain
# ---------------------------------------------------------------------------
run_step() {
    local name=$1
    shift
    log "$name"
    if ! ( "$@" ) >"$logdir/$name.log" 2>&1; then
        tail -n 40 "$logdir/$name.log" >&2 || true
        die "step '$name' failed; full log: $logdir/$name.log"
    fi
}

do_buildconf() { cd "$srcdir" && ./buildconf --force; }
do_help() { cd "$srcdir" && ./configure --help; }

if [ ! -x "$srcdir/configure" ]; then
    # the GitHub archive carries no generated configure script
    run_step buildconf do_buildconf
fi
run_step configure-help do_help

# opcache: before 8.5 it is a switch; later it is always built in and the switch is gone
opcache_switch=""
if grep -Eq -- '--(enable|disable)-opcache([[:space:]=]|$)' "$logdir/configure-help.log"; then
    opcache_switch="--enable-opcache"
fi

cfg=(--prefix="$prefix" --disable-all --enable-cli --enable-cgi --enable-phpdbg)
if [ -n "$opcache_switch" ]; then cfg+=("$opcache_switch"); fi
cfg+=(--enable-tokenizer --enable-ctype "$gmp_arg" --enable-zend-test=shared)
if [ "$ts" = zts ]; then cfg+=(--enable-zts); fi
case "$variant" in
    debug) cfg+=(--enable-debug) ;;
    asan) cfg+=(--enable-debug --enable-address-sanitizer --enable-undefined-sanitizer) ;;
esac
configure_args="${cfg[*]}"

do_configure() { cd "$srcdir" && ./configure "${cfg[@]}"; }
do_make() { cd "$srcdir" && make -j"$jobs"; }
do_install() { cd "$srcdir" && make install; }

run_step configure do_configure
if grep -q 'unrecognized options' "$logdir/configure.log"; then
    grep 'unrecognized options' "$logdir/configure.log" >&2
    die "configure ignored a switch named above; see configure-help.log for the real name on this branch"
fi
run_step make do_make
run_step install do_install

# ---------------------------------------------------------------------------
# load check
# ---------------------------------------------------------------------------
php="$prefix/bin/php"
php_config="$prefix/bin/php-config"
[ -x "$php" ] || die "php was not installed: $php"
extdir=$("$php_config" --extension-dir)

ext_flags="-n -d display_errors=stderr -d extension_dir=$extdir -d extension=zend_test"
opcache_mode="builtin"
if [ -f "$extdir/opcache.so" ]; then
    ext_flags="$ext_flags -d zend_extension=opcache"
    opcache_mode="shared"
fi
jit_flags="-d opcache.enable_cli=1 -d opcache.file_update_protection=0 -d opcache.jit_buffer_size=16M -d opcache.jit=tracing"

check_php="$logdir/check.php"
cat >"$check_php" <<'EOF'
<?php
$o = array();
$o['version'] = PHP_VERSION;
// PHP 8.6 made these constants booleans, older branches use integers
$o['php_debug'] = (int)PHP_DEBUG;
$o['zend_debug_build'] = (bool)ZEND_DEBUG_BUILD;
$o['zts'] = (int)PHP_ZTS;
$o['sapi'] = PHP_SAPI;
$o['extensions'] = get_loaded_extensions();
$o['has_opcache'] = function_exists('opcache_get_status');
$s = $o['has_opcache'] ? opcache_get_status(false) : false;
$o['jit'] = (is_array($s) && isset($s['jit'])) ? $s['jit'] : null;
echo json_encode($o);
EOF

log "load check"
php_v=$("$php" -n -v 2>&1) || die "php -v failed"
printf '%s\n' "$php_v"
# shellcheck disable=SC2086
check_json=$("$php" $ext_flags $jit_flags "$check_php") || die "the load check script failed"
printf '%s\n' "$check_json" >"$logdir/load-check.json"

problems=0
expect() {
    # $1 = fixed string that must appear in the check JSON, $2 = description
    if ! printf '%s' "$check_json" | grep -Fq -- "$1"; then
        printf 'build-php: load check problem: %s (wanted %s)\n' "$2" "$1" >&2
        problems=$((problems + 1))
    fi
}
expect "\"version\":\"$version\"" "php reports a different version"
if [ "$ts" = zts ]; then expect '"zts":1' "thread safety"; else expect '"zts":0' "thread safety"; fi
if [ "$variant" = release ]; then expect '"php_debug":0' "debug flag"; else expect '"php_debug":1' "debug flag"; fi
expect '"zend_test"' "zend_test extension not loaded"
expect '"gmp"' "gmp extension not loaded"
expect '"has_opcache":true' "opcache not available"
[ "$problems" -eq 0 ] || die "load check failed"

jit_on=false
if printf '%s' "$check_json" | grep -Fq '"on":true'; then jit_on=true; fi
log "load check passed; opcache $opcache_mode; JIT on (tracing probe): $jit_on"

# ---------------------------------------------------------------------------
# build-info.json
# ---------------------------------------------------------------------------
info_i=$("$php" -n -i 2>&1 | grep -E '^(Debug Build|Thread Safety|Zend Extension Build|PHP Extension Build|Zend Memory Manager|Zend Max Execution Timers|Zend Signal Handling|PHP Version|Compiler|Architecture) =>' | awk '!seen[$0]++' || true)
gcc_version=$("$cc" --version 2>&1 | head -n 1)
duration=$SECONDS

{
    printf '{\n'
    printf '  "script": "build-php.sh",\n'
    printf '  "script_sha256": "%s",\n' "$script_sha"
    printf '  "version": "%s",\n' "$version"
    printf '  "ts": "%s",\n' "$ts"
    printf '  "variant": "%s",\n' "$variant"
    printf '  "cc": "%s",\n' "$cc"
    printf '  "compiler": "%s",\n' "$(printf '%s' "$gcc_version" | json_escape)"
    printf '  "os": "%s",\n' "$os"
    printf '  "arch": "%s",\n' "$arch"
    printf '  "source_origin": "%s",\n' "$source_origin"
    printf '  "source_sha256": "%s",\n' "$source_sha"
    printf '  "configure_args": "%s",\n' "$(printf '%s' "$configure_args" | json_escape)"
    printf '  "cflags": "%s",\n' "$(printf '%s' "${CFLAGS:-}" | json_escape)"
    printf '  "ubsan_ignorelist_path": "%s",\n' "$(printf '%s' "$ubsan_ignorelist_path" | json_escape)"
    printf '  "ubsan_ignorelist": "%s",\n' "$(printf '%s' "$ubsan_ignorelist_text" | json_escape)"
    printf '  "opcache_mode": "%s",\n' "$opcache_mode"
    printf '  "php_v": "%s",\n' "$(printf '%s' "$php_v" | json_escape)"
    printf '  "php_i": "%s",\n' "$(printf '%s' "$info_i" | json_escape)"
    printf '  "load_check": %s,\n' "$check_json"
    printf '  "jit_on_with_tracing": %s,\n' "$jit_on"
    printf '  "duration_seconds": %s,\n' "$duration"
    printf '  "cache_key": "%s",\n' "$cache_key"
    printf '  "built_utc": "%s"\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf '}\n'
} >"$prefix/build-info.json"

log "done in ${duration}s; prefix: $prefix"
printf 'CACHE_KEY=%s\n' "$cache_key"
if [ -n "${GITHUB_OUTPUT:-}" ]; then
    printf 'cache-key=%s\n' "$cache_key" >>"$GITHUB_OUTPUT"
fi
