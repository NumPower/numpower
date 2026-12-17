#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#toolsets
# References: LLVM project release assets (github.com/llvm/llvm-project/releases); GNU tar manual
#
# Install a pinned LLVM release into a directory for CI (Linux x86_64 and aarch64).
#
# Usage: install-llvm.sh <version> <dir> [--full]
#
#   <version>  a pinned release from the table below (currently only 23.1.7)
#   <dir>      install prefix; its bin/ holds clang, clang-tidy, lld, llvm-*
#   --full     extract the whole archive (about 12 GB) instead of the CI subset
#
# The archive is downloaded from the official release page, its sha256 is compared
# with the value pinned below (computed from the downloaded asset), and only then
# unpacked. The install is cached by version: a marker file in <dir> names the
# version, asset, sha256 and profile, and a matching marker makes this script a
# no-op, so <dir> can be restored by actions/cache with the version in its key.
#
# Environment overrides (for offline tests): NP_LLVM_ARCHIVE (an already downloaded
# archive; it is still checked against the pinned hash), NP_LLVM_URL_BASE.
#
# macOS: the 23.1.7 release publishes no macOS archive, so this script refuses
# there. Jobs on macOS use Apple clang, or Homebrew LLVM where an LLVM toolchain is
# required.

set -euo pipefail

PROG=$(basename "$0")

die() {
  echo "$PROG: error: $*" >&2
  exit 1
}

usage() {
  echo "Usage: $PROG <version> <dir> [--full]" >&2
}

# ---- pinned release assets -------------------------------------------------------
# sha256 of the .tar.xz assets of release llvmorg-23.1.7, computed from the
# downloaded files (the digests shown on the release page agree):
#   LLVM-23.1.7-Linux-X64.tar.xz    2014889512 bytes
#   LLVM-23.1.7-Linux-ARM64.tar.xz  1828196644 bytes
SHA_23_1_7_LINUX_X64="18d3b71c62d87d2593e10fb8043b2c7484f3467fd2628c0055ff4629bfe48d78"
SHA_23_1_7_LINUX_ARM64="66cef051e42dd9b131130495079886549a51c6c03766636a7ec3d505c04ff153"

# What goes into the CI subset (names are relative to the archive's top directory).
# The release is statically linked, so the tools do not need the 1.5 GB of static
# libraries, the headers, or the Fortran, MLIR and debugger tools.
SUBSET_PATTERNS=(
  '*/bin/clang' '*/bin/clang-[0-9]*' '*/bin/clang++' '*/bin/clang-cl' '*/bin/clang-cpp'
  '*/bin/clang-tidy' '*/bin/run-clang-tidy' '*/bin/clang-apply-replacements'
  '*/bin/clang-extdef-mapping' '*/bin/clang-format' '*/bin/clang-scan-deps'
  '*/bin/lld' '*/bin/ld.lld' '*/bin/ld64.lld' '*/bin/lld-link'
  '*/bin/llvm-ar' '*/bin/llvm-ranlib' '*/bin/llvm-lib' '*/bin/llvm-dlltool'
  '*/bin/llvm-nm' '*/bin/llvm-objdump' '*/bin/llvm-objcopy' '*/bin/llvm-strip'
  '*/bin/llvm-readobj' '*/bin/llvm-readelf' '*/bin/llvm-symbolizer' '*/bin/llvm-addr2line'
  '*/bin/llvm-cov' '*/bin/llvm-profdata' '*/bin/llvm-config' '*/bin/llvm-cxxfilt'
  '*/bin/llvm-size' '*/bin/llvm-strings' '*/bin/llvm-link' '*/bin/llvm-as' '*/bin/llvm-dis'
  '*/bin/llvm-undname' '*/bin/llvm-mt' '*/bin/llvm-rc' '*/bin/llvm-windres'
  '*/bin/sancov' '*/bin/scan-build' '*/bin/scan-build-py' '*/bin/scan-view'
  '*/bin/analyze-build' '*/bin/intercept-build'
  '*/lib/clang' '*/lib/libear' '*/lib/libscanbuild' '*/lib/*-linux-gnu'
  '*/libexec' '*/share'
)

# ---- arguments ---------------------------------------------------------------------
version=""
dir=""
full=0
for arg in "$@"; do
  case "$arg" in
    --full) full=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) usage; die "unknown option: $arg" ;;
    *)
      if [ -z "$version" ]; then version="$arg"
      elif [ -z "$dir" ]; then dir="$arg"
      else usage; die "unexpected argument: $arg"
      fi
      ;;
  esac
done
[ -n "$version" ] && [ -n "$dir" ] || { usage; die "version and directory are required"; }

case "$version" in
  23.1.7) ;;
  *) die "version $version is not pinned in this script (add its asset hashes first)" ;;
esac

# ---- platform ----------------------------------------------------------------------
os=$(uname -s)
mach=$(uname -m)
case "$os:$mach" in
  Linux:x86_64) asset="LLVM-$version-Linux-X64.tar.xz"; sha="$SHA_23_1_7_LINUX_X64" ;;
  Linux:aarch64|Linux:arm64) asset="LLVM-$version-Linux-ARM64.tar.xz"; sha="$SHA_23_1_7_LINUX_ARM64" ;;
  Darwin:*) die "LLVM $version publishes no macOS archive; use Apple clang or Homebrew llvm on macOS" ;;
  *) die "unsupported platform $os $mach (Windows uses install-llvm.ps1)" ;;
esac
profile="subset"
[ "$full" -eq 1 ] && profile="full"
marker="$dir/.np-llvm-install"
want="version=$version asset=$asset sha256=$sha profile=$profile"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

# ---- cached? -----------------------------------------------------------------------
if [ -f "$marker" ] && [ "$(cat "$marker")" = "$want" ] && [ -x "$dir/bin/clang" ]; then
  banner=$("$dir/bin/clang" --version 2>/dev/null || true)
  case "$banner" in
    *"clang version $version"*)
      echo "$PROG: LLVM $version ($profile) already installed in $dir"
      exit 0
      ;;
  esac
fi

if [ -e "$dir" ] && [ -n "$(ls -A "$dir" 2>/dev/null)" ]; then
  die "$dir exists, is not empty and holds no matching LLVM install"
fi

# ---- download and verify -------------------------------------------------------------
work=$(mktemp -d "${TMPDIR:-/tmp}/np-llvm.XXXXXX")
cleanup() {
  rm -rf "$work"
}
trap cleanup EXIT

archive="${NP_LLVM_ARCHIVE:-}"
if [ -z "$archive" ]; then
  base="${NP_LLVM_URL_BASE:-https://github.com/llvm/llvm-project/releases/download/llvmorg-$version}"
  archive="$work/$asset"
  echo "$PROG: downloading $base/$asset"
  curl --fail --silent --show-error --location \
       --retry 5 --retry-delay 10 --connect-timeout 30 \
       --output "$archive" "$base/$asset"
fi
[ -f "$archive" ] || die "archive not found: $archive"

actual=$(sha256_of "$archive")
if [ "$actual" != "$sha" ]; then
  die "sha256 mismatch for $asset: expected $sha, got $actual"
fi
echo "$PROG: sha256 verified ($sha)"

# ---- unpack --------------------------------------------------------------------------
stage="$dir.partial"
rm -rf "$stage"
mkdir -p "$stage"
if [ "$full" -eq 1 ]; then
  tar -xJf "$archive" -C "$stage" --strip-components=1
else
  # GNU tar fails when a pattern matches nothing (a tool dropped from a later
  # release, say). Tolerate exactly that complaint and nothing else; the check
  # for a working clang below catches a subset that lost something essential.
  tar_err="$work/tar.err"
  set +e
  tar -xJf "$archive" -C "$stage" --strip-components=1 --wildcards \
      "${SUBSET_PATTERNS[@]}" 2> "$tar_err"
  tar_rc=$?
  set -e
  other_err=$(grep -v -e 'Not found in archive' -e 'Exiting with failure status' "$tar_err" || true)
  if [ -n "$other_err" ] || { [ "$tar_rc" -ne 0 ] && [ "$tar_rc" -ne 2 ]; }; then
    echo "$other_err" >&2
    die "tar failed with status $tar_rc"
  fi
  missing=$(grep -c 'Not found in archive' "$tar_err" || true)
  echo "$PROG: subset extracted ($missing patterns matched nothing in this release)"
fi

banner=$("$stage/bin/clang" --version 2>/dev/null || true)
case "$banner" in
  *"clang version $version"*) ;;
  *)
    rm -rf "$stage"
    die "unpacked compiler does not report version $version"
    ;;
esac

# The marker is written last, so a half-finished install is never trusted.
echo "$want" > "$stage/.np-llvm-install"
rmdir "$dir" 2>/dev/null || true
mkdir -p "$(dirname "$dir")"
mv "$stage" "$dir"
echo "$PROG: installed LLVM $version ($profile) in $dir"
"$dir/bin/clang" --version | head -n 1
