#!/bin/bash -eu
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: docs/spec/build.md#fuzzing
# References: ClusterFuzzLite documentation, "Build integration" (build.sh, $OUT, seed corpus
#             naming); OSS-Fuzz documentation, "Setting up a new project" (build environment
#             variables); CMake documentation (command-line options)
#
# Builds every fuzz target for ClusterFuzzLite. The base image runs this script, with CC, CFLAGS
# (sanitizer and coverage flags included), LIB_FUZZING_ENGINE, OUT and WORK in the environment.
#
# Per target <t> (one directory tests/fuzz/corpus/<t>/ each, see tests/fuzz/CMakeLists.txt):
#   $OUT/<t>                   the fuzzer, built as <t>_fuzz with ND_FUZZ_ENGINE=oss-fuzz
#   $OUT/<t>_seed_corpus.zip   the seed inputs of the target, without directory names
#
# The CMake build directory lives in $WORK, outside the source tree.

cd "$SRC/numpower"

build_dir="$WORK/numpower-cmake"

cmake -S . -B "$build_dir" -G Ninja \
    -DND_FUZZ_ENGINE=oss-fuzz \
    -DCMAKE_C_COMPILER="$CC" \
    -DCMAKE_C_FLAGS="$CFLAGS"

targets=()
for corpus in tests/fuzz/corpus/*/; do
    targets+=("$(basename "$corpus")_fuzz")
done

cmake --build "$build_dir" --target "${targets[@]}"

for corpus in tests/fuzz/corpus/*/; do
    name="$(basename "$corpus")"
    cp "$build_dir/tests/fuzz/${name}_fuzz" "$OUT/$name"
    rm -f "$OUT/${name}_seed_corpus.zip"
    zip -q -j "$OUT/${name}_seed_corpus.zip" "$corpus"*
done
