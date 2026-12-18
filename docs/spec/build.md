<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: (this document)
References: C11 (ISO/IEC 9899:2011, draft N1570); IEEE 754-2019; System V x86-64 psABI
(micro-architecture levels); Intel 64 and IA-32 Architectures Software Developer's Manual, Vol. 2A (CPUID);
php-src headers and build scripts at tag php-8.6.0 (BSD-3-Clause), read only; public documentation of
CMake, GitHub Actions, ClusterFuzzLite, LLVM, GCC, MSVC, cppcheck, CodeQL, Infer, php-sdk-binary-tools,
php-windows-builder and setup-php
-->

# Build, toolchain and CI specification

This document is normative for how NumPower is built, checked and tested: build options, Windows toolsets, ISA tiers, the floating-point policy, warnings, hardening, sanitizers, static analysis, fuzzing, the stub pipeline, the CI matrix, the provenance checks and file headers. Committed files cite it as `docs/spec/build.md#<anchor>`. The contracts of the PHP binding (object layout, handlers, operators, lifecycle, leak checks) are in `docs/spec/binding.md`.

Terms used below:

- **core**: `src/core` and `src/kernels` (and, from the code-generation phase, `src/generated`). Zend-free C11; it never includes a PHP or Zend header and never calls PHP.
- **binding**: `src/php`, the PHP extension code. It is the only code that includes PHP headers.
- **spike**: `src/php/spike`, `tests/phpt/spike`, `tests/spike`, the `NumPower\Spike` functions and the `numpower.spike_*` INI entries. Everything marked "spike (removed when the binding lands)" is deleted when the real binding replaces it.
- **TU**: translation unit (one `.c` file and what it includes).

<a id="build-options"></a>
## Build options

NumPower has three build systems that compile the same sources with the same flag sets:

- `config.m4` (phpize on Linux and macOS) and `config.w32` (phpize on Windows) build the PHP extension `numpower`. Core and kernel sources are compiled into the extension with their own per-file or per-directory flags.
- `CMakeLists.txt` builds the core as the static library `ndcore`, the C unit tests (`nd_tests`), the fuzz targets and the analysis targets. The sanitizer, analyser and hygiene jobs run on this build.

**Options.** Every option is off by default; the defaults are the shipped configuration.

| Unix (`config.m4`) | Windows (`config.w32`) | CMake | Default | Effect |
|---|---|---|---|---|
| `--enable-numpower` | `--enable-numpower` | (always) | — | builds the extension, shared or static |
| `--enable-numpower-dev` | `--enable-numpower-dev` | `ND_DEV=ON` | off | warnings become errors (`-Werror` / `/WX`) on NumPower TUs only |
| `--enable-numpower-debug` | `--enable-numpower-debug` | `ND_DEBUG=ON` | off | `ND_DEBUG=1`: assertions, the debug canary, the owner-thread token, the leaked-object report |
| `--enable-numpower-hardening` | `--enable-numpower-hardening` | `ND_HARDENING=ON` | off | `ND_HARDENED=1` and the flags of [hardening](#hardening) |
| — | `--enable-numpower-asan` | `ND_SANITIZER=msvc-asan` | off | `/fsanitize=address /Zi` on every NumPower TU, `/DEBUG` on the DLL link |
| — | `--enable-numpower-zend-debug` | — | off | forces `ZEND_DEBUG=1` (and no `NDEBUG`) on NumPower TUs; needed against a Windows ASan PHP whose devel pack configures extensions with `ZEND_DEBUG=0` while its engine runs with `ZEND_DEBUG=1`. In a phpize build the inherited `ZEND_DEBUG=0`, `NDEBUG` and `NDebug` defines are removed from `CFLAGS`, not overridden |
| — | — | `ND_ANALYSIS=ON` | off | `ND_ANALYSIS=1` and the amalgamation target (see [static analysis](#static-analysis)) |
| — | — | `ND_SANITIZER=<kind>` | none | sanitizer flags (see [sanitizer presets](#sanitizer-presets)) |
| — | — | `ND_VALGRIND=ON` | off | `ND_VALGRIND=1`: Valgrind client requests |
| — | — | `ND_FUZZ_ENGINE=none\|libfuzzer\|oss-fuzz` | `none` | fuzz executables (see [fuzzing](#fuzzing)) |
| — | — | `ND_PHP_INCLUDE_DIRS=<list>` | unset | creates the `nd_php_check` object library (below) |
| — | — | `ND_PHP_TS=OFF\|ON`, `ND_PHP_ZEND_DEBUG=0\|1` | `OFF`, `0` | Windows only, for `nd_php_check`: adds `ZTS=1` and sets `ZEND_DEBUG` |
| — | — | `ND_MSVC_ASAN_UAR=OFF\|ON` | `OFF` | `msvc-asan` only: also compile with `/fsanitize-address-use-after-return` (see [sanitizer presets](#sanitizer-presets)) |
| — | — | `ND_EXTRA_C_FLAGS=<list>` | empty | a CMake list appended to every NumPower TU that is not marked `TEST` (below); presets use it for analyser switches such as `-fanalyzer` and `/analyze`. It never reaches the compiler probes |
| — | — | `ND_EXPECT_COMPILER=any\|gcc\|clang\|appleclang\|msvc\|clangcl` | `any` | the compiler family a preset needs; configure stops with a message when it finds another one. The `gcc-*` and `clang-*` presets take the compiler from the `CC` environment variable |
| — | — | `ND_EXPECT_TSA_C_MEMBERS=ON\|OFF` | `OFF` | when ON, configure stops if the probe of `guarded_by` on a C struct member (`ND_HAVE_TSA_C_MEMBERS`) gives 0; the `clang-dev`, `clangcl-dev` and `macos-asan` presets set it (Apple clang with `macos-asan` needs `-DND_EXPECT_TSA_C_MEMBERS=OFF`), so that a probe that breaks cannot switch the member guards off unnoticed on the rows that must check them |

**Never `-Werror` in shipped builds.** `-Werror` and `/WX` appear only with `--enable-numpower-dev` or `ND_DEV=ON`, which CI and the `*-dev` presets use. A user or distributor building with the defaults never gets a build that fails on a new compiler warning.

**Build macros.** Every build system defines these to `0` or `1` on every NumPower TU (default `0`): `ND_DEBUG`, `ND_ANALYSIS`, `ND_HARDENED`, `ND_HAVE_ISA_X86_64_V2`, `ND_HAVE_ISA_X86_64_V3`, `ND_HAVE_ISA_X86_64_V4`, `ND_HAVE_ISA_AARCH64`, `ND_HAVE_ATTR_MALLOC_DEALLOC` (set to 1 only by a `-Werror` compile probe of `__attribute__((malloc(dealloc_fn, 1)))`), and `ND_HAVE_TSA_C_MEMBERS` (set to 1 only by a `-Werror -Wthread-safety` compile probe of a locked access to a C struct member declared with `guarded_by(lock)`; `/WX /clang:-Wthread-safety` with clang-cl; always 0 for GCC and cl). `ND_APPLE_CLANG_HAS_MALLOC_DEALLOC` is provided by CI for Apple clang only. `ND_FAULT_INJECTION`, `ND_VALGRIND` and `ND_UNDER_ASAN`/`ND_UNDER_MSAN`/`ND_UNDER_TSAN` are normalised to 0/1 by the core headers and set only by specific presets. Code tests every one of them with `#if`, never `#ifdef`; `-Wundef` catches a missing definition, and a value other than 0 or 1 is a compile error.

**General rules.**

- Includes are relative and quoted (`#include "../core/nd_common.h"`). The build systems add no project include directories.
- No `-march=native`. ISA flags appear only on the kernel TUs (see [ISA tiers](#isa-tiers)).
- No link flags in CFLAGS: link flags go through `NUMPOWER_SHARED_LIBADD` / `LDFLAGS` with `PHP_SUBST`. No BLAS, LAPACK or other external library is linked.
- No build file references `legacy/`.
- Sources are listed explicitly in all three build systems; nothing is globbed, except the analysis-only `nd_php_check` target.
- phpize runs only in copies of the extension sources outside the repository. CMake binary directories are `out/<preset>` (ignored by Git).

**Source list** (paths relative to the extension root; later phases extend it in all three build systems at once):

| Group | Files |
|---|---|
| core | `src/core/nd_platform.c`, `src/core/dispatch.c` |
| kernels | `src/kernels/x86_64/nd_kern_x86_64.c`, `src/kernels/x86_64_v2/nd_kern_x86_64_v2.c`, `src/kernels/x86_64_v3/nd_kern_x86_64_v3.c`, `src/kernels/x86_64_v4/nd_kern_x86_64_v4.c`, `src/kernels/aarch64/nd_kern_aarch64.c` |
| binding | `src/php/module.c` |
| spike (removed when the binding lands) | `src/php/spike/spike_object.c`, `src/php/spike/spike_alloc.c`, `src/php/spike/spike_ops.c`, `src/php/spike/spike_probe.c` |

**Flag plumbing in `config.m4`.**

- `NUMPOWER_CFLAGS` (every TU), `NUMPOWER_CORE_CFLAGS` (core and kernel TUs) and `NUMPOWER_BINDING_CFLAGS` (binding and spike TUs).
- `-std=c11` and `-ffp-contract=off` on every TU. Configure fails if the compiler rejects `-ffp-contract=off`.
- Every optional flag is probed with `AX_CHECK_COMPILE_FLAG` (phpize includes `build/ax_check_compile_flag.m4` on every supported branch). `PHP_CHECK_GCC_ARG` is never used: the php.m4 of newer PHP releases no longer defines it. The probes compile with `-Werror` (`/WX` in `config.w32`), so a flag that the compiler only warns about is left out: Clang accepts an unknown `-W` option with a warning. `NUMPOWER_FLAG` adds `-Werror` and a prototyped probe unit itself, because the `AX_CHECK_COMPILE_FLAG` shipped with phpize of PHP 8.4 (serial 7) does not add `-Werror`, while the one of PHP 8.5 and later (serial 11) does.
- Binding and spike sources go through `PHP_NEW_EXTENSION` with `-DZEND_ENABLE_STATIC_TSRMLS_CACHE=1`; core and kernel sources through `PHP_ADD_SOURCES_X` with per-file flags; `PHP_ADD_BUILD_DIR` for every source directory.
- x86-64 kernel TUs are compiled only when the host CPU is x86_64; the AArch64 TU only when it is aarch64 or arm64.

**Flag plumbing in `config.w32`.**

- `EXTENSION("numpower", ...)` with `/DZEND_ENABLE_STATIC_TSRMLS_CACHE=1`, and one `ADD_SOURCES` call per source directory, so that every directory gets its own `CFLAGS_BD_<DIR>` variable. `<DIR>` is the build directory with `\`, `/`, `.` and `-` replaced by `_`, in upper case.
- The generated compile rule is `$(CC) $(CFLAGS_<EXT>_OBJ) $(CFLAGS) $(CFLAGS_BD_<DIR>) /c ...`. The per-directory variable comes after `$(CFLAGS)`, so per-directory `/arch:` flags and the `ZEND_DEBUG` override win over the devel pack's defaults.
- `--enable-numpower-zend-debug` adds `/D ZEND_DEBUG=1 /U NDEBUG /U NDebug` to every NumPower `CFLAGS_BD_*` variable. In a phpize build the extension is the only thing the generated Makefile compiles, so `config.w32` first removes `/D ZEND_DEBUG=0`, `/D NDEBUG` and `/D NDebug` from `CFLAGS`; cl then prints no D9025 notice (an option overridden by a later one). An in-tree build, which shares `CFLAGS` with all of PHP, and any build whose `CFLAGS` still holds one of those defines after the removal, get the override `/U ZEND_DEBUG /D ZEND_DEBUG=1 /U NDEBUG /U NDebug` instead. The per-directory flags are enough: the fallback rewrite of the generated Makefile (`tools/ci/build-ext-windows.ps1 -MakefileZendDebug`) stays available but is not used (see [open checks](#open-checks)).
- `ADD_SOURCES` gets the extension directory and file names that carry their source directory (`src\core\dispatch.c`). The 8.4 phpize scripts do not turn a separate source-directory argument into a build directory of its own: the objects land in the build root and the per-directory variable is named `CFLAGS_BD_`, so no per-directory flag would reach them.
- Configure stops with a message for a target architecture other than x64 and arm64 (`config.m4`: other than x86_64 and aarch64): no kernel tier exists for it.

**CMake.** CMake 3.25 or newer; C11 without compiler extensions; `compile_commands.json` is always exported. The options above are cache options. The configure, build and test presets live in `CMakePresets.json`; their names are a contract with CI and are listed in [sanitizer presets](#sanitizer-presets). Presets contain no machine paths: the clang-cl presets read the LLVM `bin` directory from the environment variable `ND_LLVM_BIN`, and `macos-asan` reads `ND_MACOS_LLVM`. ctest labels are `unit`, `negative` and `fuzz-replay`. The dispatch suite is registered a second time as the ctest test `dispatch` (label `unit`, `nd_tests --filter=dispatch.*`), so that `ctest -R dispatch -V` shows the per-tier result lines; utest has no suite exclusion, so the full `nd_tests` run executes it as well.

**Warning-set functions.** `nd_core_warnings(<target> [NO_FP] [TEST])` and `nd_binding_warnings(<target> [NO_FP] [TEST])` apply the sets of [warnings](#warnings). `NO_FP` leaves out the floating-point flags (only the negative fast-math tests use it, because they add the forbidden flag themselves). `TEST` marks test and fuzz-harness targets: they get the same warning and floating-point flags, but not `ND_EXTRA_C_FLAGS`, so analyser switches (`-fanalyzer`, `/analyze`) never run on tests, whose deliberate allocator tricks they would report.

**Negative compile tests** (ctest label `negative`): each is an object library excluded from `all`, built by a test that is expected to fail.

| Test | Must fail because |
|---|---|
| `neg_fastmath` | `nd_fp.h` rejects `-ffast-math` (GCC/Clang), `/fp:fast` and `/fp:contract` (MSVC; two tests) |
| `neg_raw_alloc` | a call to `malloc` after including `nd_common.h` hits the raw-allocation ban |
| `neg_macro_value` | `ND_DEBUG` defined as 2 hits the 0/1 check |
| `neg_annot_direct` | including `nd_annot.h` directly (instead of `nd_common.h`) is an error |

**`nd_php_check`** (CMake, only when `ND_PHP_INCLUDE_DIRS` is set): an object library that compiles every `src/php/**/*.c` against the PHP headers, with the binding warning set, so that warnings, clang-tidy and `/analyze` cover the binding without phpize. It is never linked. Its sources are found with `file(GLOB_RECURSE ... CONFIGURE_DEPENDS)`, the one allowed glob, because the target exists only for analysis. The PHP include directories are `SYSTEM`. Defines on every platform: `ZEND_ENABLE_STATIC_TSRMLS_CACHE=1 COMPILE_DL_NUMPOWER ZEND_COMPILE_DL_EXT=1`; on Windows also the define list of [warnings](#warnings). On Linux and macOS `ZTS` and `ZEND_DEBUG` come from the PHP build's own `php_config.h`.

<a id="toolsets"></a>
## Toolsets

**Windows toolset per PHP branch.** PHP on Windows refuses to load an extension that was linked by a newer linker generation than the PHP core. Each branch is therefore built with this toolset:

| PHP branch | Official build (CRT, core linker) | Toolset for NumPower | php-sdk starter | Rejected |
|---|---|---|---|---|
| 8.4, 8.5 | vs17, 14.44 | VS 2022 14.41 | `phpsdk-vs17-x64.bat` | extensions linked by 14.50 (VS 18) |
| 8.6 | vs18, 14.51 | VS 18 14.50 (VS 2022 14.41 also loads) | `phpsdk-vs18-x64.bat` | — |
| master | vs18 | VS 18 | `phpsdk-vs18-x64.bat` | CI only, allowed to fail |

- php-sdk-binary-tools 2.9.0 drives every Windows phpize build. clang-cl builds pass `--with-toolset=clang` to the configure step. clang-cl phpize builds work with every supported devel pack (8.4 to 8.6).
- Builds and tests use only the patch releases that `docs/spec/binding.md#version-gates` supports: 8.4.28 and later, 8.5.13 and later, 8.6.0 and later. PHP 8.3 is not supported (see `docs/spec/binding.md#version-gates` for the reason); configuring against 8.3 stops with an error (`config.m4`, `config.w32`), and so does compiling against its headers (`src/php/nd_php.h`).
- PHP built from source (debug and ASan variants) uses the same starters; its dependency packages use the CRT of the branch (vs17 for 8.4 and 8.5, vs18 for 8.6 and later).
- **Windows ASan PHP exists for 8.5 and later only.** The 8.4 build system honours `--enable-sanitizer` only with the clang toolset; with cl it silently produces a plain release build. `tools/ci/build-php-windows.ps1 -Variant asan` therefore refuses branches before 8.5, and its load check proves ASan (`php.exe` or the PHP core DLL imports `clang_rt.asan_dynamic-x86_64.dll`, and `php -i` reports `Debug Build => yes`). An ASan PHP 8.4 is built with `tools/ci/build-php.sh` on Linux instead; the CI ASan rows run 8.6.
- The official CI matrix uses `php/php-windows-builder`, which builds with the toolsets php-src uses: runner `windows-2022` for 8.4 and 8.5 and `windows-2025` (the Visual Studio 2026 image; the `windows-2025-vs2026` label is retired) for 8.6.
- **`/std:c11` and the PHP headers** (open check S10). `/std:c11` compiles the 8.5 and 8.6 headers with cl (14.41, 14.50) and with clang-cl. The 8.4 headers fail with cl: `zend_portability.h` declares `zend_max_align_t` from `max_align_t` whenever `__STDC_VERSION__` is at least 201112L, which `/std:c11` sets, and the MSVC C headers declare no `max_align_t` (8.5 and later skip that branch on Windows). The narrowest fix is `/D max_align_t=double` (the 8-byte alignment of the fallback union) on binding TUs, for cl with PHP 8.4 headers only: `config.w32` and `tools/analysis/msvc-analyze.ps1` add it. clang-cl takes `max_align_t` from its own `stddef.h` and must not get the define. No TU needs `/std:c17`.

**Load-check rule.** Every build of the extension ends with a load check; a build that does not load has failed.

1. Windows, before loading: read the linker version of the produced DLL and of the PHP core DLL (`dumpbin /headers`). An extension linker newer than the core's is a hard failure with a clear message.
2. Windows: `php.exe -n -d extension=<absolute DLL path> -r "exit(extension_loaded('numpower') ? 0 : 3);"`. It fails when the exit code is not 0 or the output contains `Can't load module`, `Unable to load` or `Warning`. For an ASan build, the MSVC ASan runtime directory is put on `PATH` first: the DLL imports `clang_rt.asan_dynamic-x86_64.dll`, and without it the load fails with a module-not-found error.
3. Linux and macOS: `php -n -d extension=<build dir>/modules/numpower.so -r 'exit(extension_loaded("numpower") ? 0 : 3);'`. It fails on a non-zero exit code or any warning output.

The local scripts (`tools/ci/build-ext-windows.ps1`, `tools/ci/build-ext.sh`) and CI use the same check.

**Running PHP for tests.** opcache is a `zend_extension` on 8.4 (loaded with `-d zend_extension=opcache`, the PHP build's own `ext` directory as `extension_dir`; Homebrew keeps it in the extension directory compiled into PHP and points `php-config` at its pecl directory, so `run-phpt.sh`, `tools/ci/jit_unavailable.php` and the spike probe load it by its path there when the extension directory they are given does not hold it); 8.5 and later have it built in, and it is never loaded there. Any JIT run of the repository's runners asserts first that the JIT is really on (`tools/ci/jit_assert.php`); when that assertion fails, `run-phpt.sh` and `run-phpt-windows.ps1` run it once more with `opcache.log_verbosity_level=4` (for that check only, never for the suite), because opcache logs why it turned the JIT off at a level that is hidden by default; ad-hoc JIT runs need `-d opcache.file_update_protection=0`, or a freshly written script runs uncached and without the JIT. phpdbg never runs the JIT (with `opcache.jit=function` under `phpdbg -qrr`, `opcache_get_status()` reports the JIT off), so a phpdbg result describes the interpreter whatever JIT setting it was started with.

`tools/ci/run-phpt-windows.ps1` prepares each run itself:

- with `-Asan` it puts the MSVC ASan runtime directory on `PATH` before the first `php.exe` call, taken from, in this order: `NP_ASAN_RUNTIME_DIR`; the directory of `php.exe`; the `toolset_version` of the `build-info.json` next to `php.exe`, looked up in every Visual Studio instance; the highest MSVC version installed in any instance; then the `PATH` entries and `VCToolsInstallDir`. It prints the directory and what chose it, and stops with a message when none holds the runtime. A runtime older than the toolset that built PHP may not start it (the 8.6 ASan `php.exe`, built with 14.50, fails with the 14.41 runtime; the 8.5 one starts with either);
- it gives every run its own `opcache.cache_id` (process id, a counter and the start time), so concurrent runs on one machine never attach to the same opcache shared-memory segment; a value given through `-ExtraIni` wins;
- with opcache on and the JIT on (tracing or function) it runs the suite with one worker (`run-tests -j1`); `-Jobs N` replaces that choice and the other runs keep the default of `run-tests.php`. On Windows the opcache segment is a named file mapping that exists only while some process uses it, and the process that creates it fills in its globals and JIT state after other processes can already attach: a test process that attaches in between reads an incomplete segment and dies with an access violation and no output. This is a defect of PHP itself (reproduced with stock PHP and no extension: a few processes in a thousand under CPU load, none on an idle machine), and the test processes of one run start and end all the time. With one process at a time the segment is created, filled and released before the next process starts. The php-windows-builder rows with opcache on get the same rule through the action's `test-workers` input (see [CI matrix](#ci-matrix)). The race can in principle also hit a run with opcache on and the JIT off; no CI row runs that combination;
- `-WithExt <name>`, the twin of `run-phpt.sh --with-ext`, makes a shared extension (`gmp`, `bcmath`) available to the tests: nothing when the PHP has it built in, loaded from the extension directory otherwise, and the run fails when neither works, so a missing extension cannot turn its tests into silent skips.

**LLVM pin.** LLVM 23.1.7 is the Clang for all NumPower work, locally and in CI, on Windows and Linux: clang-cl builds, the GNU-driver clang presets, clang-tidy, the Clang Static Analyzer, CodeChecker and libFuzzer. The `clang-dev` and `clangcl-dev` presets (and `macos-asan`) need a Clang whose `guarded_by` struct-member probe passes (`ND_HAVE_TSA_C_MEMBERS` is 1; measured: 23.1.7 passes, 21.1.6 fails, 22 not measured), because they set `ND_EXPECT_TSA_C_MEMBERS=ON` and stop at configure otherwise; with an older Clang, configure them with `-DND_EXPECT_TSA_C_MEMBERS=OFF`. The other clang presets (`clang-hardened`, `clang-asan-ubsan`, `clang-strict-sizes`, `clang-msan`, `clang-fuzz`, `analysis`, `clangcl-ubsan`, `clangcl-fuzz`) do not set it: on such a Clang they configure and build with `ND_GUARDED_BY` compiled out. LLVM 18 is used only by the benchmark harness in `benchmarks/c`. Apple clang is outside that pin: its version numbers differ from LLVM's, and Apple clang 17 (Xcode 16.4, the compiler of the `macos-15` runners) is of the LLVM 19 era, so it lacks what Clang 21 brought (`-Wjump-misses-init`) and fails on `guarded_by` on a C struct member the same way Clang 21.1.6 does (`test_platform.c` in CI; probe value pending CI; see [static analysis](#static-analysis)). Nothing is gated by `__clang_major__`: a feature that differs between Clang releases is gated by a configure-time probe (`ND_HAVE_ATTR_MALLOC_DEALLOC`, `ND_HAVE_TSA_C_MEMBERS`) or, for Apple clang only, by a CI-provided macro (`ND_APPLE_CLANG_HAS_MALLOC_DEALLOC`).

**Other pins.** GCC 14 (distribution package) and GCC 15 (container image pinned by digest); php-sdk-binary-tools 2.9.0; php-windows-builder at a release tag resolved to its commit SHA; setup-php 2.41.0 (the first release that installs PHP 8.6 as a stable version), by commit SHA; PHP-Parser at the version the vendored `gen_stub.php` requires (5.6.1); utest.h at a recorded commit; `phpstan/phpstan` 2.4.0 and `vimeo/psalm` 6.21.5 (exact composer constraints in `tools/phpstan` and `tools/psalm`); jscpd, actionlint, composer and CodeChecker at exact versions; cppcheck at an exact version; the CodeQL bundle version; Infer 1.3.0; the ClusterFuzzLite base-builder image by digest; every GitHub Action by commit SHA. Upgrades happen in dedicated changes, never as a side effect.

<a id="isa-tiers"></a>
## ISA tiers

NumPower compiles one TU per instruction-set tier, each with its own ISA flags, and selects the tier at module startup. No TU is ever compiled for the build machine's CPU.

| Tier | Required CPU features | Required OS state | GCC / Clang | cl | clang-cl | Directory |
|---|---|---|---|---|---|---|
| x86-64 (baseline) | the x86-64 base ISA (includes SSE2) | — | `-march=x86-64 -mtune=generic` | none | none | `src/kernels/x86_64` |
| x86-64-v2 | SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, CX16, LAHF/SAHF | — | `-march=x86-64-v2` | `/arch:SSE4.2` | `/clang:-march=x86-64-v2` | `src/kernels/x86_64_v2` |
| x86-64-v3 | v2 + AVX, AVX2, BMI1, BMI2, F16C, FMA, LZCNT, MOVBE | YMM state enabled by the OS | `-march=x86-64-v3` | `/arch:AVX2` | `/clang:-march=x86-64-v3` | `src/kernels/x86_64_v3` |
| x86-64-v4 | v3 + AVX-512 F, BW, CD, DQ, VL | ZMM and opmask state enabled by the OS | `-march=x86-64-v4` | `/arch:AVX512` | `/clang:-march=x86-64-v4` | `src/kernels/x86_64_v4` |
| AArch64 | NEON (Advanced SIMD), mandatory in AArch64 | — | target default | target default | target default | `src/kernels/aarch64` |

The x86-64 tiers are the micro-architecture levels of the x86-64 psABI. OS state is read with `XGETBV(0)` only when CPUID reports OSXSAVE: YMM state requires XCR0 bits 1 and 2 (`(xcr0 & 0x6) == 0x6`); ZMM and opmask state additionally require bits 5, 6 and 7 (`(xcr0 & 0xE6) == 0xE6`). CPUID bit positions follow the Intel SDM Vol. 2A tables.

**TU-per-directory layout.**

- Each tier is one TU, `src/kernels/<dir>/nd_kern_<dir>.c`. It includes `../../core/nd_fp.h` first, then `../nd_kern.h`, defines `ND_KERN_SUFFIX` (for example `x86_64_v3`) and includes `../nd_kern_body.h`, which instantiates the shared kernel bodies under that suffix.
- The TU body is wrapped in `#if ND_ARCH_X86_64` (or `#if ND_ARCH_AARCH64`), so other architectures and the analysis amalgamation compile it to nothing.
- One directory per tier gives `config.w32` a per-directory flag variable; the same layout gives CMake one object library per tier (added to `ndcore`) and `config.m4` per-file flags.
- Only kernel TUs carry ISA flags. Every other TU is compiled for the baseline.
- A tier whose flag the compiler rejects (probed) is not compiled, and its `ND_HAVE_ISA_*` macro is 0. The baseline tier of the target architecture is always compiled. The configure step prints a note for each tier it leaves out, and a request for such a tier falls back as [ISA override](#isa-override) says. Every toolset of the supported branches accepts every tier flag (cl 14.41 and 14.50 accept `/arch:SSE4.2`, `/arch:AVX2` and `/arch:AVX512`). PHP 8.3 history: cl 14.29, the toolset of PHP 8.3, does not know `/arch:SSE4.2` (D9002, option ignored), so the 8.3 Windows build had no x86-64-v2 tier; that case is why the flags are probed.
- Each tier TU checks at compile time that its flags are active, so a TU built without them fails:

  | TU | GCC / Clang must define | cl must define |
  |---|---|---|
  | x86-64-v2 | `__SSE4_2__` and `__POPCNT__` | nothing (cl defines no macro for `/arch:SSE4.2`; the flag is checked in the build log) |
  | x86-64-v3 | `__AVX2__`, `__FMA__`, `__BMI2__` | `__AVX2__` |
  | x86-64-v4 | `__AVX512F__`, `__AVX512BW__`, `__AVX512DQ__`, `__AVX512VL__` | `__AVX512F__` |
  | AArch64 | `__ARM_NEON` | `__ARM_NEON` |

**Detection and dispatch.**

- Detection is a pure function of the core (`nd_cpu_detect()`): CPUID and XGETBV on x86-64; on AArch64 the hardware capabilities are read for the record (Linux `getauxval(AT_HWCAP)`, macOS `sysctlbyname("hw.optional.*")`, Windows `IsProcessorFeaturePresent`), and the AArch64 tier is always available because NEON is architectural. `nd_isa_best()` maps the feature set to the best tier. Tests cross-check the x86-64 result with the compiler's `__builtin_cpu_supports("x86-64-v2")`, `"x86-64-v3"` and `"x86-64-v4"` where the compiler provides them (GCC 12+, Clang 16+, not clang-cl).
- The tier enumeration has no zero value, so a zeroed table is invalid. `nd_kernel_table_fill()` is `ND_NODISCARD`: for a tier that was not compiled in (or belongs to the other architecture) it returns false and zeroes the table, so every caller tests the result before it uses the table.
- **Dispatch is filled at MINIT and read-only afterwards.** `nd_kernel_table_fill()` fills a table for a given tier and never reads the CPU. The binding owns the one table, a module-scope `static` in `src/php/module.c`, written only during MINIT (after the override in [ISA override](#isa-override) is resolved) and read through `nd_php_kernels()`. Read-only tables after MINIT make dispatch safe under ZTS without locks.
- **The core holds no mutable global.** The only writable object in `ndcore` is the debug-build thread-token byte, which is thread-local; the hygiene job checks the object files (see [static analysis](#static-analysis)).

**Equal results on every tier.** For every compiled tier the CPU supports, results must be bit-identical (`memcmp`) to the baseline tier. NaN results are compared as a class only: x86 SIMD addition propagates the first operand's NaN payload and compilers may swap commutative operands. A tier the CPU lacks is reported as SKIP, never as a failure, and so is a tier that was not compiled into the build (`not compiled into this build`, a tier whose flag the compiler rejected); such tiers are covered in CI on runners that have them or under emulation.

In P1 each tier carries one kernel slot, `add_f64` (spike (removed when the binding lands)), which proves flags, dispatch and bit identity. The kernel phase replaces the table. Further tiers (AVX-512 extensions such as VNNI, SVE, AArch64 fp16/dotprod/i8mm/bf16 sub-tiers, AMX/SME) are added only where measurements justify them, in the same layout.

<a id="isa-override"></a>
## ISA override

The tier can be forced, for tests and for diagnosing a CPU problem:

- **Sources and precedence.** The environment variable `NUMPOWER_ISA`, if set and non-empty, wins. Otherwise the INI entry `numpower.isa` applies (`INI_SYSTEM`, default `auto`). The binding reads both once, at MINIT. The core never reads the environment.
- **Parsing** (`nd_isa_parse(s, len, &tier, &is_auto)`; the input is not NUL-terminated). Leading and trailing ASCII whitespace is ignored and the comparison is ASCII case-insensitive. Accepted names: `auto` (or the empty string), `baseline`, `x86-64`, `x86-64-v2`, `x86-64-v3`, `x86-64-v4`, `aarch64`. `baseline` means the baseline tier of the running architecture (`x86-64` or `aarch64`). A name of the other architecture is invalid.
- **Invalid value:** a startup warning (`E_CORE_WARNING`) names the rejected value, and selection continues as `auto`. The message shows at most 60 characters of the value, non-printable bytes as `?`, and `...` when it was cut.
- **Length on Windows:** the binding reads `NUMPOWER_ISA` through the Win32 API into a 64-byte buffer (the C runtime marks `getenv()` deprecated, and the warning level is never lowered). A longer value is never parsed: it is reported as an invalid value, and the source stays `env`. Elsewhere `getenv()` has no limit, so a long value that is valid after trimming whitespace is accepted there.
- **Above the CPU:** a request for a tier the CPU or OS does not support is capped to the best supported tier, with a startup warning that names the requested and the used tier. A forced tier never executes an illegal instruction.
- **Not compiled in:** if the selected tier was not built (its compiler flags were rejected, so its kernel table cannot be filled), the binding uses the best compiled-in tier below it, with a startup warning that names both. Module startup never fails for this reason.
- **Reporting:** the module information table (MINFO) shows the tier used, the tier requested, the source of the request (`env`, `ini` or `auto`) and the compiled tiers; the spike function `NumPower\Spike\engineInfo()` reports the same values and whether the request was capped (by the CPU, or lowered because the tier is not compiled in). The source is `env` whenever `NUMPOWER_ISA` is set and not empty (even to `auto` or to an invalid value), otherwise `ini` when `numpower.isa` is neither empty nor `auto` (an invalid value included), otherwise `auto`; the requested tier is `auto` for an `auto` request and for an invalid value. If no tier could be filled at all, which a correct build cannot reach because the baseline is always compiled, the tier used is reported as `none` with one startup warning.
- **Uses:** CI forces each tier (under an emulator for tiers the runner lacks); Valgrind runs force `x86-64-v3` (or `aarch64`), because Valgrind does not support AVX-512 or SVE.
- The parser is a fuzz target (see [fuzzing](#fuzzing)).

<a id="fp-policy"></a>
## Floating-point policy

Results must not depend on the compiler, the ISA tier or the build options. NumPower therefore forbids implicit fused multiply-add contraction and every value-changing floating-point optimisation.

- **GCC and Clang:** `-ffp-contract=off` on every TU (core, kernels, binding, spike, tests, fuzz harnesses).
- **MSVC (cl):** `/fp:precise` on every TU.
- **clang-cl:** `/fp:precise /clang:-ffp-contract=off` on every TU (`/fp:precise` alone leaves clang at `-ffp-contract=on`), plus `-Wno-overriding-option` (see [warnings](#warnings)).
- **Never:** `-ffast-math`, `-Ofast`, `-funsafe-math-optimizations`, `-ffp-contract=fast`, `-ffp-contract=on`, `/fp:fast`, `/fp:contract`.
- **`src/core/nd_fp.h`**, included first by every core and kernel TU:
  - `#error` when `__FAST_MATH__` is defined (fast-math);
  - `#error` when `_M_FP_FAST` or `_M_FP_CONTRACT` is defined (`/fp:fast` defines both, `/fp:contract` defines `_M_FP_CONTRACT`);
  - a static assertion that `FLT_EVAL_METHOD == 0` (no excess precision; MSVC reports -1 under `/fp:fast`);
  - `#pragma STDC FP_CONTRACT OFF` on Clang (including clang-cl), `#pragma fp_contract(off)` on cl, no pragma on GCC (which warns on the standard pragma and relies on the flag).
- Flush-to-zero and denormals-are-zero are never enabled by default. The platform layer exposes the control register (`nd_fpcsr_get`/`nd_fpcsr_set`: MXCSR on x86-64, FPCR on AArch64) so later phases can apply an explicit, scoped policy.
- **Checks:** the negative test `neg_fastmath` (see [build options](#build-options)); `tools/ci/check_fp_flags.php` checks every TU under `src/` in compile databases and in phpize and nmake build logs (see [provenance checks](#provenance-checks)).

<a id="warnings"></a>
## Warnings

**Core warning set** (`src/core`, `src/kernels`, tests, fuzz harnesses):

| Compiler | Flags |
|---|---|
| GCC and Clang | `-std=c11 -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wdouble-promotion -Wshadow -Wundef -Wvla -Wcast-qual -Wstrict-prototypes -Wmissing-prototypes -Wformat=2 -Wimplicit-fallthrough -Wframe-larger-than=16384 -Werror=implicit -Werror=incompatible-pointer-types -Werror=int-conversion -Werror=return-type`, plus `-Werror=jump-misses-init` where accepted (GCC; Clang 21 and newer; probed; Apple clang 17 does not accept it, so the Apple clang rows do not enforce that rule and the GCC, Clang 23 and clang-cl rows do) |
| GCC adds | `-Wlogical-op -Wduplicated-cond -Wnull-dereference` |
| Clang adds | `-Wthread-safety` (it checks `ND_GUARDED_BY` on struct members only where `ND_HAVE_TSA_C_MEMBERS` is 1), `-Wconditional-uninitialized -Wcast-function-type-strict` |
| cl | `/std:c11 /W4 /sdl /Zc:preprocessor /utf-8 /we4013 /we4020 /we4047 /we4090 /we4133 /we4533 /we4700 /we4701 /we4703 /we4995` |
| clang-cl | `/std:c11 /W4 /we4995`, plus the Clang list, spelled through `/clang:` where no cl-style spelling exists |

- `-Werror` / `/WX` are added only by the dev option (see [build options](#build-options)).
- `-ftrivial-auto-var-init=pattern` is added in debug and dev builds where the compiler accepts it (probed; GCC 13 and 14, Clang 23 and clang-cl 23 through `/clang:` accept it), never with MemorySanitizer or under the `valgrind` preset: the fill would hide the reads of uninitialised memory those tools report.
- The diagnostics promoted to errors by `/we...` and `-Werror=...` catch implicit function declarations, argument-count and pointer-type mismatches, use of uninitialised locals, missing returns, and jumps that skip an initialisation (`-Wjump-misses-init`, C4533), which the single-exit cleanup style of the core depends on. cl never raises C4533 in C mode (14.41 and 14.50, even with `/Wall`; open check S12), so on Windows that rule is enforced by clang-cl's `-Werror=jump-misses-init` (accepted by the pinned LLVM with both drivers) and by GCC; `clangcl-dev` runs on every pull request for this reason. `/we4995` turns the raw-allocation ban into an error on cl (see [static analysis](#static-analysis)).
- cl core and kernel TUs also get `/GF` from CMake: it keeps string literals in read-only memory in unoptimised builds too, where cl would otherwise place them in a writable section and `ndcore` would no longer be free of writable objects (the hygiene check of [static analysis](#static-analysis)). A release PHP passes `/GF` to phpize builds through its own `CFLAGS`. For the same reason `src/core/nd_platform.c` defines `_NO_CRT_STDIO_INLINE` and writes its failure line with a single `fputs`, because the inline printf wrappers of the UCRT add a writable option word.
- clang-cl only: the floating-point pair `/fp:precise /clang:-ffp-contract=off` makes the driver report an overridden option (`-Woverriding-option`), an error under `/WX`; the override is the point, so clang-cl gets `-Wno-overriding-option`, in that plain spelling (the `/clang:` spelling reaches only the compiler, not the driver). `/Zc:preprocessor` is given to cl only (clang-cl reports it unused). With the PHP 8.4 phpize scripts, which pass cl-only options (`/Fp`, `/FR`, `/LD`) that `/WX` would turn into "argument unused" errors, clang-cl also gets `-Wno-unused-command-line-argument`. None of these affects a source diagnostic.

**Binding warning set** (`src/php`, including the spike): the core lists minus `-Wpedantic` and minus `/sdl`. These are the only relaxations, each with its reason:

- `-Wpedantic`: the Zend API, whose macros expand inside binding code, is written for the dialects PHP's own build uses, not for ISO-pedantic C.
- `/sdl`: it turns warning C4146 (unary minus applied to an unsigned value), which PHP 8.6's `zend_types.h` triggers, into an error. **`/sdl` is never applied to binding or spike TUs.**
- The clang-tidy profile of `src/php` drops `cppcoreguidelines-init-variables` (the parameter-parsing macros declare uninitialised locals) and any check that fires only inside PHP macros; each dropped check carries a one-line reason in the profile.

**PHP headers are external/system headers** for binding and spike TUs:

- GCC and Clang: `-isystem` for the PHP include root and its `main`, `Zend`, `TSRM` and `ext` subdirectories (probed per directory in `config.m4`). GCC and Clang search a directory given with both `-I` (phpize adds it) and `-isystem` as a system directory. CMake marks the directories `SYSTEM`.
- cl (14.41 and newer): `/external:W0` plus `/external:I <devel include root>`; the root alone covers `main`, `Zend`, `TSRM` and `ext`.
- clang-cl: `/external:W0` plus `/external:I` for the root and, one by one, for `main`, `Zend`, `TSRM` and `ext`. clang-cl turns each `/external:I` into one system directory, and the `/I` directories that phpize passes stay user directories, so the root alone is not enough.
- `src/php/nd_php.h` is the only file that includes PHP headers. On MSVC compilers it wraps them in `#pragma warning(push, 0)` / `pop`. With the supported toolsets this is a second line of defence: the external flags alone already silence the headers (open check S13). PHP 8.3 history: the wrapper was required while 8.3 was supported, because cl 14.29, its toolset, ignores `/external` for C and the 8.3 headers failed `/WX` without it; that is why it is broader than a per-warning pragma. On GCC and Clang it wraps them in `#pragma GCC diagnostic push` / `pop` with `-Wconversion`, `-Wsign-conversion`, `-Wcast-qual` and `-Wundef` ignored, plus `-Wsign-compare` and `-Wconditional-uninitialized` on Clang and `-Wshadow` on GCC. clang-cl needs that list too: `#pragma warning(push, 0)` does not affect its `-W` options. A function-local `-Wsign-conversion` ignore covers `ZEND_HAS_OOM()`, which expands inside NumPower code and warns under ZTS.
- Warnings the PHP headers raise when nothing above is applied (open check S13): cl on 8.6 C4146 (`zend_types.h`), C4244 and C4267; on 8.5 C4127, C4244 and C4267; on 8.4 the same plus C4005 (redefinitions in the devel pack's `config.w32.h`). GCC 14, Clang 23 and clang-cl 23: `-Wsign-conversion` (most of them), `-Wconversion` and its Clang variants (`-Wshorten-64-to-32`, `-Wimplicit-int-conversion`, `-Wfloat-conversion`), `-Wcast-qual`, `-Wundef`, `-Wshadow` (GCC), `-Wsign-compare` and `-Wconditional-uninitialized` (Clang). With the shipped flags and pragmas no compiler reports any of them on any branch.
- If a PHP-header warning survives on some branch or toolset, the external/system flags stay, and `nd_php.h` adds the narrowest pragma for that warning ID with a one-line reason. The MSVC `push, 0` wrapper is the one exception to "narrowest", for the historical reason above. The binding warning level is never lowered and `/WX` is never dropped for the binding.

**Windows define list for binding code compiled outside phpize** (the CMake `nd_php_check` target, `/analyze` over the binding, clang-tidy): the official devel packs define none of the Win32 platform macros in their headers; phpize passes them on the command line. Every compile of a PHP-including TU outside phpize must pass exactly:

```
ZEND_WIN32=1 PHP_WIN32=1 WIN32 _WINDOWS WINDOWS=1 _MBCS _USE_MATH_DEFINES
ENABLE_INTSAFE_SIGNED_FUNCTIONS ZEND_ENABLE_STATIC_TSRMLS_CACHE=1 COMPILE_DL_NUMPOWER ZEND_COMPILE_DL_EXT=1
```

plus `ZEND_DEBUG=0` (release PHP) or `ZEND_DEBUG=1` (debug or ASan PHP), plus `ZTS=1` for thread-safe devel packs, plus `NDEBUG` for a release PHP, plus `max_align_t=double` with cl and the PHP 8.4 headers (see [toolsets](#toolsets)). `ZEND_DEBUG` and `ZTS` are not defined by the devel pack's `config.w32.h`, so they are parameters. `tools/analysis/msvc-analyze.ps1` passes all of them; the CMake `nd_php_check` target does not add `max_align_t=double`, so with cl it is configured against 8.5 or later headers. Outside phpize nothing adds php-src's `/wd4996` and `-Wno-deprecated-declarations`, so the binding must not call CRT functions the C runtime marks deprecated (such as `getenv()` on Windows); clang-cl reports them where cl 14.50 can stay silent, so the clang-cl `nd_php_check` build is the gate for this.

**Why `ENABLE_INTSAFE_SIGNED_FUNCTIONS`, and why clang-cl needs it inside phpize too.** The official devel packs are built with cl, so their `config.w32.h` does not define `PHP_HAVE_BUILTIN_SADDLL_OVERFLOW`. `zend_operators.h` then falls back to `LongLongAdd` from `<intsafe.h>`, which is declared only when `ENABLE_INTSAFE_SIGNED_FUNCTIONS` is defined. php-src's configure script adds that define only when the toolset is cl, not clang-cl. Without it, cl reports C4013 (an error under `/we4013`) and clang-cl reports a call to an undeclared function. Therefore:

- `config.w32` adds `/DENABLE_INTSAFE_SIGNED_FUNCTIONS` to every NumPower TU when the clang toolset is selected, with a one-line comment giving this reason;
- every compile outside phpize passes it with either compiler (list above).

<a id="hardening"></a>
## Hardening

Compiler hardening is a build option, off by default: `--enable-numpower-hardening` (`config.m4`, `config.w32`) or `ND_HARDENING=ON` (CMake), which sets `ND_HARDENED=1`. CI builds and tests both variants; distributors may turn it on. Every flag is probed and added only when the compiler accepts it.

**Linux and macOS (GCC, Clang):**

- `-D_FORTIFY_SOURCE=3`, only with optimisation on and after `-U_FORTIFY_SOURCE`;
- `-fstack-protector-strong`, `-fstack-clash-protection`;
- `-fcf-protection=full` on x86-64, `-mbranch-protection=standard` on AArch64;
- `-ftrivial-auto-var-init=zero` (debug and dev builds use `pattern` regardless of the option; never with MemorySanitizer; hot buffers opt out with `ND_NOINIT`);
- `-fno-delete-null-pointer-checks`, `-fvisibility=hidden`, `-fno-common`;
- `-fstrict-flex-arrays=3` on core TUs only (Zend headers use one-element trailing arrays);
- link flags `-Wl,-z,relro,-z,now,-z,noexecstack` (ELF only), passed as link flags, never in CFLAGS.

**Windows:**

- `/sdl` is always on for core and kernel TUs built with cl, in both variants, because it is part of the core warning set (it also makes deprecated CRT calls errors). It is never on binding or spike TUs (see [warnings](#warnings)).
- Nothing else is added: php-src's own `/guard:cf /Qspectre` and `/GUARD:CF /NXCOMPAT /DYNAMICBASE` come from the PHP build and apply to both variants.

**Never** `-fwrapv` and never `-fno-strict-aliasing`: checked arithmetic helpers and UndefinedBehaviorSanitizer do that job, and these flags would hide the bugs they find.

Independently of this option, later phases keep a few checks on in every build (the view-extent check, refcount saturation and the allocation counters). The cost of each hardening flag is measured and published before the first release, so distributors can choose.

<a id="sanitizer-presets"></a>
## Sanitizer presets

**CMake presets.** Each configure preset has a build preset and a test preset of the same name; the binary directory is `out/<preset>`; the generator is Ninja. The names are a contract with CI.

| Preset | Platform | Compiler | Configuration |
|---|---|---|---|
| `msvc-dev` | Windows | cl | `ND_DEV=ON`, `ND_DEBUG=ON` |
| `msvc-release` | Windows | cl | `ND_DEBUG=OFF`, Release |
| `msvc-hardened` | Windows | cl | `ND_HARDENING=ON` |
| `msvc-asan` | Windows | cl | `ND_SANITIZER=msvc-asan` |
| `msvc-debug-crt` | Windows | cl | `ND_SANITIZER=msvc-debug-crt` |
| `msvc-analyze` | Windows | cl | `/analyze` (see [static analysis](#static-analysis)) |
| `clangcl-dev` | Windows | clang-cl | `ND_DEV=ON`, `ND_DEBUG=ON` |
| `clangcl-ubsan` | Windows | clang-cl | `ND_SANITIZER=clangcl-ubsan` |
| `clangcl-fuzz` | Windows | clang-cl | `ND_FUZZ_ENGINE=libfuzzer` + ASan + UBSan |
| `gcc-dev` | Linux | GCC | `ND_DEV=ON`, `ND_DEBUG=ON` |
| `gcc-release` | Linux | GCC | `ND_DEBUG=OFF`, Release |
| `gcc-hardened` | Linux | GCC | `ND_HARDENING=ON` |
| `gcc-asan-ubsan` | Linux | GCC | `ND_SANITIZER=asan-ubsan` |
| `gcc-analyzer` | Linux | GCC | `ND_ANALYSIS=ON` + `-fanalyzer` |
| `clang-dev` | Linux | Clang | `ND_DEV=ON`, `ND_DEBUG=ON` |
| `clang-hardened` | Linux | Clang | `ND_HARDENING=ON` |
| `clang-asan-ubsan` | Linux | Clang | `ND_SANITIZER=asan-ubsan` |
| `clang-strict-sizes` | Linux | Clang | `ND_SANITIZER=strict-sizes` |
| `clang-msan` | Linux | Clang | `ND_SANITIZER=msan` |
| `valgrind` | Linux | GCC or Clang | `ND_SANITIZER=valgrind` |
| `analysis` | Linux | Clang | `ND_ANALYSIS=ON` + amalgamation |
| `clang-fuzz` | Linux | Clang | `ND_FUZZ_ENGINE=libfuzzer` + ASan + UBSan |
| `appleclang-dev` | macOS | Apple clang | `ND_DEV=ON`, `ND_DEBUG=ON` |
| `macos-asan` | macOS | Homebrew LLVM or Apple clang (Apple clang: configure with `-DND_EXPECT_TSA_C_MEMBERS=OFF`) | `ND_SANITIZER=macos-asan` |

A `clang-tsan` preset arrives with the thread pool. Every test preset fails when no test runs and prints the output of failed tests.

**Sanitizer kinds** (`ND_SANITIZER`):

| Kind | Flags and setup |
|---|---|
| `asan-ubsan` (Clang) | `-fsanitize=address,undefined,function -fno-sanitize-recover=all -fno-omit-frame-pointer`; tests run with `ASAN_OPTIONS=detect_leaks=1:detect_stack_use_after_return=1:allocator_may_return_null=1:abort_on_error=1` and `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` |
| `asan-ubsan` (GCC) | the same without `function`, plus `-fsanitize=float-cast-overflow` (not part of GCC's `undefined` group) |
| `strict-sizes` (Clang) | `asan-ubsan` plus `-fsanitize=implicit-conversion,unsigned-integer-overflow,local-bounds` on `ndcore`, but not on kernel TUs (kernels wrap integers by design) |
| `msan` | `-fsanitize=memory -fsanitize-memory-track-origins -fno-omit-frame-pointer`; no automatic variable initialisation (it would hide what MemorySanitizer looks for); possible because the core depends only on libc |
| `macos-asan` | `-fsanitize=address,undefined`; with Homebrew LLVM (`ND_MACOS_LLVM` set) LeakSanitizer is available; with Apple clang (configure with `-DND_EXPECT_TSA_C_MEMBERS=OFF`), tests run under `leaks --atExit --` instead. Which one works is open check S14 |
| `msvc-asan` | `/fsanitize=address /Zi`; links with `/INCREMENTAL:NO /DEBUG`; tests run with the MSVC ASan runtime directory (next to `cl.exe`) on `PATH` and `ASAN_OPTIONS=allocator_may_return_null=1`. `/fsanitize-address-use-after-return` is off by default and added only with `ND_MSVC_ASAN_UAR=ON` (then with `detect_stack_use_after_return=1`): with cl 14.41 and 14.50 it makes the instrumented code of a local array initialised from a string literal (`const char name[] = "..."`) pass a wrong address to `__asan_memcpy`, which ASan reports as a stack-buffer-underflow, and utest.h registers every test that way, so no test would start. Turn it on for a toolset that has the fix |
| `msvc-debug-crt` | `/RTC1 /MDd`; the test main enables the CRT debug heap (`_CRTDBG_ALLOC_MEM_DF \| _CRTDBG_LEAK_CHECK_DF \| _CRTDBG_CHECK_ALWAYS_DF`, reports to stderr) when `ND_MSVC_DEBUG_CRT` is 1, and a reported leak fails the test. `/RTC1` cannot be combined with ASan, hence a separate preset |
| `clangcl-ubsan` | `-fsanitize=undefined,implicit-conversion -fno-sanitize-recover=all` through clang-cl, with the UBSan runtime of the pinned LLVM on the link line (CMake links through the linker directly); catches truncations specific to the LLP64 data model |
| `valgrind` | `ND_VALGRIND=1`; every test runs under `valgrind --leak-check=full --error-exitcode=1` (directly, not through ctest's nested memory-check mode); tests run with `NUMPOWER_ISA=x86-64-v3` (`aarch64` on AArch64); no automatic-variable fill |

**Extension builds under sanitizers.** The extension is built with the same sanitizer flags as the PHP it loads into: on Linux and macOS through `tools/ci/build-ext.sh --cflags/--ldflags`; on Windows through `--enable-numpower-asan` (and `--enable-numpower-zend-debug` against a source-built ASan PHP, which exists for PHP 8.5 and later, see [toolsets](#toolsets)). An MSVC-ASan extension DLL also runs inside an official release `php.exe` when the ASan runtime directory is on `PATH` (open check S14). How debug and ASan PHP runs are performed and judged is specified in `docs/spec/binding.md#leak-checks`.

<a id="static-analysis"></a>
## Static analysis

**Annotation mapping (`src/core/nd_annot.h`).** One set of macros maps NumPower's ownership annotations onto each toolchain, so every analyser sees the allocator and deallocator pairs. Macros go before the declaration; every attribute is guarded with `ND_HAS_ATTRIBUTE`.

| Macro | GCC 11+ | Clang (incl. clang-cl, Apple clang) | MSVC |
|---|---|---|---|
| `ND_ALLOCATES(dealloc, n)` | `__attribute__((malloc(dealloc, n)))` | `ownership_returns(KIND)`, plus `malloc(dealloc, n)` only when `ND_HAVE_ATTR_MALLOC_DEALLOC` (Apple clang: `ND_APPLE_CLANG_HAS_MALLOC_DEALLOC`) is 1 | `_Ret_maybenull_ __drv_allocatesMem(Mem)` |
| `ND_DEALLOCATES(n)` | empty | `ownership_takes(KIND, n)` | empty |
| `ND_FREED` (parameter) | empty | empty | `_Frees_ptr_opt_` |
| `ND_RETAIN` | `returns_nonnull` | `returns_nonnull` | `_Ret_notnull_` |
| `ND_RAW_ALLOC(n)` (byte allocators only) | `malloc, alloc_size(n)` | same | `__declspec(restrict)` |
| `ND_NODISCARD` | `warn_unused_result` | same | `_Check_return_` |
| `ND_IGNORE(x)` | `((void)!(x))` | same | same |
| `ND_CAPABILITY(x)`, `ND_GUARDED_BY(x)`, `ND_ACQUIRE(...)`, `ND_RELEASE(...)` | empty | thread-safety attributes; `ND_GUARDED_BY(x)` is active only when `ND_HAVE_TSA_C_MEMBERS` is 1, otherwise empty | empty |
| `ND_IN`, `ND_OUT`, `ND_INOUT` | empty | empty | `_In_`, `_Out_`, `_Inout_` |
| `ND_COUNTED_BY(f)` | `counted_by(f)` where available | same | empty |
| `ND_NOINIT` | `uninitialized` where available | same | empty |

Rules:

- `KIND` is `nd_mem` on Clang 20 and newer that is not Apple clang, otherwise `malloc`: Clang 18 reports leaks and double frees only for the kind `malloc`, while newer Clang reports them for a custom kind.
- `malloc(dealloc, n)` is used on Clang only when a `-Werror` build probe accepts it: Clang 18 rejects it and Clang 23 ignores it with `-Wignored-attributes`, so the probe gives 0 on both; GCC 11+ gives 1.
- `ND_GUARDED_BY(x)` on a C struct member is used only when a `-Werror -Wthread-safety` build probe shows that the compiler resolves the member name against the object it is reached through (`ND_HAVE_TSA_C_MEMBERS`). Clang 23.1.7 gives 1. Clang 21.1.6 reads the name as a free-standing capability and rejects correct code with `requires holding mutex 'lock'`, so the probe gives 0 and the guard compiles to nothing there. Apple clang 17 fails the same way (`test_platform.c` in CI; probe value pending CI). Where the guard is off, `ND_CAPABILITY`, `ND_ACQUIRE` and `ND_RELEASE` stay active, so lock and unlock pairing is still checked. The `clang-dev`, `clangcl-dev` and `macos-asan` presets set `ND_EXPECT_TSA_C_MEMBERS=ON`, which fails the configure when the probe gives 0 there.
- Plain `malloc` is never put on struct constructors (it promises the result holds no pointers to live objects) or on inline functions. `nonnull` is never put on definitions (GCC may delete defensive NULL checks). The reserved identifiers `_Owned` and `_Borrowed` are never used.
- Under `_PREFAST_` the header includes `<sal.h>` and `<specstrings.h>` (and `<driverspecs.h>` when needed) and declares `_Analysis_mode_(_Analysis_local_leak_checks_)` exactly once; without it, MSVC's leak warning C6014 only checks kernel-mode code.
- The Clang analyzers run with `unix.DynamicMemoryModeling:Optimistic=true`.

**Header structure and the raw-allocation ban.** `nd_annot.h` and `nd_sanitize.h` are parts of `src/core/nd_common.h`: `nd_common.h` defines its detection macros (`ND_CC_*`, `ND_ARCH_*`, `ND_OS_*`, all 0/1), defines `ND_COMMON_DETECTED`, includes both, and only then bans raw allocation. Including either part directly is an error. The ban applies unless the including file defines `ND_ALLOW_RAW_ALLOC` to 1 first:

- GCC, Clang and clang-cl: `#pragma GCC poison` on `malloc calloc realloc free aligned_alloc posix_memalign alloca`, on Windows also on `_aligned_malloc` and `_alloca`. clang-cl takes this branch: it honours the poison pragma, while `#pragma deprecated` is an unknown pragma to it (an error under `/WX`). Library headers that use the names in inline code (`mm_malloc.h`, and `malloc.h` on Windows) are read before the pragma, and the names' function-like macro versions are undefined first;
- cl: `#pragma deprecated` on `malloc, calloc, realloc, free, _aligned_malloc, _alloca`, which `/we4995` turns into an error;
- `ND_ALLOW_RAW_ALLOC` is allowed only in `src/core/nd_platform.c` (and, from the storage phase, `src/core/nd_mem.c`), in test sources and in fuzz harness sources.

`ND_ASSERT(c)` is `((c) ? (void)0 : abort())` under `ND_ANALYSIS`, a call to `nd_assert_fail(__FILE__, __LINE__, #c)` under `ND_DEBUG`, and nothing otherwise; `nd_assert_fail` and `nd_panic` write one line to stderr and abort.

**`ND_ANALYSIS=1` build and amalgamation.** Analysis jobs build with `ND_ANALYSIS=1`: assertions become plain `abort()` paths the analysers understand, and (from the storage phase) the core allocators call `malloc`/`free` directly, because allocators reached through function pointers are invisible to analysers. `tools/analysis/nd_core_all.c` includes every `src/core/*.c` and every kernel TU, so the analysers see paths that cross files; CMake builds it as the object library `nd_core_all` with the core warning set when `ND_ANALYSIS` is on.

**Analysers and their gates.** Every gate means zero findings. Every suppression carries a reason and an issue reference. Analysers run on library code: compiler-driven analysers get their switches through `ND_EXTRA_C_FLAGS`, which never reaches `TEST` targets (see [build options](#build-options)), and the database-driven ones leave the C tests and the negative compile tests out.

| Analyser | Configuration | Gate |
|---|---|---|
| Compiler warnings | [warnings](#warnings), with `-Werror` / `/WX` in CI and the dev presets | blocking |
| clang-tidy (pinned LLVM) | root `.clang-tidy`: `-*,bugprone-*,cert-*,clang-analyzer-*,cppcoreguidelines-init-variables,cppcoreguidelines-avoid-non-const-global-variables,misc-no-recursion,readability-non-const-parameter`, all warnings as errors, header filter limited to `src/`; `src/php/.clang-tidy` profile for the binding (see [warnings](#warnings)); binding coverage through `nd_php_check` | blocking, zero diagnostics |
| Clang Static Analyzer | CodeChecker with cross-TU analysis on the `analysis` compile database (with `tools/analysis/codechecker.skip`, which leaves out `tests/`), plus `clang --analyze` on the amalgamation, both with `Optimistic=true` | blocking, empty baseline |
| GCC `-fanalyzer` | GCC 14/15, `ND_ANALYSIS=1`, `-Werror=analyzer-malloc-leak -Werror=analyzer-double-free -Werror=analyzer-use-after-free -Werror=analyzer-mismatching-deallocation -Werror=analyzer-free-of-non-heap`; not run on generated code | blocking for the malloc family |
| MSVC `/analyze` | `/analyze:external- /analyze:log:format:sarif` with `tools/analysis/numpower.ruleset` (C6001, C6011, C6014, C6031, C6262, C6385, C6386, C6387, C6388, C28182 as errors); core through the `msvc-analyze` preset, binding through `tools/analysis/msvc-analyze.ps1` with the Windows define list; flags are passed by hand because phpize disables the analyzer. `/analyze:external-` removes the only noise, one C6386 per PHP-including TU inside the devel pack's `win32/ioutil.h` | blocking on that rule set |
| cppcheck (pinned) | `--library=tools/analysis/numpower.cfg` (allocator pairs, `noreturn` for `nd_panic` and `nd_assert_fail`, `use-retval`, and the defines of a GCC x86-64 Linux configuration, so the no-macro configuration does not hit the `#error` lines of `nd_port.h`), `--check-level=exhaustive --error-exitcode=1 --enable=warning,portability,performance --inline-suppr` on `src/core` and `src/kernels` | blocking |
| CodeQL | the stock use-after-free, double-free and never-freed queries see NumPower's allocators through a data-extension model pack (`tools/analysis/codeql-models`, rows of `allocationFunctionModel` and `deallocationFunctionModel`, passed with `--model-packs`); custom queries (P1 scaffold: raw allocation outside the platform layer and allocator files in `src/core`, `src/kernels`, `src/generated`; later phases add the ownership queries) see them through QL classes (`tools/analysis/codeql/NdAllocation.qll`); `security-and-quality` suite over the product code: CodeQL ignores the `paths` setting for C and C++, so the scope is set by the traced build, which builds only the targets `ndcore` (`src/core`, `src/kernels`) and `nd_php_check` (`src/php`) and leaves out the C tests, the vendored `utest.h` and the fuzz replay driver; each excluded query is listed with its reason in the configuration | blocking for custom queries and the stock suite |
| Infer Pulse 1.3.0 | `--pulse-only` with `ND_ANALYSIS=1`, on the compile database of the `analysis` preset with `tests/` filtered out | nightly, advisory; promotion decided before the first release |
| Hygiene | section-aware check that `ndcore` defines no object in a writable section (ELF `.data*`, `.bss*`, `.tdata`, `.tbss`; Mach-O `__DATA,__data`, `__DATA,__bss`, `__DATA,__common`, thread-local sections; LLVM's arm64 section-start labels `ltmpN` (non-external symbols that `nm -m` lists at the start of every section) mark sections, not objects: they are ignored when a named symbol defines the section, and a writable section that has only such a label is reported as `<no symbol>`, as on ELF; COFF data and BSS symbols and `.tls$`), with the thread-token byte as the only allowed entry (sanitizer builds are not hygiene targets: their instrumentation metadata looks like writable globals); no undefined Zend or PHP symbol in `ndcore`; the bans below; FP flags with `--isa` on compile databases (not on macOS) and on phpize and nmake logs; the phpt rules (`check_phpt.php`); arginfo (and later codegen) freshness | blocking |

`tools/analysis/selftest.php` runs every analyser available on the machine on fixtures in `tools/analysis/fixtures/`: a leak, a double free and a use after free must each be reported; the single-owner out-parameter pattern (an initialiser fills a struct that the caller releases) must produce no finding. It then runs each analyser on the core and requires zero findings. An analyser that is not installed is reported as SKIP.

**Bans** (grep, plus the poison pragmas where a compiler supports them; checked by `tools/ci/check_bans.php`; opt-out only with `/* ban-allow: <reason> */` on the same line and reviewer sign-off):

- Core (`src/core`, `src/kernels`, `src/generated`, except the platform and allocator files): calls of `malloc`, `calloc`, `realloc`, `free`, `aligned_alloc`, `posix_memalign`, `_aligned_malloc`, `alloca`, `_alloca`, `emalloc`, `efree`, `pemalloc`, and any include of a Zend or PHP header.
- Binding (`src/php`): `zend_try`; persistent `pemalloc`; `GC_REFCOUNT(` inside a `free_obj` handler; brace-initialised handler tables; `ZVAL_COPY(result, op1)` not guarded by `if (result != op1)`; `ZEND_ASSERT(` (it compiles out on release PHP; use `ND_ASSERT`); `GC_ADDREF` on a `zend_array *`; `zend_error(` with `E_WARNING`, `E_NOTICE` or `E_DEPRECATED` in the middle of a handler.
- Engine internals (`EX(`, `EX_VAR(`, `EG(current_execute_data)`, `->opline`, `zend_get_user_opcode_handler`, `ZEND_USER_CODE(`): only in `src/php/php_elide.c` and, during P1, in `src/php/spike/`.
- phpt: `report_memleaks=0`, `--XLEAK--`, any lowering of `error_reporting`.
- Excluded from the ban scan: analyser fixtures (deliberately buggy input); test and fuzz sources for the raw-allocation ban; `src/php/spike/` for the engine-internals ban during P1.

<a id="fuzzing"></a>
## Fuzzing

**Byte consumer (`tests/fuzz/fdp.h`).** Static inline C11 helpers over `typedef struct nd_fdp { const uint8_t *p; size_t n; } nd_fdp;`: `nd_fdp_u8`, `nd_fdp_u32` (little-endian; 0 when the input is exhausted), `nd_fdp_bool`, `nd_fdp_bytes(nd_fdp *, size_t want, size_t *got)` (returns a borrowed pointer) and `nd_fdp_remaining`.

**Targets.** Each target is `int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)` in `tests/fuzz/fuzz_<name>.c`, compiled with `FUZZING_BUILD_MODE_UNSAFE_FOR_PRODUCTION` defined. Violations abort.

- P1 has one target, `fuzz_isa_parse`, because the ISA override parser takes untrusted, non-NUL-terminated input from the environment or an INI file. The first byte selects a synthetic CPU feature set; the rest goes to `nd_isa_parse`. It asserts: a successful parse yields a valid tier or `auto`; `nd_isa_parse(nd_isa_name(t), ...)` gives `t` back; `nd_isa_resolve` never exceeds the synthetic best tier; nothing is read past the given length.
- Later phases add a target for every new parser or untrusted entry point (subscript strings, indices, deserialisation, external buffers, reshape, iteration, casts, ufuncs, formatting, and a program-level target).

**Replay.** `tests/fuzz/replay_main.c` takes file paths, or `@<response file>` with one path per line (Windows limits a command line to 32,767 characters). It reads each input into a heap buffer of exactly its size (so AddressSanitizer catches over-reads), calls the target, frees the buffer and prints `replayed N inputs`. For every target, every preset builds `<target>_replay` (replay main + target + `ndcore`), so the corpus and the regressions run under GCC, Clang and MSVC, including compilers without libFuzzer. The response file is written at configure time from `tests/fuzz/corpus/<target>/` and `tests/fuzz/regressions/<target>/`; the ctest is `fuzz-replay-<target>` with label `fuzz-replay`. Every fixed crash adds its reproducer to `tests/fuzz/regressions/<target>/`.

**Fuzzing builds.** `ND_FUZZ_ENGINE=libfuzzer` builds `<target>_fuzz` with `-fsanitize=fuzzer`, plus ASan and UBSan (presets `clang-fuzz`, `clangcl-fuzz`), and compiles `ndcore` with `-fsanitize=fuzzer-no-link` so that libFuzzer gets coverage feedback from the code under test. clang-cl takes the same `-fsanitize=fuzzer` spelling (it rejects `/fsanitize=fuzzer`), and because CMake links through lld-link, the libFuzzer archive of the pinned LLVM (`clang_rt.fuzzer-x86_64.lib`) goes on the link line by hand with `/wholearchive:`. A libfuzzer build with GCC stops at configure. `ND_FUZZ_ENGINE=oss-fuzz` links `$LIB_FUZZING_ENGINE` for ClusterFuzzLite (in the base image it is the flag `-fsanitize=fuzzer`, split into arguments) and stops at configure when the variable is not set. Configure also stops when a target has neither corpus nor regression inputs. New inputs found locally go to a copy of the corpus, never directly into the repository.

**ClusterFuzzLite.** `.clusterfuzzlite/project.yaml` declares `language: c`. The `Dockerfile` starts from the OSS-Fuzz base-builder image pinned by digest, installs CMake and Ninja, and copies the repository and `build.sh` (`.dockerignore` is an allowlist: only `CMakeLists.txt`, `cmake/`, `src/core/`, `src/kernels/`, `tests/c/`, `tests/fuzz/` and `.clusterfuzzlite/build.sh` enter the build context, so local-only files of a developer checkout can never end up in an image; a new directory that the root CMake project needs must be added to it). `build.sh` configures with `ND_FUZZ_ENGINE=oss-fuzz` and the compiler and flags the image provides, copies each `<target>_fuzz` to `$OUT/<target>` and zips the seed corpus as `$OUT/<target>_seed_corpus.zip`. Modes:

| Mode | When | Setup |
|---|---|---|
| `code-change` | every pull request | 600 s, AddressSanitizer |
| `batch` | nightly | AddressSanitizer, UndefinedBehaviorSanitizer and MemorySanitizer (the core depends only on libc) |
| `prune`, `coverage` | weekly | corpus pruning and coverage report |

Run locally with Docker Desktop, the MemorySanitizer fuzzer needs `--security-opt seccomp=unconfined`: the default seccomp profile blocks a system call MSan makes. That is a setting of the local container, not of the build. AFL++ with CMPLOG (nightly) and OSS-Fuzz (once eligible) are added later.

<a id="stub-pipeline"></a>
## Stub pipeline

**The stub is the source of truth** for the PHP API: `stubs/numpower.stub.php`, with `@generate-class-entries` and `@generate-legacy-arginfo 80400` (the lowest supported PHP; gen_stub then emits only the 8.4 form, with no `PHP_VERSION_ID` branches, and writes no legacy file), PHPDoc written from scratch. The arginfo header `src/php/numpower_arginfo.h` is generated from it and never edited by hand. The arginfo lives in `src/php` with a file stem different from the stub's, so phpize's built-in rule for `*_arginfo.h` next to a `*.stub.php` never fires.

**Vendored generator.** `tools/third_party/php-src/gen_stub.php` and the php-src `LICENSE` are vendored byte-identical from tag `php-8.6.0` (commit `8aaada3f9605d81a38b8240f93c7389dfbc77ef9`, BSD-3-Clause), registered in `third_party/MANIFEST.json`, annotated in `REUSE.toml` and listed in `NOTICE`. Vendored directories are marked `-text` in `.gitattributes`, so line-ending conversion never changes their bytes.

**Pre-seeded PHP-Parser.** gen_stub loads PHP-Parser from a directory next to itself and downloads it only when that directory is missing. NumPower pins the version gen_stub requires (5.6.1) as a composer dev dependency and mirrors `vendor/nikic/php-parser` into the ignored directory `tools/third_party/php-src/PHP-Parser-<version>/`, so gen_stub never downloads.

**Offline arginfo (`tools/stub/gen_arginfo.php [--check] [--stub <path>] [--out <path>]`).**

1. Verify that composer installed the pinned PHP-Parser version.
2. Mirror it as above, assert that `PHP-Parser-<version>/lib/PhpParser/Parser.php` exists, and record a tree hash of the directory (sorted relative paths and file hashes).
3. Copy the stub into a fresh temporary directory and run gen_stub on it as a child process with `http_proxy`, `https_proxy`, `HTTP_PROXY` and `HTTPS_PROXY` set to `http://127.0.0.1:9`, so any download attempt fails.
4. Fail if gen_stub exits non-zero, if the parser tree hash changed, or if a `v<version>.tar.gz` appeared next to `gen_stub.php`. A lock file's absence proves nothing (gen_stub always deletes it).
5. Write the generated arginfo to the output path, or with `--check` byte-compare it and exit 1 on any difference. If gen_stub also writes a legacy arginfo file, the pipeline fails.

CI runs `--check` on Linux with PHP 8.4 and 8.6 inside a network namespace that has no network, on Windows with PHP 8.6 (proxy variables only), and inside a `--network none` container.

**Reserved names.** PHP keywords and reserved words cannot be used for the names NumPower declares: some make the stub fail to parse (a function named `var`), some are rejected by the parser as class names (`mixed`), and soft-reserved words (`resource`) parse but are reserved by PHP. An extension therefore cannot offer functions named `array`, `empty` or `var`, and NumPower names those operations differently (`np\asarray()` or `new NDArray()`, `np\uninitialized()`, `np\variance()`). `tools/stub/check_reserved.php <stubs...> [--self-test]` parses the stub with PHP-Parser (a parse error fails) and rejects any function, class, interface, trait, enum or namespaced constant whose last name segment, compared case-insensitively, is in its own keyword and reserved-word list (written from the PHP manual's keyword and reserved-word lists; it includes at least `array`, `empty`, `var`, `list`, `print`, `echo`, `isset`, `unset`, `eval`, `exit`, `die`, `include`, `require`, `fn`, `match`, `readonly`, `enum`, `int`, `float`, `bool`, `string`, `true`, `false`, `null`, `void`, `iterable`, `object`, `mixed`, `never`, `resource`, `numeric`, `parent`, `self`, `static`). Its self-test fixtures in `tests/tools/reserved/` cover a valid stub, a reserved function name (parse error), a reserved class name rejected by the parser, and a soft-reserved class name that parses but is rejected by the list.

<a id="ci-matrix"></a>
## CI matrix

CI runs on GitHub-hosted runners only. Supported targets: PHP 8.4 (8.4.28 and later), 8.5 (8.5.13 and later) and 8.6, NTS and ZTS, on Linux x86-64 and arm64, macOS arm64 and Windows x64 (the version floor is specified in `docs/spec/binding.md#version-gates`); PHP master runs with failures allowed. PHP 8.3 is not supported and has no build or test row; only the nightly refusal check loads a module into it.

**Rules for every workflow.**

- `permissions: contents: read` at the top; a job gets more only where it needs it (CodeQL uploads, the nightly failure issue).
- One concurrency group per workflow and ref, cancelling superseded runs; `fail-fast: false`; a timeout on every job.
- Every action is pinned to a full 40-hex commit SHA with a `# vX.Y.Z` comment. Known gap, noted in the workflow: php-windows-builder checks out code internally with an unpinned action.
- Runner labels: `ubuntu-24.04`, `ubuntu-24.04-arm`, `macos-15` (arm64), `windows-2022` (PHP 8.4 and 8.5, whose official builds use its VS 2022 toolset), and `windows-2025`, the Visual Studio 2026 image, for PHP 8.6 and later and for the core presets. The `windows-2025-vs2026` label is retired and never used.
- Every row that installs PHP 8.4 or 8.5 resolves to 8.4.28 or 8.5.13 or later; a row that loads the extension into an older 8.4 or 8.5 patch release, or into PHP 8.3, is a refusal check (the module must not start, or for 8.3 must not load).
- phpt rows load the extensions that the delegation tests need instead of letting those tests skip: `run-phpt.sh --with-ext gmp --with-ext bcmath` on Linux and macOS, `run-phpt-windows.ps1 -WithExt gmp` on Windows (bcmath is built into the official Windows builds), and `-d extension_dir=php-bin\ext -d extension=gmp` in the runner arguments of php-windows-builder. The action starts the test PHP with `-n`, so without an `extension_dir` the official build looks for `gmp` in its compiled-in `C:\php\ext`, where nothing is installed, and every test would print a startup warning; `php-bin\ext` is the ext directory of the build that the action unpacks, found relative to the build directory, which is the working directory of every test process (a layout change of the action shows up as that startup warning, so it fails loudly).
- **macOS with ZTS has no JIT rows.** PHP 8.4 and 8.5 build opcache without a JIT for Apple Silicon with ZTS (`ext/opcache/config.m4`), so `opcache_get_status()` has no `jit` member there. PHP 8.6 builds one that uses `MAP_JIT` and needs `pthread_jit_write_protect_np()` support; the macOS arm64 runners of GitHub are virtual machines (the kernel string ends in `VMAPPLE`) and are expected not to provide it, and then opcache turns the JIT off at startup (`jit.enabled` false, a buffer of 0 bytes) and logs the reason only at the warning level, which the default `opcache.log_verbosity_level` of 1 hides. The `ext-macos` ZTS rows therefore run the suite with opcache on and the JIT off, and `tools/ci/jit_unavailable.php` asserts that the JIT really is unavailable for that reason (it fails when the JIT works, so a runner or PHP change is noticed and the tracing and function rows can come back). The `spike-probe-unix` macOS ZTS rows do the same and run the probe with `--jit-unavailable`, which does not count the missing function and tracing modes as failures. JIT tracing and function stay on the NTS macOS rows; the ZTS JIT is tested on the Linux and Windows rows.
- Workflows call only the committed command contract: `cmake --preset`, `cmake --build --preset`, `ctest --preset`; `tools/ci/build-ext.sh` and `tools/ci/run-phpt.sh` (Linux, macOS); `tools/ci/build-ext-windows.ps1` and `tools/ci/run-phpt-windows.ps1` (Windows, with official PHP and devel packs fetched by branch through `tools/dev/fetch-php-windows.ps1`); `tools/ci/build-php.sh` and `tools/ci/build-php-windows.ps1` (PHP from source, cached by version, thread safety, variant, platform and script hash); `tools/ci/*.php` and `tools/stub/*.php`. Windows CMake steps run in PowerShell: under Git Bash, Git for Windows' `link.exe` would shadow the MSVC linker.
- PHP from source with sanitizers: Linux ASan+UBSan builds made with Clang add a UBSan ignore list for PHP's own JIT sources (`ext/opcache/jit/`); ASan still covers those files, and the extension keeps full UBSan. PHP 8.3 history: the list was added because the 8.3 JIT makes a member access through a null `zend_op` pointer that UBSan reports (an upstream defect). It stays on every branch (8.4.28, 8.5.13 and 8.6.0 pass with or without it): those sources are PHP code this project neither owns nor tests, and one rule for all branches is easier to audit. Windows ASan PHP is built for 8.5 and later only (see [toolsets](#toolsets)).
- Every phpt suite run of `run-phpt.sh` and `run-phpt-windows.ps1` asserts the JIT state first and fails on a non-zero runner exit, on any `memory leaks detected` or `LEAKED` line, on a borked test, or when zero tests ran. The php-windows-builder rows run the action's own runner instead: it asserts nothing about the JIT and fails on a non-zero runner exit only (its tracing rows load opcache with `opcache.jit=tracing`, and a JIT that did not start would not be noticed there).

**Workflows and jobs.**

| Workflow | Job | What it runs |
|---|---|---|
| `build.yml` | `ext-linux` | x86-64 and arm64 × PHP 8.4–8.6 × NTS/ZTS × GCC 14 / Clang (pinned LLVM): build, load check, phpt with JIT off, tracing and function; one hardened row per OS; PHP master rows allowed to fail |
| | `ext-macos` | `macos-15`, PHP 8.4–8.6 NTS and ZTS (setup-php installs Homebrew's `php@8.4-zts`, `php@8.5-zts` and `php-zts`; their `php-config` can name no php binary, so the workflow falls back to the php next to it), Apple clang, whose version the flavour step prints; NTS rows: phpt with JIT off, tracing and function; ZTS rows: phpt with JIT off, then with opcache on and the JIT off, plus the proof that the JIT is unavailable (see the rule above) |
| | `ext-windows-official` | php-windows-builder: PHP 8.4–8.6 × NTS/TS × JIT off/tracing, `--enable-numpower --enable-numpower-dev`, its own test run with `-d extension_dir=php-bin\ext -d extension=gmp`; the tracing rows (opcache on) run one test worker through the action's `test-workers` input, the JIT-off rows keep its 8. Unlike `run-phpt-windows.ps1`, the action runs no JIT assertion |
| | `ext-windows-clangcl` | PHP 8.6 NTS devel pack with clang-cl (pinned LLVM); phpt with JIT off and tracing |
| | `stub-checks` | reserved-name check and self-test; offline arginfo check (see [stub pipeline](#stub-pipeline)) |
| | `codegen-fresh` | the provenance `generator` check on Linux and Windows with PHP 8.4 and 8.6, and in a `--network none` PHP 8.6 CLI container pinned by digest (it skips until the code generator exists) |
| | `analysers` | PHPStan on `tests/tools/sample.php` with Linux PHP 8.4 and 8.6, Psalm with PHP 8.4 and 8.5 (Psalm 6.21.5 refuses PHP 8.6 at composer install); each tool also runs once without its extension or plugin, and that control run must fail (see `docs/spec/binding.md#analyser-extensions`) |
| `core.yml` | `core-presets` | configure, build and `ctest -L "unit\|negative\|fuzz-replay"` for: `gcc-dev` (GCC 14 and the GCC 15 container), `clang-dev`, `gcc-asan-ubsan`, `clang-asan-ubsan`, `clang-strict-sizes`, `clang-msan`, `valgrind`, `gcc-hardened`, `clang-hardened` (x86-64 Linux); `gcc-dev`, `clang-asan-ubsan` (arm64 Linux); `appleclang-dev`, `macos-asan` (macOS); `msvc-dev`, `msvc-asan`, `msvc-hardened`, `clangcl-dev` (Windows) |
| `provenance.yml` | `provenance` | every subcommand of [provenance checks](#provenance-checks), with jscpd, a NumPy checkout at a pinned tag in the runner's temporary directory (never in the workspace) and ScanCode (run with `--license-references`); reports uploaded |
| `static.yml` | `clang-tidy`, `csa`, `codechecker`, `gcc-analyzer`, `cppcheck`, `msvc-analyze`, `codeql`, `hygiene` | the analysers of [static analysis](#static-analysis), each job also running `tools/analysis/selftest.php` for its own analyser; `clang-tidy` covers the core and, through `nd_php_check`, the binding; the clang presets get `CC=clang`; `hygiene` runs on Linux, macOS and Windows, including the `check_globals.php` self-test (fixtures of the `nm` output of every object format, the arm64 Mach-O section labels among them), the `jit_unavailable.php` self-test, `check_phpt.php` and the FP-flag check with `--isa` on compile databases and on phpize and nmake logs |
| `php-sanitizers.yml` | `debug-php-linux` | debug PHP 8.6 × NTS/ZTS, extension with `--enable-numpower-debug`, phpt JIT off and tracing |
| | `asan-php-linux` | ASan+UBSan PHP 8.6 ZTS (Clang), extension with the same flags, `--asan --repeat 2`, JIT tracing with all hot counters at 1 |
| | `debug-php-windows` | debug PHP 8.6 NTS, extension with `--enable-numpower-debug`, phpt JIT off and tracing |
| | `asan-php-windows` | ASan PHP 8.6 NTS, extension with `--enable-numpower-asan --enable-numpower-zend-debug`; phpt once without `--asan` (memory-manager leak report) and once with it (address errors; see `docs/spec/binding.md#leak-checks` for what a Windows ASan run cannot see) |
| `nightly.yml` | (several) | see the cadence table; also the one-off job `msvc-asan-release-php`, which builds the extension with `--enable-numpower-asan` against the official 8.6 NTS devel pack, loads it into the official release `php.exe` and records the result of open check S14 (it may fail without failing the workflow) |
| `cflite-pr.yml`, `cflite-batch.yml`, `cflite-cron.yml` | ClusterFuzzLite | `code-change`, `batch` and `prune`/`coverage` (see [fuzzing](#fuzzing)) |

**Cadence.** Items marked "later" start with the phase that builds what they test.

| When | Runs |
|---|---|
| Every pull request (blocking) | strict builds (GCC, Clang, Apple clang, MSVC, clang-cl); every static and hygiene job; debug core tests on all three compiler families, including fuzz replay (later also the allocation ledger and fault-injection sweeps); core sanitizer presets (GCC and Clang ASan+UBSan, MSan, MSVC ASan, macOS ASan); debug-PHP phpt on 8.6 NTS and ZTS with the live-object epilogue; one ASan PHP job (8.6 ZTS, JIT tracing, `--repeat 2`); the provenance job; ClusterFuzzLite `code-change`; later: binding fault sweeps, per-call exactness and a short worker-loop soak |
| Nightly | the full debug-PHP matrix (Linux 8.4–8.6 × NTS/ZTS × JIT off/tracing/function; Windows 8.4–8.6 × NTS/TS × off/tracing; macOS 8.6 NTS); all four ASan PHP variants (opcache off; opcache with `opcache.protect_memory=1`; JIT tracing with hot counters at 1; JIT function) on Linux 8.6 NTS and ZTS; Windows ASan 8.6 NTS and TS; `clangcl-ubsan` and `msvc-debug-crt`; Valgrind phpt on release PHP 8.6 NTS (run with `-d pcre.jit=0`: PCRE2 JIT code gives Valgrind false positives on a PHP built without `--with-valgrind`); `version-floor-refusal` (the module refuses to start on 8.4.27 and 8.5.12, see `docs/spec/binding.md#version-gates`; it also shows that an 8.4 build does not load into official PHP 8.3.37: the engine stops it before the module's startup code, so the check is that the module is absent, not a message of the module); `ZEND_MM_DEBUG` poisoning on 8.5 and 8.6 release (Linux and Windows, not with `--asan`); hardened extension builds (Linux GCC and Clang, Windows); Infer (advisory); the spike probe report on every PHP and OS row with JIT off/function/tracing and opcache on/off (the macOS ZTS rows without the function and tracing modes, see the rule above), and the Xdebug/PCOV handler probe (spike (removed when the binding lands)); ClusterFuzzLite `batch`; later: forced-ISA runs under emulators, full fault sweeps, allocation-limit sampling, the ABI-floor job, the ZTS embed harness, long soaks and server soaks |
| Weekly / before a release | ClusterFuzzLite `prune` and `coverage`; later: `php-cgi -T 2000` request cycling, the error-branch coverage report and tool-version bumps |

Nightly work is split across parallel jobs to stay under GitHub's 6-hour job limit. GitHub evaluates `schedule` triggers only in the copy of a workflow that is on the default branch, so `nightly.yml` runs on `workflow_dispatch` only: the matrix is started on purpose, and a `schedule` trigger is added once the file is on the default branch. The ClusterFuzzLite `batch` and `cron` workflows keep their `schedule` triggers, which stay inert until then and can also be started by hand. A failing nightly opens an issue (title and failed job names only) and blocks phase closure and releases until its reproducer is committed. A phase is closed only after three consecutive green nightlies.

<a id="provenance-checks"></a>
## Provenance checks

NumPower's code, comments, messages and docs are its own. The provenance checks make that mechanical. Reports show only the NumPower `path:line` and, for comparisons against other projects, the upstream file name, never upstream text. Every checker exits non-zero on findings and has `--self-test`, which creates temporary violations and must fail on each of them.

**`tools/ci/provenance.php <subcommand...>`** (PHP 8.3+, default extensions only):

| Subcommand | Checks | Gate |
|---|---|---|
| `headers` | every tracked or new non-ignored file outside `legacy/` and the third-party directories carries the header of [file headers](#file-headers) within its first 15 lines (phpt: inside `--DESCRIPTION--`); files covered by `REUSE.toml` (JSON, JSONL, fuzz corpora and regressions, the generated arginfo, Markdown) need none | blocking |
| `manifest` | the sha256 of every vendored file equals `third_party/MANIFEST.json`, and every vendored path is covered by a `REUSE.toml` annotation with `precedence = "override"` | blocking |
| `bans` | the banned identifier and idiom list of the clean-room rules (kept in the checker) and the entries of `tools/ci/phrase-blocklist.txt`, as case-insensitive substrings, outside `legacy/`, the third-party directories and `tools/ci/` | blocking |
| `localref` | any mention of the local-only planning document's file name, and any section-sign character (U+00A7), anywhere outside `legacy/` | blocking |
| `private` | e-mail addresses, user-profile and home-directory paths (the GitHub runner homes excepted), local temporary and cache directory names, the local host name, and personal names from a local names file (allowed only on the existing copyright lines of `LICENSE` and `NOTICE`); e-mail and name findings are not reported for the unchanged community files (code of conduct, security policy, issue templates), which hold the project's public contact details | blocking |
| `jscpd` | clone detection (pinned jscpd) over `src/` against `legacy/` (and, in CI, against the NumPy checkout, with templated sources mapped to C); only clones across trees fail; the token threshold starts at 30 and is tuned once (see [open checks](#open-checks)) | blocking |
| `similarity` | stub PHPDoc, message strings in `src/php` and `docs/**/*.md` against docstrings extracted from the NumPy checkout: an exact normalised sentence of 5 or more words, or a shared 8-word shingle, fails | blocking, CI only |
| `scancode` | ScanCode results judged by policy P1-32, claims versus mentions. (1) A license detection counts only when it is a claim about the file: an SPDX identifier tag, a license notice or the license text; a detection whose matched rule ScanCode classes as a reference (a name mentioned in prose or in a `References:` line), an introduction or a clue is not a finding, and a tag name quoted without an identifier after it is not a claim. A holder counts only when it comes from a copyright statement of the file (a line with `Copyright`, `(c)` or `SPDX-FileCopyrightText`), not from a name mentioned in prose. (2) The attribution registers (`REUSE.toml`, `NOTICE`, `LICENSE`, `third_party/MANIFEST.json`, `legacy/NOTICE`, `legacy/LICENSES/*`) name foreign licenses and holders on purpose: they are judged against the licenses of the intake rules (MIT, BSD-2-Clause, BSD-3-Clause, Apache-2.0, BSL-1.0, Zlib, the Unlicense and public domain dedications) plus the licenses that `REUSE.toml` declares for `legacy/**` (today BSD-3-Clause, BSD-2-Clause, GD and LicenseRef-Darknet-Public-Domain), and may name every holder that `REUSE.toml` declares. (3) The community files (code of conduct, security policy, issue templates: the list of the e-mail exemption in `provenance.php`) are exempt. (4) A line that carries a `provenance-allow` marker with a reason (the convention of the other subcommands) is not a finding; the marker is used only for self-test fixtures that must contain foreign strings, with reviewer sign-off. (5) Everything else stays strict: MIT only (plus BSD-3-Clause in a file with a well-formed adapted php-src marker, and the license of a `REUSE.toml` override annotation for its own paths), and only the holders named by `LICENSE`, `NOTICE` and the plain `REUSE.toml` annotations. The report must come from `scancode --license --copyright --license-references`; a rule without a class in that report counts as a claim. The gate prints how many detections each rule ignored. Files under `legacy/`, `vendor/` and the third-party directories, and files that git does not track or list as untracked, are not judged | blocking, CI only |
| `generator` | `tools/codegen/generate.php --check`, and a grep of the generator sources for process execution, network access and URLs; skips with a notice while the generator does not exist | blocking |
| `legacy-isolation` | no reference to `legacy/` in `config.m4`, `config.w32`, `CMakeLists.txt`, `cmake/*.cmake` or any `#include` under `src/`, `tests/`, `tools/` | blocking |
| `archive [<tree-ish>]` | `git archive` lists nothing under `legacy/`, `benchmarks/`, `tools/third_party/`, `tools/ci/`, `tools/dev/`, `tests/spike/`, `.clusterfuzzlite/` | blocking |
| `arginfo` | `tools/stub/gen_arginfo.php --check` | blocking |
| `actions` | every `uses:` in `.github/workflows/*.yml` is `owner/repo[/path]@<40-hex>` followed by `# <tag>`; local `./` references and `docker://...@sha256:<64-hex>` are allowed | blocking |
| `phpt` | `tools/ci/check_phpt.php` over `tests/phpt` | blocking |
| `all` | every subcommand that can run here; prints a skip notice for the others | — |

`// provenance-allow: <reason>` silences a finding only with reviewer sign-off; the `scancode` gate honours it on any line a detection covers.

**Other checkers in `tools/ci/`** (run by the hygiene job):

- `check_bans.php`: the bans of [static analysis](#static-analysis).
- `check_globals.php --obj <files> --format elf|macho|coff [--allow tools/ci/globals-allow.txt]`: no object of `ndcore` in a writable section; allowed exceptions are listed as `symbol section reason reference`, where the reference is the specification anchor that justifies the entry (the only one is the debug thread-token byte, justified by [static analysis](#static-analysis)).
- `check_no_zend_symbols.php --lib <ndcore library>`: no undefined symbol of the Zend engine, the PHP runtime, the SAPI layer or TSRM (`zend_*`, the `_e*alloc`/`_efree`/`_estr*` family, `_femalloc*`, `php_*`, `sapi_*`, `tsrm_*`, executor and compiler globals), including COFF import prefixes and decorated names.
- `check_fp_flags.php --compile-db <file> | --build-log <log> [--toolset msvc|clang|gcc] [--isa]`: the [floating-point policy](#fp-policy) on every TU under `src/`; with `--isa`, every kernel TU carries exactly its tier's flag from [ISA tiers](#isa-tiers) and no other TU carries an ISA flag.
- `check_phpt.php`: every phpt has its header inside `--DESCRIPTION--`, contains no banned phpt item, and ends with the leak-check epilogue of `docs/spec/binding.md#leak-checks`.

**Third-party code.** Third-party code enters only through intake: owner approval, vendored unmodified from upstream at a pinned commit into a third-party directory with its LICENSE, a `third_party/MANIFEST.json` entry (name, URL, commit, SPDX, sha256, path, role, shipped, vendored, decision) and a `NOTICE` line. In P1 the vendored files are php-src's `gen_stub.php` with its `LICENSE` and utest.h with its `LICENSE`; PHP-Parser is a composer dependency recorded in the manifest. No runtime third-party code is shipped.

<a id="file-headers"></a>
## File headers

Every new file NumPower writes starts with these four lines, within its first 15 lines, in the comment syntax of its type:

```
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/<file>.md#<anchor>
References: <public references, or none>
```

| File type | Header form |
|---|---|
| C sources and headers | a `/* ... */` block |
| PHP (sources, stubs, `.inc`) | a block comment right after `<?php` |
| CMake, YAML, shell, PowerShell, Dockerfile, `.clang-tidy`, `.neon`, `.ini`, `.txt` data files | `#` lines |
| CodeQL `.ql` / `.qll` | a `/* ... */` block |
| XML (including `.ruleset` and `.qhelp`) and Markdown | an `<!-- ... -->` comment |
| phpt | the four lines inside the `--DESCRIPTION--` section; `--TEST--` stays the first section |
| JSON, JSONL, binary fuzz corpora and regressions, the generated arginfo header | no header; `REUSE.toml` annotations cover them |
| vendored third-party files | none added: they stay byte-identical to upstream; `REUSE.toml` override annotations and `third_party/MANIFEST.json` cover them |

Rules:

- `SPDX-License-Identifier` is `MIT` in `src/`, `stubs/`, `tools/`, `tests/` and `docs/`, outside the third-party directories.
- `Spec:` cites `docs/spec/<file>.md#<anchor>` and nothing else: never the local-only planning document and never section-sign numbering.
- `References:` lists public sources (standards, papers, tool documentation), or `none`.
- Generated files carry `Provenance: generated by tools/codegen/generate.php from spec/<files>; do not edit`, with no hash and no timestamp.
- Code adapted from php-src may come only from tag `php-8.6.0` or later, or master (BSD-3-Clause); never from a PHP 8.3, 8.4 or 8.5 tree. Each adapted snippet is marked with a comment that starts with the words "Adapted from", followed by `php-src <path>@<commit>, BSD-3-Clause`; such a file carries `SPDX-License-Identifier: MIT AND BSD-3-Clause`, and `NOTICE` lists it.

Related path and encoding rules:

- No committed path component is named `build` or `include`.
- No `.php` file under `tests/phpt` (shared PHP code uses `.inc`).
- Files are LF unless `.gitattributes` says otherwise (batch files and PowerShell scripts are CRLF). PowerShell scripts are pure ASCII and run on Windows PowerShell 5.1 and PowerShell 7.
- Generator inputs and outputs, phpt files, the stub and the generated arginfo are LF everywhere.

<a id="open-checks"></a>
## Open checks

The P1 spike and toolchain work answered these questions. The answers are in NumPower's own words; engine answers are also written into the binding section named in the last column. The evidence column names the test, case or file that reproduces a measurement; numbers from local runs (one Windows 11 x64 machine without AVX-512, and Ubuntu 24.04 under WSL) come from those machines only. "Pending CI" means that only a GitHub-hosted runner (macOS, native Linux arm64, Linux release PHP, AVX-512 hardware) or a repository setting can give the answer.

| # | Question | Evidence | Answer | Recorded in |
|---|---|---|---|---|
| S1 | Opline currency: inside `do_operation`, is `EX(opline)` the executing opline on 8.4–8.6 (IR JIT), with JIT off, function and tracing, opcache on and off, and under phpdbg? (Asked and measured on 8.3 and its DynASM JIT too, while 8.3 was supported.) | probe cases `stale_opline` and `incdec` (`tests/spike/cases/`, explained in `tests/spike/README.md`); `tests/phpt/spike/215-stale-opline-guard.phpt`, `214-operate-result-incdec-props.phpt` | Yes, except for `++` and `--` of a property under the function JIT of some releases. Every other record of every case had a current opline (242 of 242 per run), in every build and mode, with opcache on and off, and under phpdbg (which never runs the JIT, so that part covers the interpreter only). The function JIT of 8.4.26 and 8.4.27 and of 8.5.11 and 8.5.12 (and of PHP 8.3.35 and 8.3.37, now unsupported) calls its property `++`/`--` helper without storing `EX(opline)`, so the handler sees an older opline of the function or none (NULL). Stale calls among the 216 variants of `stale_opline`: 30 on 8.4.26, 78 on 8.5.11, and, as PHP 8.3 history, 24 on Windows 8.3.35 and 8.3.37 and 78 on Linux 8.3.37; on 8.5.11 and on Linux 8.3.37, 62 of the 78 named an arithmetic or `ASSIGN_*_OP` opcode and 22 even looked current. Not seen on 8.4.28, 8.5.13 or 8.6.0, nor in the tracing JIT. Remedies, both in place: the operand-identity condition of the in-place trigger and of both predicates rejects every stale call and accepts every legitimate one (measured on Linux 8.3.37 debug with the function JIT, while 8.3 was supported: 741 wrong in-place operations before it, 0 after), and `++`/`--` is classified without trusting the opline. What remains is an engine defect: when the handler throws for a property `++`/`--` in such a frame, 8.5.11 and 8.5.12 crash (access violation) and the tracing JIT of 8.4.26 and 8.4.27 (and of 8.3.37) leaks the operand. The project first set minimum patch releases for 8.4 and 8.5 and kept 8.3 with a documented limit. PHP 8.3 was then dropped: its function JIT also corrupts memory when an exception is thrown during a property `++`/`--` (the engine's exception handling frees the result of the previous opline after an assignment has already moved it into a variable: a use-after-free and double free on release builds, an object-store assertion on debug builds), plain PHP code triggers it as well, and no 8.3 release fixes it. PHP 8.3 is no longer supported | `binding.md#compound-assignment`, `#do-operation`, `#version-gates` |
| S2 | Next-opline adjacency: is `opline+1` the consumer exactly in the 8-op chain and the pair case, and never across `?:`, `??`, `@`, `yield`, `Fiber::suspend()` or call arguments? | probe cases `chain8`, `pair`, `branches`, `silence`, `generator`, `fiber`, `gmp`, `multiline`, `assign_op` | Yes. `next_consumes` and `fusion_pred` per call (T true, F false), identical in every build and mode: chain TTTTTTTT and TTTTTTTF; pair FTT and FTF; `@`, `yield` and `Fiber::suspend()` FT and FF; gmp T and F; multi-line TTT and TTF; `ASSIGN_OP` on a CV or a reference TF and TF; dimension, property and static-property compound assignment FF and FF. `next_consumes` is structural (any next opline that reads the TMP), so it is true for `?:` and `??`, whose `JMP_SET` and `COALESCE` read the TMP, while `fusion_pred` stays false there. `fusion_pred` was never true where it must be false and never false where it should be true. No case puts the producer directly into a call argument | `binding.md#fusion-probe` |
| S3 | Result slot: is `result == EX_VAR(result.var)` with a TMP result in the chain, and false for opcache CV results? | probe record `result_is_slot`, same cases | The received result is the result slot in every arithmetic record. Where opcache gives the result a CV (the generator case with opcache on), the received zval is that CV slot, so the pointer test holds there too; rule 3 refuses it through its `IS_TMP_VAR` test (`fusion_pred` false). `++`/`--` with a used result and `ASSIGN_OP` pass op1 as the result (`result_is_slot` false) | `binding.md#fusion-probe` |
| S4 | Operand swap for `* & \| ^` as documented (lower op1 operand type is swapped) | probe record `swapped` (`chain8`, `pair`); `& \| ^` by ad hoc runs | As documented, and at compile time (and in opcache), never at the handler: for `* & \| ^` a CONST or TMP first operand ends up second in the opline (0 of 160 `MUL` records on 8.6 had the lower-ranked type first), `swapped` (the handler's operands crossed against the opline) was true in no record anywhere, and `+` is not swapped. The probe cases use `*`; `& \| ^` were checked on 8.6 debug PHP in all four modes. Recorded only | `binding.md#do-operation` |
| S5 | User opcode handlers: which Xdebug modes and PCOV install handlers on the arithmetic and compound-assignment opcodes | case `user_handlers` with Xdebug and PCOV (`tests/spike/README.md`) | Xdebug 3.5.3 mode `coverage` (alone, with `develop`, or from `XDEBUG_MODE`): all 16 opcodes (the 12 operators and the four compound assignments); mode `trace`: the four compound assignments only; `develop`, `debug` (with `start_with_request=no`) and `profile`: none of the 16 (they hook `ZEND_ASSIGN` only); PCOV 1.0.12: none. Measured on 8.4, 8.5 and 8.6 NTS with opcache on and off; a live debugger session was not measured. Fusion is therefore off under `coverage` (`fusion_pred` 0 of 64) and into compound assignments under `trace` | `binding.md#fusion-probe` |
| S6 | phpdbg detection works | `run_probe.php --phpdbg` over every case | Yes: `sapi_phpdbg` true in all 1058 records under `phpdbg -qrr` and `fusion_pred` true in none, in every build and mode | `binding.md#fusion-probe` |
| S7 | Refcount-1 move safety: a moved-out shell survives the JIT's refcount-1 free (ASan and debug PHP, tracing, hot counters at 1) | case `move_hot`; `tests/phpt/spike/302-move-equivalence.phpt` | Safe. 100,000 iterations of the 8-op chain on 64-element arrays, in a function and at the top level: `shells_created` and `shells_moved` 1,400,000, 200,004 spike allocations against 1,600,004 with the move off (8 times fewer), bit-identical checksums, `alloc_live_blocks` 0, `liveObjects()` 0, no ASan report and no leak line. Run on Windows ASan and debug 8.6 and Linux Clang ASan 8.6 with the tracing JIT and all four hot counters at 1, on debug 8.4 to 8.6 and ZTS, and in every mode of every release build | `binding.md#elision-predicate` |
| S8 | Predicate cost: size-gate overhead on the 1-element add (budget 2 ns or less); cost of one full predicate evaluation | `run_probe.php --cost` (`tests/spike/cases/cost_add.php`); `tests/phpt/spike/303-cost-smoke.phpt` | Within budget. Gate-only overhead `t(1) - t(0)`, minimum of 7 runs: -0.87 to +1.49 ns over five release builds and three modes (-0.56 to +0.90 ns with 21 runs; timer noise is about 1 ns); a second measurement, after a first one under concurrent load, gave at most 1.23 ns for cl builds and 1.2 to 2.05 ns for clang-cl (median about 1.5 ns), close to the budget. One full evaluation: 1.8 to 2.4 ns on `$c = $a + $b;` (the predicate leaves at rule 3), 1.34 ns on `$a += $b;`, about 3.4 ns per operation on `$c = ($a + $b) * $b;`, whose first operation passes every rule. The add statement itself costs 38 to 49 ns. 0 spike allocations and 0 bytes of `memory_get_usage()` per statement. The gate is already one compare before any engine read and the predicate is out of line behind an unlikely branch; `t(1) - t(0)` measures the spike's repetition branch, not the production compare | `binding.md#fusion-probe` |
| S9 | Object size: release allocation 368 B plus 8 B headroom within 384 B; debug size and bin, per compiler and PHP version | `tests/phpt/spike/111-layout-release.phpt`, `111-layout-debug.phpt`; `engineInfo()` `object_size`, `object_alloc_size` | As planned, identical everywhere: release `sizeof` 384 B, `std` at offset 328, 368 B allocated (the 384-B bin with the 8 B reserved); debug 408 B, offset 352, 392 B allocated. Measured with cl 14.41 and 14.50, clang-cl 23, GCC 13 and 14 and Clang 23, on PHP 8.4.28, 8.5.13 and 8.6.0, NTS and ZTS, official, debug and ASan builds (ASan builds use the release layout), and on 8.4.26 and 8.5.11 | `binding.md#object-layout` |
| S10 | `/std:c11` against the PHP headers (cl and clang-cl; 8.4–8.6); the cause and narrowest fix of the `max_align_t` problem seen with 8.4 headers | extension builds and `nd_php_check` against every devel pack | Compiles for 8.5 and 8.6 with cl (14.41, 14.50) and clang-cl. The 8.4 headers (8.4.26, 8.4.28) fail with cl (C2061 at `zend_max_align_t`): `zend_portability.h` uses `max_align_t` whenever C11 is on, and the MSVC C headers do not declare it; 8.5 and later skip that branch on Windows. Narrowest fix, applied: `/D max_align_t=double` on binding TUs for cl with 8.4 headers. clang-cl needs nothing (its `stddef.h` declares it). No `/std:c17` | [toolsets](#toolsets) |
| S11 | `_femalloc` runtime lookup: the symbol name on Linux, macOS and Windows (release, debug, ASan; patched and pre-fix) | `tests/phpt/004-femalloc.phpt`, `tests/phpt/spike/112-femalloc.phpt`; `engineInfo()['femalloc']` | Windows: `_femalloc@@8` in every release build (8.4.28, 8.5.13 and 8.6.0, NTS and TS, cl and clang-cl), `_femalloc@@40` in debug and ASan builds (`ZEND_DEBUG=1`); the undecorated name never matched. Linux (glibc x86-64, debug and ASan builds of 8.4.28 to 8.6.0): `_femalloc` through `dlsym(RTLD_DEFAULT, ...)`. Pre-fix 8.4.26 and 8.5.11 (below the version floor, so the module now refuses to start there): not found, flag unreadable; every supported release finds it and reads the flag. A module built against patched headers and loaded into a pre-fix PHP finds nothing; one built against pre-fix headers and loaded into a patched PHP finds `_femalloc` and leaves the flag unreadable (its read is compiled out). Linux release and pre-fix PHP, and macOS: pending CI | `binding.md#version-gates` |
| S12 | Does MSVC raise C4533 (initialisation skipped by `goto`) in C mode, on 14.41 and 14.50? | compile probes with `/W4 /we4533` and `/Wall` | No: a forward `goto` or a `switch` that skips an initialised local compiles silently even with `/Wall` (C++ mode reports C2362 instead). The rule rests on clang-cl's and GCC's `-Werror=jump-misses-init`; `clangcl-dev` runs on every pull request. Whether it is marked as a required check is a repository setting: pending CI | [warnings](#warnings) |
| S13 | Which warnings fire inside PHP headers per compiler and branch; whether `/external:W0` or `-isystem` alone silence them; whether the `nd_php.h` pragmas alone do; `/analyze` noise suppressed by `/analyze:external-`; whether cppcheck models the single-owner out-parameter; false positives of `-fanalyzer` and the Clang analyzer on reference counting | extension builds with and without the external flags and the pragmas; `tools/analysis/selftest.php` and its fixtures | Warnings per compiler and branch: listed in [warnings](#warnings). The external or system flags alone silence them with cl 14.41 and 14.50 (8.4 to 8.6), with GCC 14 and Clang 23 (8.4 to 8.6; under ZTS one `-Wsign-conversion` remains where `ZEND_HAS_OOM()` expands in NumPower code), and with clang-cl once every include directory is external. PHP 8.3 history: not with cl 14.29, the 8.3 toolset, which ignores `/external` for C (C4005, C4127, C4201, C4244, C4267 survived); that is why the MSVC wrapper was required. The pragmas alone silence everything except under clang-cl, where `#pragma warning(push, 0)` does not touch `-W` options and the diagnostic-ignore list is needed. Shipped flags plus pragmas: 0 warnings in every `/WX` and `-Werror` build. `/analyze`: one C6386 per PHP-including TU in `win32/ioutil.h`, removed by `/analyze:external-`. cppcheck models the out-parameter (no finding on `fx_out_param.c`). `-fanalyzer` and the Clang analyzer report nothing on the P1 core and binding; reference counting is first exercised when the core gains reference-counted storage. clang-tidy on the binding against debug (`ZEND_DEBUG=1`) PHP headers reports one analyzer path inside `zend_string.h`, reached from the generated arginfo, and none against the release headers that CI uses. The MSVC `push, 0` wrapper is broader than a per-ID pragma; the owner may still narrow it | [warnings](#warnings), [static analysis](#static-analysis) |
| S14 | Does LeakSanitizer work with Apple clang? Does an MSVC-ASan extension DLL run in a release `php.exe`? | nightly job `msvc-asan-release-php`; local phpt run of that configuration | Apple clang LeakSanitizer: pending CI (macOS). MSVC-ASan DLL in a release `php.exe`: yes. Built with `--enable-numpower-asan` against the official 8.6 NTS devel pack, it loads and runs inside the official release `php.exe` when the ASan runtime directory is on `PATH` (without it the load fails: module not found); the whole phpt tree passes (45 of 45: JIT off with and without `--asan`, and the tracing JIT with `--asan`) and the probe is clean in all four modes. The CI run of `msvc-asan-release-php` is pending | [sanitizer presets](#sanitizer-presets) |
| S15 | Compound assignment on readonly, asymmetric-visibility and hooked properties on 8.4–8.6 behaves as specified | `tests/phpt/spike/208-readonly.phpt`, `208-readonly-84.phpt`; probe cases `property_kinds`, `property_kinds_84` | As specified, identical on 8.4 to 8.6 in every build and mode, cold and hot: a typed property is updated in place (one call under `ASSIGN_OBJ_OP`); readonly, and asymmetric visibility outside the scope that may set it: computed out of place, unchanged, then the engine's `\Error`; asymmetric visibility inside that scope: in place; hooked properties (get and set, or set only): out of place, no error, the set hook receives the new array | `binding.md#compound-assignment` |
| S16 | Multi-line expressions: does a user error handler receive the producer's line from `zend_error_at` in every JIT mode? | case `multiline` | Yes: the producer lines 33, 33 and 34 equal the line the user error handler received and the `debug_backtrace()` frame line in all 256 observed runs (every mode, 1 and 8192 elements, cold and hot, 16 builds) | `binding.md#fusion-probe` |
| S17 | Internal frames: which versions call `do_operation` from `array_sum` / `array_product`; never in place | `tests/phpt/spike/212-internal-frame.phpt`, `212-internal-frame-ref.phpt` | Identical on 8.4.28, 8.5.13 and 8.6.0: for plain NDArray entries the two functions call `cast_object(_IS_NUMBER)` and never `do_operation`; for entries that are references they call `do_operation` from their internal frame (op1 is the running result). An array object returned there made a debug PHP abort on the declared `int\|float` return and gave a release PHP with opcache an uninitialised array (use after free), hence the internal-frame refusal; the two functions turn its `\TypeError` into a warning and return a plain number, while `pow()` throws it. Never in place | `binding.md#do-operation`, `#compound-assignment` |
| S18 | Fiber observer: are the switch and destroy observers accepted at MINIT and do they fire on 8.4–8.6 in every JIT mode? | `tests/phpt/spike/113-fiber-observer.phpt`, `113-fiber-observer-ops.phpt` | Yes, on 8.4.28, 8.5.13 and 8.6.0, NTS and ZTS, JIT off, tracing and function, with these counts [switches, switches into the main context, destroys]: start, suspend, resume, suspend, resume, return [6, 3, 1]; start, suspend, unset while suspended [4, 2, 1]; never started [0, 0, 0]; a fiber that throws [4, 2, 1]; an NDArray `+` inside a fiber [4, 2, 1]; a suspension inside an operand, resumed three times [8, 4, 1]; destroyed while suspended inside an operand: 1 destroy and no live object | `binding.md#fiber-observer` |

Other toolchain facts recorded during P1:

| Fact | Answer |
|---|---|
| `#pragma GCC poison` under clang-cl, or the MSVC branch needed | Poison works (clang-cl 23: "attempt to use a poisoned identifier"); `#pragma deprecated` is an unknown pragma to clang-cl, so only cl uses the MSVC branch. `tests/c/negative/neg_raw_alloc.c` fails for the intended reason under every compiler |
| `-Werror=jump-misses-init` accepted by Clang 23 | Yes, with the GNU driver and with clang-cl; GCC 13 and 14 accept it too |
| `-ftrivial-auto-var-init=pattern` accepted by clang-cl | Yes, through `/clang:` (`=zero` too); it is on the command line of the debug and dev presets |
| `ND_HAVE_ATTR_MALLOC_DEALLOC` probe value per compiler | GCC 13.3 and 14.2: 1. Clang 23.1.7 (Linux) and clang-cl 23.1.7: 0 (the attribute is ignored with a warning, which the probe's `-Werror` turns into a failure). cl: 0 (not probed). Clang 18 (expected 0: it rejects the attribute) and Apple clang (CI macro): pending CI |
| `ND_HAVE_TSA_C_MEMBERS` probe value per compiler | Clang 23.1.7 (Linux) and clang-cl 23.1.7: 1. Clang 21.1.6: 0. GCC 14 and cl: 0 (not probed). Apple clang 17: fails the same way (`test_platform.c` in CI); probe value pending CI. Homebrew LLVM (`macos-asan`): must be 1, pending CI. Clang 22: not measured |
| `-Werror=jump-misses-init` on Apple clang 17 | Not accepted: the CMake probe fails in the `appleclang-dev` run and the flag is dropped, so the rule that no `goto` may skip an initialisation is not enforced on that row. The `config.m4` probe once answered yes for it with PHP 8.4's phpize (its `AX_CHECK_COMPILE_FLAG`, serial 7, adds no `-Werror`, and Clang only warns about an unknown `-W` option), and the build then failed with `unknown warning option`; with PHP 8.5 and 8.6 (serial 11) and with `NUMPOWER_FLAG`'s own `-Werror` it answers no. Reproduced with a Clang 23.1.7 wrapper that renames the option |
| opcache and the JIT on macOS arm64 with ZTS | PHP 8.4.28 and 8.5.13: opcache is configured without a JIT (`ext/opcache/config.m4`), `opcache_get_status()` has no `jit` member. PHP 8.6.1: `opcache.jit=tracing` is parsed, but `jit.enabled` is false and the buffer is 0 bytes, with no message at the default log level; the cause is the `pthread_jit_write_protect_np()` requirement of the Apple Silicon ZTS JIT in the runner's virtual machine, inferred from the code path and the `VMAPPLE` kernel string; the opcache message that confirms it is pending CI (`tools/ci/jit_unavailable.php`). 8.5 and 8.6 NTS run tracing and function on the same runners |
| opcache shared-memory race on Windows | With opcache on and the JIT tracing, 6 of 2000 stock `php.exe` processes (no extension) started eight at a time under CPU load died with `0xC0000005` and no output, 1 of 2000 with the JIT disabled, 0 of 800 with opcache off and 0 of 2720 on an idle machine. Keeping one process attached to the same `opcache.cache_id` brought it to 0 of 1600 under the same load. The CI rows with opcache on use one worker instead (see [toolsets](#toolsets), "Running PHP for tests") |
| How the `ZEND_DEBUG=1` override reaches extension TUs against the Windows ASan PHP (per-directory flags or a Makefile rewrite) | Per-directory `CFLAGS_BD_*` flags, after `config.w32` removes the inherited `ZEND_DEBUG=0`, `NDEBUG` and `NDebug` defines from `CFLAGS` in phpize builds; no Makefile rewrite. Verified on the 8.6 NTS, 8.6 TS and 8.5.13 NTS ASan PHP and the 8.6 debug PHP, without a single D9025 notice. Without the option the load fails on the build-ID mismatch (`NTS` against `NTS,debug`) |
| The CodeQL mechanism used to model NumPower's allocators | Both documented routes of the C/C++ library: QL classes extending `AllocationFunction` and `DeallocationFunction` (`tools/analysis/codeql/NdAllocation.qll`) serve the custom queries; a data-extension model pack (`tools/analysis/codeql-models`) serves the stock queries. The model pack has to be a separate library pack without dependencies. Locally the stock double-free, use-after-free and never-freed queries catch the fixtures only with it. CI passes it through `CODEQL_ACTION_EXTRA_OPTIONS`: pending CI |
| The tuned jscpd token threshold | 30 tokens (`JSCPD_MIN_TOKENS` of `tools/ci/provenance.php`). Tuned on independent C code against `legacy/`: no cross-tree clone at 35 or 30, the first false positive (PHP API boilerplate) at 25. Generated arginfo headers are excluded (`tools/ci/jscpd.json`) |
| `/fsanitize-address-use-after-return` with cl | cl 14.41 and 14.50 miscompile its instrumentation of local arrays initialised from string literals; off by default (`ND_MSVC_ASAN_UAR`, see [sanitizer presets](#sanitizer-presets)) |
| ISA flags per Windows toolset | `/arch:SSE4.2`, `/arch:AVX2` and `/arch:AVX512` are accepted by 14.41 and 14.50, so every supported Windows build has every x86-64 tier. PHP 8.3 history: cl 14.29, its toolset, does not know `/arch:SSE4.2` (D9002), so the 8.3 Windows build had no x86-64-v2 tier |
| Windows ASan PHP for 8.4 | Not possible with cl: before 8.5 the PHP build applies the sanitizer flags only with the clang toolset (see [toolsets](#toolsets)) |
| libFuzzer under clang-cl | `/fsanitize=fuzzer` is rejected; `-fsanitize=fuzzer` works, with the libFuzzer archive added to the link line (see [fuzzing](#fuzzing)) |
| PHP 8.3 under UBSan (Clang 23; PHP 8.3 history) | Its opcache JIT makes a member access through a null `zend_op` pointer, which is why Linux sanitizer builds of PHP put PHP's JIT sources on a UBSan ignore list; the list stays on every branch (see [CI matrix](#ci-matrix)). With the function JIT the 8.3 JIT assertion still died inside `Zend/Optimizer/zend_inference.c` |

**If an answer is negative.** These consequences apply unless the project owner decides otherwise; anything not listed is escalated with evidence before P1 closes. S1, S10, S12 and S13 triggered theirs; each outcome is part of the answer above.

- S1 fails somewhere: the in-place trigger and both predicates also require that the operand and result pointers the handler received are the slots of `EX(opline)`, so a stale opline fails closed. If compound assignment then falls back to out of place in that configuration, that is a deviation decided by the owner. If staleness cannot be detected at all, the in-place and elision designs are blocked.
- S2 or S3 true where they must be false: the statement-fusion predicate is unsound and statement fusion is blocked pending a redesign. False where expected true: fusion merely fuses less.
- S4 differs: recorded only; the predicate already accepts either operand side.
- S5: the list is recorded; the predicate refuses while any user opcode handler is installed, so fusion is off under those tools.
- S7 unsafe: the shell-move design is rejected; statement fusion must allocate a fresh result or keep nodes outside shells; temporary elision remains allowed only if its own move-equivalence check passes without shells.
- S8 over budget: make the size gate a single compare before any engine read, move the predicate out of line behind an unlikely branch, and measure again; if still over, the owner decides.
- S9 release allocation above 368 B: first remove padding (keeping `std` last), then reduce inline dimensions from 8 to 6, then ask the owner; never loosen the assertion without the owner. Debug builds above 384 B are accepted.
- S10 fails: apply the narrowest version-conditioned define; if none works, compile only binding TUs as C17 and keep C11 for the core and kernels.
- S11 fails on Windows with all three names on a patched build: search the module's export directory for the `_femalloc@` prefix; if it is really not exported, fall back to `_emalloc` behind NumPower's allocation gate. Linux and macOS must find it on patched builds.
- S12 does not fire: MSVC enforcement of the goto-over-initialisation rule relies on clang-cl, which then becomes a required pull-request check.
- S13: a surviving header warning gets the narrowest pragma (see [warnings](#warnings)).
- S14: without Apple clang LSan, `macos-asan` uses pinned Homebrew LLVM and `leaks --atExit` covers Apple clang; if the MSVC-ASan DLL does not run in a release PHP, Windows ASan phpt run only against the source-built ASan PHP.
- S18 missing on a supported version: escalated; per-fiber state would need another mechanism, such as comparing the current fiber context on entry.
