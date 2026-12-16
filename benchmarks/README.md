<!-- SPDX-License-Identifier: MIT
     SPDX-FileCopyrightText: 2026 The NumPower contributors
     Provenance: original        Spec: none (this README specifies the harness)
     References: none -->

# NumPower measurement harness (P0)

This directory holds the baseline harness that every later phase of the core rewrite is
measured against. The NumPower performance targets are defined per machine in
`compare/targets.py`; `results/BASELINE.md` lists them with their status against the best
recorded NumPy and PyTorch runs. The harness is not part of the extension build and is
excluded from release archives (`.gitattributes`: `/benchmarks export-ignore`).

**Provenance rule:** NumPy and PyTorch run here only as timed
executables. Their results measure NumPower's performance goal; they never feed specs, tests or
code. Nothing in this directory is derived from their sources.

## Layout

```
benchmarks/
  c/                     C11 harness library and machine calibration
    nd_bench.h/.c          timer (QueryPerformanceCounter / clock_gettime / mach_absolute_time),
                           min-of-N + median, warm-up, thread pinning, GB/s and Gelem/s, JSON writer
    nd_bench_machine.c     machine probe: CPU brand, cores (incl. hybrid P/E), caches,
                           ISA flags (cpuid/xgetbv on x86; getauxval on Linux arm64; sysctl on macOS)
    nd_calib_kernels.c     plain C calibration loops, built once per ISA variant (base, avx2 on x86-64)
    calibrate.c            nd_calibrate: memcpy bandwidth, f32 add at 1K/64K/1M/16M (preallocated and
                           fresh output), 4096x4096 f32 contiguous copy vs naive and tiled transposed copy
    CMakeLists.txt         builds with GCC, Clang, Apple Clang, MSVC (cl) and clang-cl
  compare/
    bench_common.py        shared timing, machine description, pinning and JSON output
    numpy_bench.py         NumPy 2.4.x on every P0 baseline (+ tracemalloc memory columns)
    torch_bench.py         PyTorch-CPU on the same cases (exits cleanly if PyTorch is missing)
    targets.py             NumPower targets per machine (1 thread and all threads, label) and measured peaks
    report.py              builds results/BASELINE.md from the JSON files and targets.py
  php/README.md          how PHP-level costs will be measured (hyperfine, callgrind, phpbench)
  results/               one JSON file per (machine, tool, thread setting, session) + the generated BASELINE.md
```

## What is measured

| Group | Cases | Where |
|---|---|---|
| Small-array latency | 1-element add, 0-d sum (method and function), view creation (`a[1:]` on 1-D; `a[1:3, ::2]`, `a.T`, `a.reshape(64, 16)` on 32×32), timing-loop overhead | NumPy, PyTorch |
| Elementwise add | f32 and f64 at 1K, 64K, 1M, 16M; new output and `out=` | NumPy, PyTorch, C (f32) |
| Transposed access | 4096² f32 `a.copy()` vs `a.T.copy()`; `a + a` vs `a + a.T` (new output and `out=`) | NumPy, PyTorch, C |
| Half precision | f16 add / maximum (elementwise, two arrays) / exp / sum / max (reduction, `a.max()`) at 1M (new output and `out=` where the operation has one) next to f32 | NumPy, PyTorch |
| Reduction accuracy | f32 sum over the outer axis of a 4M×8 array vs the contiguous axis, relative error against `math.fsum` | NumPy, PyTorch |
| Matmul | int32 256×256, f32 256×256 (BLAS context), batched 8×8 f32/f64 (4096 batches) | NumPy, PyTorch |
| 8-op chain | f32 at 1M and 16M, as one expression and with `out=` | NumPy, PyTorch |
| Memory columns | peak bytes per call and data blocks kept (NumPy, tracemalloc domain); peak and allocating ops (PyTorch profiler) | NumPy, PyTorch |
| Calibration | memcpy 4 KiB–64 MiB, f32 add kernels, transposed-copy loops | C |

The 8-operation chain is defined by the harness (`numpy_bench.py`, `CHAIN_EXPR`); the plan does not
fix its operations. The 0-d sum is recorded both as `x.sum()` and `np.sum(x)` because the plan's
reference figure does not say which. View creation is recorded as four operations for the same
reason; the two-axis subscript `a[1:3, ::2]` has the form of the new API's string offsets
(`$a['1:3, ::2']`). The `half.*.1M.maximum` cases are the elementwise maximum of two arrays;
`half.*.1M.max_reduce` is the reduction `a.max()`.

## Result files

`results/<machine id>-<tool>.json`, where the machine id is `<os>-<arch>-<cpu model slug>`, for
example `windows-x64-intel-core-i7-13700k`. Host and user names are never recorded.

| File | Written by |
|---|---|
| `<id>-c-calibration-<compiler>.json` | `nd_calibrate --out-dir benchmarks/results` |
| `<id>-numpy.json` | `numpy_bench.py` (1 thread, pinned; session 1) |
| `<id>-torch.json`, `<id>-torch-threads-all.json` | `torch_bench.py`, `torch_bench.py --threads all` (session 1) |
| `<id>-numpy-sN.json`, `<id>-torch-sN.json`, `<id>-torch-threads-all-sN.json` | the same scripts with `--session N` (or `--session next`), for N ≥ 2 |
| `BASELINE.md` | `report.py` (all machines; lists what is still pending) |

Commit the JSON files and the regenerated `BASELINE.md` together. `report.py --check` exits 1
when `BASELINE.md` is stale.

### Sessions

Run-to-run variance on a desktop machine is often larger than the margins the targets are judged
by, so every competitor figure is the best of several measurement sessions. A session is one run
of each Python script (NumPy with 1 thread, PyTorch with 1 thread and with all threads), and each
run is its own JSON file: session 1 has no suffix, later sessions append `-sN`, so a new session
never overwrites an earlier one. The JSON records the number in `settings.session`; files written
before that field existed count as session 1 (or as N when their name ends in `-sN`).
`--session next` picks the first number without a file for that library and thread setting.

`report.py` groups the files of one machine by library and thread setting and, for every case,
takes the compatible session with the lowest min time: the headline, targets and every-case tables
use that session's min, median and memory columns (the every-case tables name the session). A
case's reference session is the oldest session with a result for it; a later session's record is
merged only when its library and version, element count, shape, dtype, thread setting and pinning
match the reference. Records that do not match are excluded, marked in the appendix and named in a
warning line there. Smoke-test files (`--quick`, `settings.quick` true) are never loaded. An
appendix lists every session's min and median per case with the run-to-run spread (slowest session
min / fastest session min) and names the cases that differ by more than 10%. Accuracy figures use
the same seed and data in every session; the latest session is shown. The C calibration is not
session-based: rerun it only when the machine or the compilers change.

To add a session on a machine, repeat the three Python commands of its section below with
`--session next`, then rerun `report.py`.

## Targets and the comparison rule

- Thread configurations: *1 thread* is one thread pinned to a performance core. *All threads*
  for NumPower means its thread pool on every physical core (on the i7-13700K, 16 cores: 8
  performance and 8 efficiency, with work split by calibrated per-core-class weights), using the
  second hardware thread of a core (SMT) only where startup calibration measures a gain. PyTorch's
  all-thread runs use its default thread count (one per physical core). NumPy has been recorded
  with 1 thread so far.
- A target must beat the bar, the best competitor run for its thread count, by at least 5% where
  the physical floor leaves room. At 1 thread the bar is min(best NumPy 1-thread run, best
  PyTorch-CPU 1-thread run). At all threads the bar is min(best NumPy run at any recorded thread
  count, best PyTorch-CPU all-thread run): NumPy runs elementwise operations single-threaded
  whatever its thread setting, so its 1-thread best is a valid all-thread competitor. Where a
  library already runs at the floor (memory or cache bandwidth, compute peak), the target is
  parity within 5% and its label names the floor.
- `report.py` computes each row's status: *beat by X%* (the target is at least 5% below the best
  competitor time), *parity within X%* (less than 5% below it, or, on a row labelled parity,
  less than 5% above it), *LOSES by X%* (above it on a beat or provisional row, or 5% or more
  above it on a parity row). Every losing row is also listed below the table.
- The machine peaks the targets were derived from (memory and cache bandwidth, FMA and integer
  multiply-accumulate peaks, thread-pool fork/join cost) were measured with a separate probe that
  is not part of this harness; `targets.py` keeps them as text and `BASELINE.md` prints them.

## Measurement hygiene (every machine)

- AC power, no other heavy work running; close browsers and IDE indexers if possible.
- Linux: `performance` governor if you are allowed to set it (`sudo cpupower frequency-set -g performance`);
  the harness records the governor and turbo state, it never changes them.
- Windows: the harness records the active power plan; *High performance* or *Ultimate Performance* is preferred.
- The 1-thread baselines (the default, `--threads 1`) set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `MKL_NUM_THREADS` and friends to 1 and pin the process to one performance core that does not
  share a physical core with CPU 0. The all-thread PyTorch runs (`--threads all`) keep the
  library default thread count and are not pinned. On macOS there is no pinning API; the C harness
  requests the user-interactive QoS class instead.
- The Python scripts sample whole-machine CPU load for 0.5 s before measuring and store it in the JSON
  (`machine.background_load`); `BASELINE.md` shows it per session. Above roughly 10% busy, close programs
  and rerun; when other work may be running, check the load for a few seconds before each run and wait
  while it stays above 10%.
- If a case's median is more than about 10% above its min, the machine was noisy: rerun.
- Runtime: about 1 minute per C build, 3 minutes for NumPy, 2–3 minutes per PyTorch run.

Useful options (both Python scripts): `--quick` (smoke test), `--only REGEX`, `--threads N|all`,
`--session N|next`, `--pin auto|none|CPU`, `--no-mem`, `--list`. `nd_calibrate`: `--quick`, `--only TEXT`,
`--pin auto|none|N`, `--machine` (prints the machine description and id).

## Python environment (all machines)

Use a virtual environment per machine; nothing is installed globally.

```sh
python3 -m venv ~/.venvs/numpower-bench            # Windows: py -3 -m venv $HOME\venvs\numpower-bench
. ~/.venvs/numpower-bench/bin/activate             # Windows: & $HOME\venvs\numpower-bench\Scripts\Activate.ps1
python -m pip install "numpy==2.4.*"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux and Windows
python -m pip install torch                                                     # macOS (the default wheel is the CPU/MPS build)
```

## Target machines

The five P0 machine classes. Commands run from the repository root.

### 1. Linux x86-64, AVX2 (for example Zen 2/3 or Haswell to Raptor Lake desktops and servers)

```sh
sudo apt-get install -y build-essential clang cmake ninja-build python3-venv   # Debian/Ubuntu; use your distro's equivalents

cmake -S benchmarks/c -B benchmarks/c/build/gcc   -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc
cmake --build benchmarks/c/build/gcc
cmake -S benchmarks/c -B benchmarks/c/build/clang -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang
cmake --build benchmarks/c/build/clang

./benchmarks/c/build/gcc/nd_calibrate --machine                 # check: avx2 true, avx512f false
./benchmarks/c/build/gcc/nd_calibrate   --out-dir benchmarks/results
./benchmarks/c/build/clang/nd_calibrate --out-dir benchmarks/results
python benchmarks/compare/numpy_bench.py
python benchmarks/compare/torch_bench.py
python benchmarks/compare/torch_bench.py --threads all
python benchmarks/compare/report.py
```

### 2. Linux x86-64, AVX-512 (for example Ice Lake / Sapphire Rapids / Granite Rapids servers, Zen 4/5)

Same commands as machine 1. Check that `nd_calibrate --machine` reports `avx512f`, `avx512bw`,
`avx512dq`, `avx512vl` (and `avx512_fp16`, `amx_tile` on Sapphire Rapids and later). The calibration
kernels stop at the AVX2 variant on purpose; AVX-512 kernel tiers are measured in PX6. On Linux,
AMX additionally needs a per-process permission request (`arch_prctl(ARCH_REQ_XCOMP_PERM)`), which
the harness does not make: the flag only says the CPU and OS support it.

### 3. macOS arm64 (Apple silicon)

```sh
xcode-select --install                     # Apple clang
brew install cmake ninja                   # or the cmake.org installer
cmake -S benchmarks/c -B benchmarks/c/build/appleclang -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang
cmake --build benchmarks/c/build/appleclang

./benchmarks/c/build/appleclang/nd_calibrate --machine          # check: neon, fp16, dotprod, i8mm, bf16 (M2+), sme (M4)
./benchmarks/c/build/appleclang/nd_calibrate --out-dir benchmarks/results
python benchmarks/compare/numpy_bench.py
python benchmarks/compare/torch_bench.py
python benchmarks/compare/torch_bench.py --threads all
python benchmarks/compare/report.py
```

macOS has no thread pinning: `nd_calibrate` asks for the user-interactive QoS class and the Python
scripts record "not pinned". Disable Low Power Mode and keep the machine on AC power. NumPy wheels
for macOS use Accelerate for BLAS; the JSON records which BLAS was used.

### 4. Linux arm64 with SVE (for example AWS Graviton3 = Neoverse V1, Graviton4 / NVIDIA Grace = Neoverse V2)

```sh
sudo apt-get install -y build-essential clang cmake ninja-build python3-venv
cmake -S benchmarks/c -B benchmarks/c/build/gcc   -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc
cmake --build benchmarks/c/build/gcc
cmake -S benchmarks/c -B benchmarks/c/build/clang -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang
cmake --build benchmarks/c/build/clang

./benchmarks/c/build/gcc/nd_calibrate --machine                 # check: sve true, sve_vector_bytes (32 on V1, 16 on V2)
./benchmarks/c/build/gcc/nd_calibrate   --out-dir benchmarks/results
./benchmarks/c/build/clang/nd_calibrate --out-dir benchmarks/results
python benchmarks/compare/numpy_bench.py
python benchmarks/compare/torch_bench.py                        # PyTorch publishes aarch64 CPU wheels on PyPI
python benchmarks/compare/torch_bench.py --threads all
python benchmarks/compare/report.py
```

The calibration kernels use the compiler's default arm64 target (NEON); SVE tiers are measured in PX6.

### 5. Windows x64 (measured first: `windows-x64-intel-core-i7-13700k`)

PowerShell, LLVM for Windows (clang) and Visual Studio 2022 or later (MSVC, plus the Ninja and CMake
it ships). Adjust the Visual Studio path (`18` = Visual Studio 2026, `2022` = Visual Studio 2022).

```powershell
$vs    = "C:\Program Files\Microsoft Visual Studio\18\Community"
$ninja = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"

# clang (targets the MSVC ABI; finds the Windows SDK and MSVC libraries by itself)
cmake -S benchmarks/c -B benchmarks/c/build/clang -G Ninja -DCMAKE_MAKE_PROGRAM="$ninja" -DCMAKE_C_COMPILER=clang -DCMAKE_BUILD_TYPE=Release
cmake --build benchmarks/c/build/clang

# MSVC (cl): vcvars64.bat sets up the compiler environment for one cmd.exe invocation
cmd /s /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" && cmake -S benchmarks/c -B benchmarks/c/build/msvc -G Ninja -DCMAKE_MAKE_PROGRAM=`"$ninja`" -DCMAKE_C_COMPILER=cl -DCMAKE_BUILD_TYPE=Release && cmake --build benchmarks/c/build/msvc"

.\benchmarks\c\build\clang\nd_calibrate.exe --machine
.\benchmarks\c\build\clang\nd_calibrate.exe --out-dir benchmarks/results
.\benchmarks\c\build\msvc\nd_calibrate.exe  --out-dir benchmarks/results
python benchmarks/compare/numpy_bench.py
python benchmarks/compare/torch_bench.py
python benchmarks/compare/torch_bench.py --threads all
python benchmarks/compare/report.py
```

Pinning uses `SetThreadAffinityMask` / `SetProcessAffinityMask` within processor group 0 (machines
with more than 64 logical CPUs need a group-aware extension). On hybrid Intel CPUs the harness picks
a performance core from the efficiency class Windows reports.

## Reading the numbers

- C calibration shows what the memory system and the compilers deliver with plain loops:
  memcpy bandwidth per cache level, the f32 add roofline, the cost of a fresh large allocation
  (page faults) and the naive transposed copy that NumPower's blocked iterator (P3) must beat.
- `numpy_bench.py` and `torch_bench.py` produce the comparison numbers for every performance target;
  `BASELINE.md` puts the two side by side (best of sessions) next to the targets in `targets.py` and
  the computed status of each.
- Every phase gate reruns the harness on the same machines and adds the
  NumPower column through the PHP-level procedure in `php/README.md`.
