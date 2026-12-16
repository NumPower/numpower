<!-- SPDX-License-Identifier: MIT
     SPDX-FileCopyrightText: 2026 The NumPower contributors
     Provenance: original        Spec: benchmarks/README.md
     References: hyperfine, Valgrind/Callgrind and phpbench user documentation -->

# PHP-level measurements

Status: **documentation only.** The new extension does not exist yet. P1 builds the skeleton and
the binding spike; the per-call targets are checked once the PHP binding is complete (P7). PHP,
Composer, phpbench, hyperfine and Valgrind were not installed on the first baseline machine
(Windows x64), so none of the commands below have been run yet. Tool versions and the exact
`phpbench.json` keys must be confirmed the first time they are run (P1), and this file updated.

## What is measured at the PHP level

| Quantity | Why | Tool |
|---|---|---|
| Per-call latency: 1-element add, 0-d sum, view creation (`$a['1:']` on 1-D; `$b['1:3, ::2']`, `$b->transpose()` and `$b->reshape([64, 16])` on 32×32, matching the NumPy cases) | targets: ≤ 150 ns, ≤ 300 ns, ≤ 100 ns | hyperfine on loop scripts minus an empty loop; phpbench |
| Instructions per call | stable across noisy machines; shows where per-call time goes | callgrind |
| Allocations per op and peak bytes | P0 memory gate; target "`($a+$b)*$c-$d` on 16M f32 makes ≤ 1 allocation" | callgrind call counts of the allocator, `memory_get_peak_usage()`, later `np\memory_info()` (nd_ctx counters, P3+) |
| Large-array throughput through the binding | checks that the binding adds nothing to the C kernels' speed | phpbench |
| Legacy float32 numbers (secondary baseline) | where the old extension stood | phpbench on the legacy benchmarks |

All PHP figures are compared with the NumPy and PyTorch-CPU results of the same machine
(`benchmarks/results/<machine id>-numpy.json`, `-torch.json`). Like those libraries, PHP-level
results measure speed only.

## PHP builds to use

- **Timing:** a release (non-debug) NTS build of each supported PHP version (8.3–8.6), with
  opcache loaded. Run each measurement twice: JIT off (`-d opcache.jit=0`) and tracing JIT
  (`-d opcache.jit=tracing -d opcache.jit_buffer_size=64M`). Use `-n` so no stray `php.ini`
  changes the result, and pass every setting on the command line.
- **Allocation counts:** the same release build under callgrind (zend_mm stays enabled, so the
  counts are the ones production sees).
- **Leak checks** are not done here; they belong to the memory-safety gates, on debug builds.

## Scripts (to be added with the binding, P1 spike then P7)

Each script takes the iteration count as its first argument and prints nanoseconds per
iteration measured with `hrtime(true)`. A matching `empty_loop.php` runs the same loop with no
body so the loop cost can be subtracted. Planned layout:

```
benchmarks/php/scripts/empty_loop.php
benchmarks/php/scripts/latency_add.php       # $c = $a + $b on 1-element float64 arrays
benchmarks/php/scripts/latency_sum0d.php     # np\sum($x) on a 0-d array
benchmarks/php/scripts/latency_view.php      # $v = $a['1:'] on 1-D; $b['1:3, ::2'], transpose, reshape on 32x32
benchmarks/php/scripts/chain_16m.php         # ($a + $b) * $c - $d on 16M float32, allocation count
benchmarks/php/bench/*Bench.php              # phpbench subjects (same operations, plus 1K..16M add)
```

Shape of a latency script (planned API names; adjust to the final stub):

```php
<?php
use NumPower as np;

$n = (int) ($argv[1] ?? 1000000);
$a = np\asarray([1.0]);
$b = np\asarray([2.0]);
$t0 = hrtime(true);
for ($i = 0; $i < $n; ++$i) {
    $c = $a + $b;
}
$t1 = hrtime(true);
printf("%.1f\n", ($t1 - $t0) / $n);
```

## hyperfine (wall clock of whole scripts)

Run from the repository root after building the extension (`modules/numpower.so`; on Windows
`php_numpower.dll`). The per-operation cost is `(t(script) - t(empty_loop)) / N`.

```sh
N=2000000
PHP="php -n -d extension=$PWD/modules/numpower.so -d zend_extension=opcache -d opcache.enable_cli=1"
hyperfine --warmup 3 --runs 20 --export-json benchmarks/results/<machine-id>-php-hyperfine-jitoff.json \
  "$PHP -d opcache.jit=0 benchmarks/php/scripts/empty_loop.php $N" \
  "$PHP -d opcache.jit=0 benchmarks/php/scripts/latency_add.php $N" \
  "$PHP -d opcache.jit=0 benchmarks/php/scripts/latency_sum0d.php $N" \
  "$PHP -d opcache.jit=0 benchmarks/php/scripts/latency_view.php $N"
hyperfine --warmup 3 --runs 20 --export-json benchmarks/results/<machine-id>-php-hyperfine-jittracing.json \
  "$PHP -d opcache.jit=tracing -d opcache.jit_buffer_size=64M benchmarks/php/scripts/empty_loop.php $N" \
  "$PHP -d opcache.jit=tracing -d opcache.jit_buffer_size=64M benchmarks/php/scripts/latency_add.php $N"
```

Pin the process the same way as the Python comparison (`taskset -c 2 hyperfine ...` on Linux;
`start /affinity 4 ...` on Windows for logical CPU 2) and use the same machine id as the
other result files (`nd_calibrate --machine` prints it). hyperfine's process start-up time
cancels out in the subtraction; keep N large enough that the loop dominates (≥ 1e6 for
latency scripts).

## callgrind (instructions and allocator calls per operation)

Linux only (Valgrind). Use a smaller N; callgrind runs about 50× slower.

```sh
N=100000
PHP="php -n -d extension=$PWD/modules/numpower.so"
valgrind --tool=callgrind --callgrind-out-file=cg.empty.out $PHP benchmarks/php/scripts/empty_loop.php $N
valgrind --tool=callgrind --callgrind-out-file=cg.add.out   $PHP benchmarks/php/scripts/latency_add.php $N
callgrind_annotate cg.empty.out | head -20     # total Ir of the empty loop
callgrind_annotate cg.add.out   | head -40     # total Ir and the most expensive functions
# allocator calls: call counts of the Zend allocator entry points (and, from P3, NumPower's nd_mem_*)
callgrind_annotate --inclusive=yes --tree=caller cg.add.out | grep -E '_emalloc|_efree|_safe_emalloc|_ecalloc|nd_mem_'
```

Instructions per op = `(Ir(add) - Ir(empty)) / N`; allocations per op = (calls to the
allocation entry points in the add run minus the empty run) / N. Record both in a JSON file
next to the other results (`<machine-id>-php-callgrind.json`) until the harness grows a
converter.

## Peak bytes per operation

Inside a script, around one call (PHP ≥ 8.2):

```php
memory_reset_peak_usage();
$before = memory_get_usage();
$r = ($a + $b) * $c - $d;           // 16M float32 operands
$peak = memory_get_peak_usage() - $before;
printf("peak %d bytes, result %d bytes\n", $peak, $r->nbytes);
```

`memory_get_usage()` reports zend_mm usage (what `zend_memory_usage()` returns), which counts
NumPower's request heap because array data comes from zend_mm. From P3 on,
`np\memory_info()` exposes the nd_ctx counters (allocation count, live bytes, peak), which give
exact allocation counts per call without callgrind.

## phpbench

Install per project, not globally: `composer require --dev phpbench/phpbench` (Composer is a P1
deliverable). Proposed `phpbench.json` at the repository root (keys follow phpbench 1.x
documentation; confirm them against the installed version):

```json
{
    "$schema": "./vendor/phpbench/phpbench/phpbench.schema.json",
    "runner.bootstrap": "vendor/autoload.php",
    "runner.path": "benchmarks/php/bench",
    "runner.file_pattern": "*Bench.php",
    "runner.php_config": {
        "extension": "numpower",
        "zend_extension": "opcache",
        "opcache.enable_cli": 1,
        "opcache.jit": "tracing",
        "opcache.jit_buffer_size": "64M"
    },
    "runner.revs": 10000,
    "runner.iterations": 10,
    "runner.warmup": 2,
    "runner.retry_threshold": 5,
    "runner.time_unit": "microseconds"
}
```

Run and keep the raw dump with the other results:

```sh
vendor/bin/phpbench run --report=aggregate --dump-file=benchmarks/results/<machine-id>-phpbench.xml
```

## Legacy float32 baseline (secondary)

The old extension is only built and run as an executable, to obtain the secondary baseline; its
sources are never read or ported.

**Do not build from `legacy/`.** The quarantined tree no longer compiles: the P0 provenance
cleanup removed `float_rsqrt`, which the legacy `rsqrt` method still uses on its CPU path, and
`cuda_dnn.cu`/`.cuh`, which the legacy build files still list (see `legacy/NOTICE`). Build instead from the
last commit before the reset, `51e6add` (tagged `legacy-final`), checked out in a separate worktree
outside this
working tree. On a Linux machine with PHP 8.3 development headers, OpenBLAS and LAPACKE:

```sh
git worktree add --detach ../numpower-legacy-final 51e6add
cd ../numpower-legacy-final
phpize && ./configure && make
composer require --dev phpbench/phpbench          # local to the worktree
vendor/bin/phpbench run benchmarks --config=phpbench.json \
    --php-config='{"extension": "'"$PWD"'/modules/<module>.so"}' \
    --report=aggregate --dump-file=<repo>/benchmarks/results/<machine-id>-legacy-phpbench.xml
cd <repo> && git worktree remove --force ../numpower-legacy-final
```

`<module>.so` is whatever shared object `make` leaves in `modules/` (the legacy extension was
named `ndarray`), and `<repo>` is this repository's root. That commit also contains the 31.5 MB
`ArrayInitializerBench.php`; skip it with `--filter` if it is too slow to load. Whoever runs
this records the exact commands here.

Rules for this run:

- Record only timings (the phpbench dump). Nothing from the legacy sources, build files or
  benchmark files is copied into this repository.
- The binary and the worktree stay on the measuring machine and are never distributed:
  commit `51e6add` still contains the GPL-2.0-or-later `float_rsqrt` and the unlicensed
  `cuda_dnn.cu` that P0 removed from the current tree.
