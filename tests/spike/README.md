<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: 2026 The NumPower contributors
Provenance: original        Spec: docs/spec/binding.md#fusion-probe
References: PHP manual (opcache.jit, phpdbg, proc_open); docs/spec/binding.md
-->

# Spike probe

Spike (removed when the binding lands). This directory measures what the PHP engine exposes inside a
`do_operation` handler, on every supported PHP version (8.4 from 8.4.28, 8.5 from 8.5.13, 8.6 and later) and JIT
mode, so that the in-place trigger, temporary elision and statement-scoped fusion rest on facts and not on
assumptions. PHP 8.3 is no longer supported: the runner needs PHP 8.4 or newer, and the 8.3 measurements below are
kept as history. The probe itself is
`src/php/spike/spike_probe.c`; the specification is `docs/spec/binding.md#fusion-probe` and
`docs/spec/binding.md#elision-predicate`. The probe records and decides nothing: the answers are read from the
output of `run_probe.php` with the table in "How the output maps to the open checks" below; the questions are the open
checks of `docs/spec/build.md#open-checks`.

```
tests/spike/run_probe.php      the runner
tests/spike/cases/*.php        the cases (cases/common.php: helpers; cost_add.php: the cost loop, not a case)
tests/phpt/spike/301-303       phpt smoke tests of the probe, the move experiment and the cost loop
```

## Running it

```
php tests/spike/run_probe.php --php <php> [--ext <dll|so>] [--ext-dir <dir>] [--opcache-zend-ext]
                              [--modes off,function,tracing,nocache] [--phpdbg <phpdbg>] [--out <json>]
                              [--cost] [--extra-ini k=v,...]
```

| Option | Meaning |
|---|---|
| `--php` | the PHP binary under test (required) |
| `--ext` | the extension to load (`php_numpower.dll`, `numpower.so`); leave it out when the ini files load it |
| `--ext-dir` | the `extension_dir` of that PHP; opcache is loaded from it on 8.4, and `gmp` when it is there |
| `--opcache-zend-ext` | accepted and without effect: the runner loads opcache as a `zend_extension` on 8.4 anyway and never on 8.5 and later |
| `--modes` | `off`, `function`, `tracing`, `nocache` (default: all four) |
| `--phpdbg` | also run every case (except `move_hot` and `user_handlers`) under `phpdbg -qrr` |
| `--out` | the JSON document; the directory must be outside the repository |
| `--cost` | measure the predicate cost (see below) |
| `--extra-ini` | more `-d` settings, comma separated; use it for `zend_extension=<xdebug>`, `xdebug.mode=...`, `pcov.enabled=1` |

Further options: `--cases a,b` runs only some cases, `--cost-modes`, `--cost-variants add,chain,assign`,
`--cost-rounds N` (default 7), `--cost-iterations N` (default 2,000,000), `--move-iterations N` (default 100,000),
`--timeout seconds`, `--keep-going` (exit 0 although a case failed), `--jit-unavailable` (this PHP has no usable JIT for a
documented reason, as on macOS arm64 with ZTS: a `function` or `tracing` mode whose JIT assertion fails is reported as
unavailable instead of failed; `tools/ci/jit_unavailable.php` checks the reason). `php run_probe.php --from-json <json>`
prints the summary of a document that an earlier run wrote, without running anything.

Every case of every mode runs in a fresh `php -n` process with `opcache.file_update_protection=0`:

| Mode | Settings |
|---|---|
| `off` | opcache on, `opcache.jit=disable` |
| `function` | opcache on, `opcache.jit=function`, `opcache.jit_buffer_size=64M` |
| `tracing` | opcache on, `opcache.jit=tracing`, `opcache.jit_buffer_size=64M`, `jit_hot_loop`, `jit_hot_func`, `jit_hot_return` and `jit_hot_side_exit` all 1 |
| `nocache` | `opcache.enable_cli=0` |

Before the cases of a mode, `tools/ci/jit_assert.php` proves that the JIT state is the one the label says. A mode
that fails the assertion is reported and not run.

To sanitize a Windows run the caller puts the sanitizer runtime on `PATH` (as `tools/ci/run-phpt-windows.ps1`
does) before starting the runner; the runner passes its environment on.

### Xdebug and PCOV (open check S5)

`user_handlers.php` prints which of the arithmetic and compound assignment opcodes have a user opcode handler.
Run it once per tool setting:

```
php tests/spike/run_probe.php --php <php> --ext <dll> --ext-dir <dir> --modes off --cases user_handlers \
    --extra-ini "zend_extension=<xdebug dll>,xdebug.mode=develop" --out <json>
```

with `xdebug.mode` set to `develop`, `coverage`, `debug`, `profile` and `trace`, and with
`--extra-ini "extension=<pcov dll>,pcov.enabled=1"`.

## The output

The JSON document is `{php, os, modes: {mode: {case: {...}}}, phpdbg: {...}, cost: {...}, jit_assert: {...}}`.
A case run holds `records` (every probe record of the run, each with a `section` label), `data` (what the case
printed besides records), `counters` (`NumPower\Spike\counters()` at the end), `exit`, `problems` (lines of a
sanitizer report, a leak, a fatal error), `skip` and `stderr`. `move_hot_off` is the second run of `move_hot`, with
the move experiment off.

The summary on standard output is Markdown: per mode the numbers below, then the phpdbg and cost sections.

### What a section label means

A case runs its statement 40 times (`SP_ITER`) after `probeReset()` and keeps the probe log of the first run
(`:cold`, the code has just been compiled) and of the last one (`:hot`, compiled code, with the JIT on). A label
such as `chain8:func:8192:hot` reads: case `chain8`, the chain inside a function, arrays of 8192 elements, hot.
`main` is the top level of the script (the pseudo-main op_array).

### The probe record

The keys of `docs/spec/binding.md#fusion-probe`, in that order, then three more:

| Key | Meaning |
|---|---|
| `op` | the opcode do_operation was called for (`ADD`, `MUL`, ...) |
| `frame_user`, `file`, `func` | the executing frame is user code; its file (the tail of long paths) and function (`{main}`, `name`, `Class::name`); for an internal frame only `func` |
| `ex_opcode`, `ex_extended_value`, `ex_lineno`, `ex_op1_type`, `ex_op2_type`, `ex_result_type` | the opline in `EX(opline)`; types are `CONST`, `TMP`, `VAR`, `CV`, `UNUSED`; null when there is no user opline |
| `opline_current` | `ex_opcode == op`, or a compound assignment opcode whose `extended_value == op`, or one of the twelve ++/-- opcodes with `op` ADD or SUB |
| `op1_is_slot`, `op2_is_slot`, `result_is_slot` | the zval the handler received, before dereferencing, is the slot (`EX_VAR`) or the literal (`RT_CONSTANT`) that the opline names; `result_is_slot` is false when the opline has no result |
| `swapped` | the handler's op1 is the opline's op2 and the other way round (and the two are not one slot) |
| `next_opcode`, `next_extended_value`, `next_op1_type`, `next_op1_var`, `next_op2_type`, `next_op2_var` | `opline + 1` when it lies inside the function's opcodes (null otherwise); `*_var` is the slot number (`EX_VAR_TO_NUM`) for a TMP, VAR or CV and null for the other types |
| `next_consumes` | the next opline reads exactly (`TMP`, this opline's `result.var`) as op1 or op2, whatever that opline is; so the last operation of an expression counts when `RETURN` or `ASSIGN` reads it |
| `user_handler_cur`, `user_handler_next` | `zend_get_user_opcode_handler` is set for `ex_opcode` (for `op` when there is no user opline) and for `next_opcode` |
| `sapi_phpdbg` | `sapi_module.name` is `phpdbg` |
| `fusion_pred` | the fusion predicate (rules 1 to 8) without the size gate, at the moment of the call |
| `elision_pred` | the elision predicate holds for op1 or op2, for the output size the operands give |
| `op1_rc`, `op2_rc` | object refcount of the dereferenced operand, null when it is not an object |
| `result_is_op1` | the handler received the same zval for the result and op1 (extra, not in the list of the specification) |
| `op1_is_ref_target` | op1 is the value inside the reference that the opline's CV or VAR operand holds (extra) |
| `op2_is_data_slot` | op2 is the slot of the `OP_DATA` opline that follows (extra: where `ASSIGN_DIM_OP`, `ASSIGN_OBJ_OP` and `ASSIGN_STATIC_PROP_OP` keep the value) |

The three extras are the pointer relations that an identity guard for the in-place trigger can use.

`next_consumes` is structural: any next opline that reads the TMP counts. For `($a + $b) ?: $c` and
`($a + $b) ?? $c` the jump that follows (`JMP_SET`, `COALESCE`) reads it, so `next_consumes` is true there while
`fusion_pred` is false (the consumer is not an arithmetic operator). The summary compares both columns with what
the cases expect and prints the totals.

## How the output maps to the open checks

This table says where each number is and what follows from it.

| Check | Where to look | Consequence |
|---|---|---|
| S1 opline currency | per mode, "Opline currency": `opline_current` false in any case except `stale_opline`; `incdec` shows the opline seen for the twelve ++/-- opcodes; `stale_opline` shows what a stale opline names | a mode with a false: add the address-identity guard (`op1_is_slot`, `result_is_slot`, or the `ASSIGN_*_OP` pattern from `result_is_op1`, `op1_is_ref_target` and `op2_is_data_slot`) and run again |
| S2 adjacency | "Adjacency" table: `consumes` and `fusion` per call against the expectation (`-` is not specified), plus the totals under it | `next_consumes` true where expected false: the fusion predicate is unsound and statement fusion cannot be built on it; false where expected true: fusion merely fuses less |
| S3 result slot | the `slot` column, `result_is_slot` | as S2 |
| S4 operand swap | "Operand swap": for MUL, how many records have the lower-ranked type first, and how many were crossed | differences are recorded only |
| S5 user handlers | "User opcode handlers": the opcodes with a handler, per tool setting | recorded; the predicate refuses whenever one is set |
| S6 phpdbg | "phpdbg": `sapi_phpdbg` true in every record, `fusion_pred` true in none | detection must work |
| S7 move safety | "Refcount-1 move": checksums equal, `shells_moved`, live objects 0, no problem line; run it on the debug and ASan builds with the tracing JIT | any ASan report, leak or live object left: the shell-move design is rejected |
| S8 predicate cost | "Predicate cost": the gate-only overhead `t(1) - t(0)` against the budget of 2 ns; the full evaluation `(t(-101) - t(-1)) / 100`; allocations and `memory_get_usage()` per statement | above the budget: reorder, make the predicate out-of-line, measure again, then ask the owner |
| S15 special properties | "Compound assignment on special properties": do_operation ran, opline seen, op1 mutated, exception | must match the behaviour specified in `docs/spec/binding.md#compound-assignment` |
| S16 multi-line warning | "Multi-line zend_error_at": the producers' lines, the line the handler received, the frame line | the handler line must equal the producer's line in every JIT mode |

### The cases

| Case | What it runs |
|---|---|
| `chain8` | `((((((((a + b) * a) - b) * 0.5) + a) * b) - 1.0) * a)` at the top level and in a function, 1 and 8192 elements |
| `pair` | `($a + $b) * ($c + $d)` |
| `gmp` | `($a + $b) * $gmp` (skipped without gmp) |
| `branches` | `($a + $b) ?: $c` and `($a + $b) ?? $c` |
| `silence` | `@($a + $b) * $c` |
| `generator` | `($a + $b) * (yield)` in a generator |
| `fiber` | `($a + $b) * Fiber::suspend($x)` |
| `assign_op` | `$a += $b * $c`, `$a[0] += ...`, `$o->p += ...`, and an untyped property, a static property and a reference |
| `multiline` | a four-line expression with `numpower.spike_warn=1`; a user error handler records the line it receives |
| `user_handlers` | the user opcode handler table |
| `property_kinds` | compound assignment on a typed, a readonly, an asymmetric-visibility and a hooked property (the last two on 8.4+) |
| `incdec` | all twelve ++/-- opcodes (variable, array element, untyped and typed property, static property) |
| `stale_opline` | ++ and -- on an NDArray property in functions with a typed and an untyped parameter, after a statement that leaves a known opline behind (none, `+=`, `*=`, `-=`, a binary operation) |
| `move_hot` | 100,000 iterations of the chain with `numpower.spike_move=1`, in a function and at the top level; also run with the move off for the reference |

### The stale opline and the identity guard

The function JIT of some PHP releases calls its ++/-- helper for a property without storing `EX(opline)`: it was seen
on 8.4.26 and 8.4.27 and on 8.5.11 and 8.5.12, and not on 8.4.28, 8.5.13 or 8.6.0, the first supported releases. (PHP
8.3, no longer supported, showed it on 8.3.35 and 8.3.37; that measurement is kept as history.) The handler
then reads an older opline of the same function, or finds none (`EX(opline)` is NULL in a frame whose code has stored
none yet). `stale_opline` runs `++` and `--` on an NDArray (a property of a parameter with a class type or none, a
property of an object in another variable, a variable, an array element, a static property) directly after a
statement that leaves an opline of a known kind behind (nothing, `+=`, `*=`, `-=`, a binary operation, a dimension,
property or static property compound assignment, and the same inside an expression), with and without a try block
around the increment, 40 runs each, and prints what the operation did: threw the required `\TypeError`, or went
through silently (in place, or on a new array). The summary calls a call stale when the opline it saw is not one of
the twelve ++/-- opcodes, and says how many of those named an arithmetic or `ASSIGN_*_OP` opcode. With a stale
`ASSIGN_OP` whose operator is the one being executed, `opline_current` is true by its definition without being right,
and the in-place trigger of `docs/spec/binding.md#compound-assignment` would fire for a plain operation; the summary
counts those too.

The handlers do not trust the opline for ++ and --. `increment_function` and `decrement_function` offer an ADD or SUB
of the integer 1 held in a zval on the C stack, which is never a slot of the frame, a literal of the function or the
value inside a reference. A call counts as ++ or -- when the executing opline is one of the twelve ++/-- opcodes, when
the frame holds no usable opline (NULL, or not a line of the function's own opcodes), or when the opline does not
name the right operand: the `op2` slot or literal of `ADD`, `SUB` and `ASSIGN_OP`, the slot or literal of the `OP_DATA`
line of the three `ASSIGN_*_OP` forms, or the value inside a reference that one of those slots holds. NDArray then
throws its `\TypeError`, and ArithmeticOperand applies the object-only result rule of `++` and `--` (the other
operator rules would let a float or `false` through, which the optimiser's model of the variable does not allow).
The identity checks only compare addresses. With this classification the summary of `stale_opline` reports "Runs whose
first or last call did not throw: 0" on every PHP release and mode that runs the case to its end.

Two further defects of those engines show when the handler throws for a property ++/--, which the contract requires.
The tracing JIT of 8.4.26 and 8.4.27 leaks one object (no stale opline was seen in the tracing JIT); PHP 8.3.37, no
longer supported, did the same. On 8.5.11 and 8.5.12 the process faults inside the engine while the handler builds
its exception in a frame whose `EX(opline)` is NULL (access violation at address 0x1C, the offset of `opcode` in a
`zend_op`): `214-operate-result-incdec-props` crashes in both JIT modes, `215-stale-opline-guard` ends with 120
leaked objects in the function JIT (the three variants that keep a temporary alive across the increment, 40 runs
each), and `stale_opline` with the function JIT ends with `zend_mm_heap corrupted`, which the runner reports as a
problem line of the case. 8.4.28, 8.5.13 and 8.6.0 show none of this.

The operand-identity guard (now built into the spike's in-place trigger, condition 5 of
`docs/spec/binding.md#compound-assignment`) compares the zvals the handler received
with the slots the opline names. As built it also accepts, for `ASSIGN_OP`, the zval an INDIRECT VAR slot points to
(`$$name op= ...`), and for the three `ASSIGN_*_OP` forms with an `OP_DATA` line, the value inside a reference that
a variable slot of that line holds (the engine dereferences the right operand of `+ - * / **` before calling the
handler). The runner's ACCEPTS/rejects column models only the table below, not these two extensions:

| Opline | Check |
|---|---|
| `ASSIGN_OP` | op1 is the CV slot (`op1_is_slot`), or the value inside the reference that the CV holds (`op1_is_ref_target`) |
| `ASSIGN_DIM_OP`, `ASSIGN_OBJ_OP`, `ASSIGN_STATIC_PROP_OP` | op2 is the slot or literal of the `OP_DATA` line that follows (`op2_is_data_slot`) |
| an arithmetic opcode (elision, fusion) | op1 and op2 are the slots the opline names (`op1_is_slot`, `op2_is_slot`); the result is `result_is_slot` |

The summary marks every stale call with the verdict of this guard ("ACCEPTS" or "rejects"), and the table "Pointer
relations by opcode family" shows how often each relation holds in the runs where the opline is right, so that one
sees what the guard would refuse by mistake. The guard is a handful of compares on values the trigger already
loads; the `assign` row of the cost measurement is an upper bound of its price.

### The cost measurement

`--cost` runs `cases/cost_add.php` for `numpower.spike_predicate_reps` R = 0, 1, 101, -1 and -101 on 1-element
arrays, 2,000,000 iterations per run, a fresh process per run, seven rounds with the settings interleaved, and keeps
the minimum of the seven runs of each setting.

- gate-only overhead = `t(1) - t(0)`
- one closed-gate evaluation = `(t(101) - t(1)) / 100`
- one full evaluation of the fusion predicate = `(t(-101) - t(-1)) / 100`; for the first variant (`add`, the
  statement `$c = $a + $b;`) the predicate leaves at rule 3 or 4, because opcache gives the sum a CV result or the
  next opline does not read it
- spike allocations per statement, from `counters()`; `memory_get_usage()` change per statement

`chain` (`$c = ($a + $b) * $b;`) adds a statement whose first operation passes every rule, `assign` (`$a += $b;`) one
that the predicate refuses at rule 2. These are extra rows; the first one (`add`) is the measurement that `docs/spec/binding.md#fusion-probe` specifies.

## Limits of the probe

- The ring of records, the drop counter and the evaluation counter live in a block that the spike state
  points to (allocated per thread in GINIT, zeroed at every RINIT, freed in GSHUTDOWN). `NumPower\Spike\probeReset()`
  clears them within a request, as the cases do.
- The probe hook runs after the entry checks of `spike_do_operation`, so `~` (unary, handled before) and
  `.` / `xor` (declined) are not recorded.
- `fusion_pred` and the move experiment ignore the size gate; only the cost loop applies it.
