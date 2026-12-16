# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: benchmarks/README.md
# References: none
"""NumPower performance targets per measured machine, read by report.py.

The targets were derived from physical floors measured on each machine (memory, cache and compute
probes) and checked against the best recorded NumPy and PyTorch-CPU runs. report.py computes the
status of every row against the best (minimum) competitor time over all compatible recorded
sessions.

Thread counts:
  1 thread   one thread pinned to a performance core.
  all        NumPower's pool on every physical core (on the i7-13700K: 8 performance + 8 efficiency
             cores, with work split by calibrated per-core-class weights); the second hardware
             thread of a core (SMT) is used only where startup calibration measures a gain.

Comparison rule: a target beats the best competitor run by at least 5% where the physical floor
leaves room. At 1 thread the bar is min(best NumPy 1-thread run, best PyTorch-CPU 1-thread run).
At all threads the bar is min(best NumPy run at any recorded thread count, best PyTorch-CPU
all-thread run): NumPy runs elementwise operations single-threaded whatever its thread setting, so
its 1-thread best is a valid all-thread competitor. Where a library already runs at the floor, the
target is parity within 5% and its label names the floor. A gate (listed in the notes) is the
pass/fail limit when it is looser than the target; the status is computed for the target.

Row fields:
  case     result case id in the NumPy / PyTorch JSON files (or a NumPower-only id, see compare)
  t1, tall target time in ns at 1 thread / all threads (tall None: no all-thread target)
  label    the target's label as agreed (beat, parity with its floor, provisional)
  k1, kall how the status is judged per thread count: "beat", "parity" or "provisional"
  compare  competitor case ids, when they differ from `case` (the fused chain is compared with the
           faster of the competitors' expression and out= forms of the same chain)
  title    display name, when two rows share a case id
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

NS, US, MS = 1.0, 1e3, 1e6

Row = Dict[str, Any]


def _t(case: str, t1: float, tall: Optional[float], label: str, k1: str = "beat", kall: Optional[str] = None,
       t1_note: str = "", tall_note: str = "", compare: Optional[List[str]] = None,
       title: Optional[str] = None) -> Row:
    return {"case": case, "t1": t1, "tall": tall, "label": label, "k1": k1,
            "kall": kall if kall is not None else k1, "t1_note": t1_note, "tall_note": tall_note,
            "compare": compare or [case], "title": title or case}


def _windows_x64_i7_13700k() -> List[Row]:
    rows: List[Row] = []
    same = "same as 1 thread"

    # ---- latency (the all-thread target is the 1-thread target: no pool involved) ------------
    for cid in ("latency.add.f64.1elem", "latency.add.f32.1elem"):
        rows.append(_t(cid, 100 * NS, 100 * NS, "beat", t1_note="gate 150 ns", tall_note=same))
    rows.append(_t("latency.add_out.f64.1elem", 120 * NS, 120 * NS, "beat", tall_note=same))
    rows.append(_t("latency.add_scalar.f64.1elem", 110 * NS, 110 * NS, "beat", tall_note=same))
    for cid in ("latency.sum.f64.0d.method", "latency.sum.f64.0d.func",
                "latency.sum.f64.1elem.method", "latency.sum.f64.1elem.func"):
        rows.append(_t(cid, 150 * NS, 150 * NS, "beat", t1_note="gate 300 ns", tall_note=same))
    rows.append(_t("latency.view.f64.slice", 55 * NS, 55 * NS, "beat/parity", "parity",
                   t1_note="gate: at most NumPy's min in the same session", tall_note=same))
    rows.append(_t("latency.view.f64.T", 43 * NS, 43 * NS, "beat",
                   t1_note="gate: at most NumPy's min in the same session", tall_note=same))
    rows.append(_t("latency.view.f64.reshape", 75 * NS, 75 * NS, "beat", tall_note=same))
    rows.append(_t("latency.view.f64.slice2d", 65 * NS, 65 * NS, "beat", t1_note="cached string spec",
                   tall_note=same))

    # ---- elementwise add ------------------------------------------------------------------------
    below = "same as 1 thread; below the pool threshold"
    rows.append(_t("add.f32.1K.new", 150 * NS, 150 * NS, "beat", tall_note=below))
    rows.append(_t("add.f32.1K.out", 130 * NS, 130 * NS, "beat", tall_note=below))
    rows.append(_t("add.f64.1K.new", 180 * NS, 180 * NS, "beat", tall_note=below))
    rows.append(_t("add.f64.1K.out", 160 * NS, 160 * NS, "beat", tall_note=below))
    for cid in ("add.f32.64K.new", "add.f32.64K.out"):
        rows.append(_t(cid, 4.4 * US, 1.5 * US, "1 thread parity (floor 4.21 µs), all beat", "parity", "beat"))
    rows.append(_t("add.f64.64K.new", 8.8 * US, 2.0 * US, "1 thread parity (floor 8.4 µs), all beat", "parity", "beat"))
    rows.append(_t("add.f64.64K.out", 8.6 * US, 2.0 * US, "1 thread parity (floor 8.4 µs), all beat", "parity", "beat"))
    l3 = "1 thread parity (L3 floor 160 µs), all beat"
    for cid, t1 in (("add.f32.1M.new", 165 * US), ("add.f32.1M.out", 160 * US),
                    ("half.f32.1M.add", 165 * US), ("half.f32.1M.add_out", 160 * US)):
        rows.append(_t(cid, t1, 10 * US, l3, "parity", "beat", tall_note="gate 11 µs"))
    for cid in ("add.f64.1M.new", "add.f64.1M.out"):
        rows.append(_t(cid, 330 * US, 40 * US, "beat",
                       tall_note="gate 47 µs; needs per-core-class weighted partitions and regular stores"))
    for cid in ("add.f32.16M.new", "add.f32.16M.out"):
        rows.append(_t(cid, 5.2 * MS, 2.75 * MS, "1 thread beat, all parity (floor 2.67-2.73 ms)", "beat", "parity"))
    for cid in ("add.f64.16M.new", "add.f64.16M.out"):
        rows.append(_t(cid, 10.6 * MS, 6.0 * MS, "beat"))

    # ---- transposed access ----------------------------------------------------------------------
    rows.append(_t("transpose.f32.4096.copy", 3.8 * MS, 1.70 * MS, "1 thread beat, all parity (floor 1.62-1.68 ms)",
                   "beat", "parity"))
    rows.append(_t("transpose.f32.4096.T_copy", 7.0 * MS, 2.6 * MS, "beat"))
    for cid in ("transpose.f32.4096.add_aa", "transpose.f32.4096.add_aa_out"):
        rows.append(_t(cid, 4.0 * MS, 1.70 * MS, "1 thread beat, all parity", "beat", "parity"))
    for cid in ("transpose.f32.4096.add_aT", "transpose.f32.4096.add_aT_out"):
        rows.append(_t(cid, 10.5 * MS, 4.5 * MS, "beat",
                       t1_note="stretch 8 ms; also at most 2× NumPower's own regular-store a + a"))

    # ---- half precision -------------------------------------------------------------------------
    for cid in ("half.f16.1M.add", "half.f16.1M.add_out"):
        rows.append(_t(cid, 90 * US, 10 * US, "beat"))
    for cid in ("half.f16.1M.maximum", "half.f16.1M.maximum_out"):
        rows.append(_t(cid, 110 * US, 13 * US, "beat"))
    for cid in ("half.f16.1M.exp", "half.f16.1M.exp_out"):
        rows.append(_t(cid, 250 * US, 36 * US, "beat", t1_note="correctly rounded",
                       tall_note="30 µs where SMT is calibrated in"))
    rows.append(_t("half.f16.1M.sum", 35 * US, 4 * US, "beat"))
    rows.append(_t("half.f16.1M.max_reduce", 35 * US, 4 * US, "provisional (no floor probe yet)", "provisional"))
    rows.append(_t("half.f32.1M.maximum", 170 * US, 11 * US, "1 thread parity (L3 floor), all beat", "parity", "beat"))
    rows.append(_t("half.f32.1M.maximum_out", 160 * US, 11 * US, "1 thread parity (L3 floor), all beat",
                   "parity", "beat"))
    for cid in ("half.f32.1M.exp", "half.f32.1M.exp_out"):
        rows.append(_t(cid, 155 * US, 20 * US, "beat", t1_note="gate 160 µs, stretch 140 µs; at most 1 ulp",
                       tall_note="gate 23 µs"))
    rows.append(_t("half.f32.1M.sum", 50 * US, 4 * US, "beat"))
    rows.append(_t("half.f32.1M.max_reduce", 50 * US, 4 * US, "provisional (no floor probe yet)", "provisional"))

    # ---- axis sums ------------------------------------------------------------------------------
    rows.append(_t("sum_axis.f32.outer", 5.1 * MS, 1.8 * MS, "beat", t1_note="at most 2 u error"))
    rows.append(_t("sum_axis.f32.inner", 5.1 * MS, 1.75 * MS, "beat"))

    # ---- matmul ---------------------------------------------------------------------------------
    rows.append(_t("matmul.i32.256", 500 * US, 70 * US, "beat"))
    rows.append(_t("matmul.f32.256", 215 * US, 27 * US, "1 thread parity (floor: MKL at 96% of peak), all beat",
                   "parity", "beat", t1_note="through MKL loaded at run time"))
    rows.append(_t("matmul.f32.256", 225 * US, None, "1 thread loses at most 5% (physical)", "parity",
                   t1_note="NumPower's own deterministic kernel", title="matmul.f32.256 (own kernel)"))
    rows.append(_t("matmul_batched.f32.4096x8x8", 55 * US, 6 * US, "beat"))
    rows.append(_t("matmul_batched.f64.4096x8x8", 100 * US, 12 * US, "beat"))

    # ---- 8-operation chain ----------------------------------------------------------------------
    rows.append(_t("chain8.f32.1M.expr", 1.05 * MS, 95 * US, "beat", t1_note="eager"))
    rows.append(_t("chain8.f32.1M.out", 1.0 * MS, 82 * US, "parity (8-pass floor)", "parity"))
    rows.append(_t("chain8.f32.16M.expr", 37 * MS, 19.5 * MS, "beat", t1_note="eager"))
    rows.append(_t("chain8.f32.16M.out", 36 * MS, 19 * MS, "parity (8-pass floor)", "parity"))
    fused = "the same expression through NumPower's fused execution"
    rows.append(_t("chain8.f32.1M.fused", 300 * US, 30 * US, "beat (3-4× over PyTorch)", t1_note=fused,
                   compare=["chain8.f32.1M.expr", "chain8.f32.1M.out"]))
    rows.append(_t("chain8.f32.16M.fused", 8 * MS, 3.2 * MS, "beat (4-7× over PyTorch)", t1_note=fused,
                   compare=["chain8.f32.16M.expr", "chain8.f32.16M.out"]))
    return rows


TARGETS: Dict[str, List[Row]] = {
    "windows-x64-intel-core-i7-13700k": _windows_x64_i7_13700k(),
}

# Machine peaks measured with a separate probe program that is not part of the committed harness
# (the harness cannot reproduce them); the targets above were derived from them.
MEASURED_PEAKS: Dict[str, List[str]] = {
    "windows-x64-intel-core-i7-13700k": [
        "Memory is two channels of DDR5-4800, 76.8 GB/s in theory.",
        "Read-only DRAM bandwidth is 26.8-28.0 GB/s from one core and about 70-72 GB/s with 8 to 24 threads.",
        "A single-thread triad with non-temporal stores reaches about 40 GB/s, counting algorithmic bytes.",
        "L3 read bandwidth from one core is 91.7 GB/s.",
        "The float32 FMA peak is 163.6 GFLOP/s per performance core and about 1.85 TFLOP/s on all 8 "
        "performance and 8 efficiency cores.",
        "The int32 multiply-accumulate peak is 37.7 GMAC/s per performance core.",
        "A fork/join round trip of the probe's thread pool costs 0.42-0.97 µs.",
    ],
}
