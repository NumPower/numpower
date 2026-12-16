# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: benchmarks/README.md
# References: J. R. Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric
#             Predicates", Discrete Comput. Geom. 18, 1997 (exact summation; used through math.fsum)
"""Time NumPy 2.4.x on the NumPower P0 baseline set.

NumPy is run here only as a timed executable.
The numbers measure the performance goal; they never feed NumPower's specs, tests or code.

Baselines (benchmarks/README.md, "What is measured"):
  latency    1-element add, 0-d sum, view creation (a[1:]; a[1:3, ::2], a.T and a.reshape on 32x32)
             and the timing loop's own overhead
  add        1K / 64K / 1M / 16M float32 and float64 add, new output versus out=
  transpose  4096x4096 float32: a.copy() versus a.T.copy(); a + a versus a + a.T
  half       float16 add / maximum (elementwise) / exp / sum / max (reduction, a.max()) at 1M, with
             float32 counterparts for the ratio
  sum_axis   float32 sum over the outer axis of a tall array versus the contiguous axis
             (timing here; relative error against math.fsum in the "accuracy" section)
  matmul     int32 256x256, float32 256x256 (BLAS context), batched 8x8 (4096 batches)
  chain8     an 8-operation float32 elementwise chain at 1M and 16M, as an expression and with out=

Usage:
  python benchmarks/compare/numpy_bench.py                 # full run, writes benchmarks/results/<id>-numpy.json
  python benchmarks/compare/numpy_bench.py --quick         # smoke test
  python benchmarks/compare/numpy_bench.py --threads all   # library default threading (BLAS-backed cases)
  python benchmarks/compare/numpy_bench.py --session next  # a further session, written to <id>-numpy-sN.json
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench_common as bc  # noqa: E402

SEED = 20260001
SIZES = [("1K", 1 << 10), ("64K", 1 << 16), ("1M", 1 << 20), ("16M", 1 << 24)]
SIDE = 4096
SUM_COLS = 8

# The 8-operation chain is defined by this harness (the spec names "an 8-op f32 chain" without
# fixing the operations). Two array inputs, Python float scalars (they keep float32), six
# array-array and two array-scalar operations.
CHAIN_EXPR = "((((((((a + b) * a) - b) * 0.5) + a) * b) - 1.0) * a)"
CHAIN_OUT = ("np.add(a, b, out=t); np.multiply(t, a, out=t); np.subtract(t, b, out=t); "
             "np.multiply(t, 0.5, out=t); np.add(t, a, out=t); np.multiply(t, b, out=t); "
             "np.subtract(t, 1.0, out=t); np.multiply(t, a, out=t)")


def build_cases(np: Any, args: Any) -> List[bc.Case]:
    Case = bc.Case

    def uniform(shape: Any, dtype: Any, seed: int, lo: float = 1.0, hi: float = 2.0) -> Any:
        rng = np.random.default_rng(seed)
        base = np.float64 if dtype == np.float64 else np.float32
        x = rng.random(shape, dtype=base)
        x = (lo + (hi - lo) * x).astype(dtype, copy=False)
        return x

    def ns(**kw: Any) -> Dict[str, Any]:
        d: Dict[str, Any] = {"np": np}
        d.update(kw)
        return d

    cases: List[bc.Case] = []

    # ---- latency -------------------------------------------------------------------------------
    cases.append(Case("latency.loop_overhead", "latency", "empty statement: cost of the timing loop itself",
                      "pass", lambda: ns(), mem=False, expr=False))
    for dt, name in ((np.float64, "f64"), (np.float32, "f32")):
        cases.append(Case("latency.add.%s.1elem" % name, "latency", "a + b, 1-element arrays (new output)",
                          "a + b", (lambda dt=dt: ns(a=uniform(1, dt, 1), b=uniform(1, dt, 2))),
                          dtype=np.dtype(dt).name, shape=[1], n=1, elems=1))
    cases.append(Case("latency.add_out.f64.1elem", "latency", "np.add(a, b, out=c), 1-element arrays",
                      "np.add(a, b, out=c)",
                      lambda: ns(a=uniform(1, np.float64, 1), b=uniform(1, np.float64, 2), c=np.zeros(1)),
                      dtype="float64", shape=[1], n=1, elems=1))
    cases.append(Case("latency.add_scalar.f64.1elem", "latency", "a + 1.0, 1-element array and a Python float",
                      "a + 1.0", lambda: ns(a=uniform(1, np.float64, 1)), dtype="float64", shape=[1], n=1, elems=1))
    cases.append(Case("latency.sum.f64.0d.method", "latency", "x.sum() on a 0-d array",
                      "x.sum()", lambda: ns(x=np.array(1.5)), dtype="float64", shape=[], n=1, elems=1))
    cases.append(Case("latency.sum.f64.0d.func", "latency", "np.sum(x) on a 0-d array",
                      "np.sum(x)", lambda: ns(x=np.array(1.5)), dtype="float64", shape=[], n=1, elems=1))
    cases.append(Case("latency.sum.f64.1elem.method", "latency", "a.sum() on a 1-element array (0-d result)",
                      "a.sum()", lambda: ns(a=uniform(1, np.float64, 1)), dtype="float64", shape=[1], n=1, elems=1))
    cases.append(Case("latency.sum.f64.1elem.func", "latency", "np.sum(a) on a 1-element array (0-d result)",
                      "np.sum(a)", lambda: ns(a=uniform(1, np.float64, 1)), dtype="float64", shape=[1], n=1, elems=1))
    cases.append(Case("latency.view.f64.slice", "latency", "a[1:] on a 1000-element array (view creation)",
                      "a[1:]", lambda: ns(a=uniform(1000, np.float64, 1)), dtype="float64", shape=[1000], n=1000))
    # The plan's view-creation reference (~145 ns) does not name the operation, so views are also
    # timed on a 2-D array: a two-axis subscript (the form of the new API's string offsets), a transpose
    # and a reshape. All three return views of a contiguous 32x32 float64 array.
    for vid, desc, stmt in (
        ("latency.view.f64.slice2d", "a[1:3, ::2] on a 32x32 array (two-axis subscript view)",
         "a[1:3, ::2]"),
        ("latency.view.f64.T", "a.T on a 32x32 array (transposed view)", "a.T"),
        ("latency.view.f64.reshape", "a.reshape(64, 16) on a contiguous 32x32 array (reshape view)",
         "a.reshape(64, 16)"),
    ):
        cases.append(Case(vid, "latency", desc, stmt, lambda: ns(a=uniform((32, 32), np.float64, 1)),
                          dtype="float64", shape=[32, 32], n=32 * 32))

    # ---- elementwise add -----------------------------------------------------------------------
    for dt, name in ((np.float32, "f32"), (np.float64, "f64")):
        item = np.dtype(dt).itemsize
        for label, n in SIZES:
            def setup(dt: Any = dt, n: int = n, out: bool = False) -> Dict[str, Any]:
                d = ns(a=uniform(n, dt, 1), b=uniform(n, dt, 2))
                if out:
                    d["c"] = np.zeros(n, dtype=dt)
                return d
            cases.append(Case("add.%s.%s.new" % (name, label), "add", "a + b (new output each call)", "a + b",
                              setup, dtype=np.dtype(dt).name, shape=[n], n=n, bytes=3.0 * n * item, elems=n))
            cases.append(Case("add.%s.%s.out" % (name, label), "add", "np.add(a, b, out=c) (preallocated output)",
                              "np.add(a, b, out=c)", (lambda setup=setup: setup(out=True)),
                              dtype=np.dtype(dt).name, shape=[n], n=n, bytes=3.0 * n * item, elems=n))

    # ---- transposed access ---------------------------------------------------------------------
    n2 = SIDE * SIDE

    def tsetup() -> Dict[str, Any]:
        return ns(a=uniform((SIDE, SIDE), np.float32, 3), c=np.zeros((SIDE, SIDE), dtype=np.float32))

    shape2 = [SIDE, SIDE]
    for cid, desc, stmt, nbytes in (
        ("transpose.f32.4096.copy", "a.copy(): contiguous copy", "a.copy()", 8.0 * n2),
        ("transpose.f32.4096.T_copy", "a.T.copy(): transposed copy (C-order result)", "a.T.copy()", 8.0 * n2),
        ("transpose.f32.4096.add_aa", "a + a (new output)", "a + a", 12.0 * n2),
        ("transpose.f32.4096.add_aT", "a + a.T (new output)", "a + a.T", 12.0 * n2),
        ("transpose.f32.4096.add_aa_out", "np.add(a, a, out=c)", "np.add(a, a, out=c)", 12.0 * n2),
        ("transpose.f32.4096.add_aT_out", "np.add(a, a.T, out=c)", "np.add(a, a.T, out=c)", 12.0 * n2),
    ):
        cases.append(Case(cid, "transpose", desc, stmt, tsetup, dtype="float32", shape=shape2, n=n2,
                          bytes=nbytes, elems=n2))

    # ---- half precision ------------------------------------------------------------------------
    # Inputs in [1/32, 1/16): all normal in float16, and the sum of 1M of them (about 49K) stays
    # below the float16 maximum (65504), so no case overflows.
    nh = 1 << 20
    for dt, name in ((np.float16, "f16"), (np.float32, "f32")):
        item = np.dtype(dt).itemsize

        def hsetup(dt: Any = dt) -> Dict[str, Any]:
            return ns(a=uniform(nh, dt, 4, 1.0 / 32, 1.0 / 16), b=uniform(nh, dt, 5, 1.0 / 32, 1.0 / 16),
                      c=np.zeros(nh, dtype=dt))

        # 'maximum' is the elementwise maximum of two arrays; 'max_reduce' is the reduction a.max().
        for op, stmt, nbytes in (("add", "a + b", 3 * nh * item), ("maximum", "np.maximum(a, b)", 3 * nh * item),
                                 ("exp", "np.exp(a)", 2 * nh * item), ("sum", "a.sum()", nh * item),
                                 ("max_reduce", "a.max()", nh * item),
                                 ("add_out", "np.add(a, b, out=c)", 3 * nh * item),
                                 ("maximum_out", "np.maximum(a, b, out=c)", 3 * nh * item),
                                 ("exp_out", "np.exp(a, out=c)", 2 * nh * item)):
            cases.append(Case("half.%s.1M.%s" % (name, op), "half",
                              "%s on 1M %s values in [1/32, 1/16)" % (stmt, np.dtype(dt).name),
                              stmt, hsetup, dtype=np.dtype(dt).name, shape=[nh], n=nh, bytes=float(nbytes), elems=nh))

    # ---- outer-axis versus contiguous-axis sum (timing) ----------------------------------------
    rows = args.sum_rows

    def ssetup() -> Dict[str, Any]:
        a = np.random.default_rng(6).random((rows, SUM_COLS), dtype=np.float32)
        return ns(a=a, b=np.ascontiguousarray(a.T))

    cases.append(Case("sum_axis.f32.outer", "sum_axis", "a.sum(axis=0), a is (%d, %d) C-order: outer axis" % (rows, SUM_COLS),
                      "a.sum(axis=0)", ssetup, dtype="float32", shape=[rows, SUM_COLS], n=rows * SUM_COLS,
                      bytes=4.0 * rows * SUM_COLS, elems=rows * SUM_COLS))
    cases.append(Case("sum_axis.f32.inner", "sum_axis", "b.sum(axis=1), b is (%d, %d) C-order: contiguous axis" % (SUM_COLS, rows),
                      "b.sum(axis=1)", ssetup, dtype="float32", shape=[SUM_COLS, rows], n=rows * SUM_COLS,
                      bytes=4.0 * rows * SUM_COLS, elems=rows * SUM_COLS))

    # ---- matmul --------------------------------------------------------------------------------
    def isetup() -> Dict[str, Any]:
        rng = np.random.default_rng(7)
        return ns(a=rng.integers(-8, 8, (256, 256), dtype=np.int32), b=rng.integers(-8, 8, (256, 256), dtype=np.int32))

    cases.append(Case("matmul.i32.256", "matmul", "a @ b, int32 256x256", "a @ b", isetup, dtype="int32",
                      shape=[256, 256], n=256 * 256, flops=2.0 * 256 ** 3))
    cases.append(Case("matmul.f32.256", "matmul", "a @ b, float32 256x256 (BLAS; context for the int32 gap)", "a @ b",
                      lambda: ns(a=uniform((256, 256), np.float32, 8), b=uniform((256, 256), np.float32, 9)),
                      dtype="float32", shape=[256, 256], n=256 * 256, flops=2.0 * 256 ** 3))
    nb = 4096
    for dt, name in ((np.float32, "f32"), (np.float64, "f64")):
        cases.append(Case("matmul_batched.%s.4096x8x8" % name, "matmul",
                          "a @ b, %d batches of 8x8 %s" % (nb, np.dtype(dt).name), "a @ b",
                          (lambda dt=dt: ns(a=uniform((nb, 8, 8), dt, 10), b=uniform((nb, 8, 8), dt, 11))),
                          dtype=np.dtype(dt).name, shape=[nb, 8, 8], n=nb * 64, flops=2.0 * 8 ** 3 * nb))

    # ---- 8-operation chain ---------------------------------------------------------------------
    for label, n in (("1M", 1 << 20), ("16M", 1 << 24)):
        def csetup(n: int = n) -> Dict[str, Any]:
            return ns(a=uniform(n, np.float32, 12), b=uniform(n, np.float32, 13), t=np.zeros(n, dtype=np.float32))

        eager_bytes = 88.0 * n  # six array-array ops at 12 B/elem, two array-scalar ops at 8 B/elem
        cases.append(Case("chain8.f32.%s.expr" % label, "chain8", "8-op chain as one expression (temporaries)",
                          CHAIN_EXPR, csetup, dtype="float32", shape=[n], n=n, bytes=eager_bytes, elems=n,
                          note="fused lower bound: 12 bytes per element (read a and b, write the result)"))
        cases.append(Case("chain8.f32.%s.out" % label, "chain8", "8-op chain with out= into one preallocated buffer",
                          CHAIN_OUT, csetup, dtype="float32", shape=[n], n=n, bytes=eager_bytes, elems=n,
                          expr=False))
    return cases


def sum_accuracy(np: Any, rows: int) -> List[Dict[str, Any]]:
    """Relative error of float32 sums over the outer and the contiguous axis versus math.fsum."""
    rng = np.random.default_rng(6)
    a = rng.random((rows, SUM_COLS), dtype=np.float32)  # values in [0, 1): no cancellation
    outer = a.sum(axis=0)
    inner = np.ascontiguousarray(a.T).sum(axis=1)
    wide = a.sum(axis=0, dtype=np.float64)
    ref = [math.fsum(a[:, j].tolist()) for j in range(SUM_COLS)]
    unit = 2.0 ** -24  # float32 unit roundoff

    def rel(values: Any) -> List[float]:
        return [abs(float(values[j]) - ref[j]) / abs(ref[j]) for j in range(SUM_COLS)]

    out: List[Dict[str, Any]] = []
    for cid, desc, errs in (
        ("sum_axis.f32.outer", "a.sum(axis=0): float32 result, outer (strided) axis", rel(outer)),
        ("sum_axis.f32.inner", "ascontiguousarray(a.T).sum(axis=1): float32 result, contiguous axis", rel(inner)),
        ("sum_axis.f32.outer.dtype_f64", "a.sum(axis=0, dtype=float64): context", rel(wide)),
    ):
        out.append({
            "id": cid, "desc": desc, "rows": rows, "cols": SUM_COLS, "dtype": "float32",
            "data": "uniform [0, 1), numpy default_rng(6)",
            "reference": "math.fsum of the float32 values (exactly rounded double)",
            "rel_err_max": max(errs), "rel_err_mean": sum(errs) / len(errs),
            "rel_err_max_in_u": max(errs) / unit, "unit_roundoff": unit,
        })
    o, i = out[0]["rel_err_max"], out[1]["rel_err_max"]
    out[0]["outer_over_inner"] = (o / i) if i > 0 else None
    return out


def summarize_config(np: Any) -> Dict[str, Any]:
    """BLAS/LAPACK and SIMD summary from numpy.show_config(mode='dicts'); paths are left out."""
    try:
        cfg = np.show_config(mode="dicts")
    except Exception as exc:  # older or unusual builds
        return {"error": "%s: %s" % (type(exc).__name__, exc)}
    deps = cfg.get("Build Dependencies", {}) or {}
    out: Dict[str, Any] = {}
    for key in ("blas", "lapack"):
        d = deps.get(key) or {}
        out[key] = {k: d.get(k) for k in ("name", "version", "openblas configuration") if d.get(k) is not None}
    simd = cfg.get("SIMD Extensions", {}) or {}
    out["simd_baseline"] = simd.get("baseline")
    out["simd_found"] = simd.get("found")
    out["simd_not_found"] = simd.get("not found")
    comp = (cfg.get("Compilers", {}) or {}).get("c", {}) or {}
    out["c_compiler"] = "%s %s" % (comp.get("name", "?"), comp.get("version", "?"))
    return out


def main(argv: Any = None) -> int:
    parser = bc.common_arg_parser("Time NumPy on the NumPower P0 baseline set (see benchmarks/README.md).")
    parser.add_argument("--sum-rows", type=int, default=None,
                        help="rows of the tall float32 array for the axis-sum cases (default 4194304; --quick 262144)")
    args = bc.finalize_args(parser.parse_args(argv))
    if args.sum_rows is None:
        args.sum_rows = (1 << 18) if args.quick else (1 << 22)

    env = bc.apply_thread_env(args.threads)
    pin = bc.setup_pinning(args)

    import numpy as np  # imported after the thread variables are set

    cases = build_cases(np, args)
    if args.list:
        for c in cases:
            print(c.id)
        return 0

    started = bc.utc_now()
    machine = bc.machine_info()
    out = bc.output_path(args, machine["machine_id"], "numpy")
    domain = getattr(np.lib, "tracemalloc_domain", None)
    version_note = None if np.__version__.startswith("2.4.") else (
        "baselines are specified for NumPy 2.4.x; this run used %s" % np.__version__)

    print("NumPy %s on %s (%s)" % (np.__version__, machine["machine_id"], machine["cpu_brand"]))
    print("threads %s, %s, session %d" % (args.threads, pin["note"], args.session))
    if version_note:
        print("warning: " + version_note)
    print()

    def mem_probe(case: bc.Case, ns: Dict[str, Any]) -> Dict[str, Any]:
        return bc.measure_memory(case.stmt, case.expr, ns, domain)

    results = bc.run_cases(cases, args, None if args.no_mem else mem_probe)

    accuracy: List[Dict[str, Any]] = []
    if not args.only or "sum_axis" in args.only or "accuracy" in args.only:
        print("\naccuracy: float32 axis sums against math.fsum (%d x %d)" % (args.sum_rows, SUM_COLS))
        accuracy = sum_accuracy(np, args.sum_rows)
        for a in accuracy:
            print("  %-32s max rel err %.3e (%.1f u)" % (a["id"], a["rel_err_max"], a["rel_err_max_in_u"]))

    settings = bc.settings_dict(args, pin, env)
    settings["tracemalloc_domain"] = domain
    settings["sum_rows"] = args.sum_rows
    doc = {
        "schema": bc.SCHEMA,
        "tool": "numpy_bench.py",
        "kind": "numpy",
        "started_utc": started,
        "finished_utc": bc.utc_now(),
        "machine": machine,
        "library": {"name": "numpy", "version": np.__version__, "version_note": version_note,
                    "config": summarize_config(np)},
        "settings": settings,
        "definitions": {"chain8_expr": CHAIN_EXPR, "chain8_out": CHAIN_OUT},
        "notes": [
            "min_ns is the fastest of N samples; each sample repeats the statement 'inner' times inside timeit's loop.",
            "Per-call times include the interpreter loop overhead reported by latency.loop_overhead.",
            "bytes counts bytes read plus bytes written by the algorithm; gbps = bytes / min_ns.",
            "mem.peak_bytes: traced peak above the pre-call level during one call (all tracemalloc domains). "
            "mem.live_blocks/live_bytes: NumPy data blocks still alive after the call (the result). "
            "tracemalloc cannot count blocks allocated and freed inside one call.",
        ],
        "results": results,
        "accuracy": accuracy,
    }
    bc.write_json(out, doc)
    print("\nwrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
