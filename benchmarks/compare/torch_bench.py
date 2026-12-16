# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: benchmarks/README.md
# References: J. R. Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric
#             Predicates", Discrete Comput. Geom. 18, 1997 (exact summation; used through math.fsum)
"""Time PyTorch-CPU on the NumPower P0 baseline set (same cases and ids as numpy_bench.py).

PyTorch is run here only as a timed executable.
The numbers measure the performance goal; they never feed NumPower's specs, tests or code.

If PyTorch is not installed the script says so and exits with status 0 without writing results.

Memory columns: PyTorch's CPU allocator is not visible to tracemalloc, so this script asks the
PyTorch profiler (profile_memory=True) for the bytes each operator allocated during one call.

Usage:
  python benchmarks/compare/torch_bench.py                 # 1 thread, pinned (1-thread baselines)
  python benchmarks/compare/torch_bench.py --threads all   # PyTorch default threading (all-thread targets)
  python benchmarks/compare/torch_bench.py --session next  # a further session, written to <id>-torch[-threads-all]-sN.json
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import sys
from typing import Any, Dict, Iterator, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench_common as bc  # noqa: E402

SIZES = [("1K", 1 << 10), ("64K", 1 << 16), ("1M", 1 << 20), ("16M", 1 << 24)]
SIDE = 4096
SUM_COLS = 8

# Same chain as numpy_bench.py (defined by this harness).
CHAIN_EXPR = "((((((((a + b) * a) - b) * 0.5) + a) * b) - 1.0) * a)"
CHAIN_OUT = ("torch.add(a, b, out=t); torch.mul(t, a, out=t); torch.sub(t, b, out=t); "
             "torch.mul(t, 0.5, out=t); torch.add(t, a, out=t); torch.mul(t, b, out=t); "
             "torch.sub(t, 1.0, out=t); torch.mul(t, a, out=t)")


def build_cases(torch: Any, args: Any) -> List[bc.Case]:
    Case = bc.Case

    def uniform(shape: Any, dtype: Any, seed: int, lo: float = 1.0, hi: float = 2.0) -> Any:
        g = torch.Generator().manual_seed(seed)
        base = torch.float64 if dtype == torch.float64 else torch.float32
        if isinstance(shape, int):
            shape = (shape,)
        x = torch.rand(shape, generator=g, dtype=base) * (hi - lo) + lo
        return x.to(dtype)

    def ns(**kw: Any) -> Dict[str, Any]:
        d: Dict[str, Any] = {"torch": torch}
        d.update(kw)
        return d

    def name_of(dt: Any) -> str:
        return str(dt).replace("torch.", "")

    def size_of(dt: Any) -> int:
        return torch.empty((), dtype=dt).element_size()

    f32, f64, f16 = torch.float32, torch.float64, torch.float16
    cases: List[bc.Case] = []

    # ---- latency -------------------------------------------------------------------------------
    cases.append(Case("latency.loop_overhead", "latency", "empty statement: cost of the timing loop itself",
                      "pass", lambda: ns(), mem=False, expr=False))
    for dt, name in ((f64, "f64"), (f32, "f32")):
        cases.append(Case("latency.add.%s.1elem" % name, "latency", "a + b, 1-element tensors (new output)",
                          "a + b", (lambda dt=dt: ns(a=uniform(1, dt, 1), b=uniform(1, dt, 2))),
                          dtype=name_of(dt), shape=[1], n=1, elems=1))
    cases.append(Case("latency.add_out.f64.1elem", "latency", "torch.add(a, b, out=c), 1-element tensors",
                      "torch.add(a, b, out=c)",
                      lambda: ns(a=uniform(1, f64, 1), b=uniform(1, f64, 2), c=torch.zeros(1, dtype=f64)),
                      dtype="float64", shape=[1], n=1, elems=1))
    cases.append(Case("latency.add_scalar.f64.1elem", "latency", "a + 1.0, 1-element tensor and a Python float",
                      "a + 1.0", lambda: ns(a=uniform(1, f64, 1)), dtype="float64", shape=[1], n=1, elems=1))
    cases.append(Case("latency.sum.f64.0d.method", "latency", "x.sum() on a 0-d tensor",
                      "x.sum()", lambda: ns(x=torch.tensor(1.5, dtype=f64)), dtype="float64", shape=[], n=1, elems=1))
    cases.append(Case("latency.sum.f64.0d.func", "latency", "torch.sum(x) on a 0-d tensor",
                      "torch.sum(x)", lambda: ns(x=torch.tensor(1.5, dtype=f64)), dtype="float64", shape=[], n=1, elems=1))
    cases.append(Case("latency.sum.f64.1elem.method", "latency", "a.sum() on a 1-element tensor (0-d result)",
                      "a.sum()", lambda: ns(a=uniform(1, f64, 1)), dtype="float64", shape=[1], n=1, elems=1))
    cases.append(Case("latency.sum.f64.1elem.func", "latency", "torch.sum(a) on a 1-element tensor (0-d result)",
                      "torch.sum(a)", lambda: ns(a=uniform(1, f64, 1)), dtype="float64", shape=[1], n=1, elems=1))
    cases.append(Case("latency.view.f64.slice", "latency", "a[1:] on a 1000-element tensor (view creation)",
                      "a[1:]", lambda: ns(a=uniform(1000, f64, 1)), dtype="float64", shape=[1000], n=1000))
    # Same 2-D view cases as numpy_bench.py: views of a contiguous 32x32 float64 tensor.
    for vid, desc, stmt in (
        ("latency.view.f64.slice2d", "a[1:3, ::2] on a 32x32 tensor (two-axis subscript view)",
         "a[1:3, ::2]"),
        ("latency.view.f64.T", "a.T on a 32x32 tensor (transposed view)", "a.T"),
        ("latency.view.f64.reshape", "a.reshape(64, 16) on a contiguous 32x32 tensor (reshape view)",
         "a.reshape(64, 16)"),
    ):
        cases.append(Case(vid, "latency", desc, stmt, lambda: ns(a=uniform((32, 32), f64, 1)),
                          dtype="float64", shape=[32, 32], n=32 * 32))

    # ---- elementwise add -----------------------------------------------------------------------
    for dt, name in ((f32, "f32"), (f64, "f64")):
        item = size_of(dt)
        for label, n in SIZES:
            def setup(dt: Any = dt, n: int = n, out: bool = False) -> Dict[str, Any]:
                d = ns(a=uniform(n, dt, 1), b=uniform(n, dt, 2))
                if out:
                    d["c"] = torch.zeros(n, dtype=dt)
                return d
            cases.append(Case("add.%s.%s.new" % (name, label), "add", "a + b (new output each call)", "a + b",
                              setup, dtype=name_of(dt), shape=[n], n=n, bytes=3.0 * n * item, elems=n))
            cases.append(Case("add.%s.%s.out" % (name, label), "add", "torch.add(a, b, out=c) (preallocated output)",
                              "torch.add(a, b, out=c)", (lambda setup=setup: setup(out=True)),
                              dtype=name_of(dt), shape=[n], n=n, bytes=3.0 * n * item, elems=n))

    # ---- transposed access ---------------------------------------------------------------------
    n2 = SIDE * SIDE

    def tsetup() -> Dict[str, Any]:
        return ns(a=uniform((SIDE, SIDE), f32, 3), c=torch.zeros((SIDE, SIDE), dtype=f32))

    for cid, desc, stmt, nbytes in (
        ("transpose.f32.4096.copy", "a.clone(): contiguous copy", "a.clone()", 8.0 * n2),
        ("transpose.f32.4096.T_copy", "a.T.contiguous(): transposed copy (row-major result)", "a.T.contiguous()", 8.0 * n2),
        ("transpose.f32.4096.add_aa", "a + a (new output)", "a + a", 12.0 * n2),
        ("transpose.f32.4096.add_aT", "a + a.T (new output)", "a + a.T", 12.0 * n2),
        ("transpose.f32.4096.add_aa_out", "torch.add(a, a, out=c)", "torch.add(a, a, out=c)", 12.0 * n2),
        ("transpose.f32.4096.add_aT_out", "torch.add(a, a.T, out=c)", "torch.add(a, a.T, out=c)", 12.0 * n2),
    ):
        cases.append(Case(cid, "transpose", desc, stmt, tsetup, dtype="float32", shape=[SIDE, SIDE], n=n2,
                          bytes=nbytes, elems=n2))

    # ---- half precision (same input range as numpy_bench.py) -----------------------------------
    nh = 1 << 20
    for dt, name in ((f16, "f16"), (f32, "f32")):
        item = size_of(dt)

        def hsetup(dt: Any = dt) -> Dict[str, Any]:
            return ns(a=uniform(nh, dt, 4, 1.0 / 32, 1.0 / 16), b=uniform(nh, dt, 5, 1.0 / 32, 1.0 / 16),
                      c=torch.zeros(nh, dtype=dt))

        # 'maximum' is the elementwise maximum of two tensors; 'max_reduce' is the reduction a.max().
        for op, stmt, nbytes in (("add", "a + b", 3 * nh * item), ("maximum", "torch.maximum(a, b)", 3 * nh * item),
                                 ("exp", "torch.exp(a)", 2 * nh * item), ("sum", "a.sum()", nh * item),
                                 ("max_reduce", "a.max()", nh * item),
                                 ("add_out", "torch.add(a, b, out=c)", 3 * nh * item),
                                 ("maximum_out", "torch.maximum(a, b, out=c)", 3 * nh * item),
                                 ("exp_out", "torch.exp(a, out=c)", 2 * nh * item)):
            cases.append(Case("half.%s.1M.%s" % (name, op), "half",
                              "%s on 1M %s values in [1/32, 1/16)" % (stmt, name_of(dt)),
                              stmt, hsetup, dtype=name_of(dt), shape=[nh], n=nh, bytes=float(nbytes), elems=nh))

    # ---- outer-axis versus contiguous-axis sum (timing) ----------------------------------------
    rows = args.sum_rows

    def ssetup() -> Dict[str, Any]:
        a = torch.rand((rows, SUM_COLS), generator=torch.Generator().manual_seed(6), dtype=f32)
        return ns(a=a, b=a.T.contiguous())

    cases.append(Case("sum_axis.f32.outer", "sum_axis", "a.sum(dim=0), a is (%d, %d) row-major: outer axis" % (rows, SUM_COLS),
                      "a.sum(dim=0)", ssetup, dtype="float32", shape=[rows, SUM_COLS], n=rows * SUM_COLS,
                      bytes=4.0 * rows * SUM_COLS, elems=rows * SUM_COLS))
    cases.append(Case("sum_axis.f32.inner", "sum_axis", "b.sum(dim=1), b is (%d, %d) row-major: contiguous axis" % (SUM_COLS, rows),
                      "b.sum(dim=1)", ssetup, dtype="float32", shape=[SUM_COLS, rows], n=rows * SUM_COLS,
                      bytes=4.0 * rows * SUM_COLS, elems=rows * SUM_COLS))

    # ---- matmul --------------------------------------------------------------------------------
    def isetup() -> Dict[str, Any]:
        g = torch.Generator().manual_seed(7)
        return ns(a=torch.randint(-8, 8, (256, 256), generator=g, dtype=torch.int32),
                  b=torch.randint(-8, 8, (256, 256), generator=g, dtype=torch.int32))

    cases.append(Case("matmul.i32.256", "matmul", "a @ b, int32 256x256", "a @ b", isetup, dtype="int32",
                      shape=[256, 256], n=256 * 256, flops=2.0 * 256 ** 3))
    cases.append(Case("matmul.f32.256", "matmul", "a @ b, float32 256x256", "a @ b",
                      lambda: ns(a=uniform((256, 256), f32, 8), b=uniform((256, 256), f32, 9)),
                      dtype="float32", shape=[256, 256], n=256 * 256, flops=2.0 * 256 ** 3))
    nb = 4096
    for dt, name in ((f32, "f32"), (f64, "f64")):
        cases.append(Case("matmul_batched.%s.4096x8x8" % name, "matmul",
                          "a @ b, %d batches of 8x8 %s" % (nb, name_of(dt)), "a @ b",
                          (lambda dt=dt: ns(a=uniform((nb, 8, 8), dt, 10), b=uniform((nb, 8, 8), dt, 11))),
                          dtype=name_of(dt), shape=[nb, 8, 8], n=nb * 64, flops=2.0 * 8 ** 3 * nb))

    # ---- 8-operation chain ---------------------------------------------------------------------
    for label, n in (("1M", 1 << 20), ("16M", 1 << 24)):
        def csetup(n: int = n) -> Dict[str, Any]:
            return ns(a=uniform(n, f32, 12), b=uniform(n, f32, 13), t=torch.zeros(n, dtype=f32))

        eager_bytes = 88.0 * n
        cases.append(Case("chain8.f32.%s.expr" % label, "chain8", "8-op chain as one expression (temporaries)",
                          CHAIN_EXPR, csetup, dtype="float32", shape=[n], n=n, bytes=eager_bytes, elems=n,
                          note="fused lower bound: 12 bytes per element (read a and b, write the result)"))
        cases.append(Case("chain8.f32.%s.out" % label, "chain8", "8-op chain with out= into one preallocated buffer",
                          CHAIN_OUT, csetup, dtype="float32", shape=[n], n=n, bytes=eager_bytes, elems=n,
                          expr=False))
    return cases


def sum_accuracy(torch: Any, rows: int) -> List[Dict[str, Any]]:
    a = torch.rand((rows, SUM_COLS), generator=torch.Generator().manual_seed(6), dtype=torch.float32)
    outer = a.sum(dim=0)
    inner = a.T.contiguous().sum(dim=1)
    ref = [math.fsum(a[:, j].tolist()) for j in range(SUM_COLS)]
    unit = 2.0 ** -24

    def rel(values: Any) -> List[float]:
        return [abs(float(values[j]) - ref[j]) / abs(ref[j]) for j in range(SUM_COLS)]

    out: List[Dict[str, Any]] = []
    for cid, desc, errs in (
        ("sum_axis.f32.outer", "a.sum(dim=0): float32 result, outer (strided) axis", rel(outer)),
        ("sum_axis.f32.inner", "a.T.contiguous().sum(dim=1): float32 result, contiguous axis", rel(inner)),
    ):
        out.append({
            "id": cid, "desc": desc, "rows": rows, "cols": SUM_COLS, "dtype": "float32",
            "data": "uniform [0, 1), torch.Generator seed 6",
            "reference": "math.fsum of the float32 values (exactly rounded double)",
            "rel_err_max": max(errs), "rel_err_mean": sum(errs) / len(errs),
            "rel_err_max_in_u": max(errs) / unit, "unit_roundoff": unit,
        })
    o, i = out[0]["rel_err_max"], out[1]["rel_err_max"]
    out[0]["outer_over_inner"] = (o / i) if i > 0 else None
    return out


@contextlib.contextmanager
def _quiet_stderr() -> Iterator[None]:
    """Silence native stderr output (the profiler logs start/stop lines) for the duration."""
    try:
        fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        yield
        return
    sys.stderr.flush()
    saved = os.dup(fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fd)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, fd)
        os.close(saved)
        os.close(devnull)


def torch_memory(torch: Any, case: bc.Case, ns: Dict[str, Any]) -> Dict[str, Any]:
    """Allocation figures for one call from the PyTorch profiler (profile_memory=True).

    The profiler attributes each allocation to the operator that made it (self_cpu_memory_usage of
    the op event) and reports frees not tied to an operator as "[memory]" events. Summing the self
    figures of all events in start-time order gives the running total; its maximum is peak_bytes.
    alloc_ops counts events with a positive self figure: a lower bound on the allocation count
    (one operator could allocate more than one block).
    """
    try:
        from torch.profiler import ProfilerActivity, profile

        code = compile("_nd_result = (%s)" % case.stmt if case.expr else case.stmt, "<bench-mem>", "exec")
        exec(code, ns)
        ns.pop("_nd_result", None)
        with _quiet_stderr():
            with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=False) as prof:
                exec(code, ns)
            events = list(prof.events())
        ns.pop("_nd_result", None)
        events.sort(key=lambda e: getattr(getattr(e, "time_range", None), "start", 0))
        alloc_ops = 0
        alloc_bytes = 0
        cur = 0
        peak = 0
        for e in events:
            b = int(getattr(e, "self_cpu_memory_usage", 0) or 0)
            if b > 0:
                alloc_ops += 1
                alloc_bytes += b
            cur += b
            peak = max(peak, cur)
        return {"alloc_ops": alloc_ops, "alloc_bytes": alloc_bytes, "peak_bytes": peak, "net_bytes": cur,
                "source": "torch.profiler profile_memory, self_cpu_memory_usage per event"}
    except Exception as exc:
        return {"error": "%s: %s" % (type(exc).__name__, exc)}


def summarize_torch(torch: Any) -> Dict[str, Any]:
    info: Dict[str, Any] = {"num_threads": torch.get_num_threads()}
    for key, fn in (("num_interop_threads", lambda: torch.get_num_interop_threads()),
                    ("cpu_capability", lambda: torch.backends.cpu.get_cpu_capability()),
                    ("mkldnn", lambda: torch.backends.mkldnn.is_available()),
                    ("openmp", lambda: torch.backends.openmp.is_available()),
                    ("mkl", lambda: torch.backends.mkl.is_available())):
        try:
            info[key] = fn()
        except Exception:
            info[key] = None
    try:
        text = torch.__config__.show()
        keep = ("BLAS_INFO", "LAPACK_INFO", "CPU capability", "OpenMP", "oneDNN", "MKL", "USE_OPENMP", "USE_MKLDNN")
        info["config_lines"] = [ln.strip() for ln in text.splitlines() if any(k in ln for k in keep)][:20]
    except Exception:
        info["config_lines"] = None
    return info


def main(argv: Optional[List[str]] = None) -> int:
    parser = bc.common_arg_parser("Time PyTorch-CPU on the NumPower P0 baseline set (see benchmarks/README.md).")
    parser.add_argument("--sum-rows", type=int, default=None,
                        help="rows of the tall float32 array for the axis-sum cases (default 4194304; --quick 262144)")
    args = bc.finalize_args(parser.parse_args(argv))
    if args.sum_rows is None:
        args.sum_rows = (1 << 18) if args.quick else (1 << 22)

    if importlib.util.find_spec("torch") is None:
        sys.stderr.write(
            "torch_bench.py: PyTorch is not installed, so the PyTorch-CPU baselines were skipped "
            "(no result file written).\n"
            "Install the CPU build in a virtual environment, for example:\n"
            "  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
            "and run this script again.\n")
        return 0

    env = bc.apply_thread_env(args.threads)
    pin = bc.setup_pinning(args)

    import torch  # imported after the thread variables are set

    if args.threads != "all":
        torch.set_num_threads(int(args.threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # only allowed before any parallel work has started

    cases = build_cases(torch, args)
    if args.list:
        for c in cases:
            print(c.id)
        return 0

    started = bc.utc_now()
    machine = bc.machine_info()
    out = bc.output_path(args, machine["machine_id"], "torch")
    print("PyTorch %s on %s (%s)" % (torch.__version__, machine["machine_id"], machine["cpu_brand"]))
    print("threads %s (torch.get_num_threads() = %d), %s, session %d\n" % (
        args.threads, torch.get_num_threads(), pin["note"], args.session))

    with torch.inference_mode():
        def mem_probe(case: bc.Case, ns: Dict[str, Any]) -> Dict[str, Any]:
            return torch_memory(torch, case, ns)

        results = bc.run_cases(cases, args, None if args.no_mem else mem_probe)

        accuracy: List[Dict[str, Any]] = []
        if not args.only or "sum_axis" in args.only or "accuracy" in args.only:
            print("\naccuracy: float32 axis sums against math.fsum (%d x %d)" % (args.sum_rows, SUM_COLS))
            accuracy = sum_accuracy(torch, args.sum_rows)
            for a in accuracy:
                print("  %-32s max rel err %.3e (%.1f u)" % (a["id"], a["rel_err_max"], a["rel_err_max_in_u"]))

    settings = bc.settings_dict(args, pin, env)
    settings["sum_rows"] = args.sum_rows
    settings["inference_mode"] = True
    doc = {
        "schema": bc.SCHEMA,
        "tool": "torch_bench.py",
        "kind": "torch",
        "started_utc": started,
        "finished_utc": bc.utc_now(),
        "machine": machine,
        "library": {"name": "torch", "version": str(torch.__version__), "config": summarize_torch(torch)},
        "settings": settings,
        "definitions": {"chain8_expr": CHAIN_EXPR, "chain8_out": CHAIN_OUT},
        "notes": [
            "min_ns is the fastest of N samples; each sample repeats the statement 'inner' times inside timeit's loop.",
            "Per-call times include the interpreter loop overhead reported by latency.loop_overhead.",
            "bytes counts bytes read plus bytes written by the algorithm; gbps = bytes / min_ns.",
            "mem comes from torch.profiler(profile_memory=True) over one call (tracemalloc cannot see PyTorch's "
            "CPU allocator): peak_bytes is the running maximum of per-event self memory, alloc_ops the number of "
            "events that allocated (a lower bound on allocations).",
        ],
        "results": results,
        "accuracy": accuracy,
    }
    bc.write_json(out, doc)
    print("\nwrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
