# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: benchmarks/README.md
# References: none
"""Build benchmarks/results/BASELINE.md from the JSON result files in benchmarks/results/.

  python benchmarks/compare/report.py            # rewrite BASELINE.md
  python benchmarks/compare/report.py --check    # exit 1 if BASELINE.md is out of date

Every machine with result files gets its own section: machine description, the headline
table, the NumPower targets with their status, every NumPy / PyTorch case, the accuracy
measurements, the C calibration and an appendix with every measurement session. Baselines that
are still missing (machines, PyTorch, PHP-level runs) are listed at the top.

A machine can have several sessions per library and thread setting (one JSON file each, see
benchmarks/README.md). Every competitor figure is the best (minimum) time over the compatible
sessions: a case's record from a later session is merged only when its library, element count,
shape, dtype, thread setting and pinning match the case's reference (oldest) session; excluded
records are listed as warnings in the appendix. Smoke-test files (settings.quick true) are skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import targets as tg  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_NAME = "BASELINE.md"

BEAT_MARGIN = 0.05    # "beat": the target is at least 5% below the best competitor time
PARITY_MARGIN = 0.05  # "parity" rows may be up to 5% above the best competitor time
SPREAD_NOTE = 1.10    # cases whose session mins differ by more than 10% are listed in the appendix
SESSION_RE = re.compile(r"-s(\d+)\.json$")
LIB_LABEL = {"numpy": "NumPy", "torch": "PyTorch"}

Doc = Dict[str, Any]
Docs = List[Doc]

TARGET_CLASSES = [
    ("linux-x64-avx2", "Linux x86-64, AVX2"),
    ("linux-x64-avx512", "Linux x86-64, AVX-512"),
    ("macos-arm64", "macOS arm64 (Apple silicon)"),
    ("linux-arm64-sve", "Linux arm64 with SVE"),
    ("windows-x64", "Windows x64"),
]

# ------------------------------------------------------------------------------------------------
# Formatting
# ------------------------------------------------------------------------------------------------


def ftime(ns: Optional[float]) -> str:
    if ns is None or not isinstance(ns, (int, float)) or not math.isfinite(ns):
        return "-"
    if ns < 1e3:
        return "%.0f ns" % ns if ns >= 100 else "%.1f ns" % ns
    if ns < 1e6:
        return "%.1f µs" % (ns / 1e3) if ns >= 1e4 else "%.2f µs" % (ns / 1e3)
    if ns < 1e9:
        return "%.1f ms" % (ns / 1e6) if ns >= 1e7 else "%.2f ms" % (ns / 1e6)
    return "%.2f s" % (ns / 1e9)


def fnum(v: Optional[float], digits: int = 2) -> str:
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
        return "-"
    return ("%%.%df" % digits) % v


def fbytes(b: Optional[float]) -> str:
    if b is None or not isinstance(b, (int, float)):
        return "-"
    if b >= 2 ** 20:
        return "%.1f MiB" % (b / 2 ** 20)
    if b >= 2 ** 10:
        return "%.1f KiB" % (b / 2 ** 10)
    return "%d B" % b


def fratio(a: Optional[float], b: Optional[float]) -> str:
    if not a or not b:
        return "-"
    return "%.2f×" % (a / b)


def fsize(n: Optional[int], shape: Optional[List[int]]) -> str:
    if shape is not None and len(shape) >= 2:
        return "×".join(str(s) for s in shape)
    if shape is not None and len(shape) == 0:
        return "0-d"
    if n is None:
        return "-"
    for unit, val in (("M", 1 << 20), ("K", 1 << 10)):
        if n >= val and n % val == 0:
            return "%d%s" % (n // val, unit)
    return str(n)


def table(header: List[str], rows: List[List[str]], align: Optional[str] = None) -> List[str]:
    align = align or "l" * len(header)
    sep = ["---:" if a == "r" else "---" for a in align]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    for r in rows:
        out.append("| " + " | ".join(c.replace("|", "\\|") for c in r) + " |")
    return out


# ------------------------------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------------------------------


def session_number(doc: Doc, path: Path) -> int:
    """The session a result file belongs to: settings.session, else an -sN file suffix, else 1."""
    s = (doc.get("settings") or {}).get("session")
    if isinstance(s, int) and s >= 1:
        return s
    m = SESSION_RE.search(path.name)
    return int(m.group(1)) if m else 1


def load_results(results_dir: Path) -> Dict[str, Dict[str, Any]]:
    """machines[id]["numpy" | "torch"][threads] is the list of session documents, oldest first.

    Smoke-test files (settings.quick true) are not loaded; machines[id]["skipped"] names them.
    """
    machines: Dict[str, Dict[str, Any]] = {}
    skipped: Dict[str, List[str]] = {}
    for path in sorted(results_dir.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print("skipping %s: %s" % (path.name, exc), file=sys.stderr)
            continue
        if doc.get("schema") != "numpower-bench/1":
            continue
        mid = (doc.get("machine") or {}).get("machine_id", "unknown")
        if (doc.get("settings") or {}).get("quick") is True:
            print("skipping %s: smoke-test run (settings.quick)" % path.name, file=sys.stderr)
            skipped.setdefault(mid, []).append(path.name)
            continue
        m = machines.setdefault(mid, {"numpy": {}, "torch": {}, "c": {}, "files": [], "skipped": []})
        m["files"].append(path.name)
        kind = doc.get("kind")
        threads = str((doc.get("settings") or {}).get("threads", "1"))
        if kind in ("numpy", "torch"):
            doc["_session"] = session_number(doc, path)
            m[kind].setdefault(threads, []).append(doc)
        elif kind == "c-calibration":
            m["c"][(doc.get("build") or {}).get("compiler_tag", "cc")] = doc
    for mid, names in skipped.items():
        if mid in machines:
            machines[mid]["skipped"] = names
    for m in machines.values():
        for kind in ("numpy", "torch"):
            for docs in m[kind].values():
                docs.sort(key=lambda d: (d["_session"], d.get("started_utc", "")))
    return machines


def by_id(doc: Optional[Doc]) -> Dict[str, Dict[str, Any]]:
    if not doc:
        return {}
    return {r["id"]: r for r in doc.get("results", []) if "error" not in r}


def usable(r: Dict[str, Any]) -> bool:
    return "error" not in r and isinstance(r.get("min_ns"), (int, float))


SIG_FIELDS = ("library", "n", "shape", "dtype", "threads", "pinning")


def pin_text(pin: Optional[Dict[str, Any]]) -> str:
    pin = pin or {}
    return "pinned to logical CPU %s" % pin.get("cpu") if pin.get("pinned") else "not pinned"


def record_signature(doc: Doc, r: Dict[str, Any]) -> Dict[str, Any]:
    """What must match for a case's records from two sessions to be compared with each other."""
    lib = doc.get("library") or {}
    settings = doc.get("settings") or {}
    shape = r.get("shape")
    return {
        "library": "%s %s" % (lib.get("name", "?"), lib.get("version", "?")),
        "n": r.get("n"),
        "shape": tuple(shape) if isinstance(shape, list) else shape,
        "dtype": r.get("dtype"),
        "threads": str(settings.get("threads", "1")),
        "pinning": pin_text(settings.get("pin")),
    }


def sig_value(field: str, v: Any) -> str:
    if v is None:
        return "none"
    if field == "shape":
        return "(" + ", ".join(str(s) for s in v) + ")"
    return str(v)


Exclusion = Tuple[int, str, str, int]  # (session, case id, differing fields, reference session)


def merge_sessions(docs: Optional[Docs]) -> Tuple[Dict[str, Dict[str, Any]], List[Exclusion]]:
    """Per case id, the record with the lowest min time over the compatible sessions (tagged with
    _session), and the excluded records.

    A case's reference session is the oldest session with a usable record for it. A later
    session's record is merged only when its library, element count, shape, dtype, thread setting
    and pinning match the reference; otherwise it is excluded.
    """
    best: Dict[str, Dict[str, Any]] = {}
    ref: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    excluded: List[Exclusion] = []
    for doc in docs or []:
        for r in doc.get("results", []):
            if not usable(r):
                continue
            cid = r["id"]
            sig = record_signature(doc, r)
            if cid not in ref:
                ref[cid] = (doc["_session"], sig)
            else:
                ref_session, ref_sig = ref[cid]
                diff = [f for f in SIG_FIELDS if sig[f] != ref_sig[f]]
                if diff:
                    excluded.append((doc["_session"], cid, "; ".join(
                        '%s "%s" (reference session: "%s")' % (f, sig_value(f, sig[f]), sig_value(f, ref_sig[f]))
                        for f in diff),
                        ref_session))
                    continue
            cur = best.get(cid)
            if cur is None or r["min_ns"] < cur["min_ns"]:
                best[cid] = dict(r, _session=doc["_session"])
    return best, excluded


def best_by_id(docs: Optional[Docs]) -> Dict[str, Dict[str, Any]]:
    """Per case id, the record with the lowest min time over the compatible sessions."""
    return merge_sessions(docs)[0]


def best_any_threads(groups: Dict[str, Docs]) -> Dict[str, Dict[str, Any]]:
    """Per case id, the best record over every thread setting of one library (tagged with _threads)."""
    best: Dict[str, Dict[str, Any]] = {}
    for threads, docs in sorted(groups.items()):
        for cid, r in best_by_id(docs).items():
            if cid not in best or r["min_ns"] < best[cid]["min_ns"]:
                best[cid] = dict(r, _threads=threads)
    return best


def thread_label(threads: str) -> str:
    return "1 thread" if threads == "1" else "all threads" if threads == "all" else "%s threads" % threads


def latest_acc(docs: Optional[Docs]) -> Dict[str, Dict[str, Any]]:
    """Accuracy records of the latest session that has them (same seed and data in every session)."""
    for doc in reversed(docs or []):
        if doc.get("accuracy"):
            return {a["id"]: a for a in doc["accuracy"]}
    return {}


def latest_acc_doc(docs: Docs) -> Optional[Doc]:
    for doc in reversed(docs):
        if doc.get("accuracy"):
            return doc
    return None


def case_order(docs: Docs) -> List[str]:
    """Case ids in the latest session's order, then ids only earlier sessions recorded."""
    order: List[str] = []
    seen = set()
    for doc in reversed(docs):
        for r in doc.get("results", []):
            if r["id"] not in seen:
                seen.add(r["id"])
                order.append(r["id"])
    return order


def sessions_text(docs: Docs) -> str:
    nums = [d["_session"] for d in docs]
    return ("session %d" % nums[0]) if len(nums) == 1 else "sessions " + ", ".join(str(s) for s in nums)


def machine_desc(m: Dict[str, Any]) -> Dict[str, Any]:
    """Prefer the C probe (full ISA list), fall back to the Python description."""
    for doc in m["c"].values():
        return dict(doc["machine"])
    for kind in ("numpy", "torch"):
        for docs in m[kind].values():
            for doc in docs:
                return dict(doc["machine"])
    return {}


def py_machine(m: Dict[str, Any]) -> Dict[str, Any]:
    for kind in ("numpy", "torch"):
        for docs in m[kind].values():
            for doc in docs:
                return doc.get("machine", {})
    return {}


def target_class(desc: Dict[str, Any]) -> Optional[str]:
    os_, arch = desc.get("os"), desc.get("arch")
    isa = desc.get("isa") or {}
    if os_ == "windows" and arch == "x64":
        return "windows-x64"
    if os_ == "macos" and arch == "arm64":
        return "macos-arm64"
    if os_ == "linux" and arch == "x64":
        return "linux-x64-avx512" if isa.get("avx512f") else "linux-x64-avx2"
    if os_ == "linux" and arch == "arm64" and isa.get("sve"):
        return "linux-arm64-sve"
    return None


# ------------------------------------------------------------------------------------------------
# Sections
# ------------------------------------------------------------------------------------------------


def section_machine(m: Dict[str, Any]) -> List[str]:
    d = machine_desc(m)
    py = py_machine(m)
    caches = d.get("caches") or {}
    isa = d.get("isa") or {}
    cores = "%s logical, %s physical" % (d.get("logical_cpus", "?"), d.get("physical_cores", "?"))
    if d.get("perf_cores"):
        cores += " (%s performance + %s efficiency)" % (d["perf_cores"], d.get("efficiency_cores", "?"))
    cache_txt = ", ".join(
        "%s %s" % (label, fbytes(caches.get(key)))
        for label, key in (("L1d", "l1d_bytes"), ("L1i", "l1i_bytes"), ("L2", "l2_bytes"), ("L3", "l3_bytes"))
        if caches.get(key))
    if "reference_cpu" in caches:
        cache_txt += " (as seen from logical CPU %s, the measuring core)" % caches["reference_cpu"]
    rows = [
        ["Machine id", "`%s`" % d.get("machine_id", "?")],
        ["CPU", d.get("cpu_brand", "?")],
        ["Cores", cores],
        ["Caches", cache_txt or "-"],
        ["ISA (%s)" % d.get("isa_source", "?"),
         ", ".join(k for k, v in isa.items() if v) + ("; absent: " + ", ".join(k for k, v in isa.items() if not v)
                                                         if any(not v for v in isa.values()) else "")],
        ["OS", py.get("platform", d.get("os", "?"))],
    ]
    if py.get("power"):
        rows.append(["Power setting", py["power"]])
    loads = []
    for kind in ("numpy", "torch"):
        for threads, docs in sorted(m[kind].items()):
            for doc in docs:
                bl = (doc.get("machine") or {}).get("background_load") or {}
                if "busy_percent" in bl:
                    tlabel = "1 thread" if threads == "1" else "%s threads" % threads
                    loads.append("%s (%s, session %d): %.0f%% busy" % (LIB_LABEL[kind], tlabel, doc["_session"],
                                                                       bl["busy_percent"]))
    if loads:
        rows.append(["Background load at start", "; ".join(loads) + " (whole machine, sampled for 0.5 s)"])
    times = sorted({doc.get("started_utc", "")[:10] for kind in ("numpy", "torch")
                    for docs in m[kind].values() for doc in docs} |
                   {doc.get("started_utc", "")[:10] for doc in m["c"].values()} - {""})
    if times:
        rows.append(["Measured (UTC date)", ", ".join(times)])
    if py.get("python"):
        rows.append(["Python", py["python"]])
    for tag, doc in sorted(m["c"].items()):
        rows.append(["C harness build (%s)" % tag, "%s, %s, kernel variants %s, timer %s (%.0f ns ticks)" % (
            doc["build"].get("compiler"), doc["build"].get("build_type"), doc["build"].get("kernel_variants"),
            doc["timer"].get("name"), doc["timer"].get("resolution_ns") or 0)])
    for kind in ("numpy", "torch"):
        for threads, docs in sorted(m[kind].items()):
            versions: Dict[str, Docs] = {}
            for doc in docs:
                versions.setdefault(str((doc.get("library") or {}).get("version")), []).append(doc)
            for version, vdocs in versions.items():
                doc = vdocs[-1]
                lib = doc.get("library", {})
                cfg = lib.get("config", {}) or {}
                if kind == "numpy":
                    blas = cfg.get("blas") or {}
                    extra = "BLAS %s %s; SIMD baseline %s, dispatch %s; built with %s" % (
                        blas.get("name", "?"), blas.get("version", ""), ",".join(cfg.get("simd_baseline") or []),
                        ",".join(cfg.get("simd_found") or []), cfg.get("c_compiler", "?"))
                else:
                    extra = "CPU capability %s, oneDNN %s, OpenMP %s, intra-op threads %s" % (
                        cfg.get("cpu_capability"), cfg.get("mkldnn"), cfg.get("openmp"), cfg.get("num_threads", "?"))
                pin = (doc.get("settings") or {}).get("pin") or {}
                rows.append(["%s %s (threads %s, %s)" % (lib.get("name"), version, threads, sessions_text(vdocs)),
                             "%s; %s" % (extra, pin.get("note", "-"))])
    return table(["", ""], rows)


def headline(m: Dict[str, Any]) -> List[str]:
    """Baselines next to the plan's reference figures (best of sessions, 1 thread)."""
    n = best_by_id(m["numpy"].get("1"))
    t = best_by_id(m["torch"].get("1"))
    na = latest_acc(m["numpy"].get("1"))
    tacc = latest_acc(m["torch"].get("1"))

    def g(d: Dict[str, Dict[str, Any]], cid: str) -> Optional[float]:
        r = d.get(cid)
        return r.get("min_ns") if r else None

    rows: List[List[str]] = []

    def row(metric: str, cid: str, ref: str) -> None:
        rows.append([metric, ftime(g(n, cid)), ftime(g(t, cid)), ref])

    def pair(metric: str, a: str, b: str, ref: str) -> None:
        rows.append([metric, "%s / %s" % (ftime(g(n, a)), ftime(g(n, b))),
                     "%s / %s" % (ftime(g(t, a)), ftime(g(t, b))), ref])

    def ratio(metric: str, a: str, b: str, ref: str) -> None:
        rows.append([metric, fratio(g(n, a), g(n, b)), fratio(g(t, a), g(t, b)), ref])

    def with_ratio(metric: str, a: str, b: str, ref: str) -> None:
        def cell(d: Dict[str, Dict[str, Any]]) -> str:
            return "%s / %s (%s)" % (ftime(g(d, a)), ftime(g(d, b)), fratio(g(d, a), g(d, b)))
        rows.append([metric, cell(n), cell(t), ref])

    row("1-element add, f64 (`a + b`)", "latency.add.f64.1elem", "~252 ns")
    row("0-d sum, f64 (`x.sum()`, method)", "latency.sum.f64.0d.method", "~690 ns")
    row("0-d sum, f64 (`np.sum(x)`, function)", "latency.sum.f64.0d.func", "~690 ns")
    row("view creation, 1-D (`a[1:]`)", "latency.view.f64.slice", "~145 ns")
    row("view creation, 2-D (`a[1:3, ::2]`, two-axis subscript)", "latency.view.f64.slice2d", "~145 ns")
    row("view creation, 2-D (`a.T`)", "latency.view.f64.T", "~145 ns")
    row("view creation, 2-D (`a.reshape(64, 16)`)", "latency.view.f64.reshape", "~145 ns")
    row("timing-loop overhead (included above)", "latency.loop_overhead", "-")
    row("4096² f32 contiguous copy (`a.copy()`)", "transpose.f32.4096.copy", "10.3 ms")
    row("4096² f32 `a.T.copy()`", "transpose.f32.4096.T_copy", "193 ms")
    ratio("  ratio `a.T.copy()` / `a.copy()`", "transpose.f32.4096.T_copy", "transpose.f32.4096.copy", "18.7×")
    pair("4096² f32 `a + a` / `a + a.T`", "transpose.f32.4096.add_aa", "transpose.f32.4096.add_aT", "-")
    ratio("  ratio `a + a.T` / `a + a`", "transpose.f32.4096.add_aT", "transpose.f32.4096.add_aa", "-")
    pair("4096² f32 `a + a`, new output / `out=`", "transpose.f32.4096.add_aa", "transpose.f32.4096.add_aa_out",
         "12.0 / 5.2 ms")
    ratio("  ratio new / `out=`", "transpose.f32.4096.add_aa", "transpose.f32.4096.add_aa_out", "2.3×")
    pair("16M f32 `a + b`, new output / `out=`", "add.f32.16M.new", "add.f32.16M.out", "-")
    ratio("  ratio new / `out=`", "add.f32.16M.new", "add.f32.16M.out", "-")
    for lbl in ("1M", "16M"):
        pair("8-op f32 chain %s, expression / `out=`" % lbl, "chain8.f32.%s.expr" % lbl, "chain8.f32.%s.out" % lbl,
             "-")
    with_ratio("1M f16 add / f32 add (new output)", "half.f16.1M.add", "half.f32.1M.add", "7–24× slower")
    with_ratio("1M f16 add / f32 add (`out=`)", "half.f16.1M.add_out", "half.f32.1M.add_out", "-")
    for op, label in (("maximum", "`maximum` (elementwise)"), ("exp", "`exp`"), ("sum", "`sum`"),
                      ("max_reduce", "`a.max()` (reduction)")):
        with_ratio("1M f16 / f32 %s" % label, "half.f16.1M.%s" % op, "half.f32.1M.%s" % op, "-")
    row("int32 matmul 256×256", "matmul.i32.256", "-")
    row("f32 matmul 256×256 (BLAS, context)", "matmul.f32.256", "-")
    row("batched 8×8 f32 matmul, 4096 batches", "matmul_batched.f32.4096x8x8", "-")
    o, i = na.get("sum_axis.f32.outer"), na.get("sum_axis.f32.inner")
    to, ti = tacc.get("sum_axis.f32.outer"), tacc.get("sum_axis.f32.inner")

    def err(a: Optional[Dict[str, Any]]) -> str:
        return "%.2e (%.0f u)" % (a["rel_err_max"], a["rel_err_max_in_u"]) if a else "-"

    rows.append(["f32 sum, outer axis: max relative error", err(o), err(to), "~178× the contiguous axis"])
    rows.append(["f32 sum, contiguous axis: max relative error", err(i), err(ti), "-"])
    if o and i:
        rows.append(["  ratio outer / contiguous", fratio(o["rel_err_max"], i["rel_err_max"]),
                     fratio(to["rel_err_max"], ti["rel_err_max"]) if to and ti else "-", "~178×"])
    return table(["Baseline", "NumPy (1 thread)", "PyTorch-CPU (1 thread)", "Reference figure (plan)"], rows)


# ------------------------------------------------------------------------------------------------
# Targets
# ------------------------------------------------------------------------------------------------


def best_of(best: Dict[str, Dict[str, Any]], ids: List[str]) -> Tuple[Optional[float], Optional[str]]:
    """Lowest best-of-sessions min time over the given case ids, and the id that set it."""
    vals = [(best[c]["min_ns"], c) for c in ids if c in best]
    return min(vals) if vals else (None, None)


def judge(target: Optional[float], comp: Optional[float], kind: str) -> Tuple[str, str]:
    """(category, text) of a target against the bar: the best competitor time for its thread count.

    beat:   the target is at least BEAT_MARGIN below the competitor.
    parity: the target is below the competitor by less than BEAT_MARGIN, or, on a row labelled
            parity, above it by less than PARITY_MARGIN.
    loses:  the target is above the competitor on a beat (or provisional) row, or by
            PARITY_MARGIN or more on a parity row.
    """
    if target is None:
        return "", "-"
    if comp is None or comp <= 0:
        return "none", "no competitor run"
    d = (comp - target) / comp
    if d >= BEAT_MARGIN:
        cat, text = "beat", "beat by %.1f%%" % (100 * d)
    elif d >= 0:
        cat, text = "parity", "parity within %.1f%%" % (100 * d)
        if kind != "parity":
            text += " (short of the 5% beat)"
    elif kind == "parity" and -d < PARITY_MARGIN:
        cat, text = "parity", "parity within %.1f%% (slower)" % (-100 * d)
    else:
        cat, text = "loses", "**LOSES by %.1f%%**" % (-100 * d)
    if kind == "provisional":
        text += " (provisional)"
    return cat, text


def section_targets(m: Dict[str, Any], mid: str) -> List[str]:
    rows_def = tg.TARGETS.get(mid)
    if not rows_def:
        return ["No NumPower targets are defined for this machine yet (`benchmarks/compare/targets.py`).", ""]
    n1 = best_by_id(m["numpy"].get("1"))
    p1 = best_by_id(m["torch"].get("1"))
    pa = best_by_id(m["torch"].get("all"))
    nany = best_any_threads(m["numpy"])  # NumPy at any recorded thread count, for the all-thread bar
    numpy_settings = len(m["numpy"]) > 1

    def ttext(t: Optional[float], note: str) -> str:
        if t is None:
            return "-"
        return "≤ %s" % ftime(t) + (" (%s)" % note if note else "")

    def ccell(v: Optional[float], cid: Optional[str], ids: List[str], bar: Optional[float],
              threads: Optional[str] = None) -> str:
        if v is None:
            return "-"
        tags = []
        if len(ids) > 1 and cid:
            tags.append(cid.rsplit(".", 1)[-1])
        if threads is not None:
            tags.append(thread_label(threads))
        s = ftime(v) + (" (%s)" % ", ".join(tags) if tags else "")
        return "**%s**" % s if bar is not None and v == bar else s

    def bar_of(cands: List[Tuple[Optional[float], str]]) -> Tuple[Optional[float], str]:
        vals = [(v, who) for v, who in cands if v is not None]
        return min(vals) if vals else (None, "")

    rows: List[List[str]] = []
    tally: Dict[str, Dict[str, int]] = {"1": {}, "all": {}}
    loses: List[str] = []
    short: List[str] = []
    missing: List[str] = []
    for t in rows_def:
        ids = t["compare"]
        vn1, cn1 = best_of(n1, ids)
        vp1, cp1 = best_of(p1, ids)
        vpa, cpa = best_of(pa, ids)
        vna, cna = best_of(nany, ids)
        tna = nany[cna]["_threads"] if cna else None
        c1, who1 = bar_of([(vn1, "NumPy, 1 thread"), (vp1, "PyTorch, 1 thread")])
        call, whoall = bar_of([(vna, "NumPy, %s" % thread_label(tna or "1")), (vpa, "PyTorch, all threads")])
        cat1, s1 = judge(t["t1"], c1, t["k1"])
        catall, sall = judge(t["tall"], call, t["kall"])
        for key, cat, target, comp, who, kind in (("1", cat1, t["t1"], c1, who1, t["k1"]),
                                                  ("all", catall, t["tall"], call, whoall, t["kall"])):
            if not cat:
                continue
            tally[key][cat] = tally[key].get(cat, 0) + 1
            where = "1 thread" if key == "1" else "all threads"
            if cat == "loses":
                loses.append("`%s` at %s (target %s, best competitor %s, %s)" % (
                    t["title"], where, ftime(target), ftime(comp), who))
            elif cat == "parity" and kind != "parity":
                short.append("`%s` at %s" % (t["title"], where))
            elif cat == "none":
                missing.append("`%s` at %s" % (t["title"], where))
        if t["tall"] is None:  # no all-thread target: the all-thread competitor columns stay empty
            vpa = vna = None
        rows.append(["`%s`" % t["title"], ttext(t["t1"], t["t1_note"]), ccell(vn1, cn1, ids, c1),
                     ccell(vp1, cp1, ids, c1), s1, ttext(t["tall"], t["tall_note"]),
                     ccell(vna, cna, ids, call, tna if numpy_settings else None), ccell(vpa, cpa, ids, call),
                     sall, t["label"]])
    header = ["Case", "1-thread target", "NumPy, 1 thread", "PyTorch, 1 thread", "1-thread status",
              "All-thread target", "NumPy, any thread count", "PyTorch, all threads", "All-thread status", "Label"]
    out = table(header, rows, "llrrllrrll")

    def counts(key: str) -> str:
        c = tally[key]
        parts = ["%d beat" % c.get("beat", 0), "%d parity" % c.get("parity", 0), "%d lose" % c.get("loses", 0)]
        if c.get("none"):
            parts.append("%d without a competitor run" % c["none"])
        return ", ".join(parts)

    out += ["", "- Status at 1 thread: %s. Status at all threads: %s." % (counts("1"), counts("all"))]
    if loses:
        out.append("- **Rows that lose against the best recorded competitor run:** %s." % "; ".join(loses))
    else:
        out.append("- No row loses against the best recorded competitor run.")
    if short:
        out.append("- Rows labelled beat whose target is less than 5%% faster than the best competitor run: %s."
                   % "; ".join(short))
    if missing:
        out.append("- Rows without a competitor run yet: %s." % "; ".join(missing))
    return out + [""]


def section_peaks(mid: str) -> List[str]:
    lines = tg.MEASURED_PEAKS.get(mid)
    if not lines:
        return []
    return ["### Measured machine peaks (separate probe, not part of this harness)", "",
            "These figures were measured on this machine with a separate probe program that is not part of the "
            "committed harness, so the harness cannot reproduce them; the targets above were derived from them. "
            + " ".join(lines), ""]


# ------------------------------------------------------------------------------------------------
# Case tables
# ------------------------------------------------------------------------------------------------


def section_cases(docs: Docs, torch: bool) -> List[str]:
    """Every case with its best-of-sessions record (min, median and memory from that session)."""
    best = best_by_id(docs)
    last = {r["id"]: r for doc in docs for r in doc.get("results", [])}
    multi = len(docs) > 1
    rows: List[List[str]] = []
    for cid in case_order(docs):
        r = best.get(cid)
        if r is None:
            e = last[cid]
            rows.append(["`%s`" % cid, e.get("desc", ""), e.get("dtype") or "-", fsize(e.get("n"), e.get("shape")),
                         "error: " + str(e.get("error", "no result"))] + [""] * (5 + multi))
            continue
        mem = r.get("mem") or {}
        mem_a = fbytes(mem.get("peak_bytes")) if "peak_bytes" in mem else "-"
        if torch:
            mem_b = str(mem.get("alloc_ops")) if "alloc_ops" in mem else "-"
        else:
            mem_b = ("%d (%s)" % (mem["live_blocks"], fbytes(mem.get("live_bytes")))) if "live_blocks" in mem else "-"
        rate = fnum(r.get("gbps")) if r.get("gbps") else "-"
        elems = fnum(r.get("gelems"), 3) if r.get("gelems") else "-"
        if r.get("gflops"):
            elems = "%s Gflop/s" % fnum(r["gflops"], 1)
        row = ["`%s`" % cid, r.get("desc", ""), r.get("dtype") or "-", fsize(r.get("n"), r.get("shape")),
               ftime(r.get("min_ns")), ftime(r.get("median_ns"))]
        if multi:
            row.append(str(r["_session"]))
        rows.append(row + [rate, elems, mem_a, mem_b])
    header = ["Case", "Operation", "dtype", "Size", "min", "median"] + (["Session"] if multi else []) + \
             ["GB/s", "Gelem/s", "Peak memory / call", "Allocating ops" if torch else "Data blocks kept"]
    return table(header, rows, "llllrr" + ("r" if multi else "") + "rrrr")


def exclusion_warnings(docs: Docs, excluded: List[Exclusion]) -> List[str]:
    """One warning line per (session, differing fields): the case records left out of the
    best-of-sessions figures."""
    groups: Dict[Tuple[int, str], Tuple[List[str], set]] = {}
    for session, cid, reason, ref_session in excluded:
        cids, refs = groups.setdefault((session, reason), ([], set()))
        cids.append(cid)
        refs.add(ref_session)
    usable_count = {d["_session"]: sum(1 for r in d.get("results", []) if usable(r)) for d in docs}
    lines = []
    for (session, reason), (cids, refs) in sorted(groups.items()):
        what = ("every case" if len(cids) == usable_count.get(session)
                else ", ".join("`%s`" % c for c in cids))
        lines.append("- **Warning:** session %d is excluded from the best-of-sessions figures for %s: %s "
                     "(reference %s)." % (session, what, reason,
                                          sessions_text([{"_session": s} for s in sorted(refs)])))
    return lines


def section_sessions(docs: Docs) -> List[str]:
    """Every session's min (median) per case, the run-to-run spread of the merged session mins and
    a warning line for every record excluded as incompatible with the case's reference session."""
    per = [by_id(d) for d in docs]
    _, excluded = merge_sessions(docs)
    dropped = {(s, cid) for s, cid, _, _ in excluded}
    rows: List[List[str]] = []
    spreads: List[Tuple[float, str]] = []
    for cid in case_order(docs):
        cells = ["`%s`" % cid]
        mins: List[float] = []
        for doc, p in zip(docs, per):
            r = p.get(cid)
            if r and isinstance(r.get("min_ns"), (int, float)):
                cell = "%s (%s)" % (ftime(r["min_ns"]), ftime(r.get("median_ns")))
                if (doc["_session"], cid) in dropped:
                    cells.append(cell + ", excluded")
                    continue
                cells.append(cell)
                mins.append(r["min_ns"])
            else:
                cells.append("-")
        if len(mins) >= 2 and min(mins) > 0:
            sp = max(mins) / min(mins)
            spreads.append((sp, cid))
            cells.append("%.2f×" % sp)
        else:
            cells.append("-")
        rows.append(cells)
    header = ["Case"] + ["Session %d: min (median)" % d["_session"] for d in docs] + ["Spread of mins (max / min)"]
    out = table(header, rows, "l" + "r" * (len(docs) + 1)) + [""]
    if spreads:
        vals = sorted(s for s, _ in spreads)
        mid = vals[len(vals) // 2] if len(vals) % 2 else 0.5 * (vals[len(vals) // 2 - 1] + vals[len(vals) // 2])
        top = max(spreads)
        noisy = ["`%s` (%.2f×)" % (c, s) for s, c in sorted(spreads, reverse=True) if s > SPREAD_NOTE]
        out.append("- Spread over %d cases measured in more than one session: median %.2f×, largest %.2f× (`%s`)."
                   % (len(spreads), mid, top[0], top[1]))
        if noisy:
            out.append("- Cases whose session mins differ by more than %d%%: %s." % (round(100 * (SPREAD_NOTE - 1)),
                                                                                 ", ".join(noisy)))
        else:
            out.append("- No case's session mins differ by more than %d%%." % round(100 * (SPREAD_NOTE - 1)))
    warnings = exclusion_warnings(docs, excluded)
    if warnings:
        out += warnings
    else:
        out.append("- Every session's records match their reference session (library, element count, shape, "
                   "dtype, thread setting and pinning): none excluded.")
    return out


def section_accuracy(docs: List[Tuple[str, Dict[str, Any]]]) -> List[str]:
    rows: List[List[str]] = []
    for lib, doc in docs:
        for a in doc.get("accuracy", []):
            rows.append([lib, "`%s`" % a["id"], a.get("desc", ""), "%d × %d" % (a["rows"], a["cols"]),
                         "%.3e" % a["rel_err_max"], "%.1f" % a["rel_err_max_in_u"], "%.3e" % a["rel_err_mean"],
                         fnum(a.get("outer_over_inner"), 1) if a.get("outer_over_inner") else "-"])
    if not rows:
        return ["(no accuracy measurements)"]
    return table(["Library", "Case", "Reduction", "Array", "max rel. error", "max error / u", "mean rel. error",
                  "outer / contiguous"], rows, "llllrrrr")


def section_c(doc: Dict[str, Any]) -> List[str]:
    rows: List[List[str]] = []
    for r in doc.get("results", []):
        size = {"memcpy": fbytes(r.get("n")), "transpose": "4096×4096"}.get(r["group"], fsize(r.get("n"), None))
        rows.append(["`%s`" % r["id"], r.get("desc", ""), size,
                     ftime(r.get("min_ns")), ftime(r.get("median_ns")), fnum(r.get("gbps")), fnum(r.get("gelems"), 3)])
    return table(["Case", "Operation", "Size", "min", "median", "GB/s", "Gelem/s"], rows, "lllrrrr")


def derived_c(doc: Dict[str, Any]) -> List[str]:
    r = by_id(doc)
    best = "avx2" if "add_f32.avx2.16M" in r else "base"

    def t(cid: str) -> Optional[float]:
        x = r.get(cid)
        return x["min_ns"] if x else None

    lines = []
    copy = t("copy2d_f32.memcpy.4096x4096")
    for v in ("read_rows", "write_rows", "tiled32"):
        tv = t("transpose_f32.%s.%s.4096x4096" % (v, best))
        if copy and tv:
            lines.append("- `transpose_f32.%s.%s` / contiguous copy: %s" % (v, best, fratio(tv, copy)))
    for lbl in ("1K", "64K", "1M", "16M"):
        a, b = t("add_f32_alloc.%s.%s" % (best, lbl)), t("add_f32.%s.%s" % (best, lbl))
        if a and b:
            lines.append("- %s f32 add, fresh output per call / preallocated: %s" % (lbl, fratio(a, b)))
    return lines


def calibration_highlights(m: Dict[str, Any]) -> List[str]:
    if not m["c"]:
        return []
    tags = sorted(m["c"])
    docs = [by_id(m["c"][t]) for t in tags]

    def best_variant(d: Dict[str, Dict[str, Any]]) -> str:
        return "avx2" if "add_f32.avx2.16M" in d else "base"

    def cell(d: Dict[str, Dict[str, Any]], cid: str, rate: bool = False) -> str:
        r = d.get(cid.replace("{v}", best_variant(d)))
        if not r:
            return "-"
        return "%s (%s GB/s)" % (ftime(r["min_ns"]), fnum(r.get("gbps"), 1)) if rate else ftime(r["min_ns"])

    rows = [
        ["memcpy 4 KiB (L1)", "memcpy.4KiB", True],
        ["memcpy 256 KiB (L2)", "memcpy.256KiB", True],
        ["memcpy 16 MiB (L3)", "memcpy.16MiB", True],
        ["memcpy 64 MiB (DRAM)", "memcpy.64MiB", True],
        ["f32 add 1K, preallocated output", "add_f32.{v}.1K", False],
        ["f32 add 16M, preallocated output", "add_f32.{v}.16M", True],
        ["f32 add 16M, output allocated per call", "add_f32_alloc.{v}.16M", True],
        ["4096² f32 contiguous copy (memcpy, preallocated)", "copy2d_f32.memcpy.4096x4096", False],
        ["4096² f32 naive transposed copy (contiguous reads)", "transpose_f32.read_rows.{v}.4096x4096", False],
        ["4096² f32 naive transposed copy (contiguous writes)", "transpose_f32.write_rows.{v}.4096x4096", False],
        ["4096² f32 transposed copy, 32×32 tiles, scalar", "transpose_f32.tiled32.{v}.4096x4096", False],
    ]
    header = ["Calibration (plain C loops, best variant)"] + [m["c"][t]["build"].get("compiler", t) for t in tags]
    return table(header, [[label] + [cell(d, cid, rate) for d in docs] for label, cid, rate in rows],
                 "l" + "r" * len(tags))


def observations(m: Dict[str, Any]) -> List[str]:
    """Plain statements computed from the measurements (no interpretation beyond the numbers)."""
    n = best_by_id(m["numpy"].get("1"))
    t = best_by_id(m["torch"].get("1"))
    c = by_id(next(iter(m["c"].values()))) if m["c"] else {}
    na = latest_acc(m["numpy"].get("1"))
    lines: List[str] = []

    def g(d: Dict[str, Dict[str, Any]], cid: str) -> Optional[float]:
        r = d.get(cid)
        return r["min_ns"] if r else None

    v = "avx2" if "add_f32.avx2.16M" in c else "base"
    tc, cp = g(n, "transpose.f32.4096.T_copy"), g(n, "transpose.f32.4096.copy")
    naive = min([x for x in (g(c, "transpose_f32.read_rows.%s.4096x4096" % v),
                             g(c, "transpose_f32.write_rows.%s.4096x4096" % v)) if x] or [0]) or None
    tiled = g(c, "transpose_f32.tiled32.%s.4096x4096" % v)
    if tc and cp:
        txt = "- Transposed copy: NumPy `a.T.copy()` takes %s, %s its contiguous copy" % (ftime(tc), fratio(tc, cp))
        if naive:
            txt += "; a naive C loop takes %s" % ftime(naive)
        if tiled:
            txt += " and a scalar 32×32-tiled C loop %s" % ftime(tiled)
        lines.append(txt + ".")
    an, ao = g(n, "add.f32.16M.new"), g(n, "add.f32.16M.out")
    ca, cn = g(c, "add_f32_alloc.%s.16M" % v), g(c, "add_f32.%s.16M" % v)
    if an and ao:
        txt = "- Fresh large outputs: NumPy 16M f32 `a + b` with a new output costs %s the `out=` call" % fratio(an, ao)
        if ca and cn:
            txt += "; the C loop shows %s for allocate-and-free per call against a preallocated buffer, " \
                   "so the gap is the allocation (page faults on fresh memory), not the kernel" % fratio(ca, cn)
        tn, to = g(t, "add.f32.16M.new"), g(t, "add.f32.16M.out")
        if tn and to:
            txt += "; PyTorch shows %s" % fratio(tn, to)
        lines.append(txt + ".")
    ce = (n.get("chain8.f32.16M.expr") or {}).get("mem") or {}
    if ce.get("peak_bytes") and ce.get("live_bytes"):
        ratio = ce["peak_bytes"] / ce["live_bytes"]
        lines.append("- Temporaries: NumPy's 16M f32 8-op chain peaks at %.1f result-sized arrays per call "
                     "(%s), so temporaries were not reused in place on this platform; the expression takes %s "
                     "the `out=` form." % (ratio, fbytes(ce["peak_bytes"]),
                                          fratio(g(n, "chain8.f32.16M.expr"), g(n, "chain8.f32.16M.out"))))
    te = (t.get("chain8.f32.16M.expr") or {}).get("mem") or {}
    if te.get("alloc_ops") is not None and "alloc_bytes" in te:
        lines.append("- PyTorch's 16M f32 8-op chain allocates %s in %d allocating operator events per call "
                     "(peak %s)." % (fbytes(te["alloc_bytes"]), te["alloc_ops"], fbytes(te.get("peak_bytes"))))
    f16, f32 = g(n, "half.f16.1M.add_out"), g(n, "half.f32.1M.add_out")
    if f16 and f32:
        lines.append("- Half precision: NumPy 1M f16 add with `out=` is %s slower than f32 (%s against %s)."
                     % (fratio(f16, f32), ftime(f16), ftime(f32)))
    o, i = na.get("sum_axis.f32.outer"), na.get("sum_axis.f32.inner")
    if o and i:
        lines.append("- Reduction accuracy: NumPy's float32 outer-axis sum of %d rows has %s the relative error of "
                     "its contiguous-axis sum (%.0f u against %.1f u)." % (o["rows"], fratio(o["rel_err_max"], i["rel_err_max"]),
                                                                         o["rel_err_max_in_u"], i["rel_err_max_in_u"]))
    return lines


# ------------------------------------------------------------------------------------------------
# Document
# ------------------------------------------------------------------------------------------------


def pending(machines: Dict[str, Dict[str, Any]]) -> List[str]:
    have: Dict[str, List[str]] = {}
    for mid, m in machines.items():
        cls = target_class(machine_desc(m))
        if cls:
            have.setdefault(cls, []).append(mid)
    lines: List[str] = []
    for cls, label in TARGET_CLASSES:
        mids = have.get(cls, [])
        if not mids:
            lines.append("- **%s**: no results yet (C calibration, NumPy, PyTorch-CPU all pending)." % label)
            continue
        for mid in mids:
            m = machines[mid]
            missing = []
            if not m["c"]:
                missing.append("C calibration")
            if "1" not in m["numpy"]:
                missing.append("NumPy (1 thread)")
            if "1" not in m["torch"]:
                missing.append("PyTorch-CPU (1 thread)")
            if "all" not in m["torch"]:
                missing.append("PyTorch-CPU (all threads)")
            if missing:
                lines.append("- **%s** (`%s`): pending %s." % (label, mid, ", ".join(missing)))
            else:
                lines.append("- **%s** (`%s`): C calibration, NumPy and PyTorch-CPU recorded." % (label, mid))
    lines.append("- **Legacy float32 phpbench numbers** (secondary baseline): pending on every machine. PHP, "
                 "Composer and phpbench are not installed on the machines measured so far. The quarantined `legacy/` "
                 "tree no longer builds, so the legacy extension is built from the last pre-reset commit (`51e6add`) "
                 "in a separate worktree; see `benchmarks/php/README.md`.")
    lines.append("- **PHP-level costs** (hyperfine + callgrind, allocations per op via `zend_memory_usage`): pending "
                 "until the extension exists (P1 spike, then P7); procedure in `benchmarks/php/README.md`.")
    return lines


def build(results_dir: Path) -> str:
    machines = load_results(results_dir)
    out: List[str] = [
        "<!-- SPDX-License-Identifier: MIT",
        "     SPDX-FileCopyrightText: 2026 The NumPower contributors",
        "     Provenance: generated by benchmarks/compare/report.py from benchmarks/results/*.json; do not edit",
        "     Spec: benchmarks/README.md -->",
        "",
        "# P0 performance baselines",
        "",
        "Measured with the P0 harness (`benchmarks/`). NumPy and PyTorch run only as timed executables; their "
        "numbers measure NumPower's performance goal and never feed specs, tests or code. "
        "Regenerate with `python benchmarks/compare/report.py` after adding result files.",
        "",
        "## Conventions",
        "",
        "- **min** is the fastest of N samples, **median** the median sample; each sample repeats the operation "
        "enough times to last at least a few milliseconds, and the reported time is per operation. Python figures "
        "include the interpreter's timing-loop overhead (`latency.loop_overhead`, about 5 ns).",
        "- **GB/s** counts the bytes the algorithm reads plus the bytes it writes, divided by the min time "
        "(1 GB = 10⁹ bytes; write-allocate traffic is not counted). **Gelem/s** is result elements per ns.",
        "- Sizes: 1K = 1024, 64K = 65536, 1M = 1,048,576, 16M = 16,777,216 elements.",
        "- **Sessions and best runs.** A machine can have several measurement sessions; each session is one JSON "
        "file per library and thread setting (`-sN` file suffix from session 2 on). Every NumPy and PyTorch figure "
        "in the headline, target and every-case tables is the **best** (lowest) min time over the compatible "
        "sessions for that case; the median and memory columns come from the session that gave that min (named in "
        "the *Session* column when a machine has more than one session). The appendix lists every session's min "
        "and median per case and the run-to-run spread (slowest session min / fastest session min).",
        "- **Session compatibility.** A case's reference session is the oldest session with a result for it. A "
        "later session's record for the case is merged into the best-of-sessions figures only when its library "
        "and version, element count, shape, dtype, thread setting and pinning match the reference session; "
        "otherwise it is excluded, marked *excluded* in the appendix and named in a warning line there. Smoke-test "
        "files (`--quick`, `settings.quick` true) are never loaded.",
        "- **Thread configurations.** *1 thread*: the libraries' thread variables set to 1 (PyTorch also "
        "`torch.set_num_threads(1)`) and the process pinned to one performance core that does not share a "
        "physical core with CPU 0. *All threads*: PyTorch with its default intra-op thread count (one per "
        "physical core, recorded in the description table) and no pinning. NumPy has been recorded with 1 thread so far. "
        "NumPower's all-thread targets assume its thread pool on every physical core (16 on the i7-13700K: 8 "
        "performance and 8 efficiency cores, with work split by calibrated per-core-class weights); the second "
        "hardware thread of a core (SMT) is used only where startup calibration measures a gain.",
        "- **Comparison rule for targets.** Each NumPower target must beat the bar, the best competitor run for "
        "its thread count, by at least 5% where the physical floor leaves room. At 1 thread the bar is min(best "
        "NumPy 1-thread run, best PyTorch-CPU 1-thread run). At all threads the bar is min(best NumPy run at any "
        "recorded thread count, best PyTorch-CPU all-thread run): NumPy runs elementwise operations single-threaded "
        "whatever its thread setting, so its 1-thread best is a valid all-thread competitor. "
        "Where a library already runs at a physical floor (memory or cache bandwidth, compute "
        "peak), the target is parity within 5% and its label names the floor. The status is computed from the "
        "numbers: *beat by X%* (the target is at least 5% below the best competitor time), *parity within X%* "
        "(less than 5% below it, or, on a row labelled parity, less than 5% above it) and ***LOSES by X%*** (above "
        "it on a beat or provisional row, or 5% or more above it on a parity row). Provisional rows have no floor "
        "probe yet. A gate, given in parentheses after a target, is the pass/fail limit where it is looser than "
        "the target; the status is computed for the target.",
        "- **NumPy memory columns** (tracemalloc, NumPy data domain): *Peak memory / call* is the traced peak above "
        "the pre-call level during one call (temporaries included); *Data blocks kept* is the number of NumPy data "
        "buffers alive after the call (the result). tracemalloc cannot count blocks allocated and freed inside one "
        "call; for those the peak is the evidence (an elementwise chain peaking at two result-sized arrays keeps at "
        "most one temporary alive at a time).",
        "- **PyTorch memory columns** (torch.profiler, profile_memory): peak of the running allocation total and "
        "the number of operator events that allocated (a lower bound on allocations).",
        "- The 8-operation chain is defined by the harness (the plan does not fix its operations): "
        "`((((((((a + b) * a) - b) * 0.5) + a) * b) - 1.0) * a)` on float32, and the same eight operations "
        "written with `out=` into one preallocated buffer.",
        "- The 0-d sum is measured both as a method (`x.sum()`) and a function (`np.sum(x)`); the plan's figure "
        "(~690 ns) does not say which. Both are listed.",
        "- View creation is measured as `a[1:]` on a 1000-element array and as `a[1:3, ::2]` (a two-axis "
        "subscript, the form of the new API's string offsets), `a.T` and `a.reshape(64, 16)` on a contiguous 32×32 "
        "float64 array; the plan's figure (~145 ns) does not say which operation it measured.",
        "- `half.*.1M.maximum` is the elementwise maximum of two arrays; `half.*.1M.max_reduce` is the reduction "
        "`a.max()` (recorded from session 2 on).",
        "",
        "## Pending baselines",
        "",
    ]
    out += pending(machines)
    out.append("")
    if not machines:
        out.append("No result files found in `benchmarks/results/`.")
    for mid in sorted(machines):
        m = machines[mid]
        out += ["## Machine `%s`" % mid, "", "### Description", ""]
        out += section_machine(m)
        out += ["", "Result files: " + ", ".join("`%s`" % f for f in sorted(m["files"])), ""]
        if m["numpy"] or m["torch"]:
            out += ["### Headline baselines (best of sessions)", ""]
            out += headline(m)
            out += ["", "The reference column repeats the figures quoted in the plan (measured on a "
                    "different machine). The NumPower targets are in the next table.", ""]
            out += ["### NumPower targets and status against the best recorded competitor runs", "",
                    "Competitor columns show the best min time over the compatible sessions; the one that sets the "
                    "bar at each thread count is in bold. *NumPy, any thread count* is NumPy's best run at any "
                    "recorded thread count (where NumPy has 1-thread runs only, it repeats the 1-thread column), "
                    "and it competes at all threads next to PyTorch-CPU with all threads. Fused chain rows compare "
                    "with the faster of the competitors' expression and `out=` forms of the same chain. Status and "
                    "margins follow the comparison rule in the conventions.", ""]
            out += section_targets(m, mid)
        out += section_peaks(mid)
        obs = observations(m)
        if obs:
            out += ["### Observations (computed from the numbers above)", ""] + obs + [""]
        cal = calibration_highlights(m)
        if cal:
            out += ["### Calibration highlights", ""] + cal + [""]
        for kind, name in (("numpy", "NumPy"), ("torch", "PyTorch-CPU")):
            for threads, docs in sorted(m[kind].items()):
                out += ["### %s %s, threads %s: every case (best of %s)" % (
                    name, docs[0]["library"]["version"], threads, sessions_text(docs)), ""]
                out += section_cases(docs, torch=(kind == "torch"))
                out.append("")
        acc_docs = [(LIB_LABEL[kind], latest_acc_doc(docs)) for kind in ("numpy", "torch")
                    for threads, docs in sorted(m[kind].items()) if kind == "numpy" or threads == "1"]
        acc_docs = [(lib, d) for lib, d in acc_docs if d is not None]
        if acc_docs:
            out += ["### Accuracy: float32 axis sums against an exactly rounded reference (math.fsum)", "",
                    "Uniform [0, 1) data, so there is no cancellation; u = 2⁻²⁴ is the float32 unit roundoff. "
                    "Every session uses the same seed and data; the latest session is shown.", ""]
            out += section_accuracy(acc_docs)
            out.append("")
        for tag, doc in sorted(m["c"].items()):
            out += ["### C calibration (%s)" % doc["build"].get("compiler"), "",
                    "Plain C loops written for calibration (`benchmarks/c/nd_calib_kernels.c`), not NumPower kernels; "
                    "`base` is the compiler's default x86-64/arm64 target, `avx2` the same source built with AVX2. "
                    "Pinned to logical CPU %s." % ((doc.get("settings") or {}).get("pin_cpu")), ""]
            out += section_c(doc)
            d = derived_c(doc)
            if d:
                out += ["", "Derived ratios:", ""] + d
            out.append("")
        multi = [(kind, threads, docs) for kind in ("numpy", "torch") for threads, docs in sorted(m[kind].items())]
        if multi or m["skipped"]:
            out += ["### Appendix: every measurement session", "",
                    "Each session's min (median) per case, and the spread of the merged session mins (slowest / "
                    "fastest). The tables above use the best compatible session per case; records that do not match "
                    "their reference session are marked *excluded* and listed in warning lines.", ""]
            if m["skipped"]:
                out += ["- **Warning:** smoke-test files skipped (`settings.quick` true): %s."
                        % ", ".join("`%s`" % f for f in sorted(m["skipped"])), ""]
            for kind, threads, docs in multi:
                out += ["#### %s %s, threads %s (%s)" % ({"numpy": "NumPy", "torch": "PyTorch-CPU"}[kind],
                                                         docs[0]["library"]["version"], threads,
                                                         sessions_text(docs)), ""]
                out += section_sessions(docs) if len(docs) > 1 else ["One session only: no spread to show."]
                out.append("")
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(RESULTS_DIR), help="directory with the JSON result files")
    ap.add_argument("--check", action="store_true", help="exit 1 if BASELINE.md differs from the generated text")
    args = ap.parse_args()
    results_dir = Path(args.results)
    text = build(results_dir)
    target = results_dir / OUT_NAME
    if args.check:
        current = target.read_text(encoding="utf-8") if target.exists() else ""
        if current != text:
            print("%s is out of date; run benchmarks/compare/report.py" % target)
            return 1
        return 0
    target.write_text(text, encoding="utf-8", newline="\n")
    print("wrote %s" % target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
