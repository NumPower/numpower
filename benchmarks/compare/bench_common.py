# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 The NumPower contributors
# Provenance: original        Spec: benchmarks/README.md
# References: Python documentation for timeit, time.perf_counter_ns and tracemalloc;
#             Microsoft Win32 documentation (GetLogicalProcessorInformationEx, SetProcessAffinityMask,
#             IsProcessorFeaturePresent); Linux sysfs CPU topology documentation
"""Shared helpers for the comparison benchmarks (numpy_bench.py, torch_bench.py).

The comparison libraries are run only as timed executables: their results measure speed and
never feed NumPower's specs, tests or code.

This module provides:
  * thread-count environment setup (must run before the numerical library is imported),
  * process pinning to one performance core,
  * a machine description (no host or user names: the id is "<os>-<arch>-<cpu model slug>"),
  * min-of-N timing on time.perf_counter_ns with automatic per-sample repetition,
  * an optional tracemalloc pass that records peak bytes and live blocks per operation,
  * JSON output with non-finite numbers written as null.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import gc
import json
import math
import os
import platform
import re
import struct
import subprocess
import sys
import time
import timeit
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

SCHEMA = "numpower-bench/1"
BENCH_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BENCH_DIR / "results"

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# ------------------------------------------------------------------------------------------------
# Command line
# ------------------------------------------------------------------------------------------------


def common_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--threads", default="1",
                   help="library thread count: a positive number, or 'all' to keep the library default "
                        "thread count (default 1). The 1-thread baselines set the thread variables to 1 and "
                        "pin the process; the all-thread baselines (PyTorch) keep the library default "
                        "thread count and are not pinned")
    p.add_argument("--pin", default="auto",
                   help="auto | none | <logical cpu>. auto pins the process to a performance core other "
                        "than cpu 0 when --threads is 1, and does not pin otherwise")
    p.add_argument("--repeat", type=int, default=20, help="maximum timed samples per case (default 20)")
    p.add_argument("--min-repeat", type=int, default=5, help="samples always taken (default 5)")
    p.add_argument("--target-ms", type=float, default=5.0,
                   help="each sample repeats the operation until it lasts at least this long (default 5 ms)")
    p.add_argument("--budget-s", type=float, default=2.0, help="time budget per case in seconds (default 2)")
    p.add_argument("--warmup", type=int, default=2, help="untimed calls before calibration (default 2)")
    p.add_argument("--quick", action="store_true", help="few samples and smaller accuracy arrays (smoke test)")
    p.add_argument("--only", default=None, help="regular expression: run only cases whose id matches")
    p.add_argument("--no-mem", action="store_true", help="skip the tracemalloc pass")
    p.add_argument("--session", default="1",
                   help="measurement session: a positive number, or 'next' for the first number without a result "
                        "file on this machine. Session 1 writes <machine id>-<library>[-threads-N].json; session "
                        "N > 1 appends -sN, so earlier sessions are kept (default 1)")
    p.add_argument("--out", default=None,
                   help="output JSON path (default: benchmarks/results/<machine id>-<library>[-threads-N][-sN].json)")
    p.add_argument("--list", action="store_true", help="list case ids and exit")
    return p


def finalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.quick:
        args.repeat = min(args.repeat, 5)
        args.min_repeat = min(args.min_repeat, 3)
        args.target_ms = min(args.target_ms, 2.0)
        args.budget_s = min(args.budget_s, 0.3)
    if args.threads != "all":
        n = int(args.threads)
        if n < 1:
            raise SystemExit("--threads must be a positive number or 'all'")
        args.threads = str(n)
    if args.session != "next":
        try:
            s = int(args.session)
        except ValueError:
            s = 0
        if s < 1:
            raise SystemExit("--session must be a positive number or 'next'")
        args.session = s
    return args


def apply_thread_env(threads: str) -> Dict[str, str]:
    """Set the usual thread-count variables. Call before importing the numerical library."""
    applied: Dict[str, str] = {}
    if threads == "all":
        return applied
    for var in THREAD_ENV_VARS:
        os.environ[var] = threads
        applied[var] = threads
    return applied


# ------------------------------------------------------------------------------------------------
# Machine description
# ------------------------------------------------------------------------------------------------

_ARM_PARTS = {
    # (implementer, part) -> name, from the vendors' public MIDR tables
    (0x41, 0xD0B): "Arm Cortex-A76",
    (0x41, 0xD0C): "Arm Neoverse-N1",
    (0x41, 0xD40): "Arm Neoverse-V1",
    (0x41, 0xD41): "Arm Cortex-A78",
    (0x41, 0xD44): "Arm Cortex-X1",
    (0x41, 0xD49): "Arm Neoverse-N2",
    (0x41, 0xD4F): "Arm Neoverse-V2",
    (0x41, 0xD84): "Arm Neoverse-V3",
    (0x41, 0xD8E): "Arm Neoverse-N3",
    (0xC0, 0xAC3): "Ampere AmpereOne",
}


def os_slug() -> str:
    s = platform.system()
    return {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}.get(s, "other")


def arch_slug() -> str:
    m = platform.machine().lower()
    if m in ("amd64", "x86_64", "x64"):
        return "x64"
    if m in ("arm64", "aarch64"):
        return "arm64"
    return "other"


def cpu_slug(brand: str) -> str:
    """Same rule as nd_bench_cpu_slug() in benchmarks/c/nd_bench_machine.c."""
    s = brand.lower().split("@", 1)[0]
    for mark in ("(r)", "(tm)", "(c)"):
        s = s.replace(mark, " ")
    toks = s.split()
    kept: List[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if re.fullmatch(r"\d+(st|nd|rd|th)", t) and i + 1 < len(toks) and toks[i + 1] == "gen":
            i += 2
            continue
        if t in ("cpu", "processor"):
            i += 1
            continue
        kept.append(t)
        i += 1
    out = re.sub(r"[^a-z0-9]+", "-", "-".join(kept)).strip("-")
    return out[:95] or "unknown-cpu"


def _read(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def _parse_cpulist(text: Optional[str]) -> List[int]:
    cpus: List[int] = []
    if not text:
        return cpus
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            cpus.extend(range(int(a), int(b) + 1))
        else:
            cpus.append(int(part))
    return cpus


def _sysctl(name: str) -> Optional[str]:
    try:
        r = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_brand() -> str:
    system = platform.system()
    if system == "Windows":
        try:
            import winreg  # type: ignore

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                return str(val).strip()
        except OSError:
            pass
    elif system == "Linux":
        text = _read("/proc/cpuinfo") or ""
        impl = part = None
        for line in text.splitlines():
            key, _, val = line.partition(":")
            key = key.strip()
            if key == "model name":
                return val.strip()
            if key == "CPU implementer" and impl is None:
                impl = int(val.strip(), 0)
            if key == "CPU part" and part is None:
                part = int(val.strip(), 0)
        if impl is not None and part is not None:
            return _ARM_PARTS.get((impl, part), "arm implementer 0x%02x part 0x%03x" % (impl, part))
    elif system == "Darwin":
        val = _sysctl("machdep.cpu.brand_string")
        if val:
            return val
    return platform.processor() or "unknown cpu"


def _windows_topology() -> Dict[str, Any]:
    """Cores, efficiency classes and caches from GetLogicalProcessorInformationEx (RelationAll)."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    fn = k32.GetLogicalProcessorInformationEx
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    fn.restype = ctypes.c_int
    relation_all = 0xFFFF
    size = ctypes.c_uint32(0)
    fn(relation_all, None, ctypes.byref(size))
    buf = ctypes.create_string_buffer(size.value)
    if not size.value or not fn(relation_all, buf, ctypes.byref(size)):
        return {}
    raw = buf.raw[: size.value]
    cores: List[Dict[str, Any]] = []
    caches: List[Dict[str, Any]] = []
    off = 0
    while off + 8 <= len(raw):
        rel, rec = struct.unpack_from("<II", raw, off)
        if rec == 0:
            break
        if rel == 0:  # RelationProcessorCore: PROCESSOR_RELATIONSHIP
            flags, eff = struct.unpack_from("<BB", raw, off + 8)
            (group_count,) = struct.unpack_from("<H", raw, off + 30)
            masks = []
            for g in range(group_count):
                mask, grp = struct.unpack_from("<QH", raw, off + 32 + 16 * g)
                masks.append((grp, mask))
            cores.append({"efficiency_class": eff, "smt": bool(flags & 1), "masks": masks})
        elif rel == 2:  # RelationCache: CACHE_RELATIONSHIP
            level, _assoc, _line, csize, ctype = struct.unpack_from("<BBHII", raw, off + 8)
            mask, grp = struct.unpack_from("<QH", raw, off + 8 + 32)
            caches.append({"level": level, "size": csize, "type": ctype, "group": grp, "mask": mask})
        off += rec
    return {"cores": cores, "caches": caches}


def _linux_core_count(cpus: Iterable[int]) -> int:
    seen = set()
    for c in cpus:
        pkg = _read("/sys/devices/system/cpu/cpu%d/topology/physical_package_id" % c) or "0"
        core = _read("/sys/devices/system/cpu/cpu%d/topology/core_id" % c) or str(c)
        seen.add((pkg, core))
    return len(seen)


def pick_cpu() -> Optional[int]:
    """A logical CPU on a top-performance core that does not share a core with cpu 0."""
    system = platform.system()
    if system == "Windows":
        topo = _windows_topology()
        cores = topo.get("cores", [])
        if not cores:
            return 0
        best = max(c["efficiency_class"] for c in cores)
        for c in cores:
            if c["efficiency_class"] != best or not c["masks"]:
                continue
            grp, mask = c["masks"][0]
            if grp == 0 and mask and not (mask & 1):
                return (mask & -mask).bit_length() - 1
        return 0
    if system == "Linux":
        online = _parse_cpulist(_read("/sys/devices/system/cpu/online"))
        if not online:
            return 0
        cand = online
        perf = _parse_cpulist(_read("/sys/devices/cpu_core/cpus"))
        if perf:
            cand = [c for c in cand if c in set(perf)]
        else:
            caps = {c: _read("/sys/devices/system/cpu/cpu%d/cpu_capacity" % c) for c in cand}
            if all(v is not None for v in caps.values()) and caps:
                top = max(int(v) for v in caps.values() if v is not None)
                cand = [c for c in cand if int(caps[c] or 0) == top]
        sib0 = set(_parse_cpulist(_read("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list"))) | {0}
        for c in cand:
            if c not in sib0:
                return c
        rest = [c for c in online if c != 0]
        return rest[0] if rest else 0
    return None


def pin_process(cpu: Optional[int]) -> Dict[str, Any]:
    if cpu is None:
        return {"pinned": False, "cpu": None, "note": "no process affinity API on this platform"}
    system = platform.system()
    try:
        if system == "Windows":
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            k32.SetProcessAffinityMask.restype = ctypes.c_int
            if cpu >= 64:
                return {"pinned": False, "cpu": cpu, "note": "cpu outside processor group 0"}
            ok = k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 1 << cpu)
            if not ok:
                return {"pinned": False, "cpu": cpu, "note": "SetProcessAffinityMask failed (%d)" % ctypes.get_last_error()}
            return {"pinned": True, "cpu": cpu, "note": "SetProcessAffinityMask to logical cpu %d" % cpu}
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {cpu})
            return {"pinned": True, "cpu": cpu, "note": "sched_setaffinity to logical cpu %d" % cpu}
    except OSError as exc:
        return {"pinned": False, "cpu": cpu, "note": "pinning failed: %s" % exc}
    return {"pinned": False, "cpu": cpu, "note": "no process affinity API on this platform"}


def _isa_flags() -> Dict[str, Any]:
    """A small ISA summary (the C probe, nd_calibrate --machine, records the full set)."""
    system = platform.system()
    arch = arch_slug()
    flags: Dict[str, bool] = {}
    source = "none"
    if system == "Windows":
        k32 = ctypes.WinDLL("kernel32")
        k32.IsProcessorFeaturePresent.argtypes = [ctypes.c_uint32]
        k32.IsProcessorFeaturePresent.restype = ctypes.c_int
        if arch == "x64":
            # PF_SSE4_2 = 38, PF_AVX = 39, PF_AVX2 = 40, PF_AVX512F = 41 (winnt.h)
            for name, pf in (("sse4.2", 38), ("avx", 39), ("avx2", 40), ("avx512f", 41)):
                flags[name] = bool(k32.IsProcessorFeaturePresent(pf))
        elif arch == "arm64":
            flags["neon"] = True
            # PF_ARM_V82_DP = 43, PF_ARM_SVE = 46 (winnt.h)
            flags["dotprod"] = bool(k32.IsProcessorFeaturePresent(43))
            flags["sve"] = bool(k32.IsProcessorFeaturePresent(46))
        source = "IsProcessorFeaturePresent"
    elif system == "Linux":
        text = _read("/proc/cpuinfo") or ""
        words = set()
        for line in text.splitlines():
            key, _, val = line.partition(":")
            if key.strip() in ("flags", "Features"):
                words.update(val.split())
                break
        if arch == "x64":
            for name, word in (("sse4.2", "sse4_2"), ("avx", "avx"), ("avx2", "avx2"), ("fma", "fma"),
                               ("f16c", "f16c"), ("avx512f", "avx512f"), ("avx512bw", "avx512bw"),
                               ("avx512_fp16", "avx512_fp16"), ("avx512_bf16", "avx512_bf16"),
                               ("amx_tile", "amx_tile")):
                flags[name] = word in words
        elif arch == "arm64":
            flags["neon"] = "asimd" in words
            flags["fp16"] = "asimdhp" in words and "fphp" in words
            for name in ("asimddp", "i8mm", "bf16", "sve", "sve2", "sme"):
                flags["dotprod" if name == "asimddp" else name] = name in words
        source = "/proc/cpuinfo"
    elif system == "Darwin":
        if arch == "arm64":
            flags["neon"] = True
            for name, key in (("fp16", "FEAT_FP16"), ("dotprod", "FEAT_DotProd"), ("i8mm", "FEAT_I8MM"),
                              ("bf16", "FEAT_BF16"), ("sme", "FEAT_SME")):
                flags[name] = _sysctl("hw.optional.arm." + key) == "1"
        else:
            for name, key in (("avx2", "hw.optional.avx2_0"), ("avx512f", "hw.optional.avx512f")):
                flags[name] = _sysctl(key) == "1"
        source = "sysctl"
    return {"isa": flags, "isa_source": source}


_WINDOWS_POWER_PLANS = {
    "381b4222-f694-41f0-9685-ff5bb260df2e": "Balanced",
    "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c": "High performance",
    "a1841308-3541-4fab-bc81-f71556f20b4a": "Power saver",
    "e9a42b02-d5df-448d-aa00-03f14749eb61": "Ultimate Performance",
}


def _power_setting() -> Optional[str]:
    system = platform.system()
    if system == "Windows":
        try:
            r = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=5)
            m = re.search(r"([0-9a-fA-F]{8}-[0-9a-fA-F-]{27})", r.stdout or "")
            if m:
                guid = m.group(1).lower()
                return "power plan: " + _WINDOWS_POWER_PLANS.get(guid, "custom " + guid)
        except (OSError, subprocess.SubprocessError):
            return None
    elif system == "Linux":
        gov = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        boost = _read("/sys/devices/system/cpu/cpufreq/boost")
        no_turbo = _read("/sys/devices/system/cpu/intel_pstate/no_turbo")
        parts = []
        if gov:
            parts.append("governor: " + gov)
        if boost is not None:
            parts.append("boost: " + boost)
        if no_turbo is not None:
            parts.append("intel_pstate no_turbo: " + no_turbo)
        return ", ".join(parts) or None
    return None


def background_load(interval_s: float = 0.5) -> Dict[str, Any]:
    """Share of CPU time the whole machine spent busy over a short interval, before measuring."""
    system = platform.system()
    try:
        if system == "Windows":
            k32 = ctypes.WinDLL("kernel32")

            def sample() -> tuple:
                idle, kern, user = (ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64())
                k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
                return idle.value, kern.value + user.value  # kernel time includes idle time

            i0, t0 = sample()
            time.sleep(interval_s)
            i1, t1 = sample()
            busy = 1.0 - (i1 - i0) / max(1, t1 - t0)
            return {"busy_percent": round(100.0 * busy, 1), "interval_s": interval_s, "method": "GetSystemTimes"}
        if system == "Linux":
            def sample() -> tuple:
                vals = [int(v) for v in (_read("/proc/stat") or "cpu 0").splitlines()[0].split()[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                return idle, sum(vals)

            i0, t0 = sample()
            time.sleep(interval_s)
            i1, t1 = sample()
            busy = 1.0 - (i1 - i0) / max(1, t1 - t0)
            return {"busy_percent": round(100.0 * busy, 1), "interval_s": interval_s, "method": "/proc/stat"}
        if hasattr(os, "getloadavg"):
            la = os.getloadavg()[0]
            return {"load_average_1min": la, "per_cpu": la / (os.cpu_count() or 1), "method": "getloadavg"}
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    return {"method": "unavailable"}


def machine_info() -> Dict[str, Any]:
    brand = cpu_brand()
    slug = cpu_slug(brand)
    info: Dict[str, Any] = {
        "machine_id": "%s-%s-%s" % (os_slug(), arch_slug(), slug),
        "os": os_slug(),
        "arch": arch_slug(),
        "cpu_brand": brand,
        "cpu_slug": slug,
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count() or 0,
        "physical_cores": 0,
        "perf_cores": 0,
        "efficiency_cores": 0,
        "caches": {},
        "power": _power_setting(),
        "background_load": background_load(),
        "python": "%s %s" % (platform.python_implementation(), platform.python_version()),
    }
    system = platform.system()
    try:
        if system == "Windows":
            topo = _windows_topology()
            cores = topo.get("cores", [])
            info["physical_cores"] = len(cores)
            if cores:
                classes = [c["efficiency_class"] for c in cores]
                if max(classes) > min(classes):
                    info["perf_cores"] = sum(1 for c in classes if c == max(classes))
                    info["efficiency_cores"] = len(cores) - info["perf_cores"]
            ref = pick_cpu() or 0
            caches: Dict[str, Any] = {"reference_cpu": ref}
            names = {(1, 2): "l1d_bytes", (1, 1): "l1i_bytes", (2, 0): "l2_bytes", (3, 0): "l3_bytes"}
            for c in topo.get("caches", []):
                key = names.get((c["level"], c["type"] if c["level"] == 1 else 0))
                if key and c["group"] == 0 and (c["mask"] >> ref) & 1:
                    caches[key] = c["size"]
            info["caches"] = caches
        elif system == "Linux":
            online = _parse_cpulist(_read("/sys/devices/system/cpu/online"))
            info["physical_cores"] = _linux_core_count(online)
            perf = _parse_cpulist(_read("/sys/devices/cpu_core/cpus"))
            atom = _parse_cpulist(_read("/sys/devices/cpu_atom/cpus"))
            if perf:
                info["perf_cores"] = _linux_core_count(perf)
                info["efficiency_cores"] = _linux_core_count(atom)
            ref = pick_cpu() or 0
            caches = {"reference_cpu": ref}
            for idx in range(10):
                base = "/sys/devices/system/cpu/cpu%d/cache/index%d/" % (ref, idx)
                level = _read(base + "level")
                if level is None:
                    break
                ctype = _read(base + "type") or ""
                size = (_read(base + "size") or "0").upper()
                mult = 1024 if size.endswith("K") else 1024 * 1024 if size.endswith("M") else 1
                val = int(re.sub(r"[^0-9]", "", size) or 0) * mult
                key = {("1", "Data"): "l1d_bytes", ("1", "Instruction"): "l1i_bytes"}.get((level, ctype))
                if key is None and ctype == "Unified":
                    key = "l%s_bytes" % level
                if key:
                    caches[key] = val
            info["caches"] = caches
        elif system == "Darwin":
            def num(name: str) -> int:
                v = _sysctl(name)
                return int(v) if v and v.isdigit() else 0

            info["physical_cores"] = num("hw.physicalcpu")
            if num("hw.nperflevels") >= 2:
                info["perf_cores"] = num("hw.perflevel0.physicalcpu")
                info["efficiency_cores"] = num("hw.perflevel1.physicalcpu")
            info["caches"] = {
                "l1d_bytes": num("hw.perflevel0.l1dcachesize") or num("hw.l1dcachesize"),
                "l2_bytes": num("hw.perflevel0.l2cachesize") or num("hw.l2cachesize"),
            }
    except (OSError, ValueError, struct.error):
        pass
    info.update(_isa_flags())
    return info


# ------------------------------------------------------------------------------------------------
# Timing and memory
# ------------------------------------------------------------------------------------------------


def time_stmt(stmt: str, ns: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Min-of-N timing of one statement, per call, in nanoseconds.

    The statement is compiled into timeit's loop, so the per-call figure includes only the
    interpreter's loop overhead (measured separately as the 'loop_overhead' case).
    """
    timer = timeit.Timer(stmt, globals=ns, timer=time.perf_counter_ns)
    target = int(args.target_ms * 1e6)
    budget = int(args.budget_s * 1e9)
    for _ in range(max(0, args.warmup)):
        timer.timeit(1)
    inner = 1
    while True:
        dt = timer.timeit(inner)
        if dt >= target or inner >= 100_000_000:
            break
        scale = 100.0 if dt <= 0 else min(100.0, max(2.0, 1.25 * target / dt))
        inner = min(int(inner * scale), 100_000_000)
    samples: List[float] = []
    spent = 0
    for i in range(max(1, args.repeat)):
        if i >= args.min_repeat and spent >= budget:
            break
        dt = timer.timeit(inner)
        spent += dt
        samples.append(dt / inner)
    samples.sort()
    n = len(samples)
    median = samples[n // 2] if n % 2 else 0.5 * (samples[n // 2 - 1] + samples[n // 2])
    return {
        "inner": inner,
        "samples": n,
        "min_ns": samples[0],
        "median_ns": median,
        "mean_ns": sum(samples) / n,
        "max_ns": samples[-1],
    }


def measure_memory(stmt: str, is_expr: bool, ns: Dict[str, Any], domain: Optional[int]) -> Dict[str, Any]:
    """One traced call: peak traced bytes above the pre-call level, and the blocks of the given
    tracemalloc domain that are still alive afterwards (the result buffers).

    tracemalloc records live blocks and a peak, not allocation events, so temporaries that are
    freed inside the call show up only through peak_bytes.
    """
    import tracemalloc

    code = compile("_nd_result = (%s)" % stmt if is_expr else stmt, "<bench-mem>", "exec")
    exec(code, ns)  # untraced warm call (lazy initialisation must not count)
    ns.pop("_nd_result", None)
    gc.collect()
    tracemalloc.start(1)
    try:
        snap0 = tracemalloc.take_snapshot()
        base, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        exec(code, ns)
        cur, peak = tracemalloc.get_traced_memory()
        snap1 = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()
    ns.pop("_nd_result", None)

    def count(snap: Any) -> tuple:
        if domain is not None:
            snap = snap.filter_traces([tracemalloc.DomainFilter(True, domain)])
        traces = snap.traces
        return len(traces), sum(t.size for t in traces)

    n0, b0 = count(snap0)
    n1, b1 = count(snap1)
    return {
        "peak_bytes": max(0, peak - base),
        "live_blocks": n1 - n0,
        "live_bytes": b1 - b0,
        "net_bytes": cur - base,
        "domain": domain,
    }


# ------------------------------------------------------------------------------------------------
# Cases
# ------------------------------------------------------------------------------------------------


class Case:
    """One timed operation. `setup` returns the namespace the statement runs in."""

    def __init__(self, id: str, group: str, desc: str, stmt: str, setup: Callable[[], Dict[str, Any]], *,
                 dtype: Optional[str] = None, shape: Optional[List[int]] = None, n: Optional[int] = None,
                 bytes: Optional[float] = None, elems: Optional[float] = None, flops: Optional[float] = None,
                 expr: bool = True, mem: bool = True, note: Optional[str] = None) -> None:
        self.id = id
        self.group = group
        self.desc = desc
        self.stmt = stmt
        self.setup = setup
        self.dtype = dtype
        self.shape = shape
        self.n = n
        self.bytes = bytes
        self.elems = elems
        self.flops = flops
        self.expr = expr
        self.mem = mem
        self.note = note


def fmt_time(ns: Optional[float]) -> str:
    if ns is None or not math.isfinite(ns):
        return "-"
    if ns < 1e3:
        return "%.1f ns" % ns
    if ns < 1e6:
        return "%.2f us" % (ns / 1e3)
    if ns < 1e9:
        return "%.2f ms" % (ns / 1e6)
    return "%.2f s" % (ns / 1e9)


MemProbe = Callable[[Case, Dict[str, Any]], Optional[Dict[str, Any]]]


def run_cases(cases: List[Case], args: argparse.Namespace, mem_probe: Optional[MemProbe]) -> List[Dict[str, Any]]:
    """Times every selected case; mem_probe(case, namespace), when given, adds the memory columns."""
    pattern = re.compile(args.only) if args.only else None
    out: List[Dict[str, Any]] = []
    print("%-40s %12s %12s %9s %9s %11s" % ("case", "min", "median", "GB/s", "Gelem/s", "peak MiB"))
    for case in cases:
        if pattern and not pattern.search(case.id):
            continue
        rec: Dict[str, Any] = {
            "id": case.id, "group": case.group, "desc": case.desc, "stmt": case.stmt,
            "dtype": case.dtype, "shape": case.shape, "n": case.n,
            "bytes": case.bytes, "elems": case.elems, "flops": case.flops, "note": case.note,
        }
        try:
            ns = case.setup()
            rec.update(time_stmt(case.stmt, ns, args))
            t = rec["min_ns"]
            rec["gbps"] = case.bytes / t if case.bytes and t > 0 else None
            rec["gelems"] = case.elems / t if case.elems and t > 0 else None
            rec["gflops"] = case.flops / t if case.flops and t > 0 else None
            rec["mem"] = mem_probe(case, ns) if (mem_probe is not None and case.mem) else None
            del ns
        except Exception as exc:  # recorded, not fatal: one unsupported op must not stop the run
            rec["error"] = "%s: %s" % (type(exc).__name__, exc)
        gc.collect()
        out.append(rec)
        if "error" in rec:
            print("%-40s ERROR %s" % (case.id, rec["error"]))
        else:
            mem = rec.get("mem") or {}
            peak = mem.get("peak_bytes")
            print("%-40s %12s %12s %9s %9s %11s" % (
                case.id, fmt_time(rec["min_ns"]), fmt_time(rec["median_ns"]),
                "%.2f" % rec["gbps"] if rec.get("gbps") else "-",
                "%.3f" % rec["gelems"] if rec.get("gelems") else "-",
                "%.2f" % (peak / 2**20) if isinstance(peak, (int, float)) else "-"))
        sys.stdout.flush()
    return out


# ------------------------------------------------------------------------------------------------
# Output
# ------------------------------------------------------------------------------------------------


def _clean(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def default_out_path(machine_id: str, library: str, threads: str, session: int = 1) -> Path:
    suffix = "" if threads == "1" else "-threads-%s" % threads
    if session > 1:
        suffix += "-s%d" % session
    return RESULTS_DIR / ("%s-%s%s.json" % (machine_id, library, suffix))


def output_path(args: argparse.Namespace, machine_id: str, library: str) -> Path:
    """Resolves --session 'next' to a number (stored back in args.session) and returns the JSON path.

    Every session is its own file, so a later session never overwrites an earlier one; report.py
    takes the best (minimum) time per case over all sessions and lists each session separately.
    """
    if args.session == "next":
        s = 1
        while default_out_path(machine_id, library, args.threads, s).exists():
            s += 1
        args.session = s
    if args.out:
        return Path(args.out)
    return default_out_path(machine_id, library, args.threads, args.session)


def write_json(path: Path, doc: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_clean(doc), f, indent=2, allow_nan=False)
        f.write("\n")


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def settings_dict(args: argparse.Namespace, pin: Dict[str, Any], env: Dict[str, str]) -> Dict[str, Any]:
    return {
        "threads": args.threads,
        "session": args.session,
        "thread_env": env,
        "pin": pin,
        "repeat_max": args.repeat,
        "repeat_min": args.min_repeat,
        "target_sample_ms": args.target_ms,
        "budget_per_case_s": args.budget_s,
        "warmup_calls": args.warmup,
        "quick": bool(args.quick),
        "timer": "time.perf_counter_ns via timeit (garbage collector disabled while timing)",
        "timer_resolution_s": time.get_clock_info("perf_counter").resolution,
    }


def setup_pinning(args: argparse.Namespace) -> Dict[str, Any]:
    if args.pin == "none" or (args.pin == "auto" and args.threads != "1"):
        return {"pinned": False, "cpu": None, "note": "not pinned"}
    cpu = pick_cpu() if args.pin == "auto" else int(args.pin)
    return pin_process(cpu)
