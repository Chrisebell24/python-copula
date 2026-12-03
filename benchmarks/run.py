"""Run rcopula's benchmark workloads and report stable timings.

Usage
-----
    python benchmarks/run.py                     # all workloads, 3 repeats
    python benchmarks/run.py --workload mvn_d5,mvn_d8
    python benchmarks/run.py --group mvtnorm
    python benchmarks/run.py --threads 4 --json out.json
    python benchmarks/run.py --no-native --compare baseline.json

Timings are wall-clock medians after one warm-up iteration. They are
machine-dependent; the harness exists to compare configurations on the same
machine (native vs fallback, thread counts, before vs after a change), not to
assert absolute numbers in CI.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rcopula.special.mvtnorm as mvtnorm  # noqa: E402
from benchmarks.workloads import BY_NAME, WORKLOADS  # noqa: E402


def measure(fn: Any, repeat: int, warmup: int) -> dict[str, float | int]:
    """Time ``fn`` after ``warmup`` untimed calls and ``repeat`` timed ones.

    Parameters
    ----------
    fn : callable
        Zero-argument operation to time.
    repeat : int
        Number of timed calls; at least one.
    warmup : int
        Untimed calls before measuring, to settle caches and imports.

    Returns
    -------
    dict
        ``median_ms``, ``min_ms``, ``max_ms`` and ``repeat``.
    """
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "repeat": repeat,
    }


def _metadata(threads: int | None, native: bool) -> dict[str, Any]:
    try:
        import numpy
        import scipy

        numpy_version = numpy.__version__
        scipy_version = scipy.__version__
    except Exception:  # pragma: no cover - numpy/scipy are hard dependencies
        numpy_version = scipy_version = "unknown"
    return {
        "generated": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": numpy_version,
        "scipy": scipy_version,
        "native": native,
        "threads": threads,
        "cpu_count": os.cpu_count(),
    }


def _selected(names: str | None, group: str | None) -> list[Any]:
    if names and names != "all":
        chosen = []
        for name in names.split(","):
            key = name.strip()
            if key not in BY_NAME:
                raise SystemExit(f"unknown workload {key!r}; use --list to see names")
            chosen.append(BY_NAME[key])
        return chosen
    selected = list(WORKLOADS)
    if group:
        selected = [workload for workload in selected if workload.group == group]
        if not selected:
            raise SystemExit(f"no workloads in group {group!r}")
    return selected


def _print_table(results: dict[str, dict[str, Any]], baseline: dict[str, Any] | None) -> None:
    print(f"{'workload':22s} {'median ms':>10s} {'min ms':>10s} {'n':>4s}")
    if baseline:
        print(f"{'':22s} {'speedup':>10s}")
    for name, timing in results.items():
        line = (
            f"{name:22s} {timing['median_ms']:10.1f} {timing['min_ms']:10.1f} {timing['repeat']:4d}"
        )
        if baseline:
            old = baseline.get("results", {}).get(name)
            if old and timing["median_ms"] > 0:
                line += f"   {old['median_ms'] / timing['median_ms']:8.2f}x"
            else:
                line += "        --"
        print(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run rcopula benchmark workloads.")
    parser.add_argument("--workload", help="comma-separated workload names, or 'all'")
    parser.add_argument("--group", help="restrict to one workload group")
    parser.add_argument("--repeat", type=int, default=3, help="timed iterations (default 3)")
    parser.add_argument("--warmup", type=int, default=1, help="warm-up iterations (default 1)")
    parser.add_argument("--threads", type=int, help="threads for the compiled Genz kernel")
    parser.add_argument("--no-native", action="store_true", help="force the pure-Python fallback")
    parser.add_argument("--json", type=Path, help="write timings and metadata to this file")
    parser.add_argument("--compare", type=Path, help="baseline JSON from an earlier run")
    parser.add_argument("--list", action="store_true", help="list workloads and exit")
    args = parser.parse_args(argv)

    if args.list:
        for workload in WORKLOADS:
            print(f"{workload.name:22s} [{workload.group}] {workload.description}")
        return 0

    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1")

    if args.threads is not None:
        if args.threads < 1:
            raise SystemExit("--threads must be at least 1")
        os.environ["RCOPULA_THREADS"] = str(args.threads)

    if args.no_native:
        mvtnorm._native = None

    native = mvtnorm.native_available()
    baseline = None
    if args.compare:
        baseline = json.loads(args.compare.read_text())

    results: dict[str, dict[str, Any]] = {}
    for workload in _selected(args.workload, args.group):
        timing = measure(workload.fn, args.repeat, args.warmup)
        results[workload.name] = timing

    _print_table(results, baseline)

    if args.json:
        payload = {
            "metadata": _metadata(args.threads, native),
            "results": results,
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
