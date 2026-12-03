"""Tests for the benchmark harness and the accelerated fast paths.

The harness itself is always tested: the registry must be well-formed and the
runner must emit parseable JSON. The *performance* assertions are marked
``benchmark`` and skipped unless ``--run-benchmarks`` is passed, because a
wall-clock comparison is only meaningful on a quiet machine with a known
thread count. They compare two implementations of the same arithmetic, not
absolute timings.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from scipy.stats import spearmanr

from benchmarks import run
from benchmarks.workloads import BY_NAME, WORKLOADS
from rcopula.dependence import cor_spearman
from rcopula.special import mvtnorm
from rcopula.special.mvtnorm import _TVN_NODES, bvn_cdf, tvn_cdf

NATIVE = mvtnorm._native


# ---------------------------------------------------------------------------
# Harness correctness (always runs)
# ---------------------------------------------------------------------------


def test_registry_is_well_formed() -> None:
    assert WORKLOADS, "the benchmark registry must not be empty"
    names = [workload.name for workload in WORKLOADS]
    assert len(names) == len(set(names)), "workload names must be unique"
    for workload in WORKLOADS:
        assert callable(workload.fn), workload.name
        assert workload.group and workload.description, workload.name
    assert set(BY_NAME) == set(names)


def test_measure_reports_a_positive_median() -> None:
    result = run.measure(lambda: sum(range(100)), repeat=3, warmup=1)
    assert result["median_ms"] > 0.0
    assert result["min_ms"] <= result["median_ms"] <= result["max_ms"]
    assert result["repeat"] == 3


def test_run_writes_parseable_json(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "timings.json"
    code = run.main(
        ["--workload", "pseudo_obs", "--repeat", "1", "--warmup", "0", "--json", str(out)]
    )
    assert code == 0
    payload = json.loads(out.read_text())
    assert payload["metadata"]["python"]
    assert "pseudo_obs" in payload["results"]
    assert payload["results"]["pseudo_obs"]["median_ms"] > 0.0
    assert "pseudo_obs" in capsys.readouterr().out


def test_run_list_prints_every_workload(capsys: pytest.CaptureFixture[str]) -> None:
    assert run.main(["--list"]) == 0
    printed = capsys.readouterr().out
    for workload in WORKLOADS:
        assert workload.name in printed


def test_run_rejects_unknown_workload() -> None:
    with pytest.raises(SystemExit):
        run.main(["--workload", "does-not-exist"])


# ---------------------------------------------------------------------------
# Performance assertions (opt-in with --run-benchmarks)
# ---------------------------------------------------------------------------


def _spearman_per_pair(x: np.ndarray) -> np.ndarray:
    dim = x.shape[1]
    out = np.eye(dim)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(dim):
            for j in range(i + 1, dim):
                out[i, j] = out[j, i] = spearmanr(x[:, i], x[:, j]).statistic
    return out


def _tvn_per_row(x: np.ndarray, corr: np.ndarray) -> np.ndarray:
    r13, r23, r12 = float(corr[0, 2]), float(corr[1, 2]), float(corr[0, 1])
    s1 = np.sqrt(max(1.0 - r13 * r13, 0.0))
    s2 = np.sqrt(max(1.0 - r23 * r23, 0.0))
    partial = float(np.clip((r12 - r13 * r23) / (s1 * s2), -1.0, 1.0))
    nodes, weights = np.polynomial.legendre.leggauss(_TVN_NODES)
    out = np.empty(x.shape[0])
    for i, (a, b, c) in enumerate(x):
        lo = min(-8.5, c - 8.0)
        c = min(c, 8.5)
        if c <= lo:
            out[i] = 0.0
            continue
        t = 0.5 * (c - lo) * nodes + 0.5 * (c + lo)
        w = 0.5 * (c - lo) * weights
        inner = bvn_cdf((a - r13 * t) / s1, (b - r23 * t) / s2, partial)
        out[i] = float(np.sum(w * np.exp(-0.5 * t * t) / np.sqrt(2.0 * np.pi) * inner))
    return out


@pytest.mark.benchmark
def test_vectorised_spearman_is_much_faster_than_per_pair() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(2000, 40))
    vectorised = run.measure(lambda: cor_spearman(x), repeat=3, warmup=1)["median_ms"]
    reference = run.measure(lambda: _spearman_per_pair(x), repeat=1, warmup=0)["median_ms"]
    assert vectorised < reference / 5.0, (vectorised, reference)


@pytest.mark.benchmark
def test_vectorised_tvn_is_faster_than_per_row() -> None:
    corr = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    x = np.clip(np.random.default_rng(6).normal(size=(1000, 3)), -4.0, 4.0)
    vectorised = run.measure(lambda: tvn_cdf(x, corr), repeat=3, warmup=1)["median_ms"]
    reference = run.measure(lambda: _tvn_per_row(x, corr), repeat=1, warmup=0)["median_ms"]
    assert vectorised < reference / 2.0, (vectorised, reference)


@pytest.mark.benchmark
@pytest.mark.skipif(NATIVE is None, reason="compiled extension is not built")
def test_native_genz_is_faster_than_the_python_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    cores = NATIVE.hardware_concurrency()
    if cores < 2:
        pytest.skip("threading cannot help on a single core")
    rng = np.random.default_rng(8)
    dim, rows = 5, 200
    x = np.clip(rng.normal(size=(rows, dim)), -4.0, 4.0)
    corr = np.eye(dim) * 0.5 + 0.5
    threads = min(4, cores)

    native_ms = run.measure(
        lambda: mvtnorm.mvn_cdf(x, corr, n_points=16384, n_threads=threads),
        repeat=3,
        warmup=1,
    )["median_ms"]
    monkeypatch.setattr(mvtnorm, "_native", None)
    fallback_ms = run.measure(lambda: mvtnorm.mvn_cdf(x, corr, n_points=16384), repeat=1, warmup=0)[
        "median_ms"
    ]
    assert native_ms < fallback_ms / 2.0, (native_ms, fallback_ms, threads)
