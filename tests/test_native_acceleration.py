"""Equivalence and determinism tests for the accelerated kernels.

Two kinds of change are covered here.

* **The compiled C++ Genz kernel.** It performs the same arithmetic per row as
  the Python implementation, but with the normal CDF and its inverse computed
  from their own rational approximations (Cephes / AS241). Results must agree
  to floating-point roundoff, not bit-for-bit.
* **Vectorised Python kernels.** The trivariate quadrature and Spearman matrix
  were rearranged to evaluate whole batches at once. The arithmetic per row is
  unchanged, so those results must be bit-identical.

Thread count must never change a result: rows are independent, and each row's
operations are identical whatever the schedule.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import ndtr, ndtri
from scipy.stats import chi2, qmc, spearmanr

import rcopula as rc
from rcopula.dependence import cor_spearman
from rcopula.special import mvtnorm
from rcopula.special.mvtnorm import (
    _QMC_SEED,
    _SCALED_LIMIT_CAP,
    _TVN_NODES,
    _genz_transform,
    _genz_transform_scaled,
    _scale_limits,
    bvn_cdf,
    mvn_cdf,
    mvt_cdf,
    tvn_cdf,
)

NATIVE = mvtnorm._native
needs_native = pytest.mark.skipif(NATIVE is None, reason="compiled extension is not built")

#: Roundoff bound for kernels that use a different (equally accurate) normal
#: CDF approximation. Measured deviations are ~1e-15 for one transform and
#: ~6e-13 for an averaged 65536-point Genz estimate.
KERNEL_TOL = 1e-11


def _corr(dim: int, rho: float = 0.5) -> np.ndarray:
    return np.eye(dim) * rho + (1.0 - rho)


def _ordered_inputs(x: np.ndarray, corr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x, axis=1)
    upper = np.take_along_axis(x, order, axis=1)
    chol = np.stack([np.linalg.cholesky(corr[np.ix_(o, o)]) for o in order])
    return upper, chol


# ---------------------------------------------------------------------------
# Scalar primitives
# ---------------------------------------------------------------------------


@needs_native
def test_normal_cdf_matches_scipy_across_the_representable_range() -> None:
    x = np.concatenate([np.linspace(-12.0, 12.0, 4801), [-1e-16, 0.0, 1e-16]])
    got = np.array([NATIVE.normal_cdf(float(v)) for v in x])
    assert np.max(np.abs(got - ndtr(x))) < 1e-14


@needs_native
@pytest.mark.parametrize("p", [1e-16, 1e-12, 1e-8, 1e-4, 0.025, 0.075, 0.3, 0.5, 0.925, 0.99])
def test_normal_ppf_matches_scipy(p: float) -> None:
    for prob in (p, 1.0 - p):
        assert NATIVE.normal_ppf(prob) == pytest.approx(float(ndtri(prob)), abs=1e-13)


@needs_native
@pytest.mark.parametrize("p", [5e-324, 1e-320, 1e-310, 1e-300, 1e-200, 1e-100, 1e-50])
def test_normal_ppf_matches_scipy_in_the_deep_tail(p: float) -> None:
    # Wichura's second tail rational covers the whole half-line r > 5, all the
    # way to denormal p where r ~ 27.3. There is no fallback approximation, so
    # the quantile tracks scipy to roundoff even at depths the Genz transform
    # itself can never reach (it clips its arguments at 1e-16).
    assert NATIVE.normal_ppf(p) == pytest.approx(float(ndtri(p)), abs=1e-13)


@needs_native
def test_scalar_primitives_saturate_like_scipy() -> None:
    assert NATIVE.normal_cdf(-40.0) == 0.0
    assert NATIVE.normal_cdf(40.0) == 1.0
    assert NATIVE.normal_ppf(0.0) == -np.inf
    assert NATIVE.normal_ppf(1.0) == np.inf


# ---------------------------------------------------------------------------
# Genz transform: native vs the Python reference
# ---------------------------------------------------------------------------


def _genz_inputs(dim: int, rows: int, n_points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2026 + dim * 100 + rows)
    x = rng.normal(size=(rows, dim))
    corr = _corr(dim)
    upper, chol = _ordered_inputs(x, corr)
    w = qmc.Sobol(d=dim - 1, scramble=True, seed=_QMC_SEED).random(n_points)
    return upper, chol, w


@needs_native
@pytest.mark.parametrize("dim", [4, 5, 8])
@pytest.mark.parametrize("n_points", [2048, 8192])
def test_genz_batch_matches_the_python_reference(dim: int, n_points: int) -> None:
    upper, chol, w = _genz_inputs(dim, 25, n_points)
    reference = np.array(
        [_genz_transform(upper[j], chol[j], w).mean() for j in range(upper.shape[0])]
    )
    got = NATIVE.genz_batch(upper, chol, w, 4)
    assert np.max(np.abs(got - reference)) < KERNEL_TOL


@needs_native
def test_genz_batch_at_the_default_point_count(dim: int = 5) -> None:
    upper, chol, w = _genz_inputs(dim, 12, 2**16)
    reference = np.array(
        [_genz_transform(upper[j], chol[j], w).mean() for j in range(upper.shape[0])]
    )
    assert np.max(np.abs(NATIVE.genz_batch(upper, chol, w, 1) - reference)) < KERNEL_TOL


@needs_native
@pytest.mark.parametrize("threads", [1, 2, 4, 8])
def test_thread_count_does_not_change_results(threads: int) -> None:
    upper, chol, w = _genz_inputs(6, 40, 4096)
    baseline = NATIVE.genz_batch(upper, chol, w, 1)
    assert np.array_equal(NATIVE.genz_batch(upper, chol, w, threads), baseline)


@needs_native
def test_repeated_calls_are_bit_identical() -> None:
    upper, chol, w = _genz_inputs(5, 20, 2048)
    assert np.array_equal(
        NATIVE.genz_batch(upper, chol, w, 3), NATIVE.genz_batch(upper, chol, w, 3)
    )


@needs_native
@pytest.mark.parametrize("dim", [4, 5])
def test_scaled_genz_matches_the_python_reference(dim: int) -> None:
    rows, n_points, df = 20, 4096, 5.0
    upper, chol, _ = _genz_inputs(dim, rows, n_points)
    w = qmc.Sobol(d=dim, scramble=True, seed=_QMC_SEED).random(n_points)
    scale = np.sqrt(chi2.ppf(np.clip(w[:, 0], 1e-16, 1.0 - 1e-16), df) / df)
    rest = w[:, 1:]
    reference = np.array(
        [_genz_transform_scaled(upper[j], chol[j], rest, scale).mean() for j in range(rows)]
    )
    got = NATIVE.genz_scaled_batch(upper, chol, rest, scale, 4, _SCALED_LIMIT_CAP)
    assert np.max(np.abs(got - reference)) < KERNEL_TOL


@needs_native
def test_scaled_genz_is_thread_invariant() -> None:
    dim, rows, n_points = 5, 16, 2048
    upper, chol, _ = _genz_inputs(dim, rows, n_points)
    w = qmc.Sobol(d=dim, scramble=True, seed=_QMC_SEED).random(n_points)
    scale = np.sqrt(chi2.ppf(np.clip(w[:, 0], 1e-16, 1.0 - 1e-16), 4.0) / 4.0)
    rest = w[:, 1:]
    assert np.array_equal(
        NATIVE.genz_scaled_batch(upper, chol, rest, scale, 1, _SCALED_LIMIT_CAP),
        NATIVE.genz_scaled_batch(upper, chol, rest, scale, 4, _SCALED_LIMIT_CAP),
    )


@needs_native
def test_batch_validation_rejects_wrong_shapes() -> None:
    upper, chol, w = _genz_inputs(5, 4, 128)
    with pytest.raises(ValueError):
        NATIVE.genz_batch(upper[:, :4], chol, w, 1)
    with pytest.raises(ValueError):
        NATIVE.genz_batch(upper, chol[:, :4, :4], w, 1)
    with pytest.raises(ValueError):
        NATIVE.genz_batch(upper, chol, w[:, :3], 1)


# ---------------------------------------------------------------------------
# mvn_cdf / mvt_cdf: native path vs the pure-Python fallback
# ---------------------------------------------------------------------------


@needs_native
@pytest.mark.parametrize("dim", [4, 5])
def test_mvn_cdf_native_matches_fallback(monkeypatch: pytest.MonkeyPatch, dim: int) -> None:
    rng = np.random.default_rng(7 + dim)
    x = np.clip(rng.normal(size=(40, dim)), -4.0, 4.0)
    corr = _corr(dim)
    native_values = mvn_cdf(x, corr, n_points=8192, n_threads=4)
    monkeypatch.setattr(mvtnorm, "_native", None)
    fallback = mvn_cdf(x, corr, n_points=8192)
    assert np.max(np.abs(native_values - fallback)) < KERNEL_TOL


@needs_native
def test_mvn_cdf_with_infinite_limits_matches_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(11)
    x = np.clip(rng.normal(size=(60, 5)), -4.0, 4.0)
    x[rng.uniform(size=x.shape) < 0.2] = np.inf
    x[:3] = -np.inf
    x[3:5] = np.nan
    x[5:7] = np.inf
    corr = _corr(5)
    native_values = mvn_cdf(x, corr, n_points=4096, n_threads=4)
    monkeypatch.setattr(mvtnorm, "_native", None)
    fallback = mvn_cdf(x, corr, n_points=4096)
    assert np.max(np.abs(native_values - fallback)) < KERNEL_TOL
    assert np.all(native_values[:3] == 0.0)
    assert np.all(native_values[5:7] == 1.0)


@needs_native
@pytest.mark.parametrize("dim", [4, 5])
def test_mvt_cdf_native_matches_fallback(monkeypatch: pytest.MonkeyPatch, dim: int) -> None:
    rng = np.random.default_rng(31 + dim)
    x = np.clip(rng.normal(size=(30, dim)), -4.0, 4.0)
    corr = _corr(dim)
    native_values = mvt_cdf(x, corr, 5.0, n_points=8192, n_threads=4)
    monkeypatch.setattr(mvtnorm, "_native", None)
    fallback = mvt_cdf(x, corr, 5.0, n_points=8192)
    assert np.max(np.abs(native_values - fallback)) < KERNEL_TOL


# ---------------------------------------------------------------------------
# Vectorised trivariate quadrature: bit-identical to the per-row loop
# ---------------------------------------------------------------------------


def _tvn_row_reference(x: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """The original per-row loop, kept here as the equivalence oracle."""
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


def test_tvn_vectorised_is_bit_identical_to_the_per_row_loop() -> None:
    corr = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    rng = np.random.default_rng(19)
    x = np.clip(rng.normal(size=(300, 3)), -4.0, 4.0)
    x[0] = [0.3, -0.2, 1e40]  # window capped at 8.5
    x[1] = [0.3, -0.2, -30.0]  # c <= lo: probability 0
    x[2] = [0.0, 0.0, 0.0]
    x[3] = [1e30, -1e30, 0.5]
    assert np.array_equal(tvn_cdf(x, corr), _tvn_row_reference(x, corr))


def test_tvn_single_row_shape_is_preserved() -> None:
    corr = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    row = np.array([0.0, 0.0, 0.0])
    assert np.array_equal(tvn_cdf(row, corr), _tvn_row_reference(row[None, :], corr))


def test_tvn_delegates_through_the_same_qmc_route_on_a_degenerate_direction() -> None:
    # |rho_13| = 1 makes the conditioning integral undefined, so tvn_cdf hands
    # the problem to the QMC route. That route needs a positive-definite matrix,
    # so both paths must raise the same error here; the point is that tvn_cdf
    # does not silently return a wrong number.
    corr = np.array([[1.0, 0.5, 1.0], [0.5, 1.0, 0.5], [1.0, 0.5, 1.0]])
    x = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    with pytest.raises(np.linalg.LinAlgError):
        tvn_cdf(x, corr)
    with pytest.raises(np.linalg.LinAlgError):
        mvtnorm._mvn_cdf_qmc(x, corr, None)


# ---------------------------------------------------------------------------
# mvt_cdf at d <= 3: vectorised quadrature vs the original loop
# ---------------------------------------------------------------------------


def _mvt_low_dim_reference(x: np.ndarray, corr: np.ndarray, df: float) -> np.ndarray:
    """The original d <= 3 radial loop, with the per-row trivariate oracle."""
    if df < 2.0:
        nodes, weights = np.polynomial.legendre.leggauss(2 * mvtnorm._T_RADIAL_NODES)
        q = 0.5 * (nodes + 1.0)
        s_nodes = np.sqrt(chi2.ppf(q, df) / df)
        s_weights = 0.5 * weights
    else:
        nodes, weights = np.polynomial.legendre.leggauss(mvtnorm._T_RADIAL_NODES)
        s_lo = float(np.sqrt(chi2.ppf(1e-15, df) / df))
        s_hi = float(np.sqrt(chi2.ppf(1.0 - 1e-15, df) / df))
        s_nodes = 0.5 * (s_hi - s_lo) * nodes + 0.5 * (s_hi + s_lo)
        half = df / 2.0
        s_weights = (0.5 * (s_hi - s_lo) * weights) * np.exp(
            np.log(2.0)
            + half * np.log(half)
            - mvtnorm.gammaln(half)
            + (df - 1.0) * np.log(s_nodes)
            - half * s_nodes**2
        )
    out = np.zeros(x.shape[0])
    for weight, scale in zip(s_weights, s_nodes, strict=True):
        if weight == 0.0:
            continue
        out += weight * _tvn_row_reference(_scale_limits(x, scale), corr)
    return out


@pytest.mark.parametrize("df", [0.5, 2.0, 5.0])
def test_mvt_low_dim_vectorised_matches_the_per_row_loop(df: float) -> None:
    corr = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    rng = np.random.default_rng(23)
    x = np.clip(rng.normal(size=(80, 3)), -4.0, 4.0)
    got = mvt_cdf(x, corr, df)
    assert np.array_equal(got, _mvt_low_dim_reference(x, corr, df))


# ---------------------------------------------------------------------------
# Spearman matrix: vectorised ranks vs per-pair scipy
# ---------------------------------------------------------------------------


def _spearman_loop_reference(x: np.ndarray) -> np.ndarray:
    import warnings

    dim = x.shape[1]
    out = np.eye(dim)
    with warnings.catch_warnings():
        # The suite turns RuntimeWarning into an error; scipy warns on constant
        # or NaN-bearing columns, which is exactly the NaN case being compared.
        warnings.simplefilter("ignore")
        for i in range(dim):
            for j in range(i + 1, dim):
                out[i, j] = out[j, i] = spearmanr(x[:, i], x[:, j]).statistic
    return out


@pytest.mark.parametrize("rows, dim", [(400, 12), (2000, 40)])
def test_cor_spearman_matches_per_pair_scipy(rows: int, dim: int) -> None:
    rng = np.random.default_rng(rows + dim)
    x = rng.normal(size=(rows, dim))
    x[:, 0] = rng.integers(0, 5, size=rows).astype(float)  # heavy ties
    x[:, 1] = np.round(x[:, 1], 1)  # light ties
    assert np.max(np.abs(cor_spearman(x) - _spearman_loop_reference(x))) < 1e-13


def test_cor_spearman_handles_ties_constants_nan_and_infinity() -> None:
    rng = np.random.default_rng(101)
    x = rng.normal(size=(120, 6))
    x[:, 2] = 7.0  # constant column
    x[5, 3] = np.nan  # NaN-bearing column
    x[9, 4] = np.inf  # infinity is a valid rank
    got = cor_spearman(x)
    reference = _spearman_loop_reference(x)
    assert np.array_equal(np.isnan(got), np.isnan(reference))
    finite = ~np.isnan(got)
    assert np.max(np.abs(got[finite] - reference[finite])) < 1e-13


def test_cor_spearman_one_column() -> None:
    assert np.array_equal(cor_spearman(np.arange(10.0).reshape(-1, 1)), np.eye(1))


# ---------------------------------------------------------------------------
# Thread resolution policy
# ---------------------------------------------------------------------------


def test_resolve_threads_explicit_value() -> None:
    assert mvtnorm._resolve_threads(3) == 3


def test_resolve_threads_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        mvtnorm._resolve_threads(0)


def test_resolve_threads_honours_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RCOPULA_THREADS", "2")
    assert mvtnorm._resolve_threads(None) == 2
    monkeypatch.setenv("RCOPULA_THREADS", "not-a-number")
    resolved = mvtnorm._resolve_threads(None)
    assert resolved >= 1


def test_native_available_reports_a_bool() -> None:
    assert isinstance(mvtnorm.native_available(), bool)


# ---------------------------------------------------------------------------
# Packaging contract for the optional extension
# ---------------------------------------------------------------------------


def test_build_config_declares_the_hook_and_ships_the_sources() -> None:
    """The wheel build must keep wiring up the compile hook and the sources.

    Dropping either entry silently degrades every install to pure Python, which
    nothing else in the suite would notice on a machine with a toolchain.
    """
    import sys
    from pathlib import Path

    if sys.version_info >= (3, 11):
        import tomllib
    else:  # tomli is the backport; the dev extra carries it on 3.10
        import tomli as tomllib

    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as fh:
        config = tomllib.load(fh)

    build = config["tool"]["hatch"]["build"]
    assert "custom" in build.get("hooks", {}), "the compile hook is not declared"
    sdist_includes = build["targets"]["sdist"]["include"]
    for required in ("cpp", "hatch_build.py", "benchmarks"):
        assert required in sdist_includes, f"{required} missing from the sdist"
    requires = config["build-system"]["requires"]
    assert any(req.split(">=")[0].strip() == "pybind11" for req in requires), requires


# ---------------------------------------------------------------------------
# Copula-level equivalence
# ---------------------------------------------------------------------------


@needs_native
@pytest.mark.parametrize("dim", [4, 5])
def test_gaussian_copula_cdf_matches_fallback(monkeypatch: pytest.MonkeyPatch, dim: int) -> None:
    u = rc.GaussianCopula(0.5, dim=dim).rvs(30, random_state=5)
    copula = rc.GaussianCopula(0.5, dim=dim)
    native_values = copula.cdf(u)
    monkeypatch.setattr(mvtnorm, "_native", None)
    fallback = copula.cdf(u)
    assert np.max(np.abs(native_values - fallback)) < KERNEL_TOL


@needs_native
def test_student_copula_cdf_matches_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    u = rc.StudentCopula(0.5, dim=5, df=5.0).rvs(20, random_state=6)
    copula = rc.StudentCopula(0.5, dim=5, df=5.0)
    native_values = copula.cdf(u)
    monkeypatch.setattr(mvtnorm, "_native", None)
    fallback = copula.cdf(u)
    assert np.max(np.abs(native_values - fallback)) < KERNEL_TOL
