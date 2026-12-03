"""A registry of representative, deterministic workloads.

Every workload is a zero-argument callable that performs *only* the operation
being measured: input data is prepared once at import time. Seeds are fixed so
two runs compare like with like, and nothing here reaches the network.

Add a workload by appending a :class:`Workload` to :data:`WORKLOADS`; the
runner discovers it automatically.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

import rcopula as rc
from rcopula.special import mvtnorm

#: One seed for every fixture, so repeated benchmark runs are comparable.
_SEED = 20261201


@dataclass(frozen=True)
class Workload:
    """One named, deterministic benchmark case."""

    name: str
    group: str
    description: str
    fn: Callable[[], Any]


def _equicorrelation(dim: int, rho: float = 0.5) -> np.ndarray:
    """A positive-definite equicorrelation matrix with unit diagonal."""
    return np.eye(dim) * rho + (1.0 - rho)


def _normal_limits(rows: int, dim: int) -> np.ndarray:
    rng = np.random.default_rng(_SEED + rows * 10 + dim)
    return np.clip(rng.normal(size=(rows, dim)), -4.0, 4.0)


def _copula_data(rows: int, dim: int, rho: float = 0.5) -> np.ndarray:
    return rc.GaussianCopula(rho, dim=dim).rvs(rows, random_state=_SEED + dim)


def _build_workloads() -> list[Workload]:
    corr3 = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    x3 = _normal_limits(1000, 3)
    x3_small = _normal_limits(500, 3)
    x5 = _normal_limits(1000, 5)
    x5_small = _normal_limits(300, 5)
    x8_small = _normal_limits(500, 8)
    corr5 = _equicorrelation(5)
    corr8 = _equicorrelation(8)

    rng = np.random.default_rng(_SEED + 1000)
    inf_x5 = np.clip(rng.normal(size=(1000, 5)), -4.0, 4.0)
    inf_x5[rng.uniform(size=(1000, 5)) < 0.15] = np.inf

    u5 = _copula_data(1000, 5)
    u5_small = _copula_data(300, 5)
    u8 = _copula_data(2000, 8)
    x_wide = rng.normal(size=(2000, 40))
    x_fit = _copula_data(2000, 5)
    u3 = _copula_data(1000, 3)
    u2 = rc.ClaytonCopula(2.0).rvs(2000, random_state=_SEED + 7)

    # A D-vine of Gaussian pair-copulas needs no fitting and is deterministic.
    vine8 = rc.VineCopula([[rc.GaussianCopula(0.5)] * (8 - 1 - k) for k in range(7)], structure="D")
    levels = np.linspace(0.01, 0.99, 200)

    return [
        Workload(
            "mvn_d3",
            "mvtnorm",
            "mvn_cdf, 1000 rows, d=3 (vectorised trivariate quadrature)",
            lambda: mvtnorm.mvn_cdf(x3, corr3),
        ),
        Workload(
            "mvt_d3",
            "mvtnorm",
            "mvt_cdf, 500 rows, d=3, df=5 (vectorised trivariate quadrature)",
            lambda: mvtnorm.mvt_cdf(x3_small, corr3, 5.0),
        ),
        Workload(
            "mvn_d5",
            "mvtnorm",
            "mvn_cdf, 1000 rows, d=5 (Genz QMC)",
            lambda: mvtnorm.mvn_cdf(x5, corr5),
        ),
        Workload(
            "mvt_d5",
            "mvtnorm",
            "mvt_cdf, 300 rows, d=5, df=5 (Genz QMC radial mixture)",
            lambda: mvtnorm.mvt_cdf(x5_small, corr5, 5.0),
        ),
        Workload(
            "mvn_d8",
            "mvtnorm",
            "mvn_cdf, 500 rows, d=8 (Genz QMC)",
            lambda: mvtnorm.mvn_cdf(x8_small, corr8),
        ),
        Workload(
            "mvn_inf_d5",
            "mvtnorm",
            "mvn_cdf, 1000 rows, d=5 with 15% infinite limits (grouped)",
            lambda: mvtnorm.mvn_cdf(inf_x5, corr5),
        ),
        Workload(
            "gaussian_cdf_d5",
            "copula",
            "GaussianCopula.cdf, 1000 rows, d=5",
            lambda: rc.GaussianCopula(0.5, dim=5).cdf(u5),
        ),
        Workload(
            "student_cdf_d5",
            "copula",
            "StudentCopula.cdf, 300 rows, d=5, df=5",
            lambda: rc.StudentCopula(0.5, dim=5, df=5.0).cdf(u5_small),
        ),
        Workload(
            "cor_spearman",
            "dependence",
            "cor_spearman, 2000 rows x 40 columns",
            lambda: rc.cor_spearman(x_wide),
        ),
        Workload(
            "cor_kendall",
            "dependence",
            "cor_kendall, 2000 rows x 40 columns",
            lambda: rc.cor_kendall(x_wide),
        ),
        Workload(
            "kendall_cdf",
            "kendall",
            "kendall_cdf, Clayton d=2, 200 levels",
            lambda: rc.kendall_cdf(rc.ClaytonCopula(2.0), levels),
        ),
        Workload(
            "rosenblatt_clayton_d3",
            "transforms",
            "rosenblatt, Clayton d=3, 1000 rows",
            lambda: rc.rosenblatt(rc.ClaytonCopula(2.0, dim=3), u3),
        ),
        Workload(
            "fit_gaussian_d5",
            "fitting",
            "fit, Gaussian d=5, 2000 rows",
            lambda: rc.fit(rc.GaussianCopula(dim=5), x_fit),
        ),
        Workload(
            "fit_vine_d3",
            "fitting",
            "fit_vine, 1000 rows, d=3",
            lambda: rc.fit_vine(u3),
        ),
        Workload(
            "vine_rvs_d8",
            "vine",
            "VineCopula.rvs, 5000 draws, d=8",
            lambda: vine8.rvs(5000, random_state=_SEED),
        ),
        Workload(
            "vine_logpdf_d8",
            "vine",
            "VineCopula.logpdf, 2000 rows, d=8",
            lambda: vine8.logpdf(u8),
        ),
        Workload(
            "pseudo_obs",
            "dependence",
            "pseudo_obs, 5000 rows x 8 columns",
            lambda: rc.pseudo_obs(rng.normal(size=(5000, 8))),
        ),
        Workload(
            "gof_sn",
            "gof",
            "gof_statistic Sn, Clayton d=2, 2000 rows",
            lambda: rc.gof_statistic(u2, rc.ClaytonCopula(2.0), method="Sn"),
        ),
    ]


WORKLOADS: tuple[Workload, ...] = tuple(_build_workloads())

#: Lookup by name.
BY_NAME: dict[str, Workload] = {workload.name: workload for workload in WORKLOADS}
