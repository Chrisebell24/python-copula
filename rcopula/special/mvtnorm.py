r"""Multivariate normal and Student-t distribution functions.

``scipy.stats.multivariate_normal.cdf`` exists but is unsuitable here for two
reasons. It is **not deterministic** — two identical calls on a 10-dimensional
problem differ by ~5e-6 — and it accepts no ``random_state``, so the
non-determinism cannot even be pinned down. A copula library needs a CDF that
returns the same number every time, both for reproducible research and so that
golden fixtures mean anything.

This module therefore provides its own, with the accuracy split by dimension:

* ``d = 2``: **exact**, via Owen's T function. No quadrature at all.
* ``d = 3``: a one-dimensional Gauss-Legendre integral of the exact bivariate
  CDF, accurate to about 1e-14 (:func:`tvn_cdf`).
* ``d >= 4``: the **Genz separation-of-variables transformation** evaluated on a
  scrambled Sobol sequence with a fixed seed. Randomised QMC converges far
  faster than plain Monte Carlo on this integrand and, with the seed pinned, is
  reproducible to the last bit.

References
----------
Genz, A. (1992). Numerical computation of multivariate normal probabilities.
    *Journal of Computational and Graphical Statistics* 1(2), 141-149.
Genz, A. and Bretz, F. (2009). *Computation of Multivariate Normal and t
    Probabilities*. Springer Lecture Notes in Statistics 195.
    Chapter 4.2 gives the Student-t radial mixture used in :func:`mvt_cdf`.
Owen, D. B. (1956). Tables for computing bivariate normal probabilities.
    *Annals of Mathematical Statistics* 27(4), 1075-1090.
"""

from __future__ import annotations

import os

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammaln, ndtr, ndtri, owens_t
from scipy.stats import chi2, qmc

try:  # optional compiled accelerator; its absence is a supported configuration
    import rcopula._native as _native
except ImportError:  # pragma: no cover - toolchain-less installs take this path
    _native = None

__all__ = ["bvn_cdf", "mvn_cdf", "mvt_cdf", "native_available", "tvn_cdf"]

#: Sobol points (2**k) used by the Genz-Bretz integrator.
_QMC_LOG2_POINTS = 16

#: Fixed scramble seed. This is what makes the result reproducible; it must not
#: be exposed as a tunable, or golden fixtures stop being comparable.
_QMC_SEED = 20260731

#: Gauss-Legendre nodes for the Student-t radial integral.
_T_RADIAL_NODES = 128

#: Degrees of freedom below which the radial integral switches to the
#: probability scale. The density factor ``s^{df-1}`` is non-smooth at the
#: origin for ``df < 2`` -- divergent below 1, infinite-derivative between 1 and
#: 2 -- and Gauss-Legendre needs a smooth integrand.
_T_PROBABILITY_SCALE_BELOW = 2.0

#: Limit beyond which the standard normal CDF is exactly 0 or 1 in double
#: precision (Phi(-40) ~ 4e-350 underflows).
_NORMAL_SATURATION = 40.0

#: Cap on a rescaled Student-t limit ``x * s``. Far past saturation, yet small
#: enough that nothing downstream overflows; it is not 40 because the Genz
#: recursion subtracts conditional terms that grow like ``sqrt(d)``.
_SCALED_LIMIT_CAP = 1e8

#: Gauss-Legendre nodes for the trivariate conditioning integral. Tuned
#: empirically: 60 beats 300 on *both* accuracy and speed, because the
#: integrand is smooth enough that extra nodes only accumulate roundoff.
_TVN_NODES = 60

#: Elements per block when the trivariate integral is vectorised over rows.
#: 2**21 doubles is 16 MB; the block only bounds memory for very large inputs.
_TVN_VECTOR_BLOCK = 2**21

#: Default cap on threads used by the compiled Genz kernel. Large batches are
#: independent row by row, so this is pure throughput, not a change in result.
#: ``n_threads=1`` disables threading; ``RCOPULA_THREADS`` overrides the cap.
_DEFAULT_THREAD_CAP = 8


def native_available() -> bool:
    """Return whether the compiled acceleration module is importable.

    The package installs and runs correctly without it; every kernel then uses
    the pure-Python implementation. This function is for diagnostics, tests and
    benchmarks, not for controlling behaviour.

    Returns
    -------
    bool
        ``True`` if ``rcopula._native`` was compiled and loaded, else ``False``.
    """
    return _native is not None


def _resolve_threads(n_threads: int | None) -> int:
    """Resolve the thread count for one compiled-kernel call.

    An explicit ``n_threads`` wins; otherwise ``RCOPULA_THREADS`` (if set to a
    positive integer) wins; otherwise the cap is ``min(8, CPU cores)``. Results
    are identical for every thread count, so this only affects wall-clock time.

    Parameters
    ----------
    n_threads : int or None
        Requested thread count, or ``None`` to use the default policy.

    Returns
    -------
    int
        A thread count of at least 1.

    Raises
    ------
    ValueError
        If ``n_threads`` is given but is not a positive integer.
    """
    if n_threads is not None:
        value = int(n_threads)
        if value < 1:
            raise ValueError(f"n_threads must be at least 1, got {n_threads}")
        return value
    raw = os.environ.get("RCOPULA_THREADS")
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = 0
        if value >= 1:
            return value
    cores = _native.hardware_concurrency() if _native is not None else 1
    return max(1, min(_DEFAULT_THREAD_CAP, cores))


def bvn_cdf(h: ArrayLike, k: ArrayLike, rho: float) -> NDArray[np.float64]:
    r"""Return the probability that two correlated standard normals both fall below given limits.

    This is the standard bivariate normal CDF :math:`\Phi_2(h, k; \rho)`
    = :math:`P(X \le h,\ Y \le k)` for standard normal :math:`X, Y` with
    correlation :math:`\rho`. The Gaussian copula's CDF in two dimensions is
    exactly this function evaluated at normal quantiles, so it has to be exact
    and repeatable; it is computed in closed form, with no random numbers.

    Uses the Owen (1956) decomposition

    .. math::

        \Phi_2(h,k;\rho) = \tfrac{1}{2}\bigl(\Phi(h) + \Phi(k)\bigr)
                           - T(h, a_h) - T(k, a_k) - \beta

    with :math:`a_h = (k/h - \rho)/\sqrt{1-\rho^2}`, and :math:`\beta = 1/2`
    when :math:`hk < 0` (or :math:`hk = 0` with :math:`h + k < 0`), else 0.

    Parameters
    ----------
    h, k : array_like of float
        Upper limits for :math:`X` and :math:`Y`, broadcast against each other.
        ``+-inf`` is allowed.
    rho : float
        Correlation in ``[-1, 1]``. The endpoints ``-1`` and ``1`` use their
        closed forms.

    Returns
    -------
    numpy.ndarray of float64, broadcast shape of ``h`` and ``k``
        :math:`P(X \le h,\ Y \le k)`.

    Raises
    ------
    ValueError
        If ``rho`` lies outside ``[-1, 1]``.

    Examples
    --------
    Independence factorises:

    >>> import numpy as np
    >>> from rcopula.special.mvtnorm import bvn_cdf
    >>> float(np.round(bvn_cdf(0.5, 0.3, 0.0), 12))
    0.427262552836
    >>> float(np.round(bvn_cdf(0.5, 0.3, 0.0) - ndtr_(0.5) * ndtr_(0.3), 15))
    0.0

    At the origin there is a closed form, ``1/4 + arcsin(rho)/(2*pi)``:

    >>> rho = 0.6
    >>> exact = 0.25 + np.arcsin(rho) / (2 * np.pi)
    >>> bool(np.isclose(bvn_cdf(0.0, 0.0, rho), exact, rtol=1e-14))
    True
    """
    h = np.asarray(h, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    h, k = np.broadcast_arrays(h, k)
    # Phi(+-40) is exactly 1 / 0 in double precision, so clipping the limits
    # there changes nothing -- and keeps h * k below from overflowing for the
    # astronomically large limits a Student-t with tiny df produces.
    h = np.asarray(np.clip(h, -_NORMAL_SATURATION, _NORMAL_SATURATION), dtype=np.float64)
    k = np.asarray(np.clip(k, -_NORMAL_SATURATION, _NORMAL_SATURATION), dtype=np.float64)

    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"rho must lie in [-1, 1], got {rho}")

    # Degenerate correlations have closed forms and would divide by zero below.
    if rho == 1.0:
        return ndtr(np.minimum(h, k))
    if rho == -1.0:
        return np.maximum(ndtr(h) + ndtr(k) - 1.0, 0.0)

    s = np.sqrt(1.0 - rho * rho)

    # T(0, a) = arctan(a) / (2 pi), and a -> +-inf as the other limit -> 0.
    # Handle h = 0 and k = 0 by substituting the limiting arguments rather than
    # dividing by zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        a_h = (k / h - rho) / s
        a_k = (h / k - rho) / s
    a_h = np.where(h == 0.0, np.where(k >= 0.0, np.inf, -np.inf) / s, a_h)
    a_k = np.where(k == 0.0, np.where(h >= 0.0, np.inf, -np.inf) / s, a_k)
    # Both limits zero gives 0/0. Writing the argument in its unreduced form,
    # a_h = (k - rho*h) / (h*s), and approaching along h = k shows the limit is
    # (1 - rho)/s -- not -rho/s, which would double the answer at the origin.
    both_zero = (h == 0.0) & (k == 0.0)
    a_h = np.where(both_zero, (1.0 - rho) / s, a_h)
    a_k = np.where(both_zero, (1.0 - rho) / s, a_k)

    hk = h * k
    beta = np.where((hk < 0.0) | ((hk == 0.0) & (h + k < 0.0)), 0.5, 0.0)

    return 0.5 * (ndtr(h) + ndtr(k)) - owens_t(h, a_h) - owens_t(k, a_k) - beta


def ndtr_(x: float) -> float:  # pragma: no cover - doctest helper
    r"""Return the standard normal CDF at ``x`` as a Python float.

    A doctest helper, exposed so the :func:`bvn_cdf` example reads cleanly; it
    is not part of ``__all__``.

    Parameters
    ----------
    x : float
        Point at which to evaluate.

    Returns
    -------
    float
        :math:`\Phi(x) = P(Z \le x)` for a standard normal :math:`Z`.
    """
    return float(ndtr(x))


def tvn_cdf(upper: ArrayLike, corr: ArrayLike) -> NDArray[np.float64]:
    r"""Return the probability that three correlated standard normals all fall below given limits.

    This is the trivariate normal CDF :math:`\Phi_3(x_1, x_2, x_3; R)`, the
    three-dimensional Gaussian-copula CDF on the normal scale. It is computed
    to near machine precision and returns the same number on every call.
    :func:`mvn_cdf` dispatches here when ``d = 3``.

    Conditioning on the third coordinate reduces the problem to a *one*
    dimensional integral of the **exact** bivariate CDF:

    .. math::

        \Phi_3(x_1,x_2,x_3; R) = \int_{-\infty}^{x_3} \phi(t)\,
            \Phi_2\!\left(\frac{x_1 - \rho_{13}t}{\sigma_1},
                            \frac{x_2 - \rho_{23}t}{\sigma_2};
                            \rho_{12\cdot 3}\right) \mathrm{d}t,

    with :math:`\sigma_i = \sqrt{1-\rho_{i3}^2}` and the partial correlation
    :math:`\rho_{12\cdot3} = (\rho_{12} - \rho_{13}\rho_{23})/(\sigma_1\sigma_2)`.

    The integrand is analytic, so a fixed Gauss-Legendre rule reaches ~1e-14 --
    seven orders of magnitude better than the quasi-Monte-Carlo path this
    replaces at ``d = 3``, and comparable to R's TVPACK.

    Parameters
    ----------
    upper : array_like of float, shape (n, 3) or (3,)
        Upper integration limits, one row per point. Must be finite; use
        :func:`mvn_cdf` for infinite limits.
    corr : array_like of float, shape (3, 3)
        Correlation matrix (unit diagonal). Only the three off-diagonal
        entries ``corr[0, 1]``, ``corr[0, 2]`` and ``corr[1, 2]`` are read.

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
        :math:`P(X_1 \le x_1, X_2 \le x_2, X_3 \le x_3)` for each row.

    Notes
    -----
    If a coordinate is perfectly correlated with the third
    (:math:`|\rho_{13}| = 1` or :math:`|\rho_{23}| = 1`), the conditioning
    integral is undefined and the Genz quasi-Monte-Carlo integrator is used
    instead.

    Examples
    --------
    >>> import numpy as np
    >>> from rcopula.special.mvtnorm import tvn_cdf
    >>> corr = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    >>> float(np.round(tvn_cdf([[0.0, 0.0, 0.0]], corr)[0], 12))
    0.22366080778

    Independence factorises exactly:

    >>> vals = tvn_cdf([[0.4, -0.2, 1.1]], np.eye(3))[0]
    >>> from scipy.special import ndtr
    >>> bool(np.isclose(vals, ndtr(0.4) * ndtr(-0.2) * ndtr(1.1), rtol=1e-13))
    True
    """
    x = np.atleast_2d(np.asarray(upper, dtype=np.float64))
    r = np.asarray(corr, dtype=np.float64)
    r13, r23, r12 = float(r[0, 2]), float(r[1, 2]), float(r[0, 1])

    s1 = np.sqrt(max(1.0 - r13 * r13, 0.0))
    s2 = np.sqrt(max(1.0 - r23 * r23, 0.0))
    if s1 <= 0.0 or s2 <= 0.0:
        # A coordinate is a deterministic function of the third; fall back.
        return _mvn_cdf_qmc(x, r, None)
    partial = (r12 - r13 * r23) / (s1 * s2)
    partial = float(np.clip(partial, -1.0, 1.0))

    nodes, weights = np.polynomial.legendre.leggauss(_TVN_NODES)
    out = np.empty(x.shape[0])
    # The conditioning window differs per row, so vectorise over rows in blocks:
    # the per-node bivariate CDFs then evaluate in large batches instead of in
    # 60-element slices repeated once per row. The arithmetic on each row is
    # unchanged, so the result is bit-identical to the per-row loop.
    block = max(1, _TVN_VECTOR_BLOCK // _TVN_NODES)
    normaliser = np.sqrt(2.0 * np.pi)
    for start in range(0, x.shape[0], block):
        rows = x[start : start + block]
        c_raw = rows[:, 2]
        # phi(t) is negligible below -8.5 (Phi(-8.5) ~ 1e-17); keep a window
        # below c as well, for the case where c is itself far into the tail.
        lo = np.minimum(-8.5, c_raw - 8.0)
        # phi(t) is equally negligible above 8.5, so the window stops there:
        # spreading the nodes up to a huge c (a Student-t limit at tiny df can
        # be 1e40) would step straight over the mass near zero.
        c = np.minimum(c_raw, 8.5)
        half = 0.5 * (c - lo)
        t = half[:, None] * nodes[None, :] + (0.5 * (c + lo))[:, None]
        w = half[:, None] * weights[None, :]
        inner = bvn_cdf(
            (rows[:, 0, None] - r13 * t) / s1, (rows[:, 1, None] - r23 * t) / s2, partial
        )
        values = np.sum(w * np.exp(-0.5 * t * t) / normaliser * inner, axis=1)
        values[c <= lo] = 0.0
        out[start : start + block] = values
    return out


def _genz_transform(
    upper: NDArray[np.float64],
    chol: NDArray[np.float64],
    w: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Genz's separation-of-variables estimator, vectorised over QMC points.

    Recursively conditions on each coordinate: the probability is the product of
    the per-coordinate conditional normal masses, whose arguments depend on the
    previously drawn (transformed) values.
    """
    d = upper.shape[0]
    n = w.shape[0]

    e = ndtr(upper[0] / chol[0, 0])
    prod = np.full(n, e)
    y = np.zeros((n, d))

    for i in range(1, d):
        # Invert within the already-accepted mass, so every point contributes.
        arg = np.clip(w[:, i - 1] * e, 1e-16, 1.0 - 1e-16)
        y[:, i - 1] = ndtri(arg)
        num = upper[i] - y[:, :i] @ chol[i, :i]
        e = ndtr(num / chol[i, i])
        prod *= e

    return prod


def mvn_cdf(
    upper: ArrayLike,
    corr: ArrayLike,
    *,
    n_points: int | None = None,
    n_threads: int | None = None,
) -> NDArray[np.float64]:
    r"""Return the probability that ``d`` correlated standard normals all fall below given limits.

    This is the multivariate normal CDF with unit variances,
    :math:`P(X_1 \le x_1, \dots, X_d \le x_d)` for
    :math:`X \sim N(0, R)`. The Gaussian copula's CDF is this function
    evaluated at normal quantiles. Unlike ``scipy.stats.multivariate_normal.cdf``
    it returns the same number on every call, which reproducible research and
    golden test fixtures need.

    How it is computed depends on the dimension: ``d = 1`` is the normal CDF,
    ``d = 2`` is exact (:func:`bvn_cdf`), ``d = 3`` is a near-exact quadrature
    (:func:`tvn_cdf`), and ``d >= 4`` uses Genz's method on a fixed-seed
    scrambled Sobol sequence.

    Parameters
    ----------
    upper : array_like of float, shape (n, d) or (d,)
        Upper integration limits, one row per point. ``+inf`` removes that
        coordinate's constraint; ``-inf`` (or ``nan``) gives probability 0.
    corr : array_like of float, shape (d, d)
        Correlation matrix (unit diagonal, positive definite for ``d >= 4``).
    n_points : int or None, default None
        Number of quasi-Monte-Carlo points, used only when ``d >= 4``.
        ``None`` means ``2**16``.
    n_threads : int or None, default None
        Thread count for the compiled Genz kernel, used only when ``d >= 4``
        and the extension is available. ``None`` uses ``min(8, CPU cores)``,
        overridable with the ``RCOPULA_THREADS`` environment variable; ``1``
        disables threading. Results are bit-identical for every thread count.

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
        ``P(X_1 <= upper_1, ..., X_d <= upper_d)`` for each row.

    Raises
    ------
    ValueError
        If ``upper`` does not have ``d`` columns.
    numpy.linalg.LinAlgError
        If ``d >= 4`` and ``corr`` is not positive definite.

    Notes
    -----
    Deterministic: repeated calls with the same arguments return bit-identical
    results, including across different ``n_threads`` values. ``d = 2`` is exact
    and ``d = 3`` is accurate to about 1e-14; ``d >= 4`` carries a QMC error of
    roughly 1e-8 at the default point count.

    Examples
    --------
    >>> import numpy as np
    >>> from rcopula.special.mvtnorm import mvn_cdf
    >>> corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    >>> float(np.round(mvn_cdf([[0.0, 0.0]], corr)[0], 12))
    0.333333333333

    Determinism, which ``scipy``'s version does not offer:

    >>> c = np.eye(5) * 0.5 + 0.5
    >>> a = mvn_cdf([[0.3] * 5], c)
    >>> b = mvn_cdf([[0.3] * 5], c)
    >>> bool(a[0] == b[0])
    True
    """
    x = np.atleast_2d(np.asarray(upper, dtype=np.float64))
    r = np.asarray(corr, dtype=np.float64)
    d = r.shape[0]
    if x.shape[1] != d:
        raise ValueError(f"upper has {x.shape[1]} columns but corr is {d}x{d}")

    if not np.all(np.isfinite(x)):
        return _handle_infinite_limits(x, r, n_points, n_threads)

    if d == 1:
        return ndtr(x[:, 0])
    if d == 2:
        return bvn_cdf(x[:, 0], x[:, 1], float(r[0, 1]))
    if d == 3:
        return tvn_cdf(x, r)

    return _mvn_cdf_qmc(x, r, n_points, n_threads)


def _handle_infinite_limits(
    x: NDArray[np.float64],
    r: NDArray[np.float64],
    n_points: int | None,
    n_threads: int | None = None,
) -> NDArray[np.float64]:
    """Reduce rows with infinite upper limits to a lower-dimensional problem.

    A limit of ``+inf`` places no constraint, so that coordinate can simply be
    marginalised out; a limit of ``-inf`` makes the probability zero. Handling
    this explicitly matters because ``C(u, 1, ..., 1) = u`` -- the defining
    margin property -- sends every other coordinate to ``+inf``, and the
    quadrature routines cannot integrate to an infinite endpoint.

    Rows sharing the same set of constrained coordinates are handled in one
    call. That keeps the per-row Python recursion out of the hot path and lets
    the compiled Genz kernel parallelise the whole group at once; the result is
    identical to evaluating each row separately.
    """
    out = np.empty(x.shape[0])
    bad = np.any((x == -np.inf) | np.isnan(x), axis=1)
    out[bad] = 0.0
    good = np.flatnonzero(~bad)
    if good.size == 0:
        return out

    patterns = x[good] != np.inf
    groups, inverse = np.unique(patterns, axis=0, return_inverse=True)
    for k, keep in enumerate(groups):
        members = good[inverse == k]
        columns = np.flatnonzero(keep)
        if columns.size == 0:
            out[members] = 1.0
            continue
        sub = r[np.ix_(columns, columns)]
        out[members] = mvn_cdf(x[members][:, columns], sub, n_points=n_points, n_threads=n_threads)
    return out


def _mvn_cdf_qmc(
    x: NDArray[np.float64],
    r: NDArray[np.float64],
    n_points: int | None,
    n_threads: int | None = None,
) -> NDArray[np.float64]:
    """Genz separation-of-variables on a scrambled Sobol sequence, for d >= 4."""
    n = int(n_points) if n_points else 2**_QMC_LOG2_POINTS
    d = r.shape[0]
    sampler = qmc.Sobol(d=d - 1, scramble=True, seed=_QMC_SEED)
    w = sampler.random(n)

    # Genz's variable reordering: integrating the most tightly constrained
    # coordinate first makes the inner conditional masses least variable,
    # which is where nearly all the QMC error comes from. Sorting per row is
    # cheap next to the integration itself and buys about two digits.
    order = np.argsort(x, axis=1)
    upper = np.take_along_axis(x, order, axis=1)
    # One batched Cholesky instead of one call per row: the gufunc runs the
    # same LAPACK ``potrf`` on each permuted matrix, so every factor is
    # bit-identical to the per-row loop it replaces.
    chol = np.linalg.cholesky(r[order[:, :, None], order[:, None, :]])

    if _native is not None:
        return np.asarray(_native.genz_batch(upper, chol, w, _resolve_threads(n_threads)))

    out = np.empty(x.shape[0])
    for j in range(x.shape[0]):
        out[j] = _genz_transform(upper[j], chol[j], w).mean()
    return out


def mvt_cdf(
    upper: ArrayLike,
    corr: ArrayLike,
    df: float,
    *,
    n_points: int | None = None,
    n_threads: int | None = None,
) -> NDArray[np.float64]:
    r"""Return the probability that a ``d``-dimensional Student-t vector falls below given limits.

    This is the multivariate Student-t CDF with unit scale,
    :math:`P(X_1 \le x_1, \dots, X_d \le x_d)` for
    :math:`X \sim t_\nu(0, R)`. The Student-t copula's CDF is this function
    evaluated at t quantiles. Like :func:`mvn_cdf` it is deterministic.

    Uses the radial mixture representation: if :math:`X \sim t_\nu(0, R)` then
    :math:`X = Z / \sqrt{W/\nu}` with :math:`Z \sim N(0, R)` and
    :math:`W \sim \chi^2_\nu`, so the t probability is the normal probability at
    rescaled limits, averaged over :math:`W` (Genz & Bretz 2009, §4.2).

    Unlike R's ``mvtnorm::pmvt``, **non-integer degrees of freedom are
    supported** — the radial variable is continuous, so there is no reason to
    restrict it, and t copulas are routinely fitted with fractional ``df``.

    Parameters
    ----------
    upper : array_like of float, shape (n, d) or (d,)
        Upper integration limits, one row per point. ``+inf`` is allowed when
        ``d <= 3``.
    corr : array_like of float, shape (d, d)
        Correlation matrix (unit diagonal).
    df : float
        Degrees of freedom, ``> 0``. May be non-integer.
    n_points : int or None, default None
        Number of quasi-Monte-Carlo points, used only when ``d >= 4``
        (``d <= 3`` uses a fixed Gauss-Legendre rule). ``None`` means
        ``2**16``.
    n_threads : int or None, default None
        Thread count for the compiled Genz kernel, used only when ``d >= 4``
        and the extension is available. ``None`` uses ``min(8, CPU cores)``,
        overridable with the ``RCOPULA_THREADS`` environment variable; ``1``
        disables threading. Results are bit-identical for every thread count.

    Returns
    -------
    numpy.ndarray of float64, shape (n,)
        ``P(X_1 <= upper_1, ..., X_d <= upper_d)`` for each row.

    Raises
    ------
    ValueError
        If ``df <= 0``, or if ``upper`` does not have ``d`` columns.

    Notes
    -----
    Accuracy is about 1e-14 for ``d <= 3`` and ``df >= 2``, about 1e-7 for
    ``df < 2`` with extreme limits, and limited by the QMC error (roughly
    1e-7) for ``d >= 4``. Very small ``df`` degrades gracefully rather than
    failing: about 4e-4 at ``df = 0.02`` and 4e-3 at ``df = 0.01``.

    Examples
    --------
    Large ``df`` converges to the normal case:

    >>> import numpy as np
    >>> from rcopula.special.mvtnorm import mvn_cdf, mvt_cdf
    >>> corr = np.array([[1.0, 0.4], [0.4, 1.0]])
    >>> t_big = mvt_cdf([[0.5, -0.2]], corr, df=1e6)[0]
    >>> normal = mvn_cdf([[0.5, -0.2]], corr)[0]
    >>> bool(abs(t_big - normal) < 1e-4)
    True

    Non-integer degrees of freedom, which ``mvtnorm::pmvt`` rejects:

    >>> float(mvt_cdf([[0.0, 0.0]], corr, df=3.5)[0]) > 0.3
    True
    """
    x = np.atleast_2d(np.asarray(upper, dtype=np.float64))
    r = np.asarray(corr, dtype=np.float64)
    d = r.shape[0]
    if df <= 0:
        raise ValueError(f"df must be positive, got {df}")
    if x.shape[1] != d:
        raise ValueError(f"upper has {x.shape[1]} columns but corr is {d}x{d}")

    # Two strategies, because the cost profile differs sharply by dimension.
    #
    # d <= 3: integrate the radial variable with Gauss-Legendre against the chi
    # density, calling the *exact* normal CDF at each node. Each call is a few
    # Owen's T evaluations, so 256 nodes stays cheap, and the result inherits
    # that accuracy -- ~1e-14.
    #
    # d >= 4: fold the radial variable into the QMC sample as one extra
    # dimension. Reusing the low-dimensional approach here would mean 256
    # separate 65536-point QMC integrations per row -- hundreds of times slower
    # for no accuracy gain, since the inner MVN is itself only good to ~1e-7.
    if d <= 3:
        # Integrate over the *quantile range* of S, not [0, s_max]. As df grows
        # the density of S = sqrt(W/df) concentrates around 1 with width
        # ~1/sqrt(2 df): at df = 1e6 that spike is 7e-4 wide, so a grid spanning
        # [0, 1.006] would step straight over it and the answer would be wrong
        # by several percent. Bracketing by quantiles keeps the nodes where the
        # mass is at every df.
        if df < _T_PROBABILITY_SCALE_BELOW:
            # The density of S carries a factor s^{df-1}. Below one degree of
            # freedom that *diverges* at the origin, and between one and two it
            # has an infinite derivative there. Both defeat Gauss-Legendre: at
            # df = 0.5 the rule below lost 0.44% of the total mass, so every
            # t-copula CDF came out short by that constant and the margin
            # identity C(u, 1) = u failed by 4e-3.
            #
            # Substituting the probability scale removes the offending factor
            # outright. With s(q) the chi quantile function,
            # ``int f_S(s) g(s) ds = int_0^1 g(s(q)) dq``: no density survives,
            # the integrand is bounded in [0, 1], and the total mass is exactly
            # 1 by construction. That takes df = 0.5 to 1e-15.
            #
            # It is *not* the better route higher up -- above df = 2 the
            # substitution stretches a steep but perfectly smooth transition
            # across the whole interval and gives 5e-7 where the density form
            # gives 1e-14 -- hence the switch rather than a wholesale
            # replacement.
            #
            # Accuracy on this branch settles around 1e-7 once the limits
            # themselves are extreme, which heavy tails make them: a t copula
            # with df = 0.5 puts its 2% quantile near -1200, and Phi(x s) is
            # then a near-step in s. Very small df stays hard either way -- at
            # df = 0.02 the quantile function is so steep that even this route
            # holds only ~4e-4. R declines the question entirely: `pmvt` accepts
            # integer degrees of freedom only.
            nodes, weights = np.polynomial.legendre.leggauss(2 * _T_RADIAL_NODES)
            q = 0.5 * (nodes + 1.0)
            s_nodes = np.sqrt(chi2.ppf(q, df) / df)
            s_weights = 0.5 * weights
        else:
            nodes, weights = np.polynomial.legendre.leggauss(_T_RADIAL_NODES)
            # At or above one degree of freedom the density is bounded and the
            # direct form is the more accurate of the two (1e-14 against 1e-7),
            # because the probability scale stretches a steep-but-smooth
            # transition across the whole interval.
            #
            # Integrate over the *quantile range* of S, not [0, s_max]. As df
            # grows the density concentrates around 1 with width ~1/sqrt(2 df):
            # at df = 1e6 that spike is 7e-4 wide, so a grid spanning [0, 1.006]
            # would step straight over it and the answer would be wrong by
            # several percent.
            s_lo = float(np.sqrt(chi2.ppf(1e-15, df) / df))
            s_hi = float(np.sqrt(chi2.ppf(1.0 - 1e-15, df) / df))
            s_nodes = 0.5 * (s_hi - s_lo) * nodes + 0.5 * (s_hi + s_lo)

            # Density of S = sqrt(W/df), W ~ chi2_df:
            #   f_S(s) = 2 (df/2)^{df/2} / Gamma(df/2) * s^{df-1} exp(-df s^2/2)
            half = df / 2.0
            s_weights = (0.5 * (s_hi - s_lo) * weights) * np.exp(
                np.log(2.0)
                + half * np.log(half)
                - gammaln(half)
                + (df - 1.0) * np.log(s_nodes)
                - half * s_nodes**2
            )

        out = np.zeros(x.shape[0])
        for weight, scale in zip(s_weights, s_nodes, strict=True):
            if weight == 0.0:
                continue
            # mvn_cdf is exact for d <= 3 (Owen's T, then the trivariate
            # conditioning integral), so the whole t probability inherits that.
            out += weight * mvn_cdf(_scale_limits(x, scale), r)
        return out

    n = int(n_points) if n_points else 2**_QMC_LOG2_POINTS
    sampler = qmc.Sobol(d=d, scramble=True, seed=_QMC_SEED)
    w = sampler.random(n)
    # First coordinate carries the radial variable by inversion.
    scale = np.sqrt(chi2.ppf(np.clip(w[:, 0], 1e-16, 1.0 - 1e-16), df) / df)
    rest = w[:, 1:]

    # Same batched reordering and factorisation as the plain kernel above:
    # one sort, one gather, one batched Cholesky, bit-identical per row.
    order = np.argsort(x, axis=1)
    upper = np.take_along_axis(x, order, axis=1)
    chol = np.linalg.cholesky(r[order[:, :, None], order[:, None, :]])

    if _native is not None:
        return np.asarray(
            _native.genz_scaled_batch(
                upper, chol, rest, scale, _resolve_threads(n_threads), _SCALED_LIMIT_CAP
            )
        )

    out = np.empty(x.shape[0])
    for j in range(x.shape[0]):
        out[j] = _genz_transform_scaled(upper[j], chol[j], rest, scale).mean()
    return out


def _genz_transform_scaled(
    upper: NDArray[np.float64],
    chol: NDArray[np.float64],
    w: NDArray[np.float64],
    scale: NDArray[np.float64],
) -> NDArray[np.float64]:
    """As :func:`_genz_transform`, but with per-point rescaled limits.

    The Student-t mixture rescales the integration limits by a draw of the
    radial variable, which differs from point to point; the plain version takes
    a single fixed limit vector.
    """
    d = upper.shape[0]
    n = w.shape[0]

    e = ndtr(_scale_limits(upper[0], scale) / chol[0, 0])
    prod = e.copy()
    y = np.zeros((n, d))

    for i in range(1, d):
        arg = np.clip(w[:, i - 1] * e, 1e-16, 1.0 - 1e-16)
        y[:, i - 1] = ndtri(arg)
        num = _scale_limits(upper[i], scale) - y[:, :i] @ chol[i, :i]
        e = ndtr(num / chol[i, i])
        prod *= e

    return prod


def _scale_limits(x: ArrayLike, scale: ArrayLike) -> NDArray[np.float64]:
    """``x * scale`` for the Student-t mixture, without overflow.

    With tiny ``df`` the t quantiles are astronomically large and the radial
    scale spans hundreds of orders of magnitude, so the product overflows (or
    is ``inf * 0`` where the chi quantile underflows to zero). Either way the
    normal CDF has long saturated, so the product is capped at
    ``+-_SCALED_LIMIT_CAP`` -- exact -- and ``inf * 0`` is taken as 0.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        z = np.asarray(x, dtype=np.float64) * np.asarray(scale, dtype=np.float64)
    z = np.where(np.isnan(z) & ~np.isnan(np.asarray(x, dtype=np.float64)), 0.0, z)
    return np.clip(z, -_SCALED_LIMIT_CAP, _SCALED_LIMIT_CAP)
