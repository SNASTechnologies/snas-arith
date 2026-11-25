"""Single statistical source of truth: high-accuracy Student-t utilities, stdlib only.

Replaces the truncated ``T95`` lookup tables in ``aggregate_v1``,
``transfer_stats_v1`` and ``reuse_analysis_v1``. Those tables stopped at
df = 8 / 9 / 5 respectively and fell back to ``2.0``, so every interval
computed at n above the cut was too narrow (at n = 15 by about 7%).

``t_ppf`` is a bisection on ``t_cdf``, which is built from the regularised
incomplete beta function via a Lentz continued fraction. Accuracy is ~1e-12
against reference values over the range used here; see
``tests/test_stats_v1.py``. This is a numerical implementation, not a
closed form -- accurate well past the precision any result here is reported to.

Usage: from analysis.stats_v1 import mean_ci, paired_t, holm, t_ppf
"""
from __future__ import annotations

import math
import statistics as st

__all__ = ["t_cdf", "t_ppf", "mean_ci", "paired_t", "holm"]

_TINY = 1e-300
_EPS = 3e-16


def _betacf(a: float, b: float, x: float, itmax: int = 300) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _TINY:
        d = _TINY
    d = 1.0 / d
    h = d

    for m in range(1, itmax + 1):
        m2 = 2 * m

        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < _TINY:
            d = _TINY
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < _TINY:
            d = _TINY
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta

        if abs(delta - 1.0) < _EPS:
            break

    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(log_front)

    # Use the reflection when x is past the continued fraction's fast region.
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: int) -> float:
    """P(T <= t) for Student's t with ``df`` degrees of freedom."""
    if df < 1:
        raise ValueError("df must be >= 1")

    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def t_ppf(q: float, df: int) -> float:
    """Inverse CDF (quantile) for Student's t. Bisection on ``t_cdf``."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    if df < 1:
        raise ValueError("df must be >= 1")

    if q == 0.5:
        return 0.0

    # bracket must be wide enough for heavy tails: t(q, df=1) ~ tan(pi(q-1/2))
    # grows without bound as q -> 1, so expand until the CDF straddles q.
    if q > 0.5:
        lo, hi = 0.0, 1.0
        while t_cdf(hi, df) < q and hi < 1e300:
            hi *= 4.0
    else:
        lo, hi = -1.0, 0.0
        while t_cdf(lo, df) > q and lo > -1e300:
            lo *= 4.0

    for _ in range(400):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi)


def mean_ci(values, conf: float = 0.95) -> tuple[float, float, float]:
    """Return (mean, sample sd, half-width of the two-sided t interval)."""
    n = len(values)
    if n == 0:
        raise ValueError("mean_ci needs at least one observation")

    m = st.mean(values)
    if n < 2:
        return m, 0.0, 0.0

    s = st.stdev(values)
    half = t_ppf(0.5 + conf / 2.0, n - 1) * s / math.sqrt(n)
    return m, s, half


def paired_t(values, popmean: float = 0.0) -> tuple[float, float, int]:
    """One-sample t on ``values`` (pass per-seed differences). Two-sided p."""
    n = len(values)
    if n < 2:
        raise ValueError("paired_t needs at least two observations")

    df = n - 1
    s = st.stdev(values)
    if s == 0.0:
        # Degenerate sample. If every value equals popmean there is no effect and
        # no variance: t = 0 and p = 1. Only a constant OFFSET from popmean is
        # infinitely significant. Returning p = 0 for both -- as an earlier
        # version did -- reported a zero effect as maximally significant.
        if st.mean(values) == popmean:
            return 0.0, 1.0, df
        return (math.inf if st.mean(values) > popmean else -math.inf), 0.0, df

    t = (st.mean(values) - popmean) / (s / math.sqrt(n))
    p = 2.0 * (1.0 - t_cdf(abs(t), df))
    return t, p, df


def holm(pvalues, alpha: float = 0.05):
    """Holm-Bonferroni step-down.

    Returns a list of (index, p, adjusted_p, reject) in the caller's original
    order. Adjusted p-values are made monotone non-decreasing along the sorted
    order, as the procedure requires.
    """
    n = len(pvalues)
    if n == 0:
        return []

    order = sorted(range(n), key=lambda i: pvalues[i])
    adjusted = [0.0] * n
    running = 0.0

    for rank, i in enumerate(order):
        adj = min(1.0, (n - rank) * pvalues[i])
        running = max(running, adj)
        adjusted[i] = running

    return [(i, pvalues[i], adjusted[i], adjusted[i] <= alpha) for i in range(n)]
