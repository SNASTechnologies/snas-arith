"""Reference tests for analysis.stats_v1.

t critical values are the standard two-sided 95% points; the df=14 value is the
one the protocol names explicitly. Tolerance is 1e-9, far tighter than anything
these results are reported to.
"""
from __future__ import annotations

import math

from analysis.stats_v1 import holm, mean_ci, paired_t, t_cdf, t_ppf

TOL = 1e-9

# two-sided 95% -> q = 0.975
T975 = {
    1: 12.706204736174698,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.570581835636197,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    14: 2.1447866879169273,
    29: 2.045229642132703,
    99: 1.9842169515086827,
}


def test_t_ppf_reference_values():
    for df, ref in T975.items():
        got = t_ppf(0.975, df)
        assert abs(got - ref) < TOL, f"df={df}: {got!r} vs {ref!r}"


def test_protocol_df14():
    """The value the frozen protocol names: t(.975, 14) = 2.1447866879."""
    assert abs(t_ppf(0.975, 14) - 2.1447866879169273) < TOL


def test_t_ppf_symmetry():
    for df in (1, 4, 9, 14, 30):
        assert abs(t_ppf(0.025, df) + t_ppf(0.975, df)) < TOL


def test_t_cdf_ppf_roundtrip():
    for df in (1, 2, 5, 14, 60):
        for q in (0.01, 0.1, 0.5, 0.9, 0.975, 0.999):
            assert abs(t_cdf(t_ppf(q, df), df) - q) < 1e-10


def test_t_cdf_median_and_tails():
    for df in (1, 3, 14):
        assert abs(t_cdf(0.0, df) - 0.5) < TOL
    assert t_cdf(-40.0, 14) < 1e-14
    assert t_cdf(40.0, 14) > 1 - 1e-14


def test_large_df_approaches_normal():
    """t decreases monotonically toward the normal quantile as df grows.

    The gap closes as z(1+z^2)/(4*df), so df=1e5 is still ~2.4e-5 above the
    limit -- converging on 1.959963985, not equal to it.
    """
    z = 1.959963984540054
    prev = math.inf
    for df in (30, 100, 1000, 10000, 100000):
        got = t_ppf(0.975, df)
        assert got > z, f"df={df} must stay above the normal quantile"
        assert got < prev, f"df={df} must be closer than the previous df"
        prev = got

    # first-order expansion z(1+z^2)/(4 df) is only asymptotic; check it where
    # it actually holds rather than at small df
    for df in (10000, 100000):
        assert abs(t_ppf(0.975, df) - z - z * (1 + z * z) / (4 * df)) < 1e-7


def test_mean_ci_matches_manual():
    v = [1.0, 2.0, 3.0, 4.0, 5.0]
    m, s, half = mean_ci(v)
    assert abs(m - 3.0) < TOL
    assert abs(s - math.sqrt(2.5)) < TOL
    assert abs(half - T975[4] * math.sqrt(2.5) / math.sqrt(5)) < TOL


def test_mean_ci_single_observation():
    m, s, half = mean_ci([7.0])
    assert (m, s, half) == (7.0, 0.0, 0.0)


def test_paired_t_known_case():
    v = [1.0, 2.0, 3.0, 4.0, 5.0]
    t, p, df = paired_t(v)
    assert df == 4
    assert abs(t - 3.0 / (math.sqrt(2.5) / math.sqrt(5))) < TOL
    assert 0.0 < p < 0.05


def test_paired_t_zero_effect():
    t, p, df = paired_t([-1.0, 1.0, -1.0, 1.0])
    assert abs(t) < TOL
    assert abs(p - 1.0) < TOL


def test_ci_excludes_zero_iff_p_below_alpha():
    """The '***' rule in the report tables must agree with the p-value."""
    for v in ([1.0, 2.0, 3.0, 4.0, 5.0], [0.1, -0.2, 0.3, -0.1, 0.05]):
        m, _, half = mean_ci(v)
        _, p, _ = paired_t(v)
        assert ((m - half) * (m + half) > 0) == (p < 0.05)


def test_holm_ordering_and_rejection():
    ps = [0.01, 0.04, 0.03, 0.005]
    out = holm(ps, alpha=0.05)
    adj = {i: a for i, _, a, _ in out}
    # sorted: .005(x4)=.02, .01(x3)=.03, .03(x2)=.06, .04(x1)=.06 after monotonicity
    assert abs(adj[3] - 0.02) < TOL
    assert abs(adj[0] - 0.03) < TOL
    assert abs(adj[2] - 0.06) < TOL
    assert abs(adj[1] - 0.06) < TOL
    assert [r for *_, r in sorted(out)] == [True, False, False, True]


def test_holm_is_monotone_and_capped():
    out = holm([0.5, 0.6, 0.7, 0.8], alpha=0.05)
    adj = [a for _, _, a, _ in out]
    assert all(a <= 1.0 for a in adj)
    assert sorted(adj) == adj  # already in ascending p order here
    assert not any(r for *_, r in out)


def test_holm_single_hypothesis_is_unadjusted():
    out = holm([0.04], alpha=0.05)
    assert abs(out[0][2] - 0.04) < TOL
    assert out[0][3] is True


def test_holm_empty():
    assert holm([]) == []


def test_paired_t_zero_variance_zero_effect():
    """Regression: all-identical-to-popmean values must give p = 1, not p = 0.

    An earlier version returned p = 0.0 for both degenerate branches, which
    reported a zero effect with zero variance as maximally significant. This
    fired on three real EXACT comparisons where every arm scored 0/10000.
    """
    t, p, df = paired_t([0.0, 0.0, 0.0, 0.0, 0.0])
    assert t == 0.0
    assert p == 1.0
    assert df == 4


def test_paired_t_zero_variance_constant_offset():
    """A constant nonzero offset with zero variance is infinitely significant."""
    t, p, df = paired_t([2.0] * 5)
    assert t == math.inf and p == 0.0
    t, p, df = paired_t([-2.0] * 5)
    assert t == -math.inf and p == 0.0


def test_paired_t_zero_variance_against_popmean():
    """The degenerate branch must respect a nonzero popmean."""
    t, p, _ = paired_t([3.0] * 4, popmean=3.0)
    assert t == 0.0 and p == 1.0


def test_significance_agrees_with_ci_in_degenerate_case():
    """A zero effect must not be flagged significant by either route."""
    v = [0.0] * 5
    m, _, half = mean_ci(v)
    _, p, _ = paired_t(v)
    assert not ((m - half) * (m + half) > 0)
    assert p > 0.05


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
