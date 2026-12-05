from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

from football_orient_pose.pseudolabels import stats as S

ROOT = Path(__file__).parents[2]


def _significance_script():
    path = ROOT / "scripts/evaluation/significance_table3.py"
    spec = importlib.util.spec_from_file_location("significance_table3_for_holm", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_paired_t_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0.6, 0.02, 5)
    b = a - rng.normal(0.01, 0.01, 5)
    res = S.paired_t(a, b)
    ref = sps.ttest_rel(a, b)
    assert res.t == pytest.approx(ref.statistic)
    assert res.p == pytest.approx(ref.pvalue)
    assert res.mean_diff == pytest.approx((a - b).mean())
    assert res.n == 5


def test_paired_t_depends_on_pairing() -> None:
    a = np.array([0.50, 0.60, 0.70, 0.55, 0.65])
    b = a - np.array([0.010, 0.012, 0.009, 0.011, 0.010])
    paired = S.paired_t(a, b).p
    shuffled = S.paired_t(a, b[[3, 0, 4, 1, 2]]).p
    assert paired < 1e-4 < shuffled


def test_paired_t_without_spread_is_not_finite() -> None:
    a = np.array([0.53, 0.61, 0.77, 0.58, 0.69])
    same = S.paired_t(a, a.copy())
    assert np.isnan(same.t) and np.isnan(same.p) and same.mean_diff == 0
    d = (a + 0.07) - a
    assert 0 < d.std(ddof=1) < 1e-15  # 0,07 com arredondamento diferente em cada par
    shifted = S.paired_t(a + 0.07, a)
    assert shifted.t == np.inf and shifted.p == 0 and shifted.mean_diff == pytest.approx(0.07)
    assert S.paired_t(a, a + 0.07).t == -np.inf


def test_paired_t_rejects_single_pair() -> None:
    with pytest.raises(ValueError):
        S.paired_t(np.array([1.0]), np.array([0.5]))


def test_holm_matches_table3_script() -> None:
    pvals = [0.01, 0.04, 0.03, 0.005, 0.2, 0.001, 0.5, 0.049]
    assert S.holm(pvals) == pytest.approx(_significance_script().holm(pvals))
    # o menor p é multiplicado por 8 e a sequência ajustada é monótona
    adj = np.array(S.holm(pvals))
    assert adj[5] == pytest.approx(0.008)
    order = np.argsort(pvals)
    assert np.all(np.diff(adj[order]) >= 0)


def test_bootstrap_covers_the_true_difference() -> None:
    rng = np.random.default_rng(1)
    true_diff = 0.02
    covered = 0
    for rep in range(40):
        a = rng.normal(0.6, 0.05, 40)
        b = a - true_diff + rng.normal(0, 0.02, 40)
        ci = S.bootstrap_clips(a, b, n_boot=2000, seed=rep)
        covered += ci.low <= true_diff <= ci.high
        assert ci.low < ci.mean_diff < ci.high
    assert covered >= 34  # ~95% de 40


def test_bootstrap_is_deterministic_with_seed() -> None:
    a = np.linspace(0.5, 0.7, 40)
    b = a - 0.01 + 0.005 * np.sin(np.arange(40))
    assert S.bootstrap_clips(a, b) == S.bootstrap_clips(a, b)
    assert S.bootstrap_clips(a, b).n_clips == 40


def test_bootstrap_of_identical_arms_is_zero() -> None:
    a = np.random.default_rng(3).uniform(0.5, 0.8, 40)
    ci = S.bootstrap_clips(a, a.copy())
    assert (ci.mean_diff, ci.low, ci.high) == (0.0, 0.0, 0.0)


def test_recovered_fraction() -> None:
    frac = S.recovered_fraction(np.array([0.55, 0.60]), np.array([0.50, 0.50]),
                                np.array([0.70, 0.60]))
    np.testing.assert_allclose(frac, [0.25, 1.0])


def test_bootstrap_statistic_generalizes_the_difference() -> None:
    rng = np.random.default_rng(4)
    a, b, c = rng.normal(0.7, 0.1, 40), rng.normal(0.6, 0.1, 40), rng.normal(0.9, 0.05, 40)
    def same(x, y):
        return np.allclose([x.mean_diff, x.low, x.high], [y.mean_diff, y.low, y.high]) and \
            x.n_clips == y.n_clips

    assert same(S.bootstrap_statistic([a, b], lambda x, y: x - y), S.bootstrap_clips(a, b))
    ratio = S.bootstrap_statistic([a, b, c], lambda m, lo, hi: (m - lo) / (hi - lo))
    assert ratio.mean_diff == pytest.approx((a.mean() - b.mean()) / (c.mean() - b.mean()))
    assert ratio.low < ratio.mean_diff < ratio.high
    # as três entradas são reamostradas juntas: com c = b + 1 a fração é exatamente a − b
    tied = S.bootstrap_statistic([a, b, b + 1], lambda m, lo, hi: (m - lo) / (hi - lo))
    assert same(tied, S.bootstrap_clips(a, b))
