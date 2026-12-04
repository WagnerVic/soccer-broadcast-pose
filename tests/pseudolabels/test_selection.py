from __future__ import annotations

import numpy as np
import pytest

from football_orient_pose.pseudolabels import selection as S
from football_orient_pose.pseudolabels.density import dispersion
from football_orient_pose.utils.keypoint_mapping import H3WB_COMPUTED_IDS, H3WB_PREDICTED_IDS


def _synthetic(n: int = 200, good_frac: float = 0.7, seed: int = 0):
    """Recortes "bons" (12 predições juntas, confiança alta) e "ruins" (espalhadas, baixa)."""
    rng = np.random.default_rng(seed)
    gt = rng.uniform(20, 80, size=(n, 17, 2))
    good = rng.random((n, 17)) < good_frac
    sd = np.where(good, 0.5, 10.0)[:, None, :, None]
    views = gt[:, None] + rng.normal(0, 1, size=(n, 12, 17, 2)) * sd
    conf = np.where(good, rng.uniform(0.7, 0.9, (n, 17)), rng.uniform(0.2, 0.4, (n, 17)))
    views = np.concatenate([views, np.repeat(conf[:, None, :, None], 12, axis=1)], axis=-1)
    return views, gt, good


def test_rank01() -> None:
    r = S.rank01(np.array([[3.0], [1.0], [2.0]]))
    np.testing.assert_allclose(r[:, 0], [1.0, 0.0, 0.5])


def test_ludwig_stability_is_measured_against_view0() -> None:
    views = np.zeros((1, 12, 17, 3))
    views[0, 0, 4, :2] = [3, 4]  # a vista 0 desloca 5 px; as outras 11 ficam na origem
    np.testing.assert_allclose(S.ludwig_stability(views)[0, 4], 25.0)
    assert S.ludwig_stability(views)[0, 5] == 0


def test_fixed_ratio_keeps_60_percent_of_eligible_with_view0_label() -> None:
    views, _, _ = _synthetic()
    sel = S.select_fixed_ratio(views)
    conf = views[:, 0, :, 2]
    floor = np.percentile(conf, 5, axis=0)
    for j in H3WB_PREDICTED_IDS:
        eligible = conf[:, j] >= floor[j]
        assert sel.keep[:, j].sum() == round(0.6 * eligible.sum())
        assert not sel.keep[~eligible, j].any()
    assert not sel.keep[:, H3WB_COMPUTED_IDS].any()
    np.testing.assert_allclose(sel.keypoints[:, 5], views[:, 0, 5, :2])
    # mantém os mais estáveis: o pior mantido é melhor que o melhor descartado entre os elegíveis
    st = S.ludwig_stability(views)[:, 5]
    el = conf[:, 5] >= floor[5]
    assert st[sel.keep[:, 5]].max() <= st[el & ~sel.keep[:, 5]].min()


def test_density_mixture_finds_the_good_group_and_uses_the_mode() -> None:
    views, gt, good = _synthetic()
    views[:, 0, :, :2] += 15.0  # a predição original erra; as outras 11 não
    sel = S.select_density(views, seed=0)
    for j in H3WB_PREDICTED_IDS:
        frac = sel.stats["mixture_fraction"][str(j)]
        el = views[:, 0, j, 2] >= np.percentile(views[:, 0, j, 2], 5)
        assert frac == pytest.approx(good[el, j].mean(), abs=0.05)
        assert good[sel.keep[:, j], j].mean() > 0.97
    kept = sel.keep & good
    err = np.linalg.norm(sel.keypoints - gt, axis=-1)[kept]
    assert np.median(err) < 1.0  # moda, não a vista 0 deslocada
    assert not sel.keep[:, H3WB_COMPUTED_IDS].any()


def test_floor_also_applies_to_the_density_rule() -> None:
    views, _, _ = _synthetic(seed=1)
    views[:10, :, 6, 2] = 0.0  # confiança mínima, mas predições bem juntas
    views[:10, :, 6, :2] = views[:10, :1, 6, :2]
    sel = S.select_density(views, seed=0)
    assert not sel.keep[:10, 6].any()


def test_density_is_deterministic_for_a_seed() -> None:
    # sem grupos nítidos: a solução do EM depende da inicialização, então só a semente a fixa
    rng = np.random.default_rng(2)
    views = rng.normal(50, 1, (150, 12, 17, 3)) * rng.lognormal(0, 1, (150, 1, 17, 1))
    views[..., 2] = rng.uniform(0, 1, (150, 1, 17))
    a, b = S.select_density(views, seed=3), S.select_density(views, seed=3)
    np.testing.assert_array_equal(a.keep, b.keep)
    assert a.stats == b.stats


def test_fixed_rule_cannot_see_the_mixture() -> None:
    views, _, good = _synthetic(good_frac=0.9, seed=4)
    fixed = S.select_fixed_ratio(views)
    dens = S.select_density(views, seed=0)
    j = H3WB_PREDICTED_IDS[3]
    assert fixed.keep[:, j].mean() < 0.6
    assert dens.keep[:, j].mean() > 0.8  # a mistura percebe que quase todos são bons


def test_confidence_ranking_keeps_the_most_confident() -> None:
    views, _, _ = _synthetic(seed=5)
    sel = S.select(views, label="view0", ranking="confidence", quantity="fixed")
    conf = views[:, 0, 13, 2]
    el = conf >= np.percentile(conf, 5)
    assert conf[sel.keep[:, 13]].min() >= conf[el & ~sel.keep[:, 13]].max()


def test_mode_stability_is_measured_around_the_mode() -> None:
    views, _, _ = _synthetic(seed=6)
    views[:, 0, :, :2] += 15.0  # vista 0 deslocada: instável contra a moda, não contra si
    a = S.select(views, label="view0", ranking="stability", quantity="fixed")
    b = S.select(views, label="mode", ranking="stability", quantity="fixed")
    assert not np.array_equal(a.keep, b.keep)


def test_unknown_choices_fail() -> None:
    views, _, _ = _synthetic(n=30)
    with pytest.raises(ValueError):
        S.select(views, label="median", ranking="both", quantity="fixed")
    with pytest.raises(ValueError):
        S.select(views, label="mode", ranking="both", quantity="half")


def _independent(n: int = 200, seed: int = 7) -> np.ndarray:
    """Dispersão e confiança independentes entre si: as duas ordens discordam."""
    rng = np.random.default_rng(seed)
    center = rng.uniform(20, 80, (n, 1, 17, 2))
    sd = rng.lognormal(0, 0.8, (n, 1, 17, 1))
    xy = center + rng.normal(0, 1, (n, 12, 17, 2)) * sd
    conf = rng.uniform(0.3, 0.9, (n, 1, 17, 1)).repeat(12, axis=1)
    return np.concatenate([xy, conf], -1)


def _eligible_idx(views: np.ndarray, j: int) -> np.ndarray:
    conf = views[:, 0, j, 2]
    return np.flatnonzero(conf >= np.percentile(conf, 5))


def test_density_orders_by_the_sum_of_both_ranks() -> None:
    views = _independent()
    sel = S.select_density(views, seed=0)
    disp = dispersion(views, sel.keypoints)
    for j in H3WB_PREDICTED_IDS:
        idx = _eligible_idx(views, j)
        score = S.rank01(-disp[idx, j]) + S.rank01(views[idx, 0, j, 2])
        kept = sel.keep[idx, j]
        if kept.any() and not kept.all():
            assert score[kept].min() >= score[~kept].max()


def test_mixture_quantity_is_the_share_with_posterior_above_half() -> None:
    views = _independent(seed=8)
    sel = S.select_density(views, seed=0)
    disp = dispersion(views, sel.keypoints)
    gaps = []
    for j in H3WB_PREDICTED_IDS:
        idx = _eligible_idx(views, j)
        feats = np.stack([-np.log(disp[idx, j] + S.DISP_EPS), views[idx, 0, j, 2]], axis=1)
        post, pi, _ = S.mixture_posterior(feats, 0)
        share = float((post > 0.5).mean())
        assert sel.stats["mixture_fraction"][str(j)] == pytest.approx(share, abs=1e-6)
        assert sel.keep[idx, j].sum() == round(share * len(idx))
        gaps.append(abs(share - pi))
    assert max(gaps) > 0.005  # nestes dados a fração e o π diferem em mais de um recorte
