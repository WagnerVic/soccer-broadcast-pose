from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from football_orient_pose.pseudolabels import quality as Q
from football_orient_pose.pseudolabels import shape as SH
from football_orient_pose.utils.keypoint_mapping import H3WB_COMPUTED_IDS, H3WB_PREDICTED_IDS


def test_auroc_matches_sklearn_with_ties() -> None:
    rng = np.random.default_rng(0)
    label = rng.random(300) < 0.4
    score = np.round(label * 0.5 + rng.normal(0, 0.5, 300), 1)  # muitos empates
    assert Q.auroc(score, label) == pytest.approx(roc_auc_score(label, score))
    assert np.isnan(Q.auroc(score, np.ones(300, bool)))


def test_pseudo_quality_counts_only_kept_joints() -> None:
    gt = np.zeros((2, 17, 2))
    gt[:, 14] = [0, 0]
    gt[:, 11] = [50, 0]  # largura 50 → tolerância de 10 px
    gt[:, 4] = [30, 40]  # diagonal 50 → tolerância de 5 px
    pred = gt.copy()
    pred[0, 2] += [7, 0]   # certo em largura@0,2, errado em diagonal@0,1
    pred[1, 2] += [20, 0]  # errado nos dois
    keep = np.zeros((2, 17), bool)
    keep[:, 2] = True
    q = Q.pseudo_quality(pred, keep, gt)
    assert q["n_kept"] == 2 and q["error_px"] == pytest.approx(13.5)
    assert q["precision width@0.2"] == 0.5 and q["n_correct width@0.2"] == 1
    assert q["precision diagonal@0.1"] == 0.0
    assert q["precision_per_joint width@0.2"]["2"] == 0.5
    assert np.isnan(q["precision_per_joint width@0.2"]["3"])


def test_weight_vs_accuracy() -> None:
    hits = np.zeros((10, 17), bool)
    weights = {}
    for i, j in enumerate(H3WB_PREDICTED_IDS):
        hits[: i % 10, j] = True
        weights[str(j)] = (i % 10) / 10
    out = Q.weight_vs_accuracy(weights, hits)
    assert out["pearson"] == pytest.approx(1.0)
    assert out["per_joint"]["1"]["accuracy"] == 0.0
    eligible = np.ones_like(hits)
    eligible[5:] = False  # só os 5 primeiros recortes
    j = H3WB_PREDICTED_IDS[3]  # 3 acertos nos 5 primeiros, 3 nos 10
    assert Q.weight_vs_accuracy(weights, hits, eligible)["per_joint"][str(j)]["accuracy"] == 0.6


def test_point_in_the_pca_subspace_has_zero_residual() -> None:
    rng = np.random.default_rng(0)
    x = 3.0 + rng.normal(size=(200, 26)) * np.r_[np.full(4, 5.0), np.full(22, 0.01)]
    mu, comps = SH.pca_fit(x)
    inside = mu + rng.normal(size=(5, len(comps))) @ comps
    r = SH.pca_residual(inside, mu, comps)
    np.testing.assert_allclose(r[:, H3WB_PREDICTED_IDS], 0.0, atol=1e-9)
    assert np.isnan(r[:, H3WB_COMPUTED_IDS]).all()


def _shapes(n: int, seed: int) -> np.ndarray:
    """Poses de um modelo de baixa dimensão: molde + 2 modos de variação + ruído."""
    rng = np.random.default_rng(seed)
    template = rng.uniform(20, 80, size=(17, 2))
    modes = rng.normal(0, 3, size=(2, 17, 2))
    coef = rng.normal(0, 1, size=(n, 2))
    return template + np.einsum("nk,kjd->njd", coef, modes) + rng.normal(0, 0.3, (n, 17, 2))


def test_normalized_shape_is_translation_and_scale_free() -> None:
    p = _shapes(5, 0)
    np.testing.assert_allclose(SH.normalized_shape(p * 2 + 7), SH.normalized_shape(p), atol=1e-9)
    assert SH.normalized_shape(p).shape == (5, 26)


@pytest.mark.parametrize("signal", ["pca", "gmm"])
def test_moving_one_joint_raises_its_residual(signal: str) -> None:
    train = SH.normalized_shape(_shapes(400, 1))
    test_pose = _shapes(1, 1)
    j = 12  # cotovelo direito
    moved = test_pose.copy()
    moved[0, j] += [12, -9]
    x0, x1 = SH.normalized_shape(test_pose), SH.normalized_shape(moved)
    if signal == "pca":
        mu, comps = SH.pca_fit(train)
        r0, r1 = SH.pca_residual(x0, mu, comps), SH.pca_residual(x1, mu, comps)
    else:
        gm = SH.fit_shape_gmm(train, ks=(1, 2), seed=0)
        r0, r1 = SH.gmm_conditional_residual(x0, gm), SH.gmm_conditional_residual(x1, gm)
    assert r1[0, j] > 3 * r0[0, j]
    assert np.nanargmax(r1[0]) == j
    # uma pose plausível é bem explicada pelo modelo: resíduo muito menor que a distância à média
    dist_to_mean = np.linalg.norm((x0 - train.mean(0)).reshape(13, 2), axis=1).mean()
    assert np.nanmean(r0) < 0.3 * dist_to_mean
    assert np.isnan(r1[0, H3WB_COMPUTED_IDS]).all()
