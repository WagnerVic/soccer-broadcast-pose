from __future__ import annotations

import numpy as np
import pytest

from football_orient_pose.evaluation import compute_mpjpe_2d, compute_pck
from football_orient_pose.pseudolabels import scoring as SC


def _poses(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    gt = rng.uniform(10, 90, size=(n, 17, 2))
    pred = gt + rng.normal(0, 6, size=(n, 17, 2))
    return pred, gt


def test_width_hits_average_to_compute_pck() -> None:
    pred, gt = _poses(60, 0)
    gt[7, [14, 11, 1, 4]] = gt[7, 14]  # quadro sem régua: fica fora, como no compute_pck
    hits = SC.joint_hits(pred, gt, 0.2, "width")
    assert np.isnan(hits[7]).all()
    ref = compute_pck(pred, gt, 0.2)
    assert np.nanmean(hits) == pytest.approx(ref.global_score)
    np.testing.assert_allclose(np.nanmean(hits, axis=0), ref.per_joint, atol=1e-6)


def test_errors_average_to_compute_mpjpe() -> None:
    pred, gt = _poses(30, 1)
    assert SC.joint_errors(pred, gt).mean() == pytest.approx(
        compute_mpjpe_2d(pred, gt).global_mpjpe, rel=1e-6)


def test_diagonal_ruler_by_hand() -> None:
    gt = np.zeros((1, 17, 2))
    gt[0, 14] = [0, 0]    # ombro esquerdo
    gt[0, 4] = [30, 40]   # quadril direito → diagonal = 50
    gt[0, 11] = [100, 0]  # ombro direito → largura = 100
    pred = gt.copy()
    pred[0, 2] += [4.9, 0]  # erro 4,9 < 0,1·50
    pred[0, 3] += [5.1, 0]  # erro 5,1 > 0,1·50, mas < 0,2·100
    hits_d = SC.joint_hits(pred, gt, 0.1, "diagonal")
    hits_w = SC.joint_hits(pred, gt, 0.2, "width")
    assert SC.torso_diagonal(gt)[0] == pytest.approx(50.0)
    assert hits_d[0, 2] == 1 and hits_d[0, 3] == 0
    assert hits_w[0, 3] == 1


def test_per_clip_mean_keeps_first_seen_order() -> None:
    values = np.array([1.0, 0.0, 1.0, 1.0, np.nan, 0.0])
    clips = np.array(["b", "b", "a", "a", "a", "c"])
    order, means = SC.per_clip_mean(values, clips)
    assert order == ["b", "a", "c"]
    np.testing.assert_allclose(means, [0.5, 1.0, 0.0])


def test_summarize_keys() -> None:
    pred, gt = _poses(10, 2)
    out = SC.summarize(pred, gt)
    assert set(out) == {"pck_02", "pck_diag_01", "mpjpe_px"}
    assert out["pck_02"] == pytest.approx(compute_pck(pred, gt, 0.2).global_score)
