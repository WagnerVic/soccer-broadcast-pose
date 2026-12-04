from __future__ import annotations

import numpy as np

from football_orient_pose.pseudolabels.density import dispersion, mean_shift_mode, pose_mode
from football_orient_pose.utils.keypoint_mapping import derive_h3wb_centers


def _cluster(center: tuple[float, float], n: int, seed: int, sd: float = 0.3) -> np.ndarray:
    return np.random.default_rng(seed).normal(center, sd, size=(n, 2))


def test_mode_ignores_outliers_where_the_mean_fails() -> None:
    pts = np.vstack([_cluster((10, 10), 9, 0), [[40, 40], [-20, 5], [10, 60]]])
    mode = mean_shift_mode(pts)
    np.testing.assert_allclose(mode, [10, 10], atol=0.5)
    assert np.linalg.norm(pts.mean(0) - [10, 10]) > 3


def test_mode_picks_the_larger_group() -> None:
    a = np.vstack([_cluster((0, 0), 7, 1), _cluster((20, 0), 5, 2)])
    b = np.vstack([_cluster((0, 0), 5, 3), _cluster((20, 0), 7, 4)])
    np.testing.assert_allclose(mean_shift_mode(a), [0, 0], atol=0.5)
    np.testing.assert_allclose(mean_shift_mode(b), [20, 0], atol=0.5)


def test_mode_moves_with_translation() -> None:
    pts = np.vstack([_cluster((5, 7), 8, 5, sd=1.0), _cluster((15, 2), 4, 6)])
    shift = np.array([123.4, -56.7])
    np.testing.assert_allclose(mean_shift_mode(pts + shift), mean_shift_mode(pts) + shift,
                               atol=1e-3)


def test_far_apart_points_do_not_collapse() -> None:
    # pontos a 50 px uns dos outros: partindo da mediana, os pesos do núcleo de 2 px ficam perto
    # de 1e-34 e o mean-shift não sai do lugar
    pts = np.stack([500 + 50 * np.arange(12), np.full(12, 500.0)], axis=1)
    mode = mean_shift_mode(pts)
    assert np.isfinite(mode).all()
    assert np.min(np.linalg.norm(pts - mode, axis=1)) < 1e-3


def test_mode_works_on_batches() -> None:
    a = np.vstack([_cluster((0, 0), 9, 7), [[30, 30]] * 3])
    b = np.vstack([_cluster((8, 3), 9, 8), [[-30, 30]] * 3])
    out = mean_shift_mode(np.stack([a, b])[None])  # (1, 2, 12, 2)
    assert out.shape == (1, 2, 2)
    np.testing.assert_allclose(out[0], [[0, 0], [8, 3]], atol=0.5)


def test_pose_mode_recomputes_derived_joints() -> None:
    rng = np.random.default_rng(9)
    base = rng.uniform(10, 90, size=(2, 17, 2))
    views = base[:, None] + rng.normal(0, 0.2, size=(2, 12, 17, 2))
    views = np.concatenate([views, np.ones((2, 12, 17, 1))], axis=-1)
    views[:, :, 0, :2] = 999.0  # derivado previsto errado de propósito
    mode = pose_mode(views)
    assert mode.shape == (2, 17, 2)
    np.testing.assert_allclose(mode, derive_h3wb_centers(mode), atol=1e-5)
    np.testing.assert_allclose(mode[:, 1], base[:, 1], atol=0.5)


def test_dispersion_is_mean_squared_distance() -> None:
    views = np.zeros((1, 4, 17, 3))
    views[0, :, 3, :2] = [[0, 0], [2, 0], [0, 2], [0, 0]]
    disp = dispersion(views, np.zeros((1, 17, 2)))
    assert disp.shape == (1, 17)
    assert disp[0, 3] == 2.0  # (0 + 4 + 4 + 0) / 4
    assert disp[0, 0] == 0.0


def test_identical_views_give_that_view() -> None:
    pose = derive_h3wb_centers(np.random.default_rng(4).uniform(20, 80, (3, 17, 2)))
    views = np.repeat(pose[:, None], 12, axis=1)
    np.testing.assert_allclose(pose_mode(views), pose, atol=1e-4)


def test_a_very_wide_kernel_gives_the_mean() -> None:
    pts = np.random.default_rng(5).uniform(0, 100, (12, 2))
    np.testing.assert_allclose(mean_shift_mode(pts, bandwidth=1e4), pts.mean(0), atol=1e-2)
