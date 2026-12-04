from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from football_orient_pose.pseudolabels import views as V
from football_orient_pose.utils.keypoint_mapping import (
    H3WB_COMPUTED_IDS,
    H3WB_FLIP_INDICES,
    H3WB_PREDICTED_IDS,
)

ROOT = Path(__file__).parents[2]


def _blob_image(x: float, y: float, w: int = 100, h: int = 134) -> np.ndarray:
    """Imagem preta com uma mancha gaussiana (pico 150) centrada em (x, y)."""
    yy, xx = np.mgrid[0:h, 0:w]
    g = 150.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.0**2))
    return np.repeat(g[..., None], 3, axis=2).astype(np.uint8)


def _blob_center(img: np.ndarray) -> np.ndarray:
    g = img[..., 0].astype(np.float64)
    g = np.clip(g - np.median(g), 0, None)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    return np.array([(g * xx).sum() / g.sum(), (g * yy).sum() / g.sum()])


def _fake_predict_many(images: list[np.ndarray]) -> np.ndarray:
    """Prevê os 17 joints no centro da mancha, com confiança 0,9."""
    out = np.zeros((len(images), 17, 3), dtype=np.float32)
    for i, img in enumerate(images):
        out[i, :, :2] = _blob_center(img)
        out[i, :, 2] = 0.9
    return out


def test_flip_indices_match_dataset_metainfo() -> None:
    text = (ROOT / "src/football_orient_pose/finetuning/dataset.py").read_text()
    literal = re.search(r"flip_indices=\[([0-9, ]+)\]", text).group(1)
    assert H3WB_FLIP_INDICES == [int(v) for v in literal.split(",")]
    assert [H3WB_FLIP_INDICES[j] for j in H3WB_FLIP_INDICES] == list(range(17))


def test_predicted_ids_are_the_13_not_derived() -> None:
    assert len(H3WB_PREDICTED_IDS) == 13
    assert set(H3WB_PREDICTED_IDS) | set(H3WB_COMPUTED_IDS) == set(range(17))


def test_view_zero_is_the_original_and_order_is_fixed() -> None:
    img = _blob_image(40, 70)
    views = V.make_views(img, "00012/007")
    assert len(views) == V.N_VIEWS
    np.testing.assert_array_equal(views[0], img)
    np.testing.assert_array_equal(views[1], img[:, ::-1])


def test_views_are_deterministic_per_key() -> None:
    img = _blob_image(40, 70)
    a = V.make_views(img, "00012/007")
    b = V.make_views(img, "00012/007")
    c = V.make_views(img, "00012/008")
    for va, vb in zip(a, b):
        np.testing.assert_array_equal(va, vb)
    assert any(not np.array_equal(va, vc) for va, vc in zip(a[2:], c[2:]))


def test_sampled_params_stay_in_range() -> None:
    for k in range(50):
        for p in V.sample_params(f"{k:05d}/001"):
            assert abs(p.angle) <= V.MAX_ROTATION_DEG
            assert V.SCALE_RANGE[0] <= p.scale <= V.SCALE_RANGE[1]
            assert max(abs(p.shift[0]), abs(p.shift[1])) <= V.MAX_SHIFT
            assert V.CONTRAST_RANGE[0] <= p.contrast <= V.CONTRAST_RANGE[1]
            assert abs(p.brightness) <= V.MAX_BRIGHTNESS


@pytest.mark.parametrize("key", ["00001/001", "00077/013", "00150/020"])
def test_each_view_maps_back_to_the_original_point(key: str) -> None:
    x, y = 46.0, 71.0
    img = _blob_image(x, y)
    preds = _fake_predict_many(V.make_views(img, key))
    back = V.views_to_original(preds, key, img.shape[1], img.shape[0])
    for v in range(V.N_VIEWS):
        # a mancha é simétrica, então só a geometria importa aqui
        np.testing.assert_allclose(back[v, 0, :2], [x, y], atol=1.0, err_msg=f"vista {v}")
    np.testing.assert_array_equal(back[..., 2], np.float32(0.9))


def test_shift_is_a_fraction_of_width_and_height() -> None:
    p = V.AugParams(angle=0.0, scale=1.0, shift=(0.1, -0.05), contrast=1.0, brightness=0.0)
    m = V.affine_matrix(p, width=100, height=134)
    np.testing.assert_allclose(V.apply_affine(np.array([50.0, 67.0]), m), [60.0, 60.3], atol=1e-6)


def test_unflip_restores_pose_and_swaps_sides() -> None:
    rng = np.random.default_rng(0)
    w = 100
    pose = rng.uniform(0, 99, size=(17, 2)).astype(np.float32)
    seen_in_mirror = pose[H3WB_FLIP_INDICES].copy()
    seen_in_mirror[:, 0] = (w - 1) - seen_in_mirror[:, 0]
    np.testing.assert_allclose(V.unflip(seen_in_mirror, w), pose, atol=1e-5)


def test_predict_views_keeps_item_order_across_chunks() -> None:
    centers = [(30.0, 60.0), (50.0, 80.0), (60.0, 50.0)]
    images = [_blob_image(x, y) for x, y in centers]
    keys = [f"{i:05d}/001" for i in range(3)]
    out = V.predict_views(images, keys, _fake_predict_many, chunk=2)
    assert out.shape == (3, V.N_VIEWS, 17, 3)
    for i, c in enumerate(centers):
        np.testing.assert_allclose(out[i, :, 5, :2], np.tile(c, (V.N_VIEWS, 1)), atol=1.0)
