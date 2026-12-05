from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from football_orient_pose.pseudolabels import manifest as M
from football_orient_pose.utils.keypoint_mapping import H3WB_COMPUTED_IDS, H3WB_PREDICTED_IDS


def test_crops_use_the_real_image_size(dsp_root: Path) -> None:
    crops = M.crops_from_split(dsp_root, dsp_root / "split.json", "train")
    assert len(crops) == 40
    assert crops[0].key == "00002/001" and crops[0].frame_idx == 1
    assert (crops[0].width, crops[0].height) == (100, 134)  # o JSON diz 100×100
    assert (crops[-1].width, crops[-1].height) == (100, 100)
    assert crops[-1].key == "00003/020"


def test_unknown_split_key_fails(dsp_root: Path) -> None:
    for bad in ("val", "seed"):
        with pytest.raises(ValueError):
            M.crops_from_split(dsp_root, dsp_root / "split.json", bad)


def test_labeled_items_hide_only_the_derived_joints(dsp_root: Path) -> None:
    crops = M.crops_from_split(dsp_root, dsp_root / "split.json", "test")
    items = M.labeled_items(crops, dsp_root)
    vis = np.array([it["visible"] for it in items])
    assert set(np.unique(vis)) == {0, 1}
    assert (vis[:, H3WB_COMPUTED_IDS] == 0).all() and (vis[:, H3WB_PREDICTED_IDS] == 1).all()
    from football_orient_pose.utils.data_io import load_keypoints_2d
    gt = load_keypoints_2d(dsp_root / "train/00001/posture/005.json")
    np.testing.assert_allclose(items[4]["keypoints"], gt)


def test_pseudo_items_apply_the_mask_and_never_the_derived(dsp_root: Path) -> None:
    crops = M.crops_from_split(dsp_root, dsp_root / "split.json", "test")[:3]
    kps = np.random.default_rng(0).uniform(0, 100, size=(3, 17, 2))
    keep = np.ones((3, 17), dtype=bool)
    keep[1, 5] = False
    items = M.pseudo_items(crops, kps, keep)
    vis = np.array([it["visible"] for it in items])
    assert vis[1, 5] == 0 and vis[0, 5] == 1
    assert (vis[:, H3WB_COMPUTED_IDS] == 0).all()
    assert set(np.unique(vis)) <= {0, 1}
    np.testing.assert_allclose(items[2]["keypoints"], kps[2])
    with pytest.raises(ValueError):
        M.pseudo_items(crops, kps[:2], keep[:2])


def test_manifest_roundtrip(dsp_root: Path, tmp_path: Path) -> None:
    crops = M.crops_from_split(dsp_root, dsp_root / "split.json", "selection")
    items = M.labeled_items(crops, dsp_root)
    path = M.write_manifest(tmp_path / "m/labels.json", items, {"seed": 3})
    back, meta = M.read_manifest(path)
    assert back == items and meta == {"seed": 3}
    assert M.crops_of(back) == crops


def test_crops_from_dirs_for_unlabeled_images(tmp_path: Path) -> None:
    for clip in ("00002", "00001"):
        (tmp_path / "brazil" / clip / "img").mkdir(parents=True)
        for f in (2, 1):
            cv2.imwrite(str(tmp_path / "brazil" / clip / "img" / f"{f:03d}.jpg"),
                        np.zeros((120, 100, 3), np.uint8))
    (tmp_path / "brazil" / "notes").mkdir()  # pasta sem img/ é ignorada
    crops = M.crops_from_dirs(tmp_path / "brazil", "brazil")
    assert [c.key for c in crops] == ["brazil/00001/001", "brazil/00001/002",
                                      "brazil/00002/001", "brazil/00002/002"]
    assert (crops[0].width, crops[0].height) == (100, 120)


def _item(kps, visible, w=100, h=200) -> dict:
    return {"keypoints": kps, "visible": visible, "width": w, "height": h}


def test_first_item_inside_skips_items_with_a_visible_joint_off_the_image() -> None:
    inside = [[50.0, 100.0]] * 17
    vis = [1] * 17
    foot_out = [*inside[:16], [50.0, 200.0]]  # y = altura: já fora
    right_out = [[100.0, 10.0], *inside[1:]]  # x = largura
    left_out = [[-0.5, 10.0], *inside[1:]]
    top_out = [[50.0, -0.5], *inside[1:]]
    hidden_out = [[150.0, 100.0], *inside[1:]]  # fora, mas com máscara 0: não conta
    items = [_item(foot_out, vis), _item(right_out, vis), _item(left_out, vis),
             _item(top_out, vis), _item(inside, [0] * 17), _item(hidden_out, [0] + vis[1:]),
             _item(inside, vis)]
    assert M.first_item_inside(items) == 5
    assert M.first_item_inside([_item([[99.9, 199.9]] * 17, vis)]) == 0
    with pytest.raises(ValueError, match="nenhum item"):
        M.first_item_inside(items[:5])
