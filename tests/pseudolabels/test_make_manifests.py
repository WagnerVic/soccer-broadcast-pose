from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from football_orient_pose.pseudolabels import manifest as M
from football_orient_pose.utils.keypoint_mapping import H3WB_COMPUTED_IDS, H3WB_FLIP_INDICES

ROOT = Path(__file__).parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "make_manifests_under_test", ROOT / "scripts/pseudolabels/make_manifests.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_data_info_uses_real_box_and_binary_mask(dsp_root: Path) -> None:
    crops = M.crops_from_keys(dsp_root, ["00002/003"])
    kps = np.full((1, 17, 2), 50.0)
    keep = np.ones((1, 17), bool)
    keep[0, 12] = False
    item = M.pseudo_items(crops, kps, keep)[0]
    info = M.data_info(item, 7, H3WB_FLIP_INDICES)
    np.testing.assert_array_equal(info["bbox"], [[0, 0, 100, 134]])
    assert info["keypoints"].shape == (1, 17, 2) and info["keypoints_visible"].shape == (1, 17)
    assert info["keypoints_visible"][0, 12] == 0 and info["num_keypoints"] == 12
    assert (info["keypoints_visible"][0, H3WB_COMPUTED_IDS] == 0).all()
    assert info["flip_indices"] == H3WB_FLIP_INDICES and info["id"] == 7


def test_data_info_rejects_soft_or_missing_labels(dsp_root: Path) -> None:
    crops = M.crops_from_keys(dsp_root, ["00001/001"])
    item = M.labeled_items(crops, dsp_root)[0]
    with pytest.raises(ValueError):
        M.data_info({**item, "visible": [0.5] * 17}, 0, H3WB_FLIP_INDICES)
    with pytest.raises(ValueError):
        M.data_info({k: v for k, v in item.items() if k != "keypoints"}, 0, H3WB_FLIP_INDICES)


def test_build_all_writes_nested_labels_and_disjoint_pools(dsp_root: Path, tmp_path: Path) -> None:
    split = tmp_path / "split_sel.json"
    split.write_text(json.dumps({"test": ["00009"], "selection": ["00003"],
                                 "train": ["00001", "00002"]}))
    out = tmp_path / "manifests"
    paths = _load().build_all(dsp_root, split, [1, 2], [1, 2], out)
    assert len(paths) == 2 + 2 * 2 * 2

    sel, _ = M.read_manifest(out / "selection.json")
    full, _ = M.read_manifest(out / "train_full.json")
    assert len(sel) == 20 and len(full) == 40
    for seed in (1, 2):
        l1, meta = M.read_manifest(out / f"seed_{seed}/labels_L1.json")
        l2, _ = M.read_manifest(out / f"seed_{seed}/labels_L2.json")
        pool2, pmeta = M.read_manifest(out / f"seed_{seed}/pool_L2.json")
        assert meta == {**meta, "seed": seed, "budget": 1, "kind": "labels"}
        assert [it["key"] for it in l1] == [it["key"] for it in l2][:1]
        assert len(pool2) == 38 and pmeta["kind"] == "pool"
        assert all("keypoints" not in it for it in pool2)  # gabarito escondido
        assert not {it["key"] for it in pool2} & {it["key"] for it in l2}


def test_external_manifest_joins_folders_with_prefixes(dsp_root: Path, tmp_path: Path,
                                                       monkeypatch) -> None:
    mod = _load()
    other = tmp_path / "brazil" / "f000030" / "img"
    other.mkdir(parents=True)
    for i in (1, 2):
        cv2.imwrite(str(other / f"{i:03d}.jpg"), np.zeros((100, 100, 3), np.uint8))
    out = tmp_path / "man"
    monkeypatch.setattr(sys, "argv", ["x", "--out-dir", str(out), "--external",
                                      f"3dsp-test={dsp_root / 'train'}",
                                      f"brazil={tmp_path / 'brazil'}"])
    mod.main()
    assert sorted(p.name for p in out.iterdir()) == ["external.json"]
    items, meta = M.read_manifest(out / "external.json")
    assert len(items) == 62 and meta["sources"]["brazil"]["n_crops"] == 2
    assert items[-1]["key"] == "brazil/f000030/002" and items[-1]["frame_idx"] == 2
    big = next(it for it in items if it["key"] == "3dsp-test/00002/001")
    assert (big["width"], big["height"]) == (100, 134)
    assert M.crops_of(items)[0].key == "3dsp-test/00001/001"

    with pytest.raises(ValueError, match="prefixo=pasta"):
        mod.build_external(["sem-igual"], out)
    with pytest.raises(ValueError, match="repetidas"):
        mod.build_external([f"a={tmp_path / 'brazil'}", f"a={tmp_path / 'brazil'}"], out)
    (tmp_path / "vazia").mkdir()
    with pytest.raises(ValueError, match="nenhum recorte"):
        mod.build_external([f"v={tmp_path / 'vazia'}"], out)
