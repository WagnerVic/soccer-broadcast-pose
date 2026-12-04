from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from football_orient_pose.pseudolabels.manifest import read_manifest
from football_orient_pose.utils.keypoint_mapping import H3WB_COMPUTED_IDS

ROOT = Path(__file__).parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "build_pseudolabels_under_test", ROOT / "scripts/pseudolabels/build_pseudolabels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _views_npz(path: Path, n: int = 120, with_gt: bool = True, gt_shift: float = 0.0) -> Path:
    rng = np.random.default_rng(0)
    base = rng.uniform(20, 80, size=(n, 17, 2))
    spread = np.where(rng.random((n, 17)) < 0.7, 0.5, 8.0)[:, None, :, None]
    views = base[:, None] + rng.normal(0, 1, (n, 12, 17, 2)) * spread
    conf = rng.uniform(0.2, 0.9, (n, 1, 17, 1)).repeat(12, axis=1)
    extra = {"gt": base + gt_shift} if with_gt else {}
    np.savez(path, views=np.concatenate([views, conf], -1),
             key=np.array([f"{i // 20:05d}/{i % 20 + 1:03d}" for i in range(n)]),
             clip_id=np.array([f"{i // 20:05d}" for i in range(n)]),
             frame_idx=np.array([i % 20 + 1 for i in range(n)]),
             img_path=np.array([f"data/3dsp/train/x/{i}.jpg" for i in range(n)]),
             width=np.full(n, 100), height=np.full(n, 134), has_gt=with_gt,
             checkpoint="runs/x/A/best_PCK.pth", **extra)
    return path


@pytest.mark.parametrize("rule", ["fixed_ratio", "density"])
def test_end_to_end_manifest(tmp_path: Path, rule: str) -> None:
    mod = _load()
    stats = mod.build(_views_npz(tmp_path / "v.npz"), rule, tmp_path / "out", seed=1)
    items, meta = read_manifest(tmp_path / "out" / "pseudo.json")
    assert len(items) == 120 and meta["rule"] == rule and meta["seed"] == 1
    vis = np.array([it["visible"] for it in items])
    assert set(np.unique(vis)) <= {0, 1} and not vis[:, H3WB_COMPUTED_IDS].any()
    assert items[0]["height"] == 134 and items[0]["key"] == "00000/001"
    saved = json.loads((tmp_path / "out" / "stats.json").read_text())
    assert saved["rule"] == rule and saved == stats
    assert 0 < stats["kept_fraction_total"] < 1


def test_ground_truth_is_never_read(tmp_path: Path) -> None:
    mod = _load()
    mod.build(_views_npz(tmp_path / "a.npz"), "density", tmp_path / "a", seed=1)
    mod.build(_views_npz(tmp_path / "b.npz", gt_shift=30.0), "density", tmp_path / "b", seed=1)
    mod.build(_views_npz(tmp_path / "c.npz", with_gt=False), "density", tmp_path / "c", seed=1)
    a, _ = read_manifest(tmp_path / "a" / "pseudo.json")
    b, _ = read_manifest(tmp_path / "b" / "pseudo.json")
    c, _ = read_manifest(tmp_path / "c" / "pseudo.json")
    assert a == b == c


@pytest.mark.parametrize("rule", ["fixed_ratio", "density"])
def test_crops_without_any_kept_joint_are_dropped(tmp_path: Path, rule: str) -> None:
    path = _views_npz(tmp_path / "v.npz")
    z = dict(np.load(path))
    z["views"][:3, :, :, 2] = 0.0  # abaixo do piso em todas as articulações
    np.savez(path, **z)
    stats = _load().build(path, rule, tmp_path / "out", seed=1)
    items, meta = read_manifest(tmp_path / "out" / "pseudo.json")
    assert not {it["key"] for it in items} & {"00000/001", "00000/002", "00000/003"}
    assert all(any(it["visible"]) for it in items)
    assert meta["n_crops"] == 120 and meta["n_items"] == len(items) == 120 - stats["n_empty"]
    assert stats["n_empty"] >= 3


def test_unknown_rule(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _load().build(_views_npz(tmp_path / "v.npz"), "oracle", tmp_path / "o", seed=0)
