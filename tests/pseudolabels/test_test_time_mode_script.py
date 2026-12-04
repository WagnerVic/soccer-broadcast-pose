from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from football_orient_pose.utils.keypoint_mapping import derive_h3wb_centers

ROOT = Path(__file__).parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "test_time_mode_under_test", ROOT / "scripts/pseudolabels/test_time_mode.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_pair(tmp: Path, name: str, seed: int, n_clips: int = 6) -> tuple[Path, Path]:
    """Referência com erros grosseiros em 20% das articulações; vistas concentradas no gabarito."""
    rng = np.random.default_rng(seed)
    n = n_clips * 20
    gt = derive_h3wb_centers(rng.uniform(20, 80, size=(n, 17, 2)))
    ref = gt + rng.normal(0, 1.0, size=gt.shape)
    bad = rng.random((n, 17)) < 0.2
    ref[bad] += 25.0
    views = gt[:, None] + rng.normal(0, 0.8, size=(n, 12, 17, 2))
    views[:, 7:] += rng.normal(0, 15, size=(n, 5, 17, 2))  # 5 vistas espalhadas
    views[:, 0][rng.random((n, 17)) < 0.3] += 25.0  # a vista 0 sozinha também erra
    views = np.concatenate([views, np.full((n, 12, 17, 1), 0.8)], axis=-1)
    clip = np.repeat([f"{c:05d}" for c in range(n_clips)], 20)
    frame = np.tile(np.arange(1, 21), n_clips)
    p, v = tmp / f"{name}_preds.npz", tmp / f"{name}_views.npz"
    np.savez(p, pred=derive_h3wb_centers(ref), gt=gt, clip_id=clip, frame_idx=frame,
             flip_test=True)
    np.savez(v, views=views, gt=gt, clip_id=clip, frame_idx=frame, has_gt=True)
    return p, v


def test_mode_beats_reference_and_writes_tables(tmp_path: Path) -> None:
    mod = _load()
    pairs = [(f"r{i}", *_write_pair(tmp_path, f"r{i}", i)) for i in range(3)]
    models = [(n, mod.load_pair(p, v)) for n, p, v in pairs]
    res = mod.analyze(models)
    assert len(res["rows"]) == 3
    assert all(r["pck_02_mode"] > r["pck_02_ref"] for r in res["rows"])
    assert all(r["pck_02_mode"] > r["pck_02_view0"] for r in res["rows"])
    assert res["test"].n == 3 and res["test"].mean_diff > 0
    assert res["ci"].n_clips == 6 and res["ci"].low > 0
    paths = mod.write_outputs(res, "fm_test", "model", tmp_path / "out")
    assert [p.suffix for p in paths] == [".csv", ".md", ".json"]
    summary = json.loads(paths[2].read_text())
    assert summary["pair_by"] == "model" and len(summary["rows"]) == 3
    assert "t pareado por model (n = 3)" in paths[1].read_text()


def test_misaligned_pairs_are_rejected(tmp_path: Path) -> None:
    mod = _load()
    p, v = _write_pair(tmp_path, "a", 0)
    z = dict(np.load(v))
    z["frame_idx"] = z["frame_idx"][::-1]
    np.savez(v, **z)
    with pytest.raises(ValueError, match="mesma ordem"):
        mod.load_pair(p, v)


def test_reference_without_flip_is_rejected(tmp_path: Path) -> None:
    mod = _load()
    p, v = _write_pair(tmp_path, "a", 0)
    z = dict(np.load(p))
    z["flip_test"] = False
    np.savez(p, **z)
    with pytest.raises(ValueError, match="espelhamento"):
        mod.load_pair(p, v)
