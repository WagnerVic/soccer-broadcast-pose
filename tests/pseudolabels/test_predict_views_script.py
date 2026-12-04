from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from football_orient_pose.pseudolabels import manifest as M

ROOT = Path(__file__).parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "predict_views_under_test", ROOT / "scripts/pseudolabels/predict_views.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _center_predictor(images: list[np.ndarray]) -> np.ndarray:
    """Prevê os 17 joints no centro de cada imagem."""
    out = np.zeros((len(images), 17, 3), np.float32)
    for i, img in enumerate(images):
        out[i, :, 0] = img.shape[1] / 2
        out[i, :, 1] = img.shape[0] / 2
        out[i, :, 2] = 0.7
    return out


def test_split_mode_saves_views_and_ground_truth(dsp_root: Path, tmp_path: Path) -> None:
    mod = _load()
    args = mod._parse_args(["--checkpoint", "c.pth", "--config", "x.py", "--split", "train",
                            "--split-config", str(dsp_root / "split.json"),
                            "--data-dir", str(dsp_root), "--output", str(tmp_path / "v.npz")])
    mod.run(args, _center_predictor)
    z = np.load(tmp_path / "v.npz")
    assert z["views"].shape == (40, 12, 17, 3)
    assert bool(z["has_gt"]) and z["gt"].shape == (40, 17, 2)
    assert z["key"][0] == "00002/001" and z["height"][0] == 134
    # vista 0 = a própria imagem de 100×134; vista 1 desespelhada: x = (w − 1) − w/2
    np.testing.assert_allclose(z["views"][0, 0, 3, :2], [50, 67])
    np.testing.assert_allclose(z["views"][0, 1, 3, :2], [49, 67])
    assert bool(z["flip_test"]) is False


def test_manifest_mode_without_labels(dsp_root: Path, tmp_path: Path) -> None:
    mod = _load()
    crops = M.crops_from_split(dsp_root, dsp_root / "split.json", "test")
    from dataclasses import asdict
    M.write_manifest(tmp_path / "pool.json", [asdict(c) for c in crops])
    args = mod._parse_args(["--checkpoint", "c.pth", "--config", "x.py", "--manifest",
                            str(tmp_path / "pool.json"), "--output", str(tmp_path / "p.npz"),
                            "--limit", "5"])
    mod.run(args, _center_predictor)
    z = np.load(tmp_path / "p.npz")
    assert z["views"].shape == (5, 12, 17, 3)
    assert not bool(z["has_gt"]) and "gt" not in z.files
