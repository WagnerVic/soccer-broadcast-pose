from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import write_clip

from football_orient_pose.utils.keypoint_mapping import derive_h3wb_centers

ROOT = Path(__file__).parents[2]


def _load():
    sys.path.insert(0, str(ROOT / "scripts/pseudolabels"))
    spec = importlib.util.spec_from_file_location(
        "figuras_qualitativas_under_test", ROOT / "scripts/pseudolabels/figuras_qualitativas.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_image_path_follows_the_manifest() -> None:
    mod = _load()
    assert mod.image_path(Path("data"), "00042/7") == Path("data/train/00042/img/007.jpg")


def test_mode_examples_pick_the_largest_gain_and_loss() -> None:
    mod = _load()
    gt = np.zeros((3, 17, 2))
    view0, mode = gt.copy(), gt.copy()
    view0[1, 13] = [9.0, 0.0]   # moda acerta, original erra 9 px: maior ganho
    mode[2, 2] = [0.0, 4.0]     # moda erra 4 px: maior perda
    mode[0, 8] = [50.0, 0.0]    # articulação derivada: fora da conta
    ex = mod.mode_examples(view0, mode, gt)
    assert ex["ganho"] == {"crop": 1, "joint": 13, "diff_px": 9.0}
    assert ex["perda"] == {"crop": 2, "joint": 2, "diff_px": -4.0}


def test_random_crops_and_extremes() -> None:
    mod = _load()
    a = mod.random_crops(100)
    assert a == mod.random_crops(100) and len(set(a)) == 4 and a == sorted(a)
    assert mod.random_crops(3) == [0, 1, 2]
    best, worst = mod.extremes(np.array([3.0, 9.0, 1.0, 7.0, 5.0]), k=2)
    assert best == [1, 3] and worst == [2, 0]


@pytest.fixture
def run(tmp_path: Path) -> tuple[Path, Path]:
    data = tmp_path / "data"
    gts, keys = [], []
    for c in range(1, 4):
        g = derive_h3wb_centers(write_clip(data, f"{c:05d}", seed=c))
        gts.append(g)
        keys += [f"{c:05d}/{f:03d}" for f in range(1, 21)]
    gt = np.concatenate(gts)
    rng = np.random.default_rng(0)
    views = gt[:, None] + rng.normal(0, 1.0, (len(gt), 12, 17, 2))
    views[rng.random(len(gt)) < 0.3, 0] += 6.0  # a original erra em parte dos recortes
    views = np.concatenate([views, rng.uniform(0.3, 0.9, (len(gt), 12, 17, 1))], -1)
    sd = tmp_path / "run" / "seed_1"
    (sd / "L50" / "A").mkdir(parents=True)
    np.savez(sd / "L50" / "A" / "views_pool.npz", views=views, key=np.array(keys))
    (sd / "F").mkdir()
    np.savez(sd / "F" / "views_test.npz", views=views[:20], gt=gt[:20], key=np.array(keys[:20]),
             has_gt=True)
    clusters = tmp_path / "clusters.json"
    clusters.write_text(json.dumps({"k": 2, "medoid_keys": [keys[3], keys[11]],
                                    "sizes": [12, 8],
                                    "pck_by_cluster": {"F": [0.7, 0.55]}}))
    return tmp_path, clusters


def test_end_to_end_writes_the_four_figures(run) -> None:
    root, clusters = run
    mod = _load()
    out = root / "figs"
    mod.main(["--run-dir", str(root / "run"), "--data-dir", str(root / "data"),
              "--clusters", str(clusters), "--out-dir", str(out)])
    for name in ("fig_moda", "fig_selecao", "fig_forma", "fig_grupos"):
        assert (out / f"{name}.png").stat().st_size > 5_000, name
    chosen = json.loads((out / "figuras.json").read_text())
    assert chosen["fig_moda"]["ganho"]["diff_px"] > 0 > chosen["fig_moda"]["perda"]["diff_px"]
    assert len(chosen["fig_selecao"]) == 4 and len(chosen["fig_forma"]["worst"]) == 4


def test_missing_image_is_a_clear_error(run) -> None:
    root, _ = run
    (root / "data" / "train" / "00001" / "img" / "001.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="00001/001"):
        _load()._image(root / "data", "00001/001")


def test_group_poses_recompute_the_derived_joints() -> None:
    """No npz as 4 derivadas vêm cruas do modelo; a figura usa as da fórmula."""
    mod = _load()
    views = np.random.default_rng(0).uniform(0, 100, (3, 12, 17, 3))
    views[:, 0, [0, 7, 8, 9], :2] = 999.0  # derivadas cruas, fora do lugar
    pose = mod.group_poses({"views": views})
    np.testing.assert_allclose(pose, derive_h3wb_centers(views[:, 0, :, :2]))
    assert pose[:, [0, 7, 8, 9]].max() < 100
