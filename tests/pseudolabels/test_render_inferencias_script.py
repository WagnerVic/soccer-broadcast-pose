from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
from conftest import write_clip

from football_orient_pose.utils.keypoint_mapping import derive_h3wb_centers

ROOT = Path(__file__).parents[2]


def _load():
    sys.path.insert(0, str(ROOT / "scripts/pseudolabels"))
    spec = importlib.util.spec_from_file_location(
        "render_inferencias_under_test", ROOT / "scripts/pseudolabels/render_inferencias.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_frame_scores_counts_hits_and_error_on_predicted_joints() -> None:
    mod = _load()
    gt = derive_h3wb_centers(np.random.default_rng(0).uniform(10, 90, (2, 17, 2)))
    pred = gt.copy()
    pred[1, 13] += [200.0, 0.0]  # uma articulação prevista muito longe
    hits, pck, err = mod.frame_scores(pred, gt)
    assert hits[0].min() == 1 and hits[1, 13] == 0
    assert pck[0] == 1.0 and pck[1] < 1.0
    assert err[0] == 0.0 and np.isclose(err[1], 200.0 / 13)


def test_game_folder_reads_info_ini(tmp_path: Path) -> None:
    mod = _load()
    (tmp_path / "train" / "00009").mkdir(parents=True)
    (tmp_path / "train" / "00009" / "info.ini").write_text(
        "[info]\nid = 00009\ngame = 2015-02-21 - 18-00 Chelsea 1 - 1 Burnley\n")
    assert mod.game_folder(tmp_path, "00009") == "2015-02-21_Chelsea_1-1_Burnley"
    assert mod.game_folder(tmp_path, "00010") == "jogo_desconhecido"


def test_end_to_end_one_folder_per_arm_and_game(tmp_path: Path) -> None:
    mod = _load()
    data = tmp_path / "data"
    gt = np.concatenate([derive_h3wb_centers(write_clip(data, f"{c:05d}", seed=c)) for c in (1, 2)])
    games = ((1, "2015-02-21 - 18-00 Chelsea 1 - 1 Burnley"), (2, "2016-01-03 - 16-30 X 0 - 3 Y"))
    for c, game in games:
        (data / "train" / f"{c:05d}" / "info.ini").write_text(f"[info]\ngame = {game}\n")
    clip_id = np.array([f"{c:05d}" for c in (1, 2) for _ in range(20)])
    frame_idx = np.array([f for _ in (1, 2) for f in range(1, 21)])
    sd = tmp_path / "run" / "seed_1"
    bad = gt.copy()
    bad[:, 13] += 60.0
    for arm, pred in (("F", gt), ("L50/A", bad)):
        (sd / arm).mkdir(parents=True)
        np.savez(sd / arm / "preds_test.npz", pred=pred, gt=gt, clip_id=clip_id,
                 frame_idx=frame_idx)
    views = np.concatenate([np.repeat(gt[:, None], 12, 1), np.full((40, 12, 17, 1), 0.8)], -1)
    views[:, 0, 13, :2] += 60.0  # a original erra; as outras 11 vistas concordam: a moda acerta
    np.savez(sd / "F" / "views_test.npz", views=views, gt=gt, clip_id=clip_id,
             frame_idx=frame_idx, has_gt=True)

    out = tmp_path / "out"
    r = mod.render(sd, data, out, scale=2)
    assert set(r["arms"]) == {"F", "L50-A", "Fm"} and r["n_crops"] == 40
    assert r["games"] == ["2015-02-21_Chelsea_1-1_Burnley", "2016-01-03_X_0-3_Y"]
    for arm in r["arms"]:
        imgs = sorted((out / arm).glob("*/*/*.jpg"))
        assert len(imgs) == 40
        assert (out / arm / "2015-02-21_Chelsea_1-1_Burnley" / "00001" / "020.jpg").exists()
        assert (out / arm / "2016-01-03_X_0-3_Y" / "00002" / "001.jpg").exists()
        assert cv2.imread(str(imgs[0])).shape[:2] == (2 * 100, 2 * 100)
    rows = list(csv.DictReader(open(out / "L50-A" / "index.csv")))
    assert len(rows) == 40 and all(float(x["pck_02"]) < 1.0 for x in rows)
    assert all((out / "L50-A" / x["imagem"]).exists() for x in rows)
    perfect = list(csv.DictReader(open(out / "F" / "index.csv")))
    assert all(float(x["pck_02"]) == 1.0 for x in perfect)
    table = list(csv.DictReader(open(out / "index.csv")))
    assert len(table) == 40 and set(table[0]) == {"recorte", "jogo", "F", "L50-A", "Fm"}
    assert all(float(x["L50-A"]) < 1.0 and float(x["Fm"]) == 1.0 for x in table)
