"""Gap treino − teste por braço: arquivos certos de cada braço e a mesma régua do evaluate.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from football_orient_pose.evaluation import compute_pck
from football_orient_pose.pseudolabels.manifest import write_manifest
from football_orient_pose.utils.keypoint_mapping import derive_h3wb_centers

ROOT = Path(__file__).parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "train_gap_under_test", ROOT / "scripts/pseudolabels/train_gap.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load()


def _pose(rng: np.random.Generator) -> np.ndarray:
    kp = rng.uniform(20, 80, size=(17, 2)).astype(np.float32)
    return derive_h3wb_centers(kp[None])[0]


def _campaign(tmp_path: Path, n: int = 6):
    """Uma rodada mínima: manifestos com gabarito e npz de teste por braço."""
    rng = np.random.default_rng(0)
    run = tmp_path / "run"
    gts = {}
    for name in ("seed_1/labels_L50.json", "seed_1/labels_L150.json", "train_full.json"):
        gt = np.stack([_pose(rng) for _ in range(n)])
        items = [{"key": f"{name}/{i}", "clip_id": "c", "frame_idx": i,
                  "img_path": f"{name}#{i}", "width": 100, "height": 100,
                  "keypoints": gt[i].tolist(), "visible": [1] * 17} for i in range(n)]
        write_manifest(run / "manifests" / name, items)
        for i, it in enumerate(items):
            gts[it["img_path"]] = gt[i]
    for spec in G.arm_specs(run, 1, [50, 150]):
        Path(spec["test"]).parent.mkdir(parents=True, exist_ok=True)
        gt = np.stack([_pose(rng) for _ in range(n)])
        pred = gt + rng.normal(0, 6, gt.shape).astype(np.float32)  # acerta uns, erra outros
        np.savez(spec["test"], pred=pred, gt=gt)
    return run, gts


def test_cada_braco_usa_os_rotulos_que_viu(tmp_path):
    run = tmp_path / "r"
    specs = {s["arm"]: s for s in G.arm_specs(run, 1, [50, 150])}
    assert set(specs) == {"A-L50", "B-L50", "C-L50", "A-L150", "B-L150", "C-L150",
                          "F", "F2x", "Fp"}
    lab50 = run / "manifests/seed_1/labels_L50.json"
    assert specs["A-L50"]["train"] == specs["B-L50"]["train"] == specs["C-L50"]["train"] == lab50
    assert specs["F"]["train"] == specs["Fp"]["train"] == run / "manifests/train_full.json"
    # B e C: o modelo final é o do ajuste nos rótulos, não o dos pseudo-rótulos
    assert specs["C-L150"]["ckpt"] == run / "seed_1/L150/C/finetune/best_PCK.pth"
    assert specs["Fp"]["ckpt"] == run / "seed_1/Fp/labels/best_PCK.pth"
    assert specs["F2x"]["test"] == run / "seed_1/F2x/preds_test.npz"


def test_gap_e_treino_menos_teste(tmp_path):
    run, gts = _campaign(tmp_path)

    def half_off(ckpt, paths):  # erra metade dos recortes por muito
        pred = np.stack([gts[p] for p in paths])
        pred[: len(paths) // 2] += 500
        return pred

    spec = next(s for s in G.arm_specs(run, 1, [50, 150]) if s["arm"] == "A-L50")
    row = G.gap_row(spec, half_off)
    assert row["n_train"] == 6
    z = np.load(spec["test"])
    want_test = compute_pck(z["pred"], z["gt"], threshold=0.2).global_score
    assert 0 < want_test < 1
    assert want_test != compute_pck(z["pred"], z["gt"], threshold=0.1).global_score
    assert row["pck_test"] == pytest.approx(want_test)
    assert row["pck_train"] == pytest.approx(0.5)
    assert row["gap_pp"] == pytest.approx(100 * (0.5 - want_test))


def test_centros_derivados_saem_das_predicoes(tmp_path):
    # o modelo não aprende os 4 centros: lixo neles não pode contar, igual ao evaluate.py
    run, gts = _campaign(tmp_path)

    def junk_centers(ckpt, paths):
        pred = np.stack([gts[p] for p in paths])
        pred[:, [0, 7, 8, 9]] = -999
        return pred

    spec = next(s for s in G.arm_specs(run, 1, [50, 150]) if s["arm"] == "F")
    assert G.gap_row(spec, junk_centers)["pck_train"] == pytest.approx(1.0)


def test_pck_igual_ao_do_evaluate():
    rng = np.random.default_rng(3)
    gt = np.stack([_pose(rng) for _ in range(20)])
    pred = gt + rng.normal(0, 4, gt.shape).astype(np.float32)
    want = compute_pck(derive_h3wb_centers(pred), gt, threshold=0.2).global_score
    assert G.pck(pred, gt) == pytest.approx(want)


def test_tabela_gravada(tmp_path):
    rows = [{"arm": "F", "n_train": 3000, "pck_train": 0.70, "pck_test": 0.67, "gap_pp": 3.0}]
    md = G.write(rows, tmp_path).read_text()
    assert "| F | 3000 | 70.00 | 67.00 | +3.00 |" in md
