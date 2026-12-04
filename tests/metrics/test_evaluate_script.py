"""evaluate.py com MMPose falso: o JSON não muda com --save-predictions e o npz dá o mesmo PCK."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from football_orient_pose.evaluation import compute_pck

ROOT = Path(__file__).parents[2]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "evaluate_script_under_test", ROOT / "scripts/evaluation/evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _template() -> np.ndarray:
    return np.stack([np.linspace(20, 80, 17), np.linspace(10, 90, 17)], axis=1)


@pytest.fixture
def fake_mmpose(monkeypatch):
    seen: dict = {"bboxes": []}

    class Model:
        test_cfg = {"flip_test": True}

        def eval(self):
            return self

    def inference_topdown(model, img, bboxes=None, bbox_format="xyxy"):
        seen["bboxes"].append(np.asarray(bboxes)[0].tolist())
        offset = img.mean() / 255.0 * 12.0  # erro que depende da imagem
        kps = (_template() + offset)[None].astype(np.float32)
        return [SimpleNamespace(pred_instances=SimpleNamespace(
            keypoints=kps, keypoint_scores=np.full((1, 17), 0.5, np.float32)))]

    apis = types.ModuleType("mmpose.apis")
    apis.init_model = lambda config, checkpoint, device="cuda": Model()
    apis.inference_topdown = inference_topdown
    mmpose = types.ModuleType("mmpose")
    mmpose.apis = apis
    monkeypatch.setitem(sys.modules, "mmpose", mmpose)
    monkeypatch.setitem(sys.modules, "mmpose.apis", apis)
    return seen


@pytest.fixture
def data(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)
    clips = {"00001": (100, 100), "00002": (134, 100), "00003": (100, 100)}
    for clip, (h, w) in clips.items():
        for f in range(1, 21):
            d = tmp_path / "data/train" / clip
            (d / "img").mkdir(parents=True, exist_ok=True)
            (d / "posture").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / "img" / f"{f:03d}.jpg"),
                        np.full((h, w, 3), int(rng.integers(0, 255)), np.uint8))
            gt = _template() + rng.normal(0, 3, size=(17, 2))
            kp = {str(j): {"x": float(x), "y": float(y)} for j, (x, y) in enumerate(gt)}
            (d / "posture" / f"{f:03d}.json").write_text(json.dumps({"keypoint_2d": kp}))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"test": ["00001", "00002"], "selection": ["00003"]}))
    return tmp_path / "data", split


def _run(mod, data, out: Path, split: str, save: Path | None) -> dict:
    data_dir, split_file = data
    return mod.run_evaluation(
        checkpoint_path="runs/x/cenario_D/best_PCK.pth", config_path="configs/cenario_d.py",
        split=split, data_dir=data_dir, split_config=split_file, output_dir=out,
        device="cpu", save_predictions=save)


def test_json_is_identical_with_and_without_predictions(fake_mmpose, data, tmp_path) -> None:
    mod = _load_script()
    _run(mod, data, tmp_path / "a", "test", None)
    _run(mod, data, tmp_path / "b", "test", tmp_path / "b/preds.npz")
    name = "finetuned_cenario_D_test.json"
    assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()


def test_npz_reproduces_the_reported_pck(fake_mmpose, data, tmp_path) -> None:
    mod = _load_script()
    res = _run(mod, data, tmp_path / "out", "test", tmp_path / "preds.npz")
    z = np.load(tmp_path / "preds.npz")
    assert z["pred"].shape == (40, 17, 2) and z["scores"].shape == (40, 17)
    assert round(compute_pck(z["pred"], z["gt"], 0.2).global_score, 6) == res["pck_02"]
    assert z["clip_id"].tolist() == ["00001"] * 20 + ["00002"] * 20
    assert z["frame_idx"].tolist() == list(range(1, 21)) * 2
    assert bool(z["flip_test"]) is True
    assert 0 < res["pck_02"] < 1
    # caixa do tamanho real da imagem, inclusive a de 134 px de altura
    assert fake_mmpose["bboxes"][20] == [0.0, 0.0, 100.0, 134.0]


def test_any_split_key_is_accepted(fake_mmpose, data, tmp_path, monkeypatch) -> None:
    mod = _load_script()
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--checkpoint", "x.pth", "--split",
                                      "selection", "--save-predictions", "p.npz"])
    args = mod._parse_args()
    assert args.split == "selection" and args.save_predictions == Path("p.npz")
    res = _run(mod, data, tmp_path / "out", "selection", None)
    assert res["n_frames"] == 20
    with pytest.raises(ValueError, match=r"chaves: \['selection', 'test'\]"):
        _run(mod, data, tmp_path / "out", "train", None)
