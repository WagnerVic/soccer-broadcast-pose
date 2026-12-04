"""RTMPoseFinetunedEstimator com um MMPose falso: o padrão não muda e o lote bate com o predict."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from football_orient_pose.estimators.rtmpose import RTMPoseFinetunedEstimator


def _fake_pred(img: np.ndarray, bbox: np.ndarray) -> SimpleNamespace:
    """Predição que depende da imagem e da caixa, para conferir as duas."""
    x1, y1, x2, y2 = np.asarray(bbox, dtype=np.float32).reshape(-1)[:4]
    kps = np.zeros((1, 17, 2), dtype=np.float32)
    kps[0, :, 0] = float(img.mean()) + np.arange(17)
    kps[0, :, 1] = x2 - x1 + 1000 * (y2 - y1)
    scores = np.full((1, 17), (y2 - y1) / 1000, dtype=np.float32)
    return SimpleNamespace(pred_instances=SimpleNamespace(keypoints=kps, keypoint_scores=scores))


class _Cfg(dict):
    def __getattr__(self, name):
        return self[name]


class FakeModel:
    def __init__(self, test_cfg: dict) -> None:
        self.test_cfg = test_cfg
        self.cfg = _Cfg(default_scope="mmpose", test_dataloader=_Cfg(
            dataset=_Cfg(pipeline=["LoadImage", "TopdownAffine"])))
        self.dataset_meta = {"flip_indices": list(range(17)), "dataset_name": "h3wb"}
        self.batches: list[int] = []

    def eval(self) -> FakeModel:
        return self

    def test_step(self, batch: list[dict]) -> list[SimpleNamespace]:
        self.batches.append(len(batch))
        assert all(item["dataset_name"] == "h3wb" for item in batch)
        return [_fake_pred(item["img"], item["bbox"]) for item in batch]


@pytest.fixture
def fake_mmpose(monkeypatch):
    state: dict = {"test_cfg": {"flip_test": True}, "topdown_bboxes": []}

    def init_model(config, checkpoint, device="cuda"):
        state["model"] = FakeModel(state["test_cfg"])
        return state["model"]

    def inference_topdown(model, img, bboxes=None, bbox_format="xyxy"):
        assert bbox_format == "xyxy"
        state["topdown_bboxes"].append(np.asarray(bboxes))
        return [_fake_pred(img, bboxes[0])]

    apis = types.ModuleType("mmpose.apis")
    apis.init_model = init_model
    apis.inference_topdown = inference_topdown
    mmpose = types.ModuleType("mmpose")
    mmpose.apis = apis

    dataset = types.ModuleType("mmengine.dataset")
    dataset.Compose = lambda pipeline: (lambda info: dict(info))
    dataset.pseudo_collate = lambda items: list(items)
    registry = types.ModuleType("mmengine.registry")
    registry.init_default_scope = lambda scope: state.setdefault("scopes", []).append(scope)
    mmengine = types.ModuleType("mmengine")
    mmengine.dataset, mmengine.registry = dataset, registry

    for name, mod in {"mmpose": mmpose, "mmpose.apis": apis, "mmengine": mmengine,
                      "mmengine.dataset": dataset, "mmengine.registry": registry}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return state


def _images() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    sizes = [(100, 100), (134, 100), (100, 100), (120, 100), (100, 100)]
    return [rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8) for h, w in sizes]


def test_default_keeps_test_cfg_untouched(fake_mmpose) -> None:
    fake_mmpose["test_cfg"] = {"flip_test": True}
    est = RTMPoseFinetunedEstimator("ckpt/cenario_D/best_PCK.pth", "cfg.py", device="cpu")
    assert fake_mmpose["model"].test_cfg == {"flip_test": True}
    assert est.flip_test is True

    fake_mmpose["test_cfg"] = {}
    RTMPoseFinetunedEstimator("ckpt/cenario_D/best_PCK.pth", "cfg.py", device="cpu")
    assert fake_mmpose["model"].test_cfg == {}


def test_flip_test_false_turns_flip_off(fake_mmpose) -> None:
    est = RTMPoseFinetunedEstimator("c.pth", "cfg.py", device="cpu", flip_test=False)
    assert fake_mmpose["model"].test_cfg["flip_test"] is False
    assert est.flip_test is False


def test_predict_uses_full_image_box(fake_mmpose) -> None:
    est = RTMPoseFinetunedEstimator("c.pth", "cfg.py", device="cpu")
    img = _images()[1]  # 134 × 100
    out = est.predict(img)
    assert out.shape == (17, 3)
    np.testing.assert_array_equal(fake_mmpose["topdown_bboxes"][-1], [[0.0, 0.0, 100.0, 134.0]])


def test_predict_many_matches_predict_in_order(fake_mmpose) -> None:
    est = RTMPoseFinetunedEstimator("c.pth", "cfg.py", device="cpu")
    imgs = _images()
    many = est.predict_many(imgs, batch_size=2)
    single = np.stack([est.predict(img) for img in imgs])
    assert many.shape == (5, 17, 3)
    assert many.dtype == np.float32
    np.testing.assert_allclose(many, single)
    assert fake_mmpose["model"].batches == [2, 2, 1]
    assert fake_mmpose["scopes"] == ["mmpose"]


def test_predict_many_empty(fake_mmpose) -> None:
    est = RTMPoseFinetunedEstimator("c.pth", "cfg.py", device="cpu")
    assert est.predict_many([]).shape == (0, 17, 3)
