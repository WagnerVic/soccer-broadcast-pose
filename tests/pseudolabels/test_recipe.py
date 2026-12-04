from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from football_orient_pose.pseudolabels import recipe as R

ROOT = Path(__file__).parents[2]


def _dfull() -> dict:
    ns = runpy.run_path(str(ROOT / "configs/cenario_d.py"))
    return {k: v for k, v in ns.items() if not k.startswith("__")}


def _leaves(d, prefix=""):
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out.update(_leaves(v, f"{prefix}.{k}" if prefix else k))
        return out
    return {prefix: d}


def _overrides(cfg: dict, **kw) -> dict:
    args = dict(iters=2250, frozen_stages=4, load_from="ckpt.pth", work_dir="w",
                train_manifest="labels.json", selection_manifest="selection.json",
                train_pipeline=cfg["train_pipeline"], val_pipeline=cfg["val_pipeline"],
                optim_wrapper={"type": "OptimWrapper"})
    return R.phase_overrides(**{**args, **kw})


def test_phase_iters_split_30_40_30() -> None:
    assert R.phase_iters(7500) == (2250, 3000, 2250)
    assert R.phase_iters(15000) == (4500, 6000, 4500)
    assert sum(R.phase_iters(101)) == 101


def test_warmup_converts_the_paper_formula() -> None:
    # artigo: max(1, min(5, round(0,1·E))) épocas; 45/60/45 épocas → 4/5/4 → 200/250/200 it
    assert [R.warmup_iters(n) for n in R.phase_iters(7500)] == [200, 250, 200]
    assert R.warmup_iters(250) == 50


def test_scheduler_is_per_iteration_and_ends_at_the_phase() -> None:
    sch = R.scheduler(3000)
    assert [s["type"] for s in sch] == ["LinearLR", "CosineAnnealingLR"]
    assert all(s["by_epoch"] is False for s in sch)
    assert sch[0]["end"] == sch[1]["begin"] == 250 and sch[1]["end"] == 3000
    assert [s["type"] for s in R.scheduler(50)] == ["LinearLR"]


def test_overrides_touch_only_the_expected_keys() -> None:
    cfg = _dfull()
    ov = _overrides(cfg)
    assert set(ov) == R.OVERRIDE_KEYS
    new = R.apply_overrides(cfg, ov)
    before, after = _leaves(cfg), _leaves(new)
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}

    def covered(key: str) -> bool:
        return any(key == a or key.startswith(a + ".") for a in R.OVERRIDE_KEYS)

    assert changed and all(covered(k) for k in changed)
    assert new["model"]["head"] == cfg["model"]["head"]
    assert new["codec"] == cfg["codec"] and new["val_evaluator"] == cfg["val_evaluator"]
    assert cfg["train_cfg"]["type"] == "EpochBasedTrainLoop"  # o original não foi alterado


def test_overrides_use_iterations_infinite_sampler_and_best_on_selection() -> None:
    cfg = _dfull()
    ov = _overrides(cfg, iters=100, val_interval=250)
    assert ov["train_cfg"] == dict(type="IterBasedTrainLoop", max_iters=100, val_interval=100)
    assert ov["train_dataloader.sampler"]["type"] == "InfiniteSampler"
    hook = ov["default_hooks.checkpoint"]
    assert (hook["by_epoch"], hook["interval"], hook["save_best"], hook["save_last"]) == (
        False, -1, "PCK", False)
    assert ov["log_processor"]["by_epoch"] is False
    tr, va = ov["train_dataloader.dataset"], ov["val_dataloader.dataset"]
    assert tr["type"] == va["type"] == "ManifestPoseDataset"
    assert tr["ann_file"] == "labels.json" and va["ann_file"] == "selection.json"
    assert tr["pipeline"] is cfg["train_pipeline"] and va["test_mode"] is True
    assert ov["test_dataloader"]["dataset"] == va
    assert ov["train_dataloader.batch_size"] == 64


@pytest.mark.parametrize(("p2", "p3", "want"), [(0.60, 0.61, 3), (0.60, 0.60, 2), (0.6, 0.5, 2)])
def test_choose_final(p2: float, p3: float, want: int) -> None:
    assert R.choose_final(p2, p3) == want
