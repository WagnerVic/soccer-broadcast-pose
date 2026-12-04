from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "train_iters_under_test", ROOT / "scripts/pseudolabels/train_iters.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_three_phase_plan() -> None:
    plan = _load().phase_plan("three_phase", 7500)
    assert [p["iters"] for p in plan] == [2250, 3000, 2250]
    assert [p["frozen"] for p in plan] == [4, 2, 1]
    assert [p["optim_phase"] for p in plan] == [1, 2, 3]
    assert all(p["val_interval"] == 250 for p in plan)


def test_finetune_plan_is_one_phase_with_phase3_settings() -> None:
    (ph,) = _load().phase_plan("finetune", 250)
    assert (ph["iters"], ph["frozen"], ph["optim_phase"], ph["val_interval"]) == (250, 1, 3, 50)


def _fake_run(mod, plan, pcks):
    loads = []

    def train_fn(ph, load):
        loads.append(load)
        return f"ckpt_f{ph['phase']}"

    res = mod.run_phases(plan, "body7.pth", train_fn, lambda ckpt, ph: pcks[ph["phase"]])
    return res, loads


def test_phase3_always_runs_and_chains_checkpoints() -> None:
    mod = _load()
    res, loads = _fake_run(mod, mod.phase_plan("three_phase", 7500), {1: 0.4, 2: 0.6, 3: 0.55})
    assert loads == ["body7.pth", "ckpt_f1", "ckpt_f2"]
    assert len(res["phases"]) == 3
    assert (res["final_phase"], res["final_checkpoint"]) == (2, "ckpt_f2")


def test_phase3_wins_only_when_better_on_selection() -> None:
    mod = _load()
    res, _ = _fake_run(mod, mod.phase_plan("three_phase", 7500), {1: 0.4, 2: 0.6, 3: 0.61})
    assert (res["final_phase"], res["final_checkpoint"]) == (3, "ckpt_f3")
    res, _ = _fake_run(mod, mod.phase_plan("three_phase", 7500), {1: 0.7, 2: 0.6, 3: 0.5})
    assert res["final_phase"] == 2  # a fase 1 nunca é a final


def test_finetune_final_is_its_only_phase() -> None:
    mod = _load()
    res, loads = _fake_run(mod, mod.phase_plan("finetune", 250), {1: 0.3})
    assert loads == ["body7.pth"] and res["final_checkpoint"] == "ckpt_f1"


def test_read_curve(tmp_path: Path) -> None:
    d = tmp_path / "fase1" / "20261204_120000" / "vis_data"
    d.mkdir(parents=True)
    rows = [{"lr": 1e-3, "step": 50}, {"PCK": 0.41, "PDJ": 0.3, "step": 250},
            {"PCK": 0.47, "PDJ": 0.35, "step": 500}]
    (d / "scalars.json").write_text("\n".join(json.dumps(r) for r in rows))
    assert _load().read_curve(tmp_path / "fase1") == [[250, 0.41], [500, 0.47]]
