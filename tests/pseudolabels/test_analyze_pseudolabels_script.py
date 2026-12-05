from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from football_orient_pose.pseudolabels import quality as Q
from football_orient_pose.pseudolabels.density import pose_mode
from football_orient_pose.utils.keypoint_mapping import H3WB_PREDICTED_IDS

ROOT = Path(__file__).parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "analyze_pseudolabels_under_test", ROOT / "scripts/pseudolabels/analyze_pseudolabels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _views(gt: np.ndarray, seed: int, biased_mode: bool) -> np.ndarray:
    """12 predições; com ``biased_mode`` as vistas 1–11 erram juntas e só a vista 0 acerta."""
    rng = np.random.default_rng(seed)
    n = len(gt)
    views = gt[:, None] + rng.normal(0, 0.5, (n, 12, 17, 2))
    bad = rng.random((n, 17)) < 0.3
    views += np.where(bad[:, None, :, None], rng.normal(0, 12, views.shape), 0.0)
    if biased_mode:
        views[:, 1:] += 9.0
    else:
        views[:, 0][rng.random((n, 17)) < 0.3] += 15.0
    conf = np.where(bad, 0.3, 0.8)[:, None, :, None].repeat(12, axis=1)
    return np.concatenate([views, conf], -1)


def test_gate_flips_when_the_proposed_rule_is_worse() -> None:
    mod = _load()

    def run(p_fixed, p_dens, n_fixed, n_dens):
        key = "width@0.2"
        return {"fixed_ratio": {f"precision {key}": p_fixed, f"n_correct {key}": n_fixed},
                "density": {f"precision {key}": p_dens, f"n_correct {key}": n_dens}}

    good = {50: [run(0.8, 0.9, 100, 110)] * 3, 150: [run(0.8, 0.85, 90, 95)] * 3}
    assert mod.gate(good)["passes"]
    worse_precision = {**good, 150: [run(0.8, 0.79, 90, 95)] * 3}
    v = mod.gate(worse_precision)
    assert not v["passes"] and v["per_budget"]["50"]["passes"]
    fewer_hits = {**good, 50: [run(0.8, 0.9, 100, 99)] * 3}
    assert not mod.gate(fewer_hits)["passes"]


def _gt(dsp_root: Path) -> tuple[list[str], np.ndarray]:
    from football_orient_pose.utils.data_io import load_keypoints_2d

    keys = [f"{c}/{f:03d}" for c in ("00001", "00003") for f in range(1, 21)]
    gt = np.array([load_keypoints_2d(dsp_root / "train" / k.split("/")[0] / "posture" /
                                     f"{k.split('/')[1]}.json") for k in keys])
    return keys, gt


def test_end_to_end_report(tmp_path: Path, dsp_root: Path) -> None:
    mod = _load()
    keys, gt = _gt(dsp_root)
    np.testing.assert_allclose(mod.load_hidden_gt(keys, dsp_root), gt)

    results = {}
    for budget, biased in ((50, False), (150, True)):
        for seed in (1, 2):
            r = mod.analyze_one(_views(gt, seed, biased), gt, seed, shape_ks=(1, 2))
            results.setdefault(budget, []).append(r)
    assert len(results[50][0]["grid"]) == 12
    verdict = mod.gate(results)
    # moda correta e vista 0 com erros → passa; moda enviesada e vista 0 certa → não passa
    assert verdict["per_budget"]["50"]["passes"]
    assert not verdict["per_budget"]["150"]["passes"]
    paths = mod.write_report(results, verdict, tmp_path / "out")
    assert json.loads(paths[0].read_text())["gate"]["passes"] is False
    assert "| L | precisão fixa" in paths[3].read_text()
    auroc = results[50][0]["auroc"]["mode"]
    assert set(auroc) == {"stability_view0", "dispersion_mode", "confidence", "pca_residual",
                          "gmm_residual"}
    assert np.nanmean([auroc["confidence"][j] for j in auroc["confidence"]]) > 0.7


def test_weight_is_compared_with_the_accuracy_of_the_eligible(dsp_root: Path) -> None:
    mod = _load()
    _, gt = _gt(dsp_root)
    views = _views(gt, 1, biased_mode=False)
    rng = np.random.default_rng(9)
    views[..., 2] = rng.uniform(0.3, 0.9, (len(gt), 1, 17))
    low = views[:, 0, :, 2] < np.percentile(views[:, 0, :, 2], 5, axis=0)
    views[:, :, :, :2] += np.where(low[:, None, :, None], 40.0, 0.0)  # abaixo do piso: erram
    r = mod.analyze_one(views, gt, 1, shape_ks=(1,))
    hits = Q.hits_by_criterion(pose_mode(views), gt)[mod.MAIN]
    for j in H3WB_PREDICTED_IDS:
        acc = r["weight_vs_accuracy"]["per_joint"][str(j)]["accuracy"]
        assert acc == pytest.approx(hits[~low[:, j], j].mean())
    j = H3WB_PREDICTED_IDS[0]
    assert hits[~low[:, j], j].mean() > hits[:, j].mean()


def test_extra_seeds_only_at_the_smaller_budget() -> None:
    mod = _load()
    pairs = mod.seed_budget_pairs([1, 2], [150, 50], [6, 7])
    assert pairs == [(150, 1), (150, 2), (50, 1), (50, 2), (50, 6), (50, 7)]
    assert mod.seed_budget_pairs([1], [50, 150], []) == [(50, 1), (150, 1)]
