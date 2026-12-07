from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from football_orient_pose.pseudolabels.selection import select_density
from football_orient_pose.utils.keypoint_mapping import H3WB_PREDICTED_IDS, derive_h3wb_centers

ROOT = Path(__file__).parents[2]

# um corpo de pé, em px, nas 13 articulações previstas (as 4 derivadas vêm da fórmula)
TEMPLATE = {1: (45, 50), 2: (44, 70), 3: (44, 90), 4: (55, 50), 5: (56, 70), 6: (56, 90),
            10: (50, 12), 11: (60, 25), 12: (65, 38), 13: (67, 50), 14: (40, 25),
            15: (35, 38), 16: (33, 50)}


def _load():
    sys.path.insert(0, str(ROOT / "scripts/pseudolabels"))
    spec = importlib.util.spec_from_file_location(
        "analyze_unsupervised_under_test", ROOT / "scripts/pseudolabels/analyze_unsupervised.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bodies(n: int, rng) -> np.ndarray:
    """``n`` corpos plausíveis: o molde com ruído, escala e posição variando, (n, 17, 2)."""
    base = np.zeros((17, 2))
    for j, xy in TEMPLATE.items():
        base[j] = xy
    scale = rng.uniform(0.8, 1.2, (n, 1, 1))
    shift = rng.uniform(-10, 10, (n, 1, 2))
    pose = base[None] * scale + shift + rng.normal(0, 1.0, (n, 17, 2))
    return derive_h3wb_centers(pose)


def _pool(n: int = 300, bad_share: float = 0.2, seed: int = 0):
    """Gabarito, 12 vistas e quais quadros são ruins.

    Nos quadros ruins, as 12 predições põem 5 articulações longe do lugar (todas no mesmo lugar
    errado), com confiança baixa: a pose fica implausível e o PCK do quadro cai.
    """
    rng = np.random.default_rng(seed)
    gt = _bodies(n, rng)
    bad = rng.random(n) < bad_share
    pred = gt.copy()
    for i in np.flatnonzero(bad):
        joints = rng.choice(H3WB_PREDICTED_IDS, 8, replace=False)
        pred[i, joints] += rng.normal(0, 25, (8, 2))
    pred = derive_h3wb_centers(pred)
    views = pred[:, None] + rng.normal(0, 0.8, (n, 12, 17, 2))
    conf = np.where(bad, 0.4, 0.8)[:, None, None, None] + rng.normal(0, 0.05, (n, 12, 17, 1))
    return gt, np.concatenate([views, conf], -1), bad


def test_frame_pck_counts_all_17_and_skips_zero_ruler() -> None:
    mod = _load()
    gt, _, _ = _pool(4)
    pred = gt.copy()
    pred[1, [2, 3, 5, 6]] += 100.0  # 4 das 17 erradas
    gt[3, [1, 4, 11, 14]] = gt[3, 1]  # ombros e quadris no mesmo ponto: régua zero
    pck = mod.frame_pck(pred, gt)
    assert pck[0] == 1.0 and pck[1] == pytest.approx(13 / 17) and np.isnan(pck[3])


def test_drop_worst_removes_the_lowest_signal() -> None:
    mod = _load()
    pck = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    assert mod.drop_worst(np.arange(10.0), pck) == 1.0  # o pior sinal é o quadro ruim
    assert mod.drop_worst(-np.arange(10.0), pck) == pytest.approx(8 / 9)
    assert mod.drop_worst(np.arange(10.0), pck, drop=0.0) == pytest.approx(0.9)


def test_frame_analysis_auroc_spearman_and_oracle() -> None:
    mod = _load()
    pck = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9, 1.0, 0.8, 0.5, 0.95, np.nan])  # 0,5 é bom
    fa = mod.frame_analysis({"good": np.nan_to_num(pck), "bad": -np.nan_to_num(pck)}, pck)
    assert fa["n_frames"] == 10 and fa["good_fraction"] == pytest.approx(0.7)
    assert fa["pck_all"] == pytest.approx(np.nanmean(pck))
    s = fa["signals"]
    assert s["good"]["auroc"] == 1.0 and s["bad"]["auroc"] == 0.0
    assert s["good"]["spearman"] == pytest.approx(1.0) and s["bad"]["spearman"] < 0
    assert s["oracle"]["pck_after_drop"] == s["good"]["pck_after_drop"]
    assert s["oracle"]["pck_after_drop"] == pytest.approx(np.mean(sorted(pck[:10])[1:]))


def test_shape_signals_flag_implausible_frames() -> None:
    mod = _load()
    gt, views, bad = _pool()
    for label in ("view0", "mode"):
        pose, spread = mod.label_and_spread(views, label)
        sig = mod.frame_signals(views, pose, spread, seed=0, shape_ks=(1, 2))
        fa = mod.frame_analysis(sig, mod.frame_pck(pose, gt))
        for name in ("shape_gmm", "shape_pca", "confidence"):
            assert fa["signals"][name]["auroc"] > 0.85, (label, name)
            assert fa["signals"][name]["pck_after_drop"] > fa["pck_all"]
        # as 12 vistas concordam mesmo nos ruins: a dispersão não separa
        assert abs(fa["signals"]["dispersion"]["auroc"] - 0.5) < 0.15


def test_bic_matches_the_rule_and_finds_two_groups() -> None:
    mod = _load()
    _, views, _ = _pool(n=400)
    rng = np.random.default_rng(3)
    # metade das predições espalhadas e com confiança baixa: dois grupos nítidos
    spread_out = rng.random(len(views)) < 0.5
    views[spread_out, 1:, :, :2] += rng.normal(0, 6, (spread_out.sum(), 11, 17, 2))
    views[spread_out, :, :, 2] -= 0.3
    bic = mod.bic_per_joint(views, seed=0)
    rule = select_density(views, seed=0).stats["bic_best_k"]
    assert {j: v["best_k"] for j, v in bic.items()} == rule
    assert sum(v["best_k"] >= 2 for v in bic.values()) >= 10
    assert all(set(v["bic"]) == {"1", "2", "3"} for v in bic.values())
    assert all(v["bic"]["2"] < v["bic"]["1"] for v in bic.values())


def test_end_to_end(tmp_path: Path) -> None:
    mod = _load()
    gt, views, _ = _pool(n=60)
    keys = [f"{c:05d}/{f:03d}" for c in (1, 2, 3) for f in range(1, 21)]
    for k, g in zip(keys, gt):
        clip, frame = k.split("/")
        d = tmp_path / "data" / "train" / clip / "posture"
        d.mkdir(parents=True, exist_ok=True)
        kp = {str(j): {"x": float(x), "y": float(y)} for j, (x, y) in enumerate(g)}
        (d / f"{frame}.json").write_text(json.dumps({"keypoint_2d": kp}))
    for budget in (50, 150):
        d = tmp_path / "run" / "seed_1" / f"L{budget}" / "A"
        d.mkdir(parents=True)
        np.savez(d / "views_pool.npz", views=views, key=np.array(keys))
    out = tmp_path / "out"
    mod.main(["--run-dir", str(tmp_path / "run"), "--data-dir", str(tmp_path / "data"),
              "--out-dir", str(out)])
    j = json.loads((out / "frame.json").read_text())
    assert set(j) == {"50", "150"} and set(j["50"]["1"]["frame"]) == {"view0", "mode"}
    frame_md, bic_md = (out / "frame.md").read_text(), (out / "bic.md").read_text()
    assert "| oracle |" in frame_md and "rótulo mode" in frame_md
    assert "| Left Knee |" in bic_md and "k escolhido pelo BIC" in bic_md
    pos_md = (out / "posicao.md").read_text()
    assert all(f"| {n} |" in pos_md for n in ("original", "média", "mediana", "moda"))


def test_dispersion_flags_frames_where_the_views_disagree() -> None:
    mod = _load()
    gt, views, _ = _pool()
    rng = np.random.default_rng(5)
    shaky = rng.random(len(views)) < 0.3  # as 12 vistas discordam, cada uma num lugar
    views[shaky, :, :, :2] += rng.normal(0, 15, (shaky.sum(), 12, 17, 2))
    views[:, :, :, 2] = 0.8  # a confiança não ajuda: só a dispersão vê
    pose, spread = mod.label_and_spread(views, "mode")
    sig = mod.frame_signals(views, pose, spread, seed=0, shape_ks=(1,))
    fa = mod.frame_analysis(sig, mod.frame_pck(pose, gt))
    # os quadros ruins do _pool (vistas concordando no lugar errado) seguem lá, com dispersão
    # baixa: por isso não chega perto de 1; com o sinal invertido, cai para perto de 0,2
    assert fa["signals"]["dispersion"]["auroc"] > 0.75


def test_bic_values_match_an_independent_fit() -> None:
    """O BIC vem das variáveis da regra: dispersão em torno da moda, confiança, piso no p5."""
    from sklearn.mixture import GaussianMixture

    from football_orient_pose.pseudolabels.density import dispersion, pose_mode

    mod = _load()
    _, views, _ = _pool(n=200, seed=4)
    bic = mod.bic_per_joint(views, seed=0)
    conf = views[:, 0, :, 2]
    spread = dispersion(views, pose_mode(views)).astype(np.float64)
    for j in (2, 13):
        ok = conf[:, j] >= np.percentile(conf[:, j], 5)
        z = np.stack([-np.log(spread[ok, j] + 1e-2), conf[ok, j]], axis=1)
        z = (z - z.mean(0)) / (z.std(0) + 1e-9)
        assert bic[str(j)]["n"] == ok.sum() < len(views)
        for k in (1, 2, 3):
            gm = GaussianMixture(k, covariance_type="full", n_init=3, random_state=0).fit(z)
            assert bic[str(j)]["bic"][str(k)] == pytest.approx(gm.bic(z))


def test_label_comparison_mode_resists_isolated_predictions() -> None:
    """Dez vistas certas e duas longe, em 30% dos quadros: a média é puxada; mediana e moda não."""
    mod = _load()
    rng = np.random.default_rng(6)
    gt = _bodies(50, rng)
    views = gt[:, None] + rng.normal(0, 0.3, (50, 12, 17, 2))
    hit = np.arange(50) < 15  # 30% dos quadros
    views[np.ix_(hit, [0, 7])] += 30.0  # inclusive a original
    views = np.concatenate([views, np.full((50, 12, 17, 1), 0.8)], -1)
    poses = mod.label_poses(views)
    np.testing.assert_allclose(poses["mean"][:, H3WB_PREDICTED_IDS],
                               views[:, :, H3WB_PREDICTED_IDS, :2].mean(1))
    np.testing.assert_allclose(poses["median"][:, H3WB_PREDICTED_IDS],
                               np.median(views[:, :, H3WB_PREDICTED_IDS, :2], axis=1))
    np.testing.assert_allclose(poses["view0"][:, H3WB_PREDICTED_IDS],
                               views[:, 0, H3WB_PREDICTED_IDS, :2])
    c = mod.label_comparison(views, gt)
    assert c["mode"]["pck_02"] == 1.0 and c["median"]["pck_02"] == 1.0
    assert c["view0"]["pck_02"] == pytest.approx(0.7)
    # a média erra ~7 px em 30% dos quadros: o erro médio sobe, o mediano não
    assert c["mean"]["error_px_mean"] == pytest.approx(0.3 * np.hypot(5.0, 5.0), abs=0.2)
    assert c["mean"]["error_px_median"] < 1.0 < c["mean"]["error_px_mean"]
    # o erro olha só as 13 previstas: mexer nas derivadas do gabarito não o muda
    moved = gt.copy()
    moved[:, [0, 7, 8, 9]] += 50.0
    errs = {k: v["error_px_mean"] for k, v in mod.label_comparison(views, moved).items()}
    assert errs == pytest.approx({k: v["error_px_mean"] for k, v in c.items()})
