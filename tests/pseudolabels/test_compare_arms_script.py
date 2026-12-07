from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

from football_orient_pose.pseudolabels.stats import bootstrap_statistic, holm
from football_orient_pose.utils.keypoint_mapping import derive_h3wb_centers

ROOT = Path(__file__).parents[2]
SEEDS = (1, 2, 3, 4, 5)
N_CLIPS, N_FRAMES = 6, 5
# PCK@0,2 aproximado de cada braço; cada semente soma um efeito comum a todos os braços
QUALITY = {"L50/A": 0.50, "L50/B": 0.58, "L50/C": 0.63, "L150/A": 0.60, "L150/B": 0.64,
           "L150/C": 0.66, "F": 0.78, "F2x": 0.80, "Fp": 0.81}
SEED_EFFECT = {1: -0.06, 2: 0.05, 3: -0.02, 4: 0.07, 5: -0.04}


def _load():
    spec = importlib.util.spec_from_file_location(
        "compare_arms_under_test", ROOT / "scripts/pseudolabels/compare_arms.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # a dataclass do script procura o módulo aqui
    spec.loader.exec_module(mod)
    return mod


def _gt() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    n = N_CLIPS * N_FRAMES
    gt = derive_h3wb_centers(rng.uniform(0, 100, (n, 17, 2)))  # derivadas coerentes, como no 3DSP
    clip_id = np.repeat([f"{c:05d}" for c in range(1, N_CLIPS + 1)], N_FRAMES)
    frame_idx = np.tile(np.arange(1, N_FRAMES + 1), N_CLIPS)
    return gt, clip_id, frame_idx


def _pred(gt: np.ndarray, quality: float, rng) -> np.ndarray:
    miss = rng.random(gt.shape[:2]) > quality
    return gt + rng.normal(0, 0.3, gt.shape) + np.where(miss[..., None], 300.0, 0.0)


def _make_run(root: Path) -> Path:
    gt, clip_id, frame_idx = _gt()
    run = root / "run"
    for s in SEEDS:
        for rel, q in QUALITY.items():
            rng = np.random.default_rng(zlib.crc32(f"{rel}/{s}".encode()))
            d = run / f"seed_{s}" / rel
            d.mkdir(parents=True)
            np.savez(d / "preds_test.npz", pred=_pred(gt, q + SEED_EFFECT[s], rng), gt=gt,
                     clip_id=clip_id, frame_idx=frame_idx, flip_test=True, checkpoint="x")
        # vistas do F: quase todas certas, então a moda acerta mais que a referência
        rng = np.random.default_rng(100 + s)
        views = gt[:, None] + rng.normal(0, 0.3, (len(gt), 12, 17, 2))
        views[:, :3] += np.where(rng.random((len(gt), 3, 17, 1)) < 0.5, 300.0, 0.0)
        views = np.concatenate([views, np.ones((len(gt), 12, 17, 1))], -1)
        np.savez(run / f"seed_{s}" / "F" / "views_test.npz", views=views, gt=gt,
                 clip_id=clip_id, frame_idx=frame_idx, has_gt=True)
    return run


def _fm_json(path: Path, p: float = 0.012) -> Path:
    path.write_text(json.dumps({"pair_by": "model",
                                "paired_t": {"mean_diff": 0.004, "t": 3.1, "p": p, "n": 10},
                                "bootstrap": {"mean_diff": 0.004, "low": 0.001, "high": 0.007,
                                              "n_clips": 40}}))
    return path


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> Path:
    return _make_run(tmp_path_factory.mktemp("arms"))


def _pcks(arms, name):
    return np.array([arms[name][s].summary["pck_02"] for s in SEEDS])


def test_eight_comparisons_paired_by_seed_with_holm_over_all(run, tmp_path) -> None:
    mod = _load()
    arms = mod.load_all(run, list(SEEDS), [50, 150])
    rows = mod.build_comparisons(arms, _fm_json(tmp_path / "fm.json"))
    assert [r["id"] for r in rows] == ["B-A-L50", "B-A-L150", "C-B-L50", "C-B-L150",
                                       "frac-C-L50-L150", "Fm-F-DFULL", "Fm-F", "Fp-F"]
    assert all(r["status"] == "ok" for r in rows)
    assert [r["p_holm"] for r in rows] == pytest.approx(holm([r["p"] for r in rows]))

    b, a = _pcks(arms, "B-L50"), _pcks(arms, "A-L50")
    ba = rows[0]
    assert ba["p"] == pytest.approx(sps.ttest_rel(b, a).pvalue)
    assert ba["mean_diff"] == pytest.approx((b - a).mean())
    assert ba["ci_low"] < ba["mean_diff"] < ba["ci_high"] and ba["n"] == 5
    assert rows[5]["p"] == 0.012 and rows[5]["pairing"] == "modelo"
    pairs = {0: ("B-L50", "A-L50"), 1: ("B-L150", "A-L150"), 2: ("C-L50", "B-L50"),
             3: ("C-L150", "B-L150"), 6: ("Fm", "F"), 7: ("Fp", "F")}
    for i, (x, y) in pairs.items():
        assert rows[i]["mean_diff"] == pytest.approx((_pcks(arms, x) - _pcks(arms, y)).mean())
    assert rows[7]["comparison"] == "Fp contra F"


def test_fraction_comparison_is_per_seed(run) -> None:
    mod = _load()
    arms = mod.load_all(run, list(SEEDS), [50, 150])
    f = _pcks(arms, "F")
    fr50 = (_pcks(arms, "C-L50") - _pcks(arms, "A-L50")) / (f - _pcks(arms, "A-L50"))
    fr150 = (_pcks(arms, "C-L150") - _pcks(arms, "A-L150")) / (f - _pcks(arms, "A-L150"))
    fr = mod.build_comparisons(arms, None)[4]
    assert fr["unit"] == "fração"
    assert fr["mean_diff"] == pytest.approx((fr50 - fr150).mean())
    assert fr["p"] == pytest.approx(sps.ttest_rel(fr50, fr150).pvalue)
    assert fr["ci_low"] < fr["mean_diff"] < fr["ci_high"] and fr["status"] == "ok"
    # o IC usa o mesmo estimador do Δ: a fração de cada semente, depois a média das sementes
    clips = [arms[k][s].per_clip for s in SEEDS
             for k in ("C-L50", "A-L50", "C-L150", "A-L150", "F")]

    def per_seed(*m):
        return np.mean([(m[i] - m[i + 1]) / (m[i + 4] - m[i + 1])
                        - (m[i + 2] - m[i + 3]) / (m[i + 4] - m[i + 3])
                        for i in range(0, len(m), 5)], axis=0)

    ci = bootstrap_statistic(clips, per_seed)
    assert (fr["ci_low"], fr["ci_high"]) == pytest.approx((ci.low, ci.high))
    assert ci.mean_diff == pytest.approx(fr["mean_diff"])  # clipes do mesmo tamanho


def _shifted(run: "ArmRun", delta: float):  # noqa: F821
    return type(run)({**run.summary, "pck_02": run.summary["pck_02"] + delta}, run.clips,
                     run.per_clip + delta)


def _gap_status(mod, run, budget: int, gap: float) -> str:
    """Status da fração com F − A = ``gap`` na semente 4 de um L; as outras ficam como estão."""
    arms = mod.load_all(run, list(SEEDS), [50, 150])
    arms[f"A-L{budget}"][4] = _shifted(arms["F"][4], -gap)
    return mod.build_comparisons(arms, None)[4]["status"]


def test_fraction_with_a_almost_at_f_is_flagged_unstable(run, tmp_path) -> None:
    mod = _load()
    arms = mod.load_all(run, list(SEEDS), [50, 150])
    arms["A-L50"][4] = _shifted(arms["F"][4], -0.005)  # F − A = 0,5 pp na semente 4
    rows = mod.build_comparisons(arms, None)
    fr = rows[4]
    assert fr["status"] == "instável" and fr["p"] is not None and fr["p_holm"] is not None
    assert fr["ci_low"] <= fr["mean_diff"] <= fr["ci_high"]
    frac = mod.fraction_table(arms, [50, 150])
    paths = mod.write_outputs(rows, mod.arm_table(arms), frac, tmp_path / "out")
    md = paths[1].read_text()
    assert "frac-C-L50-L150, F − A de alguma semente ficou abaixo de 1 pp ou de 0.25" in md
    assert "faltam Fm-F-DFULL" in md and json.loads(paths[2].read_text())["provisional"]
    # a fração de cada semente fica à vista, e a 4 é a que domina
    c50 = next(r for r in frac if (r["arm"], r["budget"]) == ("C", 50))
    expected = (_pcks(arms, "C-L50") - _pcks(arms, "A-L50")) / (_pcks(arms, "F") -
                                                                 _pcks(arms, "A-L50"))
    assert list(c50["per_seed"].values()) == pytest.approx(expected)
    assert max(c50["per_seed"], key=lambda k: abs(c50["per_seed"][k])) == "4"
    assert "4: " + format(c50["per_seed"]["4"], ".2f") in md


def test_unstable_seed_is_judged_against_the_median_of_its_budget(run) -> None:
    # folgas F − A do teste: ~30 pp em L=50 e ~20 pp em L=150
    mod = _load()
    assert _gap_status(mod, run, 50, 0.02) == "instável"  # 2 pp: acima de 1 pp, mas domina
    q50 = mod.UNSTABLE_SHARE * 0.302  # mediana das 5 em L=50 com a semente 4 baixa
    assert _gap_status(mod, run, 50, 0.9 * q50) == "instável"
    assert _gap_status(mod, run, 50, 1.1 * q50) == "ok"
    # 5,5 pp em L=150 passa (¼ de ~20 pp); com a mediana dos dois L juntos, não passaria
    assert _gap_status(mod, run, 150, 0.055) == "ok"
    assert _gap_status(mod, run, 150, 0.04) == "instável"
    assert _gap_status(mod, run, 50, -0.10) == "instável"  # A acima do F
    arms = mod.load_all(run, list(SEEDS), [50, 150])
    for s in SEEDS:  # todas a 0,8 pp: o ¼ da mediana não pega, o piso de 1 pp pega
        arms["A-L150"][s] = _shifted(arms["F"][s], -0.008 - 0.0001 * s)
    assert mod.build_comparisons(arms, None)[4]["status"] == "instável"


@pytest.mark.parametrize("delta", [0.0, 0.07])  # diferenças todas 0 (t = 0/0) ou constantes (∞)
def test_zero_spread_between_seeds_is_degenerate(run, tmp_path, delta) -> None:
    mod = _load()
    arms = mod.load_all(run, list(SEEDS), [50, 150])
    arms["Fp"] = {s: _shifted(r, delta) for s, r in arms["F"].items()}
    rows = mod.build_comparisons(arms, _fm_json(tmp_path / "fm.json"))
    fp = rows[7]
    assert fp["status"] == "degenerada" and fp["mean_diff"] == pytest.approx(delta)
    assert fp["t"] is None and fp["p"] is None and fp["p_holm"] is None
    assert fp["significant"] is None
    raw = [r["p"] for r in rows[:7]] + [1.0]
    assert [r["p_holm"] for r in rows[:7]] == pytest.approx(holm(raw)[:7])
    paths = mod.write_outputs(rows, mod.arm_table(arms), mod.fraction_table(arms, [50, 150]),
                              tmp_path / "out")
    assert "**Atenção:** Fp-F têm a mesma diferença" in paths[1].read_text()
    assert json.loads(paths[2].read_text())["provisional"] is False


def test_holm_takes_a_non_finite_p_as_one(tmp_path) -> None:
    mod = _load()
    rows = [{"p": p} for p in (float("nan"), 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007)]
    mod.apply_holm(rows)
    assert rows[0]["p_holm"] is None and rows[0]["significant"] is None
    assert [r["p_holm"] for r in rows[1:]] == pytest.approx(holm([1.0] + [r["p"] for r in
                                                                         rows[1:]])[1:])
    fm = _fm_json(tmp_path / "fm.json")
    j = json.loads(fm.read_text())
    j["paired_t"].update(t=float("nan"), p=float("nan"))
    fm.write_text(json.dumps(j))
    row = mod.from_test_time_mode("Fm-F-DFULL", "x", fm)
    assert row["status"] == "degenerada" and row["p"] is None and row["mean_diff"] == 0.004


def test_shuffling_the_seed_pairing_changes_p(run) -> None:
    mod = _load()
    arms = mod.load_all(run, list(SEEDS), [50, 150])
    p = mod.build_comparisons(arms, None)[0]
    b = arms["B-L50"]
    arms["B-L50"] = {1: b[2], 2: b[3], 3: b[4], 4: b[5], 5: b[1]}  # mesmos valores, outros pares
    q = mod.build_comparisons(arms, None)[0]
    assert q["mean_diff"] == pytest.approx(p["mean_diff"])
    assert q["p"] > 10 * p["p"]  # o efeito da semente deixa de se cancelar


def test_mode_on_f_is_the_mode_of_the_views(run) -> None:
    mod = _load()
    from football_orient_pose.pseudolabels.density import pose_mode
    from football_orient_pose.pseudolabels.scoring import summarize

    arms = mod.load_all(run, list(SEEDS), [50, 150])
    z = np.load(run / "seed_1" / "F" / "views_test.npz")
    assert arms["Fm"][1].summary == summarize(pose_mode(z["views"]), z["gt"])
    fm = mod.build_comparisons(arms, None)[6]
    assert fm["mean_diff"] == pytest.approx((_pcks(arms, "Fm") - _pcks(arms, "F")).mean())
    assert fm["mean_diff"] > 0.1


def test_missing_comparisons_enter_holm_as_p_one(run, tmp_path) -> None:
    mod = _load()
    partial = tmp_path / "partial"
    shutil.copytree(run, partial)
    for s in SEEDS:
        shutil.rmtree(partial / f"seed_{s}" / "Fp")
    arms = mod.load_all(partial, list(SEEDS), [50, 150])
    assert arms["Fp"] == {}
    rows = mod.build_comparisons(arms, None)
    missing = [r["id"] for r in rows if r["status"] == "faltando"]
    assert missing == ["Fm-F-DFULL", "Fp-F"]
    raw = [1.0 if r["p"] is None else r["p"] for r in rows]
    present = [i for i, r in enumerate(rows) if r["p"] is not None]
    expected = holm(raw)
    assert [rows[i]["p_holm"] for i in present] == pytest.approx([expected[i] for i in present])
    only_six = holm([rows[i]["p"] for i in present])
    assert not np.allclose([rows[i]["p_holm"] for i in present], only_six)
    paths = mod.write_outputs(rows, mod.arm_table(arms), mod.fraction_table(arms, [50, 150]),
                              tmp_path / "out")
    md = paths[1].read_text()
    assert "Provisório" in md and "Fm-F-DFULL, Fp-F" in md
    assert json.loads(paths[2].read_text())["provisional"] is True
    with pytest.raises(ValueError):
        mod.apply_holm(rows[:7])


def test_fp_against_f2x_and_main_end_to_end(run, tmp_path) -> None:
    mod = _load()
    out = tmp_path / "out"
    mod.main(["--run-dir", str(run), "--fm-dfull", str(_fm_json(tmp_path / "fm.json")),
              "--fp-reference", "F2x", "--out-dir", str(out)])
    with open(out / "comparisons.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and rows[-1]["id"] == "Fp-F2x"
    assert rows[-1]["comparison"] == "Fp contra F2x"
    arms = mod.load_all(run, list(SEEDS), [50, 150])
    assert float(rows[-1]["mean_diff"]) == pytest.approx(
        (_pcks(arms, "Fp") - _pcks(arms, "F2x")).mean())
    md = (out / "comparisons.md").read_text()
    assert "Provisório" not in md and "| Fm | 5 |" in md
    frac = json.loads((out / "comparisons.json").read_text())["recovered_fraction"]
    assert [(r["arm"], r["budget"]) for r in frac] == [("B", 50), ("C", 50), ("B", 150),
                                                       ("C", 150)]


def test_clips_must_match_across_arms(run, tmp_path) -> None:
    mod = _load()
    bad = tmp_path / "bad"
    shutil.copytree(run, bad)
    path = bad / "seed_2" / "L50" / "B" / "preds_test.npz"
    z = dict(np.load(path))
    z["clip_id"] = z["clip_id"][::-1]
    np.savez(path, **z)
    with pytest.raises(ValueError, match="clipes"):
        mod.load_all(bad, list(SEEDS), [50, 150])


def test_significance_uses_the_holm_adjusted_p() -> None:
    mod = _load()
    rows = [{"p": p} for p in (0.001, 0.01, 0.02, 0.03, 0.04, 0.2, None, None)]
    mod.apply_holm(rows)
    assert [r["significant"] for r in rows] == [True, False, False, False, False, False, None,
                                                None]
    assert rows[1]["p_holm"] == pytest.approx(0.07)


def test_one_sided_seeds_make_the_row_incomplete(run, tmp_path) -> None:
    mod = _load()
    arms = mod.load_all(run, list(SEEDS), [50, 150])
    del arms["A-L50"][5]  # B tem a semente 5; A ainda não
    rows = mod.build_comparisons(arms, None)
    ba = rows[0]
    assert ba["status"] == "incompleta" and ba["n"] == 4 and ba["p"] is not None
    assert rows[1]["status"] == "ok"
    paths = mod.write_outputs(rows, mod.arm_table(arms), mod.fraction_table(arms, [50, 150]),
                              tmp_path / "out")
    assert "B-A-L50 ainda não têm todas as sementes" in paths[1].read_text()
    # o F pode ter sementes que o Fp não tem (8 sementes em L=50): não conta como incompleta
    del arms["Fp"][5]
    fp = mod.build_comparisons(arms, None)[7]
    assert fp["status"] == "ok" and fp["n"] == 4


def test_wrong_fm_dfull_path_is_an_error(run, tmp_path) -> None:
    mod = _load()
    arms = mod.load_all(run, list(SEEDS), [50, 150])
    with pytest.raises(FileNotFoundError):
        mod.build_comparisons(arms, tmp_path / "nao_existe.json")


def test_budgets_come_from_the_argument(run, tmp_path) -> None:
    mod = _load()
    moved = tmp_path / "moved"
    shutil.copytree(run, moved)
    for s in SEEDS:  # os mesmos braços, agora como L=20 e L=50
        (moved / f"seed_{s}" / "L50").rename(moved / f"seed_{s}" / "L20")
        (moved / f"seed_{s}" / "L150").rename(moved / f"seed_{s}" / "L50")
    arms = mod.load_all(moved, list(SEEDS), [20, 50])
    rows = mod.build_comparisons(arms, None, budgets=(20, 50))
    assert [r["id"] for r in rows[:5]] == ["B-A-L20", "B-A-L50", "C-B-L20", "C-B-L50",
                                           "frac-C-L20-L50"]
    ref = mod.build_comparisons(mod.load_all(run, list(SEEDS), [50, 150]), None)
    assert [r["mean_diff"] for r in rows[:5]] == pytest.approx([r["mean_diff"] for r in ref[:5]])


# ── uma semente (--uma-semente) ──────────────────────────────────────────────────────────────


def _one_seed(run: Path, tmp_path: Path, seed: int = 1) -> Path:
    """Cópia do run só com uma semente, como a campanha de 05/12."""
    one = tmp_path / "one"
    shutil.copytree(run / f"seed_{seed}", one / f"seed_{seed}")
    return one


def test_single_seed_is_descriptive_with_clip_bootstrap(run, tmp_path) -> None:
    from football_orient_pose.pseudolabels.stats import bootstrap_clips

    mod = _load()
    arms = mod.load_all(_one_seed(run, tmp_path), [1], [50, 150])
    rows = mod.build_comparisons(arms, _fm_json(tmp_path / "fm.json"), single=True)
    assert [r["id"] for r in rows] == ["B-A-L50", "B-A-L150", "C-B-L50", "C-B-L150",
                                       "frac-C-L50-L150", "Fm-F-DFULL", "Fm-F", "Fp-F"]
    assert [r["status"] for r in rows] == ["descritiva"] * 5 + ["ok"] + ["descritiva"] * 2
    assert all(r["p_holm"] is None for r in rows)
    pairs = {0: ("B-L50", "A-L50"), 1: ("B-L150", "A-L150"), 2: ("C-L50", "B-L50"),
             3: ("C-L150", "B-L150"), 6: ("Fm", "F"), 7: ("Fp", "F")}
    for i, (x, y) in pairs.items():
        r, ax, ay = rows[i], arms[x][1], arms[y][1]
        assert r["mean_diff"] == pytest.approx(ax.summary["pck_02"] - ay.summary["pck_02"])
        ci = bootstrap_clips(ax.per_clip, ay.per_clip)
        assert (r["ci_low"], r["ci_high"]) == pytest.approx((ci.low, ci.high))
        assert r["t"] is None and r["p"] is None and r["n"] == 1
        assert r["reading"] in ("maior", "menor", "não se distinguiu")


def test_single_seed_keeps_the_ten_model_test_unadjusted(run, tmp_path) -> None:
    mod = _load()
    arms = mod.load_all(_one_seed(run, tmp_path), [1], [50, 150])
    fm = mod.build_comparisons(arms, _fm_json(tmp_path / "fm.json", p=0.012), single=True)[5]
    # com Holm sobre 8 o p viraria 0,096 e deixaria de ser significativo
    assert fm["p"] == 0.012 and fm["significant"] is True and fm["p_holm"] is None
    assert fm["reading"] == "maior"  # mean_diff = +0,004 no JSON de teste
    fm = mod.build_comparisons(arms, _fm_json(tmp_path / "fm2.json", p=0.06), single=True)[5]
    assert fm["significant"] is False and fm["reading"] == "não se distinguiu"


def test_single_seed_fraction_uses_the_seed_summaries(run, tmp_path) -> None:
    mod = _load()
    arms = mod.load_all(_one_seed(run, tmp_path), [1], [50, 150])
    p = {k: arms[k][1].summary["pck_02"] for k in ("C-L50", "A-L50", "C-L150", "A-L150", "F")}
    expect = ((p["C-L50"] - p["A-L50"]) / (p["F"] - p["A-L50"])
              - (p["C-L150"] - p["A-L150"]) / (p["F"] - p["A-L150"]))
    fr = mod.build_comparisons(arms, None, single=True)[4]
    assert fr["unit"] == "fração" and fr["mean_diff"] == pytest.approx(expect)
    ci = bootstrap_statistic([arms[k][1].per_clip for k in p], mod._fraction_gap)
    assert (fr["ci_low"], fr["ci_high"]) == pytest.approx((ci.low, ci.high))
    table = mod.fraction_table(arms, [50, 150])
    c50 = next(r for r in table if (r["arm"], r["budget"]) == ("C", 50))
    assert c50["mean"] == pytest.approx((p["C-L50"] - p["A-L50"]) / (p["F"] - p["A-L50"]))
    assert c50["ci_low"] < c50["ci_high"]


@pytest.mark.parametrize("diff, low, high, unit, expect", [
    (0.010, 0.002, 0.018, "pp", "maior"),
    (-0.010, -0.018, -0.002, "pp", "menor"),
    (0.010, -0.001, 0.021, "pp", "não se distinguiu"),  # IC cruza o zero
    (0.004, 0.001, 0.007, "pp", "não se distinguiu"),   # IC fora do zero, mas ≤ 0,5 pp
    (0.005, 0.001, 0.009, "pp", "não se distinguiu"),   # exatamente 0,5 pp ainda empata
    (0.006, 0.001, 0.011, "pp", "maior"),
    (0.004, 0.001, 0.007, "fração", "maior"),           # o limiar de 0,5 pp não vale para fração
    (0.010, 0.000, 0.020, "pp", "não se distinguiu"),   # IC tocando o zero
])
def test_reading_follows_the_decision_table(diff, low, high, unit, expect) -> None:
    assert _load().reading(diff, low, high, unit) == expect


def test_single_seed_main_end_to_end(run, tmp_path) -> None:
    mod = _load()
    one, out = _one_seed(run, tmp_path), tmp_path / "out"
    mod.main(["--run-dir", str(one), "--uma-semente", "--out-dir", str(out),
              "--fm-dfull", str(_fm_json(tmp_path / "fm.json"))])
    md = (out / "comparisons.md").read_text()
    assert "uma semente (descritivas, sem Holm)" in md and "IC 95%" in md
    j = json.loads((out / "comparisons.json").read_text())
    assert j["single_seed"] is True and j["provisional"] is False
    with open(out / "comparisons.csv", encoding="utf-8") as f:
        assert {r["status"] for r in csv.DictReader(f)} == {"descritiva", "ok"}


def test_single_seed_flag_refuses_several_seeds(run, tmp_path) -> None:
    with pytest.raises(SystemExit):
        _load().main(["--run-dir", str(run), "--uma-semente", "--out-dir", str(tmp_path)])
