"""PCK por articulação: mesma régua do compute_pck, ganho certo na articulação certa, IC pareado."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from football_orient_pose.evaluation import compute_pck
from football_orient_pose.utils.keypoint_mapping import derive_h3wb_centers

ROOT = Path(__file__).parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "per_joint_under_test", ROOT / "scripts/pseudolabels/per_joint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


J = _load()
N_CLIPS, PER_CLIP = 8, 5


def _gt(seed=0):
    rng = np.random.default_rng(seed)
    kp = rng.uniform(20, 80, size=(N_CLIPS * PER_CLIP, 17, 2)).astype(np.float32)
    return derive_h3wb_centers(kp)


def _save(path: Path, pred, gt):
    path.parent.mkdir(parents=True, exist_ok=True)
    clips = np.repeat([f"c{i}" for i in range(N_CLIPS)], PER_CLIP)
    np.savez(path, pred=pred, gt=gt, clip_id=clips, frame_idx=np.tile(np.arange(PER_CLIP), N_CLIPS))
    return path


def test_por_articulacao_igual_ao_compute_pck(tmp_path):
    gt = _gt()
    pred = gt + np.random.default_rng(1).normal(0, 5, gt.shape).astype(np.float32)
    arm = J.load_arm(_save(tmp_path / "a.npz", pred, gt))
    want = compute_pck(pred, gt, threshold=0.2)
    assert want.per_joint.min() < 1  # o ruído erra alguma coisa
    np.testing.assert_allclose(arm["per_joint"], want.per_joint, atol=1e-6)
    row = J.absolute({"x": arm})[0]
    assert row["global"] == pytest.approx(want.global_score)
    assert row["punho esq."] == pytest.approx(want.per_joint[16])
    assert row["[punho]"] == pytest.approx(want.per_joint[[13, 16]].mean())


def test_ganho_cai_na_articulacao_que_mudou(tmp_path):
    gt = _gt()
    bad = gt.copy()
    bad[:, 13] += 500  # y erra só o punho direito, em todos os quadros
    arms = {"x": J.load_arm(_save(tmp_path / "x.npz", gt, gt)),
            "y": J.load_arm(_save(tmp_path / "y.npz", bad, gt))}
    rows = {r["unidade"]: r for r in J.gains(arms, [("x", "y")])}
    assert rows["punho dir."]["ganho_pp"] == pytest.approx(100)
    assert rows["punho dir."]["fora_do_zero"]
    assert rows["punho esq."]["ganho_pp"] == pytest.approx(0)
    assert not rows["punho esq."]["fora_do_zero"]
    assert rows["[punho]"]["ganho_pp"] == pytest.approx(50)
    assert rows["global"]["ganho_pp"] == pytest.approx(100 / 17)
    assert rows["punho dir."]["comparação"] == "x − y"
    back = {r["unidade"]: r for r in J.gains(arms, [("y", "x")])}
    assert back["punho dir."]["ganho_pp"] == pytest.approx(-100)
    assert back["punho dir."]["fora_do_zero"]  # perda também sai do zero


def test_ic_e_pareado_por_clipe(tmp_path):
    # y acerta o punho direito num número de quadros que varia de clipe para clipe; x acerta um
    # quadro a mais em cada clipe. Pareado, o ganho é +20 em todo clipe e o IC é [+20, +20];
    # despareado, a variação entre clipes alargaria o IC.
    gt = _gt()
    y = gt.copy()
    y[:, 13] += 500
    for c in range(N_CLIPS):
        k = c % (PER_CLIP - 1)
        y[c * PER_CLIP: c * PER_CLIP + k, 13] = gt[c * PER_CLIP: c * PER_CLIP + k, 13]
    x = y.copy()
    for c in range(N_CLIPS):
        i = c * PER_CLIP + c % (PER_CLIP - 1)
        x[i, 13] = gt[i, 13]
    arms = {"x": J.load_arm(_save(tmp_path / "x.npz", x, gt)),
            "y": J.load_arm(_save(tmp_path / "y.npz", y, gt))}
    r = next(r for r in J.gains(arms, [("x", "y")]) if r["unidade"] == "punho dir.")
    assert (r["ganho_pp"], r["ic_baixo_pp"], r["ic_alto_pp"]) == pytest.approx((20, 20, 20))


def test_recusa_quadros_desalinhados(tmp_path):
    gt = _gt()
    a = J.load_arm(_save(tmp_path / "a.npz", gt, gt))
    b = J.load_arm(_save(tmp_path / "b.npz", gt, gt))
    b["frames"] = b["frames"][::-1]
    with pytest.raises(ValueError, match="mesmos quadros"):
        J.gains({"a": a, "b": b}, [("a", "b")])


def test_so_articulacoes_previstas_e_tabela(tmp_path):
    names = list(J.units())
    assert len([n for n in names if not n.startswith("[")]) == 13
    assert all(j not in ids for ids in J.units().values() for j in (0, 7, 8, 9))
    gt = _gt()
    arms = {"F": J.load_arm(_save(tmp_path / "f.npz", gt, gt)),
            "A": J.load_arm(_save(tmp_path / "a.npz", gt + 500, gt))}
    md = J.write(J.absolute(arms), J.gains(arms, [("F", "A")]), tmp_path / "out").read_text()
    assert "| F | 100.0 |" in md
    assert "| [punho] | +100.0 [+100.0, +100.0]* |" in md
    assert (tmp_path / "out/ganhos_por_articulacao.csv").exists()


def test_braços_da_campanha(tmp_path):
    t = J.arm_tests(tmp_path, 1, [50, 150])
    assert t["C-L150"] == tmp_path / "seed_1/L150/C/preds_test.npz"
    assert t["Fp"] == tmp_path / "seed_1/Fp/preds_test.npz"
    assert {c for pair in J.COMPARISONS for c in pair} <= set(t)
