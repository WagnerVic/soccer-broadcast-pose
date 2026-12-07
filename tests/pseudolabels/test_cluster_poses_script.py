from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from football_orient_pose.pseudolabels.scoring import joint_hits
from football_orient_pose.utils.keypoint_mapping import derive_h3wb_centers

ROOT = Path(__file__).parents[2]

STAND = {1: (45, 50), 2: (44, 70), 3: (44, 90), 4: (55, 50), 5: (56, 70), 6: (56, 90),
         10: (50, 12), 11: (60, 25), 12: (65, 38), 13: (67, 50), 14: (40, 25),
         15: (35, 38), 16: (33, 50)}
KICK = {**STAND, 5: (70, 60), 6: (88, 55), 12: (45, 35), 13: (38, 45)}  # perna direita no alto
ARMS_UP = {**STAND, 12: (66, 10), 13: (68, -5), 15: (34, 10), 16: (32, -5)}
TEMPLATES = (STAND, KICK, ARMS_UP)


def _load():
    spec = importlib.util.spec_from_file_location(
        "cluster_poses_under_test", ROOT / "scripts/pseudolabels/cluster_poses.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _poses(kinds: np.ndarray, rng) -> np.ndarray:
    out = np.zeros((len(kinds), 17, 2))
    for i, k in enumerate(kinds):
        for j, xy in TEMPLATES[k].items():
            out[i, j] = xy
    out = out * rng.uniform(0.8, 1.2, (len(kinds), 1, 1)) + rng.uniform(-10, 10, (len(kinds), 1, 2))
    return derive_h3wb_centers(out + rng.normal(0, 0.7, out.shape))


def _views(pose: np.ndarray, rng) -> np.ndarray:
    v = pose[:, None] + rng.normal(0, 0.5, (len(pose), 12, 17, 2))
    return np.concatenate([v, np.full((len(pose), 12, 17, 1), 0.8)], -1)


def _make_run(root: Path, n_clips: int = 6, frames: int = 20) -> tuple[Path, np.ndarray]:
    """Teste com três tipos de pose; o A erra só nos chutes; Brasil só de pé, UCL só chute."""
    rng = np.random.default_rng(0)
    n = n_clips * frames
    kinds = rng.integers(0, 3, n)
    gt = _poses(kinds, rng)
    clip_id = np.repeat([f"{c:05d}" for c in range(1, n_clips + 1)], frames)
    frame_idx = np.tile(np.arange(1, frames + 1), n_clips)
    sd = root / "run" / "seed_1"
    (sd / "F").mkdir(parents=True)
    np.savez(sd / "F" / "views_test.npz", views=_views(gt, rng), gt=gt, clip_id=clip_id,
             frame_idx=frame_idx, has_gt=True,
             key=np.array([f"{c}/{f:03d}" for c, f in zip(clip_id, frame_idx)]))
    perm = rng.permutation(n)  # o preds_test não precisa vir na mesma ordem
    for arm, miss in (("F", 0.0), ("L50/A", 1.0)):
        pred = gt.copy()
        if miss:
            pred[kinds == 1, 2:7] += 200.0  # as 5 articulações da perna erram no chute
        (sd / arm).mkdir(parents=True, exist_ok=True)
        np.savez(sd / arm / "preds_test.npz", pred=pred[perm], gt=gt[perm],
                 clip_id=clip_id[perm], frame_idx=frame_idx[perm])
    ext_kinds = np.array([0] * 40 + [1] * 30 + [2] * 10)
    ext_keys = ([f"brazil/v1/{i:04d}" for i in range(40)]
                + [f"ucl-final-2024/c{i % 3}/{i:04d}" for i in range(30)]
                + [f"3dsp-test/{i:05d}/001" for i in range(10)])
    (sd / "Fp").mkdir()
    np.savez(sd / "Fp" / "views_external.npz", views=_views(_poses(ext_kinds, rng), rng),
             key=np.array(ext_keys), has_gt=False)
    return root / "run", kinds


def test_source_comes_from_the_key_prefix() -> None:
    mod = _load()
    assert [mod.source_of(k) for k in ("brazil/a/1", "ucl-final-2024/c/2", "3dsp-test/x/1",
                                       "outra/x")] == ["Brasil", "UCL", "3DSP (data/test)",
                                                       "outra"]


def test_silhouette_finds_the_three_pose_types(tmp_path) -> None:
    from sklearn.metrics import adjusted_rand_score

    mod = _load()
    run, kinds = _make_run(tmp_path)
    r, tin = mod.analyze(run / "seed_1")
    assert r["k"] == 3 and r["silhouette"]["3"] == max(r["silhouette"].values())
    assert adjusted_rand_score(kinds, tin["labels"][:len(kinds)]) == 1.0
    assert sum(r["sizes"]) == len(kinds) == r["n_test"] and r["n_external"] == 80


def test_pck_by_cluster_and_source_shares(tmp_path) -> None:
    mod = _load()
    run, kinds = _make_run(tmp_path)
    r, tin = mod.analyze(run / "seed_1")
    labels = tin["labels"][:len(kinds)]
    kick = int(np.bincount(labels[kinds == 1]).argmax())
    stand = int(np.bincount(labels[kinds == 0]).argmax())
    a = r["pck_by_cluster"]["L50-A"]
    assert a[kick] == pytest.approx(12 / 17)  # 5 das 17 erradas em todo chute
    assert all(a[c] == 1.0 for c in range(3) if c != kick)
    assert r["pck_by_cluster"]["F"] == [1.0, 1.0, 1.0]
    z = np.load(run / "seed_1" / "F" / "views_test.npz")
    hits = joint_hits(np.load(run / "seed_1" / "L50" / "A" / "preds_test.npz")["pred"],
                      np.load(run / "seed_1" / "L50" / "A" / "preds_test.npz")["gt"])
    assert r["pck_all"]["L50-A"] == pytest.approx(np.nanmean(hits))
    assert "Fm" in r["pck_by_cluster"] and len(z["gt"]) == len(kinds)
    shares = r["source_shares"]
    assert shares["Brasil"][stand] == 1.0 and shares["UCL"][kick] == 1.0
    assert r["source_counts"] == {"3DSP (teste)": len(kinds), "Brasil": 40, "UCL": 30,
                                  "3DSP (data/test)": 10}
    test_share = np.bincount(labels, minlength=3) / len(labels)
    assert shares["3DSP (teste)"] == pytest.approx(test_share.tolist())


def test_medoid_is_the_closest_to_its_center(tmp_path) -> None:
    mod = _load()
    run, _ = _make_run(tmp_path)
    r, tin = mod.analyze(run / "seed_1")
    x, labels = tin["x"], tin["labels"][:len(tin["x"])]
    keys = np.load(run / "seed_1" / "F" / "views_test.npz")["key"].astype(str).tolist()
    for c, key in enumerate(r["medoid_keys"]):
        i = keys.index(key)
        d = ((x - np.array(r["centers"][c])) ** 2).sum(1)
        assert labels[i] == c and d[i] == d[labels == c].min()


def test_align_reorders_and_refuses_missing(tmp_path) -> None:
    mod = _load()
    f = tmp_path / "p.npz"
    np.savez(f, pred=np.arange(3.0)[:, None, None] * np.ones((3, 17, 2)),
             clip_id=np.array(["b", "a", "a"]), frame_idx=np.array([1, 2, 1]))
    out = mod.align(f, np.array(["a", "a", "b"]), np.array([1, 2, 1]))
    assert out[:, 0, 0].tolist() == [2.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="falta"):
        mod.align(f, np.array(["c"]), np.array([1]))


def test_end_to_end_with_tsne(tmp_path) -> None:
    mod = _load()
    run, kinds = _make_run(tmp_path)
    out = tmp_path / "out"
    mod.main(["--run-dir", str(run), "--out-dir", str(out)])
    md = (out / "clusters.md").read_text()
    assert "K = 3" in md and "| L50-A |" in md and "| Brasil | 40 |" in md
    assert (out / "tsne_fontes.png").stat().st_size > 10_000
    t = np.load(out / "tsne.npz")
    assert t["emb"].shape == (len(kinds) + 80, 2)
    assert json.loads((out / "clusters.json").read_text())["k"] == 3


def test_tsne_subsamples_the_external_poses() -> None:
    mod = _load()
    rng = np.random.default_rng(1)
    d = {"x": rng.normal(size=(30, 26)), "x_ext": rng.normal(size=(50, 26)),
         "labels": np.zeros(80, int), "sources": ["t"] * 30 + ["e"] * 50}
    t = mod.tsne_embed(d, max_external=20)
    assert t["emb"].shape == (50, 2) and t["sources"].count("e") == 20


def test_pck_by_cluster_uses_the_torso_width_ruler() -> None:
    """Erro de 5 px: fora pela largura (ombros 20 px, limiar 4 px), dentro pela diagonal (5,8)."""
    mod = _load()
    gt = np.zeros((4, 17, 2))  # forma fixa, sem escala
    for j, xy in STAND.items():
        gt[:, j] = xy
    gt = derive_h3wb_centers(gt)
    pred = gt + np.array([3.0, 4.0])  # 5 px em todas
    assert mod.pck_by_cluster(pred, gt, np.array([0, 0, 1, 1]), 2) == [0.0, 0.0]


def test_pose_is_the_original_view() -> None:
    mod = _load()
    views = np.zeros((2, 12, 17, 3))
    views[:, 1:, :, :2] = 50.0  # só a vista 0 fica na origem
    assert np.allclose(mod.view0_pose(views), 0.0)
