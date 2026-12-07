#!/usr/bin/env python
"""Figuras qualitativas do artigo de AMNS, a partir dos npz da campanha e das imagens do 3DSP.

Todas usam recortes do 3DSP (``<data-dir>/train/<clipe>/img/<quadro>.jpg``), que têm imagem e
gabarito no Mac. O gabarito aparece como círculo magenta vazado e só serve para o leitor conferir.

1. ``fig_moda.png``: as 12 predições de uma articulação, a da imagem original (×) e a moda (★).
   Dois recortes do pool: o de maior ganho da moda sobre a original e o de maior perda, para não
   mostrar só o lado bom.
2. ``fig_selecao.png``: pseudo-rótulos (moda) mantidos (verde) e descartados (vermelho) pela regra
   proposta, em recortes sorteados (semente 0), não escolhidos a dedo.
3. ``fig_forma.png``: as poses mais e menos plausíveis pela forma do corpo (log-verossimilhança da
   mistura de gaussianas sobre a forma normalizada), com o PCK@0,2 de cada quadro.
4. ``fig_grupos.png``: o recorte mais próximo do centroide de cada grupo do ``cluster_poses.py``,
   com a pose da vista 0 do F e o PCK@0,2 do F no grupo.

Uso (no Mac):
    python scripts/pseudolabels/figuras_qualitativas.py --run-dir runs/<run> --seed 1 \\
        --budget 50 --data-dir data --clusters runs/<run>/agrupamento/clusters.json \\
        --out-dir runs/<run>/figuras
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from analyze_pseudolabels import load_hidden_gt
from analyze_unsupervised import frame_pck, frame_signals, label_and_spread

from football_orient_pose.pseudolabels.scoring import joint_errors, joint_hits
from football_orient_pose.pseudolabels.selection import select_density
from football_orient_pose.utils.keypoint_mapping import (
    H3WB17_NAMES,
    H3WB_PREDICTED_IDS,
    derive_h3wb_centers,
)

# esqueleto do H3WB-17
EDGES = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10),
         (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16)]
N_RANDOM = 4
N_EXTREMES = 4
ZOOM_PX = 15
GT_COLOR = "magenta"


# ── escolha dos exemplos (sem desenho, testável) ─────────────────────────────────────────────


def image_path(data_dir: Path, key: str) -> Path:
    clip, frame = key.split("/")
    return data_dir / "train" / clip / "img" / f"{int(frame):03d}.jpg"


def mode_examples(view0: np.ndarray, mode: np.ndarray, gt: np.ndarray) -> dict:
    """O (recorte, articulação) de maior ganho da moda sobre a original e o de maior perda."""
    ids = H3WB_PREDICTED_IDS
    gain = (joint_errors(view0, gt) - joint_errors(mode, gt))[:, ids]
    out = {}
    for name, flat in (("ganho", np.argmax(gain)), ("perda", np.argmin(gain))):
        i, jj = np.unravel_index(flat, gain.shape)
        out[name] = {"crop": int(i), "joint": int(ids[jj]), "diff_px": float(gain[i, jj])}
    return out


def random_crops(n: int, k: int = N_RANDOM, seed: int = 0) -> list[int]:
    return sorted(np.random.default_rng(seed).choice(n, min(k, n), replace=False).tolist())


def extremes(score: np.ndarray, k: int = N_EXTREMES) -> tuple[list[int], list[int]]:
    """Os ``k`` de maior escore (mais plausíveis) e os ``k`` de menor."""
    order = np.argsort(score, kind="stable")
    return order[::-1][:k].tolist(), order[:k].tolist()


# ── desenho ──────────────────────────────────────────────────────────────────────────────────


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _image(data_dir: Path, key: str) -> np.ndarray:
    import cv2

    path = image_path(data_dir, key)
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"imagem do recorte {key} não encontrada em {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _skeleton(ax, pose, color="yellow", lw=1.2):
    for a, b in EDGES:
        ax.plot(pose[[a, b], 0], pose[[a, b], 1], color=color, lw=lw)


def _gt(ax, gt, ids=H3WB_PREDICTED_IDS):
    ax.scatter(gt[ids, 0], gt[ids, 1], s=40, facecolors="none", edgecolors=GT_COLOR, lw=1.2)


def _clean(ax, title):
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def fig_mode(views, view0, mode, gt, keys, data_dir, path):
    plt = _plt()
    ex = mode_examples(view0, mode, gt)
    fig, axes = plt.subplots(2, 2, figsize=(7, 7))
    for row, (name, e) in enumerate(ex.items()):
        i, j = e["crop"], e["joint"]
        img = _image(data_dir, keys[i])
        for ax, zoom in ((axes[row, 0], False), (axes[row, 1], True)):
            ax.imshow(img)
            pts = views[i, :, j, :2]
            ax.scatter(pts[:, 0], pts[:, 1], s=10, c="cyan", label="12 predições")
            ax.scatter(*view0[i, j], marker="x", s=60, c="red", label="original")
            ax.scatter(*mode[i, j], marker="*", s=90, c="yellow", label="moda")
            ax.scatter(*gt[i, j], s=60, facecolors="none", edgecolors=GT_COLOR, lw=1.5,
                       label="gabarito")
            if zoom:  # enquadra o gabarito, a original e a moda
                trio = np.stack([gt[i, j], view0[i, j], mode[i, j]])
                (cx, cy), half = trio.mean(0), max(ZOOM_PX, np.abs(trio - trio.mean(0)).max() + 5)
                ax.set_xlim(cx - half, cx + half)
                ax.set_ylim(cy + half, cy - half)
        e0 = float(np.linalg.norm(view0[i, j] - gt[i, j]))
        em = float(np.linalg.norm(mode[i, j] - gt[i, j]))
        _clean(axes[row, 0], f"{keys[i]}: {H3WB17_NAMES[j]}")
        _clean(axes[row, 1], f"erro da original {e0:.1f} px, da moda {em:.1f} px ({name})")
    axes[0, 0].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return ex


def fig_selection(mode, keep, gt, keys, data_dir, path):
    plt = _plt()
    idx = random_crops(len(keys))
    hits = np.nan_to_num(joint_hits(mode, gt, 0.2, "width")).astype(bool)
    fig, axes = plt.subplots(1, len(idx), figsize=(3 * len(idx), 3.4))
    for ax, i in zip(np.atleast_1d(axes), idx):
        ax.imshow(_image(data_dir, keys[i]))
        _skeleton(ax, mode[i], "white", 0.8)
        _gt(ax, gt[i])
        ids = np.array(H3WB_PREDICTED_IDS)
        k = keep[i, ids]
        ax.scatter(mode[i, ids[k], 0], mode[i, ids[k], 1], s=18, c="lime", zorder=3)
        ax.scatter(mode[i, ids[~k], 0], mode[i, ids[~k], 1], s=22, c="red", marker="x", zorder=3)
        right = int((hits[i, ids] & k).sum())
        _clean(ax, f"{keys[i]}: mantidas {int(k.sum())}/13, certas {right}/{int(k.sum())}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return idx


def fig_shape(mode, score, pck, gt, keys, data_dir, path):
    plt = _plt()
    best, worst = extremes(score)
    fig, axes = plt.subplots(2, len(best), figsize=(3 * len(best), 7.4))
    for row, (label, idx) in enumerate((("mais plausível", best), ("menos plausível", worst))):
        for ax, i in zip(axes[row], idx):
            ax.imshow(_image(data_dir, keys[i]))
            _skeleton(ax, mode[i])
            _gt(ax, gt[i])
            _clean(ax, f"{label}: {keys[i]}\nlog-veross. {score[i]:.1f}, "
                       f"PCK@0,2 {100 * pck[i]:.0f}%")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"best": best, "worst": worst}


def group_poses(views_test) -> np.ndarray:
    """Pose desenhada na figura dos grupos: vista 0 com as derivadas pela fórmula."""
    return derive_h3wb_centers(np.asarray(views_test["views"])[:, 0, :, :2].astype(np.float64))


def fig_groups(clusters, views_test, data_dir, path):
    plt = _plt()
    vt_keys = views_test["key"].astype(str).tolist()
    pose = group_poses(views_test)  # as derivadas vêm cruas do modelo no npz
    k = clusters["k"]
    fig, axes = plt.subplots(1, k, figsize=(3 * k, 3.8))
    for c, (ax, key) in enumerate(zip(np.atleast_1d(axes), clusters["medoid_keys"])):
        i = vt_keys.index(key)
        ax.imshow(_image(data_dir, key))
        _skeleton(ax, pose[i])
        _gt(ax, views_test["gt"][i])
        pck = clusters["pck_by_cluster"]["F"][c] if "F" in clusters["pck_by_cluster"] else None
        extra = f", PCK do F {100 * pck:.1f}%" if pck is not None else ""
        _clean(ax, f"grupo {c} ({clusters['sizes'][c]} recortes{extra})\n{key}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--budget", type=int, default=50, help="L do pool usado nas figuras 1 a 3")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--clusters", type=Path, help="clusters.json do cluster_poses.py (figura 4)")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sd = args.run_dir / f"seed_{args.seed}"
    z = np.load(sd / f"L{args.budget}" / "A" / "views_pool.npz")
    views, keys = z["views"], z["key"].astype(str).tolist()
    gt = load_hidden_gt(keys, args.data_dir)
    view0, _ = label_and_spread(views, "view0")
    mode, spread = label_and_spread(views, "mode")
    chosen = {"budget": args.budget, "seed": args.seed}

    chosen["fig_moda"] = fig_mode(views, view0, mode, gt, keys, args.data_dir,
                                  args.out_dir / "fig_moda.png")
    keep = select_density(views, seed=args.seed).keep
    chosen["fig_selecao"] = [keys[i] for i in fig_selection(
        mode, keep, gt, keys, args.data_dir, args.out_dir / "fig_selecao.png")]
    score = frame_signals(views, mode, spread, args.seed)["shape_gmm"]
    ex = fig_shape(mode, score, frame_pck(mode, gt), gt, keys, args.data_dir,
                   args.out_dir / "fig_forma.png")
    chosen["fig_forma"] = {k: [keys[i] for i in v] for k, v in ex.items()}
    if args.clusters:
        fig_groups(json.loads(args.clusters.read_text()), np.load(sd / "F" / "views_test.npz"),
                   args.data_dir, args.out_dir / "fig_grupos.png")
    for e in chosen["fig_moda"].values():
        e["key"] = keys[e["crop"]]
    (args.out_dir / "figuras.json").write_text(json.dumps(chosen, indent=2))
    for f in sorted(args.out_dir.glob("fig_*.png")):
        print(f"→ {f}")


if __name__ == "__main__":
    main()
