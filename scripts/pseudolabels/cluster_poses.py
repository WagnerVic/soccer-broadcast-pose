#!/usr/bin/env python
"""Agrupamento das poses (k-means), PCK de cada braço por grupo e mapa t-SNE das fontes.

Só descreve: nada é escolhido no teste. A partir de ``seed_<s>/`` de um run:
- ``F/views_test.npz``: as 12 vistas do F nos recortes de teste (com gabarito);
- ``Fp/views_external.npz``: as do F nos recortes de fora (Brasil, UCL, ``data/test`` do 3DSP);
  a fonte vem do prefixo da chave (``brazil/...``, ``ucl-<vídeo>/...``, ``3dsp-test/...``);
- ``<braço>/preds_test.npz`` de cada braço que existir (A, B e C de cada L, F, F2x, Fp), mais o
  Fm (moda das 12 vistas do F).

A pose de cada recorte é a vista 0 do F, na forma normalizada (13 articulações centradas e em
escala unitária), dentro e fora do teste, para que as fontes sejam comparadas com a mesma régua.
O k-means roda nas poses do teste, com K entre 3 e 6 escolhido pela silhueta (fixado antes dos
resultados). As poses de fora vão para o centroide mais próximo. O t-SNE (perplexidade 30,
semente 0) junta as poses do teste com até 2.000 de fora, sorteadas.

Uso (no Mac):
    python scripts/pseudolabels/cluster_poses.py --run-dir runs/<run> --seed 1 \\
        --out-dir runs/<run>/agrupamento
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from football_orient_pose.pseudolabels.density import pose_mode
from football_orient_pose.pseudolabels.scoring import joint_hits
from football_orient_pose.pseudolabels.shape import normalized_shape
from football_orient_pose.utils.keypoint_mapping import derive_h3wb_centers

KS = (3, 4, 5, 6)
TSNE_MAX_EXTERNAL = 2000
TSNE_PERPLEXITY = 30
TEST_SOURCE = "3DSP (teste)"
ARMS = ("L50/A", "L50/B", "L50/C", "L150/A", "L150/B", "L150/C", "F", "F2x", "Fp")


def source_of(key: str) -> str:
    """Fonte de um recorte de fora, pelo prefixo da chave."""
    prefix = key.split("/", 1)[0]
    if prefix == "brazil":
        return "Brasil"
    if prefix.startswith("ucl"):
        return "UCL"
    if prefix == "3dsp-test":
        return "3DSP (data/test)"
    return prefix


def view0_pose(views: np.ndarray) -> np.ndarray:
    return derive_h3wb_centers(np.asarray(views)[:, 0, :, :2].astype(np.float64))


def choose_k(x: np.ndarray, ks: tuple[int, ...] = KS, seed: int = 0):
    """k-means para cada K e a silhueta de cada um; devolve o de maior silhueta."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    fits = {k: KMeans(k, n_init=10, random_state=seed).fit(x) for k in ks}
    sil = {k: float(silhouette_score(x, fits[k].labels_)) for k in ks}
    best = max(ks, key=lambda k: sil[k])
    return fits[best], sil


def medoids(x: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> list[int]:
    """Índice do recorte mais próximo do centroide de cada grupo."""
    out = []
    for c, mu in enumerate(centers):
        idx = np.flatnonzero(labels == c)
        out.append(int(idx[np.argmin(((x[idx] - mu) ** 2).sum(1))]))
    return out


def align(pred_npz: Path, clip_id: np.ndarray, frame_idx: np.ndarray) -> np.ndarray:
    """Predições de um braço na ordem dos recortes de ``views_test``."""
    z = np.load(pred_npz)
    pos = {(str(c), int(f)): i for i, (c, f) in enumerate(zip(z["clip_id"], z["frame_idx"]))}
    try:
        order = [pos[(str(c), int(f))] for c, f in zip(clip_id, frame_idx)]
    except KeyError as e:
        raise ValueError(f"{pred_npz}: falta o recorte {e} do views_test") from None
    return z["pred"][order]


def pck_by_cluster(pred: np.ndarray, gt: np.ndarray, labels: np.ndarray,
                   n_clusters: int) -> list[float]:
    """PCK@0,2 (as 17 articulações) dentro de cada grupo."""
    hits = joint_hits(pred, gt, 0.2, "width")
    return [float(np.nanmean(hits[labels == c])) for c in range(n_clusters)]


def source_shares(labels: np.ndarray, sources: list[str], n_clusters: int) -> dict:
    """Para cada fonte, a fração dos recortes dela que cai em cada grupo."""
    src = np.asarray(sources)
    return {s: [float((labels[src == s] == c).mean()) for c in range(n_clusters)]
            for s in dict.fromkeys(sources)}


def analyze(run_seed: Path, seed: int = 0) -> tuple[dict, dict]:
    """Números do agrupamento e o que o t-SNE precisa."""
    vt = np.load(run_seed / "F" / "views_test.npz")
    if not bool(vt["has_gt"]):
        raise ValueError("views_test.npz sem gabarito")
    gt, clip_id, frame_idx = vt["gt"].astype(np.float64), vt["clip_id"], vt["frame_idx"]
    x = normalized_shape(view0_pose(vt["views"]))
    km, sil = choose_k(x, seed=seed)
    labels, k = km.labels_, km.n_clusters

    preds = {"Fm": pose_mode(vt["views"])}
    for arm in ARMS:
        f = run_seed / arm / "preds_test.npz"
        if f.exists():
            preds[arm.replace("/", "-")] = align(f, clip_id, frame_idx)
    pck = {arm: pck_by_cluster(p, gt, labels, k) for arm, p in preds.items()}
    pck_all = {arm: float(np.nanmean(joint_hits(p, gt, 0.2, "width")))
               for arm, p in preds.items()}

    ext_file = run_seed / "Fp" / "views_external.npz"
    sources = [TEST_SOURCE] * len(x)
    x_ext = np.zeros((0, x.shape[1]))
    ext_keys: list[str] = []
    if ext_file.exists():
        ve = np.load(ext_file)
        x_ext = normalized_shape(view0_pose(ve["views"]))
        ext_keys = [str(key) for key in ve["key"]]
        sources += [source_of(key) for key in ext_keys]
    all_labels = np.concatenate([labels, km.predict(x_ext) if len(x_ext) else []]).astype(int)

    med = medoids(x, labels, km.cluster_centers_)
    keys = vt["key"].astype(str) if "key" in vt.files else np.array(
        [f"{c}/{int(f):03d}" for c, f in zip(clip_id, frame_idx)])
    result = {
        "k": int(k), "silhouette": {str(kk): v for kk, v in sil.items()},
        "n_test": len(x), "n_external": len(x_ext),
        "sizes": [int((labels == c).sum()) for c in range(k)],
        "medoid_keys": [str(keys[i]) for i in med],
        "pck_by_cluster": pck, "pck_all": pck_all,
        "source_shares": source_shares(all_labels, sources, k),
        "source_counts": {s: sources.count(s) for s in dict.fromkeys(sources)},
        "centers": km.cluster_centers_.tolist(),
    }
    tsne_input = {"x": x, "x_ext": x_ext, "labels": all_labels, "sources": sources}
    return result, tsne_input


def tsne_embed(d: dict, seed: int = 0, max_external: int = TSNE_MAX_EXTERNAL,
               perplexity: float = TSNE_PERPLEXITY) -> dict:
    """t-SNE das poses do teste com até ``max_external`` de fora, sorteadas."""
    from sklearn.manifold import TSNE

    n_test = len(d["x"])
    ext_idx = np.arange(len(d["x_ext"]))
    if len(ext_idx) > max_external:
        ext_idx = np.sort(np.random.default_rng(seed).choice(ext_idx, max_external, False))
    pts = np.concatenate([d["x"], d["x_ext"][ext_idx]])
    keep = np.concatenate([np.arange(n_test), n_test + ext_idx])
    emb = TSNE(2, perplexity=min(perplexity, (len(pts) - 1) / 3), init="pca",
               random_state=seed).fit_transform(pts)
    return {"emb": emb, "labels": d["labels"][keep],
            "sources": [d["sources"][i] for i in keep]}


def plot_tsne(t: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    emb, labels, src = t["emb"], t["labels"], np.asarray(t["sources"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for s in dict.fromkeys(t["sources"]):
        m = src == s
        axes[0].scatter(emb[m, 0], emb[m, 1], s=4, alpha=0.6, label=f"{s} ({m.sum()})")
    axes[0].legend(markerscale=3, fontsize=8)
    axes[0].set_title("Fonte do recorte")
    for c in np.unique(labels):
        m = labels == c
        axes[1].scatter(emb[m, 0], emb[m, 1], s=4, alpha=0.6, label=f"grupo {c}")
    axes[1].legend(markerscale=3, fontsize=8)
    axes[1].set_title("Grupo do k-means")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(r: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "clusters.json", out_dir / "clusters.md"]
    paths[0].write_text(json.dumps(r, indent=2))
    k = r["k"]
    sil = "; ".join(f"K = {kk}: {v:.3f}" for kk, v in r["silhouette"].items())
    head = " | ".join(f"grupo {c}" for c in range(k))
    sep = "|---" * (k + 2) + "|"
    lines = ["# Agrupamento das poses do teste", "",
             f"K = {k}, pela silhueta ({sil}). {r['n_test']} poses do teste, "
             f"{r['n_external']} de fora.", "",
             "Recorte mais próximo do centroide: "
             + "; ".join(f"grupo {c}: `{m}`" for c, m in enumerate(r["medoid_keys"])), "",
             "## PCK@0,2 por grupo (%)", "", f"| braço | todos | {head} |", sep,
             f"| recortes | {r['n_test']} | " + " | ".join(map(str, r["sizes"])) + " |"]
    for arm, v in r["pck_by_cluster"].items():
        lines.append(f"| {arm} | {100 * r['pck_all'][arm]:.2f} | "
                     + " | ".join(f"{100 * p:.2f}" for p in v) + " |")
    lines += ["", "## Participação de cada fonte nos grupos (%)", "",
              f"| fonte | recortes | {head} |", sep]
    for s, v in r["source_shares"].items():
        lines.append(f"| {s} | {r['source_counts'][s]} | "
                     + " | ".join(f"{100 * p:.1f}" for p in v) + " |")
    lines.append("")
    paths[1].write_text("\n".join(lines))
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1, help="Semente da campanha (pasta seed_<s>)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--no-tsne", action="store_true")
    args = p.parse_args(argv)

    r, tin = analyze(args.run_dir / f"seed_{args.seed}")
    paths = write_report(r, args.out_dir)
    if not args.no_tsne:
        t = tsne_embed(tin)
        paths.append(args.out_dir / "tsne_fontes.png")
        plot_tsne(t, paths[-1])
        np.savez(args.out_dir / "tsne.npz", emb=t["emb"], labels=t["labels"],
                 sources=np.array(t["sources"]))
    for path in paths:
        print(f"→ {path}")


if __name__ == "__main__":
    main()
