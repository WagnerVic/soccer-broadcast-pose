#!/usr/bin/env python
"""Forma do corpo por quadro inteiro e BIC da mistura, contra a anotação escondida do pool.

Complementa o ``analyze_pseudolabels.py`` (que mede os sinais por articulação). A partir de
``seed_<s>/L<L>/A/views_pool.npz``, sem ver a anotação para calcular nenhum sinal:

0. **Posição, sem seleção.** Em todos os recortes do pool, o PCK@0,2 e o erro (px) de quatro
   posições tiradas das 12 predições: a da imagem original, a média, a mediana (por coordenada) e
   a moda (mean-shift). Responde "por que a moda e não a média?".
1. **Forma por quadro.** Para o rótulo da regra fixa (vista 0) e o da regra proposta (moda), quatro
   sinais por quadro, todos "maior = mais confiável":
   - ``shape_gmm``: log-verossimilhança da forma normalizada sob a mistura de gaussianas (k pelo
     BIC) ajustada nas próprias predições do pool;
   - ``shape_pca``: menos o resíduo total da reconstrução por PCA (99% da variância);
   - ``confidence``: confiança média das 13 articulações previstas na imagem original;
   - ``dispersion``: menos a distância média (px) das 12 predições ao rótulo.
   A anotação só dá a nota. Quadro bom = PCK@0,2 do quadro ≥ 0,5 (fixado antes dos resultados).
   Para cada sinal: AUROC (bom × ruim), correlação de Spearman com o PCK do quadro e o PCK médio
   do pool antes e depois de descartar os 10% de quadros com o pior sinal. O descarte pelo próprio
   gabarito (``oracle``) dá o melhor possível.
2. **BIC da mistura.** Com as mesmas variáveis da regra proposta (−log da dispersão em torno da
   moda e confiança, acima do piso), o BIC de k = 1, 2 e 3 por articulação e o k que ele escolhe.

Uso (no Mac, só numpy e scikit-learn):
    python scripts/pseudolabels/analyze_unsupervised.py --run-dir runs/<run> --data-dir data \\
        --seeds 1 --out-dir runs/<run>/analise_nao_sup
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from analyze_pseudolabels import load_hidden_gt

from football_orient_pose.pseudolabels import shape as SH
from football_orient_pose.pseudolabels.density import dispersion, pose_mode
from football_orient_pose.pseudolabels.quality import auroc
from football_orient_pose.pseudolabels.scoring import joint_errors, joint_hits
from football_orient_pose.pseudolabels.selection import (
    confidence_floor,
    fit_mixtures,
    ludwig_stability,
    mixture_features,
    view0_confidence,
)
from football_orient_pose.utils.keypoint_mapping import (
    H3WB17_NAMES,
    H3WB_PREDICTED_IDS,
    derive_h3wb_centers,
)

GOOD_FRAME = 0.5  # quadro bom: PCK@0,2 do quadro ≥ 0,5
DROP = 0.10  # com/sem: descartar os 10% de quadros com o pior sinal
BIC_KS = (1, 2, 3)
SIGNALS = ("shape_gmm", "shape_pca", "confidence", "dispersion")


# ── posição ──────────────────────────────────────────────────────────────────────────────────


def label_poses(views: np.ndarray) -> dict[str, np.ndarray]:
    """As quatro posições tiradas das 12 predições, (N, 17, 2) cada; derivadas pela fórmula."""
    xy = np.asarray(views, dtype=np.float64)[..., :2]
    return {"view0": derive_h3wb_centers(xy[:, 0]),
            "mean": derive_h3wb_centers(xy.mean(1)),
            "median": derive_h3wb_centers(np.median(xy, axis=1)),
            "mode": pose_mode(views).astype(np.float64)}


def label_comparison(views: np.ndarray, gt: np.ndarray) -> dict[str, dict[str, float]]:
    """PCK@0,2 (17 articulações) e erro (px, nas 13 previstas) de cada posição, sem seleção."""
    out = {}
    for name, pose in label_poses(views).items():
        err = joint_errors(pose, gt)[:, H3WB_PREDICTED_IDS]
        out[name] = {"pck_02": float(np.nanmean(joint_hits(pose, gt, 0.2, "width"))),
                     "error_px_mean": float(err.mean()),
                     "error_px_median": float(np.median(err))}
    return out


# ── forma por quadro ─────────────────────────────────────────────────────────────────────────


def label_and_spread(views: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Rótulo (N, 17, 2) e dispersão das 12 predições em torno dele (N, 17), em px²."""
    if label == "view0":
        return (derive_h3wb_centers(views[:, 0, :, :2].astype(np.float64)),
                ludwig_stability(views))
    if label == "mode":
        mode = pose_mode(views).astype(np.float64)
        return mode, dispersion(views, mode).astype(np.float64)
    raise ValueError(f"rótulo desconhecido: {label}")


def frame_signals(views: np.ndarray, pose: np.ndarray, spread: np.ndarray, seed: int = 0,
                  shape_ks: tuple[int, ...] = (1, 2, 4, 6)) -> dict[str, np.ndarray]:
    """Os quatro sinais por quadro, (N,) cada, "maior = mais confiável"."""
    ids = H3WB_PREDICTED_IDS
    x = SH.normalized_shape(pose)
    gm = SH.fit_shape_gmm(x, ks=shape_ks, seed=seed)
    mu, comps = SH.pca_fit(x)
    res = SH.pca_residual(x, mu, comps)[:, ids]
    return {
        "shape_gmm": gm.score_samples(x),
        "shape_pca": -np.sqrt((res**2).sum(1)),
        "confidence": view0_confidence(views)[:, ids].mean(1),
        "dispersion": -np.sqrt(spread[:, ids]).mean(1),
    }


def frame_pck(pose: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """PCK@0,2 de cada quadro (as 17 articulações, como no artigo); NaN se a régua é zero."""
    hits = joint_hits(pose, gt, 0.2, "width")
    out = np.full(len(hits), np.nan)
    ok = ~np.isnan(hits).all(1)
    out[ok] = np.nanmean(hits[ok], axis=1)
    return out


def drop_worst(signal: np.ndarray, pck: np.ndarray, drop: float = DROP) -> float:
    """PCK médio dos quadros que sobram ao descartar a fração ``drop`` de pior sinal."""
    n_drop = int(round(drop * len(signal)))
    keep = np.argsort(signal, kind="stable")[n_drop:]
    return float(pck[keep].mean())


def frame_analysis(signals: dict[str, np.ndarray], pck: np.ndarray,
                   good: float = GOOD_FRAME, drop: float = DROP) -> dict:
    """AUROC, Spearman e o com/sem de cada sinal; só os quadros com régua."""
    ok = ~np.isnan(pck)
    pck = pck[ok]
    label = pck >= good
    rows = {}
    for name, s in {**signals, "oracle": pck}.items():
        s = np.asarray(s, dtype=np.float64)[ok] if name != "oracle" else pck
        rows[name] = {
            "auroc": auroc(s, label),
            "spearman": (float(spearmanr(s, pck).statistic) if np.ptp(s) > 0
                         else float("nan")),
            "pck_after_drop": drop_worst(s, pck, drop),
        }
    return {"n_frames": int(ok.sum()), "good_fraction": float(label.mean()),
            "pck_all": float(pck.mean()), "drop": drop, "good_threshold": good,
            "signals": rows}


# ── BIC da mistura ───────────────────────────────────────────────────────────────────────────


def bic_per_joint(views: np.ndarray, seed: int = 0) -> dict[str, dict]:
    """BIC de k = 1, 2, 3 por articulação, com as variáveis e o piso da regra proposta."""
    conf = view0_confidence(views)
    eligible = conf >= confidence_floor(conf)[None]
    _, spread = label_and_spread(views, "mode")
    out = {}
    for j in H3WB_PREDICTED_IDS:
        idx = np.flatnonzero(eligible[:, j])
        z, fits = fit_mixtures(mixture_features(spread[idx, j], conf[idx, j]), seed, BIC_KS)
        bic = {str(k): float(fits[k].bic(z)) for k in BIC_KS}
        out[str(j)] = {"bic": bic, "best_k": int(min(BIC_KS, key=lambda k: bic[str(k)])),
                       "n": len(idx)}
    return out


def analyze_one(views: np.ndarray, gt: np.ndarray, seed: int,
                shape_ks: tuple[int, ...] = (1, 2, 4, 6)) -> dict:
    frame = {}
    for label in ("view0", "mode"):
        pose, spread = label_and_spread(views, label)
        sig = frame_signals(views, pose, spread, seed, shape_ks)
        frame[label] = frame_analysis(sig, frame_pck(pose, gt))
    return {"n_crops": len(views), "labels": label_comparison(views, gt), "frame": frame,
            "bic": bic_per_joint(views, seed)}


# ── saída ────────────────────────────────────────────────────────────────────────────────────


def _name(j: str) -> str:
    return H3WB17_NAMES[int(j)]


def write_report(results: dict[int, dict[int, dict]], out_dir: Path) -> list[Path]:
    """``results[L][semente]``; uma tabela por L e semente (a campanha tem uma semente)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "frame.json", out_dir / "frame.md", out_dir / "bic.md",
             out_dir / "posicao.md"]
    paths[0].write_text(json.dumps({str(b): {str(s): r for s, r in runs.items()}
                                    for b, runs in results.items()}, indent=2))

    lines = ["# Forma do corpo por quadro inteiro", "",
             f"Quadro bom = PCK@0,2 do quadro ≥ {GOOD_FRAME}. Com/sem: PCK médio do pool antes e "
             f"depois de descartar os {100 * DROP:.0f}% de quadros com o pior sinal. "
             "`oracle` descarta pelo gabarito (o melhor possível).", ""]
    for budget, runs in sorted(results.items()):
        for seed, r in sorted(runs.items()):
            for label, fa in r["frame"].items():
                lines += [f"## L = {budget}, semente {seed}, rótulo {label}", "",
                          f"{fa['n_frames']} quadros; {100 * fa['good_fraction']:.1f}% bons; "
                          f"PCK@0,2 de todos = {100 * fa['pck_all']:.2f}%.", "",
                          "| sinal | AUROC | Spearman | PCK sem os piores (%) | ganho (pp) |",
                          "|---|---|---|---|---|"]
                for name, v in fa["signals"].items():
                    gain = 100 * (v["pck_after_drop"] - fa["pck_all"])
                    lines.append(f"| {name} | {v['auroc']:.3f} | {v['spearman']:+.3f} | "
                                 f"{100 * v['pck_after_drop']:.2f} | {gain:+.2f} |")
                lines.append("")
    paths[1].write_text("\n".join(lines))

    lines = ["# BIC da mistura da regra proposta, por articulação", "",
             "Mesmas variáveis da regra (−log da dispersão em torno da moda e confiança, acima do "
             "piso). Menor BIC = melhor; a regra usa k = 2.", ""]
    for budget, runs in sorted(results.items()):
        for seed, r in sorted(runs.items()):
            counts = {k: sum(v["best_k"] == k for v in r["bic"].values()) for k in BIC_KS}
            lines += [f"## L = {budget}, semente {seed}", "",
                      "k escolhido pelo BIC: " + "; ".join(f"k = {k} em {c}"
                                                            for k, c in counts.items()) +
                      f" das {len(r['bic'])} articulações.", "",
                      "| articulação | n | BIC k=1 | BIC k=2 | BIC k=3 | k escolhido | "
                      "BIC(2) − BIC(1) |", "|---|---|---|---|---|---|---|"]
            for j, v in r["bic"].items():
                b = v["bic"]
                lines.append(f"| {_name(j)} | {v['n']} | {b['1']:.1f} | {b['2']:.1f} | "
                             f"{b['3']:.1f} | {v['best_k']} | {b['2'] - b['1']:+.1f} |")
            lines.append("")
    paths[2].write_text("\n".join(lines))

    names = {"view0": "original", "mean": "média", "median": "mediana", "mode": "moda"}
    lines = ["# Posição do pseudo-rótulo, sem seleção (todos os recortes do pool)", "",
             "PCK@0,2 nas 17 articulações; erro nas 13 previstas.", ""]
    for budget, runs in sorted(results.items()):
        for seed, r in sorted(runs.items()):
            lines += [f"## L = {budget}, semente {seed}", "",
                      "| posição | PCK@0,2 (%) | erro médio (px) | erro mediano (px) |",
                      "|---|---|---|---|"]
            for name, v in r["labels"].items():
                lines.append(f"| {names[name]} | {100 * v['pck_02']:.2f} | "
                             f"{v['error_px_mean']:.2f} | {v['error_px_median']:.2f} |")
            lines.append("")
    paths[3].write_text("\n".join(lines))
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"),
                   help="Pasta com train/<clipe>/posture (no Mac: data)")
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--budgets", type=int, nargs="+", default=[50, 150])
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)

    results: dict[int, dict[int, dict]] = {}
    for budget in args.budgets:
        for seed in args.seeds:
            z = np.load(args.run_dir / f"seed_{seed}" / f"L{budget}" / "A" / "views_pool.npz")
            gt = load_hidden_gt(z["key"].tolist(), args.data_dir)
            print(f"L={budget} semente {seed}: {len(gt)} recortes", flush=True)
            results.setdefault(budget, {})[seed] = analyze_one(z["views"], gt, seed)
    for path in write_report(results, args.out_dir):
        print(f"→ {path}")


if __name__ == "__main__":
    main()
