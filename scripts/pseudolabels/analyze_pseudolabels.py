#!/usr/bin/env python
"""Análise dos pseudo-rótulos do braço A no conjunto sem anotação e o portão antes de B e C.

A anotação escondida só dá a nota; nenhuma regra a vê. Para cada semente e orçamento L, a partir
de ``seed_<s>/L<L>/A/views_pool.npz``:

1. Grade de ingredientes: rótulo (vista 0 ou moda) × ordenação (estabilidade, confiança ou as
   duas) × quantidade (60% fixo ou mistura) → precisão, acertos, fração mantida e erro.
2. AUROC por articulação de cada sinal para separar acerto de erro: estabilidade contra a vista 0,
   dispersão em torno da moda, confiança, resíduo de PCA e resíduo condicional de um GMM da forma.
3. Peso do grupo confiável da mistura contra a taxa real de acerto, por articulação.
4. Portão: a regra por densidade passa se, na média das sementes e em cada L, tiver precisão
   maior que a da regra fixa e pelo menos tantos acertos.

Uso (no Mac, depois de copiar os npz da 4090):
    python scripts/pseudolabels/analyze_pseudolabels.py --run-dir runs/<run> --data-dir data \\
        --out-dir docs/experiments/pseudolabels/analise_pseudo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from football_orient_pose.pseudolabels import quality as Q
from football_orient_pose.pseudolabels import shape as SH
from football_orient_pose.pseudolabels.density import dispersion, pose_mode
from football_orient_pose.pseudolabels.selection import (
    confidence_floor,
    ludwig_stability,
    select,
    select_density,
    select_fixed_ratio,
    view0_confidence,
)
from football_orient_pose.utils.data_io import load_keypoints_2d
from football_orient_pose.utils.keypoint_mapping import H3WB_PREDICTED_IDS, derive_h3wb_centers

MAIN = "width@0.2"
GRID = [(lab, rk, qt) for lab in ("view0", "mode") for rk in ("stability", "confidence", "both")
        for qt in ("fixed", "mixture")]


def load_hidden_gt(keys: list[str], data_dir: Path) -> np.ndarray:
    out = []
    for k in keys:
        clip, frame = k.split("/")
        out.append(load_keypoints_2d(data_dir / "train" / clip / "posture" / f"{frame}.json"))
    return np.asarray(out, dtype=np.float64)


def analyze_one(views: np.ndarray, gt: np.ndarray, seed: int,
                shape_ks: tuple[int, ...] = (1, 2, 4, 6)) -> dict:
    grid = []
    for lab, rk, qt in GRID:
        sel = select(views, label=lab, ranking=rk, quantity=qt, seed=seed)
        q = Q.pseudo_quality(sel.keypoints, sel.keep, gt)
        grid.append({"label": lab, "ranking": rk, "quantity": qt,
                     **{k: v for k, v in q.items() if not k.startswith("precision_per_joint")}})

    view0 = derive_h3wb_centers(views[:, 0, :, :2].astype(np.float64))
    mode = pose_mode(views)
    conf = view0_confidence(views)
    signals = {"stability_view0": -ludwig_stability(views),
               "dispersion_mode": -dispersion(views, mode).astype(np.float64),
               "confidence": conf}
    auroc = {}
    for name, pred in (("view0", view0), ("mode", mode)):
        x = SH.normalized_shape(pred)
        mu, comps = SH.pca_fit(x)
        gm = SH.fit_shape_gmm(x, ks=shape_ks, seed=seed)
        sig = {**signals, "pca_residual": -SH.pca_residual(x, mu, comps),
               "gmm_residual": -SH.gmm_conditional_residual(x, gm)}
        auroc[name] = Q.signal_auroc(sig, Q.hits_by_criterion(pred, gt)[MAIN])

    fixed, dens = select_fixed_ratio(views), select_density(views, seed=seed)
    return {
        "n_crops": len(views),
        "grid": grid,
        "auroc": auroc,
        "weight_vs_accuracy": Q.weight_vs_accuracy(
            dens.stats["mixture_weight"], Q.hits_by_criterion(mode, gt)[MAIN],
            eligible=conf >= confidence_floor(conf)[None]),
        "bic_best_k": dens.stats["bic_best_k"],
        "fixed_ratio": Q.pseudo_quality(fixed.keypoints, fixed.keep, gt),
        "density": Q.pseudo_quality(dens.keypoints, dens.keep, gt),
    }


def gate(results: dict[int, list[dict]]) -> dict:
    """Veredito por L e geral, com as médias entre sementes."""
    per_budget = {}
    for budget, runs in sorted(results.items()):
        m = {f"{rule} {stat}": float(np.mean([r[rule][f"{stat} {MAIN}"] for r in runs]))
             for rule in ("fixed_ratio", "density") for stat in ("precision", "n_correct")}
        ok = (m["density precision"] > m["fixed_ratio precision"]
              and m["density n_correct"] >= m["fixed_ratio n_correct"])
        per_budget[str(budget)] = {**m, "passes": bool(ok), "n_seeds": len(runs)}
    return {"criterion": MAIN, "per_budget": per_budget,
            "passes": all(v["passes"] for v in per_budget.values())}


def _mean_sd(values: list[float]) -> str:
    v = np.asarray(values, dtype=np.float64)
    return f"{v.mean():.4f} ± {v.std(ddof=1) if len(v) > 1 else 0.0:.4f}"


def write_report(results: dict[int, list[dict]], verdict: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "analysis.json", out_dir / "grid.md", out_dir / "auroc.md",
             out_dir / "gate.md"]
    paths[0].write_text(json.dumps({"by_budget": {str(k): v for k, v in results.items()},
                                    "gate": verdict}, indent=2))

    lines = ["# Grade de ingredientes (média ± desvio entre sementes)", ""]
    for budget, runs in sorted(results.items()):
        lines += [f"## L = {budget}", "",
                  f"| rótulo | ordenação | quantidade | mantidas | precisão {MAIN} | "
                  f"acertos {MAIN} | precisão diagonal@0.1 | erro (px) |",
                  "|---|---|---|---|---|---|---|---|"]
        for i, (lab, rk, qt) in enumerate(GRID):
            cells = [r["grid"][i] for r in runs]
            lines.append(
                f"| {lab} | {rk} | {qt} | {_mean_sd([c['kept_fraction'] for c in cells])} | "
                f"{_mean_sd([c[f'precision {MAIN}'] for c in cells])} | "
                f"{_mean_sd([c[f'n_correct {MAIN}'] for c in cells])} | "
                f"{_mean_sd([c['precision diagonal@0.1'] for c in cells])} | "
                f"{_mean_sd([c['error_px'] for c in cells])} |")
        lines.append("")
    paths[1].write_text("\n".join(lines))

    lines = ["# AUROC por sinal (média das sementes e das articulações previstas)", ""]
    for budget, runs in sorted(results.items()):
        lines += [f"## L = {budget}", "", "| rótulo | sinal | AUROC | pior articulação |",
                  "|---|---|---|---|"]
        for lab in ("view0", "mode"):
            for sig in runs[0]["auroc"][lab]:
                per_j = np.array([[r["auroc"][lab][sig][str(j)] for j in H3WB_PREDICTED_IDS]
                                  for r in runs])
                mj = np.nanmean(per_j, axis=0)
                worst = H3WB_PREDICTED_IDS[int(np.nanargmin(mj))]
                lines.append(f"| {lab} | {sig} | {np.nanmean(mj):.3f} | {worst} "
                             f"({np.nanmin(mj):.3f}) |")
        lines.append("")
    paths[2].write_text("\n".join(lines))

    lines = ["# Portão da regra por densidade", "",
             f"Critério: precisão ({MAIN}) da regra por densidade maior que a da regra fixa e pelo "
             "menos tantos acertos, na média das sementes, em cada L.", "",
             "| L | precisão fixa | precisão densidade | acertos fixa | acertos densidade | "
             "passa |",
             "|---|---|---|---|---|---|"]
    for budget, v in verdict["per_budget"].items():
        lines.append(f"| {budget} | {v['fixed_ratio precision']:.4f} | "
                     f"{v['density precision']:.4f} | {v['fixed_ratio n_correct']:.1f} | "
                     f"{v['density n_correct']:.1f} | {'sim' if v['passes'] else 'não'} |")
    lines += ["", f"**Veredito: {'passa' if verdict['passes'] else 'não passa'}.**", ""]
    paths[3].write_text("\n".join(lines))
    return paths


def seed_budget_pairs(seeds: list[int], budgets: list[int],
                      extra_seeds: list[int]) -> list[tuple[int, int]]:
    """``(L, semente)`` a analisar. As sementes extras só existem no menor L: a decisão de
    acrescentar sementes vem da variação do A nesse L, e o maior fica com as da campanha."""
    smaller = min(budgets)
    return [(b, s) for b in budgets for s in seeds + (extra_seeds if b == smaller else [])]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data/3dsp"))
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--budgets", type=int, nargs="+", default=[50, 150])
    p.add_argument("--extra-seeds", type=int, nargs="*", default=[],
                   help="Sementes que só existem no menor orçamento (por exemplo, 6 7 8)")
    p.add_argument("--out-dir", type=Path,
                   default=Path("docs/experiments/pseudolabels/analise_pseudo"))
    args = p.parse_args()

    results: dict[int, list[dict]] = {}
    for budget, seed in seed_budget_pairs(args.seeds, args.budgets, args.extra_seeds):
        z = np.load(args.run_dir / f"seed_{seed}" / f"L{budget}" / "A" / "views_pool.npz")
        gt = load_hidden_gt(z["key"].tolist(), args.data_dir)
        print(f"L={budget} semente {seed}: {len(gt)} recortes", flush=True)
        results.setdefault(budget, []).append(analyze_one(z["views"], gt, seed))
    verdict = gate(results)
    for path in write_report(results, verdict, args.out_dir):
        print(f"→ {path}")
    print(f"Portão: {'passa' if verdict['passes'] else 'não passa'}")


if __name__ == "__main__":
    main()
