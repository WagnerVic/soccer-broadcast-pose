#!/usr/bin/env python
"""Moda das 12 predições contra o teste com espelhamento do artigo, em vários modelos pareados.

Para cada modelo recebe dois npz do mesmo conjunto de recortes:
- o do ``evaluate.py --save-predictions`` (a referência: imagem e espelhada combinadas pelo MMPose);
- o do ``predict_views.py`` (as 12 vistas, cada uma numa passada simples).

A moda é calculada por mean-shift nas 13 articulações previstas; as 4 derivadas saem da fórmula
do artigo. O teste t é pareado por modelo (ou por semente) e o intervalo vem do bootstrap dos
clipes sobre a média dos modelos.

Uso:
    python scripts/pseudolabels/test_time_mode.py \\
        --model r1 runs/r1/preds_val.npz runs/r1/views_val.npz \\
        --model r2 runs/r2/preds_val.npz runs/r2/views_val.npz \\
        --pair-by model --name fm_dfull --out-dir docs/experiments/pseudolabels
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from football_orient_pose.pseudolabels.density import pose_mode
from football_orient_pose.pseudolabels.scoring import joint_hits, per_clip_mean, summarize
from football_orient_pose.pseudolabels.stats import bootstrap_clips, paired_t
from football_orient_pose.utils.keypoint_mapping import derive_h3wb_centers

COLUMNS = ["model", "pck_02_ref", "pck_02_mode", "diff_pp", "pck_02_view0",
           "pck_diag_01_ref", "pck_diag_01_mode", "mpjpe_px_ref", "mpjpe_px_mode"]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", nargs=3, action="append", required=True,
                   metavar=("NOME", "PREDS_NPZ", "VIEWS_NPZ"))
    p.add_argument("--pair-by", choices=["model", "seed"], default="model")
    p.add_argument("--name", default="fm")
    p.add_argument("--out-dir", type=Path, default=Path("docs/experiments/pseudolabels"))
    return p.parse_args(argv)


def load_pair(preds_npz: Path, views_npz: Path) -> dict:
    """Lê os dois npz e confere que falam dos mesmos recortes, na mesma ordem."""
    ref, vw = np.load(preds_npz), np.load(views_npz)
    if not bool(ref["flip_test"]):
        raise ValueError(f"{preds_npz}: a referência deveria ter o espelhamento ligado")
    if not bool(vw["has_gt"]):
        raise ValueError(f"{views_npz}: sem gabarito")
    same = (np.array_equal(ref["clip_id"].astype(str), vw["clip_id"].astype(str))
            and np.array_equal(ref["frame_idx"], vw["frame_idx"]))
    if not same or not np.allclose(ref["gt"], vw["gt"], atol=1e-4):
        raise ValueError(f"{preds_npz} e {views_npz} não têm os mesmos recortes na mesma ordem")
    return {"ref": ref["pred"], "views": vw["views"], "gt": ref["gt"],
            "clip_id": ref["clip_id"].astype(str)}


def analyze(models: list[tuple[str, dict]]) -> dict:
    """Métricas por modelo, teste pareado e intervalo por clipe da moda contra a referência."""
    rows, ref_clips, mode_clips = [], [], []
    for name, d in models:
        mode = pose_mode(d["views"])
        view0 = derive_h3wb_centers(d["views"][:, 0, :, :2])
        r, m = summarize(d["ref"], d["gt"]), summarize(mode, d["gt"])
        rows.append({
            "model": name,
            "pck_02_ref": r["pck_02"], "pck_02_mode": m["pck_02"],
            "diff_pp": 100 * (m["pck_02"] - r["pck_02"]),
            "pck_02_view0": summarize(view0, d["gt"])["pck_02"],
            "pck_diag_01_ref": r["pck_diag_01"], "pck_diag_01_mode": m["pck_diag_01"],
            "mpjpe_px_ref": r["mpjpe_px"], "mpjpe_px_mode": m["mpjpe_px"],
        })
        clips, ref_c = per_clip_mean(joint_hits(d["ref"], d["gt"]), d["clip_id"])
        clips_m, mode_c = per_clip_mean(joint_hits(mode, d["gt"]), d["clip_id"])
        if ref_clips and clips != ref_clips[0][0]:
            raise ValueError(f"{name}: clipes diferentes dos outros modelos")
        ref_clips.append((clips, ref_c))
        mode_clips.append((clips_m, mode_c))

    test = paired_t(np.array([r["pck_02_mode"] for r in rows]),
                    np.array([r["pck_02_ref"] for r in rows]))
    ci = bootstrap_clips(np.mean([c for _, c in mode_clips], axis=0),
                         np.mean([c for _, c in ref_clips], axis=0))
    return {"rows": rows, "test": test, "ci": ci}


def write_outputs(result: dict, name: str, pair_by: str, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path, json_path = (out_dir / f"{name}.{ext}" for ext in ("csv", "md", "json"))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in result["rows"]:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    t, ci = result["test"], result["ci"]
    lines = [
        f"# Moda das 12 predições contra o espelhamento do artigo ({name})", "",
        "| modelo | PCK@0,2 ref | PCK@0,2 moda | Δ (pp) | vista 0 | PCK@0,1 diag ref | "
        "PCK@0,1 diag moda | erro ref (px) | erro moda (px) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        lines.append(
            f"| {r['model']} | {100 * r['pck_02_ref']:.2f} | {100 * r['pck_02_mode']:.2f} | "
            f"{r['diff_pp']:+.2f} | {100 * r['pck_02_view0']:.2f} | "
            f"{100 * r['pck_diag_01_ref']:.2f} | {100 * r['pck_diag_01_mode']:.2f} | "
            f"{r['mpjpe_px_ref']:.2f} | {r['mpjpe_px_mode']:.2f} |")
    lines += [
        "",
        f"- t pareado por {pair_by} (n = {t.n}): Δ médio = {100 * t.mean_diff:+.2f} pp, "
        f"t = {t.t:.3f}, p bicaudal = {t.p:.4g} (sem correção; Holm entra na tabela final).",
        f"- Bootstrap dos {ci.n_clips} clipes (média dos modelos): "
        f"Δ = {100 * ci.mean_diff:+.2f} pp, "
        f"IC 95% [{100 * ci.low:+.2f}; {100 * ci.high:+.2f}] pp.",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps({
        "rows": result["rows"], "pair_by": pair_by,
        "paired_t": vars(t), "bootstrap": vars(ci),
    }, indent=2), encoding="utf-8")
    return [csv_path, md_path, json_path]


def main() -> None:
    args = _parse_args()
    models = [(n, load_pair(Path(p), Path(v))) for n, p, v in args.model]
    result = analyze(models)
    for path in write_outputs(result, args.name, args.pair_by, args.out_dir):
        print(f"→ {path}")
    print(Path(args.out_dir, f"{args.name}.md").read_text())


if __name__ == "__main__":
    main()
