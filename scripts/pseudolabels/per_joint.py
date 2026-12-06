#!/usr/bin/env python
"""PCK@0,2 por articulação de cada braço e o ganho por articulação entre braços, no teste.

Lê só os ``preds_test.npz`` que a campanha gravou (sem rodar modelo). A régua é a do artigo: o
acerto de cada articulação vem do ``joint_hits`` (largura do tronco, limiar 0,2), igual ao
``compute_pck``. São reportadas as 13 articulações que o modelo prevê; os 4 centros derivados
(0, 7, 8, 9) são médias de outras e ficam de fora. Os grupos juntam esquerda e direita.

O ganho de ``x − y`` numa articulação é a diferença dos PCK, com o IC de 95% do bootstrap dos
clipes (os mesmos clipes reamostrados nos dois braços). Com uma semente, o IC cobre só a
incerteza do teste, não a do sorteio dos rótulos.

Uso:
    python scripts/pseudolabels/per_joint.py --run-dir runs/20261205_runpod_1semente --seed 1 \\
        --out-dir runs/20261205_runpod_1semente/por_articulacao
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from football_orient_pose.pseudolabels.scoring import joint_hits
from football_orient_pose.pseudolabels.stats import bootstrap_clips
from football_orient_pose.utils.keypoint_mapping import H3WB_PREDICTED_IDS

JOINT_PT = {1: "quadril esq.", 2: "joelho esq.", 3: "tornozelo esq.", 4: "quadril dir.",
            5: "joelho dir.", 6: "tornozelo dir.", 10: "cabeça", 11: "ombro dir.",
            12: "cotovelo dir.", 13: "punho dir.", 14: "ombro esq.", 15: "cotovelo esq.",
            16: "punho esq."}
GROUPS = {"cabeça": [10], "ombro": [11, 14], "cotovelo": [12, 15], "punho": [13, 16],
          "quadril": [1, 4], "joelho": [2, 5], "tornozelo": [3, 6]}
COMPARISONS = [("B-L50", "A-L50"), ("C-L50", "A-L50"), ("C-L50", "B-L50"),
               ("B-L150", "A-L150"), ("C-L150", "A-L150"), ("C-L150", "B-L150"),
               ("F2x", "F"), ("Fp", "F2x"), ("Fp", "F")]


def arm_tests(run_dir: Path, seed: int, budgets: list[int]) -> dict[str, Path]:
    """Nome do braço → ``preds_test.npz`` dele."""
    sd = run_dir / f"seed_{seed}"
    out = {f"{arm}-L{b}": sd / f"L{b}" / arm / "preds_test.npz"
           for b in budgets for arm in ("A", "B", "C")}
    out.update({arm: sd / arm / "preds_test.npz" for arm in ("F", "F2x", "Fp")})
    return out


def hits_by_clip(pred, gt, clip_ids) -> tuple[list[str], np.ndarray]:
    """Acerto médio por clipe e por articulação, (clipes, 17), na ordem dos clipes."""
    hits = joint_hits(pred, gt, threshold=0.2, ruler="width")
    ids = np.asarray(clip_ids).astype(str)
    order = list(dict.fromkeys(ids.tolist()))
    return order, np.stack([np.nanmean(hits[ids == c], axis=0) for c in order])


def load_arm(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    clips, by_clip = hits_by_clip(z["pred"], z["gt"], z["clip_id"])
    hits = joint_hits(z["pred"], z["gt"], threshold=0.2, ruler="width")
    return {"clips": clips, "by_clip": by_clip, "per_joint": np.nanmean(hits, axis=0),
            "frames": list(zip(np.asarray(z["clip_id"]).astype(str).tolist(),
                               np.asarray(z["frame_idx"]).tolist()))}


def units() -> dict[str, list[int]]:
    """Linhas das tabelas: as 13 articulações previstas e os 7 grupos."""
    out = {JOINT_PT[j]: [j] for j in H3WB_PREDICTED_IDS}
    out.update({f"[{g}]": ids for g, ids in GROUPS.items()})
    return out


def absolute(arms: dict[str, dict]) -> list[dict]:
    rows = []
    for name, a in arms.items():
        row = {"braço": name, "global": float(a["by_clip"].mean())}
        row.update({u: float(a["per_joint"][ids].mean()) for u, ids in units().items()})
        rows.append(row)
    return rows


def gains(arms: dict[str, dict], comparisons=COMPARISONS) -> list[dict]:
    """Ganho ``x − y`` por articulação e por grupo, com o IC dos clipes."""
    rows = []
    for x, y in comparisons:
        ax, ay = arms[x], arms[y]
        if ax["frames"] != ay["frames"]:
            raise ValueError(f"{x} e {y} não têm os mesmos quadros de teste, na mesma ordem")
        for u, ids in {"global": list(range(17)), **units()}.items():
            ci = bootstrap_clips(ax["by_clip"][:, ids].mean(1), ay["by_clip"][:, ids].mean(1))
            rows.append({"comparação": f"{x} − {y}", "unidade": u, "ganho_pp": 100 * ci.mean_diff,
                         "ic_baixo_pp": 100 * ci.low, "ic_alto_pp": 100 * ci.high,
                         "fora_do_zero": bool(ci.low > 0 or ci.high < 0)})
    return rows


def write(abs_rows: list[dict], gain_rows: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "por_articulacao.json").write_text(
        json.dumps({"absoluto": abs_rows, "ganhos": gain_rows}, indent=1, ensure_ascii=False))
    with open(out_dir / "ganhos_por_articulacao.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(gain_rows[0]))
        w.writeheader()
        w.writerows(gain_rows)

    cols = ["global", *units()]
    lines = ["# PCK@0,2 por articulação (teste, uma semente)", "",
             "## PCK de cada braço (%)", "",
             "| braço | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    lines += ["| " + r["braço"] + " | " + " | ".join(f"{100 * r[c]:.1f}" for c in cols) + " |"
              for r in abs_rows]
    lines += ["", "## Ganho por articulação (pp), IC 95% do bootstrap dos clipes", "",
              "`*` = o IC não cruza o zero. Uma semente: o IC não inclui a variação do sorteio "
              "dos rótulos.", ""]
    comps = list(dict.fromkeys(r["comparação"] for r in gain_rows))
    by = {(r["comparação"], r["unidade"]): r for r in gain_rows}
    lines += ["| unidade | " + " | ".join(comps) + " |", "|---" * (len(comps) + 1) + "|"]
    for u in cols:
        cells = []
        for c in comps:
            r = by[(c, u)]
            cells.append(f"{r['ganho_pp']:+.1f} [{r['ic_baixo_pp']:+.1f}, {r['ic_alto_pp']:+.1f}]"
                         + ("*" if r["fora_do_zero"] else ""))
        lines.append(f"| {u} | " + " | ".join(cells) + " |")
    path = out_dir / "por_articulacao.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--budgets", default="50 150")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)

    tests = arm_tests(args.run_dir, args.seed, [int(b) for b in args.budgets.split()])
    missing = [str(t) for t in tests.values() if not t.exists()]
    if missing:
        sys.exit("ERRO: faltam npz de teste:\n  " + "\n  ".join(missing))
    arms = {name: load_arm(t) for name, t in tests.items()}
    comps = [c for c in COMPARISONS if c[0] in arms and c[1] in arms]
    print(write(absolute(arms), gains(arms, comps), args.out_dir).read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
