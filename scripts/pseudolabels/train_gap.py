#!/usr/bin/env python
"""Gap entre treino e teste de cada braço da campanha, como no artigo do WVC.

O artigo mede o *gap* = PCK@0,2 no treino − PCK@0,2 na validação. Aqui o "treino" de cada braço
são os recortes com rótulo humano que ele viu (os L do manifesto ``labels_L<L>`` para A, B e C; o
``train_full`` para F, F2x e Fp) e o "teste" é o ``preds_test.npz`` que a campanha já gravou.

A predição no treino repete o ``evaluate.py``: uma passada por recorte com a caixa da imagem
inteira, o espelhamento como no config, e os 4 centros derivados recalculados das predições.
Roda no Colab (precisa de MMPose e GPU).

Uso:
    python scripts/pseudolabels/train_gap.py --run-dir runs/20261205_runpod_1semente --seed 1 \\
        --out-dir runs/20261205_runpod_1semente/gap
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from football_orient_pose.evaluation import compute_pck
from football_orient_pose.pseudolabels.manifest import read_manifest
from football_orient_pose.utils.keypoint_mapping import derive_h3wb_centers

CONFIG = "configs/cenario_d.py"


def arm_specs(run_dir: Path, seed: int, budgets: list[int]) -> list[dict]:
    """Cada braço: checkpoint final, manifesto dos rótulos humanos que viu e npz do teste."""
    sd, man = run_dir / f"seed_{seed}", run_dir / "manifests"
    specs = []
    for b in budgets:
        labels = man / f"seed_{seed}" / f"labels_L{b}.json"
        specs.append({"arm": f"A-L{b}", "ckpt": sd / f"L{b}" / "A" / "best_PCK.pth",
                      "train": labels, "test": sd / f"L{b}" / "A" / "preds_test.npz"})
        for arm in ("B", "C"):
            d = sd / f"L{b}" / arm
            specs.append({"arm": f"{arm}-L{b}", "ckpt": d / "finetune" / "best_PCK.pth",
                          "train": labels, "test": d / "preds_test.npz"})
    full = man / "train_full.json"
    for arm, ckpt in (("F", "F"), ("F2x", "F2x"), ("Fp", "Fp/labels")):
        test_dir = sd / arm
        specs.append({"arm": arm, "ckpt": sd / ckpt / "best_PCK.pth", "train": full,
                      "test": test_dir / "preds_test.npz"})
    return specs


def pck(pred: np.ndarray, gt: np.ndarray) -> float:
    """PCK@0,2 do artigo, com os centros derivados das predições (como no ``evaluate.py``)."""
    return float(compute_pck(derive_h3wb_centers(np.asarray(pred, np.float32)[..., :2]),
                             np.asarray(gt, np.float32), threshold=0.2).global_score)


def gap_row(spec: dict, predict) -> dict:
    """``predict(ckpt, img_paths) -> (N, 17, ≥2)``; devolve PCK no treino, no teste e o gap."""
    items, _ = read_manifest(spec["train"])
    gt_train = np.array([it["keypoints"] for it in items], np.float32)
    pred_train = predict(spec["ckpt"], [it["img_path"] for it in items])
    z = np.load(spec["test"])
    test = float(compute_pck(z["pred"], z["gt"], threshold=0.2).global_score)
    train = pck(pred_train, gt_train)
    return {"arm": spec["arm"], "n_train": len(items), "pck_train": train, "pck_test": test,
            "gap_pp": 100 * (train - test)}


def write(rows: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gap.json").write_text(json.dumps(rows, indent=1))
    lines = ["# Gap treino − teste (PCK@0,2)", "",
             "| braço | recortes de treino | PCK treino (%) | PCK teste (%) | gap (pp) |",
             "|---|---|---|---|---|"]
    lines += [f"| {r['arm']} | {r['n_train']} | {100 * r['pck_train']:.2f} | "
              f"{100 * r['pck_test']:.2f} | {r['gap_pp']:+.2f} |" for r in rows]
    path = out_dir / "gap.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def mmpose_predictor(config: str, device: str):
    """Uma passada por recorte, caixa da imagem inteira, espelhamento como no config."""
    import cv2
    from mmpose.apis import inference_topdown, init_model

    def predict(ckpt: Path, img_paths: list[str]) -> np.ndarray:
        model = init_model(config, str(ckpt), device=device)
        out = np.zeros((len(img_paths), 17, 2), np.float32)
        for i, p in enumerate(img_paths):
            img = cv2.imread(p)
            if img is None:
                raise FileNotFoundError(p)
            h, w = img.shape[:2]
            res = inference_topdown(model, img, bboxes=np.array([[0.0, 0.0, float(w), float(h)]]),
                                    bbox_format="xyxy")
            if res and len(res[0].pred_instances.keypoints) > 0:
                out[i] = np.asarray(res[0].pred_instances.keypoints[0], np.float32)
        return out

    return predict


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--budgets", default="50 150")
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)

    specs = arm_specs(args.run_dir, args.seed, [int(b) for b in args.budgets.split()])
    missing = [str(s[k]) for s in specs for k in ("ckpt", "train", "test")
               if not Path(s[k]).exists()]
    if missing:
        sys.exit("ERRO: faltam arquivos da campanha:\n  " + "\n  ".join(missing))
    predict = mmpose_predictor(args.config, args.device)
    rows = []
    for s in specs:
        rows.append(gap_row(s, predict))
        r = rows[-1]
        print(f"{r['arm']:8s} treino {100 * r['pck_train']:6.2f}  teste {100 * r['pck_test']:6.2f}"
              f"  gap {r['gap_pp']:+6.2f} pp  ({r['n_train']} recortes)", flush=True)
    print(write(rows, args.out_dir).read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
