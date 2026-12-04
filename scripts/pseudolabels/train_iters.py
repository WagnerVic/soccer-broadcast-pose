#!/usr/bin/env python
"""Treina o RTMPose-X em iterações a partir de manifestos, escolhendo checkpoints na seleção.

Dois modos:
- ``three_phase``: a receita do D-FULL em 3 fases (30/40/30% das iterações, congelamento 4/2/1).
  A fase 3 roda sempre; o modelo final é o melhor entre a fase 2 e a 3 pelo PCK@0,2 na seleção.
- ``finetune``: uma fase com o otimizador e o congelamento da fase 3 (o ajuste de 250 iterações
  com os L rótulos).

Cada fase guarda o checkpoint de maior PCK@0,2 na seleção durante o treino. A escolha entre
fases usa o ``evaluate.py`` na seleção (caixa real e espelhamento, como no artigo).

Uso (no Docker de fine-tuning):
    python scripts/pseudolabels/train_iters.py --mode three_phase \\
        --train-manifest runs/<run>/manifests/seed_1/labels_L50.json \\
        --selection-manifest runs/<run>/manifests/selection.json \\
        --work-dir runs/<run>/seed_1/L50/A --seed 1

Saída: ``<work-dir>/fase*/`` (checkpoints e logs), ``<work-dir>/best_PCK.pth`` (o final) e
``<work-dir>/selection.json`` (PCK na seleção por fase, a curva de validação e a escolha).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "src"))

from football_orient_pose.pseudolabels import recipe as R


def phase_plan(mode: str, iters: int) -> list[dict]:
    """Fases a treinar: número, iterações, estágios congelados, fase do otimizador e validação."""
    if mode == "finetune":
        return [dict(phase=1, iters=iters, frozen=R.FROZEN_STAGES[R.FINETUNE_PHASE - 1],
                     optim_phase=R.FINETUNE_PHASE, val_interval=R.FINETUNE_VAL_INTERVAL)]
    return [dict(phase=i, iters=n, frozen=f, optim_phase=i, val_interval=R.VAL_INTERVAL)
            for i, (n, f) in enumerate(zip(R.phase_iters(iters), R.FROZEN_STAGES), start=1)]


def run_phases(plan: list[dict], load_from: str, train_fn, eval_fn) -> dict:
    """Treina as fases em sequência, cada uma partindo do melhor checkpoint da anterior.

    ``train_fn(fase, load_from) → checkpoint`` e ``eval_fn(checkpoint, fase) → PCK na seleção``.
    """
    phases = []
    for ph in plan:
        best = train_fn(ph, load_from)
        phases.append({**ph, "load_from": load_from, "best": best,
                       "pck_selection": eval_fn(best, ph)})
        load_from = best
    if len(phases) == 1:
        final = phases[0]
    else:
        final = phases[R.choose_final(phases[1]["pck_selection"], phases[2]["pck_selection"]) - 1]
    return {"phases": phases, "final_phase": final["phase"], "final_checkpoint": final["best"]}


def read_curve(work_dir: Path) -> list[list[float]]:
    """Pontos (iteração, PCK) da validação durante o treino, do ``scalars.json`` do MMEngine."""
    curve = []
    for path in sorted(work_dir.glob("*/vis_data/scalars.json")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "PCK" in row:
                curve.append([row.get("step"), row["PCK"]])
    return curve


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["three_phase", "finetune"], default="three_phase")
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--selection-manifest", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--iters", type=int, default=None,
                   help=f"Total (padrão {R.TOTAL_ITERS}; {R.FINETUNE_ITERS} no finetune)")
    p.add_argument("--load-from", default=None, help="Padrão: os pesos Body7 do config")
    p.add_argument("--config", default="configs/cenario_d.py")
    p.add_argument("--batch-size", type=int, default=R.BATCH_SIZE)
    p.add_argument("--data-dir", type=Path, default=Path("data/3dsp"))
    p.add_argument("--split-config", type=Path, default=Path("configs/split_selection.json"))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    from mmpose.utils import register_all_modules

    register_all_modules()
    import torch

    if not torch.cuda.is_available():
        sys.exit("ERRO: nenhuma GPU CUDA disponível.")
    sys.path.insert(0, str(ROOT / "scripts/training"))
    sys.path.insert(0, str(ROOT / "scripts/evaluation"))
    from evaluate import run_evaluation
    from mmengine.config import Config
    from train import _build_runner, _build_tl_optim_override, _find_best_checkpoint

    import football_orient_pose.pseudolabels.dataset  # noqa: F401  (registra o dataset)

    cfg = Config.fromfile(args.config)
    iters = args.iters or (R.FINETUNE_ITERS if args.mode == "finetune" else R.TOTAL_ITERS)
    load_from = args.load_from or cfg.COCO_CHECKPOINT
    args.work_dir.mkdir(parents=True, exist_ok=True)

    def train_fn(ph: dict, load: str) -> str:
        wd = args.work_dir / f"fase{ph['phase']}"
        overrides = R.phase_overrides(
            iters=ph["iters"], frozen_stages=ph["frozen"], load_from=load, work_dir=str(wd),
            train_manifest=str(args.train_manifest),
            selection_manifest=str(args.selection_manifest),
            train_pipeline=cfg.train_pipeline, val_pipeline=cfg.val_pipeline,
            optim_wrapper=_build_tl_optim_override(ph["optim_phase"]),
            batch_size=args.batch_size, val_interval=ph["val_interval"],
        )
        print(f"\n[fase {ph['phase']}] {ph['iters']} it, frozen_stages={ph['frozen']}, "
              f"load_from={load}", flush=True)
        runner = _build_runner(args.config, overrides, args.seed)
        runner.train()
        del runner
        torch.cuda.empty_cache()
        return _find_best_checkpoint(str(wd))

    def eval_fn(ckpt: str, ph: dict) -> float:
        res = run_evaluation(
            checkpoint_path=ckpt, config_path=args.config, split="selection",
            data_dir=args.data_dir, split_config=args.split_config,
            output_dir=args.work_dir / "phase_eval" / f"fase{ph['phase']}", device="cuda")
        return float(res["pck_02"])

    result = run_phases(phase_plan(args.mode, iters), load_from, train_fn, eval_fn)
    for ph in result["phases"]:
        ph["curve"] = read_curve(args.work_dir / f"fase{ph['phase']}")
    dest = args.work_dir / "best_PCK.pth"
    shutil.copy2(result["final_checkpoint"], dest)
    record = {"mode": args.mode, "seed": args.seed, "iters": iters,
              "train_manifest": str(args.train_manifest), "batch_size": args.batch_size,
              "git_commit": os.environ.get("GIT_COMMIT", "unknown"), **result}
    (args.work_dir / "selection.json").write_text(json.dumps(record, indent=2))
    print(f"\nfinal: fase {result['final_phase']} → {dest}")


if __name__ == "__main__":
    main()
