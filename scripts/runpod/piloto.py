#!/usr/bin/env python
"""Piloto da Etapa 2 numa semente qualquer: A nos dois orçamentos, F e F2x.

Faz o que o modo "piloto" do notebook ``02_piloto_A_F`` faz, que fixa a semente 1: aqui a
semente vem por argumento, para duas máquinas rodarem a campanha de uma semente ao mesmo tempo,
cada uma com a sua semente e a sua pasta de rodada. Grava o ``campanha.json`` da rodada e, no
fim, confere os pesos do treino contra a máscara dos rótulos (contrato do MMPose).

Uso (chamado pelo controle_runpod.py):
    python scripts/runpod/piloto.py --repo /content/football-orient-pose --ref <tag> \\
        --run 20261205_runpod_semente2 --seed 2
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def pilot_call(run: str, seed: str, budgets: str, iters: int) -> str:
    """Os argumentos do run_arms no piloto (os do notebook 02, com a semente pedida)."""
    return (f"--run-name {run} --iters {iters} --resume --arms A F F2x --seeds {seed} "
            f"--budgets {budgets}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--seed", required=True)
    p.add_argument("--budgets", default="50 150")
    p.add_argument("--iters", type=int, default=7500)
    args = p.parse_args(argv)

    os.chdir(args.repo)
    sys.path.insert(0, str(args.repo / "scripts" / "colab"))
    from nb import campaign, require_environment_ok, sh

    sh("bash scripts/colab/prepare.sh")
    py = f"{args.repo}/.venv-mmpose/bin/python"
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True,
                            text=True).stdout.strip()
    os.environ["GIT_COMMIT"] = commit[:7]
    venv = (args.repo / ".venv-mmpose" / ".colab-ready").read_text().strip()
    require_environment_ok(Path("runs/fm_dfull/ambiente_ok.json"), venv)
    campaign(Path("runs") / args.run, args.ref, commit,
             {"run": args.run, "seeds": args.seed, "budgets": args.budgets,
              "iters": args.iters, "seeds_l50_extra": ""})

    call = pilot_call(args.run, args.seed, args.budgets, args.iters)
    sh(f"{py} scripts/pseudolabels/run_arms.py {call} --dry-run")
    sh(f"{py} scripts/pseudolabels/run_arms.py {call}")

    small = min(args.budgets.split(), key=int)
    sd = f"runs/{args.run}/seed_{args.seed}"
    sh(f"{py} scripts/pseudolabels/check_mmpose_contract.py --checkpoint {sd}/F/best_PCK.pth "
       f"--manifest runs/{args.run}/manifests/seed_{args.seed}/labels_L{small}.json")
    for sel in sorted(Path(sd).glob("**/selection.json")):
        print(f"--- {sel.parent}\n{sel.read_text()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
