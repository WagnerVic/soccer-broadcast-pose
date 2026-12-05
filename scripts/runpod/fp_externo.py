#!/usr/bin/env python
"""Braço Fp com os recortes de fora: Brasil, os compactos da UCL e o teste do 3DSP.

Faz o que o notebook ``06_brasil_Fp`` faz, com mais fontes de recortes: os da UCL chegam
como um ``.tar`` por vídeo (extraídos à parte, no Colab, com ``extract_video_crops.py``) e são
abertos no disco da máquina, num caminho fixo, porque o caminho entra na assinatura da
retomada do ``run_arms``. O notebook do Colab fica como está.

Com ``--so-comparacao``, só refaz a comparação final (depois do B e do C).

Uso (no pod, chamado pelo controle_runpod.py):
    python scripts/runpod/fp_externo.py --repo /content/football-orient-pose --ref <tag> \\
        --run 20261205_runpod_1semente --fp-reference F \\
        --tars /content/drive/MyDrive/amns-colab/crops_novos
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

CROPS_BRAZIL = Path("/content/crops_brazil")   # o mesmo caminho do notebook 06
CROPS_UCL = Path("/content/crops_ucl")


def untar_once(tar: Path, dst_root: Path) -> Path:
    """Abre ``<video>.tar`` em ``dst_root/<video>``; pula se já aberto inteiro.

    O ``.tar`` guarda a pasta ``<video>/`` da extração, com o ``extraction.json``. Abre numa
    pasta temporária e renomeia no fim: o ``extraction.json`` só aparece com tudo aberto.
    """
    name = tar.name.removesuffix(".tar")
    dst = dst_root / name
    if (dst / "extraction.json").exists():
        print(f"{name}: já aberto em {dst}")
        return dst
    tmp = dst_root / f".{name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(dst, ignore_errors=True)
    tmp.mkdir(parents=True)
    with tarfile.open(tar) as t:
        t.extractall(tmp, filter="data")
    if not (tmp / name / "extraction.json").exists():
        raise RuntimeError(f"{tar} não tem {name}/extraction.json: extração incompleta?")
    (tmp / name).rename(dst)
    tmp.rmdir()
    print(f"{name}: {sum(1 for _ in dst.rglob('*.jpg'))} recortes em {dst}")
    return dst


def external_specs(brazil: Path, ucl_dirs: list[Path], test_dir: str) -> list[str]:
    """``prefixo=pasta`` de cada fonte, na ordem: Brasil, UCL (por nome), teste do 3DSP."""
    ucl = [f"ucl-{d.name.removeprefix('ucl_').replace('_', '-')}={d}"
           for d in sorted(ucl_dirs, key=lambda d: d.name)]
    return [f"brazil={brazil}", *ucl, f"3dsp-test={test_dir}"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--fp-reference", choices=["F", "F2x"], default="F")
    p.add_argument("--tars", type=Path, required=True, help="pasta com um .tar por vídeo")
    p.add_argument("--so-comparacao", action="store_true")
    args = p.parse_args(argv)

    os.chdir(args.repo)
    sys.path.insert(0, str(args.repo / "scripts" / "colab"))
    from nb import campaign, copy_crops, require_environment_ok, run_arms_args, sh

    sh("bash scripts/colab/prepare.sh")
    py = f"{args.repo}/.venv-mmpose/bin/python"
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True,
                            text=True).stdout.strip()
    os.environ["GIT_COMMIT"] = commit[:7]
    venv = (args.repo / ".venv-mmpose" / ".colab-ready").read_text().strip()
    require_environment_ok(Path("runs/fm_dfull/ambiente_ok.json"), venv)
    params = campaign(Path("runs") / args.run, args.ref, commit)
    if not Path("runs/fm_dfull/fm_dfull.json").exists():
        raise RuntimeError("falta runs/fm_dfull/fm_dfull.json: rode a Etapa 1 antes")

    if not args.so_comparacao:
        copy_crops(Path("runs/crops/brazil"), CROPS_BRAZIL)
        tars = sorted(args.tars.glob("*.tar"))
        if not tars:
            raise RuntimeError(f"nenhum .tar em {args.tars}")
        CROPS_UCL.mkdir(parents=True, exist_ok=True)
        ucl = [untar_once(t, CROPS_UCL) for t in tars]
        external = " ".join(external_specs(CROPS_BRAZIL, ucl, "data/3dsp/test"))
        arms = "Fp F2x" if args.fp_reference == "F2x" else "Fp"
        calls = [f"{a} --external {external}"
                 for a in run_arms_args(dict(params, seeds_l50_extra=""), arms)]
        for a in calls:
            sh(f"{py} scripts/pseudolabels/run_arms.py {a} --dry-run")
        for a in calls:
            sh(f"{py} scripts/pseudolabels/run_arms.py {a}")

    out = Path("runs") / args.run / "comparacao"
    sh(f"{py} scripts/pseudolabels/compare_arms.py --run-dir runs/{args.run} "
       f"--budgets {params['budgets']} --fm-dfull runs/fm_dfull/fm_dfull.json "
       f"--fp-reference {args.fp_reference} --out-dir {out}")
    for md in sorted(out.glob("*.md")):
        print(f"--- {md.name}\n{md.read_text()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
