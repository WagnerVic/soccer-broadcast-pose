#!/usr/bin/env python
"""Gera os notebooks do Colab em notebooks/colab/, um por etapa das rodadas.

Os notebooks são saída deste script: edite aqui e rode de novo. O teste
tests/colab/test_notebooks.py falha se os .ipynb no repositório divergirem do que ele gera.

Todo notebook tem a mesma abertura: uma célula de parâmetros (tag ``parameters``, que o
papermill substitui) e uma célula de preparo, que monta o Drive se preciso, clona a branch e
roda scripts/colab/prepare.sh. O resto só chama os scripts do repositório.

Uso: python scripts/colab/build_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "colab"

PREPARE = '''\
import os
import subprocess
import sys

REPO = "/content/football-orient-pose"
if not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive  # só no modo à mão; pelo papermill o Drive já está montado
    drive.mount("/content/drive")
if not os.path.isdir(f"{REPO}/.git"):
    subprocess.run(["git", "clone", "-q", "-b", BRANCH,
                    "https://github.com/WagnerVic/soccer-broadcast-pose.git", REPO], check=True)
os.chdir(REPO)
sys.path.insert(0, f"{REPO}/scripts/colab")
from nb import sh

sh(f"BRANCH={BRANCH} bash scripts/colab/prepare.sh")
PY = f"{REPO}/.venv-mmpose/bin/python"
os.environ["GIT_COMMIT"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=True,
                                          capture_output=True, text=True).stdout.strip()
RUN_ARMS = f"{PY} scripts/pseudolabels/run_arms.py"
'''

PRUNE = '''\
# Opcional: apaga os checkpoints de fase dos treinos concluídos (só o best_PCK.pth de cada
# treino é lido adiante). Rode com PODAR = True quando o Drive apertar.
from pathlib import Path

from nb import prune_phase_checkpoints

prune_phase_checkpoints(Path("runs") / RUN, apply=PODAR)
'''


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def _code(text: str, tags: list[str] | None = None) -> dict:
    meta = {"tags": tags} if tags else {}
    return {"cell_type": "code", "execution_count": None, "metadata": meta, "outputs": [],
            "source": _lines(text)}


def _lines(text: str) -> list[str]:
    lines = text.strip("\n").split("\n")
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]]


def _notebook(title: str, intro: str, params: str, body: list[dict]) -> dict:
    cells = [
        _md(f"# {title}\n\n{intro}\n\n"
            "Roda de dois jeitos (ver `docs/colab/`): pelo papermill, lançado do notebook de "
            "controle do MCP, ou à mão com **Executar tudo** numa A100. Rodar de novo depois de "
            "uma queda retoma de onde parou."),
        _code(params, tags=["parameters"]),
        _code(PREPARE),
        *body,
    ]
    return {"cells": cells, "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "A100", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }, "nbformat": 4, "nbformat_minor": 0}


RUN_PARAMS = '''\
BRANCH = "feat/colab-runs"
RUN = "20261205_pseudolabels"   # pasta da rodada em runs/ (a mesma em todas as etapas)
SEEDS = "1 2 3 4 5"
BUDGETS = "50 150"
ITERS = 7500
PODAR = False'''


def stage1() -> dict:
    params = '''\
BRANCH = "feat/colab-runs"
DFULL = "/content/drive/MyDrive/amns-colab/inputs/dfull"   # <seed_N>/cenario_D/best_PCK.pth
OUT = "runs/fm_dfull"'''
    body = [
        _md("## Contrato do MMPose\n\nConfere, com um D-FULL, que o MMPose deste ambiente lê "
            "a máscara e o espelhamento como o código espera."),
        _code('sh(f"{PY} scripts/pseudolabels/check_mmpose_contract.py "\n'
              '   f"--checkpoint {DFULL}/seed_1/cenario_D/best_PCK.pth")'),
        _md("## Avaliação e 12 vistas nos 10 D-FULL\n\nModelos já avaliados são pulados."),
        _code('''\
from pathlib import Path

from nb import dfull_checkpoints

for name, ckpt in dfull_checkpoints(Path(DFULL)).items():
    out = Path(OUT) / name
    if not (out / "views_test.npz").exists():
        sh(f"{PY} scripts/evaluation/evaluate.py --checkpoint {ckpt} --config configs/cenario_d.py "
           f"--split test --split-config configs/split_selection.json "
           f"--output-dir {out}/tables --save-predictions {out}/preds_test.npz")
        sh(f"{PY} scripts/pseudolabels/predict_views.py --checkpoint {ckpt} "
           f"--config configs/cenario_d.py --split test --output {out}/views_test.npz")'''),
        _md("## Conferência contra a Tabela III\n\nO `test` da divisão nova é o `val` do artigo. "
            "Cada modelo tem de reproduzir o PCK@0,2 da `docs/experiments/table3_runs.csv`; se "
            "não reproduzir, o ambiente sem Docker diverge da 4090 e nada segue."),
        _code('''\
from nb import check_dfull_pck

check_dfull_pck(Path(OUT), Path("docs/experiments/table3_runs.csv"))'''),
        _md("## Moda das 12 predições"),
        _code('''\
models = " ".join(f"--model {n} {OUT}/{n}/preds_test.npz {OUT}/{n}/views_test.npz"
                  for n in sorted(dfull_checkpoints(Path(DFULL))))
sh(f"{PY} scripts/pseudolabels/test_time_mode.py {models} --pair-by model --name fm_dfull "
   f"--out-dir {OUT}")
print(Path(f"{OUT}/fm_dfull.md").read_text())'''),
    ]
    return _notebook("Etapa 1 — moda das predições nos 10 D-FULL do artigo",
                     "Task #190. Saída em `runs/fm_dfull/`, usada pelas comparações das "
                     "etapas 4 e 5.", params, body)


def stage2() -> dict:
    params = RUN_PARAMS + '''
MODO = "piloto"   # "piloto": A, F e F2x na semente 1 | "sementes": A e F em SEEDS'''
    body = [
        _md("## Plano\n\nLista os passos sem rodar nada."),
        _code('''\
ARGS = f"--run-name {RUN} --budgets {BUDGETS} --iters {ITERS} --resume"
if MODO == "piloto":
    ARMS, SEEDS_RUN = "A F F2x", "1"
elif MODO == "sementes":
    ARMS, SEEDS_RUN = "A F", SEEDS
else:
    raise ValueError(f"MODO desconhecido: {MODO}")
sh(f"{RUN_ARMS} {ARGS} --arms {ARMS} --seeds {SEEDS_RUN} --dry-run")'''),
        _md("## Treinos\n\nO acompanhamento fica em `runs/<RUN>/progress.tsv` e `logs/`."),
        _code('sh(f"{RUN_ARMS} {ARGS} --arms {ARMS} --seeds {SEEDS_RUN}")'),
        _md("## Conferências do piloto\n\nContrato do MMPose com o F e o manifesto de 50 rótulos; "
            "fase escolhida e PCK na seleção de cada treino. As decisões do piloto (#197) leem "
            "só os `selection.json`."),
        _code('''\
from pathlib import Path

if MODO == "piloto":
    sh(f"{PY} scripts/pseudolabels/check_mmpose_contract.py "
       f"--checkpoint runs/{RUN}/seed_1/F/best_PCK.pth "
       f"--manifest runs/{RUN}/manifests/seed_1/labels_L50.json")
for sel in sorted(Path(f"runs/{RUN}").glob("seed_*/**/selection.json")):
    print(f"--- {sel.parent.relative_to('runs')}")
    print(sel.read_text())'''),
        _code(PRUNE),
    ]
    return _notebook("Etapa 2 — piloto, depois A e F nas sementes",
                     "Task #197. Rode primeiro com `MODO = \"piloto\"`; as decisões do piloto "
                     "(iterações, F2x, sementes, orçamentos) vêm antes de `MODO = \"sementes\"`. "
                     "Com muitas sementes, divida entre sessões (`SEEDS = \"1 2 3\"`, depois "
                     "`\"4 5\"`).", params, body)


def stage3() -> dict:
    body = [
        _code('''\
ARGS = f"--run-name {RUN} --budgets {BUDGETS} --iters {ITERS} --resume"
sh(f"{RUN_ARMS} {ARGS} --arms pool --seeds {SEEDS}")'''),
        _md("## Análise e portão\n\nO portão é registrado antes da Etapa 4."),
        _code('''\
from pathlib import Path

sh(f"{PY} scripts/pseudolabels/analyze_pseudolabels.py --run-dir runs/{RUN} "
   f"--seeds {SEEDS} --budgets {BUDGETS} --out-dir runs/{RUN}/analise_pseudo")
print(Path(f"runs/{RUN}/analise_pseudo/gate.md").read_text())'''),
        _code(PRUNE),
    ]
    return _notebook("Etapa 3 — pseudo-rótulos do modelo A e portão",
                     "Task #203. Precisa do A nas sementes (Etapa 2).", RUN_PARAMS, body)


def stage4() -> dict:
    body = [
        _code('''\
ARGS = f"--run-name {RUN} --budgets {BUDGETS} --iters {ITERS} --resume"
sh(f"{RUN_ARMS} {ARGS} --arms B C --seeds {SEEDS}")'''),
        _md("## Comparação provisória"),
        _code('''\
from pathlib import Path

sh(f"{PY} scripts/pseudolabels/compare_arms.py --run-dir runs/{RUN} --budgets {BUDGETS} "
   f"--fm-dfull runs/fm_dfull/fm_dfull.json --out-dir runs/{RUN}/comparacao")
for md in sorted(Path(f"runs/{RUN}/comparacao").glob("*.md")):
    print(f"--- {md.name}")
    print(md.read_text())'''),
        _code(PRUNE),
    ]
    return _notebook("Etapa 4 — regra fixa (B) e regra proposta (C)",
                     "Task #206. Só depois do portão da Etapa 3. Divida as sementes entre "
                     "sessões se preciso.", RUN_PARAMS, body)


def stage5() -> dict:
    params = RUN_PARAMS + '''
FP_REFERENCE = "F"   # "F2x" se o piloto escolheu o F2x como referência do Fp'''
    body = [
        _md("## Recortes do vídeo do Brasil\n\nEspera-se 264 quadros, cerca de 194 usados e "
            "cerca de 1.936 recortes, os números da extração no Mac. Pulado se já existem."),
        _code('''\
from pathlib import Path

if not Path("runs/crops/brazil").exists():
    sh(f"{PY} scripts/pseudolabels/extract_video_crops.py "
       f"--video data/raw/videos/brasil_selecao.mp4 --skip configs/brazil_skip.json "
       f"--out-dir runs/crops/brazil --device cuda")
print(len(list(Path("runs/crops/brazil").rglob("*.jpg"))), "recortes")'''),
        _md("## Fp (e F2x nas sementes, se for a referência)"),
        _code('''\
ARGS = f"--run-name {RUN} --budgets {BUDGETS} --iters {ITERS} --resume"
ARMS = "Fp F2x" if FP_REFERENCE == "F2x" else "Fp"
sh(f"{RUN_ARMS} {ARGS} --arms {ARMS} --seeds {SEEDS}")'''),
        _md("## Comparação final"),
        _code('''\
sh(f"{PY} scripts/pseudolabels/compare_arms.py --run-dir runs/{RUN} --budgets {BUDGETS} "
   f"--fm-dfull runs/fm_dfull/fm_dfull.json --fp-reference {FP_REFERENCE} "
   f"--out-dir runs/{RUN}/comparacao")
for md in sorted(Path(f"runs/{RUN}/comparacao").glob("*.md")):
    print(f"--- {md.name}")
    print(md.read_text())'''),
        _code(PRUNE),
    ]
    return _notebook("Etapa 5 — pseudo-rótulos de outra transmissão (Fp)",
                     "Task #210. Precisa do F nas sementes (Etapa 2); pode rodar enquanto o "
                     "portão da Etapa 3 é decidido. A comparação final precisa de B e C.",
                     params, body)


NOTEBOOKS = {
    "01_moda_dfull.ipynb": stage1,
    "02_piloto_A_F.ipynb": stage2,
    "03_pool_portao.ipynb": stage3,
    "04_B_C.ipynb": stage4,
    "05_brasil_Fp.ipynb": stage5,
}


def render(build) -> str:
    return json.dumps(build(), indent=1, ensure_ascii=False) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in NOTEBOOKS.items():
        (OUT / name).write_text(render(build), encoding="utf-8")
        print(OUT / name)


if __name__ == "__main__":
    main()
