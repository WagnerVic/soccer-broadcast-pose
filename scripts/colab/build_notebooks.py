#!/usr/bin/env python
"""Gera os notebooks do Colab em notebooks/colab/, um por etapa das rodadas.

Os notebooks são saída deste script: edite aqui e rode de novo. O teste
tests/colab/test_colab_notebooks.py falha se os .ipynb no repositório divergirem do que ele gera.

Todo notebook tem a mesma abertura: uma célula de parâmetros (tag ``parameters``, que o
papermill substitui) e uma célula de preparo, que monta o Drive se preciso, põe o clone no ref
fixo da campanha e roda scripts/colab/prepare.sh. O resto só chama os scripts do repositório e
as funções de scripts/colab/nb.py. Todo notebook que treina mostra antes a prévia do que roda e
do que é pulado, e termina gravando o Drive.

Uso: python scripts/colab/build_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "colab"

REF = '''\
REF = "colab-20261205"   # tag da campanha: todo notebook roda o mesmo código'''

PREPARE = '''\
import os
import subprocess
import sys
from pathlib import Path

REPO = "/content/football-orient-pose"
MONTOU_AQUI = not os.path.isdir("/content/drive/MyDrive")
if MONTOU_AQUI:
    from google.colab import drive  # só no modo à mão; pelo papermill o Drive já está montado
    drive.mount("/content/drive")
if not os.path.isdir(f"{REPO}/.git"):
    subprocess.run(["git", "clone", "-q", "-b", REF,
                    "https://github.com/WagnerVic/soccer-broadcast-pose.git", REPO], check=True)
r = subprocess.run(["bash", "scripts/colab/checkout_ref.sh", REF], cwd=REPO,
                   capture_output=True, text=True)
print(r.stdout + r.stderr)
if r.returncode:
    raise RuntimeError(f"checkout de {REF} falhou")
os.chdir(REPO)
sys.path.insert(0, f"{REPO}/scripts/colab")
from nb import sh

sh("bash scripts/colab/prepare.sh")
PY = f"{REPO}/.venv-mmpose/bin/python"
COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True,
                        text=True).stdout.strip()
os.environ["GIT_COMMIT"] = COMMIT[:7]
VENV = Path(f"{REPO}/.venv-mmpose/.colab-ready").read_text().strip()
RUN_ARMS = f"{PY} scripts/pseudolabels/run_arms.py"
'''

ENV_OK = '''\
from nb import require_environment_ok

require_environment_ok(Path("runs/fm_dfull/ambiente_ok.json"), VENV)'''

PREVIEW_MD = ("## Prévia\n\nO que roda e o que é pulado, sem rodar nada. Confira antes de "
              "treinar: um treino que devia ser pulado e aparece aqui custa horas de GPU.")
PREVIEW = '''\
for args in CALLS:
    sh(f"{RUN_ARMS} {args} --dry-run")'''

TRAIN_MD = "## Treinos\n\nO acompanhamento fica em `runs/<RUN>/progress.tsv` e `logs/`."
TRAIN = '''\
for args in CALLS:
    sh(f"{RUN_ARMS} {args}")'''

PRUNE = '''\
# Opcional: apaga os checkpoints de fase dos treinos concluídos (só o best_PCK.pth de cada
# treino é lido adiante). Rode com PODAR = True quando o Drive apertar.
from nb import prune_phase_checkpoints

prune_phase_checkpoints(Path("runs") / RUN, apply=PODAR)'''

FLUSH_MD = ("## Gravar o Drive\n\nO Drive grava em segundo plano; sem isto, o fim da sessão "
            "pode perder as últimas gravações.")
FLUSH = '''\
os.sync()
if MONTOU_AQUI:
    drive.flush_and_unmount()
    print("Drive gravado e desmontado")
else:
    print("Drive montado pelo notebook de controle: rode drive.flush_and_unmount() lá "
          "ao fim da sessão")'''

DEPENDS_ON_1 = "Depende da Etapa 1, que confere o ambiente contra a Tabela III."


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
            "Roda de dois jeitos (ver `docs/colab/plano-execucao.md`): pelo papermill, lançado "
            "de um notebook de controle, ou à mão com **Executar tudo** numa A100. Rodar de novo "
            "depois de uma queda retoma de onde parou."),
        _code(params, tags=["parameters"]),
        _code(PREPARE),
        *body,
        _md(FLUSH_MD),
        _code(FLUSH),
    ]
    return {"cells": cells, "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "A100", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }, "nbformat": 4, "nbformat_minor": 0}


def _train_cells() -> list[dict]:
    return [_md(PREVIEW_MD), _code(PREVIEW), _md(TRAIN_MD), _code(TRAIN)]


SESSION_PARAMS = '''\
RUN = "20261205_pseudolabels"   # pasta da rodada em runs/; os parâmetros vêm do campanha.json
SESSAO = ""                     # sementes desta sessão (ex.: "1 2 3"); vazio = todas
PODAR = False'''

CAMPAIGN_READ = '''\
from nb import campaign, run_arms_args

C = campaign(Path("runs") / RUN, REF, COMMIT)'''


def stage1() -> dict:
    params = REF + '''
DFULL = "/content/drive/MyDrive/amns-colab/inputs/dfull"   # <seed_N>/cenario_D/best_PCK.pth
OUT = "runs/fm_dfull"'''
    evaluate = '''\
from nb import check_dfull_pck, dfull_checkpoints, npz_ok

TABLE3 = Path("docs/experiments/table3_runs.csv")
CKPTS = dfull_checkpoints(Path(DFULL))
out = Path(OUT) / "seed_1"
if not npz_ok(out / "preds_test.npz"):
    sh(f"{PY} scripts/evaluation/evaluate.py --checkpoint {CKPTS['seed_1']} "
       f"--config configs/cenario_d.py --split test --split-config configs/split_selection.json "
       f"--output-dir {out}/tables --save-predictions {out}/preds_test.npz")
check_dfull_pck(Path(OUT), TABLE3, only=["seed_1"])'''
    body = [
        _md("## Contrato do MMPose\n\nConfere, com um D-FULL, que o MMPose deste ambiente lê "
            "a máscara e o espelhamento como o código espera."),
        _code('sh(f"{PY} scripts/pseudolabels/check_mmpose_contract.py "\n'
              '   f"--checkpoint {DFULL}/seed_1/cenario_D/best_PCK.pth")'),
        _md("## Semente 1 primeiro\n\nAvalia só a semente 1 e confere contra a Tabela III. Se "
            "não reproduzir, o ambiente sem Docker diverge da 4090 e nada segue: a conferência "
            "para aqui, antes de gastar GPU com as outras nove."),
        _code(evaluate),
        _md("## Avaliação e 12 vistas nos outros 9 D-FULL\n\nModelos já avaliados são pulados; "
            "um arquivo cortado por uma queda é refeito."),
        _code('''\
for name, ckpt in CKPTS.items():
    out = Path(OUT) / name
    if not (npz_ok(out / "preds_test.npz") and npz_ok(out / "views_test.npz")):
        sh(f"{PY} scripts/evaluation/evaluate.py --checkpoint {ckpt} --config configs/cenario_d.py "
           f"--split test --split-config configs/split_selection.json "
           f"--output-dir {out}/tables --save-predictions {out}/preds_test.npz")
        sh(f"{PY} scripts/pseudolabels/predict_views.py --checkpoint {ckpt} "
           f"--config configs/cenario_d.py --split test --output {out}/views_test.npz")'''),
        _md("## Conferência dos 10 contra a Tabela III\n\nO `test` da divisão nova é o `val` do "
            "artigo. Com os 10 dentro da tolerância, grava `runs/fm_dfull/ambiente_ok.json`, que "
            "as outras etapas exigem. Isto prova que a avaliação equivale à da 4090; o treino só "
            "se confere no piloto."),
        _code('''\
from nb import mark_environment_ok

rows = check_dfull_pck(Path(OUT), TABLE3)
mark_environment_ok(Path(OUT) / "ambiente_ok.json", rows, COMMIT, VENV)'''),
        _md("## Moda das 12 predições"),
        _code('''\
models = " ".join(f"--model {n} {OUT}/{n}/preds_test.npz {OUT}/{n}/views_test.npz"
                  for n in sorted(CKPTS))
sh(f"{PY} scripts/pseudolabels/test_time_mode.py {models} --pair-by model --name fm_dfull "
   f"--out-dir {OUT}")
print(Path(f"{OUT}/fm_dfull.md").read_text())'''),
    ]
    return _notebook("Etapa 1 — moda das predições nos 10 D-FULL do artigo",
                     "Task #190. Roda primeiro: confere o ambiente. Saída em `runs/fm_dfull/`, "
                     "usada pelas comparações das etapas 4 e 5.", params, body)


def stage2() -> dict:
    params = REF + '''
RUN = "20261205_pseudolabels"   # pasta da rodada em runs/ (a mesma em todas as etapas)
SEEDS = "1 2 3 4 5"
BUDGETS = "50 150"
ITERS = 7500
SEEDS_L50_EXTRA = ""   # "6 7 8" se o DP do A em L=50 pedir (só no menor orçamento)
MODO = "piloto"   # "fumaça": A curto, rodada à parte | "piloto": A, F e F2x na semente 1
                  # | "sementes": A e F em SEEDS (e SEEDS_L50_EXTRA)
SESSAO = ""       # no modo "sementes": sementes desta sessão (ex.: "1 2 3"); vazio = todas
PODAR = False'''
    plan = '''\
from nb import campaign, run_arms_args

PARAMS = {"run": RUN, "seeds": SEEDS, "budgets": BUDGETS, "iters": ITERS,
          "seeds_l50_extra": SEEDS_L50_EXTRA}
if MODO == "fumaça":
    # Rodada à parte e curta: confere o treino de ponta a ponta antes do piloto.
    CALLS = [f"--run-name fumaca_{RUN} --arms A --seeds 1 --budgets 50 --iters 300 --resume"]
elif MODO == "piloto":
    C = campaign(Path("runs") / RUN, REF, COMMIT, PARAMS)
    CALLS = [f"--run-name {RUN} --iters {ITERS} --resume --arms A F F2x --seeds 1 "
             f"--budgets {BUDGETS}"]
elif MODO == "sementes":
    C = campaign(Path("runs") / RUN, REF, COMMIT, PARAMS)
    CALLS = run_arms_args(C, "A F", SESSAO)
else:
    raise ValueError(f"MODO desconhecido: {MODO}")'''
    body = [
        _md("## Ambiente\n\n" + DEPENDS_ON_1),
        _code(ENV_OK),
        _md("## Campanha e chamadas\n\nNos modos `piloto` e `sementes`, grava os parâmetros "
            "em `runs/<RUN>/campanha.json` na primeira vez e, depois, para se algum mudou. As "
            "etapas 3 a 5 leem dali."),
        _code(plan),
        *_train_cells(),
        _md("## Conferências do piloto\n\nContrato do MMPose com o F e o manifesto de 50 rótulos; "
            "fase escolhida e PCK na seleção de cada treino. As decisões do piloto (#197) leem "
            "só os `selection.json`."),
        _code('''\
if MODO == "piloto":
    sh(f"{PY} scripts/pseudolabels/check_mmpose_contract.py "
       f"--checkpoint runs/{RUN}/seed_1/F/best_PCK.pth "
       f"--manifest runs/{RUN}/manifests/seed_1/labels_L50.json")
for sel in sorted(Path(f"runs/{RUN}").glob("seed_*/**/selection.json")):
    print(f"--- {sel.parent.relative_to('runs')}")
    print(sel.read_text())'''),
        _md("## Variação entre sementes\n\nNo modo `sementes`, média ± DP do PCK@0,2 do A em "
            "cada L e do F, na seleção e no teste. O item 6 do plano usa o DP do A em L=50 para "
            "decidir as sementes 6–8 (recomendação: acima de 1 pp). Decida antes de B e C."),
        _code('''\
from nb import arm_spread

if MODO == "sementes" and not SESSAO.strip():
    for rel in [f"L{b}/A" for b in BUDGETS.split()] + ["F"]:
        arm_spread(Path("runs") / RUN, rel)'''),
        _code(PRUNE),
    ]
    return _notebook("Etapa 2 — piloto, depois A e F nas sementes",
                     "Task #197. " + DEPENDS_ON_1 + " Antes do piloto, rode uma vez com "
                     "`MODO = \"fumaça\"`. Depois `\"piloto\"`; as decisões do piloto "
                     "(iterações, F2x, sementes, orçamentos) vêm antes de `\"sementes\"`. Com "
                     "muitas sementes, divida entre sessões com `SESSAO`.", params, body)


def stage3() -> dict:
    body = [
        _md("## Ambiente e campanha\n\n" + DEPENDS_ON_1 + " Os parâmetros vêm do "
            "`campanha.json` gravado pela Etapa 2."),
        _code(ENV_OK + "\n" + CAMPAIGN_READ + '\nCALLS = run_arms_args(C, "pool", SESSAO)'),
        *_train_cells(),
        _md("## Análise e portão\n\nSó com todas as sementes (sem `SESSAO`). O portão é "
            "registrado antes da Etapa 4."),
        _code('''\
if SESSAO.strip():
    print("análise só com todas as sementes: rode de novo com SESSAO vazio")
else:
    sh(f"{PY} scripts/pseudolabels/analyze_pseudolabels.py --run-dir runs/{RUN} "
       f"--seeds {C['seeds']} --extra-seeds {C['seeds_l50_extra']} --budgets {C['budgets']} "
       f"--out-dir runs/{RUN}/analise_pseudo")
    print(Path(f"runs/{RUN}/analise_pseudo/gate.md").read_text())'''),
        _code(PRUNE),
    ]
    return _notebook("Etapa 3 — pseudo-rótulos do modelo A e portão",
                     "Task #203. Precisa do A nas sementes (Etapa 2).", REF + "\n" +
                     SESSION_PARAMS, body)


def _requires(*paths: str) -> str:
    checks = "\n".join(f'    Path(f"{p}"),' for p in paths)
    return f'''\
for need in [
{checks}
]:
    if not need.exists():
        raise RuntimeError(f"falta {{need}}: rode a etapa que o grava antes")'''


def stage4() -> dict:
    body = [
        _md("## Ambiente, campanha e portão\n\n" + DEPENDS_ON_1 + " Precisa do portão da "
            "Etapa 3 e da moda da Etapa 1, que a comparação lê."),
        _code(ENV_OK + "\n" + CAMPAIGN_READ + '\nCALLS = run_arms_args(C, "B C", SESSAO)\n' +
              _requires("runs/{RUN}/analise_pseudo/gate.md", "runs/fm_dfull/fm_dfull.json")),
        *_train_cells(),
        _md("## Comparação provisória\n\nSó com todas as sementes (sem `SESSAO`)."),
        _code('''\
if SESSAO.strip():
    print("comparação só com todas as sementes: rode de novo com SESSAO vazio")
else:
    sh(f"{PY} scripts/pseudolabels/compare_arms.py --run-dir runs/{RUN} "
       f"--budgets {C['budgets']} --fm-dfull runs/fm_dfull/fm_dfull.json "
       f"--out-dir runs/{RUN}/comparacao")
    for md in sorted(Path(f"runs/{RUN}/comparacao").glob("*.md")):
        print(f"--- {md.name}")
        print(md.read_text())'''),
        _code(PRUNE),
    ]
    return _notebook("Etapa 4 — regra fixa (B) e regra proposta (C)",
                     "Task #206. Só depois do portão da Etapa 3. Divida as sementes entre "
                     "sessões com `SESSAO` se preciso.", REF + "\n" + SESSION_PARAMS, body)


def extraction() -> dict:
    params = REF + '''
CROPS = "runs/crops/brazil"'''
    body = [
        _md("## Recortes do vídeo do Brasil\n\nNão toca na pasta da rodada: pode ir numa sessão "
            "ao lado de outra etapa. Pulado só se a extração terminou (`extraction.json`); uma "
            "pasta sem ele é extração cortada no meio, e a célula para pedindo para apagá-la."),
        _code('''\
from nb import extraction_done, extraction_summary

if not extraction_done(Path(CROPS)):
    sh(f"{PY} scripts/pseudolabels/extract_video_crops.py "
       f"--video data/raw/videos/brasil_selecao.mp4 --skip configs/brazil_skip.json "
       f"--out-dir {CROPS} --device cuda")
extraction_summary(Path(CROPS))'''),
    ]
    return _notebook("Etapa 5 (parte 1) — recortes do vídeo do Brasil",
                     "Task #210. Não depende de nenhuma etapa: roda quando houver sessão. O "
                     "Fp (próximo notebook) lê estes recortes.", params, body)


def stage5() -> dict:
    params = REF + "\n" + SESSION_PARAMS + '''
FP_REFERENCE = "F"   # "F2x" se o piloto escolheu o F2x como referência do Fp
CROPS_LOCAL = "/content/crops_brazil"   # caminho fixo: entra na assinatura da retomada'''
    setup = (ENV_OK + "\n" + CAMPAIGN_READ + "\n" + _requires("runs/fm_dfull/fm_dfull.json") +
             '''
from nb import copy_crops

copy_crops(Path("runs/crops/brazil"), Path(CROPS_LOCAL))
EXTERNAL = f"--external brazil={CROPS_LOCAL} 3dsp-test=data/3dsp/test"
ARMS = "Fp F2x" if FP_REFERENCE == "F2x" else "Fp"
# O Fp fica nas sementes da campanha; as extras de L=50 não entram.
CALLS = [f"{args} {EXTERNAL}"
         for args in run_arms_args(dict(C, seeds_l50_extra=""), ARMS, SESSAO)]''')
    body = [
        _md("## Ambiente, campanha e recortes\n\n" + DEPENDS_ON_1 + " Copia os recortes do "
            "Drive para o disco da VM: o treino lê milhares de JPGs, e pelo Drive é lento."),
        _code(setup),
        *_train_cells(),
        _md("## Comparação final\n\nSó com todas as sementes (sem `SESSAO`); precisa de B e C."),
        _code('''\
if SESSAO.strip():
    print("comparação só com todas as sementes: rode de novo com SESSAO vazio")
else:
    sh(f"{PY} scripts/pseudolabels/compare_arms.py --run-dir runs/{RUN} "
       f"--budgets {C['budgets']} --fm-dfull runs/fm_dfull/fm_dfull.json "
       f"--fp-reference {FP_REFERENCE} --out-dir runs/{RUN}/comparacao")
    for md in sorted(Path(f"runs/{RUN}/comparacao").glob("*.md")):
        print(f"--- {md.name}")
        print(md.read_text())'''),
        _code(PRUNE),
    ]
    return _notebook("Etapa 5 (parte 2) — pseudo-rótulos de outra transmissão (Fp)",
                     "Task #210. Precisa do F nas sementes (Etapa 2) e dos recortes (notebook "
                     "05); pode rodar enquanto o portão da Etapa 3 é decidido. A comparação "
                     "final precisa de B e C.", params, body)


NOTEBOOKS = {
    "01_moda_dfull.ipynb": stage1,
    "02_piloto_A_F.ipynb": stage2,
    "03_pool_portao.ipynb": stage3,
    "04_B_C.ipynb": stage4,
    "05_extracao_brasil.ipynb": extraction,
    "06_brasil_Fp.ipynb": stage5,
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
