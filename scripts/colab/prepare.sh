#!/usr/bin/env bash
# Deixa uma VM do Colab pronta para as rodadas, sempre com o mesmo layout de pastas.
#
# A retomada do run_arms.py compara o comando inteiro (caminho do Python, --data-dir,
# --runs-root): o layout precisa ser idêntico em toda sessão, senão os passos são refeitos.
#
#   /content/football-orient-pose           clone da branch
#   ├── .venv-mmpose/                       scripts/colab/setup_env.sh
#   ├── data/3dsp/{train,test}/             de inputs/data_3dsp.zip, no disco local
#   ├── data/raw/videos/brasil_selecao.mp4  de inputs/
#   ├── yolo26x.pt                          de inputs/
#   └── runs -> $DRIVE_ROOT/runs
#
# Pré-requisito: o Drive montado em /content/drive (célula Python, no notebook).
# Uso: bash scripts/colab/prepare.sh   (variáveis abaixo podem vir do ambiente)
set -euo pipefail

REPO="${REPO:-/content/football-orient-pose}"
BRANCH="${BRANCH:-feat/colab-runs}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/amns-colab}"
INPUTS="$DRIVE_ROOT/inputs"

[ -d /content/drive/MyDrive ] || { echo "ERRO: monte o Drive antes (drive.mount)"; exit 2; }
for f in data_3dsp.zip yolo26x.pt brasil_selecao.mp4; do
    [ -f "$INPUTS/$f" ] || { echo "ERRO: falta $INPUTS/$f (scripts/colab/pack_inputs.sh)"; exit 2; }
done

if [ ! -d "$REPO/.git" ]; then
    git clone -q -b "$BRANCH" https://github.com/WagnerVic/soccer-broadcast-pose.git "$REPO"
fi
cd "$REPO"
git fetch -q origin "$BRANCH"
git checkout -q "$BRANCH"
git merge -q --ff-only "origin/$BRANCH"
echo "[prepare] $BRANCH @ $(git rev-parse --short HEAD)"

bash scripts/colab/setup_env.sh

if [ ! -d data/3dsp/train ]; then
    # Descompacta no disco da VM: ler milhares de JPGs direto do Drive é lento.
    mkdir -p data
    unzip -q -o "$INPUTS/data_3dsp.zip" -d data
fi
echo "[prepare] dados: $(ls data/3dsp/train | wc -l) clipes de treino, $(ls data/3dsp/test | wc -l) de teste"

[ -f yolo26x.pt ] || cp "$INPUTS/yolo26x.pt" .
mkdir -p data/raw/videos
[ -f data/raw/videos/brasil_selecao.mp4 ] || cp "$INPUTS/brasil_selecao.mp4" data/raw/videos/

mkdir -p "$DRIVE_ROOT/runs" "$DRIVE_ROOT/executados"
if [ -e runs ] && [ ! -L runs ]; then
    echo "ERRO: $REPO/runs existe e não é link para o Drive"; exit 2
fi
ln -sfn "$DRIVE_ROOT/runs" runs
echo "[prepare] runs -> $(readlink runs)"
echo "[prepare] pronto"
