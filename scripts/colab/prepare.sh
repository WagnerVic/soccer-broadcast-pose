#!/usr/bin/env bash
# Deixa uma VM do Colab pronta para as rodadas, sempre com o mesmo layout de pastas.
#
# A retomada do run_arms.py compara o comando inteiro (caminho do Python, --data-dir,
# --runs-root): o layout precisa ser idêntico em toda sessão, senão os passos são refeitos.
#
#   /content/football-orient-pose           clone no ref fixo da campanha (checkout_ref.sh)
#   ├── .venv-mmpose/                       scripts/colab/setup_env.sh
#   ├── data/3dsp/{train,test}/             de inputs/data_3dsp.zip, no disco local
#   ├── data/raw/videos/brasil_selecao.mp4  de inputs/
#   ├── yolo26x.pt                          de inputs/
#   └── runs -> $DRIVE_ROOT/runs
#
# Pré-requisitos (célula de preparo do notebook): o Drive montado em /content/drive e o clone
# já no ref da campanha (scripts/colab/checkout_ref.sh).
# Uso: bash scripts/colab/prepare.sh   (variáveis abaixo podem vir do ambiente)
set -euo pipefail

REPO="${REPO:-/content/football-orient-pose}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/amns-colab}"
INPUTS="$DRIVE_ROOT/inputs"

[ -d /content/drive/MyDrive ] || { echo "ERRO: monte o Drive antes (drive.mount)"; exit 2; }
for f in data_3dsp.zip yolo26x.pt brasil_selecao.mp4; do
    [ -f "$INPUTS/$f" ] || { echo "ERRO: falta $INPUTS/$f (scripts/colab/pack_inputs.sh)"; exit 2; }
done

cd "$REPO"
git merge-base --is-ancestor db296008a49730d3925acc740913aaa954659857 HEAD 2>/dev/null || {
    echo "ERRO: o clone não está num ref da campanha (scripts/colab/checkout_ref.sh)"; exit 2; }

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
