#!/usr/bin/env bash
# Ambiente de treino sem Docker (Colab): o mesmo stack do Dockerfile.finetuning num venv
# Python 3.11, independente da versão de Python do runtime.
#
# Reaproveita scripts/setup/setup_mmpose_env.sh e acrescenta o que só a imagem tinha:
# setuptools<81, ultralytics, pycocotools, scikit-learn e o peso COCO do RTMPose-X.
# Idempotente: se o venv já foi montado por esta mesma versão do script, só confere.
#
# Uso (na raiz do repositório): bash scripts/colab/setup_env.sh
set -euo pipefail

VENV=".venv-mmpose"
PY="$VENV/bin/python"
MARK="$VENV/.colab-ready"
COCO="checkpoints/rtmpose-x_coco.pth"
COCO_URL="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.pth"

# A marca guarda o hash dos dois scripts: mudou um deles, o venv é refeito.
STAMP=$(cat scripts/setup/setup_mmpose_env.sh scripts/colab/setup_env.sh | sha1sum | cut -c1-16)

# uv recente: o extra-build-dependencies abaixo é de 2025 em diante.
pip install -q -U uv

if [ -f "$MARK" ] && [ "$(cat "$MARK")" = "$STAMP" ]; then
    echo "[setup] venv já pronto ($VENV)"
else
    rm -rf "$VENV"
    # O mmpose depende do chumpy, cujo setup.py importa o pip sem declará-lo; o uv constrói
    # pacotes num ambiente isolado sem pip, e a instalação do mmpose falha sem isto.
    UV_CONFIG_FILE=$(mktemp)
    printf '[extra-build-dependencies]\nchumpy = ["pip"]\n' > "$UV_CONFIG_FILE"
    export UV_CONFIG_FILE
    bash scripts/setup/setup_mmpose_env.sh
    # numpy<2.0 em toda instalação: sem ele o resolvedor pode subir o numpy e quebrar o ABI
    # do xtcocotools/mmdet.
    uv pip install --python "$PY" "setuptools<81" "numpy<2.0" \
        ultralytics pycocotools "scikit-learn==1.9.1"
    echo "$STAMP" > "$MARK"
fi

if [ ! -s "$COCO" ]; then
    mkdir -p checkpoints
    wget -q -L -O "$COCO.tmp" "$COCO_URL"
    mv "$COCO.tmp" "$COCO"
fi

"$PY" - <<'PYEOF'
import sys

import mmcv
import mmengine
import mmpose
import numpy
import sklearn
import torch
from mmpose.utils import register_all_modules

register_all_modules()
print("python  ", sys.version.split()[0])
print("torch   ", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("mmengine", mmengine.__version__)
print("mmcv    ", mmcv.__version__)
print("mmpose  ", mmpose.__version__)
print("numpy   ", numpy.__version__)
print("sklearn ", sklearn.__version__)
ok = (torch.__version__.startswith("2.4.0") and mmcv.__version__ == "2.2.0"
      and numpy.__version__.startswith("1.") and sklearn.__version__ == "1.9.1")
print("OK" if ok else "FALHOU: versões diferentes das da imagem Docker")
sys.exit(0 if ok else 1)
PYEOF
echo "nproc    $(nproc)"
df -h /dev/shm | tail -1 | awk '{print "shm      " $2}'
