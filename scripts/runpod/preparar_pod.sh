#!/usr/bin/env bash
# Deixa um pod do RunPod com o layout do Colab, para os notebooks rodarem como estão.
#
#   /content -> /workspace/content               no volume do pod: sobrevive a um reinício
#   /content/drive/MyDrive/amns-colab/           espelho local da pasta do Drive (rclone)
#   /content/football-orient-pose/               clone no ref da campanha
#
# Do Drive vêm só as entradas (sem os vídeos da UCL nem os D-FULL, que não são mais lidos), o
# estado do controle, os .tar dos recortes da UCL e, de runs/, o que a rodada lê ou retoma.
# A volta ao Drive é o sincronizar_drive.sh, sempre com "copy" (nunca apaga nada lá).
#
# Pré-requisito: um remote do rclone com acesso à pasta amns-colab (o RCLONE_REMOTE abaixo),
# configurado por você no pod (rclone config) ou com o seu rclone.conf copiado para ele.
# Uso (no pod, imagem pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel ou -runtime):
#   SEED=2 bash preparar_pod.sh <tag>
set -euo pipefail

REF="${1:?uso: preparar_pod.sh <tag da campanha>}"
REMOTE="${RCLONE_REMOTE:-gdrive:amns-colab}"
SEED="${SEED:-2}"   # a do pod; o Colab do colega roda a 1
RUN="20261205_1semente_s$SEED"
DR=/content/drive/MyDrive/amns-colab
REPO=/content/football-orient-pose

apt-get update -qq
apt-get install -y -qq git wget unzip rclone tmux > /dev/null
rclone lsd "$REMOTE" > /dev/null || { echo "ERRO: o rclone não acessa $REMOTE"; exit 2; }

mkdir -p /workspace/content
[ -e /content ] || ln -s /workspace/content /content
[ "$(readlink -f /content)" = /workspace/content ] || {
    echo "ERRO: /content existe e não aponta para /workspace/content"; exit 2; }
mkdir -p "$DR"

echo "[pod] baixando do Drive"
rclone copy "$REMOTE" "$DR" --exclude "inputs/videos/**" --exclude "inputs/dfull/**" \
    --exclude "runs/**" --exclude "executados/**" --transfers 8
for d in fm_dfull crops "$RUN"; do
    rclone copy "$REMOTE/runs/$d" "$DR/runs/$d" --transfers 8
done
ls -la "$DR" "$DR/inputs" "$DR/crops_novos"

[ -d "$REPO/.git" ] || git clone -q https://github.com/WagnerVic/soccer-broadcast-pose.git "$REPO"
cd "$REPO"
bash scripts/colab/checkout_ref.sh "$REF"
pip install -q papermill ipykernel numpy
python -m ipykernel install --user --name python3 > /dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "[pod] pronto. Agora, em duas sessões do tmux:"
echo "  SEED=$SEED bash $REPO/scripts/runpod/sincronizar_drive.sh  (se ainda não)"
echo "  python $REPO/scripts/runpod/controle_runpod.py --repo $REPO --ref $REF --seed $SEED"
