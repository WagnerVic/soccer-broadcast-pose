#!/usr/bin/env bash
# Manda para o Drive, de tempos em tempos, o que a rodada do pod grava: se o pod cair, nada se
# perde, e o próximo pod retoma de lá (preparar_pod.sh). Só "copy": nunca apaga nada no Drive.
# Só sobe o que é desta semente (a pasta da rodada, o estado dela e os notebooks executados):
# outra máquina pode estar rodando outra semente no mesmo Drive, e os recortes e a Etapa 1 ficam
# no disco do pod.
#
# Uso (no pod, numa sessão do tmux à parte): SEED=2 bash sincronizar_drive.sh [intervalo em s]
set -uo pipefail

EVERY="${1:-600}"
REMOTE="${RCLONE_REMOTE:-gdrive:amns-colab}"
SEED="${SEED:-2}"
RUN="20261205_1semente_s$SEED"
DR=/content/drive/MyDrive/amns-colab

push() {
    rclone copy "$DR/runs/$RUN" "$REMOTE/runs/$RUN" --transfers 8
    rclone copy "$DR/executados" "$REMOTE/executados"
    rclone copy "$DR/controle_1semente_s$SEED.json" "$REMOTE/" 2>/dev/null
    echo "[sync $(date +%H:%M)] ok"
}

trap 'push; exit 0' INT TERM
while true; do
    push
    sleep "$EVERY"
done
