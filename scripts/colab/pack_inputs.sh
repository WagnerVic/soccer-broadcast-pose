#!/usr/bin/env bash
# Monta, no Mac, a pasta de entradas que vai para MyDrive/amns-colab/inputs/ no Drive.
#
#   data_3dsp.zip                            data/train e data/test sob 3dsp/
#   dfull/<seed_N>/cenario_D/best_PCK.pth    os 10 D-FULL do artigo (Tabela III)
#   yolo26x.pt                               o detector usado na extração do Brasil
#   brasil_selecao.mp4                       o vídeo de data/raw/videos/
#
# Os D-FULL mantêm o nome da pasta da semente da coluna checkpoint de
# docs/experiments/table3_runs.csv (seed_726553664 é o da réplica).
#
# Uso (na raiz do repositório principal, onde estão os dados):
#   bash scripts/colab/pack_inputs.sh [pasta de saída]   (padrão: ~/amns-colab-inputs)
set -euo pipefail

OUT="${1:-$HOME/amns-colab-inputs}"
REPLICA_SEED=726553664

for p in data/train data/test yolo26x.pt data/raw/videos/brasil_selecao.mp4 \
         results/checkpoints/replica_run1/cenario_D/best_PCK.pth; do
    [ -e "$p" ] || { echo "ERRO: falta $p (rode na raiz do repositório principal)"; exit 2; }
done
mkdir -p "$OUT/dfull"

# O zip guarda 3dsp/train e 3dsp/test, que viram data/3dsp/... ao descompactar na VM.
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/3dsp"
ln -s "$PWD/data/train" "$STAGE/3dsp/train"
ln -s "$PWD/data/test" "$STAGE/3dsp/test"
rm -f "$OUT/data_3dsp.zip"
(cd "$STAGE" && zip -qr "$OUT/data_3dsp.zip" 3dsp -x '*.DS_Store')

copy_dfull() {  # origem, nome da pasta da semente
    mkdir -p "$OUT/dfull/$2/cenario_D"
    cp -p "$1" "$OUT/dfull/$2/cenario_D/best_PCK.pth"
}
copy_dfull results/checkpoints/replica_run1/cenario_D/best_PCK.pth "seed_$REPLICA_SEED"
for s in 1 2 3 4 5 6 7 8 9; do
    copy_dfull "results/checkpoints/seeds_1-9/seed_$s/cenario_D/best_PCK.pth" "seed_$s"
done

cp -p yolo26x.pt "$OUT/"
cp -p data/raw/videos/brasil_selecao.mp4 "$OUT/"

echo "clipes no zip: $(unzip -l "$OUT/data_3dsp.zip" | grep -c '/info.ini$')"
du -sh "$OUT"
echo "Suba a pasta $OUT inteira para MyDrive/amns-colab/inputs/ (o conteúdo, não a pasta de cima)."
