# Trabalho final de Aprendizado de Máquina Não Supervisionado (INF0425, 2026/2)

**Estimação de densidade e detecção de *outliers* para avaliar e selecionar poses sem anotação em transmissões de
futebol**

Wagner Victor Alves de Menezes · Instituto de Informática, UFG

Este arquivo guia a leitura do repositório para o trabalho de AMNS. O `README.md` da raiz descreve o projeto do
artigo do WVC, que é o ponto de partida deste trabalho (seção 5).

---

## 1. O trabalho em um parágrafo

Um estimador de pose ajustado ao futebol (RTMPose-X, 67,2% de PCK@0,2 no artigo do WVC) precisa de milhares de recortes
anotados, e um vídeo novo não traz anotação nenhuma. A pergunta é o que quatro técnicas não supervisionadas, aplicadas
apenas às predições do modelo, revelam sobre a qualidade de uma pose prevista sem gabarito, e quanto isso melhora a
escolha de pseudo-rótulos. Cada recorte é previsto doze vezes (original, espelhada e dez versões perturbadas), e as
técnicas veem apenas essas predições:

| Técnica | Pergunta que responde | Comparada com |
|---|---|---|
| Moda por *mean-shift* (estimação de densidade) | **onde** fica o pseudo-rótulo | predição original; média e mediana das doze |
| Mistura de gaussianas por EM, com BIC | **quantas** predições de cada articulação manter | 60% fixos do artigo-base |
| Forma do corpo (PCA e GMM) como detector de *outliers* | **quais** poses são implausíveis | confiança do modelo; estabilidade |
| *k-means* com silhueta, e t-SNE | **que tipos** de pose existem e onde está o erro | descritivo (PCK por grupo) |

A anotação do 3DSP fica escondida das técnicas e serve apenas para avaliá-las.

## 2. Resultados principais

| Resultado | Número | Onde |
|---|---|---|
| A moda supera a predição original | +5,7 pp (L = 50) e +4,7 pp (L = 150) de PCK@0,2; a média fica abaixo da original | `analise_nao_sup/posicao.md` |
| A regra proposta eleva a precisão dos pseudo-rótulos | 53,1% → 62,7% (L = 50); 64,3% → 73,3% (L = 150) | `analise_pseudo/grid.md` |
| O peso da mistura acompanha o acerto real por articulação | r = 0,78 | `analise_nao_sup/mistura_por_articulacao.json` |
| A forma separa quadros bons de ruins, mas não a articulação errada | AUROC 0,80 por quadro; 0,58 por articulação | `analise_nao_sup/frame.md` |
| O erro se concentra nas poses de perfil | PCK 13 pp menor nesse grupo | `agrupamento/clusters.md` |
| Treino com 50 rótulos: a regra proposta supera a fixa | C − B = +0,7 pp, IC [+0,25; +1,14]; recupera 19% da distância até o modelo completo | `comparacao_1semente/comparisons.md` |
| Com 150 rótulos e com a anotação completa | os pseudo-rótulos não se distinguem do treino sem eles; o ganho do Fp é o de treinar o dobro | `comparacao_1semente/`, `gap/` |

Os caminhos são relativos a [`docs/experiments/pseudolabels/20261205_1semente/`](docs/experiments/pseudolabels/20261205_1semente/),
que tem o seu próprio `README.md`. Cada braço foi treinado com uma semente: os intervalos vêm do *bootstrap* dos 40
clipes de teste e não incluem a variação do treino.

## 3. Onde está cada coisa

| O quê | Onde |
|---|---|
| Técnicas não supervisionadas (moda, regras de seleção, forma, qualidade) | [`src/football_orient_pose/pseudolabels/`](src/football_orient_pose/pseudolabels/): `density.py`, `selection.py`, `shape.py`, `quality.py` |
| Doze predições por recorte | `views.py` (mesma pasta) e [`scripts/pseudolabels/predict_views.py`](scripts/pseudolabels/predict_views.py) |
| Análises do artigo (CPU) | [`scripts/pseudolabels/`](scripts/pseudolabels/): `analyze_pseudolabels.py`, `analyze_unsupervised.py`, `cluster_poses.py`, `compare_arms.py`, `per_joint.py`, `figuras_qualitativas.py` |
| Treino dos braços (A, B, C, F, F2x, Fp) | `run_arms.py`, `train_iters.py`, `build_pseudolabels.py` (mesma pasta) |
| Notebooks da campanha, etapa por etapa | [`notebooks/colab/`](notebooks/colab/) (01 a 06) |
| Controle da campanha de uma semente | [`scripts/runpod/controle_runpod.py`](scripts/runpod/controle_runpod.py) |
| Resultados (tabelas, sem pesos) | [`docs/experiments/pseudolabels/20261205_1semente/`](docs/experiments/pseudolabels/20261205_1semente/) |
| Testes | [`tests/pseudolabels/`](tests/pseudolabels/) |

## 4. Como reproduzir

O ambiente é o do projeto: `uv sync --extra dev --locked`. Os testes rodam com `uv run pytest`.

**Treino e predições (GPU).** A campanha rodou numa A100 do Google Colab, a partir da tag `runpod-20261205b`, pelo
`scripts/runpod/controle_runpod.py`, que executa os notebooks de `notebooks/colab/` em ordem. Os pesos treinados (~9 GB) não estão no repositório.

**Análises (CPU).** Com a pasta da rodada em `$R`:

```bash
uv run python scripts/pseudolabels/compare_arms.py --run-dir $R --uma-semente --fm-dfull $FM --out-dir $R/comparacao_1semente
uv run python scripts/pseudolabels/analyze_unsupervised.py --run-dir $R --data-dir data --seeds 1 --out-dir $R/analise_nao_sup
uv run python scripts/pseudolabels/cluster_poses.py --run-dir $R --seed 1 --out-dir $R/agrupamento
uv run python scripts/pseudolabels/per_joint.py --run-dir $R --seed 1 --out-dir $R/por_articulacao
```

## 5. Relação com o artigo do WVC

O artigo do WVC 2026 (`README.md` da raiz) escolheu cada etapa do *pipeline* por experimento e chegou ao RTMPose-X
ajustado com 3.200 recortes anotados. Este trabalho parte desse modelo e da mesma receita de treino, e pergunta o que
dá para saber e ganhar **sem** anotação. O teste é o mesmo conjunto de validação do artigo do WVC (40 clipes), e a moda
na hora de prever foi medida nos dez modelos treinados para ele.
