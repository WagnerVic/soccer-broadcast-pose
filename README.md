# Estimação de densidade e detecção de *outliers* para avaliar e selecionar poses sem anotação em transmissões de futebol

> **Trabalho final de Aprendizado de Máquina Não Supervisionado (INF0425).** Quatro técnicas não supervisionadas,
> aplicadas apenas às predições do estimador de pose **RTMPose-X**, avaliam a qualidade de uma pose prevista sem
> gabarito e escolhem os pseudo-rótulos para treinar com poucos rótulos. A moda das doze predições supera a predição
> original em **4,7 a 5,7 pp de PCK@0,2**, e a regra proposta eleva a precisão dos pseudo-rótulos em **9 a 10 pp**.

**Wagner Victor Alves de Menezes, Victor Gabriel Ribeiro Jácome, Lucas Araújo Pereira**\
Instituto de Informática, Universidade Federal de Goiás · Goiânia, GO, Brasil\
Disciplina: **Aprendizado de Máquina Não Supervisionado (INF0425), 2026/2**

---

## Para o professor: por onde começar

1. **O artigo:** [`docs/amns/artigo-amns.pdf`](docs/amns/artigo-amns.pdf), a entrega escrita (pergunta, técnicas,
   metodologia, resultados e conclusão).
2. **Os slides:** [`docs/amns/slides-amns.pdf`](docs/amns/slides-amns.pdf), a apresentação do trabalho.
3. **Este README:** o mapa do repositório, com o que cada arquivo implementa, onde estão os resultados e como
   reproduzir.

Esta branch (`feat/pseudo-labels`) é a do trabalho. A `main` guarda o projeto do artigo do WVC 2026, que é o ponto de
partida (seção [Relação com o artigo do WVC](#relação-com-o-artigo-do-wvc)).

---

## O trabalho em um parágrafo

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

---

## Resultados principais

| Resultado | Número | Arquivo |
|---|---|---|
| A moda supera a predição original | +5,7 pp (L = 50) e +4,7 pp (L = 150) de PCK@0,2; a média fica abaixo da original | `analise_nao_sup/posicao.md` |
| A regra proposta eleva a precisão dos pseudo-rótulos | 53,1% → 62,7% (L = 50); 64,3% → 73,3% (L = 150) | `analise_pseudo/grid.md` |
| O peso da mistura acompanha o acerto real por articulação | r = 0,78 | `analise_nao_sup/mistura_por_articulacao.json` |
| A forma separa quadros bons de ruins, mas não a articulação errada | AUROC 0,80 por quadro; 0,58 por articulação | `analise_nao_sup/frame.md` |
| O erro se concentra nas poses de perfil | PCK 13 pp menor nesse grupo | `agrupamento/clusters.md` |
| Treino com 50 rótulos: a regra proposta supera a fixa | C − B = +0,7 pp, IC [+0,25; +1,14]; recupera 19% da distância até o modelo completo | `comparacao_1semente/comparisons.md` |
| Com 150 rótulos e com a anotação completa | os pseudo-rótulos não se distinguem do treino sem eles; o ganho do Fp é o de treinar o dobro | `comparacao_1semente/`, `gap/` |

Os arquivos ficam em [`docs/experiments/pseudolabels/20261205_1semente/`](docs/experiments/pseudolabels/20261205_1semente/),
que tem o seu próprio `README.md`. Cada braço foi treinado com uma semente: os intervalos vêm do *bootstrap* dos 40
clipes de teste e não incluem a variação do treino.

---

## Estrutura do repositório

| Pasta / arquivo | O que é |
|---|---|
| [`src/football_orient_pose/pseudolabels/`](src/football_orient_pose/pseudolabels/) | núcleo do trabalho: as doze predições, as técnicas não supervisionadas, as regras de seleção e a estatística |
| [`scripts/pseudolabels/`](scripts/pseudolabels/) | os *scripts* de cada etapa: predições, pseudo-rótulos, treino dos braços e as análises do artigo |
| [`scripts/runpod/`](scripts/runpod/) | controle da campanha de uma semente, etapa por etapa |
| [`notebooks/colab/`](notebooks/colab/) | os notebooks da campanha (01 a 06), executados pelo controle |
| [`configs/`](configs/) | `cenario_d.py` (receita do artigo do WVC) e `split_selection.json` (teste, seleção e treino) |
| [`docs/experiments/pseudolabels/`](docs/experiments/pseudolabels/) | os resultados: tabelas, sem os pesos |
| [`tests/pseudolabels/`](tests/pseudolabels/) | os testes de cada módulo e *script* |

---

## Mapa do código: o que cada arquivo implementa

```
3DSP (recortes de finalizadores)              imagens de fora (Brasil, UCL)
  └─ predict_views.py: 12 predições por recorte (views.py)
        ├─ técnicas não supervisionadas, só sobre as predições
        │     density.py (moda) · selection.py (mistura, regras) · shape.py (forma) · cluster_poses.py (grupos)
        ├─ avaliação contra a anotação escondida: quality.py, analyze_pseudolabels.py, analyze_unsupervised.py
        └─ aplicação: build_pseudolabels.py → train_iters.py → compare_arms.py
```

### A) Técnicas não supervisionadas (o núcleo do trabalho)

| Técnica | Arquivo | O que faz |
|---|---|---|
| **Doze predições** | [`views.py`](src/football_orient_pose/pseudolabels/views.py) | as 12 vistas de um recorte e a volta de cada predição ao referencial do recorte original |
| **Moda por *mean-shift*** | [`density.py`](src/football_orient_pose/pseudolabels/density.py) | moda das 12 predições de cada articulação, com núcleo gaussiano |
| **Mistura de gaussianas (EM, BIC)** e regras de seleção | [`selection.py`](src/football_orient_pose/pseudolabels/selection.py) | regra fixa do artigo-base e regra proposta (moda, mistura e ordenação por estabilidade e confiança) |
| **Forma do corpo (PCA e GMM)** | [`shape.py`](src/football_orient_pose/pseudolabels/shape.py) | plausibilidade da pose, ajustada sem rótulo nas próprias predições |
| **Agrupamento (*k-means*, t-SNE)** | [`cluster_poses.py`](scripts/pseudolabels/cluster_poses.py) | grupos de pose com K pela silhueta, PCK de cada braço por grupo e mapa t-SNE das fontes |

### B) Avaliação contra a anotação escondida

| Arquivo | O que faz |
|---|---|
| [`quality.py`](src/football_orient_pose/pseudolabels/quality.py) | precisão dos pseudo-rótulos e AUROC de cada sinal |
| [`analyze_pseudolabels.py`](scripts/pseudolabels/analyze_pseudolabels.py) | grade das regras de seleção, AUROC por articulação e o portão antes do treino |
| [`analyze_unsupervised.py`](scripts/pseudolabels/analyze_unsupervised.py) | posição sem seleção (original, média, mediana, moda), forma por quadro e BIC da mistura |
| [`scoring.py`](src/football_orient_pose/pseudolabels/scoring.py) · [`stats.py`](src/football_orient_pose/pseudolabels/stats.py) | PCK por quadro e por articulação; *bootstrap* dos clipes, *t* pareado e fração recuperada |

### C) Aplicação: treino com pseudo-rótulos

| Arquivo | O que faz |
|---|---|
| [`splits.py`](src/football_orient_pose/pseudolabels/splits.py) · [`make_split.py`](scripts/pseudolabels/make_split.py) | divisão teste/seleção/treino e sorteio dos L rótulos |
| [`build_pseudolabels.py`](scripts/pseudolabels/build_pseudolabels.py) | gera os pseudo-rótulos de cada regra a partir das 12 predições |
| [`train_iters.py`](scripts/pseudolabels/train_iters.py) · [`recipe.py`](src/football_orient_pose/pseudolabels/recipe.py) | treino do RTMPose-X em iterações, com a receita do artigo do WVC |
| [`run_arms.py`](scripts/pseudolabels/run_arms.py) | orquestra os braços A, B, C, F, F2x e Fp |
| [`compare_arms.py`](scripts/pseudolabels/compare_arms.py) | compara os braços: diferença, IC do *bootstrap* dos clipes e fração recuperada |
| [`test_time_mode.py`](scripts/pseudolabels/test_time_mode.py) | moda das 12 predições na hora de prever, nos dez modelos do artigo do WVC |
| [`extract_video_crops.py`](scripts/pseudolabels/extract_video_crops.py) | recortes de todos os jogadores das transmissões de fora |
| [`per_joint.py`](scripts/pseudolabels/per_joint.py) · [`train_gap.py`](scripts/pseudolabels/train_gap.py) | PCK por articulação e diferença entre treino e teste de cada braço |

### D) Figuras

| Arquivo | O que faz |
|---|---|
| [`figuras_qualitativas.py`](scripts/pseudolabels/figuras_qualitativas.py) | exemplos visuais: moda, seleção, forma e um recorte por grupo |
| [`render_inferencias.py`](scripts/pseudolabels/render_inferencias.py) | a pose prevista por cada braço em cada recorte de teste |

---

## Como reproduzir

O ambiente é o do projeto: `uv sync --extra dev --locked`. Os testes rodam com `uv run pytest`.

**Treino e predições (GPU).** A campanha rodou numa A100 do Google Colab, a partir da tag `runpod-20261205b`, pelo
[`controle_runpod.py`](scripts/runpod/controle_runpod.py), que executa os notebooks de
[`notebooks/colab/`](notebooks/colab/) em ordem. Os pesos treinados (~9 GB) não estão no repositório.

**Análises (CPU).** Com a pasta da rodada em `$R`:

```bash
uv run python scripts/pseudolabels/compare_arms.py --run-dir $R --uma-semente --fm-dfull $FM --out-dir $R/comparacao_1semente
uv run python scripts/pseudolabels/analyze_unsupervised.py --run-dir $R --data-dir data --seeds 1 --out-dir $R/analise_nao_sup
uv run python scripts/pseudolabels/cluster_poses.py --run-dir $R --seed 1 --out-dir $R/agrupamento
uv run python scripts/pseudolabels/per_joint.py --run-dir $R --seed 1 --out-dir $R/por_articulacao
```

---

## Relação com o artigo do WVC

O artigo do WVC 2026 (README da [`main`](https://github.com/WagnerVic/soccer-broadcast-pose/tree/main)) escolheu cada
etapa do *pipeline* por experimento e chegou ao RTMPose-X ajustado com 3.200 recortes anotados. Este trabalho parte
desse modelo e da mesma receita de treino, e pergunta o que dá para saber e ganhar **sem** anotação. O teste é o mesmo
conjunto de validação do artigo do WVC (40 clipes), e a moda na hora de prever foi medida nos dez modelos treinados para
ele.
