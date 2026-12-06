# Campanha de uma semente (05–06/12/2026)

Tabelas da rodada `runs/20261205_runpod_1semente`: braços A, B e C com L = 50 e 150, F, F2x, Fp e
o Fm nos 10 D-FULL, todos com a semente 1, treinados numa A100 do Colab a partir da tag
`runpod-20261205b`.

Ficam aqui só as tabelas pequenas. Os pesos (`best_PCK.pth`, ~9 GB), as predições (`.npz`), os
pseudo-rótulos, os manifestos, os logs e as curvas de treino ficam fora do git. Nos caminhos dos
JSON, `<drive>/` é a pasta do Drive em que a campanha rodou.

| pasta / arquivo | o que tem | script |
|---|---|---|
| `comparacao/` | as comparações entre braços, com o IC do bootstrap dos clipes | `compare_arms.py` |
| `gap/` | PCK@0,2 no treino e no teste de cada braço e o gap | `train_gap.py` |
| `por_articulacao/` | PCK@0,2 por articulação e ganho por articulação, com IC | `per_joint.py` |
| `analise_pseudo/` | qualidade dos pseudo-rótulos: portão, grade, AUROC | `analyze_pseudolabels.py` |
| `seed_1/<braço>/tables/` | avaliação no teste (PCK, PDJ, OKS, MPJPE, por grupo) | `evaluate.py` |
| `seed_1/<braço>/selection.json`, `phase_eval/` | PCK na seleção por fase e a fase escolhida | `train_iters.py` |
| `seed_1/<braço>/pseudo/stats.json` | quantos pseudo-rótulos cada regra manteve | `build_pseudolabels.py` |
| `plan.json`, `params.json`, `campanha.json`, `progress.tsv`, `fingerprints.json` | plano, parâmetros, andamento e impressões digitais dos dados | `run_arms.py` |

Uma semente só: os IC cobrem a incerteza do conjunto de teste, não a do sorteio dos rótulos.
