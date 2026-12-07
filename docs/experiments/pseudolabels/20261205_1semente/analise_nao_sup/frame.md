# Forma do corpo por quadro inteiro

Quadro bom = PCK@0,2 do quadro ≥ 0.5. Com/sem: PCK médio do pool antes e depois de descartar os 10% de quadros com o pior sinal. `oracle` descarta pelo gabarito (o melhor possível).

## L = 50, semente 1, rótulo view0

2950 quadros; 44.8% bons; PCK@0,2 de todos = 46.76%.

| sinal | AUROC | Spearman | PCK sem os piores (%) | ganho (pp) |
|---|---|---|---|---|
| shape_gmm | 0.768 | +0.524 | 48.26 | +1.50 |
| shape_pca | 0.641 | +0.271 | 48.07 | +1.31 |
| confidence | 0.752 | +0.504 | 49.35 | +2.59 |
| dispersion | 0.731 | +0.469 | 48.38 | +1.62 |
| oracle | 1.000 | +1.000 | 51.28 | +4.52 |

## L = 50, semente 1, rótulo mode

2950 quadros; 52.4% bons; PCK@0,2 de todos = 52.47%.

| sinal | AUROC | Spearman | PCK sem os piores (%) | ganho (pp) |
|---|---|---|---|---|
| shape_gmm | 0.802 | +0.599 | 54.52 | +2.05 |
| shape_pca | 0.737 | +0.464 | 54.78 | +2.31 |
| confidence | 0.729 | +0.477 | 55.13 | +2.66 |
| dispersion | 0.708 | +0.429 | 54.07 | +1.60 |
| oracle | 1.000 | +1.000 | 57.28 | +4.81 |

## L = 150, semente 1, rótulo view0

2850 quadros; 58.1% bons; PCK@0,2 de todos = 55.10%.

| sinal | AUROC | Spearman | PCK sem os piores (%) | ganho (pp) |
|---|---|---|---|---|
| shape_gmm | 0.773 | +0.574 | 57.25 | +2.15 |
| shape_pca | 0.654 | +0.344 | 57.11 | +2.02 |
| confidence | 0.739 | +0.504 | 57.93 | +2.83 |
| dispersion | 0.758 | +0.532 | 57.40 | +2.30 |
| oracle | 1.000 | +1.000 | 60.11 | +5.01 |

## L = 150, semente 1, rótulo mode

2850 quadros; 65.1% bons; PCK@0,2 de todos = 59.81%.

| sinal | AUROC | Spearman | PCK sem os piores (%) | ganho (pp) |
|---|---|---|---|---|
| shape_gmm | 0.797 | +0.612 | 62.48 | +2.66 |
| shape_pca | 0.713 | +0.443 | 62.47 | +2.66 |
| confidence | 0.736 | +0.504 | 62.71 | +2.90 |
| dispersion | 0.742 | +0.521 | 62.10 | +2.29 |
| oracle | 1.000 | +1.000 | 65.03 | +5.21 |
