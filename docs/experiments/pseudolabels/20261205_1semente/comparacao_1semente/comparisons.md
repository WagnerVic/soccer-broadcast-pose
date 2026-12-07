# Comparação dos braços no teste

## Braços (média ± desvio entre sementes)

| braço | sementes | PCK@0,2 (%) | PCK@0,1 diagonal (%) | erro (px) |
|---|---|---|---|---|
| A-L50 | 1 | 52.71 ± 0.00 | 54.57 ± 0.00 | 4.73 ± 0.00 |
| B-L50 | 1 | 54.76 ± 0.00 | 56.90 ± 0.00 | 4.43 ± 0.00 |
| C-L50 | 1 | 55.45 ± 0.00 | 57.64 ± 0.00 | 4.46 ± 0.00 |
| A-L150 | 1 | 59.26 ± 0.00 | 61.79 ± 0.00 | 3.89 ± 0.00 |
| B-L150 | 1 | 59.49 ± 0.00 | 61.90 ± 0.00 | 4.02 ± 0.00 |
| C-L150 | 1 | 60.40 ± 0.00 | 62.66 ± 0.00 | 3.99 ± 0.00 |
| F | 1 | 67.04 ± 0.00 | 69.90 ± 0.00 | 3.11 ± 0.00 |
| F2x | 1 | 68.99 ± 0.00 | 71.79 ± 0.00 | 2.92 ± 0.00 |
| Fp | 1 | 68.73 ± 0.00 | 71.36 ± 0.00 | 2.97 ± 0.00 |
| Fm | 1 | 66.89 ± 0.00 | 69.62 ± 0.00 | 3.25 ± 0.00 |

## Fração recuperada de A até F (sem teste)

| braço | L | fração | IC 95% (bootstrap dos clipes) |
|---|---|---|---|
| B | 50 | 0.143 | [0.004; 0.257] |
| C | 50 | 0.191 | [0.044; 0.310] |
| B | 150 | 0.029 | [-0.196; 0.207] |
| C | 150 | 0.147 | [-0.088; 0.338] |

## As 8 comparações, uma semente (descritivas, sem Holm)

Leitura: o IC não cruza o zero e, em pp, |Δ| > 0.5 pp. A Fm-F-DFULL tem o t dos 10 modelos, sem ajuste.

| id | comparação | Δ | IC 95% (bootstrap dos clipes) | p | leitura | status |
|---|---|---|---|---|---|---|
| B-A-L50 | B contra A, L=50 | +2.04 pp | [+0.05; +3.97] | — | maior | descritiva |
| B-A-L150 | B contra A, L=150 | +0.23 pp | [-1.45; +1.70] | — | não se distinguiu | descritiva |
| C-B-L50 | C contra B, L=50 | +0.69 pp | [+0.25; +1.14] | — | maior | descritiva |
| C-B-L150 | C contra B, L=150 | +0.92 pp | [+0.39; +1.46] | — | maior | descritiva |
| frac-C-L50-L150 | fração recuperada do C, L=50 contra L=150 | +0.04 fração | [-0.07; +0.17] | — | não se distinguiu | descritiva |
| Fm-F-DFULL | moda contra espelhamento, 10 modelos do artigo | -0.26 pp | [-0.83; +0.24] | 0.0007783 | menor | ok |
| Fm-F | moda contra espelhamento, F retreinado | -0.15 pp | [-0.76; +0.44] | — | não se distinguiu | descritiva |
| Fp-F2x | Fp contra F2x | -0.26 pp | [-0.77; +0.25] | — | não se distinguiu | descritiva |
