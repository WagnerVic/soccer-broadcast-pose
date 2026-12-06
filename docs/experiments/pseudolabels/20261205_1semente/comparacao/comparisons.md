# Comparação dos braços no teste

**Provisório:** faltam B-A-L50, B-A-L150, C-B-L50, C-B-L150, frac-C-L50-L150, Fm-F, Fp-F2x. Elas entram no Holm com p = 1, então os p ajustados abaixo só podem diminuir quando chegarem.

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

| braço | L | sementes | fração | por semente |
|---|---|---|---|---|
| B | 50 | 1 | 0.143 ± 0.000 | 1: 0.14 |
| C | 50 | 1 | 0.191 ± 0.000 | 1: 0.19 |
| B | 150 | 1 | 0.029 ± 0.000 | 1: 0.03 |
| C | 150 | 1 | 0.147 ± 0.000 | 1: 0.15 |

## As 8 comparações (t pareado bicaudal, Holm sobre as 8)

| id | comparação | pareado por | n | Δ | IC 95% (bootstrap dos clipes) | t | p | p Holm | significativa |
|---|---|---|---|---|---|---|---|---|---|
| B-A-L50 | B contra A, L=50 | semente | 1 | — pp | — | — | — | — | — |
| B-A-L150 | B contra A, L=150 | semente | 1 | — pp | — | — | — | — | — |
| C-B-L50 | C contra B, L=50 | semente | 1 | — pp | — | — | — | — | — |
| C-B-L150 | C contra B, L=150 | semente | 1 | — pp | — | — | — | — | — |
| frac-C-L50-L150 | fração recuperada do C, L=50 contra L=150 | semente | 1 | — fração | — | — | — | — | — |
| Fm-F-DFULL | moda contra espelhamento, 10 modelos do artigo | modelo | 10 | -0.26 pp | [-0.83; +0.24] | -4.962 | 0.0007783 | 0.006226 | sim |
| Fm-F | moda contra espelhamento, F retreinado | semente | 1 | — pp | — | — | — | — | — |
| Fp-F2x | Fp contra F2x | semente | 1 | — pp | — | — | — | — | — |
