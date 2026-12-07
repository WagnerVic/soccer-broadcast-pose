# PCK@0,2 de cada uma das 12 vistas do F no teste (800 recortes)

Calculado em 06/12 a partir de `seed_1/F/views_test.npz` (derivadas pela fórmula), com `joint_hits` e `pose_mode`.

| posição | PCK@0,2 (%) |
|---|---|
| vista 0 (original) | 64.98 |
| vista 1 (espelhada) | 66.79 |
| vistas 2–11 (alteradas), média | 56.94 (mín. 56.7, máx. 57.3) |
| moda das 12 | 66.89 |
| moda só da original e da espelhada | 67.10 |
| média das 12 | 59.92 |
| mediana das 12 | 65.29 |
| referência do protocolo (original + espelhada, `preds_test.npz`) | 67.04 |
