"""Plausibilidade da forma do corpo, ajustada sem rótulo nas próprias predições.

A forma usa as 13 articulações previstas, centradas no centroide e divididas pela escala (raiz
da distância quadrática média ao centroide). Dois sinais por articulação, ambos "menor resíduo =
mais plausível":
- resíduo da reconstrução por PCA com 99% da variância;
- distância entre a articulação e o valor esperado dela dado o resto do corpo, sob uma mistura
  de gaussianas com o número de componentes escolhido pelo BIC.
"""

from __future__ import annotations

import numpy as np

from football_orient_pose.utils.keypoint_mapping import H3WB_PREDICTED_IDS

J = len(H3WB_PREDICTED_IDS)


def normalized_shape(pose: np.ndarray) -> np.ndarray:
    """(N, 17, 2) → (N, 2·13): as 13 previstas centradas e em escala unitária."""
    p = np.asarray(pose, dtype=np.float64)[:, H3WB_PREDICTED_IDS, :2]
    c = p.mean(1, keepdims=True)
    s = np.sqrt(((p - c) ** 2).sum(2).mean(1))[:, None, None]
    return ((p - c) / np.maximum(s, 1e-9)).reshape(len(p), -1)


def _to17(per_joint: np.ndarray) -> np.ndarray:
    out = np.full((len(per_joint), 17), np.nan)
    out[:, H3WB_PREDICTED_IDS] = per_joint
    return out


def pca_fit(x: np.ndarray, var: float = 0.99) -> tuple[np.ndarray, np.ndarray]:
    """Média e componentes principais que explicam a fração ``var`` da variância."""
    mu = x.mean(0)
    _, s, vt = np.linalg.svd(x - mu, full_matrices=False)
    ev = s**2 / (s**2).sum()
    k = min(int(np.searchsorted(np.cumsum(ev), var) + 1), len(vt))
    return mu, vt[:k]


def pca_residual(x: np.ndarray, mu: np.ndarray, comps: np.ndarray) -> np.ndarray:
    """Resíduo da reconstrução por articulação, (N, 17), NaN nas derivadas."""
    rec = (x - mu) @ comps.T @ comps + mu
    return _to17(np.linalg.norm((x - rec).reshape(len(x), J, 2), axis=2))


def fit_shape_gmm(x: np.ndarray, ks: tuple[int, ...] = (1, 2, 4, 6), seed: int = 0):
    """Mistura de gaussianas na forma, com o número de componentes pelo BIC."""
    from sklearn.mixture import GaussianMixture

    fits = {k: GaussianMixture(k, covariance_type="full", reg_covar=1e-3, n_init=3,
                               random_state=seed).fit(x) for k in ks}
    return min(fits.values(), key=lambda g: g.bic(x))


def gmm_conditional_residual(x: np.ndarray, gm) -> np.ndarray:
    """Distância entre cada articulação e E[articulação | resto do corpo], (N, 17)."""
    n = len(x)
    out = np.zeros((n, J))
    mu, cov, w = gm.means_, gm.covariances_, gm.weights_
    for j in range(J):
        a = np.array([2 * j, 2 * j + 1])
        b = np.setdiff1d(np.arange(2 * J), a)
        logr = np.zeros((n, len(w)))
        cm = np.zeros((n, len(w), 2))
        for k in range(len(w)):
            sbb, sab = cov[k][np.ix_(b, b)], cov[k][np.ix_(a, b)]
            chol = np.linalg.cholesky(sbb)
            d = x[:, b] - mu[k][b]
            sol = np.linalg.solve(chol, d.T).T
            logr[:, k] = np.log(w[k]) - 0.5 * (sol**2).sum(1) - np.log(np.diag(chol)).sum()
            cm[:, k] = mu[k][a] + d @ np.linalg.solve(sbb, sab.T)
        r = np.exp(logr - logr.max(1, keepdims=True))
        r /= r.sum(1, keepdims=True)
        out[:, j] = np.linalg.norm(x[:, a] - (r[:, :, None] * cm).sum(1), axis=1)
    return _to17(out)
