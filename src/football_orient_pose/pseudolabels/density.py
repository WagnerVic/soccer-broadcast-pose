"""Moda de um conjunto de predições por mean-shift com núcleo gaussiano.

A moda é o ponto onde as predições mais se concentram: predições isoladas, longe das
outras, não a puxam (ao contrário da média).
"""

from __future__ import annotations

import numpy as np

from football_orient_pose.utils.keypoint_mapping import derive_h3wb_centers

BANDWIDTH_PX = 2.0


def _log_kernel(starts: np.ndarray, points: np.ndarray, bandwidth: float) -> np.ndarray:
    """log do núcleo gaussiano entre cada início (B, S, 2) e cada ponto (B, V, 2) → (B, S, V)."""
    d2 = ((starts[:, :, None, :] - points[:, None, :, :]) ** 2).sum(-1)
    return -d2 / (2.0 * bandwidth**2)


def mean_shift_mode(
    points: np.ndarray,
    bandwidth: float = BANDWIDTH_PX,
    n_iter: int = 100,
    tol: float = 1e-4,
) -> np.ndarray:
    """Moda de V pontos 2D por conjunto, (..., V, 2) → (..., 2).

    O mean-shift parte de cada um dos V pontos e fica com o ponto de chegada de maior
    densidade. Partir de um ponto garante que o peso dele mesmo vale 1, então os pesos
    nunca zeram todos, mesmo com pontos muito distantes entre si.
    """
    pts = np.asarray(points, dtype=np.float64)
    lead = pts.shape[:-2]
    pts = pts.reshape(-1, *pts.shape[-2:])  # (B, V, 2)
    cur = pts.copy()  # um início por ponto
    for _ in range(n_iter):
        logw = _log_kernel(cur, pts, bandwidth)
        w = np.exp(logw)
        nxt = (w[..., None] * pts[:, None, :, :]).sum(2) / w.sum(-1, keepdims=True)
        moved = np.abs(nxt - cur).max()
        cur = nxt
        if moved < tol:
            break
    logw = _log_kernel(cur, pts, bandwidth)
    m = logw.max(-1, keepdims=True)
    log_density = (m + np.log(np.exp(logw - m).sum(-1, keepdims=True)))[..., 0]  # (B, S)
    best = log_density.argmax(-1)
    mode = cur[np.arange(len(cur)), best]
    return mode.reshape(*lead, 2).astype(np.float32)


def pose_mode(views: np.ndarray, bandwidth: float = BANDWIDTH_PX) -> np.ndarray:
    """Moda por articulação das V predições, (N, V, 17, D) → (N, 17, 2).

    As 4 articulações derivadas são recalculadas pela fórmula do artigo.
    """
    xy = np.asarray(views)[..., :2].transpose(0, 2, 1, 3)  # (N, 17, V, 2)
    return derive_h3wb_centers(mean_shift_mode(xy, bandwidth))


def dispersion(views: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Distância quadrática média das V predições a um centro.

    ``views`` (N, V, 17, D) e ``center`` (N, 17, 2) → (N, 17).
    """
    xy = np.asarray(views, dtype=np.float64)[..., :2]
    return ((xy - np.asarray(center)[:, None, :, :2]) ** 2).sum(-1).mean(1).astype(np.float32)
