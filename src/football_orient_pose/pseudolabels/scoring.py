"""Métricas por quadro e por articulação, para somar por clipe e comparar braços."""

from __future__ import annotations

import numpy as np

from football_orient_pose.evaluation.metrics import (
    PCK_LEFT_HIP_ID,
    PCK_LEFT_SHOULDER_ID,
    PCK_RIGHT_HIP_ID,
    PCK_RIGHT_SHOULDER_ID,
)


def torso_width(gt: np.ndarray) -> np.ndarray:
    """Régua do PCK@0,2 do artigo: a maior entre a largura dos ombros e a dos quadris, (N,)."""
    sh = np.linalg.norm(gt[:, PCK_LEFT_SHOULDER_ID] - gt[:, PCK_RIGHT_SHOULDER_ID], axis=1)
    hip = np.linalg.norm(gt[:, PCK_LEFT_HIP_ID] - gt[:, PCK_RIGHT_HIP_ID], axis=1)
    return np.maximum(sh, hip)


def torso_diagonal(gt: np.ndarray) -> np.ndarray:
    """Régua do PCK@0,1 do artigo-base: do ombro esquerdo ao quadril direito, (N,)."""
    return np.linalg.norm(gt[:, PCK_LEFT_SHOULDER_ID] - gt[:, PCK_RIGHT_HIP_ID], axis=1)


def joint_errors(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Erro em pixels de cada articulação, (N, 17)."""
    return np.linalg.norm(np.asarray(pred)[..., :2] - np.asarray(gt)[..., :2], axis=-1)


def joint_hits(
    pred: np.ndarray, gt: np.ndarray, threshold: float = 0.2, ruler: str = "width"
) -> np.ndarray:
    """Acerto (1/0) por articulação, (N, 17); NaN nos quadros com régua zero.

    ``ruler="width"`` é a régua do PCK@0,2 do artigo e ``"diagonal"`` a do artigo-base.
    """
    gt = np.asarray(gt, dtype=np.float64)
    size = {"width": torso_width, "diagonal": torso_diagonal}[ruler](gt)
    hits = (joint_errors(pred, gt) < threshold * size[:, None]).astype(np.float64)
    hits[size <= 0] = np.nan
    return hits


def per_clip_mean(values: np.ndarray, clip_ids: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Média por clipe de uma métrica por quadro (N, ...), na ordem em que os clipes aparecem."""
    clip_ids = np.asarray(clip_ids).astype(str)
    order = list(dict.fromkeys(clip_ids.tolist()))
    vals = np.asarray(values, dtype=np.float64)
    return order, np.array([np.nanmean(vals[clip_ids == c]) for c in order])


def summarize(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """PCK@0,2 pela largura, PCK@0,1 pela diagonal e erro médio em pixels."""
    return {
        "pck_02": float(np.nanmean(joint_hits(pred, gt, 0.2, "width"))),
        "pck_diag_01": float(np.nanmean(joint_hits(pred, gt, 0.1, "diagonal"))),
        "mpjpe_px": float(joint_errors(pred, gt).mean()),
    }
