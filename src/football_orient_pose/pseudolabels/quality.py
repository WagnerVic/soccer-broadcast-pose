"""Qualidade dos pseudo-rótulos contra a anotação escondida e poder de separação de cada sinal."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from football_orient_pose.pseudolabels.scoring import joint_errors, joint_hits
from football_orient_pose.utils.keypoint_mapping import H3WB_PREDICTED_IDS

# Critérios de acerto: o PCK@0,2 do artigo (principal) e o PCK@0,1 do artigo-base.
CRITERIA = {"width@0.2": (0.2, "width"), "diagonal@0.1": (0.1, "diagonal")}


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """AUROC pela fórmula dos postos (empates com posto médio); NaN se só há uma classe."""
    score = np.asarray(score, dtype=np.float64).ravel()
    label = np.asarray(label, dtype=bool).ravel()
    pos, neg = int(label.sum()), int((~label).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def hits_by_criterion(keypoints: np.ndarray, gt: np.ndarray) -> dict[str, np.ndarray]:
    """Acerto (N, 17) de cada critério; quadros sem régua ficam como erro."""
    return {name: np.nan_to_num(joint_hits(keypoints, gt, thr, ruler), nan=0.0).astype(bool)
            for name, (thr, ruler) in CRITERIA.items()}


def pseudo_quality(keypoints: np.ndarray, keep: np.ndarray, gt: np.ndarray) -> dict:
    """Precisão, acertos e erro dos pseudo-rótulos mantidos, no total e por articulação."""
    keep = np.asarray(keep, dtype=bool)
    hits = hits_by_criterion(keypoints, gt)
    err = joint_errors(keypoints, gt)
    ids = H3WB_PREDICTED_IDS
    out = {
        "kept_fraction": float(keep[:, ids].mean()),
        "n_kept": int(keep[:, ids].sum()),
        "error_px": float(err[keep].mean()) if keep.any() else float("nan"),
    }
    for name, h in hits.items():
        out[f"precision {name}"] = float(h[keep].mean()) if keep.any() else float("nan")
        out[f"n_correct {name}"] = int(h[keep].sum())
        out[f"precision_per_joint {name}"] = {
            str(j): (float(h[keep[:, j], j].mean()) if keep[:, j].any() else float("nan"))
            for j in ids}
    return out


def signal_auroc(signals: dict[str, np.ndarray], hits: np.ndarray) -> dict[str, dict[str, float]]:
    """AUROC por articulação de cada sinal (maior = mais confiável) para separar acerto de erro."""
    return {name: {str(j): auroc(s[:, j], hits[:, j]) for j in H3WB_PREDICTED_IDS}
            for name, s in signals.items()}


def weight_vs_accuracy(weights: dict[str, float], hits: np.ndarray,
                       eligible: np.ndarray | None = None) -> dict:
    """Peso do grupo confiável da mistura contra a taxa real de acerto, por articulação.

    Com ``eligible`` (N, 17), o acerto é medido só nos recortes em que a mistura foi ajustada.
    """
    ids = [j for j in H3WB_PREDICTED_IDS if str(j) in weights]
    w = np.array([weights[str(j)] for j in ids])
    mask = np.ones(hits.shape, dtype=bool) if eligible is None else np.asarray(eligible, bool)
    acc = np.array([hits[mask[:, j], j].mean() for j in ids])
    corr = float(np.corrcoef(w, acc)[0, 1]) if len(ids) > 2 and w.std() > 0 else float("nan")
    return {"per_joint": {str(j): {"weight": float(a), "accuracy": float(b)}
                          for j, a, b in zip(ids, w, acc)},
            "pearson": corr}
