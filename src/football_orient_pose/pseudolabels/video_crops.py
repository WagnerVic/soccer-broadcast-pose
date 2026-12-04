"""Filtros dos recortes de todos os jogadores de uma transmissão sem anotação.

Funções puras sobre as caixas de um quadro. Um quadro inteiro sai se estiver num trecho pulado
(marcado à mão: replays, vinhetas) ou se for um close-up (alguma pessoa ocupa boa parte da
altura). Uma caixa sai se a confiança for baixa, se for baixa demais (jogador distante dá recorte
ruim) ou se encostar na borda do quadro (jogador cortado).
"""

from __future__ import annotations

import numpy as np

MIN_CONF = 0.3
MIN_HEIGHT_PX = 40.0  # o mesmo limiar do pose_all
BORDER_FRAC = 0.01  # da largura (x) e da altura (y)
CLOSEUP_HEIGHT_FRAC = 0.4


def in_intervals(t_ms: float, intervals: list[tuple[float, float]]) -> bool:
    """Se ``t_ms`` cai em algum ``[início, fim]`` (ms, inclusivo)."""
    return any(a <= t_ms <= b for a, b in intervals)


def frame_reason(
    t_ms: float,
    boxes: np.ndarray,
    frame_h: int,
    skip: list[tuple[float, float]] = (),
    closeup_frac: float = CLOSEUP_HEIGHT_FRAC,
) -> str:
    """Motivo para descartar o quadro inteiro (``"trecho pulado"`` ou ``"close-up"``), ou ``""``."""
    if in_intervals(t_ms, list(skip)):
        return "trecho pulado"
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) and (boxes[:, 3] - boxes[:, 1]).max() > closeup_frac * frame_h:
        return "close-up"
    return ""


def box_reasons(
    boxes: np.ndarray,
    scores: np.ndarray,
    frame_w: int,
    frame_h: int,
    min_conf: float = MIN_CONF,
    min_height: float = MIN_HEIGHT_PX,
    border_frac: float = BORDER_FRAC,
) -> list[str]:
    """Motivo de descarte de cada caixa: ``"conf"``, ``"altura"``, ``"borda"`` ou ``""`` (fica)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    bx, by = border_frac * frame_w, border_frac * frame_h
    out = []
    for (x1, y1, x2, y2), s in zip(boxes, np.asarray(scores, dtype=np.float64)):
        if s < min_conf:
            out.append("conf")
        elif y2 - y1 < min_height:
            out.append("altura")
        elif x1 <= bx or y1 <= by or x2 >= frame_w - bx or y2 >= frame_h - by:
            out.append("borda")
        else:
            out.append("")
    return out
