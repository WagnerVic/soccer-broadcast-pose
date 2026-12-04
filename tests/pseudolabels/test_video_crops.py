from __future__ import annotations

import numpy as np

from football_orient_pose.pseudolabels import video_crops as V


def test_frame_reason_skip_and_closeup() -> None:
    small = np.array([[10, 10, 30, 90]])  # 80 px num quadro de 240
    assert V.frame_reason(1000, small, 240, skip=[(1000, 2000)]) == "trecho pulado"
    assert V.frame_reason(2000, small, 240, skip=[(1000, 2000)]) == "trecho pulado"
    assert V.frame_reason(2001, small, 240, skip=[(1000, 2000)]) == ""
    tall = np.array([[10, 10, 30, 90], [50, 10, 90, 110]])  # 100 px > 0,4 · 240
    assert V.frame_reason(0, tall, 240) == "close-up"
    assert V.frame_reason(0, np.empty((0, 4)), 240) == ""
    assert V.frame_reason(0, np.array([[0, 0, 10, 96]]), 240) == ""  # 96 = 0,4 · 240 fica


def test_box_reasons() -> None:
    w, h = 320, 240
    boxes = np.array([
        [50, 50, 80, 120],    # fica
        [50, 50, 80, 120],    # confiança baixa
        [50, 50, 80, 89],     # 39 px de altura
        [50, 50, 80, 90],     # 40 px: fica
        [3, 50, 30, 120],     # borda esquerda (1% de 320 = 3,2 px)
        [50, 2, 80, 120],     # borda de cima (1% de 240 = 2,4 px)
        [290, 50, 317, 120],  # borda direita
        [50, 160, 80, 238],   # borda de baixo
        [50, 50, 80, 120],    # confiança exatamente no limiar: fica
        [4, 3, 316, 237],     # logo dentro das quatro margens: fica
    ])
    scores = np.array([0.9, 0.29, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.3, 0.9])
    assert V.box_reasons(boxes, scores, w, h) == ["", "conf", "altura", "", "borda", "borda",
                                                  "borda", "borda", "", ""]
