"""Árvore 3DSP falsa em disco para os testes de manifesto e dos scripts."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest


def write_clip(root: Path, clip: str, size: tuple[int, int] = (100, 100), seed: int = 0,
               json_size: tuple[int, int] = (100, 100), frames: int = 20) -> np.ndarray:
    """Grava ``root/train/<clip>`` com imagens (h, w) e gabaritos; devolve (frames, 17, 2)."""
    rng = np.random.default_rng(seed)
    h, w = size
    d = root / "train" / clip
    (d / "img").mkdir(parents=True, exist_ok=True)
    (d / "posture").mkdir(parents=True, exist_ok=True)
    gts = []
    for f in range(1, frames + 1):
        cv2.imwrite(str(d / "img" / f"{f:03d}.jpg"), np.full((h, w, 3), 90, np.uint8))
        gt = rng.uniform(10, 90, size=(17, 2))
        gts.append(gt)
        kp = {str(j): {"x": float(x), "y": float(y)} for j, (x, y) in enumerate(gt)}
        bbox = {"x": 500, "y": 300, "w": json_size[1], "h": json_size[0]}
        (d / "posture" / f"{f:03d}.json").write_text(json.dumps({"keypoint_2d": kp,
                                                                  "bbox": bbox}))
    return np.array(gts)


@pytest.fixture
def dsp_root(tmp_path: Path) -> Path:
    """Três clipes; o 00002 tem imagens 100×134, mas o JSON diz 100×100."""
    write_clip(tmp_path, "00001", seed=1)
    write_clip(tmp_path, "00002", size=(134, 100), seed=2)
    write_clip(tmp_path, "00003", seed=3)
    (tmp_path / "split.json").write_text(json.dumps(
        {"test": ["00001"], "selection": ["00003"], "train": ["00002", "00003"], "seed": 7}))
    return tmp_path
