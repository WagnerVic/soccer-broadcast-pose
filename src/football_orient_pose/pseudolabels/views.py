"""As 12 vistas de um recorte e a volta das predições ao referencial do recorte original.

Vista 0: o recorte original. Vista 1: o recorte espelhado. Vistas 2 a 11: rotação, escala,
deslocamento e brilho/contraste sorteados com uma semente fixa por recorte, a mesma para
qualquer modelo. Cada predição volta ao recorte original pela transformação inversa.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from football_orient_pose.utils.keypoint_mapping import H3WB_FLIP_INDICES

N_VIEWS = 12
N_AUGMENTED = N_VIEWS - 2

# Faixas das vistas sorteadas: as geométricas do treino do D-FULL e a cor do artigo-base.
MAX_ROTATION_DEG = 30.0
SCALE_RANGE = (0.75, 1.25)
MAX_SHIFT = 0.10  # fração da largura e da altura
CONTRAST_RANGE = (0.8, 1.2)
MAX_BRIGHTNESS = 0.2 * 255

PredictMany = Callable[[list[np.ndarray]], np.ndarray]


@dataclass(frozen=True)
class AugParams:
    """Parâmetros de uma vista sorteada."""

    angle: float
    scale: float
    shift: tuple[float, float]
    contrast: float
    brightness: float


def view_seed(key: str) -> int:
    """Semente estável de um recorte (ex.: ``"00012/007"``), igual entre execuções."""
    return zlib.crc32(key.encode("utf-8"))


def sample_params(key: str) -> list[AugParams]:
    """Sorteia os parâmetros das 10 vistas aumentadas de um recorte."""
    rng = np.random.default_rng(view_seed(key))
    params = []
    for _ in range(N_AUGMENTED):
        params.append(
            AugParams(
                angle=float(rng.uniform(-MAX_ROTATION_DEG, MAX_ROTATION_DEG)),
                scale=float(rng.uniform(*SCALE_RANGE)),
                shift=(
                    float(rng.uniform(-MAX_SHIFT, MAX_SHIFT)),
                    float(rng.uniform(-MAX_SHIFT, MAX_SHIFT)),
                ),
                contrast=float(rng.uniform(*CONTRAST_RANGE)),
                brightness=float(rng.uniform(-MAX_BRIGHTNESS, MAX_BRIGHTNESS)),
            )
        )
    return params


def affine_matrix(p: AugParams, width: int, height: int) -> np.ndarray:
    """Matriz 2×3 que leva um ponto do recorte original à vista."""
    m = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), p.angle, p.scale)
    m[:, 2] += np.array(p.shift) * np.array([width, height])
    return m


def apply_affine(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Aplica uma afim 2×3 a pontos (..., 2)."""
    return points @ matrix[:, :2].T + matrix[:, 2]


def augment_image(image: np.ndarray, p: AugParams) -> np.ndarray:
    """Vista aumentada: afim com borda preta e depois contraste/brilho."""
    h, w = image.shape[:2]
    warped = cv2.warpAffine(
        image, affine_matrix(p, w, h), (w, h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    out = warped.astype(np.float32) * p.contrast + p.brightness
    return np.clip(out, 0, 255).astype(np.uint8)


def make_views(image: np.ndarray, key: str) -> list[np.ndarray]:
    """As 12 imagens de um recorte, na ordem original, espelhada e 10 sorteadas."""
    views = [image, np.ascontiguousarray(image[:, ::-1])]
    views += [augment_image(image, p) for p in sample_params(key)]
    return views


def unflip(keypoints: np.ndarray, width: int) -> np.ndarray:
    """Leva predições (17, D) da imagem espelhada ao recorte original."""
    k = keypoints[H3WB_FLIP_INDICES].copy()
    k[:, 0] = (width - 1) - k[:, 0]
    return k


def views_to_original(preds: np.ndarray, key: str, width: int, height: int) -> np.ndarray:
    """Leva as 12 predições (12, 17, D) de um recorte ao referencial do original.

    As colunas além de x, y (a confiança) ficam como estão.
    """
    out = preds.astype(np.float32).copy()
    out[1] = unflip(preds[1], width)
    for v, p in enumerate(sample_params(key), start=2):
        inv = cv2.invertAffineTransform(affine_matrix(p, width, height))
        out[v, :, :2] = apply_affine(preds[v, :, :2], inv)
    return out


def predict_views(
    images: Sequence[np.ndarray],
    keys: Sequence[str],
    predict_many: PredictMany,
    chunk: int = 16,
) -> np.ndarray:
    """Prevê as 12 vistas de cada recorte e devolve (N, 12, 17, D) no referencial do original.

    ``predict_many`` recebe uma lista de imagens e devolve (M, 17, D), com x, y nas coordenadas de
    cada imagem e a caixa cobrindo a imagem inteira.
    """
    if len(images) != len(keys):
        raise ValueError(f"{len(images)} imagens para {len(keys)} chaves")
    out = []
    for start in range(0, len(images), chunk):
        batch_imgs = images[start:start + chunk]
        batch_keys = keys[start:start + chunk]
        flat = [v for img, k in zip(batch_imgs, batch_keys) for v in make_views(img, k)]
        preds = np.asarray(predict_many(flat), dtype=np.float32)
        preds = preds.reshape(len(batch_imgs), N_VIEWS, *preds.shape[1:])
        for img, k, p in zip(batch_imgs, batch_keys, preds):
            h, w = img.shape[:2]
            out.append(views_to_original(p, k, w, h))
    if not out:
        return np.empty((0, N_VIEWS, 17, 3), dtype=np.float32)
    return np.stack(out)
