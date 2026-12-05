"""Listas de recortes e manifestos de treino (rótulos, pseudo-rótulos e imagens sem anotação).

Um manifesto é um JSON com ``meta`` e ``items``. Cada item tem ``key``, ``img_path``, ``width`` e
``height`` (o tamanho real da imagem, não o do JSON do 3DSP), e, quando serve para treino,
``keypoints`` (17 × [x, y]) e ``visible`` (17 valores 0/1). As 4 articulações derivadas entram
sempre com 0. A extensão é ``.json`` porque ``*.manifest`` está no ``.gitignore``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from football_orient_pose.utils.data_io import load_keypoints_2d
from football_orient_pose.utils.keypoint_mapping import H3WB_PREDICTED_IDS

FRAMES_PER_CLIP = 20


@dataclass(frozen=True)
class CropItem:
    """Um recorte: chave estável (semente das vistas), caminho e tamanho real."""

    key: str
    clip_id: str
    frame_idx: int
    img_path: str
    width: int
    height: int


def image_size(path: str | Path) -> tuple[int, int]:
    """Largura e altura reais de uma imagem."""
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Imagem não encontrada: {path}")
    return img.shape[1], img.shape[0]


def _crop(key: str, clip_id: str, frame_idx: int, img_path: Path) -> CropItem:
    w, h = image_size(img_path)
    return CropItem(key, clip_id, frame_idx, str(img_path), w, h)


def crops_from_clips(data_dir: str | Path, clip_ids: list[str]) -> list[CropItem]:
    """Os 20 recortes de cada clipe anotado do 3DSP (``<data_dir>/train``), chave ``clip/NNN``."""
    root = Path(data_dir) / "train"
    return [
        _crop(f"{c}/{f:03d}", c, f, root / c / "img" / f"{f:03d}.jpg")
        for c in clip_ids
        for f in range(1, FRAMES_PER_CLIP + 1)
    ]


def crops_from_keys(data_dir: str | Path, keys: list[str]) -> list[CropItem]:
    """Recortes anotados do 3DSP a partir de chaves ``clip/NNN``."""
    root = Path(data_dir) / "train"
    out = []
    for k in keys:
        clip, frame = k.split("/")
        out.append(_crop(k, clip, int(frame), root / clip / "img" / f"{int(frame):03d}.jpg"))
    return out


def crops_from_split(data_dir: str | Path, split_file: str | Path, split: str) -> list[CropItem]:
    """Recortes de uma chave do arquivo de divisão (ex.: ``test``, ``selection``, ``train``)."""
    splits = json.loads(Path(split_file).read_text())
    if split not in splits or not isinstance(splits[split], list):
        raise ValueError(f"Split '{split}' não encontrado em {split_file}")
    return crops_from_clips(data_dir, splits[split])


def crops_from_dirs(root: str | Path, prefix: str) -> list[CropItem]:
    """Recortes sem anotação em ``<root>/<clipe>/img/*.jpg``, chave ``<prefix>/<clipe>/<nome>``."""
    items = []
    for clip_dir in sorted(p for p in Path(root).iterdir() if (p / "img").is_dir()):
        for img in sorted((clip_dir / "img").glob("*.jpg")):
            items.append(_crop(f"{prefix}/{clip_dir.name}/{img.stem}", clip_dir.name,
                               int(img.stem), img))
    return items


def predicted_mask() -> np.ndarray:
    """Máscara (17,) com 1 nas 13 articulações previstas e 0 nas derivadas."""
    m = np.zeros(17, dtype=np.int8)
    m[H3WB_PREDICTED_IDS] = 1
    return m


def labeled_items(crops: list[CropItem], data_dir: str | Path) -> list[dict]:
    """Itens com o gabarito do 3DSP: as 13 previstas visíveis, as 4 derivadas com 0."""
    root = Path(data_dir) / "train"
    mask = predicted_mask().tolist()
    items = []
    for c in crops:
        kps = load_keypoints_2d(root / c.clip_id / "posture" / f"{c.frame_idx:03d}.json")
        items.append({**asdict(c), "keypoints": kps.tolist(), "visible": mask})
    return items


def pseudo_items(crops: list[CropItem], keypoints: np.ndarray, keep: np.ndarray) -> list[dict]:
    """Itens com pseudo-rótulos: visível só onde ``keep`` é verdadeiro e o joint é previsto."""
    keypoints = np.asarray(keypoints, dtype=np.float64)
    keep = np.asarray(keep, dtype=bool) & predicted_mask().astype(bool)
    if keypoints.shape != (len(crops), 17, 2) or keep.shape != (len(crops), 17):
        raise ValueError(f"formas incompatíveis: {keypoints.shape}, {keep.shape}, {len(crops)}")
    return [
        {**asdict(c), "keypoints": k[:, :2].tolist(), "visible": v.astype(int).tolist()}
        for c, k, v in zip(crops, keypoints, keep)
    ]


def data_info(item: dict, idx: int, flip_indices: list[int]) -> dict:
    """Item de manifesto no formato que o pipeline top-down do MMPose espera.

    A caixa cobre a imagem real; a máscara 0/1 vira ``keypoints_visible``, que o ``SimCCLabel``
    copia para o peso da perda.
    """
    if "keypoints" not in item:
        raise ValueError(f"{item.get('key')}: item sem keypoints não serve para treino")
    vis = np.asarray(item["visible"], dtype=np.float32)
    if vis.shape != (17,) or not np.isin(vis, (0.0, 1.0)).all():
        raise ValueError(f"{item.get('key')}: visible precisa ser 17 valores 0/1")
    w, h = int(item["width"]), int(item["height"])
    return dict(
        img_path=item["img_path"],
        img_id=idx,
        id=idx,
        width=w,
        height=h,
        bbox=np.array([[0.0, 0.0, float(w), float(h)]], dtype=np.float32),
        bbox_score=np.ones(1, dtype=np.float32),
        keypoints=np.asarray(item["keypoints"], dtype=np.float32)[None],
        keypoints_visible=vis[None],
        num_keypoints=int(vis.sum()),
        category_id=1,
        iscrowd=0,
        segmentation=[],
        flip_indices=list(flip_indices),
    )


def first_item_inside(items: list[dict]) -> int:
    """Índice do primeiro item com alguma articulação visível e todas as visíveis na imagem.

    Uma articulação visível fora da imagem pode cair fora da entrada do modelo, e aí o
    ``SimCCLabel`` zera o peso dela mesmo com máscara 1. Quem compara peso com máscara usa este.
    """
    for i, it in enumerate(items):
        k = np.asarray(it["keypoints"], dtype=np.float64)
        v = np.asarray(it["visible"]).astype(bool)
        inside = ((k[:, 0] >= 0) & (k[:, 0] < it["width"])
                  & (k[:, 1] >= 0) & (k[:, 1] < it["height"]))
        if v.any() and inside[v].all():
            return i
    raise ValueError("nenhum item com todas as articulações visíveis dentro da imagem")


def write_manifest(path: str | Path, items: list[dict], meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta or {}, "items": items}, indent=1))
    return path


def read_manifest(path: str | Path) -> tuple[list[dict], dict]:
    data = json.loads(Path(path).read_text())
    return data["items"], data.get("meta", {})


def crops_of(items: list[dict]) -> list[CropItem]:
    """Volta de itens de manifesto para recortes."""
    fields = CropItem.__dataclass_fields__
    return [CropItem(**{k: it[k] for k in fields}) for it in items]
