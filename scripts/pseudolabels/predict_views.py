#!/usr/bin/env python
"""Prevê as 12 vistas de cada recorte com um checkpoint e grava um npz.

As vistas usam uma passada simples por imagem (o espelhamento do MMPose desligado), porque a
imagem espelhada já é uma das 12. Roda dentro do Docker de fine-tuning (precisa de MMPose).

Uso:
    # recortes anotados de uma chave da divisão (o gabarito vai junto no npz)
    python scripts/pseudolabels/predict_views.py --checkpoint runs/.../best_PCK.pth \\
        --config configs/cenario_d.py --split val --split-config configs/split.json \\
        --output runs/.../views_val.npz

    # recortes de um manifesto (ex.: o conjunto sem anotação)
    python scripts/pseudolabels/predict_views.py --checkpoint ... --config ... \\
        --manifest runs/.../pool.json --output runs/.../views_pool.npz

Saída (npz): ``views`` (N, 12, 17, 3) no referencial do recorte original, ``key``, ``clip_id``,
``frame_idx``, ``img_path``, ``width``, ``height``, ``gt`` (N, 17, 2) quando existe gabarito
(``has_gt``), ``checkpoint`` e ``flip_test``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from football_orient_pose.pseudolabels.manifest import (
    crops_from_split,
    crops_of,
    labeled_items,
    read_manifest,
)
from football_orient_pose.pseudolabels.views import predict_views


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--split", help="Chave do --split-config")
    src.add_argument("--manifest", type=Path, help="Manifesto JSON com os recortes")
    p.add_argument("--split-config", type=Path, default=Path("configs/split_selection.json"))
    p.add_argument("--data-dir", type=Path, default=Path("data/3dsp"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--limit", type=int, default=None, help="Só os N primeiros (teste rápido)")
    return p.parse_args(argv)


def load_items(args: argparse.Namespace) -> list[dict]:
    """Itens a prever; com gabarito quando vêm da divisão ou do manifesto anotado."""
    if args.split:
        return labeled_items(crops_from_split(args.data_dir, args.split_config, args.split),
                             args.data_dir)
    items, _ = read_manifest(args.manifest)
    return items


def run(args: argparse.Namespace, predict_many) -> Path:
    """Prevê as vistas dos itens e grava o npz. ``predict_many`` vem do estimador."""
    import cv2

    items = load_items(args)[: args.limit]
    crops = crops_of(items)
    images = [cv2.imread(c.img_path) for c in crops]
    missing = [c.img_path for c, im in zip(crops, images) if im is None]
    if missing:
        raise FileNotFoundError(f"{len(missing)} imagens não encontradas, ex.: {missing[0]}")

    views = predict_views(images, [c.key for c in crops], predict_many)
    has_gt = all("keypoints" in it for it in items) and bool(items)
    extra = {"gt": np.array([it["keypoints"] for it in items], dtype=np.float32)} if has_gt else {}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        views=views,
        key=np.array([c.key for c in crops]),
        clip_id=np.array([c.clip_id for c in crops]),
        frame_idx=np.array([c.frame_idx for c in crops], dtype=np.int32),
        img_path=np.array([c.img_path for c in crops]),
        width=np.array([c.width for c in crops], dtype=np.int32),
        height=np.array([c.height for c in crops], dtype=np.int32),
        has_gt=has_gt,
        checkpoint=str(Path(args.checkpoint).resolve()),
        flip_test=False,
        **extra,
    )
    print(f"{len(crops)} recortes × {views.shape[1]} vistas → {args.output}")
    return args.output


def main() -> None:
    args = _parse_args()
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            sys.exit("ERRO: nenhuma GPU CUDA disponível (use --device cpu de propósito).")
    from football_orient_pose.estimators.rtmpose import RTMPoseFinetunedEstimator

    est = RTMPoseFinetunedEstimator(args.checkpoint, args.config, device=args.device,
                                    flip_test=False)
    if est.flip_test:
        sys.exit("ERRO: o espelhamento do teste continua ligado")
    run(args, lambda imgs: est.predict_many(imgs, batch_size=args.batch_size))


if __name__ == "__main__":
    main()
