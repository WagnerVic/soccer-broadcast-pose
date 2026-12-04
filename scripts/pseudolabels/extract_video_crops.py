#!/usr/bin/env python
"""Recortes frouxos 100×100 de todos os jogadores de um vídeo, um quadro por segundo.

Cada quadro amostrado vira um clipe ``f<índice do quadro>`` em ``<out-dir>``, no formato do
``crops_io`` (``img/NNN.jpg``, ``crop_params/NNN.json`` e ``info.ini``), com um recorte por
jogador que passa nos filtros de ``pseudolabels.video_crops``. O resumo vai para
``<out-dir>/extraction.json``.

Nos registros do ``crops_io``, o campo ``finisher_bbox_xyxy`` guarda a caixa do jogador e
``source_frame`` guarda o número do recorte dentro do quadro. O quadro do vídeo está no
``info.ini`` do clipe.

Uso (no Docker da 4090: ``data/`` é só leitura, então a saída vai para ``runs/``):
    python scripts/pseudolabels/extract_video_crops.py \\
        --video data/raw/videos/brasil_selecao.mp4 --skip configs/brazil_skip.json \\
        --out-dir runs/crops/brazil
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from football_orient_pose.crop import make_crop
from football_orient_pose.crops_io import write_crop_clip
from football_orient_pose.detection import detections_to_arrays
from football_orient_pose.pseudolabels import video_crops as V
from football_orient_pose.video_io import extract_frames


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--weights", default="yolo26x.pt")
    p.add_argument("--device", default=None)
    p.add_argument("--min-conf", type=float, default=V.MIN_CONF)
    p.add_argument("--min-height", type=float, default=V.MIN_HEIGHT_PX)
    p.add_argument("--border-frac", type=float, default=V.BORDER_FRAC)
    p.add_argument("--closeup-frac", type=float, default=V.CLOSEUP_HEIGHT_FRAC)
    p.add_argument("--skip", type=Path,
                   help="JSON com os trechos a pular (replays, vinhetas), em ms: "
                        "[[início, fim], ...]")
    p.add_argument("--limit-frames", type=int, help="Só os primeiros N quadros (teste rápido)")
    return p.parse_args(argv)


def run(args: argparse.Namespace, detector) -> dict:
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"{args.out_dir} já tem conteúdo; use outra pasta")
    skip = json.loads(args.skip.read_text()) if args.skip else []
    frames = extract_frames(args.video, target_fps=args.fps)[: args.limit_frames]
    filters = {"min_conf": args.min_conf, "min_height_px": args.min_height,
               "border_frac": args.border_frac, "closeup_height_frac": args.closeup_frac,
               "skip_ms": skip}
    dropped_frames: Counter = Counter()
    dropped_boxes: Counter = Counter()
    n_crops = 0
    for fr in frames:
        h, w = fr.image.shape[:2]
        boxes, scores = detections_to_arrays(detector.detect(fr.image))
        reason = V.frame_reason(fr.timestamp_ms, boxes, h, skip, args.closeup_frac)
        if reason:
            dropped_frames[reason] += 1
            continue
        crops, params, kept = [], [], []
        for box, why in zip(boxes, V.box_reasons(boxes, scores, w, h, args.min_conf,
                                                 args.min_height, args.border_frac)):
            if why:
                dropped_boxes[why] += 1
                continue
            crop, p = make_crop(fr.image, box, mode="loose")
            crops.append(crop)
            params.append(p)
            kept.append(box)
        if not crops:
            dropped_frames["sem jogador"] += 1
            continue
        write_crop_clip(args.out_dir, f"f{fr.index:06d}", crops, params, kept, meta={
            "source_video": str(args.video), "frame_index": fr.index,
            "timestamp_ms": round(fr.timestamp_ms), "crop_mode": "loose",
            "detector": Path(args.weights).stem, "filtros": json.dumps(filters)})
        n_crops += len(crops)

    summary = {"video": str(args.video), "fps": args.fps, "weights": args.weights,
               "filters": filters, "n_frames": len(frames),
               "n_frames_kept": len(frames) - sum(dropped_frames.values()),
               "n_crops": n_crops, "dropped_frames": dict(dropped_frames),
               "dropped_boxes": dict(dropped_boxes)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "extraction.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    args = _parse_args()
    from football_orient_pose.detection import YOLO26Detector

    detector = YOLO26Detector(weights=args.weights, conf_threshold=min(args.min_conf, 0.3),
                              device=args.device)
    s = run(args, detector)
    print(f"{s['n_frames']} quadros, {s['n_frames_kept']} usados, {s['n_crops']} recortes "
          f"→ {args.out_dir}")
    print(f"quadros descartados: {s['dropped_frames']} | caixas descartadas: "
          f"{s['dropped_boxes']}")


if __name__ == "__main__":
    main()
