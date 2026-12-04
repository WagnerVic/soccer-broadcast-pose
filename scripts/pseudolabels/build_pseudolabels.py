#!/usr/bin/env python
"""Gera o manifesto de pseudo-rótulos a partir das 12 vistas de um modelo no conjunto sem anotação.

Lê só o npz do ``predict_views.py`` (nenhum gabarito) e aplica uma das regras:
- ``fixed_ratio``: a predição original e os 60% mais estáveis por articulação;
- ``density``: a moda e a quantidade dada pela mistura de 2 gaussianas.

Uso:
    python scripts/pseudolabels/build_pseudolabels.py --views runs/.../A/views_pool.npz \\
        --rule density --out-dir runs/.../C/pseudo --seed 1

Saída: ``<out-dir>/pseudo.json`` (manifesto com máscara 0/1) e ``<out-dir>/stats.json``. Um
recorte sem nenhuma articulação mantida não entra no manifesto: não daria gradiente e ocuparia
lugar no lote.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from football_orient_pose.pseudolabels.manifest import CropItem, pseudo_items, write_manifest
from football_orient_pose.pseudolabels.selection import select_density, select_fixed_ratio

VIEW_FIELDS = ("key", "clip_id", "frame_idx", "img_path", "width", "height")


def crops_from_views(z) -> list[CropItem]:
    cols = [z[f].tolist() for f in VIEW_FIELDS]
    return [CropItem(str(k), str(c), int(f), str(p), int(w), int(h)) for k, c, f, p, w, h in
            zip(*cols)]


def build(views_npz: Path, rule: str, out_dir: Path, seed: int) -> dict:
    z = np.load(views_npz)
    views = z["views"]  # o gabarito, se estiver no npz, não é lido
    if rule == "fixed_ratio":
        sel = select_fixed_ratio(views)
    elif rule == "density":
        sel = select_density(views, seed=seed)
    else:
        raise ValueError(f"regra desconhecida: {rule}")
    crops = crops_from_views(z)
    items = [it for it in pseudo_items(crops, sel.keypoints, sel.keep) if any(it["visible"])]
    meta = {"rule": rule, "seed": seed, "views": str(views_npz),
            "checkpoint": str(z["checkpoint"]), "n_crops": len(crops), "n_items": len(items),
            "n_empty": len(crops) - len(items)}
    write_manifest(out_dir / "pseudo.json", items, meta)
    stats = {**meta, **sel.stats}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--views", type=Path, required=True)
    p.add_argument("--rule", choices=["fixed_ratio", "density"], required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    stats = build(args.views, args.rule, args.out_dir, args.seed)
    print(f"{stats['n_crops']} recortes, {stats['n_empty']} sem articulação mantida; "
          f"{100 * stats['kept_fraction_total']:.1f}% das articulações mantidas → "
          f"{args.out_dir / 'pseudo.json'}")


if __name__ == "__main__":
    main()
