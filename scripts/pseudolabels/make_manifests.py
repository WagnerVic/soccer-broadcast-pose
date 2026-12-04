#!/usr/bin/env python
"""Gera os manifestos de uma execução: seleção, treino completo e, por semente, rótulos e pool.

Saída em ``<out-dir>``:
    selection.json             os 200 recortes de seleção, com gabarito
    train_full.json            os 3.000 recortes de treino, com gabarito (braço F)
    seed_<s>/labels_L<L>.json  os L rótulos da semente
    seed_<s>/pool_L<L>.json    os demais recortes de treino, sem gabarito

Com ``--external prefixo=pasta ...`` gera só ``external.json``: os recortes sem anotação de cada
pasta (``<pasta>/<clipe>/img/*.jpg``), com chave ``<prefixo>/<clipe>/<nome>``.

Uso:
    python scripts/pseudolabels/make_manifests.py --out-dir runs/<run>/manifests \\
        --seeds 1 2 3 4 5 --budgets 50 150
    python scripts/pseudolabels/make_manifests.py --out-dir runs/<run>/manifests \\
        --external brazil=runs/crops/brazil 3dsp-test=data/3dsp/test
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from football_orient_pose.pseudolabels.manifest import (
    crops_from_clips,
    crops_from_dirs,
    crops_from_keys,
    labeled_items,
    write_manifest,
)
from football_orient_pose.pseudolabels.splits import BUDGETS, label_subsets, unlabeled_pool


def build_all(data_dir: Path, split_config: Path, seeds: list[int], budgets: list[int],
              out_dir: Path) -> list[Path]:
    split = json.loads(split_config.read_text())
    meta = {"split_config": str(split_config), "data_dir": str(data_dir)}
    written = [
        write_manifest(out_dir / "selection.json",
                       labeled_items(crops_from_clips(data_dir, split["selection"]), data_dir),
                       {**meta, "kind": "selection"}),
        write_manifest(out_dir / "train_full.json",
                       labeled_items(crops_from_clips(data_dir, split["train"]), data_dir),
                       {**meta, "kind": "train_full"}),
    ]
    for seed in seeds:
        subsets = label_subsets(split["train"], seed, tuple(budgets))
        for budget, keys in subsets.items():
            m = {**meta, "seed": seed, "budget": budget}
            written.append(write_manifest(
                out_dir / f"seed_{seed}" / f"labels_L{budget}.json",
                labeled_items(crops_from_keys(data_dir, keys), data_dir), {**m, "kind": "labels"}))
            pool = crops_from_keys(data_dir, unlabeled_pool(split["train"], keys))
            written.append(write_manifest(
                out_dir / f"seed_{seed}" / f"pool_L{budget}.json",
                [asdict(c) for c in pool], {**m, "kind": "pool"}))
    return written


def build_external(specs: list[str], out_dir: Path) -> Path:
    """``external.json`` com os recortes de cada ``prefixo=pasta``."""
    items, sources = [], {}
    for spec in specs:
        prefix, sep, folder = spec.partition("=")
        if not sep or not prefix or not folder:
            raise ValueError(f"use prefixo=pasta, recebeu {spec!r}")
        crops = crops_from_dirs(folder, prefix)
        if not crops:
            raise ValueError(f"nenhum recorte em {folder}/<clipe>/img/*.jpg")
        sources[prefix] = {"dir": folder, "n_crops": len(crops)}
        items += [asdict(c) for c in crops]
    keys = [it["key"] for it in items]
    if len(keys) != len(set(keys)):
        raise ValueError("chaves repetidas entre as pastas; use prefixos diferentes")
    return write_manifest(out_dir / "external.json", items, {"kind": "external",
                                                             "sources": sources})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path("data/3dsp"))
    p.add_argument("--split-config", type=Path, default=Path("configs/split_selection.json"))
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--external", nargs="+", metavar="PREFIXO=PASTA",
                   help="Gera só external.json com os recortes sem anotação dessas pastas")
    args = p.parse_args()
    if args.external:
        print(f"→ {build_external(args.external, args.out_dir)}")
        return
    for path in build_all(args.data_dir, args.split_config, args.seeds, args.budgets,
                          args.out_dir):
        print(f"→ {path}")


if __name__ == "__main__":
    main()
