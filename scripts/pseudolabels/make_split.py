#!/usr/bin/env python
"""Gera ``configs/split_selection.json`` a partir de ``configs/split.json``.

Uso:
    python scripts/pseudolabels/make_split.py [--check]

``--check`` só confere se o arquivo versionado é o que o código gera (sai com 1 se não for).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from football_orient_pose.pseudolabels.splits import three_way_split

ROOT = Path(__file__).parents[2]


def render(paper_split_path: Path) -> str:
    split = three_way_split(json.loads(paper_split_path.read_text()))
    return json.dumps(split, indent=2) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", type=Path, default=ROOT / "configs/split.json")
    p.add_argument("--output", type=Path, default=ROOT / "configs/split_selection.json")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()

    text = render(args.source)
    if args.check:
        same = args.output.exists() and args.output.read_text() == text
        print("igual" if same else "DIFERENTE")
        sys.exit(0 if same else 1)
    args.output.write_text(text)
    print(f"→ {args.output}")


if __name__ == "__main__":
    main()
