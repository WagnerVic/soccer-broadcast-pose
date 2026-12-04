from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from football_orient_pose.pseudolabels import splits as SP

ROOT = Path(__file__).parents[2]
PAPER = json.loads((ROOT / "configs/split.json").read_text())
VERSIONED = json.loads((ROOT / "configs/split_selection.json").read_text())


def test_versioned_split_is_what_the_code_generates() -> None:
    assert SP.three_way_split(PAPER) == VERSIONED
    r = subprocess.run([sys.executable, str(ROOT / "scripts/pseudolabels/make_split.py"),
                        "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_three_parts_are_disjoint_and_cover_the_paper_split() -> None:
    test, sel, train = (set(VERSIONED[k]) for k in ("test", "selection", "train"))
    assert (len(test), len(sel), len(train)) == (40, 10, 150)
    assert not (test & sel or test & train or sel & train)
    assert VERSIONED["test"] == PAPER["val"]
    assert sel | train == set(PAPER["train"])


def test_selection_depends_on_the_seed() -> None:
    assert SP.three_way_split(PAPER, seed=1)["selection"] != VERSIONED["selection"]


def test_label_subsets_one_frame_per_clip_and_nested() -> None:
    train = VERSIONED["train"]
    for seed in range(1, 6):
        subs = SP.label_subsets(train, seed)
        l50, l150 = subs[50], subs[150]
        assert len(l150) == 150 and len(set(k.split("/")[0] for k in l150)) == 150
        assert l50 == l150[:50]
        assert all(1 <= int(k.split("/")[1]) <= 20 for k in l150)
        assert set(k.split("/")[0] for k in l150) == set(train)


def test_label_subsets_are_deterministic_and_vary_by_seed() -> None:
    train = VERSIONED["train"]
    assert SP.label_subsets(train, 3) == SP.label_subsets(train, 3)
    assert SP.label_subsets(train, 3)[50] != SP.label_subsets(train, 4)[50]


def test_label_subsets_reject_too_large_budget() -> None:
    with pytest.raises(ValueError):
        SP.label_subsets(["a", "b"], 0, budgets=(3,))


def test_unlabeled_pool_excludes_the_labels() -> None:
    train = VERSIONED["train"]
    labels = SP.label_subsets(train, 1)[150]
    pool = SP.unlabeled_pool(train, labels)
    assert len(pool) == 3000 - 150
    assert not set(pool) & set(labels)
    assert set(pool) | set(labels) == set(SP.all_keys(train))
