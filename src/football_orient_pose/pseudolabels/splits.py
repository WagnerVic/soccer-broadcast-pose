"""Divisão teste/seleção/treino e sorteio dos L rótulos de cada semente.

- Teste: os 40 clipes da validação do artigo (``configs/split.json``, chave ``val``).
- Seleção: 10 dos 160 clipes de treino do artigo, sorteados com semente fixa.
- Treino: os 150 restantes.

O orçamento de L rótulos tem no máximo um quadro por clipe, e os 50 de uma semente estão
contidos nos 150 da mesma semente.
"""

from __future__ import annotations

import numpy as np

SELECTION_SEED = 42
N_SELECTION = 10
BUDGETS = (50, 150)
FRAMES_PER_CLIP = 20


def three_way_split(paper_split: dict, n_selection: int = N_SELECTION,
                    seed: int = SELECTION_SEED) -> dict:
    """Teste = ``val`` do artigo; seleção e treino saem do ``train`` do artigo."""
    test, pool = list(paper_split["val"]), list(paper_split["train"])
    if set(test) & set(pool):
        raise ValueError("val e train do artigo se cruzam")
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(len(pool), size=n_selection, replace=False).tolist())
    selection = [c for i, c in enumerate(pool) if i in chosen]
    train = [c for i, c in enumerate(pool) if i not in chosen]
    return {
        "test": test, "selection": selection, "train": train,
        "seed": seed, "source": "configs/split.json (val → test; train → selection + train)",
        "n_test": len(test), "n_selection": len(selection), "n_train": len(train),
    }


def label_subsets(train_clips: list[str], seed: int,
                  budgets: tuple[int, ...] = BUDGETS) -> dict[int, list[str]]:
    """Chaves ``clip/NNN`` dos L rótulos de cada orçamento, para uma semente.

    Um quadro sorteado por clipe; os clipes entram numa ordem sorteada, e o orçamento L pega os
    L primeiros. Assim, os orçamentos menores ficam contidos nos maiores.
    """
    if max(budgets) > len(train_clips):
        raise ValueError(f"orçamento {max(budgets)} maior que {len(train_clips)} clipes")
    rng = np.random.default_rng(seed)
    frames = rng.integers(1, FRAMES_PER_CLIP + 1, size=len(train_clips))
    order = rng.permutation(len(train_clips))
    keys = [f"{train_clips[i]}/{frames[i]:03d}" for i in order]
    return {b: keys[:b] for b in budgets}


def all_keys(clips: list[str]) -> list[str]:
    """As chaves dos 20 quadros de cada clipe."""
    return [f"{c}/{f:03d}" for c in clips for f in range(1, FRAMES_PER_CLIP + 1)]


def unlabeled_pool(train_clips: list[str], labeled: list[str]) -> list[str]:
    """Os recortes de treino fora dos rotulados, que entram com a anotação escondida."""
    taken = set(labeled)
    return [k for k in all_keys(train_clips) if k not in taken]
