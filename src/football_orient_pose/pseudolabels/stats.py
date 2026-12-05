"""Estatística das comparações: t pareado, Holm, bootstrap por clipe e fração recuperada."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

N_BOOT = 10_000
BOOT_SEED = 0


@dataclass(frozen=True)
class PairedTest:
    """t pareado bicaudal de ``a − b``."""

    mean_diff: float
    t: float
    p: float
    n: int


ZERO_SD = 1e-12  # abaixo disso o desvio é arredondamento


def paired_t(a: np.ndarray, b: np.ndarray) -> PairedTest:
    """Teste t pareado bicaudal sobre as diferenças ``a − b`` (ex.: uma por semente).

    Com desvio zero entre os pares, o t não é finito (NaN se a média também é zero, ±∞ se não) e
    quem chama decide o que fazer.
    """
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if d.ndim != 1 or len(d) < 2:
        raise ValueError(f"precisa de pelo menos 2 pares, recebeu forma {d.shape}")
    n = len(d)
    sd, mean = d.std(ddof=1), d.mean()
    if sd < ZERO_SD:
        t = np.nan if abs(mean) < ZERO_SD else np.copysign(np.inf, mean)
    else:
        t = mean / (sd / np.sqrt(n))
    p = 2 * sps.t.sf(abs(t), n - 1)
    return PairedTest(mean_diff=float(mean), t=float(t), p=float(p), n=n)


def holm(pvals: list[float]) -> list[float]:
    """p-valores ajustados por Holm (passo a passo descendente), na ordem de entrada."""
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


@dataclass(frozen=True)
class BootstrapCI:
    """Diferença média ``a − b`` entre clipes e o intervalo percentil."""

    mean_diff: float
    low: float
    high: float
    n_clips: int


def bootstrap_clips(
    a_by_clip: np.ndarray,
    b_by_clip: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    level: float = 0.95,
) -> BootstrapCI:
    """Intervalo da diferença média ``a − b`` reamostrando clipes com reposição.

    ``a_by_clip`` e ``b_by_clip`` têm uma métrica por clipe, já com a média das sementes,
    na mesma ordem de clipes.
    """
    d = np.asarray(a_by_clip, dtype=np.float64) - np.asarray(b_by_clip, dtype=np.float64)
    if d.ndim != 1:
        raise ValueError(f"esperava uma métrica por clipe, recebeu forma {d.shape}")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(1)
    alpha = (1 - level) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return BootstrapCI(float(d.mean()), float(low), float(high), len(d))


def recovered_fraction(model: np.ndarray, a: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Fração do caminho de A até F que o modelo percorre: (modelo − A) / (F − A)."""
    model, a, f = (np.asarray(x, dtype=np.float64) for x in (model, a, f))
    return (model - a) / (f - a)


def bootstrap_statistic(
    by_clip: list[np.ndarray],
    statistic,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    level: float = 0.95,
) -> BootstrapCI:
    """Intervalo de ``statistic(médias)`` reamostrando os mesmos clipes em todas as entradas.

    Cada entrada tem uma métrica por clipe, na mesma ordem. ``statistic`` recebe as médias (uma
    por entrada) e precisa aceitar vetores, para calcular todas as reamostras de uma vez. Com
    ``[a, b]`` e a diferença, dá o mesmo que ``bootstrap_clips``.
    """
    arrs = [np.asarray(x, dtype=np.float64) for x in by_clip]
    n = len(arrs[0])
    if any(x.shape != (n,) for x in arrs):
        raise ValueError("todas as entradas precisam de uma métrica por clipe, do mesmo tamanho")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.asarray(statistic(*[x[idx].mean(1) for x in arrs]), dtype=np.float64)
    alpha = (1 - level) / 2
    low, high = np.quantile(boots, [alpha, 1 - alpha])
    return BootstrapCI(float(statistic(*[x.mean() for x in arrs])), float(low), float(high), n)
