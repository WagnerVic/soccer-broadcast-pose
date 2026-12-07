"""As duas regras de pseudo-rótulo sobre as 12 predições de cada recorte sem anotação.

Regra fixa (artigo-base): a predição da imagem original vira o rótulo; por articulação, ficam
os 60% mais estáveis, medindo a estabilidade pelo erro quadrático médio entre a predição
original e as outras 11.

Regra por densidade: a moda das 12 predições vira o rótulo; por articulação, uma mistura de 2
gaussianas sobre a dispersão em torno da moda e a confiança separa um grupo "confiável", e o
tamanho desse grupo dá quantos manter; ficam os melhores na soma dos postos de dispersão e
confiança.

Nas duas, a confiança é a da imagem original, e uma articulação com confiança abaixo do
percentil 5 (da própria articulação, no conjunto todo) nunca é mantida. As 4 articulações
derivadas nunca são mantidas.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from football_orient_pose.pseudolabels.density import BANDWIDTH_PX, dispersion, pose_mode
from football_orient_pose.utils.keypoint_mapping import H3WB_PREDICTED_IDS, derive_h3wb_centers

FIXED_RATIO = 0.6
FLOOR_PERCENTILE = 5.0
DISP_EPS = 1e-2  # px²: evita log(0) quando as 12 predições coincidem


@dataclass
class Selection:
    """Pseudo-rótulos (N, 17, 2), máscara (N, 17) e números da regra por articulação."""

    keypoints: np.ndarray
    keep: np.ndarray
    stats: dict


def rank01(score: np.ndarray) -> np.ndarray:
    """Posto de cada linha em [0, 1] por coluna; maior escore = posto maior."""
    score = np.asarray(score)
    n = len(score)
    ranks = np.argsort(np.argsort(score, axis=0, kind="stable"), axis=0).astype(np.float64)
    return ranks / max(n - 1, 1)


def view0_confidence(views: np.ndarray) -> np.ndarray:
    """Confiança da predição na imagem original, (N, 17)."""
    return np.asarray(views)[:, 0, :, 2].astype(np.float64)


def confidence_floor(conf: np.ndarray, percentile: float = FLOOR_PERCENTILE) -> np.ndarray:
    """Piso por articulação: o percentil das confianças dela no conjunto, (17,)."""
    return np.percentile(conf, percentile, axis=0)


def ludwig_stability(views: np.ndarray) -> np.ndarray:
    """Erro quadrático médio entre a predição original e as outras 11, (N, 17); menor = estável."""
    xy = np.asarray(views, dtype=np.float64)[..., :2]
    return ((xy[:, 1:] - xy[:, :1]) ** 2).sum(-1).mean(1)


def _keep_top(score: np.ndarray, eligible: np.ndarray, fraction: np.ndarray) -> np.ndarray:
    """Por articulação, mantém a fração pedida dos elegíveis com maior escore."""
    keep = np.zeros_like(eligible)
    for j in H3WB_PREDICTED_IDS:
        idx = np.flatnonzero(eligible[:, j])
        n_keep = int(round(fraction[j] * len(idx)))
        if n_keep == 0:
            continue
        order = idx[np.argsort(-score[idx, j], kind="stable")]
        keep[order[:n_keep], j] = True
    return keep


def _eligible(conf: np.ndarray, percentile: float) -> tuple[np.ndarray, np.ndarray]:
    """Acima do piso de confiança; as derivadas ficam de fora porque só as 13 são percorridas."""
    floor = confidence_floor(conf, percentile)
    return conf >= floor[None], floor


def _per_joint(values: np.ndarray) -> dict[str, float]:
    return {str(j): round(float(values[j]), 6) for j in H3WB_PREDICTED_IDS}


def mixture_features(spread: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Variáveis da mistura de uma articulação, (n, 2): −log(dispersão + ε) e confiança."""
    return np.stack([-np.log(spread + DISP_EPS), conf], axis=1)


def fit_mixtures(features: np.ndarray, seed: int = 0,
                 ks: tuple[int, ...] = (1, 2, 3)) -> tuple[np.ndarray, dict]:
    """Padroniza as variáveis e ajusta uma mistura de gaussianas (EM) para cada k.

    Devolve os escores padronizados e ``{k: mistura ajustada}``; ``fits[k].bic(z)`` dá o BIC.
    """
    from sklearn.mixture import GaussianMixture

    z = np.asarray(features, dtype=np.float64)
    z = (z - z.mean(0)) / (z.std(0) + 1e-9)
    fits = {k: GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed).fit(z)
            for k in ks}
    return z, fits


def mixture_posterior(features: np.ndarray, seed: int = 0) -> tuple[np.ndarray, float, int]:
    """Mistura de 2 gaussianas (EM) sobre escores padronizados, sem rótulo.

    ``features`` (n, d) com "maior = mais confiável" em todas as colunas. Devolve a posterior do
    componente confiável (o de maior média na primeira coluna), o peso dele e o número de
    componentes (1 a 3) que o BIC preferiria, só para registro.
    """
    z, fits = fit_mixtures(features, seed)
    best_k = min(fits, key=lambda k: fits[k].bic(z))
    gm = fits[2]
    c = int(np.argmax(gm.means_[:, 0]))
    return gm.predict_proba(z)[:, c], float(gm.weights_[c]), int(best_k)


def select(views: np.ndarray, *, label: str, ranking: str, quantity: str, seed: int = 0,
           ratio: float = FIXED_RATIO, bandwidth: float = BANDWIDTH_PX,
           floor_percentile: float = FLOOR_PERCENTILE) -> Selection:
    """Regra geral, um ingrediente por escolha.

    - ``label``: ``"view0"`` (a predição original) ou ``"mode"`` (a moda das 12).
    - ``ranking``: ``"stability"``, ``"confidence"`` ou ``"both"`` (soma dos postos). A
      estabilidade é medida em torno do rótulo: contra a vista 0 (artigo-base) ou contra a moda.
    - ``quantity``: ``"fixed"`` (``ratio`` dos elegíveis) ou ``"mixture"`` (a fração com
      posterior > 0,5 na mistura de 2 gaussianas sobre estabilidade e confiança).
    """
    views = np.asarray(views)
    conf = view0_confidence(views)
    eligible, floor = _eligible(conf, floor_percentile)
    if label == "view0":
        keypoints = derive_h3wb_centers(views[:, 0, :, :2].astype(np.float64))
        spread = ludwig_stability(views)
    elif label == "mode":
        keypoints = pose_mode(views, bandwidth).astype(np.float64)
        spread = dispersion(views, keypoints).astype(np.float64)
    else:
        raise ValueError(f"rótulo desconhecido: {label}")

    score = np.zeros_like(conf)
    fraction = np.full(17, ratio)
    weight = np.full(17, np.nan)
    bic_k = np.zeros(17, dtype=int)
    for j in H3WB_PREDICTED_IDS:
        idx = np.flatnonzero(eligible[:, j])
        st, cf = -spread[idx, j], conf[idx, j]
        score[idx, j] = {"stability": lambda: rank01(st), "confidence": lambda: rank01(cf),
                         "both": lambda: rank01(st) + rank01(cf)}[ranking]()
        if quantity == "mixture":
            feats = mixture_features(spread[idx, j], cf)
            post, weight[j], bic_k[j] = mixture_posterior(feats, seed)
            fraction[j] = float((post > 0.5).mean())
        elif quantity != "fixed":
            raise ValueError(f"quantidade desconhecida: {quantity}")
    keep = _keep_top(score, eligible, fraction)

    stats = {
        "label": label, "ranking": ranking, "quantity": quantity,
        "floor_percentile": floor_percentile, "floor": _per_joint(floor),
        "kept_fraction": _per_joint(keep.mean(0)),
        "kept_fraction_total": float(keep[:, H3WB_PREDICTED_IDS].mean()),
    }
    if label == "mode":
        stats["bandwidth_px"] = bandwidth
    if quantity == "fixed":
        stats["ratio"] = ratio
    else:
        stats.update(seed=seed, mixture_fraction=_per_joint(fraction),
                     mixture_weight=_per_joint(weight),
                     bic_best_k={str(j): int(bic_k[j]) for j in H3WB_PREDICTED_IDS})
    return Selection(keypoints, keep, stats)


def select_fixed_ratio(views: np.ndarray, ratio: float = FIXED_RATIO,
                       floor_percentile: float = FLOOR_PERCENTILE) -> Selection:
    """Regra fixa: predição original, os 60% mais estáveis entre os acima do piso."""
    sel = select(views, label="view0", ranking="stability", quantity="fixed", ratio=ratio,
                 floor_percentile=floor_percentile)
    sel.stats["rule"] = "fixed_ratio"
    return sel


def select_density(views: np.ndarray, seed: int = 0, bandwidth: float = BANDWIDTH_PX,
                   floor_percentile: float = FLOOR_PERCENTILE) -> Selection:
    """Regra por densidade: moda, quantidade pela mistura, ordem pela soma dos postos."""
    sel = select(views, label="mode", ranking="both", quantity="mixture", seed=seed,
                 bandwidth=bandwidth, floor_percentile=floor_percentile)
    sel.stats["rule"] = "density"
    return sel
