"""Receita do D-FULL contada em iterações, com o conjunto de seleção no lugar da validação.

Funções puras que devolvem sobrescritas de config (chave com pontos → valor), aplicadas por
``scripts/pseudolabels/train_iters.py`` sobre ``configs/cenario_d.py``.

- 7.500 iterações divididas em fases de 30%, 40% e 30% (as 45/60/45 épocas do artigo, a
  50 iterações por época), com 4, 2 e 1 estágios congelados.
- Aquecimento pela fórmula do artigo convertida a 50 iterações por época.
- ``IterBasedTrainLoop`` com ``InfiniteSampler``: o ``DefaultSampler`` reinicia o dataloader
  quando o conjunto acaba, e o MMEngine dorme 2 s a cada reinício.
- Um checkpoint por fase, o de maior PCK@0,2 na seleção.
"""

from __future__ import annotations

TOTAL_ITERS = 7500
PHASE_FRACTIONS = (0.3, 0.4, 0.3)
FROZEN_STAGES = (4, 2, 1)
ITERS_PER_EPOCH = 50  # 3.200 recortes de treino do artigo em lotes de 64
VAL_INTERVAL = 250  # as 5 épocas do config do artigo
BATCH_SIZE = 64
FINETUNE_ITERS = 250
FINETUNE_VAL_INTERVAL = 50
FINETUNE_PHASE = 3  # otimizador e congelamento da fase 3

# Chaves que as sobrescritas podem tocar; o resto do config do D-FULL fica como está.
OVERRIDE_KEYS = {
    "work_dir", "load_from", "train_cfg", "param_scheduler", "optim_wrapper",
    "model.backbone.frozen_stages", "train_dataloader.batch_size", "train_dataloader.sampler",
    "train_dataloader.dataset", "val_dataloader.batch_size", "val_dataloader.dataset",
    "test_dataloader", "default_hooks.checkpoint", "log_processor",
}


def phase_iters(total: int = TOTAL_ITERS,
                fractions: tuple[float, ...] = PHASE_FRACTIONS) -> tuple[int, ...]:
    """Iterações de cada fase; a última fecha a soma exata."""
    head = [round(total * f) for f in fractions[:-1]]
    return (*head, total - sum(head))


def warmup_iters(iters: int) -> int:
    """Aquecimento do artigo (~10% das épocas, entre 1 e 5) convertido em iterações."""
    epochs = iters / ITERS_PER_EPOCH
    return ITERS_PER_EPOCH * max(1, min(5, round(epochs * 0.1)))


def scheduler(iters: int) -> list[dict]:
    """Aquecimento linear e cosseno até o fim da fase, por iteração."""
    warm = warmup_iters(iters)
    if warm >= iters:
        return [dict(type="LinearLR", start_factor=1e-3, begin=0, end=iters, by_epoch=False)]
    return [
        dict(type="LinearLR", start_factor=1e-3, begin=0, end=warm, by_epoch=False),
        dict(type="CosineAnnealingLR", eta_min=1e-6, begin=warm, end=iters, by_epoch=False),
    ]


def manifest_dataset(ann_file: str, pipeline: list, test_mode: bool = False) -> dict:
    return dict(type="ManifestPoseDataset", ann_file=str(ann_file), pipeline=pipeline,
                test_mode=test_mode, metainfo=dict(dataset_name="3dsp"))


def phase_overrides(
    *,
    iters: int,
    frozen_stages: int,
    load_from: str,
    work_dir: str,
    train_manifest: str,
    selection_manifest: str,
    train_pipeline: list,
    val_pipeline: list,
    optim_wrapper: dict,
    batch_size: int = BATCH_SIZE,
    val_interval: int = VAL_INTERVAL,
) -> dict:
    """Sobrescritas de uma fase de treino em iterações sobre o config do D-FULL."""
    val = manifest_dataset(selection_manifest, val_pipeline, test_mode=True)
    return {
        "work_dir": str(work_dir),
        "load_from": str(load_from),
        "train_cfg": dict(type="IterBasedTrainLoop", max_iters=iters,
                          val_interval=min(val_interval, iters)),
        "param_scheduler": scheduler(iters),
        "optim_wrapper": optim_wrapper,
        "model.backbone.frozen_stages": frozen_stages,
        "train_dataloader.batch_size": batch_size,
        "train_dataloader.sampler": dict(type="InfiniteSampler", shuffle=True),
        "train_dataloader.dataset": manifest_dataset(train_manifest, train_pipeline),
        "val_dataloader.batch_size": batch_size,
        "val_dataloader.dataset": val,
        "test_dataloader": dict(batch_size=batch_size, num_workers=4, persistent_workers=True,
                                sampler=dict(type="DefaultSampler", shuffle=False,
                                             round_up=False),
                                dataset=val),
        "default_hooks.checkpoint": dict(type="CheckpointHook", by_epoch=False, interval=-1,
                                         save_best="PCK", rule="greater", save_last=False),
        "log_processor": dict(type="LogProcessor", window_size=50, by_epoch=False),
    }


def choose_final(pck_phase2: float, pck_phase3: float) -> int:
    """Fase do modelo final: a 3 só quando supera a 2 na seleção (regra do ``train.py``)."""
    return 3 if pck_phase3 > pck_phase2 else 2


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Aplica sobrescritas com pontos numa cópia de um config em dicionário aninhado."""
    import copy

    out = copy.deepcopy(cfg)
    for key, value in overrides.items():
        obj = out
        *path, last = key.split(".")
        for part in path:
            obj = obj[part]
        obj[last] = value
    return out
