#!/usr/bin/env python
"""Confere, dentro do Docker de fine-tuning, o que o código de pseudo-rótulos supõe do MMPose.

Cada verificação imprime OK ou FALHOU e um detalhe; o script sai com código 1 se alguma falhar.
As comparações numéricas entre dois caminhos de cálculo (``predict_many`` contra ``predict``)
não falham: acima da tolerância viram AVISO, com a diferença, e a rodada segue. A diferença ali
depende da placa (o TF32 da A100/4090 arredonda diferente em lote e uma a uma), não do código.
Tudo vai para ``--report-dir`` (``runs/contrato_mmpose``, no Drive), um JSON por execução.

1. Versões instaladas (o Dockerfile não fixa a do mmpose).
2. O ``SimCCLabel`` copia a visibilidade para o peso: máscara 0/1 vira peso 0/1.
3. O ``RandomFlip`` espelha ``x`` como ``(w − 1) − x`` e troca a visibilidade com os pares.
4. O MMEngine tem o ``InfiniteSampler`` e o reinício do dataloader dorme 2 s.
5. Nome do checkpoint salvo pelo ``CheckpointHook`` com ``by_epoch=False``.
6. Com ``--checkpoint``: metainfo H3WB no checkpoint, ``flip_test`` desligável depois do
   ``init_model`` e ``predict_many`` igual ao ``predict``.
7. Com ``--manifest``: o pipeline de treino gera ``keypoint_weights`` iguais à máscara do
   manifesto, com e sem espelhamento. Usa o primeiro item com todas as articulações visíveis
   dentro da imagem (uma de fora pode perder o peso no ``SimCCLabel`` sem haver defeito). Se a
   máscara dele for simétrica, uma articulação de um lado é zerada antes, para o espelhamento
   ter de trocar os lados.

Uso (na 4090):
    make docker-run CMD="python scripts/pseudolabels/check_mmpose_contract.py \\
        --checkpoint runs/<run>/seed_1/cenario_D/best_PCK.pth --config configs/cenario_d.py"
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from mmpose.utils import register_all_modules

register_all_modules()

from football_orient_pose.utils.keypoint_mapping import H3WB_COMPUTED_IDS, H3WB_FLIP_INDICES

RESULTS: list[tuple[str, str, str]] = []   # (nome, OK | FALHOU | AVISO, detalhe)


def check(name: str, ok: bool, detail: str = "") -> None:
    _record(name, "OK" if ok else "FALHOU", detail)


def compare(name: str, got: np.ndarray, want: np.ndarray, atol: float = 1e-3) -> None:
    """Dois caminhos do mesmo cálculo: acima de ``atol`` é AVISO (com a diferença), não falha."""
    diff = float(np.abs(np.asarray(got) - np.asarray(want)).max())
    _record(name, "OK" if diff <= atol else "AVISO", f"máx |Δ| = {diff:.2e}")


def _record(name: str, status: str, detail: str) -> None:
    RESULTS.append((name, status, detail))
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))


def write_report(report_dir: Path) -> Path:
    """Um JSON por execução, com a placa e cada verificação (avisos incluídos)."""
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{gpu.replace(' ', '_')}.json"
    path.write_text(json.dumps(
        {"gpu": gpu, "verificacoes": [{"nome": n, "status": s, "detalhe": d}
                                      for n, s, d in RESULTS]}, indent=2, ensure_ascii=False))
    print(f"relatório → {path}")
    return path


def exit_code() -> int:
    """1 se alguma verificação FALHOU; AVISO não conta."""
    return 1 if any(s == "FALHOU" for _, s, _ in RESULTS) else 0


def versions() -> None:
    import mmcv
    import mmengine
    import mmpose
    import sklearn
    import torch

    detail = (f"mmpose {mmpose.__version__}, mmengine {mmengine.__version__}, "
              f"mmcv {mmcv.__version__}, torch {torch.__version__}, numpy {np.__version__}, "
              f"scikit-learn {sklearn.__version__}")
    check("versões", True, detail)


def simcc_weights(config: str) -> None:
    from mmengine.config import Config
    from mmpose.registry import KEYPOINT_CODECS

    codec = KEYPOINT_CODECS.build(Config.fromfile(config).codec)
    kps = np.random.default_rng(0).uniform(40, 240, size=(1, 17, 2)).astype(np.float32)
    mask = np.ones((1, 17), dtype=np.float32)
    mask[0, H3WB_COMPUTED_IDS] = 0
    mask[0, 5] = 0
    enc = codec.encode(kps, mask)
    check("SimCCLabel: peso = máscara 0/1", np.array_equal(enc["keypoint_weights"], mask),
          f"pesos {enc['keypoint_weights'][0].tolist()}")
    soft = mask.copy()
    soft[0, 2] = 0.3
    enc = codec.encode(kps, soft)
    detail = (f"vis 0,3 → peso {enc['keypoint_weights'][0, 2]:.2f}, "
              f"soma do alvo x {enc['keypoint_x_labels'][0, 2].sum():.3f}")
    check("SimCCLabel: visibilidade fracionária não vira peso suave (só informativo)", True, detail)


def random_flip() -> None:
    from mmpose.datasets.transforms import RandomFlip

    h, w = 134, 100
    kps = np.random.default_rng(1).uniform(5, 95, size=(1, 17, 2)).astype(np.float32)
    vis = np.ones((1, 17), dtype=np.float32)
    vis[0, [2, 12]] = 0  # joelho esquerdo e cotovelo direito
    results = dict(
        img=np.zeros((h, w, 3), np.uint8), img_shape=(h, w), ori_shape=(h, w),
        keypoints=kps.copy(), keypoints_visible=vis.copy(), flip_indices=H3WB_FLIP_INDICES,
        bbox=np.array([[0, 0, w, h]], np.float32),
        bbox_center=np.array([[w / 2, h / 2]], np.float32),
        bbox_scale=np.array([[w, h]], np.float32),
    )
    out = RandomFlip(prob=1.0, direction="horizontal")(results)
    want_x = (w - 1) - kps[0, H3WB_FLIP_INDICES, 0]
    check("RandomFlip: x' = (w − 1) − x com troca de pares",
          np.allclose(out["keypoints"][0, :, 0], want_x, atol=1e-4))
    check("RandomFlip: visibilidade trocada com os pares",
          np.array_equal(out["keypoints_visible"][0], vis[0, H3WB_FLIP_INDICES]),
          f"vis {out['keypoints_visible'][0].tolist()}")


def iter_loop() -> None:
    from mmengine.registry import DATA_SAMPLERS
    from mmengine.runner import loops

    check("InfiniteSampler registrado", DATA_SAMPLERS.get("InfiniteSampler") is not None)
    src = inspect.getsource(loops._InfiniteDataloaderIterator)
    check("reinício do dataloader dorme 2 s (motivo do InfiniteSampler)",
          "time.sleep(2)" in src)


def checkpoint_name() -> None:
    from mmengine.hooks import CheckpointHook

    src = inspect.getsource(CheckpointHook)
    lines = [ln.strip() for ln in src.splitlines() if "best_ckpt_name" in ln and "=" in ln]
    hook = CheckpointHook(by_epoch=False, interval=-1, save_best="PCK", rule="greater",
                          save_last=False)
    detail = f"filename_tmpl={hook.filename_tmpl!r}; {lines[:1]}"
    check("CheckpointHook por iteração grava best_PCK_iter_N.pth",
          hook.filename_tmpl == "iter_{}.pth" and any("best_" in ln for ln in lines), detail)


def model_checks(checkpoint: str, config: str, device: str, image: Path | None) -> None:
    import cv2

    from football_orient_pose.estimators.rtmpose import RTMPoseFinetunedEstimator

    est = RTMPoseFinetunedEstimator(checkpoint, config, device=device)
    meta = est._model.dataset_meta or {}
    check("checkpoint traz flip_indices H3WB",
          list(meta.get("flip_indices", [])) == H3WB_FLIP_INDICES,
          f"{meta.get('dataset_name')}: {meta.get('flip_indices')}")
    check("flip_test ligado no config do artigo", est.flip_test, f"test_cfg={est._model.test_cfg}")

    if image is None:
        image = next(Path("data/3dsp/train").glob("*/img/001.jpg"))
    imgs = [cv2.imread(str(image))]
    imgs.append(cv2.resize(imgs[0], (100, 134)))  # um recorte alto, como os 801 do 3DSP
    with_flip = [est.predict(i) for i in imgs]
    compare("predict_many = predict (com espelhamento)", est.predict_many(imgs),
            np.stack(with_flip))

    single = RTMPoseFinetunedEstimator(checkpoint, config, device=device, flip_test=False)
    check("flip_test=False desliga o espelhamento", not single.flip_test,
          f"test_cfg={single._model.test_cfg}")
    no_flip = [single.predict(i) for i in imgs]
    diff = float(np.abs(np.stack(no_flip) - np.stack(with_flip))[..., :2].max())
    check("passada simples difere da combinada", diff > 1e-3, f"máx |Δ| = {diff:.3f} px")
    compare("predict_many = predict (passada simples)", single.predict_many(imgs),
            np.stack(no_flip))

    batch = [imgs[0]] * 768
    t0 = time.time()
    single.predict_many(batch, batch_size=64)
    check("vazão do predict_many (informativo)", True,
          f"{len(batch) / (time.time() - t0):.0f} imagens/s em lotes de 64")


def manifest_weights(manifest: Path, config: str) -> None:
    import copy

    from mmengine.config import Config
    from mmengine.dataset import Compose

    from football_orient_pose.pseudolabels.dataset import ManifestPoseDataset
    from football_orient_pose.pseudolabels.manifest import first_item_inside, read_manifest

    idx = first_item_inside(read_manifest(manifest)[0])
    cfg = Config.fromfile(config)
    for prob in (0.0, 1.0):
        pipeline = []
        for t in copy.deepcopy(cfg.train_pipeline):
            if t["type"] == "RandomBBoxTransform":
                continue  # sem deslocamento: nenhum joint sai do recorte
            if t["type"] == "RandomFlip":
                t["prob"] = prob
            pipeline.append(t)
        ds = ManifestPoseDataset(ann_file=str(manifest), pipeline=[], test_mode=True)
        info = ds[idx]
        vis = info["keypoints_visible"]
        if np.array_equal(vis[0], vis[0, H3WB_FLIP_INDICES]):
            # máscara simétrica não prova a troca de lados: zera uma articulação de um lado
            vis[0, next(j for j, f in enumerate(H3WB_FLIP_INDICES) if f != j)] = 0.0
        mask = np.asarray(vis[0], dtype=np.float32)
        want = mask[H3WB_FLIP_INDICES] if prob == 1.0 else mask
        out = Compose(pipeline)(copy.deepcopy(info))
        got = out["data_samples"].gt_instance_labels.keypoint_weights.numpy()[0]
        check(f"keypoint_weights = máscara do manifesto (item {idx}, flip prob {prob:.0f})",
              np.array_equal(got, want), f"pesos {got.tolist()}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/cenario_d.py")
    p.add_argument("--checkpoint", default=None, help="Um D-FULL (best_PCK.pth)")
    p.add_argument("--image", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=None, help="Manifesto com máscara parcial")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--report-dir", type=Path, default=Path("runs/contrato_mmpose"))
    args = p.parse_args()

    versions()
    simcc_weights(args.config)
    random_flip()
    iter_loop()
    checkpoint_name()
    if args.checkpoint:
        model_checks(args.checkpoint, args.config, args.device, args.image)
    if args.manifest:
        manifest_weights(args.manifest, args.config)

    counts = {s: sum(1 for _, st, _ in RESULTS if st == s) for s in ("OK", "AVISO", "FALHOU")}
    print(f"\n{counts['OK']} OK, {counts['AVISO']} avisos, {counts['FALHOU']} falhas "
          f"em {len(RESULTS)} verificações")
    write_report(args.report_dir)
    sys.exit(exit_code())


if __name__ == "__main__":
    main()
