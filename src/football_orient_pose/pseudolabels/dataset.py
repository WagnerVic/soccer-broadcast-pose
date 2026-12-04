"""Dataset MMPose lido de um manifesto JSON: rótulos ou pseudo-rótulos com máscara 0/1.

É o único módulo de ``pseudolabels`` que importa MMPose. O metainfo é o H3WB do artigo, para o
checkpoint salvo levar o ``flip_indices`` certo.
"""

from __future__ import annotations

from mmengine.dataset import BaseDataset
from mmpose.registry import DATASETS

from football_orient_pose.finetuning.dataset import _H3WB_METAINFO
from football_orient_pose.pseudolabels.manifest import data_info, read_manifest


@DATASETS.register_module()
class ManifestPoseDataset(BaseDataset):
    """Recortes de um manifesto (``ann_file``), com a caixa do tamanho real da imagem."""

    METAINFO = _H3WB_METAINFO

    def load_data_list(self) -> list[dict]:
        items, _ = read_manifest(self.ann_file)
        flip = self.METAINFO["flip_indices"]
        return [data_info(it, i, flip) for i, it in enumerate(items)]
