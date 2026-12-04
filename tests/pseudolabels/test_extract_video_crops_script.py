from __future__ import annotations

import configparser
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).parents[2]
W, H = 320, 240


def _load():
    spec = importlib.util.spec_from_file_location(
        "extract_video_crops_under_test", ROOT / "scripts/pseudolabels/extract_video_crops.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _video(path: Path, seconds: int = 4, fps: int = 10) -> Path:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(seconds * fps):
        out.write(np.full((H, W, 3), (i * 5) % 255, np.uint8))
    out.release()
    return path


GOOD = [100.0, 60.0, 150.0, 150.0]  # 50 × 90 px


class FakeDetector:
    """Caixas por chamada: um quadro bom, um close-up, um só com caixas ruins e um pulado."""

    def __init__(self):
        self.calls = 0
        self.frames = [
            [(GOOD, 0.9), ([10, 10, 40, 80], 0.2), ([200, 50, 220, 80], 0.9),
             ([0, 50, 40, 130], 0.9)],
            [(GOOD, 0.9), ([200, 20, 260, 140], 0.9)],  # 120 px > 0,4 · 240
            [([200, 50, 220, 80], 0.9)],
            [(GOOD, 0.9)],
        ]

    def detect(self, image):
        boxes = self.frames[self.calls]
        self.calls += 1
        return [(np.array(b, np.float32), s) for b, s in boxes]


def test_extracts_loose_crops_with_filters(tmp_path: Path) -> None:
    mod = _load()
    video = _video(tmp_path / "v.mp4")
    skip = tmp_path / "skip.json"
    skip.write_text(json.dumps([[2900, 3100]]))
    out = tmp_path / "crops"
    args = mod._parse_args(["--video", str(video), "--out-dir", str(out), "--skip", str(skip)])
    det = FakeDetector()
    s = mod.run(args, det)

    assert det.calls == 4 and s["n_frames"] == 4 and s["n_crops"] == 1
    assert s["dropped_frames"] == {"close-up": 1, "sem jogador": 1, "trecho pulado": 1}
    assert s["dropped_boxes"] == {"conf": 1, "altura": 2, "borda": 1}
    assert sorted(p.name for p in out.iterdir()) == ["extraction.json", "f000000"]
    clip = out / "f000000"
    img = cv2.imread(str(clip / "img" / "001.jpg"))
    assert img.shape == (100, 100, 3)
    rec = json.loads((clip / "crop_params" / "001.json").read_text())
    assert rec["crop_mode"] == "loose"
    # frouxo: quadrado de lado max(50, 90, 100) · 1,4 = 140 levado a 100
    assert rec["crop_params"]["scale"] == pytest.approx(100 / 140)
    assert rec["finisher_bbox_xyxy"] == GOOD
    ini = configparser.ConfigParser()
    ini.read(clip / "info.ini")
    assert ini["info"]["frame_index"] == "0" and ini["info"]["crop_mode"] == "loose"
    assert json.loads(ini["info"]["filtros"])["skip_ms"] == [[2900, 3100]]
    assert json.loads((out / "extraction.json").read_text())["n_crops"] == 1


def test_refuses_a_folder_with_content(tmp_path: Path) -> None:
    mod = _load()
    out = tmp_path / "crops"
    (out / "x").mkdir(parents=True)
    args = mod._parse_args(["--video", str(_video(tmp_path / "v.mp4")), "--out-dir", str(out)])
    with pytest.raises(FileExistsError):
        mod.run(args, FakeDetector())
