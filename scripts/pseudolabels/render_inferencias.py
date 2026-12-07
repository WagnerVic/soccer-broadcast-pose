#!/usr/bin/env python
"""Desenha a pose prevista por cada braço em cada recorte de teste, uma pasta por braço.

Lê ``seed_<s>/<braço>/preds_test.npz`` de cada braço que existir (A, B e C de cada L, F, F2x, Fp)
e o Fm (moda das 12 vistas de ``F/views_test.npz``, com as derivadas pela fórmula). As imagens
vêm de ``<data-dir>/train/<clipe>/img/<quadro>.jpg``. Cada recorte sai ampliado, com o esqueleto
previsto em amarelo, as articulações previstas que acertam (PCK@0,2) em verde e as que erram em
vermelho, e o gabarito como círculo magenta vazado. O jogo de cada clipe vem do campo ``game`` do
``<data-dir>/train/<clipe>/info.ini``.

Saída:
    <out-dir>/<braço>/<jogo>/<clipe>/<quadro>.jpg
    <out-dir>/<braço>/index.csv     jogo, PCK@0,2 e erro médio de cada recorte, do pior ao melhor
    <out-dir>/index.csv             PCK@0,2 de cada recorte em todos os braços, lado a lado

Não roda modelo nenhum: só lê as predições gravadas e desenha.

Uso (no Mac):
    python scripts/pseudolabels/render_inferencias.py --run-dir runs/<run> --seed 1 \\
        --data-dir data --out-dir outputs/inferencias
"""

from __future__ import annotations

import argparse
import configparser
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from figuras_qualitativas import EDGES, image_path

from football_orient_pose.pseudolabels.density import pose_mode
from football_orient_pose.pseudolabels.scoring import joint_errors, joint_hits
from football_orient_pose.utils.keypoint_mapping import H3WB_PREDICTED_IDS

ARMS = ("L50/A", "L50/B", "L50/C", "L150/A", "L150/B", "L150/C", "F", "F2x", "Fp")
SCALE = 3
# cores em BGR
YELLOW, GREEN, RED = (0, 255, 255), (0, 200, 0), (0, 0, 255)
MAGENTA, WHITE = (255, 0, 255), (255, 255, 255)


def load_arms(run_seed: Path) -> dict[str, dict]:
    """Predições de cada braço disponível: ``pred``, ``gt``, ``clip_id``, ``frame_idx``."""
    out = {}
    for arm in ARMS:
        f = run_seed / arm / "preds_test.npz"
        if f.exists():
            z = np.load(f)
            out[arm.replace("/", "-")] = {k: z[k] for k in ("pred", "gt", "clip_id", "frame_idx")}
    vt = run_seed / "F" / "views_test.npz"
    if vt.exists():
        z = np.load(vt)
        out["Fm"] = {"pred": pose_mode(z["views"]).astype(np.float64), "gt": z["gt"],
                     "clip_id": z["clip_id"], "frame_idx": z["frame_idx"]}
    return out


def game_folder(data_dir: Path, clip: str) -> str:
    """Nome de pasta do jogo do clipe: ``2015-02-21 - 18-00 Chelsea 1 - 1 Burnley`` vira
    ``2015-02-21_Chelsea_1-1_Burnley``. Sem ``info.ini``, ``jogo_desconhecido``."""
    ini = configparser.ConfigParser()
    if not ini.read(data_dir / "train" / clip / "info.ini") or not ini.has_option("info", "game"):
        return "jogo_desconhecido"
    game = ini.get("info", "game").strip()
    m = re.match(r"^(\d{4}-\d{2}-\d{2}) - \d{2}-\d{2} (.*)$", game)
    if m:
        game = f"{m[1]} {m[2]}"
    game = re.sub(r"\s*-\s*", "-", game)
    return re.sub(r"[^\w.-]+", "_", game).strip("_")


def frame_scores(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Acerto por articulação (N, 17), PCK@0,2 do quadro (17) e erro médio (13 previstas)."""
    hits = joint_hits(pred, gt, 0.2, "width")
    pck = np.nanmean(hits, axis=1)
    err = joint_errors(pred, gt)[:, H3WB_PREDICTED_IDS].mean(1)
    return hits, pck, err


def draw(img: np.ndarray, pred: np.ndarray, gt: np.ndarray, hits: np.ndarray, title: str,
         scale: int = SCALE) -> np.ndarray:
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    p = (np.asarray(pred, dtype=np.float64) * scale).round().astype(int)
    g = (np.asarray(gt, dtype=np.float64) * scale).round().astype(int)
    for a, b in EDGES:
        cv2.line(big, tuple(p[a]), tuple(p[b]), YELLOW, 2, cv2.LINE_AA)
    for j in H3WB_PREDICTED_IDS:
        cv2.circle(big, tuple(g[j]), 6, MAGENTA, 2, cv2.LINE_AA)
        cv2.circle(big, tuple(p[j]), 4, GREEN if hits[j] == 1 else RED, -1, cv2.LINE_AA)
    cv2.rectangle(big, (0, 0), (big.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(big, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    return big


def render(run_seed: Path, data_dir: Path, out_dir: Path, scale: int = SCALE) -> dict:
    arms = load_arms(run_seed)
    if not arms:
        raise FileNotFoundError(f"nenhum preds_test.npz em {run_seed}")
    table: dict[str, dict[str, float]] = {}
    cache: dict[str, np.ndarray] = {}
    games: dict[str, str] = {}
    for arm, d in arms.items():
        hits, pck, err = frame_scores(d["pred"], d["gt"])
        folder = out_dir / arm
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, (c, f) in enumerate(zip(d["clip_id"], d["frame_idx"])):
            key = f"{str(c)}/{int(f):03d}"
            game = games.setdefault(str(c), game_folder(data_dir, str(c)))
            if key not in cache:
                img = cv2.imread(str(image_path(data_dir, key)))
                if img is None:
                    raise FileNotFoundError(f"imagem do recorte {key} não encontrada")
                cache[key] = img
            title = f"{arm}  {key}  PCK@0,2 {100 * pck[i]:.0f}%"
            out = draw(cache[key], d["pred"][i], d["gt"][i], hits[i], title, scale)
            rel = Path(game) / str(c) / f"{int(f):03d}.jpg"
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / rel), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
            rows.append((key, game, float(pck[i]), float(err[i]), rel.as_posix()))
            table.setdefault(key, {})[arm] = float(pck[i])
        rows.sort(key=lambda r: (r[2], -r[3]))
        with open(folder / "index.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["recorte", "jogo", "pck_02", "erro_medio_px", "imagem"])
            for key, game, p, e, rel in rows:
                w.writerow([key, game, f"{p:.4f}", f"{e:.2f}", rel])
        print(f"{arm}: {len(rows)} recortes, PCK@0,2 {100 * np.nanmean(pck):.2f}% → {folder}")
    names = list(arms)
    with open(out_dir / "index.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["recorte", "jogo", *names])
        for key in sorted(table):
            cells = (f"{table[key][a]:.4f}" if a in table[key] else "" for a in names)
            w.writerow([key, games[key.split("/")[0]], *cells])
    return {"arms": names, "n_crops": len(table), "games": sorted(set(games.values()))}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/inferencias"))
    p.add_argument("--scale", type=int, default=SCALE)
    args = p.parse_args(argv)
    r = render(args.run_dir / f"seed_{args.seed}", args.data_dir, args.out_dir, args.scale)
    print(f"→ {args.out_dir} ({len(r['arms'])} braços, {len(r['games'])} jogos, "
          f"{r['n_crops']} recortes)")


if __name__ == "__main__":
    main()
