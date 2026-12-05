"""Funções que os notebooks do Colab (notebooks/colab/) usam entre as chamadas aos scripts.

Só encanamento: rodar um comando mostrando a saída na célula, achar os D-FULL, conferir a
Etapa 1 contra a Tabela III e podar checkpoints de fase. Nenhuma conta do experimento mora aqui.
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

REPLICA_SEED = "726553664"


def sh(cmd: str) -> None:
    """Roda ``cmd`` no bash, repassa a saída linha a linha e levanta erro se o código não for 0.

    O ``!`` do IPython não interrompe o notebook numa falha; com isto, o papermill para na
    célula que falhou.
    """
    print(f"$ {cmd}", flush=True)
    proc = subprocess.Popen(cmd, shell=True, executable="/bin/bash", stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"código {proc.returncode}: {cmd}")


def dfull_checkpoints(root: Path) -> dict[str, Path]:
    """``{seed_N: .../seed_N/cenario_D/best_PCK.pth}``; exige os 10 modelos da Tabela III."""
    found = {p.parents[1].name: p for p in sorted(root.glob("*/cenario_D/best_PCK.pth"))}
    if len(found) != 10:
        raise RuntimeError(f"{len(found)} D-FULL em {root}, esperados 10: {sorted(found)}")
    return found


def _table3_seed(name: str) -> str:
    return name.removeprefix("seed_")


def check_dfull_pck(fm_root: Path, table3: Path, tol_pp: float = 0.05) -> list[dict]:
    """Compara o PCK@0,2 de cada ``fm_root/<seed_N>/tables/*.json`` com a linha D-FULL/val.

    O JSON guarda fração e a CSV, porcentagem. Levanta erro se algum modelo faltar ou passar de
    ``tol_pp`` pontos percentuais de diferença.
    """
    expected = {}
    with open(table3, newline="") as f:
        for row in csv.DictReader(f):
            if row["scenario"] == "D-FULL" and row["split"] == "val":
                expected[row["seed"]] = float(row["pck_02"])
    rows, bad = [], []
    for d in sorted(p for p in fm_root.iterdir() if p.is_dir() and p.name.startswith("seed_")):
        tables = sorted((d / "tables").glob("*.json"))
        if not tables:
            bad.append(f"{d.name}: sem tabela")
            continue
        got = 100 * json.loads(tables[0].read_text())["pck_02"]
        ref = expected.get(_table3_seed(d.name))
        if ref is None:
            bad.append(f"{d.name}: sem linha D-FULL/val na Tabela III")
            continue
        rows.append({"modelo": d.name, "colab": round(got, 4), "tabela": ref,
                     "diferenca_pp": round(got - ref, 4)})
        if abs(got - ref) > tol_pp:
            bad.append(f"{d.name}: {got:.4f} contra {ref:.4f}")
    if len(rows) != 10 and not bad:
        bad.append(f"{len(rows)} modelos conferidos, esperados 10")
    for r in rows:
        print(f"{r['modelo']:<16} colab {r['colab']:>8.4f}  tabela {r['tabela']:>8.4f}  "
              f"Δ {r['diferenca_pp']:+.4f} pp")
    if bad:
        raise RuntimeError("Etapa 1 não reproduz a Tabela III: " + "; ".join(bad))
    return rows


def prune_phase_checkpoints(run_dir: Path, apply: bool = False) -> list[Path]:
    """Checkpoints de fase que podem sair: os de treinos já concluídos.

    Um treino concluído tem ``best_PCK.pth`` e ``selection.json`` na pasta; só esse
    ``best_PCK.pth`` é lido pelos passos seguintes. Com ``apply=False`` só lista.
    """
    victims = []
    for best in sorted(run_dir.rglob("best_PCK.pth")):
        work = best.parent
        if not (work / "selection.json").exists():
            continue
        victims += sorted(work.glob("fase*/best_PCK_iter_*.pth"))
    gb = sum(p.stat().st_size for p in victims) / 2**30
    if apply:
        for p in victims:
            p.unlink()
    print(f"{len(victims)} checkpoints de fase ({gb:.1f} GB) "
          f"{'apagados' if apply else 'podem sair'}")
    return victims
