"""Funções que os notebooks do Colab (notebooks/colab/) usam entre as chamadas aos scripts.

Só encanamento: rodar um comando mostrando a saída na célula, conferir a Etapa 1 contra a
Tabela III, guardar e conferir os parâmetros da campanha, montar as chamadas do run_arms,
cuidar dos recortes do Brasil e podar checkpoints de fase. Nenhuma conta do experimento mora aqui.
"""

from __future__ import annotations

import csv
import json
import shutil
import statistics
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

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


def check_dfull_pck(fm_root: Path, table3: Path, tol_pp: float = 0.1,
                    only: list[str] | None = None) -> list[dict]:
    """Compara o PCK@0,2 de cada ``fm_root/<seed_N>/tables/*.json`` com a linha D-FULL/val.

    O JSON guarda fração e a CSV, porcentagem. Levanta erro só no que é estrutural: faltar algum
    dos 10 modelos, uma tabela ou a linha da semente. A diferença de PCK acima de ``tol_pp`` é
    um aviso, não um erro: impresso e gravado em ``fm_root/conferencia_tabela3.json`` (no Drive),
    com a diferença de cada modelo, para ser lido depois. Com ``only``, confere só esses
    modelos: a semente 1, antes de gastar GPU com as outras.

    Cada ponto do PCK no teste (800 recortes × 17 articulações) vale ~0,0074 pp; trocar de placa
    move alguns pontos que estão na borda do limiar (na T4, até 7 deles, 0,051 pp).
    """
    expected = {}
    with open(table3, newline="") as f:
        for row in csv.DictReader(f):
            if row["scenario"] == "D-FULL" and row["split"] == "val":
                expected[row["seed"]] = float(row["pck_02"])
    expected_n = len(only) if only else 10
    rows, bad, warnings = [], [], []
    for d in sorted(p for p in fm_root.iterdir() if p.is_dir() and p.name.startswith("seed_")
                    and (only is None or p.name in only)):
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
            warnings.append(f"{d.name}: {got:.4f} contra {ref:.4f} ({got - ref:+.4f} pp)")
    if len(rows) != expected_n and not bad:
        bad.append(f"{len(rows)} modelos conferidos, esperados {expected_n}")
    for r in rows:
        print(f"{r['modelo']:<16} colab {r['colab']:>8.4f}  tabela {r['tabela']:>8.4f}  "
              f"Δ {r['diferenca_pp']:+.4f} pp")
    if bad:
        raise RuntimeError("Etapa 1 não reproduz a Tabela III: " + "; ".join(bad))
    for w in warnings:
        print(f"[AVISO] diferença acima de {tol_pp} pp: {w}")
    (fm_root / "conferencia_tabela3.json").write_text(json.dumps(
        {"quando": datetime.now().isoformat(timespec="seconds"), "tol_pp": tol_pp,
         "linhas": rows, "avisos": warnings}, indent=2, ensure_ascii=False))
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


def npz_ok(path: Path) -> bool:
    """O arquivo existe e abre inteiro. Uma queda no meio da gravação no Drive deixa um .npz
    cortado, que existe mas não abre."""
    try:
        with np.load(path) as z:
            for k in z.files:
                z[k]
        return True
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return False


# ── ambiente conferido pela Etapa 1 ──────────────────────────────────────────────────────────


def mark_environment_ok(path: Path, rows: list[dict], commit: str, stamp: str) -> None:
    """Grava que este ambiente reproduziu a Tabela III. ``stamp`` identifica o venv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"commit": commit, "venv": stamp, "modelos": len(rows),
                                "quando": datetime.now().isoformat(timespec="seconds")},
                               indent=2))
    print(f"ambiente conferido → {path}")


def require_environment_ok(path: Path, stamp: str) -> dict:
    """Para se a Etapa 1 não conferiu este ambiente (o mesmo venv) contra a Tabela III."""
    if not path.exists():
        raise RuntimeError(f"falta {path}: rode a Etapa 1 (01_moda_dfull) antes")
    rec = json.loads(path.read_text())
    if rec["venv"] != stamp:
        raise RuntimeError(f"o venv mudou desde a Etapa 1 ({rec['venv']} → {stamp}). Apague "
                           f"{path.parent}/seed_1 e rode a Etapa 1 de novo: ela reavalia a "
                           "semente 1 e confere o ambiente novo")
    print(f"ambiente conferido em {rec['quando']} (commit {rec['commit']})")
    return rec


# ── campanha: uma fonte só para os parâmetros ────────────────────────────────────────────────


def campaign(run_dir: Path, ref: str, commit: str, params: dict | None = None) -> dict:
    """Grava ou confere ``run_dir/campanha.json`` e devolve os parâmetros da campanha.

    Com ``params`` (Etapa 2): grava na primeira vez; depois, para se algum valor mudou. Sem
    ``params`` (Etapas 3 a 5): lê. Sempre para se o código não é o da campanha (tag movida ou
    outro ref): a retomada compara os comandos, e código diferente refaz ou mistura passos.
    """
    path = run_dir / "campanha.json"
    if not path.exists():
        if params is None:
            raise RuntimeError(f"falta {path}: a Etapa 2 grava os parâmetros da campanha")
        rec = {"ref": ref, "commit": commit, "params": params,
               "criado": datetime.now().isoformat(timespec="seconds")}
        run_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=2))
        print(f"campanha gravada → {path}")
    rec = json.loads(path.read_text())
    diffs = [f"{k}: {rec[k]} → {v}" for k, v in (("ref", ref), ("commit", commit))
             if rec[k] != v]
    if params is not None:
        keys = sorted(set(rec["params"]) | set(params))
        diffs += [f"{k}: {rec['params'].get(k)!r} → {params.get(k)!r}" for k in keys
                  if rec["params"].get(k) != params.get(k)]
    if diffs:
        raise RuntimeError(
            f"diverge de {path}: " + "; ".join(diffs) + ". Se a mudança é decisão (por exemplo, "
            "as do piloto), apague o campanha.json, rode a célula de prévia e confira o que "
            "será refeito antes de treinar")
    for k, v in rec["params"].items():
        print(f"{k:<16} {v}")
    return rec["params"]


def session_seeds(all_seeds: str, session: str) -> str:
    """As sementes desta sessão: ``session`` (subconjunto) ou, se vazio, todas."""
    if not session.strip():
        return all_seeds
    extra = set(session.split()) - set(all_seeds.split())
    if extra:
        raise RuntimeError(f"sementes {sorted(extra)} fora da campanha ({all_seeds})")
    return session


def run_arms_args(params: dict, arms: str, session: str = "") -> list[str]:
    """Os argumentos de cada chamada do run_arms nesta sessão.

    Uma chamada para as sementes da campanha em todos os orçamentos e, se houver
    ``seeds_l50_extra``, outra para elas só no menor orçamento. Juntar as duas numa chamada
    treinaria as sementes extras também no maior orçamento.
    """
    base = f"--run-name {params['run']} --iters {params['iters']} --resume --arms {arms}"
    smaller = min(params["budgets"].split(), key=int)
    extra = params.get("seeds_l50_extra", "")
    union = " ".join(params["seeds"].split() + extra.split())
    chosen = set(session_seeds(union, session).split())
    main = [s for s in params["seeds"].split() if s in chosen]
    rest = [s for s in extra.split() if s in chosen]
    calls = []
    if main:
        calls.append(f"{base} --seeds {' '.join(main)} --budgets {params['budgets']}")
    if rest:
        calls.append(f"{base} --seeds {' '.join(rest)} --budgets {smaller}")
    return calls


# ── variação entre sementes (decide as sementes 6–8) ─────────────────────────────────────────


def _selection_pck(sel: Path) -> float:
    rec = json.loads(sel.read_text())
    return float(rec["phases"][rec["final_phase"] - 1]["pck_selection"])


def arm_spread(run_dir: Path, rel: str) -> dict:
    """Média ± DP (amostral) do PCK@0,2, em pontos, de ``seed_*/<rel>``, na seleção e no teste.

    Seleção: a fase escolhida no ``selection.json``. Teste: a tabela do passo ``eval``.
    """
    sel, test = {}, {}
    for d in sorted(run_dir.glob(f"seed_*/{rel}")):
        seed = d.relative_to(run_dir).parts[0]
        if (d / "selection.json").exists():
            sel[seed] = 100 * _selection_pck(d / "selection.json")
        tables = sorted((d / "tables").glob("*.json"))
        if tables:
            test[seed] = 100 * json.loads(tables[0].read_text())["pck_02"]
    out = {}
    for split, vals in (("seleção", sel), ("teste", test)):
        if len(vals) < 2:
            raise RuntimeError(f"{rel}: {len(vals)} sementes com {split}; o DP pede 2 ou mais")
        v = list(vals.values())
        out[split] = {"n": len(v), "media": statistics.mean(v), "dp": statistics.stdev(v),
                      "por_semente": vals}
        print(f"{rel:<8} {split:<8} n={len(v)}  {out[split]['media']:.2f} ± "
              f"{out[split]['dp']:.2f} pp")
    return out


# ── recortes do Brasil ───────────────────────────────────────────────────────────────────────

EXPECTED_EXTRACTION = {"n_frames": 264, "n_frames_kept": 194, "n_crops": 1936}


def extraction_done(crops: Path) -> bool:
    """``True`` se a extração terminou. Para se a pasta existe sem o ``extraction.json``: é
    uma extração cortada no meio, e o script recusa gravar por cima."""
    if (crops / "extraction.json").exists():
        return True
    if crops.exists():
        raise RuntimeError(f"{crops} existe sem extraction.json: a extração parou no meio. "
                           f"Apague a pasta e rode de novo")
    return False


def extraction_summary(crops: Path) -> dict:
    rec = json.loads((crops / "extraction.json").read_text())
    for k, exp in EXPECTED_EXTRACTION.items():
        print(f"{k:<14} {rec[k]:>6}   (no Mac: {'' if k == 'n_frames' else '~'}{exp})")
    return rec


def copy_crops(src: Path, dst: Path) -> Path:
    """Copia os recortes do Drive para o disco da VM, num caminho fixo.

    O treino do Fp lê milhares de JPGs; pelo Drive é lento. O caminho entra na assinatura da
    retomada, então é o mesmo em toda sessão. Pula se a cópia já está lá, inteira.
    """
    if not extraction_done(src):
        raise RuntimeError(f"faltam os recortes em {src}: rode a extração do Brasil antes")
    marker = dst / "extraction.json"
    if marker.exists() and marker.read_bytes() == (src / "extraction.json").read_bytes():
        print(f"recortes já em {dst}")
        return dst
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, tmp)
    tmp.rename(dst)  # o extraction.json só aparece em dst com a cópia inteira
    print(f"{sum(1 for _ in dst.rglob('*.jpg'))} recortes copiados para {dst}")
    return dst
