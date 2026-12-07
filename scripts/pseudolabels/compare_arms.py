#!/usr/bin/env python
"""Compara os braços no teste: as 8 comparações com Holm, os intervalos e a fração recuperada.

Lê de ``runs/<run>``:
- ``seed_<s>/L<L>/{A,B,C}/preds_test.npz`` e ``seed_<s>/{F,F2x,Fp}/preds_test.npz``, gravados
  pelo ``evaluate.py --save-predictions``;
- ``seed_<s>/F/views_test.npz``, as 12 vistas do F no teste, para a moda no F.

A comparação da moda nos 10 modelos do artigo vem do JSON do ``test_time_mode.py`` (``--fm-dfull``).

As 8 comparações são pareadas (t bicaudal), com Holm sobre as 8:
    B-A-L50, B-A-L150      B contra A (os orçamentos vêm de ``--budgets``, padrão 50 e 150)
    C-B-L50, C-B-L150      C contra B
    frac-C-L50-L150        fração recuperada do C com o L menor contra com o maior
    Fm-F-DFULL, Fm-F       moda contra o espelhamento, nos 10 modelos do artigo e no F retreinado
    Fp-F                   Fp contra F (ou contra o F2x, com ``--fp-reference F2x``)

Uma comparação ainda sem dados entra no Holm com p = 1. Isso só aumenta os p ajustados das outras
(é conservador), e a tabela sai marcada como provisória. Uma comparação com a mesma diferença em
todas as sementes (desvio zero) não tem t nem p: fica ``degenerada`` e também entra com p = 1. O
intervalo de 95% vem do bootstrap dos clipes de teste, sobre as médias das sementes.

Com ``--uma-semente`` (campanha de uma semente só), não há t nem Holm: cada comparação dá a
diferença, o IC do bootstrap dos clipes e o status ``descritiva``. A coluna ``reading`` aplica a
regra da tabela de decisão do artigo: a diferença só se distingue se o IC não cruzar o zero e, em
pp, se for maior que 0,5 pp. A Fm-F-DFULL continua com o t dos 10 modelos, sem ajuste. A fração
recuperada de B e C ganha o IC do bootstrap dos clipes.

Uso:
    python scripts/pseudolabels/compare_arms.py --run-dir runs/<run> \\
        --fm-dfull runs/fm_dfull/fm_dfull.json \\
        --out-dir docs/experiments/pseudolabels/comparacao
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from test_time_mode import load_pair

from football_orient_pose.pseudolabels.density import pose_mode
from football_orient_pose.pseudolabels.scoring import joint_hits, per_clip_mean, summarize
from football_orient_pose.pseudolabels.stats import (
    PairedTest,
    bootstrap_clips,
    bootstrap_statistic,
    holm,
    paired_t,
    recovered_fraction,
)

N_COMPARISONS = 8
ALPHA = 0.05
UNSTABLE_GAP = 0.01  # F − A abaixo de 1 pp numa semente: a fração dela explode
UNSTABLE_SHARE = 0.25  # ou abaixo de ¼ da mediana das sementes no mesmo L: ela domina a média
TIE_PP = 0.005  # uma semente: diferença de até 0,5 pp não se distingue (tabela de decisão)
FULL_ARMS = ("F", "F2x", "Fp")
COLUMNS = ["id", "comparison", "pairing", "n", "unit", "mean_diff", "t", "p",
           "p_holm", "significant", "ci_low", "ci_high", "status", "reading"]


@dataclass
class ArmRun:
    """Uma semente de um braço: métricas no teste e o PCK@0,2 por clipe."""

    summary: dict[str, float]
    clips: list[str]
    per_clip: np.ndarray


def score(pred: np.ndarray, gt: np.ndarray, clip_id: np.ndarray) -> ArmRun:
    clips, per_clip = per_clip_mean(joint_hits(pred, gt), clip_id)
    return ArmRun(summarize(pred, gt), clips, per_clip)


def _seed_dirs(run_dir: Path) -> list[int]:
    return sorted(int(p.name.split("_")[1]) for p in run_dir.glob("seed_*") if p.is_dir())


def load_arm(run_dir: Path, rel: str, seeds: list[int]) -> dict[int, ArmRun]:
    out = {}
    for s in seeds:
        path = run_dir / f"seed_{s}" / rel / "preds_test.npz"
        if path.exists():
            z = np.load(path)
            out[s] = score(z["pred"], z["gt"], z["clip_id"])
    return out


def load_mode(run_dir: Path, seeds: list[int]) -> dict[int, ArmRun]:
    """A moda das 12 vistas do F de cada semente, nos mesmos recortes da avaliação dele."""
    out = {}
    for s in seeds:
        d = run_dir / f"seed_{s}" / "F"
        if (d / "preds_test.npz").exists() and (d / "views_test.npz").exists():
            pair = load_pair(d / "preds_test.npz", d / "views_test.npz")
            out[s] = score(pose_mode(pair["views"]), pair["gt"], pair["clip_id"])
    return out


def load_all(run_dir: Path, seeds: list[int], budgets: list[int]) -> dict[str, dict[int, ArmRun]]:
    arms = {f"{a}-L{b}": load_arm(run_dir, f"L{b}/{a}", seeds) for b in budgets
            for a in ("A", "B", "C")}
    arms.update({a: load_arm(run_dir, a, seeds) for a in FULL_ARMS})
    arms["Fm"] = load_mode(run_dir, seeds)
    _check_clips(arms)
    return arms


def _check_clips(arms: dict[str, dict[int, ArmRun]]) -> None:
    ref = None
    for name, runs in arms.items():
        for s, r in runs.items():
            if ref is None:
                ref = r.clips
            elif r.clips != ref:
                raise ValueError(f"{name}, semente {s}: clipes de teste diferentes dos outros")


# ── comparações ──────────────────────────────────────────────────────────────────────────────


def _common(*arms: dict[int, ArmRun]) -> list[int]:
    return sorted(set.intersection(*(set(a) for a in arms)))


def _pck(arm: dict[int, ArmRun], seeds: list[int]) -> np.ndarray:
    return np.array([arm[s].summary["pck_02"] for s in seeds])


def _clip_mean(arm: dict[int, ArmRun], seeds: list[int]) -> np.ndarray:
    return np.mean([arm[s].per_clip for s in seeds], axis=0)


def _row(cid, label, pairing, unit, n, t=None, ci=None, status="ok") -> dict:
    tt = p = None
    if t is not None:
        if np.isfinite(t.t):
            tt, p = t.t, t.p
        else:  # desvio zero entre os pares: o t é 0/0 ou ±∞ e o p não quer dizer nada
            status = "degenerada"
    return {"id": cid, "comparison": label, "pairing": pairing, "n": n,
            "unit": unit, "mean_diff": t.mean_diff if t else None, "t": tt, "p": p,
            "ci_low": ci.low if ci else None, "ci_high": ci.high if ci else None,
            "status": status, "reading": None}


def reading(diff: float, low: float, high: float, unit: str) -> str:
    """Leitura de uma semente: ``maior``, ``menor`` ou ``não se distinguiu``.

    Não se distingue se o IC contém o zero ou, em pp, se a diferença não passa de ``TIE_PP``.
    """
    if low <= 0 <= high or (unit == "pp" and abs(diff) <= TIE_PP):
        return "não se distinguiu"
    return "maior" if diff > 0 else "menor"


def _single_row(cid, label, unit, diff, ci, status="descritiva") -> dict:
    row = _row(cid, label, "clipe", unit, 1, ci=ci, status=status)
    row["mean_diff"] = float(diff)
    row["reading"] = reading(row["mean_diff"], ci.low, ci.high, unit)
    return row


def compare_single(cid, label, x, y) -> dict:
    """``x − y`` no PCK@0,2 com uma semente: a diferença e o IC do bootstrap dos clipes."""
    seeds = _common(x, y)
    if not seeds:
        return _row(cid, label, "clipe", "pp", 0, status="faltando")
    s = seeds[0]
    diff = x[s].summary["pck_02"] - y[s].summary["pck_02"]
    return _single_row(cid, label, "pp", diff, bootstrap_clips(x[s].per_clip, y[s].per_clip))


def compare_fraction_single(cid, label, c50, a50, c150, a150, f) -> dict:
    """Fração recuperada com o L menor menos a com o L maior, numa semente, com o IC dos clipes."""
    arms = (c50, a50, c150, a150, f)
    seeds = _common(*arms)
    if not seeds:
        return _row(cid, label, "clipe", "fração", 0, status="faltando")
    s = seeds[0]
    diff = _fraction_gap(*(x[s].summary["pck_02"] for x in arms))
    ci = bootstrap_statistic([x[s].per_clip for x in arms], _fraction_gap)
    unstable = any(_unstable(_pck(f, seeds) - _pck(a, seeds)) for a in (a50, a150))
    return _single_row(cid, label, "fração", diff, ci, "instável" if unstable else "descritiva")


def compare_pair(cid, label, x, y, same_seeds: bool = True) -> dict:
    """``x − y`` no PCK@0,2, pareado por semente.

    Com ``same_seeds``, fica ``incompleta`` se um lado tem semente que o outro ainda não tem. O Fp
    não usa: o F pode ter sementes a mais (as de L=50 com 8 sementes).
    """
    seeds = _common(x, y)
    if len(seeds) < 2:
        return _row(cid, label, "semente", "pp", len(seeds), status="faltando")
    t = paired_t(_pck(x, seeds), _pck(y, seeds))
    ci = bootstrap_clips(_clip_mean(x, seeds), _clip_mean(y, seeds))
    status = "ok" if not same_seeds or len(seeds) == len(set(x) | set(y)) else "incompleta"
    return _row(cid, label, "semente", "pp", len(seeds), t, ci, status)


def _fraction_gap(c5, a5, c15, a15, f):
    return (c5 - a5) / (f - a5) - (c15 - a15) / (f - a15)


def _mean_fraction_gap(*means):
    """Média entre sementes da diferença de frações; as entradas vêm de 5 em 5, uma semente."""
    return np.mean([_fraction_gap(*means[i:i + 5]) for i in range(0, len(means), 5)], axis=0)


def _unstable(gap: np.ndarray) -> bool:
    """F − A de alguma semente abaixo de 1 pp ou de ¼ da mediana das sementes (num mesmo L)."""
    return bool((gap < max(UNSTABLE_GAP, UNSTABLE_SHARE * float(np.median(gap)))).any())


def compare_fraction(cid, label, c50, a50, c150, a150, f) -> dict:
    """Fração recuperada com o L menor menos a com o L maior, pareada por semente.

    O Δ, o t e o IC usam o mesmo estimador: a fração de cada semente e depois a média entre as
    sementes. O IC reamostra os clipes e recalcula a fração de cada semente. Fica ``instável`` se,
    em algum dos dois L, uma semente tiver F − A pequeno demais (``_unstable``).
    """
    arms = (c50, a50, c150, a150, f)
    seeds = _common(*arms)
    if len(seeds) < 2:
        return _row(cid, label, "semente", "fração", len(seeds), status="faltando")
    fr50 = recovered_fraction(_pck(c50, seeds), _pck(a50, seeds), _pck(f, seeds))
    fr150 = recovered_fraction(_pck(c150, seeds), _pck(a150, seeds), _pck(f, seeds))
    t = paired_t(fr50, fr150)
    ci = bootstrap_statistic([x[s].per_clip for s in seeds for x in arms], _mean_fraction_gap)
    unstable = any(_unstable(_pck(f, seeds) - _pck(a, seeds)) for a in (a50, a150))
    status = "instável" if unstable else "ok"
    return _row(cid, label, "semente", "fração", len(seeds), t, ci, status)


def from_test_time_mode(cid, label, path: Path | None) -> dict:
    """Linha a partir do JSON do ``test_time_mode.py`` (pareado por modelo)."""
    if path is None:
        return _row(cid, label, "modelo", "pp", 0, status="faltando")
    j = json.loads(Path(path).read_text())  # caminho errado dá erro, não "faltando"
    t, ci = j["paired_t"], j["bootstrap"]
    pairing = {"model": "modelo", "seed": "semente"}[j["pair_by"]]
    paired = PairedTest(t["mean_diff"], t["t"], t["p"], t["n"])
    return {**_row(cid, label, pairing, "pp", t["n"], paired),
            "ci_low": ci["low"], "ci_high": ci["high"]}


def build_comparisons(arms: dict[str, dict[int, ArmRun]], fm_dfull: Path | None,
                      fp_reference: str = "F", budgets: tuple[int, int] = (50, 150),
                      single: bool = False) -> list[dict]:
    """As 8 comparações, com Holm. ``budgets`` = (L menor, L maior).

    Com ``single`` (uma semente), as comparações são descritivas e não há Holm.
    """
    lo, hi = budgets
    pair = compare_single if single else compare_pair
    frac = compare_fraction_single if single else compare_fraction
    fp_kw = {} if single else {"same_seeds": False}
    rows = [
        pair(f"B-A-L{b}", f"B contra A, L={b}", arms[f"B-L{b}"], arms[f"A-L{b}"])
        for b in (lo, hi)
    ] + [
        pair(f"C-B-L{b}", f"C contra B, L={b}", arms[f"C-L{b}"], arms[f"B-L{b}"])
        for b in (lo, hi)
    ] + [
        frac(f"frac-C-L{lo}-L{hi}", f"fração recuperada do C, L={lo} contra L={hi}",
             arms[f"C-L{lo}"], arms[f"A-L{lo}"], arms[f"C-L{hi}"], arms[f"A-L{hi}"], arms["F"]),
        from_test_time_mode("Fm-F-DFULL", "moda contra espelhamento, 10 modelos do artigo",
                            fm_dfull),
        pair("Fm-F", "moda contra espelhamento, F retreinado", arms["Fm"], arms["F"]),
        pair(f"Fp-{fp_reference}", f"Fp contra {fp_reference}", arms["Fp"],
             arms[fp_reference], **fp_kw),
    ]
    if single:
        apply_unadjusted(rows)
    else:
        apply_holm(rows)
    return rows


def apply_unadjusted(rows: list[dict]) -> None:
    """Uma semente: sem Holm. Só a Fm-F-DFULL (10 modelos) tem p, julgado sem ajuste."""
    for r in rows:
        ok = r["p"] is not None and bool(np.isfinite(r["p"]))
        r["p_holm"] = None
        r["significant"] = bool(r["p"] < ALPHA) if ok else None
        if ok:  # a leitura também diz o sentido, como nas descritivas
            r["reading"] = ("maior" if r["mean_diff"] > 0 else "menor") if r["significant"] \
                else "não se distinguiu"


def apply_holm(rows: list[dict]) -> None:
    """Holm sobre as 8; as sem p válido entram com p = 1 e ficam sem p ajustado."""
    if len(rows) != N_COMPARISONS:
        raise ValueError(f"esperava {N_COMPARISONS} comparações, recebeu {len(rows)}")
    valid = [r["p"] is not None and bool(np.isfinite(r["p"])) for r in rows]
    adj = holm([r["p"] if ok else 1.0 for r, ok in zip(rows, valid)])
    for r, a, ok in zip(rows, adj, valid):
        r["p_holm"] = a if ok else None
        r["significant"] = bool(a < ALPHA) if ok else None


# ── descritivo ───────────────────────────────────────────────────────────────────────────────


def arm_table(arms: dict[str, dict[int, ArmRun]]) -> list[dict]:
    out = []
    for name, runs in arms.items():
        if not runs:
            continue
        row = {"arm": name, "n_seeds": len(runs)}
        for k in ("pck_02", "pck_diag_01", "mpjpe_px"):
            v = np.array([r.summary[k] for r in runs.values()])
            row[k] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0)
        out.append(row)
    return out


def fraction_table(arms: dict[str, dict[int, ArmRun]], budgets: list[int]) -> list[dict]:
    """Fração recuperada de B e C por L: média ± desvio entre sementes, sem teste."""
    out = []
    for b in budgets:
        for arm in ("B", "C"):
            x, a, f = arms[f"{arm}-L{b}"], arms[f"A-L{b}"], arms["F"]
            seeds = _common(x, a, f)
            if not seeds:
                continue
            fr = recovered_fraction(_pck(x, seeds), _pck(a, seeds), _pck(f, seeds))
            row = {"arm": arm, "budget": b, "n_seeds": len(seeds),
                   "mean": float(fr.mean()),
                   "sd": float(fr.std(ddof=1)) if len(fr) > 1 else 0.0,
                   "per_seed": {str(s): float(v) for s, v in zip(seeds, fr)},
                   "ci_low": None, "ci_high": None}
            if len(seeds) == 1:  # uma semente: o IC vem dos clipes
                s = seeds[0]
                ci = bootstrap_statistic([x[s].per_clip, a[s].per_clip, f[s].per_clip],
                                         recovered_fraction)
                row["ci_low"], row["ci_high"] = ci.low, ci.high
            out.append(row)
    return out


# ── saída ────────────────────────────────────────────────────────────────────────────────────


def _fmt(v, unit: str) -> str:
    """Diferença com sinal; em pontos percentuais quando a unidade é pp."""
    return "—" if v is None else f"{(100 * v if unit == 'pp' else v):+.2f}"


def _num(v, spec: str) -> str:
    return "—" if v is None else format(v, spec)


def write_outputs(rows, arm_rows, frac_rows, out_dir: Path, single: bool = False) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"comparisons.{ext}" for ext in ("csv", "md", "json")]
    with open(paths[0], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    provisional = any(r["status"] in ("faltando", "incompleta") for r in rows)
    lines = ["# Comparação dos braços no teste", ""]
    ids = {st: ", ".join(r["id"] for r in rows if r["status"] == st)
           for st in ("faltando", "incompleta", "degenerada", "instável")}
    if ids["faltando"]:
        lines += [f"**Provisório:** faltam {ids['faltando']}. Elas entram no Holm com p = 1, "
                  "então os p ajustados abaixo só podem diminuir quando chegarem.", ""]
    if ids["incompleta"]:
        lines += [f"**Provisório:** {ids['incompleta']} ainda não têm todas as sementes dos dois "
                  "lados.", ""]
    if ids["degenerada"]:
        lines += [f"**Atenção:** {ids['degenerada']} têm a mesma diferença em todas as sementes "
                  "(desvio zero), então não há t nem p, e entram no Holm com p = 1. Confira se os "
                  "dois lados não leem o mesmo arquivo.", ""]
    if ids["instável"]:
        lines += [f"**Atenção:** em {ids['instável']}, F − A de alguma semente ficou abaixo de "
                  f"{100 * UNSTABLE_GAP:.0f} pp ou de {UNSTABLE_SHARE:.2f} da mediana das sementes "
                  "do mesmo L. A fração dessa semente pesa demais no Δ, no t e no IC; veja a "
                  "coluna \"por semente\" da fração recuperada.", ""]
    lines += ["## Braços (média ± desvio entre sementes)", "",
              "| braço | sementes | PCK@0,2 (%) | PCK@0,1 diagonal (%) | erro (px) |",
              "|---|---|---|---|---|"]
    for r in arm_rows:
        p, d, e = r["pck_02"], r["pck_diag_01"], r["mpjpe_px"]
        lines.append(f"| {r['arm']} | {r['n_seeds']} | {100 * p[0]:.2f} ± {100 * p[1]:.2f} | "
                     f"{100 * d[0]:.2f} ± {100 * d[1]:.2f} | {e[0]:.2f} ± {e[1]:.2f} |")
    lines += ["", "## Fração recuperada de A até F (sem teste)", ""]
    if single:
        lines += ["| braço | L | fração | IC 95% (bootstrap dos clipes) |", "|---|---|---|---|"]
        for r in frac_rows:
            ci = (f"[{r['ci_low']:.3f}; {r['ci_high']:.3f}]" if r["ci_low"] is not None
                  else "—")
            lines.append(f"| {r['arm']} | {r['budget']} | {r['mean']:.3f} | {ci} |")
        lines += ["", "## As 8 comparações, uma semente (descritivas, sem Holm)", "",
                  f"Leitura: o IC não cruza o zero e, em pp, |Δ| > {100 * TIE_PP:.1f} pp. "
                  "A Fm-F-DFULL tem o t dos 10 modelos, sem ajuste.", "",
                  "| id | comparação | Δ | IC 95% (bootstrap dos clipes) | p | leitura | "
                  "status |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            u = r["unit"]
            ci = (f"[{_fmt(r['ci_low'], u)}; {_fmt(r['ci_high'], u)}]"
                  if r["ci_low"] is not None else "—")
            read = r["reading"] or ("sim" if r["significant"] else
                                    "—" if r["significant"] is None else "não")
            lines.append(f"| {r['id']} | {r['comparison']} | {_fmt(r['mean_diff'], u)} {u} | "
                         f"{ci} | {_num(r['p'], '.4g')} | {read} | {r['status']} |")
        lines.append("")
        paths[1].write_text("\n".join(lines), encoding="utf-8")
        paths[2].write_text(json.dumps({"provisional": provisional, "single_seed": True,
                                        "comparisons": rows, "arms": arm_rows,
                                        "recovered_fraction": frac_rows}, indent=2),
                            encoding="utf-8")
        return paths
    for r in frac_rows:
        per_seed = "; ".join(f"{s}: {v:.2f}" for s, v in r["per_seed"].items())
        lines.append(f"| {r['arm']} | {r['budget']} | {r['n_seeds']} | "
                     f"{r['mean']:.3f} ± {r['sd']:.3f} | {per_seed} |")
    lines += ["", "## As 8 comparações (t pareado bicaudal, Holm sobre as 8)", "",
              "| id | comparação | pareado por | n | Δ | IC 95% (bootstrap dos clipes) | t | p | "
              "p Holm | significativa |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        u = r["unit"]
        ci = (f"[{_fmt(r['ci_low'], u)}; {_fmt(r['ci_high'], u)}]"
              if r["ci_low"] is not None else "—")
        sig = "—" if r["significant"] is None else ("sim" if r["significant"] else "não")
        lines.append(
            f"| {r['id']} | {r['comparison']} | {r['pairing']} | {r['n']} | "
            f"{_fmt(r['mean_diff'], u)} {u} | {ci} | {_num(r['t'], '.3f')} | "
            f"{_num(r['p'], '.4g')} | {_num(r['p_holm'], '.4g')} | {sig} |")
    lines.append("")
    paths[1].write_text("\n".join(lines), encoding="utf-8")
    paths[2].write_text(json.dumps({"provisional": provisional, "comparisons": rows,
                                    "arms": arm_rows, "recovered_fraction": frac_rows},
                                   indent=2), encoding="utf-8")
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", help="Padrão: as pastas seed_* do run")
    p.add_argument("--budgets", type=int, nargs=2, default=[50, 150], metavar=("MENOR", "MAIOR"))
    p.add_argument("--fm-dfull", type=Path, help="JSON do test_time_mode nos 10 D-FULL")
    p.add_argument("--fp-reference", choices=["F", "F2x"], default="F",
                   help="Referência do Fp: F, ou o F2x se o piloto pedir")
    p.add_argument("--out-dir", type=Path,
                   default=Path("docs/experiments/pseudolabels/comparacao"))
    p.add_argument("--uma-semente", action="store_true",
                   help="Campanha de uma semente: comparações descritivas, sem t nem Holm")
    args = p.parse_args(argv)

    seeds = args.seeds or _seed_dirs(args.run_dir)
    if args.uma_semente and len(seeds) != 1:
        p.error(f"--uma-semente pede exatamente uma semente; achou {seeds} (use --seeds)")
    arms = load_all(args.run_dir, seeds, args.budgets)
    rows = build_comparisons(arms, args.fm_dfull, args.fp_reference, tuple(args.budgets),
                             single=args.uma_semente)
    paths = write_outputs(rows, arm_table(arms), fraction_table(arms, args.budgets),
                          args.out_dir, single=args.uma_semente)
    for path in paths:
        print(f"→ {path}")
    print(paths[1].read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
