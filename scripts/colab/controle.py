#!/usr/bin/env python
"""Roda a campanha inteira no Colab, etapa por etapa, decidindo pelas regras fixadas abaixo.

Chama os notebooks da tag com o papermill, na ordem, numa máquina só. As decisões que
dependem do piloto, da variação entre sementes e do portão saem destas regras, fixadas antes
de ver os dados. O estado fica em ``controle_estado.json`` no Drive: uma etapa concluída é
pulada se o controle for relançado (cada etapa também retoma sozinha pelo run_arms).

Uso (no notebook de controle, com o Drive montado e o papermill instalado):
    python controle.py --repo /content/football-orient-pose --ref colab-20261205
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

RUN = "20261205_pseudolabels"
SEEDS = "1 2 3 4 5"
BUDGETS = "50 150"
ITERS = 7500

# Regras fixadas antes de rodar (pontos em PCK@0,2 na seleção)
F2X_GAIN_PP = 1.0        # F2x vira a referência do Fp se ganhar do F por pelo menos isso
BUDGET_GAP_PP = 3.0      # orçamentos 20/50 se o A no maior L ficar a menos disso do F
EXTRA_SEEDS_SD_PP = 1.0  # sementes 6–8 no menor L se o DP do A nesse L passar disso
EXTRA_SEEDS = "6 7 8"
SMALL_BUDGETS = "20 50"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[{datetime.now():%d/%m %H:%M}] {msg}", flush=True)


# ── regras ──────────────────────────────────────────────────────────────────────────────────


def selection_pp(sel: Path) -> float:
    """PCK@0,2 na seleção, em pontos, da fase escolhida no ``selection.json``."""
    rec = json.loads(sel.read_text())
    return 100 * float(rec["phases"][rec["final_phase"] - 1]["pck_selection"])


def pilot_decisions(run_dir: Path, budgets: str = BUDGETS) -> dict:
    """Decisões do piloto (semente 1), só pela seleção."""
    s1 = run_dir / "seed_1"
    f = selection_pp(s1 / "F" / "selection.json")
    f2x = selection_pp(s1 / "F2x" / "selection.json")
    big = max(budgets.split(), key=int)
    a_big = selection_pp(s1 / f"L{big}" / "A" / "selection.json")
    return {
        "F": round(f, 3), "F2x": round(f2x, 3), f"A_L{big}": round(a_big, 3),
        "fp_reference": "F2x" if f2x - f >= F2X_GAIN_PP else "F",
        "budgets": SMALL_BUDGETS if f - a_big < BUDGET_GAP_PP else budgets,
    }


def extra_seeds(run_dir: Path, seeds: str, budgets: str) -> dict:
    """Sementes 6–8 no menor L se o DP (amostral) do A nesse L, nas sementes da campanha,
    passar do limiar."""
    small = min(budgets.split(), key=int)
    vals = [selection_pp(run_dir / f"seed_{s}" / f"L{small}" / "A" / "selection.json")
            for s in seeds.split()]
    sd = statistics.stdev(vals)
    return {"L": int(small), "dp": round(sd, 3), "valores": [round(v, 3) for v in vals],
            "seeds_l50_extra": EXTRA_SEEDS if sd > EXTRA_SEEDS_SD_PP else ""}


def gate_passed(run_dir: Path) -> bool:
    rec = json.loads((run_dir / "analise_pseudo" / "analysis.json").read_text())
    return bool(rec["gate"]["passes"])


def campaign_matches(run_dir: Path, params: dict) -> bool:
    """``True`` se não há ``campanha.json`` ou se os parâmetros dele são estes."""
    path = run_dir / "campanha.json"
    return not path.exists() or json.loads(path.read_text())["params"] == params


def reset_campaign(run_dir: Path, params: dict, state: "State") -> None:
    """Uma decisão mudou os parâmetros: apaga o campanha.json para a etapa gravar o novo."""
    if not campaign_matches(run_dir, params):
        old = json.loads((run_dir / "campanha.json").read_text())["params"]
        (run_dir / "campanha.json").unlink()
        state.note(f"campanha.json refeito: {old} → {params}")


def campaign_params(seeds: str, budgets: str, extra: str) -> dict:
    return {"run": RUN, "seeds": seeds, "budgets": budgets, "iters": ITERS,
            "seeds_l50_extra": extra}


# ── estado no Drive ─────────────────────────────────────────────────────────────────────────


class State:
    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {
            "etapas": {}, "decisoes": {}, "notas": []}

    def save(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False))
        tmp.replace(self.path)

    def done(self, key: str) -> bool:
        return self.data["etapas"].get(key, {}).get("status") == "ok"

    def mark(self, key: str, status: str, **extra) -> None:
        self.data["etapas"][key] = {"status": status, "quando": now(), **extra}
        self.save()

    def decide(self, key: str, value: dict) -> None:
        self.data["decisoes"][key] = value
        self.save()
        log(f"decisão {key}: {value}")

    def note(self, text: str) -> None:
        self.data["notas"].append(f"{now()} {text}")
        self.save()
        log(text)


# ── etapas ──────────────────────────────────────────────────────────────────────────────────


def papermill_cmd(repo: Path, notebook: str, out: Path, params: dict) -> list[str]:
    cmd = [sys.executable, "-m", "papermill", str(repo / "notebooks" / "colab" / notebook),
           str(out), "--cwd", str(repo), "--log-output", "--no-progress-bar"]
    # O "-p" do papermill adivinha o tipo: "1" vira int e quebra o .split() das sementes.
    # Texto vai cru ("-r"); só números e booleanos passam pelo "-p".
    for k, v in params.items():
        cmd += ["-r" if isinstance(v, str) else "-p", k, str(v)]
    return cmd


def heartbeat(run_dir: Path, stop: threading.Event, every: int = 600) -> None:
    """A cada ``every`` s, a última linha do progress.tsv: mostra que a etapa anda."""
    progress = run_dir / "progress.tsv"
    while not stop.wait(every):
        if progress.exists():
            last = progress.read_text().strip().splitlines()[-1]
            log(f"  … {last}")


class ParadaPedida(Exception):
    """A etapa pedida em ``--ate`` terminou bem: a campanha para aqui, sem erro."""


def run_stage(key: str, notebook: str, params: dict, ctx: dict, retries: int = 1) -> bool:
    """Roda uma etapa. É pulada se já concluída e nada antes dela rodou de novo nesta execução
    (uma etapa refeita pode mudar o que as seguintes leem). Tenta de novo uma vez: retoma."""
    state: State = ctx["state"]
    if state.done(key) and not ctx.get("dirty"):
        log(f"{key}: já concluída, pulada")
        return True
    ctx["dirty"] = True
    for attempt in range(retries + 1):
        out = ctx["exec_dir"] / f"{key}_{datetime.now():%Y%m%d_%H%M%S}.ipynb"
        log(f"{key}: começa ({notebook}, tentativa {attempt + 1}) → {out.name}")
        state.mark(key, "rodando", notebook=notebook, saida=str(out))
        stop = threading.Event()
        beat = threading.Thread(target=heartbeat, args=(ctx["run_dir"], stop), daemon=True)
        beat.start()
        t0 = time.time()
        rc = ctx["runner"](papermill_cmd(ctx["repo"], notebook, out, params))
        stop.set()
        minutes = round((time.time() - t0) / 60, 1)
        if rc == 0:
            state.mark(key, "ok", notebook=notebook, saida=str(out), minutos=minutes)
            log(f"{key}: ok em {minutes} min")
            if key == ctx.get("ate"):
                raise ParadaPedida(key)
            return True
        state.mark(key, "falhou", notebook=notebook, saida=str(out), minutos=minutes,
                   codigo=rc)
        log(f"{key}: falhou (código {rc}) em {minutes} min — saída em {out}")
    return False


def run_campaign_stage(key: str, notebook: str, params: dict, cparams: dict, ctx: dict) -> bool:
    """Etapa que grava o campanha.json: acerta os parâmetros só se ela ainda vai rodar (numa
    retomada, uma etapa já concluída não pode apagar o campanha.json de uma etapa posterior)."""
    if not ctx["state"].done(key):
        reset_campaign(ctx["run_dir"], cparams, ctx["state"])
    return run_stage(key, notebook, params, ctx)


def campaign(ctx: dict) -> int:
    """A campanha; com ``ctx["ate"]``, para com sucesso logo depois dessa etapa."""
    try:
        return _campaign(ctx)
    except ParadaPedida as stop:
        ctx["state"].note(f"parou depois de {stop}, como pedido em --ate")
        log(f"parou depois de {stop}, como pedido")
        return 0


def _campaign(ctx: dict) -> int:
    """A campanha inteira. Devolve 0 se tudo que podia rodar rodou, 1 se algo parou."""
    state: State = ctx["state"]
    run_dir: Path = ctx["run_dir"]
    ctx["dirty"] = False
    ref = {"REF": ctx["ref"]}
    run = {**ref, "RUN": RUN}

    for key, nb, params in [
        ("01_ambiente_e_moda", "01_moda_dfull.ipynb", ref),
        ("02_fumaca", "02_piloto_A_F.ipynb", {**ref, "RUN": RUN, "MODO": "fumaça"}),
        ("02_piloto", "02_piloto_A_F.ipynb",
         {**run, "SEEDS": SEEDS, "BUDGETS": BUDGETS, "ITERS": ITERS, "SEEDS_L50_EXTRA": "",
          "MODO": "piloto"}),
    ]:
        if not run_stage(key, nb, params, ctx):
            state.note(f"parou em {key}: sem ela nada adiante roda")
            return 1

    pilot = state.data["decisoes"].get("piloto") or pilot_decisions(run_dir)
    state.decide("piloto", pilot)
    budgets = pilot["budgets"]

    seeds_params = {**run, "SEEDS": SEEDS, "BUDGETS": budgets, "ITERS": ITERS,
                    "SEEDS_L50_EXTRA": "", "MODO": "sementes"}
    if not run_campaign_stage("02_sementes", "02_piloto_A_F.ipynb", seeds_params,
                              campaign_params(SEEDS, budgets, ""), ctx):
        state.note("parou em 02_sementes: A e F são a base de todo o resto")
        return 1

    extra = state.data["decisoes"].get("sementes_extra") or extra_seeds(run_dir, SEEDS, budgets)
    state.decide("sementes_extra", extra)
    if extra["seeds_l50_extra"]:
        if not run_campaign_stage(
                "02_sementes_extra", "02_piloto_A_F.ipynb",
                {**seeds_params, "SEEDS_L50_EXTRA": extra["seeds_l50_extra"]},
                campaign_params(SEEDS, budgets, extra["seeds_l50_extra"]), ctx):
            state.note("02_sementes_extra falhou: segue sem as sementes extras")

    ok = True
    pool_ok = run_stage("03_pool_portao", "03_pool_portao.ipynb", {**run, "SESSAO": ""}, ctx)
    gate = pool_ok and gate_passed(run_dir)
    if pool_ok:
        state.decide("portao", {"passa": gate})
    ok &= pool_ok

    fp_ok = (run_stage("05_extracao", "05_extracao_brasil.ipynb", ref, ctx)
             and run_stage("06_fp", "06_brasil_Fp.ipynb",
                           {**run, "SESSAO": "", "FP_REFERENCE": pilot["fp_reference"]}, ctx))
    ok &= fp_ok

    if gate:
        bc_ok = run_stage("04_b_c", "04_B_C.ipynb", {**run, "SESSAO": ""}, ctx)
        ok &= bc_ok
        if bc_ok and fp_ok:
            ok &= run_stage("06_comparacao_final", "06_brasil_Fp.ipynb",
                            {**run, "SESSAO": "", "FP_REFERENCE": pilot["fp_reference"]}, ctx)
    elif pool_ok:
        state.note("portão não passou: B e C ficam para decisão (a regra C é revista antes)")
    state.note("campanha terminou" if ok else "campanha terminou com etapas falhando")
    return 0 if ok else 1


def runner_env() -> dict:
    """O ambiente dos notebooks. O Colab exporta MPLBACKEND com o backend inline do próprio
    kernel; o matplotlib do venv do MMPose não o conhece e o ``import mmpose`` quebra."""
    return {**os.environ, "MPLBACKEND": "Agg"}


def _runner(cmd: list[str]) -> int:
    return subprocess.run(cmd, env=runner_env()).returncode


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--drive-root", type=Path,
                   default=Path("/content/drive/MyDrive/amns-colab"))
    p.add_argument("--ate", help="para, com sucesso, depois desta etapa (ex.: 02_fumaca)")
    args = p.parse_args(argv)
    exec_dir = args.drive_root / "executados"
    exec_dir.mkdir(parents=True, exist_ok=True)
    ctx = {"repo": args.repo, "ref": args.ref, "exec_dir": exec_dir, "runner": _runner,
           "run_dir": args.drive_root / "runs" / RUN,
           "state": State(args.drive_root / "controle_estado.json"), "ate": args.ate}
    ctx["state"].note(f"controle começou (ref {args.ref})")
    return campaign(ctx)


if __name__ == "__main__":
    sys.exit(main())
