#!/usr/bin/env python
"""Roda a campanha com uma semente só (no RunPod ou no Colab), etapa por etapa.

É a versão de uma semente do ``scripts/colab/controle.py``, que fica como está: reaproveita
dele o estado, as etapas pelo papermill e as regras do piloto e do portão. Os notebooks são
os mesmos do Colab; o pod imita o layout do Colab (``scripts/runpod/preparar_pod.sh``).

O que muda com uma semente:
  * a semente (``--seed``, padrão 1) é treinada no piloto, pelo ``piloto.py``, que aceita
    qualquer semente (o modo piloto do notebook 02 fixa a 1); a etapa de sementes só treina se
    o piloto trocar os orçamentos (com ``SESSAO=<semente>``, que pula o DP entre sementes,
    indefinido com uma só);
  * sem sementes extras: a regra delas pede o DP entre sementes;
  * o Fp usa os recortes do Brasil e dos compactos da UCL (``fp_externo.py``), no lugar do
    notebook 06, que só conhece os do Brasil;
  * cada semente tem a sua pasta de rodada e o seu arquivo de estado (``run_name`` e
    ``state_file``): duas máquinas, cada uma com uma semente, gravam no mesmo Drive sem se
    sobrescrever, e nada se mistura com a campanha do Colab.

Uso (no pod, depois do preparar_pod.sh):
    python scripts/runpod/controle_runpod.py --repo /content/football-orient-pose \\
        --ref <tag> --seed 2
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "controle", Path(__file__).resolve().parents[1] / "colab" / "controle.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

def run_name(seed: str) -> str:
    return f"20261205_1semente_s{seed}"


def state_file(seed: str) -> str:
    return f"controle_1semente_s{seed}.json"


def pilot_decisions(run_dir: Path, seed: str, budgets: str = C.BUDGETS) -> dict:
    """As regras do piloto do ``controle.py`` (fixadas antes), lidas na semente da rodada."""
    sd = run_dir / f"seed_{seed}"
    f = C.selection_pp(sd / "F" / "selection.json")
    f2x = C.selection_pp(sd / "F2x" / "selection.json")
    big = max(budgets.split(), key=int)
    a_big = C.selection_pp(sd / f"L{big}" / "A" / "selection.json")
    return {
        "semente": seed, "F": round(f, 3), "F2x": round(f2x, 3), f"A_L{big}": round(a_big, 3),
        "fp_reference": "F2x" if f2x - f >= C.F2X_GAIN_PP else "F",
        "budgets": C.SMALL_BUDGETS if f - a_big < C.BUDGET_GAP_PP else budgets,
    }


def inherit_stage(state: C.State, colab_state: Path, key: str) -> None:
    """Herda do estado do Colab uma etapa já concluída lá (a 01 roda fora da rodada)."""
    if state.done(key) or not colab_state.exists():
        return
    rec = json.loads(colab_state.read_text())["etapas"].get(key, {})
    if rec.get("status") == "ok":
        state.data["etapas"][key] = {**rec, "herdada_do_colab": True}
        state.save()
        C.log(f"{key}: concluída no Colab, herdada")


def run_cmd_stage(key: str, cmd: list[str], ctx: dict) -> bool:
    """Como o ``run_stage`` do Colab, para uma etapa que é um comando e não um notebook."""
    state: C.State = ctx["state"]
    if state.done(key) and not ctx.get("dirty"):
        C.log(f"{key}: já concluída, pulada")
        return True
    ctx["dirty"] = True
    for attempt in range(2):
        C.log(f"{key}: começa (tentativa {attempt + 1})")
        state.mark(key, "rodando", comando=" ".join(cmd))
        stop = threading.Event()
        threading.Thread(target=C.heartbeat, args=(ctx["run_dir"], stop), daemon=True).start()
        t0 = time.time()
        rc = ctx["runner"](cmd)
        stop.set()
        minutes = round((time.time() - t0) / 60, 1)
        if rc == 0:
            state.mark(key, "ok", comando=" ".join(cmd), minutos=minutes)
            C.log(f"{key}: ok em {minutes} min")
            if key == ctx.get("ate"):
                raise C.ParadaPedida(key)
            return True
        state.mark(key, "falhou", comando=" ".join(cmd), minutos=minutes, codigo=rc)
        C.log(f"{key}: falhou (código {rc}) em {minutes} min")
    return False


def fp_cmd(ctx: dict, fp_reference: str, only_compare: bool = False) -> list[str]:
    cmd = [sys.executable, str(ctx["repo"] / "scripts" / "runpod" / "fp_externo.py"),
           "--repo", str(ctx["repo"]), "--ref", ctx["ref"], "--run", ctx["run"],
           "--fp-reference", fp_reference, "--tars", str(ctx["drive_root"] / "crops_novos")]
    return cmd + (["--so-comparacao"] if only_compare else [])


def pilot_cmd(ctx: dict) -> list[str]:
    return [sys.executable, str(ctx["repo"] / "scripts" / "runpod" / "piloto.py"),
            "--repo", str(ctx["repo"]), "--ref", ctx["ref"], "--run", ctx["run"],
            "--seed", ctx["seed"], "--budgets", C.BUDGETS, "--iters", str(C.ITERS)]


def campaign(ctx: dict) -> int:
    """A campanha; com ``ctx["ate"]``, para com sucesso logo depois dessa etapa."""
    try:
        return _campaign(ctx)
    except C.ParadaPedida as stop:
        ctx["state"].note(f"parou depois de {stop}, como pedido em --ate")
        return 0


def _campaign(ctx: dict) -> int:
    state: C.State = ctx["state"]
    run_dir: Path = ctx["run_dir"]
    ctx["dirty"] = False
    seed = ctx["seed"]
    ref = {"REF": ctx["ref"]}
    run = {**ref, "RUN": ctx["run"]}
    base = {**run, "SEEDS": seed, "ITERS": C.ITERS, "SEEDS_L50_EXTRA": ""}

    for key, nb, params in [
        ("01_ambiente_e_moda", "01_moda_dfull.ipynb", ref),
        ("02_fumaca", "02_piloto_A_F.ipynb", {**run, "MODO": "fumaça"}),
    ]:
        if not C.run_stage(key, nb, params, ctx):
            state.note(f"parou em {key}: sem ela nada adiante roda")
            return 1
    if not run_cmd_stage("02_piloto", pilot_cmd(ctx), ctx):
        state.note("parou em 02_piloto: sem ele nada adiante roda")
        return 1

    pilot = state.data["decisoes"].get("piloto") or pilot_decisions(run_dir, seed)
    state.decide("piloto", pilot)
    budgets = pilot["budgets"]

    # Treina só se o piloto trocou os orçamentos; senão o run_arms acha tudo pronto.
    if not C.run_campaign_stage(
            "02_sementes", "02_piloto_A_F.ipynb",
            {**base, "BUDGETS": budgets, "MODO": "sementes", "SESSAO": seed},
            {**C.campaign_params(seed, budgets, ""), "run": ctx["run"]}, ctx):
        state.note("parou em 02_sementes: A e F são a base de todo o resto")
        return 1
    state.decide("sementes_extra", {"seeds_l50_extra": "",
                                    "motivo": "uma semente só: sem DP entre sementes"})

    ok = True
    pool_ok = C.run_stage("03_pool_portao", "03_pool_portao.ipynb", {**run, "SESSAO": ""}, ctx)
    gate = pool_ok and C.gate_passed(run_dir)
    if pool_ok:
        state.decide("portao", {"passa": gate})
    ok &= pool_ok

    fp_ok = (C.run_stage("05_extracao", "05_extracao_brasil.ipynb", ref, ctx)
             and run_cmd_stage("06_fp", fp_cmd(ctx, pilot["fp_reference"]), ctx))
    ok &= fp_ok

    if gate:
        bc_ok = C.run_stage("04_b_c", "04_B_C.ipynb", {**run, "SESSAO": ""}, ctx)
        ok &= bc_ok
        if bc_ok and fp_ok:
            ok &= run_cmd_stage("06_comparacao_final",
                                fp_cmd(ctx, pilot["fp_reference"], only_compare=True), ctx)
    elif pool_ok:
        state.note("portão não passou: B e C ficam para decisão (a regra C é revista antes)")
    state.note("campanha terminou" if ok else "campanha terminou com etapas falhando")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--drive-root", type=Path,
                   default=Path("/content/drive/MyDrive/amns-colab"))
    p.add_argument("--seed", default="1", help="a semente desta rodada (uma por máquina)")
    p.add_argument("--ate", help="para, com sucesso, depois desta etapa (ex.: 02_piloto)")
    args = p.parse_args(argv)
    exec_dir = args.drive_root / "executados"
    exec_dir.mkdir(parents=True, exist_ok=True)
    state = C.State(args.drive_root / state_file(args.seed))
    inherit_stage(state, args.drive_root / "controle_estado.json", "01_ambiente_e_moda")
    run = run_name(args.seed)
    ctx = {"repo": args.repo, "ref": args.ref, "exec_dir": exec_dir, "runner": C._runner,
           "drive_root": args.drive_root, "run_dir": args.drive_root / "runs" / run,
           "run": run, "seed": args.seed, "state": state, "ate": args.ate}
    state.note(f"controle de uma semente começou (semente {args.seed}, rodada {run}, "
               f"ref {args.ref}, {datetime.now():%d/%m %H:%M})")
    return campaign(ctx)


if __name__ == "__main__":
    sys.exit(main())
