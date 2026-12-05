#!/usr/bin/env python
"""Orquestra os braços do experimento de pseudo-rótulos numa execução em ``runs/<RUN_NAME>``.

Braços (``--arms``):
    A      L rótulos, receita completa a partir do Body7, avaliado no teste
    pool   predições das 12 vistas do A no conjunto sem anotação (alimenta B, C e a análise)
    B      pseudo-rótulos pela regra fixa → receita completa → ajuste de 250 it nos L rótulos
    C      o mesmo com a regra por densidade
    F      os 3.000 rótulos; avaliado no teste e com as 12 vistas no teste (moda no F)
    F2x    F com o dobro de iterações (piloto)
    Fp     vistas do F nas imagens de fora → regra por densidade → receita completa nos
           pseudo-rótulos → receita completa nos 3.000 rótulos

Cada braço puxa os passos de que depende (B e C puxam A e pool; Fp puxa F). Os passos rodam em
ordem; ``progress.tsv`` registra início e fim de cada um. O registro de que um passo terminou é a
assinatura dele em ``fingerprints.json``, gravada antes da linha ``done``: ela junta o comando e os
arquivos que o passo lê (manifestos, vistas, checkpoints, pastas de recortes). Com ``--resume`` um
passo só é pulado se a assinatura gravada for igual à de agora, calculada na hora de decidir. Um
treino refeito muda o checkpoint e, com ele, os passos que o leem. A pasta de um treino refeito é
posta de lado (``.incomplete-N`` se ele não terminou, ``.replaced-N`` se terminou). Antes de
cada passo de GPU a placa é conferida; sem GPU a execução inteira para (código 3).

Uso (no Docker, dentro do tmux):
    python scripts/pseudolabels/run_arms.py --run-name 20261210_pseudolabels --arms A F \\
        --seeds 1 2 3 4 5 --budgets 50 150
    python scripts/pseudolabels/run_arms.py --run-name 20261210_pseudolabels --arms B C --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

ARM_ORDER = ["A", "pool", "F", "F2x", "B", "C", "Fp"]
RULES = {"B": "fixed_ratio", "C": "density"}
PY = sys.executable
CONFIG = "configs/cenario_d.py"
SPLIT_CONFIG = "configs/split_selection.json"


@dataclass
class Step:
    id: str
    seed: int
    arm: str
    name: str
    cmd: list[str]
    output: str
    gpu: bool = True
    deps: list[str] = field(default_factory=list)
    workdir: str | None = None  # posto de lado antes de refazer o passo
    inputs: list[str] = field(default_factory=list)  # arquivos e pastas lidos (assinatura)


@dataclass
class PlanArgs:
    run_dir: Path
    seeds: list[int]
    budgets: list[int]
    arms: list[str]
    iters: int = 7500
    data_dir: str = "data/3dsp"
    external: list[str] = field(default_factory=list)  # prefixo=pasta


def _expand(arms: list[str]) -> list[str]:
    need = set(arms)
    if need & {"B", "C"}:
        need |= {"A", "pool"}
    if "pool" in need:
        need.add("A")
    if "Fp" in need:
        need.add("F")
    return [a for a in ARM_ORDER if a in need]


def build_plan(a: PlanArgs) -> list[Step]:
    """Lista ordenada de passos, sem executar nada."""
    run = a.run_dir
    man = run / "manifests"
    sel = str(man / "selection.json")
    steps: list[Step] = []

    def train(sid, seed, arm, manifest, work, deps, mode="three_phase", load_from=None,
              iters=None):
        cmd = [PY, "scripts/pseudolabels/train_iters.py", "--mode", mode,
               "--train-manifest", str(manifest), "--selection-manifest", sel,
               "--work-dir", str(work), "--seed", str(seed), "--data-dir", a.data_dir]
        if iters:
            cmd += ["--iters", str(iters)]
        if load_from:
            cmd += ["--load-from", str(load_from)]
        steps.append(Step(sid, seed, arm, "train" if mode == "three_phase" else mode, cmd,
                          str(Path(work) / "best_PCK.pth"), deps=deps, workdir=str(work),
                          inputs=[str(manifest), sel] + ([str(load_from)] if load_from else [])))

    def evaluate(sid, seed, arm, ckpt, out_dir, deps):
        cmd = [PY, "scripts/evaluation/evaluate.py", "--checkpoint", str(ckpt),
               "--config", CONFIG, "--split", "test", "--split-config", SPLIT_CONFIG,
               "--data-dir", a.data_dir, "--output-dir", str(Path(out_dir) / "tables"),
               "--save-predictions", str(Path(out_dir) / "preds_test.npz")]
        steps.append(Step(sid, seed, arm, "eval_test", cmd,
                          str(Path(out_dir) / "preds_test.npz"), deps=deps, inputs=[str(ckpt)]))

    def views(sid, seed, arm, ckpt, source, output, deps, name):
        cmd = [PY, "scripts/pseudolabels/predict_views.py", "--checkpoint", str(ckpt),
               "--config", CONFIG, *source, "--data-dir", a.data_dir, "--output", str(output)]
        source_file = source[1] if source[0] == "--manifest" else SPLIT_CONFIG
        steps.append(Step(sid, seed, arm, name, cmd, str(output), deps=deps,
                          inputs=[str(ckpt), source_file]))

    def pseudo(sid, seed, arm, views_npz, rule, out_dir, deps):
        cmd = [PY, "scripts/pseudolabels/build_pseudolabels.py", "--views", str(views_npz),
               "--rule", rule, "--out-dir", str(out_dir), "--seed", str(seed)]
        steps.append(Step(sid, seed, arm, "pseudo", cmd, str(Path(out_dir) / "pseudo.json"),
                          gpu=False, deps=deps, inputs=[str(views_npz)]))

    arms = _expand(a.arms)
    if "Fp" in arms:
        cmd = [PY, "scripts/pseudolabels/make_manifests.py", "--out-dir", str(man),
               "--external", *a.external]
        steps.append(Step("external", 0, "Fp", "external_manifest", cmd,
                          str(man / "external.json"), gpu=False,
                          inputs=[spec.partition("=")[2] for spec in a.external]))

    for s in a.seeds:
        sd = run / f"seed_{s}"
        # o id leva os orçamentos: trocá-los numa retomada gera os manifestos que faltam
        mid = f"s{s}/manifests_L{'-'.join(map(str, sorted(a.budgets)))}"
        cmd = [PY, "scripts/pseudolabels/make_manifests.py", "--data-dir", a.data_dir,
               "--split-config", SPLIT_CONFIG, "--out-dir", str(man), "--seeds", str(s),
               "--budgets", *map(str, a.budgets)]
        steps.append(Step(mid, s, "-", "manifests", cmd,
                          str(man / f"seed_{s}" / f"pool_L{max(a.budgets)}.json"), gpu=False,
                          inputs=[SPLIT_CONFIG]))

        for L in a.budgets:
            ld = sd / f"L{L}"
            labels = man / f"seed_{s}" / f"labels_L{L}.json"
            a_ckpt = ld / "A" / "best_PCK.pth"
            if "A" in arms:
                train(f"s{s}/L{L}/A/train", s, f"A-L{L}", labels, ld / "A", [mid],
                      iters=a.iters)
                evaluate(f"s{s}/L{L}/A/eval", s, f"A-L{L}", a_ckpt, ld / "A",
                         [f"s{s}/L{L}/A/train"])
            if "pool" in arms:
                views(f"s{s}/L{L}/pool", s, f"A-L{L}", a_ckpt,
                      ["--manifest", str(man / f"seed_{s}" / f"pool_L{L}.json")],
                      ld / "A" / "views_pool.npz", [f"s{s}/L{L}/A/train"], "views_pool")
            for arm in ("B", "C"):
                if arm not in arms:
                    continue
                d, p = ld / arm, f"s{s}/L{L}/{arm}"
                pseudo(f"{p}/pseudo", s, f"{arm}-L{L}", ld / "A" / "views_pool.npz",
                       RULES[arm], d / "pseudo", [f"s{s}/L{L}/pool"])
                train(f"{p}/pretrain", s, f"{arm}-L{L}", d / "pseudo" / "pseudo.json",
                      d / "pretrain", [f"{p}/pseudo"], iters=a.iters)
                train(f"{p}/finetune", s, f"{arm}-L{L}", labels, d / "finetune",
                      [f"{p}/pretrain"], mode="finetune",
                      load_from=d / "pretrain" / "best_PCK.pth")
                evaluate(f"{p}/eval", s, f"{arm}-L{L}", d / "finetune" / "best_PCK.pth", d,
                         [f"{p}/finetune"])

        full = man / "train_full.json"
        if "F" in arms:
            train(f"s{s}/F/train", s, "F", full, sd / "F", [mid], iters=a.iters)
            evaluate(f"s{s}/F/eval", s, "F", sd / "F" / "best_PCK.pth", sd / "F",
                     [f"s{s}/F/train"])
            views(f"s{s}/F/views_test", s, "F", sd / "F" / "best_PCK.pth",
                  ["--split", "test", "--split-config", SPLIT_CONFIG],
                  sd / "F" / "views_test.npz", [f"s{s}/F/train"], "views_test")
        if "F2x" in arms:
            train(f"s{s}/F2x/train", s, "F2x", full, sd / "F2x", [mid], iters=2 * a.iters)
            evaluate(f"s{s}/F2x/eval", s, "F2x", sd / "F2x" / "best_PCK.pth", sd / "F2x",
                     [f"s{s}/F2x/train"])
        if "Fp" in arms:
            d = sd / "Fp"
            views(f"s{s}/Fp/views_external", s, "Fp", sd / "F" / "best_PCK.pth",
                  ["--manifest", str(man / "external.json")], d / "views_external.npz",
                  [f"s{s}/F/train", "external"], "views_external")
            pseudo(f"s{s}/Fp/pseudo", s, "Fp", d / "views_external.npz", "density",
                   d / "pseudo", [f"s{s}/Fp/views_external"])
            train(f"s{s}/Fp/pretrain", s, "Fp", d / "pseudo" / "pseudo.json", d / "pretrain",
                  [f"s{s}/Fp/pseudo"], iters=a.iters)
            train(f"s{s}/Fp/labels", s, "Fp", full, d / "labels", [f"s{s}/Fp/pretrain"],
                  iters=a.iters, load_from=d / "pretrain" / "best_PCK.pth")
            evaluate(f"s{s}/Fp/eval", s, "Fp", d / "labels" / "best_PCK.pth", d,
                     [f"s{s}/Fp/labels"])

    check_order(steps)
    return steps


def check_order(steps: list[Step]) -> None:
    """Cada passo aparece uma vez e só depende de passos anteriores."""
    ids = [st.id for st in steps]
    if len(ids) != len(set(ids)):
        raise ValueError("passos repetidos no plano")
    for i, st in enumerate(steps):
        missing = [dep for dep in st.deps if dep not in ids[:i]]
        if missing:
            raise ValueError(f"{st.id} depende de {missing}, que não vêm antes")


# ── execução ─────────────────────────────────────────────────────────────────────────────────


def gpu_ok() -> bool:
    r = subprocess.run([PY, "-c", "import sys, torch; sys.exit(0 if torch.cuda.is_available() "
                        "else 1)"], capture_output=True)
    return r.returncode == 0


BIG_FILE = 64 * 2**20  # checkpoints: tamanho e as pontas em vez do conteúdo inteiro
EDGE = 2**20


def _file_sig(f: Path) -> str:
    """Conteúdo, nunca a data: o Drive não guarda a data ao remontar, e uma cópia muda a data."""
    size = f.stat().st_size
    if size <= BIG_FILE:
        return hashlib.sha1(f.read_bytes()).hexdigest()
    h = hashlib.sha1()
    with f.open("rb") as fh:
        h.update(fh.read(EDGE))
        fh.seek(size - EDGE)
        h.update(fh.read(EDGE))
    return f"{size}:{h.hexdigest()}"


def _write_atomic(path: Path, text: str) -> None:
    """Grava num temporário e troca de uma vez: uma queda no meio não deixa o arquivo cortado."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _signature(st: Step) -> str:
    """Comando + conteúdo dos arquivos que o passo lê (tamanho e pontas nos grandes)."""
    h = hashlib.sha1(json.dumps(st.cmd).encode())
    for inp in st.inputs:
        p = Path(inp)
        files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
        for f in files:
            h.update(f"{f}:{_file_sig(f) if f.exists() else '-'}".encode())
    return h.hexdigest()[:16]


def _is_done(st: Step, fingerprints: dict[str, str], sig: str) -> bool:
    return fingerprints.get(st.id) == sig and Path(st.output).exists()


def _load_fingerprints(run_dir: Path, resume: bool) -> dict[str, str] | None:
    """As assinaturas dos passos concluídos; ``None`` se o arquivo existe mas está ilegível."""
    fp_path = run_dir / "fingerprints.json"
    try:
        return json.loads(fp_path.read_text()) if resume and fp_path.exists() else {}
    except json.JSONDecodeError:
        print(f"ERRO: {fp_path} ilegível. Ele é o registro dos passos concluídos: apagá-lo refaz a "
              "rodada inteira. Restaure-o de uma cópia ou continue com outro --run-name.",
              file=sys.stderr)
        return None


def preview_plan(steps: list[Step], run_dir: Path, resume: bool) -> list[tuple[str, str]]:
    """O que a execução faria, sem executar: ``(id, situação)`` por passo.

    Mesma regra do ``run_plan``: um passo é pulado se a assinatura bate e a saída existe. Um
    passo que lê a saída de outro que roda também roda, porque a saída nova muda a assinatura.
    """
    fingerprints = _load_fingerprints(run_dir, resume)
    if fingerprints is None:
        raise SystemExit(2)
    out: list[tuple[str, str]] = []
    rewritten: list[Path] = []  # saídas que a execução vai regravar
    for st in steps:
        inputs = [Path(i) for i in st.inputs]
        if st.id not in fingerprints:
            status = "roda (novo)"
        elif any(o == i or i in o.parents for o in rewritten for i in inputs):
            status = "roda (entrada refeita)"
        elif _is_done(st, fingerprints, _signature(st)):
            status = "pula"
        elif not Path(st.output).exists():
            status = "roda (saída sumiu)"
        else:
            status = "roda (comando ou entradas mudaram)"
        if status != "pula":
            rewritten.append(Path(st.output))
        out.append((st.id, status))
    return out


def run_plan(steps: list[Step], run_dir: Path, resume: bool, *, runner=subprocess.run,
             check_gpu=gpu_ok) -> int:
    """Executa o plano. Devolve 0 (tudo ok), 1 (algum passo falhou) ou 3 (sem GPU)."""
    progress = run_dir / "progress.tsv"
    if progress.exists() and not resume:
        print(f"ERRO: {run_dir} já existe — use --resume ou outro --run-name.", file=sys.stderr)
        return 2
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    if not progress.exists():
        progress.write_text("time\tseed\tscenario\tstep\tstatus\tseconds\tlog\n")
    params = run_dir / "params.json"
    record = json.loads(params.read_text()) if params.exists() else {"runs": []}
    record["runs"].append({"started": datetime.now().isoformat(timespec="seconds"),
                           "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
                           "steps": [st.id for st in steps]})
    params.write_text(json.dumps(record, indent=2))
    (run_dir / "plan.json").write_text(json.dumps([asdict(st) for st in steps], indent=2))

    def log_row(st: Step, status: str, seconds: int, log: Path) -> None:
        with open(progress, "a") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}\t{st.seed}\t{st.arm}\t"
                    f"{st.id}\t{status}\t{seconds}\t{log}\n")

    fp_path = run_dir / "fingerprints.json"
    fingerprints = _load_fingerprints(run_dir, resume)
    if fingerprints is None:
        return 2
    bad: set[str] = set()
    for st in steps:
        log = run_dir / "logs" / (st.id.replace("/", "_") + ".log")
        sig = _signature(st)  # depois das dependências desta execução
        if _is_done(st, fingerprints, sig):
            print(f"[pula] {st.id} já concluído")
            continue
        if any(dep in bad for dep in st.deps):
            bad.add(st.id)
            log_row(st, "skip", 0, log)
            print(f"[pula] {st.id}: uma dependência falhou")
            continue
        if st.gpu and not check_gpu():
            log_row(st, "abort", 0, log)
            record["runs"][-1]["aborted"] = f"gpu antes de {st.id}"
            params.write_text(json.dumps(record, indent=2))
            print(f"GPU INDISPONÍVEL antes de {st.id} — execução interrompida")
            return 3
        if st.workdir and Path(st.workdir).exists():
            tag = "replaced" if Path(st.output).exists() else "incomplete"
            n = 1
            while Path(f"{st.workdir}.{tag}-{n}").exists():
                n += 1
            Path(st.workdir).rename(f"{st.workdir}.{tag}-{n}")
        Path(st.output).unlink(missing_ok=True)  # a saída antiga não pode passar por nova
        if fingerprints.pop(st.id, None) is not None:  # se falhar, não fica marcado como feito
            _write_atomic(fp_path, json.dumps(fingerprints, indent=2))
        log_row(st, "start", 0, log)
        print(f"[{datetime.now():%H:%M:%S}] {st.id}", flush=True)
        t0 = time.time()
        with open(log, "w") as f:
            rc = runner(st.cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        ok = rc == 0 and Path(st.output).exists()
        if ok:  # a assinatura é o registro de concluído; a linha done vem depois
            fingerprints[st.id] = sig
            _write_atomic(fp_path, json.dumps(fingerprints, indent=2))
        log_row(st, "done" if ok else "fail", int(time.time() - t0), log)
        if not ok:
            bad.add(st.id)
            print(f"    FALHOU (código {rc}) — veja {log}")
    record["runs"][-1]["finished"] = datetime.now().isoformat(timespec="seconds")
    params.write_text(json.dumps(record, indent=2))
    return 1 if bad else 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-name", default=datetime.now().strftime("%Y%m%d_%H%M%S_pseudolabels"))
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--arms", nargs="+", choices=ARM_ORDER, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--budgets", type=int, nargs="+", default=[50, 150])
    p.add_argument("--iters", type=int, default=7500)
    p.add_argument("--data-dir", default="data/3dsp")
    p.add_argument("--external", nargs="*", default=["brazil=runs/crops/brazil",
                                                     "3dsp-test=data/3dsp/test"])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="Só mostra o plano; com --resume, diz o que roda e o que é pulado")
    return p.parse_args(argv)


def main() -> None:
    args = _parse_args()

    run_dir = args.runs_root / args.run_name
    steps = build_plan(PlanArgs(run_dir, args.seeds, args.budgets, args.arms, args.iters,
                                args.data_dir, args.external))
    if args.dry_run:
        gpu = {st.id: st.gpu for st in steps}
        status = preview_plan(steps, run_dir, args.resume)
        for sid, what in status:
            print(f"{sid:<28} {'GPU' if gpu[sid] else 'CPU'}  {what}")
        n_run = sum(what != "pula" for _, what in status)
        n_gpu = sum(gpu[sid] for sid, what in status if what != "pula")
        print(f"{n_run} de {len(status)} passos rodam ({n_gpu} na GPU), {len(status) - n_run} "
              "pulados")
        if not args.resume and (run_dir / "progress.tsv").exists():
            print(f"AVISO: {run_dir} já existe; sem --resume, a execução recusa")
        return
    sys.exit(run_plan(steps, run_dir, args.resume))


if __name__ == "__main__":
    main()
