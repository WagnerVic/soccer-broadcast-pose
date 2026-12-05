from __future__ import annotations

import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "run_arms_under_test", ROOT / "scripts/pseudolabels/run_arms.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # as dataclasses do script procuram o módulo aqui
    spec.loader.exec_module(mod)
    return mod


def _plan(mod, tmp_path, arms, seeds=(1, 2), budgets=(50, 150)):
    return mod.build_plan(mod.PlanArgs(tmp_path / "run", list(seeds), list(budgets), arms))


def _arg(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_plan_order_and_unique_outputs(tmp_path) -> None:
    mod = _load()
    steps = _plan(mod, tmp_path, ["A", "F"])
    ids = [s.id for s in steps]
    assert ids[:5] == ["s1/manifests_L50-150", "s1/L50/A/train", "s1/L50/A/eval", "s1/L150/A/train",
                       "s1/L150/A/eval"]
    assert ids[5:8] == ["s1/F/train", "s1/F/eval", "s1/F/views_test"]
    assert ids[8] == "s2/manifests_L50-150" and len(ids) == 16
    outputs = [s.output for s in steps]
    assert len(outputs) == len(set(outputs))
    for s in steps:
        assert all(ids.index(d) < ids.index(s.id) for d in s.deps)


def test_a_uses_its_own_labels_and_f_uses_all(tmp_path) -> None:
    mod = _load()
    steps = {s.id: s for s in _plan(mod, tmp_path, ["A", "F"])}
    a = steps["s2/L150/A/train"].cmd
    assert _arg(a, "--train-manifest").endswith("manifests/seed_2/labels_L150.json")
    assert _arg(a, "--work-dir").endswith("seed_2/L150/A") and _arg(a, "--seed") == "2"
    assert _arg(a, "--iters") == "7500"
    f = steps["s1/F/train"].cmd
    assert _arg(f, "--train-manifest").endswith("manifests/train_full.json")
    ev = steps["s1/F/eval"].cmd
    assert _arg(ev, "--split") == "test"
    assert _arg(ev, "--split-config") == "configs/split_selection.json"
    assert _arg(ev, "--save-predictions").endswith("seed_1/F/preds_test.npz")


def test_b_and_c_pull_a_and_pool_of_the_same_seed_and_budget(tmp_path) -> None:
    mod = _load()
    steps = {s.id: s for s in _plan(mod, tmp_path, ["C"], seeds=(3,), budgets=(50,))}
    assert {"s3/L50/A/train", "s3/L50/pool"} <= set(steps)
    assert "s3/L50/B/pseudo" not in steps
    pseudo = steps["s3/L50/C/pseudo"]
    assert _arg(pseudo.cmd, "--views").endswith("seed_3/L50/A/views_pool.npz")
    assert _arg(pseudo.cmd, "--rule") == "density" and not pseudo.gpu
    pre = steps["s3/L50/C/pretrain"].cmd
    assert "--load-from" not in pre  # parte do Body7 do config, não do A
    assert _arg(pre, "--train-manifest").endswith("seed_3/L50/C/pseudo/pseudo.json")
    ft = steps["s3/L50/C/finetune"].cmd
    assert _arg(ft, "--mode") == "finetune"
    assert "--iters" not in ft  # o ajuste usa as 250 it da receita
    assert _arg(ft, "--load-from").endswith("seed_3/L50/C/pretrain/best_PCK.pth")
    assert _arg(ft, "--train-manifest").endswith("seed_3/labels_L50.json")
    ev = steps["s3/L50/C/eval"]
    assert _arg(ev.cmd, "--checkpoint").endswith("seed_3/L50/C/finetune/best_PCK.pth")
    assert ev.deps == ["s3/L50/C/finetune"]
    b = {s.id: s for s in _plan(mod, tmp_path, ["B"], seeds=(3,), budgets=(50,))}
    assert _arg(b["s3/L50/B/pseudo"].cmd, "--rule") == "fixed_ratio"


def test_fp_pulls_f_of_the_same_seed_and_runs_both_stages(tmp_path) -> None:
    mod = _load()
    steps = {s.id: s for s in _plan(mod, tmp_path, ["Fp"], seeds=(2,))}
    assert list(steps)[0] == "external" and "s2/F/train" in steps
    v = steps["s2/Fp/views_external"]
    assert _arg(v.cmd, "--checkpoint").endswith("seed_2/F/best_PCK.pth")
    assert set(v.deps) == {"s2/F/train", "external"}
    assert _arg(steps["s2/Fp/pseudo"].cmd, "--rule") == "density"
    pre, lab = steps["s2/Fp/pretrain"].cmd, steps["s2/Fp/labels"].cmd
    assert "--load-from" not in pre  # parte do Body7
    assert _arg(lab, "--load-from").endswith("seed_2/Fp/pretrain/best_PCK.pth")
    assert _arg(lab, "--train-manifest").endswith("train_full.json")
    assert _arg(lab, "--iters") == _arg(pre, "--iters") == "7500"
    assert _arg(steps["s2/Fp/pseudo"].cmd, "--views").endswith("seed_2/Fp/views_external.npz")
    assert _arg(pre, "--train-manifest").endswith("seed_2/Fp/pseudo/pseudo.json")
    assert _arg(steps["s2/Fp/eval"].cmd, "--checkpoint").endswith("seed_2/Fp/labels/best_PCK.pth")
    assert _arg(v.cmd, "--manifest").endswith("manifests/external.json")


def test_external_default_has_the_video_crops_and_the_3dsp_test(tmp_path) -> None:
    mod = _load()
    args = mod._parse_args(["--arms", "Fp"])
    assert args.external == ["brazil=runs/crops/brazil", "3dsp-test=data/3dsp/test"]
    plan = mod.build_plan(mod.PlanArgs(tmp_path / "run", [1], [50], ["Fp"],
                                       external=args.external))
    ext = plan[0].cmd
    assert ext[ext.index("--external") + 1:] == args.external


def test_f2x_doubles_the_iterations(tmp_path) -> None:
    mod = _load()
    steps = {s.id: s for s in _plan(mod, tmp_path, ["F2x"], seeds=(1,))}
    assert _arg(steps["s1/F2x/train"].cmd, "--iters") == "15000"


# ── executor ──────────────────────────────────────────────────────────────────────────────────


_WRITES = itertools.count()


class FakeRunner:
    """Cria a saída de cada passo (conteúdo novo a cada vez); falha nos ids pedidos."""

    def __init__(self, steps, fail=(), silent=(), broken=()):
        self.by_cmd = {tuple(s.cmd): s for s in steps}
        self.fail = set(fail)
        self.silent = set(silent)  # devolvem 0 sem gravar a saída
        self.broken = set(broken)  # gravam a saída e devolvem 1
        self.ran: list[str] = []

    def __call__(self, cmd, stdout=None, stderr=None):
        st = self.by_cmd[tuple(cmd)]
        self.ran.append(st.id)
        if st.id in self.fail:
            return SimpleNamespace(returncode=1)
        if st.id not in self.silent:
            Path(st.output).parent.mkdir(parents=True, exist_ok=True)
            Path(st.output).write_text(f"{st.id} {next(_WRITES)}")
        return SimpleNamespace(returncode=1 if st.id in self.broken else 0)


def _rows(run: Path) -> list[list[str]]:
    return [ln.split("\t") for ln in (run / "progress.tsv").read_text().splitlines()[1:]]


def test_executor_runs_all_and_resume_skips_done(tmp_path) -> None:
    mod = _load()
    steps = _plan(mod, tmp_path, ["A"], seeds=(1,), budgets=(50,))
    run = tmp_path / "run"
    r1 = FakeRunner(steps)
    assert mod.run_plan(steps, run, False, runner=r1, check_gpu=lambda: True) == 0
    assert r1.ran == [s.id for s in steps]
    assert [r[4] for r in _rows(run)] == ["start", "done"] * 3
    assert mod.run_plan(steps, run, False, runner=r1, check_gpu=lambda: True) == 2
    r2 = FakeRunner(steps)
    assert mod.run_plan(steps, run, True, runner=r2, check_gpu=lambda: True) == 0
    assert r2.ran == []


def test_switching_budgets_on_resume_rebuilds_the_manifests(tmp_path) -> None:
    mod = _load()
    run = tmp_path / "run"
    pilot = _plan(mod, tmp_path, ["A"], seeds=(1,), budgets=(50, 150))
    assert mod.run_plan(pilot, run, False, runner=FakeRunner(pilot), check_gpu=lambda: True) == 0
    steps = _plan(mod, tmp_path, ["A"], seeds=(1,), budgets=(20, 50))
    r = FakeRunner(steps)
    assert mod.run_plan(steps, run, True, runner=r, check_gpu=lambda: True) == 0
    assert r.ran == ["s1/manifests_L20-50", "s1/L20/A/train", "s1/L20/A/eval"]


def test_failure_skips_dependents_but_not_others(tmp_path) -> None:
    mod = _load()
    steps = _plan(mod, tmp_path, ["A"], seeds=(1,), budgets=(50, 150))
    r = FakeRunner(steps, fail={"s1/L50/A/train"})
    assert mod.run_plan(steps, tmp_path / "run", False, runner=r, check_gpu=lambda: True) == 1
    assert "s1/L50/A/eval" not in r.ran and "s1/L150/A/eval" in r.ran
    status = {row[3]: row[4] for row in _rows(tmp_path / "run")}
    assert status["s1/L50/A/train"] == "fail" and status["s1/L50/A/eval"] == "skip"


def test_no_gpu_aborts_the_whole_run(tmp_path) -> None:
    mod = _load()
    steps = _plan(mod, tmp_path, ["A"], seeds=(1, 2), budgets=(50,))
    r = FakeRunner(steps)
    assert mod.run_plan(steps, tmp_path / "run", False, runner=r, check_gpu=lambda: False) == 3
    assert r.ran == ["s1/manifests_L50"]  # passo de CPU roda; o primeiro de GPU interrompe tudo
    assert _rows(tmp_path / "run")[-1][4] == "abort"


def test_incomplete_training_is_set_aside_on_resume(tmp_path) -> None:
    mod = _load()
    steps = _plan(mod, tmp_path, ["A"], seeds=(1,), budgets=(50,))
    train = next(s for s in steps if s.id == "s1/L50/A/train")
    Path(train.workdir, "fase1").mkdir(parents=True)
    r = FakeRunner(steps)
    assert mod.run_plan(steps, tmp_path / "run", True, runner=r, check_gpu=lambda: True) == 0
    assert Path(f"{train.workdir}.incomplete-1", "fase1").is_dir()


def test_step_without_output_counts_as_failure(tmp_path) -> None:
    mod = _load()
    steps = _plan(mod, tmp_path, ["A"], seeds=(1,), budgets=(50,))

    def runner(cmd, stdout=None, stderr=None):
        return subprocess.CompletedProcess(cmd, 0)

    assert mod.run_plan(steps, tmp_path / "run", False, runner=runner,
                        check_gpu=lambda: True) == 1


def test_duplicate_or_backward_dependencies_are_rejected() -> None:
    mod = _load()

    def st(i, deps=()):
        return mod.Step(i, 1, "A", "x", ["true"], f"/tmp/{i}", deps=list(deps))

    mod.check_order([st("a"), st("b", ["a"])])
    with pytest.raises(ValueError, match="não vêm antes"):
        mod.check_order([st("b", ["a"]), st("a")])
    with pytest.raises(ValueError, match="repetidos"):
        mod.check_order([st("a"), st("a")])


def test_b_and_c_resume_after_a_and_after_a_failed_pretrain(tmp_path) -> None:
    mod = _load()
    run = tmp_path / "run"
    first = _plan(mod, tmp_path, ["pool"], seeds=(1,), budgets=(50,))
    assert mod.run_plan(first, run, False, runner=FakeRunner(first), check_gpu=lambda: True) == 0

    steps = _plan(mod, tmp_path, ["B", "C"], seeds=(1,), budgets=(50,))
    r = FakeRunner(steps, fail={"s1/L50/C/pretrain"})
    assert mod.run_plan(steps, run, True, runner=r, check_gpu=lambda: True) == 1
    stages = ["pseudo", "pretrain", "finetune", "eval"]
    assert r.ran == [f"s1/L50/B/{x}" for x in stages] + ["s1/L50/C/pseudo", "s1/L50/C/pretrain"]

    r2 = FakeRunner(steps)
    assert mod.run_plan(steps, run, True, runner=r2, check_gpu=lambda: True) == 0
    assert r2.ran == [f"s1/L50/C/{x}" for x in stages[1:]]


def _run(mod, steps, run, resume, **kw):
    r = FakeRunner(steps, **{k: kw.pop(k) for k in ("fail", "silent", "broken") if k in kw})
    code = mod.run_plan(steps, run, resume, runner=r, check_gpu=kw.pop("check_gpu", lambda: True))
    return code, r.ran


def test_changed_iterations_rerun_the_training_and_what_reads_it(tmp_path) -> None:
    mod = _load()
    run = tmp_path / "run"
    plan = lambda it: mod.build_plan(mod.PlanArgs(run, [1], [50], ["A"], iters=it))  # noqa: E731
    assert _run(mod, plan(7500), run, False)[0] == 0
    code, ran = _run(mod, plan(15000), run, True)
    assert code == 0 and ran == ["s1/L50/A/train", "s1/L50/A/eval"]
    assert (run / "seed_1" / "L50" / "A.replaced-1").is_dir()
    assert _run(mod, plan(15000), run, True)[1] == []


def test_changed_external_crops_rerun_only_the_fp_chain(tmp_path) -> None:
    mod = _load()
    run, crops = tmp_path / "run", tmp_path / "brazil"
    (crops / "f000001").mkdir(parents=True)
    (crops / "f000001" / "info.ini").write_text("a")
    steps = mod.build_plan(mod.PlanArgs(run, [1], [50], ["Fp"], external=[f"brazil={crops}"]))
    assert _run(mod, steps, run, False)[0] == 0
    (crops / "f000002").mkdir()
    (crops / "f000002" / "info.ini").write_text("b")  # extração refeita com outro filtro
    code, ran = _run(mod, steps, run, True)
    assert code == 0
    assert ran == ["external"] + [f"s1/Fp/{x}" for x in
                                  ("views_external", "pseudo", "pretrain", "labels", "eval")]


def test_step_left_behind_by_an_abort_sees_the_new_checkpoint(tmp_path) -> None:
    mod = _load()
    run = tmp_path / "run"
    plan = lambda it: mod.build_plan(mod.PlanArgs(run, [1], [50], ["A"], iters=it))  # noqa: E731
    assert _run(mod, plan(7500), run, False)[0] == 0
    gpu = iter([True, False])  # o treino refaz; a avaliação é interrompida
    assert _run(mod, plan(15000), run, True, check_gpu=lambda: next(gpu))[0] == 3
    assert _run(mod, plan(15000), run, True)[1] == ["s1/L50/A/eval"]


@pytest.mark.parametrize("silent", ["s1/L50/A/train", "s1/L50/B/pseudo"])  # com e sem pasta
def test_rerun_without_new_output_counts_as_failure(tmp_path, silent) -> None:
    mod = _load()
    run = tmp_path / "run"
    plan = lambda it: mod.build_plan(mod.PlanArgs(run, [1], [50], ["A", "B"], iters=it))  # noqa: E731
    assert _run(mod, plan(7500), run, False)[0] == 0
    code, ran = _run(mod, plan(15000), run, True, silent={silent})
    assert code == 1 and ran[-1] == silent  # a saída antiga não conta como nova


def test_signature_reads_content_of_small_files_and_date_of_big_ones(tmp_path, monkeypatch):
    mod = _load()
    f = tmp_path / "labels.json"
    f.write_text("igual")
    st = mod.Step("x", 1, "A", "train", ["cmd"], "out", inputs=[str(f)])
    before = mod._signature(st)
    os.utime(f, ns=(1, 1))  # regravado com o mesmo conteúdo
    assert mod._signature(st) == before
    monkeypatch.setattr(mod, "BIG_FILE", 0)  # agora conta como checkpoint
    big = mod._signature(st)
    os.utime(f, ns=(2, 2))
    assert mod._signature(st) != big


def test_step_with_signature_but_no_done_row_is_not_redone(tmp_path) -> None:
    mod = _load()
    run = tmp_path / "run"
    steps = _plan(mod, tmp_path, ["A"], seeds=(1,), budgets=(50,))
    assert _run(mod, steps, run, False)[0] == 0
    progress = run / "progress.tsv"
    lines = progress.read_text().splitlines()
    # interrompido depois de gravar a assinatura do treino e antes da linha done
    progress.write_text("\n".join(ln for ln in lines if "s1/L50/A/train\tdone" not in ln))
    assert "s1/L50/A/train\tdone" not in progress.read_text()
    assert _run(mod, steps, run, True)[1] == []


def test_rerun_that_fails_is_no_longer_counted_as_done(tmp_path) -> None:
    mod = _load()
    run = tmp_path / "run"
    steps = _plan(mod, tmp_path, ["A"], seeds=(1,), budgets=(50,))
    assert _run(mod, steps, run, False)[0] == 0
    ckpt = next(s.output for s in steps if s.id == "s1/L50/A/train")
    Path(ckpt).unlink()
    # o treino refeito grava o checkpoint e cai depois: mesma assinatura, saída presente
    code, ran = _run(mod, steps, run, True, broken={"s1/L50/A/train"})
    assert code == 1 and ran == ["s1/L50/A/train"] and Path(ckpt).exists()
    assert _run(mod, steps, run, True)[1] == ["s1/L50/A/train", "s1/L50/A/eval"]


def test_crash_while_recording_the_signature_leaves_no_done_row(tmp_path) -> None:
    mod = _load()
    run = tmp_path / "run"
    steps = _plan(mod, tmp_path, ["A"], seeds=(1,), budgets=(50,))
    fake = FakeRunner(steps)

    def runner(cmd, **kw):
        out = fake(cmd, **kw)
        if fake.ran[-1] == "s1/L50/A/train":
            (run / "fingerprints.json").unlink()
            (run / "fingerprints.json").mkdir()  # a gravação da assinatura vai falhar
        return out

    with pytest.raises(IsADirectoryError):
        mod.run_plan(steps, run, False, runner=runner, check_gpu=lambda: True)
    assert [r[4] for r in _rows(run) if r[3] == "s1/L50/A/train"] == ["start"]


def test_without_resume_no_signature_is_trusted(tmp_path) -> None:
    mod = _load()
    run = tmp_path / "run"
    steps = _plan(mod, tmp_path, ["A"], seeds=(1,), budgets=(50,))
    assert _run(mod, steps, run, False)[0] == 0
    (run / "progress.tsv").unlink()  # sobrou o fingerprints.json de outra execução
    assert _run(mod, steps, run, False)[1] == [s.id for s in steps]


def test_signatures_are_swapped_in_whole(tmp_path, monkeypatch) -> None:
    mod = _load()
    run = tmp_path / "run"
    plan = lambda it: mod.build_plan(mod.PlanArgs(run, [1], [50], ["A"], iters=it))  # noqa: E731
    assert _run(mod, plan(7500), run, False)[0] == 0
    fp = run / "fingerprints.json"
    before = fp.read_text()

    def crash(src, dst):  # a queda vem antes da troca: o arquivo antigo fica inteiro
        raise OSError("queda")

    monkeypatch.setattr(mod.os, "replace", crash)
    with pytest.raises(OSError, match="queda"):
        _run(mod, plan(15000), run, True)
    assert fp.read_text() == before and json.loads(before)


def test_unreadable_signatures_stop_the_resume(tmp_path, capsys) -> None:
    mod = _load()
    run = tmp_path / "run"
    steps = _plan(mod, tmp_path, ["A"], seeds=(1,), budgets=(50,))
    assert _run(mod, steps, run, False)[0] == 0
    (run / "fingerprints.json").write_text('{"s1/manifests_L50": "ab')  # cortado no meio
    assert _run(mod, steps, run, True) == (2, [])
    assert "fingerprints.json ilegível" in capsys.readouterr().err
