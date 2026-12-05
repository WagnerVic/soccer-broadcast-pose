from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("colab_nb_under_test",
                                                  ROOT / "scripts/colab/nb.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


nb = _load()

SEEDS = ["726553664", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
PCK = {s: 67.0 + i / 10 for i, s in enumerate(SEEDS)}


# ── sh ───────────────────────────────────────────────────────────────────────────────────────


def test_sh_repassa_a_saida_pelo_print():
    # O que vai direto para o descritor do processo não aparece na célula; só o print aparece.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        nb.sh("echo linha-1; echo linha-2 >&2")
    assert buf.getvalue().splitlines()[1:] == ["linha-1", "linha-2"]


def test_sh_levanta_erro_com_codigo_diferente_de_zero():
    with pytest.raises(RuntimeError, match="código 3"):
        nb.sh("echo antes; exit 3")


def test_sh_usa_bash():
    # No macOS o /bin/sh é o bash em modo POSIX; no Linux, o dash. Os dois falham aqui.
    nb.sh('[[ -n "$BASH_VERSION" ]] && ! shopt -oq posix')


# ── D-FULL ───────────────────────────────────────────────────────────────────────────────────


def _dfull(root: Path, names: list[str]) -> None:
    for n in names:
        p = root / n / "cenario_D" / "best_PCK.pth"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"x")


def test_dfull_checkpoints_devolve_os_10_pelo_nome_da_semente(tmp_path):
    names = [f"seed_{s}" for s in SEEDS]
    _dfull(tmp_path, names)
    found = nb.dfull_checkpoints(tmp_path)
    assert sorted(found) == sorted(names)
    assert found["seed_3"] == tmp_path / "seed_3/cenario_D/best_PCK.pth"


def test_dfull_checkpoints_exige_10(tmp_path):
    _dfull(tmp_path, [f"seed_{s}" for s in SEEDS[:9]])
    with pytest.raises(RuntimeError, match="9 D-FULL"):
        nb.dfull_checkpoints(tmp_path)


def _table3(path: Path) -> Path:
    rows = ["run,seed,scenario,config,split,pck_02,checkpoint"]
    for s, v in PCK.items():
        rows.append(f"r,{s},D-FULL,D,val,{v},x")
        rows.append(f"r,{s},D-FULL,D,train,{v + 5},x")  # outra divisão: não pode ser usada
        rows.append(f"r,{s},C-RAW,C,val,{v - 20},x")    # outro cenário: idem
    path.write_text("\n".join(rows) + "\n")
    return path


def _fm(root: Path, values: dict[str, float]) -> Path:
    for s, v in values.items():
        t = root / f"seed_{s}" / "tables"
        t.mkdir(parents=True)
        (t / "finetuned_cenario_D_test.json").write_text(json.dumps({"pck_02": v / 100}))
    return root


def test_check_dfull_pck_aceita_a_tabela_reproduzida(tmp_path):
    rows = nb.check_dfull_pck(_fm(tmp_path / "fm", PCK), _table3(tmp_path / "t.csv"))
    assert len(rows) == 10
    assert all(abs(r["diferenca_pp"]) < 1e-9 for r in rows)


def test_check_dfull_pck_aceita_diferenca_dentro_da_tolerancia(tmp_path):
    vals = {s: v + 0.04 for s, v in PCK.items()}
    nb.check_dfull_pck(_fm(tmp_path / "fm", vals), _table3(tmp_path / "t.csv"))


def test_check_dfull_pck_recusa_um_modelo_fora_da_tolerancia(tmp_path):
    vals = dict(PCK, **{"5": PCK["5"] + 0.06})
    with pytest.raises(RuntimeError, match="seed_5"):
        nb.check_dfull_pck(_fm(tmp_path / "fm", vals), _table3(tmp_path / "t.csv"))


def test_check_dfull_pck_compara_porcentagem_com_fracao(tmp_path):
    # Se a conversão de fração para porcentagem sumir, 0,67 contra 67 tem de falhar.
    vals = {s: v / 100 for s, v in PCK.items()}
    with pytest.raises(RuntimeError):
        nb.check_dfull_pck(_fm(tmp_path / "fm", vals), _table3(tmp_path / "t.csv"))


def test_check_dfull_pck_recusa_modelo_faltando(tmp_path):
    vals = {s: v for s, v in PCK.items() if s != "7"}
    with pytest.raises(RuntimeError, match="9 modelos"):
        nb.check_dfull_pck(_fm(tmp_path / "fm", vals), _table3(tmp_path / "t.csv"))


def test_check_dfull_pck_recusa_modelo_sem_tabela(tmp_path):
    fm = _fm(tmp_path / "fm", PCK)
    for f in (fm / "seed_2" / "tables").glob("*.json"):
        f.unlink()
    with pytest.raises(RuntimeError, match="seed_2: sem tabela"):
        nb.check_dfull_pck(fm, _table3(tmp_path / "t.csv"))


def test_check_dfull_pck_recusa_semente_fora_da_tabela(tmp_path):
    fm = _fm(tmp_path / "fm", PCK)
    _fm(fm, {"42": 67.0})
    with pytest.raises(RuntimeError, match="seed_42: sem linha"):
        nb.check_dfull_pck(fm, _table3(tmp_path / "t.csv"))


# ── poda ─────────────────────────────────────────────────────────────────────────────────────


def _training(work: Path, done: bool) -> list[Path]:
    phases = []
    for i in (1, 2, 3):
        p = work / f"fase{i}" / f"best_PCK_iter_{i * 250}.pth"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"x" * 10)
        phases.append(p)
    (work / "fase1" / "last_checkpoint").write_text("x")
    if done:
        (work / "best_PCK.pth").write_bytes(b"x")
        (work / "selection.json").write_text("{}")
    return phases


def test_poda_lista_so_fases_de_treino_concluido(tmp_path):
    done = _training(tmp_path / "seed_1" / "L50" / "A", done=True)
    _training(tmp_path / "seed_1" / "F", done=False)
    assert nb.prune_phase_checkpoints(tmp_path) == done
    assert all(p.exists() for p in done)  # sem apply, nada sai


def test_poda_exige_selection_json(tmp_path):
    work = tmp_path / "seed_1" / "F"
    _training(work, done=True)
    (work / "selection.json").unlink()  # best_PCK.pth sem selection.json: treino incompleto
    assert nb.prune_phase_checkpoints(tmp_path) == []


def test_poda_com_apply_apaga_so_as_fases(tmp_path):
    work = tmp_path / "seed_1" / "F"
    phases = _training(work, done=True)
    nb.prune_phase_checkpoints(tmp_path, apply=True)
    assert not any(p.exists() for p in phases)
    assert (work / "best_PCK.pth").exists()
    assert (work / "fase1" / "last_checkpoint").exists()
