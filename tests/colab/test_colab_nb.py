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
    vals = {s: v + 0.09 for s, v in PCK.items()}
    nb.check_dfull_pck(_fm(tmp_path / "fm", vals), _table3(tmp_path / "t.csv"))


def _avisos(fm: Path) -> list[str]:
    return json.loads((fm / "conferencia_tabela3.json").read_text())["avisos"]


def test_check_dfull_pck_avisa_um_modelo_fora_da_tolerancia_e_segue(tmp_path, capsys):
    vals = dict(PCK, **{"5": PCK["5"] + 0.11})
    fm = _fm(tmp_path / "fm", vals)
    rows = nb.check_dfull_pck(fm, _table3(tmp_path / "t.csv"))  # não para a rodada
    assert len(rows) == 10
    assert len(_avisos(fm)) == 1 and _avisos(fm)[0].startswith("seed_5")
    assert "[AVISO]" in capsys.readouterr().out


def test_check_dfull_pck_grava_a_conferencia_sem_avisos(tmp_path):
    fm = _fm(tmp_path / "fm", PCK)
    nb.check_dfull_pck(fm, _table3(tmp_path / "t.csv"))
    rec = json.loads((fm / "conferencia_tabela3.json").read_text())
    assert rec["avisos"] == [] and len(rec["linhas"]) == 10


def test_check_dfull_pck_compara_porcentagem_com_fracao(tmp_path):
    # Se a conversão de fração para porcentagem sumir, 0,67 contra 67 tem de virar aviso.
    vals = {s: v / 100 for s, v in PCK.items()}
    fm = _fm(tmp_path / "fm", vals)
    nb.check_dfull_pck(fm, _table3(tmp_path / "t.csv"))
    assert len(_avisos(fm)) == 10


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


def test_check_dfull_pck_confere_so_a_primeira_semente(tmp_path):
    t = _table3(tmp_path / "t.csv")
    fm = _fm(tmp_path / "fm", {"1": PCK["1"]})
    assert [r["modelo"] for r in nb.check_dfull_pck(fm, t, only=["seed_1"])] == ["seed_1"]
    with pytest.raises(RuntimeError, match="1 modelos conferidos, esperados 10"):
        nb.check_dfull_pck(fm, t)
    _fm(fm, {"2": PCK["2"] + 1})  # reexecução: os outros já na pasta, um deles fora
    assert len(nb.check_dfull_pck(fm, t, only=["seed_1"])) == 1
    assert _avisos(fm) == []  # o seed_2 fora não entra na conferência só da semente 1
    with pytest.raises(RuntimeError, match="0 modelos conferidos, esperados 1"):
        nb.check_dfull_pck(fm, t, only=["seed_9"])


# ── npz cortado ──────────────────────────────────────────────────────────────────────────────


def test_npz_ok_recusa_arquivo_cortado(tmp_path):
    import numpy as np

    path = tmp_path / "views_test.npz"
    np.savez(path, views=np.arange(4000.0), key=np.arange(10))
    assert nb.npz_ok(path)
    path.write_bytes(path.read_bytes()[:-2000])  # a VM caiu no meio da gravação
    assert not nb.npz_ok(path)
    assert not nb.npz_ok(tmp_path / "nao_existe.npz")


# ── ambiente conferido ───────────────────────────────────────────────────────────────────────


def test_ambiente_conferido_exige_a_etapa_1_e_o_mesmo_venv(tmp_path):
    path = tmp_path / "fm_dfull" / "ambiente_ok.json"
    with pytest.raises(RuntimeError, match="rode a Etapa 1"):
        nb.require_environment_ok(path, "abc")
    nb.mark_environment_ok(path, [{}] * 10, "1234567", "abc")
    assert nb.require_environment_ok(path, "abc")["modelos"] == 10
    with pytest.raises(RuntimeError, match="o venv mudou"):
        nb.require_environment_ok(path, "def")


# ── campanha ─────────────────────────────────────────────────────────────────────────────────

CAMP = {"run": "r", "seeds": "1 2 3 4 5", "budgets": "50 150", "iters": 7500,
        "seeds_l50_extra": ""}


def test_campanha_grava_na_primeira_vez_e_le_depois(tmp_path):
    run = tmp_path / "runs" / "r"
    assert nb.campaign(run, "camp", "aaa", dict(CAMP)) == CAMP
    assert (run / "campanha.json").exists()
    assert nb.campaign(run, "camp", "aaa") == CAMP  # etapas 3 a 5 só leem
    assert nb.campaign(run, "camp", "aaa", dict(CAMP)) == CAMP


def test_campanha_para_se_um_parametro_muda(tmp_path):
    run = tmp_path / "r"
    nb.campaign(run, "camp", "aaa", dict(CAMP))
    with pytest.raises(RuntimeError, match="budgets: '50 150' → '50 100'"):
        nb.campaign(run, "camp", "aaa", dict(CAMP, budgets="50 100"))
    with pytest.raises(RuntimeError, match="novo"):
        nb.campaign(run, "camp", "aaa", dict(CAMP, novo=1))


def test_campanha_para_se_o_codigo_mudou(tmp_path):
    run = tmp_path / "r"
    nb.campaign(run, "camp", "aaa", dict(CAMP))
    with pytest.raises(RuntimeError, match="commit: aaa → bbb"):
        nb.campaign(run, "camp", "bbb")  # tag movida
    with pytest.raises(RuntimeError, match="ref: camp → outra"):
        nb.campaign(run, "outra", "aaa")


def test_campanha_sem_arquivo_nas_etapas_seguintes(tmp_path):
    with pytest.raises(RuntimeError, match="a Etapa 2 grava"):
        nb.campaign(tmp_path / "r", "camp", "aaa")


def test_chamadas_do_run_arms_sem_sementes_extras():
    calls = nb.run_arms_args(CAMP, "A F")
    assert calls == ["--run-name r --iters 7500 --resume --arms A F --seeds 1 2 3 4 5 "
                     "--budgets 50 150"]


def test_chamadas_do_run_arms_poem_as_extras_so_no_menor_orcamento():
    camp = dict(CAMP, budgets="150 50", seeds_l50_extra="6 7 8")
    main, extra = nb.run_arms_args(camp, "B C")
    assert main.endswith("--seeds 1 2 3 4 5 --budgets 150 50")
    assert extra.endswith("--arms B C --seeds 6 7 8 --budgets 50")
    assert "--resume" in extra and "--iters 7500" in extra


def test_chamadas_do_run_arms_respeitam_a_sessao():
    camp = dict(CAMP, seeds_l50_extra="6 7 8")
    assert nb.run_arms_args(camp, "A", "1 2") == [
        "--run-name r --iters 7500 --resume --arms A --seeds 1 2 --budgets 50 150"]
    assert nb.run_arms_args(camp, "A", "5 6") == [
        "--run-name r --iters 7500 --resume --arms A --seeds 5 --budgets 50 150",
        "--run-name r --iters 7500 --resume --arms A --seeds 6 --budgets 50"]
    with pytest.raises(RuntimeError, match="fora da campanha"):
        nb.run_arms_args(camp, "A", "9")


# ── variação do A ────────────────────────────────────────────────────────────────────────────


def _arm(run: Path, seed: int, sel: float, test: float) -> None:
    d = run / f"seed_{seed}" / "L50" / "A"
    (d / "tables").mkdir(parents=True)
    phases = [{"pck_selection": 0.0}, {"pck_selection": sel}, {"pck_selection": 0.99}]
    (d / "selection.json").write_text(json.dumps({"phases": phases, "final_phase": 2}))
    (d / "tables" / "x.json").write_text(json.dumps({"pck_02": test}))


def test_dp_do_a_na_selecao_e_no_teste(tmp_path):
    for seed, sel, test in ((1, 0.60, 0.50), (2, 0.62, 0.54), (3, 0.64, 0.52)):
        _arm(tmp_path, seed, sel, test)
    out = nb.arm_spread(tmp_path, "L50/A")
    assert out["seleção"]["n"] == 3
    assert out["seleção"]["media"] == pytest.approx(62.0)
    assert out["seleção"]["dp"] == pytest.approx(2.0)  # amostral: ddof=1
    assert out["teste"]["dp"] == pytest.approx(2.0)


def test_dp_do_a_pede_duas_sementes(tmp_path):
    _arm(tmp_path, 1, 0.6, 0.5)
    with pytest.raises(RuntimeError, match="o DP pede 2"):
        nb.arm_spread(tmp_path, "L50/A")


# ── recortes do Brasil ───────────────────────────────────────────────────────────────────────


def _crops(root: Path, n: int = 3) -> Path:
    for i in range(n):
        d = root / f"f{i:06d}"
        d.mkdir(parents=True)
        (d / "000.jpg").write_bytes(b"jpg")
    (root / "extraction.json").write_text(json.dumps(
        {"n_frames": 264, "n_frames_kept": 194, "n_crops": n}))
    return root


def test_extracao_pela_metade_para(tmp_path):
    assert not nb.extraction_done(tmp_path / "brazil")
    (tmp_path / "brazil" / "f000000").mkdir(parents=True)  # caiu antes do extraction.json
    with pytest.raises(RuntimeError, match="Apague a pasta"):
        nb.extraction_done(tmp_path / "brazil")
    assert nb.extraction_done(_crops(tmp_path / "ok"))


def test_copia_dos_recortes_para_o_disco(tmp_path):
    src, dst = _crops(tmp_path / "drive"), tmp_path / "local" / "crops_brazil"
    dst.parent.mkdir()
    nb.copy_crops(src, dst)
    assert sorted(p.relative_to(dst) for p in dst.rglob("*.jpg")) == \
        sorted(p.relative_to(src) for p in src.rglob("*.jpg"))
    (dst / "f000000" / "000.jpg").write_bytes(b"marca")
    nb.copy_crops(src, dst)  # já está lá: não copia de novo
    assert (dst / "f000000" / "000.jpg").read_bytes() == b"marca"


def test_copia_refaz_se_a_extracao_mudou(tmp_path):
    src, dst = _crops(tmp_path / "drive"), tmp_path / "crops_brazil"
    nb.copy_crops(src, dst)
    (src / "extraction.json").write_text(json.dumps({"n_crops": 9}))
    (dst / "lixo.jpg").write_bytes(b"x")
    nb.copy_crops(src, dst)
    assert not (dst / "lixo.jpg").exists()


def test_copia_recusa_extracao_incompleta(tmp_path):
    (tmp_path / "drive" / "f000000").mkdir(parents=True)
    with pytest.raises(RuntimeError):
        nb.copy_crops(tmp_path / "drive", tmp_path / "dst")
    assert not (tmp_path / "dst").exists()
