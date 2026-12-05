"""O controle da campanha: regras de decisão, ordem das etapas e retomada, com um papermill
falso que imita o que cada notebook grava."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("controle", ROOT / "scripts/colab/controle.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)


def _sel(path: Path, pp: float) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "selection.json").write_text(json.dumps(
        {"phases": [{"pck_selection": 0.0}, {"pck_selection": pp / 100}], "final_phase": 2}))


def _pilot(run_dir: Path, f: float, f2x: float, a150: float, a50: float = 60.0) -> None:
    _sel(run_dir / "seed_1" / "F", f)
    _sel(run_dir / "seed_1" / "F2x", f2x)
    _sel(run_dir / "seed_1" / "L150" / "A", a150)
    _sel(run_dir / "seed_1" / "L50" / "A", a50)


# ── regras ──────────────────────────────────────────────────────────────────────────────────


def test_selection_pp_le_a_fase_escolhida(tmp_path):
    _sel(tmp_path, 71.5)
    assert C.selection_pp(tmp_path / "selection.json") == pytest.approx(71.5)


@pytest.mark.parametrize("f2x, ref", [(81.0, "F2x"), (80.99, "F"), (79.0, "F")])
def test_f2x_vira_referencia_com_ganho_de_1_pp(tmp_path, f2x, ref):
    _pilot(tmp_path, f=80.0, f2x=f2x, a150=70.0)
    assert C.pilot_decisions(tmp_path)["fp_reference"] == ref


@pytest.mark.parametrize("a150, budgets", [(77.01, "20 50"), (77.0, "50 150"), (70.0, "50 150")])
def test_orcamentos_20_50_se_o_maior_l_ficar_perto_do_f(tmp_path, a150, budgets):
    _pilot(tmp_path, f=80.0, f2x=80.0, a150=a150)
    assert C.pilot_decisions(tmp_path)["budgets"] == budgets


@pytest.mark.parametrize("vals, extra", [([60, 61, 62, 63, 64], "6 7 8"),
                                         ([60, 60.5, 61, 61.5, 62], "")])
def test_sementes_extras_pelo_dp_amostral_do_menor_l(tmp_path, vals, extra):
    for s, v in enumerate(vals, 1):
        _sel(tmp_path / f"seed_{s}" / "L50" / "A", v)
        _sel(tmp_path / f"seed_{s}" / "L150" / "A", 70.0)  # o maior L não entra
    out = C.extra_seeds(tmp_path, "1 2 3 4 5", "50 150")
    assert out["seeds_l50_extra"] == extra
    assert out["L"] == 50


def test_sementes_extras_usam_o_menor_l_depois_da_troca(tmp_path):
    for s, v in enumerate([60, 63, 66, 69, 72], 1):
        _sel(tmp_path / f"seed_{s}" / "L20" / "A", v)
    assert C.extra_seeds(tmp_path, "1 2 3 4 5", "20 50")["L"] == 20


def test_dp_e_amostral(tmp_path):
    # [0; 1,1; 2,2]: amostral 1,1 (pede), populacional 0,9 (não pediria)
    for s, v in enumerate([60.0, 61.1, 62.2], 1):
        _sel(tmp_path / f"seed_{s}" / "L50" / "A", v)
    assert C.extra_seeds(tmp_path, "1 2 3", "50 150")["seeds_l50_extra"] == "6 7 8"


def test_dp_igual_ao_limiar_nao_pede_sementes(tmp_path):
    # DP amostral de [0, 1, 2] = 1,0 exato: só acima do limiar entra
    for s, v in enumerate([60.0, 61.0, 62.0], 1):
        _sel(tmp_path / f"seed_{s}" / "L50" / "A", v)
    assert C.extra_seeds(tmp_path, "1 2 3", "50 150")["seeds_l50_extra"] == ""


# ── campanha com papermill falso ────────────────────────────────────────────────────────────


def papermill_params(cmd: list[str]) -> dict:
    """Os parâmetros como o papermill os injeta: "-r" cru, "-p" com o tipo adivinhado."""
    def guess(v: str):
        if v in ("True", "False", "None"):
            return {"True": True, "False": False, "None": None}[v]
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
        return v

    return {cmd[i + 1]: (guess(cmd[i + 2]) if c == "-p" else cmd[i + 2])
            for i, c in enumerate(cmd) if c in ("-p", "-r")}



class FakeNotebooks:
    """Imita o que cada notebook grava. ``fail`` = chaves de notebook/modo que falham."""

    def __init__(self, run_dir: Path, pilot=(80.0, 80.0, 70.0), a50=(60, 60.2, 60.4, 60.6, 60.8),
                 gate=True, fail=()):
        self.run_dir, self.pilot, self.a50, self.gate, self.fail = run_dir, pilot, a50, gate, fail
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, cmd: list[str]) -> int:
        nb = Path(cmd[cmd.index("-m") + 2]).name
        params = papermill_params(cmd)
        self.calls.append((nb, params))
        tag = f"{nb}:{params.get('MODO', '')}"
        if tag in self.fail or nb in self.fail:
            return 1
        if nb == "02_piloto_A_F.ipynb" and params["MODO"] in ("piloto", "sementes"):
            cp = {"run": params["RUN"], "seeds": params["SEEDS"], "budgets": params["BUDGETS"],
                  "iters": int(params["ITERS"]), "seeds_l50_extra": params["SEEDS_L50_EXTRA"]}
            path = self.run_dir / "campanha.json"
            if path.exists() and json.loads(path.read_text())["params"] != cp:
                return 1  # o campaign() do nb.py para na divergência
            self.run_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"params": cp}))
            if params["MODO"] == "piloto":
                _pilot(self.run_dir, *self.pilot)
            else:
                small = min(params["BUDGETS"].split(), key=int)
                for s, v in enumerate(self.a50, 1):
                    _sel(self.run_dir / f"seed_{s}" / f"L{small}" / "A", v)
        if nb == "03_pool_portao.ipynb":
            if not (self.run_dir / "campanha.json").exists():
                return 1
            d = self.run_dir / "analise_pseudo"
            d.mkdir(parents=True, exist_ok=True)
            (d / "analysis.json").write_text(json.dumps({"gate": {"passes": self.gate}}))
        return 0

    def order(self) -> list[str]:
        return [f"{nb}:{p.get('MODO', '')}" for nb, p in self.calls]


def _ctx(tmp_path: Path, fake: FakeNotebooks) -> dict:
    exec_dir = tmp_path / "executados"
    exec_dir.mkdir(exist_ok=True)
    return {"repo": tmp_path / "repo", "ref": "colab-x", "exec_dir": exec_dir, "runner": fake,
            "run_dir": fake.run_dir, "state": C.State(tmp_path / "estado.json")}


FULL = ["01_moda_dfull.ipynb:", "02_piloto_A_F.ipynb:fumaça", "02_piloto_A_F.ipynb:piloto",
        "02_piloto_A_F.ipynb:sementes", "03_pool_portao.ipynb:", "05_extracao_brasil.ipynb:",
        "06_brasil_Fp.ipynb:", "04_B_C.ipynb:", "06_brasil_Fp.ipynb:"]


def test_campanha_inteira_na_ordem(tmp_path):
    fake = FakeNotebooks(tmp_path / "run")
    assert C.campaign(_ctx(tmp_path, fake)) == 0
    assert fake.order() == FULL
    assert all(p["REF"] == "colab-x" for _, p in fake.calls)


def test_ambiente_reprovado_para_tudo(tmp_path):
    fake = FakeNotebooks(tmp_path / "run", fail=("01_moda_dfull.ipynb",))
    assert C.campaign(_ctx(tmp_path, fake)) == 1
    # uma tentativa e uma repetição, e nada mais
    assert fake.order() == ["01_moda_dfull.ipynb:", "01_moda_dfull.ipynb:"]


def test_fumaca_reprovada_nao_deixa_o_piloto_rodar(tmp_path):
    fake = FakeNotebooks(tmp_path / "run", fail=("02_piloto_A_F.ipynb:fumaça",))
    assert C.campaign(_ctx(tmp_path, fake)) == 1
    assert "02_piloto_A_F.ipynb:piloto" not in fake.order()


def test_ate_para_com_sucesso_depois_da_fumaca(tmp_path):
    fake = FakeNotebooks(tmp_path / "run")
    ctx = {**_ctx(tmp_path, fake), "ate": "02_fumaca"}
    assert C.campaign(ctx) == 0
    assert fake.order() == FULL[:2]
    # a próxima execução, sem --ate, segue do piloto
    fake.calls.clear()
    assert C.campaign({**ctx, "ate": None}) == 0
    assert fake.order() == FULL[2:]


def test_portao_reprovado_pula_b_e_c_mas_roda_o_fp(tmp_path):
    fake = FakeNotebooks(tmp_path / "run", gate=False)
    C.campaign(_ctx(tmp_path, fake))
    assert "04_B_C.ipynb:" not in fake.order()
    assert fake.order().count("06_brasil_Fp.ipynb:") == 1


def test_extracao_falhando_pula_o_fp_e_segue_com_b_e_c(tmp_path):
    fake = FakeNotebooks(tmp_path / "run", fail=("05_extracao_brasil.ipynb",))
    assert C.campaign(_ctx(tmp_path, fake)) == 1
    assert "06_brasil_Fp.ipynb:" not in fake.order()
    assert "04_B_C.ipynb:" in fake.order()


def test_decisoes_do_piloto_chegam_aos_notebooks(tmp_path):
    fake = FakeNotebooks(tmp_path / "run", pilot=(80.0, 82.0, 78.5))
    assert C.campaign(_ctx(tmp_path, fake)) == 0
    seeds = next(p for nb, p in fake.calls if p.get("MODO") == "sementes")
    fp = next(p for nb, p in fake.calls if nb == "06_brasil_Fp.ipynb")
    assert seeds["BUDGETS"] == "20 50"
    assert fp["FP_REFERENCE"] == "F2x"


def test_sementes_extras_rodam_so_no_menor_l(tmp_path):
    fake = FakeNotebooks(tmp_path / "run", a50=(58, 60, 62, 64, 66))
    assert C.campaign(_ctx(tmp_path, fake)) == 0
    extra = [p for nb, p in fake.calls if p.get("SEEDS_L50_EXTRA")]
    assert len(extra) == 1 and extra[0]["SEEDS_L50_EXTRA"] == "6 7 8"
    cp = json.loads((fake.run_dir / "campanha.json").read_text())["params"]
    assert cp["seeds_l50_extra"] == "6 7 8"


def test_retomada_pula_o_que_terminou_e_preserva_o_campanha_json(tmp_path):
    fake = FakeNotebooks(tmp_path / "run", a50=(58, 60, 62, 64, 66))
    ctx = _ctx(tmp_path, fake)
    C.campaign(ctx)
    before = (fake.run_dir / "campanha.json").read_text()
    fake.calls.clear()
    assert C.campaign({**ctx, "state": C.State(tmp_path / "estado.json")}) == 0
    assert fake.calls == []
    assert (fake.run_dir / "campanha.json").read_text() == before


def test_retomada_refaz_a_etapa_que_caiu_no_meio(tmp_path):
    fake = FakeNotebooks(tmp_path / "run")
    ctx = _ctx(tmp_path, fake)
    C.campaign(ctx)
    state = C.State(tmp_path / "estado.json")
    state.mark("04_b_c", "rodando")
    fake.calls.clear()
    C.campaign({**ctx, "state": state})
    assert fake.order() == ["04_B_C.ipynb:", "06_brasil_Fp.ipynb:"]


def test_papermill_recebe_cada_parametro(tmp_path):
    cmd = C.papermill_cmd(Path("/r"), "02_piloto_A_F.ipynb", tmp_path / "o.ipynb",
                          {"MODO": "fumaça", "SEEDS_L50_EXTRA": ""})
    assert cmd[cmd.index("-m") + 1] == "papermill"
    assert cmd[cmd.index("--cwd") + 1] == "/r"
    i = cmd.index("MODO")
    assert cmd[i - 1] == "-r" and cmd[i + 1] == "fumaça"
    j = cmd.index("SEEDS_L50_EXTRA")
    assert cmd[j + 1] == ""


def test_papermill_repassa_a_saida_das_celulas(tmp_path):
    cmd = C.papermill_cmd(Path("/r"), "01_moda_dfull.ipynb", tmp_path / "o.ipynb", {})
    assert "--log-output" in cmd


def test_notebooks_rodam_sem_o_backend_inline_do_colab(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    monkeypatch.setenv("OUTRA", "fica")
    env = C.runner_env()
    assert env["MPLBACKEND"] == "Agg"
    assert env["OUTRA"] == "fica"


def test_semente_unica_chega_ao_notebook_como_texto(tmp_path):
    cmd = C.papermill_cmd(Path("/r"), "02_piloto_A_F.ipynb", tmp_path / "o.ipynb",
                          {"SEEDS": "1", "SESSAO": "2", "ITERS": 7500, "PODAR": False})
    p = papermill_params(cmd)
    assert p == {"SEEDS": "1", "SESSAO": "2", "ITERS": 7500, "PODAR": False}
