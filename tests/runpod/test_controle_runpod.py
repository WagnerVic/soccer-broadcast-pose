"""O controle de uma semente do RunPod e o Fp com os recortes de fora, com um papermill falso
que imita o que cada notebook grava."""

from __future__ import annotations

import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("controle_runpod", "scripts/runpod/controle_runpod.py")
FP = _load("fp_externo", "scripts/runpod/fp_externo.py")


def _sel(path: Path, pp: float) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "selection.json").write_text(json.dumps(
        {"phases": [{"pck_selection": pp / 100}], "final_phase": 1}))


class Fake:
    """Papermill e comandos falsos. ``pilot`` = (F, F2x, A no L150); ``fail`` = chaves."""

    def __init__(self, run_dir: Path, pilot=(80.0, 80.0, 70.0), gate=True, fail=()):
        self.run_dir, self.pilot, self.gate, self.fail = run_dir, pilot, gate, fail
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, cmd: list[str]) -> int:
        if "papermill" in cmd:
            nb = Path(cmd[cmd.index("-m") + 2]).name
            params = {cmd[i + 1]: cmd[i + 2] for i, c in enumerate(cmd) if c == "-p"}
            key = f"{nb}:{params.get('MODO', '')}"
        else:
            params = {"so_comparacao": "--so-comparacao" in cmd,
                      "fp_reference": cmd[cmd.index("--fp-reference") + 1]}
            key = "fp_externo"
        self.calls.append((key, params))
        if key in self.fail:
            return 1
        if key in ("02_piloto_A_F.ipynb:piloto", "02_piloto_A_F.ipynb:sementes"):
            cp = {"run": params["RUN"], "seeds": params["SEEDS"], "budgets": params["BUDGETS"],
                  "iters": int(params["ITERS"]), "seeds_l50_extra": params["SEEDS_L50_EXTRA"]}
            path = self.run_dir / "campanha.json"
            if path.exists() and json.loads(path.read_text())["params"] != cp:
                return 1  # o campaign() do nb.py para na divergência
            self.run_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"params": cp}))
            if params["MODO"] == "piloto":
                f, f2x, a150 = self.pilot
                s1 = self.run_dir / "seed_1"
                _sel(s1 / "F", f), _sel(s1 / "F2x", f2x), _sel(s1 / "L150" / "A", a150)
        if key == "03_pool_portao.ipynb:":
            d = self.run_dir / "analise_pseudo"
            d.mkdir(parents=True, exist_ok=True)
            (d / "analysis.json").write_text(json.dumps({"gate": {"passes": self.gate}}))
        return 0

    def order(self) -> list[str]:
        return [k for k, _ in self.calls]

    def params(self, key: str) -> dict:
        return next(p for k, p in self.calls if k == key)


def _ctx(tmp_path: Path, fake: Fake) -> dict:
    exec_dir = tmp_path / "executados"
    exec_dir.mkdir(exist_ok=True)
    return {"repo": tmp_path / "repo", "ref": "tag-x", "exec_dir": exec_dir, "runner": fake,
            "drive_root": tmp_path, "run_dir": fake.run_dir,
            "state": R.C.State(tmp_path / R.STATE_FILE)}


FULL = ["01_moda_dfull.ipynb:", "02_piloto_A_F.ipynb:fumaça", "02_piloto_A_F.ipynb:piloto",
        "02_piloto_A_F.ipynb:sementes", "03_pool_portao.ipynb:", "05_extracao_brasil.ipynb:",
        "fp_externo", "04_B_C.ipynb:", "fp_externo"]


def test_campanha_de_uma_semente_na_ordem(tmp_path):
    fake = Fake(tmp_path / "run")
    assert R.campaign(_ctx(tmp_path, fake)) == 0
    assert fake.order() == FULL
    assert [p["so_comparacao"] for k, p in fake.calls if k == "fp_externo"] == [False, True]


def test_toda_etapa_de_treino_usa_so_a_semente_1_e_a_rodada_propria(tmp_path):
    fake = Fake(tmp_path / "run")
    R.campaign(_ctx(tmp_path, fake))
    for key in ("02_piloto_A_F.ipynb:piloto", "02_piloto_A_F.ipynb:sementes"):
        assert fake.params(key)["SEEDS"] == "1"
        assert fake.params(key)["SEEDS_L50_EXTRA"] == ""
    # SESSAO=1 pula o DP entre sementes do notebook 02, que quebra com uma semente só
    assert fake.params("02_piloto_A_F.ipynb:sementes")["SESSAO"] == "1"
    assert fake.params("03_pool_portao.ipynb:")["SESSAO"] == ""
    runs = {p["RUN"] for k, p in fake.calls if "RUN" in p}
    assert runs == {R.RUN} and R.RUN != R.C.RUN


def test_sem_sementes_extras(tmp_path):
    fake = Fake(tmp_path / "run")
    ctx = _ctx(tmp_path, fake)
    R.campaign(ctx)
    assert ctx["state"].data["decisoes"]["sementes_extra"]["seeds_l50_extra"] == ""
    assert all(p.get("SEEDS_L50_EXTRA", "") == "" for _, p in fake.calls)


def test_orcamentos_trocados_pelo_piloto_chegam_as_sementes(tmp_path):
    fake = Fake(tmp_path / "run", pilot=(80.0, 82.0, 78.5))
    assert R.campaign(_ctx(tmp_path, fake)) == 0
    assert fake.params("02_piloto_A_F.ipynb:sementes")["BUDGETS"] == "20 50"
    assert fake.params("fp_externo")["fp_reference"] == "F2x"
    cp = json.loads((fake.run_dir / "campanha.json").read_text())["params"]
    assert cp["budgets"] == "20 50" and cp["run"] == R.RUN


def test_portao_reprovado_pula_b_e_c_mas_roda_o_fp(tmp_path):
    fake = Fake(tmp_path / "run", gate=False)
    R.campaign(_ctx(tmp_path, fake))
    assert "04_B_C.ipynb:" not in fake.order()
    assert fake.order().count("fp_externo") == 1


def test_fp_falhando_nao_faz_a_comparacao_final(tmp_path):
    fake = Fake(tmp_path / "run", fail=("fp_externo",))
    assert R.campaign(_ctx(tmp_path, fake)) == 1
    assert "04_B_C.ipynb:" in fake.order()
    assert fake.order().count("fp_externo") == 2  # tentativa e repetição, sem a comparação


def test_herda_a_etapa_01_do_colab(tmp_path):
    (tmp_path / "controle_estado.json").write_text(json.dumps(
        {"etapas": {"01_ambiente_e_moda": {"status": "ok"}}, "decisoes": {}, "notas": []}))
    state = R.C.State(tmp_path / R.STATE_FILE)
    R.inherit_stage(state, tmp_path / "controle_estado.json", "01_ambiente_e_moda")
    fake = Fake(tmp_path / "run")
    assert R.campaign({**_ctx(tmp_path, fake), "state": state}) == 0
    assert fake.order() == FULL[1:]


def test_nao_herda_etapa_que_falhou_no_colab(tmp_path):
    (tmp_path / "controle_estado.json").write_text(json.dumps(
        {"etapas": {"01_ambiente_e_moda": {"status": "falhou"}}, "decisoes": {}, "notas": []}))
    state = R.C.State(tmp_path / R.STATE_FILE)
    R.inherit_stage(state, tmp_path / "controle_estado.json", "01_ambiente_e_moda")
    assert "01_ambiente_e_moda" not in state.data["etapas"]


def test_retomada_pula_o_que_terminou(tmp_path):
    fake = Fake(tmp_path / "run")
    ctx = _ctx(tmp_path, fake)
    R.campaign(ctx)
    fake.calls.clear()
    assert R.campaign({**ctx, "state": R.C.State(tmp_path / R.STATE_FILE)}) == 0
    assert fake.calls == []


def test_ate_para_depois_do_piloto(tmp_path):
    fake = Fake(tmp_path / "run")
    assert R.campaign({**_ctx(tmp_path, fake), "ate": "02_piloto"}) == 0
    assert fake.order() == FULL[:3]


# ── fp_externo ───────────────────────────────────────────────────────────────────────────────


def _tar(path: Path, name: str, with_marker: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as t:
        files = {f"{name}/f000001/img/000.jpg": b"jpg"}
        if with_marker:
            files[f"{name}/extraction.json"] = b"{}"
        for arc, data in files.items():
            info = tarfile.TarInfo(arc)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return path


def test_untar_abre_uma_vez(tmp_path):
    tar = _tar(tmp_path / "tars" / "ucl_a_b.tar", "ucl_a_b")
    dst = FP.untar_once(tar, tmp_path / "out")
    assert dst == tmp_path / "out" / "ucl_a_b"
    assert (dst / "f000001" / "img" / "000.jpg").read_bytes() == b"jpg"
    (dst / "marca").write_text("x")
    FP.untar_once(tar, tmp_path / "out")
    assert (dst / "marca").exists()  # não reabriu por cima


def test_untar_recusa_tar_sem_extraction_json(tmp_path):
    tar = _tar(tmp_path / "ucl_x.tar", "ucl_x", with_marker=False)
    with pytest.raises(RuntimeError, match="extraction.json"):
        FP.untar_once(tar, tmp_path / "out")
    assert not (tmp_path / "out" / "ucl_x").exists()


def test_fontes_externas_com_prefixos_unicos_e_ordem_fixa(tmp_path):
    ucl = [tmp_path / "ucl_psg_bayern", tmp_path / "ucl_barcelona_feyenoord"]
    specs = FP.external_specs(Path("/c/br"), ucl, "data/3dsp/test")
    assert specs == ["brazil=/c/br",
                     f"ucl-barcelona-feyenoord={tmp_path / 'ucl_barcelona_feyenoord'}",
                     f"ucl-psg-bayern={tmp_path / 'ucl_psg_bayern'}",
                     "3dsp-test=data/3dsp/test"]
