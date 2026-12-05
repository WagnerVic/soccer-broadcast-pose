from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("build_notebooks_under_test",
                                                  ROOT / "scripts/colab/build_notebooks.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


build = _load()
NAMES = sorted(build.NOTEBOOKS)


def _nb(name: str) -> dict:
    return json.loads((ROOT / "notebooks/colab" / name).read_text(encoding="utf-8"))


def _code_cells(name: str) -> list[dict]:
    return [c for c in _nb(name)["cells"] if c["cell_type"] == "code"]


def test_ha_um_notebook_por_etapa():
    assert NAMES == ["01_moda_dfull.ipynb", "02_piloto_A_F.ipynb", "03_pool_portao.ipynb",
                     "04_B_C.ipynb", "05_extracao_brasil.ipynb", "06_brasil_Fp.ipynb"]
    assert sorted(p.name for p in (ROOT / "notebooks/colab").glob("*.ipynb")) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_notebook_no_repositorio_e_o_que_o_gerador_produz(name):
    on_disk = (ROOT / "notebooks/colab" / name).read_text(encoding="utf-8")
    assert on_disk == build.render(build.NOTEBOOKS[name]), \
        "rode python scripts/colab/build_notebooks.py"


@pytest.mark.parametrize("name", NAMES)
def test_primeira_celula_de_codigo_e_a_de_parametros(name):
    cells = _code_cells(name)
    assert cells[0]["metadata"].get("tags") == ["parameters"]
    assert all("parameters" not in c["metadata"].get("tags", []) for c in cells[1:])
    params = ast.parse("".join(cells[0]["source"]))
    names = {t.id for node in params.body if isinstance(node, ast.Assign) for t in node.targets}
    assert "REF" in names and "BRANCH" not in names


@pytest.mark.parametrize("name", NAMES)
def test_segunda_celula_prepara_o_ambiente(name):
    src = "".join(_code_cells(name)[1]["source"])
    assert "scripts/colab/prepare.sh" in src and "scripts/colab/checkout_ref.sh" in src
    assert src.index("checkout_ref.sh") < src.index("prepare.sh")  # o código certo antes
    assert "drive.mount" in src


@pytest.mark.parametrize("name", NAMES)
def test_celulas_sao_python_valido_sem_magicas(name):
    for cell in _code_cells(name):
        src = "".join(cell["source"])
        ast.parse(src)  # um "!" ou "%" no começo de linha não passa
        assert not re.search(r"^\s*[!%]", src, re.M)


@pytest.mark.parametrize("name", NAMES)
def test_celulas_nao_definem_logica(name):
    for cell in _code_cells(name):
        tree = ast.parse("".join(cell["source"]))
        defs = [n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef | ast.ClassDef | ast.Lambda)]
        assert not defs, "lógica vai para scripts/, o notebook só chama"


@pytest.mark.parametrize("name", NAMES)
def test_scripts_citados_existem(name):
    text = json.dumps(_nb(name))
    paths = set(re.findall(r"(?:scripts|configs|docs)/[\w./-]+\.(?:py|sh|json|csv)", text))
    assert paths
    missing = sorted(p for p in paths if not (ROOT / p).exists())
    assert not missing


def test_notebooks_pedem_a100():
    for name in NAMES:
        assert _nb(name)["metadata"]["colab"]["gpuType"] == "A100"


TRAINING = ["02_piloto_A_F.ipynb", "03_pool_portao.ipynb", "04_B_C.ipynb", "06_brasil_Fp.ipynb"]


def _src(name: str) -> list[str]:
    return ["".join(c["source"]) for c in _code_cells(name)]


@pytest.mark.parametrize("name", TRAINING)
def test_previa_antes_de_treinar(name):
    cells = _src(name)
    preview = next(i for i, c in enumerate(cells) if "--dry-run" in c)
    train = next(i for i, c in enumerate(cells) if 'sh(f"{RUN_ARMS} {args}")' in c)
    assert preview < train
    assert sum("{RUN_ARMS}" in c for c in cells) == 2  # nenhuma chamada fora das duas


@pytest.mark.parametrize("name", TRAINING)
def test_etapas_exigem_o_ambiente_conferido(name):
    cells = _src(name)
    env = next(i for i, c in enumerate(cells) if "require_environment_ok" in c)
    assert env < next(i for i, c in enumerate(cells) if "--dry-run" in c)


def test_chamadas_literais_sempre_retomaveis():
    seen = 0
    for name in NAMES:
        for cell in _src(name):
            tree = ast.parse(cell)
            inner = {id(v) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr)
                     for v in n.values}
            for node in ast.walk(tree):
                if id(node) in inner or not isinstance(node, ast.Constant | ast.JoinedStr):
                    continue
                text = ast.unparse(node)
                if "--run-name" in text:
                    seen += 1
                    assert "--resume" in text, (name, text)
    assert seen == 2  # fumaça e piloto; o resto vem do run_arms_args


def test_extracao_nao_toca_na_rodada():
    text = "".join(_src("05_extracao_brasil.ipynb")[2:])  # depois do preparo comum
    assert "run_arms" not in text and "RUN" not in text.replace("RUN_ARMS", "")


@pytest.mark.parametrize("name", NAMES)
def test_ultima_celula_grava_o_drive(name):
    assert "drive.flush_and_unmount()" in _src(name)[-1]


def test_nenhuma_mencao_a_ferramenta():
    # Importar o nb.py cria o __pycache__ (a CI grava bytecode); criado aqui para não depender
    # do ambiente. O .gitignore o ignora.
    (ROOT / "scripts/colab/__pycache__").mkdir(exist_ok=True)
    scripts = [f for f in (ROOT / "scripts/colab").glob("*") if f.is_file()]
    assert {"nb.py", "build_notebooks.py", "checkout_ref.sh"} <= {f.name for f in scripts}
    files = [*(ROOT / "notebooks/colab").glob("*.ipynb"), *(ROOT / "docs/colab").glob("*.md"),
             *scripts]
    for f in files:
        text = f.read_text(encoding="utf-8")
        for word in ("Claude", "MCP", "agente", "assistente", " IA "):
            assert word not in text, (f.name, word)
    assert not (ROOT / ".mcp.json").exists()


# ── as células que montam as chamadas, executadas de verdade ─────────────────────────────────


def _cell_with(name: str, marker: str) -> str:
    return next(c for c in _src(name) if marker in c)


@pytest.fixture
def colab(tmp_path, monkeypatch):
    """Uma pasta como a do clone, com a Etapa 1 e a campanha já gravadas."""
    import nb

    monkeypatch.chdir(tmp_path)
    nb.mark_environment_ok(tmp_path / "runs/fm_dfull/ambiente_ok.json", [], "c0", "venv1")
    (tmp_path / "runs/fm_dfull/fm_dfull.json").write_text("{}")
    camp = {"run": "r", "seeds": "1 2 3 4 5", "budgets": "50 150", "iters": 7500,
            "seeds_l50_extra": "6 7 8"}
    nb.campaign(tmp_path / "runs/r", "colab-x", "c0", camp)
    return {"Path": Path, "REF": "colab-x", "COMMIT": "c0", "VENV": "venv1", "RUN": "r",
            "SESSAO": ""}


@pytest.fixture(autouse=True)
def _nb_importavel(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/colab"))


def test_fp_le_os_recortes_do_disco_e_deixa_as_sementes_extras(colab, tmp_path):
    crops = tmp_path / "runs/crops/brazil/f000000"
    crops.mkdir(parents=True)
    (crops / "000.jpg").write_bytes(b"jpg")
    (crops.parent / "extraction.json").write_text("{}")
    ns = dict(colab, FP_REFERENCE="F2x", CROPS_LOCAL=str(tmp_path / "crops_brazil"))
    exec(_cell_with("06_brasil_Fp.ipynb", "CALLS ="), ns)
    [call] = ns["CALLS"]
    assert "--arms Fp F2x --seeds 1 2 3 4 5 --budgets 50 150" in call
    assert call.endswith(f"--external brazil={tmp_path}/crops_brazil 3dsp-test=data/3dsp/test")
    assert (tmp_path / "crops_brazil/f000000/000.jpg").exists()


@pytest.mark.parametrize("name, arms", [("03_pool_portao.ipynb", "pool"),
                                        ("04_B_C.ipynb", "B C")])
def test_etapas_3_e_4_leem_a_campanha(colab, tmp_path, name, arms):
    (tmp_path / "runs/r/analise_pseudo").mkdir()
    (tmp_path / "runs/r/analise_pseudo/gate.md").write_text("passa")
    ns = dict(colab)
    exec(_cell_with(name, "CALLS ="), ns)
    assert ns["CALLS"] == [
        f"--run-name r --iters 7500 --resume --arms {arms} --seeds 1 2 3 4 5 --budgets 50 150",
        f"--run-name r --iters 7500 --resume --arms {arms} --seeds 6 7 8 --budgets 50"]


def test_etapa_4_para_sem_o_portao(colab):
    with pytest.raises(RuntimeError, match="gate.md"):
        exec(_cell_with("04_B_C.ipynb", "CALLS ="), dict(colab))


def test_etapas_param_com_codigo_de_outra_campanha(colab):
    with pytest.raises(RuntimeError, match="commit: c0 → c1"):
        exec(_cell_with("03_pool_portao.ipynb", "CALLS ="), dict(colab, COMMIT="c1"))


@pytest.mark.parametrize("modo", ["fumaça", "piloto", "sementes"])
def test_etapa_2_monta_as_chamadas_de_cada_modo(colab, modo):
    ns = dict(colab, SEEDS="1 2 3 4 5", BUDGETS="50 150", ITERS=7500, SEEDS_L50_EXTRA="6 7 8",
              MODO=modo)
    exec(_cell_with("02_piloto_A_F.ipynb", "CALLS ="), ns)
    calls = ns["CALLS"]
    if modo == "fumaça":
        assert calls == ["--run-name fumaca_r --arms A --seeds 1 --budgets 50 --iters 300 "
                         "--resume"]
    elif modo == "piloto":
        assert calls == ["--run-name r --iters 7500 --resume --arms A F F2x --seeds 1 "
                         "--budgets 50 150"]
    else:
        assert calls[1] == "--run-name r --iters 7500 --resume --arms A F --seeds 6 7 8 " \
                           "--budgets 50"


@pytest.mark.parametrize("modo", ["piloto", "sementes"])
def test_etapa_2_para_se_os_parametros_mudam(colab, modo):
    ns = dict(colab, SEEDS="1 2 3 4 5", BUDGETS="50 100", ITERS=7500, SEEDS_L50_EXTRA="6 7 8",
              MODO=modo)
    with pytest.raises(RuntimeError, match="budgets"):
        exec(_cell_with("02_piloto_A_F.ipynb", "CALLS ="), ns)
