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
                     "04_B_C.ipynb", "05_brasil_Fp.ipynb"]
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
    assert "BRANCH" in names


@pytest.mark.parametrize("name", NAMES)
def test_segunda_celula_prepara_o_ambiente(name):
    src = "".join(_code_cells(name)[1]["source"])
    assert "scripts/colab/prepare.sh" in src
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


@pytest.mark.parametrize("name", NAMES)
def test_rodadas_sempre_retomaveis(name):
    for cell in _code_cells(name):
        src = "".join(cell["source"])
        if "ARGS = f\"--run-name" in src:
            assert "--resume" in src and "--budgets {BUDGETS}" in src and "--iters {ITERS}" in src


def test_notebooks_pedem_a100():
    for name in NAMES:
        assert _nb(name)["metadata"]["colab"]["gpuType"] == "A100"
