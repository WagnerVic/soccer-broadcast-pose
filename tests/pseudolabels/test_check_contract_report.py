"""O contrato do MMPose: comparação numérica vira aviso, não falha, e vai para o relatório."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def contract(monkeypatch):
    mmpose = types.ModuleType("mmpose")
    utils = types.ModuleType("mmpose.utils")
    utils.register_all_modules = lambda: None
    mmpose.utils = utils
    for name, m in (("mmpose", mmpose), ("mmpose.utils", utils)):
        monkeypatch.setitem(sys.modules, name, m)
    spec = importlib.util.spec_from_file_location(
        "check_mmpose_contract", ROOT / "scripts/pseudolabels/check_mmpose_contract.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # o write_report pergunta a placa ao torch; aqui ela é uma A100 falsa
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True,
                                       get_device_name=lambda i: "NVIDIA A100-SXM4-40GB")
    monkeypatch.setitem(sys.modules, "torch", torch)
    mod.RESULTS.clear()
    return mod


def test_comparacao_dentro_da_tolerancia_e_ok(contract):
    a = np.array([[10.0, 20.0]])
    contract.compare("x", a + 5e-4, a)
    assert contract.RESULTS[-1][1] == "OK"


def test_comparacao_fora_da_tolerancia_avisa_e_nao_falha(contract):
    a = np.array([[10.0, 20.0]])
    contract.compare("x", a + 0.2, a)  # o arredondamento do TF32 move décimos de pixel
    name, status, detail = contract.RESULTS[-1]
    assert status == "AVISO" and "2.00e-01" in detail
    assert contract.exit_code() == 0


def test_verificacao_de_sim_ou_nao_continua_falhando(contract):
    contract.compare("x", np.ones(2) + 1, np.ones(2))
    contract.check("peso = máscara", False)
    assert contract.exit_code() == 1


def test_relatorio_guarda_placa_e_avisos(contract, tmp_path):
    contract.check("versões", True, "mmpose 1.3.2")
    contract.compare("predict_many = predict", np.ones(3) + 0.3, np.ones(3))
    path = contract.write_report(tmp_path / "contrato")
    rec = json.loads(path.read_text())
    assert rec["gpu"] == "NVIDIA A100-SXM4-40GB"
    assert "A100" in path.name
    assert [v["status"] for v in rec["verificacoes"]] == ["OK", "AVISO"]
