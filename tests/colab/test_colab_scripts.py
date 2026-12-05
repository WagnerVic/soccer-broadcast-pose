from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parents[2]
SCRIPTS = ROOT / "scripts/colab"
SEED_DIRS = ["seed_726553664"] + [f"seed_{s}" for s in range(1, 10)]


@pytest.mark.parametrize("script", ["setup_env.sh", "prepare.sh", "pack_inputs.sh",
                                    "checkout_ref.sh"])
def test_sintaxe_bash(script):
    subprocess.run(["bash", "-n", str(SCRIPTS / script)], check=True)


def _fake_repo(root: Path) -> Path:
    for split, clips in (("train", ["00001", "00002"]), ("test", ["00001"])):
        for c in clips:
            d = root / "data" / split / c / "img"
            d.mkdir(parents=True)
            (d / "001.jpg").write_bytes(b"jpg")
            (d.parent / "info.ini").write_text("[x]")
    (root / "data" / "train" / ".DS_Store").write_text("lixo")
    (root / "data/raw/videos").mkdir(parents=True)
    (root / "data/raw/videos/brasil_selecao.mp4").write_bytes(b"mp4")
    (root / "yolo26x.pt").write_bytes(b"pt")
    ck = root / "results/checkpoints"
    rep = ck / "replica_run1/cenario_D"
    rep.mkdir(parents=True)
    (rep / "best_PCK.pth").write_bytes(b"replica")
    for s in range(1, 10):
        d = ck / f"seeds_1-9/seed_{s}/cenario_D"
        d.mkdir(parents=True)
        (d / "best_PCK.pth").write_bytes(f"seed{s}".encode())
    return root


def _pack(repo: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(SCRIPTS / "pack_inputs.sh"), str(out)], cwd=repo,
                          capture_output=True, text=True)


@pytest.mark.skipif(not shutil.which("zip"), reason="sem zip")
def test_pack_inputs_monta_a_pasta_do_drive(tmp_path):
    repo, out = _fake_repo(tmp_path / "repo"), tmp_path / "out"
    r = _pack(repo, out)
    assert r.returncode == 0, r.stdout + r.stderr
    names = set(zipfile.ZipFile(out / "data_3dsp.zip").namelist())
    assert "3dsp/train/00002/img/001.jpg" in names
    assert "3dsp/test/00001/info.ini" in names
    assert not any(n.endswith(".DS_Store") for n in names)
    assert sorted(p.parents[1].name for p in out.glob("dfull/*/cenario_D/best_PCK.pth")) \
        == sorted(SEED_DIRS)
    assert (out / "dfull/seed_726553664/cenario_D/best_PCK.pth").read_bytes() == b"replica"
    assert (out / "dfull/seed_4/cenario_D/best_PCK.pth").read_bytes() == b"seed4"
    assert (out / "yolo26x.pt").exists() and (out / "brasil_selecao.mp4").exists()
    assert "clipes no zip: 3" in r.stdout


@pytest.mark.skipif(not shutil.which("zip"), reason="sem zip")
def test_pack_inputs_recusa_d_full_faltando(tmp_path):
    repo = _fake_repo(tmp_path / "repo")
    (repo / "results/checkpoints/seeds_1-9/seed_9/cenario_D/best_PCK.pth").unlink()
    assert _pack(repo, tmp_path / "out").returncode != 0


def test_pack_inputs_recusa_fora_da_raiz(tmp_path):
    r = _pack(tmp_path, tmp_path / "out")
    assert r.returncode == 2 and "falta data/train" in r.stdout


@pytest.mark.skipif(Path("/content/drive/MyDrive").exists(), reason="rodando no Colab")
def test_prepare_exige_o_drive_montado(tmp_path):
    r = subprocess.run(["bash", str(SCRIPTS / "prepare.sh")], cwd=tmp_path,
                       capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 2 and "monte o Drive" in r.stdout


# ── checkout_ref.sh ──────────────────────────────────────────────────────────────────────────


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def _commit(repo: Path, msg: str) -> str:
    (repo / "f.txt").write_text(msg)
    _git(repo, "add", "f.txt")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def origin(tmp_path):
    """Remoto com: antes → base → campanha (tag ``camp``, branch ``main``); tag ``velha`` antes."""
    src = tmp_path / "src"
    src.mkdir()
    _git(src, "init", "-q", "-b", "main")
    old = _commit(src, "antes da base")
    base = _commit(src, "base")
    camp = _commit(src, "campanha")
    _git(src, "tag", "camp", camp)
    _git(src, "tag", "velha", old)
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(src), str(clone))
    return SimpleNamespace(src=src, clone=clone, base=base, camp=camp, old=old)


def _checkout(o, ref: str) -> subprocess.CompletedProcess:
    env = {"PATH": os.environ["PATH"], "BASE_COMMIT": o.base, "HOME": str(o.clone.parent)}
    return subprocess.run(["bash", str(SCRIPTS / "checkout_ref.sh"), ref], cwd=o.clone,
                          capture_output=True, text=True, env=env)


def test_checkout_destaca_no_commit_da_tag(origin):
    r = _checkout(origin, "camp")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _git(origin.clone, "rev-parse", "HEAD") == origin.camp
    assert _git(origin.clone, "branch", "--show-current") == ""  # destacado: não segue a branch
    assert "tag camp" in r.stdout and "AVISO" not in r.stdout


def test_checkout_ve_tag_movida_no_remoto(origin):
    assert _checkout(origin, "camp").returncode == 0
    novo = _commit(origin.src, "depois")
    _git(origin.src, "tag", "-f", "camp", novo)
    assert _checkout(origin, "camp").returncode == 0
    assert _git(origin.clone, "rev-parse", "HEAD") == novo


def test_checkout_aceita_branch_com_aviso(origin):
    r = _checkout(origin, "main")
    assert r.returncode == 0 and "AVISO" in r.stdout
    assert _git(origin.clone, "rev-parse", "HEAD") == origin.camp


def test_checkout_recusa_ref_sem_a_base(origin):
    r = _checkout(origin, "velha")
    assert r.returncode == 2 and "não contém" in r.stdout


def test_checkout_recusa_ref_inexistente(origin):
    r = _checkout(origin, "nada")
    assert r.returncode == 2 and "não é tag nem branch" in r.stdout
