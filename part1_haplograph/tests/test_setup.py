"""
setup.py: the Evo 2 install plan (dry run, Linux GPU simulated) and readable failures.
Run:  python -m pytest part1_haplograph/tests -q
"""
import pytest

from conftest import script

setup = script("setup")


def test_evo2_dry_run_plans_every_install_step_without_compiling(monkeypatch, capsys, tmp_path):
    fake_linux_gpu(monkeypatch)
    setup.main(["--evo2", "--dry-run", "--venv", str(tmp_path / "env"), "--evo2-src", str(tmp_path / "src"),
                "--evo2-ref", "v0.5.0", "--log-dir", str(tmp_path / "logs")])
    out = capsys.readouterr().out
    for expected in ("-m venv", "https://download.pytorch.org/whl/cu128", "git clone", "checkout --quiet --detach v0.5.0",
                     "requirements.txt", "4a_finetune_evo2_embeddings.py --smoke"):
        assert expected in out, expected
    for gone in ("flash-attn", "cuda-toolkit", "nvcc", "test_evo2_generation"):
        assert gone not in out, gone
    log = (tmp_path / "logs" / "log-setup").read_text()
    assert "compute capability 12.0" in log and "--smoke" in log


def test_failing_command_shows_its_output_and_a_hint(capsys):
    args = setup.argparse.Namespace(dry_run=False, verbose=False)
    with pytest.raises(setup.SetupError) as e:
        setup.run([setup.sys.executable, "-c", "print('boom'); raise SystemExit(3)"], "a failing step", args,
                  hint="try X")
    msg = str(e.value)
    assert "a failing step failed (exit code 3)" in msg and "boom" in msg and "hint: try X" in msg


def test_evo2_refuses_non_linux_with_a_hint(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(setup.platform, "system", lambda: "Darwin")
    with pytest.raises(SystemExit):
        setup.main(["--evo2", "--dry-run", "--log-dir", str(tmp_path)])
    err = capsys.readouterr().err
    assert "--backbone small" in err and "log-setup" in err
    assert "--backbone small" in (tmp_path / "log-setup").read_text()


def fake_linux_gpu(monkeypatch, cap="12.0", cuda="12.8"):
    """Simulate a Linux machine whose nvidia-smi reports `cap` and a driver for CUDA `cuda`."""
    monkeypatch.setattr(setup.platform, "system", lambda: "Linux")
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/usr/bin/" + name)
    real = setup.run

    def run(cmd, what, args, hint="", env=None, probe=False):
        if probe and cmd[0] == "nvidia-smi":
            return cap + "\n" if "--query-gpu=compute_cap" in cmd else f"| CUDA Version: {cuda} |"
        return real(cmd, what, args, hint, env, probe)
    monkeypatch.setattr(setup, "run", run)


@pytest.mark.parametrize("cap,cuda,message", [("12.0", "12.4", "CUDA 12.4"), ("[N/A]", "12.8", "compute capability"),
                                              ("7.5", "12.8", "bf16")])
def test_unsuitable_gpu_or_driver_is_a_clear_error(monkeypatch, capsys, tmp_path, cap, cuda, message):
    fake_linux_gpu(monkeypatch, cap=cap, cuda=cuda)
    with pytest.raises(SystemExit):
        setup.main(["--evo2", "--dry-run", "--log-dir", str(tmp_path)])
    assert message in capsys.readouterr().err


def test_verify_catches_an_import_that_crashes_python(tmp_path, monkeypatch):
    (tmp_path / "crashing_mod.py").write_text("import os\nos.abort()\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    args = setup.argparse.Namespace(dry_run=False, verbose=False)
    with pytest.raises(setup.SetupError, match="cannot be imported"):
        setup.verify(setup.sys.executable, ["json", "crashing_mod"], args)


def test_environment_variables_set_the_defaults(monkeypatch, capsys, tmp_path):
    fake_linux_gpu(monkeypatch, cap="8.9")
    monkeypatch.setenv("EVO2_REF", "v9.9")
    monkeypatch.setenv("SKIP_EVO2_TEST", "1")
    setup.main(["--evo2", "--dry-run", "--venv", str(tmp_path / "e"), "--evo2-src", str(tmp_path / "s"),
                "--log-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "v9.9" in out and "check on the GPU: skipped" in out


def test_cpu_dry_run_plans_a_venv_and_the_requirements(capsys, tmp_path):
    setup.main(["--dry-run", "--venv", str(tmp_path / "env"), "--log-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "-m venv" in out and "requirements.txt" in out


def test_verify_imports_evo2_without_flash_attn(tmp_path, monkeypatch):
    """vortex (vtx 1.1) runs `import flash_attn_2_cuda` when evo2 is imported: setup's import check must
    import evo2 the way load_evo2() does, so a missing flash-attn is not reported as a broken install."""
    (tmp_path / "flash_attn.py").write_text("raise ImportError('flash-attn is not installed')\n")
    (tmp_path / "vortex_like.py").write_text("import flash_attn_2_cuda\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    args = setup.argparse.Namespace(dry_run=False, verbose=False)
    with pytest.raises(setup.SetupError):
        setup.verify(setup.sys.executable, ["vortex_like"], args)
    setup.verify(setup.sys.executable, ["vortex_like"], args, prelude=setup.EVO2_PRELUDE)


def test_verify_does_not_blame_working_packages_for_a_failing_prelude(tmp_path, monkeypatch, capsys):
    """If evo2_model cannot be imported in the venv (here: a broken pandas), setup's import check must not
    report numpy, torch, ... as 'FAILED (the import crashed Python)': only what actually failed."""
    (tmp_path / "pandas.py").write_text("raise ImportError('pandas is broken (simulated)')\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    args = setup.argparse.Namespace(dry_run=False, verbose=False)
    try:
        setup.verify(setup.sys.executable, ["json"], args, prelude=setup.EVO2_PRELUDE)
    except setup.SetupError:
        pass                                                         # reporting the prelude itself is fine
    assert "json FAILED" not in capsys.readouterr().out


def test_docs_agree_on_the_python_versions():
    """README said the CPU core needs Python 3.11 or 3.12, while DOCUMENTATION ran it on Python 3.9 and
    requirements.txt / setup.py ask for no version: the CPU core runs on Python >= 3.9, Evo 2 needs 3.11 / 3.12."""
    from conftest import PART1
    readme = (PART1.parent / "README.md").read_text()
    cpu = next(ln for ln in readme.splitlines() if ln.startswith("- CPU core"))
    evo2 = next(ln for ln in readme.splitlines() if ln.startswith("- Evo 2"))
    assert "3.9" in cpu and "3.11" not in cpu and "NVIDIA" not in cpu
    assert "3.11 or 3.12" in evo2
    assert "CPU core of 10.1 also runs on Python ≥ 3.9" in (PART1.parent / "DOCUMENTATION.md").read_text()
