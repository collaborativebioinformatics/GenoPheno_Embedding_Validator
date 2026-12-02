"""
run_pipeline.py: steps 1-6 chained into one output folder, one log file per step.
Run:  python -m pytest part1_haplograph/tests -q
"""
import pytest

from conftest import script

pipeline = script("run_pipeline")
STEPS = ("1", "2", "3", "4a", "4b", "5", "6")


def test_test_run_writes_every_step_log_and_the_report(tmp_path, capsys):
    out = tmp_path / "run"
    pipeline.main(["--test", "--out", str(out)])
    for s in STEPS:
        assert (out / "logs" / f"log-step{s}").stat().st_size > 0, s
    report = (out / "chr21_chr22" / "validation_small_next_gnn" / "report.md").read_text()
    for task in ("test_set_performance", "gwas_enrichment", "model_gwas", "junction_strength", "phenotype_prediction"):
        assert f"## {task}" in report, task
    tasks = "\n".join(x for x in (out / "validation_tasks.txt").read_text().splitlines() if not x.startswith("#"))
    assert tasks.count("clump=500") == 2 and tasks.count("genetic_map=") == 1
    pipeline.main(["--test", "--out", str(out), "--steps", "4a,6"])          # existing models are not retrained
    assert (out / "logs" / "log-step4a").read_text().startswith("skipped:")
    assert "small_next_gnn.pt is up to date, skipped" in capsys.readouterr().out
    (out / "chr21_chr22" / "node_emb_gnn.npy").rename(out / "emb.npy")     # a missing input is not "up to date"
    with pytest.raises(SystemExit):
        pipeline.main(["--test", "--out", str(out), "--steps", "4a"])
    assert "up to date" not in capsys.readouterr().out
    with pytest.raises(SystemExit):                                          # and real data never goes there
        pipeline.main(["--out", str(out), "--steps", "6"])


def test_a_failing_step_stops_the_run_and_points_to_its_log(tmp_path, capsys):
    with pytest.raises(SystemExit):
        pipeline.main(["--out", str(tmp_path), "--steps", "4a", "--backbone", "small"])
    err = capsys.readouterr().err
    assert "step 4a failed" in err and str(tmp_path / "logs" / "log-step4a") in err and "2_build_graph.py" in err


@pytest.mark.parametrize("steps", ["1,2,3,4a,4b,5,6", "5,6"])
def test_test_data_never_goes_into_a_real_data_folder(tmp_path, steps):
    (tmp_path / "raw").mkdir()
    with pytest.raises(SystemExit):
        pipeline.main(["--test", "--out", str(tmp_path), "--steps", steps])
    assert list((tmp_path / "raw").iterdir()) == [] and not (tmp_path / "gwas").exists()


def test_step1_does_not_download_the_edge_file(tmp_path, monkeypatch):
    """Steps 2-6 of run_pipeline.py use --lift haplotype, which never reads edges.csv.gz (1.6 GB for chr6):
    step 1 must be called with --edges none."""
    calls = []
    monkeypatch.setattr(pipeline.Runner, "step", lambda self, name, what, cmds: calls.extend(cmds))
    pipeline.main(["--out", str(tmp_path / "out"), "--chroms", "chr21", "--steps", "1"])
    (cmd,) = [list(map(str, c)) for c in calls]
    assert cmd[1].endswith("1_download_haplograph.py") and "--haplotypes" in cmd
    assert cmd[cmd.index("--edges") + 1] == "none"
