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
    log4a = (out / "logs" / "log-step4a").read_text()
    pipeline.main(["--test", "--out", str(out), "--steps", "4a,6"])          # existing models are not retrained
    assert (out / "logs" / "log-step4a").read_text() == log4a
    assert "small_next_gnn.pt is up to date, skipped" in capsys.readouterr().out


def test_a_failing_step_stops_the_run_and_points_to_its_log(tmp_path, capsys):
    with pytest.raises(SystemExit):
        pipeline.main(["--out", str(tmp_path), "--steps", "4a", "--backbone", "small"])
    err = capsys.readouterr().err
    assert "step 4a failed" in err and str(tmp_path / "logs" / "log-step4a") in err and "2_build_graph.py" in err


def test_test_data_never_goes_into_a_real_data_folder(tmp_path):
    (tmp_path / "raw").mkdir()
    with pytest.raises(SystemExit):
        pipeline.main(["--test", "--out", str(tmp_path)])
