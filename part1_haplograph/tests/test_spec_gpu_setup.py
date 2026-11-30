"""
Spec tests for the GPU-setup / orchestrator changes (run_pipeline.py, steps 1-2 haploblock skipping,
4a/4b resume). One test per issue found by the spec test.
Run:  python -m pytest part1_haplograph/tests/test_spec_gpu_setup.py -q
"""
import os
import shutil
import time

import pandas as pd
import pytest

from conftest import script

pipeline = script("run_pipeline")


@pytest.fixture(scope="module")
def test_run(tmp_path_factory):
    """One complete `run_pipeline.py --test` run, copied by each test that changes it."""
    out = tmp_path_factory.mktemp("spec_run") / "run"
    pipeline.main(["--test", "--out", str(out)])
    return out


def test_truncated_resume_file_does_not_block_reruns(test_run, tmp_path, capsys):
    """A run killed while <model>.resume is written (Ctrl-C, OOM, a full disk) leaves a truncated file
    that is newer than the inputs, so run_pipeline adds --resume on every rerun. The rerun must either
    start the step afresh or stop with a message that names the file to delete."""
    out = tmp_path / "run"
    shutil.copytree(test_run, out)
    graph = out / "chr21_chr22"
    (graph / "small_next_gnn.pt").unlink()                      # the interrupted run never saved a model
    (graph / "small_next_gnn.pt.resume").write_bytes(os.urandom(1000))
    try:
        pipeline.main(["--test", "--out", str(out), "--steps", "4a"])
    except SystemExit:
        err = capsys.readouterr().err
        assert "small_next_gnn.pt.resume" in err, "the error does not say which .resume file is broken"


def test_chroms_cannot_place_the_graph_folder_outside_out(tmp_path, capsys):
    """--chroms becomes a folder name (<out>/chr21_chr22); a name that is not a chromosome must be
    rejected before any step runs, not passed on as --graph-dir <out>/chr/x/../../.. ."""
    out = tmp_path / "o"
    with pytest.raises(SystemExit):
        pipeline.main(["--out", str(out), "--chroms", "/x/../../../escaped", "--steps", "6", "--backbone", "small"])
    assert not (out / "logs" / "log-step6").exists(), "step 6 ran with a graph folder outside --out"
    assert "--chroms" in capsys.readouterr().err


def test_logs_after_a_failed_step_are_not_from_an_earlier_run(test_run, tmp_path):
    """logs/log-step<N> must describe this run: when step 2 fails, log-step3 ... log-step6 must not be
    left over from a previous successful run (they would show a finished pipeline)."""
    out = tmp_path / "run"
    shutil.copytree(test_run, out)
    shutil.rmtree(out / "chr21_chr22")
    nodes = out / "raw" / "chr21" / "nodes.csv.gz"
    nodes.write_bytes(nodes.read_bytes()[:500])                 # truncated download
    time.sleep(1)
    start = time.time()
    with pytest.raises(SystemExit):
        pipeline.main(["--test", "--out", str(out)])
    for s in ("3", "4a", "4b", "5", "6"):
        log = out / "logs" / f"log-step{s}"
        assert not log.exists() or log.stat().st_mtime >= start - 1, f"log-step{s} is from an earlier run"


def test_step1_summary_counts_only_the_haploblocks_written(tmp_path, monkeypatch, capsys):
    """When a haploblock is left out (hash clusters not in nodes.csv.gz, the chr6 MHC case), the
    summary line '<n> haplotypes x <m> haploblocks -> haplotypes.csv.gz' must give the number of
    haploblocks in the table, not the number in nodes.csv.gz."""
    from haplo_common import make_synthetic_haplograph
    step1 = script("1_download_haplograph")
    make_synthetic_haplograph(tmp_path / "raw", ("chr21",), n_ind=20, seed=0)
    files = sorted((tmp_path / "raw" / "chr21" / "haplotype_hashes").glob("*.tsv"))
    assert len(files) > 1
    bad = pd.read_csv(files[0], sep="\t", dtype=str)
    bad["HASH"] = bad["HASH"].str[:-20] + "1" * 20                 # cluster 2^20: not in nodes.csv.gz
    bad.to_csv(files[0], sep="\t", index=False)
    monkeypatch.setattr(step1, "MAX_SKIPPED", 1.0)
    step1.fetch_haplotypes(tmp_path, "chr21", verify=False)
    table = pd.read_csv(tmp_path / "raw" / "chr21" / "haplotypes.csv.gz", index_col=0)
    assert table.shape[1] == len(files) - 1
    summary = [line for line in capsys.readouterr().out.splitlines() if "haplotypes x" in line][-1]
    assert f"x {table.shape[1]:,} haploblocks" in summary, summary
