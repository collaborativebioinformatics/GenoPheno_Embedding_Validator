"""
Run the whole part 1 pipeline (steps 1-6) into one output folder.

  step 1    1_download_haplograph.py   haplograph, phased haplotypes, train/test split  -> <out>/raw, splits
  step 2    2_build_graph.py           haplotype-level co-occurrence graph               -> <out>/<graph>
  step 3    3_node_embeddings.py       node embeddings (node2vec, gnn, carrier_svd)       -> <out>/<graph>
  step 4a   4a_finetune_evo2_embeddings.py   Evo 2 (or --backbone small) on the haplotypes -> <out>/<graph>/*.pt
  step 4b   4b_finetune_evo2_phenotype.py    phenotype model on a simulated cis trait      -> <out>/<graph>/*.pt
  step 5    5_download_gwas.py         GWAS Catalog hits of one trait                    -> <out>/gwas
  step 6    6_validate_evo2.py         every validation task (validation_tasks.txt)      -> <out>/<graph>/validation_*
The graph folder is named after the chromosomes: <out>/chr21, <out>/chr21_chr22, <out>/genome (all).

Each step runs as its own process; its full output goes to <out>/logs/log-step1, log-step2, ...
log-step6, and the screen gets one line per step (the last lines of the log if a step fails, and the
run stops). Steps whose results exist are not redone: steps 1-3 and 5 check their own outputs, 4a / 4b
are skipped when their model is newer than the graph and its embeddings (--force redoes steps 2-4b).

USAGE (from part1_haplograph/)
  python run_pipeline.py --test                                   # synthetic data, CPU, seconds -> haplograph_test/
  python run_pipeline.py --chroms chr21 --backbone small --device cpu   # real chr21 on a CPU -> haplograph/chr21
  python run_pipeline.py                                          # whole genome, Evo 2 on the GPU -> haplograph/genome
  python run_pipeline.py --steps 6                                # rerun only the validation
"""
import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ("1", "2", "3", "4a", "4b", "5", "6")
METHODS = "node2vec,gnn,carrier_svd"
CPU_SMALL = ["--small-hidden", "256", "--small-layers", "4"]          # the small backbone on a CPU (real data)
TEST_SMALL = ["--small-hidden", "32", "--small-layers", "2", "--max-len", "64", "--batch", "4", "--epochs", "2",
              "--log-every", "1000", "--eval-every", "10000"]
TEST_STEP3 = ["--method", "gnn,carrier_svd", "--dim", "8", "--svd-dim", "8", "--gnn-epochs", "10", "--gnn-hidden", "16"]


def say(msg):
    print(f"[pipeline] {msg}", flush=True)


def fail(msg):
    print(f"[pipeline] ERROR: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


class Runner:
    def __init__(self, logs):
        self.logs = logs

    def step(self, name, what, cmds):
        """Run the commands of one step, all output into logs/log-step<name>; stop the run on failure."""
        log = self.logs / f"log-step{name}"
        say(f"step {name}: {what} ...")
        t0 = time.time()
        with open(log, "w") as f:
            for cmd in cmds:
                f.write(f"$ {' '.join(shlex.quote(str(c)) for c in cmd)}\n")
                f.flush()
                code = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=HERE).returncode
                if code:
                    f.close()
                    tail = log.read_text().splitlines()[-25:]
                    print("\n".join("    " + line for line in tail), file=sys.stderr)
                    fail(f"step {name} failed (exit code {code}); full log: {log}")
        say(f"step {name}: done in {time.time() - t0:.0f} s (log: {log})")


def test_inputs(out):
    """--test: a synthetic haplograph (the server's layout) in <out>/raw, written once."""
    sys.path.insert(0, str(HERE))
    from haplo_common import make_synthetic_haplograph
    raw = out / "raw"
    if raw.exists() and not (raw / "synthetic_truth.npz").exists():
        fail(f"{raw} holds real data; --test needs its own --out folder")
    if not raw.exists():
        make_synthetic_haplograph(raw, ("chr21", "chr22"), n_ind=60)


def test_gwas_and_map(out, graph):
    """--test: a synthetic GWAS Catalog with hits in the longest chr21 haploblock, and a genetic map."""
    import importlib
    import pandas as pd
    sys.path.insert(0, str(HERE))
    reg = pd.read_csv(graph / "nodes.csv.gz", usecols=["chrom", "start", "end"]).drop_duplicates()
    r = reg[reg["chrom"] == "chr21"].assign(n=lambda d: d["end"] - d["start"]).sort_values("n").iloc[-1]
    mid = int(r.start + r.end) // 2
    catalog = out / "raw" / "gwas_catalog_test.zip"
    importlib.import_module("5_download_gwas").make_test_catalog(str(catalog), ("chr21", mid - 8000, mid + 8000))
    gmap = out / "raw" / "genetic_map"
    gmap.mkdir(exist_ok=True)
    for c in ("chr21", "chr22"):                                  # 1 cM per 100 kb
        (gmap / f"plink.{c}.GRCh38.map").write_text("".join(f"{c} . {x / 1e5:.4f} {x}\n"
                                                             for x in range(0, 4_000_000, 10_000)))
    return catalog, gmap


def tasks_file(out, gwas, model_4b, args, gmap=None):
    """<out>/validation_tasks.txt: validation_tasks.txt with this run's GWAS file, plus phenotype_prediction."""
    text = (HERE / "validation_tasks.txt").read_text()
    old = "gwas=haplograph/gwas/height.tsv"
    assert old in text, "validation_tasks.txt changed: update run_pipeline.tasks_file"
    text = text.replace(old, f"gwas={shlex.quote(str(gwas))}").replace("label=height", f"label={args.label}")
    if args.test:                                                 # small data: fewer examples and draws
        text = (text.replace("max_examples=500 train_examples=200", "max_examples=60 train_examples=20")
                .replace("min_support=5 min_expected=5 pairs=50000", "min_support=3 min_expected=1 pairs=5000")
                .replace("clump=auto", "clump=500").replace("pvalue=5e-8\n", "pvalue=5e-8 clump=500\n")
                .replace("junction_strength", f"junction_strength genetic_map={shlex.quote(str(gmap))}"))
    if model_4b:
        text += f"\n# 7. the step-4b phenotype model\nphenotype_prediction model={shlex.quote(str(model_4b))}\n"
    path = out / "validation_tasks.txt"
    path.write_text(text)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="output folder for everything (default haplograph, or haplograph_test with --test)")
    ap.add_argument("--test", action="store_true", help="synthetic data (chr21, chr22; 60 individuals), small backbone, "
                                                        "CPU, no network")
    ap.add_argument("--chroms", help="e.g. chr21 or chr21,chr22 (default: every chromosome)")
    ap.add_argument("--backbone", choices=["evo2", "small"], default="evo2",
                    help="step 4a / 4b backbone: Evo 2 (GPU) or a small transformer trained from scratch (CPU or GPU)")
    ap.add_argument("--device", help="cpu / cuda for steps 3, 4a, 4b (default: cuda if available)")
    ap.add_argument("--method", default="gnn", help="node embeddings for steps 4a / 4b (default gnn)")
    ap.add_argument("--trait", default="^body height$", help="step 5: GWAS Catalog trait (regular expression)")
    ap.add_argument("--label", default="height", help="step 5: name of the GWAS hit file")
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma-separated steps to run (default {','.join(STEPS)})")
    ap.add_argument("--force", action="store_true", help="redo steps 2-4b even if their results exist")
    args = ap.parse_args(argv)
    steps = args.steps.split(",")
    if set(steps) - set(STEPS):
        fail(f"--steps: unknown step(s) {sorted(set(steps) - set(STEPS))}; choose from {','.join(STEPS)}")
    if args.test:
        args.backbone, args.device, args.chroms = "small", "cpu", "chr21,chr22"
    out = Path(args.out or ("haplograph_test" if args.test else "haplograph")).resolve()
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    graph = out / (args.chroms.replace(",", "_") if args.chroms else "genome")
    py, run = sys.executable, Runner(logs)
    script = lambda name: HERE / f"{name}.py"
    chroms = ["--chroms", args.chroms] if args.chroms else []
    device = ["--device", args.device] if args.device else []
    force = ["--force"] if args.force else []
    backbone = ["--backbone", args.backbone] + device + (
        TEST_SMALL if args.test else CPU_SMALL if args.backbone == "small" else [])
    model_4a = graph / f"{args.backbone}_next_{args.method}.pt"
    model_4b = graph / f"{args.backbone}_pheno_cis_{args.method}.pt"
    say(f"output folder {out}" + (" (synthetic test data)" if args.test else ""))

    if "1" in steps:
        if args.test:
            test_inputs(out)
        run.step("1", "download the haplograph and the phased haplotypes, make the train/test split",
                 [[py, script("1_download_haplograph"), "--workdir", out, "--haplotypes", *chroms,
                   *(["--no-verify", "--split", "random"] if args.test else [])]])
    if "2" in steps:
        run.step("2", "build the haplotype co-occurrence graph",
                 [[py, script("2_build_graph"), "--workdir", out, "--out", graph, *chroms, *force]])
    if "3" in steps:
        run.step("3", "node embeddings", [[py, script("3_node_embeddings"), "--graph-dir", graph, *device, *force,
                                           *(TEST_STEP3 if args.test else ["--method", METHODS])]])
    for name, model, cmd, what in (
            ("4a", model_4a, [script("4a_finetune_evo2_embeddings")], f"fine-tune {args.backbone} on the haplotypes"),
            ("4b", model_4b, [script("4b_finetune_evo2_phenotype"), "--simulate", "cis", "--init-from", model_4a,
                              *(["--causal-blocks", "3", "--h2", "0.8"] if args.test else [])],
             f"fine-tune {args.backbone} on a simulated phenotype")):
        if name not in steps:
            continue
        inputs = [graph / "graph_info.json", graph / f"node_emb_{args.method}.npy"] + ([model_4a] if name == "4b" else [])
        if model.exists() and not args.force and all(model.stat().st_mtime > f.stat().st_mtime
                                                      for f in inputs if f.exists()):
            say(f"step {name}: {model.name} is up to date, skipped (--force retrains it)")
            continue
        run.step(name, what, [[py, *cmd, "--graph-dir", graph, "--method", args.method, *backbone]])
    gwas = out / "gwas" / f"{args.label}.tsv"
    catalog, gmap = test_gwas_and_map(out, graph) if args.test and {"5", "6"} & set(steps) else (None, None)
    if "5" in steps:
        run.step("5", f"GWAS Catalog hits for {args.trait!r}",
                 [[py, script("5_download_gwas"), "--workdir", out, "--label", args.label,
                   *(["--catalog", catalog, "--trait-id", "EFO_0000001"] if args.test else ["--trait", args.trait])]])
    if "6" in steps:
        tasks = tasks_file(out, gwas, model_4b if model_4b.exists() else None, args, gmap)
        run.step("6", "validate the fine-tuned model on the test set",
                 [[py, script("6_validate_evo2"), "--model", model_4a, "--graph-dir", graph, "--tasks", tasks]])
        say(f"report: {graph / ('validation_' + model_4a.stem) / 'report.md'}")
    say("done")


if __name__ == "__main__":
    main()
