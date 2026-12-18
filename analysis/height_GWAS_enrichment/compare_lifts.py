"""
Compare haplograph builds made with different minimum lifts (run_haplograph_lifts.sh) against the GWAS
loci: how the graph thins out as the lift threshold rises, and whether the blocks' place in the graph
says more or less about the loci at each threshold.

Reads results/<label>/graph_genome_lift<L><tag>/<label>_clump<bp>_graph_summary.json and _graph_stats.tsv
of every build (written by graph_blocks.py) and writes
  results/<label>/lift_sweep_<label>_clump<bp>.tsv       one row per build
  plots/<label>/fig6_<label>_lift_sweep_clump<bp>.png    panels: graph size; fold enrichment per category;
                                                          partners vs loci correlation; degree-0 screen

USAGE
  python compare_lifts.py --label height --clump 47000 --chroms-tag _chr21
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from graph_blocks import CATS
from height_enrichment import HERE, log

COLORS = dict(zip(CATS, ["#bdc3c7", "#8e44ad", "#c0392b", "#f5b041", "#e67e22", "#a04000"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="height")
    ap.add_argument("--clump", type=int, default=47000)
    ap.add_argument("--chroms-tag", default="", help="builds named genome_lift<L><tag>, e.g. _chr21 (default: genome-wide)")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--plots", default=str(HERE / "plots"))
    ap.add_argument("--name", default="", help="suffix for the output files (default: from --graphs)")
    a = ap.parse_args(argv)
    res = Path(a.results) / a.label
    tag = f"{a.label}_clump{a.clump}"
    rows, cats = [], []
    pat = re.compile(rf"^graph_genome_lift[\d.]+{re.escape(a.chroms_tag)}$")
    for d in sorted(p for p in res.iterdir() if p.is_dir() and pat.match(p.name)):
        js = d / f"{tag}_graph_summary.json"
        if not js.exists():
            continue
        s = json.load(open(js))
        st = pd.read_csv(d / f"{tag}_graph_stats.tsv", sep="\t")
        rows.append({k: v for k, v in s.items() if k != "categories"})
        cats.append(st.assign(min_lift=s["min_lift"], graph=s["graph"]))
    if len(rows) < 1:
        sys.exit(f"no graph_blocks.py results for {tag} in {res}/graph_genome_lift*{a.chroms_tag}")
    sw = pd.DataFrame(rows).sort_values("min_lift")
    for k in ("edges", "clusters", "isolated_clusters", "blocks_without_edges", "blocks_in_graph",
              "degree0_blocks_with_loci", "degree0_blocks_p01"):
        sw[k] = pd.to_numeric(sw.get(k), errors="coerce").fillna(0).astype(int)
    ct = pd.concat(cats)
    suffix = a.name or a.chroms_tag.strip("_") or "all"
    out = res / f"lift_sweep_{tag}{'_' + suffix if suffix != 'all' else ''}.tsv"
    sw.to_csv(out, sep="\t", index=False, float_format="%.6g")
    log(f"{len(sw)} builds: min lift {sw['min_lift'].tolist()} -> {out.name}")
    for r in sw.itertuples():
        log(f"  lift >= {r.min_lift:g}: {r.edges:,} edges, {r.isolated_clusters:,} isolated clusters, "
            f"{r.blocks_without_edges:,} blocks without edges, Spearman {r.spearman_partners_vs_loci_per_expected:.2f}, "
            f"degree-0 blocks with loci {r.degree0_blocks_with_loci} ({r.degree0_blocks_p01} with p < 0.01)")

    x = sw["min_lift"].to_numpy(float)
    fig, ax = plt.subplots(1, 4, figsize=(22, 5.2))
    a0 = ax[0]
    a0.plot(x, sw["edges"], "-o", color="#2c3e50", label="edges")
    a0.set_xscale("log")
    a0.set_yscale("log")
    a0.set_ylabel("edges")
    a0b = a0.twinx()
    a0b.plot(x, sw["isolated_clusters"] / sw["clusters"], "-s", color="#c0392b", label="isolated clusters (share)")
    a0b.plot(x, sw["blocks_without_edges"] / sw["blocks_in_graph"], "-^", color="#e67e22", label="blocks without edges (share)")
    a0b.set_ylim(0, 1)
    a0b.set_ylabel("share")
    h1, l1 = a0.get_legend_handles_labels()
    h2, l2 = a0b.get_legend_handles_labels()
    a0.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="center left")
    a0.set_title("Graph size vs lift threshold")

    a1 = ax[1]
    for i, c in enumerate(CATS):
        d = ct[ct["category"] == c].sort_values("min_lift")
        if d["blocks"].sum() == 0:
            continue
        xs = d["min_lift"].to_numpy(float) * (1 + 0.03 * (i - 2.5))
        a1.errorbar(xs, d["obs_over_exp"], yerr=[d["obs_over_exp"] - d["ci95_low"], d["ci95_high"] - d["obs_over_exp"]],
                    fmt="-o", ms=4, capsize=2, color=COLORS[c], label=c)
    a1.axhline(1, color="black", lw=0.6, ls=":")
    a1.set_xscale("log")
    a1.set_ylabel("fold enrichment (observed / expected loci, 95% CI)")
    a1.set_title("Loci by the block's place in the graph")
    a1.legend(frameon=False, fontsize=8)

    a2 = ax[2]
    a2.plot(x, sw["spearman_partners_vs_loci_per_expected"], "-o", color="#2c3e50")
    for xi, r, p in zip(x, sw["spearman_partners_vs_loci_per_expected"], sw["spearman_p"]):
        a2.annotate(f"p={p:.1g}", (xi, r), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
    a2.axhline(0, color="black", lw=0.6, ls=":")
    a2.set_xscale("log")
    a2.set_ylabel("Spearman rho")
    a2.set_title("Partner blocks vs loci / expected")

    a3 = ax[3]
    w = 0.35
    pos = np.arange(len(x))
    a3.bar(pos - w / 2, sw["degree0_blocks_with_loci"], w, color="#bdc3c7", edgecolor="black", label="degree-0 blocks with loci")
    a3.bar(pos + w / 2, sw["degree0_blocks_p01"], w, color="#c0392b", edgecolor="black", label="... and block p < 0.01")
    a3.set_xticks(pos, [f"{v:g}" for v in x])
    a3.set_ylabel("blocks")
    a3.set_title("Degree-0 outlier screen")
    a3.legend(frameon=False, fontsize=8)
    for axx in (a0, a1, a2):
        axx.set_xticks(x, [f"{v:g}" for v in x])
        axx.minorticks_off()
    for axx in ax:
        axx.set_xlabel("minimum lift")
    fig.suptitle(f"{a.label}: haplograph builds by minimum lift vs GWAS loci (clump {a.clump / 1000:g} kb; "
                 f"{', '.join(sw['graph'])})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    pout = Path(a.plots) / a.label
    pout.mkdir(parents=True, exist_ok=True)
    path = pout / f"fig6_{tag.replace(a.label + '_', a.label + '_lift_sweep_')}{'_' + suffix if suffix != 'all' else ''}.png"
    fig.savefig(path, dpi=150)
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
