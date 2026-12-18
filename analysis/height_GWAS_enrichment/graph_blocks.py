"""
Which haploblocks end up connected in the haplograph, and how do they relate to the GWAS loci?

Reads a step-2 graph (part1_haplograph/2_build_graph.py; here the lift >= 5 build from
run_haplograph_lift5.sh) and the enrichment results of height_enrichment.py, and summarizes every
haploblock's place in the graph:
  n_clusters            haplotype clusters (graph nodes) in the block
  n_clusters_linked     clusters with at least one edge (lift >= the build's --min-lift)
  n_edges               edges with one end in the block
  n_partner_blocks      other haploblocks the block's clusters link to
  mean_degree           mean edges per cluster; support_frac_linked = share of carriers on linked clusters
  max_lift              strongest edge
Blocks fall into categories: not in graph | 1 cluster | isolated (clusters, no edges) |
linked (low / mid / high = tertiles of n_partner_blocks). For each category: fold enrichment (observed / expected
GWAS loci (expected = step 6's length-based Poisson expectation), a 95% CI from a 1-Mb window
bootstrap, and a p-value from rotating the category labels along each chromosome (keeps the
clustering of both the categories and the loci). The set-aside blocks (<label>_clump<bp>_significant_blocks.tsv)
are compared with all other blocks that hold a locus.

OUTPUT
  results/<label>/graph_<graph name>/<label>_clump<bp>_graph_blocks.tsv.gz    per block: graph + enrichment
  results/<label>/graph_<graph name>/<label>_clump<bp>_graph_stats.tsv        per category
  results/<label>/graph_<graph name>/<label>_clump<bp>_significant_blocks_graph.tsv
  results/<label>/graph_<graph name>/<label>_clump<bp>_degree0_blocks_with_loci.tsv   outlier screen
  plots/<label>/fig5_<label>_graph_<graph name>_clump<bp>.png

USAGE
  python graph_blocks.py --graph-dir ../../part1_haplograph/haplograph/genome_lift5 --label height --clump 47000
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats as sstats

from height_enrichment import HERE, WINDOW, log

CATS = ["not in graph", "1 cluster", "isolated", "linked: low", "linked: mid", "linked: high"]
RED = "#c0392b"


def graph_per_block(graph_dir):
    nodes = pd.read_csv(Path(graph_dir) / "nodes.csv.gz", usecols=["node", "chrom", "start", "end", "support"])
    A = sp.load_npz(Path(graph_dir) / "graph.npz").tocoo()
    info = json.load(open(Path(graph_dir) / "graph_info.json"))
    key = nodes["chrom"] + "_" + nodes["start"].astype(str) + "_" + nodes["end"].astype(str)
    bcode, blocks = pd.factorize(key)
    up = A.row < A.col                                   # each undirected edge once
    r, c, lift = A.row[up], A.col[up], np.expm1(A.data[up])
    br, bc = bcode[r], bcode[c]
    nb = len(blocks)
    deg = np.bincount(np.r_[r, c], minlength=len(nodes))
    df = pd.DataFrame({"region": blocks,
                       "n_clusters": np.bincount(bcode, minlength=nb),
                       "n_clusters_linked": np.bincount(bcode, weights=deg > 0, minlength=nb).astype(int),
                       "n_edges": np.bincount(np.r_[br, bc], minlength=nb),
                       "mean_degree": np.bincount(bcode, weights=deg, minlength=nb) / np.bincount(bcode, minlength=nb),
                       "support_frac_linked": np.bincount(bcode, weights=nodes["support"] * (deg > 0), minlength=nb)
                       / np.maximum(np.bincount(bcode, weights=nodes["support"], minlength=nb), 1),
                       "max_lift": pd.Series(np.r_[lift, lift]).groupby(np.r_[br, bc]).max().reindex(range(nb)).fillna(0).to_numpy()})
    pairs = pd.DataFrame({"a": np.r_[br, bc], "b": np.r_[bc, br]})
    pairs = pairs[pairs["a"] != pairs["b"]].drop_duplicates()
    df["n_partner_blocks"] = pairs.groupby("a").size().reindex(range(nb)).fillna(0).astype(int).to_numpy()
    return df, info, len(nodes), int(up.sum())


def categorize(m):
    cat = np.full(len(m), "", dtype=object)
    cat[m["n_clusters"].isna().to_numpy()] = CATS[0]
    nc, ne = m["n_clusters"].fillna(0).to_numpy(), m["n_edges"].fillna(0).to_numpy()
    cat[(nc == 1)] = CATS[1]
    cat[(nc > 1) & (ne == 0)] = CATS[2]
    linked = (nc >= 1) & (ne > 0) & (nc != 1)
    q = np.quantile(m.loc[linked, "n_partner_blocks"], [1 / 3, 2 / 3]) if linked.any() else [0, 0]
    pb = m["n_partner_blocks"].fillna(0).to_numpy()
    cat[linked & (pb <= q[0])] = CATS[3]
    cat[linked & (pb > q[0]) & (pb <= q[1])] = CATS[4]
    cat[linked & (pb > q[1])] = CATS[5]
    return cat, q


def oe_by_cat(code, loci, exp, k):
    return np.bincount(code, weights=loci, minlength=k) / np.maximum(np.bincount(code, weights=exp, minlength=k), 1e-12)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph-dir", required=True, help="step-2 graph folder (nodes.csv.gz, graph.npz, graph_info.json)")
    ap.add_argument("--label", default="height")
    ap.add_argument("--clump", type=int, default=47000)
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--plots", default=str(HERE / "plots"))
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    gname = Path(a.graph_dir).resolve().name
    res = Path(a.results) / a.label
    out, pout = res / f"graph_{gname}", Path(a.plots) / a.label
    out.mkdir(parents=True, exist_ok=True)
    pout.mkdir(parents=True, exist_ok=True)
    tag = f"{a.label}_clump{a.clump}"
    log(f"graph_blocks [{a.label}]: graph {a.graph_dir}, clump {a.clump:,} bp -> {out}")

    g, info, n_nodes, n_edges = graph_per_block(a.graph_dir)
    log(f"graph: {n_nodes:,} clusters in {len(g):,} haploblocks, {n_edges:,} edges "
        f"(lift: {info.get('lift')}, min lift {info.get('min_lift')}, edges file {info.get('pair_source')})")
    b = pd.read_csv(res / f"{tag}_blocks.tsv.gz", sep="\t")
    chroms = set(g["region"].str.split("_").str[0])
    if len(set(b["chrom"]) - chroms):
        log(f"restricting to the graph's {len(chroms)} chromosome(s); {len(set(b['chrom']) - chroms)} BED chromosomes "
            "are not in this graph")
        b = b[b["chrom"].isin(chroms)].reset_index(drop=True)
    m = b.merge(g, on="region", how="left")
    n_missing = int(m["n_clusters"].isna().sum())
    log(f"{len(b):,} BED blocks; {len(b) - n_missing:,} found in the graph, {n_missing:,} not "
        f"({len(set(g['region']) - set(b['region'])):,} graph blocks are not in the BED)")
    m["category"], q = categorize(m)
    log(f"linked blocks split at {q[0]:.0f} and {q[1]:.0f} partner blocks (tertiles)")
    m.to_csv(out / f"{tag}_graph_blocks.tsv.gz", sep="\t", index=False, float_format="%.6g")

    # fold enrichment per category, window bootstrap CI, rotation of category labels within chromosomes
    code = pd.Categorical(m["category"], categories=CATS).codes
    K = len(CATS)
    loci, exp = m["n_loci"].to_numpy(float), m["expected_loci"].to_numpy(float)
    obs = oe_by_cat(code, loci, exp, K)
    rng = np.random.default_rng(a.seed)
    win = pd.factorize(m["chrom"] + ":" + (m["start"] // WINDOW).astype(str))[0]
    W = win.max() + 1
    O = np.stack([np.bincount(win, weights=loci * (code == k), minlength=W) for k in range(K)], 1)
    E = np.stack([np.bincount(win, weights=exp * (code == k), minlength=W) for k in range(K)], 1)
    boot = []
    for _ in range(a.bootstrap):
        cnt = np.bincount(rng.integers(0, W, W), minlength=W)
        with np.errstate(invalid="ignore", divide="ignore"):
            boot.append((cnt @ O) / (cnt @ E))
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)   # empty categories give NaN CIs
        ci = np.nanpercentile(np.array(boot), [2.5, 97.5], axis=0)
    order = np.lexsort((m["start"].to_numpy(), m["chrom"].to_numpy()))
    chrom_sorted = m["chrom"].to_numpy()[order]
    bounds = np.r_[0, np.flatnonzero(chrom_sorted[1:] != chrom_sorted[:-1]) + 1, len(m)]
    null = np.empty((a.permutations, K))
    step = max(1, a.permutations // 5)
    for i in range(a.permutations):
        rc = code[order].copy()
        for s0, s1 in zip(bounds[:-1], bounds[1:]):
            rc[s0:s1] = np.roll(rc[s0:s1], rng.integers(0, s1 - s0))
        shuffled = np.empty_like(code)
        shuffled[order] = rc
        null[i] = oe_by_cat(shuffled, loci, exp, K)
        if (i + 1) % step == 0:
            log(f"  category rotation {i + 1:,}/{a.permutations:,}")
    p = [min(1.0, 2 * min((1 + (null[:, k] >= obs[k]).sum()), (1 + (null[:, k] <= obs[k]).sum())) / (1 + a.permutations))
         for k in range(K)]
    st = pd.DataFrame({"category": CATS, "blocks": np.bincount(code, minlength=K),
                       "mb": np.bincount(code, weights=(m["end"] - m["start"]) / 1e6, minlength=K).round(1),
                       "observed_loci": np.bincount(code, weights=loci, minlength=K).astype(int),
                       "expected_loci": np.bincount(code, weights=exp, minlength=K).round(1),
                       "obs_over_exp": obs, "ci95_low": ci[0], "ci95_high": ci[1],
                       "null_median": np.median(null, 0), "p_rotation": p})
    st.to_csv(out / f"{tag}_graph_stats.tsv", sep="\t", index=False, float_format="%.4g")
    for r in st.itertuples():
        log(f"  {r.category:>13}: {r.blocks:>6,} blocks, fold enrichment {r.obs_over_exp:.2f} [{r.ci95_low:.2f}, {r.ci95_high:.2f}], "
            f"p = {r.p_rotation:.3g}")

    # screen: blocks with loci whose clusters have no edges (degree 0) - candidate near-monogenic outliers
    iso = m[(m["n_loci"] > 0) & (m["n_edges"].fillna(0) == 0) & m["n_clusters"].notna()].sort_values("p")
    keep = [c for c in ["region", "chrom", "start", "end", "category", "n_clusters", "n_hits", "n_loci", "expected_loci",
                        "fold", "p", "q", "p_emp_rotate", "lead_snp", "lead_p", "lead_mapped_gene",
                        "protein_coding_genes"] if c in iso]
    iso[keep].to_csv(out / f"{tag}_degree0_blocks_with_loci.tsv", sep="\t", index=False, float_format="%.6g")
    log(f"degree-0 screen: {len(iso):,} blocks with loci but no edges; {int((iso['p'] < 0.01).sum())} with p < 0.01 "
        f"-> {tag}_degree0_blocks_with_loci.tsv")

    sigf = res / f"{tag}_significant_blocks.tsv"
    sig = pd.read_csv(sigf, sep="\t") if sigf.exists() else pd.DataFrame(columns=["region"])
    m["set_aside"] = m["region"].isin(sig["region"])
    sig_g = m[m["set_aside"]].sort_values("p")
    sig_g.to_csv(out / f"{tag}_significant_blocks_graph.tsv", sep="\t", index=False, float_format="%.6g")
    hl = m[m["n_loci"] > 0]
    if len(sig_g) and (~hl["set_aside"]).any():
        for col in ("n_clusters", "n_partner_blocks", "max_lift"):
            x, y = hl.loc[hl["set_aside"], col].fillna(0), hl.loc[~hl["set_aside"], col].fillna(0)
            u = sstats.mannwhitneyu(x, y)
            log(f"  set-aside vs other blocks with loci, {col}: median {x.median():.1f} vs {y.median():.1f} "
                f"(Mann-Whitney p = {u.pvalue:.3g})")

    # figure
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
    x = np.arange(K)
    ax[0].bar(x, st["null_median"], color="#d5dbdb", edgecolor="black", label="rotated labels (median)")
    err = np.vstack([obs - ci[0], ci[1] - obs])
    ax[0].errorbar(x, obs, yerr=np.where(np.isfinite(err), err, 0), fmt="D", color=RED, capsize=3, label="observed, 95% CI")
    for xi, o, h, pv, nb in zip(x, obs, ci[1], p, st["blocks"]):
        ax[0].annotate(f"p={pv:.2g}\nn={nb:,}", (xi, np.nanmax([o, h])), xytext=(0, 4), textcoords="offset points",
                       ha="center", fontsize=8, color=RED)
    ax[0].axhline(1, color="black", lw=0.6, ls=":")
    ax[0].set_xticks(x, [c.replace(": ", ":\n") for c in CATS], fontsize=9)
    ax[0].set_ylabel("fold enrichment (observed / expected loci)")
    ax[0].set_title("GWAS loci by the block's place in the graph")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    y0, y1 = ax[0].get_ylim()
    ax[0].set_ylim(y0, y1 + 0.15 * (y1 - y0))
    inn = m[m["n_clusters"].notna()]
    nlp = -np.log10(inn["p"].clip(lower=1e-300))
    ax[1].scatter(inn["n_partner_blocks"], nlp, s=4, alpha=0.3, color="#34495e", lw=0)
    s2 = inn[inn["set_aside"]]
    ax[1].scatter(s2["n_partner_blocks"], -np.log10(s2["p"]), s=30, facecolors="none", edgecolors=RED, lw=1.1,
                  label=f"set aside ({len(s2)})")
    rho, pr = sstats.spearmanr(inn["n_partner_blocks"], inn["n_loci"] / inn["expected_loci"])
    ax[1].set_xscale("symlog", linthresh=1)
    ax[1].set_xlabel("partner haploblocks (lift-edge neighbours)")
    ax[1].set_ylabel("block -log10 p (loci vs length)")
    ax[1].set_title(f"Spearman(partners, loci/expected) = {rho:.2f} (p = {pr:.1g})")
    ax[1].legend(frameon=False, fontsize=8)
    for lab, d, col in (("blocks with >= 1 locus", inn[inn["n_loci"] > 0], RED),
                        ("blocks without loci", inn[inn["n_loci"] == 0], "#7f8c8d")):
        ax[2].hist(np.log10(d["n_clusters"]), bins=40, density=True, histtype="step", lw=1.5, color=col, label=lab)
    ax[2].set_xlabel("log10 clusters (graph nodes) in block")
    ax[2].set_ylabel("density")
    ax[2].set_title("Haplotype diversity of blocks")
    ax[2].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{a.label}: haplograph {gname} ({n_nodes:,} clusters, {n_edges:,} edges, min lift "
                 f"{info.get('min_lift')}) vs GWAS loci, clump {a.clump / 1000:g} kb", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = pout / f"fig5_{a.label}_graph_{gname}_clump{a.clump}.png"
    fig.savefig(path, dpi=150)
    summ = {"graph": gname, "graph_dir": str(a.graph_dir), "lift": info.get("lift"), "min_lift": info.get("min_lift"),
            "max_span": info.get("max_span"), "min_pair_count": info.get("min_pair_count"),
            "clusters": n_nodes, "edges": n_edges, "isolated_clusters": info.get("isolated_nodes"),
            "blocks_in_graph": int(m["n_clusters"].notna().sum()),
            "blocks_without_edges": int(((m["n_edges"].fillna(0) == 0) & m["n_clusters"].notna()).sum()),
            "spearman_partners_vs_loci_per_expected": float(rho), "spearman_p": float(pr),
            "degree0_blocks_with_loci": len(iso), "degree0_blocks_p01": int((iso["p"] < 0.01).sum()),
            "linked_tertile_cuts": [float(v) for v in q], "clump": a.clump,
            "categories": st.set_index("category").to_dict("index")}
    json.dump(summ, open(out / f"{tag}_graph_summary.json", "w"), indent=2, default=float)
    log(f"wrote {path} and {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
