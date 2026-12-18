"""
GWAS enrichment by haploblock degree in the haplograph, for every lift build x clump distance.

Block degree = how many other haploblocks the block's clusters are linked to (n_partner_blocks) in a
step-2 build (run_haplograph_lifts.sh: one build per minimum lift). Blocks are binned by degree and,
per bin, compared with the same two nulls as figure 1, using the exact null draws step 6 made
(<label>_clump<bp>_null_block_loci.npz, written by height_enrichment.py; nothing is redrawn):
  fold enrichment = observed loci / expected loci (step 6's length-based expectation), 95% CI from a
  1-Mb window bootstrap, two-sided empirical p vs each null.
Only blocks on the build's chromosomes are used (a chr21 build -> chr21 blocks and chr21 draws).

OUTPUT
  results/<label>/graph_degree<tag>/<label>_degree_stats<tag>.tsv        lift x clump x degree bin
  results/<label>/graph_degree<tag>/<label>_degree0_outliers<tag>.tsv    degree-0 blocks with p < sig_p, per lift
  results/<label>/graph_degree<tag>/<label>_degree_correlations<tag>.tsv  degree vs protein-coding genes and block length
  plots/<label>/fig7_<label>_enrichment_by_degree<tag>.png     grid: rows = minimum lift, columns = clump
  plots/<label>/fig8_<label>_volcano_by_degree<tag>.png        volcano per lift (main clump), colour = degree

USAGE
  python graph_degree.py --label height --chroms-tag _chr21
"""
import argparse
import warnings
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from graph_blocks import graph_per_block
from height_enrichment import HERE, REPO, WINDOW, log

BINS = [-1, 0, 3, 10, np.inf]    # partner blocks; step 2 links blocks <= 500 kb apart, so few exceed ~30
BIN_LABELS = ["0", "1-3", "4-10", ">10"]
BIN_COLORS = ["#c0392b", "#f5b041", "#58d68d", "#2e86c1"]
NULL_COLORS = {"random": "#9e9e9e", "rotate": "#7fb3d5"}
RED = "#c0392b"
warnings.filterwarnings("ignore", message="All-NaN slice")


def load_cache(path):
    z = np.load(path)
    R = len(z["regions"])
    mats = {k: sp.csr_matrix((z[f"{k}_data"].astype(np.float64), z[f"{k}_indices"], z[f"{k}_indptr"]),
                             shape=(len(z[f"{k}_indptr"]) - 1, R)) for k in ("random", "rotate")}
    return z["regions"].astype(str), z["observed"].astype(np.float64), z["expected"].astype(np.float64), mats


def emp_p(null, obs):
    n = len(null)
    return min(1.0, 2 * min(1 + (null >= obs).sum(), 1 + (null <= obs).sum()) / (1 + n))


def fmt_p(p, n):
    return f"p<{1 / (n + 1):.0e}".replace("e-0", "e-") if p <= 2 / (n + 1) else f"p={p:.2g}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="height")
    ap.add_argument("--chroms-tag", default="", help="builds named genome_lift<L><tag>, e.g. _chr21 (default genome-wide)")
    ap.add_argument("--graphs-root", default=str(REPO / "part1_haplograph" / "haplograph"))
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--plots", default=str(HERE / "plots"))
    ap.add_argument("--main-clump", type=int, default=47000, help="clump distance of the volcano")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    tag, res = a.chroms_tag, Path(a.results) / a.label
    out, pout = res / f"graph_degree{tag}", Path(a.plots) / a.label
    out.mkdir(parents=True, exist_ok=True)
    pout.mkdir(parents=True, exist_ok=True)
    summ = json.load(open(res / f"{a.label}_summary.json"))
    clumps = sorted(int(c) for c in summ["by_clump"])
    sig_p = float(summ.get("sig_p", 0.01))
    pat = re.compile(rf"^genome_lift([\d.]+){re.escape(tag)}$")
    builds = sorted(((float(pat.match(d.name).group(1)), d) for d in Path(a.graphs_root).iterdir()
                     if d.is_dir() and pat.match(d.name) and (d / "graph.npz").exists()), key=lambda t: t[0])
    if not builds:
        sys.exit(f"no builds genome_lift<L>{tag} with graph.npz in {a.graphs_root}")
    lifts = [l for l, _ in builds]
    log(f"graph_degree [{a.label}]: lifts {lifts}, clumps {clumps}; degree bins {BIN_LABELS} -> {out}")

    caches = {}
    for c in clumps:
        f = res / f"{a.label}_clump{c}_null_block_loci.npz"
        if not f.exists():
            sys.exit(f"{f} missing - rerun height_enrichment.py (it now saves the null draws per block)")
        caches[c] = load_cache(f)
    regions = caches[clumps[0]][0]
    if any((caches[c][0] != regions).any() for c in clumps):
        sys.exit("the clump caches list different blocks; rerun height_enrichment.py for all clumps")
    chrom = np.array([r.split("_")[0] for r in regions])
    start = np.array([int(r.split("_")[1]) for r in regions])
    n_draws = caches[clumps[0]][3]["rotate"].shape[0]

    degree = {}
    for l, d in builds:
        # graph_blocks.py already wrote each block's degree for this build; reuse it (reading a
        # genome-wide graph takes several GB of memory), else compute it from the graph
        done = sorted((res / f"graph_{d.name}").glob(f"{a.label}_clump*_graph_blocks.tsv.gz"))
        if done:
            g = pd.read_csv(done[0], sep="\t", usecols=["region", "n_clusters", "n_partner_blocks"])
            g = g[g["n_clusters"].notna()]
            info = json.load(open(d / "graph_info.json"))
            n_nodes, n_edges = info.get("n_nodes", 0), info.get("n_edges", 0)
        else:
            g, info, n_nodes, n_edges = graph_per_block(d)
        deg = g.set_index("region")["n_partner_blocks"].reindex(regions)
        degree[l] = deg.to_numpy()                       # NaN = block not in this build's chromosomes
        log(f"  lift >= {l:g}: {n_nodes:,} clusters, {n_edges:,} edges, {int(deg.notna().sum()):,} blocks; "
            f"degree bins " + ", ".join(f"{b}: {n}" for b, n in zip(
                BIN_LABELS, np.bincount(pd.cut(deg.dropna(), BINS, labels=False).astype(int), minlength=len(BIN_LABELS)))))

    # does degree just track gene content or block length? (length: degree counts partners within
    # step 2's --max-span, so short blocks in dense regions can have more of them)
    from scipy import stats as sstats
    gfile = HERE / "data" / "block_genes_summary.tsv"
    if gfile.exists():
        pc = pd.read_csv(gfile, sep="\t").set_index("block_id")["n_protein_coding"].reindex(regions).fillna(0).to_numpy()
        length = np.array([int(r.split("_")[2]) - int(r.split("_")[1]) for r in regions], float)
        rk = sstats.rankdata
        resid = lambda y, x: y - np.polyval(np.polyfit(x, y, 1), x)
        crow = []
        for l in lifts:
            m = ~np.isnan(degree[l])
            dg, g_, L_ = degree[l][m], pc[m], length[m]
            r1, p1 = sstats.spearmanr(g_, dg)
            r2, p2 = sstats.spearmanr(L_, dg)
            r3, p3 = sstats.spearmanr(L_, g_)
            r4, p4 = sstats.pearsonr(resid(rk(g_), rk(L_)), resid(rk(dg), rk(L_)))
            crow.append({"min_lift": l, "blocks": int(m.sum()), "rho_genes_degree": r1, "p_genes_degree": p1,
                         "rho_length_degree": r2, "p_length_degree": p2, "rho_length_genes": r3, "p_length_genes": p3,
                         "partial_rho_genes_degree_given_length": r4, "p_partial": p4})
            log(f"  lift >= {l:g}: Spearman(protein-coding genes, degree) = {r1:.2f} (p = {p1:.1g}); "
                f"(length, degree) = {r2:.2f}; genes vs degree given length = {r4:.2f} (p = {p4:.1g})")
        pd.DataFrame(crow).to_csv(out / f"{a.label}_degree_correlations{tag}.tsv", sep="\t", index=False, float_format="%.4g")

    rng = np.random.default_rng(a.seed)
    rows, outliers = [], []
    K = len(BIN_LABELS)
    for l in lifts:
        inb = ~np.isnan(degree[l])
        code = np.full(len(regions), -1)
        code[inb] = pd.cut(degree[l][inb], BINS, labels=False).astype(int)
        onehot = sp.csr_matrix((np.ones(inb.sum()), (np.flatnonzero(inb), code[inb])), shape=(len(regions), K))
        win = pd.factorize(pd.Series(chrom[inb]) + ":" + pd.Series(start[inb] // WINDOW).astype(str))[0]
        W = win.max() + 1
        boot_idx = [np.bincount(rng.integers(0, W, W), minlength=W) for _ in range(a.bootstrap)]
        for c in clumps:
            _, obs, exp, mats = caches[c]
            e_bin = onehot.T @ exp
            o_bin = onehot.T @ obs
            with np.errstate(invalid="ignore", divide="ignore"):
                enr = o_bin / e_bin
                null = {k: (mats[k] @ onehot).toarray() / e_bin for k in mats}
                O = np.stack([np.bincount(win, weights=obs[inb] * (code[inb] == k), minlength=W) for k in range(K)], 1)
                E = np.stack([np.bincount(win, weights=exp[inb] * (code[inb] == k), minlength=W) for k in range(K)], 1)
                B = np.array([(b @ O) / (b @ E) for b in boot_idx])
                ci = np.nanpercentile(B, [2.5, 97.5], axis=0) if np.isfinite(B).any() else np.full((2, K), np.nan)
            for k, b in enumerate(BIN_LABELS):
                nb = int((code == k).sum())
                row = {"min_lift": l, "clump": c, "degree_bin": b, "blocks": nb, "observed_loci": o_bin[k],
                       "expected_loci": e_bin[k], "fold_enrichment": enr[k], "ci95_low": ci[0, k], "ci95_high": ci[1, k]}
                for kind in ("random", "rotate"):
                    x = null[kind][:, k]
                    row[f"{kind}_median"] = np.nanmedian(x) if nb else np.nan
                    row[f"p_{kind}"] = emp_p(x, enr[k]) if nb and e_bin[k] > 0 else np.nan
                rows.append(row)
        # degree-0 outlier screen at the main clump: blocks without links that hold more loci than expected
        bl = pd.read_csv(res / f"{a.label}_clump{a.main_clump}_blocks.tsv.gz", sep="\t").set_index("region")
        zero = regions[inb & (degree[l] == 0)]
        z = bl.reindex(zero)
        z = z[(z["n_loci"] > 0) & (z["p"] < sig_p)].assign(min_lift=l)
        outliers.append(z.reset_index())
    st = pd.DataFrame(rows)
    st.to_csv(out / f"{a.label}_degree_stats{tag}.tsv", sep="\t", index=False, float_format="%.5g")
    ol = pd.concat(outliers) if outliers else pd.DataFrame()
    keep = [c for c in ["min_lift", "region", "n_hits", "n_loci", "expected_loci", "fold", "p", "q", "p_emp_rotate",
                        "lead_snp", "lead_p", "lead_mapped_gene", "protein_coding_genes"] if c in ol]
    ol[keep].to_csv(out / f"{a.label}_degree0_outliers{tag}.tsv", sep="\t", index=False, float_format="%.6g")
    log(f"degree-0 outliers (block p < {sig_p:g}, clump {a.main_clump:,}): " +
        ", ".join(f"lift {l:g}: {int((ol['min_lift'] == l).sum()) if len(ol) else 0}" for l in lifts))
    for l in lifts:
        d = st[(st["min_lift"] == l) & (st["clump"] == a.main_clump)]
        log(f"  lift >= {l:g}, clump {a.main_clump:,}: " + "; ".join(
            f"{r.degree_bin}: {r.fold_enrichment:.2f} (n={r.blocks}, p={r.p_rotate:.2g})" for r in d.itertuples() if r.blocks))

    # ---- figure 7: grid of boxplots, rows = lift, columns = clump
    nr, nc = len(lifts), len(clumps)
    fig, ax = plt.subplots(nr, nc, figsize=(3.9 * nc, 3.1 * nr + 1.2), squeeze=False, sharey=True)
    # one y range for every panel: observed CIs and null 95% ranges of bins with >= 100 blocks
    big = st[st["blocks"] >= 100]
    y_hi = float(np.nanmax(np.r_[big["ci95_high"], big["fold_enrichment"]])) if len(big) else 2.0
    y_lo = float(np.nanmin(np.r_[big["ci95_low"], big["fold_enrichment"]])) if len(big) else 0.0
    ylim = (max(0.0, y_lo - 0.15), min(3.0, y_hi + 0.25))
    x = np.arange(K)
    for i, l in enumerate(lifts):
        for j, c in enumerate(clumps):
            axx = ax[i, j]
            _, obs, exp, mats = caches[c]
            d = st[(st["min_lift"] == l) & (st["clump"] == c)].reset_index(drop=True)
            inb = ~np.isnan(degree[l])
            code = np.full(len(regions), -1)
            code[inb] = pd.cut(degree[l][inb], BINS, labels=False).astype(int)
            onehot = sp.csr_matrix((np.ones(inb.sum()), (np.flatnonzero(inb), code[inb])), shape=(len(regions), K))
            e_bin = onehot.T @ exp
            for off, kind in ((-0.18, "random"), (0.18, "rotate")):
                with np.errstate(invalid="ignore", divide="ignore"):
                    nul = (mats[kind] @ onehot).toarray() / e_bin
                have = [k for k in range(K) if d.loc[k, "blocks"] > 0]
                bp = axx.boxplot([nul[:, k] for k in have], positions=x[have] + off, widths=0.32, patch_artist=True,
                                 showfliers=False, manage_ticks=False)
                for box in bp["boxes"]:
                    box.set(facecolor=NULL_COLORS[kind], edgecolor="black", linewidth=0.6)
                for med in bp["medians"]:
                    med.set(color="black")
            dd = d[d["blocks"] > 0]
            xs = x[dd.index]
            err = np.vstack([dd["fold_enrichment"] - dd["ci95_low"], dd["ci95_high"] - dd["fold_enrichment"]])
            axx.errorbar(xs, dd["fold_enrichment"], yerr=np.where(np.isfinite(err), np.clip(err, 0, None), 0), fmt="D",
                         color=RED, ms=4, capsize=2, lw=1, zorder=5)
            for xi, r in zip(xs, dd.itertuples()):
                axx.annotate(f"{fmt_p(r.p_rotate, n_draws)}\nn={r.blocks}", (xi, np.nanmax([r.fold_enrichment, r.ci95_high])),
                             xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6, color=RED)
            axx.axhline(1, color="black", lw=0.5, ls=":")
            axx.set_ylim(*ylim)
            axx.set_xticks(x, BIN_LABELS, fontsize=8)
            if i == 0:
                axx.set_title(f"clump {c / 1000:g} kb", fontsize=11)
            if j == 0:
                axx.set_ylabel(f"lift >= {l:g}\nfold enrichment", fontsize=10)
            if i == nr - 1:
                axx.set_xlabel("block degree (partner haploblocks)", fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=NULL_COLORS["random"], ec="black"),
               plt.Rectangle((0, 0), 1, 1, fc=NULL_COLORS["rotate"], ec="black"),
               plt.Line2D([], [], marker="D", color=RED, ls="-", lw=1)]
    fig.legend(handles, ["null: loci placed at random", "null: hits rotated (spacing kept)",
                         "observed fold enrichment, 95% CI (1-Mb window bootstrap); p = two-sided vs rotation; n = blocks"],
               loc="upper center", bbox_to_anchor=(0.5, 1 - 0.35 / (3.1 * nr + 1.2)), ncol=3, frameon=False, fontsize=9)
    where = tag.strip("_") or "genome-wide"
    fig.suptitle(f"{a.label}: fold enrichment of GWAS loci by haploblock degree, per minimum lift (rows) and clump "
                 f"(columns); {where}, {n_draws:,} draws per null", fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.0 / (3.1 * nr + 1.2)))
    path = pout / f"fig7_{a.label}_enrichment_by_degree{tag}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    log(f"wrote {path.name}")

    # ---- figure 8: volcano per lift at the main clump, coloured by degree bin
    bl = pd.read_csv(res / f"{a.label}_clump{a.main_clump}_blocks.tsv.gz", sep="\t").set_index("region")
    fig, ax = plt.subplots(1, len(lifts), figsize=(4.6 * len(lifts), 4.8), squeeze=False, sharey=True)
    for axx, l in zip(ax[0], lifts):
        inb = ~np.isnan(degree[l])
        b = bl.reindex(regions[inb]).assign(degree=degree[l][inb])
        b = b[b["n_loci"] > 0]
        b["lfc"] = np.log2(b["n_loci"] / b["expected_loci"])
        b["nlp"] = -np.log10(b["p"].clip(lower=1e-300))
        b["bin"] = pd.cut(b["degree"], BINS, labels=False).astype(int)
        for k in range(K):                                   # degree 0 drawn last, on top
            d = b[b["bin"] == k]
            if len(d):
                axx.scatter(d["lfc"], d["nlp"], s=8 + 2 * d["n_hits"].clip(upper=40), color=BIN_COLORS[k], alpha=0.75,
                            lw=0, label=f"{BIN_LABELS[k]} ({len(d)})", zorder=3 + (K - k))
        o = b[(b["degree"] == 0) & (b["p"] < sig_p)]
        axx.scatter(o["lfc"], o["nlp"], s=60, facecolors="none", edgecolors="black", lw=1.2, zorder=20,
                    label=f"degree 0 & p < {sig_p:g} ({len(o)})")
        for t in o.itertuples():
            g = str(getattr(t, "lead_mapped_gene", "") or t.Index)
            axx.annotate(g[:18], (t.lfc, t.nlp), xytext=(5, 2), textcoords="offset points", fontsize=7.5)
        axx.axhline(-np.log10(sig_p), color="black", ls=":", lw=0.7)
        axx.set_xlabel("log2 fold enrichment (block)")
        axx.set_title(f"lift >= {l:g}")
        axx.legend(title="block degree", frameon=False, fontsize=7, title_fontsize=8, loc="upper left")
    ax[0, 0].set_ylabel("block -log10 p (Poisson)")
    fig.suptitle(f"{a.label}: block volcano coloured by haplograph degree (clump {a.main_clump / 1000:g} kb, {where}); "
                 f"dotted line = set-aside threshold p < {sig_p:g}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = pout / f"fig8_{a.label}_volcano_by_degree{tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log(f"wrote {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
