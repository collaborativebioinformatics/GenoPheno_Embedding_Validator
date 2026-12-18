"""
Plots for height_enrichment.py. Reads only results/<label>/ (nothing is redrawn: the boxplots are the
null draws step 6 made, captured by height_enrichment.py), writes plots/<label>/.

  fig1_<label>_enrichment_by_clump.png   per clump distance: fold enrichment by protein-coding genes per block,
                                          blocks holding >= k loci; boxes = null draws, diamonds =
                                          observed with 95% CI (1-Mb window bootstrap), p vs rotation null
  fig2_<label>_same_block_pairs.png       (main clump) hit pairs sharing a block vs the nulls, and hit density by
                                          block length (why big blocks distort the rotation null)
  fig3_<label>_karyotype_clump<bp>.png    every block on its chromosome, coloured by enrichment,
                                          top blocks labelled with the catalog's mapped gene
  fig4_<label>_volcano.png                per block: enrichment vs its p-value (volcano), and the
                                          block's p-value vs its lead GWAS p-value

USAGE
  python plot_enrichment.py --label height
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sstats

from height_enrichment import BIG_BLOCK, GENE_LABELS, HERE, K_LEVELS, log

COLORS = {"random": "#9e9e9e", "rotate": "#7fb3d5"}
RED = "#c0392b"


def fmt_p(p, n):
    return f"p<{1 / (n + 1):.0e}".replace("e-0", "e-") if p <= 2 / (n + 1) else f"p={p:.2g}"


def block_label(r, width=22):
    """Catalog mapped gene of the lead SNP, else the first named protein-coding gene, else the block."""
    g = str(getattr(r, "lead_mapped_gene", "") or "")
    if not g or g == "nan":
        pcs = [x for x in str(getattr(r, "protein_coding_genes", "") or "").split(",") if x and not x.startswith("ENSG")]
        g = pcs[0] if pcs else r.region
    g = g.replace(" - ", "–").replace(", ", ",")
    return g if len(g) <= width else g[:width - 1] + "…"


def load(res, label, clumps):
    st = {c: pd.read_csv(res / f"{label}_clump{c}_stats.tsv", sep="\t").set_index("stat") for c in clumps}
    dr = {c: pd.read_csv(res / f"{label}_clump{c}_null_draws.tsv.gz", sep="\t") for c in clumps}
    bl = {c: pd.read_csv(res / f"{label}_clump{c}_blocks.tsv.gz", sep="\t") for c in clumps}
    return st, dr, bl


def boxes(ax, data, positions, color):
    bp = ax.boxplot(data, positions=positions, widths=0.32, patch_artist=True, showfliers=False, manage_ticks=False)
    for b in bp["boxes"]:
        b.set(facecolor=color, edgecolor="black", linewidth=0.8)
    for m in bp["medians"]:
        m.set(color="black")


def observed(ax, x, st, keys, n, log_y=False):
    o = st.loc[keys, "observed"].to_numpy(float)
    lo, hi = st.loc[keys, "ci95_low"].to_numpy(float), st.loc[keys, "ci95_high"].to_numpy(float)
    y = np.maximum(o, 0.6) if log_y else o
    err = np.vstack([np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)])
    err = np.where(np.isfinite(err), err, 0)
    ax.errorbar(x, y, yerr=err, fmt="D", color=RED, ms=6, capsize=3, lw=1.2, zorder=5)
    for xi, yi, k in zip(x, np.where(np.isfinite(hi), np.maximum(hi, y), y), keys):
        ax.annotate(fmt_p(st.loc[k, "p_rotate"], n), (xi, yi), textcoords="offset points", xytext=(0, 5),
                    ha="center", fontsize=7.5, color=RED)


def fig1(st, dr, clumps, label, n, out, loci):
    fig, ax = plt.subplots(2, len(clumps), figsize=(4.4 * len(clumps), 9), squeeze=False)
    for j, c in enumerate(clumps):
        d, s = dr[c], st[c]
        for row, (keys, ticks, ylab, xlab) in enumerate([
                ([f"oe_genes_{g}" for g in GENE_LABELS], GENE_LABELS, "fold enrichment\n(observed / expected loci)",
                 "protein-coding genes in block"),
                ([f"blocks_ge{k}" for k in K_LEVELS], [f">= {k}" for k in K_LEVELS],
                 f"blocks (<= {BIG_BLOCK / 1e6:g} Mb) holding >= k loci", "loci per block")]):
            a = ax[row, j]
            x = np.arange(len(keys))
            for off, null in ((-0.18, "random"), (0.18, "rotate")):
                boxes(a, [d.loc[d["null"] == null, k] for k in keys], x + off, COLORS[null])
            observed(a, x, s, keys, n, log_y=row == 1)
            a.set_xticks(x, ticks)
            a.set_ylabel(ylab)
            a.set_xlabel(xlab + ("\n(grey null ignores the clump spacing)" if row == 1 and c > 25_000 else ""))
            if row == 0:
                a.axhline(1, color="black", lw=0.6, ls=":")
                y0, y1 = a.get_ylim()
                a.set_ylim(y0, y1 + 0.1 * (y1 - y0))
            else:
                a.set_yscale("log")
                a.set_ylim(0.5, a.get_ylim()[1] * 2.5)
        ax[0, j].set_title(f"clump {c / 1000:g} kb  ({loci[c]:,} loci)")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS["random"], ec="black"),
               plt.Rectangle((0, 0), 1, 1, fc=COLORS["rotate"], ec="black"),
               plt.Line2D([], [], marker="D", color=RED, ls="-", lw=1.2)]
    fig.legend(handles, ["null: loci placed at random", "null: hits rotated (spacing kept)",
                         "observed, 95% CI (1-Mb window bootstrap); p = two-sided vs rotation null"],
               loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(f"{label}: GWAS loci on 1000G haploblocks vs random baselines ({n:,} draws per null)",
                 fontsize=13, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = out / f"fig1_{label}_enrichment_by_clump.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log(f"wrote {path.name}")


def fig2(st, dr, bl, c, label, n, out):
    s, d, b = st[c], dr[c], bl[c]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
    for a, key, title in ((ax[0], "hit_pairs", "all blocks"),
                          (ax[1], "hit_pairs_small_blocks", f"blocks <= {BIG_BLOCK / 1e6:g} Mb only")):
        bp = a.boxplot([d.loc[d["null"] == k, key] for k in ("random", "rotate")], widths=0.5,
                       patch_artist=True, showfliers=False)
        for box, k in zip(bp["boxes"], ("random", "rotate")):
            box.set(facecolor=COLORS[k], edgecolor="black")
        for m in bp["medians"]:
            m.set(color="black")
        o = s.loc[key]
        a.axhspan(o.ci95_low, o.ci95_high, color=RED, alpha=0.12, lw=0)
        a.axhline(o.observed, color=RED, lw=2, label=f"observed {o.observed:,.0f} (95% CI shaded)")
        a.set_xticks([1, 2], [f"loci at random\n{fmt_p(o.p_random, n)}", f"rotation\n{fmt_p(o.p_rotate, n)}"])
        a.set_ylabel("hit pairs sharing a haploblock")
        a.set_title(f"Same-block hit pairs: {title}")
        a.legend(frameon=False, loc="upper left", fontsize=9)
    L = (b["end"] - b["start"]).to_numpy()
    dec = pd.qcut(L, 10, labels=False)
    dens = pd.Series(b["n_hits"].to_numpy()).groupby(dec).sum() / (pd.Series(L).groupby(dec).sum() / 1e6)
    med = pd.Series(L).groupby(dec).median() / 1000
    ax[2].bar(np.arange(10), dens.to_numpy(), color="#7fb3d5", edgecolor="black")
    ax[2].axhline(b["n_hits"].sum() / (L.sum() / 1e6), color="black", ls=":", lw=1, label="genome average")
    ax[2].set_xticks(np.arange(10), [f"{m:.0f}" for m in med], rotation=45)
    ax[2].set_xlabel("block length decile (median kb)")
    ax[2].set_ylabel("GWAS hits per Mb")
    ax[2].set_title("Hit density by block length")
    ax[2].legend(frameon=False)
    big = L > BIG_BLOCK
    fig.suptitle(f"{label}: do haploblocks keep nearby GWAS hits together?", fontsize=13)
    fig.text(0.5, 0.01,
             "Hit = a catalog SNP with p < 5e-8. Hit pair = two hits inside the same haploblock (a block with n hits "
             "contributes n(n-1)/2 pairs). More pairs than the rotation null, which keeps the hits' spacing, means the "
             f"block boundaries group nearby hits beyond their clustering.\n{int(big.sum())} blocks > "
             f"{BIG_BLOCK / 1e6:g} Mb (centromeres, gaps) cover {L[big].sum() / 1e6:.0f} Mb but hold "
             f"{int(b.loc[big, 'n_hits'].sum())} hits; rotating drops whole hit clusters into them, inflating the "
             "all-blocks null (left), so the middle panel is the fair comparison.",
             ha="center", va="bottom", fontsize=9, wrap=True)
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    path = out / f"fig2_{label}_same_block_pairs.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log(f"wrote {path.name}")


def chrom_order(chroms):
    return sorted(chroms, key=lambda c: (0, int(c[3:])) if c[3:].isdigit() else (1, c))


def fig3(b, c, label, out, n_label=30):
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    r = b.copy()
    r["nlp"] = -np.log10(r["p"].clip(lower=1e-300))
    order = chrom_order(r["chrom"].unique())
    vmax = max(4.0, float(r["nlp"].max()))
    cmap, norm = plt.get_cmap("inferno_r"), matplotlib.colors.Normalize(0, vmax)
    gap, h, lvl = 1.7, 0.42, 0.42                     # row pitch, bar height, label level height
    xmax = r["end"].max() / 1e6
    fig, ax = plt.subplots(figsize=(17, 0.85 * len(order) + 1.8))
    ypos = {ch: (len(order) - 1 - i) * gap for i, ch in enumerate(order)}
    for ch in order:
        d, y = r[r["chrom"] == ch], ypos[ch]
        ax.add_patch(Rectangle((0, y - h / 2), d["end"].max() / 1e6, h, fc="white", ec="black", lw=0.6))
        rects = [Rectangle((t.start / 1e6, y - h / 2), (t.end - t.start) / 1e6, h) for t in d.itertuples()]
        cols = [cmap(norm(v)) if k > 0 else "#e6e6e6" for v, k in zip(d["nlp"], d["n_loci"])]
        ax.add_collection(PatchCollection(rects, facecolors=cols, edgecolors="none"))
        for t in d[(d["end"] - d["start"]) > BIG_BLOCK].itertuples():
            ax.add_patch(Rectangle((t.start / 1e6, y - h / 2), (t.end - t.start) / 1e6, h, fc="none",
                                   ec="#888888", hatch="////", lw=0))
        ax.text(-2, y, ch.replace("chr", ""), ha="right", va="center", fontsize=10)
    # labels: stagger up to 3 levels per chromosome so neighbours do not overlap
    # labels: blocks closer than a label's width share one label ("A (12) · B (8)"); the remaining
    # labels on a chromosome alternate between two heights so neighbours do not overlap
    mb_per_char = xmax / 135
    top = r[r["n_loci"] > 0].sort_values("p").head(n_label)
    for ch, d in top.groupby("chrom"):
        groups = []
        for t in d.sort_values("start").itertuples():
            x, text = (t.start + t.end) / 2e6, f"{block_label(t, 18)} ({t.n_loci})"
            if groups and x - groups[-1]["x"][-1] < len(text) * mb_per_char * 0.6:
                groups[-1]["x"].append(x); groups[-1]["t"].append(text)
            else:
                groups.append({"x": [x], "t": [text]})
        last_end, level = [-np.inf, -np.inf], 0
        for g in groups:
            text, xs = " · ".join(g["t"]), g["x"]
            xc, w = float(np.mean(xs)), len(" · ".join(g["t"])) * mb_per_char
            level = 0 if xc - w / 2 > last_end[0] else (1 if xc - w / 2 > last_end[1] else 1 - level)
            last_end[level] = xc + w / 2
            y = ypos[ch] + h / 2
            ty = y + 0.1 + level * lvl
            ax.text(xc, ty, text, ha="center", va="bottom", fontsize=9.5)
            for x in xs:
                ax.plot([x, x], [y, ty], color="#555555", lw=0.5)
    ax.set_xlim(-8, xmax * 1.01)
    ax.set_ylim(-gap / 2, (len(order) - 1) * gap + gap * 0.85)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("position (Mb, GRCh38)")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.02, pad=0.01)
    cb.set_label("block enrichment, -log10 p (loci vs length, Poisson)")
    gene_src = "GWAS Catalog mapped gene of the lead SNP" if "lead_mapped_gene" in r else "first protein-coding gene"
    ax.set_title(f"{label}: GWAS loci per haploblock (clump {c / 1000:g} kb). Grey = no locus, hatched = block > "
                 f"{BIG_BLOCK / 1e6:g} Mb. Labels: top {n_label} blocks, {gene_src} (loci); "
                 f"{int((r['q'] < 0.05).sum())} block(s) at q < 0.05", fontsize=10.5)
    fig.tight_layout()
    path = out / f"fig3_{label}_karyotype_clump{c}.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    log(f"wrote {path.name}")


def fig4(bl, clumps, c0, sig_p, label, out, n_label=6):
    """First panel: volcano of blocks at the main clump, with the set-aside blocks (p < sig_p) outlined.
    Others: each block's enrichment p-value against the strongest GWAS p-value inside it, per clump
    distance (does block enrichment just track strong associations, i.e. many reported SNPs at one
    strong locus?)."""
    n = len(clumps)
    ncol = int(np.ceil((n + 1) / 2)) if n > 3 else n + 1
    nrow = int(np.ceil((n + 1) / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 5.2 * nrow), squeeze=False)
    ax = ax.ravel()
    for a in ax[n + 1:]:
        a.axis("off")
    prep = {}
    for c in clumps:
        b = bl[c][bl[c]["n_loci"] > 0].copy()
        b["lfc"] = np.log2(b["n_loci"] / b["expected_loci"])
        b["nlp"] = -np.log10(b["p"].clip(lower=1e-300))
        b["gwas_nlp"] = -np.log10(b["lead_p"].clip(lower=1e-300))
        prep[c] = b
    b = prep[c0]
    R = len(bl[c0])
    a = ax[0]
    sc = a.scatter(b["lfc"], b["nlp"], c=np.minimum(b["gwas_nlp"], 100), cmap="viridis",
                   s=6 + 3 * b["n_hits"].clip(upper=40), alpha=0.7, lw=0)
    sig = bl[c0]["p"][bl[c0]["q"] < 0.05]
    if len(sig):
        a.axhline(-np.log10(sig.max()), color=RED, ls="--", lw=0.8, label="BH q = 0.05")
    a.axhline(-np.log10(0.05 / R), color="black", ls=":", lw=0.8, label=f"Bonferroni ({R:,} blocks)")
    aside = b[b["p"] < sig_p]
    a.scatter(aside["lfc"], aside["nlp"], s=6 + 3 * aside["n_hits"].clip(upper=40), facecolors="none",
              edgecolors=RED, lw=1.1, label=f"set aside: p < {sig_p:g} ({len(aside)} blocks)")
    for i, t in enumerate(b.sort_values("p").head(n_label).itertuples()):
        a.annotate(block_label(t, 16), (t.lfc, t.nlp), xytext=(6 if i % 2 == 0 else -6, 0), textcoords="offset points",
                   ha="left" if i % 2 == 0 else "right", va="center", fontsize=8)
    a.set_xlabel("log2 fold enrichment (observed / expected loci)")
    a.set_ylabel("block -log10 p (Poisson, loci vs length)")
    a.set_title(f"Volcano, clump {c0 / 1000:g} kb ({len(b):,} blocks with >= 1 locus)")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    fig.colorbar(sc, ax=a, label="lead GWAS -log10 p (capped at 100)", fraction=0.05)
    for a, c in zip(ax[1:], clumps):
        b = prep[c]
        rho, pr = sstats.spearmanr(b["gwas_nlp"], b["nlp"])
        a.scatter(b["gwas_nlp"], b["nlp"], s=5, alpha=0.35, color="#34495e", lw=0)
        bins = pd.qcut(b["gwas_nlp"].rank(method="first"), 10, labels=False)
        g = b.groupby(bins).agg(x=("gwas_nlp", "median"), y=("nlp", "mean"))
        a.plot(g["x"], g["y"], "-o", color=RED, ms=4, lw=1.5, label="mean per GWAS-p decile")
        a.set_xscale("symlog", linthresh=10)
        a.set_xlabel("lead GWAS -log10 p in block (catalog caps some at 300)")
        a.set_ylabel("block -log10 p (Poisson)")
        a.set_title(f"clump {c / 1000:g} kb: Spearman rho = {rho:.2f} (p = {pr:.1g})")
        a.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"{label}: block enrichment vs significance (left; size = hits in block) and vs the strongest GWAS "
                 "association in the block (right)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = out / f"fig4_{label}_volcano.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log(f"wrote {path.name}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="height")
    ap.add_argument("--results", default=str(HERE / "results"), help="parent folder of <label>/")
    ap.add_argument("--plots", default=str(HERE / "plots"), help="parent folder; output in <plots>/<label>/")
    ap.add_argument("--main-clump", type=int,
                    help="clump distance for figures 2-3 and the volcano (default: 47000 if run, else the smallest)")
    a = ap.parse_args(argv)
    res, out = Path(a.results) / a.label, Path(a.plots) / a.label
    if not res.exists():
        sys.exit(f"{res} not found - run height_enrichment.py first")
    out.mkdir(parents=True, exist_ok=True)
    summ = json.load(open(res / f"{a.label}_summary.json"))
    clumps = sorted(int(c) for c in summ["by_clump"])
    n = int(summ["permutations"])
    log(f"plot_enrichment [{a.label}]: {res} -> {out}; clumps {clumps}, {n:,} null draws each (from the enrichment run)")
    st, dr, bl = load(res, a.label, clumps)
    kc = a.main_clump or (47_000 if 47_000 in clumps else clumps[0])
    if kc not in clumps:
        sys.exit(f"--main-clump {kc} was not run; available: {clumps}")
    fig1(st, dr, clumps, a.label, n, out, {c: summ['by_clump'][str(c)]['step6']['loci'] for c in clumps})
    fig2(st, dr, bl, kc, a.label, n, out)
    fig3(bl[kc], kc, a.label, out)
    fig4(bl, clumps, kc, float(summ.get("sig_p", 1e-3)), a.label, out)
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
