"""
GWAS enrichment on the 1000G haploblock boundaries (no graph / model needed). Any trait; height first.

Runs step 6's `gwas_enrichment` task (part1_haplograph/6_validate_evo2.py) unchanged, but feeds it the
haploblocks from analysis/haploblock-boundaries/haploblock_boundaries.bed instead of a step-2 graph.
While step 6 draws its two nulls, every draw is captured and replayed here, so all extra statistics
(and the plots) use exactly the permutations behind step 6's numbers. Nothing is redrawn later.
  random  each locus (lead + its hits) moved to a uniform random place on its chromosome
  rotate  all hits of a chromosome shifted by one random offset: their spacing / clustering is kept

Extra outputs beyond step 6:
  1. physical mapping: every GWAS SNP -> its haploblock and clumped locus
  2. per block: gene content (block_genes_summary.tsv, prolm-cv-embeddings branch), the catalog's
     mapped / reported gene of the lead SNP, null mean loci and empirical p (both nulls)
  3. pooled statistics with 95% CIs (bootstrap over 1-Mb windows) and empirical p-values: fold enrichment (observed / expected loci) by
     protein-coding genes per block, blocks holding >= k loci, hit pairs sharing a block

The test is run at several clump distances (LD sensitivity).

INPUT
  --gwas     <workdir>/gwas/<label>.tsv from 5_download_gwas.py (GRCh38)
  --catalog  catalog zip for gene names (default: the one 5_download_gwas.py cached next to --gwas)
  --bed      haploblock BED3 (default: ../haploblock-boundaries/haploblock_boundaries.bed)
  --genes    block_genes_summary.tsv (default: data/block_genes_summary.tsv)

OUTPUT (results/<label>/; label = GWAS file name, e.g. height)
  <label>_snp_to_haploblock.tsv                SNP, CHR, POS, P, is_hit, locus_lead, block_id
  gwas_enrichment_<label>_clump<bp>_regions.csv.gz   step 6's per-block table
  <label>_clump<bp>_blocks.tsv.gz              step 6 table + genes + catalog genes + per-block null results
  <label>_clump<bp>_stats.tsv                  pooled statistics: observed, 95% CI, null quantiles, p-values
  <label>_clump<bp>_null_draws.tsv.gz          every null draw (the plots' boxplots)
  <label>_clump<bp>_null_block_loci.npz        loci per block in every null draw (sparse; graph_degree.py groups them)
  <label>_summary.json, <label>_report.md

USAGE
  python 5_download_gwas.py --trait "^body height$" --label height       # in part1_haplograph/
  python height_enrichment.py --gwas ../../part1_haplograph/haplograph/gwas/height.tsv
  python plot_enrichment.py --label height
  python height_enrichment.py --test                                     # planted hits, no network
"""
import argparse
import importlib
import json
import re
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats as sstats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "part1_haplograph"))
v6 = importlib.import_module("6_validate_evo2")          # reuse step 6 exactly

DEFAULT_BED = REPO / "analysis" / "haploblock-boundaries" / "haploblock_boundaries.bed"
DEFAULT_GENES = HERE / "data" / "block_genes_summary.tsv"
GENE_BINS = [-1, 0, 1, 3, 10, np.inf]
GENE_LABELS = ["0", "1", "2-3", "4-10", ">10"]
K_LEVELS = [2, 3, 5]
BIG_BLOCK = 2_000_000                   # blocks longer than this are centromeres / assembly gaps
WINDOW = 1_000_000                      # bootstrap unit
T0 = time.time()


def log(msg):
    """Timestamped progress line with elapsed time, flushed so it shows up in redirected logs."""
    el = time.time() - T0
    print(f"[{time.strftime('%H:%M:%S')} +{int(el // 60):02d}:{int(el % 60):02d}] {msg}", flush=True)


def read_bed(path, chroms=None):
    reg = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "start", "end"])
    if chroms:
        reg = reg[reg["chrom"].isin(chroms)]
    reg["region"] = reg["chrom"] + "_" + reg["start"].astype(str) + "_" + reg["end"].astype(str)
    return reg[["region", "chrom", "start", "end"]].reset_index(drop=True)


# ---- replaying step 6's null draws -------------------------------------------

def step6_layout(gwas, reg, pvalue, clump):
    """Step 6's internal hit table (same filtering, order, clumping and boundary rule), so that
    the random numbers it draws can be turned into the same moved positions here."""
    snps, _, _ = v6.read_gwas(str(gwas))
    rc = reg["chrom"].to_numpy()
    starts, ends = reg["start"].to_numpy(np.int64), reg["end"].to_numpy(np.int64)
    ends = ends - (pd.MultiIndex.from_arrays([rc, ends]).isin(pd.MultiIndex.from_arrays([rc, starts]))
                   & (ends > starts)).astype(np.int64)
    snps = snps[snps["chrom"].isin(set(rc))].reset_index(drop=True)
    hit = (snps["p"] < pvalue).to_numpy()
    s_chrom, s_pos = snps["chrom"].to_numpy(), snps["pos"].to_numpy()
    span = reg.assign(s=starts, e=ends).groupby("chrom").agg(lo=("s", "min"), hi=("e", "max"))
    lo, hi = span.loc[s_chrom, "lo"].to_numpy(), span.loc[s_chrom, "hi"].to_numpy()
    in_span = (s_pos >= lo) & (s_pos <= hi)
    o = np.lexsort((s_pos, s_chrom))
    order = o[in_span[o]]
    snps, hit, s_chrom, s_pos, lo, hi = (snps.iloc[order].reset_index(drop=True), hit[order], s_chrom[order],
                                         s_pos[order], lo[order], hi[order])
    M = len(snps)
    group = v6.clump_hits(s_chrom, s_pos, snps["p"].to_numpy(), hit, clump)
    locus = group == np.arange(M)
    rate = (pd.Series(locus).groupby(s_chrom).sum() / (span["hi"] - span["lo"] + 1)).reindex(span.index).fillna(0)
    h = np.where(hit)[0]
    ccode, _ = pd.factorize(s_chrom[h])
    gcode, _ = pd.factorize(group[h])
    return SimpleNamespace(rc=rc, starts=starts, ends=ends, hc=s_chrom[h], hpos=s_pos[h], hloc=locus[h],
                           hlo=lo[h], L=(hi - lo + 1)[h], ccode=ccode, gcode=gcode, n_loci=int(locus.sum()),
                           expected=(ends - starts + 1) * rate.loc[rc].to_numpy())


class Replay:
    """Turns each null draw of step 6 into block counts and the pooled statistics."""

    def __init__(self, lay, reg, gbin, small):
        self.lay, self.R, self.gbin, self.small = lay, len(reg), gbin, small
        self.exp_bin = np.bincount(gbin, weights=lay.expected, minlength=len(GENE_LABELS))
        self.obs_hits, self.obs_loci = self.count(lay.hpos)
        self.obs = self.summarize(self.obs_hits, self.obs_loci)
        self.rows = []
        self.ge = {k: np.zeros(self.R, np.int64) for k in ("random", "rotate")}
        self.tot = {k: np.zeros(self.R, np.float64) for k in ("random", "rotate")}
        self.cache = {k: ([], []) for k in ("random", "rotate")}     # per draw: blocks with loci, counts

    def count(self, pos):
        L = self.lay
        sj, rj = v6.region_pairs(L.rc, L.starts, L.ends, L.hc, pos)
        return (np.bincount(rj, minlength=self.R),
                np.bincount(rj, weights=L.hloc[sj], minlength=self.R).astype(np.int64))

    def summarize(self, nh, nl):
        p = sstats.poisson.sf(nl - 1, np.maximum(self.lay.expected, 1e-300))
        d = {"blocks_q05": int((v6.bh(p) < 0.05).sum())}
        oe = np.bincount(self.gbin, weights=nl, minlength=len(GENE_LABELS)) / self.exp_bin
        d.update({f"oe_genes_{g}": float(v) for g, v in zip(GENE_LABELS, oe)})
        d.update({f"blocks_ge{k}": int((nl[self.small] >= k).sum()) for k in K_LEVELS})
        d["hit_pairs"] = int((nh * (nh - 1) // 2).sum())
        d["hit_pairs_small_blocks"] = int((nh[self.small] * (nh[self.small] - 1) // 2).sum())
        return d

    def __call__(self, kind, u):
        L = self.lay
        code = L.gcode if kind == "random" else L.ccode
        nh, nl = self.count(L.hlo + (L.hpos - L.hlo + (u[code] * L.L).astype(np.int64)) % L.L)
        self.rows.append({"null": kind, "draw": len(self.rows) // 2, **self.summarize(nh, nl)})
        self.ge[kind] += nl >= self.obs_loci
        self.tot[kind] += nl
        nz = np.flatnonzero(nl)
        self.cache[kind][0].append(nz.astype(np.int32))
        self.cache[kind][1].append(nl[nz].astype(np.uint16))

    def save_cache(self, path, regions):
        """Loci per block in every null draw (sparse draws x blocks), so later analyses can group the
        blocks any way (e.g. by graph degree) on exactly these draws."""
        arrays = {"regions": np.asarray(regions).astype(str), "observed": self.obs_loci.astype(np.uint16),
                  "expected": self.lay.expected}
        for k, (idx, cnt) in self.cache.items():
            arrays[f"{k}_indptr"] = np.r_[0, np.cumsum([len(i) for i in idx])].astype(np.int64)
            arrays[f"{k}_indices"] = np.concatenate(idx) if idx else np.zeros(0, np.int32)
            arrays[f"{k}_data"] = np.concatenate(cnt) if cnt else np.zeros(0, np.uint16)
        np.savez_compressed(path, **arrays)


class CapturingRNG:
    """Stands in for step 6's random generator: draws from the seeded generator as usual, logs
    progress, and hands every draw to the replay. Step 6 draws twice per permutation (random, rotate)."""

    def __init__(self, seed, permutations, what, replay):
        self.rng, self.n, self.what, self.replay, self.calls = np.random.default_rng(seed), permutations, what, replay, 0
        self.step = max(1, permutations // 10)

    def random(self, *a, **k):
        u = self.rng.random(*a, **k)
        self.replay("random" if self.calls % 2 == 0 else "rotate", u)
        self.calls += 1
        if self.calls % 2 == 0 and (self.calls // 2) % self.step == 0:
            log(f"  {self.what}: permutation {self.calls // 2:,}/{self.n:,}")
        return u

    def __getattr__(self, name):
        return getattr(self.rng, name)


def make_ctx(reg, out_dir, rng):
    used = {}

    def out(name):                                  # same naming rule as step 6's Context.out
        n = used[name] = used.get(name, 0) + 1
        if n > 1:
            stem, _, ext = name.partition(".")
            name = f"{stem}_{n}.{ext}"
        return str(out_dir / name)
    return SimpleNamespace(graph=SimpleNamespace(regions=reg), out=out, rng=rng)


# ---- pooled statistics -----------------------------------------------------

def emp_p(null, obs):
    """Two-sided empirical p-value: 2 x the smaller tail, (1 + count) / (1 + n)."""
    n = len(null)
    hi = (1 + (null >= obs).sum()) / (1 + n)
    lo = (1 + (null <= obs).sum()) / (1 + n)
    return min(1.0, 2 * min(hi, lo))


def bootstrap_ci(reg, rp, gbin, small, n_boot, rng):
    """95% CIs of the observed statistics, resampling 1-Mb windows (keeps local LD / clustering)."""
    win = pd.factorize(reg["chrom"] + ":" + (reg["start"] // WINDOW).astype(str))[0]
    W = win.max() + 1
    sums = lambda x: np.bincount(win, weights=x, minlength=W)
    nl, nh = rp.obs_loci, rp.obs_hits
    cols = {f"o_{g}": sums(nl * (gbin == i)) for i, g in enumerate(GENE_LABELS)}
    cols.update({f"e_{g}": sums(rp.lay.expected * (gbin == i)) for i, g in enumerate(GENE_LABELS)})
    cols.update({f"blocks_ge{k}": sums((nl >= k) & small) for k in K_LEVELS})
    cols["hit_pairs"] = sums(nh * (nh - 1) // 2)
    cols["hit_pairs_small_blocks"] = sums(nh * (nh - 1) // 2 * small)
    T = pd.DataFrame(cols).to_numpy()
    names = list(cols)
    idx = rng.integers(0, W, size=(n_boot, W))
    boot = np.stack([np.bincount(i, minlength=W) for i in idx]) @ T
    out = {}
    for g in GENE_LABELS:
        with np.errstate(invalid="ignore", divide="ignore"):
            r = boot[:, names.index(f"o_{g}")] / boot[:, names.index(f"e_{g}")]
        out[f"oe_genes_{g}"] = np.nanpercentile(r, [2.5, 97.5])
    for k in [f"blocks_ge{k}" for k in K_LEVELS] + ["hit_pairs", "hit_pairs_small_blocks"]:
        out[k] = np.percentile(boot[:, names.index(k)], [2.5, 97.5])
    return out


def stats_table(rp, draws, ci):
    rows = []
    for k, obs in rp.obs.items():
        row = {"stat": k, "observed": obs, "ci95_low": ci.get(k, [np.nan])[0], "ci95_high": ci.get(k, [np.nan, np.nan])[1]}
        for kind in ("random", "rotate"):
            x = draws.loc[draws["null"] == kind, k].to_numpy(np.float64)
            row.update({f"{kind}_median": np.median(x), f"{kind}_q025": np.quantile(x, 0.025),
                        f"{kind}_q975": np.quantile(x, 0.975), f"p_{kind}": emp_p(x, obs)})
        rows.append(row)
    return pd.DataFrame(rows)


# ---- catalog gene names ------------------------------------------------------

def catalog_genes(catalog, snps):
    """MAPPED_GENE and REPORTED GENE(S) of each SNP from the catalog zip (lowest-p row per SNP)."""
    keep = []
    with zipfile.ZipFile(catalog) as z:
        with z.open([n for n in z.namelist() if not n.endswith("/")][0]) as fh:
            for df in pd.read_csv(fh, sep="\t", dtype=str, chunksize=200_000,
                                  usecols=["SNPS", "MAPPED_GENE", "REPORTED GENE(S)", "P-VALUE"]):
                keep.append(df[df["SNPS"].isin(snps)])
    df = pd.concat(keep)
    df["P"] = pd.to_numeric(df["P-VALUE"], errors="coerce")
    df = df.sort_values("P").drop_duplicates("SNPS").set_index("SNPS")
    return df["MAPPED_GENE"].fillna(""), df["REPORTED GENE(S)"].fillna("")


# ---- self-test ---------------------------------------------------------------

def planted_test(work):
    """GWAS file on the real chr21/22 blocks: 60 random hits per chromosome + 12 hits in one block."""
    reg = read_bed(DEFAULT_BED, ["chr21", "chr22"])
    rng = np.random.default_rng(1)
    rows = []
    for c in ("chr21", "chr22"):
        r = reg[reg["chrom"] == c]
        rows += [(c, int(p), 10 ** -rng.uniform(8, 30)) for p in rng.integers(r["start"].min(), r["end"].max(), 60)]
    big = reg[reg["chrom"] == "chr21"].assign(L=reg["end"] - reg["start"]).sort_values("L").iloc[-1]
    rows += [(big.chrom, int(p), 1e-12) for p in np.linspace(big.start + 1000, big.end - 1000, 12)]
    df = pd.DataFrame(rows, columns=["CHR", "POS", "P"]).assign(SNP=lambda d: [f"rs{i}" for i in range(len(d))])
    work.mkdir(parents=True, exist_ok=True)
    path = work / "planted.tsv"
    df.to_csv(path, sep="\t", index=False)
    return path, big.region, ["chr21", "chr22"]


# ---- main --------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gwas")
    ap.add_argument("--label", help="trait label for file names / folders (default: GWAS file name)")
    ap.add_argument("--catalog", help="GWAS Catalog zip for gene names (default: <gwas dir>/catalog/*.zip)")
    ap.add_argument("--bed", default=str(DEFAULT_BED))
    ap.add_argument("--genes", default=str(DEFAULT_GENES))
    ap.add_argument("--results", default=str(HERE / "results"), help="parent folder; output in <results>/<label>/")
    ap.add_argument("--pvalue", type=float, default=5e-8)
    ap.add_argument("--clumps", default="25000,47000,50000,100000,250000,1000000",
                    help="clump distances (bp); runs add to earlier ones in the same folder when the settings match")
    ap.add_argument("--sig-p", type=float, default=1e-2,
                    help="blocks with Poisson p below this are set aside in <label>_clump<bp>_significant_blocks.tsv")
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args(argv)

    chroms, planted = None, None
    if a.test:
        a.results = str(HERE / "results_selftest")
        a.gwas, planted, chroms = planted_test(Path(a.results))
        a.label, a.permutations, a.bootstrap, a.clumps = "planted", 200, 200, "500,25000"
    if not a.gwas:
        ap.error("--gwas is required (or --test)")
    label = a.label or re.sub(r"(\.gz|\.zip|\.tsv|\.txt|\.csv)+$", "", Path(a.gwas).name)
    out = Path(a.results) / label
    out.mkdir(parents=True, exist_ok=True)
    clumps = [int(c) for c in a.clumps.split(",")]
    side = Path(re.sub(r"\.tsv$", ".json", str(a.gwas)))
    trait_info = json.load(open(side)) if side.exists() and side != Path(a.gwas) else {}
    log(f"enrichment [{label}]: gwas={a.gwas} clumps={clumps} permutations={a.permutations:,} "
        f"bootstrap={a.bootstrap:,} seed={a.seed} -> {out}")
    if trait_info:
        log(f"trait filter from step 5: trait={trait_info.get('trait')!r} ids={trait_info.get('trait_ids')} "
            f"({trait_info.get('studies')} studies, catalog {trait_info.get('catalog_file_date')})")

    reg = read_bed(a.bed, chroms)
    L_block = (reg["end"] - reg["start"]).to_numpy()
    small = L_block <= BIG_BLOCK
    log(f"read {len(reg):,} haploblocks on {reg['chrom'].nunique()} chromosomes "
        f"({int((~small).sum())} > {BIG_BLOCK / 1e6:g} Mb) from {a.bed}")
    genes = pd.read_csv(a.genes, sep="\t").set_index("block_id") if Path(a.genes).exists() else None
    if genes is None:
        log(f"WARNING: no gene annotations at {a.genes}; gene-content statistics use one bin")
        n_pc = np.zeros(len(reg))
    else:
        n_pc = genes["n_protein_coding"].reindex(reg["region"]).fillna(0).to_numpy()
        log(f"gene annotations for {int(genes.index.isin(reg['region']).sum()):,} blocks")
    gbin = pd.cut(n_pc, GENE_BINS, labels=False).astype(int)

    log("mapping GWAS SNPs to haploblocks")
    lay0 = step6_layout(a.gwas, reg, a.pvalue, clumps[0])
    snps, _, _ = v6.read_gwas(str(a.gwas))
    snps = snps.sort_values(["chrom", "pos"]).reset_index(drop=True)
    si, ri = v6.region_pairs(lay0.rc, lay0.starts, lay0.ends, snps["chrom"].to_numpy(), snps["pos"].to_numpy())
    block = pd.Series(reg["region"].to_numpy()[ri], index=si).groupby(level=0).first()
    hit = (snps["p"] < a.pvalue).to_numpy()
    lead = v6.clump_hits(snps["chrom"].to_numpy(), snps["pos"].to_numpy(), snps["p"].to_numpy(), hit, clumps[0])
    mapping = pd.DataFrame({"SNP": snps["snp"], "CHR": snps["chrom"], "POS": snps["pos"], "P": snps["p"],
                            "is_hit": hit,
                            "locus_lead": np.where(lead >= 0, snps["snp"].to_numpy()[np.maximum(lead, 0)], ""),
                            "block_id": block.reindex(np.arange(len(snps))).fillna("").to_numpy()})
    mapping.to_csv(out / f"{label}_snp_to_haploblock.tsv", sep="\t", index=False)
    n_out = int((mapping["is_hit"] & (mapping["block_id"] == "")).sum())
    log(f"{len(mapping):,} SNPs, {int(hit.sum()):,} hits (p < {a.pvalue:g}); {n_out:,} hits outside every block "
        f"-> {label}_snp_to_haploblock.tsv")

    catalog = a.catalog or next(iter(sorted((Path(a.gwas).parent / "catalog").glob("*.zip"))), None)
    mapped = reported = None
    if catalog and Path(catalog).exists():
        log(f"reading catalog gene names from {catalog}")
        mapped, reported = catalog_genes(catalog, set(mapping["SNP"]))
        log(f"catalog genes for {len(mapped):,} of {len(mapping):,} SNPs")
    else:
        log("no catalog zip found; blocks are labelled with GENCODE genes only")

    summary = {"label": label, "trait": trait_info, "gwas": str(a.gwas), "bed": str(a.bed), "pvalue": a.pvalue,
               "haploblocks": len(reg), "snps": len(mapping), "hits": int(hit.sum()),
               "hits_not_in_a_haploblock": n_out, "permutations": a.permutations, "bootstrap": a.bootstrap,
               "seed": a.seed, "sig_p": a.sig_p, "by_clump": {}}
    old_path = out / f"{label}_summary.json"
    if old_path.exists():                            # keep earlier clump distances run with the same settings
        old = json.load(open(old_path))
        same = all(old.get(k) == summary[k] for k in ("gwas", "bed", "pvalue", "permutations", "bootstrap", "seed",
                                                         "hits"))
        kept = sorted(int(c) for c in old.get("by_clump", {}) if int(c) not in clumps and "notes" in old["by_clump"][c])
        if same:
            summary["by_clump"] = {int(c): v for c, v in old["by_clump"].items() if int(c) in kept}
            if kept:
                log(f"keeping earlier results for clumps {kept} (same settings)")
        elif old.get("by_clump"):
            log("earlier results in this folder used other settings; their clumps are dropped from the summary")
    brng = np.random.default_rng(a.seed + 1)

    for i, clump in enumerate(clumps, 1):
        tag = f"[{i}/{len(clumps)}] clump {clump:,} bp"
        log(f"{tag}: step-6 gwas_enrichment ({a.permutations:,} permutations x 2 nulls, replayed here)")
        t = time.time()
        lay = step6_layout(a.gwas, reg, a.pvalue, clump)
        rp = Replay(lay, reg, gbin, small)
        ctx = make_ctx(reg, out, CapturingRNG(a.seed, a.permutations, f"clump {clump:,}", rp))
        res = v6.gwas_enrichment(ctx, gwas=str(a.gwas), pvalue=a.pvalue, clump=str(clump),
                                 permutations=a.permutations, label=f"{label}_clump{clump}")
        s = res["summary"]
        s.pop("gwas_file", None)
        if s["file_type"] != "hits only":
            raise SystemExit("replay supports hit lists only (step 6 treated this file as summary statistics)")
        draws = pd.DataFrame(rp.rows)

        # the replay must reproduce step 6's own numbers, or the extra statistics are not the same draws
        regions6 = pd.read_csv(res["files"][0])
        checks = {"expected loci per block": np.allclose(regions6["expected_loci"], lay.expected, rtol=1e-5),
                  "observed loci per block": np.array_equal(regions6["n_loci"].to_numpy(), rp.obs_loci),
                  "loci": s["loci"] == lay.n_loci}
        if a.permutations:
            mean = lambda k, n: round(float(draws.loc[draws["null"] == n, k].mean()), 2)
            checks.update({
                "random-null calls": abs(mean("blocks_q05", "random") - s["regions_q<0.05_by_chance"]) < 0.006,
                "rotation calls": abs(mean("blocks_q05", "rotate") - s["regions_q<0.05_under_rotation"]) < 0.006,
                "rotation pairs": abs(mean("hit_pairs", "rotate") - s["hit_pairs_same_haploblock_under_rotation"]) < 0.006})
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            raise SystemExit(f"replay does not match step 6 ({', '.join(bad)}); was 6_validate_evo2.py changed?")
        log(f"{tag}: step 6 done in {time.time() - t:.0f} s; replay matches step 6 ({len(checks)} checks)")

        ci = bootstrap_ci(reg, rp, gbin, small, a.bootstrap, brng)
        st = stats_table(rp, draws, ci)
        st.to_csv(out / f"{label}_clump{clump}_stats.tsv", sep="\t", index=False, float_format="%.6g")
        draws.to_csv(out / f"{label}_clump{clump}_null_draws.tsv.gz", sep="\t", index=False, float_format="%.6g")
        rp.save_cache(out / f"{label}_clump{clump}_null_block_loci.npz", reg["region"].to_numpy())

        b = regions6.copy()
        if genes is not None:
            g = genes.reindex(b["region"])
            b["n_genes"] = g["n_genes"].fillna(0).astype(int).to_numpy()
            b["n_protein_coding"] = g["n_protein_coding"].fillna(0).astype(int).to_numpy()
            b["protein_coding_genes"] = g["protein_coding_genes"].fillna("").to_numpy()
        if mapped is not None:
            b["lead_mapped_gene"] = b["lead_snp"].map(mapped).fillna("")
            b["lead_reported_genes"] = b["lead_snp"].map(reported).fillna("")
        n = max(a.permutations, 1)
        for kind in ("random", "rotate"):
            b[f"null_mean_loci_{kind}"] = rp.tot[kind] / n
            b[f"p_emp_{kind}"] = (1 + rp.ge[kind]) / (1 + a.permutations)
        b.sort_values("p").to_csv(out / f"{label}_clump{clump}_blocks.tsv.gz", sep="\t", index=False,
                                  float_format="%.6g")

        stt = st.set_index("stat")
        log(f"{tag}: {s['loci']:,} loci; {s['regions_enriched_q<0.05']} blocks q < 0.05 (random {s['regions_q<0.05_by_chance']}, "
            f"rotation {s['regions_q<0.05_under_rotation']}); blocks >= 5 loci {stt.loc['blocks_ge5', 'observed']:.0f} "
            f"(rotation median {stt.loc['blocks_ge5', 'rotate_median']:.0f}, p = {stt.loc['blocks_ge5', 'p_rotate']:.3g})")
        log(f"{tag}: fold enrichment by protein-coding genes " + ", ".join(
            f"{g}: {stt.loc[f'oe_genes_{g}', 'observed']:.2f}" for g in GENE_LABELS))
        sig = b[b["p"] < a.sig_p].sort_values("p")
        cols = [c for c in ["region", "chrom", "start", "end", "n_hits", "n_loci", "expected_loci", "fold", "p", "q",
                            "p_emp_random", "p_emp_rotate", "lead_snp", "lead_p", "lead_mapped_gene",
                            "lead_reported_genes", "n_protein_coding", "protein_coding_genes"] if c in sig]
        sig[cols].to_csv(out / f"{label}_clump{clump}_significant_blocks.tsv", sep="\t", index=False, float_format="%.6g")
        log(f"{tag}: {len(sig)} blocks with Poisson p < {a.sig_p:g} set aside -> {label}_clump{clump}_significant_blocks.tsv")
        summary["by_clump"][clump] = {"step6": s, "notes": res["notes"], "n_significant_blocks": len(sig),
                                      "stats": st.set_index("stat").to_dict("index")}

    if planted:
        s0 = summary["by_clump"][clumps[0]]["step6"]
        ok = s0["top_region"] == planted and s0["regions_enriched_q<0.05"] >= 1
        summary["selftest"] = {"planted_block": planted, "top_region": s0["top_region"], "passed": bool(ok)}
        log(f"self-test {'passed' if ok else 'FAILED'}: planted {planted}, top {s0['top_region']}")
    summary["by_clump"] = dict(sorted(summary["by_clump"].items()))
    report = [f"# GWAS enrichment on haploblocks: {label}", "",
              f"Trait filter: `{trait_info.get('trait') or trait_info.get('trait_ids') or label}`. "
              f"{summary['hits']:,} hits (p < {a.pvalue:g}) on {len(reg):,} haploblocks; "
              f"{n_out:,} hits fall outside every haploblock.", "",
              "Nulls: *random* = each locus placed at random on its chromosome; *rotate* = all hits of a "
              "chromosome shifted together (spacing kept). CIs: bootstrap over 1-Mb windows. "
              "p: two-sided empirical.", ""]
    for clump, e in summary["by_clump"].items():
        show = pd.DataFrame.from_dict(e["stats"], orient="index").rename_axis("stat").reset_index()
        show["observed"] = show.apply(lambda r: f"{r.observed:,.3g} [{r.ci95_low:,.3g}, {r.ci95_high:,.3g}]", axis=1)
        report += [f"## clump = {int(clump):,} bp", "", "Step 6:", ""] + [f"- {x}" for x in e["notes"]] + [
            f"- {e.get('n_significant_blocks', 0)} blocks with Poisson p < {a.sig_p:g} "
            f"(`{label}_clump{clump}_significant_blocks.tsv`)",
            "", "Pooled statistics (observed [95% CI] vs null medians):", "",
            show[["stat", "observed", "random_median", "p_random", "rotate_median", "p_rotate"]]
            .to_markdown(index=False, floatfmt=".3g"), ""]
    json.dump(summary, open(out / f"{label}_summary.json", "w"), indent=2, default=str)
    (out / f"{label}_report.md").write_text("\n".join(report) + "\n")
    log(f"wrote {out}/{label}_report.md and {label}_summary.json")
    return 0 if not planted or summary["selftest"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
