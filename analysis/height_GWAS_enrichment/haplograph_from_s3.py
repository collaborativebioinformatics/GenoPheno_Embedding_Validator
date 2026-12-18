"""
Rebuild step 1's raw haplograph files from the public S3 bucket s3://haploblocks, which has the
per-haplotype cluster hashes (haploblock_hashes/1000G/<chrom>/) but not the haplograph folder
(nodes.csv.gz, edge files) that data.haploblocks.org serves.

For every haploblock file <chrom>_individual_hashes_<start>-<end>.tsv (one row per haplotype; the last
20 bits of HASH are the cluster index, node <region>_cluster<index + 1>, exactly as step 1 decodes
them) this writes, per chromosome:
  raw/<chrom>/haplotypes.csv.gz   step 1's --haplotypes table: haplotype x haploblock -> cluster number
  raw/<chrom>/nodes.csv.gz        id, high_dim_edge, one 0/1 column per individual (carries the cluster
                                  on either haplotype), i.e. the haplograph's node table
and once:
  raw/pedigree.txt                1000 Genomes pedigree (step 1 reads it for related pairs)
  raw/phenotypes_real.csv         population / superpopulation from that pedigree (step 1 stratifies with it)

Step 1 then finds everything in place (it skips files that exist) and step 2 builds the edges itself
from the haplotypes (--lift haplotype: same-haplotype co-occurrence, the pipeline's default), so no
edge file is needed. Files are streamed: only the 20-bit cluster index is kept, nothing per block is
stored. MD5s are checked against haploblock_hashes/1000G/all_chr_tsv_webserver.md5 when it exists.

USAGE
  python haplograph_from_s3.py --chroms chr21 --list-only      # files and sizes, no download
  python haplograph_from_s3.py --chroms chr21                  # -> part1_haplograph/haplograph/raw/chr21/
  python haplograph_from_s3.py --test                          # synthetic hash files, no network
"""
import argparse
import gzip
import hashlib
import io
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from height_enrichment import HERE, REPO, log

BUCKET_URL = "https://haploblocks.s3.amazonaws.com"
PREFIX = "haploblock_hashes/1000G"
MD5_KEY = f"{PREFIX}/all_chr_tsv_webserver.md5"
PEDIGREE_URL = ("https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/"
                "20130606_g1k_3202_samples_ped_population.txt")
ALL = [f"chr{i}" for i in range(1, 23)]
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


class Source:
    """The S3 bucket over HTTPS (unsigned), or a local folder with the same layout (--source-dir)."""

    def __init__(self, url=BUCKET_URL, local=None):
        self.url, self.local = url.rstrip("/"), Path(local) if local else None

    def list(self, prefix):
        if self.local:
            return [(str(p.relative_to(self.local)), p.stat().st_size) for p in sorted((self.local / prefix).glob("*"))]
        out, token = [], None
        while True:
            q = {"list-type": "2", "prefix": prefix + "/"}
            if token:
                q["continuation-token"] = token
            root = ET.fromstring(self.get(f"?{urllib.parse.urlencode(q)}"))
            out += [(c.find(f"{NS}Key").text, int(c.find(f"{NS}Size").text)) for c in root.iter(f"{NS}Contents")]
            if root.findtext(f"{NS}IsTruncated") != "true":
                return out
            token = root.findtext(f"{NS}NextContinuationToken")

    def get(self, key, retries=4):
        if self.local:
            return (self.local / key).read_bytes()
        url = f"{self.url}/{key}"
        for i in range(retries):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    return r.read()
            except Exception as e:                      # transient network errors: retry with backoff
                if i == retries - 1 or getattr(e, "code", 0) == 404:
                    raise
                time.sleep(2 ** i)


def decode(data, region, path):
    """sample_hap -> cluster number for one haploblock file (step 1's decoding and checks)."""
    df = pd.read_csv(io.BytesIO(data), sep="\t", dtype=str, usecols=["INDIVIDUAL", "HASH"])
    parsed = df["INDIVIDUAL"].str.extract(r"^(?P<sample>[^_]+)_.*_hap(?P<hap>[01])$")
    if parsed.isna().any().any():
        raise SystemExit(f"{path}: malformed haplotype names (expected <sample>_..._hap0/1)")
    key = parsed["sample"] + "_hap" + parsed["hap"]
    if key.duplicated().any():
        raise SystemExit(f"{path}: a haplotype is listed twice")
    if not df["HASH"].str.fullmatch(r"[01]{20,}", na=False).all():
        raise SystemExit(f"{path}: HASH must be a 0/1 string of at least 20 bits")
    return pd.Series(df["HASH"].str[-20:].map(lambda b: int(b, 2) + 1).to_numpy(np.int32), index=key, name=region)


def write_nodes(path, regions, H, samples):
    """nodes.csv.gz: one row per (haploblock, cluster), 0/1 per individual (either haplotype)."""
    n = len(samples)
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write((",".join(["id", "high_dim_edge"] + samples) + "\n").encode())
        n_nodes = 0
        for j, region in enumerate(regions):
            h0, h1 = H[0::2, j], H[1::2, j]
            clusters = np.unique(np.r_[h0, h1])
            carr = ((h0[None, :] == clusters[:, None]) | (h1[None, :] == clusters[:, None])).astype(np.uint8)
            cells = np.empty((len(clusters), 2 * n), dtype="S1")
            cells[:, 0::2] = b","
            cells[:, 1::2] = (carr + ord("0")).astype(np.uint8).view("S1")
            lines = [f"{region}_cluster{c},{region}".encode() + row.tobytes() + b"\n"
                     for c, row in zip(clusters, cells)]
            f.write(b"".join(lines))
            n_nodes += len(clusters)
    return n_nodes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chroms", default="chr21", help="comma-separated, or 'all' (default chr21)")
    ap.add_argument("--workdir", default=str(REPO / "part1_haplograph" / "haplograph"), help="step 1's --workdir")
    ap.add_argument("--bucket-url", default=BUCKET_URL)
    ap.add_argument("--source-dir", help="local folder with the bucket layout instead of S3")
    ap.add_argument("--jobs", type=int, default=8, help="parallel downloads")
    ap.add_argument("--list-only", action="store_true", help="list the haploblock files and total size, then stop")
    ap.add_argument("--no-verify", action="store_true", help="skip the MD5 checks")
    ap.add_argument("--force", action="store_true", help="rebuild chromosomes whose files exist")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args(argv)
    if a.test:
        return self_test()
    chroms = ALL if a.chroms.strip().lower() in ("all", "genome") else \
        [c if c.startswith("chr") else f"chr{c}" for c in a.chroms.split(",")]
    src = Source(a.bucket_url, a.source_dir)
    raw = Path(a.workdir) / "raw"
    log(f"haplograph_from_s3: {','.join(chroms)} from {a.source_dir or a.bucket_url}/{PREFIX} -> {raw}")

    listing = {}
    for c in chroms:
        keys = [(k, s) for k, s in src.list(f"{PREFIX}/{c}") if re.search(rf"/{c}_individual_hashes_\d+-\d+\.tsv$", k)]
        if not keys:
            raise SystemExit(f"no {c}_individual_hashes_*.tsv under {PREFIX}/{c}/")
        listing[c] = keys
        log(f"  {c}: {len(keys):,} haploblock files, {sum(s for _, s in keys) / 1e6:,.1f} MB")
    log(f"total download: {sum(s for v in listing.values() for _, s in v) / 1e9:,.2f} GB "
        "(streamed; on disk only the per-chromosome tables)")
    if a.list_only:
        return 0

    sums = {}
    if not a.no_verify:
        try:
            sums = {p.split("/")[-1]: h for h, p in (l.split() for l in src.get(MD5_KEY).decode().splitlines() if l.strip())}
            log(f"MD5 list: {len(sums):,} files")
        except Exception as e:
            log(f"WARNING: no MD5 list at {MD5_KEY} ({type(e).__name__}); files are not checked")

    raw.mkdir(parents=True, exist_ok=True)
    ped = raw / "pedigree.txt"
    if not ped.exists():
        log(f"downloading the 1000 Genomes pedigree -> {ped}")
        ped.write_bytes(urllib.request.urlopen(PEDIGREE_URL, timeout=120).read() if not a.source_dir
                        else (Path(a.source_dir) / "pedigree.txt").read_bytes())
    ph = raw / "phenotypes_real.csv"
    if not ph.exists():
        p = pd.read_csv(ped, sep=r"\s+", dtype=str)
        rows = [(r.SampleID, k, v) for r in p.itertuples() for k, v in (("ancestry", r.Superpopulation),
                                                                          ("population", r.Population))]
        pd.DataFrame(rows, columns=["individual_id", "phenotype", "value"]).to_csv(ph, index=False)
        log(f"wrote {ph} (population / superpopulation of {len(p):,} samples, from the pedigree)")

    for c in chroms:
        out = raw / c
        if (out / "haplotypes.csv.gz").exists() and (out / "nodes.csv.gz").exists() and not a.force:
            log(f"  {c}: haplotypes.csv.gz and nodes.csv.gz exist, skipped (--force rebuilds)")
            continue
        t = time.time()
        keys = sorted(listing[c], key=lambda ks: int(re.search(r"_(\d+)-\d+\.tsv$", ks[0]).group(1)))
        regions = [c + "_" + re.search(r"_(\d+-\d+)\.tsv$", k).group(1) for k, _ in keys]
        done = [0]

        def fetch(i):
            k = keys[i][0]
            data = src.get(k)
            name = k.split("/")[-1]
            if sums and name in sums and hashlib.md5(data).hexdigest() != sums[name]:
                raise SystemExit(f"MD5 mismatch for {k}; run again")
            col = decode(data, regions[i], k)
            done[0] += 1
            if done[0] % max(1, len(keys) // 10) == 0:
                log(f"    {c}: {done[0]:,}/{len(keys):,} haploblocks")
            return col
        log(f"  {c}: streaming {len(keys):,} haploblocks ({a.jobs} parallel)")
        with ThreadPoolExecutor(a.jobs) as ex:
            cols = list(ex.map(fetch, range(len(keys))))
        samples = sorted({s.rsplit("_hap", 1)[0] for col in cols for s in col.index})
        rows = [f"{s}_hap{h}" for s in samples for h in (0, 1)]
        tab = pd.concat([col.reindex(rows) for col in cols], axis=1)
        missing = tab.isna().any()
        if missing.any():
            log(f"  WARNING {c}: {int(missing.sum())} haploblock(s) miss some haplotypes and are left out: "
                f"{', '.join(tab.columns[missing][:5])}")
            tab = tab.loc[:, ~missing]
        tab = tab.astype(np.int32)
        tab.index.name = "haplotype"
        out.mkdir(parents=True, exist_ok=True)
        tab.to_csv(out / "haplotypes.csv.gz.part", compression="gzip")
        (out / "haplotypes.csv.gz.part").replace(out / "haplotypes.csv.gz")
        n_nodes = write_nodes(out / "nodes.csv.gz.part", list(tab.columns), tab.to_numpy(), samples)
        (out / "nodes.csv.gz.part").replace(out / "nodes.csv.gz")
        log(f"  {c}: {len(samples):,} individuals x {tab.shape[1]:,} haploblocks, {n_nodes:,} clusters "
            f"-> haplotypes.csv.gz, nodes.csv.gz ({time.time() - t:.0f} s)")
    log("done; next: 1_download_haplograph.py --haplotypes --edges none --no-verify, then 2_build_graph.py")
    return 0


def self_test():
    """Synthetic hash files for 3 haploblocks x 6 samples in a local bucket layout."""
    import shutil
    import tempfile
    root = Path(tempfile.mkdtemp(prefix="haplo_s3_test_"))
    rng = np.random.default_rng(0)
    d = root / PREFIX / "chr21"
    d.mkdir(parents=True)
    samples = [f"HG{i:05d}" for i in range(6)]
    truth = {}
    for start, end in ((100, 200), (200, 350), (350, 500)):
        region = f"{start}-{end}"
        cl = rng.integers(0, 3, 12)
        truth[f"chr21_{region}"] = cl + 1
        rows = [(f"{s}_chr21_region_{region}_hap{h}", "1" * 30 + format(int(cl[2 * i + h]), "020b"))
                for i, s in enumerate(samples) for h in (0, 1)]
        pd.DataFrame(rows, columns=["INDIVIDUAL", "HASH"]).to_csv(d / f"chr21_individual_hashes_{region}.tsv",
                                                                   sep="\t", index=False)
    (root / "pedigree.txt").write_text("FamilyID SampleID FatherID MotherID Sex Population Superpopulation\n" +
                                       "".join(f"F{i} {s} 0 0 1 GBR EUR\n" for i, s in enumerate(samples)))
    work = root / "work"
    main(["--chroms", "chr21", "--source-dir", str(root), "--workdir", str(work), "--no-verify"])
    tab = pd.read_csv(work / "raw/chr21/haplotypes.csv.gz", index_col=0)
    nodes = pd.read_csv(work / "raw/chr21/nodes.csv.gz")
    ok = all((tab[r].to_numpy() == v).all() for r, v in truth.items())
    for r in truth:                                    # carriers must match the haplotypes
        for t in nodes[nodes["high_dim_edge"] == r].itertuples(index=False):
            n = int(t.id.rsplit("cluster", 1)[1])
            for s in samples:
                ok &= getattr(t, s) == int((tab.loc[f"{s}_hap0", r] == n) or (tab.loc[f"{s}_hap1", r] == n))
    log(f"self-test {'passed' if ok else 'FAILED'} ({root})")
    if ok:
        shutil.rmtree(root)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
