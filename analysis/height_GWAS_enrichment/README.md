# GWAS enrichment on haploblocks (height first)

SNP-based validation of the 1000G haploblock boundaries with height GWAS hits. Runs step 6's
`gwas_enrichment` task unchanged (`part1_haplograph/6_validate_evo2.py`), with the haploblocks taken
from `../haploblock-boundaries/haploblock_boundaries.bed` instead of a step-2 graph, so no graph or
model is needed. `model_gwas` (model scores at hit blocks) still needs a trained 4a model and is not
run here.

## Steps

Outputs go in `results/<label>/` and `plots/<label>/`, where the label is the GWAS file name
(`height.tsv` → `height`), so other traits sit side by side.

| Goal | Output (`results/<label>/`) |
|---|---|
| 1. Map variants to haploblocks | `<label>_snp_to_haploblock.tsv`: SNP → `block_id` and clumped locus lead |
| 2. Per-haploblock enrichment | `gwas_enrichment_<label>_clump<bp>_regions.csv.gz` (step 6), `<label>_clump<bp>_blocks.tsv.gz`: + genes, catalog mapped/reported gene of the lead SNP, null mean loci and empirical p per block |
| 3. Do physical mapping and statistics agree? | `<label>_clump<bp>_stats.tsv`: O/E loci by protein-coding genes, blocks with ≥ k loci, same-block hit pairs; observed, 95% CI (1-Mb window bootstrap), null quantiles, empirical p |
| Null draws | `<label>_clump<bp>_null_draws.tsv.gz`: every permutation of both nulls |

The null draws are the exact permutations step 6 uses: `height_enrichment.py` captures step 6's
random numbers and replays them, and stops if the replay does not reproduce step 6's own numbers.
The plots only read these files and never redraw anything.

## Run

```bash
cd analysis/height_GWAS_enrichment
bash run_enrichment.sh                       # height: step 5 (cached), all 6 clump distances (~13 min), plots
bash run_enrichment.sh bmi "body mass index" # another trait
CHROMS=chr21 bash run_haplograph_lifts.sh    # haplograph test: step 1 + 2 on chr21, then graph_blocks.py
bash run_haplograph_lifts.sh                 # all chromosomes
python height_enrichment.py --test           # planted hits on real chr21/22 blocks, no network
```

Gene annotations (`data/block_genes_summary.tsv`) are not tracked; get them from `prolm-cv-embeddings`:

```bash
git fetch origin prolm-cv-embeddings && mkdir -p analysis/height_GWAS_enrichment/data
git show origin/prolm-cv-embeddings:data/block_genes_summary.tsv > analysis/height_GWAS_enrichment/data/block_genes_summary.tsv
```

Clump distances: 25, 47, 50, 100, 250 kb and 1 Mb (47 kb ≈ the median haploblock length, 48 kb;
the mean is 74 kb). Blocks with Poisson p < `--sig-p` (default 0.01) are set aside in
`<label>_clump<bp>_significant_blocks.tsv` and outlined in the volcano.

### Haplograph (lift ≥ 5)

`run_haplograph_lifts.sh` runs step 1 with `--edges lift5` (per chromosome: `nodes.csv.gz` and the
dataset's pre-filtered `edges_lift_above_threshold.csv.gz`, no `edges.csv.gz` or haplotype files) and
step 2 with `--lift individual --edges lift5 --min-lift 5 --no-split`. Lift = how much more often two
haplotype clusters are carried by the same individuals than expected if independent (1 = chance).
`graph_blocks.py` then labels every haploblock as not in graph / 1 cluster / isolated / linked
(low, mid, high partner blocks), compares observed/expected GWAS loci across these (window bootstrap CI,
p from rotating the labels along each chromosome), and checks where the set-aside blocks sit
(`results/<label>/graph_<graph>/`, `plots/<label>/fig5_*`).

Another trait: run step 5 with a new `--label` (e.g. `--trait "body mass index" --label bmi`), then
the same two commands with `--gwas .../bmi.tsv` and `--label bmi`.

Plots (`plots/<label>/`):

- `fig1_<label>_enrichment_by_clump.png`: per clump distance, O/E loci by protein-coding genes per
  block, and blocks holding ≥ k loci; boxes = null draws, red = observed with 95% CI and p vs rotation
- `fig2_<label>_same_block_pairs.png`: same-block hit pairs vs nulls, with and without blocks > 2 Mb
- `fig3_<label>_karyotype_clump25000.png`: every block on its chromosome, coloured by enrichment,
  top 30 labelled with the catalog's mapped gene for the lead SNP
- `fig4_<label>_volcano.png`: block enrichment vs p (volcano), and block p vs lead GWAS p per clump

Default clump distances: 25 kb, 250 kb, 1 Mb (`--clumps`).

## Is this circular?

The two inputs are independent: the boundaries come from 1000G haplotype structure with no
phenotype, and the hits come from height GWAS. The risk is that **LD** links them. One causal signal
is reported as several correlated SNPs (and by several studies), and those SNPs sit together because
of the same LD that defines the blocks. Counted naively, one signal looks like an "enriched block",
and "nearby hits share a block" is nearly guaranteed.

How the test handles that:

- **Clumping** merges hits within `clump` bp into one locus. Running at 25 kb / 250 kb / 1 Mb shows
  whether the calls survive when long-range LD is merged.
- **Random-loci null**: each locus moves to a random place. This gives the empirical FDR of the
  per-block calls.
- **Rotation null**: all hits move together, so their spacing (and the LD clustering) is kept, and only
  where they fall relative to the block boundaries changes. Calls or same-block pairs above this null
  mean the *boundaries* line up with the loci, beyond what clustered hits alone produce. This is the
  non-circular part of the test.
- **Gene-density check**: GWAS hits concentrate in gene-dense regions, so a length-based Poisson
  background can flag gene-dense blocks. If observed/expected keeps rising with gene count, read the
  enrichment as gene density rather than block structure.

Caveats: the GWAS Catalog lists reported hits only (p < 1e-5, mostly European cohorts). The blocks are
1000G all-population blocks, so LD will not match perfectly. Very long blocks (centromeres, gaps) get
large expected counts.
