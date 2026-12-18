#!/usr/bin/env bash
# Build haplographs at several minimum lifts from the public S3 bucket and relate their blocks to the
# GWAS loci, one build per lift (LIFTS), then compare the builds (compare_lifts.py, figure 6).
#
# s3://haploblocks has the per-haplotype cluster hashes (haploblock_hashes/1000G/) but not the
# haplograph folder (nodes.csv.gz, edge files) of data.haploblocks.org. So:
#   1. haplograph_from_s3.py   streams the hash files and writes step 1's raw files
#                              (raw/<chrom>/haplotypes.csv.gz, nodes.csv.gz, pedigree, populations)
#   2. step 1                  finds them in place: checks them, writes individuals / split
#   3. step 2, per lift L      builds the edges from the haplotypes: lift = how much more often two
#                              clusters sit on the same haplotype than expected (cis), keeps lift >= L,
#                              within 500 kb, on >= 3 haplotypes; all individuals (--no-split)
#   4. graph_blocks.py, per L  block degree / categories vs GWAS loci, degree-0 outlier screen
#   5. compare_lifts.py        all builds side by side (figure 6)
#   6. graph_degree.py         fold enrichment by block degree, lift x clump grid (fig. 7), volcano by degree (fig. 8)
#
#   LIST_ONLY=1 CHROMS=chr21 bash run_haplograph_lifts.sh     # files and download size only
#   CHROMS=chr21 bash run_haplograph_lifts.sh                 # one chromosome first, lifts 1.5,2,5,10,20
#   CHROMS=chr21 LIFTS=5 bash run_haplograph_lifts.sh         # a single build
#   bash run_haplograph_lifts.sh                              # chr1-chr22 (streams ~19 GB, stores far less)
#   LABEL=height CLUMP=47000 bash run_haplograph_lifts.sh     # which enrichment results to compare with
set -euo pipefail

CHROMS=${CHROMS:-all}
LABEL=${LABEL:-height}
CLUMP=${CLUMP:-47000}
LIFTS=${LIFTS:-1.5,2,5,10,20}
JOBS=${JOBS:-8}

HERE=$(cd "$(dirname "$0")" && pwd)
PART1="$HERE/../../part1_haplograph"
TAG=$([[ "$CHROMS" == "all" ]] && echo "" || echo "_${CHROMS//,/_}")
LOGS="$HERE/results/$LABEL/logs"
mkdir -p "$LOGS"
STAMP=$(date +%Y%m%d_%H%M%S)
CH=$([[ "$CHROMS" == "all" ]] && echo "" || echo "--chroms $CHROMS")

echo "== haplotype clusters from s3://haploblocks ($CHROMS)"
(cd "$HERE" && python haplograph_from_s3.py --chroms "$CHROMS" --jobs "$JOBS" ${LIST_ONLY:+--list-only}) 2>&1 \
  | tee "$LOGS/s3${TAG}_$STAMP.log"
[[ -n "${LIST_ONLY:-}" ]] && exit 0

echo "== step 1: check the raw files, write individuals / split"
(cd "$PART1" && python 1_download_haplograph.py --haplotypes --edges none --split random --no-verify $CH) 2>&1 \
  | tee "$LOGS/step1${TAG}_$STAMP.log"
du -sh "$PART1/haplograph/raw" | tee -a "$LOGS/step1${TAG}_$STAMP.log"

for L in ${LIFTS//,/ }; do
  NAME="genome_lift${L}${TAG}"
  GRAPH="haplograph/$NAME"
  echo "== step 2: same-haplotype lift >= $L, all individuals -> part1_haplograph/$GRAPH"
  (cd "$PART1" && python 2_build_graph.py --lift haplotype --min-lift "$L" --no-split $CH --out "$GRAPH") 2>&1 \
    | tee "$LOGS/step2_${NAME}_$STAMP.log"
  echo "== graph blocks vs $LABEL loci (lift >= $L, clump $CLUMP)"
  (cd "$HERE" && python graph_blocks.py --graph-dir "$PART1/$GRAPH" --label "$LABEL" --clump "$CLUMP") 2>&1 \
    | tee "$LOGS/graph_blocks_${NAME}_$STAMP.log"
done

echo "== compare builds"
(cd "$HERE" && python compare_lifts.py --label "$LABEL" --clump "$CLUMP" --chroms-tag "$TAG") 2>&1 \
  | tee "$LOGS/compare_lifts${TAG}_$STAMP.log"

echo "== fold enrichment by block degree: grid of lifts x clumps, volcano by degree"
(cd "$HERE" && python graph_degree.py --label "$LABEL" --chroms-tag "$TAG" --main-clump "$CLUMP") 2>&1 \
  | tee "$LOGS/graph_degree${TAG}_$STAMP.log"

echo "done: results/$LABEL/graph_genome_lift*${TAG}/, results/$LABEL/lift_sweep_*, plots/$LABEL/fig5_* - fig8_*"
