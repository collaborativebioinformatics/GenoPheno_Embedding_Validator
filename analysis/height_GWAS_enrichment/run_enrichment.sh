#!/usr/bin/env bash
# GWAS enrichment on haploblocks for one trait: step 5 download (cached), enrichment at every clump
# distance, plots. Logs go to results/<label>/logs/.
#
#   bash run_enrichment.sh                                   # height
#   bash run_enrichment.sh bmi "body mass index"             # another trait: label, catalog trait regex
#   CLUMPS=47000 bash run_enrichment.sh                      # only some clump distances (added to earlier ones)
set -euo pipefail

LABEL=${1:-height}
TRAIT=${2:-^body height$}
CLUMPS=${CLUMPS:-25000,47000,50000,100000,250000,1000000}
PERMUTATIONS=${PERMUTATIONS:-1000}

HERE=$(cd "$(dirname "$0")" && pwd)
PART1="$HERE/../../part1_haplograph"
GWAS="$PART1/haplograph/gwas/$LABEL.tsv"
LOGS="$HERE/results/$LABEL/logs"
mkdir -p "$LOGS"
STAMP=$(date +%Y%m%d_%H%M%S)

if [[ ! -f "$GWAS" ]]; then
  echo "== step 5: GWAS Catalog hits for '$TRAIT' -> $GWAS"
  (cd "$PART1" && python 5_download_gwas.py --trait "$TRAIT" --label "$LABEL") 2>&1 | tee "$LOGS/step5_$STAMP.log"
fi

echo "== enrichment ($CLUMPS; ~2 min per clump distance)"
(cd "$HERE" && python height_enrichment.py --gwas "$GWAS" --label "$LABEL" --clumps "$CLUMPS" \
  --permutations "$PERMUTATIONS") 2>&1 | tee "$LOGS/enrichment_$STAMP.log"

echo "== plots"
(cd "$HERE" && python plot_enrichment.py --label "$LABEL") 2>&1 | tee "$LOGS/plots_$STAMP.log"

echo "done: results/$LABEL/, plots/$LABEL/, logs in results/$LABEL/logs/"
