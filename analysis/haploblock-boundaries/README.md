# Haploblock boundaries BED

`make_haploblock_bed.py` downloads the per-chromosome haploblock boundary
files from [data.haploblocks.org](https://data.haploblocks.org/haploblock_hashes/1000G/)
(e.g. `chr1/chr1_haploblock_boundaries_chr1.tsv`) and merges them into a
single BED file.

## Usage

Requires Python ≥ 3.9, standard library only.

```bash
python make_haploblock_bed.py                        # chr1-22 + chrX -> haploblock_boundaries.bed
python make_haploblock_bed.py -o blocks.bed -c chr21 chr22
```

| Option | Default | Description |
|---|---|---|
| `-o, --output` | `haploblock_boundaries.bed` | Output BED file |
| `-c, --chromosomes` | `chr1`…`chr22 chrX` | Chromosomes to download (no chrY on the server) |
| `-d, --dataset` | `1000G` | Dataset directory on the server |

## Output

Tab-separated BED3, no header, one haploblock per line, chromosomes in the
order given (chr1, chr2, …, chr10 — not lexicographic; use
`sort -k1,1 -k2,2n` if a tool needs that) and blocks sorted by start:

```
chr1	1583825	1958353
chr1	1958353	1993042
```

`START`/`END` values from the source TSVs are copied unchanged and treated as
0-based half-open BED intervals: consecutive blocks share a boundary position,
so they abut without overlapping (the script exits with an error on overlaps,
malformed lines, or a chromosome with no blocks). If the source positions are
1-based, the shared boundary base belongs to the preceding block.
