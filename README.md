# Haplograph → Evo 2

Builds a genome-wide haploblock co-occurrence graph from the phased haplotypes of the [1000 Genomes haplograph](https://data.haploblocks.org/haplograph/1000G/), turns its nodes into embeddings using a graph neural network (GNN), node2vec, carrier profiles, or Evo 2 on each cluster's sequence, fine-tunes Evo 2 (7B) on haplotype token sequences using a training half of the individuals, and validates it on the held-out half against count-based baselines and against controls that tell whether Evo 2's pretraining helps.

For a full reference (what the haplograph is, every script's inputs, parameters, outputs, how to use the pipeline, and its current limitations), see [DOCUMENTATION.md](DOCUMENTATION.md).

For more about the Genome Cluster Engine Project see: [haploblocks.org](haploblocks.org)

## Repository layout

The project is a pipeline in two parts, each in its own folder:

| Folder | Pipeline |
|---|---|
| [`part1_haplograph/`](part1_haplograph/) | haplograph → node embeddings → fine-tuning Evo 2 on phased haplotypes (or phenotypes) → validation on the test set |
| [`part2_proteomics/`](part2_proteomics/) | paired tumor/normal proteomics → protein embeddings (ProLM) → fusion with the genome model (Evo 2) |

---

# Part 1: Haplograph → embeddings → fine-tuning Evo 2

All part 1 scripts are in [`part1_haplograph/`](part1_haplograph/). **Run the commands below from inside that folder**.

```
git clone https://github.com/collaborativebioinformatics/GenoPheno_Embedding_Validator.git
cd GenoPheno_Embedding_Validator
```

Part 1's quick start (install and `run_pipeline.py`) is [below](#quick-start); the CPU, GPU, RAPIDS, BioNeMo and Nemotron setups are in [DOCUMENTATION.md](DOCUMENTATION.md).

## Pipeline overview

The input is the [1000 Genomes haplograph](https://data.haploblocks.org/haplograph/1000G/) (chr1–chr22). Each chromosome is cut into **haploblocks** (recombination-defined regions), and within a haploblock the haplotypes are grouped into **clusters**: every cluster is a graph **node**, a discrete inherited haplotype state. The pipeline works on **phased haplotypes**: each of an individual's two haplotypes carries exactly one cluster per haploblock, so one haplotype is a sequence of one token per haploblock. An **edge** joins two clusters of the same chromosome that sit on the same haplotype more often than expected, weighted by **lift**. The individuals are split into a **training set** and a **test set**, with 1,252 and 1,251 individuals: steps 2–4 learn from the training set only, and step 6 evaluates on the test set.

The question part 1 answers is whether graph embeddings of these states, given to the foundation model Evo 2, let it learn haplotype structure that **generalizes to haplotypes it has never seen**, and whether Evo 2's **pretraining** helps. Step 6 compares the fine-tuned model on held-out haplotypes and with paired confidence intervals against count-based baselines (frequency, n-grams, a Li-Stephens HMM), against the same architecture with random weights (`--init random`), and against a small transformer trained from scratch (`--backbone small`).

| Step | Script | Function |
|---|---|---|
| 1 | `1_download_haplograph.py` | downloads the haplograph and haploblock clusters, writes the training and test sets |
| 2 | `2_build_graph.py` | builds the graph and the haplotype tables (from the training individuals) |
| 3 | `3_node_embeddings.py` | node embeddings: carrier_svd, node2vec, GNN (default), XGBoost and evo2_seq |
| 4a | `4a_finetune_evo2_embeddings.py` | fine-tunes Evo 2 on haplotype token sequences: next-haploblock or masked-haploblock prediction |
| 4b | `4b_finetune_evo2_phenotype.py` | fine-tunes Evo 2 to predict a phenotype from both haplotypes |
| 5 | `5_download_gwas.py` | downloads GWAS hits for one trait from the GWAS Catalog (for step 6) |
| 6 | `6_validate_evo2.py` | validates the fine-tuned models on the test set |
| – | `run_pipeline.py` | orchestrator script; runs steps 1–6 into one output folder, one log file per step |
| – | `setup.py` | installs the dependencies (CPU core, or Evo 2 on a GPU; see the Install section) |
| – | `haplo_common.py`, `evo2_model.py`, `haplo_baselines.py` | shared code (helpers, test data, backbones, data, models, count-based baselines) |

Every script has a `--test` flag that runs it on a small synthetic haplograph on the CPU, and `--help` that lists all options.

## Quick start

### Setup on a Linux-based machine with GPU:

```bash
cd part1_haplograph
python3 setup.py --evo2                                 # torch, evo2 and a GPU check in ~/evo2-env; see haplograph/logs/log-setup
source ~/evo2-env/bin/activate
python3 run_pipeline.py --chroms chr21,chr22             # steps 1-6 with Evo 2 on two chromosomes -> haplograph/
python3 run_pipeline.py                                  # the whole genome -> haplograph/
```

### Setup with CPU only:

```bash
cd part1_haplograph
python3 setup.py                                                       # CPU dependencies; see logs/log-setup
python3 run_pipeline.py --test                                         # steps 1-6 on synthetic data -> haplograph_test/
python3 run_pipeline.py --chroms chr21 --backbone small --device cpu   # steps 1-6 on chr21 -> haplograph/
```

Everything goes into one output folder (`--out`, default `haplograph/`): the downloads (`raw/`, `splits/`), one graph folder per chromosome (`chr21/`, `chr21_chr22/`, `genome/`) with its embeddings, models and validation report (`validation_<model>/report.md`), the GWAS hits (`gwas/`) and the logs (`logs/`, one log file per step). Rerunning skips the steps whose results already exist and continues an interrupted fine-tuning; `--steps 4a,6` runs only those steps. `run_pipeline.py` runs step 3 with its default settings (node2vec 10 walks per node × 40 steps, GNN 300 epochs), not the reduced CPU settings of the step-3 example below. A full chr21 run on a laptop CPU takes about 16 minutes.

## Dependencies

- CPU core (every `--test`, `--backbone small`): Python ≥ 3.9 (run on 3.9.6 with numpy 2.0 and torch 2.8 on macOS), any OS
- Evo 2 (`setup.py --evo2`, `--backbone evo2`): Python 3.11 or 3.12, Linux, NVIDIA GPU with bf16 (compute capability ≥ 8.0) and a driver for CUDA 12.8 (≥ 570; a large GPU, such as an RTX PRO 6000 or an H100, for step 4)
- numpy
- pandas
- scipy
- torch (node2vec and GNN embeddings, the backbones, reading models in step 6)
- xgboost (XGBoost embeddings)
- evo2 (Evo 2 runs with PyTorch's attention)
- optional for GPU: RAPIDS cuDF / cuML + CuPy, NVIDIA BioNeMo (`--bionemo`), an NVIDIA NIM API key (`--nemotron-summary`)

## Install

[`setup.py`](part1_haplograph/setup.py) installs the dependencies, log goes to `haplograph/logs/log-setup` (`--log-dir` to change it). Nothing is compiled: `--evo2` takes about 10 minutes plus the download of Evo 2's weights (~15 GB) for its final GPU check (`4a_finetune_evo2_embeddings.py --smoke`, which also checks that Evo 2 still predicts DNA).

```bash
python3 setup.py                          # CPU (numpy, pandas, scipy, torch, xgboost)
python3 setup.py --venv ~/haplograph-env  # the same, creates a new venv
python3 setup.py --evo2                   # Linux + NVIDIA GPU: torch 2.7.1 (CUDA 12.8), evo2 and a GPU check in ~/evo2-env
python3 setup.py --evo2 --dry-run         # on the GPU machine: check without running anything
```

### Manual equivalent:

```
pip install numpy pandas scipy torch xgboost
```

then on a GPU machine:
```
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install evo2
```

Optional: `pip install cudf-cu12` (RAPIDS cuDF) enables `--cudf` in steps 2 and 6, which reads and processes their tables on the GPU. In step 2, add `--chunksize 0` so the edge files are also parsed on the GPU.

> Dependencies with RAPIDS and BioNeMo setups are listed in [`part1_haplograph/requirements.txt`](part1_haplograph/requirements.txt) and [DOCUMENTATION.md](DOCUMENTATION.md).

## Step 1: download the haplograph

`1_download_haplograph.py` downloads the haplograph for all chromosomes or a selection of chromosomes and checks every file against the dataset's `checksums.md5`. With `--haplotypes` it also downloads, for every haploblock, the cluster of each of the 2 × 2,548 phased haplotypes (MD5-checked) and writes one table per chromosome (about 0.5 MB downloaded per haploblock; chr21: 597 haploblocks in about 1.5 minutes, a 2.6 MB table). It writes the training and test sets (`splits/train_individuals.txt`, `splits/test_individuals.txt`, by default the BH_26 halves; `--split random` makes a population-stratified random split that keeps related individuals together), each individual's population (used only to stratify step 6's results, never as a model input) and the related pairs. `--sequences` also downloads each cluster's representative haplotype sequence (3.1 GB for chr21), needed only by `evo2_seq` in step 3.

```bash
python3 1_download_haplograph.py --test                                # test: synthetic haplograph + split
python3 1_download_haplograph.py --chroms chr21 --haplotypes           # one chromosome -> haplograph/raw/chr21
python3 1_download_haplograph.py --haplotypes                          # full run: whole genome (~15 GB + haplotype tables)
```

## Step 2: build the graph

`2_build_graph.py` merges the downloaded chromosomes into one graph and writes it to a **graph folder** (`--out`, e.g. `haplograph/genome`; by default named after the chromosomes and the training set, e.g. `haplograph/genome_train_half_A`), which steps 3, 4 and 6 take as `--graph-dir`. Edges link clusters that sit on the same **training haplotype** within `--max-span` (default 500 kb) more often than expected (`--lift haplotype`, the default with haplotype data; candidate pairs come from the training haplotypes themselves, so no test individual shapes the graph). `--lift individual` instead uses co-carriage by the same individuals for the pairs listed in the dataset's edge file. The graph folder also gets each haplotype's cluster per haploblock (every individual's two haplotypes must reproduce its carriers exactly; the rare haploblock where the two upstream files disagree) and the training haplotypes' transitions between neighbouring haploblocks.

```bash
python3 2_build_graph.py --test                         # test: synthetic data
python3 2_build_graph.py --chroms chr21 --out haplograph/chr21    # one chromosome
python3 2_build_graph.py --out haplograph/genome                   # full run: every downloaded chromosome
python3 2_build_graph.py --lift individual --cudf --chunksize 0 --out haplograph/genome_individual   # RAPIDS cuDF on the GPU
```

## Step 3: node embeddings

`3_node_embeddings.py` turns every node into an embedding (without phenotype or population labels). **carrier_svd** is the SVD-compressed profile of which training individuals carry the cluster: the input of the GNN, kept as the reference graph methods must beat. **node2vec** learns from random walks on the graph and the **GNN** (a graph autoencoder) from the graph plus carrier_svd; these three run by default (`--method all`). On request, **XGBoost** learns leaf embeddings from trees that predict each node's cis partner in the next haploblock, and **evo2_seq** runs Evo 2 on each cluster's representative haplotype sequence, which gives an embedding to every cluster, including those never seen in training. The output is `node_emb_<method>.npy` in the graph folder; `--rapids` runs the SVDs on the GPU with RAPIDS cuML + CuPy.

```bash
python3 3_node_embeddings.py --test                                         # test: synthetic data
python3 3_node_embeddings.py --graph-dir haplograph/chr21 --device cpu \
    --walks-per-node 2 --walk-length 20 --window 3 --gnn-epochs 50          # chr21 on a CPU
python3 3_node_embeddings.py --graph-dir haplograph/genome --device cuda      # full run: whole genome, GPU
python3 1_download_haplograph.py --chroms chr21 --sequences                  # cluster sequences
python3 3_node_embeddings.py --graph-dir haplograph/chr21 --method evo2_seq   # evo2_seq (GPU)
```

At genome scale (11M nodes) host RAM, not the GPU, is the bottleneck of steps 2–3. With `--method xgboost` the peak is its leaf stage, which one-hot encodes every node's leaf in `--xgb-trees` × `--xgb-classes` trees: lower either one, or `--xgb-depth`, if the process is killed without a traceback.

## Step 4a: fine-tune Evo 2

`4a_finetune_evo2_embeddings.py` fine-tunes Evo 2 (7B) on the embeddings: one example is one training haplotype along a chromosome, one token per haploblock (the cluster's embedding plus its genomic position and haploblock length). `--objective next` (default) predicts each haploblock's cluster from the ones before it; `--objective masked` predicts masked spans of haploblocks from both sides. The softmax runs over the clusters of the target haploblock only (`--softmax block`), and the head has a learned logit scale (`--head scaled-cosine`) or a learned output vector per token (`--head table`); step 6's `head_ceiling` reports the lowest cross-entropy each head can reach. Rare clusters are merged into one token per haploblock (`--min-support`, default 2). The last `--train-blocks` blocks (default 4) are fine-tuned for `--epochs` (default 3), and the parameters of the best validation loss are kept. The controls are `--init random` (Evo 2's architecture with random weights) and `--backbone small` (a transformer trained from scratch, CPU or GPU); `--smoke` checks the GPU setup before any training.

```bash
python3 4a_finetune_evo2_embeddings.py --test                                              # test: synthetic data, small backbone
python3 4a_finetune_evo2_embeddings.py --method gnn --graph-dir haplograph/chr21 \
    --backbone small --small-hidden 256 --small-layers 4 --device cpu                # chr21 on a CPU -> small_next_gnn.pt
python3 4a_finetune_evo2_embeddings.py --smoke                                        # full run, first: GPU check
python3 4a_finetune_evo2_embeddings.py --method gnn --graph-dir haplograph/genome                      # evo2_next_gnn.pt
python3 4a_finetune_evo2_embeddings.py --method gnn --graph-dir haplograph/genome --init random        # control: evo2-random_next_gnn.pt
python3 4a_finetune_evo2_embeddings.py --method gnn --graph-dir haplograph/genome --backbone small     # control: small_next_gnn.pt
python3 4a_finetune_evo2_embeddings.py --method gnn --graph-dir haplograph/genome --objective masked   # imputation: evo2_masked_gnn.pt
```

**NVIDIA BioNeMo.** `--bionemo` (or `--backbone bionemo`) loads and runs Evo 2 through [BioNeMo](https://docs.nvidia.com/bionemo-framework/latest/models/evo2/) (NeMo 2 / Megatron Core). It runs inside the BioNeMo Framework container (`nvcr.io/nvidia/clara/bionemo-framework`; the commands below are run there), needs an Evo 2 checkpoint in NeMo2 format, and writes `bionemo_next_<method>.pt`.

```bash
evo2_convert_to_nemo2 --model-path hf://arcinstitute/savanna_evo2_7b_base --model-size 7b --output-dir nemo2_evo2_7b_8k
python3 4a_finetune_evo2_embeddings.py --method gnn --graph-dir haplograph/genome --bionemo --ckpt-dir nemo2_evo2_7b_8k
```

## Step 4b: fine-tune Evo 2 on a phenotype

`4b_finetune_evo2_phenotype.py` fine-tunes Evo 2 to predict a phenotype from an individual's genome: both haplotypes of every chromosome as step-4a tokens, attention-pooled per chromosome and across chromosomes, then a phenotype head; whole chromosomes are read in `--max-len` windows (`--init-from` starts from a compatible step-4a model). 1000 Genomes has no measured traits, so `--simulate` draws one on the real haplotypes and writes an answer key: `additive` (causal clusters with additive effects), `cis` (an effect only when two clusters of neighbouring haploblocks sit on the same haplotype, which an additive model of cluster dosages cannot represent) or `null`; `--phenotype FILE` takes real values of training individuals. `--input hash --hash-pheno FILE` is the "unlinked hash" baseline: a 0/1 genomic hash per row, cut into one token per haploblock hash (file format in DOCUMENTATION.md).

```bash
python3 4b_finetune_evo2_phenotype.py --test                                                # test: simulated cis trait, small backbone
python3 4b_finetune_evo2_phenotype.py --graph-dir haplograph/chr21 --method gnn --simulate cis \
    --backbone small --small-hidden 256 --small-layers 4 --device cpu \
    --init-from haplograph/chr21/small_next_gnn.pt                                          # chr21 on a CPU
python3 4b_finetune_evo2_phenotype.py --graph-dir haplograph/genome --method gnn --simulate cis \
    --init-from haplograph/genome/evo2_next_gnn.pt                                          # full run, GPU
```

## Step 5: download GWAS hits

`5_download_gwas.py` downloads the [GWAS Catalog](https://www.ebi.ac.uk/gwas/docs/file-downloads) (all reported associations, GRCh38, about 75 MB zipped) and keeps those of one trait, selected by a regular expression on the trait name (`--trait`) or by ontology ID (`--trait-id`). It writes `haplograph/gwas/<label>.tsv` with one row per variant and `<label>.json` with the source and counts.

```bash
python3 5_download_gwas.py --test                                     # test: synthetic catalog with a planted hotspot
python3 5_download_gwas.py --trait "^body height$" --label height     # full run: height (~29,500 variants)
python3 5_download_gwas.py --trait-id OBA_VT0001253 --label height_id # by ontology ID
```

## Step 6: validate on the test set

`6_validate_evo2.py` checks fine-tuned models against the test individuals, using the graph folder's own training and test sets. It warns if any test individual was used to build the graph or to train a model. The checks are listed in a tasks file, one per line with `key=value` parameters ([`validation_tasks.txt`](part1_haplograph/validation_tasks.txt) is an example that expects `haplograph/gwas/height.tsv` from step 5.; `--list-tasks` shows all of them):

- `model_info`: what the model is, its settings and stored metrics, and whether any test individual was in its training data
- `test_set_performance`: the model's next-haploblock predictions on test haplotypes (cross-entropy, top-1 / top-5) against frequency, bigram, trigram and Li-Stephens HMM baselines counted on the training haplotypes, with paired 95% CIs over test individuals, and by stratum (cluster frequency, superpopulation, haploblock length, merged rare clusters) with model − baseline CIs
- `head_ceiling`: the lowest cross-entropy the model's output head can reach (an oracle with the best query per target), so the test loss is compared with a reachable reference
- `masked_imputation`: masked haploblocks of test individuals imputed from both flanks (concordance, dosage r² by frequency bin), against frequency, a flank lookup and the HMM (non-overlapping spans)
- `model_comparison`: several `--model` files (e.g. pretrained, `--init random`, `--backbone small`, frozen) in one table, with paired CIs between models that predict the same targets
- `embedding_cooccurrence`: without a GPU, whether the step-3 embeddings predict which clusters share a test haplotype (ROC AUC), and how much each method adds over carrier_svd
- `cluster_consistency`: per haploblock, whether train and test individuals carry the same clusters at the same frequencies, and related pairs across the split
- `gwas_enrichment`: which haploblocks hold more independent GWAS loci (step 5) than expected, with chance levels from randomly placed loci and from rotations that keep the hits' spacing, and whether nearby hits share a haploblock; `model_gwas`: the model's per-haploblock scores at the GWAS-hit haploblocks against matched background
- `phenotype_prediction`: a step-4b model's test R² against ridge regression on cluster dosages, and recovery of the simulated causal haploblocks
- `junction_strength`: whether the next haploblock is less predictable, in the data and in the model, where recombination is frequent (GRCh38 genetic map)

**Reading the result.** The hypothesis is supported only if, on held-out haplotypes (CI excluding 0), fine-tuned Evo 2 beats the HMM and the n-grams on next-haploblock or masked prediction (at least for clusters with training frequency > 5%), beats both `--init random` and `--backbone small` at equal data and trainable budget, and does so with a head whose floor (`head_ceiling`) is not the limit. If it beats the baselines but not the controls, the architecture models haplotype structure but pretraining does not help; if neither, the result is negative.

Results are written to `report.md`, `summary.json` and one CSV per task in `<graph-dir>/validation_<model>/`; a failed task makes step 6 exit with code 1. New checks go in a Python file loaded with `--plugins my_checks.py`. `--nemotron-summary` sends the task summaries (aggregate numbers only; sample IDs and file paths are removed) to an NVIDIA Nemotron model via the NVIDIA NIM API (key in `$NVIDIA_API_KEY`) and writes a plain-language reading of the results to `nemotron_summary.md`.

```bash
python3 6_validate_evo2.py --test                       # test: runs steps 1-6 on synthetic data
python3 6_validate_evo2.py --model haplograph/chr21/small_next_gnn.pt --graph-dir haplograph/chr21 \
    --tasks validation_tasks.txt                                                       # chr21, small backbone
python3 6_validate_evo2.py --model haplograph/genome/evo2_next_gnn.pt --graph-dir haplograph/genome \
    --tasks validation_tasks.txt                                                       # full run: Evo 2 on a GPU
python3 6_validate_evo2.py --model haplograph/genome/evo2_next_gnn.pt --model haplograph/genome/evo2-random_next_gnn.pt \
    --model haplograph/genome/small_next_gnn.pt --graph-dir haplograph/genome --task model_comparison   # does pretraining help?
python3 6_validate_evo2.py --model haplograph/genome/evo2_masked_gnn.pt --graph-dir haplograph/genome \
    --task masked_imputation                                                           # the masked model
python3 6_validate_evo2.py --model haplograph/genome/evo2_next_gnn.pt --graph-dir haplograph/genome \
    --task "phenotype_prediction model=haplograph/genome/evo2_pheno_cis_gnn.pt"        # the step-4b model
```

---

# Part 2: Proteomics → embeddings → fine-tuning Evo 2

All part 2 folders are in [`part2_proteomics/`](part2_proteomics/).

## Proteomics (paired tumor/normal)

*Status on 12 November 2026.* Proteomics is added as a second layer on the haploblocks, to test whether
proteins work better fused early (attached to their blocks before the genome model) or late (embedded separately,
then joined to the genome embedding). The data preparation, synthetic test data and a first protein encoder are in
place. The early versus late fusion comparison has been designed but not run yet.

| Part | Folder | Status |
|---|---|---|
| Prepare real proteomics | [`proteomics_prep/`](part2_proteomics/proteomics_prep/) | v0.1.0 on `main`, tested |
| Synthetic test data | SynthTAN v0.1 (not in this repository) | Not included |
| Convert synthetic data for ProLM | [`synthtan_prolm/`](part2_proteomics/synthtan_prolm/) | On `main`, checked |
| Protein embeddings with ProLM | `proteomics_emb/` (branch `pr_emb`) | First run done, not yet merged |
| Early vs late fusion | – | Designed, not run |

> `proteomics_emb/` has since been merged into `main` and is now at [`part2_proteomics/proteomics_emb/`](part2_proteomics/proteomics_emb/).

**Preparing real proteomics.** [`proteomics_prep/`](part2_proteomics/proteomics_prep/) holds five R scripts. They place each protein
in the haploblock that holds its gene's transcription start site, compute tumor minus normal per protein and patient,
and write node and edge CSVs (patients, blocks, proteins, protein-to-block edges) plus a protein × patient matrix.
Each block also carries its haplograph id (`chr21_14215892-14284114`), so proteins can be joined to the cluster nodes
from `2_build_graph.py` by prefix. The scripts come with a made-up example and testthat tests, both passing. See
[`proteomics_prep/README.md`](part2_proteomics/proteomics_prep/README.md).

**Synthetic test data.** This repository contains no patient data. Tools are developed on SynthTAN v0.1: three
synthetic tumor/normal cohorts (41, 100 and 200 patients) on a pseudo-genome, with 7,000 fake proteins whose values
follow the copy number of their block. Planted signals (an arm loss, breakpoint subgroups, co-loss motifs, protein
trackers and null controls) are listed in a separate answer key, so tools can be checked blind.
[`synthtan_prolm/`](part2_proteomics/synthtan_prolm/) converts these cohorts to [ProLM](https://github.com/Qiu-Shizheng/ProLM)'s
input format, with random protein embeddings because the fake proteins have no sequences.

**Protein embeddings.** `proteomics_emb/` (branch `pr_emb`) adapts ProLM's `finetune.py` to train all parameters
from scratch and to save one embedding per patient for late fusion. A first run produced 200 × 32 patient embeddings.

> The folder also holds `finetune_on_synthetic_data.ipynb`, a notebook that runs this fine-tuning on the 200-patient synthetic cohort with multiclass targets; see [`part2_proteomics/proteomics_emb/README.md`](part2_proteomics/proteomics_emb/README.md).

**Fusion comparison (next).** Four arms are planned on SynthTAN: genome only, protein only (ProLM), late fusion
(the ProLM patient embedding joined to the genome embedding, which the validator already accepts) and early fusion
(protein values added to the block tokens in the Evo 2 step). Two points from review:

- On SynthTAN v0.1 the genome alone recovers the planted region labels with 98–100% accuracy, so these labels test
  whether proteins are tracked, not whether early beats late fusion. Harder labels are needed for that.
- For a fair comparison, ProLM must be trained inside each cross-validation fold. Its `finetune.py` picks the best
  epoch on its own test split.

## Other part 2 files

Not described above, but in the repository:

- [`part2_proteomics/data/`](part2_proteomics/data/): a gene-to-haploblock map (GENCODE v50 genes on the 39,074 hg38 HaploHash haploblocks). `block_gene_map.tsv` has one row per gene–block overlap (`block_id`, `chrom`, `block_start`, `block_end`, `gene_id`, `gene_name`, `gene_type`, `strand`, `overlap_bp`, `gene_fully_inside_block`, `tss_in_block`); `block_genes_summary.tsv` has one row per block (`block_id`, `chrom`, `start`, `end`, `n_genes`, `n_protein_coding`, `genes`, `protein_coding_genes`).
- [`part2_proteomics/clinical_dashboard/`](part2_proteomics/clinical_dashboard/): `ProteoOnset.html`, a quick prototype of a clinical dashboard (open it in a browser).

# Haploblock boundaries

[`analysis/haploblock-boundaries/`](analysis/haploblock-boundaries/) holds `make_haploblock_bed.py`, which downloads the 1000G haploblock boundaries from data.haploblocks.org, the resulting genome-wide BED (`haploblock_boundaries.bed`, 39,113 blocks on chr1–22 and chrX) and a per-chromosome check of it (`validation_per_chrom.tsv`: block counts, gaps, overlaps, block lengths).
