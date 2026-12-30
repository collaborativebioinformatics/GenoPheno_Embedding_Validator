#!/usr/bin/env python
"""SynthTAN integration table: genome-only, protein-only and concatenated (late fusion) patient
representations, scored on the shared 5 cross-validation folds (synthetic data only).

Everything that is fitted (scaling, protein selection, PCA, protein modules, the classifier and its
penalty) is fitted on each fold's training patients only; the test fold is used only for AUROC.

Inputs (read-only):
  runs/fusion_inputs_2026-11-27/fusion_inputs/cohort_<n>/   folds, labels, per-fold genome + ProLM tables
  demo/synthtan_prolm_inputs/cohort_<n>/expression.csv      7,000 tumor-minus-normal protein values
  demo/synthetic_v0_1_answer_key/cohort_<n>/proteins/planted_proteins.tsv   (only AFTER fitting: tracker check)

Usage: python integration_table.py --out <dir> [--n-perm 100] [--jobs 16]
"""
import argparse, json, hashlib, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import sklearn, warnings
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(".")  # was an absolute local path; run from the ProGenome project root
FUS = ROOT / "runs/fusion_inputs_2026-11-27/fusion_inputs"
EXPR = ROOT / "demo/synthtan_prolm_inputs"
KEY = ROOT / "demo/synthetic_v0_1_answer_key"
LABELS = ["MOT1_A", "MOT1_B", "MOT2_A", "DOM", "SUB2", "NULL_INDEP_A"]
K_TOP, K_PCA, K_MOD = 20, 20, 50
CS = np.logspace(-3, 1, 9)
SEED = 20261214

ARMS = {  # name: list of blocks
    "G_raw": ["g_raw"], "G_node2vec": ["g_n2v"],
    "P_ProLM": ["p_prolm"], "P_top20": ["p_top"], "P_PCA20": ["p_pca"], "P_modules50": ["p_mod"],
    "F_node2vec+ProLM": ["g_n2v", "p_prolm"], "F_node2vec+top20": ["g_n2v", "p_top"],
    "F_node2vec+PCA20": ["g_n2v", "p_pca"], "F_node2vec+modules50": ["g_n2v", "p_mod"],
    "F_raw+top20": ["g_raw", "p_top"],
    "F_node2vec+top20_unweighted": ["g_n2v", "p_top"],   # sensitivity: no 1/sqrt(p) block weights
    "S_node2vec|top20": ["g_n2v", "p_top"],              # score-level late fusion: mean of the two models' z-scored logits
}
# --grouped: proteins collapsed by genome position (Ben's idea, with the simulator's protein -> block map).
GROUPED_ARMS = {
    "P_block_mean": ["p_blk"], "P_region_mean": ["p_reg"], "P_region_PC1": ["p_regpc"], "P_arm_mean": ["p_arm"],
    "P_region_top20": ["p_regtop"],
    "F_node2vec+region_mean": ["g_n2v", "p_reg"], "F_node2vec+arm_mean": ["g_n2v", "p_arm"],
    "F_node2vec+region_top20": ["g_n2v", "p_regtop"],
}
SYN = ROOT / "demo/synthetic_v0_1"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def zfit(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    keep = sd > 1e-12
    return (Xtr[:, keep] - mu[keep]) / sd[keep], (Xte[:, keep] - mu[keep]) / sd[keep]


def welch_top(Xtr, y, k):
    t = stats.ttest_ind(Xtr[y == 1], Xtr[y == 0], equal_var=False, nan_policy="omit").statistic
    t = np.nan_to_num(np.abs(t), nan=0.0)
    return np.argsort(-t, kind="stable")[:k]


def label_free_blocks(cache, fold):
    """Protein blocks that don't use labels (PCA, modules): computed once per fold."""
    key = ("lf", fold)
    if key in cache:
        return cache[key]
    tr, te, P = cache["tr"][fold], cache["te"][fold], cache["P"]
    Ptr, Pte = zfit(P[tr], P[te])
    assert Ptr.shape[1] == P.shape[1], "a protein has zero variance in training; group matrices would misalign"
    pca = PCA(n_components=K_PCA, random_state=SEED).fit(Ptr)
    pca_tr, pca_te = pca.transform(Ptr), pca.transform(Pte)
    # modules: k-means on proteins' standardized profiles across TRAINING patients; score = mean z
    prof = Ptr.T / np.sqrt(Ptr.shape[0])
    km = KMeans(n_clusters=K_MOD, n_init=4, random_state=SEED).fit(prof)
    lab = km.labels_
    M = np.zeros((Ptr.shape[1], K_MOD))
    M[np.arange(len(lab)), lab] = 1.0 / np.bincount(lab, minlength=K_MOD)[lab]
    grp = {}
    for g, G in cache.get("groups", {}).items():          # mean of standardized proteins per group
        grp["p_" + g] = (Ptr @ G, Pte @ G)
    if "regions" in cache:                                # first PC within each region (training patients)
        a_tr, a_te = [], []
        for cols in cache["regions"]:
            if len(cols) == 1:
                a_tr.append(Ptr[:, cols[0]]); a_te.append(Pte[:, cols[0]]); continue
            v = np.linalg.svd(Ptr[:, cols], full_matrices=False)[2][0]
            v = v * np.sign(v.sum() or 1.0)                # align with the region mean
            a_tr.append(Ptr[:, cols] @ v); a_te.append(Pte[:, cols] @ v)
        grp["p_regpc"] = (np.column_stack(a_tr), np.column_stack(a_te))
    cache[key] = dict(p_pca=(pca_tr, pca_te), p_mod=(Ptr @ M, Pte @ M), **grp,
                      pca_var=float(pca.explained_variance_ratio_.sum()),
                      mod_sizes=np.bincount(lab, minlength=K_MOD).tolist())
    return cache[key]


def fit_score(blocks_tr, blocks_te, ytr, yte, tune, weight=True, scores=False):
    if scores:  # score-level fusion: one model per block, test logits z-scored with the TRAINING logits' mean/sd
        s_te = []
        for a, b in zip(blocks_tr, blocks_te):
            clf, Xtr, Xte = _fit([a], [b], ytr, tune, weight)
            str_ = clf.decision_function(Xtr)
            s_te.append((clf.decision_function(Xte) - str_.mean()) / (str_.std() + 1e-12))
        return roc_auc_score(yte, np.mean(s_te, 0)), np.nan
    clf, Xtr, Xte = _fit(blocks_tr, blocks_te, ytr, tune, weight)
    return roc_auc_score(yte, clf.decision_function(Xte)), (float(clf.C_[0]) if tune else 1.0)


def _fit(blocks_tr, blocks_te, ytr, tune, weight):
    Xtr, Xte = [], []
    for a, b in zip(blocks_tr, blocks_te):
        a, b = zfit(a, b)
        w = 1 / np.sqrt(a.shape[1]) if weight else 1.0   # equal total variance per block in concatenations
        Xtr.append(a * w); Xte.append(b * w)
    Xtr, Xte = np.hstack(Xtr), np.hstack(Xte)
    if tune:
        nmin = int(min(ytr.sum(), (1 - ytr).sum()))
        clf = LogisticRegressionCV(Cs=CS, cv=StratifiedKFold(min(5, nmin), shuffle=True, random_state=SEED),
                                   scoring="roc_auc", max_iter=5000)
    else:
        clf = LogisticRegression(C=1.0, max_iter=5000)
    clf.fit(Xtr, ytr)
    return clf, Xtr, Xte


def run_label(cache, y, tune, arms):
    out = []
    for f in sorted(cache["tr"]):
        tr, te = cache["tr"][f], cache["te"][f]
        ytr, yte = y[tr], y[te]
        lf = label_free_blocks(cache, f)
        top = welch_top(cache["P"][tr], ytr, K_TOP)
        B = {"g_raw": (cache["G_raw"][tr], cache["G_raw"][te]),
             "g_n2v": (cache["G_n2v"][f][tr], cache["G_n2v"][f][te]),
             "p_prolm": (cache["ProLM"][f][tr], cache["ProLM"][f][te]),
             "p_top": (cache["P"][tr][:, top], cache["P"][te][:, top]),
             "p_pca": lf["p_pca"], "p_mod": lf["p_mod"]}
        B.update({k: v for k, v in lf.items() if k.startswith("p_") and k not in B})
        if "p_reg" in lf:
            rt = welch_top(lf["p_reg"][0], ytr, K_TOP)
            B["p_regtop"] = (lf["p_reg"][0][:, rt], lf["p_reg"][1][:, rt])
        for arm in arms:
            auc, C = fit_score([B[b][0] for b in ARMS[arm]], [B[b][1] for b in ARMS[arm]], ytr, yte, tune,
                               weight=not arm.endswith("_unweighted"), scores=arm.startswith("S_"))
            out.append(dict(fold=f, arm=arm, auroc=auc, C=C))
        out.append(dict(fold=f, arm="_top20_ids", ids=[cache["prot_ids"][i] for i in top]))
    return out


def load(cohort):
    d = FUS / cohort
    folds = pd.read_csv(d / "folds.csv")
    eids = folds["eid"].tolist()
    idx = {e: i for i, e in enumerate(eids)}
    expr = pd.read_csv(EXPR / cohort / "expression.csv").set_index("eid").loc[eids]
    c = dict(eids=eids, prot_ids=list(expr.columns), tr={}, te={}, G_n2v={}, ProLM={})
    P = expr.to_numpy(float)
    nan = np.isnan(P)
    c["n_nan"] = int(nan.sum())
    c["P"] = P
    for f in sorted(int(x) for x in folds["fold"].unique()):
        fd = d / f"fold{f}"
        tr = [idx[e] for e in (fd / f"{cohort}_fold{f}_train.txt").read_text().split()]
        te = [idx[e] for e in (fd / f"{cohort}_fold{f}_test.txt").read_text().split()]
        assert set(te) == set(np.where(folds["fold"] == f)[0]) and not set(tr) & set(te)
        c["tr"][f], c["te"][f] = np.array(tr), np.array(te)
        g = pd.read_csv(fd / "genome_embeddings_node2vec.csv").set_index("eid").loc[eids]
        p = pd.read_csv(fd / "protein_embeddings.csv").set_index("eid").loc[eids]
        c["G_n2v"][f], c["ProLM"][f] = g.to_numpy(float), p.to_numpy(float)
        if f == 0:
            c["G_raw"] = pd.read_csv(fd / "genome_embeddings_raw.csv").set_index("eid").loc[eids].to_numpy(float)
    if nan.any():  # impute train-free: column median over all patients is label-free but transductive -> refuse
        raise SystemExit(f"{cohort}: {nan.sum()} missing protein values; add fold-internal imputation first")
    if GROUPED:
        pf = pd.read_csv(SYN / cohort / "proteins/protein_features.tsv", sep="\t").set_index("protein_id").loc[c["prot_ids"]]
        arm = pd.read_csv(SYN / cohort / "graph/nodes_block.csv").set_index("id")["arm"]
        pf["arm"] = arm.loc[pf["block_id"]].to_numpy()
        e = pd.read_csv(SYN / cohort / "builder/edges_protein_in_region.csv")
        e["interval"] = e["target"].str.replace(r"_cluster\d+$", "", regex=True)   # GAIN/LOSS nodes of one interval
        e = e.drop_duplicates(["source", "interval"])
        pidx = {p: i for i, p in enumerate(c["prot_ids"])}
        def mean_matrix(pairs):                       # pairs: (protein index, group) -> proteins x groups, rows of 1/size
            gs = sorted({g for _, g in pairs}); gi = {g: j for j, g in enumerate(gs)}
            G = np.zeros((len(pidx), len(gs)))
            for i, g in pairs: G[i, gi[g]] = 1.0
            return G / G.sum(0, keepdims=True), gs
        c["groups"] = {}
        for name, pairs in [("blk", [(pidx[p], b) for p, b in pf["block_id"].items()]),
                            ("arm", [(pidx[p], a) for p, a in pf["arm"].items()]),
                            ("reg", [(pidx[p], r) for p, r in zip(e["source"], e["interval"])])]:
            c["groups"][name], gs = mean_matrix(pairs)
        G = c["groups"]["reg"]
        c["regions"] = [np.flatnonzero(G[:, j]) for j in range(G.shape[1])]
        c["group_sizes"] = {k: int(v.shape[1]) for k, v in c["groups"].items()}
        c["proteins_without_region"] = int((G.sum(1) == 0).sum())
    c["y"] = {}
    for L in LABELS:
        lab = pd.read_csv(d / "labels" / f"labels_{L}.csv").set_index("eid").loc[eids, "label"].to_numpy(int)
        c["y"][L] = lab
    return c


def check_top20(c, cohort, res, L):
    """Our fold-internal top-20 must equal the shared fusion input's columns (same Welch t rule)."""
    d = FUS / cohort
    bad = []
    for r in res:
        if r["arm"] == "_top20_ids":
            ref = (d / f"fold{r['fold']}" / f"protein_{L}_columns.txt").read_text().split()
            if set(ref) != set(r["ids"]):
                bad.append(r["fold"])
    return bad


GROUPED = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--grouped", action="store_true", help="add the position-grouped protein arms (GROUPED_ARMS)")
    a = ap.parse_args()
    global GROUPED
    GROUPED = a.grouped
    if GROUPED:
        ARMS.update(GROUPED_ARMS)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, nulls, tracker, info = [], [], [], {}
    for cohort in ["cohort_n200", "cohort_n100"]:
        c = load(cohort)
        labels = [L for L in LABELS if not (L == "SUB2" and cohort != "cohort_n200")]
        for L in labels:
            res = run_label(c, c["y"][L], tune=True, arms=list(ARMS))
            bad = check_top20(c, cohort, res, L)
            if bad:
                print(f"WARNING {cohort} {L}: top-20 differs from fusion input in folds {bad}", file=sys.stderr)
            for r in res:
                if r["arm"] != "_top20_ids":
                    rows.append(dict(cohort=cohort, label=L, **r))
            # answer key AFTER fitting: was the planted tracker among each fold's top 20?
            pp = pd.read_csv(KEY / cohort / "proteins/planted_proteins.tsv", sep="\t")
            tgt = {"MOT1_A": "latent_loss_MOT1_A", "MOT2_A": "latent_loss_MOT2_A", "MOT1_B": "MOT1_B",
                   "SUB2": "SUB2_member"}.get(L)
            if tgt:
                trk = pp.loc[(pp.direct_target == tgt) & pp.kind.str.contains("tracker"), "protein_id"].tolist()
                dec = pp.loc[(pp.direct_target == tgt) & (pp.kind == "decoy"), "protein_id"].tolist()
                sel = [r["ids"] for r in res if r["arm"] == "_top20_ids"]
                tracker.append(dict(cohort=cohort, label=L, trackers=";".join(trk),
                                    tracker_in_top20_folds=sum(any(t in s for t in trk) for s in sel),
                                    decoy_in_top20_folds=sum(any(t in s for t in dec) for s in sel), n_folds=len(sel)))
            nul = pp.loc[pp.kind == "molecular null", "protein_id"]
            if L == "NULL_INDEP_A":
                sel = [r["ids"] for r in res if r["arm"] == "_top20_ids"]
                tracker.append(dict(cohort=cohort, label=L, trackers="(none planted)",
                                    null_proteins_in_top20_mean=float(np.mean([len(set(s) & set(nul)) for s in sel])),
                                    n_folds=len(sel)))
        # permutation null: permute the NULL_INDEP_A labels (prevalence kept), same tuned pipeline
        if a.n_perm > 0:
            y0 = c["y"]["NULL_INDEP_A"]
            for f in c["tr"]:
                label_free_blocks(c, f)          # fill cache before forking
            rng = np.random.default_rng(SEED)
            perms = [rng.permutation(y0) for _ in range(a.n_perm)]
            pres = Parallel(n_jobs=a.jobs)(delayed(run_label)(c, yp, True, list(ARMS)) for yp in perms)
            for i, res in enumerate(pres):
                df = pd.DataFrame([r for r in res if r["arm"] != "_top20_ids"])
                for arm, m in df.groupby("arm")["auroc"].mean().items():
                    nulls.append(dict(cohort=cohort, perm=i, arm=arm, mean_auroc=m))
        info[cohort] = dict(group_sizes=c.get("group_sizes"), proteins_without_region=c.get("proteins_without_region"),
                            n=len(c["eids"]), n_proteins=len(c["prot_ids"]), genome_raw_cols=c["G_raw"].shape[1],
                            pca20_var_explained_by_fold={f: c[("lf", f)]["pca_var"] for f in c["tr"]},
                            module_size_range_by_fold={f: [min(c[("lf", f)]["mod_sizes"]), max(c[("lf", f)]["mod_sizes"])] for f in c["tr"]},
                            positives={L: int(c["y"][L].sum()) for L in labels},
                            input_sha={"expression": sha(EXPR / cohort / "expression.csv"),
                                       "folds": sha(FUS / cohort / "folds.csv")})
    R = pd.DataFrame(rows); R.to_csv(out / "per_fold_auroc.csv", index=False)
    S = (R.groupby(["cohort", "label", "arm"])["auroc"].agg(["mean", "std", "count"]).reset_index())
    S.to_csv(out / "summary_auroc.csv", index=False)
    pd.DataFrame(tracker).to_csv(out / "tracker_selection.csv", index=False)
    if nulls:
        N = pd.DataFrame(nulls); N.to_csv(out / "permutation_null.csv", index=False)
        N.groupby(["cohort", "arm"])["mean_auroc"].describe(percentiles=[.025, .5, .975]).to_csv(out / "permutation_null_summary.csv")
    info.update(settings=dict(K_TOP=K_TOP, K_PCA=K_PCA, K_MOD=K_MOD, Cs=CS.tolist(), seed=SEED, n_perm=a.n_perm,
                              classifier="L2 logistic, C by inner stratified 5-fold CV AUROC on training patients",
                              concat="z-score each block on training patients, scale block by 1/sqrt(p) (except *_unweighted); S_ = mean of per-block models' logits, z-scored on training logits"),
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                              sklearn=sklearn.__version__), script_sha=sha(__file__), runtime_s=round(time.time() - t0))
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str))
    print(S.pivot_table(index=["cohort", "arm"], columns="label", values="mean").round(2).to_string())


if __name__ == "__main__":
    main()
