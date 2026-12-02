"""Experiment 2: leave-one-study-out (LOSO) malignant vs non-malignant classification on frozen FM embeddings,
alongside the three preliminary baselines recomputed in the same run.  Run in env.

Matches prelim_analysis.py: the same 47,139 cells (data/fm_subsample_seed0_cap3000.h5ad), labels
(cell_type == "malignant cell"), study order (results/audit_by_study.csv) and eligibility (held-out study needs
>= 20 malignant and >= 20 non-malignant cells -> 12 folds). Each fold trains on all cells of the other 15 studies
and tests only on the held-out study.

Baselines: code copied from prelim_analysis.py (train-only HVGs, StandardScaler, clip +-10, PCA 50; kNN k=15,
LR max_iter 2000 on PCs, LR max_iter 500 on HVGs).
FM embeddings: the same steps minus HVG/PCA. StandardScaler is fit on training cells only and clipped at +-10,
then kNN (k=15) and LR (max_iter 2000, the PCA + LR setting). All other sklearn defaults are unchanged.
Scores for AUROC: predict_proba of the malignant class.

Usage: python loso_fm.py <subsample.h5ad> <embeddings_dir> <out_dir>
Outputs: folds/<study>_{metrics.csv,predictions.csv.gz} written as each fold finishes (finished folds are skipped on rerun),
         loso_metrics.csv (one row per study x method), predictions.csv.gz (one row per test cell x method),
         baseline_check.csv (recomputed baselines vs results/loso_results.csv), run_info.json
"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd, anndata, scanpy as sc
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.exceptions import ConvergenceWarning

H5, EMB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
FMS = {"scgpt_human": "scGPT", "scgpt_pancancer": "scGPT cancer",
       "geneformer_v2_104m": "Geneformer", "geneformer_v2_104m_clcancer": "Geneformer cancer"}

ad = anndata.read_h5ad(H5)
del ad.layers["counts"]                                     # not needed here; saves ~1 GB
ids = ad.obs_names.values.astype(str)
S = ad.obs["study"].values.astype(str); Y = ad.obs["malignant"].values.astype(int)
meta_cols = [c for c in ["cell_type", "annotation_level_3", "assay", "donor_id"] if c in ad.obs]
meta = ad.obs[meta_cols].astype(str)

emb = {}
for key, label in FMS.items():
    p = os.path.join(EMB, key, "embeddings.npz")
    if not os.path.exists(p):
        log(f"MISSING {p}: {label} skipped"); continue
    z = np.load(p); pos = pd.Series(np.arange(len(z["cell_id"])), index=z["cell_id"].astype(str))
    assert pos.index.is_unique and set(ids) <= set(pos.index), f"{key}: cell IDs do not cover the subsample"
    E = z["emb"][pos.loc[ids].values].astype(np.float64)
    assert np.isfinite(E).all(), f"{key}: non-finite values"
    emb[label] = E
    log(f"{label}: {E.shape}")

aud = pd.read_csv("results/audit_by_study.csv", index_col=0) if os.path.exists("results/audit_by_study.csv") else None
order = list(aud.index) if aud is not None else sorted(set(S))


def metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"balanced_accuracy": balanced_accuracy_score(y, pred), "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp), "f1": f1_score(y, pred, zero_division=0),
            "auroc": roc_auc_score(y, score), "tn": tn, "fp": fp, "fn": fn, "tp": tp}


EXPECTED = ["PCA + kNN", "PCA + LR", "HVG + LR"] + [f"{l} + {c}" for l in emb for c in ["kNN", "LR"]]
FD = os.path.join(OUT, "folds"); os.makedirs(FD, exist_ok=True)
conv = []
for s in order:
    te = S == s; tr = ~te
    if Y[te].sum() < 20 or (1 - Y[te]).sum() < 20:
        log(f"skip {s}: needs >=20 malignant and >=20 non-malignant cells"); continue
    fm, fp_ = os.path.join(FD, f"{s}_metrics.csv"), os.path.join(FD, f"{s}_predictions.csv.gz")
    if os.path.exists(fm) and os.path.exists(fp_) and set(pd.read_csv(fm).method) == set(EXPECTED):
        log(f"{s}: already complete in {FD} (resume)"); continue
    out = {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        # ---- baselines: identical to prelim_analysis.py
        hv = sc.pp.highly_variable_genes(anndata.AnnData(X=ad.X[tr]), n_top_genes=2000, flavor="seurat",
                                         inplace=False)["highly_variable"].values
        Xtr = ad.X[tr][:, hv].toarray(); Xte = ad.X[te][:, hv].toarray()
        scl = StandardScaler().fit(Xtr)
        Ztr = np.clip(scl.transform(Xtr), -10, 10); Zte = np.clip(scl.transform(Xte), -10, 10)
        pca = PCA(n_components=50, random_state=0).fit(Ztr)
        Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
        for m, clf, A, B in [("PCA + kNN", KNeighborsClassifier(n_neighbors=15), Ptr, Pte),
                             ("PCA + LR", LogisticRegression(max_iter=2000), Ptr, Pte),
                             ("HVG + LR", LogisticRegression(max_iter=500), Ztr, Zte)]:
            clf.fit(A, Y[tr]); out[m] = (clf.predict(B), clf.predict_proba(B)[:, 1])
        # ---- foundation-model embeddings
        for label, E in emb.items():
            sc_ = StandardScaler().fit(E[tr])                # training cells only
            Etr = np.clip(sc_.transform(E[tr]), -10, 10); Ete = np.clip(sc_.transform(E[te]), -10, 10)
            for cname, clf in [("kNN", KNeighborsClassifier(n_neighbors=15)), ("LR", LogisticRegression(max_iter=2000))]:
                clf.fit(Etr, Y[tr]); out[f"{label} + {cname}"] = (clf.predict(Ete), clf.predict_proba(Ete)[:, 1])
        cw = [f"{s}: {x.message}" for x in w if issubclass(x.category, ConvergenceWarning)]
    rows, preds = [], []
    for m, (p, sco) in out.items():
        r = {"study": s, "method": m, **metrics(Y[te], p, sco), "n_test": int(te.sum()),
             "n_malignant": int(Y[te].sum()), "n_nonmalignant": int((1 - Y[te]).sum()), "n_train": int(tr.sum())}
        rows.append(r)
        preds.append(pd.DataFrame({"cell_id": ids[te], "study": s, "method": m, "y_true": Y[te], "y_pred": p,
                                   "score_malignant": sco.round(5), **{c: meta[c].values[te] for c in meta_cols}}))
    # save this fold now (predictions first, metrics last: a fold counts as done only once its metrics file exists)
    pd.concat(preds).to_csv(fp_ + ".tmp.gz", index=False); os.replace(fp_ + ".tmp.gz", fp_)
    pd.DataFrame(rows).to_csv(fm + ".tmp", index=False, float_format="%.6f"); os.replace(fm + ".tmp", fm)
    with open(os.path.join(FD, f"{s}_convergence_warnings.txt"), "w") as fh:
        fh.write("\n".join(cw))
    log(f"{s}: " + "  ".join(f"{m} {balanced_accuracy_score(Y[te], p):.3f}" for m, (p, _) in out.items()))

# ---- combine the per-fold files (in study order)
done = [s for s in order if os.path.exists(os.path.join(FD, f"{s}_metrics.csv"))]
res = pd.concat([pd.read_csv(os.path.join(FD, f"{s}_metrics.csv")) for s in done])
res = res[res.method.isin(EXPECTED)]
res.to_csv(f"{OUT}/loso_metrics.csv", index=False, float_format="%.4f")
pd.concat([pd.read_csv(os.path.join(FD, f"{s}_predictions.csv.gz")) for s in done]).to_csv(f"{OUT}/predictions.csv.gz", index=False)
for s in done:
    p = os.path.join(FD, f"{s}_convergence_warnings.txt")
    if os.path.exists(p):
        conv += [l for l in open(p).read().splitlines() if l]

# recomputed baselines vs the existing results file (same machine/environment -> expect identical)
chk = None
if os.path.exists("results/loso_results.csv"):
    old = pd.read_csv("results/loso_results.csv")
    chk = old.merge(res[["study", "method", "balanced_accuracy"]], on=["study", "method"], suffixes=("_existing", "_recomputed"))
    chk["abs_diff"] = (chk.balanced_accuracy_existing - chk.balanced_accuracy_recomputed.round(4)).abs()
    chk.to_csv(f"{OUT}/baseline_check.csv", index=False)
    log(f"baseline check vs results/loso_results.csv: {len(chk)} rows, max |diff| {chk.abs_diff.max():.4f}")
summ = res.groupby("method")[["balanced_accuracy", "auroc", "sensitivity", "specificity", "f1"]].median().round(3)
print(summ.sort_values("balanced_accuracy", ascending=False).to_string())
json.dump({"h5ad": os.path.abspath(H5), "embeddings_used": {k: v for k, v in FMS.items() if v in emb},
           "n_cells": int(len(ids)), "n_folds": int(res.study.nunique()), "folds": list(res.study.unique()),
           "methods": list(res.method.unique()), "convergence_warnings": conv,
           "baseline_check_max_abs_diff": None if chk is None else float(chk.abs_diff.max()),
           "runtime_s": round(time.time() - t0)}, open(f"{OUT}/run_info.json", "w"), indent=1)
log(f"done. {len(conv)} convergence warnings. Outputs in {OUT}")
