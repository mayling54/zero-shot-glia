"""EN.601.649 preliminary report: Core GBmap data audit + leave-one-study-out PCA/HVG baselines.
Usage: python prelim_analysis.py <core_gbmap.h5ad> <out_dir> [study_column] [cap_per_study]
"""
import sys, os, json, time
import numpy as np, pandas as pd, h5py
import anndata
try:
    from anndata.io import read_elem, sparse_dataset
except ImportError:
    from anndata.experimental import read_elem, sparse_dataset
import scanpy as sc
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H5, OUT = sys.argv[1], sys.argv[2]
STUDY = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None
CAP = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
os.makedirs(OUT, exist_ok=True)
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0
rng = np.random.default_rng(SEED)
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

f = h5py.File(H5, "r")
obs = read_elem(f["obs"])
log(f"obs: {obs.shape[0]:,} cells, {obs.shape[1]} columns")
nunq = {c: obs[c].nunique() for c in obs.columns}
for c in obs.columns:
    ex = ", ".join(map(str, pd.Series(obs[c].astype(str).unique()[:3])))
    print(f"   {c}: {nunq[c]} unique (e.g. {ex})")

# ---- pick the study column
if STUDY is None:
    keys = ["author", "study", "dataset", "source", "publication", "batch"]
    cand = [c for c in obs.columns if any(k in c.lower() for k in keys) and 8 <= nunq[c] <= 40]
    cand.sort(key=lambda c: (nunq[c] != 16, abs(nunq[c] - 16)))
    if not cand:
        sys.exit("[STOP] Could not find a study column. Paste this output to Claude, then rerun with the column name as the 3rd argument.")
    STUDY = cand[0]
log(f"study column: '{STUDY}' ({nunq[STUDY]} studies)")
for need in ["cell_type", "assay", "donor_id"]:
    if need not in obs.columns:
        sys.exit(f"[STOP] obs has no '{need}' column. Paste this output to Claude.")

study = obs[STUDY].astype(str).values
malig = (obs["cell_type"].astype(str) == "malignant cell").values

# ---- data audit (all cells)
aud = (pd.DataFrame({"study": study, "malignant": malig, "assay": obs["assay"].astype(str).values,
                     "donor": obs["donor_id"].astype(str).values})
       .groupby("study").agg(n_cells=("malignant", "size"), n_malignant=("malignant", "sum"),
                             n_donors=("donor", "nunique"),
                             assay=("assay", lambda s: "; ".join(sorted(s.unique())))))
aud["n_nonmalignant"] = aud["n_cells"] - aud["n_malignant"]
aud["frac_malignant"] = (aud["n_malignant"] / aud["n_cells"]).round(3)
aud = aud.sort_values("n_cells", ascending=False)
aud.to_csv(f"{OUT}/audit_by_study.csv")
ct = pd.crosstab(pd.Series(study, name="study"), obs["cell_type"].astype(str).rename("cell_type"))
ct.to_csv(f"{OUT}/celltype_by_study.csv")
print(aud.to_string())
log(f"totals: {len(obs):,} cells, {int(malig.sum()):,} malignant ({malig.mean():.1%})")

# ---- counts matrix: prefer raw/X
grp = "raw/X" if "raw" in f and "X" in f["raw"] else "X"
node = f[grp]
if isinstance(node, h5py.Group):
    enc = node.attrs.get("encoding-type", "")
    d = node["data"][: min(200000, node["data"].shape[0])]
else:
    enc = "dense"
    d = node[:50, :].ravel()
is_int = bool(np.allclose(d, np.round(d)))
log(f"counts from '{grp}' ({enc}); integer-valued: {is_int}")
var = read_elem(f["raw/var"]) if grp == "raw/X" else read_elem(f["var"])

# ---- stratified subsample: up to CAP cells per study
idx = []
for s in np.unique(study):
    w = np.where(study == s)[0]
    idx.append(w if len(w) <= CAP else rng.choice(w, CAP, replace=False))
idx = np.sort(np.concatenate(idx))
log(f"subsample: {len(idx):,} cells (cap {CAP}/study)")

def read_rows(node, rows):
    if not isinstance(node, h5py.Group):
        import scipy.sparse as sp
        return sp.csr_matrix(node[rows, :])
    try:
        return sparse_dataset(node)[rows]
    except Exception as e:
        log(f"sparse_dataset indexing failed ({e}); using manual row reader")
        import scipy.sparse as sp
        ip = node["indptr"][:]
        data, ind, ptr = [], [], [0]
        for r in rows:
            a, b = ip[r], ip[r + 1]
            data.append(node["data"][a:b]); ind.append(node["indices"][a:b]); ptr.append(ptr[-1] + (b - a))
        shape = (len(rows), node.attrs["shape"][1])
        return sp.csr_matrix((np.concatenate(data), np.concatenate(ind), np.array(ptr)), shape=shape)

X = read_rows(node, idx).astype(np.float32)
f.close()
ad = anndata.AnnData(X=X, var=pd.DataFrame(index=var.index.astype(str)))
ad.obs["study"] = study[idx]; ad.obs["malignant"] = malig[idx]
log(f"matrix: {ad.shape[0]:,} cells x {ad.shape[1]:,} genes")
sc.pp.normalize_total(ad, target_sum=1e4)   # per cell: no information shared across cells
sc.pp.log1p(ad)

# ---- leave-one-study-out baselines (malignant vs non-malignant)
rows = []
S = ad.obs["study"].values; Y = ad.obs["malignant"].values.astype(int)
for s in aud.index:
    te = S == s; tr = ~te
    if Y[te].sum() < 20 or (1 - Y[te]).sum() < 20:
        log(f"skip {s}: needs >=20 malignant and >=20 non-malignant cells")
        continue
    tmp = anndata.AnnData(X=ad.X[tr])
    hv = sc.pp.highly_variable_genes(tmp, n_top_genes=2000, flavor="seurat", inplace=False)["highly_variable"].values
    Xtr = ad.X[tr][:, hv].toarray(); Xte = ad.X[te][:, hv].toarray()
    scl = StandardScaler().fit(Xtr)
    Ztr = np.clip(scl.transform(Xtr), -10, 10); Zte = np.clip(scl.transform(Xte), -10, 10)
    pca = PCA(n_components=50, random_state=0).fit(Ztr)
    Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
    preds = {
        "PCA + kNN": KNeighborsClassifier(n_neighbors=15).fit(Ptr, Y[tr]).predict(Pte),
        "PCA + LR": LogisticRegression(max_iter=2000).fit(Ptr, Y[tr]).predict(Pte),
        "HVG + LR": LogisticRegression(max_iter=500).fit(Ztr, Y[tr]).predict(Zte),
    }
    for m, p in preds.items():
        rows.append({"study": s, "method": m, "balanced_accuracy": round(balanced_accuracy_score(Y[te], p), 4),
                     "n_test": int(te.sum()), "n_malignant": int(Y[te].sum()), "n_nonmalignant": int((1 - Y[te]).sum())})
    log(f"{s}: " + "  ".join(f"{m} {balanced_accuracy_score(Y[te], p):.3f}" for m, p in preds.items()))
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/loso_results.csv", index=False)
summ = res.groupby("method")["balanced_accuracy"].agg(["median", "min", "max", "count"]).round(3)
print(summ.to_string()); summ.to_csv(f"{OUT}/loso_summary.csv")

json.dump({"h5ad": H5, "study_column": STUDY, "counts_group": grp, "counts_integer": is_int,
           "cap_per_study": CAP, "seed": SEED, "n_cells_total": int(len(obs)), "n_cells_used": int(len(idx)),
           "n_genes": int(ad.shape[1]), "n_studies": int(len(aud)), "n_folds_scored": int(res["study"].nunique()) if len(res) else 0,
           "runtime_s": round(time.time() - t0), "obs_columns": list(map(str, obs.columns))},
          open(f"{OUT}/run_info.json", "w"), indent=1)

# ---- quick-look figure (final figure is rebuilt from the CSVs)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
a = aud.sort_values("n_cells")
ax[0].barh(a.index, a["n_nonmalignant"], label="non-malignant", color="#7a9cc6")
ax[0].barh(a.index, a["n_malignant"], left=a["n_nonmalignant"], label="malignant", color="#c66b5d")
ax[0].set_xlabel("cells"); ax[0].legend(frameon=False); ax[0].set_title("Core GBmap cells per study")
for i, m in enumerate(res["method"].unique() if len(res) else []):
    r = res[res.method == m].set_index("study").reindex(a.index)
    ax[1].scatter(r["balanced_accuracy"], np.arange(len(a)) + (i - 1) * 0.2, label=m, s=18)
ax[1].set_yticks(range(len(a))); ax[1].set_yticklabels(a.index); ax[1].set_xlabel("balanced accuracy (held-out study)")
ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("Leave-one-study-out baselines")
fig.tight_layout(); fig.savefig(f"{OUT}/quicklook.png", dpi=150)
log(f"done. Outputs in {OUT}")
