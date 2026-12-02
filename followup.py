"""Follow-up for the preliminary report: cell types per study, label check, and errors in the two hardest held-out studies.
Usage: python followup.py <core_gbmap.h5ad> <out_dir>
"""
import sys, numpy as np, pandas as pd, h5py, anndata
try:
    from anndata.io import read_elem, sparse_dataset
except ImportError:
    from anndata.experimental import read_elem, sparse_dataset
import scanpy as sc
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

H5, OUT = sys.argv[1], sys.argv[2]
f = h5py.File(H5, "r")
obs = read_elem(f["obs"])
study = obs["author"].astype(str).values
ctype = obs["cell_type"].astype(str).values
malig = ctype == "malignant cell"

# 1) cell types per study (fixes the empty table: build from plain arrays)
ct = pd.crosstab(pd.Series(study, name="study"), pd.Series(ctype, name="cell_type"))
ct.to_csv(f"{OUT}/celltype_by_study.csv"); print(ct.to_string())

# 2) where do the malignant labels come from? compare with GBmap's own columns
for col in ["annotation_level_1", "iCNV"]:
    if col in obs.columns:
        t = pd.crosstab(pd.Series(np.where(malig, "malignant cell", "other cell types"), name="cell_type"),
                        pd.Series(obs[col].astype(str).values, name=col))
        t.to_csv(f"{OUT}/label_check_{col}.csv"); print(f"\n{col}:\n{t.to_string()}")

# 3) same subsample as the main run (same seed, same order)
rng = np.random.default_rng(0)
idx = []
for s in np.unique(study):
    w = np.where(study == s)[0]
    idx.append(w if len(w) <= 3000 else rng.choice(w, 3000, replace=False))
idx = np.sort(np.concatenate(idx))
X = sparse_dataset(f["raw/X"])[idx].astype(np.float32); f.close()
ad = anndata.AnnData(X=X); sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
S, Y, C = study[idx], malig[idx].astype(int), ctype[idx]
lvl3 = obs["annotation_level_3"].astype(str).values[idx] if "annotation_level_3" in obs.columns else C
rows = []
for s in ["Bhaduri2020", "Wu2020", "Zhao2020"]:
    te = S == s; tr = ~te
    if te.sum() == 0: continue
    hv = sc.pp.highly_variable_genes(anndata.AnnData(X=ad.X[tr]), n_top_genes=2000, flavor="seurat", inplace=False)["highly_variable"].values
    Xtr = ad.X[tr][:, hv].toarray(); Xte = ad.X[te][:, hv].toarray()
    scl = StandardScaler().fit(Xtr)
    Ztr = np.clip(scl.transform(Xtr), -10, 10); Zte = np.clip(scl.transform(Xte), -10, 10)
    pca = PCA(n_components=50, random_state=0).fit(Ztr)
    p = KNeighborsClassifier(n_neighbors=15).fit(pca.transform(Ztr), Y[tr]).predict(pca.transform(Zte))
    d = pd.DataFrame({"cell_type": C[te], "annotation_level_3": lvl3[te], "true_malignant": Y[te], "pred_malignant": p})
    d["correct"] = d.true_malignant == d.pred_malignant
    g = d.groupby(["cell_type", "annotation_level_3"]).agg(n=("correct", "size"), n_wrong=("correct", lambda x: int((~x).sum()))).reset_index()
    g["study"] = s; rows.append(g[g.n_wrong > 0].sort_values("n_wrong", ascending=False))
    sens = (p[Y[te] == 1] == 1).mean(); spec = (p[Y[te] == 0] == 0).mean()
    print(f"\n{s} (PCA + kNN): sensitivity {sens:.3f} (malignant called malignant), specificity {spec:.3f} (non-malignant called non-malignant)")
    print(g[g.n_wrong > 0].sort_values("n_wrong", ascending=False).head(8).to_string(index=False))
pd.concat(rows).to_csv(f"{OUT}/errors_hard_studies.csv", index=False)
print("\ndone")
