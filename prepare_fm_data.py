"""Build the reusable 47,139-cell subsample used by the foundation-model (FM) experiments.

Reproduces the stratified subsample in prelim_analysis.py exactly (study column 'author', seed 0,
up to 3,000 cells per study, studies visited in np.unique order) and saves it as one AnnData:
  X                 log1p(normalize_total 1e4) of the raw counts (per cell; nothing fitted across cells)
  layers["counts"]  raw integer counts from raw/X of the source file (CSR, float32)
  obs               every original obs column + study, malignant, n_counts, source_row; index = original cell IDs
  var               raw/var; index = Ensembl IDs; adds ensembl_id and gene_symbol (= feature_name)
All 27,983 genes are kept (no HVG restriction).

Usage: python prepare_fm_data.py <core_gbmap.h5ad> <out.h5ad> [--force]
"""
import sys, os, json, time
import numpy as np, pandas as pd, h5py, anndata, scanpy as sc
try:
    from anndata.io import read_elem, sparse_dataset
except ImportError:
    from anndata.experimental import read_elem, sparse_dataset

H5, OUT = sys.argv[1], sys.argv[2]
FORCE = "--force" in sys.argv
STUDY, CAP, SEED = "author", 3000, 0          # identical to the main preliminary run (results/run_info.json)
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

if os.path.exists(OUT) and not FORCE:
    a = anndata.read_h5ad(OUT, backed="r")
    log(f"exists, not rebuilding: {OUT} ({a.shape[0]:,} cells x {a.shape[1]:,} genes). Pass --force to rebuild.")
    sys.exit(0)

f = h5py.File(H5, "r")
obs = read_elem(f["obs"])
study = obs[STUDY].astype(str).values
malig = (obs["cell_type"].astype(str) == "malignant cell").values

# ---- same subsample as prelim_analysis.py (same rng, same call order)
rng = np.random.default_rng(SEED)
idx = []
for s in np.unique(study):
    w = np.where(study == s)[0]
    idx.append(w if len(w) <= CAP else rng.choice(w, CAP, replace=False))
idx = np.sort(np.concatenate(idx))
log(f"subsample: {len(idx):,} cells (cap {CAP}/study, seed {SEED})")
assert len(idx) == 47139, f"expected 47,139 cells as in results/run_info.json, got {len(idx)}"

counts = sparse_dataset(f["raw/X"])[idx].astype(np.float32)
var = read_elem(f["raw/var"])
f.close()
assert np.allclose(counts.data[:200000], np.round(counts.data[:200000])), "raw/X is not integer-valued"
log(f"counts: {counts.shape[0]:,} x {counts.shape[1]:,}, nnz {counts.nnz:,}")

o = obs.iloc[idx].copy()
o["source_row"] = idx                         # row in the full GBmap file
o["study"] = study[idx]
o["malignant"] = malig[idx]
o["n_counts"] = np.asarray(counts.sum(axis=1)).ravel()
o.index = o.index.astype(str)
assert o.index.is_unique, "cell IDs are not unique"
var = var.copy(); var.index = var.index.astype(str)
var["ensembl_id"] = var.index
var["gene_symbol"] = var["feature_name"].astype(str)

ad = anndata.AnnData(X=counts.copy(), obs=o, var=var, layers={"counts": counts})
sc.pp.normalize_total(ad, target_sum=1e4)     # same per-cell transform as prelim_analysis.py
sc.pp.log1p(ad)
ad.uns["fm_subsample"] = {"source_h5ad": os.path.abspath(H5), "study_column": STUDY, "cap_per_study": CAP,
                          "seed": SEED, "counts_from": "raw/X", "X": "log1p(normalize_total target_sum=1e4)"}
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
tmp = OUT + ".tmp"
ad.write_h5ad(tmp, compression="lzf"); os.replace(tmp, OUT)
pd.Series(o.index, name="cell_id").to_csv(os.path.splitext(OUT)[0] + "_cell_ids.csv", index=False)
summ = o.groupby("study").agg(n=("malignant", "size"), n_malignant=("malignant", "sum"))
print(summ.to_string())
log(f"wrote {OUT}: {ad.shape[0]:,} cells x {ad.shape[1]:,} genes, {int(o.malignant.sum()):,} malignant")
