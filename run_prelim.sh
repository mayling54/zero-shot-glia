#!/bin/bash
# EN.601.649 preliminary report: download Core GBmap, audit it, run leave-one-study-out baselines.
# Usage: bash run_prelim.sh   (from anywhere; optional: STUDY_COL=<column> CAP=<cells per study>)
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR" || exit 1
mkdir -p data results
exec > >(tee "$DIR/run_log.txt") 2>&1
echo "Run started: $(date)"
echo "== 1/3 Environment (separate from the Geneformer one) =="
[ -x "$DIR/env/bin/python" ] || python3 -m venv "$DIR/env" || { echo "[FAIL] venv"; exit 1; }
PY="$DIR/env/bin/python"
"$PY" -m pip install -q cellxgene-census s3fs scanpy scikit-learn matplotlib h5py anndata || { echo "[FAIL] install"; exit 1; }
"$PY" -m pip list 2>/dev/null | grep -iE "^(cellxgene-census|anndata|scanpy|scikit-learn|s3fs|fsspec) "
echo "== 2/3 Download Core GBmap (8.18 GB; skipped if already complete) =="
caffeinate -i "$PY" "$DIR/download_gbmap.py" "$DIR/data/core_gbmap.h5ad" || { echo "[FAIL] download. Paste this output to Claude."; exit 1; }
echo "== 3/3 Data audit + leave-one-study-out baselines =="
caffeinate -i "$PY" "$DIR/prelim_analysis.py" "$DIR/data/core_gbmap.h5ad" "$DIR/results" "${STUDY_COL:-}" "${CAP:-3000}" 2>&1 | grep -vE "FutureWarning|warnings.warn"
echo "Run finished: $(date)"
