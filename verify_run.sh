#!/bin/bash
# Verification pass: follow-up checks, two more random subsamples, and a larger subsample.
DIR="$(cd "$(dirname "$0")" && pwd)"; PY="$DIR/env/bin/python"; H5="$DIR/data/core_gbmap.h5ad"; R="$DIR/results"
exec > >(tee "$DIR/verify_log.txt") 2>&1
echo "Verify started: $(date)"
echo "== 1/4 Follow-up: cell types, label check, errors in hard studies =="
caffeinate -i "$PY" "$DIR/followup.py" "$H5" "$R" 2>&1 | grep -vE "Warning|warnings.warn"
for s in 1 2; do
  echo "== Robustness: seed $s (cap 3000) =="
  caffeinate -i "$PY" "$DIR/robustness_analysis.py" "$H5" "$R/seed$s" author 3000 $s 2>&1 | grep -E "subsample|median|^HVG|^PCA|skip" 
done
echo "== Robustness: cap 6000 (seed 0) =="
caffeinate -i "$PY" "$DIR/robustness_analysis.py" "$H5" "$R/cap6000" author 6000 0 2>&1 | grep -E "subsample|median|^HVG|^PCA|skip"
echo "== Comparison =="
"$PY" "$DIR/compare_runs.py" "$R" 2>&1 | grep -v Warning
echo "Verify finished: $(date)"
