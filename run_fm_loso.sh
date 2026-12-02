#!/bin/bash
# Experiment 2: LOSO classification on the four FM embeddings + baselines, then tables/figures.
# Resumable: finished folds are kept in results/fm/loso/folds/ and skipped. Log: results/fm/loso/loso_log.txt
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$DIR" || exit 1
E=results/fm/embeddings; OUT=results/fm/loso; mkdir -p "$OUT"
exec >> "$OUT/loso_log.txt" 2>&1
echo "== start $(date)"
for n in scgpt_human scgpt_pancancer geneformer_v2_104m geneformer_v2_104m_clcancer; do
  env/bin/python -c "import json,sys; c=json.load(open('$E/$n/meta.json'))['checks']; sys.exit(0 if c['all_ok'] and c['n_cells']==47139 else 1)" \
    || { echo "[STOP] $n embeddings missing or failed checks"; exit 1; }
done
PYTHONUNBUFFERED=1 caffeinate -i env/bin/python loso_fm.py data/fm_subsample_seed0_cap3000.h5ad "$E" "$OUT" 2>&1 \
  | grep --line-buffered -vE "FutureWarning|warnings.warn" || exit 1
PYTHONUNBUFFERED=1 env/bin/python plot_fm_results.py "$OUT" || exit 1
echo "== end $(date)"
