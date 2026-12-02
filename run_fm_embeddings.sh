#!/bin/bash
# Experiment 1: frozen embeddings for the 47,139-cell subsample, one checkpoint at a time.
# Safe to rerun: finished chunks/checkpoints are skipped (resume). Log: results/fm/embed_log.txt
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"; cd "$DIR" || exit 1
export PYTHONPATH="$DIR"
H=data/fm_subsample_seed0_cap3000.h5ad; T=results/fm/geneformer_tokens; E=results/fm/embeddings; G=models/Geneformer
mkdir -p results/fm
exec > >(tee -a results/fm/embed_log.txt) 2>&1
echo "== start $(date)"
[ -f "$H" ] || env/bin/python prepare_fm_data.py data/core_gbmap.h5ad "$H" || exit 1
step() { echo "== $1 $(date)"; shift; caffeinate -i "$@" 2>&1 | grep -vE "Warning|warnings.warn|torchtext|TORCHTEXT" || true; }
step scgpt_human      env-scgpt/bin/python embed_scgpt.py "$H" models/scGPT_human scgpt_human "$E"
step scgpt_pancancer  env-scgpt/bin/python embed_scgpt.py "$H" models/scGPT_pancancer scgpt_pancancer "$E"
step gf_tokenize      env-geneformer/bin/python embed_geneformer.py tokenize "$H" "$T"
step geneformer_v2_104m           env-geneformer/bin/python embed_geneformer.py embed "$T" "$G/Geneformer-V2-104M" geneformer_v2_104m "$E"
step geneformer_v2_104m_clcancer  env-geneformer/bin/python embed_geneformer.py embed "$T" "$G/Geneformer-V2-104M_CLcancer" geneformer_v2_104m_clcancer "$E"
for n in scgpt_human scgpt_pancancer geneformer_v2_104m geneformer_v2_104m_clcancer; do
  [ -f "$E/$n/embeddings.npz" ] && echo "OK   $n" || echo "MISSING $n"
done
echo "== end $(date)"
