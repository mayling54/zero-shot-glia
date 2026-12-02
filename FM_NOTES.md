# Foundation-model experiments: setup, methods and status notes

Started 2026-12-01. Covers Experiment 1 (frozen embeddings from four checkpoints). Experiment 2 (LOSO
classification on those embeddings) is not built yet. The preliminary scripts and results are unchanged.
All new outputs go to `data/fm_*` and `results/fm/`.

## Files added

| File | Environment | Purpose |
|---|---|---|
| `prepare_fm_data.py` | `env` | Rebuilds the 47,139-cell subsample and saves it as one AnnData |
| `fm_common.py` | any | Shared helpers: device choice, resumable chunks, merge and checks |
| `embed_scgpt.py` | `env-scgpt` | scGPT CLS embeddings |
| `embed_geneformer.py` | `env-geneformer` | Geneformer V2 tokenisation (`tokenize`) and CLS embeddings (`embed`) |
| `run_fm_embeddings.sh` | | Runs all four extractions in sequence (resumable); log in `results/fm/embed_log.txt` |
| `loso_fm.py` | `env` | Experiment 2: LOSO metrics + per-cell predictions, baselines recomputed alongside |
| `plot_fm_results.py` | `env` | Per-study table, summary, Wilcoxon/Holm tests, four figures |
| `requirements_fm_{data,scgpt,geneformer}.txt` | | Exact `pip freeze` of each environment |
| `models/` | | Checkpoints (not in git; see hashes below) |

Run commands (from the project folder; `PYTHONPATH=.` so the scripts find `fm_common.py`):
```bash
env/bin/python prepare_fm_data.py data/core_gbmap.h5ad data/fm_subsample_seed0_cap3000.h5ad
PYTHONPATH=. env-scgpt/bin/python embed_scgpt.py data/fm_subsample_seed0_cap3000.h5ad models/scGPT_human scgpt_human results/fm/embeddings
PYTHONPATH=. env-scgpt/bin/python embed_scgpt.py data/fm_subsample_seed0_cap3000.h5ad models/scGPT_pancancer scgpt_pancancer results/fm/embeddings
PYTHONPATH=. env-geneformer/bin/python embed_geneformer.py tokenize data/fm_subsample_seed0_cap3000.h5ad results/fm/geneformer_tokens
PYTHONPATH=. env-geneformer/bin/python embed_geneformer.py embed results/fm/geneformer_tokens models/Geneformer/Geneformer-V2-104M geneformer_v2_104m results/fm/embeddings
PYTHONPATH=. env-geneformer/bin/python embed_geneformer.py embed results/fm/geneformer_tokens models/Geneformer/Geneformer-V2-104M_CLcancer geneformer_v2_104m_clcancer results/fm/embeddings
```
Add `--n-cells N` for a test run (a fixed random subset with seed 0, written to `<name>_testN/`). An interrupted run
resumes: chunks of 1,000 cells are written atomically and finished chunks are skipped.
Output: `results/fm/embeddings/<name>/embeddings.npz` (`emb`, `cell_id`) and `meta.json` (settings, timings, checks).

## Data: `data/fm_subsample_seed0_cap3000.h5ad`
- Same sampling as `prelim_analysis.py`: study column `author`, `np.random.default_rng(0)`, studies in `np.unique` order,
  up to 3,000 cells per study, giving **47,139 cells × 27,983 genes**. No HVG restriction.
- `layers["counts"]`: integer counts from `raw/X`. `X`: `normalize_total(1e4)` then `log1p`. This is per cell, so nothing is fitted across cells.
- `obs`: all 42 original columns, plus `study`, `malignant` (`cell_type == "malignant cell"`), `n_counts` and `source_row`.
  The index holds the original cell IDs. `var`: index is Ensembl IDs; adds `ensembl_id` and `gene_symbol` (= `feature_name`).
- **Check:** running the baseline block of `prelim_analysis.py` on this file reproduces all 36 rows of
  `results/loso_results.csv` exactly (max |Δ balanced accuracy| = 0.0). The cells, labels and preprocessing are identical.

## Checkpoints (verified 2026-12-01)

| Name | Source | Arch / dim | SHA-256 (weights, first 16) |
|---|---|---|---|
| scGPT whole-human (`scGPT_human`) | scGPT model zoo, "whole-human (recommended)", Drive folder `1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y` | 12 layers, 8 heads, d=512 | `6cb5d451ab5c4b33` |
| scGPT pan-cancer | scGPT model zoo, "pan-cancer", Drive folder `13QzLHilYUd0v3HTwa_9n4G4yEF-hdkqa` | 12 layers, 8 heads, d=512 | `9192da0a69b99f79` |
| Geneformer V2-104M | HF `ctheodoris/Geneformer` @ `1f7fbae`, `Geneformer-V2-104M/` | BERT 12 layers, d=768, 4,096 input | `fff5cba29ddd8792` |
| Geneformer V2-104M CLcancer | same commit, `Geneformer-V2-104M_CLcancer/` | same | `827738139bfed4ba` |

scGPT code: GitHub `bowang-lab/scGPT` @ `cebd6fa` (v0.2.5, not on PyPI). Geneformer code: the same HF commit, installed editable from `models/Geneformer`.
The CLcancer `config.json` names a training run `geneformer_94M_L12_emb768_SL4096`; the architecture matches V2-104M. Unexplained.

## Preprocessing per model

**scGPT** follows `scgpt.tasks.cell_emb.embed_data`:
- Genes are matched to `vocab.json` by symbol: 22,864/27,983 matched (81.7%); unmatched genes are dropped.
- Per cell: only nonzero genes are used, `<cls>` is prepended, and values are binned into 51 per-cell quantile bins.
- Cells with more than 1,199 expressed genes are cut down to 1,200 tokens by random gene sampling.
- The embedding is the `<cls>` output of `_encode`, L2-normalised.

Binning uses per-cell quantiles, so log-normalised and raw input give the same tokens. Mac-only changes, with numerics unchanged:
- No FlashAttention (`use_fast_transformer=False`). `load_pretrained` renames `Wqkv` to `in_proj`, and 162/172 tensors load.
  The 10 that don't are the unused `cls_decoder` head.
- float32 instead of CUDA autocast.
- The nested-tensor fast path is off, because that op is missing on MPS.
- `num_workers=0`, because `os.sched_getaffinity` is Linux-only.
- Rows are densified one cell at a time instead of densifying the whole matrix.
- `np.random` and `torch` are seeded per chunk, because the official tie-breaking and gene sampling are unseeded.

**Geneformer V2** uses the official `TranscriptomeTokenizer`:
- Settings: `model_version="V2"`, `model_input_size=4096`, `special_token=True`, `collapse_gene_ids=True`, gc104M dictionaries.
- Input is raw counts plus `n_counts`. Normalisation divides by fixed pretraining gene medians, so nothing is fitted on our cells.
- 17,609/27,983 genes are in the dictionary; the median cell keeps 94% of its counts in dictionary genes.
- Median length is 1,723 tokens, and 11.7% of cells are truncated at 4,096. Those are mainly deep Smart-seq2 and STRT-seq cells,
  and they keep their top-ranked genes.

Embedding follows `emb_extractor.get_embs` with `emb_mode="cls"` and `emb_layer=-1`, the official default (`hidden_states[11]`,
the second-to-last layer). Embeddings are not normalised, matching the official code. Mac-only changes:
- `get_embs` hard-codes `"cuda"`, so the same steps run on MPS or CPU.
- Within each chunk, cells are sorted by length and batched so that batch × len² ≤ 8 × 2048². This means 2 cells per batch at 4,096 tokens.
  Outputs are returned in file order.
- Tokenisation runs in 10k-cell parts. The official single call holds every untruncated token list in memory and peaked at 13 GB.
  The part-wise tokens are **identical** to a single-call run for 47,139/47,139 cells, at a 6.2 GB peak.

All models run in `eval()` with `requires_grad=False` under `torch.no_grad()`. Embeddings are extracted once per checkpoint, which is
valid because no step is fitted across cells.

## Tests run (all passed)
- 100 cells, all four checkpoints: correct dimension (512 or 768), no NaN or infinite values, cell IDs aligned, no duplicate rows.
- MPS vs CPU on the same 100 cells: cosine 1.000000; max |Δ| is 2.4e-7 for scGPT and 1.9e-6 for Geneformer.
- The standard and cancer checkpoints give different embeddings for the same cells (median cosine 0.49 for scGPT, 0.88 for Geneformer).
- Resume: deleting a chunk and rerunning gives bit-identical embeddings.

## Benchmark (1,000 cells, batch 8, MPS) and full-run estimate (47,139 cells)
Measured on **this machine: Apple M2 Ultra, 192 GB**. It is not the M2 Pro / 16 GB in the project plan.

| Checkpoint | ms/cell | Peak process RSS | Peak Metal memory | Full run here |
|---|---|---|---|---|
| scGPT human | 18 | 2.1 GB | 2.7 GB | ~15 min |
| scGPT pan-cancer | 18 (13 before cache release) | 2.1 GB | 2.7 GB | ~15 min |
| Geneformer V2-104M | 65 | 1.2 GB | 4.6 GB | ~52 min |
| Geneformer CLcancer | 64 | 1.2 GB | 4.6 GB | ~52 min |

- **Total on this machine:** about 2.3 h, run one checkpoint at a time.
- **M2 Pro (19-core GPU, 200 GB/s) extrapolation:** not measured. Assuming about 3–4× slower, each scGPT run takes about 1 h,
  each Geneformer run about 3–3.5 h, and the total is about 8–9 h.
- **Memory:** each step peaks at about 5–6 GB (RSS + Metal), which fits 16 GB.
- **Disk:** about 100 MB per scGPT checkpoint and 145 MB per Geneformer checkpoint.

## Experiment 2: LOSO classification (`loso_fm.py`, `plot_fm_results.py`, run in `env`)
```bash
env/bin/python loso_fm.py data/fm_subsample_seed0_cap3000.h5ad results/fm/embeddings results/fm/loso
env/bin/python plot_fm_results.py results/fm/loso
```
**Design:**
- **Folds:** the same 12 as the preliminary run. A study is held out only if it has at least 20 malignant and 20 non-malignant cells,
  so Pombo2021, Mathewson2021, Goswami2019 and Sankowski2019 are never tested. Each fold trains on all cells of the other 15 studies,
  including those four, and tests only on the held-out study.
- **Baselines:** recomputed in the same run with code copied from `prelim_analysis.py`. They match `results/loso_results.csv`
  exactly (`baseline_check.csv`), so every comparison comes from one environment.
- **FM methods:** each embedding is put through StandardScaler, fit on training cells only and clipped at ±10, as the baseline does
  before PCA. Then kNN (k=15) or LogisticRegression (max_iter=2000, the PCA + LR setting) runs with other sklearn defaults.
  That gives 4 checkpoints × 2 classifiers = 8 methods.
- **Metrics:** balanced accuracy, sensitivity, specificity and F1, with malignant as the positive class. AUROC comes from
  `predict_proba`, along with the confusion matrix (tn/fp/fn/tp). Per-cell predictions go to `predictions.csv.gz`, with scores and
  cell type, annotation_level_3, assay and donor.
- **Statistics:** paired two-sided Wilcoxon signed-rank tests on the 12 per-study balanced accuracies. Holm correction is applied
  within two families: (A) each FM method vs each baseline (24 tests) and (B) cancer-specific vs standard checkpoint for the same
  model and classifier (4 tests). The output reports the median paired difference and how many studies were won or lost.
  With n = 12 the smallest possible two-sided exact p is 0.0005, so after Holm over 24 tests only very consistent differences can
  reach significance. Read the medians and win counts alongside the p-values.

## Results (2026-12-01; `results/fm/loso/`)
**Runs:**
- **Embeddings:** all four have 47,139 cells, with IDs aligned to the subsample and all checks passing. CLcancer was interrupted at
  9/48 chunks and resumed from the saved valid chunks. Full-run speed on the M2 Ultra was about 20 ms/cell for scGPT and 50–65 ms/cell for Geneformer.
- **LOSO:** 12 folds, 11 methods, 148 s. The recomputed baselines match `results/loso_results.csv` exactly. No convergence warnings.

Median balanced accuracy over the 12 studies, from `summary_by_method.csv` (per-study values are in `per_study_balanced_accuracy.csv`):

| Method | Median BA | Min | Wu2020 | Bhaduri2020 | Zhao2020 |
|---|---|---|---|---|---|
| PCA + kNN | 0.966 | 0.608 | 0.608 | 0.768 | 0.888 |
| PCA + LR | 0.980 | 0.548 | 0.548 | 0.766 | 0.895 |
| HVG + LR | 0.961 | 0.593 | 0.593 | 0.768 | 0.849 |
| scGPT + kNN | 0.958 | 0.620 | 0.620 | 0.762 | 0.921 |
| scGPT + LR | 0.985 | 0.767 | 0.886 | 0.767 | 0.958 |
| scGPT cancer + kNN | **0.988** | **0.867** | **0.965** | 0.867 | 0.900 |
| scGPT cancer + LR | 0.983 | 0.583 | 0.583 | **0.966** | 0.956 |
| Geneformer + kNN | 0.975 | 0.762 | 0.762 | 0.762 | 0.948 |
| Geneformer + LR | 0.963 | 0.526 | 0.526 | 0.767 | 0.938 |
| Geneformer cancer + kNN | 0.981 | 0.671 | 0.671 | 0.766 | **0.968** |
| Geneformer cancer + LR | 0.976 | 0.536 | 0.536 | 0.770 | 0.942 |

**Findings:**
- **Easy studies:** on the 9 studies the baselines already handle (baseline BA ≥ 0.898), most methods land at 0.89–1.00.
  Two FM methods drop where no baseline does: Geneformer + kNN on Yu2020 (STRT-seq, 0.786; CLcancer + kNN 0.869) and
  scGPT cancer + LR on Neftel2019 (0.796, see assay failure below).
- **Statistics:** no FM-vs-baseline difference survives Holm correction (family A: all adjusted p = 1.0, smallest raw p 0.021,
  scGPT + LR vs HVG + LR). Cancer vs standard (family B) favours the cancer checkpoint in 3 of 4 pairs, winning 10 of 12 studies,
  but these miss significance after Holm (adjusted p 0.06–0.18). See `wilcoxon_tests.csv`.
- **The three hard studies are where the methods differ, and the gains depend on the classifier:**
  - **Wu2020 (BD Rhapsody):** baselines rank cells well (AUROC 0.87–0.96) but catch only 10–22% of malignant cells at the default threshold.
    scGPT cancer + kNN reaches 0.965 (sensitivity 0.93). scGPT cancer + LR goes the other way: sensitivity 0.998, specificity 0.167.
  - **Bhaduri2020:** every method except the scGPT pan-cancer embedding stays at ≈0.77 (specificity ≈0.54).
    scGPT cancer + LR reaches 0.966, and + kNN reaches 0.867.
  - **Zhao2020:** all FM methods except scGPT + kNN beat the best baseline (0.895); the range is 0.90–0.97.
- **Assay failure:** scGPT cancer + LR fails on Neftel2019's **Smart-seq2** cells (BA 0.50, sensitivity 0, AUROC 0.57) but is
  near-perfect on the same study's 10x cells (0.988). The same embedding with kNN gives 0.972, so the problem is a linear boundary that doesn't
  carry over to that assay, not missing signal. Smart-seq2 cells usually exceed scGPT's 1,200-gene input and are randomly subsampled.
  Per-assay metrics are in `metrics_by_study_and_assay.csv`.
- **Caveat:** the scGPT pan-cancer gains are concentrated in exactly the studies where pretraining overlap is most likely (next section).
  Treat them as an upper bound until overlap is resolved.

## Pretraining overlap with GBmap (partly resolved)
- **GBmap is in CELLxGENE Census 2023-05-15.** Both Core (all 338,564 cells non-primary) and **Extended GBmap (1,092,789 primary
  glioblastoma cells)** were there. Core's cells are non-primary because their primary copies are in Extended. The "Infiltrating
  Neoplastic Cells Human Glioblastoma" dataset (3,589 primary Smart-seq2 cells, likely Darmanis2017) was there too.
- **scGPT pan-cancer:** `args.json` shows `data_source=.../cellxgene/scb_strict/pan-cancer/all_counts`, from a run started 19 May 2023.
  It very likely included Extended GBmap's primary cells, that is, the same cells we evaluate. **Not confirmed**: the dataset list isn't published.
  Pretraining was self-supervised, so no malignant labels were seen, but the expression profiles probably were.
- **scGPT whole-human:** "33 million normal human cells" from CELLxGENE (`.../cellxgene_census_human`). Glioblastoma cells are likely excluded by the "normal" filter.
- **Geneformer V2-104M:** Genecorpus-104M excluded malignant cells, but non-malignant cells from tumour studies may be included.
  Sources include CELLxGENE, GEO and TISCH "excluding malignant cells". No study list is published. Unresolved.
- **Geneformer CLcancer:** "~14 million cancer transcriptomes"; sources are not stated. Unresolved and likely includes GBM studies.
- Next step: ask the authors for dataset lists. Meanwhile, read FM-vs-baseline gaps on the held-out studies as possibly optimistic for the cancer checkpoints.

## Issues and deviations
1. The scGPT environment uses **Python 3.11** instead of the 3.10 in `SETUP_NOTES_geneformer.md`. SciPy ≤1.15 (the last versions for 3.10)
   fails to load on macOS 27 (`__thread_bss` dyld error). torch 2.3.0 and torchtext 0.18.0 are kept, with `numpy<2` and `pyarrow<21`.
2. The Geneformer environment uses the setup-notes pins (transformers 4.46.3, not the repo's `==4.46`). The SDKROOT workaround wasn't needed here.
3. `git-lfs` isn't installed. The Geneformer repo was cloned without LFS, and the weights and dictionaries came from `huggingface_hub` at the pinned commit.
4. `results/celltype_by_study.csv` is empty (header only). It was rewritten at 17:04 by a `run_prelim.sh` run;
   `prelim_analysis.py` builds that table from misaligned indexes. `followup.py` regenerates the correct table, but it also rewrites
   `results/label_check_*.csv` and `results/errors_hard_studies.csv` (deterministic, so the same content).
   That run also rewrote `results/loso_results.csv`. It differs from the partner's main run (kept in
   `results/robustness_all_runs.csv`) by up to 0.003 balanced accuracy across 36 rows, most likely because of
   scanpy/scikit-learn version differences between the machines. The exact reproduction above is against this machine's file.
   The FM comparison should recompute the baselines in the same environment, rather than mixing them with numbers from another machine.
