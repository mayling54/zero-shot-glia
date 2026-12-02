# EN.601.649 project: setup notes (verified Oct 21, 2026 on JP's MacBook, Python 3.11.17 via uv)

## What passed
- GBmap Core via Census 2024-07-01: 338,564 cells, 110 donors, 8 assays. All cells flagged non-primary, so access by dataset ID.
- Source h5ad reachable: s3://cellxgene-census-public-us-west-2/cell-census/2024-07-01/h5ads/c888b684-6c51-431f-972a-6c963044cef0.h5ad (8.18 GB)
- Mast cells (Census cell_type "mast cell"): 373 total. Per-study counts need the h5ad.
- Geneformer from Hugging Face: installs, imports, tokenizer loads (20,275 gene tokens). V2-104M and V2-104M_CLcancer weights: 418 MB each (not yet downloaded).

## Geneformer: pins that work
transformers==4.46.3  peft==0.13.2  datasets==4.4.2  huggingface-hub==0.36.2  tokenizers==0.20.3  accelerate==1.15.0  torch==2.14.1

## Gotchas (do not repeat)
1. `pip install .` reads setup.py (unpinned) and pulls transformers 5.x, which breaks the import. Install the pins above (or `pip install -r requirements.txt`) first.
2. datasets 4.8+ and 5.x need huggingface_hub 1.x, but transformers 4.46 needs hub < 1.0. Use datasets 4.4.2.
3. Mac only: the Command Line Tools linker can't read the MacOSX27.0 SDK, so compiling accumulation_tree fails. Prefix installs with
   SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk  (lasting fix: update Command Line Tools).
4. datasets 4.4.2 downgrades fsspec, which breaks s3fs (needed by cellxgene-census downloads). Keep separate environments:
   data access (cellxgene-census, scanpy) / Geneformer / scGPT (Python 3.10, torch 2.3.0, torchtext 0.18.0).

## Not yet verified
- GPU speed (needs a GPU: lab or skipjack; 10,000-cell pilot)
- Which studies are in the cancer-tuned training corpora (ask the authors)
