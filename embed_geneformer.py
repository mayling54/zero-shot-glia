"""Frozen Geneformer V2 cell embeddings (CLS token) for the FM subsample.  Run in env-geneformer.

Step 1 (once, shared by both V2 checkpoints, which use the same gc104M dictionaries):
  python embed_geneformer.py tokenize <subsample.h5ad> <token_dir>
  Official geneformer.TranscriptomeTokenizer, V2 settings: model_version="V2", model_input_size=4096,
  special_token=True (<cls> ... <eos>), collapse_gene_ids=True, gc104M median/token/mapping dictionaries.
  Input = raw counts (layers["counts"]), var 'ensembl_id', obs 'n_counts' (per-cell total), as the tokenizer requires.
  Per-cell normalisation (counts / n_counts * 1e4 / gene median) uses fixed pretraining medians, so nothing is fitted
  on our cells and tokens can be computed once for all cells without leaking across LOSO folds.

Step 2 (per checkpoint):
  python embed_geneformer.py embed <token_dir> <model_dir> <name> <out_dir> [--n-cells N] [--batch-size 8] ...
  Follows geneformer.emb_extractor.get_embs with emb_mode="cls", emb_layer=-1 (official default; hidden_states
  index = n_layers - 1 = 11, the 2nd-to-last layer), model loaded with geneformer.perturber_utils.load_model
  ("Pretrained", eval mode, output_hidden_states=True). CLS embeddings are returned unnormalised, as officially.
Changes needed for Apple silicon (numerics otherwise identical):
  get_embs hard-codes device "cuda": here the same steps run on MPS if available, else CPU.
  Cells in a chunk are sorted by length (as EmbExtractor's downsample_and_sort does) and batched so that
  batch * max_len^2 stays within the --batch-size x 2048^2 budget (memory); outputs are put back in file order.
"""
import sys, os, json, argparse, pickle, shutil
import numpy as np, torch
import fm_common as fc

ap = argparse.ArgumentParser()
ap.add_argument("step", choices=["tokenize", "embed"])
ap.add_argument("args", nargs="+")
ap.add_argument("--n-cells", type=int, default=0); ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--chunk", type=int, default=1000); ap.add_argument("--device", default="auto")
ap.add_argument("--nproc", type=int, default=4); ap.add_argument("--part-size", type=int, default=10000)
ap.add_argument("--emb-layer", type=int, default=-1)
a = ap.parse_args()
log = fc.Timer()
import geneformer
from geneformer import TranscriptomeTokenizer, perturber_utils as pu

DICTS = {"gene_median_file": geneformer.GENE_MEDIAN_FILE, "token_dictionary_file": geneformer.TOKEN_DICTIONARY_FILE,
         "gene_mapping_file": geneformer.ENSEMBL_MAPPING_FILE}

if a.step == "tokenize":
    import anndata, pandas as pd
    h5ad, tok_dir = a.args
    out = os.path.join(tok_dir, "gbmap_subsample.dataset")
    if os.path.exists(out):
        log(f"exists, not re-tokenising: {out}"); sys.exit(0)
    ad = anndata.read_h5ad(h5ad)
    ens_order = ad.obs_names.astype(str).tolist()
    inp_dir = os.path.join(tok_dir, "input_counts"); os.makedirs(inp_dir, exist_ok=True)
    raw = anndata.AnnData(X=ad.layers["counts"], obs=pd.DataFrame({"n_counts": ad.obs["n_counts"].values,
                          "cell_id": ad.obs_names.astype(str)}, index=ad.obs_names),
                          var=pd.DataFrame({"ensembl_id": ad.var["ensembl_id"].values}, index=ad.var_names))
    # The official tokenizer keeps every cell's untruncated token list in Python lists before building one
    # dataset (~12 GB peak for 47k cells). Every step is per cell, so tokenising 10k-cell parts separately
    # (one tokenize_data call each) and concatenating gives identical tokens with a much lower peak.
    parts = []
    for k, s in enumerate(range(0, raw.n_obs, a.part_size)):
        pd_dir = os.path.join(inp_dir, f"part_{k:03d}"); os.makedirs(pd_dir, exist_ok=True)
        raw[s:s + a.part_size].copy().write_h5ad(os.path.join(pd_dir, "cells.h5ad")); parts.append(pd_dir)
    # gene coverage of the V2 dictionary (reported, not used for filtering: the tokenizer does its own)
    tok = pickle.load(open(DICTS["token_dictionary_file"], "rb")); mapd = pickle.load(open(DICTS["gene_mapping_file"], "rb"))
    ens = ad.var["ensembl_id"].astype(str).values
    in_dict = np.array([mapd.get(g, g) in tok for g in ens])
    cnt = ad.layers["counts"]
    frac = np.asarray(cnt[:, np.where(in_dict)[0]].sum(1)).ravel() / np.asarray(cnt.sum(1)).ravel()
    del ad, raw
    t = TranscriptomeTokenizer(custom_attr_name_dict={"cell_id": "cell_id"}, nproc=a.nproc, model_input_size=4096,
                               special_token=True, collapse_gene_ids=True, model_version="V2", **DICTS)
    tmp_out = os.path.join(tok_dir, "parts")
    from datasets import load_from_disk, concatenate_datasets
    for pd_dir in parts:
        t.tokenize_data(pd_dir, tmp_out, os.path.basename(pd_dir), file_format="h5ad")
    ds = concatenate_datasets([load_from_disk(os.path.join(tmp_out, os.path.basename(p) + ".dataset")) for p in parts])
    pos = {c: i for i, c in enumerate(ds["cell_id"])}
    want = list(map(str, ens_order))
    missing = [c for c in want if c not in pos]
    assert not missing and len(ds) == len(want), f"{len(missing)} cells missing after tokenisation"
    ds = ds.select([pos[c] for c in want])        # back to the subsample's cell order
    ds.save_to_disk(out); shutil.rmtree(tmp_out)
    ds = load_from_disk(out); L = np.array(ds["length"])
    assert list(ds["cell_id"]) == want
    info = {"n_cells_tokenized": len(ds), "dictionaries": {k: str(v) for k, v in DICTS.items()},
            "settings": {"model_version": "V2", "model_input_size": 4096, "special_token": True, "collapse_gene_ids": True,
                         "target_sum": 10000},
            "genes_in_token_dict": int(in_dict.sum()), "genes_total": int(len(ens)),
            "per_cell_frac_counts_in_dict_median": float(np.median(frac)),
            "length_median": float(np.median(L)), "length_max": int(L.max()), "frac_cells_truncated_at_4096": float((L >= 4096).mean())}
    json.dump(info, open(os.path.join(tok_dir, "tokenize_info.json"), "w"), indent=1)
    shutil.rmtree(inp_dir)                       # counts copy no longer needed
    log(f"tokenised {len(ds):,} cells; {info}")
    sys.exit(0)

# ---------------- embed
tok_dir, model_dir, name, out_dir = a.args
from datasets import load_from_disk
ds = load_from_disk(os.path.join(tok_dir, "gbmap_subsample.dataset"))
all_ids = np.array(ds["cell_id"]).astype(str)
lengths = np.array(ds["length"])
gene_token = pickle.load(open(DICTS["token_dictionary_file"], "rb"))
pad_id, cls_id = gene_token["<pad>"], gene_token["<cls>"]
device = fc.pick_device(torch, a.device)

model = pu.load_model("Pretrained", 0, model_dir, mode="eval")   # official loader (moves to cuda only if present)
model.to(device).eval()
for p in model.parameters():
    p.requires_grad_(False)
layer = pu.quant_layers(model) + a.emb_layer
input_size = pu.get_model_input_size(model); emb_dim = pu.get_model_emb_dims(model)
log(f"device {device}; {model_dir}: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params, "
    f"hidden {emb_dim}, input size {input_size}, hidden_states[{layer}], attn {model.config._attn_implementation}")

rows = fc.select_cells(len(ds), a.n_cells)
cell_ids = all_ids[rows]
d = fc.run_dir(out_dir, name, a.n_cells)
budget = a.batch_size * 2048 ** 2
times = []
mps = fc.MpsPeak(torch, device)
for start in range(0, len(rows), a.chunk):
    if os.path.exists(fc.chunk_path(d, start)):
        continue
    r = rows[start:start + a.chunk]
    order = r[np.argsort(-lengths[r], kind="stable")]           # longest first, as downsample_and_sort
    out = {}
    t = fc.Timer(); i = 0
    while i < len(order):
        L = int(lengths[order[i]]); b = max(1, min(a.batch_size, budget // (L * L)))
        sel = order[i:i + b]; i += b
        mb = ds.select(sel.tolist())
        assert all(x[0] == cls_id for x in mb["input_ids"]), "first token is not <cls>"
        max_len = int(max(mb["length"]))
        mb.set_format(type="torch")
        x = pu.pad_tensor_list(mb["input_ids"], max_len, pad_id, input_size).to(device)
        mask = pu.gen_attention_mask(mb).to(device)
        with torch.no_grad():
            o = model(input_ids=x, attention_mask=mask)
        e = o.hidden_states[layer][:, 0, :].float().cpu().numpy()    # CLS token
        for k, row in enumerate(sel):
            out[int(row)] = e[k]
        del o, x, mask
        mps.update()
        if device.type == "mps":
            torch.mps.empty_cache()
    emb = np.stack([out[int(row)] for row in r])
    fc.save_chunk(d, start, emb, all_ids[r])
    times.append(t.s / len(r))
    log(f"chunk {start:>6}: {len(r)} cells in {t.s:.1f}s ({1000*t.s/len(r):.0f} ms/cell); median len "
        f"{int(np.median(lengths[r]))}; peak RSS {fc.peak_rss_gb():.2f} GB + MPS {mps.peak:.2f} GB")

meta = {"model": "Geneformer", "name": name, "model_dir": os.path.abspath(model_dir), "config": model.config.to_dict(),
        "tokenize_info": json.load(open(os.path.join(tok_dir, "tokenize_info.json"))),
        "emb_mode": "cls", "emb_layer": a.emb_layer, "hidden_states_index": layer, "device": str(device),
        "torch": torch.__version__, "batch_size_max": a.batch_size, "token_budget": "batch * max_len^2 <= batch_size * 2048^2",
        "precision": "float32", "sec_per_cell_this_run": float(np.mean(times)) if times else None,
        "lengths_this_run": {"median": float(np.median(lengths[rows])), "max": int(lengths[rows].max())},
        "peak_rss_gb": fc.peak_rss_gb(), "peak_mps_driver_gb": mps.peak}
emb, ids, checks = fc.merge_and_check(d, cell_ids, emb_dim, meta)
log(f"done: {emb.shape}; checks {checks}")
