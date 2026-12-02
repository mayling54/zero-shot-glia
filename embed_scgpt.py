"""Frozen scGPT cell embeddings (CLS token) for the FM subsample.  Run in env-scgpt.

Follows scgpt.tasks.cell_emb.embed_data / get_batch_cell_embeddings (scGPT commit cebd6fa):
  genes matched by symbol (var 'gene_symbol' = GBmap 'feature_name') to the checkpoint vocab.json; unmatched genes dropped
  per cell: nonzero genes only, <cls> prepended with value pad_value, binned into 51 per-cell quantile bins
  (DataCollator do_binning=True), max_length 1200 with random gene sampling for longer cells (keep <cls>)
  model: TransformerModel built from args.json exactly as embed_data does; output = <cls> position of _encode,
  then L2-normalised per cell (as embed_data).
Changes needed for Apple silicon (numerics otherwise identical):
  use_fast_transformer=False (no FlashAttention; load_pretrained renames Wqkv -> in_proj automatically)
  float32 instead of torch.cuda.amp.autocast (CUDA-only); device = MPS if available, else CPU
  TransformerEncoder.enable_nested_tensor=False (nested-tensor op missing on MPS; speed-only path)
  DataLoader num_workers=0 (os.sched_getaffinity is Linux-only); rows densified one cell at a time (memory)
  np.random / torch seeded per chunk so binning tie-breaks and gene sampling are reproducible and resumable.
Binning uses per-cell quantiles of nonzero values, so it is unchanged by per-cell scaling/log1p: feeding
adata.X (log1p-normalised) gives the same tokens as raw counts.

Usage: python embed_scgpt.py <subsample.h5ad> <model_dir> <name> <out_dir> [--n-cells N] [--batch-size 8]
       [--chunk 1000] [--device auto|mps|cpu] [--max-length 1200]
"""
import sys, os, json, argparse
import numpy as np, torch, anndata
from torch.utils.data import DataLoader, SequentialSampler
from scgpt.model import TransformerModel
from scgpt.tokenizer import GeneVocab
from scgpt.data_collator import DataCollator
from scgpt.utils import load_pretrained
from scgpt.utils.util import _rename_key
import fm_common as fc

ap = argparse.ArgumentParser()
ap.add_argument("h5ad"); ap.add_argument("model_dir"); ap.add_argument("name"); ap.add_argument("out_dir")
ap.add_argument("--n-cells", type=int, default=0); ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--chunk", type=int, default=1000); ap.add_argument("--device", default="auto")
ap.add_argument("--max-length", type=int, default=1200); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
log = fc.Timer()
device = fc.pick_device(torch, a.device)

# ---- vocab + model, exactly as embed_data
vocab = GeneVocab.from_file(os.path.join(a.model_dir, "vocab.json"))
for s in ["<pad>", "<cls>", "<eoc>"]:
    if s not in vocab:
        vocab.append_token(s)
vocab.set_default_index(vocab["<pad>"])
cfg = json.load(open(os.path.join(a.model_dir, "args.json")))
model = TransformerModel(ntoken=len(vocab), d_model=cfg["embsize"], nhead=cfg["nheads"], d_hid=cfg["d_hid"],
                         nlayers=cfg["nlayers"], nlayers_cls=cfg["n_layers_cls"], n_cls=1, vocab=vocab,
                         dropout=cfg["dropout"], pad_token=cfg["pad_token"], pad_value=cfg["pad_value"],
                         do_mvc=True, do_dab=False, use_batch_labels=False, domain_spec_batchnorm=False,
                         explicit_zero_prob=False, use_fast_transformer=False, fast_transformer_backend="flash",
                         pre_norm=False)
ckpt = torch.load(os.path.join(a.model_dir, "best_model.pt"), map_location="cpu")
# count what load_pretrained will actually load (it silently skips mismatched keys)
rules = {r"self_attn\._impl\.Wqkv\.": "self_attn.in_proj_", r"self_attn\.Wqkv\.": "self_attn.in_proj_",
         r"self_attn\._impl\.out_proj\.": "self_attn.out_proj."}
ren = {_rename_key(k, rules): v for k, v in ckpt.items()}
msd = model.state_dict()
loaded = [k for k in msd if k in ren and ren[k].shape == msd[k].shape]
not_loaded = [k for k in msd if k not in loaded]
load_pretrained(model, ckpt, verbose=False)
model.to(device).eval()
# padding -> nested-tensor fast path, whose op is not implemented on MPS; it is a speed optimisation only
model.transformer_encoder.enable_nested_tensor = False
model.transformer_encoder.use_nested_tensor = False     # torch 2.3 checks this attribute
for p in model.parameters():
    p.requires_grad_(False)                      # frozen
log(f"device {device}; model params {sum(p.numel() for p in model.parameters())/1e6:.1f}M; "
    f"loaded {len(loaded)}/{len(msd)} tensors; not loaded: {not_loaded}")

# ---- data (backed: only the rows being embedded are read into memory)
ad = anndata.read_h5ad(a.h5ad, backed="r")
sym = ad.var["gene_symbol"].astype(str).values
vid = np.array([vocab[g] if g in vocab else -1 for g in sym])
keep = np.where(vid >= 0)[0]
gene_ids = vid[keep]
log(f"vocab match: {len(keep):,}/{len(sym):,} genes ({len(keep)/len(sym):.1%}); vocab size {len(vocab):,}; "
    f"duplicate symbols among matched: {len(gene_ids) - len(set(gene_ids))}")

rows = fc.select_cells(ad.n_obs, a.n_cells)
cell_ids = ad.obs_names.values[rows].astype(str)
d = fc.run_dir(a.out_dir, a.name, a.n_cells)
collator = DataCollator(do_padding=True, pad_token_id=vocab[cfg["pad_token"]], pad_value=cfg["pad_value"],
                        do_mlm=False, do_binning=True, max_length=a.max_length, sampling=True, keep_first_n_tokens=1)


class Cells(torch.utils.data.Dataset):           # same __getitem__ as cell_emb.get_batch_cell_embeddings
    def __init__(self, X): self.X = X
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i):
        row = self.X[i].toarray().ravel()
        nz = np.nonzero(row)[0]
        genes = np.insert(gene_ids[nz], 0, vocab["<cls>"])
        values = np.insert(row[nz], 0, cfg["pad_value"])
        return {"id": i, "genes": torch.from_numpy(genes).long(), "expressions": torch.from_numpy(values).float()}


stats = {"n_genes_nonzero_in_vocab": [], "frac_counts_in_vocab": []}
times = []
mps = fc.MpsPeak(torch, device)
for start in range(0, len(rows), a.chunk):
    if os.path.exists(fc.chunk_path(d, start)):
        continue                                 # resume
    r = rows[start:start + a.chunk]
    sub = ad[r]
    X = sub.X[:, keep].tocsr().astype(np.float32)
    cnt = sub.layers["counts"]
    stats["n_genes_nonzero_in_vocab"] += np.diff(X.indptr).tolist()
    stats["frac_counts_in_vocab"] += (np.asarray(cnt[:, keep].sum(1)).ravel() / np.asarray(cnt.sum(1)).ravel()).tolist()
    np.random.seed(a.seed + start); torch.manual_seed(a.seed + start)
    dl = DataLoader(Cells(X), batch_size=a.batch_size, sampler=SequentialSampler(range(X.shape[0])),
                    collate_fn=collator, num_workers=0)
    out = np.zeros((X.shape[0], cfg["embsize"]), dtype=np.float32); c = 0
    t = fc.Timer()
    with torch.no_grad():
        for b in dl:
            g = b["gene"].to(device)
            e = model._encode(g, b["expr"].to(device), src_key_padding_mask=g.eq(vocab[cfg["pad_token"]]),
                              batch_labels=None)
            e = e[:, 0, :].float().cpu().numpy()
            out[c:c + len(e)] = e; c += len(e)
            mps.update()
            if device.type == "mps":
                torch.mps.empty_cache()          # keep the Metal cache from growing across batches
    out = out / np.linalg.norm(out, axis=1, keepdims=True)
    fc.save_chunk(d, start, out, cell_ids[start:start + len(r)])
    times.append(t.s / len(r))
    log(f"chunk {start:>6}: {len(r)} cells in {t.s:.1f}s ({1000*t.s/len(r):.0f} ms/cell); peak RSS {fc.peak_rss_gb():.2f} GB + MPS {mps.peak:.2f} GB")

meta = {"model": "scGPT", "name": a.name, "model_dir": os.path.abspath(a.model_dir),
        "checkpoint_sha256_file": "see FM_NOTES.md", "args_json": cfg, "device": str(device),
        "torch": torch.__version__, "batch_size": a.batch_size, "max_length": a.max_length, "seed": a.seed,
        "precision": "float32", "fast_transformer": False, "embedding": "CLS token of _encode, L2-normalised",
        "n_genes_vocab_matched": int(len(keep)), "n_genes_total": int(len(sym)),
        "tensors_loaded": len(loaded), "tensors_in_model": len(msd), "tensors_not_loaded": not_loaded,
        "sec_per_cell_this_run": float(np.mean(times)) if times else None, "peak_rss_gb": fc.peak_rss_gb(), "peak_mps_driver_gb": mps.peak}
if stats["n_genes_nonzero_in_vocab"]:
    n = np.array(stats["n_genes_nonzero_in_vocab"])
    meta["per_cell_nonzero_genes_in_vocab"] = {"median": float(np.median(n)), "min": int(n.min()), "max": int(n.max()),
                                                "frac_cells_over_max_length": float((n + 1 > a.max_length).mean())}
    meta["per_cell_frac_counts_in_vocab_median"] = float(np.median(stats["frac_counts_in_vocab"]))
emb, ids, checks = fc.merge_and_check(d, cell_ids, cfg["embsize"], meta)
log(f"done: {emb.shape}; checks {checks}")
