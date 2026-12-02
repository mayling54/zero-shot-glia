"""Shared helpers for the foundation-model embedding scripts (embed_scgpt.py, embed_geneformer.py).
Pure numpy/pandas so it imports in every environment (env-scgpt, env-geneformer, env).

Embeddings are written in resumable chunks:  <out_dir>/<name>/chunks/chunk_<start>.npz  (emb, cell_id)
and, once every chunk exists, merged into:   <out_dir>/<name>/embeddings.npz          (emb, cell_id)
plus <out_dir>/<name>/meta.json (checkpoint, preprocessing settings, timings, checks).
"""
import os, json, time, glob, platform, resource
import numpy as np, pandas as pd


def pick_device(torch, want="auto"):
    if want != "auto":
        return torch.device(want)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def select_cells(n_total, n_cells=None, seed=0):
    """Row positions to embed. Full run: all rows in file order. Test run: a fixed random subset
    (seed 0), so the 100- and 1,000-cell benchmarks mix every study and assay like the full data."""
    if not n_cells or n_cells >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).permutation(n_total)[:n_cells])


def run_dir(out_dir, name, n_cells):
    d = os.path.join(out_dir, name if not n_cells else f"{name}_test{n_cells}")
    os.makedirs(os.path.join(d, "chunks"), exist_ok=True)
    return d


def chunk_path(d, start):
    return os.path.join(d, "chunks", f"chunk_{start:06d}.npz")


def save_chunk(d, start, emb, cell_ids):
    p = chunk_path(d, start); tmp = p + ".tmp.npz"
    np.savez(tmp, emb=emb.astype(np.float32), cell_id=np.asarray(cell_ids, dtype=str))
    os.replace(tmp, p)          # atomic: a killed run never leaves a half-written chunk


def peak_rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if platform.system() == "Darwin" else r / 1e6   # bytes on macOS, KB on Linux


class MpsPeak:
    """Peak Metal driver memory (GB). Unified memory: this is on top of process RSS, which does not include it."""
    def __init__(self, torch, device):
        self.torch, self.on, self.peak = torch, device.type == "mps", 0.0
    def update(self):
        if self.on:
            self.peak = max(self.peak, self.torch.mps.driver_allocated_memory() / 1e9)
        return self.peak


def merge_and_check(d, expected_ids, emb_dim, meta):
    """Merge chunks, verify alignment/shape/finite values, write embeddings.npz + meta.json."""
    files = sorted(glob.glob(os.path.join(d, "chunks", "chunk_*.npz")))
    parts = [np.load(f) for f in files]
    emb = np.concatenate([p["emb"] for p in parts]); ids = np.concatenate([p["cell_id"] for p in parts])
    expected_ids = np.asarray(expected_ids, dtype=str)
    checks = {
        "n_cells": int(emb.shape[0]), "emb_dim": int(emb.shape[1]),
        "dim_ok": bool(emb.shape[1] == emb_dim),
        "ids_aligned": bool(len(ids) == len(expected_ids) and np.array_equal(ids, expected_ids)),
        "n_nan": int(np.isnan(emb).sum()), "n_inf": int(np.isinf(emb).sum()),
        "n_duplicate_ids": int(len(ids) - len(set(ids))),
        "row_norm_min": float(np.linalg.norm(emb, axis=1).min()), "row_norm_max": float(np.linalg.norm(emb, axis=1).max()),
        "n_identical_rows": int(len(emb) - len(np.unique(emb.round(5), axis=0))),
    }
    checks["all_ok"] = checks["dim_ok"] and checks["ids_aligned"] and checks["n_nan"] == 0 and checks["n_inf"] == 0 \
        and checks["n_duplicate_ids"] == 0
    np.savez(os.path.join(d, "embeddings.npz"), emb=emb, cell_id=ids)
    meta["checks"] = checks
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1, default=str)
    return emb, ids, checks


class Timer:
    def __init__(self): self.t0 = time.time()
    def __call__(self, *a): print(f"[{time.time()-self.t0:7.1f}s]", *a, flush=True)
    @property
    def s(self): return time.time() - self.t0
