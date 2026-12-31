#!/usr/bin/env python3
"""Embed CLEF LongEval-Web 2025 at 384 and 1024 dimensions. --mod 2 keeps the documents with an even content hash, as in the paper.
Usage: python embed_longeval.py --w3-dir DATA/w3 --models MODELS
"""
from __future__ import annotations
import argparse
import gzip
import json
import os
import pickle
import time
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

QI = "Represent this sentence for searching relevant passages: "


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def embed_batch(texts: list[str], model_dir: str, maxlen: int, bs: int, out_arr=None) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, torch_dtype=torch.bfloat16).cuda().eval()
    dim = int(model.config.hidden_size)
    n = len(texts)
    if out_arr is None:
        out_arr = np.empty((n, dim), dtype=np.float32)
    order = np.argsort([len(t) for t in texts])
    t0 = time.time()
    n_b = (n + bs - 1) // bs
    with torch.inference_mode():
        for bi in range(n_b):
            s = bi * bs
            idx = order[s : s + bs]
            enc = tok([texts[i] for i in idx], max_length=maxlen, truncation=True, padding=True, return_tensors="pt")
            enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
            h = model(**enc).last_hidden_state[:, 0]
            h = torch.nn.functional.normalize(h.float(), dim=-1)
            out_arr[idx] = h.cpu().numpy()
            if bi % 250 == 0 or bi == n_b - 1:
                el = time.time() - t0
                dn = min(n, s + bs)
                log(f"  dim={dim} {dn:,}/{n:,} ({100.0*dn/max(n,1):.1f}%) {el:.0f}s rate={dn/max(el,1e-6):.0f}/s")
    del model
    torch.cuda.empty_cache()
    return out_arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w3-dir", required=True)
    ap.add_argument("--models", required=True, help="directory with bge-small-en-v1.5 and bge-large-en-v1.5")
    ap.add_argument("--mod", type=int, default=2, help="Deterministic hash mod (1=full 4.91M, 2=2.45M)")
    ap.add_argument("--max-q-per-month", type=int, default=500)
    args = ap.parse_args()

    U_all = np.fromfile(os.path.join(args.w3_dir, "w3_union_H.u64"), dtype=np.uint64)
    H = U_all if args.mod <= 1 else U_all[U_all % np.uint64(args.mod) == 0]
    h_set = set(H.tolist())
    log(f"W3: total_union={len(U_all):,}, selected (mod={args.mod})={len(H):,}")

    texts_map = {}
    with gzip.open(os.path.join(args.w3_dir, "w3_texts.tsv.gz"), "rt", encoding="utf8") as f:
        for line in f:
            tab = line.find("\t")
            if tab < 0:
                continue
            h_val = int(line[:tab])
            if h_val in h_set:
                texts_map[h_val] = line[tab + 1 :].strip()
    doc_texts = [texts_map.get(int(h), "") for h in H.tolist()]
    n_miss = sum(1 for t in doc_texts if not t)
    del texts_map
    log(f"W3: loaded {len(doc_texts):,} texts, miss={n_miss}")
    assert n_miss == 0, f"W3 missing {n_miss} texts!"

    queries = json.load(open(os.path.join(args.w3_dir, "queries.json")))
    months = sorted(queries.keys())

    for dim, mdir, bs in [(384, os.path.join(args.models, "bge-small-en-v1.5"), 1024),
                          (1024, os.path.join(args.models, "bge-large-en-v1.5"), 512)]:
        x_path = os.path.join(args.w3_dir, f"w3_{dim}_X.npy")
        h_path = os.path.join(args.w3_dir, f"w3_{dim}_H.npy")
        q_path = os.path.join(args.w3_dir, f"w3_{dim}_Q_by_month.pkl")
        if os.path.exists(x_path) and os.path.exists(q_path):
            log(f"SKIP W3 {dim}-d (exists)")
            continue
        np.save(h_path, H)
        X = np.lib.format.open_memmap(x_path + ".tmp.npy", mode="w+", dtype=np.float32, shape=(len(H), dim))
        embed_batch(doc_texts, mdir, maxlen=160, bs=bs, out_arr=X)
        X.flush()
        del X
        os.rename(x_path + ".tmp.npy", x_path)

        flat_q, slices = [], []
        for m in months:
            ql = [QI + q["text"] for q in queries[m][: args.max_q_per_month]]
            slices.append((m, len(flat_q), len(flat_q) + len(ql)))
            flat_q.extend(ql)
        Q_all = embed_batch(flat_q, mdir, maxlen=128, bs=256)
        q_by_m = {m: Q_all[s:e].copy() for m, s, e in slices}
        pickle.dump(q_by_m, open(q_path, "wb"))
        log(f"DONE W3 {dim}-d: X=({len(H):,}, {dim}), months={len(months)}")


if __name__ == "__main__":
    main()
