#!/usr/bin/env python3
"""Texts of the Linux chunks: every chunk hash is extracted from the first release that contains it.
Usage: python -I extract_linux_texts.py DATA/l3b   ->  DATA/l3b/w2_texts/text_<version>.pkl
"""
from __future__ import annotations
import glob
import hashlib
import os
import pickle
import re
import sys
import tarfile
import time
from multiprocessing import Pool
import numpy as np

L3B = sys.argv[1]
OUT = os.path.join(L3B, "w2_texts")
CLOSE = re.compile(r"^\};?\s*$")


def chunks_of(text: str):
    lines = text.split("\n")
    cur, out = [], []
    for ln in lines:
        cur.append(ln)
        if CLOSE.match(ln):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    res = []
    for c in out:
        pieces = [c] if len(c) <= 80 else [c[i : i + 40] for i in range(0, len(c), 40)]
        for p in pieces:
            if sum(1 for x in p if x.strip()) < 3:
                continue
            res.append("\n".join(p).strip("\n"))
    return res


def h64(s: str) -> int:
    return int.from_bytes(hashlib.sha1(s.encode("utf-8", "replace")).digest()[:8], "little")


def tar_of(v: str):
    for d in (os.path.join(L3B, "tar"),):
        for ext, mode in ((".tar.xz", "r:xz"), (".tar.gz", "r:gz")):
            p = os.path.join(d, f"linux-{v}{ext}")
            if os.path.exists(p):
                return p, mode
    raise FileNotFoundError(v)


def extract_one(args):
    v, own_arr = args
    dst = os.path.join(OUT, f"text_{v}.pkl")
    if os.path.exists(dst) or len(own_arr) == 0:
        return v, len(own_arr), -1
    own = set(own_arr.tolist())
    got = {}
    tpath, mode = tar_of(v)
    with tarfile.open(tpath, mode) as tf:
        for m in tf:
            if not m.isfile() or not (m.name.endswith(".c") or m.name.endswith(".h")):
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            text = f.read().decode("utf-8", "replace")
            for c in chunks_of(text):
                h = h64(c)
                if h in own and h not in got:
                    got[h] = c
    with open(dst + ".tmp", "wb") as f:
        pickle.dump(got, f, protocol=5)
    os.rename(dst + ".tmp", dst)
    return v, len(own), len(got)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    have = set()
    for pat in (os.path.join(OUT, "text_*.pkl"),):
        for f in sorted(glob.glob(pat)):
            have.update(pickle.load(open(f, "rb")).keys())
    print(f"Already have texts for {len(have):,} hashes", flush=True)

    # Assign each missing hash to the first release containing it
    hash_files = sorted(glob.glob(os.path.join(L3B, "chunks", "hash_*.npy")))
    tasks = []
    assigned = set(have)
    for hf in hash_files:
        v = os.path.basename(hf)[5:-4]
        arr = np.load(hf)
        need = [int(h) for h in arr.tolist() if int(h) not in assigned]
        if need:
            assigned.update(need)
            tasks.append((v, np.array(need, dtype=np.uint64)))
    tot_need = sum(len(t[1]) for t in tasks)
    print(f"Extracting {tot_need:,} missing texts across {len(tasks)} tarballs...", flush=True)
    if tasks:
        with Pool(min(32, len(tasks))) as pool:
            for k, r in enumerate(pool.imap_unordered(extract_one, tasks)):
                if (k + 1) % 10 == 0 or k + 1 == len(tasks):
                    print(f"  [{k+1}/{len(tasks)}] {r} ({time.time()-t0:.0f}s)", flush=True)
    print(f"W2_FULL_TEXTS_DONE total={len(assigned):,} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
