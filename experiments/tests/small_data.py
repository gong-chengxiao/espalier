"""Writes a small synthetic linear history in the layout that src/data_loader.py expects. Usage: python small_data.py DATA"""
import json
import os
import pickle
import sys

import numpy as np


def main(data, n=4000, dim=384, versions=16):
    r = np.random.default_rng(5)
    x = r.normal(size=(60, dim))[r.integers(60, size=n)] + .7 * r.normal(size=(n, dim))
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    q = x[r.integers(n, size=80)] + .02 * r.normal(size=(80, dim)).astype(np.float32)
    h = np.sort(r.choice(2 ** 60, n, replace=False).astype(np.uint64))
    step = (n - 1200) // (versions - 1)
    vers = {f"c{i:02d}": h[i * step // 2:1200 + i * step] for i in range(versions)}
    vers[f"c{versions - 1:02d}"] = h[(versions - 1) * step // 2:]
    for d in ("w1", "emb"):
        os.makedirs(os.path.join(data, "l3b", d), exist_ok=True)
    pickle.dump(dict(repo="local/tiny", order=list(vers), vers=vers), open(os.path.join(data, "l3b/w1/tiny.pkl"), "wb"))
    for k, a in dict(H=h, X=x, Q=q).items():
        np.save(os.path.join(data, f"l3b/emb/w1_{k}.npy"), a)
    json.dump([dict(repo="tiny", kind="issue")] * len(q), open(os.path.join(data, "l3b/emb/w1_qmeta.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1])
