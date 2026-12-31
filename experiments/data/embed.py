"""Embed the chunks and queries of SWE-bench (w1), SWE-Gym (w1a) and Linux (w2) with BGE.
Usage: python embed.py DATA MODELS w1|w1a|w2 ...

Chunks are cut at 256 tokens and queries at 512 (Linux commit subjects at 64). MODELS holds bge-small-en-v1.5 (384 dimensions)
and bge-large-en-v1.5 (1024 dimensions). The files are written where src/data_loader.py expects them."""
import glob
import json
import os
import pickle
import random
import re
import sys
import time

import numpy as np

QI = "Represent this sentence for searching relevant passages: "
MODELS = {384: "bge-small-en-v1.5", 1024: "bge-large-en-v1.5"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def encoder(path):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path, torch_dtype=torch.float16).cuda().eval()

    def embed(texts, maxlen, out, bs):
        order = np.argsort([len(t) for t in texts])
        for s in range(0, len(texts), bs):
            idx = order[s:s + bs]
            enc = tok([texts[i] for i in idx], max_length=maxlen, truncation=True, padding=True, return_tensors="pt")
            with torch.inference_mode():
                h = model(**{k: v.cuda() for k, v in enc.items()}).last_hidden_state[:, 0]
                out[idx] = torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy()
            if (s // bs) % 200 == 0:
                log(f"  {s}/{len(texts)}")
        return out
    return embed


def queries_swe(l3b, kind):
    out = []
    for f in sorted(glob.glob(os.path.join(l3b, kind, "*.pkl"))):
        if f.endswith(".texts.pkl"):
            continue
        r = pickle.load(open(f, "rb"))
        repo = os.path.basename(f)[:-4]
        if kind == "w1":
            import pandas as pd
            df = pd.read_parquet(os.path.join(l3b, "swe", "SWE-bench.parquet"))
            for t in df[df.repo == r["repo"]].itertuples():
                out.append(dict(repo=repo, iid=t.instance_id, base=t.base_commit, kind="issue", text=t.problem_statement))
            continue
        seen = set()
        for q in r["queries"]:
            key = q["iid"], q["kind"], q["text"]
            if key not in seen:
                seen.add(key)
                out.append(dict(repo=repo, iid=q["iid"], base=r["task_base"][q["iid"]], run=q["run"], kind=q["kind"], text=q["text"]))
    return out


def queries_linux(l3b):
    """1,000 commit subjects from the change logs of stable releases."""
    subs = set()
    for f in sorted(glob.glob(os.path.join(l3b, "changelog", "ChangeLog-*"))):
        lines = open(f, encoding="utf-8", errors="replace").read().split("\n")
        for i, ln in enumerate(lines):
            if ln.startswith("Date:") and i + 2 < len(lines) and lines[i + 1].strip() == "":
                s = lines[i + 2].strip()
                if s and not re.match(r"^Linux \d", s) and len(s.split()) >= 4:
                    subs.add(s)
    subs = sorted(subs)
    random.Random(7).shuffle(subs)
    return [dict(text=t, kind="changelog") for t in subs[:1000]]


def corpus(l3b, kind):
    texts = {}
    for f in sorted(glob.glob(os.path.join(l3b, *(("w2_texts", "text_*.pkl") if kind == "w2" else (kind, "*.texts.pkl"))))):
        texts.update(pickle.load(open(f, "rb")))
    if kind == "w2":
        h = np.unique(np.concatenate([np.load(f) for f in glob.glob(os.path.join(l3b, "chunks", "hash_*.npy"))]))
    else:
        h = np.array(sorted(texts), dtype=np.uint64)
    missing = sum(x not in texts for x in h.tolist())
    assert missing == 0, f"{missing} chunks without text"
    return h, [texts[x] for x in h.tolist()]


def run(data, models, kind, make=encoder):
    l3b, emb = os.path.join(data, "l3b"), os.path.join(data, "emb")
    os.makedirs(os.path.join(l3b, "emb"), exist_ok=True)
    os.makedirs(emb, exist_ok=True)
    h, texts = corpus(l3b, kind)
    qs = queries_linux(l3b) if kind == "w2" else queries_swe(l3b, kind)
    log(kind, len(h), "chunks", len(qs), "queries")
    if kind != "w2":
        json.dump(qs, open(os.path.join(l3b, "emb", f"{kind}_qmeta.json"), "w"))
    for dim, name in MODELS.items():
        base = (os.path.join(emb, f"w2_full_{dim}") if kind == "w2" else
                os.path.join(l3b, "emb", kind) if dim == 384 else os.path.join(emb, f"{kind}_{dim}"))
        embed = make(os.path.join(models, name))
        x = np.lib.format.open_memmap(base + "_X.tmp.npy", mode="w+", dtype=np.float32, shape=(len(h), dim))
        embed(texts, 256, x, 512)
        x.flush()
        del x
        q = embed([QI + q["text"] for q in qs], 64 if kind == "w2" and dim == 384 else 512, np.empty((len(qs), dim), np.float32), 128)
        np.save(base + "_H.npy", h)
        np.save(base + "_Q.npy", q)
        os.replace(base + "_X.tmp.npy", base + "_X.npy")
        log("done", kind, dim)


if __name__ == "__main__":
    for kind in sys.argv[3:]:
        run(sys.argv[1], sys.argv[2], kind)
