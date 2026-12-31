#!/usr/bin/env python3
"""Stream-extract CLEF LongEval-Web 2025 (W3) over IPv4 HTTP range requests without storing the 66 GB zips.

Extracts:
  - All 15 monthly query files (2022-06..2023-08) -> queries.json
  - Per-month live content hashes (uint64 blake2b of normalized text) -> month_<YYYY-MM>.npy
  - Compact gzipped deduplicated text shards (first 400 chars per unique hash) -> texts/<YYYY-MM>_<tag>.tsv.gz

Usage:
  W3_URLS_FILE=urls.txt python3 fetch_longeval.py DATA/w3 [THREADS=10]
urls.txt holds the download links of the two zip files, one per line (see README.md).
"""
from __future__ import annotations
import array
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time
import zlib

URLS_FILE = os.environ.get("W3_URLS_FILE", "longeval_urls.txt")
DOC_RE = re.compile(rb"<DOCNO>(.*?)</DOCNO>.*?<TEXT>(.*?)</TEXT>", re.S)


def curl_range(url: str, a: int, b: int, tries: int = 8) -> bytes:
    for t in range(tries):
        try:
            p = subprocess.run(
                ["curl", "-4", "-s", "-f", "-L", "--max-time", "300", "-r", f"{a}-{b}", url],
                capture_output=True, check=True,
            )
            if p.stdout:
                return p.stdout
        except Exception:
            time.sleep(3 * (t + 1))
    raise RuntimeError(f"curl_range failed {a}-{b}")


def parse_zip_cd(url: str):
    hdr = subprocess.check_output(["curl", "-4", "-sI", "-L", "--max-time", "60", url]).decode()
    sz = [int(l.split(":")[1].strip()) for l in hdr.splitlines() if l.lower().startswith("content-length:")][-1]
    tail = curl_range(url, max(0, sz - 200000), sz - 1)
    i = tail.rfind(b"PK\x06\x06")
    if i >= 0:
        cd_size, cd_off = struct.unpack("<QQ", tail[i + 40 : i + 56])
    else:
        i = tail.rfind(b"PK\x05\x06")
        cd_size, cd_off = struct.unpack("<II", tail[i + 12 : i + 20])
    cd = curl_range(url, cd_off, cd_off + cd_size - 1)
    entries = []
    p = 0
    while p + 4 <= len(cd) and cd[p : p + 4] == b"PK\x01\x02":
        meth, = struct.unpack("<H", cd[p + 10 : p + 12])
        csz, usz = struct.unpack("<II", cd[p + 20 : p + 28])
        fl, el, cl = struct.unpack("<HHH", cd[p + 28 : p + 34])
        off, = struct.unpack("<I", cd[p + 42 : p + 46])
        name = cd[p + 46 : p + 46 + fl].decode("utf8", "replace")
        ex = cd[p + 46 + fl : p + 46 + fl + el]
        vals, q = [], 0
        while q + 4 <= len(ex):
            hid, hl = struct.unpack("<HH", ex[q : q + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hl // 8), ex[q + 4 : q + 4 + hl]))
            q += 4 + hl
        if usz == 0xFFFFFFFF:
            usz = vals.pop(0)
        if csz == 0xFFFFFFFF:
            csz = vals.pop(0)
        if off == 0xFFFFFFFF:
            off = vals.pop(0)
        entries.append((name, meth, off, csz, usz))
        p += 46 + fl + el + cl
    return entries


def read_small_entry(url: str, meth: int, off: int, csz: int) -> bytes:
    lh = curl_range(url, off, off + 29)
    n2, e2 = struct.unpack("<HH", lh[26:30])
    pos = off + 30 + n2 + e2
    raw = curl_range(url, pos, pos + csz - 1)
    return zlib.decompress(raw, -15) if meth == 8 else raw


def stream_trec_entry(args):
    url, month, name, meth, off, csz, outdir = args
    try:
        return _stream_trec_entry_inner(url, month, name, meth, off, csz, outdir)
    except Exception as e:
        return ("FAIL", month, name.rsplit("/", 1)[-1], repr(e))


def _stream_trec_entry_inner(url, month, name, meth, off, csz, outdir):
    tag = hashlib.md5(name.encode()).hexdigest()[:12]
    h_out = os.path.join(outdir, "shards", f"{month}_{tag}.u64")
    t_out = os.path.join(outdir, "shards", f"{month}_{tag}.tsv.gz")
    if os.path.exists(h_out) and os.path.exists(t_out):
        return ("skip", month, tag, 0)
    lh = curl_range(url, off, off + 29)
    n2, e2 = struct.unpack("<HH", lh[26:30])
    pos, end = off + 30 + n2 + e2, off + 30 + n2 + e2 + csz
    dec = zlib.decompressobj(-15) if meth == 8 else None
    buf = b""
    hashes = []
    seen_local = set()
    lines = []

    def process_chunk(chunk_bytes: bytes):
        for mm in DOC_RE.finditer(chunk_bytes):
            txt_bytes = b" ".join(mm.group(2).split())
            if not txt_bytes:
                continue
            h_u64 = struct.unpack("<Q", hashlib.blake2b(txt_bytes[:4096], digest_size=8).digest())[0]
            hashes.append(h_u64)
            if h_u64 not in seen_local:
                seen_local.add(h_u64)
                snippet = txt_bytes[:400].decode("utf8", "ignore").replace("\t", " ").replace("\n", " ")
                lines.append(f"{h_u64}\t{snippet}\n")

    while pos < end:
        b = curl_range(url, pos, min(end, pos + 16 * 1024 * 1024) - 1)
        pos += len(b)
        buf += dec.decompress(b) if dec else b
        k = buf.rfind(b"</DOC>")
        if k >= 0:
            process_chunk(buf[: k + 6])
            buf = buf[k + 6 :]
    if dec:
        buf += dec.flush()
    if buf:
        process_chunk(buf)

    arr = array.array("Q", sorted(seen_local))
    with open(h_out + ".tmp", "wb") as f:
        arr.tofile(f)
    os.rename(h_out + ".tmp", h_out)
    with gzip.open(t_out + ".tmp", "wt", encoding="utf8", compresslevel=3) as f:
        f.writelines(lines)
    os.rename(t_out + ".tmp", t_out)
    return ("done", month, tag, len(arr))


def main():
    outdir = sys.argv[1]
    nthr = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    os.makedirs(os.path.join(outdir, "shards"), exist_ok=True)
    urls = [l.strip() for l in open(URLS_FILE) if l.strip()]

    queries = {}
    trec_tasks = []
    for url in urls[:2]:
        entries = parse_zip_cd(url)
        for name, meth, off, csz, usz in entries:
            mq = re.search(r"queries/(\d{4}-\d{2})_queries\.txt$", name)
            if mq and csz > 0:
                month = mq.group(1)
                raw = read_small_entry(url, meth, off, csz).decode("utf8", "replace")
                qlist = []
                for line in raw.splitlines():
                    parts = line.strip().split("\t", 1)
                    if len(parts) == 2:
                        qlist.append({"qid": parts[0], "text": parts[1]})
                queries[month] = qlist
                print(f"queries {month}: {len(qlist)}", flush=True)
            mt = re.search(r"/Trec/(\d{4}-\d{2})_fr/(?:collection/)?[^/]+\.(?:trec|jsonl\.gz)$", name)
            if mt and csz > 0:
                trec_tasks.append((url, mt.group(1), name, meth, off, csz, outdir))

    json.dump(queries, open(os.path.join(outdir, "queries.json"), "w"), ensure_ascii=False)
    print(f"Total Trec shards to stream: {len(trec_tasks)} across {len(queries)} months", flush=True)

    t0 = time.time()
    done = 0
    fails = 0
    with cf.ThreadPoolExecutor(max_workers=nthr) as ex:
        for res in ex.map(stream_trec_entry, trec_tasks):
            done += 1
            if done % 50 == 0 or done == len(trec_tasks):
                print(f"  [{time.strftime('%H:%M:%S')}] {done}/{len(trec_tasks)} shards "
                      f"({100.0*done/len(trec_tasks):.1f}%) elapsed={time.time()-t0:.0f}s last={res}", flush=True)

    # Merge per-month hashes and deduplicated global text table
    by_month = {}
    for fn in sorted(os.listdir(os.path.join(outdir, "shards"))):
        if fn.endswith(".u64"):
            m = fn.split("_", 1)[0]
            by_month.setdefault(m, []).append(os.path.join(outdir, "shards", fn))

    summary = {}
    union_set = set()
    for m, fns in sorted(by_month.items()):
        mset = set()
        for f in fns:
            a = array.array("Q")
            with open(f, "rb") as fp:
                a.frombytes(fp.read())
            mset.update(a)
        ma = array.array("Q", sorted(mset))
        with open(os.path.join(outdir, f"month_{m}.u64"), "wb") as fp:
            ma.tofile(fp)
        union_set.update(mset)
        summary[m] = len(mset)
    ua = array.array("Q", sorted(union_set))
    with open(os.path.join(outdir, "w3_union_H.u64"), "wb") as fp:
        ua.tofile(fp)
    print("W3 union unique content versions:", len(ua), "per_month:", summary, flush=True)

    # Consolidate deduplicated texts aligned to U
    seen = set()
    with gzip.open(os.path.join(outdir, "w3_texts.tsv.gz"), "wt", encoding="utf8", compresslevel=3) as out_f:
        for fn in sorted(os.listdir(os.path.join(outdir, "shards"))):
            if not fn.endswith(".tsv.gz"):
                continue
            with gzip.open(os.path.join(outdir, "shards", fn), "rt", encoding="utf8") as inf:
                for line in inf:
                    tab = line.find("\t")
                    if tab < 0:
                        continue
                    h_str = line[:tab]
                    if h_str in seen:
                        continue
                    seen.add(h_str)
                    out_f.write(line)
    print(f"W3_FETCH_DONE: unique_texts={len(seen):,}, total_time={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
