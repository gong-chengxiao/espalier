# Linux: per release, the set of chunk hashes (uint64 = first 8 bytes of the SHA-1 of the chunk text).
# Usage: python -I chunk_linux.py DATA/l3b/chunks DATA/l3b/tar v1 v2 ...
import hashlib, os, re, sys, tarfile
import numpy as np
from multiprocessing import Pool

CLOSE = re.compile(r'^\};?\s*$')

def chunks_of(text):
    lines = text.split('\n')
    cur, out = [], []
    for ln in lines:
        cur.append(ln)
        if CLOSE.match(ln):
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    res = []
    for c in out:
        pieces = [c] if len(c) <= 80 else [c[i:i + 40] for i in range(0, len(c), 40)]
        for p in pieces:
            if sum(1 for x in p if x.strip()) < 3:
                continue
            res.append('\n'.join(p).strip('\n'))
    return res

def h64(s):
    return int.from_bytes(hashlib.sha1(s.encode('utf-8', 'replace')).digest()[:8], 'little')

def tar_of(tard, v):
    for ext, mode in (('.tar.xz', 'r:xz'), ('.tar.gz', 'r:gz')):
        p = os.path.join(tard, f'linux-{v}{ext}')
        if os.path.exists(p):
            return p, mode
    raise FileNotFoundError(v)

def iter_files(tarspec):
    tarpath, mode = tarspec
    with tarfile.open(tarpath, mode) as tf:
        for m in tf:
            if not m.isfile() or not (m.name.endswith('.c') or m.name.endswith('.h')):
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            yield m.name, f.read().decode('utf-8', 'replace')

def pass1(args):
    out, tard, v = args
    dst = os.path.join(out, f'hash_{v}.npy')
    if os.path.exists(dst):
        return v, -1, -1, len(np.load(dst))
    hs, nfiles, nchunks = set(), 0, 0
    for name, text in iter_files(tar_of(tard, v)):
        nfiles += 1
        for c in chunks_of(text):
            hs.add(h64(c)); nchunks += 1
    a = np.array(sorted(hs), dtype=np.uint64)
    np.save(os.path.join(out, f'hash_{v}.npy'), a)
    return v, nfiles, nchunks, len(a)

def safe1(args):
    try:
        return pass1(args)
    except Exception as e:
        return args[2], 'ERROR', repr(e)

if __name__ == '__main__':
    out, tard = sys.argv[1:3]
    vs = sys.argv[3:]
    NP = int(os.environ.get('NPROC', '30'))
    with Pool(min(NP, len(vs))) as p:
        failed = False
        for r in p.imap_unordered(safe1, [(out, tard, v) for v in vs]):
            print(*r, flush=True)
            failed |= r[1] == 'ERROR'
    sys.exit(failed)
