# SWE-bench versions as chunk-hash sets, task branches (base + gold patch + test patch via git plumbing,
# never checked out or executed), commit DAG between base commits. One worker per repo.
# Usage: python -I extract_swebench.py DATA/l3b [repo ...]
import hashlib, os, pickle, re, subprocess, sys, tempfile, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

D = sys.argv[1]
OUT = os.path.join(D, 'w1'); os.makedirs(OUT, exist_ok=True)
PYB = re.compile(r'^(    )?(async def |def |class |@)')

def py_chunks(text):
    out, cur, only_dec = [], [], True
    for ln in text.split('\n'):
        m = PYB.match(ln)
        if m and cur and not only_dec:
            out.append(cur); cur = []; only_dec = True
        cur.append(ln)
        if ln.strip() and not (m and m.group(2) == '@'):
            only_dec = False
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

def git(gd, *args, inp=None, env=None, check=True):
    r = subprocess.run(['git', '--git-dir', gd, *args], input=inp, capture_output=True, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f'git {args[:2]} failed: {r.stderr[:300]!r}')
    return r

def ls_py(gd, tree):
    out = git(gd, 'ls-tree', '-r', '-z', tree).stdout.split(b'\0')
    res = {}
    for e in out:
        if not e:
            continue
        meta, path = e.split(b'\t', 1)
        mode, typ, sha = meta.split(b' ')
        path = path.decode('utf-8', 'replace')
        if typ == b'blob' and path.endswith('.py'):
            res[path] = sha.decode()
    return res

def read_blobs(gd, shas):
    """cat-file --batch over shas -> {sha: text}"""
    p = subprocess.Popen(['git', '--git-dir', gd, 'cat-file', '--batch'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    out = {}
    import threading
    def feed():
        for s in shas:
            p.stdin.write((s + '\n').encode())
        p.stdin.close()
    t = threading.Thread(target=feed); t.start()
    f = p.stdout
    for _ in shas:
        hdr = f.readline().split()
        if len(hdr) < 3 or hdr[1] == b'missing':
            continue
        n = int(hdr[2]); data = f.read(n); f.read(1)
        out[hdr[0].decode()] = data.decode('utf-8', 'replace')
    t.join(); p.wait()
    return out

def work(repo):
    name = repo.split('/')[1]
    dst = os.path.join(OUT, f'{name}.pkl')
    if os.path.exists(dst):
        return name, 'cached'
    t0 = time.time()
    gd = os.path.join(D, 'repos', f'{name}.git')
    df = pd.read_parquet(os.path.join(D, 'swe', 'SWE-bench.parquet'))
    df = df[df.repo == repo]
    bases = sorted(set(df.base_commit))
    tb = dict(zip(df.instance_id, df.base_commit))
    files = {b: ls_py(gd, b) for b in bases}
    # task branches: base + patch + test_patch in a private index file
    br_files, apply_fail = {}, []
    with tempfile.TemporaryDirectory(dir=os.path.join(D, 'tmp')) as td:
        env = dict(os.environ, GIT_INDEX_FILE=os.path.join(td, 'idx'), GIT_WORK_TREE=td)
        for r in df.itertuples():
            ok = False
            for pt in (r.patch + '\n' + r.test_patch, r.patch):
                git(gd, 'read-tree', r.base_commit, env=env)
                a = git(gd, 'apply', '--cached', '--whitespace=nowarn', '-', inp=pt.encode(), env=env, check=False)
                if a.returncode == 0:
                    tree = git(gd, 'write-tree', env=env).stdout.decode().strip()
                    br_files[r.instance_id] = ls_py(gd, tree); ok = True
                    break
            if not ok:
                apply_fail.append(r.instance_id)
    blobs = set()
    for fs in list(files.values()) + list(br_files.values()):
        blobs.update(fs.values())
    blobs = sorted(blobs)
    texts = {}
    blob_h = {}
    for s in range(0, len(blobs), 5000):
        got = read_blobs(gd, blobs[s:s + 5000])
        for sha, txt in got.items():
            hs = []
            for c in py_chunks(txt):
                h = h64(c); hs.append(h)
                if h not in texts:
                    texts[h] = c
            blob_h[sha] = np.array(hs, dtype=np.uint64)
    empty = np.zeros(0, np.uint64)
    def vset(fs):
        arrs = [blob_h.get(b, empty) for b in fs.values()]
        return np.unique(np.concatenate(arrs)) if arrs else empty
    vers = {b: vset(files[b]) for b in bases}
    br = {}
    for iid, fs in br_files.items():
        v = vset(fs); b = tb[iid]
        br[iid] = (np.setdiff1d(v, vers[b], assume_unique=True), np.setdiff1d(vers[b], v, assume_unique=True))
    # DAG between base commits
    head = git(gd, 'rev-parse', 'HEAD').stdout.decode().strip()
    rl = git(gd, 'rev-list', '--parents', *bases).stdout.decode().split('\n')
    par = {}
    for ln in rl:
        if ln:
            x = ln.split(); par[x[0]] = x[1:]
    times = {}
    for ln in git(gd, 'log', '--no-walk=unsorted', '--format=%H %ct', *bases).stdout.decode().split('\n'):
        if ln:
            h, t = ln.split(); times[h] = int(t)
    fp_head = set(git(gd, 'rev-list', '--first-parent', head).stdout.decode().split())
    bset = set(bases)
    near = {}
    for b in bases:  # BFS over parents to nearest base ancestors
        seen, frontier, dist, found = {b}, [b], 0, []
        while frontier and not found and dist < 100000:
            dist += 1; nxt = []
            for c in frontier:
                for p in par.get(c, []):
                    if p in seen:
                        continue
                    seen.add(p)
                    if p in bset:
                        found.append(p)
                    else:
                        nxt.append(p)
            frontier = nxt
        # first-parent distance to the nearest base ancestor on the first-parent chain
        c, fpd, fpa = b, 0, None
        while True:
            ps = par.get(c, [])
            if not ps:
                break
            c = ps[0]; fpd += 1
            if c in bset:
                fpa = c; break
        near[b] = {'bfs': found, 'bfs_dist': dist if found else None, 'fp_anc': fpa, 'fp_dist': fpd if fpa else None}
    res = {'repo': repo, 'bases': bases, 'times': times, 'vers': vers, 'br': br, 'apply_fail': apply_fail,
           'files': files, 'br_touch': {iid: {p: s for p, s in fs.items()
                                              if files[tb[iid]].get(p) != s}
                                        for iid, fs in br_files.items()},
           'blob_h': blob_h, 'near': near, 'on_head_fp': {b: (b in fp_head) for b in bases},
           'n_dag_commits': len(par), 'head': head,
           'tasks': df[['instance_id', 'base_commit', 'created_at', 'version']].to_dict('records')}
    with open(dst + '.tmp', 'wb') as f:
        pickle.dump(res, f, protocol=5)
    os.rename(dst + '.tmp', dst)
    with open(os.path.join(OUT, f'{name}.texts.pkl'), 'wb') as f:
        pickle.dump(texts, f, protocol=5)
    return name, f'{len(bases)} bases, {len(blobs)} blobs, {len(texts)} chunks, fail {len(apply_fail)}, {time.time()-t0:.0f}s'

if __name__ == '__main__':
    os.makedirs(os.path.join(D, 'tmp'), exist_ok=True)
    repos = sys.argv[2:] or sorted(set(pd.read_parquet(os.path.join(D, 'swe', 'SWE-bench.parquet')).repo))
    with Pool(len(repos)) as p:
        for r in p.imap_unordered(work, repos):
            print(time.strftime('%H:%M:%S'), *r, flush=True)
    print('W1_DONE', flush=True)
