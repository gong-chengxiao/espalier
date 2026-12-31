# SWE-Gym: agent-branching workload from real OpenHands rollouts on SWE-Gym tasks.
# Real: base commits (SWE-Gym), each rollout's tool calls (str_replace_editor edits), its final git_patch, resolved
# flag, its grep/find search actions. Constructed: replaying each successful .py edit as one commit on a branch from
# the base (edits by shell commands such as sed -i are not replayed; final state checked against the real git_patch).
# Usage: python -I extract_swegym.py DATA/l3b [repo ...]
import ast, json, os, pickle, re, shlex, subprocess, sys, tempfile, time
from collections import Counter
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_swebench import py_chunks, h64, git, ls_py, read_blobs  # noqa: E402  (same chunker as W1)

D = sys.argv[1]
OUT = os.path.join(D, 'w1a'); os.makedirs(OUT, exist_ok=True)
WS = re.compile(r'^/(?:workspace|testbed)/[^/]+/(.*)$')

def tool_calls(m):
    tc = m.get('tool_calls')
    if tc is None or (isinstance(tc, float)):
        return []
    if isinstance(tc, str):
        try:
            tc = ast.literal_eval(tc)
        except Exception:
            return []
    out = []
    for t in tc:
        f = t.get('function') or {}
        try:
            a = json.loads(f.get('arguments') or '{}')
        except Exception:
            a = {}
        out.append((f.get('name'), a))
    return out

def grep_query(cmd):
    """search pattern of a grep / rg / find -name command, or None"""
    try:
        toks = shlex.split(cmd)
    except Exception:
        return None
    for i, t in enumerate(toks):
        if t in ('grep', 'rg', 'egrep'):
            rest = [x for x in toks[i + 1:] if not x.startswith('-')]
            if rest:
                return rest[0]
        if t == 'find':
            for j in range(i + 1, len(toks) - 1):
                if toks[j] in ('-name', '-iname'):
                    return toks[j + 1]
    return None

def chunk_counts(text):
    if text is None:
        return Counter(), []
    hs = [h64(c) for c in py_chunks(text)]
    return Counter(hs), hs

def work(repo):
    name = repo.split('/')[1]
    dst = os.path.join(OUT, f'{name}.pkl')
    if os.path.exists(dst):
        return name, 'cached'
    t0 = time.time()
    gd = os.path.join(D, 'repos', f'{name}.git')
    tasks = pd.read_parquet(os.path.join(D, 'traj', 'swegym.parquet'))
    tasks = tasks[tasks.repo == repo].set_index('instance_id')
    trs = pd.concat([pd.read_parquet(os.path.join(D, 'traj', f'gym{i}.parquet')) for i in range(3)])
    trs = trs[trs.instance_id.isin(tasks.index)]
    bases = sorted(set(tasks.loc[trs.instance_id.unique(), 'base_commit']))
    files = {}
    for b in bases:
        try:
            files[b] = ls_py(gd, b)
        except RuntimeError:
            files[b] = None
    missing = [b for b in bases if files[b] is None]
    bases = [b for b in bases if files[b] is not None]
    blobs = sorted({s for b in bases for s in files[b].values()})
    texts, blob_h = {}, {}
    for s in range(0, len(blobs), 5000):
        for sha, txt in read_blobs(gd, blobs[s:s + 5000]).items():
            hs = []
            for c in py_chunks(txt):
                h = h64(c); hs.append(h)
                texts.setdefault(h, c)
            blob_h[sha] = hs
    base_cnt = {}
    for b in bases:
        c = Counter()
        for s in files[b].values():
            c.update(blob_h.get(s, []))
        base_cnt[b] = c
    vers = {b: np.array(sorted(base_cnt[b]), dtype=np.uint64) for b in bases}
    blob_text_cache = {}
    def base_text(b, p):
        s = files[b].get(p)
        if s is None:
            return None
        if s not in blob_text_cache:
            blob_text_cache[s] = read_blobs(gd, [s]).get(s, '')
        return blob_text_cache[s]
    rollouts, queries = [], []
    for iid in trs.instance_id.unique():
        b = tasks.loc[iid, 'base_commit']
        if b not in files or files[b] is None:
            continue
        queries.append({'iid': iid, 'run': None, 'kind': 'issue', 'text': tasks.loc[iid, 'problem_statement']})
    with tempfile.TemporaryDirectory(dir=os.path.join(D, 'tmp')) as td:
        env = dict(os.environ, GIT_INDEX_FILE=os.path.join(td, 'idx'), GIT_WORK_TREE=td)
        for r in trs.itertuples():
            b = tasks.loc[r.instance_id, 'base_commit']
            if files.get(b) is None:
                continue
            state, hist = {}, {}
            commits, n_edit_calls, n_fail, n_nonpy = [], 0, 0, 0
            cur_cnt = None
            for m in r.messages:
                for fn, a in tool_calls(m):
                    if fn == 'execute_bash':
                        q = grep_query(a.get('command', '') or '')
                        if q and len(q) >= 3:
                            queries.append({'iid': r.instance_id, 'run': r.run_id, 'kind': 'search', 'text': q})
                        continue
                    if fn != 'str_replace_editor' or a.get('command') not in ('str_replace', 'create', 'insert', 'undo_edit'):
                        continue
                    n_edit_calls += 1
                    mm = WS.match(a.get('path') or '')
                    if not mm:
                        n_fail += 1; continue
                    p = mm.group(1)
                    if not p.endswith('.py'):
                        n_nonpy += 1; continue
                    old = state[p] if p in state else base_text(b, p)
                    cmd = a['command']; new = None
                    if cmd == 'str_replace':
                        os_ = a.get('old_str')
                        if old is not None and os_ and old.count(os_) == 1:
                            new = old.replace(os_, a.get('new_str') or '')
                        elif old is not None and os_ and old.expandtabs().count(os_.expandtabs()) == 1:
                            new = old.expandtabs().replace(os_.expandtabs(), (a.get('new_str') or '').expandtabs())
                    elif cmd == 'create':
                        if old is None:
                            new = a.get('file_text') or ''
                    elif cmd == 'insert':
                        if old is not None and a.get('insert_line') is not None and a.get('new_str') is not None:
                            ls = old.split('\n'); k = int(a['insert_line'])
                            if 0 <= k <= len(ls):
                                new = '\n'.join(ls[:k] + a['new_str'].split('\n') + ls[k:])
                    elif cmd == 'undo_edit':
                        if hist.get(p):
                            new = hist[p].pop()
                            state[p] = new
                            new = ('__UNDO__', new)
                    if new is None:
                        n_fail += 1; continue
                    if isinstance(new, tuple):
                        new = new[1]
                    else:
                        hist.setdefault(p, []).append(old)
                    state[p] = new
                    # commit: version = base with the edited files' chunks replaced
                    if cur_cnt is None:
                        cur_cnt = Counter(base_cnt[b]); add_s, del_s = set(), set()
                    bc = base_cnt[b]
                    c_old = chunk_counts(old)[0] if old is not None else Counter()
                    c_new, hs = chunk_counts(new)
                    cur_cnt.subtract(c_old); cur_cnt.update(c_new)
                    for c in (py_chunks(new) if new is not None else []):
                        texts.setdefault(h64(c), c)
                    for h in set(c_old) | set(c_new):
                        live_h = cur_cnt[h] > 0
                        if live_h and h not in bc: add_s.add(h)
                        else: add_s.discard(h)
                        if (not live_h) and h in bc: del_s.add(h)
                        else: del_s.discard(h)
                    add = np.array(sorted(add_s), dtype=np.uint64)
                    dele = np.array(sorted(del_s), dtype=np.uint64)
                    commits.append((p, add, dele))
            # final state from the real git_patch (validation of the replay)
            tr = r.test_result if isinstance(r.test_result, dict) else {}
            gp = (tr.get('git_patch') or '').replace('\r\n', '\n')  # dataset stores patches with CRLF
            fin_ok, fin_match = False, None
            if gp.strip():
                git(gd, 'read-tree', b, env=env)
                ap = git(gd, 'apply', '--cached', '--whitespace=nowarn', '-', inp=gp.encode(), env=env, check=False)
                if ap.returncode == 0:
                    tree = git(gd, 'write-tree', env=env).stdout.decode().strip()
                    fs = ls_py(gd, tree)
                    ch = {p: s for p, s in fs.items() if files[b].get(p) != s}
                    gone = [p for p in files[b] if p not in fs]
                    got = read_blobs(gd, sorted(set(ch.values())))
                    fin_ok = True
                    fin_match = all(state.get(p, base_text(b, p)) == got.get(s) for p, s in ch.items()) and \
                        all(p not in state or state[p] is None for p in gone)
                    for s, t in got.items():
                        for c in py_chunks(t):
                            texts.setdefault(h64(c), c)
                    fc = Counter(base_cnt[b])
                    for p, s in ch.items():
                        ot = base_text(b, p)
                        if ot is not None:
                            fc.subtract(chunk_counts(ot)[0])
                        fc.update(chunk_counts(got.get(s, ''))[0])
                    for p in gone:
                        fc.subtract(chunk_counts(base_text(b, p))[0])
                    live = {h for h, c in fc.items() if c > 0}
                    bc = base_cnt[b]
                    final = (np.array(sorted(h for h in live if h not in bc), dtype=np.uint64),
                             np.array(sorted(h for h in bc if h not in live), dtype=np.uint64),
                             sorted(ch))
                else:
                    final = None
            else:
                final = None
            rollouts.append({'iid': r.instance_id, 'run': r.run_id, 'base': b, 'resolved': bool(r.resolved),
                             'commits': commits, 'n_edit_calls': n_edit_calls, 'n_fail': n_fail, 'n_nonpy': n_nonpy,
                             'n_msgs': len(r.messages), 'final': final, 'final_applied': fin_ok,
                             'final_match_replay': fin_match})
    # DAG between bases (as W1)
    rl = git(gd, 'rev-list', '--parents', *bases).stdout.decode().split('\n')
    par = {}
    for ln in rl:
        if ln:
            x = ln.split(); par[x[0]] = x[1:]
    times = {}
    for ln in git(gd, 'log', '--no-walk=unsorted', '--format=%H %ct', *bases).stdout.decode().split('\n'):
        if ln:
            h, t = ln.split(); times[h] = int(t)
    head = git(gd, 'rev-parse', 'HEAD').stdout.decode().strip()
    fp_head = set(git(gd, 'rev-list', '--first-parent', head).stdout.decode().split())
    bset = set(bases); near = {}
    for b in bases:
        c, fpd, fpa = b, 0, None
        while True:
            ps = par.get(c, [])
            if not ps:
                break
            c = ps[0]; fpd += 1
            if c in bset:
                fpa = c; break
        near[b] = {'fp_anc': fpa, 'fp_dist': fpd if fpa else None}
    gold = {iid: tasks.loc[iid, 'patch'] for iid in trs.instance_id.unique()}
    res = {'repo': repo, 'bases': bases, 'missing_bases': missing, 'times': times, 'vers': vers, 'files': files,
           'blob_h': {k: np.array(v, dtype=np.uint64) for k, v in blob_h.items()}, 'rollouts': rollouts,
           'queries': queries, 'near': near, 'on_head_fp': {b: b in fp_head for b in bases},
           'task_base': {iid: tasks.loc[iid, 'base_commit'] for iid in trs.instance_id.unique()}, 'gold_patch': gold}
    with open(dst + '.tmp', 'wb') as f:
        pickle.dump(res, f, protocol=5)
    os.rename(dst + '.tmp', dst)
    with open(os.path.join(OUT, f'{name}.texts.pkl'), 'wb') as f:
        pickle.dump(texts, f, protocol=5)
    nc = sum(len(x['commits']) for x in rollouts)
    return name, (f'{len(bases)} bases (missing {len(missing)}), {len(rollouts)} rollouts, {nc} commits, '
                  f'{len(texts)} chunks, {len(queries)} queries, {time.time()-t0:.0f}s')

if __name__ == '__main__':
    os.makedirs(os.path.join(D, 'tmp'), exist_ok=True)
    repos = sys.argv[2:]
    if not repos:
        tk = pd.read_parquet(os.path.join(D, 'traj', 'swegym.parquet'))
        ids = set()
        for i in range(3):
            ids |= set(pd.read_parquet(os.path.join(D, 'traj', f'gym{i}.parquet'), columns=['instance_id']).instance_id)
        repos = sorted(set(tk[tk.instance_id.isin(ids)].repo))
    repos = [r for r in repos if os.path.exists(os.path.join(D, 'repos', r.split('/')[1] + '.git', 'DONE'))]
    print('repos', repos, flush=True)
    with Pool(len(repos)) as p:
        for r in p.imap_unordered(work, repos):
            print(time.strftime('%H:%M:%S'), *r, flush=True)
    print('W1A_DONE', flush=True)
