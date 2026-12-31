"""Small synthetic histories for the tests, linear and branched."""
import numpy as np


def fixture(branched):
    rng = np.random.default_rng(42)
    vers, spine, branches, order = {}, [], {}, []
    start = 0
    for i in range(48):
        if i:
            start += (120 if i <= 12 else 30) if branched else 60
        v = f"v{i:02d}"
        spine.append(v)
        order.append(v)
        vers[v] = np.arange(start, start + 1500, dtype=np.int32)
        branches[v] = []
        if branched:
            for j in range(2):
                b = f"{v}-b{j}"
                branches[v].append(b)
                order.append(b)
                # Replace 8 ids with unique branch-only ids.
                base = 4096 + (2*i + j)*8
                vers[b] = np.r_[vers[v][8:], np.arange(base, base+8, dtype=np.int32)]
    n = max(int(a[-1]) for a in vers.values()) + 1
    matrix = rng.standard_normal((n + 100, 384), dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return dict(name="w1a_dag:local" if branched else "w1:local", dim=384,
                spine=spine, branches_of=branches, order=order, vers=vers,
                X=matrix[:n], Q=matrix[n:])
