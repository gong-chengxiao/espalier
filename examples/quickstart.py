"""A small versioned dataset: commits, a branch, a merge and deletions. Run from the repository root."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from espalier import Index, recall

DIM = 128
rng = np.random.default_rng(0)


def vectors(n):
    return rng.standard_normal((n, DIM), dtype=np.float32)


queries = vectors(100)
index = Index(dim=DIM, beta=0.2, threads=4)

# Main line: 30 versions, each replacing 2% of its predecessor's vectors.
ids = index.add(vectors(5000))
index.commit("v0", ids)
for i in range(1, 30):
    ids = np.concatenate([ids[100:], index.add(vectors(100))])
    index.commit(f"v{i}", ids)

# A branch that forks from an old version, with two commits of its own.
branch = np.concatenate([index.ids("v10")[20:], index.add(vectors(30))])
index.commit("fix-1", branch, parent="v10")
branch = np.concatenate([branch, index.add(vectors(10))])
index.commit("fix-2", branch, parent="fix-1")

# The merge applies the changes of the branch since v10 to the newest version of the main line.
index.merge("v30", source="fix-2")

for version in ("v0", "v10", "fix-2", "v30"):
    found, _ = index.search(version, queries, k=10, ef=200)
    truth, _ = index.search_exact(version, queries, k=10)
    print(f"{version:6} recall@10 = {recall(found, truth):.3f}")


def report(event):
    m = index.memory()
    print(f"{event}: {len(index.versions)} versions, {len(index.segments())} segments, "
          f"{m['total_bytes'] / 1e6:.1f} MB (bound {m['bound_bytes'] / 1e6:.1f} MB)")


report("after the merge")
index.delete_branch("fix-1", "fix-2")
report("after deleting the branch")
index.delete_history(*[f"v{i}" for i in range(15)])
report("after deleting the first 15 versions")
index.close()
