# Espalier

Espalier is an in-memory index for approximate nearest neighbor search over versioned and branching data. It answers a query on any
version of a dataset (a commit on the main line, a branch, a merge) by searching one HNSW graph, and keeps all versions within a
fixed factor of the memory that a single graph over all vectors needs.

## How it works

- **One vector store.** Every distinct vector is stored once. Graphs refer to vectors by id.
- **Segments.** The versions on the main line, the *spine*, are divided into consecutive ranges. Each range has one graph over the
  union of its versions. The search cost of a version grows as its share of the graph shrinks, so the ranges are chosen by a dynamic
  program that maximizes the smallest share of any version under the memory bound. Given query weights, it minimizes the expected
  search cost instead.
- **Branches.** A branch version lives in the segment of the spine version that it descends from. Creating one builds no graph and
  only inserts the vectors that the segment does not hold yet.
- **Visibility.** Each segment records which of its nodes a version holds, as one bitmap per version. Beyond 64 versions it
  uses 4 bytes per node plus a small delta per branch version if that is smaller. The search checks it at every node.
- **Online maintenance.** Commits extend the newest segment or open a new one, segments that drift are split, and adjacent segments
  are merged when memory runs short. Deleting a branch reclaims its nodes in place. Deleting old versions rebuilds the affected
  segments while the old graphs stay in place.

## Build

Requirements: Linux, an x86-64 CPU with AVX-512, g++ with C++17 and OpenMP, Python 3.9 or later, NumPy.

```bash
pip install -r requirements.txt
./build.sh                          # fetches hnswlib (header only) and compiles the native core
python examples/quickstart.py
```

There is nothing to install. Add the repository to `PYTHONPATH` to use the package elsewhere.

## Use

```python
import numpy as np
from espalier import Index

index = Index(dim=128, beta=0.2)            # at most 1.2x the memory of one graph over the live vectors
ids = index.add(vectors)                    # float32, shape (n, 128)
index.commit("v1", ids)                     # a version is a set of vector ids
index.commit("v2", np.concatenate([ids[10:], index.add(more)]))

index.commit("exp", np.concatenate([ids, index.add(extra)]), parent="v1")   # a branch version
index.merge("v3", source="exp")             # apply its changes to the newest version of the main line

neighbors, distances = index.search("v3", queries, k=10, ef=64)

index.delete_branch("exp")
index.delete_history("v1")
```

| Method | Purpose |
|---|---|
| `add(vectors)` | Store vectors and return their ids |
| `build(versions, parents, weights)` | Index an existing history at once, with the optimized layout |
| `commit(version, ids, parent)` | Add a version to the main line, or to a branch if `parent` is given |
| `merge(version, source, target, base)` | Three-way merge of a branch version into the main line or another branch |
| `delete_branch(*versions)` | Delete branch versions and reclaim their nodes |
| `delete_history(*versions)` | Delete main-line versions and rebuild the affected segments |
| `search(version, queries, k, ef)` | Approximate nearest neighbors under the squared Euclidean distance |
| `search_exact(version, queries, k)` | Exact neighbors, to choose `ef` |
| `segments()`, `memory()`, `stats` | Current layout, allocated bytes per component, and maintenance counters |

For cosine similarity, normalize the vectors first.

An `Index` is not thread-safe. `espalier.Segment` offers a single segment with concurrent readers and one writer. Its
`delete_history` builds the new graph while other threads keep searching the old one, and can calibrate `ef` for the surviving
versions before the swap.

The index lives in memory and has no on-disk format.

## Code

| Path | Contents |
|---|---|
| `espalier/index.py` | Public interface |
| `espalier/layout.py` | Initial layout under the memory bound |
| `espalier/manager.py` | Online maintenance: commits, branches, deletions, memory accounting |
| `espalier/restructure.py` | Splits, merges and local repartitioning of segments |
| `espalier/reclaim.py` | In-place reclamation after a branch deletion |
| `espalier/segment.py` | One segment with concurrent readers and shadow compaction |
| `espalier/core.py` | Bindings of the native core |
| `src/hnsw_base.cc` | HNSW construction (through hnswlib), the flat graph format, incremental insertion |
| `src/espalier_core.cc` | Visibility encodings, filtered search, layout programs, lifecycle operations |
| `tests/` | Unit tests |
| `experiments/` | Code of the experiments in the paper, independent of the library |

## Tests

```bash
for t in tests/test_*.py; do python "$t"; done
```

## Paper

The design and its evaluation are described in the paper "Espalier: Efficient Vector Search over Versioned and Branching Data".
[`experiments/`](experiments/README.md) contains the code of its experiments, including the preparation of the datasets.

## License

Espalier is licensed under the [Apache License 2.0](LICENSE). Graph construction uses
[hnswlib](https://github.com/nmslib/hnswlib), and `src/hnsw_base.cc` and `experiments/src/hnsw_base.cc` contain code adapted from it.
hnswlib is also licensed under the Apache License 2.0.
