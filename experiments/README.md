# Experiments of the paper

This directory holds the code of the experiments in "Espalier: Efficient Vector Search over Versioned and Branching Data". It is
independent of the library in the repository root. `src/` is the implementation that the paper measures, with the instrumentation
and the alternative designs that the experiments need. `espalier/` in the root is a smaller version of it without them. To use
Espalier, start from the root.

Run all commands below from this directory.

## Layout

| Path | Content |
|---|---|
| `src/` | C++ core (graphs, visibility, routing, lifecycle operations, compaction), its Python interface, layout algorithms, online manager, data loader |
| `baselines/` | Setup of the existing indexes at pinned commits, and thin wrappers around their published code |
| `data/` | Download, chunking and embedding of the four workloads |
| `bench/` | One program per experiment |
| `tests/` | Unit tests, a synthetic history, and an end-to-end smoke test |

## Build and test

Requirements: Linux, an x86-64 CPU with AVX-512, g++ 11 or later, Python 3.10 or later with the packages of `requirements.txt`.

```bash
bash build.sh                       # fetches hnswlib and builds src/*.so
python3 tests/test_core.py
python3 tests/test_espalier_repair.py
python3 tests/test_espalier_latency.py
ESPALIER_RECLAIM_DIR=src python3 tests/test_reclaim.py
python3 tests/test_curves.py
bash tests/smoke.sh /tmp/espalier   # experiment programs on a small synthetic history, about one minute
```

`bash baselines/setup.sh` fetches and builds TANNS, Rewind-HNSW, ACORN and DiskANN. The packages it needs are listed in the script.

## Data

```bash
bash data/fetch.sh DATA MODELS      # SWE-bench, SWE-Gym, Linux and the BGE models
bash data/prepare.sh DATA MODELS    # versions, chunks, queries and embeddings, on one CUDA GPU
```

LongEval-Web is distributed by its organizers (https://researchdata.tuwien.ac.at/records/th5h0-g5f51). Put the links of the two
zip files into `urls.txt`, one per line, and run

```bash
W3_URLS_FILE=urls.txt python3 data/fetch_longeval.py DATA/w3
python3 data/embed_longeval.py --w3-dir DATA/w3 --models MODELS
```

The Android branches in the Linux workload move over time, and embeddings can differ slightly between GPUs, so regenerated data can
differ slightly from the data of the paper.

| `--scope` | Workload |
|---|---|
| `w1:<repository>`, e.g. `w1:django` | SWE-bench |
| `w1a_dag:<repository>`, e.g. `w1a_dag:pandas` | SWE-Gym with rollout branches |
| `w2` | Linux |
| `w3` | LongEval |

## Experiments

Common arguments: `--data-root DATA --splits-dir SPLITS --graph-cache-dir CACHE --scope SCOPE --dim 384|1024 --threads 32`.
Every program writes JSON.

| Paper | Program |
|---|---|
| Per-version latency and memory, memory bounds | `run_layouts.py`, then `run_layouts_full_pool.py --ref <result>` for the complete query pool |
| Recall-latency curves | `run_curves.py --refs <results of run_layouts.py>` |
| Existing indexes | `run_baselines.py` |
| Throughput | `run_throughput.py` |
| SQ8 | `run_sq8.py` |
| Partitioning algorithms | `run_partitioning.py` |
| Query weights | `run_query_weights.py` |
| Visibility encodings | `run_visibility.py --ref <result of run_layouts_full_pool.py> --root <directory that holds data/>` |
| Online manager | `ESPALIER_RECLAIM_DIR=src run_lifecycle.py --subpart online --online-policy delta` |
| Lifecycle operations, compaction | `run_lifecycle.py --subpart ops` and `--subpart gc` |

`run_lifecycle.py` measures latency on the held-out half of the queries. The numbers in the paper for the online manager and for
compaction were measured on the complete query pool, so the output of this program is not identical to them.

Names in the result files:

| Name | Design |
|---|---|
| `U_k`, `UK` | dedicated graph per version |
| `A2_inline`, `A2` | one union graph with a visibility filter |
| `D1_E<n>` | equal-count epochs |
| `D2_s<x>` | share threshold |
| `Espalier_MM`, `Espalier_WDP` | Espalier with the Min-Max and the query-weighted layout |
