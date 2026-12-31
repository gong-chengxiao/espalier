#!/usr/bin/env bash
# Builds the Espalier core. It needs g++ with C++17, OpenMP and an x86-64 CPU with AVX-512.
# hnswlib (header only) is fetched into third_party/ unless HNSW_INC points to a checkout.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
inc="${HNSW_INC:-third_party/hnswlib}"
if [ ! -f "$inc/hnswlib/hnswlib.h" ]; then
    git clone -q https://github.com/nmslib/hnswlib.git "$inc"
    git -C "$inc" checkout -q --detach ca426729609b3221563047ceb269cc1213e0d376
fi
for unit in espalier_core espalier_reclaim_core; do
    g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 -I"$inc" -Isrc "src/$unit.cc" -o "src/$unit.so"
    echo "built src/$unit.so"
done
