#!/usr/bin/env bash
# Fetches the authors' code of the existing indexes at pinned commits, builds it, and compiles the shims.
# Packages on Ubuntu 22.04: build-essential cmake git libopenblas-dev liblapack-dev libboost-all-dev libaio-dev
# libgoogle-perftools-dev libmkl-full-dev
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ext="${EXT_ROOT:-$here/../third_party}"
mkdir -p "$ext"; ext="$(cd "$ext" && pwd)"
get() {
    [ -d "$ext/$1" ] || git clone -q "$2" "$ext/$1"
    git -C "$ext/$1" checkout -q --detach "$3"
}
get hnswlib     https://github.com/nmslib/hnswlib.git            ca426729609b3221563047ceb269cc1213e0d376
get TANNS       https://github.com/BUAA-BDA/TimestampGraph.git   0e8b0aeb334cde61a81688f194cf64b7d230dd84
get ACORN       https://github.com/stanford-futuredata/ACORN.git c259f11cdbec880671658eaa0d8747e2cc9de79d
get DiskANN-cpp https://github.com/microsoft/DiskANN.git         78256bbab4685e1774e78d331e081a153be26823
get rewind-hnsw https://github.com/uofc-dsil/rewind-hnsw.git     534c58861e25de18843fe2df73275061cda1bd59

cmake -S "$ext/ACORN" -B "$ext/ACORN/build" -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=OFF \
    -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$ext/ACORN/build" -j"$(nproc)" --target faiss
cmake -S "$ext/DiskANN-cpp" -B "$ext/DiskANN-cpp/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$ext/DiskANN-cpp/build" -j"$(nproc)"

flags="-O3 -march=native -fopenmp -shared -fPIC"
g++ $flags -std=c++17 -I"$ext/hnswlib" -I"$ext/TANNS/src" "$here/shim_tanns.cc" -o "$here/shim_tanns.so"
g++ $flags -std=c++17 -I"$ext/ACORN" "$here/shim_acorn.cc" -L"$ext/ACORN/build/faiss" \
    -Wl,-rpath,"$ext/ACORN/build/faiss" -lfaiss -o "$here/shim_acorn.so"
g++ $flags -std=c++17 -DMKL_ILP64=0 -I"$ext/DiskANN-cpp/include" -I/usr/include/mkl "$here/shim_diskann.cc" \
    "$ext/DiskANN-cpp/build/src/libdiskann.a" -lmkl_rt -laio -ldl -lpthread -o "$here/shim_diskann.so"
g++ $flags -std=c++20 -DHNSW_MAX_VERSIONS=32768 -DHNSW_ENABLE_METRICS=0 -I"$ext/rewind-hnsw" \
    "$here/shim_rewind.cc" -o "$here/shim_rewind.so"
ls -l "$here"/*.so
