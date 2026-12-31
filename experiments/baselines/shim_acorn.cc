// ctypes shim over authors' ACORN code (stanford-futuredata/ACORN).
// - Reports exact allocated capacities of vector store (IndexFlat::xb), ACORN graph vectors, and metadata
// - Writes int32_t IDs directly in C++ (initializes buffers to -1, rejects invalid IDs, zero Python copy)
#include <faiss/IndexACORN.h>
#include <faiss/IndexFlat.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/index_io.h>
#include <omp.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

struct AH {
    std::vector<int> meta;
    faiss::IndexACORNFlat* idx;
    int d;
};

extern "C" {
void* ac_build(const float* X, const int32_t* gids, int n, int d, int M, int gamma, int M_beta, int threads,
               int capacity, double* secs) {
    AH* h = new AH();
    h->d = d;
    h->meta.reserve(capacity);  // ACORN keeps a raw pointer to metadata: never reallocate
    h->meta.assign(n, 0);
    h->idx = new faiss::IndexACORNFlat(d, M, gamma, h->meta, M_beta);
    std::vector<float> xb((size_t)n * d);
    for (int i = 0; i < n; i++) memcpy(&xb[(size_t)i * d], X + (size_t)gids[i] * d, sizeof(float) * d);
    omp_set_num_threads(threads);
    auto t0 = std::chrono::steady_clock::now();
    h->idx->add(n, xb.data());
    *secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return h;
}

void ac_alloc_bytes(void* p, int64_t* out_5) {
    AH* h = (AH*)p;
    const faiss::ACORN& a = h->idx->acorn;
    int64_t vec_b = 0;
    if (auto* flat = dynamic_cast<faiss::IndexFlat*>(h->idx->storage)) {
        vec_b = (int64_t)flat->codes.capacity() * (int64_t)sizeof(uint8_t);
        if (vec_b == 0) vec_b = (int64_t)h->idx->ntotal * (int64_t)h->d * (int64_t)sizeof(float);
    } else {
        vec_b = (int64_t)h->idx->ntotal * (int64_t)h->d * (int64_t)sizeof(float);
    }
    int64_t graph_b = (int64_t)a.neighbors.capacity() * (int64_t)sizeof(faiss::ACORN::NeighNode)
                    + (int64_t)a.offsets.capacity() * (int64_t)sizeof(size_t)
                    + (int64_t)a.levels.capacity() * (int64_t)sizeof(int)
                    + (int64_t)a.nb_per_level.capacity() * (int64_t)sizeof(faiss::ACORN::storage_idx_t)
                    + (int64_t)a.cum_nneighbor_per_level.capacity() * (int64_t)sizeof(int)
                    + (int64_t)a.assign_probas.capacity() * (int64_t)sizeof(double);
    int64_t meta_b = (int64_t)h->meta.capacity() * (int64_t)sizeof(int)
                   + (int64_t)sizeof(faiss::IndexACORNFlat);
    out_5[0] = vec_b;
    out_5[1] = graph_b;
    out_5[2] = meta_b;
    out_5[3] = 0;
    out_5[4] = vec_b + graph_b + meta_b;
}

long long ac_graph_bytes(void* p) {
    int64_t out[5];
    ac_alloc_bytes(p, out);
    return (long long)out[1];
}

long long ac_ntotal(void* p) { return ((AH*)p)->idx->ntotal; }

int ac_save(void* p, const char* path) {
    try { faiss::write_index(((AH*)p)->idx, path); return 1; }
    catch (const std::exception& e) { fprintf(stderr, "ac_save: %s\n", e.what()); return 0; }
}

// For search only: the authors' file format does not store the construction metadata.
void* ac_load(const char* path) {
    try {
        faiss::Index* x = faiss::read_index(path);
        auto* f = dynamic_cast<faiss::IndexACORNFlat*>(x);
        if (!f) { delete x; return nullptr; }
        AH* h = new AH();
        h->idx = f;
        h->d = f->d;
        return h;
    } catch (const std::exception& e) { fprintf(stderr, "ac_load: %s\n", e.what()); return nullptr; }
}

void ac_free(void* p) {
    AH* h = (AH*)p;
    delete h->idx;
    delete h;
}

void ac_run_i32(void* p, const float* Q, int nq, const uint8_t* filt, int ef, int k, int threads,
                int32_t* oi, float* od, uint64_t* nd, double* qs) {
    AH* h = (AH*)p;
    faiss::IndexACORNFlat* ix = h->idx;
    int64_t ntot = (int64_t)ix->ntotal;
    faiss::SearchParametersACORN params;
    params.efSearch = ef;
    ix->acorn.efSearch = ef;
    omp_set_num_threads(threads);
#pragma omp parallel
    {
        faiss::VisitedTable vt(ix->ntotal);
        faiss::DistanceComputer* dis = ix->storage->get_distance_computer();
        std::vector<int64_t> tmp_i((size_t)k, -1);
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < nq; i++) {
            float* simi = od + (size_t)i * k;
            int32_t* out_i = oi + (size_t)i * k;
            for (int j = 0; j < k; ++j) { tmp_i[j] = -1; out_i[j] = -1; simi[j] = 1e30f; }
            auto t0 = std::chrono::steady_clock::now();
            dis->set_query(Q + (size_t)i * h->d);
            faiss::maxheap_heapify(k, simi, tmp_i.data());
            faiss::ACORNStats st = ix->acorn.hybrid_search(*dis, k, tmp_i.data(), simi, vt, (char*)filt, &params);
            faiss::maxheap_reorder(k, simi, tmp_i.data());
            qs[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            for (int j = 0; j < k; ++j) {
                int64_t v = tmp_i[j];
                out_i[j] = (v >= 0 && v < ntot) ? (int32_t)v : -1;
            }
            nd[i] = st.ndis + st.n3;
        }
        delete dis;
    }
}
}
