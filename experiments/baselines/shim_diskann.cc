// ctypes shim over DiskANN (cpp_main) in-memory filtered/stitched index.
// - Measures EXACT allocated memory of loaded InMemDataStore + InMemGraphStore + labels/maps (no file double-count)
// - Writes int32_t IDs directly in C++ (initializes buffers to -1, validates < N)
#include <omp.h>
#include <algorithm>
#include <any>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <stack>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <typeindex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>
#include "common_includes.h"
#define private public
#define protected public
#include "utils.h"
#include "parameters.h"
#include "neighbor.h"
#include "distance.h"
#include "abstract_graph_store.h"
#include "abstract_index.h"
#include "index_config.h"
#include "abstract_data_store.h"
#include "in_mem_data_store.h"
#include "in_mem_graph_store.h"
#include "index.h"
#include "index_factory.h"
#undef private
#undef protected

using DiskIndex = diskann::Index<float, uint32_t, uint32_t>;

// Exact compiler-sizeof libstdc++ unordered_map and tsl::robin_set allocated capacities
// Uses libstdc++'s own __cache_default & _Hash_node directly; bucket_count()==1 is inline _M_single_bucket.
template <typename UMap>
static int64_t exact_umap_alloc_bytes(const UMap& m) {
    using NodeT = std::__detail::_Hash_node<
        typename UMap::value_type,
        std::__cache_default<typename UMap::key_type, typename UMap::hasher>::value>;
    int64_t bkt_b = (m.bucket_count() > 1) ? (int64_t)m.bucket_count() * (int64_t)sizeof(void*) : 0;
    return bkt_b + (int64_t)m.size() * (int64_t)sizeof(NodeT);
}

template <typename RSet>
static int64_t exact_robin_set_alloc_bytes(const RSet& rs) {
    // tsl::robin_set stores a flat std::vector<bucket_entry> in m_ht.m_buckets
    const auto& bd = rs.m_ht.m_buckets;
    using EntryT = typename std::decay<decltype(bd)>::type::value_type;
    return (int64_t)bd.capacity() * (int64_t)sizeof(EntryT);
}

extern "C" {
void* dk_load(const char* path, int dim, int threads, int Lmax) {
    const size_t num_frozen_pts = diskann::get_graph_num_frozen_points(path);
    auto config = diskann::IndexConfigBuilder()
                      .with_metric(diskann::L2)
                      .with_dimension(dim)
                      .with_max_points(0)
                      .with_data_load_store_strategy(diskann::DataStoreStrategy::MEMORY)
                      .with_graph_load_store_strategy(diskann::GraphStoreStrategy::MEMORY)
                      .with_data_type(diskann_type_to_name<float>())
                      .with_label_type(diskann_type_to_name<uint32_t>())
                      .with_tag_type(diskann_type_to_name<uint32_t>())
                      .is_dynamic_index(false)
                      .is_enable_tags(false)
                      .is_concurrent_consolidate(false)
                      .is_pq_dist_build(false)
                      .is_use_opq(false)
                      .with_num_pq_chunks(0)
                      .with_num_frozen_pts(num_frozen_pts)
                      .build();
    auto factory = diskann::IndexFactory(config);
    auto index = factory.create_instance();
    index->load(path, threads, Lmax);
    return index.release();
}

// out_6 = [data_store_b, graph_store_b, label_b, locks_fixed_b, retained_query_scratch_b, total_b]
void dk_alloc_bytes(void* p, int64_t* out_6) {
    auto* abs_idx = static_cast<diskann::AbstractIndex*>(p);
    auto* idx = dynamic_cast<DiskIndex*>(abs_idx);
    int64_t data_b = 0, graph_b = 0, label_b = 0, aux_b = 0, scratch_b = 0;
    if (idx) {
        size_t aligned_dim = idx->_dim;
        if (auto* ds = dynamic_cast<diskann::InMemDataStore<float>*>(idx->_data_store.get())) {
            aligned_dim = ds->_aligned_dim;
            data_b = (int64_t)ds->_capacity * (int64_t)ds->_aligned_dim * (int64_t)sizeof(float);
        }
        if (auto* gs = dynamic_cast<diskann::InMemGraphStore*>(idx->_graph_store.get())) {
            graph_b = (int64_t)gs->_graph.capacity() * (int64_t)sizeof(std::vector<uint32_t>);
            for (const auto& nbrs : gs->_graph) {
                graph_b += (int64_t)nbrs.capacity() * (int64_t)sizeof(uint32_t);
            }
        }
        label_b = (int64_t)idx->_location_to_labels.capacity() * (int64_t)sizeof(std::vector<uint32_t>);
        for (const auto& lv : idx->_location_to_labels) {
            label_b += (int64_t)lv.capacity() * (int64_t)sizeof(uint32_t);
        }
        label_b += exact_umap_alloc_bytes(idx->_label_to_start_id);
        label_b += exact_umap_alloc_bytes(idx->_label_map);
        label_b += exact_umap_alloc_bytes(idx->_medoid_counts);
        aux_b = (int64_t)idx->_locks.capacity() * (int64_t)sizeof(diskann::non_recursive_mutex)
              + (int64_t)sizeof(DiskIndex);

        // Measure load-time retained InMemQueryScratch allocations as ACTUALLY allocated (exact capacities & sizeof!)
        std::vector<diskann::InMemQueryScratch<float>*> popped;
        while (!idx->_query_scratch.empty()) {
            auto* sc = idx->_query_scratch.pop();
            if (!sc) break;
            popped.push_back(sc);
            int64_t sb = (int64_t)sizeof(diskann::InMemQueryScratch<float>);
            sb += (int64_t)aligned_dim * (int64_t)sizeof(float);
            sb += (int64_t)sc->_pool.capacity() * (int64_t)sizeof(diskann::Neighbor);
            sb += (int64_t)(sc->_best_l_nodes.capacity() + 1) * (int64_t)sizeof(diskann::Neighbor);
            sb += (int64_t)sc->_occlude_factor.capacity() * (int64_t)sizeof(float);
            sb += exact_robin_set_alloc_bytes(sc->_inserted_into_pool_rs);
            if (sc->_inserted_into_pool_bs) {
                sb += (int64_t)sc->_inserted_into_pool_bs->num_blocks() * (int64_t)sizeof(unsigned long);
            }
            sb += (int64_t)sc->_id_scratch.capacity() * (int64_t)sizeof(uint32_t);
            sb += (int64_t)sc->_dist_scratch.capacity() * (int64_t)sizeof(float);
            sb += exact_robin_set_alloc_bytes(sc->_expanded_nodes_set);
            sb += (int64_t)sc->_expanded_nghrs_vec.capacity() * (int64_t)sizeof(diskann::Neighbor);
            sb += (int64_t)sc->_occlude_list_output.capacity() * (int64_t)sizeof(uint32_t);
            scratch_b += sb;
        }
        for (auto* sc : popped) idx->_query_scratch.push(sc);
    }
    out_6[0] = data_b;
    out_6[1] = graph_b;
    out_6[2] = label_b;
    out_6[3] = aux_b;
    out_6[4] = scratch_b;
    out_6[5] = data_b + graph_b + label_b + aux_b + scratch_b;
}

void dk_free(void* p) { delete static_cast<diskann::AbstractIndex*>(p); }

void dk_run_i32(void* p, const float* Q, int nq, int dim, const char* label, int L, int k,
                int max_valid_id, int threads, int32_t* oi, float* od, uint64_t* nd, double* qs) {
    auto* index = static_cast<diskann::AbstractIndex*>(p);
    std::string raw(label);
    omp_set_num_threads(threads);
#pragma omp parallel
    {
        std::vector<uint32_t> tmp_i((size_t)k, UINT32_MAX);
#pragma omp for schedule(dynamic, 1)
        for (int64_t i = 0; i < (int64_t)nq; i++) {
            int32_t* out_i = oi + (size_t)i * k;
            float* out_d = od + (size_t)i * k;
            for (int j = 0; j < k; ++j) { tmp_i[j] = UINT32_MAX; out_i[j] = -1; out_d[j] = 1e30f; }
            auto t0 = std::chrono::steady_clock::now();
            auto r = index->search_with_filters((float*)(Q + i * dim), raw, k, L, tmp_i.data(), out_d);
            qs[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            for (int j = 0; j < k; ++j) {
                uint32_t v = tmp_i[j];
                out_i[j] = (v < (uint32_t)max_valid_id) ? (int32_t)v : -1;
            }
            nd[i] = r.second;
        }
    }
}
}
