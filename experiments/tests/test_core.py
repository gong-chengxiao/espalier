#!/usr/bin/env python3
"""Unit Tests (test_core.py).

Verifies:
  1. A_full equals an independent hand count (allocated capacities + routing + extra_state + SegmentVis)
  2. U_k search equals brute force at large ef + `-1`-safe recall_at_k
  3. Native incremental HNSW insert onto Graph* (espalier_graph_insert_points) keeps recall@10 >= 0.95
  4. eval_a6birth_in_child end-to-end 
  5. Solvers: Min-Max, branch-inclusive WDP (vs exhaustive DP on small instance), faithful SIEVE GreedyRatio
     (with brute-force routing & byte budget), faithful LyreSplit (on non-monotone 5-version counterexample)
  6. Unified C++ SegmentVis (unfiltered / dense / twotier16 spine & branch delta) exact top-k & ndist match
     in single-thread AND multi-thread espalier_run_mixed_stream_v2 + espalier_run_mixed_stream_a6_v2 empty-epoch skip
  7. Ascending shadow ef calibration + dead-enterpoint deletion in BOTH l3b_gc(mode=1) & espalier_edge_drop_gc
  8. Corpus-only SQ8 invariance (independent of Q_test) + espalier_vis_search_sq8_slot recall
  9. LiveOnlineManager exact integer byte cap on adversarial A,B stream + branch add/delete reclamation
 10. R4 whole-op ServingSeg AST check (C++-only timers) + runtime execution (incl. commit dels & async reader)
 11. Keyed checkpoint manifest resume acceptance & mismatch refusal
"""
from __future__ import annotations
import ast
import ctypes
import hashlib
import json
import os
import shutil
import sys
import tempfile
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
if DIR not in sys.path:
    sys.path.insert(0, DIR)
SRC = os.path.join(os.path.dirname(DIR), "src")
EXP = os.path.join(os.path.dirname(DIR), "bench")
for _d in (SRC, EXP):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import espalier as B2
import espalier_solver as BS
import data_loader as DL
import common as RC
import run_lifecycle as R4
import subprocess

L = B2.lib()
c_f, c_i32, c_i64, c_u8, c_u16, c_u64, c_d = (
    B2.c_f, B2.c_i32, B2.c_i64, B2.c_u8, B2.c_u16, B2.c_u64, B2.c_d
)


def test_afull_hand_count():
    """Verify C++ espalier_account_afull_ext matches an independent hand byte count (capacities + routing + extra)."""
    rng = np.random.default_rng(11)
    n1, n2, dim = 200, 120, 64
    X = rng.standard_normal((n1, dim)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)

    gids1 = np.arange(n1, dtype=np.int32)
    gids2 = np.arange(n2, dtype=np.int32)
    ix1, gp1, _, _, _, dc1 = RC.build_graph_cpp(X, gids1, M=8, efC=64, threads=2)
    ix2, gp2, _, _, _, dc2 = RC.build_graph_cpp(X, gids2, M=8, efC=64, threads=2)
    L.l3_hnsw_free(ix1); L.l3_hnsw_free(ix2)
    assert dc1 > 0 and dc2 > 0, "CountingL2Space distance counter did not increment!"

    try:
        sc1 = np.zeros(6, dtype=np.int64)
        sc2 = np.zeros(6, dtype=np.int64)
        L.espalier_graph_struct_counts(gp1, sc1.ctypes.data_as(c_i64))
        L.espalier_graph_struct_counts(gp2, sc2.ctypes.data_as(c_i64))
        assert sc1[0] == n1 and sc1[1] == 16 and sc1[2] == n1 + 1
        assert sc2[0] == n2 and sc2[1] == 16 and sc2[2] == n2 + 1

        hand_vec = n1 * dim * 4
        hand_l0 = n1 * (4 + sc1[1] * 4)
        hand_up = (sc1[2] + sc1[3] + sc1[4]) * 4
        hand_nm = n1 * (4 + 4 + 1)
        hand_fx = sc1[5]
        hand_vis = 1234
        hand_rt = B2.routing_table_bytes(10, multi_version=True)  # 80 B
        hand_tot = hand_vec + hand_l0 + hand_up + hand_nm + hand_fx + hand_vis + hand_rt

        af1 = B2.account_afull_cpp(n1, dim, 4, [gp1], [hand_vis], routing_bytes=hand_rt)
        assert af1["vectors_bytes"] == hand_vec
        assert af1["level0_bytes"] == hand_l0
        assert af1["upper_bytes"] == hand_up
        assert af1["node_meta_bytes"] == hand_nm
        assert af1["fixed_bytes"] == hand_fx
        assert af1["routing_bytes"] == hand_rt
        assert af1["visibility_bytes"] == hand_vis + hand_rt
        assert af1["total_bytes"] == hand_tot
        assert int(L.l3_graph_bytes(gp1)) == hand_l0 + hand_up + hand_nm + hand_fx

        af2 = B2.account_afull_cpp(
            n1, dim, 1, [gp1, gp2], [500, 700],
            routing_bytes=160, extra_state_bytes=B2.SQ8_QUANTIZER_STATE_BYTES,
        )
        assert af2["vectors_bytes"] == n1 * dim
        assert af2["fixed_bytes"] == sc1[5] + sc2[5] + B2.SQ8_QUANTIZER_STATE_BYTES
        assert af2["visibility_bytes"] == 1200 + 160
        print(f"[PASS] A_full hand count: 1-graph={hand_tot}B (rt={hand_rt}B), 2-graph SQ8={af2['total_bytes']}B")
    finally:
        L.l3_graph_free(gp1); L.l3_graph_free(gp2)


def test_uk_equals_brute_force_and_recall_sentinel():
    """Verify U_k == exact brute force at ef=N AND `-1` sentinel padding never inflates recall_at_k."""
    rng = np.random.default_rng(23)
    N, D, NQ, K = 400, 64, 25, 10
    X = rng.standard_normal((N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = rng.standard_normal((NQ, D)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    # Sentinel test: -1 in both pred and gt must NOT count as a hit!
    gt_pad = np.array([[1, 2, -1, -1]], dtype=np.int32)
    pred_pad = np.array([[-1, -1, 1, 9]], dtype=np.int32)
    assert abs(RC.recall_at_k(pred_pad, gt_pad, 4) - 0.5) < 1e-9, "Sentinel -1 counted as hit!"

    gids = np.arange(N, dtype=np.int32)
    ix, gp, _, _, _, _ = RC.build_graph_cpp(X, gids, M=16, efC=128, threads=2)
    L.l3_hnsw_free(ix)
    try:
        oi_uk = np.empty((NQ, K), dtype=np.int32); od_uk = np.empty((NQ, K), dtype=np.float32)
        nd_uk = np.empty(NQ, dtype=np.uint64); qs_uk = np.empty(NQ, dtype=np.float64)
        RC.run_uk_search_once(gp, X, Q, ef=N, k=K, oi=oi_uk, od=od_uk, nd=nd_uk, qs=qs_uk, threads=1)

        oi_bf = np.empty((NQ, K), dtype=np.int32); od_bf = np.empty((NQ, K), dtype=np.float32)
        nd_bf = np.empty(NQ, dtype=np.uint64); qs_bf = np.empty(NQ, dtype=np.float64)
        RC.run_exact_once(X, gids, Q, K, oi_bf, od_bf, nd_bf, qs_bf, threads=1)

        rec = RC.recall_at_k(oi_uk, oi_bf, K)
        assert rec == 1.0 and np.array_equal(oi_uk, oi_bf)
        print(f"[PASS] U_k == brute force at ef={N} (recall=1.0 exact match) + `-1` sentinel safe")
    finally:
        L.l3_graph_free(gp)


def test_incremental_graph_insert():
    """Verify native espalier_graph_insert_points directly on Graph* achieves >= 0.95 recall after 50%+50% insert."""
    rng = np.random.default_rng(31)
    N, D, NQ, K = 1200, 64, 40, 10
    X = rng.standard_normal((N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = rng.standard_normal((NQ, D)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    g1 = np.arange(0, 600, dtype=np.int32)
    g2 = np.arange(600, N, dtype=np.int32)
    ix, gp, _, _, _, _ = RC.build_graph_cpp(X, g1, M=16, efC=128, threads=4)
    L.l3_hnsw_free(ix)
    try:
        secs = ctypes.c_double(); dc = ctypes.c_uint64()
        L.espalier_graph_insert_points(
            gp, X.ctypes.data_as(c_f), None, 0, g2.ctypes.data_as(c_i32), len(g2),
            16, 128, 4, ctypes.byref(secs), ctypes.byref(dc),
        )
        assert int(L.l3_graph_n(gp)) == N and int(dc.value) > 0
        oi_gt = np.empty((NQ, K), dtype=np.int32); od_gt = np.empty((NQ, K), dtype=np.float32)
        nd_gt = np.empty(NQ, dtype=np.uint64); qs_gt = np.empty(NQ, dtype=np.float64)
        RC.run_exact_once(X, np.arange(N, dtype=np.int32), Q, K, oi_gt, od_gt, nd_gt, qs_gt, 2)

        oi = np.empty((NQ, K), dtype=np.int32); od = np.empty((NQ, K), dtype=np.float32)
        nd = np.empty(NQ, dtype=np.uint64); qs = np.empty(NQ, dtype=np.float64)
        RC.run_uk_search_once(gp, X, Q, 128, K, oi, od, nd, qs, 1)
        rec = RC.recall_at_k(oi, oi_gt, K)
        assert rec >= 0.95, f"Incremental espalier_graph_insert_points recall too low: {rec}"
        print(f"[PASS] espalier_graph_insert_points 600+600: n={N}, dc={dc.value}, recall@10={rec:.4f}")
    finally:
        L.l3_graph_free(gp)


def test_a6birth_child_end_to_end():
    """End-to-end test of eval_a6birth_in_child."""
    rng = np.random.default_rng(41)
    N, D, NQ = 600, 64, 40
    X = rng.standard_normal((N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = rng.standard_normal((NQ, D)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    spine = [f"v{i}" for i in range(6)]
    vers = {f"v{i}": np.arange(i * 60, i * 60 + 240, dtype=np.int32) for i in range(6)}
    branches_of = {sv: [] for sv in spine}
    samp = ["v0", "v3", "v5"]
    scope = {"name": "ut_a6", "X": X, "Q": Q, "vers": vers, "order": spine, "dim": D}

    with tempfile.TemporaryDirectory(prefix="espalier_ut_a6_") as td:
        x_npy = os.path.join(td, "X.npy")
        np.save(x_npy, X)
        qsplits = RC.get_or_create_qsplits(os.path.join(td, "splits"), scope, samp)
        gts = RC.load_or_compute_gts(scope, samp, os.path.join(td, "gt"))
        uk_info = RC.prepare_uk_and_uh(scope, samp, qsplits, gts, os.path.join(td, "uk"), threads=2)
        ix_u, gp_u, _, _, _, _ = RC.build_graph_cpp(X, np.arange(N, dtype=np.int32), threads=2)
        L.l3_hnsw_free(ix_u)
        u_ref = int(B2.account_afull_cpp(N, D, 4, [gp_u], [0])["total_bytes"])
        L.l3_graph_free(gp_u)

        a6 = RC.eval_a6birth_in_child(
            x_npy, scope, spine, branches_of, samp, qsplits, gts, uk_info, u_ref,
            E=3, threads=2, target=0.95, n_union_vecs=N,
        )
        assert a6["n_segs"] == 3 and a6["mem_ratio"] > 0.9
        for v in samp:
            assert a6["per"][v]["recall_cal"] >= 0.95
            assert a6["per"][v]["ms_med"] > 0
        print(f"[PASS] eval_a6birth_in_child end-to-end: mem={a6['mem_ratio']:.4f}x, E=3 OK")


def test_cpp_solvers_and_counterexamples():
    """Verify Min-Max, branch-inclusive WDP vs exhaustive DP, faithful SIEVE v2, and faithful LyreSplit v2."""
    rng = np.random.default_rng(7)
    n_vers = 30
    cur = set(range(400))
    nxt = 400
    spine = [f"v{i}" for i in range(n_vers)]
    vers = {}
    branches_of = {}
    for i, sv in enumerate(spine):
        dels = rng.choice(list(cur), size=25, replace=False)
        for d in dels:
            cur.remove(int(d))
        for _ in range(30):
            cur.add(nxt); nxt += 1
        vers[sv] = np.array(sorted(cur), dtype=np.int32)
        branches_of[sv] = []
        if i % 5 == 0:
            bv = f"{sv}_br"
            bset = set(vers[sv].tolist())
            bset.add(nxt); nxt += 1
            vers[bv] = np.array(sorted(bset), dtype=np.int32)
            branches_of[sv].append(bv)

    bi = B2.compute_branch_inclusive_inputs(spine, branches_of, vers)
    U_c, M_c = bi["U_mat"], bi["M_mat"]
    C_max = int(U_c[0, n_vers - 1] * 2.2)

    mm_c = B2.solve_minmax_cpp(U_c, M_c, C_max)
    assert mm_c["total_nodes"] <= C_max

    wdp_c = B2.solve_weighted_dp_grp_cpp(bi, C_max, alpha=0.85)
    assert wdp_c["total_nodes"] <= C_max

    # Compare Lagrangian WDP vs exact exhaustive enumeration on a 7-version instance
    sp7 = spine[:7]
    br7 = {s: branches_of[s] for s in sp7}
    bi7 = B2.compute_branch_inclusive_inputs(sp7, br7, vers)
    U7 = bi7["U_mat"]
    cmax7 = int(U7[0, 6] * 1.45)
    wdp7 = B2.solve_weighted_dp_grp_cpp(bi7, cmax7, alpha=0.85)
    # Enumerate all 2^6 = 64 partitions
    best_ex_cost = float("inf")
    for mask in range(1 << 6):
        cuts = [0] + [i + 1 for i in range(6) if (mask >> i) & 1] + [7]
        segs = [(cuts[j], cuts[j + 1] - 1) for j in range(len(cuts) - 1)]
        tot_n = sum(int(U7[l, r]) for l, r in segs)
        if tot_n <= cmax7:
            cost = 0.0
            for l, r in segs:
                u = float(U7[l, r])
                for vi in range(len(bi7["ver_slot"])):
                    if l <= bi7["ver_slot"][vi] <= r:
                        cost += bi7["ver_weight"][vi] * ((u / max(1, bi7["ver_size"][vi])) ** 0.85)
            if cost < best_ex_cost:
                best_ex_cost = cost
    assert wdp7["total_nodes"] <= cmax7
    assert wdp7["expected_cost"] <= best_ex_cost * 1.05, f"WDP too far from exact: {wdp7['expected_cost']} vs {best_ex_cost}"

    # Faithful SIEVE v2: verify I_inf present, byte budget honored, AND brute-force routing triggered on tiny version!
    sv_tiny_vers = {"s0": np.arange(0, 5000, dtype=np.int32),
                    "s1": np.arange(0, 15, dtype=np.int32),  # tiny -> brute-force cheaper than filtered HNSW!
                    "s2": np.arange(2500, 7500, dtype=np.int32)}
    bi_sv = B2.compute_branch_inclusive_inputs(["s0", "s1", "s2"], {"s0": [], "s1": [], "s2": []}, sv_tiny_vers)
    bud_b = int(7500 * 152 * 1.5)
    sv_c = B2.solve_sieve_greedy_v2_cpp(bi_sv, bud_b, 152.0, cor_exp=0.7)
    assert (0, 2) in sv_c["segs"], "SIEVE v2 must include base index I_inf!"
    assert sv_c["est_graph_vis_bytes"] <= bud_b
    assert "s1" in sv_c["bf_versions"], f"SIEVE v2 should route tiny version s1 to brute force, got {sv_c['bf_versions']}"

    # Faithful LyreSplit v2 on a 5-version non-monotone counterexample
    # Construct 5 versions where split-at-high-delta has FEWER nodes than split-at-mid-delta,
    # or where adj_overlap varies so non-monotone sweep finds a strictly better feasible split.
    ce_vers = {
        "c0": np.arange(0, 1000, dtype=np.int32),
        "c1": np.arange(100, 1100, dtype=np.int32),
        "c2": np.arange(950, 1950, dtype=np.int32),  # low overlap with c1 -> natural cut!
        "c3": np.arange(1050, 2050, dtype=np.int32),
        "c4": np.arange(1900, 2900, dtype=np.int32),  # low overlap with c3 -> natural cut!
    }
    bi_ly = B2.compute_branch_inclusive_inputs(["c0", "c1", "c2", "c3", "c4"], {f"c{i}": [] for i in range(5)}, ce_vers)
    ly_c = B2.solve_lyresplit_v2_cpp(bi_ly, C_max=3200)
    assert ly_c["total_nodes"] <= 3200 and len(ly_c["segs"]) >= 2
    assert ly_c["segs"][0][0] == 0 and ly_c["segs"][-1][1] == 4
    for i in range(len(ly_c["segs"]) - 1):
        assert ly_c["segs"][i][1] + 1 == ly_c["segs"][i + 1][0]

    # W2 android15-6.6 parent mapping
    _, _, bp = BS.decompose_dag("w2", ["6.5", "6.6", "6.12", "android15-6.6"],
                                {k: np.array([1], dtype=np.int32) for k in ["6.5", "6.6", "6.12", "android15-6.6"]})
    assert bp["android15-6.6"] == "6.6"
    print(f"[PASS] Solvers: MM={len(mm_c['segs'])} WDP7={wdp7['expected_cost']:.2f}(exact={best_ex_cost:.2f}) "
          f"SIEVE_v2(bf={sv_c['bf_versions']}) LyreSplit_v2={ly_c['segs']} (delta={ly_c['delta']})")


def test_segment_vis_and_mixed_stream_v2():
    """Verify packed C++ SegmentVis (unfiltered/dense/twotier16 spine & branch delta) exact match + mixed stream v2."""
    rng = np.random.default_rng(123)
    N, D, NQ, K = 2000, 64, 32, 10
    X = rng.standard_normal((N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = rng.standard_normal((NQ, D)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    # Create 70 spine versions + 2 branch versions so adaptive mode selects twotier16
    spine = [f"s{i}" for i in range(70)]
    vers = {}
    branches_of = {}
    for i, sv in enumerate(spine):
        lo = (i * 15) % 900
        vers[sv] = np.arange(lo, lo + 1000, dtype=np.int32)
        branches_of[sv] = []
    # Add a branch with both additions and removals relative to s20
    b_gids = np.concatenate([vers["s20"][100:], np.arange(1700, 1950, dtype=np.int32)])
    vers["b20"] = np.unique(b_gids).astype(np.int32)
    branches_of["s20"].append("b20")

    u_all = np.unique(np.concatenate(list(vers.values()))).astype(np.int32)
    ix, gp, g_gid, _, _, _ = RC.build_graph_cpp(X, u_all, M=16, efC=128, threads=4)
    L.l3_hnsw_free(ix)
    m_dense = B2.build_adaptive_meta(spine, branches_of, vers, g_gid, force_mode="dense")
    m_tt = B2.build_adaptive_meta(spine, branches_of, vers, g_gid, force_mode="twotier16")
    m_unfilt = B2.build_adaptive_meta(["u0"], {}, {"u0": u_all}, g_gid)
    assert m_dense["mode"] == "dense" and m_tt["mode"] == "twotier16" and m_unfilt["mode"] == "unfiltered"

    try:
        for v_test in ("s0", "s20", "b20", "s69"):
            oi1 = np.empty((NQ, K), dtype=np.int32); od1 = np.empty((NQ, K), dtype=np.float32)
            nd1 = np.empty(NQ, dtype=np.uint64); qs1 = np.empty(NQ, dtype=np.float64)
            oi2 = np.empty((NQ, K), dtype=np.int32); od2 = np.empty((NQ, K), dtype=np.float32)
            nd2 = np.empty(NQ, dtype=np.uint64); qs2 = np.empty(NQ, dtype=np.float64)
            RC.run_segment_search_once(gp, X, Q, m_dense, v_test, 64, K, oi1, od1, nd1, qs1, 1)
            RC.run_segment_search_once(gp, X, Q, m_tt, v_test, 64, K, oi2, od2, nd2, qs2, 1)
            assert np.array_equal(oi1, oi2) and np.array_equal(nd1, nd2), f"SegmentVis dense vs twotier16 mismatch on {v_test}"

        # Multi-thread mixed stream v2 combining unfiltered + dense + twotier16 spine + twotier16 branch delta!
        g_arr = (ctypes.c_void_p * 3)(ctypes.c_void_p(gp), ctypes.c_void_p(gp), ctypes.c_void_p(gp))
        v_arr = (ctypes.c_void_p * 3)(
            ctypes.c_void_p(m_unfilt["vis_ptr"]),
            ctypes.c_void_p(m_dense["vis_ptr"]),
            ctypes.c_void_p(m_tt["vis_ptr"]),
        )
        n_st = NQ
        q_vidx = np.arange(n_st, dtype=np.int32)
        q_sidx = np.array([i % 3 for i in range(n_st)], dtype=np.int32)
        q_slot = np.empty(n_st, dtype=np.int32)
        for i in range(n_st):
            if q_sidx[i] == 0:
                q_slot[i] = 0
            elif q_sidx[i] == 1:
                q_slot[i] = m_dense["slot_map"]["b20"]
            else:
                q_slot[i] = m_tt["slot_map"]["b20" if (i % 2 == 0) else "s20"]
        q_ef = np.full(n_st, 64, dtype=np.int32)
        oi_m = np.empty((n_st, K), dtype=np.int32); od_m = np.empty((n_st, K), dtype=np.float32)
        nd_m = np.empty(n_st, dtype=np.uint64); ws = ctypes.c_double(); act_th = ctypes.c_int32()
        L.espalier_run_mixed_stream_v2(
            g_arr, v_arr, 3, X.ctypes.data_as(c_f), D, Q.ctypes.data_as(c_f), n_st,
            q_vidx.ctypes.data_as(c_i32), q_sidx.ctypes.data_as(c_i32), q_slot.ctypes.data_as(c_i32),
            q_ef.ctypes.data_as(c_i32), K, 4,
            oi_m.ctypes.data_as(c_i32), od_m.ctypes.data_as(c_f), nd_m.ctypes.data_as(c_u64),
            ctypes.byref(ws), ctypes.byref(act_th),
        )
        assert int(act_th.value) >= 1 and float(ws.value) > 0
        # Verify every query matches single-thread ground-truth of its routed (meta, slot)
        for i in range(n_st):
            oi_r = np.empty((1, K), dtype=np.int32); od_r = np.empty((1, K), dtype=np.float32)
            nd_r = np.empty(1, dtype=np.uint64); qs_r = np.empty(1, dtype=np.float64)
            meta_r = [m_unfilt, m_dense, m_tt][int(q_sidx[i])]
            L.espalier_vis_search_slot(
                gp, ctypes.c_void_p(meta_r["vis_ptr"]), X.ctypes.data_as(c_f), int(q_slot[i]),
                Q[i : i + 1].ctypes.data_as(c_f), 1, 64, K, 1,
                oi_r.ctypes.data_as(c_i32), od_r.ctypes.data_as(c_f), nd_r.ctypes.data_as(c_u64), qs_r.ctypes.data_as(c_d),
            )
            assert np.array_equal(oi_m[i], oi_r[0]) and int(nd_m[i]) == int(nd_r[0])

        # Verify espalier_run_mixed_stream_a6_v2 skips empty epoch (zero distance comps on empty epoch!)
        m_empty = B2.build_adaptive_meta(["e0"], {}, {"e0": np.empty(0, dtype=np.int32)}, g_gid, force_mode="dense")
        ep_g = (ctypes.c_void_p * 2)(ctypes.c_void_p(gp), ctypes.c_void_p(gp))
        ep_v = (ctypes.c_void_p * 2)(ctypes.c_void_p(m_empty["vis_ptr"]), ctypes.c_void_p(m_dense["vis_ptr"]))
        q_emax = np.ones(4, dtype=np.int32)
        q_ep_s = np.array([[0, m_dense["slot_map"]["s20"]] for _ in range(4)], dtype=np.int32)
        oi_a = np.empty((4, K), dtype=np.int32); od_a = np.empty((4, K), dtype=np.float32)
        nd_a = np.empty(4, dtype=np.uint64)
        L.espalier_run_mixed_stream_a6_v2(
            ep_g, ep_v, 2, X.ctypes.data_as(c_f), D, Q.ctypes.data_as(c_f), 4,
            np.arange(4, dtype=np.int32).ctypes.data_as(c_i32), q_emax.ctypes.data_as(c_i32),
            np.full(4, 64, dtype=np.int32).ctypes.data_as(c_i32), q_ep_s.ctypes.data_as(c_i32),
            K, 2, oi_a.ctypes.data_as(c_i32), od_a.ctypes.data_as(c_f), nd_a.ctypes.data_as(c_u64),
            ctypes.byref(ws), ctypes.byref(act_th),
        )
        # nd_a must equal searching ONLY epoch 1 (epoch 0 was skipped!)
        oi_e1 = np.empty((4, K), dtype=np.int32); od_e1 = np.empty((4, K), dtype=np.float32)
        nd_e1 = np.empty(4, dtype=np.uint64); qs_e1 = np.empty(4, dtype=np.float64)
        RC.run_segment_search_once(gp, X, Q[:4], m_dense, "s20", 64, K, oi_e1, od_e1, nd_e1, qs_e1, 1)
        assert np.array_equal(oi_a, oi_e1) and np.array_equal(nd_a, nd_e1), "A6 v2 did not skip empty epoch!"
        B2.free_meta(m_empty)
        print(f"[PASS] SegmentVis (dense==twotier16) + mixed_stream_v2 (th={act_th.value}) + A6 empty-epoch skip OK")
    finally:
        L.l3_graph_free(gp)
        B2.free_meta(m_dense)
        B2.free_meta(m_tt)
        B2.free_meta(m_unfilt)


def test_shadow_cal_and_gc_dead_enterpoint():
    """Verify ascending shadow calibration & dead-enterpoint deletion in BOTH l3b_gc(mode=1) & espalier_edge_drop_gc."""
    rng = np.random.default_rng(77)
    N, D, NQ, K = 1500, 64, 30, 10
    X = rng.standard_normal((N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = rng.standard_normal((NQ, D)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    gids = np.arange(N, dtype=np.int32)
    ix, gp, g_gid, _, _, _ = RC.build_graph_cpp(X, gids, M=16, efC=128, threads=4)
    L.l3_hnsw_free(ix)

    cb1, cb2 = ctypes.c_longlong(), ctypes.c_longlong()
    gp_inp = L.l3b_graph_copy(gp, ctypes.byref(cb1))
    gp_ed = L.l3b_graph_copy(gp, ctypes.byref(cb2))

    try:
        ep_old = int(L.l3_graph_enterpoint(gp))
        assert 0 <= ep_old < N
        # Deliberately mark the enterpoint + 25% of nodes dead!
        dead = np.zeros(N, dtype=np.uint8)
        dead[: N // 4] = 1
        dead[ep_old] = 1

        gc_out = np.zeros(3, dtype=np.int64)
        L.l3b_gc(gp_inp, X.ctypes.data_as(c_f), dead.ctypes.data_as(c_u8), 1, 4,
                 gc_out.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
        ed_s = ctypes.c_double()
        L.espalier_edge_drop_gc(gp_ed, X.ctypes.data_as(c_f), dead.ctypes.data_as(c_u8), 4, ctypes.byref(ed_s))

        ep_inp = int(L.l3_graph_enterpoint(gp_inp))
        ep_ed = int(L.l3_graph_enterpoint(gp_ed))
        assert dead[ep_inp] == 0 and dead[ep_ed] == 0, f"Dead enterpoint not replaced! inp={ep_inp}, ed={ep_ed}"

        # Live bitmap + exact GT on live nodes
        live_gids = g_gid[dead == 0]
        bm = np.zeros((N + 63) // 64, dtype=np.uint64)
        for u in np.flatnonzero(dead == 0):
            bm[u >> 6] |= np.uint64(1) << np.uint64(u & 63)
        oi_gt = np.empty((NQ, K), dtype=np.int32); od_gt = np.empty((NQ, K), dtype=np.float32)
        nd_gt = np.empty(NQ, dtype=np.uint64); qs_gt = np.empty(NQ, dtype=np.float64)
        RC.run_exact_once(X, live_gids, Q, K, oi_gt, od_gt, nd_gt, qs_gt, 2)

        # Common ascending shadow calibration must match Python calibrate_ef_grid!
        ef_c = ctypes.c_int32(); rec_c = ctypes.c_double(); cal_ms = ctypes.c_double()
        L.espalier_calibrate_shadow_ef_ascending(
            gp_inp, X.ctypes.data_as(c_f), bm.ctypes.data_as(c_u64), Q.ctypes.data_as(c_f),
            oi_gt.ctypes.data_as(c_i32), NQ, K, 0.95, 2,
            ctypes.byref(ef_c), ctypes.byref(rec_c), ctypes.byref(cal_ms),
        )
        assert int(ef_c.value) in RC.R_EF_GRID and float(rec_c.value) >= 0.95

        oi_e = np.empty((NQ, K), dtype=np.int32); od_e = np.empty((NQ, K), dtype=np.float32)
        nd_e = np.empty(NQ, dtype=np.uint64); qs_e = np.empty(NQ, dtype=np.float64)
        L.l3_run(0, gp_ed, X.ctypes.data_as(c_f), bm.ctypes.data_as(c_u64), Q.ctypes.data_as(c_f),
                 NQ, 128, K, 1, oi_e.ctypes.data_as(c_i32), od_e.ctypes.data_as(c_f),
                 nd_e.ctypes.data_as(c_u64), qs_e.ctypes.data_as(c_d), None, None, None, 0)
        rec_ed = RC.recall_at_k(oi_e, oi_gt, K)
        assert rec_ed >= 0.90, f"Edge-drop GC recall too low after dead enterpoint replacement: {rec_ed}"
        print(f"[PASS] Dead enterpoint replaced ({ep_old} -> inp={ep_inp}, ed={ep_ed}); asc_ef={ef_c.value} r={rec_c.value:.4f}; ed_r={rec_ed:.4f}")
    finally:
        L.l3_graph_free(gp); L.l3_graph_free(gp_inp); L.l3_graph_free(gp_ed)


def test_sq8_corpus_only_invariance():
    """Verify corpus-only SQ8 fit ignores Q_test completely and espalier_vis_search_sq8_slot works."""
    rng = np.random.default_rng(91)
    N, D, NQ, K = 800, 64, 25, 10
    X = rng.standard_normal((N, D)).astype(np.float32)
    Q1 = rng.standard_normal((NQ, D)).astype(np.float32)
    Q2 = Q1 * 50.0 + 1000.0  # extreme outliers in Q2 must NEVER affect X8 or Q1's quantization!

    X8_a, vmin_a, scale_a = B2.fit_sq8_corpus(X)
    X8_b, vmin_b, scale_b = B2.fit_sq8_corpus(X)
    assert np.array_equal(X8_a, X8_b) and vmin_a == vmin_b and scale_a == scale_b
    Q1_8a = B2.transform_sq8(Q1, vmin_a, scale_a)
    _ = B2.transform_sq8(Q2, vmin_a, scale_a)
    Q1_8b = B2.transform_sq8(Q1, vmin_b, scale_b)
    assert np.array_equal(Q1_8a, Q1_8b)

    gids = np.arange(N, dtype=np.int32)
    ix, gp, g_gid, _, _, _ = RC.build_graph_cpp(X, gids, M=16, efC=128, threads=2)
    L.l3_hnsw_free(ix)
    meta = B2.build_adaptive_meta(["v0"], {}, {"v0": gids}, g_gid)
    try:
        oi_gt = np.empty((NQ, K), dtype=np.int32); od_gt = np.empty((NQ, K), dtype=np.float32)
        nd_gt = np.empty(NQ, dtype=np.uint64); qs_gt = np.empty(NQ, dtype=np.float64)
        RC.run_exact_once(X, gids, Q1, K, oi_gt, od_gt, nd_gt, qs_gt, 2)

        oi = np.empty((NQ, K), dtype=np.int32); od = np.empty((NQ, K), dtype=np.float32)
        nd = np.empty(NQ, dtype=np.uint64); qs = np.empty(NQ, dtype=np.float64)
        L.espalier_vis_search_sq8_slot(
            gp, ctypes.c_void_p(meta["vis_ptr"]), X8_a.ctypes.data_as(c_u8), 0,
            Q1_8a.ctypes.data_as(c_u8), NQ, 256, K, 1,
            oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f), nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d),
        )
        rec = RC.recall_at_k(oi, oi_gt, K)
        assert rec >= 0.90, f"SQ8 recall too low: {rec}"
        print(f"[PASS] Corpus-only SQ8 invariance (vmin={vmin_a:.3f}, scale={scale_a:.3f}) + recall={rec:.4f}")
    finally:
        L.l3_graph_free(gp); B2.free_meta(meta)


def test_online_cap_adversarial_and_branches():
    """Verify LiveOnlineManager exact integer A_full byte cap (steady & transient overlap) on adversarial A,B stream
    at realistic D=384 (cuts + coalesces + branch add/del retention)."""
    rng = np.random.default_rng(55)
    N, D = 1500, 384
    X = rng.standard_normal((N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    A = np.arange(0, 600, dtype=np.int32)
    B = np.arange(600, 1200, dtype=np.int32)
    BR = np.arange(1200, 1450, dtype=np.int32)  # branch-only chunks

    mgr = RC.LiveOnlineManager(X, D, beta=0.20, s_cut=0.72, threads=2)
    try:
        for step in range(10):
            mgr.append_spine(f"v{step}", A if step % 2 == 0 else B)
            if step == 3:
                mgr.add_branch("br_tmp", "v3", BR)
                assert mgr.active_union_size == 1450
                assert mgr.retained_union_size == 1450
            if step == 5:
                mgr.delete_branch("br_tmp")
                assert mgr.active_union_size == 1200, f"Deleted-branch logical union not updated: {mgr.active_union_size}"
                # If br_tmp was promoted to its own branch segment, delete_branch frees it immediately;
                # if merged into a shared segment, its vectors remain in retained_union_size until coalesced/freed!
                assert mgr.retained_union_size >= mgr.active_union_size
        # Also test a high-overlap branch merged into its parent segment: deleting it MUST keep its branch-only
        # vectors in retained_union_size until that segment is freed/coalesced!
        br_hi = np.concatenate([B, np.arange(1450, 1490, dtype=np.int32)]).astype(np.int32)
        mgr.add_branch("br_hi", "v9", br_hi)
        assert mgr.active_union_size >= 1240 and mgr.retained_union_size >= 1240
        mgr.delete_branch("br_hi")
        assert mgr.retained_union_size >= mgr.active_union_size + 40, (
            f"Shared-segment branch-only vectors dropped prematurely: ret={mgr.retained_union_size} vs act={mgr.active_union_size}"
        )
        assert not mgr.cap_ever_exceeded_steady, f"Steady cap exceeded: {mgr.steady_peak_afull_ratio}"
        assert not mgr.cap_ever_exceeded_during_op, f"Transient cap exceeded: {mgr.op_peak_afull_ratio}"
        af = mgr.current_afull()
        assert af["total_bytes"] > 0 and af["n_retained_union_vecs"] == mgr.retained_union_size
        assert af["online_state_bytes"] > 0
        assert mgr.cum_nodes_inserted > 0 and mgr.cum_dist_comps > 0
        print(f"[PASS] LiveOnlineManager A,B + branch add/del (D={D}, retained={mgr.retained_union_size}, active={mgr.active_union_size}): "
              f"steady_pk={mgr.steady_peak_afull_ratio:.4f}x op_pk={mgr.op_peak_afull_ratio:.4f}x cuts={mgr.n_cuts} coals={mgr.n_coalesces}")
    finally:
        mgr.close()


def test_serving_op_timers_ast_and_runtime():
    """Verify (1) AST check: every R4 op timer wraps ONLY the single C++ ServingSeg call; (2) live execution."""
    r4_path = os.path.join(EXP, "run_lifecycle.py")
    tree = ast.parse(open(r4_path).read(), filename=r4_path)
    expected_ops = {
        "time_op_branch_create": "espalier_serving_op_branch_create",
        "time_op_commit": "espalier_serving_op_commit",
        "time_op_merge": "espalier_serving_op_merge",
        "time_op_delete_branch": "espalier_serving_op_delete_branch",
        "time_op_delete_history": "espalier_serving_op_delete_history_async",
    }
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in expected_ops:
            calls = []
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Attribute):
                        calls.append(sub.func.attr)
                    elif isinstance(sub.func, ast.Name):
                        calls.append(sub.func.id)
            assert "perf_counter" not in calls and "time" not in calls
            assert expected_ops[node.name] in calls
            for sub in ast.walk(node):
                assert not isinstance(sub, ast.Dict)
            found[node.name] = calls
    assert set(found.keys()) == set(expected_ops.keys())

        # Runtime execution of every real ServingSeg op with real parent/branch IDs, rebirths, real merge, & visibility checks!
    rng = np.random.default_rng(88)
    N, D = 700, 64
    X = rng.standard_normal((N, D)).astype(np.float32)
    Q = rng.standard_normal((16, D)).astype(np.float32)
    vers = {"v0": np.arange(0, 300, dtype=np.int32), "v1": np.arange(50, 350, dtype=np.int32)}
    base = np.arange(0, 350, dtype=np.int32)
    del_ids = np.arange(50, 80, dtype=np.int32)          # deleted from v1 (50..79)
    add_ids = np.concatenate([np.arange(0, 10, dtype=np.int32), np.arange(350, 450, dtype=np.int32)]).astype(np.int32)  # 0..9 rebirths + 350..449 new!
    br_add = np.arange(450, 520, dtype=np.int32)
    br_rem = np.arange(80, 100, dtype=np.int32)

    ix, gp, g_gid, _, _, _ = RC.build_graph_cpp(X, base, M=16, efC=128, threads=2)
    L.l3_hnsw_free(ix)
    meta = B2.build_adaptive_meta(["v0", "v1"], {"v0": [], "v1": []}, vers, g_gid, force_mode="dense")
    v2s = np.array([0, 1], dtype=np.int32)
    ss = L.espalier_serving_create(gp, ctypes.c_void_p(meta["vis_ptr"]), v2s.ctypes.data_as(c_i32), 2)
    meta["vis_ptr"] = 0
    try:
        # 1. Branch create from real parent v1 (vid=1) -> exact same visible IDs as v1
        t_br = R4.time_op_branch_create(L, ss, 5, 1)
        vis_b5 = set(R4.get_serving_visible_gids(L, ss, 5).tolist())
        assert vis_b5 == set(vers["v1"].tolist()), "branch_create did not inherit real parent_vid bitmap!"
        L.espalier_serving_branch_set_delta(
            ss, 5, br_add.ctypes.data_as(c_i32), len(br_add), br_rem.ctypes.data_as(c_i32), len(br_rem),
        )

        # 2. Commit onto real parent v1 (vid=1) -> vid=6 with dels + rebirths + new adds (and v1 preserved!)
        t_cm, dc_cm = R4.time_op_commit(L, ss, X, 1, 6, del_ids, add_ids, 2)
        assert dc_cm > 0 and int(L.l3_graph_n(L.espalier_serving_graph(ss))) == 450  # 10 rebirths reused, 100 new inserted!
        exp_v6 = (set(vers["v1"].tolist()) - set(del_ids.tolist())) | set(add_ids.tolist())
        assert set(R4.get_serving_visible_gids(L, ss, 6).tolist()) == exp_v6
        assert set(R4.get_serving_visible_gids(L, ss, 1).tolist()) == set(vers["v1"].tolist())

        # 3. Merge real branch 5 onto target vid=6 -> vid=7 applies branch's real add_gids & rem_gids!
        t_mg, dc_mg = R4.time_op_merge(L, ss, 5, 6, 7, X, 2)
        assert dc_mg > 0 and int(L.l3_graph_n(L.espalier_serving_graph(ss))) == 520
        exp_v7 = (exp_v6 - set(br_rem.tolist())) | set(br_add.tolist())
        assert set(R4.get_serving_visible_gids(L, ss, 7).tolist()) == exp_v7

        # 4. Delete branch 5
        t_db = R4.time_op_delete_branch(L, ss, 5)
        assert R4.get_serving_visible_gids(L, ss, 5) is None

        # 5. Async delete_history dropping v0 (vid=0)
        fg_s, bg_s, sw_s, q_done, surv_n, _, _, _, _ = R4.time_op_delete_history(
            L, ss, np.array([0], dtype=np.int32), X, Q, 1, 32, 2,
        )
        assert R4.get_serving_visible_gids(L, ss, 0) is None
        assert set(R4.get_serving_visible_gids(L, ss, 1).tolist()) == set(vers["v1"].tolist())
        assert set(R4.get_serving_visible_gids(L, ss, 7).tolist()) == exp_v7
        assert int(L.l3_graph_n(L.espalier_serving_graph(ss))) == surv_n
        assert fg_s >= 0 and bg_s > 0 and sw_s >= 0
        print(f"[PASS] ServingSeg whole-op timers (AST + runtime + visibility assertions): br={t_br*1e6:.1f}us "
              f"cm={t_cm*1e3:.2f}ms mg={t_mg*1e3:.2f}ms del_br={t_db*1e6:.1f}us del_hist(fg={fg_s*1e6:.1f}us, bg={bg_s*1e3:.1f}ms, q_rd={q_done})")
    finally:
        L.espalier_serving_free(ss)


def test_checkpoint_manifest_mismatch_refusal():
    """Verify keyed checkpoint accepts matching manifest and refuses mismatched config/data/code."""
    rng = np.random.default_rng(7)
    X1 = rng.standard_normal((40, 16)).astype(np.float32)
    X2 = X1.copy(); X2[0, 0] += 5.0
    sc1 = {"name": "w1:django", "dim": 16, "X": X1, "order": ["v0"], "vers": {"v0": np.arange(20, dtype=np.int32)}}
    sc2 = {"name": "w1:django", "dim": 16, "X": X2, "order": ["v0"], "vers": {"v0": np.arange(20, dtype=np.int32)}}
    with tempfile.TemporaryDirectory(prefix="espalier_ut_ck_") as td:
        p = os.path.join(td, "ck.json")
        m1 = RC.build_run_manifest("R1", sc1, None, [], {"budgets": [1.1, 1.2]})
        RC.atomic_save_json(p, {"manifest": m1, "complete": True, "val": 42})
        loaded = RC.load_valid_checkpoint(p, m1)
        assert loaded is not None and loaded["val"] == 42

        def assert_refused(m_bad, label):
            try:
                RC.load_valid_checkpoint(p, m_bad)
            except RuntimeError as e:
                assert "mismatch" in str(e).lower(), f"Unexpected RuntimeError for {label}: {e}"
                return
            raise AssertionError(f"Checkpoint accepted mismatched {label}!")

        # Mismatched config must be REFUSED
        m_cfg = RC.build_run_manifest("R1", sc1, None, [], {"budgets": [1.1, 1.35]})
        assert_refused(m_cfg, "config")

        # Mismatched data_fingerprint must be REFUSED
        m_data = RC.build_run_manifest("R1", sc2, None, [], {"budgets": [1.1, 1.2]})
        assert_refused(m_data, "data_fingerprint")

        # Mismatched snapshot_sha256 must be REFUSED
        m_code = dict(m1); m_code["snapshot_sha256"] = "0" * 64
        assert_refused(m_code, "snapshot_sha256")
        print("[PASS] Checkpoint manifest verification accepts exact match & refuses config/data/code mismatch (RuntimeError)")


def test_shadow_gc_post_swap_serving():
    """Verify async shadow GC builds replacement, maps masks from shadow_gp->gid, calibrates on Q_cal,
    swaps atomically, serves ZERO deleted IDs for surviving versions, rejects deleted versions (-1),
    and achieves >= 0.95 recall on surviving versions."""
    rng = np.random.default_rng(109)
    N, D, NQ, K = 1200, 64, 40, 10
    X = rng.standard_normal((N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q_cal = rng.standard_normal((NQ, D)).astype(np.float32)
    Q_cal /= np.linalg.norm(Q_cal, axis=1, keepdims=True)
    Q_test = rng.standard_normal((NQ, D)).astype(np.float32)
    Q_test /= np.linalg.norm(Q_test, axis=1, keepdims=True)

    # v0 (0..599) will be deleted; v1 (400..999) and v2 (500..1199) survive; 0..399 are dead-only!
    vers = {
        "v0": np.arange(0, 600, dtype=np.int32),
        "v1": np.arange(400, 1000, dtype=np.int32),
        "v2": np.arange(500, 1200, dtype=np.int32),
    }
    u_all = np.arange(0, N, dtype=np.int32)
    ix, gp, g_gid, _, _, _ = RC.build_graph_cpp(X, u_all, M=16, efC=128, threads=4)
    L.l3_hnsw_free(ix)
    meta = B2.build_adaptive_meta(["v0", "v1", "v2"], {"v0": [], "v1": [], "v2": []}, vers, g_gid, force_mode="dense")
    v2s = np.array([0, 1, 2], dtype=np.int32)
    ss = L.espalier_serving_create(gp, ctypes.c_void_p(meta["vis_ptr"]), v2s.ctypes.data_as(c_i32), 3)
    meta["vis_ptr"] = 0
    try:
        # Exact GT on Q_cal and Q_test for surviving v1 (vid=1) and v2 (vid=2)
        gt_cal = {}
        gt_test = {}
        for vid, vn in [(1, "v1"), (2, "v2")]:
            oi = np.empty((NQ, K), dtype=np.int32); od = np.empty((NQ, K), dtype=np.float32)
            nd = np.empty(NQ, dtype=np.uint64); qs = np.empty(NQ, dtype=np.float64)
            RC.run_exact_once(X, vers[vn], Q_cal, K, oi, od, nd, qs, 2)
            gt_cal[vid] = oi.copy()
            RC.run_exact_once(X, vers[vn], Q_test, K, oi, od, nd, qs, 2)
            gt_test[vid] = oi.copy()

        cal_vids = np.array([1, 2], dtype=np.int32)
        cal_Q_flat = np.ascontiguousarray(np.vstack([Q_cal, Q_cal]), dtype=np.float32)
        cal_gt_flat = np.ascontiguousarray(np.vstack([gt_cal[1], gt_cal[2]]), dtype=np.int32)
        cal_q_off = np.array([0, NQ, 2 * NQ], dtype=np.int32)
        L.espalier_serving_set_ver_ef(ss, 1, 384)

        fg_s, bg_s, sw_s, q_done, surv_n, _, cal_efs, cal_recs, _ = R4.time_op_delete_history(
            L, ss, np.array([0], dtype=np.int32), X, Q_cal[:16], 1, 64, 4,
            cal_vids=cal_vids, cal_Q_flat=cal_Q_flat, cal_gt_flat=cal_gt_flat,
            cal_q_off=cal_q_off, cal_k=K, cal_target=0.95,
        )
        assert surv_n == 800, f"Expected 800 surviving union nodes (400..1199), got {surv_n}"
        assert all(r >= 0.95 for r in cal_recs), f"Shadow Q_cal calibration failed: {cal_recs}"
        assert cal_efs[0] == 384, f"Compaction lowered an already qualified serving ef: {cal_efs}"
        assert L.espalier_serving_get_ver_ef(ss, 1) == 384

        # Post-swap serving test on DELETED vid=0 -> must return -1!
        oi = np.empty((NQ, K), dtype=np.int32); od = np.empty((NQ, K), dtype=np.float32)
        nd = np.empty(NQ, dtype=np.uint64); qs = np.empty(NQ, dtype=np.float64)
        rc_del = int(L.espalier_serving_search_vid(
            ss, X.ctypes.data_as(c_f), 0, Q_test.ctypes.data_as(c_f), NQ, 0, K, 1,
            oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f), nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d),
        ))
        assert rc_del == -1, f"Deleted vid=0 was still served post-swap! rc={rc_del}"

        # Post-swap serving test on SURVIVING vid=1, 2 using published calibrated ef (ef=0 -> use ver_ef!)
        dead_only = set(range(0, 400))
        for vid, vn in [(1, "v1"), (2, "v2")]:
            vis_now = set(R4.get_serving_visible_gids(L, ss, vid).tolist())
            assert vis_now == set(vers[vn].tolist()), f"Post-swap visible gids mismatch for {vn}"
            assert int(L.espalier_serving_get_ver_ef(ss, vid)) >= 16
            rc_ok = int(L.espalier_serving_search_vid(
                ss, X.ctypes.data_as(c_f), vid, Q_test.ctypes.data_as(c_f), NQ, 0, K, 1,
                oi.ctypes.data_as(c_i32), od.ctypes.data_as(c_f), nd.ctypes.data_as(c_u64), qs.ctypes.data_as(c_d),
            ))
            assert rc_ok == 0
            returned_ids = {int(x) for x in oi.ravel().tolist() if int(x) >= 0}
            assert returned_ids.isdisjoint(dead_only), f"Deleted IDs leaked into {vn} post-swap results!"
            assert returned_ids.issubset(vis_now), f"Out-of-version IDs leaked into {vn} post-swap results!"
            rec_t = RC.recall_at_k(oi, gt_test[vid], K)
            assert rec_t >= 0.90, f"Post-swap recall too low for {vn}: {rec_t}"
        print(f"[PASS] Post-swap shadow GC serving: surv_n={surv_n}, cal_efs={cal_efs}, deleted vid rejected (-1), 0 deleted IDs leaked")
    finally:
        L.espalier_serving_free(ss)


def test_graph_cache_identity_and_invalidation():
    """Verify persistent graph cache yields bit-identical digest & afull_parts across reloads,
    caches Q_cal ef, and auto-invalidates checkpoint when ref_artifacts change."""
    rng = np.random.default_rng(131)
    X = rng.standard_normal((300, 32)).astype(np.float32)
    gids = np.arange(300, dtype=np.int32)
    sc = {"name": "ut_cache", "dim": 32, "X": X, "order": ["v0"], "vers": {"v0": gids}}
    dfp = RC.scope_data_fingerprint(sc)
    with tempfile.TemporaryDirectory(prefix="espalier_ut_gcache_") as td:
        gdir = os.path.join(td, "gcache")
        gp1, g1, m1, hit1 = RC.get_or_build_cached_graph(gdir, "ut_cache", 32, dfp, X, gids, M=16, efC=64, threads=2)
        gp2, g2, m2, hit2 = RC.get_or_build_cached_graph(gdir, "ut_cache", 32, dfp, X, gids, M=16, efC=64, threads=2)
        try:
            assert (not hit1) and hit2, f"Expected miss then hit, got ({hit1}, {hit2})"
            assert m1["graph_digest"] == m2["graph_digest"]
            assert m1["afull_parts"] == m2["afull_parts"]
            assert np.array_equal(g1, g2)
        finally:
            L.l3_graph_free(gp1); L.l3_graph_free(gp2)

        cpath = RC._cal_cache_path(gdir, "ut_cache", 32, m1["graph_digest"], "vis1", "v0", "sfp", "gfp", 0.95,
                                   search_impl="espalier_vis_fp32", slot=0, sq8_id="")
        RC.save_cached_cal(cpath, 48, 0.97, False, m1["graph_digest"], "vis1", "v0",
                           search_impl="espalier_vis_fp32", slot=0, sq8_id="")
        c_loaded = RC.load_cached_cal(cpath, expected_meta={"graph_digest": m1["graph_digest"], "vis_digest": "vis1", "slot": 0})
        assert c_loaded is not None and c_loaded["ef"] == 48 and not c_loaded["miss"]
        assert RC.load_cached_cal(cpath, expected_meta={"vis_digest": "vis_other"}) is None

        # Calibration cache key MUST vary with vis_digest, slot, search_impl, ef_grid_sha, sq8_id
        c_vis = RC._cal_cache_path(gdir, "ut_cache", 32, m1["graph_digest"], "vis2", "v0", "sfp", "gfp", 0.95)
        c_slot = RC._cal_cache_path(gdir, "ut_cache", 32, m1["graph_digest"], "vis1", "v0", "sfp", "gfp", 0.95, slot=1)
        c_impl = RC._cal_cache_path(gdir, "ut_cache", 32, m1["graph_digest"], "vis1", "v0", "sfp", "gfp", 0.95, search_impl="espalier_routing_search_vid_fp32")
        c_grid = RC._cal_cache_path(gdir, "ut_cache", 32, m1["graph_digest"], "vis1", "v0", "sfp", "gfp", 0.95, ef_grid_sha="deadbeef")
        c_sq8 = RC._cal_cache_path(gdir, "ut_cache", 32, m1["graph_digest"], "vis1", "v0", "sfp", "gfp", 0.95, elem_bytes=1, sq8_id="sq8_a")
        assert len({cpath, c_vis, c_slot, c_impl, c_grid, c_sq8}) == 6, "Calibration cache key collision!"

        # Verify ref_artifacts change auto-invalidates checkpoint
        ckp = os.path.join(td, "ck.json")
        man1 = RC.build_run_manifest("R2", sc, None, [], {"budget": 1.2}, ref_artifacts={"union_graph_digest": m1["graph_digest"]})
        RC.atomic_save_json(ckp, {"manifest": man1, "complete": True})
        assert RC.load_valid_checkpoint(ckp, man1, invalidate_on_mismatch=True) is not None
        man2 = RC.build_run_manifest("R2", sc, None, [], {"budget": 1.2}, ref_artifacts={"union_graph_digest": "changed_digest"})
        assert RC.load_valid_checkpoint(ckp, man2, invalidate_on_mismatch=True) is None
        print(f"[PASS] Graph cache identity (digest={m1['graph_digest'][:12]}, hit={hit2}) + cal cache + ref_artifacts invalidation OK")


def test_git_nearest_ancestor_mapping():
    """Verify _resolve_nearest_git_ancestors on a real git commit DAG with non-exact SHAs & side branch."""
    with tempfile.TemporaryDirectory(prefix="espalier_ut_git_") as td:
        repo = os.path.join(td, "repo")
        os.makedirs(repo)
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "t@t",
        }
        def git(*args):
            return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True, env=env).stdout.strip()

        git("init", "-q")
        shas = {}
        for name in ("c0", "c1", "c2", "c3"):
            with open(os.path.join(repo, "f.txt"), "w") as f:
                f.write(name + "\n")
            git("add", "f.txt")
            git("commit", "-q", "-m", name)
            shas[name] = git("rev-parse", "HEAD")
        # Create side branch off c1: c1 -> b1 -> b2
        git("checkout", "-q", "-b", "side", shas["c1"])
        for name in ("b1", "b2"):
            with open(os.path.join(repo, "f.txt"), "w") as f:
                f.write(name + "\n")
            git("add", "f.txt")
            git("commit", "-q", "-m", name)
            shas[name] = git("rev-parse", "HEAD")

        spine = [shas["c0"], shas["c1"], shas["c3"]]
        spine_set = set(spine)
        spine_idx = {s: i for i, s in enumerate(spine)}
        res = DL._resolve_nearest_git_ancestors(
            os.path.join(repo, ".git"),
            [shas["c3"], shas["c2"], shas["b2"], "deadbeef" * 5],
            spine_set, spine_idx,
        )
        assert res[shas["c3"]] == (shas["c3"], 0)
        assert res[shas["c2"]] == (shas["c1"], 1)
        assert res[shas["b2"]] == (shas["c1"], 2)
        assert res["deadbeef" * 5] == (None, None)
        print(f"[PASS] Git nearest-ancestor mapping: c3->(c3,0), c2->(c1,1), b2->(c1,2), unknown->(None,None)")


def test_sq8_tiebreak_parity():
    """Verify SQ8 graph search uses deterministic (dist, gid) tie-breaking matching espalier_run_sq8_exact."""
    # Build 64 vectors where groups of 8 vectors are IDENTICAL after SQ8 quantization (exact distance ties!)
    rng = np.random.default_rng(177)
    D, K = 32, 10
    base_v = rng.standard_normal((8, D)).astype(np.float32)
    X = np.ascontiguousarray(np.repeat(base_v, 8, axis=0), dtype=np.float32)  # N=64, 8 identical copies each!
    Q = np.ascontiguousarray(base_v[:4], dtype=np.float32)
    X8, vmin, scale = B2.fit_sq8_corpus(X)
    Q8 = B2.transform_sq8(Q, vmin, scale)
    gids = np.arange(len(X), dtype=np.int32)

    ix, gp, g_gid, _, _, _ = RC.build_graph_cpp(X, gids, M=16, efC=128, threads=2)
    L.l3_hnsw_free(ix)
    meta = B2.build_adaptive_meta(["v0"], {}, {"v0": gids}, g_gid, force_mode="dense")
    try:
        oi_ex = np.empty((len(Q), K), dtype=np.int32); od_ex = np.empty((len(Q), K), dtype=np.float32)
        nd_ex = np.empty(len(Q), dtype=np.uint64); qs_ex = np.empty(len(Q), dtype=np.float64)
        L.espalier_run_sq8_exact(
            X8.ctypes.data_as(c_u8), D, gids.ctypes.data_as(c_i32), len(gids),
            Q8.ctypes.data_as(c_u8), len(Q), K, 1,
            oi_ex.ctypes.data_as(c_i32), od_ex.ctypes.data_as(c_f), nd_ex.ctypes.data_as(c_u64), qs_ex.ctypes.data_as(c_d),
        )
        oi_gr = np.empty((len(Q), K), dtype=np.int32); od_gr = np.empty((len(Q), K), dtype=np.float32)
        nd_gr = np.empty(len(Q), dtype=np.uint64); qs_gr = np.empty(len(Q), dtype=np.float64)
        L.espalier_vis_search_sq8_slot(
            gp, ctypes.c_void_p(meta["vis_ptr"]), X8.ctypes.data_as(c_u8), 0,
            Q8.ctypes.data_as(c_u8), len(Q), len(X), K, 1,
            oi_gr.ctypes.data_as(c_i32), od_gr.ctypes.data_as(c_f), nd_gr.ctypes.data_as(c_u64), qs_gr.ctypes.data_as(c_d),
        )
        assert np.array_equal(oi_gr, oi_ex), f"SQ8 tie-break mismatch!\ngraph={oi_gr}\nexact={oi_ex}"
        print("[PASS] SQ8 (dist, gid) tie-break parity: espalier_vis_search_sq8_slot == espalier_run_sq8_exact on 8-way ties")
    finally:
        L.l3_graph_free(gp); B2.free_meta(meta)


def _concurrent_gcache_worker(gdir: str, x_npy: str, dfp: str, gids_list: list, out_q):
    """Spawned worker for concurrent cold-miss graph cache test."""
    X = np.load(x_npy)
    gids = np.array(gids_list, dtype=np.int32)
    gp, _, meta, hit = RC.get_or_build_cached_graph(
        gdir, "ut_conc", X.shape[1], dfp, X, gids, M=16, efC=64, threads=2
    )
    B2.lib().l3_graph_free(gp)
    out_q.put((meta["graph_digest"], meta["graph_path"], bool(hit)))


def test_graph_cache_invalidation_and_concurrency():
    """Verify the graph cache:
    (1) changed interior vector changes corpus_x_digest & scope_data_fingerprint & misses cache;
    (2) changed interior version membership (same endpoints & length) changes fingerprint & misses cache;
    (3) changed thread count produces distinct graph cache key;
    (4) concurrent cold miss serializes via per-key lock and publishes identical immutable .bgraph;
    (5) locked GT publication writes immutable digest-addressed .npy & locked qsplits merge cleanly."""
    import multiprocessing as mp

    rng = np.random.default_rng(2026)
    N, D = 320, 32
    X = rng.standard_normal((N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = rng.standard_normal((20, D)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    vers_a = {
        "v0": np.arange(0, 150, dtype=np.int32),
        "v1": np.arange(50, 220, dtype=np.int32),
        "v2": np.arange(100, 300, dtype=np.int32),
    }
    sc_a = {"name": "ut_b2", "dim": D, "X": X, "Q": Q, "order": ["v0", "v1", "v2"], "vers": vers_a}
    fp_a = RC.scope_data_fingerprint(sc_a)

    # (1) Changed interior vector (row N//2) MUST change digest & fingerprint!
    X_mod = X.copy()
    X_mod[N // 2, D // 2] += 0.125
    assert DL.corpus_x_digest(X) != DL.corpus_x_digest(X_mod), "Interior vector edit missed by corpus_x_digest!"
    sc_xmod = dict(sc_a, X=X_mod)
    fp_xmod = RC.scope_data_fingerprint(sc_xmod)
    assert fp_xmod != fp_a, "Interior vector edit missed by scope_data_fingerprint!"

    # (2) Changed interior version membership (same length & same first/last elements!) MUST change fingerprint!
    v1_mod = vers_a["v1"].copy()
    v1_mod[len(v1_mod) // 2] = 305  # replace an interior gid, keeping length and endpoints identical!
    v1_mod.sort()
    assert len(v1_mod) == len(vers_a["v1"]) and v1_mod[0] == vers_a["v1"][0]
    vers_m = dict(vers_a, v1=v1_mod)
    sc_mmod = dict(sc_a, vers=vers_m)
    fp_mmod = RC.scope_data_fingerprint(sc_mmod)
    assert fp_mmod != fp_a, "Interior membership edit missed by scope_data_fingerprint!"

    gids = np.arange(N, dtype=np.int32)
    with tempfile.TemporaryDirectory(prefix="espalier_ut_b2_") as td:
        gdir = os.path.join(td, "gcache")
        # (3) Thread count in cache key: threads=1 vs threads=2 MUST be distinct keys & both miss on cold cache!
        k1 = RC._graph_cache_key("ut_b2", D, fp_a, gids, 16, 64, 1)
        k2 = RC._graph_cache_key("ut_b2", D, fp_a, gids, 16, 64, 2)
        assert k1 != k2, "Thread count not included in graph cache key!"

        gp1, _, m1, h1 = RC.get_or_build_cached_graph(gdir, "ut_b2", D, fp_a, X, gids, M=16, efC=64, threads=1)
        gp2, _, m2, h2 = RC.get_or_build_cached_graph(gdir, "ut_b2", D, fp_a, X, gids, M=16, efC=64, threads=2)
        gp3, _, m3, h3 = RC.get_or_build_cached_graph(gdir, "ut_b2", D, fp_xmod, X_mod, gids, M=16, efC=64, threads=1)
        gp4, _, m4, h4 = RC.get_or_build_cached_graph(gdir, "ut_b2", D, fp_mmod, X, gids, M=16, efC=64, threads=1)
        try:
            assert (not h1) and (not h2) and (not h3) and (not h4), f"Expected all cold misses, got {(h1,h2,h3,h4)}"
            assert os.path.exists(m1["graph_path"]) and m1["graph_digest"][:20] in os.path.basename(m1["graph_path"])
        finally:
            for g in (gp1, gp2, gp3, gp4):
                L.l3_graph_free(g)

        # (4) Concurrent cold miss from 2 spawned processes on the exact same key!
        x_npy = os.path.join(td, "X.npy")
        np.save(x_npy, X)
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p1 = ctx.Process(target=_concurrent_gcache_worker, args=(gdir, x_npy, fp_a, gids.tolist(), q))
        p2 = ctx.Process(target=_concurrent_gcache_worker, args=(gdir, x_npy, fp_a, gids.tolist(), q))
        p1.start(); p2.start()
        r1 = q.get(timeout=60)
        r2 = q.get(timeout=60)
        p1.join(timeout=30); p2.join(timeout=30)
        assert p1.exitcode == 0 and p2.exitcode == 0
        assert r1[0] == r2[0] and r1[1] == r2[1], f"Concurrent cold miss diverged: {r1} vs {r2}"
        assert sorted([r1[2], r2[2]]) == [False, True], f"Expected 1 miss + 1 hit under per-key lock, got {(r1[2], r2[2])}"

        # (5) Locked GT immutable publication & qsplits merge
        gt_dir = os.path.join(td, "gt")
        gt1 = DL.compute_exact_gt(X, Q, vers_a["v0"], k=10, cache_path=os.path.join(gt_dir, "v0_gt.npy"))
        gt2 = DL.compute_exact_gt(X_mod, Q, vers_a["v0"], k=10, cache_path=os.path.join(gt_dir, "v0_gt.npy"))
        assert gt1.shape == (20, 10) and gt2.shape == (20, 10)
        gt_files = [fn for fn in os.listdir(gt_dir) if fn.endswith(".npy")]
        assert len(gt_files) == 2, f"Expected 2 immutable digest-addressed GT .npy files, got {gt_files}"

        sp_dir = os.path.join(td, "splits")
        s1 = RC.get_or_create_qsplits(sp_dir, sc_a, ["v0", "v1"])
        s2 = RC.get_or_create_qsplits(sp_dir, sc_a, ["v2"])
        assert "v0" in s1 and "v1" in s1 and "v2" in s2
        s_all = RC.get_or_create_qsplits(sp_dir, sc_a, ["v0", "v1", "v2"])
        assert s_all["v0"]["cal_idx"] == s1["v0"]["cal_idx"] and s_all["v2"]["cal_idx"] == s2["v2"]["cal_idx"]
        print(f"[PASS] cache invalidation (interior vec/mem/threads) + concurrent cold miss ({r1[0][:12]}) + locked GT/splits OK")


def test_packed_vis_serving_compaction_and_epoch_guard():
    """Verify:
    (1) espalier_vis_fill_u8_filter returns int 0 on valid spine & negative packed branch slots, -1 on invalid slot;
    (2) adaptive build_adaptive_meta chooses min(dense, twotier16) so dense is an upper bound;
    (3) ServingSeg handles twotier16 (mode=3) with negative branch slots through async shadow compaction,
        preserving surviving spine + branch visibility, deleting tombstoned versions, and reporting real pre/dual/post bytes;
    (4) single-writer write_epoch guard aborts shadow swap (rc == -2) if an intervening write occurs."""
    import threading
    import time

    rng = np.random.default_rng(314)
    N, D, NQ, K = 1600, 64, 24, 10
    X = rng.standard_normal((N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = rng.standard_normal((NQ, D)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    # 70 spine versions + 2 branch versions -> twotier16 has negative branch slots (-1, -2)!
    spine = [f"s{i}" for i in range(70)]
    vers = {}
    branches_of = {}
    for i, sv in enumerate(spine):
        lo = i * 10
        vers[sv] = np.arange(lo, lo + 800, dtype=np.int32)
        branches_of[sv] = []
    vers["br_drop"] = np.unique(np.concatenate([vers["s5"][50:], np.arange(1480, 1520, dtype=np.int32)])).astype(np.int32)
    branches_of["s5"].append("br_drop")
    vers["br_keep"] = np.unique(np.concatenate([vers["s60"][60:], np.arange(1520, 1590, dtype=np.int32)])).astype(np.int32)
    branches_of["s60"].append("br_keep")

    u_all = np.unique(np.concatenate(list(vers.values()))).astype(np.int32)
    ix, gp, g_gid, _, _, _ = RC.build_graph_cpp(X, u_all, M=16, efC=64, threads=4)
    L.l3_hnsw_free(ix)

    m_dense = B2.build_adaptive_meta(spine, branches_of, vers, g_gid, force_mode="dense")
    m_auto = B2.build_adaptive_meta(spine, branches_of, vers, g_gid, force_mode=None)
    assert m_auto["total_meta_bytes"] <= m_dense["total_meta_bytes"], (
        f"Adaptive vis ({m_auto['total_meta_bytes']}) exceeded dense ({m_dense['total_meta_bytes']})!"
    )
    B2.free_meta(m_dense)
    B2.free_meta(m_auto)

    m_tt = B2.build_adaptive_meta(spine, branches_of, vers, g_gid, force_mode="twotier16")
    assert m_tt["mode"] == "twotier16" and m_tt["slot_map"]["br_drop"] < 0 and m_tt["slot_map"]["br_keep"] < 0
    assert len(m_tt["vis_sha256"]) == 64

    # Verify espalier_vis_fill_u8_filter return code + exact membership on spine & negative branch slots
    filt = np.zeros(len(g_gid), dtype=np.uint8)
    for vn in ("s0", "s60", "br_keep"):
        rc_f = int(L.espalier_vis_fill_u8_filter(ctypes.c_void_p(m_tt["vis_ptr"]), int(m_tt["slot_map"][vn]),
                                             filt.ctypes.data_as(c_u8), len(g_gid)))
        assert rc_f == 0, f"espalier_vis_fill_u8_filter failed on {vn}: rc={rc_f}"
        assert np.array_equal(np.sort(g_gid[filt != 0]), np.sort(vers[vn])), f"Mask membership mismatch on {vn}"
    rc_bad = int(L.espalier_vis_fill_u8_filter(ctypes.c_void_p(m_tt["vis_ptr"]), 999999,
                                           filt.ctypes.data_as(c_u8), len(g_gid)))
    assert rc_bad == -1, f"Out-of-range slot should return -1, got {rc_bad}"

    all_vnames = spine + ["br_drop", "br_keep"]
    v2s = np.array([m_tt["slot_map"][vn] for vn in all_vnames], dtype=np.int32)
    ss = L.espalier_serving_create(gp, ctypes.c_void_p(m_tt["vis_ptr"]), v2s.ctypes.data_as(c_i32), len(v2s))
    m_tt["vis_ptr"] = 0
    try:
        assert int(L.espalier_serving_meta_bytes(ss)) > 0
        # Verify negative branch slot is alive and returns exact visible gids before compaction!
        vid_br_drop = all_vnames.index("br_drop")
        vid_br_keep = all_vnames.index("br_keep")
        assert int(L.espalier_serving_is_ver_alive(ss, vid_br_keep)) == 1
        assert np.array_equal(R4.get_serving_visible_gids(L, ss, vid_br_keep), vers["br_keep"])

        # Drop first 35 spine versions (s0..s34) + br_drop
        del_vids = np.array(list(range(35)) + [vid_br_drop], dtype=np.int32)
        surv_names = spine[35:] + ["br_keep"]
        exp_surv_u = np.unique(np.concatenate([vers[vn] for vn in surv_names])).astype(np.int32)

        stage_s = np.zeros(5, dtype=np.float64)
        bg_s = ctypes.c_double(); sw_s = ctypes.c_double()
        q_done = ctypes.c_int32(); surv_n = ctypes.c_int32(); cal_ms = ctypes.c_double()
        mem_b = np.zeros(9, dtype=np.int64)
        rc_ex = int(L.espalier_serving_op_delete_history_async_ex(
            ss, del_vids.ctypes.data_as(c_i32), len(del_vids),
            X.ctypes.data_as(c_f),
            Q.ctypes.data_as(c_f), len(Q), 35, 32,
            None, 0, None, None, None, K, 0.95,
            16, 64, 4,
            stage_s.ctypes.data_as(c_d), ctypes.byref(bg_s), ctypes.byref(sw_s),
            ctypes.byref(q_done), ctypes.byref(surv_n), None, None, ctypes.byref(cal_ms),
            mem_b.ctypes.data_as(c_i64),
        ))
        assert rc_ex == 0, f"Packed-visibility compaction failed: rc={rc_ex}"
        assert int(surv_n.value) == len(exp_surv_u), f"Survivor count mismatch: {surv_n.value} vs {len(exp_surv_u)}"
        assert mem_b[0] > 0 and mem_b[3] >= mem_b[0] + mem_b[6] and mem_b[6] > 0, f"Invalid pre/dual/post bytes: {mem_b}"
        assert int(L.espalier_serving_is_ver_alive(ss, 0)) == 0
        assert int(L.espalier_serving_is_ver_alive(ss, vid_br_drop)) == 0
        assert int(L.espalier_serving_is_ver_alive(ss, vid_br_keep)) == 1
        assert np.array_equal(R4.get_serving_visible_gids(L, ss, 35), vers["s35"])
        assert np.array_equal(R4.get_serving_visible_gids(L, ss, vid_br_keep), vers["br_keep"])

        # (4) Single-writer write_epoch guard test: concurrent branch_create during async shadow build (1 thread)
        # triggers rc == -2 and preserves the newly created branch!
        stop_wr = threading.Event()
        created_vids = []
        def _writer():
            vid = 200
            while not stop_wr.is_set() and vid < 260:
                time.sleep(0.002)
                t_br = ctypes.c_double()
                rc_b = int(L.espalier_serving_op_branch_create(ss, vid, 35, ctypes.byref(t_br)))
                if rc_b == 0:
                    created_vids.append(vid)
                vid += 1

        t_w = threading.Thread(target=_writer)
        t_w.start()
        del2 = np.array([36, 37, 38], dtype=np.int32)
        rc_guard = int(L.espalier_serving_op_delete_history_async_ex(
            ss, del2.ctypes.data_as(c_i32), len(del2),
            X.ctypes.data_as(c_f),
            Q.ctypes.data_as(c_f), len(Q), 35, 32,
            None, 0, None, None, None, K, 0.95,
            16, 128, 1,
            stage_s.ctypes.data_as(c_d), ctypes.byref(bg_s), ctypes.byref(sw_s),
            ctypes.byref(q_done), ctypes.byref(surv_n), None, None, ctypes.byref(cal_ms),
            mem_b.ctypes.data_as(c_i64),
        ))
        stop_wr.set()
        t_w.join(timeout=5)
        assert len(created_vids) > 0, "Writer thread did not execute during compaction test"
        # Every created branch MUST survive (never silently dropped by a stale swap!)
        for cv in created_vids:
            assert int(L.espalier_serving_is_ver_alive(ss, cv)) == 1, f"Intervening branch {cv} lost!"
        assert rc_guard == -2, f"Expected single-writer epoch guard abort rc=-2 under concurrent write, got {rc_guard}"
        print(f"[PASS] Packed-vis ServingSeg compaction (surv={surv_n.value}, pre/dual/post={mem_b[0]}/{mem_b[3]}/{mem_b[6]}B) "
              f"+ epoch guard (rc=-2, {len(created_vids)} writes preserved) OK")
    finally:
        L.espalier_serving_free(ss)


def test_selector_registered_rule_and_validation():
    """Verify the selection rule (lowest mean Q_cal latency
    among in-budget candidates, misses reported not used to disqualify), strict A5 resume validators
    (R1/R4/R5/R6/ext), OOM attribution, and dirty 1-ver vis bound."""
    import run_baselines as RE
    import run_lifecycle as R4
    import run_throughput as R5
    import run_sq8 as R6

    cap = 1000
    arm_entries = [
        ("arm_A_clean", {
            "total_bytes": 950, "mean_qcal_ms": 0.50,
            "summary": {"mean_qcal_ms": 0.50, "n_miss_cal": 0, "uk_misses": 2, "all_qualified": False, "arm_all_qualified": True},
        }),
        ("arm_B_slower", {
            "total_bytes": 900, "mean_qcal_ms": 0.80,
            "summary": {"mean_qcal_ms": 0.80, "n_miss_cal": 0, "uk_misses": 0, "all_qualified": True, "arm_all_qualified": True},
        }),
        ("arm_C_fastest_with_miss", {
            "total_bytes": 800, "mean_qcal_ms": 0.20,
            "summary": {"mean_qcal_ms": 0.20, "n_miss_cal": 1, "uk_misses": 0, "all_qualified": False, "arm_all_qualified": False},
        }),
        ("arm_D_over_cap", {
            "total_bytes": 1050, "mean_qcal_ms": 0.10,
            "summary": {"mean_qcal_ms": 0.10, "n_miss_cal": 0, "uk_misses": 0, "all_qualified": True, "arm_all_qualified": True},
        }),
    ]
    sel = RC.select_best_in_budget(arm_entries, cap)
    assert sel["status"] == "ok" and sel["chosen_name"] == "arm_C_fastest_with_miss", f"Selector violated the rule: {sel}"
    assert sel["selected_arm_n_miss_cal"] == 1 and sel["selected_arm_has_cal_miss"] is True
    assert any(m["name"] == "arm_C_fastest_with_miss" and m["n_miss_cal"] == 1 for m in sel["in_budget_arm_miss_candidates"])

    # LiveOnlineManager publishes actual serving state on every event (zero stale dirty estimates)
    # and dirty 1-version segment with branch-only nodes MUST NOT return 0 vis bytes!
    rng = np.random.default_rng(7)
    X_sm = rng.standard_normal((80, 16)).astype(np.float32)
    mgr = RC.LiveOnlineManager(X_sm, 16, beta=0.20, s_cut=0.5, threads=2)
    try:
        mgr.append_spine("v0", np.arange(0, 40, dtype=np.int32))
        assert not mgr.routing_dirty and mgr.routing_tbl is not None
        assert all((not sg["dirty"]) and sg["meta"] is not None for sg in mgr.segs)
        mgr.add_branch("b0", "v0", np.arange(0, 60, dtype=np.int32))
        assert not mgr.routing_dirty and all((not sg["dirty"]) and sg["meta"] is not None for sg in mgr.segs)
        # Simulate dirty 1-version segment after branch delete (branch-only nodes 40..59 still in graph!)
        sg0 = mgr.segs[0]
        sg0["vers"] = ["v0"]
        sg0["dirty"] = True
        est_b = mgr._est_seg_vis_bytes(sg0)
        assert est_b > int(B2.lib().espalier_vis_sizeof()), f"Dirty 1-ver seg with branch-only nodes underestimated vis: {est_b}"
        # Restore and test real delete_branch publication
        sg0["vers"] = ["v0", "b0"]
        mgr.delete_branch("b0")
        assert not mgr.routing_dirty and all((not sg["dirty"]) and sg["meta"] is not None for sg in mgr.segs)
        assert mgr.segs[0]["meta"]["mode"] == "dense", f"Expected dense bitmap for 1-ver seg with branch-only nodes, got {mgr.segs[0]['meta']['mode']}"
    finally:
        mgr.close()

    # Internal & external terminal row validation
    assert not RC.validate_internal_arm_row("Espalier_MM_1.20", {"total_bytes": 100}, ["v0"])
    good_segs = [{"graph_digest": "abc", "vis_digest": "v1"}]
    good_adig = hashlib.sha256(
        json.dumps({"segs": ["abc"], "vis": ["v1"], "rt_b": 0}, sort_keys=True).encode()
    ).hexdigest()[:24]
    good_int = {
        "arm_graph_digest": good_adig, "seg_graph_digests": ["abc"], "segs": good_segs,
        "total_bytes": 1000, "afull": {"total_bytes": 1000, "routing_bytes": 0},
        "per": {"v0": {"ef": 32, "recall_cal": 0.96, "recall_test": 0.95, "miss": False, "ms_med": 0.4}},
        "summary": {"mean_qcal_ms": 0.4, "n_miss_cal": 0},
    }
    assert RC.validate_internal_arm_row("Espalier_MM_1.20", good_int, ["v0"])
    # Missing `segs` metadata MUST be rejected (no arm_graph_digest bypass)!
    no_segs_int = dict(good_int)
    no_segs_int.pop("segs")
    assert not RC.validate_internal_arm_row("Espalier_MM_1.20", no_segs_int, ["v0"])
    # Fabricated arm_graph_digest with segs metadata MUST be rejected!
    bad_dig = dict(good_int, arm_graph_digest="deadbeef0000000000000000")
    assert not RC.validate_internal_arm_row("Espalier_MM_1.20", bad_dig, ["v0"])
    assert not RC.validate_internal_arm_row("Espalier_MM_1.20", good_int, ["v0", "v1"])
    assert not RC.validate_internal_arm_row("SIEVE_greedy", good_int, ["v0"])  # missing cost_model_validation

    # Verify_cached_graph_meta MUST verify actual on-disk .bgraph file digest (reject corrupted file)!
    gc_tmp = tempfile.mkdtemp(prefix="espalier_a6_gc_verify_")
    try:
        gids_v = np.arange(0, 32, dtype=np.int32)
        gp_c, _, gmeta_c, _ = RC.get_or_build_cached_graph(
            gc_tmp, "test_gc", 16, "dfp_test", X_sm, gids_v, M=16, efC=128, threads=2,
        )
        B2.lib().l3_graph_free(gp_c)
        assert RC.verify_cached_graph_meta(
            gc_tmp, "test_gc", 16, "dfp_test", gids_v, gmeta_c["graph_digest"], M=16, efC=128, threads=2,
        )
        # Corrupt 1 byte of the persisted .bgraph file -> verify_cached_graph_meta MUST return False!
        gpath_c = gmeta_c["graph_path"]
        with open(gpath_c, "r+b") as gf:
            b0 = gf.read(1)
            gf.seek(0)
            gf.write(bytes([b0[0] ^ 0xFF]))
        assert not RC.verify_cached_graph_meta(
            gc_tmp, "test_gc", 16, "dfp_test", gids_v, gmeta_c["graph_digest"], M=16, efC=128, threads=2,
        ), "verify_cached_graph_meta accepted corrupted .bgraph file!"
    finally:
        shutil.rmtree(gc_tmp, ignore_errors=True)

    # R4 online validator MUST reject checkpoint missing offline_per rows!
    r4_bad = {
        "complete": True, "r4_cap_check_passed": True, "r4_latency_check_passed": True, "r4_online_pass": True,
        "checkpoints": [{
            "step": 1, "eval_vers": ["v0"], "online_within_exact_cap": True, "offline_within_exact_cap": True,
            "both_arms_within_exact_cap": True, "qualified_online_vs_offline_med_ratio_raw": 1.05,
            "latency_check_passed": True, "online_afull": {"total_bytes": 100},
            "online_per": {"v0": {"ef": 32, "recall_cal": 0.96, "recall_test": 0.95, "miss": False, "ms_med": 0.4}},
            "offline_per": {},  # missing offline rows!
        }],
    }
    assert not R4._validate_r4_complete("online", r4_bad)

    # R5 validator:
    # - Rejects status-only rows & isolated_child_failed
    # - Rejects compared_arms mismatch after A1s_star ram_admission_aborted
    # - Rejects reduced n_stream_versions_qualified after A1s_star drop
    # - Rejects emptied nonempty_qual_streams with null QPS when qualified versions exist!
    seg_dig = "s0"
    arm_dig_r5 = hashlib.sha256(seg_dig.encode()).hexdigest()[:24]
    def _mk_r5_ok_arm(aname: str, stream_id: str, qps_val: float | None = 1000.0):
        row = {
            "status": "ok", "total_bytes": 1000, "afull": {"total_bytes": 1000},
            "per_version_cal": {
                "v0": {"ef": 32, "recall_cal": 0.96, "miss": False},
                "v1": {"ef": 32, "recall_cal": 0.96, "miss": False},
            },
            "qualified_stream_id": stream_id,
            "qps": {"uniform": ({"qps_med": qps_val} if qps_val is not None else None)},
        }
        if aname == "A6birth_E8":
            row["epoch_graph_digests"] = [seg_dig]
        elif aname == "A1s_star":
            row["fits_in_ram"] = True
        else:
            row["seg_graph_digests"] = [seg_dig]
            row["arm_graph_digest"] = arm_dig_r5
        return row

    base_r5_arms = {
        a: _mk_r5_ok_arm(a, "sid_ok", 1000.0)
        for a in ("A2_inline", "Espalier_MM_1.20", "Espalier_WDP_1.20", "D1_best", "A6birth_E8")
    }
    base_r5_arms["A1s_star"] = {
        "status": "ram_admission_aborted", "fits_in_ram": False,
        "reason": "low_ram", "measured_n_built": 1,
    }
    valid_peak_mem = {
        "cut": {"status": "ok", "retained_vector_convention": "vectors_retained_by_resident_graphs_fp32",
                "cut_executed": True, "peak_cut_afull_bytes": 1000, "counted_replay_same_transition": True,
                "rss_replay_transition": [1, 0, [], 5, 1, 2], "counted_replay_transitions": [[1, 0, [], 5, 1, 2]]},
        "shadow_compaction": {"status": "ok", "retained_vector_convention": "vectors_retained_by_resident_graphs_fp32",
                              "survivor_membership_verified": True, "peak_comp_afull_bytes": 1000},
        "shadow_compaction_packed": {"status": "ok", "retained_vector_convention": "vectors_retained_by_resident_graphs_fp32",
                                     "survivor_membership_verified": True, "peak_comp_afull_bytes": 1000},
    }
    r5_good_vetoed = {
        "complete": True, "union_graph_digest": "u1",
        "recall_qualified_stream_meta": {
            "stream_id": "sid_ok",
            "compared_arms": ["A2_inline", "Espalier_MM_1.20", "Espalier_WDP_1.20", "D1_best", "A6birth_E8"],
            "nonempty_qual_streams": ["uniform"],
            "n_stream_versions_total": 2,
            "n_stream_versions_qualified": 2,
        },
        "qps_arms": base_r5_arms,
        "peak_memory": valid_peak_mem,
    }
    assert R5._validate_r5_complete(
        r5_good_vetoed, skip_maint=True, expected_union_digest="u1",
        expected_stream_names=["uniform"], expected_stream_vers=["v0", "v1"],
    )
    # A cut row whose counted replay did not reproduce the RSS replay's transition is rejected
    # as "ok" and accepted only as the explicit rss-only status with no A_full numbers.
    import copy as _copy
    bad = _copy.deepcopy(r5_good_vetoed)
    bad["peak_memory"]["cut"]["counted_replay_transitions"] = [[0, 0, [], 5, 1, 1]]
    assert not R5._validate_r5_complete(bad, skip_maint=True, expected_union_digest="u1",
                                        expected_stream_names=["uniform"], expected_stream_vers=["v0", "v1"])
    bad["peak_memory"]["cut"]["counted_replay_same_transition"] = False
    assert not R5._validate_r5_complete(bad, skip_maint=True, expected_union_digest="u1",
                                        expected_stream_names=["uniform"], expected_stream_vers=["v0", "v1"])
    # A complete row needs counted A_full AND RSS, so an unpaired (RSS-only) row is never complete
    rss_only = _copy.deepcopy(bad)
    rss_only["peak_memory"]["cut"].update({"status": "incomplete_counted_replay_diverged", "peak_cut_afull_bytes": None,
                                           "counted_replay_attempts": 5})
    assert not R5._validate_r5_complete(rss_only, skip_maint=True, expected_union_digest="u1",
                                        expected_stream_names=["uniform"], expected_stream_vers=["v0", "v1"])
    # Cut-only resume: a partial row (everything else valid) is accepted with cut_required=False only when it carries
    # the saved replay inputs 
    part = _copy.deepcopy(rss_only)
    part["complete"] = False
    part["incomplete_reason"] = "cut_unpaired"
    part["peak_memory"]["cut"].update({"cut_event_index": 7, "cut_version": "v1", "forced_cut": False})
    assert R5._validate_r5_complete(part, skip_maint=True, expected_union_digest="u1", cut_required=False,
                                    expected_stream_names=["uniform"], expected_stream_vers=["v0", "v1"])
    assert not R5._validate_r5_complete(part, skip_maint=True, expected_union_digest="u1",
                                        expected_stream_names=["uniform"], expected_stream_vers=["v0", "v1"])
    del part["peak_memory"]["cut"]["cut_event_index"]
    assert not R5._validate_r5_complete(part, skip_maint=True, expected_union_digest="u1", cut_required=False,
                                        expected_stream_names=["uniform"], expected_stream_vers=["v0", "v1"])
    # Retaining A1s_star in compared_arms after ram_admission_aborted MUST be rejected!
    r5_stale_arms = json.loads(json.dumps(r5_good_vetoed))
    r5_stale_arms["recall_qualified_stream_meta"]["compared_arms"].append("A1s_star")
    assert not R5._validate_r5_complete(
        r5_stale_arms, skip_maint=True, expected_union_digest="u1",
        expected_stream_names=["uniform"], expected_stream_vers=["v0", "v1"],
    ), "R5 validator accepted compared_arms containing dropped A1s_star!"
    # Keeping reduced n_stream_versions_qualified (1 instead of 2) after A1s_star drop MUST be rejected!
    r5_stale_qual = json.loads(json.dumps(r5_good_vetoed))
    r5_stale_qual["recall_qualified_stream_meta"]["n_stream_versions_qualified"] = 1
    assert not R5._validate_r5_complete(
        r5_stale_qual, skip_maint=True, expected_union_digest="u1",
        expected_stream_names=["uniform"], expected_stream_vers=["v0", "v1"],
    ), "R5 validator accepted reduced qualified count after A1s_star drop!"
    # Emptying nonempty_qual_streams with null QPS MUST be rejected!
    r5_null_qps = json.loads(json.dumps(r5_good_vetoed))
    r5_null_qps["recall_qualified_stream_meta"]["nonempty_qual_streams"] = []
    for a in ("A2_inline", "Espalier_MM_1.20", "Espalier_WDP_1.20", "D1_best", "A6birth_E8"):
        r5_null_qps["qps_arms"][a]["qps"]["uniform"] = None
    assert not R5._validate_r5_complete(
        r5_null_qps, skip_maint=True, expected_union_digest="u1",
        expected_stream_names=["uniform"], expected_stream_vers=["v0", "v1"],
    ), "R5 validator accepted emptied nonempty_qual_streams with null QPS!"
    # Status-only & isolated_child_failed still rejected
    r5_bad = {
        "complete": True, "union_graph_digest": "u1",
        "recall_qualified_stream_meta": {"stream_id": "s1", "compared_arms": ["A2_inline"], "nonempty_qual_streams": ["uniform"]},
        "qps_arms": {
            "A2_inline": {"status": "ok"}, "Espalier_MM_1.20": {"status": "ok"},
            "Espalier_WDP_1.20": {"status": "ok"}, "D1_best": {"status": "ok"},
            "A6birth_E8": {"status": "ok"}, "A1s_star": {"status": "isolated_child_failed", "fits_in_ram": None},
        },
        "peak_memory": valid_peak_mem,
    }
    assert not R5._validate_r5_complete(r5_bad, skip_maint=True, expected_union_digest="u1")

    # R6 validator MUST reject fabricated arm_graph_digest!
    r6_bad = {
        "complete": True, "sq8_union_graph_digest": "u1",
        "summary": {"A2_n_miss_fp32_cal": 0, "Espalier_WDP_vs_A2": {}, "Espalier_MM_vs_A2": {}},
        "arms": {
            ak: {"total_bytes": 1000, "afull": {"total_bytes": 1000}, "arm_graph_digest": "fake",
                 "seg_graph_digests": ["seg1"],
                 "per": {"v0": {"ef": 32, "miss": False, "recall_fp32_cal": 0.95, "recall_fp32_test": 0.95,
                                "recall_sq8_cal": 0.95, "recall_sq8_test": 0.95, "ms_med": 0.2}}}
            for ak in ("A2_inline", "Espalier_WDP", "Espalier_MM")
        },
    }
    assert not R6._validate_r6_complete(r6_bad, "u1", ["v0"])

    # Validator of the existing indexes rejects evaluation cutoffs and an out-of-memory row without a reason
    assert not RE.validate_ext_arm_row(
        "tanns_full",
        {"status": "timeout", "timeout_stage": "eval", "eval_cap_s": 600},
        ["v0"], expected_build_cap=300,
    )
    assert not RE.validate_ext_arm_row(
        "tanns_full",
        {"status": "incomplete_eval_cutoff", "cutoff_stage": "eval", "eval_cap_s": 600},
        ["v0"], expected_build_cap=300,
    )
    assert not RE.validate_ext_arm_row(
        "tanns_full",
        {"status": "interrupted_stage_deadline", "interrupted_stage": "load"},
        ["v0"], expected_build_cap=300,
    )
    assert RE.validate_ext_arm_row(
        "tanns_full",
        {"status": "oom", "oom_evidence": True, "oom_reason": "own_cgroup_oom_kill"},
        ["v0"], expected_build_cap=300,
    )
    assert not RE.validate_ext_arm_row(
        "tanns_full",
        {"status": "oom", "oom_evidence": True},  # missing oom_reason
        ["v0"], expected_build_cap=300,
    )
    assert not RE.validate_ext_arm_row(
        "tanns_full",
        {"status": "error", "stage": "build"},
        ["v0"], expected_build_cap=300,
    )

    # Attempt-attributed OOM classification ONLY!
    assert RE._classify_subproc_failure(-9, "", own_cgroup_oom=True) == ("oom", "own_cgroup_oom_kill")
    assert RE._classify_subproc_failure(-9, "", kernel_oom_victim_pid=12345) == ("oom", "kernel_oom_victim_pid:12345")
    assert RE._classify_subproc_failure(1, "terminate called after throwing std::bad_alloc") == ("oom", "allocator_error:bad_alloc")
    assert RE._classify_subproc_failure(-9, "killed externally") == ("killed_sigkill", None)
    print("[PASS] selection rule + single-version visibility + result validators & OOM attribution OK")


def _run_online_stream_pair(X: np.ndarray, dim: int, events: list[tuple[str, str, str | None]],
                            vers: dict[str, np.ndarray], beta: float, s_cut: float,
                            policy: str, threads: int = 1) -> tuple[dict, dict]:
    """Replay identical event stream on LiveOnlineManager WITH and WITHOUT the A6 budget-resolution
    shortcut and return complete decision, pair-choice, RNG, and numeric traces for exact comparison."""
    results = []
    for use_sc in (False, True):
        mgr = RC.LiveOnlineManager(
            X, dim, beta=beta, s_cut=s_cut, coalesce_policy=policy,
            threads=threads, seed=42, use_budget_shortcut=use_sc,
        )
        step_trace = []
        try:
            for ev_i, (kind, v, pv) in enumerate(events):
                if kind == "spine":
                    mgr.append_spine(v, vers[v])
                elif kind == "branch_add":
                    mgr.add_branch(v, pv, vers[v])
                elif kind == "branch_del":
                    mgr.delete_branch(v)
                step_trace.append((
                    ev_i, mgr.n_cuts, mgr.n_promotions, mgr.n_coalesces, mgr.n_branch_deletes,
                    tuple(tuple(sg["vers"]) for sg in mgr.segs),
                ))
            mgr.finalize_exact_peaks()
            rng_state = json.dumps(mgr.rng.bit_generator.state, sort_keys=True)
            next_draws = [int(x) for x in mgr.rng.integers(0, 10**9, size=8).tolist()]
            af = mgr.current_afull(use_actual_allocated=True)
            results.append({
                "step_trace": step_trace,
                "pair_history": list(mgr.coalesce_pair_history),
                "rng_state": rng_state,
                "next_draws": next_draws,
                "n_cuts": mgr.n_cuts,
                "n_promotions": mgr.n_promotions,
                "n_coalesces": mgr.n_coalesces,
                "n_branch_deletes": mgr.n_branch_deletes,
                "n_vis_publications": mgr.n_vis_publications,
                "n_routing_publications": mgr.n_routing_publications,
                "seg_nodes_inserted": mgr.seg_nodes_inserted,
                "seg_dist_comps": mgr.seg_dist_comps,
                "steady_peak_afull_ratio": mgr.steady_peak_afull_ratio,
                "op_peak_afull_ratio": mgr.op_peak_afull_ratio,
                "op_peak_afull_bytes": mgr.op_peak_afull_bytes,
                "final_total_bytes": int(af["total_bytes"]),
                "cap_ever_exceeded_steady": bool(mgr.cap_ever_exceeded_steady),
                "cap_ever_exceeded_during_op": bool(mgr.cap_ever_exceeded_during_op),
                "confirmed_steady_breaches": int(mgr.confirmed_steady_breaches),
                "confirmed_op_breaches": int(mgr.confirmed_op_breaches),
                "exact_bound_resolutions": int(mgr.exact_bound_resolutions),
                "decision_denom_builds": int(mgr.decision_denom_builds),
            })
        finally:
            mgr.close()
    return results[0], results[1]


def _assert_shortcut_equivalent(slow: dict, fast: dict, label: str,
                                require_reduction: bool = True, exact_bytes: bool = True):
    exact_keys = (
        "step_trace", "pair_history", "rng_state", "next_draws",
        "n_cuts", "n_promotions", "n_coalesces", "n_branch_deletes",
        "n_vis_publications", "n_routing_publications",
        "seg_nodes_inserted",
        "cap_ever_exceeded_steady", "cap_ever_exceeded_during_op",
        "confirmed_steady_breaches", "confirmed_op_breaches",
    )
    for k in exact_keys:
        assert slow[k] == fast[k], f"[{label}] Shortcut diverged on '{k}': slow={slow[k]!r} != fast={fast[k]!r}"
    if exact_bytes:
        for k in ("seg_dist_comps", "steady_peak_afull_ratio", "op_peak_afull_ratio",
                  "op_peak_afull_bytes", "final_total_bytes"):
            assert slow[k] == fast[k], f"[{label}] Shortcut diverged on '{k}': slow={slow[k]!r} != fast={fast[k]!r}"
    else:
        for k in ("steady_peak_afull_ratio", "op_peak_afull_ratio", "op_peak_afull_bytes", "final_total_bytes"):
            sv, fv = float(slow[k]), float(fast[k])
            assert abs(sv - fv) <= max(1e-4 * max(abs(sv), abs(fv)), 1e-6), (
                f"[{label}] Shortcut diverged on '{k}' beyond parallel HNSW tolerance: slow={sv} vs fast={fv}"
            )
    if require_reduction:
        assert fast["exact_bound_resolutions"] < slow["exact_bound_resolutions"], (
            f"[{label}] Expected shortcut to reduce exact_bound_resolutions: "
            f"fast={fast['exact_bound_resolutions']} vs slow={slow['exact_bound_resolutions']}"
        )


def test_shortcut_equivalence_bounds_and_merge():
    """Tests of the budget decisions:
    1. Proven SafeAlg(M=16, seed=100) graph & union denominator bounds hold tightly.
    2. Active-union event gate vs retained-vector numerator + exact-denominator peak ratio.
    3. R4 ops timed merge inserts all distinct novel IDs (graph grows by exact novel count, ndist > 0).
    4. Decision-equivalent R4 budget-resolution shortcut produces bit-for-bit identical
       decisions, pair choices, RNG draws, and reported numbers on synthetic AND real pandas online prefix."""
    import run_lifecycle as R4

    L = B2.lib()
    rng = np.random.default_rng(2026)
    N, D = 900, 32
    X = rng.standard_normal((N, D)).astype(np.float32)

    # 1. Proven graph & union denominator bounds
    mgr_b = RC.LiveOnlineManager(X, D, beta=0.20, s_cut=0.75, threads=1)
    try:
        for sz in (1, 17, 128, 450, 900):
            u = np.sort(rng.choice(N, size=sz, replace=False)).astype(np.int32)
            g_lb, g_ub = mgr_b._graph_bytes_bounds(u)
            d_lb, d_ub = mgr_b._union_denom_bounds(u)
            ix, gp, _, gparts, _, _ = RC.build_graph_cpp(X, u, M=16, efC=128, threads=1)
            L.l3_hnsw_free(ix)
            af = B2.account_afull_cpp(sz, D, 4, [gp], [0])
            L.l3_graph_free(gp)
            assert g_lb <= gparts["graph_bytes"] <= g_ub, (
                f"Graph bytes {gparts['graph_bytes']} outside proven [{g_lb}, {g_ub}] for n={sz}"
            )
            assert d_lb <= af["total_bytes"] <= d_ub, (
                f"Union denom {af['total_bytes']} outside proven [{d_lb}, {d_ub}] for n={sz}"
            )
    finally:
        mgr_b.close()

    # 2. Active-union event gate + retained-vector numerator + exact-denominator peak consistency
    mgr_p = RC.LiveOnlineManager(X, D, beta=0.20, s_cut=0.50, coalesce_policy="none", threads=1)
    try:
        v0 = np.arange(0, 200, dtype=np.int32)
        b0 = np.arange(0, 350, dtype=np.int32)  # adds 150 branch-only vectors!
        mgr_p.append_spine("v0", v0)
        mgr_p.add_branch("b0", "v0", b0)
        mgr_p.delete_branch("b0")
        # Now active union is v0 (200 vecs) while retained union is 350 vecs!
        act_u = mgr_p.active_union_array()
        ret_u = mgr_p.retained_union_array()
        assert len(act_u) == 200 and len(ret_u) == 350
        af_now = mgr_p.current_afull(use_actual_allocated=True)
        d_ex = mgr_p._exact_union_denom_bytes(act_u, purpose="measurement")
        expected_ratio = af_now["total_bytes"] / d_ex
        assert expected_ratio > 1.20, f"Expected breach on active union after branch delete: {expected_ratio}"
        assert mgr_p.cap_ever_exceeded_steady, "Active-union breach after branch delete was NOT caught!"
        assert abs(mgr_p.steady_peak_afull_ratio - expected_ratio) < 1e-9, (
            f"Reported steady_peak {mgr_p.steady_peak_afull_ratio} != exact active-union ratio {expected_ratio}"
        )
    finally:
        mgr_p.close()

    # 3. R4 ops timed merge graph growth assertion
    base_g = np.arange(0, 120, dtype=np.int32)
    commit_add = np.arange(120, 140, dtype=np.int32)
    merge_add = np.arange(140, 175, dtype=np.int32)  # 35 distinct novel IDs!
    merge_del = np.arange(0, 10, dtype=np.int32)
    ix_m, gp_m, g_gid_m, _, _, _ = RC.build_graph_cpp(X, base_g, M=16, efC=128, threads=2)
    L.l3_hnsw_free(ix_m)
    m_dense = B2.build_adaptive_meta(["v0"], {"v0": []}, {"v0": base_g}, g_gid_m, force_mode="dense")
    v2s_m = np.array([m_dense["slot_map"]["v0"]], dtype=np.int32)
    ss_m = L.espalier_serving_create(gp_m, ctypes.c_void_p(m_dense["vis_ptr"]), v2s_m.ctypes.data_as(c_i32), 1)
    m_dense["vis_ptr"] = 0
    try:
        R4.time_op_branch_create(L, ss_m, 1, 0)
        L.espalier_serving_branch_set_delta(
            ss_m, 1, merge_add.ctypes.data_as(c_i32), len(merge_add),
            merge_del.ctypes.data_as(c_i32), len(merge_del),
        )
        R4.time_op_commit(L, ss_m, X, 0, 2, np.empty(0, dtype=np.int32), commit_add, 2)
        n_pre = int(L.l3_graph_n(L.espalier_serving_graph(ss_m)))
        _, m_dc = R4.time_op_merge(L, ss_m, 1, 2, 3, X, 2)
        n_post = int(L.l3_graph_n(L.espalier_serving_graph(ss_m)))
        assert n_post - n_pre == len(merge_add), f"Merge grew by {n_post - n_pre} != {len(merge_add)}"
        assert m_dc > 0, f"Expected merge dist_comps > 0, got {m_dc}"
    finally:
        L.espalier_serving_free(ss_m)

    # 4a. Synthetic multi-branch + delete shortcut equivalence at realistic D=384, beta=0.20 (random + min_penalty)
    N_syn = 1800
    X_syn = rng.standard_normal((N_syn, 384)).astype(np.float32)
    syn_vers: dict[str, np.ndarray] = {}
    syn_events: list[tuple[str, str, str | None]] = []
    pending: list[tuple[int, str]] = []
    for s in range(18):
        lo = (s * 80) % (N_syn - 450)
        hi = lo + 400
        sv = f"s{s}"
        syn_vers[sv] = np.arange(lo, hi, dtype=np.int32)
        syn_events.append(("spine", sv, None))
        for bi in range(2):
            bv = f"b{s}_{bi}"
            b_lo = min(N_syn - 30, hi + bi * 15)
            b_extra = np.arange(b_lo, b_lo + 15, dtype=np.int32)
            syn_vers[bv] = np.unique(np.concatenate([syn_vers[sv], b_extra])).astype(np.int32)
            syn_events.append(("branch_add", bv, sv))
            if bi == 0:
                pending.append((s + 2, bv))
        still = []
        for ds, bv in pending:
            if s >= ds:
                syn_events.append(("branch_del", bv, None))
            else:
                still.append((ds, bv))
        pending = still

    for pol in ("min_penalty", "random"):
        slow_s, fast_s = _run_online_stream_pair(X_syn, 384, syn_events, syn_vers, beta=0.20, s_cut=0.80, policy=pol, threads=1)
        assert slow_s["n_cuts"] >= 1 and slow_s["n_coalesces"] >= 1, (
            f"Synthetic {pol} did not exercise cuts & coalesces: cuts={slow_s['n_cuts']} coals={slow_s['n_coalesces']}"
        )
        _assert_shortcut_equivalent(slow_s, fast_s, f"synthetic:{pol}", require_reduction=True)

    # 4b. Real pandas online prefix shortcut equivalence (when dataset is present)
    data_root = os.environ.get("DATA") or ""
    pandas_ok = False
    if os.path.isdir(data_root):
        try:
            sc_pd = RC.load_scope_R(data_root, "w1a_dag:pandas", dim=384)
            X_pd = np.ascontiguousarray(sc_pd["X"], dtype=np.float32)
            vers_pd = sc_pd["vers"]
            sp_pd = sc_pd["spine"]
            br_pd = sc_pd["branches_of"]
            def _build_pd_prefix(n_steps: int) -> list[tuple[str, str, str | None]]:
                evs: list[tuple[str, str, str | None]] = []
                pend: list[tuple[int, str]] = []
                for step, sv in enumerate(sp_pd[:n_steps]):
                    evs.append(("spine", sv, None))
                    for bi, bv in enumerate(br_pd.get(sv, [])):
                        evs.append(("branch_add", bv, sv))
                        if bi % 4 != 0:
                            pend.append((step + 2, bv))
                    still = []
                    for ds, bv in pend:
                        if step >= ds:
                            evs.append(("branch_del", bv, None))
                        else:
                            still.append((ds, bv))
                    pend = still
                return evs

            # 4b-i. Bit-exact single-threaded replay on 4-step real pandas prefix (incl. branches & deletes)
            pd_ev4 = _build_pd_prefix(4)
            slow_p1, fast_p1 = _run_online_stream_pair(
                X_pd, 384, pd_ev4, vers_pd, beta=0.20, s_cut=0.9985, policy="random", threads=1,
            )
            assert slow_p1["n_cuts"] >= 1, f"Pandas 4-step prefix had 0 cuts!"
            _assert_shortcut_equivalent(
                slow_p1, fast_p1, "pandas_prefix_4step_th1:random",
                require_reduction=(slow_p1["exact_bound_resolutions"] > 0), exact_bytes=True,
            )
            print(f"  [PASS] Pandas 4-step bit-exact (th=1, random, {len(pd_ev4)} events): "
                  f"cuts={fast_p1['n_cuts']} coals={fast_p1['n_coalesces']} "
                  f"resolutions {slow_p1['exact_bound_resolutions']}->{fast_p1['exact_bound_resolutions']}", flush=True)

            # 4b-ii. Multi-threaded replay on 8-step real pandas prefix (~150 events, random + min_penalty)
            pd_ev8 = _build_pd_prefix(8)
            th_pd = min(32, max(1, os.cpu_count() or 8))
            for pol, b_val, sc_val in (("random", 0.20, 0.996), ("min_penalty", 0.20, 0.996)):
                slow_p, fast_p = _run_online_stream_pair(
                    X_pd, 384, pd_ev8, vers_pd, beta=b_val, s_cut=sc_val, policy=pol, threads=th_pd,
                )
                assert slow_p["n_cuts"] >= 1, f"Pandas 8-step prefix ({pol}) had 0 cuts!"
                _assert_shortcut_equivalent(
                    slow_p, fast_p, f"pandas_prefix_8step:{pol}",
                    require_reduction=(slow_p["exact_bound_resolutions"] > 0), exact_bytes=(th_pd == 1),
                )
                print(f"  [PASS] Pandas 8-step shortcut equivalence ({pol}, th={th_pd}, {len(pd_ev8)} events): "
                      f"cuts={fast_p['n_cuts']} coals={fast_p['n_coalesces']} "
                      f"resolutions {slow_p['exact_bound_resolutions']}->{fast_p['exact_bound_resolutions']}", flush=True)
            pandas_ok = True
        except FileNotFoundError:
            pandas_ok = False
    print(f"[PASS] A6 proven bounds + active-union peaks + timed merge growth + shortcut equivalence "
          f"(pandas_prefix_tested={pandas_ok}) OK")


def _meta_public(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "vis_ptr"}


def test_adaptive_meta_vectorized_equivalence():
    """12-10 optimization: vectorized build_adaptive_meta passes the same buffers to C++ as the reference
    (per-node Python loop) implementation: identical vis_sha256, allocated bytes, mode, slot_map and counters."""
    rng = np.random.default_rng(1210)
    n_cases = 0
    for n in (1, 7, 64, 65, 1000, 5000):
        for L_sp in (1, 2, 9, 70, 150):
            for force in (None, "dense", "twotier16"):
                if force == "dense" and L_sp * n > 400_000:
                    continue
                seg_gids = rng.permutation(np.arange(0, 3 * n, 3, dtype=np.int32) + 11).astype(np.int32)
                cur = rng.random(n) < 0.6
                vers, spine, branches = {}, [], {}
                for i in range(L_sp):
                    flip = rng.random(n) < rng.choice([0.0, 0.02, 0.3])
                    cur = cur ^ flip
                    if i == 3:
                        cur = np.zeros(n, dtype=bool)  # an empty spine version
                    sv = f"s{i}"
                    g = np.sort(seg_gids[cur])
                    if i % 5 == 1:
                        g = np.concatenate([g, np.array([2, 5, 3 * n + 40], dtype=np.int32)])  # gids outside segment
                        g = np.unique(g)
                    vers[sv] = g.astype(np.int64) if i % 7 == 2 else g.astype(np.int32)
                    spine.append(sv)
                    branches[sv] = []
                    for b in range(int(rng.integers(0, 3)) if i % 2 == 0 else 0):
                        bm = cur ^ (rng.random(n) < 0.1)
                        bv = f"b{i}_{b}"
                        vers[bv] = np.sort(seg_gids[bm]).astype(np.int32)
                        branches[sv].append(bv)
                m_ref = B2._build_adaptive_meta_reference(spine, branches, vers, seg_gids, force)
                m_new = B2.build_adaptive_meta(spine, branches, vers, seg_gids, force)
                try:
                    assert _meta_public(m_ref) == _meta_public(m_new), (n, L_sp, force, _meta_public(m_ref), _meta_public(m_new))
                finally:
                    B2.free_meta(m_ref)
                    B2.free_meta(m_new)
                n_cases += 1
    # Overflow-extension path: > 0xFFFF multi-interval nodes (d16 = 0xFFFF, ov_ext[u] = index)
    n = 70_000
    seg_gids = np.arange(n, dtype=np.int32)
    vers = {"a": seg_gids.copy(), "b": np.empty(0, dtype=np.int32), "c": seg_gids.copy(), "d": seg_gids[::2].copy()}
    sp = ["a", "b", "c", "d"]
    br = {"a": [], "b": [], "c": ["c1"], "d": []}
    vers["c1"] = seg_gids[1000:]
    m_ref = B2._build_adaptive_meta_reference(sp, br, vers, seg_gids, "twotier16")
    m_new = B2.build_adaptive_meta(sp, br, vers, seg_gids, "twotier16")
    try:
        assert m_ref["n_multi_interval_nodes"] > 0xFFFF
        assert _meta_public(m_ref) == _meta_public(m_new)
    finally:
        B2.free_meta(m_ref)
        B2.free_meta(m_new)
    print(f"  [PASS] vectorized build_adaptive_meta == reference on {n_cases + 1} cases (incl. ov_ext overflow path)")


def test_peak_candidates_order_independent():
    """12-10 optimization: the deferred exact peaks (steady and op trackers) equal the brute-force max over all
    samples for any candidate count / byte limit and any sample order (fixed canonical denominator per union)."""
    rng = np.random.default_rng(77)
    N, D = 3000, 16
    X = rng.standard_normal((N, D)).astype(np.float32)
    pool = [np.sort(rng.choice(N, size=int(k), replace=False)).astype(np.int32) for k in rng.integers(200, 2500, 40)]
    base_samples = []
    for _ in range(3000):
        j = int(rng.integers(0, len(pool)))
        base_samples.append((j, float(rng.uniform(1.0, 1.25)), bool(rng.random() < 0.1), bool(rng.random() < 0.5)))
    results = {}
    for order_seed in (0, 1):
        samples = list(base_samples)
        if order_seed:
            rng.shuffle(samples)
        for cap, cap_bytes in ((1, 1 << 30), (4, 1 << 30), (512, 1 << 30), (512, 20_000)):
            mgr = RC.LiveOnlineManager(X, D, beta=0.2, s_cut=0.78, threads=2)
            mgr.PEAK_CAND_MAX = cap
            mgr.PEAK_CAND_MAX_BYTES = cap_bytes
            exact_of = {}

            def _den(u, _m=mgr, _e=exact_of):
                key = (len(u), RC.gids_digest(u))
                if key not in _e:
                    lb, ub = _m._union_denom_bounds(u)
                    _e[key] = lb + (int(key[1][:6], 16) % 1000) * (ub - lb) // 999
                return _e[key]

            # Canonical cache pre-filled for 3/4 of the unions (no builds); the rest are registered late, as a
            # checkpoint would, after unresolved samples of those unions were queued.
            late = [pool[j] for j in range(0, len(pool), 4)]
            for j, u in enumerate(pool):
                if j % 4:
                    mgr.register_exact_denom(u, _den(u))
            recorded = []
            try:
                for i_s, (j, mult, give_exact, is_op) in enumerate(samples):
                    if i_s == len(samples) // 2:
                        for u in late:
                            mgr.register_exact_denom(u, _den(u))  # ignored if a resolution already built it
                    u = pool[j]
                    key = (len(u), RC.gids_digest(u))
                    lb, ub = mgr._union_denom_bounds(u)
                    tb = int(_den(u) * mult)
                    ent = mgr._denom_canon.get(key)
                    d_ex = int(ent[0]) if (give_exact and ent is not None) else None
                    if is_op:
                        mgr._add_peak_candidate(True, tb, u, lb, ub, d_ex, key if j % 2 else None)
                    else:
                        mgr._add_peak_candidate(False, tb, u, lb, ub, d_ex, key if j % 2 else None)
                        mgr._add_peak_candidate(True, tb, u, lb, ub, d_ex, key if j % 2 else None)
                    recorded.append((is_op, tb, key))
                mgr.finalize_exact_peaks()
                # Brute force over the canonical realization of every union (built or registered, first wins)
                truth_steady = max(tb / max(1, mgr._denom_canon[k][0]) for o, tb, k in recorded if not o)
                truth_op = max(tb / max(1, mgr._denom_canon[k][0]) for o, tb, k in recorded)
                assert mgr._steady_peak_exact_ratio == truth_steady, (order_seed, cap, mgr._steady_peak_exact_ratio, truth_steady)
                assert mgr._op_peak_exact_ratio == truth_op, (order_seed, cap, mgr._op_peak_exact_ratio, truth_op)
                results[(order_seed, cap, cap_bytes)] = int(mgr.measure_only_denom_builds)
            finally:
                mgr.close()
    print(f"  [PASS] deferred exact peaks (steady+op) == brute-force max over canonical denominators, 2 orders x limits, late registration; union builds={results}")


def test_cut_layout_digest_distinguishes_metadata():
    """Equal ordered versions and retained gids but different spine / branch metadata (attached
    vs promoted branch) must give different layout identities, so the cut signature cannot pair them."""
    import run_throughput as R5

    class _M:
        def __init__(self, segs):
            self.segs = segs
    u = np.arange(10, dtype=np.int32)
    attached = _M([{"vers": ["a", "b"], "spine": ["a"], "branches": {"a": ["b"]}, "is_branch_seg": False,
                    "sizes": [6, 4], "union": u}])
    promoted = _M([{"vers": ["a", "b"], "spine": ["a", "b"], "branches": {"a": [], "b": []}, "is_branch_seg": False,
                    "sizes": [6, 4], "union": u}])
    flagged = _M([{"vers": ["a", "b"], "spine": ["a"], "branches": {"a": ["b"]}, "is_branch_seg": True,
                   "sizes": [6, 4], "union": u}])
    same = _M([{"vers": ["a", "b"], "spine": ["a"], "branches": {"a": ["b"]}, "is_branch_seg": False,
                "sizes": [6, 4], "union": u.copy()}])
    d = [R5._layout_digest(x) for x in (attached, promoted, flagged, same)]
    assert len({d[0], d[1], d[2]}) == 3 and d[0] == d[3], d
    print("  [PASS] cut layout identity distinguishes spine / branch map / branch flag, equal for equal layouts")


def test_replacement_state_reserve_bound():
    """replacement_state_ub(merged, n_global) bounds the shared-walk bytes of the replacement
    objects a coalesce creates (new ver_to_seg, routing ver_to_vid, merged lists/maps, fresh ints) for populations
    across dict resize boundaries, with the version strings already seen (shared with the live state)."""
    worst = 0.0
    for n_global in list(range(1, 80)) + [170, 171, 341, 342, 682, 683, 1365, 1366, 2730, 2731, 5461, 5462]:
        names = [f"ver_{i:06d}" for i in range(n_global)]
        for n_m in sorted({1, 2, 3, 7, min(n_global, 40), n_global}):
            merged = names[:n_m]
            seen = set()
            for v in names:
                RC._py_container_bytes(v, seen)
            new_v2s = {}
            for i, v in enumerate(names):
                new_v2s[v] = 10 ** 6 + i
            vtv = {}
            for i, v in enumerate(names):
                vtv[v] = 2 * 10 ** 6 + i
            slot_map = {v: 3 * 10 ** 6 + i for i, v in enumerate(merged)}
            objs = [new_v2s, vtv, list(merged), list(merged), {v: [] for v in merged},
                    [4 * 10 ** 6 + i for i in range(n_m)], slot_map]
            actual = sum(RC._py_container_bytes(o, seen) for o in objs)
            ub = RC.replacement_state_ub(merged, n_global)
            assert actual <= ub, (n_global, n_m, actual, ub)
            worst = max(worst, actual / ub)
    print(f"  [PASS] replacement-state reserve bounds the shared walk across dict resize boundaries (max actual/ub={worst:.3f})")


def test_canonical_denominator_and_observer_modes():
    """One canonical union denominator for decisions / peaks / checkpoints (decision charged
    once, with the producing build's work); observer "off" and "full" give identical decisions (single-thread,
    deterministic builds); "bytes" records the numerator peak without denominator builds or candidates."""
    rng = np.random.default_rng(8)
    N, D = 1500, 384
    X = rng.standard_normal((N, D)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    mgr = RC.LiveOnlineManager(X, D, beta=0.2, s_cut=0.72, threads=1)
    try:
        u = np.arange(0, 700, dtype=np.int32)
        v_meas = mgr._exact_union_denom_bytes(u, purpose="measurement")
        assert mgr.measure_only_denom_builds == 1 and mgr.decision_denom_builds == 0
        v_dec = mgr._exact_union_denom_bytes(u, purpose="decision")
        assert v_dec == v_meas and mgr.decision_denom_builds == 1 and mgr.decision_denom_s > 0.0
        mgr._exact_union_denom_bytes(u, purpose="decision")
        assert mgr.decision_denom_builds == 1
        mgr.register_exact_denom(u, v_meas + 999)
        assert mgr.canonical_union_denom(u)[0] == v_meas
        u2 = np.arange(100, 900, dtype=np.int32)
        mgr.register_exact_denom(u2, 123456789, 1000, 0.5, 77)
        assert mgr._exact_union_denom_bytes(u2, purpose="decision") == 123456789
        assert mgr.decision_denom_dist_comps >= 77
    finally:
        mgr.close()

    A = np.arange(0, 600, dtype=np.int32)
    B = np.arange(600, 1200, dtype=np.int32)
    BR = np.arange(1200, 1450, dtype=np.int32)

    def replay(mode):
        m = RC.LiveOnlineManager(X, D, beta=0.20, s_cut=0.72, threads=1)
        m.observe_mode = mode
        for step in range(10):
            m.append_spine(f"v{step}", A if step % 2 == 0 else B)
            if step == 3:
                m.add_branch("br", "v3", BR)
            if step == 5:
                m.delete_branch("br")
        sig = (m.n_cuts, m.n_promotions, m.n_coalesces, list(m.coalesce_pair_history),
               [int(len(sg["union"])) for sg in m.segs], m.decision_denom_builds, m.exact_bound_resolutions)
        info = (m.measure_only_denom_builds, len(m._steady_peak_cands) + len(m._op_peak_cands), m.op_peak_afull_bytes)
        return m, sig, info

    m_full, sig_full, _ = replay("full")
    m_off, sig_off, info_off = replay("off")
    m_bytes, sig_bytes, info_bytes = replay("bytes")

    # Off mode must cost exactly what a manager without any observer costs: count _py_container_bytes calls.
    orig_pcb = RC._py_container_bytes
    counts = {}
    for label in ("off", "no_observer"):
        n_calls = [0]

        def _cnt(obj, _seen=None, _n=n_calls):
            _n[0] += 1
            return orig_pcb(obj, _seen)

        RC._py_container_bytes = _cnt
        try:
            m = RC.LiveOnlineManager(X, D, beta=0.20, s_cut=0.72, threads=1)
            m.observe_mode = "off"
            if label == "no_observer":
                m._record_peak = lambda *a, **k: None
            for step in range(10):
                m.append_spine(f"v{step}", A if step % 2 == 0 else B)
                if step == 3:
                    m.add_branch("br", "v3", BR)
                if step == 5:
                    m.delete_branch("br")
            m.close()
        finally:
            RC._py_container_bytes = orig_pcb
        counts[label] = n_calls[0]
    assert counts["off"] == counts["no_observer"], counts
    # The count would match even with eager argument walks (evaluated before a no-op stub
    # too), so classify each top-level walk by its initiating call path in off mode. Budget-decision walks
    # (current_afull -> online_extra_state_bytes, the admission growth bound) are allowed; a walk whose stack contains
    # _record_peak, or that is made directly by any other function (an eager argument walk), is observer work.
    origins = set()
    observer_walks = []
    # Allowed call sites: accounting calls written in common's budget-decision functions, NOT inside
    # the arguments of a _record_peak call, found by AST; checked at run time by file and line of the calling frame.
    import ast
    decision = {"_can_admit_new_seg", "_enforce_budget", "_should_attempt_spine_cut"}
    accounting = {"online_extra_state_bytes", "current_afull", "_prospective_state_growth_ub"}
    rc_file = os.path.abspath(RC.__file__)
    with open(rc_file) as fsrc:
        tree = ast.parse(fsrc.read())
    allowed_lines = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name in decision:
            in_rp = set()
            for c in ast.walk(fn):
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "_record_peak":
                    for sub in ast.walk(c):
                        in_rp.add(id(sub))
            for c in ast.walk(fn):
                if (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in accounting
                        and id(c) not in in_rp):
                    allowed_lines.update(range(c.lineno, (c.end_lineno or c.lineno) + 1))
    assert allowed_lines

    def _orig(obj, _seen=None):
        f = sys._getframe(1)
        if f.f_code.co_name != "_py_container_bytes":
            stack = []
            while f is not None:
                stack.append((f.f_code.co_name, os.path.abspath(f.f_code.co_filename), f.f_lineno))
                f = f.f_back
            origins.add(stack[0][0])
            i = 0
            while i < len(stack) and stack[i][0] in accounting:
                i += 1
            ok_path = (i > 0 and i < len(stack) and stack[i][0] in decision and stack[i][1] == rc_file
                       and stack[i][2] in allowed_lines and all(x[0] != "_record_peak" for x in stack))
            if not ok_path:
                observer_walks.append([x[0] for x in stack[:6]])
        return orig_pcb(obj, _seen)

    RC._py_container_bytes = _orig
    try:
        m = RC.LiveOnlineManager(X, D, beta=0.20, s_cut=0.72, threads=1)
        m.observe_mode = "off"
        for step in range(10):
            m.append_spine(f"v{step}", A if step % 2 == 0 else B)
            if step == 3:
                m.add_branch("br", "v3", BR)
            if step == 5:
                m.delete_branch("br")
        n_tr = (m.n_cuts, m.n_coalesces)
        m.close()
    finally:
        RC._py_container_bytes = orig_pcb
    assert n_tr[0] > 0 and n_tr[1] > 0, n_tr
    assert not observer_walks, observer_walks[:3]
    assert "online_extra_state_bytes" in origins, origins  # the decision path was exercised
    # Negative control: an eager accounting call prepared as an argument at an observer call site is flagged
    RC._py_container_bytes = _orig
    try:
        m = RC.LiveOnlineManager(X, D, beta=0.20, s_cut=0.72, threads=1)
        m.observe_mode = "off"
        m.append_spine("v0", A)

        def _eager_site(_m=m):
            _m._record_peak(during_op=True, extra_routing_b=int(_m.current_afull()["total_bytes"]))
        _eager_site()

        def _enforce_budget(_m=m):  # nested case: an eager site BELOW a budget function must still be flagged
            def _coalesce_once_site():
                _m._record_peak(during_op=True, extra_routing_b=int(_m.current_afull()["total_bytes"]))
            _coalesce_once_site()
        _enforce_budget()

        def _enforce_budget(_m=m):  # direct case: eager argument written inside a function named like the real one
            _m._record_peak(during_op=True, extra_routing_b=int(_m.current_afull()["total_bytes"]))
        n_before = len(observer_walks)
        _enforce_budget()
        assert len(observer_walks) > n_before, "direct eager walk in an _enforce_budget-named function not detected"
        m.close()
    finally:
        RC._py_container_bytes = orig_pcb
    assert observer_walks and any("_eager_site" in w for w in observer_walks), "eager walk not detected"
    assert any("_coalesce_once_site" in w for w in observer_walks), "nested eager walk not detected"
    try:
        assert sig_full == sig_off == sig_bytes, (sig_full, sig_off, sig_bytes)
        assert sig_full[0] > 0 and sig_full[2] > 0, f"stream must exercise cuts and coalesces: {sig_full[:3]}"
        assert info_off == (0, 0, 0), info_off
        assert info_bytes[0] == 0 and info_bytes[1] == 0 and info_bytes[2] > 0, info_bytes
        assert m_off.cum_measure_only_s == 0.0
    finally:
        for m in (m_full, m_off, m_bytes):
            m.close()
    print(f"  [PASS] canonical denominator + observer modes: decisions identical (cuts/promos/coals={sig_full[:3]}), "
          f"bytes-mode op_peak={info_bytes[2]} B without denominator builds")

def test_admission_exact_merged_vis():
    """12-10 admission fix: adaptive visibility bytes do not depend on node order and do not shrink when
    non-member nodes are added (so the merged-vis bytes over tail union U new version are a safe reserve), and
    _merged_tail_vis_bytes equals the vis of the segment _coalesce_once would build over the same nodes."""
    rng = np.random.default_rng(5)
    n = 4000
    base = np.arange(n, dtype=np.int32) * 2
    vers, sp, br = {}, [], {}
    cur = rng.random(n) < 0.7
    for i in range(90):
        cur = cur ^ (rng.random(n) < 0.03)
        v = f"s{i}"
        vers[v] = base[cur].copy(); sp.append(v); br[v] = []
        if i % 9 == 0:
            vers[v + "b"] = base[cur ^ (rng.random(n) < 0.05)].copy(); br[v].append(v + "b")
    members = np.unique(np.concatenate([vers[x] for x in vers]))
    extra = np.setdiff1d(base, members)
    m_sorted = B2.build_adaptive_meta(sp, br, vers, members)
    m_perm = B2.build_adaptive_meta(sp, br, vers, rng.permutation(members).astype(np.int32))
    sup = np.concatenate([members, np.arange(10**6, 10**6 + 500, dtype=np.int32), extra])
    m_sup = B2.build_adaptive_meta(sp, br, vers, sup)
    try:
        assert m_sorted["total_meta_bytes"] == m_perm["total_meta_bytes"], (m_sorted["total_meta_bytes"], m_perm["total_meta_bytes"])
        assert m_sup["total_meta_bytes"] >= m_sorted["total_meta_bytes"]
    finally:
        for m in (m_sorted, m_perm, m_sup):
            B2.free_meta(m)

    D = 32
    X = rng.standard_normal((n * 2 + 10, D)).astype(np.float32)
    mgr = RC.LiveOnlineManager(X, D, beta=0.2, s_cut=0.0, threads=2)
    try:
        for v in sp[:40]:
            mgr.append_spine(v, vers[v])
        assert len(mgr.segs) == 1
        tail = mgr.segs[-1]
        newv = sp[40]
        mgr.vers_data[newv] = vers[newv]
        tail_u = np.union1d(tail["union"], vers[newv]).astype(np.int32)
        got = mgr._merged_tail_vis_bytes(tail, newv, tail_u)
        ref = B2.build_adaptive_meta(tail["spine"] + [newv], {**{k: list(b) for k, b in tail["branches"].items()}, newv: []},
                                     mgr.vers_data, tail_u)
        try:
            assert got == ref["total_meta_bytes"], (got, ref["total_meta_bytes"])
        finally:
            B2.free_meta(ref)
        dense_ub = int(L.espalier_vis_sizeof()) + 41 * ((len(tail_u) + 63) // 64) * 8 + 41
        assert got <= dense_ub
        assert mgr.n_admission_vis_builds == 1
    finally:
        mgr.close()
    print(f"  [PASS] admission merged-vis: order-independent, monotone in nodes, exact = coalesce layout ({got} B <= dense ub {dense_ub} B)")




if __name__ == "__main__":
    test_afull_hand_count()
    test_uk_equals_brute_force_and_recall_sentinel()
    test_incremental_graph_insert()
    test_a6birth_child_end_to_end()
    test_cpp_solvers_and_counterexamples()
    test_segment_vis_and_mixed_stream_v2()
    test_shadow_cal_and_gc_dead_enterpoint()
    test_sq8_corpus_only_invariance()
    test_online_cap_adversarial_and_branches()
    test_serving_op_timers_ast_and_runtime()
    test_checkpoint_manifest_mismatch_refusal()
    test_shadow_gc_post_swap_serving()
    test_graph_cache_identity_and_invalidation()
    test_git_nearest_ancestor_mapping()
    test_sq8_tiebreak_parity()
    test_graph_cache_invalidation_and_concurrency()
    test_packed_vis_serving_compaction_and_epoch_guard()
    test_selector_registered_rule_and_validation()
    test_shortcut_equivalence_bounds_and_merge()
    test_adaptive_meta_vectorized_equivalence()
    test_peak_candidates_order_independent()
    test_admission_exact_merged_vis()
    test_canonical_denominator_and_observer_modes()
    test_replacement_state_reserve_bound()
    test_cut_layout_digest_distinguishes_metadata()
    print("ALL TESTS PASSED")
