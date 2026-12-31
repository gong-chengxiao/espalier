#!/usr/bin/env python3
"""Latency and memory of the Espalier layouts, the union graph with a filter, dedicated graphs, equal-count epochs and the
share threshold on one history, under one or more memory bounds.
"""
from __future__ import annotations
import argparse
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
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import espalier as B2
import espalier_solver as BS
import common as RC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--graph-cache-dir", default="")
    ap.add_argument("--scope", required=True, help="e.g. w1:django, w1a_dag:pandas, w2, w3")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--budgets", default="1.10,1.20,1.35")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    graph_cache_dir = args.graph_cache_dir or RC.default_graph_cache_dir(args.out_dir)
    os.makedirs(graph_cache_dir, exist_ok=True)

    scope = RC.load_scope_R(args.data_root, args.scope, dim=args.dim)
    scope_tag = RC.safe_fname(scope["name"])
    out_path = os.path.join(args.out_dir, f"r1_{scope_tag}_d{args.dim}.json")

    X, vers, order, samp = scope["X"], scope["vers"], scope["order"], scope["samp"]
    n_union, dim = int(X.shape[0]), int(scope["dim"])
    vec_bytes = n_union * dim * 4

    if "spine" in scope and "branches_of" in scope:
        spine, branches_of = scope["spine"], scope["branches_of"]
    else:
        spine, branches_of, _ = BS.decompose_dag(scope["name"], order, vers)
    n_sp = len(spine)
    spine_set = set(spine)
    spine_samp = [v for v in samp if v in spine_set]

    # Branch-inclusive matrices for ALL solvers & D2
    bi = B2.compute_branch_inclusive_inputs(spine, branches_of, vers, weights_map=None)
    U_mat, M_mat, u_ms = bi["U_mat"], bi["M_mat"], bi["u_ms"]

    budgets = [float(b.strip()) for b in args.budgets.split(",") if b.strip()]
    qsplits = RC.get_or_create_qsplits(args.splits_dir, scope, samp)
    gts_full = RC.load_or_compute_gts(scope, samp, RC.gt_cache_dir_R(args.data_root))

    # 1. Canonical persisted union denominator & dedicated U_k/U_h (shared across R1, R1-ext, R2, R3, R5!)
    print(f"[R1] {scope['name']} d={dim}: preparing canonical union & U_k/U_h ({len(samp)} versions)...", flush=True)
    union_af = RC.compute_union_denominator(
        scope, threads=args.threads, elem_bytes=4, graph_cache_dir=graph_cache_dir,
    )
    union_bytes_ref = int(union_af["total_bytes"])
    union_graph_bytes = int(union_af["graph_bytes"])
    graph_per_node = union_graph_bytes / max(1, n_union)

    spine_u = np.unique(np.concatenate([vers[sv] for sv in spine])).astype(np.int32)
    if len(spine_u) == len(X):
        spine_union_af = union_af
    else:
        spine_union_af = RC.compute_union_denominator(
            scope, threads=args.threads, elem_bytes=4, gids_override=spine_u,
            graph_cache_dir=graph_cache_dir,
        )
    spine_union_bytes_ref = int(spine_union_af["total_bytes"])

    uk_info = RC.prepare_uk_and_uh(
        scope, samp, qsplits, gts_full, graph_cache_dir,
        threads=args.threads, graph_cache_dir=graph_cache_dir, need_uh=True,
    )

    ref_artifacts = {
        "union_graph_digest": union_af["union_graph_digest"],
        "spine_union_graph_digest": spine_union_af["union_graph_digest"],
        "uk_digests": uk_info["uk_digests"],
    }
    manifest = RC.build_run_manifest(
        "R1", scope, qsplits, samp,
        config={
            "budgets": budgets, "ef_grid": RC.R_EF_GRID,
            "d1_e": RC.D1_E_LIST, "d2_s": RC.D2_S_LIST, "threads": args.threads,
        },
        gts_full=gts_full,
        ref_artifacts=ref_artifacts,
    )
    expected_arms = (
        {"A2_inline", "A1s_star", "A6birth_E4", "A6birth_E8"}
        | {f"D1_E{E}" for E in RC.D1_E_LIST}
        | {f"D2_s{s:.1f}" for s in RC.D2_S_LIST}
        | {f"Espalier_MM_{b:.2f}" for b in budgets}
        | {f"Espalier_WDP_{b:.2f}" for b in budgets}
    )
    is_dag_scope = (len(spine) < len(order)) or (len(spine_u) < len(X))
    if is_dag_scope and 1.20 in [round(b, 2) for b in budgets]:
        expected_arms |= {"Espalier_MM_1.20_spine", "Espalier_WDP_1.20_spine"}

    data_fp = RC.scope_data_fingerprint(scope)

    def _r1_arm_valid(aname: str, row) -> bool:
        exp_v = spine_samp if aname.endswith("_spine") else samp
        return RC.validate_internal_arm_row(
            aname, row, exp_v, n_versions=len(order),
            graph_cache_dir=graph_cache_dir, scope=scope,
            spine=spine, branches_of=branches_of, threads=args.threads, data_fp=data_fp,
        )

    def _r1_all_complete(doc: dict) -> bool:
        arms = doc.get("arms") or {}
        if not expected_arms.issubset(set(arms.keys())):
            return False
        if not all(_r1_arm_valid(a, arms.get(a)) for a in expected_arms):
            return False
        sels = doc.get("selections") or {}
        bchks = doc.get("budget_checks") or {}
        for b in budgets:
            bt = f"{b:.2f}"
            if bt not in sels or bt not in bchks:
                return False
        return True

    out = RC.load_valid_checkpoint(out_path, manifest, no_resume=args.no_resume, invalidate_on_mismatch=True)
    if out and out.get("complete") and _r1_all_complete(out):
        print(f"[R1] SKIP verified complete {out_path}", flush=True)
        return
    if out:
        # Drop any incomplete/unvalidated arm rows on partial resume
        for ak in list((out.get("arms") or {}).keys()):
            if not _r1_arm_valid(ak, out["arms"].get(ak)):
                print(f"  [R1] Re-running unvalidated checkpoint arm: {ak}", flush=True)
                out["arms"].pop(ak, None)
    if not out:
        out = {
            "part": "R1",
            "manifest": manifest,
            "scope": scope["name"],
            "dim": dim,
            "n_union": n_union,
            "n_union_spine": int(len(spine_u)),
            "n_versions": len(order),
            "n_spine": n_sp,
            "samp": list(samp),
            "spine_samp": list(spine_samp),
            "ef_grid": RC.R_EF_GRID,
            "qsplit_seed": RC.QSPLIT_SEED,
            "union_matrix_cpp_ms": round(u_ms, 3),
            "union_bytes_ref": union_bytes_ref,
            "spine_union_bytes_ref": spine_union_bytes_ref,
            "union_afull_denom": union_af,
            "spine_union_afull_denom": spine_union_af,
            "arms": {},
            "complete": False,
        }
        if "per_month_coverage" in scope:
            out["w3_embedded_corpus_H_sha256"] = scope["embedded_corpus_H_sha256"]
            out["w3_n_unembedded_dropped"] = scope["n_unembedded_dropped"]
            out["w3_per_month_coverage"] = scope["per_month_coverage"]

    out["U_k"] = uk_info["U_k"]
    out["U_h"] = uk_info["U_h"]
    out["U_k_summary"] = RC.summarize_per_version(uk_info["U_k"])
    out["U_k_spine_summary"] = RC.summarize_per_version({v: uk_info["U_k"][v] for v in spine_samp})
    out["U_h_summary"] = RC.summarize_per_version(uk_info["U_h"], uk_per=uk_info["U_k"])
    RC.atomic_save_json(out_path, out)

    work_dir = tempfile.mkdtemp(prefix=f"r1_{scope_tag}_d{dim}_")
    x_npy_path, _ = RC.ensure_x_npy(scope, work_dir)

    def attach_summaries(res: dict):
        res["summary"] = RC.summarize_per_version(res["per"], uk_per=uk_info["U_k"])
        if len(spine_samp) < len(samp):
            res["spine_summary"] = RC.summarize_per_version(
                {v: res["per"][v] for v in spine_samp if v in res["per"]},
                uk_per=uk_info["U_k"],
            )
        return res

    try:
        # Include indexed_population in span_cache key so spine_only rows NEVER satisfy full_dag lookups!
        span_cache = {}
        for arm_name_k, arm_val in out["arms"].items():
            if isinstance(arm_val, dict) and "seg_spans" in arm_val:
                pop_tag = arm_val.get("indexed_population") or (
                    "spine_only" if arm_name_k.endswith("_spine") else "full_dag"
                )
                span_cache[(pop_tag, tuple((int(l), int(r)) for l, r in arm_val["seg_spans"]))] = arm_val

        def eval_cached(spans, union_ref):
            key = ("full_dag", tuple((int(l), int(r)) for l, r in spans))
            if key in span_cache:
                dup = dict(span_cache[key])
                dup["reused_from_identical_segs"] = True
                return dup
            res = RC.eval_arm_in_child(
                x_npy_path, scope, spans, spine, branches_of, samp,
                qsplits, gts_full, uk_info, union_ref, threads=args.threads,
                graph_cache_dir=graph_cache_dir,
            )
            res["indexed_population"] = "full_dag"
            attach_summaries(res)
            span_cache[key] = res
            return dict(res)

        # 2. A2_inline (uses the EXACT SAME canonical persisted union graph!)
        if "A2_inline" not in out["arms"]:
            a2 = eval_cached([(0, n_sp - 1)], union_ref=union_bytes_ref)
            out["arms"]["A2_inline"] = a2
            RC.atomic_save_json(out_path, out)
        a2 = out["arms"]["A2_inline"]
        print(f"  [R1] A2_inline mem={a2['mem_ratio']:.5f}x rss={a2['rss_growth_mb']}MB "
              f"med/Uk={a2['summary']['ratio_med']:.3f}x digest={a2['arm_graph_digest'][:12]} "
              f"(graph_B/node={graph_per_node:.2f})", flush=True)

        # 3. A1s* (EXACT sequential build of EVERY version graph)
        if not _r1_arm_valid("A1s_star", out["arms"].get("A1s_star")):
            a1s = RC.compute_a1s_afull(
                scope, uk_info["uk_parts"], union_bytes_ref, threads=args.threads,
                elem_bytes=4, graph_cache_dir=graph_cache_dir, uk_digests=uk_info["uk_digests"],
            )
            a1s["per"] = {
                v: {
                    "ef": uk_info["U_k"][v]["ef"],
                    "recall_cal": uk_info["U_k"][v]["recall_cal"],
                    "recall_test": uk_info["U_k"][v]["recall_test"],
                    "miss": uk_info["U_k"][v]["miss"],
                    "uk_miss": uk_info["U_k"][v]["miss"],
                    "ms_med": uk_info["U_k"][v]["ms_med"],
                    "uk_ms_med": uk_info["U_k"][v]["ms_med"],
                    "ratio_med": 1.0,
                }
                for v in samp
            }
            attach_summaries(a1s)
            out["arms"]["A1s_star"] = a1s
            RC.atomic_save_json(out_path, out)
        a1s = out["arms"]["A1s_star"]
        print(f"  [R1] A1s_star mem={a1s['mem_ratio']:.5f}x segs={a1s['n_segs']} "
              f"est_up={a1s['upper_is_estimated']} measure_s={a1s.get('a1s_measure_s', 0)}s", flush=True)

        # 4. A6birth E4 & E8 (reuses cached epoch graphs + native C++ multi-epoch search)
        for E_a6 in [4, 8]:
            k_a6 = f"A6birth_E{E_a6}"
            if k_a6 not in out["arms"]:
                r_a6 = RC.eval_a6birth_in_child(
                    x_npy_path, scope, spine, branches_of, samp,
                    qsplits, gts_full, uk_info, union_bytes_ref, E=E_a6, threads=args.threads,
                    graph_cache_dir=graph_cache_dir,
                )
                attach_summaries(r_a6)
                out["arms"][k_a6] = r_a6
                RC.atomic_save_json(out_path, out)
            r_a6 = out["arms"][k_a6]
            print(f"  [R1] {k_a6} mem={r_a6['mem_ratio']:.5f}x rss={r_a6['rss_growth_mb']}MB "
                  f"med/Uk={r_a6['summary']['ratio_med']:.3f}x", flush=True)

        # 5. D1-E{2,4,8,16,32} (record inapplicable explicitly if E > n_sp)
        d1_entries = []
        for E in RC.D1_E_LIST:
            k_d1 = f"D1_E{E}"
            if E > n_sp:
                out["arms"][k_d1] = {"E": E, "inapplicable": True, "reason": f"E={E} > n_spine={n_sp}"}
                RC.atomic_save_json(out_path, out)
                continue
            if k_d1 not in out["arms"]:
                spans = RC.build_d1_spans(n_sp, E)
                r_d1 = eval_cached(spans, union_bytes_ref)
                r_d1["E"] = E
                out["arms"][k_d1] = r_d1
                RC.atomic_save_json(out_path, out)
            d1_entries.append((k_d1, out["arms"][k_d1]))
            print(f"  [R1] {k_d1} mem={out['arms'][k_d1]['mem_ratio']:.5f}x "
                  f"qcal_ms={out['arms'][k_d1]['mean_qcal_ms']:.4f} "
                  f"med/Uk={out['arms'][k_d1]['summary']['ratio_med']:.3f}x", flush=True)

        # 6. D2-s*{0.3,0.4,0.5,0.6,0.7} (branch-inclusive!)
        d2_entries = []
        for s_th in RC.D2_S_LIST:
            k_d2 = f"D2_s{s_th:.1f}"
            if k_d2 not in out["arms"]:
                spans = RC.build_d2_spans(bi["grp_union_sets"], bi["grp_min_size"], s_th)
                r_d2 = eval_cached(spans, union_bytes_ref)
                r_d2["s_thresh"] = s_th
                out["arms"][k_d2] = r_d2
                RC.atomic_save_json(out_path, out)
            d2_entries.append((k_d2, out["arms"][k_d2]))
            print(f"  [R1] {k_d2} segs={out['arms'][k_d2]['n_segs']} mem={out['arms'][k_d2]['mem_ratio']:.5f}x "
                  f"qcal_ms={out['arms'][k_d2]['mean_qcal_ms']:.4f} "
                  f"med/Uk={out['arms'][k_d2]['summary']['ratio_med']:.3f}x", flush=True)

        # 7. Budgets {1.10, 1.20, 1.35}: exact integer byte cap enforcement + D1_best / D2_tuned
        out["selections"] = out.get("selections", {})
        out["budget_checks"] = out.get("budget_checks", {})
        for b in budgets:
            b_tag = f"{b:.2f}"
            cap_b = RC.budget_cap_bytes(b, union_bytes_ref)
            sel_d1 = RC.select_best_in_budget(d1_entries, cap_b)
            sel_d2 = RC.select_best_in_budget(d2_entries, cap_b)
            out["selections"][b_tag] = {
                "cap_bytes": cap_b,
                "D1_best": sel_d1["chosen_name"], "D1_status": sel_d1["status"],
                "D1_selected_arm_n_miss_cal": sel_d1.get("selected_arm_n_miss_cal"),
                "D2_tuned": sel_d2["chosen_name"], "D2_status": sel_d2["status"],
                "D2_selected_arm_n_miss_cal": sel_d2.get("selected_arm_n_miss_cal"),
            }

            k_mm = f"Espalier_MM_{b_tag}"
            if k_mm not in out["arms"]:
                r_mm = RC.solve_within_afull_budget(
                    lambda cmax: B2.solve_minmax_cpp(U_mat, M_mat, cmax),
                    b, n_union, vec_bytes, union_graph_bytes, graph_per_node, union_bytes_ref,
                    spine, branches_of, vers, lambda sol: eval_cached(sol["segs"], union_bytes_ref),
                )
                out["arms"][k_mm] = r_mm
                RC.atomic_save_json(out_path, out)
            r_mm = out["arms"][k_mm]

            k_wdp = f"Espalier_WDP_{b_tag}"
            if k_wdp not in out["arms"]:
                r_wdp = RC.solve_within_afull_budget(
                    lambda cmax: B2.solve_weighted_dp_grp_cpp(bi, cmax, alpha=0.85),
                    b, n_union, vec_bytes, union_graph_bytes, graph_per_node, union_bytes_ref,
                    spine, branches_of, vers, lambda sol: eval_cached(sol["segs"], union_bytes_ref),
                )
                out["arms"][k_wdp] = r_wdp
                RC.atomic_save_json(out_path, out)
            r_wdp = out["arms"][k_wdp]

            out["budget_checks"][b_tag] = {
                "cap_bytes": cap_b,
                "Espalier_MM_in_budget": bool(r_mm["in_budget"]),
                "Espalier_WDP_in_budget": bool(r_wdp["in_budget"]),
                "all_espalier_in_budget": bool(r_mm["in_budget"] and r_wdp["in_budget"]),
            }
            print(f"  [R1] {k_mm} segs={r_mm['n_segs']} mem={r_mm['mem_ratio']:.5f}x in_b={r_mm['in_budget']} "
                  f"med/Uk={r_mm['summary']['ratio_med']:.3f}x max={r_mm['summary']['ratio_max']:.3f}x "
                  f"digest={r_mm['arm_graph_digest'][:12]}", flush=True)
            print(f"  [R1] {k_wdp} segs={r_wdp['n_segs']} mem={r_wdp['mem_ratio']:.5f}x in_b={r_wdp['in_budget']} "
                  f"med/Uk={r_wdp['summary']['ratio_med']:.3f}x max={r_wdp['summary']['ratio_max']:.3f}x "
                  f"digest={r_wdp['arm_graph_digest'][:12]}", flush=True)

        # 8. Matched spine-only Espalier arms on DAG scopes for apples-to-apples memory & latency
        #    comparison against linear-only external arms (TANNS) over identical indexed population!
        if is_dag_scope and 1.20 in [round(b, 2) for b in budgets]:
            empty_br = {sv: [] for sv in spine}
            bi_sp = B2.compute_branch_inclusive_inputs(spine, empty_br, vers, weights_map=None)
            sp_vec_b = int(len(spine_u)) * dim * 4
            sp_gbytes = int(spine_union_af["graph_bytes"])
            sp_gpn = sp_gbytes / max(1, len(spine_u))

            def eval_spine_only(spans):
                res = RC.eval_arm_in_child(
                    x_npy_path, scope, spans, spine, empty_br, spine_samp,
                    qsplits, gts_full, uk_info, spine_union_bytes_ref, threads=args.threads,
                    n_union_vecs=int(len(spine_u)), graph_cache_dir=graph_cache_dir,
                )
                res["summary"] = RC.summarize_per_version(res["per"], uk_per=uk_info["U_k"])
                res["indexed_population"] = "spine_only"
                res["denominator_used"] = "spine_only"
                res["n_indexed_union_vecs"] = int(len(spine_u))
                return res

            if not _r1_arm_valid("Espalier_MM_1.20_spine", out["arms"].get("Espalier_MM_1.20_spine")):
                out["arms"]["Espalier_MM_1.20_spine"] = RC.solve_within_afull_budget(
                    lambda cmax: B2.solve_minmax_cpp(bi_sp["U_mat"], bi_sp["M_mat"], cmax),
                    1.20, int(len(spine_u)), sp_vec_b, sp_gbytes, sp_gpn, spine_union_bytes_ref,
                    spine, empty_br, vers, lambda sol: eval_spine_only(sol["segs"]),
                )
                RC.atomic_save_json(out_path, out)
            if not _r1_arm_valid("Espalier_WDP_1.20_spine", out["arms"].get("Espalier_WDP_1.20_spine")):
                out["arms"]["Espalier_WDP_1.20_spine"] = RC.solve_within_afull_budget(
                    lambda cmax: B2.solve_weighted_dp_grp_cpp(bi_sp, cmax, alpha=0.85),
                    1.20, int(len(spine_u)), sp_vec_b, sp_gbytes, sp_gpn, spine_union_bytes_ref,
                    spine, empty_br, vers, lambda sol: eval_spine_only(sol["segs"]),
                )
                RC.atomic_save_json(out_path, out)

        assert _r1_all_complete(out), "R1 final validation failed before marking complete!"
        out["complete"] = True
        RC.atomic_save_json(out_path, out)
        print(f"R1_DONE {out_path}", flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
