#!/usr/bin/env python3
"""Partitioning algorithms under the same memory bound: Min-Max, SIEVE's greedy selection (PVLDB'25, Def. 4.7 and 4.8) and
OrpheusDB's LyreSplit (PVLDB'17, Section 4.2). All algorithms see the same candidate ranges and the same versions.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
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
    ap.add_argument("--scope", required=True)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--budget", type=float, default=1.20)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    graph_cache_dir = args.graph_cache_dir or RC.default_graph_cache_dir(args.out_dir)
    os.makedirs(graph_cache_dir, exist_ok=True)

    scope = RC.load_scope_R(args.data_root, args.scope, dim=args.dim)
    scope_tag = RC.safe_fname(scope["name"])
    out_path = os.path.join(args.out_dir, f"r2_{scope_tag}_d{args.dim}.json")

    X, vers, order, samp = scope["X"], scope["vers"], scope["order"], scope["samp"]
    n_union, dim = int(X.shape[0]), int(scope["dim"])
    vec_bytes = n_union * dim * 4
    if "spine" in scope and "branches_of" in scope:
        spine, branches_of = scope["spine"], scope["branches_of"]
    else:
        spine, branches_of, _ = BS.decompose_dag(scope["name"], order, vers)
    n_sp = len(spine)

    bi = B2.compute_branch_inclusive_inputs(spine, branches_of, vers, weights_map=None)
    U_mat, M_mat, u_ms = bi["U_mat"], bi["M_mat"], bi["u_ms"]

    qsplits = RC.get_or_create_qsplits(args.splits_dir, scope, samp)
    gts_full = RC.load_or_compute_gts(scope, samp, RC.gt_cache_dir_R(args.data_root))

    # Reuse the EXACT SAME canonical union denominator & U_k graphs persisted by R1
    union_af = RC.compute_union_denominator(
        scope, threads=args.threads, elem_bytes=4, graph_cache_dir=graph_cache_dir,
    )
    union_bytes_ref = int(union_af["total_bytes"])
    union_graph_bytes = int(union_af["graph_bytes"])
    graph_per_node = union_graph_bytes / max(1, n_union)
    cap_b = RC.budget_cap_bytes(args.budget, union_bytes_ref)

    uk_info = RC.prepare_uk_and_uh(
        scope, samp, qsplits, gts_full, graph_cache_dir,
        threads=args.threads, graph_cache_dir=graph_cache_dir, need_uh=False,
    )

    ref_artifacts = {
        "union_graph_digest": union_af["union_graph_digest"],
        "uk_digests": uk_info["uk_digests"],
    }
    manifest = RC.build_run_manifest(
        "R2", scope, qsplits, samp,
        config={
            "budget": args.budget, "ef_grid": RC.R_EF_GRID,
            "d1_e": RC.D1_E_LIST, "d2_s": RC.D2_S_LIST, "threads": args.threads,
        },
        gts_full=gts_full,
        ref_artifacts=ref_artifacts,
    )
    data_fp = RC.scope_data_fingerprint(scope)
    expected_arms = {"A2_inline", "Espalier_MM", "Espalier_WDP", "SIEVE_greedy", "LyreSplit", "D1_best", "D2_tuned"}

    def _r2_arm_valid(aname: str, row) -> bool:
        return RC.validate_internal_arm_row(
            aname, row, samp, graph_cache_dir=graph_cache_dir, scope=scope,
            spine=spine, branches_of=branches_of, threads=args.threads, data_fp=data_fp,
        )

    out = RC.load_valid_checkpoint(out_path, manifest, no_resume=args.no_resume, invalidate_on_mismatch=True)
    if (out and out.get("complete")
            and expected_arms.issubset(set((out.get("arms") or {}).keys()))
            and isinstance(out.get("r2_check"), dict)
            and all(_r2_arm_valid(a, out["arms"].get(a)) for a in expected_arms)):
        print(f"[R2] SKIP verified complete {out_path}", flush=True)
        return
    if out:
        for ak in list((out.get("arms") or {}).keys()):
            if not _r2_arm_valid(ak, out["arms"].get(ak)):
                print(f"  [R2] Re-running unvalidated checkpoint arm: {ak}", flush=True)
                out["arms"].pop(ak, None)

    t_fit0 = time.perf_counter()
    sieve_cor_info = RC.fit_sieve_cor_exp(scope, samp, qsplits)
    sieve_fit_ms = (time.perf_counter() - t_fit0) * 1e3
    sieve_cor_info["fit_ms"] = round(sieve_fit_ms, 3)
    sieve_cor_info["cor_fit_convention"] = "global_union_query_level_def47_clipped_0.25_1.5"
    sieve_cor = sieve_cor_info["cor_exp"]

    if not out:
        out = {
            "part": "R2",
            "manifest": manifest,
            "scope": scope["name"],
            "dim": dim,
            "budget": args.budget,
            "n_union": n_union,
            "n_versions": len(order),
            "n_spine": n_sp,
            "samp": list(samp),
            "union_matrix_cpp_ms": round(u_ms, 3),
            "union_bytes_ref": union_bytes_ref,
            "union_graph_bytes": union_graph_bytes,
            "union_afull_denom": union_af,
            "sieve_cor_fit": sieve_cor_info,
            "arms": {},
            "complete": False,
        }

    out["U_k"] = uk_info["U_k"]
    out["U_k_summary"] = RC.summarize_per_version(uk_info["U_k"])
    RC.atomic_save_json(out_path, out)

    work_dir = tempfile.mkdtemp(prefix=f"r2_{scope_tag}_d{dim}_")
    x_npy_path, _ = RC.ensure_x_npy(scope, work_dir)

    try:
        span_cache = {}
        for aval in out["arms"].values():
            if isinstance(aval, dict) and "seg_spans" in aval and not aval.get("bf_versions"):
                span_cache[(tuple((int(l), int(r)) for l, r in aval["seg_spans"]), ())] = aval

        def eval_cached(spans, u_ref, bf_versions=None):
            bf_t = tuple(sorted(bf_versions)) if bf_versions else ()
            key = (tuple((int(l), int(r)) for l, r in spans), bf_t)
            if key in span_cache:
                dup = dict(span_cache[key])
                dup["reused_from_identical_segs"] = True
                return dup
            res = RC.eval_arm_in_child(
                x_npy_path, scope, spans, spine, branches_of, samp,
                qsplits, gts_full, uk_info, u_ref, threads=args.threads,
                bf_versions=list(bf_t) if bf_t else None,
                graph_cache_dir=graph_cache_dir,
            )
            res["summary"] = RC.summarize_per_version(res["per"], uk_per=uk_info["U_k"])
            res["bf_versions"] = list(bf_t)
            span_cache[key] = res
            return dict(res)

        if "A2_inline" not in out["arms"]:
            a2 = eval_cached([(0, n_sp - 1)], u_ref=union_bytes_ref)
            out["arms"]["A2_inline"] = a2
            RC.atomic_save_json(out_path, out)

        def solve_arm(arm_key: str, solver_fn, is_byte_budget: bool = False, save_now: bool = True):
            if arm_key in out["arms"] and _r2_arm_valid(arm_key, out["arms"].get(arm_key)):
                return out["arms"][arm_key]
            r = RC.solve_within_afull_budget(
                solver_fn, args.budget, n_union, vec_bytes, union_graph_bytes, graph_per_node,
                union_bytes_ref, spine, branches_of, vers,
                lambda sol: eval_cached(sol["segs"], union_bytes_ref, bf_versions=sol.get("bf_versions")),
                is_byte_budget_solver=is_byte_budget,
            )
            if save_now:
                out["arms"][arm_key] = r
                RC.atomic_save_json(out_path, out)
            print(f"  [R2] {arm_key:14s} segs={r['n_segs']:3d} mem={r['mem_ratio']:.5f}x in_b={r['in_budget']} "
                  f"med/Uk={r['summary']['ratio_med']:.3f}x max/Uk={r['summary']['ratio_max']:.3f}x "
                  f"solver={r['solver']['solver_total_ms']:.2f}ms prep={r['solver'].get('python_prep_ms',0):.2f}ms "
                  f"digest={r['arm_graph_digest'][:12]}", flush=True)
            return r

        # 1. Espalier-MM & Espalier-WDP (branch-inclusive, reusing exact R1 graphs!)
        solve_arm("Espalier_MM", lambda cmax: B2.solve_minmax_cpp(U_mat, M_mat, cmax))
        solve_arm("Espalier_WDP", lambda cmax: B2.solve_weighted_dp_grp_cpp(bi, cmax, alpha=0.85))

        # 2. Faithful SIEVE GreedyRatio (Minor: attach cost_model_validation BEFORE single checkpoint write!)
        if not _r2_arm_valid("SIEVE_greedy", out["arms"].get("SIEVE_greedy")):
            r_sv = solve_arm(
                "SIEVE_greedy",
                lambda b_avail: B2.solve_sieve_greedy_v2_cpp(bi, b_avail, graph_per_node, cor_exp=sieve_cor),
                is_byte_budget=True,
                save_now=False,
            )
            pred_b = int(r_sv["solver"].get("est_graph_vis_bytes", 0))
            real_gv_b = int(r_sv["afull"]["graph_bytes"] + r_sv["afull"]["visibility_bytes"] - r_sv["afull"]["routing_bytes"])
            r_sv["cost_model_validation"] = {
                "cor_fit_convention": sieve_cor_info["cor_fit_convention"],
                "fit_ms": round(sieve_fit_ms, 3),
                "native_solver_ms": round(float(r_sv["solver"]["solver_total_ms"]), 3),
                "python_prep_ms": round(float(r_sv["solver"].get("python_prep_ms", 0.0)), 3),
                "total_solver_plus_fit_ms": round(sieve_fit_ms + float(r_sv["solver"].get("solver_wall_total_ms", r_sv["solver"]["solver_total_ms"])), 3),
                "predicted_graph_vis_bytes": pred_b,
                "realized_graph_vis_bytes": real_gv_b,
                "pred_over_real_ratio": round(pred_b / max(1, real_gv_b), 5),
                "per_span_predicted_bytes": r_sv["solver"].get("per_span_est_bytes", []),
                "per_span_realized_bytes": [
                    int(s["graph_parts"]["graph_bytes"] + s["visibility_bytes"]) for s in r_sv["segs"]
                ],
            }
            out["arms"]["SIEVE_greedy"] = r_sv
            RC.atomic_save_json(out_path, out)

        # 3. Faithful OrpheusDB LyreSplit (Major: provable 145 B/node lower bound + NO truncation;
        #    measure exact A_full bytes in ascending checkout-cost order and keep first feasible plan!)
        if not _r2_arm_valid("LyreSplit", out["arms"].get("LyreSplit")):
            L = B2.lib()
            data_fp = RC.scope_data_fingerprint(scope)
            n_tot_v = len(spine) + sum(len(branches_of.get(sv, [])) for sv in spine)
            rt_b = B2.routing_table_bytes(n_tot_v, multi_version=(n_tot_v > 1))
            avail_gb = max(union_graph_bytes, cap_b - vec_bytes - rt_b)
            # Provable lower bound per HNSW node (M=16): level0 (132 B) + node_meta (9 B) + upper sentinel (4 B) = 145 B/node
            MIN_GRAPH_B_PER_NODE = 145
            c_hi_provable = max(n_union, avail_gb // MIN_GRAPH_B_PER_NODE)
            max_cands_all = max(512, 260 + 2 * n_sp)
            t_ly0 = time.perf_counter()
            cands, ly_ms = B2.solve_lyresplit_candidates_cpp(bi, c_hi_provable, max_cands=max_cands_all)
            ly_wall_ms = (time.perf_counter() - t_ly0) * 1e3

            def _measure_spans_exact_bytes(spans_list) -> int:
                seg_u, r_sp, r_br, _ = RC.route_versions_to_spans(spans_list, spine, branches_of, vers)
                gps, vis_bs = [], []
                try:
                    for s_i, u_gids in enumerate(seg_u):
                        gp, g_gid, _, _ = RC.get_or_build_cached_graph(
                            graph_cache_dir, scope["name"], dim, data_fp, X, u_gids,
                            M=16, efC=128, threads=args.threads,
                        )
                        meta = B2.build_adaptive_meta(r_sp[s_i], r_br[s_i], vers, g_gid)
                        gps.append(gp)
                        vis_bs.append(int(meta["total_meta_bytes"]))
                        B2.free_meta(meta)
                    af_m = B2.account_afull_cpp(n_union, dim, 4, gps, vis_bs, routing_bytes=rt_b)
                    return int(af_m["total_bytes"])
                finally:
                    for gp in gps:
                        L.l3_graph_free(gp)

            chosen_cand = None
            smallest_cand = None
            smallest_b = None
            n_tested = 0
            for cand in cands:
                n_tested += 1
                meas_b = _measure_spans_exact_bytes(cand["segs"])
                if meas_b <= cap_b:
                    chosen_cand = cand
                    break
                if smallest_b is None or meas_b < smallest_b:
                    smallest_b = meas_b
                    smallest_cand = cand
            win_cand = chosen_cand if chosen_cand is not None else smallest_cand
            best_ly = eval_cached(win_cand["segs"], union_bytes_ref)
            best_ly["solver"] = dict(
                win_cand, solver_calls=1, solver_total_ms=round(ly_ms, 4),
                solver_wall_total_ms=round(ly_wall_ms, 4),
                python_prep_ms=round(max(0.0, ly_wall_ms - ly_ms), 4),
                candidates_enumerated=len(cands), candidates_tested=n_tested,
            )
            best_ly["cap_bytes"] = int(cap_b)
            best_ly["in_budget"] = bool(int(best_ly["total_bytes"]) <= cap_b)
            best_ly["budget_exceeded"] = bool(not best_ly["in_budget"])
            best_ly["excess_bytes"] = max(0, int(best_ly["total_bytes"]) - cap_b)
            out["arms"]["LyreSplit"] = best_ly
            RC.atomic_save_json(out_path, out)
            print(f"  [R2] {'LyreSplit':14s} segs={best_ly['n_segs']:3d} mem={best_ly['mem_ratio']:.5f}x "
                  f"in_b={best_ly['in_budget']} tested={n_tested}/{len(cands)} "
                  f"med/Uk={best_ly['summary']['ratio_med']:.3f}x max/Uk={best_ly['summary']['ratio_max']:.3f}x "
                  f"solver={ly_ms:.2f}ms", flush=True)

        # 4. D1_best & D2_tuned (exact integer byte cap + unweighted 3-rep Q_cal mean + recall-qualified!)
        d1_entries = []
        for E in RC.D1_E_LIST:
            k = f"D1_E{E}"
            if E > n_sp:
                out["arms"][k] = {"E": E, "inapplicable": True, "reason": f"E={E} > n_spine={n_sp}"}
                continue
            if k not in out["arms"]:
                r = eval_cached(RC.build_d1_spans(n_sp, E), union_bytes_ref)
                r["E"] = E
                out["arms"][k] = r
                RC.atomic_save_json(out_path, out)
            d1_entries.append((k, out["arms"][k]))
        sel_d1 = RC.select_best_in_budget(d1_entries, cap_b)
        out["D1_best_name"] = sel_d1["chosen_name"]
        out["D1_best_status"] = sel_d1["status"]
        if sel_d1["status"] == "ok":
            out["arms"]["D1_best"] = dict(sel_d1["arm"], chosen_name=sel_d1["chosen_name"], in_budget=True)
        else:
            out["arms"]["D1_best"] = {"status": sel_d1["status"], "in_budget": False, "cap_bytes": cap_b}

        d2_entries = []
        for s_th in RC.D2_S_LIST:
            k = f"D2_s{s_th:.1f}"
            if k not in out["arms"]:
                r = eval_cached(RC.build_d2_spans(bi["grp_union_sets"], bi["grp_min_size"], s_th), union_bytes_ref)
                r["s_thresh"] = s_th
                out["arms"][k] = r
                RC.atomic_save_json(out_path, out)
            d2_entries.append((k, out["arms"][k]))
        sel_d2 = RC.select_best_in_budget(d2_entries, cap_b)
        out["D2_tuned_name"] = sel_d2["chosen_name"]
        out["D2_tuned_status"] = sel_d2["status"]
        if sel_d2["status"] == "ok":
            out["arms"]["D2_tuned"] = dict(sel_d2["arm"], chosen_name=sel_d2["chosen_name"], in_budget=True)
        else:
            out["arms"]["D2_tuned"] = {"status": sel_d2["status"], "in_budget": False, "cap_bytes": cap_b}

        # Pass-criterion check (miss-aware & budget-aware)
        mm_a = out["arms"]["Espalier_MM"]
        sv_a = out["arms"]["SIEVE_greedy"]
        ly_a = out["arms"]["LyreSplit"]
        all_qual = bool(mm_a["summary"]["all_qualified"] and sv_a["summary"]["all_qualified"] and ly_a["summary"]["all_qualified"])
        all_in_b = bool(mm_a["in_budget"] and sv_a["in_budget"] and ly_a["in_budget"])
        mm_max = mm_a["summary"]["ms_max"]
        sv_max = sv_a["summary"]["ms_max"]
        ly_max = ly_a["summary"]["ms_max"]
        out["r2_check"] = {
            "mm_max_ms": mm_max, "sieve_max_ms": sv_max, "lyresplit_max_ms": ly_max,
            "all_qualified": all_qual, "all_in_budget": all_in_b,
            "mm_le_both": bool(all_qual and all_in_b and mm_max <= sv_max and mm_max <= ly_max),
            "mm_le_both_raw": bool(mm_max <= sv_max and mm_max <= ly_max),
        }
        assert all(_r2_arm_valid(a, out["arms"].get(a)) for a in expected_arms), "R2 final validation failed!"
        out["complete"] = True
        RC.atomic_save_json(out_path, out)
        print(f"R2_DONE {out_path} (mm_le_both={out['r2_check']['mm_le_both']})", flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
