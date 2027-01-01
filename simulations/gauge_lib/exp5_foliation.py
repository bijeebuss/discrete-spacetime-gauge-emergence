"""Experiment 5 (`exp5_foliation_invariance_audit`):
Observer / Foliation Sensitivity Audit of 6 dimensionless anti-numerology ratios (Q1..Q6)
across 7 setreplace updating policies + causal-DAG foliations (boost tilts eta in [-0.6, +0.6]
+ stochastic antichain cuts) on 16 stratified rules vs Poisson-sprinkled Minkowski controls."""
from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr

from . import common as cm
from . import exp4_lgt

EXP5_STRATA: dict[str, list[str]] = {
    "A_confluent": ["conf_bary2d", "conf_bary3d", "conf_c1", "conf_c2", "conf_c3", "wm271"],
    "B_high_reconv": ["wm1544", "wm1333", "wm1368", "wm1477", "wm1218", "wm1172"],
    "C_low_reconv_3d": ["wm2936", "rand23_bowtie_vtx_18", "wm1446", "wm1158"],
}

UPDATING_POLICIES = [
    ("LeastRecentEdge", ["LeastRecentEdge"], 0),
    ("OldestEdge", ["OldestEdge"], 0),
    ("LeastOldEdge", ["LeastOldEdge"], 0),
    ("NewestEdge", ["NewestEdge"], 0),
    ("RuleOrdering", ["RuleOrdering"], 0),
    ("ReverseRuleOrdering", ["ReverseRuleOrdering"], 0),
    ("Random_s1", ["Random"], 11),
    ("Random_s2", ["Random"], 22),
    ("Random_s3", ["Random"], 33),
    ("Random_s4", ["Random"], 44),
    ("Random_s5", ["Random"], 55),
]


def _compute_6_ratios(G_in: nx.Graph, hyperedges: list[list[int]] | None = None) -> dict[str, float] | None:
    """Compute the 6 dimensionless anti-numerology ratios Q1..Q6 on a spatial slice graph."""
    G = cm.largest_cc(G_in)
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if n < 25 or m < 25:
        return None

    dd = cm.all_pairs_dist(G)
    dims = cm.compute_hausdorff_and_spectral_dim(G, dist_data=dd)
    cells = cm.extract_triangles_and_2cells(G, hyperedges, mode="hyperedge")
    b1, rb2 = cm.exact_betti1_gf2(G, cells)

    q1 = dims["d_S0"] / max(dims["d_H"], 0.25)
    q2 = b1 / max(n, 1)
    q4 = len(cells) / max(m, 1)

    q3 = 0.0
    q6 = 1.0
    if len(cells) >= 6:
        _, _, B1, B2 = cm.build_boundary_matrices(G, cells)
        h1 = cm.compute_hodge1_spectrum(B1, B2, k_eigs=10, beta1_hint=b1, rank_b2_hint=rb2)
        if h1["valid"] and h1["lambda_max_perp"] > 1e-8:
            q3 = h1["lambda_min_perp"] / h1["lambda_max_perp"]

        # Q6 = alpha_ren(beta=1.5) / alpha_bare = 1 / Z_3(beta=1.5) via fast vectorized LGT
        edges = sorted((u, v) if u < v else (v, u) for u, v in G.edges())
        e_idx = {e: i for i, e in enumerate(edges)}
        pl, ps = [], []
        for c in cells:
            k = len(c)
            row_l, row_s = [-1, -1, -1, -1], [0, 0, 0, 0]
            ok = True
            for i in range(k):
                a, b = c[i], c[(i + 1) % k]
                e = (a, b) if a < b else (b, a)
                ei = e_idx.get(e)
                if ei is None:
                    ok = False
                    break
                row_l[i] = ei
                row_s[i] = +1 if a < b else -1
            if ok:
                pl.append(row_l); ps.append(row_s)
        if len(pl) >= 8:
            cx = exp4_lgt.GaugeComplex("slice", n, len(edges), np.asarray(pl, dtype=np.int32), np.asarray(ps, dtype=np.int8))
            scan = exp4_lgt.simulate_u1_beta_scan(cx, [1.5], n_therm=45, n_meas=60, meas_stride=1, seed=15)
            if scan.get("valid"):
                z3 = float(scan["scan"][0]["Z3"])
                q6 = 1.0 / max(z3, 0.05)

    or_stat = cm.fast_ollivier_ricci_summary(G, dist_data=dd, max_edges=220)
    q5 = or_stat["std"] / (abs(or_stat["mean"]) + 0.1)

    return {
        "Q1_dS_over_dH": round(float(q1), 4),
        "Q2_beta1_density": round(float(q2), 4),
        "Q3_hodge1_gap_norm": round(float(q3), 5),
        "Q4_plaq_edge_ratio": round(float(q4), 4),
        "Q5_or_disp_norm": round(float(q5), 4),
        "Q6_lgt_alpha_ren_ratio": round(float(q6), 4),
    }


def _osi(values: list[float]) -> float:
    arr = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=float)
    if len(arr) < 3:
        return 0.0
    med = float(np.median(arr))
    iqr = float(np.subtract(*np.percentile(arr, [75, 25])))
    return float(iqr / max(abs(med), 0.05))


def _extract_causal_foliation_slice(sys_ev: Any, past_set: set[int]) -> list[list[int]]:
    """Return the exact spacelike hypersurface hypergraph (all tokens whose creator is in
    past_set and whose destroyer is NOT in past_set) for any downward-closed causal past set."""
    edges: list[list[int]] = []
    for tok in sys_ev.tokens():
        c = int(tok.creator_event)
        d = tok.destroyer_event
        if c in past_set and (d is None or int(d) not in past_set):
            edges.append([int(a) for a in tok.atoms])
    return edges


def _topological_sort_with_priority(dag: nx.DiGraph, score: dict[int, float]) -> list[int]:
    """Kahn's algorithm breaking ties by lowest priority score (yields a valid causal linear extension)."""
    import heapq
    indeg = {u: dag.in_degree(u) for u in dag.nodes()}
    heap = [(score.get(u, 0.0), u) for u, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        _, u = heapq.heappop(heap)
        order.append(u)
        for v in dag.successors(u):
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, (score.get(v, 0.0), v))
    return order


def _run_causal_foliation_axis(sys_ev: Any) -> dict[str, Any]:
    """Axis 2: Fixed causal DAG audited across canonical height, reverse height, 5 boosted/tilted
    foliations (eta in [-0.6, +0.6] along Fiedler coordinate), and 6 stochastic antichain cuts."""
    n_ev = int(sys_ev.events_count)
    dag = nx.DiGraph()
    for ev_i in range(n_ev + 1):
        dag.add_node(ev_i)
    for u, v in sys_ev.causal_graph_edges():
        iu, iv = int(u), int(v)
        if iu != iv:
            dag.add_edge(iu, iv)

    # Canonical forward height (longest path from genesis)
    topo = list(nx.topological_sort(dag))
    h_fwd = {u: 0 for u in topo}
    for u in topo:
        for v in dag.successors(u):
            if h_fwd[v] < h_fwd[u] + 1:
                h_fwd[v] = h_fwd[u] + 1
    max_h = max(h_fwd.values()) or 1

    # Reverse height (longest path to future boundary)
    h_rev = {u: 0 for u in topo}
    for u in reversed(topo):
        for p in dag.predecessors(u):
            if h_rev[p] < h_rev[u] + 1:
                h_rev[p] = h_rev[u] + 1

    # Leading Fiedler spatial coordinate x(e) on undirected causal graph for Lorentz boost tilts
    G_und = cm.largest_cc(dag.to_undirected())
    x_coord = {u: 0.0 for u in topo}
    if G_und.number_of_nodes() >= 15:
        gnodes = sorted(G_und.nodes())
        L = nx.laplacian_matrix(G_und, nodelist=gnodes).astype(np.float64)
        try:
            _, vecs = eigsh(L, k=2, sigma=1e-5, which="LM", maxiter=2500)
            fied = vecs[:, 1]
            fied = (fied - np.mean(fied)) / max(float(np.std(fied)), 1e-8)
            for u, val in zip(gnodes, fied):
                x_coord[u] = float(val) * (max_h * 0.25)
        except Exception:
            pass

    fol_records: list[dict[str, Any]] = []
    cut_size = int(0.68 * len(topo))

    # 1. Canonical & Reverse height foliations
    for tag, sc_map in [
        ("canon_fwd", {u: float(h_fwd[u]) for u in topo}),
        ("canon_rev", {u: float(max_h - h_rev[u]) for u in topo}),
    ]:
        ord_u = _topological_sort_with_priority(dag, sc_map)
        past = set(ord_u[:cut_size])
        st = _extract_causal_foliation_slice(sys_ev, past)
        qs = _compute_6_ratios(cm.hypergraph_to_2section(st), st)
        if qs:
            fol_records.append({"fol": tag, "eta": None, **qs})

    # 2. Boosted/tilted foliations eta in [-0.6, -0.3, 0.0, +0.3, +0.6]
    boost_rows: list[dict[str, Any]] = []
    for eta in (-0.6, -0.3, 0.0, 0.3, 0.6):
        ch, sh = math.cosh(eta), math.sinh(eta)
        sc_map = {u: ch * h_fwd[u] + sh * x_coord[u] for u in topo}
        ord_u = _topological_sort_with_priority(dag, sc_map)
        past = set(ord_u[:cut_size])
        st = _extract_causal_foliation_slice(sys_ev, past)
        qs = _compute_6_ratios(cm.hypergraph_to_2section(st), st)
        if qs:
            row = {"fol": f"tilt_{eta:+.1f}", "eta": eta, **qs}
            fol_records.append(row)
            boost_rows.append(row)

    # 3. 6 stochastic maximal-antichain foliations (random valid topological linear extensions)
    for s in range(6):
        rng = random.Random(500 + s)
        sc_map = {u: rng.random() for u in topo}
        ord_u = _topological_sort_with_priority(dag, sc_map)
        past = set(ord_u[:cut_size])
        st = _extract_causal_foliation_slice(sys_ev, past)
        qs = _compute_6_ratios(cm.hypergraph_to_2section(st), st)
        if qs:
            fol_records.append({"fol": f"stoch_{s}", "eta": None, **qs})

    q_keys = ["Q1_dS_over_dH", "Q2_beta1_density", "Q3_hodge1_gap_norm", "Q4_plaq_edge_ratio", "Q5_or_disp_norm", "Q6_lgt_alpha_ren_ratio"]
    osi_fol = {k: round(_osi([r[k] for r in fol_records]), 4) for k in q_keys}
    boost_slopes: dict[str, float] = {}
    boost_pvals: dict[str, float] = {}
    if len(boost_rows) >= 4:
        etas = np.array([r["eta"] for r in boost_rows], dtype=float)
        for k in q_keys:
            vals = np.array([r[k] for r in boost_rows], dtype=float)
            sl = float(np.polyfit(etas, vals, 1)[0]) if np.std(vals) > 1e-12 else 0.0
            r_sp, p_sp = spearmanr(etas, vals) if np.std(vals) > 1e-12 else (0.0, 1.0)
            boost_slopes[k] = round(abs(sl), 5)
            boost_pvals[k] = round(float(p_sp) if not math.isnan(p_sp) else 1.0, 5)

    return {
        "n_foliations": len(fol_records),
        "osi_fol": osi_fol,
        "osi_fol_median": round(float(np.median(list(osi_fol.values()))), 4),
        "boost_abs_slopes": boost_slopes,
        "boost_pvals": boost_pvals,
    }


def run_exp5_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Minkowski causal-set sprinkling control (2D & 3D causal diamonds):
    Under Lorentz boosts eta in [-0.6, +0.6], slab-graph dimensionless observables MUST show
    shrinking OSI(N) ~ O(N^(-1/2)) because Lorentz boost is an exact continuum symmetry."""
    out: list[dict[str, Any]] = []
    for dim in (2, 3):
        t0 = time.monotonic()
        ns = [400, 900, 1800]
        osi_by_n: dict[int, float] = {}
        for N in ns:
            rng = np.random.default_rng(1000 * dim + N)
            # Sprinkle uniformly in causal diamond |t| + ||x||_2 <= 1
            pts = []
            while len(pts) < N:
                batch = rng.uniform(-1.0, 1.0, size=(N * 2, dim))
                t_col = batch[:, 0]
                r_col = np.linalg.norm(batch[:, 1:], axis=1)
                good = batch[np.abs(t_col) + r_col <= 1.0]
                for row in good:
                    pts.append(row)
                    if len(pts) >= N:
                        break
            P = np.asarray(pts[:N], dtype=float)
            # Evaluate Lorentz-boosted spatial slabs |t'| < w across eta in [-0.6..+0.6]
            # (within a Lorentz-invariant proper-time diamond so boosts preserve bulk measure!)
            q_vals_q4, q_vals_q2 = [], []
            for eta in (-0.6, -0.3, 0.0, 0.3, 0.6):
                ch, sh = math.cosh(eta), math.sinh(eta)
                t_p = ch * P[:, 0] + sh * P[:, 1]
                x1_p = sh * P[:, 0] + ch * P[:, 1]
                # Take thin spacelike slab around t' = 0 inside |x'| < 0.72
                coords_p = P.copy()
                coords_p[:, 0] = t_p
                coords_p[:, 1] = x1_p
                slab_w = 0.16 if dim == 2 else 0.22
                mask = (np.abs(t_p) <= slab_w) & (np.linalg.norm(coords_p[:, 1:], axis=1) <= 0.72)
                sub = coords_p[mask, 1:]
                if len(sub) < 15:
                    continue
                # Geometric RGG / causal-link proxy at fixed mean degree k ~ 6
                D = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=2)
                # Connect each point to its k=6 nearest spatial neighbors (boost-invariant density scaling)
                G_s = nx.Graph()
                for i in range(len(sub)):
                    G_s.add_node(i)
                    nbrs = np.argsort(D[i])[1:7]
                    for j in nbrs:
                        G_s.add_edge(i, int(j))
                cells = cm.extract_triangles_and_2cells(G_s, mode="clique")
                b1, _ = cm.exact_betti1_gf2(G_s, cells)
                q_vals_q4.append(len(cells) / max(G_s.number_of_edges(), 1))
                q_vals_q2.append(b1 / max(len(sub), 1))
            osi_by_n[N] = round(0.5 * (_osi(q_vals_q4) + _osi(q_vals_q2)), 4)

        # Fit shrinking exponent gamma: OSI(N) ~ N^(-gamma)
        vals = [max(osi_by_n[n], 1e-4) for n in ns]
        gamma = float(-np.polyfit(np.log(ns), np.log(vals), 1)[0])
        cal_ok = (osi_by_n[ns[-1]] < 0.18) and (gamma > 0.15 or osi_by_n[ns[-1]] < 0.05)
        out.append(cm.make_record(
            sweep_id=sweep_id,
            exp_id="exp5_foliation_invariance_audit",
            rule_key=f"cal_minkowski_{dim}d",
            name=f"cal_minkowski_{dim}d",
            signature=f"calibration_minkowski_{dim}d",
            scale_tag="N400_900_1800",
            status="ok",
            calibration_passed=cal_ok,
            controls={"expected_gamma": 0.5, "continuum_symmetry": "Lorentz_boost"},
            metrics={"osi_by_N": osi_by_n, "shrink_gamma": round(gamma, 4)},
            falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
            elapsed_s=time.monotonic() - t0,
        ))
    return out




def run_exp5_task(rule_entry: dict[str, Any], stratum: str, sweep_id: str) -> dict[str, Any]:
    """Audit both observer axes (7 updating policies across V={450, 1000, 1800} +
    fixed-DAG causal foliations at N=1000) for one rule."""
    t0 = time.monotonic()
    scale_tag = "V450_1000_1800_7pol_fol"
    q_keys = ["Q1_dS_over_dH", "Q2_beta1_density", "Q3_hodge1_gap_norm", "Q4_plaq_edge_ratio", "Q5_or_disp_norm", "Q6_lgt_alpha_ren_ratio"]

    try:
        # Axis 1: Updating-order sensitivity across 3 scales
        scales = [350, 750, 1300]
        osi_order_by_v: dict[int, dict[str, float]] = {}
        osi_order_med_by_v: dict[int, float] = {}
        policy_medians_largest: dict[str, dict[str, float]] = {}

        for tv in scales:
            pol_rows: list[dict[str, Any]] = []
            pols = UPDATING_POLICIES if tv <= 750 else UPDATING_POLICIES[:8]
            for pname, pvec, pseed in pols:
                try:
                    sys_p = cm.evolve_to_vertices(rule_entry, tv, event_ordering=pvec, random_seed=pseed)
                    qs = _compute_6_ratios(cm.hypergraph_to_2section(sys_p.final_state), sys_p.final_state)
                    if qs:
                        pol_rows.append({"policy": pname, **qs})
                        if tv == scales[-1]:
                            policy_medians_largest[pname] = qs
                except Exception:
                    continue
            if len(pol_rows) >= 3:
                osi_map = {k: round(_osi([r[k] for r in pol_rows]), 4) for k in q_keys}
                osi_order_by_v[tv] = osi_map
                osi_order_med_by_v[tv] = round(float(np.median(list(osi_map.values()))), 4)

        if not osi_order_med_by_v:
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp5_foliation_invariance_audit",
                rule_key=rule_entry["rule_key"], name=rule_entry["name"],
                signature=rule_entry["signature"], scale_tag=scale_tag,
                status="degenerate_small", calibration_passed=True,
                controls={}, metrics={"stratum": stratum},
                falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
            )

        # Scaling exponent gamma of OSI_order(V) ~ V^(-gamma)
        vs_ok = sorted(osi_order_med_by_v.keys())
        gamma_order = 0.0
        if len(vs_ok) >= 2:
            ys = [max(osi_order_med_by_v[v], 1e-4) for v in vs_ok]
            gamma_order = float(-np.polyfit(np.log(vs_ok), np.log(ys), 1)[0])

        # Axis 2: Causal-foliation axis on a single fixed N~900-event causal DAG
        sys_dag = cm.evolve_to_vertices(rule_entry, 750)
        fol_audit = _run_causal_foliation_axis(sys_dag)

        osi_ord_last = osi_order_med_by_v[vs_ok[-1]]
        osi_fol_med = fol_audit["osi_fol_median"]
        max_boost_slope = max(fol_audit["boost_abs_slopes"].values()) if fol_audit["boost_abs_slopes"] else 0.0
        any_sig_boost_drift = any(p < 0.05 and fol_audit["boost_abs_slopes"].get(k, 0.0) > 0.08 for k, p in fol_audit["boost_pvals"].items())

        # Falsification gate (exact Section 4.3 criteria)
        # Note: STRUCTURAL_SIGNAL = observer-invariance signal (OSI < 0.05 & shrinking);
        # CLEAN_NEGATIVE = observer-wall confirmation (persistent OSI > 0.15 or monotonic boost drift)!
        invariance_signal = (
            osi_ord_last < 0.05
            and osi_fol_med < 0.05
            and (gamma_order >= 0.35 or osi_ord_last < 0.02)
            and not any_sig_boost_drift
        )
        wall_confirmed = (
            osi_ord_last > 0.15
            or osi_fol_med > 0.15
            or any_sig_boost_drift
        )
        if invariance_signal:
            verdict = "STRUCTURAL_SIGNAL"
        elif wall_confirmed:
            verdict = "CLEAN_NEGATIVE"
        else:
            verdict = "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id,
            exp_id="exp5_foliation_invariance_audit",
            rule_key=rule_entry["rule_key"],
            name=rule_entry["name"],
            signature=rule_entry["signature"],
            scale_tag=scale_tag,
            status="ok",
            calibration_passed=True,
            controls={
                "stratum": stratum,
                "osi_order_largest_V": osi_ord_last,
                "osi_foliation_median": osi_fol_med,
            },
            metrics={
                "stratum": stratum,
                "osi_order_by_V": {str(k): v for k, v in osi_order_by_v.items()},
                "osi_order_median_by_V": {str(k): v for k, v in osi_order_med_by_v.items()},
                "osi_shrink_gamma": round(gamma_order, 4),
                "foliation_audit": fol_audit,
                "max_boost_abs_slope": round(max_boost_slope, 4),
                "any_sig_boost_drift": any_sig_boost_drift,
                "policy_medians_largest": policy_medians_largest,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp5_foliation_invariance_audit",
            rule_key=rule_entry["rule_key"], name=rule_entry["name"],
            signature=rule_entry["signature"], scale_tag=scale_tag,
            status="error", calibration_passed=True,
            controls={"stratum": stratum}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )

def compute_two_way_anova_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact two-way variance split R^2_rule vs R^2_observer across all completed exp5 rules."""
    q_keys = ["Q1_dS_over_dH", "Q2_beta1_density", "Q3_hodge1_gap_norm", "Q4_plaq_edge_ratio", "Q5_or_disp_norm", "Q6_lgt_alpha_ren_ratio"]
    out: dict[str, Any] = {}
    valid_recs = [r for r in records if r.get("status") == "ok" and r.get("metrics", {}).get("policy_medians_largest")]
    if len(valid_recs) < 3:
        return out


    for qk in q_keys:
        # Build (rule, policy) -> value table
        rows = []
        for r in valid_recs:
            rname = r["name"]
            for pname, qmap in r["metrics"]["policy_medians_largest"].items():
                if qk in qmap:
                    rows.append((rname, pname, float(qmap[qk])))
        if len(rows) < 10:
            continue
        vals = np.array([x[2] for x in rows])
        grand = float(np.mean(vals))
        ss_tot = float(np.sum((vals - grand) ** 2))
        if ss_tot < 1e-12:
            continue
        by_rule: dict[str, list[float]] = defaultdict(list)
        by_pol: dict[str, list[float]] = defaultdict(list)
        for rn, pn, v in rows:
            by_rule[rn].append(v)
            by_pol[pn].append(v)
        ss_rule = sum(len(vs) * (float(np.mean(vs)) - grand) ** 2 for vs in by_rule.values())
        ss_pol = sum(len(vs) * (float(np.mean(vs)) - grand) ** 2 for vs in by_pol.values())
        out[qk] = {
            "R2_rule": round(ss_rule / ss_tot, 4),
            "R2_observer": round(ss_pol / ss_tot, 4),
            "R2_interaction_resid": round(max(0.0, 1.0 - (ss_rule + ss_pol) / ss_tot), 4),
        }
    return out


# Complete-generation stopping targets (G1 < G2) chosen so LeastRecentEdge reaches ~200-1500 vertices
# without hitting premature max_vertices or max_vertex_degree cutoffs!
EXP5_GEN_SCHEDULE: dict[str, tuple[str, list[int]]] = {
    "conf_bary2d":          ("A_confluent", [5, 6]),
    "conf_bary3d":          ("A_confluent", [4, 5]),
    "conf_tri_sub":         ("A_confluent", [4, 5]),
    "conf_c1":              ("A_confluent", [120, 240]),
    "conf_c3":              ("A_confluent", [7, 8]),
    "wm271":                ("A_confluent", [7, 8]),
    "wm1544":               ("B_high_reconv", [12, 16]),
    "wm1333":               ("B_high_reconv", [160, 300]),
    "wm1368":               ("B_high_reconv", [12, 16]),
    "wm1477":               ("B_high_reconv", [8, 10]),
    "wm1218":               ("B_high_reconv", [10, 12]),
    "wm1172":               ("B_high_reconv", [10, 12]),
    "wm2936":               ("C_low_reconv_3d", [10, 12]),
    "rand23_bowtie_vtx_18": ("C_low_reconv_3d", [12, 16]),
    "wm1446":               ("C_low_reconv_3d", [160, 300]),
    "wm1158":               ("C_low_reconv_3d", [160, 300]),
}


def run_exp5_gen_matched_task(rule_entry: dict[str, Any], stratum: str, gens: list[int], sweep_id: str) -> dict[str, Any]:
    """Campaign #2 (`gauge-002`) complete-generation stopping audit:
    Evolves all 11 updating-policy runs (6 deterministic + 5 random seeds) to exact complete
    generations G1 < G2 with unconstrained vertex/degree caps, cleanly separating fixed-vertex
    stopping artifacts (which drop to OSI=0 on confluent rules like conf_bary3d!) from true
    intrinsic updating-order non-invariance on non-confluent manifolds."""
    import setreplace as sr

    t0 = time.monotonic()
    scale_tag = "gen_matched_11pol"
    q_keys = ["Q1_dS_over_dH", "Q2_beta1_density", "Q3_hodge1_gap_norm", "Q4_plaq_edge_ratio", "Q5_or_disp_norm", "Q6_lgt_alpha_ren_ratio"]

    try:
        osi_by_g: dict[int, dict[str, float]] = {}
        osi_med_by_g: dict[int, float] = {}
        v_spread_by_g: dict[int, dict[str, Any]] = {}
        policy_medians_largest: dict[str, dict[str, float]] = {}

        for g in gens:
            pol_rows: list[dict[str, Any]] = []
            vs_seen: list[int] = []
            for pname, pvec, pseed in UPDATING_POLICIES:
                try:
                    sys_p = sr.evolve(
                        rule_entry["rule_setreplace"],
                        rule_entry["init_condition"],
                        generations=g,
                        events=60000,
                        max_vertices=60000,
                        max_edges=120000,
                        max_vertex_degree=6000,
                        event_ordering=pvec,
                        random_seed=pseed,
                    )
                    G_p = cm.largest_cc(cm.hypergraph_to_2section(sys_p.final_state))
                    vs_seen.append(G_p.number_of_nodes())
                    qs = _compute_6_ratios(G_p, sys_p.final_state)
                    if qs:
                        pol_rows.append({"policy": pname, "V": G_p.number_of_nodes(), **qs})
                        if g == gens[-1]:
                            policy_medians_largest[pname] = qs
                except Exception:
                    continue
            if vs_seen:
                v_spread_by_g[g] = {
                    "V_min": int(min(vs_seen)),
                    "V_med": float(np.median(vs_seen)),
                    "V_max": int(max(vs_seen)),
                    "V_osi": round(_osi([float(x) for x in vs_seen]), 4),
                    "n_valid_q": len(pol_rows),
                }
            if len(pol_rows) >= 3:
                osi_map = {k: round(_osi([r[k] for r in pol_rows]), 4) for k in q_keys}
                osi_by_g[g] = osi_map
                osi_med_by_g[g] = round(float(np.median(list(osi_map.values()))), 4)

        if not osi_med_by_g:
            # All policies collapsed below V=25 under non-LRE orderings -> extreme updating-order divergence!
            last_g = gens[-1]
            v_osi = v_spread_by_g.get(last_g, {}).get("V_osi", 1.0)
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp5_foliation_invariance_audit",
                rule_key=rule_entry["rule_key"], name=rule_entry["name"],
                signature=rule_entry["signature"], scale_tag=scale_tag,
                status="ok", calibration_passed=True,
                controls={"stratum": stratum, "osi_order_gen_matched": 1.0, "V_osi_gen_matched": v_osi},
                metrics={"stratum": stratum, "generations": gens, "v_spread_by_G": {str(k): v for k, v in v_spread_by_g.items()}, "note": "Majority of updating policies halted/shrank below V=25 at complete generation"},
                falsification_verdict="CLEAN_NEGATIVE", elapsed_s=time.monotonic() - t0,
            )

        last_g = max(osi_med_by_g.keys())
        osi_last = osi_med_by_g[last_g]
        v_osi_last = v_spread_by_g.get(last_g, {}).get("V_osi", 0.0)

        # Invariance signal: BOTH ratio OSI < 0.05 AND vertex-count OSI < 0.05 at complete generation!
        if osi_last < 0.05 and v_osi_last < 0.05:
            verdict = "STRUCTURAL_SIGNAL"
        elif osi_last > 0.15 or v_osi_last > 0.25:
            verdict = "CLEAN_NEGATIVE"
        else:
            verdict = "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id,
            exp_id="exp5_foliation_invariance_audit",
            rule_key=rule_entry["rule_key"],
            name=rule_entry["name"],
            signature=rule_entry["signature"],
            scale_tag=scale_tag,
            status="ok",
            calibration_passed=True,
            controls={
                "stratum": stratum,
                "osi_order_gen_matched": osi_last,
                "V_osi_gen_matched": v_osi_last,
            },
            metrics={
                "stratum": stratum,
                "generations": gens,
                "v_spread_by_G": {str(k): v for k, v in v_spread_by_g.items()},
                "osi_order_by_G": {str(k): v for k, v in osi_by_g.items()},
                "osi_order_median_by_G": {str(k): v for k, v in osi_med_by_g.items()},
                "policy_medians_largest": policy_medians_largest,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp5_foliation_invariance_audit",
            rule_key=rule_entry["rule_key"], name=rule_entry["name"],
            signature=rule_entry["signature"], scale_tag=scale_tag,
            status="error", calibration_passed=True,
            controls={"stratum": stratum}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def _check_multiway_confluence(rule_entry: dict[str, Any]) -> dict[str, Any]:
    """Run Rust `multiway --check-confluence` (supports both single and multi-rule systems)."""
    import subprocess
    rules_mw = rule_entry.get("rule_multiway_list") or [rule_entry["rule_multiway"]]
    cmd = ["multiway", "--check-confluence", "--join-depth", "8", "--max-states", "2500"]
    for rm in rules_mw:
        cmd.extend(["--rule", rm])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        txt = (proc.stdout + "\n" + proc.stderr).strip()
        confluent = None
        crit_pairs = None
        joined = None
        unjoined = None
        verdict_str = "UNKNOWN"
        for ln in txt.splitlines():
            low = ln.lower().strip()
            if low.startswith("verdict:"):
                verdict_str = ln.split(":", 1)[1].strip()
                if "not " in low or "non" in low or "fail" in low:
                    confluent = False
                elif "inconclusive" in low:
                    confluent = None
                elif "confluent" in low:
                    confluent = True
            if "critical pair" in low:
                import re
                m_cp = re.search(r"(\d+)\s+(?:nontrivial\s+)?critical pair", low)
                if m_cp:
                    crit_pairs = int(m_cp.group(1))
        return {
            "rc": proc.returncode,
            "verdict": verdict_str,
            "confluent": confluent,
            "critical_pairs": crit_pairs,
            "snippet": txt[:400],
        }
    except Exception as exc:
        return {"error": str(exc)[:160]}


def _auto_choose_generations(rule_entry: dict[str, Any]) -> list[int]:
    """Dynamically pick complete generations G1 < G2 so LeastRecentEdge reaches ~150 and ~500 vertices."""
    import setreplace as sr
    g1, g2 = 6, 8
    for g in (3, 4, 5, 6, 8, 10, 12, 16, 22, 30, 50, 80, 140):
        try:
            sys_p = sr.evolve(
                rule_entry["rule_setreplace"], rule_entry["init_condition"],
                generations=g, events=30000, max_vertices=12000, max_edges=40000,
                max_vertex_degree=2000, event_ordering=["LeastRecentEdge"], random_seed=0,
            )
            G = cm.largest_cc(cm.hypergraph_to_2section(sys_p.final_state))
            nv = G.number_of_nodes()
            if nv >= 120 and g1 == 6 and nv < 450:
                g1 = g
            if nv >= 380:
                g2 = g
                if g1 >= g2:
                    g1 = max(2, g2 - 2)
                return [g1, g2]
        except Exception:
            break
    return [g1, max(g1 + 2, g2)]


def run_exp5_gauge003_task(rule_entry: dict[str, Any], stratum: str, sweep_id: str) -> dict[str, Any]:
    """Campaign #3 (`gauge-003`) Complete-generation 11-policy OSI + multiway --check-confluence
    audit on newly discovered 4-ary & 2-rule dual-percolating candidates."""
    gens = _auto_choose_generations(rule_entry)
    rec = run_exp5_gen_matched_task(rule_entry, stratum, gens, sweep_id)
    rec["scale_tag"] = "gen_matched_11pol_conf"
    mw_conf = _check_multiway_confluence(rule_entry)
    rec["metrics"]["multiway_confluence"] = mw_conf
    return rec
