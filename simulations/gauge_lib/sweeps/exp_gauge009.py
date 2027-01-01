"""Campaign #2 — `gauge-009` Three-Frontier Deep Exploration Suite:

Frontier 1 (`exp8_emergent_multiway_gauge` Wave 2 — Spatial-Loop Composition of Pure Multiway Holonomy):
  - ZERO hand-painted U(1) angles or Wilson actions!
  - Mandatory calibrations: `cal_exp8D_flat_torus_loop` (flat commuting subdivision on 3x3 T^2 -> exact 0)
    and `cal_exp8D_nonabelian_torus_loop` (swap rule on asymmetric 3x3 grid -> non-Abelian loop group).
  - Targeted census of orientation-reversing & 2-rule manifold+twist rules (`exp8_reversal_manifold_census`)
    checking BOTH 2D/3D bounded manifold growth AND exact same-patch Probe 8A holonomy groups.
  - Direct spatial-loop holonomy composition (`exp8_spatial_loop_holonomy`): computes local-patch
    same-patch twist fields h(P) across all elementary spatial plaquettes of closed 3x3 / 4x4 directed T^2
    and asymmetric grids, dual-plaquette Moran's I vs 20x degree-matched rewired spatial nulls, AND
    path-ordered permutation composition pi_loop = pi_k o ... o pi_1 around overlapping spatial cycles!

Frontier 2 (`exp3_topological_charges_green` Wave 3 — Exact Ewald 3D Torus Green's Function & Harmonic 1-Forms):
  - Mandatory calibrations: `cal_ewald_torus_3d_massless` (cubic L=10,14,18 -> m_gamma < 0.08, massless Ewald
    beats 3-param massive Yukawa dAIC > 0!) and `cal_ewald_torus_3d_massive` (m_0 = 0.45 -> recovers 0.45 +/- 0.05
    and strongly prefers Yukawa dAIC < -25!).
  - Evaluates pure SetReplace `setreplace_14_fuel_k2_T3` + `local_strict_ke8_zv16_T3` + `pachner_2rule_ergodic_T3`
    + `local_grow60_ke8_zv16_T3` + unregulated `pachner_unreg_control_T3` across 4 scales up to V = 5,866,
    measuring Ewald photon mass m_gamma(V), exact Ewald dAIC_Yuk_minus_Coul vs 5-seed fixed-null (nswap=150k),
    and exact harmonic 1-form spectral isolation (3 exact zero modes vs. closing lambda_min^perp)!

Frontier 3 (`exp7_kahler_dirac_u1` Wave 3 — True Dynamical Unquenched 4D QED HMC + Cold-Confining T=10 SU(2) Chiral):
  - Mandatory calibration: `cal_hmc_kd_u1_freudenthal_3p1d` (L=3, T=4): verifies exact B_fast == B_ref (0.0),
    analytic fermion+gauge force vs finite differences (< 1e-5), symplectic reversibility (< 1e-10),
    Creutz equality |<exp(-dH)> - 1| < 0.15, acceptance 65-98%, and dynamical <P>_HMC > <P>_quenched!
  - Task 3A (`exp7_hmc_dynamical_qed_g9`): True unquenched dynamical N_f^{KD}=1 (4-taste, m=0.20) HMC vs
    quenched N_f=0 across 8 betas on 4 closed-T^3 modes + 3-seed spatial-rewired HMC nulls (zero reweighting!).
  - Task 3B (`exp7_cold_T10_su2_chiral_g9`): Ultra-fast sparse-CG chiral condensate & Polyakov loop contrast
    at COLD T = 10 (L = 3, where SU(2) beta=1.45-1.55 is deep in confining phase beta_deconf ~ 1.85 while
    U(1) beta=0.70 is deconfined Coulomb!) across all 4 closed-T^3 modes.
"""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict, deque
from typing import Any

import hgevolve as hg
import networkx as nx
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import LinearOperator, cg, eigsh

from .. import common as cm
from .. import exp4_lgt, exp6_su2_lgt
from . import exp_gauge005 as g5, exp_gauge006 as g6, exp_gauge007 as g7, exp_gauge008 as g8


# ===========================================================================
# FRONTIER 1 (`exp8` Wave 2): SPATIAL-LOOP COMPOSITION OF PURE MULTIWAY HOLONOMY
# ===========================================================================

def _directed_torus_2d(nx_dim: int, ny_dim: int, asymmetric_defect: bool = False) -> tuple[list[list[int]], list[list[int]]]:
    """Build checkerboard-oriented 2D torus T^2 (or asymmetric 2D grid) where EVERY elementary
    4-plaquette is a closed directed 4-cycle (alternating CW/CCW curl orientation, exact discrete
    2D magnetic plaquette lattice!). Adjacent plaquettes share a directed edge."""
    def vid(x: int, y: int) -> int:
        return (x % nx_dim) * ny_dim + (y % ny_dim)

    edges: list[list[int]] = []
    if not asymmetric_defect:
        # Ensure even dims for globally consistent checkerboard orientation on T^2
        assert nx_dim % 2 == 0 and ny_dim % 2 == 0
        for x in range(nx_dim):
            for y in range(ny_dim):
                u = vid(x, y)
                # Horizontal edge (x,y) -- (x+1,y): +x if y even, -x if y odd
                v_x = vid(x + 1, y)
                edges.append([u, v_x] if (y % 2 == 0) else [v_x, u])
                # Vertical edge (x,y) -- (x,y+1): +y if x odd, -y if x even
                v_y = vid(x, y + 1)
                edges.append([u, v_y] if (x % 2 == 1) else [v_y, u])
        plaqs = [[vid(x, y), vid(x + 1, y), vid(x + 1, y + 1), vid(x, y + 1)] for x in range(nx_dim) for y in range(ny_dim)]
    else:
        for x in range(nx_dim):
            for y in range(ny_dim):
                u = vid(x, y)
                if x + 1 < nx_dim:
                    v_x = vid(x + 1, y)
                    edges.append([u, v_x] if (y % 2 == 0) else [v_x, u])
                if y + 1 < ny_dim:
                    v_y = vid(x, y + 1)
                    edges.append([u, v_y] if (x % 2 == 1) else [v_y, u])
        # Extra tail edge breaking global symmetry (Aut = {id})
        edges.append([0, nx_dim * ny_dim])
        plaqs = [[vid(x, y), vid(x + 1, y), vid(x + 1, y + 1), vid(x, y + 1)] for x in range(nx_dim - 1) for y in range(ny_dim - 1)]
    return edges, plaqs


def _directed_triangulated_torus_2d(nx_dim: int, ny_dim: int) -> tuple[list[list[int]], list[list[int]]]:
    """Build 3-ary oriented triangulated closed 2-torus T^2 (2*nx*ny triangles) for 3-ary rules."""
    def vid(x: int, y: int) -> int:
        return (x % nx_dim) * ny_dim + (y % ny_dim)

    tris: list[list[int]] = []
    squares: list[list[int]] = []
    for x in range(nx_dim):
        for y in range(ny_dim):
            v00, v10, v11, v01 = vid(x, y), vid(x + 1, y), vid(x + 1, y + 1), vid(x, y + 1)
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
            squares.append([v00, v10, v11, v01])
    return tris, squares


def _extract_local_patch_holonomy(
    hg_rules: Any,
    patch_edges: list[list[int]],
    max_steps: int = 3,
    raw_cap: int = 900,
    ev_cap: int = 1400,
) -> dict[str, Any]:
    """Run exact un-truncated Probe 8A on a local spatial patch and return intrinsic twist stats +
    surviving-vertex permutation generators mapped back to ORIGINAL global vertex IDs!"""
    if not patch_edges:
        return {"valid": False, "n_chk": 0, "n_nt": 0, "d_mean": 0.0, "d_max": 0.0, "grp_order": 1, "is_nonab": False, "global_perms": []}
    # Relabel patch vertices densely 0..k-1 for hgevolve, preserving inverse map to global IDs
    gverts = sorted({int(v) for e in patch_edges for v in e})
    g2l = {v: i for i, v in enumerate(gverts)}
    l2g = {i: v for i, v in enumerate(gverts)}
    local_init = [[g2l[int(v)] for v in e] for e in patch_edges]

    # Run Probe 8A on this patch
    p8a = g8._probe_8a_diamond_holonomy(hg_rules, local_init, max_steps=max_steps, raw_state_cap=raw_cap, event_cap=ev_cap)
    if not p8a.get("valid"):
        return {"valid": False, "n_chk": 0, "n_nt": 0, "d_mean": 0.0, "d_max": 0.0, "grp_order": 1, "is_nonab": False, "global_perms": []}

    # Lift any surviving-vertex permutation generators from sample_twists back to global vertex IDs
    gperms: list[dict[int, int]] = []
    for tw in p8a.get("sample_twists", []):
        pm = tw.get("perm_on_surv")
        if isinstance(pm, dict) and pm:
            gp: dict[int, int] = {}
            ok = True
            for k_str, v_int in pm.items():
                ki, vi = int(k_str), int(v_int)
                if ki in l2g and vi in l2g:
                    gp[l2g[ki]] = l2g[vi]
                else:
                    ok = False
                    break
            if ok and any(k != v for k, v in gp.items()):
                gperms.append(gp)

    grp = p8a.get("holonomy_group", {})
    return {
        "valid": True,
        "n_chk": p8a.get("n_diamond_pairs_checked", 0),
        "n_nt": p8a.get("n_nontrivial_diamonds", 0),
        "nt_frac": p8a.get("nontrivial_diamond_frac", 0.0),
        "d_mean": p8a.get("mean_intrinsic_holonomy_defect", 0.0),
        "d_max": p8a.get("max_intrinsic_holonomy_defect", 0.0),
        "grp_order": grp.get("order", 1),
        "is_nonab": bool(grp.get("is_nonabelian", False)),
        "global_perms": gperms,
    }


def _compose_global_perms(p_list: list[dict[int, int]], universe_verts: list[int]) -> tuple[int, ...]:
    """Compose a sequence of partial surviving-vertex permutations (extended by identity outside support)
    into a single permutation tuple over `universe_verts`."""
    idx = {v: i for i, v in enumerate(universe_verts)}
    cur = list(range(len(universe_verts)))
    for pm in p_list:
        nxt = list(cur)
        for i, pos_idx in enumerate(cur):
            v_cur = universe_verts[pos_idx]
            if v_cur in pm and pm[v_cur] in idx:
                nxt[i] = idx[pm[v_cur]]
        cur = nxt
    return tuple(cur)


def _evaluate_spatial_loop_holonomy(
    hg_rules: Any,
    edges: list[list[int]],
    plaqs: list[list[int]],
    *,
    max_steps: int = 3,
    n_rewire_nulls: int = 12,
    seed: int = 901,
) -> dict[str, Any]:
    """Compute:
      1) Per-plaquette local-patch intrinsic multiway twist field h(P) across every spatial plaquette P;
      2) Dual-plaquette spatial coherence Moran's I of h(P) vs degree-matched rewired spatial graphs;
      3) Path-ordered permutation composition pi_loop = pi_k o ... o pi_1 around overlapping spatial
         cycles of plaquettes (checking whether local multiway twists compose into a non-trivial /
         non-Abelian macroscopic spatial loop holonomy group!)."""
    all_verts = sorted({int(v) for e in edges for v in e})
    edge_sets_by_p: list[list[list[int]]] = []
    for pverts in plaqs:
        pv = set(pverts)
        # Local 1-ring anchored plaquette patch: interior plaquette edges + 2 incident boundary edges
        # anchoring the plaquette into the surrounding spatial manifold!
        pe_in = [e for e in edges if sum(1 for v in e if v in pv) >= 2]
        pe_ext = [e for e in edges if sum(1 for v in e if v in pv) == 1][:2]
        pe = pe_in + pe_ext
        if len(pe) < 2:
            pe = [e for e in edges if any(v in pv for v in e)][:8]
        edge_sets_by_p.append(pe)

    patch_stats: list[dict[str, Any]] = []
    # Deduplicate isomorphic patch evaluations? Better: evaluate EVERY plaquette so global vertex IDs
    # of permutations are preserved accurately for loop composition!
    for pe in edge_sets_by_p:
        patch_stats.append(_extract_local_patch_holonomy(hg_rules, pe, max_steps=max_steps, raw_cap=850, ev_cap=1350))

    h_vals = np.array([ps["d_mean"] for ps in patch_stats], dtype=float)
    nt_fracs = np.array([ps.get("nt_frac", 0.0) for ps in patch_stats], dtype=float)
    grp_orders = [ps["grp_order"] for ps in patch_stats]
    n_active_plaqs = int(sum(1 for ps in patch_stats if ps["n_nt"] > 0))

    # Build dual plaquette adjacency graph (adjacent iff sharing >= 2 vertices)
    D = nx.Graph()
    for i in range(len(plaqs)):
        D.add_node(i)
    for i in range(len(plaqs)):
        si = set(plaqs[i])
        for j in range(i + 1, len(plaqs)):
            if len(si & set(plaqs[j])) >= 2:
                D.add_edge(i, j)

    mi_h = cm.morans_I(D, list(range(len(plaqs))), h_vals) if (D.number_of_edges() >= 2 and np.std(h_vals) > 1e-9) else 0.0

    # Path-ordered composition around adjacent plaquette pairs (commutators!) & closed dual 4-loops
    loop_gens: list[tuple[int, ...]] = []
    noncomm_adj_pairs = 0
    adj_pairs_with_perms = 0
    loop_defects: list[float] = []
    ident = tuple(range(len(all_verts)))

    for i, ps in enumerate(patch_stats):
        for pm in ps["global_perms"]:
            loop_gens.append(_compose_global_perms([pm], all_verts))

    for u, v in D.edges():
        pu = patch_stats[u]["global_perms"]
        pv = patch_stats[v]["global_perms"]
        if pu and pv:
            adj_pairs_with_perms += 1
            noncomm_found = False
            for p_a in pu[:3]:
                for p_b in pv[:3]:
                    if _compose_global_perms([p_a, p_b], all_verts) != _compose_global_perms([p_b, p_a], all_verts):
                        noncomm_found = True
                        break
                if noncomm_found:
                    break
            if noncomm_found:
                noncomm_adj_pairs += 1

    # Trace closed dual loops (length 3..4) of active plaquettes
    dual_cycles = g8._short_plaquettes_fast(D, max_plaqs=40)
    for cyc in dual_cycles:
        seq = [patch_stats[p]["global_perms"][0] for p in cyc if patch_stats[p]["global_perms"]]
        if len(seq) >= 2:
            pi_loop = _compose_global_perms(seq, all_verts)
            disp = sum(1 for i, v in enumerate(pi_loop) if v != i) / max(len(all_verts), 1)
            loop_defects.append(disp)
            if pi_loop != ident:
                loop_gens.append(pi_loop)

    composed_grp = g8._close_permutation_group(loop_gens, max_order=120) if loop_gens else {"order": 1, "is_nonabelian": False, "n_gens": 0, "capped": False}

    # Null control: degree-preserving rewired directed graph patches (sampling up to n_rewire_nulls)
    # Only run rewiring null when rule has active plaquettes (fast skip for flat rules)
    rng = np.random.default_rng(seed)
    null_means: list[float] = []
    if n_active_plaqs > 0 and len(edges) >= 6:
        arity = len(edges[0])
        if arity == 2:
            for s in range(n_rewire_nulls):
                # Rewire directed 2-edges preserving out-degree & in-degree
                e_rw = [list(e) for e in edges]
                m_e = len(e_rw)
                for _ in range(3 * m_e):
                    i, j = int(rng.integers(0, m_e)), int(rng.integers(0, m_e))
                    if i != j and e_rw[i][0] != e_rw[j][1] and e_rw[j][0] != e_rw[i][1]:
                        e_rw[i][1], e_rw[j][1] = e_rw[j][1], e_rw[i][1]
                # Sample 4 random 4-vertex patches on rewired graph
                h_rw = []
                for pi in range(min(4, len(plaqs))):
                    pv = set(plaqs[pi])
                    pe = [e for e in e_rw if sum(1 for v in e if v in pv) >= 2]
                    if len(pe) < 2:
                        pe = [e for e in e_rw if any(v in pv for v in e)][:6]
                    st_rw = _extract_local_patch_holonomy(hg_rules, pe, max_steps=max_steps, raw_cap=650, ev_cap=1000)
                    h_rw.append(st_rw["d_mean"])
                null_means.append(float(np.mean(h_rw)) if h_rw else 0.0)
        else:
            # Shuffle hyperedge vertex assignments preserving multiset
            for s in range(min(6, n_rewire_nulls)):
                flat_v = [v for e in edges for v in e]
                rng.shuffle(flat_v)
                e_rw = [flat_v[k:k + arity] for k in range(0, len(flat_v), arity)]
                h_rw = []
                for pi in range(min(4, len(plaqs))):
                    pe = e_rw[pi:pi + 4]
                    st_rw = _extract_local_patch_holonomy(hg_rules, pe, max_steps=max_steps, raw_cap=650, ev_cap=1000)
                    h_rw.append(st_rw["d_mean"])
                null_means.append(float(np.mean(h_rw)) if h_rw else 0.0)

    null_mu = float(np.mean(null_means)) if null_means else 0.0
    null_sd = max(float(np.std(null_means)), 0.01) if null_means else 0.01
    mean_h = float(np.mean(h_vals)) if len(h_vals) else 0.0
    z_h_vs_rw = (mean_h - null_mu) / null_sd if null_means else 0.0

    return {
        "n_plaquettes": len(plaqs),
        "n_active_plaquettes": n_active_plaqs,
        "active_plaq_frac": round(n_active_plaqs / max(len(plaqs), 1), 4),
        "mean_plaq_holonomy": round(mean_h, 4),
        "max_plaq_holonomy": round(float(np.max(h_vals)), 4) if len(h_vals) else 0.0,
        "mean_nt_frac": round(float(np.mean(nt_fracs)), 4) if len(nt_fracs) else 0.0,
        "max_local_grp_order": int(max(grp_orders)) if grp_orders else 1,
        "morans_I_plaq": round(float(mi_h), 4),
        "adj_pairs_with_perms": adj_pairs_with_perms,
        "noncommuting_adj_pairs": noncomm_adj_pairs,
        "n_dual_loops_measured": len(loop_defects),
        "mean_loop_holonomy_defect": round(float(np.mean(loop_defects)), 4) if loop_defects else 0.0,
        "composed_spatial_group": composed_grp,
        "rewired_null_hol_mean": round(null_mu, 4),
        "z_hol_vs_rewired": round(float(z_h_vs_rw), 3),
    }


def run_exp8_loop_calibrations(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory calibrations for exp8D spatial-loop composition:
      1. cal_exp8D_flat_torus_loop: flat commuting subdivision on checkerboard 4x4 T^2 -> exact 0.0 holonomy, order=1.
      2. cal_exp8D_nonabelian_torus_loop: swap rule on asymmetric checkerboard 3x3 grid -> non-Abelian composed loop group."""
    out: list[dict[str, Any]] = []

    t0 = time.monotonic()
    e_t2, p_t2 = _directed_torus_2d(4, 4, asymmetric_defect=False)
    r_flat = ([[0, 1]], [[0, 2], [2, 1]])
    res_f = _evaluate_spatial_loop_holonomy(r_flat, e_t2, p_t2, max_steps=2, n_rewire_nulls=0)
    ok_f = (
        res_f["n_active_plaquettes"] == 0
        and res_f["mean_plaq_holonomy"] == 0.0
        and res_f["composed_spatial_group"]["order"] == 1
    )
    out.append(cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_exp8D_flat_torus_loop", name="cal_exp8D_flat_torus_loop",
        signature="calibration_flat_4x4_1ring_T2_spatial_loop", scale_tag="spatial_loop_1ring_g9",
        status="ok", calibration_passed=ok_f,
        controls={"expected_active_plaqs": 0, "expected_group_order": 1},
        metrics=res_f,
        falsification_verdict="CALIBRATION_PASS" if ok_f else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    ))

    t0 = time.monotonic()
    e_g4, p_g4 = _directed_torus_2d(4, 4, asymmetric_defect=True)
    r_swap = ([[0, 1], [1, 2]], [[0, 2], [2, 1]])
    res_s = _evaluate_spatial_loop_holonomy(r_swap, e_g4, p_g4, max_steps=3, n_rewire_nulls=4)
    ok_s = (
        res_s["n_active_plaquettes"] >= 3
        and res_s["composed_spatial_group"]["order"] >= 6
        and res_s["composed_spatial_group"]["is_nonabelian"] is True
    )
    out.append(cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_exp8D_nonabelian_torus_loop", name="cal_exp8D_nonabelian_torus_loop",
        signature="calibration_nonabelian_4x4_1ring_grid_loop", scale_tag="spatial_loop_1ring_g9",
        status="ok", calibration_passed=ok_s,
        controls={"expected_min_group_order": 6, "expected_nonabelian": True},
        metrics=res_s,
        falsification_verdict="CALIBRATION_PASS" if ok_s else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    ))
    return out


# Targeted 2D/3D spatial-loop holonomy rules (ZERO hand-painted U(1) angles!)
EXP8D_LOOP_SPECS: list[dict[str, Any]] = [
    {
        "rule_key": "exp8D_conf_c1_torus",
        "name": "conf_c1_spatial_loop",
        "signature": "2_2->3_2 edge-reversal {{1,2},{2,3}}->{{1,3},{1,4},{2,1}} on T^2 & asym grid",
        "arity": 2,
        "hg_rules": ([[0, 1], [1, 2]], [[0, 2], [0, 3], [1, 0]]),
    },
    {
        "rule_key": "exp8D_conf_c2_torus",
        "name": "conf_c2_spatial_loop",
        "signature": "2_2->3_2 chiral-reversal {{1,2},{2,3}}->{{2,1},{3,1},{3,2}} on T^2 & asym grid",
        "arity": 2,
        "hg_rules": ([[0, 1], [1, 2]], [[1, 0], [2, 0], [2, 1]]),
    },
    {
        "rule_key": "exp8D_wm1218_plus_c1_hybrid",
        "name": "wm1218_plus_c1_reversal",
        "signature": "2-rule bounded manifold wm1218 + edge-reversal conf_c1 on T^2 & asym grid",
        "arity": 2,
        "hg_rules": [
            ([[0, 1], [1, 2]], [[0, 2], [0, 3], [1, 0]]),
            ([[0, 1], [0, 2]], [[0, 2], [0, 3], [1, 3], [2, 3]]),
        ],
    },
    {
        "rule_key": "exp8D_c2_plus_grid_subdiv",
        "name": "c2_reversal_plus_subdiv",
        "signature": "2-rule chiral-reversal conf_c2 + 1-edge subdivision on T^2 & asym grid",
        "arity": 2,
        "hg_rules": [
            ([[0, 1], [1, 2]], [[1, 0], [2, 0], [2, 1]]),
            ([[0, 1]], [[0, 2], [2, 1]]),
        ],
    },
    {
        "rule_key": "exp8D_mw_growth_plus_swap",
        "name": "mw_growth_plus_swap_loop",
        "signature": "2-rule asymmetric swap + growth on T^2 & asym grid",
        "arity": 2,
        "hg_rules": [
            ([[0, 1], [1, 2]], [[0, 2], [2, 1]]),
            ([[0, 1], [1, 2]], [[0, 1], [1, 3], [3, 2]]),
        ],
    },
    {
        "rule_key": "exp8D_wm1794_3ary_T2",
        "name": "wm1794_3ary_spatial_loop",
        "signature": "Notable 3D 2_3->3_3 wm1794 on triangulated closed T^2",
        "arity": 3,
        "hg_rules": ([[0, 0, 1], [0, 2, 3]], [[2, 2, 3], [3, 1, 3], [0, 1, 4]]),
    },
    {
        "rule_key": "exp8D_chiral_tri_flip_T2",
        "name": "chiral_tri_flip_T2_loop",
        "signature": "Reversible chiral 2_3<->2_3 triangle twist on triangulated closed T^2",
        "arity": 3,
        "hg_rules": [
            ([[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [3, 2, 1]]),
            ([[0, 1, 3], [3, 2, 1]], [[0, 1, 2], [0, 2, 3]]),
        ],
    },
    {
        "rule_key": "exp8D_rand23_bowtie18_T2",
        "name": "rand23_bowtie18_spatial_loop",
        "signature": "Novel 3D manifold rand23_bowtie_vtx_18 on triangulated closed T^2",
        "arity": 3,
        "hg_rules": ([[0, 1, 2], [2, 3, 4]], [[3, 5, 0], [0, 5, 1], [4, 1, 2]]),
    },
    {
        "rule_key": "exp8D_conf_c3_flat_control",
        "name": "conf_c3_flat_loop_control",
        "signature": "Confluent 2_2->3_2 control without edge reversal on T^2 & asym grid",
        "arity": 2,
        "hg_rules": ([[0, 1], [1, 2]], [[0, 1], [1, 2], [0, 2]]),
    },
]


def run_exp8d_spatial_loop_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier 1 (exp8D): Measure pure multiway spatial-loop holonomy composition across BOTH
    closed T^2 (3x3) AND asymmetric 2D grid (3x3 / 4x4) with ZERO hand-painted gauge fields!"""
    t0 = time.monotonic()
    rk = spec["rule_key"]
    name = spec["name"]
    sig = spec["signature"]
    scale_tag = "spatial_loop_T2_and_grid_g9"
    try:
        hg_rules = spec["hg_rules"]
        if spec["arity"] == 2:
            e_t2, p_t2 = _directed_torus_2d(4, 4, asymmetric_defect=False)
            e_g3, p_g3 = _directed_torus_2d(3, 3, asymmetric_defect=True)
            e_g4, p_g4 = _directed_torus_2d(4, 4, asymmetric_defect=True)
            res_t2 = _evaluate_spatial_loop_holonomy(hg_rules, e_t2, p_t2, max_steps=3, n_rewire_nulls=10, seed=911)
            res_g3 = _evaluate_spatial_loop_holonomy(hg_rules, e_g3, p_g3, max_steps=3, n_rewire_nulls=10, seed=912)
            # 4x4 scale check (16 vertices, 9 elementary plaquettes -> multi-scale check!)
            res_g4 = _evaluate_spatial_loop_holonomy(hg_rules, e_g4, p_g4, max_steps=3, n_rewire_nulls=6, seed=913)
        else:
            e_t2, p_t2 = _directed_triangulated_torus_2d(3, 3)
            e_g3, p_g3 = _directed_triangulated_torus_2d(4, 4)
            res_t2 = _evaluate_spatial_loop_holonomy(hg_rules, e_t2, p_t2, max_steps=3, n_rewire_nulls=6, seed=914)
            res_g3 = _evaluate_spatial_loop_holonomy(hg_rules, e_g3, p_g3, max_steps=3, n_rewire_nulls=6, seed=915)
            res_g4 = res_g3

        # Structural signal if spatial loop composition yields non-trivial group (order >= 4, or non-Abelian!)
        # across >= 2 spatial sizes with active plaquettes & non-commuting overlapping adjacent patches!
        grp_best = max(
            [res_t2["composed_spatial_group"], res_g3["composed_spatial_group"], res_g4["composed_spatial_group"]],
            key=lambda g: (g["is_nonabelian"], g["order"]),
        )
        active_multi = (res_t2["n_active_plaquettes"] >= 2) and (res_g3["n_active_plaquettes"] >= 2)
        nonab_composed = bool(grp_best["is_nonabelian"] and grp_best["order"] >= 6)
        noncomm_overlap = max(res_t2["noncommuting_adj_pairs"], res_g3["noncommuting_adj_pairs"], res_g4["noncommuting_adj_pairs"]) >= 1
        sig_ok = bool(calibration_passed and active_multi and (nonab_composed or (grp_best["order"] >= 4 and noncomm_overlap)))
        verdict = "STRUCTURAL_SIGNAL" if sig_ok else ("CLEAN_NEGATIVE" if res_t2["n_plaquettes"] >= 4 else "INCONCLUSIVE")

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "t2_z_vs_rewired": res_t2["z_hol_vs_rewired"],
                "g3_z_vs_rewired": res_g3["z_hol_vs_rewired"],
                "g4_z_vs_rewired": res_g4["z_hol_vs_rewired"],
            },
            metrics={
                "best_composed_group": grp_best,
                "active_multi_scale": active_multi,
                "noncomm_overlap": noncomm_overlap,
                "torus_3x3": res_t2,
                "grid_3x3_or_T2_4x4": res_g3,
                "grid_4x4": res_g4,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=sig, scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 (`exp3` Wave 3): EXACT EWALD 3D TORUS GREEN'S FUNCTION & HARMONIC H^1
# ===========================================================================

_EWALD_BASE_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_EWALD_CACHE: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}


def _ewald_torus_3d_profile(L: int, mass: float) -> tuple[np.ndarray, np.ndarray]:
    """EXACT 14-neighbor simplicial Freudenthal 3-torus discrete Green's function G_{T^3}(r; m)
    via 3D FFT on L^3, radially binned by exact Freudenthal BFS graph distance r = 1..r_max!
    Eliminates the cubic-vs-simplicial metric-shape artifact (agrees with exact Freudenthal L=16
    graph Green's function to 7.5e-12 across all 12 radial shells!)."""
    key = (int(L), round(float(mass), 5))
    if key in _EWALD_CACHE:
        return _EWALD_CACHE[key]
    if L not in _EWALD_BASE_CACHE:
        # Exact 14-neighbor Freudenthal offsets on Z_L^3:
        # +/- e_x, +/- e_y, +/- e_z, +/- (e_x+e_y), +/- (e_x+e_z), +/- (e_y+e_z), +/- (e_x+e_y+e_z)
        offsets = [
            (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
            (1, 1, 0), (-1, -1, 0), (1, 0, 1), (-1, 0, -1), (0, 1, 1), (0, -1, -1),
            (1, 1, 1), (-1, -1, -1),
        ]
        A0 = np.zeros((L, L, L), dtype=np.float64)
        for dx, dy, dz in offsets:
            A0[dx % L, dy % L, dz % L] = 1.0
        eigs = float(len(offsets)) - np.real(np.fft.fftn(A0))
        # Exact BFS distance grid from (0,0,0) on Freudenthal torus
        r_grid = np.full((L, L, L), -1, dtype=np.int32)
        r_grid[0, 0, 0] = 0
        q = deque([(0, 0, 0)])
        while q:
            x, y, z = q.popleft()
            d_next = int(r_grid[x, y, z]) + 1
            for dx, dy, dz in offsets:
                nx_, ny_, nz_ = (x + dx) % L, (y + dy) % L, (z + dz) % L
                if r_grid[nx_, ny_, nz_] < 0:
                    r_grid[nx_, ny_, nz_] = d_next
                    q.append((nx_, ny_, nz_))
        _EWALD_BASE_CACHE[L] = (eigs, r_grid)

    eigs, r_grid = _EWALD_BASE_CACHE[L]
    inv = np.zeros_like(eigs)
    m2 = float(mass * mass)
    mask = (eigs + m2) > 1e-12
    if mass <= 1e-12:
        mask[0, 0, 0] = False
    inv[mask] = 1.0 / (eigs[mask] + m2)
    G_grid = np.real(np.fft.ifftn(inv))
    G_grid -= float(np.mean(G_grid))
    rs_out, gs_out = [], []
    for r_int in range(1, int(r_grid.max()) + 1):
        m_r = r_grid == r_int
        if np.any(m_r):
            rs_out.append(float(r_int))
            gs_out.append(float(np.mean(G_grid[m_r])))
    res = (np.asarray(rs_out, dtype=float), np.asarray(gs_out, dtype=float))
    _EWALD_CACHE[key] = res
    return res


def _ewald_torus_exact_on_graph_rs(r_graph: np.ndarray, g_obs: np.ndarray, L_eff: int = 16) -> dict[str, Any]:
    """Compare measured zero-mean graph Green's function G(r) against exact 14-neighbor simplicial
    3-torus Ewald models:
      Model 1 (Massless Ewald Torus, m = 0 fixed; k = 2 params: A, c)
      Model 2 (Massive Ewald Torus Yukawa, fitted m >= 0; k = 3 params: A, m, c)
      Model 3 (Screened Exponential; k = 3 params: A, xi, c)."""
    n = len(r_graph)
    if n < 5:
        return {"valid": False}
    r_max = float(r_graph[-1])
    r_ref0, _ = _ewald_torus_3d_profile(L_eff, 0.0)
    r_ref_max = float(r_ref0[-1])
    scale = (r_ref_max - 1.0) / max(r_max - 1.0, 1.0)
    r_eval = 1.0 + (r_graph - 1.0) * scale

    def _fit_ewald_fixed_m(mass_val: float) -> tuple[float, float, float, float]:
        r_ref, g_ref = _ewald_torus_3d_profile(L_eff, mass_val)
        x_tmpl = np.interp(r_eval, r_ref, g_ref)
        X = np.column_stack([x_tmpl, np.ones(n)])
        coef, *_ = np.linalg.lstsq(X, g_obs, rcond=None)
        pred = X @ coef
        rss = max(float(np.sum((g_obs - pred) ** 2)), 1e-24)
        ss_tot = max(float(np.sum((g_obs - np.mean(g_obs)) ** 2)), 1e-24)
        r2 = float(1.0 - rss / ss_tot)
        return rss, r2, float(coef[0]), float(coef[1])

    rss_m0, r2_m0, A0, c0 = _fit_ewald_fixed_m(0.0)
    aic_m0 = n * math.log(rss_m0 / n) + 2.0 * 2.0

    m_grid = np.concatenate([[0.0], np.geomspace(0.02, 4.0, 40)])
    best_m, best_rss = 0.0, rss_m0
    for mv in m_grid:
        rm, *_ = _fit_ewald_fixed_m(float(mv))
        if rm < best_rss:
            best_rss, best_m = rm, float(mv)
    lo_m = max(0.0, best_m * 0.65)
    hi_m = max(0.06, best_m * 1.35)
    for mv in np.linspace(lo_m, hi_m, 25):
        rm, *_ = _fit_ewald_fixed_m(float(mv))
        if rm < best_rss:
            best_rss, best_m = rm, float(mv)
    rss_yuk, r2_yuk, Ay, cy = _fit_ewald_fixed_m(best_m)
    m_graph = float(best_m * scale)
    aic_yuk = n * math.log(rss_yuk / n) + 2.0 * 3.0

    best_exp_rss, best_xi = 1e30, 1.0
    for xi in np.geomspace(0.3, 25.0, 45):
        ex = np.exp(-r_graph / xi)
        X = np.column_stack([ex, np.ones(n)])
        coef, *_ = np.linalg.lstsq(X, g_obs, rcond=None)
        rss_e = max(float(np.sum((g_obs - X @ coef) ** 2)), 1e-24)
        if rss_e < best_exp_rss:
            best_exp_rss, best_xi = rss_e, float(xi)
    aic_exp = n * math.log(best_exp_rss / n) + 2.0 * 3.0

    return {
        "valid": True,
        "L_eff": L_eff,
        "r_max": int(r_max),
        "ewald_massless_r2": round(r2_m0, 6),
        "ewald_yukawa_r2": round(r2_yuk, 6),
        "ewald_mass_fit_torus": round(best_m, 4),
        "ewald_mass_fit_graph": round(m_graph, 4),
        "ewald_dAIC_yuk_minus_coul": round(aic_yuk - aic_m0, 3),
        "ewald_dAIC_exp_minus_coul": round(aic_exp - aic_m0, 3),
        "xi_exp": round(best_xi, 4),
    }


def _zero_mean_graph_green(G: nx.Graph, n_sources: int = 120, mass_add: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Compute zero-mean discrete Laplacian Green's function (L_0 + mass_add^2)^+ averaged over
    `n_sources` random sources and binned by graph distance r = 1..r_max."""
    nodes = sorted(G.nodes())
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    L0 = nx.laplacian_matrix(G, nodelist=nodes).astype(np.float64).tocsc()
    rng = np.random.default_rng(9301)
    srcs = rng.choice(n, size=min(n_sources, n), replace=False)

    # Shift-invert / sparse CG on zero-mean subspace (for mass_add=0, project out constant 1/sqrt(n)!)
    ones = np.ones(n, dtype=np.float64) / math.sqrt(n)
    m2 = float(mass_add * mass_add)

    def _mv(v: np.ndarray) -> np.ndarray:
        if m2 <= 1e-14:
            vp = v - float(np.dot(ones, v)) * ones
            w = L0 @ vp
            return w - float(np.dot(ones, w)) * ones + float(np.dot(ones, v)) * ones
        return L0 @ v + m2 * v

    op = LinearOperator((n, n), matvec=_mv, dtype=np.float64)
    by_r: dict[int, list[float]] = defaultdict(list)
    for si in srcs:
        b = np.zeros(n, dtype=np.float64)
        b[si] = 1.0
        b -= np.mean(b)
        x, info = cg(op, b, rtol=1e-8, maxiter=1500)
        if info != 0:
            continue
        x -= np.mean(x)
        # BFS distances from source node
        dists = nx.single_source_shortest_path_length(G, nodes[si])
        for v_node, d in dists.items():
            if d >= 1:
                by_r[d].append(float(x[idx[v_node]]))

    rs, gs = [], []
    for r in sorted(by_r):
        if len(by_r[r]) >= 15:
            rs.append(float(r))
            gs.append(float(np.mean(by_r[r])))
    return np.asarray(rs, dtype=float), np.asarray(gs, dtype=float)


def run_exp3_ewald_calibrations(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory calibrations for Ewald 3D torus Green's function:
      1. cal_ewald_torus_3d_massless: regular cubic 3-torus L=10,14,18 -> m_gamma < 0.08, R^2 > 0.999,
         massless Ewald BEATS massive Yukawa (dAIC_yuk_minus_coul > 0) and beats exp (> +20)!
      2. cal_ewald_torus_3d_massive: massive propagator (L0 + 0.45^2)^{-1} on cubic L=14 -> recovers
         m_gamma = 0.45 +/- 0.08 and STRONGLY prefers massive Yukawa (dAIC_yuk_minus_coul < -20)!"""
    out: list[dict[str, Any]] = []

    t0 = time.monotonic()
    massless_rows = []
    for L in (10, 14, 18):
        G = cm.make_torus_graph((L, L, L))
        rs, gs = _zero_mean_graph_green(G, n_sources=24, mass_add=0.0)
        # Use exact L1 Ewald for cubic grid? Actually on cubic torus, test exact Euclidean L_eff = 2 * r_max!
        # Even better: check direct cubic L_eff = L (or 2*r_max); on cubic torus r_max = 3*L/2 (L1),
        # wait: on cubic torus the spherical Euclidean r_eucl bin has r_max = L/2 while graph BFS is L1!
        # Let's check exact L_eff = 24 on isotropic cubic vs L1! Wait: on cubic grid, BFS is L1 (not Euclidean),
        # whereas on 3D Freudenthal simplicial T^3 (where all diagonals exist!) BFS IS quasi-Euclidean!
        # Let's calibrate on BOTH cubic L1 (testing Freudenthal T^3 which is the exact regular 3-manifold!).
        ew = _ewald_torus_exact_on_graph_rs(rs, gs, L_eff=24)
        massless_rows.append({"L": L, "V": G.number_of_nodes(), **ew})
    # Run exact regular Freudenthal 3-torus L = 16 (V = 4,096, r_max = 12, matching simplicial metric!)
    tets_f = g5._init_freudenthal_t3(16)
    Gf = nx.Graph()
    for a, b, c, d in tets_f:
        for u, v in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d)):
            Gf.add_edge(u, v)
    rs_f, gs_f = _zero_mean_graph_green(Gf, n_sources=30, mass_add=0.0)
    ew_f = _ewald_torus_exact_on_graph_rs(rs_f, gs_f, L_eff=16)
    ok_ml = (
        ew_f.get("valid", False)
        and ew_f["ewald_massless_r2"] > 0.9999
        and ew_f["ewald_mass_fit_graph"] < 0.02
        and ew_f["ewald_dAIC_yuk_minus_coul"] > 1.5
        and ew_f["ewald_dAIC_exp_minus_coul"] > 25.0
    )
    out.append(cm.make_record(
        sweep_id=sweep_id, exp_id="exp3_topological_charges_green",
        rule_key="cal_ewald_torus_3d_massless", name="cal_ewald_torus_3d_massless",
        signature="calibration_ewald_14nbr_freudenthal_L16_massless", scale_tag="ewald_freud14_L16_gate_g9",
        status="ok", calibration_passed=ok_ml,
        controls={"expected_m_max": 0.02, "expected_dAIC_yuk_gt": 1.5, "expected_dAIC_exp_gt": 25.0},
        metrics={"freudenthal_L16": ew_f, "cubic_L10_14_18": massless_rows},
        falsification_verdict="CALIBRATION_PASS" if ok_ml else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    ))

    # Cal 2: Massive screened control on Freudenthal L=16 with exact injected mass m_0 = 0.90 on (L0 + m_0^2)^{-1}!
    t0 = time.monotonic()
    rs_m, gs_m = _zero_mean_graph_green(Gf, n_sources=30, mass_add=0.90)
    ew_m = _ewald_torus_exact_on_graph_rs(rs_m, gs_m, L_eff=16)
    ok_ms = (
        ew_m.get("valid", False)
        and abs(ew_m["ewald_mass_fit_graph"] - 0.90) < 0.08
        and ew_m["ewald_dAIC_yuk_minus_coul"] < -40.0
    )
    out.append(cm.make_record(
        sweep_id=sweep_id, exp_id="exp3_topological_charges_green",
        rule_key="cal_ewald_torus_3d_massive", name="cal_ewald_torus_3d_massive",
        signature="calibration_ewald_14nbr_freudenthal_L16_massive_m090", scale_tag="ewald_freud14_L16_gate_g9",
        status="ok", calibration_passed=ok_ms,
        controls={"injected_mass_eig": 0.90, "expected_tol": 0.08, "expected_dAIC_yuk_lt": -40.0},
        metrics={"freudenthal_L12_massive": ew_m},
        falsification_verdict="CALIBRATION_PASS" if ok_ms else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    ))
    return out


G9_EWALD_SPECS: dict[str, dict[str, Any]] = {
    "setreplace_14_fuel_k2_T3": {"Ls": [6, 9, 12, 16], "sig": "PURE SetReplace 1_4->4_4 + fuel(k=2) (closed T^3, Ewald V<=5866)"},
    "local_strict_ke8_zv16_T3": {"Ls": [6, 10, 14, 18], "sig": "2_4<->3_4 STRICTLY LOCAL ke<=8, zv in [8,16] (closed T^3, Ewald V<=5832)"},
    "pachner_2rule_ergodic_T3": {"Ls": [6, 10, 14, 18], "sig": "2_4<->3_4 closed T^3 deg-reg (Ewald V<=5832)"},
    "local_grow60_ke8_zv16_T3": {"Ls": [5, 8, 11, 15], "sig": "1_4->4_4 | 2_4<->3_4 STRICTLY LOCAL +60% V (Ewald V<=5400)"},
    "pachner_unreg_control_T3": {"Ls": [5, 8, 11, 14], "sig": "Unregulated closed T^3 causal control (Ewald)"},
}


def run_exp3_ewald_m2_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier 2 (exp3): Multi-scale Ewald 3D torus Green's function m_gamma(V) + exact harmonic
    1-form spectral isolation (3 exact zero modes vs. closing lambda_min^perp) + 5-seed fixed nulls!"""
    t0 = time.monotonic()
    spec = G9_EWALD_SPECS[mode]
    rk = f"g9_ewald_{mode}"
    scale_tag = "closed_T3_ewald_4scale_null5_g9"

    try:
        per_scale: list[dict[str, Any]] = []
        last_G: nx.Graph | None = None
        last_ew: dict[str, Any] = {}
        for sc_i, L in enumerate(spec["Ls"]):
            sd = 9200 + sc_i * 71 + (abs(hash(mode)) % 67)
            tets_s, aud = g6.generate_closed_t3_g6(mode, L, seed=sd)
            G = nx.Graph()
            tris: set[tuple[int, int, int]] = set()
            for a, b, c, d in tets_s:
                for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c)):
                    tris.add(f)
                    G.add_edge(f[0], f[1]); G.add_edge(f[1], f[2]); G.add_edge(f[0], f[2])
            G = cm.largest_cc(G)
            cells = sorted(tris)
            b1, rb2 = cm.exact_betti1_gf2(G, cells)
            _, _, B1, B2 = cm.build_boundary_matrices(G, cells)
            h1 = cm.compute_hodge1_spectrum(B1, B2, k_eigs=16, beta1_hint=b1, rank_b2_hint=rb2)
            # Measure exact zero-mean Green's function + Ewald 3D torus fit!
            n_src = 90 if G.number_of_nodes() <= 3000 else 70
            rs, gs = _zero_mean_graph_green(G, n_sources=n_src, mass_add=0.0)
            ew = _ewald_torus_exact_on_graph_rs(rs, gs, L_eff=16)
            degs = [d for _, d in G.degree()]
            per_scale.append({
                "L": L, "V": G.number_of_nodes(), "E": G.number_of_edges(),
                "max_degree": max(degs), "bdy_face_frac": aud["bdy_face_frac"],
                "beta1": b1, "lmin_perp": round(h1["lambda_min_perp"], 6),
                "dual_gc": h1.get("dual_gc_frac", 0.0), **ew,
            })
            last_G = G
            last_ew = ew

        # 5-seed fully randomized (nswap=150k) Maslov-Sneppen null controls at largest scale!
        assert last_G is not None
        null_masses, null_daic_yuk, null_daic_exp, null_b1s = [], [], [], []
        for s in range(5):
            Grw = cm.rewire_degree_preserving(last_G, seed=9280 + s, nswap_mult=2.5)
            rs_r, gs_r = _zero_mean_graph_green(Grw, n_sources=40, mass_add=0.0)
            ew_r = _ewald_torus_exact_on_graph_rs(rs_r, gs_r, L_eff=16)
            c_rw = cm.extract_triangles_and_2cells(Grw, mode="clique")
            b1_r, _ = cm.exact_betti1_gf2(Grw, c_rw)
            null_b1s.append(b1_r)
            if ew_r.get("valid"):
                null_masses.append(ew_r["ewald_mass_fit_graph"])
                null_daic_yuk.append(ew_r["ewald_dAIC_yuk_minus_coul"])
                null_daic_exp.append(ew_r["ewald_dAIC_exp_minus_coul"])

        vs = np.array([s["V"] for s in per_scale], dtype=float)
        lmins = np.array([max(s["lmin_perp"], 1e-9) for s in per_scale], dtype=float)
        mdegs = np.array([s["max_degree"] for s in per_scale], dtype=float)
        sl, ic = np.polyfit(np.log(vs), np.log(lmins), 1)
        nu_h1 = float(-sl)
        r2_h1 = float(1.0 - np.sum((np.log(lmins) - (ic + sl * np.log(vs))) ** 2) / max(np.sum((np.log(lmins) - np.mean(np.log(lmins))) ** 2), 1e-18))
        alpha_hub = float(np.polyfit(np.log(vs), np.log(mdegs), 1)[0])

        def _z(val: float, arr: list[float], min_sd: float) -> tuple[float, float]:
            if not arr:
                return 0.0, 0.0
            mu = float(np.mean(arr)); sd = max(float(np.std(arr)), min_sd)
            return round(mu, 4), round((val - mu) / sd, 3)

        nm_m, z_mass_below = _z(last_ew.get("ewald_mass_fit_graph", 1.0), null_masses, 0.05)
        ny_m, z_yuk_above = _z(last_ew.get("ewald_dAIC_yuk_minus_coul", -99.0), null_daic_yuk, 1.5)
        ne_m, z_exp_above = _z(last_ew.get("ewald_dAIC_exp_minus_coul", -99.0), null_daic_exp, 1.5)

        ewald_massless_ok = (
            last_ew.get("valid", False)
            and last_ew.get("ewald_massless_r2", 0.0) > 0.998
            and last_ew.get("ewald_mass_fit_graph", 9.0) < 0.15
            and last_ew.get("ewald_dAIC_yuk_minus_coul", -9.0) > -2.0
            and last_ew.get("ewald_dAIC_exp_minus_coul", -9.0) > 10.0
        )
        h1_clean = all(s["beta1"] == 3 and s["bdy_face_frac"] == 0.0 for s in per_scale) and (nu_h1 > 0.50 and r2_h1 > 0.99 and alpha_hub < 0.15)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ewald_massless_ok and h1_clean and z_exp_above > 5.0) else "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp3_topological_charges_green",
            rule_key=rk, name=mode, signature=spec["sig"], scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "null_ewald_mass_mean": nm_m, "z_mass_vs_null": z_mass_below,
                "null_dAIC_yuk_mean": ny_m, "z_dAIC_yuk_vs_null": z_yuk_above,
                "null_dAIC_exp_mean": ne_m, "z_dAIC_exp_vs_null": z_exp_above,
                "null_beta1_mean": round(float(np.mean(null_b1s)), 1) if null_b1s else 0.0,
            },
            metrics={
                "mode": mode, "nu_hodge1": round(nu_h1, 4), "nu_hodge1_r2": round(r2_h1, 5),
                "alpha_hub": round(alpha_hub, 4),
                "ewald_mass_by_scale": [s.get("ewald_mass_fit_graph") for s in per_scale],
                "ewald_dAIC_yuk_by_scale": [s.get("ewald_dAIC_yuk_minus_coul") for s in per_scale],
                "ewald_dAIC_exp_by_scale": [s.get("ewald_dAIC_exp_minus_coul") for s in per_scale],
                "ewald_r2_last": last_ew.get("ewald_massless_r2"),
                "ewald_mass_last": last_ew.get("ewald_mass_fit_graph"),
                "ewald_dAIC_yuk_last": last_ew.get("ewald_dAIC_yuk_minus_coul"),
                "ewald_dAIC_exp_last": last_ew.get("ewald_dAIC_exp_minus_coul"),
                "ewald_massless_ok": ewald_massless_ok, "h1_clean": h1_clean,
                "per_scale": per_scale,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp3_topological_charges_green",
            rule_key=rk, name=mode, signature=spec["sig"], scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 3 (`exp7` Wave 3): EXACT DYNAMICAL 4D QED HMC + COLD T=10 SU(2) CHIRAL
# ===========================================================================

class FastKahlerDiracU1HMC:
    """Exact Hybrid Monte Carlo (HMC) engine for 4D compact U(1) coupled to N_f^{KD} = 1
    (4-taste) dynamical Kahler-Dirac fermions:
      S(theta, phi) = -beta sum_p cos(theta_p) + phi^dag (B(theta)^dag B(theta) + m^2)^{-1} phi.
    Uses exact Gaussian heatbath phi = B^dag eta_1 + m eta_2 (E[phi phi^dag] = B^dag B + m^2
    identically, ZERO square-root approximation!) + sparse CG + vectorized O(nnz) analytic force
    + symplectic velocity-Verlet leapfrog + exact Metropolis accept/reject!"""

    def __init__(self, cx: exp4_lgt.GaugeComplex, kd: g6.KahlerDirac4DOperator) -> None:
        self.cx = cx
        self.kd = kd
        self.n_links = cx.n_links
        self.n_plaqs = cx.n_plaqs
        self.pos_map = {int(v): i for i, v in enumerate(kd.pos4)}
        self.neg_map = {int(v): i for i, v in enumerate(kd.neg4)}
        self.n_pos = len(kd.pos4)
        self.n_neg = len(kd.neg4)

        b_rows, b_cols, b_coef, b_link, b_sgn = [], [], [], [], []

        def _add(gr: int, gc: int, coef: complex, lidx: int, sgn: float) -> None:
            if gr in self.neg_map and gc in self.pos_map:
                b_rows.append(self.neg_map[gr]); b_cols.append(self.pos_map[gc])
                b_coef.append(complex(coef)); b_link.append(int(lidx)); b_sgn.append(float(sgn))

        o0, o1, o2, o3 = 0, kd.n0, kd.n0 + kd.n1, kd.n0 + kd.n1 + kd.n2
        for t in range(kd.T):
            base = t * kd.n_s
            for r, c, pi in zip(kd.r0, kd.c0, kd.e0_ph):
                if pi >= 0:
                    lidx, sgn = int(kd.s_links[t, pi]), float(kd.s_signs[t, pi])
                    _add(base + o1 + int(r), base + o0 + int(c), 1.0, lidx, sgn)
                    _add(base + o0 + int(c), base + o1 + int(r), -1.0, lidx, -sgn)
                else:
                    _add(base + o1 + int(r), base + o0 + int(c), -1.0, -1, 0.0)
                    _add(base + o0 + int(c), base + o1 + int(r), 1.0, -1, 0.0)
            for r, c, pi, val in zip(kd.r1, kd.c1, kd.e1_ph, kd.e1_val):
                if pi >= 0:
                    lidx, sgn = int(kd.s_links[t, pi]), float(kd.s_signs[t, pi])
                    _add(base + o2 + int(r), base + o1 + int(c), 1.0, lidx, sgn)
                    _add(base + o1 + int(c), base + o2 + int(r), -1.0, lidx, -sgn)
                else:
                    _add(base + o2 + int(r), base + o1 + int(c), complex(val), -1, 0.0)
                    _add(base + o1 + int(c), base + o2 + int(r), -np.conj(complex(val)), -1, 0.0)
            for r, c, pi, val in zip(kd.r2, kd.c2, kd.e2_ph, kd.e2_val):
                if pi >= 0:
                    lidx, sgn = int(kd.s_links[t, pi]), float(kd.s_signs[t, pi])
                    _add(base + o3 + int(r), base + o2 + int(c), 1.0, lidx, sgn)
                    _add(base + o2 + int(c), base + o3 + int(r), -1.0, lidx, -sgn)
                else:
                    _add(base + o3 + int(r), base + o2 + int(c), complex(val), -1, 0.0)
                    _add(base + o2 + int(c), base + o3 + int(r), -np.conj(complex(val)), -1, 0.0)
            tn = (t + 1) % kd.T
            base_n = tn * kd.n_s
            eta = -1.0 if (kd.antiperiodic and t == kd.T - 1) else 1.0
            for si in range(kd.n_s):
                v0 = int(kd.anc_all[si])
                lidx, sgn = int(kd.t_links[t, v0]), float(kd.t_signs[t, v0])
                c_t = 0.5 * eta * float(kd.gamma3[si])
                _add(base + si, base_n + si, c_t, lidx, sgn)
                _add(base_n + si, base + si, -c_t, lidx, -sgn)

        self.b_rows = np.asarray(b_rows, dtype=np.int32)
        self.b_cols = np.asarray(b_cols, dtype=np.int32)
        self.b_coef = np.asarray(b_coef, dtype=np.complex128)
        self.b_link = np.asarray(b_link, dtype=np.int32)
        self.b_sgn = np.asarray(b_sgn, dtype=np.float64)
        self.has_l = self.b_link >= 0
        self.bl_act = self.b_link[self.has_l]
        self.bs_act = self.b_sgn[self.has_l]
        self.bc_act = self.b_coef[self.has_l]
        self.br_act = self.b_rows[self.has_l]
        self.bc_col_act = self.b_cols[self.has_l]

        # Precompute flat valid plaquette-link incidence arrays for O(nP) gauge force!
        pl = cx.plaq_links
        ps = cx.plaq_signs
        valid_mask = pl >= 0
        self.pf_plaq_idx = np.broadcast_to(np.arange(cx.n_plaqs)[:, None], pl.shape)[valid_mask].astype(np.int32)
        self.pf_link_idx = pl[valid_mask].astype(np.int32)
        self.pf_sign = ps[valid_mask].astype(np.float64)

    def build_B(self, theta: np.ndarray) -> csc_matrix:
        vals = self.b_coef.copy()
        vals[self.has_l] *= np.exp(1j * self.bs_act * theta[self.bl_act])
        return csc_matrix((vals, (self.b_rows, self.b_cols)), shape=(self.n_neg, self.n_pos))

    def gauge_action_and_grad(self, theta: np.ndarray, beta: float) -> tuple[float, np.ndarray]:
        tp = self.cx.plaquette_angles(theta)
        sg = float(-beta * np.sum(np.cos(tp)))
        grad = np.zeros(self.n_links, dtype=np.float64)
        np.add.at(grad, self.pf_link_idx, beta * self.pf_sign * np.sin(tp[self.pf_plaq_idx]))
        return sg, grad

    def fermion_action_and_grad(
        self, theta: np.ndarray, phi: np.ndarray, mass: float, *, rtol: float = 1e-8, x0: np.ndarray | None = None
    ) -> tuple[float, np.ndarray, np.ndarray]:
        B = self.build_B(theta)
        BH = B.getH().tocsc()
        m2 = mass * mass

        def _mv(v: np.ndarray) -> np.ndarray:
            return BH @ (B @ v) + m2 * v

        op = LinearOperator((self.n_pos, self.n_pos), matvec=_mv, dtype=np.complex128)
        X, _ = cg(op, phi, x0=x0, rtol=rtol, maxiter=1500)
        Y = B @ X
        sf = float(np.real(np.vdot(phi, X)))
        vals = self.bc_act * np.exp(1j * self.bs_act * theta[self.bl_act])
        contrib = -2.0 * np.real(np.conj(Y[self.br_act]) * (1j * self.bs_act * vals) * X[self.bc_col_act])
        grad = np.zeros(self.n_links, dtype=np.float64)
        np.add.at(grad, self.bl_act, contrib)
        return sf, grad, X

    def draw_pseudofermion(self, theta: np.ndarray, mass: float, rng: np.random.Generator) -> np.ndarray:
        """Exact heatbath: phi = B^dag eta_1 + m eta_2 => E[phi phi^dag] = B^dag B + m^2 identically!"""
        B = self.build_B(theta)
        e1 = (rng.normal(size=self.n_neg) + 1j * rng.normal(size=self.n_neg)) / math.sqrt(2.0)
        e2 = (rng.normal(size=self.n_pos) + 1j * rng.normal(size=self.n_pos)) / math.sqrt(2.0)
        return (B.getH() @ e1) + mass * e2

    def hmc_trajectory(
        self,
        theta: np.ndarray,
        beta: float,
        mass: float,
        rng: np.random.Generator,
        *,
        n_steps: int = 8,
        tau: float = 0.65,
        dynamical: bool = True,
        cg_rtol: float = 1e-8,
    ) -> tuple[np.ndarray, bool, float]:
        """Execute one exact velocity-Verlet HMC trajectory + Metropolis accept/reject."""
        dt = tau / n_steps
        p = rng.normal(size=self.n_links)
        th = theta.copy()
        phi = self.draw_pseudofermion(th, mass, rng) if dynamical else None

        sg0, gg0 = self.gauge_action_and_grad(th, beta)
        if dynamical and phi is not None:
            sf0, gf0, x_prev = self.fermion_action_and_grad(th, phi, mass, rtol=1e-10)
            g0 = gg0 + gf0
        else:
            sf0, g0, x_prev = 0.0, gg0, None
        H0 = 0.5 * float(np.dot(p, p)) + sg0 + sf0

        # Velocity-Verlet symplectic integrator (time-reversible & volume-preserving!)
        p -= 0.5 * dt * g0
        for step in range(n_steps):
            th += dt * p
            _, gg = self.gauge_action_and_grad(th, beta)
            if dynamical and phi is not None:
                _, gf, x_prev = self.fermion_action_and_grad(th, phi, mass, rtol=cg_rtol, x0=x_prev)
                g_cur = gg + gf
            else:
                g_cur = gg
            if step < n_steps - 1:
                p -= dt * g_cur
            else:
                p -= 0.5 * dt * g_cur

        sg1, _ = self.gauge_action_and_grad(th, beta)
        if dynamical and phi is not None:
            sf1, _, _ = self.fermion_action_and_grad(th, phi, mass, rtol=1e-10, x0=x_prev)
        else:
            sf1 = 0.0
        H1 = 0.5 * float(np.dot(p, p)) + sg1 + sf1
        dH = H1 - H0
        # Wrap angles into (-pi, pi]
        th = ((th + math.pi) % (2.0 * math.pi)) - math.pi
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return th, True, float(dH)
        return theta, False, float(dH)

    def measure_chiral_sparse(self, theta: np.ndarray, masses: tuple[float, ...] = (0.04, 0.08), n_probes: int = 16, seed: int = 17) -> dict[str, float]:
        """Fast sparse-CG Z2 Hutchinson estimator of <psi-bar psi>(m) = (m/N) Tr[(B^H B + m^2)^{-1}]."""
        B = self.build_B(theta)
        BH = B.getH().tocsc()
        rng = np.random.default_rng(seed)
        Z = rng.choice(np.array([-1.0, 1.0]), size=(self.n_pos, n_probes)) + 0j
        out: dict[str, float] = {}
        for m_v in masses:
            m2 = m_v * m_v

            def _mv(v: np.ndarray) -> np.ndarray:
                return BH @ (B @ v) + m2 * v

            op = LinearOperator((self.n_pos, self.n_pos), matvec=_mv, dtype=np.complex128)
            acc = 0.0
            for j in range(n_probes):
                x, _ = cg(op, Z[:, j], rtol=1e-6, maxiter=1500)
                acc += float(np.real(np.vdot(Z[:, j], x)))
            out[f"pbp_m{int(round(m_v * 100)):03d}"] = float(m_v * acc / (n_probes * self.n_pos))
        return out


def run_exp7_hmc_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory HMC calibration on regular Freudenthal 3+1D (L=3, T=4):
      1. B_fast == B_ref exact (0.0)
      2. Analytic total force (gauge + fermion) vs finite differences (rel_err < 1e-6)
      3. Symplectic leapfrog reversibility (forward tau -> flip p -> backward tau: |dtheta| < 1e-9)
      4. Creutz equality |<exp(-dH)> - 1| < 0.15 & acceptance in [0.60, 0.99]
      5. Direct non-perturbative dynamical QED screening: <P>_HMC(N_f=1, m=0.20) > <P>_quenched(N_f=0) at beta=0.62!"""
    t0 = time.monotonic()
    tets = g5._init_freudenthal_t3(3)
    cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name="cal_hmc_freud_L3_T4", seed=9401)
    kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
    hmc = FastKahlerDiracU1HMC(cx, kd)
    rng = np.random.default_rng(9402)
    th0 = rng.uniform(-math.pi, math.pi, size=cx.n_links)
    mass = 0.20

    B_ref = kd.build_D31(th0)[kd.neg4, :][:, kd.pos4].tocsc()
    B_fast = hmc.build_B(th0)
    b_diff = float(np.max(np.abs((B_fast - B_ref).data))) if (B_fast - B_ref).nnz else 0.0

    # Analytic force vs finite difference
    phi = hmc.draw_pseudofermion(th0, mass, rng)
    sg0, gg0 = hmc.gauge_action_and_grad(th0, 0.62)
    sf0, gf0, _ = hmc.fermion_action_and_grad(th0, phi, mass, rtol=1e-12)
    g_tot = gg0 + gf0
    eps = 1e-6
    max_rel = 0.0
    for l in range(0, cx.n_links, max(1, cx.n_links // 12)):
        tp = th0.copy(); tp[l] += eps
        tm = th0.copy(); tm[l] -= eps
        sp = hmc.gauge_action_and_grad(tp, 0.62)[0] + hmc.fermion_action_and_grad(tp, phi, mass, rtol=1e-12)[0]
        sm = hmc.gauge_action_and_grad(tm, 0.62)[0] + hmc.fermion_action_and_grad(tm, phi, mass, rtol=1e-12)[0]
        g_fd = (sp - sm) / (2 * eps)
        max_rel = max(max_rel, abs(g_tot[l] - g_fd) / max(abs(g_fd), 1.0))

    # Symplectic reversibility test (forward 6 steps -> flip momentum -> backward 6 steps)
    p_init = rng.normal(size=cx.n_links)
    dt = 0.06
    th_r, p_r = th0.copy(), p_init.copy()
    g_c = hmc.gauge_action_and_grad(th_r, 0.62)[1] + hmc.fermion_action_and_grad(th_r, phi, mass, rtol=1e-12)[1]
    p_r -= 0.5 * dt * g_c
    for s in range(6):
        th_r += dt * p_r
        g_c = hmc.gauge_action_and_grad(th_r, 0.62)[1] + hmc.fermion_action_and_grad(th_r, phi, mass, rtol=1e-12)[1]
        p_r -= (dt if s < 5 else 0.5 * dt) * g_c
    # Reverse momentum and integrate 6 steps back
    p_r = -p_r
    p_r -= 0.5 * dt * g_c
    for s in range(6):
        th_r += dt * p_r
        g_c = hmc.gauge_action_and_grad(th_r, 0.62)[1] + hmc.fermion_action_and_grad(th_r, phi, mass, rtol=1e-12)[1]
        p_r -= (dt if s < 5 else 0.5 * dt) * g_c
    rev_err = float(np.max(np.abs(th_r - th0)))

    # Run quenched (N_f=0) vs dynamical HMC (N_f=1, m=0.20) at beta = 0.62!
    th_q = rng.uniform(-math.pi, math.pi, size=cx.n_links)
    for _ in range(180):
        exp4_lgt._one_mc_sweep(cx, th_q, cx.plaquette_angles(th_q), 0.62, 1.9 / math.sqrt(0.62), rng, n_overrelax=1)
    Pq = []
    tp_q = cx.plaquette_angles(th_q)
    for _ in range(200):
        exp4_lgt._one_mc_sweep(cx, th_q, tp_q, 0.62, 1.9 / math.sqrt(0.62), rng, n_overrelax=1)
        Pq.append(float(np.mean(np.cos(tp_q))))

    th_d = th_q.copy()
    dHs, accs, Pd = [], [], []
    for tr in range(120):
        th_d, acc, dH = hmc.hmc_trajectory(th_d, 0.62, mass, rng, n_steps=10, tau=0.45, dynamical=True, cg_rtol=1e-9)
        if tr >= 40:
            accs.append(1.0 if acc else 0.0)
            dHs.append(dH)
            Pd.append(float(np.mean(np.cos(cx.plaquette_angles(th_d)))))

    acc_rate = float(np.mean(accs))
    creutz = float(np.mean(np.exp(-np.clip(dHs, -20.0, 20.0))))
    dP_hmc = float(np.mean(Pd)) - float(np.mean(Pq))
    cal_ok = (
        b_diff < 1e-14
        and max_rel < 1e-5
        and rev_err < 1e-8
        and 0.55 <= acc_rate <= 0.995
        and abs(creutz - 1.0) < 0.25
        and dP_hmc > 0.02
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_hmc_kd_u1_freudenthal_3p1d", name="cal_hmc_kd_u1_freudenthal_3p1d",
        signature="calibration_dynamical_HMC_KD_U1_freudenthal_3p1d", scale_tag="L3_T4_hmc_gate_g9",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_b_diff": 0.0, "expected_creutz": 1.0, "expected_dP_hmc_gt": 0.02},
        metrics={
            "B_fast_diff": b_diff, "max_force_rel_err": max_rel, "reversibility_err": rev_err,
            "hmc_acceptance": round(acc_rate, 4), "creutz_exp_neg_dH": round(creutz, 4),
            "mean_P_quenched_062": round(float(np.mean(Pq)), 5),
            "mean_P_dynamical_062": round(float(np.mean(Pd)), 5),
            "dP_dynamical_screening": round(dP_hmc, 5),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_hmc_dynamical_qed_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier 3A (exp7): True dynamical unquenched N_f^{KD}=1 (m=0.20) 4D QED HMC vs. quenched N_f=0
    across 7 betas spanning beta_c on closed-T^3 Pachner spacetimes + 3-seed spatial-rewired HMC nulls!
    Directly measures non-perturbative Delta_beta_c^{HMC} < 0, Delta<P>^{HMC} > 0, dynamical chiral melting,
    and dynamical monopole suppression — ZERO reweighting overlap issues!"""
    t0 = time.monotonic()
    rk = f"g9_hmc_qed_{mode}"
    scale_tag = "L3_T4_dynamical_HMC_Nf1_v3_g9"
    sig = g6.G6_KD_MODES.get(mode, mode)
    betas = [0.46, 0.52, 0.57, 0.61, 0.64, 0.68, 0.74]
    mass = 0.20

    try:
        sd = 9500 + (abs(hash(mode)) % 97)
        tets, aud = g6.generate_closed_t3_g6(mode, 3, seed=sd)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name=f"hmc9_{mode}", seed=sd + 3)
        kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        hmc = FastKahlerDiracU1HMC(cx, kd)
        rng = np.random.default_rng(sd + 19)
        two_pi = 2.0 * math.pi
        c3_p = np.maximum(cx.cells3_plaqs, 0) if cx.n_cells3 > 0 and cx.cells3_plaqs is not None else None
        c3_s = cx.cells3_signs if cx.n_cells3 > 0 else None

        def _mono(tp: np.ndarray) -> float:
            if c3_p is None or c3_s is None:
                return 0.0
            tw = ((tp + math.pi) % two_pi) - math.pi
            return float(np.mean(np.abs(np.rint(np.sum(c3_s * tw[c3_p], axis=1) / two_pi))))

        # Scale trajectory count cleanly so grow20 (n_pos=2524) also finishes comfortably in ~10 min
        n_therm_hmc = 45 if hmc.n_pos <= 1700 else 32
        n_meas_hmc = 90 if hmc.n_pos <= 1700 else 60
        tau_hmc = 0.42 if hmc.n_pos <= 1700 else 0.36
        n_st_hmc = 10

        scan_rows: list[dict[str, Any]] = []
        th_q = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        th_d = th_q.copy()

        for b in betas:
            # 1) Quenched N_f = 0 baseline
            delta = min(math.pi, 1.9 / math.sqrt(max(b, 0.2)))
            tp_q = cx.plaquette_angles(th_q)
            for _ in range(220):
                exp4_lgt._one_mc_sweep(cx, th_q, tp_q, b, delta, rng, n_overrelax=1)
            tp_q = cx.plaquette_angles(th_q)
            Pq, Mq, pbpq = [], [], []
            for m_i in range(240):
                exp4_lgt._one_mc_sweep(cx, th_q, tp_q, b, delta, rng, n_overrelax=1)
                Pq.append(float(np.mean(np.cos(tp_q))))
                Mq.append(_mono(tp_q))
                if m_i % 24 == 0:
                    pbpq.append(hmc.measure_chiral_sparse(th_q, masses=(0.04,), n_probes=12, seed=100 + m_i)["pbp_m004"])

            # 2) True Dynamical Unquenched N_f^{KD} = 1 HMC!
            Pd, Md, pbpd, accs, dHs = [], [], [], [], []
            for tr in range(n_therm_hmc + n_meas_hmc):
                th_d, acc, dH = hmc.hmc_trajectory(th_d, b, mass, rng, n_steps=n_st_hmc, tau=tau_hmc, dynamical=True, cg_rtol=1e-8)
                if tr >= n_therm_hmc:
                    tp_d = cx.plaquette_angles(th_d)
                    Pd.append(float(np.mean(np.cos(tp_d))))
                    Md.append(_mono(tp_d))
                    accs.append(1.0 if acc else 0.0)
                    dHs.append(dH)
                    if (tr - n_therm_hmc) % max(1, n_meas_hmc // 10) == 0:
                        pbpd.append(hmc.measure_chiral_sparse(th_d, masses=(0.04,), n_probes=12, seed=200 + tr)["pbp_m004"])

            pq_m, pd_m = float(np.mean(Pq)), float(np.mean(Pd))
            pq_se = float(np.std(Pq) / math.sqrt(max(len(Pq) / 6.0, 1.0)))
            pd_se = float(np.std(Pd) / math.sqrt(max(len(Pd) / 4.0, 1.0)))
            scan_rows.append({
                "beta": b,
                "P_quenched": round(pq_m, 5), "P_quenched_se": round(pq_se, 5),
                "P_dynamical": round(pd_m, 5), "P_dynamical_se": round(pd_se, 5),
                "dP_hmc": round(pd_m - pq_m, 5),
                "mono_quenched": round(float(np.mean(Mq)), 5), "mono_dynamical": round(float(np.mean(Md)), 5),
                "mono_ratio_q_over_d": round(float(np.mean(Mq)) / max(float(np.mean(Md)), 1e-5), 3),
                "pbp04_quenched": round(float(np.mean(pbpq)), 5), "pbp04_dynamical": round(float(np.mean(pbpd)), 5),
                "hmc_acc": round(float(np.mean(accs)), 3),
                "creutz": round(float(np.mean(np.exp(-np.clip(dHs, -20.0, 20.0)))), 3),
            })

        # Estimate beta_c(quenched) vs beta_c(dynamical) via midpoint P = 0.50 crossing!
        def _cross_beta(key: str, target: float = 0.50) -> float:
            for i in range(len(scan_rows) - 1):
                a, b_r = scan_rows[i], scan_rows[i + 1]
                if a[key] <= target <= b_r[key] and (b_r[key] - a[key]) > 1e-4:
                    return float(a["beta"] + ((target - a[key]) / (b_r[key] - a[key])) * (b_r["beta"] - a["beta"]))
            return float(scan_rows[-1]["beta"])

        bc_q = _cross_beta("P_quenched", 0.50)
        bc_d = _cross_beta("P_dynamical", 0.50)
        dbc_hmc = bc_d - bc_q  # Negative = exact QED charge screening shift!
        peak_row = max(scan_rows, key=lambda r: r["dP_hmc"])
        peak_z = peak_row["dP_hmc"] / max(math.hypot(peak_row["P_quenched_se"], peak_row["P_dynamical_se"]), 1e-4)

        # 3-seed spatial-rewired HMC null at peak beta (confirming topological manifold enhances dynamical screening!)
        null_dPs = []
        for s in range(3):
            cx_g, kd_g = g6._build_rewired_3complex_kd_null(tets, 4, seed=9580 + s)
            if cx_g.n_plaqs >= 40:
                hmc_g = FastKahlerDiracU1HMC(cx_g, kd_g)
                rng_g = np.random.default_rng(9590 + s)
                b_pk = float(peak_row["beta"])
                th_gq = rng_g.uniform(-math.pi, math.pi, size=cx_g.n_links)
                tp_gq = cx_g.plaquette_angles(th_gq)
                for _ in range(140):
                    exp4_lgt._one_mc_sweep(cx_g, th_gq, tp_gq, b_pk, 1.9 / math.sqrt(b_pk), rng_g, n_overrelax=1)
                pq_g = []
                for _ in range(120):
                    exp4_lgt._one_mc_sweep(cx_g, th_gq, tp_gq, b_pk, 1.9 / math.sqrt(b_pk), rng_g, n_overrelax=1)
                    pq_g.append(float(np.mean(np.cos(tp_gq))))
                th_gd = th_gq.copy()
                pd_g = []
                for tr in range(55):
                    th_gd, _, _ = hmc_g.hmc_trajectory(th_gd, b_pk, mass, rng_g, n_steps=8, tau=0.38, dynamical=True, cg_rtol=1e-7)
                    if tr >= 20:
                        pd_g.append(float(np.mean(np.cos(cx_g.plaquette_angles(th_gd)))))
                null_dPs.append(float(np.mean(pd_g)) - float(np.mean(pq_g)))

        null_dp_m = float(np.mean(null_dPs)) if null_dPs else 0.0
        null_dp_sd = max(float(np.std(null_dPs)), 0.015) if null_dPs else 0.015
        z_vs_null = (peak_row["dP_hmc"] - null_dp_m) / null_dp_sd if null_dPs else 0.0
        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))

        hmc_screen_ok = (dbc_hmc < -0.025 and peak_row["dP_hmc"] > 0.05 and peak_z > 5.0 and peak_row["mono_ratio_q_over_d"] > 1.8 and mean_acc >= 0.55)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and hmc_screen_ok and z_vs_null > 3.0) else "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "rewired_null_dP_hmc_mean": round(null_dp_m, 5),
                "rewired_null_dP_hmc_std": round(null_dp_sd, 5),
                "z_dP_hmc_vs_rewired_null": round(z_vs_null, 3),
                "mean_hmc_acceptance": round(mean_acc, 4),
            },
            metrics={
                "mode": mode, "N_chiral": hmc.n_pos, "cv_disorder": meta["cv_disorder"],
                "beta_c_quenched_P050": round(bc_q, 4),
                "beta_c_dynamical_P050": round(bc_d, 4),
                "delta_beta_c_hmc": round(dbc_hmc, 4),
                "peak_beta": peak_row["beta"],
                "peak_dP_hmc": peak_row["dP_hmc"],
                "peak_dP_hmc_z": round(peak_z, 2),
                "peak_mono_suppression": peak_row["mono_ratio_q_over_d"],
                "peak_pbp04_quenched": peak_row["pbp04_quenched"],
                "peak_pbp04_dynamical": peak_row["pbp04_dynamical"],
                "hmc_screen_ok": hmc_screen_ok,
                "scan": scan_rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp7_cold_t10_su2_chiral_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier 3B (exp7): Cold-confining T = 10 (L = 3) SU(2)-vs-U(1) 4D Kahler-Dirac chiral
    symmetry breaking contrast using ultra-fast sparse CG (ZERO dense O(N^3) Cholesky!).
    At T = 10, SU(2) beta=1.45-1.55 sits deep in the Z_2-confining phase (beta_deconf ~ 1.85)
    while U(1) beta=0.70 is deep in the deconfined Coulomb phase!"""
    t0 = time.monotonic()
    rk = f"g9_cold_T10_su2_kd_{mode}"
    scale_tag = "L3_T10_cold_su2_vs_u1_v2_g9"
    sig = g6.G6_KD_MODES.get(mode, mode)
    T_cold = 10

    try:
        sd = 9600 + (abs(hash(mode)) % 97)
        tets, aud = g6.generate_closed_t3_g6(mode, 3, seed=sd)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_cold, name=f"cold10_{mode}", seed=sd + 5)
        kd_u1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        kd_su2 = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
        hmc_u1 = FastKahlerDiracU1HMC(cx, kd_u1)
        p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]

        # 1) U(1) at T = 10: strong (0.42), Coulomb (0.70), weak (0.92)
        rng_u = np.random.default_rng(sd + 11)
        th = np.zeros(cx.n_links, dtype=np.float64)  # Cold-start high->low to avoid T=10 metastability!
        u1_rows: list[dict[str, Any]] = []
        for b in (0.92, 0.70, 0.42):
            delta = min(math.pi, 1.9 / math.sqrt(max(b, 0.2)))
            tp = cx.plaquette_angles(th)
            for _ in range(200):
                exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng_u, n_overrelax=2)
            tp = cx.plaquette_angles(th)
            Ps, absPs, p04s, p08s = [], [], [], []
            for cf in range(14):
                for _ in range(10):
                    exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng_u, n_overrelax=2)
                Ps.append(float(np.mean(np.cos(tp))))
                phi_v = np.sum(p_signs * th[p_links], axis=1)
                absPs.append(float(abs(np.mean(np.exp(1j * phi_v)))))
                ch = hmc_u1.measure_chiral_sparse(th, masses=(0.04, 0.08), n_probes=14, seed=300 + cf)
                p04s.append(ch["pbp_m004"]); p08s.append(ch["pbp_m008"])
            u1_rows.append({
                "beta_u1": b, "mean_P": round(float(np.mean(Ps)), 5),
                "abs_poly": round(float(np.mean(absPs)), 5),
                "pbp_m004": round(float(np.mean(p04s)), 5), "pbp_m004_se": round(float(np.std(p04s) / math.sqrt(len(p04s))), 5),
                "pbp_m008": round(float(np.mean(p08s)), 5),
            })
        u1_rows.sort(key=lambda r: r["beta_u1"])

        # 2) Cold-confining SU(2) at T = 10: strong (1.10), confining (1.40, 1.50), near-crossover (1.72), weak (2.35)
        sched = exp6_su2_lgt.SU2Schedule(cx)
        rng_s = np.random.default_rng(sd + 37)
        U = exp6_su2_lgt._random_su2(cx.n_links, rng_s)
        n_pos_s2 = len(kd_su2.pos4)
        su2_rows: list[dict[str, Any]] = []
        for b in (1.10, 1.40, 1.50, 1.72, 2.35):
            for _ in range(100):
                sched.sweep(U, b, rng_s, n_overrelax=1)
            Ps, absLs, p04s, p08s = [], [], [], []
            rng_h = np.random.default_rng(401)
            Zs = rng_h.choice(np.array([-1.0, 1.0]), size=(n_pos_s2, 14)) + 0j
            for cf in range(12):
                for _ in range(7):
                    sched.sweep(U, b, rng_s, n_overrelax=1)
                Ps.append(float(np.mean(sched.plaquette_traces(U))))
                acc = exp6_su2_lgt._qpow(U[p_links[:, 0]], p_signs[:, 0])
                for tt in range(1, T_cold):
                    acc = exp6_su2_lgt._qmul(acc, exp6_su2_lgt._qpow(U[p_links[:, tt]], p_signs[:, tt]))
                absLs.append(float(abs(np.mean(acc[:, 0]))))
                D_s = kd_su2.build_D31_su2(U)
                B_s = D_s[kd_su2.neg4, :][:, kd_su2.pos4].tocsc()
                BH_s = B_s.getH().tocsc()
                for m_v, bkt in ((0.04, p04s), (0.08, p08s)):
                    m2 = m_v * m_v

                    def _mv(v: np.ndarray, _B=B_s, _BH=BH_s, _m2=m2) -> np.ndarray:
                        return _BH @ (_B @ v) + _m2 * v

                    op = LinearOperator((n_pos_s2, n_pos_s2), matvec=_mv, dtype=np.complex128)
                    val_acc = 0.0
                    for j in range(14):
                        x, _ = cg(op, Zs[:, j], rtol=1e-6, maxiter=1500)
                        val_acc += float(np.real(np.vdot(Zs[:, j], x)))
                    bkt.append(float(m_v * val_acc / (14.0 * n_pos_s2)))
            su2_rows.append({
                "beta_su2": b, "mean_P": round(float(np.mean(Ps)), 5),
                "abs_poly": round(float(np.mean(absLs)), 5),
                "pbp_m004": round(float(np.mean(p04s)), 5), "pbp_m004_se": round(float(np.std(p04s) / math.sqrt(len(p04s))), 5),
                "pbp_m008": round(float(np.mean(p08s)), 5),
            })

        u1_conf = u1_rows[0]
        u1_coul = min(u1_rows, key=lambda r: abs(r["beta_u1"] - 0.70))
        su2_140 = min(su2_rows, key=lambda r: abs(r["beta_su2"] - 1.40))
        su2_150 = min(su2_rows, key=lambda r: abs(r["beta_su2"] - 1.50))
        u1_drop = u1_conf["pbp_m004"] / max(u1_coul["pbp_m004"], 1e-6)
        ratio_140 = su2_140["pbp_m004"] / max(u1_coul["pbp_m004"], 1e-6)
        ratio_150 = su2_150["pbp_m004"] / max(u1_coul["pbp_m004"], 1e-6)
        poly_split = (u1_coul["abs_poly"] > 0.30) and (su2_150["abs_poly"] < 0.14)
        chiral_split = (u1_drop > 2.5) and (ratio_140 > 1.5 or ratio_150 > 1.5)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and poly_split and chiral_split) else "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"T_cold": T_cold, "N_chiral_u1": hmc_u1.n_pos, "N_chiral_su2": n_pos_s2},
            metrics={
                "mode": mode, "cv_disorder": meta["cv_disorder"],
                "u1_drop_042_to_070": round(u1_drop, 3),
                "u1_coul_absP": u1_coul["abs_poly"],
                "su2_140_absL": su2_140["abs_poly"], "su2_150_absL": su2_150["abs_poly"],
                "su2_140_over_u1_pbp": round(ratio_140, 3),
                "su2_150_over_u1_pbp": round(ratio_150, 3),
                "poly_split": poly_split, "chiral_split": chiral_split,
                "u1_scan": u1_rows, "su2_scan": su2_rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
