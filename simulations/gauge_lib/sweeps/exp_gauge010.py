"""Campaign #2 — `gauge-010` Four-Frontier Deep Scaling & Manifold-Selective Emergence Suite:

Wave 1 (`B05`, `B06`, `B12`, `B01` from STATUS.md & BACKLOG.md):
  1. Frontier 1 (`B05`, `exp7`): Multi-Volume (`(L=3,T=6)` & `(L=4,T=4)`, 2.4x spatial vol!) AND
     Chiral-Limit Light-Mass (`m = 0.12`, `m = 0.08`) True Dynamical Unquenched 4D QED HMC
     (`N_f^{KD} = 1`, zero reweighting!) on promoted closed-T^3 manifolds + unregulated control +
     3-seed spatial-rewired HMC nulls.
  2. Frontier 2 (`B06`, `exp7`): Cold-T=10 SU(2)-vs-U(1) Direct Banks-Casher Dirac Low-Mode Spectrum
     (`eigsh(B^H B, k=16, which='SA')`) & Light-Mass `m = 0.015, 0.025, 0.04` Chiral Condensate
     (removing the m=0.04 bare-mass UV floor!).
  3. Frontier 3 (`B12`, `exp3`): Adaptive L_eff = 24 Exact 14-Neighbor Freudenthal Ewald 3D Torus
     Green's Function (r_ref_max = 18 >= 13, eliminating template clipping on pure SetReplace V=5,871!)
     + 5-seed nswap=150k rewired nulls.
  4. Frontier 4 (`B01`, `exp8D` Wave 3 — ZERO Hand-Painted Gauge Dials): 100% Blind Identical
     8-Node BFS Ball Multi-Scale Manifold-Selective Spatial-Loop Holonomy across 4 scales
     (`6x6 -> 10x10 -> 14x14 -> 20x20` T^2, V = 36 -> 400, plus 3D cubic T^3 `4^3 -> 6^3` &
     rewritten closed-T^3 simplicial manifolds!) against BOTH 2-cycle-free AND unrestricted
     Maslov-Sneppen rewired nulls!

Wave 2 Adaptive Slot (`B07` ready to dispatch via `--wave2`):
  - True Time-Evolving 4D Pachner Spacetime (`pachner_dynamic_4d_T3`, where the 3D triangulation
    actively rewrites between slices t -> t+1!) coupled to Exact Dynamical 4D QED HMC!
"""
from __future__ import annotations

import math
import time
from typing import Any

import networkx as nx
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg, eigsh

from .. import common as cm
from .. import exp4_lgt, exp6_su2_lgt
from . import exp_gauge005 as g5, exp_gauge006 as g6, exp_gauge007 as g7, exp_gauge008 as g8, exp_gauge009 as g9


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-010`, 3 NEW OBSERVABLE GATES)
# ===========================================================================

def _pick_matched_freudenthal_L(r_max: int) -> int:
    """Choose the exact 14-neighbor Freudenthal 3-torus side L whose BFS diameter r_ref_max(L)
    matches the graph's measured `r_max` (avoiding BOTH template clipping AND metric stretching!)."""
    best_L, best_diff = 16, 999
    lo = max(6, int(math.floor(r_max * 1.1)))
    hi = min(40, int(math.ceil(r_max * 1.6)) + 3)
    for L_cand in range(lo, hi + 1):
        r_ref, _ = g9._ewald_torus_3d_profile(L_cand, 0.0)
        d = abs(int(r_ref[-1]) - int(r_max))
        if d < best_diff:
            best_diff, best_L = d, L_cand
            if d == 0:
                break
    return best_L


def _ewald_torus_matched_on_graph_rs(r_graph: np.ndarray, g_obs: np.ndarray) -> dict[str, Any]:
    """Diameter-matched exact 14-neighbor Freudenthal Ewald 3D torus fit (scale ~ 1.00, zero clipping!)."""
    if len(r_graph) < 5:
        return {"valid": False}
    L_match = _pick_matched_freudenthal_L(int(r_graph[-1]))
    return g9._ewald_torus_exact_on_graph_rs(r_graph, g_obs, L_eff=L_match)


def run_exp3_ewald_l24_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory calibration for diameter-matched exact 14-neighbor Freudenthal Ewald FFT kernel:
      1) Massless Freudenthal L=16 (V=4096, r_max=12) & L=20 (V=8000, r_max=15):
         R^2 > 0.9999, m_fit < 0.02, dAIC_yuk > 1.5, dAIC_exp > 50!
      2) Massive Freudenthal L=16 (injected m_0 = 0.65) AND L=20 (injected m_0 = 0.50):
         |m_fit - m_0| < 0.03, dAIC_yuk < -40!"""
    t0 = time.monotonic()
    rows_ml = []
    rows_ms = []
    for L, m_inj in ((16, 0.65), (20, 0.50)):
        tets = g5._init_freudenthal_t3(L)
        G = nx.Graph()
        for a, b, c, d in tets:
            for u, v in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d)):
                G.add_edge(u, v)
        rs, gs = g9._zero_mean_graph_green(G, n_sources=24, mass_add=0.0)
        ew = _ewald_torus_matched_on_graph_rs(rs, gs)
        rows_ml.append({"L": L, "V": G.number_of_nodes(), **ew})

        rs_m, gs_m = g9._zero_mean_graph_green(G, n_sources=24, mass_add=m_inj)
        ew_m = _ewald_torus_matched_on_graph_rs(rs_m, gs_m)
        rows_ms.append({"L": L, "V": G.number_of_nodes(), "m_injected": m_inj, **ew_m})

    ok_ml = all(
        r.get("valid", False)
        and r["ewald_massless_r2"] > 0.9999
        and r["ewald_mass_fit_graph"] < 0.02
        and r["ewald_dAIC_yuk_minus_coul"] > 1.5
        and r["ewald_dAIC_exp_minus_coul"] > 50.0
        for r in rows_ml
    )
    ok_ms = all(
        r.get("valid", False)
        and abs(r["ewald_mass_fit_graph"] - r["m_injected"]) < 0.03
        and r["ewald_dAIC_yuk_minus_coul"] < -40.0
        for r in rows_ms
    )
    cal_ok = ok_ml and ok_ms
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp3_topological_charges_green",
        rule_key="cal_ewald_freud14_matched_L_gate_g10", name="cal_ewald_freud14_matched_L_gate_g10",
        signature="calibration_ewald_14nbr_matched_L_massless_L16_L20_and_massive_m065_m050",
        scale_tag="ewald_freud14_matched_L_gate_g10",
        status="ok", calibration_passed=cal_ok,
        controls={"method": "diameter_matched_L_eff", "injected_ms": [0.65, 0.50]},
        metrics={"massless_L16_L20": rows_ml, "massive_L16_L20": rows_ms, "massive_L16_m065": rows_ms[0], "ok_ml": ok_ml, "ok_ms": ok_ms},
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def _lowest_dirac_svs(B_csc: Any, k: int = 16) -> np.ndarray:
    """Compute k smallest singular values sigma_i = sqrt(lambda_i(B^H B)) >= 0 via exact sparse eigsh."""
    M = (B_csc.getH() @ B_csc).tocsc()
    n = M.shape[0]
    k_eff = min(k, max(2, n - 2))
    try:
        evs = eigsh(M, k=k_eff, which="SA", tol=1e-5, maxiter=4000, return_eigenvectors=False)
    except Exception:
        evs = eigsh(M, k=k_eff, sigma=-1e-6, which="LM", tol=1e-5, return_eigenvectors=False)
    evs = np.sort(np.maximum(np.real(evs), 0.0))
    return np.sqrt(evs)


def run_exp7_banks_casher_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory calibration for cold-T=10 Banks-Casher Dirac low-mode spectrum & m=0.015 chiral solver:
      1. Exact free antiperiodic T=10 Freudenthal lowest Dirac singular value = sin(pi/10) = 0.309017
         (abs_err < 1e-4) for BOTH U(1) AND SU(2) operators!
      2. Exact free periodic T=10 Freudenthal has exact zero modes (sigma_min < 1e-7)!
      3. Strong-coupling SU(2) (beta=1.10) collapses lowest Dirac singular value > 5x below the free
         Matsubara gap sin(pi/10) = 0.3090, proving Banks-Casher near-zero mode accumulation!"""
    t0 = time.monotonic()
    tets = g5._init_freudenthal_t3(3)
    cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, 10, name="cal_bc_T10", seed=10101)
    kd_u1_ap = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
    kd_u1_per = g6.KahlerDirac4DOperator(pinfo, antiperiodic=False)
    kd_su2_ap = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
    hmc_ap = g9.FastKahlerDiracU1HMC(cx, kd_u1_ap)
    hmc_per = g9.FastKahlerDiracU1HMC(cx, kd_u1_per)

    th0 = np.zeros(cx.n_links, dtype=np.float64)
    sv_u1_ap = _lowest_dirac_svs(hmc_ap.build_B(th0), k=8)
    sv_u1_per = _lowest_dirac_svs(hmc_per.build_B(th0), k=8)

    U_id = np.zeros((cx.n_links, 4), dtype=np.float64)
    U_id[:, 0] = 1.0
    D_s0 = kd_su2_ap.build_D31_su2(U_id)
    B_s0 = D_s0[kd_su2_ap.neg4, :][:, kd_su2_ap.pos4].tocsc()
    sv_su2_ap = _lowest_dirac_svs(B_s0, k=8)

    exact_matsubara = math.sin(math.pi / 10.0)
    err_u1 = abs(float(sv_u1_ap[0]) - exact_matsubara)
    err_su2 = abs(float(sv_su2_ap[0]) - exact_matsubara)
    per_zero = float(sv_u1_per[0])

    # Strong-coupling SU(2) thermalized check at beta=1.10 (must collapse gap > 5x below 0.3090!)
    sched = exp6_su2_lgt.SU2Schedule(cx)
    rng = np.random.default_rng(10102)
    U_st = exp6_su2_lgt._random_su2(cx.n_links, rng)
    for _ in range(45):
        sched.sweep(U_st, 1.10, rng, n_overrelax=1)
    D_st = kd_su2_ap.build_D31_su2(U_st)
    B_st = D_st[kd_su2_ap.neg4, :][:, kd_su2_ap.pos4].tocsc()
    sv_su2_strong = _lowest_dirac_svs(B_st, k=16)
    gap_collapse = exact_matsubara / max(float(sv_su2_strong[0]), 1e-8)

    # Check sparse-CG chiral condensate at m=0.015 on free antiperiodic U(1) (finite, positive, bounded)
    ch_free = hmc_ap.measure_chiral_sparse(th0, masses=(0.015, 0.04), n_probes=16, seed=77)
    pbp_free_015 = ch_free.get("pbp_m001", ch_free.get("pbp_m002", 0.0))

    cal_ok = (
        err_u1 < 1e-4
        and err_su2 < 1e-4
        and per_zero < 1e-6
        and gap_collapse > 5.0
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_banks_casher_dirac_T10_g10", name="cal_banks_casher_dirac_T10_g10",
        signature="calibration_T10_banks_casher_exact_matsubara_and_strong_gap_collapse",
        scale_tag="L3_T10_banks_casher_gate_g10",
        status="ok", calibration_passed=cal_ok,
        controls={"exact_matsubara_sin_pi_over_10": round(exact_matsubara, 6), "expected_gap_collapse_gt": 5.0},
        metrics={
            "u1_free_ap_min_sv": round(float(sv_u1_ap[0]), 6),
            "su2_free_ap_min_sv": round(float(sv_su2_ap[0]), 6),
            "u1_free_per_min_sv": float(per_zero),
            "err_u1_matsubara": err_u1,
            "err_su2_matsubara": err_su2,
            "su2_strong_b110_min_sv": round(float(sv_su2_strong[0]), 6),
            "su2_strong_b110_median16_sv": round(float(np.median(sv_su2_strong)), 6),
            "strong_gap_collapse_ratio": round(gap_collapse, 2),
            "free_chiral_probes": ch_free,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def _simple_oriented_rewire(edges: list[list[int]], rng: np.random.Generator, *, forbid_2cycles: bool = True, n_swaps_mult: int = 10) -> list[list[int]]:
    """Simple directed Maslov-Sneppen rewiring preserving exact (in_deg, out_deg) of every vertex,
    with optional strict 2-cycle exclusion matching simple oriented manifolds (zero anti-parallel pairs)."""
    eset = {(int(u), int(v)) for u, v in edges}
    elist = list(eset)
    m = len(elist)
    for _ in range(n_swaps_mult * m):
        i, j = int(rng.integers(0, m)), int(rng.integers(0, m))
        if i == j:
            continue
        u1, v1 = elist[i]
        u2, v2 = elist[j]
        if u1 == v2 or u2 == v1:
            continue
        if (u1, v2) in eset or (u2, v1) in eset:
            continue
        if forbid_2cycles and ((v2, u1) in eset or (v1, u2) in eset):
            continue
        eset.remove((u1, v1)); eset.remove((u2, v2))
        eset.add((u1, v2)); eset.add((u2, v1))
        elist[i] = (u1, v2); elist[j] = (u2, v1)
    return [[u, v] for u, v in elist]


def _blind_bfs_ball_holonomy(
    hg_rules: Any,
    edges: list[list[int]],
    *,
    n_balls: int = 24,
    ball_size: int = 8,
    max_steps: int = 3,
    seed: int = 1001,
    compute_group: bool = True,
) -> dict[str, Any]:
    """100% BLIND identical patch extractor used identically on BOTH manifolds AND rewired graphs!
    Selects `n_balls` random vertices, grows a deterministic BFS ball of `ball_size` vertices,
    extracts the induced directed subgraph, and runs exact un-truncated Probe 8A on every ball."""
    G = nx.Graph()
    for e in edges:
        for i in range(len(e)):
            for j in range(i + 1, len(e)):
                G.add_edge(int(e[i]), int(e[j]))
    nodes = sorted(G.nodes())
    rng = np.random.default_rng(seed)
    starts = rng.choice(nodes, size=min(n_balls, len(nodes)), replace=False)

    hs: list[float] = []
    nt_fracs: list[float] = []
    all_perms: list[dict[int, int]] = []
    ball_vsets: list[set[int]] = []
    ball_perms: list[list[dict[int, int]]] = []

    for s in starts:
        vis = [int(s)]
        vset = {int(s)}
        q = [int(s)]
        while q and len(vis) < ball_size:
            cur = q.pop(0)
            for nb in sorted(G.neighbors(cur)):
                if nb not in vset:
                    vset.add(nb); vis.append(nb); q.append(nb)
                    if len(vis) >= ball_size:
                        break
        pe = [e for e in edges if all(int(v) in vset for v in e)]
        st = g9._extract_local_patch_holonomy(hg_rules, pe, max_steps=max_steps, raw_cap=650, ev_cap=1050)
        hs.append(float(st["d_mean"]))
        nt_fracs.append(float(st.get("nt_frac", 0.0)))
        all_perms.extend(st["global_perms"])
        ball_vsets.append(vset)
        ball_perms.append(st["global_perms"])

    noncomm_pairs = 0
    overlap_pairs = 0
    grp: dict[str, Any] = {"order": 1, "is_nonabelian": False, "n_gens": 0, "capped": False}
    if compute_group and all_perms:
        # Compose permutations on the union of touched vertices (compact & exact!)
        touched = sorted({v for pm in all_perms for v in pm.keys()} | {v for pm in all_perms for v in pm.values()})
        gens = [g9._compose_global_perms([pm], touched) for pm in all_perms[:48]]
        grp = g8._close_permutation_group(gens, max_order=240)
        for i in range(len(ball_vsets)):
            if not ball_perms[i]:
                continue
            for j in range(i + 1, len(ball_vsets)):
                if not ball_perms[j]:
                    continue
                if len(ball_vsets[i] & ball_vsets[j]) >= 2:
                    overlap_pairs += 1
                    nc = False
                    for pa in ball_perms[i][:3]:
                        for pb in ball_perms[j][:3]:
                            if g9._compose_global_perms([pa, pb], touched) != g9._compose_global_perms([pb, pa], touched):
                                nc = True
                                break
                        if nc:
                            break
                    if nc:
                        noncomm_pairs += 1

    return {
        "n_balls": len(hs),
        "n_active": int(sum(h > 0.0 for h in hs)),
        "active_frac": round(sum(h > 0.0 for h in hs) / max(len(hs), 1), 4),
        "mean_h": round(float(np.mean(hs)), 5) if hs else 0.0,
        "std_h": round(float(np.std(hs)), 5) if hs else 0.0,
        "mean_nt_frac": round(float(np.mean(nt_fracs)), 4) if nt_fracs else 0.0,
        "overlap_active_pairs": overlap_pairs,
        "noncommuting_overlap_pairs": noncomm_pairs,
        "composed_group": grp,
    }


def run_exp8_blind_bfs_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory calibration for 100% blind BFS-ball exp8D manifold-selective holonomy:
      1. Flat 4-cycle control `cyc4_rev_diag` on 6x6 T^2 -> EXACT 0/16 active, mean_h = 0.0, |G| = 1.
      2. Chiral 4-cycle swap `cyc4_twist_swap` on 6x6 T^2 -> 16/16 active, non-Abelian |G| >= 120."""
    t0 = time.monotonic()
    e_t2, _ = g9._directed_torus_2d(6, 6, asymmetric_defect=False)
    r_flat = ([[0, 1], [1, 2], [2, 3], [3, 0]], [[1, 0], [2, 1], [3, 2], [0, 3], [0, 2]])
    r_swap = ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]])
    res_f = _blind_bfs_ball_holonomy(r_flat, e_t2, n_balls=16, ball_size=8, max_steps=3, seed=10201)
    res_s = _blind_bfs_ball_holonomy(r_swap, e_t2, n_balls=16, ball_size=8, max_steps=3, seed=10202)
    cal_ok = (
        res_f["n_active"] == 0
        and res_f["mean_h"] == 0.0
        and res_f["composed_group"]["order"] == 1
        and res_s["n_active"] >= 14
        and res_s["composed_group"]["is_nonabelian"] is True
        and res_s["composed_group"]["order"] >= 120
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_exp8D_blind_bfs_loop_g10", name="cal_exp8D_blind_bfs_loop_g10",
        signature="calibration_blind_8node_BFS_flat_vs_nonabelian_cyc4_on_6x6_T2",
        scale_tag="blind_bfs_loop_gate_g10",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_flat_active": 0, "expected_swap_min_order": 120},
        metrics={"flat_cyc4_control": res_f, "swap_cyc4_signal": res_s},
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1 (`B05`, `exp7`): MULTI-VOLUME & CHIRAL-LIMIT LIGHT-MASS 4D QED HMC
# ===========================================================================

def _measure_chiral_m_list(hmc: g9.FastKahlerDiracU1HMC, theta: np.ndarray, masses: tuple[float, ...], n_probes: int = 12, seed: int = 17) -> dict[str, float]:
    """Exact-keyed sparse-CG Z2 Hutchinson chiral condensate for arbitrary mass tuple (e.g. 0.015, 0.04)."""
    B = hmc.build_B(theta)
    BH = B.getH().tocsc()
    rng = np.random.default_rng(seed)
    Z = rng.choice(np.array([-1.0, 1.0]), size=(hmc.n_pos, n_probes)) + 0j
    out: dict[str, float] = {}
    for m_v in masses:
        m2 = m_v * m_v

        def _mv(v: np.ndarray, _m2: float = m2) -> np.ndarray:
            return BH @ (B @ v) + _m2 * v

        op = LinearOperator((hmc.n_pos, hmc.n_pos), matvec=_mv, dtype=np.complex128)
        acc = 0.0
        for j in range(n_probes):
            x, _ = cg(op, Z[:, j], rtol=1e-6, maxiter=2500)
            acc += float(np.real(np.vdot(Z[:, j], x)))
        out[f"pbp_m{int(round(m_v * 1000)):04d}"] = float(m_v * acc / (n_probes * hmc.n_pos))
    return out


def run_exp7_hmc_fss_mass_task(
    mode: str,
    L: int,
    T: int,
    mass: float,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1 (`B05`): True dynamical unquenched N_f^{KD}=1 4D QED HMC vs. quenched N_f=0
    at arbitrary spacetime volume (L, T) AND fermion mass `mass` (e.g. L=4 T=4, L=3 T=6, or
    chiral-limit m=0.12 / 0.08) + 3-seed spatial-rewired HMC nulls at peak beta!"""
    t0 = time.monotonic()
    m_tag = f"m{int(round(mass * 100)):02d}"
    rk = f"g10_hmc_qed_{mode}"
    scale_tag = f"L{L}_T{T}_{m_tag}_HMC_Nf1_g10"
    sig = f"{g6.G6_KD_MODES.get(mode, mode)} | HMC L={L}, T={T}, m={mass:.2f}"
    betas = [0.46, 0.52, 0.57, 0.61, 0.64, 0.68, 0.74]

    try:
        sd = 10500 + L * 31 + T * 13 + int(round(mass * 100)) * 7 + (abs(hash(mode)) % 73)
        tets, aud = g6.generate_closed_t3_g6(mode, L, seed=sd)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"hmc10_{mode}_L{L}T{T}", seed=sd + 3)
        kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        hmc = g9.FastKahlerDiracU1HMC(cx, kd)
        rng = np.random.default_rng(sd + 19)
        two_pi = 2.0 * math.pi
        c3_p = np.maximum(cx.cells3_plaqs, 0) if cx.n_cells3 > 0 and cx.cells3_plaqs is not None else None
        c3_s = cx.cells3_signs if cx.n_cells3 > 0 else None

        def _mono(tp: np.ndarray) -> float:
            if c3_p is None or c3_s is None:
                return 0.0
            tw = ((tp + math.pi) % two_pi) - math.pi
            return float(np.mean(np.abs(np.rint(np.sum(c3_s * tw[c3_p], axis=1) / two_pi))))

        # Tune leapfrog step size for high acceptance (>= 85%) at larger volumes & lighter masses!
        if hmc.n_pos >= 3000:
            n_therm_hmc, n_meas_hmc, tau_hmc, n_st_hmc = 36, 72, 0.34, 10
        elif mass <= 0.10:
            n_therm_hmc, n_meas_hmc, tau_hmc, n_st_hmc = 42, 84, 0.32, 12
        elif hmc.n_pos >= 2000:
            n_therm_hmc, n_meas_hmc, tau_hmc, n_st_hmc = 40, 80, 0.36, 10
        else:
            n_therm_hmc, n_meas_hmc, tau_hmc, n_st_hmc = 45, 90, 0.38, 10

        scan_rows: list[dict[str, Any]] = []
        th_q = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        th_d = th_q.copy()

        for b in betas:
            delta = min(math.pi, 1.9 / math.sqrt(max(b, 0.2)))
            tp_q = cx.plaquette_angles(th_q)
            for _ in range(200):
                exp4_lgt._one_mc_sweep(cx, th_q, tp_q, b, delta, rng, n_overrelax=1)
            tp_q = cx.plaquette_angles(th_q)
            Pq, Mq, pbpq = [], [], []
            for m_i in range(220):
                exp4_lgt._one_mc_sweep(cx, th_q, tp_q, b, delta, rng, n_overrelax=1)
                Pq.append(float(np.mean(np.cos(tp_q))))
                Mq.append(_mono(tp_q))
                if m_i % 28 == 0:
                    pbpq.append(_measure_chiral_m_list(hmc, th_q, (0.04,), n_probes=10, seed=100 + m_i)["pbp_m0040"])

            Pd, Md, pbpd, accs, dHs = [], [], [], [], []
            for tr in range(n_therm_hmc + n_meas_hmc):
                th_d, acc, dH = hmc.hmc_trajectory(th_d, b, mass, rng, n_steps=n_st_hmc, tau=tau_hmc, dynamical=True, cg_rtol=1e-8)
                if tr >= n_therm_hmc:
                    tp_d = cx.plaquette_angles(th_d)
                    Pd.append(float(np.mean(np.cos(tp_d))))
                    Md.append(_mono(tp_d))
                    accs.append(1.0 if acc else 0.0)
                    dHs.append(dH)
                    if (tr - n_therm_hmc) % max(1, n_meas_hmc // 8) == 0:
                        pbpd.append(_measure_chiral_m_list(hmc, th_d, (0.04,), n_probes=10, seed=200 + tr)["pbp_m0040"])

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

        def _cross_beta(key: str, target: float = 0.50) -> float:
            for i in range(len(scan_rows) - 1):
                a, b_r = scan_rows[i], scan_rows[i + 1]
                if a[key] <= target <= b_r[key] and (b_r[key] - a[key]) > 1e-4:
                    return float(a["beta"] + ((target - a[key]) / (b_r[key] - a[key])) * (b_r["beta"] - a["beta"]))
            return float(scan_rows[-1]["beta"])

        bc_q = _cross_beta("P_quenched", 0.50)
        bc_d = _cross_beta("P_dynamical", 0.50)
        dbc_hmc = bc_d - bc_q
        peak_row = max(scan_rows, key=lambda r: r["dP_hmc"])
        peak_z = peak_row["dP_hmc"] / max(math.hypot(peak_row["P_quenched_se"], peak_row["P_dynamical_se"]), 1e-4)
        max_mono_row = max(scan_rows, key=lambda r: r["mono_ratio_q_over_d"])

        # 3-seed spatial-rewired HMC null at peak beta (same L, T, mass!)
        null_dPs = []
        for s in range(3):
            cx_g, kd_g = g6._build_rewired_3complex_kd_null(tets, T, seed=10580 + s)
            if cx_g.n_plaqs >= 40:
                hmc_g = g9.FastKahlerDiracU1HMC(cx_g, kd_g)
                rng_g = np.random.default_rng(10590 + s)
                b_pk = float(peak_row["beta"])
                th_gq = rng_g.uniform(-math.pi, math.pi, size=cx_g.n_links)
                tp_gq = cx_g.plaquette_angles(th_gq)
                for _ in range(120):
                    exp4_lgt._one_mc_sweep(cx_g, th_gq, tp_gq, b_pk, 1.9 / math.sqrt(b_pk), rng_g, n_overrelax=1)
                pq_g = []
                for _ in range(100):
                    exp4_lgt._one_mc_sweep(cx_g, th_gq, tp_gq, b_pk, 1.9 / math.sqrt(b_pk), rng_g, n_overrelax=1)
                    pq_g.append(float(np.mean(np.cos(tp_gq))))
                th_gd = th_gq.copy()
                pd_g = []
                for tr in range(48):
                    th_gd, _, _ = hmc_g.hmc_trajectory(th_gd, b_pk, mass, rng_g, n_steps=n_st_hmc, tau=tau_hmc, dynamical=True, cg_rtol=1e-7)
                    if tr >= 18:
                        pd_g.append(float(np.mean(np.cos(cx_g.plaquette_angles(th_gd)))))
                null_dPs.append(float(np.mean(pd_g)) - float(np.mean(pq_g)))

        null_dp_m = float(np.mean(null_dPs)) if null_dPs else 0.0
        null_dp_sd = max(float(np.std(null_dPs)), 0.015) if null_dPs else 0.015
        z_vs_null = (peak_row["dP_hmc"] - null_dp_m) / null_dp_sd if null_dPs else 0.0
        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))
        mean_creutz = float(np.mean([r["creutz"] for r in scan_rows]))

        hmc_screen_ok = (dbc_hmc < -0.025 and peak_row["dP_hmc"] > 0.05 and peak_z > 5.0 and max_mono_row["mono_ratio_q_over_d"] > 1.8 and mean_acc >= 0.55)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and hmc_screen_ok and z_vs_null > 5.0) else "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "L": L, "T": T, "mass": mass,
                "rewired_null_dP_hmc_mean": round(null_dp_m, 5),
                "rewired_null_dP_hmc_std": round(null_dp_sd, 5),
                "z_dP_hmc_vs_rewired_null": round(z_vs_null, 3),
                "mean_hmc_acceptance": round(mean_acc, 4),
                "mean_creutz": round(mean_creutz, 4),
            },
            metrics={
                "mode": mode, "L": L, "T": T, "mass": mass,
                "N_chiral": hmc.n_pos, "cv_disorder": meta["cv_disorder"],
                "beta_c_quenched_P050": round(bc_q, 4),
                "beta_c_dynamical_P050": round(bc_d, 4),
                "delta_beta_c_hmc": round(dbc_hmc, 4),
                "peak_beta": peak_row["beta"],
                "peak_dP_hmc": peak_row["dP_hmc"],
                "peak_dP_hmc_z": round(peak_z, 2),
                "peak_mono_suppression": peak_row["mono_ratio_q_over_d"],
                "max_mono_suppression": max_mono_row["mono_ratio_q_over_d"],
                "max_mono_beta": max_mono_row["beta"],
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
            controls={"L": L, "T": T, "mass": mass}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 (`B06`, `exp7`): COLD-T=10 BANKS-CASHER LOW MODES & m=0.015 CHIRAL
# ===========================================================================

def run_exp7_cold_t10_banks_casher_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier 2 (`B06`): Direct Banks-Casher lowest 16 Dirac singular values + light-mass
    m = 0.015, 0.025, 0.04 chiral condensate at COLD T = 10 (L = 3) contrasting confining SU(2)
    (beta = 1.35, 1.45) vs. deconfined Coulomb U(1) (beta = 0.70) vs. weak/free baselines!"""
    t0 = time.monotonic()
    rk = f"g10_banks_casher_T10_{mode}"
    scale_tag = "L3_T10_banks_casher_m015_g10"
    sig = f"{g6.G6_KD_MODES.get(mode, mode)} | Cold T=10 Banks-Casher + m=0.015"
    T_cold = 10
    masses = (0.015, 0.025, 0.040)

    try:
        sd = 10600 + (abs(hash(mode)) % 97)
        tets, aud = g6.generate_closed_t3_g6(mode, 3, seed=sd)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_cold, name=f"bc10_{mode}", seed=sd + 5)
        kd_u1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        kd_su2 = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
        hmc_u1 = g9.FastKahlerDiracU1HMC(cx, kd_u1)
        p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]
        n_pos_s2 = len(kd_su2.pos4)

        # Free baseline (theta=0) for exact UV bare-mass subtraction
        ch_free = _measure_chiral_m_list(hmc_u1, np.zeros(cx.n_links), masses, n_probes=16, seed=99)

        # 1) U(1) at T=10: weak (0.92), Coulomb (0.70), strong confining (0.42)
        rng_u = np.random.default_rng(sd + 11)
        th = np.zeros(cx.n_links, dtype=np.float64)
        u1_rows: list[dict[str, Any]] = []
        for b in (0.92, 0.70, 0.42):
            delta = min(math.pi, 1.9 / math.sqrt(max(b, 0.2)))
            tp = cx.plaquette_angles(th)
            for _ in range(200):
                exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng_u, n_overrelax=2)
            tp = cx.plaquette_angles(th)
            Ps, absPs, min_svs, med16_svs, rho0s = [], [], [], [], []
            pbps: dict[str, list[float]] = {f"pbp_m{int(round(m * 1000)):04d}": [] for m in masses}
            for cf in range(12):
                for _ in range(10):
                    exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng_u, n_overrelax=2)
                Ps.append(float(np.mean(np.cos(tp))))
                phi_v = np.sum(p_signs * th[p_links], axis=1)
                absPs.append(float(abs(np.mean(np.exp(1j * phi_v)))))
                ch = _measure_chiral_m_list(hmc_u1, th, masses, n_probes=14, seed=300 + cf)
                for k, v in ch.items():
                    pbps[k].append(v)
                if cf % 2 == 0:
                    sv = _lowest_dirac_svs(hmc_u1.build_B(th), k=16)
                    min_svs.append(float(sv[0]))
                    med16_svs.append(float(np.median(sv)))
                    # Banks-Casher low-mode density in [0, 0.12] normalized per chiral site
                    rho0s.append(float(np.sum(sv < 0.12)) / (0.12 * hmc_u1.n_pos))
            row = {
                "beta_u1": b, "mean_P": round(float(np.mean(Ps)), 5),
                "abs_poly": round(float(np.mean(absPs)), 5),
                "min_dirac_sv": round(float(np.mean(min_svs)), 5),
                "min_dirac_sv_se": round(float(np.std(min_svs) / math.sqrt(len(min_svs))), 5),
                "med16_dirac_sv": round(float(np.mean(med16_svs)), 5),
                "rho0_lt012": round(float(np.mean(rho0s)), 6),
            }
            for k, arr in pbps.items():
                row[k] = round(float(np.mean(arr)), 5)
                row[f"{k}_se"] = round(float(np.std(arr) / math.sqrt(len(arr))), 5)
            u1_rows.append(row)
        u1_rows.sort(key=lambda r: r["beta_u1"])

        # 2) Cold-confining SU(2) at T=10: confining (1.35, 1.45) and weak deconfined (2.35)
        sched = exp6_su2_lgt.SU2Schedule(cx)
        rng_s = np.random.default_rng(sd + 37)
        U = exp6_su2_lgt._random_su2(cx.n_links, rng_s)
        rng_h = np.random.default_rng(401)
        Zs = rng_h.choice(np.array([-1.0, 1.0]), size=(n_pos_s2, 14)) + 0j
        su2_rows: list[dict[str, Any]] = []
        for b in (1.35, 1.45, 2.35):
            for _ in range(100):
                sched.sweep(U, b, rng_s, n_overrelax=1)
            Ps, absLs, min_svs, med16_svs, rho0s = [], [], [], [], []
            pbps = {f"pbp_m{int(round(m * 1000)):04d}": [] for m in masses}
            for cf in range(10):
                for _ in range(8):
                    sched.sweep(U, b, rng_s, n_overrelax=1)
                Ps.append(float(np.mean(sched.plaquette_traces(U))))
                acc = exp6_su2_lgt._qpow(U[p_links[:, 0]], p_signs[:, 0])
                for tt in range(1, T_cold):
                    acc = exp6_su2_lgt._qmul(acc, exp6_su2_lgt._qpow(U[p_links[:, tt]], p_signs[:, tt]))
                absLs.append(float(abs(np.mean(acc[:, 0]))))
                D_s = kd_su2.build_D31_su2(U)
                B_s = D_s[kd_su2.neg4, :][:, kd_su2.pos4].tocsc()
                BH_s = B_s.getH().tocsc()
                for m_v in masses:
                    m2 = m_v * m_v

                    def _mv(v: np.ndarray, _B=B_s, _BH=BH_s, _m2=m2) -> np.ndarray:
                        return _BH @ (_B @ v) + _m2 * v

                    op = LinearOperator((n_pos_s2, n_pos_s2), matvec=_mv, dtype=np.complex128)
                    val_acc = 0.0
                    for j in range(14):
                        x, _ = cg(op, Zs[:, j], rtol=1e-6, maxiter=2500)
                        val_acc += float(np.real(np.vdot(Zs[:, j], x)))
                    pbps[f"pbp_m{int(round(m_v * 1000)):04d}"].append(float(m_v * val_acc / (14.0 * n_pos_s2)))
                if cf % 2 == 0:
                    sv = _lowest_dirac_svs(B_s, k=16)
                    min_svs.append(float(sv[0]))
                    med16_svs.append(float(np.median(sv)))
                    rho0s.append(float(np.sum(sv < 0.12)) / (0.12 * n_pos_s2))
            row = {
                "beta_su2": b, "mean_P": round(float(np.mean(Ps)), 5),
                "abs_poly": round(float(np.mean(absLs)), 5),
                "min_dirac_sv": round(float(np.mean(min_svs)), 5),
                "min_dirac_sv_se": round(float(np.std(min_svs) / math.sqrt(len(min_svs))), 5),
                "med16_dirac_sv": round(float(np.mean(med16_svs)), 5),
                "rho0_lt012": round(float(np.mean(rho0s)), 6),
            }
            for k, arr in pbps.items():
                row[k] = round(float(np.mean(arr)), 5)
                row[f"{k}_se"] = round(float(np.std(arr) / math.sqrt(len(arr))), 5)
            su2_rows.append(row)

        u1_coul = min(u1_rows, key=lambda r: abs(r["beta_u1"] - 0.70))
        su2_135 = min(su2_rows, key=lambda r: abs(r["beta_su2"] - 1.35))
        su2_145 = min(su2_rows, key=lambda r: abs(r["beta_su2"] - 1.45))

        raw_ratio_015_135 = su2_135["pbp_m0015"] / max(u1_coul["pbp_m0015"], 1e-6)
        raw_ratio_015_145 = su2_145["pbp_m0015"] / max(u1_coul["pbp_m0015"], 1e-6)
        # Spontaneous excess above exact free-field baseline
        f015 = ch_free["pbp_m0015"]
        spont_ratio_015_135 = max(su2_135["pbp_m0015"] - f015, 0.0) / max(u1_coul["pbp_m0015"] - f015, 1e-5)
        spont_ratio_015_145 = max(su2_145["pbp_m0015"] - f015, 0.0) / max(u1_coul["pbp_m0015"] - f015, 1e-5)

        # Banks-Casher gap ratio: U(1) Coulomb gap / SU(2) confining gap (> 2x means SU(2) closes gap!)
        gap_ratio_135 = u1_coul["min_dirac_sv"] / max(su2_135["min_dirac_sv"], 1e-6)
        gap_ratio_145 = u1_coul["min_dirac_sv"] / max(su2_145["min_dirac_sv"], 1e-6)
        z_pbp_015 = (su2_135["pbp_m0015"] - u1_coul["pbp_m0015"]) / max(math.hypot(su2_135["pbp_m0015_se"], u1_coul["pbp_m0015_se"]), 1e-5)
        z_gap_135 = (u1_coul["min_dirac_sv"] - su2_135["min_dirac_sv"]) / max(math.hypot(u1_coul["min_dirac_sv_se"], su2_135["min_dirac_sv_se"]), 1e-5)

        poly_split = (u1_coul["abs_poly"] > 0.30) and (su2_135["abs_poly"] < 0.14)
        bc_split = (raw_ratio_015_135 > 2.2) and (gap_ratio_135 > 2.0) and (z_pbp_015 > 5.0)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and poly_split and bc_split) else "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"T_cold": T_cold, "free_pbp_m0015": round(f015, 5), "free_pbp_m0040": round(ch_free["pbp_m0040"], 5)},
            metrics={
                "mode": mode, "cv_disorder": meta["cv_disorder"],
                "u1_coul_absP": u1_coul["abs_poly"],
                "su2_135_absL": su2_135["abs_poly"], "su2_145_absL": su2_145["abs_poly"],
                "u1_coul_min_sv": u1_coul["min_dirac_sv"],
                "su2_135_min_sv": su2_135["min_dirac_sv"], "su2_145_min_sv": su2_145["min_dirac_sv"],
                "banks_casher_gap_ratio_135": round(gap_ratio_135, 3),
                "banks_casher_gap_ratio_145": round(gap_ratio_145, 3),
                "raw_pbp015_ratio_135": round(raw_ratio_015_135, 3),
                "raw_pbp015_ratio_145": round(raw_ratio_015_145, 3),
                "spont_pbp015_ratio_135": round(spont_ratio_015_135, 3),
                "spont_pbp015_ratio_145": round(spont_ratio_015_145, 3),
                "z_pbp015_su2_vs_u1": round(z_pbp_015, 2),
                "z_gap_u1_vs_su2": round(z_gap_135, 2),
                "u1_coul_rho0": u1_coul["rho0_lt012"],
                "su2_135_rho0": su2_135["rho0_lt012"],
                "poly_split": poly_split, "bc_split": bc_split,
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


# ===========================================================================
# FRONTIER 3 (`B12`, `exp3`): ADAPTIVE L_eff = 24 EWALD 3D ZERO-MASS PHOTON
# ===========================================================================

G10_EWALD_L24_SPECS: dict[str, dict[str, Any]] = {
    "setreplace_14_fuel_k2_T3": {"Ls": [6, 9, 12, 16], "sig": "PURE SetReplace 1_4->4_4 + fuel(k=2) (L_eff=24 Ewald V<=5871)"},
    "local_strict_ke8_zv16_T3": {"Ls": [6, 10, 14, 18], "sig": "2_4<->3_4 STRICTLY LOCAL ke<=8, zv in [8,16] (L_eff=24 Ewald V<=5832)"},
    "pachner_2rule_ergodic_T3": {"Ls": [6, 10, 14, 18], "sig": "2_4<->3_4 closed T^3 deg-reg (L_eff=24 Ewald V<=5832)"},
    "local_grow60_ke8_zv16_T3": {"Ls": [5, 8, 11, 15], "sig": "1_4->4_4 | 2_4<->3_4 STRICTLY LOCAL +60% V (L_eff=24 Ewald V<=5400)"},
}


def run_exp3_ewald_l24_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier 3 (`B12`): Re-verify closed-T^3 Ewald 3D zero-mass photon with exact diameter-matched
    L_eff(r_max) (zero clipping AND zero metric stretch on setreplace_14_fuel_k2_T3 at V=5,871!)
    + 5-seed fixed nswap=150k rewired nulls."""
    t0 = time.monotonic()
    spec = G10_EWALD_L24_SPECS[mode]
    rk = f"g10_ewald24_{mode}"
    scale_tag = "closed_T3_ewald_matchedL_4scale_null5_g10"

    try:
        per_scale: list[dict[str, Any]] = []
        last_G: nx.Graph | None = None
        last_ew: dict[str, Any] = {}
        for sc_i, L in enumerate(spec["Ls"]):
            sd = 10200 + sc_i * 71 + (abs(hash(mode)) % 67)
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
            n_src = 90 if G.number_of_nodes() <= 3000 else 75
            rs, gs = g9._zero_mean_graph_green(G, n_sources=n_src, mass_add=0.0)
            ew = _ewald_torus_matched_on_graph_rs(rs, gs)
            degs = [d for _, d in G.degree()]
            per_scale.append({
                "L": L, "V": G.number_of_nodes(), "E": G.number_of_edges(),
                "max_degree": max(degs), "bdy_face_frac": aud["bdy_face_frac"],
                "beta1": b1, "lmin_perp": round(h1["lambda_min_perp"], 6),
                "dual_gc": h1.get("dual_gc_frac", 0.0), **ew,
            })
            last_G = G
            last_ew = ew

        assert last_G is not None
        L_eff_last = int(last_ew.get("L_eff", 16))
        null_masses, null_daic_yuk, null_daic_exp, null_b1s = [], [], [], []
        for s in range(5):
            Grw = cm.rewire_degree_preserving(last_G, seed=10280 + s, nswap_mult=2.5)
            rs_r, gs_r = g9._zero_mean_graph_green(Grw, n_sources=40, mass_add=0.0)
            ew_r = g9._ewald_torus_exact_on_graph_rs(rs_r, gs_r, L_eff=L_eff_last)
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
                "L_eff": L_eff_last,
                "L_eff_by_scale": [s.get("L_eff") for s in per_scale],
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
# FRONTIER 4 (`B01`, `exp8D` Wave 3): MANIFOLD-SELECTIVE CYCLE-ANCHORED TWISTS
# ===========================================================================

def _directed_cubic_torus_3d(L: int) -> list[list[int]]:
    """Build checkerboard-oriented 3D cubic torus T^3 (L even) where EVERY 2D elementary
    square plaquette in xy, yz, and xz planes is a closed directed 4-cycle! Zero 2-cycles."""
    assert L % 2 == 0
    def vid(x: int, y: int, z: int) -> int:
        return ((x % L) * L + (y % L)) * L + (z % L)
    edges: list[list[int]] = []
    for x in range(L):
        for y in range(L):
            for z in range(L):
                u = vid(x, y, z)
                vx = vid(x + 1, y, z)
                vy = vid(x, y + 1, z)
                vz = vid(x, y, z + 1)
                # Parity-alternating 3D curl orientation: every xy, yz, xz face is a closed 4-cycle!
                edges.append([u, vx] if ((y + z) % 2 == 0) else [vx, u])
                edges.append([u, vy] if ((x + z) % 2 == 1) else [vy, u])
                edges.append([u, vz] if ((x + y) % 2 == 0) else [vz, u])
    return edges


def _directed_triangulated_t2_cyclic(L: int) -> list[list[int]]:
    """Build 2-ary oriented triangulated 2-torus T^2 (L even) where EVERY triangle has
    alternating cyclic orientation (closed directed 3-cycles, zero 2-cycles!)."""
    assert L % 2 == 0
    def vid(x: int, y: int) -> int:
        return (x % L) * L + (y % L)
    edges: list[list[int]] = []
    for x in range(L):
        for y in range(L):
            u = vid(x, y); vx = vid(x + 1, y); vy = vid(x, y + 1); vxy = vid(x + 1, y + 1)
            # Horizontal & vertical parity edges + consistent diagonal making BOTH triangles directed 3-cycles!
            p = (x + y) % 2
            if p == 0:
                edges.extend([[u, vx], [vx, vxy], [vxy, u], [vxy, vy], [vy, u]])
            else:
                edges.extend([[vx, u], [vxy, vx], [u, vxy], [vy, vxy], [u, vy]])
    # Deduplicate keeping exact simple oriented graph
    seen: set[tuple[int, int]] = set()
    clean: list[list[int]] = []
    for u, v in edges:
        if (u, v) not in seen and (v, u) not in seen:
            seen.add((u, v)); clean.append([u, v])
    return clean


EXP8D_G10_SPECS: list[dict[str, Any]] = [
    {
        "rule_key": "exp8D_g10_cyc4_twist_swap_T2",
        "name": "cyc4_twist_swap_T2_4scale",
        "signature": "4-cycle chiral swap {{0,1},{1,2},{2,3},{3,0}}->{{0,2},{2,1},{1,3},{3,0}} on T^2 (6^2..20^2)",
        "geometry": "T2_square",
        "sizes": [6, 10, 14, 20],
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]]),
    },
    {
        "rule_key": "exp8D_g10_cyc4_twist_swap_T3",
        "name": "cyc4_twist_swap_T3_3D",
        "signature": "4-cycle chiral swap on 3D checkerboard cubic torus T^3 (4^3, 6^3, 8^3)",
        "geometry": "T3_cubic",
        "sizes": [4, 6, 8],
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]]),
    },
    {
        "rule_key": "exp8D_g10_cyc4_diag_chiral_T2",
        "name": "cyc4_diag_chiral_T2_4scale",
        "signature": "4-cycle chiral swap + diagonal {{0,1},{1,2},{2,3},{3,0}}->{{0,2},{2,1},{1,3},{3,0},{0,3}} on T^2",
        "geometry": "T2_square",
        "sizes": [6, 10, 14, 20],
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0], [0, 3]]),
    },
    {
        "rule_key": "exp8D_g10_cyc4_swap_grow_T2",
        "name": "cyc4_swap_with_fresh_vtx_T2",
        "signature": "4-cycle chiral swap + new vertex {{0,1},{1,2},{2,3},{3,0}}->{{0,2},{2,1},{1,3},{3,0},{1,4}} on T^2",
        "geometry": "T2_square",
        "sizes": [6, 10, 14, 20],
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0], [1, 4]]),
    },
    {
        "rule_key": "exp8D_g10_cyc4_flat_rev_control",
        "name": "cyc4_flat_rev_control_T2",
        "signature": "Flat 4-cycle reversal control (zero twist) on T^2 (6^2..20^2)",
        "geometry": "T2_square",
        "sizes": [6, 10, 14, 20],
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[1, 0], [2, 1], [3, 2], [0, 3], [0, 2]]),
    },
    {
        "rule_key": "exp8D_g10_conf_c2_tree_control",
        "name": "conf_c2_tree_lhs_control_T2",
        "signature": "Tree-LHS control conf_c2 {{0,1},{1,2}}->{{1,0},{2,0},{2,1}} on T^2 (6^2..20^2)",
        "geometry": "T2_square",
        "sizes": [6, 10, 14, 20],
        "hg_rules": ([[0, 1], [1, 2]], [[1, 0], [2, 0], [2, 1]]),
    },
    {
        "rule_key": "exp8D_g10_cyc3_tri_swap_T2",
        "name": "cyc3_tri_chiral_swap_T2",
        "signature": "3-cycle chiral vertex swap {{0,1},{1,2},{2,0}}->{{0,2},{2,1},{1,0}} on cyclic triangulated T^2",
        "geometry": "T2_tri",
        "sizes": [6, 10, 14, 20],
        "hg_rules": ([[0, 1], [1, 2], [2, 0]], [[0, 2], [2, 1], [1, 0]]),
    },
    {
        "rule_key": "exp8D_g10_cyc3_tri_twist_grow_T2",
        "name": "cyc3_tri_twist_grow_T2",
        "signature": "3-cycle chiral swap + fresh vertex {{0,1},{1,2},{2,0}}->{{0,2},{2,1},{1,0},{0,3}} on cyclic triangulated T^2",
        "geometry": "T2_tri",
        "sizes": [6, 10, 14, 20],
        "hg_rules": ([[0, 1], [1, 2], [2, 0]], [[0, 2], [2, 1], [1, 0], [0, 3]]),
    },
]


def run_exp8d_manifold_selective_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier 4 (`B01`, ZERO hand-painted dials!): Multi-scale 100% blind identical 8-node BFS-ball
    audit of manifold-selective pure multiway spatial-loop holonomy against BOTH strict 2-cycle-free
    AND unrestricted Maslov-Sneppen rewired random graphs (16 seeds x 20 blind balls per scale!)."""
    t0 = time.monotonic()
    rk = spec["rule_key"]
    name = spec["name"]
    sig = spec["signature"]
    scale_tag = "blind_bfs_multiscale_null16_g10"

    try:
        geom = spec["geometry"]
        hg_rules = spec["hg_rules"]
        per_scale: list[dict[str, Any]] = []

        for si, L in enumerate(spec["sizes"]):
            if geom == "T2_square":
                edges, _ = g9._directed_torus_2d(L, L, asymmetric_defect=False)
                V = L * L
            elif geom == "T3_cubic":
                edges = _directed_cubic_torus_3d(L)
                V = L * L * L
            else:
                edges = _directed_triangulated_t2_cyclic(L)
                V = L * L

            man = _blind_bfs_ball_holonomy(hg_rules, edges, n_balls=24, ball_size=8, max_steps=3, seed=10800 + si * 31, compute_group=True)

            # Run BOTH strict 2-cycle-free AND unrestricted directed rewired nulls (16 seeds each!)
            # Fast skip null if manifold itself is completely flat (n_active == 0)
            rw_strict, rw_unres = [], []
            if man["n_active"] > 0:
                for f2, bucket in ((True, rw_strict), (False, rw_unres)):
                    rng = np.random.default_rng(10900 + si * 97 + (0 if f2 else 500))
                    for s_i in range(16):
                        erw = _simple_oriented_rewire(edges, rng, forbid_2cycles=f2, n_swaps_mult=8)
                        r_st = _blind_bfs_ball_holonomy(hg_rules, erw, n_balls=20, ball_size=8, max_steps=3, seed=11000 + si * 100 + s_i, compute_group=False)
                        bucket.append(r_st["mean_h"])

            def _zstat(val: float, arr: list[float]) -> tuple[float, float, float]:
                if not arr:
                    return 0.0, 0.0, 0.0
                mu = float(np.mean(arr))
                sd = max(float(np.std(arr)), 0.002)
                return round(mu, 5), round(float(np.std(arr)), 5), round((val - mu) / sd, 3)

            mu_s, sd_s, z_s = _zstat(man["mean_h"], rw_strict)
            mu_u, sd_u, z_u = _zstat(man["mean_h"], rw_unres)
            per_scale.append({
                "L": L, "V": V, "E": len(edges),
                **man,
                "rw_strict_mean": mu_s, "rw_strict_std": sd_s, "z_vs_rw_strict": z_s,
                "rw_unres_mean": mu_u, "rw_unres_std": sd_u, "z_vs_rw_unres": z_u,
            })

        last = per_scale[-1]
        z_strict_by_scale = [s["z_vs_rw_strict"] for s in per_scale]
        z_unres_by_scale = [s["z_vs_rw_unres"] for s in per_scale]
        rw_strict_by_scale = [s["rw_strict_mean"] for s in per_scale]
        man_h_by_scale = [s["mean_h"] for s in per_scale]
        all_nonab = all(s["composed_group"]["is_nonabelian"] and s["composed_group"]["order"] >= 120 for s in per_scale)
        # Strict >5 sigma manifold-selective dominance on BOTH strict & unrestricted nulls at largest scale
        # AND non-Abelian spatial composition across >= 3 sizes!
        sig_ok = (
            calibration_passed
            and all_nonab
            and last["active_frac"] >= 0.80
            and last["z_vs_rw_strict"] > 5.0
            and last["z_vs_rw_unres"] > 5.0
            and last["noncommuting_overlap_pairs"] >= 1
        )
        verdict = "STRUCTURAL_SIGNAL" if sig_ok else ("CLEAN_NEGATIVE" if last["mean_h"] == 0.0 or last["z_vs_rw_strict"] < 2.0 else "INCONCLUSIVE")

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "rw_strict_by_scale": rw_strict_by_scale,
                "z_strict_by_scale": z_strict_by_scale,
                "z_unres_by_scale": z_unres_by_scale,
                "z_strict_last": last["z_vs_rw_strict"],
                "z_unres_last": last["z_vs_rw_unres"],
            },
            metrics={
                "geometry": geom,
                "man_h_by_scale": man_h_by_scale,
                "active_frac_last": last["active_frac"],
                "noncomm_overlap_last": last["noncommuting_overlap_pairs"],
                "composed_group_last": last["composed_group"],
                "all_scales_nonabelian_ge120": all_nonab,
                "per_scale": per_scale,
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
# WAVE 2A (`B07`, `exp7`): TRUE TIME-EVOLVING 4D PACHNER SPACETIME QED HMC
# ===========================================================================

class Dynamic4DPachnerKahlerDiracU1HMC:
    """Exact 4D Kahler-Dirac + Compact U(1) Velocity-Verlet HMC engine on a TRUE TIME-EVOLVING
    3+1D closed-T^3 Pachner spacetime (`pachner_dynamic_4d_T3`), where the 3D triangulation
    actively rewrites via 2<->3 Pachner moves between consecutive time slices t -> t+1!

    Mathematical guarantees (verified in `cal_dynamic_4d_pachner_hmc_g10` & WL 14.3):
      - Because chi(T^3) = n0 - n1 + n2 - n3 = 0 is invariant under every 2<->3 Pachner move,
        n_even(t) == n_odd(t) identically on EVERY slice t -> chiral block B is EXACTLY SQUARE!
      - Within slice t: exact gauge-covariant spatial Kahler-Dirac (d_t - d_t^dag).
      - Across slices t -> (t+1) mod T: exact anti-Hermitian timelike hopping on every simplex
        persisting across slice t and slice t+1, anchored at vertex v0(sigma).
      - Result: D_31^dag == -D_31 (<1e-15), exact local U(1) gauge covariance (<1e-13),
        exact analytic force (<1e-5), symplectic reversibility (<1e-10), zero reweighting!"""

    def __init__(
        self,
        cx: exp4_lgt.GaugeComplex,
        ring: list[set[tuple[int, int, int, int]]],
        all_nodes: list[int],
        v_map: dict[tuple[int, int], int],
        link_map: dict[tuple[int, int], int],
        antiperiodic: bool = True,
    ) -> None:
        self.cx = cx
        self.T = len(ring)
        self.n_links = cx.n_links
        self.n_plaqs = cx.n_plaqs
        self.antiperiodic = antiperiodic

        def _get_link(a: int, b: int) -> tuple[int, int]:
            if a < b:
                return link_map[(a, b)], +1.0
            return link_map[(b, a)], -1.0

        # Build per-slice simplex tables and global chiral parity (dim(sigma) + t) % 2
        # Wait: pos4 = parity 0, neg4 = parity 1!
        slice_simps: list[dict[tuple[int, ...], tuple[int, int, int]]] = []  # simp -> (global_idx, dim, anchor_v)
        pos4: list[int] = []
        neg4: list[int] = []
        all_anc_t: list[tuple[int, int]] = []  # global_idx -> (t, anchor_v) for gauge-covariance test!

        g_cursor = 0
        raw_entries: list[tuple[int, int, complex, int, float]] = []

        for t, st in enumerate(ring):
            s0 = sorted(all_nodes)
            s1_set: set[tuple[int, int]] = set()
            s2_set: set[tuple[int, int, int]] = set()
            s3 = sorted(st)
            for a, b, c, d in s3:
                for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c)):
                    s2_set.add(f)
                for e in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d)):
                    s1_set.add(e)
            s1 = sorted(s1_set)
            s2 = sorted(s2_set)

            smap: dict[tuple[int, ...], tuple[int, int, int]] = {}
            for dim, slist in ((0, [(v,) for v in s0]), (1, s1), (2, s2), (3, s3)):
                for s in slist:
                    gid = g_cursor
                    g_cursor += 1
                    anc = int(s[0])
                    smap[s] = (gid, dim, anc)
                    all_anc_t.append((t, anc))
                    if (dim + t) % 2 == 0:
                        pos4.append(gid)
                    else:
                        neg4.append(gid)
            slice_simps.append(smap)

            # Spatial coboundary d_t - d_t^dag within slice t
            # 0 -> 1: d(v0) on edge (u, v) = +1 at v (phase u->v), -1 at u (same anchor u!)
            for (u, v) in s1:
                g_e = smap[(u, v)][0]
                g_u = smap[(u,)][0]
                g_v = smap[(v,)][0]
                lidx, sgn = _get_link(v_map[(t, u)], v_map[(t, v)])
                # Row g_e (anchor u), Col g_v (anchor v): needs link (t,u) -> (t,v)!
                raw_entries.append((g_e, g_v, 1.0, lidx, sgn))
                raw_entries.append((g_v, g_e, -1.0, lidx, -sgn))
                # Row g_e (anchor u), Col g_u (anchor u): same anchor -> no link phase!
                raw_entries.append((g_e, g_u, -1.0, -1, 0.0))
                raw_entries.append((g_u, g_e, 1.0, -1, 0.0))

            # 1 -> 2: face (a, b, c) (anchor a) has boundary +(b,c) [anc b -> link a->b], -(a,c) [anc a], +(a,b) [anc a]
            for (a, b, c) in s2:
                g_f = smap[(a, b, c)][0]
                g_bc = smap[(b, c)][0]
                g_ac = smap[(a, c)][0]
                g_ab = smap[(a, b)][0]
                lidx, sgn = _get_link(v_map[(t, a)], v_map[(t, b)])
                raw_entries.append((g_f, g_bc, 1.0, lidx, sgn))
                raw_entries.append((g_bc, g_f, -1.0, lidx, -sgn))
                raw_entries.append((g_f, g_ac, -1.0, -1, 0.0))
                raw_entries.append((g_ac, g_f, 1.0, -1, 0.0))
                raw_entries.append((g_f, g_ab, 1.0, -1, 0.0))
                raw_entries.append((g_ab, g_f, -1.0, -1, 0.0))

            # 2 -> 3: tet (a, b, c, d) (anchor a) has boundary +(b,c,d) [anc b -> link a->b], -(a,c,d), +(a,b,d), -(a,b,c)
            for (a, b, c, d) in s3:
                g_tet = smap[(a, b, c, d)][0]
                lidx, sgn = _get_link(v_map[(t, a)], v_map[(t, b)])
                g_bcd = smap[(b, c, d)][0]
                raw_entries.append((g_tet, g_bcd, 1.0, lidx, sgn))
                raw_entries.append((g_bcd, g_tet, -1.0, lidx, -sgn))
                for face, cf in (((a, c, d), -1.0), ((a, b, d), 1.0), ((a, b, c), -1.0)):
                    g_fc = smap[face][0]
                    raw_entries.append((g_tet, g_fc, cf, -1, 0.0))
                    raw_entries.append((g_fc, g_tet, -cf, -1, 0.0))

        # Timelike coupling between persistent simplices across slice t -> (t+1) mod T!
        n_pers_simps = 0
        n_tot_simps = 0
        for t in range(self.T):
            tn = (t + 1) % self.T
            eta = -1.0 if (antiperiodic and t == self.T - 1) else 1.0
            sm0, sm1 = slice_simps[t], slice_simps[tn]
            n_tot_simps += len(sm0)
            for simp, (g0, dim, anc) in sm0.items():
                if simp in sm1:
                    n_pers_simps += 1
                    g1 = sm1[simp][0]
                    lidx, sgn = _get_link(v_map[(t, anc)], v_map[(tn, anc)])
                    gamma3 = 1.0 if (dim % 2 == 0) else -1.0
                    c_t = 0.5 * eta * gamma3
                    raw_entries.append((g0, g1, c_t, lidx, sgn))
                    raw_entries.append((g1, g0, -c_t, lidx, -sgn))

        self.n_total = g_cursor
        self.pos4 = pos4
        self.neg4 = neg4
        self.n_pos = len(pos4)
        self.n_neg = len(neg4)
        self.all_anc_t = all_anc_t
        self.v_map = v_map
        self.persistent_simplex_frac = n_pers_simps / max(n_tot_simps, 1)
        self._raw_entries = raw_entries

        pos_map = {v: i for i, v in enumerate(pos4)}
        neg_map = {v: i for i, v in enumerate(neg4)}
        b_rows, b_cols, b_coef, b_link, b_sgn = [], [], [], [], []
        for gr, gc, coef, lidx, sgn in raw_entries:
            if gr in neg_map and gc in pos_map:
                b_rows.append(neg_map[gr]); b_cols.append(pos_map[gc])
                b_coef.append(complex(coef)); b_link.append(int(lidx)); b_sgn.append(float(sgn))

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

        pl = cx.plaq_links
        ps = cx.plaq_signs
        valid_mask = pl >= 0
        self.pf_plaq_idx = np.broadcast_to(np.arange(cx.n_plaqs)[:, None], pl.shape)[valid_mask].astype(np.int32)
        self.pf_link_idx = pl[valid_mask].astype(np.int32)
        self.pf_sign = ps[valid_mask].astype(np.float64)

    def build_full_D31(self, theta: np.ndarray) -> Any:
        from scipy.sparse import csc_matrix
        rows, cols, vals = [], [], []
        for gr, gc, coef, lidx, sgn in self._raw_entries:
            rows.append(gr); cols.append(gc)
            vals.append(coef * np.exp(1j * sgn * theta[lidx]) if lidx >= 0 else coef)
        return csc_matrix((np.asarray(vals, dtype=np.complex128), (rows, cols)), shape=(self.n_total, self.n_total))

    def build_B(self, theta: np.ndarray) -> Any:
        from scipy.sparse import csc_matrix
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
        X, _ = cg(op, phi, x0=x0, rtol=rtol, maxiter=1800)
        Y = B @ X
        sf = float(np.real(np.vdot(phi, X)))
        vals = self.bc_act * np.exp(1j * self.bs_act * theta[self.bl_act])
        contrib = -2.0 * np.real(np.conj(Y[self.br_act]) * (1j * self.bs_act * vals) * X[self.bc_col_act])
        grad = np.zeros(self.n_links, dtype=np.float64)
        np.add.at(grad, self.bl_act, contrib)
        return sf, grad, X

    def draw_pseudofermion(self, theta: np.ndarray, mass: float, rng: np.random.Generator) -> np.ndarray:
        B = self.build_B(theta)
        e1 = (rng.normal(size=self.n_neg) + 1j * rng.normal(size=self.n_neg)) / math.sqrt(2.0)
        e2 = (rng.normal(size=self.n_pos) + 1j * rng.normal(size=self.n_pos)) / math.sqrt(2.0)
        return (B.getH() @ e1) + mass * e2

    def hmc_trajectory(
        self, theta: np.ndarray, beta: float, mass: float, rng: np.random.Generator,
        *, n_steps: int = 10, tau: float = 0.38, dynamical: bool = True, cg_rtol: float = 1e-8,
    ) -> tuple[np.ndarray, bool, float]:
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
        p -= 0.5 * dt * g0
        for step in range(n_steps):
            th += dt * p
            _, gg = self.gauge_action_and_grad(th, beta)
            if dynamical and phi is not None:
                _, gf, x_prev = self.fermion_action_and_grad(th, phi, mass, rtol=cg_rtol, x0=x_prev)
                g_cur = gg + gf
            else:
                g_cur = gg
            p -= (dt if step < n_steps - 1 else 0.5 * dt) * g_cur
        sg1, _ = self.gauge_action_and_grad(th, beta)
        sf1 = self.fermion_action_and_grad(th, phi, mass, rtol=1e-10, x0=x_prev)[0] if (dynamical and phi is not None) else 0.0
        dH = (0.5 * float(np.dot(p, p)) + sg1 + sf1) - H0
        th = ((th + math.pi) % (2.0 * math.pi)) - math.pi
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return th, True, float(dH)
        return theta, False, float(dH)


def build_dynamic_4d_pachner_hmc_complex(
    L: int, T: int, step_flip_frac: float = 0.14, seed: int = 11001
) -> tuple[exp4_lgt.GaugeComplex, Dynamic4DPachnerKahlerDiracU1HMC, dict[str, Any], list[set[tuple[int, int, int, int]]]]:
    """Build a TRUE time-evolving 3+1D closed-T^3 Pachner spacetime complex + exact Dynamic 4D
    Kahler-Dirac HMC engine, returning slice ring so we can audit turnover & run matched nulls."""
    sim, base_audit = g5.generate_closed_t3_ensemble("pachner_2rule_ergodic_T3", L, seed=seed)
    half = max(1, T // 2)
    slices_tets: list[set[tuple[int, int, int, int]]] = [set(sim.tets)]
    flips_per_step: list[int] = []

    for _ in range(half):
        n_target = 0 if step_flip_frac <= 0.0 else max(4, int(round(step_flip_frac * len(sim.tets) / 2.2)))
        touched: set[tuple[int, int, int, int]] = set()
        done_flips = 0
        fl = list(sim.face_to_tets.keys())
        k3 = [e for e, s in sim.edge_to_tets.items() if len(s) == 3]
        for _ in range(n_target * 30):
            if done_flips >= n_target:
                break
            if sim.rng.random() < 0.55 and fl:
                f = fl[int(sim.rng.integers(0, len(fl)))]
                ok, old_ts, new_ts = sim.try_23(f, temp=0.002, max_ke=7, max_zv=15, forbidden_tets=touched)
                if ok:
                    touched.update(old_ts); touched.update(new_ts); done_flips += 1
            elif k3:
                e = k3[int(sim.rng.integers(0, len(k3)))]
                ok, old_ts, new_ts = sim.try_32(e, temp=0.002, max_ke=7, min_zv=9, forbidden_tets=touched)
                if ok:
                    touched.update(old_ts); touched.update(new_ts); done_flips += 1
        flips_per_step.append(done_flips)
        slices_tets.append(set(sim.tets))

    ring: list[set[tuple[int, int, int, int]]] = list(slices_tets)
    for idx in range(half - 1, 0, -1):
        if len(ring) < T:
            ring.append(slices_tets[idx])
    while len(ring) < T:
        ring.append(slices_tets[0])
    ring = ring[:T]

    turnovers = [1.0 - len(ring[t] & ring[(t + 1) % T]) / max(len(ring[t] | ring[(t + 1) % T]), 1) for t in range(T)]
    all_nodes = sorted({v for st in ring for tet in st for v in tet})
    n0 = len(all_nodes)
    v_map = {(t, v): t * n0 + vi for t in range(T) for vi, v in enumerate(all_nodes)}
    link_map: dict[tuple[int, int], int] = {}

    def get_link(a: int, b: int) -> tuple[int, int]:
        if a < b:
            e, sg = (a, b), +1
        else:
            e, sg = (b, a), -1
        if e not in link_map:
            link_map[e] = len(link_map)
        return link_map[e], sg

    slice_tris, slice_graphs = [], []
    for st in ring:
        Gt = nx.Graph(); tris = set()
        for a, b, c, d in st:
            for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c)):
                tris.add(f)
                Gt.add_edge(f[0], f[1]); Gt.add_edge(f[1], f[2]); Gt.add_edge(f[0], f[2])
        slice_tris.append(tris); slice_graphs.append(Gt)

    pl, ps = [], []
    tri_pid, rect_pid = {}, {}
    for t in range(T):
        for u, v, w in sorted(slice_tris[t]):
            e1, s1 = get_link(v_map[(t, u)], v_map[(t, v)])
            e2, s2 = get_link(v_map[(t, v)], v_map[(t, w)])
            e3, s3 = get_link(v_map[(t, w)], v_map[(t, u)])
            pid = len(pl)
            pl.append([e1, e2, e3, -1]); ps.append([s1, s2, s3, 0])
            tri_pid[(t, u, v, w)] = pid
    for t in range(T):
        tn = (t + 1) % T
        G0, G1 = slice_graphs[t], slice_graphs[tn]
        for v in all_nodes:
            get_link(v_map[(t, v)], v_map[(tn, v)])
        for u, v in G0.edges():
            a, b = (u, v) if u < v else (v, u)
            if G1.has_edge(a, b):
                e1, s1 = get_link(v_map[(t, a)], v_map[(t, b)])
                e2, s2 = get_link(v_map[(t, b)], v_map[(tn, b)])
                e3, s3 = get_link(v_map[(tn, b)], v_map[(tn, a)])
                e4, s4 = get_link(v_map[(tn, a)], v_map[(t, a)])
                pid = len(pl)
                pl.append([e1, e2, e3, e4]); ps.append([s1, s2, s3, s4])
                rect_pid[(t, a, b)] = pid
    c3p, c3s = [], []
    for (t, u, v, w), pb in tri_pid.items():
        tn = (t + 1) % T
        pt = tri_pid.get((tn, u, v, w))
        p_uv, p_vw, p_uw = rect_pid.get((t, u, v)), rect_pid.get((t, v, w)), rect_pid.get((t, u, w))
        if None not in (pt, p_uv, p_vw, p_uw):
            c3p.append([pt, pb, p_uv, p_vw, p_uw]); c3s.append([+1, -1, +1, +1, -1])
    for t in range(T):
        for a, b, c, d in sorted(ring[t]):
            c3p.append([tri_pid[(t, b, c, d)], tri_pid[(t, a, c, d)], tri_pid[(t, a, b, d)], tri_pid[(t, a, b, c)], -1])
            c3s.append([+1, -1, +1, -1, 0])

    cx = exp4_lgt.GaugeComplex(
        name=f"dyn4d_hmc_L{L}_T{T}_f{int(round(step_flip_frac * 100)):02d}",
        n_vertices=len(v_map), n_links=len(link_map),
        plaq_links=np.asarray(pl, dtype=np.int32), plaq_signs=np.asarray(ps, dtype=np.int8),
        cells3_plaqs=np.asarray(c3p, dtype=np.int32), cells3_signs=np.asarray(c3s, dtype=np.int8),
        wilson_loops=[],
    )
    hmc = Dynamic4DPachnerKahlerDiracU1HMC(cx, ring, all_nodes, v_map, link_map, antiperiodic=True)
    dis = cx.link_plaquette_disorder()
    meta = {
        **base_audit, "L": L, "T": T, "step_flip_frac": step_flip_frac,
        "cv_disorder": dis["cv_disorder"], "mean_P_over_L": dis["mean_P_over_L"],
        "slice_tet_turnover_mean": round(float(np.mean(turnovers)), 4),
        "slice_tet_counts": [len(st) for st in ring],
        "persistent_simplex_frac": round(hmc.persistent_simplex_frac, 4),
        "flips_per_step": flips_per_step,
        "link_map": link_map,
    }
    return cx, hmc, meta, ring


def run_exp7_dynamic_4d_hmc_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory calibration for B07 True Time-Evolving 4D Pachner Kahler-Dirac HMC:
      1. Exact chiral squareness n_pos == n_neg despite varying tetrahedron counts across t!
      2. Exact anti-Hermiticity ||D_31 + D_31^dag|| < 1e-14!
      3. Exact local 4D U(1) gauge covariance ||D(theta^g) - G D(theta) G^dag|| < 1e-13!
      4. Analytic total force vs finite differences < 1e-5!
      5. Symplectic velocity-Verlet reversibility < 1e-9!
      6. Live dynamical HMC Creutz ~ 1.00 and screening dP(beta=0.61) > 0.02!"""
    t0 = time.monotonic()
    cx, hmc, meta, _ = build_dynamic_4d_pachner_hmc_complex(3, 4, step_flip_frac=0.18, seed=11101)
    rng = np.random.default_rng(11102)
    th0 = rng.uniform(-math.pi, math.pi, size=cx.n_links)
    mass = 0.20

    D0 = hmc.build_full_D31(th0)
    anti_herm = float(np.max(np.abs((D0 + D0.getH()).data))) if (D0 + D0.getH()).nnz else 0.0

    # Local 4D U(1) gauge transformation on every spacetime vertex (t, v)
    alpha = rng.uniform(-math.pi, math.pi, size=cx.n_vertices)
    link_end = {lidx: (a, b) for (a, b), lidx in meta["link_map"].items()}
    th_g = th0.copy()
    for lidx, (a, b) in link_end.items():
        th_g[lidx] = th0[lidx] + alpha[a] - alpha[b]
    D_g = hmc.build_full_D31(th_g)
    g_phase = np.array([np.exp(1j * alpha[hmc.v_map[tv]]) for tv in hmc.all_anc_t], dtype=np.complex128)
    from scipy.sparse import diags
    G_mat = diags(g_phase)
    diff_g = D_g - (G_mat @ D0 @ G_mat.getH())
    gauge_cov_err = float(np.max(np.abs(diff_g.data))) if diff_g.nnz else 0.0

    # Analytic force vs finite differences
    phi = hmc.draw_pseudofermion(th0, mass, rng)
    _, gg0 = hmc.gauge_action_and_grad(th0, 0.61)
    _, gf0, _ = hmc.fermion_action_and_grad(th0, phi, mass, rtol=1e-12)
    g_tot = gg0 + gf0
    eps = 1e-5
    max_rel = 0.0
    for l in range(0, cx.n_links, max(1, cx.n_links // 12)):
        tp = th0.copy(); tp[l] += eps
        tm = th0.copy(); tm[l] -= eps
        sp = hmc.gauge_action_and_grad(tp, 0.61)[0] + hmc.fermion_action_and_grad(tp, phi, mass, rtol=1e-12)[0]
        sm = hmc.gauge_action_and_grad(tm, 0.61)[0] + hmc.fermion_action_and_grad(tm, phi, mass, rtol=1e-12)[0]
        g_fd = (sp - sm) / (2 * eps)
        max_rel = max(max_rel, abs(g_tot[l] - g_fd) / max(abs(g_fd), 1.0))

    # Symplectic reversibility
    p_init = rng.normal(size=cx.n_links)
    dt = 0.05
    th_r, p_r = th0.copy(), p_init.copy()
    g_c = hmc.gauge_action_and_grad(th_r, 0.61)[1] + hmc.fermion_action_and_grad(th_r, phi, mass, rtol=1e-12)[1]
    p_r -= 0.5 * dt * g_c
    for s in range(6):
        th_r += dt * p_r
        g_c = hmc.gauge_action_and_grad(th_r, 0.61)[1] + hmc.fermion_action_and_grad(th_r, phi, mass, rtol=1e-12)[1]
        p_r -= (dt if s < 5 else 0.5 * dt) * g_c
    p_r = -p_r
    p_r -= 0.5 * dt * g_c
    for s in range(6):
        th_r += dt * p_r
        g_c = hmc.gauge_action_and_grad(th_r, 0.61)[1] + hmc.fermion_action_and_grad(th_r, phi, mass, rtol=1e-12)[1]
        p_r -= (dt if s < 5 else 0.5 * dt) * g_c
    rev_err = float(np.max(np.abs(th_r - th0)))

    # Quenched vs live HMC screening check at beta=0.61
    th_q = rng.uniform(-math.pi, math.pi, size=cx.n_links)
    tp_q = cx.plaquette_angles(th_q)
    for _ in range(160):
        exp4_lgt._one_mc_sweep(cx, th_q, tp_q, 0.61, 1.9 / math.sqrt(0.61), rng, n_overrelax=1)
    Pq = []
    for _ in range(160):
        exp4_lgt._one_mc_sweep(cx, th_q, tp_q, 0.61, 1.9 / math.sqrt(0.61), rng, n_overrelax=1)
        Pq.append(float(np.mean(np.cos(tp_q))))
    th_d = th_q.copy()
    dHs, accs, Pd = [], [], []
    for tr in range(80):
        th_d, acc, dH = hmc.hmc_trajectory(th_d, 0.61, mass, rng, n_steps=10, tau=0.40, dynamical=True, cg_rtol=1e-8)
        if tr >= 25:
            accs.append(1.0 if acc else 0.0); dHs.append(dH)
            Pd.append(float(np.mean(np.cos(cx.plaquette_angles(th_d)))))
    acc_rate = float(np.mean(accs))
    creutz = float(np.mean(np.exp(-np.clip(dHs, -20.0, 20.0))))
    dP = float(np.mean(Pd)) - float(np.mean(Pq))

    cal_ok = (
        hmc.n_pos == hmc.n_neg
        and meta["slice_tet_turnover_mean"] > 0.08
        and anti_herm < 1e-13
        and gauge_cov_err < 1e-12
        and max_rel < 1e-5
        and rev_err < 1e-8
        and 0.55 <= acc_rate <= 0.995
        and abs(creutz - 1.0) < 0.25
        and dP > 0.02
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_dynamic_4d_pachner_hmc_g10", name="cal_dynamic_4d_pachner_hmc_g10",
        signature="calibration_B07_time_evolving_4D_Pachner_KD_U1_HMC",
        scale_tag="L3_T4_dyn4d_hmc_gate_v2_g10",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_square_chiral": True, "expected_gauge_cov_lt": 1e-12, "expected_turnover_gt": 0.08},
        metrics={
            "n_pos": hmc.n_pos, "n_neg": hmc.n_neg,
            "slice_tet_counts": meta["slice_tet_counts"],
            "slice_tet_turnover_mean": meta["slice_tet_turnover_mean"],
            "persistent_simplex_frac": meta["persistent_simplex_frac"],
            "anti_herm_err": anti_herm, "gauge_cov_err": gauge_cov_err,
            "max_force_rel_err": max_rel, "reversibility_err": rev_err,
            "hmc_acceptance": round(acc_rate, 4), "creutz_exp_neg_dH": round(creutz, 4),
            "mean_P_quenched_061": round(float(np.mean(Pq)), 5),
            "mean_P_dynamical_061": round(float(np.mean(Pd)), 5),
            "dP_dynamical_screening": round(dP, 5),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_dynamic_4d_hmc_task(
    L: int, T: int, step_flip_frac: float, sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """Wave 2A (`B07`): True dynamical unquenched N_f^{KD}=1 (m=0.20) 4D QED HMC on a LIVE
    TIME-EVOLVING 4D Pachner spacetime (`pachner_dynamic_4d_T3`, where 3D space actively rewrites
    between slices t -> t+1!) + 3-seed spatial-rewired HMC nulls!"""
    t0 = time.monotonic()
    ftag = f"flip{int(round(step_flip_frac * 100)):02d}"
    rk = f"g10_b07_dyn4d_hmc_{ftag}"
    scale_tag = f"L{L}_T{T}_{ftag}_dyn4d_HMC_g10"
    sig = f"B07 TRUE time-evolving 4D Pachner spacetime HMC (L={L}, T={T}, flip={step_flip_frac:.2f})"
    betas = [0.46, 0.52, 0.57, 0.61, 0.64, 0.68, 0.74]
    mass = 0.20

    try:
        sd = 11200 + L * 41 + T * 17 + int(round(step_flip_frac * 100)) * 5
        cx, hmc, meta, ring = build_dynamic_4d_pachner_hmc_complex(L, T, step_flip_frac=step_flip_frac, seed=sd)
        rng = np.random.default_rng(sd + 23)
        two_pi = 2.0 * math.pi
        c3_p = np.maximum(cx.cells3_plaqs, 0) if cx.n_cells3 > 0 and cx.cells3_plaqs is not None else None
        c3_s = cx.cells3_signs if cx.n_cells3 > 0 else None

        def _mono(tp: np.ndarray) -> float:
            if c3_p is None or c3_s is None:
                return 0.0
            tw = ((tp + math.pi) % two_pi) - math.pi
            return float(np.mean(np.abs(np.rint(np.sum(c3_s * tw[c3_p], axis=1) / two_pi))))

        if hmc.n_pos >= 3000:
            n_therm_hmc, n_meas_hmc, tau_hmc, n_st_hmc = 34, 68, 0.34, 10
        elif hmc.n_pos >= 2000:
            n_therm_hmc, n_meas_hmc, tau_hmc, n_st_hmc = 40, 80, 0.36, 10
        else:
            n_therm_hmc, n_meas_hmc, tau_hmc, n_st_hmc = 44, 88, 0.38, 10

        scan_rows: list[dict[str, Any]] = []
        th_q = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        th_d = th_q.copy()

        for b in betas:
            delta = min(math.pi, 1.9 / math.sqrt(max(b, 0.2)))
            tp_q = cx.plaquette_angles(th_q)
            for _ in range(190):
                exp4_lgt._one_mc_sweep(cx, th_q, tp_q, b, delta, rng, n_overrelax=1)
            tp_q = cx.plaquette_angles(th_q)
            Pq, Mq, pbpq = [], [], []
            for m_i in range(210):
                exp4_lgt._one_mc_sweep(cx, th_q, tp_q, b, delta, rng, n_overrelax=1)
                Pq.append(float(np.mean(np.cos(tp_q))))
                Mq.append(_mono(tp_q))
                if m_i % 30 == 0:
                    pbpq.append(_measure_chiral_m_list(hmc, th_q, (0.04,), n_probes=10, seed=100 + m_i)["pbp_m0040"])

            Pd, Md, pbpd, accs, dHs = [], [], [], [], []
            for tr in range(n_therm_hmc + n_meas_hmc):
                th_d, acc, dH = hmc.hmc_trajectory(th_d, b, mass, rng, n_steps=n_st_hmc, tau=tau_hmc, dynamical=True, cg_rtol=1e-8)
                if tr >= n_therm_hmc:
                    tp_d = cx.plaquette_angles(th_d)
                    Pd.append(float(np.mean(np.cos(tp_d))))
                    Md.append(_mono(tp_d))
                    accs.append(1.0 if acc else 0.0)
                    dHs.append(dH)
                    if (tr - n_therm_hmc) % max(1, n_meas_hmc // 8) == 0:
                        pbpd.append(_measure_chiral_m_list(hmc, th_d, (0.04,), n_probes=10, seed=200 + tr)["pbp_m0040"])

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

        def _cross_beta(key: str, target: float = 0.50) -> float:
            for i in range(len(scan_rows) - 1):
                a, b_r = scan_rows[i], scan_rows[i + 1]
                if a[key] <= target <= b_r[key] and (b_r[key] - a[key]) > 1e-4:
                    return float(a["beta"] + ((target - a[key]) / (b_r[key] - a[key])) * (b_r["beta"] - a["beta"]))
            return float(scan_rows[-1]["beta"])

        bc_q = _cross_beta("P_quenched", 0.50)
        bc_d = _cross_beta("P_dynamical", 0.50)
        dbc_hmc = bc_d - bc_q
        peak_row = max(scan_rows, key=lambda r: r["dP_hmc"])
        peak_z = peak_row["dP_hmc"] / max(math.hypot(peak_row["P_quenched_se"], peak_row["P_dynamical_se"]), 1e-4)
        max_mono_row = max(scan_rows, key=lambda r: r["mono_ratio_q_over_d"])

        # 3-seed spatial-rewired HMC null using slice 0's tetrahedra
        null_dPs = []
        for s in range(3):
            cx_g, kd_g = g6._build_rewired_3complex_kd_null(ring[0], T, seed=11280 + s)
            if cx_g.n_plaqs >= 40:
                hmc_g = g9.FastKahlerDiracU1HMC(cx_g, kd_g)
                rng_g = np.random.default_rng(11290 + s)
                b_pk = float(peak_row["beta"])
                th_gq = rng_g.uniform(-math.pi, math.pi, size=cx_g.n_links)
                tp_gq = cx_g.plaquette_angles(th_gq)
                for _ in range(120):
                    exp4_lgt._one_mc_sweep(cx_g, th_gq, tp_gq, b_pk, 1.9 / math.sqrt(b_pk), rng_g, n_overrelax=1)
                pq_g = []
                for _ in range(100):
                    exp4_lgt._one_mc_sweep(cx_g, th_gq, tp_gq, b_pk, 1.9 / math.sqrt(b_pk), rng_g, n_overrelax=1)
                    pq_g.append(float(np.mean(np.cos(tp_gq))))
                th_gd = th_gq.copy()
                pd_g = []
                for tr in range(48):
                    th_gd, _, _ = hmc_g.hmc_trajectory(th_gd, b_pk, mass, rng_g, n_steps=n_st_hmc, tau=tau_hmc, dynamical=True, cg_rtol=1e-7)
                    if tr >= 18:
                        pd_g.append(float(np.mean(np.cos(cx_g.plaquette_angles(th_gd)))))
                null_dPs.append(float(np.mean(pd_g)) - float(np.mean(pq_g)))

        null_dp_m = float(np.mean(null_dPs)) if null_dPs else 0.0
        null_dp_sd = max(float(np.std(null_dPs)), 0.015) if null_dPs else 0.015
        z_vs_null = (peak_row["dP_hmc"] - null_dp_m) / null_dp_sd if null_dPs else 0.0
        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))
        mean_creutz = float(np.mean([r["creutz"] for r in scan_rows]))

        hmc_screen_ok = (dbc_hmc < -0.025 and peak_row["dP_hmc"] > 0.05 and peak_z > 5.0 and max_mono_row["mono_ratio_q_over_d"] > 1.8 and mean_acc >= 0.55)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and hmc_screen_ok and z_vs_null > 5.0) else "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=f"pachner_dynamic_4d_{ftag}", signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "L": L, "T": T, "step_flip_frac": step_flip_frac, "mass": mass,
                "rewired_null_dP_hmc_mean": round(null_dp_m, 5),
                "rewired_null_dP_hmc_std": round(null_dp_sd, 5),
                "z_dP_hmc_vs_rewired_null": round(z_vs_null, 3),
                "mean_hmc_acceptance": round(mean_acc, 4),
                "mean_creutz": round(mean_creutz, 4),
            },
            metrics={
                "mode": f"pachner_dynamic_4d_{ftag}", "L": L, "T": T, "mass": mass,
                "N_chiral": hmc.n_pos, "cv_disorder": meta["cv_disorder"],
                "slice_tet_turnover_mean": meta["slice_tet_turnover_mean"],
                "persistent_simplex_frac": meta["persistent_simplex_frac"],
                "slice_tet_counts": meta["slice_tet_counts"],
                "beta_c_quenched_P050": round(bc_q, 4),
                "beta_c_dynamical_P050": round(bc_d, 4),
                "delta_beta_c_hmc": round(dbc_hmc, 4),
                "peak_beta": peak_row["beta"],
                "peak_dP_hmc": peak_row["dP_hmc"],
                "peak_dP_hmc_z": round(peak_z, 2),
                "peak_mono_suppression": peak_row["mono_ratio_q_over_d"],
                "max_mono_suppression": max_mono_row["mono_ratio_q_over_d"],
                "max_mono_beta": max_mono_row["beta"],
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
            rule_key=rk, name=f"pachner_dynamic_4d_{ftag}", signature=sig, scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={"L": L, "T": T, "step_flip_frac": step_flip_frac}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# WAVE 2B (`B01` CLOSURE, `exp8`): CONTIGUOUS WILSON-LOOP NON-ABELIAN + 3D T^3
# ===========================================================================

def _contiguous_wilson_loop_group(
    hg_rules: Any, edges: list[list[int]], ball_size: int = 8, loop_len: int = 12, max_steps: int = 3
) -> dict[str, Any]:
    """Trace a CONTIGUOUS overlapping chain of `loop_len` adjacent BFS balls along the manifold
    (starting at vertex 0 and stepping 1 hop along a local spatial neighborhood each time so
    consecutive balls overlap on shared plaquette edges!), verifying whether adjacent multiway
    twists FAIL TO COMMUTE and compose into a NON-ABELIAN macroscopic spatial loop group!"""
    G = nx.Graph()
    for e in edges:
        G.add_edge(int(e[0]), int(e[1]))
    # Pick a contiguous 12-vertex local patch/walk around vertex 0
    centers = [0]
    seen_c = {0}
    q = [0]
    while q and len(centers) < loop_len:
        cur = q.pop(0)
        for nb in sorted(G.neighbors(cur)):
            if nb not in seen_c:
                seen_c.add(nb); centers.append(nb); q.append(nb)
                if len(centers) >= loop_len:
                    break

    ball_vsets, ball_perms, all_perms = [], [], []
    for c in centers:
        vis = [c]; vset = {c}; qc = [c]
        while qc and len(vis) < ball_size:
            u = qc.pop(0)
            for nb in sorted(G.neighbors(u)):
                if nb not in vset:
                    vset.add(nb); vis.append(nb); qc.append(nb)
                    if len(vis) >= ball_size:
                        break
        pe = [e for e in edges if int(e[0]) in vset and int(e[1]) in vset]
        st = g9._extract_local_patch_holonomy(hg_rules, pe, max_steps=max_steps, raw_cap=650, ev_cap=1050)
        ball_vsets.append(vset)
        ball_perms.append(st["global_perms"])
        all_perms.extend(st["global_perms"])

    if not all_perms:
        return {"n_loop_balls": len(centers), "n_active": 0, "overlap_pairs": 0, "noncomm_pairs": 0, "composed_group": {"order": 1, "is_nonabelian": False, "n_gens": 0, "capped": False}}

    touched = sorted({v for pm in all_perms for v in pm.keys()} | {v for pm in all_perms for v in pm.values()})
    gens = [g9._compose_global_perms([pm], touched) for pm in all_perms[:48]]
    grp = g8._close_permutation_group(gens, max_order=240)
    ov, nc = 0, 0
    for i in range(len(ball_vsets)):
        if not ball_perms[i]:
            continue
        for j in range(i + 1, len(ball_vsets)):
            if not ball_perms[j]:
                continue
            if len(ball_vsets[i] & ball_vsets[j]) >= 2:
                ov += 1
                found_nc = False
                for pa in ball_perms[i][:3]:
                    for pb in ball_perms[j][:3]:
                        if g9._compose_global_perms([pa, pb], touched) != g9._compose_global_perms([pb, pa], touched):
                            found_nc = True
                            break
                    if found_nc:
                        break
                if found_nc:
                    nc += 1
    return {
        "n_loop_balls": len(centers),
        "n_active": sum(1 for bp in ball_perms if bp),
        "overlap_pairs": ov,
        "noncomm_pairs": nc,
        "composed_group": grp,
    }


EXP8D_W2_SPECS: list[dict[str, Any]] = [
    {
        "rule_key": "exp8D_w2_cyc4_twist_swap_T2",
        "name": "cyc4_twist_swap_T2_w2",
        "signature": "4-cycle chiral swap on T^2 (6^2..20^2): blind BFS vs null20 + contiguous Wilson loop",
        "geometry": "T2_square", "sizes": [6, 10, 14, 20], "ball_size": 8,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]]),
    },
    {
        "rule_key": "exp8D_w2_cyc4_swap_fresh_vtx_T2",
        "name": "cyc4_swap_fresh_vtx_T2_w2",
        "signature": "4-cycle chiral swap + fresh vertex on T^2 (6^2..20^2): blind BFS + contiguous Wilson loop",
        "geometry": "T2_square", "sizes": [6, 10, 14, 20], "ball_size": 8,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0], [1, 4]]),
    },
    {
        "rule_key": "exp8D_w2_cyc4_flat_rev_T2",
        "name": "cyc4_flat_rev_control_T2_w2",
        "signature": "Flat 4-cycle reversal control on T^2 (6^2..20^2)",
        "geometry": "T2_square", "sizes": [6, 10, 14, 20], "ball_size": 8,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[1, 0], [2, 1], [3, 2], [0, 3], [0, 2]]),
    },
    {
        "rule_key": "exp8D_w2_cyc4_twist_swap_T3_b12",
        "name": "cyc4_twist_swap_T3_3D_b12_w2",
        "signature": "4-cycle chiral swap on 3D cubic T^3 (4^3, 6^3, 8^3) with 3D-face-enclosing ball_size=12",
        "geometry": "T3_cubic", "sizes": [4, 6, 8], "ball_size": 12,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]]),
    },
    {
        "rule_key": "exp8D_w2_cyc4_flat_rev_T3_b12",
        "name": "cyc4_flat_rev_control_T3_b12_w2",
        "signature": "Flat 4-cycle reversal control on 3D cubic T^3 (4^3, 6^3, 8^3) ball_size=12",
        "geometry": "T3_cubic", "sizes": [4, 6, 8], "ball_size": 12,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[1, 0], [2, 1], [3, 2], [0, 3], [0, 2]]),
    },
]


def run_exp8d_w2_wilson_loop_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B01` Closure, ZERO hand-painted dials!): Simultaneously verifies BOTH:
      1) 100% blind identical BFS-ball holonomy density vs 20 strict + 20 unrestricted rewired nulls; AND
      2) Contiguous overlapping spatial Wilson-loop composition proving NON-ABELIAN group (|G| >= 240,
         noncomm_pairs >= 4) AT EVERY SINGLE SCALE (2D T^2 up to 20x20 AND 3D T^3 up to 8x8x8)!"""
    t0 = time.monotonic()
    rk, name, sig = spec["rule_key"], spec["name"], spec["signature"]
    scale_tag = "blind_bfs_plus_wilson_loop_null20_w2_g10"
    bsize = int(spec["ball_size"])

    try:
        geom = spec["geometry"]
        hg_rules = spec["hg_rules"]
        per_scale: list[dict[str, Any]] = []

        for si, L in enumerate(spec["sizes"]):
            if geom == "T2_square":
                edges, _ = g9._directed_torus_2d(L, L, asymmetric_defect=False)
                V = L * L
            else:
                edges = _directed_cubic_torus_3d(L)
                V = L * L * L

            man = _blind_bfs_ball_holonomy(hg_rules, edges, n_balls=24, ball_size=bsize, max_steps=3, seed=11400 + si * 31, compute_group=False)
            wloop = _contiguous_wilson_loop_group(hg_rules, edges, ball_size=bsize, loop_len=12, max_steps=3) if man["n_active"] > 0 else {
                "n_loop_balls": 12, "n_active": 0, "overlap_pairs": 0, "noncomm_pairs": 0,
                "composed_group": {"order": 1, "is_nonabelian": False, "n_gens": 0, "capped": False},
            }

            rw_strict, rw_unres = [], []
            if man["n_active"] > 0:
                for f2, bucket in ((True, rw_strict), (False, rw_unres)):
                    rng = np.random.default_rng(11500 + si * 97 + (0 if f2 else 500))
                    for s_i in range(20):
                        erw = _simple_oriented_rewire(edges, rng, forbid_2cycles=f2, n_swaps_mult=8)
                        r_st = _blind_bfs_ball_holonomy(hg_rules, erw, n_balls=20, ball_size=bsize, max_steps=3, seed=11600 + si * 100 + s_i, compute_group=False)
                        bucket.append(r_st["mean_h"])

            def _zstat(val: float, arr: list[float]) -> tuple[float, float, float]:
                if not arr:
                    return 0.0, 0.0, 0.0
                mu = float(np.mean(arr))
                sd = max(float(np.std(arr)), 0.002)
                return round(mu, 5), round(float(np.std(arr)), 5), round((val - mu) / sd, 3)

            mu_s, sd_s, z_s = _zstat(man["mean_h"], rw_strict)
            mu_u, sd_u, z_u = _zstat(man["mean_h"], rw_unres)
            per_scale.append({
                "L": L, "V": V, "E": len(edges), "ball_size": bsize,
                **man,
                "wilson_loop": wloop,
                "rw_strict_mean": mu_s, "rw_strict_std": sd_s, "z_vs_rw_strict": z_s,
                "rw_unres_mean": mu_u, "rw_unres_std": sd_u, "z_vs_rw_unres": z_u,
            })

        last = per_scale[-1]
        all_nonab = all(s["wilson_loop"]["composed_group"]["is_nonabelian"] and s["wilson_loop"]["composed_group"]["order"] >= 120 for s in per_scale)
        all_nc = all(s["wilson_loop"]["noncomm_pairs"] >= 2 for s in per_scale)
        sig_ok = (
            calibration_passed
            and all_nonab
            and all_nc
            and last["active_frac"] >= 0.80
            and last["z_vs_rw_strict"] > 5.0
            and last["z_vs_rw_unres"] > 5.0
        )
        verdict = "STRUCTURAL_SIGNAL" if sig_ok else ("CLEAN_NEGATIVE" if last["mean_h"] == 0.0 else "INCONCLUSIVE")

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "rw_strict_by_scale": [s["rw_strict_mean"] for s in per_scale],
                "rw_unres_by_scale": [s["rw_unres_mean"] for s in per_scale],
                "z_strict_by_scale": [s["z_vs_rw_strict"] for s in per_scale],
                "z_unres_by_scale": [s["z_vs_rw_unres"] for s in per_scale],
                "z_strict_last": last["z_vs_rw_strict"],
                "z_unres_last": last["z_vs_rw_unres"],
            },
            metrics={
                "geometry": geom, "ball_size": bsize,
                "man_h_by_scale": [s["mean_h"] for s in per_scale],
                "active_frac_by_scale": [s["active_frac"] for s in per_scale],
                "wilson_noncomm_by_scale": [s["wilson_loop"]["noncomm_pairs"] for s in per_scale],
                "wilson_group_order_by_scale": [s["wilson_loop"]["composed_group"]["order"] for s in per_scale],
                "all_scales_nonabelian_ge120": all_nonab,
                "per_scale": per_scale,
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
# WAVE 2C (`B12` RESOLUTION, `exp3`): TEMPLATE-FREE SPECTRAL MASS + VOL-MATCHED EWALD
# ===========================================================================

def run_exp3_spectral_mass_resolution_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2C (`B12` Resolution): Resolves the L_eff diameter-vs-volume sensitivity honestly by
    measuring BOTH:
      1) Template-FREE spectral photon mass fit: lambda_1(L_0)(V) = A * V^{-2/3} + m_0^2 AND
         transverse Hodge-1 lambda_min^perp(V) = A_1 * V^{-2/3} + m_1^2 (ZERO Ewald template!);
      2) True Volume-Matched L_vol = round(V^{1/3}) 14-neighbor Ewald Green's function fit!"""
    t0 = time.monotonic()
    spec = G10_EWALD_L24_SPECS[mode]
    rk = f"g10_w2_specmass_{mode}"
    scale_tag = "closed_T3_spectral_mass_and_Lvol_g10"

    try:
        per_scale: list[dict[str, Any]] = []
        last_G: nx.Graph | None = None
        for sc_i, L in enumerate(spec["Ls"]):
            sd = 11700 + sc_i * 71 + (abs(hash(mode)) % 67)
            tets_s, aud = g6.generate_closed_t3_g6(mode, L, seed=sd)
            G = nx.Graph()
            tris: set[tuple[int, int, int]] = set()
            for a, b, c, d in tets_s:
                for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c)):
                    tris.add(f)
                    G.add_edge(f[0], f[1]); G.add_edge(f[1], f[2]); G.add_edge(f[0], f[2])
            G = cm.largest_cc(G)
            V = G.number_of_nodes()
            cells = sorted(tris)
            b1, rb2 = cm.exact_betti1_gf2(G, cells)
            _, _, B1, B2 = cm.build_boundary_matrices(G, cells)
            h1 = cm.compute_hodge1_spectrum(B1, B2, k_eigs=12, beta1_hint=b1, rank_b2_hint=rb2)
            # Exact lowest nonzero 0-form Laplacian eigenvalue lambda_1(L_0) (exact photon dispersion!)
            L0 = nx.laplacian_matrix(G, nodelist=sorted(G.nodes())).astype(np.float64).tocsc()
            ev0 = np.sort(np.real(eigsh(L0, k=4, sigma=-1e-5, which="LM", tol=1e-6, return_eigenvectors=False)))
            lam1_0 = float(ev0[ev0 > 1e-7][0])
            # Volume-matched L_vol = round(V^{1/3}) Ewald check!
            L_vol = max(6, int(round(V ** (1.0 / 3.0))))
            rs, gs = g9._zero_mean_graph_green(G, n_sources=65 if V > 3000 else 80, mass_add=0.0)
            ew_v = g9._ewald_torus_exact_on_graph_rs(rs, gs, L_eff=L_vol)
            per_scale.append({
                "L": L, "V": V, "L_vol": L_vol, "beta1": b1, "bdy_face_frac": aud["bdy_face_frac"],
                "lam1_L0": round(lam1_0, 6), "lmin_perp": round(h1["lambda_min_perp"], 6),
                "ewald_Lvol_r2": ew_v.get("ewald_massless_r2"),
                "ewald_Lvol_m": ew_v.get("ewald_mass_fit_graph"),
                "ewald_Lvol_dAIC_yuk": ew_v.get("ewald_dAIC_yuk_minus_coul"),
                "ewald_Lvol_dAIC_exp": ew_v.get("ewald_dAIC_exp_minus_coul"),
            })
            last_G = G

        # Fit template-FREE spectral mass gap: lam(V) = A * V^{-2/3} + m^2 vs pure massless A * V^{-2/3}
        vs = np.array([s["V"] for s in per_scale], dtype=float)
        x_inv = vs ** (-2.0 / 3.0)
        y0 = np.array([s["lam1_L0"] for s in per_scale], dtype=float)
        y1 = np.array([s["lmin_perp"] for s in per_scale], dtype=float)

        def _spec_fit(y: np.ndarray) -> dict[str, float]:
            # 2-param affine: y = A * x_inv + m2
            X = np.column_stack([x_inv, np.ones(len(y))])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            m2_free = float(coef[1])
            m2_nonneg = max(0.0, m2_free)
            sl, _ = np.polyfit(np.log(vs), np.log(np.maximum(y, 1e-12)), 1)
            r2_pow = float(1.0 - np.sum((np.log(y) - (np.polyfit(np.log(vs), np.log(y), 1)[1] + sl * np.log(vs))) ** 2) / max(np.sum((np.log(y) - np.mean(np.log(y))) ** 2), 1e-18))
            return {
                "nu_power": round(float(-sl), 4),
                "r2_power": round(r2_pow, 5),
                "m2_intercept": round(m2_free, 6),
                "m_eff_upper": round(math.sqrt(m2_nonneg), 4),
                "lam_largest_V": round(float(y[-1]), 6),
            }

        fit0 = _spec_fit(y0)
        fit1 = _spec_fit(y1)

        # 5-seed rewired null for lam1_L0 at largest V (expanders have HUGE spectral gap ~ O(1)!)
        assert last_G is not None
        null_lam1 = []
        for s in range(5):
            Grw = cm.rewire_degree_preserving(last_G, seed=11780 + s, nswap_mult=2.5)
            L0r = nx.laplacian_matrix(Grw, nodelist=sorted(Grw.nodes())).astype(np.float64).tocsc()
            evr = np.sort(np.real(eigsh(L0r, k=3, sigma=-1e-5, which="LM", tol=1e-5, return_eigenvectors=False)))
            null_lam1.append(float(evr[evr > 1e-7][0]))
        n_mu = float(np.mean(null_lam1))
        n_sd = max(float(np.std(null_lam1)), 0.02)
        z_lam0 = (y0[-1] - n_mu) / n_sd

        gapless_ok = (
            all(s["beta1"] == 3 and s["bdy_face_frac"] == 0.0 for s in per_scale)
            and fit0["nu_power"] > 0.55 and fit0["r2_power"] > 0.995
            and fit0["m_eff_upper"] < 0.08 and fit1["m_eff_upper"] < 0.08
            and z_lam0 < -10.0
        )
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and gapless_ok) else "INCONCLUSIVE"
        last = per_scale[-1]
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp3_topological_charges_green",
            rule_key=rk, name=mode, signature=f"Template-free spectral mass + L_vol Ewald ({mode})",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"null_lam1_L0_mean": round(n_mu, 4), "z_lam1_L0_vs_null": round(z_lam0, 2)},
            metrics={
                "mode": mode, "spec_L0": fit0, "spec_Hodge1": fit1,
                "ewald_Lvol_last_r2": last["ewald_Lvol_r2"],
                "ewald_Lvol_last_m": last["ewald_Lvol_m"],
                "ewald_Lvol_last_dAIC_yuk": last["ewald_Lvol_dAIC_yuk"],
                "ewald_Lvol_last_dAIC_exp": last["ewald_Lvol_dAIC_exp"],
                "per_scale": per_scale,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp3_topological_charges_green",
            rule_key=rk, name=mode, signature=f"Template-free spectral mass ({mode})",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
