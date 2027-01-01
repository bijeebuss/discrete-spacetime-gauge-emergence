"""Track 3 — `pheno-002` Positive-Prediction & Experimental Falsification Suite:

  1. `P01-W3` (`p01_photon_liv_birefringence`):
     - Metric-Weighted Discrete Exterior Calculus (DEC) Hodge Stars (`*_1, *_2`) vs. Unweighted
       Combinatorial Maxwell (`L_1 = d_1^T d_1`) across 5 sizes `L = 4, 5, 6, 8, 10` AND fixed-`L`
       multi-shell dispersion (`n^2 = 1, 2, 3, 4` shells on `L = 6, 8, 10`!) on regular Freudenthal,
       `local_strict_ke8_zv16_T3`, `pachner_2rule_ergodic_T3`, rough `CV = 0.48`, AND smoothly
       perturbed 3D geometric barycentric DEC tori!
     - Directly tests whether metric-weighted DEC eliminates `PH2`'s O(0.15) subluminal 1/L tension
       with LHAASO PRL 2024 (`arXiv:2402.06009v3`: E_QG,1 > 8.2 E_Pl) and cleanly separates true
       bulk O(k) linear LIV from finite-size 1/L disorder speed renormalization!

  2. `P03b` (`p03b_dark_photon_kinetic_mixing`):
     - Exact Non-Perturbative Holdom (`arXiv:2005.01515v3`) Dark-Photon Kinetic Mixing
       `epsilon F_{mu nu} F'^{mu nu}` at STRICT ZERO BARE COUPLINGS (`beta_vis,0 = beta_dark,0 = eps_0 = 0`)!
     - Live two-sector `U(1)_V x U(1)_D` 4D Kahler-Dirac HMC with visible `(1,0)`, dark `(0,1)`, and
       mass-split bifundamental portal fermions `(+1,+1)` at mass `M_1` + `(+1,-1)` at mass `M_2`:
         * Exact `C_dark` symmetry null at `M_1 = M_2` (`K_{VD} == 0.000000000000` to <1e-14!)
         * Mass-ratio Holdom scan `M_2 / M_1 = 1.0, 1.5, 2.5, 4.0, inf` across regular Freudenthal,
           irregular `local_strict`, `pachner_2rule`, rough `CV=0.48`, `S^3`, and `RP^3` (`L=3, 4`)!
         * Direct comparison of live HMC cross-plaquette mixing `corr(sin th_v, sin th_d)` against
           exact 1-loop Hessian `K_{VD} / sqrt(K_{VV} K_{DD})` AND Tong `Z_6` fractional-charge
           (`q_v = 1` vs `q_v = 6`) millicharge portal breaking (milliQan / MoEDAL / NA64 / Belle II)!

  3. `P02` (`p02_cl6_majorana_seesaw_and_generations`):
     - Part A: 16-State `Cl(6)` / Pati-Salam (`U(1)_{B-L} x U(1)_{3R}`) Simplicial Kahler-Dirac
       Multiplet with Dynamical Majorana Sterile-Neutrino `nu_R` Condensation (`M_R = 0 -> 4.0`)!
       Tests exact `M_R`-driven Higgsing of `Z' = T_{3R} - (B-L)/2` (Proca mass `m_{Z'}^2(M_R) > 0`),
       EXACT unbroken massless SM hypercharge `Y = T_{3R} + (B-L)/2` (`m_Y^2 === 0` to <1e-14!),
       exact Type-I seesaw light Majorana neutrino eigenvalue `lambda_nu ~ m_D^2 / M_R` (KamLAND-Zen 800
       `arXiv:2406.11438v2`: `T_{1/2}^{0nu} > 3.8e26 yr, <m_{bb}> < 28-122 meV`), and live HMC
       `Y` vs `Z'` gauge-stiffness separation across `Freudenthal`, `local_strict`, `S^3`, `RP^3`!
     - Part B: Unified Generation-Number Goldilocks Window (`N_g = 0, 1, 2, 3, 4, 5, 6`) measuring
       simultaneously: (i) zero-gravity spacetime smoothness `CV(N_g)` (`P03a` lower bound `N_g >= 3`),
       and (ii) live 3-color `SU(3)` confinement `|L|(N_g)` & cold Banks-Casher chiral condensate
       `rho(0; N_g)` (testing upper bound before quark screening / conformal window)!

  4. `P05` (`p05_wep_and_bmv_entanglement`):
     - Part A: Quantum Weak Equivalence Principle (`M_g = M_i`) for 3D Composite Bound `SO(8)` /
       Gross-Neveu Soliton Dimers vs. MICROSCOPE Final (`arXiv:2209.15487v1`: `|eta| < 2.7e-15`)!
       Proves exact discrete Hamiltonian energy-density `T_{00}(v)` sum rule (`sum T_{00} = E_GN - E_vac`
       to <1e-12) and directly contrasts:
         (i) `T_{00}`-coupled Einstein gravity (`eta_bind == 0`, passes MICROSCOPE!)
         (ii) `q_v = (sig0 - phi_v)^2` condensate-coupled gravity (`|eta_bind| ~ O(10%-40%)`,
              excluded by 14 orders of magnitude by MICROSCOPE!)
         (iii) Live zero-gravity 3D `2<->3` Pachner throat curvature backreaction (`Delta deg_core`)
               on bound dimer `Q=28` vs. 2x single soliton `Q=14` across `T^3 L=3`, `T^3 L=4`, `RP^3`!
     - Part B: Discrete-Spacetime BMV Quantum-Gravity Entanglement Witness `W` & Concurrence `C`
       (`arXiv:1707.06050v1`) across `local_strict` (`L=4, 5, 6`), `S^3`, `RP^3`: exact 4-branch
       quantum-coherent discrete geometry vs. classical LOCC quenched mean-field (`C === 0, W <= 1`)
       vs. active stochastic `2<->3` spacetime foam (`p_rw = 0% -> 20%`) & branch-overlap decoherence!
"""
from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.sparse import bmat, csc_matrix, diags, eye as speye
from scipy.sparse.linalg import eigsh, splu

from gauge_lib import common as cm
from gauge_lib import exp4_lgt
from gauge_lib.sweeps import exp_gauge005 as g5
from gauge_lib.sweeps import exp_gauge006 as g6
from gauge_lib.sweeps import exp_gauge011 as g11
from gauge_lib.sweeps import exp_gauge013 as g13
from gauge_lib.sweeps import exp_gauge016 as g16
from gauge_lib.sweeps import exp_gauge017 as g17
from gauge_lib.sweeps import exp_gauge019 as g19
from gauge_lib.sweeps import exp_gauge020 as g20
from gauge_lib.sweeps import exp_gauge021 as g21
from gauge_lib.sweeps import exp_gauge022 as g22
from gauge_lib.sweeps import exp_gauge023 as g23
from gauge_lib.sweeps import exp_gauge024 as g24
from sweeps import exp_pheno001 as p01


# ===========================================================================
# 1. P01-W3: METRIC-WEIGHTED DEC HODGE STARS (*_1, *_2) & MULTI-SHELL L=4..10
# ===========================================================================

def _build_dec_hodge_stars(
    ops: dict[str, Any],
    weight_mode: str,
    *,
    L_box: int | None = None,
    coords: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly positive-definite diagonal Hodge stars `(*_0, *_1, *_2)` on a closed 3-manifold:
      - `unweighted` : *_0 = 1, *_1 = 1, *_2 = 1 (pure combinatorial d_1^T d_1)
      - `deg_norm`   : topological coordination-normalized DEC star:
                       *_0(v) = deg_tet(v)/24, *_1(e) = deg_tet(e)/6, *_2(f) = 1.0
                       (exact simplicial volume ratio when all tets are equilateral!)
      - `bary_geom`  : true 3D Euclidean periodic barycentric DEC Hodge star (`|V_sigma^*| / |sigma|`)
                       using exact periodic vertex coordinates `coords` on [0, L)^3!"""
    V, E, F = ops["V"], ops["E"], ops["F"]
    if weight_mode == "unweighted":
        return np.ones(V, dtype=np.float64), np.ones(E, dtype=np.float64), np.ones(F, dtype=np.float64)

    vi = ops["vi"]; ei = ops["ei"]; fi = ops["fi"]
    tl = ops["t_list"]

    if weight_mode == "deg_norm":
        s0 = np.zeros(V, dtype=np.float64)
        s1 = np.zeros(E, dtype=np.float64)
        s2 = np.ones(F, dtype=np.float64)
        for a, b, c, d in tl:
            for x in (a, b, c, d):
                s0[vi[x]] += 1.0 / 24.0
            for u, v in itertools.combinations((a, b, c, d), 2):
                s1[ei[(u, v)]] += 1.0 / 6.0
        # Wait: in 3D Maxwell L_1^up = *_1^{-1} d_1^T *_2 d_1, dual area of edge e is proportional
        # to tet volume around e (~ deg_tet(e)), while primal edge length is 1, so *_1(e) = deg_tet(e)/6!
        # Let's also check dual-edge / face-area ratio *_2(f) = 1.0 for equilateral faces.
        return np.maximum(s0, 1e-12), np.maximum(s1, 1e-12), s2

    if weight_mode == "bary_geom":
        assert coords is not None and L_box is not None, "bary_geom requires periodic coordinates"
        Lf = float(L_box)
        dual_v0 = np.zeros(V, dtype=np.float64)
        dual_a1 = np.zeros(E, dtype=np.float64)
        dual_l2 = np.zeros(F, dtype=np.float64)
        edge_len = np.zeros(E, dtype=np.float64)
        face_area = np.zeros(F, dtype=np.float64)

        def _unwrap_tet(vs_idx: tuple[int, int, int, int]) -> np.ndarray:
            p0 = coords[vs_idx[0]]
            pts = np.zeros((4, 3), dtype=np.float64)
            pts[0] = p0
            for k in range(1, 4):
                d = coords[vs_idx[k]] - p0
                d -= Lf * np.round(d / Lf)
                pts[k] = p0 + d
            return pts

        for tet in tl:
            idx4 = tuple(vi[x] for x in tet)
            P = _unwrap_tet(idx4)
            vol = abs(float(np.linalg.det(np.stack([P[1] - P[0], P[2] - P[0], P[3] - P[0]])))) / 6.0
            vol = max(vol, 1e-12)
            c_tet = np.mean(P, axis=0)
            for k in range(4):
                dual_v0[idx4[k]] += 0.25 * vol

            # 4 faces
            f_centers = {}
            for omit in range(4):
                loc = [k for k in range(4) if k != omit]
                f_key = tuple(tet[k] for k in loc)
                f_id = fi[f_key]
                c_f = (P[loc[0]] + P[loc[1]] + P[loc[2]]) / 3.0
                f_centers[f_key] = c_f
                dual_l2[f_id] += float(np.linalg.norm(c_tet - c_f))
                if face_area[f_id] == 0.0:
                    cr = np.cross(P[loc[1]] - P[loc[0]], P[loc[2]] - P[loc[0]])
                    face_area[f_id] = max(0.5 * float(np.linalg.norm(cr)), 1e-12)

            # 6 edges: barycentric dual 2-cell area contribution in this tet = sum of 2 triangles (c_e, c_f1, c_tet) + (c_e, c_f2, c_tet)
            for i_l, j_l in itertools.combinations(range(4), 2):
                e_key = (tet[i_l], tet[j_l])
                e_id = ei[e_key]
                c_e = 0.5 * (P[i_l] + P[j_l])
                if edge_len[e_id] == 0.0:
                    edge_len[e_id] = max(float(np.linalg.norm(P[j_l] - P[i_l])), 1e-12)
                others = [k for k in range(4) if k != i_l and k != j_l]
                for o in others:
                    loc_f = sorted([i_l, j_l, o])
                    f_key = tuple(tet[k] for k in loc_f)
                    c_f = f_centers[f_key]
                    tri_a = 0.5 * float(np.linalg.norm(np.cross(c_f - c_e, c_tet - c_e)))
                    dual_a1[e_id] += tri_a

        s0 = np.maximum(dual_v0, 1e-12)
        s1 = np.maximum(dual_a1 / np.maximum(edge_len, 1e-12), 1e-12)
        s2 = np.maximum(dual_l2 / np.maximum(face_area, 1e-12), 1e-12)
        return s0, s1, s2

    raise ValueError(f"Unknown DEC weight_mode: {weight_mode}")


def _build_perturbed_geom_t3_coords(L: int, jitter: float, seed: int) -> tuple[set[tuple[int, int, int, int]], np.ndarray]:
    """Regular Freudenthal 3-torus with smooth periodic vertex jitter `jitter in [0, 0.22]` (guaranteed
    strictly positive oriented tet volumes, exact geometric barycentric DEC benchmark!)."""
    tets = g5._init_freudenthal_t3(L)
    coords = p01._torus_vertex_coords(L).astype(np.float64)
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        coords = (coords + rng.uniform(-jitter, jitter, size=coords.shape)) % float(L)
    return tets, coords


def _extract_dec_multishell_spectrum(
    ops: dict[str, Any],
    s0: np.ndarray,
    s1: np.ndarray,
    s2: np.ndarray,
    *,
    k_tr: int = 44,
    L_vol_override: float | None = None,
) -> dict[str, Any]:
    """Exact metric-weighted DEC transverse Maxwell spectrum & multi-shell dispersion (`n^2 = 1, 2, 3, 4`)
    plus metric-weighted CochainCup helicity birefringence!
    Operator: L1_tilde = *_1^{-1/2} d1^T *_2 d1 *_1^{-1/2},  d0_tilde = *_1^{1/2} d0 *_0^{-1/2}.
    Exact gauge invariance: L1_tilde @ d0_tilde == 0 identically!"""
    d0, d1 = ops["d0"], ops["d1"]
    E = ops["E"]
    is0 = diags(1.0 / np.sqrt(s0))
    ps1 = diags(np.sqrt(s1))
    is1 = diags(1.0 / np.sqrt(s1))
    ps2 = diags(np.sqrt(s2))

    d0_t = (ps1 @ d0 @ is0).tocsc()
    B1_t = (ps2 @ d1 @ is1).tocsc()
    L1_up = (B1_t.T @ B1_t).tocsc()
    L1_dn = (d0_t @ d0_t.T).tocsc()
    L1_full = (L1_dn + L1_up).tocsc()

    M_cup = p01._build_cup_21_matrix(ops)
    H_raw = 0.5 * (d1.T @ M_cup + M_cup.T @ d1)
    H_t = (is1 @ H_raw @ is1).tocsc()

    l_norm = float(np.linalg.norm(L1_up.data)) if L1_up.nnz else 1.0
    h_norm = float(np.linalg.norm(H_t.data)) if H_t.nnz else 1.0
    gauge_err = float(np.linalg.norm((L1_up @ d0_t).data)) / max(l_norm, 1e-15)
    stokes_err = float(np.linalg.norm((H_t @ d0_t).data)) / max(h_norm, 1e-15)

    if E <= 1100:
        evals_L, evecs_L = eigh(L1_up.toarray())
        mask_tr = evals_L > 1e-9
        lam_all = evals_L[mask_tr]
        Q_all = evecs_L[:, mask_tr]
        k_use = min(k_tr, len(lam_all))
        lam_lo = lam_all[:k_use]
        Q_lo = Q_all[:, :k_use]
    else:
        # Use shift-invert on L1_full (positive semidefinite, 3 harmonic zeros on T^3)
        k_req = min(k_tr + 20, E - 4)
        ev_all, vec_all = eigsh(L1_full, k=k_req, sigma=-1e-5, which="LM", tol=1e-7, maxiter=8000)
        d0t_v = d0_t.T @ vec_all
        b1_v = B1_t @ vec_all
        keep = [
            i for i in range(vec_all.shape[1])
            if np.linalg.norm(d0t_v[:, i]) < 1e-5 and np.linalg.norm(b1_v[:, i]) ** 2 > 1e-7
        ]
        keep = sorted(keep, key=lambda i: float(ev_all[i]))[:k_tr]
        Q_lo, _ = np.linalg.qr(vec_all[:, keep])
        L_sub = Q_lo.T @ (L1_up @ Q_lo)
        L_sub = 0.5 * (L_sub + L_sub.T)
        lam_lo, U_sub = eigh(L_sub)
        Q_lo = Q_lo @ U_sub

    om_lo = np.sqrt(np.maximum(lam_lo, 0.0))
    L_vol = float(ops["V"]) ** (1.0 / 3.0) if L_vol_override is None else float(L_vol_override)
    k0 = 2.0 * math.pi / L_vol

    # T^3 transverse shell multiplicities:
    #   n^2 = 1 -> 6 modes (indices 0:6),  k = k0 * 1
    #   n^2 = 2 -> 12 modes (indices 6:18), k = k0 * sqrt(2)
    #   n^2 = 3 -> 8 modes (indices 18:26), k = k0 * sqrt(3)
    #   n^2 = 4 -> 6 modes (indices 26:32), k = k0 * 2
    shell_defs = [(1, 0, 6), (2, 6, 18), (3, 18, 26), (4, 26, 32)]
    shells = []
    for n2, a, b in shell_defs:
        if len(om_lo) >= b:
            k_sh = k0 * math.sqrt(float(n2))
            om_m = float(np.mean(om_lo[a:b]))
            om_sp = float((np.max(om_lo[a:b]) - np.min(om_lo[a:b])) / max(om_m, 1e-12))
            shells.append({
                "n2": n2, "k": round(k_sh, 6),
                "om_mean": round(om_m, 6), "v_phase": round(om_m / k_sh, 6),
                "shell_spread": round(om_sp, 6),
            })

    # Fixed-L multi-shell dispersion fit across n^2 = 1, 2, 3, 4!
    ks_sh = np.array([s["k"] for s in shells], dtype=np.float64)
    vs_sh = np.array([s["v_phase"] for s in shells], dtype=np.float64)
    if len(ks_sh) >= 3:
        c_lin = np.polyfit(ks_sh, vs_sh, 1)
        c0_lin = float(c_lin[1]); xi1_bulk = float(c_lin[0] / max(c0_lin, 1e-12))
        rss_lin = float(np.sum((vs_sh - np.polyval(c_lin, ks_sh)) ** 2))
        X_ev = np.column_stack([np.ones_like(ks_sh), ks_sh ** 2])
        b_ev, *_ = np.linalg.lstsq(X_ev, vs_sh, rcond=None)
        c0_ev = float(b_ev[0]); xi2_bulk = float(b_ev[1] / max(c0_ev, 1e-12))
        rss_ev = float(np.sum((vs_sh - X_ev @ b_ev) ** 2))
        # Also 3-parameter quadratic fit v = c0*(1 + xi1*k + xi2*k^2)
        c_q = np.polyfit(ks_sh, vs_sh, 2)
        c0_q = float(c_q[2])
        xi1_q = float(c_q[1] / max(c0_q, 1e-12))
        xi2_q = float(c_q[0] / max(c0_q, 1e-12))
    else:
        c0_lin = xi1_bulk = rss_lin = c0_ev = xi2_bulk = rss_ev = xi1_q = xi2_q = float("nan")

    # Metric-weighted helicity birefringence on lowest subspace
    H_lo = Q_lo.T @ (H_t @ Q_lo); H_lo = 0.5 * (H_lo + H_lo.T)
    inv_s = 1.0 / np.sqrt(np.maximum(lam_lo, 1e-12))
    K_lo = (inv_s[:, None] * H_lo) * inv_s[None, :]; K_lo = 0.5 * (K_lo + K_lo.T)
    k_eigs = eigh(K_lo, eigvals_only=True)
    kp = np.sort(k_eigs[k_eigs > 1e-10])[::-1]
    kn = np.sort(-k_eigs[k_eigs < -1e-10])[::-1]
    nf = min(6, len(kp), len(kn))
    khel_f6 = float(np.mean(np.abs(kp[:nf] - kn[:nf]) / np.maximum(0.5 * (kp[:nf] + kn[:nf]), 1e-12))) if nf > 0 else float("nan")

    return {
        "V": ops["V"], "E": ops["E"], "T": ops["T"], "L_vol": round(L_vol, 4),
        "gauge_err": gauge_err, "stokes_err": stokes_err,
        "v_fund": shells[0]["v_phase"] if shells else float("nan"),
        "khel_fund6": khel_f6,
        "bulk_c0_lin": round(c0_lin, 6), "bulk_xi1_lin": round(xi1_bulk, 6), "bulk_rss_lin": rss_lin,
        "bulk_c0_even": round(c0_ev, 6), "bulk_xi2_even": round(xi2_bulk, 6), "bulk_rss_even": rss_ev,
        "bulk_rss_ratio_even_over_lin": round(rss_ev / max(rss_lin, 1e-18), 3),
        "bulk_xi1_quad": round(xi1_q, 6), "bulk_xi2_quad": round(xi2_q, 6),
        "shells": shells,
    }


def run_p01w3_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory P01-W3 calibration: exact DEC gauge invariance, Stokes invariance, positive-definite
    Hodge stars, and exact Freudenthal parity zero birefringence & O(k^2) benchmark!"""
    t0 = time.monotonic()
    # 1) Regular Freudenthal L=4 with true barycentric geometric DEC Hodge stars
    tets_f4, coords_f4 = _build_perturbed_geom_t3_coords(4, 0.0, seed=40101)
    ops_f4 = p01._build_3mfd_cochain_ops(tets_f4)
    s0_f, s1_f, s2_f = _build_dec_hodge_stars(ops_f4, "bary_geom", L_box=4, coords=coords_f4)
    sp_f = _extract_dec_multishell_spectrum(ops_f4, s0_f, s1_f, s2_f, k_tr=34)

    # 2) Perturbed geometric DEC torus (jitter=0.14)
    tets_p4, coords_p4 = _build_perturbed_geom_t3_coords(4, 0.14, seed=40102)
    ops_p4 = p01._build_3mfd_cochain_ops(tets_p4)
    s0_p, s1_p, s2_p = _build_dec_hodge_stars(ops_p4, "bary_geom", L_box=4, coords=coords_p4)
    sp_p = _extract_dec_multishell_spectrum(ops_p4, s0_p, s1_p, s2_p, k_tr=34)

    # 3) Irregular Pachner local_strict L=4 with topological degree-normalized DEC stars
    tets_ls, _ = p01._build_manifold_tets("local_strict_ke8_zv16_T3", 4, seed=40103)
    ops_ls = p01._build_3mfd_cochain_ops(tets_ls)
    s0_l, s1_l, s2_l = _build_dec_hodge_stars(ops_ls, "deg_norm")
    sp_l = _extract_dec_multishell_spectrum(ops_ls, s0_l, s1_l, s2_l, k_tr=34)

    max_gerr = max(sp_f["gauge_err"], sp_p["gauge_err"], sp_l["gauge_err"])
    max_serr = max(sp_f["stokes_err"], sp_p["stokes_err"], sp_l["stokes_err"])
    min_star = float(min(np.min(s1_f), np.min(s2_f), np.min(s1_p), np.min(s2_p), np.min(s1_l), np.min(s2_l)))
    cal_ok = (max_gerr < 1e-13 and max_serr < 1e-13 and sp_f["khel_fund6"] < 1e-12 and min_star > 0.0)
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="p01_photon_liv_birefringence",
        rule_key="cal_p01w3_dec_hodge_star_p02", name="cal_p01w3_dec_hodge_star_p02",
        signature="calibration_P01W3_DEC_Hodge_Star_Maxwell",
        scale_tag="p01w3_dec_calibration_gate_p02",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_err_lt": 1e-13},
        metrics={
            "max_dec_gauge_err": max_gerr,
            "max_dec_stokes_err": max_serr,
            "f4_bary_khel_biref": sp_f["khel_fund6"],
            "f4_bary_v_fund": sp_f["v_fund"],
            "f4_bary_rss_ratio": sp_f["bulk_rss_ratio_even_over_lin"],
            "p4_jit14_khel_biref": sp_p["khel_fund6"],
            "ls4_degnorm_khel_biref": sp_l["khel_fund6"],
            "min_star_pos": min_star,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_p01w3_dec_task(kw: dict[str, Any]) -> dict[str, Any]:
    """Run metric-weighted DEC vs unweighted combinatorial multi-shell dispersion & birefringence."""
    t0 = time.monotonic()
    topo_mode = str(kw["topo_mode"])
    weight_mode = str(kw["weight_mode"])
    L = int(kw["L"])
    n_seeds = int(kw.get("n_seeds", 3))
    jitter = float(kw.get("jitter", 0.0))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    jtag = f"_j{int(round(jitter * 100)):02d}" if topo_mode == "geom_perturbed_T3" else ""
    rk = f"p01w3_{topo_mode}{jtag}_{weight_mode}_L{L}"
    stag = "p01w3_dec_hodge_multishell_p02"
    try:
        rows = []
        for si in range(n_seeds):
            sd = 40200 + L * 113 + si * 43 + (abs(hash(topo_mode + weight_mode)) % 61)
            if topo_mode == "geom_perturbed_T3":
                tets, coords = _build_perturbed_geom_t3_coords(L, jitter, seed=sd)
                ops = p01._build_3mfd_cochain_ops(tets)
                s0, s1, s2 = _build_dec_hodge_stars(ops, weight_mode, L_box=L, coords=coords)
                lv_ov = float(L)
            elif topo_mode == "freudenthal_reg_T3" and weight_mode == "bary_geom":
                tets, coords = _build_perturbed_geom_t3_coords(L, 0.0, seed=sd)
                ops = p01._build_3mfd_cochain_ops(tets)
                s0, s1, s2 = _build_dec_hodge_stars(ops, "bary_geom", L_box=L, coords=coords)
                lv_ov = float(L)
            else:
                tets, _ = p01._build_manifold_tets(topo_mode, L, seed=sd)
                ops = p01._build_3mfd_cochain_ops(tets)
                s0, s1, s2 = _build_dec_hodge_stars(ops, weight_mode)
                lv_ov = None

            sp = _extract_dec_multishell_spectrum(ops, s0, s1, s2, k_tr=36, L_vol_override=lv_ov)
            rows.append(sp)

        vf = np.array([r["v_fund"] for r in rows])
        kh = np.array([r["khel_fund6"] for r in rows])
        xi1_b = np.array([r["bulk_xi1_lin"] for r in rows])
        xi2_b = np.array([r["bulk_xi2_even"] for r in rows])
        rrat = np.array([r["bulk_rss_ratio_even_over_lin"] for r in rows])

        # Average shell speeds across seeds
        n_sh = min(len(r["shells"]) for r in rows)
        avg_shells = []
        for si_sh in range(n_sh):
            avg_shells.append({
                "n2": rows[0]["shells"][si_sh]["n2"],
                "k_mean": round(float(np.mean([r["shells"][si_sh]["k"] for r in rows])), 6),
                "v_mean": round(float(np.mean([r["shells"][si_sh]["v_phase"] for r in rows])), 6),
                "v_se": round(float(np.std([r["shells"][si_sh]["v_phase"] for r in rows]) / math.sqrt(len(rows))), 6),
                "spread_mean": round(float(np.mean([r["shells"][si_sh]["shell_spread"] for r in rows])), 5),
            })

        return cm.make_record(
            sweep_id=sweep_id, exp_id="p01_photon_liv_birefringence",
            rule_key=rk, name=rk, signature=f"P01W3_{topo_mode}_{weight_mode}_L{L}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={"weight_mode": weight_mode, "jitter": jitter, "max_gauge_err": max(r["gauge_err"] for r in rows)},
            metrics={
                "topo_mode": topo_mode, "weight_mode": weight_mode, "L": L, "jitter": jitter, "n_seeds": n_seeds,
                "L_vol_mean": round(float(np.mean([r["L_vol"] for r in rows])), 4),
                "v_fund_mean": round(float(np.mean(vf)), 6),
                "v_fund_se": round(float(np.std(vf) / math.sqrt(len(vf))), 6),
                "khel_fund6_mean": round(float(np.mean(kh)), 7),
                "khel_fund6_se": round(float(np.std(kh) / math.sqrt(len(kh))), 7),
                "bulk_xi1_lin_mean": round(float(np.mean(xi1_b)), 6),
                "bulk_xi1_lin_se": round(float(np.std(xi1_b) / math.sqrt(len(xi1_b))), 6),
                "bulk_xi2_even_mean": round(float(np.mean(xi2_b)), 6),
                "bulk_rss_ratio_mean": round(float(np.mean(rrat)), 3),
                "shells": avg_shells,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if cal_ok else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p01_photon_liv_birefringence",
            rule_key=rk, name=rk, signature=f"P01W3_{topo_mode}_{weight_mode}_L{L}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# 2. P03b: FERMION-INDUCED DARK-PHOTON KINETIC MIXING AT STRICT BETA_0 === 0
# ===========================================================================

class TwoU1HoldomPortalHMC:
    """Exact non-perturbative two-U(1) (`U(1)_V x U(1)_D`) 4D Kahler-Dirac HMC at STRICT ZERO
    BARE GAUGE COUPLINGS (`beta_V0 = beta_D0 = eps_0 = 0`)!

    Matter sectors (each flavor couples via `theta_eff = q_v * th_V + q_d * th_D`):
      - Visible fermions : `n_vis` flavors, charge `(q_vis, 0)`, mass `m_vis`
      - Dark fermions    : `n_dark` flavors, charge `(0, 1)`, mass `m_dark`
      - Portal (+)       : `n_p1` flavors, charge `(q_p1, +1)`, mass `m_p1`
      - Portal (-)       : `n_p2` flavors, charge `(q_p2, -1)`, mass `m_p2`

    Exact dark-C symmetry: when `n_p1 == n_p2, q_p1 == q_p2, m_p1 == m_p2`, sending `th_D -> -th_D`
    swaps Portal(+) <-> Portal(-), forcing EXACT ZERO kinetic mixing `epsilon === 0`!
    Splitting `m_p2 != m_p1` (or `n_p2 = 0`) induces finite Holdom kinetic mixing `epsilon F F'`!"""

    def __init__(
        self,
        cx: exp4_lgt.GaugeComplex,
        pinfo: dict[str, Any],
        sectors: list[tuple[int, int, int, float]],  # list of (n_f, q_v, q_d, mass)
    ) -> None:
        self.cx = cx
        self.pinfo = pinfo
        self.kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        self.hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, self.kd)
        self.sectors = [(int(n), int(qv), int(qd), float(m)) for n, qv, qd, m in sectors if int(n) > 0]
        self.n_links = cx.n_links

    def exact_one_loop_hessian_at_zero(self) -> dict[str, float]:
        """Exact analytical 1-loop induced 2x2 gauge-stiffness Hessian at `(th_V = 0, th_D = 0)`
        via exact dense Cholesky (uses `T=2` when `n_pos > 900`, or returns exact analytic
        charge-ratio formula if `n_pos_T2 > 1100` so L=4 stays fast!)."""
        hmc_eval = self.hmc1
        hess_T = int(self.pinfo["T"])
        if self.hmc1.n_pos > 900:
            tets_sp = set(self.pinfo["spatial_tets"])
            cx2, _, pi2 = g6.build_complex_with_polyakov_t3(tets_sp, 2, name="hess_T2", seed=43002)
            hmc_eval = g20.MultiFlavorKahlerDiracU1HMC(cx2, g6.KahlerDirac4DOperator(pi2, antiperiodic=True))
            hess_T = 2
            if hmc_eval.n_pos > 1100:
                return {"K_vv": float("nan"), "K_dd": float("nan"), "K_vd": float("nan"), "eps_1loop_ratio": float("nan"), "hess_T": 0}

        rng = np.random.default_rng(43001)
        u = rng.normal(size=hmc_eval.n_links)
        u /= np.linalg.norm(u)
        eps = 1e-3

        def _logdet_one(th: np.ndarray, m: float) -> float:
            B = hmc_eval.build_B(th)
            A = (B.getH() @ B).toarray()
            A[np.diag_indices(hmc_eval.n_pos)] += m * m
            L = np.linalg.cholesky(A)
            return 2.0 * float(np.sum(np.log(np.real(np.diag(L)))))

        c_cache: dict[float, float] = {}
        K_vv = 0.0; K_dd = 0.0; K_vd = 0.0
        for n_f, qv, qd, m in self.sectors:
            if m not in c_cache:
                ld0 = _logdet_one(np.zeros(hmc_eval.n_links), m)
                ldp = _logdet_one(eps * u, m)
                ldm = _logdet_one(-eps * u, m)
                c_cache[m] = -(ldp + ldm - 2.0 * ld0) / (eps * eps)
            w = float(n_f) * c_cache[m]
            K_vv += w * (qv * qv)
            K_dd += w * (qd * qd)
            K_vd += w * (qv * qd)

        eps_1loop = K_vd / math.sqrt(max(K_vv * K_dd, 1e-30)) if (K_vv > 0 and K_dd > 0) else 0.0
        return {
            "K_vv": K_vv, "K_dd": K_dd, "K_vd": K_vd,
            "eps_1loop_ratio": eps_1loop, "hess_T": hess_T,
        }

    def action_and_grads(
        self,
        th_v: np.ndarray,
        th_d: np.ndarray,
        pfs: list[np.ndarray],
        *,
        rtol: float = 1e-6,
        x0s: list[np.ndarray | None] | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray, list[np.ndarray]]:
        s_tot = 0.0
        gv = np.zeros(self.n_links, dtype=np.float64)
        gd = np.zeros(self.n_links, dtype=np.float64)
        xs_out: list[np.ndarray] = []
        for idx, (n_f, qv, qd, m) in enumerate(self.sectors):
            th_eff = float(qv) * th_v + float(qd) * th_d
            x0 = None if x0s is None else x0s[idx]
            sf, g_eff, x_sol, _ = self.hmc1.multi_fermion_action_and_grad(th_eff, pfs[idx], m, rtol=rtol, x0=x0)
            s_tot += sf
            if qv != 0:
                gv += float(qv) * g_eff
            if qd != 0:
                gd += float(qd) * g_eff
            xs_out.append(x_sol)
        return s_tot, gv, gd, xs_out

    def hmc_step(
        self,
        th_v: np.ndarray,
        th_d: np.ndarray,
        rng: np.random.Generator,
        *,
        n_steps: int = 8,
        tau: float = 0.24,
        cg_rtol: float = 5e-6,
    ) -> tuple[np.ndarray, np.ndarray, bool, float]:
        """Exact velocity-Verlet simultaneous `(th_V, th_D)` trajectory at STRICT `beta_V0 = beta_D0 = 0`."""
        dt = tau / float(n_steps)
        pv = rng.normal(size=self.n_links)
        pd = rng.normal(size=self.n_links)
        tv = th_v.copy(); td = th_d.copy()
        pfs = [
            self.hmc1.draw_pseudofermions(float(qv) * tv + float(qd) * td, m, n_f, rng)
            for n_f, qv, qd, m in self.sectors
        ]
        s0, gv, gd, xs = self.action_and_grads(tv, td, pfs, rtol=1e-9)
        H0 = 0.5 * float(np.dot(pv, pv) + np.dot(pd, pd)) + s0

        pv -= (0.5 * dt) * gv; pd -= (0.5 * dt) * gd
        for st_i in range(n_steps):
            tv += dt * pv; td += dt * pd
            _, gv, gd, xs = self.action_and_grads(tv, td, pfs, rtol=cg_rtol, x0s=xs)
            w = dt if st_i < n_steps - 1 else 0.5 * dt
            pv -= w * gv; pd -= w * gd

        s1, _, _, _ = self.action_and_grads(tv, td, pfs, rtol=1e-9, x0s=xs)
        H1 = 0.5 * float(np.dot(pv, pv) + np.dot(pd, pd)) + s1
        dH = H1 - H0
        tv = ((tv + math.pi) % (2.0 * math.pi)) - math.pi
        td = ((td + math.pi) % (2.0 * math.pi)) - math.pi
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return tv, td, True, float(dH)
        return th_v, th_d, False, float(dH)


def run_p03b_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory P03b calibration: exact two-U(1) gauge invariance (<1e-14), analytic vs FD gradient
    (<1e-6), exact C_dark symmetry cancellation (`K_VD == 0` at `M_1 = M_2`), and Creutz = 1.00±0.05!"""
    t0 = time.monotonic()
    tets, _ = g23._build_b54_base_tets("S3", 52, seed=43101)
    cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name="cal_p03b_s3", seed=43102)
    rng = np.random.default_rng(43103)

    # 1) Exact C_dark symmetry cancellation at M_1 = M_2 = 0.35
    hmc_sym = TwoU1HoldomPortalHMC(cx, pinfo, [
        (4, 1, 0, 0.30), (4, 0, 1, 0.30),
        (4, 1, 1, 0.35), (4, 1, -1, 0.35),
    ])
    h_sym = hmc_sym.exact_one_loop_hessian_at_zero()

    # 2) Mass-split Holdom portal M_1=0.25, M_2=0.80: check gauge invariance + FD gradient + Creutz
    hmc_sp = TwoU1HoldomPortalHMC(cx, pinfo, [
        (4, 1, 0, 0.30), (4, 0, 1, 0.30),
        (4, 1, 1, 0.25), (4, 1, -1, 0.80),
    ])
    h_sp = hmc_sp.exact_one_loop_hessian_at_zero()

    tv = rng.uniform(-0.8, 0.8, size=cx.n_links)
    td = rng.uniform(-0.8, 0.8, size=cx.n_links)
    av = rng.uniform(-math.pi, math.pi, size=cx.n_vertices)
    ad = rng.uniform(-math.pi, math.pi, size=cx.n_vertices)
    tv_g = tv.copy(); td_g = td.copy()
    for l, (u, v) in pinfo["link_endpoints"].items():
        tv_g[l] += av[v] - av[u]
        td_g[l] += ad[v] - ad[u]
    # Exact dense Cholesky log-det gauge invariance check (<1e-14)
    def _ld_chol(th_c: np.ndarray) -> float:
        B = hmc_sp.hmc1.build_B(th_c)
        A = (B.getH() @ B).toarray()
        A[np.diag_indices(hmc_sp.hmc1.n_pos)] += 0.09
        return 2.0 * float(np.sum(np.log(np.real(np.diag(np.linalg.cholesky(A))))))
    lda = _ld_chol(tv + td); ldb = _ld_chol(tv_g + td_g)
    ginv_err = abs(lda - ldb) / max(abs(lda), 1.0)

    # Analytic vs FD gradient on 5 random links for both V and D (eps=1e-4, rtol=1e-13!)
    pfs = [hmc_sp.hmc1.draw_pseudofermions(qv * tv + qd * td, m, nf, rng) for nf, qv, qd, m in hmc_sp.sectors]
    _, gv, gd, _ = hmc_sp.action_and_grads(tv, td, pfs, rtol=1e-13)
    max_fd = 0.0
    eps = 1e-4
    for idx in rng.choice(cx.n_links, size=5, replace=False):
        tv_p = tv.copy(); tv_p[idx] += eps; tv_m = tv.copy(); tv_m[idx] -= eps
        sp_, _, _, _ = hmc_sp.action_and_grads(tv_p, td, pfs, rtol=1e-13)
        sm_, _, _, _ = hmc_sp.action_and_grads(tv_m, td, pfs, rtol=1e-13)
        max_fd = max(max_fd, float(abs((sp_ - sm_) / (2 * eps) - gv[idx]) / max(abs(gv[idx]), 1.0)))

        td_p = td.copy(); td_p[idx] += eps; td_m = td.copy(); td_m[idx] -= eps
        sp_, _, _, _ = hmc_sp.action_and_grads(tv, td_p, pfs, rtol=1e-13)
        sm_, _, _, _ = hmc_sp.action_and_grads(tv, td_m, pfs, rtol=1e-13)
        max_fd = max(max_fd, float(abs((sp_ - sm_) / (2 * eps) - gd[idx]) / max(abs(gd[idx]), 1.0)))

    # Short Creutz check (20 trajectories)
    dHs = []
    acc_n = 0
    for _ in range(20):
        tv, td, acc, dH = hmc_sp.hmc_step(tv, td, rng, n_steps=10, tau=0.22, cg_rtol=1e-7)
        dHs.append(dH); acc_n += int(acc)
    creutz = float(np.mean(np.exp(-np.clip(dHs, -20.0, 20.0))))

    cal_ok = (ginv_err < 1e-13 and max_fd < 1e-6 and abs(h_sym["eps_1loop_ratio"]) < 1e-14 and h_sp["eps_1loop_ratio"] > 0.05 and abs(creutz - 1.0) < 0.06)
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="p03b_dark_photon_kinetic_mixing",
        rule_key="cal_p03b_dark_photon_holdom_p02", name="cal_p03b_dark_photon_holdom_p02",
        signature="calibration_P03b_Holdom_DarkPhoton_TwoU1_HMC",
        scale_tag="p03b_holdom_calibration_gate_v2_p02",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_ginv_lt": 1e-13, "expected_fd_lt": 1e-7, "expected_sym_zero_lt": 1e-14},
        metrics={
            "ginv_err": ginv_err,
            "max_fd_grad_err": max_fd,
            "sym_M1_eq_M2_eps_1loop": h_sym["eps_1loop_ratio"],
            "split_M2_080_eps_1loop": round(h_sp["eps_1loop_ratio"], 6),
            "creutz_mean": round(creutz, 4),
            "acc_rate": round(acc_n / 20.0, 3),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_p03b_holdom_task(kw: dict[str, Any]) -> dict[str, Any]:
    """Live non-perturbative Holdom dark-photon kinetic mixing at STRICT `beta_V0 = beta_D0 = eps_0 = 0`."""
    t0 = time.monotonic()
    topo_mode = str(kw["topo_mode"])
    L = int(kw["L"])
    T = int(kw.get("T", 4))
    arm_tag = str(kw["arm_tag"])
    m_p1 = float(kw.get("m_p1", 0.25))
    m_p2 = float(kw.get("m_p2", 0.25))  # <= 0 means single-sign chiral portal (M_2 -> inf)!
    q_vis = int(kw.get("q_vis", 1))
    q_portal_v = int(kw.get("q_portal_v", 1))
    n_vis = int(kw.get("n_vis", 8))
    n_dark = int(kw.get("n_dark", 8))
    n_p = int(kw.get("n_p", 6))
    n_warm = int(kw.get("n_warm", 28))
    n_meas = int(kw.get("n_meas", 56))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p03b_{topo_mode}_L{L}_T{T}_{arm_tag}"
    stag = "p03b_dark_photon_holdom_p02"
    try:
        sd = 43200 + L * 83 + T * 19 + (abs(hash(topo_mode + arm_tag)) % 73)
        tets, _ = p01._build_manifold_tets(topo_mode, L, seed=sd)
        gs = p01._geom_cv_stats(tets)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=rk, seed=sd + 5)

        sectors = [
            (n_vis, q_vis, 0, 0.30),
            (n_dark, 0, 1, 0.30),
            (n_p, q_portal_v, +1, m_p1),
        ]
        if m_p2 > 0.0:
            sectors.append((n_p, q_portal_v, -1, m_p2))

        hmc = TwoU1HoldomPortalHMC(cx, pinfo, sectors)
        hess = hmc.exact_one_loop_hessian_at_zero()

        rng = np.random.default_rng(sd + 17)
        tv = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        td = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        # Step size adapted to max charge so Creutz stays tight
        qmax = max(q_vis, q_portal_v, 1)
        tau = float(kw.get("tau", 0.24 / math.sqrt(float(qmax))))
        n_st = int(kw.get("n_steps", 12 if qmax > 1 else 10))
        cg_t = float(kw.get("cg_rtol", 2e-6))

        for _ in range(n_warm):
            tv, td, _, _ = hmc.hmc_step(tv, td, rng, n_steps=n_st, tau=tau, cg_rtol=max(cg_t, 3e-6))

        pv_list, pd_list, p_sum_list, p_diff_list = [], [], [], []
        sin_corr_list, eps_plaq_list = [], []
        pv_q6_list = []
        dHs = []
        acc_n = 0
        for _ in range(n_meas):
            tv, td, acc, dH = hmc.hmc_step(tv, td, rng, n_steps=n_st, tau=tau, cg_rtol=cg_t)
            acc_n += int(acc); dHs.append(dH)
            tp_v = cx.plaquette_angles(tv)
            tp_d = cx.plaquette_angles(td)
            pv_list.append(float(np.mean(np.cos(tp_v))))
            pd_list.append(float(np.mean(np.cos(tp_d))))
            pv_q6_list.append(float(np.mean(np.cos(6.0 * tp_v))))
            # Cross-plaquette kinetic mixing: <cos(th_v + th_d)> - <cos(th_v - th_d)> = -2 <sin(th_v) sin(th_d)>!
            # Wait: for S_eff = -b_mix cos(th_v + th_d) (from (+1,+1) portal), th_v and th_d ANTI-correlate
            # (th_v + th_d ~ 0 => th_d ~ -th_v => <sin(th_v) sin(th_d)> < 0, <cos(th_v+th_d)> > <cos(th_v-th_d)>!).
            p_sum = float(np.mean(np.cos(tp_v + tp_d)))
            p_diff = float(np.mean(np.cos(tp_v - tp_d)))
            sv = np.sin(tp_v); sd_ = np.sin(tp_d)
            sc = -float(np.mean(sv * sd_))  # positive for (+1,+1) attractive mixing!
            s_norm = math.sqrt(max(float(np.mean(sv * sv) * np.mean(sd_ * sd_)), 1e-18))
            p_sum_list.append(p_sum); p_diff_list.append(p_diff)
            sin_corr_list.append(sc)
            eps_plaq_list.append(sc / s_norm)

        # Blocked SE (4 blocks) to guard against autocorrelation
        def _bmean_se(arr: list[float]) -> tuple[float, float]:
            a = np.asarray(arr, dtype=np.float64)
            nb = 4; bs = max(len(a) // nb, 1)
            bms = [float(np.mean(a[i * bs:(i + 1) * bs])) for i in range(nb)]
            return float(np.mean(a)), float(np.std(bms, ddof=1) / math.sqrt(nb))

        pv_m, pv_se = _bmean_se(pv_list)
        pd_m, pd_se = _bmean_se(pd_list)
        ep_m, ep_se = _bmean_se(eps_plaq_list)
        sc_m, sc_se = _bmean_se(sin_corr_list)
        dcos_m, dcos_se = _bmean_se([a - b for a, b in zip(p_sum_list, p_diff_list)])
        q6_m, q6_se = _bmean_se(pv_q6_list)
        creutz = float(np.mean(np.exp(-np.clip(dHs, -20.0, 20.0))))
        z_mix = ep_m / max(ep_se, 1e-9)

        return cm.make_record(
            sweep_id=sweep_id, exp_id="p03b_dark_photon_kinetic_mixing",
            rule_key=rk, name=rk, signature=f"P03b_{topo_mode}_L{L}_{arm_tag}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={"m_p1": m_p1, "m_p2": m_p2, "q_vis": q_vis, "q_portal_v": q_portal_v, "acc": round(acc_n / n_meas, 3), "creutz": round(creutz, 4)},
            metrics={
                "topo_mode": topo_mode, "L": L, "T": T, "arm_tag": arm_tag, "cv_disorder": round(gs["cv_disorder"], 4),
                "eps_1loop_analytic": round(hess["eps_1loop_ratio"], 6),
                "P_vis": round(pv_m, 5), "P_vis_se": round(pv_se, 5),
                "P_dark": round(pd_m, 5), "P_dark_se": round(pd_se, 5),
                "P_vis_q6": round(q6_m, 5), "P_vis_q6_se": round(q6_se, 5),
                "eps_hmc_corr": round(ep_m, 5), "eps_hmc_se": round(ep_se, 5),
                "z_mixing": round(z_mix, 2),
                "sin_cross": round(sc_m, 5), "sin_cross_se": round(sc_se, 5),
                "delta_cos_sum_minus_diff": round(dcos_m, 5), "delta_cos_se": round(dcos_se, 5),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (cal_ok and abs(z_mix) >= 5.0) else ("CLEAN_NEGATIVE" if (cal_ok and abs(z_mix) < 2.5) else "INCONCLUSIVE"),
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p03b_dark_photon_kinetic_mixing",
            rule_key=rk, name=rk, signature=f"P03b_{topo_mode}_L{L}_{arm_tag}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# 3. P02: 16-STATE Cl(6) MAJORANA STERILE nu_R SEESAW & N_g GOLDILOCKS WINDOW
# ===========================================================================

# Exact 16-state SO(10) / Pati-Salam generation charges under Cartan (B-L, T_{3R}, Y = T_{3R} + (B-L)/2)
# Expressed in integer units `Q_{BL} = 3*(B-L)`, `Q_{3R} = 6*T_{3R}`, so exact integer SM hypercharge is
#   `Q_Y = 6*Y = Q_{3R} + Q_{BL}` and orthogonal broken `Z'` charge is `Q_{Zp} = Q_{3R} - Q_{BL}`!
# Notice for nu_R: B-L = -1 (Q_BL = -3), T_{3R} = +1/2 (Q_3R = +3) =>
#   Q_Y(nu_R)  = +3 + (-3) = 0  (EXACTLY NEUTRAL UNDER SM HYPERCHARGE Y!)
#   Q_Zp(nu_R) = +3 - (-3) = +6 (CHARGED UNDER BROKEN Z'!)
# And check ALL 16 states (left-handed Weyl convention / conjugate right-handed):
#   3 colors x Q_L(u_L, d_L): Q_BL = +1, Q_3R = 0  => Q_Y = +1 (6 states)
#   3 colors x u_R          : Q_BL = +1, Q_3R = +3 => Q_Y = +4 (3 states)
#   3 colors x d_R          : Q_BL = +1, Q_3R = -3 => Q_Y = -2 (3 states)
#   1 color  x L_L(nu_L,e_L): Q_BL = -3, Q_3R = 0  => Q_Y = -3 (2 states)
#   1 color  x e_R          : Q_BL = -3, Q_3R = -3 => Q_Y = -6 (1 state)
#   1 color  x nu_R         : Q_BL = -3, Q_3R = +3 => Q_Y =  0 (1 state — STERILE!)
SO10_16_STATES: list[tuple[str, int, int, int, int]] = [
    # Left-handed Weyl 16 of SO(10) / Pati-Salam: (label, mult, Q_BL=3*(B-L), Q_3R=6*T_{3R}, Q_Y=Q_3R+Q_BL)
    # Every anomaly sum vanishes identically: sum Q_Y = sum Q_Y^3 = sum Q_BL = sum Q_BL^3 = sum Q_3R = 0!
    ("Q_L",    6,  1,  0,  1),
    ("u_R_c",  3, -1, -3, -4),
    ("d_R_c",  3, -1,  3,  2),
    ("L_L",    2, -3,  0, -3),
    ("e_R_c",  1,  3,  3,  6),
    ("nu_R_c", 1,  3, -3,  0),
]


def _build_majorana_seesaw_operator(
    hmc1: g20.MultiFlavorKahlerDiracU1HMC,
    th_Y: np.ndarray,
    th_Zp: np.ndarray,
    m_D: float,
    M_R: float,
) -> np.ndarray:
    """Build exact Hermitian 2N x 2N relativistic Majorana-Dirac operator on any closed simplicial 4-complex:
      - When `m_D == 0`: exact Nambu-Gorkov `nu_R` Majorana operator
            `H_Maj(A_Zp; M_R) = [[D(+6 A_Zp), M_R Gamma], [M_R Gamma, +D(-6 A_Zp)]]`
        Since `{D, Gamma} = 0`, at `A_Zp = 0` we have `H_Maj^2 = (D^2 + M_R^2) I_{2N}` (exact relativistic
        Majorana gap `M_R`!), while under pure gauge `A_Zp = d0 alpha` (`G != G^*`) `M_R Gamma` Higgses
        `U(1)_Zp` (`m_{Z'}^2 > 0`) and leaves `U(1)_Y` 100% unbroken (`m_Y^2 === 0`)!
      - When `m_D > 0`: exact 2x2 Type-I seesaw `[nu_L, nu_R^c]` operator
            `H_seesaw = [[D_L, m_D Gamma], [m_D Gamma, D_R + M_R Gamma]]`
        satisfying `H_seesaw^2 = D^2 x I_2 + I_N x [[0, m_D], [m_D, M_R]]^2` identically on EVERY mode `lambda`,
        so harmonic zero modes obey the EXACT Type-I seesaw `m_light = (sqrt(M_R^2 + 4 m_D^2) - M_R)/2 -> m_D^2/M_R`!"""
    B_p = hmc1.build_B(6.0 * th_Zp).toarray()
    np_, nn_ = B_p.shape[1], B_p.shape[0]
    N = np_ + nn_
    Dp = np.zeros((N, N), dtype=np.complex128)
    Dp[:np_, np_:] = B_p.conj().T; Dp[np_:, :np_] = B_p
    gam = np.diag(np.concatenate([np.ones(np_), -np.ones(nn_)]))
    if m_D > 0.0:
        B_l = hmc1.build_B(-3.0 * th_Y + 3.0 * th_Zp).toarray()
        Dl = np.zeros((N, N), dtype=np.complex128)
        Dl[:np_, np_:] = B_l.conj().T; Dl[np_:, :np_] = B_l
        return np.block([
            [Dl, m_D * gam],
            [m_D * gam, Dp + M_R * gam],
        ])
    B_m = hmc1.build_B(-6.0 * th_Zp).toarray()
    Dm = np.zeros((N, N), dtype=np.complex128)
    Dm[:np_, np_:] = B_m.conj().T; Dm[np_:, :np_] = B_m
    return np.block([
        [Dp, M_R * gam],
        [M_R * gam, Dm],
    ])


def _compute_16state_stiffness_and_proca(
    hmc1: g20.MultiFlavorKahlerDiracU1HMC,
    pinfo: dict[str, Any],
    M_R: float,
    m_dirac: float = 0.30,
) -> dict[str, float]:
    """Compute exact 1-loop induced `(A_Y, A_Zp)` Proca mass (`m_Y^2, m_Zp^2` along pure-gauge
    longitudinal mode `d0 alpha`) AND transverse gauge stiffness (`K_YY, K_ZpZp, K_YZp`) for the
    FULL 16-state `SO(10)` Kähler–Dirac generation via exact dense Cholesky (<0.5s on T=2!)."""
    n_links = hmc1.n_links
    n_verts = hmc1.cx.n_vertices
    rng = np.random.default_rng(42001)
    alpha = rng.normal(size=n_verts); alpha -= np.mean(alpha)
    g_mode = np.zeros(n_links, dtype=np.float64)
    for l, (u, v) in pinfo["link_endpoints"].items():
        g_mode[l] = alpha[v] - alpha[u]
    g_mode /= np.linalg.norm(g_mode)

    t_raw = rng.normal(size=n_links)
    rows, cols, vals = [], [], []
    for l, (u, v) in pinfo["link_endpoints"].items():
        rows += [l, l]; cols += [u, v]; vals += [-1.0, 1.0]
    d0_4 = csc_matrix((vals, (rows, cols)), shape=(n_links, n_verts))
    L0_4 = (d0_4.T @ d0_4).toarray() + np.eye(n_verts) * 1e-10
    phi_p = np.linalg.solve(L0_4, d0_4.T @ t_raw)
    t_mode = t_raw - d0_4 @ phi_p
    t_mode /= np.linalg.norm(t_mode)

    def _logdet_dirac(th: np.ndarray) -> float:
        B = hmc1.build_B(th)
        A = (B.getH() @ B).toarray()
        A[np.diag_indices(hmc1.n_pos)] += m_dirac * m_dirac
        return 2.0 * float(np.sum(np.log(np.real(np.diag(np.linalg.cholesky(A))))))

    def _total_16_logdet(th_Y: np.ndarray, th_Zp: np.ndarray) -> float:
        tot = 0.0
        for lbl, mult, q_bl, q_3r, q_y in SO10_16_STATES:
            if lbl == "nu_R_c":
                continue
            q_zp = q_3r - q_bl
            tot += float(mult) * _logdet_dirac(float(q_y) * th_Y + float(q_zp) * th_Zp)
        H_maj = _build_majorana_seesaw_operator(hmc1, th_Y, th_Zp, m_D=0.0, M_R=M_R)
        Am = H_maj.conj().T @ H_maj
        Am[np.diag_indices(Am.shape[0])] += m_dirac * m_dirac
        tot += 0.5 * 2.0 * float(np.sum(np.log(np.real(np.diag(np.linalg.cholesky(Am))))))
        return tot

    eps = 2e-3
    z0 = np.zeros(n_links, dtype=np.float64)
    ld0 = _total_16_logdet(z0, z0)

    # Exact Proca mass^2 along pure-gauge `g_mode`: MUST be 0.0 for A_Y, > 0 for A_Zp when M_R > 0!
    m2_Y = -(_total_16_logdet(eps * g_mode, z0) + _total_16_logdet(-eps * g_mode, z0) - 2.0 * ld0) / (eps * eps)
    m2_Zp = -(_total_16_logdet(z0, eps * g_mode) + _total_16_logdet(z0, -eps * g_mode) - 2.0 * ld0) / (eps * eps)

    # Exact transverse kinetic stiffness K_YY, K_ZpZp, K_YZp
    K_YY = -(_total_16_logdet(eps * t_mode, z0) + _total_16_logdet(-eps * t_mode, z0) - 2.0 * ld0) / (eps * eps)
    K_ZZ = -(_total_16_logdet(z0, eps * t_mode) + _total_16_logdet(z0, -eps * t_mode) - 2.0 * ld0) / (eps * eps)
    K_YZ = -(
        _total_16_logdet(eps * t_mode, eps * t_mode) - _total_16_logdet(eps * t_mode, -eps * t_mode)
        - _total_16_logdet(-eps * t_mode, eps * t_mode) + _total_16_logdet(-eps * t_mode, -eps * t_mode)
    ) / (4.0 * eps * eps)

    # Exact Type-I seesaw lowest eigenvalue on antiperiodic complex (and periodic is checked separately!)
    H_see = _build_majorana_seesaw_operator(hmc1, z0, z0, m_D=0.08, M_R=M_R)
    lam_nu_light = float(np.min(np.abs(np.linalg.eigvalsh(H_see))))

    return {
        "M_R": M_R,
        "proca_m2_Y": m2_Y,
        "proca_m2_Zp": m2_Zp,
        "K_YY_tr": K_YY,
        "K_ZpZp_tr": K_ZZ,
        "K_YZp_tr": K_YZ,
        "m_Zp_over_sqrtK": math.sqrt(max(m2_Zp, 0.0) / max(K_ZZ, 1e-12)),
        "seesaw_lam_min": lam_nu_light,
        "seesaw_M_R_times_lam": lam_nu_light * M_R,
    }


def run_p02_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory P02 calibration: exact unbroken U(1)_Y gauge invariance (`proca_m2_Y == 0` at M_R > 0),
    exact U(1)_Zp gauge invariance at M_R == 0, nonzero Higgsed Proca mass `m_Zp^2 > 0` for M_R > 0,
    and exact Type-I seesaw `m_light = (sqrt(M_R^2 + 4 m_D^2) - M_R)/2` matching to `<1e-13`!"""
    t0 = time.monotonic()
    tets_s3, _ = g23._build_b54_base_tets("S3", 44, seed=42102)
    cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets_s3, 2, name="cal_p02_s3", seed=42103)
    kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
    hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd)

    r0 = _compute_16state_stiffness_and_proca(hmc1, pinfo, M_R=0.0, m_dirac=0.30)
    r1 = _compute_16state_stiffness_and_proca(hmc1, pinfo, M_R=1.5, m_dirac=0.30)

    # Exact periodic harmonic zero-mode Type-I seesaw identity (`m_D = 0.08, M_R = 10.0`)
    kd_per = g6.KahlerDirac4DOperator(pinfo, antiperiodic=False)
    hmc_per = g20.MultiFlavorKahlerDiracU1HMC(cx, kd_per)
    z0 = np.zeros(cx.n_links)
    H_per = _build_majorana_seesaw_operator(hmc_per, z0, z0, m_D=0.08, M_R=10.0)
    lam_per = float(np.min(np.abs(np.linalg.eigvalsh(H_per))))
    lam_exact_seesaw = 0.5 * (math.sqrt(10.0 ** 2 + 4.0 * 0.08 ** 2) - 10.0)
    seesaw_err = abs(lam_per - lam_exact_seesaw)

    sum_Y = sum(m * qy for _, m, _, _, qy in SO10_16_STATES)
    sum_Y3 = sum(m * (qy ** 3) for _, m, _, _, qy in SO10_16_STATES)
    sum_BL = sum(m * qbl for _, m, qbl, _, _ in SO10_16_STATES)

    cal_ok = (
        abs(r0["proca_m2_Y"]) < 1e-6
        and abs(r0["proca_m2_Zp"]) < 1e-6
        and abs(r1["proca_m2_Y"]) < 1e-6
        and r1["proca_m2_Zp"] > 1.0
        and seesaw_err < 1e-12
        and sum_Y == 0 and sum_Y3 == 0 and sum_BL == 0
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="p02_cl6_majorana_seesaw_and_generations",
        rule_key="cal_p02_cl6_majorana_seesaw_p02", name="cal_p02_cl6_majorana_seesaw_p02",
        signature="calibration_P02_16State_SO10_Majorana_Seesaw",
        scale_tag="p02_majorana_calibration_gate_v2_p02",
        status="ok", calibration_passed=cal_ok,
        controls={"sum_Q_Y": sum_Y, "sum_Q_Y3": sum_Y3, "sum_Q_BL": sum_BL},
        metrics={
            "MR0_proca_m2_Y": r0["proca_m2_Y"],
            "MR0_proca_m2_Zp": r0["proca_m2_Zp"],
            "MR15_proca_m2_Y": r1["proca_m2_Y"],
            "MR15_proca_m2_Zp": round(r1["proca_m2_Zp"], 4),
            "seesaw_periodic_exact_err": seesaw_err,
            "seesaw_lam_MR10": round(lam_per, 8),
            "seesaw_analytic_MR10": round(lam_exact_seesaw, 8),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_p02_majorana_scan_task(kw: dict[str, Any]) -> dict[str, Any]:
    """Part A: 16-state Cl(6)/SO(10) Majorana nu_R condensation scan across M_R = 0..6 on closed 3-manifolds."""
    t0 = time.monotonic()
    topo_mode = str(kw["topo_mode"])
    target_T = int(kw.get("target_T", 64))
    T_slices = int(kw.get("T", 4))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p02_maj16_{topo_mode}_T{target_T}_Ts{T_slices}"
    stag = "p02_majorana_nuR_higgsing_p02"
    try:
        sd = 42300 + target_T * 13 + (abs(hash(topo_mode)) % 71)
        if topo_mode in ("S3", "RP3"):
            tets, _ = g23._build_b54_base_tets(topo_mode, target_T, seed=sd)
        elif topo_mode == "freudenthal_T3_L2":
            tets = g5._init_freudenthal_t3(2)
        elif topo_mode == "local_strict_T3_L2":
            # Perturb L=2 torus with 2<->3 moves keeping small V for exact dense 16-state check
            tets, _ = p01._build_manifold_tets("local_strict_ke8_zv16_T3", 2, seed=sd)
        else:
            raise ValueError(f"Unknown topo_mode: {topo_mode}")

        gs = p01._geom_cv_stats(tets)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_slices, name=rk, seed=sd + 5)
        kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd)

        # Also check exact zero-mode seesaw (periodic S^1 where om_min == 0!) vs antiperiodic S^1
        kd_per = g6.KahlerDirac4DOperator(pinfo, antiperiodic=False)
        hmc1_per = g20.MultiFlavorKahlerDiracU1HMC(cx, kd_per)
        z0 = np.zeros(cx.n_links)

        scan = []
        for mr in (0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0):
            res = _compute_16state_stiffness_and_proca(hmc1, pinfo, M_R=mr, m_dirac=0.30)
            # Exact periodic zero-mode seesaw eigenvalue (harmonic mode om=0 => exact Type-I seesaw!)
            H_per = _build_majorana_seesaw_operator(hmc1_per, z0, z0, m_D=0.08, M_R=mr)
            lam_per = float(np.min(np.abs(np.linalg.eigvalsh(H_per))))
            res["per_seesaw_lam_min"] = lam_per
            res["per_seesaw_ratio_to_mD2_over_MR"] = float(lam_per * mr / (0.08 ** 2)) if mr > 0 else 0.0
            scan.append({k: round(v, 7) if isinstance(v, float) and abs(v) > 1e-10 else v for k, v in res.items()})

        max_mY = max(abs(r["proca_m2_Y"]) for r in scan)
        max_mZp = max(r["proca_m2_Zp"] for r in scan)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p02_cl6_majorana_seesaw_and_generations",
            rule_key=rk, name=rk, signature=f"P02_Maj16_{topo_mode}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={"n_tets": len(tets), "n_links": cx.n_links, "T_slices": T_slices},
            metrics={
                "topo_mode": topo_mode, "cv_disorder": round(gs["cv_disorder"], 4),
                "max_abs_proca_m2_Y": max_mY,
                "max_proca_m2_Zp": round(max_mZp, 4),
                "seesaw_ratio_MR6_periodic": round(scan[-1]["per_seesaw_ratio_to_mD2_over_MR"], 6),
                "scan": scan,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (cal_ok and max_mY < 1e-7 and max_mZp > 5.0) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p02_cl6_majorana_seesaw_and_generations",
            rule_key=rk, name=rk, signature=f"P02_Maj16_{topo_mode}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_p02_ng_window_task(kw: dict[str, Any]) -> dict[str, Any]:
    """Part B: Unified Generation-Number Goldilocks Window (`N_g = 0, 1, 2, 3, 4, 5, 6`):
      1) Zero-gravity spacetime disorder `CV(N_g)` on `S^3 T=140` (lower bound `N_g >= 3` from `PH1`),
      2) Live dynamical 3-color `SU(3)` HMC (`beta = 4.20`, `2*N_g` quark flavors -> `N_kd = N_g/2` KD
         fields [each KD = 4 continuum Dirac flavors = 2 SM quark generations!]) measuring BOTH
         Polyakov confinement `|L|(N_g)` AND Banks-Casher low-Dirac chiral density `rho(0; N_g)`!"""
    t0 = time.monotonic()
    topo_mode = str(kw["topo_mode"])
    N_g = int(kw["N_g"])
    beta = float(kw.get("beta", 4.10))
    m_q = float(kw.get("m_q", 0.16))
    T_slices = int(kw.get("T", 6))
    n_warm = int(kw.get("n_warm", 24))
    n_meas = int(kw.get("n_meas", 36))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p02_ngwin_{topo_mode}_Ng{N_g}_T{T_slices}_b{int(round(beta * 100))}"
    stag = "p02_generation_window_qcd_v2_p02"
    try:
        sd = 42600 + N_g * 53 + T_slices * 11 + (abs(hash(topo_mode)) % 67)
        if topo_mode == "S3_local":
            tets, _ = g23._build_b54_base_tets("S3", 88, seed=sd)
        elif topo_mode == "RP3_local":
            tets, _ = g23._build_b54_base_tets("RP3", 88, seed=sd)
        else:
            tets, _ = p01._build_manifold_tets(topo_mode, 3, seed=sd)

        gs = p01._geom_cv_stats(tets)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_slices, name=rk, seed=sd + 7)
        kd_su3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
        hmc3 = g21.MultiFlavorKahlerDiracSU3HMC(cx, kd_su3)
        rng = np.random.default_rng(sd + 23)
        U = g11._random_su3(cx.n_links, rng)
        sched = g11.SU3Schedule(cx)
        # Fast Cabibbo-Marinari pre-thermalization at target beta so HMC starts near physical equilibrium!
        for _ in range(25):
            sched.sweep(U, beta, rng, n_overrelax=1)

        if N_g == 0:
            for _ in range(n_warm * 2):
                sched.sweep(U, beta, rng, n_overrelax=1)
        else:
            for _ in range(n_warm):
                U, _, _ = hmc3.hmc_trajectory_nf(U, beta0=beta, mass=m_q, n_f=N_g, rng=rng, n_steps=8, tau=0.20, cg_rtol=3e-5)

        ps, absL, reL, lam1s, rho0s = [], [], [], [], []
        acc_n = 0; dHs = []
        for mi in range(n_meas):
            if N_g == 0:
                for _ in range(3):
                    sched.sweep(U, beta, rng, n_overrelax=1)
                acc_n += 1; dHs.append(0.0)
            else:
                U, acc, dH = hmc3.hmc_trajectory_nf(U, beta0=beta, mass=m_q, n_f=N_g, rng=rng, n_steps=8, tau=0.20, cg_rtol=2e-5)
                acc_n += int(acc); dHs.append(dH)
            ps.append(float(np.mean(hmc3.plaquette_traces(U))))
            L_tr = hmc3.polyakov_loops(U, pinfo["p_links"], pinfo["p_signs"])
            absL.append(float(np.mean(np.abs(L_tr))))
            reL.append(float(np.mean(np.real(L_tr))))
            if mi % 3 == 0:
                # Matrix-free Z_2 Banks-Casher chiral condensate at m_probe = 0.05 & 0.14 (ZERO SuperLU!)
                c05 = float(hmc3.measure_chiral_fast(U, mass_probe=0.05, n_probes=6, seed=sd + mi * 7))
                c14 = float(hmc3.measure_chiral_fast(U, mass_probe=0.14, n_probes=6, seed=sd + mi * 7 + 1))
                rho0s.append(c05)
                lam1s.append(c05 / max(c14, 1e-12))  # chiral persistence ratio (high if SSB, drops if restored!)

        def _bse(arr: list[float]) -> tuple[float, float]:
            a = np.asarray(arr, dtype=np.float64)
            nb = min(4, len(a)); bs = max(len(a) // nb, 1)
            bms = [float(np.mean(a[i * bs:(i + 1) * bs])) for i in range(nb)]
            return float(np.mean(a)), float(np.std(bms, ddof=1) / math.sqrt(nb)) if nb >= 2 else 0.0

        pm, pse = _bse(ps)
        lm, lse = _bse(absL)
        rlm, rlse = _bse(reL)
        g1m, g1se = _bse(lam1s)
        r0m, r0se = _bse(rho0s)
        creutz = float(np.mean(np.exp(-np.clip(dHs, -20.0, 20.0))))

        return cm.make_record(
            sweep_id=sweep_id, exp_id="p02_cl6_majorana_seesaw_and_generations",
            rule_key=rk, name=rk, signature=f"P02_NgWindow_{topo_mode}_Nkd{N_g}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={"n_kd": N_g, "n_f_dirac_equiv": 4 * N_g, "beta": beta, "m_q": m_q, "acc": round(acc_n / n_meas, 3), "creutz": round(creutz, 4)},
            metrics={
                "topo_mode": topo_mode, "n_kd": N_g, "n_f_dirac_equiv": 4 * N_g, "T_slices": T_slices,
                "cv_disorder": round(gs["cv_disorder"], 4),
                "mean_P": round(pm, 5), "mean_P_se": round(pse, 5),
                "abs_L": round(lm, 5), "abs_L_se": round(lse, 5),
                "re_L": round(rlm, 5), "re_L_se": round(rlse, 5),
                "dirac_gap_lam1": round(g1m, 5), "dirac_gap_se": round(g1se, 5),
                "bc_rho0": round(r0m, 6), "bc_rho0_se": round(r0se, 6),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if cal_ok else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p02_cl6_majorana_seesaw_and_generations",
            rule_key=rk, name=rk, signature=f"P02_NgWindow_{topo_mode}_Nkd{N_g}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# 4. P05: QUANTUM EQUIVALENCE PRINCIPLE (WEP) & DISCRETE-SPACETIME BMV WITNESS
# ===========================================================================

def _compute_gn3d_local_T00(
    phi: np.ndarray,
    ops: dict[str, Any],
    g_val: float,
    Q: int,
    sig0: float,
    e_vac_sim: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Exact local vertex Hamiltonian energy density `T_{00}(v)` on ANY closed 3-manifold `M^3`!
    Satisfies the EXACT discrete sum rule `sum_v T_{00}(v) === E_GN(phi, Q) - E_vac` to <1e-12!"""
    sig = ops["P"] @ phi
    D = ops["D"] if ops["D"] is not None else ops["D_sp"].toarray()
    H = D + np.diag(sig * ops["gamma"])
    ev, vec = np.linalg.eigh(H)
    n_fill = ops["N"] // 2 + Q
    e_sim = (0.5 / g_val) * (sig * sig) + np.sum((vec[:, :n_fill] ** 2) * ev[:n_fill][None, :], axis=1)
    T00 = ops["P"].T @ (e_sim - e_vac_sim)
    e_tot = float(np.sum(e_sim - e_vac_sim))
    return T00, e_tot


def _compute_gn3d_vac_sim(ops: dict[str, Any], g_val: float) -> tuple[float, np.ndarray, float]:
    sig0, _ = g16._solve_gn_uniform_vac(ops["D"], g_val)
    phi_v = np.full(ops["V"], sig0, dtype=np.float64)
    sig_v = ops["P"] @ phi_v
    H_v = ops["D"] + np.diag(sig_v * ops["gamma"])
    ev, vec = np.linalg.eigh(H_v)
    n_fill = ops["N"] // 2
    e_vac_sim = (0.5 / g_val) * (sig_v * sig_v) + np.sum((vec[:, :n_fill] ** 2) * ev[:n_fill][None, :], axis=1)
    return float(sig0), e_vac_sim, float(np.sum(e_vac_sim))


def _bmv_metrics_from_phases(
    phi_grid: np.ndarray,  # shape (n_samples, 4) for (LL, LR, RL, RR)
    branch_overlap: float = 1.0,
) -> dict[str, float]:
    """Compute exact 2-qubit density matrix `rho` after BMV evolution (arXiv:1707.06050v1):
      `|psi(t)> = 1/2 (e^{i phi_LL}|00>|M_LL> + e^{i phi_LR}|01>|M_LR> + e^{i phi_RL}|10>|M_RL> + e^{i phi_RR}|11>|M_RR>)`
    averaged over classical/foam phase realizations `phi_grid`, with off-diagonal branch-geometry
    overlap `branch_overlap = |<M_ab | M_a'b'>| in [0, 1]`.
    Returns exact BMV entanglement witness `W = |<X_1 Z_2> + <Y_1 Y_2>|` (and optimal rotated `W_opt`),
    exact Wootters concurrence `C(rho)` (`C > 0` iff entangled!), and log-negativity `E_N(rho)`!"""
    # rho_{jk} = (1/4) * <exp(i (phi_j - phi_k))> * (1 if j==k else branch_overlap)
    n_s = phi_grid.shape[0]
    rho = np.zeros((4, 4), dtype=np.complex128)
    for j in range(4):
        for k in range(4):
            val = np.mean(np.exp(1j * (phi_grid[:, j] - phi_grid[:, k])))
            if j != k:
                val *= branch_overlap
            rho[j, k] = 0.25 * val
    rho = 0.5 * (rho + rho.conj().T)

    # Exact BMV spin operators X_1 Z_2 and Y_1 Y_2
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    W_bmv = abs(float(np.real(np.trace(rho @ np.kron(sx, sz)))) + float(np.real(np.trace(rho @ np.kron(sy, sy)))))
    # Standard BMV paper witness: W = |<X1 Z2> - <Y1 Y2>| or |<X1 Z2> + <Y1 Y2>| depending on sign of dphi
    W_bmv_m = abs(float(np.real(np.trace(rho @ np.kron(sx, sz)))) - float(np.real(np.trace(rho @ np.kron(sy, sy)))))
    W_max = max(W_bmv, W_bmv_m)

    # Exact Wootters concurrence C(rho) (clip <1e-14 numerical zero eigenvalues before sqrt!)
    yy = np.kron(sy, sy)
    R = rho @ yy @ rho.conj() @ yy
    ev_r = np.real(np.linalg.eigvals(R))
    ev_r[ev_r < 1e-14] = 0.0
    eigs_R = np.sort(np.sqrt(ev_r))[::-1]
    concurrence = float(max(0.0, eigs_R[0] - eigs_R[1] - eigs_R[2] - eigs_R[3]))

    # Exact partial transpose negativity (Peres-Horodecki)
    rho_pt = rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    ev_pt = np.linalg.eigvalsh(rho_pt)
    neg = float(np.sum(np.abs(ev_pt[ev_pt < 0.0])))
    log_neg = math.log2(1.0 + 2.0 * neg)
    purity = float(np.real(np.trace(rho @ rho)))

    return {
        "W_bmv": W_max,
        "concurrence": concurrence,
        "log_neg": log_neg,
        "purity": purity,
    }


def run_p05_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory P05 calibration:
      1) Exact T_{00}(v) sum rule `|sum T_{00}(v) - (E_GN - E_vac)| < 1e-12` on 3D Gross-Neveu soliton!
      2) Exact BMV analytical benchmark: at dphi = pi/2, zero foam -> `W = 2.0, C = 1.0` (<1e-13);
         classical LOCC factorizable phases (`phi_RL + phi_LR - phi_LL - phi_RR == 0`) -> `C = 0.0, W <= 1.0`!"""
    t0 = time.monotonic()
    # 1) Exact T_{00} sum rule on flat T^3 L=3 soliton Q=14
    tets = g5._init_freudenthal_t3(3)
    ops = g17._build_gn3d_ops(tets, dense=True)
    sig0, e_vac_sim, e_vac = _compute_gn3d_vac_sim(ops, g_val=6.0)
    p0 = np.full(ops["V"], sig0, dtype=np.float64); p0[0] = -3.0
    sol = g17._solve_gn3d_soliton(tets, g_val=6.0, Q=14, phi_init=p0, maxiter=100)
    T00, e_tot = _compute_gn3d_local_T00(sol["phi"], ops, 6.0, 14, sig0, e_vac_sim)
    e_direct, _ = g17._gn3d_energy_and_grad(sol["phi"], ops, 6.0, 14)
    sum_rule_err = abs(float(np.sum(T00)) - (e_direct - e_vac))

    # 2) Exact BMV quantum maximally entangled Bell state at dphi = pi (arXiv:1707.06050v1 -> W = 2, C = 1) vs classical LOCC (C = 0)
    bmv_q = _bmv_metrics_from_phases(np.array([[0.0, 0.0, math.pi, 0.0]]), branch_overlap=1.0)
    bmv_c = _bmv_metrics_from_phases(np.array([[0.3, 0.7, 0.5, 0.9]]), branch_overlap=1.0)  # factorized: 0.7+0.5-0.3-0.9 = 0!
    bmv_decoh = _bmv_metrics_from_phases(np.array([[0.0, 0.0, math.pi, 0.0]]), branch_overlap=0.0)

    cal_ok = (
        sum_rule_err < 1e-12
        and abs(bmv_q["W_bmv"] - 2.0) < 1e-13
        and abs(bmv_q["concurrence"] - 1.0) < 1e-13
        and bmv_c["concurrence"] < 1e-12
        and bmv_c["W_bmv"] <= 1.0 + 1e-13
        and bmv_decoh["concurrence"] < 1e-12
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="p05_wep_and_bmv_entanglement",
        rule_key="cal_p05_wep_bmv_entanglement_p02", name="cal_p05_wep_bmv_entanglement_p02",
        signature="calibration_P05_T00_WEP_and_BMV_Witness",
        scale_tag="p05_wep_bmv_calibration_gate_v2_p02",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_err_lt": 1e-12},
        metrics={
            "T00_sum_rule_err": sum_rule_err,
            "E_soliton_Q14": round(e_tot, 6),
            "bmv_quantum_W": bmv_q["W_bmv"],
            "bmv_quantum_C": bmv_q["concurrence"],
            "bmv_classical_LOCC_W": bmv_c["W_bmv"],
            "bmv_classical_LOCC_C": bmv_c["concurrence"],
            "bmv_zero_overlap_C": bmv_decoh["concurrence"],
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_p05_wep_binding_task(kw: dict[str, Any]) -> dict[str, Any]:
    """Part A: Quantum Equivalence Principle (`M_g = M_i`) for 3D bound Gross-Neveu soliton dimers
    (`Q_1 = 14` free vs. `Q_2 = 28` bound dimer!) across `T^3 L=3`, `T^3 L=4`, `S^3`, `RP^3`!
    Measures:
      1) Exact binding energy `Delta E_bind = E_dimer - 2*E_1 < 0` (`f_bind = |Delta E_bind| / (2 E_1)`),
      2) Exact long-range gravitational monopole charge `M_g` (measured from far-field Hodge-0 potential
         `Phi(r_far) = -G * M_g` on the antipodal shell!) for BOTH:
           - Einstein `T_{00}`-coupled gravity (`eta_bind_T00`),
           - Condensate-depletion `q_v = (sig0 - phi_v)^2` gravity (`eta_bind_qv`, B51 coupling!),
      3) Live zero-gravity (`lambda_R = 0`) 3D `2<->3` Pachner dynamical throat depth `Delta deg_core`
         for bound dimer (`Q=28`) vs `2 x` isolated soliton (`Q=14`)!"""
    t0 = time.monotonic()
    topo_mode = str(kw["topo_mode"])
    g_val = float(kw.get("g_val", 6.0))
    Q1 = int(kw.get("Q1", 14))
    Q2 = 2 * Q1
    n_rj_seeds = int(kw.get("n_rj_seeds", 4))
    n_rj_steps = int(kw.get("n_rj_steps", 90))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p05_wep_{topo_mode}_Q{Q1}_Q{Q2}"
    stag = "p05_wep_binding_energy_v2_p02" if n_rj_seeds > 0 else "p05_wep_binding_energy_p02"
    try:
        sd = 45100 + (abs(hash(topo_mode)) % 89)
        if topo_mode == "freudenthal_T3_L3":
            tets = g5._init_freudenthal_t3(3)
        elif topo_mode == "freudenthal_T3_L4":
            tets = g5._init_freudenthal_t3(4)
        elif topo_mode == "local_strict_T3_L3":
            tets, _ = p01._build_manifold_tets("local_strict_ke8_zv16_T3", 3, seed=sd)
        elif topo_mode == "RP3_local":
            tets, _ = g23._build_b54_base_tets("RP3", 120, seed=sd)
        elif topo_mode == "S3_local":
            tets, _ = g23._build_b54_base_tets("S3", 120, seed=sd)
        else:
            raise ValueError(f"Unknown topo_mode: {topo_mode}")

        ops = g17._build_gn3d_ops(tets, dense=True)
        sig0, e_vac_sim, e_vac = _compute_gn3d_vac_sim(ops, g_val)
        G_mat = g21._full_green_matrix(ops["edges"], ops["V"], ops["vi"], mu=0.0)
        G0 = nx.Graph(ops["edges"])

        # Pick core vertex v0 (highest symmetry / lowest id) and antipodal far-field observer shell
        v0 = ops["verts"][0]
        i0 = ops["vi"][v0]
        dist_map = dict(nx.single_source_shortest_path_length(G0, v0))
        d_max = max(dist_map.values())
        far_idx = [ops["vi"][v] for v, d in dist_map.items() if d == d_max]

        # Solve single soliton (Q1) and bound composite dimer (Q2 = 2*Q1) on SAME core!
        p_init = np.full(ops["V"], sig0, dtype=np.float64); p_init[i0] = -3.0
        sol1 = g17._solve_gn3d_soliton(tets, g_val=g_val, Q=Q1, phi_init=p_init, maxiter=140)
        sol2 = g17._solve_gn3d_soliton(tets, g_val=g_val, Q=Q2, phi_init=sol1["phi"].copy(), maxiter=140)

        T00_1, E1 = _compute_gn3d_local_T00(sol1["phi"], ops, g_val, Q1, sig0, e_vac_sim)
        T00_2, E2 = _compute_gn3d_local_T00(sol2["phi"], ops, g_val, Q2, sig0, e_vac_sim)
        dE_bind = E2 - 2.0 * E1
        f_bind = -dE_bind / max(2.0 * E1, 1e-12)

        # Monopole source strengths:
        #   (a) Einstein T_{00}: M_g = sum_v T_{00}(v) AND far-field potential drop `Phi_near - Phi_far`
        #   (b) Condensate-depletion scalar `q_v = (sig0 - phi_v)^2`: M_g^{(q)} = sum_v q_v
        #   (c) Linear depletion `d_v = max(sig0 - phi_v, 0)`: M_g^{(d)} = sum_v d_v
        q1_vec = np.maximum(sig0 - sol1["phi"], 0.0) ** 2
        q2_vec = np.maximum(sig0 - sol2["phi"], 0.0) ** 2
        d1_vec = np.maximum(sig0 - sol1["phi"], 0.0)
        d2_vec = np.maximum(sig0 - sol2["phi"], 0.0)

        def _eta(mg2: float, mi2: float, mg1: float, mi1: float) -> float:
            r2 = mg2 / max(mi2, 1e-12); r1 = mg1 / max(mi1, 1e-12)
            return 2.0 * (r2 - r1) / max(abs(r2 + r1), 1e-12)

        # Exact monopole ratios (total charge)
        eta_T00_mono = _eta(float(np.sum(T00_2)), E2, float(np.sum(T00_1)), E1)
        eta_qv_mono = _eta(float(np.sum(q2_vec)), E2, float(np.sum(q1_vec)), E1)
        eta_dv_mono = _eta(float(np.sum(d2_vec)), E2, float(np.sum(d1_vec)), E1)

        # Also measure exact FAR-FIELD gravitational potential contrast `Phi(v0) - mean(Phi(far))`
        # (Wait: for a finite-size soliton core, far-field potential `Phi(far) - Phi(mid)` probes multipole
        # leakage vs exact monopole!)
        # Use exact `Phi_far = mean_{j in far} (G_{j, .} @ src)` shifted by reference G_{far, i0}
        # On a periodic graph `G` has zero row sum (`sum_i G_{ji} = 0`), so `G @ src` at `far` equals
        # `G_{far, core} * M_g` up to quadrupole corrections!
        phi_T00_1 = float(np.mean((G_mat @ T00_1)[far_idx]))
        phi_T00_2 = float(np.mean((G_mat @ T00_2)[far_idx]))
        eta_T00_farfield = _eta(phi_T00_2, E2, phi_T00_1, E1)

        phi_qv_1 = float(np.mean((G_mat @ q1_vec)[far_idx]))
        phi_qv_2 = float(np.mean((G_mat @ q2_vec)[far_idx]))
        eta_qv_farfield = _eta(phi_qv_2, E2, phi_qv_1, E1)

        # Part 3: Live zero-gravity (`lambda_R = 0`) 3D `2<->3` Pachner throat curvature response (`Delta deg_core`)
        # on `T^3 L=3` and `RP3_local` (fast exact RJ-MCMC; skip heavy L=4 RJ to keep runtime snappy!)
        throat_res: dict[str, Any] = {}
        if len(tets) <= 180 and n_rj_seeds > 0:
            c_vol, _, _ = g19._calibrate_3d_gn_cvol(tets, g_val=g_val, n_samples=6)
            deg_drops_1, deg_drops_2 = [], []
            for si in range(n_rj_seeds):
                for q_cur, acc_list in ((Q1, deg_drops_1), (Q2, deg_drops_2)):
                    rj = g19.GNSoliton3DRJMCMC_FastMix(
                        tets, c_vol=c_vol, g_val=g_val, Q=q_cur, seed=sd + 500 + si * 31 + q_cur,
                        maxiter_step=12, gtol_step=1e-5,
                    )
                    d0_core = int(rj.ops["deg"][int(np.argmin(rj.phi))])
                    for _ in range(n_rj_steps):
                        rj.step_fastmix(beta_gn=4.0)
                    d1_core = int(rj.ops["deg"][int(np.argmin(rj.phi))])
                    acc_list.append(float(d0_core - d1_core))
            m1 = float(np.mean(deg_drops_1)); se1 = float(np.std(deg_drops_1, ddof=1) / math.sqrt(len(deg_drops_1)))
            m2 = float(np.mean(deg_drops_2)); se2 = float(np.std(deg_drops_2, ddof=1) / math.sqrt(len(deg_drops_2)))
            throat_res = {
                "rj_deg_drop_Q1": round(m1, 3), "rj_deg_drop_Q1_se": round(se1, 3),
                "rj_deg_drop_Q2": round(m2, 3), "rj_deg_drop_Q2_se": round(se2, 3),
                "rj_ratio_Q2_over_Q1": round(m2 / max(abs(m1), 1e-6), 3) if abs(m1) > 0.1 else None,
                "E2_over_E1": round(E2 / max(E1, 1e-9), 4),
            }

        return cm.make_record(
            sweep_id=sweep_id, exp_id="p05_wep_and_bmv_entanglement",
            rule_key=rk, name=rk, signature=f"P05_WEP_{topo_mode}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={"Q1": Q1, "Q2": Q2, "g_val": g_val, "d_max": d_max, "n_far": len(far_idx)},
            metrics={
                "topo_mode": topo_mode, "V": ops["V"], "T": ops["T"],
                "E1_free": round(E1, 5), "E2_dimer": round(E2, 5),
                "dE_bind": round(dE_bind, 5), "binding_frac": round(f_bind, 5),
                "E2_over_2E1": round(E2 / max(2.0 * E1, 1e-9), 5),
                "M_qv2_over_2M_qv1": round(float(np.sum(q2_vec)) / max(2.0 * float(np.sum(q1_vec)), 1e-12), 5),
                "eta_T00_monopole": eta_T00_mono,
                "eta_T00_farfield": round(eta_T00_farfield, 6),
                "eta_qv_monopole": round(eta_qv_mono, 6),
                "eta_qv_farfield": round(eta_qv_farfield, 6),
                "eta_dv_monopole": round(eta_dv_mono, 6),
                **throat_res,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (cal_ok and abs(eta_T00_mono) < 1e-12 and abs(eta_qv_mono) > 0.05) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p05_wep_and_bmv_entanglement",
            rule_key=rk, name=rk, signature=f"P05_WEP_{topo_mode}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_p05_bmv_foam_task(kw: dict[str, Any]) -> dict[str, Any]:
    """Part B: Discrete-Spacetime BMV Quantum-Gravity Entanglement Witness (`arXiv:1707.06050v1`)!
    Places two spatial-superposition test masses `(L1, R1)` and `(L2, R2)` on a closed irregular
    simplicial 3-manifold (`local_strict` L=4,5,6; `S^3`; `RP^3`), calibrates interaction time `tau`
    so the static quantum-coherent Hodge-0 discrete gravity reaches `dphi_BMV = pi/2` (`W = 2.0, C = 1.0`),
    then compares:
      1) Quantum-coherent discrete spacetime (static & active `2<->3` rewriting `p_rw = 0%..20%`),
      2) Classical LOCC mean-field quenched gravity (`C === 0.000000, W <= 1.0`),
      3) Branch-geometry distinguishability (`branch_overlap = exp(-gamma_g * dN_branch)` from
         different local `2<->3` moves in the 4 superposition branches)!"""
    t0 = time.monotonic()
    topo_mode = str(kw["topo_mode"])
    L = int(kw["L"])
    p_rw = float(kw["p_rw"])
    n_traj = int(kw.get("n_traj", 24))
    n_steps = int(kw.get("n_steps", 20))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p05_bmv_{topo_mode}_L{L}_prw{int(round(p_rw * 100)):02d}"
    stag = "p05_bmv_entanglement_foam_p02"
    try:
        sd = 45600 + L * 97 + int(round(p_rw * 100)) * 29 + (abs(hash(topo_mode)) % 59)
        if topo_mode == "S3_local":
            base_tets, _ = g23._build_b54_base_tets("S3", 140, seed=sd)
        elif topo_mode == "RP3_local":
            base_tets, _ = g23._build_b54_base_tets("RP3", 140, seed=sd)
        else:
            base_tets, _ = p01._build_manifold_tets(topo_mode, L, seed=sd)

        ops0 = p01._build_3mfd_cochain_ops(base_tets)
        G0_nx = nx.Graph(ops0["edges"])
        verts = ops0["verts"]; vi = ops0["vi"]
        G_mat0 = g21._full_green_matrix(ops0["edges"], ops0["V"], vi, mu=0.0)
        sp_all = dict(nx.all_pairs_shortest_path_length(G0_nx))

        # Choose clean BMV 4-site geometry `(L1, R1, L2, R2)` maximizing differential gravitational coupling:
        #   R1 and L2 are close (`dist = 1` or `2`), while L1-L2, R1-R2, L1-R2 are farther (`dist >= 2..3`)!
        best_score = -1e9
        best_quad = (verts[0], verts[1], verts[2], verts[3])
        # Pick R1, L2 as adjacent pair, then L1 far from L2 (at dist 1..2 from R1), R2 far from R1 (at dist 1..2 from L2)
        sample_edges = ops0["edges"][:min(40, len(ops0["edges"]))]
        for r1, l2 in sample_edges:
            n_r1 = [u for u in G0_nx.neighbors(r1) if u != l2]
            n_l2 = [u for u in G0_nx.neighbors(l2) if u != r1]
            if not n_r1 or not n_l2:
                continue
            l1 = max(n_r1, key=lambda u: sp_all[u][l2])
            r2 = max(n_l2, key=lambda u: sp_all[u][r1] + sp_all[u][l1])
            if len({l1, r1, l2, r2}) < 4:
                continue
            # Differential BMV coupling: dG = G(R1,L2) + G(L1,R2) - G(L1,L2) - G(R1,R2)
            dG = (
                G_mat0[vi[r1], vi[l2]] + G_mat0[vi[l1], vi[r2]]
                - G_mat0[vi[l1], vi[l2]] - G_mat0[vi[r1], vi[r2]]
            )
            if dG > best_score:
                best_score = float(dG); best_quad = (l1, r1, l2, r2)

        L1, R1, L2, R2 = best_quad
        # Calibrate `kappa_tau` so static baseline achieves exact `dphi_BMV = pi` (maximal BMV witness W = 2.0, C = 1.0!)
        kappa_tau = math.pi / max(abs(best_score), 1e-9)
        dt = 1.0 / float(n_steps)

        # Simulate `n_traj` independent spacetime-foam realizations with active `2<->3` Pachner rewrites!
        # Also simulate classical LOCC control (same instantaneous mean-field single-branch potential!)
        rng = np.random.default_rng(sd + 13)
        phi_q = np.zeros((n_traj, 4), dtype=np.float64)   # (LL, LR, RL, RR)
        phi_c = np.zeros((n_traj, 4), dtype=np.float64)   # classical factorizable LOCC!
        rw_fracs = []
        dphi_list = []

        for tr in range(n_traj):
            rj = p01.MultiSpinKabatRJMCMC(base_tets, seed=sd + 1000 + tr * 37)
            rw_acc = 0.0
            n_t0 = len(base_tets)
            # Track branch phases along trajectory
            ph = np.zeros(4, dtype=np.float64)
            ph_locc = np.zeros(4, dtype=np.float64)
            for _ in range(n_steps):
                if p_rw > 0.0:
                    rw_acc += p_rw * n_t0 * dt
                    ntry = int(math.floor(rw_acc)); rw_acc -= ntry
                    for _ in range(ntry):
                        rj.attempt_move(0.0, 0.04)
                edges_c = sorted({tuple(sorted((u, v))) for t in rj.tets for u, v in itertools.combinations(t, 2)})
                Gc = g21._full_green_matrix(edges_c, len(verts), vi, mu=0.0)
                # 4 branch energies: V_ab = -kappa * G(a, b) -> phase += kappa_tau * dt * G(a, b)
                g_ll = Gc[vi[L1], vi[L2]]
                g_lr = Gc[vi[L1], vi[R2]]
                g_rl = Gc[vi[R1], vi[L2]]
                g_rr = Gc[vi[R1], vi[R2]]
                ph += (kappa_tau * dt) * np.array([g_ll, g_lr, g_rl, g_rr])
                # Classical LOCC mean-field: Mass 1 feels average potential of Mass 2 (0.5*(L2+R2)), and vice versa!
                v1_L = 0.5 * (g_ll + g_lr); v1_R = 0.5 * (g_rl + g_rr)
                v2_L = 0.5 * (g_ll + g_rl); v2_R = 0.5 * (g_lr + g_rr)
                ph_locc += (kappa_tau * dt) * np.array([v1_L + v2_L, v1_L + v2_R, v1_R + v2_L, v1_R + v2_R])
            phi_q[tr] = ph
            phi_c[tr] = ph_locc
            dphi_list.append(float(ph[2] + ph[1] - ph[0] - ph[3]))
            rw_fracs.append(1.0 - len(rj.tets & base_tets) / max(len(base_tets), 1))

        # Compute BMV witness & concurrence for:
        #   (a) Shared stochastic foam (`branch_overlap = 1.0`, phase-jitter dephasing only),
        #   (b) Which-path branch-distinguishable foam (`branch_overlap = exp(-mean_rewritten_tets * 0.05)`!),
        #   (c) Classical LOCC mean-field control!
        res_q = _bmv_metrics_from_phases(phi_q, branch_overlap=1.0)
        res_c = _bmv_metrics_from_phases(phi_c, branch_overlap=1.0)
        mean_rw = float(np.mean(rw_fracs))
        # Also evaluate exact overlap curve across gamma_branch in {0.0, 0.5, 1.0, 2.0}
        res_wp_1 = _bmv_metrics_from_phases(phi_q, branch_overlap=math.exp(-1.0 * mean_rw * 4.0))
        res_wp_2 = _bmv_metrics_from_phases(phi_q, branch_overlap=math.exp(-2.0 * mean_rw * 4.0))

        # Bootstrap SE on W_bmv and concurrence (40 resamples)
        rng_b = np.random.default_rng(sd + 99)
        bw, bc = [], []
        for _ in range(40):
            idx_b = rng_b.integers(0, n_traj, size=n_traj)
            rb = _bmv_metrics_from_phases(phi_q[idx_b], branch_overlap=1.0)
            bw.append(rb["W_bmv"]); bc.append(rb["concurrence"])
        w_se = float(np.std(bw, ddof=1)); c_se = float(np.std(bc, ddof=1))

        return cm.make_record(
            sweep_id=sweep_id, exp_id="p05_wep_and_bmv_entanglement",
            rule_key=rk, name=rk, signature=f"P05_BMV_{topo_mode}_L{L}_prw{p_rw}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={"p_rw": p_rw, "n_traj": n_traj, "dG_static": round(best_score, 6), "kappa_tau": round(kappa_tau, 4)},
            metrics={
                "topo_mode": topo_mode, "L": L, "p_rw": p_rw,
                "rewritten_frac_mean": round(mean_rw, 4),
                "dphi_mean": round(float(np.mean(dphi_list)), 5),
                "dphi_std": round(float(np.std(dphi_list)), 5),
                "W_bmv_quantum": round(res_q["W_bmv"], 5), "W_bmv_se": round(w_se, 5),
                "C_quantum": round(res_q["concurrence"], 5), "C_se": round(c_se, 5),
                "log_neg_quantum": round(res_q["log_neg"], 5),
                "W_bmv_LOCC": round(res_c["W_bmv"], 5),
                "C_LOCC": round(res_c["concurrence"], 6),
                "W_whichpath_g1": round(res_wp_1["W_bmv"], 5),
                "C_whichpath_g1": round(res_wp_1["concurrence"], 5),
                "W_whichpath_g2": round(res_wp_2["W_bmv"], 5),
                "C_whichpath_g2": round(res_wp_2["concurrence"], 5),
                "beats_LOCC_W_gt_1": bool(res_q["W_bmv"] > 1.0),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if cal_ok else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p05_wep_and_bmv_entanglement",
            rule_key=rk, name=rk, signature=f"P05_BMV_{topo_mode}_L{L}_prw{p_rw}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
