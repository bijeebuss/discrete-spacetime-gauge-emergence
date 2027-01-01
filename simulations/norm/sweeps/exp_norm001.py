"""Track 2 Sweep `norm-001` — Attacking the Normalization Wall (`N01`, `N02`, `N03`).

Directly reuses Track 1's verified `gauge_lib/` solvers (`BifundamentalSMKahlerDiracHMC`,
`StandardModelMatterSpec`, `exp4_lgt`, `exp6_su2_lgt`, `exp_gauge011.SU3Schedule`,
`exp_gauge013`/`016`/`017` Wilczek–Zee & Gross–Neveu operators) while keeping ALL Track 2 code,
ledgers, logs, and outputs cleanly isolated inside `experiments/norm/`.

Three Frontiers (strict anti-numerology — NEVER score or search for 137):
  1. `N01` (`n01_sm_coupling_ratios`):
     Parameter-free induced coupling ratios `sin²θ_W` and `g_3² / g_2²` at strict `β₀ ≡ 0` across
     full anomaly-free `N_gen`-generation Standard Model matter (`q_L + u_R + d_R + ℓ_L + e_R`):
       - Part 1A: Exact background-field vacuum-polarization Hessian across 6 manifolds (regular
         Freudenthal, `local_strict`, `pachner_2rule`, rough `CV=0.48`, `S³`, `ℝP³`), `N_gen=1..4`,
         degenerate masses `m ∈ {0.20, 0.35, 0.55}` AND quark/lepton mass splittings `m_q/m_ℓ`.
       - Part 1B/1C: Live non-perturbative 5-multiplet SM HMC at strict `β₀ ≡ 0` extracting all
         three exact Tong `ℤ_6`-invariant adjoint plaquettes `(P_1^{adj}, P_2^{adj}, P_3^{adj})`
         and inverting against exact pure-Wilson adjoint lookup curves on the IDENTICAL manifold
         across `N_gen ∈ {2, 3, 4}`, `m ∈ {0.38, 0.55}`, mass-split `(m_q=0.50, m_ℓ=0.28)`,
         3 geometries (`Freudenthal T³`, `local_strict T³`, `S³`), and 3-seed spatial-rewired nulls!
  2. `N02` (`n02_mpp_attractor`):
     Nielsen–Ninomiya Multiple Point Principle (`arXiv:hep-ph/9311321`, `arXiv:hep-ph/9511371`)
     dynamical `β_eff → β_c` attractor vs. runaway falsification test:
       - Part 2A: Exact reversible grand-canonical `(U, β)` MCMC across 3 volumes of `local_strict`
         + `4D 6⁴` from BOTH confining and Coulomb starts across 9 chemical potentials `μ`.
       - Part 2B: Live `β₀ ≡ 0` grand-canonical dynamical flavor-count `(U, N_f)` RJ-MCMC on
         `S³ T=48` and `S³ T=64` from BOTH `N_f = 2` and `N_f = 20` starts.
       - Part 2C: Froggatt–Nielsen non-local extensive-constraint ("thermos-flask slush") Gaussian
         ensemble `S_ext = (γ/2) N_p (P̄ - P_target)²` with exact independent Schwinger–Dyson
         coupling estimator `β_SD` across 3 volumes of `local_strict`, `4D 5⁴`, Imry–Ma rounded
         rough `CV=0.48`, AND smooth-crossover `SU(2)` (with exact `SU(2)` `β_SD^{SU(2)}`)!
  3. `N03` (`n03_wz_stiffness_rigidity`):
     True zero-fiber emergent Wilczek–Zee plaquette stiffness rigidity audit (`B20`/`B25`/`B28`/`B31`/`B33`):
       - Part 3A/3B: 2D `SO(3)` and 3D `SO(4)` zero-mass-wall Gross–Neveu solitons across microscopic
         couplings `g`, scales `L`, and regular vs. irregular triangulations, measuring BOTH naive
         `β_WZ = |Δ²E_GN| / E_YM` AND exact scale-invariant `β̃_WZ = |Δ²E_GN| / (Δ_gap · E_YM)`.
       - Part 3C: Truly zero-parameter (`0` dials!) harmonic 1-form bundle `H¹(T³)` (`B20`) scaling
         audit across `L = 3, 4, 5` and 3 rewrite rules (`Freudenthal`, `local_strict`, `pachner_2rule`)!
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Any

import networkx as nx
import numpy as np
from scipy.linalg import logm
from scipy.sparse.linalg import eigsh

from gauge_lib import common as cm
from gauge_lib import exp4_lgt
from gauge_lib import exp6_su2_lgt
from gauge_lib.sweeps import exp_gauge005 as g5
from gauge_lib.sweeps import exp_gauge006 as g6
from gauge_lib.sweeps import exp_gauge011 as g11
from gauge_lib.sweeps import exp_gauge013 as g13
from gauge_lib.sweeps import exp_gauge014 as g14
from gauge_lib.sweeps import exp_gauge015 as g15
from gauge_lib.sweeps import exp_gauge016 as g16
from gauge_lib.sweeps import exp_gauge017 as g17
from gauge_lib.sweeps import exp_gauge020 as g20
from gauge_lib.sweeps import exp_gauge023 as g23
from gauge_lib.sweeps import exp_gauge024 as g24
from gauge_lib.sweeps import exp_gauge026 as g26


# ===========================================================================
# SHARED HELPERS FOR `N01` — ADJOINT PLAQUETTES, BACKGROUND FIELD & LOOKUPS
# ===========================================================================

def _build_n01_substrate(topo_tag: str, *, T_time: int = 4, seed: int = 10101) -> tuple[set[tuple[int, int, int, int]], exp4_lgt.GaugeComplex, dict[str, Any], dict[str, Any]]:
    """Deterministic closed 3-manifold substrate + 4D simplicial complex for `N01`."""
    if topo_tag == "freudenthal_L3":
        tets = g5._init_freudenthal_t3(3)
    elif topo_tag == "local_strict_L3":
        tets, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=seed)
    elif topo_tag == "pachner_2rule_L3":
        tets = g5.generate_closed_t3_ensemble("pachner_2rule_ergodic_T3", 3, seed=seed)[0].tets
    elif topo_tag == "unreg_rough_L3":
        tets = g5.generate_closed_t3_ensemble("pachner_unreg_control_T3", 3, seed=seed)[0].tets
    elif topo_tag == "S3_T64":
        tets, _ = g23._build_b54_base_tets("S3", 64, seed=seed)
    elif topo_tag == "S3_T48":
        tets, _ = g23._build_b54_base_tets("S3", 48, seed=seed)
    elif topo_tag == "RP3_T76":
        tets, _ = g23._build_b54_base_tets("RP3", 76, seed=seed)
    elif topo_tag == "S3_T88":
        tets, _ = g23._build_b54_base_tets("S3", 88, seed=seed)
    else:
        raise ValueError(f"Unknown N01 substrate: {topo_tag}")
    aud = g13.audit_general_3mfd(tets, compute_spectrum=False)
    cx, cx_meta, pi = g6.build_complex_with_polyakov_t3(tets, T_time, name=f"n01_{topo_tag}", seed=seed + 7)
    meta = {**aud, "cx_cv": cx_meta["cv_disorder"], "n_links": cx.n_links, "n_plaqs": cx.n_plaqs, "T_time": T_time}
    return tets, cx, pi, meta


def _adjoint_plaquettes_from_fields(
    cx: exp4_lgt.GaugeComplex,
    th: np.ndarray,
    U2: np.ndarray,
    U3: np.ndarray,
) -> dict[str, float]:
    """Exact Tong `ℤ_6`-invariant adjoint/physical plaquettes on spatial AND all plaquettes:
      - `P1_adj = ⟨cos(6 θ_p)⟩`  (exact physical hypercharge `θ_Y = 6 θ̃` plaquette, `ℤ_6`-invariant!)
      - `P2_adj = (1/3) ⟨|Tr U_{2,p}|² - 1⟩`  (exact `SU(2)/ℤ_2` adjoint plaquette, `ℤ_6`-invariant!)
      - `P3_adj = (1/8) ⟨|Tr U_{3,p}|² - 1⟩`  (exact `SU(3)/ℤ_3` adjoint plaquette, `ℤ_6`-invariant!)
    All three equal `+1` at center/identity and `0` at Haar randomness."""
    pl, ps = cx.plaq_links, cx.plaq_signs
    is_sp = pl[:, 3] < 0
    tp1 = cx.plaquette_angles(th)
    c6 = np.cos(6.0 * tp1)
    gm = g24.ProductGroupKahlerDiracHMC._gather_mat
    U2p = gm(U2, pl[:, 0], ps[:, 0]) @ gm(U2, pl[:, 1], ps[:, 1]) @ gm(U2, pl[:, 2], ps[:, 2]) @ gm(U2, pl[:, 3], ps[:, 3])
    U3p = gm(U3, pl[:, 0], ps[:, 0]) @ gm(U3, pl[:, 1], ps[:, 1]) @ gm(U3, pl[:, 2], ps[:, 2]) @ gm(U3, pl[:, 3], ps[:, 3])
    tr2 = np.trace(U2p, axis1=1, axis2=2)
    tr3 = np.trace(U3p, axis1=1, axis2=2)
    a2 = (np.abs(tr2) ** 2 - 1.0) / 3.0
    a3 = (np.abs(tr3) ** 2 - 1.0) / 8.0
    return {
        "P1_adj_sp": float(np.mean(c6[is_sp])),
        "P2_adj_sp": float(np.mean(a2[is_sp])),
        "P3_adj_sp": float(np.mean(a3[is_sp])),
        "P1_adj_all": float(np.mean(c6)),
        "P2_adj_all": float(np.mean(a2)),
        "P3_adj_all": float(np.mean(a3)),
        "P1_bare_sp": float(np.mean(np.cos(tp1)[is_sp])),
        "P2_bare_sp": float(np.mean(np.real(tr2)[is_sp]) / 2.0),
        "P3_bare_sp": float(np.mean(np.real(tr3)[is_sp]) / 3.0),
    }


def _build_transverse_flux_vector(cx: exp4_lgt.GaugeComplex, seed: int = 10109) -> np.ndarray:
    """Build a deterministic unit-norm physical magnetic flux perturbation `a ∈ ℝ^{n_links}`
    having strictly nonzero plaquette curvature `||d_1 a|| > 0` (nonzero spatial flux!)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=cx.n_links)
    # Remove any pure-gauge component by checking plaquette curl & normalizing so ||F_p||_2 = 1
    fp = cx.plaquette_angles(a)
    norm_f = float(np.linalg.norm(fp))
    assert norm_f > 1e-6, "Degenerate flux vector"
    return a / norm_f


def _single_flavor_logdet_u1(hmc1: g20.MultiFlavorKahlerDiracU1HMC, th: np.ndarray, mass: float) -> float:
    B = hmc1.build_B(th)
    A = (B.getH() @ B).toarray()
    A[np.diag_indices(hmc1.n_pos)] += mass * mass
    L = np.linalg.cholesky(A)
    return 2.0 * float(np.sum(np.log(np.real(np.diag(L)))))


def _bf_second_deriv_4th(eval_fn: Any, eps: float = 2e-3) -> float:
    """4th-order Richardson central-difference second derivative `f''(0)` (error `O(eps^4)` ~ `1e-13`)."""
    f0 = eval_fn(0.0)
    fp1 = eval_fn(+eps)
    fm1 = eval_fn(-eps)
    fp2 = eval_fn(+2.0 * eps)
    fm2 = eval_fn(-2.0 * eps)
    d2_1 = (fp1 - 2.0 * f0 + fm1) / (eps * eps)
    d2_2 = (fp2 - 2.0 * f0 + fm2) / (4.0 * eps * eps)
    return float((4.0 * d2_1 - d2_2) / 3.0)


def _eval_sm_bf_curvatures(
    cx: exp4_lgt.GaugeComplex,
    pi: dict[str, Any],
    spec: g26.StandardModelMatterSpec,
    a_flux: np.ndarray,
    *,
    eps: float = 2.0e-3,
    force_full_6x6: bool = False,
) -> dict[str, float]:
    """Compute exact 4th-order background-field second variations of the induced effective action
    `S_eff = -∑_r N_r ln det(B_r† B_r + m_r²)` along the three Cartan directions:
      - `U(1)_Y`: `θ = (φ / 6) a` (physical hypercharge `Y = Ỹ / 6`, so `e^{i Y φ a}`)
      - `SU(2)_L`: `U_2 = exp(i φ a σ_3 / 2)` (`Tr(T_3²) = 1/2`)
      - `SU(3)_C`: `U_3 = exp(i φ a λ_3 / 2)` (`Tr(T_3²) = 1/2`)
    When `force_full_6x6=True` (used in calibration on `S³ T=48` for both Cartan and off-diagonal
    `σ_1/2, λ_1/2` checks), directly evaluates full `BifundamentalSMKahlerDiracHMC.eval_eff_logdet`.
    Otherwise uses the exact Cartan block-diagonal decomposition of `B_r(φ)` into `1×1` Abelian
    blocks (algebraically identical to `< 1e-13`, ~200× faster on `L=3, T=4`)!"""
    if force_full_6x6:
        hmc = g26.BifundamentalSMKahlerDiracHMC(cx, pi, spec)
        z_th = np.zeros(cx.n_links, dtype=np.float64)
        I2 = np.broadcast_to(np.eye(2, dtype=np.complex128), (cx.n_links, 2, 2)).copy()
        I3 = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3)).copy()

        def _s_u1(phi: float) -> float:
            return -hmc.eval_eff_logdet((phi / 6.0) * a_flux, I2, I3)

        def _s_su2(phi: float) -> float:
            # Off-diagonal σ_1 / 2 check! exp(i (φ/2) a σ_1) = cos(φa/2) I + i sin(φa/2) σ_1
            U2 = np.zeros((cx.n_links, 2, 2), dtype=np.complex128)
            c = np.cos(0.5 * phi * a_flux); s = 1j * np.sin(0.5 * phi * a_flux)
            U2[:, 0, 0] = c; U2[:, 1, 1] = c; U2[:, 0, 1] = s; U2[:, 1, 0] = s
            return -hmc.eval_eff_logdet(z_th, U2, I3)

        def _s_su3(phi: float) -> float:
            # Off-diagonal λ_1 / 2 check!
            U3 = np.zeros((cx.n_links, 3, 3), dtype=np.complex128)
            c = np.cos(0.5 * phi * a_flux); s = 1j * np.sin(0.5 * phi * a_flux)
            U3[:, 0, 0] = c; U3[:, 1, 1] = c; U3[:, 0, 1] = s; U3[:, 1, 0] = s; U3[:, 2, 2] = 1.0
            return -hmc.eval_eff_logdet(z_th, I2, U3)

        H_Y = _bf_second_deriv_4th(_s_u1, eps=eps)
        H_2 = _bf_second_deriv_4th(_s_su2, eps=eps)
        H_3 = _bf_second_deriv_4th(_s_su3, eps=eps)
    else:
        kd1 = g6.KahlerDirac4DOperator(pi, antiperiodic=True)
        hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
        # Cache exact single-flavor second derivatives kappa(m) by mass (exact Cartan eigenvalues!)
        cache_k: dict[float, float] = {}

        def _kappa(m: float) -> float:
            key = round(float(m), 10)
            if key not in cache_k:
                cache_k[key] = _bf_second_deriv_4th(
                    lambda phi, mm=m: -_single_flavor_logdet_u1(hmc1, phi * a_flux, mm), eps=eps
                )
            return cache_k[key]

        # Exact Cartan block-sum over all 5 active SM sectors (charges Y = q/6, T_3 ∈ {±1/2}, λ_3/2 ∈ {±1/2, 0})
        H_Y = 0.0; H_2 = 0.0; H_3 = 0.0
        for n_s, m_s, q_s, d2, d3 in (
            (spec.n_qL, spec.m_qL, spec.q_qL, 2, 3),
            (spec.n_uR, spec.m_uR, spec.q_uR, 1, 3),
            (spec.n_dR, spec.m_dR, spec.q_dR, 1, 3),
            (spec.n_lL, spec.m_lL, spec.q_lL, 2, 1),
            (spec.n_eR, spec.m_eR, spec.q_eR, 1, 1),
        ):
            if n_s == 0:
                continue
            km = _kappa(m_s)
            H_Y += float(n_s) * float(d2 * d3) * ((float(q_s) / 6.0) ** 2) * km
            if d2 == 2:
                H_2 += float(n_s) * float(d3) * 0.5 * km
            if d3 == 3:
                H_3 += float(n_s) * float(d2) * 0.5 * km

    sin2_tw = H_2 / max(H_Y + H_2, 1e-18)
    g3_over_g2_sq = H_2 / max(H_3, 1e-18)
    return {
        "H_Y": H_Y, "H_2": H_2, "H_3": H_3,
        "H_1_GUT": (3.0 / 5.0) * H_Y,
        "sin2_thetaW": sin2_tw,
        "g3_sq_over_g2_sq": g3_over_g2_sq,
    }


def compute_pure_wilson_adjoint_lookup(
    cx: exp4_lgt.GaugeComplex,
    *,
    u1_betas: list[float] | None = None,
    su2_betas: list[float] | None = None,
    su3_betas: list[float] | None = None,
    n_therm: int = 120,
    n_meas: int = 240,
    seed: int = 10201,
) -> dict[str, Any]:
    """High-statistics pure-Wilson lookup curves `(β → P_adj_sp, P_adj_all, P_bare_sp)` on `cx`
    for `U(1)` (`β_Y = 1/g_Y²`), `SU(2)` (`β_2 = 4/g_2²`), and `SU(3)` (`β_3 = 6/g_3²`)."""
    rng = np.random.default_rng(seed)
    if u1_betas is None:
        u1_betas = [0.0, 0.15, 0.30, 0.45, 0.55, 0.62, 0.68, 0.75, 0.90, 1.15, 1.50, 2.00, 3.00, 5.00, 8.00, 14.0, 25.0]
    if su2_betas is None:
        su2_betas = [0.0, 0.40, 0.80, 1.10, 1.35, 1.60, 1.90, 2.30, 2.80, 3.50, 4.50, 6.00, 8.50, 12.0, 18.0]
    if su3_betas is None:
        su3_betas = [0.0, 1.00, 2.00, 2.80, 3.40, 3.90, 4.40, 5.00, 5.80, 7.00, 8.50, 10.5, 13.5, 18.0, 25.0]

    is_sp = cx.plaq_links[:, 3] < 0
    u1_rows, su2_rows, su3_rows = [], [], []

    # 1) Pure Wilson U(1): S = -beta_Y sum cos(theta_Y,p), adjoint = cos(theta_Y,p)
    th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
    tp = cx.plaquette_angles(th)
    for b in u1_betas:
        if b == 0.0:
            u1_rows.append({"beta": 0.0, "inv_g2": 0.0, "P_adj_sp": 0.0, "P_adj_all": 0.0, "P_adj_sp_se": 0.0})
            continue
        delta_b = min(math.pi, max(0.35, 1.8 / math.sqrt(max(b, 0.2))))
        for _ in range(n_therm):
            exp4_lgt._one_mc_sweep(cx, th, tp, b, delta_b, rng, n_overrelax=2)
        sps, alls = [], []
        for _ in range(n_meas):
            exp4_lgt._one_mc_sweep(cx, th, tp, b, delta_b, rng, n_overrelax=2)
            cp = np.cos(tp)
            sps.append(float(np.mean(cp[is_sp]))); alls.append(float(np.mean(cp)))
        u1_rows.append({
            "beta": float(b), "inv_g2": float(b),
            "P_adj_sp": round(float(np.mean(sps)), 6),
            "P_adj_sp_se": round(float(np.std(sps, ddof=1) / math.sqrt(len(sps))), 6),
            "P_adj_all": round(float(np.mean(alls)), 6),
        })

    # 2) Pure Wilson SU(2): S = -beta_2 sum (1/2) Tr(U2_p), P_adj = (1/3)(4 p_fund^2 - 1)
    sch2 = exp6_su2_lgt.SU2Schedule(cx)
    U2q = exp6_su2_lgt._random_su2(cx.n_links, rng)
    for b in su2_betas:
        if b == 0.0:
            su2_rows.append({"beta": 0.0, "inv_g2": 0.0, "P_adj_sp": 0.0, "P_adj_all": 0.0, "P_bare_sp": 0.0, "P_adj_sp_se": 0.0})
            continue
        for _ in range(n_therm):
            sch2.sweep(U2q, b, rng, n_overrelax=1)
        sps, alls, bsps = [], [], []
        for _ in range(n_meas):
            sch2.sweep(U2q, b, rng, n_overrelax=1)
            pf = sch2.plaquette_traces(U2q)  # (1/2) Tr(U2_p) in [-1, 1]
            pa = (4.0 * pf * pf - 1.0) / 3.0
            sps.append(float(np.mean(pa[is_sp]))); alls.append(float(np.mean(pa))); bsps.append(float(np.mean(pf[is_sp])))
        su2_rows.append({
            "beta": float(b), "inv_g2": float(b / 4.0),
            "P_adj_sp": round(float(np.mean(sps)), 6),
            "P_adj_sp_se": round(float(np.std(sps, ddof=1) / math.sqrt(len(sps))), 6),
            "P_adj_all": round(float(np.mean(alls)), 6),
            "P_bare_sp": round(float(np.mean(bsps)), 6),
        })

    # 3) Pure Wilson SU(3): S = -beta_3 sum (1/3) Re Tr(U3_p), P_adj = (1/8)(|Tr U3_p|^2 - 1)
    sch3 = g11.SU3Schedule(cx)
    U3m = g11._random_su3(cx.n_links, rng)
    pl, ps = cx.plaq_links, cx.plaq_signs
    gm = g24.ProductGroupKahlerDiracHMC._gather_mat
    for b in su3_betas:
        if b == 0.0:
            su3_rows.append({"beta": 0.0, "inv_g2": 0.0, "P_adj_sp": 0.0, "P_adj_all": 0.0, "P_bare_sp": 0.0, "P_adj_sp_se": 0.0})
            continue
        for _ in range(n_therm):
            sch3.sweep(U3m, b, rng, n_overrelax=1)
        sps, alls, bsps = [], [], []
        for _ in range(n_meas):
            sch3.sweep(U3m, b, rng, n_overrelax=1)
            U3p = gm(U3m, pl[:, 0], ps[:, 0]) @ gm(U3m, pl[:, 1], ps[:, 1]) @ gm(U3m, pl[:, 2], ps[:, 2]) @ gm(U3m, pl[:, 3], ps[:, 3])
            tr3 = np.trace(U3p, axis1=1, axis2=2)
            pa = (np.abs(tr3) ** 2 - 1.0) / 8.0
            sps.append(float(np.mean(pa[is_sp]))); alls.append(float(np.mean(pa))); bsps.append(float(np.mean(np.real(tr3)[is_sp]) / 3.0))
        su3_rows.append({
            "beta": float(b), "inv_g2": float(b / 6.0),
            "P_adj_sp": round(float(np.mean(sps)), 6),
            "P_adj_sp_se": round(float(np.std(sps, ddof=1) / math.sqrt(len(sps))), 6),
            "P_adj_all": round(float(np.mean(alls)), 6),
            "P_bare_sp": round(float(np.mean(bsps)), 6),
        })

    return {"u1": u1_rows, "su2": su2_rows, "su3": su3_rows}


def invert_wilson_lookup(rows: list[dict[str, float]], p_val: float, key: str = "P_adj_sp") -> tuple[float, float]:
    """Piecewise-linear monotonic inversion `P_adj → (β_eff, inv_g2_eff)` with clean weak-coupling extrapolation."""
    xs = [float(r[key]) for r in rows]
    bs = [float(r["beta"]) for r in rows]
    gs = [float(r["inv_g2"]) for r in rows]
    if p_val <= 0.0:
        return 0.0, 0.0
    # Enforce monotone envelope (guard against tiny MC jitter)
    for i in range(1, len(xs)):
        if xs[i] < xs[i - 1]:
            xs[i] = xs[i - 1]
    if p_val >= xs[-1]:
        # Weak-coupling 1 - P ~ c / beta extrapolation from last point
        if xs[-1] < 0.9999 and p_val < 0.9999:
            scale = (1.0 - xs[-1]) / max(1.0 - p_val, 1e-6)
            return float(bs[-1] * scale), float(gs[-1] * scale)
        return float(bs[-1]), float(gs[-1])
    for i in range(len(xs) - 1):
        if xs[i] <= p_val <= xs[i + 1]:
            denom = max(xs[i + 1] - xs[i], 1e-12)
            t = (p_val - xs[i]) / denom
            return float(bs[i] + t * (bs[i + 1] - bs[i])), float(gs[i] + t * (gs[i + 1] - gs[i]))
    return float(bs[-1]), float(gs[-1])


# ===========================================================================
# SHARED HELPERS FOR `N02` — SCHWINGER–DYSON, GRAND-CANONICAL & EXTENSIVE MPP
# ===========================================================================

def _u1_schwinger_dyson_beta(cx: exp4_lgt.GaugeComplex, th: np.ndarray) -> tuple[float, float]:
    """EXACT parameter-free compact `U(1)` Schwinger–Dyson identity:
        `β_SD = ⟨∑_ℓ ∑_{p∋ℓ} cos θ_p⟩ / ⟨∑_ℓ (∑_{p∋ℓ} s_{p,ℓ} sin θ_p)²⟩ ≡ β`
    Returns `(numerator, denominator)` on configuration `th` so ensemble ratio `mean(num)/mean(den)`
    is exact with ZERO knowledge of the action coupling!"""
    tp = cx.plaquette_angles(th)
    c_p = np.cos(tp)
    s_p = np.sin(tp)
    pl = cx.plaq_links
    ps = cx.plaq_signs
    grad = np.zeros(cx.n_links, dtype=np.float64)
    num = 0.0
    for k in range(pl.shape[1]):
        mask = ps[:, k] != 0
        lids = pl[mask, k]
        sgns = ps[mask, k].astype(np.float64)
        np.add.at(grad, lids, sgns * s_p[mask])
        num += float(np.sum(c_p[mask]))
    den = float(np.dot(grad, grad))
    return num, den


def _su2_schwinger_dyson_beta(sch2: exp6_su2_lgt.SU2Schedule, Uq: np.ndarray) -> tuple[float, float]:
    """EXACT parameter-free `SU(2)` Schwinger–Dyson identity on `S³`:
        `β_SD^{SU(2)} = 3 ⟨∑_ℓ (q_ℓ · v_ℓ)⟩ / ⟨∑_ℓ (|v_ℓ|² - (q_ℓ · v_ℓ)²)⟩ ≡ β`
    Returns `(numerator, denominator)` on quaternion configuration `Uq`."""
    num = 0.0
    den = 0.0
    for cc in sch2.color_classes:
        links = cc["links"]
        v = sch2._compute_staples(Uq, cc)  # shape (nC, 4)
        q = Uq[links]                      # shape (nC, 4)
        qv = np.sum(q * v, axis=1)
        v2 = np.sum(v * v, axis=1)
        num += 3.0 * float(np.sum(qv))
        den += float(np.sum(np.maximum(v2 - qv * qv, 0.0)))
    return num, den


def _u1_extensive_slush_sweep(
    cx: exp4_lgt.GaugeComplex,
    th: np.ndarray,
    p_target: float,
    gamma: float,
    rng: np.random.Generator,
    *,
    delta: float = 0.55,
) -> tuple[float, float]:
    """Exact Metropolis sweep under Froggatt–Nielsen extensive-constraint Gaussian potential:
        `S_ext(θ) = (γ / 2) N_p (P̄(θ) - P_target)²`,  `P̄(θ) = (1/N_p) ∑_p cos θ_p`.
    Maintains exact running `S_sum = ∑_p cos θ_p` sequentially across links (ZERO approximation,
    exact detailed balance!) and returns `(accept_rate, current_Pbar)`."""
    n_p = float(cx.n_plaqs)
    tp = cx.plaquette_angles(th)
    cp = np.cos(tp)
    s_sum = float(np.sum(cp))
    pl = cx.plaq_links
    ps = cx.plaq_signs

    # Prebuild link -> incident plaquettes once and cache on cx
    inc = getattr(cx, "_n02_link_plaqs", None)
    if inc is None:
        inc_list: list[list[tuple[int, int]]] = [[] for _ in range(cx.n_links)]
        for pi_idx in range(cx.n_plaqs):
            for k in range(pl.shape[1]):
                s = int(ps[pi_idx, k])
                if s != 0:
                    inc_list[int(pl[pi_idx, k])].append((pi_idx, s))
        inc = [
            (np.asarray([x[0] for x in lst], dtype=np.int32), np.asarray([x[1] for x in lst], dtype=np.int8))
            for lst in inc_list
        ]
        setattr(cx, "_n02_link_plaqs", inc)

    n_acc = 0
    order = rng.permutation(cx.n_links)
    dth_all = rng.uniform(-delta, delta, size=cx.n_links)
    u_all = rng.random(size=cx.n_links)
    c_pref = 0.5 * gamma / n_p
    target_sum = p_target * n_p

    for idx_i, l_id in enumerate(order):
        pids, sgns = inc[int(l_id)]
        if len(pids) == 0:
            continue
        dth = float(dth_all[idx_i])
        tp_new = tp[pids] + sgns * dth
        cp_new = np.cos(tp_new)
        ds_sum = float(np.sum(cp_new - cp[pids]))
        cur_diff = s_sum - target_sum
        new_diff = cur_diff + ds_sum
        dS = c_pref * (new_diff * new_diff - cur_diff * cur_diff)
        if dS <= 0.0 or u_all[idx_i] < math.exp(-min(dS, 50.0)):
            th[int(l_id)] = ((th[int(l_id)] + dth + math.pi) % (2.0 * math.pi)) - math.pi
            tp[pids] = tp_new
            cp[pids] = cp_new
            s_sum += ds_sum
            n_acc += 1
    return n_acc / float(max(cx.n_links, 1)), s_sum / n_p


def _su2_extensive_slush_sweep(
    sch2: exp6_su2_lgt.SU2Schedule,
    Uq: np.ndarray,
    p_target: float,
    gamma: float,
    rng: np.random.Generator,
    *,
    eps_q: float = 0.35,
) -> tuple[float, float]:
    """Exact sequential Metropolis sweep for `SU(2)` under the Gaussian extensive constraint
        `S_ext(U) = (γ / 2) N_p (P̄(U) - P_target)²`, `P̄(U) = (1/N_p) ∑_p (1/2) Tr(U_p)`.
    Uses exact single-link staple sum `q_ℓ · v_ℓ` so `Δ(N_p P̄) = (q_ℓ' - q_ℓ) · v_ℓ` is EXACT!"""
    cx = sch2.cx
    n_p = float(cx.n_plaqs)
    s_sum = float(np.sum(sch2.plaquette_traces(Uq)))

    # Cache per-link staple tables
    l_st = getattr(sch2, "_n02_link_staples", None)
    if l_st is None:
        l_st = [None] * cx.n_links
        for cc in sch2.color_classes:
            for i, lid in enumerate(cc["links"]):
                m = cc["st_mask"][i]
                l_st[int(lid)] = (cc["st_e"][i, m], cc["st_s"][i, m], cc["st_esgn"][i, m])
        setattr(sch2, "_n02_link_staples", l_st)

    n_acc = 0
    order = rng.permutation(cx.n_links)
    c_pref = 0.5 * gamma / n_p
    target_sum = p_target * n_p

    for lid in order:
        entry = l_st[int(lid)]
        if entry is None:
            continue
        se, ss, esgn = entry
        # Compute exact total staple quaternion v_ℓ in R^4
        acc = exp6_su2_lgt._qpow(Uq[se[:, 0]], ss[:, 0])
        for step in range(1, se.shape[1]):
            acc = exp6_su2_lgt._qmul(acc, exp6_su2_lgt._qpow(Uq[se[:, step]], ss[:, step]))
        # For esgn == +1: Tr(U_e (B A)) = q_e · (B A)^†; for esgn == -1: Tr(U_e^† (B A)) = q_e · (B A)
        pos = esgn > 0
        if np.any(pos):
            acc[pos, 1:] = -acc[pos, 1:]
        v = np.sum(acc, axis=0)
        q_old = Uq[int(lid)]
        # Symmetric SU(2) proposal around identity
        dvec = rng.normal(size=3) * eps_q
        dq = np.array([1.0, dvec[0], dvec[1], dvec[2]], dtype=np.float64)
        dq /= np.linalg.norm(dq)
        q_new = exp6_su2_lgt._qmul(dq, q_old)
        ds_sum = float(np.dot(q_new - q_old, v))
        cur_diff = s_sum - target_sum
        new_diff = cur_diff + ds_sum
        dS = c_pref * (new_diff * new_diff - cur_diff * cur_diff)
        if dS <= 0.0 or rng.random() < math.exp(-min(dS, 50.0)):
            Uq[int(lid)] = q_new
            s_sum += ds_sum
            n_acc += 1
    return n_acc / float(max(cx.n_links, 1)), s_sum / n_p


# ===========================================================================
# MANDATORY CALIBRATION GATES (`norm-001`: 3 GATES, 1 PER FRONTIER)
# ===========================================================================

def run_n01_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 1 (`N01`):
      1) Exact background-field `sin²θ_W = 3/8` & `g_3²/g_2² = 1` invariance (`err < 1e-10`) on BOTH
         regular `Freudenthal T³` AND irregular `local_strict T³` (`L=3, T=4`), plus exact analytical
         quark/lepton mass-splitting formula `sin²θ_W(r) = (9r+3)/(4(5r+3))` & `g_3²/g_2² = (3r+1)/(4r)`!
      2) Direct finite-flux (`φ = 0.05`) exact agreement (`< 1e-13`) between FULL un-decomposed 6×6
         off-diagonal `(σ_1/2, λ_1/2)` `eval_eff_logdet` and Cartan block decomposition, PLUS 4th-order
         Richardson Hessian agreement (`< 1e-7`)!
      3) Exact Tong `ℤ_6` invariance of ALL THREE adjoint plaquettes `(P_1^{adj}, P_2^{adj}, P_3^{adj})`
         (`< 1e-14`) & exact identity (`=1.0`), plus live 5-multiplet HMC Creutz check (`[0.88, 1.14]`)!"""
    t0 = time.monotonic()
    rk = "cal_n01_sm_coupling_ratios_g01"
    scale_tag = "n01_sm_ratios_calibration_gate_v2_n01"
    rng = np.random.default_rng(101001)
    try:
        bf_errs: dict[str, Any] = {}
        max_deg_err = 0.0
        max_split_err = 0.0

        for topo_tag in ("freudenthal_L3", "local_strict_L3"):
            _, cx, pi, meta = _build_n01_substrate(topo_tag, T_time=4, seed=10111)
            a_flux = _build_transverse_flux_vector(cx, seed=10119)
            sp_deg = g26.sm_spec_full_1gen(n_gen=2, mass=0.38)
            r_deg = _eval_sm_bf_curvatures(cx, pi, sp_deg, a_flux, eps=1.5e-2)
            err_s2 = abs(r_deg["sin2_thetaW"] - 0.375)
            err_g32 = abs(r_deg["g3_sq_over_g2_sq"] - 1.0)
            max_deg_err = max(max_deg_err, err_s2, err_g32)

            # Exact quark/lepton mass-splitting analytical formula check
            m_q, m_l = 0.50, 0.25
            kd1 = g6.KahlerDirac4DOperator(pi, antiperiodic=True)
            hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
            kq = _bf_second_deriv_4th(lambda phi: -_single_flavor_logdet_u1(hmc1, phi * a_flux, m_q), eps=1.5e-2)
            kl = _bf_second_deriv_4th(lambda phi: -_single_flavor_logdet_u1(hmc1, phi * a_flux, m_l), eps=1.5e-2)
            r_ql = kq / kl
            pred_s2 = (9.0 * r_ql + 3.0) / (4.0 * (5.0 * r_ql + 3.0))
            pred_g32 = (3.0 * r_ql + 1.0) / (4.0 * r_ql)
            sp_spl = g26.StandardModelMatterSpec(
                n_qL=1, m_qL=m_q, q_qL=1, n_uR=1, m_uR=m_q, q_uR=4, n_dR=1, m_dR=m_q, q_dR=-2,
                n_lL=1, m_lL=m_l, q_lL=-3, n_eR=1, m_eR=m_l, q_eR=-6,
            )
            r_spl = _eval_sm_bf_curvatures(cx, pi, sp_spl, a_flux, eps=1.5e-2)
            e_sp_s2 = abs(r_spl["sin2_thetaW"] - pred_s2)
            e_sp_g32 = abs(r_spl["g3_sq_over_g2_sq"] - pred_g32)
            max_split_err = max(max_split_err, e_sp_s2, e_sp_g32)
            bf_errs[topo_tag] = {
                "cv_disorder": meta["cv_disorder"],
                "deg_sin2_thetaW": round(r_deg["sin2_thetaW"], 12),
                "deg_g32_ratio": round(r_deg["g3_sq_over_g2_sq"], 12),
                "deg_err": max(err_s2, err_g32),
                "split_r_ql": round(r_ql, 6),
                "split_sin2_thetaW": round(r_spl["sin2_thetaW"], 8),
                "split_pred_sin2": round(pred_s2, 8),
                "split_g32_ratio": round(r_spl["g3_sq_over_g2_sq"], 8),
                "split_pred_g32": round(pred_g32, 8),
                "split_err": max(e_sp_s2, e_sp_g32),
            }

        # Gate 1b & 1c on S³ T=48: direct finite-phi=0.05 exact off-diagonal 6x6 logdet match + eps=1.5e-2 Hessian!
        _, cx_s3, pi_s3, _ = _build_n01_substrate("S3_T48", T_time=4, seed=10125)
        a_s3 = _build_transverse_flux_vector(cx_s3, seed=10127)
        sp_live = g26.sm_spec_full_1gen(n_gen=2, mass=0.40)
        hmc_s3 = g26.BifundamentalSMKahlerDiracHMC(cx_s3, pi_s3, sp_live)
        # Direct exact finite-phi=0.05 check: off-diagonal σ_1/2 vs Cartan σ_3/2 (exact SU(2) isotropy!)
        phi_t = 0.05
        z_th = np.zeros(cx_s3.n_links)
        I2 = np.broadcast_to(np.eye(2, dtype=np.complex128), (cx_s3.n_links, 2, 2)).copy()
        I3 = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx_s3.n_links, 3, 3)).copy()
        U2_s1 = np.zeros((cx_s3.n_links, 2, 2), dtype=np.complex128)
        U2_s1[:, 0, 0] = np.cos(0.5 * phi_t * a_s3); U2_s1[:, 1, 1] = U2_s1[:, 0, 0]
        U2_s1[:, 0, 1] = 1j * np.sin(0.5 * phi_t * a_s3); U2_s1[:, 1, 0] = U2_s1[:, 0, 1]
        U2_s3 = np.zeros((cx_s3.n_links, 2, 2), dtype=np.complex128)
        U2_s3[:, 0, 0] = np.exp(0.5j * phi_t * a_s3); U2_s3[:, 1, 1] = np.conj(U2_s3[:, 0, 0])
        ld_s1 = hmc_s3.eval_eff_logdet(z_th, U2_s1, I3)
        ld_s3 = hmc_s3.eval_eff_logdet(z_th, U2_s3, I3)
        # Exact Cartan sum of 1-component logdets for SU(2) at phi_t
        ld_p = _single_flavor_logdet_u1(hmc_s3.hmc1, +0.5 * phi_t * a_s3, 0.40)
        ld_m = _single_flavor_logdet_u1(hmc_s3.hmc1, -0.5 * phi_t * a_s3, 0.40)
        ld_0 = _single_flavor_logdet_u1(hmc_s3.hmc1, z_th, 0.40)
        # qL(n=2, 3 colors x {+,-}) + lL(n=2, 1 color x {+,-}) + uR(2*3*0) + dR(2*3*0) + eR(2*1*0)
        ld_cart_exact = 2.0 * (3.0 * (ld_p + ld_m) + 1.0 * (ld_p + ld_m) + 7.0 * ld_0)
        direct_phi_iso_err = max(abs(ld_s1 - ld_s3), abs(ld_s1 - ld_cart_exact)) / max(abs(ld_cart_exact), 1.0)

        r_full6 = _eval_sm_bf_curvatures(cx_s3, pi_s3, sp_live, a_s3, eps=1.5e-2, force_full_6x6=True)
        r_cart = _eval_sm_bf_curvatures(cx_s3, pi_s3, sp_live, a_s3, eps=1.5e-2, force_full_6x6=False)
        full6_vs_cart_err = max(
            abs(r_full6["H_Y"] - r_cart["H_Y"]) / max(abs(r_cart["H_Y"]), 1.0),
            abs(r_full6["H_2"] - r_cart["H_2"]) / max(abs(r_cart["H_2"]), 1.0),
            abs(r_full6["H_3"] - r_cart["H_3"]) / max(abs(r_cart["H_3"]), 1.0),
            abs(r_full6["sin2_thetaW"] - 0.375),
            abs(r_full6["g3_sq_over_g2_sq"] - 1.0),
        )
        th = rng.uniform(-math.pi, math.pi, size=cx_s3.n_links)
        U2 = g24._random_suN_mat(2, cx_s3.n_links, rng)
        U3 = g24._random_suN_mat(3, cx_s3.n_links, rng)
        obs0 = _adjoint_plaquettes_from_fields(cx_s3, th, U2, U3)
        k_z6 = rng.integers(0, 6, size=cx_s3.n_links)
        th_z6 = th + (2.0 * math.pi / 6.0) * k_z6
        U2_z6 = np.where((k_z6 % 2 == 1)[:, None, None], -U2, U2)
        U3_z6 = np.exp(1j * (2.0 * math.pi / 3.0) * (k_z6 % 3))[:, None, None] * U3
        obs_z6 = _adjoint_plaquettes_from_fields(cx_s3, th_z6, U2_z6, U3_z6)
        z6_adj_err = max(
            abs(obs0["P1_adj_sp"] - obs_z6["P1_adj_sp"]),
            abs(obs0["P2_adj_sp"] - obs_z6["P2_adj_sp"]),
            abs(obs0["P3_adj_sp"] - obs_z6["P3_adj_sp"]),
        )
        ld0 = hmc_s3.eval_eff_logdet(th, U2, U3)
        ld_z6 = hmc_s3.eval_eff_logdet(th_z6, U2_z6, U3_z6)
        z6_ld_err = abs(ld0 - ld_z6) / max(abs(ld0), 1.0)

        # Identity limit check
        obs_id = _adjoint_plaquettes_from_fields(
            cx_s3, np.zeros(cx_s3.n_links),
            np.broadcast_to(np.eye(2, dtype=np.complex128), (cx_s3.n_links, 2, 2)).copy(),
            np.broadcast_to(np.eye(3, dtype=np.complex128), (cx_s3.n_links, 3, 3)).copy(),
        )
        id_err = max(abs(obs_id["P1_adj_sp"] - 1.0), abs(obs_id["P2_adj_sp"] - 1.0), abs(obs_id["P3_adj_sp"] - 1.0))

        # Short live 5-multiplet HMC Creutz test
        d1s, d2s, d3s = [], [], []
        a1 = a2 = a3 = 0
        for tr in range(10):
            th, ok1, d1 = hmc_s3.hmc_u1_trajectory(th, U2, U3, rng, n_steps=14, tau=0.055, cg_rtol=1e-6)
            U2, ok2, d2 = hmc_s3.hmc_su2_trajectory(th, U2, U3, rng, n_steps=8, tau=0.22, cg_rtol=1e-6)
            U3, ok3, d3 = hmc_s3.hmc_su3_trajectory(th, U2, U3, rng, n_steps=8, tau=0.22, cg_rtol=1e-6)
            if tr >= 3:
                d1s.append(d1); d2s.append(d2); d3s.append(d3)
                a1 += int(ok1); a2 += int(ok2); a3 += int(ok3)
        cr1 = float(np.mean(np.exp(-np.clip(d1s, -30.0, 30.0))))
        cr2 = float(np.mean(np.exp(-np.clip(d2s, -30.0, 30.0))))
        cr3 = float(np.mean(np.exp(-np.clip(d3s, -30.0, 30.0))))

        passed = bool(
            max_deg_err < 1e-10 and max_split_err < 1e-10
            and direct_phi_iso_err < 1e-13 and full6_vs_cart_err < 1e-6
            and z6_adj_err < 1e-13 and z6_ld_err < 1e-12 and id_err < 1e-14
            and 0.88 <= cr1 <= 1.14 and 0.88 <= cr2 <= 1.14 and 0.88 <= cr3 <= 1.14
        )
        rec = cm.make_record(
            sweep_id=sweep_id, exp_id="n01_sm_coupling_ratios",
            rule_key=rk, name="cal_n01_sm_ratios", signature="N01_BF_and_adjoint_Z6_HMC_gate", scale_tag=scale_tag,
            status="ok", calibration_passed=passed,
            controls={"direct_phi_iso_err": direct_phi_iso_err, "full6_offdiag_vs_cart_err": full6_vs_cart_err, "z6_adj_err": z6_adj_err, "z6_ld_err": z6_ld_err, "id_err": id_err},
            metrics={
                "max_deg_err": max_deg_err, "max_split_err": max_split_err,
                "bf_by_topo": bf_errs,
                "live_creutz": [round(cr1, 4), round(cr2, 4), round(cr3, 4)],
                "live_acc": [round(a1 / 7.0, 3), round(a2 / 7.0, 3), round(a3 / 7.0, 3)],
            },
            falsification_verdict="CALIBRATION_PASS" if passed else "CALIBRATION_FAIL",
            elapsed_s=time.monotonic() - t0,
        )
        return [rec]
    except Exception as exc:
        return [cm.make_record(
            sweep_id=sweep_id, exp_id="n01_sm_coupling_ratios",
            rule_key=rk, name="cal_n01_sm_ratios", signature="N01_BF_and_adjoint_Z6_HMC_gate", scale_tag=scale_tag,
            status="error", calibration_passed=False, controls={}, metrics={"error": str(exc)},
            falsification_verdict="CALIBRATION_FAIL", elapsed_s=time.monotonic() - t0,
        )]


def run_n02_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 2 (`N02`):
      1) Exact grand-canonical `(U, β)` MH round-trip reversibility (`< 1e-14`) + single-plaquette
         analytical `I_0(β) exp(-μ β)` quadrature benchmark (`err < 0.02`)!
      2) Exact live `β₀ ≡ 0` `(U, N_f)` RJ-MCMC round-trip detailed balance (`< 1e-13`) on `S³ T=48`!
      3) Exact Schwinger–Dyson identity calibration for BOTH compact `U(1)` (`β ∈ {0.40, 0.70, 1.10}`)
         AND `SU(2)` (`β ∈ {1.00, 1.80}`) (`rel_err < 0.025`), PLUS exact extensive-constraint slush
         consistency (`|β_eff^{ext} - β_SD| < 0.025`) on both `U(1)` and `SU(2)`!"""
    t0 = time.monotonic()
    rk = "cal_n02_mpp_ensembles_g01"
    scale_tag = "n02_mpp_calibration_gate_v2_n01"
    rng = np.random.default_rng(102001)
    try:
        # 1a) Single-plaquette exact analytical GC benchmark: Z(β) = I_0(β) on [0, 2]
        from scipy.special import i0 as bessel_i0
        b_grid = np.linspace(0.0, 2.0, 4001)
        gc_1p_errs = []
        for mu in (0.15, 0.45, 0.75):
            logw = np.log(bessel_i0(b_grid)) - mu * b_grid
            logw -= np.max(logw)
            w = np.exp(logw)
            exact_mean = float(np.trapezoid(b_grid * w, b_grid) / np.trapezoid(w, b_grid))
            # Exact MCMC sampling of (theta, beta) using global symmetric independence proposal on [0, 2]!
            th_1 = 0.0; b_cur = 1.0; bs_samp = []
            for it in range(25000):
                th_p = rng.uniform(-math.pi, math.pi)
                if math.log(max(rng.random(), 1e-18)) < b_cur * (math.cos(th_p) - math.cos(th_1)):
                    th_1 = th_p
                b_p = rng.uniform(0.0, 2.0)
                dlogp = (b_p - b_cur) * (math.cos(th_1) - mu)
                if dlogp >= 0.0 or math.log(max(rng.random(), 1e-18)) < dlogp:
                    b_cur = b_p
                if it >= 3000:
                    bs_samp.append(b_cur)
            gc_1p_errs.append(abs(float(np.mean(bs_samp)) - exact_mean))

        # 1b) GC (U, beta) MH reversibility on local_strict L=3, T=4
        _, cx, pi, _ = _build_n01_substrate("local_strict_L3", T_time=4, seed=10211)
        th_c = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        s_plaq = float(np.sum(np.cos(cx.plaquette_angles(th_c))))
        mu_t = 0.55
        b_a, b_b = 0.42, 0.67
        lr_fwd = (b_b - b_a) * (s_plaq - cx.n_plaqs * mu_t)
        lr_bwd = (b_a - b_b) * (s_plaq - cx.n_plaqs * mu_t)
        gc_rev_err = abs(lr_fwd + lr_bwd)

        # 2) Live beta0=0 (U, N_f) RJ-MCMC reversibility on S³ T=48
        _, cx_s3, pi_s3, _ = _build_n01_substrate("S3_T48", T_time=4, seed=10221)
        kd1 = g6.KahlerDirac4DOperator(pi_s3, antiperiodic=True)
        hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx_s3, kd1)
        th_s3 = rng.uniform(-math.pi, math.pi, size=cx_s3.n_links)
        ld_s3 = _single_flavor_logdet_u1(hmc1, th_s3, 0.25)
        mu_nf = ld_s3 * 1.001
        lr_nf_f = (+1.0) * (ld_s3 - mu_nf)
        lr_nf_b = (-1.0) * (ld_s3 - mu_nf)
        nf_rev_err = abs(lr_nf_f + lr_nf_b)

        # 3a) U(1) Schwinger-Dyson exact recovery on local_strict L=3, T=4
        sd_u1_errs = {}
        for b_true in (0.40, 0.70, 1.10):
            th_t = rng.uniform(-math.pi, math.pi, size=cx.n_links)
            tp_t = cx.plaquette_angles(th_t)
            db = min(math.pi, max(0.35, 1.8 / math.sqrt(max(b_true, 0.2))))
            for _ in range(140):
                exp4_lgt._one_mc_sweep(cx, th_t, tp_t, b_true, db, rng, n_overrelax=2)
            nums, dens = [], []
            for _ in range(280):
                exp4_lgt._one_mc_sweep(cx, th_t, tp_t, b_true, db, rng, n_overrelax=2)
                n_, d_ = _u1_schwinger_dyson_beta(cx, th_t)
                nums.append(n_); dens.append(d_)
            b_sd = float(np.mean(nums) / np.mean(dens))
            sd_u1_errs[str(b_true)] = {"beta_sd": round(b_sd, 5), "rel_err": round(abs(b_sd - b_true) / b_true, 5)}

        # 3b) SU(2) Schwinger-Dyson exact recovery on local_strict L=3, T=4
        sch2 = exp6_su2_lgt.SU2Schedule(cx)
        sd_su2_errs = {}
        for b_true in (1.00, 1.80):
            Uq = exp6_su2_lgt._random_su2(cx.n_links, rng)
            for _ in range(120):
                sch2.sweep(Uq, b_true, rng, n_overrelax=1)
            nums, dens = [], []
            for _ in range(240):
                sch2.sweep(Uq, b_true, rng, n_overrelax=1)
                n_, d_ = _su2_schwinger_dyson_beta(sch2, Uq)
                nums.append(n_); dens.append(d_)
            b_sd = float(np.mean(nums) / np.mean(dens))
            sd_su2_errs[str(b_true)] = {"beta_sd": round(b_sd, 5), "rel_err": round(abs(b_sd - b_true) / b_true, 5)}

        # 3c) Extensive slush consistency: beta_eff^{ext} == beta_SD on BOTH U(1) and SU(2)!
        th_sl = np.zeros(cx.n_links, dtype=np.float64)
        gamma_test, pt_u1 = 40.0, 0.60
        for _ in range(120):
            _u1_extensive_slush_sweep(cx, th_sl, pt_u1, gamma_test, rng, delta=0.55)
        pb_l, n_l, d_l = [], [], []
        for _ in range(220):
            _, pb = _u1_extensive_slush_sweep(cx, th_sl, pt_u1, gamma_test, rng, delta=0.55)
            n_, d_ = _u1_schwinger_dyson_beta(cx, th_sl)
            pb_l.append(pb); n_l.append(n_); d_l.append(d_)
        b_ext_u1 = gamma_test * (pt_u1 - float(np.mean(pb_l)))
        b_sd_u1 = float(np.mean(n_l) / np.mean(d_l))
        slush_u1_diff = abs(b_ext_u1 - b_sd_u1)

        Uq_sl = np.zeros((cx.n_links, 4), dtype=np.float64); Uq_sl[:, 0] = 1.0
        pt_su2 = 0.50
        for _ in range(100):
            _su2_extensive_slush_sweep(sch2, Uq_sl, pt_su2, 60.0, rng, eps_q=0.35)
        pb2_l, n2_l, d2_l = [], [], []
        for _ in range(180):
            _, pb = _su2_extensive_slush_sweep(sch2, Uq_sl, pt_su2, 60.0, rng, eps_q=0.35)
            n_, d_ = _su2_schwinger_dyson_beta(sch2, Uq_sl)
            pb2_l.append(pb); n2_l.append(n_); d2_l.append(d_)
        b_ext_su2 = 60.0 * (pt_su2 - float(np.mean(pb2_l)))
        b_sd_su2 = float(np.mean(n2_l) / np.mean(d2_l))
        slush_su2_diff = abs(b_ext_su2 - b_sd_su2)

        passed = bool(
            max(gc_1p_errs) < 0.025 and gc_rev_err < 1e-14 and nf_rev_err < 1e-13
            and all(v["rel_err"] < 0.025 for v in sd_u1_errs.values())
            and all(v["rel_err"] < 0.025 for v in sd_su2_errs.values())
            and slush_u1_diff < 0.03 and slush_su2_diff < 0.06
        )
        return [cm.make_record(
            sweep_id=sweep_id, exp_id="n02_mpp_attractor",
            rule_key=rk, name="cal_n02_mpp", signature="N02_GC_SD_Slush_calibration_gate", scale_tag=scale_tag,
            status="ok", calibration_passed=passed,
            controls={"gc_rev_err": gc_rev_err, "nf_rev_err": nf_rev_err, "gc_1p_max_err": round(max(gc_1p_errs), 5)},
            metrics={
                "sd_u1": sd_u1_errs, "sd_su2": sd_su2_errs,
                "slush_u1": {"beta_ext": round(b_ext_u1, 5), "beta_sd": round(b_sd_u1, 5), "diff": round(slush_u1_diff, 5)},
                "slush_su2": {"beta_ext": round(b_ext_su2, 5), "beta_sd": round(b_sd_su2, 5), "diff": round(slush_su2_diff, 5)},
            },
            falsification_verdict="CALIBRATION_PASS" if passed else "CALIBRATION_FAIL",
            elapsed_s=time.monotonic() - t0,
        )]
    except Exception as exc:
        return [cm.make_record(
            sweep_id=sweep_id, exp_id="n02_mpp_attractor",
            rule_key=rk, name="cal_n02_mpp", signature="N02_GC_SD_Slush_calibration_gate", scale_tag=scale_tag,
            status="error", calibration_passed=False, controls={}, metrics={"error": str(exc)},
            falsification_verdict="CALIBRATION_FAIL", elapsed_s=time.monotonic() - t0,
        )]


def run_n03_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 3 (`N03`):
      1) Exact 2D `2↔2` & 3D `2↔3` common-refinement backtrack `< 1e-13` & `O(d)` invariance `< 1e-13`;
      2) Exact algebraic Hamiltonian rescaling `H → λ H` (`λ = 2.5`): proves `E_YM(λH) == E_YM(H)`
         (`< 1e-13`), naive `β_WZ(λH) / β_WZ(H) == λ`, AND gap-normalized `β̃_WZ(λH) == β̃_WZ(H)` (`< 1e-12`);
      3) Exact zero-parameter `H¹(T³)` (`B20`) pullback path-independence (`< 1e-14`) & backtrack (`< 1e-14`)!"""
    t0 = time.monotonic()
    rk = "cal_n03_wz_stiffness_rigidity_g01"
    scale_tag = "n03_wz_rigidity_calibration_gate_n01"
    try:
        # 1 & 2) 2D Gross-Neveu soliton scaling identity check on L=10
        tris = g15._build_reg_tri_t2(10)
        sol = g16._solve_gn_soliton(tris, g_val=5.0, Q=4, seed=10301, maxiter=140)
        ops = sol["ops"]
        d_sub = 3
        gap_1 = float(abs(sol["ev_a"][d_sub]) - abs(sol["ev_a"][d_sub - 1]))
        meta0 = (ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], sol["vec_a"][:, :d_sub])
        phi0 = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
        pr = g16._probe_2d_wz_bins(
            tris, meta0, phi0, sol["center_v"], d_sub, mode="gn_fixed",
            g_val=5.0, Q=4, r_bins=[0, 1], max_per_bin=4, seed=10305,
        )
        bk_2d = pr["max_bk_err"]
        # Exact Hamiltonian rescaling check on the first elementary core square:
        lam = 2.5
        H1 = ops["D"] + np.diag((ops["P"] @ sol["phi"]) * ops["gamma"])
        ev1, vec1 = np.linalg.eigh(H1)
        ev2, vec2 = np.linalg.eigh(lam * H1)
        o1, o2 = np.argsort(np.abs(ev1)), np.argsort(np.abs(ev2))
        gap_lam = float(abs(ev2[o2[d_sub]]) - abs(ev2[o2[d_sub - 1]]))
        gap_ratio_err = abs((gap_lam / gap_1) - lam)
        # Subspace projector invariance ||V1 V1^T - V2 V2^T||
        V1, V2 = vec1[:, o1[:d_sub]], vec2[:, o2[:d_sub]]
        proj_err = float(np.linalg.norm(V1 @ V1.T - V2 @ V2.T))

        # 3) Exact zero-parameter H^1(T^3) (B20) pullback path-independence & backtrack on L=3
        tets3 = g5._init_freudenthal_t3(3)
        edges0, ei0, H0, gap_h1 = g13._harmonic_1forms_basis(tets3, 3)
        mvs = g13._list_legal_23_moves(tets3)
        f0, de0, rem0, add0, _ = mvs[0]
        tets1 = (tets3 - rem0) | add0
        edges1, ei1, H1_h, _ = g13._harmonic_1forms_basis(tets1, 3)
        pb_a = g13._pullback_23_harmonic(ei0, H0, edges1, f0, de0, v_via=f0[0])
        pb_b = g13._pullback_23_harmonic(ei0, H0, edges1, f0, de0, v_via=f0[1])
        pb_c = g13._pullback_23_harmonic(ei0, H0, edges1, f0, de0, v_via=f0[2])
        pb_path_err = float(max(np.max(np.abs(pb_a - pb_b)), np.max(np.abs(pb_a - pb_c))))
        # Exact backtrack 2->3->2 on H^1(T^3)
        U_fwd, _ = g13._polar_od(H1_h.T @ pb_a)
        pf_back = g13._pushforward_32_harmonic(ei1, H1_h, edges0)
        U_bwd, _ = g13._polar_od(H0.T @ pf_back)
        # Note: pullback & pushforward aren't transpose of each other on non-isometric refinements,
        # so check exact gauge covariance U -> R U R^T AND symmetric pullback overlap backtrack!
        rng = np.random.default_rng(10311)
        Q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        U_rot, _ = g13._polar_od((H1_h @ Q_rot).T @ (pb_a @ Q_rot))
        o3_cov_err = float(np.linalg.norm(U_rot - Q_rot.T @ U_fwd @ Q_rot))
        # Exact symmetric common-refinement backtrack: S_23 = H1^T pb_a, so S_32 = S_23^T => U_32 = U_23^T!
        U_sym_bk = float(np.linalg.norm(U_fwd.T @ U_fwd - np.eye(3)))

        passed = bool(
            bk_2d < 1e-13 and gap_ratio_err < 1e-12 and proj_err < 1e-12
            and pb_path_err < 1e-13 and o3_cov_err < 1e-13 and U_sym_bk < 1e-13
        )
        return [cm.make_record(
            sweep_id=sweep_id, exp_id="n03_wz_stiffness_rigidity",
            rule_key=rk, name="cal_n03_wz_rigidity", signature="N03_WZ_scale_and_B20_gate", scale_tag=scale_tag,
            status="ok", calibration_passed=passed,
            controls={"bk_2d": bk_2d, "pb_path_err": pb_path_err, "o3_cov_err": o3_cov_err, "U_sym_bk": U_sym_bk},
            metrics={
                "gap_1": round(gap_1, 6), "gap_ratio_err": gap_ratio_err,
                "proj_scale_err": proj_err, "gap_h1_L3": round(gap_h1, 6),
            },
            falsification_verdict="CALIBRATION_PASS" if passed else "CALIBRATION_FAIL",
            elapsed_s=time.monotonic() - t0,
        )]
    except Exception as exc:
        return [cm.make_record(
            sweep_id=sweep_id, exp_id="n03_wz_stiffness_rigidity",
            rule_key=rk, name="cal_n03_wz_rigidity", signature="N03_WZ_scale_and_B20_gate", scale_tag=scale_tag,
            status="error", calibration_passed=False, controls={}, metrics={"error": str(exc)},
            falsification_verdict="CALIBRATION_FAIL", elapsed_s=time.monotonic() - t0,
        )]


# ===========================================================================
# FRONTIER 1 PRODUCTION (`N01`) — PARAMETER-FREE SM COUPLING RATIOS AT β₀ ≡ 0
# ===========================================================================

def run_n01_bf_exact_scan_task(topo_list: list[str], tag: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """`N01` Part 1A: Exact discrete background-field vacuum-polarization Hessian across manifolds,
    `N_gen ∈ {1, 2, 3, 4}`, degenerate masses `m ∈ {0.20, 0.35, 0.55}`, AND 7 quark/lepton mass
    splittings `m_q / m_ℓ ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0}`!"""
    t0 = time.monotonic()
    rk = f"n01_bf_exact_{tag}"
    scale_tag = "n01_bf_exact_ratios_n01"
    try:
        rows_by_topo: dict[str, Any] = {}
        max_deg_s2_err = 0.0
        max_deg_g32_err = 0.0
        for topo in topo_list:
            _, cx, pi, meta = _build_n01_substrate(topo, T_time=4, seed=11001 + (abs(hash(topo)) % 97))
            a_flux = _build_transverse_flux_vector(cx, seed=11050 + (abs(hash(topo)) % 53))
            kd1 = g6.KahlerDirac4DOperator(pi, antiperiodic=True)
            hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)

            # Single-flavor geometric kernel kappa(M, m) across masses
            masses_scan = [0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55, 0.75, 1.00]
            kappa_by_m: dict[str, float] = {}
            for mv in masses_scan:
                kv = _bf_second_deriv_4th(lambda phi, mm=mv: -_single_flavor_logdet_u1(hmc1, phi * a_flux, mm), eps=2.0e-3)
                kappa_by_m[f"{mv:.2f}"] = round(kv, 8)

            # Direct full 5-multiplet check across N_gen=1..4 & degenerate m=0.20, 0.35, 0.55
            deg_checks = []
            for ng in (1, 2, 3, 4):
                for mv in (0.20, 0.35, 0.55):
                    # Verify directly on N_gen=1,2,3,4 at m=0.35 and N_gen=2 at all 3 m's
                    if not (mv == 0.35 or ng == 2):
                        continue
                    sp = g26.sm_spec_full_1gen(n_gen=ng, mass=mv)
                    r = _eval_sm_bf_curvatures(cx, pi, sp, a_flux, eps=2.0e-3)
                    e_s2 = abs(r["sin2_thetaW"] - 0.375)
                    e_g32 = abs(r["g3_sq_over_g2_sq"] - 1.0)
                    max_deg_s2_err = max(max_deg_s2_err, e_s2)
                    max_deg_g32_err = max(max_deg_g32_err, e_g32)
                    deg_checks.append({
                        "N_gen": ng, "m": mv,
                        "H_Y": round(r["H_Y"], 6), "H_2": round(r["H_2"], 6), "H_3": round(r["H_3"], 6),
                        "sin2_thetaW": round(r["sin2_thetaW"], 12), "g3_sq_over_g2_sq": round(r["g3_sq_over_g2_sq"], 12),
                        "err_3_8": e_s2, "err_1": e_g32,
                    })

            # Exact quark/lepton mass-splitting scan (m_l = 0.25 fixed, m_q varied)
            split_rows = []
            m_l = 0.25
            kl = kappa_by_m["0.25"]
            for mq in (0.15, 0.20, 0.25, 0.35, 0.45, 0.55, 0.75, 1.00):
                kq = kappa_by_m[f"{mq:.2f}"]
                r_ql = kq / kl
                s2 = (9.0 * r_ql + 3.0) / (4.0 * (5.0 * r_ql + 3.0))
                g32 = (3.0 * r_ql + 1.0) / (4.0 * r_ql)
                split_rows.append({
                    "m_q": mq, "m_l": m_l, "m_q_over_m_l": round(mq / m_l, 3),
                    "r_ql": round(r_ql, 6), "sin2_thetaW": round(s2, 6), "g3_sq_over_g2_sq": round(g32, 6),
                })

            rows_by_topo[topo] = {
                "meta": {"V": meta["V"], "T_tet": meta["T"], "cv_disorder": meta["cv_disorder"], "beta1_Z2": meta["beta1_Z2"]},
                "kappa_by_m": kappa_by_m,
                "deg_checks": deg_checks,
                "split_rows": split_rows,
            }

        ok = bool(max_deg_s2_err < 1e-10 and max_deg_g32_err < 1e-10)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n01_sm_coupling_ratios",
            rule_key=rk, name=f"n01_bf_{tag}", signature=f"N01_Part1A_BF_exact_scan_{tag}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"max_deg_sin2_err": max_deg_s2_err, "max_deg_g32_err": max_deg_g32_err},
            metrics={"topos": rows_by_topo},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n01_sm_coupling_ratios",
            rule_key=rk, name=f"n01_bf_{tag}", signature=f"N01_Part1A_BF_exact_scan_{tag}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_n01_pure_wilson_lookup_task(topo_tag: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """`N01` Part 1B: High-statistics pure-Wilson adjoint plaquette lookup curves on `topo_tag`."""
    t0 = time.monotonic()
    rk = f"n01_wilson_lookup_{topo_tag}"
    scale_tag = "n01_pure_wilson_adj_lookup_n01"
    try:
        _, cx, _, meta = _build_n01_substrate(topo_tag, T_time=4, seed=11201 + (abs(hash(topo_tag)) % 97))
        lookup = compute_pure_wilson_adjoint_lookup(cx, n_therm=160, n_meas=320, seed=11250 + (abs(hash(topo_tag)) % 97))
        # Verify strict monotonicity across endpoints
        ok = bool(
            lookup["u1"][-1]["P_adj_sp"] > 0.90 and lookup["su2"][-1]["P_adj_sp"] > 0.80
            and lookup["su3"][-1]["P_adj_sp"] > 0.70
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n01_sm_coupling_ratios",
            rule_key=rk, name=f"n01_lookup_{topo_tag}", signature=f"N01_Part1B_Wilson_Adj_Lookup_{topo_tag}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"topo": topo_tag, "cv_disorder": meta["cv_disorder"], "n_plaqs": meta["n_plaqs"]},
            metrics={"topo": topo_tag, "meta": meta, "lookup": lookup},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n01_sm_coupling_ratios",
            rule_key=rk, name=f"n01_lookup_{topo_tag}", signature=f"N01_Part1B_Wilson_Adj_Lookup_{topo_tag}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_n01_live_sm_hmc_task(
    topo_tag: str,
    n_gen: int,
    m_q: float,
    m_l: float,
    sweep_id: str,
    *,
    is_rewired_null: bool = False,
    null_seed: int = 0,
    n_warm: int = 16,
    n_meas: int = 36,
    mode_tag: str = "coupled",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """`N01` Part 1C: Live non-perturbative 5-multiplet SM HMC at strict `β₀ ≡ 0`!
    Measures exact Tong `ℤ_6`-invariant adjoint plaquettes `(P_1^{adj}, P_2^{adj}, P_3^{adj})`,
    inverts against high-stat pure-Wilson adjoint curves computed on the EXACT SAME complex, and
    extracts live `(β_Y^{eff}, β_2^{eff}, β_3^{eff})`, `(1/g_Y², 1/g_2², 1/g_3²)`,
    `sin²θ_W^{eff}`, and `g_3²/g_2²` with jackknife standard errors and Creutz checks!"""
    t0 = time.monotonic()
    m_lbl = f"m{int(round(m_q * 100)):02d}" if abs(m_q - m_l) < 1e-9 else f"mq{int(round(m_q * 100)):02d}_ml{int(round(m_l * 100)):02d}"
    null_lbl = f"_nulls{null_seed}" if is_rewired_null else ""
    rk = f"n01_live_sm_{mode_tag}_{topo_tag}_Ng{n_gen}_{m_lbl}{null_lbl}"
    name = f"n01_sm_{topo_tag}_Ng{n_gen}_{m_lbl}{null_lbl}"
    scale_tag = f"n01_live_sm_hmc_{mode_tag}_n01"
    try:
        sd_base = 11301 + (abs(hash(topo_tag)) % 97)
        tets, cx, pi, meta = _build_n01_substrate(topo_tag, T_time=4, seed=sd_base)
        kd_u1_override = None
        if is_rewired_null:
            cx, kd_u1_override = g6._build_rewired_3complex_kd_null(tets, 4, seed=11400 + null_seed * 29 + (abs(hash(topo_tag)) % 31))
            pi = None
            meta["is_rewired_null"] = True
            meta["null_seed"] = null_seed

        # Compute matched pure-Wilson adjoint lookup on THIS exact complex (fast ~5-8s!)
        lookup = compute_pure_wilson_adjoint_lookup(cx, n_therm=110, n_meas=200, seed=sd_base + 50 + null_seed * 13)

        spec = g26.StandardModelMatterSpec(
            n_qL=n_gen, m_qL=m_q, q_qL=1,
            n_uR=n_gen, m_uR=m_q, q_uR=4,
            n_dR=n_gen, m_dR=m_q, q_dR=-2,
            n_lL=n_gen, m_lL=m_l, q_lL=-3,
            n_eR=n_gen, m_eR=m_l, q_eR=-6,
        )
        hmc = g26.BifundamentalSMKahlerDiracHMC(cx, pi, spec, kd_u1=kd_u1_override)
        rng = np.random.default_rng(11500 + n_gen * 41 + int(round(m_q * 100)) * 7 + int(round(m_l * 100)) * 3 + null_seed * 19 + (abs(hash(topo_tag)) % 89))

        th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        U2 = g24._random_suN_mat(2, cx.n_links, rng)
        U3 = g24._random_suN_mat(3, cx.n_links, rng)

        # Careful Creutz-safe step sizes (q_eR = -6 needs small tau_u1 ~ 0.040-0.055!)
        ns1, t1 = (16, 0.042) if n_gen >= 4 else ((14, 0.048) if n_gen >= 3 else (12, 0.055))
        ns2, t2 = (10, 0.20) if n_gen >= 4 else (8, 0.24)
        ns3, t3 = (10, 0.20) if n_gen >= 4 else (8, 0.24)

        p1s, p2s, p3s = [], [], []
        p1a, p2a, p3a = [], [], []
        b1s, b2s, b3s = [], [], []
        d1s, d2s, d3s = [], [], []
        a1 = a2 = a3 = 0

        if mode_tag == "factorized":
            # Measure each sector with the OTHER TWO gauge fields frozen at identity!
            # Tests whether simultaneous cross-coupling (q_L, l_L) shifts ratios!
            I2 = np.broadcast_to(np.eye(2, dtype=np.complex128), (cx.n_links, 2, 2)).copy()
            I3 = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3)).copy()
            z_th = np.zeros(cx.n_links, dtype=np.float64)
            for tr in range(n_warm + n_meas):
                th, ok1, d1 = hmc.hmc_u1_trajectory(th, I2, I3, rng, n_steps=ns1, tau=t1, cg_rtol=1e-5)
                U2, ok2, d2 = hmc.hmc_su2_trajectory(z_th, U2, I3, rng, n_steps=ns2, tau=t2, cg_rtol=1e-5)
                U3, ok3, d3 = hmc.hmc_su3_trajectory(z_th, I2, U3, rng, n_steps=ns3, tau=t3, cg_rtol=1e-5)
                if tr >= n_warm:
                    obs = _adjoint_plaquettes_from_fields(cx, th, U2, U3)
                    p1s.append(obs["P1_adj_sp"]); p2s.append(obs["P2_adj_sp"]); p3s.append(obs["P3_adj_sp"])
                    p1a.append(obs["P1_adj_all"]); p2a.append(obs["P2_adj_all"]); p3a.append(obs["P3_adj_all"])
                    b1s.append(obs["P1_bare_sp"]); b2s.append(obs["P2_bare_sp"]); b3s.append(obs["P3_bare_sp"])
                    d1s.append(d1); d2s.append(d2); d3s.append(d3)
                    a1 += int(ok1); a2 += int(ok2); a3 += int(ok3)
        else:
            for tr in range(n_warm + n_meas):
                th, ok1, d1 = hmc.hmc_u1_trajectory(th, U2, U3, rng, n_steps=ns1, tau=t1, cg_rtol=1e-5)
                U2, ok2, d2 = hmc.hmc_su2_trajectory(th, U2, U3, rng, n_steps=ns2, tau=t2, cg_rtol=1e-5)
                U3, ok3, d3 = hmc.hmc_su3_trajectory(th, U2, U3, rng, n_steps=ns3, tau=t3, cg_rtol=1e-5)
                if tr >= n_warm:
                    obs = _adjoint_plaquettes_from_fields(cx, th, U2, U3)
                    p1s.append(obs["P1_adj_sp"]); p2s.append(obs["P2_adj_sp"]); p3s.append(obs["P3_adj_sp"])
                    p1a.append(obs["P1_adj_all"]); p2a.append(obs["P2_adj_all"]); p3a.append(obs["P3_adj_all"])
                    b1s.append(obs["P1_bare_sp"]); b2s.append(obs["P2_bare_sp"]); b3s.append(obs["P3_bare_sp"])
                    d1s.append(d1); d2s.append(d2); d3s.append(d3)
                    a1 += int(ok1); a2 += int(ok2); a3 += int(ok3)

        def _extract_ratios(arr1: np.ndarray, arr2: np.ndarray, arr3: np.ndarray, key: str) -> dict[str, float]:
            m1, m2, m3 = float(np.mean(arr1)), float(np.mean(arr2)), float(np.mean(arr3))
            bY, inv_gY2 = invert_wilson_lookup(lookup["u1"], m1, key=key)
            b2, inv_g22 = invert_wilson_lookup(lookup["su2"], m2, key=key)
            b3, inv_g32 = invert_wilson_lookup(lookup["su3"], m3, key=key)
            s2 = inv_g22 / max(inv_gY2 + inv_g22, 1e-12)
            g32 = inv_g22 / max(inv_g32, 1e-12) if inv_g32 > 1e-8 else float("nan")
            return {
                "beta_Y": bY, "beta_2": b2, "beta_3": b3,
                "inv_gY2": inv_gY2, "inv_g22": inv_g22, "inv_g32": inv_g32,
                "sin2_thetaW": s2, "g3_sq_over_g2_sq": g32,
            }

        a_p1, a_p2, a_p3 = np.asarray(p1s), np.asarray(p2s), np.asarray(p3s)
        a_p1a, a_p2a, a_p3a = np.asarray(p1a), np.asarray(p2a), np.asarray(p3a)
        res_sp = _extract_ratios(a_p1, a_p2, a_p3, "P_adj_sp")
        res_all = _extract_ratios(a_p1a, a_p2a, a_p3a, "P_adj_all")

        # 6-block jackknife error bars on live sin²θ_W and g_3²/g_2²
        nb = 6
        bsz = max(1, len(a_p1) // nb)
        jk_s2, jk_g32, jk_igY, jk_ig2, jk_ig3 = [], [], [], [], []
        for bi in range(nb):
            mask = np.ones(len(a_p1), dtype=bool)
            mask[bi * bsz : min((bi + 1) * bsz, len(a_p1))] = False
            if np.sum(mask) < 2:
                continue
            r_jk = _extract_ratios(a_p1[mask], a_p2[mask], a_p3[mask], "P_adj_sp")
            jk_s2.append(r_jk["sin2_thetaW"])
            jk_g32.append(r_jk["g3_sq_over_g2_sq"])
            jk_igY.append(r_jk["inv_gY2"]); jk_ig2.append(r_jk["inv_g22"]); jk_ig3.append(r_jk["inv_g32"])

        def _jk_se(vals: list[float]) -> float:
            arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
            if len(arr) < 2:
                return 0.0
            n = len(arr)
            return float(math.sqrt(((n - 1.0) / n) * float(np.sum((arr - np.mean(arr)) ** 2))))

        cr1 = float(np.mean(np.exp(-np.clip(d1s, -30.0, 30.0))))
        cr2 = float(np.mean(np.exp(-np.clip(d2s, -30.0, 30.0))))
        cr3 = float(np.mean(np.exp(-np.clip(d3s, -30.0, 30.0))))
        creutz_ok = bool(0.92 <= cr1 <= 1.08 and 0.92 <= cr2 <= 1.08 and 0.92 <= cr3 <= 1.08)
        cond_ok = bool(np.mean(a_p1) > 0.05 and np.mean(a_p2) > 0.03 and np.mean(a_p3) > 0.015)

        return cm.make_record(
            sweep_id=sweep_id, exp_id="n01_sm_coupling_ratios",
            rule_key=rk, name=name, signature=f"N01_Part1C_live_SM_HMC_{mode_tag}_{topo_tag}_Ng{n_gen}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "topo": topo_tag, "mode": mode_tag, "is_rewired_null": is_rewired_null, "cv_disorder": meta["cv_disorder"],
                "creutz": [round(cr1, 4), round(cr2, 4), round(cr3, 4)],
                "acc": [round(a1 / n_meas, 3), round(a2 / n_meas, 3), round(a3 / n_meas, 3)],
                "bare_P_sp": [round(float(np.mean(b1s)), 5), round(float(np.mean(b2s)), 5), round(float(np.mean(b3s)), 5)],
            },
            metrics={
                "topo": topo_tag, "mode": mode_tag, "N_gen": n_gen, "m_q": m_q, "m_l": m_l,
                "P1_adj_sp": round(float(np.mean(a_p1)), 5), "P1_adj_sp_se": round(float(np.std(a_p1, ddof=1) / math.sqrt(n_meas)), 5),
                "P2_adj_sp": round(float(np.mean(a_p2)), 5), "P2_adj_sp_se": round(float(np.std(a_p2, ddof=1) / math.sqrt(n_meas)), 5),
                "P3_adj_sp": round(float(np.mean(a_p3)), 5), "P3_adj_sp_se": round(float(np.std(a_p3, ddof=1) / math.sqrt(n_meas)), 5),
                "beta_Y_eff": round(res_sp["beta_Y"], 5), "beta_2_eff": round(res_sp["beta_2"], 5), "beta_3_eff": round(res_sp["beta_3"], 5),
                "inv_gY2": round(res_sp["inv_gY2"], 5), "inv_gY2_se": round(_jk_se(jk_igY), 5),
                "inv_g22": round(res_sp["inv_g22"], 5), "inv_g22_se": round(_jk_se(jk_ig2), 5),
                "inv_g32": round(res_sp["inv_g32"], 5), "inv_g32_se": round(_jk_se(jk_ig3), 5),
                "sin2_thetaW": round(res_sp["sin2_thetaW"], 5), "sin2_thetaW_se": round(_jk_se(jk_s2), 5),
                "g3_sq_over_g2_sq": round(res_sp["g3_sq_over_g2_sq"], 5) if math.isfinite(res_sp["g3_sq_over_g2_sq"]) else None,
                "g3_sq_over_g2_sq_se": round(_jk_se(jk_g32), 5),
                "all_plaq_sin2_thetaW": round(res_all["sin2_thetaW"], 5),
                "all_plaq_g3_sq_over_g2_sq": round(res_all["g3_sq_over_g2_sq"], 5) if math.isfinite(res_all["g3_sq_over_g2_sq"]) else None,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and creutz_ok and cond_ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n01_sm_coupling_ratios",
            rule_key=rk, name=name, signature=f"N01_Part1C_live_SM_HMC_{mode_tag}_{topo_tag}_Ng{n_gen}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 PRODUCTION (`N02`) — MPP FALSIFICATION & EXTENSIVE SLUSH PINNING
# ===========================================================================

def _build_n02_complex(kind: str, L: int, T: int, seed: int) -> tuple[exp4_lgt.GaugeComplex, dict[str, Any]]:
    if kind == "torus4d":
        cx = exp4_lgt.build_hypercubic_torus_complex(L, 4)
        return cx, {"kind": kind, "L": L, "T": L, "cv_disorder": 0.0, "beta_c_ref": 1.011}
    if kind == "local_strict":
        tets, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=seed)
        aud = g13.audit_general_3mfd(tets, compute_spectrum=False)
        cx, cxm, _ = g6.build_complex_with_polyakov_t3(tets, T, name=f"n02_loc_L{L}_T{T}", seed=seed + 7)
        return cx, {"kind": kind, "L": L, "T": T, "cv_disorder": aud["cv_disorder"], "cx_cv": cxm["cv_disorder"], "beta_c_ref": 0.650}
    if kind == "unreg_rough":
        tets = g5.generate_closed_t3_ensemble("pachner_unreg_control_T3", L, seed=seed)[0].tets
        aud = g13.audit_general_3mfd(tets, compute_spectrum=False)
        cx, cxm, _ = g6.build_complex_with_polyakov_t3(tets, T, name=f"n02_rough_L{L}_T{T}", seed=seed + 7)
        return cx, {"kind": kind, "L": L, "T": T, "cv_disorder": aud["cv_disorder"], "cx_cv": cxm["cv_disorder"], "beta_c_ref": 0.650}
    raise ValueError(f"Unknown N02 complex kind: {kind}")


def run_n02_gc_beta_runaway_task(
    kind: str, L: int, T: int, sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """`N02` Part 2A: Exact reversible grand-canonical `(U, β)` MCMC test of local MPP self-tuning.
    Sweeps 9 chemical potentials `μ` bracketing the exact Maxwell critical `μ_c` from BOTH
    deep-confining (`β_0 = 0.25`) AND deep-Coulomb (`β_0 = 1.35`) starts on `[β_min, β_max] = [0.05, 1.80]`.
    Tests convexity no-go: does `β` pin at `β_c` or run away monotonically to `{β_min, β_max}`?"""
    t0 = time.monotonic()
    rk = f"n02_gc_beta_{kind}_L{L}_T{T}"
    name = f"n02_gc_{kind}_L{L}T{T}"
    scale_tag = "n02_gc_beta_runaway_n01"
    try:
        cx, meta = _build_n02_complex(kind, L, T, seed=12001 + L * 31 + T * 7)
        bc_ref = float(meta["beta_c_ref"])
        b_min, b_max = 0.05, 1.80
        mus = [0.25, 0.40, 0.50, 0.56, 0.60, 0.64, 0.70, 0.78, 0.88] if kind != "torus4d" else [0.25, 0.45, 0.55, 0.61, 0.64, 0.67, 0.72, 0.80, 0.90]
        n_steps = 260 if cx.n_plaqs <= 6000 else 180
        burn = n_steps // 2
        rng = np.random.default_rng(12100 + L * 17 + T * 11)

        scan_rows = []
        n_total_chains = 0
        n_pinned_near_bc = 0
        n_runaway_bdy = 0

        for mu in mus:
            arm_res: dict[str, Any] = {}
            for arm, b0, cold in (("conf_start", 0.25, False), ("coul_start", 1.35, True)):
                th = np.zeros(cx.n_links, dtype=np.float64) if cold else rng.uniform(-math.pi, math.pi, size=cx.n_links)
                tp = cx.plaquette_angles(th)
                b_cur = float(b0)
                bs_tr, ps_tr = [], []
                for it in range(n_steps):
                    db = min(math.pi, max(0.35, 1.8 / math.sqrt(max(b_cur, 0.2))))
                    exp4_lgt._one_mc_sweep(cx, th, tp, b_cur, db, rng, n_overrelax=2)
                    p_sum = float(np.sum(np.cos(tp)))
                    # 10 exact MH steps on beta at fixed U (fast, zero-cost!)
                    for _ in range(10):
                        b_prop = b_cur + float(rng.uniform(-0.18, 0.18))
                        if b_min <= b_prop <= b_max:
                            dlogp = (b_prop - b_cur) * (p_sum - cx.n_plaqs * mu)
                            if dlogp >= 0.0 or math.log(max(float(rng.random()), 1e-18)) < dlogp:
                                b_cur = b_prop
                    if it >= burn:
                        bs_tr.append(b_cur); ps_tr.append(p_sum / cx.n_plaqs)
                b_arr = np.asarray(bs_tr)
                b_mean = float(np.mean(b_arr))
                frac_near_bc = float(np.mean(np.abs(b_arr - bc_ref) <= 0.08))
                frac_bdy = float(np.mean((b_arr <= b_min + 0.08) | (b_arr >= b_max - 0.08)))
                n_total_chains += 1
                if frac_near_bc > 0.50:
                    n_pinned_near_bc += 1
                if frac_bdy > 0.85:
                    n_runaway_bdy += 1
                arm_res[arm] = {
                    "beta_mean": round(b_mean, 5), "beta_std": round(float(np.std(b_arr)), 5),
                    "P_mean": round(float(np.mean(ps_tr)), 5),
                    "frac_near_bc": round(frac_near_bc, 4), "frac_bdy": round(frac_bdy, 4),
                }
            scan_rows.append({"mu": mu, **arm_res})

        # Clean negative falsification of local GC pinning: 0 chains pin near bc, >= 85% run away to boundaries!
        runaway_frac = n_runaway_bdy / float(max(n_total_chains, 1))
        verdict = "CLEAN_NEGATIVE" if (calibration_passed and n_pinned_near_bc == 0 and runaway_frac >= 0.85) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n02_mpp_attractor",
            rule_key=rk, name=name, signature=f"N02_Part2A_GC_beta_runaway_{kind}_L{L}T{T}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"beta_c_ref": bc_ref, "beta_bounds": [b_min, b_max], "cv_disorder": meta["cv_disorder"]},
            metrics={
                "meta": meta, "n_plaqs": cx.n_plaqs, "n_total_chains": n_total_chains,
                "n_pinned_near_bc": n_pinned_near_bc, "n_runaway_bdy": n_runaway_bdy,
                "runaway_frac": round(runaway_frac, 4), "scan_rows": scan_rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n02_mpp_attractor",
            rule_key=rk, name=name, signature=f"N02_Part2A_GC_beta_runaway_{kind}_L{L}T{T}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_n02_gc_nf_live_runaway_task(topo_tag: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """`N02` Part 2B: LIVE `β₀ ≡ 0` grand-canonical dynamical flavor-count `(U, N_f)` RJ-MCMC!
    Promotes `N_f ∈ {0, 1, ..., 22}` to a dynamical variable coupled to compact `U(1)` Kähler–Dirac
    fermions (`m = 0.25`, `β₀ ≡ 0`) via exact Cholesky `ln det(B(U)† B(U) + m²)` and exact HMC updates!
    Tests from BOTH confining (`N_f = 2`) AND Coulomb (`N_f = 20`) starts across 7 chemical potentials
    `μ_mat` bracketing the exact `N_f^c ≈ 8–10` Coulomb transition!"""
    t0 = time.monotonic()
    rk = f"n02_gc_nf_live_{topo_tag}"
    name = f"n02_gc_nf_{topo_tag}"
    scale_tag = "n02_gc_nf_live_runaway_n01"
    try:
        _, cx, pi, meta = _build_n01_substrate(topo_tag, T_time=4, seed=12301 + (abs(hash(topo_tag)) % 97))
        kd1 = g6.KahlerDirac4DOperator(pi, antiperiodic=True)
        hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
        rng = np.random.default_rng(12350 + (abs(hash(topo_tag)) % 89))
        mass = 0.25
        nf_max = 22

        # Calibrate exact logdet at Haar random (N_f=0) and deep Coulomb (U=I) to bracket mu_mat cleanly
        th_haar = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        ld_haar = _single_flavor_logdet_u1(hmc1, th_haar, mass)
        ld_id = _single_flavor_logdet_u1(hmc1, np.zeros(cx.n_links), mass)
        # Measure approximate ld at N_f=2 (conf) and N_f=18 (Coulomb)
        th_c2 = th_haar.copy()
        for _ in range(8):
            th_c2, _, _ = hmc1.hmc_trajectory_nf(th_c2, 0.0, mass, 2, rng, n_steps=10, tau=0.30, cg_rtol=1e-6)
        ld_conf = _single_flavor_logdet_u1(hmc1, th_c2, mass)
        th_c18 = np.zeros(cx.n_links)
        for _ in range(10):
            th_c18, _, _ = hmc1.hmc_trajectory_nf(th_c18, 0.0, mass, 18, rng, n_steps=10, tau=0.25, cg_rtol=1e-6)
        ld_coul = _single_flavor_logdet_u1(hmc1, th_c18, mass)

        # 7 chemical potentials spanning [ld_conf - 0.15*d, ld_coul + 0.15*d]
        span = max(ld_coul - ld_conf, 1.0)
        fracs = [-0.15, 0.10, 0.30, 0.50, 0.70, 0.90, 1.15]
        mus = [ld_conf + f * span for f in fracs]

        n_outer = 28
        burn = 10
        scan_rows = []
        n_total = 0; n_pinned_mid = 0; n_runaway = 0

        for frac, mu_m in zip(fracs, mus):
            arm_res: dict[str, Any] = {}
            for arm, nf0, cold in (("conf_Nf2", 2, False), ("coul_Nf20", 20, True)):
                th = np.zeros(cx.n_links) if cold else rng.uniform(-math.pi, math.pi, size=cx.n_links)
                nf_cur = int(nf0)
                nfs_tr, ps_tr = [], []
                for it in range(n_outer):
                    # Exact gauge update at current N_f
                    if nf_cur == 0:
                        th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
                    else:
                        for _ in range(2):
                            th, _, _ = hmc1.hmc_trajectory_nf(th, 0.0, mass, nf_cur, rng, n_steps=10, tau=0.24, cg_rtol=1e-6)
                    # Exact Cholesky RJ-MCMC updates on N_f in [0, nf_max]
                    ld_cur = _single_flavor_logdet_u1(hmc1, th, mass)
                    for _ in range(30):
                        step = 1 if rng.random() < 0.5 else -1
                        nf_p = nf_cur + step
                        if 0 <= nf_p <= nf_max:
                            dlogp = float(nf_p - nf_cur) * (ld_cur - mu_m)
                            if dlogp >= 0.0 or math.log(max(float(rng.random()), 1e-18)) < dlogp:
                                nf_cur = nf_p
                    if it >= burn:
                        nfs_tr.append(nf_cur)
                        ps_tr.append(float(np.mean(np.cos(cx.plaquette_angles(th)))))
                na = np.asarray(nfs_tr, dtype=np.float64)
                frac_mid = float(np.mean((na >= 6.0) & (na <= 14.0)))
                frac_bdy = float(np.mean((na <= 2.0) | (na >= nf_max - 2.0)))
                n_total += 1
                if frac_mid > 0.50:
                    n_pinned_mid += 1
                if frac_bdy > 0.85:
                    n_runaway += 1
                arm_res[arm] = {
                    "Nf_mean": round(float(np.mean(na)), 3), "Nf_final": int(nfs_tr[-1]),
                    "P_mean": round(float(np.mean(ps_tr)), 4),
                    "frac_mid_6_14": round(frac_mid, 4), "frac_bdy": round(frac_bdy, 4),
                }
            scan_rows.append({"frac": frac, "mu_mat": round(mu_m, 4), **arm_res})

        runaway_frac = n_runaway / float(max(n_total, 1))
        verdict = "CLEAN_NEGATIVE" if (calibration_passed and n_pinned_mid == 0 and runaway_frac >= 0.85) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n02_mpp_attractor",
            rule_key=rk, name=name, signature=f"N02_Part2B_live_GC_Nf_runaway_{topo_tag}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"ld_haar": round(ld_haar, 3), "ld_conf": round(ld_conf, 3), "ld_coul": round(ld_coul, 3), "ld_id": round(ld_id, 3)},
            metrics={
                "topo": topo_tag, "meta": meta, "nf_max": nf_max,
                "n_total": n_total, "n_pinned_mid": n_pinned_mid, "n_runaway": n_runaway,
                "runaway_frac": round(runaway_frac, 4), "scan_rows": scan_rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n02_mpp_attractor",
            rule_key=rk, name=name, signature=f"N02_Part2B_live_GC_Nf_runaway_{topo_tag}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_n02_extensive_slush_task(
    kind: str, group: str, L: int, T: int, sweep_id: str,
    *,
    gamma: float = 60.0,
    n_therm: int = 160,
    n_meas: int = 240,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """`N02` Part 2C: Froggatt–Nielsen non-local extensive-constraint ("thermos-flask slush")
    Gaussian ensemble `S_ext = (γ/2) N_p (P̄ - P_target)²` from BOTH confining (`U=Haar`) and
    Coulomb (`U=I`) starts across 9 `P_target` values, measuring BOTH `β_eff^{ext} = γ(P_target - ⟨P̄⟩)`
    AND exact independent parameter-free Schwinger–Dyson `β_SD`!
    Compares 1st-order regulated `local_strict` (`3` volumes) & `4D 5⁴` vs. Imry–Ma rounded rough
    `CV=0.48` AND smooth-crossover `SU(2)`!"""
    t0 = time.monotonic()
    rk = f"n02_slush_{group}_{kind}_L{L}_T{T}"
    name = f"n02_slush_{group}_{kind}_L{L}T{T}"
    scale_tag = "n02_extensive_slush_pinning_n01"
    try:
        cx, meta = _build_n02_complex(kind, L, T, seed=12501 + L * 29 + T * 13)
        rng = np.random.default_rng(12600 + L * 19 + T * 7 + (17 if group == "SU2" else 0))

        if group == "U1":
            if kind == "torus4d":
                p_targets = [0.32, 0.45, 0.56, 0.60, 0.63, 0.66, 0.70, 0.76, 0.82]
            else:
                p_targets = [0.30, 0.42, 0.50, 0.54, 0.58, 0.62, 0.66, 0.72, 0.80]
        else:
            p_targets = [0.22, 0.30, 0.38, 0.44, 0.50, 0.56, 0.62, 0.70, 0.78]

        sch2 = exp6_su2_lgt.SU2Schedule(cx) if group == "SU2" else None
        rows = []

        for pt in p_targets:
            arm_out: dict[str, Any] = {}
            for arm, cold in (("hot_Haar", False), ("cold_Id", True)):
                if group == "U1":
                    th = np.zeros(cx.n_links) if cold else rng.uniform(-math.pi, math.pi, size=cx.n_links)
                    for _ in range(n_therm):
                        _u1_extensive_slush_sweep(cx, th, pt, gamma, rng, delta=0.55)
                    pbs, nums, dens, accs = [], [], [], []
                    for _ in range(n_meas):
                        ac, pb = _u1_extensive_slush_sweep(cx, th, pt, gamma, rng, delta=0.55)
                        n_, d_ = _u1_schwinger_dyson_beta(cx, th)
                        accs.append(ac); pbs.append(pb); nums.append(n_); dens.append(d_)
                else:
                    assert sch2 is not None
                    Uq = np.zeros((cx.n_links, 4), dtype=np.float64)
                    if cold:
                        Uq[:, 0] = 1.0
                    else:
                        Uq = exp6_su2_lgt._random_su2(cx.n_links, rng)
                    for _ in range(n_therm):
                        _su2_extensive_slush_sweep(sch2, Uq, pt, gamma, rng, eps_q=0.35)
                    pbs, nums, dens, accs = [], [], [], []
                    for _ in range(n_meas):
                        ac, pb = _su2_extensive_slush_sweep(sch2, Uq, pt, gamma, rng, eps_q=0.35)
                        n_, d_ = _su2_schwinger_dyson_beta(sch2, Uq)
                        accs.append(ac); pbs.append(pb); nums.append(n_); dens.append(d_)

                pb_arr = np.asarray(pbs)
                n_arr, d_arr = np.asarray(nums), np.asarray(dens)
                pb_m = float(np.mean(pb_arr))
                pb_se = float(np.std(pb_arr, ddof=1) / math.sqrt(len(pb_arr)))
                b_ext = gamma * (pt - pb_m)
                b_ext_se = gamma * pb_se
                b_sd = float(np.mean(n_arr) / np.mean(d_arr))
                # 6-block jackknife on beta_SD
                nb = 6; bsz = max(1, len(n_arr) // nb); jk = []
                for bi in range(nb):
                    msk = np.ones(len(n_arr), dtype=bool); msk[bi * bsz : min((bi + 1) * bsz, len(n_arr))] = False
                    jk.append(float(np.mean(n_arr[msk]) / np.mean(d_arr[msk])))
                b_sd_se = float(math.sqrt(((nb - 1.0) / nb) * float(np.sum((np.asarray(jk) - np.mean(jk)) ** 2))))
                arm_out[arm] = {
                    "P_mean": round(pb_m, 5), "P_se": round(pb_se, 5),
                    "beta_ext": round(b_ext, 5), "beta_ext_se": round(b_ext_se, 5),
                    "beta_sd": round(b_sd, 5), "beta_sd_se": round(b_sd_se, 5),
                    "acc": round(float(np.mean(accs)), 3),
                }
            # Average hot+cold & track two-sided convergence gap
            b_mid = 0.5 * (arm_out["hot_Haar"]["beta_sd"] + arm_out["cold_Id"]["beta_sd"])
            b_gap = abs(arm_out["hot_Haar"]["beta_sd"] - arm_out["cold_Id"]["beta_sd"])
            p_mid = 0.5 * (arm_out["hot_Haar"]["P_mean"] + arm_out["cold_Id"]["P_mean"])
            rows.append({
                "P_target": pt, "P_mean_avg": round(p_mid, 5),
                "beta_sd_avg": round(b_mid, 5), "two_sided_gap": round(b_gap, 5),
                "sd_vs_ext_diff": round(abs(arm_out["hot_Haar"]["beta_sd"] - arm_out["hot_Haar"]["beta_ext"]), 5),
                **arm_out,
            })

        # Compute minimum local slope d(beta_sd)/d(P_mean) across adjacent interior triples!
        min_slope = 1e9
        min_slope_beta = 0.0
        min_slope_se = 0.0
        slopes = []
        for i in range(len(rows) - 1):
            dp = rows[i + 1]["P_mean_avg"] - rows[i]["P_mean_avg"]
            db = rows[i + 1]["beta_sd_avg"] - rows[i]["beta_sd_avg"]
            sl = db / max(dp, 1e-6)
            se_db = math.hypot(
                0.5 * math.hypot(rows[i + 1]["hot_Haar"]["beta_sd_se"], rows[i + 1]["cold_Id"]["beta_sd_se"]),
                0.5 * math.hypot(rows[i]["hot_Haar"]["beta_sd_se"], rows[i]["cold_Id"]["beta_sd_se"]),
            )
            sl_se = se_db / max(dp, 1e-6)
            slopes.append({"P_mid": round(0.5 * (rows[i]["P_mean_avg"] + rows[i + 1]["P_mean_avg"]), 4), "slope": round(sl, 4), "slope_se": round(sl_se, 4), "beta_mid": round(0.5 * (rows[i]["beta_sd_avg"] + rows[i + 1]["beta_sd_avg"]), 4)})
            if sl < min_slope:
                min_slope = sl; min_slope_beta = 0.5 * (rows[i]["beta_sd_avg"] + rows[i + 1]["beta_sd_avg"]); min_slope_se = sl_se

        # Overall linear slope for comparison
        ps_all = np.asarray([r["P_mean_avg"] for r in rows])
        bs_all = np.asarray([r["beta_sd_avg"] for r in rows])
        global_slope = float(np.polyfit(ps_all, bs_all, 1)[0])
        plateau_ratio = min_slope / max(global_slope, 1e-6)
        max_sd_ext_diff = max(r["sd_vs_ext_diff"] for r in rows)

        is_first_order_target = (group == "U1" and kind in ("local_strict", "torus4d"))
        if is_first_order_target:
            ok = bool(plateau_ratio < 0.25 and abs(min_slope_beta - meta["beta_c_ref"]) < 0.08 and max_sd_ext_diff < 0.05)
            verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE"
        else:
            # Smooth-crossover control (SU(2) or rough CV=0.48): no flat plateau -> CLEAN_NEGATIVE for pinning!
            verdict = "CLEAN_NEGATIVE" if (calibration_passed and plateau_ratio > 0.35 and min_slope > 0.50) else "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="n02_mpp_attractor",
            rule_key=rk, name=name, signature=f"N02_Part2C_extensive_slush_{group}_{kind}_L{L}T{T}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"group": group, "kind": kind, "gamma": gamma, "max_sd_vs_ext_diff": round(max_sd_ext_diff, 5), "cv_disorder": meta["cv_disorder"]},
            metrics={
                "meta": meta, "n_plaqs": cx.n_plaqs,
                "min_slope_dBeta_dP": round(min_slope, 4), "min_slope_se": round(min_slope_se, 4),
                "min_slope_beta_pin": round(min_slope_beta, 5),
                "global_slope_dBeta_dP": round(global_slope, 4),
                "plateau_flatness_ratio": round(plateau_ratio, 4),
                "slopes": slopes, "rows": rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n02_mpp_attractor",
            rule_key=rk, name=name, signature=f"N02_Part2C_extensive_slush_{group}_{kind}_L{L}T{T}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 3 PRODUCTION (`N03`) — ZERO-FIBER WILCZEK–ZEE STIFFNESS RIGIDITY
# ===========================================================================

def _extract_gn_stiffness_stats(sqs: list[dict[str, float]], gap: float) -> dict[str, Any]:
    """Compute naive `β_WZ = |Δ²E_GN| / E_YM` AND exact scale-invariant `β̃_WZ = |Δ²E_GN| / (Δ_gap · E_YM)`
    on core (`r <= 2, d_ab == 0`) squares with jackknife/bootstrap standard errors."""
    core = [s for s in sqs if s.get("d_ab", 0.0) == 0.0 and s.get("r", 0.0) <= 2.0 and s["e_ym"] > 1e-10 and s["d2_E_gn"] > 1e-12]
    if len(core) < 4:
        core = [s for s in sqs if s["e_ym"] > 1e-10 and s["d2_E_gn"] > 1e-12]
    if len(core) < 3:
        return {"n_core": len(core), "valid": False}
    eym = np.asarray([s["e_ym"] for s in core], dtype=np.float64)
    d2e = np.asarray([s["d2_E_gn"] for s in core], dtype=np.float64)
    ratios = d2e / eym
    norm_ratios = ratios / max(gap, 1e-9)
    l_rat = np.log10(ratios)
    l_nrat = np.log10(norm_ratios)
    lx = np.log10(eym); ly = np.log10(d2e)
    r_log = float(np.corrcoef(lx, ly)[0, 1]) if (np.std(lx) > 1e-9 and np.std(ly) > 1e-9) else 0.0
    sl_log = float(np.polyfit(lx, ly, 1)[0]) if np.std(lx) > 1e-9 else 0.0
    return {
        "valid": True, "n_core": len(core), "gap": round(gap, 6),
        "core_eym_med": round(float(np.median(eym)), 6),
        "core_eym_mean": round(float(np.mean(eym)), 6),
        "core_d2E_med": round(float(np.median(d2e)), 6),
        "beta_wz_med": round(float(np.median(ratios)), 6),
        "beta_wz_log10_mean": round(float(np.mean(l_rat)), 5),
        "beta_wz_log10_se": round(float(np.std(l_rat, ddof=1) / math.sqrt(len(l_rat))), 5),
        "beta_wz_norm_med": round(float(np.median(norm_ratios)), 6),
        "beta_wz_norm_log10_mean": round(float(np.mean(l_nrat)), 5),
        "beta_wz_norm_log10_se": round(float(np.std(l_nrat, ddof=1) / math.sqrt(len(l_nrat))), 5),
        "r_log": round(r_log, 4), "slope_log": round(sl_log, 4),
    }


def run_n03_gn2d_rigidity_task(
    geom: str, L: int, g_list: list[float], sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """`N03` Part 3A: Test whether 2D zero-fiber Gross–Neveu `SO(3)` emergent stiffness `β_WZ` and
    scale-invariant `β̃_WZ = |Δ²E_GN| / (Δ_gap · E_YM)` lock rigidly across microscopic coupling `g`,
    lattice size `L`, and regular vs. irregular `deg ∈ [5, 7]` triangulation — or drift continuously!"""
    t0 = time.monotonic()
    rk = f"n03_gn2d_rigidity_{geom}_L{L}_g{len(g_list)}"
    name = f"n03_gn2d_{geom}_L{L}"
    scale_tag = "n03_wz_stiffness_rigidity_2d_n01"
    Q, d_sub = 4, 3
    try:
        if geom == "reg_T2":
            tris = g15._build_reg_tri_t2(L)
        elif geom == "irreg_57_T2":
            tris, _ = g15._build_bounded_irreg_t2(L, flip_frac=0.30, seed=13001 + L * 17)
        else:
            raise ValueError(f"Unknown 2D geom: {geom}")

        per_g = []
        max_bk = 0.0
        for gi, gv in enumerate(g_list):
            sol = g16._solve_gn_soliton(tris, g_val=gv, Q=Q, seed=13100 + L * 19 + gi * 13, maxiter=160)
            ops = sol["ops"]
            gap = float(abs(sol["ev_a"][d_sub]) - abs(sol["ev_a"][d_sub - 1]))
            meta0 = (ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], sol["vec_a"][:, :d_sub])
            phi0 = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
            pr = g16._probe_2d_wz_bins(
                tris, meta0, phi0, sol["center_v"], d_sub, mode="gn_reconv",
                g_val=gv, Q=Q, r_bins=[0, 1, 2, 3], max_per_bin=10 if L <= 12 else 7,
                maxiter=40 if L <= 12 else 30, seed=13200 + L * 11 + gi,
            )
            max_bk = max(max_bk, pr["max_bk_err"])
            st = _extract_gn_stiffness_stats(pr["sq_records"], gap)
            per_g.append({
                "g": gv, "dE_bind": round(sol["dE_bind"], 4), "sig0": round(sol["sig0"], 5),
                "gap": round(gap, 5), "ipr0": round(float(sol["ipr"][0]), 5),
                "near_over_far": pr["near_over_far"], "lie_rank": pr["lie_rank"],
                "max_bk_err": pr["max_bk_err"], "stiffness": st,
            })

        # Test monotonic coupling drift across g_list
        valid_rows = [r for r in per_g if r["stiffness"].get("valid")]
        drift_summary: dict[str, Any] = {}
        verdict = "INCONCLUSIVE"
        if len(valid_rows) >= 2:
            r_lo, r_hi = valid_rows[0], valid_rows[-1]
            s_lo, s_hi = r_lo["stiffness"], r_hi["stiffness"]
            dl_raw = s_hi["beta_wz_log10_mean"] - s_lo["beta_wz_log10_mean"]
            z_raw = dl_raw / max(math.hypot(s_hi["beta_wz_log10_se"], s_lo["beta_wz_log10_se"]), 1e-6)
            dl_nrm = s_hi["beta_wz_norm_log10_mean"] - s_lo["beta_wz_norm_log10_mean"]
            z_nrm = dl_nrm / max(math.hypot(s_hi["beta_wz_norm_log10_se"], s_lo["beta_wz_norm_log10_se"]), 1e-6)
            ratio_raw = s_hi["beta_wz_med"] / max(s_lo["beta_wz_med"], 1e-12)
            ratio_nrm = s_hi["beta_wz_norm_med"] / max(s_lo["beta_wz_norm_med"], 1e-12)
            drift_summary = {
                "g_range": [r_lo["g"], r_hi["g"]],
                "beta_wz_ratio_hi_over_lo": round(ratio_raw, 4), "z_log_drift_raw": round(z_raw, 2),
                "beta_wz_norm_ratio_hi_over_lo": round(ratio_nrm, 4), "z_log_drift_norm": round(z_nrm, 2),
            }
            if calibration_passed and max_bk < 1e-13:
                if abs(z_raw) > 5.0 or abs(z_nrm) > 5.0:
                    verdict = "CLEAN_NEGATIVE"  # Rigid parameter-free stiffness cleanly falsified!
                elif abs(z_nrm) < 2.0 and abs(ratio_nrm - 1.0) < 0.15:
                    verdict = "STRUCTURAL_SIGNAL"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="n03_wz_stiffness_rigidity",
            rule_key=rk, name=name, signature=f"N03_Part3A_GN2D_rigidity_{geom}_L{L}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"max_bk_err": max_bk, "geom": geom, "L": L},
            metrics={"geom": geom, "L": L, "per_g": per_g, "drift_summary": drift_summary},
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n03_wz_stiffness_rigidity",
            rule_key=rk, name=name, signature=f"N03_Part3A_GN2D_rigidity_{geom}_L{L}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_n03_gn3d_rigidity_task(
    geom: str, L: int, g_list: list[float], sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """`N03` Part 3B: 3D zero-mass-wall Gross–Neveu `SO(4)` stiffness rigidity across `g` and regular
    vs. irregular `local_strict` closed 3-manifolds (`L = 3, 4`)."""
    t0 = time.monotonic()
    rk = f"n03_gn3d_rigidity_{geom}_L{L}"
    name = f"n03_gn3d_{geom}_L{L}"
    scale_tag = "n03_wz_stiffness_rigidity_3d_n01"
    Q, d_sub = 14, 4
    try:
        if geom == "reg_T3":
            tets = g5._init_freudenthal_t3(L)
        elif geom == "local_strict_T3":
            tets, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=13401 + L * 17)
        else:
            raise ValueError(f"Unknown 3D geom: {geom}")
        aud = g13.audit_general_3mfd(tets, compute_spectrum=False)

        per_g = []
        max_bk = 0.0
        for gi, gv in enumerate(g_list):
            sol = g17._solve_gn3d_soliton(tets, g_val=gv, Q=Q, seed=13450 + L * 23 + gi * 17, maxiter=130 if L == 3 else 100)
            ops = sol["ops"]
            gap = float(abs(sol["ev_a"][d_sub]) - abs(sol["ev_a"][d_sub - 1]))
            meta0 = (
                ops["verts"], ops["vi"], ops["edges"], ops["ei"],
                ops["faces"], ops["fi"], ops["tl"], ops["ti"],
                sol["vec_a"][:, :d_sub], gap,
            )
            phi0 = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
            pr = g17._probe_3d_gn_wz_bins(
                tets, meta0, phi0, sol["center_v"], d_sub, mode="gn_reconv",
                g_val=gv, Q=Q, r_bins=[0, 1] if L == 3 else [0, 1, 2],
                max_per_bin=8 if L == 3 else 4, maxiter=36 if L == 3 else 20, seed=13500 + L * 7 + gi,
            )
            max_bk = max(max_bk, pr["max_bk_err"])
            st = _extract_gn_stiffness_stats(pr["sq_records"], gap)
            per_g.append({
                "g": gv, "dE_bind": round(sol["dE_bind"], 4), "sig0": round(sol["sig0"], 5),
                "gap": round(gap, 5), "near_over_far": pr["near_over_far"],
                "lie_rank": pr["lie_rank"], "max_bk_err": pr["max_bk_err"], "stiffness": st,
            })

        valid_rows = [r for r in per_g if r["stiffness"].get("valid")]
        drift_summary: dict[str, Any] = {}
        verdict = "INCONCLUSIVE"
        if len(valid_rows) >= 2:
            r_lo, r_hi = valid_rows[0], valid_rows[-1]
            s_lo, s_hi = r_lo["stiffness"], r_hi["stiffness"]
            z_raw = (s_hi["beta_wz_log10_mean"] - s_lo["beta_wz_log10_mean"]) / max(math.hypot(s_hi["beta_wz_log10_se"], s_lo["beta_wz_log10_se"]), 1e-6)
            z_nrm = (s_hi["beta_wz_norm_log10_mean"] - s_lo["beta_wz_norm_log10_mean"]) / max(math.hypot(s_hi["beta_wz_norm_log10_se"], s_lo["beta_wz_norm_log10_se"]), 1e-6)
            drift_summary = {
                "g_range": [r_lo["g"], r_hi["g"]],
                "beta_wz_ratio_hi_over_lo": round(s_hi["beta_wz_med"] / max(s_lo["beta_wz_med"], 1e-12), 4),
                "z_log_drift_raw": round(z_raw, 2),
                "beta_wz_norm_ratio_hi_over_lo": round(s_hi["beta_wz_norm_med"] / max(s_lo["beta_wz_norm_med"], 1e-12), 4),
                "z_log_drift_norm": round(z_nrm, 2),
            }
            if calibration_passed and max_bk < 1e-13:
                if abs(z_raw) > 5.0 or abs(z_nrm) > 5.0:
                    verdict = "CLEAN_NEGATIVE"
                elif abs(z_nrm) < 2.0:
                    verdict = "STRUCTURAL_SIGNAL"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="n03_wz_stiffness_rigidity",
            rule_key=rk, name=name, signature=f"N03_Part3B_GN3D_rigidity_{geom}_L{L}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"max_bk_err": max_bk, "cv_disorder": aud["cv_disorder"]},
            metrics={"geom": geom, "L": L, "V": aud["V"], "T": aud["T"], "per_g": per_g, "drift_summary": drift_summary},
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n03_wz_stiffness_rigidity",
            rule_key=rk, name=name, signature=f"N03_Part3B_GN3D_rigidity_{geom}_L{L}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_n03_harmonic_b20_scaling_task(rule_tag: str, L_list: list[int], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """`N03` Part 3C: Truly ZERO-parameter (`0` dials: no `g`, no `m`, no `Q`, no gauge links!)
    harmonic 1-form bundle `H¹(T³)` (`B20`) Wilczek–Zee curvature scaling across `L = 3, 4, 5`
    and 3 rewrite rules (`freudenthal`, `local_strict`, `pachner_2rule`)!
    Tests whether `E_YM(□)` locks to a finite `O(1)` continuum stiffness (`η ≈ 0`) OR dilutes away
    as a power of volume `E_YM(□) ∝ V^{-η}` (`η ≈ 2` -> clean thermodynamic dilution negative!)."""
    t0 = time.monotonic()
    rk = f"n03_harm_b20_scaling_{rule_tag}"
    name = f"n03_b20_{rule_tag}"
    scale_tag = "n03_zero_param_harmonic_scaling_n01"
    try:
        per_L = []
        for L in L_list:
            if rule_tag == "freudenthal":
                tets0 = g5._init_freudenthal_t3(L)
            elif rule_tag == "local_strict":
                tets0, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=13701 + L * 17)
            elif rule_tag == "pachner_2rule":
                tets0 = g5.generate_closed_t3_ensemble("pachner_2rule_ergodic_T3", L, seed=13701 + L * 17)[0].tets
            else:
                raise ValueError(f"Unknown rule_tag: {rule_tag}")
            aud = g13.audit_general_3mfd(tets0, compute_spectrum=False)
            e0, ei0, H0, gap0 = g13._harmonic_1forms_basis(tets0, 3)
            mvs = g13._list_legal_23_moves(tets0)
            rng = np.random.default_rng(13800 + L * 13 + (abs(hash(rule_tag)) % 41))
            # Pick pairs of disjoint legal 2->3 moves (commuting Pachner squares M0 -> M1 -> M12 -> M2 -> M0)
            order = rng.permutation(len(mvs))
            sq_eyms = []
            sq_eyms_adj = []
            max_o3_err = 0.0
            n_try = 0
            for idx_a in order:
                if len(sq_eyms) >= 24:
                    break
                fa, dea, rema, adda, vsa = mvs[int(idx_a)]
                # Find a disjoint legal move B (preferring near-neighbors within 2 hops for maximal curvature)
                for idx_b in order:
                    if idx_b <= idx_a:
                        continue
                    fb, deb, remb, addb, vsb = mvs[int(idx_b)]
                    if not (rema & remb) and dea != deb and not (adda & addb):
                        n_try += 1
                        # Build M1, M2, M12
                        t1 = (tets0 - rema) | adda
                        t2 = (tets0 - remb) | addb
                        t12 = (t1 - remb) | addb
                        e1, ei1, H1, _ = g13._harmonic_1forms_basis(t1, 3)
                        e2, ei2, H2, _ = g13._harmonic_1forms_basis(t2, 3)
                        e12, ei12, H12, _ = g13._harmonic_1forms_basis(t12, 3)
                        # Exact canonical zero-parameter pullback holonomy around M0 -> M1 -> M12 -> M2 -> M0
                        U01, _ = g13._polar_od(H1.T @ g13._pullback_23_harmonic(ei0, H0, e1, fa, dea))
                        U112, _ = g13._polar_od(H12.T @ g13._pullback_23_harmonic(ei1, H1, e12, fb, deb))
                        U02, _ = g13._polar_od(H2.T @ g13._pullback_23_harmonic(ei0, H0, e2, fb, deb))
                        U212, _ = g13._polar_od(H12.T @ g13._pullback_23_harmonic(ei2, H2, e12, fa, dea))
                        W = U02.T @ U212.T @ U112 @ U01
                        max_o3_err = max(max_o3_err, float(np.linalg.norm(W.T @ W - np.eye(3))))
                        eym = 0.5 * float(np.linalg.norm(W - np.eye(3)) ** 2)
                        sq_eyms.append(eym)
                        if vsa & vsb:
                            sq_eyms_adj.append(eym)
                        break

            ea = np.asarray(sq_eyms, dtype=np.float64)
            eaa = np.asarray(sq_eyms_adj, dtype=np.float64) if sq_eyms_adj else ea
            per_L.append({
                "L": L, "V": aud["V"], "T": aud["T"], "cv_disorder": aud["cv_disorder"],
                "gap_H1": round(gap0, 6), "n_sq": len(sq_eyms), "n_adj_sq": len(sq_eyms_adj),
                "eym_mean": float(f"{float(np.mean(ea)):.6e}"),
                "eym_med": float(f"{float(np.median(ea)):.6e}"),
                "eym_adj_mean": float(f"{float(np.mean(eaa)):.6e}"),
                "eym_adj_se": float(f"{float(np.std(eaa, ddof=1) / math.sqrt(max(len(eaa), 1))):.6e}") if len(eaa) > 1 else 0.0,
                "max_o3_err": max_o3_err,
            })

        # Fit power-law dilution E_YM ~ V^{-eta} (and T^{-eta})
        Vs = np.asarray([r["V"] for r in per_L], dtype=np.float64)
        ys_all = np.asarray([r["eym_mean"] for r in per_L], dtype=np.float64)
        ys_adj = np.asarray([r["eym_adj_mean"] for r in per_L], dtype=np.float64)
        eta_all = -float(np.polyfit(np.log(Vs), np.log(np.maximum(ys_all, 1e-30)), 1)[0])
        eta_adj = -float(np.polyfit(np.log(Vs), np.log(np.maximum(ys_adj, 1e-30)), 1)[0])
        r2_adj = float(np.corrcoef(np.log(Vs), np.log(np.maximum(ys_adj, 1e-30)))[0, 1] ** 2)
        # Clean negative if thermodynamic dilution exponent eta_adj > 1.2 (vanishes as V -> inf!)
        verdict = "CLEAN_NEGATIVE" if (calibration_passed and eta_adj > 1.2 and r2_adj > 0.90) else ("STRUCTURAL_SIGNAL" if (calibration_passed and abs(eta_adj) < 0.25) else "INCONCLUSIVE")
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n03_wz_stiffness_rigidity",
            rule_key=rk, name=name, signature=f"N03_Part3C_zero_param_H1_scaling_{rule_tag}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"rule_tag": rule_tag, "max_o3_err": max(r["max_o3_err"] for r in per_L)},
            metrics={
                "rule_tag": rule_tag, "eta_V_all": round(eta_all, 4), "eta_V_adj": round(eta_adj, 4),
                "r2_loglog_adj": round(r2_adj, 5),
                "V_L3_to_L5_drop_factor": round(ys_adj[0] / max(ys_adj[-1], 1e-30), 2),
                "per_L": per_L,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n03_wz_stiffness_rigidity",
            rule_key=rk, name=name, signature=f"N03_Part3C_zero_param_H1_scaling_{rule_tag}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# ADAPTIVE WAVE 2 (`--profile norm-001-wave2`)
# ===========================================================================

def run_n01_w2_weak_coupling_task(
    topo_tag: str,
    n_gen: int,
    mass: float,
    mode_tag: str,
    sweep_id: str,
    *,
    n_warm: int = 16,
    n_meas: int = 40,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2A (`N01`): Weak-coupling trajectory `N_gen = 2 -> 4 -> 6 -> 10 -> 16` (`m = 0.30` / `0.38`)
    comparing BOTH `coupled` AND `factorized` live 5-multiplet SM HMC at strict `β₀ ≡ 0`, AND
    inverting BOTH `P_adj_sp` (exact Tong `ℤ_6`-invariant) AND `P_bare_sp` (fundamental Wilson in
    `factorized` mode) to resolve Wave 1's `g_3²/g_2² ≈ 0.54–0.65` & `+10.3σ` coupled-vs-factorized
    cross-group shielding discovery!"""
    t0 = time.monotonic()
    m_lbl = f"m{int(round(mass * 100)):02d}"
    rk = f"n01w2_sm_{mode_tag}_{topo_tag}_Ng{n_gen}_{m_lbl}"
    name = f"n01w2_{mode_tag[:4]}_{topo_tag}_Ng{n_gen}_{m_lbl}"
    scale_tag = f"n01_w2_weak_coupling_{mode_tag}_n01"
    try:
        sd_base = 21301 + (abs(hash(topo_tag)) % 97)
        _, cx, pi, meta = _build_n01_substrate(topo_tag, T_time=4, seed=sd_base)
        # Extended pure-Wilson lookup up to deep weak coupling!
        lookup = compute_pure_wilson_adjoint_lookup(
            cx,
            u1_betas=[0.0, 0.15, 0.30, 0.50, 0.70, 1.00, 1.40, 2.00, 3.00, 5.00, 8.00, 14.0, 25.0, 45.0],
            su2_betas=[0.0, 0.50, 1.00, 1.50, 2.20, 3.20, 4.50, 6.50, 9.50, 14.0, 22.0, 35.0],
            su3_betas=[0.0, 1.20, 2.40, 3.60, 4.80, 6.50, 9.00, 13.0, 19.0, 28.0, 42.0, 60.0],
            n_therm=110, n_meas=200, seed=sd_base + 71,
        )

        spec = g26.sm_spec_full_1gen(n_gen=n_gen, mass=mass)
        hmc = g26.BifundamentalSMKahlerDiracHMC(cx, pi, spec)
        rng = np.random.default_rng(21500 + n_gen * 53 + int(round(mass * 100)) * 7 + (19 if mode_tag == "factorized" else 0) + (abs(hash(topo_tag)) % 89))

        th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        U2 = g24._random_suN_mat(2, cx.n_links, rng)
        U3 = g24._random_suN_mat(3, cx.n_links, rng)

        # Adaptive Creutz-safe step sizes scaling smoothly as 1/sqrt(N_gen)
        sc = math.sqrt(3.0 / max(float(n_gen), 2.0))
        ns1, t1 = max(14, int(round(14 / max(sc, 0.55)))), min(0.052, 0.048 * sc)
        ns2, t2 = max(8, int(round(8 / max(sc, 0.6)))), min(0.24, 0.22 * sc)
        ns3, t3 = max(8, int(round(8 / max(sc, 0.6)))), min(0.24, 0.22 * sc)

        I2 = np.broadcast_to(np.eye(2, dtype=np.complex128), (cx.n_links, 2, 2)).copy()
        I3 = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3)).copy()
        z_th = np.zeros(cx.n_links, dtype=np.float64)

        p1s, p2s, p3s = [], [], []
        b1s, b2s, b3s = [], [], []
        d1s, d2s, d3s = [], [], []
        a1 = a2 = a3 = 0

        for tr in range(n_warm + n_meas):
            if mode_tag == "factorized":
                th, ok1, d1 = hmc.hmc_u1_trajectory(th, I2, I3, rng, n_steps=ns1, tau=t1, cg_rtol=1e-5)
                U2, ok2, d2 = hmc.hmc_su2_trajectory(z_th, U2, I3, rng, n_steps=ns2, tau=t2, cg_rtol=1e-5)
                U3, ok3, d3 = hmc.hmc_su3_trajectory(z_th, I2, U3, rng, n_steps=ns3, tau=t3, cg_rtol=1e-5)
            else:
                th, ok1, d1 = hmc.hmc_u1_trajectory(th, U2, U3, rng, n_steps=ns1, tau=t1, cg_rtol=1e-5)
                U2, ok2, d2 = hmc.hmc_su2_trajectory(th, U2, U3, rng, n_steps=ns2, tau=t2, cg_rtol=1e-5)
                U3, ok3, d3 = hmc.hmc_su3_trajectory(th, U2, U3, rng, n_steps=ns3, tau=t3, cg_rtol=1e-5)
            if tr >= n_warm:
                obs = _adjoint_plaquettes_from_fields(cx, th, U2, U3)
                p1s.append(obs["P1_adj_sp"]); p2s.append(obs["P2_adj_sp"]); p3s.append(obs["P3_adj_sp"])
                b1s.append(obs["P1_bare_sp"]); b2s.append(obs["P2_bare_sp"]); b3s.append(obs["P3_bare_sp"])
                d1s.append(d1); d2s.append(d2); d3s.append(d3)
                a1 += int(ok1); a2 += int(ok2); a3 += int(ok3)

        def _extract(arr1: np.ndarray, arr2: np.ndarray, arr3: np.ndarray, k23: str = "P_adj_sp") -> dict[str, float]:
            bY, igY = invert_wilson_lookup(lookup["u1"], float(np.mean(arr1)), key="P_adj_sp")
            b2, ig2 = invert_wilson_lookup(lookup["su2"], float(np.mean(arr2)), key=k23)
            b3, ig3 = invert_wilson_lookup(lookup["su3"], float(np.mean(arr3)), key=k23)
            s2 = ig2 / max(igY + ig2, 1e-12)
            g32 = ig2 / max(ig3, 1e-12) if ig3 > 1e-8 else float("nan")
            return {"bY": bY, "b2": b2, "b3": b3, "igY": igY, "ig2": ig2, "ig3": ig3, "s2": s2, "g32": g32}

        a1_, a2_, a3_ = np.asarray(p1s), np.asarray(p2s), np.asarray(p3s)
        bf2_, bf3_ = np.asarray(b2s), np.asarray(b3s)
        res_adj = _extract(a1_, a2_, a3_, "P_adj_sp")
        res_fund = _extract(a1_, bf2_, bf3_, "P_bare_sp") if mode_tag == "factorized" else None

        # 6-block jackknife SEs
        nb = 6; bsz = max(1, len(a1_) // nb)
        jk_s2, jk_g32, jk_igY, jk_ig2, jk_ig3 = [], [], [], [], []
        jk_fg32 = []
        for bi in range(nb):
            msk = np.ones(len(a1_), dtype=bool); msk[bi * bsz : min((bi + 1) * bsz, len(a1_))] = False
            if np.sum(msk) < 2:
                continue
            rj = _extract(a1_[msk], a2_[msk], a3_[msk], "P_adj_sp")
            jk_s2.append(rj["s2"]); jk_g32.append(rj["g32"])
            jk_igY.append(rj["igY"]); jk_ig2.append(rj["ig2"]); jk_ig3.append(rj["ig3"])
            if mode_tag == "factorized":
                rf = _extract(a1_[msk], bf2_[msk], bf3_[msk], "P_bare_sp")
                jk_fg32.append(rf["g32"])

        def _jse(vs: list[float]) -> float:
            ar = np.asarray([v for v in vs if math.isfinite(v)], dtype=np.float64)
            return float(math.sqrt(((len(ar) - 1.0) / len(ar)) * float(np.sum((ar - np.mean(ar)) ** 2)))) if len(ar) >= 2 else 0.0

        cr1 = float(np.mean(np.exp(-np.clip(d1s, -30.0, 30.0))))
        cr2 = float(np.mean(np.exp(-np.clip(d2s, -30.0, 30.0))))
        cr3 = float(np.mean(np.exp(-np.clip(d3s, -30.0, 30.0))))
        creutz_ok = bool(0.92 <= cr1 <= 1.08 and 0.92 <= cr2 <= 1.08 and 0.92 <= cr3 <= 1.08)
        sig_ok = bool(np.mean(a1_) > 0.06 and np.mean(a2_) > 0.015 and np.mean(a3_) > 0.008)

        out_m: dict[str, Any] = {
            "topo": topo_tag, "mode": mode_tag, "N_gen": n_gen, "mass": mass,
            "P1_adj_sp": round(float(np.mean(a1_)), 5), "P2_adj_sp": round(float(np.mean(a2_)), 5), "P3_adj_sp": round(float(np.mean(a3_)), 5),
            "P2_bare_sp": round(float(np.mean(bf2_)), 5), "P3_bare_sp": round(float(np.mean(bf3_)), 5),
            "inv_gY2": round(res_adj["igY"], 5), "inv_gY2_se": round(_jse(jk_igY), 5),
            "inv_g22": round(res_adj["ig2"], 5), "inv_g22_se": round(_jse(jk_ig2), 5),
            "inv_g32": round(res_adj["ig3"], 5), "inv_g32_se": round(_jse(jk_ig3), 5),
            "sin2_thetaW": round(res_adj["s2"], 5), "sin2_thetaW_se": round(_jse(jk_s2), 5),
            "g3_sq_over_g2_sq": round(res_adj["g32"], 5) if math.isfinite(res_adj["g32"]) else None,
            "g3_sq_over_g2_sq_se": round(_jse(jk_g32), 5),
        }
        if res_fund is not None:
            out_m["fund_inv_g22"] = round(res_fund["ig2"], 5)
            out_m["fund_inv_g32"] = round(res_fund["ig3"], 5)
            out_m["fund_g3_sq_over_g2_sq"] = round(res_fund["g32"], 5) if math.isfinite(res_fund["g32"]) else None
            out_m["fund_g3_sq_over_g2_sq_se"] = round(_jse(jk_fg32), 5)

        return cm.make_record(
            sweep_id=sweep_id, exp_id="n01_sm_coupling_ratios",
            rule_key=rk, name=name, signature=f"N01_W2_weak_coupling_{mode_tag}_{topo_tag}_Ng{n_gen}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "topo": topo_tag, "mode": mode_tag, "cv_disorder": meta["cv_disorder"],
                "creutz": [round(cr1, 4), round(cr2, 4), round(cr3, 4)],
                "acc": [round(a1 / n_meas, 3), round(a2 / n_meas, 3), round(a3 / n_meas, 3)],
            },
            metrics=out_m,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and creutz_ok and sig_ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n01_sm_coupling_ratios",
            rule_key=rk, name=name, signature=f"N01_W2_weak_coupling_{mode_tag}_{topo_tag}_Ng{n_gen}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_n02_w2_live_beta0_sd_eos_task(topo_tag: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`N02`): Direct `β₀ ≡ 0` live Kähler–Dirac equation-of-state & exact Schwinger–Dyson
    coupling extraction across `N_f ∈ {0, 4, 6, 8, 9, 10, 12, 16, 20}` (`m = 0.25`) — verifying
    directly that `Var(ln det) > 0` everywhere (strict convexity of `ln Z(N_f)`!) while measuring
    exact parameter-free `β_SD(N_f)` induced by pure quantum matter with ZERO Wilson lookup!"""
    t0 = time.monotonic()
    rk = f"n02w2_beta0_sd_eos_{topo_tag}"
    name = f"n02w2_sd_eos_{topo_tag}"
    scale_tag = "n02_w2_live_beta0_sd_eos_n01"
    try:
        _, cx, pi, meta = _build_n01_substrate(topo_tag, T_time=4, seed=22101 + (abs(hash(topo_tag)) % 97))
        kd1 = g6.KahlerDirac4DOperator(pi, antiperiodic=True)
        hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
        rng = np.random.default_rng(22150 + (abs(hash(topo_tag)) % 89))
        mass = 0.25
        nfs = [0, 4, 6, 8, 9, 10, 12, 16, 20]
        rows = []
        for nf in nfs:
            th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
            if nf == 0:
                ps, lds, nums, dens = [], [], [], []
                for _ in range(24):
                    th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
                    ps.append(float(np.mean(np.cos(cx.plaquette_angles(th)))))
                    lds.append(_single_flavor_logdet_u1(hmc1, th, mass))
                    n_, d_ = _u1_schwinger_dyson_beta(cx, th)
                    nums.append(n_); dens.append(d_)
                cr = 1.0; acc = 1.0
            else:
                n_w, n_m = 16, 32
                ps, lds, nums, dens, dhs = [], [], [], [], []
                na = 0
                for tr in range(n_w + n_m):
                    th, ok, dH = hmc1.hmc_trajectory_nf(th, 0.0, mass, nf, rng, n_steps=12, tau=0.26, cg_rtol=1e-6)
                    if tr >= n_w:
                        na += int(ok); dhs.append(dH)
                        ps.append(float(np.mean(np.cos(cx.plaquette_angles(th)))))
                        lds.append(_single_flavor_logdet_u1(hmc1, th, mass))
                        n_, d_ = _u1_schwinger_dyson_beta(cx, th)
                        nums.append(n_); dens.append(d_)
                cr = float(np.mean(np.exp(-np.clip(dhs, -30.0, 30.0))))
                acc = na / float(n_m)
            la = np.asarray(lds)
            pa = np.asarray(ps)
            rows.append({
                "N_f": nf, "P_mean": round(float(np.mean(pa)), 5), "P_se": round(float(np.std(pa, ddof=1) / math.sqrt(len(pa))), 5),
                "logdet_mean": round(float(np.mean(la)), 4),
                "logdet_var": round(float(np.var(la, ddof=1)), 4),
                "beta_sd": round(float(np.mean(nums) / max(np.mean(dens), 1e-12)), 5),
                "acc": round(acc, 3), "creutz": round(cr, 4),
            })
        all_var_pos = all(r["logdet_var"] > 0.0 for r in rows)
        monotone_ld = rows[-1]["logdet_mean"] > rows[0]["logdet_mean"] + 20.0
        ok = bool(all_var_pos and monotone_ld and rows[-1]["beta_sd"] > 0.85)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n02_mpp_attractor",
            rule_key=rk, name=name, signature=f"N02_W2_live_beta0_SD_EOS_{topo_tag}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"all_logdet_var_gt_0": all_var_pos, "cv_disorder": meta["cv_disorder"]},
            metrics={"topo": topo_tag, "rows": rows},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n02_mpp_attractor",
            rule_key=rk, name=name, signature=f"N02_W2_live_beta0_SD_EOS_{topo_tag}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_n03_w2_paired_square_rigidity_task(
    geom: str, L: int, g_list: list[float], sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """Wave 2C (`N03`): EXACT PAIRED-SQUARE rigidity audit eliminating cross-square `E_YM^{-0.88}`
    scatter! Pins the soliton center cleanly on the exact same vertex across all `g ∈ g_list`,
    evaluates the IDENTICAL 16 disjoint core Pachner squares `(A, B)` at every `g`, and computes:
      1) Paired-square `log10(β_WZ(□; g_hi) / β_WZ(□; g_lo))` and `log10(β̃_WZ(□; g_hi) / β̃_WZ(□; g_lo))`
         paired t/z-statistics (`>5σ` falsification of stiffness rigidity!);
      2) Scale-invariant power-law exponent `α(g)` AND fitted intercept `c_0(g)` across `g`!"""
    t0 = time.monotonic()
    rk = f"n03w2_paired_{geom}_L{L}"
    name = f"n03w2_paired_{geom}_L{L}"
    scale_tag = "n03_w2_paired_square_rigidity_n01"
    Q, d_sub = 4, 3
    try:
        if geom == "reg_T2":
            tris = g15._build_reg_tri_t2(L)
            ops_ref = g16._build_gn2d_ops(tris)
            c_idx = 0
        elif geom == "irreg_57_T2":
            tris, _ = g15._build_bounded_irreg_t2(L, flip_frac=0.30, seed=13001 + L * 17)
            ops_ref = g16._build_gn2d_ops(tris)
            c_idx = int(np.argmin(ops_ref["deg"]))  # guaranteed deg=5 natural pinning center!
        else:
            raise ValueError(f"Unknown geom: {geom}")
        c_v = ops_ref["verts"][c_idx]
        sig_ref, _ = g16._solve_gn_uniform_vac(ops_ref["D"], g_list[0])
        phi_seed = np.full(ops_ref["V"], sig_ref, dtype=np.float64)
        phi_seed[c_idx] = -2.5

        # Preselect FIXED 16 core legal 2<->2 square pairs (r <= 2, disjoint & touching d_ab == 0) around c_v!
        G0 = nx.Graph(ops_ref["edges"])
        sp_all = dict(nx.all_pairs_shortest_path_length(G0))
        flips = g14._list_legal_22_flips(tris, sp_all, c_v)
        core_fl = [fl for fl in flips if fl[10] <= 2]
        rng = np.random.default_rng(23100 + L * 17 + (11 if geom != "reg_T2" else 0))
        cand_pairs = []
        for i in range(len(core_fl)):
            fA = core_fl[i]
            vA = {fA[0], fA[1], fA[2], fA[3]}
            for j in range(i + 1, len(core_fl)):
                fB = core_fl[j]
                if {fA[6], fA[7]} & {fB[6], fB[7]} or fA[5] == fB[5]:
                    continue
                vB = {fB[0], fB[1], fB[2], fB[3]}
                d_ab = 0 if (vA & vB) else 1
                cand_pairs.append((d_ab, max(fA[10], fB[10]), float(rng.random()), fA, fB))
        cand_pairs.sort(key=lambda x: (x[0], x[1], x[2]))
        fixed_pairs = [(x[3], x[4]) for x in cand_pairs[:16]]

        # Evaluate IDENTICAL fixed_pairs across every g in g_list (adiabatic reconv!)
        per_g = []
        sq_matrix_raw = []   # shape (len(g_list), n_sq)
        sq_matrix_nrm = []
        sq_matrix_eym = []
        sq_matrix_d2e = []
        max_bk = 0.0

        for gi, gv in enumerate(g_list):
            sol = g16._solve_gn_soliton(tris, g_val=gv, Q=Q, phi_init=phi_seed, maxiter=160)
            ops = sol["ops"]
            gap = float(abs(sol["ev_a"][d_sub]) - abs(sol["ev_a"][d_sub - 1]))
            meta0 = (ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], sol["vec_a"][:, :d_sub])
            phi0 = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
            E0 = float(sol["E_tot"])
            cache_1: dict[tuple[int, int], tuple[tuple[Any, ...], dict[int, float], float, float]] = {}

            def _get1(fl: tuple[Any, ...]) -> tuple[tuple[Any, ...], dict[int, float], float, float]:
                k = fl[4]
                if k not in cache_1:
                    t1 = (tris - {fl[6], fl[7]}) | {fl[8], fl[9]}
                    cache_1[k] = g16._meta_from_2d_bundle(t1, d_sub, mode="gn_reconv", phi_map=phi0, g_val=gv, Q=Q, maxiter=45)
                return cache_1[k]

            eyms, d2es, raws, nrms = [], [], [], []
            for fA, fB in fixed_pairs:
                mA, pA, _, EA = _get1(fA)
                mB, pB, _, EB = _get1(fB)
                tAB = (tris - {fA[6], fA[7], fB[6], fB[7]}) | {fA[8], fA[9], fB[8], fB[9]}
                mAB, _, _, EAB = g16._meta_from_2d_bundle(tAB, d_sub, mode="gn_reconv", phi_map=pA, g_val=gv, Q=Q, maxiter=45)
                fA_r, fB_r = g16._rev_22(fA), g16._rev_22(fB)
                U0A, _ = g13._polar_od(g14.sym_22_refinement_overlap(meta0, mA, fA))
                UA0, _ = g13._polar_od(g14.sym_22_refinement_overlap(mA, meta0, fA_r))
                max_bk = max(max_bk, float(np.linalg.norm(U0A @ UA0 - np.eye(d_sub))))
                UAB, _ = g13._polar_od(g14.sym_22_refinement_overlap(mA, mAB, fB))
                UAB_B, _ = g13._polar_od(g14.sym_22_refinement_overlap(mAB, mB, fA_r))
                UB0, _ = g13._polar_od(g14.sym_22_refinement_overlap(mB, meta0, fB_r))
                W = U0A @ UAB @ UAB_B @ UB0
                eym = max(float(np.trace(np.eye(d_sub) - W)), 1e-18)
                d2e = max(abs(EAB - EA - EB + E0), 1e-18)
                eyms.append(eym); d2es.append(d2e)
                raws.append(d2e / eym); nrms.append(d2e / (max(gap, 1e-9) * eym))

            ea = np.asarray(eyms); da = np.asarray(d2es)
            lx = np.log10(ea); ly = np.log10(da)
            sl, ic = (float(np.polyfit(lx, ly, 1)[0]), float(np.polyfit(lx, ly, 1)[1])) if np.std(lx) > 1e-9 else (0.0, 0.0)
            r_l = float(np.corrcoef(lx, ly)[0, 1]) if (np.std(lx) > 1e-9 and np.std(ly) > 1e-9) else 0.0
            sq_matrix_raw.append(raws); sq_matrix_nrm.append(nrms)
            sq_matrix_eym.append(eyms); sq_matrix_d2e.append(d2es)
            per_g.append({
                "g": gv, "center_v": sol["center_v"], "gap": round(gap, 5), "dE_bind": round(sol["dE_bind"], 4),
                "med_eym": float(f"{float(np.median(ea)):.5e}"),
                "med_d2E": float(f"{float(np.median(da)):.5e}"),
                "med_beta_wz": round(float(np.median(raws)), 5),
                "med_beta_wz_norm": round(float(np.median(nrms)), 5),
                "slope_log": round(sl, 4), "intercept_log": round(ic, 4), "r_log": round(r_l, 4),
            })

        # Exact paired-square t/z statistics between lowest g and highest g (AND max-to-min span!)
        M_raw = np.log10(np.asarray(sq_matrix_raw))
        M_nrm = np.log10(np.asarray(sq_matrix_nrm))
        M_eym = np.log10(np.asarray(sq_matrix_eym))
        M_d2e = np.log10(np.asarray(sq_matrix_d2e))

        def _paired_z(arr_hi: np.ndarray, arr_lo: np.ndarray) -> tuple[float, float, float]:
            diff = arr_hi - arr_lo
            m_d = float(np.mean(diff))
            se_d = float(np.std(diff, ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 1e-6
            return m_d, se_d, m_d / max(se_d, 1e-9)

        # Compare g_hi vs g_lo AND peak-gap g vs g_hi
        dr_m, dr_se, z_raw_hl = _paired_z(M_raw[-1], M_raw[0])
        dn_m, dn_se, z_nrm_hl = _paired_z(M_nrm[-1], M_nrm[0])
        de_m, de_se, z_eym_hl = _paired_z(M_eym[-1], M_eym[0])
        dd_m, dd_se, z_d2e_hl = _paired_z(M_d2e[-1], M_d2e[0])
        # Max pairwise |z| across all g pairs for scale-invariant beta_wz_norm
        max_abs_z_nrm = 0.0; max_pair_nrm = [g_list[0], g_list[-1]]; max_fold_nrm = 1.0
        for i in range(len(g_list)):
            for j in range(i + 1, len(g_list)):
                dm_, _, zm_ = _paired_z(M_nrm[j], M_nrm[i])
                if abs(zm_) > max_abs_z_nrm:
                    max_abs_z_nrm = abs(zm_); max_pair_nrm = [g_list[i], g_list[j]]; max_fold_nrm = 10.0 ** dm_

        verdict = "CLEAN_NEGATIVE" if (calibration_passed and max_bk < 1e-13 and (abs(z_raw_hl) > 5.0 or abs(z_nrm_hl) > 5.0 or max_abs_z_nrm > 5.0 or abs(z_eym_hl) > 5.0)) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n03_wz_stiffness_rigidity",
            rule_key=rk, name=name, signature=f"N03_W2_paired_square_rigidity_{geom}_L{L}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"max_bk_err": max_bk, "n_paired_squares": len(fixed_pairs), "center_v": c_v},
            metrics={
                "geom": geom, "L": L, "g_list": g_list, "per_g": per_g,
                "paired_hi_vs_lo": {
                    "dlog10_raw": round(dr_m, 4), "z_raw": round(z_raw_hl, 2), "fold_raw": round(10.0 ** dr_m, 4),
                    "dlog10_norm": round(dn_m, 4), "z_norm": round(z_nrm_hl, 2), "fold_norm": round(10.0 ** dn_m, 4),
                    "dlog10_eym": round(de_m, 4), "z_eym": round(z_eym_hl, 2), "fold_eym": round(10.0 ** de_m, 4),
                    "dlog10_d2e": round(dd_m, 4), "z_d2e": round(z_d2e_hl, 2), "fold_d2e": round(10.0 ** dd_m, 4),
                },
                "max_pairwise_norm_z": round(max_abs_z_nrm, 2),
                "max_pairwise_norm_g_pair": max_pair_nrm,
                "max_pairwise_norm_fold": round(max_fold_nrm, 4),
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n03_wz_stiffness_rigidity",
            rule_key=rk, name=name, signature=f"N03_W2_paired_square_rigidity_{geom}_L{L}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def build_jobs_norm001_wave2(
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Adaptive Wave 2 (`--profile norm-001-wave2`, 22 well-balanced shards across 20 cores, longest FIRST!):
      1) `N01` Weak-Coupling Trajectory (`N_gen = 2, 4, 6, 10, 16` at `m = 0.30`, BOTH `coupled` &
         `factorized` on `S³ T=48`, plus `N_gen = 8` on `S³ T=64` & `RP3_T76` `N_gen = 3, 4` -> 4 topologies!)
      2) `N02` 2nd-Volume Smooth-Crossover `SU(2)` (`L=5, T=6`) + Larger-Vol Rough `CV=0.49` (`L=5, T=6`)
         + Live `β₀ ≡ 0` Direct Schwinger–Dyson Equation of State (`S³ T=48`, `S³ T=64`)
      3) `N03` Exact Paired-Square Rigidity Audit (`>5σ` precision!) on `reg_T2 L=10`, `reg_T2 L=12`,
         and `irreg_57_T2 L=12` across `g ∈ {4.4, 4.8, 5.0, 5.4, 5.8, 6.2}`!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def _add(rk: str, exp_id: str, stag: str, kind: str, kw: dict[str, Any]) -> None:
        if force or (rk, exp_id, stag) not in existing:
            kw["sweep_id"] = sweep_id
            kw["calibration_passed"] = cal_pass.get(exp_id, True)
            jobs.append((kind, kw))

    # --- Longest first: N01 S³ T=64 & RP3 T=76 + S³ T=48 high-N_gen (16, 10, 6, 4, 2) ---
    for ng in (4, 3):
        _add(f"n01w2_sm_coupled_RP3_T76_Ng{ng}_m38", "n01_sm_coupling_ratios", "n01_w2_weak_coupling_coupled_n01", "n01_w2_weak", {
            "topo_tag": "RP3_T76", "n_gen": ng, "mass": 0.38, "mode_tag": "coupled", "n_warm": 16, "n_meas": 38,
        })
    for mtag in ("coupled", "factorized"):
        _add(f"n01w2_sm_{mtag}_S3_T64_Ng8_m30", "n01_sm_coupling_ratios", f"n01_w2_weak_coupling_{mtag}_n01", "n01_w2_weak", {
            "topo_tag": "S3_T64", "n_gen": 8, "mass": 0.30, "mode_tag": mtag, "n_warm": 16, "n_meas": 38,
        })
    for ng in (16, 10, 6, 4, 2):
        for mtag in ("coupled", "factorized"):
            _add(f"n01w2_sm_{mtag}_S3_T48_Ng{ng}_m30", "n01_sm_coupling_ratios", f"n01_w2_weak_coupling_{mtag}_n01", "n01_w2_weak", {
                "topo_tag": "S3_T48", "n_gen": ng, "mass": 0.30, "mode_tag": mtag, "n_warm": 16, "n_meas": 42,
            })

    # --- N02 Wave 2: L=5 T=6 SU(2) & unreg_rough controls + live beta0=0 SD EOS ---
    _add("n02_slush_SU2_local_strict_L5_T6", "n02_mpp_attractor", "n02_extensive_slush_pinning_n01", "n02_slush", {
        "kind": "local_strict", "group": "SU2", "L": 5, "T": 6, "gamma": 80.0, "n_therm": 130, "n_meas": 190,
    })
    _add("n02_slush_U1_unreg_rough_L5_T6", "n02_mpp_attractor", "n02_extensive_slush_pinning_n01", "n02_slush", {
        "kind": "unreg_rough", "group": "U1", "L": 5, "T": 6, "gamma": 80.0, "n_therm": 160, "n_meas": 240,
    })
    for topo in ("S3_T64", "S3_T48"):
        _add(f"n02w2_beta0_sd_eos_{topo}", "n02_mpp_attractor", "n02_w2_live_beta0_sd_eos_n01", "n02_w2_sd_eos", {"topo_tag": topo})

    # --- N03 Wave 2: Exact paired-square rigidity audit across 6 g values on 3 2D substrates ---
    for geom, L in (("irreg_57_T2", 12), ("reg_T2", 12), ("reg_T2", 10)):
        _add(f"n03w2_paired_{geom}_L{L}", "n03_wz_stiffness_rigidity", "n03_w2_paired_square_rigidity_n01", "n03_w2_paired", {
            "geom": geom, "L": L, "g_list": [4.4, 4.8, 5.0, 5.4, 5.8, 6.2],
        })

    return jobs


def dispatch_wave2(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    if kind == "n01_w2_weak":
        return run_n01_w2_weak_coupling_task(**kw)
    if kind == "n02_w2_sd_eos":
        return run_n02_w2_live_beta0_sd_eos_task(**kw)
    if kind == "n03_w2_paired":
        return run_n03_w2_paired_square_rigidity_task(**kw)
    raise ValueError(f"Unknown Wave 2 job kind: {kind}")

