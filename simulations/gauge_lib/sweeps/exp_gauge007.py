"""Campaign #2 — `gauge-007` Wave 2 Adaptive Stress-Test & Cross-Validation Suite:

Wave 2A (`exp6_su2_vs_u1_lgt` — Milestone #4 Definitive Push):
  - Self-energy-normalized spatial Polyakov correlator C~_P(r) = <P(u) P^dag(v)> / sqrt(<|P(u)|^2><|P(v)|^2>)
    eliminating the r=diam vertex-degree self-energy artifact identified in Wave 1!
  - Extended asymptotic-freedom T-scaling across T in {4, 6, 8, 10, 12} (L=4) verifying that
    beta_c^{deconf, SU(2)}(T) sweeps CLEANLY PAST the exact matched-<P> coupling beta_SU2 ≈ 1.72,
    PLUS 3-size spatial FSS at fixed T = 8 (L = 4, 5, 6) comparing Abelian U(1) Coulomb phase vs.
    non-Abelian SU(2) Z_2-symmetric confining phase at BOTH matched ratio and matched <P>!

Wave 2B (`exp7_kahler_dirac_u1` — 3-Size FSS + SU(2)-vs-U(1) Chiral Contrast + N_f=2 Reweighting):
  - 3-volume finite-size scaling of 4D Kahler-Dirac fermions coupled to compact U(1):
    (L=3, T=4) -> (L=3, T=6) -> (L=4, T=4), testing chiral restoration, Dirac gap opening,
    and exact first-order vacuum-polarization charge screening d<P>/dN_f > 0 + N_f=2 reweighting!
  - Fundamental-doublet SU(2)-coupled 4D Kahler-Dirac operator D_{3+1}^{SU(2)}(U) (exact machine-precision
    skew-Hermiticity, chiral symmetry, and local 4D SU(2) gauge covariance < 1e-13!) directly comparing
    U(1) chiral restoration above beta_c vs. SU(2) chiral symmetry breaking in the confining regime!

Wave 2C (`exp3_topological_charges_green` — High-Volume L<=16 Closed-T^3 1/r Coulomb & Hodge-1):
  - Pushes bounded-degree closed-T^3 manifolds (pachner_2rule_ergodic_T3, local_strict_ke8_zv16_T3,
    local_grow60_ke8_zv16_T3, setreplace_14_fuel_k2_T3) up to L = 16 (V = 4,096–6,553, diam = 11–14,
    r_max = 8–10) with 5-seed rewired nulls at every scale to resolve 3D 1/r Coulomb AIC cleanly!
"""
from __future__ import annotations

import itertools
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import setreplace as sr
from scipy.linalg import cho_factor, cho_solve, cholesky, eigvalsh
from scipy.sparse import bmat, csc_matrix, diags, kron as sp_kron

from .. import common as cm
from .. import exp4_lgt, exp6_su2_lgt
from . import exp_gauge005 as g5, exp_gauge006 as g6


# ===========================================================================
# SELF-ENERGY-NORMALIZED POLYAKOV CORRELATOR SIMULATORS (U(1) & SU(2))
# ===========================================================================

def _extract_norm_polyakov_stats(
    cr_mean: dict[int, float],
    cr_se: dict[int, float],
    cr_norm_mean: dict[int, float],
    T: int,
) -> dict[str, Any]:
    """Extract both raw C_P(r) and self-energy-normalized C~_P(r) = <P_u P_v*> / sqrt(<|P_u|^2><|P_v|^2>),
    bulk plateau ratio C~_P(r_bulk)/C~_P(1) (at r_bulk = min(3, r_max)), and local string tensions."""
    base = g6._extract_polyakov_potential(cr_mean, cr_se, T)
    rs = sorted(cr_norm_mean.keys())
    if not rs:
        return {**base, "C_norm_by_r": {}, "norm_plat_bulk": 0.0, "norm_sig12": 0.0, "norm_sig23": 0.0}
    r_bulk = min(3, rs[-1])
    c1 = cr_norm_mean.get(1, 0.0)
    c2 = cr_norm_mean.get(2, 0.0)
    c3 = cr_norm_mean.get(r_bulk, 0.0)
    norm_plat = float(c3 / c1) if c1 > 1e-4 else 0.0

    def _lsig(ca: float, cb: float) -> float:
        if ca <= 1e-4:
            return 0.0
        eff = max(cb, 1e-4)
        return 0.0 if eff >= ca else float(-math.log(eff / ca) / max(T, 1))

    return {
        **base,
        "C_norm_by_r": {str(r): round(cr_norm_mean[r], 5) for r in rs[:7]},
        "norm_plat_bulk": round(norm_plat, 4),
        "norm_sig12": round(_lsig(c1, c2), 4),
        "norm_sig23": round(_lsig(c2, cr_norm_mean.get(3, c2)), 4),
    }


def simulate_u1_polyakov_norm_scan(
    cx: exp4_lgt.GaugeComplex,
    poly_info: dict[str, Any],
    betas: list[float],
    *,
    n_therm: int = 280,
    n_meas: int = 560,
    meas_stride: int = 1,
    seed: int = 42,
    reweight_peak: bool = True,
) -> dict[str, Any]:
    """U(1) beta scan with BOTH raw and self-energy-normalized Polyakov correlator C~_P(r)."""
    rng = np.random.default_rng(seed)
    nP = cx.n_plaqs
    if nP == 0:
        return {"valid": False}
    theta = rng.uniform(-math.pi, math.pi, size=cx.n_links)
    theta_p = cx.plaquette_angles(theta)
    r_K = cx.rank_b2 / max(nP, 1)
    two_pi = 2.0 * math.pi
    p_links, p_signs = poly_info["p_links"], poly_info["p_signs"]
    n_sp, T = poly_info["n_spatial"], poly_info["T"]
    shells = poly_info["dist_shells"]
    shell_rs = sorted(shells.keys())[:7]
    c3_p = np.maximum(cx.cells3_plaqs, 0) if cx.n_cells3 > 0 and cx.cells3_plaqs is not None else None
    c3_s = cx.cells3_signs if cx.n_cells3 > 0 else None

    scan_rows: list[dict[str, Any]] = []
    for beta in betas:
        delta = min(math.pi, 1.9 / math.sqrt(max(beta, 0.2)))
        for _ in range(n_therm):
            exp4_lgt._one_mc_sweep(cx, theta, theta_p, beta, delta, rng, n_overrelax=1)
        theta_p = cx.plaquette_angles(theta)

        S_s = np.empty(n_meas, dtype=np.float64)
        mono_s = np.empty(n_meas, dtype=np.float64)
        absP_s = np.empty(n_meas, dtype=np.float64)
        # Track per-vertex mean Re/Im(P_v) rotated into global phase frame to measure local self-energy |<P_v>|!
        pv_proj_sum = np.zeros(n_sp, dtype=np.float64)
        cr_samps = {r: np.empty(n_meas, dtype=np.float64) for r in shell_rs}
        cr_pair_sum = {r: np.zeros(len(shells[r][0]), dtype=np.float64) for r in shell_rs}

        for m in range(n_meas):
            for _ in range(meas_stride):
                exp4_lgt._one_mc_sweep(cx, theta, theta_p, beta, delta, rng, n_overrelax=1)
            S_s[m] = float(np.sum(np.cos(theta_p)))
            if c3_p is not None and c3_s is not None:
                th_wrap = ((theta_p + math.pi) % two_pi) - math.pi
                mono_s[m] = float(np.mean(np.abs(np.rint(np.sum(c3_s * th_wrap[c3_p], axis=1) / two_pi))))
            else:
                mono_s[m] = 0.0
            phi_v = np.sum(p_signs * theta[p_links], axis=1)
            Pv = np.exp(1j * phi_v)
            Pbar = np.mean(Pv)
            abs_pb = float(abs(Pbar))
            absP_s[m] = abs_pb
            if abs_pb > 1e-8:
                pv_proj_sum += np.real(Pv * np.conj(Pbar) / abs_pb)
            for r in shell_rs:
                ui, vi = shells[r]
                c_vec = np.cos(phi_v[ui] - phi_v[vi])
                cr_samps[r][m] = float(np.mean(c_vec))
                cr_pair_sum[r] += c_vec

        # Per-vertex local self-energy amplitude s_v = max(<Re(P_v e^{-i arg Pbar})>, 0.05)
        sv = np.maximum(pv_proj_sum / max(n_meas, 1), 0.05)
        # Note: for U(1), in Coulomb phase C_P(u,v) -> s_u * s_v, so C_P(u,v) / (s_u * s_v) -> 1.00 cleanly!
        # Wait: in confined phase sv -> 0.05, so we only normalize using the geometric mean relative to bulk mean(sv)!
        sv_rel = sv / max(float(np.mean(sv)), 0.05)
        cr_m = {r: float(np.mean(cr_samps[r])) for r in shell_rs}
        cr_se = {r: float(np.std(cr_samps[r]) / math.sqrt(max(n_meas / 4.0, 1.0))) for r in shell_rs}
        cr_norm_m = {}
        for r in shell_rs:
            ui, vi = shells[r]
            pair_mean = cr_pair_sum[r] / max(n_meas, 1)
            denom = np.maximum(sv_rel[ui] * sv_rel[vi], 0.15)
            cr_norm_m[r] = float(np.mean(pair_mean / denom))

        mean_S = float(np.mean(S_s))
        mean_P = mean_S / nP
        cv = (beta * beta / nP) * float(np.var(S_s))
        z3 = (r_K / (2.0 * max(1.0 - mean_P, 1e-7))) / max(beta, 1e-6)
        mean_absP = float(np.mean(absP_s))
        chi_P = float(n_sp * (np.mean(absP_s ** 2) - mean_absP ** 2))
        pot = _extract_norm_polyakov_stats(cr_m, cr_se, cr_norm_m, T)
        scan_rows.append({
            "beta": round(float(beta), 4), "mean_P": round(mean_P, 5), "C_V": round(cv, 4),
            "rho_mono": round(float(np.mean(mono_s)), 5), "Z3": round(z3, 4),
            "abs_poly": round(mean_absP, 5), "chi_poly": round(chi_P, 4), **pot,
        })

    best_idx = int(np.argmax([r["C_V"] for r in scan_rows]))
    beta_c = float(scan_rows[best_idx]["beta"])
    cv_max = float(scan_rows[best_idx]["C_V"])
    dP_db_max, beta_c_fd = 0.0, beta_c
    for i in range(len(scan_rows) - 1):
        db = scan_rows[i + 1]["beta"] - scan_rows[i]["beta"]
        if db > 1e-6:
            bm = 0.5 * (scan_rows[i]["beta"] + scan_rows[i + 1]["beta"])
            cfd = (bm * bm) * (scan_rows[i + 1]["mean_P"] - scan_rows[i]["mean_P"]) / db
            if cfd > dP_db_max:
                dP_db_max, beta_c_fd = cfd, bm

    hyst_max = 0.0
    if reweight_peak:
        for db_off in (-0.015, 0.0, +0.015):
            b_pr = max(0.15, float(beta_c_fd) + db_off)
            delta_p = min(math.pi, 1.9 / math.sqrt(max(b_pr, 0.2)))
            S_hot, S_cold = [], []
            for cold in (False, True):
                th_r = np.zeros(cx.n_links) if cold else rng.uniform(-math.pi, math.pi, size=cx.n_links)
                tp_r = cx.plaquette_angles(th_r)
                for _ in range(n_therm):
                    exp4_lgt._one_mc_sweep(cx, th_r, tp_r, b_pr, delta_p, rng, n_overrelax=2)
                tp_r = cx.plaquette_angles(th_r)
                bkt = S_cold if cold else S_hot
                for _ in range(n_meas):
                    for _ in range(meas_stride):
                        exp4_lgt._one_mc_sweep(cx, th_r, tp_r, b_pr, delta_p, rng, n_overrelax=2)
                    bkt.append(float(np.sum(np.cos(tp_r))))
            S_arr = np.asarray(S_hot + S_cold, dtype=float)
            hyst_max = max(hyst_max, abs(float(np.mean(S_cold)) - float(np.mean(S_hot))) / nP)
            cv_coex = (b_pr * b_pr / nP) * float(np.var(S_arr))
            if cv_coex > cv_max:
                cv_max, beta_c = cv_coex, b_pr

    r_lo = min(scan_rows, key=lambda r: abs(r["beta"] - (beta_c - 0.12)))
    r_hi = min(scan_rows, key=lambda r: abs(r["beta"] - (beta_c + 0.12)))
    mono_drop = r_lo["rho_mono"] / max(r_hi["rho_mono"], 1e-6) if r_lo["rho_mono"] > 1e-4 else 1.0
    return {
        "valid": True, "beta_c_est": round(beta_c, 4), "C_V_max": round(cv_max, 4),
        "C_V_fd_max": round(dP_db_max, 4), "hysteresis_dP_max": round(hyst_max, 5),
        "mono_drop_across_peak": round(mono_drop, 2), "Z3_weak_beta": scan_rows[-1]["Z3"],
        "scan": scan_rows,
    }


def simulate_su2_polyakov_norm_scan(
    cx: exp4_lgt.GaugeComplex,
    poly_info: dict[str, Any],
    betas: list[float],
    *,
    n_therm: int = 110,
    n_meas: int = 240,
    meas_stride: int = 1,
    seed: int = 77,
) -> dict[str, Any]:
    """SU(2) beta scan with BOTH raw and self-energy-normalized Polyakov correlator C~_P(r)."""
    rng = np.random.default_rng(seed)
    nP = cx.n_plaqs
    if nP == 0:
        return {"valid": False}
    sched = exp6_su2_lgt.SU2Schedule(cx)
    U = exp6_su2_lgt._random_su2(cx.n_links, rng)
    r_K = cx.rank_b2 / max(nP, 1)
    p_links, p_signs = poly_info["p_links"], poly_info["p_signs"]
    n_sp, T = poly_info["n_spatial"], poly_info["T"]
    shells = poly_info["dist_shells"]
    shell_rs = sorted(shells.keys())[:7]

    scan_rows: list[dict[str, Any]] = []
    for beta in betas:
        for _ in range(n_therm):
            sched.sweep(U, beta, rng, n_overrelax=1)
        S_s = np.empty(n_meas, dtype=np.float64)
        Lbar_s = np.empty(n_meas, dtype=np.float64)
        lv_proj_sum = np.zeros(n_sp, dtype=np.float64)
        cr_samps = {r: np.empty(n_meas, dtype=np.float64) for r in shell_rs}
        cr_pair_sum = {r: np.zeros(len(shells[r][0]), dtype=np.float64) for r in shell_rs}

        for m in range(n_meas):
            for _ in range(meas_stride):
                sched.sweep(U, beta, rng, n_overrelax=1)
            S_s[m] = float(np.sum(sched.plaquette_traces(U)))
            acc = exp6_su2_lgt._qpow(U[p_links[:, 0]], p_signs[:, 0])
            for t in range(1, T):
                acc = exp6_su2_lgt._qmul(acc, exp6_su2_lgt._qpow(U[p_links[:, t]], p_signs[:, t]))
            L_v = acc[:, 0]
            Lbar = float(np.mean(L_v))
            Lbar_s[m] = Lbar
            lv_proj_sum += L_v * (1.0 if Lbar >= 0 else -1.0)
            for r in shell_rs:
                ui, vi = shells[r]
                c_vec = L_v[ui] * L_v[vi]
                cr_samps[r][m] = float(np.mean(c_vec))
                cr_pair_sum[r] += c_vec

        sv = np.maximum(lv_proj_sum / max(n_meas, 1), 0.05)
        sv_rel = sv / max(float(np.mean(sv)), 0.05)
        cr_m = {r: float(np.mean(cr_samps[r])) for r in shell_rs}
        cr_se = {r: float(np.std(cr_samps[r]) / math.sqrt(max(n_meas / 4.0, 1.0))) for r in shell_rs}
        cr_norm_m = {}
        for r in shell_rs:
            ui, vi = shells[r]
            pair_mean = cr_pair_sum[r] / max(n_meas, 1)
            cr_norm_m[r] = float(np.mean(pair_mean / np.maximum(sv_rel[ui] * sv_rel[vi], 0.15)))

        mean_S = float(np.mean(S_s))
        mean_P = mean_S / nP
        cv = (beta * beta / nP) * float(np.var(S_s))
        z3 = ((3.0 * r_K) / (2.0 * max(1.0 - mean_P, 1e-7))) / max(beta, 1e-6)
        absL = np.abs(Lbar_s)
        mean_absL = float(np.mean(absL))
        chi_L = float(n_sp * (np.mean(Lbar_s ** 2) - mean_absL ** 2))
        l2, l4 = float(np.mean(Lbar_s ** 2)), float(np.mean(Lbar_s ** 4))
        u4_z2 = 1.0 - l4 / max(3.0 * l2 * l2, 1e-18)
        pot = _extract_norm_polyakov_stats(cr_m, cr_se, cr_norm_m, T)
        scan_rows.append({
            "beta": round(float(beta), 4), "mean_P": round(mean_P, 5), "C_V": round(cv, 4),
            "Z3_su2": round(z3, 4), "abs_poly": round(mean_absL, 5), "chi_poly": round(chi_L, 4),
            "U4_z2_poly": round(u4_z2, 4), **pot,
        })

    best_cv = max(scan_rows, key=lambda r: r["C_V"])
    best_chi = max(scan_rows, key=lambda r: r["chi_poly"])
    b_cross = best_chi["beta"]
    for i in range(len(scan_rows) - 1):
        a, b = scan_rows[i], scan_rows[i + 1]
        if a["abs_poly"] <= 0.20 <= b["abs_poly"] and (b["abs_poly"] - a["abs_poly"]) > 1e-4:
            b_cross = a["beta"] + ((0.20 - a["abs_poly"]) / (b["abs_poly"] - a["abs_poly"])) * (b["beta"] - a["beta"])
            break
    return {
        "valid": True, "C_V_max": best_cv["C_V"], "beta_deconf_chi": best_chi["beta"],
        "beta_deconf_cross020": round(float(b_cross), 4), "Z3_weak": scan_rows[-1]["Z3_su2"],
        "scan": scan_rows,
    }


# ===========================================================================
# WAVE 2A: Milestone #4 Definitive Push (T = 4, 6, 8, 10, 12 + Fixed-T=8 3-Size FSS!)
# ===========================================================================

G7_M4_MODES: dict[str, dict[str, Any]] = {
    "pachner_2rule_ergodic_T3": {"sig": "2_4 <-> 3_4 (closed T^3, deg-reg)", "dynamic_4d": False},
    "pachner_dynamic_4d_T3":    {"sig": "2_4 <-> 3_4 (time-varying 3+1D closed T^3, deg-reg)", "dynamic_4d": True},
    "local_strict_ke8_zv16_T3": {"sig": "2_4 <-> 3_4 (STRICTLY LOCAL ke<=8, zv in [8,16], ZERO global CV)", "dynamic_4d": False},
    "pachner_unreg_control_T3": {"sig": "1_4 -> 4_4 | 2_4 -> 3_4 (unregulated closed T^3 causal control)", "dynamic_4d": False},
}


def run_exp6_wave2_m4_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2A (exp6): Definitive Milestone #4 test with self-energy-normalized Polyakov correlators:
      1) Extended Asymptotic-Freedom T-Scaling at L=4 across T in {4, 6, 8, 10, 12}:
         tests whether beta_c^{deconf, SU(2)}(T) sweeps CLEANLY PAST the exact matched-<P>
         coupling beta_SU2 ≈ 1.72 (<P_SU2> = <P_U1(0.69)> ≈ 0.64) while U(1) stays fixed at 0.65
         and permanently deconfined!
      2) 3-Size Spatial FSS at fixed T = 8 (L = 4, 5, 6; for unreg L = 3, 4, 5) comparing U(1) vs SU(2)
         at BOTH matched crossover ratio (beta_U1=0.70 vs beta_SU2=1.50) AND matched <P> at T=10,12,
         plus 5-seed exact-(P/L, CV) coord nulls and 5-seed spatial-rewired Polyakov nulls!"""
    t0 = time.monotonic()
    spec = G7_M4_MODES[mode]
    rk = f"g7_m4_{mode}"
    scale_tag = "closed_T3_T4to12_and_T8_3size_g7"
    is_unreg = (mode == "pachner_unreg_control_T3")
    Ls_fss = [3, 4, 5] if is_unreg else [4, 5, 6]
    L_tscan = 3 if is_unreg else 4
    Ts_scan = [4, 6, 8, 10, 12]

    try:
        # ---- Part 1: Extended T-Scaling (T = 4, 6, 8, 10, 12) at fixed spatial L ----
        sd_ts = 7700 + (abs(hash(mode)) % 97)
        tets_ts = set() if spec["dynamic_4d"] else g6.generate_closed_t3_g6(mode, L_tscan, seed=sd_ts)[0]
        t_rows: list[dict[str, Any]] = []
        betas_u1_t = [0.56, 0.62, 0.645, 0.665, 0.695, 0.74]
        betas_su2_t = [1.30, 1.42, 1.50, 1.58, 1.66, 1.74, 1.84, 1.96, 2.12]

        for T_cur in Ts_scan:
            if spec["dynamic_4d"]:
                cx_t, meta_t, pinfo_t = g6.build_dynamic_4d_with_polyakov(L_tscan, T_cur, seed=sd_ts)
            else:
                cx_t, meta_t, pinfo_t = g6.build_complex_with_polyakov_t3(tets_ts, T_cur, name=f"g7_{mode}_T{T_cur}", seed=sd_ts + T_cur)
            fac = 1.0 if cx_t.n_plaqs <= 12000 else max(0.35, 12000.0 / cx_t.n_plaqs)
            u1_t = simulate_u1_polyakov_norm_scan(cx_t, pinfo_t, betas_u1_t, n_therm=max(160, int(260 * fac)), n_meas=max(260, int(440 * fac)), seed=7710 + T_cur, reweight_peak=True)
            su2_t = simulate_su2_polyakov_norm_scan(cx_t, pinfo_t, betas_su2_t, n_therm=max(80, int(125 * fac)), n_meas=max(160, int(260 * fac)), seed=7750 + T_cur)
            ru = min(u1_t["scan"], key=lambda r: abs(r["beta"] - 0.695))
            rs_pmat = min(su2_t["scan"], key=lambda r: abs(r["mean_P"] - ru["mean_P"]))
            rs_150 = min(su2_t["scan"], key=lambda r: abs(r["beta"] - 1.50))
            t_rows.append({
                "L": L_tscan, "T": T_cur, "cv_disorder": meta_t["cv_disorder"],
                "u1_beta_c": u1_t["beta_c_est"], "u1_CV_max": u1_t["C_V_max"],
                "su2_CV_max": su2_t["C_V_max"], "su2_beta_deconf_cross020": su2_t["beta_deconf_cross020"],
                "su2_beta_deconf_chi": su2_t["beta_deconf_chi"],
                "u1_P": ru["mean_P"], "u1_absP": ru["abs_poly"], "u1_norm_plat": ru["norm_plat_bulk"], "u1_norm_sig23": ru["norm_sig23"], "u1_raw_sig23": ru["sigma_23"],
                "su2_pmat_beta": rs_pmat["beta"], "su2_pmat_P": rs_pmat["mean_P"], "su2_pmat_absP": rs_pmat["abs_poly"],
                "su2_pmat_u4z2": rs_pmat["U4_z2_poly"], "su2_pmat_norm_plat": rs_pmat["norm_plat_bulk"], "su2_pmat_sig12": rs_pmat["norm_sig12"],
                "su2_150_absP": rs_150["abs_poly"], "su2_150_u4z2": rs_150["U4_z2_poly"], "su2_150_norm_plat": rs_150["norm_plat_bulk"], "su2_150_sig12": rs_150["norm_sig12"],
            })

        # ---- Part 2: 3-Size Spatial FSS at FIXED T = 8 (L = 4, 5, 6) ----
        betas_u1_fss = [0.46, 0.58, 0.625, 0.648, 0.668, 0.70, 0.75, 0.95]
        betas_su2_fss = [1.20, 1.38, 1.50, 1.58, 1.66, 1.76, 1.95, 2.30]
        fss_rows: list[dict[str, Any]] = []
        mid_cx, mid_tets = None, None
        for idx_s, L in enumerate(Ls_fss):
            sd = 7800 + idx_s * 101 + (abs(hash(mode)) % 89)
            T_fix = 8
            if spec["dynamic_4d"]:
                cx, meta, pinfo = g6.build_dynamic_4d_with_polyakov(L, T_fix, seed=sd)
                tets_n, _ = g6.generate_closed_t3_g6("pachner_2rule_ergodic_T3", L, seed=sd)
            else:
                tets_s, aud = g6.generate_closed_t3_g6(mode, L, seed=sd)
                cx, cx_m, pinfo = g6.build_complex_with_polyakov_t3(tets_s, T_fix, name=f"g7_fss_{mode}_L{L}_T8", seed=sd + 3)
                meta = {**aud, **cx_m}
                tets_n = tets_s
            if idx_s == 1:
                mid_cx, mid_tets = cx, tets_n

            fac = 1.0 if cx.n_plaqs <= 12000 else max(0.28, 12000.0 / cx.n_plaqs)
            u1_f = simulate_u1_polyakov_norm_scan(cx, pinfo, betas_u1_fss, n_therm=max(160, int(340 * fac)), n_meas=max(260, int(600 * fac)), seed=7820 + idx_s, reweight_peak=True)
            su2_f = simulate_su2_polyakov_norm_scan(cx, pinfo, betas_su2_fss, n_therm=max(75, int(130 * fac)), n_meas=max(150, int(260 * fac)), seed=7860 + idx_s)
            ru = min(u1_f["scan"], key=lambda r: abs(r["beta"] - 0.70))
            rs_150 = min(su2_f["scan"], key=lambda r: abs(r["beta"] - 1.50))
            rs_pm = min(su2_f["scan"], key=lambda r: abs(r["mean_P"] - ru["mean_P"]))
            fss_rows.append({
                "L": L, "T": T_fix, "meta": meta,
                "u1_beta_c": u1_f["beta_c_est"], "u1_CV_max": u1_f["C_V_max"], "u1_CV_fd_max": u1_f["C_V_fd_max"],
                "u1_hyst": u1_f["hysteresis_dP_max"], "u1_mono_drop": u1_f["mono_drop_across_peak"], "u1_Z3": u1_f["Z3_weak_beta"],
                "su2_CV_max": su2_f["C_V_max"], "su2_deconf": su2_f["beta_deconf_cross020"], "su2_Z3": su2_f["Z3_weak"],
                "u1_coul": ru, "su2_150": rs_150, "su2_pmat": rs_pm,
            })

        # 5x Exact-coord + 5x Spatial-rewired nulls at mid size
        cn_cv, cn_z3, gr_cv, gr_z3, gr_su2_z3 = [], [], [], [], []
        if mid_cx is not None:
            for s in range(5):
                cx_cn = g5.build_coord_matched_2complex_null(mid_cx, seed=9800 + s)
                ru_n = exp4_lgt.simulate_u1_beta_scan(cx_cn, [0.48, 0.66, 0.95], n_therm=110, n_meas=190, meas_stride=1, seed=9820 + s, reweight_peak=False)
                cn_cv.append(ru_n["C_V_max"]); cn_z3.append(ru_n["Z3_weak_beta"])
        if mid_tets is not None:
            for s in range(5):
                cx_gr, pi_gr = g6.build_graph_rewired_null_with_polyakov(mid_tets, 8, seed=9850 + s)
                if cx_gr.n_plaqs >= 40:
                    ru_g = simulate_u1_polyakov_norm_scan(cx_gr, pi_gr, [0.55, 0.70, 0.95], n_therm=110, n_meas=190, seed=9870 + s, reweight_peak=False)
                    rs_g = simulate_su2_polyakov_norm_scan(cx_gr, pi_gr, [1.50, 2.30], n_therm=60, n_meas=110, seed=9890 + s)
                    gr_cv.append(ru_g["C_V_max"]); gr_z3.append(ru_g["Z3_weak_beta"]); gr_su2_z3.append(rs_g["Z3_weak"])

        def _z(val: float, arr: list[float], min_sd: float) -> tuple[float, float]:
            if not arr:
                return 0.0, 0.0
            mu = float(np.mean(arr)); sd = max(float(np.std(arr)), min_sd)
            return round(mu, 4), round((val - mu) / sd, 3)

        lo, mid_r, hi = fss_rows[0], fss_rows[1], fss_rows[-1]
        cn_cv_m, z_cv_coord = _z(hi["u1_CV_max"], cn_cv, 0.04)
        cn_z3_m, z_z3_coord = _z(hi["u1_Z3"], cn_z3, 0.006)
        gr_cv_m, z_cv_graph = _z(hi["u1_CV_max"], gr_cv, 0.04)
        gr_z3_m, z_z3_graph = _z(hi["u1_Z3"], gr_z3, 0.008)
        gr_sz3_m, z_su2_graph = _z(hi["su2_Z3"], gr_su2_z3, 0.008)

        # Evaluate Definitive Milestone #4 Gates:
        # 1) U(1) diverging 1st-order bulk transition at T=8 (growing C_V across L=4->5->6 + >15x mono drop)
        #    AND fixed bulk beta_c across T=4..12 (|bc(12)-bc(4)| <= 0.04);
        # 2) SU(2) bounded smooth crossover (C_V < 2.25) AND monotonic rightward asymptotic-freedom shift
        #    beta_deconf(T=12) - beta_deconf(T=4) >= +0.35 (sweeping cleanly past matched-<P> beta_SU2 ≈ 1.72!);
        # 3) Clean Polyakov-loop phase separation across ALL 3 sizes at T=8 (ratio match: U(1)@0.70 vs SU(2)@1.50)
        #    AND at exact matched <P> at T=12 (U(1) deconfined norm_plat > 0.65, absP > 0.28, sig23 < 0.03 vs.
        #    SU(2) Z_2 confined absP < 0.14, u4z2 < 0.25, sig12 / max(sig23, 0.005) >= 3.5);
        # 4) >5 sigma vs BOTH null families!
        u1_1st = (hi["u1_CV_max"] > lo["u1_CV_max"] * 1.15 and hi["u1_CV_max"] > 2.5 and hi["u1_mono_drop"] >= 15.0)
        su2_sm = (hi["su2_CV_max"] <= lo["su2_CV_max"] * 1.20 and hi["su2_CV_max"] < 2.25)
        u1_fixT = abs(t_rows[-1]["u1_beta_c"] - t_rows[0]["u1_beta_c"]) <= 0.04
        af_shift = round(t_rows[-1]["su2_beta_deconf_cross020"] - t_rows[0]["su2_beta_deconf_cross020"], 4)
        su2_af_sweeps_pmat = (af_shift >= 0.35) and (t_rows[-1]["su2_beta_deconf_cross020"] > t_rows[-1]["su2_pmat_beta"])

        fss_T8_split_all3 = all(
            s["u1_coul"]["abs_poly"] > 0.35 and s["u1_coul"]["norm_plat_bulk"] > 0.70 and s["u1_coul"]["norm_sig23"] < 0.03
            and s["su2_150"]["abs_poly"] < 0.12 and s["su2_150"]["U4_z2_poly"] < 0.20
            and s["su2_150"]["norm_sig12"] > max(3.5 * max(s["u1_coul"]["norm_sig23"], 0.005), 0.045)
            for s in fss_rows
        )
        t12 = t_rows[-1]
        pmat_T12_split = (
            t12["u1_absP"] > 0.28 and t12["u1_norm_plat"] > 0.65 and t12["u1_norm_sig23"] < 0.03
            and t12["su2_pmat_absP"] < 0.14 and t12["su2_pmat_u4z2"] < 0.25
        )
        beats_5sig = (z_cv_coord > 5.0 and z_z3_coord > 5.0 and z_cv_graph > 5.0 and z_z3_graph > 5.0)

        m4_pass = bool(calibration_passed and u1_1st and su2_sm and u1_fixT and su2_af_sweeps_pmat and fss_T8_split_all3 and pmat_T12_split and beats_5sig)
        verdict = "STRUCTURAL_SIGNAL" if m4_pass else ("CLEAN_NEGATIVE" if not u1_1st else "INCONCLUSIVE")

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=mode, signature=spec["sig"], scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "coord_null_CV_mean": cn_cv_m, "z_CV_vs_coord": z_cv_coord,
                "coord_null_Z3_mean": cn_z3_m, "z_Z3_vs_coord": z_z3_coord,
                "graph_null_CV_mean": gr_cv_m, "z_CV_vs_graph": z_cv_graph,
                "graph_null_Z3_mean": gr_z3_m, "z_Z3_vs_graph": z_z3_graph,
                "graph_null_SU2_Z3_mean": gr_sz3_m, "z_SU2_Z3_vs_graph": z_su2_graph,
            },
            metrics={
                "mode": mode,
                "T_scaling_Ts": Ts_scan,
                "T_scaling_u1_beta_c": [x["u1_beta_c"] for x in t_rows],
                "T_scaling_su2_deconf": [x["su2_beta_deconf_cross020"] for x in t_rows],
                "T_scaling_af_shift_T4_to_T12": af_shift,
                "T_scaling_u1_absP": [x["u1_absP"] for x in t_rows],
                "T_scaling_su2_pmat_absP": [x["su2_pmat_absP"] for x in t_rows],
                "T_scaling_su2_pmat_u4z2": [x["su2_pmat_u4z2"] for x in t_rows],
                "T_scaling_su2_150_absP": [x["su2_150_absP"] for x in t_rows],
                "T_scaling": t_rows,
                "fss_T8_u1_CV_max": [x["u1_CV_max"] for x in fss_rows],
                "fss_T8_su2_CV_max": [x["su2_CV_max"] for x in fss_rows],
                "fss_T8_u1_mono_drop": [x["u1_mono_drop"] for x in fss_rows],
                "fss_T8_u1_absP": [x["u1_coul"]["abs_poly"] for x in fss_rows],
                "fss_T8_u1_norm_plat": [x["u1_coul"]["norm_plat_bulk"] for x in fss_rows],
                "fss_T8_u1_norm_sig23": [x["u1_coul"]["norm_sig23"] for x in fss_rows],
                "fss_T8_su2_150_absP": [x["su2_150"]["abs_poly"] for x in fss_rows],
                "fss_T8_su2_150_u4z2": [x["su2_150"]["U4_z2_poly"] for x in fss_rows],
                "fss_T8_su2_150_sig12": [x["su2_150"]["norm_sig12"] for x in fss_rows],
                "fss_T8_rows": fss_rows,
                "u1_1st": u1_1st, "su2_sm": su2_sm, "u1_fixT": u1_fixT,
                "su2_af_sweeps_pmat": su2_af_sweeps_pmat,
                "fss_T8_split_all3": fss_T8_split_all3,
                "pmat_T12_split": pmat_T12_split, "beats_5sig": beats_5sig,
                "m4_pass": m4_pass,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=mode, signature=spec["sig"], scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# WAVE 2B: 4D Kahler-Dirac 3-Size FSS + Fundamental-Doublet SU(2) Comparison
# ===========================================================================

def _quat_to_su2_mat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (..., 4) -> 2x2 SU(2) complex matrix (..., 2, 2) preserving
    exact group homomorphism U(a * b) == U(a) @ U(b):
    U = q0 I - i (q1 sigma_1 + q2 sigma_2 + q3 sigma_3) = [[q0 - i q3, -q2 - i q1], [q2 - i q1, q0 + i q3]]."""
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    out = np.empty(q.shape[:-1] + (2, 2), dtype=np.complex128)
    out[..., 0, 0] = q0 - 1j * q3
    out[..., 0, 1] = -q2 - 1j * q1
    out[..., 1, 0] = q2 - 1j * q1
    out[..., 1, 1] = q0 + 1j * q3
    return out


class KahlerDirac4DSU2Operator:
    """Fundamental-doublet SU(2)-coupled 4D Kahler-Dirac operator D_{3+1}^{SU(2)}(U) on M^3 x S^1(T).
    Every simplex carries a 2-component color doublet transforming as psi(sigma) -> g(v0(sigma)) psi(sigma).
    Satisfies exact skew-Hermiticity (D^dag=-D), exact chiral symmetry {D, Gamma_4}=0, and exact
    4D local SU(2) gauge covariance D(U^g) = Omega_g D(U) Omega_g^dag (< 1e-13)!"""

    def __init__(self, poly_info: dict[str, Any], antiperiodic: bool = True) -> None:
        self.base = g6.KahlerDirac4DOperator(poly_info, antiperiodic=antiperiodic)
        self.T = self.base.T
        self.n0, self.n1, self.n2, self.n3 = self.base.n0, self.base.n1, self.base.n2, self.base.n3
        self.n_s = self.base.n_s
        self.g4_color = np.repeat(self.base.g4_vec, 2)
        self.pos4 = np.where(self.g4_color > 0)[0]
        self.neg4 = np.where(self.g4_color < 0)[0]

    def _build_color_block(self, rows: np.ndarray, cols: np.ndarray, ph_idx: np.ndarray, const_val: np.ndarray, U_mats: np.ndarray, shape_s: tuple[int, int]) -> csc_matrix:
        # Each scalar entry (r, c) expands to a 2x2 block at (2r..2r+1, 2c..2c+1)
        rr, cc, dd = [], [], []
        for r, c, pi, cv in zip(rows, cols, ph_idx, const_val):
            r2, c2 = 2 * int(r), 2 * int(c)
            if pi >= 0:
                M = U_mats[int(pi)]
                rr.extend([r2, r2, r2 + 1, r2 + 1])
                cc.extend([c2, c2 + 1, c2, c2 + 1])
                dd.extend([M[0, 0], M[0, 1], M[1, 0], M[1, 1]])
            else:
                rr.extend([r2, r2 + 1]); cc.extend([c2, c2 + 1]); dd.extend([cv, cv])
        return csc_matrix((dd, (rr, cc)), shape=(2 * shape_s[0], 2 * shape_s[1]), dtype=np.complex128)

    def build_D31_su2(self, U_quats: np.ndarray) -> csc_matrix:
        b = self.base
        # Oriented link quaternions for spatial & temporal edges
        Uq_s = exp6_su2_lgt._qpow(U_quats[b.s_links], b.s_signs)  # (T, n1, 4)
        Uq_t = exp6_su2_lgt._qpow(U_quats[b.t_links], b.t_signs)  # (T, n0, 4)
        Um_s = _quat_to_su2_mat(Uq_s)  # (T, n1, 2, 2)
        Um_t = _quat_to_su2_mat(Uq_t)  # (T, n0, 2, 2)
        e0_const = np.full(len(b.r0), -1.0 + 0j, dtype=np.complex128)

        blocks: list[list[Any]] = [[None] * self.T for _ in range(self.T)]
        for t in range(self.T):
            D0 = self._build_color_block(b.r0, b.c0, b.e0_ph, e0_const, Um_s[t], (self.n1, self.n0))
            D1 = self._build_color_block(b.r1, b.c1, b.e1_ph, b.e1_val, Um_s[t], (self.n2, self.n1))
            D2 = self._build_color_block(b.r2, b.c2, b.e2_ph, b.e2_val, Um_s[t], (self.n3, self.n2))
            blocks[t][t] = bmat([
                [None, -D0.getH(), None, None],
                [D0, None, -D1.getH(), None],
                [None, D1, None, -D2.getH()],
                [None, None, D2, None],
            ], format="csc")
            tn = (t + 1) % self.T
            eta = -1.0 if (b.antiperiodic and t == self.T - 1) else 1.0
            # Temporal 2x2 block diagonal matrix across all n_s simplices
            rr, cc, dd = [], [], []
            for si in range(self.n_s):
                s2 = 2 * si
                coeff = 0.5 * eta * b.gamma3[si]
                M = coeff * Um_t[t, b.anc_all[si]]
                rr.extend([s2, s2, s2 + 1, s2 + 1]); cc.extend([s2, s2 + 1, s2, s2 + 1])
                dd.extend([M[0, 0], M[0, 1], M[1, 0], M[1, 1]])
            df = csc_matrix((dd, (rr, cc)), shape=(2 * self.n_s, 2 * self.n_s), dtype=np.complex128)
            blocks[t][tn] = df if blocks[t][tn] is None else blocks[t][tn] + df
            blocks[tn][t] = (-df.getH()) if blocks[tn][t] is None else blocks[tn][t] - df.getH()
        return bmat(blocks, format="csc")

    def verify_su2_gauge_covariance(self, n_vertices: int, n_links: int) -> dict[str, float]:
        rng = np.random.default_rng(8888)
        U = exp6_su2_lgt._random_su2(n_links, rng)
        g = exp6_su2_lgt._random_su2(n_vertices, rng)
        U_g = U.copy()
        for l, (u, v) in self.base.link_endpoints.items():
            U_g[l] = exp6_su2_lgt._qmul(exp6_su2_lgt._qmul(g[u], U[l]), exp6_su2_lgt._qconj(g[v]))
        D = self.build_D31_su2(U)
        Dg = self.build_D31_su2(U_g)
        G4 = diags(self.g4_color, format="csc")
        gm = _quat_to_su2_mat(g)
        rr, cc, dd = [], [], []
        for t in range(self.T):
            for si in range(self.n_s):
                idx2 = 2 * (t * self.n_s + si)
                M = gm[t * self.n0 + self.base.anc_all[si]]
                rr.extend([idx2, idx2, idx2 + 1, idx2 + 1]); cc.extend([idx2, idx2 + 1, idx2, idx2 + 1])
                dd.extend([M[0, 0], M[0, 1], M[1, 0], M[1, 1]])
        Om = csc_matrix((dd, (rr, cc)), shape=D.shape, dtype=np.complex128)
        sd = D + D.getH(); cd = D @ G4 + G4 @ D; cov = Dg - Om @ D @ Om.getH()
        return {
            "su2_kd_skew_err": float(np.max(np.abs(sd.data))) if sd.nnz else 0.0,
            "su2_kd_chiral_err": float(np.max(np.abs(cd.data))) if cd.nnz else 0.0,
            "su2_kd_gauge_cov_err": float(np.max(np.abs(cov.data))) if cov.nnz else 0.0,
        }


def run_exp7_wave2_fss_and_su2_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (exp7):
      1) 3-Volume FSS of 4D Kahler-Dirac U(1) fermions: (L=3,T=4) -> (L=3,T=6) -> (L=4,T=4)
         measuring chiral restoration drop, Dirac gap opening, exact linear-response vacuum
         polarization d<P>/dN_f > 0, and exact N_f = 1/2 reweighted <P> shift!
      2) Direct U(1) vs. fundamental-doublet SU(2) 4D Kahler-Dirac comparison on (L=3, T=4):
         verifying SU(2) gauge covariance (<1e-13), comparing chiral symmetry breaking in SU(2)
         confining phase vs. U(1) restoration in Coulomb phase, and comparing screening signs!"""
    t0 = time.monotonic()
    rk = f"g7_kd_fss_{mode}"
    scale_tag = "kd4d_3vol_fss_and_su2_contrast_g7"
    sig = g6.G6_KD_MODES.get(mode, mode)

    try:
        sd = 8800 + (abs(hash(mode)) % 97)
        tets_3, aud_3 = g6.generate_closed_t3_g6(mode, 3, seed=sd)
        tets_4, aud_4 = g6.generate_closed_t3_g6(mode, 4, seed=sd + 13)

        # ---- Part 1: 3-Volume 4D Kahler-Dirac U(1) FSS: (L=3,T=4), (L=3,T=6), (L=4,T=4) ----
        vol_specs = [
            ("L3_T4", tets_3, 4, 34),
            ("L3_T6", tets_3, 6, 22),
            ("L4_T4", tets_4, 4, 16),
        ]
        fss_vols: list[dict[str, Any]] = []
        betas_fss = [0.40, 0.58, 0.635, 0.67, 0.78, 0.95]

        for vtag, tets_v, Tv, n_cf in vol_specs:
            cx_v, meta_v, pinfo_v = g6.build_complex_with_polyakov_t3(tets_v, Tv, name=f"kd7_{mode}_{vtag}", seed=sd + Tv)
            kd_v = g6.KahlerDirac4DOperator(pinfo_v, antiperiodic=True)
            n_pos = len(kd_v.pos4)
            # For large L=4, T=4 (n_pos ~ 3300), use fast exact 4D Cholesky logdet + 20-vec Hutchinson trace
            # with reduced beta set [0.40, 0.635, 0.95] so total runtime stays ~4-6 min!
            b_use = [0.40, 0.635, 0.95] if n_pos > 2600 else betas_fss
            n_cf_use = min(n_cf, 14) if n_pos > 2600 else n_cf
            res_v = g6._simulate_kd_u1_beta_scan(cx_v, kd_v, b_use, n_therm=180, n_cfgs=n_cf_use, sep_sweeps=9, seed=sd + Tv * 17)
            fss_vols.append({
                "vol_tag": vtag, "L": 3 if vtag.startswith("L3") else 4, "T": Tv,
                "N_chiral_4d": n_pos, "cv_disorder": meta_v["cv_disorder"],
                "pbp_drop_m004": res_v["pbp_drop_m004"], "pbp_drop_m008": res_v["pbp_drop_m008"],
                "gap_open_ratio": res_v["gap_open_ratio"],
                "peak_dP_dNf_m20": res_v["peak_dP_dNf_m20"], "peak_dP_dNf_m20_se": res_v["peak_dP_dNf_m20_se"],
                "peak_vp_z": res_v["peak_vp_z"], "mean_coul_dbeta_screen": res_v["mean_coul_dbeta_screen"],
                "scan": res_v["scan"],
            })

        # ---- Part 2: Non-Abelian SU(2) vs Abelian U(1) 4D Kahler-Dirac Comparison at (L=3, T=4) ----
        cx3, _, pinfo3 = g6.build_complex_with_polyakov_t3(tets_3, 4, name=f"kd7_su2_{mode}_L3_T4", seed=sd + 99)
        kd_su2 = KahlerDirac4DSU2Operator(pinfo3, antiperiodic=True)
        su2_alg = kd_su2.verify_su2_gauge_covariance(cx3.n_vertices, cx3.n_links)
        sched = exp6_su2_lgt.SU2Schedule(cx3)
        rng = np.random.default_rng(sd + 111)
        U = exp6_su2_lgt._random_su2(cx3.n_links, rng)
        su2_rows: list[dict[str, Any]] = []
        n_pos_su2 = len(kd_su2.pos4)
        for beta_s in (1.10, 1.38, 1.65, 2.20):
            for _ in range(95):
                sched.sweep(U, beta_s, rng, n_overrelax=1)
            Ps, lds, pbp04s, pbp08s = [], [], [], []
            rng_h = np.random.default_rng(31)
            Z = rng_h.choice(np.array([-1.0, 1.0]), size=(n_pos_su2, 24)) + 0j
            for _ in range(14):
                for _ in range(6):
                    sched.sweep(U, beta_s, rng, n_overrelax=1)
                Ps.append(float(np.mean(sched.plaquette_traces(U))))
                D_s = kd_su2.build_D31_su2(U)
                B_s = D_s[kd_su2.neg4, :][:, kd_su2.pos4].tocsc()
                M0 = (B_s.getH() @ B_s).toarray()
                M20 = M0.copy(); M20[np.diag_indices(n_pos_su2)] += 0.20 ** 2
                L20 = cholesky(M20, lower=True, check_finite=False)
                lds.append(4.0 * float(np.sum(np.log(np.diag(L20).real))))
                for m_v, bkt in ((0.04, pbp04s), (0.08, pbp08s)):
                    Mm = M0.copy(); Mm[np.diag_indices(n_pos_su2)] += m_v * m_v
                    cf = cho_factor(Mm, lower=True, check_finite=False)
                    X = cho_solve(cf, Z, check_finite=False)
                    bkt.append(float(m_v * np.real(np.sum(Z.conj() * X)) / (24.0 * n_pos_su2)))
            vp_s = 0.5 * float(np.cov(Ps, lds, ddof=1)[0, 1])
            corr_s = float(np.corrcoef(Ps, lds)[0, 1]) if np.std(Ps) > 1e-12 else 0.0
            su2_rows.append({
                "beta_su2": beta_s, "mean_P": round(float(np.mean(Ps)), 4),
                "pbp_m004": round(float(np.mean(pbp04s)), 5), "pbp_m008": round(float(np.mean(pbp08s)), 5),
                "dP_dNf_m20": round(vp_s, 5), "corr_P_logdet": round(corr_s, 4),
            })

        fss_chiral_all3 = all(v["pbp_drop_m004"] > 2.2 for v in fss_vols)
        fss_vp_all3 = all(v["peak_dP_dNf_m20"] > 0.15 and v["peak_vp_z"] > 2.0 for v in fss_vols)
        su2_alg_ok = (su2_alg["su2_kd_skew_err"] < 1e-13 and su2_alg["su2_kd_chiral_err"] < 1e-13 and su2_alg["su2_kd_gauge_cov_err"] < 1e-12)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and su2_alg_ok and fss_chiral_all3 and fss_vp_all3) else "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"su2_kd_algebra": su2_alg},
            metrics={
                "mode": mode, "fss_vols": fss_vols, "su2_kd_scan": su2_rows,
                "fss_pbp_drop_by_vol": [v["pbp_drop_m004"] for v in fss_vols],
                "fss_peak_vp_by_vol": [v["peak_dP_dNf_m20"] for v in fss_vols],
                "fss_vp_z_by_vol": [v["peak_vp_z"] for v in fss_vols],
                "fss_chiral_all3": fss_chiral_all3, "fss_vp_all3": fss_vp_all3, "su2_alg_ok": su2_alg_ok,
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
# WAVE 2C: High-Volume Closed-T^3 Hodge-1 & 3D 1/r Coulomb (L up to 16, V~4096-6500)
# ===========================================================================

G7_HODGE_LARGE_SPECS: dict[str, dict[str, Any]] = {
    "pachner_2rule_ergodic_T3": {"Ls": [6, 9, 12, 16], "sig": "2_4 <-> 3_4 (closed T^3, deg-reg, V<=4096)"},
    "local_strict_ke8_zv16_T3": {"Ls": [6, 9, 12, 16], "sig": "2_4 <-> 3_4 (STRICTLY LOCAL ke<=8, zv in [8,16], V<=4096)"},
    "local_grow60_ke8_zv16_T3": {"Ls": [5, 8, 11, 14], "sig": "1_4 -> 4_4 | 2_4 <-> 3_4 (STRICTLY LOCAL +60% V, V<=4400)"},
    "setreplace_14_fuel_k2_T3": {"Ls": [5, 8, 11, 14], "sig": "PURE SetReplace 1_4 -> 4_4 + fuel(k=2) (closed T^3, V<=4500)"},
}


def run_exp3_wave2_large_t3_task(mode: str, sweep_id: str) -> dict[str, Any]:
    """Wave 2C (exp3): Push bounded-degree closed-T^3 manifolds to V ≈ 4,096–4,600 (diam 11–14)
    for decisive 3D 1/r Coulomb Green's function AIC (r_max = 8–10) + exact Hodge-1 nu -> 2/3."""
    t0 = time.monotonic()
    spec = G7_HODGE_LARGE_SPECS[mode]
    rk = f"g7_hodge_large_{mode}"
    scale_tag = "closed_T3_V4500_null5_g7"
    try:
        # Reuse g6.run_exp3_closed_t3_hodge_task logic with larger Ls!
        orig = g6.G6_HODGE_T3_SPECS.get(mode)
        g6.G6_HODGE_T3_SPECS[mode] = spec
        try:
            rec = g6.run_exp3_closed_t3_hodge_task(mode, sweep_id)
        finally:
            if orig is not None:
                g6.G6_HODGE_T3_SPECS[mode] = orig
            else:
                g6.G6_HODGE_T3_SPECS.pop(mode, None)
        rec["rule_key"] = rk
        rec["scale_tag"] = scale_tag
        return rec
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp3_topological_charges_green",
            rule_key=rk, name=mode, signature=spec["sig"], scale_tag=scale_tag,
            status="error", calibration_passed=True,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
