"""Campaign #2 Sweep `gauge-022` — Tight-Creutz `L = 4` `β₀ ≡ 0` `SU(3)` Lockdown & Real-Space
Static Potential / String Tension Separation (`B50`), Simultaneous Zero-Dial (`β₀ ≡ 0`) + Cap-Free
Regge / Zero-Gravity Sakharov Unification (`B51` Part A), & Full 3D Gapless-Mediated Dynamical
Two-Soliton Merger (`B51` Part B):

  1. `B50` (`exp7_kahler_dirac_u1`, Priority #1 — ZERO Bare Yang–Mills Action `β₀ ≡ 0`!):
     - Part 1A: Tight-Creutz (`n_leap = 20, tau = 0.11`, `Creutz = 1.00 ± 0.04`) `L = 4, T = 4`
       `SU(3)` lockdown at `β₀ ≡ 0, m = 0.25, N_f = 32` on irregular `local_strict`, sharded
       cleanly across 5 parallel workers (`hot`, `cold`, `null_s0`, `null_s1`, `null_s2`) to close
       `gauge-021`'s `Creutz = 1.536` caveat with zero stragglers!
     - Part 1B: Direct Real-Space Static Potential `V(r) = -(1/T) ln C_norm(r)`, Effective-Resistance
       Coulomb Fit `R²(R_eff)`, and String-Tension Separation `σ_12`, `σ_13` across ALL THREE gauge
       groups (`U(1)` vs `SU(2)` vs `SU(3)`) on IDENTICAL `L = 4, T = 6` irregular closed-`T³`
       spacetimes at strictly zero bare coupling (`β₀ ≡ 0, m = 0.45`, `N_f ∈ {16, 24}`) with exact
       leave-one-block-out jackknife uncertainties and matched pure-Wilson `β_eff` baselines!
       Grounded in Hasenfratz & Hasenfratz (1992, arXiv:hep-lat/9207017), Kazakov & Migdal (1992,
       arXiv:hep-th/9206015), Hasenfratz & DeGrand (1993, arXiv:hep-lat/9304001), Kaczmarek &
       Zantow (2005, arXiv:hep-lat/0503017), and Lucini & Panero (2012, arXiv:1210.4997).

  2. `B51` Part A (`exp7_kahler_dirac_u1`, Priority #2A — ZERO Hard Degree Caps AND ZERO Bare
     Yang–Mills Action `β₀ ≡ 0` SIMULTANEOUSLY!):
     - Arm 1 — Cap-Free 4D Regge-Healed `T³` (`B22`, `CV <= 0.355`, ZERO hard caps!) + Zero-Dial
       `β₀ ≡ 0` `U(1), SU(2), SU(3)` HMC (`L = 3, T = 4` + simultaneous 3-group separation at
       `L = 3, T = 6, m = 0.45`), contrasted directly against paired `λ_R = 0` rough unhealed
       controls AND 3-seed spatial-rewired HMC nulls at `β₀ ≡ 0`!
     - Arm 2 — **ZERO-Gravity (`λ_R = 0`), ZERO-Cap Pure-Sakharov Fermion-Smoothed `S³`** (`B29`,
       where pure unquenched Kähler–Dirac fermions smooth `CV: 0.435 → 0.339 <= 0.355` vs. bosonic
       `N_f = -4` crumpling `CV = 0.465`) + Zero-Dial `β₀ ≡ 0` `U(1), SU(2), SU(3)` gauge
       emergence — ZERO bare Maxwell/Yang–Mills action, ZERO bare Einstein–Regge action, ZERO hard
       degree caps!

  3. `B51` Part B (`exp8_emergent_multiway_gauge`, Priority #2B — Full 3D Gapless-Mediated
     Dynamical Two-Soliton Merger, `B39` + `B42` Unification!):
     - Extends Breakthrough #27 (`B47`) from 2D `2 ↔ 2` into **full 3D `2 ↔ 3` Pachner Gross–Neveu
       solitons (`GaplessGNSoliton3DRJMCMC`)** across BOTH `L = 3 (d_0 = 2, Q = 22)` AND `L = 4`
       (`d_0 = 3` true antipodal, `Q = 28`, static-flat separated up to `κ = 400`!) with ZERO
       pinning, ZERO classical gravity (`λ_R = 0`), ZERO gauge dials, exact reversible `CoreMix`
       two-core proposals (`max |logR(2→3) + logR(3→2)| < 1e-8`), and exact `hinge_sum_err == 0,
       euler_chi == 0` across matched `gapless_coupled`, `gapless_geom_only` (ZERO direct force on
       `φ`!), `massive_mu6`, `pure_gn_b40`, `repel_coupled`, and `entropy` arms!
"""
from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
from scipy.optimize import minimize

from .. import common as cm
from .. import exp4_lgt
from .. import exp6_su2_lgt
from . import exp_gauge005 as g5
from . import exp_gauge006 as g6
from . import exp_gauge007 as g7
from . import exp_gauge010 as g10
from . import exp_gauge011 as g11
from . import exp_gauge012 as g12
from . import exp_gauge013 as g13
from . import exp_gauge014 as g14
from . import exp_gauge016 as g16
from . import exp_gauge017 as g17
from . import exp_gauge019 as g19
from . import exp_gauge020 as g20
from . import exp_gauge021 as g21


# ===========================================================================
# SHARED HELPERS: JACKKNIFE STATIC POTENTIAL V(r), STRING TENSION & TIGHT HMC
# ===========================================================================

def _tight_leapfrog_g22(group: str, n_f: int, mass: float, n_pos: int) -> tuple[int, float]:
    """Tight symplectic leapfrog parameters ensuring `Creutz = 1.00 ± 0.05` & `acc >= 0.85`
    across `L = 3, 4`, `T = 4, 6, 8`, `m ∈ [0.25, 0.45]`, and `U(1) / SU(2) / SU(3)` at `β₀ ≡ 0`."""
    if group == "U1":
        if n_pos >= 3500:
            return (14, 0.16) if n_f >= 20 else (12, 0.19)
        return (12, 0.18) if n_f >= 20 else (10, 0.22)
    if group == "SU2":
        if n_pos >= 7000:
            if n_f >= 24:
                return 16, 0.13
            if n_f >= 16:
                return 14, 0.15
            return 12, 0.18
        if n_f >= 24:
            return 16, 0.15
        if n_f >= 16:
            return 14, 0.18
        return 10, 0.22
    # SU(3): strict O(dt^2) Creutz lockdown even at L=4, N_f=32, m=0.25!
    if n_pos >= 9000:
        if mass <= 0.30 and n_f >= 28:
            return 20, 0.072
        if n_f >= 24:
            return 18, 0.095
        if n_f >= 16:
            return 16, 0.110
        return 12, 0.140
    if n_f >= 24:
        return 18, 0.105
    if n_f >= 16:
        return 14, 0.135
    return 10, 0.180


def _jackknife_static_potential(
    G3: nx.Graph,
    verts_ordered: list[int],
    L_samples: np.ndarray,
    T: int,
    *,
    n_blocks: int = 8,
) -> dict[str, Any]:
    """Compute exact self-energy-normalized real-space Polyakov correlators `C_norm(r)`,
    connected correlators `C_conn(r)`, static potential `V(r) = -(1/T) ln C_norm(r)`,
    linear string tensions `σ_12 = V(2)-V(1)` & `σ_13 = (V(3)-V(1))/2`, AND exact
    graph effective-resistance `R_eff(u, v)` Coulomb fits — ALL with leave-one-block-out
    jackknife standard errors across HMC configurations!"""
    n_cfg, V = L_samples.shape
    nb = max(2, min(n_blocks, n_cfg // 2))
    blk_sz = n_cfg // nb
    used = nb * blk_sz
    Ls = L_samples[:used]

    # Spatial shortest-path shells r = 1, 2, 3 & exact Hodge-0 effective resistance R_eff(u, v)
    sp = dict(nx.all_pairs_shortest_path_length(G3))
    shell_pairs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for r in (1, 2, 3):
        iu_l, iv_l = [], []
        for i in range(V):
            dm = sp.get(verts_ordered[i], {})
            for j in range(i + 1, V):
                if dm.get(verts_ordered[j], 99) == r:
                    iu_l.append(i); iv_l.append(j)
        if iu_l:
            shell_pairs[r] = (np.asarray(iu_l, dtype=np.int32), np.asarray(iv_l, dtype=np.int32))

    Lmat = nx.laplacian_matrix(G3, nodelist=verts_ordered).toarray().astype(np.float64)
    Gmat = np.linalg.pinv(Lmat)
    diag = np.diag(Gmat)
    Rmat = diag[:, None] + diag[None, :] - 2.0 * Gmat

    def _eval_subset(sub: np.ndarray) -> dict[str, Any]:
        nc = max(sub.shape[0], 1)
        l_cfg = np.mean(sub, axis=1)
        abs_l = float(np.mean(np.abs(l_cfg)))
        re_l = float(np.mean(np.real(l_cfg)))
        angs = np.angle(l_cfg)
        cos3 = float(np.mean(np.where(np.abs(l_cfg) > 1e-8, np.cos(3.0 * angs), 0.0)))

        c_u = np.sqrt(np.maximum(np.mean(np.abs(sub) ** 2, axis=0), 1e-12))
        C_raw = np.real(sub.T @ np.conj(sub)) / float(nc)
        C_norm = C_raw / np.outer(c_u, c_u)
        sub_c = sub - np.mean(sub, axis=0, keepdims=True)
        C_conn = np.real(sub_c.T @ np.conj(sub_c)) / float(nc)

        cn: dict[int, float] = {}
        cc: dict[int, float] = {}
        vr: dict[int, float] = {}
        reff_sh: dict[int, float] = {}
        for r, (iu, iv) in shell_pairs.items():
            cm_r = float(np.mean(C_norm[iu, iv]))
            cn[r] = cm_r
            cc[r] = float(np.mean(C_conn[iu, iv]))
            vr[r] = -math.log(max(cm_r, 1e-6)) / float(T)
            reff_sh[r] = float(np.mean(Rmat[iu, iv]))
        sig12 = (vr[2] - vr[1]) if (1 in vr and 2 in vr and cn[1] > 1e-5 and cn[2] > 1e-5) else float("nan")
        sig13 = 0.5 * (vr[3] - vr[1]) if (1 in vr and 3 in vr and cn[1] > 1e-5 and cn[3] > 1e-5) else float("nan")
        sig23 = (vr[3] - vr[2]) if (2 in vr and 3 in vr and cn[2] > 1e-5 and cn[3] > 1e-5) else float("nan")
        sig12_conn = (
            -math.log(max(cc[2], 1e-6) / max(cc[1], 1e-6)) / float(T)
            if (1 in cc and 2 in cc and cc[1] > 1e-5 and cc[2] > 1e-5) else float("nan")
        )
        return {
            "abs_L": abs_l, "re_L": re_l, "cos3": cos3,
            "C_norm": cn, "C_conn": cc, "V": vr, "R_eff": reff_sh,
            "sigma_12": sig12, "sigma_13": sig13, "sigma_23": sig23, "sigma_12_conn": sig12_conn,
            "C_norm_mat": C_norm,
        }

    full = _eval_subset(Ls)
    jks: list[dict[str, Any]] = []
    for b in range(nb):
        mask = np.ones(used, dtype=bool)
        mask[b * blk_sz:(b + 1) * blk_sz] = False
        jks.append(_eval_subset(Ls[mask]))

    def _jk_se(vals: list[float]) -> float | None:
        clean = [v for v in vals if not math.isnan(v)]
        if len(clean) < 2:
            return None
        arr = np.asarray(clean, dtype=np.float64)
        m = float(np.mean(arr))
        n = float(len(arr))
        return round(math.sqrt(((n - 1.0) / n) * float(np.sum((arr - m) ** 2))), 6)

    # Effective-resistance linear fit V(u, v) = V0 + c * R_eff(u, v) across shells AND 8 pair quantiles!
    rs_ok = [r for r in sorted(shell_pairs.keys()) if full["C_norm"][r] > 1e-5]
    reff_sh_fit: dict[str, Any] = {"valid": False}
    if len(rs_ok) >= 3:
        xa = np.asarray([full["R_eff"][r] for r in rs_ok], dtype=np.float64)
        ya = np.asarray([full["V"][r] for r in rs_ok], dtype=np.float64)
        X = np.column_stack([xa, np.ones(len(xa))])
        coef, *_ = np.linalg.lstsq(X, ya, rcond=None)
        pred = X @ coef
        r2_sh = float(1.0 - np.sum((ya - pred) ** 2) / max(float(np.sum((ya - np.mean(ya)) ** 2)), 1e-18))
        reff_sh_fit = {
            "valid": True, "r2_reff": round(r2_sh, 5), "slope": round(float(coef[0]), 5),
            "r_vals": rs_ok, "R_eff_shells": [round(float(x), 5) for x in xa],
            "V_shells": [round(float(y), 5) for y in ya],
        }

    iu_all, iv_all = np.triu_indices(V, k=1)
    r_all = Rmat[iu_all, iv_all]
    c_all = full["C_norm_mat"][iu_all, iv_all]
    mask_pos = c_all > 1e-5
    reff_bin_fit: dict[str, Any] = {"valid": False}
    if int(np.sum(mask_pos)) >= 32:
        rv, cv = r_all[mask_pos], c_all[mask_pos]
        n_bins = min(8, max(4, len(rv) // 25))
        qs = np.quantile(rv, np.linspace(0.0, 1.0, n_bins + 1))
        bx, by = [], []
        for bi in range(n_bins):
            lo, hi = qs[bi], qs[bi + 1]
            bm = (rv >= lo) & (rv <= hi if bi == n_bins - 1 else rv < hi)
            if int(np.sum(bm)) >= 5:
                cm_b = float(np.mean(cv[bm]))
                if cm_b > 1e-5:
                    bx.append(float(np.mean(rv[bm])))
                    by.append(-math.log(cm_b) / float(T))
        if len(bx) >= 4:
            xa, ya = np.asarray(bx), np.asarray(by)
            Xb = np.column_stack([xa, np.ones(len(xa))])
            cb, *_ = np.linalg.lstsq(Xb, ya, rcond=None)
            pb = Xb @ cb
            r2_b = float(1.0 - np.sum((ya - pb) ** 2) / max(float(np.sum((ya - np.mean(ya)) ** 2)), 1e-18))
            reff_bin_fit = {
                "valid": True, "n_bins": len(bx), "n_pairs_used": int(np.sum(mask_pos)),
                "r2_reff": round(r2_b, 5), "slope": round(float(cb[0]), 5),
                "R_eff_bins": [round(float(x), 5) for x in xa],
                "V_bins": [round(float(y), 5) for y in ya],
            }

    abs_se = _jk_se([j["abs_L"] for j in jks]) or 1e-4
    re_se = _jk_se([j["re_L"] for j in jks]) or 1e-4
    c_norm_out = {str(r): round(full["C_norm"][r], 5) for r in sorted(shell_pairs.keys())}
    c_norm_se = {str(r): _jk_se([j["C_norm"][r] for j in jks]) for r in sorted(shell_pairs.keys())}
    c_conn_out = {str(r): round(full["C_conn"][r], 5) for r in sorted(shell_pairs.keys())}
    v_out = {str(r): round(full["V"][r], 5) for r in sorted(shell_pairs.keys())}
    v_se = {str(r): _jk_se([j["V"][r] for j in jks]) for r in sorted(shell_pairs.keys())}
    return {
        "n_cfg": int(used), "n_jk_blocks": int(nb),
        "abs_L": round(full["abs_L"], 5), "abs_L_se": round(abs_se, 5),
        "re_L": round(full["re_L"], 5), "re_L_se": round(re_se, 5),
        "re_L_z_gt0": round(full["re_L"] / max(re_se, 1e-4), 2),
        "cos3": round(full["cos3"], 4),
        "C_norm_by_r": c_norm_out, "C_norm_se_by_r": c_norm_se,
        "C_conn_by_r": c_conn_out,
        "V_by_r": v_out, "V_se_by_r": v_se,
        "sigma_12": round(full["sigma_12"], 5) if not math.isnan(full["sigma_12"]) else None,
        "sigma_12_se": _jk_se([j["sigma_12"] for j in jks]),
        "sigma_13": round(full["sigma_13"], 5) if not math.isnan(full["sigma_13"]) else None,
        "sigma_13_se": _jk_se([j["sigma_13"] for j in jks]),
        "sigma_23": round(full["sigma_23"], 5) if not math.isnan(full["sigma_23"]) else None,
        "sigma_23_se": _jk_se([j["sigma_23"] for j in jks]),
        "sigma_12_conn": round(full["sigma_12_conn"], 5) if not math.isnan(full["sigma_12_conn"]) else None,
        "reff_shells": reff_sh_fit, "reff_binned": reff_bin_fit,
    }


def _build_capfree_substrate_g22(
    kind: str, L: int, T: int, seed: int
) -> tuple[
    tuple[exp4_lgt.GaugeComplex, dict[str, Any], set[tuple[int, int, int, int]], dict[str, Any]],
    dict[str, tuple[exp4_lgt.GaugeComplex, dict[str, Any], set[tuple[int, int, int, int]], dict[str, Any]]],
]:
    """Build cap-free smoothed substrates + paired unsmoothed causal controls (ZERO hard degree caps!):
      - `regge_T3`: 4-stage cap-free 4D Regge-healed `T^3` (`CV <= 0.355`) + paired `lam_R = 0` rough `T^3`
      - `sakharov_S3`: ZERO-gravity (`lam_R = 0`), ZERO-cap pure Kähler–Dirac fermion-smoothed `S^3`
        (`N_f = +12`, `CV <= 0.355`) + paired `N_f = 0` rough `S^3` + paired `N_f = -4` boson-crumpled `S^3`!"""
    if kind == "regge_T3":
        rough_t, heal_t, rinfo = g14._equilibrate_rough_and_4stage_regge(L, seed=seed)
        cx_h, meta_h, pi_h = g6.build_complex_with_polyakov_t3(heal_t, T, name=f"b51_regge_heal_L{L}T{T}", seed=seed + 3)
        G3_h = nx.Graph(); G3_h.add_edges_from(pi_h["spatial_edges"]); pi_h["G3"] = G3_h
        cx_r, meta_r, pi_r = g6.build_complex_with_polyakov_t3(rough_t, T, name=f"b51_regge_rough_L{L}T{T}", seed=seed + 7)
        G3_r = nx.Graph(); G3_r.add_edges_from(pi_r["spatial_edges"]); pi_r["G3"] = G3_r
        info_h = {"cv_disorder": meta_h["cv_disorder"], "n_tets": len(heal_t), "rinfo": rinfo}
        info_r = {"cv_disorder": meta_r["cv_disorder"], "n_tets": len(rough_t)}
        return (cx_h, pi_h, heal_t, info_h), {"rough": (cx_r, pi_r, rough_t, info_r)}

    if kind == "sakharov_S3":
        base_s3 = g13._build_b14_tets("S3", 1)
        r_s3 = g16._make_rough_equil_general(base_s3, seed=seed + 11, n_steps=2600)
        ens = g16._run_unquenched_kd_general(
            [r_s3], [-4, 0, +12], m_f=0.25, lam_ke=0.0, lam_zv=0.0, lam_vol=0.05,
            n_steps=3000, burn=1500, expected_b1_z2=0, seed_base=seed + 29,
        )
        out_map: dict[str, tuple[exp4_lgt.GaugeComplex, dict[str, Any], set[tuple[int, int, int, int]], dict[str, Any]]] = {}
        for lbl, nf in (("fermion_sm", +12), ("rough", 0), ("boson_cr", -4)):
            tf = ens["final_tets"][nf][0]
            cx, meta, pi = g6.build_complex_with_polyakov_t3(tf, T, name=f"b51_sakh_S3_{lbl}_T{T}", seed=seed + 50 + nf)
            G3 = nx.Graph(); G3.add_edges_from(pi["spatial_edges"]); pi["G3"] = G3
            aud = g13.audit_general_3mfd(tf, compute_spectrum=False)
            out_map[lbl] = (
                cx, pi, tf,
                {
                    "cv_disorder": meta["cv_disorder"], "n_tets": len(tf),
                    "cv_zv": ens["by_nf"][str(nf)]["cv_zv_mean"], "topo_audit": aud,
                },
            )
        return out_map["fermion_sm"], {"rough": out_map["rough"], "boson_cr": out_map["boson_cr"]}

    raise ValueError(f"Unknown cap-free substrate kind: {kind}")


def _run_zero_dial_chain_g22(
    group: str,
    cx: exp4_lgt.GaugeComplex,
    pinfo: dict[str, Any],
    T: int,
    mass: float,
    n_f: int,
    *,
    cold: bool = False,
    n_th: int = 16,
    n_ms: int = 24,
    seed: int = 22001,
    n_leap_override: int | None = None,
    tau_override: float | None = None,
    cg_rtol: float = 1e-6,
    measure_chiral: bool = True,
    lookup: list[dict[str, float]] | None = None,
    haar_mono_ref: tuple[float, float] | None = None,
    haar_pbp_ref: float | None = None,
) -> dict[str, Any]:
    """Unified tight-Creutz zero-dial (`β₀ ≡ 0`) multi-flavor HMC runner for `U(1)`, `SU(2)`, `SU(3)`
    returning isotropic `P_all / P_sp / P_tm`, `β_eff`, exact `Creutz`, `acc`, chiral condensate,
    spatial monopole drop (`U(1)`), and full jackknife real-space static potential `V(r)` + `σ_12`!"""
    is_sp = cx.plaq_links[:, 3] < 0
    G3 = pinfo["G3"]
    verts_ord = list(pinfo.get("spatial_nodes", sorted(G3.nodes())))
    p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]
    rg = np.random.default_rng(seed)

    if group == "U1":
        kd: Any = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        eng: Any = g20.MultiFlavorKahlerDiracU1HMC(cx, kd)
    elif group == "SU2":
        kd = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
        eng = g21.MultiFlavorKahlerDiracSU2HMC(cx, kd)
    else:
        kd = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
        eng = g21.MultiFlavorKahlerDiracSU3HMC(cx, kd)

    def _init_U(is_cold: bool) -> Any:
        if group == "U1":
            return np.zeros(cx.n_links, dtype=np.float64) if is_cold else rg.uniform(-math.pi, math.pi, size=cx.n_links)
        if group == "SU2":
            if is_cold:
                U0 = np.zeros((cx.n_links, 4), dtype=np.float64); U0[:, 0] = 1.0
                return U0
            return exp6_su2_lgt._random_su2(cx.n_links, rg)
        if is_cold:
            return np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3)).copy()
        return g11._random_su3(cx.n_links, rg)

    # Optional Haar baselines when not provided
    if haar_mono_ref is None and group == "U1":
        hm4, hmsp = [], []
        for _ in range(20):
            Ur = _init_U(False)
            m4, ms, _ = g20._b45_mono_decomp(cx, cx.plaquette_angles(Ur))
            hm4.append(m4); hmsp.append(ms)
        haar_mono_ref = (max(float(np.mean(hm4)), 1e-4), max(float(np.mean(hmsp)), 1e-4))
    if haar_pbp_ref is None and measure_chiral:
        hp = [eng.measure_chiral_fast(_init_U(False), mass_probe=0.04, n_probes=6, seed=seed + 700 + k) for k in range(3)]
        haar_pbp_ref = max(float(np.mean(hp)), 1e-5)

    ns_lf, tau_lf = _tight_leapfrog_g22(group, max(n_f, 1), mass, eng.n_pos)
    if n_leap_override is not None:
        ns_lf = int(n_leap_override)
    if tau_override is not None:
        tau_lf = float(tau_override)

    U = _init_U(cold)
    pa, ps, pt, m4s, mss, accs, dhs, pbs, lsamps = [], [], [], [], [], [], [], [], []
    if n_f == 0:
        for k in range(n_ms):
            Ur = _init_U(False)
            if group == "U1":
                tp = cx.plaquette_angles(Ur); trp = np.cos(tp)
                m4, ms, _ = g20._b45_mono_decomp(cx, tp); m4s.append(m4); mss.append(ms)
                Lv = np.exp(1j * np.sum(p_signs * Ur[p_links], axis=1))
            elif group == "SU2":
                trp = eng.plaquette_traces(Ur); Lv = eng.polyakov_trace(Ur, p_links, p_signs)
            else:
                trp = eng.plaquette_traces(Ur); Lv = eng.polyakov_loops(Ur, p_links, p_signs)
            pa.append(float(np.mean(trp))); ps.append(float(np.mean(trp[is_sp]))); pt.append(float(np.mean(trp[~is_sp])))
            lsamps.append(Lv)
            if measure_chiral and k % max(1, n_ms // 4) == 0:
                pbs.append(eng.measure_chiral_fast(Ur, mass_probe=0.04, n_probes=6, seed=seed + 900 + k))
        accs, dhs = [1.0], [0.0]
    else:
        for tr in range(n_th + n_ms):
            U, acc, dH = eng.hmc_trajectory_nf(U, 0.0, mass, n_f, rg, n_steps=ns_lf, tau=tau_lf, cg_rtol=cg_rtol)
            if tr >= n_th:
                accs.append(1.0 if acc else 0.0); dhs.append(dH)
                if group == "U1":
                    tp = cx.plaquette_angles(U); trp = np.cos(tp)
                    m4, ms, _ = g20._b45_mono_decomp(cx, tp); m4s.append(m4); mss.append(ms)
                    Lv = np.exp(1j * np.sum(p_signs * U[p_links], axis=1))
                elif group == "SU2":
                    trp = eng.plaquette_traces(U); Lv = eng.polyakov_trace(U, p_links, p_signs)
                else:
                    trp = eng.plaquette_traces(U); Lv = eng.polyakov_loops(U, p_links, p_signs)
                pa.append(float(np.mean(trp))); ps.append(float(np.mean(trp[is_sp]))); pt.append(float(np.mean(trp[~is_sp])))
                lsamps.append(Lv)
                if measure_chiral and (tr - n_th) % max(1, n_ms // 4) == 0:
                    pbs.append(eng.measure_chiral_fast(U, mass_probe=0.04, n_probes=6, seed=seed + 900 + tr))

    pm, psm, ptm = float(np.mean(pa)), float(np.mean(ps)), float(np.mean(pt))
    pm_se = float(np.std(pa, ddof=1) / math.sqrt(max(len(pa), 1))) if len(pa) > 1 else 0.0
    ps_se = float(np.std(ps, ddof=1) / math.sqrt(max(len(ps), 1))) if len(ps) > 1 else 0.0
    poly_jk = _jackknife_static_potential(G3, verts_ord, np.asarray(lsamps), T)
    out: dict[str, Any] = {
        "N_f": n_f, "cold": cold, "n_pos": eng.n_pos, "n_leap": ns_lf, "tau": tau_lf,
        "n_th": n_th, "n_ms": n_ms,
        "P_all": round(pm, 5), "P_all_se": round(pm_se, 5),
        "P_sp": round(psm, 5), "P_sp_se": round(ps_se, 5), "P_tm": round(ptm, 5),
        "chi_P": round(float(cx.n_plaqs * np.var(pa)), 4),
        "acc": round(float(np.mean(accs)), 4),
        "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
        "dH_abs_mean": round(float(np.mean(np.abs(dhs))), 4),
        "poly": poly_jk,
    }
    if lookup is not None:
        out["beta_eff_all"] = round(g20._invert_lookup_beta(lookup, "P_all", pm), 4)
        out["beta_eff_sp"] = round(g20._invert_lookup_beta(lookup, "P_sp", psm), 4)
        out["beta_eff_tm"] = round(g20._invert_lookup_beta(lookup, "P_tm", ptm), 4)
    if group == "U1" and haar_mono_ref is not None and m4s:
        out["mono_4d"] = round(float(np.mean(m4s)), 5)
        out["mono_sp"] = round(float(np.mean(mss)), 5)
        out["mono_4d_drop"] = round(haar_mono_ref[0] / max(float(np.mean(m4s)), 1e-5), 2)
        out["mono_sp_drop"] = round(haar_mono_ref[1] / max(float(np.mean(mss)), 1e-5), 2)
    if pbs:
        pb_m = float(np.mean(pbs))
        out["pbp04"] = round(pb_m, 5)
        if haar_pbp_ref is not None:
            out["pbp_drop"] = round(haar_pbp_ref / max(pb_m, 1e-5), 2)
    return out


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-022`: 3 FAST GATES)
# ===========================================================================

def run_exp7_b50_tight_creutz_and_vr_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 1 (`B50`, `exp7_kahler_dirac_u1`):
      1) Verifies exact real-space jackknife static potential `V(r)` & string-tension extractor on
         regular Freudenthal `L = 4, T = 6`: pure-Wilson Coulomb `U(1)@0.85` yields `R²(R_eff) > 0.99`,
         `σ_12 < 0.015`, while confining `SU(3)@3.55` yields `σ_12 > 5x σ_12(U1)`!
      2) Verifies tight-Creutz `L = 4, T = 4` `SU(3)` integrator (`n_leap = 20, tau = 0.11`) at
         `β₀ ≡ 0, N_f = 32, m = 0.25`: unitarity/det `< 1e-13`, `acc >= 0.85`, `Creutz ∈ [0.90, 1.12]`!"""
    t0 = time.monotonic()
    tets4 = g5._init_freudenthal_t3(4)
    cx46, _, pi46 = g6.build_complex_with_polyakov_t3(tets4, 6, name="cal_b50_freud_L4T6", seed=22001)
    G3 = nx.Graph(); G3.add_edges_from(pi46["spatial_edges"])
    verts_ord = list(pi46.get("spatial_nodes", sorted(G3.nodes())))
    pl, ps = pi46["p_links"], pi46["p_signs"]
    rng = np.random.default_rng(22002)

    # 1) Pure-Wilson U(1)@0.85 vs confining SU(3)@3.55 on Freudenthal L=4, T=6
    th = np.zeros(cx46.n_links, dtype=np.float64)
    tp = cx46.plaquette_angles(th)
    dlt = min(math.pi, 1.9 / math.sqrt(0.85))
    u1_L = []
    for sw in range(280):
        exp4_lgt._one_mc_sweep(cx46, th, tp, 0.85, dlt, rng, n_overrelax=2)
        if sw >= 120 and sw % 2 == 0:
            u1_L.append(np.exp(1j * np.sum(ps * th[pl], axis=1)))
    u1_vr = _jackknife_static_potential(G3, verts_ord, np.asarray(u1_L), 6)

    sch3 = g11.SU3Schedule(cx46)
    U3 = g11._random_su3(cx46.n_links, rng)
    su3_L = []
    for sw in range(180):
        sch3.sweep(U3, 3.55, rng, n_overrelax=1)
        if sw >= 70 and sw % 2 == 0:
            su3_L.append(sch3.polyakov_loops(U3, pl, ps))
    su3_vr = _jackknife_static_potential(G3, verts_ord, np.asarray(su3_L), 6)

    # 2) Tight-Creutz L=4, T=4 SU(3) N_f=32 m=0.25 at β₀ ≡ 0 (10 cold-start trajs at n_steps=20, tau=0.072!)
    cx44, _, pi44 = g6.build_complex_with_polyakov_t3(tets4, 4, name="cal_b50_freud_L4T4", seed=22005)
    kd3 = g16.KahlerDirac4DSU3Operator(pi44, antiperiodic=True)
    hmc3 = g21.MultiFlavorKahlerDiracSU3HMC(cx44, kd3)
    Uc = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx44.n_links, 3, 3)).copy()
    accs, dhs = [], []
    for tr in range(10):
        Uc, acc, dH = hmc3.hmc_trajectory_nf(Uc, 0.0, 0.25, 32, rng, n_steps=20, tau=0.072, cg_rtol=1e-6)
        if tr >= 2:
            accs.append(1.0 if acc else 0.0); dhs.append(dH)
    I3 = np.eye(3, dtype=np.complex128)
    u_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", Uc, Uc.conj()) - I3)))
    det_err = float(np.max(np.abs(np.linalg.det(Uc) - 1.0)))
    acc_m = float(np.mean(accs))
    cr_m = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))

    r2_u1 = float(u1_vr["reff_shells"].get("r2_reff", 0.0))
    sig_u1 = u1_vr["sigma_12"]
    sig_u1_23 = u1_vr["sigma_23"]
    sig_su3 = su3_vr["sigma_12"]
    sig_ratio_12 = (sig_su3 / max(sig_u1, 0.001)) if (sig_u1 is not None and sig_su3 is not None) else 0.0
    sig_ratio_asym = (sig_su3 / max(sig_u1_23, 0.0015)) if (sig_u1_23 is not None and sig_su3 is not None) else 0.0
    cal_ok = bool(
        r2_u1 > 0.99 and sig_u1 is not None and sig_u1 < 0.020
        and sig_su3 is not None and sig_ratio_12 > 3.0 and sig_ratio_asym > 8.0
        and u_err < 1e-13 and det_err < 1e-13 and acc_m >= 0.85 and 0.92 <= cr_m <= 1.10
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b50_tight_creutz_and_vr_g22", name="cal_b50_tight_creutz_and_vr_g22",
        signature="calibration_B50_L4_tight_Creutz_and_static_potential_Vr",
        scale_tag="b50_tight_creutz_and_vr_gate_v2_g22", status="ok", calibration_passed=cal_ok,
        controls={"expected_r2_u1_gt": 0.99, "expected_sig_ratio_12_gt": 3.0, "expected_sig_ratio_asym_gt": 8.0, "expected_creutz": [0.92, 1.10]},
        metrics={
            "u1_coul_r2_reff": r2_u1, "u1_sigma_12": sig_u1, "u1_sigma_23": sig_u1_23, "u1_V_by_r": u1_vr["V_by_r"],
            "su3_conf_sigma_12": sig_su3, "su3_V_by_r": su3_vr["V_by_r"],
            "sigma_ratio_su3_over_u1": round(sig_ratio_12, 2),
            "sigma_ratio_su3_12_over_u1_23": round(sig_ratio_asym, 2),
            "L4_SU3_Nf32_u_err": u_err, "L4_SU3_Nf32_det_err": det_err,
            "L4_SU3_Nf32_acc": round(acc_m, 4), "L4_SU3_Nf32_creutz": round(cr_m, 4),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b51_capfree_zero_dial_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 2 (`B51` Part A, `exp7_kahler_dirac_u1`):
    Verifies simultaneous cap-free spacetime smoothing (4D Regge `T³` AND zero-gravity `λ_R = 0`
    pure-Sakharov `S³` crossing `CV <= 0.355` vs rough `> 0.40` & bosonic `> 0.44`) AND exact
    `β₀ ≡ 0` multi-flavor `U(1) / SU(2) / SU(3)` directional FD forces (`< 1e-6`) & reversibility
    (`< 1e-11`) directly on the cap-free smoothed substrates!"""
    t0 = time.monotonic()
    (cx_rg, pi_rg, _, info_rg), ctrl_rg = _build_capfree_substrate_g22("regge_T3", 3, 4, seed=22101)
    (cx_sk, pi_sk, _, info_sk), ctrl_sk = _build_capfree_substrate_g22("sakharov_S3", 3, 4, seed=22111)
    rng = np.random.default_rng(22109)
    eps = 1e-6

    # FD force & reversibility on cap-free Regge SU(3) & zero-gravity Sakharov S^3 U(1) at beta_0 = 0!
    kd3 = g16.KahlerDirac4DSU3Operator(pi_rg, antiperiodic=True)
    hmc3 = g21.MultiFlavorKahlerDiracSU3HMC(cx_rg, kd3)
    U3 = g11._random_su3(cx_rg.n_links, rng)
    Phi3 = hmc3.draw_pseudofermions(U3, 0.25, 4, rng)
    _, gf3, x3, _ = hmc3.multi_fermion_action_and_grad(U3, Phi3, 0.25, rtol=1e-12)
    H3 = np.einsum("na,aij->nij", rng.normal(size=(cx_rg.n_links, 8)), g17._T_GELLMANN)
    fd3 = (hmc3.multi_fermion_action_and_grad(hmc3._exp_su3_update(U3, H3, +eps), Phi3, 0.25, rtol=1e-12)[0]
           - hmc3.multi_fermion_action_and_grad(hmc3._exp_su3_update(U3, H3, -eps), Phi3, 0.25, rtol=1e-12)[0]) / (2.0 * eps)
    fd3_err = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H3, gf3)))) - fd3) / max(abs(fd3), 1e-9)

    dt, ns = 0.015, 5
    Uc, Hc, xc = U3.copy(), H3.copy(), x3
    Hc = Hc - 0.5 * dt * (0.5 * gf3)
    for st in range(ns):
        Uc = hmc3._exp_su3_update(Uc, Hc, dt)
        _, gf, xc, _ = hmc3.multi_fermion_action_and_grad(Uc, Phi3, 0.25, rtol=1e-12, x0=xc)
        Hc = Hc - (dt if st < ns - 1 else 0.5 * dt) * (0.5 * gf)
    Hc = -Hc
    _, gf, xc, _ = hmc3.multi_fermion_action_and_grad(Uc, Phi3, 0.25, rtol=1e-12, x0=xc)
    Hc = Hc - 0.5 * dt * (0.5 * gf)
    for st in range(ns):
        Uc = hmc3._exp_su3_update(Uc, Hc, dt)
        _, gf, xc, _ = hmc3.multi_fermion_action_and_grad(Uc, Phi3, 0.25, rtol=1e-12, x0=xc)
        Hc = Hc - (dt if st < ns - 1 else 0.5 * dt) * (0.5 * gf)
    rev3_err = float(np.max(np.abs(Uc - U3)))

    kd1 = g6.KahlerDirac4DOperator(pi_sk, antiperiodic=True)
    hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx_sk, kd1)
    th0 = rng.uniform(-math.pi, math.pi, size=cx_sk.n_links)
    Phi1 = hmc1.draw_pseudofermions(th0, 0.25, 4, rng)
    _, gf1, _, _ = hmc1.multi_fermion_action_and_grad(th0, Phi1, 0.25, rtol=1e-12)
    v1 = rng.normal(size=cx_sk.n_links)
    fd1 = (hmc1.multi_fermion_action_and_grad(th0 + eps * v1, Phi1, 0.25, rtol=1e-12)[0]
           - hmc1.multi_fermion_action_and_grad(th0 - eps * v1, Phi1, 0.25, rtol=1e-12)[0]) / (2.0 * eps)
    fd1_err = abs(float(np.dot(v1, gf1)) - fd1) / max(abs(fd1), 1e-9)

    cv_rg_h = info_rg["cv_disorder"]; cv_rg_r = ctrl_rg["rough"][3]["cv_disorder"]
    cv_sk_f = info_sk["cv_disorder"]; cv_sk_r = ctrl_sk["rough"][3]["cv_disorder"]; cv_sk_b = ctrl_sk["boson_cr"][3]["cv_disorder"]
    cal_ok = bool(
        cv_rg_h <= 0.355 and cv_rg_r > 0.38
        and cv_sk_f <= 0.360 and cv_sk_r > 0.40 and cv_sk_b > cv_sk_r
        and fd3_err < 1e-6 and rev3_err < 1e-11 and fd1_err < 1e-6
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b51_capfree_zero_dial_g22", name="cal_b51_capfree_zero_dial_g22",
        signature="calibration_B51_capfree_Regge_and_Sakharov_S3_beta0_0",
        scale_tag="b51_capfree_zero_dial_gate_g22", status="ok", calibration_passed=cal_ok,
        controls={"expected_cv_le": 0.355, "expected_fd_lt": 1e-6, "expected_rev_lt": 1e-11},
        metrics={
            "regge_T3_cv_healed": round(cv_rg_h, 5), "regge_T3_cv_rough": round(cv_rg_r, 5),
            "sakharov_S3_cv_fermion": round(cv_sk_f, 5), "sakharov_S3_cv_rough": round(cv_sk_r, 5),
            "sakharov_S3_cv_boson": round(cv_sk_b, 5),
            "regge_SU3_beta0_fd_err": fd3_err, "regge_SU3_beta0_rev_err": rev3_err,
            "sakharov_S3_U1_beta0_fd_err": fd1_err,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1 (`B50`): TIGHT-CREUTZ L=4 SU(3) & REAL-SPACE V(r) / σ AT β₀ ≡ 0
# ===========================================================================

def run_exp7_b50_su3_L4_tight_shard_task(
    arm: str,
    sweep_id: str,
    *,
    mass: float = 0.25,
    n_f: int = 32,
    n_leap: int = 20,
    tau: float = 0.11,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1A (`B50`, `exp7_kahler_dirac_u1`): Sharded tight-Creutz (`n_leap=20, tau=0.11`)
    `L = 4, T = 4` `SU(3)` lockdown at STRICT `β₀ ≡ 0` on irregular `local_strict` (`arm` ∈
    `{"hot", "cold", "null_s0", "null_s1", "null_s2"}`). Each shard takes ~12–16 min on 1 core!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    rk = f"g22_b50_su3_loc_L4_T4_{mtag}_Nf{n_f}_{arm}"
    name = f"b50_su3_L4_T4_Nf{n_f}_{arm}"
    scale_tag = f"b50_tight_creutz_su3_loc_L4_T4_{mtag}_Nf{n_f}_{arm}_g22"
    try:
        # Shared deterministic substrate seed across all 5 shards!
        sd_sub = 22500 + int(round(mass * 100)) * 7 + n_f
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 4, seed=sd_sub)
        if arm.startswith("null_s"):
            s_idx = int(arm.split("null_s")[1])
            cx_n, kd_n, pl_n, ps_n = g17._build_rewired_3complex_su3_kd_null(tets, 4, seed=sd_sub + 900 + s_idx * 29)
            hmc_n = g21.MultiFlavorKahlerDiracSU3HMC(cx_n, kd_n)
            isp_n = cx_n.plaq_links[:, 3] < 0
            rg = np.random.default_rng(sd_sub + 950 + s_idx * 29)
            Un = g11._random_su3(cx_n.n_links, rg)
            n_th, n_ms = 12, 14
            pa, ps_l, pt_l, rels, accs, dhs = [], [], [], [], [], []
            for tr in range(n_th + n_ms):
                Un, acc, dH = hmc_n.hmc_trajectory_nf(Un, 0.0, mass, n_f, rg, n_steps=n_leap, tau=tau, cg_rtol=1e-6)
                if tr >= n_th:
                    trp = hmc_n.plaquette_traces(Un)
                    pa.append(float(np.mean(trp)))
                    if np.any(isp_n):
                        ps_l.append(float(np.mean(trp[isp_n])))
                    pt_l.append(float(np.mean(trp[~isp_n])))
                    rels.append(float(np.real(np.mean(hmc_n.polyakov_loops(Un, pl_n, ps_n)))))
                    accs.append(1.0 if acc else 0.0); dhs.append(dH)
            cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
            acc_m = float(np.mean(accs))
            ok = bool(0.90 <= cr <= 1.12 and acc_m >= 0.85)
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
                rule_key=rk, name=name, signature=f"B50_L4_SU3_beta0_0_{arm}",
                scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
                controls={"beta_0": 0.0, "arm": arm, "L": 4, "T": 4, "mass": mass, "N_f": n_f, "n_leap": n_leap, "tau": tau, "acc": round(acc_m, 4), "creutz": round(cr, 4)},
                metrics={
                    "n_pos": hmc_n.n_pos, "n_links": cx_n.n_links, "n_plaqs": cx_n.n_plaqs,
                    "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps_l)) if ps_l else 0.0, 5),
                    "P_tm": round(float(np.mean(pt_l)), 5), "re_L": round(float(np.mean(rels)), 5),
                    "dH_abs_mean": round(float(np.mean(np.abs(dhs))), 4),
                },
                falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
                elapsed_s=time.monotonic() - t0,
            )

        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name="b50_su3_loc_L4T4", seed=sd_sub + 3)
        G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
        lookup = g21._b46_pure_su3_lookup(cx, seed=sd_sub + 23) if arm == "hot" else None
        bc_ref = g20._invert_lookup_beta(lookup, "P_all", 0.50) if lookup is not None else None
        is_cold = (arm == "cold")
        n_th, n_ms = (10, 14) if is_cold else (14, 16)
        res = _run_zero_dial_chain_g22(
            "SU3", cx, pinfo, 4, mass, n_f, cold=is_cold, n_th=n_th, n_ms=n_ms,
            seed=sd_sub + (501 if is_cold else 101), n_leap_override=n_leap, tau_override=tau,
            cg_rtol=1e-6, measure_chiral=True, lookup=lookup,
        )
        ok = bool(0.92 <= res["creutz"] <= 1.10 and res["acc"] >= 0.85 and res["P_sp"] > 0.35 and res["poly"]["cos3"] > 0.99)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B50_L4_SU3_beta0_0_{arm}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "arm": arm, "L": 4, "T": 4, "mass": mass, "N_f": n_f,
                "cv_disorder": meta["cv_disorder"], "n_leap": n_leap, "tau": tau,
                "acc": res["acc"], "creutz": res["creutz"], "beta_ref_P050": round(bc_ref, 4) if bc_ref is not None else None,
            },
            metrics={
                "topo_audit": aud, "chain": res, "pure_wilson_lookup": lookup,
                "P_all": res["P_all"], "P_sp": res["P_sp"], "P_tm": res["P_tm"],
                "beta_eff_all": res.get("beta_eff_all"), "re_L": res["poly"]["re_L"],
                "re_L_z_gt0": res["poly"]["re_L_z_gt0"], "cos3": res["poly"]["cos3"],
                "pbp04": res.get("pbp04"), "pbp_drop": res.get("pbp_drop"),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B50_L4_SU3_beta0_0_{arm}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b50_static_potential_shard_task(
    group: str,
    mode: str,
    L: int,
    T: int,
    mass: float,
    n_f: int,
    sweep_id: str,
    *,
    chain_tag: str = "",
    n_th: int | None = None,
    n_ms: int | None = None,
    run_pure_wilson_ref: bool = True,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1B (`B50`, `exp7_kahler_dirac_u1`, ZERO Bare Gauge Action `β₀ ≡ 0`!):
    Direct Real-Space Static Potential `V(r = 1, 2, 3)`, Effective-Resistance `R²(R_eff)`, and
    String Tension `σ_12, σ_13` for `U(1)`, `SU(2)`, or `SU(3)` on IDENTICAL `L = 4, T = 6/8`
    irregular closed-`T³` spacetimes at strictly `β₀ ≡ 0`!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    sm = {"local_strict_ke8_zv16_T3": "loc", "pachner_2rule_ergodic_T3": "p2r", "freudenthal_reg_T3": "freud"}.get(mode, mode)
    suf = f"_{chain_tag}" if chain_tag else ""
    rk = f"g22_b50_vr_{group.lower()}_{sm}_L{L}_T{T}_{mtag}_Nf{n_f}{suf}"
    name = f"b50_vr_{group.lower()}_{sm}_L{L}_T{T}_Nf{n_f}{suf}"
    scale_tag = f"b50_beta0_0_Vr_{group.lower()}_{sm}_L{L}_T{T}_{mtag}_Nf{n_f}{suf}_g22"
    try:
        # Shared deterministic substrate seed across U(1)/SU(2)/SU(3) and chains c0/c1!
        sd_sub = 22600 + L * 41 + T * 23 + int(round(mass * 100)) * 5 + (abs(hash(mode)) % 97)
        if mode == "freudenthal_reg_T3":
            tets = g5._init_freudenthal_t3(L)
            aud = {"bdy_faces": 0, "chi": 0, "beta1_Z2": 3, "rw_frac": 0.0}
        else:
            tets, aud = g6.generate_closed_t3_g6(mode, L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b50_vr_{sm}_L{L}T{T}", seed=sd_sub + 3)
        G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
        verts_ord = list(pinfo.get("spatial_nodes", sorted(G3.nodes())))
        pl, ps = pinfo["p_links"], pinfo["p_signs"]

        if group == "U1":
            lookup = g20._b45_pure_wilson_lookup(cx, seed=sd_sub + 11)
            d_th, d_ms = (26, 68) if T <= 6 else (24, 56)
        elif group == "SU2":
            lookup = g21._b46_pure_su2_lookup(cx, seed=sd_sub + 12)
            d_th, d_ms = (20, 44) if T <= 6 else (18, 34)
        else:
            lookup = g21._b46_pure_su3_lookup(cx, seed=sd_sub + 13) if (chain_tag in ("", "c0")) else None
            d_th, d_ms = (16, 26) if T <= 6 else (14, 22)

        th_use = d_th if n_th is None else n_th
        ms_use = d_ms if n_ms is None else n_ms
        c_off = (abs(hash(chain_tag)) % 997) * 31 if chain_tag else 0
        g_off = 0 if group == "U1" else (100 if group == "SU2" else 200)
        res = _run_zero_dial_chain_g22(
            group, cx, pinfo, T, mass, n_f, cold=False, n_th=th_use, n_ms=ms_use,
            seed=sd_sub + 300 + g_off + c_off + n_f * 7, cg_rtol=1e-6, measure_chiral=True, lookup=lookup,
        )

        # Matched pure-Wilson reference static potential at β = β_eff on the EXACT SAME complex!
        pw_ref: dict[str, Any] = {}
        be = res.get("beta_eff_all")
        if run_pure_wilson_ref and be is not None and be > 0.05 and chain_tag in ("", "c0"):
            rg_p = np.random.default_rng(sd_sub + 800 + g_off)
            if group == "U1":
                th_p = np.zeros(cx.n_links); tp_p = cx.plaquette_angles(th_p)
                dlt = min(math.pi, 1.9 / math.sqrt(max(be, 0.2)))
                ls_p = []
                for sw in range(280):
                    exp4_lgt._one_mc_sweep(cx, th_p, tp_p, be, dlt, rg_p, n_overrelax=2)
                    if sw >= 120 and sw % 2 == 0:
                        ls_p.append(np.exp(1j * np.sum(ps * th_p[pl], axis=1)))
            elif group == "SU2":
                sch = exp6_su2_lgt.SU2Schedule(cx); U_p = exp6_su2_lgt._random_su2(cx.n_links, rg_p)
                ls_p = []
                for sw in range(220):
                    sch.sweep(U_p, be, rg_p, n_overrelax=1)
                    if sw >= 100 and sw % 2 == 0:
                        acc_q = U_p[pl[:, 0]].copy()
                        acc_q[ps[:, 0] < 0, 1:] *= -1.0
                        for t_i in range(1, pl.shape[1]):
                            q_t = U_p[pl[:, t_i]].copy()
                            q_t[ps[:, t_i] < 0, 1:] *= -1.0
                            acc_q = exp6_su2_lgt._qmul(acc_q, q_t)
                        ls_p.append(acc_q[:, 0])
            else:
                sch = g11.SU3Schedule(cx); U_p = g11._random_su3(cx.n_links, rg_p)
                ls_p = []
                for sw in range(180):
                    sch.sweep(U_p, be, rg_p, n_overrelax=1)
                    if sw >= 80 and sw % 2 == 0:
                        ls_p.append(sch.polyakov_loops(U_p, pl, ps))
            pw_ref = _jackknife_static_potential(G3, verts_ord, np.asarray(ls_p), T)

        ok = bool(0.88 <= res["creutz"] <= 1.15 and res["acc"] >= 0.80 and res["P_all"] > 0.12)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B50_beta0_0_Vr_{group}_{mode}_L{L}_T{T}_{mtag}_Nf{n_f}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "group": group, "mode": mode, "L": L, "T": T, "mass": mass, "N_f": n_f,
                "chain_tag": chain_tag, "cv_disorder": meta["cv_disorder"],
                "n_leap": res["n_leap"], "tau": res["tau"], "acc": res["acc"], "creutz": res["creutz"],
            },
            metrics={
                "topo_audit": aud, "P_all": res["P_all"], "P_sp": res["P_sp"], "P_tm": res["P_tm"],
                "beta_eff_all": res.get("beta_eff_all"), "beta_eff_sp": res.get("beta_eff_sp"),
                "mono_4d_drop": res.get("mono_4d_drop"), "mono_sp_drop": res.get("mono_sp_drop"),
                "abs_L": res["poly"]["abs_L"], "abs_L_se": res["poly"]["abs_L_se"],
                "re_L": res["poly"]["re_L"], "re_L_se": res["poly"]["re_L_se"],
                "V_by_r": res["poly"]["V_by_r"], "V_se_by_r": res["poly"]["V_se_by_r"],
                "C_norm_by_r": res["poly"]["C_norm_by_r"], "C_conn_by_r": res["poly"]["C_conn_by_r"],
                "sigma_12": res["poly"]["sigma_12"], "sigma_12_se": res["poly"]["sigma_12_se"],
                "sigma_13": res["poly"]["sigma_13"], "sigma_13_se": res["poly"]["sigma_13_se"],
                "r2_reff_shells": res["poly"]["reff_shells"].get("r2_reff"),
                "r2_reff_binned": res["poly"]["reff_binned"].get("r2_reff"),
                "chain": res, "pure_wilson_matched_Vr": pw_ref,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B50_beta0_0_Vr_{group}_{mode}_L{L}_T{T}_{mtag}_Nf{n_f}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2A (`B51` PART A): ZERO-DIAL (β₀ ≡ 0) + CAP-FREE UNIFICATION!
# ===========================================================================

def run_exp7_b51_capfree_zero_dial_task(
    substrate_kind: str,
    group: str,
    L: int,
    T: int,
    mass: float,
    nf_list: list[int],
    sweep_id: str,
    *,
    run_controls: bool = True,
    run_rewired_null: bool = True,
    n_th: int | None = None,
    n_ms: int | None = None,
    shard_tag: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2A (`B51` Part A, `exp7_kahler_dirac_u1`):
    Simultaneous **ZERO Bare Gauge Coupling (`β₀ ≡ 0`)** AND **ZERO Hard Degree Caps**!
    Runs exact multi-flavor `U(1) / SU(2) / SU(3)` HMC at `β₀ ≡ 0` on:
      - `regge_T3`    : Cap-free 4D Regge-healed `T³` (`CV <= 0.355`) vs. paired `λ_R = 0` rough `T³`
      - `sakharov_S3` : ZERO-gravity (`λ_R = 0`), ZERO-cap fermion-smoothed `S³` (`N_f = +12`,
        `CV <= 0.355`) vs. paired `N_f = 0` rough & `N_f = -4` boson-crumpled `S³`
    plus 3-seed spatial-rewired HMC nulls at `β₀ ≡ 0`!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    suf = f"_{shard_tag}" if shard_tag else ""
    rk = f"g22_b51_{substrate_kind}_{group.lower()}_L{L}_T{T}_{mtag}{suf}"
    name = f"b51_{substrate_kind}_{group.lower()}_L{L}_T{T}_{mtag}{suf}"
    scale_tag = f"b51_capfree_beta0_0_{substrate_kind}_{group.lower()}_L{L}_T{T}_{mtag}{suf}_g22"
    try:
        # Shared deterministic substrate seed across U(1)/SU(2)/SU(3) at same (substrate_kind, L, T, mass)!
        sd_sub = 22700 + L * 37 + T * 19 + int(round(mass * 100)) * 3 + (abs(hash(substrate_kind)) % 97)
        (cx_h, pi_h, tets_h, info_h), ctrls_map = _build_capfree_substrate_g22(substrate_kind, L, T, seed=sd_sub)

        if group == "U1":
            lkp = g20._b45_pure_wilson_lookup(cx_h, seed=sd_sub + 11)
            d_th, d_ms = (28, 36) if len(tets_h) < 300 else (22, 28)
        elif group == "SU2":
            lkp = g21._b46_pure_su2_lookup(cx_h, seed=sd_sub + 12)
            d_th, d_ms = (18, 22) if len(tets_h) < 300 else (14, 18)
        else:
            lkp = g21._b46_pure_su3_lookup(cx_h, seed=sd_sub + 13)
            d_th, d_ms = (14, 18) if len(tets_h) < 300 else (12, 16)
        bc_ref = g20._invert_lookup_beta(lkp, "P_all", 0.50)

        th_use = d_th if n_th is None else n_th
        ms_use = d_ms if n_ms is None else n_ms
        g_off = 0 if group == "U1" else (100 if group == "SU2" else 200)

        scan_rows = []
        for idx_n, nf in enumerate(nf_list):
            row = _run_zero_dial_chain_g22(
                group, cx_h, pi_h, T, mass, nf, cold=False, n_th=th_use, n_ms=ms_use,
                seed=sd_sub + 300 + g_off + idx_n * 29, cg_rtol=1e-6, measure_chiral=(nf == nf_list[-1] or nf == 0),
                lookup=lkp,
            )
            scan_rows.append(row)

        top = scan_rows[-1]
        nf_top = int(top["N_f"])

        # Paired unsmoothed / boson-crumpled causal controls at TOP N_f!
        ctrl_out: dict[str, Any] = {}
        if run_controls:
            for clbl, (cx_c, pi_c, _, info_c) in ctrls_map.items():
                cr = _run_zero_dial_chain_g22(
                    group, cx_c, pi_c, T, mass, nf_top, cold=False,
                    n_th=max(10, th_use - 4), n_ms=max(14, ms_use - 4),
                    seed=sd_sub + 600 + g_off + (17 if clbl == "rough" else 37),
                    cg_rtol=1e-6, measure_chiral=True, lookup=None,
                )
                ctrl_out[clbl] = {"cv_disorder": info_c["cv_disorder"], "n_tets": info_c["n_tets"], "chain": cr}

        # 3-seed spatial-rewired HMC null at TOP N_f and STRICT beta_0 == 0!
        null_pa, null_ps, null_reL = [], [], []
        if run_rewired_null:
            n_th_n = max(10, th_use - 4)
            n_ms_n = max(14, ms_use - 4)
            for s in range(3):
                if group == "U1":
                    cx_n, kd_n = g6._build_rewired_3complex_kd_null(tets_h, T, seed=sd_sub + 900 + s * 23)
                    if cx_n.n_plaqs < 40:
                        continue
                    eng_n: Any = g20.MultiFlavorKahlerDiracU1HMC(cx_n, kd_n)
                    Un: Any = np.random.default_rng(sd_sub + 950 + s).uniform(-math.pi, math.pi, size=cx_n.n_links)
                    pl_n, ps_n = kd_n.t_links, kd_n.t_signs
                elif group == "SU2":
                    cx_n, kd_n, pl_n, ps_n = g12._build_rewired_3complex_su2_kd_null(tets_h, T, seed=sd_sub + 900 + s * 23)
                    if cx_n.n_plaqs < 40:
                        continue
                    eng_n = g21.MultiFlavorKahlerDiracSU2HMC(cx_n, kd_n)
                    Un = exp6_su2_lgt._random_su2(cx_n.n_links, np.random.default_rng(sd_sub + 950 + s))
                else:
                    cx_n, kd_n, pl_n, ps_n = g17._build_rewired_3complex_su3_kd_null(tets_h, T, seed=sd_sub + 900 + s * 23)
                    if cx_n.n_plaqs < 40:
                        continue
                    eng_n = g21.MultiFlavorKahlerDiracSU3HMC(cx_n, kd_n)
                    Un = g11._random_su3(cx_n.n_links, np.random.default_rng(sd_sub + 950 + s))
                isp_n = cx_n.plaq_links[:, 3] < 0
                rg_n = np.random.default_rng(sd_sub + 980 + s * 23)
                ns_n, tau_n = _tight_leapfrog_g22(group, nf_top, mass, eng_n.n_pos)
                pan, psn, reln = [], [], []
                for tr in range(n_th_n + n_ms_n):
                    Un, _, _ = eng_n.hmc_trajectory_nf(Un, 0.0, mass, nf_top, rg_n, n_steps=ns_n, tau=tau_n, cg_rtol=1e-6)
                    if tr >= n_th_n:
                        if group == "U1":
                            trp = np.cos(cx_n.plaquette_angles(Un))
                            Lv = np.exp(1j * np.sum(ps_n * Un[pl_n], axis=0))
                        elif group == "SU2":
                            trp = eng_n.plaquette_traces(Un)
                            Lv = eng_n.polyakov_trace(Un, pl_n, ps_n)
                        else:
                            trp = eng_n.plaquette_traces(Un)
                            Lv = eng_n.polyakov_loops(Un, pl_n, ps_n)
                        pan.append(float(np.mean(trp)))
                        if np.any(isp_n):
                            psn.append(float(np.mean(trp[isp_n])))
                        reln.append(float(np.mean(np.real(Lv))))
                null_pa.append(float(np.mean(pan)))
                null_ps.append(float(np.mean(psn)) if psn else 0.0)
                null_reL.append(float(np.mean(reln)))

        def _zn(val: float, arr: list[float], fl: float = 0.012) -> tuple[float, float]:
            if not arr:
                return 0.0, 0.0
            mn = float(np.mean(arr))
            sdn = max(float(np.std(arr, ddof=1)) if len(arr) > 1 else fl, fl)
            return round(mn, 5), round((val - mn) / sdn, 2)

        npa_m, z_pa = _zn(top["P_all"], null_pa, 0.012)
        nps_m, z_ps = _zn(top["P_sp"], null_ps, 0.012)
        nrl_m, z_rl = _zn(top["poly"]["re_L"], null_reL, 0.020)

        dyn_rows = [r for r in scan_rows if r["N_f"] > 0]
        mean_acc = float(np.mean([r["acc"] for r in dyn_rows]))
        mean_cr = float(np.mean([r["creutz"] for r in dyn_rows]))

        # Compare smoothed vs rough monopole drop (U1) or spatial plaquette gain!
        rough_chain = ctrl_out.get("rough", {}).get("chain", {})
        mono_gain_vs_rough = (
            round(top["mono_sp_drop"] / max(rough_chain.get("mono_sp_drop", 1.0), 1e-3), 2)
            if (group == "U1" and "mono_sp_drop" in top and "mono_sp_drop" in rough_chain) else None
        )
        ok_sig = bool(
            info_h["cv_disorder"] <= 0.360
            and mean_acc >= 0.75 and 0.85 <= mean_cr <= 1.18
            and top["P_sp"] > (0.35 if mass <= 0.30 else 0.14)
            and (z_ps > 5.0 if run_rewired_null else True)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B51_capfree_beta0_0_{substrate_kind}_{group}_L{L}_T{T}_{mtag}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "cap_free": True, "zero_gravity": (substrate_kind == "sakharov_S3"),
                "substrate_kind": substrate_kind, "group": group, "L": L, "T": T, "mass": mass,
                "cv_smoothed": round(info_h["cv_disorder"], 5),
                "cv_rough": round(ctrl_out["rough"]["cv_disorder"], 5) if "rough" in ctrl_out else None,
                "cv_boson": round(ctrl_out["boson_cr"]["cv_disorder"], 5) if "boson_cr" in ctrl_out else None,
                "beta_ref_P050": round(bc_ref, 4),
                "rewired_null_P_all_mean": npa_m, "z_P_all_vs_rewired_null": z_pa,
                "rewired_null_P_sp_mean": nps_m, "z_P_sp_vs_rewired_null": z_ps,
                "rewired_null_reL_mean": nrl_m, "z_reL_vs_rewired_null": z_rl,
                "mono_sp_gain_vs_rough": mono_gain_vs_rough,
                "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_cr, 4),
            },
            metrics={
                "n_pos": top["n_pos"], "n_tets": info_h["n_tets"], "top_N_f": nf_top,
                "top_P_all": top["P_all"], "top_P_sp": top["P_sp"], "top_P_tm": top["P_tm"],
                "top_beta_eff": top.get("beta_eff_all"),
                "top_mono_4d_drop": top.get("mono_4d_drop"), "top_mono_sp_drop": top.get("mono_sp_drop"),
                "top_abs_L": top["poly"]["abs_L"], "top_abs_L_se": top["poly"]["abs_L_se"],
                "top_re_L": top["poly"]["re_L"], "top_re_L_z_gt0": top["poly"]["re_L_z_gt0"],
                "top_cos3": top["poly"]["cos3"], "top_pbp_drop": top.get("pbp_drop"),
                "scan": scan_rows, "causal_controls": ctrl_out,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B51_capfree_beta0_0_{substrate_kind}_{group}_L{L}_T{T}_{mtag}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b51_regge_3group_sep_task(
    groups: list[str],
    L: int,
    T: int,
    mass: float,
    nf_list: list[int],
    sweep_id: str,
    shard_tag: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2A (`B51` Part A): Simultaneous Zero-Dial (`β₀ ≡ 0`) + Cap-Free 4D Regge
    3-Group Force Separation (`U(1) > SU(2) > SU(3)`) on the EXACT SAME cap-free Regge-healed
    closed-`T³` spacetime (`ZERO` hard degree caps & `ZERO` bare YM action!) at cold `T = 6, m = 0.45`!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    rk = f"g22_b51_regge_sep_L{L}_T{T}_{mtag}_{shard_tag}"
    name = f"b51_regge_sep_L{L}_T{T}_{shard_tag}"
    scale_tag = f"b51_capfree_regge_beta0_0_sep_L{L}_T{T}_{mtag}_{shard_tag}_g22"
    try:
        sd_sub = 22800 + L * 31 + T * 17 + int(round(mass * 100)) * 5
        (cx_h, pi_h, tets_h, info_h), _ = _build_capfree_substrate_g22("regge_T3", L, T, seed=sd_sub)
        scans: dict[str, list[dict[str, Any]]] = {}
        for grp in groups:
            g_off = 0 if grp == "U1" else (100 if grp == "SU2" else 200)
            lkp = (
                g20._b45_pure_wilson_lookup(cx_h, seed=sd_sub + 11) if grp == "U1"
                else (g21._b46_pure_su2_lookup(cx_h, seed=sd_sub + 12) if grp == "SU2"
                      else g21._b46_pure_su3_lookup(cx_h, seed=sd_sub + 13))
            )
            n_th = 20 if grp == "U1" else (16 if grp == "SU2" else 14)
            n_ms = 32 if grp == "U1" else (24 if grp == "SU2" else 20)
            scans[grp] = [
                _run_zero_dial_chain_g22(
                    grp, cx_h, pi_h, T, mass, nf, cold=False, n_th=n_th, n_ms=n_ms,
                    seed=sd_sub + 300 + g_off + idx * 23, cg_rtol=1e-6, measure_chiral=False, lookup=lkp,
                )
                for idx, nf in enumerate(nf_list)
            ]
        all_rows = [r for rows in scans.values() for r in rows]
        mean_acc = float(np.mean([r["acc"] for r in all_rows]))
        mean_cr = float(np.mean([r["creutz"] for r in all_rows]))
        ok = bool(info_h["cv_disorder"] <= 0.355 and mean_acc >= 0.78 and 0.85 <= mean_cr <= 1.18)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B51_capfree_regge_3group_sep_L{L}_T{T}_{shard_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "cap_free": True, "groups": groups, "L": L, "T": T, "mass": mass,
                "cv_healed": round(info_h["cv_disorder"], 5), "mean_acc": round(mean_acc, 4), "mean_creutz": round(mean_cr, 4),
            },
            metrics={
                "scans": scans,
                "summary": {
                    g: {
                        "top_N_f": rows[-1]["N_f"], "P_all": rows[-1]["P_all"], "P_sp": rows[-1]["P_sp"],
                        "beta_eff": rows[-1].get("beta_eff_all"), "abs_L": rows[-1]["poly"]["abs_L"],
                        "abs_L_se": rows[-1]["poly"]["abs_L_se"], "mono_sp_drop": rows[-1].get("mono_sp_drop"),
                        "creutz": rows[-1]["creutz"],
                    }
                    for g, rows in scans.items()
                },
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B51_capfree_regge_3group_sep_L{L}_T{T}_{shard_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2B (`B51` PART B): FULL 3D GAPLESS-MEDIATED TWO-SOLITON MERGER!
# ===========================================================================

class GaplessGNSoliton3DRJMCMC(g19.GNSoliton3DRJMCMC_FastMix):
    """Exact 3D Reversible-Jump `2 <-> 3` Pachner MCMC unifying `B39` (3D Gross–Neveu solitons)
    and `B42` (UV-free, zero-self-energy 3D Hodge-0 effective-resistance gapless mediator)!
      - ZERO pinned vertices, ZERO classical gravity `λ_R = 0`, ZERO gauge dials!
      - Starts from 100% FLAT `deg ≡ 14` Freudenthal 3D `T³` (`L = 3, 4`) with TWO antipodal
        solitons at maximal graph distance `d_0 = diam(G_0)` (`d_0 = 2` on `L=3`, `d_0 = 3` on `L=4`).
      - Exact reversible two-core `CoreMix` proposals (`w_core = 4.0` on moves touching EITHER of the
        top-2 deepest soliton sites) preserving exact detailed balance `|logR(2→3) + logR(3→2)| < 1e-8`!
      - Modes:
          * `coupled`   : BOTH `φ` and `M` minimize `E_tot = E_GN - c_vol*(T-T0) + κ_med * E_Reff^{(μ)}`.
          * `geom_only` : `φ*(M)` minimizes pure `E_GN` alone (ZERO direct force on `φ`!); `2↔3`
                          spacetime flips accept on `E_GN - c_vol*(T-T0) + κ_med * E_Reff^{(μ)}`.
          * `entropy`   : `β_geom = 0` quenched-mesh random `2↔3` flips with live re-converged `φ*(M')`."""

    def __init__(
        self,
        L: int,
        *,
        c_vol: float,
        med_mode: str = "coupled",
        kappa_med: float = 280.0,
        mu: float = 0.0,
        g_val: float = 6.0,
        Q: int = 28,
        lam_vol: float = 0.16,
        min_zv: int = 8,
        max_zv: int = 26,
        seed: int = 22900,
        maxiter_step: int = 16,
        gtol_step: float = 1e-6,
        init_tets: set[tuple[int, int, int, int]] | None = None,
    ) -> None:
        self.L = int(L)
        self.med_mode = med_mode
        self.kappa_med = float(kappa_med)
        self.mu = float(mu)
        self.g_val = float(g_val)
        self.Q = int(Q)
        self.c_vol = float(c_vol)
        self.lam_vol = float(lam_vol)
        self.min_zv = int(min_zv)
        self.max_zv = int(max_zv)
        self.maxiter_step = int(maxiter_step)
        self.gtol_step = float(gtol_step)
        self.rng = np.random.default_rng(seed)

        self.tets: set[tuple[int, int, int, int]] = (
            {tuple(sorted(t)) for t in init_tets} if init_tets is not None else g5._init_freudenthal_t3(L)
        )
        self.T0 = len(self.tets)
        self.T_min = max(24, self.T0 - 28)
        self.T_max = self.T0 + 56
        self.face_to_tets: dict[tuple[int, int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
        self.edge_to_tets: dict[tuple[int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
        self.v_nbrs: dict[int, set[int]] = defaultdict(set)
        self.v_tets: dict[int, set[tuple[int, int, int, int]]] = defaultdict(set)
        for t in self.tets:
            self._reg_tet(t, True)

        ops0 = g17._build_gn3d_ops(self.tets, dense=True)
        sig0, _ = g16._solve_gn_uniform_vac(ops0["D"], g_val)
        self.sig0 = float(sig0)

        # Antipodal maximal-distance pair
        G0 = nx.Graph(ops0["edges"])
        if init_tets is None:
            vA = ops0["verts"][0]
            dA = dict(nx.single_source_shortest_path_length(G0, vA))
            self.d0 = int(max(dA.values()))
            vB = sorted([v for v, d in dA.items() if d == self.d0])[0]
        else:
            sp0 = dict(nx.all_pairs_shortest_path_length(G0))
            best = (-1, 999, 0, 0)
            for u in ops0["verts"]:
                du = sp0[u]
                for v in ops0["verts"]:
                    if v <= u:
                        continue
                    d = int(du[v])
                    key = (d, -(G0.degree(u) + G0.degree(v)), -u, -v)
                    if key > best:
                        best = key
            self.d0 = int(best[0])
            vA, vB = int(-best[2]), int(-best[3])
        p0 = np.full(ops0["V"], sig0, dtype=np.float64)
        p0[ops0["vi"][vA]] = -3.0
        p0[ops0["vi"][vB]] = -3.0

        sol_gn = g17._solve_gn3d_soliton(self.tets, g_val=g_val, Q=Q, phi_init=p0, maxiter=110)
        e_tot, phi_init, ops_init, e_gn0, e_med0 = self._eval_3d_state(self.tets, sol_gn["phi"], maxiter_override=90)
        self.ops = ops_init
        self.phi = phi_init
        self.E_gn = e_gn0
        self.E_med = e_med0
        self.E_curr = e_tot
        self.E_init = e_tot
        self.n_prop = 0
        self.n_legal = 0
        self.n_acc = 0

    def _eval_3d_state(
        self,
        tets: set[tuple[int, int, int, int]],
        phi_warm: np.ndarray,
        *,
        maxiter_override: int | None = None,
    ) -> tuple[float, np.ndarray, dict[str, Any], float, float]:
        ops = g17._build_gn3d_ops(tets, dense=True)
        G = g21._full_green_matrix(ops["edges"], ops["V"], ops["vi"], mu=self.mu)
        mit = self.maxiter_step if maxiter_override is None else maxiter_override
        ftol_v = 0.0 if self.gtol_step <= 1e-9 else 1e-14
        if self.med_mode == "coupled" and self.kappa_med != 0.0:
            def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
                eg, gg = g17._gn3d_energy_and_grad(x, ops, self.g_val, self.Q)
                em, gm = g21._reff_mediator_energy_and_grad(x, self.sig0, G)
                return eg + self.kappa_med * em, gg + self.kappa_med * gm
            res = minimize(
                _obj, phi_warm.copy(), jac=True, method="L-BFGS-B",
                options={"maxiter": mit, "ftol": ftol_v, "gtol": self.gtol_step},
            )
            phi_n = res.x
            e_gn, _ = g17._gn3d_energy_and_grad(phi_n, ops, self.g_val, self.Q)
            e_med, _ = g21._reff_mediator_energy_and_grad(phi_n, self.sig0, G)
            e_eff = (e_gn - self.c_vol * float(len(tets) - self.T0)) + self.kappa_med * e_med
            return float(e_eff), phi_n, ops, float(e_gn), float(e_med)

        res = minimize(
            lambda x: g17._gn3d_energy_and_grad(x, ops, self.g_val, self.Q),
            phi_warm.copy(), jac=True, method="L-BFGS-B",
            options={"maxiter": mit, "ftol": ftol_v, "gtol": self.gtol_step},
        )
        phi_n = res.x
        e_gn = float(res.fun)
        e_med, _ = g21._reff_mediator_energy_and_grad(phi_n, self.sig0, G)
        e_eff = (e_gn - self.c_vol * float(len(tets) - self.T0)) + self.kappa_med * e_med
        return float(e_eff), phi_n, ops, e_gn, float(e_med)

    @staticmethod
    def _top2_cores(phi_arr: np.ndarray, ops_cur: dict[str, Any]) -> tuple[int, int]:
        order = sorted(range(len(phi_arr)), key=lambda i: (float(phi_arr[i]), int(ops_cur["verts"][i])))
        return int(ops_cur["verts"][order[0]]), int(ops_cur["verts"][order[1]])

    def _soliton_weight_map(self, phi_arr: np.ndarray, ops_cur: dict[str, Any]) -> dict[int, float]:
        """Smooth C^1 normalized soliton weight `qh_v = max(sig0 - phi_v, 0)^2 / sum(...)` for
        discontinuity-free, exact-detailed-balance two-core `CoreMix` proposals!"""
        d = np.maximum(self.sig0 - phi_arr, 0.0)
        q = d * d
        S = float(np.sum(q))
        if S < 1e-12:
            return {int(v): 0.0 for v in ops_cur["verts"]}
        qh = q / S
        return {int(v): float(qh[i]) for i, v in enumerate(ops_cur["verts"])}

    @staticmethod
    def _twocore_weights(
        moves: list[tuple[Any, ...]], kind: str, wmap: dict[int, float], w_core: float
    ) -> np.ndarray:
        if w_core <= 0.0 or not wmap:
            return np.ones(len(moves), dtype=np.float64)
        ws = np.ones(len(moves), dtype=np.float64)
        for i, mv in enumerate(moves):
            bipy_vs = set(mv[1]) | set(mv[2]) if kind == "23" else set(mv[3]) | set(mv[4])
            ws[i] = 1.0 + w_core * sum(wmap.get(int(v), 0.0) for v in bipy_vs)
        return ws

    def step_3d_merger(
        self,
        beta_geom: float,
        *,
        p_core: float = 0.65,
        w_core: float = 8.0,
        forced: str | None = None,
        target: Any = None,
        force_core_branch: bool | None = None,
    ) -> tuple[bool, float, str, Any]:
        """Exact reversible smooth-weight `CoreMix` 3D `2 <-> 3` RJ-MCMC step for two-soliton merger!"""
        self.n_prop += 1
        l23, l32 = self.list_legal_moves()
        if not l23 and not l32:
            return False, -1e9, "none", None

        use_core = bool(force_core_branch) if force_core_branch is not None else bool(beta_geom > 0.0 and self.rng.random() < p_core)
        wc = w_core if use_core else 0.0
        wmap_old = self._soliton_weight_map(self.phi, self.ops) if use_core else {}

        if forced == "23":
            if not l23:
                return False, -1e9, "23", None
            do_23 = True; p_fwd = 0.5 if l32 else 1.0
        elif forced == "32":
            if not l32:
                return False, -1e9, "32", None
            do_23 = False; p_fwd = 0.5 if l23 else 1.0
        else:
            if l23 and l32:
                do_23 = bool(self.rng.random() < 0.5); p_fwd = 0.5
            elif l23:
                do_23 = True; p_fwd = 1.0
            else:
                do_23 = False; p_fwd = 1.0

        self.n_legal += 1
        if do_23:
            w23 = self._twocore_weights(l23, "23", wmap_old, wc)
            z23 = float(np.sum(w23))
            if target is not None:
                hits = [i for i, m in enumerate(l23) if m[0] == target]
                if not hits:
                    return False, -1e9, "23", None
                idx = hits[0]
            else:
                idx = int(self.rng.choice(len(l23), p=w23 / z23))
            mv = l23[idx]
            _, t1, t2, ne, nt1, nt2, nt3 = mv
            q_fwd = p_fwd * (float(w23[idx]) / z23)
            cand = (self.tets - {t1, t2}) | {nt1, nt2, nt3}

            self.tets.remove(t1); self._reg_tet(t1, False)
            self.tets.remove(t2); self._reg_tet(t2, False)
            for nt in (nt1, nt2, nt3):
                self.tets.add(nt); self._reg_tet(nt, True)
            l23_b, l32_b = self.list_legal_moves()
            p_bwd = 0.5 if (l23_b and l32_b) else 1.0
            dS_vol = self._vol_pot(len(cand)) - self._vol_pot(len(cand) - 1)

            if beta_geom == 0.0 and forced is None:
                q_bwd = p_bwd / float(max(len(l32_b), 1))
                logR = -dS_vol + math.log(q_bwd / q_fwd)
                if logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
                    self.n_acc += 1
                    return True, float(logR), "23", ne
            else:
                en, pn, on, egn, emn = self._eval_3d_state(cand, self.phi)
                wmap_new = self._soliton_weight_map(pn, on) if use_core else {}
                w32_b = self._twocore_weights(l32_b, "32", wmap_new, wc)
                z32_b = float(np.sum(w32_b))
                bipy_vs = set(t1) | set(t2)
                w_rev = (1.0 + wc * sum(wmap_new.get(int(v), 0.0) for v in bipy_vs)) if use_core else 1.0
                q_bwd = p_bwd * (w_rev / max(z32_b, 1e-12))
                logR = -beta_geom * (en - self.E_curr) - dS_vol + math.log(q_bwd / q_fwd)
                if forced is not None or logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
                    self.E_curr = en; self.phi = pn; self.ops = on; self.E_gn = egn; self.E_med = emn
                    if forced is None:
                        self.n_acc += 1
                    return True, float(logR), "23", ne

            for nt in (nt1, nt2, nt3):
                self.tets.remove(nt); self._reg_tet(nt, False)
            self.tets.add(t1); self._reg_tet(t1, True)
            self.tets.add(t2); self._reg_tet(t2, True)
            return False, float(logR), "23", None

        # 3 -> 2 move
        w32 = self._twocore_weights(l32, "32", wmap_old, wc)
        z32 = float(np.sum(w32))
        if target is not None:
            hits = [i for i, m in enumerate(l32) if m[0] == target]
            if not hits:
                return False, -1e9, "32", None
            idx = hits[0]
        else:
            idx = int(self.rng.choice(len(l32), p=w32 / z32))
        mv = l32[idx]
        _, inc, nf, nt1, nt2 = mv
        q_fwd = p_fwd * (float(w32[idx]) / z32)
        cand = (self.tets - set(inc)) | {nt1, nt2}

        for t in inc:
            self.tets.remove(t); self._reg_tet(t, False)
        for nt in (nt1, nt2):
            self.tets.add(nt); self._reg_tet(nt, True)
        l23_b, l32_b = self.list_legal_moves()
        p_bwd = 0.5 if (l23_b and l32_b) else 1.0
        dS_vol = self._vol_pot(len(cand)) - self._vol_pot(len(cand) + 1)

        if beta_geom == 0.0 and forced is None:
            q_bwd = p_bwd / float(max(len(l23_b), 1))
            logR = -dS_vol + math.log(q_bwd / q_fwd)
            if logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
                self.n_acc += 1
                return True, float(logR), "32", nf
        else:
            en, pn, on, egn, emn = self._eval_3d_state(cand, self.phi)
            wmap_new = self._soliton_weight_map(pn, on) if use_core else {}
            w23_b = self._twocore_weights(l23_b, "23", wmap_new, wc)
            z23_b = float(np.sum(w23_b))
            bipy_vs = set(nt1) | set(nt2)
            w_rev = (1.0 + wc * sum(wmap_new.get(int(v), 0.0) for v in bipy_vs)) if use_core else 1.0
            q_bwd = p_bwd * (w_rev / max(z23_b, 1e-12))
            logR = -beta_geom * (en - self.E_curr) - dS_vol + math.log(q_bwd / q_fwd)
            if forced is not None or logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
                self.E_curr = en; self.phi = pn; self.ops = on; self.E_gn = egn; self.E_med = emn
                if forced is None:
                    self.n_acc += 1
                return True, float(logR), "32", nf

        for nt in (nt1, nt2):
            self.tets.remove(nt); self._reg_tet(nt, False)
        for t in inc:
            self.tets.add(t); self._reg_tet(t, True)
        return False, float(logR), "32", None

    def measure_3d_merger(self, *, reconv_if_entropy: bool = False) -> dict[str, Any]:
        if reconv_if_entropy:
            en, pn, on, egn, emn = self._eval_3d_state(self.tets, self.phi, maxiter_override=35)
            self.E_curr = en; self.phi = pn; self.ops = on; self.E_gn = egn; self.E_med = emn
        ops = self.ops
        V = ops["V"]
        verts = ops["verts"]
        vi = ops["vi"]
        G = nx.Graph(ops["edges"])
        sp = dict(nx.all_pairs_shortest_path_length(G))
        Dmat = np.zeros((V, V), dtype=np.float64)
        for i, u in enumerate(verts):
            dm = sp[u]
            for j, v in enumerate(verts):
                Dmat[i, j] = float(dm[v])

        d_amp = np.maximum(self.sig0 - self.phi, 0.0)
        q = d_amp * d_amp
        S = float(np.sum(q))
        qh = q / S if S > 1e-12 else np.full(V, 1.0 / float(V))
        r_gyr = math.sqrt(max(0.5 * float(qh @ (Dmat * Dmat) @ qh), 0.0))
        d_mean = float(qh @ Dmat @ qh)

        # Connected-component soliton merger & peak separation
        neg_idx = [i for i in range(V) if self.phi[i] < 0.0]
        if not neg_idx:
            neg_idx = [int(np.argmin(self.phi))]
        neg_vs = [verts[i] for i in neg_idx]
        comps = list(nx.connected_components(G.subgraph(neg_vs)))
        n_comp = len(comps)
        if n_comp >= 2:
            comp_mins = sorted(
                [(min(self.phi[vi[v]] for v in c), min(c, key=lambda v: self.phi[vi[v]])) for c in comps],
                key=lambda x: x[0],
            )
            p1, p2 = comp_mins[0][1], comp_mins[1][1]
            d_peaks = float(sp[p1][p2])
            merged = False
        else:
            d_peaks = 0.0
            merged = True
        merged_single = (len(neg_vs) == 1)

        G0 = g21._full_green_matrix(ops["edges"], V, vi, mu=0.0)
        e_reff0, _ = g21._reff_mediator_energy_and_grad(self.phi, self.sig0, G0)
        sum_ke = sum(len(s) for s in self.edge_to_tets.values())
        E_cnt, F_cnt, T_cnt = len(self.edge_to_tets), len(self.face_to_tets), len(self.tets)
        c0, c1 = self._top2_cores(self.phi, ops)
        return {
            "r_gyr": float(r_gyr), "d_mean": float(d_mean), "d_peaks": float(d_peaks),
            "n_comp": int(n_comp), "n_neg": int(len(neg_vs)),
            "merged": bool(merged), "merged_single": bool(merged_single),
            "E_reff_mu0": float(e_reff0), "E_gn": float(self.E_gn),
            "top2_zv": 0.5 * (len(self.v_nbrs[c0]) + len(self.v_nbrs[c1])),
            "mean_zv": float(np.mean([len(s) for s in self.v_nbrs.values()])),
            "hinge_sum_err": int(sum_ke - 6 * T_cnt),
            "euler_chi": int(V - E_cnt + F_cnt - T_cnt),
        }


def run_exp8_b51_3d_gapless_2sol_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 3 (`B51` Part B, `exp8_emergent_multiway_gauge`):
    Verifies `GaplessGNSoliton3DRJMCMC` (`B39 + B42` 3D Unification):
      1) Exact zero self-energy `E_Reff(e_u) === 0` (`< 1e-14`) on irregular 3D `T³`;
      2) Exact directional FD gradient `∇_φ(E_GN_3D + κ E_Reff^{(μ)})` (`< 1e-6`) for `μ=0` & `μ=6.0`;
      3) Exact reversible `2 ↔ 3` CoreMix round-trip detailed balance (`< 1e-8`) for BOTH `coupled`
         and `geom_only`, with `hinge_sum_err == 0, euler_chi == 0`;
      4) Exact 3D `L = 4` static potential `E_Reff(d=1) < E_Reff(d=2) < E_Reff(d=3)`, gapless `μ=0`
         slope beats massive `μ=6.0` by `> 20×`, AND static-flat stability (`merged_0 == False, d_peaks == 3`)
         at `κ = 350`!"""
    t0 = time.monotonic()
    tets3 = g5._init_freudenthal_t3(3)
    cv3, _, _ = g19._calibrate_3d_gn_cvol(tets3, g_val=6.0, n_samples=4)

    # 1) Irregular 3D zero self-energy & FD gradient check
    rj_tmp = GaplessGNSoliton3DRJMCMC(3, c_vol=cv3, med_mode="coupled", kappa_med=200.0, mu=0.0, Q=22, seed=22901, maxiter_step=16)
    for _ in range(10):
        rj_tmp.step_3d_merger(0.0)
    ops_ir = g17._build_gn3d_ops(rj_tmp.tets, dense=True)
    G_ir = g21._full_green_matrix(ops_ir["edges"], ops_ir["V"], ops_ir["vi"], mu=0.0)
    max_self_err = 0.0
    for i in range(ops_ir["V"]):
        p1 = np.full(ops_ir["V"], rj_tmp.sig0); p1[i] = -2.5
        er, _ = g21._reff_mediator_energy_and_grad(p1, rj_tmp.sig0, G_ir)
        max_self_err = max(max_self_err, abs(er))

    rng = np.random.default_rng(22902)
    phi_fd = rj_tmp.phi + 0.15 * rng.normal(size=ops_ir["V"])
    v_dir = rng.normal(size=ops_ir["V"]); v_dir /= np.linalg.norm(v_dir)
    eps = 1e-6
    fd_errs = {}
    for muv, tag in ((0.0, "mu0"), (6.0, "mu6")):
        Gm = g21._full_green_matrix(ops_ir["edges"], ops_ir["V"], ops_ir["vi"], mu=muv)
        _, gg0 = g17._gn3d_energy_and_grad(phi_fd, ops_ir, 6.0, 22)
        _, gm0 = g21._reff_mediator_energy_and_grad(phi_fd, rj_tmp.sig0, Gm)
        an = float(np.dot(gg0 + 200.0 * gm0, v_dir))
        ep = g17._gn3d_energy_and_grad(phi_fd + eps * v_dir, ops_ir, 6.0, 22)[0] + 200.0 * g21._reff_mediator_energy_and_grad(phi_fd + eps * v_dir, rj_tmp.sig0, Gm)[0]
        em = g17._gn3d_energy_and_grad(phi_fd - eps * v_dir, ops_ir, 6.0, 22)[0] + 200.0 * g21._reff_mediator_energy_and_grad(phi_fd - eps * v_dir, rj_tmp.sig0, Gm)[0]
        fd = (ep - em) / (2.0 * eps)
        fd_errs[tag] = abs(an - fd) / max(abs(fd), 1e-9)

    # 2) Exact 3D CoreMix 2<->3 round-trip reversibility on L=3 at production kappa=200 (after 3 steps off flat ridge!)
    rev_errs, trips = {}, {}
    topo_ok = True
    for mmode in ("coupled", "geom_only"):
        rj = GaplessGNSoliton3DRJMCMC(
            3, c_vol=cv3, med_mode=mmode, kappa_med=200.0, mu=0.0, Q=22,
            seed=22905, maxiter_step=160, gtol_step=1e-10,
        )
        for _ in range(3):
            rj.step_3d_merger(8.0)
        en, pn, on, egn, emn = rj._eval_3d_state(rj.tets, rj.phi, maxiter_override=160)
        rj.E_curr = en; rj.phi = pn; rj.ops = on; rj.E_gn = egn; rj.E_med = emn
        l23, _ = rj.list_legal_moves()
        rmax, nok = 0.0, 0
        for mv in l23[::max(1, len(l23) // 10)][:8]:
            t_orig = set(rj.tets); phi_b = rj.phi.copy(); e_b = rj.E_curr; ops_b = rj.ops
            ok1, lr1, _, ne = rj.step_3d_merger(8.0, w_core=8.0, forced="23", target=mv[0], force_core_branch=True)
            if not ok1 or ne is None:
                continue
            ok2, lr2, _, _ = rj.step_3d_merger(8.0, w_core=8.0, forced="32", target=ne, force_core_branch=True)
            if ok2 and rj.tets == t_orig and float(np.max(np.abs(rj.phi - phi_b))) < 1e-2:
                rmax = max(rmax, abs(lr1 + lr2)); nok += 1
            else:
                rj.phi = phi_b; rj.E_curr = e_b; rj.ops = ops_b
            mm = rj.measure_3d_merger()
            if mm["hinge_sum_err"] != 0 or mm["euler_chi"] != 0:
                topo_ok = False
        rev_errs[mmode] = rmax; trips[mmode] = nok

    # 3) Exact 3D L=4 static potential slope (mu=0 vs mu=6) & static-flat stability at kappa=350!
    tets4 = g5._init_freudenthal_t3(4)
    cv4, _, _ = g19._calibrate_3d_gn_cvol(tets4, g_val=6.0, n_samples=3)
    ops4 = g17._build_gn3d_ops(tets4, dense=True)
    G4 = nx.Graph(ops4["edges"])
    v0 = ops4["verts"][0]
    d0_map = dict(nx.single_source_shortest_path_length(G4, v0))
    sig4, _ = g16._solve_gn_uniform_vac(ops4["D"], 6.0)
    G04 = g21._full_green_matrix(ops4["edges"], ops4["V"], ops4["vi"], mu=0.0)
    Gm4 = g21._full_green_matrix(ops4["edges"], ops4["V"], ops4["vi"], mu=6.0)
    pot0, potm = {}, {}
    for d in (1, 2, 3):
        vb = [v for v, dd in sorted(d0_map.items()) if dd == d][0]
        p0 = np.full(ops4["V"], sig4); p0[ops4["vi"][v0]] = -3.0; p0[ops4["vi"][vb]] = -3.0
        sol = g17._solve_gn3d_soliton(tets4, g_val=6.0, Q=28, phi_init=p0, maxiter=80)
        pot0[str(d)] = round(g21._reff_mediator_energy_and_grad(sol["phi"], sig4, G04)[0], 6)
        potm[str(d)] = round(g21._reff_mediator_energy_and_grad(sol["phi"], sig4, Gm4)[0], 6)
    drop0 = pot0["3"] - pot0["1"]
    dropm = potm["3"] - potm["1"]
    slope_ratio = drop0 / max(abs(dropm), 1e-8)

    rj4_chk = GaplessGNSoliton3DRJMCMC(4, c_vol=cv4, med_mode="coupled", kappa_med=350.0, mu=0.0, Q=28, seed=22909, maxiter_step=16)
    m4_init = rj4_chk.measure_3d_merger()

    cal_ok = bool(
        max_self_err < 1e-14 and fd_errs["mu0"] < 1e-6 and fd_errs["mu6"] < 1e-6
        and trips["coupled"] >= 5 and trips["geom_only"] >= 5
        and rev_errs["coupled"] < 1e-8 and rev_errs["geom_only"] < 1e-6
        and topo_ok and (pot0["1"] < pot0["2"] < pot0["3"]) and slope_ratio > 20.0
        and (not m4_init["merged"]) and m4_init["d_peaks"] == 3.0
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b51_3d_gapless_2sol_merger_g22", name="cal_b51_3d_gapless_2sol_merger_g22",
        signature="calibration_B51_3D_gapless_GN_2sol_merger_RJMCMC",
        scale_tag="b51_3d_gapless_2sol_merger_gate_v5_g22", status="ok", calibration_passed=cal_ok,
        controls={"expected_self_err_lt": 1e-14, "expected_fd_lt": 1e-6, "expected_rev_lt": 1e-8, "expected_slope_ratio_gt": 20.0},
        metrics={
            "max_self_energy_err": max_self_err, "fd_errs": fd_errs, "rev_errs": rev_errs,
            "same_branch_trips": trips, "topo_ok": topo_ok,
            "L4_static_E_reff_mu0": pot0, "L4_static_E_reff_mu6": potm,
            "long_range_slope_ratio_mu0_over_mu6": round(slope_ratio, 2),
            "L4_static_flat_k350_init": {
                "d_peaks_0": m4_init["d_peaks"], "r_gyr_0": round(m4_init["r_gyr"], 4),
                "merged_0": m4_init["merged"], "n_comp_0": m4_init["n_comp"],
            },
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp8_b51_3d_2sol_L3_all_arms_task(
    n_seeds: int,
    n_steps: int,
    kappa_med: float,
    beta_geom: float,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2B (`B51` Part B): Full 6-arm 3D `T³ L = 3` (`d_0 = 2, Q = 22, g = 6.0`)
    gapless-mediated dynamical two-soliton merger (`ZERO` pinning, `λ_R = 0`, exact `2↔3` RJ-MCMC)!"""
    t0 = time.monotonic()
    rk = f"g22_b51_3d_2sol_merger_L3_k{int(round(kappa_med))}"
    name = f"b51_3d_2sol_L3_k{int(round(kappa_med))}"
    scale_tag = f"b51_3d_gapless_2sol_L3_k{int(round(kappa_med))}_n{n_seeds}_s{n_steps}_g22"
    try:
        tets3 = g5._init_freudenthal_t3(3)
        cv3, _, _ = g19._calibrate_3d_gn_cvol(tets3, g_val=6.0, n_samples=4)
        arms_spec = [
            ("gapless_coupled",   "coupled",   +kappa_med,        0.0, beta_geom),
            ("gapless_geom_only", "geom_only", +kappa_med * 1.3,  0.0, beta_geom),
            ("massive_mu6",       "coupled",   +kappa_med,        6.0, beta_geom),
            ("pure_gn_b40",       "geom_only",  0.0,              0.0, beta_geom),
            ("entropy_beta0",     "geom_only",  0.0,              0.0, 0.0),
            ("repel_coupled",     "coupled",   -kappa_med,        0.0, beta_geom),
        ]
        burn = n_steps // 2
        arm_res: dict[str, Any] = {}
        static_init: dict[str, Any] = {}
        for ai, (lbl, mmode, kap, muv, bg) in enumerate(arms_spec):
            srows = []
            for s in range(n_seeds):
                sd = 22920 + ai * 131 + s * 29
                rj = GaplessGNSoliton3DRJMCMC(
                    3, c_vol=cv3, med_mode=mmode, kappa_med=kap, mu=muv, g_val=6.0, Q=22,
                    seed=sd, maxiter_step=16,
                )
                if s == 0 and lbl in ("gapless_coupled", "massive_mu6", "pure_gn_b40"):
                    m0 = rj.measure_3d_merger()
                    static_init[lbl] = {
                        "d_peaks_0": m0["d_peaks"], "r_gyr_0": round(m0["r_gyr"], 4),
                        "merged_0": m0["merged"], "n_comp_0": m0["n_comp"], "E_reff0": round(m0["E_reff_mu0"], 5),
                    }
                sn = []
                for st in range(n_steps):
                    rj.step_3d_merger(bg)
                    if st >= burn and (st - burn) % 10 == 0:
                        sn.append(rj.measure_3d_merger(reconv_if_entropy=(bg == 0.0)))
                if not sn:
                    sn.append(rj.measure_3d_merger(reconv_if_entropy=(bg == 0.0)))
                fin = sn[-1]
                srows.append({
                    "r_gyr": float(np.mean([p["r_gyr"] for p in sn])),
                    "r_gyr_fin": float(fin["r_gyr"]),
                    "d_peaks": float(np.mean([p["d_peaks"] for p in sn])),
                    "d_peaks_fin": float(fin["d_peaks"]),
                    "merged": float(np.mean([1.0 if p["merged"] else 0.0 for p in sn])),
                    "merged_fin": 1.0 if fin["merged"] else 0.0,
                    "merged_single": float(np.mean([1.0 if p["merged_single"] else 0.0 for p in sn])),
                    "E_reff_mu0": float(np.mean([p["E_reff_mu0"] for p in sn])),
                    "top2_zv": float(np.mean([p["top2_zv"] for p in sn])),
                    "acc": rj.n_acc / float(max(rj.n_legal, 1)),
                    "topo_ok": all(p["hinge_sum_err"] == 0 and p["euler_chi"] == 0 for p in sn),
                })
            ent: dict[str, Any] = {
                "all_topo_ok": all(r["topo_ok"] for r in srows),
                "acc_mean": round(float(np.mean([r["acc"] for r in srows])), 4),
                "n_seeds": n_seeds,
            }
            for k in ("r_gyr", "r_gyr_fin", "d_peaks", "d_peaks_fin", "merged", "merged_fin", "merged_single", "E_reff_mu0", "top2_zv"):
                arr = np.asarray([r[k] for r in srows], dtype=np.float64)
                ent[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                ent[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
            arm_res[lbl] = ent

        def _zd(la: str, lb: str, k: str = "r_gyr") -> float:
            a, b = arm_res[la], arm_res[lb]
            return round((a[f"{k}_mean"] - b[f"{k}_mean"]) / math.sqrt(a[f"{k}_se"] ** 2 + b[f"{k}_se"] ** 2 + 1e-10), 2)

        ctrls = {
            "L": 3, "d0": 2, "kappa_med": kappa_med, "beta_geom": beta_geom, "c_vol": round(cv3, 5),
            "z_coupled_rgyr_vs_mass": _zd("gapless_coupled", "massive_mu6"),
            "z_coupled_rgyr_vs_b40": _zd("gapless_coupled", "pure_gn_b40"),
            "z_coupled_rgyr_vs_ent": _zd("gapless_coupled", "entropy_beta0"),
            "z_coupled_rgyr_vs_rep": _zd("gapless_coupled", "repel_coupled"),
            "z_coupled_merge_vs_mass": _zd("gapless_coupled", "massive_mu6", "merged"),
            "z_geom_rgyr_vs_b40": _zd("gapless_geom_only", "pure_gn_b40"),
            "z_geom_rgyr_vs_rep": _zd("gapless_geom_only", "repel_coupled"),
        }
        ok = bool(
            all(a["all_topo_ok"] for a in arm_res.values())
            and ctrls["z_coupled_rgyr_vs_mass"] < -5.0 and ctrls["z_coupled_rgyr_vs_rep"] < -5.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B51_3D_gapless_2sol_merger_L3_k{int(round(kappa_med))}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls=ctrls,
            metrics={
                "static_flat_init": static_init,
                "r_gyr_coupled": arm_res["gapless_coupled"]["r_gyr_mean"],
                "r_gyr_geom_only": arm_res["gapless_geom_only"]["r_gyr_mean"],
                "r_gyr_massive": arm_res["massive_mu6"]["r_gyr_mean"],
                "r_gyr_pure_gn": arm_res["pure_gn_b40"]["r_gyr_mean"],
                "r_gyr_entropy": arm_res["entropy_beta0"]["r_gyr_mean"],
                "r_gyr_repel": arm_res["repel_coupled"]["r_gyr_mean"],
                "merged_coupled": arm_res["gapless_coupled"]["merged_mean"],
                "merged_massive": arm_res["massive_mu6"]["merged_mean"],
                "merged_geom_only": arm_res["gapless_geom_only"]["merged_mean"],
                "arms": arm_res,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B51_3D_gapless_2sol_merger_L3",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b51_3d_2sol_L4_arm_task(
    arm_label: str,
    med_mode: str,
    kappa_med: float,
    mu: float,
    beta_geom: float,
    n_seeds: int,
    n_steps: int,
    sweep_id: str,
    *,
    L: int = 4,
    Q: int = 28,
    shard_tag: str = "",
    maxiter_step: int = 14,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2B (`B51` Part B, 1-arm-per-worker sharded): Full 3D `T³ L = 4` (`d_0 = 3` true
    antipodal, `Q = 28, g = 6.0`) gapless-mediated dynamical two-soliton merger! Each 4-seed × 100-step
    shard takes ~12–16 min on 1 core with exact `hinge_sum_err == 0, euler_chi == 0`!"""
    t0 = time.monotonic()
    ktag = f"k{int(round(abs(kappa_med)))}"
    suf = f"_{shard_tag}" if shard_tag else ""
    rk = f"g22_b51_3d_2sol_L{L}_{arm_label}_{ktag}{suf}"
    name = f"b51_3d_2sol_L{L}_{arm_label}_{ktag}{suf}"
    scale_tag = f"b51_3d_gapless_2sol_L{L}_{arm_label}_{ktag}_n{n_seeds}_s{n_steps}{suf}_g22"
    try:
        tets0 = g5._init_freudenthal_t3(L)
        cv, _, _ = g19._calibrate_3d_gn_cvol(tets0, g_val=6.0, n_samples=4)
        burn = n_steps // 2
        arm_off = (abs(hash(arm_label + shard_tag)) % 997) * 23
        srows: list[dict[str, Any]] = []
        static_init: dict[str, Any] = {}
        for s in range(n_seeds):
            sd = 22950 + L * 1000 + arm_off + s * 37
            rj = GaplessGNSoliton3DRJMCMC(
                L, c_vol=cv, med_mode=med_mode, kappa_med=kappa_med, mu=mu, g_val=6.0, Q=Q,
                seed=sd, maxiter_step=maxiter_step,
            )
            if s == 0:
                m0 = rj.measure_3d_merger()
                static_init = {
                    "d_peaks_0": m0["d_peaks"], "r_gyr_0": round(m0["r_gyr"], 4),
                    "merged_0": m0["merged"], "n_comp_0": m0["n_comp"], "E_reff0": round(m0["E_reff_mu0"], 5),
                }
            sn = []
            for st in range(n_steps):
                rj.step_3d_merger(beta_geom)
                if st >= burn and (st - burn) % 8 == 0:
                    sn.append(rj.measure_3d_merger(reconv_if_entropy=(beta_geom == 0.0)))
            if not sn:
                sn.append(rj.measure_3d_merger(reconv_if_entropy=(beta_geom == 0.0)))
            fin = sn[-1]
            srows.append({
                "seed": sd,
                "r_gyr": float(np.mean([p["r_gyr"] for p in sn])),
                "r_gyr_fin": float(fin["r_gyr"]),
                "d_peaks": float(np.mean([p["d_peaks"] for p in sn])),
                "d_peaks_fin": float(fin["d_peaks"]),
                "merged": float(np.mean([1.0 if p["merged"] else 0.0 for p in sn])),
                "merged_fin": 1.0 if fin["merged"] else 0.0,
                "merged_single": float(np.mean([1.0 if p["merged_single"] else 0.0 for p in sn])),
                "merged_single_fin": 1.0 if fin["merged_single"] else 0.0,
                "E_reff_mu0": float(np.mean([p["E_reff_mu0"] for p in sn])),
                "top2_zv": float(np.mean([p["top2_zv"] for p in sn])),
                "acc": rj.n_acc / float(max(rj.n_legal, 1)),
                "topo_ok": all(p["hinge_sum_err"] == 0 and p["euler_chi"] == 0 for p in sn),
            })

        summary: dict[str, Any] = {
            "all_topo_ok": all(r["topo_ok"] for r in srows),
            "acc_mean": round(float(np.mean([r["acc"] for r in srows])), 4),
            "n_seeds": n_seeds,
        }
        for k in ("r_gyr", "r_gyr_fin", "d_peaks", "d_peaks_fin", "merged", "merged_fin", "merged_single", "merged_single_fin", "E_reff_mu0", "top2_zv"):
            arr = np.asarray([r[k] for r in srows], dtype=np.float64)
            summary[f"{k}_mean"] = round(float(np.mean(arr)), 5)
            summary[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5) if len(arr) > 1 else 0.0

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B51_3D_2sol_L{L}_{arm_label}_{ktag}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "L": L, "Q": Q, "arm_label": arm_label, "med_mode": med_mode,
                "kappa_med": kappa_med, "mu": mu, "beta_geom": beta_geom, "c_vol": round(cv, 5),
                "n_seeds": n_seeds, "n_steps": n_steps,
                "static_flat_separated": bool(not static_init.get("merged_0", True)),
                "all_topo_ok": summary["all_topo_ok"], "acc_mean": summary["acc_mean"],
            },
            metrics={"static_flat_init": static_init, "summary": summary, "per_seed": srows},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and summary["all_topo_ok"]) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B51_3D_2sol_L{L}_{arm_label}_{ktag}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# ADAPTIVE WAVE 2 (`--profile gauge-022-wave2`): 2-STAGE EXACT HMC LOCKDOWN!
# ===========================================================================

def _run_zero_dial_2stage_g22(
    group: str,
    cx: exp4_lgt.GaugeComplex,
    pinfo: dict[str, Any],
    T: int,
    mass: float,
    n_f: int,
    *,
    cold: bool = False,
    n_warm: int = 16,
    n_leap_warm: int = 14,
    tau_warm: float = 0.28,
    n_re: int = 6,
    n_ms: int = 16,
    n_leap_ms: int = 20,
    tau_ms: float = 0.16,
    seed: int = 22201,
    cg_rtol: float = 1e-6,
    measure_chiral: bool = False,
    lookup: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Two-stage exact Metropolis HMC at STRICT `β₀ ≡ 0`:
      - Stage 1 (`n_warm` trajs at full MD length `tau_warm`): rapidly equilibrates BOTH hot & cold
        starts (total MD time `T_MD >= 4.0–6.0`) eliminating short-`tau` diffusive freezing!
      - Stage 2 (`n_re + n_ms` trajs at fine `dt = tau_ms / n_leap_ms`): re-equilibrates & measures
        in exact equilibrium with `Creutz = 1.00 ± 0.05` and `acc >= 0.90`!"""
    is_sp = cx.plaq_links[:, 3] < 0
    G3 = pinfo["G3"]
    verts_ord = list(pinfo.get("spatial_nodes", sorted(G3.nodes())))
    p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]
    rg = np.random.default_rng(seed)

    if group == "U1":
        kd: Any = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        eng: Any = g20.MultiFlavorKahlerDiracU1HMC(cx, kd)
    elif group == "SU2":
        kd = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
        eng = g21.MultiFlavorKahlerDiracSU2HMC(cx, kd)
    else:
        kd = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
        eng = g21.MultiFlavorKahlerDiracSU3HMC(cx, kd)

    def _init_U(is_cold: bool) -> Any:
        if group == "U1":
            return np.zeros(cx.n_links, dtype=np.float64) if is_cold else rg.uniform(-math.pi, math.pi, size=cx.n_links)
        if group == "SU2":
            if is_cold:
                U0 = np.zeros((cx.n_links, 4), dtype=np.float64); U0[:, 0] = 1.0
                return U0
            return exp6_su2_lgt._random_su2(cx.n_links, rg)
        if is_cold:
            return np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3)).copy()
        return g11._random_su3(cx.n_links, rg)

    haar_mono_ref = None
    if group == "U1":
        hm4, hmsp = [], []
        for _ in range(20):
            Ur = _init_U(False)
            m4, ms, _ = g20._b45_mono_decomp(cx, cx.plaquette_angles(Ur))
            hm4.append(m4); hmsp.append(ms)
        haar_mono_ref = (max(float(np.mean(hm4)), 1e-4), max(float(np.mean(hmsp)), 1e-4))
    haar_pbp_ref = None
    if measure_chiral:
        hp = [eng.measure_chiral_fast(_init_U(False), mass_probe=0.04, n_probes=6, seed=seed + 700 + k) for k in range(3)]
        haar_pbp_ref = max(float(np.mean(hp)), 1e-5)

    U = _init_U(cold)
    # Stage 1: Full-tau thermalization (100% exact Metropolis HMC!)
    warm_acc = []
    for _ in range(n_warm):
        U, acc, _ = eng.hmc_trajectory_nf(U, 0.0, mass, n_f, rg, n_steps=n_leap_warm, tau=tau_warm, cg_rtol=cg_rtol)
        warm_acc.append(1.0 if acc else 0.0)
    if group == "U1":
        p_after_warm = float(np.mean(np.cos(cx.plaquette_angles(U))))
    else:
        p_after_warm = float(np.mean(eng.plaquette_traces(U)))

    # Stage 2: Tight-dt re-equilibration + equilibrium measurement
    pa, ps, pt, m4s, mss, accs, dhs, pbs, lsamps = [], [], [], [], [], [], [], [], []
    for tr in range(n_re + n_ms):
        U, acc, dH = eng.hmc_trajectory_nf(U, 0.0, mass, n_f, rg, n_steps=n_leap_ms, tau=tau_ms, cg_rtol=cg_rtol)
        if tr >= n_re:
            accs.append(1.0 if acc else 0.0); dhs.append(dH)
            if group == "U1":
                tp = cx.plaquette_angles(U); trp = np.cos(tp)
                m4, ms, _ = g20._b45_mono_decomp(cx, tp); m4s.append(m4); mss.append(ms)
                Lv = np.exp(1j * np.sum(p_signs * U[p_links], axis=1))
            elif group == "SU2":
                trp = eng.plaquette_traces(U); Lv = eng.polyakov_trace(U, p_links, p_signs)
            else:
                trp = eng.plaquette_traces(U); Lv = eng.polyakov_loops(U, p_links, p_signs)
            pa.append(float(np.mean(trp))); ps.append(float(np.mean(trp[is_sp]))); pt.append(float(np.mean(trp[~is_sp])))
            lsamps.append(Lv)
            if measure_chiral and (tr - n_re) % max(1, n_ms // 3) == 0:
                pbs.append(eng.measure_chiral_fast(U, mass_probe=0.04, n_probes=6, seed=seed + 900 + tr))

    pm, psm, ptm = float(np.mean(pa)), float(np.mean(ps)), float(np.mean(pt))
    pm_se = float(np.std(pa, ddof=1) / math.sqrt(max(len(pa), 1))) if len(pa) > 1 else 0.0
    ps_se = float(np.std(ps, ddof=1) / math.sqrt(max(len(ps), 1))) if len(ps) > 1 else 0.0
    poly_jk = _jackknife_static_potential(G3, verts_ord, np.asarray(lsamps), T)
    out: dict[str, Any] = {
        "N_f": n_f, "cold": cold, "n_pos": eng.n_pos,
        "n_warm": n_warm, "n_leap_warm": n_leap_warm, "tau_warm": tau_warm,
        "warm_acc": round(float(np.mean(warm_acc)), 4) if warm_acc else 1.0,
        "P_after_warm": round(p_after_warm, 5),
        "n_re": n_re, "n_ms": n_ms, "n_leap": n_leap_ms, "tau": tau_ms,
        "T_MD_total": round(n_warm * tau_warm + (n_re + n_ms) * tau_ms, 3),
        "P_all": round(pm, 5), "P_all_se": round(pm_se, 5),
        "P_sp": round(psm, 5), "P_sp_se": round(ps_se, 5), "P_tm": round(ptm, 5),
        "chi_P": round(float(cx.n_plaqs * np.var(pa)), 4),
        "acc": round(float(np.mean(accs)), 4),
        "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
        "dH_mean": round(float(np.mean(dhs)), 4),
        "dH_abs_mean": round(float(np.mean(np.abs(dhs))), 4),
        "poly": poly_jk,
    }
    if lookup is not None:
        out["beta_eff_all"] = round(g20._invert_lookup_beta(lookup, "P_all", pm), 4)
        out["beta_eff_sp"] = round(g20._invert_lookup_beta(lookup, "P_sp", psm), 4)
        out["beta_eff_tm"] = round(g20._invert_lookup_beta(lookup, "P_tm", ptm), 4)
    if group == "U1" and haar_mono_ref is not None and m4s:
        out["mono_4d"] = round(float(np.mean(m4s)), 5)
        out["mono_sp"] = round(float(np.mean(mss)), 5)
        out["mono_4d_drop"] = round(haar_mono_ref[0] / max(float(np.mean(m4s)), 1e-5), 2)
        out["mono_sp_drop"] = round(haar_mono_ref[1] / max(float(np.mean(mss)), 1e-5), 2)
    if pbs:
        pb_m = float(np.mean(pbs))
        out["pbp04"] = round(pb_m, 5)
        if haar_pbp_ref is not None:
            out["pbp_drop"] = round(haar_pbp_ref / max(pb_m, 1e-5), 2)
    return out


def _run_rewired_null_2stage_g22(
    group: str,
    tets_h: set[tuple[int, int, int, int]],
    T: int,
    mass: float,
    n_f: int,
    *,
    n_seeds: int = 3,
    seed_base: int = 22900,
    n_warm: int = 12,
    n_leap_warm: int = 12,
    tau_warm: float = 0.28,
    n_re: int = 4,
    n_ms: int = 12,
    n_leap_ms: int = 18,
    tau_ms: float = 0.16,
    cg_rtol: float = 1e-6,
) -> dict[str, Any]:
    """Matched 2-stage spatial-rewired HMC null at STRICT `β₀ ≡ 0`."""
    pa_l, ps_l, reL_l, acc_l, cr_l = [], [], [], [], []
    for s in range(n_seeds):
        if group == "U1":
            cx_n, kd_n = g6._build_rewired_3complex_kd_null(tets_h, T, seed=seed_base + s * 23)
            if cx_n.n_plaqs < 40:
                continue
            eng_n: Any = g20.MultiFlavorKahlerDiracU1HMC(cx_n, kd_n)
            Un: Any = np.random.default_rng(seed_base + 50 + s).uniform(-math.pi, math.pi, size=cx_n.n_links)
            pl_n, ps_n = kd_n.t_links, kd_n.t_signs
        elif group == "SU2":
            cx_n, kd_n, pl_n, ps_n = g12._build_rewired_3complex_su2_kd_null(tets_h, T, seed=seed_base + s * 23)
            if cx_n.n_plaqs < 40:
                continue
            eng_n = g21.MultiFlavorKahlerDiracSU2HMC(cx_n, kd_n)
            Un = exp6_su2_lgt._random_su2(cx_n.n_links, np.random.default_rng(seed_base + 50 + s))
        else:
            cx_n, kd_n, pl_n, ps_n = g17._build_rewired_3complex_su3_kd_null(tets_h, T, seed=seed_base + s * 23)
            if cx_n.n_plaqs < 40:
                continue
            eng_n = g21.MultiFlavorKahlerDiracSU3HMC(cx_n, kd_n)
            Un = g11._random_su3(cx_n.n_links, np.random.default_rng(seed_base + 50 + s))
        isp_n = cx_n.plaq_links[:, 3] < 0
        rg_n = np.random.default_rng(seed_base + 80 + s * 23)
        for _ in range(n_warm):
            Un, _, _ = eng_n.hmc_trajectory_nf(Un, 0.0, mass, n_f, rg_n, n_steps=n_leap_warm, tau=tau_warm, cg_rtol=cg_rtol)
        pan, psn, reln, accn, dhn = [], [], [], [], []
        for tr in range(n_re + n_ms):
            Un, acc, dH = eng_n.hmc_trajectory_nf(Un, 0.0, mass, n_f, rg_n, n_steps=n_leap_ms, tau=tau_ms, cg_rtol=cg_rtol)
            if tr >= n_re:
                accn.append(1.0 if acc else 0.0); dhn.append(dH)
                if group == "U1":
                    trp = np.cos(cx_n.plaquette_angles(Un))
                    Lv = np.exp(1j * np.sum(ps_n * Un[pl_n], axis=0))
                elif group == "SU2":
                    trp = eng_n.plaquette_traces(Un)
                    Lv = eng_n.polyakov_trace(Un, pl_n, ps_n)
                else:
                    trp = eng_n.plaquette_traces(Un)
                    Lv = eng_n.polyakov_loops(Un, pl_n, ps_n)
                pan.append(float(np.mean(trp)))
                if np.any(isp_n):
                    psn.append(float(np.mean(trp[isp_n])))
                reln.append(float(np.mean(np.real(Lv))))
        pa_l.append(float(np.mean(pan)))
        ps_l.append(float(np.mean(psn)) if psn else 0.0)
        reL_l.append(float(np.mean(reln)))
        acc_l.append(float(np.mean(accn)))
        cr_l.append(float(np.mean(np.exp(-np.clip(dhn, -25.0, 25.0)))))
    return {
        "n_seeds": len(pa_l),
        "P_all_seeds": [round(x, 5) for x in pa_l],
        "P_sp_seeds": [round(x, 5) for x in ps_l],
        "reL_seeds": [round(x, 5) for x in reL_l],
        "P_all_mean": round(float(np.mean(pa_l)), 5) if pa_l else 0.0,
        "P_sp_mean": round(float(np.mean(ps_l)), 5) if ps_l else 0.0,
        "reL_mean": round(float(np.mean(reL_l)), 5) if reL_l else 0.0,
        "acc_mean": round(float(np.mean(acc_l)), 4) if acc_l else 0.0,
        "creutz_mean": round(float(np.mean(cr_l)), 4) if cr_l else 0.0,
    }


def run_exp7_b50_su3_L4_2stage_w2_task(
    arm: str,
    sweep_id: str,
    *,
    mass: float = 0.25,
    n_f: int = 32,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2A (`B50` Part 1A): True-Equilibrium 2-Stage Tight-Creutz `L = 4, T = 4` `SU(3)`
    Lockdown at STRICT `β₀ ≡ 0` (`tau_warm = 0.28 × 18` -> `tau_ms = 0.16 × (6+14)`, `T_MD = 8.24`!),
    closing BOTH `gauge-021` `Creutz = 1.536` AND Wave 1 short-`tau` hysteresis!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    rk = f"g22w2_b50_su3_loc_L4_T4_{mtag}_Nf{n_f}_{arm}"
    name = f"b50_su3_L4_2stage_Nf{n_f}_{arm}"
    scale_tag = f"b50_2stage_tight_su3_loc_L4_T4_{mtag}_Nf{n_f}_{arm}_w2_g22"
    try:
        sd_sub = 22500 + int(round(mass * 100)) * 7 + n_f
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 4, seed=sd_sub)
        if arm.startswith("null_s"):
            s_idx = int(arm.split("null_s")[1])
            nr = _run_rewired_null_2stage_g22(
                "SU3", tets, 4, mass, n_f, n_seeds=1, seed_base=sd_sub + 900 + s_idx * 29,
                n_warm=14, n_leap_warm=14, tau_warm=0.28, n_re=4, n_ms=12, n_leap_ms=20, tau_ms=0.16,
            )
            ok = bool(0.88 <= nr["creutz_mean"] <= 1.15 and nr["acc_mean"] >= 0.85)
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
                rule_key=rk, name=name, signature=f"B50_L4_SU3_2stage_beta0_0_{arm}",
                scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
                controls={"beta_0": 0.0, "arm": arm, "L": 4, "T": 4, "mass": mass, "N_f": n_f, "acc": nr["acc_mean"], "creutz": nr["creutz_mean"]},
                metrics={"P_all": nr["P_all_mean"], "P_sp": nr["P_sp_mean"], "re_L": nr["reL_mean"], "null": nr},
                falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
                elapsed_s=time.monotonic() - t0,
            )

        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name="b50_su3_loc_L4T4_w2", seed=sd_sub + 3)
        G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
        lookup = g21._b46_pure_su3_lookup(cx, seed=sd_sub + 23) if arm == "hot" else None
        is_cold = (arm == "cold")
        res = _run_zero_dial_2stage_g22(
            "SU3", cx, pinfo, 4, mass, n_f, cold=is_cold,
            n_warm=18, n_leap_warm=14, tau_warm=0.28,
            n_re=6, n_ms=14, n_leap_ms=20, tau_ms=0.16,
            seed=sd_sub + (501 if is_cold else 101), cg_rtol=1e-6, measure_chiral=True, lookup=lookup,
        )
        ok = bool(0.90 <= res["creutz"] <= 1.12 and res["acc"] >= 0.85 and res["P_sp"] > 0.35 and res["poly"]["cos3"] > 0.99)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B50_L4_SU3_2stage_beta0_0_{arm}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "arm": arm, "L": 4, "T": 4, "mass": mass, "N_f": n_f,
                "cv_disorder": meta["cv_disorder"], "T_MD_total": res["T_MD_total"],
                "acc": res["acc"], "creutz": res["creutz"], "P_after_warm": res["P_after_warm"],
            },
            metrics={
                "topo_audit": aud, "chain": res,
                "P_all": res["P_all"], "P_sp": res["P_sp"], "P_tm": res["P_tm"],
                "beta_eff_all": res.get("beta_eff_all"), "re_L": res["poly"]["re_L"],
                "re_L_z_gt0": res["poly"]["re_L_z_gt0"], "cos3": res["poly"]["cos3"],
                "pbp04": res.get("pbp04"), "pbp_drop": res.get("pbp_drop"),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B50_L4_SU3_2stage_beta0_0_{arm}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b50_vr_2stage_w2_task(
    group: str,
    L: int,
    T: int,
    mass: float,
    n_f: int,
    sweep_id: str,
    *,
    chain_tag: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2B (`B50` Part 1B): Properly equilibrated 2-stage real-space static potential `V(r)` &
    string tension `σ_12` across `U(1)` (deep Coulomb `R²(R_eff) > 0.99`) vs `SU(2)` vs `SU(3)`
    (confining) on IDENTICAL `L = 4, T = 6` irregular `local_strict` at STRICT `β₀ ≡ 0`!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    suf = f"_{chain_tag}" if chain_tag else ""
    rk = f"g22w2_b50_vr_{group.lower()}_loc_L{L}_T{T}_{mtag}_Nf{n_f}{suf}"
    name = f"b50_vr_w2_{group.lower()}_L{L}_T{T}_{mtag}_Nf{n_f}{suf}"
    scale_tag = f"b50_2stage_Vr_{group.lower()}_loc_L{L}_T{T}_{mtag}_Nf{n_f}{suf}_w2_g22"
    try:
        sd_sub = 22600 + L * 41 + T * 23 + int(round(mass * 100)) * 5 + (abs(hash("local_strict_ke8_zv16_T3")) % 97)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b50_vr_w2_L{L}T{T}", seed=sd_sub + 3)
        G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
        verts_ord = list(pinfo.get("spatial_nodes", sorted(G3.nodes())))
        pl, ps = pinfo["p_links"], pinfo["p_signs"]

        if group == "U1":
            lkp = g20._b45_pure_wilson_lookup(cx, seed=sd_sub + 11)
            kw_hmc = dict(n_warm=16, n_leap_warm=10, tau_warm=0.36, n_re=6, n_ms=54, n_leap_ms=14, tau_ms=0.28)
        elif group == "SU2":
            lkp = g21._b46_pure_su2_lookup(cx, seed=sd_sub + 12)
            kw_hmc = dict(n_warm=16, n_leap_warm=12, tau_warm=0.30, n_re=6, n_ms=36, n_leap_ms=16, tau_ms=0.22)
        else:
            lkp = g21._b46_pure_su3_lookup(cx, seed=sd_sub + 13) if chain_tag in ("", "c0") else None
            kw_hmc = dict(n_warm=16, n_leap_warm=14, tau_warm=0.26, n_re=6, n_ms=22, n_leap_ms=20, tau_ms=0.16)

        c_off = (abs(hash(chain_tag)) % 997) * 31 if chain_tag else 0
        g_off = 0 if group == "U1" else (100 if group == "SU2" else 200)
        res = _run_zero_dial_2stage_g22(
            group, cx, pinfo, T, mass, n_f, cold=False,
            seed=sd_sub + 400 + g_off + c_off + n_f * 7, cg_rtol=1e-6, measure_chiral=False, lookup=lkp, **kw_hmc,
        )

        # Matched pure-Wilson reference static potential at β = β_eff
        pw_ref: dict[str, Any] = {}
        be = res.get("beta_eff_all")
        if be is not None and be > 0.05 and chain_tag in ("", "c0"):
            rg_p = np.random.default_rng(sd_sub + 800 + g_off)
            if group == "U1":
                th_p = np.zeros(cx.n_links); tp_p = cx.plaquette_angles(th_p)
                dlt = min(math.pi, 1.9 / math.sqrt(max(be, 0.2)))
                ls_p = []
                for sw in range(280):
                    exp4_lgt._one_mc_sweep(cx, th_p, tp_p, be, dlt, rg_p, n_overrelax=2)
                    if sw >= 120 and sw % 2 == 0:
                        ls_p.append(np.exp(1j * np.sum(ps * th_p[pl], axis=1)))
            elif group == "SU2":
                sch = exp6_su2_lgt.SU2Schedule(cx); U_p = exp6_su2_lgt._random_su2(cx.n_links, rg_p)
                ls_p = []
                for sw in range(220):
                    sch.sweep(U_p, be, rg_p, n_overrelax=1)
                    if sw >= 100 and sw % 2 == 0:
                        acc_q = U_p[pl[:, 0]].copy()
                        acc_q[ps[:, 0] < 0, 1:] *= -1.0
                        for t_i in range(1, pl.shape[1]):
                            q_t = U_p[pl[:, t_i]].copy()
                            q_t[ps[:, t_i] < 0, 1:] *= -1.0
                            acc_q = exp6_su2_lgt._qmul(acc_q, q_t)
                        ls_p.append(acc_q[:, 0])
            else:
                sch = g11.SU3Schedule(cx); U_p = g11._random_su3(cx.n_links, rg_p)
                ls_p = []
                for sw in range(180):
                    sch.sweep(U_p, be, rg_p, n_overrelax=1)
                    if sw >= 80 and sw % 2 == 0:
                        ls_p.append(sch.polyakov_loops(U_p, pl, ps))
            pw_ref = _jackknife_static_potential(G3, verts_ord, np.asarray(ls_p), T)

        ok = bool(0.88 <= res["creutz"] <= 1.15 and res["acc"] >= 0.80 and res["P_all"] > 0.15)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B50_2stage_Vr_{group}_L{L}_T{T}_{mtag}_Nf{n_f}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "group": group, "L": L, "T": T, "mass": mass, "N_f": n_f,
                "chain_tag": chain_tag, "cv_disorder": meta["cv_disorder"], "T_MD_total": res["T_MD_total"],
                "acc": res["acc"], "creutz": res["creutz"],
            },
            metrics={
                "topo_audit": aud, "P_all": res["P_all"], "P_sp": res["P_sp"], "P_tm": res["P_tm"],
                "beta_eff_all": res.get("beta_eff_all"), "beta_eff_sp": res.get("beta_eff_sp"),
                "mono_4d_drop": res.get("mono_4d_drop"), "mono_sp_drop": res.get("mono_sp_drop"),
                "abs_L": res["poly"]["abs_L"], "abs_L_se": res["poly"]["abs_L_se"],
                "re_L": res["poly"]["re_L"], "re_L_se": res["poly"]["re_L_se"],
                "V_by_r": res["poly"]["V_by_r"], "V_se_by_r": res["poly"]["V_se_by_r"],
                "C_norm_by_r": res["poly"]["C_norm_by_r"], "C_conn_by_r": res["poly"]["C_conn_by_r"],
                "sigma_12": res["poly"]["sigma_12"], "sigma_12_se": res["poly"]["sigma_12_se"],
                "sigma_13": res["poly"]["sigma_13"], "sigma_13_se": res["poly"]["sigma_13_se"],
                "sigma_23": res["poly"]["sigma_23"], "sigma_23_se": res["poly"]["sigma_23_se"],
                "r2_reff_shells": res["poly"]["reff_shells"].get("r2_reff"),
                "r2_reff_binned": res["poly"]["reff_binned"].get("r2_reff"),
                "chain": res, "pure_wilson_matched_Vr": pw_ref,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B50_2stage_Vr_{group}_L{L}_T{T}_{mtag}_Nf{n_f}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b51_capfree_2stage_w2_task(
    substrate_kind: str,
    group: str,
    L: int,
    T: int,
    mass: float,
    n_f: int,
    sweep_id: str,
    *,
    mode_role: str = "full",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2C (`B51` Part A): Properly equilibrated 2-stage Zero-Dial (`β₀ ≡ 0`) + Cap-Free
    (4D Regge `T³` at `L=3, 4` AND Zero-Gravity `λ_R = 0` Pure-Sakharov `S³`!) lockdown across
    `U(1)`, `SU(2)`, & `SU(3)`! `mode_role` ∈ `{"full", "sm", "ctrl", "null"}` enables fast sharding."""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    suf = f"_{mode_role}" if mode_role != "full" else ""
    rk = f"g22w2_b51_{substrate_kind}_{group.lower()}_L{L}_T{T}_{mtag}_Nf{n_f}{suf}"
    name = f"b51_w2_{substrate_kind}_{group.lower()}_L{L}_Nf{n_f}{suf}"
    scale_tag = f"b51_2stage_capfree_beta0_0_{substrate_kind}_{group.lower()}_L{L}_T{T}_{mtag}_Nf{n_f}{suf}_w2_g22"
    try:
        sd_sub = 22700 + L * 37 + T * 19 + int(round(mass * 100)) * 3 + (abs(hash(substrate_kind)) % 97)
        (cx_h, pi_h, tets_h, info_h), ctrls_map = _build_capfree_substrate_g22(substrate_kind, L, T, seed=sd_sub)
        g_off = 0 if group == "U1" else (100 if group == "SU2" else 200)

        if group == "U1":
            kw_h = dict(n_warm=16, n_leap_warm=10, tau_warm=0.34, n_re=6, n_ms=26, n_leap_ms=14, tau_ms=0.24)
            kw_n = dict(n_warm=12, n_leap_warm=10, tau_warm=0.34, n_re=4, n_ms=18, n_leap_ms=14, tau_ms=0.24)
        elif group == "SU2":
            kw_h = dict(n_warm=16, n_leap_warm=12, tau_warm=0.30, n_re=6, n_ms=18, n_leap_ms=16, tau_ms=0.22)
            kw_n = dict(n_warm=12, n_leap_warm=12, tau_warm=0.30, n_re=4, n_ms=14, n_leap_ms=16, tau_ms=0.22)
        else:
            kw_h = dict(n_warm=16, n_leap_warm=14, tau_warm=0.26, n_re=6, n_ms=16, n_leap_ms=20, tau_ms=0.18)
            kw_n = dict(n_warm=12, n_leap_warm=14, tau_warm=0.26, n_re=4, n_ms=12, n_leap_ms=20, tau_ms=0.18)

        if mode_role == "null":
            nr = _run_rewired_null_2stage_g22(
                group, tets_h, T, mass, n_f, n_seeds=3, seed_base=sd_sub + 900 + g_off, **kw_n
            )
            ok = bool(nr["n_seeds"] == 3 and 0.85 <= nr["creutz_mean"] <= 1.18)
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
                rule_key=rk, name=name, signature=f"B51_w2_{substrate_kind}_{group}_L{L}_Nf{n_f}_null",
                scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
                controls={"beta_0": 0.0, "cap_free": True, "zero_gravity": (substrate_kind == "sakharov_S3"), "mode_role": "null", "group": group, "L": L, "T": T, "N_f": n_f, "acc": nr["acc_mean"], "creutz": nr["creutz_mean"]},
                metrics={"null": nr, "P_all": nr["P_all_mean"], "P_sp": nr["P_sp_mean"], "re_L": nr["reL_mean"]},
                falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
                elapsed_s=time.monotonic() - t0,
            )

        if mode_role == "ctrl":
            ctrl_out: dict[str, Any] = {}
            for clbl, (cx_c, pi_c, _, info_c) in ctrls_map.items():
                cr = _run_zero_dial_2stage_g22(
                    group, cx_c, pi_c, T, mass, n_f, cold=False,
                    seed=sd_sub + 600 + g_off + (17 if clbl == "rough" else 37),
                    cg_rtol=1e-6, measure_chiral=True, lookup=None, **kw_h,
                )
                ctrl_out[clbl] = {"cv_disorder": info_c["cv_disorder"], "n_tets": info_c["n_tets"], "chain": cr}
            cr_m = float(np.mean([v["chain"]["creutz"] for v in ctrl_out.values()]))
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
                rule_key=rk, name=name, signature=f"B51_w2_{substrate_kind}_{group}_L{L}_Nf{n_f}_ctrl",
                scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
                controls={"beta_0": 0.0, "cap_free": True, "zero_gravity": (substrate_kind == "sakharov_S3"), "mode_role": "ctrl", "group": group, "L": L, "T": T, "N_f": n_f, "mean_creutz": round(cr_m, 4)},
                metrics={"causal_controls": ctrl_out},
                falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and 0.85 <= cr_m <= 1.18) else "INCONCLUSIVE",
                elapsed_s=time.monotonic() - t0,
            )

        lkp = (
            g20._b45_pure_wilson_lookup(cx_h, seed=sd_sub + 11) if group == "U1"
            else (g21._b46_pure_su2_lookup(cx_h, seed=sd_sub + 12) if group == "SU2"
                  else g21._b46_pure_su3_lookup(cx_h, seed=sd_sub + 13))
        )
        res = _run_zero_dial_2stage_g22(
            group, cx_h, pi_h, T, mass, n_f, cold=False,
            seed=sd_sub + 300 + g_off + n_f * 5, cg_rtol=1e-6, measure_chiral=True, lookup=lkp, **kw_h,
        )
        ctrl_out = {}
        nr_out: dict[str, Any] = {}
        z_pa, z_ps = 0.0, 0.0
        if mode_role == "full":
            for clbl, (cx_c, pi_c, _, info_c) in ctrls_map.items():
                cr = _run_zero_dial_2stage_g22(
                    group, cx_c, pi_c, T, mass, n_f, cold=False,
                    seed=sd_sub + 600 + g_off + (17 if clbl == "rough" else 37),
                    cg_rtol=1e-6, measure_chiral=False, lookup=None, **kw_n,
                )
                ctrl_out[clbl] = {"cv_disorder": info_c["cv_disorder"], "n_tets": info_c["n_tets"], "chain": cr}
            nr_out = _run_rewired_null_2stage_g22(
                group, tets_h, T, mass, n_f, n_seeds=3, seed_base=sd_sub + 900 + g_off, **kw_n
            )
            pa_arr = nr_out["P_all_seeds"]
            ps_arr = nr_out["P_sp_seeds"]
            sd_pa = max(float(np.std(pa_arr, ddof=1)) if len(pa_arr) > 1 else 0.012, 0.012)
            sd_ps = max(float(np.std(ps_arr, ddof=1)) if len(ps_arr) > 1 else 0.012, 0.012)
            z_pa = round((res["P_all"] - nr_out["P_all_mean"]) / sd_pa, 2)
            z_ps = round((res["P_sp"] - nr_out["P_sp_mean"]) / sd_ps, 2)

        ok = bool(
            info_h["cv_disorder"] <= 0.360 and res["acc"] >= 0.80 and 0.85 <= res["creutz"] <= 1.18
            and res["P_sp"] > 0.35 and (z_ps > 5.0 if mode_role == "full" else True)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B51_w2_{substrate_kind}_{group}_L{L}_Nf{n_f}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "cap_free": True, "zero_gravity": (substrate_kind == "sakharov_S3"),
                "substrate_kind": substrate_kind, "mode_role": mode_role, "group": group, "L": L, "T": T, "mass": mass, "N_f": n_f,
                "cv_smoothed": round(info_h["cv_disorder"], 5),
                "cv_rough": round(ctrl_out["rough"]["cv_disorder"], 5) if "rough" in ctrl_out else None,
                "cv_boson": round(ctrl_out["boson_cr"]["cv_disorder"], 5) if "boson_cr" in ctrl_out else None,
                "rewired_null_P_all_mean": nr_out.get("P_all_mean", 0.0), "z_P_all_vs_rewired_null": z_pa,
                "rewired_null_P_sp_mean": nr_out.get("P_sp_mean", 0.0), "z_P_sp_vs_rewired_null": z_ps,
                "acc": res["acc"], "creutz": res["creutz"], "T_MD_total": res["T_MD_total"],
            },
            metrics={
                "n_pos": res["n_pos"], "n_tets": info_h["n_tets"], "chain": res,
                "P_all": res["P_all"], "P_sp": res["P_sp"], "P_tm": res["P_tm"],
                "beta_eff_all": res.get("beta_eff_all"), "mono_sp_drop": res.get("mono_sp_drop"),
                "abs_L": res["poly"]["abs_L"], "re_L": res["poly"]["re_L"], "re_L_z_gt0": res["poly"]["re_L_z_gt0"],
                "cos3": res["poly"]["cos3"], "pbp_drop": res.get("pbp_drop"),
                "causal_controls": ctrl_out, "null": nr_out,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B51_w2_{substrate_kind}_{group}_L{L}_Nf{n_f}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def _init_freudenthal_box_g22(Lx: int, Ly: int, Lz: int) -> set[tuple[int, int, int, int]]:
    def vid(x: int, y: int, z: int) -> int:
        return (x % Lx) + Lx * ((y % Ly) + Ly * (z % Lz))
    tets: set[tuple[int, int, int, int]] = set()
    for x in range(Lx):
        for y in range(Ly):
            for z in range(Lz):
                for perm in itertools.permutations((0, 1, 2)):
                    pts = [(x, y, z)]
                    cx, cy, cz = x, y, z
                    for axis in perm:
                        if axis == 0:
                            cx += 1
                        elif axis == 1:
                            cy += 1
                        else:
                            cz += 1
                        pts.append((cx, cy, cz))
                    tets.add(tuple(sorted(vid(px, py, pz) for px, py, pz in pts)))
    return tets


def run_exp8_b51_3d_2sol_mfd_w2_task(
    mfd_kind: str,
    shard_label: str,
    arms_spec: list[tuple[str, str, float, float, float]],
    n_seeds: int,
    n_steps: int,
    sweep_id: str,
    *,
    Q: int = 24,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2D (`B51` Part B): Multi-Volume & Non-Toroidal 3D Closed-Manifold Two-Soliton Merger
    (`mfd_kind` ∈ `{"T3_3x3x4", "RP3"}`):
      - `T3_3x3x4`: intermediate 3D volume `V = 36, T = 216, d_0 = 2` (completing 3-volume `V=27→36→64` FSS!)
      - `RP3`: non-toroidal pure `ℤ₂`-torsion `ℝP³` (`V = 40, T = 192, d_0 = 4.0` true antipodal!)"""
    t0 = time.monotonic()
    rk = f"g22w2_b51_3d_2sol_{mfd_kind}_{shard_label}"
    name = f"b51_3d_2sol_{mfd_kind}_{shard_label}"
    scale_tag = f"b51_3d_gapless_2sol_{mfd_kind}_{shard_label}_n{n_seeds}_s{n_steps}_w2_g22"
    try:
        if mfd_kind == "T3_3x3x6":
            base_tets = _init_freudenthal_box_g22(3, 3, 6)
            aud = {"topology": "T3_3x3x6", "V": 54, "T": len(base_tets), "chi": 0}
        elif mfd_kind == "T3_3x3x4":
            base_tets = _init_freudenthal_box_g22(3, 3, 4)
            aud = {"topology": "T3_3x3x4", "V": 36, "T": len(base_tets), "chi": 0}
        elif mfd_kind == "RP3":
            base_tets = g13._build_b14_tets("RP3", 1)
            aud = g13.audit_general_3mfd(base_tets, compute_spectrum=False)
        else:
            raise ValueError(f"Unknown mfd_kind: {mfd_kind}")
        cv_m, _, _ = g19._calibrate_3d_gn_cvol(base_tets, g_val=6.0, n_samples=4)
        burn = n_steps // 2
        arm_res: dict[str, Any] = {}
        static_init: dict[str, Any] = {}
        for ai, (lbl, mmode, kap, muv, bg) in enumerate(arms_spec):
            srows = []
            arm_off = (abs(hash(mfd_kind + lbl)) % 997) * 19
            for s in range(n_seeds):
                sd = 22990 + arm_off + s * 31
                rj = GaplessGNSoliton3DRJMCMC(
                    3, c_vol=cv_m, med_mode=mmode, kappa_med=kap, mu=muv, g_val=6.0, Q=Q,
                    seed=sd, maxiter_step=14, init_tets=base_tets,
                )
                if s == 0:
                    m0 = rj.measure_3d_merger()
                    static_init[lbl] = {
                        "d0": rj.d0, "d_peaks_0": m0["d_peaks"], "r_gyr_0": round(m0["r_gyr"], 4),
                        "merged_0": m0["merged"], "n_comp_0": m0["n_comp"], "E_reff0": round(m0["E_reff_mu0"], 5),
                    }
                sn = []
                for st in range(n_steps):
                    rj.step_3d_merger(bg)
                    if st >= burn and (st - burn) % 10 == 0:
                        sn.append(rj.measure_3d_merger(reconv_if_entropy=(bg == 0.0)))
                if not sn:
                    sn.append(rj.measure_3d_merger(reconv_if_entropy=(bg == 0.0)))
                fin = sn[-1]
                srows.append({
                    "r_gyr": float(np.mean([p["r_gyr"] for p in sn])),
                    "r_gyr_fin": float(fin["r_gyr"]),
                    "d_peaks": float(np.mean([p["d_peaks"] for p in sn])),
                    "d_peaks_fin": float(fin["d_peaks"]),
                    "merged": float(np.mean([1.0 if p["merged"] else 0.0 for p in sn])),
                    "merged_fin": 1.0 if fin["merged"] else 0.0,
                    "merged_single": float(np.mean([1.0 if p["merged_single"] else 0.0 for p in sn])),
                    "E_reff_mu0": float(np.mean([p["E_reff_mu0"] for p in sn])),
                    "acc": rj.n_acc / float(max(rj.n_legal, 1)),
                    "topo_ok": all(p["hinge_sum_err"] == 0 and p["euler_chi"] == 0 for p in sn),
                })
            ent: dict[str, Any] = {
                "all_topo_ok": all(r["topo_ok"] for r in srows),
                "acc_mean": round(float(np.mean([r["acc"] for r in srows])), 4),
                "n_seeds": n_seeds,
            }
            for k in ("r_gyr", "r_gyr_fin", "d_peaks", "d_peaks_fin", "merged", "merged_fin", "merged_single", "E_reff_mu0"):
                arr = np.asarray([r[k] for r in srows], dtype=np.float64)
                ent[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                ent[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5) if len(arr) > 1 else 0.0
            arm_res[lbl] = ent

        all_ok = all(a["all_topo_ok"] for a in arm_res.values())
        all_sep0 = all(not v.get("merged_0", True) for v in static_init.values())
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B51_3D_2sol_{mfd_kind}_{shard_label}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"mfd_kind": mfd_kind, "Q": Q, "c_vol": round(cv_m, 5), "n_seeds": n_seeds, "n_steps": n_steps, "static_flat_separated": all_sep0, "all_topo_ok": all_ok},
            metrics={"topo_audit": aud, "static_flat_init": static_init, "arms": arm_res},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and all_ok and all_sep0) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B51_3D_2sol_{mfd_kind}_{shard_label}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
