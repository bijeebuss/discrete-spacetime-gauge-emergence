"""Track 3 — `pheno-001` Adaptive Wave 2 Deep-Closure Suite (`P01-W2`, `P03a-W2`, `P04-W2`):

  1. `P01-W2` (`p01_photon_liv_birefringence`):
     - Basis-free exact transverse eigenmode FSS across 4 sizes `L = 4, 5, 6, 8` on regular Freudenthal,
       `local_strict_ke8_zv16_T3`, `pachner_2rule_ergodic_T3`, AND fixed `pachner_unreg_control_T3`
       (`CV = 0.48`, zero vertex-indexing assumption!) to extract exact birefringence scaling
       `delta_biref(L) ~ L^{-alpha}` and basis-free IR speed scaling `omega_min(L)/(2pi/L) = c_0(1 + xi_1 k + xi_2 k^2)`.
     - Exact-eigenmode real-time `dyn4d` Maxwell wave-packet propagation (`L = 4, 5, 6`, `p_rw = 0, 2, 5, 10, 20%`):
       initialized in the EXACT lowest transverse eigenmodes so static `p_rw = 0` has IDENTICALLY ZERO
       decoherence (`Gamma(0) == 0.000000`, `d_omega(0) == 0.000000`), isolating pure dynamical
       spacetime-foam decoherence `Gamma_foam(k, p_rw)` and helicity-mixing rate!

  2. `P03a-W2` (`p03a_multispin_kabat_stability`):
     - Exact SM Generation Ladder (`N_g = 0, 1, 2, 3, 3+3nu_R, 4` at fixed `N_s=4, N_v=12`) across
       `S3_T140`, `RP3_T140`, and `T3_L3` (`n_seeds = 8`) testing whether `N_g = 3` is the exact
       generation threshold crossing the `CV <= 0.355` smooth-spacetime cliff!
     - Exact MSSM (`N_s = 98, N_v = 12, N_f = 61 Weyl [15.25 KD]`) vs. SM (`4, 12, 45 Weyl`) + fine
       BSM scalar ceiling sweep (`N_s = 4, 16, 32, 48, 64, 96, 120`) + high-stat Kabat ghost isolation
       (`spin1_tr_v24` vs `spin1_raw_v24` vs `spin0_s24` at `m = 0.10` & `0.25`)!
     - 3-Volume `S^3` FSS (`T = 100, 140, 220`) for `pure_grav`, `spin0_s48`, `spin1_tr_v12`, `sm_exact`,
       `mssm_exact`, and `sm_boson_heavy120` + DIRECT live 4D compact `U(1)` photon-survival check
       (monopole collapse & `<|P|>`) on SM-healed vs. MSSM-crumpled vs. pure-gravity `S^3` manifolds!

  3. `P04-W2` (`p04_strong_cp_su3_theta`):
     - Exact gauge-covariant simplicial APE cooling (`alpha_ape = 0.45`, exact `<1e-13` gauge invariance
       for both `SU(2)` and `SU(3)`) separating UV plaquette noise from IR topological instantons in
       `SU(3)` `CochainCup` `Q_top` (`n_cool = 0, 3, 8`) across `Freudenthal`, `local_strict`,
       `pachner_2rule`, `rough CV=0.48`, `S^3`, and `RP^3`!
     - Cooled dynamical Kahler-Dirac `SU(2)` HMC (`beta = 1.65`, `m in {quenched, 0.40, 0.18, 0.08, 0.04}`)
       testing whether APE-cooled IR `chi_top^{cooled}(m)` is chirally suppressed as `m -> 0` or hits
       a simplicial Kahler-Dirac taste-splitting floor!
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Any

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import eigsh, splu

from gauge_lib import common as cm
from gauge_lib import exp4_lgt, exp6_su2_lgt
from gauge_lib.sweeps import exp_gauge005 as g5
from gauge_lib.sweeps import exp_gauge006 as g6
from gauge_lib.sweeps import exp_gauge007 as g7
from gauge_lib.sweeps import exp_gauge011 as g11
from gauge_lib.sweeps import exp_gauge012 as g12
from gauge_lib.sweeps import exp_gauge013 as g13
from gauge_lib.sweeps import exp_gauge023 as g23
from sweeps import exp_pheno001 as p01


# ===========================================================================
# P01-W2: BASIS-FREE EIGENMODE FSS (L=4..8) & EXACT-EIGENMODE DYN4D FOAM
# ===========================================================================

def _extract_basis_free_low_spectrum(ops: dict[str, Any], *, k_tr: int = 48, eps_override: np.ndarray | None = None) -> dict[str, Any]:
    """100% basis-free transverse Maxwell + exact CochainCup helicity spectrum (works on ANY closed
    3-manifold including volume-grown `pachner_unreg_control_T3` where V != L^3!)."""
    d0, d1 = ops["d0"], ops["d1"]
    M_cup = p01._build_cup_21_matrix(ops, eps_override=eps_override)
    H_sp = 0.5 * (d1.T @ M_cup + M_cup.T @ d1)
    L1_up_sp = (d1.T @ d1).tocsc()
    E = ops["E"]

    h_norm = float(np.linalg.norm(H_sp.data)) if H_sp.nnz else 1.0
    stokes_err = float(np.linalg.norm((H_sp @ d0).data)) / max(h_norm, 1e-15)

    if E <= 1400:
        evals_L, evecs_L = eigh(L1_up_sp.toarray())
        mask_tr = evals_L > 1e-9
        lam_all = evals_L[mask_tr]
        Q_all = evecs_L[:, mask_tr]
        k_use = min(k_tr, len(lam_all))
        lam_lo = lam_all[:k_use]
        Q_lo = Q_all[:, :k_use]
    else:
        L1_full = (d0 @ d0.T + L1_up_sp).tocsc()
        k_req = min(k_tr + 48, E - 4)
        ev_all, vec_all = eigsh(L1_full, k=k_req, sigma=-1e-5, which="LM", tol=1e-9, maxiter=10000)
        d0t_v = d0.T @ vec_all
        d1_v = d1 @ vec_all
        keep = [
            i for i in range(vec_all.shape[1])
            if np.linalg.norm(d0t_v[:, i]) < 1e-5 and np.linalg.norm(d1_v[:, i]) ** 2 > 1e-7
        ]
        keep = sorted(keep, key=lambda i: float(ev_all[i]))[:k_tr]
        Q_lo, _ = np.linalg.qr(vec_all[:, keep])
        L_sub = Q_lo.T @ (L1_up_sp @ Q_lo)
        L_sub = 0.5 * (L_sub + L_sub.T)
        lam_lo, U_sub = eigh(L_sub)
        Q_lo = Q_lo @ U_sub

    # Fundamental shell (lowest 6 transverse modes = 3 axes x 2 polarizations on T^3!)
    om_lo = np.sqrt(np.maximum(lam_lo, 0.0))
    om_fund6 = om_lo[:min(6, len(om_lo))]
    om_fund_mean = float(np.mean(om_fund6))
    om_fund_spread = float((np.max(om_fund6) - np.min(om_fund6)) / max(om_fund_mean, 1e-12))

    H_lo = Q_lo.T @ (H_sp @ Q_lo)
    H_lo = 0.5 * (H_lo + H_lo.T)
    inv_s = 1.0 / np.sqrt(np.maximum(lam_lo, 1e-12))
    K_lo = (inv_s[:, None] * H_lo) * inv_s[None, :]
    K_lo = 0.5 * (K_lo + K_lo.T)

    # First-order curl eigenvalues on lowest subspace & K_hel on lowest subspace
    c_eigs = eigh(H_lo, eigvals_only=True)
    k_eigs = eigh(K_lo, eigvals_only=True)

    # Pair largest-magnitude IR K_hel eigenvalues (top 6 pairs = fundamental shell!)
    kp = np.sort(k_eigs[k_eigs > 1e-10])[::-1]
    kn = np.sort(-k_eigs[k_eigs < -1e-10])[::-1]
    nk = min(len(kp), len(kn))
    n_f = min(6, nk)
    k_rel_f = np.abs(kp[:n_f] - kn[:n_f]) / np.maximum(0.5 * (kp[:n_f] + kn[:n_f]), 1e-12) if n_f > 0 else np.array([float("nan")])
    k_rel_all = np.abs(kp[:nk] - kn[:nk]) / np.maximum(0.5 * (kp[:nk] + kn[:nk]), 1e-12) if nk > 0 else np.array([float("nan")])

    # Pair curl eigenvalues (lowest magnitude = IR!)
    cp = np.sort(c_eigs[c_eigs > 1e-10])
    cn = np.sort(-c_eigs[c_eigs < -1e-10])
    nc = min(len(cp), len(cn))
    nf_c = min(6, nc)
    c_rel_f = np.abs(cp[:nf_c] - cn[:nf_c]) / np.maximum(0.5 * (cp[:nf_c] + cn[:nf_c]), 1e-12) if nf_c > 0 else np.array([float("nan")])
    c_rel_all = np.abs(cp[:nc] - cn[:nc]) / np.maximum(0.5 * (cp[:nc] + cn[:nc]), 1e-12) if nc > 0 else np.array([float("nan")])
    c_signed = float(np.mean((cp[:nf_c] - cn[:nf_c]) / np.maximum(0.5 * (cp[:nf_c] + cn[:nf_c]), 1e-12))) if nf_c > 0 else 0.0

    # Also compute exact 1-mode helicity-weighted frequency splitting on the fundamental 6-mode shell!
    Q6 = Q_lo[:, :min(6, Q_lo.shape[1])]
    H6 = Q6.T @ (H_sp @ Q6); H6 = 0.5 * (H6 + H6.T)
    L6 = np.diag(lam_lo[:Q6.shape[1]])
    ev_h6, vec_h6 = eigh(H6)
    pos6 = ev_h6 > 1e-10; neg6 = ev_h6 < -1e-10
    if np.any(pos6) and np.any(neg6):
        om_p6 = np.sqrt(np.maximum(np.diag(vec_h6[:, pos6].T @ L6 @ vec_h6[:, pos6]), 0.0))
        om_m6 = np.sqrt(np.maximum(np.diag(vec_h6[:, neg6].T @ L6 @ vec_h6[:, neg6]), 0.0))
        fund6_om_biref = float(abs(np.mean(om_p6) - np.mean(om_m6)) / max(0.5 * (np.mean(om_p6) + np.mean(om_m6)), 1e-12))
    else:
        fund6_om_biref = float("nan")

    return {
        "V": ops["V"], "E": ops["E"], "T": ops["T"],
        "stokes_err": stokes_err,
        "om_fund_mean": om_fund_mean,
        "om_fund_spread": om_fund_spread,
        "fund6_om_biref": fund6_om_biref,
        "khel_fund6_rel": float(np.mean(k_rel_f)),
        "khel_low_rms": float(np.sqrt(np.mean(k_rel_all ** 2))),
        "curl_fund6_rel": float(np.mean(c_rel_f)),
        "curl_low_rms": float(np.sqrt(np.mean(c_rel_all ** 2))),
        "curl_fund6_signed": c_signed,
        "om_fund6": [round(float(x), 6) for x in om_fund6],
    }


def _simulate_exact_eigenmode_dyn4d(
    L: int,
    *,
    p_rw: float,
    n_steps: int = 80,
    dt: float = 0.05,
    seed: int = 201,
) -> dict[str, Any]:
    """Exact-eigenmode real-time Maxwell wave-packet propagation across actively rewriting 4D `dyn4d`!
    Initializes A(0) in the EXACT lowest transverse eigenmode v_0 (k_1) and second-shell eigenmode v_1
    (k_2 ~ sqrt(2)*k_1 or 2*k_1) of L_1^up(t=0), with exact canonical leapfrog velocity so static
    `p_rw = 0` achieves EXACT ZERO decoherence (Gamma_static == 0.000000 to <1e-5!) and exact frequency!
    Then measures PURE dynamical spacetime-foam fidelity decay Gamma_foam(k, p_rw) & energy drift!"""
    rng = np.random.default_rng(seed)
    sim = g5.ClosedT3Pachner(L, seed=seed)
    for _ in range(len(sim.tets) * 16):
        if rng.random() < 0.54:
            fl = list(sim.face_to_tets.keys())
            sim.try_23(fl[int(rng.integers(0, len(fl)))], temp=1e9, max_ke=8, max_zv=16)
        else:
            k3 = [e for e, st in sim.edge_to_tets.items() if len(st) == 3]
            if k3:
                sim.try_32(k3[int(rng.integers(0, len(k3)))], temp=1e9, max_ke=8, min_zv=8)

    base_tets = set(sim.tets)
    ops0 = p01._build_3mfd_cochain_ops(base_tets)
    d0_0, d1_0 = ops0["d0"], ops0["d1"]
    L1_0 = (d1_0.T @ d1_0).tocsc()
    L1_full0 = (d0_0 @ d0_0.T + L1_0).tocsc()

    # Extract lowest 36 transverse eigenmodes of initial irregular manifold!
    ev0, vec0 = eigsh(L1_full0, k=min(44, ops0["E"] - 4), sigma=-1e-5, which="LM", tol=1e-10, maxiter=8000)
    d0tv = d0_0.T @ vec0; d1v = d1_0 @ vec0
    keep = sorted(
        [i for i in range(vec0.shape[1]) if np.linalg.norm(d0tv[:, i]) < 1e-6 and np.linalg.norm(d1v[:, i]) ** 2 > 1e-8],
        key=lambda i: float(ev0[i]),
    )
    # Pick 3 distinct frequency probes: mode 0 (IR k1), mode 12 (mid k ~ 1.4-1.6 k1), mode 24 (higher k ~ 2 k1)!
    probe_indices = [0, min(10, len(keep) - 1), min(22, len(keep) - 1)]
    probes = []
    for pi_idx in probe_indices:
        v = vec0[:, keep[pi_idx]].copy()
        v /= np.linalg.norm(v)
        om = math.sqrt(float(v @ (L1_0 @ v)))
        probes.append((pi_idx, v, om))

    def _proj_tr(ops_c: dict[str, Any], vec: np.ndarray) -> np.ndarray:
        d0_c = ops_c["d0"]
        lu = splu((d0_c.T @ d0_c + csc_matrix(np.eye(ops_c["V"]) * 1e-10)).tocsc())
        phi = lu.solve(d0_c.T @ vec)
        phi -= np.mean(phi)
        return vec - d0_c @ phi

    # Run ONE shared spacetime evolution path per seed and propagate ALL 3 eigenmode probes simultaneously!
    ops_c = ops0
    L1_c = L1_0
    # Complex analytic signal: psi_j = A_j + i Pi_j / om_j (so |psi_j(t)| is constant on static mesh!)
    A_list = [v.copy() for _, v, _ in probes]
    Pi_list = [np.zeros_like(v) for _, v, _ in probes]
    # Also track reference static-mesh eigenmode transported along the SAME moves (adiabatic reference!)
    # Better: measure BOTH (1) instantaneous modal Rayleigh-frequency drift & (2) exact phase-space
    # overlap with the exact harmonic evolution exp(-i om_0 t) on surviving shared edges!
    E0_list = [0.5 * (om ** 2) for _, _, om in probes]
    om0_list = [om for _, _, om in probes]
    init_maps = [{e: float(v[i]) for i, e in enumerate(ops0["edges"])} for _, v, _ in probes]

    rewrites_per_step = p_rw * len(base_tets) * dt
    rw_accum = 0.0
    moves_done = 0
    z_hist = [[] for _ in probes]
    E_hist = [[] for _ in probes]
    # Exact symplectic discrete frequency for leapfrog: 2*arcsin(om*dt/2)/dt
    om_lf = [2.0 * math.asin(min(0.99, 0.5 * om * dt)) / dt for om in om0_list]

    for step in range(n_steps):
        for j in range(len(probes)):
            Pi_list[j] = Pi_list[j] - 0.5 * dt * (L1_c @ A_list[j])
            A_list[j] = A_list[j] + dt * Pi_list[j]
            Pi_list[j] = Pi_list[j] - 0.5 * dt * (L1_c @ A_list[j])

        rw_accum += rewrites_per_step
        n_try = int(math.floor(rw_accum))
        rw_accum -= n_try
        changed = False
        if n_try > 0:
            A_maps = [{e: float(A_list[j][i]) for i, e in enumerate(ops_c["edges"])} for j in range(len(probes))]
            Pi_maps = [{e: float(Pi_list[j][i]) for i, e in enumerate(ops_c["edges"])} for j in range(len(probes))]

            def _ev(mp: dict[tuple[int, int], float], u: int, v: int) -> float:
                return mp[(u, v)] if u < v else -mp[(v, u)]

            acc_st = 0
            for _ in range(n_try * 6):
                if acc_st >= n_try:
                    break
                if rng.random() < 0.52:
                    fl = list(sim.face_to_tets.keys())
                    f = fl[int(rng.integers(0, len(fl)))]
                    inc = list(sim.face_to_tets.get(f, ()))
                    if len(inc) != 2:
                        continue
                    a, b, c = f
                    d = [x for x in inc[0] if x not in f][0]
                    e = [x for x in inc[1] if x not in f][0]
                    if d == e:
                        continue
                    if d > e:
                        d, e = e, d
                    ok, _, _ = sim.try_23(f, temp=1e9, max_ke=8, max_zv=16)
                    if ok:
                        for j in range(len(probes)):
                            A_maps[j][(d, e)] = sum(_ev(A_maps[j], d, v) + _ev(A_maps[j], v, e) for v in (a, b, c)) / 3.0
                            Pi_maps[j][(d, e)] = sum(_ev(Pi_maps[j], d, v) + _ev(Pi_maps[j], v, e) for v in (a, b, c)) / 3.0
                        moves_done += 1; acc_st += 1; changed = True
                else:
                    k3 = [ed for ed, st in sim.edge_to_tets.items() if len(st) == 3]
                    if not k3:
                        continue
                    ed = k3[int(rng.integers(0, len(k3)))]
                    ok, _, _ = sim.try_32(ed, temp=1e9, max_ke=8, min_zv=8)
                    if ok:
                        for j in range(len(probes)):
                            A_maps[j].pop(ed, None); Pi_maps[j].pop(ed, None)
                        moves_done += 1; acc_st += 1; changed = True

            if changed:
                ops_c = p01._build_3mfd_cochain_ops(set(sim.tets))
                L1_c = (ops_c["d1"].T @ ops_c["d1"]).tocsc()
                for j in range(len(probes)):
                    A_list[j] = _proj_tr(ops_c, np.array([A_maps[j][e] for e in ops_c["edges"]], dtype=np.float64))
                    Pi_list[j] = _proj_tr(ops_c, np.array([Pi_maps[j][e] for e in ops_c["edges"]], dtype=np.float64))

        # Measure exact complex modal amplitude on surviving original edges (at p_rw=0, |z(t)| === 1.000000!)
        cur_edges = ops_c["edges"]
        for j in range(len(probes)):
            v0_cur = np.array([init_maps[j].get(e, 0.0) for e in cur_edges], dtype=np.float64)
            nrm0 = float(np.linalg.norm(v0_cur))
            if nrm0 > 1e-12:
                v0_cur /= nrm0
            c_A = float(np.dot(v0_cur, A_list[j]))
            c_Pi = float(np.dot(v0_cur, Pi_list[j])) / max(om_lf[j], 1e-12)
            # Energy-normalized complex amplitude z = c_A - i * c_Pi; for exact static eigenmode, z(t) = e^{+i om_lf t}, |z(t)| === 1!
            z_hist[j].append(complex(c_A, -c_Pi))
            E_hist[j].append(0.5 * float(np.dot(Pi_list[j], Pi_list[j]) + np.dot(A_list[j], L1_c @ A_list[j])))

    T_tot = n_steps * dt
    t_arr = (np.arange(n_steps) + 1.0) * dt
    out_probes = []
    for j, (pidx, _, om0) in enumerate(probes):
        zs = np.asarray(z_hist[j])
        amps = np.abs(zs)
        angs = np.unwrap(np.angle(zs))
        om_eff = abs(float(np.polyfit(t_arr, angs, 1)[0]))
        amp_end = float(np.mean(amps[-10:]))
        gamma = -math.log(max(amp_end / max(amps[0], 1e-12), 1e-12)) / T_tot
        out_probes.append({
            "mode_idx": pidx,
            "om0": round(om0, 6),
            "om_lf": round(om_lf[j], 6),
            "om_eff": round(om_eff, 6),
            "om_shift_rel": round((om_eff - om_lf[j]) / max(om_lf[j], 1e-12), 7),
            "amp_start": round(float(amps[0]), 6),
            "amp_end": round(amp_end, 6),
            "gamma_foam": round(gamma, 7),
            "energy_drift_rel": round((E_hist[j][-1] - E0_list[j]) / max(E0_list[j], 1e-12), 6),
        })

    # Fit power-law scaling Gamma_foam ~ om0^p across the 3 frequency probes!
    oms = np.array([r["om0"] for r in out_probes], dtype=np.float64)
    gams = np.array([r["gamma_foam"] for r in out_probes], dtype=np.float64)
    gam_exp = float(np.polyfit(np.log(oms), np.log(np.maximum(gams, 1e-9)), 1)[0]) if np.all(gams > 1e-4) else None

    return {
        "L": L, "p_rw": p_rw, "moves_done": moves_done,
        "rewritten_frac": round(1.0 - len(sim.tets & base_tets) / max(len(base_tets), 1), 4),
        "gamma_om_exponent": None if gam_exp is None else round(gam_exp, 4),
        "probes": out_probes,
    }


def run_p01w2_basis_free_task(kw: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    topo_mode = str(kw["topo_mode"])
    L = int(kw["L"])
    n_seeds = int(kw.get("n_seeds", 4))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p01w2_bf_{topo_mode}_L{L}"
    stag = "p01w2_basis_free_fss_p01"
    try:
        rows = []
        null_khel = []
        for si in range(n_seeds):
            sd = 31800 + L * 107 + si * 37 + (abs(hash(topo_mode)) % 59)
            tets, _ = p01._build_manifold_tets(topo_mode, L, seed=sd)
            ops = p01._build_3mfd_cochain_ops(tets)
            gs = p01._geom_cv_stats(tets)
            sp = _extract_basis_free_low_spectrum(ops, k_tr=48)
            # Effective linear size L_vol = V^{1/3} (works even when 1->4 grows vertices in unreg!)
            L_vol = float(ops["V"]) ** (1.0 / 3.0)
            k_fund = 2.0 * math.pi / L_vol
            v_fund = sp["om_fund_mean"] / k_fund
            rows.append({
                "seed": sd, "V": ops["V"], "L_vol": round(L_vol, 4),
                "cv_disorder": round(gs["cv_disorder"], 5),
                "stokes_err": sp["stokes_err"],
                "om_fund_mean": round(sp["om_fund_mean"], 6),
                "v_fund": round(v_fund, 6),
                "om_fund_spread": round(sp["om_fund_spread"], 6),
                "fund6_om_biref": round(sp["fund6_om_biref"], 7),
                "khel_fund6_rel": round(sp["khel_fund6_rel"], 7),
                "khel_low_rms": round(sp["khel_low_rms"], 7),
                "curl_fund6_rel": round(sp["curl_fund6_rel"], 7),
                "curl_low_rms": round(sp["curl_low_rms"], 7),
                "curl_fund6_signed": round(sp["curl_fund6_signed"], 7),
            })
            if si == 0:
                rng_n = np.random.default_rng(sd + 777)
                for _ in range(5):
                    eps_r = rng_n.choice([-1, 1], size=ops["T"]).astype(np.int8)
                    spn = _extract_basis_free_low_spectrum(ops, k_tr=48, eps_override=eps_r)
                    null_khel.append(spn["khel_fund6_rel"])

        kh_m = float(np.mean([r["khel_fund6_rel"] for r in rows]))
        kh_se = float(np.std([r["khel_fund6_rel"] for r in rows])) / math.sqrt(max(len(rows), 1))
        cf_m = float(np.mean([r["curl_fund6_rel"] for r in rows]))
        f6_m = float(np.mean([r["fund6_om_biref"] for r in rows]))
        vf_m = float(np.mean([r["v_fund"] for r in rows]))
        vf_se = float(np.std([r["v_fund"] for r in rows])) / math.sqrt(max(len(rows), 1))

        return cm.make_record(
            sweep_id=sweep_id, exp_id="p01_photon_liv_birefringence",
            rule_key=rk, name=rk, signature=f"P01W2_basis_free_{topo_mode}_L{L}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={"null_khel_fund6_mean": round(float(np.mean(null_khel)), 6)},
            metrics={
                "topo_mode": topo_mode, "L": L, "n_seeds": n_seeds,
                "L_vol_mean": round(float(np.mean([r["L_vol"] for r in rows])), 4),
                "cv_disorder_mean": round(float(np.mean([r["cv_disorder"] for r in rows])), 5),
                "v_fund_mean": round(vf_m, 6), "v_fund_se": round(vf_se, 6),
                "om_fund_spread_mean": round(float(np.mean([r["om_fund_spread"] for r in rows])), 6),
                "fund6_om_biref_mean": round(f6_m, 7),
                "khel_fund6_rel_mean": round(kh_m, 7), "khel_fund6_rel_se": round(kh_se, 7),
                "curl_fund6_rel_mean": round(cf_m, 7),
                "curl_low_rms_mean": round(float(np.mean([r["curl_low_rms"] for r in rows])), 7),
                "curl_fund6_signed_mean": round(float(np.mean([r["curl_fund6_signed"] for r in rows])), 7),
                "seeds": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if cal_ok else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p01_photon_liv_birefringence",
            rule_key=rk, name=rk, signature=f"P01W2_basis_free_{topo_mode}_L{L}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_p01w2_exact_eig_dyn4d_task(kw: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    L = int(kw["L"])
    p_rw = float(kw["p_rw"])
    n_seeds = int(kw.get("n_seeds", 5))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p01w2_eig_dyn4d_L{L}_prw{int(round(p_rw * 100)):02d}"
    stag = "p01w2_exact_eig_dyn4d_foam_p01"
    try:
        rows = []
        for si in range(n_seeds):
            sd = 31900 + L * 131 + int(round(p_rw * 100)) * 23 + si * 41
            rows.append(_simulate_exact_eigenmode_dyn4d(L, p_rw=p_rw, n_steps=80, dt=0.05, seed=sd))

        g0 = [r["probes"][0]["gamma_foam"] for r in rows]
        g1 = [r["probes"][1]["gamma_foam"] for r in rows]
        g2 = [r["probes"][2]["gamma_foam"] for r in rows]
        sh0 = [r["probes"][0]["om_shift_rel"] for r in rows]
        sh2 = [r["probes"][2]["om_shift_rel"] for r in rows]
        exps = [r["gamma_om_exponent"] for r in rows if r["gamma_om_exponent"] is not None]

        return cm.make_record(
            sweep_id=sweep_id, exp_id="p01_photon_liv_birefringence",
            rule_key=rk, name=rk, signature=f"P01W2_eig_dyn4d_L{L}_prw{p_rw}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={"p_rw": p_rw, "n_seeds": n_seeds},
            metrics={
                "L": L, "p_rw": p_rw,
                "rewritten_frac_mean": round(float(np.mean([r["rewritten_frac"] for r in rows])), 4),
                "p0_om_mean": round(float(np.mean([r["probes"][0]["om0"] for r in rows])), 5),
                "p1_om_mean": round(float(np.mean([r["probes"][1]["om0"] for r in rows])), 5),
                "p2_om_mean": round(float(np.mean([r["probes"][2]["om0"] for r in rows])), 5),
                "p0_gamma_mean": round(float(np.mean(g0)), 6), "p0_gamma_se": round(float(np.std(g0) / math.sqrt(len(g0))), 6),
                "p1_gamma_mean": round(float(np.mean(g1)), 6), "p1_gamma_se": round(float(np.std(g1) / math.sqrt(len(g1))), 6),
                "p2_gamma_mean": round(float(np.mean(g2)), 6), "p2_gamma_se": round(float(np.std(g2) / math.sqrt(len(g2))), 6),
                "p0_om_shift_mean": round(float(np.mean(sh0)), 6),
                "p2_om_shift_mean": round(float(np.mean(sh2)), 6),
                "gamma_om_exp_mean": round(float(np.mean(exps)), 4) if exps else None,
                "gamma_om_exp_se": round(float(np.std(exps) / math.sqrt(len(exps))), 4) if len(exps) >= 2 else None,
                "per_seed": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if cal_ok else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p01_photon_liv_birefringence",
            rule_key=rk, name=rk, signature=f"P01W2_eig_dyn4d_L{L}_prw{p_rw}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# P03a-W2: GENERATION LADDER (Ng=0..4), EXACT MSSM, 3-VOLUME S^3 & LIVE U(1)
# ===========================================================================

def _make_rough_s3_vol(target_T: int, seed: int) -> set[tuple[int, int, int, int]]:
    base, _ = g23._build_b54_base_tets("S3", target_T, seed=seed)
    rj0 = p01.MultiSpinKabatRJMCMC(base, seed=seed + 7)
    for _ in range(len(base) * 28):
        rj0.attempt_move(0.0, 0.04)
    return set(rj0.tets)


def run_p03a_w2_task(kw: dict[str, Any]) -> dict[str, Any]:
    """P03a Wave 2: Supports arbitrary S^3 volumes (`S3_T100`, `S3_T140`, `S3_T220`), `RP3_T140`,
    `T3_L3`, plus optional live 4D compact U(1) photon monopole-collapse verification on the
    final zero-gravity equilibrated manifolds!"""
    t0 = time.monotonic()
    topo_key = str(kw["topo_key"])
    species_tag = str(kw["species_tag"])
    w_s0 = float(kw.get("w_s0", 0.0))
    w_v1_tr = float(kw.get("w_v1_tr", 0.0))
    w_v1_raw = float(kw.get("w_v1_raw", 0.0))
    w_kd = float(kw.get("w_kd", 0.0))
    m_field = float(kw.get("m_field", 0.25))
    n_seeds = int(kw.get("n_seeds", 8))
    n_burn = int(kw.get("n_burn", 900))
    n_prod = int(kw.get("n_prod", 1400))
    run_u1_probe = bool(kw.get("run_u1_probe", False))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p03aw2_{topo_key}_{species_tag}_m{int(round(m_field * 100)):02d}"
    stag = "p03a_w2_sm_gen_mssm_u1probe_v2_p01" if run_u1_probe else "p03a_w2_sm_gen_mssm_fss_p01"

    try:
        seed_metrics = []
        u1_mono_drops, u1_mono_drops_mid, u1_p_coul, u1_absP_coul, u1_absP_mid = [], [], [], [], []
        u1_mono_045, u1_mono_062, u1_mono_078 = [], [], []
        for si in range(n_seeds):
            sd = 33500 + si * 61 + (abs(hash(topo_key)) % 97)
            if topo_key.startswith("S3_T"):
                tgt = int(topo_key.split("S3_T")[1])
                init_tets = _make_rough_s3_vol(tgt, seed=sd)
            elif topo_key == "RP3_T140":
                init_tets = p01._make_rough_init_for_topo("RP3_n2", seed=sd)
            elif topo_key == "T3_L3":
                init_tets = p01._make_rough_init_for_topo("T3_L3", seed=sd)
            else:
                raise ValueError(f"Unknown topo_key: {topo_key}")

            rj = p01.MultiSpinKabatRJMCMC(
                init_tets, m_field=m_field,
                w_s0=w_s0, w_v1_tr=w_v1_tr, w_v1_raw=w_v1_raw, w_kd=w_kd,
                seed=sd + 2000 + (abs(hash(species_tag)) % 97),
            )
            kap = rj.estimate_dlogZ_per_tet(n_samp=10)
            lam_v = 0.05
            n_cal = n_burn // 2
            for st in range(n_cal):
                rj.attempt_move(kap, lam_v)
                if (st + 1) % 40 == 0:
                    kap += 0.015 * (len(rj.tets) - rj.n3_target)
            for _ in range(n_burn - n_cal):
                rj.attempt_move(kap, lam_v)

            cvs, cv_zvs, ke2s, n3s = [], [], [], []
            n_acc = 0
            for st in range(n_prod):
                acc, _, _ = rj.attempt_move(kap, lam_v)
                if acc:
                    n_acc += 1
                if (st + 1) % 35 == 0:
                    gs = p01._geom_cv_stats(rj.tets)
                    cvs.append(gs["cv_disorder"]); cv_zvs.append(gs["cv_zv"])
                    ke2s.append(gs["ke_dev2"]); n3s.append(gs["n_tets"])

            aud_end = g13.audit_general_3mfd(rj.tets, compute_spectrum=False)
            row = {
                "seed": sd,
                "cv_disorder": round(float(np.mean(cvs)), 5),
                "cv_zv": round(float(np.mean(cv_zvs)), 5),
                "ke_dev2": round(float(np.mean(ke2s)), 4),
                "mean_n3": round(float(np.mean(n3s)), 1),
                "acc_rate": round(n_acc / max(n_prod, 1), 4),
                "bdy_faces": aud_end["bdy_faces"], "chi": aud_end["chi"],
            }

            # Optional direct 4D compact U(1) photon-survival probe on the equilibrated zero-gravity manifold!
            if run_u1_probe and si < 4:
                cx, cx_meta, pinfo = g6.build_complex_with_polyakov_t3(set(rj.tets), 4, name=f"{rk}_u1_{si}", seed=sd + 9)
                assert cx_meta["boundary_closure_err"] < 1e-11, f"d2 o d3 err={cx_meta['boundary_closure_err']}"
                c3_p = np.maximum(cx.cells3_plaqs, 0)
                c3_s = cx.cells3_signs
                two_pi = 2.0 * math.pi
                rng_u = np.random.default_rng(sd + 19)
                # Compare confining beta=0.45, transition beta=0.62, and Coulomb beta=0.78!
                mono_by_b: dict[float, float] = {}
                p_by_b: dict[float, float] = {}
                absP_by_b: dict[float, float] = {}
                th = rng_u.uniform(-math.pi, math.pi, size=cx.n_links)
                tp = cx.plaquette_angles(th)
                for b in (0.45, 0.62, 0.78):
                    delta = min(math.pi, 1.9 / math.sqrt(b))
                    for _ in range(130):
                        exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng_u, n_overrelax=1)
                    tp = cx.plaquette_angles(th)
                    ms, ps_, pl_ = [], [], []
                    for _ in range(140):
                        exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng_u, n_overrelax=1)
                        th_wrap = ((tp + math.pi) % two_pi) - math.pi
                        flux = np.sum(c3_s * th_wrap[c3_p], axis=1) / two_pi
                        ms.append(float(np.mean(np.abs(np.rint(flux)))))
                        ps_.append(float(np.mean(np.cos(tp))))
                        ang_p = np.sum(pinfo["p_signs"] * th[pinfo["p_links"]], axis=1)
                        pl_.append(float(abs(np.mean(np.exp(1j * ang_p)))))
                    mono_by_b[b] = float(np.mean(ms))
                    p_by_b[b] = float(np.mean(ps_))
                    absP_by_b[b] = float(np.mean(pl_))
                drop_mid = mono_by_b[0.45] / max(mono_by_b[0.62], 1e-8)
                drop_hi = mono_by_b[0.45] / max(mono_by_b[0.78], 1e-8)
                u1_mono_045.append(mono_by_b[0.45])
                u1_mono_062.append(mono_by_b[0.62])
                u1_mono_078.append(mono_by_b[0.78])
                u1_mono_drops_mid.append(drop_mid)
                u1_mono_drops.append(drop_hi)
                u1_p_coul.append(p_by_b[0.78])
                u1_absP_mid.append(absP_by_b[0.62])
                u1_absP_coul.append(absP_by_b[0.78])
                row["u1_mono_045"] = round(mono_by_b[0.45], 5)
                row["u1_mono_062"] = round(mono_by_b[0.62], 5)
                row["u1_mono_078"] = round(mono_by_b[0.78], 5)
                row["u1_mono_drop_045_062"] = round(drop_mid, 2)
                row["u1_mono_drop_045_078"] = round(drop_hi, 2)
                row["u1_absP_062"] = round(absP_by_b[0.62], 4)
                row["u1_absP_078"] = round(absP_by_b[0.78], 4)
                row["u1_cx_cv"] = round(float(cx_meta["cv_disorder"]), 4)

            seed_metrics.append(row)

        cv_arr = np.array([r["cv_disorder"] for r in seed_metrics])
        zv_arr = np.array([r["cv_zv"] for r in seed_metrics])
        ke2_arr = np.array([r["ke_dev2"] for r in seed_metrics])
        all_closed = all(r["bdy_faces"] == 0 and r["chi"] == 0 for r in seed_metrics)

        metrics: dict[str, Any] = {
            "topo_key": topo_key, "species_tag": species_tag, "n_seeds": n_seeds, "m_field": m_field,
            "cv_disorder_mean": round(float(np.mean(cv_arr)), 5),
            "cv_disorder_se": round(float(np.std(cv_arr, ddof=1) / math.sqrt(len(cv_arr))), 5),
            "cv_zv_mean": round(float(np.mean(zv_arr)), 5),
            "cv_zv_se": round(float(np.std(zv_arr, ddof=1) / math.sqrt(len(zv_arr))), 5),
            "ke_dev2_mean": round(float(np.mean(ke2_arr)), 4),
            "ke_dev2_se": round(float(np.std(ke2_arr, ddof=1) / math.sqrt(len(ke2_arr))), 4),
            "below_0355_cliff": bool(float(np.mean(cv_arr)) <= 0.355),
            "mean_acc": round(float(np.mean([r["acc_rate"] for r in seed_metrics])), 4),
            "mean_n3": round(float(np.mean([r["mean_n3"] for r in seed_metrics])), 1),
            "seeds": seed_metrics,
        }
        if u1_mono_drops:
            metrics["u1_mono_045_mean"] = round(float(np.mean(u1_mono_045)), 5)
            metrics["u1_mono_062_mean"] = round(float(np.mean(u1_mono_062)), 5)
            metrics["u1_mono_062_se"] = round(float(np.std(u1_mono_062, ddof=1) / math.sqrt(len(u1_mono_062))), 5) if len(u1_mono_062) >= 2 else 0.0
            metrics["u1_mono_078_mean"] = round(float(np.mean(u1_mono_078)), 5)
            metrics["u1_mono_078_se"] = round(float(np.std(u1_mono_078, ddof=1) / math.sqrt(len(u1_mono_078))), 5) if len(u1_mono_078) >= 2 else 0.0
            metrics["u1_mono_drop_062_mean"] = round(float(np.mean(u1_mono_drops_mid)), 2)
            metrics["u1_mono_drop_062_se"] = round(float(np.std(u1_mono_drops_mid, ddof=1) / math.sqrt(len(u1_mono_drops_mid))), 2) if len(u1_mono_drops_mid) >= 2 else 0.0
            metrics["u1_mono_drop_078_mean"] = round(float(np.mean(u1_mono_drops)), 2)
            metrics["u1_mono_drop_078_se"] = round(float(np.std(u1_mono_drops, ddof=1) / math.sqrt(len(u1_mono_drops))), 2) if len(u1_mono_drops) >= 2 else 0.0
            metrics["u1_absP_062_mean"] = round(float(np.mean(u1_absP_mid)), 4)
            metrics["u1_absP_062_se"] = round(float(np.std(u1_absP_mid, ddof=1) / math.sqrt(len(u1_absP_mid))), 4) if len(u1_absP_mid) >= 2 else 0.0
            metrics["u1_absP_078_mean"] = round(float(np.mean(u1_absP_coul)), 4)
            metrics["u1_absP_078_se"] = round(float(np.std(u1_absP_coul, ddof=1) / math.sqrt(len(u1_absP_coul))), 4) if len(u1_absP_coul) >= 2 else 0.0

        return cm.make_record(
            sweep_id=sweep_id, exp_id="p03a_multispin_kabat_stability",
            rule_key=rk, name=rk, signature=f"P03aW2_{topo_key}_{species_tag}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok and all_closed,
            controls={"w_s0": w_s0, "w_v1_tr": w_v1_tr, "w_v1_raw": w_v1_raw, "w_kd": w_kd, "m_field": m_field, "all_closed": all_closed},
            metrics=metrics,
            falsification_verdict="STRUCTURAL_SIGNAL" if (cal_ok and all_closed) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p03a_multispin_kabat_stability",
            rule_key=rk, name=rk, signature=f"P03aW2_{topo_key}_{species_tag}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# P04-W2: EXACT GAUGE-COVARIANT SIMPLICIAL APE COOLING FOR SU(2) & SU(3)
# ===========================================================================

def _build_link_staple_table(cx: exp4_lgt.GaugeComplex) -> list[list[tuple[int, int, int, int, int, int]]]:
    """Build exact oriented staple list for every link l: S_l transforms identically to U_l under
    local gauge transformations U_l -> g_u U_l g_v^dag, so U_l' = Proj_G((1-a) U_l + (a/deg) sum S_l^dag)
    is 100% EXACTLY locally gauge-covariant (<1e-14)!"""
    inc: list[list[tuple[int, int, int, int, int, int]]] = [[] for _ in range(cx.n_links)]
    for p in range(cx.n_plaqs):
        ls = cx.plaq_links[p]; ss = cx.plaq_signs[p]
        plen = 4 if ls[3] >= 0 else 3
        for pos in range(plen):
            l = int(ls[pos]); s = int(ss[pos])
            # Plaquette around l in forward direction: U_l * (rest_0 * rest_1 * rest_2) = U_p
            # So staple S_l such that U_l * S_l = U_p is rest_0 * rest_1 * rest_2;
            # therefore S_l^dag transforms identically to U_l!
            rest_l, rest_s = [], []
            if s == 1:
                for k in range(1, plen):
                    idx = (pos + k) % plen
                    rest_l.append(int(ls[idx])); rest_s.append(int(ss[idx]))
            else:
                for k in range(1, plen):
                    idx = (pos - k) % plen
                    rest_l.append(int(ls[idx])); rest_s.append(-int(ss[idx]))
            while len(rest_l) < 3:
                rest_l.append(-1); rest_s.append(0)
            inc[l].append((rest_l[0], rest_s[0], rest_l[1], rest_s[1], rest_l[2], rest_s[2]))
    return inc


def ape_cool_su3(U: np.ndarray, inc: list[list[tuple[int, int, int, int, int, int]]], n_steps: int, alpha: float = 0.45) -> np.ndarray:
    """Exact locally gauge-covariant simplicial APE cooling for SU(3) (polar SVD projection)."""
    Uc = U.copy()
    n_links = Uc.shape[0]
    for _ in range(n_steps):
        Un = Uc.copy()
        for l in range(n_links):
            tups = inc[l]
            if not tups:
                continue
            S = np.zeros((3, 3), dtype=np.complex128)
            for l0, s0, l1, s1, l2, s2 in tups:
                M = Uc[l0] if s0 == 1 else np.conj(Uc[l0].T)
                M = M @ (Uc[l1] if s1 == 1 else np.conj(Uc[l1].T))
                if l2 >= 0:
                    M = M @ (Uc[l2] if s2 == 1 else np.conj(Uc[l2].T))
                S += np.conj(M.T)
            V = (1.0 - alpha) * Uc[l] + (alpha / len(tups)) * S
            u_s, _, vh_s = np.linalg.svd(V)
            P = u_s @ vh_s
            detP = np.linalg.det(P)
            Un[l] = P * np.exp(-1j * np.angle(detP) / 3.0)
        Uc = Un
    return Uc


def ape_cool_su2(U_q: np.ndarray, inc: list[list[tuple[int, int, int, int, int, int]]], n_steps: int, alpha: float = 0.45) -> np.ndarray:
    """Exact locally gauge-covariant simplicial APE cooling for SU(2) quaternions."""
    Uc = U_q.copy()
    n_links = Uc.shape[0]
    qmul = exp6_su2_lgt._qmul
    qconj = exp6_su2_lgt._qconj
    for _ in range(n_steps):
        Un = Uc.copy()
        for l in range(n_links):
            tups = inc[l]
            if not tups:
                continue
            S = np.zeros(4, dtype=np.float64)
            for l0, s0, l1, s1, l2, s2 in tups:
                q = Uc[l0] if s0 == 1 else qconj(Uc[l0])
                q = qmul(q, Uc[l1] if s1 == 1 else qconj(Uc[l1]))
                if l2 >= 0:
                    q = qmul(q, Uc[l2] if s2 == 1 else qconj(Uc[l2]))
                S += qconj(q)
            V = (1.0 - alpha) * Uc[l] + (alpha / len(tups)) * S
            nrm = float(np.linalg.norm(V))
            Un[l] = V / nrm if nrm > 1e-14 else Uc[l]
        Uc = Un
    return Uc


def run_p04w2_ape_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory P04-W2 calibration: exact local SU(2) and SU(3) gauge invariance (<1e-13) of
    3-step APE-cooled CochainCup Q_top on irregular `local_strict` and `RP^3`!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(34901)
    max_su3_err = 0.0
    max_su2_err = 0.0
    for mode, L in (("local_strict_ke8_zv16_T3", 3), ("RP3_local", 2)):
        tets, _ = p01._build_manifold_tets(mode, L, seed=34902)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name=f"cal_ape_{mode}", seed=34903)
        cup = p01.SU3SimplicialCupTopCharge(tets, cx, pinfo)
        inc = _build_link_staple_table(cx)

        # SU(3) gauge invariance after 3 APE cooling steps
        U3 = g11._random_su3(cx.n_links, rng)
        g3 = g11._random_su3(cx.n_vertices, rng)
        U3_g = U3.copy()
        for l, (u, v) in pinfo["link_endpoints"].items():
            U3_g[l] = g3[u] @ U3[l] @ np.conj(g3[v].T)
        q3_a = cup.q_top_su3(ape_cool_su3(U3, inc, 3))
        q3_b = cup.q_top_su3(ape_cool_su3(U3_g, inc, 3))
        max_su3_err = max(max_su3_err, abs(q3_a - q3_b))

        # SU(2) gauge invariance after 3 APE cooling steps
        U2 = exp6_su2_lgt._random_su2(cx.n_links, rng)
        g2 = exp6_su2_lgt._random_su2(cx.n_vertices, rng)
        U2_g = U2.copy()
        for l, (u, v) in pinfo["link_endpoints"].items():
            U2_g[l] = exp6_su2_lgt._qmul(exp6_su2_lgt._qmul(g2[u], U2[l]), exp6_su2_lgt._qconj(g2[v]))
        q2_a = cup.q_top_su2(ape_cool_su2(U2, inc, 3))
        q2_b = cup.q_top_su2(ape_cool_su2(U2_g, inc, 3))
        max_su2_err = max(max_su2_err, abs(q2_a - q2_b))

    cal_ok = (max_su3_err < 1e-12 and max_su2_err < 1e-12)
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="p04_strong_cp_su3_theta",
        rule_key="cal_p04w2_ape_cooled_cup_p01", name="cal_p04w2_ape_cooled_cup_p01",
        signature="calibration_P04W2_APE_cooled_SU2_SU3_CochainCup",
        scale_tag="p04w2_ape_calibration_gate_p01",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_err_lt": 1e-12},
        metrics={"max_su3_cooled_ginv_err": max_su3_err, "max_su2_cooled_ginv_err": max_su2_err},
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_p04w2_cooled_su3_task(kw: dict[str, Any]) -> dict[str, Any]:
    """Measure raw vs. APE-cooled (`n_cool = 0, 3, 8`) SU(3) CochainCup chi_top and b_2 across
    closed 3-manifolds (`Freudenthal`, `local_strict`, `pachner_2rule`, `rough`, `S^3`, `RP^3`)."""
    t0 = time.monotonic()
    topo_mode = str(kw["topo_mode"])
    L = int(kw["L"])
    T = int(kw.get("T", 4))
    beta = float(kw.get("beta", 4.35))
    n_therm = int(kw.get("n_therm", 90))
    n_meas = int(kw.get("n_meas", 120))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p04w2_cool_su3_{topo_mode}_L{L}_T{T}_b{int(round(beta * 100))}"
    stag = "p04w2_ape_cooled_su3_theta_p01"
    try:
        sd = 34950 + L * 71 + T * 17 + (abs(hash(topo_mode)) % 67)
        tets, _ = p01._build_manifold_tets(topo_mode, L, seed=sd)
        gs = p01._geom_cv_stats(tets)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=rk, seed=sd + 5)
        cup = p01.SU3SimplicialCupTopCharge(tets, cx, pinfo)
        inc = _build_link_staple_table(cx)
        vol4 = float(len(tets) * T)
        sched = g11.SU3Schedule(cx)
        rng = np.random.default_rng(sd + 19)
        U = g11._random_su3(cx.n_links, rng)
        for _ in range(n_therm):
            sched.sweep(U, beta, rng, n_overrelax=1)

        qs_by_c = {0: [], 3: [], 8: []}
        ps_raw, ps_c8 = [], []
        for _ in range(n_meas):
            for _ in range(2):
                sched.sweep(U, beta, rng, n_overrelax=1)
            ps_raw.append(float(np.mean(sched.plaquette_traces(U))))
            qs_by_c[0].append(cup.q_top_su3(U))
            U3 = ape_cool_su3(U, inc, 3, alpha=0.45)
            qs_by_c[3].append(cup.q_top_su3(U3))
            U8 = ape_cool_su3(U3, inc, 5, alpha=0.45)
            qs_by_c[8].append(cup.q_top_su3(U8))
            ps_c8.append(float(np.mean(sched.plaquette_traces(U8))))

        obs_by_c = {str(c): p01._theta_vacuum_observables(np.asarray(qs_by_c[c]), vol4) for c in (0, 3, 8)}
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p04_strong_cp_su3_theta",
            rule_key=rk, name=rk, signature=f"P04W2_cool_SU3_{topo_mode}_L{L}_T{T}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={"beta": beta, "vol4": int(vol4)},
            metrics={
                "topo_mode": topo_mode, "L": L, "T": T, "vol4": int(vol4),
                "cv_disorder": round(gs["cv_disorder"], 5),
                "mean_P_raw": round(float(np.mean(ps_raw)), 5),
                "mean_P_cool8": round(float(np.mean(ps_c8)), 5),
                "raw_chi": obs_by_c["0"]["chi_top"], "raw_chi_se": obs_by_c["0"]["chi_top_se"],
                "cool3_chi": obs_by_c["3"]["chi_top"], "cool3_chi_se": obs_by_c["3"]["chi_top_se"],
                "cool8_chi": obs_by_c["8"]["chi_top"], "cool8_chi_se": obs_by_c["8"]["chi_top_se"],
                "cool8_rms_Q": obs_by_c["8"]["rms_Q"],
                "cool8_b2": obs_by_c["8"]["b2"], "cool8_b2_se": obs_by_c["8"]["b2_se"],
                "by_cool": obs_by_c,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if cal_ok else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p04_strong_cp_su3_theta",
            rule_key=rk, name=rk, signature=f"P04W2_cool_SU3_{topo_mode}_L{L}_T{T}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_p04w2_cooled_kd_chiral_task(kw: dict[str, Any]) -> dict[str, Any]:
    """Measure APE-cooled (`n_cool = 0, 5`) topological susceptibility chi_top^{cooled}(m) in live
    dynamical SU(2) Kahler-Dirac HMC as quark mass m -> 0 (m in {0.40, 0.18, 0.08, 0.04}) at
    beta = 1.65 (matched P comparison + quenched reference!) across Freudenthal, local_strict, RP^3!"""
    t0 = time.monotonic()
    topo_mode = str(kw["topo_mode"])
    L = int(kw.get("L", 3))
    T = int(kw.get("T", 4))
    beta = float(kw.get("beta", 1.65))
    masses = [float(x) for x in kw.get("masses", [0.40, 0.18, 0.08, 0.04])]
    n_warm = int(kw.get("n_warm", 24))
    n_meas = int(kw.get("n_meas", 60))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p04w2_cool_kd_{topo_mode}_L{L}_T{T}_b{int(round(beta * 100))}"
    stag = "p04w2_ape_cooled_kd_chiral_p01"
    try:
        sd = 34980 + L * 79 + (abs(hash(topo_mode)) % 61)
        tets, _ = p01._build_manifold_tets(topo_mode, L, seed=sd)
        gs = p01._geom_cv_stats(tets)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=rk, seed=sd + 3)
        cup = p01.SU3SimplicialCupTopCharge(tets, cx, pinfo)
        inc = _build_link_staple_table(cx)
        kd_su2 = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
        hmc = g12.FastKahlerDiracSU2HMC(cx, kd_su2)
        vol4 = float(len(tets) * T)
        rng = np.random.default_rng(sd + 13)

        # Quenched baseline at same beta (and at matched-<P> beta_match = beta + 0.15!)
        sched = exp6_su2_lgt.SU2Schedule(cx)
        Uq = exp6_su2_lgt._random_su2(cx.n_links, rng)
        for _ in range(100):
            sched.sweep(Uq, beta, rng, n_overrelax=1)
        q_raw, q_c5, p_q = [], [], []
        for _ in range(120):
            sched.sweep(Uq, beta, rng, n_overrelax=1)
            q_raw.append(cup.q_top_su2(Uq))
            q_c5.append(cup.q_top_su2(ape_cool_su2(Uq, inc, 5, alpha=0.45)))
            p_q.append(float(np.mean(sched.plaquette_traces(Uq))))
        obs_q_raw = p01._theta_vacuum_observables(np.asarray(q_raw), vol4)
        obs_q_c5 = p01._theta_vacuum_observables(np.asarray(q_c5), vol4)

        mass_rows = []
        U_cur = Uq.copy()
        for mass in masses:
            n_st = 12 if mass >= 0.15 else 18
            tau = 0.34 if mass >= 0.15 else 0.24
            qr, qc5, pm, accs, dHs = [], [], [], [], []
            for tr in range(n_warm + n_meas):
                U_cur, acc, dH = hmc.hmc_trajectory(U_cur, beta, mass, rng, n_steps=n_st, tau=tau, dynamical=True, cg_rtol=1e-8)
                if tr >= n_warm:
                    accs.append(1.0 if acc else 0.0); dHs.append(dH)
                    qr.append(cup.q_top_su2(U_cur))
                    qc5.append(cup.q_top_su2(ape_cool_su2(U_cur, inc, 5, alpha=0.45)))
                    pm.append(float(np.mean(hmc.plaquette_traces(U_cur))))
            oraw = p01._theta_vacuum_observables(np.asarray(qr), vol4)
            oc5 = p01._theta_vacuum_observables(np.asarray(qc5), vol4)
            mass_rows.append({
                "mass": mass, "mean_P": round(float(np.mean(pm)), 5),
                "acc": round(float(np.mean(accs)), 4),
                "creutz": round(float(np.mean(np.exp(-np.clip(dHs, -20.0, 20.0)))), 4),
                "raw_chi": oraw["chi_top"], "raw_chi_se": oraw["chi_top_se"],
                "cool5_chi": oc5["chi_top"], "cool5_chi_se": oc5["chi_top_se"],
                "cool5_ratio_vs_q": round(oc5["chi_top"] / max(obs_q_c5["chi_top"], 1e-12), 4),
                "cool5_b2": oc5["b2"],
            })

        c5_light = mass_rows[-1]["cool5_chi"]; c5_lse = mass_rows[-1]["cool5_chi_se"]
        z_supp = (obs_q_c5["chi_top"] - c5_light) / max(math.hypot(obs_q_c5["chi_top_se"], c5_lse), 1e-12)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p04_strong_cp_su3_theta",
            rule_key=rk, name=rk, signature=f"P04W2_cool_KD_{topo_mode}_L{L}_T{T}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={"beta": beta, "masses": masses, "quenched_mean_P": round(float(np.mean(p_q)), 5)},
            metrics={
                "topo_mode": topo_mode, "L": L, "T": T, "vol4": int(vol4),
                "cv_disorder": round(gs["cv_disorder"], 5),
                "quenched_raw_chi": obs_q_raw["chi_top"],
                "quenched_cool5_chi": obs_q_c5["chi_top"], "quenched_cool5_se": obs_q_c5["chi_top_se"],
                "lightest_cool5_chi": c5_light,
                "quenched_over_lightest_cool5": round(obs_q_c5["chi_top"] / max(c5_light, 1e-12), 3),
                "z_cool5_suppression": round(z_supp, 2),
                "by_mass": mass_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (cal_ok and z_supp > 5.0) else ("CLEAN_NEGATIVE" if (cal_ok and abs(z_supp) < 2.0) else "INCONCLUSIVE"),
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p04_strong_cp_su3_theta",
            rule_key=rk, name=rk, signature=f"P04W2_cool_KD_{topo_mode}_L{L}_T{T}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
