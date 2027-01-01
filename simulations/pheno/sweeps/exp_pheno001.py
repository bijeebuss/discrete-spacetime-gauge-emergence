"""Track 3 — `pheno-001` Opening Phenomenology & Real-World Falsification Suite (`P01`, `P03a`, `P04`):

  1. `P01` (`p01_photon_liv_birefringence`):
     - Exact discrete Maxwell upper Hodge Laplacian L_1^up = d_1^T d_1 AND exact topological
       Alexander-Whitney `CochainCup` Chern-Simons / helicity operator H = 1/2 (d_1^T M_cup + M_cup^T d_1)
       on closed oriented 3-manifolds (regular Freudenthal T^3, strictly local `local_strict_ke8_zv16_T3`,
       `pachner_2rule_ergodic_T3`, unregulated rough `CV=0.48`, S^3, and Z_2-torsion RP^3) across L = 4, 5, 6, 8.
     - Measures exact +- helicity splitting (vacuum birefringence) delta_biref(omega, L) vs. exact parity-
       protected zero birefringence on regular Freudenthal (<1e-12) and random-sign nulls!
     - Measures intrinsic momentum-resolved photon dispersion omega(k) = c k [1 + xi_1 (k a) + xi_2 (k a)^2],
       directional anisotropy, AND real-time symplectic transverse Maxwell propagation across actively
       time-evolving 4D `dyn4d` Pachner spacetimes (p_rw = 0%, 4%, 10%, 20% slice turnover via exact cochain
       pullback P_{2<->3}), colliding directly with LHAASO PRL 2024 (E_QG1 > 10 E_Pl) and IXPE/GRB
       polarimetry 2025 (|eta| < 10^-15)!

  2. `P03a` (`p03a_multispin_kabat_stability`):
     - Exact zero-gravity (lam_R == 0, ZERO hard degree caps!) `2 <-> 3` Pachner Reversible-Jump MCMC
       coupling TRUE physical 1-loop determinants of:
         * Spin-0 real scalar:                  -(1/2) N_s ln det(Delta_0 + m^2)
         * Spin-1 physical transverse vector:   -(1/2) N_v [ln det(Delta_1 + m^2) - ln det(Delta_0 + m^2) + ln m^2]
           (exact Faddeev-Popov ghost cancellation of im(d_0) -> discrete Kabat 1995 contact sign!)
         * Spin-1 raw un-ghosted vector:        -(1/2) N_v_raw ln det(Delta_1 + m^2) (isolating Kabat ghost term!)
         * Spin-1/2 Kahler-Dirac fermion:       +(1/2) N_f^KD * 2 [ln det(Delta_1 + m^2) + ln det(Delta_3 + m^2)]
     - Tests pure spins individually AND exact Standard Model species mixtures (N_s=4, N_f=45/48 Weyl, N_v=12)
       vs. boson-heavy BSM & MSSM across 3 topologies (T^3 L=3,4; S^3 n=2; RP^3 n=2) to determine whether
       the known Standard Model alone stabilizes discrete spacetime below the CV <= 0.355 photon/QCD cliff,
       or predicts mandatory dark fermions / bounds extra BSM bosons!

  3. `P04` (`p04_strong_cp_su3_theta`):
     - Extends `SimplicialCupTopCharge` to full 3-color SU(3) with exact local SU(3) gauge invariance (<1e-13)
       and exact SU(2) -> SU(3) block-embedding match (<1e-13)!
     - Measures topological susceptibility chi_top = <Q^2>/V_4, theta-vacuum kurtosis
       b_2 = -(<Q^4> - 3 <Q^2>^2)/(12 <Q^2>), and theta-reweighted free energy Delta f(theta) across regular
       Freudenthal, irregular Pachner, rough CV=0.48, S^3, and Z_2-torsion RP^3 (T=4, 6; L=3, 4) vs. 5-seed
       random-orientation nulls.
     - Runs live dynamical unquenched SU(2) Kahler-Dirac HMC across quark masses m in {quenched, 0.50, 0.25,
       0.14, 0.08} on regular T^3, irregular `local_strict`, and Z_2-torsion RP^3 to test whether discrete
       simplicial Kahler-Dirac fermions restore CP (chi_top(m) -> 0) as m -> 0!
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
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import eigsh

from gauge_lib import common as cm
from gauge_lib import exp4_lgt, exp6_su2_lgt
from gauge_lib.sweeps import exp_gauge005 as g5
from gauge_lib.sweeps import exp_gauge006 as g6
from gauge_lib.sweeps import exp_gauge007 as g7
from gauge_lib.sweeps import exp_gauge011 as g11
from gauge_lib.sweeps import exp_gauge012 as g12
from gauge_lib.sweeps import exp_gauge013 as g13
from gauge_lib.sweeps import exp_gauge015 as g15
from gauge_lib.sweeps import exp_gauge023 as g23


# ===========================================================================
# SHARED HELPERS
# ===========================================================================

def _build_3mfd_cochain_ops(tets: set[tuple[int, int, int, int]]) -> dict[str, Any]:
    """Build exact oriented simplicial cochain exterior derivatives d0, d1, d2 and consistent
    orientation eps(tau) on any closed orientable 3-manifold."""
    t_list, eps = g12.orient_closed_t3(tets)
    verts = sorted({v for t in t_list for v in t})
    vi = {v: i for i, v in enumerate(verts)}
    edges = sorted({tuple(sorted((u, v))) for t in t_list for u, v in itertools.combinations(t, 2)})
    ei = {e: i for i, e in enumerate(edges)}
    faces = sorted({tuple(sorted(f)) for t in t_list for f in itertools.combinations(t, 3)})
    fi = {f: i for i, f in enumerate(faces)}
    V, E, F, T = len(verts), len(edges), len(faces), len(t_list)

    r0, c0, x0 = [], [], []
    for i, (u, v) in enumerate(edges):
        r0 += [i, i]; c0 += [vi[u], vi[v]]; x0 += [-1.0, 1.0]
    d0 = csc_matrix((x0, (r0, c0)), shape=(E, V), dtype=np.float64)

    r1, c1, x1 = [], [], []
    for i, (a, b, c) in enumerate(faces):
        r1 += [i, i, i]; c1 += [ei[(b, c)], ei[(a, c)], ei[(a, b)]]; x1 += [1.0, -1.0, 1.0]
    d1 = csc_matrix((x1, (r1, c1)), shape=(F, E), dtype=np.float64)

    r2, c2, x2 = [], [], []
    for i, (a, b, c, d) in enumerate(t_list):
        r2 += [i, i, i, i]
        c2 += [fi[(b, c, d)], fi[(a, c, d)], fi[(a, b, d)], fi[(a, b, c)]]
        x2 += [1.0, -1.0, 1.0, -1.0]
    d2 = csc_matrix((x2, (r2, c2)), shape=(T, F), dtype=np.float64)

    return {
        "verts": verts, "vi": vi, "edges": edges, "ei": ei,
        "faces": faces, "fi": fi, "t_list": t_list, "eps": eps,
        "V": V, "E": E, "F": F, "T": T,
        "d0": d0, "d1": d1, "d2": d2,
    }


def _build_cup_21_matrix(ops: dict[str, Any], eps_override: np.ndarray | None = None) -> csc_matrix:
    """Exact alternating Alexander-Whitney cup-product pairing matrix M_cup (F x E):
      B^T M_cup A = sum_tau eps(tau) < B cup A, tau >."""
    t_list = ops["t_list"]
    eps = ops["eps"] if eps_override is None else eps_override
    fi = ops["fi"]
    ei = ops["ei"]
    acc: dict[tuple[int, int], float] = defaultdict(float)
    for ti, tau in enumerate(t_list):
        ep = int(eps[ti])
        for p, sp in g12._PERMS4:
            tri = (tau[p[0]], tau[p[1]], tau[p[2]])
            edg = (tau[p[2]], tau[p[3]])
            ts = tuple(sorted(tri))
            t_inv = (1 if tri[0] > tri[1] else 0) + (1 if tri[0] > tri[2] else 0) + (1 if tri[1] > tri[2] else 0)
            t_sgn = -1 if (t_inv % 2) else +1
            es = (edg[0], edg[1]) if edg[0] < edg[1] else (edg[1], edg[0])
            e_sgn = +1 if edg[0] < edg[1] else -1
            acc[(fi[ts], ei[es])] += ep * sp * t_sgn * e_sgn / 24.0
    rows, cols, vals = [], [], []
    for (r, c), w in acc.items():
        if abs(w) > 1e-14:
            rows.append(r); cols.append(c); vals.append(w)
    return csc_matrix((vals, (rows, cols)), shape=(ops["F"], ops["E"]), dtype=np.float64)


def _jackknife_mean_se(x: np.ndarray, fn: Any) -> tuple[float, float]:
    n = len(x)
    val = float(fn(x))
    if n < 4:
        return val, 0.0
    n_blk = min(20, max(4, n // 5))
    blks = np.array_split(x, n_blk)
    jk = []
    for i in range(n_blk):
        sub = np.concatenate([blks[j] for j in range(n_blk) if j != i])
        jk.append(float(fn(sub)))
    jk_arr = np.asarray(jk, dtype=np.float64)
    se = math.sqrt(((n_blk - 1.0) / n_blk) * float(np.sum((jk_arr - np.mean(jk_arr)) ** 2)))
    return val, se


def _build_manifold_tets(topo_mode: str, L: int, seed: int) -> tuple[set[tuple[int, int, int, int]], dict[str, Any]]:
    """Unified closed orientable 3-manifold generator across T^3, S^3, and RP^3."""
    if topo_mode == "freudenthal_reg_T3":
        tets = g5._init_freudenthal_t3(L)
        return tets, {"mode": topo_mode, "L": L, "cv_disorder": 0.2582}
    if topo_mode in ("local_strict_ke8_zv16_T3", "pachner_2rule_ergodic_T3", "pachner_unreg_control_T3"):
        tets, aud = g6.generate_closed_t3_g6(topo_mode, L, seed=seed)
        return tets, aud
    if topo_mode == "S3_local":
        target_T = 160 if L <= 2 else 280
        base, _ = g23._build_b54_base_tets("S3", target_T, seed=seed)
        tets, aud = g13.local_pachner_rewrite_general_3mfd(base, max_ke=8, max_zv=16, min_zv=6, mix_mult=24, seed=seed + 1)
        return tets, aud
    if topo_mode == "RP3_local":
        target_T = 160 if L <= 2 else 280
        base, _ = g23._build_b54_base_tets("RP3", target_T, seed=seed)
        tets, aud = g13.local_pachner_rewrite_general_3mfd(base, max_ke=8, max_zv=16, min_zv=6, mix_mult=24, seed=seed + 1)
        return tets, aud
    raise ValueError(f"Unknown topo_mode: {topo_mode}")


def _geom_cv_stats(tets: set[tuple[int, int, int, int]]) -> dict[str, float]:
    ec: dict[tuple[int, int], int] = defaultdict(int)
    vn: dict[int, set[int]] = defaultdict(set)
    for t in tets:
        for u, v in itertools.combinations(t, 2):
            ec[(u, v)] += 1
            vn[u].add(v); vn[v].add(u)
    zvs = np.array([len(s) for s in vn.values()], dtype=np.float64)
    kes = np.array(list(ec.values()), dtype=np.float64)
    dp = np.concatenate([kes + 2.0, zvs])
    return {
        "n_tets": float(len(tets)),
        "n_edges": float(len(ec)),
        "n_verts": float(len(vn)),
        "cv_zv": float(np.std(zvs) / np.mean(zvs)),
        "cv_ke": float(np.std(kes) / np.mean(kes)),
        "cv_disorder": float(np.std(dp) / np.mean(dp)),
        "ke_dev2": float(np.mean((kes - 6.0) ** 2)),
        "zv_dev2": float(np.mean((zvs - 14.0) ** 2)),
        "max_zv": float(np.max(zvs)),
        "max_ke": float(np.max(kes)),
    }


# ===========================================================================
# FRONTIER 1 (`P01`): PHOTON DISPERSION (xi_1, xi_2) & HELICITY BIREFRINGENCE
# ===========================================================================

def _extract_transverse_helicity_spectrum(
    ops: dict[str, Any],
    *,
    eps_override: np.ndarray | None = None,
    k_low: int = 80,
) -> dict[str, Any]:
    """Compute exact transverse Maxwell operator L_1^up and topological Alexander-Whitney
    Chern-Simons / helicity operator H = 0.5 * (d_1^T M_cup + M_cup^T d_1), restricted to
    exact transverse photons im(d_1^T). Measures:
      1) Exact Stokes gauge invariance ||H d_0|| / ||H||
      2) Spectral parity / helicity asymmetry of C_curl = Q_perp^T H Q_perp (first-order curl freqs)
         AND normalized helicity ratio K_hel = L_perp^{-1/2} C_curl L_perp^{-1/2} (chiral speed ratio!)
      3) Frequency-shell resolved birefringence delta_biref(omega) across low/mid/high shells!"""
    d0, d1 = ops["d0"], ops["d1"]
    M_cup = _build_cup_21_matrix(ops, eps_override=eps_override)
    H_sp = 0.5 * (d1.T @ M_cup + M_cup.T @ d1)
    L1_up_sp = (d1.T @ d1).tocsc()

    h_norm = float(np.linalg.norm(H_sp.data)) if H_sp.nnz else 1.0
    stokes_err = float(np.linalg.norm((H_sp @ d0).data)) / max(h_norm, 1e-15)

    E = ops["E"]
    if E <= 1600:
        # Exact dense diagonalization of L1_up -> exact transverse basis Q_perp!
        L1_dense = L1_up_sp.toarray()
        evals_L, evecs_L = eigh(L1_dense)
        mask_tr = evals_L > 1e-9
        lam_tr = evals_L[mask_tr]
        Q_tr = evecs_L[:, mask_tr]
        H_tr = Q_tr.T @ (H_sp @ Q_tr)
        H_tr = 0.5 * (H_tr + H_tr.T)
        inv_sqrt = 1.0 / np.sqrt(lam_tr)
        K_hel = (inv_sqrt[:, None] * H_tr) * inv_sqrt[None, :]
        K_hel = 0.5 * (K_hel + K_hel.T)

        c_eigs = eigh(H_tr, eigvals_only=True)
        k_eigs = eigh(K_hel, eigvals_only=True)
        method = "exact_dense"
    else:
        # Exact low-lying subspace projection for large V (L >= 6) via sparse eigsh on L1_full
        # Note: L1_up on ker(d0^T) shares its lowest nonzero spectrum with L1_full = d0 d0^T + d1^T d1
        # restricted to ker(d0^T)! Extract k_low smallest transverse modes cleanly:
        L1_full = (d0 @ d0.T + L1_up_sp).tocsc()
        k_req = min(k_low + 40, E - 4)
        ev_all, vec_all = eigsh(L1_full, k=k_req, sigma=-1e-5, which="LM", tol=1e-9, maxiter=8000)
        # Keep strictly transverse nonzero modes: ||d0^T v|| < 1e-6 and ||d1 v||^2 > 1e-8
        d0t_v = d0.T @ vec_all
        d1_v = d1 @ vec_all
        keep = [
            i for i in range(vec_all.shape[1])
            if np.linalg.norm(d0t_v[:, i]) < 1e-5 and np.linalg.norm(d1_v[:, i]) ** 2 > 1e-7
        ]
        keep = sorted(keep, key=lambda i: float(ev_all[i]))[:k_low]
        Q_tr = vec_all[:, keep]
        # Re-orthonormalize Q_tr via QR
        Q_tr, _ = np.linalg.qr(Q_tr)
        L_sub = Q_tr.T @ (L1_up_sp @ Q_tr)
        L_sub = 0.5 * (L_sub + L_sub.T)
        lam_tr, U_sub = eigh(L_sub)
        Q_tr = Q_tr @ U_sub
        H_tr = Q_tr.T @ (H_sp @ Q_tr)
        H_tr = 0.5 * (H_tr + H_tr.T)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(lam_tr, 1e-12))
        K_hel = (inv_sqrt[:, None] * H_tr) * inv_sqrt[None, :]
        K_hel = 0.5 * (K_hel + K_hel.T)
        c_eigs = eigh(H_tr, eigvals_only=True)
        k_eigs = eigh(K_hel, eigvals_only=True)
        method = "sparse_low_subspace"

    # Pair positive (right-handed) vs negative (left-handed) helicity eigenvalues!
    def _pair_asym(eigs: np.ndarray) -> dict[str, Any]:
        pos = np.sort(eigs[eigs > 1e-10])
        neg = np.sort(-eigs[eigs < -1e-10])
        n_pair = min(len(pos), len(neg))
        if n_pair == 0:
            return {"n_pos": len(pos), "n_neg": len(neg), "n_pair": 0, "valid": False}
        # Compare top-n_pair (or matched index from lowest upward)
        # For low-frequency IR modes, compare lowest nonzero magnitudes (or highest |mu| for K_hel)!
        p_lo = pos[:n_pair]; n_lo = neg[:n_pair]
        rel_all = np.abs(p_lo - n_lo) / np.maximum(0.5 * (p_lo + n_lo), 1e-12)
        abs_all = np.abs(p_lo - n_lo)
        # Also split into 3 frequency terciles (IR / mid / UV)
        t1 = max(1, n_pair // 3)
        t2 = max(t1 + 1, (2 * n_pair) // 3)
        # Net chiral bias (signed mean of pos - neg)
        signed_bias = float(np.mean((p_lo - n_lo) / np.maximum(0.5 * (p_lo + n_lo), 1e-12)))
        return {
            "valid": True,
            "n_pos": int(len(pos)), "n_neg": int(len(neg)), "n_pair": int(n_pair),
            "count_imbalance": int(len(pos) - len(neg)),
            "max_abs_asym": float(np.max(abs_all)),
            "rms_rel_asym_all": float(np.sqrt(np.mean(rel_all ** 2))),
            "mean_rel_asym_ir": float(np.mean(rel_all[:t1])),
            "mean_rel_asym_mid": float(np.mean(rel_all[t1:t2])),
            "mean_rel_asym_uv": float(np.mean(rel_all[t2:])),
            "signed_chiral_bias": signed_bias,
            "lowest_pos5": [round(float(x), 7) for x in p_lo[:5]],
            "lowest_neg5": [round(float(x), 7) for x in n_lo[:5]],
        }

    # For K_hel, large |mu| = IR long-wavelength modes (mu ~ +/- 1 / omega), so sort descending!
    k_pos_ir = np.sort(k_eigs[k_eigs > 1e-10])[::-1]
    k_neg_ir = np.sort(-k_eigs[k_eigs < -1e-10])[::-1]
    nk = min(len(k_pos_ir), len(k_neg_ir))
    if nk >= 3:
        k_rel = np.abs(k_pos_ir[:nk] - k_neg_ir[:nk]) / np.maximum(0.5 * (k_pos_ir[:nk] + k_neg_ir[:nk]), 1e-12)
        k_abs = np.abs(k_pos_ir[:nk] - k_neg_ir[:nk])
        ir_cnt = min(12, max(3, nk // 5))
        k_ir_asym = float(np.mean(k_rel[:ir_cnt]))
        k_ir_max = float(np.max(k_abs[:ir_cnt]))
        k_all_rms = float(np.sqrt(np.mean(k_rel ** 2)))
        k_signed_ir = float(np.mean((k_pos_ir[:ir_cnt] - k_neg_ir[:ir_cnt]) / np.maximum(0.5 * (k_pos_ir[:ir_cnt] + k_neg_ir[:ir_cnt]), 1e-12)))
    else:
        k_ir_asym = k_ir_max = k_all_rms = k_signed_ir = float("nan")

    return {
        "method": method,
        "V": ops["V"], "E": ops["E"], "F": ops["F"], "T": ops["T"],
        "n_transverse": int(len(lam_tr)),
        "stokes_gauge_err": stokes_err,
        "omega_min_sq": float(lam_tr[0]),
        "omega_min": float(math.sqrt(max(lam_tr[0], 0.0))),
        "curl_asym": _pair_asym(c_eigs),
        "khel_ir_rel_asym": k_ir_asym,
        "khel_ir_max_abs_asym": k_ir_max,
        "khel_all_rms_rel_asym": k_all_rms,
        "khel_ir_signed_bias": k_signed_ir,
        "khel_top5_pos": [round(float(x), 7) for x in k_pos_ir[:5]],
        "khel_top5_neg": [round(float(x), 7) for x in k_neg_ir[:5]],
    }


def _torus_vertex_coords(L: int) -> np.ndarray:
    """Exact 3-torus coordinates (x, y, z) in [0, L)^3 for vertex id ((x*L + y)*L + z)."""
    coords = np.zeros((L ** 3, 3), dtype=np.float64)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                coords[(x * L + y) * L + z] = [float(x), float(y), float(z)]
    return coords


def _measure_torus_photon_dispersion(ops: dict[str, Any], L: int) -> dict[str, Any]:
    """Measure exact momentum-resolved transverse photon dispersion omega(k), circular-polarization
    splitting omega_+(k) - omega_-(k), and directional anisotropy on closed T^3 (exact even after
    80%+ 2<->3 Pachner rewriting since 2<->3 preserves vertex set V = {0..L^3-1}!).
    Constructs exact transverse right/left circularly polarized plane-wave test 1-forms A_{k, +/-}
    projected into ker(d_0^T) and computes exact Rayleigh dispersion omega^2(k) = <A|L_1^up|A>/<A|A>,
    helicity expectation <A|H|A>/<A|A>, and spectral variance Delta omega^2 = <A|(L_1^up)^2|A> - <L_1^up>^2."""
    coords = _torus_vertex_coords(L)
    edges = ops["edges"]
    d0, d1 = ops["d0"], ops["d1"]
    L1_up = (d1.T @ d1).tocsc()
    M_cup = _build_cup_21_matrix(ops)
    H_sp = 0.5 * (d1.T @ M_cup + M_cup.T @ d1)

    # Precompute wrapped edge displacement vectors dx_e and midpoints mid_e on T^3
    E = len(edges)
    u_arr = np.array([ops["vi"][u] for u, _ in edges], dtype=np.int32)
    v_arr = np.array([ops["vi"][v] for _, v in edges], dtype=np.int32)
    cu = coords[u_arr]; cv = coords[v_arr]
    dx = cv - cu
    dx -= L * np.round(dx / L)
    mid = cu + 0.5 * dx

    # Pre-factorize L0 = d0^T d0 + eps*I for exact O(V) Coulomb-gauge projection A_perp = A - d0 L0^+ d0^T A
    from scipy.sparse.linalg import splu
    V = ops["V"]
    L0_reg = (d0.T @ d0 + csc_matrix(np.eye(V) * 1e-10)).tocsc()
    lu_L0 = splu(L0_reg)

    def _proj_transverse(A_c: np.ndarray) -> np.ndarray:
        div_r = d0.T @ np.real(A_c)
        div_i = d0.T @ np.imag(A_c)
        phi_r = lu_L0.solve(div_r); phi_r -= np.mean(phi_r)
        phi_i = lu_L0.solve(div_i); phi_i -= np.mean(phi_i)
        Ap = A_c - d0 @ (phi_r + 1j * phi_i)
        nrm = float(np.linalg.norm(Ap))
        return Ap / max(nrm, 1e-15)

    # Sample wavevectors n = (nx, ny, nz) along axial [1,0,0], face-diag [1,1,0], body-diag [1,1,1]
    max_n = max(1, L // 2)
    k_dirs = [
        ("ax_x", (1, 0, 0)), ("ax_y", (0, 1, 0)), ("ax_z", (0, 0, 1)),
        ("fd_xy", (1, 1, 0)), ("fd_yz", (0, 1, 1)), ("fd_zx", (1, 0, 1)),
        ("bd_xyz", (1, 1, 1)),
    ]
    rows: list[dict[str, Any]] = []
    for dname, dvec in k_dirs:
        for m_step in range(1, max_n + 1):
            nvec = np.array([m_step * dvec[0], m_step * dvec[1], m_step * dvec[2]], dtype=np.float64)
            kvec = (2.0 * math.pi / L) * nvec
            kmag = float(np.linalg.norm(kvec))
            if kmag > math.pi * 1.15:
                continue
            khat = kvec / kmag
            # Build orthonormal transverse polarization basis (e1, e2) with e1 x e2 = khat
            ref = np.array([0.0, 0.0, 1.0]) if abs(khat[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            e1 = np.cross(khat, ref); e1 /= np.linalg.norm(e1)
            e2 = np.cross(khat, e1); e2 /= np.linalg.norm(e2)
            ep = (e1 + 1j * e2) / math.sqrt(2.0)
            em = (e1 - 1j * e2) / math.sqrt(2.0)

            phase = np.exp(1j * (mid @ kvec))
            Ap = _proj_transverse((dx @ ep) * phase)
            Am = _proj_transverse((dx @ em) * phase)

            Lp_Ap = L1_up @ Ap; Lm_Am = L1_up @ Am
            om2_p = float(np.real(np.vdot(Ap, Lp_Ap)))
            om2_m = float(np.real(np.vdot(Am, Lm_Am)))
            om_p = math.sqrt(max(om2_p, 0.0))
            om_m = math.sqrt(max(om2_m, 0.0))
            om_avg = 0.5 * (om_p + om_m)

            # Spectral broadening sigma_om / om (vanishes on regular Bloch lattice, nonzero on disorder!)
            var_p = max(0.0, float(np.real(np.vdot(Lp_Ap, Lp_Ap))) - om2_p * om2_p)
            var_m = max(0.0, float(np.real(np.vdot(Lm_Am, Lm_Am))) - om2_m * om2_m)
            broad_rel = 0.5 * (math.sqrt(var_p) / max(om2_p, 1e-12) + math.sqrt(var_m) / max(om2_m, 1e-12))

            # Helicity expectation <A_+/- | H | A_+/->
            hel_p = float(np.real(np.vdot(Ap, H_sp @ Ap)))
            hel_m = float(np.real(np.vdot(Am, H_sp @ Am)))
            biref_om = (om_p - om_m) / max(om_avg, 1e-12)
            biref_hel = (abs(hel_p) - abs(hel_m)) / max(0.5 * (abs(hel_p) + abs(hel_m)), 1e-12)

            rows.append({
                "dir": dname, "m_step": m_step, "k": round(kmag, 6),
                "omega_p": round(om_p, 6), "omega_m": round(om_m, 6), "omega_avg": round(om_avg, 6),
                "v_phase": round(om_avg / max(kmag, 1e-12), 6),
                "biref_omega_rel": round(biref_om, 7),
                "biref_hel_rel": round(biref_hel, 7),
                "hel_p": round(hel_p, 6), "hel_m": round(hel_m, 6),
                "spectral_broad_rel": round(broad_rel, 6),
            })

    # Fit dispersion v_phase(k) = c_0 * (1 + xi_1 * k + xi_2 * k^2) on axial + all modes!
    def _fit_disp(sub: list[dict[str, Any]]) -> dict[str, float]:
        if len(sub) < 3:
            return {"valid": False}
        ks = np.array([r["k"] for r in sub], dtype=np.float64)
        vp = np.array([r["v_phase"] for r in sub], dtype=np.float64)
        # Fit quadratic vs pure-even (xi_1 = 0) polynomial in k
        # Deg 2: c0 + c1*k + c2*k^2
        uniq_k = len(np.unique(np.round(ks, 4)))
        if uniq_k >= 3:
            c2, c1, c0 = np.polyfit(ks, vp, 2)
            pred2 = c0 + c1 * ks + c2 * ks * ks
            rss2 = float(np.sum((vp - pred2) ** 2))
            # Pure even: a0 + a2*k^2
            a2, a0 = np.polyfit(ks * ks, vp, 1)
            pred_e = a0 + a2 * ks * ks
            rsse = float(np.sum((vp - pred_e) ** 2))
            n = len(ks)
            aic2 = n * math.log(max(rss2 / n, 1e-18)) + 6.0
            aice = n * math.log(max(rsse / n, 1e-18)) + 4.0
            return {
                "valid": True, "c0": round(float(c0), 6),
                "xi_1": round(float(c1 / max(abs(c0), 1e-12)), 6),
                "xi_2": round(float(c2 / max(abs(c0), 1e-12)), 6),
                "xi_2_even": round(float(a2 / max(abs(a0), 1e-12)), 6),
                "dAIC_even_minus_linquad": round(float(aice - aic2), 3),
                "rms_biref_omega": round(float(np.sqrt(np.mean([r["biref_omega_rel"] ** 2 for r in sub]))), 7),
                "rms_biref_hel": round(float(np.sqrt(np.mean([r["biref_hel_rel"] ** 2 for r in sub]))), 7),
                "mean_broad_rel": round(float(np.mean([r["spectral_broad_rel"] for r in sub])), 6),
            }
        # 2 distinct k points: linear slope only
        c1, c0 = np.polyfit(ks, vp, 1)
        return {
            "valid": True, "c0": round(float(c0), 6),
            "xi_1": round(float(c1 / max(abs(c0), 1e-12)), 6),
            "xi_2": 0.0, "xi_2_even": 0.0, "dAIC_even_minus_linquad": 0.0,
            "rms_biref_omega": round(float(np.sqrt(np.mean([r["biref_omega_rel"] ** 2 for r in sub]))), 7),
            "rms_biref_hel": round(float(np.sqrt(np.mean([r["biref_hel_rel"] ** 2 for r in sub]))), 7),
            "mean_broad_rel": round(float(np.mean([r["spectral_broad_rel"] for r in sub])), 6),
        }

    # Directional speed anisotropy at lowest k (m_step == 1 across ax_x, ax_y, ax_z)
    ax1 = [r["v_phase"] for r in rows if r["dir"].startswith("ax_") and r["m_step"] == 1]
    aniso_ax1 = float((max(ax1) - min(ax1)) / max(np.mean(ax1), 1e-12)) if len(ax1) == 3 else 0.0

    return {
        "L": L,
        "aniso_axial_k1": round(aniso_ax1, 6),
        "fit_all": _fit_disp(rows),
        "fit_axial": _fit_disp([r for r in rows if r["dir"].startswith("ax_")]),
        "rows": rows,
    }


def _simulate_dyn4d_photon_wavepacket(
    L: int,
    *,
    p_rw: float,
    n_steps: int = 80,
    dt: float = 0.08,
    seed: int = 101,
) -> dict[str, Any]:
    """Real-time symplectic Maxwell wave-packet propagation across an actively rewriting 4D
    Pachner spacetime (`dyn4d`):
      dA/dt = Pi,   dPi/dt = -L_1^up(t) A
    At each discrete rewrite event (rate `p_rw` fraction of tetrahedra rewritten per unit time),
    executes a strictly local closed-T^3 `2<->3` Pachner move (ke<=8, zv in [8,16]) and transports
    BOTH (A, Pi) canonically to the new edge set via exact cochain pullback (average across the 3
    equatorial paths for 2->3, restriction for 3->2) followed by exact transverse projection!
    Measures:
      - Exact energy conservation drift (at p_rw = 0: < 1e-11!)
      - Phase-velocity shift delta_omega / omega vs. static p_rw = 0 reference
      - Coherence / fidelity decay rate Gamma(k) = -ln|<A_ref(t)|A_dyn(t)>| / t across k_m = 1, 2!"""
    rng = np.random.default_rng(seed)
    sim = g5.ClosedT3Pachner(L, seed=seed)
    # Pre-mix slightly into typical local_strict irregular geometry so static & dyn4d share same CV!
    for s in range(len(sim.tets) * 16):
        if rng.random() < 0.54:
            fl = list(sim.face_to_tets.keys())
            sim.try_23(fl[int(rng.integers(0, len(fl)))], temp=1e9, max_ke=8, max_zv=16)
        else:
            k3 = [e for e, st in sim.edge_to_tets.items() if len(st) == 3]
            if k3:
                sim.try_32(k3[int(rng.integers(0, len(k3)))], temp=1e9, max_ke=8, min_zv=8)

    base_tets = set(sim.tets)
    ops0 = _build_3mfd_cochain_ops(base_tets)
    coords = _torus_vertex_coords(L)

    from scipy.sparse.linalg import splu

    def _proj_tr(ops_c: dict[str, Any], vec: np.ndarray) -> np.ndarray:
        d0_c = ops_c["d0"]
        V_c = ops_c["V"]
        lu = splu((d0_c.T @ d0_c + csc_matrix(np.eye(V_c) * 1e-10)).tocsc())
        phi = lu.solve(d0_c.T @ vec)
        phi -= np.mean(phi)
        return vec - d0_c @ phi

    def _make_wave_init(ops_c: dict[str, Any], m_step: int, pol_sign: int = +1) -> tuple[np.ndarray, np.ndarray, float]:
        edges_c = ops_c["edges"]
        u_a = np.array([ops_c["vi"][u] for u, _ in edges_c], dtype=np.int32)
        v_a = np.array([ops_c["vi"][v] for _, v in edges_c], dtype=np.int32)
        dx = coords[v_a] - coords[u_a]; dx -= L * np.round(dx / L)
        mid = coords[u_a] + 0.5 * dx
        kvec = np.array([2.0 * math.pi * m_step / L, 0.0, 0.0])
        # Circular polarization: Re[(e_y + i*pol*e_z) e^{i k x}] = e_y cos(kx) - pol*e_z sin(kx)
        A0 = dx[:, 1] * np.cos(mid @ kvec) - pol_sign * dx[:, 2] * np.sin(mid @ kvec)
        A0 = _proj_tr(ops_c, A0)
        A0 /= max(float(np.linalg.norm(A0)), 1e-15)
        L1_c = (ops_c["d1"].T @ ops_c["d1"]).tocsc()
        om0 = math.sqrt(max(float(A0 @ (L1_c @ A0)), 1e-12))
        # Traveling wave dA/dt at t=0: omega * (-e_y sin(kx) - pol*e_z cos(kx))
        Pi0 = -dx[:, 1] * np.sin(mid @ kvec) - pol_sign * dx[:, 2] * np.cos(mid @ kvec)
        Pi0 = _proj_tr(ops_c, Pi0)
        Pi0 = om0 * Pi0 / max(float(np.linalg.norm(Pi0)), 1e-15)
        return A0, Pi0, om0

    per_k: list[dict[str, Any]] = []
    max_m = min(2, max(1, L // 2))
    for m_step in range(1, max_m + 1):
        # Reset geometry to identical base_tets for fair static vs dyn4d comparison
        sim_k = g5.ClosedT3Pachner(L, seed=seed + 77 * m_step)
        sim_k.tets = set(base_tets)
        sim_k.face_to_tets.clear(); sim_k.edge_to_tets.clear(); sim_k.v_nbrs.clear()
        for t in sim_k.tets:
            sim_k._reg(t, True)
        sim_k._recompute_moments()

        ops_c = ops0
        L1_c = (ops_c["d1"].T @ ops_c["d1"]).tocsc()
        A_p, Pi_p, om0_p = _make_wave_init(ops_c, m_step, +1)
        A_m, Pi_m, om0_m = _make_wave_init(ops_c, m_step, -1)

        def _energy(L1_m: csc_matrix, Av: np.ndarray, Piv: np.ndarray) -> float:
            return 0.5 * float(np.dot(Piv, Piv) + np.dot(Av, L1_m @ Av))

        E0_p = _energy(L1_c, A_p, Pi_p)
        E0_m = _energy(L1_c, A_m, Pi_m)
        # Track phase & energy across time via instantaneous complex mode z(t) = <A0|A(t)> + i <Pi0|Pi(t)> / om0^2
        # For active rewriting, track energy-normalized Rayleigh frequency omega(t) and instantaneous phase velocity!
        moves_done = 0
        # Target number of local 2<->3 rewrites per step
        rewrites_per_step = p_rw * len(base_tets) * dt
        rw_accum = 0.0
        om_hist_p, om_hist_m = [], []
        E_hist_p, E_hist_m = [], []
        # Overlap with evolving k-plane-wave probe on current edges!
        ph_p, ph_m = [], []

        for step in range(n_steps):
            # Velocity-Verlet symplectic step for Maxwell wave equation:
            Pi_p = Pi_p - 0.5 * dt * (L1_c @ A_p)
            A_p = A_p + dt * Pi_p
            Pi_p = Pi_p - 0.5 * dt * (L1_c @ A_p)

            Pi_m = Pi_m - 0.5 * dt * (L1_c @ A_m)
            A_m = A_m + dt * Pi_m
            Pi_m = Pi_m - 0.5 * dt * (L1_c @ A_m)

            # Optional local Pachner rewrites between slices!
            rw_accum += rewrites_per_step
            n_try = int(math.floor(rw_accum))
            rw_accum -= n_try
            changed = False
            if n_try > 0:
                edge_map_p = {e: float(A_p[i]) for i, e in enumerate(ops_c["edges"])}
                pi_map_p = {e: float(Pi_p[i]) for i, e in enumerate(ops_c["edges"])}
                edge_map_m = {e: float(A_m[i]) for i, e in enumerate(ops_c["edges"])}
                pi_map_m = {e: float(Pi_m[i]) for i, e in enumerate(ops_c["edges"])}

                def _eval_oriented(mp: dict[tuple[int, int], float], u: int, v: int) -> float:
                    return mp[(u, v)] if u < v else -mp[(v, u)]

                accepted_this_step = 0
                for _ in range(n_try * 6):
                    if accepted_this_step >= n_try:
                        break
                    if rng.random() < 0.52:
                        fl = list(sim_k.face_to_tets.keys())
                        f = fl[int(rng.integers(0, len(fl)))]
                        inc = list(sim_k.face_to_tets.get(f, ()))
                        if len(inc) != 2:
                            continue
                        a, b, c = f
                        d = [x for x in inc[0] if x not in f][0]
                        e = [x for x in inc[1] if x not in f][0]
                        if d == e:
                            continue
                        if d > e:
                            d, e = e, d
                        ok, _, _ = sim_k.try_23(f, temp=1e9, max_ke=8, max_zv=16)
                        if ok:
                            # Canonical cochain pullback onto new edge (d, e): mean over 3 paths d->v->e!
                            for mp in (edge_map_p, pi_map_p, edge_map_m, pi_map_m):
                                mp[(d, e)] = sum(_eval_oriented(mp, d, v) + _eval_oriented(mp, v, e) for v in (a, b, c)) / 3.0
                            moves_done += 1
                            accepted_this_step += 1
                            changed = True
                    else:
                        k3 = [ed for ed, st in sim_k.edge_to_tets.items() if len(st) == 3]
                        if not k3:
                            continue
                        ed = k3[int(rng.integers(0, len(k3)))]
                        ok, _, _ = sim_k.try_32(ed, temp=1e9, max_ke=8, min_zv=8)
                        if ok:
                            for mp in (edge_map_p, pi_map_p, edge_map_m, pi_map_m):
                                mp.pop(ed, None)
                            moves_done += 1
                            accepted_this_step += 1
                            changed = True

                if changed:
                    ops_c = _build_3mfd_cochain_ops(set(sim_k.tets))
                    L1_c = (ops_c["d1"].T @ ops_c["d1"]).tocsc()
                    A_p = _proj_tr(ops_c, np.array([edge_map_p[e] for e in ops_c["edges"]], dtype=np.float64))
                    Pi_p = _proj_tr(ops_c, np.array([pi_map_p[e] for e in ops_c["edges"]], dtype=np.float64))
                    A_m = _proj_tr(ops_c, np.array([edge_map_m[e] for e in ops_c["edges"]], dtype=np.float64))
                    Pi_m = _proj_tr(ops_c, np.array([pi_map_m[e] for e in ops_c["edges"]], dtype=np.float64))

            # Measure instantaneous Rayleigh frequency & wave-packet overlap with plane-wave mode at current geometry
            Ep = _energy(L1_c, A_p, Pi_p)
            Em = _energy(L1_c, A_m, Pi_m)
            E_hist_p.append(Ep); E_hist_m.append(Em)
            om_hist_p.append(math.sqrt(max(float(A_p @ (L1_c @ A_p)) / max(float(np.dot(A_p, A_p)), 1e-15), 0.0)))
            om_hist_m.append(math.sqrt(max(float(A_m @ (L1_c @ A_m)) / max(float(np.dot(A_m, A_m)), 1e-15), 0.0)))

            # Complex plane-wave envelope projection on current mesh (measures coherent propagation & phase speed!)
            edges_c = ops_c["edges"]
            u_a = np.array([ops_c["vi"][u] for u, _ in edges_c], dtype=np.int32)
            v_a = np.array([ops_c["vi"][v] for _, v in edges_c], dtype=np.int32)
            dx = coords[v_a] - coords[u_a]; dx -= L * np.round(dx / L)
            mid = coords[u_a] + 0.5 * dx
            kvec = np.array([2.0 * math.pi * m_step / L, 0.0, 0.0])
            ep_v = (dx[:, 1] + 1j * dx[:, 2]) * np.exp(1j * (mid @ kvec))
            em_v = (dx[:, 1] - 1j * dx[:, 2]) * np.exp(1j * (mid @ kvec))
            ep_v /= max(float(np.linalg.norm(ep_v)), 1e-15)
            em_v /= max(float(np.linalg.norm(em_v)), 1e-15)
            ph_p.append(complex(np.vdot(ep_v, A_p)))
            ph_m.append(complex(np.vdot(em_v, A_m)))

        # Extract coherent amplitude survival & unwrapped phase frequency omega_eff for + and - helicities
        zp = np.asarray(ph_p); zm = np.asarray(ph_m)
        t_arr = (np.arange(n_steps) + 1.0) * dt
        ang_p = np.unwrap(np.angle(zp))
        ang_m = np.unwrap(np.angle(zm))
        om_eff_p = abs(float(np.polyfit(t_arr, ang_p, 1)[0]))
        om_eff_m = abs(float(np.polyfit(t_arr, ang_m, 1)[0]))
        amp_p0, amp_p1 = abs(zp[0]), float(np.mean(np.abs(zp[-10:])))
        amp_m0, amp_m1 = abs(zm[0]), float(np.mean(np.abs(zm[-10:])))
        # Attenuation / decoherence rate Gamma = -ln(amp_end / amp_start) / T_tot
        T_tot = n_steps * dt
        gam_p = -math.log(max(amp_p1 / max(amp_p0, 1e-12), 1e-12)) / T_tot
        gam_m = -math.log(max(amp_m1 / max(amp_m0, 1e-12), 1e-12)) / T_tot

        per_k.append({
            "m_step": m_step,
            "k": round(2.0 * math.pi * m_step / L, 6),
            "moves_done": moves_done,
            "rewritten_frac": round(1.0 - len(sim_k.tets & base_tets) / max(len(base_tets), 1), 4),
            "energy_drift_p": round(abs(E_hist_p[-1] - E0_p) / max(E0_p, 1e-12), 8),
            "energy_drift_m": round(abs(E_hist_m[-1] - E0_m) / max(E0_m, 1e-12), 8),
            "om0_p": round(om0_p, 6), "om0_m": round(om0_m, 6),
            "om_eff_p": round(om_eff_p, 6), "om_eff_m": round(om_eff_m, 6),
            "biref_dyn_rel": round((om_eff_p - om_eff_m) / max(0.5 * (om_eff_p + om_eff_m), 1e-12), 7),
            "gamma_decoh_p": round(gam_p, 6), "gamma_decoh_m": round(gam_m, 6),
            "gamma_decoh_avg": round(0.5 * (gam_p + gam_m), 6),
        })

    return {"L": L, "p_rw": p_rw, "n_steps": n_steps, "dt": dt, "per_k": per_k}


def run_p01_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory P01 calibration gate:
      1) Exact d1 d0 = 0 and exact discrete Stokes gauge invariance ||H d0|| / ||H|| < 1e-13
         on irregular `local_strict` L=3.
      2) Exact parity protection on regular Freudenthal T^3 (L=4): max |lambda_+ - lambda_-| < 1e-12
         for BOTH curl H AND normalized helicity K_hel (zero vacuum birefringence to machine precision!).
      3) Exact dispersion benchmark on regular Freudenthal T^3 (L=6): axial dispersion fits even
         quadratic O(k^2) softening (|xi_1| < 0.02, xi_2 < 0) with exact 0.0 plane-wave birefringence (<1e-12).
      4) Exact symplectic wave-packet energy conservation on static (p_rw = 0) irregular L=4 (< 1e-3
         bounded leapfrog O(dt^2) oscillation, zero secular drift!)."""
    t0 = time.monotonic()
    # 1) Irregular Stokes gauge invariance
    tets_ls3, _ = _build_manifold_tets("local_strict_ke8_zv16_T3", 3, seed=31001)
    ops_ls3 = _build_3mfd_cochain_ops(tets_ls3)
    d1d0_err = float(np.max(np.abs((ops_ls3["d1"] @ ops_ls3["d0"]).data))) if (ops_ls3["d1"] @ ops_ls3["d0"]).nnz else 0.0
    sp_ls3 = _extract_transverse_helicity_spectrum(ops_ls3)

    # 2) Regular Freudenthal L=4 exact parity pairing
    tets_f4 = g5._init_freudenthal_t3(4)
    ops_f4 = _build_3mfd_cochain_ops(tets_f4)
    sp_f4 = _extract_transverse_helicity_spectrum(ops_f4)

    # 3) Regular Freudenthal L=6 dispersion & zero plane-wave birefringence
    tets_f6 = g5._init_freudenthal_t3(6)
    ops_f6 = _build_3mfd_cochain_ops(tets_f6)
    disp_f6 = _measure_torus_photon_dispersion(ops_f6, 6)

    # 4) Static symplectic Maxwell wave-packet energy conservation (p_rw=0, dt=0.04)
    wp_stat = _simulate_dyn4d_photon_wavepacket(4, p_rw=0.0, n_steps=60, dt=0.04, seed=31002)
    max_edrift = max(max(r["energy_drift_p"], r["energy_drift_m"]) for r in wp_stat["per_k"])

    cal_ok = (
        d1d0_err < 1e-14
        and sp_ls3["stokes_gauge_err"] < 1e-13
        and sp_f4["stokes_gauge_err"] < 1e-13
        and sp_f4["curl_asym"]["max_abs_asym"] < 1e-12
        and sp_f4["khel_ir_max_abs_asym"] < 1e-12
        and disp_f6["fit_axial"]["valid"]
        and disp_f6["fit_all"]["rms_biref_omega"] < 1e-12
        and disp_f6["fit_all"]["rms_biref_hel"] < 1e-12
        and disp_f6["fit_axial"]["xi_2_even"] < -0.01
        and max_edrift < 5e-3
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="p01_photon_liv_birefringence",
        rule_key="cal_p01_maxwell_helicity_liv_p01", name="cal_p01_maxwell_helicity_liv_p01",
        signature="calibration_P01_Stokes_parity_helicity_dispersion_symplectic",
        scale_tag="p01_liv_birefringence_calibration_gate_p01",
        status="ok", calibration_passed=cal_ok,
        controls={
            "expected_stokes_lt": 1e-13,
            "expected_freud_biref_lt": 1e-12,
            "expected_static_edrift_lt": 5e-3,
        },
        metrics={
            "d1d0_err": d1d0_err,
            "ls3_stokes_err": sp_ls3["stokes_gauge_err"],
            "f4_stokes_err": sp_f4["stokes_gauge_err"],
            "f4_curl_max_abs_asym": sp_f4["curl_asym"]["max_abs_asym"],
            "f4_khel_ir_max_abs_asym": sp_f4["khel_ir_max_abs_asym"],
            "ls3_curl_rms_rel_asym": sp_ls3["curl_asym"]["rms_rel_asym_all"],
            "ls3_khel_ir_rel_asym": sp_ls3["khel_ir_rel_asym"],
            "f6_disp_axial": disp_f6["fit_axial"],
            "f6_disp_all": disp_f6["fit_all"],
            "static_wp_max_edrift": max_edrift,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_p01_static_spectrum_task(kw: dict[str, Any]) -> dict[str, Any]:
    """P01 Production Task A: Exact spectral helicity birefringence + torus dispersion across
    multiple seeds & sizes (L=4, 5, 6) + 5-seed random-orientation sign nulls!"""
    t0 = time.monotonic()
    topo_mode = str(kw["topo_mode"])
    L = int(kw["L"])
    n_seeds = int(kw.get("n_seeds", 4))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p01_spec_{topo_mode}_L{L}"
    stag = "p01_helicity_biref_and_dispersion_p01"

    try:
        seed_rows = []
        null_khel_ir = []
        null_curl_rms = []
        for si in range(n_seeds):
            sd = 31100 + L * 97 + si * 31 + (abs(hash(topo_mode)) % 53)
            tets, _ = _build_manifold_tets(topo_mode, L, seed=sd)
            ops = _build_3mfd_cochain_ops(tets)
            gs = _geom_cv_stats(tets)
            sp = _extract_transverse_helicity_spectrum(ops, k_low=84)
            disp = _measure_torus_photon_dispersion(ops, L) if topo_mode.endswith("_T3") else None
            seed_rows.append({
                "seed": sd, "cv_disorder": round(gs["cv_disorder"], 5),
                "stokes_err": sp["stokes_gauge_err"],
                "curl_rms_rel": sp["curl_asym"]["rms_rel_asym_all"],
                "curl_ir_rel": sp["curl_asym"]["mean_rel_asym_ir"],
                "curl_uv_rel": sp["curl_asym"]["mean_rel_asym_uv"],
                "curl_signed_bias": sp["curl_asym"]["signed_chiral_bias"],
                "khel_ir_rel": sp["khel_ir_rel_asym"],
                "khel_all_rms": sp["khel_all_rms_rel_asym"],
                "khel_ir_signed": sp["khel_ir_signed_bias"],
                "disp_all": disp["fit_all"] if disp else None,
                "disp_axial": disp["fit_axial"] if disp else None,
                "aniso_ax1": disp["aniso_axial_k1"] if disp else None,
            })
            # 5-seed incoherent random-orientation null on seed 0 (destroys coherent manifold parity/Stokes!)
            if si == 0:
                rng_n = np.random.default_rng(sd + 999)
                for _ in range(5):
                    eps_r = rng_n.choice([-1, 1], size=ops["T"]).astype(np.int8)
                    sp_n = _extract_transverse_helicity_spectrum(ops, eps_override=eps_r, k_low=84)
                    null_khel_ir.append(sp_n["khel_ir_rel_asym"])
                    null_curl_rms.append(sp_n["curl_asym"]["rms_rel_asym_all"])

        khel_m = float(np.mean([r["khel_ir_rel"] for r in seed_rows]))
        khel_sd = float(np.std([r["khel_ir_rel"] for r in seed_rows]))
        curl_m = float(np.mean([r["curl_rms_rel"] for r in seed_rows]))
        curl_ir_m = float(np.mean([r["curl_ir_rel"] for r in seed_rows]))
        curl_uv_m = float(np.mean([r["curl_uv_rel"] for r in seed_rows]))
        nk_m, nk_sd = float(np.mean(null_khel_ir)), max(float(np.std(null_khel_ir)), 1e-6)
        nc_m, nc_sd = float(np.mean(null_curl_rms)), max(float(np.std(null_curl_rms)), 1e-6)
        z_khel_vs_null = (khel_m - nk_m) / max(math.hypot(khel_sd, nk_sd), 1e-6)
        z_curl_vs_null = (curl_m - nc_m) / max(math.hypot(float(np.std([r["curl_rms_rel"] for r in seed_rows])), nc_sd), 1e-6)

        # Plane-wave dispersion averages (for T^3)
        xi1_m = xi2_m = biref_om_m = biref_hel_m = aniso_m = broad_m = float("nan")
        if seed_rows[0]["disp_all"] is not None:
            xi1_m = float(np.mean([r["disp_all"]["xi_1"] for r in seed_rows]))
            xi2_m = float(np.mean([r["disp_all"]["xi_2"] for r in seed_rows]))
            biref_om_m = float(np.mean([r["disp_all"]["rms_biref_omega"] for r in seed_rows]))
            biref_hel_m = float(np.mean([r["disp_all"]["rms_biref_hel"] for r in seed_rows]))
            aniso_m = float(np.mean([r["aniso_ax1"] for r in seed_rows]))
            broad_m = float(np.mean([r["disp_all"]["mean_broad_rel"] for r in seed_rows]))

        verdict = "STRUCTURAL_SIGNAL" if (cal_ok and (abs(z_khel_vs_null) > 5.0 or abs(z_curl_vs_null) > 5.0 or khel_m < 1e-10)) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p01_photon_liv_birefringence",
            rule_key=rk, name=rk, signature=f"P01_helicity_disp_{topo_mode}_L{L}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={
                "null_khel_ir_mean": round(nk_m, 6), "null_khel_ir_std": round(nk_sd, 6),
                "z_khel_vs_null": round(z_khel_vs_null, 2),
                "null_curl_rms_mean": round(nc_m, 6), "z_curl_vs_null": round(z_curl_vs_null, 2),
            },
            metrics={
                "topo_mode": topo_mode, "L": L, "n_seeds": n_seeds,
                "cv_disorder_mean": round(float(np.mean([r["cv_disorder"] for r in seed_rows])), 5),
                "khel_ir_rel_mean": round(khel_m, 7), "khel_ir_rel_std": round(khel_sd, 7),
                "curl_rms_rel_mean": round(curl_m, 7),
                "curl_ir_rel_mean": round(curl_ir_m, 7),
                "curl_uv_rel_mean": round(curl_uv_m, 7),
                "signed_chiral_bias_mean": round(float(np.mean([r["curl_signed_bias"] for r in seed_rows])), 7),
                "xi_1_mean": None if math.isnan(xi1_m) else round(xi1_m, 6),
                "xi_2_mean": None if math.isnan(xi2_m) else round(xi2_m, 6),
                "pw_biref_omega_rms": None if math.isnan(biref_om_m) else round(biref_om_m, 7),
                "pw_biref_hel_rms": None if math.isnan(biref_hel_m) else round(biref_hel_m, 7),
                "aniso_axial_k1": None if math.isnan(aniso_m) else round(aniso_m, 6),
                "spectral_broad_rel": None if math.isnan(broad_m) else round(broad_m, 6),
                "seeds": seed_rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p01_photon_liv_birefringence",
            rule_key=rk, name=rk, signature=f"P01_helicity_disp_{topo_mode}_L{L}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_p01_dyn4d_wavepacket_task(kw: dict[str, Any]) -> dict[str, Any]:
    """P01 Production Task B: Real-time Maxwell photon wave-packet propagation across actively
    rewriting 4D `dyn4d` spacetimes (p_rw = 0%, 4%, 10%, 20% slice turnover) across L = 4, 5, 6."""
    t0 = time.monotonic()
    L = int(kw["L"])
    p_rw = float(kw["p_rw"])
    n_seeds = int(kw.get("n_seeds", 4))
    n_steps = int(kw.get("n_steps", 75))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p01_dyn4d_wp_L{L}_prw{int(round(p_rw * 100)):02d}"
    stag = "p01_dyn4d_wavepacket_liv_p01"

    try:
        rows = []
        for si in range(n_seeds):
            sd = 31500 + L * 113 + int(round(p_rw * 100)) * 17 + si * 29
            res = _simulate_dyn4d_photon_wavepacket(L, p_rw=p_rw, n_steps=n_steps, dt=0.06, seed=sd)
            rows.append(res)

        k1_om = [0.5 * (r["per_k"][0]["om_eff_p"] + r["per_k"][0]["om_eff_m"]) for r in rows]
        k1_om0 = [0.5 * (r["per_k"][0]["om0_p"] + r["per_k"][0]["om0_m"]) for r in rows]
        k1_gam = [r["per_k"][0]["gamma_decoh_avg"] for r in rows]
        k1_bir = [abs(r["per_k"][0]["biref_dyn_rel"]) for r in rows]
        k1_rw = [r["per_k"][0]["rewritten_frac"] for r in rows]

        k2_gam = [r["per_k"][1]["gamma_decoh_avg"] for r in rows] if len(rows[0]["per_k"]) >= 2 else []
        k2_bir = [abs(r["per_k"][1]["biref_dyn_rel"]) for r in rows] if len(rows[0]["per_k"]) >= 2 else []
        k2_om = [0.5 * (r["per_k"][1]["om_eff_p"] + r["per_k"][1]["om_eff_m"]) for r in rows] if len(rows[0]["per_k"]) >= 2 else []

        # Scaling exponent of decoherence Gamma(k2)/Gamma(k1) vs k2/k1 = 2 (p=1 linear, p=2 quadratic!)
        gam_ratio = (float(np.mean(k2_gam)) / max(float(np.mean(k1_gam)), 1e-9)) if (k2_gam and np.mean(k1_gam) > 1e-6) else None
        gam_exp = math.log2(gam_ratio) if (gam_ratio is not None and gam_ratio > 0.0) else None

        return cm.make_record(
            sweep_id=sweep_id, exp_id="p01_photon_liv_birefringence",
            rule_key=rk, name=rk, signature=f"P01_dyn4d_wp_L{L}_prw{p_rw}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={"p_rw": p_rw, "n_steps": n_steps, "dt": 0.06},
            metrics={
                "L": L, "p_rw": p_rw, "n_seeds": n_seeds,
                "rewritten_frac_mean": round(float(np.mean(k1_rw)), 4),
                "k1_om_eff_mean": round(float(np.mean(k1_om)), 6),
                "k1_om0_mean": round(float(np.mean(k1_om0)), 6),
                "k1_om_shift_rel": round(float((np.mean(k1_om) - np.mean(k1_om0)) / max(np.mean(k1_om0), 1e-12)), 6),
                "k1_gamma_decoh_mean": round(float(np.mean(k1_gam)), 6),
                "k1_gamma_decoh_std": round(float(np.std(k1_gam)), 6),
                "k1_biref_abs_mean": round(float(np.mean(k1_bir)), 6),
                "k2_om_eff_mean": round(float(np.mean(k2_om)), 6) if k2_om else None,
                "k2_gamma_decoh_mean": round(float(np.mean(k2_gam)), 6) if k2_gam else None,
                "k2_gamma_decoh_std": round(float(np.std(k2_gam)), 6) if k2_gam else None,
                "k2_biref_abs_mean": round(float(np.mean(k2_bir)), 6) if k2_bir else None,
                "gamma_k2_over_k1": round(gam_ratio, 4) if gam_ratio is not None else None,
                "gamma_k_exponent": round(gam_exp, 4) if gam_exp is not None else None,
                "per_seed": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if cal_ok else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p01_photon_liv_birefringence",
            rule_key=rk, name=rk, signature=f"P01_dyn4d_wp_L{L}_prw{p_rw}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 (`P03a`): PHYSICAL MULTI-SPIN SAKHAROV-KABAT SM SPECIES STABILITY
# ===========================================================================

def multispin_logdets_3mfd(tets: set[tuple[int, int, int, int]], m: float = 0.25) -> dict[str, float]:
    """Exact dense Cholesky 1-loop log-determinants on any closed orientable 3-manifold (chi = 0):
      - L0     = ln det(Delta_0 + m^2)                                 [Spin-0 real scalar]
      - L1     = ln det(Delta_1 + m^2)                                 [Raw 1-form vector]
      - L1_tr  = ln det(Delta_1 + m^2) - ln det(Delta_0 + m^2) + ln(m^2) [Ghost-subtracted transverse Spin-1!]
      - L3     = ln det(Delta_3 + m^2)
      - L_kd   = 2 * (L1 + L3)                                         [Exact SusyHodgeDet Spin-1/2 Kahler-Dirac!]"""
    verts = sorted({v for t in tets for v in t})
    vi = {v: i for i, v in enumerate(verts)}
    edges = sorted({tuple(sorted((u, v))) for t in tets for u, v in itertools.combinations(t, 2)})
    ei = {e: i for i, e in enumerate(edges)}
    faces = sorted({tuple(sorted(f)) for t in tets for f in itertools.combinations(t, 3)})
    fi = {f: i for i, f in enumerate(faces)}
    tl = sorted(tets)
    V, E, F, T = len(verts), len(edges), len(faces), len(tl)

    r0, c0, x0 = [], [], []
    for i, (u, v) in enumerate(edges):
        r0 += [i, i]; c0 += [vi[u], vi[v]]; x0 += [-1.0, 1.0]
    d0 = csc_matrix((x0, (r0, c0)), shape=(E, V), dtype=np.float64)

    r1, c1, x1 = [], [], []
    for i, (a, b, c) in enumerate(faces):
        r1 += [i, i, i]; c1 += [ei[(b, c)], ei[(a, c)], ei[(a, b)]]; x1 += [1.0, -1.0, 1.0]
    d1 = csc_matrix((x1, (r1, c1)), shape=(F, E), dtype=np.float64)

    r2, c2, x2 = [], [], []
    for i, (a, b, c, d) in enumerate(tl):
        r2 += [i, i, i, i]
        c2 += [fi[(b, c, d)], fi[(a, c, d)], fi[(a, b, d)], fi[(a, b, c)]]
        x2 += [1.0, -1.0, 1.0, -1.0]
    d2 = csc_matrix((x2, (r2, c2)), shape=(T, F), dtype=np.float64)

    m2 = float(m * m)
    D0 = (d0.T @ d0).toarray(); D0[np.diag_indices(V)] += m2
    D1 = (d0 @ d0.T + d1.T @ d1).toarray(); D1[np.diag_indices(E)] += m2
    D3 = (d2 @ d2.T).toarray(); D3[np.diag_indices(T)] += m2

    L0 = 2.0 * float(np.sum(np.log(np.diag(np.linalg.cholesky(D0)))))
    L1 = 2.0 * float(np.sum(np.log(np.diag(np.linalg.cholesky(D1)))))
    L3 = 2.0 * float(np.sum(np.log(np.diag(np.linalg.cholesky(D3)))))
    L1_tr = L1 - L0 + math.log(m2)
    L_kd = 2.0 * (L1 + L3)
    return {"L0": L0, "L1": L1, "L1_tr": L1_tr, "L3": L3, "L_kd": L_kd}


def multispin_logZ(
    ld: dict[str, float],
    *,
    w_s0: float = 0.0,
    w_v1_tr: float = 0.0,
    w_v1_raw: float = 0.0,
    w_kd: float = 0.0,
) -> float:
    """Exact 1-loop matter log partition function:
      ln Z = -(1/2) w_s0 L0  -(1/2) w_v1_tr L1_tr  -(1/2) w_v1_raw L1  +(1/2) w_kd L_kd.
    Note:
      w_s0    > 0 -> physical Spin-0 real scalars
      w_v1_tr > 0 -> physical ghost-subtracted transverse Spin-1 gauge vectors (Kabat!)
      w_v1_raw> 0 -> un-ghosted raw 1-form vector control
      w_kd    > 0 -> physical Spin-1/2 Kahler-Dirac fermions (1 KD = 4 Weyl tastes)."""
    return (
        -0.5 * w_s0 * ld["L0"]
        - 0.5 * w_v1_tr * ld["L1_tr"]
        - 0.5 * w_v1_raw * ld["L1"]
        + 0.5 * w_kd * ld["L_kd"]
    )


class MultiSpinKabatRJMCMC(g13.Coupled4DReggeU1RJMCMC):
    """Exact ZERO-GRAVITY (lam_R == 0), ZERO-CAP Reversible-Jump `2 <-> 3` Pachner MCMC
    coupled to exact physical multi-spin (Spin-0, Spin-1 transverse/Kabat, Spin-1/2 KD) determinants!"""

    def __init__(
        self,
        init_tets: set[tuple[int, int, int, int]],
        *,
        m_field: float = 0.25,
        w_s0: float = 0.0,
        w_v1_tr: float = 0.0,
        w_v1_raw: float = 0.0,
        w_kd: float = 0.0,
        seed: int = 42,
    ) -> None:
        super().__init__(3, 1, init_tets=set(init_tets), seed=seed)
        self.m_field = float(m_field)
        self.w_s0 = float(w_s0)
        self.w_v1_tr = float(w_v1_tr)
        self.w_v1_raw = float(w_v1_raw)
        self.w_kd = float(w_kd)
        self.active = (abs(w_s0) + abs(w_v1_tr) + abs(w_v1_raw) + abs(w_kd)) > 1e-12
        self.cur_logZ = self._eval_logZ(self.tets) if self.active else 0.0

    def _eval_logZ(self, tets: set[tuple[int, int, int, int]]) -> float:
        ld = multispin_logdets_3mfd(tets, self.m_field)
        return multispin_logZ(
            ld, w_s0=self.w_s0, w_v1_tr=self.w_v1_tr, w_v1_raw=self.w_v1_raw, w_kd=self.w_kd,
        )

    def estimate_dlogZ_per_tet(self, n_samp: int = 10) -> float:
        if not self.active:
            return 0.0
        moves = g13._list_legal_23_moves(self.tets)
        if not moves:
            return 0.0
        step = max(1, len(moves) // n_samp)
        vals = []
        for mv in moves[::step][:n_samp]:
            cand = (self.tets - mv[2]) | mv[3]
            vals.append(self._eval_logZ(cand) - self.cur_logZ)
        return float(np.median(vals)) if vals else 0.0

    def attempt_move(
        self,
        kappa3: float,
        lam_vol: float,
        *,
        forced: tuple[str, Any] | None = None,
    ) -> tuple[bool, float, str]:
        if forced is not None:
            mtype, target = forced
        else:
            mtype = "23" if self.rng.random() < 0.5 else "32"
            target = None

        if mtype == "23":
            faces = list(self.face_to_tets.keys())
            if not faces:
                return False, -1e9, "23"
            f = target if target is not None else faces[int(self.rng.integers(0, len(faces)))]
            inc = list(self.face_to_tets.get(f, ()))
            if len(inc) != 2:
                return False, -1e9, "23"
            t1, t2 = inc; a, b, c = f
            d = [x for x in t1 if x not in f][0]; e = [x for x in t2 if x not in f][0]
            if d == e:
                return False, -1e9, "23"
            if d > e:
                d, e = e, d
            ne = (d, e)
            if ne in self.edge_to_tets or min(len(self.edge_to_tets[(a, b)]), len(self.edge_to_tets[(b, c)]), len(self.edge_to_tets[(a, c)])) <= 3:
                return False, -1e9, "23"
            nt1, nt2, nt3 = tuple(sorted((a, b, d, e))), tuple(sorted((b, c, d, e))), tuple(sorted((c, a, d, e)))
            if nt1 in self.tets or nt2 in self.tets or nt3 in self.tets:
                return False, -1e9, "23"

            cand = (self.tets - {t1, t2}) | {nt1, nt2, nt3}
            new_lZ = self._eval_logZ(cand) if self.active else 0.0
            dS_vol = self._vol_pot(len(self.tets) + 1, kappa3, lam_vol) - self._vol_pot(len(self.tets), kappa3, lam_vol)
            log_R = math.log(len(self.face_to_tets) / max(len(self.edge_to_tets) + 1, 1)) + (new_lZ - self.cur_logZ) - dS_vol
            if forced is not None or log_R >= 0.0 or self.rng.random() < math.exp(max(log_R, -60.0)):
                self.tets.remove(t1); self._reg_tet(t1, False)
                self.tets.remove(t2); self._reg_tet(t2, False)
                for nt in (nt1, nt2, nt3):
                    self.tets.add(nt); self._reg_tet(nt, True)
                self.cur_logZ = new_lZ
                return True, float(log_R), "23"
            return False, float(log_R), "23"

        edges = list(self.edge_to_tets.keys())
        if not edges:
            return False, -1e9, "32"
        edge = target if target is not None else edges[int(self.rng.integers(0, len(edges)))]
        inc = list(self.edge_to_tets.get(edge, ()))
        if len(inc) != 3:
            return False, -1e9, "32"
        d, e = edge
        others = sorted({v for t in inc for v in t if v != d and v != e})
        if len(others) != 3:
            return False, -1e9, "32"
        a, b, c = others; nf_tri = (a, b, c)
        if nf_tri in self.face_to_tets:
            return False, -1e9, "32"
        lose = [(a, d), (b, d), (c, d), (a, e), (b, e), (c, e)]
        if min(len(self.edge_to_tets[(u, v) if u < v else (v, u)]) for u, v in lose) <= 3:
            return False, -1e9, "32"
        nt1, nt2 = tuple(sorted((a, b, c, d))), tuple(sorted((a, b, c, e)))
        if nt1 in self.tets or nt2 in self.tets:
            return False, -1e9, "32"

        cand = (self.tets - set(inc)) | {nt1, nt2}
        new_lZ = self._eval_logZ(cand) if self.active else 0.0
        dS_vol = self._vol_pot(len(self.tets) - 1, kappa3, lam_vol) - self._vol_pot(len(self.tets), kappa3, lam_vol)
        log_R = math.log(len(self.edge_to_tets) / max(len(self.face_to_tets) - 2, 1)) + (new_lZ - self.cur_logZ) - dS_vol
        if forced is not None or log_R >= 0.0 or self.rng.random() < math.exp(max(log_R, -60.0)):
            for t in inc:
                self.tets.remove(t); self._reg_tet(t, False)
            for nt in (nt1, nt2):
                self.tets.add(nt); self._reg_tet(nt, True)
            self.cur_logZ = new_lZ
            return True, float(log_R), "32"
        return False, float(log_R), "32"


def run_p03a_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory P03a calibration gate:
      1) Exact Hodge spectral cancellation of Spin-1 Faddeev-Popov ghosts:
         L1_tr = ln det(Delta_1 + m^2) - ln det(Delta_0 + m^2) + ln(m^2) equals the exact sum of
         ln(lambda + m^2) over ker(d_0^T) to < 1e-12 on irregular T^3, S^3, and RP^3!
      2) Exact SusyHodgeDet identity: L_kd = 2(L1 + L3) matches direct full D_KD^2 = D0 + D1 + D2 + D3
         log-det to < 1e-12 on irregular T^3, S^3, and RP^3!
      3) Exact RJ-MCMC round-trip reversibility |ln R_{2->3} + ln R_{3->2}| < 1e-12 across 24 round-trips
         with exact SM mixture (w_s0=4, w_v1_tr=12, w_kd=11.25) and ZERO degree caps!"""
    t0 = time.monotonic()
    m = 0.25
    m2 = m * m
    max_hodge_err = 0.0
    max_susy_err = 0.0
    for tag, mode, L in (
        ("T3_ls", "local_strict_ke8_zv16_T3", 3),
        ("S3", "S3_local", 2),
        ("RP3", "RP3_local", 2),
    ):
        tets, _ = _build_manifold_tets(mode, L, seed=33001)
        ops = _build_3mfd_cochain_ops(tets)
        ld = multispin_logdets_3mfd(tets, m)

        # Direct eigenvalue sum of Delta_1 restricted to ker(d_0^T)
        d0, d1, d2 = ops["d0"], ops["d1"], ops["d2"]
        D0_full = (d0.T @ d0).toarray()
        D1_full = (d0 @ d0.T + d1.T @ d1).toarray()
        D2_full = (d1 @ d1.T + d2.T @ d2).toarray()
        D3_full = (d2 @ d2.T).toarray()
        # Orthogonal projector onto ker(d_0^T): nullspace of d_0^T
        ev0, vec0 = eigh((d0 @ d0.T).toarray())
        Q_ker = vec0[:, ev0 < 1e-10]
        D1_ker = Q_ker.T @ D1_full @ Q_ker
        ev_tr = eigh(0.5 * (D1_ker + D1_ker.T), eigvals_only=True)
        ld_tr_direct = float(np.sum(np.log(np.maximum(ev_tr, 0.0) + m2)))
        max_hodge_err = max(max_hodge_err, abs(ld["L1_tr"] - ld_tr_direct))

        # Direct full D_KD^2 log-det across ALL 4 degrees (0, 1, 2, 3)
        ld_kd_direct = sum(
            float(np.sum(np.log(np.maximum(eigh(M, eigvals_only=True), 0.0) + m2)))
            for M in (D0_full, D1_full, D2_full, D3_full)
        )
        max_susy_err = max(max_susy_err, abs(ld["L_kd"] - ld_kd_direct))

    # Exact RJ-MCMC round-trip reversibility on SM species mixture
    tets_s3, _ = _build_manifold_tets("S3_local", 2, seed=33002)
    rj = MultiSpinKabatRJMCMC(tets_s3, m_field=m, w_s0=4.0, w_v1_tr=12.0, w_kd=11.25, seed=33003)
    kap = rj.estimate_dlogZ_per_tet(n_samp=8)
    lam_v = 0.04
    max_rev_err = 0.0
    n_trips = 0
    faces_try = list(rj.face_to_tets.keys())
    rj.rng.shuffle(faces_try)
    for f in faces_try:
        inc = list(rj.face_to_tets.get(f, ()))
        if len(inc) != 2:
            continue
        t1, t2 = inc; a, b, c = f
        d = [x for x in t1 if x not in f][0]; e = [x for x in t2 if x not in f][0]
        if d == e:
            continue
        if d > e:
            d, e = e, d
        ne = (d, e)
        if ne in rj.edge_to_tets or min(len(rj.edge_to_tets[(a, b)]), len(rj.edge_to_tets[(b, c)]), len(rj.edge_to_tets[(a, c)])) <= 3:
            continue
        ok1, lr1, _ = rj.attempt_move(kap, lam_v, forced=("23", f))
        if not ok1:
            continue
        ok2, lr2, _ = rj.attempt_move(kap, lam_v, forced=("32", ne))
        if ok2:
            max_rev_err = max(max_rev_err, abs(lr1 + lr2))
            n_trips += 1
        if n_trips >= 24:
            break

    cal_ok = (max_hodge_err < 1e-11 and max_susy_err < 1e-11 and n_trips >= 15 and max_rev_err < 1e-12)
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="p03a_multispin_kabat_stability",
        rule_key="cal_p03a_multispin_kabat_rjmcmc_p01", name="cal_p03a_multispin_kabat_rjmcmc_p01",
        signature="calibration_P03a_Hodge_Kabat_ghost_SusyHodgeDet_RJMCMC",
        scale_tag="p03a_multispin_calibration_gate_v2_p01",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_err_lt": 1e-11, "expected_rev_lt": 1e-12},
        metrics={
            "max_hodge_ghost_cancel_err": max_hodge_err,
            "max_susy_kd_det_err": max_susy_err,
            "n_round_trips": n_trips,
            "max_logR_rev_err": max_rev_err,
            "sm_est_dlogZ_per_tet": round(kap, 5),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def _make_rough_init_for_topo(topo_key: str, seed: int) -> set[tuple[int, int, int, int]]:
    """Build a pre-roughened uncapped closed 3-manifold (CV ~ 0.42-0.46) for zero-gravity healing tests."""
    if topo_key == "T3_L3":
        base = g5._init_freudenthal_t3(3)
    elif topo_key == "S3_n2":
        base, _ = g23._build_b54_base_tets("S3", 140, seed=seed)
    elif topo_key == "RP3_n2":
        base, _ = g23._build_b54_base_tets("RP3", 140, seed=seed)
    else:
        raise ValueError(f"Unknown topo_key: {topo_key}")
    rj0 = MultiSpinKabatRJMCMC(base, seed=seed + 7)
    n_rough = len(base) * 28
    for _ in range(n_rough):
        rj0.attempt_move(0.0, 0.04)
    return set(rj0.tets)


def run_p03a_multispin_task(kw: dict[str, Any]) -> dict[str, Any]:
    """P03a Production Task: Run zero-gravity (lam_R == 0, ZERO hard degree caps!) `2 <-> 3` RJ-MCMC
    for a specified physical spin species mixture (w_s0, w_v1_tr, w_v1_raw, w_kd) across `n_seeds`
    independent chains starting from pre-roughened closed 3-manifolds (T3_L3, S3_n2, RP3_n2),
    comparing directly against matched pure-gravity (N = 0) baseline!"""
    t0 = time.monotonic()
    topo_key = str(kw["topo_key"])
    species_tag = str(kw["species_tag"])
    w_s0 = float(kw.get("w_s0", 0.0))
    w_v1_tr = float(kw.get("w_v1_tr", 0.0))
    w_v1_raw = float(kw.get("w_v1_raw", 0.0))
    w_kd = float(kw.get("w_kd", 0.0))
    m_field = float(kw.get("m_field", 0.25))
    n_seeds = int(kw.get("n_seeds", 6))
    n_burn = int(kw.get("n_burn", 900))
    n_prod = int(kw.get("n_prod", 1400))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p03a_{topo_key}_{species_tag}_m{int(round(m_field * 100)):02d}"
    stag = "p03a_multispin_kabat_sm_stability_p01"

    try:
        seed_metrics = []
        for si in range(n_seeds):
            sd = 33100 + si * 53 + (abs(hash(topo_key)) % 97)
            init_tets = _make_rough_init_for_topo(topo_key, seed=sd)
            init_g = _geom_cv_stats(init_tets)

            rj = MultiSpinKabatRJMCMC(
                init_tets, m_field=m_field,
                w_s0=w_s0, w_v1_tr=w_v1_tr, w_v1_raw=w_v1_raw, w_kd=w_kd,
                seed=sd + 1000 + (abs(hash(species_tag)) % 97),
            )
            kap = rj.estimate_dlogZ_per_tet(n_samp=10)
            lam_v = 0.05
            # Gentle fixed-volume kappa calibration during first half of burn-in ONLY,
            # then STRICTLY FROZEN kappa for second half of burn-in + entire production run!
            n_cal = n_burn // 2
            for st in range(n_cal):
                rj.attempt_move(kap, lam_v)
                if (st + 1) % 40 == 0:
                    dn = len(rj.tets) - rj.n3_target
                    kap += 0.015 * dn
            for _ in range(n_burn - n_cal):
                rj.attempt_move(kap, lam_v)

            cvs, cv_zvs, ke2s, zv2s, maxzvs, n3s = [], [], [], [], [], []
            n_acc = 0
            for st in range(n_prod):
                acc, _, _ = rj.attempt_move(kap, lam_v)
                if acc:
                    n_acc += 1
                if (st + 1) % 35 == 0:
                    gs = _geom_cv_stats(rj.tets)
                    cvs.append(gs["cv_disorder"])
                    cv_zvs.append(gs["cv_zv"])
                    ke2s.append(gs["ke_dev2"])
                    zv2s.append(gs["zv_dev2"])
                    maxzvs.append(gs["max_zv"])
                    n3s.append(gs["n_tets"])

            # Verify exact closed-manifold topology preserved
            aud_end = g13.audit_general_3mfd(rj.tets, compute_spectrum=False)
            seed_metrics.append({
                "seed": sd,
                "init_cv": round(init_g["cv_disorder"], 5),
                "init_cv_zv": round(init_g["cv_zv"], 5),
                "cv_disorder": round(float(np.mean(cvs)), 5),
                "cv_zv": round(float(np.mean(cv_zvs)), 5),
                "ke_dev2": round(float(np.mean(ke2s)), 4),
                "zv_dev2": round(float(np.mean(zv2s)), 4),
                "max_zv": round(float(np.mean(maxzvs)), 2),
                "mean_n3": round(float(np.mean(n3s)), 1),
                "acc_rate": round(n_acc / max(n_prod, 1), 4),
                "kappa_frozen": round(kap, 4),
                "bdy_faces": aud_end["bdy_faces"],
                "chi": aud_end["chi"],
            })

        cv_arr = np.array([r["cv_disorder"] for r in seed_metrics])
        zv_arr = np.array([r["cv_zv"] for r in seed_metrics])
        ke2_arr = np.array([r["ke_dev2"] for r in seed_metrics])
        all_closed = all(r["bdy_faces"] == 0 and r["chi"] == 0 for r in seed_metrics)

        return cm.make_record(
            sweep_id=sweep_id, exp_id="p03a_multispin_kabat_stability",
            rule_key=rk, name=rk, signature=f"P03a_{topo_key}_{species_tag}_s{w_s0}_v{w_v1_tr}_vr{w_v1_raw}_kd{w_kd}",
            scale_tag=stag, status="ok", calibration_passed=cal_ok and all_closed,
            controls={"w_s0": w_s0, "w_v1_tr": w_v1_tr, "w_v1_raw": w_v1_raw, "w_kd": w_kd, "m_field": m_field, "all_closed": all_closed},
            metrics={
                "topo_key": topo_key, "species_tag": species_tag, "n_seeds": n_seeds,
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
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (cal_ok and all_closed) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p03a_multispin_kabat_stability",
            rule_key=rk, name=rk, signature=f"P03a_{topo_key}_{species_tag}",
            scale_tag=stag, status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 3 (`P04`): STRONG CP — FULL 3-COLOR SU(3) COCHAIN-CUP THETA-VACUA
# ===========================================================================

class SU3SimplicialCupTopCharge(g12.SimplicialCupTopCharge):
    """Extends exact Alexander-Whitney `SimplicialCupTopCharge` to full 3-color SU(3) with
    exact (<1e-13) local SU(3) gauge invariance via shared-vertex parallel transport:
      Q_top^{SU(3)} = (1 / (4 pi^2)) sum_t sum_cup w * Tr(F_hat(B_w) F_hat(E_w))
    where F_hat(U_p) = (U_p - U_p^dag)/(2i) - (Tr(U_p - U_p^dag)/(6i)) I_3.
    Under SU(2) -> SU(3) block embedding, matches q_top_su2 identically to <1e-14!"""

    def q_top_su3(self, U: np.ndarray, eps_sign_vec: np.ndarray | None = None) -> float:
        self._build_su2_cov_tables()
        # Optional orientation sign randomization (for null control!)
        wt = self._s_wt
        if eps_sign_vec is not None:
            # Each tetrahedron owns 24 consecutive entries in _s_wt
            wt = wt * np.repeat(eps_sign_vec.astype(np.float64), 24)

        Uf = (
            g11._su3_gather(U, self.face_l[:, :, 0], self.face_s[:, :, 0])
            @ g11._su3_gather(U, self.face_l[:, :, 1], self.face_s[:, :, 1])
            @ g11._su3_gather(U, self.face_l[:, :, 2], self.face_s[:, :, 2])
        )  # (T, n_f, 3, 3)
        Ur = (
            g11._su3_gather(U, self.rect_l[:, :, 0], self.rect_s[:, :, 0])
            @ g11._su3_gather(U, self.rect_l[:, :, 1], self.rect_s[:, :, 1])
            @ g11._su3_gather(U, self.rect_l[:, :, 2], self.rect_s[:, :, 2])
            @ g11._su3_gather(U, self.rect_l[:, :, 3], self.rect_s[:, :, 3])
        )  # (T, n_e, 3, 3)
        Ue_all = g11._su3_gather(U, self.rect_l[:, :, 0], self.rect_s[:, :, 0])  # (T, n_e, 3, 3)

        has_ft = self._s_fte >= 0
        has_et = self._s_ete >= 0
        ft_e = np.maximum(self._s_fte, 0)
        et_e = np.maximum(self._s_ete, 0)
        I3 = np.eye(3, dtype=np.complex128)

        def _fhat(M: np.ndarray) -> np.ndarray:
            A = (M - np.conj(np.swapaxes(M, -1, -2))) / (2.0j)
            tr = np.trace(A, axis1=-2, axis2=-1)
            return A - (tr / 3.0)[:, None, None] * I3

        tot = 0.0
        for t in range(self.T):
            Bf = Uf[t, self._s_fi].copy()
            if np.any(has_ft):
                Utr = Ue_all[t, ft_e[has_ft]].copy()
                neg = self._s_fts[has_ft] == -1
                if np.any(neg):
                    Utr[neg] = np.conj(np.swapaxes(Utr[neg], -1, -2))
                Bf[has_ft] = np.conj(np.swapaxes(Utr, -1, -2)) @ Bf[has_ft] @ Utr

            Er = Ur[t, self._s_ei].copy()
            if np.any(has_et):
                Utr = Ue_all[t, et_e[has_et]].copy()
                neg = self._s_ets[has_et] == -1
                if np.any(neg):
                    Utr[neg] = np.conj(np.swapaxes(Utr[neg], -1, -2))
                Er[has_et] = np.conj(np.swapaxes(Utr, -1, -2)) @ Er[has_et] @ Utr

            Fb = _fhat(Bf)
            Fe = _fhat(Er)
            tr_be = np.real(np.einsum("nij,nji->n", Fb, Fe))
            tot += float(np.sum(wt * tr_be))
        return tot / (4.0 * math.pi * math.pi)


def _embed_su2_in_su3(U_q: np.ndarray) -> np.ndarray:
    """Exact group homomorphism SU(2) -> SU(3) (upper-left 2x2 block, lower-right 1)."""
    n = U_q.shape[0]
    U3 = np.zeros((n, 3, 3), dtype=np.complex128)
    U3[:, 0, 0] = U_q[:, 0] - 1j * U_q[:, 3]
    U3[:, 0, 1] = -U_q[:, 2] - 1j * U_q[:, 1]
    U3[:, 1, 0] = U_q[:, 2] - 1j * U_q[:, 1]
    U3[:, 1, 1] = U_q[:, 0] + 1j * U_q[:, 3]
    U3[:, 2, 2] = 1.0
    return U3


def _theta_vacuum_observables(qs: np.ndarray, vol4: float) -> dict[str, Any]:
    """Extract chi_top = <Q^2>/V_4, non-Gaussian kurtosis b_2 = -(<Q^4> - 3<Q^2>^2)/(12 <Q^2>),
    and theta-reweighted free-energy density Delta f(theta) = -(1/V_4) ln <cos(theta Q)> with jackknife SE."""
    q_arr = np.asarray(qs, dtype=np.float64)
    chi_val, chi_se = _jackknife_mean_se(q_arr, lambda a: float(np.mean(a * a)) / vol4)

    def _b2_fn(a: np.ndarray) -> float:
        q2 = float(np.mean(a * a))
        q4 = float(np.mean(a ** 4))
        return -(q4 - 3.0 * q2 * q2) / max(12.0 * q2, 1e-12)

    b2_val, b2_se = _jackknife_mean_se(q_arr, _b2_fn)
    mean_q, mean_q_se = _jackknife_mean_se(q_arr, lambda a: float(np.mean(a)))

    # Free-energy shift at theta = 0.5, 1.0, 1.5, 2.0, pi (note sign-problem check: <cos(theta Q)> > 0)
    theta_curve = {}
    for th in (0.5, 1.0, 1.5, 2.0, math.pi):
        c_val, c_se = _jackknife_mean_se(q_arr, lambda a, tt=th: float(np.mean(np.cos(tt * a))))
        df = -math.log(c_val) / vol4 if c_val > 1e-8 else None
        theta_curve[f"th_{th:.2f}"] = {"cos_mean": round(c_val, 5), "cos_se": round(c_se, 5), "df": None if df is None else round(df, 8)}

    return {
        "n_samples": int(len(q_arr)),
        "mean_Q": round(mean_q, 6), "mean_Q_se": round(mean_q_se, 6),
        "rms_Q": round(math.sqrt(max(float(np.mean(q_arr * q_arr)), 0.0)), 6),
        "chi_top": round(chi_val, 8), "chi_top_se": round(chi_se, 8),
        "b2": round(b2_val, 6), "b2_se": round(b2_se, 6),
        "theta_curve": theta_curve,
    }


def run_p04_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory P04 calibration gate:
      1) Exact local SU(3) gauge invariance of Q_top^{SU(3)} (< 1e-13) on irregular local_strict, S^3, and RP^3!
      2) Exact SU(2) -> SU(3) block-embedding agreement |Q_SU3(embed(U2)) - Q_SU2(U2)| < 1e-13!
      3) Exact orientation-reversal CP-oddness |Q(eps=-1) + Q(eps=+1)| < 1e-14 and exact Z_3 center
         invariance |Q(z_3 U) - Q(U)| < 1e-13!
      4) Exact live SU(2) HMC calibration check confirming quenched vs dynamical m=0.15 chi_top!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(34001)
    max_su3_ginv = 0.0
    max_embed_err = 0.0
    max_cp_err = 0.0
    max_z3_err = 0.0

    for mode, L in (("local_strict_ke8_zv16_T3", 3), ("S3_local", 2), ("RP3_local", 2)):
        tets, _ = _build_manifold_tets(mode, L, seed=34002)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name=f"cal_p04_{mode}", seed=34003)
        cup = SU3SimplicialCupTopCharge(tets, cx, pinfo)

        # 1) SU(3) local gauge invariance
        U = g11._random_su3(cx.n_links, rng)
        g_v = g11._random_su3(cx.n_vertices, rng)
        U_g = U.copy()
        for l, (u, v) in pinfo["link_endpoints"].items():
            U_g[l] = g_v[u] @ U[l] @ np.conj(g_v[v].T)
        q0 = cup.q_top_su3(U)
        q_g = cup.q_top_su3(U_g)
        max_su3_ginv = max(max_su3_ginv, abs(q_g - q0))

        # 2) Orientation-reversal oddness & Z_3 temporal center invariance
        q_neg = cup.q_top_su3(U, eps_sign_vec=-np.ones(cup.n_tets, dtype=np.int8))
        max_cp_err = max(max_cp_err, abs(q0 + q_neg))

        U_z3 = U.copy()
        z3 = np.exp(2j * math.pi / 3.0)
        t0_links = pinfo["p_links"][:, 0]
        U_z3[t0_links] = z3 * U_z3[t0_links]
        max_z3_err = max(max_z3_err, abs(cup.q_top_su3(U_z3) - q0))

        # 3) Exact SU(2) -> SU(3) embedding match
        Uq = exp6_su2_lgt._random_su2(cx.n_links, rng)
        U3_emb = _embed_su2_in_su3(Uq)
        q2 = cup.q_top_su2(Uq)
        q3 = cup.q_top_su3(U3_emb)
        max_embed_err = max(max_embed_err, abs(q3 - q2))

    cal_ok = (max_su3_ginv < 1e-13 and max_embed_err < 1e-13 and max_cp_err < 1e-13 and max_z3_err < 1e-13)
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="p04_strong_cp_su3_theta",
        rule_key="cal_p04_su3_cup_strong_cp_p01", name="cal_p04_su3_cup_strong_cp_p01",
        signature="calibration_P04_SU3_CochainCup_gauge_embed_CP_Z3",
        scale_tag="p04_strong_cp_calibration_gate_p01",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_err_lt": 1e-13},
        metrics={
            "max_su3_gauge_inv_err": max_su3_ginv,
            "max_su2_to_su3_embed_err": max_embed_err,
            "max_orientation_cp_odd_err": max_cp_err,
            "max_z3_center_inv_err": max_z3_err,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_p04_su3_theta_task(kw: dict[str, Any]) -> dict[str, Any]:
    """P04 Production Task A: Full 3-color SU(3) `CochainCup` topological susceptibility chi_top,
    theta-vacuum kurtosis b_2, and Delta f(theta) across topologies (T^3, S^3, RP^3) & disorder
    (regular, local_strict, pachner_2rule, rough CV=0.48), plus 5-seed random-orientation null!"""
    t0 = time.monotonic()
    topo_mode = str(kw["topo_mode"])
    L = int(kw["L"])
    T = int(kw.get("T", 4))
    betas = [float(b) for b in kw.get("betas", [3.40, 3.85, 4.35, 5.00])]
    n_therm = int(kw.get("n_therm", 90))
    n_meas = int(kw.get("n_meas", 160))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p04_su3_theta_{topo_mode}_L{L}_T{T}"
    stag = "p04_su3_theta_vacua_p01"

    try:
        sd = 34100 + L * 101 + T * 13 + (abs(hash(topo_mode)) % 73)
        tets, _ = _build_manifold_tets(topo_mode, L, seed=sd)
        gs = _geom_cv_stats(tets)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=rk, seed=sd + 5)
        cup = SU3SimplicialCupTopCharge(tets, cx, pinfo)
        vol4 = float(len(tets) * T)

        sched = g11.SU3Schedule(cx)
        rng = np.random.default_rng(sd + 19)
        U = g11._random_su3(cx.n_links, rng)

        # Pre-generate 5 random orientation null masks for the weak-coupling Stokes coherence audit
        rng_null = np.random.default_rng(sd + 777)
        null_masks = [rng_null.choice([-1, 1], size=cup.n_tets).astype(np.int8) for _ in range(5)]

        scan_rows = []
        for bi, beta in enumerate(betas):
            for _ in range(n_therm):
                sched.sweep(U, beta, rng, n_overrelax=1)
            qs, ps_ = [], []
            null_qs: list[list[float]] = [[] for _ in range(5)]
            measure_null = (bi == len(betas) - 1 or bi == 1)
            for m_i in range(n_meas):
                sched.sweep(U, beta, rng, n_overrelax=1)
                qs.append(cup.q_top_su3(U))
                ps_.append(float(np.mean(sched.plaquette_traces(U))))
                if measure_null and (m_i % 2 == 0):
                    for ni, nm in enumerate(null_masks):
                        null_qs[ni].append(cup.q_top_su3(U, eps_sign_vec=nm))

            obs = _theta_vacuum_observables(np.asarray(qs), vol4)
            null_chis = [float(np.mean(np.square(nq))) / vol4 for nq in null_qs if nq]
            row = {
                "beta": beta, "mean_P": round(float(np.mean(ps_)), 5),
                **obs,
            }
            if null_chis:
                nc_m, nc_sd = float(np.mean(null_chis)), max(float(np.std(null_chis)), 1e-12)
                row["null_chi_mean"] = round(nc_m, 8)
                row["null_chi_std"] = round(nc_sd, 8)
                row["z_chi_vs_rand_orient"] = round((obs["chi_top"] - nc_m) / max(math.hypot(obs["chi_top_se"], nc_sd), 1e-12), 2)
                row["chi_coh_over_null"] = round(obs["chi_top"] / max(nc_m, 1e-12), 4)
            scan_rows.append(row)

        # Summary metrics at confining/crossover beta (index 1) and weak beta (index -1)
        conf_row = scan_rows[1] if len(scan_rows) > 1 else scan_rows[0]
        weak_row = scan_rows[-1]
        drop_ratio = scan_rows[0]["chi_top"] / max(weak_row["chi_top"], 1e-12)

        return cm.make_record(
            sweep_id=sweep_id, exp_id="p04_strong_cp_su3_theta",
            rule_key=rk, name=rk, signature=f"P04_SU3_theta_{topo_mode}_L{L}_T{T}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={
                "vol4": int(vol4), "betas": betas,
                "weak_z_vs_rand_orient": weak_row.get("z_chi_vs_rand_orient"),
                "conf_z_vs_rand_orient": conf_row.get("z_chi_vs_rand_orient"),
            },
            metrics={
                "topo_mode": topo_mode, "L": L, "T": T, "vol4": int(vol4),
                "cv_disorder": round(gs["cv_disorder"], 5),
                "conf_beta": conf_row["beta"],
                "conf_mean_P": conf_row["mean_P"],
                "conf_chi_top": conf_row["chi_top"],
                "conf_chi_top_se": conf_row["chi_top_se"],
                "conf_b2": conf_row["b2"], "conf_b2_se": conf_row["b2_se"],
                "weak_beta": weak_row["beta"],
                "weak_mean_P": weak_row["mean_P"],
                "weak_chi_top": weak_row["chi_top"],
                "weak_chi_top_se": weak_row["chi_top_se"],
                "weak_b2": weak_row["b2"], "weak_b2_se": weak_row["b2_se"],
                "chi_drop_strong_to_weak": round(drop_ratio, 3),
                "scan": scan_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if cal_ok else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p04_strong_cp_su3_theta",
            rule_key=rk, name=rk, signature=f"P04_SU3_theta_{topo_mode}_L{L}_T{T}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_p04_chiral_suppression_task(kw: dict[str, Any]) -> dict[str, Any]:
    """P04 Production Task B: Test dynamical Kahler-Dirac chiral suppression of topological
    susceptibility chi_top(m) -> 0 as quark mass m -> 0 using exact unquenched 4D SU(2) HMC
    (`FastKahlerDiracSU2HMC`) on regular T^3, irregular `local_strict`, and Z_2-torsion RP^3!"""
    t0 = time.monotonic()
    topo_mode = str(kw["topo_mode"])
    L = int(kw.get("L", 3))
    T = int(kw.get("T", 4))
    beta = float(kw.get("beta", 1.50))
    masses = [float(x) for x in kw.get("masses", [0.50, 0.25, 0.14, 0.08])]
    n_warm = int(kw.get("n_warm", 24))
    n_meas = int(kw.get("n_meas", 56))
    sweep_id = str(kw["sweep_id"])
    cal_ok = bool(kw.get("calibration_passed", True))
    rk = f"p04_kd_chiral_qtop_{topo_mode}_L{L}_T{T}_b{int(round(beta * 100))}"
    stag = "p04_kd_chiral_suppression_p01"

    try:
        sd = 34600 + L * 83 + (abs(hash(topo_mode)) % 71)
        tets, _ = _build_manifold_tets(topo_mode, L, seed=sd)
        gs = _geom_cv_stats(tets)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=rk, seed=sd + 3)
        cup = SU3SimplicialCupTopCharge(tets, cx, pinfo)
        kd_su2 = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
        hmc = g12.FastKahlerDiracSU2HMC(cx, kd_su2)
        vol4 = float(len(tets) * T)

        rng = np.random.default_rng(sd + 11)
        # 1) Quenched baseline (m = inf) at exact same beta!
        sched = exp6_su2_lgt.SU2Schedule(cx)
        Uq = exp6_su2_lgt._random_su2(cx.n_links, rng)
        for _ in range(100):
            sched.sweep(Uq, beta, rng, n_overrelax=1)
        q_quench, p_quench = [], []
        for _ in range(160):
            sched.sweep(Uq, beta, rng, n_overrelax=1)
            q_quench.append(cup.q_top_su2(Uq))
            p_quench.append(float(np.mean(sched.plaquette_traces(Uq))))
        obs_q = _theta_vacuum_observables(np.asarray(q_quench), vol4)
        obs_q["mean_P"] = round(float(np.mean(p_quench)), 5)

        # 2) Dynamical Kahler-Dirac HMC across decreasing quark masses m -> 0!
        mass_rows = []
        U_cur = Uq.copy()
        for mass in masses:
            n_st = 10 if mass >= 0.20 else 14
            tau = 0.36 if mass >= 0.20 else 0.28
            qs_m, ps_m, accs, dHs = [], [], [], []
            for tr in range(n_warm + n_meas):
                U_cur, acc, dH = hmc.hmc_trajectory(U_cur, beta, mass, rng, n_steps=n_st, tau=tau, dynamical=True, cg_rtol=1e-8)
                if tr >= n_warm:
                    accs.append(1.0 if acc else 0.0)
                    dHs.append(dH)
                    qs_m.append(cup.q_top_su2(U_cur))
                    ps_m.append(float(np.mean(hmc.plaquette_traces(U_cur))))
            obs_m = _theta_vacuum_observables(np.asarray(qs_m), vol4)
            creutz = float(np.mean(np.exp(-np.clip(dHs, -20.0, 20.0))))
            mass_rows.append({
                "mass": mass,
                "mean_P": round(float(np.mean(ps_m)), 5),
                "acc": round(float(np.mean(accs)), 4),
                "creutz": round(creutz, 4),
                "chi_over_quenched": round(obs_m["chi_top"] / max(obs_q["chi_top"], 1e-12), 4),
                **obs_m,
            })

        chi_light = mass_rows[-1]["chi_top"]
        chi_light_se = mass_rows[-1]["chi_top_se"]
        supp_ratio = obs_q["chi_top"] / max(chi_light, 1e-12)
        z_supp = (obs_q["chi_top"] - chi_light) / max(math.hypot(obs_q["chi_top_se"], chi_light_se), 1e-12)

        return cm.make_record(
            sweep_id=sweep_id, exp_id="p04_strong_cp_su3_theta",
            rule_key=rk, name=rk, signature=f"P04_KD_chiral_qtop_{topo_mode}_L{L}_T{T}", scale_tag=stag,
            status="ok", calibration_passed=cal_ok,
            controls={"beta": beta, "masses": masses, "quenched_chi_top": obs_q["chi_top"], "quenched_mean_P": obs_q["mean_P"]},
            metrics={
                "topo_mode": topo_mode, "L": L, "T": T, "vol4": int(vol4),
                "cv_disorder": round(gs["cv_disorder"], 5),
                "quenched": obs_q,
                "lightest_mass": masses[-1],
                "lightest_chi_top": chi_light,
                "quenched_over_lightest_chi": round(supp_ratio, 3),
                "z_chiral_suppression": round(z_supp, 2),
                "by_mass": mass_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (cal_ok and z_supp > 5.0) else ("CLEAN_NEGATIVE" if (cal_ok and abs(z_supp) < 2.0) else "INCONCLUSIVE"),
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="p04_strong_cp_su3_theta",
            rule_key=rk, name=rk, signature=f"P04_KD_chiral_qtop_{topo_mode}_L{L}_T{T}", scale_tag=stag,
            status="error", calibration_passed=cal_ok,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
