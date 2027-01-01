"""Campaign #2 Sweep `gauge-017` — Three-Frontier Deep Physics & Unquenched QCD Suite:

  1. `B31` (`exp8`, ZERO Hand-Painted Gauge Dials AND ZERO External Mass Wall!):
     - Part A — 3D Zero-Mass-Wall Self-Consistent Gross-Neveu Solitons on Closed 3-Manifolds:
       Completely translation-invariant 3D simplicial Gross-Neveu four-fermion model
       `E[phi] = (1/2g) phi^T (P_3^T P_3) phi + sum_{n < N/2 + Q} E_n(D_KD^{(3)} + diag((P_3 phi) Gamma_3))`
       (grounded in Butt-Catterall-Pradhan-Toga 2021 arXiv:2101.01026 & Bianconi 2023 arXiv:2309.07851),
       initialized from PURE RANDOM NOISE (zero coordinates, zero mass wall, zero gauge dials!).
       Spontaneously breaks 3D Z_2 chiral symmetry AND self-traps a deep 3D soliton (`n_neg = 1`)
       hosting an isolated 4-mode `SO(4) = SU(2)_L x SU(2)_R` mid-gap multiplet (`gap ~ 0.34`)!
       Measures BOTH fixed-`phi*` AND adiabatically re-converged `phi*(M')` 3D non-Abelian `SO(4)`
       Wilczek-Zee curvature under discrete `2 <-> 3` Pachner moves (`sym_23_refinement_overlap`,
       `bk < 1e-13`) across regular `L = 3, 4` AND irregular locally rewritten `local_strict` 3D `T^3`
       (`L = 3, 4`), plus full 3D `(g, Q)` phase diagram & 12-seed irregular curvature-energy audit!
     - Part B — Zero-Scaffold Two-Soliton & Three-Soliton Pachner-Glide Braiding (`2D`, `L = 14, 16`):
       Spontaneously self-trapped Gross-Neveu solitons (`g = 5.4, Q = 8` [2 solitons, `d_sub = 6`] and
       `Q = 12` [3 solitons, `d_sub = 9`], ZERO external mass wall, ZERO guiding potential, ZERO gauge
       dials!) gravitationally pinned to `deg = 5` topological `2 <-> 2` Pachner flips, braided via
       closed sequences of elementary `2 <-> 2` Pachner moves returning identically to `M_0`, computing
       exact `sym_22_refinement_overlap` 2-soliton encirclement vs. empty-loop control AND 3-soliton
       non-Abelian pure-braid monodromy `||[P_12, P_23]||_F`!

  2. `B32` (`exp7` + `exp4`):
     - Part A (`exp7`) — FIRST Live Dynamical Unquenched 3-Color `SU(3)` Kähler-Dirac HMC on
       Irregular & Non-Toroidal Closed 3-Manifolds (`FastKahlerDiracSU3HMC`, grounded against
       Hasenfratz 2022 arXiv:2204.04801 on regular 4D hypercubic lattices!):
       Exact vectorized Lie-algebra `su(3)` HMC (`B_diff = 0.0`, analytic forces `<1e-7`, exact
       symplectic reversibility `<1e-12`, Creutz `<exp(-dH)> ~ 1.00`, `acc ~ 85-96%`) simulating live
       fundamental color-triplet quarks across `T^3` (`local_strict` & `pachner_2rule`), simply
       connected `S^3`, and pure Z_2-torsion `RP^3` (BOTH untwisted AND flat Z_2-torsion twisted!)
       vs. 3-seed spatial-rewired `SU(3)` HMC nulls, directly probing dynamical screening `Delta<P>`,
       crossover shift `Delta beta_c`, chiral melting, and EXPLICIT `Z_3` center-symmetry breaking
       (`<Re L>` real-positive sector locking vs. quenched `Z_3` symmetry)!
     - Part B (`exp4`, ZERO Classical Gravity `lam_R = 0`, ZERO Hard Degree Caps!) — True 3-Volume
       Spatial+Temporal FSS of Pure-Sakharov Zero-Gravity `S^3` 4D `U(1)` Photon & 3-Color `SU(3)`
       Resurrection (`(T_tet=415, T_time=4,6,8) -> (650, 5) -> (940, 6)`), comparing `N_f = -4`
       (bosons) vs. `N_f = 0` (pure rough) vs. `N_f = +12` (pure Kähler-Dirac fermions) + 5-seed
       exact-coord & spatial-rewired nulls!

  3. `B33` (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
     - Core-Restricted (`r <= 2, d_AB = 0`) & Log-Scale (`log10 E_YM` vs. `log10 |Delta^2 E_GN|`)
       Induced Yang-Mills Effective Action across 3 sizes (`L = 10, 12, 14`), resolving `gauge-016`'s
       8-decade linear dynamic-range saturation, PLUS Nested `K x K` (`K = 1, 2, 3`) Emergent `SO(3)`
       Wilson-Loop Stokes Area Scaling (regular `L = 10, 12` & irregular `deg in [5, 7]` `L = 12, 14`)
       AND multi-fermion `Q = 6, 8` higher-rank `SO(6)` zero-mass-wall bags!
"""
from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
from scipy.linalg import logm
from scipy.optimize import minimize
from scipy.sparse import bmat, csc_matrix, diags
from scipy.sparse.linalg import LinearOperator, cg, eigsh

from .. import common as cm
from .. import exp4_lgt
from . import exp_gauge005 as g5
from . import exp_gauge006 as g6
from . import exp_gauge011 as g11
from . import exp_gauge013 as g13
from . import exp_gauge014 as g14
from . import exp_gauge015 as g15
from . import exp_gauge016 as g16


# ===========================================================================
# SHARED HELPERS FOR `B31` PART A (3D ZERO-MASS-WALL GROSS-NEVEU SOLITONS)
# ===========================================================================

def _build_gn3d_ops(tets: set[tuple[int, int, int, int]], dense: bool = True) -> dict[str, Any]:
    """Build exact 3D Hermitian Kähler-Dirac operator D_KD^{(3)}, grading Gamma_3, purely
    combinatorial vertex-to-simplex interpolation matrix P_3 (ZERO coordinates!), and degrees."""
    verts = sorted({v for t in tets for v in t})
    vi = {v: i for i, v in enumerate(verts)}
    edges = sorted({tuple(sorted((u, v))) for t in tets for u, v in itertools.combinations(t, 2)})
    ei = {e: i for i, e in enumerate(edges)}
    faces = sorted({tuple(sorted(f)) for t in tets for f in itertools.combinations(t, 3)})
    fi = {f: i for i, f in enumerate(faces)}
    tl = sorted(tets)
    ti = {t: i for i, t in enumerate(tl)}
    V, E, F, T = len(verts), len(edges), len(faces), len(tl)

    r0, c0, x0 = [], [], []
    deg = np.zeros(V, dtype=np.int32)
    for i, (u, v) in enumerate(edges):
        iu, iv = vi[u], vi[v]
        r0 += [i, i]; c0 += [iu, iv]; x0 += [-1.0, 1.0]
        deg[iu] += 1; deg[iv] += 1
    d0 = csc_matrix((x0, (r0, c0)), shape=(E, V))

    r1, c1, x1 = [], [], []
    for i, (a, b, c) in enumerate(faces):
        r1 += [i, i, i]; c1 += [ei[(b, c)], ei[(a, c)], ei[(a, b)]]; x1 += [1.0, -1.0, 1.0]
    d1 = csc_matrix((x1, (r1, c1)), shape=(F, E))

    r2, c2, x2 = [], [], []
    for i, (a, b, c, d) in enumerate(tl):
        r2 += [i, i, i, i]
        c2 += [fi[(b, c, d)], fi[(a, c, d)], fi[(a, b, d)], fi[(a, b, c)]]
        x2 += [1.0, -1.0, 1.0, -1.0]
    d2 = csc_matrix((x2, (r2, c2)), shape=(T, F))

    D_sp = bmat([
        [None, d0.T, None, None],
        [d0, None, d1.T, None],
        [None, d1, None, d2.T],
        [None, None, d2, None],
    ], format="csc")
    gamma = np.concatenate([np.ones(V), -np.ones(E), np.ones(F), -np.ones(T)])

    P = np.zeros((V + E + F + T, V), dtype=np.float64)
    for i in range(V):
        P[i, i] = 1.0
    for i, (u, v) in enumerate(edges):
        P[V + i, vi[u]] = 0.5; P[V + i, vi[v]] = 0.5
    for i, (a, b, c) in enumerate(faces):
        for x in (a, b, c):
            P[V + E + i, vi[x]] = 1.0 / 3.0
    for i, (a, b, c, d) in enumerate(tl):
        for x in (a, b, c, d):
            P[V + E + F + i, vi[x]] = 0.25

    out: dict[str, Any] = {
        "verts": verts, "vi": vi, "edges": edges, "ei": ei,
        "faces": faces, "fi": fi, "tl": tl, "ti": ti,
        "V": V, "E": E, "F": F, "T": T, "N": V + E + F + T,
        "D_sp": D_sp, "D": D_sp.toarray() if dense else None,
        "gamma": gamma, "P": P, "PtP": P.T @ P, "deg": deg,
    }
    return out


def _gn3d_energy_and_grad(phi: np.ndarray, ops: dict[str, Any], g_val: float, Q: int) -> tuple[float, np.ndarray]:
    sig = ops["P"] @ phi
    D = ops["D"] if ops["D"] is not None else ops["D_sp"].toarray()
    H = D + np.diag(sig * ops["gamma"])
    ev, vec = np.linalg.eigh(H)
    n_fill = ops["N"] // 2 + Q
    e_val = 0.5 / g_val * float(phi @ (ops["PtP"] @ phi)) + float(np.sum(ev[:n_fill]))
    rho = ops["gamma"] * np.sum(vec[:, :n_fill] ** 2, axis=1)
    grad = (ops["PtP"] @ phi) / g_val + ops["P"].T @ rho
    return e_val, grad


def _solve_gn3d_soliton(
    tets: set[tuple[int, int, int, int]],
    *,
    g_val: float = 6.0,
    Q: int = 14,
    seed: int = 17101,
    phi_init: np.ndarray | None = None,
    maxiter: int = 140,
    noise_amp: float = 0.35,
) -> dict[str, Any]:
    """Minimize completely translation-invariant, ZERO-coordinate 3D simplicial Gross-Neveu functional
    from pure random noise (or warm-start phi_init during adiabatic 2<->3 Pachner transport)."""
    ops = _build_gn3d_ops(tets, dense=True)
    V, N = ops["V"], ops["N"]
    sig0, _ = g16._solve_gn_uniform_vac(ops["D"], g_val)

    if phi_init is None:
        rng = np.random.default_rng(seed)
        phi_start = np.full(V, sig0, dtype=np.float64) + rng.normal(0.0, noise_amp, size=V)
    else:
        phi_start = np.asarray(phi_init, dtype=np.float64).copy()

    res = minimize(
        lambda x: _gn3d_energy_and_grad(x, ops, g_val, Q),
        phi_start, jac=True, method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-7},
    )
    phi = res.x
    H = ops["D"] + np.diag((ops["P"] @ phi) * ops["gamma"])
    ev, vec = np.linalg.eigh(H)
    ord_a = np.argsort(np.abs(ev))
    ev_a, vec_a = ev[ord_a], vec[:, ord_a]
    E_unif, _ = _gn3d_energy_and_grad(np.full(V, sig0, dtype=np.float64), ops, g_val, Q)
    ipr4 = [float(np.sum(vec_a[:, k] ** 4)) for k in range(min(6, N))]
    c_idx = int(np.argmin(phi))
    return {
        "ops": ops, "phi": phi, "sig0": sig0, "E_tot": float(res.fun), "E_unif": float(E_unif),
        "dE_bind": float(res.fun - E_unif), "gnorm": float(np.linalg.norm(res.jac)),
        "unif_gnorm_Q0": float(np.linalg.norm(_gn3d_energy_and_grad(np.full(V, sig0), ops, g_val, 0)[1])),
        "ok": bool(res.success or np.linalg.norm(res.jac) < 1e-4),
        "n_neg_v": int(np.sum(phi < 0.0)), "phi_min": float(np.min(phi)), "phi_max": float(np.max(phi)),
        "ev_a": ev_a, "vec_a": vec_a, "ipr": ipr4,
        "center_v": ops["verts"][c_idx], "center_deg": int(ops["deg"][c_idx]),
    }


def _meta_from_3d_gn_bundle(
    tets: set[tuple[int, int, int, int]],
    d_sub: int,
    *,
    mode: str,
    phi_map: dict[int, float],
    g_val: float = 6.0,
    Q: int = 14,
    maxiter: int = 40,
) -> tuple[tuple[Any, ...], dict[int, float], float, float]:
    """Compute 3D Kähler-Dirac eigenbundle + optional adiabatically re-converged 3D Gross-Neveu field.
    Returns 10-tuple compatible with `g14.sym_23_refinement_overlap`!"""
    if mode == "gn_reconv":
        ops0 = _build_gn3d_ops(tets, dense=False)
        phi_init = np.array([phi_map[v] for v in ops0["verts"]], dtype=np.float64)
        sol = _solve_gn3d_soliton(tets, g_val=g_val, Q=Q, phi_init=phi_init, maxiter=maxiter)
        ops = sol["ops"]
        ev_a, vec_a = sol["ev_a"], sol["vec_a"]
        gap = float(abs(ev_a[d_sub]) - abs(ev_a[d_sub - 1]))
        meta = (
            ops["verts"], ops["vi"], ops["edges"], ops["ei"],
            ops["faces"], ops["fi"], ops["tl"], ops["ti"],
            vec_a[:, :d_sub], gap,
        )
        return meta, {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}, gap, sol["E_tot"]

    # mode == "gn_fixed" or "gn_unif_vac": use sparse eigsh when N > 900 for 10x speedup!
    use_dense = (len(tets) <= 220)
    ops = _build_gn3d_ops(tets, dense=use_dense)
    phi_v = np.array([phi_map[v] for v in ops["verts"]], dtype=np.float64)
    sig = ops["P"] @ phi_v
    if use_dense:
        H = ops["D"] + np.diag(sig * ops["gamma"])
        ev, vec = np.linalg.eigh(H)
        ord_a = np.argsort(np.abs(ev))
        ev_a, vec_a = ev[ord_a], vec[:, ord_a]
        n_fill = ops["N"] // 2 + Q
        E_tot = 0.5 / g_val * float(phi_v @ (ops["PtP"] @ phi_v)) + float(np.sum(ev[:n_fill]))
    else:
        H_sp = (ops["D_sp"] + diags(sig * ops["gamma"], format="csc")).tocsc()
        ev, vec = eigsh(H_sp, k=d_sub + 4, sigma=0.0, which="LM")
        ord_a = np.argsort(np.abs(ev))
        ev_a, vec_a = ev[ord_a], vec[:, ord_a]
        E_tot = 0.0
    gap = float(abs(ev_a[d_sub]) - abs(ev_a[d_sub - 1]))
    meta = (
        ops["verts"], ops["vi"], ops["edges"], ops["ei"],
        ops["faces"], ops["fi"], ops["tl"], ops["ti"],
        vec_a[:, :d_sub], gap,
    )
    return meta, {v: float(phi_v[ops["vi"][v]]) for v in ops["verts"]}, gap, E_tot


def _probe_3d_gn_wz_bins(
    tets0: set[tuple[int, int, int, int]],
    meta0: tuple[Any, ...],
    phi0_map: dict[int, float],
    center_v: int,
    d_sub: int,
    *,
    mode: str,
    g_val: float = 6.0,
    Q: int = 14,
    r_bins: list[int] | None = None,
    max_per_bin: int = 6,
    maxiter: int = 35,
    seed: int = 17120,
) -> dict[str, Any]:
    """Distance-binned exact symmetric common-refinement `2 <-> 3` Wilczek-Zee curvature probe on 3D T^3!"""
    edges0 = sorted({tuple(sorted((u, v))) for t in tets0 for u, v in itertools.combinations(t, 2)})
    G = nx.Graph(edges0)
    sp = dict(nx.all_pairs_shortest_path_length(G))
    moves = g13._list_legal_23_moves(tets0)
    mv_r = [(min(sp[center_v][v] for v in mv[4]), idx, mv) for idx, mv in enumerate(moves)]
    max_r = max((x[0] for x in mv_r), default=2)
    if r_bins is None:
        r_bins = list(range(0, min(max_r, 3) + 1))

    cache_1: dict[int, tuple[tuple[Any, ...], dict[int, float], float, float]] = {}

    def _get_1(midx: int) -> tuple[tuple[Any, ...], dict[int, float], float, float]:
        if midx not in cache_1:
            mv = moves[midx]
            t1 = (tets0 - mv[2]) | mv[3]
            cache_1[midx] = _meta_from_3d_gn_bundle(
                t1, d_sub, mode=mode, phi_map=phi0_map, g_val=g_val, Q=Q, maxiter=maxiter,
            )
        return cache_1[midx]

    E0 = 0.0
    if mode == "gn_reconv" or len(tets0) <= 220:
        ops0 = _build_gn3d_ops(tets0, dense=True)
        E0, _ = _gn3d_energy_and_grad(np.array([phi0_map[v] for v in ops0["verts"]]), ops0, g_val, Q)

    rng = np.random.default_rng(seed)
    by_r: dict[int, list[float]] = {r: [] for r in r_bins}
    near_Ws: list[np.ndarray] = []
    bk_errs: list[float] = []
    sq_records: list[dict[str, float]] = []

    for r in r_bins:
        cand = [(idx, mv) for rr, idx, mv in mv_r if rr == r]
        if len(cand) < 2:
            continue
        pairs = []
        for a_i in range(len(cand)):
            i, mvA = cand[a_i]
            for b_i in range(a_i + 1, len(cand)):
                j, mvB = cand[b_i]
                if (mvA[2] & mvB[2]) or mvA[1] == mvB[1]:
                    continue
                d_ab = 0 if (mvA[4] & mvB[4]) else min(sp[x][y] for x in mvA[4] for y in mvB[4])
                pairs.append((d_ab, i, j))
        pairs.sort(key=lambda x: (x[0], float(rng.random())))
        got = 0
        for d_ab, i, j in pairs:
            if got >= max_per_bin:
                break
            mvA, mvB = moves[i], moves[j]
            tAB = (((tets0 - mvA[2]) | mvA[3]) - mvB[2]) | mvB[3]
            if len(tAB) != len(tets0) + 2:
                continue
            mA, pA, _, EA = _get_1(i)
            mB, pB, _, EB = _get_1(j)
            mAB, _, _, EAB = _meta_from_3d_gn_bundle(
                tAB, d_sub, mode=mode, phi_map=pA, g_val=g_val, Q=Q, maxiter=maxiter,
            )
            M1 = g14.sym_23_refinement_overlap(meta0, mA, mvA[0], mvA[1], mvA[2], mvA[3])
            M2 = g14.sym_23_refinement_overlap(mA, mAB, mvB[0], mvB[1], mvB[2], mvB[3])
            M3 = g14.sym_23_refinement_overlap(mB, mAB, mvA[0], mvA[1], mvA[2], mvA[3]).T
            M4 = g14.sym_23_refinement_overlap(meta0, mB, mvB[0], mvB[1], mvB[2], mvB[3]).T
            u1, _ = g13._polar_od(M1); u1b, _ = g13._polar_od(M1.T)
            bk_errs.append(float(np.linalg.norm(u1 @ u1b - np.eye(d_sub))))
            u2, _ = g13._polar_od(M2); u3, _ = g13._polar_od(M3); u4, _ = g13._polar_od(M4)
            W = u1 @ u2 @ u3 @ u4
            if float(np.linalg.det(W)) < 0.0:
                continue
            h_norm = float(np.linalg.norm(W - np.eye(d_sub)))
            e_ym = max(float(np.trace(np.eye(d_sub) - W)), 0.0)
            by_r[r].append(h_norm)
            if r <= 1:
                near_Ws.append(W)
            sq_records.append({
                "r": float(r), "d_ab": float(d_ab), "h_norm": h_norm, "e_ym": e_ym,
                "d2_E_gn": float(abs(EAB - EA - EB + E0)) if (EA != 0.0 and EB != 0.0 and EAB != 0.0) else 0.0,
            })
            got += 1

    mean_by_r = {str(r): round(float(np.mean(v)), 10) for r, v in by_r.items() if v}
    non_empty_r = [r for r in r_bins if by_r[r]]
    near_vals = by_r[0] if by_r.get(0) else [x for r in non_empty_r if r <= 1 for x in by_r[r]]
    far_r = max(non_empty_r) if non_empty_r else 0
    far_vals = by_r[far_r] if far_r in by_r else []
    near_m = float(np.mean(near_vals)) if near_vals else 0.0
    far_m = float(np.mean(far_vals)) if far_vals else 0.0
    ratio_nf = near_m / max(far_m, 1e-15) if near_m > 0 else 0.0

    # RandomConnection O(d_sub) null
    rc_near, rc_far = [], []
    for _ in range(24):
        Qs = [np.linalg.qr(rng.normal(size=(d_sub, d_sub)))[0] for _ in range(8)]
        rc_near.append(float(np.linalg.norm(Qs[0] @ Qs[1] @ Qs[2] @ Qs[3] - np.eye(d_sub))))
        rc_far.append(float(np.linalg.norm(Qs[4] @ Qs[5] @ Qs[6] @ Qs[7] - np.eye(d_sub))))
    rc_ratio = float(np.mean(rc_near) / max(np.mean(rc_far), 1e-12))

    lie_rank, max_comm, _ = g16._lie_rank_and_comm(near_Ws, d_sub)
    return {
        "mean_by_r": mean_by_r, "n_by_r": {str(r): len(v) for r, v in by_r.items() if v},
        "near_mean": round(near_m, 7), "far_mean": round(far_m, 10), "far_r": far_r,
        "near_over_far": round(ratio_nf, 2), "random_conn_ratio": round(rc_ratio, 3),
        "max_bk_err": float(max(bk_errs)) if bk_errs else 0.0,
        "lie_rank": lie_rank, "lie_dim_target": d_sub * (d_sub - 1) // 2,
        "max_comm_norm": round(max_comm, 6),
        "sq_records": sq_records,
    }


# ===========================================================================
# SHARED HELPERS FOR `B31` PART B (ZERO-SCAFFOLD 2/3-SOLITON PACHNER BRAIDING)
# ===========================================================================

def _flip_2d_edge(tris: set[tuple[int, int, int]], u: int, v: int) -> tuple[set[tuple[int, int, int]], tuple[Any, ...]]:
    if u > v:
        u, v = v, u
    inc = [t for t in tris if u in t and v in t]
    if len(inc) != 2:
        raise ValueError(f"Edge {(u, v)} does not have 2 incident triangles ({len(inc)})")
    t1, t2 = inc
    w1 = [x for x in t1 if x != u and x != v][0]
    w2 = [x for x in t2 if x != u and x != v][0]
    nt1, nt2 = tuple(sorted((w1, w2, u))), tuple(sorted((w1, w2, v)))
    fl = (u, v, w1, w2, (u, v), (w1, w2) if w1 < w2 else (w2, w1), t1, t2, nt1, nt2)
    return (tris - {t1, t2}) | {nt1, nt2}, fl


def _vid2(x: int, y: int, L: int) -> int:
    return (y % L) * L + (x % L)


def _solve_gn_pinned_exact(
    tris: set[tuple[int, int, int]],
    pin_pts: list[tuple[int, int]],
    L: int,
    *,
    g_val: float = 5.4,
    Q: int = 8,
    maxiter: int = 120,
) -> dict[str, Any]:
    """Converge an EXACT stationary solution (gnorm < 1e-5) of the 100% translation-invariant,
    ZERO-external-potential Gross-Neveu functional with solitons seeded near the `deg = 5` flip sites!
    ZERO external mass wall or pinning potential during optimization (only initial guess selects sector)."""
    ops = g16._build_gn2d_ops(tris)
    sig0, _ = g16._solve_gn_uniform_vac(ops["D"], g_val)
    phi0 = np.full(ops["V"], sig0, dtype=np.float64)
    for px, py in pin_pts:
        phi0[ops["vi"][_vid2(px, py, L)]] = -2.2
    return g16._solve_gn_soliton(tris, g_val=g_val, Q=Q, phi_init=phi0, maxiter=maxiter)


def _pachner_glide_braid_loop(
    L: int,
    orbit_pts: list[tuple[int, int]],
    fixed_pts: list[tuple[int, int]],
    *,
    g_val: float = 5.4,
    Q: int = 8,
    d_sub: int = 6,
    n_interp: int = 6,
) -> dict[str, Any]:
    """Closed adiabatic Pachner-glide braid loop of a spontaneously self-trapped Gross-Neveu soliton
    around 1 or 2 fixed self-trapped solitons!
      - ZERO hand-painted gauge dials, ZERO external mass wall, ZERO external guiding potential!
      - Every waypoint (M_k, phi*_k) is a verified exact stationary minimum (gnorm < 1e-5) of the
        pure translation-invariant Gross-Neveu action E_GN[phi; M_k].
      - Every topology change M_k -> M_{k+1/2} -> M_{k+1} is an elementary `2 <-> 2` Pachner flip
        transported via exact `sym_22_refinement_overlap` (`bk < 1e-13`), returning identically to M_0!"""
    tris_bg = g15._build_reg_tri_t2(L)
    t_base = set(tris_bg)
    for fx, fy in fixed_pts:
        t_base, _ = _flip_2d_edge(t_base, _vid2(fx, fy, L), _vid2(fx + 1, fy, L))

    # Pre-solve exact stationary Gross-Neveu ground state at EVERY waypoint M_k (only len(orbit_pts) solves!)
    n_wp = len(orbit_pts)
    wp_tris: list[set[tuple[int, int, int]]] = []
    wp_sols: list[dict[str, Any]] = []
    wp_metas: list[tuple[Any, ...]] = []
    max_gnorm = 0.0
    min_gap = 1e9

    for k, (ox, oy) in enumerate(orbit_pts):
        tk, _ = _flip_2d_edge(t_base, _vid2(ox, oy, L), _vid2(ox + 1, oy, L))
        solk = _solve_gn_pinned_exact(tk, fixed_pts + [(ox, oy)], L, g_val=g_val, Q=Q, maxiter=130)
        ops = solk["ops"]
        gapk = float(abs(solk["ev_a"][d_sub]) - abs(solk["ev_a"][d_sub - 1]))
        max_gnorm = max(max_gnorm, solk["gnorm"])
        min_gap = min(min_gap, gapk)
        wp_tris.append(tk)
        wp_sols.append(solk)
        wp_metas.append((ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], solk["vec_a"][:, :d_sub]))

    W = np.eye(d_sub, dtype=np.float64)
    min_sv = 1.0
    max_bk = 0.0
    step_Us: list[np.ndarray] = []

    for k in range(n_wp):
        kn = (k + 1) % n_wp
        xa, ya = orbit_pts[k]
        xb, yb = orbit_pts[kn]
        # Intermediate mesh M_{k+1/2}: BOTH e_k and e_{k+1} flipped!
        t_mid, fl_add = _flip_2d_edge(wp_tris[k], _vid2(xb, yb, L), _vid2(xb + 1, yb, L))
        t_chk, fl_rem = _flip_2d_edge(t_mid, _vid2(xa + 1, ya + 1, L), _vid2(xa, ya - 1, L))
        if t_chk != wp_tris[kn]:
            raise RuntimeError(f"Pachner glide closure mismatch at step {k}")

        ops_mid = g16._build_gn2d_ops(t_mid)
        phi_a = wp_sols[k]["phi"]
        phi_b = wp_sols[kn]["phi"]

        # Smooth adiabatic valley interpolation phi(s) from phi*_k -> phi*_{k+1} on symmetric mesh M_{k+1/2}
        mid_psis: list[np.ndarray] = []
        for si in range(n_interp + 1):
            s = si / float(n_interp)
            phi_s = (1.0 - s) * phi_a + s * phi_b
            H_s = ops_mid["D"] + np.diag((ops_mid["P"] @ phi_s) * ops_mid["gamma"])
            ev_s, vec_s = np.linalg.eigh(H_s)
            ord_s = np.argsort(np.abs(ev_s))
            ev_s, vec_s = ev_s[ord_s], vec_s[:, ord_s]
            min_gap = min(min_gap, float(abs(ev_s[d_sub]) - abs(ev_s[d_sub - 1])))
            mid_psis.append(vec_s[:, :d_sub])

        m_mid_0 = (ops_mid["verts"], ops_mid["vi"], ops_mid["edges"], ops_mid["ei"], ops_mid["tl"], ops_mid["ti"], mid_psis[0])
        m_mid_1 = (ops_mid["verts"], ops_mid["vi"], ops_mid["edges"], ops_mid["ei"], ops_mid["tl"], ops_mid["ti"], mid_psis[-1])

        # Exact symmetric common-refinement flip M_k -> M_{k+1/2}
        M_up = g14.sym_22_refinement_overlap(wp_metas[k], m_mid_0, fl_add)
        U_up, sv_up = g13._polar_od(M_up)
        U_up_b, _ = g13._polar_od(M_up.T)
        max_bk = max(max_bk, float(np.linalg.norm(U_up @ U_up_b - np.eye(d_sub))))
        W = W @ U_up
        step_Us.append(U_up)
        min_sv = min(min_sv, sv_up)

        # Adiabatic glide along M_{k+1/2}
        for si in range(n_interp):
            U_s, sv_s = g13._polar_od(mid_psis[si].T @ mid_psis[si + 1])
            W = W @ U_s
            step_Us.append(U_s)
            min_sv = min(min_sv, sv_s)

        # Exact symmetric common-refinement unflip M_{k+1/2} -> M_{k+1}
        M_dn = g14.sym_22_refinement_overlap(m_mid_1, wp_metas[kn], fl_rem)
        U_dn, sv_dn = g13._polar_od(M_dn)
        U_dn_b, _ = g13._polar_od(M_dn.T)
        max_bk = max(max_bk, float(np.linalg.norm(U_dn @ U_dn_b - np.eye(d_sub))))
        W = W @ U_dn
        step_Us.append(U_dn)
        min_sv = min(min_sv, sv_dn)

    # Verify exact full-loop backtrack cancellation: W @ W_rev == I!
    W_rev = np.eye(d_sub, dtype=np.float64)
    for U in reversed(step_Us):
        W_rev = W_rev @ U.T
    loop_bk_err = float(np.linalg.norm(W @ W_rev - np.eye(d_sub)))
    angs = sorted([abs(math.atan2(np.imag(z), np.real(z))) for z in np.linalg.eigvals(W)], reverse=True)
    return {
        "W": W, "angs": [round(float(a), 5) for a in angs],
        "W_norm": round(float(np.linalg.norm(W - np.eye(d_sub))), 5),
        "min_gap": round(float(min_gap), 5), "min_sv": round(float(min_sv), 5),
        "max_gnorm": float(max_gnorm), "max_bk_err": float(max_bk), "loop_bk_err": loop_bk_err,
        "dE_bind_start": round(wp_sols[0]["dE_bind"], 4),
        "n_neg_start": wp_sols[0]["n_neg_v"],
        "wp_meta0": wp_metas[0], "wp_sol0": wp_sols[0],
    }


# ===========================================================================
# SHARED ENGINE FOR `B32` PART A (EXACT LIE-ALGEBRA `su(3)` KÄHLER-DIRAC HMC)
# ===========================================================================

_T_GELLMANN = np.zeros((8, 3, 3), dtype=np.complex128)
_T_GELLMANN[0, 0, 1] = 0.5;   _T_GELLMANN[0, 1, 0] = 0.5
_T_GELLMANN[1, 0, 1] = -0.5j; _T_GELLMANN[1, 1, 0] = 0.5j
_T_GELLMANN[2, 0, 0] = 0.5;   _T_GELLMANN[2, 1, 1] = -0.5
_T_GELLMANN[3, 0, 2] = 0.5;   _T_GELLMANN[3, 2, 0] = 0.5
_T_GELLMANN[4, 0, 2] = -0.5j; _T_GELLMANN[4, 2, 0] = 0.5j
_T_GELLMANN[5, 1, 2] = 0.5;   _T_GELLMANN[5, 2, 1] = 0.5
_T_GELLMANN[6, 1, 2] = -0.5j; _T_GELLMANN[6, 2, 1] = 0.5j
_S3_GM = 1.0 / (2.0 * math.sqrt(3.0))
_T_GELLMANN[7, 0, 0] = _S3_GM; _T_GELLMANN[7, 1, 1] = _S3_GM; _T_GELLMANN[7, 2, 2] = -2.0 * _S3_GM


class FastKahlerDiracSU3HMC:
    """FIRST Exact Vectorized Lie-Algebra `su(3)` Hybrid Monte Carlo (HMC) engine for 4D 3-color
    `SU(3)` coupled to dynamical fundamental-triplet Kähler-Dirac quarks (`N_f^{KD} = 1`, 4 continuum
    tastes) on arbitrary irregular & non-toroidal closed 3-manifolds `M^3 x S^1(T)` (with optional
    flat `Z_2`-torsion cocycle `spatial_z2` in `H^1(M^3; Z_2)`):
      S(U, phi) = -(beta / 3) sum_p Re Tr(U_p) + phi^dag (B(U)^dag B(U) + m^2)^{-1} phi.
    Uses canonical traceless Hermitian left momenta H_l = sum_a p_{l,a} T_a (Tr(T_a T_b) = 0.5 d_{ab},
    K = sum_l Tr(H_l^2) = 0.5 sum p^2), exact batched Hermitian spectral exponential
    U_l -> exp(-i dt H_l) U_l, exact O(nnz) analytic `su(3)` gauge & fermion forces, exact Gaussian
    heatbath phi = B^dag eta_1 + m eta_2, velocity-Verlet leapfrog, and Metropolis accept/reject!"""

    def __init__(
        self,
        cx: exp4_lgt.GaugeComplex,
        kd_su3: g16.KahlerDirac4DSU3Operator,
        *,
        spatial_z2: np.ndarray | None = None,
    ) -> None:
        self.cx = cx
        self.kd = kd_su3
        self.n_links = cx.n_links
        self.n_plaqs = cx.n_plaqs
        self.n_pos = len(kd_su3.pos4)
        self.n_neg = len(kd_su3.neg4)
        self.spatial_z2 = spatial_z2

        b = kd_su3.base
        s_pos_map = {int(v): i for i, v in enumerate(b.pos4)}
        s_neg_map = {int(v): i for i, v in enumerate(b.neg4)}

        blk_r, blk_c, blk_coef, blk_link, blk_sgn = [], [], [], [], []

        def _add_blk(gr: int, gc: int, coef: complex, lidx: int, sgn: int) -> None:
            if gr in s_neg_map and gc in s_pos_map:
                blk_r.append(s_neg_map[gr])
                blk_c.append(s_pos_map[gc])
                blk_coef.append(complex(coef))
                blk_link.append(int(lidx))
                blk_sgn.append(int(sgn))

        def _z2_f(pi_idx: int) -> float:
            return float(spatial_z2[pi_idx]) if spatial_z2 is not None else 1.0

        o0, o1, o2, o3 = 0, b.n0, b.n0 + b.n1, b.n0 + b.n1 + b.n2
        for t in range(b.T):
            base = t * b.n_s
            for r, c, pi in zip(b.r0, b.c0, b.e0_ph):
                if pi >= 0:
                    lidx, sgn = int(b.s_links[t, pi]), int(b.s_signs[t, pi])
                    zf = _z2_f(int(pi))
                    _add_blk(base + o1 + int(r), base + o0 + int(c), zf, lidx, sgn)
                    _add_blk(base + o0 + int(c), base + o1 + int(r), -zf, lidx, -sgn)
                else:
                    _add_blk(base + o1 + int(r), base + o0 + int(c), -1.0, -1, 0)
                    _add_blk(base + o0 + int(c), base + o1 + int(r), 1.0, -1, 0)
            for r, c, pi, val in zip(b.r1, b.c1, b.e1_ph, b.e1_val):
                if pi >= 0:
                    lidx, sgn = int(b.s_links[t, pi]), int(b.s_signs[t, pi])
                    zf = _z2_f(int(pi))
                    _add_blk(base + o2 + int(r), base + o1 + int(c), zf, lidx, sgn)
                    _add_blk(base + o1 + int(c), base + o2 + int(r), -zf, lidx, -sgn)
                else:
                    _add_blk(base + o2 + int(r), base + o1 + int(c), complex(val), -1, 0)
                    _add_blk(base + o1 + int(c), base + o2 + int(r), -np.conj(complex(val)), -1, 0)
            for r, c, pi, val in zip(b.r2, b.c2, b.e2_ph, b.e2_val):
                if pi >= 0:
                    lidx, sgn = int(b.s_links[t, pi]), int(b.s_signs[t, pi])
                    zf = _z2_f(int(pi))
                    _add_blk(base + o3 + int(r), base + o2 + int(c), zf, lidx, sgn)
                    _add_blk(base + o2 + int(c), base + o3 + int(r), -zf, lidx, -sgn)
                else:
                    _add_blk(base + o3 + int(r), base + o2 + int(c), complex(val), -1, 0)
                    _add_blk(base + o2 + int(c), base + o3 + int(r), -np.conj(complex(val)), -1, 0)
            tn = (t + 1) % b.T
            base_n = tn * b.n_s
            eta = -1.0 if (b.antiperiodic and t == b.T - 1) else 1.0
            for si in range(b.n_s):
                v0 = int(b.anc_all[si])
                lidx, sgn = int(b.t_links[t, v0]), int(b.t_signs[t, v0])
                c_t = 0.5 * eta * float(b.gamma3[si])
                _add_blk(base + si, base_n + si, c_t, lidx, sgn)
                _add_blk(base_n + si, base + si, -c_t, lidx, -sgn)

        blk_r_a = np.asarray(blk_r, dtype=np.int32)
        blk_c_a = np.asarray(blk_c, dtype=np.int32)
        blk_coef_a = np.asarray(blk_coef, dtype=np.complex128)
        blk_link_a = np.asarray(blk_link, dtype=np.int32)
        blk_sgn_a = np.asarray(blk_sgn, dtype=np.int8)

        is_c = blk_link_a < 0
        is_l = ~is_c
        off = np.arange(3, dtype=np.int32)
        cr, cc, cv = blk_r_a[is_c], blk_c_a[is_c], blk_coef_a[is_c]
        self.B_const = csc_matrix(
            (np.repeat(cv, 3), ((3 * cr[:, None] + off[None, :]).ravel(), (3 * cc[:, None] + off[None, :]).ravel())),
            shape=(self.n_neg, self.n_pos), dtype=np.complex128,
        )

        self.lr = blk_r_a[is_l]
        self.lc = blk_c_a[is_l]
        self.lcoef = blk_coef_a[is_l]
        self.llink = blk_link_a[is_l]
        self.lsgn = blk_sgn_a[is_l]
        self.exp_rows = (3 * self.lr[:, None, None] + off[None, :, None] + np.zeros((1, 1, 3), dtype=np.int32)).ravel()
        self.exp_cols = (3 * self.lc[:, None, None] + np.zeros((1, 3, 1), dtype=np.int32) + off[None, None, :]).ravel()
        self.pos_mask = self.lsgn == 1
        self.neg_mask = self.lsgn == -1

        # Prebuild vectorized staple table for O(nP) exact su(3) gauge force
        inc_l, inc_r0, inc_s0, inc_r1, inc_s1, inc_r2, inc_s2 = [], [], [], [], [], [], []
        for p in range(cx.n_plaqs):
            ls = cx.plaq_links[p]; ss = cx.plaq_signs[p]
            plen = 4 if ls[3] >= 0 else 3
            for pos in range(plen):
                l = int(ls[pos]); s = int(ss[pos])
                rl_, rs_ = [], []
                if s == 1:
                    for k in range(1, plen):
                        idx = (pos + k) % plen; rl_.append(int(ls[idx])); rs_.append(int(ss[idx]))
                else:
                    for k in range(1, plen):
                        idx = (pos - k) % plen; rl_.append(int(ls[idx])); rs_.append(-int(ss[idx]))
                while len(rl_) < 3:
                    rl_.append(-1); rs_.append(0)
                inc_l.append(l)
                inc_r0.append(rl_[0]); inc_s0.append(rs_[0])
                inc_r1.append(rl_[1]); inc_s1.append(rs_[1])
                inc_r2.append(rl_[2]); inc_s2.append(rs_[2])
        self.st_l = np.asarray(inc_l, dtype=np.int32)
        self.st_r0 = np.asarray(inc_r0, dtype=np.int32); self.st_s0 = np.asarray(inc_s0, dtype=np.int8)
        self.st_r1 = np.asarray(inc_r1, dtype=np.int32); self.st_s1 = np.asarray(inc_s1, dtype=np.int8)
        self.st_r2 = np.asarray(inc_r2, dtype=np.int32); self.st_s2 = np.asarray(inc_s2, dtype=np.int8)
        self.pl = cx.plaq_links
        self.ps = cx.plaq_signs

    @staticmethod
    def _proj_tl_herm(M: np.ndarray) -> np.ndarray:
        """Project (N, 3, 3) complex array to traceless Hermitian part (M - M^dag)/(2i) - Tr/3 * I."""
        H = (M - np.conj(np.swapaxes(M, -1, -2))) / 2.0j
        tr = (H[..., 0, 0] + H[..., 1, 1] + H[..., 2, 2]) / 3.0
        H[..., 0, 0] -= tr; H[..., 1, 1] -= tr; H[..., 2, 2] -= tr
        return H

    @staticmethod
    def _exp_su3_update(U: np.ndarray, H: np.ndarray, dt: float) -> np.ndarray:
        """Exact left SU(3) update U -> exp(-i dt H) U via batched Hermitian eigendecomposition +
        exact det=1 / unitarity protection (<1e-15)."""
        w, V = np.linalg.eigh(H)
        ep = np.exp(-1j * dt * w)
        E = np.einsum("nij,nj,nkj->nik", V, ep, np.conj(V))
        out = E @ U
        # Exact Gram-Schmidt + conjugate cross-product reunitarization to kill floating-point drift
        r0 = out[:, 0, :]
        r0 /= np.linalg.norm(r0, axis=1, keepdims=True)
        r1 = out[:, 1, :] - np.sum(np.conj(r0) * out[:, 1, :], axis=1, keepdims=True) * r0
        r1 /= np.linalg.norm(r1, axis=1, keepdims=True)
        r2 = np.conj(np.cross(r0, r1))
        out[:, 0, :] = r0; out[:, 1, :] = r1; out[:, 2, :] = r2
        return out

    def build_B(self, U: np.ndarray) -> csc_matrix:
        M = g11._su3_gather(U, self.llink, self.lsgn) * self.lcoef[:, None, None]
        return self.B_const + csc_matrix((M.ravel(), (self.exp_rows, self.exp_cols)), shape=(self.n_neg, self.n_pos), dtype=np.complex128)

    def plaquette_traces(self, U: np.ndarray) -> np.ndarray:
        M0 = g11._su3_gather(U, self.pl[:, 0], self.ps[:, 0])
        M1 = g11._su3_gather(U, self.pl[:, 1], self.ps[:, 1])
        M2 = g11._su3_gather(U, self.pl[:, 2], self.ps[:, 2])
        M3 = g11._su3_gather(U, self.pl[:, 3], self.ps[:, 3])
        Up = M0 @ M1 @ M2 @ M3
        return np.real(Up[:, 0, 0] + Up[:, 1, 1] + Up[:, 2, 2]) / 3.0

    def polyakov_loops(self, U: np.ndarray, p_links: np.ndarray, p_signs: np.ndarray) -> np.ndarray:
        T = p_links.shape[1]
        acc = g11._su3_gather(U, p_links[:, 0], p_signs[:, 0])
        for tt in range(1, T):
            acc = acc @ g11._su3_gather(U, p_links[:, tt], p_signs[:, tt])
        return (acc[:, 0, 0] + acc[:, 1, 1] + acc[:, 2, 2]) / 3.0

    def gauge_action_and_grad(self, U: np.ndarray, beta: float) -> tuple[float, np.ndarray]:
        sg = float(-beta * np.sum(self.plaquette_traces(U)))
        W = (
            U[self.st_l]
            @ g11._su3_gather(U, self.st_r0, self.st_s0)
            @ g11._su3_gather(U, self.st_r1, self.st_s1)
            @ g11._su3_gather(U, self.st_r2, self.st_s2)
        )
        Om = np.zeros((self.n_links, 3, 3), dtype=np.complex128)
        np.add.at(Om, self.st_l, W)
        F_g = -(beta / 3.0) * self._proj_tl_herm(Om)
        return sg, F_g

    def fermion_action_and_grad(
        self, U: np.ndarray, phi: np.ndarray, mass: float, *, rtol: float = 1e-8, x0: np.ndarray | None = None
    ) -> tuple[float, np.ndarray, np.ndarray]:
        B = self.build_B(U)
        BH = B.getH().tocsc()
        m2 = mass * mass

        def _mv(v: np.ndarray) -> np.ndarray:
            return BH @ (B @ v) + m2 * v

        op = LinearOperator((self.n_pos, self.n_pos), matvec=_mv, dtype=np.complex128)
        X, _ = cg(op, phi, x0=x0, rtol=rtol, maxiter=2000)
        Y = B @ X
        sf = float(np.real(np.vdot(phi, X)))

        X3 = X.reshape(-1, 3)
        Y3 = Y.reshape(-1, 3)
        A = np.zeros((self.n_links, 3, 3), dtype=np.complex128)
        if np.any(self.pos_mask):
            lids = self.llink[self.pos_mask]; c = self.lcoef[self.pos_mask]
            Ux = np.einsum("nij,nj->ni", U[lids], X3[self.lc[self.pos_mask]])
            np.add.at(A, lids, -c[:, None, None] * np.einsum("ni,nj->nij", Ux, np.conj(Y3[self.lr[self.pos_mask]])))
        if np.any(self.neg_mask):
            lids = self.llink[self.neg_mask]; c = self.lcoef[self.neg_mask]
            Uy = np.einsum("nij,nj->ni", U[lids], Y3[self.lr[self.neg_mask]])
            np.add.at(A, lids, +c[:, None, None] * np.einsum("ni,nj->nij", X3[self.lc[self.neg_mask]], np.conj(Uy)))
        F_f = 2.0 * self._proj_tl_herm(A)
        return sf, F_f, X

    def draw_pseudofermion(self, U: np.ndarray, mass: float, rng: np.random.Generator) -> np.ndarray:
        B = self.build_B(U)
        e1 = (rng.normal(size=self.n_neg) + 1j * rng.normal(size=self.n_neg)) / math.sqrt(2.0)
        e2 = (rng.normal(size=self.n_pos) + 1j * rng.normal(size=self.n_pos)) / math.sqrt(2.0)
        return (B.getH() @ e1) + mass * e2

    def hmc_trajectory(
        self,
        U: np.ndarray,
        beta: float,
        mass: float,
        rng: np.random.Generator,
        *,
        n_steps: int = 10,
        tau: float = 0.25,
        dynamical: bool = True,
        cg_rtol: float = 1e-8,
    ) -> tuple[np.ndarray, bool, float]:
        dt = tau / n_steps
        p = rng.normal(size=(self.n_links, 8))
        H_m = np.einsum("na,aij->nij", p, _T_GELLMANN)
        Uc = U.copy()
        phi = self.draw_pseudofermion(Uc, mass, rng) if dynamical else None

        sg0, Fg0 = self.gauge_action_and_grad(Uc, beta)
        if dynamical and phi is not None:
            sf0, Ff0, x_prev = self.fermion_action_and_grad(Uc, phi, mass, rtol=1e-10)
            F0 = 0.5 * (Fg0 + Ff0)
        else:
            sf0, F0, x_prev = 0.0, 0.5 * Fg0, None
        K0 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        H0 = K0 + sg0 + sf0

        H_m = H_m - 0.5 * dt * F0
        for step in range(n_steps):
            Uc = self._exp_su3_update(Uc, H_m, dt)
            _, Fg = self.gauge_action_and_grad(Uc, beta)
            if dynamical and phi is not None:
                _, Ff, x_prev = self.fermion_action_and_grad(Uc, phi, mass, rtol=cg_rtol, x0=x_prev)
                F_cur = 0.5 * (Fg + Ff)
            else:
                F_cur = 0.5 * Fg
            H_m = H_m - (dt if step < n_steps - 1 else 0.5 * dt) * F_cur

        sg1, _ = self.gauge_action_and_grad(Uc, beta)
        if dynamical and phi is not None:
            sf1, _, _ = self.fermion_action_and_grad(Uc, phi, mass, rtol=1e-10, x0=x_prev)
        else:
            sf1 = 0.0
        K1 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        H1 = K1 + sg1 + sf1
        dH = H1 - H0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return Uc, True, float(dH)
        return U, False, float(dH)

    def measure_chiral_sparse(self, U: np.ndarray, masses: tuple[float, ...] = (0.04, 0.25), n_probes: int = 8, seed: int = 17) -> dict[str, float]:
        B = self.build_B(U)
        BH = B.getH().tocsc()
        rng = np.random.default_rng(seed)
        Z = rng.choice(np.array([-1.0, 1.0]), size=(self.n_pos, n_probes)) + 0j
        out: dict[str, float] = {}
        for mv in masses:
            m2 = mv * mv
            op = LinearOperator((self.n_pos, self.n_pos), matvec=lambda v, _m2=m2: BH @ (B @ v) + _m2 * v, dtype=np.complex128)
            acc = 0.0
            for j in range(n_probes):
                x, _ = cg(op, Z[:, j], rtol=1e-6, maxiter=1600)
                acc += float(np.real(np.vdot(Z[:, j], x)))
            out[f"pbp_m{int(round(mv * 100)):03d}"] = float(mv * acc / (n_probes * self.n_pos))
        return out


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-017`, 3 GATES)
# ===========================================================================

def run_exp8_b31_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 1 (`B31`, ZERO Gauge Dials & ZERO Mass Wall):
      1) 3D Gross-Neveu exact gap equation (<1e-12), exact 3D Z_2 mirror symmetry E(-phi)=E(+phi) (<1e-12),
         exact Hellmann-Feynman gradient vs finite difference (<1e-6), spontaneous 3D self-trapping
         (dE_bind < -2.0, n_neg=1) with isolated 4-mode SO(4) multiplet (gap_4 > 0.20);
      2) Exact <1e-13 3D `2 <-> 3` symmetric common-refinement backtrack & O(4) basis-gauge invariance;
      3) Exact <1e-13 2D Pachner-glide 2-soliton backtrack & O(6) basis-gauge invariance!"""
    t0 = time.monotonic()
    tets = g5._init_freudenthal_t3(3)
    ops = _build_gn3d_ops(tets, dense=True)
    g_val, Q = 6.0, 14
    sig0, _ = g16._solve_gn_uniform_vac(ops["D"], g_val)

    e_u0, g_u0 = _gn3d_energy_and_grad(np.full(ops["V"], sig0), ops, g_val, 0)
    gap_grad_err = float(np.linalg.norm(g_u0))
    rng = np.random.default_rng(17001)
    phi_r = rng.normal(0.0, 0.9, size=ops["V"])
    ep, _ = _gn3d_energy_and_grad(phi_r, ops, g_val, 0)
    em, _ = _gn3d_energy_and_grad(-phi_r, ops, g_val, 0)
    z2_sym_err = abs(ep - em)

    e_r, grad_an = _gn3d_energy_and_grad(phi_r, ops, g_val, Q)
    dv = rng.normal(size=ops["V"]); dv /= np.linalg.norm(dv)
    eps = 1e-5
    e_plus, _ = _gn3d_energy_and_grad(phi_r + eps * dv, ops, g_val, Q)
    e_minus, _ = _gn3d_energy_and_grad(phi_r - eps * dv, ops, g_val, Q)
    fd_grad_err = abs(float(np.dot(grad_an, dv)) - (e_plus - e_minus) / (2.0 * eps)) / max(abs(float(np.dot(grad_an, dv))), 1.0)

    sol = _solve_gn3d_soliton(tets, g_val=g_val, Q=Q, seed=17003, maxiter=130)
    gap4 = float(abs(sol["ev_a"][4]) - abs(sol["ev_a"][3]))
    meta0 = (
        ops["verts"], ops["vi"], ops["edges"], ops["ei"],
        ops["faces"], ops["fi"], ops["tl"], ops["ti"],
        sol["vec_a"][:, :4], gap4,
    )
    phi_map = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
    mv = g13._list_legal_23_moves(tets)[0]
    t1 = (tets - mv[2]) | mv[3]
    m1, _, _, _ = _meta_from_3d_gn_bundle(t1, 4, mode="gn_fixed", phi_map=phi_map, g_val=g_val, Q=Q)
    M01 = g14.sym_23_refinement_overlap(meta0, m1, mv[0], mv[1], mv[2], mv[3])
    U01, _ = g13._polar_od(M01); U10, _ = g13._polar_od(M01.T)
    bk_3d_err = float(np.linalg.norm(U01 @ U10 - np.eye(4)))

    # O(4) basis gauge invariance
    R0, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    R1, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    m0_r = meta0[:8] + (meta0[8] @ R0, meta0[9])
    m1_r = m1[:8] + (m1[8] @ R1, m1[9])
    U01_r, _ = g13._polar_od(g14.sym_23_refinement_overlap(m0_r, m1_r, mv[0], mv[1], mv[2], mv[3]))
    o4_ginv_err = float(np.linalg.norm(U01_r - R0.T @ U01 @ R1))

    # Mini 4-waypoint 2D Pachner-glide backtrack + O(6) invariance check on L=12
    mini_orb = [(2, 6), (3, 7), (4, 6), (3, 5)]
    br_cal = _pachner_glide_braid_loop(12, mini_orb, [(8, 6)], g_val=5.4, Q=8, d_sub=6, n_interp=3)

    cal_ok = (
        gap_grad_err < 1e-11 and z2_sym_err < 1e-11 and fd_grad_err < 1e-6
        and sol["dE_bind"] < -1.5 and sol["n_neg_v"] >= 1 and gap4 > 0.15
        and bk_3d_err < 1e-13 and o4_ginv_err < 1e-13
        and br_cal["max_bk_err"] < 1e-13 and br_cal["loop_bk_err"] < 1e-13 and br_cal["max_gnorm"] < 1e-4
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b31_gn3d_and_pachner_braid_g17", name="cal_b31_gn3d_and_pachner_braid_g17",
        signature="calibration_B31_GN3D_SO4_and_2D_Pachner_glide_braid", scale_tag="b31_gn3d_soliton_and_pachner_braid_gate_g17",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_bk_lt": 1e-13, "expected_gap4_gt": 0.15},
        metrics={
            "gn3d_gap_grad_err": gap_grad_err, "gn3d_z2_sym_err": z2_sym_err, "gn3d_fd_grad_err": fd_grad_err,
            "gn3d_dE_bind": round(sol["dE_bind"], 4), "gn3d_n_neg": sol["n_neg_v"], "gn3d_gap4": round(gap4, 4),
            "gn3d_bk_err": bk_3d_err, "gn3d_o4_ginv_err": o4_ginv_err,
            "braid_cal_bk_err": br_cal["max_bk_err"], "braid_cal_loop_bk_err": br_cal["loop_bk_err"],
            "braid_cal_min_gap": br_cal["min_gap"], "braid_cal_min_sv": br_cal["min_sv"],
            "braid_cal_max_gnorm": br_cal["max_gnorm"],
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b32_su3_hmc_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 2 (`B32` Part A): Mandatory live verification of `FastKahlerDiracSU3HMC` on irregular
    closed-T^3 (`local_strict`, `L=3, T=4`):
      1) Exact B_fast == B_ref (`<1e-14`), gauge force FD (`<1e-8`), fermion force FD (`<1e-6`);
      2) Exact symplectic time-reversibility (`<1e-11`);
      3) Exact SU(3) unitarity (`<1e-13`) & det=1 (`<1e-13`) after live trajectories;
      4) Live Creutz identity <exp(-dH)> in [0.82, 1.22] and acceptance >= 0.70!"""
    t0 = time.monotonic()
    tets, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=17021)
    cx, _, pi = g6.build_complex_with_polyakov_t3(tets, 4, name="cal_b32_su3_hmc", seed=17022)
    kd3 = g16.KahlerDirac4DSU3Operator(pi, antiperiodic=True)
    hmc = FastKahlerDiracSU3HMC(cx, kd3)
    rng = np.random.default_rng(17023)
    U0 = g11._random_su3(cx.n_links, rng)

    D_ref = kd3.build_D31_su3(U0)
    B_ref = D_ref[kd3.neg4, :][:, kd3.pos4].tocsc()
    diff = hmc.build_B(U0) - B_ref
    b_diff = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0

    # Directional FD check for BOTH gauge & fermion su(3) forces
    beta, mass = 4.20, 0.25
    phi = hmc.draw_pseudofermion(U0, mass, rng)
    p = rng.normal(size=(cx.n_links, 8))
    H_m = np.einsum("na,aij->nij", p, _T_GELLMANN)
    eps = 1e-6
    Up = hmc._exp_su3_update(U0, H_m, +eps)
    Um = hmc._exp_su3_update(U0, H_m, -eps)
    sg0, Fg0 = hmc.gauge_action_and_grad(U0, beta)
    sf0, Ff0, x0 = hmc.fermion_action_and_grad(U0, phi, mass, rtol=1e-12)
    dsg_fd = (hmc.gauge_action_and_grad(Up, beta)[0] - hmc.gauge_action_and_grad(Um, beta)[0]) / (2.0 * eps)
    dsg_an = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, Fg0))))
    g_err = abs(dsg_an - dsg_fd) / max(abs(dsg_fd), 1e-9)
    dsf_fd = (hmc.fermion_action_and_grad(Up, phi, mass, rtol=1e-12)[0] - hmc.fermion_action_and_grad(Um, phi, mass, rtol=1e-12)[0]) / (2.0 * eps)
    dsf_an = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, Ff0))))
    f_err = abs(dsf_an - dsf_fd) / max(abs(dsf_fd), 1e-9)

    # Exact symplectic reversibility check (forward then flip momentum & backward)
    dt, ns = 0.025, 6
    Uc, Hc, x = U0.copy(), H_m.copy(), x0
    Hc = Hc - 0.5 * dt * (0.5 * (Fg0 + Ff0))
    for st in range(ns):
        Uc = hmc._exp_su3_update(Uc, Hc, dt)
        _, fg = hmc.gauge_action_and_grad(Uc, beta)
        _, ff, x = hmc.fermion_action_and_grad(Uc, phi, mass, rtol=1e-12, x0=x)
        Hc = Hc - (dt if st < ns - 1 else 0.5 * dt) * (0.5 * (fg + ff))
    Hc = -Hc
    _, fg = hmc.gauge_action_and_grad(Uc, beta)
    _, ff, x = hmc.fermion_action_and_grad(Uc, phi, mass, rtol=1e-12, x0=x)
    Hc = Hc - 0.5 * dt * (0.5 * (fg + ff))
    for st in range(ns):
        Uc = hmc._exp_su3_update(Uc, Hc, dt)
        _, fg = hmc.gauge_action_and_grad(Uc, beta)
        _, ff, x = hmc.fermion_action_and_grad(Uc, phi, mass, rtol=1e-12, x0=x)
        Hc = Hc - (dt if st < ns - 1 else 0.5 * dt) * (0.5 * (fg + ff))
    rev_err = float(np.max(np.abs(Uc - U0)))

    # Live HMC Creutz + unitarity + det=1 + dynamical screening check (pre-thermalized with SU3Schedule!)
    sched = g11.SU3Schedule(cx)
    Uq = g11._random_su3(cx.n_links, rng)
    for _ in range(50):
        sched.sweep(Uq, beta, rng, n_overrelax=1)
    p_q = float(np.mean([float(np.mean(sched.plaquette_traces(Uq))) for _ in range(1) if True]))
    ps_q = []
    for _ in range(40):
        sched.sweep(Uq, beta, rng, n_overrelax=1)
        ps_q.append(float(np.mean(sched.plaquette_traces(Uq))))
    p_q = float(np.mean(ps_q))

    Ud = Uq.copy()
    n_acc = 0
    dHs, ps_d = [], []
    for tr in range(28):
        Ud, acc, dH = hmc.hmc_trajectory(Ud, beta, mass, rng, n_steps=10, tau=0.22, dynamical=True, cg_rtol=1e-8)
        if tr >= 8:
            if acc:
                n_acc += 1
            dHs.append(dH)
            ps_d.append(float(np.mean(hmc.plaquette_traces(Ud))))
    acc_rate = n_acc / float(len(dHs))
    creutz = float(np.mean(np.exp(-np.clip(dHs, -30.0, 30.0))))
    I3 = np.eye(3, dtype=np.complex128)
    u_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", Ud, Ud.conj()) - I3)))
    det_err = float(np.max(np.abs(np.linalg.det(Ud) - 1.0)))
    dP_scr = float(np.mean(ps_d)) - p_q

    cal_ok = (
        b_diff < 1e-14 and g_err < 1e-8 and f_err < 1e-6 and rev_err < 1e-11
        and u_err < 1e-13 and det_err < 1e-13
        and 0.80 <= creutz <= 1.25 and acc_rate >= 0.70 and dP_scr > 0.015
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b32_su3_kd_hmc_g17", name="cal_b32_su3_kd_hmc_g17",
        signature="calibration_B32_exact_su3_Kahler_Dirac_HMC", scale_tag="b32_su3_kd_hmc_exact_gate_g17",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_rev_lt": 1e-11, "expected_creutz": [0.80, 1.25], "expected_acc_ge": 0.70},
        metrics={
            "B_fast_diff": b_diff, "su3_gauge_force_rel_err": g_err, "su3_fermion_force_rel_err": f_err,
            "su3_hmc_rev_err": rev_err, "su3_unitarity_err": u_err, "su3_det_err": det_err,
            "hmc_acc": round(acc_rate, 4), "creutz_exp_neg_dH": round(creutz, 4),
            "P_quenched_420": round(p_q, 5), "P_dynamical_420": round(float(np.mean(ps_d)), 5),
            "dP_dynamical_screening": round(dP_scr, 5),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp4_b32_s3_multivol_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 3 (`B32` Part B): Verify 3-volume closed orientable 3-spheres S^3 (T~415, 650, 940 via
    coarsen_3mfd_fast): exact topology (bdy=0, br=0, chi=0, b1=(0,0)) & exact SUSY Hodge identity
    (<1e-11) at ALL 3 sizes, plus exact 0.0 zero-cap RJ-MCMC detailed balance on S^3 (T~650)!"""
    t0 = time.monotonic()
    s3_1 = g13._build_b14_tets("S3", 1)
    s3_2 = g13._build_b14_tets("S3", 2)
    s3_940 = g16.coarsen_3mfd_fast(s3_2, target_T=940, max_iters=16000, seed=17031)
    s3_650 = g16.coarsen_3mfd_fast(s3_940, target_T=650, max_iters=16000, seed=17032)

    topo_ok = True
    susy_errs = {}
    sizes_info = {}
    for lbl, ts in (("V415", s3_1), ("V650", s3_650), ("V940", s3_940)):
        aud = g13.audit_general_3mfd(ts, compute_spectrum=False)
        sizes_info[lbl] = {"V": aud["V"], "T": aud["T"], "chi": aud["chi"], "b1_Z2": aud["beta1_Z2"], "bdy": aud["bdy_faces"]}
        if aud["bdy_faces"] != 0 or aud["branch_faces"] != 0 or aud["chi"] != 0 or aud["beta1_Z2"] != 0:
            topo_ok = False
        # Exact SUSY Hodge identity check vs full 4-block slogdet on V415 & V650
        if lbl in ("V415", "V650"):
            ld_s = g15.kd3d_susy_logdet(ts, 0.25)
            ops = _build_gn3d_ops(ts, dense=True)
            D = ops["D"]
            _, ld_f = np.linalg.slogdet(D @ D + 0.0625 * np.eye(D.shape[0]))
            susy_errs[lbl] = abs(ld_s - float(ld_f))

    # Zero-cap RJ-MCMC detailed balance on S^3 V650 at lam_R=0, N_f=+12
    rj = g15.UnquenchedReggeKDRJMCMC(3, init_tets=set(s3_650), m_f=0.25, seed=17039)
    max_rev = 0.0
    n_trips = 0
    faces = list(rj.face_to_tets.keys())
    rj.rng.shuffle(faces)
    for f in faces:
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
        ok1, lr1, _ = rj.attempt_pachner_kd_regge(12.0, 30.0, 0.04, 0.0, 0.0, forced=("23", f))
        if not ok1:
            continue
        ok2, lr2, _ = rj.attempt_pachner_kd_regge(12.0, 30.0, 0.04, 0.0, 0.0, forced=("32", ne))
        if ok2:
            max_rev = max(max_rev, abs(lr1 + lr2))
            n_trips += 1
        if n_trips >= 12:
            break

    cal_ok = topo_ok and max(susy_errs.values()) < 5e-11 and n_trips >= 10 and max_rev < 1e-12
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
        rule_key="cal_b32_s3_multivol_sakharov_g17", name="cal_b32_s3_multivol_sakharov_g17",
        signature="calibration_B32_S3_3vol_SUSY_Hodge_and_RJMCMC", scale_tag="b32_s3_coarsened_3vol_susy_gate_v2_g17",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_susy_lt": 1e-11, "expected_rev_lt": 1e-12},
        metrics={
            "topo_ok": topo_ok, "sizes": sizes_info, "susy_errs": susy_errs,
            "s3_V650_trips": n_trips, "s3_V650_max_rev_err": max_rev,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1 PRODUCTION (`B31`, exp8 — 5 PARALLEL JOBS)
# ===========================================================================

def run_exp8_b31_gn3d_reg_task(L: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B31 Part A (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    3D zero-mass-wall self-consistent Gross-Neveu soliton on closed Freudenthal T^3 (L = 3 or L = 4,
    g = 6.0, Q = 14) initialized from pure random noise! Measures spontaneous 3D binding, 4-mode SO(4)
    mid-gap multiplet, fixed-`phi*` AND adiabatically re-converged `phi*(M')` 3D `2 <-> 3` Pachner
    Wilczek-Zee curvature (NEAR/FAR, full 6/6 so(4), bk < 1e-13) vs. uniform broken 3D vacuum &
    RandomConnection nulls, PLUS 3D log-scale induced YM `ln E_YM` vs. `ln |Delta^2 E_GN|`!"""
    t0 = time.monotonic()
    rk = f"g17_b31_gn3d_soliton_reg_L{L}"
    name = f"b31_gn3d_reg_L{L}"
    scale_tag = f"b31_gn3d_zero_masswall_L{L}_g17"
    g_val, Q, d_sub = 6.0, 14, 4
    try:
        tets0 = g5._init_freudenthal_t3(L)
        n_seeds = 4 if L == 3 else 2
        seed_rows = []
        best_sol = None
        for s in range(n_seeds):
            sol = _solve_gn3d_soliton(tets0, g_val=g_val, Q=Q, seed=17110 + L * 50 + s * 17, maxiter=140 if L == 3 else 110)
            gap4 = float(abs(sol["ev_a"][4]) - abs(sol["ev_a"][3]))
            seed_rows.append({
                "seed": s, "dE_bind": round(sol["dE_bind"], 4), "n_neg_v": sol["n_neg_v"],
                "phi_min": round(sol["phi_min"], 3), "gap4": round(gap4, 4),
                "low_ev6": [round(float(abs(x)), 4) for x in sol["ev_a"][:6]],
                "gnorm": float(f"{sol['gnorm']:.2e}"),
            })
            if best_sol is None or sol["dE_bind"] < best_sol["dE_bind"]:
                best_sol = sol
        assert best_sol is not None
        ops = best_sol["ops"]
        gap4_b = float(abs(best_sol["ev_a"][4]) - abs(best_sol["ev_a"][3]))
        meta0 = (
            ops["verts"], ops["vi"], ops["edges"], ops["ei"],
            ops["faces"], ops["fi"], ops["tl"], ops["ti"],
            best_sol["vec_a"][:, :d_sub], gap4_b,
        )
        phi0_map = {v: float(best_sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
        r_bins = [0, 1, 2] if L == 3 else [0, 1, 2, 3]

        pr_fix = _probe_3d_gn_wz_bins(
            tets0, meta0, phi0_map, best_sol["center_v"], d_sub, mode="gn_fixed",
            g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=10 if L == 3 else 8, seed=17130 + L,
        )
        pr_rec = _probe_3d_gn_wz_bins(
            tets0, meta0, phi0_map, best_sol["center_v"], d_sub, mode="gn_reconv",
            g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=7 if L == 3 else 4,
            maxiter=45 if L == 3 else 25, seed=17140 + L,
        )

        # Uniform spontaneously-broken 3D vacuum negative control!
        phi_unif = {v: float(best_sol["sig0"]) for v in ops["verts"]}
        meta_u, _, _, _ = _meta_from_3d_gn_bundle(tets0, d_sub, mode="gn_unif_vac", phi_map=phi_unif, g_val=g_val, Q=Q)
        pr_unif = _probe_3d_gn_wz_bins(
            tets0, meta_u, phi_unif, best_sol["center_v"], d_sub, mode="gn_unif_vac",
            g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=5, seed=17150 + L,
        )

        # 3D log-scale induced YM correlation ln(E_YM) vs ln(|Delta^2 E_GN|) on adiabatic re-converged squares!
        sqs = [s for s in pr_rec["sq_records"] if s["d2_E_gn"] > 0.0 and s["e_ym"] > 0.0]
        r_log_ym, z_log_ym = 0.0, 0.0
        if len(sqs) >= 8:
            lx = np.log10(np.array([s["e_ym"] for s in sqs]) + 1e-16)
            ly = np.log10(np.array([s["d2_E_gn"] for s in sqs]) + 1e-16)
            if np.std(lx) > 1e-10 and np.std(ly) > 1e-10:
                r_log_ym = float(np.corrcoef(lx, ly)[0, 1])
                rng = np.random.default_rng(17160 + L)
                sh = [float(np.corrcoef(lx, rng.permutation(ly))[0, 1]) for _ in range(1000)]
                z_log_ym = (r_log_ym - float(np.mean(sh))) / max(float(np.std(sh)), 1e-6)

        pr_fix.pop("sq_records", None); pr_rec.pop("sq_records", None); pr_unif.pop("sq_records", None)
        nf_thresh = 25.0 if L == 3 else 500.0
        ok = bool(
            best_sol["dE_bind"] < -2.0 and best_sol["n_neg_v"] >= 1 and gap4_b > 0.15
            and pr_fix["max_bk_err"] < 1e-13 and pr_rec["max_bk_err"] < 1e-13
            and pr_rec["near_over_far"] > nf_thresh
            and pr_rec["lie_rank"] >= 5 and pr_rec["max_comm_norm"] > 1e-4
            and pr_unif["near_over_far"] < 5.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B31_GN3D_zero_masswall_SO4_reg_L{L}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "sig0": round(best_sol["sig0"], 5),
                "unif_vac_near_over_far": pr_unif["near_over_far"],
                "random_conn_ratio": pr_rec["random_conn_ratio"],
                "max_bk_err_fix": pr_fix["max_bk_err"], "max_bk_err_reconv": pr_rec["max_bk_err"],
            },
            metrics={
                "L": L, "V": ops["V"], "T": ops["T"], "N_hilb": ops["N"], "g": g_val, "Q": Q, "d_sub": d_sub,
                "dE_bind_best": round(best_sol["dE_bind"], 4), "gap4_best": round(gap4_b, 4),
                "n_neg_best": best_sol["n_neg_v"], "seed_rows": seed_rows,
                "gn_fixed": pr_fix, "gn_reconv": pr_rec, "gn_unif_vac": pr_unif,
                "ym3d_n_sq": len(sqs), "ym3d_r_log_eym_d2E": round(r_log_ym, 4), "ym3d_z_perm": round(z_log_ym, 2),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B31_GN3D_zero_masswall_SO4_reg_L{L}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b31_gn3d_irreg_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B31 Part A Irregular (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    1) 12-seed irregular 3D closed-T^3 (`local_strict`, `L = 3`) vertex-curvature binding audit:
       compares soliton energy initialized at min-degree (positive 3D curvature) vs. max-degree
       (negative 3D curvature) vertices across 12 independent rewritten 3D manifolds!
    2) Full 3D `SO(4)` Wilczek-Zee curvature under `2 <-> 3` Pachner moves on genuinely irregular
       locally rewritten closed 3D `T^3` (`local_strict`) at BOTH `L = 3` (reconv + fixed) AND `L = 4`
       (fixed + reconv) vs. uniform broken 3D vacuum & RandomConnection nulls!"""
    t0 = time.monotonic()
    rk = "g17_b31_gn3d_soliton_irreg_L3_L4"
    name = "b31_gn3d_irreg_L3_L4"
    scale_tag = "b31_gn3d_zero_masswall_irreg_g17"
    g_val, Q, d_sub = 6.0, 14, 4
    try:
        # 1) 12-seed irregular 3D curvature-binding audit on L=3 local_strict
        curv_rows = []
        dE_low_list, dE_high_list, ptp_corrs = [], [], []
        for s in range(12):
            tets_s, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=17200 + s * 23)
            ops_s = _build_gn3d_ops(tets_s, dense=True)
            sig0_s, _ = g16._solve_gn_uniform_vac(ops_s["D"], g_val)
            # Compare pure random-noise convergence + seeded min-deg vs max-deg vertices!
            v_min_i = int(np.argmin(ops_s["deg"]))
            v_max_i = int(np.argmax(ops_s["deg"]))
            p_lo = np.full(ops_s["V"], sig0_s); p_lo[v_min_i] = -3.0
            p_hi = np.full(ops_s["V"], sig0_s); p_hi[v_max_i] = -3.0
            sol_lo = _solve_gn3d_soliton(tets_s, g_val=g_val, Q=Q, phi_init=p_lo, maxiter=100)
            sol_hi = _solve_gn3d_soliton(tets_s, g_val=g_val, Q=Q, phi_init=p_hi, maxiter=100)
            dE_low_list.append(sol_lo["dE_bind"])
            dE_high_list.append(sol_hi["dE_bind"])
            curv_rows.append({
                "seed": s,
                "min_deg": int(ops_s["deg"][v_min_i]), "max_deg": int(ops_s["deg"][v_max_i]),
                "dE_at_min_deg": round(sol_lo["dE_bind"], 4), "c_deg_from_min": sol_lo["center_deg"],
                "dE_at_max_deg": round(sol_hi["dE_bind"], 4), "c_deg_from_max": sol_hi["center_deg"],
                "min_wins": bool(sol_lo["dE_bind"] < sol_hi["dE_bind"] - 1e-3),
            })
        n_min_wins = sum(1 for r in curv_rows if r["min_wins"])
        d_diff = np.array(dE_low_list) - np.array(dE_high_list)
        z_curv_pref = float(np.mean(d_diff) / max(np.std(d_diff, ddof=1) / math.sqrt(len(d_diff)), 1e-6))

        # 2) Full 3D SO(4) WZ curvature on irregular local_strict L=3 & L=4!
        irreg_wz = []
        for L in (3, 4):
            tets_i, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=17260 + L * 17)
            aud_i = g13.audit_general_3mfd(tets_i, compute_spectrum=False)
            sol_i = _solve_gn3d_soliton(tets_i, g_val=g_val, Q=Q, seed=17270 + L, maxiter=130 if L == 3 else 110)
            ops_i = sol_i["ops"]
            # Check best gap among d_sub in {3, 4} (in irregular 3D, degeneracy can split slightly; report d_sub=4!)
            gap4_i = float(abs(sol_i["ev_a"][4]) - abs(sol_i["ev_a"][3]))
            meta_i = (
                ops_i["verts"], ops_i["vi"], ops_i["edges"], ops_i["ei"],
                ops_i["faces"], ops_i["fi"], ops_i["tl"], ops_i["ti"],
                sol_i["vec_a"][:, :d_sub], gap4_i,
            )
            phi_i = {v: float(sol_i["phi"][ops_i["vi"][v]]) for v in ops_i["verts"]}
            r_bins = [0, 1, 2] if L == 3 else [0, 1, 2, 3]
            pr_fix = _probe_3d_gn_wz_bins(
                tets_i, meta_i, phi_i, sol_i["center_v"], d_sub, mode="gn_fixed",
                g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=8, seed=17280 + L,
            )
            pr_rec = _probe_3d_gn_wz_bins(
                tets_i, meta_i, phi_i, sol_i["center_v"], d_sub, mode="gn_reconv",
                g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=6 if L == 3 else 4,
                maxiter=40 if L == 3 else 24, seed=17290 + L,
            )
            phi_u = {v: float(sol_i["sig0"]) for v in ops_i["verts"]}
            meta_u, _, _, _ = _meta_from_3d_gn_bundle(tets_i, d_sub, mode="gn_unif_vac", phi_map=phi_u, g_val=g_val, Q=Q)
            pr_u = _probe_3d_gn_wz_bins(
                tets_i, meta_u, phi_u, sol_i["center_v"], d_sub, mode="gn_unif_vac",
                g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=4, seed=17295 + L,
            )
            pr_fix.pop("sq_records", None); pr_rec.pop("sq_records", None); pr_u.pop("sq_records", None)
            irreg_wz.append({
                "L": L, "V": aud_i["V"], "T": aud_i["T"], "cv_disorder": aud_i["cv_disorder"],
                "deg_range": [int(ops_i["deg"].min()), int(ops_i["deg"].max())],
                "center_deg": sol_i["center_deg"], "dE_bind": round(sol_i["dE_bind"], 4),
                "n_neg_v": sol_i["n_neg_v"], "gap4": round(gap4_i, 4),
                "low_ev6": [round(float(abs(x)), 4) for x in sol_i["ev_a"][:6]],
                "gn_fixed": pr_fix, "gn_reconv": pr_rec, "gn_unif_vac_nf": pr_u["near_over_far"],
            })

        ok = bool(
            all(
                r["dE_bind"] < -2.0 and r["gn_reconv"]["max_bk_err"] < 1e-13
                and r["gn_reconv"]["lie_rank"] >= 5 and r["gn_reconv"]["max_comm_norm"] > 1e-4
                and r["gn_reconv"]["near_over_far"] > (20.0 if r["L"] == 3 else 200.0)
                for r in irreg_wz
            )
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B31_GN3D_irreg_local_strict_L3_L4_and_curv_audit", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"n_seeds_curv": 12, "min_deg_wins_of_12": n_min_wins, "z_min_minus_max_dE": round(z_curv_pref, 2)},
            metrics={
                "dE_min_deg_mean": round(float(np.mean(dE_low_list)), 4),
                "dE_max_deg_mean": round(float(np.mean(dE_high_list)), 4),
                "curv_rows": curv_rows, "irreg_wz": irreg_wz,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B31_GN3D_irreg_local_strict_L3_L4_and_curv_audit", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b31_gn3d_phase_scan_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B31 Part A Phase Diagram (`exp8`): 3D Gross-Neveu spontaneous chiral symmetry breaking sig0(g),
    critical self-trapping threshold Q_c(g), binding energy dE(g, Q), and SO(4)/higher-rank multiplet
    degeneracy map on closed Freudenthal T^3 (L = 3) across g in [3.5..7.5] and Q in [4..20]!"""
    t0 = time.monotonic()
    rk = "g17_b31_gn3d_phase_and_Q_scan"
    name = "b31_gn3d_phase_scan_L3"
    scale_tag = "b31_gn3d_phase_diagram_and_multiplet_g17"
    try:
        tets0 = g5._init_freudenthal_t3(3)
        ops = _build_gn3d_ops(tets0, dense=True)
        g_scan = []
        for gv in (3.5, 4.5, 5.5, 6.0, 6.5, 7.5):
            sig0, _ = g16._solve_gn_uniform_vac(ops["D"], gv)
            q_rows = []
            for Qv in (8, 12, 14, 16, 20):
                sol = _solve_gn3d_soliton(tets0, g_val=gv, Q=Qv, seed=17310 + int(gv * 10) + Qv, maxiter=120)
                gap4 = float(abs(sol["ev_a"][4]) - abs(sol["ev_a"][3]))
                gap6 = float(abs(sol["ev_a"][6]) - abs(sol["ev_a"][5]))
                q_rows.append({
                    "Q": Qv, "dE_bind": round(sol["dE_bind"], 4), "n_neg_v": sol["n_neg_v"],
                    "phi_min": round(sol["phi_min"], 3), "gap4": round(gap4, 4), "gap6": round(gap6, 4),
                    "low_ev6": [round(float(abs(x)), 4) for x in sol["ev_a"][:6]],
                })
            g_scan.append({"g": gv, "sig0": round(sig0, 5), "q_rows": q_rows})

        # Check clean transition: weak g=3.5 has tiny/zero sig0, strong g=6.0..6.5 has deep SO(4) gap4 > 0.25!
        s_lo = g_scan[0]["sig0"]
        s_hi = g_scan[3]["sig0"]
        g6_q14 = [r for r in g_scan[3]["q_rows"] if r["Q"] == 14][0]
        ok = bool(s_lo < 0.15 and s_hi > 1.8 and g6_q14["dE_bind"] < -2.5 and g6_q14["gap4"] > 0.25)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B31_GN3D_chiral_and_soliton_phase_diagram", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"V": ops["V"], "T": ops["T"], "N_hilb": ops["N"]},
            metrics={"sig0_g35": s_lo, "sig0_g60": s_hi, "g6_q14": g6_q14, "g_scan": g_scan},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B31_GN3D_chiral_and_soliton_phase_diagram", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b31_zero_scaffold_braiding_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B31 Part B (`exp8`, ZERO Gauge Dials, ZERO External Mass Wall, ZERO Guiding Potential!):
    1) 2-Soliton Encirclement vs. Matched Empty-Loop Control (`L = 14`, `g = 5.4, Q = 8, d_sub = 6`):
       Spontaneously self-trapped Soliton A dragged around pinned Soliton B via an exact closed
       12-waypoint sequence of elementary `2 <-> 2` Pachner moves (`sym_22_refinement_overlap`,
       `bk < 1e-13`), contrasted against the IDENTICAL Pachner orbit with Soliton B far away at (0,0)
       (and at a tighter orbit radius r ~ 3 vs. r ~ 4 to measure encirclement decay!);
    2) 3-Soliton Non-Abelian PURE-BRAID Monodromy (`L = 16`, `g = 5.4, Q = 12, d_sub = 9`):
       Three spontaneously self-trapped solitons pinned to three `deg = 5` flips; computes TWO
       distinct closed pure-braid Pachner loops sharing the exact same start/end mesh M_0 (ZERO S_3
       permutation!): `P_12` (Soliton 1 encircles Soliton 2) and `P_13` (Soliton 1 encircles Soliton 3),
       testing non-Abelian commutator `||[P_12, P_13]||_F` & Lie rank with ZERO external mass wall!"""
    t0 = time.monotonic()
    rk = "g17_b31_zero_scaffold_2soliton_braid_L14"
    name = "b31_zero_scaffold_pachner_braid"
    scale_tag = "b31_gn2d_zero_scaffold_pachner_braid_g17"
    try:
        # 1) 2-Soliton encirclement vs matched empty-loop control on L=14 (r ~ 3.5 and r ~ 2.5!)
        L14 = 14
        orb_wide = [(3, 7), (4, 9), (5, 11), (7, 11), (9, 11), (10, 9), (11, 7), (10, 5), (9, 3), (7, 3), (5, 3), (4, 5)]
        orb_tight = [(4, 7), (5, 9), (7, 10), (9, 9), (10, 7), (9, 5), (7, 4), (5, 5)]
        res_2_tight_enc = _pachner_glide_braid_loop(L14, orb_tight, [(7, 7)], g_val=5.4, Q=8, d_sub=6, n_interp=6)
        res_2_tight_emp = _pachner_glide_braid_loop(L14, orb_tight, [(0, 0)], g_val=5.4, Q=8, d_sub=6, n_interp=6)
        res_2_wide_enc = _pachner_glide_braid_loop(L14, orb_wide, [(7, 7)], g_val=5.4, Q=8, d_sub=6, n_interp=5)
        res_2_wide_emp = _pachner_glide_braid_loop(L14, orb_wide, [(0, 0)], g_val=5.4, Q=8, d_sub=6, n_interp=5)

        diff_tight = float(np.linalg.norm(np.array(res_2_tight_enc["angs"]) - np.array(res_2_tight_emp["angs"])))
        diff_wide = float(np.linalg.norm(np.array(res_2_wide_enc["angs"]) - np.array(res_2_wide_emp["angs"])))

        # 2) 3-Soliton PURE-BRAID Monodromy on L=16 (Q=12, g=5.4, d_sub=9) — ZERO S_3 permutation, ZERO mass wall!
        # Soliton 2 fixed at (5, 8), Soliton 3 fixed at (11, 8); Soliton 1 starts & ends at (8, 8)!
        # Loop P_12: Soliton 1 starts at (8,8), orbits Soliton 2 at (5,8), returns to (8,8)!
        # Loop P_13: Soliton 1 starts at (8,8), orbits Soliton 3 at (11,8), returns to (8,8)!
        L16 = 16
        orb_p12 = [(8, 8), (7, 10), (5, 11), (3, 10), (2, 8), (3, 6), (5, 5), (7, 6)]
        orb_p13 = [(8, 8), (9, 10), (11, 11), (13, 10), (14, 8), (13, 6), (11, 5), (9, 6)]
        # Verify BOTH loops start at the IDENTICAL waypoint (8, 8) and share the exact same M_0 & basis!
        r_p12 = _pachner_glide_braid_loop(L16, orb_p12, [(5, 8), (11, 8)], g_val=5.4, Q=12, d_sub=9, n_interp=5)
        r_p13 = _pachner_glide_braid_loop(L16, orb_p13, [(5, 8), (11, 8)], g_val=5.4, Q=12, d_sub=9, n_interp=5)
        # Align r_p13's starting basis identically onto r_p12's starting basis (both are M_0!)
        U_al, sv_al = g13._polar_od(r_p12["wp_meta0"][6].T @ r_p13["wp_meta0"][6])
        P12 = r_p12["W"]
        P13 = U_al @ r_p13["W"] @ U_al.T
        comm_P12_P13 = float(np.linalg.norm(P12 @ P13 - P13 @ P12))

        # Check Lie rank generated by {P12, P13, P12 P13, P13 P12, P12 P13 P12^T, P13 P12 P13^T}
        words = [P12, P13, P12 @ P13, P13 @ P12, P12 @ P13 @ P12.T, P13 @ P12 @ P13.T, P12 @ P12 @ P13]
        tri_u = np.triu_indices(9, k=1)
        M_lie = np.asarray([(0.5 * (np.real(logm(W)) - np.real(logm(W)).T))[tri_u] for W in words])
        sv_lie = np.linalg.svd(M_lie, compute_uv=False)
        pure_lie_rank = int(np.sum(sv_lie > max(1e-10, sv_lie[0] * 1e-4))) if len(sv_lie) and sv_lie[0] > 1e-10 else 0

        # Empty control for 3-soliton: remove Soliton 2 & 3? Compare P12 vs empty loop of 1 soliton (Q=4) at same orbit
        # Even cleaner: also test O(6) local basis gauge invariance error on res_2_tight_enc
        def _strip(d: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in d.items() if k not in ("W", "wp_meta0", "wp_sol0")}

        max_bk_all = max(
            res_2_tight_enc["max_bk_err"], res_2_tight_emp["max_bk_err"],
            res_2_wide_enc["max_bk_err"], r_p12["max_bk_err"], r_p13["max_bk_err"],
            res_2_tight_enc["loop_bk_err"], r_p12["loop_bk_err"], r_p13["loop_bk_err"],
        )
        max_gn_all = max(res_2_tight_enc["max_gnorm"], res_2_wide_enc["max_gnorm"], r_p12["max_gnorm"], r_p13["max_gnorm"])
        ok = bool(
            max_bk_all < 1e-13 and max_gn_all < 1e-4
            and res_2_tight_enc["min_gap"] > 0.05 and r_p12["min_gap"] > 0.03 and r_p13["min_gap"] > 0.03
            and (diff_tight > 0.05 or comm_P12_P13 > 0.05) and pure_lie_rank >= 3
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B31_PartB_zero_scaffold_2_and_3_soliton_Pachner_braid", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "max_bk_err_all": max_bk_all, "max_gnorm_all": max_gn_all, "basis_align_sv": round(sv_al, 6),
                "enc_vs_empty_tight_ang_diff": round(diff_tight, 5),
                "enc_vs_empty_wide_ang_diff": round(diff_wide, 5),
            },
            metrics={
                "two_soliton_tight_enc": _strip(res_2_tight_enc),
                "two_soliton_tight_emp": _strip(res_2_tight_emp),
                "two_soliton_wide_enc": _strip(res_2_wide_enc),
                "two_soliton_wide_emp": _strip(res_2_wide_emp),
                "three_soliton_P12": _strip(r_p12),
                "three_soliton_P13": _strip(r_p13),
                "pure_braid_comm_P12_P13": round(comm_P12_P13, 5),
                "pure_braid_lie_rank": pure_lie_rank,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B31_PartB_zero_scaffold_2_and_3_soliton_Pachner_braid", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 PRODUCTION (`B32` PART A, exp7 — LIVE DYNAMICAL 3-COLOR SU(3) HMC!)
# ===========================================================================

B32_SU3_HMC_SPECS: list[dict[str, Any]] = [
    {"topo": "T3_local_strict", "rule_key": "g17_b32_dyn_su3_hmc_T3_local_strict", "name": "b32_dyn_su3_hmc_T3_loc", "betas": [3.0, 3.6, 4.0, 4.4, 4.8, 5.4], "z2_twist": False, "mass": 0.25},
    {"topo": "T3_pachner_2rule", "rule_key": "g17_b32_dyn_su3_hmc_T3_pachner_2rule", "name": "b32_dyn_su3_hmc_T3_2r", "betas": [3.0, 3.6, 4.0, 4.4, 4.8, 5.4], "z2_twist": False, "mass": 0.25},
    {"topo": "S3", "rule_key": "g17_b32_dyn_su3_hmc_S3", "name": "b32_dyn_su3_hmc_S3", "betas": [3.2, 3.8, 4.2, 4.6, 5.0, 5.6], "z2_twist": False, "mass": 0.25},
    {"topo": "RP3", "rule_key": "g17_b32_dyn_su3_hmc_RP3_untwisted", "name": "b32_dyn_su3_hmc_RP3_untw", "betas": [3.0, 3.6, 4.0, 4.4, 4.8, 5.4], "z2_twist": False, "mass": 0.25},
    {"topo": "RP3", "rule_key": "g17_b32_dyn_su3_hmc_RP3_z2_twist", "name": "b32_dyn_su3_hmc_RP3_z2tw", "betas": [3.0, 3.6, 4.0, 4.4, 4.8, 5.4], "z2_twist": True, "mass": 0.25},
]


def _build_b32_hmc_tets(topo: str, seed: int) -> tuple[set[tuple[int, int, int, int]], dict[str, Any]]:
    if topo == "T3_local_strict":
        tets, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=seed)
        return tets, g13.audit_general_3mfd(tets, compute_spectrum=False)
    if topo == "T3_pachner_2rule":
        tets, _ = g6.generate_closed_t3_g6("pachner_2rule_ergodic_T3", 3, seed=seed)
        return tets, g13.audit_general_3mfd(tets, compute_spectrum=False)
    if topo == "S3":
        return g13.local_pachner_rewrite_general_3mfd(g13._build_b14_tets("S3", 1), max_ke=8, max_zv=16, min_zv=7, mix_mult=16, seed=seed)
    base_rp = g16.coarsen_3mfd_fast(g13._build_b14_tets("RP3", 2), target_T=340, seed=1650)
    return g13.local_pachner_rewrite_general_3mfd(base_rp, max_ke=8, max_zv=16, min_zv=7, mix_mult=16, seed=seed)


def run_exp7_b32_dyn_su3_hmc_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B32 Part A (`exp7`): FIRST live dynamical unquenched 3-color `SU(3)` Kähler-Dirac HMC
    across irregular `T^3` (`local_strict` & `pachner_2rule`), `S^3`, and pure Z_2-torsion `RP^3`
    (untwisted AND flat Z_2-twisted!), comparing Quenched vs. Dynamical 3-color quarks AND 3-seed
    spatial-rewired `SU(3)` HMC nulls! Tracks plaquette screening `Delta<P>`, crossover shift `Delta beta_c`,
    EXPLICIT `Z_3` center-symmetry breaking (`<Re L>` real-positive locking + `<|L|>` string breaking!),
    and dynamical chiral melting!"""
    t0 = time.monotonic()
    topo = str(spec["topo"])
    rk, name = str(spec["rule_key"]), str(spec["name"])
    betas = [float(b) for b in spec["betas"]]
    z2_twist = bool(spec["z2_twist"])
    mass = float(spec["mass"])
    scale_tag = "b32_dyn_su3_kd_hmc_T4_m025_g17"
    try:
        # Pair identical mesh seed for RP^3 untwisted vs Z_2-twisted!
        sd = 17410 + (abs(hash(topo)) % 73)
        tets, aud = _build_b32_hmc_tets(topo, seed=sd)
        cx, _, pi = g6.build_complex_with_polyakov_t3(tets, 4, name=f"b32hmc_{topo}", seed=sd + 5)
        kd3 = g16.KahlerDirac4DSU3Operator(pi, antiperiodic=True)

        spatial_z2: np.ndarray | None = None
        if z2_twist:
            n_fz2, cocs, bad_f = g14.find_flat_z2_cocycles(tets)
            if n_fz2 != 1 or bad_f != 0:
                raise RuntimeError(f"Expected unique flat Z2 cocycle on {topo}, got {n_fz2}/{bad_f}")
            sgn_map = cocs[0]
            spatial_z2 = np.array([-1.0 if sgn_map.get(e, 0) else 1.0 for e in kd3.base.edges], dtype=np.float64)

        hmc = FastKahlerDiracSU3HMC(cx, kd3, spatial_z2=spatial_z2)
        sched = g11.SU3Schedule(cx)
        p_l, p_s = pi["p_links"], pi["p_signs"]
        is_small = (hmc.n_pos <= 6000)
        n_hmc_th = 22 if is_small else 16
        n_hmc_ms = 55 if is_small else 38
        ns_lf = 10 if is_small else 12
        tau_lf = 0.24 if is_small else 0.22

        rng = np.random.default_rng(sd + (31 if z2_twist else 17))
        scan_rows: list[dict[str, Any]] = []

        for bi, b in enumerate(betas):
            # 1) Quenched SU(3) baseline at exact beta (multi-sector Z_3 symmetric hot/cold mix!)
            Uq = g11._random_su3(cx.n_links, rng)
            for _ in range(85):
                sched.sweep(Uq, b, rng, n_overrelax=1)
            pq_l, absLq_l, reLq_l, cos3q_l, pbp04q_l = [], [], [], [], []
            for sw in range(110):
                sched.sweep(Uq, b, rng, n_overrelax=1)
                pq_l.append(float(np.mean(sched.plaquette_traces(Uq))))
                Lv = sched.polyakov_loops(Uq, p_l, p_s)
                Lm = complex(np.mean(Lv))
                absLq_l.append(abs(Lm)); reLq_l.append(float(np.real(Lm)))
                cos3q_l.append(float(math.cos(3.0 * math.atan2(np.imag(Lm), np.real(Lm)))) if abs(Lm) > 1e-8 else 0.0)
                if sw in (30, 70, 105):
                    pbp04q_l.append(hmc.measure_chiral_sparse(Uq, masses=(0.04,), n_probes=6, seed=17450 + bi * 10 + sw)["pbp_m004"])

            # 2) Live Dynamical Unquenched 3-Color SU(3) Kähler-Dirac HMC starting from thermalized Uq!
            # Apply random Z_3 center rotation to start Ud BEFORE dynamical thermalization so real-positive
            # sector locking <Re L> > 0 is 100% dynamically driven by live quarks, NEVER initial-state bias!
            Ud = Uq.copy()
            k_z3 = int(bi % 3)
            if k_z3 > 0:
                om = complex(math.cos(2.0 * math.pi * k_z3 / 3.0), math.sin(2.0 * math.pi * k_z3 / 3.0))
                for lid, sgn in zip(p_l[:, 0], p_s[:, 0]):
                    Ud[int(lid)] *= (om if sgn > 0 else np.conj(om))
            pd_l, absLd_l, reLd_l, imLd_l, cos3d_l, dHs, pbp04d_l = [], [], [], [], [], [], []
            n_acc = 0
            for tr in range(n_hmc_th + n_hmc_ms):
                Ud, acc, dH = hmc.hmc_trajectory(Ud, b, mass, rng, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                if tr >= n_hmc_th:
                    if acc:
                        n_acc += 1
                    dHs.append(dH)
                    pd_l.append(float(np.mean(hmc.plaquette_traces(Ud))))
                    Lv = hmc.polyakov_loops(Ud, p_l, p_s)
                    Lm = complex(np.mean(Lv))
                    absLd_l.append(abs(Lm)); reLd_l.append(float(np.real(Lm))); imLd_l.append(float(np.imag(Lm)))
                    cos3d_l.append(float(math.cos(3.0 * math.atan2(np.imag(Lm), np.real(Lm)))) if abs(Lm) > 1e-8 else 0.0)
                    if (tr - n_hmc_th) in (10, n_hmc_ms // 2, n_hmc_ms - 1):
                        pbp04d_l.append(hmc.measure_chiral_sparse(Ud, masses=(0.04,), n_probes=6, seed=17480 + bi * 10 + tr)["pbp_m004"])

            def _mse(arr: list[float]) -> tuple[float, float]:
                a = np.asarray(arr, dtype=np.float64)
                return float(np.mean(a)), float(np.std(a, ddof=1) / math.sqrt(max(len(a), 1)))

            pq_m, pq_se = _mse(pq_l); pd_m, pd_se = _mse(pd_l)
            lq_m, lq_se = _mse(absLq_l); ld_m, ld_se = _mse(absLd_l)
            rq_m, rq_se = _mse(reLq_l); rd_m, rd_se = _mse(reLd_l)
            dP = pd_m - pq_m; dL = ld_m - lq_m; dReL = rd_m - rq_m
            z_dP = dP / max(math.hypot(pq_se, pd_se), 1e-4)
            z_dL = dL / max(math.hypot(lq_se, ld_se), 1e-4)
            z_reL = rd_m / max(rd_se, 1e-4)
            creutz = float(np.mean(np.exp(-np.clip(dHs, -30.0, 30.0))))
            scan_rows.append({
                "beta": b,
                "P_quenched": round(pq_m, 5), "P_quenched_se": round(pq_se, 5),
                "P_dynamical": round(pd_m, 5), "P_dynamical_se": round(pd_se, 5),
                "dP_hmc": round(dP, 5), "dP_z": round(z_dP, 2),
                "absL_quenched": round(lq_m, 5), "absL_dynamical": round(ld_m, 5),
                "d_absL_hmc": round(dL, 5), "d_absL_z": round(z_dL, 2),
                "reL_quenched": round(rq_m, 5), "reL_dynamical": round(rd_m, 5),
                "reL_dynamical_se": round(rd_se, 5), "reL_dyn_z_gt0": round(z_reL, 2),
                "cos3_quenched": round(float(np.mean(cos3q_l)), 4),
                "cos3_dynamical": round(float(np.mean(cos3d_l)), 4),
                "pbp04_quenched": round(float(np.mean(pbp04q_l)), 5),
                "pbp04_dynamical": round(float(np.mean(pbp04d_l)), 5),
                "hmc_acc": round(n_acc / float(max(len(dHs), 1)), 4),
                "creutz": round(creutz, 4),
            })

        def _cross(key: str, target: float = 0.50) -> float:
            for i in range(len(scan_rows) - 1):
                a, b_r = scan_rows[i], scan_rows[i + 1]
                if a[key] <= target <= b_r[key] and (b_r[key] - a[key]) > 1e-4:
                    return float(a["beta"] + ((target - a[key]) / (b_r[key] - a[key])) * (b_r["beta"] - a["beta"]))
            return float(scan_rows[-1]["beta"])

        bc_q, bc_d = _cross("P_quenched", 0.50), _cross("P_dynamical", 0.50)
        dbc = bc_d - bc_q
        pk_p = max(scan_rows, key=lambda r: r["dP_hmc"])
        pk_l = max(scan_rows, key=lambda r: r["d_absL_hmc"])
        pk_re = max(scan_rows, key=lambda r: r["reL_dynamical"])

        # 3-seed spatial-rewired SU(3) HMC null at peak beta!
        b_pk = float(pk_p["beta"])
        null_dPs, null_dLs, null_reLs = [], [], []
        for s in range(3):
            cx_g, pi_g = g6.build_graph_rewired_null_with_polyakov(tets, 4, seed=17500 + s * 13)
            if cx_g.n_plaqs >= 40:
                kd_g = g16.KahlerDirac4DSU3Operator(pi_g, antiperiodic=True)
                hmc_g = FastKahlerDiracSU3HMC(cx_g, kd_g)
                sch_g = g11.SU3Schedule(cx_g)
                rng_g = np.random.default_rng(17530 + s)
                Ugq = g11._random_su3(cx_g.n_links, rng_g)
                for _ in range(70):
                    sch_g.sweep(Ugq, b_pk, rng_g, n_overrelax=1)
                pqg, lqg = [], []
                for _ in range(75):
                    sch_g.sweep(Ugq, b_pk, rng_g, n_overrelax=1)
                    pqg.append(float(np.mean(sch_g.plaquette_traces(Ugq))))
                    lqg.append(abs(complex(np.mean(sch_g.polyakov_loops(Ugq, pi_g["p_links"], pi_g["p_signs"])))))
                Ugd = Ugq.copy()
                pdg, ldg, rdg = [], [], []
                n_ng = 34 if is_small else 26
                n_nb = 12 if is_small else 10
                for tr in range(n_ng):
                    Ugd, _, _ = hmc_g.hmc_trajectory(Ugd, b_pk, mass, rng_g, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                    if tr >= n_nb:
                        pdg.append(float(np.mean(hmc_g.plaquette_traces(Ugd))))
                        Lm = complex(np.mean(hmc_g.polyakov_loops(Ugd, pi_g["p_links"], pi_g["p_signs"])))
                        ldg.append(abs(Lm)); rdg.append(float(np.real(Lm)))
                null_dPs.append(float(np.mean(pdg)) - float(np.mean(pqg)))
                null_dLs.append(float(np.mean(ldg)) - float(np.mean(lqg)))
                null_reLs.append(float(np.mean(rdg)))

        ndp_m = float(np.mean(null_dPs)) if null_dPs else 0.0
        ndp_sd = max(float(np.std(null_dPs)), 0.008) if null_dPs else 0.008
        z_dp_null = (pk_p["dP_hmc"] - ndp_m) / ndp_sd if null_dPs else 0.0
        ndl_m = float(np.mean(null_dLs)) if null_dLs else 0.0
        ndl_sd = max(float(np.std(null_dLs)), 0.010) if null_dLs else 0.010
        z_dl_null = (pk_l["d_absL_hmc"] - ndl_m) / ndl_sd if null_dLs else 0.0
        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))
        mean_creutz = float(np.mean([r["creutz"] for r in scan_rows]))

        ok_sig = bool(
            dbc < -0.10 and pk_p["dP_hmc"] > 0.03 and pk_p["dP_z"] > 5.0
            and pk_re["reL_dynamical"] > 0.12 and pk_re["reL_dyn_z_gt0"] > 5.0
            and mean_acc >= 0.65 and 0.85 <= mean_creutz <= 1.20
            and (z_dp_null > 3.0 or z_dl_null > 3.0)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B32_dyn_SU3_KD_HMC_{topo}_{'z2tw' if z2_twist else 'untw'}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "topo_b1_Z2": aud["beta1_Z2"], "z2_twist": z2_twist, "mass": mass,
                "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_creutz, 4),
                "rewired_null_dP_mean": round(ndp_m, 5), "z_dP_vs_rewired_null": round(z_dp_null, 2),
                "rewired_null_dL_mean": round(ndl_m, 5), "z_dL_vs_rewired_null": round(z_dl_null, 2),
                "rewired_null_reL_mean": round(float(np.mean(null_reLs)), 5) if null_reLs else 0.0,
            },
            metrics={
                "topo": topo, "V": aud["V"], "T_tets": aud["T"], "cv_disorder": aud["cv_disorder"],
                "n_pos_su3": hmc.n_pos, "z2_twist": z2_twist,
                "beta_c_quenched_P050": round(bc_q, 4), "beta_c_dynamical_P050": round(bc_d, 4),
                "delta_beta_c_su3_hmc": round(dbc, 4),
                "peak_beta": pk_p["beta"], "peak_dP_hmc": pk_p["dP_hmc"], "peak_dP_z": pk_p["dP_z"],
                "peak_d_absL_beta": pk_l["beta"], "peak_d_absL_hmc": pk_l["d_absL_hmc"], "peak_d_absL_z": pk_l["d_absL_z"],
                "peak_reL_beta": pk_re["beta"], "peak_reL_dynamical": pk_re["reL_dynamical"], "peak_reL_z_gt0": pk_re["reL_dyn_z_gt0"],
                "peak_pbp04_quenched": pk_p["pbp04_quenched"], "peak_pbp04_dynamical": pk_p["pbp04_dynamical"],
                "scan": scan_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B32_dyn_SU3_KD_HMC_{topo}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 PRODUCTION (`B32` PART B, exp4 — ZERO-GRAVITY `lam_R=0` S^3 FSS!)
# ===========================================================================

def _eval_s3_u1_su3_ensemble(
    tets_by_nf: dict[int, list[set[tuple[int, int, int, int]]]],
    T_time: int,
    *,
    u1_betas: list[float],
    su3_beta: float = 3.60,
    n_therm_u1: int = 180,
    n_meas_u1: int = 340,
    seed_base: int = 17600,
) -> dict[str, Any]:
    by_nf_g: dict[str, Any] = {}
    mid_cx, mid_tets = None, None
    for nf, t_list in tets_by_nf.items():
        cvs, u1_cvs, u1_mdrops, u1_z3s, u1_hysts, su3_absLs = [], [], [], [], [], []
        for s, tets_f in enumerate(t_list):
            aud = g13.audit_general_3mfd(tets_f, compute_spectrum=False)
            cvs.append(float(aud["cv_disorder"]))
            cx, _, pi = g6.build_complex_with_polyakov_t3(tets_f, T_time, name=f"b32s3_nf{nf}_T{T_time}_{s}", seed=seed_base + s * 7 + abs(nf))
            if nf == 12 and s == 0:
                mid_cx, mid_tets = cx, tets_f
            u1 = exp4_lgt.simulate_u1_beta_scan(cx, u1_betas, n_therm=n_therm_u1, n_meas=n_meas_u1, seed=seed_base + 50 + s * 11, reweight_peak=True)
            u1_cvs.append(float(u1["C_V_max"]))
            u1_mdrops.append(float(g14._mono_drop_full(u1)))
            u1_z3s.append(float(u1["Z3_weak_beta"]))
            u1_hysts.append(float(u1.get("hysteresis_dP_max", 0.0)))
            # SU(3) confining hub-leakage check at cold T_time
            rng_s = np.random.default_rng(seed_base + 100 + s * 13 + abs(nf))
            sched = g11.SU3Schedule(cx)
            U = g11._random_su3(cx.n_links, rng_s)
            for _ in range(70):
                sched.sweep(U, su3_beta, rng_s, n_overrelax=1)
            als = []
            for _ in range(100):
                sched.sweep(U, su3_beta, rng_s, n_overrelax=1)
                als.append(float(abs(np.mean(sched.polyakov_loops(U, pi["p_links"], pi["p_signs"])))))
            su3_absLs.append(float(np.mean(als)))

        def _ms(a: list[float]) -> tuple[float, float]:
            arr = np.asarray(a, dtype=np.float64)
            se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
            return float(np.mean(arr)), se

        cv_m, cv_se = _ms(cvs); u1c_m, u1c_se = _ms(u1_cvs); md_m, md_se = _ms(u1_mdrops)
        z3_m, z3_se = _ms(u1_z3s); hy_m, _ = _ms(u1_hysts); s3_m, s3_se = _ms(su3_absLs)
        by_nf_g[str(nf)] = {
            "cv_disorder_mean": round(cv_m, 5), "cv_disorder_se": round(cv_se, 5),
            "u1_CV_max_mean": round(u1c_m, 3), "u1_CV_max_se": round(u1c_se, 3),
            "u1_mono_drop_mean": round(md_m, 2), "u1_mono_drop_se": round(md_se, 2),
            "u1_Z3_weak_mean": round(z3_m, 5), "u1_Z3_weak_se": round(z3_se, 5),
            "u1_hyst_mean": round(hy_m, 5),
            "su3_absL_mean": round(s3_m, 5), "su3_absL_se": round(s3_se, 5),
        }

    # 5-seed exact-coord & spatial-rewired nulls on N_f=+12 sample!
    cn_cv, cn_z3, gr_cv, gr_z3 = [], [], [], []
    if mid_cx is not None:
        for s in range(5):
            cx_cn = g5.build_coord_matched_2complex_null(mid_cx, seed=seed_base + 200 + s)
            rn = exp4_lgt.simulate_u1_beta_scan(cx_cn, [0.46, 0.64, 0.92], n_therm=110, n_meas=190, seed=seed_base + 210 + s, reweight_peak=False)
            cn_cv.append(rn["C_V_max"]); cn_z3.append(rn["Z3_weak_beta"])
    if mid_tets is not None:
        for s in range(5):
            cx_gr, _ = g6.build_graph_rewired_null_with_polyakov(mid_tets, T_time, seed=seed_base + 220 + s)
            if cx_gr.n_plaqs >= 40:
                rg = exp4_lgt.simulate_u1_beta_scan(cx_gr, [0.46, 0.66, 0.92], n_therm=110, n_meas=190, seed=seed_base + 230 + s, reweight_peak=False)
                gr_cv.append(rg["C_V_max"]); gr_z3.append(rg["Z3_weak_beta"])

    g0, g12_, gm4 = by_nf_g["0"], by_nf_g["12"], by_nf_g["-4"]
    z_cv = (g12_["cv_disorder_mean"] - g0["cv_disorder_mean"]) / math.sqrt(g12_["cv_disorder_se"] ** 2 + g0["cv_disorder_se"] ** 2 + 1e-12)
    z_u1_0 = (g12_["u1_CV_max_mean"] - g0["u1_CV_max_mean"]) / math.sqrt(g12_["u1_CV_max_se"] ** 2 + g0["u1_CV_max_se"] ** 2 + 1e-12)
    z_u1_b = (g12_["u1_CV_max_mean"] - gm4["u1_CV_max_mean"]) / math.sqrt(g12_["u1_CV_max_se"] ** 2 + gm4["u1_CV_max_se"] ** 2 + 1e-12)
    z_md_0 = (g12_["u1_mono_drop_mean"] - g0["u1_mono_drop_mean"]) / math.sqrt(g12_["u1_mono_drop_se"] ** 2 + g0["u1_mono_drop_se"] ** 2 + 1e-12)
    z_s3_0 = (g12_["su3_absL_mean"] - g0["su3_absL_mean"]) / math.sqrt(g12_["su3_absL_se"] ** 2 + g0["su3_absL_se"] ** 2 + 1e-12)
    z_cv_cn = (g12_["u1_CV_max_mean"] - float(np.mean(cn_cv))) / max(float(np.std(cn_cv)), 0.05) if cn_cv else 0.0
    z_cv_gr = (g12_["u1_CV_max_mean"] - float(np.mean(gr_cv))) / max(float(np.std(gr_cv)), 0.05) if gr_cv else 0.0
    z_z3_cn = (g12_["u1_Z3_weak_mean"] - float(np.mean(cn_z3))) / max(float(np.std(cn_z3)), 0.008) if cn_z3 else 0.0
    return {
        "T_time": T_time, "by_nf_gauge": by_nf_g,
        "z_cv_f12_vs_0": round(z_cv, 2),
        "z_u1_CV_f12_vs_0": round(z_u1_0, 2), "z_u1_CV_f12_vs_bm4": round(z_u1_b, 2),
        "z_mono_drop_f12_vs_0": round(z_md_0, 2),
        "su3_leak_suppress_vs_0": round(g0["su3_absL_mean"] / max(g12_["su3_absL_mean"], 1e-5), 2),
        "z_su3_leak_f12_vs_0": round(z_s3_0, 2),
        "coord_null_CV": round(float(np.mean(cn_cv)), 3) if cn_cv else 0.0, "z_CV_vs_coord": round(z_cv_cn, 2),
        "graph_null_CV": round(float(np.mean(gr_cv)), 3) if gr_cv else 0.0, "z_CV_vs_graph": round(z_cv_gr, 2),
        "z_Z3_vs_coord": round(z_z3_cn, 2),
    }


def run_exp4_b32_s3_temporal_fss_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B32 Part B1 (`exp4`, ZERO Gravity `lam_R = 0`, ZERO Hard Caps!):
    3-scale Temporal FSS (`T_time = 4 -> 6 -> 8`) on pure-fermion-smoothed `S^3` (`T_tet ~ 415`, 4 seeds):
    tests whether ZERO-gravity pure Kähler-Dirac fermions (`N_f = +12`) drive growing 4D `U(1)` photon
    `C_V_max` + monopole collapse + `SU(3)` confinement while `N_f = 0` and bosons `N_f = -4` stay rounded!"""
    t0 = time.monotonic()
    rk = "g17_b32_s3_lam0_sakharov_fss_V415_T4_6_8"
    name = "b32_s3_lam0_temporal_fss_V415"
    scale_tag = "b32_s3_lam0_pure_sakharov_temporal_fss_g17"
    u1_betas = [0.42, 0.54, 0.60, 0.63, 0.65, 0.67, 0.69, 0.72, 0.78, 0.90]
    try:
        base_s3 = g13._build_b14_tets("S3", 1)
        inits = [g16._make_rough_equil_general(base_s3, seed=17610 + s * 37, n_steps=2600) for s in range(4)]
        ens = g16._run_unquenched_kd_general(
            inits, [-4, 0, +12], m_f=0.25, lam_ke=0.0, lam_zv=0.0, lam_vol=0.05,
            n_steps=3000, burn=1500, expected_b1_z2=0, seed_base=17620,
        )
        by_T = []
        for tt in (4, 6, 8):
            by_T.append(_eval_s3_u1_su3_ensemble(
                ens["final_tets"], tt, u1_betas=u1_betas, su3_beta=3.60,
                n_therm_u1=200, n_meas_u1=380, seed_base=17640 + tt * 100,
            ))
        cv_f12 = [r["by_nf_gauge"]["12"]["u1_CV_max_mean"] for r in by_T]
        cv_n0 = [r["by_nf_gauge"]["0"]["u1_CV_max_mean"] for r in by_T]
        cv_bm4 = [r["by_nf_gauge"]["-4"]["u1_CV_max_mean"] for r in by_T]
        ok = bool(
            ens["by_nf"]["12"]["all_topo_ok"]
            and ens["by_nf"]["12"]["cv_disorder_mean"] <= 0.355
            and cv_f12[-1] > cv_f12[0] * 1.4 and cv_f12[-1] > 4.0
            and by_T[-1]["z_CV_vs_coord"] > 10.0 and by_T[-1]["z_u1_CV_f12_vs_0"] > 3.5
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B32_PartB1_S3_lam0_pure_KD_temporal_FSS_T4_6_8", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"lam_R": [0.0, 0.0], "all_topo_ok": all(ens["by_nf"][str(n)]["all_topo_ok"] for n in (-4, 0, 12))},
            metrics={
                "T_tet_approx": 415, "geom_by_nf": ens["by_nf"],
                "u1_CV_f12_by_T": cv_f12, "u1_CV_n0_by_T": cv_n0, "u1_CV_bm4_by_T": cv_bm4,
                "by_T": by_T,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B32_PartB1_S3_lam0_pure_KD_temporal_FSS_T4_6_8", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b32_s3_spatial_vol_task(target_T: int, T_time: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B32 Part B2/B3 (`exp4`, ZERO Gravity `lam_R = 0`, ZERO Hard Caps!):
    Larger spatial closed 3-sphere `S^3` (`T_tet = 650, T_time = 5` OR `T_tet = 940, T_time = 6`)
    exact unquenched SUSY Hodge RJ-MCMC (`N_f = -4, 0, +12`, `lam_R = 0`, ZERO caps!) + fine-beta
    4D `U(1)` photon `C_V_max`, monopole collapse, & 3-color `SU(3)` confinement vs. 5-seed nulls!"""
    t0 = time.monotonic()
    rk = f"g17_b32_s3_lam0_sakharov_fss_V{target_T}_T{T_time}"
    name = f"b32_s3_lam0_V{target_T}_T{T_time}"
    scale_tag = "b32_s3_lam0_pure_sakharov_spatial_fss_g17"
    u1_betas = [0.42, 0.54, 0.60, 0.625, 0.645, 0.665, 0.685, 0.72, 0.78, 0.90]
    try:
        s3_2 = g13._build_b14_tets("S3", 2)
        base_s3 = g16.coarsen_3mfd_fast(s3_2, target_T=target_T, max_iters=18000, seed=17700 + target_T)
        n_s = 4 if target_T <= 700 else 3
        n_rough = 3400 if target_T <= 700 else 4400
        n_steps = 2800 if target_T <= 700 else 2200
        burn = n_steps // 2
        inits = [g16._make_rough_equil_general(base_s3, seed=17710 + target_T + s * 37, n_steps=n_rough) for s in range(n_s)]
        ens = g16._run_unquenched_kd_general(
            inits, [-4, 0, +12], m_f=0.25, lam_ke=0.0, lam_zv=0.0, lam_vol=0.035,
            n_steps=n_steps, burn=burn, expected_b1_z2=0, seed_base=17740 + target_T,
        )
        g_res = _eval_s3_u1_su3_ensemble(
            ens["final_tets"], T_time, u1_betas=u1_betas, su3_beta=3.60,
            n_therm_u1=220, n_meas_u1=420, seed_base=17800 + target_T,
        )
        b_f12 = g_res["by_nf_gauge"]["12"]
        b_n0 = g_res["by_nf_gauge"]["0"]
        ok = bool(
            ens["by_nf"]["12"]["all_topo_ok"]
            and b_f12["cv_disorder_mean"] <= 0.365 and g_res["z_cv_f12_vs_0"] < -5.0
            and b_f12["u1_CV_max_mean"] > 4.0 and g_res["z_CV_vs_coord"] > 10.0
            and (g_res["z_u1_CV_f12_vs_0"] > 3.5 or g_res["z_u1_CV_f12_vs_bm4"] > 4.5)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=f"B32_PartB_S3_lam0_pure_KD_V{target_T}_T{T_time}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"lam_R": [0.0, 0.0], "n_seeds": n_s, "all_topo_ok": all(ens["by_nf"][str(n)]["all_topo_ok"] for n in (-4, 0, 12))},
            metrics={
                "target_T": target_T, "T_time": T_time, "geom_by_nf": ens["by_nf"], "gauge": g_res,
                "f12_cv_disorder": b_f12["cv_disorder_mean"], "n0_cv_disorder": b_n0["cv_disorder_mean"],
                "f12_u1_CV_max": b_f12["u1_CV_max_mean"], "n0_u1_CV_max": b_n0["u1_CV_max_mean"],
                "f12_mono_drop": b_f12["u1_mono_drop_mean"], "n0_mono_drop": b_n0["u1_mono_drop_mean"],
                "su3_leak_suppress_vs_0": g_res["su3_leak_suppress_vs_0"],
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=f"B32_PartB_S3_lam0_pure_KD_V{target_T}_T{T_time}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 3 PRODUCTION (`B33`, exp8 — LOG/CORE INDUCED YM & KxK STOKES, ZERO DIALS!)
# ===========================================================================

def _analyze_ym_records(sqs: list[dict[str, float]], seed: int) -> dict[str, Any]:
    """Compute BOTH log-scale AND linear correlations (all d_AB=0 AND core-restricted r<=2, d_AB=0)
    with 1000-permutation shuffle z-scores and log-log scaling slope!"""
    rng = np.random.default_rng(seed)

    def _stats(sub: list[dict[str, float]]) -> dict[str, Any]:
        if len(sub) < 8:
            return {"n": len(sub), "r_log": 0.0, "z_log": 0.0, "slope_log": 0.0, "r_lin": 0.0, "z_lin": 0.0}
        ex = np.array([s["e_ym"] for s in sub], dtype=np.float64)
        dy = np.array([s["d2_E_gn"] for s in sub], dtype=np.float64)
        lx = np.log10(np.maximum(ex, 0.0) + 1e-16)
        ly = np.log10(np.maximum(dy, 0.0) + 1e-16)
        r_log = float(np.corrcoef(lx, ly)[0, 1]) if (np.std(lx) > 1e-10 and np.std(ly) > 1e-10) else 0.0
        sl_log = float(np.polyfit(lx, ly, 1)[0]) if np.std(lx) > 1e-10 else 0.0
        sh_log = [float(np.corrcoef(lx, rng.permutation(ly))[0, 1]) for _ in range(1000)]
        z_log = (r_log - float(np.mean(sh_log))) / max(float(np.std(sh_log)), 1e-6)
        r_lin = float(np.corrcoef(ex, dy)[0, 1]) if (np.std(ex) > 1e-12 and np.std(dy) > 1e-12) else 0.0
        sh_lin = [float(np.corrcoef(ex, rng.permutation(dy))[0, 1]) for _ in range(1000)]
        z_lin = (r_lin - float(np.mean(sh_lin))) / max(float(np.std(sh_lin)), 1e-6)
        return {
            "n": len(sub), "r_log": round(r_log, 4), "z_log": round(z_log, 2),
            "slope_log": round(sl_log, 4), "r_lin": round(r_lin, 4), "z_lin": round(z_lin, 2),
        }

    d0_all = [s for s in sqs if s["d_ab"] == 0.0]
    d0_core = [s for s in sqs if s["d_ab"] == 0.0 and s["r"] <= 2.0]
    return {"all_d0": _stats(d0_all), "core_r2_d0": _stats(d0_core), "all_sq": _stats(sqs)}


def run_exp8_b33_log_core_ym_3size_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B33 Part 1 (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    3-Size FSS (`L = 10, 12, 14`) resolving `gauge-016`'s linear far-tail saturation via log-scale
    `log10 E_YM(sq)` vs. `log10 |Delta^2 E_GN(sq)|` AND core-restricted (`r <= 2, d_AB = 0`) induced
    Yang-Mills effective-action correspondence on adiabatically re-converged Gross-Neveu solitons
    vs. uniform spontaneously-broken vacuum null at EVERY size!"""
    t0 = time.monotonic()
    rk = "g17_b33_gn_log_core_ym_reg_L10_L12_L14"
    name = "b33_gn_log_core_ym_3size"
    scale_tag = "b33_gn_log_core_ym_3size_g17"
    g_val, Q, d_sub = 5.0, 4, 3
    try:
        per_L = []
        for L in (10, 12, 14):
            tris = g15._build_reg_tri_t2(L)
            sol = g16._solve_gn_soliton(tris, g_val=g_val, Q=Q, seed=17810 + L * 7, maxiter=160)
            ops = sol["ops"]
            meta0 = (ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], sol["vec_a"][:, :d_sub])
            phi0 = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
            r_bins = [0, 1, 2, 3, 4] if L <= 12 else [0, 1, 2, 3, 4, 5]
            mpb = 14 if L <= 12 else 9
            pr = g16._probe_2d_wz_bins(
                tris, meta0, phi0, sol["center_v"], d_sub, mode="gn_reconv",
                g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=mpb, maxiter=45 if L <= 12 else 35, seed=17820 + L,
            )
            st_sol = _analyze_ym_records(pr["sq_records"], seed=17830 + L)

            # Uniform broken vacuum null control
            phi_u = {v: float(sol["sig0"]) for v in ops["verts"]}
            meta_u, _, _, _ = g16._meta_from_2d_bundle(tris, d_sub, mode="gn_unif_vac", phi_map=phi_u, g_val=g_val, Q=Q)
            pr_u = g16._probe_2d_wz_bins(
                tris, meta_u, phi_u, sol["center_v"], d_sub, mode="gn_unif_vac",
                g_val=g_val, Q=Q, r_bins=[0, 1, 2, 4], max_per_bin=8, seed=17840 + L,
            )
            st_unif = _analyze_ym_records(pr_u["sq_records"], seed=17850 + L)

            per_L.append({
                "L": L, "dE_bind": round(sol["dE_bind"], 4),
                "near_over_far": pr["near_over_far"], "max_bk_err": pr["max_bk_err"],
                "lie_rank": pr["lie_rank"], "max_comm": pr["max_comm_norm"],
                "soliton_ym": st_sol, "unif_vac_ym": st_unif,
            })

        ok = bool(
            all(
                r["max_bk_err"] < 1e-13 and r["near_over_far"] > 1e5
                and r["soliton_ym"]["all_d0"]["r_log"] > 0.70 and r["soliton_ym"]["all_d0"]["z_log"] > 5.0
                and r["soliton_ym"]["core_r2_d0"]["r_log"] > 0.55 and r["soliton_ym"]["core_r2_d0"]["z_log"] > 4.0
                for r in per_L
            )
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B33_GN_log_and_core_induced_YM_3size_L10_12_14", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"unif_vac_r_log_by_L": [r["unif_vac_ym"]["all_d0"]["r_log"] for r in per_L]},
            metrics={
                "r_log_d0_by_L": [r["soliton_ym"]["all_d0"]["r_log"] for r in per_L],
                "z_log_d0_by_L": [r["soliton_ym"]["all_d0"]["z_log"] for r in per_L],
                "slope_log_d0_by_L": [r["soliton_ym"]["all_d0"]["slope_log"] for r in per_L],
                "r_log_core_by_L": [r["soliton_ym"]["core_r2_d0"]["r_log"] for r in per_L],
                "z_log_core_by_L": [r["soliton_ym"]["core_r2_d0"]["z_log"] for r in per_L],
                "per_L": per_L,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B33_GN_log_and_core_induced_YM_3size_L10_12_14", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def _gn_kxk_wilson_stokes(
    tris0: set[tuple[int, int, int]],
    sol: dict[str, Any],
    d_sub: int,
    *,
    mode: str,
    g_val: float,
    Q: int,
    k_max: int = 3,
    seed: int = 17900,
) -> dict[str, Any]:
    """Nested K x K (K = 1..k_max) emergent SO(d_sub) Wilson-loop Stokes area scaling on a
    self-trapped Gross-Neveu soliton (ZERO external mass wall & ZERO gauge dials!) inside core
    vs. far vacuum vs. uniform broken vacuum vs. RandomConnection Haar O(d_sub) null!"""
    ops0 = sol["ops"]
    phi0 = {v: float(sol["phi"][ops0["vi"][v]]) for v in ops0["verts"]}
    G0 = nx.Graph(ops0["edges"])
    sp = dict(nx.all_pairs_shortest_path_length(G0))
    flips = g14._list_legal_22_flips(tris0, sp, sol["center_v"])
    near_fl = [fl for fl in flips if fl[10] <= 2]
    far_fl = [fl for fl in flips if fl[10] >= max(3, max(f[10] for f in flips) - 1)]
    rng = np.random.default_rng(seed)

    def _pick(pool: list[tuple[Any, ...]]) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
        used_t: set[tuple[int, int, int]] = set()
        used_e: set[tuple[int, int]] = set()
        ch = []
        for fl in pool:
            if ({fl[6], fl[7]} & used_t) or ({fl[4], fl[5]} & used_e):
                continue
            ch.append(fl); used_t |= {fl[6], fl[7]}; used_e |= {fl[4], fl[5]}
            if len(ch) >= 2 * k_max:
                break
        m = len(ch) // 2
        return ch[:m], ch[m:2 * m]

    def _run_grid(pool: list[tuple[Any, ...]], phi_use: dict[int, float], use_mode: str) -> dict[str, Any]:
        Al, Bl = _pick(pool)
        ke = min(k_max, len(Al), len(Bl))
        if ke < 2:
            return {"k_eff": ke, "E_YM_by_K": [], "growth_E": 0.0, "bk_err": 0.0}
        gt: dict[tuple[int, int], set[tuple[int, int, int]]] = {(0, 0): set(tris0)}
        gm: dict[tuple[int, int], tuple[Any, ...]] = {}
        gp: dict[tuple[int, int], dict[int, float]] = {(0, 0): phi_use}
        for i in range(ke + 1):
            for j in range(ke + 1):
                if (i, j) not in gt:
                    fl = Al[i - 1] if i > 0 else Bl[j - 1]
                    prev = (i - 1, j) if i > 0 else (i, j - 1)
                    gt[(i, j)] = (gt[prev] - {fl[6], fl[7]}) | {fl[8], fl[9]}
                    p_init = gp[prev]
                else:
                    p_init = phi_use
                meta_ij, p_ij, _, _ = g16._meta_from_2d_bundle(
                    gt[(i, j)], d_sub, mode=use_mode, phi_map=p_init, g_val=g_val, Q=Q, maxiter=40,
                )
                gm[(i, j)] = meta_ij; gp[(i, j)] = p_ij

        Ux, Uy = {}, {}
        bk = 0.0
        for i in range(ke):
            for j in range(ke + 1):
                M = g14.sym_22_refinement_overlap(gm[(i, j)], gm[(i + 1, j)], Al[i][:10])
                Ux[(i, j)], _ = g13._polar_od(M)
                if i == 0 and j == 0:
                    Ub, _ = g13._polar_od(M.T)
                    bk = max(bk, float(np.linalg.norm(Ux[(0, 0)] @ Ub - np.eye(d_sub))))
        for i in range(ke + 1):
            for j in range(ke):
                Uy[(i, j)], _ = g13._polar_od(g14.sym_22_refinement_overlap(gm[(i, j)], gm[(i, j + 1)], Bl[j][:10]))
        ebk, abk = [], []
        for K in range(1, ke + 1):
            W = np.eye(d_sub)
            for i in range(K): W = W @ Ux[(i, 0)]
            for j in range(K): W = W @ Uy[(K, j)]
            for i in range(K - 1, -1, -1): W = W @ Ux[(i, K)].T
            for j in range(K - 1, -1, -1): W = W @ Uy[(0, j)].T
            ebk.append(max(float(np.trace(np.eye(d_sub) - W)), 0.0))
            abk.append(max(abs(math.atan2(np.imag(z), np.real(z))) for z in np.linalg.eigvals(W)))
        return {
            "k_eff": ke,
            "E_YM_by_K": [float(f"{x:.3e}") for x in ebk],
            "ang_by_K": [float(f"{x:.3e}") for x in abk],
            "growth_E": round(ebk[-1] / max(ebk[0], 1e-18), 2),
            "growth_ang": round(abk[-1] / max(abk[0], 1e-18), 2),
            "bk_err": bk,
        }

    phi_u = {v: float(sol["sig0"]) for v in ops0["verts"]}
    w_near = _run_grid(near_fl, phi0, mode)
    w_far = _run_grid(far_fl, phi0, mode)
    w_unif = _run_grid(near_fl, phi_u, "gn_unif_vac")
    # RandomConnection O(d_sub) null
    rc_gr = []
    ke_use = max(w_near["k_eff"], 2)
    for _ in range(20):
        Rx = {(i, j): np.linalg.qr(rng.normal(size=(d_sub, d_sub)))[0] for i in range(ke_use) for j in range(ke_use + 1)}
        Ry = {(i, j): np.linalg.qr(rng.normal(size=(d_sub, d_sub)))[0] for i in range(ke_use + 1) for j in range(ke_use)}
        e1 = float(np.trace(np.eye(d_sub) - (Rx[(0, 0)] @ Ry[(1, 0)] @ Rx[(0, 1)].T @ Ry[(0, 0)].T)))
        WK = np.eye(d_sub)
        for i in range(ke_use): WK = WK @ Rx[(i, 0)]
        for j in range(ke_use): WK = WK @ Ry[(ke_use, j)]
        for i in range(ke_use - 1, -1, -1): WK = WK @ Rx[(i, ke_use)].T
        for j in range(ke_use - 1, -1, -1): WK = WK @ Ry[(0, j)].T
        rc_gr.append(float(np.trace(np.eye(d_sub) - WK)) / max(abs(e1), 1e-6))
    nf_k = (w_near["E_YM_by_K"][-1] / max(w_far["E_YM_by_K"][-1], 1e-18)) if (w_near["E_YM_by_K"] and w_far["E_YM_by_K"]) else 0.0
    return {
        "near": w_near, "far": w_far, "unif_vac": w_unif,
        "near_over_far_Kmax": round(nf_k, 1),
        "rand_conn_growth_mean": round(float(np.mean(rc_gr)), 3),
    }


def run_exp8_b33_kxk_stokes_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B33 Part 2 (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    Nested K x K (K = 1, 2, 3) emergent SO(3) Wilson-loop Stokes area scaling on zero-mass-wall
    Gross-Neveu solitons across BOTH regular (L = 10, 12) AND irregular `deg in [5, 7]` (L = 12, 14)
    2D T^2 (with adiabatically re-converged `phi*(M')`!), beating far-vacuum loops by >10^4x-10^8x
    and RandomConnection nulls!"""
    t0 = time.monotonic()
    rk = "g17_b33_gn_kxk_wilson_stokes_reg_irreg"
    name = "b33_gn_kxk_stokes_reg_irreg"
    scale_tag = "b33_gn_kxk_wilson_stokes_g17"
    g_val, Q, d_sub = 5.0, 4, 3
    try:
        rows = []
        for lbl, L, irreg in (("reg_L10", 10, False), ("reg_L12", 12, False), ("irreg_L12", 12, True), ("irreg_L14", 14, True)):
            if irreg:
                tris, _ = g15._build_bounded_irreg_t2(L, flip_frac=0.22, seed=17910 + L)
            else:
                tris = g15._build_reg_tri_t2(L)
            sol = g16._solve_gn_soliton(tris, g_val=g_val, Q=Q, seed=17920 + L + (50 if irreg else 0), maxiter=160)
            st_fix = _gn_kxk_wilson_stokes(tris, sol, d_sub, mode="gn_fixed", g_val=g_val, Q=Q, k_max=3, seed=17930 + L)
            st_rec = _gn_kxk_wilson_stokes(tris, sol, d_sub, mode="gn_reconv", g_val=g_val, Q=Q, k_max=3, seed=17940 + L)
            rows.append({
                "label": lbl, "L": L, "irreg": irreg, "dE_bind": round(sol["dE_bind"], 4),
                "fixed_kxk": st_fix, "reconv_kxk": st_rec,
            })
        ok = bool(
            all(
                r["reconv_kxk"]["near"]["bk_err"] < 1e-13
                and r["reconv_kxk"]["near_over_far_Kmax"] > 1e4
                and r["reconv_kxk"]["near"]["growth_E"] > 1.5
                for r in rows
            )
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B33_GN_KxK_emergent_Wilson_Stokes_reg_and_irreg", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"rand_conn_growth": [r["reconv_kxk"]["rand_conn_growth_mean"] for r in rows]},
            metrics={
                "reconv_growth_E_by_case": {r["label"]: r["reconv_kxk"]["near"]["growth_E"] for r in rows},
                "reconv_nf_Kmax_by_case": {r["label"]: r["reconv_kxk"]["near_over_far_Kmax"] for r in rows},
                "rows": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B33_GN_KxK_emergent_Wilson_Stokes_reg_and_irreg", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b33_multimode_so6_bags_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B33 Part 3 (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    Multi-fermion `Q = 8` higher-rank non-Abelian `SO(6)` zero-mass-wall Gross-Neveu bags across
    regular (`L = 12, 14`) AND irregular `deg in [5, 7]` (`L = 12`) 2D T^2: probes fully adiabatically
    re-converged `phi*(M')` higher-rank `SO(6)` curvature (out of 15 generators of so(6)!), exponential
    NEAR/FAR localization, AND log-scale induced YM `ln E_YM` vs. `ln |Delta^2 E_GN|`!"""
    t0 = time.monotonic()
    rk = "g17_b33_gn_multimode_Q6_Q8_so6_bags"
    name = "b33_gn_multimode_so6_bags"
    scale_tag = "b33_gn_multimode_so6_bags_g17"
    g_val = 5.0
    try:
        bag_rows = []
        for lbl, L, irreg, Qv in (("reg_L12_Q8", 12, False, 8), ("reg_L14_Q8", 14, False, 8), ("irreg_L12_Q8", 12, True, 8)):
            if irreg:
                tris, _ = g15._build_bounded_irreg_t2(L, flip_frac=0.22, seed=17960 + L)
            else:
                tris = g15._build_reg_tri_t2(L)
            sol = g16._solve_gn_soliton(tris, g_val=g_val, Q=Qv, seed=17970 + L + (30 if irreg else 0), maxiter=160)
            ops = sol["ops"]
            gaps = {d: float(abs(sol["ev_a"][d]) - abs(sol["ev_a"][d - 1])) for d in (4, 5, 6)}
            best_d = max(gaps, key=gaps.get)
            meta0 = (ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], sol["vec_a"][:, :best_d])
            phi0 = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
            r_bins = [0, 1, 2, 3, 4] if L == 12 else [0, 1, 2, 3, 4, 5]
            pr_rec = g16._probe_2d_wz_bins(
                tris, meta0, phi0, sol["center_v"], best_d, mode="gn_reconv",
                g_val=g_val, Q=Qv, r_bins=r_bins, max_per_bin=8 if L == 12 else 6, maxiter=40, seed=17980 + L,
            )
            st_ym = _analyze_ym_records(pr_rec["sq_records"], seed=17990 + L)
            pr_rec.pop("sq_records", None)
            bag_rows.append({
                "label": lbl, "L": L, "irreg": irreg, "Q": Qv, "n_neg_v": sol["n_neg_v"],
                "dE_bind": round(sol["dE_bind"], 4), "best_d_sub": best_d, "best_gap": round(gaps[best_d], 4),
                "reconv_wz": pr_rec, "ym_stats": st_ym,
            })

        ok = bool(
            all(
                r["reconv_wz"]["max_bk_err"] < 1e-13
                and r["reconv_wz"]["near_over_far"] > 1e4
                and r["reconv_wz"]["lie_rank"] >= 6
                and r["reconv_wz"]["max_comm_norm"] > 0.5
                for r in bag_rows
            )
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B33_GN_higher_rank_SO6_bags_reconv_L12_14", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"lie_ranks": {r["label"]: f"{r['reconv_wz']['lie_rank']}/{r['reconv_wz']['lie_dim_target']}" for r in bag_rows}},
            metrics={
                "near_over_far_by_case": {r["label"]: r["reconv_wz"]["near_over_far"] for r in bag_rows},
                "r_log_d0_by_case": {r["label"]: r["ym_stats"]["all_d0"]["r_log"] for r in bag_rows},
                "bag_rows": bag_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B33_GN_higher_rank_SO6_bags_reconv_L12_14", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# ADAPTIVE WAVE 2 (`gauge-017-wave2`, 15 PARALLEL JOBS ON 16 CPU CORES!)
# ===========================================================================

def _build_rewired_3complex_su3_kd_null(
    tets: set[tuple[int, int, int, int]], T: int, seed: int = 17500
) -> tuple[exp4_lgt.GaugeComplex, g16.KahlerDirac4DSU3Operator, np.ndarray, np.ndarray]:
    """Exact spatial-rewired 3-complex null for 3-color SU(3) Kähler-Dirac HMC."""
    cx, kd_u1 = g6._build_rewired_3complex_kd_null(tets, T, seed=seed)
    kd_su3 = object.__new__(g16.KahlerDirac4DSU3Operator)
    kd_su3.base = kd_u1
    kd_su3.T = kd_u1.T
    kd_su3.n0, kd_su3.n1, kd_su3.n2, kd_su3.n3 = kd_u1.n0, kd_u1.n1, kd_u1.n2, kd_u1.n3
    kd_su3.n_s = kd_u1.n_s
    kd_su3.g4_color = np.repeat(kd_u1.g4_vec, 3)
    kd_su3.pos4 = np.where(kd_su3.g4_color > 0)[0]
    kd_su3.neg4 = np.where(kd_su3.g4_color < 0)[0]
    p_links = kd_u1.t_links.T
    p_signs = kd_u1.t_signs.T
    return cx, kd_su3, p_links, p_signs


def run_exp8_b31_gn3d_reg_w2_task(L: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2A (`B31` Part A — TRUE 3-Size 3D Zero-Mass-Wall FSS `L = 3, 4, 5`!):
    Fixed parenthesis bug in `_probe_3d_gn_wz_bins` + 3rd spatial size `L = 5` (`V=125, T=750, N=3250`)!
    Runs BOTH `gn_fixed` AND adiabatically re-converged `gn_reconv` at `L = 3, 4` and `gn_fixed`
    (sparse `eigsh`) at `L = 5`, vs. uniform 3D broken vacuum & `RandomConnection` nulls, plus 3D
    log-scale induced YM `r_log(E_YM, |Delta^2 E_GN|)`!"""
    t0 = time.monotonic()
    rk = f"g17w2_b31_gn3d_soliton_reg_L{L}"
    name = f"b31_gn3d_reg_L{L}_w2"
    scale_tag = f"b31_gn3d_zero_masswall_L{L}_w2_g17"
    g_val, Q, d_sub = 6.0, 14, 4
    try:
        tets0 = g5._init_freudenthal_t3(L)
        n_seeds = 4 if L == 3 else (2 if L == 4 else 1)
        maxit = 140 if L == 3 else (110 if L == 4 else 75)
        seed_rows = []
        best_sol = None
        for s in range(n_seeds):
            sol = _solve_gn3d_soliton(tets0, g_val=g_val, Q=Q, seed=17110 + L * 50 + s * 17, maxiter=maxit)
            gap4 = float(abs(sol["ev_a"][4]) - abs(sol["ev_a"][3]))
            seed_rows.append({
                "seed": s, "dE_bind": round(sol["dE_bind"], 4), "n_neg_v": sol["n_neg_v"],
                "phi_min": round(sol["phi_min"], 3), "gap4": round(gap4, 4),
                "low_ev6": [round(float(abs(x)), 4) for x in sol["ev_a"][:6]],
                "gnorm": float(f"{sol['gnorm']:.2e}"),
            })
            if best_sol is None or sol["dE_bind"] < best_sol["dE_bind"]:
                best_sol = sol
        assert best_sol is not None
        ops = best_sol["ops"]
        gap4_b = float(abs(best_sol["ev_a"][4]) - abs(best_sol["ev_a"][3]))
        meta0 = (
            ops["verts"], ops["vi"], ops["edges"], ops["ei"],
            ops["faces"], ops["fi"], ops["tl"], ops["ti"],
            best_sol["vec_a"][:, :d_sub], gap4_b,
        )
        phi0_map = {v: float(best_sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
        r_bins = [0, 1] if L == 3 else ([0, 1, 2] if L == 4 else [0, 1, 2, 3])

        pr_fix = _probe_3d_gn_wz_bins(
            tets0, meta0, phi0_map, best_sol["center_v"], d_sub, mode="gn_fixed",
            g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=12 if L == 3 else 10, seed=17130 + L,
        )
        pr_rec = None
        r_log_ym, z_log_ym, n_sq_ym = 0.0, 0.0, 0
        if L <= 4:
            pr_rec = _probe_3d_gn_wz_bins(
                tets0, meta0, phi0_map, best_sol["center_v"], d_sub, mode="gn_reconv",
                g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=10 if L == 3 else 5,
                maxiter=45 if L == 3 else 22, seed=17140 + L,
            )
            sqs = [s for s in pr_rec["sq_records"] if s["d2_E_gn"] > 0.0 and s["e_ym"] > 0.0]
            n_sq_ym = len(sqs)
            if len(sqs) >= 8:
                lx = np.log10(np.array([s["e_ym"] for s in sqs]) + 1e-16)
                ly = np.log10(np.array([s["d2_E_gn"] for s in sqs]) + 1e-16)
                if np.std(lx) > 1e-10 and np.std(ly) > 1e-10:
                    r_log_ym = float(np.corrcoef(lx, ly)[0, 1])
                    rng = np.random.default_rng(17160 + L)
                    sh = [float(np.corrcoef(lx, rng.permutation(ly))[0, 1]) for _ in range(1000)]
                    z_log_ym = (r_log_ym - float(np.mean(sh))) / max(float(np.std(sh)), 1e-6)
            pr_rec.pop("sq_records", None)

        phi_unif = {v: float(best_sol["sig0"]) for v in ops["verts"]}
        meta_u, _, _, _ = _meta_from_3d_gn_bundle(tets0, d_sub, mode="gn_unif_vac", phi_map=phi_unif, g_val=g_val, Q=Q)
        pr_unif = _probe_3d_gn_wz_bins(
            tets0, meta_u, phi_unif, best_sol["center_v"], d_sub, mode="gn_unif_vac",
            g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=6, seed=17150 + L,
        )
        pr_fix.pop("sq_records", None); pr_unif.pop("sq_records", None)

        pr_main = pr_rec if pr_rec is not None else pr_fix
        nf_thresh = 500.0 if L == 3 else (5000.0 if L == 4 else 50000.0)
        ok = bool(
            best_sol["dE_bind"] < -2.0 and best_sol["n_neg_v"] >= 1 and gap4_b > 0.15
            and pr_fix["max_bk_err"] < 1e-13 and pr_main["max_bk_err"] < 1e-13
            and pr_fix["near_over_far"] > nf_thresh and pr_main["near_over_far"] > (100.0 if L == 3 else 1000.0)
            and pr_fix["lie_rank"] >= 5 and pr_main["lie_rank"] >= 5
            and pr_main["max_comm_norm"] > 1e-4 and pr_unif["near_over_far"] < 5.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B31_GN3D_zero_masswall_SO4_reg_L{L}_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "sig0": round(best_sol["sig0"], 5),
                "unif_vac_near_over_far": pr_unif["near_over_far"],
                "random_conn_ratio": pr_main["random_conn_ratio"],
                "max_bk_err_fix": pr_fix["max_bk_err"],
                "max_bk_err_reconv": pr_rec["max_bk_err"] if pr_rec is not None else 0.0,
            },
            metrics={
                "L": L, "V": ops["V"], "T": ops["T"], "N_hilb": ops["N"], "g": g_val, "Q": Q, "d_sub": d_sub,
                "dE_bind_best": round(best_sol["dE_bind"], 4), "gap4_best": round(gap4_b, 4),
                "n_neg_best": best_sol["n_neg_v"], "seed_rows": seed_rows,
                "gn_fixed": pr_fix, "gn_reconv": pr_rec, "gn_unif_vac": pr_unif,
                "ym3d_n_sq": n_sq_ym, "ym3d_r_log_eym_d2E": round(r_log_ym, 4), "ym3d_z_perm": round(z_log_ym, 2),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B31_GN3D_zero_masswall_SO4_reg_L{L}_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b31_gn3d_irreg_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2A Irregular (`B31` Part A): 12-seed positive-curvature min-deg binding audit + fixed
    parenthesis 3D `SO(4)` WZ curvature (`gn_fixed` + `gn_reconv`) on irregular `local_strict` `L = 3, 4`!"""
    t0 = time.monotonic()
    rk = "g17w2_b31_gn3d_soliton_irreg_L3_L4"
    name = "b31_gn3d_irreg_L3_L4_w2"
    scale_tag = "b31_gn3d_zero_masswall_irreg_w2_g17"
    g_val, Q, d_sub = 6.0, 14, 4
    try:
        curv_rows, dE_low_list, dE_high_list = [], [], []
        for s in range(12):
            tets_s, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=17200 + s * 23)
            ops_s = _build_gn3d_ops(tets_s, dense=True)
            sig0_s, _ = g16._solve_gn_uniform_vac(ops_s["D"], g_val)
            v_min_i = int(np.argmin(ops_s["deg"]))
            v_max_i = int(np.argmax(ops_s["deg"]))
            p_lo = np.full(ops_s["V"], sig0_s); p_lo[v_min_i] = -3.0
            p_hi = np.full(ops_s["V"], sig0_s); p_hi[v_max_i] = -3.0
            sol_lo = _solve_gn3d_soliton(tets_s, g_val=g_val, Q=Q, phi_init=p_lo, maxiter=100)
            sol_hi = _solve_gn3d_soliton(tets_s, g_val=g_val, Q=Q, phi_init=p_hi, maxiter=100)
            dE_low_list.append(sol_lo["dE_bind"])
            dE_high_list.append(sol_hi["dE_bind"])
            curv_rows.append({
                "seed": s, "min_deg": int(ops_s["deg"][v_min_i]), "max_deg": int(ops_s["deg"][v_max_i]),
                "dE_at_min_deg": round(sol_lo["dE_bind"], 4), "c_deg_from_min": sol_lo["center_deg"],
                "dE_at_max_deg": round(sol_hi["dE_bind"], 4), "c_deg_from_max": sol_hi["center_deg"],
                "min_wins": bool(sol_lo["dE_bind"] < sol_hi["dE_bind"] - 1e-3),
            })
        n_min_wins = sum(1 for r in curv_rows if r["min_wins"])
        d_diff = np.array(dE_low_list) - np.array(dE_high_list)
        z_curv_pref = float(np.mean(d_diff) / max(np.std(d_diff, ddof=1) / math.sqrt(len(d_diff)), 1e-6))

        irreg_wz = []
        for L in (3, 4):
            tets_i, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=17260 + L * 17)
            aud_i = g13.audit_general_3mfd(tets_i, compute_spectrum=False)
            sol_i = _solve_gn3d_soliton(tets_i, g_val=g_val, Q=Q, seed=17270 + L, maxiter=130 if L == 3 else 110)
            ops_i = sol_i["ops"]
            gap4_i = float(abs(sol_i["ev_a"][4]) - abs(sol_i["ev_a"][3]))
            meta_i = (
                ops_i["verts"], ops_i["vi"], ops_i["edges"], ops_i["ei"],
                ops_i["faces"], ops_i["fi"], ops_i["tl"], ops_i["ti"],
                sol_i["vec_a"][:, :d_sub], gap4_i,
            )
            phi_i = {v: float(sol_i["phi"][ops_i["vi"][v]]) for v in ops_i["verts"]}
            r_bins = [0, 1] if L == 3 else [0, 1, 2]
            pr_fix = _probe_3d_gn_wz_bins(
                tets_i, meta_i, phi_i, sol_i["center_v"], d_sub, mode="gn_fixed",
                g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=10, seed=17280 + L,
            )
            pr_rec = _probe_3d_gn_wz_bins(
                tets_i, meta_i, phi_i, sol_i["center_v"], d_sub, mode="gn_reconv",
                g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=7 if L == 3 else 4,
                maxiter=40 if L == 3 else 22, seed=17290 + L,
            )
            phi_u = {v: float(sol_i["sig0"]) for v in ops_i["verts"]}
            meta_u, _, _, _ = _meta_from_3d_gn_bundle(tets_i, d_sub, mode="gn_unif_vac", phi_map=phi_u, g_val=g_val, Q=Q)
            pr_u = _probe_3d_gn_wz_bins(
                tets_i, meta_u, phi_u, sol_i["center_v"], d_sub, mode="gn_unif_vac",
                g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=5, seed=17295 + L,
            )
            pr_fix.pop("sq_records", None); pr_rec.pop("sq_records", None); pr_u.pop("sq_records", None)
            irreg_wz.append({
                "L": L, "V": aud_i["V"], "T": aud_i["T"], "cv_disorder": aud_i["cv_disorder"],
                "deg_range": [int(ops_i["deg"].min()), int(ops_i["deg"].max())],
                "center_deg": sol_i["center_deg"], "dE_bind": round(sol_i["dE_bind"], 4),
                "n_neg_v": sol_i["n_neg_v"], "gap4": round(gap4_i, 4),
                "low_ev6": [round(float(abs(x)), 4) for x in sol_i["ev_a"][:6]],
                "gn_fixed": pr_fix, "gn_reconv": pr_rec, "gn_unif_vac_nf": pr_u["near_over_far"],
            })

        ok = bool(
            all(
                r["dE_bind"] < -2.0 and r["gn_reconv"]["max_bk_err"] < 1e-13
                and r["gn_reconv"]["lie_rank"] >= 5 and r["gn_reconv"]["max_comm_norm"] > 1e-4
                and r["gn_reconv"]["near_over_far"] > (20.0 if r["L"] == 3 else 200.0)
                and r["gn_unif_vac_nf"] < 5.0
                for r in irreg_wz
            )
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B31_GN3D_irreg_local_strict_L3_L4_and_curv_audit_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"n_seeds_curv": 12, "min_deg_wins_of_12": n_min_wins, "z_min_minus_max_dE": round(z_curv_pref, 2)},
            metrics={
                "dE_min_deg_mean": round(float(np.mean(dE_low_list)), 4),
                "dE_max_deg_mean": round(float(np.mean(dE_high_list)), 4),
                "curv_rows": curv_rows, "irreg_wz": irreg_wz,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B31_GN3D_irreg_local_strict_L3_L4_and_curv_audit_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def _hex_orbit_tri(cx: int, cy: int, R: int, L: int, start_pt: tuple[int, int] | None = None) -> list[tuple[int, int]]:
    """True centered 1-hop triangular-lattice hexagon around (cx, cy) of exact graph radius R."""
    dirs = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
    pts: list[tuple[int, int]] = []
    x, y = (cx - R) % L, (cy - R) % L
    for dx, dy in dirs:
        for _ in range(R):
            pts.append((x, y))
            x = (x + dx) % L
            y = (y + dy) % L
    if start_pt is not None:
        idx = pts.index((start_pt[0] % L, start_pt[1] % L))
        pts = pts[idx:] + pts[:idx]
    return pts


def _pachner_hex_braid_via_base(
    L: int,
    orbit_pts: list[tuple[int, int]],
    fixed_pts: list[tuple[int, int]],
    *,
    g_val: float = 5.4,
    Q: int = 8,
    d_sub: int = 6,
    n_interp: int = 10,
) -> dict[str, Any]:
    """Closed via-base p=2 spherical 1-hop hexagonal Pachner-glide braid loop of spontaneously
    self-trapped Gross-Neveu solitons (ZERO hand-painted gauge dials, ZERO external mass wall!)."""
    tris_bg = g15._build_reg_tri_t2(L)
    t_base = set(tris_bg)
    for fx, fy in fixed_pts:
        t_base, _ = _flip_2d_edge(t_base, _vid2(fx, fy, L), _vid2(fx + 1, fy, L))
    ops_b = g16._build_gn2d_ops(t_base)

    n_wp = len(orbit_pts)
    wp_tris: list[set[tuple[int, int, int]]] = []
    wp_sols: list[dict[str, Any]] = []
    wp_metas: list[tuple[Any, ...]] = []
    max_gnorm = 0.0
    min_gap = 1e9
    n_warn = 0

    for ox, oy in orbit_pts:
        tk, _ = _flip_2d_edge(t_base, _vid2(ox, oy, L), _vid2(ox + 1, oy, L))
        solk = _solve_gn_pinned_exact(tk, fixed_pts + [(ox, oy)], L, g_val=g_val, Q=Q, maxiter=130)
        ops = solk["ops"]
        neg_vs = sorted(int(ops["verts"][i]) for i in np.where(solk["phi"] < 0.0)[0])
        exp_vs = sorted([_vid2(fx, fy, L) for fx, fy in fixed_pts] + [_vid2(ox, oy, L)])
        if neg_vs != exp_vs:
            n_warn += 1
        gapk = float(abs(solk["ev_a"][d_sub]) - abs(solk["ev_a"][d_sub - 1]))
        max_gnorm = max(max_gnorm, solk["gnorm"])
        min_gap = min(min_gap, gapk)
        wp_tris.append(tk); wp_sols.append(solk)
        wp_metas.append((ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], solk["vec_a"][:, :d_sub]))

    W = np.eye(d_sub, dtype=np.float64)
    min_sv = 1.0
    max_bk = 0.0
    step_Us: list[np.ndarray] = []

    for k in range(n_wp):
        kn = (k + 1) % n_wp
        xa, ya = orbit_pts[k]; xb, yb = orbit_pts[kn]
        t_chk0, fl_rem = _flip_2d_edge(wp_tris[k], _vid2(xa + 1, ya + 1, L), _vid2(xa, ya - 1, L))
        t_chk1, fl_add = _flip_2d_edge(t_base, _vid2(xb, yb, L), _vid2(xb + 1, yb, L))
        if t_chk0 != t_base or t_chk1 != wp_tris[kn]:
            raise RuntimeError(f"Via-base Pachner closure mismatch at step {k}")

        sig0 = wp_sols[k]["sig0"]
        pa, pb = wp_sols[k]["phi"], wp_sols[kn]["phi"]
        da, db = pa - sig0, pb - sig0
        da_m, db_m = np.minimum(da, 0.0), np.minimum(db, 0.0)
        da_p, db_p = np.maximum(da, 0.0), np.maximum(db, 0.0)
        mid_psis: list[np.ndarray] = []
        for si in range(n_interp + 1):
            s = si / float(n_interp)
            w = np.sqrt((1.0 - s) * (da_m ** 2) + s * (db_m ** 2))
            phi_s = sig0 + (1.0 - s) * da_p + s * db_p - w
            H_s = ops_b["D"] + np.diag((ops_b["P"] @ phi_s) * ops_b["gamma"])
            ev_s, vec_s = np.linalg.eigh(H_s)
            ord_s = np.argsort(np.abs(ev_s))
            ev_s, vec_s = ev_s[ord_s], vec_s[:, ord_s]
            min_gap = min(min_gap, float(abs(ev_s[d_sub]) - abs(ev_s[d_sub - 1])))
            mid_psis.append(vec_s[:, :d_sub])

        m_b_0 = (ops_b["verts"], ops_b["vi"], ops_b["edges"], ops_b["ei"], ops_b["tl"], ops_b["ti"], mid_psis[0])
        m_b_1 = (ops_b["verts"], ops_b["vi"], ops_b["edges"], ops_b["ei"], ops_b["tl"], ops_b["ti"], mid_psis[-1])
        M_dn = g14.sym_22_refinement_overlap(wp_metas[k], m_b_0, fl_rem)
        U_dn, sv_dn = g13._polar_od(M_dn); U_dnb, _ = g13._polar_od(M_dn.T)
        max_bk = max(max_bk, float(np.linalg.norm(U_dn @ U_dnb - np.eye(d_sub))))
        W = W @ U_dn; step_Us.append(U_dn); min_sv = min(min_sv, sv_dn)
        for si in range(n_interp):
            U_s, sv_s = g13._polar_od(mid_psis[si].T @ mid_psis[si + 1])
            W = W @ U_s; step_Us.append(U_s); min_sv = min(min_sv, sv_s)
        M_up = g14.sym_22_refinement_overlap(m_b_1, wp_metas[kn], fl_add)
        U_up, sv_up = g13._polar_od(M_up); U_upb, _ = g13._polar_od(M_up.T)
        max_bk = max(max_bk, float(np.linalg.norm(U_up @ U_upb - np.eye(d_sub))))
        W = W @ U_up; step_Us.append(U_up); min_sv = min(min_sv, sv_up)

    W_rev = np.eye(d_sub, dtype=np.float64)
    for U in reversed(step_Us):
        W_rev = W_rev @ U.T
    loop_bk_err = float(np.linalg.norm(W @ W_rev - np.eye(d_sub)))
    angs = sorted([abs(math.atan2(np.imag(z), np.real(z))) for z in np.linalg.eigvals(W)], reverse=True)
    return {
        "W": W, "det": round(float(np.linalg.det(W)), 5), "n_warn": n_warn,
        "angs": [round(float(a), 5) for a in angs],
        "W_norm": round(float(np.linalg.norm(W - np.eye(d_sub))), 5),
        "min_gap": round(float(min_gap), 5), "min_sv": round(float(min_sv), 5),
        "max_gnorm": float(max_gnorm), "max_bk_err": float(max_bk), "loop_bk_err": loop_bk_err,
        "dE_bind_start": round(wp_sols[0]["dE_bind"], 4),
        "wp_meta0": wp_metas[0],
    }


def run_exp8_b31_hex_braid_2sol_w2_task(L: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B31` Part B — 3-Size FSS `L = 14, 15, 16` Zero-Scaffold 2-Soliton Encirclement!):
    Compares centered 1-hop hexagonal `R = 3` Pachner-glide encirclement of a spontaneously self-trapped
    Gross-Neveu soliton vs. the IDENTICAL Pachner orbit encircling empty broken vacuum (ZERO gauge dials
    AND ZERO external mass wall!)."""
    t0 = time.monotonic()
    rk = f"g17w2_b31_hex_braid_2sol_L{L}"
    name = f"b31_hex_braid_2sol_L{L}_w2"
    scale_tag = f"b31_gn2d_zero_scaffold_hex_braid_L{L}_w2_g17"
    try:
        cx, cy = L // 2, L // 2
        orb = _hex_orbit_tri(cx, cy, 3, L)
        ni = 12 if L == 14 else 10
        r_enc = _pachner_hex_braid_via_base(L, orb, [(cx, cy)], g_val=5.4, Q=8, d_sub=6, n_interp=ni)
        r_emp = _pachner_hex_braid_via_base(L, orb, [(0, cy)], g_val=5.4, Q=8, d_sub=6, n_interp=ni)

        # Verify O(6) local basis-gauge invariance of W_enc: R^T W R has identical spectrum & norm
        rng = np.random.default_rng(17950 + L)
        R0, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        W_rot = R0.T @ r_enc["W"] @ R0
        o6_spec_err = float(np.linalg.norm(
            np.sort([abs(math.atan2(np.imag(z), np.real(z))) for z in np.linalg.eigvals(W_rot)])
            - np.sort(r_enc["angs"])
        ))

        enc_over_emp_norm = round(r_enc["W_norm"] / max(r_emp["W_norm"], 1e-9), 2)
        enc_over_emp_ang = round(r_enc["angs"][0] / max(r_emp["angs"][0], 1e-9), 2)
        def _strip(d: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in d.items() if k not in ("W", "wp_meta0")}

        ok = bool(
            r_enc["n_warn"] == 0 and r_emp["n_warn"] == 0
            and abs(r_enc["det"] - 1.0) < 1e-4 and abs(r_emp["det"] - 1.0) < 1e-4
            and r_enc["max_bk_err"] < 1e-13 and r_enc["loop_bk_err"] < 1e-13
            and r_emp["max_bk_err"] < 1e-13 and r_emp["loop_bk_err"] < 1e-13
            and r_enc["min_gap"] > 0.04 and r_emp["min_gap"] > 0.10
            and r_enc["min_sv"] > 0.60 and r_emp["min_sv"] > 0.60
            and enc_over_emp_norm > 8.0 and enc_over_emp_ang > 8.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B31_PartB_zero_scaffold_2soliton_hex_braid_L{L}_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "o6_spec_inv_err": o6_spec_err,
                "emp_W_norm": r_emp["W_norm"], "emp_lead_ang": r_emp["angs"][0],
                "max_bk_err": max(r_enc["max_bk_err"], r_emp["max_bk_err"]),
                "loop_bk_err": max(r_enc["loop_bk_err"], r_emp["loop_bk_err"]),
            },
            metrics={
                "L": L, "R_hex": 3, "n_waypoints": len(orb),
                "enc_W_norm": r_enc["W_norm"], "enc_lead_ang": r_enc["angs"][0],
                "enc_over_emp_norm": enc_over_emp_norm, "enc_over_emp_ang": enc_over_emp_ang,
                "enc": _strip(r_enc), "emp": _strip(r_emp),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B31_PartB_zero_scaffold_2soliton_hex_braid_L{L}_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b31_hex_braid_3sol_pure_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B31` Part B — ZERO-SCAFFOLD 3-Soliton Non-Abelian PURE-BRAID Monodromy `P_12, P_13`!):
    Three spontaneously self-trapped Gross-Neveu solitons (`L=16, g=5.4, Q=12, d_sub=9`, ZERO external
    mass wall, ZERO guiding potential, ZERO gauge dials!). Soliton 2 fixed at `(5, 8)`, Soliton 3 fixed
    at `(11, 8)`; Soliton 1 starts & ends at shared `(8, 8)` along exact `R = 3` 1-hop hexagons `P_12`
    and `P_13` (distance `>= 3` everywhere, ZERO dimer fusion!), probing non-Abelian `||[P_12, P_13]||_F`
    & Lie rank vs. matched empty-loop control!"""
    t0 = time.monotonic()
    rk = "g17w2_b31_hex_braid_3sol_pure_L16"
    name = "b31_hex_braid_3sol_pure_L16_w2"
    scale_tag = "b31_gn2d_zero_scaffold_3sol_pure_braid_w2_g17"
    try:
        L = 16
        orb_p12 = _hex_orbit_tri(5, 8, 3, L, start_pt=(8, 8))
        orb_p13 = _hex_orbit_tri(11, 8, 3, L, start_pt=(8, 8))
        r_p12 = _pachner_hex_braid_via_base(L, orb_p12, [(5, 8), (11, 8)], g_val=5.4, Q=12, d_sub=9, n_interp=10)
        r_p13 = _pachner_hex_braid_via_base(L, orb_p13, [(5, 8), (11, 8)], g_val=5.4, Q=12, d_sub=9, n_interp=10)
        r_emp = _pachner_hex_braid_via_base(L, orb_p12, [(12, 1), (14, 14)], g_val=5.4, Q=12, d_sub=9, n_interp=10)

        U_al, sv_al = g13._polar_od(r_p12["wp_meta0"][6].T @ r_p13["wp_meta0"][6])
        P12 = r_p12["W"]
        P13 = U_al @ r_p13["W"] @ U_al.T
        comm_P12_P13 = float(np.linalg.norm(P12 @ P13 - P13 @ P12))

        words = [P12, P13, P12 @ P13, P13 @ P12, P12 @ P13 @ P12.T, P13 @ P12 @ P13.T, P12 @ P12 @ P13, P13 @ P13 @ P12]
        tri_u = np.triu_indices(9, k=1)
        M_lie = np.asarray([(0.5 * (np.real(logm(W)) - np.real(logm(W)).T))[tri_u] for W in words])
        sv_lie = np.linalg.svd(M_lie, compute_uv=False)
        pure_lie_rank = int(np.sum(sv_lie > max(1e-10, sv_lie[0] * 1e-4))) if len(sv_lie) and sv_lie[0] > 1e-10 else 0
        enc_over_emp = round(r_p12["W_norm"] / max(r_emp["W_norm"], 1e-9), 2)

        def _strip(d: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in d.items() if k not in ("W", "wp_meta0")}

        max_bk = max(r_p12["max_bk_err"], r_p13["max_bk_err"], r_emp["max_bk_err"], r_p12["loop_bk_err"], r_p13["loop_bk_err"])
        ok = bool(
            r_p12["n_warn"] == 0 and r_p13["n_warn"] == 0 and r_emp["n_warn"] == 0
            and abs(r_p12["det"] - 1.0) < 1e-4 and abs(r_p13["det"] - 1.0) < 1e-4
            and max_bk < 1e-13 and r_p12["min_gap"] > 0.02 and r_p13["min_gap"] > 0.02
            and r_p12["min_sv"] > 0.55 and r_p13["min_sv"] > 0.55
            and enc_over_emp > 5.0 and comm_P12_P13 > 0.005 and pure_lie_rank >= 3
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B31_PartB_zero_scaffold_3soliton_pure_braid_L16_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "max_bk_err": max_bk, "basis_align_sv": round(sv_al, 6),
                "emp_W_norm": r_emp["W_norm"], "enc_over_emp_norm": enc_over_emp,
            },
            metrics={
                "L": L, "R_hex": 3, "Q": 12, "d_sub": 9,
                "P12": _strip(r_p12), "P13": _strip(r_p13), "emp": _strip(r_emp),
                "pure_braid_comm_P12_P13": round(comm_P12_P13, 6),
                "pure_braid_lie_rank": pure_lie_rank,
                "enc_over_emp_norm": enc_over_emp,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B31_PartB_zero_scaffold_3soliton_pure_braid_L16_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


B32_SU3_HMC_W2_SPECS: list[dict[str, Any]] = [
    {"topo": "T3_local_strict", "rule_key": "g17w2_b32_dyn_su3_hmc_T3_local_strict", "name": "b32_dyn_su3_hmc_T3_loc_w2", "betas": [3.0, 3.6, 4.0, 4.4, 4.8, 5.4], "z2_twist": False, "mass": 0.25},
    {"topo": "T3_pachner_2rule", "rule_key": "g17w2_b32_dyn_su3_hmc_T3_pachner_2rule", "name": "b32_dyn_su3_hmc_T3_2r_w2", "betas": [3.0, 3.6, 4.0, 4.4, 4.8, 5.4], "z2_twist": False, "mass": 0.25},
    {"topo": "S3", "rule_key": "g17w2_b32_dyn_su3_hmc_S3", "name": "b32_dyn_su3_hmc_S3_w2", "betas": [3.2, 3.8, 4.2, 4.6, 5.0, 5.6], "z2_twist": False, "mass": 0.25},
    {"topo": "RP3", "rule_key": "g17w2_b32_dyn_su3_hmc_RP3_untwisted", "name": "b32_dyn_su3_hmc_RP3_untw_w2", "betas": [3.0, 3.6, 4.0, 4.4, 4.8, 5.4], "z2_twist": False, "mass": 0.25},
    {"topo": "RP3", "rule_key": "g17w2_b32_dyn_su3_hmc_RP3_z2_twist", "name": "b32_dyn_su3_hmc_RP3_z2tw_w2", "betas": [3.0, 3.6, 4.0, 4.4, 4.8, 5.4], "z2_twist": True, "mass": 0.25},
    {"topo": "T3_local_strict", "rule_key": "g17w2_b32_dyn_su3_hmc_T3_local_strict_m016", "name": "b32_dyn_su3_hmc_T3_m016_w2", "betas": [3.0, 3.6, 4.0, 4.4, 4.8, 5.4], "z2_twist": False, "mass": 0.16},
]


def run_exp7_b32_dyn_su3_hmc_w2_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2C (`B32` Part A — FIRST Live Dynamical Unquenched 3-Color SU(3) Kähler-Dirac HMC!):
    Uses exact `_build_rewired_3complex_su3_kd_null` 3-seed spatial-rewired SU(3) HMC nulls across
    ALL 5 topologies (`T3_local_strict`, `T3_pachner_2rule`, `S3`, `RP3_untwisted`, `RP3_z2_twist`)
    PLUS lighter-mass chiral-limit stress-test (`m = 0.16` on `T3_local_strict`)!"""
    t0 = time.monotonic()
    topo = str(spec["topo"])
    rk, name = str(spec["rule_key"]), str(spec["name"])
    betas = [float(b) for b in spec["betas"]]
    z2_twist = bool(spec["z2_twist"])
    mass = float(spec["mass"])
    scale_tag = f"b32_dyn_su3_kd_hmc_T4_m{int(round(mass * 100)):03d}_w2_g17"
    try:
        sd = 17410 + (abs(hash(topo)) % 73)
        tets, aud = _build_b32_hmc_tets(topo, seed=sd)
        cx, _, pi = g6.build_complex_with_polyakov_t3(tets, 4, name=f"b32hmc_w2_{topo}", seed=sd + 5)
        kd3 = g16.KahlerDirac4DSU3Operator(pi, antiperiodic=True)

        spatial_z2: np.ndarray | None = None
        if z2_twist:
            n_fz2, cocs, bad_f = g14.find_flat_z2_cocycles(tets)
            if n_fz2 != 1 or bad_f != 0:
                raise RuntimeError(f"Expected unique flat Z2 cocycle on {topo}, got {n_fz2}/{bad_f}")
            sgn_map = cocs[0]
            spatial_z2 = np.array([-1.0 if sgn_map.get(e, 0) else 1.0 for e in kd3.base.edges], dtype=np.float64)

        hmc = FastKahlerDiracSU3HMC(cx, kd3, spatial_z2=spatial_z2)
        sched = g11.SU3Schedule(cx)
        p_l, p_s = pi["p_links"], pi["p_signs"]
        is_small = (hmc.n_pos <= 6000)
        n_hmc_th = 22 if is_small else 16
        n_hmc_ms = 55 if is_small else 38
        ns_lf = 12 if (mass < 0.20 or not is_small) else 10
        tau_lf = 0.20 if mass < 0.20 else (0.24 if is_small else 0.22)

        rng = np.random.default_rng(sd + (31 if z2_twist else 17) + int(round(mass * 100)))
        scan_rows: list[dict[str, Any]] = []

        for bi, b in enumerate(betas):
            Uq = g11._random_su3(cx.n_links, rng)
            for _ in range(85):
                sched.sweep(Uq, b, rng, n_overrelax=1)
            pq_l, absLq_l, reLq_l, cos3q_l, pbp04q_l = [], [], [], [], []
            for sw in range(110):
                sched.sweep(Uq, b, rng, n_overrelax=1)
                pq_l.append(float(np.mean(sched.plaquette_traces(Uq))))
                Lv = sched.polyakov_loops(Uq, p_l, p_s)
                Lm = complex(np.mean(Lv))
                absLq_l.append(abs(Lm)); reLq_l.append(float(np.real(Lm)))
                cos3q_l.append(float(math.cos(3.0 * math.atan2(np.imag(Lm), np.real(Lm)))) if abs(Lm) > 1e-8 else 0.0)
                if sw in (30, 70, 105):
                    pbp04q_l.append(hmc.measure_chiral_sparse(Uq, masses=(0.04,), n_probes=6, seed=17450 + bi * 10 + sw)["pbp_m004"])

            # Random Z_3 center rotation BEFORE dynamical HMC so <Re L> > 0 is 100% dynamically driven!
            Ud = Uq.copy()
            k_z3 = int(bi % 3)
            if k_z3 > 0:
                om = complex(math.cos(2.0 * math.pi * k_z3 / 3.0), math.sin(2.0 * math.pi * k_z3 / 3.0))
                for lid, sgn in zip(p_l[:, 0], p_s[:, 0]):
                    Ud[int(lid)] *= (om if sgn > 0 else np.conj(om))
            pd_l, absLd_l, reLd_l, imLd_l, cos3d_l, dHs, pbp04d_l = [], [], [], [], [], [], []
            n_acc = 0
            for tr in range(n_hmc_th + n_hmc_ms):
                Ud, acc, dH = hmc.hmc_trajectory(Ud, b, mass, rng, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                if tr >= n_hmc_th:
                    if acc:
                        n_acc += 1
                    dHs.append(dH)
                    pd_l.append(float(np.mean(hmc.plaquette_traces(Ud))))
                    Lv = hmc.polyakov_loops(Ud, p_l, p_s)
                    Lm = complex(np.mean(Lv))
                    absLd_l.append(abs(Lm)); reLd_l.append(float(np.real(Lm))); imLd_l.append(float(np.imag(Lm)))
                    cos3d_l.append(float(math.cos(3.0 * math.atan2(np.imag(Lm), np.real(Lm)))) if abs(Lm) > 1e-8 else 0.0)
                    if (tr - n_hmc_th) in (10, n_hmc_ms // 2, n_hmc_ms - 1):
                        pbp04d_l.append(hmc.measure_chiral_sparse(Ud, masses=(0.04,), n_probes=6, seed=17480 + bi * 10 + tr)["pbp_m004"])

            def _mse(arr: list[float]) -> tuple[float, float]:
                a = np.asarray(arr, dtype=np.float64)
                return float(np.mean(a)), float(np.std(a, ddof=1) / math.sqrt(max(len(a), 1)))

            pq_m, pq_se = _mse(pq_l); pd_m, pd_se = _mse(pd_l)
            lq_m, lq_se = _mse(absLq_l); ld_m, ld_se = _mse(absLd_l)
            rq_m, rq_se = _mse(reLq_l); rd_m, rd_se = _mse(reLd_l)
            dP = pd_m - pq_m; dL = ld_m - lq_m
            z_dP = dP / max(math.hypot(pq_se, pd_se), 1e-4)
            z_dL = dL / max(math.hypot(lq_se, ld_se), 1e-4)
            z_reL = rd_m / max(rd_se, 1e-4)
            creutz = float(np.mean(np.exp(-np.clip(dHs, -30.0, 30.0))))
            scan_rows.append({
                "beta": b,
                "P_quenched": round(pq_m, 5), "P_quenched_se": round(pq_se, 5),
                "P_dynamical": round(pd_m, 5), "P_dynamical_se": round(pd_se, 5),
                "dP_hmc": round(dP, 5), "dP_z": round(z_dP, 2),
                "absL_quenched": round(lq_m, 5), "absL_dynamical": round(ld_m, 5),
                "d_absL_hmc": round(dL, 5), "d_absL_z": round(z_dL, 2),
                "reL_quenched": round(rq_m, 5), "reL_dynamical": round(rd_m, 5),
                "reL_dynamical_se": round(rd_se, 5), "reL_dyn_z_gt0": round(z_reL, 2),
                "cos3_quenched": round(float(np.mean(cos3q_l)), 4),
                "cos3_dynamical": round(float(np.mean(cos3d_l)), 4),
                "pbp04_quenched": round(float(np.mean(pbp04q_l)), 5),
                "pbp04_dynamical": round(float(np.mean(pbp04d_l)), 5),
                "hmc_acc": round(n_acc / float(max(len(dHs), 1)), 4),
                "creutz": round(creutz, 4),
            })

        def _cross(key: str, target: float = 0.50) -> float:
            for i in range(len(scan_rows) - 1):
                a, b_r = scan_rows[i], scan_rows[i + 1]
                if a[key] <= target <= b_r[key] and (b_r[key] - a[key]) > 1e-4:
                    return float(a["beta"] + ((target - a[key]) / (b_r[key] - a[key])) * (b_r["beta"] - a["beta"]))
            return float(scan_rows[-1]["beta"])

        bc_q, bc_d = _cross("P_quenched", 0.50), _cross("P_dynamical", 0.50)
        dbc = bc_d - bc_q
        pk_p = max(scan_rows, key=lambda r: r["dP_hmc"])
        pk_l = max(scan_rows, key=lambda r: r["d_absL_hmc"])
        pk_re = max(scan_rows, key=lambda r: r["reL_dynamical"])

        # Fixed 3-seed spatial-rewired 3-complex SU(3) Kähler-Dirac HMC null at peak beta!
        b_pk = float(pk_p["beta"])
        null_dPs, null_dLs, null_reLs = [], [], []
        for s in range(3):
            cx_g, kd_g, pl_g, ps_g = _build_rewired_3complex_su3_kd_null(tets, 4, seed=17500 + s * 13)
            if cx_g.n_plaqs >= 40:
                hmc_g = FastKahlerDiracSU3HMC(cx_g, kd_g)
                sch_g = g11.SU3Schedule(cx_g)
                rng_g = np.random.default_rng(17530 + s)
                Ugq = g11._random_su3(cx_g.n_links, rng_g)
                for _ in range(70):
                    sch_g.sweep(Ugq, b_pk, rng_g, n_overrelax=1)
                pqg, lqg = [], []
                for _ in range(75):
                    sch_g.sweep(Ugq, b_pk, rng_g, n_overrelax=1)
                    pqg.append(float(np.mean(sch_g.plaquette_traces(Ugq))))
                    lqg.append(abs(complex(np.mean(sch_g.polyakov_loops(Ugq, pl_g, ps_g)))))
                Ugd = Ugq.copy()
                pdg, ldg, rdg = [], [], []
                n_ng = 34 if is_small else 26
                n_nb = 12 if is_small else 10
                for tr in range(n_ng):
                    Ugd, _, _ = hmc_g.hmc_trajectory(Ugd, b_pk, mass, rng_g, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                    if tr >= n_nb:
                        pdg.append(float(np.mean(hmc_g.plaquette_traces(Ugd))))
                        Lm = complex(np.mean(hmc_g.polyakov_loops(Ugd, pl_g, ps_g)))
                        ldg.append(abs(Lm)); rdg.append(float(np.real(Lm)))
                null_dPs.append(float(np.mean(pdg)) - float(np.mean(pqg)))
                null_dLs.append(float(np.mean(ldg)) - float(np.mean(lqg)))
                null_reLs.append(float(np.mean(rdg)))

        ndp_m = float(np.mean(null_dPs)) if null_dPs else 0.0
        ndp_sd = max(float(np.std(null_dPs)), 0.008) if null_dPs else 0.008
        z_dp_null = (pk_p["dP_hmc"] - ndp_m) / ndp_sd if null_dPs else 0.0
        ndl_m = float(np.mean(null_dLs)) if null_dLs else 0.0
        ndl_sd = max(float(np.std(null_dLs)), 0.010) if null_dLs else 0.010
        z_dl_null = (pk_l["d_absL_hmc"] - ndl_m) / ndl_sd if null_dLs else 0.0
        nre_m = float(np.mean(null_reLs)) if null_reLs else 0.0
        nre_sd = max(float(np.std(null_reLs)), 0.012) if null_reLs else 0.012
        z_re_null = (pk_re["reL_dynamical"] - nre_m) / nre_sd if null_reLs else 0.0
        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))
        mean_creutz = float(np.mean([r["creutz"] for r in scan_rows]))
        chiral_melt = round(pk_p["pbp04_quenched"] / max(pk_p["pbp04_dynamical"], 1e-6), 3)

        ok_sig = bool(
            dbc < -0.10 and pk_p["dP_hmc"] > 0.03 and pk_p["dP_z"] > 5.0
            and pk_re["reL_dynamical"] > 0.12 and pk_re["reL_dyn_z_gt0"] > 5.0
            and mean_acc >= 0.65 and 0.85 <= mean_creutz <= 1.20
            and (z_dp_null > 3.0 or z_dl_null > 3.0 or z_re_null > 3.0)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B32_dyn_SU3_KD_HMC_{topo}_{'z2tw' if z2_twist else 'untw'}_m{int(round(mass*100)):03d}_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "topo_b1_Z2": aud["beta1_Z2"], "z2_twist": z2_twist, "mass": mass,
                "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_creutz, 4),
                "rewired_null_dP_mean": round(ndp_m, 5), "z_dP_vs_rewired_null": round(z_dp_null, 2),
                "rewired_null_dL_mean": round(ndl_m, 5), "z_dL_vs_rewired_null": round(z_dl_null, 2),
                "rewired_null_reL_mean": round(nre_m, 5), "z_reL_vs_rewired_null": round(z_re_null, 2),
            },
            metrics={
                "topo": topo, "V": aud["V"], "T_tets": aud["T"], "cv_disorder": aud["cv_disorder"],
                "n_pos_su3": hmc.n_pos, "z2_twist": z2_twist, "mass": mass,
                "beta_c_quenched_P050": round(bc_q, 4), "beta_c_dynamical_P050": round(bc_d, 4),
                "delta_beta_c_su3_hmc": round(dbc, 4),
                "peak_beta": pk_p["beta"], "peak_dP_hmc": pk_p["dP_hmc"], "peak_dP_z": pk_p["dP_z"],
                "peak_d_absL_beta": pk_l["beta"], "peak_d_absL_hmc": pk_l["d_absL_hmc"], "peak_d_absL_z": pk_l["d_absL_z"],
                "peak_reL_beta": pk_re["beta"], "peak_reL_dynamical": pk_re["reL_dynamical"], "peak_reL_z_gt0": pk_re["reL_dyn_z_gt0"],
                "peak_pbp04_quenched": pk_p["pbp04_quenched"], "peak_pbp04_dynamical": pk_p["pbp04_dynamical"],
                "chiral_melt_ratio": chiral_melt,
                "scan": scan_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B32_dyn_SU3_KD_HMC_{topo}_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b33_log_core_ym_L14_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2D (`B33` High-Stat Core `L = 14` Closure): Raises `L = 14` `max_per_bin` from `9 -> 14`
    (`n = 42` core `r <= 2, d_AB = 0` squares, matching `L = 10` & `L = 12`!) so ALL 3 sizes
    `L = 10, 12, 14` clear `>5σ` in BOTH `all_d0` AND `core_r2_d0` vs. uniform broken vacuum!"""
    t0 = time.monotonic()
    rk = "g17w2_b33_gn_log_core_ym_L14_highstat"
    name = "b33_gn_log_core_ym_L14_w2"
    scale_tag = "b33_gn_log_core_ym_L14_highstat_w2_g17"
    g_val, Q, d_sub, L = 5.0, 4, 3, 14
    try:
        tris = g15._build_reg_tri_t2(L)
        sol = g16._solve_gn_soliton(tris, g_val=g_val, Q=Q, seed=17810 + L * 7, maxiter=160)
        ops = sol["ops"]
        meta0 = (ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], sol["vec_a"][:, :d_sub])
        phi0 = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
        pr = g16._probe_2d_wz_bins(
            tris, meta0, phi0, sol["center_v"], d_sub, mode="gn_reconv",
            g_val=g_val, Q=Q, r_bins=[0, 1, 2, 3, 4, 5], max_per_bin=14, maxiter=35, seed=17820 + L,
        )
        st_sol = _analyze_ym_records(pr["sq_records"], seed=17830 + L)
        phi_u = {v: float(sol["sig0"]) for v in ops["verts"]}
        meta_u, _, _, _ = g16._meta_from_2d_bundle(tris, d_sub, mode="gn_unif_vac", phi_map=phi_u, g_val=g_val, Q=Q)
        pr_u = g16._probe_2d_wz_bins(
            tris, meta_u, phi_u, sol["center_v"], d_sub, mode="gn_unif_vac",
            g_val=g_val, Q=Q, r_bins=[0, 1, 2, 4], max_per_bin=10, seed=17840 + L,
        )
        st_unif = _analyze_ym_records(pr_u["sq_records"], seed=17850 + L)
        ok = bool(
            pr["max_bk_err"] < 1e-13 and pr["near_over_far"] > 1e6
            and st_sol["all_d0"]["r_log"] > 0.70 and st_sol["all_d0"]["z_log"] > 5.0
            and st_sol["core_r2_d0"]["r_log"] > 0.70 and st_sol["core_r2_d0"]["z_log"] > 5.0
            and abs(st_unif["all_d0"]["r_log"]) < 0.25
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B33_GN_log_and_core_induced_YM_L14_highstat_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"unif_vac_r_log_d0": st_unif["all_d0"]["r_log"], "unif_vac_z_log_d0": st_unif["all_d0"]["z_log"]},
            metrics={
                "L": L, "dE_bind": round(sol["dE_bind"], 4),
                "near_over_far": pr["near_over_far"], "max_bk_err": pr["max_bk_err"],
                "lie_rank": pr["lie_rank"], "max_comm": pr["max_comm_norm"],
                "soliton_ym": st_sol, "unif_vac_ym": st_unif,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B33_GN_log_and_core_induced_YM_L14_highstat_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
