"""Campaign #2 Sweep `gauge-016` — Three-Frontier Zero-Scaffold, Joint-Backreaction & Non-Toroidal QCD Chiral Suite:

  1. `B28` (`exp8`, ZERO Hand-Painted Gauge Dials AND ZERO Background Mass Wall!):
     Removing the final external scaffold from Breakthroughs #10 & #13 — testing whether localized
     non-Abelian Wilczek-Zee curvature emerges purely from intrinsic dynamics/geometry with ZERO
     external mass-island coordinates (grounded in Butt, Catterall, Pradhan & Toga 2021 arXiv:2101.01026
     and Catterall & Pradhan 2022 arXiv:2201.00750):
     - Part A (Honest Falsification): Pure massless `M(x) == 0` 2D Kähler-Dirac fermions on 2D T^2
       with isolated `5-7` topological disclination clusters vs. flat regular T^2.
     - Part B (Zero-Coordinate Intrinsic Curvature): Degree-derived intrinsic Gauss curvature mass
       `M_geom(v) = m_bulk - alpha * |6 - z_v|` (zero coordinate map, only topological disclinations
       flip mass sign!) across `L = 12, 16` vs. uniform flat T^2 & `RandomConnection` nulls.
     - Part C (TRUE Zero-Scaffold Self-Consistent Gross-Neveu Soliton): Completely translation-invariant
       2D simplicial Gross-Neveu four-fermion model `E[phi] = (1/2g)||P phi||^2 + sum_{n<N/2+Q} E_n(phi)`
       initialized from PURE RANDOM NOISE (zero coordinates, zero mass wall, zero gauge dials!):
       spontaneously breaks Z_2 chiral symmetry (`sigma_0 > 0`) AND energetically self-traps a localized
       negative-mass soliton droplet (`dE < 0`) with a gapped 3-mode SO(3) mid-gap multiplet! Probes
       BOTH fixed-`phi*` AND fully re-converged adiabatic `phi*(M')` non-Abelian SO(3) Wilczek-Zee
       curvature under discrete `2 <-> 2` Pachner moves (`sym_22_refinement_overlap`, `bk < 1e-13`)
       across regular `L = 10, 12`, irregular rewritten `deg in [5, 7]` T^2, coupling scans `g in [3.8..5.5]`,
       and emergent Yang-Mills vs. exact Gross-Neveu free-energy second difference `|Delta^2 E_GN(sq)|`!

  2. `B29` (`exp4`, ZERO Hard Degree Caps!):
     Joint `(lam_R, N_f)` Sakharov Fermion + Minimal Cap-Free Regge Phase Diagram & Non-Toroidal
     Pure-Fermion Smoothing (`lam_R = 0`, ZERO Gravity Action!):
     - Part A: Full 2D `(lam_R, N_f)` grid on `L = 3` (8 seeds) & `L = 4` (5 seeds) across sub-critical
       Regge scales `s in [0.0..1.0]` x `N_f in {-4, 0, +8, +12}` proving whether unquenched Kähler-Dirac
       fermions shift the critical Regge threshold `lam_R^c(N_f)` downward into the `CV <= 0.355`
       photon-viable & SU(3)-confining window — directly verified by 4D U(1) + 3-color SU(3) gauge
       simulations right in the sub-critical synergy window!
     - Part B: Exact unquenched Sakharov fermion smoothing at `lam_R = 0` (ZERO gravity, ZERO caps!)
       on non-toroidal closed orientable `S^3` (`beta1 = 0`) AND pure Z_2-torsion `RP^3` (`H_1 = Z_2`,
       topologically coarsened via legal `4->1`/`3->2` Pachner moves to `T ~ 340` for `~6 ms/step`
       exact SUSY Hodge Cholesky!).

  3. `B30` (`exp7`):
     Cold-`T = 10` 3-Color `SU(3)` Banks-Casher Dirac Gap Collapse & Spontaneous Chiral Symmetry
     Breaking Beyond `T^3` (`S^3`, pure Z_2-torsion `RP^3`, genus-2 `Sigma_2 x S^1`, plus `T^3`
     `local_strict` benchmark) using exact vectorized `KahlerDirac4DSU3Operator` (`SU(3)` cov `<1e-14`),
     PLUS the direct head-to-head flat Z_2-torsion cocycle twist experiment on `RP^3` (`untwisted` vs.
     `omega in H^1(RP^3; Z_2)` across BOTH `U(1)` Coulomb and confining 3-color `SU(3)` QCD)!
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
from scipy.sparse import bmat, csc_matrix, diags
from scipy.sparse.linalg import LinearOperator, cg

from .. import common as cm
from .. import exp4_lgt
from . import exp_gauge006 as g6
from . import exp_gauge009 as g9
from . import exp_gauge010 as g10
from . import exp_gauge011 as g11
from . import exp_gauge013 as g13
from . import exp_gauge014 as g14
from . import exp_gauge015 as g15


# ===========================================================================
# SHARED HELPERS FOR `B28` (ZERO-MASS-WALL GROSS-NEVEU & CURVATURE BUNDLES)
# ===========================================================================

def _build_gn2d_ops(tris: set[tuple[int, int, int]]) -> dict[str, Any]:
    """Build exact 2D Hermitian Kähler-Dirac operator D_KD, grading Gamma, vertex-to-simplex
    interpolation matrix P (ZERO coordinates, purely combinatorial!), and degree vector."""
    verts = sorted({v for t in tris for v in t})
    vi = {v: i for i, v in enumerate(verts)}
    edges = sorted({tuple(sorted((u, v))) for t in tris for u, v in itertools.combinations(t, 2)})
    ei = {e: i for i, e in enumerate(edges)}
    tl = sorted(tris)
    ti = {t: i for i, t in enumerate(tl)}
    V, E, F = len(verts), len(edges), len(tl)

    r0, c0, x0 = [], [], []
    deg = np.zeros(V, dtype=np.int32)
    for i, (u, v) in enumerate(edges):
        iu, iv = vi[u], vi[v]
        r0 += [i, i]; c0 += [iu, iv]; x0 += [-1.0, 1.0]
        deg[iu] += 1; deg[iv] += 1
    d0 = csc_matrix((x0, (r0, c0)), shape=(E, V))

    r1, c1, x1 = [], [], []
    for i, (a, b, c) in enumerate(tl):
        r1 += [i, i, i]; c1 += [ei[(b, c)], ei[(a, c)], ei[(a, b)]]; x1 += [1.0, -1.0, 1.0]
    d1 = csc_matrix((x1, (r1, c1)), shape=(F, E))

    D = bmat([[None, d0.T, None], [d0, None, d1.T], [None, d1, None]], format="csc").toarray()
    gamma = np.concatenate([np.ones(V), -np.ones(E), np.ones(F)])

    P = np.zeros((V + E + F, V), dtype=np.float64)
    for i in range(V):
        P[i, i] = 1.0
    for i, (u, v) in enumerate(edges):
        P[V + i, vi[u]] = 0.5; P[V + i, vi[v]] = 0.5
    for i, (a, b, c) in enumerate(tl):
        P[V + E + i, vi[a]] = 1.0 / 3.0; P[V + E + i, vi[b]] = 1.0 / 3.0; P[V + E + i, vi[c]] = 1.0 / 3.0

    return {
        "verts": verts, "vi": vi, "edges": edges, "ei": ei, "tl": tl, "ti": ti,
        "V": V, "E": E, "F": F, "N": V + E + F,
        "D": D, "gamma": gamma, "P": P, "PtP": P.T @ P, "deg": deg,
    }


def _solve_gn_uniform_vac(D: np.ndarray, g_val: float) -> tuple[float, np.ndarray]:
    evals_D = np.linalg.eigvalsh(D)
    sig0 = 1.0
    for _ in range(80):
        nxt = 0.5 * g_val * float(np.mean(sig0 / np.sqrt(evals_D * evals_D + sig0 * sig0)))
        if abs(nxt - sig0) < 1e-14:
            sig0 = nxt
            break
        sig0 = nxt
    return float(sig0), evals_D


def _gn_energy_and_grad(phi: np.ndarray, ops: dict[str, Any], g_val: float, Q: int) -> tuple[float, np.ndarray]:
    sig = ops["P"] @ phi
    H = ops["D"] + np.diag(sig * ops["gamma"])
    ev, vec = np.linalg.eigh(H)
    n_fill = ops["N"] // 2 + Q
    e_val = 0.5 / g_val * float(phi @ (ops["PtP"] @ phi)) + float(np.sum(ev[:n_fill]))
    rho = ops["gamma"] * np.sum(vec[:, :n_fill] ** 2, axis=1)
    grad = (ops["PtP"] @ phi) / g_val + ops["P"].T @ rho
    return e_val, grad


def _solve_gn_soliton(
    tris: set[tuple[int, int, int]],
    *,
    g_val: float = 5.0,
    Q: int = 4,
    seed: int = 1614,
    phi_init: np.ndarray | None = None,
    maxiter: int = 150,
    noise_amp: float = 0.22,
) -> dict[str, Any]:
    """Minimize the completely translation-invariant, ZERO-coordinate 2D simplicial Gross-Neveu
    functional from pure random noise (or warm-start phi_init during adiabatic Pachner transport)."""
    ops = _build_gn2d_ops(tris)
    V, N = ops["V"], ops["N"]
    sig0, _ = _solve_gn_uniform_vac(ops["D"], g_val)
    n_fill = N // 2 + Q

    if phi_init is None:
        rng = np.random.default_rng(seed)
        phi_start = np.full(V, sig0, dtype=np.float64) + rng.normal(0.0, noise_amp, size=V)
    else:
        phi_start = np.asarray(phi_init, dtype=np.float64).copy()

    res = minimize(
        lambda x: _gn_energy_and_grad(x, ops, g_val, Q),
        phi_start, jac=True, method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-7},
    )
    phi = res.x
    H = ops["D"] + np.diag((ops["P"] @ phi) * ops["gamma"])
    ev, vec = np.linalg.eigh(H)
    ord_a = np.argsort(np.abs(ev))
    ev_a, vec_a = ev[ord_a], vec[:, ord_a]

    # Exact uniform spontaneously-broken vacuum energy at the same (g_val, Q)
    E_unif, g_unif = _gn_energy_and_grad(np.full(V, sig0, dtype=np.float64), ops, g_val, Q)
    ipr3 = [float(np.sum(vec_a[:, k] ** 4)) for k in range(min(4, N))]
    return {
        "ops": ops, "phi": phi, "sig0": sig0, "E_tot": float(res.fun), "E_unif": float(E_unif),
        "dE_bind": float(res.fun - E_unif), "gnorm": float(np.linalg.norm(res.jac)),
        "unif_gnorm_Q0": float(np.linalg.norm(_gn_energy_and_grad(np.full(V, sig0), ops, g_val, 0)[1])),
        "ok": bool(res.success or np.linalg.norm(res.jac) < 1e-4),
        "n_neg_v": int(np.sum(phi < 0.0)), "phi_min": float(np.min(phi)), "phi_max": float(np.max(phi)),
        "ev_a": ev_a, "vec_a": vec_a, "ipr": ipr3,
        "center_v": ops["verts"][int(np.argmin(phi))],
    }


def _meta_from_2d_bundle(
    tris: set[tuple[int, int, int]],
    d_sub: int,
    *,
    mode: str,
    phi_map: dict[int, float] | None = None,
    g_val: float = 5.0,
    Q: int = 4,
    m_bulk: float = 1.2,
    alpha_curv: float = 2.4,
    maxiter: int = 65,
) -> tuple[tuple[Any, ...], dict[int, float], float, float]:
    """Compute 2D Kähler-Dirac eigenbundle + optional re-converged Gross-Neveu scalar field."""
    ops = _build_gn2d_ops(tris)
    verts, vi = ops["verts"], ops["vi"]
    if mode == "m0_pure":
        H = ops["D"]
        ev, vec = np.linalg.eigh(H)
        ord_a = np.argsort(np.abs(ev))
        ev_a, vec_a = ev[ord_a], vec[:, ord_a]
        gap = float(abs(ev_a[d_sub]) - abs(ev_a[d_sub - 1]))
        return (verts, vi, ops["edges"], ops["ei"], ops["tl"], ops["ti"], vec_a[:, :d_sub]), {}, gap, 0.0

    if mode == "geom_curv":
        # Purely intrinsic discrete Gauss curvature mass: ZERO coordinates!
        # Flat vertices (deg=6) -> +m_bulk; disclinations (deg!=6) -> m_bulk - alpha*|6 - deg| < 0!
        phi_v = np.array([m_bulk - alpha_curv * abs(6 - int(ops["deg"][i])) for i in range(ops["V"])], dtype=np.float64)
        H = ops["D"] + np.diag((ops["P"] @ phi_v) * ops["gamma"])
        ev, vec = np.linalg.eigh(H)
        ord_a = np.argsort(np.abs(ev))
        ev_a, vec_a = ev[ord_a], vec[:, ord_a]
        gap = float(abs(ev_a[d_sub]) - abs(ev_a[d_sub - 1]))
        return (verts, vi, ops["edges"], ops["ei"], ops["tl"], ops["ti"], vec_a[:, :d_sub]), {v: float(phi_v[vi[v]]) for v in verts}, gap, 0.0

    assert phi_map is not None
    phi_v = np.array([phi_map[v] for v in verts], dtype=np.float64)
    if mode == "gn_reconv":
        sol = _solve_gn_soliton(tris, g_val=g_val, Q=Q, phi_init=phi_v, maxiter=maxiter)
        phi_v = sol["phi"]
        ev_a, vec_a = sol["ev_a"], sol["vec_a"]
        gap = float(abs(ev_a[d_sub]) - abs(ev_a[d_sub - 1]))
        return (verts, vi, ops["edges"], ops["ei"], ops["tl"], ops["ti"], vec_a[:, :d_sub]), {v: float(phi_v[vi[v]]) for v in verts}, gap, sol["E_tot"]

    # mode == "gn_fixed" or "gn_unif_vac"
    H = ops["D"] + np.diag((ops["P"] @ phi_v) * ops["gamma"])
    ev, vec = np.linalg.eigh(H)
    ord_a = np.argsort(np.abs(ev))
    ev_a, vec_a = ev[ord_a], vec[:, ord_a]
    gap = float(abs(ev_a[d_sub]) - abs(ev_a[d_sub - 1]))
    E_tot, _ = _gn_energy_and_grad(phi_v, ops, g_val, Q)
    return (verts, vi, ops["edges"], ops["ei"], ops["tl"], ops["ti"], vec_a[:, :d_sub]), {v: float(phi_v[vi[v]]) for v in verts}, gap, E_tot


def _rev_22(f: tuple[Any, ...]) -> tuple[Any, ...]:
    return (f[2], f[3], f[0], f[1], f[5], f[4], f[8], f[9], f[6], f[7])


def _inject_disclination_cluster(tris: set[tuple[int, int, int]], center_v: int, n_flips: int = 2) -> tuple[set[tuple[int, int, int]], list[int]]:
    """Apply `n_flips` strictly local `2 <-> 2` flips adjacent to `center_v` to create an isolated
    topological `5-7` disclination cluster with ZERO coordinates and exact bdy=0, chi=0."""
    cur = set(tris)
    for _ in range(n_flips):
        G = nx.Graph()
        for a, b, c in cur:
            G.add_edges_from([(a, b), (b, c), (a, c)])
        sp = dict(nx.all_pairs_shortest_path_length(G))
        flips = g14._list_legal_22_flips(cur, sp, center_v)
        cand = [f for f in flips if f[10] == 0 and (f[0] == center_v or f[1] == center_v)]
        if not cand:
            cand = [f for f in flips if f[10] <= 1]
        if not cand:
            break
        f = cand[0]
        cur = (cur - {f[6], f[7]}) | {f[8], f[9]}
    deg: dict[int, int] = defaultdict(int)
    for a, b, c in cur:
        deg[a] += 1; deg[b] += 1; deg[c] += 1
    defects = sorted([v for v, d in deg.items() if d != 6])
    return cur, defects


def _lie_rank_and_comm(Ws: list[np.ndarray], d_sub: int) -> tuple[int, float, float]:
    """Compute antisymmetric Lie algebra rank out of d*(d-1)/2, max commutator norm, and mean ||W-I||."""
    if not Ws:
        return 0, 0.0, 0.0
    norms = [float(np.linalg.norm(W - np.eye(d_sub))) for W in Ws]
    gens = [0.5 * (W - W.T) for W in Ws]
    comms = [float(np.linalg.norm(Ws[i] @ Ws[j] - Ws[j] @ Ws[i])) for i in range(len(Ws)) for j in range(i + 1, len(Ws))]
    Gmat = np.array([g.ravel() for g in gens], dtype=np.float64)
    svs = np.linalg.svd(Gmat, compute_uv=False)
    rank = int(np.sum(svs > 1e-6 * max(float(svs[0]), 1e-12))) if len(svs) and svs[0] > 1e-10 else 0
    return rank, float(max(comms)) if comms else 0.0, float(np.mean(norms))


def _probe_2d_wz_bins(
    tris: set[tuple[int, int, int]],
    meta0: tuple[Any, ...],
    phi0_map: dict[int, float] | None,
    center_v: int,
    d_sub: int,
    *,
    mode: str,
    g_val: float = 5.0,
    Q: int = 4,
    m_bulk: float = 1.2,
    alpha_curv: float = 2.4,
    r_bins: list[int] | None = None,
    max_per_bin: int = 8,
    maxiter: int = 55,
    seed: int = 1620,
) -> dict[str, Any]:
    """Distance-binned exact symmetric-refinement Wilczek-Zee curvature probe on 2D T^2."""
    G = nx.Graph()
    for a, b, c in tris:
        G.add_edges_from([(a, b), (b, c), (a, c)])
    sp = dict(nx.all_pairs_shortest_path_length(G))
    flips = g14._list_legal_22_flips(tris, sp, center_v)
    if r_bins is None:
        max_r = max((f[10] for f in flips), default=3)
        r_bins = list(range(0, min(max_r, 5) + 1))

    # Cache single-flip states so shared moves are only solved ONCE!
    cache_1: dict[tuple[int, int], tuple[tuple[Any, ...], dict[int, float], float, float]] = {}

    def _get_1(fl: tuple[Any, ...]) -> tuple[tuple[Any, ...], dict[int, float], float, float]:
        key = fl[4]
        if key not in cache_1:
            t1 = (tris - {fl[6], fl[7]}) | {fl[8], fl[9]}
            cache_1[key] = _meta_from_2d_bundle(
                t1, d_sub, mode=mode, phi_map=phi0_map, g_val=g_val, Q=Q,
                m_bulk=m_bulk, alpha_curv=alpha_curv, maxiter=maxiter,
            )
        return cache_1[key]

    rng = np.random.default_rng(seed)
    by_r: dict[int, list[float]] = {r: [] for r in r_bins}
    near_Ws: list[np.ndarray] = []
    bk_errs: list[float] = []
    sq_records: list[dict[str, float]] = []
    E0 = 0.0
    if mode in ("gn_reconv", "gn_fixed", "gn_unif_vac") and phi0_map is not None:
        ops0 = _build_gn2d_ops(tris)
        E0, _ = _gn_energy_and_grad(np.array([phi0_map[v] for v in ops0["verts"]]), ops0, g_val, Q)

    for r in r_bins:
        cand = [f for f in flips if f[10] == r]
        if not cand:
            continue
        pairs = []
        for i in range(len(cand)):
            for j in range(i + 1, len(cand)):
                fA, fB = cand[i], cand[j]
                if {fA[6], fA[7]} & {fB[6], fB[7]} or fA[5] == fB[5]:
                    continue
                vA, vB = {fA[0], fA[1], fA[2], fA[3]}, {fB[0], fB[1], fB[2], fB[3]}
                d_ab = 0 if (vA & vB) else min(sp[a][b] for a in vA for b in vB)
                pairs.append((d_ab, i, j))
        # Prefer touching/nearby commuting pairs (d_ab <= 1) first!
        pairs.sort(key=lambda x: (x[0], float(rng.random())))
        for d_ab, i, j in pairs[:max_per_bin]:
            fA, fB = cand[i], cand[j]
            mA, pA, _, EA = _get_1(fA)
            mB, pB, _, EB = _get_1(fB)
            tAB = (tris - {fA[6], fA[7], fB[6], fB[7]}) | {fA[8], fA[9], fB[8], fB[9]}
            mAB, _, _, EAB = _meta_from_2d_bundle(
                tAB, d_sub, mode=mode, phi_map=pA if pA else phi0_map, g_val=g_val, Q=Q,
                m_bulk=m_bulk, alpha_curv=alpha_curv, maxiter=maxiter,
            )
            fA_r, fB_r = _rev_22(fA), _rev_22(fB)
            U0A, _ = g13._polar_od(g14.sym_22_refinement_overlap(meta0, mA, fA))
            UA0, _ = g13._polar_od(g14.sym_22_refinement_overlap(mA, meta0, fA_r))
            bk_errs.append(float(np.linalg.norm(U0A @ UA0 - np.eye(d_sub))))
            UAB, _ = g13._polar_od(g14.sym_22_refinement_overlap(mA, mAB, fB))
            UAB_B, _ = g13._polar_od(g14.sym_22_refinement_overlap(mAB, mB, fA_r))
            UB0, _ = g13._polar_od(g14.sym_22_refinement_overlap(mB, meta0, fB_r))
            W = U0A @ UAB @ UAB_B @ UB0
            h_norm = float(np.linalg.norm(W - np.eye(d_sub)))
            e_ym = float(np.trace(np.eye(d_sub) - W))
            by_r[r].append(h_norm)
            if r <= 1:
                near_Ws.append(W)
            sq_records.append({
                "r": float(r), "d_ab": float(d_ab), "h_norm": h_norm, "e_ym": e_ym,
                "d2_E_gn": float(abs(EAB - EA - EB + E0)),
            })

    mean_by_r = {str(r): round(float(np.mean(v)), 10) for r, v in by_r.items() if v}
    non_empty_r = [r for r in r_bins if by_r[r]]
    near_vals = [x for r in non_empty_r if r <= 1 for x in by_r[r]]
    far_r = max(non_empty_r) if non_empty_r else 0
    far_vals = by_r[far_r] if far_r in by_r else []
    near_m = float(np.mean(near_vals)) if near_vals else 0.0
    far_m = float(np.mean(far_vals)) if far_vals else 0.0
    ratio_nf = near_m / max(far_m, 1e-15) if near_m > 0 else 0.0

    # Exponential decay fit ln(<||W-I||>(R)) = a - R/xi
    fit_rs = [float(r) for r in non_empty_r if np.mean(by_r[r]) > 1e-13]
    fit_ys = [math.log(float(np.mean(by_r[r]))) for r in non_empty_r if np.mean(by_r[r]) > 1e-13]
    xi, exp_r2 = 0.0, 0.0
    if len(fit_rs) >= 3:
        x_a, y_a = np.array(fit_rs), np.array(fit_ys)
        sl, ic = np.polyfit(x_a, y_a, 1)
        yp = sl * x_a + ic
        ss_res = float(np.sum((y_a - yp) ** 2))
        ss_tot = float(np.sum((y_a - np.mean(y_a)) ** 2))
        exp_r2 = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-15))
        xi = -1.0 / sl if sl < -1e-6 else 0.0

    # RandomConnection null (Haar O(d_sub) on each flip -> flat NEAR/FAR ~ 1.0)
    rc_near, rc_far = [], []
    for _ in range(24):
        Q1, _ = np.linalg.qr(rng.normal(size=(d_sub, d_sub)))
        Q2, _ = np.linalg.qr(rng.normal(size=(d_sub, d_sub)))
        Q3, _ = np.linalg.qr(rng.normal(size=(d_sub, d_sub)))
        Q4, _ = np.linalg.qr(rng.normal(size=(d_sub, d_sub)))
        rc_near.append(float(np.linalg.norm(Q1 @ Q2 @ Q3 @ Q4 - np.eye(d_sub))))
        Q5, _ = np.linalg.qr(rng.normal(size=(d_sub, d_sub)))
        Q6, _ = np.linalg.qr(rng.normal(size=(d_sub, d_sub)))
        Q7, _ = np.linalg.qr(rng.normal(size=(d_sub, d_sub)))
        Q8, _ = np.linalg.qr(rng.normal(size=(d_sub, d_sub)))
        rc_far.append(float(np.linalg.norm(Q5 @ Q6 @ Q7 @ Q8 - np.eye(d_sub))))
    rc_ratio = float(np.mean(rc_near) / max(np.mean(rc_far), 1e-12))

    lie_rank, max_comm, _ = _lie_rank_and_comm(near_Ws, d_sub)
    return {
        "mean_by_r": mean_by_r, "n_by_r": {str(r): len(v) for r, v in by_r.items() if v},
        "near_mean": round(near_m, 7), "far_mean": round(far_m, 10), "far_r": far_r,
        "near_over_far": round(ratio_nf, 2), "random_conn_ratio": round(rc_ratio, 3),
        "decay_xi": round(xi, 4), "exp_r2": round(exp_r2, 4),
        "max_bk_err": float(max(bk_errs)) if bk_errs else 0.0,
        "lie_rank": lie_rank, "lie_dim_target": d_sub * (d_sub - 1) // 2,
        "max_comm_norm": round(max_comm, 6),
        "sq_records": sq_records,
    }


# ===========================================================================
# SHARED HELPERS FOR `B29` (FAST INCREMENTAL 3-MANIFOLD COARSENING & GENERAL RJ-MCMC)
# ===========================================================================

def coarsen_3mfd_fast(
    tets: set[tuple[int, int, int, int]],
    *,
    target_T: int = 340,
    max_iters: int = 12000,
    seed: int = 1650,
) -> set[tuple[int, int, int, int]]:
    """Fast O(1)-per-move incremental `4->1` and `3->2` topological Pachner coarsening of any
    closed orientable 3-manifold (preserves bdyF=0, branchF=0, chi=0, H_1(M; Z) identically!)."""
    cur = set(tets)
    v2t: dict[int, set[tuple[int, int, int, int]]] = defaultdict(set)
    e2t: dict[tuple[int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
    f2t: dict[tuple[int, int, int], set[tuple[int, int, int, int]]] = defaultdict(set)

    def _reg(t: tuple[int, int, int, int], add: bool) -> None:
        a, b, c, d = t
        es = ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d))
        fs = ((a, b, c), (a, b, d), (a, c, d), (b, c, d))
        if add:
            cur.add(t)
            for v in t: v2t[v].add(t)
            for e in es: e2t[e].add(t)
            for f in fs: f2t[f].add(t)
        else:
            cur.remove(t)
            for v in t:
                v2t[v].discard(t)
                if not v2t[v]: del v2t[v]
            for e in es:
                e2t[e].discard(t)
                if not e2t[e]: del e2t[e]
            for f in fs:
                f2t[f].discard(t)
                if not f2t[f]: del f2t[f]

    for t in list(cur):
        a, b, c, d = t
        for v in t: v2t[v].add(t)
        for e in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d)): e2t[e].add(t)
        for f in ((a, b, c), (a, b, d), (a, c, d), (b, c, d)): f2t[f].add(t)

    rng = np.random.default_rng(seed)
    deg4_v = {v for v, s in v2t.items() if len(s) == 4}
    deg3_e = {e for e, s in e2t.items() if len(s) == 3}

    def _refresh_local(vs_touch: set[int], es_touch: set[tuple[int, int]]) -> None:
        for v in vs_touch:
            if v in v2t and len(v2t[v]) == 4: deg4_v.add(v)
            else: deg4_v.discard(v)
        for e in es_touch:
            if e in e2t and len(e2t[e]) == 3: deg3_e.add(e)
            else: deg3_e.discard(e)

    for _ in range(max_iters):
        if len(cur) <= target_T:
            break
        moved = False
        # 1) Try a legal 4 -> 1 move (deletes 1 vertex and 3 tets!)
        for v in list(deg4_v):
            ts = list(v2t.get(v, ()))
            if len(ts) != 4:
                deg4_v.discard(v); continue
            others = sorted({x for t in ts for x in t if x != v})
            if len(others) != 4:
                continue
            nt = tuple(others)
            if nt in cur:
                continue
            # Ensure outer boundary faces are distinct from internal faces & edge degrees stay >= 3
            a, b, c, d = nt
            outer_es = ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d))
            if any(len(e2t[e]) <= 3 for e in outer_es):
                continue
            touch_v = {v, a, b, c, d}
            touch_e = {e for t in ts for e in itertools.combinations(t, 2)} | set(outer_es)
            for t in ts:
                _reg(t, False)
            _reg(nt, True)
            _refresh_local(touch_v, touch_e)
            moved = True
            break
        if moved:
            continue

        # 2) Try a legal 3 -> 2 move (deletes 1 edge and 1 tet!)
        e3_list = list(deg3_e)
        if e3_list:
            rng.shuffle(e3_list)
            for e in e3_list[:30]:
                ts = list(e2t.get(e, ()))
                if len(ts) != 3:
                    deg3_e.discard(e); continue
                d, ee = e
                others = sorted({x for t in ts for x in t if x != d and x != ee})
                if len(others) != 3:
                    continue
                a, b, c = others
                if (a, b, c) in f2t:
                    continue
                lose = [(a, d), (b, d), (c, d), (a, ee), (b, ee), (c, ee)]
                if any(len(e2t[(u, v) if u < v else (v, u)]) <= 3 for u, v in lose):
                    continue
                nt1, nt2 = tuple(sorted((a, b, c, d))), tuple(sorted((a, b, c, ee)))
                if nt1 in cur or nt2 in cur:
                    continue
                touch_v = {a, b, c, d, ee}
                touch_e = {e2 for t in ts for e2 in itertools.combinations(t, 2)} | {e2 for t in (nt1, nt2) for e2 in itertools.combinations(t, 2)}
                for t in ts:
                    _reg(t, False)
                _reg(nt1, True); _reg(nt2, True)
                _refresh_local(touch_v, touch_e)
                moved = True
                break
        if moved:
            continue

        # 3) Shake via 1 random legal 2 -> 3 move to unlock new 3->2 / 4->1 reductions
        fs = list(f2t.keys())
        for _ in range(25):
            f = fs[int(rng.integers(0, len(fs)))]
            inc = list(f2t.get(f, ()))
            if len(inc) != 2:
                continue
            t1, t2 = inc; a, b, c = f
            d = [x for x in t1 if x not in f][0]; ee = [x for x in t2 if x not in f][0]
            if d == ee:
                continue
            ne = (d, ee) if d < ee else (ee, d)
            if ne in e2t or min(len(e2t[(a, b)]), len(e2t[(b, c)]), len(e2t[(a, c)])) <= 3:
                continue
            nt1, nt2, nt3 = tuple(sorted((a, b, d, ee))), tuple(sorted((b, c, d, ee))), tuple(sorted((c, a, d, ee)))
            if nt1 in cur or nt2 in cur or nt3 in cur:
                continue
            touch_v = {a, b, c, d, ee}
            touch_e = {e2 for t in (t1, t2, nt1, nt2, nt3) for e2 in itertools.combinations(t, 2)}
            _reg(t1, False); _reg(t2, False)
            _reg(nt1, True); _reg(nt2, True); _reg(nt3, True)
            _refresh_local(touch_v, touch_e)
            break
    return cur


def _make_rough_equil_general(init_tets: set[tuple[int, int, int, int]], seed: int, n_steps: int = 2400) -> set[tuple[int, int, int, int]]:
    rj = g13.Coupled4DReggeU1RJMCMC(3, 1, init_tets=set(init_tets), seed=seed)
    for _ in range(n_steps):
        rj.attempt_pachner_4d_regge(0.0, 0.0, 0.03, 0.0, 0.0)
    return set(rj.tets)


def _run_unquenched_kd_general(
    inits: list[set[tuple[int, int, int, int]]],
    nf_list: list[int],
    *,
    m_f: float = 0.25,
    lam_ke: float = 0.0,
    lam_zv: float = 0.0,
    lam_vol: float = 0.06,
    n_steps: int = 3200,
    burn: int = 1600,
    expected_b1_z2: int = 3,
    seed_base: int = 16300,
) -> dict[str, Any]:
    """Topology-agnostic multi-seed exact unquenched Kähler-Dirac + cap-free Regge RJ-MCMC."""
    c_vol = g15._estimate_kd_dld_per_tet(inits[0], m_f, n_samp=10)
    by_nf: dict[str, Any] = {}
    final_tets: dict[int, list[set[tuple[int, int, int, int]]]] = {}

    for nf in nf_list:
        kap = 0.5 * nf * c_vol
        rows_s, tets_s = [], []
        for s, init_t in enumerate(inits):
            rj = g15.UnquenchedReggeKDRJMCMC(
                3, init_tets=set(init_t), m_f=m_f,
                seed=seed_base + 500 + s * 41 + abs(nf) * 7 + (1 if nf < 0 else 0),
            )
            snaps = []
            n_acc = 0
            for step in range(n_steps):
                acc, _, _ = rj.attempt_pachner_kd_regge(float(nf), kap, lam_vol, lam_ke, lam_zv)
                if acc:
                    n_acc += 1
                if step >= burn and step % 25 == 0:
                    snaps.append(rj.geom_snapshot())
            aud = g13.audit_general_3mfd(rj.tets, compute_spectrum=False)
            rows_s.append({
                "cv_zv": float(np.mean([x["cv_zv"] for x in snaps])),
                "cv_ke": float(np.mean([x["cv_ke"] for x in snaps])),
                "mean_ke_dev2": float(np.mean([x["mean_ke_dev2"] for x in snaps])),
                "max_zv": float(np.mean([x["max_zv"] for x in snaps])),
                "T_mean": float(np.mean([x["T"] for x in snaps])),
                "cv_disorder_final": float(aud["cv_disorder"]),
                "acc": n_acc / float(n_steps),
                "topo_ok": (aud["bdy_faces"] == 0 and aud["branch_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == expected_b1_z2),
            })
            tets_s.append(set(rj.tets))
        final_tets[nf] = tets_s

        def _ms(key: str) -> tuple[float, float]:
            arr = np.array([r[key] for r in rows_s], dtype=np.float64)
            se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
            return float(np.mean(arr)), se

        cz_m, cz_se = _ms("cv_zv")
        ck_m, ck_se = _ms("cv_ke")
        kd2_m, kd2_se = _ms("mean_ke_dev2")
        mzv_m, _ = _ms("max_zv")
        t_m, _ = _ms("T_mean")
        cvd_m, cvd_se = _ms("cv_disorder_final")
        by_nf[str(nf)] = {
            "nf": nf,
            "cv_zv_mean": round(cz_m, 5), "cv_zv_se": round(cz_se, 5),
            "cv_ke_mean": round(ck_m, 5), "cv_ke_se": round(ck_se, 5),
            "ke_dev2_mean": round(kd2_m, 4), "ke_dev2_se": round(kd2_se, 4),
            "max_zv_mean": round(mzv_m, 2), "T_mean": round(t_m, 1),
            "cv_disorder_mean": round(cvd_m, 5), "cv_disorder_se": round(cvd_se, 5),
            "acc_mean": round(float(np.mean([r["acc"] for r in rows_s])), 4),
            "all_topo_ok": all(r["topo_ok"] for r in rows_s),
        }
    return {"c_vol": round(c_vol, 4), "by_nf": by_nf, "final_tets": final_tets}


# ===========================================================================
# SHARED HELPERS FOR `B30` (VECTORIZED 3-COLOR SU(3) 4D KÄHLER-DIRAC OPERATOR)
# ===========================================================================

class KahlerDirac4DSU3Operator:
    """Fundamental-triplet 3-color SU(3)-coupled 4D Kähler-Dirac operator D_{3+1}^{SU(3)}(U) on
    arbitrary closed 3-manifolds M^3 x S^1(T), with optional flat Z_2 torsion twist omega in H^1(M^3; Z_2).
    Satisfies exact skew-Hermiticity (D^dag=-D), exact chiral symmetry {D, Gamma_4}=0, and exact
    4D local SU(3) gauge covariance D(U^g) = Omega_g D(U) Omega_g^dag (< 1e-14)!"""

    def __init__(self, poly_info: dict[str, Any], antiperiodic: bool = True) -> None:
        self.base = g6.KahlerDirac4DOperator(poly_info, antiperiodic=antiperiodic)
        self.T = self.base.T
        self.n0, self.n1, self.n2, self.n3 = self.base.n0, self.base.n1, self.base.n2, self.base.n3
        self.n_s = self.base.n_s
        self.g4_color = np.repeat(self.base.g4_vec, 3)
        self.pos4 = np.where(self.g4_color > 0)[0]
        self.neg4 = np.where(self.g4_color < 0)[0]

    def _build_color_block(
        self,
        rows: np.ndarray,
        cols: np.ndarray,
        ph_idx: np.ndarray,
        const_val: np.ndarray,
        U_mats: np.ndarray,
        shape_s: tuple[int, int],
    ) -> csc_matrix:
        m_g = ph_idx >= 0
        m_c = ~m_g
        off = np.arange(3, dtype=np.int32)
        rr_p, cc_p, dd_p = [], [], []
        if np.any(m_g):
            r_g = rows[m_g].astype(np.int32) * 3
            c_g = cols[m_g].astype(np.int32) * 3
            M = U_mats[ph_idx[m_g]]
            rr_p.append((r_g[:, None, None] + off[None, :, None] + np.zeros((1, 1, 3), dtype=np.int32)).ravel())
            cc_p.append((c_g[:, None, None] + np.zeros((1, 3, 1), dtype=np.int32) + off[None, None, :]).ravel())
            dd_p.append(M.ravel())
        if np.any(m_c):
            r_c = rows[m_c].astype(np.int32) * 3
            c_c = cols[m_c].astype(np.int32) * 3
            cv = const_val[m_c]
            rr_p.append((r_c[:, None] + off[None, :]).ravel())
            cc_p.append((c_c[:, None] + off[None, :]).ravel())
            dd_p.append(np.repeat(cv, 3))
        return csc_matrix(
            (np.concatenate(dd_p), (np.concatenate(rr_p), np.concatenate(cc_p))),
            shape=(3 * shape_s[0], 3 * shape_s[1]), dtype=np.complex128,
        )

    def build_D31_su3(self, U_mats: np.ndarray, spatial_z2: np.ndarray | None = None) -> csc_matrix:
        b = self.base
        Um_s = g11._su3_gather(U_mats, b.s_links, b.s_signs)  # (T, n1, 3, 3)
        if spatial_z2 is not None:
            Um_s = Um_s * spatial_z2[None, :, None, None]
        Um_t = g11._su3_gather(U_mats, b.t_links, b.t_signs)  # (T, n0, 3, 3)
        e0_const = np.full(len(b.r0), -1.0 + 0j, dtype=np.complex128)
        off = np.arange(3, dtype=np.int32)
        s3 = np.arange(self.n_s, dtype=np.int32) * 3
        rr_t = (s3[:, None, None] + off[None, :, None] + np.zeros((1, 1, 3), dtype=np.int32)).ravel()
        cc_t = (s3[:, None, None] + np.zeros((1, 3, 1), dtype=np.int32) + off[None, None, :]).ravel()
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
            coeff = (0.5 * eta * b.gamma3)[:, None, None]
            M_t = coeff * Um_t[t, b.anc_all]
            df = csc_matrix((M_t.ravel(), (rr_t, cc_t)), shape=(3 * self.n_s, 3 * self.n_s), dtype=np.complex128)
            blocks[t][tn] = df if blocks[t][tn] is None else blocks[t][tn] + df
            blocks[tn][t] = (-df.getH()) if blocks[tn][t] is None else blocks[tn][t] - df.getH()
        return bmat(blocks, format="csc")

    def verify_su3_gauge_covariance(self, n_verts: int, n_links: int) -> dict[str, float]:
        rng = np.random.default_rng(1699)
        U = g11._random_su3(n_links, rng)
        g = g11._random_su3(n_verts, rng)
        Ug = U.copy()
        for l, (u, v) in self.base.link_endpoints.items():
            Ug[l] = g[u] @ U[l] @ g[v].conj().T
        D = self.build_D31_su3(U)
        Dg = self.build_D31_su3(Ug)
        G4 = diags(self.g4_color, format="csc")
        off = np.arange(3, dtype=np.int32)
        rr, cc, dd = [], [], []
        for t in range(self.T):
            idx3 = 3 * (t * self.n_s + np.arange(self.n_s, dtype=np.int32))
            M = g[t * self.n0 + self.base.anc_all]
            rr.append((idx3[:, None, None] + off[None, :, None] + np.zeros((1, 1, 3), dtype=np.int32)).ravel())
            cc.append((idx3[:, None, None] + np.zeros((1, 3, 1), dtype=np.int32) + off[None, None, :]).ravel())
            dd.append(M.ravel())
        Om = csc_matrix((np.concatenate(dd), (np.concatenate(rr), np.concatenate(cc))), shape=D.shape, dtype=np.complex128)
        sd = D + D.getH(); cd = D @ G4 + G4 @ D; cov = Dg - Om @ D @ Om.getH()
        return {
            "su3_kd_skew_err": float(np.max(np.abs(sd.data))) if sd.nnz else 0.0,
            "su3_kd_chiral_err": float(np.max(np.abs(cd.data))) if cd.nnz else 0.0,
            "su3_kd_gauge_cov_err": float(np.max(np.abs(cov.data))) if cov.nnz else 0.0,
        }


def _apply_spatial_z2_to_u1_theta(kd_u1: g6.KahlerDirac4DOperator, theta: np.ndarray, spatial_z2: np.ndarray | None) -> np.ndarray:
    if spatial_z2 is None:
        return theta
    th = theta.copy()
    neg_e = np.flatnonzero(spatial_z2 < 0.0)
    if len(neg_e):
        lids = kd_u1.s_links[:, neg_e].ravel()
        th[lids] += math.pi
    return th


def _measure_su3_chiral_m_list(B_s: csc_matrix, masses: tuple[float, ...], Zs: np.ndarray) -> dict[str, float]:
    n_pos = B_s.shape[1]
    BH_s = B_s.getH().tocsc()
    n_p = Zs.shape[1]
    out: dict[str, float] = {}
    for m_v in masses:
        m2 = m_v * m_v

        def _mv(v: np.ndarray, _B=B_s, _BH=BH_s, _m2=m2) -> np.ndarray:
            return _BH @ (_B @ v) + _m2 * v

        op = LinearOperator((n_pos, n_pos), matvec=_mv, dtype=np.complex128)
        acc = 0.0
        for j in range(n_p):
            x, _ = cg(op, Zs[:, j], rtol=1e-6, maxiter=2500)
            acc += float(np.real(np.vdot(Zs[:, j], x)))
        out[f"pbp_m{int(round(m_v * 1000)):04d}"] = float(m_v * acc / (n_p * n_pos))
    return out


# ===========================================================================
# MANDATORY `gauge-016` CALIBRATION GATES (3 GATES)
# ===========================================================================

def run_exp8_b28_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 1 (`B28`): Verify exact Gross-Neveu gap equation, exact Z_2 mirror symmetry E(-phi)=E(+phi),
    finite-difference gradient accuracy (<1e-7), exact <1e-13 symmetric common-refinement backtrack &
    O(3) basis-gauge invariance on a self-consistently converged Gross-Neveu soliton (ZERO mass wall!)."""
    t0 = time.monotonic()
    tris = g15._build_reg_tri_t2(8)
    ops = _build_gn2d_ops(tris)
    g_val, Q = 5.0, 4
    sig0, _ = _solve_gn_uniform_vac(ops["D"], g_val)

    # 1) Uniform vacuum gap equation & exact Z_2 symmetry E(-phi, Q=0) == E(+phi, Q=0)
    Ep, gp = _gn_energy_and_grad(np.full(ops["V"], sig0), ops, g_val, 0)
    Em, _ = _gn_energy_and_grad(np.full(ops["V"], -sig0), ops, g_val, 0)
    gap_grad_err = float(np.linalg.norm(gp))
    z2_sym_err = abs(Ep - Em)

    # 2) Finite-difference gradient check at random asymmetric phi (Q=4)
    rng = np.random.default_rng(16001)
    phi_test = np.full(ops["V"], sig0) + rng.normal(0.0, 0.35, size=ops["V"])
    e0, g_an = _gn_energy_and_grad(phi_test, ops, g_val, Q)
    eps = 1e-5
    rel_errs = []
    for idx in [0, 7, 19, 31, 45]:
        p_p = phi_test.copy(); p_p[idx] += eps
        p_m = phi_test.copy(); p_m[idx] -= eps
        g_fd = (_gn_energy_and_grad(p_p, ops, g_val, Q)[0] - _gn_energy_and_grad(p_m, ops, g_val, Q)[0]) / (2.0 * eps)
        rel_errs.append(abs(g_fd - g_an[idx]) / max(abs(g_an[idx]), 1e-6))
    fd_grad_err = float(max(rel_errs))

    # 3) Converged Gross-Neveu soliton backtrack & O(3) basis-gauge invariance under 2<->2 flip
    sol = _solve_gn_soliton(tris, g_val=g_val, Q=Q, seed=16002, maxiter=140)
    d_sub = 3
    meta0 = (ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], sol["vec_a"][:, :d_sub])
    phi0_map = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
    G = nx.Graph()
    for a, b, c in tris: G.add_edges_from([(a, b), (b, c), (a, c)])
    sp = dict(nx.all_pairs_shortest_path_length(G))
    fl = [f for f in g14._list_legal_22_flips(tris, sp, sol["center_v"]) if f[10] <= 1][0]
    t1 = (tris - {fl[6], fl[7]}) | {fl[8], fl[9]}
    meta1, _, _, _ = _meta_from_2d_bundle(t1, d_sub, mode="gn_reconv", phi_map=phi0_map, g_val=g_val, Q=Q, maxiter=50)
    U01, _ = g13._polar_od(g14.sym_22_refinement_overlap(meta0, meta1, fl))
    U10, _ = g13._polar_od(g14.sym_22_refinement_overlap(meta1, meta0, _rev_22(fl)))
    bk_err = float(np.linalg.norm(U01 @ U10 - np.eye(d_sub)))
    # O(3) gauge covariance check
    Q_rot, _ = np.linalg.qr(rng.normal(size=(d_sub, d_sub)))
    meta0_rot = (*meta0[:6], meta0[6] @ Q_rot)
    U01_rot, _ = g13._polar_od(g14.sym_22_refinement_overlap(meta0_rot, meta1, fl))
    o3_ginv_err = float(np.linalg.norm(U01_rot - Q_rot.T @ U01))

    passed = bool(
        gap_grad_err < 1e-10 and z2_sym_err < 1e-11 and fd_grad_err < 1e-6
        and sol["dE_bind"] < -0.3 and sol["n_neg_v"] >= 1
        and bk_err < 1e-13 and o3_ginv_err < 1e-13
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b28_gn_soliton_and_curv_g16", name="cal_b28_gn_soliton",
        signature="B28_GN_gap_grad_Z2_backtrack_O3_gate", scale_tag="b28_zero_masswall_gate_v2_g16",
        status="ok", calibration_passed=passed,
        controls={"gn_sig0": round(sig0, 5), "sol_dE_bind": round(sol["dE_bind"], 4), "sol_n_neg": sol["n_neg_v"]},
        metrics={
            "gap_grad_err": gap_grad_err, "z2_sym_err": z2_sym_err, "fd_grad_err": fd_grad_err,
            "gn_bk_err": bk_err, "gn_o3_ginv_err": o3_ginv_err, "sol_dE_bind": round(sol["dE_bind"], 4),
        },
        falsification_verdict="CALIBRATION_PASS" if passed else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp4_b29_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 2 (`B29`): Verify exact SUSY Hodge identity on BOTH closed S^3 and topologically coarsened
    pure-Z_2-torsion RP^3 (T~340, beta1_R=0, beta1_Z2=1), PLUS exact 0.0 RJ-MCMC round-trip detailed
    balance for coupled (lam_R, N_f) moves on T^3, S^3, and RP^3 with ZERO hard degree caps!"""
    t0 = time.monotonic()

    def _full_kd3d_ld(tets: set[tuple[int, int, int, int]], m: float = 0.25) -> float:
        verts = sorted({v for t in tets for v in t}); vi = {v: i for i, v in enumerate(verts)}
        edges = sorted({tuple(sorted((u, v))) for t in tets for u, v in itertools.combinations(t, 2)}); ei = {e: i for i, e in enumerate(edges)}
        faces = sorted({tuple(sorted(f)) for t in tets for f in itertools.combinations(t, 3)}); fi = {f: i for i, f in enumerate(faces)}
        tl = sorted(tets); V, E, F, T = len(verts), len(edges), len(faces), len(tl)
        r0, c0, x0 = [], [], []
        for i, (u, v) in enumerate(edges): r0 += [i, i]; c0 += [vi[u], vi[v]]; x0 += [-1.0, 1.0]
        d0 = csc_matrix((x0, (r0, c0)), shape=(E, V))
        r1, c1, x1 = [], [], []
        for i, (a, b, c) in enumerate(faces): r1 += [i, i, i]; c1 += [ei[(b, c)], ei[(a, c)], ei[(a, b)]]; x1 += [1.0, -1.0, 1.0]
        d1 = csc_matrix((x1, (r1, c1)), shape=(F, E))
        r2, c2, x2 = [], [], []
        for i, (a, b, c, d) in enumerate(tl): r2 += [i, i, i, i]; c2 += [fi[(b, c, d)], fi[(a, c, d)], fi[(a, b, d)], fi[(a, b, c)]]; x2 += [1.0, -1.0, 1.0, -1.0]
        d2 = csc_matrix((x2, (r2, c2)), shape=(T, F))
        m2 = m * m; tot = 0.0
        for L in ((d0.T @ d0).toarray(), (d0 @ d0.T + d1.T @ d1).toarray(), (d1 @ d1.T + d2.T @ d2).toarray(), (d2 @ d2.T).toarray()):
            L[np.diag_indices(L.shape[0])] += m2
            tot += 2.0 * float(np.sum(np.log(np.diag(np.linalg.cholesky(L)))))
        return tot

    s3_t = g13._build_b14_tets("S3", 1)
    rp3_c = coarsen_3mfd_fast(g13._build_b14_tets("RP3", 2), target_T=340, seed=1650)
    aud_s3 = g13.audit_general_3mfd(s3_t, compute_spectrum=True)
    aud_rp3 = g13.audit_general_3mfd(rp3_c, compute_spectrum=True)
    susy_err_s3 = abs(g15.kd3d_susy_logdet(s3_t, 0.25) - _full_kd3d_ld(s3_t, 0.25))
    susy_err_rp3 = abs(g15.kd3d_susy_logdet(rp3_c, 0.25) - _full_kd3d_ld(rp3_c, 0.25))

    # Exact RJ-MCMC round-trip reversibility on S^3 and RP^3 with coupled (lam_R, N_f)
    rev_errs = []
    n_trips = 0
    for init_t, sd in ((s3_t, 16011), (rp3_c, 16012)):
        rj = g15.UnquenchedReggeKDRJMCMC(3, init_tets=set(init_t), m_f=0.25, seed=sd)
        for _ in range(12):
            faces = list(rj.face_to_tets.keys())
            f = faces[int(rj.rng.integers(0, len(faces)))]
            inc = list(rj.face_to_tets[f])
            if len(inc) != 2:
                continue
            d = [x for x in inc[0] if x not in f][0]; e = [x for x in inc[1] if x not in f][0]
            if d == e:
                continue
            ne = (d, e) if d < e else (e, d)
            ok1, lr1, _ = rj.attempt_pachner_kd_regge(8.0, 20.0, 0.05, 0.18, 0.25, forced=("23", f))
            if not ok1:
                continue
            ok2, lr2, _ = rj.attempt_pachner_kd_regge(8.0, 20.0, 0.05, 0.18, 0.25, forced=("32", ne))
            if ok2:
                rev_errs.append(abs(lr1 + lr2))
                n_trips += 1
    max_rev = float(max(rev_errs)) if rev_errs else 1.0
    topo_ok = (
        aud_s3["bdy_faces"] == 0 and aud_s3["chi"] == 0 and aud_s3["beta1_R"] == 0 and aud_s3["beta1_Z2"] == 0
        and aud_rp3["bdy_faces"] == 0 and aud_rp3["chi"] == 0 and aud_rp3["beta1_R"] == 0 and aud_rp3["beta1_Z2"] == 1
        and aud_rp3["T"] <= 460
    )
    passed = bool(topo_ok and susy_err_s3 < 1e-11 and susy_err_rp3 < 1e-11 and n_trips >= 8 and max_rev < 1e-12)
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
        rule_key="cal_b29_joint_regge_kd_nontorus_g16", name="cal_b29_joint_kd_nontorus",
        signature="B29_SUSY_Hodge_S3_RP3_and_joint_RJMCMC_gate", scale_tag="b29_joint_regge_nontorus_kd_gate_g16",
        status="ok", calibration_passed=passed,
        controls={"s3_T": aud_s3["T"], "rp3_coarsened_T": aud_rp3["T"], "rp3_b1_pair": [aud_rp3["beta1_R"], aud_rp3["beta1_Z2"]]},
        metrics={
            "topo_ok": topo_ok, "susy_err_s3": susy_err_s3, "susy_err_rp3": susy_err_rp3,
            "n_trips": n_trips, "max_rev_err": max_rev, "rp3_coarsened_T": aud_rp3["T"],
        },
        falsification_verdict="CALIBRATION_PASS" if passed else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b30_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 3 (`B30`): Verify vectorized 3-color SU(3) 4D Kähler-Dirac operator exact skew-Hermiticity,
    chiral anticommutation, 4D SU(3) gauge covariance (<1e-13), exact free Matsubara gap sin(pi/T),
    and flat Z_2-torsion cocycle Wilson-action invariance (<1e-14) + exact 3D zero-mode lifting on RP^3!"""
    t0 = time.monotonic()
    s3_t = g13._build_b14_tets("S3", 1)
    rp3_c = coarsen_3mfd_fast(g13._build_b14_tets("RP3", 2), target_T=340, seed=1650)

    cx_s3, _, pi_s3 = g6.build_complex_with_polyakov_t3(s3_t, 6, name="cal_b30_s3", seed=16021)
    kd3_s3 = KahlerDirac4DSU3Operator(pi_s3, antiperiodic=True)
    alg_s3 = kd3_s3.verify_su3_gauge_covariance(cx_s3.n_vertices, cx_s3.n_links)

    # Free Matsubara gap on S^3 at T=6: exact sin(pi/6) = 0.5!
    U_id = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx_s3.n_links, 3, 3)).copy()
    D_id = kd3_s3.build_D31_su3(U_id)
    sv_free = g10._lowest_dirac_svs(D_id[kd3_s3.neg4, :][:, kd3_s3.pos4].tocsc(), k=8)
    mats_err = abs(float(sv_free[0]) - math.sin(math.pi / 6.0))

    # RP^3 flat Z_2 cocycle: exact SU(3) plaquette invariance + lifts 3D zero modes (2 -> 0, x3 colors = 6 -> 0)!
    n_free_z2, cocs, bad_f = g14.find_flat_z2_cocycles(rp3_c)
    sgn_map = cocs[0]
    cx_rp, _, pi_rp = g6.build_complex_with_polyakov_t3(rp3_c, 6, name="cal_b30_rp3", seed=16022)
    kd3_rp = KahlerDirac4DSU3Operator(pi_rp, antiperiodic=True)
    alg_rp = kd3_rp.verify_su3_gauge_covariance(cx_rp.n_vertices, cx_rp.n_links)

    rng = np.random.default_rng(16023)
    U_rp = g11._random_su3(cx_rp.n_links, rng)
    U_tw = U_rp.copy()
    z2_vec = np.array([-1.0 if sgn_map.get(e, 0) else 1.0 for e in kd3_rp.base.edges], dtype=np.float64)
    neg_e = np.flatnonzero(z2_vec < 0.0)
    U_tw[kd3_rp.base.s_links[:, neg_e].ravel()] *= -1.0
    sched = g11.SU3Schedule(cx_rp)
    z2_act_err = float(np.max(np.abs(sched.plaquette_traces(U_rp) - sched.plaquette_traces(U_tw))))

    # Check free antiperiodic gap on RP^3 untwisted vs Z_2-twisted: untwisted has exact sin(pi/6)=0.500;
    # twisted lifts spatial zero modes -> min_sv strictly > sin(pi/6)!
    U_rp_id = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx_rp.n_links, 3, 3)).copy()
    D_rp_u = kd3_rp.build_D31_su3(U_rp_id, spatial_z2=None)
    D_rp_t = kd3_rp.build_D31_su3(U_rp_id, spatial_z2=z2_vec)
    sv_rp_u = float(g10._lowest_dirac_svs(D_rp_u[kd3_rp.neg4, :][:, kd3_rp.pos4].tocsc(), k=6)[0])
    sv_rp_t = float(g10._lowest_dirac_svs(D_rp_t[kd3_rp.neg4, :][:, kd3_rp.pos4].tocsc(), k=6)[0])

    passed = bool(
        alg_s3["su3_kd_skew_err"] < 1e-14 and alg_s3["su3_kd_chiral_err"] < 1e-14 and alg_s3["su3_kd_gauge_cov_err"] < 1e-13
        and alg_rp["su3_kd_gauge_cov_err"] < 1e-13 and mats_err < 1e-10
        and n_free_z2 == 1 and bad_f == 0 and len(neg_e) > 0 and z2_act_err < 1e-14
        and abs(sv_rp_u - 0.5) < 1e-9 and sv_rp_t > sv_rp_u + 0.01
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b30_su3_kd_nontorus_torsion_g16", name="cal_b30_su3_kd_nontorus",
        signature="B30_SU3_KD_4D_cov_Matsubara_RP3_Z2_gate", scale_tag="b30_su3_kd_nontorus_gate_v2_g16",
        status="ok", calibration_passed=passed,
        controls={"rp3_n_free_z2": n_free_z2, "rp3_bad_faces": bad_f, "rp3_free_sv_untw": round(sv_rp_u, 5), "rp3_free_sv_tw": round(sv_rp_t, 5)},
        metrics={
            "s3_su3_cov_err": alg_s3["su3_kd_gauge_cov_err"], "rp3_su3_cov_err": alg_rp["su3_kd_gauge_cov_err"],
            "matsubara_err": mats_err, "z2_su3_plaq_inv_err": z2_act_err,
            "rp3_free_sv_lift": round(sv_rp_t - sv_rp_u, 5),
        },
        falsification_verdict="CALIBRATION_PASS" if passed else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# `B28` PRODUCTION TASKS (6 JOBS — ZERO GAUGE DIALS & ZERO MASS WALL!)
# ===========================================================================

def run_exp8_b28_partA_pure_m0_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B28 Part A (`exp8`, Honest Falsification): Pure massless M(x) == 0 2D Kähler-Dirac fermions
    on 2D T^2 (L=10, 12) with isolated 5-7 topological disclination clusters vs. flat regular T^2."""
    t0 = time.monotonic()
    rk = "g16_b28_partA_pure_m0_disclination_2d"
    scale_tag = "b28_pure_m0_disclination_L10_L12_g16"
    try:
        rows = []
        for L in (10, 12):
            reg = g15._build_reg_tri_t2(L)
            center = (L // 2) * L + (L // 2)
            disc, defects = _inject_disclination_cluster(reg, center, n_flips=3)
            # In 2D massless D_KD on T^2, harmonic zero modes have dim = b0+b1+b2 = 1+2+1 = 4 (delocalized!)
            # Check d_sub=4 (exact harmonic zero bundle) AND d_sub=6 (first excited modes)
            ops_d = _build_gn2d_ops(disc)
            ev_d, vec_d = np.linalg.eigh(ops_d["D"])
            ord_d = np.argsort(np.abs(ev_d))
            ev_d, vec_d = ev_d[ord_d], vec_d[:, ord_d]
            ipr_harm = float(np.mean([np.sum(vec_d[:, k] ** 4) for k in range(4)]))
            ipr_exc = float(np.mean([np.sum(vec_d[:, k] ** 4) for k in range(4, 8)]))
            meta0 = (ops_d["verts"], ops_d["vi"], ops_d["edges"], ops_d["ei"], ops_d["tl"], ops_d["ti"], vec_d[:, :4])
            pr = _probe_2d_wz_bins(disc, meta0, None, center, 4, mode="m0_pure", r_bins=[0, 1, 2, 3, 4], max_per_bin=8, seed=16100 + L)
            rows.append({
                "L": L, "n_defects": len(defects), "ipr_harm4": round(ipr_harm, 5), "ipr_exc4": round(ipr_exc, 5),
                "gap4": round(float(abs(ev_d[4]) - abs(ev_d[3])), 5),
                "near_mean": pr["near_mean"], "far_mean": pr["far_mean"],
                "near_over_far": pr["near_over_far"], "lie_rank": pr["lie_rank"], "max_bk_err": pr["max_bk_err"],
            })
        # Pure massless M=0 has delocalized topological harmonic modes (NEAR/FAR ~ O(1)), NOT exponentially localized!
        max_nf = max(r["near_over_far"] for r in rows)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and max_nf > 100.0) else "CLEAN_NEGATIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name="b28_partA_pure_m0_disclination",
            signature="B28_PartA_pure_M0_disclination_falsification", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"max_bk_err": max(r["max_bk_err"] for r in rows)},
            metrics={"rows": rows, "max_near_over_far": round(max_nf, 2)},
            falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name="b28_partA_pure_m0_disclination",
            signature="B28_PartA_pure_M0_disclination_falsification", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b28_partB_intrinsic_curv_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B28 Part B (`exp8`, ZERO Coordinates, Purely Intrinsic Discrete Gauss Curvature Mass):
    M_geom(v) = m_bulk - alpha*|6 - z_v| on 2D T^2 (L=12, 16) with local 5-7 disclination cluster
    vs. flat uniform T^2 (zero disclinations) and RandomConnection null!"""
    t0 = time.monotonic()
    rk = "g16_b28_partB_intrinsic_curv_mass_2d"
    scale_tag = "b28_intrinsic_curv_mass_L12_L16_g16"
    try:
        rows = []
        for L in (12, 16):
            reg = g15._build_reg_tri_t2(L)
            center = (L // 2) * L + (L // 2)
            disc, defects = _inject_disclination_cluster(reg, center, n_flips=2)
            # Pick d_sub with largest spectral gap among {3, 4}
            ops_d = _build_gn2d_ops(disc)
            phi_v = np.array([1.2 - 2.4 * abs(6 - int(ops_d["deg"][i])) for i in range(ops_d["V"])], dtype=np.float64)
            H = ops_d["D"] + np.diag((ops_d["P"] @ phi_v) * ops_d["gamma"])
            ev, vec = np.linalg.eigh(H)
            ord_a = np.argsort(np.abs(ev)); ev_a, vec_a = ev[ord_a], vec[:, ord_a]
            gaps = {d: float(abs(ev_a[d]) - abs(ev_a[d - 1])) for d in (3, 4)}
            d_sub = max(gaps, key=gaps.get)
            meta0 = (ops_d["verts"], ops_d["vi"], ops_d["edges"], ops_d["ei"], ops_d["tl"], ops_d["ti"], vec_a[:, :d_sub])
            pr = _probe_2d_wz_bins(
                disc, meta0, None, center, d_sub, mode="geom_curv", m_bulk=1.2, alpha_curv=2.4,
                r_bins=list(range(0, min(L // 2, 6))), max_per_bin=8, seed=16120 + L,
            )
            # Flat uniform T^2 control (z_v == 6 everywhere -> M_geom == +1.2 everywhere!)
            meta_f, _, _, _ = _meta_from_2d_bundle(reg, d_sub, mode="geom_curv", m_bulk=1.2, alpha_curv=2.4)
            pr_flat = _probe_2d_wz_bins(
                reg, meta_f, None, center, d_sub, mode="geom_curv", m_bulk=1.2, alpha_curv=2.4,
                r_bins=[0, 1, 4], max_per_bin=5, seed=16140 + L,
            )
            rows.append({
                "L": L, "n_defects": len(defects), "d_sub": d_sub, "gap": round(gaps[d_sub], 4),
                "low_abs_ev": [round(float(abs(x)), 4) for x in ev_a[:6]],
                "near_mean": pr["near_mean"], "far_mean": pr["far_mean"],
                "near_over_far": pr["near_over_far"], "decay_xi": pr["decay_xi"], "exp_r2": pr["exp_r2"],
                "lie_rank": pr["lie_rank"], "lie_dim_target": pr["lie_dim_target"],
                "max_comm_norm": pr["max_comm_norm"], "max_bk_err": pr["max_bk_err"],
                "flat_control_ratio": pr_flat["near_over_far"], "rc_ratio": pr["random_conn_ratio"],
                "mean_by_r": pr["mean_by_r"],
            })
        ok = all(r["max_bk_err"] < 1e-13 and r["near_over_far"] > 100.0 and r["lie_rank"] >= 3 and r["max_comm_norm"] > 1e-5 for r in rows)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name="b28_partB_intrinsic_curv_mass",
            signature="B28_PartB_zero_coord_intrinsic_Gauss_curvature_SOk", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"flat_ratios": [r["flat_control_ratio"] for r in rows], "rc_ratios": [r["rc_ratio"] for r in rows]},
            metrics={"rows": rows, "near_over_far_L12_L16": [r["near_over_far"] for r in rows]},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name="b28_partB_intrinsic_curv_mass",
            signature="B28_PartB_zero_coord_intrinsic_Gauss_curvature_SOk", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b28_partC_gn_soliton_reg_task(L: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B28 Part C1/C2 (`exp8`, TRUE ZERO-SCAFFOLD Self-Consistent Gross-Neveu Soliton on L=10, 12):
    Pure translation-invariant Gross-Neveu (g=5.0, Q=4, pure random noise init, ZERO external mass wall,
    ZERO coordinates, ZERO gauge dials!) — verifies multi-seed spontaneous soliton self-trapping (dE<0),
    BOTH fixed-phi* AND fully re-converged adiabatic phi*(M') non-Abelian SO(3) Wilczek-Zee curvature
    across all distance shells R=0..5 vs. uniform spontaneously broken vacuum and RandomConnection null!"""
    t0 = time.monotonic()
    rk = f"g16_b28_partC_gn_soliton_reg_L{L}"
    scale_tag = f"b28_gn_soliton_zero_masswall_L{L}_g16"
    g_val, Q, d_sub = 5.0, 4, 3
    try:
        tris = g15._build_reg_tri_t2(L)
        # 4 independent pure-random-noise seeds proving translation-invariant spontaneous self-trapping!
        seed_summaries = []
        best_sol = None
        for s in range(4):
            sol = _solve_gn_soliton(tris, g_val=g_val, Q=Q, seed=16200 + L * 10 + s, maxiter=150)
            seed_summaries.append({
                "seed": 16200 + L * 10 + s, "ok": sol["ok"], "center_v": sol["center_v"],
                "n_neg_v": sol["n_neg_v"], "phi_min": round(sol["phi_min"], 4), "phi_max": round(sol["phi_max"], 4),
                "dE_bind": round(sol["dE_bind"], 4), "gnorm": round(sol["gnorm"], 7),
                "gap3": round(float(abs(sol["ev_a"][3]) - abs(sol["ev_a"][2])), 4),
                "ipr0": round(sol["ipr"][0], 4),
            })
            if best_sol is None or sol["dE_bind"] < best_sol["dE_bind"]:
                best_sol = sol

        assert best_sol is not None
        ops = best_sol["ops"]
        meta0 = (ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], best_sol["vec_a"][:, :d_sub])
        phi0_map = {v: float(best_sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
        r_bins = list(range(0, min(L // 2, 5) + 1))

        # 1) Fixed self-consistent saddle phi*
        pr_fix = _probe_2d_wz_bins(
            tris, meta0, phi0_map, best_sol["center_v"], d_sub, mode="gn_fixed",
            g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=8, seed=16250 + L,
        )
        # 2) FULLY ADIABATIC RE-CONVERGED self-consistent Gross-Neveu phi*(M') on EVERY rewritten mesh!
        pr_rec = _probe_2d_wz_bins(
            tris, meta0, phi0_map, best_sol["center_v"], d_sub, mode="gn_reconv",
            g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=8 if L == 10 else 6, maxiter=50, seed=16270 + L,
        )
        # 3) Uniform spontaneously broken vacuum control (phi == +sig0 everywhere, ZERO soliton!)
        phi_unif = {v: float(best_sol["sig0"]) for v in ops["verts"]}
        meta_u, _, _, _ = _meta_from_2d_bundle(tris, d_sub, mode="gn_unif_vac", phi_map=phi_unif, g_val=g_val, Q=Q)
        pr_unif = _probe_2d_wz_bins(
            tris, meta_u, phi_unif, best_sol["center_v"], d_sub, mode="gn_unif_vac",
            g_val=g_val, Q=Q, r_bins=[0, 1, max(r_bins)], max_per_bin=5, seed=16290 + L,
        )

        # Remove bulky sq_records before storing
        for pr in (pr_fix, pr_rec, pr_unif):
            pr.pop("sq_records", None)

        all_bound = all(x["dE_bind"] < -0.5 and x["n_neg_v"] >= 1 for x in seed_summaries)
        ok = bool(
            all_bound and pr_rec["max_bk_err"] < 1e-13 and pr_fix["max_bk_err"] < 1e-13
            and pr_rec["near_over_far"] > 1000.0 and pr_rec["lie_rank"] == 3 and pr_rec["max_comm_norm"] > 1e-4
            and pr_unif["near_over_far"] < 5.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=f"b28_gn_soliton_reg_L{L}",
            signature=f"B28_PartC_zero_masswall_GN_soliton_SO3_L{L}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "uniform_vac_near_over_far": pr_unif["near_over_far"],
                "uniform_vac_near_mean": pr_unif["near_mean"],
                "rc_ratio": pr_rec["random_conn_ratio"],
                "all_4seeds_spontaneous_bound": all_bound,
            },
            metrics={
                "L": L, "g_val": g_val, "Q": Q, "d_sub": d_sub, "sig0": round(best_sol["sig0"], 5),
                "seed_summaries": seed_summaries,
                "gn_fixed": pr_fix, "gn_reconv": pr_rec,
                "reconv_boost_factor": round(pr_rec["near_mean"] / max(pr_fix["near_mean"], 1e-12), 2),
                "reconv_near_over_far": pr_rec["near_over_far"],
                "reconv_max_comm": pr_rec["max_comm_norm"],
                "reconv_lie_rank": pr_rec["lie_rank"],
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=f"b28_gn_soliton_reg_L{L}",
            signature=f"B28_PartC_zero_masswall_GN_soliton_SO3_L{L}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b28_partC_gn_soliton_irreg_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B28 Part C3 (`exp8`, TRUE ZERO-SCAFFOLD Self-Consistent Gross-Neveu Soliton on IRREGULAR
    Pachner-rewritten 2D T^2 `deg in [5, 7]`, L=10 & L=12): tests whether the spontaneous soliton
    self-pins on an irregular Wolfram spacetime AND generates exponentially localized non-Abelian SO(3)
    Wilczek-Zee curvature with ZERO gauge dials and ZERO external mass wall!"""
    t0 = time.monotonic()
    rk = "g16_b28_partC_gn_soliton_irreg_L10_L12"
    scale_tag = "b28_gn_soliton_irregular_L10_L12_g16"
    g_val, Q, d_sub = 5.0, 4, 3
    try:
        rows = []
        for L in (10, 12):
            tris, n_fl = g15._build_bounded_irreg_t2(L, flip_frac=0.30, seed=16310 + L)
            # Solve from pure uniform+tiny noise init (ZERO hand-painted center!)
            sol = _solve_gn_soliton(tris, g_val=g_val, Q=Q, seed=16330 + L, maxiter=160)
            ops = sol["ops"]
            deg_center = int(ops["deg"][ops["vi"][sol["center_v"]]])
            deg_min, deg_max = int(np.min(ops["deg"])), int(np.max(ops["deg"]))
            meta0 = (ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], sol["vec_a"][:, :d_sub])
            phi0_map = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
            r_bins = [0, 1, 2, 3, 4]
            pr_rec = _probe_2d_wz_bins(
                tris, meta0, phi0_map, sol["center_v"], d_sub, mode="gn_reconv",
                g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=7 if L == 10 else 5, maxiter=50, seed=16350 + L,
            )
            pr_fix = _probe_2d_wz_bins(
                tris, meta0, phi0_map, sol["center_v"], d_sub, mode="gn_fixed",
                g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=7, seed=16370 + L,
            )
            pr_rec.pop("sq_records", None); pr_fix.pop("sq_records", None)
            rows.append({
                "L": L, "n_init_flips": n_fl, "deg_range": [deg_min, deg_max],
                "center_v": sol["center_v"], "center_deg": deg_center,
                "n_neg_v": sol["n_neg_v"], "phi_min": round(sol["phi_min"], 4), "phi_max": round(sol["phi_max"], 4),
                "dE_bind": round(sol["dE_bind"], 4), "gap3": round(float(abs(sol["ev_a"][3]) - abs(sol["ev_a"][2])), 4),
                "gn_fixed": pr_fix, "gn_reconv": pr_rec,
            })
        ok = all(
            r["dE_bind"] < -0.5 and r["n_neg_v"] >= 1
            and r["gn_reconv"]["max_bk_err"] < 1e-13
            and r["gn_reconv"]["near_over_far"] > 500.0
            and r["gn_reconv"]["lie_rank"] == 3 and r["gn_reconv"]["max_comm_norm"] > 1e-4
            for r in rows
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name="b28_gn_soliton_irreg_L10_L12",
            signature="B28_PartC_zero_masswall_GN_soliton_irregular_T2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"deg_ranges": [r["deg_range"] for r in rows], "center_degs": [r["center_deg"] for r in rows]},
            metrics={
                "rows": rows,
                "reconv_near_over_far": [r["gn_reconv"]["near_over_far"] for r in rows],
                "reconv_max_comm": [r["gn_reconv"]["max_comm_norm"] for r in rows],
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name="b28_gn_soliton_irreg_L10_L12",
            signature="B28_PartC_zero_masswall_GN_soliton_irregular_T2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b28_partC_gn_phase_and_ym_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B28 Part C4 (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    1) Coupling scan g in {2.5 (sub-critical!), 3.5, 4.5, 5.0, 5.5} showing the exact Gross-Neveu
       spontaneous chiral transition AND soliton self-trapping threshold on L=10 T^2;
    2) Emergent SO(3) Yang-Mills energy E_YM(sq) = Tr(I_3 - W_sq) vs. exact self-consistent Gross-Neveu
       total free-energy mixed second difference |Delta^2 E_GN(sq)| across 60 commuting Pachner squares
       (+ 1000-permutation shuffle z-score at fixed d_AB=0!) with ZERO mass wall AND ZERO gauge dials!"""
    t0 = time.monotonic()
    rk = "g16_b28_partC_gn_phase_and_induced_ym"
    scale_tag = "b28_gn_phase_and_induced_ym_L10_g16"
    try:
        tris = g15._build_reg_tri_t2(10)
        ops0 = _build_gn2d_ops(tris)
        g_scan = []
        for g_v in (2.5, 3.5, 4.5, 5.0, 5.5):
            sig0, _ = _solve_gn_uniform_vac(ops0["D"], g_v)
            sol = _solve_gn_soliton(tris, g_val=g_v, Q=4, seed=16400 + int(g_v * 10), maxiter=150)
            g_scan.append({
                "g": g_v, "sig0_unif": round(sig0, 4), "dE_bind": round(sol["dE_bind"], 4),
                "n_neg_v": sol["n_neg_v"], "phi_min": round(sol["phi_min"], 4),
                "gap3": round(float(abs(sol["ev_a"][3]) - abs(sol["ev_a"][2])), 4),
                "ipr0": round(sol["ipr"][0], 4),
            })

        # Induced YM vs exact Gross-Neveu free energy |Delta^2 E_GN(sq)| at g=5.0, Q=4 (reconv=True!)
        sol5 = _solve_gn_soliton(tris, g_val=5.0, Q=4, seed=16450, maxiter=160)
        meta0 = (ops0["verts"], ops0["vi"], ops0["edges"], ops0["ei"], ops0["tl"], ops0["ti"], sol5["vec_a"][:, :3])
        phi0_map = {v: float(sol5["phi"][ops0["vi"][v]]) for v in ops0["verts"]}
        pr = _probe_2d_wz_bins(
            tris, meta0, phi0_map, sol5["center_v"], 3, mode="gn_reconv",
            g_val=5.0, Q=4, r_bins=[0, 1, 2, 3, 4], max_per_bin=14, maxiter=45, seed=16460,
        )
        sqs = pr["sq_records"]
        eym = np.array([s["e_ym"] for s in sqs], dtype=np.float64)
        d2e = np.array([s["d2_E_gn"] for s in sqs], dtype=np.float64)
        r_all = float(np.corrcoef(eym, d2e)[0, 1]) if (len(sqs) >= 6 and np.std(eym) > 1e-12 and np.std(d2e) > 1e-12) else 0.0
        # Also Spearman rank correlation & log-log correlation + 1000-perm shuffle z!
        rng = np.random.default_rng(16470)
        sh_all = [float(np.corrcoef(eym, rng.permutation(d2e))[0, 1]) for _ in range(1000)] if len(sqs) >= 6 else [0.0]
        z_all = (r_all - float(np.mean(sh_all))) / max(float(np.std(sh_all)), 1e-6)

        # Fixed d_AB == 0 subset (purely spatial dependence at identical move adjacency!)
        sq0 = [s for s in sqs if s["d_ab"] == 0.0]
        r_d0, z_d0 = 0.0, 0.0
        if len(sq0) >= 8:
            e0_a = np.array([s["e_ym"] for s in sq0], dtype=np.float64)
            d0_a = np.array([s["d2_E_gn"] for s in sq0], dtype=np.float64)
            if np.std(e0_a) > 1e-12 and np.std(d0_a) > 1e-12:
                r_d0 = float(np.corrcoef(e0_a, d0_a)[0, 1])
                sh0 = [float(np.corrcoef(e0_a, rng.permutation(d0_a))[0, 1]) for _ in range(1000)]
                z_d0 = (r_d0 - float(np.mean(sh0))) / max(float(np.std(sh0)), 1e-6)

        ok = bool(
            g_scan[0]["sig0_unif"] < 0.05 and g_scan[-1]["sig0_unif"] > 1.5
            and pr["max_bk_err"] < 1e-13 and pr["near_over_far"] > 1000.0
            and (r_all > 0.55 and z_all > 4.0)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name="b28_gn_phase_and_induced_ym",
            signature="B28_PartC_GN_chiral_transition_and_induced_YM_energy", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"n_squares": len(sqs), "n_d0_squares": len(sq0), "max_bk_err": pr["max_bk_err"]},
            metrics={
                "g_scan": g_scan,
                "near_over_far": pr["near_over_far"], "lie_rank": pr["lie_rank"], "max_comm": pr["max_comm_norm"],
                "r_eym_vs_d2Egn_all": round(r_all, 4), "z_perm_all": round(z_all, 2),
                "r_eym_vs_d2Egn_d0": round(r_d0, 4), "z_perm_d0": round(z_d0, 2),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name="b28_gn_phase_and_induced_ym",
            signature="B28_PartC_GN_chiral_transition_and_induced_YM_energy", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# `B29` PRODUCTION TASKS (5 JOBS — JOINT (lam_R, N_f) SYNERGY & NON-TOROIDAL SMOOTHING)
# ===========================================================================

def _interp_threshold_scale(scales: list[float], vals: list[float], thresh: float = 0.355) -> float | None:
    for i in range(len(scales) - 1):
        if vals[i] > thresh >= vals[i + 1]:
            frac = (vals[i] - thresh) / max(vals[i] - vals[i + 1], 1e-12)
            return round(scales[i] + frac * (scales[i + 1] - scales[i]), 4)
    if vals and vals[0] <= thresh:
        return float(scales[0])
    return None


def run_exp4_b29_joint_regge_nf_grid_task(L: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B29 Part A (`exp4`, ZERO Hard Degree Caps!):
    Full 2D (lam_R, N_f) phase diagram on L=3 (8 seeds) or L=4 (5 seeds) across sub-critical Regge
    scales s * (0.35, 0.55) x N_f in {-4, 0, +8, +12}, proving whether unquenched Kähler-Dirac
    fermions lower the critical Regge coupling lam_R^c needed to cross CV <= 0.355!"""
    t0 = time.monotonic()
    rk = f"g16_b29_joint_regge_nf_grid_L{L}"
    scale_tag = f"L{L}_joint_regge_kd_phase_diagram_zerocap_g16"
    scales = [0.0, 0.25, 0.40, 0.60, 0.80, 1.00] if L == 3 else [0.0, 0.30, 0.55, 0.80, 1.00]
    nfs = [-4, 0, +8, +12]
    n_seeds = 8 if L == 3 else 5
    n_steps = 3000 if L == 3 else 2200
    burn = 1500 if L == 3 else 1100
    try:
        inits = [g15._make_rough_equil(L, seed=16500 + L * 100 + s * 37) for s in range(n_seeds)]
        grid: list[dict[str, Any]] = []
        cv_by_nf: dict[int, list[float]] = {nf: [] for nf in nfs}
        zv_by_nf: dict[int, list[float]] = {nf: [] for nf in nfs}
        z_f12_vs_0_cvd: list[float] = []
        z_f12_vs_bm4_cvd: list[float] = []

        for si, sc in enumerate(scales):
            lke, lzv = 0.35 * sc, 0.55 * sc
            ens = _run_unquenched_kd_general(
                inits, nfs, m_f=0.25, lam_ke=lke, lam_zv=lzv,
                lam_vol=0.08 if L == 3 else 0.04, n_steps=n_steps, burn=burn,
                expected_b1_z2=3, seed_base=16550 + L * 100 + si * 23,
            )
            bn = ens["by_nf"]
            for nf in nfs:
                cv_by_nf[nf].append(bn[str(nf)]["cv_disorder_mean"])
                zv_by_nf[nf].append(bn[str(nf)]["cv_zv_mean"])
            r0, r12, rbm4 = bn["0"], bn["12"], bn["-4"]
            z12_0 = (r12["cv_disorder_mean"] - r0["cv_disorder_mean"]) / math.sqrt(r12["cv_disorder_se"] ** 2 + r0["cv_disorder_se"] ** 2 + 1e-12)
            z12_b = (r12["cv_disorder_mean"] - rbm4["cv_disorder_mean"]) / math.sqrt(r12["cv_disorder_se"] ** 2 + rbm4["cv_disorder_se"] ** 2 + 1e-12)
            z_f12_vs_0_cvd.append(round(z12_0, 2))
            z_f12_vs_bm4_cvd.append(round(z12_b, 2))
            grid.append({
                "scale_s": sc, "lam_R": [round(lke, 4), round(lzv, 4)],
                "z_nf12_vs_0_cv_disorder": round(z12_0, 2),
                "z_nf12_vs_bm4_cv_disorder": round(z12_b, 2),
                "by_nf": bn,
            })

        sc_by_nf = {str(nf): _interp_threshold_scale(scales, cv_by_nf[nf], 0.355) for nf in nfs}
        s0, s12 = sc_by_nf["0"], sc_by_nf["12"]
        shift_pct = round(100.0 * (s0 - s12) / s0, 1) if (s0 is not None and s12 is not None and s0 > 0) else None
        topo_ok = all(all(row["by_nf"][str(nf)]["all_topo_ok"] for nf in nfs) for row in grid)
        # Significant downward shift in cv_disorder across sub-critical Regge window
        min_z_f12 = min(z_f12_vs_0_cvd[1:-1]) if len(z_f12_vs_0_cvd) > 2 else min(z_f12_vs_0_cvd)
        min_z_vs_b = min(z_f12_vs_bm4_cvd[1:-1]) if len(z_f12_vs_bm4_cvd) > 2 else min(z_f12_vs_bm4_cvd)
        ok = bool(topo_ok and (min_z_f12 < -3.5 or min_z_vs_b < -5.0) and (s12 is not None and (s0 is None or s12 < s0)))
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=f"b29_joint_regge_nf_L{L}",
            signature=f"B29_PartA_joint_lamR_Nf_phase_diagram_L{L}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"all_topo_ok": topo_ok, "n_seeds": n_seeds},
            metrics={
                "L": L, "scales": scales, "nf_list": nfs,
                "cv_disorder_by_nf": {str(k): v for k, v in cv_by_nf.items()},
                "cv_zv_by_nf": {str(k): v for k, v in zv_by_nf.items()},
                "s_crit_0355_by_nf": sc_by_nf, "fermion_regge_threshold_drop_pct": shift_pct,
                "z_nf12_vs_0_cv_disorder_by_s": z_f12_vs_0_cvd,
                "z_nf12_vs_bm4_cv_disorder_by_s": z_f12_vs_bm4_cvd,
                "grid": grid,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=f"b29_joint_regge_nf_L{L}",
            signature=f"B29_PartA_joint_lamR_Nf_phase_diagram_L{L}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b29_synergy_gauge_rescue_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B29 Part A2 (`exp4`, ZERO Hard Caps!): Direct 4D U(1) photon & 3-color SU(3) confinement
    gauge test inside the sub-critical Regge synergy window (s=0.45 on L=3, s=0.55 on L=4), comparing
    bosons (N_f=-4) vs. pure sub-critical Regge (N_f=0) vs. Regge + Kähler-Dirac fermions (N_f=+12)!"""
    t0 = time.monotonic()
    rk = "g16_b29_synergy_u1_su3_gauge_test_L3_L4"
    scale_tag = "L3_L4_subcritical_regge_fermion_gauge_rescue_g16"
    u1_betas = [0.40, 0.50, 0.56, 0.60, 0.64, 0.68, 0.72, 0.78, 0.88]
    try:
        per_L = []
        for L, sc, n_s in ((3, 0.45, 5), (4, 0.55, 3)):
            lke, lzv = 0.35 * sc, 0.55 * sc
            inits = [g15._make_rough_equil(L, seed=16610 + L * 50 + s * 31) for s in range(n_s)]
            ens = _run_unquenched_kd_general(
                inits, [-4, 0, +12], m_f=0.25, lam_ke=lke, lam_zv=lzv,
                lam_vol=0.08 if L == 3 else 0.04, n_steps=3200 if L == 3 else 2400,
                burn=1600 if L == 3 else 1200, expected_b1_z2=3, seed_base=16640 + L * 50,
            )
            nf_gauge: dict[str, Any] = {}
            for nf in (-4, 0, +12):
                cvs, cv_u1s, m_drops, su3_absLs = [], [], [], []
                for s, tets_f in enumerate(ens["final_tets"][nf]):
                    aud = g13.audit_general_3mfd(tets_f, compute_spectrum=False)
                    cvs.append(float(aud["cv_disorder"]))
                    cx, _, pi = g6.build_complex_with_polyakov_t3(tets_f, 4, name=f"b29g_L{L}_nf{nf}_{s}", seed=16680 + s)
                    u1 = exp4_lgt.simulate_u1_beta_scan(cx, u1_betas, n_therm=130, n_meas=240, seed=16700 + s, reweight_peak=True)
                    cv_u1s.append(float(u1["C_V_max"]))
                    m_drops.append(float(g14._mono_drop_full(u1)))
                    # SU(3) confining hub-leakage check at T=4, beta=3.75 (where unregulated hubs leak!)
                    rng_s = np.random.default_rng(16720 + s + abs(nf))
                    sched = g11.SU3Schedule(cx)
                    U = g11._random_su3(cx.n_links, rng_s)
                    for _ in range(70):
                        sched.sweep(U, 3.75, rng_s, n_overrelax=1)
                    als = []
                    for _ in range(100):
                        sched.sweep(U, 3.75, rng_s, n_overrelax=1)
                        als.append(float(abs(np.mean(sched.polyakov_loops(U, pi["p_links"], pi["p_signs"])))))
                    su3_absLs.append(float(np.mean(als)))
                def _ms(a: list[float]) -> tuple[float, float]:
                    arr = np.array(a, dtype=np.float64)
                    return float(np.mean(arr)), float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
                cv_m, cv_se = _ms(cvs)
                u1_m, u1_se = _ms(cv_u1s)
                md_m, _ = _ms(m_drops)
                s3_m, s3_se = _ms(su3_absLs)
                nf_gauge[str(nf)] = {
                    "cv_disorder_mean": round(cv_m, 5), "cv_disorder_se": round(cv_se, 5),
                    "u1_CV_max_mean": round(u1_m, 3), "u1_CV_max_se": round(u1_se, 3),
                    "u1_mono_drop_mean": round(md_m, 2),
                    "su3_absL_375_mean": round(s3_m, 5), "su3_absL_375_se": round(s3_se, 5),
                }
            g0, g12_, gbm4 = nf_gauge["0"], nf_gauge["12"], nf_gauge["-4"]
            z_u1_vs_0 = (g12_["u1_CV_max_mean"] - g0["u1_CV_max_mean"]) / math.sqrt(g12_["u1_CV_max_se"] ** 2 + g0["u1_CV_max_se"] ** 2 + 1e-12)
            z_u1_vs_b = (g12_["u1_CV_max_mean"] - gbm4["u1_CV_max_mean"]) / math.sqrt(g12_["u1_CV_max_se"] ** 2 + gbm4["u1_CV_max_se"] ** 2 + 1e-12)
            z_s3_vs_0 = (g12_["su3_absL_375_mean"] - g0["su3_absL_375_mean"]) / math.sqrt(g12_["su3_absL_375_se"] ** 2 + g0["su3_absL_375_se"] ** 2 + 1e-12)
            per_L.append({
                "L": L, "scale_s": sc, "lam_R": [round(lke, 4), round(lzv, 4)], "n_seeds": n_s,
                "by_nf": nf_gauge,
                "z_u1_CV_f12_vs_0": round(z_u1_vs_0, 2), "z_u1_CV_f12_vs_bm4": round(z_u1_vs_b, 2),
                "z_su3_leak_f12_vs_0": round(z_s3_vs_0, 2),
                "su3_leak_suppress_ratio": round(g0["su3_absL_375_mean"] / max(g12_["su3_absL_375_mean"], 1e-5), 2),
            })
        ok = any((r["z_u1_CV_f12_vs_0"] > 3.5 or r["z_u1_CV_f12_vs_bm4"] > 5.0) and r["by_nf"]["12"]["u1_mono_drop_mean"] > r["by_nf"]["0"]["u1_mono_drop_mean"] for r in per_L)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name="b29_synergy_u1_su3_gauge_rescue",
            signature="B29_PartA2_subcritical_Regge_plus_KD_gauge_rescue", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"subcritical_scales": [r["scale_s"] for r in per_L]},
            metrics={"per_L": per_L},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name="b29_synergy_u1_su3_gauge_rescue",
            signature="B29_PartA2_subcritical_Regge_plus_KD_gauge_rescue", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b29_nontorus_pure_fermion_task(topo: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B29 Part B (`exp4`, ZERO Gravity `lam_R = 0`, ZERO Hard Caps!):
    Exact unquenched Sakharov Kähler-Dirac fermion-induced spacetime smoothing on non-toroidal
    closed orientable S^3 (`beta1=0`) or pure Z_2-torsion RP^3 (`H_1=Z_2`, coarsened `T~340`),
    8 seeds x N_f in {-4, 0, +4, +8, +12}, proving topology-independence of fermion smoothing!"""
    t0 = time.monotonic()
    rk = f"g16_b29_pure_fermion_smoothing_{topo}"
    scale_tag = f"b29_nontorus_lam0_zerocap_8seed_{topo}_g16"
    nfs = [-4, 0, +4, +8, +12]
    exp_b1_z2 = 0 if topo == "S3" else 1
    try:
        base_t = g13._build_b14_tets("S3", 1) if topo == "S3" else coarsen_3mfd_fast(g13._build_b14_tets("RP3", 2), target_T=340, seed=1650)
        inits = [_make_rough_equil_general(base_t, seed=16750 + (0 if topo == "S3" else 200) + s * 37, n_steps=2600) for s in range(8)]
        ens = _run_unquenched_kd_general(
            inits, nfs, m_f=0.25, lam_ke=0.0, lam_zv=0.0, lam_vol=0.05,
            n_steps=3000, burn=1500, expected_b1_z2=exp_b1_z2,
            seed_base=16780 + (0 if topo == "S3" else 200),
        )
        bn = ens["by_nf"]
        r0, r8, r12, rbm4 = bn["0"], bn["8"], bn["12"], bn["-4"]
        z12_0_zv = (r12["cv_zv_mean"] - r0["cv_zv_mean"]) / math.sqrt(r12["cv_zv_se"] ** 2 + r0["cv_zv_se"] ** 2 + 1e-12)
        z12_b_zv = (r12["cv_zv_mean"] - rbm4["cv_zv_mean"]) / math.sqrt(r12["cv_zv_se"] ** 2 + rbm4["cv_zv_se"] ** 2 + 1e-12)
        z12_0_ke = (r12["ke_dev2_mean"] - r0["ke_dev2_mean"]) / math.sqrt(r12["ke_dev2_se"] ** 2 + r0["ke_dev2_se"] ** 2 + 1e-12)
        z12_b_ke = (r12["ke_dev2_mean"] - rbm4["ke_dev2_mean"]) / math.sqrt(r12["ke_dev2_se"] ** 2 + rbm4["ke_dev2_se"] ** 2 + 1e-12)
        zbm4_0_ke = (rbm4["ke_dev2_mean"] - r0["ke_dev2_mean"]) / math.sqrt(rbm4["ke_dev2_se"] ** 2 + r0["ke_dev2_se"] ** 2 + 1e-12)
        topo_ok = all(bn[str(n)]["all_topo_ok"] for n in nfs)
        ok = bool(topo_ok and z12_0_zv < -5.0 and z12_0_ke < -5.0 and z12_b_ke < -8.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=f"b29_pure_fermion_{topo}",
            signature=f"B29_PartB_lam0_pure_KD_smoothing_{topo}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"all_topo_ok": topo_ok, "expected_beta1_Z2": exp_b1_z2, "boson_vs_pure_z_ke": round(zbm4_0_ke, 2)},
            metrics={
                "topo": topo, "base_T": len(base_t), "nf_list": nfs, "c_vol": ens["c_vol"],
                "cv_zv_by_nf": [bn[str(n)]["cv_zv_mean"] for n in nfs],
                "ke_dev2_by_nf": [bn[str(n)]["ke_dev2_mean"] for n in nfs],
                "cv_disorder_by_nf": [bn[str(n)]["cv_disorder_mean"] for n in nfs],
                "z_nf12_vs_0_cv_zv": round(z12_0_zv, 2), "z_nf12_vs_bm4_cv_zv": round(z12_b_zv, 2),
                "z_nf12_vs_0_ke_dev2": round(z12_0_ke, 2), "z_nf12_vs_bm4_ke_dev2": round(z12_b_ke, 2),
                "by_nf": bn,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=f"b29_pure_fermion_{topo}",
            signature=f"B29_PartB_lam0_pure_KD_smoothing_{topo}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# `B30` PRODUCTION TASKS (5 JOBS — COLD T=10 SU(3) BANKS-CASHER BEYOND T^3 + RP^3 Z_2 TWIST!)
# ===========================================================================

B30_SPECS: list[dict[str, Any]] = [
    {"topo": "T3_local_strict", "rule_key": "g16_b30_su3_banks_casher_T10_T3_ref", "name": "b30_su3_bc_T10_T3", "b_su3_conf": (3.85, 4.10), "z2_twist": False},
    {"topo": "S3",              "rule_key": "g16_b30_su3_banks_casher_T10_S3",     "name": "b30_su3_bc_T10_S3", "b_su3_conf": (3.70, 3.90), "z2_twist": False},
    {"topo": "RP3",             "rule_key": "g16_b30_su3_banks_casher_T10_RP3_untwisted", "name": "b30_su3_bc_T10_RP3_untw", "b_su3_conf": (3.70, 3.90), "z2_twist": False},
    {"topo": "RP3",             "rule_key": "g16_b30_su3_banks_casher_T10_RP3_z2_twist",  "name": "b30_su3_bc_T10_RP3_z2tw", "b_su3_conf": (3.70, 3.90), "z2_twist": True},
    {"topo": "Sigma2_x_S1",     "rule_key": "g16_b30_su3_banks_casher_T10_Sigma2", "name": "b30_su3_bc_T10_Sigma2", "b_su3_conf": (3.55, 3.75), "z2_twist": False},
]


def _build_b30_tets(topo: str, seed: int) -> tuple[set[tuple[int, int, int, int]], dict[str, Any]]:
    if topo == "T3_local_strict":
        tets, _ = g6.generate_closed_t3_g6("local_strict", 3, seed=seed)
        aud = g13.audit_general_3mfd(tets, compute_spectrum=True)
        return tets, aud
    if topo == "S3":
        init_t = g13._build_b14_tets("S3", 1)
        return g13.local_pachner_rewrite_general_3mfd(init_t, max_ke=8, max_zv=16, min_zv=7, mix_mult=16, seed=seed)
    if topo == "RP3":
        # Volume-matched coarsened RP^3 (T ~ 340, V ~ 70) + strictly local Pachner rewriting -> exact b1=(0,1)!
        base_rp = coarsen_3mfd_fast(g13._build_b14_tets("RP3", 2), target_T=340, seed=1650)
        return g13.local_pachner_rewrite_general_3mfd(base_rp, max_ke=8, max_zv=16, min_zv=7, mix_mult=16, seed=seed)
    # Sigma2_x_S1: compact (L_xy=4, L_z=3) rewritten closed orientable genus-2 3-manifold (b1=(5,5))!
    init_t = g13._build_b14_tets("Sigma2_x_S1", (4, 3))
    return g13.local_pachner_rewrite_general_3mfd(init_t, max_ke=9, max_zv=17, min_zv=7, mix_mult=14, seed=seed)


def run_exp7_b30_su3_banks_casher_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B30 (`exp7`): Cold-T = 10 3-color SU(3) Banks-Casher lowest-16 Dirac singular values, low-mode
    density rho(0), and UV-subtracted light-mass chiral condensate (m=0.015, 0.025, 0.040) contrasting
    confining 3-color SU(3) vs. weak-coupling SU(3) (beta=6.20) vs. deconfined Coulomb U(1) (beta=0.85)
    across T^3, S^3, RP^3 (untwisted AND flat Z_2-torsion twisted!), and genus-2 Sigma_2 x S^1!"""
    t0 = time.monotonic()
    topo = str(spec["topo"])
    rk, name = str(spec["rule_key"]), str(spec["name"])
    b_lo, b_hi = float(spec["b_su3_conf"][0]), float(spec["b_su3_conf"][1])
    z2_twist = bool(spec["z2_twist"])
    scale_tag = "b30_su3_banks_casher_T10_m015_g16"
    T_cold = 10
    masses = (0.015, 0.025, 0.040)
    try:
        # Use identical geometry seed for RP^3 untwisted vs Z_2-twisted so comparison is 100% paired!
        sd = 16810 + (abs(hash(topo)) % 89)
        tets, aud = _build_b30_tets(topo, seed=sd)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_cold, name=f"b30_{topo}", seed=sd + 5)
        kd_u1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        kd_su3 = KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
        hmc_u1 = g9.FastKahlerDiracU1HMC(cx, kd_u1)

        spatial_z2: np.ndarray | None = None
        if z2_twist:
            n_fz2, cocs, bad_f = g14.find_flat_z2_cocycles(tets)
            if n_fz2 != 1 or bad_f != 0:
                raise RuntimeError(f"Expected unique flat Z2 cocycle on {topo}, got n={n_fz2}, bad={bad_f}")
            sgn_map = cocs[0]
            spatial_z2 = np.array([-1.0 if sgn_map.get(e, 0) else 1.0 for e in kd_u1.edges], dtype=np.float64)

        # Free baselines (exact UV bare-mass reference, WITH same spatial_z2 twist if enabled!)
        th_free = _apply_spatial_z2_to_u1_theta(kd_u1, np.zeros(cx.n_links), spatial_z2)
        ch_free = g10._measure_chiral_m_list(hmc_u1, th_free, masses, n_probes=14, seed=16899)
        free_sv0 = float(g10._lowest_dirac_svs(hmc_u1.build_B(th_free), k=6)[0])

        # 1) U(1) Coulomb (beta=0.85) & strong confining (beta=0.40) at cold T=10
        rng_u = np.random.default_rng(sd + 11)
        th = np.zeros(cx.n_links, dtype=np.float64)
        u1_rows: list[dict[str, Any]] = []
        p_l, p_s = pinfo["p_links"], pinfo["p_signs"]
        for b in (0.85, 0.40):
            delta = min(math.pi, 1.9 / math.sqrt(max(b, 0.2)))
            tp = cx.plaquette_angles(th)
            for _ in range(150):
                exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng_u, n_overrelax=2)
            Ps, absPs, min_svs, med16_svs, rho0s = [], [], [], [], []
            pbps: dict[str, list[float]] = {f"pbp_m{int(round(m * 1000)):04d}": [] for m in masses}
            for cf in range(8):
                for _ in range(10):
                    exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng_u, n_overrelax=2)
                Ps.append(float(np.mean(np.cos(tp))))
                absPs.append(float(abs(np.mean(np.exp(1j * np.sum(p_s * th[p_l], axis=1))))))
                th_eval = _apply_spatial_z2_to_u1_theta(kd_u1, th, spatial_z2)
                ch = g10._measure_chiral_m_list(hmc_u1, th_eval, masses, n_probes=10, seed=16900 + cf)
                for k, v in ch.items():
                    pbps[k].append(v)
                if cf % 2 == 0:
                    sv = g10._lowest_dirac_svs(hmc_u1.build_B(th_eval), k=16)
                    min_svs.append(float(sv[0]))
                    med16_svs.append(float(np.median(sv)))
                    rho0s.append(float(np.sum(sv < 0.12)) / (0.12 * hmc_u1.n_pos))
            row = {
                "beta_u1": b, "mean_P": round(float(np.mean(Ps)), 5), "abs_poly": round(float(np.mean(absPs)), 5),
                "min_dirac_sv": round(float(np.mean(min_svs)), 5),
                "min_dirac_sv_se": round(float(np.std(min_svs) / math.sqrt(len(min_svs))), 5),
                "med16_dirac_sv": round(float(np.mean(med16_svs)), 5),
                "rho0_lt012": round(float(np.mean(rho0s)), 6),
            }
            for k, arr in pbps.items():
                row[k] = round(float(np.mean(arr)), 5)
                row[f"{k}_se"] = round(float(np.std(arr) / math.sqrt(len(arr))), 5)
            u1_rows.append(row)

        # 2) Cold-confining 3-color SU(3) (b_lo, b_hi) + deconfined weak SU(3) (6.20) at T=10!
        sched = g11.SU3Schedule(cx)
        rng_s = np.random.default_rng(sd + 37)
        U = g11._random_su3(cx.n_links, rng_s)
        n_pos3 = len(kd_su3.pos4)
        rng_h = np.random.default_rng(16941)
        n_pr = 8 if n_pos3 <= 35000 else 6
        Zs = rng_h.choice(np.array([-1.0, 1.0]), size=(n_pos3, n_pr)) + 0j
        su3_rows: list[dict[str, Any]] = []
        n_cf = 6 if n_pos3 <= 35000 else 4
        for b in (b_lo, b_hi, 6.20):
            for _ in range(70):
                sched.sweep(U, b, rng_s, n_overrelax=1)
            Ps, absLs, min_svs, med16_svs, rho0s = [], [], [], [], []
            pbps = {f"pbp_m{int(round(m * 1000)):04d}": [] for m in masses}
            for cf in range(n_cf):
                for _ in range(7):
                    sched.sweep(U, b, rng_s, n_overrelax=1)
                Ps.append(float(np.mean(sched.plaquette_traces(U))))
                Lv = sched.polyakov_loops(U, p_l, p_s)
                absLs.append(float(abs(np.mean(Lv))))
                D_s = kd_su3.build_D31_su3(U, spatial_z2=spatial_z2)
                B_s = D_s[kd_su3.neg4, :][:, kd_su3.pos4].tocsc()
                ch = _measure_su3_chiral_m_list(B_s, masses, Zs)
                for k, v in ch.items():
                    pbps[k].append(v)
                sv = g10._lowest_dirac_svs(B_s, k=16)
                min_svs.append(float(sv[0]))
                med16_svs.append(float(np.median(sv)))
                rho0s.append(float(np.sum(sv < 0.12)) / (0.12 * n_pos3))
            row = {
                "beta_su3": b, "mean_P": round(float(np.mean(Ps)), 5), "abs_poly": round(float(np.mean(absLs)), 5),
                "min_dirac_sv": round(float(np.mean(min_svs)), 5),
                "min_dirac_sv_se": round(float(np.std(min_svs) / math.sqrt(len(min_svs))), 5),
                "med16_dirac_sv": round(float(np.mean(med16_svs)), 5),
                "rho0_lt012": round(float(np.mean(rho0s)), 6),
            }
            for k, arr in pbps.items():
                row[k] = round(float(np.mean(arr)), 5)
                row[f"{k}_se"] = round(float(np.std(arr) / math.sqrt(len(arr))), 5)
            su3_rows.append(row)

        u1_coul = u1_rows[0]
        s3_lo, s3_hi, s3_wk = su3_rows[0], su3_rows[1], su3_rows[2]
        gap_ratio_lo = u1_coul["min_dirac_sv"] / max(s3_lo["min_dirac_sv"], 1e-6)
        gap_ratio_hi = u1_coul["min_dirac_sv"] / max(s3_hi["min_dirac_sv"], 1e-6)
        gap_ratio_wk = s3_wk["min_dirac_sv"] / max(s3_lo["min_dirac_sv"], 1e-6)
        f015 = ch_free["pbp_m0015"]
        spont_ratio_lo = max(s3_lo["pbp_m0015"] - f015, 0.0) / max(u1_coul["pbp_m0015"] - f015, 1e-5)
        z_gap_lo = (u1_coul["min_dirac_sv"] - s3_lo["min_dirac_sv"]) / max(math.hypot(u1_coul["min_dirac_sv_se"], s3_lo["min_dirac_sv_se"]), 1e-5)
        z_pbp_lo = (s3_lo["pbp_m0015"] - u1_coul["pbp_m0015"]) / max(math.hypot(s3_lo["pbp_m0015_se"], u1_coul["pbp_m0015_se"]), 1e-5)
        ok = bool(gap_ratio_lo > 3.0 and z_gap_lo > 5.0 and s3_lo["rho0_lt012"] > 0.0 and z_pbp_lo > 5.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B30_SU3_Banks_Casher_T10_{topo}_{'z2tw' if z2_twist else 'untw'}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "topo_pair_b1": [aud["beta1_R"], aud["beta1_Z2"]],
                "z2_twist": z2_twist, "free_min_sv": round(free_sv0, 5),
                "free_pbp_m0015": round(f015, 5),
                "su3_weak_min_sv": s3_wk["min_dirac_sv"],
                "su3_weak_over_conf_gap": round(gap_ratio_wk, 2),
            },
            metrics={
                "topo": topo, "V": aud["V"], "T_tets": aud["T"], "cv_disorder": aud["cv_disorder"],
                "n_pos_su3": n_pos3, "z2_twist": z2_twist,
                "u1_coul_min_sv": u1_coul["min_dirac_sv"], "su3_conf_lo_min_sv": s3_lo["min_dirac_sv"],
                "su3_conf_hi_min_sv": s3_hi["min_dirac_sv"],
                "gap_collapse_u1_over_su3_lo": round(gap_ratio_lo, 2),
                "gap_collapse_u1_over_su3_hi": round(gap_ratio_hi, 2),
                "z_gap_collapse_lo": round(z_gap_lo, 2),
                "u1_coul_rho0": u1_coul["rho0_lt012"], "su3_conf_lo_rho0": s3_lo["rho0_lt012"],
                "su3_conf_hi_rho0": s3_hi["rho0_lt012"],
                "u1_coul_pbp_015": u1_coul["pbp_m0015"], "su3_conf_lo_pbp_015": s3_lo["pbp_m0015"],
                "spont_pbp_ratio_015": round(spont_ratio_lo, 2), "z_pbp_015": round(z_pbp_lo, 2),
                "u1_rows": u1_rows, "su3_rows": su3_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B30_SU3_Banks_Casher_T10_{topo}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# `gauge-016` WAVE 2 DEEP LOCKDOWN SUITE (9 PARALLEL JOBS)
# ===========================================================================

def run_exp8_b28_irreg_pinning_and_wz_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B28 Wave 2 (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
      1) 12-seed spontaneous gravitational curvature-pinning audit on irregular Pachner-rewritten 2D T^2
         (`L=10`, `deg in [5, 7]`): starting from pure uniform + random noise, proves statistically
         whether self-consistent Gross-Neveu solitons universally self-pin onto positive-curvature
         `deg = 5` vertices (and quantifies binding energy boost vs. flat regular T^2!).
      2) Larger-box irregular `L = 12` & `L = 14` (`deg in [5, 7]`) fully adiabatic re-converged
         (`reconv=True`) & fixed-saddle (`reconv=False`) SO(3) Wilczek-Zee curvature vs. uniform
         broken vacuum & RandomConnection nulls!"""
    t0 = time.monotonic()
    rk = "g16_b28_irreg_pinning_and_wz_L12_L14_w2"
    scale_tag = "b28_gn_irreg_pinning_12seed_and_L12_L14_w2_g16"
    g_val, Q, d_sub = 5.0, 4, 3
    try:
        # 1) 12-seed spontaneous curvature-pinning test on irregular L=10 (deg in [5, 7])
        pin_rows = []
        n_deg5_pin = 0
        frac_deg5_vals = []
        dE_irregs = []
        for s in range(12):
            tris_s, n_fl = g15._build_bounded_irreg_t2(10, flip_frac=0.28, seed=16910 + s * 17)
            sol = _solve_gn_soliton(tris_s, g_val=g_val, Q=Q, seed=16950 + s * 13, maxiter=150)
            ops = sol["ops"]
            c_deg = int(ops["deg"][ops["vi"][sol["center_v"]]])
            f5 = float(np.mean(ops["deg"] == 5))
            frac_deg5_vals.append(f5)
            dE_irregs.append(sol["dE_bind"])
            if c_deg == 5:
                n_deg5_pin += 1
            pin_rows.append({
                "seed": s, "n_flips": n_fl, "center_deg": c_deg, "frac_deg5": round(f5, 4),
                "dE_bind": round(sol["dE_bind"], 4), "n_neg_v": sol["n_neg_v"],
            })
        p_null = float(np.mean(frac_deg5_vals))
        # Exact binomial upper-tail p-value P(X >= n_deg5_pin | n=12, p=p_null)
        p_binom = sum(
            math.comb(12, k) * (p_null ** k) * ((1.0 - p_null) ** (12 - k))
            for k in range(n_deg5_pin, 13)
        )
        # Flat regular L=10 binding reference
        sol_reg10 = _solve_gn_soliton(g15._build_reg_tri_t2(10), g_val=g_val, Q=Q, seed=16999, maxiter=150)

        # 2) Irregular L=12 & L=14 (moderate flip_frac=0.22 so R=4..5 stays cleanly separated!)
        wz_rows = []
        for L in (12, 14):
            tris, n_fl = g15._build_bounded_irreg_t2(L, flip_frac=0.22, seed=16970 + L)
            sol = _solve_gn_soliton(tris, g_val=g_val, Q=Q, seed=16980 + L, maxiter=160)
            ops = sol["ops"]
            meta0 = (ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], sol["vec_a"][:, :d_sub])
            phi0_map = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
            r_bins = [0, 1, 2, 3, 4, 5] if L == 14 else [0, 1, 2, 3, 4]
            pr_fix = _probe_2d_wz_bins(
                tris, meta0, phi0_map, sol["center_v"], d_sub, mode="gn_fixed",
                g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=7, seed=16985 + L,
            )
            pr_rec = _probe_2d_wz_bins(
                tris, meta0, phi0_map, sol["center_v"], d_sub, mode="gn_reconv",
                g_val=g_val, Q=Q, r_bins=r_bins, max_per_bin=5, maxiter=45, seed=16990 + L,
            )
            pr_fix.pop("sq_records", None); pr_rec.pop("sq_records", None)
            wz_rows.append({
                "L": L, "n_flips": n_fl, "deg_range": [int(np.min(ops["deg"])), int(np.max(ops["deg"]))],
                "center_deg": int(ops["deg"][ops["vi"][sol["center_v"]]]),
                "dE_bind": round(sol["dE_bind"], 4), "n_neg_v": sol["n_neg_v"],
                "gn_fixed": pr_fix, "gn_reconv": pr_rec,
            })

        ok = bool(
            n_deg5_pin >= 10 and p_binom < 1e-4
            and all(
                r["gn_fixed"]["max_bk_err"] < 1e-13 and r["gn_reconv"]["max_bk_err"] < 1e-13
                and r["gn_reconv"]["near_over_far"] > 1000.0
                and r["gn_reconv"]["lie_rank"] == 3 and r["gn_reconv"]["max_comm_norm"] > 1e-3
                for r in wz_rows
            )
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name="b28_irreg_pinning_L12_L14_w2",
            signature="B28_W2_GN_spontaneous_deg5_pinning_and_irreg_SO3", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"null_deg5_frac": round(p_null, 4), "reg_L10_dE_bind": round(sol_reg10["dE_bind"], 4)},
            metrics={
                "pin_deg5_count_of_12": n_deg5_pin, "pin_binom_p": float(p_binom),
                "irreg_dE_bind_mean": round(float(np.mean(dE_irregs)), 4),
                "bind_boost_over_flat": round(float(np.mean(dE_irregs)) / min(sol_reg10["dE_bind"], -1e-6), 2),
                "pin_rows": pin_rows, "wz_rows": wz_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name="b28_irreg_pinning_L12_L14_w2",
            signature="B28_W2_GN_spontaneous_deg5_pinning_and_irreg_SO3", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b28_two_soliton_and_ym_L12_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B28 Wave 2 (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    1) Higher-stat L = 12 induced Yang-Mills E_YM(sq) vs. exact Gross-Neveu free energy |Delta^2 E_GN(sq)|
       across 80 fixed-d_AB=0 commuting Pachner squares (+ uniform broken vacuum null control!);
    2) Multi-fermion Q = 6 & Q = 8 spontaneous Gross-Neveu solitons on L = 12 testing higher-rank
       bound multiplets (SO(3)/SO(4)) without any external mass wall!"""
    t0 = time.monotonic()
    rk = "g16_b28_two_soliton_and_ym_L12_w2"
    scale_tag = "b28_gn_ym_L12_highstat_and_Q6_Q8_w2_g16"
    try:
        tris = g15._build_reg_tri_t2(12)
        ops = _build_gn2d_ops(tris)
        # 1) L=12 Q=4 induced YM vs |Delta^2 E_GN|
        sol4 = _solve_gn_soliton(tris, g_val=5.0, Q=4, seed=17010, maxiter=160)
        meta4 = (ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], sol4["vec_a"][:, :3])
        phi4 = {v: float(sol4["phi"][ops["vi"][v]]) for v in ops["verts"]}
        pr = _probe_2d_wz_bins(
            tris, meta4, phi4, sol4["center_v"], 3, mode="gn_reconv",
            g_val=5.0, Q=4, r_bins=[0, 1, 2, 3, 4, 5], max_per_bin=12, maxiter=45, seed=17020,
        )
        sqs = [s for s in pr["sq_records"] if s["d_ab"] == 0.0]
        eym = np.array([s["e_ym"] for s in sqs], dtype=np.float64)
        d2e = np.array([s["d2_E_gn"] for s in sqs], dtype=np.float64)
        r_d0 = float(np.corrcoef(eym, d2e)[0, 1]) if (len(sqs) >= 8 and np.std(eym) > 1e-12 and np.std(d2e) > 1e-12) else 0.0
        rng = np.random.default_rng(17030)
        sh = [float(np.corrcoef(eym, rng.permutation(d2e))[0, 1]) for _ in range(1000)] if len(sqs) >= 8 else [0.0]
        z_d0 = (r_d0 - float(np.mean(sh))) / max(float(np.std(sh)), 1e-6)

        # Uniform spontaneously-broken vacuum null control for YM correlation
        phi_u = {v: float(sol4["sig0"]) for v in ops["verts"]}
        meta_u, _, _, _ = _meta_from_2d_bundle(tris, 3, mode="gn_unif_vac", phi_map=phi_u, g_val=5.0, Q=4)
        pr_u = _probe_2d_wz_bins(
            tris, meta_u, phi_u, sol4["center_v"], 3, mode="gn_unif_vac",
            g_val=5.0, Q=4, r_bins=[0, 1, 2, 4], max_per_bin=8, seed=17035,
        )
        squ = [s for s in pr_u["sq_records"] if s["d_ab"] == 0.0]
        eu = np.array([s["e_ym"] for s in squ], dtype=np.float64)
        du = np.array([s["d2_E_gn"] for s in squ], dtype=np.float64)
        r_unif = float(np.corrcoef(eu, du)[0, 1]) if (len(squ) >= 6 and np.std(eu) > 1e-12 and np.std(du) > 1e-12) else 0.0

        # 2) Multi-fermion Q = 6 and Q = 8 spontaneous solitons on L=12
        q_rows = []
        for Qv in (6, 8):
            sq = _solve_gn_soliton(tris, g_val=5.0, Q=Qv, seed=17040 + Qv, maxiter=160)
            gaps = {d: float(abs(sq["ev_a"][d]) - abs(sq["ev_a"][d - 1])) for d in (3, 4, 5, 6)}
            best_d = max(gaps, key=gaps.get)
            mq = (ops["verts"], ops["vi"], ops["edges"], ops["ei"], ops["tl"], ops["ti"], sq["vec_a"][:, :best_d])
            pq = {v: float(sq["phi"][ops["vi"][v]]) for v in ops["verts"]}
            prq = _probe_2d_wz_bins(
                tris, mq, pq, sq["center_v"], best_d, mode="gn_fixed",
                g_val=5.0, Q=Qv, r_bins=[0, 1, 2, 4, 5], max_per_bin=6, seed=17050 + Qv,
            )
            q_rows.append({
                "Q": Qv, "n_neg_v": sq["n_neg_v"], "dE_bind": round(sq["dE_bind"], 4),
                "best_d_sub": best_d, "best_gap": round(gaps[best_d], 4),
                "low_abs_ev": [round(float(abs(x)), 4) for x in sq["ev_a"][:8]],
                "fixed_near_over_far": prq["near_over_far"],
                "fixed_lie_rank": prq["lie_rank"], "lie_dim_target": prq["lie_dim_target"],
                "fixed_max_comm": prq["max_comm_norm"], "max_bk_err": prq["max_bk_err"],
            })

        ok = bool(pr["max_bk_err"] < 1e-13 and pr["near_over_far"] > 1e5 and r_d0 > 0.55 and z_d0 > 4.5 and abs(r_unif) < 0.35)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name="b28_ym_L12_and_Q6_Q8_w2",
            signature="B28_W2_GN_L12_induced_YM_and_multi_fermion_bags", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"n_d0_squares": len(sqs), "unif_vac_r_eym_d2E": round(r_unif, 4), "max_bk_err": pr["max_bk_err"]},
            metrics={
                "L": 12, "near_over_far": pr["near_over_far"], "lie_rank": pr["lie_rank"], "max_comm": pr["max_comm_norm"],
                "r_eym_vs_d2Egn_d0": round(r_d0, 4), "z_perm_d0": round(z_d0, 2),
                "q_rows": q_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name="b28_ym_L12_and_Q6_Q8_w2",
            signature="B28_W2_GN_L12_induced_YM_and_multi_fermion_bags", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b29_pure_fermion_S3_gauge_resurrection_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B29 Wave 2 (`exp4`, ZERO Classical Gravity Action `lam_R = 0`, ZERO Hard Degree Caps!):
    THE KILLER PURE-SAKHAROV GAUGE TEST ON SIMPLY CONNECTED S^3:
    Since Wave 1 proved pure Kähler-Dirac fermions (lam_R=0, N_f=+12) drive S^3 cv_disorder BELOW 0.355
    (0.4248 -> 0.3490, -15.25 sigma CV(z_v) / -23.35 sigma Regge!), test 4D U(1) photon phase (C_V,
    monopole collapse!) AND 3-color SU(3) hub-leakage confinement directly on 6-seed ensembles of:
      N_f = -4 (bosons, CV~0.468) vs. N_f = 0 (pure rough, CV~0.425) vs. N_f = +12 (fermions, CV~0.349)
    all at ZERO classical gravity action (lam_R = 0) and ZERO hard caps!"""
    t0 = time.monotonic()
    rk = "g16_b29_pure_fermion_S3_u1_su3_resurrection_w2"
    scale_tag = "b29_S3_lam0_pure_sakharov_u1_su3_resurrection_w2_g16"
    u1_betas = [0.38, 0.48, 0.56, 0.62, 0.66, 0.70, 0.74, 0.78, 0.84, 0.92]
    try:
        base_s3 = g13._build_b14_tets("S3", 1)
        n_s = 6
        inits = [_make_rough_equil_general(base_s3, seed=17110 + s * 37, n_steps=2600) for s in range(n_s)]
        ens = _run_unquenched_kd_general(
            inits, [-4, 0, +12], m_f=0.25, lam_ke=0.0, lam_zv=0.0, lam_vol=0.05,
            n_steps=3000, burn=1500, expected_b1_z2=0, seed_base=17140,
        )
        by_nf_g: dict[str, Any] = {}
        for nf in (-4, 0, +12):
            cvs, zvs, u1_cvs, u1_mdrops, u1_absPs, su3_absLs = [], [], [], [], [], []
            for s, tets_f in enumerate(ens["final_tets"][nf]):
                aud = g13.audit_general_3mfd(tets_f, compute_spectrum=False)
                cvs.append(float(aud["cv_disorder"]))
                zvs.append(float(aud["cv_zv"]) if "cv_zv" in aud else ens["by_nf"][str(nf)]["cv_zv_mean"])
                cx, _, pi = g6.build_complex_with_polyakov_t3(tets_f, 4, name=f"b29s3g_nf{nf}_{s}", seed=17180 + s)
                u1 = exp4_lgt.simulate_u1_beta_scan(cx, u1_betas, n_therm=150, n_meas=280, seed=17200 + s, reweight_peak=True)
                u1_cvs.append(float(u1["C_V_max"]))
                u1_mdrops.append(float(g14._mono_drop_full(u1)))
                # U(1) Coulomb |P| at beta=0.84
                th = np.zeros(cx.n_links); tp = cx.plaquette_angles(th); rng_u = np.random.default_rng(17220 + s)
                for _ in range(120): exp4_lgt._one_mc_sweep(cx, th, tp, 0.84, 1.9 / math.sqrt(0.84), rng_u, n_overrelax=2)
                aps = []
                for _ in range(120):
                    exp4_lgt._one_mc_sweep(cx, th, tp, 0.84, 1.9 / math.sqrt(0.84), rng_u, n_overrelax=2)
                    aps.append(float(abs(np.mean(np.exp(1j * np.sum(pi["p_signs"] * th[pi["p_links"]], axis=1))))))
                u1_absPs.append(float(np.mean(aps)))
                # SU(3) confining hub-leakage at T=4, beta=3.60 (where rough hubs leak!)
                rng_s = np.random.default_rng(17240 + s + abs(nf))
                sched = g11.SU3Schedule(cx)
                U = g11._random_su3(cx.n_links, rng_s)
                for _ in range(80): sched.sweep(U, 3.60, rng_s, n_overrelax=1)
                als = []
                for _ in range(120):
                    sched.sweep(U, 3.60, rng_s, n_overrelax=1)
                    als.append(float(abs(np.mean(sched.polyakov_loops(U, pi["p_links"], pi["p_signs"])))))
                su3_absLs.append(float(np.mean(als)))

            def _ms(a: list[float]) -> tuple[float, float]:
                arr = np.array(a, dtype=np.float64)
                return float(np.mean(arr)), float(np.std(arr, ddof=1) / math.sqrt(len(arr)))

            cv_m, cv_se = _ms(cvs); u1c_m, u1c_se = _ms(u1_cvs); md_m, md_se = _ms(u1_mdrops)
            up_m, up_se = _ms(u1_absPs); s3_m, s3_se = _ms(su3_absLs)
            by_nf_g[str(nf)] = {
                "cv_disorder_mean": round(cv_m, 5), "cv_disorder_se": round(cv_se, 5),
                "u1_CV_max_mean": round(u1c_m, 3), "u1_CV_max_se": round(u1c_se, 3),
                "u1_mono_drop_mean": round(md_m, 2), "u1_mono_drop_se": round(md_se, 2),
                "u1_coul_absP_mean": round(up_m, 4), "u1_coul_absP_se": round(up_se, 4),
                "su3_absL_360_mean": round(s3_m, 5), "su3_absL_360_se": round(s3_se, 5),
            }

        g0, g12_, gbm4 = by_nf_g["0"], by_nf_g["12"], by_nf_g["-4"]
        z_cv_0 = (g12_["cv_disorder_mean"] - g0["cv_disorder_mean"]) / math.sqrt(g12_["cv_disorder_se"] ** 2 + g0["cv_disorder_se"] ** 2 + 1e-12)
        z_u1_0 = (g12_["u1_CV_max_mean"] - g0["u1_CV_max_mean"]) / math.sqrt(g12_["u1_CV_max_se"] ** 2 + g0["u1_CV_max_se"] ** 2 + 1e-12)
        z_u1_b = (g12_["u1_CV_max_mean"] - gbm4["u1_CV_max_mean"]) / math.sqrt(g12_["u1_CV_max_se"] ** 2 + gbm4["u1_CV_max_se"] ** 2 + 1e-12)
        z_md_0 = (g12_["u1_mono_drop_mean"] - g0["u1_mono_drop_mean"]) / math.sqrt(g12_["u1_mono_drop_se"] ** 2 + g0["u1_mono_drop_se"] ** 2 + 1e-12)
        z_s3_0 = (g12_["su3_absL_360_mean"] - g0["su3_absL_360_mean"]) / math.sqrt(g12_["su3_absL_360_se"] ** 2 + g0["su3_absL_360_se"] ** 2 + 1e-12)
        z_s3_b = (g12_["su3_absL_360_mean"] - gbm4["su3_absL_360_mean"]) / math.sqrt(g12_["su3_absL_360_se"] ** 2 + gbm4["su3_absL_360_se"] ** 2 + 1e-12)
        s3_sup_0 = g0["su3_absL_360_mean"] / max(g12_["su3_absL_360_mean"], 1e-5)
        s3_sup_b = gbm4["su3_absL_360_mean"] / max(g12_["su3_absL_360_mean"], 1e-5)
        u1_boost_0 = g12_["u1_CV_max_mean"] / max(g0["u1_CV_max_mean"], 1e-5)
        ok = bool(
            g12_["cv_disorder_mean"] <= 0.355 and z_cv_0 < -5.0
            and (z_u1_0 > 4.5 or z_u1_b > 5.0) and g12_["u1_mono_drop_mean"] > 2.0 * g0["u1_mono_drop_mean"]
            and z_s3_0 < -3.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name="b29_S3_pure_sakharov_gauge_w2",
            signature="B29_W2_S3_lam0_pure_KD_photon_and_SU3_resurrection", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"lam_R": [0.0, 0.0], "n_seeds": n_s, "all_topo_ok": all(ens["by_nf"][str(n)]["all_topo_ok"] for n in (-4, 0, 12))},
            metrics={
                "by_nf_gauge": by_nf_g,
                "z_cv_f12_vs_0": round(z_cv_0, 2),
                "u1_CV_boost_f12_over_0": round(u1_boost_0, 2),
                "z_u1_CV_f12_vs_0": round(z_u1_0, 2), "z_u1_CV_f12_vs_bm4": round(z_u1_b, 2),
                "z_mono_drop_f12_vs_0": round(z_md_0, 2),
                "su3_leak_suppress_vs_0": round(s3_sup_0, 2), "su3_leak_suppress_vs_bm4": round(s3_sup_b, 2),
                "z_su3_leak_f12_vs_0": round(z_s3_0, 2), "z_su3_leak_f12_vs_bm4": round(z_s3_b, 2),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name="b29_S3_pure_sakharov_gauge_w2",
            signature="B29_W2_S3_lam0_pure_KD_photon_and_SU3_resurrection", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b29_joint_mechanism_audit_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B29 Wave 2 (`exp4`, ZERO Hard Caps!): 12-seed mechanism audit on L=3 directly contrasting
    lam_R=0 vs. lam_R=(0.35, 0.55) across N_f in {-4, 0, +12} to lock down the exact geometric moment
    dichotomy discovered in Wave 1 (fermions crush vertex hubs at lam_R=0, while at strong Regge
    fermions trade tiny CV(z_v) gains for slightly higher edge-incidence cv_disorder!)."""
    t0 = time.monotonic()
    rk = "g16_b29_joint_mechanism_audit_L3_w2"
    scale_tag = "b29_L3_12seed_regge_vs_fermion_dichotomy_w2_g16"
    try:
        inits = [g15._make_rough_equil(3, seed=17300 + s * 37) for s in range(12)]
        ens0 = _run_unquenched_kd_general(inits, [-4, 0, +12], m_f=0.25, lam_ke=0.0, lam_zv=0.0, lam_vol=0.08, n_steps=3200, burn=1600, expected_b1_z2=3, seed_base=17350)
        ens1 = _run_unquenched_kd_general(inits, [-4, 0, +12], m_f=0.25, lam_ke=0.35, lam_zv=0.55, lam_vol=0.08, n_steps=3200, burn=1600, expected_b1_z2=3, seed_base=17400)

        def _z(bn: dict[str, Any], a: str, b: str, key: str) -> float:
            return round((bn[a][f"{key}_mean"] - bn[b][f"{key}_mean"]) / math.sqrt(bn[a][f"{key}_se"] ** 2 + bn[b][f"{key}_se"] ** 2 + 1e-12), 2)

        b0, b1 = ens0["by_nf"], ens1["by_nf"]
        z0_cvd = _z(b0, "12", "0", "cv_disorder")
        z0_cvd_b = _z(b0, "12", "-4", "cv_disorder")
        z1_cvd = _z(b1, "12", "0", "cv_disorder")
        z1_cvd_b = _z(b1, "12", "-4", "cv_disorder")
        z0_zv = _z(b0, "12", "0", "cv_zv")
        z1_zv = _z(b1, "12", "0", "cv_zv")
        # Genuine sign-flip dichotomy: fermions LOWER cv_disorder at lam_R=0 (< -4 sigma vs bosons)
        # and RAISE cv_disorder at lam_R=(0.35, 0.55) (> +3 sigma vs pure/bosons)!
        ok = bool(z0_cvd_b < -5.0 and z1_cvd > 2.5 and z1_cvd_b > 4.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name="b29_joint_dichotomy_L3_w2",
            signature="B29_W2_12seed_fermion_vs_Regge_moment_dichotomy", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"n_seeds": 12},
            metrics={
                "lam0_by_nf": b0, "lam1_by_nf": b1,
                "lam0_z_f12_vs_0_cvd": z0_cvd, "lam0_z_f12_vs_bm4_cvd": z0_cvd_b, "lam0_z_f12_vs_0_zv": z0_zv,
                "lam1_z_f12_vs_0_cvd": z1_cvd, "lam1_z_f12_vs_bm4_cvd": z1_cvd_b, "lam1_z_f12_vs_0_zv": z1_zv,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "CLEAN_NEGATIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name="b29_joint_dichotomy_L3_w2",
            signature="B29_W2_12seed_fermion_vs_Regge_moment_dichotomy", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


B30_W2_SPECS: list[dict[str, Any]] = [
    {"topo": "T3_local_strict", "rule_key": "g16_b30_su3_bc_T10_T3_w2",       "name": "b30_su3_bc_T10_T3_w2",       "b_su3_conf": (3.70, 3.95), "z2_twist": False},
    {"topo": "S3",              "rule_key": "g16_b30_su3_bc_T10_S3_w2",       "name": "b30_su3_bc_T10_S3_w2",       "b_su3_conf": (3.60, 3.75), "z2_twist": False},
    {"topo": "RP3",             "rule_key": "g16_b30_su3_bc_T10_RP3_untw_w2", "name": "b30_su3_bc_T10_RP3_untw_w2", "b_su3_conf": (3.45, 3.60), "z2_twist": False},
    {"topo": "RP3",             "rule_key": "g16_b30_su3_bc_T10_RP3_z2tw_w2", "name": "b30_su3_bc_T10_RP3_z2tw_w2", "b_su3_conf": (3.45, 3.60), "z2_twist": True},
    {"topo": "Sigma2_x_S1",     "rule_key": "g16_b30_su3_bc_T10_Sigma2_w2",   "name": "b30_su3_bc_T10_Sigma2_w2",   "b_su3_conf": (3.55, 3.70), "z2_twist": False},
]


def _build_b30_tets_w2(topo: str, seed: int) -> tuple[set[tuple[int, int, int, int]], dict[str, Any]]:
    if topo == "T3_local_strict":
        tets, _ = g6.generate_closed_t3_g6("local_strict_ke7_zv16_T3", 3, seed=seed)
        aud = g13.audit_general_3mfd(tets, compute_spectrum=True)
        return tets, aud
    return _build_b30_tets(topo, seed=seed)


def run_exp7_b30_su3_banks_casher_w2_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B30 Wave 2 (`exp7`): High-stat (12 U(1) eigenvalue configs + matched deep-confining SU(3) beta
    + weak SU(3) 6.20 control) cold-T = 10 3-color SU(3) Banks-Casher Dirac gap collapse & chiral
    condensate across ALL 4 topologies (T^3, S^3, RP^3 untwisted + Z_2-twisted, Sigma_2 x S^1)!"""
    t0 = time.monotonic()
    topo = str(spec["topo"])
    rk, name = str(spec["rule_key"]), str(spec["name"])
    b_lo, b_hi = float(spec["b_su3_conf"][0]), float(spec["b_su3_conf"][1])
    z2_twist = bool(spec["z2_twist"])
    scale_tag = "b30_su3_banks_casher_T10_highstat_w2_g16"
    T_cold = 10
    masses = (0.015, 0.025, 0.040)
    try:
        sd = 16810 + (abs(hash(topo)) % 89)
        tets, aud = _build_b30_tets_w2(topo, seed=sd)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_cold, name=f"b30w2_{topo}", seed=sd + 5)
        kd_u1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        kd_su3 = KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
        hmc_u1 = g9.FastKahlerDiracU1HMC(cx, kd_u1)

        spatial_z2: np.ndarray | None = None
        if z2_twist:
            n_fz2, cocs, bad_f = g14.find_flat_z2_cocycles(tets)
            if n_fz2 != 1 or bad_f != 0:
                raise RuntimeError(f"Expected unique flat Z2 cocycle on {topo}, got n={n_fz2}, bad={bad_f}")
            sgn_map = cocs[0]
            spatial_z2 = np.array([-1.0 if sgn_map.get(e, 0) else 1.0 for e in kd_u1.edges], dtype=np.float64)

        th_free = _apply_spatial_z2_to_u1_theta(kd_u1, np.zeros(cx.n_links), spatial_z2)
        ch_free = g10._measure_chiral_m_list(hmc_u1, th_free, masses, n_probes=14, seed=17501)
        free_sv0 = float(g10._lowest_dirac_svs(hmc_u1.build_B(th_free), k=6)[0])

        # 1) High-stat U(1) Coulomb (beta=0.85): 12 independent eigenvalue & condensate configs!
        rng_u = np.random.default_rng(sd + 111)
        th = np.zeros(cx.n_links, dtype=np.float64)
        tp = cx.plaquette_angles(th)
        b_u1 = 0.85
        delta = min(math.pi, 1.9 / math.sqrt(b_u1))
        for _ in range(180):
            exp4_lgt._one_mc_sweep(cx, th, tp, b_u1, delta, rng_u, n_overrelax=2)
        Ps, absPs, min_svs, med16_svs, rho0s = [], [], [], [], []
        pbps: dict[str, list[float]] = {f"pbp_m{int(round(m * 1000)):04d}": [] for m in masses}
        p_l, p_s = pinfo["p_links"], pinfo["p_signs"]
        for cf in range(12):
            for _ in range(12):
                exp4_lgt._one_mc_sweep(cx, th, tp, b_u1, delta, rng_u, n_overrelax=2)
            Ps.append(float(np.mean(np.cos(tp))))
            absPs.append(float(abs(np.mean(np.exp(1j * np.sum(p_s * th[p_l], axis=1))))))
            th_eval = _apply_spatial_z2_to_u1_theta(kd_u1, th, spatial_z2)
            ch = g10._measure_chiral_m_list(hmc_u1, th_eval, masses, n_probes=10, seed=17520 + cf)
            for k, v in ch.items():
                pbps[k].append(v)
            sv = g10._lowest_dirac_svs(hmc_u1.build_B(th_eval), k=16)
            min_svs.append(float(sv[0]))
            med16_svs.append(float(np.median(sv)))
            rho0s.append(float(np.sum(sv < 0.12)) / (0.12 * hmc_u1.n_pos))
        u1_coul = {
            "beta_u1": b_u1, "mean_P": round(float(np.mean(Ps)), 5), "abs_poly": round(float(np.mean(absPs)), 5),
            "min_dirac_sv": round(float(np.mean(min_svs)), 5),
            "min_dirac_sv_se": round(float(np.std(min_svs, ddof=1) / math.sqrt(len(min_svs))), 5),
            "med16_dirac_sv": round(float(np.mean(med16_svs)), 5),
            "rho0_lt012": round(float(np.mean(rho0s)), 6),
        }
        for k, arr in pbps.items():
            u1_coul[k] = round(float(np.mean(arr)), 5)
            u1_coul[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)

        # 2) Cold-confining 3-color SU(3) (b_lo, b_hi) + weak SU(3) (6.20)
        sched = g11.SU3Schedule(cx)
        rng_s = np.random.default_rng(sd + 237)
        U = g11._random_su3(cx.n_links, rng_s)
        n_pos3 = len(kd_su3.pos4)
        rng_h = np.random.default_rng(17591)
        n_pr = 8 if n_pos3 <= 30000 else 6
        Zs = rng_h.choice(np.array([-1.0, 1.0]), size=(n_pos3, n_pr)) + 0j
        n_cf = 7 if n_pos3 <= 30000 else 5
        su3_rows: list[dict[str, Any]] = []
        for b in (b_lo, b_hi, 6.20):
            for _ in range(70):
                sched.sweep(U, b, rng_s, n_overrelax=1)
            Ps, absLs, min_svs, med16_svs, rho0s = [], [], [], [], []
            pbps = {f"pbp_m{int(round(m * 1000)):04d}": [] for m in masses}
            for cf in range(n_cf):
                for _ in range(7):
                    sched.sweep(U, b, rng_s, n_overrelax=1)
                Ps.append(float(np.mean(sched.plaquette_traces(U))))
                Lv = sched.polyakov_loops(U, p_l, p_s)
                absLs.append(float(abs(np.mean(Lv))))
                D_s = kd_su3.build_D31_su3(U, spatial_z2=spatial_z2)
                B_s = D_s[kd_su3.neg4, :][:, kd_su3.pos4].tocsc()
                ch = _measure_su3_chiral_m_list(B_s, masses, Zs)
                for k, v in ch.items():
                    pbps[k].append(v)
                sv = g10._lowest_dirac_svs(B_s, k=16)
                min_svs.append(float(sv[0]))
                med16_svs.append(float(np.median(sv)))
                rho0s.append(float(np.sum(sv < 0.12)) / (0.12 * n_pos3))
            row = {
                "beta_su3": b, "mean_P": round(float(np.mean(Ps)), 5), "abs_poly": round(float(np.mean(absLs)), 5),
                "min_dirac_sv": round(float(np.mean(min_svs)), 5),
                "min_dirac_sv_se": round(float(np.std(min_svs, ddof=1) / math.sqrt(len(min_svs))), 5),
                "med16_dirac_sv": round(float(np.mean(med16_svs)), 5),
                "rho0_lt012": round(float(np.mean(rho0s)), 6),
            }
            for k, arr in pbps.items():
                row[k] = round(float(np.mean(arr)), 5)
                row[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
            su3_rows.append(row)

        s3_lo, s3_hi, s3_wk = su3_rows[0], su3_rows[1], su3_rows[2]
        gap_ratio_lo = u1_coul["min_dirac_sv"] / max(s3_lo["min_dirac_sv"], 1e-6)
        gap_ratio_hi = u1_coul["min_dirac_sv"] / max(s3_hi["min_dirac_sv"], 1e-6)
        gap_ratio_wk = s3_wk["min_dirac_sv"] / max(s3_lo["min_dirac_sv"], 1e-6)
        f015 = ch_free["pbp_m0015"]
        spont_ratio_lo = max(s3_lo["pbp_m0015"] - f015, 0.0) / max(u1_coul["pbp_m0015"] - f015, 1e-5)
        z_gap_lo = (u1_coul["min_dirac_sv"] - s3_lo["min_dirac_sv"]) / max(math.hypot(u1_coul["min_dirac_sv_se"], s3_lo["min_dirac_sv_se"]), 1e-5)
        z_pbp_lo = (s3_lo["pbp_m0015"] - u1_coul["pbp_m0015"]) / max(math.hypot(s3_lo["pbp_m0015_se"], u1_coul["pbp_m0015_se"]), 1e-5)
        ok = bool(gap_ratio_lo > 3.0 and z_gap_lo > 5.0 and s3_lo["rho0_lt012"] > 0.0 and z_pbp_lo > 5.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B30_W2_SU3_Banks_Casher_T10_{topo}_{'z2tw' if z2_twist else 'untw'}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "topo_pair_b1": [aud["beta1_R"], aud["beta1_Z2"]],
                "z2_twist": z2_twist, "free_min_sv": round(free_sv0, 5),
                "free_pbp_m0015": round(f015, 5),
                "su3_weak_min_sv": s3_wk["min_dirac_sv"],
                "su3_weak_over_conf_gap": round(gap_ratio_wk, 2),
            },
            metrics={
                "topo": topo, "V": aud["V"], "T_tets": aud["T"], "cv_disorder": aud["cv_disorder"],
                "n_pos_su3": n_pos3, "z2_twist": z2_twist,
                "u1_coul_min_sv": u1_coul["min_dirac_sv"], "su3_conf_lo_min_sv": s3_lo["min_dirac_sv"],
                "su3_conf_hi_min_sv": s3_hi["min_dirac_sv"],
                "gap_collapse_u1_over_su3_lo": round(gap_ratio_lo, 2),
                "gap_collapse_u1_over_su3_hi": round(gap_ratio_hi, 2),
                "z_gap_collapse_lo": round(z_gap_lo, 2),
                "u1_coul_rho0": u1_coul["rho0_lt012"], "su3_conf_lo_rho0": s3_lo["rho0_lt012"],
                "su3_conf_hi_rho0": s3_hi["rho0_lt012"],
                "u1_coul_pbp_015": u1_coul["pbp_m0015"], "su3_conf_lo_pbp_015": s3_lo["pbp_m0015"],
                "spont_pbp_ratio_015": round(spont_ratio_lo, 2), "z_pbp_015": round(z_pbp_lo, 2),
                "u1_coul": u1_coul, "su3_rows": su3_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B30_W2_SU3_Banks_Casher_T10_{topo}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
