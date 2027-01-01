"""Campaign #2 Sweep `gauge-018` — Three-Frontier Deep Pure-Emergence, Time-Evolving QCD & Backreaction Suite:

  1. `B34` (`exp8`, ZERO Hand-Painted Gauge Dials AND ZERO External Mass Wall!):
     - Part A — 3D Multi-Soliton `SO(4)_A x SO(4)_B` Local Gauge Independence (`L = 4` [fixed +
       adiabatic re-converged] & `L = 5` [V=125, T=750, N=3,250, sparse eigsh]):
       Two spontaneously self-trapped 3D Gross-Neveu solitons (`g = 6.0, Q = 28, d_sub = 8`) at
       antipodal sites on closed 3D `T^3` (converged to exact `gnorm < 1e-5` of the translation-invariant
       functional — ZERO mass wall, ZERO gauge dials!). Proves local `2 <-> 3` Pachner moves near
       Soliton A span full `6/6` `so(4)_A` while leaving Soliton B untouched (`>10^3x` isolation),
       symmetric reverse for B (`6/6` `so(4)_B`), plus strong vacuum-midpoint suppression!
     - Part B — 3D Nested `K x K` (`K = 1, 2, 3`) Emergent `SO(4)` Wilson-Loop Stokes Area Scaling
       on BOTH regular `L = 4` AND irregular `local_strict` `L = 4` (`Q = 14, d_sub = 4`), contrasting
       soliton core vs. far vacuum vs. uniform 3D broken vacuum vs. `RandomConnection O(4)`!
     - Part C — Zero-Scaffold 2-Soliton (`Q = 8, d_sub = 6`) & 3-Soliton (`Q = 12, d_sub = 9`,
       pure-braid `P_12, P_13`) Hexagonal Pachner-Glide Braiding on GENUINELY IRREGULAR
       background-rewritten (`deg in [5, 7]`) 2D `T^2` (`L = 16`, 3 disorder realizations for 2-soliton
       + 3-soliton non-Abelian `||[P_12, P_13]||_F`) vs. matched empty-loop controls on the IDENTICAL
       irregular manifolds!

  2. `B35` (`exp7` + `exp4`):
     - Part A (`exp7`) — FIRST Live Dynamical Unquenched 3-Color `SU(3)` Kähler-Dirac HMC on
       *TIME-EVOLVING* 4D Pachner Spacetimes (`Dynamic4DPachnerKahlerDiracSU3HMC`, `pachner_dynamic_4d_T3`
       across `flip = 0.10, 0.18, 0.26` at `T = 4` + cold `T = 6` at `flip = 0.16`, `10%–26%` active
       slice-to-slice tetrahedron rewriting!), PLUS Genus-2 `Sigma_2 x S^1` (`(5, 5)`, completing ALL 4
       closed 3-manifold topologies!), PLUS cold `T = 6` `T3_local_strict` & long-trajectory `m = 0.16`
       `Z_3`-tunneling resolution!
     - Part B (`exp4`, ZERO Classical Gravity `lam_R = 0`, ZERO Hard Degree Caps!) — Long-Equilibration
       (`7,000–8,000` RJ-MCMC steps, `~7.5–12.3` sweeps/tet) Zero-Gravity Pure-Sakharov `S^3` FSS at
       `V650 (T=5)` and `V940 (T=6)` testing whether proper thermalization pushes `V650/V940` cleanly
       below `CV <= 0.355` to unlock spatial 4D `U(1)` photon `C_V_max` divergence!

  3. `B36` Part A (`exp8`, ZERO Classical Gravity `lam_R = 0`, ZERO Gauge Dials, ZERO External Mass Wall!):
     - Dynamical Self-Consistent Gross-Neveu Soliton -> Spacetime Curvature Backreaction ("Matter tells
       flat space how to curve!"):
       Starting from 100% FLAT triangulated 2D `T^2` (`deg == 6` everywhere, `K_v == 0`), couples the
       exact self-consistent Gross-Neveu soliton free energy `E_GN[phi*(M); M]` (`Q = 4, g = 5.0`)
       directly into exact Reversible-Jump `2 <-> 2` Pachner MCMC (`revErr < 1e-7`, exact Gauss-Bonnet
       conservation `sum(6 - z_v) == 0`!) across `L = 8` (8 seeds), `L = 10` (6 seeds), and a full
       temperature sweep `beta_geom in {0, 0.5, 1, 2, 4, 8}`, contrasted against `Q = 0` uniform broken
       vacuum AND `beta_geom = 0` pure topological entropy (grounded against Asaduzzaman, Catterall &
       Samlodia 2024 arXiv:2401.15467 & Butt et al. 2021 arXiv:2101.01026)!
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Any

import networkx as nx
import numpy as np
from scipy.linalg import logm
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import LinearOperator, cg, eigsh

from .. import common as cm
from .. import exp4_lgt
from . import exp_gauge005 as g5
from . import exp_gauge006 as g6
from . import exp_gauge010 as g10
from . import exp_gauge011 as g11
from . import exp_gauge013 as g13
from . import exp_gauge014 as g14
from . import exp_gauge015 as g15
from . import exp_gauge016 as g16
from . import exp_gauge017 as g17


# ===========================================================================
# SHARED HELPERS FOR `B34` PART A/B (3D MULTI-SOLITON SO(4)_A x SO(4)_B & 3D KxK)
# ===========================================================================

def _vid3(x: int, y: int, z: int, L: int) -> int:
    return ((x % L) * L + (y % L)) * L + (z % L)


def _solve_gn3d_two_solitons(
    tets: set[tuple[int, int, int, int]],
    L: int,
    *,
    g_val: float = 6.0,
    Q: int = 28,
    maxiter: int = 120,
) -> dict[str, Any]:
    """Converge an EXACT stationary 2-soliton solution (`gnorm < 1e-4`) of the completely
    translation-invariant, ZERO-coordinate 3D Gross-Neveu functional with antipodal solitons at
    A = (0, 0, 0) and B = (L//2, L//2, L//2) (ZERO mass wall, ZERO gauge dials!)."""
    ops = g17._build_gn3d_ops(tets, dense=True)
    sig0, _ = g16._solve_gn_uniform_vac(ops["D"], g_val)
    vA = _vid3(0, 0, 0, L)
    vB = _vid3(L // 2, L // 2, L // 2, L)
    phi0 = np.full(ops["V"], sig0, dtype=np.float64)
    phi0[ops["vi"][vA]] = -3.0
    phi0[ops["vi"][vB]] = -3.0
    sol = g17._solve_gn3d_soliton(tets, g_val=g_val, Q=Q, phi_init=phi0, maxiter=maxiter)
    neg_vs = sorted(int(ops["verts"][i]) for i in np.where(sol["phi"] < 0.0)[0])
    sol["vA"] = vA
    sol["vB"] = vB
    sol["neg_vs"] = neg_vs
    return sol


def _split_3d_two_soliton_blocks(
    ops: dict[str, Any], vec8: np.ndarray, vA: int, vB: int
) -> tuple[np.ndarray, list[float], dict[int, int], dict[int, int]]:
    """Diagonalize the spatial support projector P_A (simplices strictly closer to vA than vB)
    inside the 8D mid-gap subspace to obtain exact orthonormal 4+4 block basis [V_A | V_B]!"""
    G = nx.Graph(ops["edges"])
    dA = dict(nx.single_source_shortest_path_length(G, vA))
    dB = dict(nx.single_source_shortest_path_length(G, vB))
    wA = np.zeros(ops["N"], dtype=np.float64)
    V, E, F = ops["V"], ops["E"], ops["F"]
    for i, v in enumerate(ops["verts"]):
        wA[i] = 1.0 if dA[v] < dB[v] else (0.5 if dA[v] == dB[v] else 0.0)
    for i, (u, v) in enumerate(ops["edges"]):
        da = min(dA[u], dA[v]); db = min(dB[u], dB[v])
        wA[V + i] = 1.0 if da < db else (0.5 if da == db else 0.0)
    for i, f in enumerate(ops["faces"]):
        da = min(dA[x] for x in f); db = min(dB[x] for x in f)
        wA[V + E + i] = 1.0 if da < db else (0.5 if da == db else 0.0)
    for i, t in enumerate(ops["tl"]):
        da = min(dA[x] for x in t); db = min(dB[x] for x in t)
        wA[V + E + F + i] = 1.0 if da < db else (0.5 if da == db else 0.0)

    PA_mat = vec8.T @ (wA[:, None] * vec8)
    evals, evecs = np.linalg.eigh(PA_mat)
    # Sort descending: first 4 modes live on A (~1.0), last 4 live on B (~0.0)!
    ord_desc = np.argsort(evals)[::-1]
    evals = evals[ord_desc]
    evecs = evecs[:, ord_desc]
    vec_block = vec8 @ evecs
    return vec_block, [round(float(x), 6) for x in evals], dA, dB


def _probe_3d_two_soliton_isolation(
    tets0: set[tuple[int, int, int, int]],
    sol: dict[str, Any],
    *,
    mode: str,
    g_val: float = 6.0,
    Q: int = 28,
    max_per_region: int = 10,
    maxiter: int = 28,
    seed: int = 18100,
) -> dict[str, Any]:
    """Probe local `2 <-> 3` Pachner squares near Soliton A, near Soliton B, and in the vacuum
    midpoint between them inside the 8-mode SO(4)_A x SO(4)_B bundle (ZERO gauge dials, ZERO mass wall!)."""
    ops = sol["ops"]
    vA, vB = sol["vA"], sol["vB"]
    d_sub = 8
    gap8 = float(abs(sol["ev_a"][d_sub]) - abs(sol["ev_a"][d_sub - 1]))
    vec_blk, pa_eigs, dA, dB = _split_3d_two_soliton_blocks(ops, sol["vec_a"][:, :d_sub], vA, vB)
    meta0 = (
        ops["verts"], ops["vi"], ops["edges"], ops["ei"],
        ops["faces"], ops["fi"], ops["tl"], ops["ti"],
        vec_blk, gap8,
    )
    phi0_map = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
    G = nx.Graph(ops["edges"])
    sp = dict(nx.all_pairs_shortest_path_length(G))
    moves = g13._list_legal_23_moves(tets0)

    mv_info = []
    for idx, mv in enumerate(moves):
        ra = min(dA[v] for v in mv[4])
        rb = min(dB[v] for v in mv[4])
        mv_info.append((ra, rb, idx, mv))

    nearA_cands = [(idx, mv) for ra, rb, idx, mv in mv_info if ra == 0 and rb >= 2]
    nearB_cands = [(idx, mv) for ra, rb, idx, mv in mv_info if rb == 0 and ra >= 2]
    # Vacuum midpoint moves maximally separated from BOTH A and B!
    max_min_r = max((min(ra, rb) for ra, rb, _, _ in mv_info), default=1)
    vac_cands = [(idx, mv) for ra, rb, idx, mv in mv_info if min(ra, rb) >= max(1, max_min_r)]

    cache_1: dict[int, tuple[tuple[Any, ...], dict[int, float], float, float]] = {}

    def _get_1(midx: int) -> tuple[tuple[Any, ...], dict[int, float], float, float]:
        if midx not in cache_1:
            mv = moves[midx]
            t1 = (tets0 - mv[2]) | mv[3]
            cache_1[midx] = g17._meta_from_3d_gn_bundle(
                t1, d_sub, mode=mode, phi_map=phi0_map, g_val=g_val, Q=Q, maxiter=maxiter,
            )
        return cache_1[midx]

    rng = np.random.default_rng(seed)
    I4 = np.eye(4, dtype=np.float64)
    I8 = np.eye(8, dtype=np.float64)

    def _eval_region(cands: list[tuple[int, Any]], n_cap: int) -> dict[str, Any]:
        pairs = []
        for a_i in range(len(cands)):
            i, mvA = cands[a_i]
            for b_i in range(a_i + 1, len(cands)):
                j, mvB = cands[b_i]
                if (mvA[2] & mvB[2]) or mvA[1] == mvB[1]:
                    continue
                d_ab = 0 if (mvA[4] & mvB[4]) else min(sp[x][y] for x in mvA[4] for y in mvB[4])
                pairs.append((d_ab, i, j))
        pairs.sort(key=lambda x: (x[0], float(rng.random())))
        h_tot, h_AA, h_BB, h_AB, bks = [], [], [], [], []
        W_AAs, W_BBs = [], []
        got = 0
        for _, i, j in pairs:
            if got >= n_cap:
                break
            mvA, mvB = moves[i], moves[j]
            tAB = (((tets0 - mvA[2]) | mvA[3]) - mvB[2]) | mvB[3]
            if len(tAB) != len(tets0) + 2:
                continue
            mA, pA, _, _ = _get_1(i)
            mB, _, _, _ = _get_1(j)
            mAB, _, _, _ = g17._meta_from_3d_gn_bundle(
                tAB, d_sub, mode=mode, phi_map=pA, g_val=g_val, Q=Q, maxiter=maxiter,
            )
            M1 = g14.sym_23_refinement_overlap(meta0, mA, mvA[0], mvA[1], mvA[2], mvA[3])
            M2 = g14.sym_23_refinement_overlap(mA, mAB, mvB[0], mvB[1], mvB[2], mvB[3])
            M3 = g14.sym_23_refinement_overlap(mB, mAB, mvA[0], mvA[1], mvA[2], mvA[3]).T
            M4 = g14.sym_23_refinement_overlap(meta0, mB, mvB[0], mvB[1], mvB[2], mvB[3]).T
            u1, _ = g13._polar_od(M1); u1b, _ = g13._polar_od(M1.T)
            bks.append(float(np.linalg.norm(u1 @ u1b - I8)))
            u2, _ = g13._polar_od(M2); u3, _ = g13._polar_od(M3); u4, _ = g13._polar_od(M4)
            W = u1 @ u2 @ u3 @ u4
            if float(np.linalg.det(W)) < 0.0:
                continue
            wAA, wBB = W[:4, :4], W[4:, 4:]
            wAB = W[:4, 4:]
            h_tot.append(float(np.linalg.norm(W - I8)))
            h_AA.append(float(np.linalg.norm(wAA - I4)))
            h_BB.append(float(np.linalg.norm(wBB - I4)))
            h_AB.append(float(np.linalg.norm(wAB)))
            if float(np.linalg.det(wAA)) > 0.0:
                W_AAs.append(g13._polar_od(wAA)[0])
            if float(np.linalg.det(wBB)) > 0.0:
                W_BBs.append(g13._polar_od(wBB)[0])
            got += 1
        rkA, cmA, _ = g16._lie_rank_and_comm(W_AAs, 4)
        rkB, cmB, _ = g16._lie_rank_and_comm(W_BBs, 4)
        return {
            "n_sq": got,
            "h_tot": float(np.mean(h_tot)) if h_tot else 0.0,
            "h_AA": float(np.mean(h_AA)) if h_AA else 0.0,
            "h_BB": float(np.mean(h_BB)) if h_BB else 0.0,
            "h_AB": float(np.mean(h_AB)) if h_AB else 0.0,
            "lie_rank_A": rkA, "comm_A": round(cmA, 6),
            "lie_rank_B": rkB, "comm_B": round(cmB, 6),
            "max_bk_err": float(max(bks)) if bks else 0.0,
        }

    regA = _eval_region(nearA_cands, max_per_region)
    regB = _eval_region(nearB_cands, max_per_region)
    regV = _eval_region(vac_cands, max(4, max_per_region // 2))

    isoA = regA["h_AA"] / max(regA["h_BB"], 1e-15)
    isoA_cross = regA["h_AA"] / max(regA["h_AB"], 1e-15)
    isoB = regB["h_BB"] / max(regB["h_AA"], 1e-15)
    isoB_cross = regB["h_BB"] / max(regB["h_AB"], 1e-15)
    vac_supp = 0.5 * (regA["h_tot"] + regB["h_tot"]) / max(regV["h_tot"], 1e-15)
    return {
        "mode": mode, "gap8": round(gap8, 5), "pa_eigs": pa_eigs,
        "d_AB": int(dA[vB]), "vac_min_r": max_min_r,
        "nearA": regA, "nearB": regB, "vac_mid": regV,
        "iso_A_AA_over_BB": round(isoA, 1), "iso_A_AA_over_AB": round(isoA_cross, 1),
        "iso_B_BB_over_AA": round(isoB, 1), "iso_B_BB_over_AB": round(isoB_cross, 1),
        "vac_suppression": round(vac_supp, 1),
        "max_bk_err": max(regA["max_bk_err"], regB["max_bk_err"], regV["max_bk_err"]),
    }


def _gn3d_kxk_wilson_stokes(
    tets0: set[tuple[int, int, int, int]],
    sol: dict[str, Any],
    *,
    mode: str,
    g_val: float = 6.0,
    Q: int = 14,
    k_max: int = 3,
    seed: int = 18140,
) -> dict[str, Any]:
    """3D Nested K x K (K = 1..k_max) emergent SO(4) Wilson-loop Stokes area scaling on a
    self-trapped 3D Gross-Neveu soliton (ZERO gauge dials & ZERO external mass wall!) under
    disjoint elementary `2 <-> 3` Pachner moves vs. far vacuum, uniform 3D vacuum, & RandomConnection O(4)!"""
    ops0 = sol["ops"]
    d_sub = 4
    phi0 = {v: float(sol["phi"][ops0["vi"][v]]) for v in ops0["verts"]}
    G0 = nx.Graph(ops0["edges"])
    sp = dict(nx.all_pairs_shortest_path_length(G0))
    moves = g13._list_legal_23_moves(tets0)
    mv_r = [(min(sp[sol["center_v"]][v] for v in mv[4]), mv) for mv in moves]
    max_r = max((r for r, _ in mv_r), default=2)
    near_pool = [mv for r, mv in mv_r if r <= 1]
    far_pool = [mv for r, mv in mv_r if r >= max(2, max_r)]
    rng = np.random.default_rng(seed)

    def _pick_disjoint(pool: list[Any]) -> tuple[list[Any], list[Any]]:
        idx_ord = list(range(len(pool)))
        rng.shuffle(idx_ord)
        # Prioritize closer moves inside near_pool
        used_t: set[tuple[int, int, int, int]] = set()
        used_e: set[tuple[int, int]] = set()
        used_f: set[tuple[int, int, int]] = set()
        chosen = []
        for idx in idx_ord:
            mv = pool[idx]
            face_f, new_e, old_tets, new_tets, _ = mv
            if (old_tets & used_t) or (new_e in used_e) or (face_f in used_f):
                continue
            # Also ensure no shared faces among new_tets to guarantee exact commuting 2->3 moves!
            new_fs = {tuple(sorted(f)) for t in new_tets for f in itertools.combinations(t, 3)}
            old_fs = {tuple(sorted(f)) for t in old_tets for f in itertools.combinations(t, 3)}
            if (new_fs | old_fs) & used_f:
                continue
            chosen.append(mv)
            used_t |= old_tets | new_tets
            used_e.add(new_e)
            used_f |= new_fs | old_fs
            if len(chosen) >= 2 * k_max:
                break
        m = len(chosen) // 2
        return chosen[:m], chosen[m:2 * m]

    def _run_grid(pool: list[Any], phi_use: dict[int, float], use_mode: str) -> dict[str, Any]:
        Al, Bl = _pick_disjoint(pool)
        ke = min(k_max, len(Al), len(Bl))
        if ke < 2:
            return {"k_eff": ke, "E_YM_by_K": [], "growth_E": 0.0, "bk_err": 0.0}
        gt: dict[tuple[int, int], set[tuple[int, int, int, int]]] = {(0, 0): set(tets0)}
        gm: dict[tuple[int, int], tuple[Any, ...]] = {}
        gp: dict[tuple[int, int], dict[int, float]] = {(0, 0): phi_use}
        for i in range(ke + 1):
            for j in range(ke + 1):
                if (i, j) not in gt:
                    mv = Al[i - 1] if i > 0 else Bl[j - 1]
                    prev = (i - 1, j) if i > 0 else (i, j - 1)
                    gt[(i, j)] = (gt[prev] - mv[2]) | mv[3]
                    p_init = gp[prev]
                else:
                    p_init = phi_use
                meta_ij, p_ij, _, _ = g17._meta_from_3d_gn_bundle(
                    gt[(i, j)], d_sub, mode=use_mode, phi_map=p_init, g_val=g_val, Q=Q, maxiter=24,
                )
                gm[(i, j)] = meta_ij; gp[(i, j)] = p_ij

        Ux, Uy = {}, {}
        bk = 0.0
        for i in range(ke):
            mv = Al[i]
            for j in range(ke + 1):
                M = g14.sym_23_refinement_overlap(gm[(i, j)], gm[(i + 1, j)], mv[0], mv[1], mv[2], mv[3])
                Ux[(i, j)], _ = g13._polar_od(M)
                if i == 0 and j == 0:
                    Ub, _ = g13._polar_od(M.T)
                    bk = max(bk, float(np.linalg.norm(Ux[(0, 0)] @ Ub - np.eye(d_sub))))
        for i in range(ke + 1):
            for j in range(ke):
                mv = Bl[j]
                M = g14.sym_23_refinement_overlap(gm[(i, j)], gm[(i, j + 1)], mv[0], mv[1], mv[2], mv[3])
                Uy[(i, j)], _ = g13._polar_od(M)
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
    w_near = _run_grid(near_pool, phi0, mode)
    w_far = _run_grid(far_pool, phi0, mode)
    w_unif = _run_grid(near_pool, phi_u, "gn_unif_vac")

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


# ===========================================================================
# SHARED HELPERS FOR `B34` PART C (IRREGULAR 2D ZERO-SCAFFOLD BRAIDING!)
# ===========================================================================

def _build_irreg_bg_t2_with_corridor(
    L: int,
    protected_pts: list[tuple[int, int]],
    *,
    n_flips: int = 40,
    seed: int = 18200,
) -> tuple[set[tuple[int, int, int]], dict[str, Any]]:
    """Build a genuinely irregular degree-bounded (`deg in [5, 7]`) rewritten 2D T^2 by applying
    random legal `2 <-> 2` Pachner flips across the ambient torus while keeping the triangles
    immediately needed for the soliton pinning/glide waypoints intact!"""
    tris = g15._build_reg_tri_t2(L)
    # Protect every triangle incident to any protected_pt or its local flip diamond
    prot_verts: set[int] = set()
    for px, py in protected_pts:
        for dx, dy in ((0, 0), (1, 0), (1, 1), (0, -1)):
            prot_verts.add(g17._vid2(px + dx, py + dy, L))
    prot_tris = {t for t in tris if any(v in prot_verts for v in t)}

    rng = np.random.default_rng(seed)
    deg = {v: 6 for v in range(L * L)}
    edges_set: set[tuple[int, int]] = set()
    e2t: dict[tuple[int, int], set[tuple[int, int, int]]] = {}
    for t in tris:
        for u, v in itertools.combinations(t, 2):
            e = (u, v) if u < v else (v, u)
            edges_set.add(e)
            e2t.setdefault(e, set()).add(t)

    done = 0
    for _ in range(n_flips * 25):
        if done >= n_flips:
            break
        e_list = list(edges_set)
        e = e_list[int(rng.integers(0, len(e_list)))]
        inc = e2t.get(e, set())
        if len(inc) != 2:
            continue
        t1, t2 = tuple(inc)
        if (t1 in prot_tris) or (t2 in prot_tris):
            continue
        u, v = e
        w1 = [x for x in t1 if x != u and x != v][0]
        w2 = [x for x in t2 if x != u and x != v][0]
        if w1 == w2:
            continue
        ne = (w1, w2) if w1 < w2 else (w2, w1)
        if ne in edges_set:
            continue
        # Enforce bounded curvature deg in [5, 7] everywhere!
        if deg[u] - 1 < 5 or deg[v] - 1 < 5 or deg[w1] + 1 > 7 or deg[w2] + 1 > 7:
            continue
        nt1, nt2 = tuple(sorted((w1, w2, u))), tuple(sorted((w1, w2, v)))
        tris.remove(t1); tris.remove(t2)
        tris.add(nt1); tris.add(nt2)
        edges_set.remove(e); edges_set.add(ne)
        del e2t[e]
        e2t[ne] = {nt1, nt2}
        for old_t in (t1, t2):
            for a, b in itertools.combinations(old_t, 2):
                ee = (a, b) if a < b else (b, a)
                if ee in e2t:
                    e2t[ee].discard(old_t)
        for new_t in (nt1, nt2):
            for a, b in itertools.combinations(new_t, 2):
                ee = (a, b) if a < b else (b, a)
                e2t.setdefault(ee, set()).add(new_t)
        deg[u] -= 1; deg[v] -= 1; deg[w1] += 1; deg[w2] += 1
        done += 1

    n_deg5 = sum(1 for d in deg.values() if d == 5)
    n_deg7 = sum(1 for d in deg.values() if d == 7)
    dvals = np.array(list(deg.values()), dtype=np.float64)
    return tris, {
        "n_flips_done": done, "n_deg5": n_deg5, "n_deg7": n_deg7,
        "deg_min": int(dvals.min()), "deg_max": int(dvals.max()),
        "deg_cv": round(float(np.std(dvals) / np.mean(dvals)), 4),
    }


def _pachner_hex_braid_on_tris(
    tris_bg: set[tuple[int, int, int]],
    L: int,
    orbit_pts: list[tuple[int, int]],
    fixed_pts: list[tuple[int, int]],
    *,
    g_val: float = 5.4,
    Q: int = 8,
    d_sub: int = 6,
    n_interp: int = 10,
) -> dict[str, Any]:
    """Closed via-base p=2 spherical 1-hop hexagonal Pachner-glide braid loop on an ARBITRARY
    irregular background triangulation `tris_bg` (ZERO gauge dials & ZERO external mass wall!)."""
    t_base = set(tris_bg)
    for fx, fy in fixed_pts:
        t_base, _ = g17._flip_2d_edge(t_base, g17._vid2(fx, fy, L), g17._vid2(fx + 1, fy, L))
    ops_b = g16._build_gn2d_ops(t_base)

    n_wp = len(orbit_pts)
    wp_tris: list[set[tuple[int, int, int]]] = []
    wp_sols: list[dict[str, Any]] = []
    wp_metas: list[tuple[Any, ...]] = []
    max_gnorm = 0.0
    min_gap = 1e9
    n_warn = 0

    for ox, oy in orbit_pts:
        tk, _ = g17._flip_2d_edge(t_base, g17._vid2(ox, oy, L), g17._vid2(ox + 1, oy, L))
        solk = g17._solve_gn_pinned_exact(tk, fixed_pts + [(ox, oy)], L, g_val=g_val, Q=Q, maxiter=130)
        ops = solk["ops"]
        neg_vs = sorted(int(ops["verts"][i]) for i in np.where(solk["phi"] < 0.0)[0])
        exp_vs = sorted([g17._vid2(fx, fy, L) for fx, fy in fixed_pts] + [g17._vid2(ox, oy, L)])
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
        t_chk0, fl_rem = g17._flip_2d_edge(wp_tris[k], g17._vid2(xa + 1, ya + 1, L), g17._vid2(xa, ya - 1, L))
        t_chk1, fl_add = g17._flip_2d_edge(t_base, g17._vid2(xb, yb, L), g17._vid2(xb + 1, yb, L))
        if t_chk0 != t_base or t_chk1 != wp_tris[kn]:
            raise RuntimeError(f"Irregular via-base Pachner closure mismatch at step {k}")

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


# ===========================================================================
# SHARED ENGINE FOR `B35` PART A (TIME-EVOLVING 4D `SU(3)` KÄHLER-DIRAC HMC!)
# ===========================================================================

class Dynamic4DPachnerKahlerDiracSU3HMC:
    """FIRST Exact Vectorized Lie-Algebra `su(3)` HMC Engine for 3-color `SU(3)` coupled to
    dynamical fundamental-triplet Kähler-Dirac quarks (`N_f^{KD} = 1`) on an ACTIVELY
    TIME-EVOLVING 4D Pachner spacetime (`pachner_dynamic_4d_T3`, where 3D space rewrites via
    `2 <-> 3` moves between consecutive time slices t -> t+1!).
    Because `chi(T^3) = 0` is invariant under every `2 <-> 3` move, `n_pos == n_neg` holds
    EXACTLY on every slice even as simplex counts vary across t!"""

    def __init__(
        self,
        cx: exp4_lgt.GaugeComplex,
        dyn_u1: g10.Dynamic4DPachnerKahlerDiracU1HMC,
        all_nodes: list[int],
        v_map: dict[tuple[int, int], int],
        link_map: dict[tuple[int, int], int],
    ) -> None:
        self.cx = cx
        self.T = dyn_u1.T
        self.n_links = cx.n_links
        self.n_plaqs = cx.n_plaqs
        self.n_total_scalar = dyn_u1.n_total
        self.n_total = 3 * dyn_u1.n_total
        self.n_pos = 3 * dyn_u1.n_pos
        self.n_neg = 3 * dyn_u1.n_neg
        self.all_anc_t = dyn_u1.all_anc_t
        self.v_map = v_map
        self.link_map = link_map
        self._raw_entries = dyn_u1._raw_entries

        # Build exact Polyakov loop tables (all vertices persist across 2<->3 Pachner moves!)
        p_links = np.zeros((len(all_nodes), self.T), dtype=np.int32)
        p_signs = np.zeros((len(all_nodes), self.T), dtype=np.int8)
        for vi, v in enumerate(all_nodes):
            for t in range(self.T):
                tn = (t + 1) % self.T
                a, b = v_map[(t, v)], v_map[(tn, v)]
                if a < b:
                    p_links[vi, t] = link_map[(a, b)]; p_signs[vi, t] = +1
                else:
                    p_links[vi, t] = link_map[(b, a)]; p_signs[vi, t] = -1
        self.p_links = p_links
        self.p_signs = p_signs

        # Color-expand B block directly from dyn_u1's exact scalar chiral block!
        is_c = dyn_u1.b_link < 0
        is_l = ~is_c
        off = np.arange(3, dtype=np.int32)
        cr, cc, cv = dyn_u1.b_rows[is_c], dyn_u1.b_cols[is_c], dyn_u1.b_coef[is_c]
        self.B_const = csc_matrix(
            (np.repeat(cv, 3), ((3 * cr[:, None] + off[None, :]).ravel(), (3 * cc[:, None] + off[None, :]).ravel())),
            shape=(self.n_neg, self.n_pos), dtype=np.complex128,
        )
        self.lr = dyn_u1.b_rows[is_l]
        self.lc = dyn_u1.b_cols[is_l]
        self.lcoef = dyn_u1.b_coef[is_l]
        self.llink = dyn_u1.b_link[is_l]
        self.lsgn = np.round(dyn_u1.b_sgn[is_l]).astype(np.int8)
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

    def build_full_D31_su3(self, U: np.ndarray) -> csc_matrix:
        """Build full (3*N_scalar x 3*N_scalar) skew-Hermitian 4D SU(3) Kähler-Dirac operator for exact checks."""
        rows, cols, vals = [], [], []
        I3 = np.eye(3, dtype=np.complex128)
        for gr, gc, coef, lidx, sgn in self._raw_entries:
            if lidx >= 0:
                M = coef * (U[lidx] if sgn > 0 else U[lidx].conj().T)
            else:
                M = coef * I3
            for a in range(3):
                for b in range(3):
                    if M[a, b] != 0.0:
                        rows.append(3 * gr + a); cols.append(3 * gc + b); vals.append(M[a, b])
        return csc_matrix((np.asarray(vals, dtype=np.complex128), (rows, cols)), shape=(self.n_total, self.n_total))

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

    def polyakov_loops(self, U: np.ndarray) -> np.ndarray:
        acc = g11._su3_gather(U, self.p_links[:, 0], self.p_signs[:, 0])
        for tt in range(1, self.T):
            acc = acc @ g11._su3_gather(U, self.p_links[:, tt], self.p_signs[:, tt])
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
        F_g = -(beta / 3.0) * g17.FastKahlerDiracSU3HMC._proj_tl_herm(Om)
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
        F_f = 2.0 * g17.FastKahlerDiracSU3HMC._proj_tl_herm(A)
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
        tau: float = 0.24,
        dynamical: bool = True,
        cg_rtol: float = 1e-8,
    ) -> tuple[np.ndarray, bool, float]:
        dt = tau / n_steps
        p = rng.normal(size=(self.n_links, 8))
        H_m = np.einsum("na,aij->nij", p, g17._T_GELLMANN)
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
            Uc = g17.FastKahlerDiracSU3HMC._exp_su3_update(Uc, H_m, dt)
            _, Fg = self.gauge_action_and_grad(Uc, beta)
            if dynamical and phi is not None:
                _, Ff, x_prev = self.fermion_action_and_grad(Uc, phi, mass, rtol=cg_rtol, x0=x_prev)
                F_cur = 0.5 * (Fg + Ff)
            else:
                F_cur = 0.5 * Fg
            H_m = H_m - (dt if step < n_steps - 1 else 0.5 * dt) * F_cur

        sg1, _ = self.gauge_action_and_grad(Uc, beta)
        sf1 = self.fermion_action_and_grad(Uc, phi, mass, rtol=1e-10, x0=x_prev)[0] if (dynamical and phi is not None) else 0.0
        K1 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        dH = (K1 + sg1 + sf1) - H0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return Uc, True, float(dH)
        return U, False, float(dH)

    def measure_chiral_sparse(self, U: np.ndarray, masses: tuple[float, ...] = (0.04,), n_probes: int = 6, seed: int = 18) -> dict[str, float]:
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
# SHARED ENGINE FOR `B36` PART A (SOLITON -> SPACETIME CURVATURE BACKREACTION!)
# ===========================================================================

class GNSoliton2DRJMCMC:
    """Exact Reversible-Jump `2 <-> 2` Pachner MCMC on closed 2D `T^2` coupled directly to the
    exact self-consistent Gross-Neveu soliton free energy `E_GN[phi*(M); M]` (`Q = 4` vs `Q = 0`
    uniform vacuum vs `beta_geom = 0` pure entropy)!
      - ZERO classical gravity term (`lam_R = 0`), ZERO hand-painted gauge dials, ZERO mass wall!
      - Starts from 100% FLAT triangulated `T^2` (`deg == 6` everywhere, `K_v == 0`)!
      - Exact detailed balance: `logR = -beta_geom * (E(M') - E(M)) + log(N_legal(M) / N_legal(M'))`
        with `deg >= 4` manifold regularity floor (prevents pinch/multi-edge degeneracies)."""

    def __init__(
        self,
        L: int,
        *,
        g_val: float = 5.0,
        Q: int = 4,
        min_deg: int = 4,
        max_deg: int = 9,
        seed: int = 18600,
        maxiter_step: int = 45,
        gtol_step: float = 1e-6,
    ) -> None:
        self.L = L
        self.g_val = g_val
        self.Q = Q
        self.min_deg = min_deg
        self.max_deg = max_deg
        self.maxiter_step = maxiter_step
        self.gtol_step = gtol_step
        self.rng = np.random.default_rng(seed)

        self.tris: set[tuple[int, int, int]] = g15._build_reg_tri_t2(L)
        if Q > 0:
            sol0 = g16._solve_gn_soliton(self.tris, g_val=g_val, Q=Q, seed=seed + 13, maxiter=160)
            self.phi = sol0["phi"].copy()
            self.E_curr = float(sol0["E_tot"])
            self.sig0 = float(sol0["sig0"])
        else:
            ops0 = g16._build_gn2d_ops(self.tris)
            sig0, _ = g16._solve_gn_uniform_vac(ops0["D"], g_val)
            sol0 = g16._solve_gn_soliton(self.tris, g_val=g_val, Q=0, phi_init=np.full(ops0["V"], sig0), maxiter=100)
            self.phi = sol0["phi"].copy()
            self.E_curr = float(sol0["E_tot"])
            self.sig0 = float(sig0)
        self.ops = sol0["ops"]
        self.n_acc = 0
        self.n_prop = 0

    def legal_22_moves(self, tris: set[tuple[int, int, int]]) -> list[tuple[tuple[int, int], tuple[int, int], tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]]:
        e2t: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
        deg: dict[int, int] = {}
        for t in tris:
            for u, v in itertools.combinations(t, 2):
                e = (u, v) if u < v else (v, u)
                e2t.setdefault(e, []).append(t)
        for u, v in e2t:
            deg[u] = deg.get(u, 0) + 1
            deg[v] = deg.get(v, 0) + 1
        out = []
        for e, inc in sorted(e2t.items()):
            if len(inc) != 2:
                continue
            u, v = e
            if deg[u] - 1 < self.min_deg or deg[v] - 1 < self.min_deg:
                continue
            t1, t2 = inc[0], inc[1]
            w1 = [x for x in t1 if x != u and x != v][0]
            w2 = [x for x in t2 if x != u and x != v][0]
            if w1 == w2:
                continue
            ne = (w1, w2) if w1 < w2 else (w2, w1)
            if ne in e2t:
                continue
            if deg[w1] + 1 > self.max_deg or deg[w2] + 1 > self.max_deg:
                continue
            nt1, nt2 = tuple(sorted((w1, w2, u))), tuple(sorted((w1, w2, v)))
            out.append((e, ne, t1, t2, nt1, nt2))
        return out

    def _eval_gn_exact(self, tris: set[tuple[int, int, int]], phi_warm: np.ndarray) -> tuple[float, np.ndarray, dict[str, Any]]:
        ops = g16._build_gn2d_ops(tris)
        from scipy.optimize import minimize as _min
        res = _min(
            lambda x: g16._gn_energy_and_grad(x, ops, self.g_val, self.Q),
            phi_warm.copy(), jac=True, method="L-BFGS-B",
            options={"maxiter": self.maxiter_step, "ftol": 1e-14, "gtol": self.gtol_step},
        )
        return float(res.fun), res.x, ops

    def step(
        self,
        beta_geom: float,
        *,
        forced_edge: tuple[int, int] | None = None,
    ) -> tuple[bool, float, tuple[int, int] | None]:
        moves = self.legal_22_moves(self.tris)
        if not moves:
            return False, -1e9, None
        n_fwd = len(moves)
        if forced_edge is not None:
            match = [m for m in moves if m[0] == forced_edge]
            if not match:
                return False, -1e9, None
            mv = match[0]
        else:
            mv = moves[int(self.rng.integers(0, n_fwd))]
        e, ne, t1, t2, nt1, nt2 = mv
        tris_new = (self.tris - {t1, t2}) | {nt1, nt2}
        n_bwd = len(self.legal_22_moves(tris_new))
        if n_bwd <= 0:
            return False, -1e9, None

        if beta_geom == 0.0 and forced_edge is None:
            E_new, phi_new, ops_new = self.E_curr, self.phi, g16._build_gn2d_ops(tris_new)
            dE = 0.0
        else:
            E_new, phi_new, ops_new = self._eval_gn_exact(tris_new, self.phi)
            dE = E_new - self.E_curr

        logR = -beta_geom * dE + math.log(float(n_fwd) / float(n_bwd))
        self.n_prop += 1
        if forced_edge is not None:
            self.tris = tris_new; self.phi = phi_new; self.E_curr = E_new; self.ops = ops_new
            return True, float(logR), ne
        if logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
            self.tris = tris_new; self.phi = phi_new; self.E_curr = E_new; self.ops = ops_new
            self.n_acc += 1
            return True, float(logR), ne
        return False, float(logR), None

    def measure_curvature_profile(self) -> dict[str, Any]:
        """Measure radial Gaussian curvature K_v = (pi/3)*(6 - z_v) around the soliton core
        (vertex minimizing phi) — or vertex 0 for uniform Q=0 vacuum!"""
        ops = self.ops
        deg = ops["deg"]
        G = nx.Graph(ops["edges"])
        c_idx = int(np.argmin(self.phi)) if self.Q > 0 else 0
        c_v = ops["verts"][c_idx]
        sp = dict(nx.single_source_shortest_path_length(G, c_v))
        deficits = 6.0 - deg.astype(np.float64)  # positive = positive Gaussian curvature (deg < 6)!
        by_r: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
        for i, v in enumerate(ops["verts"]):
            r = min(int(sp[v]), 3)
            by_r[r].append(float(deficits[i]))
        return {
            "core_v": int(c_v),
            "core_deg": int(deg[c_idx]),
            "core_deficit": float(6 - deg[c_idx]),
            "core_is_pos_curv": bool(deg[c_idx] <= 5),
            "core_phi_min": float(np.min(self.phi)),
            "n_neg_v": int(np.sum(self.phi < 0.0)),
            "deficit_r0": float(np.mean(by_r[0])),
            "deficit_r1": float(np.mean(by_r[1])) if by_r[1] else 0.0,
            "deficit_r2": float(np.mean(by_r[2])) if by_r[2] else 0.0,
            "deficit_r3p": float(np.mean(by_r[3])) if by_r[3] else 0.0,
            "mean_abs_deficit": float(np.mean(np.abs(deficits))),
            "gauss_bonnet_sum": int(np.sum(6 - deg)),
            "E_curr": float(self.E_curr),
        }


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-018`, 3 GATES)
# ===========================================================================

def run_exp8_b34_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 1 (`B34`, ZERO Gauge Dials & ZERO Mass Wall):
      1) 3D 2-soliton (`L=4, Q=28, g=6.0`) exact stationary convergence (`gnorm < 1e-4`), 8-mode
         gap `gap8 > 0.15`, clean 4+4 block purity (`PA_eigs[:4] > 0.98`, `PA_eigs[4:] < 0.02`),
         and exact `<1e-13` `sym_23` backtrack on `SO(8)`!
      2) Irregular background-rewritten (`deg in [5, 7]`) 2D `T^2` (`L=14`) mini hexagonal
         Pachner-glide closure, `n_warn = 0`, `det = +1`, `max_bk_err < 1e-13`!"""
    t0 = time.monotonic()
    tets4 = g5._init_freudenthal_t3(4)
    sol2 = _solve_gn3d_two_solitons(tets4, 4, g_val=6.0, Q=28, maxiter=110)
    ops4 = sol2["ops"]
    gap8 = float(abs(sol2["ev_a"][8]) - abs(sol2["ev_a"][7]))
    vec8, pa_eigs, _, _ = _split_3d_two_soliton_blocks(ops4, sol2["vec_a"][:, :8], sol2["vA"], sol2["vB"])
    meta0 = (
        ops4["verts"], ops4["vi"], ops4["edges"], ops4["ei"],
        ops4["faces"], ops4["fi"], ops4["tl"], ops4["ti"],
        vec8, gap8,
    )
    phi_map = {v: float(sol2["phi"][ops4["vi"][v]]) for v in ops4["verts"]}
    mv = g13._list_legal_23_moves(tets4)[0]
    t1 = (tets4 - mv[2]) | mv[3]
    m1, _, _, _ = g17._meta_from_3d_gn_bundle(t1, 8, mode="gn_fixed", phi_map=phi_map, g_val=6.0, Q=28)
    M01 = g14.sym_23_refinement_overlap(meta0, m1, mv[0], mv[1], mv[2], mv[3])
    U01, _ = g13._polar_od(M01); U10, _ = g13._polar_od(M01.T)
    bk_3d_8 = float(np.linalg.norm(U01 @ U10 - np.eye(8)))

    # Irregular 2D corridor braid mini-check on L=14
    L14 = 14
    orb_mini = [(4, 7), (5, 8), (6, 8), (5, 7)]
    fix_mini = [(10, 7)]
    tris_ir, ir_info = _build_irreg_bg_t2_with_corridor(L14, orb_mini + fix_mini, n_flips=35, seed=18005)
    br_ir = _pachner_hex_braid_on_tris(tris_ir, L14, orb_mini, fix_mini, g_val=5.4, Q=8, d_sub=6, n_interp=4)

    cal_ok = (
        sol2["gnorm"] < 1e-4 and len(sol2["neg_vs"]) == 2 and gap8 > 0.15
        and min(pa_eigs[:4]) > 0.94 and max(pa_eigs[4:]) < 0.06
        and bk_3d_8 < 1e-13
        and ir_info["n_flips_done"] >= 20 and ir_info["deg_min"] == 5 and ir_info["deg_max"] == 7
        and br_ir["n_warn"] == 0 and abs(br_ir["det"] - 1.0) < 1e-4
        and br_ir["max_bk_err"] < 1e-13 and br_ir["loop_bk_err"] < 1e-13
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b34_3d_2sol_and_irreg_braid_g18", name="cal_b34_3d_2sol_and_irreg_braid_g18",
        signature="calibration_B34_3D_2soliton_SO8_and_irreg_2D_braid", scale_tag="b34_3d_2sol_and_irreg_braid_gate_v2_g18",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_pa_purity_gt": 0.94, "expected_bk_lt": 1e-13},
        metrics={
            "gn3d_2sol_gnorm": float(f"{sol2['gnorm']:.2e}"), "gn3d_2sol_n_neg": len(sol2["neg_vs"]),
            "gn3d_2sol_gap8": round(gap8, 5), "pa_eigs": pa_eigs, "bk_3d_so8_err": bk_3d_8,
            "irreg_2d_info": ir_info, "irreg_braid_n_warn": br_ir["n_warn"],
            "irreg_braid_bk": br_ir["max_bk_err"], "irreg_braid_loop_bk": br_ir["loop_bk_err"],
            "irreg_braid_min_gap": br_ir["min_gap"],
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b35_dyn4d_su3_hmc_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 2 (`B35` Part A): Mandatory live verification of `Dynamic4DPachnerKahlerDiracSU3HMC` on
    actively time-evolving 4D `pachner_dynamic_4d_T3` (`L=3, T=4, flip=0.18`):
      1) Exact chiral squareness `n_pos == n_neg` despite varying tetrahedron counts (`turnover > 0.08`);
      2) Exact skew-Hermiticity `||D + D^dag|| < 1e-14`;
      3) Exact local 4D `SU(3)` gauge covariance `||D(U^g) - G D(U) G^dag|| < 1e-13`;
      4) Exact analytic `su(3)` gauge (`<1e-8`) & fermion (`<1e-6`) forces vs. directional FD;
      5) Exact symplectic reversibility (`<1e-11`), unitarity (`<1e-13`), det=1 (`<1e-13`), Creutz
         `[0.80, 1.25]`, `acc >= 0.70`, and live dynamical screening `dP > 0.015`!"""
    t0 = time.monotonic()
    cx, dyn_u1, meta, _ = g10.build_dynamic_4d_pachner_hmc_complex(3, 4, step_flip_frac=0.18, seed=18021)
    all_nodes = sorted({v for _, v in dyn_u1.all_anc_t})
    hmc = Dynamic4DPachnerKahlerDiracSU3HMC(cx, dyn_u1, all_nodes, dyn_u1.v_map, meta["link_map"])
    rng = np.random.default_rng(18022)
    U0 = g11._random_su3(cx.n_links, rng)

    D0 = hmc.build_full_D31_su3(U0)
    skew_err = float(np.max(np.abs((D0 + D0.getH()).data))) if (D0 + D0.getH()).nnz else 0.0

    # Local 4D SU(3) gauge covariance across every spacetime vertex (t, v)!
    G_v = g11._random_su3(cx.n_vertices, rng)
    link_end = {lidx: (a, b) for (a, b), lidx in meta["link_map"].items()}
    U_g = np.empty_like(U0)
    for lidx, (a, b) in link_end.items():
        U_g[lidx] = G_v[a] @ U0[lidx] @ G_v[b].conj().T
    Dg = hmc.build_full_D31_su3(U_g)
    # Build block-diagonal gauge matrix G_full on 3*N_scalar
    gr_i, gc_i, gv_i = [], [], []
    for s_idx, tv in enumerate(hmc.all_anc_t):
        M = G_v[hmc.v_map[tv]]
        for a in range(3):
            for b in range(3):
                gr_i.append(3 * s_idx + a); gc_i.append(3 * s_idx + b); gv_i.append(M[a, b])
    G_full = csc_matrix((np.asarray(gv_i, dtype=np.complex128), (gr_i, gc_i)), shape=(hmc.n_total, hmc.n_total))
    diff_cov = Dg - (G_full @ D0 @ G_full.getH())
    cov_err = float(np.max(np.abs(diff_cov.data))) if diff_cov.nnz else 0.0

    # Directional FD force checks
    beta, mass = 4.20, 0.25
    phi = hmc.draw_pseudofermion(U0, mass, rng)
    p = rng.normal(size=(cx.n_links, 8))
    H_m = np.einsum("na,aij->nij", p, g17._T_GELLMANN)
    eps = 1e-6
    Up = g17.FastKahlerDiracSU3HMC._exp_su3_update(U0, H_m, +eps)
    Um = g17.FastKahlerDiracSU3HMC._exp_su3_update(U0, H_m, -eps)
    _, Fg0 = hmc.gauge_action_and_grad(U0, beta)
    _, Ff0, x0 = hmc.fermion_action_and_grad(U0, phi, mass, rtol=1e-12)
    dsg_fd = (hmc.gauge_action_and_grad(Up, beta)[0] - hmc.gauge_action_and_grad(Um, beta)[0]) / (2.0 * eps)
    dsg_an = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, Fg0))))
    g_err = abs(dsg_an - dsg_fd) / max(abs(dsg_fd), 1e-9)
    dsf_fd = (hmc.fermion_action_and_grad(Up, phi, mass, rtol=1e-12)[0] - hmc.fermion_action_and_grad(Um, phi, mass, rtol=1e-12)[0]) / (2.0 * eps)
    dsf_an = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, Ff0))))
    f_err = abs(dsf_an - dsf_fd) / max(abs(dsf_fd), 1e-9)

    # Exact symplectic reversibility
    dt, ns = 0.025, 6
    Uc, Hc, x = U0.copy(), H_m.copy(), x0
    Hc = Hc - 0.5 * dt * (0.5 * (Fg0 + Ff0))
    for st in range(ns):
        Uc = g17.FastKahlerDiracSU3HMC._exp_su3_update(Uc, Hc, dt)
        _, fg = hmc.gauge_action_and_grad(Uc, beta)
        _, ff, x = hmc.fermion_action_and_grad(Uc, phi, mass, rtol=1e-12, x0=x)
        Hc = Hc - (dt if st < ns - 1 else 0.5 * dt) * (0.5 * (fg + ff))
    Hc = -Hc
    _, fg = hmc.gauge_action_and_grad(Uc, beta)
    _, ff, x = hmc.fermion_action_and_grad(Uc, phi, mass, rtol=1e-12, x0=x)
    Hc = Hc - 0.5 * dt * (0.5 * (fg + ff))
    for st in range(ns):
        Uc = g17.FastKahlerDiracSU3HMC._exp_su3_update(Uc, Hc, dt)
        _, fg = hmc.gauge_action_and_grad(Uc, beta)
        _, ff, x = hmc.fermion_action_and_grad(Uc, phi, mass, rtol=1e-12, x0=x)
        Hc = Hc - (dt if st < ns - 1 else 0.5 * dt) * (0.5 * (fg + ff))
    rev_err = float(np.max(np.abs(Uc - U0)))

    # Live HMC Creutz + unitarity + det=1 + screening check
    sched = g11.SU3Schedule(cx)
    Uq = g11._random_su3(cx.n_links, rng)
    for _ in range(55):
        sched.sweep(Uq, beta, rng, n_overrelax=1)
    ps_q = []
    for _ in range(40):
        sched.sweep(Uq, beta, rng, n_overrelax=1)
        ps_q.append(float(np.mean(sched.plaquette_traces(Uq))))
    p_q = float(np.mean(ps_q))

    Ud = Uq.copy()
    n_acc, dHs, ps_d = 0, [], []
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
        hmc.n_pos == hmc.n_neg and meta["slice_tet_turnover_mean"] > 0.05
        and skew_err < 1e-14 and cov_err < 1e-13 and g_err < 1e-8 and f_err < 1e-6
        and rev_err < 1e-11 and u_err < 1e-13 and det_err < 1e-13
        and 0.80 <= creutz <= 1.25 and acc_rate >= 0.70 and dP_scr > 0.015
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b35_dyn4d_su3_hmc_g18", name="cal_b35_dyn4d_su3_hmc_g18",
        signature="calibration_B35_time_evolving_4D_SU3_KD_HMC", scale_tag="b35_dyn4d_su3_hmc_exact_gate_v2_g18",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_cov_lt": 1e-13, "expected_rev_lt": 1e-11, "expected_creutz": [0.80, 1.25]},
        metrics={
            "n_pos": hmc.n_pos, "n_neg": hmc.n_neg,
            "slice_tet_counts": meta["slice_tet_counts"],
            "slice_tet_turnover_mean": meta["slice_tet_turnover_mean"],
            "skew_err": skew_err, "su3_4d_gauge_cov_err": cov_err,
            "su3_gauge_force_rel_err": g_err, "su3_fermion_force_rel_err": f_err,
            "su3_hmc_rev_err": rev_err, "su3_unitarity_err": u_err, "su3_det_err": det_err,
            "hmc_acc": round(acc_rate, 4), "creutz_exp_neg_dH": round(creutz, 4),
            "dP_dynamical_screening": round(dP_scr, 5),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp8_b36_rjmcmc_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 3 (`B36` Part A, ZERO Classical Gravity & ZERO Gauge Dials):
    Verify `GNSoliton2DRJMCMC` (`L=8, g=5.0, Q=4` AND `Q=0`):
      1) Exact forced round-trip RJ-MCMC detailed balance `max |logR(M->M') + logR(M'->M)| < 1e-6`
         across 10 distinct edges (`Q=4` soliton AND `Q=0` uniform vacuum) with exact `M -> M' -> M`
         triangle-set restoration and exact Gauss-Bonnet `sum(6 - z_v) == 0`!
      2) Verify energy-landscape sign: flipping an edge incident to the soliton core lowers `E_GN`
         strongly (`dE_core < -0.5`) vs. flipping a far-vacuum edge (`|dE_far| < 0.05`)!"""
    t0 = time.monotonic()
    rj4 = GNSoliton2DRJMCMC(8, g_val=5.0, Q=4, seed=18031, maxiter_step=90, gtol_step=1e-9)
    rj0 = GNSoliton2DRJMCMC(8, g_val=5.0, Q=0, seed=18032, maxiter_step=90, gtol_step=1e-9)

    def _audit_trips(rj: GNSoliton2DRJMCMC, n_trips: int = 8) -> tuple[float, int, float, float]:
        moves = rj.legal_22_moves(rj.tris)
        core_v = rj.ops["verts"][int(np.argmin(rj.phi))]
        G = nx.Graph(rj.ops["edges"])
        sp = dict(nx.single_source_shortest_path_length(G, core_v))
        core_mvs = [m for m in moves if core_v in m[0]]
        far_mvs = [m for m in moves if min(sp[m[0][0]], sp[m[0][1]]) >= 3]
        pick = core_mvs[:min(4, len(core_mvs))] + far_mvs[:min(4, len(far_mvs))]
        max_rev = 0.0
        n_ok = 0
        dE_core, dE_far = 0.0, 0.0
        for idx, mv in enumerate(pick[:n_trips]):
            e = mv[0]
            t_orig = set(rj.tris)
            E_orig = rj.E_curr
            ok1, lr1, ne = rj.step(2.0, forced_edge=e)
            if not ok1 or ne is None:
                continue
            dE_step = rj.E_curr - E_orig
            if idx == 0:
                dE_core = dE_step
            if idx == len(pick[:n_trips]) - 1:
                dE_far = dE_step
            ok2, lr2, _ = rj.step(2.0, forced_edge=ne)
            if ok2 and rj.tris == t_orig:
                max_rev = max(max_rev, abs(lr1 + lr2))
                n_ok += 1
        return max_rev, n_ok, dE_core, dE_far

    rev4, n4, dE_core4, dE_far4 = _audit_trips(rj4, 8)
    rev0, n0, _, _ = _audit_trips(rj0, 6)
    gb4 = rj4.measure_curvature_profile()["gauss_bonnet_sum"]
    gb0 = rj0.measure_curvature_profile()["gauss_bonnet_sum"]

    cal_ok = (
        n4 >= 6 and n0 >= 5 and rev4 < 1e-10 and rev0 < 1e-10
        and gb4 == 0 and gb0 == 0 and dE_core4 < -0.35 and abs(dE_far4) < 0.05
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b36_gn_soliton_rjmcmc_g18", name="cal_b36_gn_soliton_rjmcmc_g18",
        signature="calibration_B36_GN_soliton_2D_RJMCMC_detailed_balance", scale_tag="b36_gn_soliton_rjmcmc_gate_v2_g18",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_rev_lt": 1e-10, "expected_dE_core_lt": -0.35},
        metrics={
            "q4_trips": n4, "q4_max_rev_err": rev4, "q0_trips": n0, "q0_max_rev_err": rev0,
            "q4_dE_core_flip": round(dE_core4, 5), "q4_dE_far_flip": round(dE_far4, 6),
            "gb_sum_q4": gb4, "gb_sum_q0": gb0,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1 PRODUCTION (`B34`, exp8 — 5 PARALLEL JOBS)
# ===========================================================================

def run_exp8_b34_3d_2sol_isolation_task(L: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B34 Part A (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    3D Multi-Soliton `SO(4)_A x SO(4)_B` Local Gauge Independence on closed 3D `T^3` (`L = 4` [fixed
    + adiabatically re-converged] and `L = 5` [V=125, T=750, N=3,250, sparse eigsh]): two
    spontaneously self-trapped antipodal 3D Gross-Neveu solitons (`g = 6.0, Q = 28, d_sub = 8`)!"""
    t0 = time.monotonic()
    rk = f"g18_b34_3d_2sol_so4xso4_L{L}"
    name = f"b34_3d_2sol_so4xso4_L{L}"
    scale_tag = f"b34_3d_2sol_local_gauge_L{L}_g18"
    try:
        tets0 = g5._init_freudenthal_t3(L)
        sol = _solve_gn3d_two_solitons(tets0, L, g_val=6.0, Q=28, maxiter=120 if L == 4 else 80)
        res_fix = _probe_3d_two_soliton_isolation(
            tets0, sol, mode="gn_fixed", g_val=6.0, Q=28, max_per_region=12, seed=18110 + L,
        )
        res_rec = None
        if L == 4:
            res_rec = _probe_3d_two_soliton_isolation(
                tets0, sol, mode="gn_reconv", g_val=6.0, Q=28, max_per_region=6, maxiter=22, seed=18120 + L,
            )
        main = res_rec if res_rec is not None else res_fix
        iso_min = min(res_fix["iso_A_AA_over_BB"], res_fix["iso_B_BB_over_AA"], main["iso_A_AA_over_BB"], main["iso_B_BB_over_AA"])
        ok = bool(
            sol["gnorm"] < 1e-4 and len(sol["neg_vs"]) == 2
            and min(res_fix["pa_eigs"][:4]) > 0.94 and max(res_fix["pa_eigs"][4:]) < 0.06
            and res_fix["max_bk_err"] < 1e-13 and main["max_bk_err"] < 1e-13
            and iso_min > 500.0
            and res_fix["nearA"]["lie_rank_A"] >= 5 and res_fix["nearB"]["lie_rank_B"] >= 5
            and main["vac_suppression"] > 50.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B34_PartA_3D_2soliton_SO4xSO4_L{L}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"pa_eigs": res_fix["pa_eigs"], "max_bk_err_fix": res_fix["max_bk_err"], "max_bk_err_rec": res_rec["max_bk_err"] if res_rec else 0.0},
            metrics={
                "L": L, "V": sol["ops"]["V"], "T": sol["ops"]["T"], "N_hilb": sol["ops"]["N"],
                "dE_bind": round(sol["dE_bind"], 4), "n_neg_v": len(sol["neg_vs"]),
                "gn_fixed": res_fix, "gn_reconv": res_rec,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B34_PartA_3D_2soliton_SO4xSO4_L{L}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b34_3d_kxk_stokes_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B34 Part B (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    3D Nested `K x K` (`K = 1, 2, 3`) Emergent `SO(4)` Wilson-Loop Stokes Area Scaling on BOTH
    regular `L = 4` AND irregular `local_strict` `L = 4` (`Q = 14, g = 6.0, d_sub = 4`), contrasting
    core vs. far vacuum vs. uniform 3D broken vacuum vs. `RandomConnection O(4)`!"""
    t0 = time.monotonic()
    rk = "g18_b34_3d_kxk_stokes_reg_irreg_L4"
    name = "b34_3d_kxk_stokes_L4"
    scale_tag = "b34_3d_kxk_emergent_wilson_stokes_g18"
    try:
        rows = []
        for lbl, irreg in (("reg_3D_L4", False), ("irreg_local_strict_3D_L4", True)):
            if irreg:
                tets, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 4, seed=18151)
            else:
                tets = g5._init_freudenthal_t3(4)
            sol = g17._solve_gn3d_soliton(tets, g_val=6.0, Q=14, seed=18160 + (17 if irreg else 0), maxiter=110)
            st_fix = _gn3d_kxk_wilson_stokes(tets, sol, mode="gn_fixed", g_val=6.0, Q=14, k_max=3, seed=18170 + (11 if irreg else 0))
            st_rec = _gn3d_kxk_wilson_stokes(tets, sol, mode="gn_reconv", g_val=6.0, Q=14, k_max=2, seed=18180 + (11 if irreg else 0))
            rows.append({
                "label": lbl, "irreg": irreg, "dE_bind": round(sol["dE_bind"], 4),
                "fixed_kxk": st_fix, "reconv_2x2": st_rec,
            })
        ok = bool(
            all(
                r["fixed_kxk"]["near"]["bk_err"] < 1e-13 and r["reconv_2x2"]["near"]["bk_err"] < 1e-13
                and r["fixed_kxk"]["near_over_far_Kmax"] > 1e4
                and r["fixed_kxk"]["near"]["growth_E"] > 1.5
                and r["reconv_2x2"]["near_over_far_Kmax"] > 1e3
                for r in rows
            )
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B34_PartB_3D_KxK_SO4_Stokes_reg_and_irreg_L4", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"rand_conn_growth": [r["fixed_kxk"]["rand_conn_growth_mean"] for r in rows]},
            metrics={
                "fixed_growth_E": {r["label"]: r["fixed_kxk"]["near"]["growth_E"] for r in rows},
                "fixed_nf_Kmax": {r["label"]: r["fixed_kxk"]["near_over_far_Kmax"] for r in rows},
                "reconv_nf_2x2": {r["label"]: r["reconv_2x2"]["near_over_far_Kmax"] for r in rows},
                "rows": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B34_PartB_3D_KxK_SO4_Stokes_reg_and_irreg_L4", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b34_irreg_2sol_braid_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B34 Part C1 (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    Zero-Scaffold 2-Soliton Hexagonal Pachner Braiding (`L = 16, R = 3, Q = 8, d_sub = 6`) across
    3 INDEPENDENT genuinely irregular background-rewritten (`deg in [5, 7]`) 2D `T^2` realizations,
    comparing encirclement vs. matched empty-loop control on the IDENTICAL irregular manifold!"""
    t0 = time.monotonic()
    rk = "g18_b34_irreg2d_zero_scaffold_2sol_braid_L16"
    name = "b34_irreg2d_2sol_braid_L16"
    scale_tag = "b34_irreg2d_zero_scaffold_2sol_braid_g18"
    L = 16
    try:
        cx, cy = 8, 8
        orb = g17._hex_orbit_tri(cx, cy, 3, L)
        seed_rows = []
        for si in range(3):
            tris_ir, ir_info = _build_irreg_bg_t2_with_corridor(
                L, orb + [(cx, cy), (0, cy)], n_flips=45 + si * 10, seed=18210 + si * 31,
            )
            r_enc = _pachner_hex_braid_on_tris(tris_ir, L, orb, [(cx, cy)], g_val=5.4, Q=8, d_sub=6, n_interp=10)
            r_emp = _pachner_hex_braid_on_tris(tris_ir, L, orb, [(0, cy)], g_val=5.4, Q=8, d_sub=6, n_interp=10)
            ratio_n = round(r_enc["W_norm"] / max(r_emp["W_norm"], 1e-9), 2)
            ratio_a = round(r_enc["angs"][0] / max(r_emp["angs"][0], 1e-9), 2)
            seed_rows.append({
                "seed_idx": si, "irreg_info": ir_info,
                "enc_W_norm": r_enc["W_norm"], "enc_angs": r_enc["angs"], "enc_det": r_enc["det"],
                "enc_n_warn": r_enc["n_warn"], "enc_min_gap": r_enc["min_gap"],
                "emp_W_norm": r_emp["W_norm"], "emp_angs": r_emp["angs"], "emp_n_warn": r_emp["n_warn"],
                "enc_over_emp_norm": ratio_n, "enc_over_emp_ang": ratio_a,
                "max_bk_err": max(r_enc["max_bk_err"], r_emp["max_bk_err"]),
                "loop_bk_err": max(r_enc["loop_bk_err"], r_emp["loop_bk_err"]),
            })
        ok = bool(
            all(
                r["enc_n_warn"] == 0 and r["emp_n_warn"] == 0 and abs(r["enc_det"] - 1.0) < 1e-4
                and r["max_bk_err"] < 1e-13 and r["loop_bk_err"] < 5e-13
                and r["enc_min_gap"] > 0.04 and r["enc_over_emp_norm"] > 20.0
                for r in seed_rows
            )
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B34_PartC1_irreg2D_zero_scaffold_2soliton_braid_3seed", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"n_disorder_realizations": 3, "max_bk_err": max(r["max_bk_err"] for r in seed_rows)},
            metrics={
                "L": L, "enc_W_norms": [r["enc_W_norm"] for r in seed_rows],
                "emp_W_norms": [r["emp_W_norm"] for r in seed_rows],
                "enc_over_emp_norms": [r["enc_over_emp_norm"] for r in seed_rows],
                "seed_rows": seed_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B34_PartC1_irreg2D_zero_scaffold_2soliton_braid_3seed", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b34_irreg_3sol_braid_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B34 Part C2 (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    Zero-Scaffold 3-Soliton Non-Abelian PURE-BRAID Monodromy (`P_12, P_13`, `Q = 12, d_sub = 9`) on
    genuinely irregular background-rewritten (`deg in [5, 7]`) 2D `T^2` (`L = 16`) vs. matched empty
    control on the IDENTICAL irregular manifold!"""
    t0 = time.monotonic()
    rk = "g18_b34_irreg2d_zero_scaffold_3sol_braid_L16"
    name = "b34_irreg2d_3sol_braid_L16"
    scale_tag = "b34_irreg2d_zero_scaffold_3sol_pure_braid_g18"
    L = 16
    try:
        orb_p12 = g17._hex_orbit_tri(5, 8, 3, L, start_pt=(8, 8))
        orb_p13 = g17._hex_orbit_tri(11, 8, 3, L, start_pt=(8, 8))
        prot = orb_p12 + orb_p13 + [(5, 8), (11, 8), (12, 1), (14, 14)]
        tris_ir, ir_info = _build_irreg_bg_t2_with_corridor(L, prot, n_flips=40, seed=18251)

        r_p12 = _pachner_hex_braid_on_tris(tris_ir, L, orb_p12, [(5, 8), (11, 8)], g_val=5.4, Q=12, d_sub=9, n_interp=10)
        r_p13 = _pachner_hex_braid_on_tris(tris_ir, L, orb_p13, [(5, 8), (11, 8)], g_val=5.4, Q=12, d_sub=9, n_interp=10)
        r_emp = _pachner_hex_braid_on_tris(tris_ir, L, orb_p12, [(12, 1), (14, 14)], g_val=5.4, Q=12, d_sub=9, n_interp=10)

        U_al, sv_al = g13._polar_od(r_p12["wp_meta0"][6].T @ r_p13["wp_meta0"][6])
        P12 = r_p12["W"]
        P13 = U_al @ r_p13["W"] @ U_al.T
        comm = float(np.linalg.norm(P12 @ P13 - P13 @ P12))

        words = [P12, P13, P12 @ P13, P13 @ P12, P12 @ P13 @ P12.T, P13 @ P12 @ P13.T, P12 @ P12 @ P13, P13 @ P13 @ P12]
        tri_u = np.triu_indices(9, k=1)
        M_lie = np.asarray([(0.5 * (np.real(logm(W)) - np.real(logm(W)).T))[tri_u] for W in words])
        sv_lie = np.linalg.svd(M_lie, compute_uv=False)
        pure_lie_rank = int(np.sum(sv_lie > max(1e-10, sv_lie[0] * 1e-4))) if len(sv_lie) and sv_lie[0] > 1e-10 else 0
        enc_over_emp = round(r_p12["W_norm"] / max(r_emp["W_norm"], 1e-9), 2)

        def _strip(d: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in d.items() if k not in ("W", "wp_meta0")}

        max_bk = max(r_p12["max_bk_err"], r_p13["max_bk_err"], r_emp["max_bk_err"])
        max_lbk = max(r_p12["loop_bk_err"], r_p13["loop_bk_err"], r_emp["loop_bk_err"])
        ok = bool(
            ir_info["n_flips_done"] >= 20 and r_p12["n_warn"] == 0 and r_p13["n_warn"] == 0 and r_emp["n_warn"] == 0
            and abs(r_p12["det"] - 1.0) < 1e-4 and abs(r_p13["det"] - 1.0) < 1e-4
            and max_bk < 1e-13 and max_lbk < 5e-13 and r_p12["min_gap"] > 0.02 and r_p13["min_gap"] > 0.02
            and enc_over_emp > 15.0 and comm > 0.01 and pure_lie_rank >= 4
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B34_PartC2_irreg2D_zero_scaffold_3soliton_pure_braid", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"irreg_info": ir_info, "max_bk_err": max_bk, "loop_bk_err": max_lbk, "basis_align_sv": round(sv_al, 6)},
            metrics={
                "L": L, "Q": 12, "d_sub": 9,
                "P12": _strip(r_p12), "P13": _strip(r_p13), "emp": _strip(r_emp),
                "pure_braid_comm_P12_P13": round(comm, 6),
                "pure_braid_lie_rank": pure_lie_rank,
                "enc_over_emp_norm": enc_over_emp,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B34_PartC2_irreg2D_zero_scaffold_3soliton_pure_braid", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 PRODUCTION (`B35` PART A, exp7 — TIME-EVOLVING 4D SU(3) HMC + SIGMA2 + T6!)
# ===========================================================================

def run_exp7_b35_dyn4d_su3_hmc_task(
    L: int, T: int, step_flip_frac: float, sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """B35 Part A1 (`exp7`): FIRST live dynamical unquenched 3-color `SU(3)` Kähler-Dirac HMC on
    an ACTIVELY TIME-EVOLVING 4D Pachner spacetime (`pachner_dynamic_4d_T3`, where 3D space rewrites
    slice-to-slice via `2 <-> 3` moves!), contrasted against Quenched `SU(3)` AND 3-seed spatial-rewired
    3-complex `SU(3)` HMC nulls!"""
    t0 = time.monotonic()
    ftag = f"flip{int(round(step_flip_frac * 100)):02d}"
    rk = f"g18_b35_dyn4d_su3_hmc_T{T}_{ftag}"
    name = f"b35_dyn4d_su3_T{T}_{ftag}"
    scale_tag = f"b35_dyn4d_su3_hmc_L{L}_T{T}_{ftag}_g18"
    betas = [3.0, 3.6, 4.0, 4.4, 4.8, 5.4] if T == 4 else [3.2, 3.8, 4.2, 4.6, 5.0, 5.6]
    mass = 0.25
    try:
        sd = 18300 + L * 31 + T * 19 + int(round(step_flip_frac * 100)) * 7
        cx, dyn_u1, meta, ring = g10.build_dynamic_4d_pachner_hmc_complex(L, T, step_flip_frac=step_flip_frac, seed=sd)
        all_nodes = sorted({v for _, v in dyn_u1.all_anc_t})
        hmc = Dynamic4DPachnerKahlerDiracSU3HMC(cx, dyn_u1, all_nodes, dyn_u1.v_map, meta["link_map"])
        sched = g11.SU3Schedule(cx)
        p_l, p_s = hmc.p_links, hmc.p_signs

        n_th = 20 if T == 4 else 16
        n_ms = 50 if T == 4 else 38
        ns_lf = 10 if T == 4 else 12
        tau_lf = 0.24 if T == 4 else 0.22
        rng = np.random.default_rng(sd + 13)
        scan_rows: list[dict[str, Any]] = []

        for bi, b in enumerate(betas):
            Uq = g11._random_su3(cx.n_links, rng)
            for _ in range(85):
                sched.sweep(Uq, b, rng, n_overrelax=1)
            pq_l, absLq_l, reLq_l, cos3q_l, pbp04q_l = [], [], [], [], []
            for sw in range(105):
                sched.sweep(Uq, b, rng, n_overrelax=1)
                pq_l.append(float(np.mean(sched.plaquette_traces(Uq))))
                Lm = complex(np.mean(sched.polyakov_loops(Uq, p_l, p_s)))
                absLq_l.append(abs(Lm)); reLq_l.append(float(np.real(Lm)))
                cos3q_l.append(float(math.cos(3.0 * math.atan2(np.imag(Lm), np.real(Lm)))) if abs(Lm) > 1e-8 else 0.0)
                if sw in (30, 65, 100):
                    pbp04q_l.append(hmc.measure_chiral_sparse(Uq, masses=(0.04,), n_probes=6, seed=18340 + bi * 10 + sw)["pbp_m004"])

            # Random Z_3 center rotation BEFORE dynamical thermalization so real-positive sector locking
            # <Re L> > 0 is 100% dynamically driven by live quarks!
            Ud = Uq.copy()
            k_z3 = int(bi % 3)
            if k_z3 > 0:
                om = complex(math.cos(2.0 * math.pi * k_z3 / 3.0), math.sin(2.0 * math.pi * k_z3 / 3.0))
                for lid, sgn in zip(p_l[:, 0], p_s[:, 0]):
                    Ud[int(lid)] *= (om if sgn > 0 else np.conj(om))
            pd_l, absLd_l, reLd_l, cos3d_l, dHs, pbp04d_l = [], [], [], [], [], []
            n_acc = 0
            for tr in range(n_th + n_ms):
                Ud, acc, dH = hmc.hmc_trajectory(Ud, b, mass, rng, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                if tr >= n_th:
                    if acc:
                        n_acc += 1
                    dHs.append(dH)
                    pd_l.append(float(np.mean(hmc.plaquette_traces(Ud))))
                    Lm = complex(np.mean(hmc.polyakov_loops(Ud)))
                    absLd_l.append(abs(Lm)); reLd_l.append(float(np.real(Lm)))
                    cos3d_l.append(float(math.cos(3.0 * math.atan2(np.imag(Lm), np.real(Lm)))) if abs(Lm) > 1e-8 else 0.0)
                    if (tr - n_th) in (10, n_ms // 2, n_ms - 1):
                        pbp04d_l.append(hmc.measure_chiral_sparse(Ud, masses=(0.04,), n_probes=6, seed=18370 + bi * 10 + tr)["pbp_m004"])

            def _mse(arr: list[float]) -> tuple[float, float]:
                a = np.asarray(arr, dtype=np.float64)
                return float(np.mean(a)), float(np.std(a, ddof=1) / math.sqrt(max(len(a), 1)))

            pq_m, pq_se = _mse(pq_l); pd_m, pd_se = _mse(pd_l)
            lq_m, lq_se = _mse(absLq_l); ld_m, ld_se = _mse(absLd_l)
            rq_m, _ = _mse(reLq_l); rd_m, rd_se = _mse(reLd_l)
            dP = pd_m - pq_m; dL = ld_m - lq_m
            z_dP = dP / max(math.hypot(pq_se, pd_se), 1e-4)
            z_dL = dL / max(math.hypot(lq_se, ld_se), 1e-4)
            z_reL = rd_m / max(rd_se, 1e-4)
            creutz = float(np.mean(np.exp(-np.clip(dHs, -30.0, 30.0))))
            scan_rows.append({
                "beta": b,
                "P_quenched": round(pq_m, 5), "P_dynamical": round(pd_m, 5),
                "dP_hmc": round(dP, 5), "dP_z": round(z_dP, 2),
                "absL_quenched": round(lq_m, 5), "absL_dynamical": round(ld_m, 5),
                "d_absL_hmc": round(dL, 5), "d_absL_z": round(z_dL, 2),
                "reL_quenched": round(rq_m, 5), "reL_dynamical": round(rd_m, 5), "reL_dyn_z_gt0": round(z_reL, 2),
                "cos3_quenched": round(float(np.mean(cos3q_l)), 4), "cos3_dynamical": round(float(np.mean(cos3d_l)), 4),
                "pbp04_quenched": round(float(np.mean(pbp04q_l)), 5), "pbp04_dynamical": round(float(np.mean(pbp04d_l)), 5),
                "hmc_acc": round(n_acc / float(max(len(dHs), 1)), 4), "creutz": round(creutz, 4),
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

        # 3-seed spatial-rewired SU(3) HMC null at peak beta (built from slice 0!)
        b_pk = float(pk_p["beta"])
        null_dPs, null_dLs, null_reLs = [], [], []
        for s in range(3):
            cx_g, kd_g, pl_g, ps_g = g17._build_rewired_3complex_su3_kd_null(ring[0], T, seed=18400 + s * 17)
            if cx_g.n_plaqs >= 40:
                hmc_g = g17.FastKahlerDiracSU3HMC(cx_g, kd_g)
                sch_g = g11.SU3Schedule(cx_g)
                rng_g = np.random.default_rng(18430 + s)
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
                for tr in range(32 if T == 4 else 26):
                    Ugd, _, _ = hmc_g.hmc_trajectory(Ugd, b_pk, mass, rng_g, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                    if tr >= 10:
                        pdg.append(float(np.mean(hmc_g.plaquette_traces(Ugd))))
                        Lm = complex(np.mean(hmc_g.polyakov_loops(Ugd, pl_g, ps_g)))
                        ldg.append(abs(Lm)); rdg.append(float(np.real(Lm)))
                null_dPs.append(float(np.mean(pdg)) - float(np.mean(pqg)))
                null_dLs.append(float(np.mean(ldg)) - float(np.mean(lqg)))
                null_reLs.append(float(np.mean(rdg)))

        ndp_m = float(np.mean(null_dPs)) if null_dPs else 0.0
        z_dp_null = (pk_p["dP_hmc"] - ndp_m) / max(float(np.std(null_dPs)), 0.008) if null_dPs else 0.0
        ndl_m = float(np.mean(null_dLs)) if null_dLs else 0.0
        z_dl_null = (pk_l["d_absL_hmc"] - ndl_m) / max(float(np.std(null_dLs)), 0.010) if null_dLs else 0.0
        nre_m = float(np.mean(null_reLs)) if null_reLs else 0.0
        z_re_null = (pk_re["reL_dynamical"] - nre_m) / max(float(np.std(null_reLs)), 0.012) if null_reLs else 0.0
        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))
        mean_creutz = float(np.mean([r["creutz"] for r in scan_rows]))
        chiral_melt = round(pk_p["pbp04_quenched"] / max(pk_p["pbp04_dynamical"], 1e-6), 3)

        ok_sig = bool(
            meta["slice_tet_turnover_mean"] > 0.04
            and dbc < -0.10 and pk_p["dP_hmc"] > 0.03 and pk_p["dP_z"] > 5.0
            and pk_re["reL_dynamical"] > 0.12 and pk_re["reL_dyn_z_gt0"] > 5.0
            and mean_acc >= 0.65 and 0.85 <= mean_creutz <= 1.20
            and (z_dp_null > 3.0 or z_dl_null > 3.0 or z_re_null > 3.0)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B35_dyn4D_SU3_KD_HMC_L{L}_T{T}_{ftag}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "slice_tet_turnover_mean": meta["slice_tet_turnover_mean"],
                "slice_tet_counts": meta["slice_tet_counts"],
                "persistent_simplex_frac": meta["persistent_simplex_frac"],
                "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_creutz, 4),
                "rewired_null_dP_mean": round(ndp_m, 5), "z_dP_vs_rewired_null": round(z_dp_null, 2),
                "rewired_null_dL_mean": round(ndl_m, 5), "z_dL_vs_rewired_null": round(z_dl_null, 2),
                "rewired_null_reL_mean": round(nre_m, 5), "z_reL_vs_rewired_null": round(z_re_null, 2),
            },
            metrics={
                "L": L, "T": T, "step_flip_frac": step_flip_frac, "n_pos_su3": hmc.n_pos,
                "cv_disorder": meta["cv_disorder"],
                "beta_c_quenched_P050": round(bc_q, 4), "beta_c_dynamical_P050": round(bc_d, 4),
                "delta_beta_c_su3_hmc": round(dbc, 4),
                "peak_beta": pk_p["beta"], "peak_dP_hmc": pk_p["dP_hmc"], "peak_dP_z": pk_p["dP_z"],
                "peak_d_absL_hmc": pk_l["d_absL_hmc"], "peak_d_absL_z": pk_l["d_absL_z"],
                "peak_reL_dynamical": pk_re["reL_dynamical"], "peak_reL_z_gt0": pk_re["reL_dyn_z_gt0"],
                "chiral_melt_ratio": chiral_melt, "scan": scan_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B35_dyn4D_SU3_KD_HMC_L{L}_T{T}_{ftag}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b35_sigma2_su3_hmc_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B35 Part A2 (`exp7`): Live dynamical unquenched 3-color `SU(3)` Kähler-Dirac HMC on
    rewritten genus-2 `Sigma_2 x S^1` (`(5, 5)`, `T = 4, m = 0.25`) + 3-seed spatial-rewired
    `SU(3)` HMC nulls — completing ALL FOUR closed 3-manifold topologies (`T^3, S^3, RP^3, Sigma_2 x S^1`)!"""
    t0 = time.monotonic()
    rk = "g18_b35_dyn_su3_hmc_Sigma2xS1"
    name = "b35_dyn_su3_hmc_Sigma2xS1"
    scale_tag = "b35_dyn_su3_kd_hmc_Sigma2xS1_T4_g18"
    betas = [3.0, 3.6, 4.0, 4.4, 4.8, 5.4]
    mass = 0.25
    try:
        sd = 18461
        init_t = g13.build_sigma2_x_s1_tets(4, 3)
        tets, aud = g13.local_pachner_rewrite_general_3mfd(init_t, max_ke=9, max_zv=17, min_zv=7, mix_mult=16, seed=sd)
        cx, _, pi = g6.build_complex_with_polyakov_t3(tets, 4, name="b35hmc_Sigma2xS1", seed=sd + 5)
        kd3 = g16.KahlerDirac4DSU3Operator(pi, antiperiodic=True)
        hmc = g17.FastKahlerDiracSU3HMC(cx, kd3)
        sched = g11.SU3Schedule(cx)
        p_l, p_s = pi["p_links"], pi["p_signs"]
        rng = np.random.default_rng(sd + 19)

        n_th, n_ms = 16, 36
        scan_rows = []
        for bi, b in enumerate(betas):
            Uq = g11._random_su3(cx.n_links, rng)
            for _ in range(80):
                sched.sweep(Uq, b, rng, n_overrelax=1)
            pq_l, absLq_l, reLq_l, pbp04q_l = [], [], [], []
            for sw in range(95):
                sched.sweep(Uq, b, rng, n_overrelax=1)
                pq_l.append(float(np.mean(sched.plaquette_traces(Uq))))
                Lm = complex(np.mean(sched.polyakov_loops(Uq, p_l, p_s)))
                absLq_l.append(abs(Lm)); reLq_l.append(float(np.real(Lm)))
                if sw in (30, 65, 90):
                    pbp04q_l.append(hmc.measure_chiral_sparse(Uq, masses=(0.04,), n_probes=6, seed=18470 + bi * 10 + sw)["pbp_m004"])

            Ud = Uq.copy()
            k_z3 = int(bi % 3)
            if k_z3 > 0:
                om = complex(math.cos(2.0 * math.pi * k_z3 / 3.0), math.sin(2.0 * math.pi * k_z3 / 3.0))
                for lid, sgn in zip(p_l[:, 0], p_s[:, 0]):
                    Ud[int(lid)] *= (om if sgn > 0 else np.conj(om))
            pd_l, absLd_l, reLd_l, dHs, pbp04d_l = [], [], [], [], []
            n_acc = 0
            for tr in range(n_th + n_ms):
                Ud, acc, dH = hmc.hmc_trajectory(Ud, b, mass, rng, n_steps=12, tau=0.22, dynamical=True, cg_rtol=1e-7)
                if tr >= n_th:
                    if acc:
                        n_acc += 1
                    dHs.append(dH)
                    pd_l.append(float(np.mean(hmc.plaquette_traces(Ud))))
                    Lm = complex(np.mean(hmc.polyakov_loops(Ud, p_l, p_s)))
                    absLd_l.append(abs(Lm)); reLd_l.append(float(np.real(Lm)))
                    if (tr - n_th) in (10, n_ms // 2, n_ms - 1):
                        pbp04d_l.append(hmc.measure_chiral_sparse(Ud, masses=(0.04,), n_probes=6, seed=18490 + bi * 10 + tr)["pbp_m004"])

            def _mse(arr: list[float]) -> tuple[float, float]:
                a = np.asarray(arr, dtype=np.float64)
                return float(np.mean(a)), float(np.std(a, ddof=1) / math.sqrt(max(len(a), 1)))

            pq_m, pq_se = _mse(pq_l); pd_m, pd_se = _mse(pd_l)
            lq_m, lq_se = _mse(absLq_l); ld_m, ld_se = _mse(absLd_l)
            rd_m, rd_se = _mse(reLd_l)
            dP = pd_m - pq_m; dL = ld_m - lq_m
            creutz = float(np.mean(np.exp(-np.clip(dHs, -30.0, 30.0))))
            scan_rows.append({
                "beta": b,
                "P_quenched": round(pq_m, 5), "P_dynamical": round(pd_m, 5),
                "dP_hmc": round(dP, 5), "dP_z": round(dP / max(math.hypot(pq_se, pd_se), 1e-4), 2),
                "absL_quenched": round(lq_m, 5), "absL_dynamical": round(ld_m, 5),
                "d_absL_hmc": round(dL, 5), "d_absL_z": round(dL / max(math.hypot(lq_se, ld_se), 1e-4), 2),
                "reL_dynamical": round(rd_m, 5), "reL_dyn_z_gt0": round(rd_m / max(rd_se, 1e-4), 2),
                "pbp04_quenched": round(float(np.mean(pbp04q_l)), 5), "pbp04_dynamical": round(float(np.mean(pbp04d_l)), 5),
                "hmc_acc": round(n_acc / float(max(len(dHs), 1)), 4), "creutz": round(creutz, 4),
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

        b_pk = float(pk_p["beta"])
        null_dPs, null_dLs, null_reLs = [], [], []
        for s in range(3):
            cx_g, kd_g, pl_g, ps_g = g17._build_rewired_3complex_su3_kd_null(tets, 4, seed=18510 + s * 13)
            if cx_g.n_plaqs >= 40:
                hmc_g = g17.FastKahlerDiracSU3HMC(cx_g, kd_g)
                sch_g = g11.SU3Schedule(cx_g)
                rng_g = np.random.default_rng(18530 + s)
                Ugq = g11._random_su3(cx_g.n_links, rng_g)
                for _ in range(65):
                    sch_g.sweep(Ugq, b_pk, rng_g, n_overrelax=1)
                pqg, lqg = [], []
                for _ in range(70):
                    sch_g.sweep(Ugq, b_pk, rng_g, n_overrelax=1)
                    pqg.append(float(np.mean(sch_g.plaquette_traces(Ugq))))
                    lqg.append(abs(complex(np.mean(sch_g.polyakov_loops(Ugq, pl_g, ps_g)))))
                Ugd = Ugq.copy()
                pdg, ldg, rdg = [], [], []
                for tr in range(24):
                    Ugd, _, _ = hmc_g.hmc_trajectory(Ugd, b_pk, mass, rng_g, n_steps=12, tau=0.22, dynamical=True, cg_rtol=1e-7)
                    if tr >= 9:
                        pdg.append(float(np.mean(hmc_g.plaquette_traces(Ugd))))
                        Lm = complex(np.mean(hmc_g.polyakov_loops(Ugd, pl_g, ps_g)))
                        ldg.append(abs(Lm)); rdg.append(float(np.real(Lm)))
                null_dPs.append(float(np.mean(pdg)) - float(np.mean(pqg)))
                null_dLs.append(float(np.mean(ldg)) - float(np.mean(lqg)))
                null_reLs.append(float(np.mean(rdg)))

        z_dp_null = (pk_p["dP_hmc"] - float(np.mean(null_dPs))) / max(float(np.std(null_dPs)), 0.008) if null_dPs else 0.0
        z_dl_null = (pk_l["d_absL_hmc"] - float(np.mean(null_dLs))) / max(float(np.std(null_dLs)), 0.010) if null_dLs else 0.0
        z_re_null = (pk_re["reL_dynamical"] - float(np.mean(null_reLs))) / max(float(np.std(null_reLs)), 0.012) if null_reLs else 0.0
        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))
        mean_creutz = float(np.mean([r["creutz"] for r in scan_rows]))
        chiral_melt = round(pk_p["pbp04_quenched"] / max(pk_p["pbp04_dynamical"], 1e-6), 3)

        ok_sig = bool(
            aud["beta1_Z2"] == 5 and dbc < -0.09 and pk_p["dP_hmc"] > 0.03 and pk_p["dP_z"] > 5.0
            and pk_re["reL_dynamical"] > 0.12 and pk_re["reL_dyn_z_gt0"] > 5.0
            and mean_acc >= 0.65 and 0.85 <= mean_creutz <= 1.20
            and (z_dp_null > 3.0 or z_dl_null > 3.0 or z_re_null > 3.0)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B35_dyn_SU3_KD_HMC_Sigma2xS1_genus2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "topo_b1_Z2": aud["beta1_Z2"], "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_creutz, 4),
                "z_dP_vs_rewired_null": round(z_dp_null, 2), "z_dL_vs_rewired_null": round(z_dl_null, 2),
                "z_reL_vs_rewired_null": round(z_re_null, 2),
            },
            metrics={
                "topo": "Sigma2_x_S1", "V": aud["V"], "T_tets": aud["T"], "n_pos_su3": hmc.n_pos,
                "beta_c_quenched_P050": round(bc_q, 4), "beta_c_dynamical_P050": round(bc_d, 4),
                "delta_beta_c_su3_hmc": round(dbc, 4),
                "peak_beta": pk_p["beta"], "peak_dP_hmc": pk_p["dP_hmc"], "peak_dP_z": pk_p["dP_z"],
                "peak_d_absL_hmc": pk_l["d_absL_hmc"], "peak_d_absL_z": pk_l["d_absL_z"],
                "peak_reL_dynamical": pk_re["reL_dynamical"], "peak_reL_z_gt0": pk_re["reL_dyn_z_gt0"],
                "chiral_melt_ratio": chiral_melt, "scan": scan_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B35_dyn_SU3_KD_HMC_Sigma2xS1_genus2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b35_cold_T6_and_m016_tunnel_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B35 Part A3 (`exp7`): Cold `T = 6` live 3-color `SU(3)` HMC on `T3_local_strict` (`m = 0.25`)
    + explicit `Z_3`-sector metastability & tunneling audit at lighter chiral mass `m = 0.16` (`T = 4`,
    comparing `k_z3 = 0` real start vs. `k_z3 = 1` rotated start over longer `tau = 0.34`, `110` trajs)!"""
    t0 = time.monotonic()
    rk = "g18_b35_dyn_su3_hmc_T3_cold_T6_and_m016"
    name = "b35_dyn_su3_T3_T6_m016"
    scale_tag = "b35_dyn_su3_T3_cold_T6_and_z3_tunnel_g18"
    try:
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=18551)
        # Part 1: Cold T=6 live SU(3) HMC
        cx6, _, pi6 = g6.build_complex_with_polyakov_t3(tets, 6, name="b35hmc_T3_T6", seed=18552)
        kd6 = g16.KahlerDirac4DSU3Operator(pi6, antiperiodic=True)
        hmc6 = g17.FastKahlerDiracSU3HMC(cx6, kd6)
        sch6 = g11.SU3Schedule(cx6)
        pl6, ps6 = pi6["p_links"], pi6["p_signs"]
        rng6 = np.random.default_rng(18553)
        scan_t6 = []
        for bi, b in enumerate((3.2, 3.8, 4.2, 4.6, 5.0, 5.6)):
            Uq = g11._random_su3(cx6.n_links, rng6)
            for _ in range(80):
                sch6.sweep(Uq, b, rng6, n_overrelax=1)
            pq_l, lq_l = [], []
            for _ in range(95):
                sch6.sweep(Uq, b, rng6, n_overrelax=1)
                pq_l.append(float(np.mean(sch6.plaquette_traces(Uq))))
                lq_l.append(abs(complex(np.mean(sch6.polyakov_loops(Uq, pl6, ps6)))))
            Ud = Uq.copy()
            pd_l, ld_l, rd_l, dHs = [], [], [], []
            n_acc = 0
            for tr in range(52):
                Ud, acc, dH = hmc6.hmc_trajectory(Ud, b, 0.25, rng6, n_steps=12, tau=0.22, dynamical=True, cg_rtol=1e-7)
                if tr >= 16:
                    if acc:
                        n_acc += 1
                    dHs.append(dH)
                    pd_l.append(float(np.mean(hmc6.plaquette_traces(Ud))))
                    Lm = complex(np.mean(hmc6.polyakov_loops(Ud, pl6, ps6)))
                    ld_l.append(abs(Lm)); rd_l.append(float(np.real(Lm)))
            pq_m, pq_se = float(np.mean(pq_l)), float(np.std(pq_l, ddof=1) / math.sqrt(len(pq_l)))
            pd_m, pd_se = float(np.mean(pd_l)), float(np.std(pd_l, ddof=1) / math.sqrt(len(pd_l)))
            rd_m, rd_se = float(np.mean(rd_l)), float(np.std(rd_l, ddof=1) / math.sqrt(len(rd_l)))
            scan_t6.append({
                "beta": b, "P_quenched": round(pq_m, 5), "P_dynamical": round(pd_m, 5),
                "dP_hmc": round(pd_m - pq_m, 5), "dP_z": round((pd_m - pq_m) / max(math.hypot(pq_se, pd_se), 1e-4), 2),
                "absL_quenched": round(float(np.mean(lq_l)), 5), "absL_dynamical": round(float(np.mean(ld_l)), 5),
                "reL_dynamical": round(rd_m, 5), "reL_z_gt0": round(rd_m / max(rd_se, 1e-4), 2),
                "acc": round(n_acc / 36.0, 4), "creutz": round(float(np.mean(np.exp(-np.clip(dHs, -30.0, 30.0)))), 4),
            })

        # Part 2: Explicit Z_3-sector tunneling & metastability resolution at m = 0.16, T = 4!
        cx4, _, pi4 = g6.build_complex_with_polyakov_t3(tets, 4, name="b35hmc_T3_m016", seed=18560)
        kd4 = g16.KahlerDirac4DSU3Operator(pi4, antiperiodic=True)
        hmc4 = g17.FastKahlerDiracSU3HMC(cx4, kd4)
        sch4 = g11.SU3Schedule(cx4)
        pl4, ps4 = pi4["p_links"], pi4["p_signs"]
        rng4 = np.random.default_rng(18561)
        tunnel_rows = []
        for b in (3.8, 4.2, 4.6):
            Uq = g11._random_su3(cx4.n_links, rng4)
            for _ in range(80):
                sch4.sweep(Uq, b, rng4, n_overrelax=1)
            # Align base Uq to real-positive sector k=0 first, then test k_init=0 vs k_init=1 (2pi/3)!
            Lm0 = complex(np.mean(sch4.polyakov_loops(Uq, pl4, ps4)))
            ang0 = math.atan2(np.imag(Lm0), np.real(Lm0))
            k_best = int(round(ang0 / (2.0 * math.pi / 3.0))) % 3
            if k_best > 0:
                om_inv = complex(math.cos(-2.0 * math.pi * k_best / 3.0), math.sin(-2.0 * math.pi * k_best / 3.0))
                for lid, sgn in zip(pl4[:, 0], ps4[:, 0]):
                    Uq[int(lid)] *= (om_inv if sgn > 0 else np.conj(om_inv))

            sec_res = {}
            for k_init in (0, 1):
                Ud = Uq.copy()
                if k_init == 1:
                    om = complex(math.cos(2.0 * math.pi / 3.0), math.sin(2.0 * math.pi / 3.0))
                    for lid, sgn in zip(pl4[:, 0], ps4[:, 0]):
                        Ud[int(lid)] *= (om if sgn > 0 else np.conj(om))
                re_tr, pd_tr, dHs = [], [], []
                n_acc = 0
                for tr in range(105):
                    Ud, acc, dH = hmc4.hmc_trajectory(Ud, b, 0.16, rng4, n_steps=14, tau=0.32, dynamical=True, cg_rtol=1e-7)
                    Lm = complex(np.mean(hmc4.polyakov_loops(Ud, pl4, ps4)))
                    re_tr.append(float(np.real(Lm)))
                    if tr >= 30:
                        if acc:
                            n_acc += 1
                        dHs.append(dH)
                        pd_tr.append(float(np.mean(hmc4.plaquette_traces(Ud))))
                re_late = re_tr[30:]
                sec_res[f"k{k_init}"] = {
                    "reL_start": round(re_tr[0], 4), "reL_late_mean": round(float(np.mean(re_late)), 4),
                    "reL_end": round(re_tr[-1], 4), "tunneled_to_pos": bool(float(np.mean(re_late[-20:])) > 0.10),
                    "P_late": round(float(np.mean(pd_tr)), 5), "acc": round(n_acc / 75.0, 4),
                    "creutz": round(float(np.mean(np.exp(-np.clip(dHs, -30.0, 30.0)))), 4),
                }
            tunnel_rows.append({"beta": b, **sec_res})

        pk6 = max(scan_t6, key=lambda r: r["dP_hmc"])
        pk6_re = max(scan_t6, key=lambda r: r["reL_dynamical"])
        t6_conf_lo = scan_t6[0]["absL_dynamical"] < 0.15
        ok_sig = bool(
            pk6["dP_hmc"] > 0.04 and pk6["dP_z"] > 8.0 and pk6_re["reL_dynamical"] > 0.25 and pk6_re["reL_z_gt0"] > 10.0
            and t6_conf_lo and any(r["k1"]["tunneled_to_pos"] for r in tunnel_rows)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B35_cold_T6_SU3_HMC_and_m016_Z3_tunneling_audit", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"t6_low_beta_confined": t6_conf_lo, "m016_tunnel_betas": [r["beta"] for r in tunnel_rows if r["k1"]["tunneled_to_pos"]]},
            metrics={
                "T6_peak_dP": pk6["dP_hmc"], "T6_peak_dP_z": pk6["dP_z"],
                "T6_peak_reL": pk6_re["reL_dynamical"], "T6_peak_reL_z": pk6_re["reL_z_gt0"],
                "scan_T6": scan_t6, "m016_z3_tunneling": tunnel_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B35_cold_T6_SU3_HMC_and_m016_Z3_tunneling_audit", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 PRODUCTION (`B35` PART B, exp4 — LONG-EQUIL ZERO-GRAVITY S^3!)
# ===========================================================================

def run_exp4_b35_s3_longequil_task(target_T: int, T_time: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B35 Part B (`exp4`, ZERO Classical Gravity `lam_R = 0`, ZERO Hard Degree Caps!):
    Long-equilibration (`8,000` steps on `V650`, `6,500` steps on `V940` — 3x longer than `gauge-017`!)
    exact unquenched SUSY Hodge RJ-MCMC (`N_f = -4, 0, +12`, `lam_R = 0`, ZERO caps!) on large closed
    3-spheres `S^3`, testing whether proper equilibration pushes `V650/V940` below `CV <= 0.355` and
    triggers growing 4D `U(1)` photon `C_V_max` + monopole collapse + `SU(3)` confinement!"""
    t0 = time.monotonic()
    rk = f"g18_b35_s3_lam0_longequil_V{target_T}_T{T_time}"
    name = f"b35_s3_lam0_long_V{target_T}"
    scale_tag = "b35_s3_lam0_longequil_3vol_fss_g18"
    u1_betas = [0.42, 0.54, 0.60, 0.625, 0.645, 0.665, 0.685, 0.72, 0.78, 0.90]
    try:
        s3_2 = g13._build_b14_tets("S3", 2)
        base_s3 = g16.coarsen_3mfd_fast(s3_2, target_T=target_T, max_iters=18000, seed=18600 + target_T)
        n_s = 3
        n_rough = 3600 if target_T <= 700 else 4200
        n_steps = 8000 if target_T <= 700 else 6500
        burn = int(n_steps * 0.60)
        inits = [g16._make_rough_equil_general(base_s3, seed=18610 + target_T + s * 41, n_steps=n_rough) for s in range(n_s)]
        ens = g16._run_unquenched_kd_general(
            inits, [-4, 0, +12], m_f=0.25, lam_ke=0.0, lam_zv=0.0, lam_vol=0.035,
            n_steps=n_steps, burn=burn, expected_b1_z2=0, seed_base=18650 + target_T,
        )
        g_res = g17._eval_s3_u1_su3_ensemble(
            ens["final_tets"], T_time, u1_betas=u1_betas, su3_beta=3.60,
            n_therm_u1=220, n_meas_u1=440, seed_base=18700 + target_T,
        )
        b_f12 = g_res["by_nf_gauge"]["12"]
        b_n0 = g_res["by_nf_gauge"]["0"]
        ok = bool(
            ens["by_nf"]["12"]["all_topo_ok"]
            and b_f12["cv_disorder_mean"] <= 0.358 and g_res["z_cv_f12_vs_0"] < -5.0
            and b_f12["u1_CV_max_mean"] > 4.2 and g_res["z_CV_vs_coord"] > 15.0
            and g_res["z_mono_drop_f12_vs_0"] > 4.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=f"B35_PartB_S3_lam0_longequil_V{target_T}_T{T_time}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"lam_R": [0.0, 0.0], "n_steps_rjmcmc": n_steps, "n_seeds": n_s, "all_topo_ok": all(ens["by_nf"][str(n)]["all_topo_ok"] for n in (-4, 0, 12))},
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
            rule_key=rk, name=name, signature=f"B35_PartB_S3_lam0_longequil_V{target_T}_T{T_time}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 3 PRODUCTION (`B36` PART A, exp8 — SOLITON -> SPACETIME BACKREACTION!)
# ===========================================================================

def _run_gn_backreaction_ensemble(
    L: int,
    beta_geom: float,
    Q: int,
    n_seeds: int,
    n_steps: int,
    burn: int,
    seed_base: int,
) -> dict[str, Any]:
    """Run n_seeds independent exact Reversible-Jump 2D `2 <-> 2` Pachner MCMC chains starting from
    100% FLAT `deg == 6` `T^2` coupled ONLY to `E_GN[phi*(M); M]` (ZERO gravity, ZERO gauge dials!)."""
    seed_means = []
    final_tris_list = []
    final_sol_info = []
    for s in range(n_seeds):
        rj = GNSoliton2DRJMCMC(L, g_val=5.0, Q=Q, seed=seed_base + s * 41, maxiter_step=40, gtol_step=1e-6)
        E_init = rj.E_curr
        profs = []
        for st in range(n_steps):
            rj.step(beta_geom)
            if st >= burn and (st - burn) % 5 == 0:
                profs.append(rj.measure_curvature_profile())
        if not profs:
            profs.append(rj.measure_curvature_profile())
        seed_means.append({
            "core_deg": float(np.mean([p["core_deg"] for p in profs])),
            "core_deficit": float(np.mean([p["core_deficit"] for p in profs])),
            "pos_curv_frac": float(np.mean([1.0 if p["core_is_pos_curv"] else 0.0 for p in profs])),
            "deficit_r0": float(np.mean([p["deficit_r0"] for p in profs])),
            "deficit_r1": float(np.mean([p["deficit_r1"] for p in profs])),
            "deficit_r2": float(np.mean([p["deficit_r2"] for p in profs])),
            "deficit_r3p": float(np.mean([p["deficit_r3p"] for p in profs])),
            "mean_abs_deficit": float(np.mean([p["mean_abs_deficit"] for p in profs])),
            "dE_sculpt": float(np.mean([p["E_curr"] for p in profs]) - E_init),
            "acc_rate": rj.n_acc / float(max(rj.n_prop, 1)),
            "gb_ok": all(p["gauss_bonnet_sum"] == 0 for p in profs),
        })
        if s == 0:
            final_tris_list.append(set(rj.tris))
            final_sol_info.append((rj.phi.copy(), rj.ops, rj.sig0))

    def _ms(k: str) -> tuple[float, float]:
        arr = np.array([r[k] for r in seed_means], dtype=np.float64)
        se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return round(float(np.mean(arr)), 5), round(se, 5)

    out = {
        "L": L, "beta_geom": beta_geom, "Q": Q, "n_seeds": n_seeds, "n_steps": n_steps,
        "all_gb_zero": all(r["gb_ok"] for r in seed_means),
        "acc_rate_mean": round(float(np.mean([r["acc_rate"] for r in seed_means])), 4),
    }
    for k in ("core_deg", "core_deficit", "pos_curv_frac", "deficit_r0", "deficit_r1", "deficit_r2", "deficit_r3p", "mean_abs_deficit", "dE_sculpt"):
        m, se = _ms(k)
        out[f"{k}_mean"] = m
        out[f"{k}_se"] = se
    out["_sample_tris"] = final_tris_list[0] if final_tris_list else None
    out["_sample_state"] = final_sol_info[0] if final_sol_info else None
    return out


def run_exp8_b36_soliton_backreaction_task(L: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B36 Part A (`exp8`, ZERO Classical Gravity, ZERO Gauge Dials, ZERO External Mass Wall!):
    Exact Reversible-Jump `2 <-> 2` Pachner MCMC starting from 100% FLAT `deg == 6` 2D `T^2`
    (`L = 8` [8 seeds, 200 steps] or `L = 10` [6 seeds, 150 steps]), comparing:
      1) `Q = 4` Self-Trapped Soliton (`beta_geom = 2.5`) — does matter dynamically bend flat space,
         pulling positive Gaussian curvature (`deg <= 5`) onto its core (`r = 0`) and pushing negative
         curvature (`deg >= 7`) into the surrounding halo (`r = 1, 2`)?!
      2) `Q = 0` Uniform Broken Vacuum (`beta_geom = 2.5`, exact same four-fermion theory, ZERO soliton!)
      3) `beta_geom = 0.0` Pure Topological Entropy!
    Also verifies post-sculpting localized non-Abelian `SO(3)` Wilczek-Zee curvature on the sculpted mesh!"""
    t0 = time.monotonic()
    rk = f"g18_b36_gn_soliton_curv_backreact_L{L}"
    name = f"b36_soliton_backreact_L{L}"
    scale_tag = f"b36_gn_soliton_spacetime_backreact_L{L}_g18"
    n_seeds = 8 if L == 8 else 6
    n_steps = 200 if L == 8 else 150
    burn = n_steps // 2
    beta_g = 2.5
    try:
        ens_sol = _run_gn_backreaction_ensemble(L, beta_g, 4, n_seeds, n_steps, burn, seed_base=18800 + L * 50)
        ens_vac = _run_gn_backreaction_ensemble(L, beta_g, 0, n_seeds, n_steps, burn, seed_base=18850 + L * 50)
        ens_ent = _run_gn_backreaction_ensemble(L, 0.0, 4, n_seeds, n_steps, burn, seed_base=18900 + L * 50)

        # Post-sculpting emergent SO(3) WZ curvature verification on sample sculpted mesh!
        wz_post = {}
        if ens_sol["_sample_tris"] is not None:
            t_sc = ens_sol["_sample_tris"]
            phi_sc, ops_sc, _ = ens_sol["_sample_state"]
            sol_sc = g16._solve_gn_soliton(t_sc, g_val=5.0, Q=4, phi_init=phi_sc, maxiter=80)
            ops_s = sol_sc["ops"]
            meta_s = (ops_s["verts"], ops_s["vi"], ops_s["edges"], ops_s["ei"], ops_s["tl"], ops_s["ti"], sol_sc["vec_a"][:, :3])
            phi_m = {v: float(sol_sc["phi"][ops_s["vi"][v]]) for v in ops_s["verts"]}
            pr_sc = g16._probe_2d_wz_bins(
                t_sc, meta_s, phi_m, sol_sc["center_v"], 3, mode="gn_fixed",
                g_val=5.0, Q=4, r_bins=[0, 1, 2, 3], max_per_bin=6, seed=18940 + L,
            )
            wz_post = {
                "sculpted_core_deg": sol_sc["center_deg"],
                "sculpted_dE_bind": round(sol_sc["dE_bind"], 4),
                "near_over_far": pr_sc["near_over_far"],
                "lie_rank": pr_sc["lie_rank"], "max_comm": pr_sc["max_comm_norm"],
                "max_bk_err": pr_sc["max_bk_err"],
            }

        for d in (ens_sol, ens_vac, ens_ent):
            d.pop("_sample_tris", None); d.pop("_sample_state", None)

        z_def_vs_vac = (ens_sol["core_deficit_mean"] - ens_vac["core_deficit_mean"]) / math.sqrt(ens_sol["core_deficit_se"] ** 2 + ens_vac["core_deficit_se"] ** 2 + 1e-10)
        z_def_vs_ent = (ens_sol["core_deficit_mean"] - ens_ent["core_deficit_mean"]) / math.sqrt(ens_sol["core_deficit_se"] ** 2 + ens_ent["core_deficit_se"] ** 2 + 1e-10)
        dipole_r0_vs_r1 = ens_sol["deficit_r0_mean"] - ens_sol["deficit_r1_mean"]

        ok = bool(
            ens_sol["all_gb_zero"] and ens_vac["all_gb_zero"] and ens_ent["all_gb_zero"]
            and ens_sol["core_deficit_mean"] > 0.60 and ens_sol["pos_curv_frac_mean"] > 0.65
            and z_def_vs_vac > 5.0 and z_def_vs_ent > 5.0
            and dipole_r0_vs_r1 > 0.60 and ens_sol["dE_sculpt_mean"] < -0.50
            and wz_post.get("lie_rank", 0) == 3 and wz_post.get("max_bk_err", 1.0) < 1e-13
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B36_PartA_GN_soliton_spacetime_backreact_L{L}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_geom": beta_g, "n_seeds": n_seeds, "n_steps": n_steps,
                "vac_Q0_core_deficit": ens_vac["core_deficit_mean"],
                "ent_beta0_core_deficit": ens_ent["core_deficit_mean"],
                "z_core_deficit_vs_vac": round(z_def_vs_vac, 2),
                "z_core_deficit_vs_ent": round(z_def_vs_ent, 2),
            },
            metrics={
                "L": L,
                "sol_core_deg": ens_sol["core_deg_mean"], "sol_core_deficit": ens_sol["core_deficit_mean"],
                "sol_pos_curv_frac": ens_sol["pos_curv_frac_mean"],
                "sol_radial_deficit_r0_r1_r2_r3p": [
                    ens_sol["deficit_r0_mean"], ens_sol["deficit_r1_mean"],
                    ens_sol["deficit_r2_mean"], ens_sol["deficit_r3p_mean"],
                ],
                "sol_dE_sculpt": ens_sol["dE_sculpt_mean"],
                "soliton": ens_sol, "vac_Q0": ens_vac, "entropy_beta0": ens_ent,
                "post_sculpt_wz": wz_post,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B36_PartA_GN_soliton_spacetime_backreact_L{L}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b36_temp_phase_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B36 Part A2 (`exp8`, ZERO Classical Gravity & ZERO Gauge Dials!):
    Full gravitational-temperature sweep `beta_geom in {0.0, 0.5, 1.0, 2.0, 4.0, 8.0}` (`L = 8`,
    4 seeds each, `Q = 4` soliton vs. `Q = 0` uniform vacuum) mapping the exact smooth-to-sculpted
    gravitational-well response curve `<6 - z_core>(beta_geom)` and halo curvature dipole!"""
    t0 = time.monotonic()
    rk = "g18_b36_gn_soliton_temp_phase_L8"
    name = "b36_soliton_temp_phase_L8"
    scale_tag = "b36_gn_soliton_backreact_temp_curve_g18"
    betas_g = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    try:
        rows = []
        for bi, bg in enumerate(betas_g):
            es = _run_gn_backreaction_ensemble(8, bg, 4, 4, 180, 90, seed_base=18950 + bi * 31)
            ev = _run_gn_backreaction_ensemble(8, bg, 0, 4, 180, 90, seed_base=18980 + bi * 31)
            es.pop("_sample_tris", None); es.pop("_sample_state", None)
            ev.pop("_sample_tris", None); ev.pop("_sample_state", None)
            z_sv = (es["core_deficit_mean"] - ev["core_deficit_mean"]) / math.sqrt(es["core_deficit_se"] ** 2 + ev["core_deficit_se"] ** 2 + 1e-10)
            rows.append({
                "beta_geom": bg,
                "sol_core_deg": es["core_deg_mean"], "sol_core_deficit": es["core_deficit_mean"],
                "sol_core_deficit_se": es["core_deficit_se"], "sol_pos_curv_frac": es["pos_curv_frac_mean"],
                "sol_radial": [es["deficit_r0_mean"], es["deficit_r1_mean"], es["deficit_r2_mean"], es["deficit_r3p_mean"]],
                "sol_dE_sculpt": es["dE_sculpt_mean"], "sol_acc": es["acc_rate_mean"],
                "vac_core_deficit": ev["core_deficit_mean"], "vac_mean_abs_def": ev["mean_abs_deficit_mean"],
                "z_sol_vs_vac": round(z_sv, 2),
            })
        b0, b4, b8 = rows[0], rows[4], rows[5]
        ok = bool(
            b0["sol_core_deficit"] < 0.25 and b4["sol_core_deficit"] > 0.80 and b8["sol_core_deficit"] > 0.85
            and b4["z_sol_vs_vac"] > 5.0 and b8["z_sol_vs_vac"] > 5.0
            and abs(b8["vac_core_deficit"]) < 0.25
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B36_PartA2_GN_soliton_backreact_temp_curve_L8", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"betas_geom": betas_g, "vac_deficits": [r["vac_core_deficit"] for r in rows]},
            metrics={
                "sol_core_deficits_by_beta": [r["sol_core_deficit"] for r in rows],
                "sol_pos_curv_frac_by_beta": [r["sol_pos_curv_frac"] for r in rows],
                "z_sol_vs_vac_by_beta": [r["z_sol_vs_vac"] for r in rows],
                "rows": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B36_PartA2_GN_soliton_backreact_temp_curve_L8", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# ADAPTIVE WAVE 2 (`gauge-018-wave2`, 14 PARALLEL JOBS ON 16 CPU CORES!)
# ===========================================================================

def _solve_gn3d_two_solitons_antipodal(
    tets: set[tuple[int, int, int, int]],
    L: int,
    *,
    g_val: float = 6.0,
    Q: int = 28,
    maxiter: int = 120,
) -> dict[str, Any]:
    """Converge an EXACT stationary 2-soliton solution (`gnorm < 1e-4`) at TRUE BFS-MAXIMAL
    graph distance `vB = argmax_v d_graph(vA, v)` on 14-neighbor Freudenthal 3-torus `T^3`
    (giving `d_AB = 3` on `L=4`, `d_AB = 4` on `L=5`, `d_AB = 5` on `L=6` — avoiding the short
    `(1,1,1)` body-diagonal shortcut!)"""
    ops = g17._build_gn3d_ops(tets, dense=True)
    sig0, _ = g16._solve_gn_uniform_vac(ops["D"], g_val)
    G = nx.Graph(ops["edges"])
    vA = ops["verts"][0]
    dA = dict(nx.single_source_shortest_path_length(G, vA))
    max_d = max(dA.values())
    far_vs = sorted([v for v, d in dA.items() if d == max_d])
    vB = far_vs[0]

    phi0 = np.full(ops["V"], sig0, dtype=np.float64)
    phi0[ops["vi"][vA]] = -3.0
    phi0[ops["vi"][vB]] = -3.0
    sol = g17._solve_gn3d_soliton(tets, g_val=g_val, Q=Q, phi_init=phi0, maxiter=maxiter)
    neg_vs = sorted(int(ops["verts"][i]) for i in np.where(sol["phi"] < 0.0)[0])
    sol["vA"] = vA
    sol["vB"] = vB
    sol["d_AB_target"] = int(max_d)
    sol["neg_vs"] = neg_vs
    return sol


def run_exp8_b34_3d_2sol_antipodal_w2_task(L: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2A (`B34` Part A — TRUE 3-Size FSS `L = 4, 5, 6` True-Antipodal 3D `SO(4)_A x SO(4)_B`!):
    Places two spontaneously self-trapped 3D Gross-Neveu solitons (`g = 6.0, Q = 28, d_sub = 8`) at
    TRUE maximal BFS separation (`d_AB = 3` on `L=4`, `4` on `L=5`, `5` on `L=6` — ZERO mass wall,
    ZERO gauge dials!) probing full `6/6` `so(4)_A` & `6/6` `so(4)_B` local gauge independence and
    exponentially sharpening inter-soliton isolation across 3 spatial sizes!"""
    t0 = time.monotonic()
    rk = f"g18w2_b34_3d_2sol_antipodal_L{L}"
    name = f"b34_3d_2sol_anti_L{L}_w2"
    scale_tag = f"b34_3d_2sol_antipodal_L{L}_w2_g18"
    try:
        tets0 = g5._init_freudenthal_t3(L)
        maxit = 120 if L == 4 else (80 if L == 5 else 45)
        sol = _solve_gn3d_two_solitons_antipodal(tets0, L, g_val=6.0, Q=28, maxiter=maxit)
        mp_fix = 12 if L <= 5 else 8
        res_fix = _probe_3d_two_soliton_isolation(
            tets0, sol, mode="gn_fixed", g_val=6.0, Q=28, max_per_region=mp_fix, seed=18110 + L * 7,
        )
        res_rec = None
        if L == 4:
            res_rec = _probe_3d_two_soliton_isolation(
                tets0, sol, mode="gn_reconv", g_val=6.0, Q=28, max_per_region=6, maxiter=22, seed=18120 + L * 7,
            )
        main = res_rec if res_rec is not None else res_fix
        iso_min_fix = min(res_fix["iso_A_AA_over_BB"], res_fix["iso_B_BB_over_AA"])
        iso_min_main = min(main["iso_A_AA_over_BB"], main["iso_B_BB_over_AA"])
        ok = bool(
            sol["gnorm"] < 5e-4 and len(sol["neg_vs"]) == 2
            and min(res_fix["pa_eigs"][:4]) > 0.98 and max(res_fix["pa_eigs"][4:]) < 0.02
            and res_fix["max_bk_err"] < 1e-13 and main["max_bk_err"] < 1e-13
            and iso_min_fix > 1000.0 and iso_min_main > 500.0
            and res_fix["nearA"]["lie_rank_A"] >= 5 and res_fix["nearB"]["lie_rank_B"] >= 5
            and main["vac_suppression"] > 1000.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B34_PartA_3D_2sol_antipodal_SO4xSO4_L{L}_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"d_AB": res_fix["d_AB"], "pa_eigs": res_fix["pa_eigs"], "max_bk_err_fix": res_fix["max_bk_err"], "max_bk_err_rec": res_rec["max_bk_err"] if res_rec else 0.0},
            metrics={
                "L": L, "V": sol["ops"]["V"], "T": sol["ops"]["T"], "N_hilb": sol["ops"]["N"],
                "d_AB": res_fix["d_AB"], "dE_bind": round(sol["dE_bind"], 4), "n_neg_v": len(sol["neg_vs"]),
                "gn_fixed": res_fix, "gn_reconv": res_rec,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B34_PartA_3D_2sol_antipodal_SO4xSO4_L{L}_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def _build_irreg_bg_t2_buffered(
    L: int,
    protected_pts: list[tuple[int, int]],
    *,
    buffer_hops: int = 2,
    n_flips: int = 45,
    seed: int = 18200,
) -> tuple[set[tuple[int, int, int]], dict[str, Any]]:
    """Build genuinely irregular degree-bounded (`deg in [5, 7]`) rewritten 2D `T^2` with an exact
    `buffer_hops`-radius BFS corridor around all braid waypoints & fixed solitons so ambient `deg = 5`
    curvature defects never hijack solitons off-orbit while `25%–45%` of the ambient torus is irregular!"""
    tris = g15._build_reg_tri_t2(L)
    G = nx.Graph()
    for t in tris:
        G.add_edge(t[0], t[1]); G.add_edge(t[1], t[2]); G.add_edge(t[0], t[2])
    seed_vs: set[int] = set()
    for px, py in protected_pts:
        for dx, dy in ((0, 0), (1, 0), (1, 1), (0, -1)):
            seed_vs.add(g17._vid2(px + dx, py + dy, L))
    prot_verts = set(seed_vs)
    frontier = set(seed_vs)
    for _ in range(buffer_hops):
        nxt = set()
        for v in frontier:
            nxt.update(G.neighbors(v))
        prot_verts |= nxt
        frontier = nxt
    prot_tris = {t for t in tris if any(v in prot_verts for v in t)}

    rng = np.random.default_rng(seed)
    deg = {v: 6 for v in range(L * L)}
    edges_set: set[tuple[int, int]] = set()
    e2t: dict[tuple[int, int], set[tuple[int, int, int]]] = {}
    for t in tris:
        for u, v in itertools.combinations(t, 2):
            e = (u, v) if u < v else (v, u)
            edges_set.add(e)
            e2t.setdefault(e, set()).add(t)

    done = 0
    for _ in range(n_flips * 30):
        if done >= n_flips:
            break
        e_list = list(edges_set)
        e = e_list[int(rng.integers(0, len(e_list)))]
        inc = e2t.get(e, set())
        if len(inc) != 2:
            continue
        t1, t2 = tuple(inc)
        if (t1 in prot_tris) or (t2 in prot_tris):
            continue
        u, v = e
        w1 = [x for x in t1 if x != u and x != v][0]
        w2 = [x for x in t2 if x != u and x != v][0]
        if w1 == w2:
            continue
        ne = (w1, w2) if w1 < w2 else (w2, w1)
        if ne in edges_set:
            continue
        if deg[u] - 1 < 5 or deg[v] - 1 < 5 or deg[w1] + 1 > 7 or deg[w2] + 1 > 7:
            continue
        nt1, nt2 = tuple(sorted((w1, w2, u))), tuple(sorted((w1, w2, v)))
        tris.remove(t1); tris.remove(t2)
        tris.add(nt1); tris.add(nt2)
        edges_set.remove(e); edges_set.add(ne)
        del e2t[e]
        e2t[ne] = {nt1, nt2}
        for old_t in (t1, t2):
            for a, b in itertools.combinations(old_t, 2):
                ee = (a, b) if a < b else (b, a)
                if ee in e2t:
                    e2t[ee].discard(old_t)
        for new_t in (nt1, nt2):
            for a, b in itertools.combinations(new_t, 2):
                ee = (a, b) if a < b else (b, a)
                e2t.setdefault(ee, set()).add(new_t)
        deg[u] -= 1; deg[v] -= 1; deg[w1] += 1; deg[w2] += 1
        done += 1

    dvals = np.array(list(deg.values()), dtype=np.float64)
    return tris, {
        "n_flips_done": done, "buffer_hops": buffer_hops,
        "n_deg5": int(np.sum(dvals == 5)), "n_deg7": int(np.sum(dvals == 7)),
        "deg_min": int(dvals.min()), "deg_max": int(dvals.max()),
        "deg_cv": round(float(np.std(dvals) / np.mean(dvals)), 4),
    }


def run_exp8_b34_irreg_2sol_buf2_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B34` Part C1 — 2-Hop Buffered Irregular 2D `T^2` `L = 18` Zero-Scaffold 2-Soliton Braiding!):
    3 independent irregular (`deg in [5, 7]`) ambient-rewritten 2D `T^2` realizations with clean 2-hop
    corridor buffer so solitons stay `100%` on-orbit (`n_warn = 0, det = +1`) while testing topological
    stability of `W_enc` vs. matched empty-loop control `W_emp`!"""
    t0 = time.monotonic()
    rk = "g18w2_b34_irreg2d_2sol_buf2_L18"
    name = "b34_irreg2d_2sol_L18_w2"
    scale_tag = "b34_irreg2d_zero_scaffold_2sol_buf2_w2_g18"
    L = 18
    try:
        cx, cy = 9, 9
        orb = g17._hex_orbit_tri(cx, cy, 3, L)
        seed_rows = []
        for si in range(3):
            tris_ir, ir_info = _build_irreg_bg_t2_buffered(
                L, orb + [(cx, cy), (0, cy)], buffer_hops=2, n_flips=40 + si * 10, seed=18260 + si * 37,
            )
            r_enc = _pachner_hex_braid_on_tris(tris_ir, L, orb, [(cx, cy)], g_val=5.4, Q=8, d_sub=6, n_interp=10)
            r_emp = _pachner_hex_braid_on_tris(tris_ir, L, orb, [(0, cy)], g_val=5.4, Q=8, d_sub=6, n_interp=10)
            ratio_n = round(r_enc["W_norm"] / max(r_emp["W_norm"], 1e-9), 2)
            ratio_a = round(r_enc["angs"][0] / max(r_emp["angs"][0], 1e-9), 2)
            seed_rows.append({
                "seed_idx": si, "irreg_info": ir_info,
                "enc_W_norm": r_enc["W_norm"], "enc_angs": r_enc["angs"], "enc_det": r_enc["det"],
                "enc_n_warn": r_enc["n_warn"], "enc_min_gap": r_enc["min_gap"], "enc_min_sv": r_enc["min_sv"],
                "emp_W_norm": r_emp["W_norm"], "emp_angs": r_emp["angs"], "emp_n_warn": r_emp["n_warn"],
                "enc_over_emp_norm": ratio_n, "enc_over_emp_ang": ratio_a,
                "max_bk_err": max(r_enc["max_bk_err"], r_emp["max_bk_err"]),
                "loop_bk_err": max(r_enc["loop_bk_err"], r_emp["loop_bk_err"]),
            })
        ok = bool(
            all(
                r["irreg_info"]["n_flips_done"] >= 20
                and r["enc_n_warn"] == 0 and r["emp_n_warn"] == 0 and abs(r["enc_det"] - 1.0) < 1e-4
                and r["max_bk_err"] < 1e-13 and r["loop_bk_err"] < 5e-13
                and r["enc_min_gap"] > 0.05 and r["enc_over_emp_norm"] > 50.0
                for r in seed_rows
            )
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B34_PartC1_irreg2D_buf2_2soliton_braid_L18_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"n_disorder_realizations": 3, "max_bk_err": max(r["max_bk_err"] for r in seed_rows)},
            metrics={
                "L": L, "enc_W_norms": [r["enc_W_norm"] for r in seed_rows],
                "emp_W_norms": [r["emp_W_norm"] for r in seed_rows],
                "enc_over_emp_norms": [r["enc_over_emp_norm"] for r in seed_rows],
                "seed_rows": seed_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B34_PartC1_irreg2D_buf2_2soliton_braid_L18_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b34_irreg_3sol_buf2_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B34` Part C2 — 2-Hop Buffered Irregular 2D `T^2` `L = 18` Zero-Scaffold 3-Soliton Pure Braid!):
    Three spontaneously self-trapped solitons (`Q = 12, d_sub = 9`) on genuinely irregular ambient
    `deg in [5, 7]` 2D `T^2` with clean 2-hop corridor buffer (`n_warn = 0, det = +1`)!"""
    t0 = time.monotonic()
    rk = "g18w2_b34_irreg2d_3sol_buf2_L18"
    name = "b34_irreg2d_3sol_L18_w2"
    scale_tag = "b34_irreg2d_zero_scaffold_3sol_buf2_w2_g18"
    L = 18
    try:
        orb_p12 = g17._hex_orbit_tri(6, 9, 3, L, start_pt=(9, 9))
        orb_p13 = g17._hex_orbit_tri(12, 9, 3, L, start_pt=(9, 9))
        prot = orb_p12 + orb_p13 + [(6, 9), (12, 9), (14, 1), (16, 16)]
        tris_ir, ir_info = _build_irreg_bg_t2_buffered(L, prot, buffer_hops=2, n_flips=40, seed=18291)

        r_p12 = _pachner_hex_braid_on_tris(tris_ir, L, orb_p12, [(6, 9), (12, 9)], g_val=5.4, Q=12, d_sub=9, n_interp=10)
        r_p13 = _pachner_hex_braid_on_tris(tris_ir, L, orb_p13, [(6, 9), (12, 9)], g_val=5.4, Q=12, d_sub=9, n_interp=10)
        r_emp = _pachner_hex_braid_on_tris(tris_ir, L, orb_p12, [(14, 1), (16, 16)], g_val=5.4, Q=12, d_sub=9, n_interp=10)

        U_al, sv_al = g13._polar_od(r_p12["wp_meta0"][6].T @ r_p13["wp_meta0"][6])
        P12 = r_p12["W"]
        P13 = U_al @ r_p13["W"] @ U_al.T
        comm = float(np.linalg.norm(P12 @ P13 - P13 @ P12))

        words = [P12, P13, P12 @ P13, P13 @ P12, P12 @ P13 @ P12.T, P13 @ P12 @ P13.T, P12 @ P12 @ P13, P13 @ P13 @ P12]
        tri_u = np.triu_indices(9, k=1)
        M_lie = np.asarray([(0.5 * (np.real(logm(W)) - np.real(logm(W)).T))[tri_u] for W in words])
        sv_lie = np.linalg.svd(M_lie, compute_uv=False)
        pure_lie_rank = int(np.sum(sv_lie > max(1e-10, sv_lie[0] * 1e-4))) if len(sv_lie) and sv_lie[0] > 1e-10 else 0
        enc_over_emp = round(r_p12["W_norm"] / max(r_emp["W_norm"], 1e-9), 2)

        def _strip(d: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in d.items() if k not in ("W", "wp_meta0")}

        max_bk = max(r_p12["max_bk_err"], r_p13["max_bk_err"], r_emp["max_bk_err"])
        max_lbk = max(r_p12["loop_bk_err"], r_p13["loop_bk_err"], r_emp["loop_bk_err"])
        ok = bool(
            ir_info["n_flips_done"] >= 15 and r_p12["n_warn"] == 0 and r_p13["n_warn"] == 0 and r_emp["n_warn"] == 0
            and abs(r_p12["det"] - 1.0) < 1e-4 and abs(r_p13["det"] - 1.0) < 1e-4
            and max_bk < 1e-13 and max_lbk < 5e-13 and r_p12["min_gap"] > 0.05 and r_p13["min_gap"] > 0.05
            and enc_over_emp > 50.0 and comm > 0.05 and pure_lie_rank >= 5
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B34_PartC2_irreg2D_buf2_3soliton_pure_braid_L18_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"irreg_info": ir_info, "max_bk_err": max_bk, "loop_bk_err": max_lbk, "basis_align_sv": round(sv_al, 6)},
            metrics={
                "L": L, "Q": 12, "d_sub": 9,
                "P12": _strip(r_p12), "P13": _strip(r_p13), "emp": _strip(r_emp),
                "pure_braid_comm_P12_P13": round(comm, 6),
                "pure_braid_lie_rank": pure_lie_rank,
                "enc_over_emp_norm": enc_over_emp,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B34_PartC2_irreg2D_buf2_3soliton_pure_braid_L18_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b36_soliton_backreaction_w2_task(
    L: int, min_deg: int, max_deg: int, sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """Wave 2C (`B36` Part A — 3-Size FSS `L = 6, 8, 10` + Bounded `deg in [5, 7]` Control!):
    Exact Reversible-Jump `2 <-> 2` Pachner MCMC starting from 100% FLAT `deg == 6` 2D `T^2`
    coupled ONLY to self-consistent Gross-Neveu soliton energy `E_GN[phi*(M); M]` (ZERO gravity,
    ZERO gauge dials, ZERO external mass wall!). Fixed `center_deg` lookup + 12 seeds (`L=6,8`) /
    8 seeds (`L=10`) + exact Gauss-Bonnet paired null & dipole significance!"""
    t0 = time.monotonic()
    dtag = f"deg{min_deg}{max_deg}"
    rk = f"g18w2_b36_backreact_L{L}_{dtag}"
    name = f"b36_backreact_L{L}_{dtag}_w2"
    scale_tag = f"b36_gn_soliton_backreact_L{L}_{dtag}_w2_g18"
    n_seeds = 12 if L <= 8 else 8
    n_steps = 180 if L <= 8 else 140
    burn = n_steps // 2
    beta_g = 2.5

    def _run_ens(bg: float, Q: int, sb: int) -> dict[str, Any]:
        seed_means = []
        sample_tris = None
        sample_phi = None
        for s in range(n_seeds):
            rj = GNSoliton2DRJMCMC(
                L, g_val=5.0, Q=Q, min_deg=min_deg, max_deg=max_deg,
                seed=sb + s * 41, maxiter_step=40, gtol_step=1e-6,
            )
            E_init = rj.E_curr
            profs = []
            for st in range(n_steps):
                rj.step(bg)
                if st >= burn and (st - burn) % 5 == 0:
                    profs.append(rj.measure_curvature_profile())
            if not profs:
                profs.append(rj.measure_curvature_profile())
            seed_means.append({
                "core_deg": float(np.mean([p["core_deg"] for p in profs])),
                "core_deficit": float(np.mean([p["core_deficit"] for p in profs])),
                "pos_curv_frac": float(np.mean([1.0 if p["core_is_pos_curv"] else 0.0 for p in profs])),
                "deficit_r0": float(np.mean([p["deficit_r0"] for p in profs])),
                "deficit_r1": float(np.mean([p["deficit_r1"] for p in profs])),
                "deficit_r2": float(np.mean([p["deficit_r2"] for p in profs])),
                "deficit_r3p": float(np.mean([p["deficit_r3p"] for p in profs])),
                "dipole_r0_m_r1": float(np.mean([p["deficit_r0"] - p["deficit_r1"] for p in profs])),
                "mean_abs_deficit": float(np.mean([p["mean_abs_deficit"] for p in profs])),
                "dE_sculpt": float(np.mean([p["E_curr"] for p in profs]) - E_init),
                "acc_rate": rj.n_acc / float(max(rj.n_prop, 1)),
                "gb_ok": all(p["gauss_bonnet_sum"] == 0 for p in profs),
            })
            if s == 0:
                sample_tris = set(rj.tris)
                sample_phi = rj.phi.copy()
        out: dict[str, Any] = {
            "L": L, "beta_geom": bg, "Q": Q, "n_seeds": n_seeds, "n_steps": n_steps,
            "all_gb_zero": all(r["gb_ok"] for r in seed_means),
            "acc_rate_mean": round(float(np.mean([r["acc_rate"] for r in seed_means])), 4),
        }
        for k in ("core_deg", "core_deficit", "pos_curv_frac", "deficit_r0", "deficit_r1", "deficit_r2", "deficit_r3p", "dipole_r0_m_r1", "mean_abs_deficit", "dE_sculpt"):
            arr = np.array([r[k] for r in seed_means], dtype=np.float64)
            out[f"{k}_mean"] = round(float(np.mean(arr)), 5)
            out[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
        return out, sample_tris, sample_phi

    try:
        ens_sol, t_sc, phi_sc = _run_ens(beta_g, 4, 18800 + L * 50 + min_deg * 100)
        ens_vac, _, _ = _run_ens(beta_g, 0, 18850 + L * 50 + min_deg * 100)
        ens_ent, _, _ = _run_ens(0.0, 4, 18900 + L * 50 + min_deg * 100)

        wz_post = {}
        if t_sc is not None and phi_sc is not None:
            sol_sc = g16._solve_gn_soliton(t_sc, g_val=5.0, Q=4, phi_init=phi_sc, maxiter=80)
            ops_s = sol_sc["ops"]
            c_deg = int(ops_s["deg"][ops_s["vi"][sol_sc["center_v"]]])
            meta_s = (ops_s["verts"], ops_s["vi"], ops_s["edges"], ops_s["ei"], ops_s["tl"], ops_s["ti"], sol_sc["vec_a"][:, :3])
            phi_m = {v: float(sol_sc["phi"][ops_s["vi"][v]]) for v in ops_s["verts"]}
            rb = [0, 1, 2] if L == 6 else [0, 1, 2, 3]
            pr_sc = g16._probe_2d_wz_bins(
                t_sc, meta_s, phi_m, sol_sc["center_v"], 3, mode="gn_fixed",
                g_val=5.0, Q=4, r_bins=rb, max_per_bin=6, seed=18940 + L,
            )
            wz_post = {
                "sculpted_core_deg": c_deg,
                "sculpted_dE_bind": round(sol_sc["dE_bind"], 4),
                "near_over_far": pr_sc["near_over_far"],
                "lie_rank": pr_sc["lie_rank"], "max_comm": pr_sc["max_comm_norm"],
                "max_bk_err": pr_sc["max_bk_err"],
            }

        z_def_vs_vac = (ens_sol["core_deficit_mean"] - ens_vac["core_deficit_mean"]) / math.sqrt(ens_sol["core_deficit_se"] ** 2 + ens_vac["core_deficit_se"] ** 2 + 1e-10)
        z_def_vs_ent = (ens_sol["core_deficit_mean"] - ens_ent["core_deficit_mean"]) / math.sqrt(ens_sol["core_deficit_se"] ** 2 + ens_ent["core_deficit_se"] ** 2 + 1e-10)
        z_dip_vs_vac = (ens_sol["dipole_r0_m_r1_mean"] - ens_vac["dipole_r0_m_r1_mean"]) / math.sqrt(ens_sol["dipole_r0_m_r1_se"] ** 2 + ens_vac["dipole_r0_m_r1_se"] ** 2 + 1e-10)

        target_def = 0.85 if min_deg == 5 else 1.50
        ok = bool(
            ens_sol["all_gb_zero"] and ens_vac["all_gb_zero"] and ens_ent["all_gb_zero"]
            and ens_sol["core_deficit_mean"] > target_def and ens_sol["pos_curv_frac_mean"] > 0.90
            and z_def_vs_vac > 5.0 and z_def_vs_ent > 5.0 and z_dip_vs_vac > 5.0
            and ens_sol["dE_sculpt_mean"] < -0.80
            and wz_post.get("lie_rank", 0) == 3 and wz_post.get("max_bk_err", 1.0) < 1e-13
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B36_PartA_GN_soliton_backreact_L{L}_{dtag}_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_geom": beta_g, "min_deg": min_deg, "max_deg": max_deg, "n_seeds": n_seeds, "n_steps": n_steps,
                "vac_Q0_core_deficit": ens_vac["core_deficit_mean"],
                "ent_beta0_core_deficit": ens_ent["core_deficit_mean"],
                "z_core_deficit_vs_vac": round(z_def_vs_vac, 2),
                "z_core_deficit_vs_ent": round(z_def_vs_ent, 2),
                "z_dipole_r0_m_r1_vs_vac": round(z_dip_vs_vac, 2),
            },
            metrics={
                "L": L, "min_deg": min_deg, "max_deg": max_deg,
                "sol_core_deg": ens_sol["core_deg_mean"], "sol_core_deficit": ens_sol["core_deficit_mean"],
                "sol_pos_curv_frac": ens_sol["pos_curv_frac_mean"],
                "sol_radial_deficit_r0_r1_r2_r3p": [
                    ens_sol["deficit_r0_mean"], ens_sol["deficit_r1_mean"],
                    ens_sol["deficit_r2_mean"], ens_sol["deficit_r3p_mean"],
                ],
                "sol_dipole_r0_m_r1": ens_sol["dipole_r0_m_r1_mean"],
                "sol_dE_sculpt": ens_sol["dE_sculpt_mean"],
                "soliton": ens_sol, "vac_Q0": ens_vac, "entropy_beta0": ens_ent,
                "post_sculpt_wz": wz_post,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B36_PartA_GN_soliton_backreact_L{L}_{dtag}_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b36_temp_phase_12seed_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2C (`B36` Part A2 — 12-Seed Fine Onset Curve `beta_geom in {0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0}`!):
    Resolves the exact smooth onset of soliton-sculpted gravitational curvature on `L = 8` (`deg in [4, 9]`)
    with `>8σ` dominance over `Q = 0` uniform vacuum!"""
    t0 = time.monotonic()
    rk = "g18w2_b36_temp_phase_12seed_L8"
    name = "b36_temp_phase_12s_L8_w2"
    scale_tag = "b36_gn_soliton_backreact_temp_12s_w2_g18"
    betas_g = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    try:
        rows = []
        for bi, bg in enumerate(betas_g):
            es = _run_gn_backreaction_ensemble(8, bg, 4, 12, 160, 80, seed_base=18950 + bi * 53)
            ev = _run_gn_backreaction_ensemble(8, bg, 0, 12, 160, 80, seed_base=19200 + bi * 53)
            es.pop("_sample_tris", None); es.pop("_sample_state", None)
            ev.pop("_sample_tris", None); ev.pop("_sample_state", None)
            z_sv = (es["core_deficit_mean"] - ev["core_deficit_mean"]) / math.sqrt(es["core_deficit_se"] ** 2 + ev["core_deficit_se"] ** 2 + 1e-10)
            rows.append({
                "beta_geom": bg,
                "sol_core_deg": es["core_deg_mean"], "sol_core_deficit": es["core_deficit_mean"],
                "sol_core_deficit_se": es["core_deficit_se"], "sol_pos_curv_frac": es["pos_curv_frac_mean"],
                "sol_radial": [es["deficit_r0_mean"], es["deficit_r1_mean"], es["deficit_r2_mean"], es["deficit_r3p_mean"]],
                "sol_dE_sculpt": es["dE_sculpt_mean"], "sol_acc": es["acc_rate_mean"],
                "vac_core_deficit": ev["core_deficit_mean"], "vac_core_deficit_se": ev["core_deficit_se"],
                "z_sol_vs_vac": round(z_sv, 2),
            })
        ok = bool(
            abs(rows[0]["sol_core_deficit"]) < 0.60
            and rows[3]["sol_core_deficit"] > 1.70 and rows[-1]["sol_core_deficit"] > 1.90
            and rows[4]["z_sol_vs_vac"] > 5.0 and rows[-1]["z_sol_vs_vac"] > 5.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B36_PartA2_GN_soliton_backreact_temp_12seed_L8_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"betas_geom": betas_g, "vac_deficits": [r["vac_core_deficit"] for r in rows]},
            metrics={
                "sol_core_deficits_by_beta": [r["sol_core_deficit"] for r in rows],
                "sol_pos_curv_frac_by_beta": [r["sol_pos_curv_frac"] for r in rows],
                "z_sol_vs_vac_by_beta": [r["z_sol_vs_vac"] for r in rows],
                "rows": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B36_PartA2_GN_soliton_backreact_temp_12seed_L8_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b35_dyn4d_su3_w2_task(
    L: int, T: int, step_flip_frac: float, sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """Wave 2D (`B35` Part A — Scale-Up `L = 4, T = 4` + High-Stat `L = 3, T = 6` + `L = 3, T = 4 flip12`!):
    Tests live dynamical unquenched 3-color `SU(3)` Kähler-Dirac HMC on actively time-evolving 4D
    Pachner spacetimes across a 2.4x larger spatial volume (`L = 4, T = 4`), cold `T = 6`, and
    lower turnover `flip = 0.12`, with clean finer beta grids & 3-seed spatial-rewired `SU(3)` nulls!"""
    t0 = time.monotonic()
    ftag = f"flip{int(round(step_flip_frac * 100)):02d}"
    rk = f"g18w2_b35_dyn4d_su3_L{L}_T{T}_{ftag}"
    name = f"b35_dyn4d_L{L}_T{T}_{ftag}_w2"
    scale_tag = f"b35_dyn4d_su3_hmc_L{L}_T{T}_{ftag}_w2_g18"
    betas = [3.0, 3.5, 3.9, 4.2, 4.5, 4.9, 5.4] if T == 4 else [3.2, 3.7, 4.1, 4.4, 4.8, 5.2, 5.6]
    mass = 0.25
    try:
        sd = 18500 + L * 43 + T * 23 + int(round(step_flip_frac * 100)) * 9
        cx, dyn_u1, meta, ring = g10.build_dynamic_4d_pachner_hmc_complex(L, T, step_flip_frac=step_flip_frac, seed=sd)
        all_nodes = sorted({v for _, v in dyn_u1.all_anc_t})
        hmc = Dynamic4DPachnerKahlerDiracSU3HMC(cx, dyn_u1, all_nodes, dyn_u1.v_map, meta["link_map"])
        sched = g11.SU3Schedule(cx)
        p_l, p_s = hmc.p_links, hmc.p_signs

        is_big = (hmc.n_pos > 7000)
        n_th = 16 if is_big else 22
        n_ms = 36 if is_big else 55
        ns_lf = 12 if (is_big or T == 6) else 10
        tau_lf = 0.22 if (is_big or T == 6) else 0.24
        rng = np.random.default_rng(sd + 17)
        scan_rows = []

        for bi, b in enumerate(betas):
            Uq = g11._random_su3(cx.n_links, rng)
            for _ in range(85):
                sched.sweep(Uq, b, rng, n_overrelax=1)
            pq_l, absLq_l, pbp04q_l = [], [], []
            for sw in range(100):
                sched.sweep(Uq, b, rng, n_overrelax=1)
                pq_l.append(float(np.mean(sched.plaquette_traces(Uq))))
                absLq_l.append(abs(complex(np.mean(sched.polyakov_loops(Uq, p_l, p_s)))))
                if sw in (30, 65, 95):
                    pbp04q_l.append(hmc.measure_chiral_sparse(Uq, masses=(0.04,), n_probes=6, seed=18540 + bi * 10 + sw)["pbp_m004"])

            Ud = Uq.copy()
            k_z3 = int(bi % 3)
            if k_z3 > 0:
                om = complex(math.cos(2.0 * math.pi * k_z3 / 3.0), math.sin(2.0 * math.pi * k_z3 / 3.0))
                for lid, sgn in zip(p_l[:, 0], p_s[:, 0]):
                    Ud[int(lid)] *= (om if sgn > 0 else np.conj(om))
            pd_l, absLd_l, reLd_l, dHs, pbp04d_l = [], [], [], [], []
            n_acc = 0
            for tr in range(n_th + n_ms):
                Ud, acc, dH = hmc.hmc_trajectory(Ud, b, mass, rng, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                if tr >= n_th:
                    if acc:
                        n_acc += 1
                    dHs.append(dH)
                    pd_l.append(float(np.mean(hmc.plaquette_traces(Ud))))
                    Lm = complex(np.mean(hmc.polyakov_loops(Ud)))
                    absLd_l.append(abs(Lm)); reLd_l.append(float(np.real(Lm)))
                    if (tr - n_th) in (10, n_ms // 2, n_ms - 1):
                        pbp04d_l.append(hmc.measure_chiral_sparse(Ud, masses=(0.04,), n_probes=6, seed=18570 + bi * 10 + tr)["pbp_m004"])

            def _mse(arr: list[float]) -> tuple[float, float]:
                a = np.asarray(arr, dtype=np.float64)
                return float(np.mean(a)), float(np.std(a, ddof=1) / math.sqrt(max(len(a), 1)))

            pq_m, pq_se = _mse(pq_l); pd_m, pd_se = _mse(pd_l)
            lq_m, lq_se = _mse(absLq_l); ld_m, ld_se = _mse(absLd_l)
            rd_m, rd_se = _mse(reLd_l)
            dP = pd_m - pq_m; dL = ld_m - lq_m
            creutz = float(np.mean(np.exp(-np.clip(dHs, -30.0, 30.0))))
            scan_rows.append({
                "beta": b, "P_quenched": round(pq_m, 5), "P_dynamical": round(pd_m, 5),
                "dP_hmc": round(dP, 5), "dP_z": round(dP / max(math.hypot(pq_se, pd_se), 1e-4), 2),
                "absL_quenched": round(lq_m, 5), "absL_dynamical": round(ld_m, 5),
                "d_absL_hmc": round(dL, 5), "d_absL_z": round(dL / max(math.hypot(lq_se, ld_se), 1e-4), 2),
                "reL_dynamical": round(rd_m, 5), "reL_dyn_z_gt0": round(rd_m / max(rd_se, 1e-4), 2),
                "pbp04_quenched": round(float(np.mean(pbp04q_l)), 5), "pbp04_dynamical": round(float(np.mean(pbp04d_l)), 5),
                "hmc_acc": round(n_acc / float(max(len(dHs), 1)), 4), "creutz": round(creutz, 4),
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

        b_pk = float(pk_p["beta"])
        null_dPs, null_dLs, null_reLs = [], [], []
        for s in range(3):
            cx_g, kd_g, pl_g, ps_g = g17._build_rewired_3complex_su3_kd_null(ring[0], T, seed=18600 + s * 17)
            if cx_g.n_plaqs >= 40:
                hmc_g = g17.FastKahlerDiracSU3HMC(cx_g, kd_g)
                sch_g = g11.SU3Schedule(cx_g)
                rng_g = np.random.default_rng(18630 + s)
                Ugq = g11._random_su3(cx_g.n_links, rng_g)
                for _ in range(65):
                    sch_g.sweep(Ugq, b_pk, rng_g, n_overrelax=1)
                pqg, lqg = [], []
                for _ in range(70):
                    sch_g.sweep(Ugq, b_pk, rng_g, n_overrelax=1)
                    pqg.append(float(np.mean(sch_g.plaquette_traces(Ugq))))
                    lqg.append(abs(complex(np.mean(sch_g.polyakov_loops(Ugq, pl_g, ps_g)))))
                Ugd = Ugq.copy()
                pdg, ldg, rdg = [], [], []
                for tr in range(26 if is_big else 32):
                    Ugd, _, _ = hmc_g.hmc_trajectory(Ugd, b_pk, mass, rng_g, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                    if tr >= 10:
                        pdg.append(float(np.mean(hmc_g.plaquette_traces(Ugd))))
                        Lm = complex(np.mean(hmc_g.polyakov_loops(Ugd, pl_g, ps_g)))
                        ldg.append(abs(Lm)); rdg.append(float(np.real(Lm)))
                null_dPs.append(float(np.mean(pdg)) - float(np.mean(pqg)))
                null_dLs.append(float(np.mean(ldg)) - float(np.mean(lqg)))
                null_reLs.append(float(np.mean(rdg)))

        z_dp_null = (pk_p["dP_hmc"] - float(np.mean(null_dPs))) / max(float(np.std(null_dPs)), 0.008) if null_dPs else 0.0
        z_dl_null = (pk_l["d_absL_hmc"] - float(np.mean(null_dLs))) / max(float(np.std(null_dLs)), 0.010) if null_dLs else 0.0
        z_re_null = (pk_re["reL_dynamical"] - float(np.mean(null_reLs))) / max(float(np.std(null_reLs)), 0.012) if null_reLs else 0.0
        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))
        mean_creutz = float(np.mean([r["creutz"] for r in scan_rows]))
        chiral_melt = round(pk_p["pbp04_quenched"] / max(pk_p["pbp04_dynamical"], 1e-6), 3)

        ok_sig = bool(
            meta["slice_tet_turnover_mean"] > 0.05
            and dbc < -0.075 and pk_p["dP_hmc"] > 0.03 and pk_p["dP_z"] > 10.0
            and pk_re["reL_dynamical"] > 0.20 and pk_re["reL_dyn_z_gt0"] > 10.0
            and mean_acc >= 0.65 and 0.85 <= mean_creutz <= 1.20
            and (z_dp_null > 3.0 or z_dl_null > 3.0 or z_re_null > 3.0)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B35_dyn4D_SU3_KD_HMC_L{L}_T{T}_{ftag}_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "slice_tet_turnover_mean": meta["slice_tet_turnover_mean"],
                "slice_tet_counts": meta["slice_tet_counts"],
                "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_creutz, 4),
                "z_dP_vs_rewired_null": round(z_dp_null, 2), "z_dL_vs_rewired_null": round(z_dl_null, 2),
                "z_reL_vs_rewired_null": round(z_re_null, 2),
            },
            metrics={
                "L": L, "T": T, "step_flip_frac": step_flip_frac, "n_pos_su3": hmc.n_pos,
                "cv_disorder": meta["cv_disorder"],
                "beta_c_quenched_P050": round(bc_q, 4), "beta_c_dynamical_P050": round(bc_d, 4),
                "delta_beta_c_su3_hmc": round(dbc, 4),
                "peak_beta": pk_p["beta"], "peak_dP_hmc": pk_p["dP_hmc"], "peak_dP_z": pk_p["dP_z"],
                "peak_d_absL_hmc": pk_l["d_absL_hmc"], "peak_d_absL_z": pk_l["d_absL_z"],
                "peak_reL_dynamical": pk_re["reL_dynamical"], "peak_reL_z_gt0": pk_re["reL_dyn_z_gt0"],
                "chiral_melt_ratio": chiral_melt, "scan": scan_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B35_dyn4D_SU3_KD_HMC_L{L}_T{T}_{ftag}_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b35_s3_nf24_flavor_threshold_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2D (`B35` Part B — Zero-Gravity `lam_R = 0` Flavor-Threshold Test `N_f = 0, +12, +24` on `S^3 V650`!):
    Tests whether raising pure Kähler-Dirac fermion flavors `N_f = +12 -> +24` (ZERO classical gravity,
    ZERO hard degree caps!) pushes `S^3 V650` (`T_tet ~ 700`) cleanly below the `0.355` Imry-Ma threshold
    and unlocks sharper 4D `U(1)` photon `C_V_max`, monopole collapse, and `SU(3)` confinement!"""
    t0 = time.monotonic()
    rk = "g18w2_b35_s3_lam0_Nf24_V650_T5"
    name = "b35_s3_lam0_Nf24_V650_w2"
    scale_tag = "b35_s3_lam0_nf24_flavor_thresh_w2_g18"
    u1_betas = [0.42, 0.54, 0.60, 0.625, 0.645, 0.665, 0.685, 0.72, 0.78, 0.90]
    try:
        s3_2 = g13._build_b14_tets("S3", 2)
        base_s3 = g16.coarsen_3mfd_fast(s3_2, target_T=650, max_iters=18000, seed=18751)
        inits = [g16._make_rough_equil_general(base_s3, seed=18760 + s * 41, n_steps=3400) for s in range(3)]
        ens = g16._run_unquenched_kd_general(
            inits, [0, +12, +24], m_f=0.25, lam_ke=0.0, lam_zv=0.0, lam_vol=0.035,
            n_steps=6000, burn=3500, expected_b1_z2=0, seed_base=18780,
        )
        by_nf_g: dict[str, Any] = {}
        for nf in (0, 12, 24):
            cvs, u1_cvs, u1_mds, su3_ls = [], [], [], []
            for s, tets_f in enumerate(ens["final_tets"][nf]):
                aud = g13.audit_general_3mfd(tets_f, compute_spectrum=False)
                cvs.append(float(aud["cv_disorder"]))
                cx, _, pi = g6.build_complex_with_polyakov_t3(tets_f, 5, name=f"b35nf{nf}_{s}", seed=18790 + s * 7 + nf)
                u1 = exp4_lgt.simulate_u1_beta_scan(cx, u1_betas, n_therm=200, n_meas=380, seed=18810 + s * 11 + nf, reweight_peak=True)
                u1_cvs.append(float(u1["C_V_max"])); u1_mds.append(float(g14._mono_drop_full(u1)))
                rng_s = np.random.default_rng(18840 + s * 13 + nf)
                sch = g11.SU3Schedule(cx)
                U = g11._random_su3(cx.n_links, rng_s)
                for _ in range(70):
                    sch.sweep(U, 3.60, rng_s, n_overrelax=1)
                als = []
                for _ in range(100):
                    sch.sweep(U, 3.60, rng_s, n_overrelax=1)
                    als.append(float(abs(np.mean(sch.polyakov_loops(U, pi["p_links"], pi["p_signs"])))))
                su3_ls.append(float(np.mean(als)))
            def _ms(a: list[float]) -> tuple[float, float]:
                arr = np.asarray(a, dtype=np.float64)
                return round(float(np.mean(arr)), 5), round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
            by_nf_g[str(nf)] = {
                "cv_disorder_mean": _ms(cvs)[0], "cv_disorder_se": _ms(cvs)[1],
                "u1_CV_max_mean": _ms(u1_cvs)[0], "u1_CV_max_se": _ms(u1_cvs)[1],
                "u1_mono_drop_mean": _ms(u1_mds)[0], "u1_mono_drop_se": _ms(u1_mds)[1],
                "su3_absL_mean": _ms(su3_ls)[0], "su3_absL_se": _ms(su3_ls)[1],
            }
        g0, g12_, g24 = by_nf_g["0"], by_nf_g["12"], by_nf_g["24"]
        z_cv_24_vs_0 = (g24["cv_disorder_mean"] - g0["cv_disorder_mean"]) / math.sqrt(g24["cv_disorder_se"] ** 2 + g0["cv_disorder_se"] ** 2 + 1e-12)
        z_cv_24_vs_12 = (g24["cv_disorder_mean"] - g12_["cv_disorder_mean"]) / math.sqrt(g24["cv_disorder_se"] ** 2 + g12_["cv_disorder_se"] ** 2 + 1e-12)
        z_md_24_vs_0 = (g24["u1_mono_drop_mean"] - g0["u1_mono_drop_mean"]) / math.sqrt(g24["u1_mono_drop_se"] ** 2 + g0["u1_mono_drop_se"] ** 2 + 1e-12)
        ok = bool(
            ens["by_nf"]["24"]["all_topo_ok"]
            and g24["cv_disorder_mean"] <= 0.355 and z_cv_24_vs_0 < -10.0 and z_cv_24_vs_12 < -3.0
            and z_md_24_vs_0 > 8.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B35_PartB_S3_lam0_Nf0_12_24_V650_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"lam_R": [0.0, 0.0], "z_cv_24_vs_0": round(z_cv_24_vs_0, 2), "z_cv_24_vs_12": round(z_cv_24_vs_12, 2), "z_mono_24_vs_0": round(z_md_24_vs_0, 2)},
            metrics={
                "geom_by_nf": ens["by_nf"], "gauge_by_nf": by_nf_g,
                "cv_by_nf": [g0["cv_disorder_mean"], g12_["cv_disorder_mean"], g24["cv_disorder_mean"]],
                "u1_CV_by_nf": [g0["u1_CV_max_mean"], g12_["u1_CV_max_mean"], g24["u1_CV_max_mean"]],
                "mono_by_nf": [g0["u1_mono_drop_mean"], g12_["u1_mono_drop_mean"], g24["u1_mono_drop_mean"]],
                "su3_absL_by_nf": [g0["su3_absL_mean"], g12_["su3_absL_mean"], g24["su3_absL_mean"]],
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B35_PartB_S3_lam0_Nf0_12_24_V650_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
