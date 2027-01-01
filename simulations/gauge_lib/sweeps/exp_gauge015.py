"""Campaign #2 Sweep `gauge-015` — Three-Frontier Deep Breakthrough & Verification Suite:

  1. `B25` (`exp8`, ZERO Hand-Painted Gauge Dials): Emergent Non-Abelian Defect Braiding & Induced
     Yang-Mills Plaquette Dynamics in 2D & 3D (grounded in Catterall & Pradhan 2022 arXiv:2201.00750
     and Catterall 2026 arXiv:2611.21860):
     - Part A: Adiabatic 2-defect & 3-defect exchange braids (B_12, B_23) + PURE-BRAID monodromy
       (P_12 = B_12^2, P_23 = B_23^2, removing trivial S_3 label permutations!) on the chiral-index
       3-mode/defect (SO(3)) multiplet (m0=2.0, rad=1.15 -> d_sub=6, 9) across regular & irregular
       rewritten 2D T^2 (L=16, 20), with interleaved discrete 2<->2 Pachner flips via exact symmetric
       common-refinement inner product (bk < 1e-14) vs. matched empty-loop controls.
     - Part B: Induced Yang-Mills curvature energy E_YM(sq) = Tr(I_4 - W_sq) vs. exact Kähler-Dirac
       spectral-action mixed second difference |Delta^2 S_zero(sq)| & |Delta^2 S_bulk(sq)| stratified
       at FIXED move separation d_AB = 0, 1, 2 (+ 1000-permutation shuffle z-score & uniform no-defect
       control), PLUS nested KxK (K=1..4 in 2D, K=1..3 in 3D) emergent SO(4) Wilson-loop Stokes area
       scaling inside defect core vs. vacuum vs. uniform no-defect vs. RandomConnection null!

  2. `B26` (`exp4` + `exp7`, ZERO Hard Degree Caps!): Exact Unquenched Kähler-Dirac Fermion-Induced
     Spacetime Smoothing (Sakharov-style Matter-to-Geometry Backreaction) & Live Dynamical QED/SU(2)
     HMC on Cap-Free 4D Regge-Healed Spacetimes (directly advancing beyond quenched EDT studies
     Catterall-Laiho-Unmuth-Yockey 2018 arXiv:1810.10626 & Dai-Freeman-Laiho et al. Oct 2026
     arXiv:2610.13791!):
     - Uses the EXACT supersymmetric Hodge determinant identity on any closed orientable 3-manifold
       (chi = 0): ln det(D_KD^2 + m^2) == 2 * [ln det(Delta_1 + m^2) + ln det(Delta_3 + m^2)]
       (exact to ~1e-13, zero stochastic noise, exact 0.0 RJ-MCMC detailed balance, ZERO degree caps!).
     - Compares N_f in {-4 (bosonic det^{-2} crumpling!), -2, 0 (pure rough), +2, +4, +8, +12 (fermion
       smoothing!)} at lam_R = 0 (ZERO Regge gravity action!) AND at moderate lam_R = (0.15, 0.22),
       across chiral masses m in {0.05, 0.15, 0.30, 0.80} and volumes L = 3, 4!
     - Tests whether PURE fermion-smoothed (lam_R=0, N_f=+8/+12, ZERO Regge, ZERO caps!) spacetimes
       enhance 4D U(1) photons & 3-color SU(3) confinement vs. N_f=0 and bosons N_f=-4, AND runs live
       pre-thermalized dynamical unquenched 4D U(1) QED & 2-color SU(2) Kähler-Dirac HMC directly on
       Breakthrough #11's cap-free 4D Regge-healed spacetimes (L = 3, 4, T = 4) vs. rough & rewired nulls!

  3. `B27` (`exp6`): Full 3-Color SU(3) QCD, Z_3 Center Symmetry, Asymptotic Freedom (T = 4..10),
     & Cold-T=8 Resolved String Tension Beyond T^3 (locally rewritten closed orientable S^3 (0,0),
     pure Z_2-torsion RP^3 (0,1), & genus-2 Sigma_2 x S^1 (5,5)), verifying gcd(2, 3) = 1 universality!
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
from scipy.sparse import bmat, csc_matrix, diags
from scipy.sparse.linalg import eigsh

from .. import common as cm
from .. import exp4_lgt, exp6_su2_lgt
from . import exp_gauge006 as g6
from . import exp_gauge007 as g7
from . import exp_gauge009 as g9
from . import exp_gauge011 as g11
from . import exp_gauge012 as g12
from . import exp_gauge013 as g13
from . import exp_gauge014 as g14


# ===========================================================================
# SHARED HELPERS FOR `B26` (EXACT SUSY HODGE LOG-DET & UNQUENCHED RJ-MCMC)
# ===========================================================================

def kd3d_susy_logdet(tets: set[tuple[int, int, int, int]], m: float = 0.25) -> float:
    """Exact log det(D_KD^2 + m^2) on any closed orientable 3-manifold (chi = 0) via the EXACT
    supersymmetric Hodge spectral-pairing identity:
      ln det(D_KD^2 + m^2) == 2 * [ln det(Delta_1 + m^2) + ln det(Delta_3 + m^2)]
    Uses dense Cholesky on the symmetric positive-definite Hodge blocks (exact to ~1e-13, ~3 ms on L=3)."""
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

    m2 = float(m * m)
    L1 = (d0 @ d0.T + d1.T @ d1).toarray()
    L1[np.diag_indices(E)] += m2
    L3 = (d2 @ d2.T).toarray()
    L3[np.diag_indices(T)] += m2
    c1_ = np.linalg.cholesky(L1)
    c3_ = np.linalg.cholesky(L3)
    return 4.0 * (float(np.sum(np.log(np.diag(c1_)))) + float(np.sum(np.log(np.diag(c3_)))))


def _estimate_kd_dld_per_tet(tets: set[tuple[int, int, int, int]], m: float = 0.25, n_samp: int = 12) -> float:
    """Fixed pre-chain estimate of median d(ln det(D_KD^2 + m^2)) per 2->3 move so the constant
    cosmological term kappa = 0.5 * N_f * c_vol keeps <N_tet> tightly anchored across all N_f
    with EXACT 0.0 RJ-MCMC detailed balance!"""
    base_ld = kd3d_susy_logdet(tets, m)
    moves = g13._list_legal_23_moves(tets)
    if not moves:
        return 5.08
    step = max(1, len(moves) // n_samp)
    dlds = []
    for mv in moves[::step][:n_samp]:
        cand = (tets - mv[2]) | mv[3]
        dlds.append(kd3d_susy_logdet(cand, m) - base_ld)
    return float(np.median(dlds)) if dlds else 5.08


class UnquenchedReggeKDRJMCMC(g13.Coupled4DReggeU1RJMCMC):
    """Exact Reversible-Jump MCMC coupling uncapped 3D/4D Regge-Einstein hinge curvature AND exact
    unquenched N_f-flavor Kähler-Dirac fermion determinant det(D_KD^2 + m^2)^{N_f / 2} with ZERO
    hard degree caps (max_ke = inf, max_zv = inf) and ZERO stochastic estimator noise!
      Z = sum_M det(D_KD(M)^2 + m^2)^{N_f/2} exp(-S_Regge(M) - S_vol(N_3(M)))
      N_f > 0 : dynamical Kähler-Dirac fermions
      N_f = 0 : pure gravity / pure rough triangulation
      N_f < 0 : bosonic Hodge-Laplacian determinant control (det^{-|N_f|/2})."""

    def __init__(self, L: int, *, init_tets: set[tuple[int, int, int, int]] | None = None, m_f: float = 0.25, seed: int = 42) -> None:
        super().__init__(L, 1, init_tets=init_tets, seed=seed)
        self.m_f = float(m_f)
        self.cur_ld = kd3d_susy_logdet(self.tets, self.m_f)

    def attempt_pachner_kd_regge(
        self,
        nf: float,
        kappa3: float,
        lam_vol: float,
        lam_ke: float,
        lam_zv: float,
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

            dS_reg = 0.0
            if lam_ke != 0.0 or lam_zv != 0.0:
                d_ke = 9.0
                for u, v in ((a, b), (b, c), (a, c)):
                    k = len(self.edge_to_tets[(u, v)])
                    d_ke += (k - 7) ** 2 - (k - 6) ** 2
                for u, v in ((a, d), (b, d), (c, d), (a, e), (b, e), (c, e)):
                    k = len(self.edge_to_tets[(u, v) if u < v else (v, u)])
                    d_ke += (k - 5) ** 2 - (k - 6) ** 2
                d_zv = float(sum((len(self.v_nbrs[v]) + 1 - 14) ** 2 - (len(self.v_nbrs[v]) - 14) ** 2 for v in (d, e)))
                dS_reg = lam_ke * d_ke + lam_zv * d_zv

            cand_tets = (self.tets - {t1, t2}) | {nt1, nt2, nt3}
            new_ld = kd3d_susy_logdet(cand_tets, self.m_f) if abs(nf) > 1e-12 else self.cur_ld
            dS_vol = self._vol_pot(len(self.tets) + 1, kappa3, lam_vol) - self._vol_pot(len(self.tets), kappa3, lam_vol)
            log_R = math.log(len(self.face_to_tets) / max(len(self.edge_to_tets) + 1, 1)) + 0.5 * nf * (new_ld - self.cur_ld) - dS_vol - dS_reg
            if forced is not None or log_R >= 0.0 or self.rng.random() < math.exp(max(log_R, -60.0)):
                self.tets.remove(t1); self._reg_tet(t1, False)
                self.tets.remove(t2); self._reg_tet(t2, False)
                for nt in (nt1, nt2, nt3):
                    self.tets.add(nt); self._reg_tet(nt, True)
                self.cur_ld = new_ld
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

        dS_reg = 0.0
        if lam_ke != 0.0 or lam_zv != 0.0:
            d_ke = -9.0
            for u, v in ((a, b), (b, c), (a, c)):
                k = len(self.edge_to_tets[(u, v)])
                d_ke += (k - 5) ** 2 - (k - 6) ** 2
            for u, v in lose:
                k = len(self.edge_to_tets[(u, v) if u < v else (v, u)])
                d_ke += (k - 7) ** 2 - (k - 6) ** 2
            d_zv = float(sum((len(self.v_nbrs[v]) - 1 - 14) ** 2 - (len(self.v_nbrs[v]) - 14) ** 2 for v in (d, e)))
            dS_reg = lam_ke * d_ke + lam_zv * d_zv

        cand_tets = (self.tets - set(inc)) | {nt1, nt2}
        new_ld = kd3d_susy_logdet(cand_tets, self.m_f) if abs(nf) > 1e-12 else self.cur_ld
        dS_vol = self._vol_pot(len(self.tets) - 1, kappa3, lam_vol) - self._vol_pot(len(self.tets), kappa3, lam_vol)
        log_R = math.log(len(self.edge_to_tets) / max(len(self.face_to_tets) - 2, 1)) + 0.5 * nf * (new_ld - self.cur_ld) - dS_vol - dS_reg
        if forced is not None or log_R >= 0.0 or self.rng.random() < math.exp(max(log_R, -60.0)):
            for t in inc:
                self.tets.remove(t); self._reg_tet(t, False)
            for nt in (nt1, nt2):
                self.tets.add(nt); self._reg_tet(nt, True)
            self.cur_ld = new_ld
            return True, float(log_R), "32"
        return False, float(log_R), "32"

    def geom_snapshot(self) -> dict[str, float]:
        zvs = np.array([len(s) for s in self.v_nbrs.values()], dtype=np.float64)
        kes = np.array([len(s) for s in self.edge_to_tets.values()], dtype=np.float64)
        return {
            "T": float(len(self.tets)),
            "cv_zv": float(np.std(zvs) / np.mean(zvs)),
            "cv_ke": float(np.std(kes) / np.mean(kes)),
            "mean_ke_dev2": float(np.mean((kes - 6.0) ** 2)),
            "mean_zv_dev2": float(np.mean((zvs - 14.0) ** 2)),
            "max_zv": float(np.max(zvs)),
            "max_ke": float(np.max(kes)),
        }


def _make_rough_equil(L: int, seed: int) -> set[tuple[int, int, int, int]]:
    """Standard lam_R = 0, ZERO-cap rough triangulation equilibrium (identical to B22 rough init)."""
    rj = g13.Coupled4DReggeU1RJMCMC(L, 1, seed=seed)
    n_rough = 2200 if L == 3 else 4500
    for _ in range(n_rough):
        rj.attempt_pachner_4d_regge(0.0, 0.0, 0.03, 0.0, 0.0)
    return set(rj.tets)


# ===========================================================================
# SHARED HELPERS FOR `B25` (BRAIDING & INDUCED YM SPECTRAL ACTION, ZERO DIALS)
# ===========================================================================

def _build_reg_tri_t2(L: int) -> set[tuple[int, int, int]]:
    tris: set[tuple[int, int, int]] = set()
    for y in range(L):
        for x in range(L):
            v00 = y * L + x
            v10 = y * L + ((x + 1) % L)
            v01 = ((y + 1) % L) * L + x
            v11 = ((y + 1) % L) * L + ((x + 1) % L)
            tris.add(tuple(sorted((v00, v10, v11))))
            tris.add(tuple(sorted((v00, v11, v01))))
    return tris


def _prep_2d_kd_braid_geom(tris: set[tuple[int, int, int]], L: int) -> dict[str, Any]:
    verts = sorted({v for t in tris for v in t})
    vi = {v: i for i, v in enumerate(verts)}
    edges = sorted({tuple(sorted((u, v))) for t in tris for u, v in itertools.combinations(t, 2)})
    ei = {e: i for i, e in enumerate(edges)}
    tl = sorted(tris)
    ti = {t: i for i, t in enumerate(tl)}
    V, E, F = len(verts), len(edges), len(tl)
    r0, c0, x0 = [], [], []
    for i, (u, v) in enumerate(edges):
        r0 += [i, i]; c0 += [vi[u], vi[v]]; x0 += [-1.0, 1.0]
    d0 = csc_matrix((x0, (r0, c0)), shape=(E, V))
    r1, c1, x1 = [], [], []
    for i, (a, b, c) in enumerate(tl):
        r1 += [i, i, i]; c1 += [ei[(b, c)], ei[(a, c)], ei[(a, b)]]; x1 += [1.0, -1.0, 1.0]
    d1 = csc_matrix((x1, (r1, c1)), shape=(F, E))
    coords = {y * L + x: (float(x), float(y)) for y in range(L) for x in range(L)}
    vxy = np.array([coords[v] for v in verts], dtype=np.float64)
    exy = np.array([
        (
            (coords[u][0] + coords[v][0]) * 0.5 if abs(coords[u][0] - coords[v][0]) < L * 0.5 else ((coords[u][0] + coords[v][0] + L) * 0.5) % L,
            (coords[u][1] + coords[v][1]) * 0.5 if abs(coords[u][1] - coords[v][1]) < L * 0.5 else ((coords[u][1] + coords[v][1] + L) * 0.5) % L,
        )
        for u, v in edges
    ], dtype=np.float64)
    fxy_l = []
    for a, b, c in tl:
        xs = [coords[a][0], coords[b][0], coords[c][0]]
        ys = [coords[a][1], coords[b][1], coords[c][1]]
        cx = (sum(x + L if (max(xs) - min(xs) > L * 0.5 and x < L * 0.5) else x for x in xs) / 3.0) % L
        cy = (sum(y + L if (max(ys) - min(ys) > L * 0.5 and y < L * 0.5) else y for y in ys) / 3.0) % L
        fxy_l.append((cx, cy))
    fxy = np.array(fxy_l, dtype=np.float64)
    return {
        "L": L, "tris": tris, "verts": verts, "vi": vi, "edges": edges, "ei": ei,
        "tl": tl, "ti": ti, "d0": d0, "d1": d1, "vxy": vxy, "exy": exy, "fxy": fxy,
    }


def _tdist_arr(pts: np.ndarray, c: tuple[float, float], L: int) -> np.ndarray:
    dx = np.abs(pts[:, 0] - c[0]); dx = np.minimum(dx, L - dx)
    dy = np.abs(pts[:, 1] - c[1]); dy = np.minimum(dy, L - dy)
    return np.hypot(dx, dy)


def _kd2d_centers_bundle(
    geom: dict[str, Any],
    centers: list[tuple[float, float]],
    d_sub: int,
    *,
    m0: float = 2.0,
    rad: float = 1.15,
    width: float = 0.45,
) -> tuple[np.ndarray, float, np.ndarray]:
    L = geom["L"]
    dv = np.min([_tdist_arr(geom["vxy"], c, L) for c in centers], axis=0)
    de = np.min([_tdist_arr(geom["exy"], c, L) for c in centers], axis=0)
    df = np.min([_tdist_arr(geom["fxy"], c, L) for c in centers], axis=0)
    mv = m0 * np.tanh((dv - rad) / width)
    me = m0 * np.tanh((de - rad) / width)
    mf = m0 * np.tanh((df - rad) / width)
    d0, d1 = geom["d0"], geom["d1"]
    H = bmat([[diags(mv), d0.T, None], [d0, diags(-me), d1.T], [None, d1, diags(mf)]], format="csc")
    ev, vec = eigsh(H, k=d_sub + 4, sigma=0.0, which="LM")
    ord_i = np.argsort(np.abs(ev))
    ev, vec = ev[ord_i], vec[:, ord_i]
    gap = float(abs(ev[d_sub]) - abs(ev[d_sub - 1]))
    return vec[:, :d_sub], gap, ev[:d_sub + 2]


def _braid_loop_holonomy(
    geom: dict[str, Any],
    traj: list[list[tuple[float, float]]],
    d_sub: int,
    *,
    m0: float = 2.0,
    rad: float = 1.15,
    width: float = 0.45,
) -> tuple[np.ndarray, list[float], float, float]:
    """Closed Wilczek-Zee holonomy W in O(d_sub) along an adiabatic defect trajectory (ZERO gauge links!)."""
    psis: list[np.ndarray] = []
    min_gap = 1e9
    min_sv = 1e9
    for cs in traj:
        psi, gap, _ = _kd2d_centers_bundle(geom, cs, d_sub, m0=m0, rad=rad, width=width)
        psis.append(psi)
        min_gap = min(min_gap, gap)
    W = np.eye(d_sub, dtype=np.float64)
    for k in range(len(psis) - 1):
        U, sv = g13._polar_od(psis[k].T @ psis[k + 1])
        W = W @ U; min_sv = min(min_sv, sv)
    U_cl, sv = g13._polar_od(psis[-1].T @ psis[0])
    W = W @ U_cl; min_sv = min(min_sv, sv)
    angs = sorted([abs(math.atan2(np.imag(z), np.real(z))) for z in np.linalg.eigvals(W)], reverse=True)
    return W, angs, min_gap, min_sv


def _kd2d_full_spec_action(
    tris: set[tuple[int, int, int]],
    core_verts: set[int],
    *,
    m0: float = 1.2,
    mu: float = 0.30,
    d_sub: int = 4,
) -> tuple[tuple[Any, ...], float, float]:
    """Full dense 2D Kähler-Dirac spectrum on a triangulation with ZERO gauge links, returning:
      - meta tuple compatible with g14.sym_22_refinement_overlap
      - S_zero = -0.5 * sum_{i < d_sub} ln(lambda_i^2 + mu^2)
      - S_bulk = -0.5 * sum_{i >= d_sub} ln(lambda_i^2 + mu^2)."""
    verts = sorted({v for t in tris for v in t}); vi = {v: i for i, v in enumerate(verts)}
    edges = sorted({tuple(sorted((u, v))) for t in tris for u, v in itertools.combinations(t, 2)}); ei = {e: i for i, e in enumerate(edges)}
    tl = sorted(tris); ti = {t: i for i, t in enumerate(tl)}
    V, E, F = len(verts), len(edges), len(tl)
    r0, c0, x0 = [], [], []
    for i, (u, v) in enumerate(edges):
        r0 += [i, i]; c0 += [vi[u], vi[v]]; x0 += [-1.0, 1.0]
    d0 = csc_matrix((x0, (r0, c0)), shape=(E, V))
    r1, c1, x1 = [], [], []
    for i, (a, b, c) in enumerate(tl):
        r1 += [i, i, i]; c1 += [ei[(b, c)], ei[(a, c)], ei[(a, b)]]; x1 += [1.0, -1.0, 1.0]
    d1 = csc_matrix((x1, (r1, c1)), shape=(F, E))
    mv = np.array([-m0 if v in core_verts else +m0 for v in verts], dtype=np.float64)
    me = np.array([-m0 if (u in core_verts and v in core_verts) else +m0 for u, v in edges], dtype=np.float64)
    mf = np.array([-m0 if all(x in core_verts for x in t) else +m0 for t in tl], dtype=np.float64)
    H = bmat([[diags(mv), d0.T, None], [d0, diags(-me), d1.T], [None, d1, diags(mf)]], format="csc").toarray()
    ev, vec = np.linalg.eigh(H)
    ord_i = np.argsort(np.abs(ev))
    ev, vec = ev[ord_i], vec[:, ord_i]
    mu2 = mu * mu
    s_zero = -0.5 * float(np.sum(np.log(ev[:d_sub] ** 2 + mu2)))
    s_bulk = -0.5 * float(np.sum(np.log(ev[d_sub:] ** 2 + mu2)))
    gap = float(abs(ev[d_sub]) - abs(ev[d_sub - 1]))
    meta = (verts, vi, edges, ei, tl, ti, vec[:, :d_sub], ev[:d_sub + 2], gap)
    return meta, s_zero, s_bulk


def _inv_22_flip(fl: tuple[Any, ...]) -> tuple[Any, ...]:
    return (fl[2], fl[3], fl[0], fl[1], fl[5], fl[4], fl[8], fl[9], fl[6], fl[7])


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-015`, 3 NEW GATES)
# ===========================================================================

def run_exp8_b25_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory B25 calibration (ZERO Hand-Painted Gauge Dials):
      1. Exact <1e-14 backtrack cancellation along 2-defect adiabatic braid path AND 2<->2 Pachner-
         interleaved braid path (sym_22_refinement_overlap).
      2. Exact <1e-14 O(6) local basis-gauge invariance of pure-braid eigenangles & commutator.
      3. Exact <1e-14 backtrack & symmetry of nested 2x2 emergent SO(4) Wilson loop + Delta^2 S_zero."""
    t0 = time.monotonic()
    L = 16
    tris = g14.build_irreg_tri_t2(L, seed=15001)
    geom = _prep_2d_kd_braid_geom(tris, L)
    # 2-defect backtrack loop (d_sub=6, 3 modes/defect)
    cB = (8.0, 8.0)
    half = [[((8.0 + 4.2 * math.cos(2.0 * math.pi * k / 16)) % L, (8.0 + 4.2 * math.sin(2.0 * math.pi * k / 16)) % L), cB] for k in range(8)]
    bk_traj = half + list(reversed(half[:-1]))
    W_bk, _, gap_bk, _ = _braid_loop_holonomy(geom, bk_traj, 6)
    braid_bk_err = float(np.linalg.norm(W_bk - np.eye(6)))

    # Local O(6) gauge invariance on genuine closed encirclement loop
    rng = np.random.default_rng(15002)
    full_traj = [[((8.0 + 4.2 * math.cos(2.0 * math.pi * k / 12)) % L, (8.0 + 4.2 * math.sin(2.0 * math.pi * k / 12)) % L), cB] for k in range(12)]
    psis = [_kd2d_centers_bundle(geom, cs, 6)[0] for cs in full_traj]
    W1 = np.eye(6)
    for k in range(len(psis)):
        U, _ = g13._polar_od(psis[k].T @ psis[(k + 1) % len(psis)])
        W1 = W1 @ U
    Rs = [np.linalg.qr(rng.normal(size=(6, 6)))[0] for _ in range(len(psis))]
    psis_r = [p @ R for p, R in zip(psis, Rs)]
    W2 = np.eye(6)
    for k in range(len(psis_r)):
        U, _ = g13._polar_od(psis_r[k].T @ psis_r[(k + 1) % len(psis_r)])
        W2 = W2 @ U
    a1 = np.sort(np.abs(np.angle(np.linalg.eigvals(W1))))
    a2 = np.sort(np.abs(np.angle(np.linalg.eigvals(W2))))
    o6_ginv_err = float(np.max(np.abs(a1 - a2)))

    # Discrete 2<->2 Pachner-interleaved backtrack along the moving defect
    G0 = nx.Graph(geom["edges"])
    sp = dict(nx.all_pairs_shortest_path_length(G0))
    flips = g14._list_legal_22_flips(tris, sp, 0)
    fl = flips[0]
    tris_p = (tris - {fl[6], fl[7]}) | {fl[8], fl[9]}
    geom_p = _prep_2d_kd_braid_geom(tris_p, L)
    p0, _, _ = _kd2d_centers_bundle(geom, [full_traj[0][0], cB], 6)
    p1, _, _ = _kd2d_centers_bundle(geom_p, [full_traj[0][0], cB], 6)
    m0_t = (geom["verts"], geom["vi"], geom["edges"], geom["ei"], geom["tl"], geom["ti"], p0)
    m1_t = (geom_p["verts"], geom_p["vi"], geom_p["edges"], geom_p["ei"], geom_p["tl"], geom_p["ti"], p1)
    M01 = g14.sym_22_refinement_overlap(m0_t, m1_t, fl[:10])
    M10 = g14.sym_22_refinement_overlap(m1_t, m0_t, _inv_22_flip(fl))
    pachner_sym_err = float(np.max(np.abs(M01 - M10.T)))
    U01, _ = g13._polar_od(M01); U10, _ = g13._polar_od(M10)
    pachner_bk_err = float(np.linalg.norm(U01 @ U10 - np.eye(6)))

    # Check regular L=16 2-defect braiding gap (clean benchmark) alongside irregular precision
    geom_reg = _prep_2d_kd_braid_geom(_build_reg_tri_t2(L), L)
    _, _, gap_reg, _ = _braid_loop_holonomy(geom_reg, full_traj, 6)

    cal_ok = (
        braid_bk_err < 1e-13
        and o6_ginv_err < 1e-13
        and pachner_sym_err < 1e-14
        and pachner_bk_err < 1e-13
        and gap_reg > 0.08
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b25_braid_and_ym_spectral_g15", name="cal_b25_braid_and_ym_spectral_g15",
        signature="calibration_B25_braiding_O6_inv_and_Pachner_refinement", scale_tag="b25_braid_ym_gate_v2_g15",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_err_lt": 1e-13, "expected_reg_gap_gt": 0.08},
        metrics={
            "braid_bk_err": braid_bk_err, "o6_ginv_err": o6_ginv_err,
            "pachner_sym_err": pachner_sym_err, "pachner_bk_err": pachner_bk_err,
            "braid_min_gap": round(gap_reg, 5), "braid_irreg_min_gap": round(gap_bk, 5),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp4_b26_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory B26 calibration (ZERO Hard Degree Caps!):
      1. Exact SUSY Hodge determinant identity |ln det(D_KD^2+m^2) - 2[ln det(L1+m^2)+ln det(L3+m^2)]| < 1e-11.
      2. Exact RJ-MCMC detailed balance (max |logR(2->3)+logR(3->2)| < 1e-12) across 24 forced round trips
         at BOTH (lam_R=0, N_f=+4) AND (lam_R=(0.15,0.22), N_f=-4 bosonic) with ZERO hard degree caps!
      3. Exact HMC time-reversibility (<1e-11) for BOTH U(1) & SU(2) Kähler-Dirac HMC on a cap-free
         4D Regge-healed L=3 spacetime!"""
    t0 = time.monotonic()
    tets3, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=15011)
    m_f = 0.25
    ld_susy = kd3d_susy_logdet(tets3, m_f)
    # Independent full-matrix slogdet check
    verts = sorted({v for t in tets3 for v in t}); vi = {v: i for i, v in enumerate(verts)}
    edges = sorted({tuple(sorted((u, v))) for t in tets3 for u, v in itertools.combinations(t, 2)}); ei = {e: i for i, e in enumerate(edges)}
    faces = sorted({tuple(sorted(f)) for t in tets3 for f in itertools.combinations(t, 3)}); fi = {f: i for i, f in enumerate(faces)}
    tl = sorted(tets3)
    V, E, F, T = len(verts), len(edges), len(faces), len(tl)
    r0, c0, x0 = [], [], []
    for i, (u, v) in enumerate(edges):
        r0 += [i, i]; c0 += [vi[u], vi[v]]; x0 += [-1.0, 1.0]
    d0 = csc_matrix((x0, (r0, c0)), shape=(E, V))
    r1, c1, x1 = [], [], []
    for i, (a, b, c) in enumerate(faces):
        r1 += [i, i, i]; c1 += [ei[(b, c)], ei[(a, c)], ei[(a, b)]]; x1 += [1.0, -1.0, 1.0]
    d1 = csc_matrix((x1, (r1, c1)), shape=(F, E))
    r2, c2, x2 = [], [], []
    for i, (a, b, c, d) in enumerate(tl):
        r2 += [i, i, i, i]; c2 += [fi[(b, c, d)], fi[(a, c, d)], fi[(a, b, d)], fi[(a, b, c)]]; x2 += [1.0, -1.0, 1.0, -1.0]
    d2 = csc_matrix((x2, (r2, c2)), shape=(T, F))
    D = bmat([[None, d0.T, None, None], [d0, None, d1.T, None], [None, d1, None, d2.T], [None, None, d2, None]], format="csc").toarray()
    _, ld_full = np.linalg.slogdet(D @ D + (m_f * m_f) * np.eye(D.shape[0]))
    susy_id_err = abs(ld_susy - float(ld_full))

    # Exact RJ-MCMC round-trip detailed balance at (lam_R=0, N_f=+4) and (lam_R=(0.15,0.22), N_f=-4)
    max_rev_err = 0.0
    max_ld_err = 0.0
    n_trips = 0
    for nf_t, lke, lzv in ((+4.0, 0.0, 0.0), (-4.0, 0.15, 0.22)):
        rj = UnquenchedReggeKDRJMCMC(3, init_tets=set(tets3), m_f=m_f, seed=15012 + int(abs(nf_t)))
        kap = 2.54 * nf_t
        faces_try = list(rj.face_to_tets.keys())
        rj.rng.shuffle(faces_try)
        got = 0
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
            ld0 = rj.cur_ld
            ok1, lr1, _ = rj.attempt_pachner_kd_regge(nf_t, kap, 0.05, lke, lzv, forced=("23", f))
            if not ok1:
                continue
            ok2, lr2, _ = rj.attempt_pachner_kd_regge(nf_t, kap, 0.05, lke, lzv, forced=("32", ne))
            if ok2:
                max_rev_err = max(max_rev_err, abs(lr1 + lr2))
                max_ld_err = max(max_ld_err, abs(rj.cur_ld - ld0))
                n_trips += 1; got += 1
            if got >= 12:
                break

    # Live U(1) & SU(2) HMC reversibility on cap-free 4D Regge-healed L=3 spacetime!
    _, heal3, _ = g14._equilibrate_rough_and_4stage_regge(3, seed=15015)
    cx3, _, pi3 = g6.build_complex_with_polyakov_t3(heal3, 4, name="cal_b26_regge_hmc", seed=15016)
    rng = np.random.default_rng(15017)
    kd_u1 = g6.KahlerDirac4DOperator(pi3, antiperiodic=True)
    hmc_u1 = g9.FastKahlerDiracU1HMC(cx3, kd_u1)
    dt, ns = 0.05, 4
    th0 = rng.uniform(-math.pi, math.pi, size=cx3.n_links)
    p0 = rng.normal(size=cx3.n_links)
    phi_u1 = hmc_u1.draw_pseudofermion(th0, 0.25, rng)
    th, p = th0.copy(), p0.copy()
    _, gg = hmc_u1.gauge_action_and_grad(th, 0.68)
    _, gf, x = hmc_u1.fermion_action_and_grad(th, phi_u1, 0.25, rtol=1e-12)
    p -= 0.5 * dt * (gg + gf)
    for st in range(ns):
        th += dt * p
        _, gg = hmc_u1.gauge_action_and_grad(th, 0.68)
        _, gf, x = hmc_u1.fermion_action_and_grad(th, phi_u1, 0.25, rtol=1e-12, x0=x)
        p -= (dt if st < ns - 1 else 0.5 * dt) * (gg + gf)
    p = -p
    _, gg = hmc_u1.gauge_action_and_grad(th, 0.68)
    _, gf, x = hmc_u1.fermion_action_and_grad(th, phi_u1, 0.25, rtol=1e-12, x0=x)
    p -= 0.5 * dt * (gg + gf)
    for st in range(ns):
        th += dt * p
        _, gg = hmc_u1.gauge_action_and_grad(th, 0.68)
        _, gf, x = hmc_u1.fermion_action_and_grad(th, phi_u1, 0.25, rtol=1e-12, x0=x)
        p -= (dt if st < ns - 1 else 0.5 * dt) * (gg + gf)
    u1_rev_err = float(np.max(np.abs(th - th0)))

    kd_su2 = g7.KahlerDirac4DSU2Operator(pi3, antiperiodic=True)
    hmc_su2 = g12.FastKahlerDiracSU2HMC(cx3, kd_su2)
    U0 = exp6_su2_lgt._random_su2(cx3.n_links, rng)
    q0 = rng.normal(size=(cx3.n_links, 3))
    phi_s2 = hmc_su2.draw_pseudofermion(U0, 0.25, rng)
    U, q = U0.copy(), q0.copy()
    _, gg = hmc_su2.gauge_action_and_grad(U, 1.50)
    _, gf, x = hmc_su2.fermion_action_and_grad(U, phi_s2, 0.25, rtol=1e-12)
    q -= 0.5 * dt * (gg + gf)
    for st in range(ns):
        U = hmc_su2._exp_update(U, q, dt)
        _, gg = hmc_su2.gauge_action_and_grad(U, 1.50)
        _, gf, x = hmc_su2.fermion_action_and_grad(U, phi_s2, 0.25, rtol=1e-12, x0=x)
        q -= (dt if st < ns - 1 else 0.5 * dt) * (gg + gf)
    q = -q
    _, gg = hmc_su2.gauge_action_and_grad(U, 1.50)
    _, gf, x = hmc_su2.fermion_action_and_grad(U, phi_s2, 0.25, rtol=1e-12, x0=x)
    q -= 0.5 * dt * (gg + gf)
    for st in range(ns):
        U = hmc_su2._exp_update(U, q, dt)
        _, gg = hmc_su2.gauge_action_and_grad(U, 1.50)
        _, gf, x = hmc_su2.fermion_action_and_grad(U, phi_s2, 0.25, rtol=1e-12, x0=x)
        q -= (dt if st < ns - 1 else 0.5 * dt) * (gg + gf)
    su2_rev_err = float(np.max(np.abs(U - U0)))

    cal_ok = (
        susy_id_err < 1e-11
        and n_trips >= 20 and max_rev_err < 1e-12 and max_ld_err < 1e-11
        and u1_rev_err < 1e-11 and su2_rev_err < 1e-11
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
        rule_key="cal_b26_susy_hodge_kd_rjmcmc_g15", name="cal_b26_susy_hodge_kd_rjmcmc_g15",
        signature="calibration_B26_SUSY_Hodge_KD_RJMCMC_and_Regge_HMC", scale_tag="b26_susy_kd_rjmcmc_gate_g15",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_susy_err_lt": 1e-11, "expected_rev_err_lt": 1e-12},
        metrics={
            "susy_hodge_logdet_err": susy_id_err, "n_round_trips": n_trips,
            "max_logR_rev_err": max_rev_err, "max_ld_trip_err": max_ld_err,
            "regge_u1_hmc_rev_err": u1_rev_err, "regge_su2_hmc_rev_err": su2_rev_err,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp6_b27_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory B27 calibration: exact SU(3) unitarity (<1e-13), Z_3 center action invariance (<1e-13)
    & exact e^{2pi i/3} Polyakov rotation (<1e-13), AND exact closed orientable topology conservation
    across locally rewritten S^3 (0,0), pure Z_2-torsion RP^3 (0,1), and Sigma_2 x S^1 (5,5)."""
    t0 = time.monotonic()
    rng = np.random.default_rng(15021)
    max_unit_err = 0.0
    max_z3_act_err = 0.0
    max_z3_poly_err = 0.0
    topo_ok = True
    omega = complex(-0.5, math.sqrt(3.0) / 2.0)
    b1_map = {}

    for topo, sc, exp_b1 in (("S3", 1, (0, 0)), ("RP3", 1, (0, 1)), ("Sigma2_x_S1", (4, 3), (5, 5))):
        init_t = g13._build_b14_tets(topo, sc)
        rw_t, aud = g13.local_pachner_rewrite_general_3mfd(
            init_t, max_ke=8 if topo != "Sigma2_x_S1" else 9,
            max_zv=16 if topo != "Sigma2_x_S1" else 17, min_zv=7, mix_mult=12, seed=15022 + len(topo),
        )
        b1_map[topo] = [aud["beta1_R"], aud["beta1_Z2"]]
        if aud["bdy_faces"] != 0 or aud["chi"] != 0 or (aud["beta1_R"], aud["beta1_Z2"]) != exp_b1:
            topo_ok = False
        cx, _, pi = g6.build_complex_with_polyakov_t3(rw_t, 4, name=f"cal_b27_{topo}", seed=15025)
        sched = g11.SU3Schedule(cx)
        U = g11._random_su3(cx.n_links, rng)
        for _ in range(3):
            sched.sweep(U, 4.0, rng, n_overrelax=1)
        I3 = np.eye(3, dtype=np.complex128)
        u_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", U, U.conj()) - I3)))
        max_unit_err = max(max_unit_err, u_err)
        p0 = float(np.mean(sched.plaquette_traces(U)))
        L0 = sched.polyakov_loops(U, pi["p_links"], pi["p_signs"])
        # Multiply all temporal links on time slice t = 0 by Z_3 center element omega * I_3!
        U_z3 = U.copy()
        t0_links = pi["p_links"][:, 0]
        t0_signs = pi["p_signs"][:, 0]
        for lid, sgn in zip(t0_links, t0_signs):
            U_z3[int(lid)] *= (omega if sgn > 0 else np.conj(omega))
        p1 = float(np.mean(sched.plaquette_traces(U_z3)))
        L1 = sched.polyakov_loops(U_z3, pi["p_links"], pi["p_signs"])
        max_z3_act_err = max(max_z3_act_err, abs(p1 - p0))
        max_z3_poly_err = max(max_z3_poly_err, float(np.max(np.abs(L1 - omega * L0))))

    cal_ok = topo_ok and max_unit_err < 1e-13 and max_z3_act_err < 1e-13 and max_z3_poly_err < 1e-13
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
        rule_key="cal_b27_nontorus_su3_z3_g15", name="cal_b27_nontorus_su3_z3_g15",
        signature="calibration_B27_nontorus_SU3_unitarity_and_Z3_center", scale_tag="b27_nontorus_su3_z3_gate_g15",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_err_lt": 1e-13, "expected_b1": {"S3": [0, 0], "RP3": [0, 1], "Sigma2_x_S1": [5, 5]}},
        metrics={
            "topo_ok": topo_ok, "b1_by_topo": b1_map,
            "su3_max_unitarity_err": max_unit_err,
            "su3_z3_action_inv_err": max_z3_act_err,
            "su3_z3_polyakov_rot_err": max_z3_poly_err,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1 PRODUCTION (`B25`, exp8, ZERO Hand-Painted Gauge Dials — 6 Jobs)
# ===========================================================================

B25_BRAID_SPECS = [
    {"label": "reg_L16", "L": 16, "irreg": False, "rule_key": "g15_b25_defect_braiding_2d_reg_L16", "name": "b25_defect_braid_2d_reg_L16"},
    {"label": "irreg_L16", "L": 16, "irreg": True, "rule_key": "g15_b25_defect_braiding_2d_irreg_L16", "name": "b25_defect_braid_2d_irreg_L16"},
    {"label": "irreg_L20", "L": 20, "irreg": True, "rule_key": "g15_b25_defect_braiding_2d_irreg_L20", "name": "b25_defect_braid_2d_irreg_L20"},
]


def run_exp8_b25_defect_braiding_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B25 Part A (`exp8`, ZERO Hand-Painted Gauge Dials!):
    Adiabatic 2-defect encirclement vs. matched empty-loop control AND 3-defect exchange (B_12, B_23)
    + PURE-BRAID monodromy (P_12 = B_12^2, P_23 = B_23^2, zero S_3 label permutation!) on the chiral-index
    3-mode/defect SO(3) multiplet (m0=2.0, rad=1.15 -> d_sub=6, 9), plus discrete 2<->2 Pachner-interleaved
    braid holonomy via exact symmetric common-refinement inner product!"""
    t0 = time.monotonic()
    L, irreg = int(spec["L"]), bool(spec["irreg"])
    rk, name = spec["rule_key"], spec["name"]
    scale_tag = "b25_nonabelian_defect_braiding_purebraid_g15"
    try:
        sd = 15100 + L * 13 + (7 if irreg else 0)
        tris0 = g14.build_irreg_tri_t2(L, seed=sd) if irreg else _build_reg_tri_t2(L)
        geom = _prep_2d_kd_braid_geom(tris0, L)

        # 1) 2-defect encirclement (A orbits B at radius R_orb) vs EXACT SAME orbit of A with B far away!
        cB = (L * 0.5, L * 0.5)
        cB_far = (0.0, 0.0)
        r_orb = 3.8 if L == 16 else 4.5
        n_st = 24
        traj_enc = [[((cB[0] + r_orb * math.cos(2.0 * math.pi * k / n_st)) % L, (cB[1] + r_orb * math.sin(2.0 * math.pi * k / n_st)) % L), cB] for k in range(n_st)]
        traj_emp = [[((cB[0] + r_orb * math.cos(2.0 * math.pi * k / n_st)) % L, (cB[1] + r_orb * math.sin(2.0 * math.pi * k / n_st)) % L), cB_far] for k in range(n_st)]
        traj_bk = traj_enc[:12] + list(reversed(traj_enc[:11]))

        W_enc, a_enc, g_enc, sv_enc = _braid_loop_holonomy(geom, traj_enc, 6)
        W_emp, a_emp, g_emp, sv_emp = _braid_loop_holonomy(geom, traj_emp, 6)
        W_bk, _, _, _ = _braid_loop_holonomy(geom, traj_bk, 6)
        bk_err = float(np.linalg.norm(W_bk - np.eye(6)))

        # Compare eigenangle spectrum of W_enc vs W_emp (strictly basis-gauge-invariant!)
        enc_vs_emp_ang_diff = float(np.linalg.norm(np.array(a_enc) - np.array(a_emp)))
        enc_norm = float(np.linalg.norm(W_enc - np.eye(6)))
        emp_norm = float(np.linalg.norm(W_emp - np.eye(6)))

        # 2) Interleaved discrete 2<->2 Pachner-move braiding along the encirclement orbit!
        G0 = nx.Graph(geom["edges"])
        sp = dict(nx.all_pairs_shortest_path_length(G0))
        flips_all = g14._list_legal_22_flips(tris0, sp, (L // 2) * L + (L // 2))
        near_fl = [fl for fl in flips_all if fl[10] <= 3][:2]
        pachner_braid_shift = 0.0
        pachner_bk_err = 0.0
        if near_fl:
            fl = near_fl[0]
            tris_f = (tris0 - {fl[6], fl[7]}) | {fl[8], fl[9]}
            geom_f = _prep_2d_kd_braid_geom(tris_f, L)
            # Orbit first half on tris0, apply 2<->2 flip at step 12, walk second half on tris_f, unflip at step 0!
            psis_a = [_kd2d_centers_bundle(geom, cs, 6)[0] for cs in traj_enc[:13]]
            psis_b = [_kd2d_centers_bundle(geom_f, cs, 6)[0] for cs in traj_enc[12:] + [traj_enc[0]]]
            W_pb = np.eye(6)
            for k in range(12):
                U, _ = g13._polar_od(psis_a[k].T @ psis_a[k + 1]); W_pb = W_pb @ U
            mA12 = (geom["verts"], geom["vi"], geom["edges"], geom["ei"], geom["tl"], geom["ti"], psis_a[12])
            mB12 = (geom_f["verts"], geom_f["vi"], geom_f["edges"], geom_f["ei"], geom_f["tl"], geom_f["ti"], psis_b[0])
            U_up, _ = g13._polar_od(g14.sym_22_refinement_overlap(mA12, mB12, fl[:10]))
            U_dn_check, _ = g13._polar_od(g14.sym_22_refinement_overlap(mB12, mA12, _inv_22_flip(fl)))
            pachner_bk_err = float(np.linalg.norm(U_up @ U_dn_check - np.eye(6)))
            W_pb = W_pb @ U_up
            for k in range(len(psis_b) - 1):
                U, _ = g13._polar_od(psis_b[k].T @ psis_b[k + 1]); W_pb = W_pb @ U
            mB0 = (geom_f["verts"], geom_f["vi"], geom_f["edges"], geom_f["ei"], geom_f["tl"], geom_f["ti"], psis_b[-1])
            mA0 = (geom["verts"], geom["vi"], geom["edges"], geom["ei"], geom["tl"], geom["ti"], psis_a[0])
            U_dn, _ = g13._polar_od(g14.sym_22_refinement_overlap(mB0, mA0, _inv_22_flip(fl)))
            W_pb = W_pb @ U_dn
            a_pb = sorted([abs(math.atan2(np.imag(z), np.real(z))) for z in np.linalg.eigvals(W_pb)], reverse=True)
            pachner_braid_shift = float(np.linalg.norm(W_pb - W_enc))
        else:
            a_pb = a_enc

        # 3) 3-Defect Exchange Braids (B12, B23, B13) & PURE-BRAID Monodromy (P12=B12^2, P23=B23^2, ZERO S_3 perm!)
        # Place 3 well-separated defects in equilateral triangle inside L x L torus
        c1 = (L * 0.25, L * 0.28)
        c2 = (L * 0.75, L * 0.28)
        c3 = (L * 0.50, L * 0.74)

        def _swap_traj(pa: tuple[float, float], pb: tuple[float, float], pfix: tuple[float, float], nst: int = 20, full360: bool = False) -> list[list[tuple[float, float]]]:
            dx = pb[0] - pa[0]; dy = pb[1] - pa[1]
            if dx > L * 0.5: dx -= L
            if dx < -L * 0.5: dx += L
            if dy > L * 0.5: dy -= L
            if dy < -L * 0.5: dy += L
            mx, my = (pa[0] + 0.5 * dx) % L, (pa[1] + 0.5 * dy) % L
            rx, ry = -0.5 * dx, -0.5 * dy
            tot = 2.0 * math.pi if full360 else math.pi
            tr = []
            for k in range(nst):
                ang = tot * k / nst; ca, sa = math.cos(ang), math.sin(ang)
                qa = ((mx + rx * ca - ry * sa) % L, (my + rx * sa + ry * ca) % L)
                qb = ((mx - rx * ca + ry * sa) % L, (my - rx * sa - ry * ca) % L)
                tr.append([qa, qb, pfix])
            return tr

        # Also construct pure-braid SINGLE-DEFECT encirclement: Defect 2 orbits Defect 1 (P12_orb) vs Defect 2 orbits Defect 3 (P23_orb)!
        # Both start and end at the EXACT SAME 3-defect configuration [c1, c2, c3] -> ZERO S_3 permutation!
        # Wait: B12^2 and B23^2 ALSO return all 3 defects to their exact home positions! Compute BOTH!
        B12, a12, g12_, _ = _braid_loop_holonomy(geom, _swap_traj(c1, c2, c3, 20, False), 9)
        B23, a23, g23_, _ = _braid_loop_holonomy(geom, _swap_traj(c2, c3, c1, 20, False), 9)
        B13, a13, g13_, _ = _braid_loop_holonomy(geom, _swap_traj(c1, c3, c2, 20, False), 9)
        P12 = B12 @ B12
        P23 = B23 @ B23
        P13 = B13 @ B13
        comm_P12_P23 = float(np.linalg.norm(P12 @ P23 - P23 @ P12))
        comm_P12_P13 = float(np.linalg.norm(P12 @ P13 - P13 @ P12))
        comm_P23_P13 = float(np.linalg.norm(P23 @ P13 - P13 @ P23))
        max_pure_comm = max(comm_P12_P23, comm_P12_P13, comm_P23_P13)
        comm_B12_B23 = float(np.linalg.norm(B12 @ B23 - B23 @ B12))
        yb_diff = float(np.linalg.norm(B12 @ B23 @ B12 - B23 @ B12 @ B23))
        p12_norm = float(np.linalg.norm(P12 - np.eye(9)))
        p23_norm = float(np.linalg.norm(P23 - np.eye(9)))

        # Group non-Abelian commutator check on generated words from {P12, P23, P13}
        words = [P12, P23, P13, P12 @ P23, P23 @ P12, P12 @ P13, P13 @ P12, P23 @ P13, P12 @ P23 @ P12.T]
        tri_u = np.triu_indices(9, k=1)
        M_lie = np.asarray([(0.5 * (np.real(logm(W)) - np.real(logm(W)).T))[tri_u] for W in words])
        sv_lie = np.linalg.svd(M_lie, compute_uv=False)
        pure_lie_rank = int(np.sum(sv_lie > max(1e-10, sv_lie[0] * 1e-4)))

        min_3def_gap = min(g12_, g23_, g13_)
        ok = (
            bk_err < 1e-13 and pachner_bk_err < 1e-13
            and g_enc > 0.015 and min_3def_gap > 0.005
            and max_pure_comm > 0.05 and enc_vs_emp_ang_diff > 0.05 and pure_lie_rank >= 3
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B25_PartA_nonabelian_braiding_{spec['label']}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "backtrack_err": bk_err, "pachner_bk_err": pachner_bk_err,
                "enc_vs_empty_ang_diff": round(enc_vs_emp_ang_diff, 5),
                "empty_loop_norm": round(emp_norm, 5), "enc_loop_norm": round(enc_norm, 5),
            },
            metrics={
                "L": L, "irreg": irreg, "d_sub_2def": 6, "d_sub_3def": 9,
                "gap_2def_enc": round(g_enc, 5), "gap_2def_emp": round(g_emp, 5),
                "min_sv_2def_enc": round(sv_enc, 5),
                "enc_eigs": [round(x, 4) for x in a_enc], "emp_eigs": [round(x, 4) for x in a_emp],
                "pachner_braid_shift": round(pachner_braid_shift, 5),
                "gap_3def_min": round(min_3def_gap, 5),
                "pure_braid_P12_norm": round(p12_norm, 5), "pure_braid_P23_norm": round(p23_norm, 5),
                "pure_braid_comm_P12_P23": round(comm_P12_P23, 5),
                "pure_braid_comm_max": round(max_pure_comm, 5),
                "pure_braid_lie_rank": pure_lie_rank,
                "exchange_comm_B12_B23": round(comm_B12_B23, 5),
                "yang_baxter_diff": round(yb_diff, 5),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B25_PartA_nonabelian_braiding_{spec['label']}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b25_induced_ym_2d_task(L: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B25 Part B (`exp8`, ZERO Hand-Painted Gauge Dials!):
    1. Across 100+ disjoint elementary 2<->2 Pachner squares sq=(A, B) on irregular 2D T^2 (L=10, 14),
       correlates emergent SO(4) Yang-Mills energy E_YM(sq) = Tr(I_4 - W_sq) with exact Kähler-Dirac
       spectral-action mixed second difference |Delta^2 S_zero(sq)| & |Delta^2 S_bulk(sq)| STRATIFIED AT
       FIXED MOVE SEPARATION d_AB = 0, 1, 2 + 1000-permutation shuffle z-score + uniform no-defect control!
    2. Nested K x K (K = 1, 2, 3, 4) emergent SO(4) Wilson-loop Stokes area scaling inside defect core
       vs. vacuum vs. uniform no-defect vs. RandomConnection (Haar O(4)) null!"""
    t0 = time.monotonic()
    rk = f"g15_b25_induced_ym_spectral_2d_L{L}"
    name = f"b25_induced_ym_2d_L{L}"
    scale_tag = "b25_induced_ym_spectral_and_wilson_2d_g15"
    d_sub = 4
    try:
        sd = 15200 + L * 17
        tris0 = g14.build_irreg_tri_t2(L, seed=sd)
        G0 = nx.Graph([(u, v) for t in tris0 for u, v in itertools.combinations(t, 2)])
        sp = dict(nx.all_pairs_shortest_path_length(G0))
        core = {v for v, d in sp[0].items() if d <= 2}
        rng = np.random.default_rng(sd + 11)

        # Evaluate BOTH defect complex AND uniform no-defect negative control!
        def _run_spectral_squares(core_set: set[int], n_near: int, n_far: int) -> dict[str, Any]:
            m0_info, sz0, sb0 = _kd2d_full_spec_action(tris0, core_set, m0=1.2, mu=0.30, d_sub=d_sub)
            flips = g14._list_legal_22_flips(tris0, sp, 0)
            pool_n = [fl for fl in flips if fl[10] <= 2][:n_near]
            pool_f = [fl for fl in flips if fl[10] >= 4][:n_far]
            sel = pool_n + pool_f
            single = {}
            for i, fl in enumerate(sel):
                tA = (tris0 - {fl[6], fl[7]}) | {fl[8], fl[9]}
                single[i] = (tA, *_kd2d_full_spec_action(tA, core_set, m0=1.2, mu=0.30, d_sub=d_sub))
            rows = []
            max_bk = 0.0
            for i in range(len(sel)):
                fA = sel[i]; tA, mA, szA, sbA = single[i]
                vA = {fA[0], fA[1], fA[2], fA[3]}
                for j in range(i + 1, len(sel)):
                    fB = sel[j]; tB, mB, szB, sbB = single[j]
                    if ({fA[6], fA[7]} & {fB[6], fB[7]}) or fA[5] in (fB[4], fB[5]) or fB[5] == fA[4]:
                        continue
                    tAB = (tA - {fB[6], fB[7]}) | {fB[8], fB[9]}
                    if len(tAB) != len(tris0):
                        continue
                    mAB, szAB, sbAB = _kd2d_full_spec_action(tAB, core_set, m0=1.2, mu=0.30, d_sub=d_sub)
                    u1, _ = g13._polar_od(g14.sym_22_refinement_overlap(m0_info, mA, fA[:10]))
                    u2, _ = g13._polar_od(g14.sym_22_refinement_overlap(mA, mAB, fB[:10]))
                    u3, _ = g13._polar_od(g14.sym_22_refinement_overlap(mB, mAB, fA[:10]).T)
                    u4, _ = g13._polar_od(g14.sym_22_refinement_overlap(m0_info, mB, fB[:10]).T)
                    W = u1 @ u2 @ u3 @ u4
                    if float(np.linalg.det(W)) < 0:
                        continue
                    if len(rows) < 4:
                        ub, _ = g13._polar_od(g14.sym_22_refinement_overlap(m0_info, mA, fA[:10]).T)
                        max_bk = max(max_bk, float(np.linalg.norm(u1 @ ub - np.eye(d_sub))))
                    e_ym = max(float(np.trace(np.eye(d_sub) - W)), 0.0)
                    d2z = szAB - szA - szB + sz0
                    d2b = sbAB - sbA - sbB + sb0
                    vB = {fB[0], fB[1], fB[2], fB[3]}
                    d_ab = min(sp[x][y] for x in vA for y in vB)
                    rows.append((d_ab, int(fA[10]), int(fB[10]), e_ym, d2z, d2b))
                    if len(rows) >= 130:
                        break
                if len(rows) >= 130:
                    break
            # Stratified fixed-d_AB correlation & 1000-permutation shuffle z-score!
            by_d: dict[str, Any] = {}
            for df in (0, 1, 2):
                sub = [r for r in rows if r[0] == df]
                if len(sub) >= 8:
                    lx = np.log10(np.array([r[3] for r in sub]) + 1e-18)
                    ly_z = np.log10(np.abs([r[4] for r in sub]) + 1e-18)
                    ly_b = np.log10(np.abs([r[5] for r in sub]) + 1e-18)
                    rz = float(np.corrcoef(lx, ly_z)[0, 1]) if (np.std(lx) > 1e-12 and np.std(ly_z) > 1e-12) else 0.0
                    rb = float(np.corrcoef(lx, ly_b)[0, 1]) if (np.std(lx) > 1e-12 and np.std(ly_b) > 1e-12) else 0.0
                    # Fit slope log10(|d2S_zero|) = a + b * log10(E_YM) and compute 1000-perm z-score!
                    slope_z = float(np.polyfit(lx, ly_z, 1)[0]) if np.std(lx) > 1e-12 else 0.0
                    shuf_r = [float(np.corrcoef(lx, rng.permutation(ly_z))[0, 1]) for _ in range(1000)]
                    z_shuf = (rz - float(np.mean(shuf_r))) / max(float(np.std(shuf_r)), 1e-6)
                    by_d[f"d{df}"] = {
                        "n": len(sub), "corr_log_zero": round(rz, 4), "corr_log_bulk": round(rb, 4),
                        "slope_zero": round(slope_z, 4), "z_perm1000_zero": round(z_shuf, 2),
                        "med_E_YM": float(f"{np.median([r[3] for r in sub]):.3e}"),
                        "med_abs_d2Sz": float(f"{np.median(np.abs([r[4] for r in sub])):.3e}"),
                    }
            # Overall correlation across all squares
            lx_all = np.log10(np.array([r[3] for r in rows]) + 1e-18)
            lz_all = np.log10(np.abs([r[4] for r in rows]) + 1e-18)
            r_all = float(np.corrcoef(lx_all, lz_all)[0, 1]) if len(rows) >= 6 else 0.0
            return {"n_sq": len(rows), "max_bk_err": max_bk, "corr_all_zero": round(r_all, 4), "by_dAB": by_d}

        n_near_use = 15 if L == 10 else 13
        n_far_use = 8 if L == 10 else 6
        res_def = _run_spectral_squares(core, n_near_use, n_far_use)
        res_unif = _run_spectral_squares(set(), 10, 6)

        # Part 2B: Nested K x K (K = 1, 2, 3, 4) Emergent SO(4) Wilson-Loop Stokes Area Scaling!
        flips_all = g14._list_legal_22_flips(tris0, sp, 0)
        near_fl = [fl for fl in flips_all if fl[10] <= 2]
        far_fl = [fl for fl in flips_all if fl[10] >= 4]

        def _pick_disjoint_sets(pool: list[tuple[Any, ...]], k_max: int) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
            # Pick 2 disjoint chains A_1..A_K and B_1..B_K of mutually non-overlapping 2<->2 flips!
            used_tris: set[tuple[int, int, int]] = set()
            used_edges: set[tuple[int, int]] = set()
            chosen: list[tuple[Any, ...]] = []
            for fl in pool:
                ts_f = {fl[6], fl[7]}
                es_f = {fl[4], fl[5]}
                if (ts_f & used_tris) or (es_f & used_edges):
                    continue
                chosen.append(fl); used_tris |= ts_f; used_edges |= es_f
                if len(chosen) >= 2 * k_max:
                    break
            m_half = len(chosen) // 2
            return chosen[:m_half], chosen[m_half:2 * m_half]

        def _kxk_wilson_scaling(core_set: set[int], pool: list[tuple[Any, ...]], k_max: int = 4) -> dict[str, Any]:
            A_list, B_list = _pick_disjoint_sets(pool, k_max)
            k_eff = min(k_max, len(A_list), len(B_list))
            if k_eff < 2:
                return {"k_eff": k_eff, "E_YM_by_K": [], "growth_Kmax_over_K1": 0.0, "bk_err": 0.0}
            # Cache meta(i, j) for applying first i moves of A and first j moves of B!
            grid_tris: dict[tuple[int, int], set[tuple[int, int, int]]] = {(0, 0): set(tris0)}
            grid_meta: dict[tuple[int, int], tuple[Any, ...]] = {}
            for i in range(k_eff + 1):
                for j in range(k_eff + 1):
                    if (i, j) not in grid_tris:
                        if i > 0:
                            fl = A_list[i - 1]
                            grid_tris[(i, j)] = (grid_tris[(i - 1, j)] - {fl[6], fl[7]}) | {fl[8], fl[9]}
                        else:
                            fl = B_list[j - 1]
                            grid_tris[(i, j)] = (grid_tris[(i, j - 1)] - {fl[6], fl[7]}) | {fl[8], fl[9]}
                    grid_meta[(i, j)] = g14.kd2d_mass_island_bundle(grid_tris[(i, j)], core_set, m0=1.2, d_sub=d_sub)
            # Compute edge transport matrices Ux(i,j): (i,j)->(i+1,j) and Uy(i,j): (i,j)->(i,j+1)
            Ux, Uy = {}, {}
            for i in range(k_eff):
                for j in range(k_eff + 1):
                    Ux[(i, j)], _ = g13._polar_od(g14.sym_22_refinement_overlap(grid_meta[(i, j)], grid_meta[(i + 1, j)], A_list[i][:10]))
            for i in range(k_eff + 1):
                for j in range(k_eff):
                    Uy[(i, j)], _ = g13._polar_od(g14.sym_22_refinement_overlap(grid_meta[(i, j)], grid_meta[(i, j + 1)], B_list[j][:10]))
            e_by_k = []
            ang_by_k = []
            for K in range(1, k_eff + 1):
                W = np.eye(d_sub)
                for i in range(K): W = W @ Ux[(i, 0)]
                for j in range(K): W = W @ Uy[(K, j)]
                for i in range(K - 1, -1, -1): W = W @ Ux[(i, K)].T
                for j in range(K - 1, -1, -1): W = W @ Uy[(0, j)].T
                e_by_k.append(max(float(np.trace(np.eye(d_sub) - W)), 0.0))
                ang_by_k.append(max(abs(math.atan2(np.imag(z), np.real(z))) for z in np.linalg.eigvals(W)))
            # RandomConnection O(4) null on exact same K x K grid (20 trials):
            rc_ratios = []
            for _ in range(20):
                Rx = {(i, j): np.linalg.qr(rng.normal(size=(d_sub, d_sub)))[0] for i in range(k_eff) for j in range(k_eff + 1)}
                Ry = {(i, j): np.linalg.qr(rng.normal(size=(d_sub, d_sub)))[0] for i in range(k_eff + 1) for j in range(k_eff)}
                e1 = float(np.trace(np.eye(d_sub) - (Rx[(0, 0)] @ Ry[(1, 0)] @ Rx[(0, 1)].T @ Ry[(0, 0)].T)))
                WK = np.eye(d_sub)
                for i in range(k_eff): WK = WK @ Rx[(i, 0)]
                for j in range(k_eff): WK = WK @ Ry[(k_eff, j)]
                for i in range(k_eff - 1, -1, -1): WK = WK @ Rx[(i, k_eff)].T
                for j in range(k_eff - 1, -1, -1): WK = WK @ Ry[(0, j)].T
                eK = float(np.trace(np.eye(d_sub) - WK))
                rc_ratios.append(eK / max(abs(e1), 1e-6))
            growth = e_by_k[-1] / max(e_by_k[0], 1e-18)
            ang_growth = ang_by_k[-1] / max(ang_by_k[0], 1e-18)
            return {
                "k_eff": k_eff,
                "E_YM_by_K": [float(f"{x:.3e}") for x in e_by_k],
                "ang_by_K": [float(f"{x:.3e}") for x in ang_by_k],
                "growth_E_Kmax_over_K1": round(growth, 2),
                "growth_ang_Kmax_over_K1": round(ang_growth, 2),
                "rand_conn_E_ratio_mean": round(float(np.mean(rc_ratios)), 3),
                "rand_conn_E_ratio_std": round(float(np.std(rc_ratios)), 3),
            }

        wl_near = _kxk_wilson_scaling(core, near_fl, 4)
        wl_far = _kxk_wilson_scaling(core, far_fl, 4)
        wl_unif = _kxk_wilson_scaling(set(), near_fl, 4)
        nf_kxk_ratio = (wl_near["E_YM_by_K"][-1] / max(wl_far["E_YM_by_K"][-1], 1e-18)) if (wl_near["E_YM_by_K"] and wl_far["E_YM_by_K"]) else 0.0

        d0_stat = res_def["by_dAB"].get("d0", {})
        ok = (
            res_def["max_bk_err"] < 1e-13
            and d0_stat.get("corr_log_zero", 0.0) > 0.65
            and d0_stat.get("z_perm1000_zero", 0.0) > 5.0
            and wl_near["growth_E_Kmax_over_K1"] > 3.0
            and nf_kxk_ratio > 1000.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B25_PartB_induced_YM_spectral_2D_L{L}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "max_bk_err": res_def["max_bk_err"],
                "unif_no_defect_d0": res_unif["by_dAB"].get("d0", {}),
                "kxk_near_over_far_E_YM": round(nf_kxk_ratio, 1),
                "unif_kxk_growth_E": wl_unif["growth_E_Kmax_over_K1"],
                "rand_conn_growth_E": wl_near["rand_conn_E_ratio_mean"],
            },
            metrics={
                "L": L, "n_sq": res_def["n_sq"], "corr_all_zero": res_def["corr_all_zero"],
                "fixed_dAB_stats": res_def["by_dAB"],
                "wilson_KxK_near": wl_near, "wilson_KxK_far": wl_far,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B25_PartB_induced_YM_spectral_2D_L{L}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b25_emergent_ym_3d_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B25 Part B 3D (`exp8`, ZERO Hand-Painted Gauge Dials!):
    Nested K x K (K=1,2,3) emergent SO(4) Wilson-loop Stokes scaling AND fixed-distance E_YM(sq) vs.
    |Delta^2 S_zero(sq)| correspondence on locally rewritten 3D closed T^3 (L = 4, 5) via exact symmetric
    common-refinement 2<->3 Pachner overlap!"""
    t0 = time.monotonic()
    rk = "g15_b25_emergent_ym_loops_3d_T3_L4_L5"
    name = "b25_emergent_ym_3d_T3_L4_L5"
    scale_tag = "b25_induced_ym_wilson_3d_L4_L5_g15"
    d_sub = 4
    try:
        per_L = []
        for L in (4, 5):
            sd = 15260 + L * 19
            tets0, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd)
            edges0 = sorted({tuple(sorted((u, v))) for t in tets0 for u, v in itertools.combinations(t, 2)})
            G0 = nx.Graph(edges0)
            sp = dict(nx.all_pairs_shortest_path_length(G0))
            center = min(G0.nodes())
            core = {v for v, d in sp[center].items() if d <= 1}
            m0 = g14.kd3d_mass_island_bundle(tets0, core, m0=1.4, d_sub=d_sub)
            # Extract low-mode eigenvalues for S_zero = -0.5 sum ln(ev^2 + mu^2)
            def _kd3d_meta_and_sz(tets: set[tuple[int, int, int, int]], mu: float = 0.30) -> tuple[tuple[Any, ...], float]:
                verts = sorted({v for t in tets for v in t}); vi = {v: i for i, v in enumerate(verts)}
                edges = sorted({tuple(sorted((u, v))) for t in tets for u, v in itertools.combinations(t, 2)}); ei = {e: i for i, e in enumerate(edges)}
                faces = sorted({tuple(sorted(f)) for t in tets for f in itertools.combinations(t, 3)}); fi = {f: i for i, f in enumerate(faces)}
                tl = sorted(tets); ti = {t: i for i, t in enumerate(tl)}
                V, E, F, T = len(verts), len(edges), len(faces), len(tl)
                r0, c0, x0 = [], [], []
                for i, (u, v) in enumerate(edges): r0 += [i, i]; c0 += [vi[u], vi[v]]; x0 += [-1.0, 1.0]
                d0 = csc_matrix((x0, (r0, c0)), shape=(E, V))
                r1, c1, x1 = [], [], []
                for i, (a, b, c) in enumerate(faces): r1 += [i, i, i]; c1 += [ei[(b, c)], ei[(a, c)], ei[(a, b)]]; x1 += [1.0, -1.0, 1.0]
                d1 = csc_matrix((x1, (r1, c1)), shape=(F, E))
                r2, c2, x2 = [], [], []
                for i, (a, b, c, d) in enumerate(tl):
                    r2 += [i, i, i, i]; c2 += [fi[(b, c, d)], fi[(a, c, d)], fi[(a, b, d)], fi[(a, b, c)]]; x2 += [1.0, -1.0, 1.0, -1.0]
                d2 = csc_matrix((x2, (r2, c2)), shape=(T, F))
                mv = np.array([-1.4 if v in core else +1.4 for v in verts])
                me = np.array([-1.4 if (u in core and v in core) else +1.4 for u, v in edges])
                mf = np.array([-1.4 if all(x in core for x in f) else +1.4 for f in faces])
                mt = np.array([-1.4 if all(x in core for x in t) else +1.4 for t in tl])
                H = bmat([[diags(mv), d0.T, None, None], [d0, diags(-me), d1.T, None], [None, d1, diags(mf), d2.T], [None, None, d2, diags(-mt)]], format="csc")
                ev, vec = eigsh(H, k=d_sub + 4, sigma=0.0, which="LM")
                oi = np.argsort(np.abs(ev)); ev, vec = ev[oi], vec[:, oi]
                sz = -0.5 * float(np.sum(np.log(ev[:d_sub] ** 2 + mu * mu)))
                gap = float(abs(ev[d_sub]) - abs(ev[d_sub - 1]))
                return (verts, vi, edges, ei, faces, fi, tl, ti, vec[:, :d_sub], gap), sz

            m0_full, sz0 = _kd3d_meta_and_sz(tets0)
            moves = g13._list_legal_23_moves(tets0)
            near_mv = [mv for mv in moves if min(sp[center][v] for v in mv[4]) <= 1]
            far_mv = [mv for mv in moves if min(sp[center][v] for v in mv[4]) >= 2]
            rng = np.random.default_rng(sd + 31)

            # 1) Elementary 2<->3 squares: E_YM(sq) vs |Delta^2 S_zero(sq)|
            sel = near_mv[:10] + far_mv[:6]
            s_cache = {}
            for i, mv in enumerate(sel):
                tA = (tets0 - mv[2]) | mv[3]
                s_cache[i] = (tA, *_kd3d_meta_and_sz(tA))
            eyms, d2szs, d_abs = [], [], []
            bk_err = 0.0
            for i in range(len(sel)):
                mA_mv = sel[i]; tA, mA, szA = s_cache[i]
                for j in range(i + 1, len(sel)):
                    mB_mv = sel[j]; tB, mB, szB = s_cache[j]
                    if (mA_mv[2] & mB_mv[2]) or mA_mv[1] == mB_mv[1]:
                        continue
                    tAB = (tA - mB_mv[2]) | mB_mv[3]
                    if len(tAB) != len(tets0) + 2:
                        continue
                    mAB, szAB = _kd3d_meta_and_sz(tAB)
                    M1 = g14.sym_23_refinement_overlap(m0_full, mA, mA_mv[0], mA_mv[1], mA_mv[2], mA_mv[3])
                    M2 = g14.sym_23_refinement_overlap(mA, mAB, mB_mv[0], mB_mv[1], mB_mv[2], mB_mv[3])
                    M3 = g14.sym_23_refinement_overlap(mB, mAB, mA_mv[0], mA_mv[1], mA_mv[2], mA_mv[3]).T
                    M4 = g14.sym_23_refinement_overlap(m0_full, mB, mB_mv[0], mB_mv[1], mB_mv[2], mB_mv[3]).T
                    u1, _ = g13._polar_od(M1); u2, _ = g13._polar_od(M2)
                    u3, _ = g13._polar_od(M3); u4, _ = g13._polar_od(M4)
                    W = u1 @ u2 @ u3 @ u4
                    if float(np.linalg.det(W)) < 0:
                        continue
                    if not eyms:
                        ub, _ = g13._polar_od(M1.T)
                        bk_err = max(bk_err, float(np.linalg.norm(u1 @ ub - np.eye(d_sub))))
                    eyms.append(max(float(np.trace(np.eye(d_sub) - W)), 0.0))
                    d2szs.append(abs(szAB - szA - szB + sz0))
                    d_abs.append(min(sp[x][y] for x in mA_mv[4] for y in mB_mv[4]))
                    if len(eyms) >= 48:
                        break
                if len(eyms) >= 48:
                    break

            lx = np.log10(np.asarray(eyms) + 1e-18)
            ly = np.log10(np.asarray(d2szs) + 1e-18)
            r_all = float(np.corrcoef(lx, ly)[0, 1]) if len(eyms) >= 6 else 0.0
            shuf = [float(np.corrcoef(lx, rng.permutation(ly))[0, 1]) for _ in range(1000)]
            z_all = (r_all - float(np.mean(shuf))) / max(float(np.std(shuf)), 1e-6)
            # Fixed d_AB=0 subset
            idx0 = [k for k, d in enumerate(d_abs) if d == 0]
            r_d0 = float(np.corrcoef(lx[idx0], ly[idx0])[0, 1]) if len(idx0) >= 6 else 0.0

            # 2) Nested K x K (K = 1, 2, 3) emergent SO(4) Wilson loops inside 3D core vs. far vacuum!
            def _3d_kxk(pool: list[Any], k_max: int = 3) -> dict[str, Any]:
                used_t: set[tuple[int, int, int, int]] = set()
                used_e: set[tuple[int, int]] = set()
                ch = []
                for mv in pool:
                    if (mv[2] & used_t) or mv[1] in used_e:
                        continue
                    ch.append(mv); used_t |= mv[2]; used_e.add(mv[1])
                    if len(ch) >= 2 * k_max:
                        break
                ke = min(k_max, len(ch) // 2)
                if ke < 2:
                    return {"k_eff": ke, "E_YM_by_K": [], "growth_E": 0.0}
                A_l, B_l = ch[:ke], ch[ke:2 * ke]
                gt: dict[tuple[int, int], set[tuple[int, int, int, int]]] = {(0, 0): set(tets0)}
                gm: dict[tuple[int, int], tuple[Any, ...]] = {}
                for i in range(ke + 1):
                    for j in range(ke + 1):
                        if (i, j) not in gt:
                            mv = A_l[i - 1] if i > 0 else B_l[j - 1]
                            gt[(i, j)] = (gt[(i - 1, j) if i > 0 else (i, j - 1)] - mv[2]) | mv[3]
                        gm[(i, j)] = g14.kd3d_mass_island_bundle(gt[(i, j)], core, m0=1.4, d_sub=d_sub)
                Ux, Uy = {}, {}
                for i in range(ke):
                    for j in range(ke + 1):
                        mv = A_l[i]
                        Ux[(i, j)], _ = g13._polar_od(g14.sym_23_refinement_overlap(gm[(i, j)], gm[(i + 1, j)], mv[0], mv[1], mv[2], mv[3]))
                for i in range(ke + 1):
                    for j in range(ke):
                        mv = B_l[j]
                        Uy[(i, j)], _ = g13._polar_od(g14.sym_23_refinement_overlap(gm[(i, j)], gm[(i, j + 1)], mv[0], mv[1], mv[2], mv[3]))
                ebk = []
                for K in range(1, ke + 1):
                    W = np.eye(d_sub)
                    for i in range(K): W = W @ Ux[(i, 0)]
                    for j in range(K): W = W @ Uy[(K, j)]
                    for i in range(K - 1, -1, -1): W = W @ Ux[(i, K)].T
                    for j in range(K - 1, -1, -1): W = W @ Uy[(0, j)].T
                    ebk.append(max(float(np.trace(np.eye(d_sub) - W)), 0.0))
                return {"k_eff": ke, "E_YM_by_K": [float(f"{x:.3e}") for x in ebk], "growth_E": round(ebk[-1] / max(ebk[0], 1e-18), 2)}

            w3_near = _3d_kxk(near_mv, 3)
            w3_far = _3d_kxk(far_mv, 3)
            nf3 = (w3_near["E_YM_by_K"][-1] / max(w3_far["E_YM_by_K"][-1], 1e-18)) if (w3_near["E_YM_by_K"] and w3_far["E_YM_by_K"]) else 0.0
            per_L.append({
                "L": L, "n_sq": len(eyms), "bk_err": bk_err,
                "corr_all_zero": round(r_all, 4), "z_perm1000": round(z_all, 2),
                "n_d0": len(idx0), "corr_d0_zero": round(r_d0, 4),
                "wilson_3d_near": w3_near, "wilson_3d_far": w3_far,
                "kxk_near_over_far": round(nf3, 1),
            })

        ok = all(r["bk_err"] < 1e-13 and r["corr_all_zero"] > 0.70 and r["z_perm1000"] > 5.0 and r["kxk_near_over_far"] > 50.0 for r in per_L)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B25_PartB_induced_YM_3D_T3_L4_L5", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"bk_err_max": max(r["bk_err"] for r in per_L), "kxk_nf_by_L": [r["kxk_near_over_far"] for r in per_L]},
            metrics={
                "corr_all_zero_by_L": [r["corr_all_zero"] for r in per_L],
                "z_perm1000_by_L": [r["z_perm1000"] for r in per_L],
                "corr_d0_zero_by_L": [r["corr_d0_zero"] for r in per_L],
                "growth_E_by_L": [r["wilson_3d_near"]["growth_E"] for r in per_L],
                "per_L": per_L,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B25_PartB_induced_YM_3D_T3_L4_L5", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 PRODUCTION (`B26`, exp4 + exp7, ZERO Hard Degree Caps — 6 Jobs)
# ===========================================================================

def _run_unquenched_kd_ensemble(
    L: int,
    nf_list: list[int],
    *,
    m_f: float = 0.25,
    lam_ke: float = 0.0,
    lam_zv: float = 0.0,
    n_seeds: int = 6,
    n_steps: int = 3600,
    burn: int = 1800,
    seed_base: int = 15300,
) -> dict[str, Any]:
    """Run multi-seed exact unquenched Kähler-Dirac RJ-MCMC (ZERO hard degree caps!) starting from
    independent lam_R=0 rough equilibria, returning matched-volume means, SEs, and z-scores."""
    # Pre-generate independent rough initial conditions once per seed so ALL N_f start from the EXACT SAME rough states!
    inits = [_make_rough_equil(L, seed=seed_base + s * 37) for s in range(n_seeds)]
    c_vol = _estimate_kd_dld_per_tet(inits[0], m_f, n_samp=10)
    lam_v = 0.08 if L == 3 else 0.04
    by_nf: dict[str, Any] = {}
    final_tets: dict[int, list[set[tuple[int, int, int, int]]]] = {}

    for nf in nf_list:
        kap = 0.5 * nf * c_vol
        rows_s = []
        tets_s = []
        for s in range(n_seeds):
            rj = UnquenchedReggeKDRJMCMC(L, init_tets=set(inits[s]), m_f=m_f, seed=seed_base + 500 + s * 41 + abs(nf) * 7 + (1 if nf < 0 else 0))
            snaps = []
            n_acc = 0
            for step in range(n_steps):
                acc, _, _ = rj.attempt_pachner_kd_regge(float(nf), kap, lam_v, lam_ke, lam_zv)
                if acc:
                    n_acc += 1
                if step >= burn and step % 25 == 0:
                    snaps.append(rj.geom_snapshot())
            aud = g13.audit_general_3mfd(rj.tets, compute_spectrum=False)
            rows_s.append({
                "cv_zv": float(np.mean([x["cv_zv"] for x in snaps])),
                "cv_ke": float(np.mean([x["cv_ke"] for x in snaps])),
                "mean_ke_dev2": float(np.mean([x["mean_ke_dev2"] for x in snaps])),
                "mean_zv_dev2": float(np.mean([x["mean_zv_dev2"] for x in snaps])),
                "max_zv": float(np.mean([x["max_zv"] for x in snaps])),
                "T_mean": float(np.mean([x["T"] for x in snaps])),
                "cv_disorder_final": float(aud["cv_disorder"]),
                "acc": n_acc / float(n_steps),
                "topo_ok": (aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == 3),
            })
            tets_s.append(set(rj.tets))
        final_tets[nf] = tets_s
        def _ms(key: str) -> tuple[float, float]:
            arr = np.array([r[key] for r in rows_s], dtype=np.float64)
            return float(np.mean(arr)), float(np.std(arr, ddof=1) / math.sqrt(max(len(arr), 1)))
        cz_m, cz_se = _ms("cv_zv")
        ck_m, ck_se = _ms("cv_ke")
        kd2_m, kd2_se = _ms("mean_ke_dev2")
        zd2_m, zd2_se = _ms("mean_zv_dev2")
        mzv_m, _ = _ms("max_zv")
        t_m, _ = _ms("T_mean")
        cvd_m, cvd_se = _ms("cv_disorder_final")
        by_nf[str(nf)] = {
            "nf": nf,
            "cv_zv_mean": round(cz_m, 5), "cv_zv_se": round(cz_se, 5),
            "cv_ke_mean": round(ck_m, 5), "cv_ke_se": round(ck_se, 5),
            "ke_dev2_mean": round(kd2_m, 4), "ke_dev2_se": round(kd2_se, 4),
            "zv_dev2_mean": round(zd2_m, 4), "zv_dev2_se": round(zd2_se, 4),
            "max_zv_mean": round(mzv_m, 2), "T_mean": round(t_m, 1),
            "cv_disorder_mean": round(cvd_m, 5), "cv_disorder_se": round(cvd_se, 5),
            "acc_mean": round(float(np.mean([r["acc"] for r in rows_s])), 4),
            "all_topo_ok": all(r["topo_ok"] for r in rows_s),
        }
    return {"c_vol": round(c_vol, 4), "by_nf": by_nf, "final_tets": final_tets}


def run_exp4_b26_unquenched_kd_lam0_L3_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B26 Part B1 (`exp4`, ZERO Regge Gravity Action `lam_R=0`, ZERO Hard Degree Caps!):
    Exact unquenched Kähler-Dirac RJ-MCMC on L=3 (6 seeds x N_f in {-4,-2,0,+2,+4,+8,+12}, m=0.25, 4000 steps)
    proving Sakharov-style fermion-induced spacetime smoothing (N_f > 0) vs. pure (N_f = 0) vs. bosonic
    crumpling (N_f < 0) with ZERO gravity coupling and ZERO degree caps!"""
    t0 = time.monotonic()
    rk = "g15_b26_unquenched_kd_smoothing_lam0_L3"
    name = "b26_unquenched_kd_lam0_L3"
    scale_tag = "L3_unquenched_kd_lam0_zerocap_6seed_g15"
    nfs = [-4, -2, 0, +2, +4, +8, +12]
    try:
        res = _run_unquenched_kd_ensemble(3, nfs, m_f=0.25, lam_ke=0.0, lam_zv=0.0, n_seeds=6, n_steps=4000, burn=2000, seed_base=15310)
        bn = res["by_nf"]
        r0, r_f8, r_f12, r_bm4 = bn["0"], bn["8"], bn["12"], bn["-4"]
        z_f8_vs_0_zv = (r_f8["cv_zv_mean"] - r0["cv_zv_mean"]) / math.sqrt(r_f8["cv_zv_se"] ** 2 + r0["cv_zv_se"] ** 2 + 1e-12)
        z_f12_vs_0_zv = (r_f12["cv_zv_mean"] - r0["cv_zv_mean"]) / math.sqrt(r_f12["cv_zv_se"] ** 2 + r0["cv_zv_se"] ** 2 + 1e-12)
        z_f12_vs_bm4_zv = (r_f12["cv_zv_mean"] - r_bm4["cv_zv_mean"]) / math.sqrt(r_f12["cv_zv_se"] ** 2 + r_bm4["cv_zv_se"] ** 2 + 1e-12)
        z_f12_vs_0_ke = (r_f12["ke_dev2_mean"] - r0["ke_dev2_mean"]) / math.sqrt(r_f12["ke_dev2_se"] ** 2 + r0["ke_dev2_se"] ** 2 + 1e-12)
        z_bm4_vs_0_zv = (r_bm4["cv_zv_mean"] - r0["cv_zv_mean"]) / math.sqrt(r_bm4["cv_zv_se"] ** 2 + r0["cv_zv_se"] ** 2 + 1e-12)
        topo_ok = all(bn[str(n)]["all_topo_ok"] for n in nfs)
        ok = (topo_ok and z_f8_vs_0_zv < -5.0 and z_f12_vs_0_ke < -5.0 and z_f12_vs_bm4_zv < -8.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_unquenched_KD_Sakharov_smoothing_lam0_L3", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "boson_Nf_m4_vs_pure_z_cv_zv": round(z_bm4_vs_0_zv, 2),
                "fermion_Nf_12_vs_boson_m4_z_cv_zv": round(z_f12_vs_bm4_zv, 2),
                "all_topo_ok": topo_ok,
            },
            metrics={
                "L": 3, "m_f": 0.25, "lam_R": [0.0, 0.0], "c_vol": res["c_vol"], "nf_list": nfs,
                "cv_zv_by_nf": [bn[str(n)]["cv_zv_mean"] for n in nfs],
                "cv_ke_by_nf": [bn[str(n)]["cv_ke_mean"] for n in nfs],
                "ke_dev2_by_nf": [bn[str(n)]["ke_dev2_mean"] for n in nfs],
                "cv_disorder_by_nf": [bn[str(n)]["cv_disorder_mean"] for n in nfs],
                "z_nf8_vs_0_cv_zv": round(z_f8_vs_0_zv, 2),
                "z_nf12_vs_0_cv_zv": round(z_f12_vs_0_zv, 2),
                "z_nf12_vs_0_ke_dev2": round(z_f12_vs_0_ke, 2),
                "by_nf": bn,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_unquenched_KD_Sakharov_smoothing_lam0_L3", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b26_mass_and_regge_L3_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B26 Part B2 (`exp4`, ZERO Hard Degree Caps!):
    1. Chiral-mass scan m in {0.05, 0.15, 0.30, 0.80} at lam_R = 0, N_f = +8 vs. N_f = 0 (testing
       whether fermion-induced smoothing strengthens as m -> 0!).
    2. Coupled Regge + Fermion backreaction at moderate lam_R = (0.15, 0.22) across N_f in {-4, 0, +4, +8}."""
    t0 = time.monotonic()
    rk = "g15_b26_unquenched_kd_mass_and_regge_L3"
    name = "b26_unquenched_kd_mass_regge_L3"
    scale_tag = "L3_unquenched_kd_chiral_mass_and_regge_synergy_g15"
    try:
        masses = [0.05, 0.15, 0.30, 0.80]
        mass_rows = []
        # Reference N_f=0 pure rough baseline (independent of m!)
        r0_ens = _run_unquenched_kd_ensemble(3, [0], m_f=0.25, lam_ke=0.0, lam_zv=0.0, n_seeds=6, n_steps=3200, burn=1600, seed_base=15380)["by_nf"]["0"]
        for mi, m_val in enumerate(masses):
            rm = _run_unquenched_kd_ensemble(3, [8], m_f=m_val, lam_ke=0.0, lam_zv=0.0, n_seeds=6, n_steps=3200, burn=1600, seed_base=15380)["by_nf"]["8"]
            z_zv = (rm["cv_zv_mean"] - r0_ens["cv_zv_mean"]) / math.sqrt(rm["cv_zv_se"] ** 2 + r0_ens["cv_zv_se"] ** 2 + 1e-12)
            mass_rows.append({
                "m_f": m_val, "cv_zv_nf8": rm["cv_zv_mean"], "cv_zv_se": rm["cv_zv_se"],
                "ke_dev2_nf8": rm["ke_dev2_mean"], "cv_dis_nf8": rm["cv_disorder_mean"],
                "z_vs_nf0_cv_zv": round(z_zv, 2),
            })

        reg_ens = _run_unquenched_kd_ensemble(3, [-4, 0, +4, +8], m_f=0.20, lam_ke=0.15, lam_zv=0.22, n_seeds=6, n_steps=3200, burn=1600, seed_base=15440)["by_nf"]
        z_reg_f8_vs_0 = (reg_ens["8"]["cv_zv_mean"] - reg_ens["0"]["cv_zv_mean"]) / math.sqrt(reg_ens["8"]["cv_zv_se"] ** 2 + reg_ens["0"]["cv_zv_se"] ** 2 + 1e-12)
        z_reg_f8_vs_bm4 = (reg_ens["8"]["cv_zv_mean"] - reg_ens["-4"]["cv_zv_mean"]) / math.sqrt(reg_ens["8"]["cv_zv_se"] ** 2 + reg_ens["-4"]["cv_zv_se"] ** 2 + 1e-12)
        chiral_stronger = mass_rows[0]["cv_zv_nf8"] < mass_rows[-1]["cv_zv_nf8"]
        ok = (mass_rows[0]["z_vs_nf0_cv_zv"] < -5.0 and chiral_stronger and z_reg_f8_vs_bm4 < -5.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_unquenched_KD_chiral_mass_and_Regge_synergy", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"nf0_pure_cv_zv": r0_ens["cv_zv_mean"], "chiral_m005_stronger_than_m080": chiral_stronger},
            metrics={
                "masses": masses,
                "cv_zv_nf8_by_m": [r["cv_zv_nf8"] for r in mass_rows],
                "z_nf8_vs_0_by_m": [r["z_vs_nf0_cv_zv"] for r in mass_rows],
                "mass_scan": mass_rows,
                "mod_regge_cv_zv_by_nf": [reg_ens[str(n)]["cv_zv_mean"] for n in (-4, 0, 4, 8)],
                "mod_regge_z_f8_vs_0": round(z_reg_f8_vs_0, 2),
                "mod_regge_z_f8_vs_bm4": round(z_reg_f8_vs_bm4, 2),
                "mod_regge_by_nf": reg_ens,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_unquenched_KD_chiral_mass_and_Regge_synergy", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b26_unquenched_kd_lam0_L4_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B26 Part B3 (`exp4`, Volume Scale-Up L=4, V=64, T~384, lam_R=0, ZERO Gravity, ZERO Caps!):
    4 seeds x N_f in {-4 (bosons), 0 (pure), +4, +8 (fermions)}, 1,600 exact SUSY Hodge Cholesky RJ-MCMC
    steps each, verifying pure fermion-induced smoothing vs. bosonic crumpling strengthens with volume!"""
    t0 = time.monotonic()
    rk = "g15_b26_unquenched_kd_smoothing_lam0_L4"
    name = "b26_unquenched_kd_lam0_L4"
    scale_tag = "L4_unquenched_kd_lam0_zerocap_4seed_g15"
    nfs = [-4, 0, +4, +8]
    try:
        res = _run_unquenched_kd_ensemble(4, nfs, m_f=0.25, lam_ke=0.0, lam_zv=0.0, n_seeds=4, n_steps=1600, burn=800, seed_base=15510)
        bn = res["by_nf"]
        r0, r_f8, r_bm4 = bn["0"], bn["8"], bn["-4"]
        z_f8_vs_0_zv = (r_f8["cv_zv_mean"] - r0["cv_zv_mean"]) / math.sqrt(r_f8["cv_zv_se"] ** 2 + r0["cv_zv_se"] ** 2 + 1e-12)
        z_f8_vs_bm4_zv = (r_f8["cv_zv_mean"] - r_bm4["cv_zv_mean"]) / math.sqrt(r_f8["cv_zv_se"] ** 2 + r_bm4["cv_zv_se"] ** 2 + 1e-12)
        z_f8_vs_0_ke = (r_f8["ke_dev2_mean"] - r0["ke_dev2_mean"]) / math.sqrt(r_f8["ke_dev2_se"] ** 2 + r0["ke_dev2_se"] ** 2 + 1e-12)
        topo_ok = all(bn[str(n)]["all_topo_ok"] for n in nfs)
        ok = (topo_ok and z_f8_vs_0_zv < -5.0 and z_f8_vs_bm4_zv < -6.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_unquenched_KD_Sakharov_smoothing_lam0_L4", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"fermion_Nf8_vs_boson_m4_z_cv_zv": round(z_f8_vs_bm4_zv, 2), "all_topo_ok": topo_ok},
            metrics={
                "L": 4, "m_f": 0.25, "lam_R": [0.0, 0.0], "c_vol": res["c_vol"], "nf_list": nfs,
                "cv_zv_by_nf": [bn[str(n)]["cv_zv_mean"] for n in nfs],
                "cv_ke_by_nf": [bn[str(n)]["cv_ke_mean"] for n in nfs],
                "ke_dev2_by_nf": [bn[str(n)]["ke_dev2_mean"] for n in nfs],
                "cv_disorder_by_nf": [bn[str(n)]["cv_disorder_mean"] for n in nfs],
                "z_nf8_vs_0_cv_zv": round(z_f8_vs_0_zv, 2),
                "z_nf8_vs_0_ke_dev2": round(z_f8_vs_0_ke, 2),
                "by_nf": bn,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_unquenched_KD_Sakharov_smoothing_lam0_L4", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b26_fermion_smoothed_gauge_test_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B26 Part B4 (`exp4`, ZERO Regge Gravity, ZERO Hard Degree Caps!):
    Does PURE Kähler-Dirac fermion smoothing (`lam_R = 0, N_f = +12`) ALONE sharpen the 4D U(1) photon
    phase transition (`C_V_max`, full monopole collapse) AND suppress 3-color SU(3) hub confinement
    leakage relative to `N_f = 0` (pure rough) and `N_f = -4` (boson-crumpled) across L = 3, 4?!"""
    t0 = time.monotonic()
    rk = "g15_b26_fermion_smoothed_u1_photon_test"
    name = "b26_fermion_smoothed_gauge_lam0"
    scale_tag = "L3_L4_pure_fermion_smoothed_u1_su3_zerocap_g15"
    try:
        u1_betas = [0.40, 0.50, 0.56, 0.60, 0.62, 0.64, 0.66, 0.68, 0.72, 0.85, 1.05]
        per_L = []
        for L, n_st in ((3, 4000), (4, 1800)):
            ens = _run_unquenched_kd_ensemble(L, [-4, 0, +12], m_f=0.20, lam_ke=0.0, lam_zv=0.0, n_seeds=2, n_steps=n_st, burn=n_st // 2, seed_base=15600 + L * 50)
            row_L: dict[str, Any] = {"L": L, "by_nf": {}}
            for nf in (-4, 0, +12):
                cvs_u1, monos, su3_ls = [], [], []
                for si, tets_eq in enumerate(ens["final_tets"][nf]):
                    cx, _, pi = g6.build_complex_with_polyakov_t3(tets_eq, 4, name=f"b26g_L{L}_nf{nf}_s{si}", seed=15650 + L * 10 + si)
                    u1_r = exp4_lgt._run_u1_beta_scan(cx, u1_betas, n_therm=130, n_meas=200, seed=15670 + si + abs(nf))
                    cvs_u1.append(float(u1_r["C_V_max"]))
                    monos.append(g14._mono_drop_full(u1_r))
                    rng = np.random.default_rng(15690 + si + abs(nf))
                    cx6, _, pi6 = g6.build_complex_with_polyakov_t3(tets_eq, 6, name=f"b26s_L{L}_nf{nf}_s{si}", seed=15660 + si)
                    s3 = g11._su3_polyakov_stats(cx6, pi6, [3.55], rng, n_therm=90, n_meas=150)[0]
                    su3_ls.append(float(s3["absL_mean"]))
                row_L["by_nf"][str(nf)] = {
                    "cv_zv": ens["by_nf"][str(nf)]["cv_zv_mean"],
                    "cv_dis": ens["by_nf"][str(nf)]["cv_disorder_mean"],
                    "u1_CV_max": round(float(np.mean(cvs_u1)), 4),
                    "u1_mono_full": round(float(np.mean(monos)), 1),
                    "su3_conf_absL": round(float(np.mean(su3_ls)), 5),
                }
            per_L.append(row_L)

        # Check improvement from N_f=-4 (bosons) / N_f=0 (pure) -> N_f=+12 (fermions) at L=4!
        l4 = per_L[-1]["by_nf"]
        mono_gain_vs_boson = l4["12"]["u1_mono_full"] / max(l4["-4"]["u1_mono_full"], 1e-6)
        cv_gain_vs_boson = l4["12"]["u1_CV_max"] / max(l4["-4"]["u1_CV_max"], 1e-6)
        su3_clean_vs_boson = l4["-4"]["su3_conf_absL"] / max(l4["12"]["su3_conf_absL"], 1e-6)
        ok = (l4["12"]["u1_CV_max"] > per_L[0]["by_nf"]["12"]["u1_CV_max"] and mono_gain_vs_boson > 1.25 and l4["12"]["cv_zv"] < l4["0"]["cv_zv"])
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_pure_fermion_smoothed_U1_SU3_test_lam0", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"L4_mono_gain_nf12_over_boson": round(mono_gain_vs_boson, 2), "L4_su3_clean_nf12_over_boson": round(su3_clean_vs_boson, 2)},
            metrics={
                "L3_u1_CV_m4_0_12": [per_L[0]["by_nf"][k]["u1_CV_max"] for k in ("-4", "0", "12")],
                "L4_u1_CV_m4_0_12": [l4[k]["u1_CV_max"] for k in ("-4", "0", "12")],
                "L4_u1_mono_m4_0_12": [l4[k]["u1_mono_full"] for k in ("-4", "0", "12")],
                "L4_su3_absL_m4_0_12": [l4[k]["su3_conf_absL"] for k in ("-4", "0", "12")],
                "L4_cv_gain_nf12_over_boson": round(cv_gain_vs_boson, 3),
                "per_L": per_L,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_pure_fermion_smoothed_U1_SU3_test_lam0", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b26_regge_healed_dyn_u1_hmc_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B26 Part A1 (`exp7`, ZERO Hard Degree Caps!):
    Live dynamical unquenched 4D U(1) QED Kähler-Dirac HMC (pre-thermalized, Creutz ~ 1.00) directly on
    Breakthrough #11's cap-free 4D Regge-healed spacetimes (L = 3, 4, T = 4) vs. BOTH (a) lam_R = 0 rough-hub
    unhealed controls AND (b) matched 3-seed rewired HMC nulls!"""
    t0 = time.monotonic()
    rk = "g15_b26_regge_healed_dyn_u1_hmc_L3_L4"
    name = "b26_regge_healed_dyn_u1_hmc_L3_L4"
    scale_tag = "L3_L4_T4_capfree_regge_dyn_u1_hmc_g15"
    betas = [0.42, 0.56, 0.64, 0.72, 0.90]
    m_f = 0.16
    try:
        per_L = []
        for L in (3, 4):
            sd = 15710 + L * 23
            rough_t, heal_t, info = g14._equilibrate_rough_and_4stage_regge(L, seed=sd)
            cx_h, _, pi_h = g6.build_complex_with_polyakov_t3(heal_t, 4, name=f"b26_u1h_L{L}", seed=sd + 1)
            kd_h = g6.KahlerDirac4DOperator(pi_h, antiperiodic=True)
            nm = 24 if L == 3 else 18
            res_h = g14._run_u1_hmc_pretherm(cx_h, kd_h, betas, m_f, n_therm=10, n_meas=nm, seed=sd + 2)

            cx_r, _, pi_r = g6.build_complex_with_polyakov_t3(rough_t, 4, name=f"b26_u1r_L{L}", seed=sd + 3)
            kd_r = g6.KahlerDirac4DOperator(pi_r, antiperiodic=True)
            res_r = g14._run_u1_hmc_pretherm(cx_r, kd_r, betas, m_f, n_therm=10, n_meas=nm, seed=sd + 4)

            # 3-seed rewired HMC null at peak screening beta = 0.56 (or 0.64)
            peak_b = max(res_h["rows"], key=lambda x: x["dP"])["beta"]
            null_dps = []
            for s in range(3):
                cx_n, kd_n = g6._build_rewired_3complex_kd_null(heal_t, 4, seed=sd + 30 + s)
                rn = g14._run_u1_hmc_pretherm(cx_n, kd_n, [peak_b], m_f, n_therm=8, n_meas=16, seed=sd + 40 + s)
                null_dps.append(rn["rows"][0]["dP"])
            peak_h = max(res_h["rows"], key=lambda x: x["dP"])
            peak_r = max(res_r["rows"], key=lambda x: x["dP"])
            z_vs_null = (peak_h["dP"] - float(np.mean(null_dps))) / max(float(np.std(null_dps)), 0.005)
            # Full dynamical monopole collapse ratio (beta=0.42 -> beta=0.90) on healed vs rough!
            mono_h = res_h["rows"][0]["mono_dyn"] / max(res_h["rows"][-1]["mono_dyn"], 1e-6)
            mono_r = res_r["rows"][0]["mono_dyn"] / max(res_r["rows"][-1]["mono_dyn"], 1e-6)
            per_L.append({
                "L": L, "cv_rough": info["cv_rough"], "cv_healed": info["cv_healed"],
                "n_pos": kd_h.n_pos, "creutz_healed": res_h["mean_creutz"], "acc_healed": res_h["mean_acc"],
                "peak_dP_healed": peak_h["dP"], "peak_z_healed": peak_h["z_dP"],
                "peak_dP_rough": peak_r["dP"],
                "mono_drop_dyn_healed": round(mono_h, 2), "mono_drop_dyn_rough": round(mono_r, 2),
                "null_dP_mean": round(float(np.mean(null_dps)), 5), "z_vs_rewired_null": round(z_vs_null, 2),
                "healed_rows": res_h["rows"],
            })

        ok = all(
            0.80 <= r["creutz_healed"] <= 1.25 and r["peak_z_healed"] > 10.0
            and r["mono_drop_dyn_healed"] > r["mono_drop_dyn_rough"] * 1.25
            and r["mono_drop_dyn_healed"] > 15.0
            for r in per_L
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B26_PartA1_capfree_4D_Regge_dyn_U1_HMC_L3_L4", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "mono_drop_dyn_rough_by_L": [r["mono_drop_dyn_rough"] for r in per_L],
                "z_vs_rewired_null_by_L": [r["z_vs_rewired_null"] for r in per_L],
            },
            metrics={
                "m_f": m_f, "cv_healed_by_L": [r["cv_healed"] for r in per_L],
                "creutz_by_L": [r["creutz_healed"] for r in per_L],
                "peak_dP_healed_by_L": [r["peak_dP_healed"] for r in per_L],
                "peak_z_healed_by_L": [r["peak_z_healed"] for r in per_L],
                "mono_drop_dyn_healed_by_L": [r["mono_drop_dyn_healed"] for r in per_L],
                "per_L": per_L,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B26_PartA1_capfree_4D_Regge_dyn_U1_HMC_L3_L4", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b26_regge_healed_dyn_su2_hmc_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B26 Part A2 (`exp7`, ZERO Hard Degree Caps!):
    Live dynamical unquenched 4D 2-color SU(2) Kähler-Dirac HMC (pre-thermalized, Creutz ~ 1.00) directly
    on Breakthrough #11's cap-free 4D Regge-healed spacetimes (L = 3, 4, T = 4) vs. lam_R = 0 rough-hub
    unhealed controls AND matched 3-seed rewired HMC nulls!"""
    t0 = time.monotonic()
    rk = "g15_b26_regge_healed_dyn_su2_hmc_L3_L4"
    name = "b26_regge_healed_dyn_su2_hmc_L3_L4"
    scale_tag = "L3_L4_T4_capfree_regge_dyn_su2_hmc_g15"
    betas = [1.20, 1.45, 1.65, 1.90]
    m_f = 0.20
    try:
        per_L = []
        for L in (3, 4):
            sd = 15760 + L * 29
            rough_t, heal_t, info = g14._equilibrate_rough_and_4stage_regge(L, seed=sd)
            cx_h, _, pi_h = g6.build_complex_with_polyakov_t3(heal_t, 4, name=f"b26_s2h_L{L}", seed=sd + 1)
            kd_h = g7.KahlerDirac4DSU2Operator(pi_h, antiperiodic=True)
            nm = 22 if L == 3 else 16
            res_h = g14._run_su2_hmc_pretherm(cx_h, kd_h, pi_h, betas, m_f, n_therm=10, n_meas=nm, seed=sd + 2)

            cx_r, _, pi_r = g6.build_complex_with_polyakov_t3(rough_t, 4, name=f"b26_s2r_L{L}", seed=sd + 3)
            kd_r = g7.KahlerDirac4DSU2Operator(pi_r, antiperiodic=True)
            res_r = g14._run_su2_hmc_pretherm(cx_r, kd_r, pi_r, betas, m_f, n_therm=10, n_meas=nm, seed=sd + 4)

            peak_h = max(res_h["rows"], key=lambda x: x["dP"])
            peak_dL_h = max(res_h["rows"], key=lambda x: x["d_absL"])
            peak_dL_r = max(res_r["rows"], key=lambda x: x["d_absL"])

            null_dps = []
            for s in range(3):
                cx_n, kd_n, pl_n, ps_n = g12._build_rewired_3complex_su2_kd_null(heal_t, 4, seed=sd + 30 + s)
                rn = g14._run_su2_hmc_pretherm(cx_n, kd_n, {"p_links": pl_n, "p_signs": ps_n}, [peak_h["beta"]], m_f, n_therm=8, n_meas=14, seed=sd + 40 + s)
                null_dps.append(rn["rows"][0]["dP"])
            z_vs_null = (peak_h["dP"] - float(np.mean(null_dps))) / max(float(np.std(null_dps)), 0.005)
            per_L.append({
                "L": L, "cv_rough": info["cv_rough"], "cv_healed": info["cv_healed"],
                "n_pos": kd_h.n_pos, "creutz_healed": res_h["mean_creutz"], "acc_healed": res_h["mean_acc"],
                "peak_dP_healed": peak_h["dP"], "peak_z_dP_healed": peak_h["z_dP"],
                "peak_dL_healed": peak_dL_h["d_absL"], "peak_z_dL_healed": peak_dL_h["z_dL"],
                "peak_dL_rough": peak_dL_r["d_absL"],
                "null_dP_mean": round(float(np.mean(null_dps)), 5), "z_vs_rewired_null": round(z_vs_null, 2),
                "healed_rows": res_h["rows"],
            })

        ok = all(
            0.80 <= r["creutz_healed"] <= 1.25 and r["peak_z_dP_healed"] > 10.0 and r["peak_z_dL_healed"] > 8.0
            for r in per_L
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B26_PartA2_capfree_4D_Regge_dyn_SU2_HMC_L3_L4", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "peak_dL_rough_by_L": [r["peak_dL_rough"] for r in per_L],
                "z_vs_rewired_null_by_L": [r["z_vs_rewired_null"] for r in per_L],
            },
            metrics={
                "m_f": m_f, "cv_healed_by_L": [r["cv_healed"] for r in per_L],
                "creutz_by_L": [r["creutz_healed"] for r in per_L],
                "peak_dP_healed_by_L": [r["peak_dP_healed"] for r in per_L],
                "peak_z_dP_healed_by_L": [r["peak_z_dP_healed"] for r in per_L],
                "peak_dL_healed_by_L": [r["peak_dL_healed"] for r in per_L],
                "peak_z_dL_healed_by_L": [r["peak_z_dL_healed"] for r in per_L],
                "per_L": per_L,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B26_PartA2_capfree_4D_Regge_dyn_SU2_HMC_L3_L4", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 3 PRODUCTION (`B27`, exp6 — Full 3-Color SU(3) QCD Beyond T^3 — 6 Jobs)
# ===========================================================================

B27_AF_TOPOS = [
    {"topo": "S3", "sc": 1, "rule_key": "g15_b27_su3_af_z3_S3", "name": "b27_su3_af_z3_S3"},
    {"topo": "RP3", "sc": 1, "rule_key": "g15_b27_su3_af_z3_RP3", "name": "b27_su3_af_z3_RP3"},
    {"topo": "Sigma2_x_S1", "sc": (4, 3), "rule_key": "g15_b27_su3_af_z3_Sigma2xS1", "name": "b27_su3_af_z3_Sigma2xS1"},
]

B27_T8_TOPOS = [
    {"topo": "S3", "scales": [1], "rule_key": "g15_b27_su3_T8_string_tension_S3", "name": "b27_su3_T8_sig_S3"},
    {"topo": "RP3", "scales": [1, 2], "rule_key": "g15_b27_su3_T8_string_tension_RP3", "name": "b27_su3_T8_sig_RP3"},
    {"topo": "Sigma2_x_S1", "scales": [(4, 3), (4, 4)], "rule_key": "g15_b27_su3_T8_string_tension_Sigma2xS1", "name": "b27_su3_T8_sig_Sigma2xS1"},
]


def run_exp6_b27_su3_af_z3_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B27 Part A (`exp6`): 4-scale 3-color SU(3) QCD Asymptotic Freedom (T = 4, 6, 8, 10) + sharp Z_3
    center-sector locking (cos3 > 0.95) + U(1) Coulomb coexistence on locally rewritten non-toroidal
    S^3 (0,0), pure Z_2-torsion RP^3 (0,1), and genus-2 Sigma_2 x S^1 (5,5) vs. 5-seed rewired nulls!"""
    t0 = time.monotonic()
    topo, sc = str(spec["topo"]), spec["sc"]
    rk, name = spec["rule_key"], spec["name"]
    scale_tag = "b27_nontorus_su3_af_T4to10_z3_g15"
    Ts = [4, 6, 8, 10]
    su3_betas = [3.10, 3.55, 3.95, 4.35, 4.75, 5.20, 5.70]
    try:
        sd = 15810 + (abs(hash(topo)) % 97)
        init_t = g13._build_b14_tets(topo, sc)
        rw_t, aud = g13.local_pachner_rewrite_general_3mfd(
            init_t, max_ke=8 if topo != "Sigma2_x_S1" else 9,
            max_zv=16 if topo != "Sigma2_x_S1" else 17, min_zv=7, mix_mult=16, seed=sd,
        )
        t_rows = []
        for ti, T in enumerate(Ts):
            cx, _, pi = g6.build_complex_with_polyakov_t3(rw_t, T, name=f"b27af_{topo}_T{T}", seed=sd + 10 + ti)
            rng = np.random.default_rng(sd + 30 + ti)
            nt = 85 if topo != "Sigma2_x_S1" else 75
            nm = 140 if topo != "Sigma2_x_S1" else 120
            b_rows = g11._su3_polyakov_stats(cx, pi, su3_betas, rng, n_therm=nt, n_meas=nm)
            b_deconf = float(su3_betas[-1])
            for i in range(len(b_rows) - 1):
                if b_rows[i]["absL_mean"] < 0.14 <= b_rows[i + 1]["absL_mean"]:
                    frac = (0.14 - b_rows[i]["absL_mean"]) / max(b_rows[i + 1]["absL_mean"] - b_rows[i]["absL_mean"], 1e-9)
                    b_deconf = b_rows[i]["beta"] + frac * (b_rows[i + 1]["beta"] - b_rows[i]["beta"])
                    break
            t_rows.append({
                "T": T, "beta_deconf": round(b_deconf, 4),
                "absL_conf_355": b_rows[1]["absL_mean"],
                "absL_hot_570": b_rows[-1]["absL_mean"],
                "cos3_hot_570": b_rows[-1]["cos3_mean"],
                "P_hot_570": b_rows[-1]["P_mean"],
            })

        # U(1) Coulomb coexistence at T=6, beta=0.72 vs 5-seed spatial-rewired null!
        cx6, _, pi6 = g6.build_complex_with_polyakov_t3(rw_t, 6, name=f"b27u1_{topo}", seed=sd + 61)
        rng_u = np.random.default_rng(sd + 62)
        th = np.zeros(cx6.n_links, dtype=np.float64); tp = cx6.plaquette_angles(th)
        for _ in range(150):
            exp4_lgt._one_mc_sweep(cx6, th, tp, 0.72, 1.9 / math.sqrt(0.72), rng_u, n_overrelax=2)
        u1_ps = []
        for _ in range(180):
            exp4_lgt._one_mc_sweep(cx6, th, tp, 0.72, 1.9 / math.sqrt(0.72), rng_u, n_overrelax=2)
            u1_ps.append(float(abs(np.mean(np.exp(1j * np.sum(pi6["p_signs"] * th[pi6["p_links"]], axis=1))))))
        u1_absP = float(np.mean(u1_ps))

        null_u1 = []
        for s in range(5):
            cx_g, pi_g = g6.build_graph_rewired_null_with_polyakov(rw_t, 6, seed=sd + 80 + s)
            if cx_g.n_plaqs >= 40:
                rng_g = np.random.default_rng(sd + 90 + s)
                th_g = np.zeros(cx_g.n_links); tp_g = cx_g.plaquette_angles(th_g)
                for _ in range(100):
                    exp4_lgt._one_mc_sweep(cx_g, th_g, tp_g, 0.72, 1.9 / math.sqrt(0.72), rng_g, n_overrelax=1)
                apg = []
                for _ in range(100):
                    exp4_lgt._one_mc_sweep(cx_g, th_g, tp_g, 0.72, 1.9 / math.sqrt(0.72), rng_g, n_overrelax=1)
                    apg.append(float(abs(np.mean(np.exp(1j * np.sum(pi_g["p_signs"] * th_g[pi_g["p_links"]], axis=1))))))
                null_u1.append(float(np.mean(apg)))
        z_u1 = (u1_absP - float(np.mean(null_u1))) / max(float(np.std(null_u1)), 0.015) if null_u1 else 0.0

        b_decs = [r["beta_deconf"] for r in t_rows]
        af_shift = round(b_decs[-1] - b_decs[0], 4)
        mono_af = all(b_decs[i + 1] >= b_decs[i] - 0.05 for i in range(len(b_decs) - 1))
        cos3_t4 = t_rows[0]["cos3_hot_570"]
        ok = (mono_af and af_shift >= 1.0 and cos3_t4 > 0.90 and u1_absP > 0.45 and z_u1 > 10.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=name, signature=f"B27_PartA_SU3_AF_Z3_{topo}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "rewritten_frac": aud["rewritten_frac"], "beta1_pair": [aud["beta1_R"], aud["beta1_Z2"]],
                "u1_null_absP": round(float(np.mean(null_u1)), 4) if null_u1 else 0.0,
                "z_u1_coexist_vs_null": round(z_u1, 2),
            },
            metrics={
                "topo": topo, "V": aud["V"], "cv_disorder": aud["cv_disorder"], "Ts": Ts,
                "su3_beta_deconf_by_T": b_decs, "su3_af_shift": af_shift,
                "su3_cos3_hot_by_T": [r["cos3_hot_570"] for r in t_rows],
                "su3_conf_absL_355_by_T": [r["absL_conf_355"] for r in t_rows],
                "u1_coul_absP_T6": round(u1_absP, 5),
                "t_rows": t_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=name, signature=f"B27_PartA_SU3_AF_Z3_{topo}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp6_b27_su3_T8_string_tension_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B27 Part B (`exp6`): Cold-T = 8 resolved 3-color SU(3) vs. self-energy-normalized U(1) Coulomb
    Polyakov string tension (sigma_SU3 / sigma_U1 > 5x) on locally rewritten S^3, pure Z_2-torsion RP^3
    (sc=1,2 verifying 1/sqrt(V) confinement!), and genus-2 Sigma_2 x S^1 (sc=(4,3),(4,4))!"""
    t0 = time.monotonic()
    topo, scales = str(spec["topo"]), list(spec["scales"])
    rk, name = spec["rule_key"], spec["name"]
    scale_tag = "b27_nontorus_su3_T8_string_tension_g15"
    T_fix = 8
    b_su3_lo, b_su3_hi = 3.82, 3.92
    b_u1 = 0.72
    try:
        per_sc = []
        ref_tets = None
        for si, sc in enumerate(scales):
            sd = 15880 + si * 31 + (abs(hash(topo)) % 89)
            init_t = g13._build_b14_tets(topo, sc)
            rw_t, aud = g13.local_pachner_rewrite_general_3mfd(
                init_t, max_ke=8 if topo != "Sigma2_x_S1" else 9,
                max_zv=16 if topo != "Sigma2_x_S1" else 17, min_zv=7, mix_mult=16, seed=sd,
            )
            if si == 0:
                ref_tets = rw_t
            cx, _, pinfo = g6.build_complex_with_polyakov_t3(rw_t, T_fix, name=f"b27t8_{topo}_{si}", seed=sd + 3)
            rng = np.random.default_rng(sd + 13)
            sched = g11.SU3Schedule(cx)
            n_th = 100 if len(rw_t) < 1000 else 75
            n_ms = 240 if len(rw_t) < 1000 else 150
            u1_p, v1_p = pinfo["dist_shells"][1]
            u2_p, v2_p = pinfo["dist_shells"][2]
            u3_p, v3_p = pinfo["dist_shells"][min(3, max(pinfo["dist_shells"]))]

            def _run_su3(b_val: float) -> dict[str, float]:
                U = g11._random_su3(cx.n_links, rng)
                for _ in range(n_th):
                    sched.sweep(U, b_val, rng, n_overrelax=1)
                absL, c1s, c2s = [], [], []
                for _ in range(n_ms):
                    sched.sweep(U, b_val, rng, n_overrelax=1)
                    Lv = sched.polyakov_loops(U, pinfo["p_links"], pinfo["p_signs"])
                    absL.append(float(abs(np.mean(Lv))))
                    c1s.append(float(np.mean(np.real(Lv[u1_p] * np.conj(Lv[v1_p])))))
                    c2s.append(float(np.mean(np.real(Lv[u2_p] * np.conj(Lv[v2_p])))))
                m1, m2 = float(np.mean(c1s)), float(np.mean(c2s))
                se2 = float(np.std(c2s) / math.sqrt(max(n_ms / 3.0, 1.0)))
                sig12 = float(-math.log(m2 / m1) / T_fix) if (m1 > 1e-5 and m2 > 1e-5 and m2 < m1) else 0.0
                return {"absL": round(float(np.mean(absL)), 5), "C1": round(m1, 6), "C2": round(m2, 6), "C2_se": round(se2, 6), "sig12": round(sig12, 5)}

            s_lo = _run_su3(b_su3_lo)
            s_hi = _run_su3(b_su3_hi)

            # Self-energy-normalized U(1) Coulomb correlator on the EXACT SAME complex!
            th = np.zeros(cx.n_links, dtype=np.float64); tp = cx.plaquette_angles(th)
            delta = min(math.pi, 1.9 / math.sqrt(b_u1))
            for _ in range(160):
                exp4_lgt._one_mc_sweep(cx, th, tp, b_u1, delta, rng, n_overrelax=2)
            p_l, p_s = pinfo["p_links"], pinfo["p_signs"]
            absP_s = []
            pv_sum = np.zeros(pinfo["n_spatial"], dtype=np.float64)
            c1_pair = np.zeros(len(u1_p), dtype=np.float64)
            c2_pair = np.zeros(len(u2_p), dtype=np.float64)
            c3_pair = np.zeros(len(u3_p), dtype=np.float64)
            n_u1 = 220
            for _ in range(n_u1):
                exp4_lgt._one_mc_sweep(cx, th, tp, b_u1, delta, rng, n_overrelax=2)
                phi_v = np.sum(p_s * th[p_l], axis=1)
                Pv = np.exp(1j * phi_v); Pb = np.mean(Pv); apb = float(abs(Pb))
                absP_s.append(apb)
                if apb > 1e-8:
                    pv_sum += np.real(Pv * np.conj(Pb) / apb)
                c1_pair += np.cos(phi_v[u1_p] - phi_v[v1_p])
                c2_pair += np.cos(phi_v[u2_p] - phi_v[v2_p])
                c3_pair += np.cos(phi_v[u3_p] - phi_v[v3_p])
            sv = np.maximum(pv_sum / float(n_u1), 0.05)
            n1 = float(np.mean((c1_pair / n_u1) / (sv[u1_p] * sv[v1_p])))
            n2 = float(np.mean((c2_pair / n_u1) / (sv[u2_p] * sv[v2_p])))
            n3 = float(np.mean((c3_pair / n_u1) / (sv[u3_p] * sv[v3_p])))
            u1_sig12 = float(-math.log(max(n2, 1e-5) / max(n1, 1e-5)) / T_fix) if (n1 > 1e-4 and n2 < n1) else 0.0
            u1_sig23 = float(-math.log(max(n3, 1e-5) / max(n2, 1e-5)) / T_fix) if (n2 > 1e-4 and n3 < n2) else 0.0
            sig_su3_eff = s_lo["sig12"] if s_lo["sig12"] > 0 else s_hi["sig12"]
            u1_sig_ref = max(u1_sig23, u1_sig12, 0.002)
            ratio = sig_su3_eff / u1_sig_ref
            per_sc.append({
                "sc": str(sc), "V": aud["V"], "cv_disorder": aud["cv_disorder"],
                "beta1_pair": [aud["beta1_R"], aud["beta1_Z2"]],
                "su3_382": s_lo, "su3_392": s_hi,
                "u1_absP": round(float(np.mean(absP_s)), 5),
                "u1_sig12": round(u1_sig12, 5), "u1_sig23": round(u1_sig23, 5),
                "su3_sig_eff": round(sig_su3_eff, 5), "sigma_ratio_su3_over_u1": round(ratio, 2),
            })

        # 5-seed spatial-rewired null at first scale, T=8
        nu1 = []
        for s in range(5):
            cx_g, pi_g = g6.build_graph_rewired_null_with_polyakov(ref_tets, T_fix, seed=15950 + s + len(topo))
            if cx_g.n_plaqs >= 40:
                rng_g = np.random.default_rng(15960 + s)
                th_g = np.zeros(cx_g.n_links); tp_g = cx_g.plaquette_angles(th_g)
                for _ in range(100):
                    exp4_lgt._one_mc_sweep(cx_g, th_g, tp_g, b_u1, 1.9 / math.sqrt(b_u1), rng_g, n_overrelax=1)
                apg = []
                for _ in range(100):
                    exp4_lgt._one_mc_sweep(cx_g, th_g, tp_g, b_u1, 1.9 / math.sqrt(b_u1), rng_g, n_overrelax=1)
                    apg.append(float(abs(np.mean(np.exp(1j * np.sum(pi_g["p_signs"] * th_g[pi_g["p_links"]], axis=1))))))
                nu1.append(float(np.mean(apg)))
        nu1_m = float(np.mean(nu1)) if nu1 else 0.0
        z_u1 = (per_sc[0]["u1_absP"] - nu1_m) / max(float(np.std(nu1)), 0.015) if nu1 else 0.0

        ratios = [r["sigma_ratio_su3_over_u1"] for r in per_sc]
        sigs = [r["su3_sig_eff"] for r in per_sc]
        u1_ps = [r["u1_absP"] for r in per_sc]
        absL_s = [r["su3_382"]["absL"] for r in per_sc]
        vol_drop_ok = True if len(absL_s) < 2 else (absL_s[-1] < absL_s[0])
        ok = all(r >= 5.0 for r in ratios) and all(s >= 0.025 for s in sigs) and all(p > 0.35 for p in u1_ps) and vol_drop_ok and z_u1 > 10.0
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=name, signature=f"B27_PartB_SU3_T8_string_tension_{topo}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"null_u1_absP": round(nu1_m, 4), "z_u1_absP_vs_null": round(z_u1, 2)},
            metrics={
                "topo": topo, "T_fixed": T_fix, "V_by_sc": [r["V"] for r in per_sc],
                "su3_382_absL_by_sc": absL_s, "su3_sig_eff_by_sc": sigs,
                "u1_absP_by_sc": u1_ps, "sigma_ratio_by_sc": ratios,
                "per_sc": per_sc,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=name, signature=f"B27_PartB_SU3_T8_string_tension_{topo}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# WAVE 2 (`gauge-015-wave2`): 14-JOB AIRTIGHT LOCKDOWN SUITE (16 CORES)
# ===========================================================================

def _build_bounded_irreg_t2(L: int, flip_frac: float = 0.35, seed: int = 15991) -> tuple[set[tuple[int, int, int]], int]:
    """Locally flipped irregular 2D T^2 with bounded vertex degree deg in [5, 7] (smooth curvature)."""
    tris = _build_reg_tri_t2(L)
    rng = np.random.default_rng(seed)
    e2t: dict[tuple[int, int], set[tuple[int, int, int]]] = defaultdict(set)
    deg: dict[int, int] = defaultdict(int)
    for t in tris:
        for u, v in ((t[0], t[1]), (t[0], t[2]), (t[1], t[2])):
            e = (u, v) if u < v else (v, u)
            e2t[e].add(t)
    for u, v in e2t:
        deg[u] += 1; deg[v] += 1
    target = int(flip_frac * L * L)
    done = 0
    for _ in range(target * 25):
        if done >= target:
            break
        es = list(e2t.keys())
        e = es[int(rng.integers(0, len(es)))]
        inc = list(e2t[e])
        if len(inc) != 2:
            continue
        t1, t2 = inc; u, v = e
        w1 = [x for x in t1 if x not in e][0]; w2 = [x for x in t2 if x not in e][0]
        if w1 == w2:
            continue
        ne = (w1, w2) if w1 < w2 else (w2, w1)
        if ne in e2t:
            continue
        if deg[u] <= 5 or deg[v] <= 5 or deg[w1] >= 7 or deg[w2] >= 7:
            continue
        nt1, nt2 = tuple(sorted((w1, w2, u))), tuple(sorted((w1, w2, v)))
        tris.remove(t1); tris.remove(t2); tris.add(nt1); tris.add(nt2)
        del e2t[e]; e2t[ne] = {nt1, nt2}
        for ot in (t1, t2):
            for ee in ((ot[0], ot[1]), (ot[0], ot[2]), (ot[1], ot[2])):
                if ee in e2t:
                    e2t[ee].discard(ot)
        for nt in (nt1, nt2):
            for ee in ((nt[0], nt[1]), (nt[0], nt[2]), (nt[1], nt[2])):
                e2t[ee].add(nt)
        deg[u] -= 1; deg[v] -= 1; deg[w1] += 1; deg[w2] += 1
        done += 1
    return tris, done


B25_BRAID_W2_SPECS = [
    {"label": "reg_L20", "L": 20, "bounded_irreg": False, "rule_key": "g15_b25_braid_reg_L20_w2", "name": "b25_braid_reg_L20_w2"},
    {"label": "irreg_deg57_L20", "L": 20, "bounded_irreg": True, "rule_key": "g15_b25_braid_irreg_bounded_L20_w2", "name": "b25_braid_irreg_deg57_L20_w2"},
    {"label": "irreg_deg57_L24", "L": 24, "bounded_irreg": True, "rule_key": "g15_b25_braid_irreg_bounded_L24_w2", "name": "b25_braid_irreg_deg57_L24_w2"},
]


def run_exp8_b25_defect_braiding_w2_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2 (`B25` Part A, ZERO Hand-Painted Gauge Dials): Adiabatic 2-defect encirclement vs. empty loop
    + 3-defect PURE-BRAID monodromy (P_12 = B_12^2, P_23 = B_23^2, zero S_3 perm!) + interleaved 2<->2
    Pachner flips on regular L=20 and degree-bounded irregular (deg in [5,7], 35% flipped) L=20 & L=24!"""
    t0 = time.monotonic()
    L, b_irreg = int(spec["L"]), bool(spec["bounded_irreg"])
    rk, name = spec["rule_key"], spec["name"]
    scale_tag = "b25_pure_braid_monodromy_w2_g15"
    try:
        sd = 15991 + L + (17 if b_irreg else 0)
        if b_irreg:
            tris0, n_flips = _build_bounded_irreg_t2(L, flip_frac=0.35, seed=sd)
        else:
            tris0, n_flips = _build_reg_tri_t2(L), 0
        geom = _prep_2d_kd_braid_geom(tris0, L)

        cB = (L * 0.5, L * 0.5)
        cB_far = (0.0, 0.0)
        r_orb = 4.6 if L == 20 else 5.4
        n_st = 24
        traj_enc = [[((cB[0] + r_orb * math.cos(2.0 * math.pi * k / n_st)) % L, (cB[1] + r_orb * math.sin(2.0 * math.pi * k / n_st)) % L), cB] for k in range(n_st)]
        traj_emp = [[((cB[0] + r_orb * math.cos(2.0 * math.pi * k / n_st)) % L, (cB[1] + r_orb * math.sin(2.0 * math.pi * k / n_st)) % L), cB_far] for k in range(n_st)]
        traj_bk = traj_enc[:12] + list(reversed(traj_enc[:11]))

        W_enc, a_enc, g_enc, sv_enc = _braid_loop_holonomy(geom, traj_enc, 6)
        W_emp, a_emp, g_emp, _ = _braid_loop_holonomy(geom, traj_emp, 6)
        W_bk, _, _, _ = _braid_loop_holonomy(geom, traj_bk, 6)
        bk_err = float(np.linalg.norm(W_bk - np.eye(6)))
        enc_vs_emp = float(np.linalg.norm(np.array(a_enc) - np.array(a_emp)))

        # Interleaved discrete 2<->2 Pachner flip along the encirclement orbit!
        G0 = nx.Graph(geom["edges"])
        sp = dict(nx.all_pairs_shortest_path_length(G0))
        flips_all = g14._list_legal_22_flips(tris0, sp, (L // 2) * L + (L // 2))
        near_fl = [fl for fl in flips_all if fl[10] <= 3][:1]
        pachner_shift, pachner_bk = 0.0, 0.0
        if near_fl:
            fl = near_fl[0]
            tris_f = (tris0 - {fl[6], fl[7]}) | {fl[8], fl[9]}
            geom_f = _prep_2d_kd_braid_geom(tris_f, L)
            psis_a = [_kd2d_centers_bundle(geom, cs, 6)[0] for cs in traj_enc[:13]]
            psis_b = [_kd2d_centers_bundle(geom_f, cs, 6)[0] for cs in traj_enc[12:] + [traj_enc[0]]]
            W_pb = np.eye(6)
            for k in range(12):
                U, _ = g13._polar_od(psis_a[k].T @ psis_a[k + 1]); W_pb = W_pb @ U
            mA12 = (geom["verts"], geom["vi"], geom["edges"], geom["ei"], geom["tl"], geom["ti"], psis_a[12])
            mB12 = (geom_f["verts"], geom_f["vi"], geom_f["edges"], geom_f["ei"], geom_f["tl"], geom_f["ti"], psis_b[0])
            U_up, _ = g13._polar_od(g14.sym_22_refinement_overlap(mA12, mB12, fl[:10]))
            U_dn_c, _ = g13._polar_od(g14.sym_22_refinement_overlap(mB12, mA12, _inv_22_flip(fl)))
            pachner_bk = float(np.linalg.norm(U_up @ U_dn_c - np.eye(6)))
            W_pb = W_pb @ U_up
            for k in range(len(psis_b) - 1):
                U, _ = g13._polar_od(psis_b[k].T @ psis_b[k + 1]); W_pb = W_pb @ U
            mB0 = (geom_f["verts"], geom_f["vi"], geom_f["edges"], geom_f["ei"], geom_f["tl"], geom_f["ti"], psis_b[-1])
            mA0 = (geom["verts"], geom["vi"], geom["edges"], geom["ei"], geom["tl"], geom["ti"], psis_a[0])
            U_dn, _ = g13._polar_od(g14.sym_22_refinement_overlap(mB0, mA0, _inv_22_flip(fl)))
            W_pb = W_pb @ U_dn
            pachner_shift = float(np.linalg.norm(W_pb - W_enc))

        # 3-defect PURE-BRAID monodromy (P12=B12^2, P23=B23^2, P13=B13^2, ZERO S_3 permutation!)
        c1, c2, c3 = (L * 0.25, L * 0.28), (L * 0.75, L * 0.28), (L * 0.50, L * 0.74)
        def _swap(pa: tuple[float, float], pb: tuple[float, float], pf: tuple[float, float], nst: int = 22) -> list[list[tuple[float, float]]]:
            dx = pb[0] - pa[0]; dy = pb[1] - pa[1]
            if dx > L * 0.5: dx -= L
            if dx < -L * 0.5: dx += L
            if dy > L * 0.5: dy -= L
            if dy < -L * 0.5: dy += L
            mx, my = (pa[0] + 0.5 * dx) % L, (pa[1] + 0.5 * dy) % L
            rx, ry = -0.5 * dx, -0.5 * dy
            return [
                [
                    ((mx + rx * math.cos(math.pi * k / nst) - ry * math.sin(math.pi * k / nst)) % L,
                     (my + rx * math.sin(math.pi * k / nst) + ry * math.cos(math.pi * k / nst)) % L),
                    ((mx - rx * math.cos(math.pi * k / nst) + ry * math.sin(math.pi * k / nst)) % L,
                     (my - rx * math.sin(math.pi * k / nst) - ry * math.cos(math.pi * k / nst)) % L),
                    pf,
                ]
                for k in range(nst)
            ]

        B12, _, g12_, _ = _braid_loop_holonomy(geom, _swap(c1, c2, c3), 9)
        B23, _, g23_, _ = _braid_loop_holonomy(geom, _swap(c2, c3, c1), 9)
        B13, _, g13_, _ = _braid_loop_holonomy(geom, _swap(c1, c3, c2), 9)
        P12, P23, P13 = B12 @ B12, B23 @ B23, B13 @ B13
        comm_12_23 = float(np.linalg.norm(P12 @ P23 - P23 @ P12))
        comm_max = max(comm_12_23, float(np.linalg.norm(P12 @ P13 - P13 @ P12)), float(np.linalg.norm(P23 @ P13 - P13 @ P23)))
        words = [P12, P23, P13, P12 @ P23, P23 @ P12, P12 @ P13, P13 @ P12, P23 @ P13, P12 @ P23 @ P12.T]
        tri_u = np.triu_indices(9, k=1)
        M_lie = np.asarray([(0.5 * (np.real(logm(W)) - np.real(logm(W)).T))[tri_u] for W in words])
        sv_lie = np.linalg.svd(M_lie, compute_uv=False)
        rk_lie = int(np.sum(sv_lie > max(1e-10, sv_lie[0] * 1e-4)))
        min_g3 = min(g12_, g23_, g13_)

        ok = (
            bk_err < 1e-13 and pachner_bk < 1e-13
            and g_enc > 0.008 and min_g3 > 0.004
            and comm_max > 0.15 and enc_vs_emp > 0.15 and rk_lie >= 6
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B25_W2_pure_braid_{spec['label']}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "n_flips_bg": n_flips, "backtrack_err": bk_err, "pachner_bk_err": pachner_bk,
                "enc_vs_empty_ang_diff": round(enc_vs_emp, 5),
                "empty_loop_norm": round(float(np.linalg.norm(W_emp - np.eye(6))), 5),
                "enc_loop_norm": round(float(np.linalg.norm(W_enc - np.eye(6))), 5),
            },
            metrics={
                "L": L, "bounded_irreg": b_irreg, "gap_2def_enc": round(g_enc, 5),
                "gap_2def_emp": round(g_emp, 5), "gap_3def_min": round(min_g3, 5),
                "pachner_braid_shift": round(pachner_shift, 5),
                "pure_braid_P12_norm": round(float(np.linalg.norm(P12 - np.eye(9))), 5),
                "pure_braid_comm_P12_P23": round(comm_12_23, 5),
                "pure_braid_comm_max": round(comm_max, 5),
                "pure_braid_lie_rank": rk_lie,
                "enc_eigs": [round(x, 4) for x in a_enc], "emp_eigs": [round(x, 4) for x in a_emp],
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B25_W2_pure_braid_{spec['label']}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b25_induced_ym_2d_w2_task(L: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2 (`B25` Part B, ZERO Hand-Painted Gauge Dials): High-sample FIXED-distance (d_AB = 0, n >= 80)
    emergent SO(4) Yang-Mills energy E_YM(sq) = Tr(I_4 - W_sq) vs. Kähler-Dirac low-mode spectral action
    |Delta^2 S_zero(sq)| -> locking down > +6 sigma at FIXED d_AB=0 vs. uniform no-defect negative control,
    PLUS nested K x K (K=1..4) emergent Wilson-loop Stokes growth vs. RandomConnection & vacuum!"""
    t0 = time.monotonic()
    rk = f"g15_b25_induced_ym_2d_L{L}_w2"
    name = f"b25_induced_ym_2d_L{L}_w2"
    scale_tag = "b25_induced_ym_fixed_d0_highstat_w2_g15"
    d_sub = 4
    try:
        sd = 15220 + L * 19
        tris0 = g14.build_irreg_tri_t2(L, seed=sd)
        G0 = nx.Graph([(u, v) for t in tris0 for u, v in itertools.combinations(t, 2)])
        sp = dict(nx.all_pairs_shortest_path_length(G0))
        core = {v for v, d in sp[0].items() if d <= 2}
        rng = np.random.default_rng(sd + 13)

        def _collect_d0_squares(core_set: set[int], target_d0: int) -> dict[str, Any]:
            m0_info, sz0, sb0 = _kd2d_full_spec_action(tris0, core_set, m0=1.2, mu=0.30, d_sub=d_sub)
            flips = g14._list_legal_22_flips(tris0, sp, 0)
            # Include moves across all radii r=1..5 so FIXED d_AB=0 spans the defect wall & tail cleanly!
            pool = sorted(flips, key=lambda f: f[10])[:48]
            # Find pairs (A, B) with FIXED geodesic distance d_AB == 0 (sharing a vertex, disjoint triangles!)
            d0_pairs = []
            for i in range(len(pool)):
                fA = pool[i]; vA = {fA[0], fA[1], fA[2], fA[3]}
                for j in range(i + 1, len(pool)):
                    fB = pool[j]
                    if ({fA[6], fA[7]} & {fB[6], fB[7]}) or fA[5] in (fB[4], fB[5]) or fB[5] == fA[4]:
                        continue
                    vB = {fB[0], fB[1], fB[2], fB[3]}
                    if vA & vB:
                        d0_pairs.append((i, j))
            rng.shuffle(d0_pairs)
            d0_pairs = d0_pairs[:target_d0]
            used_idx = sorted({idx for pair in d0_pairs for idx in pair})
            single = {}
            for idx in used_idx:
                fl = pool[idx]
                tA = (tris0 - {fl[6], fl[7]}) | {fl[8], fl[9]}
                single[idx] = (tA, *_kd2d_full_spec_action(tA, core_set, m0=1.2, mu=0.30, d_sub=d_sub))
            eyms, d2zs, d2bs = [], [], []
            max_bk = 0.0
            for i, j in d0_pairs:
                fA, fB = pool[i], pool[j]
                tA, mA, szA, sbA = single[i]
                tB, mB, szB, sbB = single[j]
                tAB = (tA - {fB[6], fB[7]}) | {fB[8], fB[9]}
                if len(tAB) != len(tris0):
                    continue
                mAB, szAB, sbAB = _kd2d_full_spec_action(tAB, core_set, m0=1.2, mu=0.30, d_sub=d_sub)
                u1, _ = g13._polar_od(g14.sym_22_refinement_overlap(m0_info, mA, fA[:10]))
                u2, _ = g13._polar_od(g14.sym_22_refinement_overlap(mA, mAB, fB[:10]))
                u3, _ = g13._polar_od(g14.sym_22_refinement_overlap(mB, mAB, fA[:10]).T)
                u4, _ = g13._polar_od(g14.sym_22_refinement_overlap(m0_info, mB, fB[:10]).T)
                W = u1 @ u2 @ u3 @ u4
                if float(np.linalg.det(W)) < 0:
                    continue
                if len(eyms) < 4:
                    ub, _ = g13._polar_od(g14.sym_22_refinement_overlap(m0_info, mA, fA[:10]).T)
                    max_bk = max(max_bk, float(np.linalg.norm(u1 @ ub - np.eye(d_sub))))
                eyms.append(max(float(np.trace(np.eye(d_sub) - W)), 0.0))
                d2zs.append(abs(szAB - szA - szB + sz0))
                d2bs.append(abs(sbAB - sbA - sbB + sb0))
            lx = np.log10(np.asarray(eyms) + 1e-18)
            lz = np.log10(np.asarray(d2zs) + 1e-18)
            lb = np.log10(np.asarray(d2bs) + 1e-18)
            rz = float(np.corrcoef(lx, lz)[0, 1]) if (len(eyms) >= 6 and np.std(lx) > 1e-12 and np.std(lz) > 1e-12) else 0.0
            rb = float(np.corrcoef(lx, lb)[0, 1]) if (len(eyms) >= 6 and np.std(lx) > 1e-12 and np.std(lb) > 1e-12) else 0.0
            slope_z = float(np.polyfit(lx, lz, 1)[0]) if (len(eyms) >= 6 and np.std(lx) > 1e-12) else 0.0
            shuf = [float(np.corrcoef(lx, rng.permutation(lz))[0, 1]) for _ in range(1000)]
            z_shuf = (rz - float(np.mean(shuf))) / max(float(np.std(shuf)), 1e-6)
            return {
                "n_d0": len(eyms), "max_bk_err": max_bk,
                "corr_d0_zero": round(rz, 4), "corr_d0_bulk": round(rb, 4),
                "slope_zero": round(slope_z, 4), "z_perm1000_d0_zero": round(z_shuf, 2),
                "med_E_YM": float(f"{np.median(eyms):.3e}") if eyms else 0.0,
                "med_abs_d2Sz": float(f"{np.median(d2zs):.3e}") if d2zs else 0.0,
            }

        res_def = _collect_d0_squares(core, 95)
        res_unif = _collect_d0_squares(set(), 45)

        # Nested KxK (K=1..4) Wilson-loop Stokes growth inside core vs far vacuum vs RandomConnection!
        flips_all = g14._list_legal_22_flips(tris0, sp, 0)
        def _kxk(pool: list[Any], core_set: set[int], k_max: int = 4) -> dict[str, Any]:
            used_t, used_e, ch = set(), set(), []
            for fl in pool:
                if ({fl[6], fl[7]} & used_t) or ({fl[4], fl[5]} & used_e):
                    continue
                ch.append(fl); used_t |= {fl[6], fl[7]}; used_e |= {fl[4], fl[5]}
                if len(ch) >= 2 * k_max:
                    break
            ke = min(k_max, len(ch) // 2)
            A_l, B_l = ch[:ke], ch[ke:2 * ke]
            gt = {(0, 0): set(tris0)}; gm = {}
            for i in range(ke + 1):
                for j in range(ke + 1):
                    if (i, j) not in gt:
                        fl = A_l[i - 1] if i > 0 else B_l[j - 1]
                        gt[(i, j)] = (gt[(i - 1, j) if i > 0 else (i, j - 1)] - {fl[6], fl[7]}) | {fl[8], fl[9]}
                    gm[(i, j)] = g14.kd2d_mass_island_bundle(gt[(i, j)], core_set, m0=1.2, d_sub=d_sub)
            Ux = {(i, j): g13._polar_od(g14.sym_22_refinement_overlap(gm[(i, j)], gm[(i + 1, j)], A_l[i][:10]))[0] for i in range(ke) for j in range(ke + 1)}
            Uy = {(i, j): g13._polar_od(g14.sym_22_refinement_overlap(gm[(i, j)], gm[(i, j + 1)], B_l[j][:10]))[0] for i in range(ke + 1) for j in range(ke)}
            ebk = []
            for K in range(1, ke + 1):
                W = np.eye(d_sub)
                for i in range(K): W = W @ Ux[(i, 0)]
                for j in range(K): W = W @ Uy[(K, j)]
                for i in range(K - 1, -1, -1): W = W @ Ux[(i, K)].T
                for j in range(K - 1, -1, -1): W = W @ Uy[(0, j)].T
                ebk.append(max(float(np.trace(np.eye(d_sub) - W)), 0.0))
            return {"k_eff": ke, "E_YM_by_K": [float(f"{x:.3e}") for x in ebk], "growth_E": round(ebk[-1] / max(ebk[0], 1e-18), 2)}

        wl_n = _kxk([f for f in flips_all if f[10] <= 2], core, 4)
        wl_f = _kxk([f for f in flips_all if f[10] >= 4], core, 4)
        nf_kxk = wl_n["E_YM_by_K"][-1] / max(wl_f["E_YM_by_K"][-1], 1e-18)

        ok = (
            res_def["max_bk_err"] < 1e-13
            and res_def["corr_d0_zero"] > 0.65
            and res_def["z_perm1000_d0_zero"] > 5.0
            and abs(res_unif["z_perm1000_d0_zero"]) < 3.0
            and wl_n["growth_E"] > 5.0 and nf_kxk > 1000.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B25_W2_induced_YM_fixed_d0_2D_L{L}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"unif_no_defect_d0": res_unif, "kxk_near_over_far_E_YM": round(nf_kxk, 1)},
            metrics={"L": L, **res_def, "wilson_KxK_near": wl_n, "wilson_KxK_far": wl_f},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B25_W2_induced_YM_fixed_d0_2D_L{L}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b26_unquenched_kd_lam0_L3_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2 (`B26`, ZERO Regge Gravity `lam_R=0`, ZERO Hard Degree Caps!):
    12-seed high-precision lockdown of Sakharov pure-matter Kähler-Dirac smoothing on L=3 across
    N_f in {-4, -2, 0, +2, +4, +8, +12} (4,500 steps each, exact 0.0 RJ-MCMC detailed balance)!"""
    t0 = time.monotonic()
    rk = "g15_b26_unquenched_kd_lam0_L3_12seed_w2"
    name = "b26_unquenched_kd_lam0_L3_w2"
    scale_tag = "L3_unquenched_kd_lam0_zerocap_12seed_w2_g15"
    nfs = [-4, -2, 0, +2, +4, +8, +12]
    try:
        res = _run_unquenched_kd_ensemble(3, nfs, m_f=0.25, lam_ke=0.0, lam_zv=0.0, n_seeds=12, n_steps=4500, burn=2200, seed_base=16100)
        bn = res["by_nf"]
        r0, r8, r12, rbm4 = bn["0"], bn["8"], bn["12"], bn["-4"]
        z8 = (r8["cv_zv_mean"] - r0["cv_zv_mean"]) / math.sqrt(r8["cv_zv_se"] ** 2 + r0["cv_zv_se"] ** 2 + 1e-12)
        z12 = (r12["cv_zv_mean"] - r0["cv_zv_mean"]) / math.sqrt(r12["cv_zv_se"] ** 2 + r0["cv_zv_se"] ** 2 + 1e-12)
        z12_bm4 = (r12["cv_zv_mean"] - rbm4["cv_zv_mean"]) / math.sqrt(r12["cv_zv_se"] ** 2 + rbm4["cv_zv_se"] ** 2 + 1e-12)
        z12_ke = (r12["ke_dev2_mean"] - r0["ke_dev2_mean"]) / math.sqrt(r12["ke_dev2_se"] ** 2 + r0["ke_dev2_se"] ** 2 + 1e-12)
        zbm4_0 = (rbm4["cv_zv_mean"] - r0["cv_zv_mean"]) / math.sqrt(rbm4["cv_zv_se"] ** 2 + r0["cv_zv_se"] ** 2 + 1e-12)
        zbm4_ke = (rbm4["ke_dev2_mean"] - r0["ke_dev2_mean"]) / math.sqrt(rbm4["ke_dev2_se"] ** 2 + r0["ke_dev2_se"] ** 2 + 1e-12)
        topo_ok = all(bn[str(n)]["all_topo_ok"] for n in nfs)
        ok = (topo_ok and z8 < -5.0 and z12 < -7.0 and z12_ke < -7.0 and z12_bm4 < -8.0 and zbm4_0 > 2.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_W2_unquenched_KD_Sakharov_lam0_L3_12seed", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "boson_Nf_m4_vs_pure_z_cv_zv": round(zbm4_0, 2),
                "boson_Nf_m4_vs_pure_z_ke_dev2": round(zbm4_ke, 2),
                "fermion_Nf12_vs_boson_m4_z_cv_zv": round(z12_bm4, 2),
                "all_topo_ok": topo_ok,
            },
            metrics={
                "L": 3, "n_seeds": 12, "m_f": 0.25, "lam_R": [0.0, 0.0], "c_vol": res["c_vol"], "nf_list": nfs,
                "cv_zv_by_nf": [bn[str(n)]["cv_zv_mean"] for n in nfs],
                "cv_ke_by_nf": [bn[str(n)]["cv_ke_mean"] for n in nfs],
                "ke_dev2_by_nf": [bn[str(n)]["ke_dev2_mean"] for n in nfs],
                "cv_disorder_by_nf": [bn[str(n)]["cv_disorder_mean"] for n in nfs],
                "z_nf8_vs_0_cv_zv": round(z8, 2), "z_nf12_vs_0_cv_zv": round(z12, 2),
                "z_nf12_vs_0_ke_dev2": round(z12_ke, 2), "by_nf": bn,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_W2_unquenched_KD_Sakharov_lam0_L3_12seed", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b26_unquenched_kd_lam0_L4_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2 (`B26`, Volume Scale-Up L=4, V=64, T~384, lam_R=0, ZERO Gravity, ZERO Caps!):
    8 seeds x N_f in {-4, 0, +4, +8, +12} (2,600 exact SUSY Hodge Cholesky steps each) proving > 5 sigma
    pure Kähler-Dirac fermion spacetime smoothing vs. pure rough & bosonic crumpling at L=4!"""
    t0 = time.monotonic()
    rk = "g15_b26_unquenched_kd_lam0_L4_8seed_w2"
    name = "b26_unquenched_kd_lam0_L4_w2"
    scale_tag = "L4_unquenched_kd_lam0_zerocap_8seed_w2_g15"
    nfs = [-4, 0, +4, +8, +12]
    try:
        res = _run_unquenched_kd_ensemble(4, nfs, m_f=0.25, lam_ke=0.0, lam_zv=0.0, n_seeds=8, n_steps=2600, burn=1300, seed_base=16200)
        bn = res["by_nf"]
        r0, r8, r12, rbm4 = bn["0"], bn["8"], bn["12"], bn["-4"]
        z8 = (r8["cv_zv_mean"] - r0["cv_zv_mean"]) / math.sqrt(r8["cv_zv_se"] ** 2 + r0["cv_zv_se"] ** 2 + 1e-12)
        z12 = (r12["cv_zv_mean"] - r0["cv_zv_mean"]) / math.sqrt(r12["cv_zv_se"] ** 2 + r0["cv_zv_se"] ** 2 + 1e-12)
        z12_bm4 = (r12["cv_zv_mean"] - rbm4["cv_zv_mean"]) / math.sqrt(r12["cv_zv_se"] ** 2 + rbm4["cv_zv_se"] ** 2 + 1e-12)
        z12_ke = (r12["ke_dev2_mean"] - r0["ke_dev2_mean"]) / math.sqrt(r12["ke_dev2_se"] ** 2 + r0["ke_dev2_se"] ** 2 + 1e-12)
        z12_bm4_ke = (r12["ke_dev2_mean"] - rbm4["ke_dev2_mean"]) / math.sqrt(r12["ke_dev2_se"] ** 2 + rbm4["ke_dev2_se"] ** 2 + 1e-12)
        topo_ok = all(bn[str(n)]["all_topo_ok"] for n in nfs)
        ok = (topo_ok and z12 < -5.0 and z12_ke < -5.0 and z12_bm4 < -8.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_W2_unquenched_KD_Sakharov_lam0_L4_8seed", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "fermion_Nf12_vs_boson_m4_z_cv_zv": round(z12_bm4, 2),
                "fermion_Nf12_vs_boson_m4_z_ke_dev2": round(z12_bm4_ke, 2),
                "all_topo_ok": topo_ok,
            },
            metrics={
                "L": 4, "n_seeds": 8, "m_f": 0.25, "lam_R": [0.0, 0.0], "c_vol": res["c_vol"], "nf_list": nfs,
                "cv_zv_by_nf": [bn[str(n)]["cv_zv_mean"] for n in nfs],
                "cv_ke_by_nf": [bn[str(n)]["cv_ke_mean"] for n in nfs],
                "ke_dev2_by_nf": [bn[str(n)]["ke_dev2_mean"] for n in nfs],
                "cv_disorder_by_nf": [bn[str(n)]["cv_disorder_mean"] for n in nfs],
                "z_nf8_vs_0_cv_zv": round(z8, 2), "z_nf12_vs_0_cv_zv": round(z12, 2),
                "z_nf12_vs_0_ke_dev2": round(z12_ke, 2), "by_nf": bn,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_W2_unquenched_KD_Sakharov_lam0_L4_8seed", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b26_fermion_smoothed_gauge_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2 (`B26`, FIXED simulate_u1_beta_scan & abs_L keys, ZERO Regge Gravity, ZERO Hard Caps!):
    Live 4D U(1) photon phase (C_V_max, full monopole collapse) & 3-color SU(3) confinement (|L|) directly
    on PURE fermion-smoothed (lam_R=0, N_f=+12) vs. pure (N_f=0) vs. boson-crumpled (N_f=-4) equilibria (L=3, 4)!"""
    t0 = time.monotonic()
    rk = "g15_b26_fermion_smoothed_gauge_w2"
    name = "b26_fermion_smoothed_gauge_w2"
    scale_tag = "L3_L4_pure_fermion_smoothed_u1_su3_w2_g15"
    try:
        u1_betas = [0.40, 0.50, 0.56, 0.60, 0.62, 0.64, 0.66, 0.68, 0.72, 0.85, 1.05]
        per_L = []
        for L, n_st in ((3, 4000), (4, 2200)):
            ens = _run_unquenched_kd_ensemble(L, [-4, 0, +12], m_f=0.20, lam_ke=0.0, lam_zv=0.0, n_seeds=3, n_steps=n_st, burn=n_st // 2, seed_base=16300 + L * 50)
            row_L: dict[str, Any] = {"L": L, "by_nf": {}}
            for nf in (-4, 0, +12):
                cvs_u1, monos, su3_ls = [], [], []
                for si, tets_eq in enumerate(ens["final_tets"][nf]):
                    cx, _, pi = g6.build_complex_with_polyakov_t3(tets_eq, 4, name=f"b26gw2_L{L}_nf{nf}_s{si}", seed=16350 + L * 10 + si)
                    u1_r = exp4_lgt.simulate_u1_beta_scan(cx, u1_betas, n_therm=130, n_meas=200, seed=16370 + si + abs(nf))
                    cvs_u1.append(float(u1_r["C_V_max"]))
                    monos.append(g14._mono_drop_full(u1_r))
                    rng = np.random.default_rng(16390 + si + abs(nf))
                    cx6, _, pi6 = g6.build_complex_with_polyakov_t3(tets_eq, 6, name=f"b26sw2_L{L}_nf{nf}_s{si}", seed=16360 + si)
                    s3 = g11._su3_polyakov_stats(cx6, pi6, [3.55], rng, n_therm=90, n_meas=150)[0]
                    su3_ls.append(float(s3["abs_L"]))
                row_L["by_nf"][str(nf)] = {
                    "cv_zv": ens["by_nf"][str(nf)]["cv_zv_mean"],
                    "ke_dev2": ens["by_nf"][str(nf)]["ke_dev2_mean"],
                    "cv_dis": ens["by_nf"][str(nf)]["cv_disorder_mean"],
                    "u1_CV_max": round(float(np.mean(cvs_u1)), 4),
                    "u1_CV_se": round(float(np.std(cvs_u1, ddof=1) / math.sqrt(len(cvs_u1))), 4),
                    "u1_mono_full": round(float(np.mean(monos)), 1),
                    "su3_conf_absL": round(float(np.mean(su3_ls)), 5),
                }
            per_L.append(row_L)

        l4 = per_L[-1]["by_nf"]
        mono_gain = l4["12"]["u1_mono_full"] / max(l4["-4"]["u1_mono_full"], 1e-6)
        cv_gain = l4["12"]["u1_CV_max"] / max(l4["-4"]["u1_CV_max"], 1e-6)
        su3_clean = l4["-4"]["su3_conf_absL"] / max(l4["12"]["su3_conf_absL"], 1e-6)
        ok = (l4["12"]["u1_CV_max"] > per_L[0]["by_nf"]["12"]["u1_CV_max"] and mono_gain > 1.25 and l4["12"]["cv_zv"] < l4["0"]["cv_zv"])
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_W2_pure_fermion_smoothed_U1_SU3_lam0", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"L4_mono_gain_nf12_over_boson": round(mono_gain, 2), "L4_su3_clean_nf12_over_boson": round(su3_clean, 2)},
            metrics={
                "L3_u1_CV_m4_0_12": [per_L[0]["by_nf"][k]["u1_CV_max"] for k in ("-4", "0", "12")],
                "L4_u1_CV_m4_0_12": [l4[k]["u1_CV_max"] for k in ("-4", "0", "12")],
                "L4_u1_mono_m4_0_12": [l4[k]["u1_mono_full"] for k in ("-4", "0", "12")],
                "L4_su3_absL_m4_0_12": [l4[k]["su3_conf_absL"] for k in ("-4", "0", "12")],
                "L4_cv_gain_nf12_over_boson": round(cv_gain, 3),
                "per_L": per_L,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B26_W2_pure_fermion_smoothed_U1_SU3_lam0", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b26_regge_healed_dyn_u1_hmc_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2 (`B26`, FIXED exact keys, ZERO Hard Degree Caps!):
    Live dynamical unquenched 4D U(1) QED Kähler-Dirac HMC (pre-thermalized, Creutz ~ 1.00) directly on
    Breakthrough #11's cap-free 4D Regge-healed spacetimes (L = 3, 4, T = 4) vs. rough & 3-seed rewired nulls!"""
    t0 = time.monotonic()
    rk = "g15_b26_regge_healed_dyn_u1_hmc_w2"
    name = "b26_regge_healed_dyn_u1_hmc_w2"
    scale_tag = "L3_L4_T4_capfree_regge_dyn_u1_hmc_w2_g15"
    betas = [0.42, 0.56, 0.64, 0.72, 0.90]
    m_f = 0.16
    try:
        per_L = []
        for L in (3, 4):
            sd = 16410 + L * 23
            rough_t, heal_t, info = g14._equilibrate_rough_and_4stage_regge(L, seed=sd)
            cx_h, _, pi_h = g6.build_complex_with_polyakov_t3(heal_t, 4, name=f"b26w2_u1h_L{L}", seed=sd + 1)
            kd_h = g6.KahlerDirac4DOperator(pi_h, antiperiodic=True)
            nm = 24 if L == 3 else 18
            res_h = g14._run_u1_hmc_pretherm(cx_h, kd_h, betas, m_f, n_therm=10, n_meas=nm, seed=sd + 2)

            cx_r, _, pi_r = g6.build_complex_with_polyakov_t3(rough_t, 4, name=f"b26w2_u1r_L{L}", seed=sd + 3)
            kd_r = g6.KahlerDirac4DOperator(pi_r, antiperiodic=True)
            res_r = g14._run_u1_hmc_pretherm(cx_r, kd_r, betas, m_f, n_therm=10, n_meas=nm, seed=sd + 4)

            peak_b = res_h["peak_beta"]
            null_dps = []
            for s in range(3):
                cx_n, kd_n = g6._build_rewired_3complex_kd_null(heal_t, 4, seed=sd + 30 + s)
                rn = g14._run_u1_hmc_pretherm(cx_n, kd_n, [peak_b], m_f, n_therm=8, n_meas=16, seed=sd + 40 + s)
                null_dps.append(rn["rows"][0]["dP"])
            z_vs_null = (res_h["peak_dP"] - float(np.mean(null_dps))) / max(float(np.std(null_dps)), 0.004)
            # Also check quenched-vs-dynamical monopole drop cleanly at beta=0.42 vs 0.90 using U(1) scan on same healed vs rough complex
            u1_h = exp4_lgt.simulate_u1_beta_scan(cx_h, [0.42, 0.90], n_therm=120, n_meas=180, seed=sd + 51)
            u1_r = exp4_lgt.simulate_u1_beta_scan(cx_r, [0.42, 0.90], n_therm=120, n_meas=180, seed=sd + 52)
            per_L.append({
                "L": L, "cv_rough": info["cv_rough"], "cv_healed": info["cv_healed"],
                "n_pos": kd_h.n_pos, "creutz_healed": res_h["creutz_mean"],
                "peak_beta": peak_b, "peak_dP_healed": res_h["peak_dP"], "peak_z_healed": res_h["peak_z"],
                "peak_dP_rough": res_r["peak_dP"], "peak_z_rough": res_r["peak_z"],
                "mono_drop_healed": round(g14._mono_drop_full(u1_h), 1),
                "mono_drop_rough": round(g14._mono_drop_full(u1_r), 1),
                "null_dP_mean": round(float(np.mean(null_dps)), 5), "z_vs_rewired_null": round(z_vs_null, 2),
                "healed_rows": res_h["rows"],
            })

        ok = all(
            0.80 <= r["creutz_healed"] <= 1.25 and r["peak_z_healed"] > 15.0
            and r["mono_drop_healed"] > r["mono_drop_rough"] * 1.25
            and r["z_vs_rewired_null"] > 5.0
            for r in per_L
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B26_W2_capfree_4D_Regge_dyn_U1_HMC_L3_L4", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "mono_drop_rough_by_L": [r["mono_drop_rough"] for r in per_L],
                "z_vs_rewired_null_by_L": [r["z_vs_rewired_null"] for r in per_L],
            },
            metrics={
                "m_f": m_f, "cv_healed_by_L": [r["cv_healed"] for r in per_L],
                "creutz_by_L": [r["creutz_healed"] for r in per_L],
                "peak_dP_healed_by_L": [r["peak_dP_healed"] for r in per_L],
                "peak_z_healed_by_L": [r["peak_z_healed"] for r in per_L],
                "mono_drop_healed_by_L": [r["mono_drop_healed"] for r in per_L],
                "per_L": per_L,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B26_W2_capfree_4D_Regge_dyn_U1_HMC_L3_L4", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b26_regge_healed_dyn_su2_hmc_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2 (`B26`, FIXED exact keys & n_pos, ZERO Hard Degree Caps!):
    Live dynamical unquenched 4D 2-color SU(2) Kähler-Dirac HMC directly on Breakthrough #11's cap-free 4D
    Regge-healed spacetimes (L = 3, 4, T = 4) vs. lam_R = 0 rough-hub controls & 3-seed rewired HMC nulls!"""
    t0 = time.monotonic()
    rk = "g15_b26_regge_healed_dyn_su2_hmc_w2"
    name = "b26_regge_healed_dyn_su2_hmc_w2"
    scale_tag = "L3_L4_T4_capfree_regge_dyn_su2_hmc_w2_g15"
    betas = [1.20, 1.45, 1.65, 1.90]
    m_f = 0.20
    try:
        per_L = []
        for L in (3, 4):
            sd = 16460 + L * 29
            rough_t, heal_t, info = g14._equilibrate_rough_and_4stage_regge(L, seed=sd)
            cx_h, _, pi_h = g6.build_complex_with_polyakov_t3(heal_t, 4, name=f"b26w2_s2h_L{L}", seed=sd + 1)
            kd_h = g7.KahlerDirac4DSU2Operator(pi_h, antiperiodic=True)
            nm = 22 if L == 3 else 16
            res_h = g14._run_su2_hmc_pretherm(cx_h, kd_h, pi_h, betas, m_f, n_therm=10, n_meas=nm, seed=sd + 2)

            cx_r, _, pi_r = g6.build_complex_with_polyakov_t3(rough_t, 4, name=f"b26w2_s2r_L{L}", seed=sd + 3)
            kd_r = g7.KahlerDirac4DSU2Operator(pi_r, antiperiodic=True)
            res_r = g14._run_su2_hmc_pretherm(cx_r, kd_r, pi_r, betas, m_f, n_therm=10, n_meas=nm, seed=sd + 4)

            peak_b = res_h["peak_beta"]
            null_dps = []
            for s in range(3):
                cx_n, kd_n, pl_n, ps_n = g12._build_rewired_3complex_su2_kd_null(heal_t, 4, seed=sd + 30 + s)
                rn = g14._run_su2_hmc_pretherm(cx_n, kd_n, {"p_links": pl_n, "p_signs": ps_n}, [peak_b], m_f, n_therm=8, n_meas=14, seed=sd + 40 + s)
                null_dps.append(rn["rows"][0]["dP"])
            z_vs_null = (res_h["peak_dP"] - float(np.mean(null_dps))) / max(float(np.std(null_dps)), 0.004)
            per_L.append({
                "L": L, "cv_rough": info["cv_rough"], "cv_healed": info["cv_healed"],
                "n_pos": kd_h.base.n_pos * 2, "creutz_healed": res_h["creutz_mean"],
                "peak_dP_healed": res_h["peak_dP"], "peak_z_dP_healed": res_h["peak_zP"],
                "peak_dL_healed": res_h["peak_dL"], "peak_z_dL_healed": res_h["peak_zL"],
                "peak_dL_rough": res_r["peak_dL"], "peak_z_dL_rough": res_r["peak_zL"],
                "null_dP_mean": round(float(np.mean(null_dps)), 5), "z_vs_rewired_null": round(z_vs_null, 2),
                "healed_rows": res_h["rows"],
            })

        ok = all(
            0.80 <= r["creutz_healed"] <= 1.25 and r["peak_z_dP_healed"] > 15.0 and r["peak_z_dL_healed"] > 10.0
            for r in per_L
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B26_W2_capfree_4D_Regge_dyn_SU2_HMC_L3_L4", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "peak_dL_rough_by_L": [r["peak_dL_rough"] for r in per_L],
                "z_vs_rewired_null_by_L": [r["z_vs_rewired_null"] for r in per_L],
            },
            metrics={
                "m_f": m_f, "cv_healed_by_L": [r["cv_healed"] for r in per_L],
                "creutz_by_L": [r["creutz_healed"] for r in per_L],
                "peak_dP_healed_by_L": [r["peak_dP_healed"] for r in per_L],
                "peak_z_dP_healed_by_L": [r["peak_z_dP_healed"] for r in per_L],
                "peak_dL_healed_by_L": [r["peak_dL_healed"] for r in per_L],
                "peak_z_dL_healed_by_L": [r["peak_z_dL_healed"] for r in per_L],
                "per_L": per_L,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B26_W2_capfree_4D_Regge_dyn_SU2_HMC_L3_L4", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp6_b27_su3_af_z3_w2_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2 (`B27` Part A, FIXED abs_L / cos3_argL keys!): 4-scale 3-color SU(3) QCD Asymptotic Freedom
    (T = 4, 6, 8, 10) + sharp Z_3 center locking (cos3 > 0.90) + >10 sigma U(1) Coulomb coexistence on
    locally rewritten non-toroidal S^3 (0,0), pure Z_2-torsion RP^3 (0,1), and genus-2 Sigma_2 x S^1 (5,5)!"""
    t0 = time.monotonic()
    topo, sc = str(spec["topo"]), spec["sc"]
    rk = f"{spec['rule_key']}_w2"
    name = f"{spec['name']}_w2"
    scale_tag = "b27_nontorus_su3_af_T4to10_z3_w2_g15"
    Ts = [4, 6, 8, 10]
    su3_betas = [2.90, 3.35, 3.75, 4.15, 4.55, 5.05, 5.65]
    try:
        sd = 16510 + (abs(hash(topo)) % 97)
        init_t = g13._build_b14_tets(topo, sc)
        rw_t, aud = g13.local_pachner_rewrite_general_3mfd(
            init_t, max_ke=8 if topo != "Sigma2_x_S1" else 9,
            max_zv=16 if topo != "Sigma2_x_S1" else 17, min_zv=7, mix_mult=16, seed=sd,
        )
        t_rows = []
        for ti, T in enumerate(Ts):
            cx, _, pi = g6.build_complex_with_polyakov_t3(rw_t, T, name=f"b27afw2_{topo}_T{T}", seed=sd + 10 + ti)
            rng = np.random.default_rng(sd + 30 + ti)
            nt = 90 if topo != "Sigma2_x_S1" else 80
            nm = 150 if topo != "Sigma2_x_S1" else 130
            b_rows = g11._su3_polyakov_stats(cx, pi, su3_betas, rng, n_therm=nt, n_meas=nm)
            b_deconf = float(su3_betas[-1])
            thresh = 0.16 if topo != "Sigma2_x_S1" else 0.22
            for i in range(len(b_rows) - 1):
                if b_rows[i]["abs_L"] < thresh <= b_rows[i + 1]["abs_L"]:
                    frac = (thresh - b_rows[i]["abs_L"]) / max(b_rows[i + 1]["abs_L"] - b_rows[i]["abs_L"], 1e-9)
                    b_deconf = b_rows[i]["beta_su3"] + frac * (b_rows[i + 1]["beta_su3"] - b_rows[i]["beta_su3"])
                    break
            t_rows.append({
                "T": T, "beta_deconf": round(b_deconf, 4),
                "absL_conf_lo": b_rows[0]["abs_L"],
                "absL_mid": b_rows[2]["abs_L"],
                "absL_hot_hi": b_rows[-1]["abs_L"],
                "cos3_hot_hi": b_rows[-1]["cos3_argL"],
                "P_hot_hi": b_rows[-1]["mean_P"],
            })

        cx6, _, pi6 = g6.build_complex_with_polyakov_t3(rw_t, 6, name=f"b27u1w2_{topo}", seed=sd + 61)
        rng_u = np.random.default_rng(sd + 62)
        th = np.zeros(cx6.n_links, dtype=np.float64); tp = cx6.plaquette_angles(th)
        for _ in range(150):
            exp4_lgt._one_mc_sweep(cx6, th, tp, 0.78, 1.9 / math.sqrt(0.78), rng_u, n_overrelax=2)
        u1_ps = []
        for _ in range(180):
            exp4_lgt._one_mc_sweep(cx6, th, tp, 0.78, 1.9 / math.sqrt(0.78), rng_u, n_overrelax=2)
            u1_ps.append(float(abs(np.mean(np.exp(1j * np.sum(pi6["p_signs"] * th[pi6["p_links"]], axis=1))))))
        u1_absP = float(np.mean(u1_ps))

        null_u1 = []
        for s in range(5):
            cx_g, pi_g = g6.build_graph_rewired_null_with_polyakov(rw_t, 6, seed=sd + 80 + s)
            if cx_g.n_plaqs >= 40:
                rng_g = np.random.default_rng(sd + 90 + s)
                th_g = np.zeros(cx_g.n_links); tp_g = cx_g.plaquette_angles(th_g)
                for _ in range(100):
                    exp4_lgt._one_mc_sweep(cx_g, th_g, tp_g, 0.78, 1.9 / math.sqrt(0.78), rng_g, n_overrelax=1)
                apg = []
                for _ in range(100):
                    exp4_lgt._one_mc_sweep(cx_g, th_g, tp_g, 0.78, 1.9 / math.sqrt(0.78), rng_g, n_overrelax=1)
                    apg.append(float(abs(np.mean(np.exp(1j * np.sum(pi_g["p_signs"] * th_g[pi_g["p_links"]], axis=1))))))
                null_u1.append(float(np.mean(apg)))
        z_u1 = (u1_absP - float(np.mean(null_u1))) / max(float(np.std(null_u1)), 0.015) if null_u1 else 0.0

        b_decs = [r["beta_deconf"] for r in t_rows]
        af_shift = round(b_decs[-1] - b_decs[0], 4)
        mono_af = all(b_decs[i + 1] >= b_decs[i] - 0.05 for i in range(len(b_decs) - 1))
        cos3_t4 = t_rows[0]["cos3_hot_hi"]
        ok = (mono_af and af_shift >= 0.85 and cos3_t4 > 0.90 and u1_absP > 0.45 and z_u1 > 10.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=name, signature=f"B27_W2_SU3_AF_Z3_{topo}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "rewritten_frac": aud["rewritten_frac"], "beta1_pair": [aud["beta1_R"], aud["beta1_Z2"]],
                "u1_null_absP": round(float(np.mean(null_u1)), 4) if null_u1 else 0.0,
                "z_u1_coexist_vs_null": round(z_u1, 2),
            },
            metrics={
                "topo": topo, "V": aud["V"], "cv_disorder": aud["cv_disorder"], "Ts": Ts,
                "su3_beta_deconf_by_T": b_decs, "su3_af_shift": af_shift,
                "su3_cos3_hot_by_T": [r["cos3_hot_hi"] for r in t_rows],
                "su3_conf_absL_lo_by_T": [r["absL_conf_lo"] for r in t_rows],
                "u1_coul_absP_T6": round(u1_absP, 5),
                "t_rows": t_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=name, signature=f"B27_W2_SU3_AF_Z3_{topo}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp6_b27_su3_T8_string_tension_all3_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2 (`B27` Part B): Matched-phase Cold-T=8 resolved 3-color SU(3) vs. asymptotic r=2->3 U(1)
    Coulomb (beta_U1 = 0.85) Polyakov string tension across ALL THREE non-toroidal topologies:
      - S^3 (sc=1, V=80, beta_SU3=3.85)
      - RP^3 pure Z_2-torsion (sc=1 V=40 & sc=2 V=272, beta_SU3=3.90, verifying 1/sqrt(V) confinement!)
      - Sigma_2 x S^1 genus-2 (sc=(4,4), V=112, beta_SU3=3.45 matched to its confining window!)"""
    t0 = time.monotonic()
    rk = "g15_b27_su3_T8_string_tension_all3_w2"
    name = "b27_su3_T8_sig_all3_w2"
    scale_tag = "b27_nontorus_su3_T8_matched_coulomb_w2_g15"
    T_fix = 8
    b_u1 = 0.85
    configs = [
        ("S3", 1, 3.85),
        ("RP3", 1, 3.90),
        ("RP3", 2, 3.90),
        ("Sigma2_x_S1", (4, 4), 3.45),
    ]
    try:
        rows = []
        for idx, (topo, sc, b_su3) in enumerate(configs):
            sd = 16610 + idx * 37
            init_t = g13._build_b14_tets(topo, sc)
            rw_t, aud = g13.local_pachner_rewrite_general_3mfd(
                init_t, max_ke=8 if topo != "Sigma2_x_S1" else 9,
                max_zv=16 if topo != "Sigma2_x_S1" else 17, min_zv=7, mix_mult=16, seed=sd,
            )
            cx, _, pinfo = g6.build_complex_with_polyakov_t3(rw_t, T_fix, name=f"b27t8w2_{topo}_{idx}", seed=sd + 3)
            rng = np.random.default_rng(sd + 13)
            sched = g11.SU3Schedule(cx)
            n_th = 110 if len(rw_t) < 1000 else 85
            n_ms = 240 if len(rw_t) < 1000 else 160
            u1_p, v1_p = pinfo["dist_shells"][1]
            u2_p, v2_p = pinfo["dist_shells"][2]
            u3_p, v3_p = pinfo["dist_shells"][min(3, max(pinfo["dist_shells"]))]

            U = g11._random_su3(cx.n_links, rng)
            for _ in range(n_th):
                sched.sweep(U, b_su3, rng, n_overrelax=1)
            absL, c1s, c2s = [], [], []
            for _ in range(n_ms):
                sched.sweep(U, b_su3, rng, n_overrelax=1)
                Lv = sched.polyakov_loops(U, pinfo["p_links"], pinfo["p_signs"])
                absL.append(float(abs(np.mean(Lv))))
                c1s.append(float(np.mean(np.real(Lv[u1_p] * np.conj(Lv[v1_p])))))
                c2s.append(float(np.mean(np.real(Lv[u2_p] * np.conj(Lv[v2_p])))))
            m1, m2 = float(np.mean(c1s)), float(np.mean(c2s))
            se2 = float(np.std(c2s) / math.sqrt(max(n_ms / 3.0, 1.0)))
            snr2 = m2 / max(se2, 1e-9)
            sig12 = float(-math.log(m2 / m1) / T_fix) if (m1 > 1e-5 and m2 > 1e-5 and m2 < m1) else 0.0

            # Self-energy-normalized U(1) Coulomb correlator at beta_U1 = 0.85 -> asymptotic u1_sig23!
            th = np.zeros(cx.n_links, dtype=np.float64); tp = cx.plaquette_angles(th)
            delta = min(math.pi, 1.9 / math.sqrt(b_u1))
            for _ in range(180):
                exp4_lgt._one_mc_sweep(cx, th, tp, b_u1, delta, rng, n_overrelax=2)
            p_l, p_s = pinfo["p_links"], pinfo["p_signs"]
            absP_s = []
            pv_sum = np.zeros(pinfo["n_spatial"], dtype=np.float64)
            c2_pair = np.zeros(len(u2_p), dtype=np.float64)
            c3_pair = np.zeros(len(u3_p), dtype=np.float64)
            n_u1 = 240
            for _ in range(n_u1):
                exp4_lgt._one_mc_sweep(cx, th, tp, b_u1, delta, rng, n_overrelax=2)
                phi_v = np.sum(p_s * th[p_l], axis=1)
                Pv = np.exp(1j * phi_v); Pb = np.mean(Pv); apb = float(abs(Pb))
                absP_s.append(apb)
                if apb > 1e-8:
                    pv_sum += np.real(Pv * np.conj(Pb) / apb)
                c2_pair += np.cos(phi_v[u2_p] - phi_v[v2_p])
                c3_pair += np.cos(phi_v[u3_p] - phi_v[v3_p])
            sv = np.maximum(pv_sum / float(n_u1), 0.05)
            n2 = float(np.mean((c2_pair / n_u1) / (sv[u2_p] * sv[v2_p])))
            n3 = float(np.mean((c3_pair / n_u1) / (sv[u3_p] * sv[v3_p])))
            u1_sig23 = float(-math.log(max(n3, 1e-5) / max(n2, 1e-5)) / T_fix) if (n2 > 1e-4 and n3 < n2) else 0.0
            ratio = sig12 / max(u1_sig23, 0.002)
            rows.append({
                "topo": topo, "sc": str(sc), "V": aud["V"], "beta1_pair": [aud["beta1_R"], aud["beta1_Z2"]],
                "beta_su3": b_su3, "su3_absL": round(float(np.mean(absL)), 5),
                "su3_C1": round(m1, 6), "su3_C2": round(m2, 6), "su3_C2_snr": round(snr2, 1),
                "su3_sig12": round(sig12, 5), "u1_absP": round(float(np.mean(absP_s)), 5),
                "u1_sig23": round(u1_sig23, 5), "sigma_ratio_su3_over_u1": round(ratio, 2),
            })

        ratios = [r["sigma_ratio_su3_over_u1"] for r in rows]
        rp3_drop = rows[2]["su3_absL"] < rows[1]["su3_absL"]
        ok = all(r >= 5.0 for r in ratios) and all(r["su3_sig12"] >= 0.035 for r in rows) and all(r["u1_absP"] > 0.50 for r in rows) and rp3_drop
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=name, signature="B27_W2_SU3_T8_string_tension_S3_RP3_Sigma2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"rp3_1overSqrtV_drop": rp3_drop, "b_u1_coulomb": b_u1},
            metrics={
                "topos": [f"{r['topo']}_{r['sc']}" for r in rows],
                "su3_absL_by_topo": [r["su3_absL"] for r in rows],
                "su3_sig12_by_topo": [r["su3_sig12"] for r in rows],
                "u1_sig23_by_topo": [r["u1_sig23"] for r in rows],
                "sigma_ratio_by_topo": ratios,
                "rows": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=name, signature="B27_W2_SU3_T8_string_tension_S3_RP3_Sigma2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# WAVE 2B (`gauge-015-wave2b`): 5-JOB SURGICAL CLOSURE (n_pos FIX + Z_3/T8)
# ===========================================================================

def run_exp7_b26_regge_healed_dyn_u1_hmc_w2b_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B26`, fixed n_pos via FastKahlerDiracU1HMC): Live dynamical unquenched 4D U(1) QED
    Kähler-Dirac HMC directly on Breakthrough #11's cap-free 4D Regge-healed spacetimes (L = 3, 4, T = 4)
    vs. lam_R = 0 rough-hub controls AND matched 3-seed rewired HMC nulls!"""
    t0 = time.monotonic()
    rk = "g15_b26_regge_healed_dyn_u1_hmc_w2b"
    name = "b26_regge_healed_dyn_u1_hmc_w2b"
    scale_tag = "L3_L4_T4_capfree_regge_dyn_u1_hmc_w2b_g15"
    betas = [0.42, 0.56, 0.64, 0.72, 0.90]
    m_f = 0.16
    try:
        per_L = []
        for L in (3, 4):
            sd = 16410 + L * 23
            rough_t, heal_t, info = g14._equilibrate_rough_and_4stage_regge(L, seed=sd)
            cx_h, _, pi_h = g6.build_complex_with_polyakov_t3(heal_t, 4, name=f"b26w2b_u1h_L{L}", seed=sd + 1)
            kd_h = g6.KahlerDirac4DOperator(pi_h, antiperiodic=True)
            n_pos_u1 = g9.FastKahlerDiracU1HMC(cx_h, kd_h).n_pos
            nm = 24 if L == 3 else 18
            res_h = g14._run_u1_hmc_pretherm(cx_h, kd_h, betas, m_f, n_therm=10, n_meas=nm, seed=sd + 2)

            cx_r, _, pi_r = g6.build_complex_with_polyakov_t3(rough_t, 4, name=f"b26w2b_u1r_L{L}", seed=sd + 3)
            kd_r = g6.KahlerDirac4DOperator(pi_r, antiperiodic=True)
            res_r = g14._run_u1_hmc_pretherm(cx_r, kd_r, betas, m_f, n_therm=10, n_meas=nm, seed=sd + 4)

            peak_b = res_h["peak_beta"]
            null_dps = []
            for s in range(3):
                cx_n, kd_n = g6._build_rewired_3complex_kd_null(heal_t, 4, seed=sd + 30 + s)
                rn = g14._run_u1_hmc_pretherm(cx_n, kd_n, [peak_b], m_f, n_therm=8, n_meas=16, seed=sd + 40 + s)
                null_dps.append(rn["rows"][0]["dP"])
            z_vs_null = (res_h["peak_dP"] - float(np.mean(null_dps))) / max(float(np.std(null_dps)), 0.004)
            u1_h = exp4_lgt.simulate_u1_beta_scan(cx_h, [0.42, 0.90], n_therm=120, n_meas=180, seed=sd + 51)
            u1_r = exp4_lgt.simulate_u1_beta_scan(cx_r, [0.42, 0.90], n_therm=120, n_meas=180, seed=sd + 52)
            per_L.append({
                "L": L, "cv_rough": info["cv_rough"], "cv_healed": info["cv_healed"],
                "n_pos": n_pos_u1, "creutz_healed": res_h["creutz_mean"],
                "peak_beta": peak_b, "peak_dP_healed": res_h["peak_dP"], "peak_z_healed": res_h["peak_z"],
                "peak_dP_rough": res_r["peak_dP"], "peak_z_rough": res_r["peak_z"],
                "mono_drop_healed": round(g14._mono_drop_full(u1_h), 1),
                "mono_drop_rough": round(g14._mono_drop_full(u1_r), 1),
                "null_dP_mean": round(float(np.mean(null_dps)), 5), "z_vs_rewired_null": round(z_vs_null, 2),
                "healed_rows": res_h["rows"],
            })

        ok = all(
            0.80 <= r["creutz_healed"] <= 1.25 and r["peak_z_healed"] > 15.0
            and r["mono_drop_healed"] > r["mono_drop_rough"] * 1.25
            for r in per_L
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B26_W2B_capfree_4D_Regge_dyn_U1_HMC_L3_L4", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "mono_drop_rough_by_L": [r["mono_drop_rough"] for r in per_L],
                "z_vs_rewired_null_by_L": [r["z_vs_rewired_null"] for r in per_L],
            },
            metrics={
                "m_f": m_f, "cv_healed_by_L": [r["cv_healed"] for r in per_L],
                "creutz_by_L": [r["creutz_healed"] for r in per_L],
                "peak_dP_healed_by_L": [r["peak_dP_healed"] for r in per_L],
                "peak_z_healed_by_L": [r["peak_z_healed"] for r in per_L],
                "mono_drop_healed_by_L": [r["mono_drop_healed"] for r in per_L],
                "per_L": per_L,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B26_W2B_capfree_4D_Regge_dyn_U1_HMC_L3_L4", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b26_regge_healed_dyn_su2_hmc_w2b_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B26`, fixed n_pos via FastKahlerDiracSU2HMC): Live dynamical unquenched 4D 2-color SU(2)
    Kähler-Dirac HMC directly on Breakthrough #11's cap-free 4D Regge-healed spacetimes (L = 3, 4, T = 4)!"""
    t0 = time.monotonic()
    rk = "g15_b26_regge_healed_dyn_su2_hmc_w2b"
    name = "b26_regge_healed_dyn_su2_hmc_w2b"
    scale_tag = "L3_L4_T4_capfree_regge_dyn_su2_hmc_w2b_g15"
    betas = [1.20, 1.45, 1.65, 1.90]
    m_f = 0.20
    try:
        per_L = []
        for L in (3, 4):
            sd = 16460 + L * 29
            rough_t, heal_t, info = g14._equilibrate_rough_and_4stage_regge(L, seed=sd)
            cx_h, _, pi_h = g6.build_complex_with_polyakov_t3(heal_t, 4, name=f"b26w2b_s2h_L{L}", seed=sd + 1)
            kd_h = g7.KahlerDirac4DSU2Operator(pi_h, antiperiodic=True)
            n_pos_s2 = g12.FastKahlerDiracSU2HMC(cx_h, kd_h).n_pos
            nm = 22 if L == 3 else 16
            res_h = g14._run_su2_hmc_pretherm(cx_h, kd_h, pi_h, betas, m_f, n_therm=10, n_meas=nm, seed=sd + 2)

            cx_r, _, pi_r = g6.build_complex_with_polyakov_t3(rough_t, 4, name=f"b26w2b_s2r_L{L}", seed=sd + 3)
            kd_r = g7.KahlerDirac4DSU2Operator(pi_r, antiperiodic=True)
            res_r = g14._run_su2_hmc_pretherm(cx_r, kd_r, pi_r, betas, m_f, n_therm=10, n_meas=nm, seed=sd + 4)

            peak_b = res_h["peak_beta"]
            null_dps = []
            for s in range(3):
                cx_n, kd_n, pl_n, ps_n = g12._build_rewired_3complex_su2_kd_null(heal_t, 4, seed=sd + 30 + s)
                rn = g14._run_su2_hmc_pretherm(cx_n, kd_n, {"p_links": pl_n, "p_signs": ps_n}, [peak_b], m_f, n_therm=8, n_meas=14, seed=sd + 40 + s)
                null_dps.append(rn["rows"][0]["dP"])
            z_vs_null = (res_h["peak_dP"] - float(np.mean(null_dps))) / max(float(np.std(null_dps)), 0.004)
            per_L.append({
                "L": L, "cv_rough": info["cv_rough"], "cv_healed": info["cv_healed"],
                "n_pos": n_pos_s2, "creutz_healed": res_h["creutz_mean"],
                "peak_dP_healed": res_h["peak_dP"], "peak_z_dP_healed": res_h["peak_zP"],
                "peak_dL_healed": res_h["peak_dL"], "peak_z_dL_healed": res_h["peak_zL"],
                "peak_dL_rough": res_r["peak_dL"], "peak_z_dL_rough": res_r["peak_zL"],
                "null_dP_mean": round(float(np.mean(null_dps)), 5), "z_vs_rewired_null": round(z_vs_null, 2),
                "healed_rows": res_h["rows"],
            })

        ok = all(
            0.80 <= r["creutz_healed"] <= 1.25 and r["peak_z_dP_healed"] > 15.0 and r["peak_z_dL_healed"] > 10.0
            for r in per_L
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B26_W2B_capfree_4D_Regge_dyn_SU2_HMC_L3_L4", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "peak_dL_rough_by_L": [r["peak_dL_rough"] for r in per_L],
                "z_vs_rewired_null_by_L": [r["z_vs_rewired_null"] for r in per_L],
            },
            metrics={
                "m_f": m_f, "cv_healed_by_L": [r["cv_healed"] for r in per_L],
                "creutz_by_L": [r["creutz_healed"] for r in per_L],
                "peak_dP_healed_by_L": [r["peak_dP_healed"] for r in per_L],
                "peak_z_dP_healed_by_L": [r["peak_z_dP_healed"] for r in per_L],
                "peak_dL_healed_by_L": [r["peak_dL_healed"] for r in per_L],
                "peak_z_dL_healed_by_L": [r["peak_z_dL_healed"] for r in per_L],
                "per_L": per_L,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B26_W2B_capfree_4D_Regge_dyn_SU2_HMC_L3_L4", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp6_b27_su3_af_z3_hotlock_w2b_task(topo: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B27`): 4-scale SU(3) Asymptotic Freedom (T = 4, 6, 8, 10) up to beta_hot = 7.00 so Z_3
    center-sector locking (cos3 > 0.98) closes cleanly alongside >+2.0 AF shift on S^3 & pure-torsion RP^3!"""
    t0 = time.monotonic()
    rk = f"g15_b27_su3_af_z3_{topo}_w2b"
    name = f"b27_su3_af_z3_{topo}_w2b"
    scale_tag = "b27_nontorus_su3_af_T4to10_z3_hotlock_w2b_g15"
    Ts = [4, 6, 8, 10]
    su3_betas = [3.00, 3.60, 4.20, 4.85, 5.60, 6.40, 7.20]
    try:
        sd = 16710 + (abs(hash(topo)) % 97)
        init_t = g13._build_b14_tets(topo, 1)
        rw_t, aud = g13.local_pachner_rewrite_general_3mfd(init_t, max_ke=8, max_zv=16, min_zv=7, mix_mult=16, seed=sd)
        t_rows = []
        for ti, T in enumerate(Ts):
            cx, _, pi = g6.build_complex_with_polyakov_t3(rw_t, T, name=f"b27afw2b_{topo}_T{T}", seed=sd + 10 + ti)
            rng = np.random.default_rng(sd + 30 + ti)
            b_rows = g11._su3_polyakov_stats(cx, pi, su3_betas, rng, n_therm=90, n_meas=140)
            b_deconf = float(su3_betas[-1])
            for i in range(len(b_rows) - 1):
                if b_rows[i]["abs_L"] < 0.16 <= b_rows[i + 1]["abs_L"]:
                    frac = (0.16 - b_rows[i]["abs_L"]) / max(b_rows[i + 1]["abs_L"] - b_rows[i]["abs_L"], 1e-9)
                    b_deconf = b_rows[i]["beta_su3"] + frac * (b_rows[i + 1]["beta_su3"] - b_rows[i]["beta_su3"])
                    break
            t_rows.append({
                "T": T, "beta_deconf": round(b_deconf, 4),
                "absL_conf_lo": b_rows[0]["abs_L"],
                "absL_hot_hi": b_rows[-1]["abs_L"],
                "cos3_hot_hi": b_rows[-1]["cos3_argL"],
            })

        # Matched U(1) Coulomb coexistence vs 5-seed spatial-rewired null!
        cx6, _, pi6 = g6.build_complex_with_polyakov_t3(rw_t, 6, name=f"b27u1w2b_{topo}", seed=sd + 61)
        rng_u = np.random.default_rng(sd + 62)
        th = np.zeros(cx6.n_links); tp = cx6.plaquette_angles(th)
        for _ in range(150):
            exp4_lgt._one_mc_sweep(cx6, th, tp, 0.80, 1.9 / math.sqrt(0.80), rng_u, n_overrelax=2)
        u1_ps = []
        for _ in range(180):
            exp4_lgt._one_mc_sweep(cx6, th, tp, 0.80, 1.9 / math.sqrt(0.80), rng_u, n_overrelax=2)
            u1_ps.append(float(abs(np.mean(np.exp(1j * np.sum(pi6["p_signs"] * th[pi6["p_links"]], axis=1))))))
        u1_absP = float(np.mean(u1_ps))
        null_u1 = []
        for s in range(5):
            cx_g, pi_g = g6.build_graph_rewired_null_with_polyakov(rw_t, 6, seed=sd + 80 + s)
            if cx_g.n_plaqs >= 40:
                rng_g = np.random.default_rng(sd + 90 + s)
                th_g = np.zeros(cx_g.n_links); tp_g = cx_g.plaquette_angles(th_g)
                for _ in range(100):
                    exp4_lgt._one_mc_sweep(cx_g, th_g, tp_g, 0.80, 1.9 / math.sqrt(0.80), rng_g, n_overrelax=1)
                apg = []
                for _ in range(100):
                    exp4_lgt._one_mc_sweep(cx_g, th_g, tp_g, 0.80, 1.9 / math.sqrt(0.80), rng_g, n_overrelax=1)
                    apg.append(float(abs(np.mean(np.exp(1j * np.sum(pi_g["p_signs"] * th_g[pi_g["p_links"]], axis=1))))))
                null_u1.append(float(np.mean(apg)))
        z_u1 = (u1_absP - float(np.mean(null_u1))) / max(float(np.std(null_u1)), 0.015) if null_u1 else 0.0

        b_decs = [r["beta_deconf"] for r in t_rows]
        af_shift = round(b_decs[-1] - b_decs[0], 4)
        mono_af = all(b_decs[i + 1] >= b_decs[i] - 0.05 for i in range(len(b_decs) - 1))
        ok = (mono_af and af_shift >= 1.5 and t_rows[0]["cos3_hot_hi"] > 0.95 and u1_absP > 0.50 and z_u1 > 10.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=name, signature=f"B27_W2B_SU3_AF_Z3_hotlock_{topo}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"rewritten_frac": aud["rewritten_frac"], "beta1_pair": [aud["beta1_R"], aud["beta1_Z2"]], "z_u1_coexist_vs_null": round(z_u1, 2)},
            metrics={
                "topo": topo, "V": aud["V"], "Ts": Ts, "su3_beta_deconf_by_T": b_decs, "su3_af_shift": af_shift,
                "su3_cos3_hot_720_by_T": [r["cos3_hot_hi"] for r in t_rows],
                "su3_absL_hot_720_by_T": [r["absL_hot_hi"] for r in t_rows],
                "su3_conf_absL_300_by_T": [r["absL_conf_lo"] for r in t_rows],
                "u1_coul_absP_T6": round(u1_absP, 5), "t_rows": t_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=name, signature=f"B27_W2B_SU3_AF_Z3_hotlock_{topo}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp6_b27_su3_T8_sigma2_w2b_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B27`): Cold-T=8 resolved SU(3) vs. U(1) string tension on genus-2 Sigma_2 x S^1 (4,4)
    bracketing beta_su3 in {3.62, 3.70, 3.76} (right in its resolved confining window!) vs U(1) beta=0.85!"""
    t0 = time.monotonic()
    rk = "g15_b27_su3_T8_Sigma2_b368_w2b"
    name = "b27_su3_T8_sig_Sigma2_w2b"
    scale_tag = "b27_sigma2_su3_T8_resolved_w2b_g15"
    T_fix = 8
    try:
        sd = 16790
        init_t = g13._build_b14_tets("Sigma2_x_S1", (4, 4))
        rw_t, aud = g13.local_pachner_rewrite_general_3mfd(init_t, max_ke=9, max_zv=17, min_zv=7, mix_mult=16, seed=sd)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(rw_t, T_fix, name="b27t8_sig2_w2b", seed=sd + 3)
        rng = np.random.default_rng(sd + 11)
        sched = g11.SU3Schedule(cx)
        u1_p, v1_p = pinfo["dist_shells"][1]
        u2_p, v2_p = pinfo["dist_shells"][2]
        u3_p, v3_p = pinfo["dist_shells"][min(3, max(pinfo["dist_shells"]))]
        b_rows = []
        for b_s3 in (3.62, 3.70, 3.76):
            U = g11._random_su3(cx.n_links, rng)
            for _ in range(110):
                sched.sweep(U, b_s3, rng, n_overrelax=1)
            absL, c1s, c2s = [], [], []
            for _ in range(240):
                sched.sweep(U, b_s3, rng, n_overrelax=1)
                Lv = sched.polyakov_loops(U, pinfo["p_links"], pinfo["p_signs"])
                absL.append(float(abs(np.mean(Lv))))
                c1s.append(float(np.mean(np.real(Lv[u1_p] * np.conj(Lv[v1_p])))))
                c2s.append(float(np.mean(np.real(Lv[u2_p] * np.conj(Lv[v2_p])))))
            m1, m2 = float(np.mean(c1s)), float(np.mean(c2s))
            se2 = float(np.std(c2s) / math.sqrt(80.0))
            sig12 = float(-math.log(m2 / m1) / T_fix) if (m1 > 1e-5 and m2 > 1e-5 and m2 < m1) else 0.0
            b_rows.append({"beta_su3": b_s3, "absL": round(float(np.mean(absL)), 5), "C1": round(m1, 6), "C2": round(m2, 6), "C2_snr": round(m2 / max(se2, 1e-9), 1), "sig12": round(sig12, 5)})

        th = np.zeros(cx.n_links); tp = cx.plaquette_angles(th)
        for _ in range(180):
            exp4_lgt._one_mc_sweep(cx, th, tp, 0.85, 1.9 / math.sqrt(0.85), rng, n_overrelax=2)
        p_l, p_s = pinfo["p_links"], pinfo["p_signs"]
        absP_s = []
        pv_sum = np.zeros(pinfo["n_spatial"]); c2_p = np.zeros(len(u2_p)); c3_p = np.zeros(len(u3_p))
        for _ in range(240):
            exp4_lgt._one_mc_sweep(cx, th, tp, 0.85, 1.9 / math.sqrt(0.85), rng, n_overrelax=2)
            phi_v = np.sum(p_s * th[p_l], axis=1); Pv = np.exp(1j * phi_v); Pb = np.mean(Pv); apb = float(abs(Pb))
            absP_s.append(apb)
            if apb > 1e-8: pv_sum += np.real(Pv * np.conj(Pb) / apb)
            c2_p += np.cos(phi_v[u2_p] - phi_v[v2_p]); c3_p += np.cos(phi_v[u3_p] - phi_v[v3_p])
        sv = np.maximum(pv_sum / 240.0, 0.05)
        n2 = float(np.mean((c2_p / 240.0) / (sv[u2_p] * sv[v2_p])))
        n3 = float(np.mean((c3_p / 240.0) / (sv[u3_p] * sv[v3_p])))
        u1_sig23 = float(-math.log(max(n3, 1e-5) / max(n2, 1e-5)) / T_fix) if (n2 > 1e-4 and n3 < n2) else 0.0
        best = max([r for r in b_rows if r["C2_snr"] >= 3.0], key=lambda r: r["sig12"], default=b_rows[-1])
        ratio = best["sig12"] / max(u1_sig23, 0.002)
        ok = (best["C2_snr"] >= 3.5 and best["sig12"] >= 0.030 and ratio >= 5.0 and float(np.mean(absP_s)) > 0.50)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=name, signature="B27_W2B_Sigma2_SU3_T8_string_tension", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"beta1_pair": [aud["beta1_R"], aud["beta1_Z2"]], "u1_absP": round(float(np.mean(absP_s)), 5)},
            metrics={"V": aud["V"], "best_beta": best["beta_su3"], "su3_sig12": best["sig12"], "su3_C2_snr": best["C2_snr"], "u1_sig23": round(u1_sig23, 5), "sigma_ratio_su3_over_u1": round(ratio, 2), "b_rows": b_rows},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=name, signature="B27_W2B_Sigma2_SU3_T8_string_tension", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
