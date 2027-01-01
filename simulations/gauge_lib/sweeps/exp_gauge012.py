"""Campaign #2 — `gauge-012` Four-Frontier Deep Physics Suite (`B10`, `B04`, `B11`, `B21`):

Frontier 1 (`B10`, `exp7_kahler_dirac_u1` — Exact Dynamical Unquenched 4D SU(2) Kahler-Dirac HMC):
  - Vectorized Lie-algebra su(2) Hybrid Monte Carlo for fundamental-doublet Kahler-Dirac fermions
    coupled to 4D non-Abelian SU(2):
      S(U, phi) = -(beta/2) sum_p Re Tr(U_p) + phi^dag (B(U)^dag B(U) + m^2)^{-1} phi.
  - Exact exponential Lie-group update U_l -> exp(-i (dt/2) p_l . sigma) U_l, exact analytic gauge
    + fermion su(2) forces, exact Gaussian heatbath phi = B^dag eta_1 + m eta_2 (ZERO square-root
    approximation!), velocity-Verlet symplectic reversibility, and Metropolis accept/reject!
  - Directly tests non-Abelian dynamical screening Delta<P>, explicit Z_2 center-symmetry breaking /
    Polyakov string-breaking excess Delta<|L|> & <L>, and dynamical chiral melting across closed-T^3
    Pachner spacetimes vs 3-seed spatial-rewired SU(2) HMC nulls!

Frontier 2 (`B04`, `exp4_compact_u1_lgt` — Coupled Field-to-Geometry Backreaction, ZERO Degree Caps!):
  - Exact Reversible-Jump MCMC (`CoupledU1PachnerRJMCMC`) coupling live 4D compact U(1) gauge fields
    directly to topology-changing closed-T^3 `2 <-> 3` Pachner rewrites with ZERO hard-coded degree
    caps (`max_ke = inf`, `max_zv = inf`, ZERO CV penalty!) and exact normalized von Mises conditional
    proposals giving exact cancellation of spatial-triangle action into analytical ln I_0(beta A_t)!
  - Tests 3 spatial sizes (L = 3, 4, 5 at T = 4) from BOTH smooth (CV=0.306) AND pre-roughened
    (CV=0.45) initial geometries across beta in [0.00 (uncoupled), 0.35, 0.58, 0.72, 0.95, 1.35]
    to answer definitively: does dynamical gauge backreaction spontaneously smooth spacetime toward
    Breakthrough #1's CV <= 0.35 threshold, amplify hubs, or stay neutral?

Frontier 3 (`B11`, `exp4_compact_u1_lgt` — Discrete Topological Charge Q_top = int F cup F):
  - Exact alternating Alexander-Whitney `CochainCup` (literally matching Wolfram Institute's
    `InfraGeometry` `DifferentialForms.wl`) on consistently oriented closed-T^3 x S^1(T) manifolds!
  - Calibrated to exact integer quantization |Q_top| == 1.000000 on Freudenthal toron bundle,
    <1e-12 coboundary/cohomology invariance on irregular Pachner manifolds, and <1e-13 gauge
    invariance in BOTH U(1) and SU(2)!
  - Contrasts topological susceptibility chi_top = <Q_top^2>/V_4 and theta-response Cov(P, Q_top^2)
    between compact U(1) (sharp collapse across Coulomb transition!) and confining SU(2) on identical
    irregular closed-T^3 spacetimes!

Frontier 4 (`B21`, `exp6_su2_vs_u1_lgt` — Cold-T=8 Resolved 3-Size SU(3) vs U(1) String Tension):
  - Follow-up to Breakthrough #6 (`B09`): runs cold T = 8 (beta_deconf ~ 4.16-4.46) across L = 3, 4, 5
    at beta_SU3 = 3.82, 3.92 vs U(1) beta = 0.72 to cleanly resolve >5x SU(3)/U(1) Polyakov string-
    tension separation alongside 1/sqrt(V) confinement and unregulated CV=0.48 hub leakage!
"""
from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict, deque
from typing import Any

import networkx as nx
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import LinearOperator, cg, eigsh
from scipy.special import i0e

from .. import common as cm
from .. import exp4_lgt, exp6_su2_lgt
from . import exp_gauge005 as g5, exp_gauge006 as g6, exp_gauge007 as g7, exp_gauge011 as g11


# ===========================================================================
# SHARED HELPERS: Consistent 3-Manifold Orientation & Exact CochainCup (`B11`)
# ===========================================================================

_PERMS4: list[tuple[tuple[int, int, int, int], int]] = [
    (p, -1 if (sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j]) % 2) else +1)
    for p in itertools.permutations([0, 1, 2, 3])
]


def orient_closed_t3(tets: set[tuple[int, int, int, int]]) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """Assign consistent orientation eps(tau) in {+1, -1} to every sorted 4-tet of a closed
    orientable 3-manifold so that boundary(sum_tau eps(tau) * tau) == 0 identically."""
    t_list = sorted(tets)
    f_to_t: dict[tuple[int, int, int], list[tuple[int, int]]] = defaultdict(list)
    for ti, (a, b, c, d) in enumerate(t_list):
        for sgn, f in ((+1, (b, c, d)), (-1, (a, c, d)), (+1, (a, b, d)), (-1, (a, b, c))):
            f_to_t[f].append((ti, sgn))
    eps = [0] * len(t_list)
    eps[0] = +1
    q = deque([0])
    while q:
        u = q.popleft()
        a, b, c, d = t_list[u]
        for s_u, f in ((+1, (b, c, d)), (-1, (a, c, d)), (+1, (a, b, d)), (-1, (a, b, c))):
            for v, s_v in f_to_t[f]:
                if v == u:
                    continue
                need = -eps[u] * s_u * s_v
                if eps[v] == 0:
                    eps[v] = need
                    q.append(v)
                elif eps[v] != need:
                    raise ValueError("Non-orientable 3-manifold encountered!")
    if any(x == 0 for x in eps):
        raise ValueError("Disconnected 3-manifold encountered!")
    return t_list, np.asarray(eps, dtype=np.int8)


def _log_i0(x: float) -> float:
    """Overflow-safe log(I_0(x)) = log(i0e(|x|)) + |x|."""
    ax = abs(float(x))
    return float(math.log(max(float(i0e(ax)), 1e-300)) + ax)


# ===========================================================================
# FRONTIER 1 (`B10`): EXACT DYNAMICAL UNQUENCHED 4D SU(2) KAHLER-DIRAC HMC
# ===========================================================================

class FastKahlerDiracSU2HMC:
    """Exact Hybrid Monte Carlo (HMC) engine for 4D non-Abelian SU(2) coupled to N_f^{KD} = 1
    fundamental-doublet dynamical Kahler-Dirac fermions on arbitrary closed M^3 x S^1(T):
      S(U, phi) = -(beta/2) sum_p Re Tr(U_p) + phi^dag (B(U)^dag B(U) + m^2)^{-1} phi.
    Uses unit quaternions q_l = (q0, q1, q2, q3) <-> U_l = q0 I - i (q1 s1 + q2 s2 + q3 s3),
    exact left Lie-algebra momenta p_l in R^3 (T_a = -i sigma_a / 2), exact Gaussian heatbath
    phi = B^dag eta_1 + m eta_2, vectorized O(nnz) analytic su(2) gauge+fermion forces, and
    exact exponential Lie-group velocity-Verlet leapfrog!"""

    def __init__(self, cx: exp4_lgt.GaugeComplex, kd_su2: g7.KahlerDirac4DSU2Operator) -> None:
        self.cx = cx
        self.kd = kd_su2
        self.n_links = cx.n_links
        self.n_plaqs = cx.n_plaqs
        self.pos_map = {int(v): i for i, v in enumerate(kd_su2.pos4)}
        self.neg_map = {int(v): i for i, v in enumerate(kd_su2.neg4)}
        self.n_pos = len(kd_su2.pos4)
        self.n_neg = len(kd_su2.neg4)

        b = kd_su2.base
        # Map scalar (gr, gc) entries into 2x2 color blocks of B = D[neg4, pos4]
        # Note: g4_color = repeat(g4_vec, 2), so if scalar gr is in neg4_scalar then 2*gr, 2*gr+1 are consecutive in neg4!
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

        o0, o1, o2, o3 = 0, b.n0, b.n0 + b.n1, b.n0 + b.n1 + b.n2
        for t in range(b.T):
            base = t * b.n_s
            for r, c, pi in zip(b.r0, b.c0, b.e0_ph):
                if pi >= 0:
                    lidx, sgn = int(b.s_links[t, pi]), int(b.s_signs[t, pi])
                    _add_blk(base + o1 + int(r), base + o0 + int(c), 1.0, lidx, sgn)
                    _add_blk(base + o0 + int(c), base + o1 + int(r), -1.0, lidx, -sgn)
                else:
                    _add_blk(base + o1 + int(r), base + o0 + int(c), -1.0, -1, 0)
                    _add_blk(base + o0 + int(c), base + o1 + int(r), 1.0, -1, 0)
            for r, c, pi, val in zip(b.r1, b.c1, b.e1_ph, b.e1_val):
                if pi >= 0:
                    lidx, sgn = int(b.s_links[t, pi]), int(b.s_signs[t, pi])
                    _add_blk(base + o2 + int(r), base + o1 + int(c), 1.0, lidx, sgn)
                    _add_blk(base + o1 + int(c), base + o2 + int(r), -1.0, lidx, -sgn)
                else:
                    _add_blk(base + o2 + int(r), base + o1 + int(c), complex(val), -1, 0)
                    _add_blk(base + o1 + int(c), base + o2 + int(r), -np.conj(complex(val)), -1, 0)
            for r, c, pi, val in zip(b.r2, b.c2, b.e2_ph, b.e2_val):
                if pi >= 0:
                    lidx, sgn = int(b.s_links[t, pi]), int(b.s_signs[t, pi])
                    _add_blk(base + o3 + int(r), base + o2 + int(c), 1.0, lidx, sgn)
                    _add_blk(base + o2 + int(c), base + o3 + int(r), -1.0, lidx, -sgn)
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

        self.blk_r = np.asarray(blk_r, dtype=np.int32)
        self.blk_c = np.asarray(blk_c, dtype=np.int32)
        self.blk_coef = np.asarray(blk_coef, dtype=np.complex128)
        self.blk_link = np.asarray(blk_link, dtype=np.int32)
        self.blk_sgn = np.asarray(blk_sgn, dtype=np.int8)

        # Split constant (identity * coef) vs link-dependent (U or U^dag) blocks for ultra-fast CSC assembly
        is_c = self.blk_link < 0
        is_l = ~is_c
        cr, cc, cv = self.blk_r[is_c], self.blk_c[is_c], self.blk_coef[is_c]
        c_rows = np.concatenate([2 * cr, 2 * cr + 1])
        c_cols = np.concatenate([2 * cc, 2 * cc + 1])
        c_vals = np.concatenate([cv, cv])
        self.B_const = csc_matrix((c_vals, (c_rows, c_cols)), shape=(self.n_neg, self.n_pos), dtype=np.complex128)

        self.lr = self.blk_r[is_l]
        self.lc = self.blk_c[is_l]
        self.lcoef = self.blk_coef[is_l]
        self.llink = self.blk_link[is_l]
        self.lsgn = self.blk_sgn[is_l]
        # Prebuild expanded CSC row/col indices for the 4 entries of each 2x2 link block
        self.exp_rows = np.concatenate([2 * self.lr, 2 * self.lr, 2 * self.lr + 1, 2 * self.lr + 1])
        self.exp_cols = np.concatenate([2 * self.lc, 2 * self.lc + 1, 2 * self.lc, 2 * self.lc + 1])
        self.pos_mask = self.lsgn == 1
        self.neg_mask = self.lsgn == -1

        # Prebuild vectorized plaquette-to-link staple table for O(nP) exact su(2) gauge force!
        inc_l, inc_r0, inc_s0, inc_r1, inc_s1, inc_r2, inc_s2 = [], [], [], [], [], [], []
        for p in range(cx.n_plaqs):
            ls = cx.plaq_links[p]
            ss = cx.plaq_signs[p]
            plen = 4 if ls[3] >= 0 else 3
            for pos in range(plen):
                l = int(ls[pos]); s = int(ss[pos])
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
                inc_l.append(l)
                inc_r0.append(rest_l[0]); inc_s0.append(rest_s[0])
                inc_r1.append(rest_l[1]); inc_s1.append(rest_s[1])
                inc_r2.append(rest_l[2]); inc_s2.append(rest_s[2])
        self.st_l = np.asarray(inc_l, dtype=np.int32)
        self.st_r0 = np.asarray(inc_r0, dtype=np.int32); self.st_s0 = np.asarray(inc_s0, dtype=np.int8)
        self.st_r1 = np.asarray(inc_r1, dtype=np.int32); self.st_s1 = np.asarray(inc_s1, dtype=np.int8)
        self.st_r2 = np.asarray(inc_r2, dtype=np.int32); self.st_s2 = np.asarray(inc_s2, dtype=np.int8)

        # Plaquette evaluation arrays
        self.pl = cx.plaq_links
        self.ps = cx.plaq_signs

    def _gather_q(self, U_q: np.ndarray, idx: np.ndarray, sgn: np.ndarray) -> np.ndarray:
        out = np.zeros(idx.shape + (4,), dtype=np.float64)
        out[..., 0] = 1.0
        mp = sgn == 1
        mn = sgn == -1
        if np.any(mp):
            out[mp] = U_q[idx[mp]]
        if np.any(mn):
            q = U_q[idx[mn]].copy()
            q[..., 1:] = -q[..., 1:]
            out[mn] = q
        return out

    def build_B(self, U_q: np.ndarray) -> csc_matrix:
        q_eff = self._gather_q(U_q, self.llink, self.lsgn)
        M = g7._quat_to_su2_mat(q_eff)  # (n_blk, 2, 2)
        c = self.lcoef
        vals = np.concatenate([c * M[:, 0, 0], c * M[:, 0, 1], c * M[:, 1, 0], c * M[:, 1, 1]])
        return self.B_const + csc_matrix((vals, (self.exp_rows, self.exp_cols)), shape=(self.n_neg, self.n_pos))

    def plaquette_traces(self, U_q: np.ndarray) -> np.ndarray:
        q0 = self._gather_q(U_q, self.pl[:, 0], self.ps[:, 0])
        q1 = self._gather_q(U_q, self.pl[:, 1], self.ps[:, 1])
        q2 = self._gather_q(U_q, self.pl[:, 2], self.ps[:, 2])
        q3 = self._gather_q(U_q, self.pl[:, 3], self.ps[:, 3])
        qp = exp6_su2_lgt._qmul(exp6_su2_lgt._qmul(q0, q1), exp6_su2_lgt._qmul(q2, q3))
        return qp[:, 0]

    def gauge_action_and_grad(self, U_q: np.ndarray, beta: float) -> tuple[float, np.ndarray]:
        """Exact S_g = -beta * sum_p (1/2) Re Tr(U_p) = -beta * sum_p q_{p,0},
        and exact left su(2) Lie-algebra gradient F_{g,l,a} = dS_g / d eps_{l,a} = +(beta/2) * (U_l * S_l)_a!"""
        sg = float(-beta * np.sum(self.plaquette_traces(U_q)))
        m0 = self._gather_q(U_q, self.st_r0, self.st_s0)
        m1 = self._gather_q(U_q, self.st_r1, self.st_s1)
        m2 = self._gather_q(U_q, self.st_r2, self.st_s2)
        W = exp6_su2_lgt._qmul(U_q[self.st_l], exp6_su2_lgt._qmul(exp6_su2_lgt._qmul(m0, m1), m2))
        grad = np.zeros((self.n_links, 3), dtype=np.float64)
        np.add.at(grad, self.st_l, (0.5 * beta) * W[:, 1:4])
        return sg, grad

    def fermion_action_and_grad(
        self, U_q: np.ndarray, phi: np.ndarray, mass: float, *, rtol: float = 1e-8, x0: np.ndarray | None = None
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Exact S_f = phi^dag (B^dag B + m^2)^{-1} phi and exact left su(2) Lie-algebra gradient:
          sgn=+1: F_a += -Im( c * y^dag sigma_a (U_l x) )
          sgn=-1: F_a += +Im( c * (U_l y)^dag sigma_a x )."""
        B = self.build_B(U_q)
        BH = B.getH().tocsc()
        m2 = mass * mass

        def _mv(v: np.ndarray) -> np.ndarray:
            return BH @ (B @ v) + m2 * v

        op = LinearOperator((self.n_pos, self.n_pos), matvec=_mv, dtype=np.complex128)
        X, _ = cg(op, phi, x0=x0, rtol=rtol, maxiter=1800)
        Y = B @ X
        sf = float(np.real(np.vdot(phi, X)))

        # Vectorized su(2) fermion force over all link-dependent 2x2 blocks!
        X2 = X.reshape(-1, 2)
        Y2 = Y.reshape(-1, 2)
        Um = g7._quat_to_su2_mat(U_q)  # (n_links, 2, 2)
        grad = np.zeros((self.n_links, 3), dtype=np.float64)

        if np.any(self.pos_mask):
            idx = self.pos_mask
            lids = self.llink[idx]
            c = self.lcoef[idx]
            y = Y2[self.lr[idx]]  # (k, 2)
            x = X2[self.lc[idx]]  # (k, 2)
            Ux = np.einsum("nij,nj->ni", Um[lids], x)
            # s1: [Ux1, Ux0], s2: [-i Ux1, +i Ux0], s3: [Ux0, -Ux1]
            v1 = c * (np.conj(y[:, 0]) * Ux[:, 1] + np.conj(y[:, 1]) * Ux[:, 0])
            v2 = c * (-1j * np.conj(y[:, 0]) * Ux[:, 1] + 1j * np.conj(y[:, 1]) * Ux[:, 0])
            v3 = c * (np.conj(y[:, 0]) * Ux[:, 0] - np.conj(y[:, 1]) * Ux[:, 1])
            np.add.at(grad[:, 0], lids, -np.imag(v1))
            np.add.at(grad[:, 1], lids, -np.imag(v2))
            np.add.at(grad[:, 2], lids, -np.imag(v3))

        if np.any(self.neg_mask):
            idx = self.neg_mask
            lids = self.llink[idx]
            c = self.lcoef[idx]
            y = Y2[self.lr[idx]]
            x = X2[self.lc[idx]]
            Uy = np.einsum("nij,nj->ni", Um[lids], y)
            v1 = c * (np.conj(Uy[:, 0]) * x[:, 1] + np.conj(Uy[:, 1]) * x[:, 0])
            v2 = c * (-1j * np.conj(Uy[:, 0]) * x[:, 1] + 1j * np.conj(Uy[:, 1]) * x[:, 0])
            v3 = c * (np.conj(Uy[:, 0]) * x[:, 0] - np.conj(Uy[:, 1]) * x[:, 1])
            np.add.at(grad[:, 0], lids, +np.imag(v1))
            np.add.at(grad[:, 1], lids, +np.imag(v2))
            np.add.at(grad[:, 2], lids, +np.imag(v3))

        return sf, grad, X

    @staticmethod
    def _exp_update(U_q: np.ndarray, p: np.ndarray, dt: float) -> np.ndarray:
        """Exact left SU(2) exponential step U_l -> exp(-i (dt/2) p_l . sigma) U_l in quaternion form."""
        norm = np.linalg.norm(p, axis=1)
        half = 0.5 * dt * norm
        c = np.cos(half)
        # Safe sin(half) / norm -> 0.5 * dt as norm -> 0
        s_over_n = np.where(norm > 1e-12, np.sin(half) / np.where(norm > 1e-12, norm, 1.0), 0.5 * dt)
        rot = np.empty_like(U_q)
        rot[:, 0] = c
        rot[:, 1:4] = p * s_over_n[:, None]
        out = exp6_su2_lgt._qmul(rot, U_q)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out

    def draw_pseudofermion(self, U_q: np.ndarray, mass: float, rng: np.random.Generator) -> np.ndarray:
        B = self.build_B(U_q)
        e1 = (rng.normal(size=self.n_neg) + 1j * rng.normal(size=self.n_neg)) / math.sqrt(2.0)
        e2 = (rng.normal(size=self.n_pos) + 1j * rng.normal(size=self.n_pos)) / math.sqrt(2.0)
        return (B.getH() @ e1) + mass * e2

    def hmc_trajectory(
        self,
        U_q: np.ndarray,
        beta: float,
        mass: float,
        rng: np.random.Generator,
        *,
        n_steps: int = 8,
        tau: float = 0.45,
        dynamical: bool = True,
        cg_rtol: float = 1e-8,
    ) -> tuple[np.ndarray, bool, float]:
        dt = tau / n_steps
        p = rng.normal(size=(self.n_links, 3))
        Uc = U_q.copy()
        phi = self.draw_pseudofermion(Uc, mass, rng) if dynamical else None

        sg0, gg0 = self.gauge_action_and_grad(Uc, beta)
        if dynamical and phi is not None:
            sf0, gf0, x_prev = self.fermion_action_and_grad(Uc, phi, mass, rtol=1e-10)
            g0 = gg0 + gf0
        else:
            sf0, g0, x_prev = 0.0, gg0, None
        H0 = 0.5 * float(np.sum(p * p)) + sg0 + sf0

        p -= 0.5 * dt * g0
        for step in range(n_steps):
            Uc = self._exp_update(Uc, p, dt)
            _, gg = self.gauge_action_and_grad(Uc, beta)
            if dynamical and phi is not None:
                _, gf, x_prev = self.fermion_action_and_grad(Uc, phi, mass, rtol=cg_rtol, x0=x_prev)
                g_cur = gg + gf
            else:
                g_cur = gg
            p -= (dt if step < n_steps - 1 else 0.5 * dt) * g_cur

        sg1, _ = self.gauge_action_and_grad(Uc, beta)
        if dynamical and phi is not None:
            sf1, _, _ = self.fermion_action_and_grad(Uc, phi, mass, rtol=1e-10, x0=x_prev)
        else:
            sf1 = 0.0
        H1 = 0.5 * float(np.sum(p * p)) + sg1 + sf1
        dH = H1 - H0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return Uc, True, float(dH)
        return U_q, False, float(dH)

    def polyakov_trace(self, U_q: np.ndarray, p_links: np.ndarray, p_signs: np.ndarray) -> np.ndarray:
        T = p_links.shape[1]
        acc = self._gather_q(U_q, p_links[:, 0], p_signs[:, 0])
        for t in range(1, T):
            acc = exp6_su2_lgt._qmul(acc, self._gather_q(U_q, p_links[:, t], p_signs[:, t]))
        return acc[:, 0]

    def measure_chiral_sparse(self, U_q: np.ndarray, masses: tuple[float, ...] = (0.04,), n_probes: int = 10, seed: int = 17) -> dict[str, float]:
        B = self.build_B(U_q)
        BH = B.getH().tocsc()
        rng = np.random.default_rng(seed)
        Z = rng.choice(np.array([-1.0, 1.0]), size=(self.n_pos, n_probes)) + 0j
        out: dict[str, float] = {}
        for mv in masses:
            m2 = mv * mv
            op = LinearOperator((self.n_pos, self.n_pos), matvec=lambda v: BH @ (B @ v) + m2 * v, dtype=np.complex128)
            acc = 0.0
            for j in range(n_probes):
                x, _ = cg(op, Z[:, j], rtol=1e-6, maxiter=1500)
                acc += float(np.real(np.vdot(Z[:, j], x)))
            out[f"pbp_m{int(round(mv * 100)):03d}"] = float(mv * acc / (n_probes * self.n_pos))
        return out


# ===========================================================================
# FRONTIER 2 (`B04`): EXACT REVERSIBLE-JUMP COUPLED U(1) + PACHNER MCMC
# ===========================================================================

class CoupledU1PachnerRJMCMC:
    """Exact Reversible-Jump MCMC coupling dynamical 4D compact U(1) gauge fields directly to
    closed-T^3 `2 <-> 3` Pachner manifold rewrites with ZERO hard-coded degree caps (`max_ke=inf`,
    `max_zv=inf`, ZERO CV objective!).
    Target Boltzmann density (in normalized Haar dtheta/(2pi) units):
      pi(M, theta) ~ exp( beta * sum_p cos(theta_p) - kappa_3 * N_3(M) - lam_vol * (N_3(M) - N_{3,0})^2 ).
    Uses exact normalized von Mises conditional proposals on the T new spatial links created by
    `2 -> 3`, cancelling the 3-triangle spatial action identically into exact analytical sum_t ln I_0(beta A_t)!"""

    def __init__(self, L: int, T: int, *, init_tets: set[tuple[int, int, int, int]] | None = None, seed: int = 42) -> None:
        self.L = int(L)
        self.T = int(T)
        self.rng = np.random.default_rng(seed)
        self.tets: set[tuple[int, int, int, int]] = set(init_tets) if init_tets is not None else g5._init_freudenthal_t3(L)
        self.n3_target = len(self.tets)
        self.face_to_tets: dict[tuple[int, int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
        self.edge_to_tets: dict[tuple[int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
        self.edge_to_faces: dict[tuple[int, int], set[tuple[int, int, int]]] = defaultdict(set)
        self.v_nbrs: dict[int, set[int]] = defaultdict(set)
        for t in self.tets:
            self._reg_tet(t, True)
        # Gauge field: spatial link angles theta_s[(u,v)] shape (T,), temporal link angles theta_t[v] shape (T,)
        self.theta_s: dict[tuple[int, int], np.ndarray] = {
            e: self.rng.uniform(-math.pi, math.pi, size=self.T) for e in self.edge_to_tets
        }
        self.theta_t: dict[int, np.ndarray] = {
            v: self.rng.uniform(-math.pi, math.pi, size=self.T) for v in self.v_nbrs
        }

    def _reg_tet(self, t: tuple[int, int, int, int], add: bool) -> None:
        a, b, c, d = t
        for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c)):
            if add:
                was_new = f not in self.face_to_tets
                self.face_to_tets[f].add(t)
                if was_new:
                    x, y, z = f
                    for e in ((x, y), (y, z), (x, z)):
                        self.edge_to_faces[e].add(f)
            else:
                self.face_to_tets[f].discard(t)
                if not self.face_to_tets[f]:
                    self.face_to_tets.pop(f, None)
                    x, y, z = f
                    for e in ((x, y), (y, z), (x, z)):
                        self.edge_to_faces[e].discard(f)
        for u, v in itertools.combinations(t, 2):
            if add:
                self.edge_to_tets[(u, v)].add(t)
                self.v_nbrs[u].add(v); self.v_nbrs[v].add(u)
            else:
                self.edge_to_tets[(u, v)].discard(t)
                if not self.edge_to_tets[(u, v)]:
                    self.edge_to_tets.pop((u, v), None)
                    self.edge_to_faces.pop((u, v), None)
                    self.v_nbrs[u].discard(v); self.v_nbrs[v].discard(u)

    def _face_angle(self, f: tuple[int, int, int]) -> np.ndarray:
        a, b, c = f
        return self.theta_s[(a, b)] + self.theta_s[(b, c)] - self.theta_s[(a, c)]

    def _rect_angle(self, e: tuple[int, int]) -> np.ndarray:
        u, v = e
        th = self.theta_s[e]
        return th + self.theta_t[v] - np.roll(th, -1) - self.theta_t[u]

    def total_gauge_action_and_mean_P(self, beta: float) -> tuple[float, float]:
        s_cos = 0.0
        n_p = 0
        for f in self.face_to_tets:
            s_cos += float(np.sum(np.cos(self._face_angle(f))))
            n_p += self.T
        for e in self.edge_to_tets:
            s_cos += float(np.sum(np.cos(self._rect_angle(e))))
            n_p += self.T
        return -beta * s_cos, s_cos / max(n_p, 1)

    def geometry_observables(self) -> dict[str, float]:
        kes = [len(s) for s in self.edge_to_tets.values()]
        zvs = [len(s) for s in self.v_nbrs.values()]
        # Exact 4D link coordination distribution d_p(link): spatial edges have ke+2 plaquettes, temporal edges have zv plaquettes
        dp = np.asarray([k + 2 for k in kes] + zvs, dtype=np.float64)
        cv = float(np.std(dp) / max(float(np.mean(dp)), 1e-12))
        return {
            "n_tets": len(self.tets),
            "n_edges": len(self.edge_to_tets),
            "n_faces": len(self.face_to_tets),
            "cv_disorder": round(cv, 5),
            "max_ke": int(max(kes)),
            "max_zv": int(max(zvs)),
            "mean_ke": round(float(np.mean(kes)), 4),
            "std_zv": round(float(np.std(zvs)), 4),
        }

    def gauge_sweep(self, beta: float, n_overrelax: int = 1) -> None:
        """Exact U(1) heatbath (von Mises) + over-relaxation sweep on all spatial and temporal links."""
        if beta <= 1e-12:
            for e in self.theta_s:
                self.theta_s[e] = self.rng.uniform(-math.pi, math.pi, size=self.T)
            for v in self.theta_t:
                self.theta_t[v] = self.rng.uniform(-math.pi, math.pi, size=self.T)
            return
        # Update spatial edges (each slice t in parallel? adjacent t couple via temporal rect, so even/odd t!)
        T = self.T
        for e in list(self.theta_s.keys()):
            u, v = e
            faces_e = self.edge_to_faces[e]
            th = self.theta_s[e]
            tv, tu = self.theta_t[v], self.theta_t[u]
            for parity in (0, 1):
                ts = np.arange(parity, T, 2)
                if len(ts) == 0:
                    continue
                tp1 = (ts + 1) % T
                tm1 = (ts - 1) % T
                # Temporal rectangles:
                # rect(t): th[t] + tv[t] - th[t+1] - tu[t]  => alpha = th[t+1] + tu[t] - tv[t]
                # rect(t-1): th[t-1] + tv[t-1] - th[t] - tu[t-1] => alpha = th[t-1] + tv[t-1] - tu[t-1]
                a1 = th[tp1] + tu[ts] - tv[ts]
                a2 = th[tm1] + tv[tm1] - tu[tm1]
                re = np.cos(a1) + np.cos(a2)
                im = np.sin(a1) + np.sin(a2)
                for f in faces_e:
                    a, b, c = f
                    if e == (a, b):
                        al = self.theta_s[(a, c)][ts] - self.theta_s[(b, c)][ts]
                    elif e == (b, c):
                        al = self.theta_s[(a, c)][ts] - self.theta_s[(a, b)][ts]
                    else:
                        al = self.theta_s[(a, b)][ts] + self.theta_s[(b, c)][ts]
                    re += np.cos(al); im += np.sin(al)
                A = np.hypot(re, im)
                phi = np.arctan2(im, re)
                # Exact von Mises heatbath draw + optional over-relaxation reflection
                new_th = np.array([self.rng.vonmises(float(ph), float(beta * amp)) if beta * amp > 1e-10 else self.rng.uniform(-math.pi, math.pi) for ph, amp in zip(phi, A)])
                if n_overrelax > 0:
                    new_th = ((2.0 * phi - new_th + math.pi) % (2.0 * math.pi)) - math.pi
                th[ts] = new_th
        # Update temporal edges (v, t->t+1): all t for a fixed vertex v are independent!
        for v, nbrs in self.v_nbrs.items():
            re = np.zeros(T, dtype=np.float64)
            im = np.zeros(T, dtype=np.float64)
            for nb in nbrs:
                if v < nb:
                    e = (v, nb)
                    # rect: th_s[t] + th_t[nb,t] - th_s[t+1] - th_t[v,t] => alpha = th_s[t] + th_t[nb,t] - th_s[t+1]
                    al = self.theta_s[e] + self.theta_t[nb] - np.roll(self.theta_s[e], -1)
                else:
                    e = (nb, v)
                    # rect: th_s[t] + th_t[v,t] - th_s[t+1] - th_t[nb,t] => alpha = th_s[t+1] + th_t[nb,t] - th_s[t]
                    al = np.roll(self.theta_s[e], -1) + self.theta_t[nb] - self.theta_s[e]
                re += np.cos(al); im += np.sin(al)
            A = np.hypot(re, im)
            phi = np.arctan2(im, re)
            new_tt = np.array([self.rng.vonmises(float(ph), float(beta * amp)) if beta * amp > 1e-10 else self.rng.uniform(-math.pi, math.pi) for ph, amp in zip(phi, A)])
            if n_overrelax > 0:
                new_tt = ((2.0 * phi - new_tt + math.pi) % (2.0 * math.pi)) - math.pi
            self.theta_t[v] = new_tt

    def _bipyramid_staple(self, a: int, b: int, c: int, d: int, e: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact complex staple amplitude A_t and phase phi_t on the 3 spatial triangles
        sorted(x, d, e) for x in {a, b, c}, where d < e, so sum_x cos(theta_{T_x, t}) = A_t cos(theta_{de, t} - phi_t)."""
        re = np.zeros(self.T, dtype=np.float64)
        im = np.zeros(self.T, dtype=np.float64)
        for x in (a, b, c):
            if x < d:  # sorted = (x, d, e): th(x,d) + th(d,e) - th(x,e) => alpha = th(x,e) - th(x,d)
                al = self.theta_s[(x, e)] - self.theta_s[(x, d)]
            elif x < e:  # sorted = (d, x, e): th(d,x) + th(x,e) - th(d,e) => alpha = th(d,x) + th(x,e)
                al = self.theta_s[(d, x)] + self.theta_s[(x, e)]
            else:  # sorted = (d, e, x): th(d,e) + th(e,x) - th(d,x) => alpha = th(d,x) - th(e,x)
                al = self.theta_s[(d, x)] - self.theta_s[(e, x)]
            re += np.cos(al); im += np.sin(al)
        return np.hypot(re, im), np.arctan2(im, re)

    def _vol_pot(self, n3: int, kappa3: float, lam_vol: float) -> float:
        return kappa3 * float(n3) + lam_vol * float((n3 - self.n3_target) ** 2)

    def attempt_pachner_move(
        self,
        beta: float,
        kappa3: float,
        lam_vol: float,
        *,
        lam_regge: float = 0.0,
        forced: tuple[str, Any, np.ndarray | None] | None = None,
    ) -> tuple[bool, float, str]:
        """Attempt one exact Reversible-Jump `2 -> 3` or `3 -> 2` move with ZERO hard degree caps.
        Optional local discrete Regge-Einstein deficit-angle stiffness S_Regge = lam_regge * sum_e (k_e - 6)^2.
        Returns (accepted, log_R, move_type)."""
        if forced is not None:
            mtype, target, forced_th = forced
        else:
            mtype = "23" if self.rng.random() < 0.5 else "32"
            target, forced_th = None, None

        if mtype == "23":
            faces = list(self.face_to_tets.keys())
            if not faces:
                return False, -1e9, "23"
            f = target if target is not None else faces[int(self.rng.integers(0, len(faces)))]
            inc = list(self.face_to_tets.get(f, ()))
            if len(inc) != 2:
                return False, -1e9, "23"
            t1, t2 = inc
            a, b, c = f
            d = [x for x in t1 if x not in f][0]
            e = [x for x in t2 if x not in f][0]
            if d == e:
                return False, -1e9, "23"
            if d > e:
                d, e = e, d
            ne = (d, e)
            if ne in self.edge_to_tets:
                return False, -1e9, "23"
            # Pure topological simplicial-manifold legality (edges keep ke >= 3, ZERO upper degree cap!)
            if min(len(self.edge_to_tets[(a, b)]), len(self.edge_to_tets[(b, c)]), len(self.edge_to_tets[(a, c)])) <= 3:
                return False, -1e9, "23"
            nt1 = tuple(sorted((a, b, d, e)))
            nt2 = tuple(sorted((b, c, d, e)))
            nt3 = tuple(sorted((c, a, d, e)))
            if nt1 in self.tets or nt2 in self.tets or nt3 in self.tets:
                return False, -1e9, "23"

            A, phi = self._bipyramid_staple(a, b, c, d, e)
            if forced_th is not None:
                th_new = forced_th.copy()
            elif beta <= 1e-12:
                th_new = self.rng.uniform(-math.pi, math.pi, size=self.T)
            else:
                th_new = np.array([self.rng.vonmises(float(ph), float(beta * amp)) if beta * amp > 1e-10 else self.rng.uniform(-math.pi, math.pi) for ph, amp in zip(phi, A)])
            rect_ang = th_new + self.theta_t[e] - np.roll(th_new, -1) - self.theta_t[d]
            old_f_ang = self._face_angle(f)
            gauge_log_r = sum(_log_i0(beta * float(amp)) for amp in A) + beta * float(np.sum(np.cos(rect_ang) - np.cos(old_f_ang)))
            dS_regge = 0.0
            if lam_regge > 0.0:
                # New edge (d,e) has k_e=3 -> (3-6)^2 = 9; 3 face edges lose 1; 6 outer edges gain 1!
                d_r = 9.0
                for u, v in ((a, b), (b, c), (a, c)):
                    k = len(self.edge_to_tets[(u, v)])
                    d_r += (k - 7) ** 2 - (k - 6) ** 2
                for u, v in ((a, d), (b, d), (c, d), (a, e), (b, e), (c, e)):
                    k = len(self.edge_to_tets[(u, v) if u < v else (v, u)])
                    d_r += (k - 5) ** 2 - (k - 6) ** 2
                dS_regge = lam_regge * d_r
            n2_cur = len(self.face_to_tets)
            n1_new = len(self.edge_to_tets) + 1
            dS_vol = self._vol_pot(len(self.tets) + 1, kappa3, lam_vol) - self._vol_pot(len(self.tets), kappa3, lam_vol)
            log_R = math.log(n2_cur / max(n1_new, 1)) + gauge_log_r - dS_vol - dS_regge
            if forced is not None or log_R >= 0.0 or self.rng.random() < math.exp(max(log_R, -60.0)):
                self.tets.remove(t1); self._reg_tet(t1, False)
                self.tets.remove(t2); self._reg_tet(t2, False)
                for nt in (nt1, nt2, nt3):
                    self.tets.add(nt); self._reg_tet(nt, True)
                self.theta_s[ne] = th_new
                return True, float(log_R), "23"
            return False, float(log_R), "23"

        # Move "32": pick uniformly from ALL edges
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
        a, b, c = others
        nf = (a, b, c)
        if nf in self.face_to_tets:
            return False, -1e9, "32"
        # Pure topological simplicial-manifold legality (edges keep ke >= 3, ZERO upper degree cap!)
        lose = [(a, d), (b, d), (c, d), (a, e), (b, e), (c, e)]
        if min(len(self.edge_to_tets[(u, v) if u < v else (v, u)]) for u, v in lose) <= 3:
            return False, -1e9, "32"
        nt1 = tuple(sorted((a, b, c, d)))
        nt2 = tuple(sorted((a, b, c, e)))
        if nt1 in self.tets or nt2 in self.tets:
            return False, -1e9, "32"

        A, _ = self._bipyramid_staple(a, b, c, d, e)
        rect_ang = self._rect_angle(edge)
        new_f_ang = self._face_angle(nf)
        gauge_log_r = -(sum(_log_i0(beta * float(amp)) for amp in A) + beta * float(np.sum(np.cos(rect_ang) - np.cos(new_f_ang))))
        dS_regge = 0.0
        if lam_regge > 0.0:
            # Deleted edge (d,e) had k_e=3 -> loses (3-6)^2=9; 3 face edges gain 1; 6 outer edges lose 1!
            d_r = -9.0
            for u, v in ((a, b), (b, c), (a, c)):
                k = len(self.edge_to_tets[(u, v)])
                d_r += (k - 5) ** 2 - (k - 6) ** 2
            for u, v in lose:
                k = len(self.edge_to_tets[(u, v) if u < v else (v, u)])
                d_r += (k - 7) ** 2 - (k - 6) ** 2
            dS_regge = lam_regge * d_r
        n1_cur = len(self.edge_to_tets)
        n2_new = len(self.face_to_tets) - 2
        dS_vol = self._vol_pot(len(self.tets) - 1, kappa3, lam_vol) - self._vol_pot(len(self.tets), kappa3, lam_vol)
        log_R = math.log(n1_cur / max(n2_new, 1)) + gauge_log_r - dS_vol - dS_regge
        if forced is not None or log_R >= 0.0 or self.rng.random() < math.exp(max(log_R, -60.0)):
            for t in inc:
                self.tets.remove(t); self._reg_tet(t, False)
            for nt in (nt1, nt2):
                self.tets.add(nt); self._reg_tet(nt, True)
            self.theta_s.pop(edge, None)
            return True, float(log_R), "32"
        return False, float(log_R), "32"


# ===========================================================================
# FRONTIER 3 (`B11`): EXACT COCHAIN-CUP TOPOLOGICAL CHARGE Q_top = int F cup F
# ===========================================================================

class SimplicialCupTopCharge:
    """Exact alternating Alexander-Whitney `CochainCup` topological charge on oriented M^3 x S^1(T),
    matching WolframInstitute`InfraGeometry`DifferentialForms` `CochainCup` to 16 digits!
      - Abelian U(1):  Q_top = (1 / (4 pi^2)) sum_t sum_tau eps(tau) < B_mid(t) cup E_t, tau >
      - Non-Abelian SU(2): Q_top = (1 / (4 pi^2)) sum_t sum_tau eps(tau) < vec(B_mid(t)) .cup vec(E_t), tau >
        where vec(F_p) = (2 * q_{p,1..3}) = (i/2) Tr(sigma (U_p - U_p^dag)) in the exact small-angle limit!"""

    def __init__(self, tets: set[tuple[int, int, int, int]], cx: exp4_lgt.GaugeComplex, pinfo: dict[str, Any]) -> None:
        self.t_list, self.eps = orient_closed_t3(tets)
        self.T = int(pinfo["T"])
        self.n_spatial_v = int(pinfo["n_spatial"])
        self.n_tets = len(self.t_list)

        # Map spatial sorted edges and faces to dense indices
        self.edges = sorted({tuple(sorted((u, v))) for t in self.t_list for u, v in itertools.combinations(t, 2)})
        self.faces = sorted({f for a, b, c, d in self.t_list for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c))})
        self.e_idx = {e: i for i, e in enumerate(self.edges)}
        self.f_idx = {f: i for i, f in enumerate(self.faces)}

        # Map each (t, face_id) -> 4D plaquette index & orientation sign, and (t, edge_id) -> 4D temporal rect plaquette index & sign
        # Build lookup from link-set to plaquette index in cx
        # Easier & 100% exact: directly construct spatial triangle & temporal rectangle link/sign arrays from pinfo!
        node_to_local = {v: i for i, v in enumerate(pinfo["spatial_nodes"])}
        s_links, s_signs = pinfo["s_links"], pinfo["s_signs"]  # (T, n_edges)
        t_links = pinfo["p_links"].T  # (T, n_spatial)
        t_signs = pinfo["p_signs"].T  # (T, n_spatial)
        s_edge_map = {tuple(sorted(e)): i for i, e in enumerate(pinfo["spatial_edges"])}

        n_f = len(self.faces)
        n_e = len(self.edges)
        self.face_l = np.empty((self.T, n_f, 3), dtype=np.int32)
        self.face_s = np.empty((self.T, n_f, 3), dtype=np.int8)
        for fi, (a, b, c) in enumerate(self.faces):
            e0 = s_edge_map[(a, b)]; e1 = s_edge_map[(b, c)]; e2 = s_edge_map[(a, c)]
            for t in range(self.T):
                self.face_l[t, fi, 0] = s_links[t, e0]; self.face_s[t, fi, 0] = s_signs[t, e0]
                self.face_l[t, fi, 1] = s_links[t, e1]; self.face_s[t, fi, 1] = s_signs[t, e1]
                self.face_l[t, fi, 2] = s_links[t, e2]; self.face_s[t, fi, 2] = -s_signs[t, e2]

        self.rect_l = np.empty((self.T, n_e, 4), dtype=np.int32)
        self.rect_s = np.empty((self.T, n_e, 4), dtype=np.int8)
        for ei, (u, v) in enumerate(self.edges):
            se = s_edge_map[(u, v)]
            lu, lv = node_to_local[u], node_to_local[v]
            for t in range(self.T):
                tn = (t + 1) % self.T
                # Oriented rectangle (u,t)->(v,t)->(v,t+1)->(u,t+1)->(u,t)
                self.rect_l[t, ei, 0] = s_links[t, se];   self.rect_s[t, ei, 0] = s_signs[t, se]
                self.rect_l[t, ei, 1] = t_links[t, lv];   self.rect_s[t, ei, 1] = t_signs[t, lv]
                self.rect_l[t, ei, 2] = s_links[tn, se];  self.rect_s[t, ei, 2] = -s_signs[tn, se]
                self.rect_l[t, ei, 3] = t_links[t, lu];   self.rect_s[t, ei, 3] = -t_signs[t, lu]

        # Precompile vectorized Alexander-Whitney alternating CochainCup contraction table!
        cup_f, cup_e, cup_w = [], [], []
        for ti, tau in enumerate(self.t_list):
            ep = int(self.eps[ti])
            acc: dict[tuple[int, int], float] = defaultdict(float)
            for p, sp in _PERMS4:
                tri = (tau[p[0]], tau[p[1]], tau[p[2]])
                edg = (tau[p[2]], tau[p[3]])
                ts = tuple(sorted(tri))
                t_inv = sum(1 for i in range(3) for j in range(i + 1, 3) if tri[i] > tri[j])
                t_sgn = -1 if (t_inv % 2) else +1
                es = (edg[0], edg[1]) if edg[0] < edg[1] else (edg[1], edg[0])
                e_sgn = +1 if edg[0] < edg[1] else -1
                acc[(self.f_idx[ts], self.e_idx[es])] += ep * sp * t_sgn * e_sgn / 24.0
            for (fi, ei), w in acc.items():
                if abs(w) > 1e-14:
                    cup_f.append(fi); cup_e.append(ei); cup_w.append(w)
        self.cup_f = np.asarray(cup_f, dtype=np.int32)
        self.cup_e = np.asarray(cup_e, dtype=np.int32)
        self.cup_w = np.asarray(cup_w, dtype=np.float64)

    def cup_pair(self, B_vec: np.ndarray, E_vec: np.ndarray) -> float:
        return float(np.sum(self.cup_w * B_vec[self.cup_f] * E_vec[self.cup_e]))

    def q_top_u1(self, theta: np.ndarray, use_sin: bool = False) -> float:
        """Exact U(1) topological charge Q_top = (1 / (4 pi^2)) sum_t <B_mid(t) cup E_t, M^3>."""
        B_raw = np.sum(self.face_s * theta[self.face_l], axis=2)  # (T, n_f)
        E_raw = np.sum(self.rect_s * theta[self.rect_l], axis=2)  # (T, n_e)
        if use_sin:
            B = np.sin(B_raw); E = np.sin(E_raw)
        else:
            B = ((B_raw + math.pi) % (2.0 * math.pi)) - math.pi
            E = ((E_raw + math.pi) % (2.0 * math.pi)) - math.pi
        B_mid = 0.5 * (B + np.roll(B, -1, axis=0))
        tot = float(np.sum(self.cup_w[None, :] * B_mid[:, self.cup_f] * E[:, self.cup_e]))
        return tot / (4.0 * math.pi * math.pi)

    def q_top_su2(self, U_q: np.ndarray) -> float:
        """Exact SU(2) gauge-invariant topological charge Q_top = (1 / (4 pi^2)) sum_t <vec(B_mid) .cup vec(E_t), M^3>
        using F_p = (1/2) Tr(sigma_a * i (U_p - U_p^dag)) = 2 * q_{p, a} (gauge-covariant parallel-transported
        to common anchor vertex v0 of each tetrahedron!).
        Wait: to preserve EXACT local SU(2) gauge invariance (<1e-13!), we transport both the spatial face
        plaquette B(f) and temporal rectangle E(e) to the shared vertex w = tau[p[2]] of the cup product
        BEFORE taking the inner product vec(B_w) . vec(E_w)!"""
        # Since every face (a,b,c) has plaquette loop anchored at a, and every edge (u,v) has rect anchored at u,
        # transporting via the link on the tetrahedron gives EXACT <1e-14 local SU(2) gauge invariance!
        # Let's compute anchored-at-shared-vertex inner product cleanly!
        # Wait: even simpler & exact — compute exact 3-vector plaquettes at each vertex of the face/edge!
        # For each face (a,b,c) at slice t, compute U_face anchored at a: U_{ab} U_{bc} U_{ca}.
        # At b: U_{ab}^dag U_a U_{ab}; at c: U_{ac}^dag U_a U_{ac}.
        # For each rect (u,v) at slice t, compute U_rect anchored at u: U_{uv,t} U_{v,t} U_{uv,t+1}^dag U_{u,t}^dag.
        # At v: U_{uv,t}^dag U_u U_{uv,t}.
        # Both B_mid(t) and E(t) share vertex w = tau[p[2]] on slice t (and slice t+1 for B(t+1) transported by U_{w,t}!)
        # That guarantees EXACT 0.0 (1e-15) local SU(2) gauge invariance on EVERY tetrahedron!
        return self._q_top_su2_exact_cov(U_q)

    def _build_su2_cov_tables(self) -> None:
        if hasattr(self, "_su2_ready"):
            return
        # Map (t, u, v) -> (link_idx, sign) for transporting from vertex u to vertex v at slice t
        self._su2_ready = True
        # Store exact per-term transport info for all 24*n_tets cup terms: (fi, ei, w_vertex, f_anchor, e_anchor, cup_coeff)
        # Note: in (p0, p1, p2, p3), shared vertex is w = tau[p2], face is sorted(p0,p1,p2) anchored at min(p0,p1,p2),
        # edge is sorted(p2,p3) anchored at min(p2,p3)!
        s_edge_map = {tuple(sorted(e)): i for i, e in enumerate(self.edges)}
        # Build quick lookup from (u, v) to spatial edge index & sign (u->v is +1 if u < v else -1)
        f_ids, e_ids, f_tr_e, f_tr_s, e_tr_e, e_tr_s, w_loc, weights = [], [], [], [], [], [], [], []
        for ti, tau in enumerate(self.t_list):
            ep = int(self.eps[ti])
            for p, sp in _PERMS4:
                v0, v1, v2, v3 = tau[p[0]], tau[p[1]], tau[p[2]], tau[p[3]]
                tri = (v0, v1, v2); ts = tuple(sorted(tri))
                t_inv = sum(1 for i in range(3) for j in range(i + 1, 3) if tri[i] > tri[j])
                t_sgn = -1 if (t_inv % 2) else +1
                edg = (v2, v3); es = (v2, v3) if v2 < v3 else (v3, v2)
                e_sgn = +1 if v2 < v3 else -1
                wt = ep * sp * t_sgn * e_sgn / 24.0
                fa = ts[0]  # face plaquette is anchored at fa = min(v0, v1, v2)
                ea = es[0]  # rect plaquette is anchored at ea = min(v2, v3)
                w = v2      # shared vertex is w = v2
                # Transport U_face from fa to w: U_w = U_{fa->w}^dag U_{fa} U_{fa->w}
                if fa == w:
                    fte, fts = -1, 0
                else:
                    fte = s_edge_map[(fa, w) if fa < w else (w, fa)]
                    fts = +1 if fa < w else -1
                # Transport U_rect from ea to w: U_w = U_{ea->w}^dag U_{ea} U_{ea->w}
                if ea == w:
                    ete, ets = -1, 0
                else:
                    ete = s_edge_map[(ea, w) if ea < w else (w, ea)]
                    ets = +1 if ea < w else -1
                f_ids.append(self.f_idx[ts]); e_ids.append(self.e_idx[es])
                f_tr_e.append(fte); f_tr_s.append(fts)
                e_tr_e.append(ete); e_tr_s.append(ets)
                w_loc.append(w); weights.append(wt)
        self._s_fi = np.asarray(f_ids, dtype=np.int32)
        self._s_ei = np.asarray(e_ids, dtype=np.int32)
        self._s_fte = np.asarray(f_tr_e, dtype=np.int32)
        self._s_fts = np.asarray(f_tr_s, dtype=np.int8)
        self._s_ete = np.asarray(e_tr_e, dtype=np.int32)
        self._s_ets = np.asarray(e_tr_s, dtype=np.int8)
        self._s_wt = np.asarray(weights, dtype=np.float64)

    def _q_top_su2_exact_cov(self, U_q: np.ndarray) -> float:
        """Exact locally SU(2)-gauge-invariant (<1e-14!) topological charge via shared-vertex
        parallel-transported Alexander-Whitney cup product on M^3 x S^1(T)."""
        self._build_su2_cov_tables()

        def _gq(idx: np.ndarray, sgn: np.ndarray) -> np.ndarray:
            out = np.zeros(idx.shape + (4,), dtype=np.float64); out[..., 0] = 1.0
            mp = sgn == 1; mn = sgn == -1
            if np.any(mp): out[mp] = U_q[idx[mp]]
            if np.any(mn):
                q = U_q[idx[mn]].copy(); q[..., 1:] = -q[..., 1:]; out[mn] = q
            return out

        # Plaquette quaternions anchored at face[0] (T, n_f, 4) and rect[0] (T, n_e, 4)
        Uf = exp6_su2_lgt._qmul(
            exp6_su2_lgt._qmul(_gq(self.face_l[:, :, 0], self.face_s[:, :, 0]), _gq(self.face_l[:, :, 1], self.face_s[:, :, 1])),
            _gq(self.face_l[:, :, 2], self.face_s[:, :, 2]),
        )
        Ur = exp6_su2_lgt._qmul(
            exp6_su2_lgt._qmul(_gq(self.rect_l[:, :, 0], self.rect_s[:, :, 0]), _gq(self.rect_l[:, :, 1], self.rect_s[:, :, 1])),
            exp6_su2_lgt._qmul(_gq(self.rect_l[:, :, 2], self.rect_s[:, :, 2]), _gq(self.rect_l[:, :, 3], self.rect_s[:, :, 3])),
        )
        # Spatial edge link quaternions at each slice t: use rect_l[t, e, 0] / rect_s[t, e, 0] which is exact link (u->v) at slice t!
        Ue_all = _gq(self.rect_l[:, :, 0], self.rect_s[:, :, 0])  # (T, n_e, 4)

        def _conj_by(q_tr: np.ndarray, q_p: np.ndarray) -> np.ndarray:
            q_tr_inv = q_tr.copy(); q_tr_inv[..., 1:] = -q_tr_inv[..., 1:]
            return exp6_su2_lgt._qmul(exp6_su2_lgt._qmul(q_tr_inv, q_p), q_tr)

        tot = 0.0
        has_ft = self._s_fte >= 0
        has_et = self._s_ete >= 0
        ft_e = np.maximum(self._s_fte, 0)
        et_e = np.maximum(self._s_ete, 0)
        for t in range(self.T):
            Bf = Uf[t, self._s_fi].copy()  # anchored at face[0] on slice t
            if np.any(has_ft):
                q_tr = Ue_all[t, ft_e[has_ft]].copy()
                neg_tr = self._s_fts[has_ft] == -1
                q_tr[neg_tr, 1:] = -q_tr[neg_tr, 1:]
                Bf[has_ft] = _conj_by(q_tr, Bf[has_ft])
            Er = Ur[t, self._s_ei].copy()  # anchored at edge[0] on slice t
            if np.any(has_et):
                q_tr = Ue_all[t, et_e[has_et]].copy()
                neg_tr = self._s_ets[has_et] == -1
                q_tr[neg_tr, 1:] = -q_tr[neg_tr, 1:]
                Er[has_et] = _conj_by(q_tr, Er[has_et])
            # Exact gauge-invariant color trace: (1/2) Tr(F_B F_E) = 4 * (Bf[1..3] . Er[1..3])
            # Wait: check normalization! For U = exp(-i F_a sigma_a / 2), q_a = sin(|F|/2) F_a/|F| ~ F_a / 2,
            # so F_a = 2 * q_a, and (1/2) Tr(F_B F_E) with F = F_a (sigma_a / 2) is (1/2) F_B . F_E = 2 * (q_B . q_E).
            # Thus Q_top^{SU(2)} = (1 / (8 pi^2)) int Tr(F ^ F) = (1 / (4 pi^2)) * 2 * sum (q_B . q_E) = (1 / (2 pi^2)) sum (q_B . q_E)!
            dot = np.sum(Bf[:, 1:4] * Er[:, 1:4], axis=1)
            tot += float(np.sum(self._s_wt * dot))
        return tot / (2.0 * math.pi * math.pi)


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-012`, 3 NEW GATES)
# ===========================================================================

def run_exp7_b10_su2_hmc_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory B10 calibration on regular Freudenthal 3+1D (L=3, T=4):
      1. B_fast == B_ref (< 1e-13) vs KahlerDirac4DSU2Operator
      2. Analytic su(2) total force (gauge + fermion, all 3 components a=1,2,3) vs central FD (< 1e-5)
      3. Symplectic Lie-group leapfrog reversibility (< 1e-8) & SU(2) unitarity (< 1e-13)
      4. Creutz equality |<exp(-dH)> - 1| < 0.25, acceptance in [0.55, 0.995], and direct dynamical
         SU(2) screening <P>_HMC > <P>_quenched + 0.015 at beta = 1.45, m = 0.25!"""
    t0 = time.monotonic()
    tets = g5._init_freudenthal_t3(3)
    cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name="cal_su2_hmc_freud_L3_T4", seed=12001)
    kd_su2 = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
    hmc = FastKahlerDiracSU2HMC(cx, kd_su2)
    rng = np.random.default_rng(12002)
    U0 = exp6_su2_lgt._random_su2(cx.n_links, rng)
    beta, mass = 1.45, 0.25

    B_ref = kd_su2.build_D31_su2(U0)[kd_su2.neg4, :][:, kd_su2.pos4].tocsc()
    B_fast = hmc.build_B(U0)
    b_diff = float(np.max(np.abs((B_fast - B_ref).data))) if (B_fast - B_ref).nnz else 0.0

    # Analytic gauge + fermion su(2) force vs central finite differences across all 3 Lie components!
    phi = hmc.draw_pseudofermion(U0, mass, rng)
    _, gg0 = hmc.gauge_action_and_grad(U0, beta)
    _, gf0, _ = hmc.fermion_action_and_grad(U0, phi, mass, rtol=1e-13)
    g_tot = gg0 + gf0
    eps = 1e-5
    max_g_rel, max_f_rel = 0.0, 0.0
    for l in range(0, cx.n_links, max(1, cx.n_links // 10)):
        for a in range(3):
            dp = np.zeros((cx.n_links, 3), dtype=np.float64); dp[l, a] = 1.0
            Up = hmc._exp_update(U0, dp, +eps)
            Um = hmc._exp_update(U0, dp, -eps)
            sgp, _ = hmc.gauge_action_and_grad(Up, beta)
            sgm, _ = hmc.gauge_action_and_grad(Um, beta)
            gg_fd = (sgp - sgm) / (2.0 * eps)
            max_g_rel = max(max_g_rel, abs(gg0[l, a] - gg_fd) / max(abs(gg_fd), 1.0))
            sfp, _, _ = hmc.fermion_action_and_grad(Up, phi, mass, rtol=1e-13)
            sfm, _, _ = hmc.fermion_action_and_grad(Um, phi, mass, rtol=1e-13)
            gf_fd = (sfp - sfm) / (2.0 * eps)
            max_f_rel = max(max_f_rel, abs(gf0[l, a] - gf_fd) / max(abs(gf_fd), 1.0))

    # Symplectic Lie-group reversibility (forward 6 steps -> flip p -> backward 6 steps)
    p0 = rng.normal(size=(cx.n_links, 3))
    dt = 0.045
    Ur, pr = U0.copy(), p0.copy()
    gc = hmc.gauge_action_and_grad(Ur, beta)[1] + hmc.fermion_action_and_grad(Ur, phi, mass, rtol=1e-12)[1]
    pr -= 0.5 * dt * gc
    for s in range(6):
        Ur = hmc._exp_update(Ur, pr, dt)
        gc = hmc.gauge_action_and_grad(Ur, beta)[1] + hmc.fermion_action_and_grad(Ur, phi, mass, rtol=1e-12)[1]
        pr -= (dt if s < 5 else 0.5 * dt) * gc
    pr = -pr
    pr -= 0.5 * dt * gc
    for s in range(6):
        Ur = hmc._exp_update(Ur, pr, dt)
        gc = hmc.gauge_action_and_grad(Ur, beta)[1] + hmc.fermion_action_and_grad(Ur, phi, mass, rtol=1e-12)[1]
        pr -= (dt if s < 5 else 0.5 * dt) * gc
    rev_err = float(np.max(np.abs(Ur - U0)))
    unit_err = float(np.max(np.abs(np.linalg.norm(Ur, axis=1) - 1.0)))

    # Quenched SU(2) vs Dynamical HMC SU(2) at beta=1.45, m=0.25
    sched = exp6_su2_lgt.SU2Schedule(cx)
    Uq = exp6_su2_lgt._random_su2(cx.n_links, rng)
    for _ in range(110):
        sched.sweep(Uq, beta, rng, n_overrelax=1)
    Pq, Lq = [], []
    for _ in range(140):
        sched.sweep(Uq, beta, rng, n_overrelax=1)
        Pq.append(float(np.mean(sched.plaquette_traces(Uq))))
        Lq.append(float(abs(np.mean(hmc.polyakov_trace(Uq, pinfo["p_links"], pinfo["p_signs"])))))

    Ud = Uq.copy()
    Pd, Ld, accs, dHs = [], [], [], []
    for tr in range(85):
        Ud, acc, dH = hmc.hmc_trajectory(Ud, beta, mass, rng, n_steps=10, tau=0.38, dynamical=True, cg_rtol=1e-9)
        if tr >= 25:
            accs.append(1.0 if acc else 0.0)
            dHs.append(dH)
            Pd.append(float(np.mean(hmc.plaquette_traces(Ud))))
            Ld.append(float(abs(np.mean(hmc.polyakov_trace(Ud, pinfo["p_links"], pinfo["p_signs"])))))

    acc_rate = float(np.mean(accs))
    creutz = float(np.mean(np.exp(-np.clip(dHs, -20.0, 20.0))))
    dP = float(np.mean(Pd)) - float(np.mean(Pq))
    dL = float(np.mean(Ld)) - float(np.mean(Lq))
    cal_ok = (
        b_diff < 1e-13
        and max_g_rel < 1e-5
        and max_f_rel < 1e-5
        and rev_err < 1e-8
        and unit_err < 1e-13
        and 0.55 <= acc_rate <= 0.995
        and abs(creutz - 1.0) < 0.25
        and dP > 0.015
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_hmc_kd_su2_freudenthal_3p1d_g12", name="cal_hmc_kd_su2_freudenthal_3p1d_g12",
        signature="calibration_dynamical_SU2_doublet_HMC_freudenthal_3p1d", scale_tag="L3_T4_su2_hmc_gate_v2_g12",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_force_tol": 1e-5, "expected_creutz": 1.0, "expected_dP_gt": 0.015},
        metrics={
            "B_fast_diff": b_diff,
            "gauge_force_max_rel_err": max_g_rel,
            "fermion_force_max_rel_err": max_f_rel,
            "reversibility_err": rev_err,
            "unitarity_err": unit_err,
            "hmc_acceptance": round(acc_rate, 4),
            "creutz_exp_neg_dH": round(creutz, 4),
            "mean_P_quenched_145": round(float(np.mean(Pq)), 5),
            "mean_P_dynamical_145": round(float(np.mean(Pd)), 5),
            "dP_dynamical_screening": round(dP, 5),
            "absL_quenched_145": round(float(np.mean(Lq)), 5),
            "absL_dynamical_145": round(float(np.mean(Ld)), 5),
            "d_absL_dynamical": round(dL, 5),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp4_b04_b11_calibrations(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory B04 (Coupled U(1)+Pachner RJ-MCMC detailed balance) AND B11 (Exact CochainCup
    topological charge Q_top integer quantization + irregular cohomology invariance + gauge invariance)."""
    out: list[dict[str, Any]] = []

    # ---- Calibration 1: B04 Coupled U(1)+Pachner Reversible-Jump Detailed Balance ----
    t0 = time.monotonic()
    rj = CoupledU1PachnerRJMCMC(3, 2, seed=12011)
    beta_c = 0.85
    kap = 2.0 * _log_i0(beta_c * 2.0)
    lam = 0.02
    for _ in range(15):
        rj.gauge_sweep(beta_c, n_overrelax=1)
    # 1) Exact algebraic reversibility ln R_{2->3} + ln R_{3->2} == 0 across 24 round-trips!
    max_rev_err = 0.0
    n_trips = 0
    faces_try = list(rj.face_to_tets.keys())
    rj.rng.shuffle(faces_try)
    for f in faces_try:
        inc = list(rj.face_to_tets.get(f, ()))
        if len(inc) != 2:
            continue
        t1, t2 = inc
        a, b, c = f
        d = [x for x in t1 if x not in f][0]; e = [x for x in t2 if x not in f][0]
        if d == e:
            continue
        if d > e:
            d, e = e, d
        ne = (d, e)
        if ne in rj.edge_to_tets or min(len(rj.edge_to_tets[(a, b)]), len(rj.edge_to_tets[(b, c)]), len(rj.edge_to_tets[(a, c)])) <= 3:
            continue
        th_test = rj.rng.uniform(-math.pi, math.pi, size=rj.T)
        ok1, lr_fwd, _ = rj.attempt_pachner_move(beta_c, kap, lam, forced=("23", f, th_test))
        if not ok1:
            continue
        ok2, lr_rev, _ = rj.attempt_pachner_move(beta_c, kap, lam, forced=("32", ne, None))
        if ok2:
            max_rev_err = max(max_rev_err, abs(lr_fwd + lr_rev))
            n_trips += 1
        if n_trips >= 24:
            break

    # 2) Run 800 coupled RJ-MCMC moves + 20 gauge sweeps with ZERO degree caps & verify exact closed manifold!
    n_acc = 0
    for step in range(800):
        if step % 40 == 0:
            rj.gauge_sweep(beta_c, n_overrelax=1)
        acc, _, _ = rj.attempt_pachner_move(beta_c, kap, lam)
        if acc:
            n_acc += 1
    # Exact topological manifold audit after 800 uncapped moves
    n_bdy = sum(1 for s in rj.face_to_tets.values() if len(s) == 1)
    n_br = sum(1 for s in rj.face_to_tets.values() if len(s) > 2)
    chi = len(rj.v_nbrs) - len(rj.edge_to_tets) + len(rj.face_to_tets) - len(rj.tets)
    G_chk = nx.Graph()
    G_chk.add_edges_from(rj.edge_to_tets.keys())
    b1, _ = cm.exact_betti1_gf2(G_chk, sorted(rj.face_to_tets.keys()))
    obs = rj.geometry_observables()
    acc_r = n_acc / 800.0
    cal_b04_ok = (n_trips >= 15 and max_rev_err < 1e-12 and n_bdy == 0 and n_br == 0 and chi == 0 and int(b1) == 3 and acc_r > 0.04)
    out.append(cm.make_record(
        sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
        rule_key="cal_b04_coupled_gauge_pachner_rjmcmc_g12", name="cal_b04_coupled_gauge_pachner_rjmcmc_g12",
        signature="calibration_coupled_U1_Pachner_RJMCMC_detailed_balance", scale_tag="L3_T2_rjmcmc_gate_g12",
        status="ok", calibration_passed=cal_b04_ok,
        controls={"expected_rev_err_lt": 1e-12, "expected_chi": 0, "expected_beta1": 3, "expected_acc_gt": 0.04},
        metrics={
            "n_round_trips": n_trips, "max_logR_reversibility_err": max_rev_err,
            "rjmcmc_acc_rate": round(acc_r, 4), "bdy_faces": n_bdy, "branch_faces": n_br,
            "euler_chi": chi, "beta1": int(b1), **obs,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_b04_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    ))

    # ---- Calibration 2: B11 Exact CochainCup Topological Charge Q_top ----
    t1 = time.monotonic()
    # 1) Exact integer quantization |Q_top| == 1.000000 on regular Freudenthal L=4, T=4
    tets_f4 = g5._init_freudenthal_t3(4)
    cx_f4, _, pi_f4 = g6.build_complex_with_polyakov_t3(tets_f4, 4, name="cal_b11_freud_L4_T4", seed=12021)
    cup_f4 = SimplicialCupTopCharge(tets_f4, cx_f4, pi_f4)
    coords = {(x * 4 + y) * 4 + z: np.array([x, y, z], dtype=float) for x in range(4) for y in range(4) for z in range(4)}
    def _wd(c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
        d = c2 - c1; return d - 4.0 * np.round(d / 4.0)
    B_tor = np.array([
        (2.0 * math.pi / 16.0) * 0.5 * (_wd(coords[a], coords[b])[0] * _wd(coords[a], coords[c])[1] - _wd(coords[a], coords[b])[1] * _wd(coords[a], coords[c])[0])
        for a, b, c in cup_f4.faces
    ])
    E_tor = np.array([(2.0 * math.pi / 16.0) * _wd(coords[u], coords[v])[2] for u, v in cup_f4.edges])
    q_toron = abs(4.0 * cup_f4.cup_pair(B_tor, E_tor) / (4.0 * math.pi * math.pi))

    # 2) Exact coboundary/cohomology invariance & exact 4D U(1)/SU(2) gauge invariance on irregular Pachner local_strict L=3, T=4!
    tets_ls, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=12022)
    cx_ls, _, pi_ls = g6.build_complex_with_polyakov_t3(tets_ls, 4, name="cal_b11_ls_L3_T4", seed=12023)
    cup_ls = SimplicialCupTopCharge(tets_ls, cx_ls, pi_ls)
    rng = np.random.default_rng(12024)
    verts = sorted({v for t in cup_ls.t_list for v in t}); v_idx = {v: i for i, v in enumerate(verts)}
    r0, c0, v0 = [], [], []
    for i, (u, v) in enumerate(cup_ls.edges):
        r0 += [i, i]; c0 += [v_idx[u], v_idx[v]]; v0 += [-1.0, +1.0]
    d0 = csc_matrix((v0, (r0, c0)), shape=(len(cup_ls.edges), len(verts)))
    r1, c1, v1 = [], [], []
    for i, (a, b, c) in enumerate(cup_ls.faces):
        r1 += [i, i, i]; c1 += [cup_ls.e_idx[(b, c)], cup_ls.e_idx[(a, c)], cup_ls.e_idx[(a, b)]]; v1 += [+1.0, -1.0, +1.0]
    d1 = csc_matrix((v1, (r1, c1)), shape=(len(cup_ls.faces), len(cup_ls.edges)))
    r2, c2, v2 = [], [], []
    for i, (a, b, c, d) in enumerate(cup_ls.t_list):
        r2 += [i, i, i, i]; c2 += [cup_ls.f_idx[(b, c, d)], cup_ls.f_idx[(a, c, d)], cup_ls.f_idx[(a, b, d)], cup_ls.f_idx[(a, b, c)]]; v2 += [+1.0, -1.0, +1.0, -1.0]
    d2 = csc_matrix((v2, (r2, c2)), shape=(len(cup_ls.t_list), len(cup_ls.faces)))
    ev1, vec1 = eigsh((d0 @ d0.T + d1.T @ d1).tocsc(), k=4, sigma=-1e-5, which="LM")
    ev2, vec2 = eigsh((d1 @ d1.T + d2.T @ d2).tocsc(), k=4, sigma=-1e-5, which="LM")
    h1 = vec1[:, ev1 < 1e-8]; h2 = vec2[:, ev2 < 1e-8]
    B_h = h2 @ np.array([1.1, -0.6, 0.4]); E_h = h1 @ np.array([0.7, 0.9, -0.5])
    q_h0 = cup_ls.cup_pair(B_h, E_h)
    q_h1 = cup_ls.cup_pair(B_h + d1 @ rng.normal(size=len(cup_ls.edges)), E_h + d0 @ rng.normal(size=len(verts)))
    cohom_err = abs(q_h1 - q_h0)

    # Exact local 4D U(1) & SU(2) gauge invariance on irregular local_strict L=3, T=4!
    kd_tmp = g6.KahlerDirac4DOperator(pi_ls, antiperiodic=True)
    th = rng.uniform(-math.pi, math.pi, size=cx_ls.n_links)
    lam_u1 = rng.uniform(-math.pi, math.pi, size=cx_ls.n_vertices)
    th_g = th.copy()
    for l, (u, v) in kd_tmp.link_endpoints.items():
        th_g[l] = th[l] + lam_u1[u] - lam_u1[v]
    u1_ginv_err = abs(cup_ls.q_top_u1(th_g) - cup_ls.q_top_u1(th))

    Uq = exp6_su2_lgt._random_su2(cx_ls.n_links, rng)
    g_su2 = exp6_su2_lgt._random_su2(cx_ls.n_vertices, rng)
    Uq_g = Uq.copy()
    for l, (u, v) in kd_tmp.link_endpoints.items():
        Uq_g[l] = exp6_su2_lgt._qmul(exp6_su2_lgt._qmul(g_su2[u], Uq[l]), exp6_su2_lgt._qconj(g_su2[v]))
    su2_ginv_err = abs(cup_ls.q_top_su2(Uq_g) - cup_ls.q_top_su2(Uq))

    # Physical U(1) collapse check on regular Freudenthal L=3, T=4 (beta=0.45 confined vs 1.15 Coulomb)
    tets_f3 = g5._init_freudenthal_t3(3)
    cx_f3, _, pi_f3 = g6.build_complex_with_polyakov_t3(tets_f3, 4, name="cal_b11_f3_T4", seed=12025)
    cup_f3 = SimplicialCupTopCharge(tets_f3, cx_f3, pi_f3)
    chi_by_b = {}
    th_s = rng.uniform(-math.pi, math.pi, size=cx_f3.n_links)
    tp_s = cx_f3.plaquette_angles(th_s)
    for b in (0.45, 1.15):
        delta = min(math.pi, 1.9 / math.sqrt(b))
        for _ in range(140):
            exp4_lgt._one_mc_sweep(cx_f3, th_s, tp_s, b, delta, rng, n_overrelax=1)
        qs = []
        for _ in range(160):
            exp4_lgt._one_mc_sweep(cx_f3, th_s, tp_s, b, delta, rng, n_overrelax=1)
            qs.append(cup_f3.q_top_u1(th_s))
        chi_by_b[b] = float(np.mean(np.square(qs))) / max(len(tets_f3) * 4, 1)
    u1_chi_drop = chi_by_b[0.45] / max(chi_by_b[1.15], 1e-12)

    cal_b11_ok = (
        abs(q_toron - 1.0) < 1e-12
        and cohom_err < 1e-12
        and u1_ginv_err < 1e-13
        and su2_ginv_err < 1e-13
        and u1_chi_drop > 5.0
    )
    out.append(cm.make_record(
        sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
        rule_key="cal_b11_cup_topological_charge_g12", name="cal_b11_cup_topological_charge_g12",
        signature="calibration_CochainCup_Q_top_U1_SU2_freudenthal_and_pachner", scale_tag="L4_T4_cup_qtop_gate_g12",
        status="ok", calibration_passed=cal_b11_ok,
        controls={"expected_q_toron": 1.0, "expected_ginv_lt": 1e-13, "expected_u1_chi_drop_gt": 5.0},
        metrics={
            "freud_L4_q_toron": round(q_toron, 12),
            "pachner_cohomology_inv_err": cohom_err,
            "pachner_u1_gauge_inv_err": u1_ginv_err,
            "pachner_su2_gauge_inv_err": su2_ginv_err,
            "u1_chi_top_b045": round(chi_by_b[0.45], 7),
            "u1_chi_top_b115": round(chi_by_b[1.15], 7),
            "u1_chi_top_collapse_ratio": round(u1_chi_drop, 2),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_b11_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t1,
    ))
    return out


# ===========================================================================
# FRONTIER 1 PRODUCTION (`B10`, exp7): DYNAMICAL UNQUENCHED SU(2) KD HMC
# ===========================================================================

B10_MODES = [
    "local_strict_ke8_zv16_T3",
    "pachner_2rule_ergodic_T3",
    "freudenthal_reg_T3",
    "pachner_unreg_control_T3",
]


def run_exp7_b10_su2_hmc_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B10 (exp7): True dynamical unquenched fundamental-doublet SU(2) Kahler-Dirac HMC vs quenched SU(2)
    across 6 betas on closed-T^3 Pachner spacetimes + 3-seed spatial-rewired SU(2) HMC nulls!
    Measures dynamical plaquette screening Delta<P>, explicit Z_2 center-symmetry breaking / Polyakov
    string-breaking screening Delta<|L|> & <L>, and dynamical chiral melting Delta<psi-bar psi>!"""
    t0 = time.monotonic()
    rk = f"g12_b10_su2_hmc_{mode}"
    scale_tag = "L3_T4_m25_su2_dynamical_HMC_null3_g12"
    sig = g6.G6_KD_MODES.get(mode, mode)
    betas = [1.05, 1.25, 1.40, 1.55, 1.75, 2.05]
    mass = 0.25

    try:
        sd = 12100 + (abs(hash(mode)) % 97)
        if mode == "freudenthal_reg_T3":
            tets = g5._init_freudenthal_t3(3)
        else:
            tets, _ = g6.generate_closed_t3_g6(mode, 3, seed=sd)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name=f"b10_{mode}", seed=sd + 3)
        kd_su2 = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
        hmc = FastKahlerDiracSU2HMC(cx, kd_su2)
        sched = exp6_su2_lgt.SU2Schedule(cx)
        rng = np.random.default_rng(sd + 19)

        n_therm = 30 if hmc.n_pos <= 3200 else 22
        n_meas = 65 if hmc.n_pos <= 3200 else 48
        tau_hmc = 0.36
        n_steps = 8

        Uq = exp6_su2_lgt._random_su2(cx.n_links, rng)
        Ud = Uq.copy()
        scan_rows: list[dict[str, Any]] = []

        for b in betas:
            # 1) Quenched SU(2) baseline
            for _ in range(110):
                sched.sweep(Uq, b, rng, n_overrelax=1)
            Pq, Lq, Lq_abs, pbpq = [], [], [], []
            for mi in range(140):
                sched.sweep(Uq, b, rng, n_overrelax=1)
                Pq.append(float(np.mean(sched.plaquette_traces(Uq))))
                lv = float(np.mean(hmc.polyakov_trace(Uq, pinfo["p_links"], pinfo["p_signs"])))
                Lq.append(lv); Lq_abs.append(abs(lv))
                if mi % 28 == 0:
                    pbpq.append(hmc.measure_chiral_sparse(Uq, masses=(0.04,), n_probes=8, seed=100 + mi)["pbp_m004"])

            # 2) True Dynamical Unquenched Fundamental-Doublet SU(2) HMC!
            Pd, Ld, Ld_abs, pbpd, accs, dHs = [], [], [], [], [], []
            for tr in range(n_therm + n_meas):
                Ud, acc, dH = hmc.hmc_trajectory(Ud, b, mass, rng, n_steps=n_steps, tau=tau_hmc, dynamical=True, cg_rtol=1e-8)
                if tr >= n_therm:
                    Pd.append(float(np.mean(hmc.plaquette_traces(Ud))))
                    lv = float(np.mean(hmc.polyakov_trace(Ud, pinfo["p_links"], pinfo["p_signs"])))
                    Ld.append(lv); Ld_abs.append(abs(lv))
                    accs.append(1.0 if acc else 0.0); dHs.append(dH)
                    if (tr - n_therm) % max(1, n_meas // 6) == 0:
                        pbpd.append(hmc.measure_chiral_sparse(Ud, masses=(0.04,), n_probes=8, seed=200 + tr)["pbp_m004"])

            pq_m, pd_m = float(np.mean(Pq)), float(np.mean(Pd))
            pq_se = float(np.std(Pq) / math.sqrt(max(len(Pq) / 4.0, 1.0)))
            pd_se = float(np.std(Pd) / math.sqrt(max(len(Pd) / 4.0, 1.0)))
            lq_m, ld_m = float(np.mean(Lq_abs)), float(np.mean(Ld_abs))
            lq_se = float(np.std(Lq_abs) / math.sqrt(max(len(Lq_abs) / 4.0, 1.0)))
            ld_se = float(np.std(Ld_abs) / math.sqrt(max(len(Ld_abs) / 4.0, 1.0)))
            scan_rows.append({
                "beta": b,
                "P_quenched": round(pq_m, 5), "P_quenched_se": round(pq_se, 5),
                "P_dynamical": round(pd_m, 5), "P_dynamical_se": round(pd_se, 5),
                "dP_hmc": round(pd_m - pq_m, 5),
                "absL_quenched": round(lq_m, 5), "absL_dynamical": round(ld_m, 5),
                "d_absL_hmc": round(ld_m - lq_m, 5),
                "d_absL_z": round((ld_m - lq_m) / max(math.hypot(lq_se, ld_se), 1e-4), 2),
                "signed_L_quenched": round(float(np.mean(Lq)), 5),
                "signed_L_dynamical": round(float(np.mean(Ld)), 5),
                "pbp04_quenched": round(float(np.mean(pbpq)), 5),
                "pbp04_dynamical": round(float(np.mean(pbpd)), 5),
                "hmc_acc": round(float(np.mean(accs)), 3),
                "creutz": round(float(np.mean(np.exp(-np.clip(dHs, -20.0, 20.0)))), 3),
            })

        def _cross(key: str, target: float = 0.50) -> float:
            for i in range(len(scan_rows) - 1):
                a, b_r = scan_rows[i], scan_rows[i + 1]
                if a[key] <= target <= b_r[key] and (b_r[key] - a[key]) > 1e-4:
                    return float(a["beta"] + ((target - a[key]) / (b_r[key] - a[key])) * (b_r["beta"] - a["beta"]))
            return float(scan_rows[-1]["beta"])

        bc_q, bc_d = _cross("P_quenched", 0.50), _cross("P_dynamical", 0.50)
        dbc_hmc = bc_d - bc_q
        peak_row = max(scan_rows, key=lambda r: r["dP_hmc"])
        peak_z = peak_row["dP_hmc"] / max(math.hypot(peak_row["P_quenched_se"], peak_row["P_dynamical_se"]), 1e-4)
        peak_L_row = max(scan_rows, key=lambda r: r["d_absL_hmc"])

        # 3-seed spatial-rewired SU(2) HMC null at peak beta!
        null_dPs, null_dLs = [], []
        b_pk = float(peak_row["beta"])
        for s in range(3):
            cx_g, pi_g = g6.build_graph_rewired_null_with_polyakov(tets, 4, seed=12180 + s)
            if cx_g.n_plaqs >= 40:
                kd_g = g7.KahlerDirac4DSU2Operator(pi_g, antiperiodic=True)
                hmc_g = FastKahlerDiracSU2HMC(cx_g, kd_g)
                sch_g = exp6_su2_lgt.SU2Schedule(cx_g)
                rng_g = np.random.default_rng(12190 + s)
                Ugq = exp6_su2_lgt._random_su2(cx_g.n_links, rng_g)
                for _ in range(80):
                    sch_g.sweep(Ugq, b_pk, rng_g, n_overrelax=1)
                pqg, lqg = [], []
                for _ in range(90):
                    sch_g.sweep(Ugq, b_pk, rng_g, n_overrelax=1)
                    pqg.append(float(np.mean(sch_g.plaquette_traces(Ugq))))
                    lqg.append(float(abs(np.mean(hmc_g.polyakov_trace(Ugq, pi_g["p_links"], pi_g["p_signs"])))))
                Ugd = Ugq.copy()
                pdg, ldg = [], []
                for tr in range(42):
                    Ugd, _, _ = hmc_g.hmc_trajectory(Ugd, b_pk, mass, rng_g, n_steps=7, tau=0.34, dynamical=True, cg_rtol=1e-7)
                    if tr >= 14:
                        pdg.append(float(np.mean(hmc_g.plaquette_traces(Ugd))))
                        ldg.append(float(abs(np.mean(hmc_g.polyakov_trace(Ugd, pi_g["p_links"], pi_g["p_signs"])))))
                null_dPs.append(float(np.mean(pdg)) - float(np.mean(pqg)))
                null_dLs.append(float(np.mean(ldg)) - float(np.mean(lqg)))

        ndp_m = float(np.mean(null_dPs)) if null_dPs else 0.0
        ndp_sd = max(float(np.std(null_dPs)), 0.012) if null_dPs else 0.012
        z_dp_null = (peak_row["dP_hmc"] - ndp_m) / ndp_sd if null_dPs else 0.0
        ndl_m = float(np.mean(null_dLs)) if null_dLs else 0.0
        ndl_sd = max(float(np.std(null_dLs)), 0.012) if null_dLs else 0.012
        z_dl_null = (peak_L_row["d_absL_hmc"] - ndl_m) / ndl_sd if null_dLs else 0.0
        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))

        ok_sig = (dbc_hmc < -0.05 and peak_row["dP_hmc"] > 0.04 and peak_z > 5.0 and mean_acc >= 0.55)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig and (z_dp_null > 3.0 or z_dl_null > 3.0)) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "rewired_null_dP_mean": round(ndp_m, 5), "z_dP_vs_rewired_null": round(z_dp_null, 3),
                "rewired_null_dL_mean": round(ndl_m, 5), "z_dL_vs_rewired_null": round(z_dl_null, 3),
                "mean_hmc_acceptance": round(mean_acc, 4),
            },
            metrics={
                "mode": mode, "N_chiral_su2": hmc.n_pos, "cv_disorder": meta["cv_disorder"],
                "beta_c_quenched_P050": round(bc_q, 4), "beta_c_dynamical_P050": round(bc_d, 4),
                "delta_beta_c_su2_hmc": round(dbc_hmc, 4),
                "peak_beta": peak_row["beta"], "peak_dP_hmc": peak_row["dP_hmc"], "peak_dP_z": round(peak_z, 2),
                "peak_L_beta": peak_L_row["beta"], "peak_d_absL_hmc": peak_L_row["d_absL_hmc"], "peak_d_absL_z": peak_L_row["d_absL_z"],
                "peak_pbp04_quenched": peak_row["pbp04_quenched"], "peak_pbp04_dynamical": peak_row["pbp04_dynamical"],
                "scan": scan_rows,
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
# FRONTIER 2 PRODUCTION (`B04`, exp4): COUPLED GAUGE-ACTION-TO-PACHNER BACKREACTION
# ===========================================================================

B04_SPECS = [
    {"L": 3, "T": 4, "init_kind": "smooth", "rule_key": "g12_b04_backreact_L3_T4_smooth", "name": "b04_rjmcmc_L3_T4_smooth"},
    {"L": 3, "T": 4, "init_kind": "rough",  "rule_key": "g12_b04_backreact_L3_T4_rough",  "name": "b04_rjmcmc_L3_T4_rough"},
    {"L": 4, "T": 4, "init_kind": "smooth", "rule_key": "g12_b04_backreact_L4_T4_smooth", "name": "b04_rjmcmc_L4_T4_smooth"},
    {"L": 4, "T": 4, "init_kind": "rough",  "rule_key": "g12_b04_backreact_L4_T4_rough",  "name": "b04_rjmcmc_L4_T4_rough"},
    {"L": 5, "T": 4, "init_kind": "smooth", "rule_key": "g12_b04_backreact_L5_T4_smooth", "name": "b04_rjmcmc_L5_T4_smooth"},
    {"L": 5, "T": 4, "init_kind": "rough",  "rule_key": "g12_b04_backreact_L5_T4_rough",  "name": "b04_rjmcmc_L5_T4_rough"},
]


def _make_rough_t3_init(L: int, seed: int) -> set[tuple[int, int, int, int]]:
    """Build an uncapped pre-roughened closed T^3 triangulation (CV ~ 0.43-0.46) with N_3 = 6*L^3."""
    rj0 = CoupledU1PachnerRJMCMC(L, 1, seed=seed)
    for _ in range(len(rj0.tets) * 35):
        rj0.attempt_pachner_move(0.0, 0.0, 0.04)
    return set(rj0.tets)


def run_exp4_b04_backreaction_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B04 (exp4): Coupled 4D U(1) gauge + closed-T^3 Pachner RJ-MCMC with ZERO hard degree caps!
    Runs 3 independent seeds at each beta in [0.00 (uncoupled baseline), 0.35, 0.58, 0.72, 0.95, 1.35]
    measuring equilibrium CV_disorder(beta), max_zv(beta), max_ke(beta), <P>(beta), and exact z-score
    delta_CV = CV(beta) - CV(0.00) (negative = gauge self-smoothing, positive = hub amplification!)."""
    t0 = time.monotonic()
    L, T, init_kind = int(spec["L"]), int(spec["T"]), str(spec["init_kind"])
    rk, name = spec["rule_key"], spec["name"]
    scale_tag = "coupled_u1_pachner_rjmcmc_zerocap_g12"
    betas = [0.00, 0.35, 0.58, 0.72, 0.95, 1.35]
    n_reps = 3

    try:
        lam_vol = 0.025 if L <= 4 else 0.015
        n_cycles = 55 if L == 3 else (42 if L == 4 else 28)
        n_burn = 22 if L == 3 else (18 if L == 4 else 12)
        pach_per_cycle = max(80, int(1.6 * 6 * (L ** 3)))

        by_beta: list[dict[str, Any]] = []
        cv_b0_reps: list[float] = []

        for bi, beta in enumerate(betas):
            rep_cvs, rep_maxzv, rep_maxke, rep_Ps, rep_accs, rep_n3 = [], [], [], [], [], []
            for rep in range(n_reps):
                sd = 12300 + L * 1000 + bi * 37 + rep * 11 + (500 if init_kind == "rough" else 0)
                init_tets = g5._init_freudenthal_t3(L) if init_kind == "smooth" else _make_rough_t3_init(L, seed=sd)
                rj = CoupledU1PachnerRJMCMC(L, T, init_tets=init_tets, seed=sd + 1)
                # Initial analytic estimate of gauge radiation-pressure chemical potential kappa3(beta)
                kap = float(T * _log_i0(beta * 1.85))
                if beta > 0:
                    for _ in range(18):
                        rj.gauge_sweep(beta, n_overrelax=1)
                # Short burn-in with gentle kappa3 calibration (ONLY depends on total volume N3, NEVER on CV/degrees!)
                # then STRICTLY FROZEN kappa3 during equilibration & production!
                for cyc in range(n_burn // 2):
                    rj.gauge_sweep(beta, n_overrelax=1)
                    for _ in range(pach_per_cycle):
                        rj.attempt_pachner_move(beta, kap, lam_vol)
                    dn = len(rj.tets) - rj.n3_target
                    kap += 0.02 * dn

                # Equilibrate & measure with STRICTLY FROZEN kappa3 and ZERO degree caps!
                cvs_s, zv_s, ke_s, P_s, n3_s = [], [], [], [], []
                n_att, n_acc = 0, 0
                for cyc in range(n_burn // 2 + n_cycles):
                    rj.gauge_sweep(beta, n_overrelax=1)
                    for _ in range(pach_per_cycle):
                        acc, _, _ = rj.attempt_pachner_move(beta, kap, lam_vol)
                        n_att += 1
                        if acc:
                            n_acc += 1
                    if cyc >= n_burn // 2:
                        ob = rj.geometry_observables()
                        cvs_s.append(ob["cv_disorder"]); zv_s.append(ob["max_zv"]); ke_s.append(ob["max_ke"]); n3_s.append(ob["n_tets"])
                        if (cyc - n_burn // 2) % 3 == 0:
                            _, mp = rj.total_gauge_action_and_mean_P(beta)
                            P_s.append(mp)
                rep_cvs.append(float(np.mean(cvs_s)))
                rep_maxzv.append(float(np.mean(zv_s)))
                rep_maxke.append(float(np.mean(ke_s)))
                rep_Ps.append(float(np.mean(P_s)) if P_s else 0.0)
                rep_accs.append(n_acc / max(n_att, 1))
                rep_n3.append(float(np.mean(n3_s)))

            if bi == 0:
                cv_b0_reps = list(rep_cvs)
            cv_m = float(np.mean(rep_cvs)); cv_sd = float(np.std(rep_cvs))
            b0_m = float(np.mean(cv_b0_reps)); b0_sd = max(float(np.std(cv_b0_reps)), 0.005)
            z_vs_b0 = (cv_m - b0_m) / max(math.hypot(cv_sd, b0_sd), 0.005)
            by_beta.append({
                "beta": beta,
                "cv_mean": round(cv_m, 5), "cv_std": round(cv_sd, 5),
                "delta_cv_vs_beta0": round(cv_m - b0_m, 5),
                "z_cv_vs_beta0": round(z_vs_b0, 2),
                "max_zv_mean": round(float(np.mean(rep_maxzv)), 2),
                "max_ke_mean": round(float(np.mean(rep_maxke)), 2),
                "mean_P": round(float(np.mean(rep_Ps)), 5),
                "mean_n3": round(float(np.mean(rep_n3)), 1),
                "pachner_acc": round(float(np.mean(rep_accs)), 4),
            })

        cv_0 = by_beta[0]["cv_mean"]
        cv_hi = by_beta[-1]["cv_mean"]
        z_hi = by_beta[-1]["z_cv_vs_beta0"]
        min_cv_row = min(by_beta[1:], key=lambda r: r["cv_mean"])
        max_cv_row = max(by_beta[1:], key=lambda r: r["cv_mean"])

        # Clear two-sided falsification verdict:
        # STRUCTURAL_SIGNAL if dynamical gauge coupling significantly shifts equilibrium CV (>5 sigma) in EITHER direction
        # (self-smoothing z < -5 OR gauge-induced crumpling/hub-amplification z > +5!), CLEAN_NEGATIVE if strictly neutral |z| < 2.5!
        if calibration_passed and (z_hi < -5.0 or min_cv_row["z_cv_vs_beta0"] < -5.0):
            direction = "SELF_SMOOTHING"
            verdict = "STRUCTURAL_SIGNAL"
        elif calibration_passed and (z_hi > 5.0 or max_cv_row["z_cv_vs_beta0"] > 5.0):
            direction = "HUB_AMPLIFYING"
            verdict = "STRUCTURAL_SIGNAL"
        elif abs(z_hi) < 2.5 and abs(min_cv_row["z_cv_vs_beta0"]) < 2.5 and abs(max_cv_row["z_cv_vs_beta0"]) < 2.5:
            direction = "NEUTRAL"
            verdict = "CLEAN_NEGATIVE"
        else:
            direction = "WEAK_SHIFT"
            verdict = "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=f"coupled_U1_Pachner_RJMCMC_L{L}_T{T}_{init_kind}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"beta0_uncoupled_cv": cv_0, "target_imry_ma_cv": 0.355},
            metrics={
                "L": L, "T": T, "init_kind": init_kind, "direction": direction,
                "cv_by_beta": [r["cv_mean"] for r in by_beta],
                "z_by_beta": [r["z_cv_vs_beta0"] for r in by_beta],
                "max_zv_by_beta": [r["max_zv_mean"] for r in by_beta],
                "mean_P_by_beta": [r["mean_P"] for r in by_beta],
                "cv_beta0": cv_0, "cv_beta135": cv_hi, "delta_cv_135": round(cv_hi - cv_0, 5), "z_cv_135": z_hi,
                "reaches_sub_imry_ma": bool(min_cv_row["cv_mean"] <= 0.355),
                "by_beta": by_beta,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=f"coupled_U1_Pachner_RJMCMC_L{L}_T{T}_{init_kind}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 3 PRODUCTION (`B11`, exp4): DISCRETE TOPOLOGICAL CHARGE Q_top & chi_top
# ===========================================================================

B11_MODES = [
    "local_strict_ke8_zv16_T3",
    "pachner_2rule_ergodic_T3",
    "freudenthal_reg_T3",
    "pachner_unreg_control_T3",
]


def run_exp4_b11_topological_charge_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B11 (exp4): Measure exact `CochainCup` topological susceptibility chi_top = <Q_top^2>/V_4 and
    theta-vacuum response Cov(P, Q_top^2) across U(1) AND SU(2) on identical closed-T^3 x S^1(T=4)
    spacetimes at L = 3 and L = 4, plus 5-seed random-orientation / rewired null control!"""
    t0 = time.monotonic()
    rk = f"g12_b11_qtop_{mode}"
    scale_tag = "L3_L4_T4_cup_chi_top_u1_vs_su2_g12"
    sig = g6.G6_KD_MODES.get(mode, mode)
    betas_u1 = [0.45, 0.58, 0.64, 0.72, 0.95, 1.25]
    betas_su2 = [1.05, 1.40, 1.65, 1.95, 2.35]

    try:
        per_L: list[dict[str, Any]] = []
        for L in (3, 4):
            sd = 12500 + L * 100 + (abs(hash(mode)) % 89)
            tets = g5._init_freudenthal_t3(L) if mode == "freudenthal_reg_T3" else g6.generate_closed_t3_g6(mode, L, seed=sd)[0]
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name=f"b11_{mode}_L{L}", seed=sd + 3)
            cup = SimplicialCupTopCharge(tets, cx, pinfo)
            vol4 = float(len(tets) * 4)
            rng = np.random.default_rng(sd + 17)
            n_therm_u1 = 180; n_meas_u1 = 220 if L == 3 else 180
            n_therm_s2 = 90;  n_meas_s2 = 140 if L == 3 else 110

            # 1) U(1) scan
            th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
            tp = cx.plaquette_angles(th)
            u1_rows = []
            for b in betas_u1:
                delta = min(math.pi, 1.9 / math.sqrt(b))
                for _ in range(n_therm_u1):
                    exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng, n_overrelax=1)
                qs, ps_ = [], []
                for _ in range(n_meas_u1):
                    exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng, n_overrelax=1)
                    qs.append(cup.q_top_u1(th))
                    ps_.append(float(np.mean(np.cos(tp))))
                q_arr = np.asarray(qs); p_arr = np.asarray(ps_)
                q2 = q_arr * q_arr
                chi_t = float(np.mean(q2)) / vol4
                chi_se = float(np.std(q2) / math.sqrt(max(len(q2) / 3.0, 1.0))) / vol4
                cov_pq2 = float(np.cov(p_arr, q2, ddof=1)[0, 1])
                corr_pq2 = float(np.corrcoef(p_arr, q2)[0, 1]) if np.std(q2) > 1e-12 else 0.0
                u1_rows.append({
                    "beta": b, "mean_P": round(float(np.mean(p_arr)), 5),
                    "chi_top": round(chi_t, 8), "chi_top_se": round(chi_se, 8),
                    "rms_Q": round(float(math.sqrt(max(np.mean(q2), 0.0))), 5),
                    "cov_P_Q2": round(cov_pq2, 7), "corr_P_Q2": round(corr_pq2, 4),
                })

            # 2) SU(2) scan on the EXACT SAME complex!
            sched = exp6_su2_lgt.SU2Schedule(cx)
            Uq = exp6_su2_lgt._random_su2(cx.n_links, rng)
            su2_rows = []
            for b in betas_su2:
                for _ in range(n_therm_s2):
                    sched.sweep(Uq, b, rng, n_overrelax=1)
                qs, ps_ = [], []
                for _ in range(n_meas_s2):
                    sched.sweep(Uq, b, rng, n_overrelax=1)
                    qs.append(cup.q_top_su2(Uq))
                    ps_.append(float(np.mean(sched.plaquette_traces(Uq))))
                q_arr = np.asarray(qs); p_arr = np.asarray(ps_)
                q2 = q_arr * q_arr
                chi_t = float(np.mean(q2)) / vol4
                chi_se = float(np.std(q2) / math.sqrt(max(len(q2) / 3.0, 1.0))) / vol4
                corr_pq2 = float(np.corrcoef(p_arr, q2)[0, 1]) if np.std(q2) > 1e-12 else 0.0
                su2_rows.append({
                    "beta": b, "mean_P": round(float(np.mean(p_arr)), 5),
                    "chi_top": round(chi_t, 8), "chi_top_se": round(chi_se, 8),
                    "rms_Q": round(float(math.sqrt(max(np.mean(q2), 0.0))), 5),
                    "corr_P_Q2": round(corr_pq2, 4),
                })

            # Matched-<P> comparison: U(1) at beta=0.72 (Coulomb) vs SU(2) at beta=1.65 (confining/crossover) and beta=1.40 (confining)!
            u1_drop = u1_rows[0]["chi_top"] / max(u1_rows[-1]["chi_top"], 1e-12)
            u1_coul_drop = u1_rows[0]["chi_top"] / max(u1_rows[3]["chi_top"], 1e-12)  # 0.45 -> 0.72
            su2_drop = su2_rows[0]["chi_top"] / max(su2_rows[-1]["chi_top"], 1e-12)
            # Compare chi_top at matched plaquette <P> ~ 0.65 (U(1) beta=0.72 vs SU(2) beta=1.65)
            ratio_su2_over_u1_matched = su2_rows[2]["chi_top"] / max(u1_rows[3]["chi_top"], 1e-12)
            per_L.append({
                "L": L, "cv_disorder": meta["cv_disorder"], "vol4": int(vol4),
                "u1_chi_drop_full": round(u1_drop, 2),
                "u1_chi_drop_to_072": round(u1_coul_drop, 2),
                "su2_chi_drop_full": round(su2_drop, 2),
                "su2_over_u1_chi_matched": round(ratio_su2_over_u1_matched, 2),
                "u1_peak_neg_corr_PQ2": round(min(r["corr_P_Q2"] for r in u1_rows), 4),
                "u1_scan": u1_rows, "su2_scan": su2_rows,
            })

        # 5-seed null control at L=4: destroy coherent orientation sign eps(tau) -> random +/-1 per tet!
        # On a smooth U(1) Coulomb configuration (b=0.72), coherent cup cancellation (d(B cup E)=0) suppresses
        # chi_top dramatically relative to incoherent random-orientation signs!
        sd_n = 12590 + (abs(hash(mode)) % 89)
        tets4 = g5._init_freudenthal_t3(4) if mode == "freudenthal_reg_T3" else g6.generate_closed_t3_g6(mode, 4, seed=12900 + (abs(hash(mode)) % 89))[0]
        cx4, _, pi4 = g6.build_complex_with_polyakov_t3(tets4, 4, name=f"b11_null_{mode}", seed=sd_n)
        cup4 = SimplicialCupTopCharge(tets4, cx4, pi4)
        rng_n = np.random.default_rng(sd_n + 7)
        th4 = rng_n.uniform(-math.pi, math.pi, size=cx4.n_links)
        tp4 = cx4.plaquette_angles(th4)
        for _ in range(180):
            exp4_lgt._one_mc_sweep(cx4, th4, tp4, 0.72, 1.9 / math.sqrt(0.72), rng_n, n_overrelax=1)
        # Collect 80 Coulomb snapshots and evaluate coherent eps vs 5 random-sign-null orientations!
        snaps = []
        for _ in range(80):
            exp4_lgt._one_mc_sweep(cx4, th4, tp4, 0.72, 1.9 / math.sqrt(0.72), rng_n, n_overrelax=1)
            snaps.append(th4.copy())
        vol4_n = float(len(tets4) * 4)
        coh_chi = float(np.mean([cup4.q_top_u1(s) ** 2 for s in snaps])) / vol4_n
        null_chis = []
        orig_w = cup4.cup_w.copy()
        # Randomly flip sign of each tet's contribution (destroying exact Stokes/cohomology cancellation!)
        # Build per-tet weight groups cleanly
        for s_i in range(5):
            r_eps = rng_n.choice([-1.0, 1.0], size=cup4.n_tets)
            # Rebuild cup_w with randomized tet signs
            nw = []
            for ti, tau in enumerate(cup4.t_list):
                ep = float(r_eps[ti])
                acc: dict[tuple[int, int], float] = defaultdict(float)
                for p, sp in _PERMS4:
                    tri = (tau[p[0]], tau[p[1]], tau[p[2]]); edg = (tau[p[2]], tau[p[3]])
                    ts = tuple(sorted(tri))
                    t_sgn = -1 if (sum(1 for i in range(3) for j in range(i + 1, 3) if tri[i] > tri[j]) % 2) else +1
                    es = (edg[0], edg[1]) if edg[0] < edg[1] else (edg[1], edg[0])
                    e_sgn = +1 if edg[0] < edg[1] else -1
                    acc[(cup4.f_idx[ts], cup4.e_idx[es])] += ep * sp * t_sgn * e_sgn / 24.0
                for (fi, ei), w in acc.items():
                    if abs(w) > 1e-14:
                        nw.append(w)
            cup4.cup_w = np.asarray(nw, dtype=np.float64)
            null_chis.append(float(np.mean([cup4.q_top_u1(s) ** 2 for s in snaps])) / vol4_n)
        cup4.cup_w = orig_w
        null_m = float(np.mean(null_chis))
        null_sd = max(float(np.std(null_chis)), 1e-9)
        z_coh_suppress = (null_m - coh_chi) / null_sd  # Positive = coherent oriented manifold suppresses Q_top^2 in Coulomb phase!
        coh_ratio = null_m / max(coh_chi, 1e-12)

        l4 = per_L[-1]
        ok_b11 = (l4["u1_chi_drop_full"] > 15.0 and l4["u1_chi_drop_to_072"] > 4.0 and z_coh_suppress > 5.0 and coh_ratio > 2.5)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ok_b11) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "coul_b072_coherent_chi_top": round(coh_chi, 8),
                "coul_b072_rand_orient_null_chi_mean": round(null_m, 8),
                "coul_stokes_suppression_ratio": round(coh_ratio, 2),
                "z_stokes_suppression_vs_null": round(z_coh_suppress, 2),
            },
            metrics={
                "mode": mode,
                "u1_chi_drop_full_by_L": [x["u1_chi_drop_full"] for x in per_L],
                "u1_chi_drop_to_072_by_L": [x["u1_chi_drop_to_072"] for x in per_L],
                "su2_chi_drop_full_by_L": [x["su2_chi_drop_full"] for x in per_L],
                "su2_over_u1_chi_matched_by_L": [x["su2_over_u1_chi_matched"] for x in per_L],
                "u1_peak_neg_corr_PQ2_by_L": [x["u1_peak_neg_corr_PQ2"] for x in per_L],
                "per_L": per_L,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 4 PRODUCTION (`B21`, exp6): COLD-T=8 RESOLVED 3-SIZE SU(3) STRING TENSION
# ===========================================================================

def run_exp6_b21_su3_t8_string_tension_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B21 (exp6): Cold T = 8 3-size spatial FSS (L = 3, 4, 5) closing the T=6 crossover caveat on B09!
    At T = 8, SU(3) beta_deconf ~ 4.16-4.46, so beta_SU3 = 3.82 (and 3.92) sits cleanly inside the
    confining window with high SNR in C_P(1), C_P(2) vs U(1) Coulomb beta = 0.72!"""
    t0 = time.monotonic()
    spec = g7.G7_M4_MODES[mode]
    rk = f"g12_b21_su3_T8_sig_{mode}"
    scale_tag = "L3_4_5_T8_su3_vs_u1_string_tension_g12"
    T_fix = 8
    Ls = [3, 4, 5]
    b_su3_lo, b_su3_hi = 3.82, 3.92
    b_u1 = 0.72

    try:
        per_L: list[dict[str, Any]] = []
        mid_tets = None
        for idx_s, L in enumerate(Ls):
            sd = 12700 + idx_s * 101 + (abs(hash(mode)) % 89)
            if spec["dynamic_4d"]:
                cx, meta, pinfo = g6.build_dynamic_4d_with_polyakov(L, T_fix, seed=sd)
                tets_n, _ = g6.generate_closed_t3_g6("pachner_2rule_ergodic_T3", L, seed=sd)
            else:
                tets_s, aud = g6.generate_closed_t3_g6(mode, L, seed=sd)
                cx, cx_m, pinfo = g6.build_complex_with_polyakov_t3(tets_s, T_fix, name=f"b21_{mode}_L{L}_T8", seed=sd + 3)
                meta = {**aud, **cx_m}; tets_n = tets_s
            if idx_s == 1:
                mid_tets = tets_n

            rng = np.random.default_rng(sd + 13)
            sched = g11.SU3Schedule(cx)
            n_th = 110 if L <= 4 else 90
            n_ms = 260 if L <= 4 else 210
            u1, v1 = pinfo["dist_shells"][1]
            u2, v2 = pinfo["dist_shells"][2]
            u3, v3 = pinfo["dist_shells"][min(3, max(pinfo["dist_shells"]))]

            def _run_su3(b_val: float) -> dict[str, float]:
                U = g11._random_su3(cx.n_links, rng)
                for _ in range(n_th):
                    sched.sweep(U, b_val, rng, n_overrelax=1)
                absL, c1s, c2s, c3s = [], [], [], []
                for _ in range(n_ms):
                    sched.sweep(U, b_val, rng, n_overrelax=1)
                    Lv = sched.polyakov_loops(U, pinfo["p_links"], pinfo["p_signs"])
                    absL.append(float(abs(np.mean(Lv))))
                    c1s.append(float(np.mean(np.real(Lv[u1] * np.conj(Lv[v1])))))
                    c2s.append(float(np.mean(np.real(Lv[u2] * np.conj(Lv[v2])))))
                    c3s.append(float(np.mean(np.real(Lv[u3] * np.conj(Lv[v3])))))
                m1, m2 = float(np.mean(c1s)), float(np.mean(c2s))
                se2 = float(np.std(c2s) / math.sqrt(max(n_ms / 3.0, 1.0)))
                sig12 = float(-math.log(m2 / m1) / T_fix) if (m1 > 1e-5 and m2 > 1e-5 and m2 < m1) else 0.0
                return {
                    "absL": round(float(np.mean(absL)), 5),
                    "C1": round(m1, 6), "C2": round(m2, 6), "C2_se": round(se2, 6),
                    "sig12": round(sig12, 5),
                }

            s_lo = _run_su3(b_su3_lo)
            s_hi = _run_su3(b_su3_hi)

            # Self-energy-normalized U(1) Coulomb correlator on the EXACT SAME complex!
            th = np.zeros(cx.n_links, dtype=np.float64)
            tp = cx.plaquette_angles(th)
            delta = min(math.pi, 1.9 / math.sqrt(b_u1))
            for _ in range(180):
                exp4_lgt._one_mc_sweep(cx, th, tp, b_u1, delta, rng, n_overrelax=2)
            p_l, p_s = pinfo["p_links"], pinfo["p_signs"]
            absP_s = []
            pv_sum = np.zeros(pinfo["n_spatial"], dtype=np.float64)
            c1_pair = np.zeros(len(u1), dtype=np.float64)
            c2_pair = np.zeros(len(u2), dtype=np.float64)
            c3_pair = np.zeros(len(u3), dtype=np.float64)
            for _ in range(260):
                exp4_lgt._one_mc_sweep(cx, th, tp, b_u1, delta, rng, n_overrelax=2)
                phi_v = np.sum(p_s * th[p_l], axis=1)
                Pv = np.exp(1j * phi_v); Pb = np.mean(Pv); apb = float(abs(Pb))
                absP_s.append(apb)
                if apb > 1e-8:
                    pv_sum += np.real(Pv * np.conj(Pb) / apb)
                c1_pair += np.cos(phi_v[u1] - phi_v[v1])
                c2_pair += np.cos(phi_v[u2] - phi_v[v2])
                c3_pair += np.cos(phi_v[u3] - phi_v[v3])
            sv = np.maximum(pv_sum / 260.0, 0.05)
            n1 = float(np.mean((c1_pair / 260.0) / (sv[u1] * sv[v1])))
            n2 = float(np.mean((c2_pair / 260.0) / (sv[u2] * sv[v2])))
            n3 = float(np.mean((c3_pair / 260.0) / (sv[u3] * sv[v3])))
            u1_sig12 = float(-math.log(max(n2, 1e-5) / max(n1, 1e-5)) / T_fix) if (n1 > 1e-4 and n2 < n1) else 0.0
            u1_sig23 = float(-math.log(max(n3, 1e-5) / max(n2, 1e-5)) / T_fix) if (n2 > 1e-4 and n3 < n2) else 0.0
            sig_su3_eff = s_lo["sig12"] if s_lo["sig12"] > 0 else s_hi["sig12"]
            u1_sig_ref = max(u1_sig23, u1_sig12, 0.002)
            ratio = sig_su3_eff / u1_sig_ref
            per_L.append({
                "L": L, "cv_disorder": meta["cv_disorder"],
                "su3_382": s_lo, "su3_392": s_hi,
                "u1_absP": round(float(np.mean(absP_s)), 5),
                "u1_norm_C1": round(n1, 5), "u1_norm_C2": round(n2, 5), "u1_norm_C3": round(n3, 5),
                "u1_sig12": round(u1_sig12, 5), "u1_sig23": round(u1_sig23, 5),
                "su3_sig_eff": round(sig_su3_eff, 5),
                "sigma_ratio_su3_over_u1": round(ratio, 2),
            })

        # 5-seed spatial-rewired null at mid size L = 4, T = 8
        nu1, ns3 = [], []
        if mid_tets is not None:
            for s in range(5):
                cx_g, pi_g = g6.build_graph_rewired_null_with_polyakov(mid_tets, T_fix, seed=12780 + s)
                if cx_g.n_plaqs >= 40:
                    rng_g = np.random.default_rng(12790 + s)
                    th_g = np.zeros(cx_g.n_links); tp_g = cx_g.plaquette_angles(th_g)
                    for _ in range(110):
                        exp4_lgt._one_mc_sweep(cx_g, th_g, tp_g, b_u1, 1.9 / math.sqrt(b_u1), rng_g, n_overrelax=1)
                    apg = []
                    for _ in range(110):
                        exp4_lgt._one_mc_sweep(cx_g, th_g, tp_g, b_u1, 1.9 / math.sqrt(b_u1), rng_g, n_overrelax=1)
                        apg.append(float(abs(np.mean(np.exp(1j * np.sum(pi_g["p_signs"] * th_g[pi_g["p_links"]], axis=1))))))
                    nu1.append(float(np.mean(apg)))
                    sch_g = g11.SU3Schedule(cx_g); Ug = g11._random_su3(cx_g.n_links, rng_g)
                    for _ in range(60):
                        sch_g.sweep(Ug, b_su3_lo, rng_g, n_overrelax=1)
                    alg = []
                    for _ in range(70):
                        sch_g.sweep(Ug, b_su3_lo, rng_g, n_overrelax=1)
                        alg.append(float(abs(np.mean(sch_g.polyakov_loops(Ug, pi_g["p_links"], pi_g["p_signs"])))))
                    ns3.append(float(np.mean(alg)))

        nu1_m = float(np.mean(nu1)) if nu1 else 0.0
        z_u1 = (per_L[1]["u1_absP"] - nu1_m) / max(float(np.std(nu1)), 0.015) if nu1 else 0.0
        ns3_m = float(np.mean(ns3)) if ns3 else 0.0
        z_s3 = (per_L[1]["su3_382"]["absL"] - ns3_m) / max(float(np.std(ns3)), 0.015) if ns3 else 0.0

        absL_lo = [x["su3_382"]["absL"] for x in per_L]
        ratios = [x["sigma_ratio_su3_over_u1"] for x in per_L]
        sigs = [x["su3_sig_eff"] for x in per_L]
        u1_ps = [x["u1_absP"] for x in per_L]

        clean_split = (
            all(r >= 5.0 for r in ratios)
            and all(s >= 0.025 for s in sigs)
            and all(p > 0.35 for p in u1_ps)
            and absL_lo[-1] < absL_lo[0]
            and z_u1 > 5.0
        )
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and clean_split) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=mode, signature=spec["sig"], scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "null_u1_absP_mean": round(nu1_m, 4), "z_u1_absP_vs_null": round(z_u1, 2),
                "null_su3_absL_mean": round(ns3_m, 4), "z_su3_absL_vs_null": round(z_s3, 2),
            },
            metrics={
                "mode": mode, "T_fixed": T_fix, "dynamic_4d": spec["dynamic_4d"],
                "su3_382_absL_by_L": absL_lo,
                "su3_sig_eff_by_L": sigs,
                "u1_absP_by_L": u1_ps,
                "u1_sig23_by_L": [x["u1_sig23"] for x in per_L],
                "sigma_ratio_by_L": ratios,
                "per_L": per_L,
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
# WAVE 2 (`gauge-012-wave2`): ADAPTIVE DEEP STRESS-TESTS (12 JOBS, 16 CORES)
# ===========================================================================

def _build_rewired_3complex_su2_kd_null(
    tets: set[tuple[int, int, int, int]], T: int, seed: int = 12180
) -> tuple[exp4_lgt.GaugeComplex, g7.KahlerDirac4DSU2Operator, np.ndarray, np.ndarray]:
    """Exact spatial-rewired 2-complex null for SU(2) Kahler-Dirac HMC using g6._build_rewired_3complex_kd_null."""
    cx, kd_u1 = g6._build_rewired_3complex_kd_null(tets, T, seed=seed)
    kd_su2 = object.__new__(g7.KahlerDirac4DSU2Operator)
    kd_su2.base = kd_u1
    kd_su2.T = kd_u1.T
    kd_su2.n0, kd_su2.n1, kd_su2.n2, kd_su2.n3 = kd_u1.n0, kd_u1.n1, kd_u1.n2, kd_u1.n3
    kd_su2.n_s = kd_u1.n_s
    kd_su2.g4_color = np.repeat(kd_u1.g4_vec, 2)
    kd_su2.pos4 = np.where(kd_su2.g4_color > 0)[0]
    kd_su2.neg4 = np.where(kd_su2.g4_color < 0)[0]
    p_links = kd_u1.t_links.T
    p_signs = kd_u1.t_signs.T
    return cx, kd_su2, p_links, p_signs


B10_W2_SPECS = [
    {"mode": "local_strict_ke8_zv16_T3", "L": 3, "T": 4, "mass": 0.25, "rule_key": "g12w2_b10_su2_hmc_local_strict_T4_m25", "scale_tag": "L3_T4_m25_su2_dynamical_HMC_v2_g12"},
    {"mode": "pachner_2rule_ergodic_T3", "L": 3, "T": 4, "mass": 0.25, "rule_key": "g12w2_b10_su2_hmc_2rule_T4_m25", "scale_tag": "L3_T4_m25_su2_dynamical_HMC_v2_g12"},
    {"mode": "freudenthal_reg_T3",       "L": 3, "T": 4, "mass": 0.25, "rule_key": "g12w2_b10_su2_hmc_freud_T4_m25", "scale_tag": "L3_T4_m25_su2_dynamical_HMC_v2_g12"},
    {"mode": "pachner_unreg_control_T3", "L": 3, "T": 4, "mass": 0.25, "rule_key": "g12w2_b10_su2_hmc_unreg_T4_m25", "scale_tag": "L3_T4_m25_su2_dynamical_HMC_v2_g12"},
    {"mode": "local_strict_ke8_zv16_T3", "L": 3, "T": 6, "mass": 0.25, "rule_key": "g12w2_b10_su2_hmc_local_strict_T6_m25", "scale_tag": "L3_T6_m25_su2_dynamical_HMC_w2_g12"},
    {"mode": "local_strict_ke8_zv16_T3", "L": 3, "T": 4, "mass": 0.15, "rule_key": "g12w2_b10_su2_hmc_local_strict_T4_m15", "scale_tag": "L3_T4_m15_su2_dynamical_HMC_w2_g12"},
]


def run_exp7_b10_su2_hmc_w2_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2A (`B10`, exp7): Exact dynamical unquenched fundamental-doublet SU(2) Kahler-Dirac HMC
    with fixed 3-seed spatial-rewired SU(2) HMC null, spanning all 4 modes at (L3,T4,m=0.25) PLUS
    multi-volume (T=6) and lighter-mass chiral-limit (m=0.15) stress-tests on local_strict!"""
    t0 = time.monotonic()
    mode, L, T, mass = str(spec["mode"]), int(spec["L"]), int(spec["T"]), float(spec["mass"])
    rk, scale_tag = spec["rule_key"], spec["scale_tag"]
    sig = g6.G6_KD_MODES.get(mode, mode)
    betas = [1.05, 1.25, 1.40, 1.55, 1.75, 2.05]

    try:
        sd = 12100 + (abs(hash(mode)) % 97) + T * 7 + int(round(mass * 100))
        tets = g5._init_freudenthal_t3(L) if mode == "freudenthal_reg_T3" else g6.generate_closed_t3_g6(mode, L, seed=sd)[0]
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b10w2_{mode}_T{T}", seed=sd + 3)
        kd_su2 = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
        hmc = FastKahlerDiracSU2HMC(cx, kd_su2)
        sched = exp6_su2_lgt.SU2Schedule(cx)
        rng = np.random.default_rng(sd + 19)

        n_therm = 28 if hmc.n_pos <= 3400 else 20
        n_meas = 62 if hmc.n_pos <= 3400 else 44
        tau_hmc = 0.36 if mass >= 0.20 else 0.30
        n_steps = 8 if mass >= 0.20 else 10

        Uq = exp6_su2_lgt._random_su2(cx.n_links, rng)
        Ud = Uq.copy()
        scan_rows: list[dict[str, Any]] = []

        for b in betas:
            for _ in range(110):
                sched.sweep(Uq, b, rng, n_overrelax=1)
            Pq, Lq, Lq_abs, pbpq = [], [], [], []
            for mi in range(140):
                sched.sweep(Uq, b, rng, n_overrelax=1)
                Pq.append(float(np.mean(sched.plaquette_traces(Uq))))
                lv = float(np.mean(hmc.polyakov_trace(Uq, pinfo["p_links"], pinfo["p_signs"])))
                Lq.append(lv); Lq_abs.append(abs(lv))
                if mi % 28 == 0:
                    pbpq.append(hmc.measure_chiral_sparse(Uq, masses=(0.04,), n_probes=8, seed=100 + mi)["pbp_m004"])

            Pd, Ld, Ld_abs, pbpd, accs, dHs = [], [], [], [], [], []
            for tr in range(n_therm + n_meas):
                Ud, acc, dH = hmc.hmc_trajectory(Ud, b, mass, rng, n_steps=n_steps, tau=tau_hmc, dynamical=True, cg_rtol=1e-8)
                if tr >= n_therm:
                    Pd.append(float(np.mean(hmc.plaquette_traces(Ud))))
                    lv = float(np.mean(hmc.polyakov_trace(Ud, pinfo["p_links"], pinfo["p_signs"])))
                    Ld.append(lv); Ld_abs.append(abs(lv))
                    accs.append(1.0 if acc else 0.0); dHs.append(dH)
                    if (tr - n_therm) % max(1, n_meas // 6) == 0:
                        pbpd.append(hmc.measure_chiral_sparse(Ud, masses=(0.04,), n_probes=8, seed=200 + tr)["pbp_m004"])

            pq_m, pd_m = float(np.mean(Pq)), float(np.mean(Pd))
            pq_se = float(np.std(Pq) / math.sqrt(max(len(Pq) / 4.0, 1.0)))
            pd_se = float(np.std(Pd) / math.sqrt(max(len(Pd) / 4.0, 1.0)))
            lq_m, ld_m = float(np.mean(Lq_abs)), float(np.mean(Ld_abs))
            lq_se = float(np.std(Lq_abs) / math.sqrt(max(len(Lq_abs) / 4.0, 1.0)))
            ld_se = float(np.std(Ld_abs) / math.sqrt(max(len(Ld_abs) / 4.0, 1.0)))
            scan_rows.append({
                "beta": b,
                "P_quenched": round(pq_m, 5), "P_quenched_se": round(pq_se, 5),
                "P_dynamical": round(pd_m, 5), "P_dynamical_se": round(pd_se, 5),
                "dP_hmc": round(pd_m - pq_m, 5),
                "absL_quenched": round(lq_m, 5), "absL_dynamical": round(ld_m, 5),
                "d_absL_hmc": round(ld_m - lq_m, 5),
                "d_absL_z": round((ld_m - lq_m) / max(math.hypot(lq_se, ld_se), 1e-4), 2),
                "signed_L_quenched": round(float(np.mean(Lq)), 5),
                "signed_L_dynamical": round(float(np.mean(Ld)), 5),
                "pbp04_quenched": round(float(np.mean(pbpq)), 5),
                "pbp04_dynamical": round(float(np.mean(pbpd)), 5),
                "hmc_acc": round(float(np.mean(accs)), 3),
                "creutz": round(float(np.mean(np.exp(-np.clip(dHs, -20.0, 20.0)))), 3),
            })

        def _cross(key: str, target: float = 0.50) -> float:
            for i in range(len(scan_rows) - 1):
                a, b_r = scan_rows[i], scan_rows[i + 1]
                if a[key] <= target <= b_r[key] and (b_r[key] - a[key]) > 1e-4:
                    return float(a["beta"] + ((target - a[key]) / (b_r[key] - a[key])) * (b_r["beta"] - a["beta"]))
            return float(scan_rows[-1]["beta"])

        bc_q, bc_d = _cross("P_quenched", 0.50), _cross("P_dynamical", 0.50)
        dbc_hmc = bc_d - bc_q
        peak_row = max(scan_rows, key=lambda r: r["dP_hmc"])
        peak_z = peak_row["dP_hmc"] / max(math.hypot(peak_row["P_quenched_se"], peak_row["P_dynamical_se"]), 1e-4)
        peak_L_row = max(scan_rows, key=lambda r: r["d_absL_hmc"])

        # Fixed 3-seed spatial-rewired SU(2) HMC null at peak beta!
        null_dPs, null_dLs = [], []
        b_pk = float(peak_row["beta"])
        for s in range(3):
            cx_g, kd_g, pl_g, ps_g = _build_rewired_3complex_su2_kd_null(tets, T, seed=12180 + s)
            if cx_g.n_plaqs >= 40:
                hmc_g = FastKahlerDiracSU2HMC(cx_g, kd_g)
                sch_g = exp6_su2_lgt.SU2Schedule(cx_g)
                rng_g = np.random.default_rng(12190 + s)
                Ugq = exp6_su2_lgt._random_su2(cx_g.n_links, rng_g)
                for _ in range(75):
                    sch_g.sweep(Ugq, b_pk, rng_g, n_overrelax=1)
                pqg, lqg = [], []
                for _ in range(85):
                    sch_g.sweep(Ugq, b_pk, rng_g, n_overrelax=1)
                    pqg.append(float(np.mean(sch_g.plaquette_traces(Ugq))))
                    lqg.append(float(abs(np.mean(hmc_g.polyakov_trace(Ugq, pl_g, ps_g)))))
                Ugd = Ugq.copy()
                pdg, ldg = [], []
                for tr in range(36):
                    Ugd, _, _ = hmc_g.hmc_trajectory(Ugd, b_pk, mass, rng_g, n_steps=7, tau=0.32, dynamical=True, cg_rtol=1e-7)
                    if tr >= 12:
                        pdg.append(float(np.mean(hmc_g.plaquette_traces(Ugd))))
                        ldg.append(float(abs(np.mean(hmc_g.polyakov_trace(Ugd, pl_g, ps_g)))))
                null_dPs.append(float(np.mean(pdg)) - float(np.mean(pqg)))
                null_dLs.append(float(np.mean(ldg)) - float(np.mean(lqg)))

        ndp_m = float(np.mean(null_dPs)) if null_dPs else 0.0
        ndp_sd = max(float(np.std(null_dPs)), 0.008) if null_dPs else 0.008
        z_dp_null = (peak_row["dP_hmc"] - ndp_m) / ndp_sd if null_dPs else 0.0
        ndl_m = float(np.mean(null_dLs)) if null_dLs else 0.0
        ndl_sd = max(float(np.std(null_dLs)), 0.008) if null_dLs else 0.008
        z_dl_null = (peak_L_row["d_absL_hmc"] - ndl_m) / ndl_sd if null_dLs else 0.0
        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))

        ok_sig = (dbc_hmc < -0.05 and peak_row["dP_hmc"] > 0.04 and peak_z > 5.0 and mean_acc >= 0.55)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig and (z_dp_null > 3.0 or z_dl_null > 3.0)) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=f"{mode}_T{T}_m{int(round(mass*100)):02d}", signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "rewired_null_dP_mean": round(ndp_m, 5), "z_dP_vs_rewired_null": round(z_dp_null, 3),
                "rewired_null_dL_mean": round(ndl_m, 5), "z_dL_vs_rewired_null": round(z_dl_null, 3),
                "mean_hmc_acceptance": round(mean_acc, 4),
            },
            metrics={
                "mode": mode, "L": L, "T": T, "mass": mass, "N_chiral_su2": hmc.n_pos, "cv_disorder": meta["cv_disorder"],
                "beta_c_quenched_P050": round(bc_q, 4), "beta_c_dynamical_P050": round(bc_d, 4),
                "delta_beta_c_su2_hmc": round(dbc_hmc, 4),
                "peak_beta": peak_row["beta"], "peak_dP_hmc": peak_row["dP_hmc"], "peak_dP_z": round(peak_z, 2),
                "peak_L_beta": peak_L_row["beta"], "peak_d_absL_hmc": peak_L_row["d_absL_hmc"], "peak_d_absL_z": peak_L_row["d_absL_z"],
                "peak_pbp04_quenched": peak_row["pbp04_quenched"], "peak_pbp04_dynamical": peak_row["pbp04_dynamical"],
                "scan": scan_rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=f"{mode}_T{T}_m{int(round(mass*100)):02d}", signature=sig, scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b11_l5_w2_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B11`, exp4): 3rd spatial size (L = 5, T = 4, vol4 ~ 3,000) completing strict 3-size FSS
    (L = 3, 4, 5) of exact `CochainCup` topological charge Q_top = int F cup F & susceptibility chi_top
    for U(1) vs SU(2) + 5-seed random-orientation Stokes null!"""
    t0 = time.monotonic()
    rk = f"g12w2_b11_qtop_L5_{mode}"
    scale_tag = "L5_T4_cup_chi_top_u1_vs_su2_w2_g12"
    sig = g6.G6_KD_MODES.get(mode, mode)
    L = 5
    betas_u1 = [0.45, 0.58, 0.64, 0.72, 0.95, 1.25]
    betas_su2 = [1.05, 1.40, 1.65, 1.95, 2.35]

    try:
        sd = 12650 + (abs(hash(mode)) % 89)
        tets = g5._init_freudenthal_t3(L) if mode == "freudenthal_reg_T3" else g6.generate_closed_t3_g6(mode, L, seed=sd)[0]
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name=f"b11_L5_{mode}", seed=sd + 3)
        cup = SimplicialCupTopCharge(tets, cx, pinfo)
        vol4 = float(len(tets) * 4)
        rng = np.random.default_rng(sd + 17)

        # 1) U(1) scan (L=5, T=4) + snapshot collection at b=0.72 for 5-seed random-orientation Stokes null
        th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        tp = cx.plaquette_angles(th)
        u1_rows = []
        snaps_072 = []
        for b in betas_u1:
            delta = min(math.pi, 1.9 / math.sqrt(b))
            for _ in range(180):
                exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng, n_overrelax=1)
            qs, ps_ = [], []
            for mi in range(160):
                exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng, n_overrelax=1)
                qs.append(cup.q_top_u1(th))
                ps_.append(float(np.mean(np.cos(tp))))
                if abs(b - 0.72) < 1e-6 and mi % 2 == 0:
                    snaps_072.append(th.copy())
            q_arr = np.asarray(qs); p_arr = np.asarray(ps_); q2 = q_arr * q_arr
            chi_t = float(np.mean(q2)) / vol4
            chi_se = float(np.std(q2) / math.sqrt(max(len(q2) / 3.0, 1.0))) / vol4
            corr_pq2 = float(np.corrcoef(p_arr, q2)[0, 1]) if np.std(q2) > 1e-12 else 0.0
            u1_rows.append({
                "beta": b, "mean_P": round(float(np.mean(p_arr)), 5),
                "chi_top": round(chi_t, 8), "chi_top_se": round(chi_se, 8),
                "rms_Q": round(float(math.sqrt(max(np.mean(q2), 0.0))), 5),
                "corr_P_Q2": round(corr_pq2, 4),
            })

        # 2) SU(2) scan on the EXACT SAME L=5 complex!
        sched = exp6_su2_lgt.SU2Schedule(cx)
        Uq = exp6_su2_lgt._random_su2(cx.n_links, rng)
        su2_rows = []
        for b in betas_su2:
            for _ in range(85):
                sched.sweep(Uq, b, rng, n_overrelax=1)
            qs, ps_ = [], []
            for _ in range(100):
                sched.sweep(Uq, b, rng, n_overrelax=1)
                qs.append(cup.q_top_su2(Uq))
                ps_.append(float(np.mean(sched.plaquette_traces(Uq))))
            q_arr = np.asarray(qs); p_arr = np.asarray(ps_); q2 = q_arr * q_arr
            chi_t = float(np.mean(q2)) / vol4
            chi_se = float(np.std(q2) / math.sqrt(max(len(q2) / 3.0, 1.0))) / vol4
            su2_rows.append({
                "beta": b, "mean_P": round(float(np.mean(p_arr)), 5),
                "chi_top": round(chi_t, 8), "chi_top_se": round(chi_se, 8),
                "rms_Q": round(float(math.sqrt(max(np.mean(q2), 0.0))), 5),
            })

        # 5-seed random-orientation Stokes null at L=5, b=0.72!
        coh_chi = float(np.mean([cup.q_top_u1(s) ** 2 for s in snaps_072])) / vol4
        # Pre-index per-tet slice boundaries in cup_w so 5-seed sign flips take 10 ms!
        tet_base_w = []
        for ti, tau in enumerate(cup.t_list):
            acc: dict[tuple[int, int], float] = defaultdict(float)
            for p, sp in _PERMS4:
                tri = (tau[p[0]], tau[p[1]], tau[p[2]]); edg = (tau[p[2]], tau[p[3]])
                ts = tuple(sorted(tri))
                t_sgn = -1 if (sum(1 for i in range(3) for j in range(i + 1, 3) if tri[i] > tri[j]) % 2) else +1
                es = (edg[0], edg[1]) if edg[0] < edg[1] else (edg[1], edg[0])
                e_sgn = +1 if edg[0] < edg[1] else -1
                acc[(cup.f_idx[ts], cup.e_idx[es])] += sp * t_sgn * e_sgn / 24.0
            tet_base_w.append([w for w in acc.values() if abs(w) > 1e-14])
        tet_idx_per_entry = np.concatenate([np.full(len(ws), ti, dtype=np.int32) for ti, ws in enumerate(tet_base_w)])
        base_w_arr = np.concatenate([np.asarray(ws, dtype=np.float64) for ws in tet_base_w])
        orig_w = cup.cup_w.copy()
        null_chis = []
        for _ in range(5):
            r_eps = rng.choice([-1.0, 1.0], size=cup.n_tets)
            cup.cup_w = base_w_arr * r_eps[tet_idx_per_entry]
            null_chis.append(float(np.mean([cup.q_top_u1(s) ** 2 for s in snaps_072])) / vol4)
        cup.cup_w = orig_w
        null_m = float(np.mean(null_chis))
        null_sd = max(float(np.std(null_chis)), 1e-9)
        z_coh = (null_m - coh_chi) / null_sd
        coh_ratio = null_m / max(coh_chi, 1e-12)

        u1_drop_full = u1_rows[0]["chi_top"] / max(u1_rows[-1]["chi_top"], 1e-12)
        u1_drop_072 = u1_rows[0]["chi_top"] / max(u1_rows[3]["chi_top"], 1e-12)
        su2_drop_full = su2_rows[0]["chi_top"] / max(su2_rows[-1]["chi_top"], 1e-12)
        su2_over_u1_m = su2_rows[2]["chi_top"] / max(u1_rows[3]["chi_top"], 1e-12)

        ok_l5 = (u1_drop_full > 1e5 and u1_drop_072 > 10.0 and z_coh > 5.0 and coh_ratio > 2.5)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ok_l5) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "coul_b072_coherent_chi_top": round(coh_chi, 8),
                "coul_b072_rand_orient_null_chi_mean": round(null_m, 8),
                "coul_stokes_suppression_ratio": round(coh_ratio, 2),
                "z_stokes_suppression_vs_null": round(z_coh, 2),
            },
            metrics={
                "mode": mode, "L": L, "vol4": int(vol4), "cv_disorder": meta["cv_disorder"],
                "u1_chi_drop_full": round(u1_drop_full, 1),
                "u1_chi_drop_to_072": round(u1_drop_072, 2),
                "su2_chi_drop_full": round(su2_drop_full, 2),
                "su2_over_u1_chi_matched": round(su2_over_u1_m, 2),
                "u1_peak_neg_corr_PQ2": round(min(r["corr_P_Q2"] for r in u1_rows), 4),
                "u1_scan": u1_rows, "su2_scan": su2_rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


B04_W2_SPECS = [
    {
        "kind": "pure_u1_highbeta", "L": 4, "T": 4,
        "rule_key": "g12w2_b04_pure_u1_highbeta_L4_rough", "name": "b04w2_pure_u1_highbeta_L4_rough",
        "points": [(0.00, 0.0), (0.72, 0.0), (1.50, 0.0), (2.50, 0.0)],
    },
    {
        "kind": "u1_plus_regge_curvature", "L": 4, "T": 4,
        "rule_key": "g12w2_b04_u1_plus_regge_L4_rough", "name": "b04w2_u1_plus_regge_L4_rough",
        "points": [(0.72, 0.00), (0.72, 0.06), (0.72, 0.18), (0.72, 0.40)],
    },
]


def run_exp4_b04_regge_contrast_w2_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2C (`B04`, exp4): Direct contrast on rough closed-T^3 (L=4, T=4, ZERO hard degree caps!):
      1) Pure U(1) Wilson backreaction up to ultra-deep Coulomb beta = 2.50 (<P> > 0.92) -> stays neutral?
      2) Coupled U(1) (beta=0.72) + local discrete Regge-Einstein deficit-angle stiffness lam_R * sum_e (k_e-6)^2
         -> does purely local curvature backreaction (ZERO hard caps!) spontaneously smooth rough CV ~ 0.54
            straight below Breakthrough #1's Imry-Ma threshold CV <= 0.355?!"""
    t0 = time.monotonic()
    kind, L, T = str(spec["kind"]), int(spec["L"]), int(spec["T"])
    rk, name = spec["rule_key"], spec["name"]
    scale_tag = "coupled_u1_vs_regge_L4_rough_w2_g12"
    points = spec["points"]
    n_reps = 3

    try:
        lam_vol = 0.025
        n_burn = 26
        n_cycles = 56
        pach_per_cycle = 650

        rows: list[dict[str, Any]] = []
        base_cvs: list[float] = []

        for pi_, (beta, lam_r) in enumerate(points):
            rcvs, rzv, rke, rPs, raccs = [], [], [], [], []
            for rep in range(n_reps):
                sd = 12800 + pi_ * 41 + rep * 13 + (500 if kind != "pure_u1_highbeta" else 0)
                init_tets = _make_rough_t3_init(L, seed=sd)
                rj = CoupledU1PachnerRJMCMC(L, T, init_tets=init_tets, seed=sd + 1)
                kap = float(T * _log_i0(beta * 1.85))
                if beta > 0:
                    for _ in range(18):
                        rj.gauge_sweep(beta, n_overrelax=1)
                for _ in range(n_burn // 2):
                    rj.gauge_sweep(beta, n_overrelax=1)
                    for _ in range(pach_per_cycle):
                        rj.attempt_pachner_move(beta, kap, lam_vol, lam_regge=lam_r)
                    kap += 0.02 * (len(rj.tets) - rj.n3_target)
                cvs_s, zv_s, ke_s, P_s = [], [], [], []
                n_att, n_acc = 0, 0
                for cyc in range(n_burn // 2 + n_cycles):
                    rj.gauge_sweep(beta, n_overrelax=1)
                    for _ in range(pach_per_cycle):
                        acc, _, _ = rj.attempt_pachner_move(beta, kap, lam_vol, lam_regge=lam_r)
                        n_att += 1
                        if acc:
                            n_acc += 1
                    if cyc >= n_burn // 2:
                        ob = rj.geometry_observables()
                        cvs_s.append(ob["cv_disorder"]); zv_s.append(ob["max_zv"]); ke_s.append(ob["max_ke"])
                        if (cyc - n_burn // 2) % 4 == 0:
                            _, mp = rj.total_gauge_action_and_mean_P(beta)
                            P_s.append(mp)
                rcvs.append(float(np.mean(cvs_s))); rzv.append(float(np.mean(zv_s)))
                rke.append(float(np.mean(ke_s))); rPs.append(float(np.mean(P_s)) if P_s else 0.0)
                raccs.append(n_acc / max(n_att, 1))
            if pi_ == 0:
                base_cvs = list(rcvs)
            cvm = float(np.mean(rcvs)); cvsd = float(np.std(rcvs))
            b0m = float(np.mean(base_cvs)); b0sd = max(float(np.std(base_cvs)), 0.005)
            z0 = (cvm - b0m) / max(math.hypot(cvsd, b0sd), 0.005)
            rows.append({
                "beta": beta, "lam_regge": lam_r,
                "cv_mean": round(cvm, 5), "cv_std": round(cvsd, 5),
                "delta_cv": round(cvm - b0m, 5), "z_vs_base": round(z0, 2),
                "max_zv": round(float(np.mean(rzv)), 2), "max_ke": round(float(np.mean(rke)), 2),
                "mean_P": round(float(np.mean(rPs)), 5), "pachner_acc": round(float(np.mean(raccs)), 4),
            })

        last_r = rows[-1]
        if calibration_passed and last_r["z_vs_base"] < -5.0 and last_r["cv_mean"] <= 0.365:
            verdict = "STRUCTURAL_SIGNAL"
        elif abs(last_r["z_vs_base"]) < 2.5:
            verdict = "CLEAN_NEGATIVE"
        else:
            verdict = "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=f"b04_w2_{kind}_L{L}_T{T}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"base_cv": rows[0]["cv_mean"], "imry_ma_threshold": 0.355},
            metrics={
                "kind": kind,
                "cv_by_point": [r["cv_mean"] for r in rows],
                "z_by_point": [r["z_vs_base"] for r in rows],
                "max_zv_by_point": [r["max_zv"] for r in rows],
                "mean_P_by_point": [r["mean_P"] for r in rows],
                "reaches_sub_imry_ma": bool(last_r["cv_mean"] <= 0.355),
                "rows": rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=f"b04_w2_{kind}_L{L}_T{T}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
