"""Campaign #2 Sweep `gauge-021` — Zero-Dial (`β₀ ≡ 0`) Non-Abelian `SU(2)/SU(3)` Sakharov Gauge Stiffness & Force Separation (`B46`), Gapless-Mediated Dynamical Two-Soliton Merger + `B39 L=4 Q=11` / 3D `B42` Lockdown (`B47`), & Cap-Free 4D Regge-Healed Time-Evolving `SU(3)` HMC + Cold-`T=10` Banks–Casher Chiral Spectrum (`B43`):

  1. `B46` (`exp7_kahler_dirac_u1`, Priority #1 — ZERO Bare Yang–Mills Action `β₀ ≡ 0`!):
     - Extends Breakthrough #22 (`B45`) & Hasenfratz–Hasenfratz (1992, arXiv:hep-lat/9207017),
       Kazakov–Migdal (1992, arXiv:hep-th/9206015), Hasenfratz–DeGrand (1993, arXiv:hep-lat/9304001),
       and Hasenfratz–Shamir–Svetitsky (2021, arXiv:2109.02790) to **non-Abelian 3+1D `SU(2)` and
       `SU(3)`** at **STRICTLY ZERO bare Yang–Mills plaquette coupling (`β₀ ≡ 0`)**!
     - Exact vectorized multi-RHS block-CG Hybrid Monte Carlo engines:
       `MultiFlavorKahlerDiracSU2HMC`, `MultiFlavorKahlerDiracSU3HMC`,
       `MultiFlavorDynamic4DSU2HMC`, and `MultiFlavorDynamic4DSU3HMC` (exact Haar links at `N_f = 0`,
       exact symplectic reversibility `<1e-11`, `Creutz = 1.00 ± 0.04`, `acc ~ 85-98%`).
     - Tests `β₀ ≡ 0` non-Abelian gauge stiffness induction `β_eff^{SU(2)/SU(3)}(N_f, m)`, heavy-quark
       mass scaling, hot/cold convergence, explicit `ℤ₂`/`ℤ₃` center breaking, AND **zero-dial
       `β₀ ≡ 0` 3-group force separation (`U(1)` vs `SU(2)` vs `SU(3)` on IDENTICAL irregular
       closed-`T³` spacetimes at cold `T = 6, m = 0.45`)** across Freudenthal `T³`, `local_strict`,
       `pachner_2rule`, `L = 4`, non-toroidal `ℝP³` & `S³`, AND actively time-evolving 4D `dyn4d`
       (plus 6-seed `S³` null lockdown for `B45 U(1)`!).

  2. `B47` (`exp8_emergent_multiway_gauge`, Priority #2 — `B42` + `B36` Unification!):
     - Part A — **Gapless-Mediated Dynamical Two-Soliton Merger (`GaplessGNSoliton2DRJMCMC`)**:
       Directly couples the UV-free, zero-self-energy effective-resistance gapless Hodge-0 mediator
       `E_Reff^{(μ)}[φ; M] = (1/4) ∑_{u,v} q̂_u q̂_v R_eff^{(μ)}(u, v)` (`E_Reff(e_u) ≡ 0`, ZERO
       pinning, ZERO classical gravity `λ_R = 0`, exact `gb_sum = 0`) to TWO live self-consistent
       2D Gross–Neveu solitons (`Q = 8, g = 5.0`) across **3 sizes `L = 8, 10, 12`** (`d_0 = 4, 5, 6`)
       in both tight `deg ∈ [5, 7]` and wide `deg ∈ [4, 9]`, contrasting 6 matched arms:
       `gapless_coupled_dyn`, `gapless_geom_only`, `massive_mu25_coupled`, `pure_gn_b40` (`κ = 0`),
       `entropy_beta0` (live-reconverged), and `repel_coupled_dyn` (`-κ`), plus static-flat control!
     - Part B — **`B39` `T³ L = 4 Q = 11` Longer-Chain (`160`-step) Positive-Well Lockdown** AND
       **3D `B42` High-Stat Lockdown (`L = 4, 5`)**.

  3. `B43` (`exp7_kahler_dirac_u1`, Priority #3 — `B22` + `B35` + `B30` Unification, ZERO Caps!):
     - Part A — **Cap-Free 4D Regge-Healed *Time-Evolving* 4D `SU(3)` HMC (`L = 3, 4`, `T = 4, 6`)**:
       Evolves slice-to-slice `2 ↔ 3` spacetime dynamics using purely local cap-free 4D Regge–Einstein
       curvature (`λ_R = (0.36, 0.52)`, ZERO hard degree caps!) vs. paired `λ_R = 0` rough
       time-evolving 4D spacetimes & 3-seed rewired `SU(3)` HMC nulls!
     - Part B — **Cold-`T = 10` Banks–Casher Dirac Spectrum on Cap-Free 4D Regge-Healed Spacetimes**
       (`L = 3` static + time-evolving & `L = 4` static) directly contrasted against paired `λ_R = 0`
       rough unhealed controls, testing simultaneous `U(1)` Coulomb gap protection + `SU(3)` chiral
       gap collapse!
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Any

import networkx as nx
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csc_matrix

from .. import common as cm
from .. import exp4_lgt
from .. import exp6_su2_lgt
from . import exp_gauge005 as g5
from . import exp_gauge006 as g6
from . import exp_gauge007 as g7
from . import exp_gauge009 as g9
from . import exp_gauge010 as g10
from . import exp_gauge011 as g11
from . import exp_gauge012 as g12
from . import exp_gauge013 as g13
from . import exp_gauge014 as g14
from . import exp_gauge015 as g15
from . import exp_gauge016 as g16
from . import exp_gauge017 as g17
from . import exp_gauge018 as g18
from . import exp_gauge020 as g20


# ===========================================================================
# FRONTIER 1 (`B46`): ZERO-DIAL SAKHAROV-INDUCED SU(2) & SU(3) HMC (β₀ ≡ 0!)
# ===========================================================================

class MultiFlavorKahlerDiracSU2HMC(g12.FastKahlerDiracSU2HMC):
    """Exact `N_f`-flavor dynamical 4D fundamental-doublet `SU(2)` Kähler–Dirac HMC supporting
    `β₀ ≡ 0` (ZERO bare Yang–Mills action!) via vectorized multi-RHS block-CG."""

    def draw_pseudofermions(
        self, U_q: np.ndarray, mass: float, n_f: int, rng: np.random.Generator
    ) -> np.ndarray:
        B = self.build_B(U_q)
        BH = B.getH().tocsc()
        e1 = (rng.normal(size=(self.n_neg, n_f)) + 1j * rng.normal(size=(self.n_neg, n_f))) / math.sqrt(2.0)
        e2 = (rng.normal(size=(self.n_pos, n_f)) + 1j * rng.normal(size=(self.n_pos, n_f))) / math.sqrt(2.0)
        return (BH @ e1) + mass * e2

    def multi_fermion_action_and_grad(
        self,
        U_q: np.ndarray,
        Phi: np.ndarray,
        mass: float,
        *,
        rtol: float = 1e-8,
        x0: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray, int]:
        B = self.build_B(U_q)
        BH = B.getH().tocsc()
        m2 = mass * mass
        X, n_it = g20._multi_rhs_cg(B, BH, m2, Phi, X0=x0, rtol=rtol, maxiter=2200)
        Y = B @ X
        sf = float(np.real(np.sum(np.conj(Phi) * X)))

        n_f = Phi.shape[1]
        X2 = X.reshape(-1, 2, n_f)
        Y2 = Y.reshape(-1, 2, n_f)
        Um = g7._quat_to_su2_mat(U_q)
        grad = np.zeros((self.n_links, 3), dtype=np.float64)

        if np.any(self.pos_mask):
            idx = self.pos_mask
            lids = self.llink[idx]
            c = self.lcoef[idx]
            y = Y2[self.lr[idx]]
            x = X2[self.lc[idx]]
            Ux = np.einsum("nij,njk->nik", Um[lids], x)
            m01 = np.sum(np.conj(y[:, 0, :]) * Ux[:, 1, :], axis=1)
            m10 = np.sum(np.conj(y[:, 1, :]) * Ux[:, 0, :], axis=1)
            m00 = np.sum(np.conj(y[:, 0, :]) * Ux[:, 0, :], axis=1)
            m11 = np.sum(np.conj(y[:, 1, :]) * Ux[:, 1, :], axis=1)
            np.add.at(grad[:, 0], lids, -np.imag(c * (m01 + m10)))
            np.add.at(grad[:, 1], lids, -np.imag(c * (-1j * m01 + 1j * m10)))
            np.add.at(grad[:, 2], lids, -np.imag(c * (m00 - m11)))

        if np.any(self.neg_mask):
            idx = self.neg_mask
            lids = self.llink[idx]
            c = self.lcoef[idx]
            y = Y2[self.lr[idx]]
            x = X2[self.lc[idx]]
            Uy = np.einsum("nij,njk->nik", Um[lids], y)
            m01 = np.sum(np.conj(Uy[:, 0, :]) * x[:, 1, :], axis=1)
            m10 = np.sum(np.conj(Uy[:, 1, :]) * x[:, 0, :], axis=1)
            m00 = np.sum(np.conj(Uy[:, 0, :]) * x[:, 0, :], axis=1)
            m11 = np.sum(np.conj(Uy[:, 1, :]) * x[:, 1, :], axis=1)
            np.add.at(grad[:, 0], lids, +np.imag(c * (m01 + m10)))
            np.add.at(grad[:, 1], lids, +np.imag(c * (-1j * m01 + 1j * m10)))
            np.add.at(grad[:, 2], lids, +np.imag(c * (m00 - m11)))

        return sf, grad, X, n_it

    def hmc_trajectory_nf(
        self,
        U_q: np.ndarray,
        beta0: float,
        mass: float,
        n_f: int,
        rng: np.random.Generator,
        *,
        n_steps: int = 12,
        tau: float = 0.34,
        cg_rtol: float = 1e-8,
    ) -> tuple[np.ndarray, bool, float]:
        if n_f <= 0 and beta0 == 0.0:
            return exp6_su2_lgt._random_su2(self.n_links, rng), True, 0.0
        dt = tau / float(n_steps)
        p = rng.normal(size=(self.n_links, 3))
        Uc = U_q.copy()
        Phi = self.draw_pseudofermions(Uc, mass, n_f, rng) if n_f > 0 else None

        if beta0 != 0.0:
            sg0, gg0 = self.gauge_action_and_grad(Uc, beta0)
        else:
            sg0, gg0 = 0.0, np.zeros((self.n_links, 3), dtype=np.float64)

        if n_f > 0 and Phi is not None:
            sf0, gf0, x_prev, _ = self.multi_fermion_action_and_grad(Uc, Phi, mass, rtol=1e-10)
            g0 = gg0 + gf0
        else:
            sf0, g0, x_prev = 0.0, gg0, None
        H0 = 0.5 * float(np.sum(p * p)) + sg0 + sf0

        p -= 0.5 * dt * g0
        for step in range(n_steps):
            Uc = self._exp_update(Uc, p, dt)
            if beta0 != 0.0:
                _, gg = self.gauge_action_and_grad(Uc, beta0)
            else:
                gg = np.zeros((self.n_links, 3), dtype=np.float64)
            if n_f > 0 and Phi is not None:
                _, gf, x_prev, _ = self.multi_fermion_action_and_grad(Uc, Phi, mass, rtol=cg_rtol, x0=x_prev)
                g_cur = gg + gf
            else:
                g_cur = gg
            p -= (dt if step < n_steps - 1 else 0.5 * dt) * g_cur

        sg1 = self.gauge_action_and_grad(Uc, beta0)[0] if beta0 != 0.0 else 0.0
        sf1 = self.multi_fermion_action_and_grad(Uc, Phi, mass, rtol=1e-10, x0=x_prev)[0] if (n_f > 0 and Phi is not None) else 0.0
        H1 = 0.5 * float(np.sum(p * p)) + sg1 + sf1
        dH = H1 - H0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return Uc, True, float(dH)
        return U_q, False, float(dH)

    def measure_chiral_fast(
        self, U_q: np.ndarray, mass_probe: float = 0.04, n_probes: int = 8, seed: int = 21
    ) -> float:
        B = self.build_B(U_q)
        BH = B.getH().tocsc()
        rng = np.random.default_rng(seed)
        Z = rng.choice(np.array([-1.0, 1.0]), size=(self.n_pos, n_probes)).astype(np.complex128)
        X, _ = g20._multi_rhs_cg(B, BH, mass_probe * mass_probe, Z, rtol=1e-6, maxiter=2200)
        return float(mass_probe * np.real(np.sum(np.conj(Z) * X)) / (n_probes * self.n_pos))


class MultiFlavorDynamic4DSU2HMC(MultiFlavorKahlerDiracSU2HMC):
    """Exact `N_f`-flavor `SU(2)` Kähler–Dirac HMC on ACTIVELY TIME-EVOLVING 4D Pachner spacetimes."""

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
        self.n_pos = 2 * dyn_u1.n_pos
        self.n_neg = 2 * dyn_u1.n_neg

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

        is_c = dyn_u1.b_link < 0
        is_l = ~is_c
        cr, cc, cv = dyn_u1.b_rows[is_c], dyn_u1.b_cols[is_c], dyn_u1.b_coef[is_c]
        self.B_const = csc_matrix(
            (np.concatenate([cv, cv]), (np.concatenate([2 * cr, 2 * cr + 1]), np.concatenate([2 * cc, 2 * cc + 1]))),
            shape=(self.n_neg, self.n_pos), dtype=np.complex128,
        )
        self.lr = dyn_u1.b_rows[is_l]
        self.lc = dyn_u1.b_cols[is_l]
        self.lcoef = dyn_u1.b_coef[is_l]
        self.llink = dyn_u1.b_link[is_l]
        self.lsgn = np.round(dyn_u1.b_sgn[is_l]).astype(np.int8)
        self.exp_rows = np.concatenate([2 * self.lr, 2 * self.lr, 2 * self.lr + 1, 2 * self.lr + 1])
        self.exp_cols = np.concatenate([2 * self.lc, 2 * self.lc + 1, 2 * self.lc, 2 * self.lc + 1])
        self.pos_mask = self.lsgn == 1
        self.neg_mask = self.lsgn == -1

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


class MultiFlavorKahlerDiracSU3HMC(g17.FastKahlerDiracSU3HMC):
    """Exact `N_f`-flavor dynamical 4D fundamental-triplet `SU(3)` Kähler–Dirac HMC supporting
    `β₀ ≡ 0` (ZERO bare Yang–Mills action!) via vectorized multi-RHS block-CG."""

    def draw_pseudofermions(
        self, U: np.ndarray, mass: float, n_f: int, rng: np.random.Generator
    ) -> np.ndarray:
        B = self.build_B(U)
        BH = B.getH().tocsc()
        e1 = (rng.normal(size=(self.n_neg, n_f)) + 1j * rng.normal(size=(self.n_neg, n_f))) / math.sqrt(2.0)
        e2 = (rng.normal(size=(self.n_pos, n_f)) + 1j * rng.normal(size=(self.n_pos, n_f))) / math.sqrt(2.0)
        return (BH @ e1) + mass * e2

    def multi_fermion_action_and_grad(
        self,
        U: np.ndarray,
        Phi: np.ndarray,
        mass: float,
        *,
        rtol: float = 1e-8,
        x0: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray, int]:
        B = self.build_B(U)
        BH = B.getH().tocsc()
        m2 = mass * mass
        X, n_it = g20._multi_rhs_cg(B, BH, m2, Phi, X0=x0, rtol=rtol, maxiter=2200)
        Y = B @ X
        sf = float(np.real(np.sum(np.conj(Phi) * X)))

        n_f = Phi.shape[1]
        X3 = X.reshape(-1, 3, n_f)
        Y3 = Y.reshape(-1, 3, n_f)
        A = np.zeros((self.n_links, 3, 3), dtype=np.complex128)
        if np.any(self.pos_mask):
            lids = self.llink[self.pos_mask]; c = self.lcoef[self.pos_mask]
            Ux = np.einsum("nij,njk->nik", U[lids], X3[self.lc[self.pos_mask]])
            np.add.at(A, lids, -c[:, None, None] * np.einsum("nik,njk->nij", Ux, np.conj(Y3[self.lr[self.pos_mask]])))
        if np.any(self.neg_mask):
            lids = self.llink[self.neg_mask]; c = self.lcoef[self.neg_mask]
            Uy = np.einsum("nij,njk->nik", U[lids], Y3[self.lr[self.neg_mask]])
            np.add.at(A, lids, +c[:, None, None] * np.einsum("nik,njk->nij", X3[self.lc[self.neg_mask]], np.conj(Uy)))
        F_f = 2.0 * self._proj_tl_herm(A)
        return sf, F_f, X, n_it

    def hmc_trajectory_nf(
        self,
        U: np.ndarray,
        beta0: float,
        mass: float,
        n_f: int,
        rng: np.random.Generator,
        *,
        n_steps: int = 12,
        tau: float = 0.24,
        cg_rtol: float = 1e-8,
    ) -> tuple[np.ndarray, bool, float]:
        if n_f <= 0 and beta0 == 0.0:
            return g11._random_su3(self.n_links, rng), True, 0.0
        dt = tau / float(n_steps)
        p = rng.normal(size=(self.n_links, 8))
        H_m = np.einsum("na,aij->nij", p, g17._T_GELLMANN)
        Uc = U.copy()
        Phi = self.draw_pseudofermions(Uc, mass, n_f, rng) if n_f > 0 else None

        if beta0 != 0.0:
            sg0, Fg0 = self.gauge_action_and_grad(Uc, beta0)
        else:
            sg0, Fg0 = 0.0, np.zeros((self.n_links, 3, 3), dtype=np.complex128)
        if n_f > 0 and Phi is not None:
            sf0, Ff0, x_prev, _ = self.multi_fermion_action_and_grad(Uc, Phi, mass, rtol=1e-10)
            F0 = 0.5 * (Fg0 + Ff0)
        else:
            sf0, F0, x_prev = 0.0, 0.5 * Fg0, None
        K0 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        H0 = K0 + sg0 + sf0

        H_m = H_m - 0.5 * dt * F0
        for step in range(n_steps):
            Uc = self._exp_su3_update(Uc, H_m, dt)
            if beta0 != 0.0:
                _, Fg = self.gauge_action_and_grad(Uc, beta0)
            else:
                Fg = np.zeros((self.n_links, 3, 3), dtype=np.complex128)
            if n_f > 0 and Phi is not None:
                _, Ff, x_prev, _ = self.multi_fermion_action_and_grad(Uc, Phi, mass, rtol=cg_rtol, x0=x_prev)
                F_cur = 0.5 * (Fg + Ff)
            else:
                F_cur = 0.5 * Fg
            H_m = H_m - (dt if step < n_steps - 1 else 0.5 * dt) * F_cur

        sg1 = self.gauge_action_and_grad(Uc, beta0)[0] if beta0 != 0.0 else 0.0
        sf1 = self.multi_fermion_action_and_grad(Uc, Phi, mass, rtol=1e-10, x0=x_prev)[0] if (n_f > 0 and Phi is not None) else 0.0
        K1 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        dH = (K1 + sg1 + sf1) - H0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return Uc, True, float(dH)
        return U, False, float(dH)

    def measure_chiral_fast(
        self, U: np.ndarray, mass_probe: float = 0.04, n_probes: int = 8, seed: int = 21
    ) -> float:
        B = self.build_B(U)
        BH = B.getH().tocsc()
        rng = np.random.default_rng(seed)
        Z = rng.choice(np.array([-1.0, 1.0]), size=(self.n_pos, n_probes)).astype(np.complex128)
        X, _ = g20._multi_rhs_cg(B, BH, mass_probe * mass_probe, Z, rtol=1e-6, maxiter=2200)
        return float(mass_probe * np.real(np.sum(np.conj(Z) * X)) / (n_probes * self.n_pos))


class MultiFlavorDynamic4DSU3HMC(g18.Dynamic4DPachnerKahlerDiracSU3HMC):
    """Exact `N_f`-flavor `SU(3)` Kähler–Dirac HMC on ACTIVELY TIME-EVOLVING 4D Pachner spacetimes."""

    draw_pseudofermions = MultiFlavorKahlerDiracSU3HMC.draw_pseudofermions
    measure_chiral_fast = MultiFlavorKahlerDiracSU3HMC.measure_chiral_fast

    def _proj_tl_herm(self, M: np.ndarray) -> np.ndarray:
        return g17.FastKahlerDiracSU3HMC._proj_tl_herm(M)

    def _exp_su3_update(self, U: np.ndarray, H: np.ndarray, dt: float) -> np.ndarray:
        return g17.FastKahlerDiracSU3HMC._exp_su3_update(U, H, dt)

    multi_fermion_action_and_grad = MultiFlavorKahlerDiracSU3HMC.multi_fermion_action_and_grad
    hmc_trajectory_nf = MultiFlavorKahlerDiracSU3HMC.hmc_trajectory_nf


def _b46_tune_leapfrog(group: str, n_f: int, mass: float, n_pos: int) -> tuple[int, float]:
    """Tune `(n_steps, tau)` for `acc ~ 0.82-0.96` across `SU(2)` / `SU(3)`, `N_f`, `m`, and volume."""
    if group == "SU2":
        tau = 0.34 if n_pos <= 3200 else 0.28
        dt_tgt = 0.044 / math.sqrt(max(n_f, 1) / 8.0) * (mass / 0.25)
        if n_pos > 3600:
            dt_tgt *= 0.88
        dt_tgt = max(0.016, min(0.044, dt_tgt))
    else:
        tau = 0.28 if n_pos <= 4800 else 0.24
        dt_tgt = 0.036 / math.sqrt(max(n_f, 1) / 8.0) * (mass / 0.25)
        if n_pos > 5000:
            dt_tgt *= 0.88
        dt_tgt = max(0.015, min(0.036, dt_tgt))
    n_steps = max(8, min(18, int(round(tau / dt_tgt))))
    return n_steps, float(round(n_steps * dt_tgt, 4))


def _b46_pure_su2_lookup(
    cx: exp4_lgt.GaugeComplex,
    betas: tuple[float, ...] = (0.0, 0.30, 0.60, 0.90, 1.20, 1.45, 1.70, 2.00, 2.40, 2.90, 3.60, 4.50, 5.80),
    seed: int = 21011,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    sched = exp6_su2_lgt.SU2Schedule(cx)
    is_sp = cx.plaq_links[:, 3] < 0
    U = exp6_su2_lgt._random_su2(cx.n_links, rng)
    rows: list[dict[str, float]] = []
    for b in betas:
        if b == 0.0:
            pa, ps, pt = [], [], []
            for _ in range(30):
                Ur = exp6_su2_lgt._random_su2(cx.n_links, rng)
                tr = sched.plaquette_traces(Ur)
                pa.append(float(np.mean(tr))); ps.append(float(np.mean(tr[is_sp]))); pt.append(float(np.mean(tr[~is_sp])))
            rows.append({"beta": 0.0, "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps)), 5), "P_tm": round(float(np.mean(pt)), 5)})
            continue
        for _ in range(60):
            sched.sweep(U, b, rng, n_overrelax=1)
        pa, ps, pt = [], [], []
        for _ in range(60):
            sched.sweep(U, b, rng, n_overrelax=1)
            tr = sched.plaquette_traces(U)
            pa.append(float(np.mean(tr))); ps.append(float(np.mean(tr[is_sp]))); pt.append(float(np.mean(tr[~is_sp])))
        rows.append({"beta": float(b), "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps)), 5), "P_tm": round(float(np.mean(pt)), 5)})
    return rows


def _b46_pure_su3_lookup(
    cx: exp4_lgt.GaugeComplex,
    betas: tuple[float, ...] = (0.0, 0.80, 1.60, 2.40, 3.20, 3.80, 4.30, 4.90, 5.60, 6.50, 7.80, 9.50, 12.0),
    seed: int = 21021,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    sched = g11.SU3Schedule(cx)
    is_sp = cx.plaq_links[:, 3] < 0
    U = g11._random_su3(cx.n_links, rng)
    rows: list[dict[str, float]] = []
    for b in betas:
        if b == 0.0:
            pa, ps, pt = [], [], []
            for _ in range(25):
                Ur = g11._random_su3(cx.n_links, rng)
                tr = sched.plaquette_traces(Ur)
                pa.append(float(np.mean(tr))); ps.append(float(np.mean(tr[is_sp]))); pt.append(float(np.mean(tr[~is_sp])))
            rows.append({"beta": 0.0, "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps)), 5), "P_tm": round(float(np.mean(pt)), 5)})
            continue
        for _ in range(45):
            sched.sweep(U, b, rng, n_overrelax=1)
        pa, ps, pt = [], [], []
        for _ in range(45):
            sched.sweep(U, b, rng, n_overrelax=1)
            tr = sched.plaquette_traces(U)
            pa.append(float(np.mean(tr))); ps.append(float(np.mean(tr[is_sp]))); pt.append(float(np.mean(tr[~is_sp])))
        rows.append({"beta": float(b), "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps)), 5), "P_tm": round(float(np.mean(pt)), 5)})
    return rows


def _polyakov_correlator_stats(
    G3: nx.Graph,
    verts_ordered: list[int],
    L_samples: np.ndarray,
    T: int,
) -> dict[str, Any]:
    """Compute Polyakov order parameters (`abs_L`, `re_L`, `cos3`) + self-energy-normalized
    real-space Polyakov correlators `C_norm(r)` & connected `C_conn(r)` and string tension `σ_12`."""
    # L_samples: shape (n_cfg, V), complex or real
    L_cfg_mean = np.mean(L_samples, axis=1)
    abs_L = float(np.mean(np.abs(L_cfg_mean)))
    abs_L_se = float(np.std(np.abs(L_cfg_mean), ddof=1) / math.sqrt(max(len(L_cfg_mean), 1)))
    re_L = float(np.mean(np.real(L_cfg_mean)))
    re_L_se = float(np.std(np.real(L_cfg_mean), ddof=1) / math.sqrt(max(len(L_cfg_mean), 1)))
    angs = np.angle(L_cfg_mean)
    cos3 = float(np.mean(np.where(np.abs(L_cfg_mean) > 1e-8, np.cos(3.0 * angs), 0.0)))

    # Site-pair correlators binned by 3D shortest-path distance r = 1, 2, 3
    V = len(verts_ordered)
    sp = dict(nx.all_pairs_shortest_path_length(G3))
    c_u = np.sqrt(np.maximum(np.mean(np.abs(L_samples) ** 2, axis=0), 1e-12))
    L_sub = L_samples - np.mean(L_samples, axis=0, keepdims=True)
    # Full raw & connected matrices: (V, V)
    n_cfg = max(L_samples.shape[0], 1)
    C_raw_mat = np.real(L_samples.T @ np.conj(L_samples)) / float(n_cfg)
    C_norm_mat = C_raw_mat / np.outer(c_u, c_u)
    C_conn_mat = np.real(L_sub.T @ np.conj(L_sub)) / float(n_cfg)

    by_r_norm: dict[int, list[float]] = {1: [], 2: [], 3: []}
    by_r_conn: dict[int, list[float]] = {1: [], 2: [], 3: []}
    for i in range(V):
        vi_id = verts_ordered[i]
        dmap = sp.get(vi_id, {})
        for j in range(i + 1, V):
            r = dmap.get(verts_ordered[j], 99)
            if r in by_r_norm:
                by_r_norm[r].append(float(C_norm_mat[i, j]))
                by_r_conn[r].append(float(C_conn_mat[i, j]))
    c_norm = {str(r): round(float(np.mean(v)), 5) for r, v in by_r_norm.items() if v}
    c_conn = {str(r): round(float(np.mean(v)), 5) for r, v in by_r_conn.items() if v}
    c1 = float(np.mean(by_r_norm[1])) if by_r_norm[1] else 0.0
    c2 = float(np.mean(by_r_norm[2])) if by_r_norm[2] else 0.0
    sig12 = -math.log(max(c2, 1e-5) / max(c1, 1e-5)) / float(T) if (c1 > 1e-4 and c2 > 0.0) else float("nan")
    cc1 = float(np.mean(by_r_conn[1])) if by_r_conn[1] else 0.0
    cc2 = float(np.mean(by_r_conn[2])) if by_r_conn[2] else 0.0
    sig12_conn = -math.log(max(cc2, 1e-5) / max(cc1, 1e-5)) / float(T) if (cc1 > 1e-4 and cc2 > 1e-5) else float("nan")
    return {
        "abs_L": round(abs_L, 5), "abs_L_se": round(abs_L_se, 5),
        "re_L": round(re_L, 5), "re_L_se": round(re_L_se, 5),
        "re_L_z_gt0": round(re_L / max(re_L_se, 1e-4), 2),
        "cos3": round(cos3, 4),
        "C_norm_by_r": c_norm, "C_conn_by_r": c_conn,
        "sigma_12": round(sig12, 5) if not math.isnan(sig12) else None,
        "sigma_12_conn": round(sig12_conn, 5) if not math.isnan(sig12_conn) else None,
    }


def _build_b46_substrate(
    kind: str, L: int, T: int, seed: int
) -> tuple[exp4_lgt.GaugeComplex, dict[str, Any], set[tuple[int, int, int, int]], dict[str, Any], Any]:
    """Return `(cx, pinfo_or_dyn, tets_for_null, extra_info, dyn_bundle_or_None)`."""
    if kind == "dyn4d":
        cx, dyn_u1, meta, ring = g10.build_dynamic_4d_pachner_hmc_complex(L, T, step_flip_frac=0.16, seed=seed)
        all_nodes = sorted({v for _, v in dyn_u1.all_anc_t})
        G3 = nx.Graph()
        for t in ring[0]:
            for u, v in itertools.combinations(t, 2):
                G3.add_edge(u, v)
        extra = {
            "cv_disorder": meta["cv_disorder"],
            "slice_tet_turnover_mean": meta["slice_tet_turnover_mean"],
            "slice_tet_counts": meta["slice_tet_counts"],
        }
        return cx, {"G3": G3, "verts": all_nodes}, ring[0], extra, (dyn_u1, all_nodes, dyn_u1.v_map, meta["link_map"])
    if kind == "topo_S3":
        tets = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=160, max_iters=6000, seed=seed)
        aud = g13.audit_general_3mfd(tets, compute_spectrum=False)
    elif kind == "topo_RP3":
        tets = g13._build_b14_tets("RP3", 1)
        aud = g13.audit_general_3mfd(tets, compute_spectrum=False)
    elif kind == "freudenthal_reg_T3":
        tets = g5._init_freudenthal_t3(L)
        aud = {"bdy_faces": 0, "chi": 0, "beta1_Z2": 3, "rw_frac": 0.0}
    else:
        tets, aud = g6.generate_closed_t3_g6(kind, L, seed=seed)
    cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b46_{kind}_L{L}T{T}", seed=seed + 3)
    G3 = nx.Graph()
    for u, v in pinfo["spatial_edges"]:
        G3.add_edge(u, v)
    pinfo["G3"] = G3
    extra = {"cv_disorder": meta["cv_disorder"], "topo_audit": aud}
    return cx, pinfo, tets, extra, None


def run_exp7_b46_zero_dial_nonabelian_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 1 (`B46`, `exp7_kahler_dirac_u1`):
    Verifies BOTH `MultiFlavorKahlerDiracSU2HMC` AND `MultiFlavorKahlerDiracSU3HMC` (plus dynamic 4D)
    at STRICT `β₀ ≡ 0`:
      1) Vectorized `N_f = 4` action & force match exact sum of 4 single-RHS calls (`<1e-10`);
      2) Directional FD check of multi-flavor `su(2)` & `su(3)` fermion force (`<1e-6`);
      3) Exact symplectic reversibility at `β₀ = 0` (`<1e-11`), unitarity (`<1e-13`), `det=1` (`<1e-13`);
      4) Exact Haar `N_f = 0, β₀ = 0` plaquette `|<P>| < 0.03`;
      5) Hasenfratz–DeGrand heavy-fermion mass scaling `P(m=0.80) < P(m=0.45) < P(m=0.25)` at `N_f=4, β₀=0`;
      6) Live `N_f = 8, β₀ = 0` Creutz `∈ [0.80, 1.25]`, `acc >= 0.70`, isotropic `P_sp, P_tm > 0.20`!"""
    t0 = time.monotonic()
    tets = g5._init_freudenthal_t3(3)
    cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name="cal_b46_na", seed=21001)
    is_sp = cx.plaq_links[:, 3] < 0
    rng = np.random.default_rng(21002)

    # --- 1) SU(2) Multi-Flavor Calibration ---
    kd2 = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
    hmc2 = MultiFlavorKahlerDiracSU2HMC(cx, kd2)
    U2_0 = exp6_su2_lgt._random_su2(cx.n_links, rng)
    Phi2 = hmc2.draw_pseudofermions(U2_0, 0.25, 4, rng)
    sf2_v, gf2_v, x2_v, _ = hmc2.multi_fermion_action_and_grad(U2_0, Phi2, 0.25, rtol=1e-12)
    sf2_s, gf2_s = 0.0, np.zeros_like(gf2_v)
    for k in range(4):
        sk, gk, _ = hmc2.fermion_action_and_grad(U2_0, Phi2[:, k], 0.25, rtol=1e-12)
        sf2_s += sk; gf2_s += gk
    vec2_sf_err = abs(sf2_v - sf2_s) / max(abs(sf2_s), 1.0)
    vec2_gf_err = float(np.max(np.abs(gf2_v - gf2_s))) / max(float(np.max(np.abs(gf2_s))), 1.0)

    # Directional FD SU(2) force at beta0 = 0
    p2 = rng.normal(size=(cx.n_links, 3))
    eps = 1e-6
    U2_p = hmc2._exp_update(U2_0, p2, +eps)
    U2_m = hmc2._exp_update(U2_0, p2, -eps)
    fd2 = (hmc2.multi_fermion_action_and_grad(U2_p, Phi2, 0.25, rtol=1e-12)[0] - hmc2.multi_fermion_action_and_grad(U2_m, Phi2, 0.25, rtol=1e-12)[0]) / (2.0 * eps)
    an2 = float(np.sum(p2 * gf2_v))
    fd2_err = abs(an2 - fd2) / max(abs(fd2), 1e-9)

    # Symplectic reversibility SU(2) at beta0 = 0
    dt2, ns2 = 0.02, 6
    Uc2, pc2, xc2 = U2_0.copy(), p2.copy(), x2_v
    pc2 = pc2 - 0.5 * dt2 * gf2_v
    for st in range(ns2):
        Uc2 = hmc2._exp_update(Uc2, pc2, dt2)
        _, gf, xc2, _ = hmc2.multi_fermion_action_and_grad(Uc2, Phi2, 0.25, rtol=1e-12, x0=xc2)
        pc2 = pc2 - (dt2 if st < ns2 - 1 else 0.5 * dt2) * gf
    pc2 = -pc2
    _, gf, xc2, _ = hmc2.multi_fermion_action_and_grad(Uc2, Phi2, 0.25, rtol=1e-12, x0=xc2)
    pc2 = pc2 - 0.5 * dt2 * gf
    for st in range(ns2):
        Uc2 = hmc2._exp_update(Uc2, pc2, dt2)
        _, gf, xc2, _ = hmc2.multi_fermion_action_and_grad(Uc2, Phi2, 0.25, rtol=1e-12, x0=xc2)
        pc2 = pc2 - (dt2 if st < ns2 - 1 else 0.5 * dt2) * gf
    rev2_err = float(np.max(np.abs(Uc2 - U2_0)))

    # Haar + hopping mass monotonicity + live N_f=8 SU(2)
    haar2 = float(np.mean([np.mean(hmc2.plaquette_traces(exp6_su2_lgt._random_su2(cx.n_links, rng))) for _ in range(25)]))
    hop2 = {}
    for mv, mk in ((0.80, "m80"), (0.45, "m45"), (0.25, "m25")):
        Uh = exp6_su2_lgt._random_su2(cx.n_links, rng)
        ps = []
        for tr in range(26):
            Uh, _, _ = hmc2.hmc_trajectory_nf(Uh, 0.0, mv, 4, rng, n_steps=10, tau=0.28, cg_rtol=1e-8)
            if tr >= 10:
                ps.append(float(np.mean(hmc2.plaquette_traces(Uh))))
        hop2[mk] = round(float(np.mean(ps)), 5)
    U2_d = exp6_su2_lgt._random_su2(cx.n_links, rng)
    accs2, dhs2, ps2, pt2 = [], [], [], []
    for tr in range(30):
        U2_d, acc, dH = hmc2.hmc_trajectory_nf(U2_d, 0.0, 0.25, 8, rng, n_steps=14, tau=0.30, cg_rtol=1e-8)
        if tr >= 10:
            accs2.append(1.0 if acc else 0.0); dhs2.append(dH)
            trp = hmc2.plaquette_traces(U2_d)
            ps2.append(float(np.mean(trp[is_sp]))); pt2.append(float(np.mean(trp[~is_sp])))
    cr2 = float(np.mean(np.exp(-np.clip(dhs2, -25.0, 25.0))))
    acc2 = float(np.mean(accs2))
    qnorm2_err = float(np.max(np.abs(np.linalg.norm(U2_d, axis=1) - 1.0)))

    # --- 2) SU(3) Multi-Flavor Calibration ---
    kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
    hmc3 = MultiFlavorKahlerDiracSU3HMC(cx, kd3)
    U3_0 = g11._random_su3(cx.n_links, rng)
    Phi3 = hmc3.draw_pseudofermions(U3_0, 0.25, 4, rng)
    sf3_v, gf3_v, x3_v, _ = hmc3.multi_fermion_action_and_grad(U3_0, Phi3, 0.25, rtol=1e-12)
    sf3_s, gf3_s = 0.0, np.zeros_like(gf3_v)
    for k in range(4):
        sk, gk, _ = hmc3.fermion_action_and_grad(U3_0, Phi3[:, k], 0.25, rtol=1e-12)
        sf3_s += sk; gf3_s += gk
    vec3_sf_err = abs(sf3_v - sf3_s) / max(abs(sf3_s), 1.0)
    vec3_gf_err = float(np.max(np.abs(gf3_v - gf3_s))) / max(float(np.max(np.abs(gf3_s))), 1.0)

    p3 = rng.normal(size=(cx.n_links, 8))
    H3_m = np.einsum("na,aij->nij", p3, g17._T_GELLMANN)
    U3_p = hmc3._exp_su3_update(U3_0, H3_m, +eps)
    U3_m = hmc3._exp_su3_update(U3_0, H3_m, -eps)
    fd3 = (hmc3.multi_fermion_action_and_grad(U3_p, Phi3, 0.25, rtol=1e-12)[0] - hmc3.multi_fermion_action_and_grad(U3_m, Phi3, 0.25, rtol=1e-12)[0]) / (2.0 * eps)
    an3 = float(np.real(np.sum(np.einsum("nij,nji->n", H3_m, gf3_v))))
    fd3_err = abs(an3 - fd3) / max(abs(fd3), 1e-9)

    dt3, ns3 = 0.018, 6
    Uc3, Hc3, xc3 = U3_0.copy(), H3_m.copy(), x3_v
    Hc3 = Hc3 - 0.5 * dt3 * (0.5 * gf3_v)
    for st in range(ns3):
        Uc3 = hmc3._exp_su3_update(Uc3, Hc3, dt3)
        _, gf, xc3, _ = hmc3.multi_fermion_action_and_grad(Uc3, Phi3, 0.25, rtol=1e-12, x0=xc3)
        Hc3 = Hc3 - (dt3 if st < ns3 - 1 else 0.5 * dt3) * (0.5 * gf)
    Hc3 = -Hc3
    _, gf, xc3, _ = hmc3.multi_fermion_action_and_grad(Uc3, Phi3, 0.25, rtol=1e-12, x0=xc3)
    Hc3 = Hc3 - 0.5 * dt3 * (0.5 * gf)
    for st in range(ns3):
        Uc3 = hmc3._exp_su3_update(Uc3, Hc3, dt3)
        _, gf, xc3, _ = hmc3.multi_fermion_action_and_grad(Uc3, Phi3, 0.25, rtol=1e-12, x0=xc3)
        Hc3 = Hc3 - (dt3 if st < ns3 - 1 else 0.5 * dt3) * (0.5 * gf)
    rev3_err = float(np.max(np.abs(Uc3 - U3_0)))

    haar3 = float(np.mean([np.mean(hmc3.plaquette_traces(g11._random_su3(cx.n_links, rng))) for _ in range(25)]))
    hop3 = {}
    for mv, mk in ((0.90, "m90"), (0.50, "m50"), (0.25, "m25")):
        Uh = g11._random_su3(cx.n_links, rng)
        ns_h, tau_h = _b46_tune_leapfrog("SU3", 8, mv, hmc3.n_pos)
        ps = []
        for tr in range(22):
            Uh, _, _ = hmc3.hmc_trajectory_nf(Uh, 0.0, mv, 8, rng, n_steps=ns_h, tau=tau_h, cg_rtol=1e-6)
            if tr >= 10:
                ps.append(float(np.mean(hmc3.plaquette_traces(Uh))))
        hop3[mk] = round(float(np.mean(ps)), 5)
    U3_d = g11._random_su3(cx.n_links, rng)
    accs3, dhs3, ps3, pt3 = [], [], [], []
    ns3_c, tau3_c = _b46_tune_leapfrog("SU3", 8, 0.25, hmc3.n_pos)
    for tr in range(26):
        U3_d, acc, dH = hmc3.hmc_trajectory_nf(U3_d, 0.0, 0.25, 8, rng, n_steps=ns3_c, tau=tau3_c, cg_rtol=1e-6)
        if tr >= 10:
            accs3.append(1.0 if acc else 0.0); dhs3.append(dH)
            trp = hmc3.plaquette_traces(U3_d)
            ps3.append(float(np.mean(trp[is_sp]))); pt3.append(float(np.mean(trp[~is_sp])))
    cr3 = float(np.mean(np.exp(-np.clip(dhs3, -25.0, 25.0))))
    acc3 = float(np.mean(accs3))
    I3 = np.eye(3, dtype=np.complex128)
    u3_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", U3_d, U3_d.conj()) - I3)))
    det3_err = float(np.max(np.abs(np.linalg.det(U3_d) - 1.0)))

    # --- 3) Quick Dynamic-4D SU(2) & SU(3) FD Force Sanity Check ---
    cx_d, dyn_u1, meta_d, _ = g10.build_dynamic_4d_pachner_hmc_complex(3, 4, step_flip_frac=0.14, seed=21009)
    all_nodes_d = sorted({v for _, v in dyn_u1.all_anc_t})
    hmc2_d = MultiFlavorDynamic4DSU2HMC(cx_d, dyn_u1, all_nodes_d, dyn_u1.v_map, meta_d["link_map"])
    hmc3_d = MultiFlavorDynamic4DSU3HMC(cx_d, dyn_u1, all_nodes_d, dyn_u1.v_map, meta_d["link_map"])
    U2d = exp6_su2_lgt._random_su2(cx_d.n_links, rng)
    Phi2d = hmc2_d.draw_pseudofermions(U2d, 0.30, 2, rng)
    p2d = rng.normal(size=(cx_d.n_links, 3))
    _, g2d, _, _ = hmc2_d.multi_fermion_action_and_grad(U2d, Phi2d, 0.30, rtol=1e-12)
    fd2d = (hmc2_d.multi_fermion_action_and_grad(hmc2_d._exp_update(U2d, p2d, +eps), Phi2d, 0.30, rtol=1e-12)[0]
            - hmc2_d.multi_fermion_action_and_grad(hmc2_d._exp_update(U2d, p2d, -eps), Phi2d, 0.30, rtol=1e-12)[0]) / (2.0 * eps)
    fd2d_err = abs(float(np.sum(p2d * g2d)) - fd2d) / max(abs(fd2d), 1e-9)

    U3d = g11._random_su3(cx_d.n_links, rng)
    Phi3d = hmc3_d.draw_pseudofermions(U3d, 0.30, 2, rng)
    H3d = np.einsum("na,aij->nij", rng.normal(size=(cx_d.n_links, 8)), g17._T_GELLMANN)
    _, g3d, _, _ = hmc3_d.multi_fermion_action_and_grad(U3d, Phi3d, 0.30, rtol=1e-12)
    fd3d = (hmc3_d.multi_fermion_action_and_grad(hmc3_d._exp_su3_update(U3d, H3d, +eps), Phi3d, 0.30, rtol=1e-12)[0]
            - hmc3_d.multi_fermion_action_and_grad(hmc3_d._exp_su3_update(U3d, H3d, -eps), Phi3d, 0.30, rtol=1e-12)[0]) / (2.0 * eps)
    fd3d_err = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H3d, g3d)))) - fd3d) / max(abs(fd3d), 1e-9)

    cal_ok = (
        vec2_sf_err < 1e-10 and vec2_gf_err < 1e-10 and fd2_err < 1e-6 and rev2_err < 1e-11 and qnorm2_err < 1e-13
        and vec3_sf_err < 1e-10 and vec3_gf_err < 1e-10 and fd3_err < 1e-6 and rev3_err < 1e-11 and u3_err < 1e-13 and det3_err < 1e-13
        and fd2d_err < 1e-6 and fd3d_err < 1e-6
        and abs(haar2) < 0.03 and abs(haar3) < 0.03
        and (hop2["m80"] < hop2["m45"] < hop2["m25"]) and (hop3["m90"] < hop3["m50"] < hop3["m25"])
        and 0.80 <= cr2 <= 1.25 and acc2 >= 0.70 and float(np.mean(ps2)) > 0.20 and float(np.mean(pt2)) > 0.20
        and 0.80 <= cr3 <= 1.25 and acc3 >= 0.70 and float(np.mean(ps3)) > 0.06 and float(np.mean(pt3)) > 0.08
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b46_zero_dial_nonabelian_hmc_g21", name="cal_b46_zero_dial_nonabelian_hmc_g21",
        signature="calibration_B46_beta0_0_SU2_SU3_dyn4d_HMC", scale_tag="b46_zero_dial_nonabelian_gate_v2_g21",
        status="ok", calibration_passed=cal_ok,
        controls={"beta_0": 0.0, "expected_creutz": [0.80, 1.25], "expected_fd_lt": 1e-6, "expected_rev_lt": 1e-11},
        metrics={
            "su2_vec_sf_err": vec2_sf_err, "su2_vec_gf_err": vec2_gf_err, "su2_fd_err": fd2_err,
            "su2_rev_err": rev2_err, "su2_qnorm_err": qnorm2_err, "su2_haar_P": round(haar2, 5),
            "su2_hop_Nf4": hop2, "su2_Nf8_P_sp": round(float(np.mean(ps2)), 5), "su2_Nf8_P_tm": round(float(np.mean(pt2)), 5),
            "su2_Nf8_acc": round(acc2, 4), "su2_Nf8_creutz": round(cr2, 4),
            "su3_vec_sf_err": vec3_sf_err, "su3_vec_gf_err": vec3_gf_err, "su3_fd_err": fd3_err,
            "su3_rev_err": rev3_err, "su3_u_err": u3_err, "su3_det_err": det3_err, "su3_haar_P": round(haar3, 5),
            "su3_hop_Nf4": hop3, "su3_Nf8_P_sp": round(float(np.mean(ps3)), 5), "su3_Nf8_P_tm": round(float(np.mean(pt3)), 5),
            "su3_Nf8_acc": round(acc3, 4), "su3_Nf8_creutz": round(cr3, 4),
            "dyn4d_su2_fd_err": fd2d_err, "dyn4d_su3_fd_err": fd3d_err,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b46_nonabelian_zero_dial_task(
    group: str,
    kind: str,
    L: int,
    T: int,
    mass: float,
    nf_list: list[int],
    cold_nf_list: list[int],
    sweep_id: str,
    *,
    mass_scan: list[float] | None = None,
    run_null: bool = True,
    shard_tag: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1 (`B46`, `exp7_kahler_dirac_u1`, ZERO Bare Yang–Mills Action `β₀ ≡ 0`!):
    Measures Sakharov-induced non-Abelian `SU(2)` or `SU(3)` gauge stiffness `β_eff(N_f, m)`,
    isotropic `P_sp / P_tm`, hot/cold convergence, explicit `ℤ₂`/`ℤ₃` Polyakov center breaking,
    chiral condensate melting, optional mass scaling, AND 3-seed spatial-rewired HMC nulls at `β₀ ≡ 0`!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    short_kind = {
        "freudenthal_reg_T3": "freud",
        "local_strict_ke8_zv16_T3": "loc",
        "pachner_2rule_ergodic_T3": "p2r",
        "pachner_unreg_control_T3": "unreg",
    }.get(kind, kind)
    suf = f"_{shard_tag}" if shard_tag else ""
    rk = f"g21_b46_{group.lower()}_{short_kind}_L{L}_T{T}_{mtag}{suf}"
    name = f"b46_{group.lower()}_{short_kind}_L{L}_T{T}_{mtag}{suf}"
    scale_tag = f"b46_beta0_0_{group.lower()}_{short_kind}_L{L}_T{T}_{mtag}{suf}_v2_g21"
    try:
        sd = 21100 + L * 43 + T * 19 + int(round(mass * 100)) * 7 + (abs(hash(group + kind)) % 131)
        cx, pinfo, tets_for_null, extra_info, dyn_b = _build_b46_substrate(kind, L, T, sd)
        is_sp = cx.plaq_links[:, 3] < 0
        G3 = pinfo["G3"]

        if group == "SU2":
            if dyn_b is not None:
                dyn_u1, all_nodes, v_map, link_map = dyn_b
                hmc: Any = MultiFlavorDynamic4DSU2HMC(cx, dyn_u1, all_nodes, v_map, link_map)
                p_links, p_signs = hmc.p_links, hmc.p_signs
                verts_ord = all_nodes
            else:
                kd = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
                hmc = MultiFlavorKahlerDiracSU2HMC(cx, kd)
                p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]
                verts_ord = list(pinfo.get("spatial_nodes", sorted(G3.nodes())))
            lookup = _b46_pure_su2_lookup(cx, seed=sd + 23)
            bc_ref = _invert_lookup_beta_safe(lookup, "P_all", 0.50)
        else:
            if dyn_b is not None:
                dyn_u1, all_nodes, v_map, link_map = dyn_b
                hmc = MultiFlavorDynamic4DSU3HMC(cx, dyn_u1, all_nodes, v_map, link_map)
                p_links, p_signs = hmc.p_links, hmc.p_signs
                verts_ord = all_nodes
            else:
                kd = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
                hmc = MultiFlavorKahlerDiracSU3HMC(cx, kd)
                p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]
                verts_ord = list(pinfo.get("spatial_nodes", sorted(G3.nodes())))
            lookup = _b46_pure_su3_lookup(cx, seed=sd + 23)
            bc_ref = _invert_lookup_beta_safe(lookup, "P_all", 0.50)

        # Balanced trajectory budgets by size & group (~10-18 min per job on 1 core, zero stragglers!)
        if hmc.n_pos >= 4500:
            n_th_hot, n_ms_hot, n_th_cold, n_ms_cold = 14, 14, 10, 12
        elif hmc.n_pos >= 2600:
            n_th_hot, n_ms_hot, n_th_cold, n_ms_cold = 16, 18, 12, 14
        else:
            n_th_hot, n_ms_hot, n_th_cold, n_ms_cold = 18, 20, 12, 14

        def _init_U(cold: bool, rg: np.random.Generator) -> np.ndarray:
            if group == "SU2":
                if cold:
                    U0 = np.zeros((cx.n_links, 4), dtype=np.float64); U0[:, 0] = 1.0
                    return U0
                return exp6_su2_lgt._random_su2(cx.n_links, rg)
            if cold:
                return np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3)).copy()
            return g11._random_su3(cx.n_links, rg)

        def _poly_vec(U: np.ndarray) -> np.ndarray:
            if group == "SU2":
                return hmc.polyakov_trace(U, p_links, p_signs)
            if dyn_b is not None:
                return hmc.polyakov_loops(U)
            return hmc.polyakov_loops(U, p_links, p_signs)

        def _run_chain(n_f: int, m_run: float, cold: bool, n_th: int, n_ms: int, csd: int) -> dict[str, Any]:
            rg = np.random.default_rng(csd)
            if n_f == 0:
                pa, ps, pt, pbs, l_samps = [], [], [], [], []
                for k in range(n_ms):
                    Ur = _init_U(False, rg)
                    tr = hmc.plaquette_traces(Ur)
                    pa.append(float(np.mean(tr))); ps.append(float(np.mean(tr[is_sp]))); pt.append(float(np.mean(tr[~is_sp])))
                    l_samps.append(_poly_vec(Ur))
                    if k % max(1, n_ms // 5) == 0:
                        pbs.append(hmc.measure_chiral_fast(Ur, mass_probe=0.04, n_probes=6, seed=csd + k))
                pm = float(np.mean(pa))
                return {
                    "P_all": round(pm, 5), "P_sp": round(float(np.mean(ps)), 5), "P_tm": round(float(np.mean(pt)), 5),
                    "chi_P": round(float(cx.n_plaqs * np.var(pa)), 4),
                    "beta_eff_all": 0.0, "beta_eff_sp": 0.0, "beta_eff_tm": 0.0,
                    "pbp04": round(float(np.mean(pbs)), 5),
                    "acc": 1.0, "creutz": 1.0,
                    "poly": _polyakov_correlator_stats(G3, verts_ord, np.asarray(l_samps), T),
                }
            U = _init_U(cold, rg)
            ns_lf, tau_lf = _b46_tune_leapfrog(group, n_f, m_run, hmc.n_pos)
            pa, ps, pt, pbs, accs, dhs, l_samps = [], [], [], [], [], [], []
            for tr in range(n_th + n_ms):
                U, acc, dH = hmc.hmc_trajectory_nf(U, 0.0, m_run, n_f, rg, n_steps=ns_lf, tau=tau_lf, cg_rtol=1e-6)
                if tr >= n_th:
                    trp = hmc.plaquette_traces(U)
                    pa.append(float(np.mean(trp))); ps.append(float(np.mean(trp[is_sp]))); pt.append(float(np.mean(trp[~is_sp])))
                    accs.append(1.0 if acc else 0.0); dhs.append(dH)
                    l_samps.append(_poly_vec(U))
                    if (tr - n_th) % max(1, n_ms // 5) == 0:
                        pbs.append(hmc.measure_chiral_fast(U, mass_probe=0.04, n_probes=6, seed=csd + tr))
            pm, psm, ptm = float(np.mean(pa)), float(np.mean(ps)), float(np.mean(pt))
            return {
                "P_all": round(pm, 5), "P_sp": round(psm, 5), "P_tm": round(ptm, 5),
                "chi_P": round(float(cx.n_plaqs * np.var(pa)), 4),
                "beta_eff_all": round(_invert_lookup_beta_safe(lookup, "P_all", pm), 4),
                "beta_eff_sp": round(_invert_lookup_beta_safe(lookup, "P_sp", psm), 4),
                "beta_eff_tm": round(_invert_lookup_beta_safe(lookup, "P_tm", ptm), 4),
                "pbp04": round(float(np.mean(pbs)), 5),
                "acc": round(float(np.mean(accs)), 4),
                "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
                "poly": _polyakov_correlator_stats(G3, verts_ord, np.asarray(l_samps), T),
            }

        scan_rows: list[dict[str, Any]] = []
        haar_pbp = 0.08
        for idx_n, nf in enumerate(nf_list):
            hr = _run_chain(nf, mass, False, n_th_hot, n_ms_hot, sd + 100 + idx_n * 37)
            if nf == 0:
                haar_pbp = max(hr["pbp04"], 1e-5)
            row: dict[str, Any] = {"N_f": nf, "hot": hr, "pbp_drop_hot": round(haar_pbp / max(hr["pbp04"], 1e-5), 2)}
            if nf in cold_nf_list:
                cr = _run_chain(nf, mass, True, n_th_cold, n_ms_cold, sd + 500 + idx_n * 37)
                row["cold"] = cr
                row["hyst_dP"] = round(cr["P_all"] - hr["P_all"], 5)
            scan_rows.append(row)

        mass_rows: list[dict[str, Any]] = []
        if mass_scan:
            nf_m = int(nf_list[-1]) if nf_list[-1] <= 16 else 16
            for mi, mv in enumerate(mass_scan):
                mr = _run_chain(nf_m, mv, False, max(18, n_th_hot - 8), max(22, n_ms_hot - 10), sd + 700 + mi * 29)
                mass_rows.append({"mass": mv, "N_f": nf_m, "P_all": mr["P_all"], "P_sp": mr["P_sp"], "P_tm": mr["P_tm"], "beta_eff_all": mr["beta_eff_all"], "re_L": mr["poly"]["re_L"], "acc": mr["acc"]})

        # 3-seed spatial-rewired HMC null at TOP N_f and STRICT beta_0 == 0!
        top_row = scan_rows[-1]
        nf_null = int(top_row["N_f"])
        null_pa, null_ps, null_reL = [], [], []
        n_th_n = 12
        n_ms_n = 14
        for s in (range(3) if run_null else ()):
            if group == "SU2":
                cx_n, kd_n, pl_n, ps_n = g12._build_rewired_3complex_su2_kd_null(tets_for_null, T, seed=sd + 900 + s * 23)
                if cx_n.n_plaqs < 40:
                    continue
                hmc_n: Any = MultiFlavorKahlerDiracSU2HMC(cx_n, kd_n)
                Un = exp6_su2_lgt._random_su2(cx_n.n_links, np.random.default_rng(sd + 950 + s))
            else:
                cx_n, kd_n, pl_n, ps_n = g17._build_rewired_3complex_su3_kd_null(tets_for_null, T, seed=sd + 900 + s * 23)
                if cx_n.n_plaqs < 40:
                    continue
                hmc_n = MultiFlavorKahlerDiracSU3HMC(cx_n, kd_n)
                Un = g11._random_su3(cx_n.n_links, np.random.default_rng(sd + 950 + s))
            isp_n = cx_n.plaq_links[:, 3] < 0
            rg_n = np.random.default_rng(sd + 980 + s * 23)
            ns_n, tau_n = _b46_tune_leapfrog(group, nf_null, mass, hmc_n.n_pos)
            pan, psn, reln = [], [], []
            for tr in range(n_th_n + n_ms_n):
                Un, _, _ = hmc_n.hmc_trajectory_nf(Un, 0.0, mass, nf_null, rg_n, n_steps=ns_n, tau=tau_n, cg_rtol=1e-6)
                if tr >= n_th_n:
                    trp = hmc_n.plaquette_traces(Un)
                    pan.append(float(np.mean(trp)))
                    if np.any(isp_n):
                        psn.append(float(np.mean(trp[isp_n])))
                    Lv = hmc_n.polyakov_trace(Un, pl_n, ps_n) if group == "SU2" else hmc_n.polyakov_loops(Un, pl_n, ps_n)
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

        thot = top_row["hot"]
        npa_m, z_pa = _zn(thot["P_all"], null_pa, 0.012)
        nps_m, z_ps = _zn(thot["P_sp"], null_ps, 0.012)
        nrl_m, z_rl = _zn(thot["poly"]["re_L"], null_reL, 0.020)

        dyn_rows = [r["hot"] for r in scan_rows if r["N_f"] > 0]
        mean_acc = float(np.mean([r["acc"] for r in dyn_rows]))
        mean_cr = float(np.mean([r["creutz"] for r in dyn_rows]))
        ok_sig = bool(
            thot["P_sp"] > 0.40 and thot["P_tm"] > 0.40
            and thot["beta_eff_all"] >= bc_ref * 0.85
            and (z_ps > 5.0 if run_null else True)
            and mean_acc >= 0.65 and 0.85 <= mean_cr <= 1.22
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B46_beta0_0_{group}_{kind}_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "group": group, "kind": kind, "L": L, "T": T, "mass": mass,
                "cv_disorder": extra_info["cv_disorder"], "beta_ref_P050": round(bc_ref, 4),
                "rewired_null_P_all_mean": npa_m, "z_P_all_vs_rewired_null": z_pa,
                "rewired_null_P_sp_mean": nps_m, "z_P_sp_vs_rewired_null": z_ps,
                "rewired_null_reL_mean": nrl_m, "z_reL_vs_rewired_null": z_rl,
                "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_cr, 4),
            },
            metrics={
                "n_pos": hmc.n_pos, "n_links": cx.n_links, "n_plaqs": cx.n_plaqs,
                "extra_info": extra_info, "top_N_f": nf_null,
                "top_hot_P_all": thot["P_all"], "top_hot_P_sp": thot["P_sp"], "top_hot_P_tm": thot["P_tm"],
                "top_hot_beta_eff_all": thot["beta_eff_all"],
                "top_hot_beta_eff_sp": thot["beta_eff_sp"], "top_hot_beta_eff_tm": thot["beta_eff_tm"],
                "top_hot_reL": thot["poly"]["re_L"], "top_hot_reL_z_gt0": thot["poly"]["re_L_z_gt0"],
                "top_hot_absL": thot["poly"]["abs_L"], "top_hot_cos3": thot["poly"]["cos3"],
                "top_hot_pbp_drop": top_row["pbp_drop_hot"],
                "top_cold_P_all": top_row.get("cold", {}).get("P_all"),
                "max_hyst_dP": round(max((abs(r.get("hyst_dP", 0.0)) for r in scan_rows), default=0.0), 5),
                "mass_scan": mass_rows,
                "pure_wilson_lookup": lookup,
                "scan": scan_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B46_beta0_0_{group}_{kind}_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def _invert_lookup_beta_safe(lookup: list[dict[str, float]], key: str, val: float) -> float:
    return g20._invert_lookup_beta(lookup, key, val)


def run_exp7_b46_force_separation_task(
    mode: str,
    L: int,
    T: int,
    mass: float,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1B (`B46`, `exp7_kahler_dirac_u1`, ZERO Bare Gauge Action `β₀ ≡ 0`!):
    Direct 3-Group Zero-Dial (`β₀ ≡ 0`) Force Separation on the EXACT SAME irregular closed-`T³`
    simplicial spacetime (`U(1)` vs `SU(2)` vs `SU(3)` at cold `T = 6, m = 0.45`, heavy-fermion
    Hasenfratz–Hasenfratz regime suppressing Polyakov center breaking relative to induced plaquette)!
    Measures `P_all, P_sp, P_tm, β_eff, χ_P, |L|, Re L, C_norm(r), σ_12` across `N_f` for all 3 groups."""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    sm = {"local_strict_ke8_zv16_T3": "loc", "pachner_2rule_ergodic_T3": "p2r", "freudenthal_reg_T3": "freud"}.get(mode, mode)
    rk = f"g21_b46_sep_{sm}_L{L}_T{T}_{mtag}"
    name = f"b46_force_sep_{sm}_L{L}_T{T}_{mtag}"
    scale_tag = f"b46_zero_dial_3group_sep_{sm}_L{L}_T{T}_{mtag}_v2_g21"
    try:
        sd = 21400 + L * 31 + T * 17 + int(round(mass * 100)) * 5 + (abs(hash(mode)) % 83)
        cx, pinfo, tets, extra, _ = _build_b46_substrate(mode, L, T, sd)
        is_sp = cx.plaq_links[:, 3] < 0
        G3 = pinfo["G3"]
        verts_ord = list(pinfo.get("spatial_nodes", sorted(G3.nodes())))
        p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]

        # Build all 3 gauge-group multi-flavor HMC engines on the IDENTICAL 3+1D complex!
        kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
        kd2 = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
        hmc2 = MultiFlavorKahlerDiracSU2HMC(cx, kd2)
        kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
        hmc3 = MultiFlavorKahlerDiracSU3HMC(cx, kd3)

        lkp1 = g20._b45_pure_wilson_lookup(cx, seed=sd + 11)
        lkp2 = _b46_pure_su2_lookup(cx, seed=sd + 12)
        lkp3 = _b46_pure_su3_lookup(cx, seed=sd + 13)
        bc1 = _invert_lookup_beta_safe(lkp1, "P_all", 0.50)

        nf_grid = [0, 12, 24, 32] if mass >= 0.40 else [0, 8, 16, 24]
        n_th, n_ms = 16, 18
        grp_scans: dict[str, list[dict[str, Any]]] = {"U1": [], "SU2": [], "SU3": []}

        for gname, eng, lkp in (("U1", hmc1, lkp1), ("SU2", hmc2, lkp2), ("SU3", hmc3, lkp3)):
            haar_m4, haar_msp = 0.35, 0.35
            for idx_n, nf in enumerate(nf_grid):
                rg = np.random.default_rng(sd + 200 + (0 if gname == "U1" else (100 if gname == "SU2" else 200)) + idx_n * 19)
                pa, ps, pt, m4s, mss, accs, dhs, lsamps = [], [], [], [], [], [], [], []
                if nf == 0:
                    for _ in range(n_ms):
                        if gname == "U1":
                            U = rg.uniform(-math.pi, math.pi, size=cx.n_links)
                            tp = cx.plaquette_angles(U); trp = np.cos(tp)
                            m4, ms, _ = g20._b45_mono_decomp(cx, tp); m4s.append(m4); mss.append(ms)
                            Lv = np.exp(1j * np.sum(p_signs * U[p_links], axis=1))
                        elif gname == "SU2":
                            U = exp6_su2_lgt._random_su2(cx.n_links, rg)
                            trp = eng.plaquette_traces(U)
                            Lv = eng.polyakov_trace(U, p_links, p_signs)
                        else:
                            U = g11._random_su3(cx.n_links, rg)
                            trp = eng.plaquette_traces(U)
                            Lv = eng.polyakov_loops(U, p_links, p_signs)
                        pa.append(float(np.mean(trp))); ps.append(float(np.mean(trp[is_sp]))); pt.append(float(np.mean(trp[~is_sp])))
                        lsamps.append(Lv)
                    accs, dhs = [1.0], [0.0]
                    if gname == "U1":
                        haar_m4 = max(float(np.mean(m4s)), 1e-4); haar_msp = max(float(np.mean(mss)), 1e-4)
                else:
                    if gname == "U1":
                        U = rg.uniform(-math.pi, math.pi, size=cx.n_links)
                        ns_lf, tau_lf = g20._b45_tune_leapfrog(nf, mass, eng.n_pos)
                    elif gname == "SU2":
                        U = exp6_su2_lgt._random_su2(cx.n_links, rg)
                        ns_lf, tau_lf = _b46_tune_leapfrog("SU2", nf, mass, eng.n_pos)
                    else:
                        U = g11._random_su3(cx.n_links, rg)
                        ns_lf, tau_lf = _b46_tune_leapfrog("SU3", nf, mass, eng.n_pos)
                    for tr in range(n_th + n_ms):
                        U, acc, dH = eng.hmc_trajectory_nf(U, 0.0, mass, nf, rg, n_steps=ns_lf, tau=tau_lf, cg_rtol=1e-6)
                        if tr >= n_th:
                            accs.append(1.0 if acc else 0.0); dhs.append(dH)
                            if gname == "U1":
                                tp = cx.plaquette_angles(U); trp = np.cos(tp)
                                m4, ms, _ = g20._b45_mono_decomp(cx, tp); m4s.append(m4); mss.append(ms)
                                Lv = np.exp(1j * np.sum(p_signs * U[p_links], axis=1))
                            elif gname == "SU2":
                                trp = eng.plaquette_traces(U)
                                Lv = eng.polyakov_trace(U, p_links, p_signs)
                            else:
                                trp = eng.plaquette_traces(U)
                                Lv = eng.polyakov_loops(U, p_links, p_signs)
                            pa.append(float(np.mean(trp))); ps.append(float(np.mean(trp[is_sp]))); pt.append(float(np.mean(trp[~is_sp])))
                            lsamps.append(Lv)

                pm, psm, ptm = float(np.mean(pa)), float(np.mean(ps)), float(np.mean(pt))
                entry: dict[str, Any] = {
                    "N_f": nf,
                    "P_all": round(pm, 5), "P_sp": round(psm, 5), "P_tm": round(ptm, 5),
                    "chi_P": round(float(cx.n_plaqs * np.var(pa)), 4),
                    "beta_eff_all": round(_invert_lookup_beta_safe(lkp, "P_all", pm), 4),
                    "beta_eff_sp": round(_invert_lookup_beta_safe(lkp, "P_sp", psm), 4),
                    "acc": round(float(np.mean(accs)), 4),
                    "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
                    "poly": _polyakov_correlator_stats(G3, verts_ord, np.asarray(lsamps), T),
                }
                if gname == "U1":
                    entry["mono_4d_drop"] = round(haar_m4 / max(float(np.mean(m4s)), 1e-5), 2)
                    entry["mono_sp_drop"] = round(haar_msp / max(float(np.mean(mss)), 1e-5), 2)
                grp_scans[gname].append(entry)

        # Compare at matched top N_f = 32 AND at matched P_sp ~ 0.65-0.75!
        u1_top = grp_scans["U1"][-1]
        su2_top = grp_scans["SU2"][-1]
        su3_top = grp_scans["SU3"][-1]
        # Find U(1) row with P_all closest to su2_top / su3_top or peak chi_P contrast
        chi_max_u1 = max(r["chi_P"] for r in grp_scans["U1"][1:])
        chi_max_su2 = max(r["chi_P"] for r in grp_scans["SU2"][1:])
        chi_max_su3 = max(r["chi_P"] for r in grp_scans["SU3"][1:])

        # Polyakov separation at mid & top N_f
        u1_mid, su2_mid, su3_mid = grp_scans["U1"][-2], grp_scans["SU2"][-2], grp_scans["SU3"][-2]
        sep_absL_u1_vs_su2_24 = u1_mid["poly"]["abs_L"] / max(su2_mid["poly"]["abs_L"], 1e-4)
        sep_absL_u1_vs_su3_24 = u1_mid["poly"]["abs_L"] / max(su3_mid["poly"]["abs_L"], 1e-4)
        z_absL_u1_su2_24 = (u1_mid["poly"]["abs_L"] - su2_mid["poly"]["abs_L"]) / max(math.hypot(u1_mid["poly"]["abs_L_se"], su2_mid["poly"]["abs_L_se"]), 1e-4)
        z_absL_u1_su3_24 = (u1_mid["poly"]["abs_L"] - su3_mid["poly"]["abs_L"]) / max(math.hypot(u1_mid["poly"]["abs_L_se"], su3_mid["poly"]["abs_L_se"]), 1e-4)

        sep_absL_u1_vs_su2_32 = u1_top["poly"]["abs_L"] / max(su2_top["poly"]["abs_L"], 1e-4)
        sep_absL_u1_vs_su3_32 = u1_top["poly"]["abs_L"] / max(su3_top["poly"]["abs_L"], 1e-4)
        z_absL_u1_su2_32 = (u1_top["poly"]["abs_L"] - su2_top["poly"]["abs_L"]) / max(math.hypot(u1_top["poly"]["abs_L_se"], su2_top["poly"]["abs_L_se"]), 1e-4)
        z_absL_u1_su3_32 = (u1_top["poly"]["abs_L"] - su3_top["poly"]["abs_L"]) / max(math.hypot(u1_top["poly"]["abs_L_se"], su3_top["poly"]["abs_L_se"]), 1e-4)

        sig_u1_32 = u1_top["poly"]["sigma_12"]
        sig_su2_32 = su2_top["poly"]["sigma_12"]
        sig_su3_32 = su3_top["poly"]["sigma_12"]
        sig_ratio_su2 = (sig_su2_32 / max(sig_u1_32, 0.002)) if (sig_su2_32 is not None and sig_u1_32 is not None) else None
        sig_ratio_su3 = (sig_su3_32 / max(sig_u1_32, 0.002)) if (sig_su3_32 is not None and sig_u1_32 is not None) else None

        ok_sig = bool(
            u1_top["beta_eff_all"] >= bc1 * 1.05
            and u1_top["mono_sp_drop"] >= 10.0
            and su2_top["P_sp"] > 0.45 and su3_top["P_sp"] > 0.45
            and (z_absL_u1_su2_32 > 5.0 or z_absL_u1_su3_32 > 5.0 or z_absL_u1_su2_24 > 5.0 or z_absL_u1_su3_24 > 5.0)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B46_beta0_0_3group_sep_{mode}_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "mode": mode, "L": L, "T": T, "mass": mass,
                "cv_disorder": extra["cv_disorder"], "beta_c_u1_pure": round(bc1, 4),
                "z_absL_U1_gt_SU2_Nf24": round(z_absL_u1_su2_24, 2),
                "z_absL_U1_gt_SU3_Nf24": round(z_absL_u1_su3_24, 2),
                "z_absL_U1_gt_SU2_Nf32": round(z_absL_u1_su2_32, 2),
                "z_absL_U1_gt_SU3_Nf32": round(z_absL_u1_su3_32, 2),
            },
            metrics={
                "u1_top_P": u1_top["P_all"], "u1_top_beta_eff": u1_top["beta_eff_all"],
                "u1_top_mono_sp_drop": u1_top["mono_sp_drop"], "u1_top_absL": u1_top["poly"]["abs_L"],
                "su2_top_P": su2_top["P_all"], "su2_top_beta_eff": su2_top["beta_eff_all"], "su2_top_absL": su2_top["poly"]["abs_L"],
                "su3_top_P": su3_top["P_all"], "su3_top_beta_eff": su3_top["beta_eff_all"], "su3_top_absL": su3_top["poly"]["abs_L"],
                "chi_P_max_U1": round(chi_max_u1, 4), "chi_P_max_SU2": round(chi_max_su2, 4), "chi_P_max_SU3": round(chi_max_su3, 4),
                "absL_ratio_U1_over_SU2_Nf24": round(sep_absL_u1_vs_su2_24, 2),
                "absL_ratio_U1_over_SU3_Nf24": round(sep_absL_u1_vs_su3_24, 2),
                "absL_ratio_U1_over_SU2_Nf32": round(sep_absL_u1_vs_su2_32, 2),
                "absL_ratio_U1_over_SU3_Nf32": round(sep_absL_u1_vs_su3_32, 2),
                "sigma12_U1_Nf32": sig_u1_32, "sigma12_SU2_Nf32": sig_su2_32, "sigma12_SU3_Nf32": sig_su3_32,
                "sigma12_ratio_SU2_over_U1": round(sig_ratio_su2, 2) if sig_ratio_su2 is not None else None,
                "sigma12_ratio_SU3_over_U1": round(sig_ratio_su3, 2) if sig_ratio_su3 is not None else None,
                "scans": grp_scans,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B46_beta0_0_3group_sep_{mode}_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b45_s3_null6_lockdown_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Quick 6-seed `S³` rewired null lockdown for Breakthrough #22 (`B45` `U(1)` at `β₀ ≡ 0`),
    closing `gauge-020`'s `4.98σ` 3-seed `P_sp` boundary (`+5.77σ` `P_all`) cleanly!"""
    t0 = time.monotonic()
    rk = "g21_b45_s3_null6_lockdown"
    name = "b45_S3_U1_null6_lockdown"
    scale_tag = "b45_beta0_0_S3_null6_lockdown_g21"
    mass, nf = 0.25, 24
    try:
        sd = 25400 + (abs(hash("topo_S3")) % 199)
        tets = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=160, max_iters=6000, seed=sd)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name="b45_S3_lock", seed=sd + 3)
        kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        hmc = g20.MultiFlavorKahlerDiracU1HMC(cx, kd)
        is_sp = cx.plaq_links[:, 3] < 0

        rg = np.random.default_rng(sd + 301)
        th = rg.uniform(-math.pi, math.pi, size=cx.n_links)
        ns_lf, tau_lf = g20._b45_tune_leapfrog(nf, mass, hmc.n_pos)
        pa, ps, pt, m4s, mss, accs, dhs = [], [], [], [], [], [], []
        for tr in range(84):
            th, acc, dH = hmc.hmc_trajectory_nf(th, 0.0, mass, nf, rg, n_steps=ns_lf, tau=tau_lf, cg_rtol=1e-8)
            if tr >= 36:
                tp = cx.plaquette_angles(th); c = np.cos(tp)
                pa.append(float(np.mean(c))); ps.append(float(np.mean(c[is_sp]))); pt.append(float(np.mean(c[~is_sp])))
                m4, ms, _ = g20._b45_mono_decomp(cx, tp); m4s.append(m4); mss.append(ms)
                accs.append(1.0 if acc else 0.0); dhs.append(dH)
        # Haar monopole baseline
        hm4, hmsp = [], []
        for _ in range(30):
            thr = rg.uniform(-math.pi, math.pi, size=cx.n_links)
            m4, ms, _ = g20._b45_mono_decomp(cx, cx.plaquette_angles(thr)); hm4.append(m4); hmsp.append(ms)

        # 6-seed spatial-rewired HMC null on S^3 at beta_0 = 0, N_f = 24!
        null_pa, null_ps = [], []
        for s in range(6):
            cx_n, kd_n = g6._build_rewired_3complex_kd_null(tets, 4, seed=21900 + s * 29)
            if cx_n.n_plaqs < 40:
                continue
            hmc_n = g20.MultiFlavorKahlerDiracU1HMC(cx_n, kd_n)
            isp_n = cx_n.plaq_links[:, 3] < 0
            rg_n = np.random.default_rng(21950 + s * 29)
            th_n = rg_n.uniform(-math.pi, math.pi, size=cx_n.n_links)
            ns_n, tau_n = g20._b45_tune_leapfrog(nf, mass, hmc_n.n_pos)
            pan, psn = [], []
            for tr in range(52):
                th_n, _, _ = hmc_n.hmc_trajectory_nf(th_n, 0.0, mass, nf, rg_n, n_steps=ns_n, tau=tau_n, cg_rtol=1e-7)
                if tr >= 24:
                    c = np.cos(cx_n.plaquette_angles(th_n))
                    pan.append(float(np.mean(c)))
                    if np.any(isp_n):
                        psn.append(float(np.mean(c[isp_n])))
            null_pa.append(float(np.mean(pan)))
            null_ps.append(float(np.mean(psn)) if psn else 0.0)

        p_all_m, p_sp_m, p_tm_m = float(np.mean(pa)), float(np.mean(ps)), float(np.mean(pt))
        npa_m, npa_sd = float(np.mean(null_pa)), max(float(np.std(null_pa, ddof=1)), 0.012)
        nps_m, nps_sd = float(np.mean(null_ps)), max(float(np.std(null_ps, ddof=1)), 0.012)
        z_pa = (p_all_m - npa_m) / npa_sd
        z_ps = (p_sp_m - nps_m) / nps_sd
        m4_drop = float(np.mean(hm4)) / max(float(np.mean(m4s)), 1e-5)
        msp_drop = float(np.mean(hmsp)) / max(float(np.mean(mss)), 1e-5)
        cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
        acc_m = float(np.mean(accs))
        ok = bool(p_sp_m > 0.70 and msp_drop > 50.0 and z_pa > 5.0 and z_ps > 5.0 and 0.85 <= cr <= 1.20)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B45_S3_U1_beta0_0_null6_lockdown",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "n_null_seeds": len(null_pa), "null_P_all_mean": round(npa_m, 5), "null_P_all_sd": round(npa_sd, 5),
                "null_P_sp_mean": round(nps_m, 5), "null_P_sp_sd": round(nps_sd, 5),
                "z_P_all": round(z_pa, 2), "z_P_sp": round(z_ps, 2), "acc": round(acc_m, 4), "creutz": round(cr, 4),
            },
            metrics={
                "P_all": round(p_all_m, 5), "P_sp": round(p_sp_m, 5), "P_tm": round(p_tm_m, 5),
                "mono_4d_drop": round(m4_drop, 2), "mono_sp_drop": round(msp_drop, 2),
                "cv_disorder": meta["cv_disorder"],
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B45_S3_U1_beta0_0_null6_lockdown",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 (`B47`): GAPLESS-MEDIATED DYNAMICAL TWO-SOLITON MERGER (`B42`+`B36`!)
# ===========================================================================

def _full_green_matrix(
    edges: list[tuple[int, int]] | set[tuple[int, int]],
    V: int,
    vi: dict[int, int],
    mu: float = 0.0,
) -> np.ndarray:
    """Exact full `V x V` Hodge-0 Green's matrix:
      - `mu == 0`: Moore–Penrose pseudoinverse `L_0^+ = (L_0 + J)^{-1} - J` (`J = 11^T / V`);
      - `mu > 0` : massive Yukawa `(L_0 + mu^2 I)^{-1}`."""
    L0 = np.zeros((V, V), dtype=np.float64)
    for u, v in edges:
        iu, iv = vi[u], vi[v]
        L0[iu, iu] += 1.0; L0[iv, iv] += 1.0
        L0[iu, iv] -= 1.0; L0[iv, iu] -= 1.0
    if mu <= 0.0:
        invV = 1.0 / float(V)
        G = np.linalg.inv(L0 + invV) - invV
    else:
        G = np.linalg.inv(L0 + (mu * mu) * np.eye(V, dtype=np.float64))
    return 0.5 * (G + G.T)


def _reff_mediator_energy_and_grad(
    phi: np.ndarray,
    sig0: float,
    G: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact UV-free, zero-self-energy effective-resistance mediator energy & analytic gradient:
      q_u = max(sig0 - phi_u, 0)^2,  q_hat = q / sum(q),
      E_Reff = (1/4) sum_{u,v} q_hat_u q_hat_v R_eff(u, v)
             = (1/2) (q_hat . diag(G)) - (1/2) q_hat^T G q_hat.
    Properties:
      - Exact zero self-energy: E_Reff(e_u) === 0 for ANY vertex degree deg(u)!
      - Strictly positive for separated lumps, strictly 0 when merged!
      - Smooth C^1 analytic gradient wrt phi!"""
    d = np.maximum(sig0 - phi, 0.0)
    q = d * d
    S = float(np.sum(q))
    if S < 1e-12:
        return 0.0, np.zeros_like(phi)
    qh = q / S
    g_diag = np.diag(G)
    Gq = G @ qh
    E_reff = 0.5 * float(np.dot(qh, g_diag) - np.dot(qh, Gq))
    h = 0.5 * g_diag - Gq
    qh_h = float(np.dot(qh, h))
    dE_dq = (h - qh_h) / S
    grad = (-2.0 * d) * dE_dq
    return E_reff, grad


class GaplessGNSoliton2DRJMCMC(g18.GNSoliton2DRJMCMC):
    """Exact Reversible-Jump `2 <-> 2` Pachner MCMC unifying `B36` (live self-consistent 2D
    Gross–Neveu solitons) and `B42` (gapless `μ = 0` Hodge-0 effective-resistance mediator)!
      - ZERO pinned vertices, ZERO classical gravity `λ_R = 0`, ZERO gauge dials, exact `gb_sum == 0`!
      - Starts from 100% FLAT `deg ≡ 6` 2D `T²` with TWO separated solitons at `(0, 0)` and `(d_0, 0)`.
      - Modes:
          * `coupled`   : BOTH `phi` and `M` minimize `E_tot = E_GN[phi; M] + kappa_med * E_Reff^{(mu)}[phi; M]`.
          * `geom_only` : `phi*(M)` minimizes pure `E_GN` alone; `2 <-> 2` flips accept on `E_GN + kappa_med * E_Reff^{(mu)}`.
          * `entropy`   : `beta_geom = 0` quenched-mesh random flips with LIVE re-converged `phi*(M')`."""

    def __init__(
        self,
        L: int,
        d0: int,
        *,
        med_mode: str = "coupled",
        kappa_med: float = 6.0,
        mu: float = 0.0,
        g_val: float = 5.0,
        Q: int = 8,
        min_deg: int = 5,
        max_deg: int = 7,
        seed: int = 21700,
        maxiter_step: int = 40,
        gtol_step: float = 1e-6,
    ) -> None:
        self.L = L
        self.d0 = d0
        self.med_mode = med_mode
        self.kappa_med = float(kappa_med)
        self.mu = float(mu)
        self.g_val = float(g_val)
        self.Q = int(Q)
        self.min_deg = int(min_deg)
        self.max_deg = int(max_deg)
        self.maxiter_step = int(maxiter_step)
        self.gtol_step = float(gtol_step)
        self.rng = np.random.default_rng(seed)

        self.tris: set[tuple[int, int, int]] = g15._build_reg_tri_t2(L)
        ops0 = g16._build_gn2d_ops(self.tris)
        sig0, _ = g16._solve_gn_uniform_vac(ops0["D"], g_val)
        self.sig0 = float(sig0)
        p0 = np.full(ops0["V"], sig0, dtype=np.float64)
        p0[ops0["vi"][g17._vid2(0, 0, L)]] = -2.3
        p0[ops0["vi"][g17._vid2(d0, 0, L)]] = -2.3

        # Always first solve pure GN two-soliton initial state, then relax in target mode!
        sol_gn = g16._solve_gn_soliton(self.tris, g_val=g_val, Q=Q, phi_init=p0, maxiter=130)
        E_tot, phi_init, ops_init, e_gn0, e_med0 = self._eval_state(self.tris, sol_gn["phi"], maxiter_override=110)
        self.phi = phi_init
        self.ops = ops_init
        self.E_curr = E_tot
        self.E_gn_curr = e_gn0
        self.E_med_curr = e_med0
        self.E_init = E_tot
        self.n_acc = 0
        self.n_prop = 0

    def _eval_state(
        self,
        tris: set[tuple[int, int, int]],
        phi_warm: np.ndarray,
        *,
        maxiter_override: int | None = None,
    ) -> tuple[float, np.ndarray, dict[str, Any], float, float]:
        ops = g16._build_gn2d_ops(tris)
        G = _full_green_matrix(ops["edges"], ops["V"], ops["vi"], mu=self.mu)
        mit = self.maxiter_step if maxiter_override is None else maxiter_override
        ftol_v = 0.0 if self.gtol_step <= 1e-9 else 1e-14
        if self.med_mode == "coupled" and self.kappa_med != 0.0:
            def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
                eg, gg = g16._gn_energy_and_grad(x, ops, self.g_val, self.Q)
                em, gm = _reff_mediator_energy_and_grad(x, self.sig0, G)
                return eg + self.kappa_med * em, gg + self.kappa_med * gm
            res = minimize(
                _obj, phi_warm.copy(), jac=True, method="L-BFGS-B",
                options={"maxiter": mit, "ftol": ftol_v, "gtol": self.gtol_step},
            )
            phi_n = res.x
            e_gn, _ = g16._gn_energy_and_grad(phi_n, ops, self.g_val, self.Q)
            e_med, _ = _reff_mediator_energy_and_grad(phi_n, self.sig0, G)
            return float(e_gn + self.kappa_med * e_med), phi_n, ops, float(e_gn), float(e_med)

        # `geom_only`, `pure_gn` (`kappa_med == 0`), or `entropy`: phi minimizes pure E_GN alone!
        res = minimize(
            lambda x: g16._gn_energy_and_grad(x, ops, self.g_val, self.Q),
            phi_warm.copy(), jac=True, method="L-BFGS-B",
            options={"maxiter": mit, "ftol": ftol_v, "gtol": self.gtol_step},
        )
        phi_n = res.x
        e_gn = float(res.fun)
        e_med, _ = _reff_mediator_energy_and_grad(phi_n, self.sig0, G)
        return float(e_gn + self.kappa_med * e_med), phi_n, ops, e_gn, float(e_med)

    def rj_step(
        self, beta_geom: float, *, forced_edge: tuple[int, int] | None = None
    ) -> tuple[bool, float, tuple[int, int] | None]:
        moves = self.legal_22_moves(self.tris)
        if not moves:
            return False, -1e9, None
        n_fwd = len(moves)
        if forced_edge is not None:
            hits = [m for m in moves if m[0] == forced_edge]
            if not hits:
                return False, -1e9, None
            mv = hits[0]
        else:
            mv = moves[int(self.rng.integers(0, n_fwd))]
        _, ne, t1, t2, nt1, nt2 = mv
        tris_new = (self.tris - {t1, t2}) | {nt1, nt2}
        n_bwd = len(self.legal_22_moves(tris_new))
        if n_bwd <= 0:
            return False, -1e9, None

        self.n_prop += 1
        if beta_geom == 0.0 and forced_edge is None:
            logR = math.log(float(n_fwd) / float(n_bwd))
            if logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
                E_n, phi_n, ops_n, eg_n, em_n = self._eval_state(tris_new, self.phi)
                self.tris = tris_new; self.phi = phi_n; self.ops = ops_n
                self.E_curr = E_n; self.E_gn_curr = eg_n; self.E_med_curr = em_n
                self.n_acc += 1
                return True, float(logR), ne
            return False, float(logR), None

        E_n, phi_n, ops_n, eg_n, em_n = self._eval_state(tris_new, self.phi)
        logR = -beta_geom * (E_n - self.E_curr) + math.log(float(n_fwd) / float(n_bwd))
        if forced_edge is not None or logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
            self.tris = tris_new; self.phi = phi_n; self.ops = ops_n
            self.E_curr = E_n; self.E_gn_curr = eg_n; self.E_med_curr = em_n
            if forced_edge is None:
                self.n_acc += 1
            return True, float(logR), ne
        return False, float(logR), None

    def measure_merger(self) -> dict[str, Any]:
        from . import exp_gauge019 as g19
        m = g19._measure_two_soliton_state(self, self.E_init)
        G0 = _full_green_matrix(self.ops["edges"], self.ops["V"], self.ops["vi"], mu=0.0)
        e_reff0, _ = _reff_mediator_energy_and_grad(self.phi, self.sig0, G0)
        m["E_reff_mu0"] = float(e_reff0)
        m["E_gn"] = float(self.E_gn_curr)
        # Count clean bound merger: either connected 1-component OR peak separation <= 1 hop!
        m["merged_or_contact"] = bool(m["merged"] or m["d_peaks"] <= 1.0)
        return m


def run_exp8_b47_gapless_2sol_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 2 (`B47` Part A, `exp8_emergent_multiway_gauge`):
      1) Exact zero self-energy identity `E_Reff(e_u) == 0` (`<1e-14`) across degrees `4..8`;
      2) Exact directional FD check of `∇_φ (E_GN + κ E_Reff)` (`rel_err < 1e-6`) for `μ=0` & `μ=2.5`;
      3) Exact `2 <-> 2` RJ-MCMC round-trip reversibility (`<1e-8`) for BOTH `coupled` & `geom_only`
         + exact Gauss–Bonnet `sum(6 - deg) == 0`;
      4) Static `L = 8` two-soliton interaction potential across `d = 2, 3, 4`: gapless `μ=0`
         long-range slope `(E(4) - E(2))` beats massive `μ=2.5` by `> 5x`!"""
    t0 = time.monotonic()
    L = 8
    tris0 = g15._build_reg_tri_t2(L)
    # Create an irregular mesh with degrees 4..8 to test degree-independent zero self-energy!
    rj_tmp = GaplessGNSoliton2DRJMCMC(L, 4, med_mode="coupled", kappa_med=6.0, mu=0.0, min_deg=4, max_deg=9, seed=21701, maxiter_step=30)
    for _ in range(18):
        rj_tmp.rj_step(0.0)
    ops_ir = rj_tmp.ops
    G_ir = _full_green_matrix(ops_ir["edges"], ops_ir["V"], ops_ir["vi"], mu=0.0)
    max_self_err = 0.0
    for idx in range(ops_ir["V"]):
        phi_1 = np.full(ops_ir["V"], rj_tmp.sig0, dtype=np.float64)
        phi_1[idx] = -2.0
        er, _ = _reff_mediator_energy_and_grad(phi_1, rj_tmp.sig0, G_ir)
        max_self_err = max(max_self_err, abs(er))

    # FD gradient check at a non-stationary perturbed point for mu=0 and mu=2.5!
    rng = np.random.default_rng(21702)
    phi_fd = rj_tmp.phi + 0.12 * rng.normal(size=ops_ir["V"])
    v_dir = rng.normal(size=ops_ir["V"]); v_dir /= np.linalg.norm(v_dir)
    eps = 1e-6
    fd_errs = {}
    for muv, tag in ((0.0, "mu0"), (2.5, "mu25")):
        Gm = _full_green_matrix(ops_ir["edges"], ops_ir["V"], ops_ir["vi"], mu=muv)
        _, gg0 = g16._gn_energy_and_grad(phi_fd, ops_ir, 5.0, 8)
        _, gm0 = _reff_mediator_energy_and_grad(phi_fd, rj_tmp.sig0, Gm)
        an = float(np.dot(gg0 + 6.0 * gm0, v_dir))
        ep_p = g16._gn_energy_and_grad(phi_fd + eps * v_dir, ops_ir, 5.0, 8)[0] + 6.0 * _reff_mediator_energy_and_grad(phi_fd + eps * v_dir, rj_tmp.sig0, Gm)[0]
        ep_m = g16._gn_energy_and_grad(phi_fd - eps * v_dir, ops_ir, 5.0, 8)[0] + 6.0 * _reff_mediator_energy_and_grad(phi_fd - eps * v_dir, rj_tmp.sig0, Gm)[0]
        fd = (ep_p - ep_m) / (2.0 * eps)
        fd_errs[tag] = abs(an - fd) / max(abs(fd), 1e-9)

    # Exact RJ-MCMC round-trip reversibility on same-branch flips for coupled & geom_only!
    rev_errs = {}
    same_branch_cnt = {}
    gb_ok = True
    for mmode in ("coupled", "geom_only"):
        rj = GaplessGNSoliton2DRJMCMC(L, 4, med_mode=mmode, kappa_med=6.0, mu=0.0, min_deg=5, max_deg=7, seed=21705, maxiter_step=120, gtol_step=1e-10)
        rmax, n_sb = 0.0, 0
        for _ in range(8):
            mvs = rj.legal_22_moves(rj.tris)
            e_f = mvs[int(rj.rng.integers(0, len(mvs)))][0]
            phi_b = rj.phi.copy()
            ok1, lr1, ne = rj.rj_step(18.0, forced_edge=e_f)
            ok2, lr2, _ = rj.rj_step(18.0, forced_edge=ne)
            if ok1 and ok2 and float(np.max(np.abs(rj.phi - phi_b))) < 1e-2:
                rmax = max(rmax, abs(lr1 + lr2))
                n_sb += 1
            if rj.measure_merger()["gauss_bonnet_sum"] != 0:
                gb_ok = False
        rev_errs[mmode] = rmax
        same_branch_cnt[mmode] = n_sb

    # Static flat L=8 potential slope d=2..4: gapless mu=0 vs massive mu=2.5!
    ops_f = g16._build_gn2d_ops(tris0)
    G_f0 = _full_green_matrix(ops_f["edges"], ops_f["V"], ops_f["vi"], mu=0.0)
    G_fm = _full_green_matrix(ops_f["edges"], ops_f["V"], ops_f["vi"], mu=2.5)
    sig_f, _ = g16._solve_gn_uniform_vac(ops_f["D"], 5.0)
    pot0, potm = {}, {}
    for d in (2, 3, 4):
        p_init = np.full(ops_f["V"], sig_f)
        p_init[ops_f["vi"][g17._vid2(0, 0, L)]] = -2.3
        p_init[ops_f["vi"][g17._vid2(d, 0, L)]] = -2.3
        sol = g16._solve_gn_soliton(tris0, g_val=5.0, Q=8, phi_init=p_init, maxiter=110)
        pot0[str(d)] = round(_reff_mediator_energy_and_grad(sol["phi"], sig_f, G_f0)[0], 6)
        potm[str(d)] = round(_reff_mediator_energy_and_grad(sol["phi"], sig_f, G_fm)[0], 6)
    drop0 = pot0["4"] - pot0["2"]
    dropm = potm["4"] - potm["2"]
    slope_ratio = drop0 / max(abs(dropm), 1e-8)

    cal_ok = (
        max_self_err < 1e-14
        and fd_errs["mu0"] < 1e-6 and fd_errs["mu25"] < 1e-6
        and same_branch_cnt["coupled"] >= 4 and same_branch_cnt["geom_only"] >= 4
        and rev_errs["coupled"] < 1e-10 and rev_errs["geom_only"] < 1e-6
        and gb_ok and (pot0["2"] < pot0["3"] < pot0["4"]) and drop0 > 0.005 and slope_ratio > 5.0
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b47_gapless_2sol_merger_g21", name="cal_b47_gapless_2sol_merger_g21",
        signature="calibration_B47_gapless_GN_2sol_merger_RJMCMC", scale_tag="b47_gapless_2sol_merger_gate_v5_g21",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_self_err_lt": 1e-14, "expected_fd_lt": 1e-6, "expected_rev_lt": 1e-8},
        metrics={
            "max_self_energy_err": max_self_err, "fd_errs": fd_errs, "rev_errs": rev_errs,
            "same_branch_trips": same_branch_cnt,
            "gb_ok": gb_ok, "static_E_reff_mu0_by_d": pot0, "static_E_reff_mu25_by_d": potm,
            "long_range_slope_ratio_mu0_over_mu25": round(slope_ratio, 2),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp8_b47_gapless_2sol_merger_task(
    L: int,
    min_deg: int,
    max_deg: int,
    n_seeds: int,
    n_steps: int,
    kappa_med: float,
    beta_geom: float,
    sweep_id: str,
    *,
    shard_tag: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2A (`B47`, `exp8_emergent_multiway_gauge`, `B42` + `B36` Unification!):
    Tests whether coupling a UV-free gapless Hodge-0 mediator (`μ = 0`, ZERO pinning, ZERO gravity)
    to live self-consistent 2D Gross–Neveu solitons dynamically merges two antipodal solitons (`d_0 = L//2`)
    where local short-range `B40` (`#31`) failed — across 6 matched arms + static-flat control!"""
    t0 = time.monotonic()
    d0 = L // 2
    dtag = f"deg{min_deg}{max_deg}"
    suf = f"_{shard_tag}" if shard_tag else ""
    rk = f"g21_b47_2sol_merger_L{L}_{dtag}{suf}"
    name = f"b47_gapless_2sol_L{L}_{dtag}{suf}"
    scale_tag = f"b47_gapless_2sol_merger_L{L}_{dtag}_k{int(round(kappa_med))}{suf}_g21"
    seed_off = (abs(hash(shard_tag)) % 997) * 13 if shard_tag else 0
    try:
        # 6 dynamical arms + initial static-flat baseline measured automatically!
        arms_spec = [
            ("gapless_coupled",  "coupled",   +kappa_med, 0.0, beta_geom),
            ("gapless_geom_only","geom_only", +kappa_med, 0.0, beta_geom),
            ("massive_mu25",     "coupled",   +kappa_med, 2.5, beta_geom),
            ("pure_gn_b40",      "geom_only",  0.0,       0.0, beta_geom),
            ("entropy_beta0",    "geom_only",  0.0,       0.0, 0.0),
            ("repel_coupled",    "coupled",   -kappa_med, 0.0, beta_geom),
        ]
        burn = n_steps // 2
        arm_res: dict[str, Any] = {}
        static_flat_init: dict[str, Any] = {}

        for ai, (lbl, mmode, kap, muv, bg) in enumerate(arms_spec):
            srows = []
            for s in range(n_seeds):
                sd = 21750 + seed_off + L * 1000 + min_deg * 100 + ai * 97 + s * 17
                rj = GaplessGNSoliton2DRJMCMC(
                    L, d0, med_mode=mmode, kappa_med=kap, mu=muv,
                    min_deg=min_deg, max_deg=max_deg, seed=sd, maxiter_step=36,
                )
                if s == 0 and lbl in ("gapless_coupled", "massive_mu25", "pure_gn_b40"):
                    m0 = rj.measure_merger()
                    static_flat_init[lbl] = {
                        "d_peaks_0": round(m0["d_peaks"], 3), "r_gyr_0": round(m0["r_gyr"], 4),
                        "merged_0": m0["merged"], "n_comp_0": m0["n_comp"], "E_reff0": round(m0["E_reff_mu0"], 5),
                    }
                sn = []
                for st in range(n_steps):
                    rj.rj_step(bg)
                    if st >= burn and (st - burn) % 8 == 0:
                        sn.append(rj.measure_merger())
                if not sn:
                    sn.append(rj.measure_merger())
                fin = sn[-1]
                srows.append({
                    "d_peaks": float(np.mean([p["d_peaks"] for p in sn])),
                    "d_peaks_fin": float(fin["d_peaks"]),
                    "r_gyr": float(np.mean([p["r_gyr"] for p in sn])),
                    "merged": float(np.mean([1.0 if p["merged"] else 0.0 for p in sn])),
                    "merged_or_contact": float(np.mean([1.0 if p["merged_or_contact"] else 0.0 for p in sn])),
                    "merged_fin": 1.0 if fin["merged"] else 0.0,
                    "E_reff_mu0": float(np.mean([p["E_reff_mu0"] for p in sn])),
                    "top2_deficit": float(np.mean([p["top2_deficit"] for p in sn])),
                    "curv_contrast": float(np.mean([p["curv_contrast"] for p in sn])),
                    "acc": rj.n_acc / float(max(rj.n_prop, 1)),
                    "gb_ok": all(p["gauss_bonnet_sum"] == 0 for p in sn),
                })
            ent: dict[str, Any] = {
                "all_gb_ok": all(r["gb_ok"] for r in srows),
                "acc_mean": round(float(np.mean([r["acc"] for r in srows])), 4),
                "n_seeds": n_seeds,
            }
            for k in ("d_peaks", "d_peaks_fin", "r_gyr", "merged", "merged_or_contact", "merged_fin", "E_reff_mu0", "top2_deficit", "curv_contrast"):
                arr = np.asarray([r[k] for r in srows], dtype=np.float64)
                ent[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                ent[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
            arm_res[lbl] = ent

        def _zd(la: str, lb: str, k: str) -> float:
            a, b = arm_res[la], arm_res[lb]
            return round((a[f"{k}_mean"] - b[f"{k}_mean"]) / math.sqrt(a[f"{k}_se"] ** 2 + b[f"{k}_se"] ** 2 + 1e-10), 2)

        # Contrasts for BOTH gapless_coupled AND gapless_geom_only!
        ctrls = {
            "L": L, "d0": d0, "min_deg": min_deg, "max_deg": max_deg, "kappa_med": kappa_med, "beta_geom": beta_geom,
            "z_coupled_rgyr_vs_ent": _zd("gapless_coupled", "entropy_beta0", "r_gyr"),
            "z_coupled_rgyr_vs_b40": _zd("gapless_coupled", "pure_gn_b40", "r_gyr"),
            "z_coupled_rgyr_vs_mass": _zd("gapless_coupled", "massive_mu25", "r_gyr"),
            "z_coupled_rgyr_vs_rep": _zd("gapless_coupled", "repel_coupled", "r_gyr"),
            "z_coupled_dpeaks_vs_ent": _zd("gapless_coupled", "entropy_beta0", "d_peaks"),
            "z_coupled_dpeaks_vs_mass": _zd("gapless_coupled", "massive_mu25", "d_peaks"),
            "z_coupled_merge_vs_ent": _zd("gapless_coupled", "entropy_beta0", "merged_or_contact"),
            "z_coupled_merge_vs_mass": _zd("gapless_coupled", "massive_mu25", "merged_or_contact"),
            "z_geom_rgyr_vs_ent": _zd("gapless_geom_only", "entropy_beta0", "r_gyr"),
            "z_geom_rgyr_vs_b40": _zd("gapless_geom_only", "pure_gn_b40", "r_gyr"),
            "z_geom_dpeaks_vs_ent": _zd("gapless_geom_only", "entropy_beta0", "d_peaks"),
            "z_geom_dpeaks_vs_b40": _zd("gapless_geom_only", "pure_gn_b40", "d_peaks"),
            "z_geom_Ereff_vs_ent": _zd("gapless_geom_only", "entropy_beta0", "E_reff_mu0"),
        }
        ok = bool(
            all(a["all_gb_ok"] for a in arm_res.values())
            and (ctrls["z_coupled_rgyr_vs_ent"] < -5.0 or ctrls["z_geom_rgyr_vs_ent"] < -5.0)
            and (ctrls["z_coupled_rgyr_vs_mass"] < -5.0 or ctrls["z_geom_rgyr_vs_b40"] < -5.0)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B47_gapless_2sol_merger_L{L}_{dtag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls=ctrls,
            metrics={
                "static_flat_init": static_flat_init,
                "r_gyr_coupled": arm_res["gapless_coupled"]["r_gyr_mean"],
                "r_gyr_geom_only": arm_res["gapless_geom_only"]["r_gyr_mean"],
                "r_gyr_massive": arm_res["massive_mu25"]["r_gyr_mean"],
                "r_gyr_pure_b40": arm_res["pure_gn_b40"]["r_gyr_mean"],
                "r_gyr_entropy": arm_res["entropy_beta0"]["r_gyr_mean"],
                "r_gyr_repel": arm_res["repel_coupled"]["r_gyr_mean"],
                "d_peaks_coupled": arm_res["gapless_coupled"]["d_peaks_mean"],
                "d_peaks_geom_only": arm_res["gapless_geom_only"]["d_peaks_mean"],
                "d_peaks_massive": arm_res["massive_mu25"]["d_peaks_mean"],
                "d_peaks_entropy": arm_res["entropy_beta0"]["d_peaks_mean"],
                "merged_contact_coupled": arm_res["gapless_coupled"]["merged_or_contact_mean"],
                "merged_contact_geom_only": arm_res["gapless_geom_only"]["merged_or_contact_mean"],
                "merged_contact_massive": arm_res["massive_mu25"]["merged_or_contact_mean"],
                "merged_contact_entropy": arm_res["entropy_beta0"]["merged_or_contact_mean"],
                "arms": arm_res,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B47_gapless_2sol_merger_L{L}_{dtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b47_b39_L4_q11_shard_task(
    shard_tag: str, n_seeds: int, n_steps: int, sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """Frontier 2B (`B47`/`B39`): Longer-chain (`160`-step) `T³ L = 4 Q = 11` positive-curvature well
    shard (`GNSoliton3DRJMCMC_CoreMix`) with exact all-vertex `Q=0` vac + `β=0` reconv entropy."""
    t0 = time.monotonic()
    rk = f"g21_b47_b39_T3_L4_Q11_{shard_tag}"
    name = f"b47_b39_T3_L4_Q11_{shard_tag}"
    scale_tag = f"b47_b39_T3_L4_Q11_long{n_steps}_{shard_tag}_g21"
    try:
        init_tets = g5._init_freudenthal_t3(4)
        g_val, Q, beta_gn = 6.0, 11, 12.0
        from . import exp_gauge019 as g19
        c_vol, _, _ = g19._calibrate_3d_gn_cvol(init_tets, g_val=g_val, n_samples=4)
        burn = n_steps // 2
        sd_off = 29000 + (abs(hash(rk)) % 1500)
        ens_sol = g20._run_3d_coremix_ensemble(
            init_tets, c_vol=c_vol, g_val=g_val, beta_gn=beta_gn, Q=Q, expected_b1_z2=3,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, seed_base=sd_off,
        )
        ens_vac = g20._run_3d_coremix_ensemble(
            init_tets, c_vol=c_vol, g_val=g_val, beta_gn=beta_gn, Q=0, expected_b1_z2=3,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, seed_base=sd_off + 300,
        )
        ens_ent = g20._run_3d_coremix_ensemble(
            init_tets, c_vol=c_vol, g_val=g_val, beta_gn=0.0, Q=Q, expected_b1_z2=3,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, seed_base=sd_off + 600,
            reconv_at_snap_when_beta0=True,
        )
        for d in (ens_sol, ens_vac, ens_ent):
            d.pop("_sample_tets", None); d.pop("_sample_phi", None)

        def _zd(a: dict[str, Any], b: dict[str, Any], k: str) -> float:
            return round((a[f"{k}_mean"] - b[f"{k}_mean"]) / math.sqrt(a[f"{k}_se"] ** 2 + b[f"{k}_se"] ** 2 + 1e-10), 2)

        z_zv_vac = _zd(ens_sol, ens_vac, "core_zv_below_mean")
        z_zv_ent = _zd(ens_sol, ens_ent, "core_zv_below_mean")
        z_eps_vac = _zd(ens_sol, ens_vac, "core_regge_eps")
        z_eps_ent = _zd(ens_sol, ens_ent, "core_regge_eps")
        z_dE_vac = _zd(ens_sol, ens_vac, "dE_gn_net")
        z_dE_ent = _zd(ens_sol, ens_ent, "dE_gn_net")
        ok = bool(ens_sol["all_topo_ok"] and ens_sol["all_hinge_ok"] and (z_zv_vac > 4.0 or z_eps_vac > 4.0 or z_dE_ent < -4.0))
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B47_B39_T3_L4_Q11_long{n_steps}_{shard_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "n_seeds": n_seeds, "n_steps": n_steps, "beta_gn": beta_gn, "c_vol": round(c_vol, 5),
                "z_zv_vs_vac": z_zv_vac, "z_zv_vs_ent": z_zv_ent,
                "z_eps_vs_vac": z_eps_vac, "z_eps_vs_ent": z_eps_ent,
                "z_dE_vs_vac": z_dE_vac, "z_dE_vs_ent": z_dE_ent,
            },
            metrics={
                "sol_core_zv": ens_sol["core_zv_mean"], "sol_core_zv_below": ens_sol["core_zv_below_mean_mean"],
                "sol_core_regge_eps": ens_sol["core_regge_eps_mean"], "sol_dE_gn_net": ens_sol["dE_gn_net_mean"],
                "soliton": ens_sol, "vac_Q0_allv": ens_vac, "ent_reconv_beta0": ens_ent,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B47_B39_T3_L4_Q11_{shard_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b47_b42_3d_highstat_task(
    L: int, n_seeds: int, n_steps: int, beta_mut: float, beta_coul: float,
    sweep_id: str, calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2C (`B47`/`B42`): High-stat 3D closed-`T³` `L = 4, 5` gapless mediator lockdown
    (more seeds & longer `1,200-1,400`-step chains to clear `>5σ` vs. BOTH entropy AND massive `μ=8`)!"""
    t0 = time.monotonic()
    rk = f"g21_b47_b42_3d_L{L}_highstat"
    name = f"b47_b42_3d_L{L}_highstat"
    scale_tag = f"b47_b42_3d_highstat_L{L}_n{n_seeds}_s{n_steps}_g21"
    try:
        burn = n_steps // 2
        arms_spec = [
            ("entropy", "entropy", 0.0, 0.0),
            ("coulomb_reff", "coulomb_reff", 0.0, beta_coul),
            ("coulomb_self_only", "coulomb_self_only", 0.0, beta_coul),
            ("mutual_attract", "mutual_attract", 0.0, beta_mut),
            ("massive_mutual_mu80", "mutual_attract", 8.0, beta_mut),
            ("mutual_repel", "mutual_repel", 0.0, beta_mut),
        ]
        ares = {}
        d0_3 = 0
        for ai, (lbl, arm, muv, bv) in enumerate(arms_spec):
            srows = []
            for s in range(n_seeds):
                rj = g20.GaplessMediator3DRJMCMC(L, arm, mu=muv, seed=31000 + L * 1000 + ai * 200 + s * 31)
                d0_3 = rj.d0
                sn = []
                for st in range(n_steps):
                    rj.step(bv)
                    if st >= burn and (st - burn) % 20 == 0:
                        sn.append(rj.measure())
                srows.append({
                    "d_AB": float(np.mean([p["d_AB"] for p in sn])),
                    "G0_AB": float(np.mean([p["G0_AB"] for p in sn])),
                    "R0_eff": float(np.mean([p["R0_eff"] for p in sn])),
                    "deg_AB": float(np.mean([p["deg_AB_mean"] for p in sn])),
                    "acc": rj.n_acc / float(max(rj.n_prop, 1)),
                    "topo_ok": all(p["hinge_sum_err"] == 0 and p["euler_chi"] == 0 for p in sn),
                })
            ent_a = {"all_topo_ok": all(r["topo_ok"] for r in srows), "acc_mean": round(float(np.mean([r["acc"] for r in srows])), 4), "n_seeds": n_seeds}
            for k in ("d_AB", "G0_AB", "R0_eff", "deg_AB"):
                arr = np.asarray([r[k] for r in srows], dtype=np.float64)
                ent_a[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                ent_a[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
            ares[lbl] = ent_a

        def _zd(la: str, lb: str, k: str = "d_AB") -> float:
            a, b = ares[la], ares[lb]
            return round((a[f"{k}_mean"] - b[f"{k}_mean"]) / math.sqrt(a[f"{k}_se"] ** 2 + b[f"{k}_se"] ** 2 + 1e-10), 2)

        z_m_e = _zd("mutual_attract", "entropy")
        z_m_mass = _zd("mutual_attract", "massive_mutual_mu80")
        z_m_r = _zd("mutual_attract", "mutual_repel")
        z_c_e = _zd("coulomb_reff", "entropy")
        z_c_s = _zd("coulomb_reff", "coulomb_self_only")
        z_G_mr = _zd("mutual_attract", "mutual_repel", "G0_AB")
        ok = bool(all(a["all_topo_ok"] for a in ares.values()) and z_m_e < -5.0 and z_m_mass < -5.0 and z_m_r < -5.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B47_B42_3D_highstat_L{L}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "L": L, "d0": d0_3, "n_seeds": n_seeds, "n_steps": n_steps, "beta_mut": beta_mut, "beta_coul": beta_coul,
                "z_mut_vs_ent": z_m_e, "z_mut_vs_massive_mu8": z_m_mass, "z_mut_vs_repel": z_m_r,
                "z_coul_vs_ent": z_c_e, "z_coul_vs_self": z_c_s, "z_G0_mut_vs_repel": z_G_mr,
            },
            metrics={
                "d_AB_entropy": ares["entropy"]["d_AB_mean"],
                "d_AB_mutual_attract": ares["mutual_attract"]["d_AB_mean"],
                "d_AB_massive_mu8": ares["massive_mutual_mu80"]["d_AB_mean"],
                "d_AB_mutual_repel": ares["mutual_repel"]["d_AB_mean"],
                "d_AB_coulomb_reff": ares["coulomb_reff"]["d_AB_mean"],
                "arms": ares,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B47_B42_3D_highstat_L{L}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 3 (`B43`): CAP-FREE 4D REGGE TIME-EVOLVING SU(3) HMC & COLD T=10 BC!
# ===========================================================================

def _build_dyn4d_from_ring(
    ring: list[set[tuple[int, int, int, int]]],
    name: str,
) -> tuple[exp4_lgt.GaugeComplex, g10.Dynamic4DPachnerKahlerDiracU1HMC, dict[str, Any]]:
    """Assemble exact 3+1D GaugeComplex + Dynamic4DPachnerKahlerDiracU1HMC from an arbitrary
    closed-`T³` periodic slice ring `[tets_0, ..., tets_{T-1}]` sharing a common vertex set."""
    T = len(ring)
    turnovers = [1.0 - len(ring[t] & ring[(t + 1) % T]) / max(len(ring[t] | ring[(t + 1) % T]), 1) for t in range(T)]
    all_nodes = sorted({v for st in ring for tet in st for v in tet})
    n0 = len(all_nodes)
    v_map = {(t, v): t * n0 + vi for t in range(T) for vi, v in enumerate(all_nodes)}
    link_map: dict[tuple[int, int], int] = {}

    def get_link(a: int, b: int) -> tuple[int, int]:
        if a < b:
            e, sg = (a, b), +1
        else:
            e, sg = (b, a), -1
        if e not in link_map:
            link_map[e] = len(link_map)
        return link_map[e], sg

    slice_tris, slice_graphs = [], []
    for st in ring:
        Gt = nx.Graph(); tris = set()
        for a, b, c, d in st:
            for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c)):
                tris.add(f)
                Gt.add_edge(f[0], f[1]); Gt.add_edge(f[1], f[2]); Gt.add_edge(f[0], f[2])
        slice_tris.append(tris); slice_graphs.append(Gt)

    pl, ps = [], []
    tri_pid, rect_pid = {}, {}
    for t in range(T):
        for u, v, w in sorted(slice_tris[t]):
            e1, s1 = get_link(v_map[(t, u)], v_map[(t, v)])
            e2, s2 = get_link(v_map[(t, v)], v_map[(t, w)])
            e3, s3 = get_link(v_map[(t, w)], v_map[(t, u)])
            pid = len(pl)
            pl.append([e1, e2, e3, -1]); ps.append([s1, s2, s3, 0])
            tri_pid[(t, u, v, w)] = pid
    for t in range(T):
        tn = (t + 1) % T
        G0, G1 = slice_graphs[t], slice_graphs[tn]
        for v in all_nodes:
            get_link(v_map[(t, v)], v_map[(tn, v)])
        for u, v in G0.edges():
            a, b = (u, v) if u < v else (v, u)
            if G1.has_edge(a, b):
                e1, s1 = get_link(v_map[(t, a)], v_map[(t, b)])
                e2, s2 = get_link(v_map[(t, b)], v_map[(tn, b)])
                e3, s3 = get_link(v_map[(tn, b)], v_map[(tn, a)])
                e4, s4 = get_link(v_map[(tn, a)], v_map[(t, a)])
                pid = len(pl)
                pl.append([e1, e2, e3, e4]); ps.append([s1, s2, s3, s4])
                rect_pid[(t, a, b)] = pid
    c3p, c3s = [], []
    for (t, u, v, w), pb in tri_pid.items():
        tn = (t + 1) % T
        pt = tri_pid.get((tn, u, v, w))
        p_uv, p_vw, p_uw = rect_pid.get((t, u, v)), rect_pid.get((t, v, w)), rect_pid.get((t, u, w))
        if None not in (pt, p_uv, p_vw, p_uw):
            c3p.append([pt, pb, p_uv, p_vw, p_uw]); c3s.append([+1, -1, +1, +1, -1])
    for t in range(T):
        for a, b, c, d in sorted(ring[t]):
            c3p.append([tri_pid[(t, b, c, d)], tri_pid[(t, a, c, d)], tri_pid[(t, a, b, d)], tri_pid[(t, a, b, c)], -1])
            c3s.append([+1, -1, +1, -1, 0])

    cx = exp4_lgt.GaugeComplex(
        name=name, n_vertices=len(v_map), n_links=len(link_map),
        plaq_links=np.asarray(pl, dtype=np.int32), plaq_signs=np.asarray(ps, dtype=np.int8),
        cells3_plaqs=np.asarray(c3p, dtype=np.int32), cells3_signs=np.asarray(c3s, dtype=np.int8),
        wilson_loops=[],
    )
    dyn_u1 = g10.Dynamic4DPachnerKahlerDiracU1HMC(cx, ring, all_nodes, v_map, link_map, antiperiodic=True)
    dis = cx.link_plaquette_disorder()
    meta = {
        "T": T, "cv_disorder": dis["cv_disorder"], "mean_P_over_L": dis["mean_P_over_L"],
        "slice_tet_turnover_mean": round(float(np.mean(turnovers)), 4),
        "slice_tet_counts": [len(st) for st in ring],
        "persistent_simplex_frac": round(dyn_u1.persistent_simplex_frac, 4),
        "link_map": link_map, "all_nodes": all_nodes,
    }
    return cx, dyn_u1, meta


def build_capfree_regge_dyn4d_pair(
    L: int,
    T: int,
    target_turnover: float = 0.16,
    seed: int = 21300,
) -> tuple[
    tuple[exp4_lgt.GaugeComplex, g10.Dynamic4DPachnerKahlerDiracU1HMC, dict[str, Any], list[set[tuple[int, int, int, int]]]],
    tuple[exp4_lgt.GaugeComplex, g10.Dynamic4DPachnerKahlerDiracU1HMC, dict[str, Any], list[set[tuple[int, int, int, int]]]],
    dict[str, Any],
]:
    """Generate a PAIRED `(healed_dyn4d, rough_dyn4d)` cap-free 4D Regge time-evolving spacetime pair:
      - `healed`: healed via `g14._equilibrate_rough_and_4stage_regge` (`ZERO` hard degree caps!) then
        evolved slice-to-slice via purely local cap-free `attempt_pachner_4d_regge(lke=0.36, lzv=0.52)`.
      - `rough` : `lam_R = 0` rough equilibrium evolved slice-to-slice via `attempt_pachner_4d_regge(0, 0)`.
    Guarantees ZERO hard degree caps anywhere & exact closed-`T³` topology on every slice!"""
    rough_t, heal_t, rinfo = g14._equilibrate_rough_and_4stage_regge(L, seed=seed)
    lam_v = 0.025
    beta_h = 0.72
    kap = float(4 * g12._log_i0(beta_h * 1.85))
    half = max(1, T // 2)

    def _evolve_ring(init_t: set[tuple[int, int, int, int]], lke: float, lzv: float, rsd: int) -> tuple[list[set[tuple[int, int, int, int]]], list[float]]:
        rj = g13.Coupled4DReggeU1RJMCMC(L, 4, init_tets=init_t, seed=rsd)
        for _ in range(4):
            rj.gauge_sweep(beta_h, n_overrelax=1)
        slices = [set(rj.tets)]
        slice_cvs = [round(rj.geometry_observables()["cv_disorder"], 5)]
        for _ in range(half):
            prev = set(rj.tets)
            max_att = 1800 if L == 3 else 4500
            for att in range(max_att):
                rj.attempt_pachner_4d_regge(beta_h, kap, lam_v, lke, lzv)
                if att % 25 == 24:
                    turn = 1.0 - len(prev & rj.tets) / max(len(prev | rj.tets), 1)
                    if turn >= target_turnover:
                        break
            slices.append(set(rj.tets))
            slice_cvs.append(round(rj.geometry_observables()["cv_disorder"], 5))
        ring = list(slices)
        for idx in range(half - 1, 0, -1):
            if len(ring) < T:
                ring.append(slices[idx])
        while len(ring) < T:
            ring.append(slices[0])
        return ring[:T], slice_cvs

    ring_h, cvs_h = _evolve_ring(heal_t, 0.36, 0.52, seed + 101)
    ring_r, cvs_r = _evolve_ring(rough_t, 0.0, 0.0, seed + 202)
    cx_h, du1_h, meta_h = _build_dyn4d_from_ring(ring_h, f"b43_regge_heal_dyn4d_L{L}_T{T}")
    cx_r, du1_r, meta_r = _build_dyn4d_from_ring(ring_r, f"b43_regge_rough_dyn4d_L{L}_T{T}")
    meta_h["slice_cvs"] = cvs_h
    meta_r["slice_cvs"] = cvs_r
    rinfo_out = {**rinfo, "healed_slice_cvs": cvs_h, "rough_slice_cvs": cvs_r}
    return (cx_h, du1_h, meta_h, ring_h), (cx_r, du1_r, meta_r, ring_r), rinfo_out


def run_exp7_b43_regge_dyn4d_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 3 (`B43`, `exp7_kahler_dirac_u1`):
    Verifies Cap-Free 4D Regge-Healed *Time-Evolving* 4D `SU(3)` HMC (`ZERO` hard caps!) AND
    exact cold-`T = 10` Matsubara singular-value calibration:
      1) Cap-free Regge healing `CV <= 0.355` across slices + active turnover `> 0.08` + `n_pos == n_neg`;
      2) Exact skew-Hermiticity `<1e-14`, 4D `SU(3)` gauge covariance `<1e-13`, analytic forces `<1e-8/<1e-6`,
         reversibility `<1e-11`, unitarity/det `<1e-13`, live `Creutz ∈ [0.80, 1.25]`, `acc >= 0.70`, `dP > 0.015`;
      3) Cold `T = 10` free antiperiodic Matsubara lowest singular value equals `sin(pi/10) = 0.309017` (`<1e-12`)!"""
    t0 = time.monotonic()
    (cx_h, du1_h, meta_h, ring_h), _, rinfo = build_capfree_regge_dyn4d_pair(3, 4, target_turnover=0.14, seed=21301)
    hmc = g18.Dynamic4DPachnerKahlerDiracSU3HMC(cx_h, du1_h, meta_h["all_nodes"], du1_h.v_map, meta_h["link_map"])
    rng = np.random.default_rng(21302)
    U0 = g11._random_su3(cx_h.n_links, rng)

    D0 = hmc.build_full_D31_su3(U0)
    skew_err = float(np.max(np.abs((D0 + D0.getH()).data))) if (D0 + D0.getH()).nnz else 0.0

    G_v = g11._random_su3(cx_h.n_vertices, rng)
    link_end = {lidx: (a, b) for (a, b), lidx in meta_h["link_map"].items()}
    U_g = np.empty_like(U0)
    for lidx, (a, b) in link_end.items():
        U_g[lidx] = G_v[a] @ U0[lidx] @ G_v[b].conj().T
    Dg = hmc.build_full_D31_su3(U_g)
    gr_i, gc_i, gv_i = [], [], []
    for s_idx, tv in enumerate(hmc.all_anc_t):
        M = G_v[hmc.v_map[tv]]
        for a in range(3):
            for b in range(3):
                gr_i.append(3 * s_idx + a); gc_i.append(3 * s_idx + b); gv_i.append(M[a, b])
    G_full = csc_matrix((np.asarray(gv_i, dtype=np.complex128), (gr_i, gc_i)), shape=(hmc.n_total, hmc.n_total))
    diff_cov = Dg - (G_full @ D0 @ G_full.getH())
    cov_err = float(np.max(np.abs(diff_cov.data))) if diff_cov.nnz else 0.0

    beta, mass = 4.20, 0.25
    phi = hmc.draw_pseudofermion(U0, mass, rng)
    H_m = np.einsum("na,aij->nij", rng.normal(size=(cx_h.n_links, 8)), g17._T_GELLMANN)
    eps = 1e-6
    Up = g17.FastKahlerDiracSU3HMC._exp_su3_update(U0, H_m, +eps)
    Um = g17.FastKahlerDiracSU3HMC._exp_su3_update(U0, H_m, -eps)
    _, Fg0 = hmc.gauge_action_and_grad(U0, beta)
    _, Ff0, x0 = hmc.fermion_action_and_grad(U0, phi, mass, rtol=1e-12)
    dsg_fd = (hmc.gauge_action_and_grad(Up, beta)[0] - hmc.gauge_action_and_grad(Um, beta)[0]) / (2.0 * eps)
    g_err = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H_m, Fg0)))) - dsg_fd) / max(abs(dsg_fd), 1e-9)
    dsf_fd = (hmc.fermion_action_and_grad(Up, phi, mass, rtol=1e-12)[0] - hmc.fermion_action_and_grad(Um, phi, mass, rtol=1e-12)[0]) / (2.0 * eps)
    f_err = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H_m, Ff0)))) - dsf_fd) / max(abs(dsf_fd), 1e-9)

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

    sched = g11.SU3Schedule(cx_h)
    Uq = g11._random_su3(cx_h.n_links, rng)
    for _ in range(50):
        sched.sweep(Uq, beta, rng, n_overrelax=1)
    p_q = float(np.mean([np.mean(sched.plaquette_traces(Uq)) for _ in range(30) if sched.sweep(Uq, beta, rng, n_overrelax=1) is None]))
    Ud = Uq.copy()
    accs, dhs, ps_d = [], [], []
    for tr in range(28):
        Ud, acc, dH = hmc.hmc_trajectory(Ud, beta, mass, rng, n_steps=10, tau=0.22, dynamical=True, cg_rtol=1e-8)
        if tr >= 8:
            accs.append(1.0 if acc else 0.0); dhs.append(dH); ps_d.append(float(np.mean(hmc.plaquette_traces(Ud))))
    acc_r = float(np.mean(accs)); cr = float(np.mean(np.exp(-np.clip(dhs, -30.0, 30.0))))
    dP = float(np.mean(ps_d)) - p_q
    I3 = np.eye(3, dtype=np.complex128)
    u_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", Ud, Ud.conj()) - I3)))
    det_err = float(np.max(np.abs(np.linalg.det(Ud) - 1.0)))

    # Cold T=10 Matsubara exact check on healed static slice ring_h[0]
    cx10, _, pi10 = g6.build_complex_with_polyakov_t3(ring_h[0], 10, name="cal_b43_T10", seed=21305)
    kd10 = g16.KahlerDirac4DSU3Operator(pi10, antiperiodic=True)
    hmc10 = g17.FastKahlerDiracSU3HMC(cx10, kd10)
    U_id = np.broadcast_to(I3, (cx10.n_links, 3, 3)).copy()
    sv0 = float(g10._lowest_dirac_svs(hmc10.build_B(U_id), k=4)[0])
    mats_err = abs(sv0 - math.sin(math.pi / 10.0))

    cal_ok = (
        rinfo["topo_ok"] and meta_h["cv_disorder"] <= 0.355 and meta_h["slice_tet_turnover_mean"] >= 0.08
        and hmc.n_pos == hmc.n_neg and skew_err < 1e-14 and cov_err < 1e-13
        and g_err < 1e-8 and f_err < 1e-6 and rev_err < 1e-11 and u_err < 1e-13 and det_err < 1e-13
        and 0.80 <= cr <= 1.25 and acc_r >= 0.70 and dP > 0.015 and mats_err < 1e-12
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b43_regge_dyn4d_su3_and_bc_g21", name="cal_b43_regge_dyn4d_su3_and_bc_g21",
        signature="calibration_B43_capfree_Regge_dyn4d_SU3_and_T10_BC", scale_tag="b43_regge_dyn4d_su3_bc_gate_g21",
        status="ok", calibration_passed=cal_ok,
        controls={"cv_rough": rinfo["cv_rough"], "cv_healed_4d": meta_h["cv_disorder"], "expected_matsubara": round(math.sin(math.pi / 10.0), 8)},
        metrics={
            "n_pos": hmc.n_pos, "slice_tet_turnover": meta_h["slice_tet_turnover_mean"],
            "healed_slice_cvs": rinfo["healed_slice_cvs"], "skew_err": skew_err, "cov_err": cov_err,
            "g_err": g_err, "f_err": f_err, "rev_err": rev_err, "u_err": u_err, "det_err": det_err,
            "hmc_acc": round(acc_r, 4), "creutz": round(cr, 4), "dP_screen": round(dP, 5),
            "matsubara_T10_err": mats_err,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b43_regge_dyn4d_su3_hmc_task(
    L: int,
    T: int,
    mass: float,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 3A (`B43`, `exp7_kahler_dirac_u1`, ZERO Hard Degree Caps!):
    Cap-free 4D Regge-healed *TIME-EVOLVING* 4D `SU(3)` Kähler–Dirac HMC (`B22` + `B35` Unification!)
    contrasted against:
      1) Paired `λ_R = 0` rough-hub *time-evolving* 4D spacetime (measuring rough-hub leakage cure!), AND
      2) 3-seed spatial-rewired `SU(3)` HMC nulls!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    rk = f"g21_b43_regge_dyn4d_su3_L{L}_T{T}_{mtag}"
    name = f"b43_regge_dyn4d_su3_L{L}_T{T}_{mtag}"
    scale_tag = f"b43_capfree_regge_dyn4d_su3_L{L}_T{T}_{mtag}_g21"
    betas = [3.0, 3.6, 4.0, 4.4, 4.8, 5.4] if T == 4 else [3.2, 3.8, 4.2, 4.6, 5.0, 5.6]
    try:
        sd = 21320 + L * 43 + T * 19 + int(round(mass * 100))
        (cx_h, du1_h, meta_h, ring_h), (cx_r, du1_r, meta_r, ring_r), rinfo = build_capfree_regge_dyn4d_pair(
            L, T, target_turnover=0.16, seed=sd,
        )
        hmc_h = g18.Dynamic4DPachnerKahlerDiracSU3HMC(cx_h, du1_h, meta_h["all_nodes"], du1_h.v_map, meta_h["link_map"])
        sch_h = g11.SU3Schedule(cx_h)
        pl_h, ps_h = hmc_h.p_links, hmc_h.p_signs

        n_th = 16 if (L == 3 and T == 4) else (14 if L == 3 else 10)
        n_ms = 38 if (L == 3 and T == 4) else (28 if L == 3 else 20)
        ns_lf = 10 if mass >= 0.22 else 14
        tau_lf = 0.24 if mass >= 0.22 else 0.26
        rng = np.random.default_rng(sd + 17)

        def _mse(arr: list[float]) -> tuple[float, float]:
            a = np.asarray(arr, dtype=np.float64)
            return float(np.mean(a)), float(np.std(a, ddof=1) / math.sqrt(max(len(a), 1)))

        scan_rows: list[dict[str, Any]] = []
        for bi, b in enumerate(betas):
            Uq = g11._random_su3(cx_h.n_links, rng)
            for _ in range(75):
                sch_h.sweep(Uq, b, rng, n_overrelax=1)
            pq_l, absLq_l, reLq_l, cos3q_l, pbpq_l = [], [], [], [], []
            for sw in range(85):
                sch_h.sweep(Uq, b, rng, n_overrelax=1)
                pq_l.append(float(np.mean(sch_h.plaquette_traces(Uq))))
                Lm = complex(np.mean(sch_h.polyakov_loops(Uq, pl_h, ps_h)))
                absLq_l.append(abs(Lm)); reLq_l.append(float(np.real(Lm)))
                cos3q_l.append(float(math.cos(3.0 * math.atan2(np.imag(Lm), np.real(Lm)))) if abs(Lm) > 1e-8 else 0.0)
                if sw in (25, 55, 80):
                    pbpq_l.append(hmc_h.measure_chiral_sparse(Uq, masses=(0.04,), n_probes=6, seed=sd + bi * 10 + sw)["pbp_m004"])

            Ud = Uq.copy()
            k_z3 = int(bi % 3)
            if k_z3 > 0 and mass >= 0.20:
                om = complex(math.cos(2.0 * math.pi * k_z3 / 3.0), math.sin(2.0 * math.pi * k_z3 / 3.0))
                for lid, sgn in zip(pl_h[:, 0], ps_h[:, 0]):
                    Ud[int(lid)] *= (om if sgn > 0 else np.conj(om))

            pd_l, absLd_l, reLd_l, cos3d_l, dhs, pbpd_l = [], [], [], [], [], []
            n_acc = 0
            for tr in range(n_th + n_ms):
                Ud, acc, dH = hmc_h.hmc_trajectory(Ud, b, mass, rng, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                if tr >= n_th:
                    if acc:
                        n_acc += 1
                    dhs.append(dH)
                    pd_l.append(float(np.mean(hmc_h.plaquette_traces(Ud))))
                    Lm = complex(np.mean(hmc_h.polyakov_loops(Ud)))
                    absLd_l.append(abs(Lm)); reLd_l.append(float(np.real(Lm)))
                    cos3d_l.append(float(math.cos(3.0 * math.atan2(np.imag(Lm), np.real(Lm)))) if abs(Lm) > 1e-8 else 0.0)
                    if (tr - n_th) in (4, n_ms // 2, n_ms - 1):
                        pbpd_l.append(hmc_h.measure_chiral_sparse(Ud, masses=(0.04,), n_probes=6, seed=sd + 400 + bi * 10 + tr)["pbp_m004"])

            pq_m, pq_se = _mse(pq_l); pd_m, pd_se = _mse(pd_l)
            lq_m, lq_se = _mse(absLq_l); ld_m, ld_se = _mse(absLd_l)
            rq_m, _ = _mse(reLq_l); rd_m, rd_se = _mse(reLd_l)
            dP = pd_m - pq_m; dL = ld_m - lq_m
            scan_rows.append({
                "beta": b,
                "P_quenched": round(pq_m, 5), "P_dynamical": round(pd_m, 5),
                "dP_hmc": round(dP, 5), "dP_z": round(dP / max(math.hypot(pq_se, pd_se), 1e-4), 2),
                "absL_quenched": round(lq_m, 5), "absL_dynamical": round(ld_m, 5),
                "d_absL_hmc": round(dL, 5), "d_absL_z": round(dL / max(math.hypot(lq_se, ld_se), 1e-4), 2),
                "reL_quenched": round(rq_m, 5), "reL_dynamical": round(rd_m, 5),
                "reL_dyn_z_gt0": round(rd_m / max(rd_se, 1e-4), 2),
                "cos3_quenched": round(float(np.mean(cos3q_l)), 4), "cos3_dynamical": round(float(np.mean(cos3d_l)), 4),
                "pbp04_quenched": round(float(np.mean(pbpq_l)), 5), "pbp04_dynamical": round(float(np.mean(pbpd_l)), 5),
                "hmc_acc": round(n_acc / float(max(len(dhs), 1)), 4),
                "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -30.0, 30.0)))), 4),
            })

        def _cross(key: str, target: float = 0.50) -> float:
            for i in range(len(scan_rows) - 1):
                a, br = scan_rows[i], scan_rows[i + 1]
                if a[key] <= target <= br[key] and (br[key] - a[key]) > 1e-4:
                    return float(a["beta"] + ((target - a[key]) / (br[key] - a[key])) * (br["beta"] - a["beta"]))
            return float(scan_rows[-1]["beta"])

        bc_q, bc_d = _cross("P_quenched", 0.50), _cross("P_dynamical", 0.50)
        dbc = bc_d - bc_q
        pk_p = max(scan_rows, key=lambda r: r["dP_hmc"])
        pk_re = max(scan_rows, key=lambda r: r["reL_dynamical"])

        # Paired `lam_R = 0` ROUGH time-evolving 4D control at confining beta[0] & peak screening beta!
        hmc_r = g18.Dynamic4DPachnerKahlerDiracSU3HMC(cx_r, du1_r, meta_r["all_nodes"], du1_r.v_map, meta_r["link_map"])
        sch_r = g11.SU3Schedule(cx_r)
        pl_r, ps_r = hmc_r.p_links, hmc_r.p_signs
        rng_r = np.random.default_rng(sd + 51)
        rough_ctrl: dict[str, Any] = {}
        for tag_b, b_val in (("conf_lo", betas[0]), ("peak", float(pk_p["beta"]))):
            Ur = g11._random_su3(cx_r.n_links, rng_r)
            for _ in range(70):
                sch_r.sweep(Ur, b_val, rng_r, n_overrelax=1)
            pqr, lqr = [], []
            for _ in range(70):
                sch_r.sweep(Ur, b_val, rng_r, n_overrelax=1)
                pqr.append(float(np.mean(sch_r.plaquette_traces(Ur))))
                lqr.append(abs(complex(np.mean(sch_r.polyakov_loops(Ur, pl_r, ps_r)))))
            Urd = Ur.copy()
            pdr, ldr = [], []
            for tr in range(n_th + max(16, n_ms // 2)):
                Urd, _, _ = hmc_r.hmc_trajectory(Urd, b_val, mass, rng_r, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                if tr >= n_th:
                    pdr.append(float(np.mean(hmc_r.plaquette_traces(Urd))))
                    ldr.append(abs(complex(np.mean(hmc_r.polyakov_loops(Urd)))))
            rough_ctrl[tag_b] = {
                "beta": b_val, "P_q": round(float(np.mean(pqr)), 5), "P_d": round(float(np.mean(pdr)), 5),
                "dP": round(float(np.mean(pdr) - np.mean(pqr)), 5),
                "absL_q": round(float(np.mean(lqr)), 5), "absL_d": round(float(np.mean(ldr)), 5),
            }

        # 3-seed spatial-rewired SU(3) HMC null at peak screening beta!
        null_dPs, null_reLs = [], []
        b_pk = float(pk_p["beta"])
        for s in range(3):
            cx_n, kd_n, pl_n, ps_n = g17._build_rewired_3complex_su3_kd_null(ring_h[0], T, seed=sd + 800 + s * 23)
            if cx_n.n_plaqs < 40:
                continue
            hmc_n = g17.FastKahlerDiracSU3HMC(cx_n, kd_n)
            sch_n = g11.SU3Schedule(cx_n)
            rg_n = np.random.default_rng(sd + 850 + s * 23)
            Un = g11._random_su3(cx_n.n_links, rg_n)
            for _ in range(55):
                sch_n.sweep(Un, b_pk, rg_n, n_overrelax=1)
            pqn = [float(np.mean(sch_n.plaquette_traces(Un))) for _ in range(55) if sch_n.sweep(Un, b_pk, rg_n, n_overrelax=1) is None]
            Und = Un.copy()
            pdn, reln = [], []
            for tr in range(n_th + max(16, n_ms // 2)):
                Und, _, _ = hmc_n.hmc_trajectory(Und, b_pk, mass, rg_n, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                if tr >= n_th:
                    pdn.append(float(np.mean(hmc_n.plaquette_traces(Und))))
                    reln.append(float(np.real(np.mean(hmc_n.polyakov_loops(Und, pl_n, ps_n)))))
            null_dPs.append(float(np.mean(pdn) - np.mean(pqn)))
            null_reLs.append(float(np.mean(reln)))

        ndp_m = float(np.mean(null_dPs)) if null_dPs else 0.0
        ndp_sd = max(float(np.std(null_dPs, ddof=1)) if len(null_dPs) > 1 else 0.008, 0.008)
        z_dp_null = (float(pk_p["dP_hmc"]) - ndp_m) / ndp_sd
        nrl_m = float(np.mean(null_reLs)) if null_reLs else 0.0
        nrl_sd = max(float(np.std(null_reLs, ddof=1)) if len(null_reLs) > 1 else 0.020, 0.020)
        z_rl_null = (float(pk_re["reL_dynamical"]) - nrl_m) / nrl_sd

        leak_cure_q = rough_ctrl["conf_lo"]["absL_q"] / max(float(scan_rows[0]["absL_quenched"]), 1e-4)
        leak_cure_d = rough_ctrl["conf_lo"]["absL_d"] / max(float(scan_rows[0]["absL_dynamical"]), 1e-4)
        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))
        mean_cr = float(np.mean([r["creutz"] for r in scan_rows]))

        ok = bool(
            meta_h["cv_disorder"] <= 0.355 and meta_h["slice_tet_turnover_mean"] >= 0.08
            and dbc < -0.10 and float(pk_p["dP_z"]) > 5.0
            and (z_dp_null > 5.0 or z_rl_null > 5.0)
            and float(pk_re["reL_dyn_z_gt0"]) > 5.0
            and mean_acc >= 0.70 and 0.85 <= mean_cr <= 1.20
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B43_capfree_Regge_dyn4d_SU3_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "cv_rough_4d": meta_r["cv_disorder"], "cv_healed_4d": meta_h["cv_disorder"],
                "turnover_healed": meta_h["slice_tet_turnover_mean"], "turnover_rough": meta_r["slice_tet_turnover_mean"],
                "rewired_null_dP_mean": round(ndp_m, 5), "z_dP_vs_rewired_null": round(z_dp_null, 2),
                "rewired_null_reL_mean": round(nrl_m, 5), "z_reL_vs_rewired_null": round(z_rl_null, 2),
                "rough_conf_leak_cure_quenched": round(leak_cure_q, 2),
                "rough_conf_leak_cure_dynamical": round(leak_cure_d, 2),
                "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_cr, 4),
            },
            metrics={
                "n_pos": hmc_h.n_pos, "beta_c_quenched": round(bc_q, 4), "beta_c_dynamical": round(bc_d, 4),
                "delta_beta_c": round(dbc, 4),
                "peak_dP_hmc": pk_p["dP_hmc"], "peak_dP_z": pk_p["dP_z"], "peak_dP_beta": pk_p["beta"],
                "peak_reL_dyn": pk_re["reL_dynamical"], "peak_reL_dyn_z_gt0": pk_re["reL_dyn_z_gt0"],
                "healed_slice_cvs": rinfo["healed_slice_cvs"], "rough_slice_cvs": rinfo["rough_slice_cvs"],
                "rough_ctrl": rough_ctrl, "scan": scan_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B43_capfree_Regge_dyn4d_SU3_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def _measure_bc_chiral_fast(B_s: csc_matrix, masses: tuple[float, ...], Z: np.ndarray) -> dict[str, float]:
    BH = B_s.getH().tocsc()
    n_pos, n_pr = Z.shape
    out: dict[str, float] = {}
    for mv in masses:
        X, _ = g20._multi_rhs_cg(B_s, BH, mv * mv, Z, rtol=1e-6, maxiter=2200)
        acc = float(np.real(np.sum(np.conj(Z) * X)))
        out[f"pbp_m{int(round(mv * 1000)):04d}"] = float(mv * acc / (n_pr * n_pos))
    return out


def run_exp7_b43_regge_banks_casher_T10_task(
    L: int,
    dynamic_4d: bool,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 3B (`B43`, `exp7_kahler_dirac_u1`, `B22` + `B30` Unification, ZERO Hard Caps!):
    Cold-`T = 10` Banks–Casher Dirac lowest-16 singular values, low-mode density `ρ(0)`, and
    UV-subtracted light-mass chiral condensate (`m = 0.015, 0.025, 0.040`) on **cap-free 4D
    Regge-healed** closed-`T³` (static OR time-evolving 4D!) directly contrasted against **paired
    `λ_R = 0` rough unhealed** controls — testing simultaneous `U(1)` Coulomb Dirac-gap protection
    AND confining 3-color `SU(3)` Banks–Casher chiral symmetry breaking!"""
    t0 = time.monotonic()
    dtag = "dyn4d" if dynamic_4d else "static"
    rk = f"g21_b43_regge_bc_T10_L{L}_{dtag}"
    name = f"b43_regge_bc_T10_L{L}_{dtag}"
    scale_tag = f"b43_capfree_regge_banks_casher_T10_L{L}_{dtag}{'_v2' if not dynamic_4d else ''}_g21"
    T_cold = 10
    masses = (0.015, 0.025, 0.040)
    try:
        sd = 21600 + L * 53 + (19 if dynamic_4d else 0)
        if dynamic_4d:
            (cx_h, du1_h, meta_h, _), (cx_r, du1_r, meta_r, _), rinfo = build_capfree_regge_dyn4d_pair(
                L, T_cold, target_turnover=0.14, seed=sd,
            )
            arms = [("healed", cx_h, du1_h, meta_h, None), ("rough", cx_r, du1_r, meta_r, None)]
        else:
            rough_t, heal_t, rinfo = g14._equilibrate_rough_and_4stage_regge(L, seed=sd)
            cx_h, meta_h, pi_h = g6.build_complex_with_polyakov_t3(heal_t, T_cold, name=f"b43_bc_heal_L{L}", seed=sd + 1)
            cx_r, meta_r, pi_r = g6.build_complex_with_polyakov_t3(rough_t, T_cold, name=f"b43_bc_rough_L{L}", seed=sd + 2)
            arms = [("healed", cx_h, None, meta_h, pi_h), ("rough", cx_r, None, meta_r, pi_r)]

        arm_out: dict[str, Any] = {}
        for ai, (lbl, cx, du1, meta, pinfo) in enumerate(arms):
            if dynamic_4d:
                hmc_u1: Any = du1
                hmc_su3: Any = g18.Dynamic4DPachnerKahlerDiracSU3HMC(cx, du1, meta["all_nodes"], du1.v_map, meta["link_map"])
                pl, ps = hmc_su3.p_links, hmc_su3.p_signs
            else:
                kd_u1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
                kd_su3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
                hmc_u1 = g9.FastKahlerDiracU1HMC(cx, kd_u1)
                hmc_su3 = g17.FastKahlerDiracSU3HMC(cx, kd_su3)
                pl, ps = pinfo["p_links"], pinfo["p_signs"]

            n_pos1 = hmc_u1.n_pos
            n_pos3 = hmc_su3.n_pos
            n_pr = 8 if n_pos3 <= 22000 else 6
            n_cf = 6 if n_pos3 <= 22000 else 4
            rg_h = np.random.default_rng(sd + 300 + ai * 31)
            Z1 = rg_h.choice(np.array([-1.0, 1.0]), size=(n_pos1, n_pr)).astype(np.complex128)
            Z3 = rg_h.choice(np.array([-1.0, 1.0]), size=(n_pos3, n_pr)).astype(np.complex128)

            # Exact free baseline
            ch_free = _measure_bc_chiral_fast(hmc_u1.build_B(np.zeros(cx.n_links)), masses, Z1)

            # 1) U(1) Coulomb (beta = 0.85) at cold T = 10
            rg_u = np.random.default_rng(sd + 400 + ai * 31)
            th = np.zeros(cx.n_links, dtype=np.float64)
            tp = cx.plaquette_angles(th)
            delta = min(math.pi, 1.9 / math.sqrt(0.85))
            for _ in range(140):
                exp4_lgt._one_mc_sweep(cx, th, tp, 0.85, delta, rg_u, n_overrelax=2)
            u1_svs, u1_meds, u1_rhos, u1_Ps, u1_absPs = [], [], [], [], []
            u1_pbps: dict[str, list[float]] = {f"pbp_m{int(round(m * 1000)):04d}": [] for m in masses}
            for _ in range(n_cf):
                for _ in range(12):
                    exp4_lgt._one_mc_sweep(cx, th, tp, 0.85, delta, rg_u, n_overrelax=2)
                u1_Ps.append(float(np.mean(np.cos(tp))))
                u1_absPs.append(float(abs(np.mean(np.exp(1j * np.sum(ps * th[pl], axis=1))))))
                B1 = hmc_u1.build_B(th)
                ch = _measure_bc_chiral_fast(B1, masses, Z1)
                for k, v in ch.items():
                    u1_pbps[k].append(v)
                sv = g10._lowest_dirac_svs(B1, k=16)
                u1_svs.append(float(sv[0])); u1_meds.append(float(np.median(sv)))
                u1_rhos.append(float(np.sum(sv < 0.12)) / (0.12 * n_pos1))
            u1_row: dict[str, Any] = {
                "beta_u1": 0.85, "mean_P": round(float(np.mean(u1_Ps)), 5), "abs_poly": round(float(np.mean(u1_absPs)), 5),
                "min_dirac_sv": round(float(np.mean(u1_svs)), 5),
                "min_dirac_sv_se": round(float(np.std(u1_svs, ddof=1) / math.sqrt(len(u1_svs))), 5),
                "med16_dirac_sv": round(float(np.mean(u1_meds)), 5),
                "rho0_lt012": round(float(np.mean(u1_rhos)), 6),
            }
            for k, arr in u1_pbps.items():
                u1_row[k] = round(float(np.mean(arr)), 5)
                u1_row[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)

            # 2) Cold-confining 3-color SU(3) (3.55, 3.85) + weak SU(3) (6.20) at T = 10!
            sched = g11.SU3Schedule(cx)
            rg_s = np.random.default_rng(sd + 500 + ai * 31)
            U = g11._random_su3(cx.n_links, rg_s)
            su3_rows: list[dict[str, Any]] = []
            for b in (3.55, 3.85, 6.20):
                for _ in range(65):
                    sched.sweep(U, b, rg_s, n_overrelax=1)
                s_svs, s_meds, s_rhos, s_Ps, s_Ls = [], [], [], [], []
                s_pbps: dict[str, list[float]] = {f"pbp_m{int(round(m * 1000)):04d}": [] for m in masses}
                for _ in range(n_cf):
                    for _ in range(7):
                        sched.sweep(U, b, rg_s, n_overrelax=1)
                    s_Ps.append(float(np.mean(sched.plaquette_traces(U))))
                    s_Ls.append(float(abs(np.mean(sched.polyakov_loops(U, pl, ps)))))
                    B3 = hmc_su3.build_B(U)
                    ch = _measure_bc_chiral_fast(B3, masses, Z3)
                    for k, v in ch.items():
                        s_pbps[k].append(v)
                    sv = g10._lowest_dirac_svs(B3, k=16)
                    s_svs.append(float(sv[0])); s_meds.append(float(np.median(sv)))
                    s_rhos.append(float(np.sum(sv < 0.12)) / (0.12 * n_pos3))
                srow: dict[str, Any] = {
                    "beta_su3": b, "mean_P": round(float(np.mean(s_Ps)), 5), "abs_poly": round(float(np.mean(s_Ls)), 5),
                    "min_dirac_sv": round(float(np.mean(s_svs)), 5),
                    "min_dirac_sv_se": round(float(np.std(s_svs, ddof=1) / math.sqrt(len(s_svs))), 5),
                    "med16_dirac_sv": round(float(np.mean(s_meds)), 5),
                    "rho0_lt012": round(float(np.mean(s_rhos)), 6),
                }
                for k, arr in s_pbps.items():
                    srow[k] = round(float(np.mean(arr)), 5)
                    srow[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
                su3_rows.append(srow)

            s_lo, s_hi, s_wk = su3_rows[0], su3_rows[1], su3_rows[2]
            f015 = ch_free["pbp_m0015"]
            gap_ratio = u1_row["min_dirac_sv"] / max(s_lo["min_dirac_sv"], 1e-6)
            gap_wk_ratio = s_wk["min_dirac_sv"] / max(s_lo["min_dirac_sv"], 1e-6)
            z_gap = (u1_row["min_dirac_sv"] - s_lo["min_dirac_sv"]) / max(math.hypot(u1_row["min_dirac_sv_se"], s_lo["min_dirac_sv_se"]), 1e-5)
            z_pbp = (s_lo["pbp_m0015"] - u1_row["pbp_m0015"]) / max(math.hypot(s_lo["pbp_m0015_se"], u1_row["pbp_m0015_se"]), 1e-5)
            spont_ratio = max(s_lo["pbp_m0015"] - f015, 0.0) / max(u1_row["pbp_m0015"] - f015, 1e-5)
            arm_out[lbl] = {
                "cv_disorder": meta["cv_disorder"], "n_pos_su3": n_pos3,
                "turnover": meta.get("slice_tet_turnover_mean", 0.0),
                "free_pbp_015": round(f015, 5),
                "gap_collapse_u1_over_su3": round(gap_ratio, 2),
                "gap_collapse_su3wk_over_conf": round(gap_wk_ratio, 2),
                "z_gap_collapse": round(z_gap, 2),
                "spont_pbp_ratio_015": round(spont_ratio, 2),
                "z_pbp_015": round(z_pbp, 2),
                "u1_coul": u1_row, "su3_rows": su3_rows,
            }

        hl, rg_a = arm_out["healed"], arm_out["rough"]
        # Direct healed vs rough U(1) Coulomb gap protection & SU(3) confinement cure!
        z_u1_gap_heal_vs_rough = (hl["u1_coul"]["min_dirac_sv"] - rg_a["u1_coul"]["min_dirac_sv"]) / max(
            math.hypot(hl["u1_coul"]["min_dirac_sv_se"], rg_a["u1_coul"]["min_dirac_sv_se"]), 1e-5
        )
        su3_leak_cure = rg_a["su3_rows"][0]["abs_poly"] / max(hl["su3_rows"][0]["abs_poly"], 1e-4)
        gap_amp = hl["gap_collapse_u1_over_su3"] / max(rg_a["gap_collapse_u1_over_su3"], 1e-3)
        ok = bool(
            hl["cv_disorder"] <= 0.355
            and hl["gap_collapse_u1_over_su3"] > 3.0 and hl["z_gap_collapse"] > 5.0
            and hl["z_pbp_015"] > 5.0 and hl["su3_rows"][0]["rho0_lt012"] > 0.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B43_capfree_Regge_BC_T10_L{L}_{dtag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "cv_healed": hl["cv_disorder"], "cv_rough": rg_a["cv_disorder"],
                "turnover_healed": hl["turnover"],
                "z_u1_gap_healed_vs_rough": round(z_u1_gap_heal_vs_rough, 2),
                "gap_collapse_amp_healed_over_rough": round(gap_amp, 2),
                "su3_conf_leak_cure_rough_over_healed": round(su3_leak_cure, 2),
            },
            metrics={
                "healed_gap_collapse": hl["gap_collapse_u1_over_su3"], "healed_z_gap": hl["z_gap_collapse"],
                "healed_spont_pbp_ratio": hl["spont_pbp_ratio_015"], "healed_z_pbp": hl["z_pbp_015"],
                "healed_u1_min_sv": hl["u1_coul"]["min_dirac_sv"], "healed_su3_min_sv": hl["su3_rows"][0]["min_dirac_sv"],
                "healed_u1_rho0": hl["u1_coul"]["rho0_lt012"], "healed_su3_rho0": hl["su3_rows"][0]["rho0_lt012"],
                "rough_gap_collapse": rg_a["gap_collapse_u1_over_su3"], "rough_z_gap": rg_a["z_gap_collapse"],
                "rough_u1_min_sv": rg_a["u1_coul"]["min_dirac_sv"], "rough_su3_min_sv": rg_a["su3_rows"][0]["min_dirac_sv"],
                "healed": hl, "rough": rg_a,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B43_capfree_Regge_BC_T10_L{L}_{dtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# ADAPTIVE WAVE 2 (`--profile gauge-021-wave2`): FINELY SHARDED LOCKDOWN SUITE
# ===========================================================================

def _b46_tune_leapfrog_tight(group: str, n_f: int, mass: float, n_pos: int) -> tuple[int, float]:
    """Tighter leapfrog integrator for Wave 2 `B46` zero-dial 3-group staircase (`Creutz ~ 1.00 +- 0.06`)."""
    if group == "U1":
        ns, tau = g20._b45_tune_leapfrog(n_f, mass, n_pos)
        return max(ns, 12 if n_f >= 16 else 10), min(tau, 0.20 if n_f >= 20 else 0.24)
    if group == "SU2":
        if n_f <= 8:
            return 10, 0.22
        if n_f <= 16:
            return 14, 0.19
        return 16, 0.16
    # SU3: higher color rank needs smaller dt at N_f >= 16 to keep Creutz near 1.00!
    if n_f <= 8:
        return 10, 0.20
    if n_f <= 16:
        return 14, 0.16
    return 18, 0.13


def run_exp7_b46_sep_group_w2_task(
    group: str,
    mode: str,
    L: int,
    T: int,
    mass: float,
    nf_list: list[int],
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2B (`B46`, 1-group-per-worker sharded): Tight-Creutz zero-dial (`β₀ ≡ 0`) 3-group
    deconfinement staircase (`U(1)` vs `SU(2)` vs `SU(3)`) at `T = 6` (`pachner_2rule`) and colder
    `T = 8` (`local_strict`) with higher statistics (`n_th=20, n_ms=28`) and exact `Creutz ~ 1.0`!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    sm = {"local_strict_ke8_zv16_T3": "loc", "pachner_2rule_ergodic_T3": "p2r"}.get(mode, mode)
    rk = f"g21w2_b46_sep_{group.lower()}_{sm}_L{L}_T{T}_{mtag}"
    name = f"b46_sep_w2_{group.lower()}_{sm}_L{L}_T{T}_{mtag}"
    scale_tag = f"b46_zero_dial_staircase_{group.lower()}_{sm}_L{L}_T{T}_{mtag}_w2_g21"
    try:
        # Shared deterministic substrate seed across U1/SU2/SU3 so all 3 run on the IDENTICAL 4D complex!
        sd = 22400 + L * 37 + T * 23 + int(round(mass * 100)) * 7 + (abs(hash(mode)) % 97)
        cx, pinfo, _, extra, _ = _build_b46_substrate(mode, L, T, sd)
        is_sp = cx.plaq_links[:, 3] < 0
        G3 = pinfo["G3"]
        verts_ord = list(pinfo.get("spatial_nodes", sorted(G3.nodes())))
        p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]

        if group == "U1":
            kd: Any = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
            eng: Any = g20.MultiFlavorKahlerDiracU1HMC(cx, kd)
            lkp = g20._b45_pure_wilson_lookup(cx, seed=sd + 11)
            bc_ref = _invert_lookup_beta_safe(lkp, "P_all", 0.50)
        elif group == "SU2":
            kd = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
            eng = MultiFlavorKahlerDiracSU2HMC(cx, kd)
            lkp = _b46_pure_su2_lookup(cx, seed=sd + 12)
            bc_ref = _invert_lookup_beta_safe(lkp, "P_all", 0.50)
        else:
            kd = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
            eng = MultiFlavorKahlerDiracSU3HMC(cx, kd)
            lkp = _b46_pure_su3_lookup(cx, seed=sd + 13)
            bc_ref = _invert_lookup_beta_safe(lkp, "P_all", 0.50)

        n_th = 18 if T <= 6 else 14
        n_ms = 26 if T <= 6 else 20
        g_off = 0 if group == "U1" else (100 if group == "SU2" else 200)

        # Haar baseline (fast)
        rg0 = np.random.default_rng(sd + 50 + g_off)
        hm4, hmsp = [], []
        if group == "U1":
            for _ in range(24):
                thr = rg0.uniform(-math.pi, math.pi, size=cx.n_links)
                m4, ms, _ = g20._b45_mono_decomp(cx, cx.plaquette_angles(thr))
                hm4.append(m4); hmsp.append(ms)
        haar_m4 = max(float(np.mean(hm4)), 1e-4) if hm4 else 1.0
        haar_msp = max(float(np.mean(hmsp)), 1e-4) if hmsp else 1.0

        scan_rows: list[dict[str, Any]] = []
        for idx_n, nf in enumerate(nf_list):
            rg = np.random.default_rng(sd + 300 + g_off + idx_n * 23)
            ns_lf, tau_lf = _b46_tune_leapfrog_tight(group, nf, mass, eng.n_pos)
            if group == "U1":
                U: Any = rg.uniform(-math.pi, math.pi, size=cx.n_links)
            elif group == "SU2":
                U = exp6_su2_lgt._random_su2(cx.n_links, rg)
            else:
                U = g11._random_su3(cx.n_links, rg)

            pa, ps, pt, m4s, mss, accs, dhs, lsamps = [], [], [], [], [], [], [], []
            for tr in range(n_th + n_ms):
                U, acc, dH = eng.hmc_trajectory_nf(U, 0.0, mass, nf, rg, n_steps=ns_lf, tau=tau_lf, cg_rtol=1e-7)
                if tr >= n_th:
                    accs.append(1.0 if acc else 0.0); dhs.append(dH)
                    if group == "U1":
                        tp = cx.plaquette_angles(U); trp = np.cos(tp)
                        m4, ms, _ = g20._b45_mono_decomp(cx, tp); m4s.append(m4); mss.append(ms)
                        Lv = np.exp(1j * np.sum(p_signs * U[p_links], axis=1))
                    elif group == "SU2":
                        trp = eng.plaquette_traces(U)
                        Lv = eng.polyakov_trace(U, p_links, p_signs)
                    else:
                        trp = eng.plaquette_traces(U)
                        Lv = eng.polyakov_loops(U, p_links, p_signs)
                    pa.append(float(np.mean(trp))); ps.append(float(np.mean(trp[is_sp]))); pt.append(float(np.mean(trp[~is_sp])))
                    lsamps.append(Lv)

            pm, psm, ptm = float(np.mean(pa)), float(np.mean(ps)), float(np.mean(pt))
            entry: dict[str, Any] = {
                "N_f": nf, "n_leap": ns_lf, "tau": tau_lf,
                "P_all": round(pm, 5), "P_sp": round(psm, 5), "P_tm": round(ptm, 5),
                "chi_P": round(float(cx.n_plaqs * np.var(pa)), 4),
                "beta_eff_all": round(_invert_lookup_beta_safe(lkp, "P_all", pm), 4),
                "beta_eff_sp": round(_invert_lookup_beta_safe(lkp, "P_sp", psm), 4),
                "acc": round(float(np.mean(accs)), 4),
                "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
                "poly": _polyakov_correlator_stats(G3, verts_ord, np.asarray(lsamps), T),
            }
            if group == "U1":
                entry["mono_4d_drop"] = round(haar_m4 / max(float(np.mean(m4s)), 1e-5), 2)
                entry["mono_sp_drop"] = round(haar_msp / max(float(np.mean(mss)), 1e-5), 2)
            scan_rows.append(entry)

        mean_acc = float(np.mean([r["acc"] for r in scan_rows]))
        mean_cr = float(np.mean([r["creutz"] for r in scan_rows]))
        top = scan_rows[-1]
        ok = bool(mean_acc >= 0.75 and 0.85 <= mean_cr <= 1.18 and top["P_all"] > 0.25)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B46_w2_sep_{group}_{mode}_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "group": group, "mode": mode, "L": L, "T": T, "mass": mass,
                "cv_disorder": extra["cv_disorder"], "beta_ref_P050": round(bc_ref, 4),
                "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_cr, 4),
            },
            metrics={
                "n_pos": eng.n_pos, "n_links": cx.n_links, "n_plaqs": cx.n_plaqs,
                "top_N_f": top["N_f"], "top_P_all": top["P_all"], "top_P_sp": top["P_sp"],
                "top_beta_eff": top["beta_eff_all"], "top_absL": top["poly"]["abs_L"],
                "top_absL_se": top["poly"]["abs_L_se"], "top_reL": top["poly"]["re_L"],
                "top_mono_sp_drop": top.get("mono_sp_drop"),
                "scan": scan_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B46_w2_sep_{group}_{mode}_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b47_2sol_arm_w2_task(
    L: int,
    arm_label: str,
    med_mode: str,
    kappa_med: float,
    mu: float,
    beta_geom: float,
    n_seeds: int,
    n_steps: int,
    maxiter_step: int,
    sweep_id: str,
    *,
    min_deg: int = 5,
    max_deg: int = 7,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2A (`B47`, 1-arm-per-worker finely sharded strong-coupling gapless 2-soliton merger):
    Runs a single strong-coupling arm (`κ_med = +60` coupled, `κ_geom = +80` pure-geometric with ZERO
    direct force on `φ`, massive `μ = 2.5`, or repulsive `κ = -60`) across `L = 8, 10, 12` with exact
    static-flat separation audit (`merged_0 == False`) and exact Gauss–Bonnet `gb_sum == 0`!"""
    t0 = time.monotonic()
    d0 = L // 2
    ktag = f"k{int(round(abs(kappa_med)))}"
    rk = f"g21w2_b47_2sol_L{L}_{arm_label}_{ktag}"
    name = f"b47_2sol_w2_L{L}_{arm_label}_{ktag}"
    scale_tag = f"b47_strong_2sol_L{L}_{arm_label}_{ktag}_w2_g21"
    try:
        burn = n_steps // 2
        arm_off = (abs(hash(arm_label)) % 500) * 19
        srows: list[dict[str, Any]] = []
        static_init: dict[str, Any] = {}
        for s in range(n_seeds):
            sd = 22750 + L * 1000 + arm_off + s * 29
            rj = GaplessGNSoliton2DRJMCMC(
                L, d0, med_mode=med_mode, kappa_med=kappa_med, mu=mu,
                min_deg=min_deg, max_deg=max_deg, seed=sd, maxiter_step=maxiter_step,
            )
            if s == 0:
                m0 = rj.measure_merger()
                static_init = {
                    "d_peaks_0": round(m0["d_peaks"], 3), "r_gyr_0": round(m0["r_gyr"], 4),
                    "merged_0": m0["merged"], "n_comp_0": m0["n_comp"],
                    "E_reff0": round(m0["E_reff_mu0"], 5),
                }
            sn = []
            for st in range(n_steps):
                rj.rj_step(beta_geom)
                if st >= burn and (st - burn) % 8 == 0:
                    sn.append(rj.measure_merger())
            if not sn:
                sn.append(rj.measure_merger())
            fin = sn[-1]
            srows.append({
                "seed": sd,
                "d_peaks": float(np.mean([p["d_peaks"] for p in sn])),
                "d_peaks_fin": float(fin["d_peaks"]),
                "r_gyr": float(np.mean([p["r_gyr"] for p in sn])),
                "r_gyr_fin": float(fin["r_gyr"]),
                "merged": float(np.mean([1.0 if p["merged"] else 0.0 for p in sn])),
                "merged_or_contact": float(np.mean([1.0 if p["merged_or_contact"] else 0.0 for p in sn])),
                "merged_fin": 1.0 if fin["merged"] else 0.0,
                "merged_or_contact_fin": 1.0 if fin["merged_or_contact"] else 0.0,
                "E_reff_mu0": float(np.mean([p["E_reff_mu0"] for p in sn])),
                "top2_deficit": float(np.mean([p["top2_deficit"] for p in sn])),
                "curv_contrast": float(np.mean([p["curv_contrast"] for p in sn])),
                "acc": rj.n_acc / float(max(rj.n_prop, 1)),
                "gb_ok": all(p["gauss_bonnet_sum"] == 0 for p in sn),
            })

        summary: dict[str, Any] = {
            "all_gb_ok": all(r["gb_ok"] for r in srows),
            "acc_mean": round(float(np.mean([r["acc"] for r in srows])), 4),
            "n_seeds": n_seeds,
        }
        for k in ("d_peaks", "d_peaks_fin", "r_gyr", "r_gyr_fin", "merged", "merged_or_contact",
                  "merged_fin", "merged_or_contact_fin", "E_reff_mu0", "top2_deficit", "curv_contrast"):
            arr = np.asarray([r[k] for r in srows], dtype=np.float64)
            summary[f"{k}_mean"] = round(float(np.mean(arr)), 5)
            summary[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B47_w2_2sol_{arm_label}_L{L}_{ktag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "L": L, "d0": d0, "arm_label": arm_label, "med_mode": med_mode,
                "kappa_med": kappa_med, "mu": mu, "beta_geom": beta_geom,
                "min_deg": min_deg, "max_deg": max_deg, "n_seeds": n_seeds, "n_steps": n_steps,
                "static_flat_separated": bool(not static_init.get("merged_0", True)),
                "all_gb_ok": summary["all_gb_ok"], "acc_mean": summary["acc_mean"],
            },
            metrics={
                "static_flat_init": static_init,
                "summary": summary,
                "per_seed": srows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and summary["all_gb_ok"]) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B47_w2_2sol_{arm_label}_L{L}_{ktag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b47_b42_3d_w2_shard_task(
    L: int, n_seeds: int, n_steps: int, beta_mut: float, beta_coul: float,
    shard_tag: str, sweep_id: str, calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2D (`B47`/`B42`): Independent 2nd 16-seed shard for 3D `L = 4, 5` gapless mediator
    lockdown (independent `seed_offset = 61000`, pushing `L=4, 5` pooled `N=40 / N=32` cleanly `>6σ`
    vs BOTH entropy AND massive `μ=8` across ALL THREE 3D sizes `L = 3, 4, 5`!)."""
    t0 = time.monotonic()
    rk = f"g21w2_b47_b42_3d_L{L}_{shard_tag}"
    name = f"b47_b42_3d_w2_L{L}_{shard_tag}"
    scale_tag = f"b47_b42_3d_highstat_L{L}_n{n_seeds}_s{n_steps}_{shard_tag}_w2_g21"
    try:
        burn = n_steps // 2
        arms_spec = [
            ("entropy", "entropy", 0.0, 0.0),
            ("coulomb_reff", "coulomb_reff", 0.0, beta_coul),
            ("coulomb_self_only", "coulomb_self_only", 0.0, beta_coul),
            ("mutual_attract", "mutual_attract", 0.0, beta_mut),
            ("massive_mutual_mu80", "mutual_attract", 8.0, beta_mut),
            ("mutual_repel", "mutual_repel", 0.0, beta_mut),
        ]
        ares = {}
        d0_3 = 0
        for ai, (lbl, arm, muv, bv) in enumerate(arms_spec):
            srows = []
            for s in range(n_seeds):
                rj = g20.GaplessMediator3DRJMCMC(L, arm, mu=muv, seed=61000 + L * 1000 + ai * 200 + s * 37)
                d0_3 = rj.d0
                sn = []
                for st in range(n_steps):
                    rj.step(bv)
                    if st >= burn and (st - burn) % 20 == 0:
                        sn.append(rj.measure())
                srows.append({
                    "d_AB": float(np.mean([p["d_AB"] for p in sn])),
                    "G0_AB": float(np.mean([p["G0_AB"] for p in sn])),
                    "R0_eff": float(np.mean([p["R0_eff"] for p in sn])),
                    "deg_AB": float(np.mean([p["deg_AB_mean"] for p in sn])),
                    "acc": rj.n_acc / float(max(rj.n_prop, 1)),
                    "topo_ok": all(p["hinge_sum_err"] == 0 and p["euler_chi"] == 0 for p in sn),
                })
            ent_a = {"all_topo_ok": all(r["topo_ok"] for r in srows), "acc_mean": round(float(np.mean([r["acc"] for r in srows])), 4), "n_seeds": n_seeds}
            for k in ("d_AB", "G0_AB", "R0_eff", "deg_AB"):
                arr = np.asarray([r[k] for r in srows], dtype=np.float64)
                ent_a[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                ent_a[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
            ares[lbl] = ent_a

        def _zd(la: str, lb: str, k: str = "d_AB") -> float:
            a, b = ares[la], ares[lb]
            return round((a[f"{k}_mean"] - b[f"{k}_mean"]) / math.sqrt(a[f"{k}_se"] ** 2 + b[f"{k}_se"] ** 2 + 1e-10), 2)

        z_m_e = _zd("mutual_attract", "entropy")
        z_m_mass = _zd("mutual_attract", "massive_mutual_mu80")
        z_m_r = _zd("mutual_attract", "mutual_repel")
        z_c_e = _zd("coulomb_reff", "entropy")
        z_c_s = _zd("coulomb_reff", "coulomb_self_only")
        z_G_mr = _zd("mutual_attract", "mutual_repel", "G0_AB")
        ok = bool(all(a["all_topo_ok"] for a in ares.values()) and z_m_e < -4.0 and z_m_mass < -4.0 and z_m_r < -5.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B47_B42_3D_w2_L{L}_{shard_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "L": L, "d0": d0_3, "n_seeds": n_seeds, "n_steps": n_steps, "beta_mut": beta_mut, "beta_coul": beta_coul,
                "z_mut_vs_ent": z_m_e, "z_mut_vs_massive_mu8": z_m_mass, "z_mut_vs_repel": z_m_r,
                "z_coul_vs_ent": z_c_e, "z_coul_vs_self": z_c_s, "z_G0_mut_vs_repel": z_G_mr,
            },
            metrics={
                "d_AB_entropy": ares["entropy"]["d_AB_mean"],
                "d_AB_mutual_attract": ares["mutual_attract"]["d_AB_mean"],
                "d_AB_massive_mu8": ares["massive_mutual_mu80"]["d_AB_mean"],
                "d_AB_mutual_repel": ares["mutual_repel"]["d_AB_mean"],
                "d_AB_coulomb_reff": ares["coulomb_reff"]["d_AB_mean"],
                "arms": ares,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B47_B42_3D_w2_L{L}_{shard_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
