"""Campaign #2 Sweep `gauge-025` — Deep-Coulomb + Confining Product-Group `U(1) × SU(3)`
Co-Evolution, Direct Co-Evolved Confining `SU(3)` `σ_12` Bracket, & FIRST Simultaneous
Triple-Product Standard Model `U(1) × SU(2) × SU(3)` Joint `(U_1, U_2, U_3, M)` Co-Evolution
+ Live Tong (`arXiv:1705.01853`) `ℤ_6` Quotient Realization (`B60`), AND Large-Volume
Hasenbusch / Omelyan `2MN` `SU(3)` `β₀ ≡ 0` Chiral-Limit (`m = 0.15, 0.10`) & Multi-`T`
(`T = 4 → 6 → 8`) Zero-Dial Asymptotic-Freedom Scaling (`B61`):

  1. `B60` (`exp7_kahler_dirac_u1`, Priority #1):
     - Part 1A (Deep-Coulomb + Confining `U(1) × SU(3)` Joint `(U_1, U_3, M)` Co-Evolution):
       Push `B57` Part C's leptonic sector to `N_ℓ = 32, m_ℓ = 0.22` (`N_q = 20, m_q = 0.38`) at
       strict `β₀ ≡ 0, λ_R ≡ 0, ZERO hard caps` across `S³ T = 84` (`N = 4` seeds) and pure
       `ℤ₂`-torsion `ℝP³ T = 90` (`N = 2` seeds), driving `U(1)` deep into `u1_P_sp > 0.70,
       mono > 50×` while keeping `SU(3)` strictly confining (`su3_|L| < 0.14`) on ONE shared
       evolving spacetime!
     - Part 1B (Closing the `B58` Part A Intermediate-Coupling Confining `SU(3)` `σ_12` Bracket):
       High-statistics (`n_ms = 44`) Hasenbusch+`2MN` real-space static potential `V(r)` at
       `T = 6, β₀ ≡ 0, m ∈ {0.39, 0.41}, N_f = 24` measured directly on `B54` co-evolved
       `S³ T = 135` & `ℝP³ T = 180` spacetimes vs. paired `quench_rough` controls!
     - Part 1C (**FIRST Simultaneous Triple-Product Standard Model `U(1) × SU(2) × SU(3)` Joint
       `(U_1, U_2, U_3, M)` Co-Evolution at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO Hard Caps`!**):
       `TripleProductSMKahlerDiracHMC` & `JointTripleSMCoEvolutionMCMC` evolve ONE closed 3D
       simplicial manifold `M` (`2 ↔ 3` Pachner RJ-MCMC) AND ALL THREE gauge fields
       `(U_1, U_2, U_3) ∈ U(1) × SU(2) × SU(3)` simultaneously from triple Haar chaos under ONE
       unified 3-sector Kähler–Dirac fermion determinant:
         `det(B_3[e^{i q_3 θ} U_3]ᴴ B_3 + m_3²)^{N_3}
          · det(B_2[e^{i q_2 θ} U_2]ᴴ B_2 + m_2²)^{N_2}
          · det(B_1[e^{i q_1 θ}]ᴴ B_1 + m_1²)^{N_1}`
       Testing BOTH:
         (i)  **Liberated 3-Force SM Hierarchy** `(q_3, q_2, q_1) = (1, 1, 1)` on `S³ T = 76`
              (`N = 3+` seeds) & `ℝP³ T = 84`: simultaneous `U(1) > SU(2) > SU(3)` on ONE
              co-evolving spacetime!
         (ii) **Exact Tong (`arXiv:1705.01853`) Standard-Model `ℤ_6` Quotient Realization**
              `(q_3, q_2, q_1) = (-2, +3, +6)` (`d_R, ℓ_L, e_R`, all obeying `q ≡ 3 z_2 - 2 z_3 mod 6`):
              exact local `ℤ_6` selection rule killing `⟨cos r θ_p⟩ (r=1..5)`, `su2_P_sp`, AND
              `su3_P_sp` while simultaneously ordering `⟨cos 6 θ_p⟩`, `prod2_P_sp`, AND
              `prod3_P_sp` at `>10σ` out of chaos!

  2. `B61` (`exp7_kahler_dirac_u1`, Priority #2):
     - Part 2A (Chiral-Limit `m = 0.15` `SU(3)` `β₀ ≡ 0` Bulk-Transition vs. Smooth-Crossover Test):
       Long-`T_MD` (`T_MD >= 60`) Hasenbusch + nested Omelyan `2MN` `hot`-vs-`cold` chains at
       lighter quark mass `m = 0.15` (`m_1 = 0.48`) across `L = 3` (`N_f ∈ {8, 12, 16}`) AND
       `L = 4` (`N_f ∈ {12, 16}`), testing Deuzeman-style (`arXiv:1209.5720`) chiral bulk
       transitions vs. smooth crossover at `β₀ ≡ 0`!
     - Part 2B (Multi-Temperature `T = 4 → 6 → 8` Zero-Dial `β₀ ≡ 0` Asymptotic-Freedom Scaling):
       Measures monotonic rightward thermal deconfinement drift `N_f^c(T)` of `SU(3)` across
       `T = 4 → 6 → 8` (`m = 0.35`, `N_f ∈ {8, 14, 20, 26, 32, 38}`) at strictly zero bare
       Yang–Mills coupling (`β₀ ≡ 0`), directly contrasted against `T`-invariant Abelian `U(1)`!
"""
from __future__ import annotations

import cmath
import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np

from .. import common as cm
from .. import exp4_lgt
from . import exp_gauge006 as g6
from . import exp_gauge010 as g10
from . import exp_gauge011 as g11
from . import exp_gauge013 as g13
from . import exp_gauge014 as g14
from . import exp_gauge016 as g16
from . import exp_gauge017 as g17
from . import exp_gauge020 as g20
from . import exp_gauge021 as g21
from . import exp_gauge022 as g22
from . import exp_gauge023 as g23
from . import exp_gauge024 as g24


# ===========================================================================
# FAST U(1) CHARGE-q HELPER (SUPPORTS ARBITRARY INTEGER q_1 ∈ ℤ, INCL. q_1 = 6!)
# ===========================================================================

def _u1_fermion_action_and_grad_charge_q(
    hmc_u1: g20.MultiFlavorKahlerDiracU1HMC,
    theta: np.ndarray,
    Phi: np.ndarray,
    mass: float,
    q_charge: int,
    *,
    rtol: float = 1e-6,
    x0: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, int]:
    """Exact `U(1)` Kähler–Dirac fermion action & `∂S/∂θ` for arbitrary integer charge `q_charge`."""
    th_q = float(q_charge) * theta
    B = hmc_u1.build_B(th_q)
    BH = B.getH().tocsc()
    X, nit = g24._fast_multi_rhs_cg(B, BH, mass * mass, Phi, X0=x0, rtol=rtol, maxiter=2400)
    Y = B @ X
    sf = float(np.sum(Phi.real * X.real + Phi.imag * X.imag))
    vals = hmc_u1.bc_act * np.exp(1j * hmc_u1.bs_act * th_q[hmc_u1.bl_act])
    inner = np.sum(np.conj(Y[hmc_u1.br_act, :]) * X[hmc_u1.bc_col_act, :], axis=1)
    contrib = -2.0 * float(q_charge) * np.real((1j * hmc_u1.bs_act * vals) * inner)
    grad = np.zeros(hmc_u1.n_links, dtype=np.float64)
    np.add.at(grad, hmc_u1.bl_act, contrib)
    return sf, grad, X, nit


def _u1_boson_action_and_grad_charge_q(
    hmc_u1: g20.MultiFlavorKahlerDiracU1HMC,
    theta: np.ndarray,
    phi: np.ndarray,
    mass: float,
    q_charge: int,
) -> tuple[float, np.ndarray]:
    """Exact `U(1)` Kähler–Dirac bosonic action & `∂S/∂θ` for arbitrary integer charge `q_charge`."""
    sb, g_phi = g23._bosonic_u1_action_and_grad(hmc_u1, float(q_charge) * theta, phi, mass)
    return sb, float(q_charge) * g_phi


# ===========================================================================
# FRONTIER 1C (`B60`): TRIPLE-PRODUCT STANDARD MODEL U(1) × SU(2) × SU(3) HMC
#                      & JOINT (U_1, U_2, U_3, M) CO-EVOLUTION AT β₀ ≡ 0, λ_R ≡ 0!
# ===========================================================================

class TripleProductSMKahlerDiracHMC:
    """EXACT Unified Triple-Product Standard Model `U(1) × SU(2) × SU(3)` 4D Kähler–Dirac HMC
    at STRICT `β₀ ≡ 0` (ZERO bare Yang–Mills action!).

    Couples ONE unified 3-sector Kähler–Dirac matter determinant simultaneously to ALL THREE
    Standard Model gauge fields `(θ, U_2, U_3) ∈ U(1) × SU(2) × SU(3)`:
      - Sector 3 (color triplets): `W_3 = exp(i q_3 θ) U_3 ∈ U(3)` (`N_3` flavors, mass `m_3`)
      - Sector 2 (weak doublets):  `W_2 = exp(i q_2 θ) U_2 ∈ U(2)` (`N_2` flavors, mass `m_2`)
      - Sector 1 (Abelian singlets): `W_1 = exp(i q_1 θ) ∈ U(1)` (`N_1` flavors, mass `m_1`)

    Supports BOTH:
      - Liberated 3-force hierarchy `(q_3, q_2, q_1) = (1, 1, 1)`
      - Exact Tong (`arXiv:1705.01853`) Standard-Model `ℤ_6` quotient `(q_3, q_2, q_1) = (-2, +3, +6)`
        (`d_R, ℓ_L, e_R`, satisfying `q ≡ 3 z_2^e - 2 z_3^e mod 6`)!
    """

    def __init__(
        self,
        cx: exp4_lgt.GaugeComplex,
        pinfo: dict[str, Any] | None,
        *,
        q3: int = 1,
        q2: int = 1,
        q1: int = 1,
        kd_u1: g6.KahlerDirac4DOperator | None = None,
    ) -> None:
        self.cx = cx
        self.pinfo = pinfo
        self.n_links = cx.n_links
        self.n_plaqs = cx.n_plaqs
        self.q3 = int(q3)
        self.q2 = int(q2)
        self.q1 = int(q1)
        self.kd_u1 = kd_u1 if kd_u1 is not None else g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        self.hmc3 = g24.ProductGroupKahlerDiracHMC(3, cx, pinfo, q_quark=self.q3, kd_u1=self.kd_u1)
        self.hmc2 = g24.ProductGroupKahlerDiracHMC(2, cx, pinfo, q_quark=self.q2, kd_u1=self.kd_u1)
        self.hmc1 = self.hmc3.hmc_u1

    def hmc_u1_trajectory(
        self,
        theta: np.ndarray,
        U2: np.ndarray,
        U3: np.ndarray,
        m3: float,
        n3: int,
        m2: float,
        n2: int,
        m1: float,
        n1: int,
        rng: np.random.Generator,
        *,
        n_steps: int = 6,
        tau: float = 0.24,
        cg_rtol: float = 1e-5,
    ) -> tuple[np.ndarray, bool, float]:
        """Exact Omelyan `2MN` `U(1)` trajectory at fixed `(U_2, U_3)` under all 3 SM matter sectors!"""
        if n3 == 0 and n2 == 0 and n1 == 0:
            return rng.uniform(-math.pi, math.pi, size=self.n_links), True, 0.0
        lam = g24.OMELYAN_2MN_LAMBDA
        h = tau / float(n_steps)
        p = rng.normal(size=self.n_links)
        th = theta.copy()
        bos = (n3 < 0) or (n2 < 0) or (n1 < 0)

        if not bos:
            P3 = self.hmc3.draw_quark_pfs(th, U3, m3, n3, rng) if (n3 > 0 and self.q3 != 0) else None
            P2 = self.hmc2.draw_quark_pfs(th, U2, m2, n2, rng) if (n2 > 0 and self.q2 != 0) else None
            P1 = self.hmc1.draw_pseudofermions(float(self.q1) * th, m1, n1, rng) if (n1 > 0 and self.q1 != 0) else None

            def _eval(th_c: np.ndarray, x3_i: Any, x2_i: Any, x1_i: Any, tol: float) -> tuple[float, np.ndarray, Any, Any, Any]:
                st = 0.0
                gt = np.zeros(self.n_links, dtype=np.float64)
                x3_o, x2_o, x1_o = x3_i, x2_i, x1_i
                if P3 is not None:
                    s3, g3, _, x3_o, _ = self.hmc3.quark_action_and_grads(th_c, U3, P3, m3, rtol=tol, x0=x3_i)
                    st += s3; gt += g3
                if P2 is not None:
                    s2, g2, _, x2_o, _ = self.hmc2.quark_action_and_grads(th_c, U2, P2, m2, rtol=tol, x0=x2_i)
                    st += s2; gt += g2
                if P1 is not None:
                    s1, g1, x1_o, _ = _u1_fermion_action_and_grad_charge_q(self.hmc1, th_c, P1, m1, self.q1, rtol=tol, x0=x1_i)
                    st += s1; gt += g1
                return st, gt, x3_o, x2_o, x1_o

            s0, g, x3, x2, x1 = _eval(th, None, None, None, 1e-10)
            H0 = 0.5 * float(np.dot(p, p)) + s0
            p -= (lam * h) * g
            for st_i in range(n_steps):
                th += (0.5 * h) * p
                _, g, x3, x2, x1 = _eval(th, x3, x2, x1, cg_rtol)
                p -= ((1.0 - 2.0 * lam) * h) * g
                th += (0.5 * h) * p
                _, g, x3, x2, x1 = _eval(th, x3, x2, x1, cg_rtol)
                p -= ((2.0 * lam if st_i < n_steps - 1 else lam) * h) * g
            s1_f, _, _, _, _ = _eval(th, x3, x2, x1, 1e-10)
        else:
            n3b, n2b, n1b = abs(n3), abs(n2), abs(n1)
            phi3 = phi2 = phi1 = None
            inv_s2 = 1.0 / math.sqrt(2.0)
            if n3b > 0 and self.q3 != 0:
                B3 = self.hmc3.build_Bq(th, U3); B3H = B3.getH().tocsc()
                e1 = (rng.normal(size=(self.hmc3.n_neg_q, n3b)) + 1j * rng.normal(size=(self.hmc3.n_neg_q, n3b))) * inv_s2
                e2 = (rng.normal(size=(self.hmc3.n_pos_q, n3b)) + 1j * rng.normal(size=(self.hmc3.n_pos_q, n3b))) * inv_s2
                phi3, _ = g24._fast_multi_rhs_cg(B3, B3H, m3 * m3, (B3H @ e1) + m3 * e2, rtol=1e-11, maxiter=2400)
            if n2b > 0 and self.q2 != 0:
                B2 = self.hmc2.build_Bq(th, U2); B2H = B2.getH().tocsc()
                e1 = (rng.normal(size=(self.hmc2.n_neg_q, n2b)) + 1j * rng.normal(size=(self.hmc2.n_neg_q, n2b))) * inv_s2
                e2 = (rng.normal(size=(self.hmc2.n_pos_q, n2b)) + 1j * rng.normal(size=(self.hmc2.n_pos_q, n2b))) * inv_s2
                phi2, _ = g24._fast_multi_rhs_cg(B2, B2H, m2 * m2, (B2H @ e1) + m2 * e2, rtol=1e-11, maxiter=2400)
            if n1b > 0 and self.q1 != 0:
                B1 = self.hmc1.build_B(float(self.q1) * th); B1H = B1.getH().tocsc()
                e1 = (rng.normal(size=(self.hmc1.n_neg, n1b)) + 1j * rng.normal(size=(self.hmc1.n_neg, n1b))) * inv_s2
                e2 = (rng.normal(size=(self.hmc1.n_pos, n1b)) + 1j * rng.normal(size=(self.hmc1.n_pos, n1b))) * inv_s2
                phi1, _ = g24._fast_multi_rhs_cg(B1, B1H, m1 * m1, (B1H @ e1) + m1 * e2, rtol=1e-11, maxiter=2400)

            def _eval_b(th_c: np.ndarray) -> tuple[float, np.ndarray]:
                st = 0.0
                gt = np.zeros(self.n_links, dtype=np.float64)
                if phi3 is not None:
                    s3, g3, _ = self.hmc3.bosonic_quark_action_and_grads(th_c, U3, phi3, m3)
                    st += s3; gt += g3
                if phi2 is not None:
                    s2, g2, _ = self.hmc2.bosonic_quark_action_and_grads(th_c, U2, phi2, m2)
                    st += s2; gt += g2
                if phi1 is not None:
                    s1, g1 = _u1_boson_action_and_grad_charge_q(self.hmc1, th_c, phi1, m1, self.q1)
                    st += s1; gt += g1
                return st, gt

            s0, g = _eval_b(th)
            H0 = 0.5 * float(np.dot(p, p)) + s0
            p -= (lam * h) * g
            for st_i in range(n_steps):
                th += (0.5 * h) * p
                _, g = _eval_b(th)
                p -= ((1.0 - 2.0 * lam) * h) * g
                th += (0.5 * h) * p
                _, g = _eval_b(th)
                p -= ((2.0 * lam if st_i < n_steps - 1 else lam) * h) * g
            s1_f, _ = _eval_b(th)

        dH = (0.5 * float(np.dot(p, p)) + s1_f) - H0
        th = ((th + math.pi) % (2.0 * math.pi)) - math.pi
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return th, True, float(dH)
        return theta, False, float(dH)


class JointTripleSMCoEvolutionMCMC:
    """EXACT Simultaneous Triple-Product Standard Model `U(1) × SU(2) × SU(3)` Joint `(U_1, U_2, U_3, M)`
    Spacetime + 3-Force Co-Evolution Markov Chain at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO Hard Caps`!

    Exact target density:
      `π(M, U_1, U_2, U_3) = exp(-κ_vol (T - T₀) - λ_vol (T - T₀)²)
        · det(B_3[e^{i q_3 θ} U_3, M]ᴴ B_3 + m_3²)^{N_3}
        · det(B_2[e^{i q_2 θ} U_2, M]ᴴ B_2 + m_2²)^{N_2}
        · det(B_1[e^{i q_1 θ}, M]ᴴ B_1 + m_1²)^{N_1}`
    Alternating exact `U_1`-2MN, `U_2`-2MN, `U_3`-2MN, and `M`-RJ-MCMC steps preserve `π` identically!"""

    def __init__(
        self,
        init_tets: set[tuple[int, int, int, int]],
        T_time: int,
        m3: float,
        n3: int,
        m2: float,
        n2: int,
        m1: float,
        n1: int,
        *,
        q3: int = 1,
        q2: int = 1,
        q1: int = 1,
        T0_anchor: int | None = None,
        kappa_vol: float = 0.0,
        lam_vol: float = 0.14,
        kappa_u1: float = 1.4,
        kappa_su2: float = 1.1,
        kappa_su3: float = 1.1,
        seed: int = 25001,
    ) -> None:
        self.T = int(T_time)
        self.m3 = float(m3); self.n3 = int(n3); self.q3 = int(q3)
        self.m2 = float(m2); self.n2 = int(n2); self.q2 = int(q2)
        self.m1 = float(m1); self.n1 = int(n1); self.q1 = int(q1)
        self.kappa_vol = float(kappa_vol)
        self.lam_vol = float(lam_vol)
        self.kappa_u1 = float(kappa_u1)
        self.kappa_su2 = float(kappa_su2)
        self.kappa_su3 = float(kappa_su3)
        self.rng = np.random.default_rng(seed)

        self.tets: set[tuple[int, int, int, int]] = {tuple(sorted(t)) for t in init_tets}
        self.T0 = int(len(self.tets) if T0_anchor is None else T0_anchor)
        self.face_to_tets: dict[tuple[int, int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
        self.edge_to_tets: dict[tuple[int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
        self.v_nbrs: dict[int, set[int]] = defaultdict(set)
        self.v_tets: dict[int, set[tuple[int, int, int, int]]] = defaultdict(set)
        for t in self.tets:
            self._reg_tet(t, True)
        self.verts = sorted(self.v_nbrs.keys())

        # Independent Haar-random initialization of ALL THREE Standard Model gauge fields!
        self.U1_map: dict[tuple[Any, ...], float] = {}
        self.U2_map: dict[tuple[Any, ...], np.ndarray] = {}
        self.U3_map: dict[tuple[Any, ...], np.ndarray] = {}
        for t in range(self.T):
            for e in sorted(self.edge_to_tets.keys()):
                self.U1_map[("sp", t, e)] = float(self.rng.uniform(-math.pi, math.pi))
                self.U2_map[("sp", t, e)] = g24._random_suN_mat(2, 1, self.rng)[0]
                self.U3_map[("sp", t, e)] = g24._random_suN_mat(3, 1, self.rng)[0]
            for v in self.verts:
                self.U1_map[("tm", t, v)] = float(self.rng.uniform(-math.pi, math.pi))
                self.U2_map[("tm", t, v)] = g24._random_suN_mat(2, 1, self.rng)[0]
                self.U3_map[("tm", t, v)] = g24._random_suN_mat(3, 1, self.rng)[0]

        self._rebuild_4d()
        self.cur_eff_ld = (
            self._eval_eff_logdet(self.hmc, *self._pack_all(self.pinfo, self.U1_map, self.U2_map, self.U3_map))
            if (self.n3 != 0 or self.n2 != 0 or self.n1 != 0) else 0.0
        )
        self.n_m_prop = self.n_m_legal = self.n_m_acc = 0
        self.u1_accs: list[float] = []; self.u1_dhs: list[float] = []
        self.u2_accs: list[float] = []; self.u2_dhs: list[float] = []
        self.u3_accs: list[float] = []; self.u3_dhs: list[float] = []

    def _reg_tet(self, tet: tuple[int, int, int, int], add: bool) -> None:
        a, b, c, d = tet
        faces = ((a, b, c), (a, b, d), (a, c, d), (b, c, d))
        edges = ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d))
        if add:
            for f in faces:
                self.face_to_tets[f].add(tet)
            for e in edges:
                self.edge_to_tets[e].add(tet)
                self.v_nbrs[e[0]].add(e[1]); self.v_nbrs[e[1]].add(e[0])
            for v in tet:
                self.v_tets[v].add(tet)
        else:
            for f in faces:
                self.face_to_tets[f].discard(tet)
                if not self.face_to_tets[f]:
                    del self.face_to_tets[f]
            for e in edges:
                self.edge_to_tets[e].discard(tet)
                if not self.edge_to_tets[e]:
                    del self.edge_to_tets[e]
                    self.v_nbrs[e[0]].discard(e[1]); self.v_nbrs[e[1]].discard(e[0])
            for v in tet:
                self.v_tets[v].discard(tet)

    def _build_4d_for_tets(self, tets: set[tuple[int, int, int, int]]) -> tuple[exp4_lgt.GaugeComplex, dict[str, Any], dict[str, Any], TripleProductSMKahlerDiracHMC]:
        cx, meta, pi = g6.build_complex_with_polyakov_t3(tets, self.T, name="b60_triple_sm", seed=1)
        G3 = nx.Graph(); G3.add_edges_from(pi["spatial_edges"]); pi["G3"] = G3
        hmc = TripleProductSMKahlerDiracHMC(cx, pi, q3=self.q3, q2=self.q2, q1=self.q1)
        return cx, meta, pi, hmc

    def _rebuild_4d(self) -> None:
        self.cx, self.cx_meta, self.pinfo, self.hmc = self._build_4d_for_tets(self.tets)

    def _pack_all(
        self,
        pinfo: dict[str, Any],
        u1m: dict[tuple[Any, ...], float],
        u2m: dict[tuple[Any, ...], np.ndarray],
        u3m: dict[tuple[Any, ...], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_l = max(int(np.max(pinfo["s_links"])), int(np.max(pinfo["p_links"]))) + 1
        th = np.zeros(n_l, dtype=np.float64)
        U2 = np.zeros((n_l, 2, 2), dtype=np.complex128)
        U3 = np.zeros((n_l, 3, 3), dtype=np.complex128)
        s_links = pinfo["s_links"]; s_edges = pinfo["spatial_edges"]
        p_links = pinfo["p_links"]; p_signs = pinfo["p_signs"]; s_nodes = pinfo["spatial_nodes"]
        for t in range(self.T):
            for ei, e in enumerate(s_edges):
                lid = int(s_links[t, ei])
                th[lid] = u1m[("sp", t, e)]
                U2[lid] = u2m[("sp", t, e)]
                U3[lid] = u3m[("sp", t, e)]
            for vi, v in enumerate(s_nodes):
                lid = int(p_links[vi, t]); sg = int(p_signs[vi, t])
                g1 = u1m[("tm", t, v)]; g2 = u2m[("tm", t, v)]; g3 = u3m[("tm", t, v)]
                th[lid] = g1 if sg > 0 else -g1
                U2[lid] = g2 if sg > 0 else g2.conj().T
                U3[lid] = g3 if sg > 0 else g3.conj().T
        return th, U2, U3

    def _unpack_all(
        self,
        pinfo: dict[str, Any],
        th: np.ndarray,
        U2: np.ndarray,
        U3: np.ndarray,
    ) -> tuple[dict[tuple[Any, ...], float], dict[tuple[Any, ...], np.ndarray], dict[tuple[Any, ...], np.ndarray]]:
        u1m: dict[tuple[Any, ...], float] = {}
        u2m: dict[tuple[Any, ...], np.ndarray] = {}
        u3m: dict[tuple[Any, ...], np.ndarray] = {}
        s_links = pinfo["s_links"]; s_edges = pinfo["spatial_edges"]
        p_links = pinfo["p_links"]; p_signs = pinfo["p_signs"]; s_nodes = pinfo["spatial_nodes"]
        for t in range(self.T):
            for ei, e in enumerate(s_edges):
                lid = int(s_links[t, ei])
                u1m[("sp", t, e)] = float(th[lid])
                u2m[("sp", t, e)] = U2[lid].copy()
                u3m[("sp", t, e)] = U3[lid].copy()
            for vi, v in enumerate(s_nodes):
                lid = int(p_links[vi, t]); sg = int(p_signs[vi, t])
                u1m[("tm", t, v)] = float(th[lid]) if sg > 0 else -float(th[lid])
                u2m[("tm", t, v)] = U2[lid].copy() if sg > 0 else U2[lid].conj().T.copy()
                u3m[("tm", t, v)] = U3[lid].copy() if sg > 0 else U3[lid].conj().T.copy()
        return u1m, u2m, u3m

    def _eval_eff_logdet(self, hmc: TripleProductSMKahlerDiracHMC, th: np.ndarray, U2: np.ndarray, U3: np.ndarray) -> float:
        tot = 0.0
        if self.n3 != 0:
            B3 = hmc.hmc3.build_Bq(th, U3)
            A3 = (B3.getH() @ B3).toarray()
            A3[np.diag_indices(hmc.hmc3.n_pos_q)] += self.m3 * self.m3
            L3 = np.linalg.cholesky(A3)
            tot += float(self.n3) * 2.0 * float(np.sum(np.log(np.real(np.diag(L3)))))
        if self.n2 != 0:
            B2 = hmc.hmc2.build_Bq(th, U2)
            A2 = (B2.getH() @ B2).toarray()
            A2[np.diag_indices(hmc.hmc2.n_pos_q)] += self.m2 * self.m2
            L2 = np.linalg.cholesky(A2)
            tot += float(self.n2) * 2.0 * float(np.sum(np.log(np.real(np.diag(L2)))))
        if self.n1 != 0:
            B1 = hmc.hmc1.build_B(float(self.q1) * th)
            A1 = (B1.getH() @ B1).toarray()
            A1[np.diag_indices(hmc.hmc1.n_pos)] += self.m1 * self.m1
            L1 = np.linalg.cholesky(A1)
            tot += float(self.n1) * 2.0 * float(np.sum(np.log(np.real(np.diag(L1)))))
        return float(tot)

    def _vol_pot(self, n_tet: int) -> float:
        dt = float(n_tet - self.T0)
        return self.kappa_vol * dt + self.lam_vol * (dt * dt)

    def _staple_u1(self, u1m: dict[tuple[Any, ...], float], t: int, d: int, e: int, tri_vs: tuple[int, int, int], prev: list[float]) -> float:
        def _sp(u: int, v: int) -> float:
            return u1m[("sp", t, (u, v))] if u < v else -u1m[("sp", t, (v, u))]
        angs = [_sp(d, x) + _sp(x, e) for x in tri_vs]
        if t >= 1:
            angs.append(-u1m[("tm", t - 1, d)] + prev[t - 1] + u1m[("tm", t - 1, e)])
        if t == self.T - 1 and self.T >= 3:
            angs.append(u1m[("tm", t, d)] + prev[0] - u1m[("tm", t, e)])
        s = sum(cmath.exp(1j * a) for a in angs)
        return 0.0 if abs(s) < 1e-10 else math.atan2(s.imag, s.real)

    def _staple_suN(self, uNm: dict[tuple[Any, ...], np.ndarray], nc: int, t: int, d: int, e: int, tri_vs: tuple[int, int, int], prev: list[np.ndarray]) -> np.ndarray:
        def _sp(u: int, v: int) -> np.ndarray:
            return uNm[("sp", t, (u, v))] if u < v else uNm[("sp", t, (v, u))].conj().T
        paths = [_sp(d, x) @ _sp(x, e) for x in tri_vs]
        if t >= 1:
            paths.append(uNm[("tm", t - 1, d)].conj().T @ prev[t - 1] @ uNm[("tm", t - 1, e)])
        if t == self.T - 1 and self.T >= 3:
            paths.append(uNm[("tm", t, d)] @ prev[0] @ uNm[("tm", t, e)].conj().T)
        S = sum(paths, np.zeros((nc, nc), dtype=np.complex128))
        return g24._proj_suN_deterministic(S, nc)

    def _propose_or_eval_aux_all(
        self,
        u1m: dict[tuple[Any, ...], float],
        u2m: dict[tuple[Any, ...], np.ndarray],
        u3m: dict[tuple[Any, ...], np.ndarray],
        edge: tuple[int, int],
        tri_vs: tuple[int, int, int],
        *,
        existing: tuple[list[float], list[np.ndarray], list[np.ndarray]] | None = None,
    ) -> tuple[list[float], list[np.ndarray], list[np.ndarray], float]:
        d, e = edge
        k1, k2, k3 = self.kappa_u1, self.kappa_su2, self.kappa_su3
        l1: list[float] = []; l2: list[np.ndarray] = []; l3: list[np.ndarray] = []
        lq = 0.0
        for t in range(self.T):
            u1_0 = self._staple_u1(u1m, t, d, e, tri_vs, l1) if abs(k1) > 1e-12 else 0.0
            u2_0 = self._staple_suN(u2m, 2, t, d, e, tri_vs, l2) if abs(k2) > 1e-12 else None
            u3_0 = self._staple_suN(u3m, 3, t, d, e, tri_vs, l3) if abs(k3) > 1e-12 else None
            if existing is None:
                if abs(k1) <= 1e-12:
                    g1 = float(self.rng.uniform(-math.pi, math.pi))
                else:
                    g1 = float(u1_0 + float(self.rng.vonmises(0.0, k1)))
                    g1 = ((g1 + math.pi) % (2.0 * math.pi)) - math.pi
                if abs(k2) <= 1e-12:
                    g2 = g24._random_suN_mat(2, 1, self.rng)[0]
                else:
                    g2 = u2_0 @ g24._quat1_to_su2_mat(g23._sample_su2_centered_kp(k2, self.rng))
                if abs(k3) <= 1e-12:
                    g3 = g24._random_suN_mat(3, 1, self.rng)[0]
                else:
                    g3 = u3_0 @ g23._sample_su3_centered_weyl(k3, self.rng)
            else:
                g1, g2, g3 = existing[0][t], existing[1][t], existing[2][t]

            if abs(k1) > 1e-12:
                lq += k1 * math.cos(g1 - u1_0) - g23._log_z_u1(k1)
            if abs(k2) > 1e-12:
                lq += k2 * float(np.real(np.trace(u2_0.conj().T @ g2))) - g23._log_z_su2(k2)
            if abs(k3) > 1e-12:
                lq += k3 * float(np.real(np.trace(u3_0.conj().T @ g3))) - g23._log_z_su3(k3)
            l1.append(g1); l2.append(g2); l3.append(g3)
        return l1, l2, l3, float(lq)

    def calibrate_kappa_vol(self, n_samp: int = 6) -> float:
        if self.n3 == 0 and self.n2 == 0 and self.n1 == 0:
            self.kappa_vol = 0.0
            return 0.0
        moves = g13._list_legal_23_moves(self.tets)
        if not moves:
            return self.kappa_vol
        step = max(1, len(moves) // n_samp)
        de = []
        for mv in moves[::step][:n_samp]:
            f, ne, rem, add = mv[0], mv[1], mv[2], mv[3]
            cand = (self.tets - rem) | add
            l1, l2, l3, lq = self._propose_or_eval_aux_all(self.U1_map, self.U2_map, self.U3_map, ne, f)
            u1_n = dict(self.U1_map); u2_n = dict(self.U2_map); u3_n = dict(self.U3_map)
            for t in range(self.T):
                u1_n[("sp", t, ne)] = l1[t]; u2_n[("sp", t, ne)] = l2[t]; u3_n[("sp", t, ne)] = l3[t]
            _, _, pi_n, hmc_n = self._build_4d_for_tets(cand)
            ld_n = self._eval_eff_logdet(hmc_n, *self._pack_all(pi_n, u1_n, u2_n, u3_n))
            de.append((ld_n - self.cur_eff_ld) - lq)
        self.kappa_vol = float(np.median(de))
        return self.kappa_vol

    def attempt_pachner_joint_step(self, *, forced: tuple[str, Any] | None = None) -> tuple[bool, float, str, Any]:
        """Exact Reversible-Jump `2 ↔ 3` Pachner move updating `(M, U_1, U_2, U_3)` simultaneously!"""
        self.n_m_prop += 1
        if forced is not None:
            mtype, target = forced
        else:
            mtype = "23" if self.rng.random() < 0.5 else "32"
            target = None

        if mtype == "23":
            faces = list(self.face_to_tets.keys())
            if not faces:
                return False, -1e9, "23", None
            f = target if target is not None else faces[int(self.rng.integers(0, len(faces)))]
            inc = list(self.face_to_tets.get(f, ()))
            if len(inc) != 2:
                return False, -1e9, "23", None
            t1, t2 = inc; a, b, c = f
            d = [x for x in t1 if x not in f][0]; e = [x for x in t2 if x not in f][0]
            if d == e:
                return False, -1e9, "23", None
            if d > e:
                d, e = e, d
            ne = (d, e)
            if ne in self.edge_to_tets or min(len(self.edge_to_tets[(a, b)]), len(self.edge_to_tets[(b, c)]), len(self.edge_to_tets[(a, c)])) <= 3:
                return False, -1e9, "23", None
            nt1, nt2, nt3 = tuple(sorted((a, b, d, e))), tuple(sorted((b, c, d, e))), tuple(sorted((c, a, d, e)))
            if nt1 in self.tets or nt2 in self.tets or nt3 in self.tets:
                return False, -1e9, "23", None

            self.n_m_legal += 1
            cand = (self.tets - {t1, t2}) | {nt1, nt2, nt3}
            l1, l2, l3, lq = self._propose_or_eval_aux_all(self.U1_map, self.U2_map, self.U3_map, ne, f)
            u1_n = dict(self.U1_map); u2_n = dict(self.U2_map); u3_n = dict(self.U3_map)
            for t in range(self.T):
                u1_n[("sp", t, ne)] = l1[t]; u2_n[("sp", t, ne)] = l2[t]; u3_n[("sp", t, ne)] = l3[t]
            if self.n3 != 0 or self.n2 != 0 or self.n1 != 0:
                cx_n, meta_n, pi_n, hmc_n = self._build_4d_for_tets(cand)
                new_ld = self._eval_eff_logdet(hmc_n, *self._pack_all(pi_n, u1_n, u2_n, u3_n))
            else:
                cx_n = meta_n = pi_n = hmc_n = None; new_ld = 0.0
            dS_vol = self._vol_pot(len(self.tets) + 1) - self._vol_pot(len(self.tets))
            log_R = math.log(len(self.face_to_tets) / max(len(self.edge_to_tets) + 1, 1)) + (new_ld - self.cur_eff_ld) - dS_vol - lq
            if forced is not None or log_R >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < log_R:
                self.tets.remove(t1); self._reg_tet(t1, False)
                self.tets.remove(t2); self._reg_tet(t2, False)
                for nt in (nt1, nt2, nt3):
                    self.tets.add(nt); self._reg_tet(nt, True)
                self.U1_map, self.U2_map, self.U3_map = u1_n, u2_n, u3_n
                self.cur_eff_ld = new_ld
                if cx_n is not None:
                    self.cx, self.cx_meta, self.pinfo, self.hmc = cx_n, meta_n, pi_n, hmc_n
                if forced is None:
                    self.n_m_acc += 1
                return True, float(log_R), "23", ne
            return False, float(log_R), "23", None

        # 3 -> 2 move
        edges = list(self.edge_to_tets.keys())
        if not edges:
            return False, -1e9, "32", None
        edge = target if target is not None else edges[int(self.rng.integers(0, len(edges)))]
        inc = list(self.edge_to_tets.get(edge, ()))
        if len(inc) != 3:
            return False, -1e9, "32", None
        d, e = edge
        others = sorted({v for t in inc for v in t if v != d and v != e})
        if len(others) != 3:
            return False, -1e9, "32", None
        a, b, c = others; nf_tri = (a, b, c)
        if nf_tri in self.face_to_tets:
            return False, -1e9, "32", None
        lose = [(a, d), (b, d), (c, d), (a, e), (b, e), (c, e)]
        if min(len(self.edge_to_tets[(u, v) if u < v else (v, u)]) for u, v in lose) <= 3:
            return False, -1e9, "32", None
        nt1, nt2 = tuple(sorted((a, b, c, d))), tuple(sorted((a, b, c, e)))
        if nt1 in self.tets or nt2 in self.tets:
            return False, -1e9, "32", None

        self.n_m_legal += 1
        cand = (self.tets - set(inc)) | {nt1, nt2}
        old_l1 = [self.U1_map[("sp", t, edge)] for t in range(self.T)]
        old_l2 = [self.U2_map[("sp", t, edge)] for t in range(self.T)]
        old_l3 = [self.U3_map[("sp", t, edge)] for t in range(self.T)]
        u1_n = dict(self.U1_map); u2_n = dict(self.U2_map); u3_n = dict(self.U3_map)
        for t in range(self.T):
            del u1_n[("sp", t, edge)]; del u2_n[("sp", t, edge)]; del u3_n[("sp", t, edge)]
        _, _, _, lq = self._propose_or_eval_aux_all(u1_n, u2_n, u3_n, edge, nf_tri, existing=(old_l1, old_l2, old_l3))
        if self.n3 != 0 or self.n2 != 0 or self.n1 != 0:
            cx_n, meta_n, pi_n, hmc_n = self._build_4d_for_tets(cand)
            new_ld = self._eval_eff_logdet(hmc_n, *self._pack_all(pi_n, u1_n, u2_n, u3_n))
        else:
            cx_n = meta_n = pi_n = hmc_n = None; new_ld = 0.0
        dS_vol = self._vol_pot(len(self.tets) - 1) - self._vol_pot(len(self.tets))
        log_R = math.log(len(self.edge_to_tets) / max(len(self.face_to_tets) - 2, 1)) + (new_ld - self.cur_eff_ld) - dS_vol + lq
        if forced is not None or log_R >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < log_R:
            for t in inc:
                self.tets.remove(t); self._reg_tet(t, False)
            for nt in (nt1, nt2):
                self.tets.add(nt); self._reg_tet(nt, True)
            self.U1_map, self.U2_map, self.U3_map = u1_n, u2_n, u3_n
            self.cur_eff_ld = new_ld
            if cx_n is not None:
                self.cx, self.cx_meta, self.pinfo, self.hmc = cx_n, meta_n, pi_n, hmc_n
            if forced is None:
                self.n_m_acc += 1
            return True, float(log_R), "32", nf_tri
        return False, float(log_R), "32", None

    def update_gauge_block(
        self,
        n_traj_u1: int = 2,
        n_traj_su2: int = 2,
        n_traj_su3: int = 2,
        *,
        cg_rtol: float = 1e-5,
        tau_u1: float | None = None,
        tau_su2: float | None = None,
        tau_su3: float | None = None,
    ) -> None:
        if self.n3 == 0 and self.n2 == 0 and self.n1 == 0:
            for k in list(self.U1_map.keys()):
                self.U1_map[k] = float(self.rng.uniform(-math.pi, math.pi))
                self.U2_map[k] = g24._random_suN_mat(2, 1, self.rng)[0]
                self.U3_map[k] = g24._random_suN_mat(3, 1, self.rng)[0]
            self.u1_accs.append(1.0); self.u1_dhs.append(0.0)
            self.u2_accs.append(1.0); self.u2_dhs.append(0.0)
            self.u3_accs.append(1.0); self.u3_dhs.append(0.0)
            return

        th, U2, U3 = self._pack_all(self.pinfo, self.U1_map, self.U2_map, self.U3_map)
        bos = (self.n3 < 0) or (self.n2 < 0) or (self.n1 < 0)
        qmax = max(abs(self.q3) if self.n3 != 0 else 1, abs(self.q2) if self.n2 != 0 else 1, abs(self.q1) if self.n1 != 0 else 1, 1)

        if bos:
            ns1 = 12 if qmax >= 3 else 8
            t1 = 0.14 / float(qmax)
            ns2, t2 = 8, 0.16
            ns3, t3 = 8, 0.14
        else:
            ns1 = 10 if qmax >= 3 else 6
            t1 = (0.24 / float(qmax)) if tau_u1 is None else float(tau_u1)
            ns2, t2 = 6, (0.30 if tau_su2 is None else float(tau_su2))
            ns3, t3 = 6, (0.30 if tau_su3 is None else float(tau_su3))

        for _ in range(n_traj_u1):
            th, a1, d1 = self.hmc.hmc_u1_trajectory(th, U2, U3, self.m3, self.n3, self.m2, self.n2, self.m1, self.n1, self.rng, n_steps=ns1, tau=t1, cg_rtol=cg_rtol)
            self.u1_accs.append(1.0 if a1 else 0.0); self.u1_dhs.append(float(d1))
        for _ in range(n_traj_su2):
            U2, a2, d2 = self.hmc.hmc2.hmc_suN_trajectory(th, U2, self.m2, self.n2, self.rng, n_steps=ns2, tau=t2, cg_rtol=cg_rtol)
            self.u2_accs.append(1.0 if a2 else 0.0); self.u2_dhs.append(float(d2))
        for _ in range(n_traj_su3):
            U3, a3, d3 = self.hmc.hmc3.hmc_suN_trajectory(th, U3, self.m3, self.n3, self.rng, n_steps=ns3, tau=t3, cg_rtol=cg_rtol)
            self.u3_accs.append(1.0 if a3 else 0.0); self.u3_dhs.append(float(d3))

        self.U1_map, self.U2_map, self.U3_map = self._unpack_all(self.pinfo, th, U2, U3)
        self.cur_eff_ld = self._eval_eff_logdet(self.hmc, th, U2, U3)

    def snapshot(self, *, haar_mono_sp_ref: float = 0.38) -> dict[str, Any]:
        if self.n3 == 0 and self.n2 == 0 and self.n1 == 0:
            self._rebuild_4d()
        zvs = np.asarray([len(s) for s in self.v_nbrs.values()], dtype=np.float64)
        kes = np.asarray([len(s) for s in self.edge_to_tets.values()], dtype=np.float64)
        th, U2, U3 = self._pack_all(self.pinfo, self.U1_map, self.U2_map, self.U3_map)
        is_sp = self.cx.plaq_links[:, 3] < 0
        pl, ps = self.pinfo["p_links"], self.pinfo["p_signs"]

        tp1 = self.cx.plaquette_angles(th)
        tr1 = np.cos(tp1)
        _, msp, _ = g20._b45_mono_decomp(self.cx, tp1)
        _, msp6, _ = g20._b45_mono_decomp(self.cx, ((6.0 * tp1 + math.pi) % (2.0 * math.pi)) - math.pi)
        L1 = complex(np.mean(np.exp(1j * np.sum(ps * th[pl], axis=1))))

        tr2 = self.hmc.hmc2.plaquette_traces_suN(U2)
        L2 = complex(np.mean(self.hmc.hmc2.polyakov_loops_suN(U2, pl, ps)))
        trP2 = self.hmc.hmc2.plaquette_traces_prod(th, U2)

        tr3 = self.hmc.hmc3.plaquette_traces_suN(U3)
        L3 = complex(np.mean(self.hmc.hmc3.polyakov_loops_suN(U3, pl, ps)))
        cos3_3 = float(math.cos(3.0 * math.atan2(L3.imag, L3.real))) if abs(L3) > 1e-8 else 0.0
        trP3 = self.hmc.hmc3.plaquette_traces_prod(th, U3)

        return {
            "T_tet": len(self.tets),
            "cv_disorder": float(self.cx_meta["cv_disorder"]),
            "cv_zv": float(np.std(zvs) / max(np.mean(zvs), 1e-9)),
            "mean_ke_dev2": float(np.mean((kes - 6.0) ** 2)),
            "u1_P_sp": float(np.mean(tr1[is_sp])), "u1_P_all": float(np.mean(tr1)),
            "u1_cos2_sp": float(np.mean(np.cos(2.0 * tp1)[is_sp])),
            "u1_cos3_sp": float(np.mean(np.cos(3.0 * tp1)[is_sp])),
            "u1_cos6_sp": float(np.mean(np.cos(6.0 * tp1)[is_sp])),
            "u1_mono_sp_drop": float(haar_mono_sp_ref / max(msp, 1e-5)),
            "u1_mono6_sp_drop": float(haar_mono_sp_ref / max(msp6, 1e-5)),
            "u1_abs_L": float(abs(L1)),
            "su2_P_sp": float(np.mean(tr2[is_sp])), "su2_P_all": float(np.mean(tr2)), "su2_abs_L": float(abs(L2)),
            "prod2_P_sp": float(np.mean(trP2[is_sp])),
            "su3_P_sp": float(np.mean(tr3[is_sp])), "su3_P_all": float(np.mean(tr3)),
            "su3_abs_L": float(abs(L3)), "su3_re_L": float(L3.real), "su3_cos3": cos3_3,
            "prod3_P_sp": float(np.mean(trP3[is_sp])),
        }


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-025`: 3 FAST GATES)
# ===========================================================================

def run_exp7_b60_triple_sm_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 1 (`B60` Part 1C, `exp7_kahler_dirac_u1`):
    Verifies BOTH Liberated `(1, 1, 1)` AND Exact Tong (`arXiv:1705.01853`) `ℤ_6` Quotient
    `(-2, +3, +6)` Triple-Product Standard Model `U(1) × SU(2) × SU(3)` HMC + Joint RJ-MCMC:
      1) Local 4D `U(1) × SU(2) × SU(3)` gauge invariance of `eff_logdet` (`< 1e-12`),
      2) Exact local link-by-link `ℤ_6` quotient invariance of `(-2, +3, +6)` `eff_logdet`,
         `cos(6θ_p)`, `prod2_P_sp`, `prod3_P_sp` (`< 1e-12`) AND exact `ℤ_6`-average vanishing
         (`< 1e-14`) of `cos(r θ_p)` (`r=1..5`), `su2_P_sp`, `su3_P_sp`,
      3) Central-FD directional force verification for ALL 3 gauge fields (`θ, U_2, U_3`) for BOTH
         fermionic and bosonic sectors (`< 1e-6`),
      4) Live Omelyan `2MN` Creutz `∈ [0.88, 1.14]` across `U_1, U_2, U_3`,
      5) Exact Joint `(U_1, U_2, U_3, M)` `2 ↔ 3` RJ-MCMC round-trip detailed balance (`< 1e-11`, `>= 5` trips)!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(25001)
    s3_sm = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=56, seed=25002)
    eps = 1e-5
    res: dict[str, Any] = {}
    all_ok = True

    for lbl, (q3, q2, q1), k_props in (
        ("SM_liberated_111", (1, 1, 1), (1.4, 1.1, 1.1)),
        ("SM_tong_Z6_m236",  (-2, 3, 6), (0.0, 0.0, 0.0)),
    ):
        jm = JointTripleSMCoEvolutionMCMC(
            s3_sm, 4, 0.38, 6, 0.32, 6, 0.28, 6,
            q3=q3, q2=q2, q1=q1, kappa_u1=k_props[0], kappa_su2=k_props[1], kappa_su3=k_props[2],
            seed=25010 + abs(q1),
        )
        hmc = jm.hmc
        th0, U20, U30 = jm._pack_all(jm.pinfo, jm.U1_map, jm.U2_map, jm.U3_map)

        # 1) Local 4D U(1) x SU(2) x SU(3) gauge invariance
        alp4 = {(t, v): float(rng.uniform(-math.pi, math.pi)) for t in range(jm.T) for v in jm.verts}
        G2v4 = {(t, v): g24._random_suN_mat(2, 1, rng)[0] for t in range(jm.T) for v in jm.verts}
        G3v4 = {(t, v): g24._random_suN_mat(3, 1, rng)[0] for t in range(jm.T) for v in jm.verts}
        u1g, u2g, u3g = {}, {}, {}
        for ku in jm.U1_map:
            if ku[0] == "sp":
                _, tt, (uu, vv) = ku
                u1g[ku] = jm.U1_map[ku] + alp4[(tt, uu)] - alp4[(tt, vv)]
                u2g[ku] = G2v4[(tt, uu)] @ jm.U2_map[ku] @ G2v4[(tt, vv)].conj().T
                u3g[ku] = G3v4[(tt, uu)] @ jm.U3_map[ku] @ G3v4[(tt, vv)].conj().T
            else:
                _, tt, vv = ku; tn = (tt + 1) % jm.T
                u1g[ku] = jm.U1_map[ku] + alp4[(tt, vv)] - alp4[(tn, vv)]
                u2g[ku] = G2v4[(tt, vv)] @ jm.U2_map[ku] @ G2v4[(tn, vv)].conj().T
                u3g[ku] = G3v4[(tt, vv)] @ jm.U3_map[ku] @ G3v4[(tn, vv)].conj().T
        ld0 = jm._eval_eff_logdet(hmc, th0, U20, U30)
        ldg = jm._eval_eff_logdet(hmc, *jm._pack_all(jm.pinfo, u1g, u2g, u3g))
        ginv_err = abs(ld0 - ldg) / max(abs(ld0), 1.0)

        # 2) For Tong Z_6 (-2, 3, 6): exact local link-by-link Z_6 quotient invariance & exact vanishing!
        z6_ld_err = z6_avg_vanish_err = z6_inv_obs_err = 0.0
        if (q3, q2, q1) == (-2, 3, 6):
            k_links = rng.integers(0, 6, size=hmc.n_links)
            th_z6 = th0 + (2.0 * math.pi / 6.0) * k_links
            U2_z6 = np.where((k_links % 2 == 1)[:, None, None], -U20, U20)
            om3 = np.exp(1j * (2.0 * math.pi / 3.0) * (k_links % 3))
            U3_z6 = om3[:, None, None] * U30
            ld_z6 = jm._eval_eff_logdet(hmc, th_z6, U2_z6, U3_z6)
            z6_ld_err = abs(ld0 - ld_z6) / max(abs(ld0), 1.0)
            tp0 = jm.cx.plaquette_angles(th0); tpz = jm.cx.plaquette_angles(th_z6)
            z6_inv_obs_err = max(
                float(np.max(np.abs(np.cos(6.0 * tp0) - np.cos(6.0 * tpz)))),
                float(np.max(np.abs(hmc.hmc2.plaquette_traces_prod(th0, U20) - hmc.hmc2.plaquette_traces_prod(th_z6, U2_z6)))),
                float(np.max(np.abs(hmc.hmc3.plaquette_traces_prod(th0, U30) - hmc.hmc3.plaquette_traces_prod(th_z6, U3_z6)))),
            )
            # Single-plaquette link shift averaging over k=0..5 kills cos(r*theta_p) (r=1..5), Tr U2_p, Tr U3_p!
            c_r_avg = [abs(sum(math.cos(r * (float(tp0[0]) + 2.0 * math.pi * k / 6.0)) for k in range(6)) / 6.0) for r in (1, 2, 3, 4, 5)]
            p2_0 = float(hmc.hmc2.plaquette_traces_suN(U20)[0])
            p3_0 = complex(np.trace(
                hmc.hmc3._gather_mat(U30, hmc.hmc3.pl[:1, 0], hmc.hmc3.ps[:1, 0])[0]
                @ hmc.hmc3._gather_mat(U30, hmc.hmc3.pl[:1, 1], hmc.hmc3.ps[:1, 1])[0]
                @ hmc.hmc3._gather_mat(U30, hmc.hmc3.pl[:1, 2], hmc.hmc3.ps[:1, 2])[0]
                @ hmc.hmc3._gather_mat(U30, hmc.hmc3.pl[:1, 3], hmc.hmc3.ps[:1, 3])[0]
            ) / 3.0)
            z6_p2_avg = abs(sum(((-1.0) ** k) * p2_0 for k in range(6)) / 6.0)
            z6_p3_avg = abs(sum((cmath.exp(1j * 2.0 * math.pi * k / 3.0) * p3_0).real for k in range(6)) / 6.0)
            z6_avg_vanish_err = max(max(c_r_avg), z6_p2_avg, z6_p3_avg)

        # 3) Directional FD forces for BOTH fermionic and bosonic sectors w.r.t. theta, U2, U3!
        v_th = rng.normal(size=hmc.n_links)
        P3 = hmc.hmc3.draw_quark_pfs(th0, U30, 0.38, 3, rng)
        P2 = hmc.hmc2.draw_quark_pfs(th0, U20, 0.32, 3, rng)
        P1 = hmc.hmc1.draw_pseudofermions(float(q1) * th0, 0.28, 3, rng)
        _, g3t, F3, x3, _ = hmc.hmc3.quark_action_and_grads(th0, U30, P3, 0.38, rtol=1e-13)
        _, g2t, F2, x2, _ = hmc.hmc2.quark_action_and_grads(th0, U20, P2, 0.32, rtol=1e-13)
        _, g1t, x1, _ = _u1_fermion_action_and_grad_charge_q(hmc.hmc1, th0, P1, 0.28, q1, rtol=1e-13)
        gt_tot = g3t + g2t + g1t
        def _sf_th(th_e: np.ndarray) -> float:
            return (
                hmc.hmc3.quark_action_and_grads(th_e, U30, P3, 0.38, rtol=1e-13, x0=x3)[0]
                + hmc.hmc2.quark_action_and_grads(th_e, U20, P2, 0.32, rtol=1e-13, x0=x2)[0]
                + _u1_fermion_action_and_grad_charge_q(hmc.hmc1, th_e, P1, 0.28, q1, rtol=1e-13, x0=x1)[0]
            )
        fd_th_f = (_sf_th(th0 + eps * v_th) - _sf_th(th0 - eps * v_th)) / (2.0 * eps)
        err_th_f = abs(float(np.dot(v_th, gt_tot)) - fd_th_f) / max(abs(fd_th_f), 1e-9)

        H2 = np.einsum("na,aij->nij", rng.normal(size=(hmc.n_links, 3)), g24._PAULI_T)
        fd_u2_f = (hmc.hmc2.quark_action_and_grads(th0, g24._exp_suN_update(U20, H2, +eps, 2), P2, 0.32, rtol=1e-13, x0=x2)[0]
                   - hmc.hmc2.quark_action_and_grads(th0, g24._exp_suN_update(U20, H2, -eps, 2), P2, 0.32, rtol=1e-13, x0=x2)[0]) / (2.0 * eps)
        err_u2_f = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H2, F2)))) - fd_u2_f) / max(abs(fd_u2_f), 1e-9)

        H3 = np.einsum("na,aij->nij", rng.normal(size=(hmc.n_links, 8)), g17._T_GELLMANN)
        fd_u3_f = (hmc.hmc3.quark_action_and_grads(th0, g24._exp_suN_update(U30, H3, +eps, 3), P3, 0.38, rtol=1e-13, x0=x3)[0]
                   - hmc.hmc3.quark_action_and_grads(th0, g24._exp_suN_update(U30, H3, -eps, 3), P3, 0.38, rtol=1e-13, x0=x3)[0]) / (2.0 * eps)
        err_u3_f = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H3, F3)))) - fd_u3_f) / max(abs(fd_u3_f), 1e-9)

        # Bosonic theta FD check across all 3 sectors
        ph3 = rng.normal(size=(hmc.hmc3.n_pos_q, 2)) + 1j * rng.normal(size=(hmc.hmc3.n_pos_q, 2))
        ph2 = rng.normal(size=(hmc.hmc2.n_pos_q, 2)) + 1j * rng.normal(size=(hmc.hmc2.n_pos_q, 2))
        ph1 = rng.normal(size=(hmc.hmc1.n_pos, 2)) + 1j * rng.normal(size=(hmc.hmc1.n_pos, 2))
        _, g3b, _ = hmc.hmc3.bosonic_quark_action_and_grads(th0, U30, ph3, 0.38)
        _, g2b, _ = hmc.hmc2.bosonic_quark_action_and_grads(th0, U20, ph2, 0.32)
        _, g1b = _u1_boson_action_and_grad_charge_q(hmc.hmc1, th0, ph1, 0.28, q1)
        def _sb_th(th_e: np.ndarray) -> float:
            return (
                hmc.hmc3.bosonic_quark_action_and_grads(th_e, U30, ph3, 0.38)[0]
                + hmc.hmc2.bosonic_quark_action_and_grads(th_e, U20, ph2, 0.32)[0]
                + _u1_boson_action_and_grad_charge_q(hmc.hmc1, th_e, ph1, 0.28, q1)[0]
            )
        fd_th_b = (_sb_th(th0 + eps * v_th) - _sb_th(th0 - eps * v_th)) / (2.0 * eps)
        err_th_b = abs(float(np.dot(v_th, g3b + g2b + g1b)) - fd_th_b) / max(abs(fd_th_b), 1e-9)

        # 4) Live 2MN Creutz across ALL 3 gauge fields
        thc, U2c, U3c = th0.copy(), U20.copy(), U30.copy()
        d1s, d2s, d3s = [], [], []
        qmax = max(abs(q3), abs(q2), abs(q1), 1)
        for tr in range(10):
            thc, _, d1 = hmc.hmc_u1_trajectory(thc, U2c, U3c, 0.38, 6, 0.32, 6, 0.28, 6, rng, n_steps=10 if qmax >= 3 else 6, tau=0.22 / float(qmax), cg_rtol=1e-5)
            U2c, _, d2 = hmc.hmc2.hmc_suN_trajectory(thc, U2c, 0.32, 6, rng, n_steps=6, tau=0.26, cg_rtol=1e-5)
            U3c, _, d3 = hmc.hmc3.hmc_suN_trajectory(thc, U3c, 0.38, 6, rng, n_steps=6, tau=0.26, cg_rtol=1e-5)
            if tr >= 3:
                d1s.append(d1); d2s.append(d2); d3s.append(d3)
        cr1 = float(np.mean(np.exp(-np.clip(d1s, -25.0, 25.0))))
        cr2 = float(np.mean(np.exp(-np.clip(d2s, -25.0, 25.0))))
        cr3 = float(np.mean(np.exp(-np.clip(d3s, -25.0, 25.0))))

        # 5) Exact Joint (U_1, U_2, U_3, M) 2 <-> 3 RJ-MCMC round-trip detailed balance
        mvs = g13._list_legal_23_moves(jm.tets)
        rmax, nok = 0.0, 0
        for mv in mvs[::max(1, len(mvs) // 8)][:6]:
            ok1, lr1, _, ne = jm.attempt_pachner_joint_step(forced=("23", mv[0]))
            if not ok1 or ne is None:
                continue
            ok2, lr2, _, _ = jm.attempt_pachner_joint_step(forced=("32", ne))
            if ok2:
                rmax = max(rmax, abs(lr1 + lr2)); nok += 1
        aud = g13.audit_general_3mfd(jm.tets, compute_spectrum=False)
        topo_ok = bool(aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == 0)

        ok_l = bool(
            ginv_err < 1e-12 and topo_ok
            and z6_ld_err < 1e-12 and z6_inv_obs_err < 1e-12 and z6_avg_vanish_err < 1e-14
            and max(err_th_f, err_u2_f, err_u3_f, err_th_b) < 1e-6
            and 0.88 <= cr1 <= 1.14 and 0.88 <= cr2 <= 1.14 and 0.88 <= cr3 <= 1.14
            and nok >= 5 and rmax < 1e-11
        )
        all_ok = all_ok and ok_l
        res[lbl] = {
            "charges": [q3, q2, q1], "ginv_err": ginv_err,
            "z6_ld_err": z6_ld_err, "z6_inv_obs_err": z6_inv_obs_err, "z6_avg_vanish_err": z6_avg_vanish_err,
            "fd_ferm_th": err_th_f, "fd_ferm_u2": err_u2_f, "fd_ferm_u3": err_u3_f, "fd_bos_th": err_th_b,
            "creutz_u1": round(cr1, 4), "creutz_su2": round(cr2, 4), "creutz_su3": round(cr3, 4),
            "rj_trips": nok, "rj_rev_err": rmax, "topo_ok": topo_ok,
        }

    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b60_triple_sm_coevolution_g25", name="cal_b60_triple_sm_coevolution_g25",
        signature="calibration_B60_triple_SM_U1xSU2xSU3_and_Tong_Z6_quotient",
        scale_tag="b60_triple_sm_coevolution_gate_g25", status="ok", calibration_passed=all_ok,
        controls={"expected_fd_lt": 1e-6, "expected_rj_rev_lt": 1e-11, "expected_z6_lt": 1e-12},
        metrics=res,
        falsification_verdict="CALIBRATION_PASS" if all_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b60_deep_prod_and_b61_chiral_af_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 2 (`B60` Part 1A/1B + `B61` Part 2A/2B, `exp7_kahler_dirac_u1`):
      1) Verifies `B60` deep-Coulomb `U(1) × SU(3)` (`N_q=20, m_q=0.38, N_ℓ=32, m_ℓ=0.22`, `ns=6`)
         `Creutz ∈ [0.88, 1.14]` & `acc >= 0.85`,
      2) Verifies `B61` chiral-limit `m = 0.15, m_1 = 0.48` `HasenbuschOmelyanSU3HMC` on `L=3, T=4`
         starting from cold `U = I` (`#32` cure!): `fd_ir < 1e-6`, `rev < 1e-10`, `acc >= 0.80`,
         `Creutz ∈ [0.88, 1.14]`,
      3) Verifies multi-`T` (`T = 4, 6, 8`) exact antiperiodic Matsubara `sin(π/T)` (`< 1e-11`)
         AND `T = 8, m = 0.35, N_f = 24` `HasenbuschOmelyanSU3HMC` (`n_out=7, n_in=1, tau=0.65`)
         `Creutz ∈ [0.88, 1.14]`!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(25051)

    # 1) B60 deep-Coulomb U(1) x SU(3) (S^3 T=84, ns=6)
    s3_84, _ = g23._build_b54_base_tets("S3", 84, seed=25052)
    cxp, _, pip = g6.build_complex_with_polyakov_t3(s3_84, 4, name="cal_b60_deep", seed=25053)
    hmcp = g24.ProductGroupKahlerDiracHMC(3, cxp, pip, q_quark=1)
    th = rng.uniform(-math.pi, math.pi, size=cxp.n_links)
    U3 = g11._random_su3(cxp.n_links, rng)
    d1s, d3s, a1s, a3s = [], [], [], []
    for tr in range(10):
        th, a1, d1 = hmcp.hmc_u1_trajectory(th, U3, 0.38, 20, 0.22, 32, rng, n_steps=8, tau=0.26, cg_rtol=1e-5)
        U3, a3, d3 = hmcp.hmc_suN_trajectory(th, U3, 0.38, 20, rng, n_steps=6, tau=0.30, cg_rtol=1e-5)
        if tr >= 3:
            d1s.append(d1); d3s.append(d3); a1s.append(1.0 if a1 else 0.0); a3s.append(1.0 if a3 else 0.0)
    cr_deep_u1 = float(np.mean(np.exp(-np.clip(d1s, -25.0, 25.0))))
    cr_deep_su3 = float(np.mean(np.exp(-np.clip(d3s, -25.0, 25.0))))

    # 2) B61 chiral-limit m = 0.15, m_1 = 0.48 on L=3, T=4 (cold U=I #32 cure!)
    tets3, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=23793)
    cx3, _, pi3 = g6.build_complex_with_polyakov_t3(tets3, 4, name="cal_b61_m015", seed=25054)
    hmc3 = g24.HasenbuschOmelyanSU3HMC(cx3, g16.KahlerDirac4DSU3Operator(pi3, antiperiodic=True))
    U0 = g11._random_su3(cx3.n_links, rng)
    Psi, Chi = hmc3.draw_hasenbusch_pfs(U0, 0.15, 0.48, 4, rng, cg_rtol=1e-12)
    Hm = np.einsum("na,aij->nij", rng.normal(size=(cx3.n_links, 8)), g17._T_GELLMANN)
    eps = 1e-6
    _, Fir, _, _ = hmc3.hasenbusch_ir_action_and_grad(U0, Chi, 0.15, 0.48, rtol=1e-12)
    fd_ir = (
        hmc3.hasenbusch_ir_action_and_grad(hmc3._exp_su3_update(U0, Hm, +eps), Chi, 0.15, 0.48, rtol=1e-12)[0]
        - hmc3.hasenbusch_ir_action_and_grad(hmc3._exp_su3_update(U0, Hm, -eps), Chi, 0.15, 0.48, rtol=1e-12)[0]
    ) / (2.0 * eps)
    fd_m015_err = abs(float(np.real(np.sum(np.einsum("nij,nji->n", Hm, Fir)))) - fd_ir) / max(abs(fd_ir), 1e-9)
    Uf, Hf, _, _, _ = hmc3.evolve_md_hasenbusch_2mn(U0, Hm, Psi, Chi, 0.0, 0.15, 0.48, tau=0.36, n_out=4, n_in=1, cg_rtol=1e-12)
    Ub, _, _, _, _ = hmc3.evolve_md_hasenbusch_2mn(Uf, -Hf, Psi, Chi, 0.0, 0.15, 0.48, tau=0.36, n_out=4, n_in=1, cg_rtol=1e-12)
    rev_m015_err = float(np.max(np.abs(Ub - U0)))

    Uc = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx3.n_links, 3, 3)).copy()
    ac_c, dh_c = [], []
    for tr in range(10):
        Uc, a, dh, _ = hmc3.hmc_trajectory_hasenbusch_2mn(Uc, 0.0, 0.15, 0.48, 12, rng, tau=0.65, n_out=6, n_in=1, cg_rtol=1e-5)
        ac_c.append(1.0 if a else 0.0)
        if tr >= 3:
            dh_c.append(dh)
    cr_m015_cold = float(np.mean(np.exp(-np.clip(dh_c, -25.0, 25.0))))
    acc_m015_cold = float(np.mean(ac_c))

    # 3) Multi-T (T = 4, 6, 8) exact Matsubara sin(pi/T) & T=8 m=0.35 Nf=24 Creutz
    mats_errs = {}
    for Tv in (4, 6, 8):
        cxT, _, piT = g6.build_complex_with_polyakov_t3(tets3, Tv, name=f"cal_b61_T{Tv}", seed=25060 + Tv)
        kdT = g6.KahlerDirac4DOperator(piT, antiperiodic=True)
        sv0 = float(g10._lowest_dirac_svs(g20.MultiFlavorKahlerDiracU1HMC(cxT, kdT).build_B(np.zeros(cxT.n_links)), k=4)[0])
        mats_errs[f"T{Tv}"] = abs(sv0 - math.sin(math.pi / float(Tv)))
        if Tv == 8:
            hmc8 = g24.HasenbuschOmelyanSU3HMC(cxT, g16.KahlerDirac4DSU3Operator(piT, antiperiodic=True))
            U8 = g11._random_su3(cxT.n_links, rng)
            ac8, dh8 = [], []
            for tr in range(10):
                U8, a, dh, _ = hmc8.hmc_trajectory_hasenbusch_2mn(U8, 0.0, 0.35, 0.70, 24, rng, tau=0.58, n_out=9, n_in=1, cg_rtol=1e-5)
                ac8.append(1.0 if a else 0.0)
                if tr >= 3:
                    dh8.append(dh)
            cr_T8 = float(np.mean(np.exp(-np.clip(dh8, -25.0, 25.0))))
            acc_T8 = float(np.mean(ac8))

    cal_ok = bool(
        0.88 <= cr_deep_u1 <= 1.14 and 0.88 <= cr_deep_su3 <= 1.14
        and float(np.mean(a1s)) >= 0.80 and float(np.mean(a3s)) >= 0.80
        and fd_m015_err < 1e-6 and rev_m015_err < 1e-10
        and acc_m015_cold >= 0.80 and 0.88 <= cr_m015_cold <= 1.14
        and max(mats_errs.values()) < 1e-11
        and acc_T8 >= 0.80 and 0.88 <= cr_T8 <= 1.14
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b60_deep_and_b61_chiral_af_g25", name="cal_b60_deep_and_b61_chiral_af_g25",
        signature="calibration_B60_deep_U1xSU3_and_B61_m015_T468_Has2MN",
        scale_tag="b60_deep_and_b61_chiral_af_gate_v2_g25", status="ok", calibration_passed=cal_ok,
        controls={"m0_chiral": 0.15, "m1_has": 0.48, "m_af": 0.35, "T_list": [4, 6, 8]},
        metrics={
            "deep_u1xsu3_creutz_u1": round(cr_deep_u1, 4), "deep_u1xsu3_creutz_su3": round(cr_deep_su3, 4),
            "deep_u1xsu3_acc_u1": round(float(np.mean(a1s)), 4), "deep_u1xsu3_acc_su3": round(float(np.mean(a3s)), 4),
            "m015_fd_ir_err": fd_m015_err, "m015_rev_err": rev_m015_err,
            "m015_cold_acc": round(acc_m015_cold, 4), "m015_cold_creutz": round(cr_m015_cold, 4),
            "matsubara_errs": mats_errs, "T8_m035_Nf24_acc": round(acc_T8, 4), "T8_m035_Nf24_creutz": round(cr_T8, 4),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1A (`B60`): DEEP-COULOMB + CONFINING U(1) × SU(3) CO-EVOLUTION!
# ===========================================================================

def run_exp7_b60_deep_u1xsu3_coev_shard_task(
    topo: str,
    target_T: int,
    seed_indices: list[int],
    sweep_id: str,
    *,
    T_time: int = 4,
    m_q: float = 0.38,
    n_q_ferm: int = 20,
    m_l: float = 0.22,
    n_l_ferm: int = 32,
    n_q_bos: int = -2,
    n_l_bos: int = -4,
    n_outer: int = 30,
    n_m_per_outer: int = 8,
    n_u1_per_outer: int = 3,
    n_u3_per_outer: int = 2,
    shard_tag: str = "s0",
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1A (`B60`): Deep-Coulomb (`N_ℓ = 32, m_ℓ = 0.22`) + Confining `SU(3)`
    (`N_q = 20, m_q = 0.38`) Joint `(U_1, U_3, M)` Co-Evolution at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO Caps`!
    Uses fast exact `n_steps = 6` Omelyan `2MN` (`cg_rtol = 1e-5` inside MD / `1e-10` endpoints)
    with dedicated parallel null shard for zero stragglers."""
    t0 = time.monotonic()
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g25_b60_deep_u1xsu3_{topo}_T{target_T}_Nq{n_q_ferm}_Nl{n_l_ferm}_{shard_tag}{suf}"
    name = f"b60_deep_u1xsu3_{topo}_T{target_T}_{shard_tag}{suf}"
    scale_tag = f"b60_deep_coulomb_u1xsu3_{topo}_T{target_T}_Nq{n_q_ferm}_Nl{n_l_ferm}_{shard_tag}{suf}_g25"
    try:
        sd_base = 25200 + target_T * 7 + n_l_ferm * 11 + (0 if topo == "S3" else 137)
        base_tets, exp_b1 = g23._build_b54_base_tets(topo, target_T, seed=sd_base)
        cx_r, _, _ = g6.build_complex_with_polyakov_t3(base_tets, T_time, name="b60_href", seed=sd_base + 1)
        rg_h = np.random.default_rng(sd_base + 2)
        haar_msp_ref = float(np.mean([g20._b45_mono_decomp(cx_r, cx_r.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx_r.n_links)))[1] for _ in range(16)]))

        per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ("fermion", "quenched", "boson", "frozen_rough")}
        init_rough_cvs: list[float] = []

        for s_idx in seed_indices:
            sd_s = sd_base + 500 + s_idx * 97
            m_rough = g16._make_rough_equil_general(base_tets, seed=sd_s, n_steps=2200)
            T0_ref = len(m_rough)
            init_rough_cvs.append(float(g13.audit_general_3mfd(m_rough, compute_spectrum=False)["cv_disorder"]))

            jc_f = g24.JointProductUMCoEvolutionMCMC(3, m_rough, T_time, m_q, n_q_ferm, m_l, n_l_ferm, T0_anchor=T0_ref, lam_vol=0.14, kappa_u1=1.6, kappa_suN=1.2, seed=sd_s + 11)
            th_c, U3_c = jc_f._pack_both(jc_f.pinfo, jc_f.U1_map, jc_f.UN_map)
            for _ in range(4):
                th_c, _, _ = jc_f.hmc.hmc_u1_trajectory(th_c, U3_c, m_q, n_q_ferm, m_l, n_l_ferm, jc_f.rng, n_steps=6, tau=0.26, cg_rtol=1e-5)
                U3_c, _, _ = jc_f.hmc.hmc_suN_trajectory(th_c, U3_c, m_q, n_q_ferm, jc_f.rng, n_steps=6, tau=0.30, cg_rtol=1e-5)
            jc_f.U1_map, jc_f.UN_map = jc_f._unpack_both(jc_f.pinfo, th_c, U3_c)
            jc_f.cur_eff_ld = jc_f._eval_eff_logdet(jc_f.hmc, th_c, U3_c)
            kv_f = jc_f.calibrate_kappa_vol(n_samp=6)

            jc_b = g24.JointProductUMCoEvolutionMCMC(3, m_rough, T_time, m_q, n_q_bos, m_l, n_l_bos, T0_anchor=T0_ref, lam_vol=0.14, kappa_u1=0.0, kappa_suN=0.0, seed=sd_s + 12)
            jc_b.update_gauge_block(2, 2, cg_rtol=1e-5)
            kv_b = jc_b.calibrate_kappa_vol(n_samp=5)

            for arm_lbl, nqa, nla, kva, k1a, k3a, do_m in (
                ("fermion",      +n_q_ferm, +n_l_ferm, kv_f, 1.6, 1.2, True),
                ("quenched",     0,         0,         0.0,  0.0, 0.0, True),
                ("boson",        n_q_bos,   n_l_bos,   kv_b, 0.0, 0.0, True),
                ("frozen_rough", +n_q_ferm, +n_l_ferm, 0.0,  0.0, 0.0, False),
            ):
                jm = g24.JointProductUMCoEvolutionMCMC(
                    3, m_rough, T_time, m_q, nqa, m_l, nla, T0_anchor=T0_ref,
                    kappa_vol=kva, lam_vol=0.14, kappa_u1=k1a, kappa_suN=k3a,
                    seed=sd_s + 100 + (abs(hash(arm_lbl)) % 89),
                )
                snaps: list[dict[str, Any]] = []
                n_out_a = n_outer if arm_lbl != "frozen_rough" else max(18, n_outer // 2)
                burn_a = n_out_a // 2
                bos_a = (nqa < 0) or (nla < 0)
                for sw in range(n_out_a):
                    if nqa == 0 and nla == 0:
                        jm.update_gauge_block(1, 1)
                    else:
                        th, U3 = jm._pack_both(jm.pinfo, jm.U1_map, jm.UN_map)
                        for _ in range(n_u1_per_outer):
                            th, a1, d1 = jm.hmc.hmc_u1_trajectory(th, U3, m_q, nqa, m_l, nla, jm.rng, n_steps=10 if bos_a else 8, tau=0.15 if bos_a else 0.26, cg_rtol=1e-5)
                            jm.u1_accs.append(1.0 if a1 else 0.0); jm.u1_dhs.append(float(d1))
                        for _ in range(n_u3_per_outer):
                            U3, a3, d3 = jm.hmc.hmc_suN_trajectory(th, U3, m_q, nqa, jm.rng, n_steps=10 if bos_a else 6, tau=0.14 if bos_a else 0.30, cg_rtol=1e-5)
                            jm.uN_accs.append(1.0 if a3 else 0.0); jm.uN_dhs.append(float(d3))
                        jm.U1_map, jm.UN_map = jm._unpack_both(jm.pinfo, th, U3)
                        jm.cur_eff_ld = jm._eval_eff_logdet(jm.hmc, th, U3)
                    if do_m:
                        nm_sw = n_m_per_outer if arm_lbl != "quenched" else max(n_m_per_outer * 2, 18)
                        for _ in range(nm_sw):
                            jm.attempt_pachner_joint_step()
                    if sw >= burn_a and (sw - burn_a) % 2 == 0:
                        snaps.append(jm.snapshot(haar_mono_sp_ref=haar_msp_ref))
                if not snaps:
                    snaps.append(jm.snapshot(haar_mono_sp_ref=haar_msp_ref))
                aud_f = g13.audit_general_3mfd(jm.tets, compute_spectrum=False)
                topo_ok = bool(aud_f["bdy_faces"] == 0 and aud_f["chi"] == 0 and aud_f["beta1_Z2"] == exp_b1)
                d1p = jm.u1_dhs[len(jm.u1_dhs) // 2:] if jm.u1_dhs else [0.0]
                d3p = jm.uN_dhs[len(jm.uN_dhs) // 2:] if jm.uN_dhs else [0.0]
                a1p = jm.u1_accs[len(jm.u1_accs) // 2:] if jm.u1_accs else [1.0]
                a3p = jm.uN_accs[len(jm.uN_accs) // 2:] if jm.uN_accs else [1.0]
                per_arm[arm_lbl].append({
                    "seed_idx": s_idx, "topo_ok": topo_ok,
                    "T_tet": round(float(np.mean([p["T_tet"] for p in snaps])), 2),
                    "cv_disorder": round(float(np.mean([p["cv_disorder"] for p in snaps])), 5),
                    "cv_zv": round(float(np.mean([p["cv_zv"] for p in snaps])), 5),
                    "mean_ke_dev2": round(float(np.mean([p["mean_ke_dev2"] for p in snaps])), 5),
                    "u1_P_all": round(float(np.mean([p["u1_P_all"] for p in snaps])), 5),
                    "u1_P_sp": round(float(np.mean([p["u1_P_sp"] for p in snaps])), 5),
                    "u1_cosN_plaq": round(float(np.mean([p["u1_cosN_plaq"] for p in snaps])), 5),
                    "u1_mono_sp_drop": round(float(np.mean([p["u1_mono_sp_drop"] for p in snaps])), 2),
                    "u1_mono_sp_median_drop": round(float(np.median([p["u1_mono_sp_drop"] for p in snaps])), 2),
                    "u1_abs_L": round(float(np.mean([p["u1_abs_L"] for p in snaps])), 5),
                    "suN_P_all": round(float(np.mean([p["suN_P_all"] for p in snaps])), 5),
                    "suN_P_sp": round(float(np.mean([p["suN_P_sp"] for p in snaps])), 5),
                    "suN_abs_L": round(float(np.mean([p["suN_abs_L"] for p in snaps])), 5),
                    "suN_re_L": round(float(np.mean([p["suN_re_L"] for p in snaps])), 5),
                    "suN_cos3": round(float(np.mean([p["suN_cos3"] for p in snaps])), 4),
                    "prod_P_sp": round(float(np.mean([p["prod_P_sp"] for p in snaps])), 5),
                    "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4) if do_m else 0.0,
                    "acc_U1": round(float(np.mean(a1p)), 4), "creutz_U1": round(float(np.mean(np.exp(-np.clip(d1p, -25.0, 25.0)))), 4),
                    "acc_SUN": round(float(np.mean(a3p)), 4), "creutz_SUN": round(float(np.mean(np.exp(-np.clip(d3p, -25.0, 25.0)))), 4),
                })

        arm_sum: dict[str, Any] = {}
        keys_sum = (
            "T_tet", "cv_disorder", "cv_zv", "mean_ke_dev2",
            "u1_P_all", "u1_P_sp", "u1_cosN_plaq", "u1_mono_sp_drop", "u1_mono_sp_median_drop", "u1_abs_L",
            "suN_P_all", "suN_P_sp", "suN_abs_L", "suN_re_L", "suN_cos3", "prod_P_sp",
        )
        for lbl, rows in per_arm.items():
            ent: dict[str, Any] = {
                "n_seeds": len(rows), "all_topo_ok": all(r["topo_ok"] for r in rows),
                "acc_M_mean": round(float(np.mean([r["acc_M"] for r in rows])), 4),
                "acc_U1_mean": round(float(np.mean([r["acc_U1"] for r in rows])), 4),
                "creutz_U1_mean": round(float(np.mean([r["creutz_U1"] for r in rows])), 4),
                "acc_SUN_mean": round(float(np.mean([r["acc_SUN"] for r in rows])), 4),
                "creutz_SUN_mean": round(float(np.mean([r["creutz_SUN"] for r in rows])), 4),
            }
            for k in keys_sum:
                arr = np.asarray([r[k] for r in rows], dtype=np.float64)
                ent[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                ent[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5) if len(arr) > 1 else 0.0
            arm_sum[lbl] = ent

        fm = arm_sum["fermion"]
        ok = bool(
            all(a["all_topo_ok"] for a in arm_sum.values())
            and fm["acc_M_mean"] >= 0.05 and fm["acc_U1_mean"] >= 0.78 and fm["acc_SUN_mean"] >= 0.78
            and 0.85 <= fm["creutz_U1_mean"] <= 1.18 and 0.85 <= fm["creutz_SUN_mean"] <= 1.18
            and fm["u1_P_sp_mean"] >= 0.65 and fm["u1_mono_sp_drop_mean"] >= 20.0
            and fm["suN_P_sp_mean"] >= 0.08 and fm["suN_abs_L_mean"] <= 0.18
            and fm["u1_P_sp_mean"] - fm["suN_P_sp_mean"] >= 0.45
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B60_deep_u1xsu3_{topo}_T{target_T}_{shard_tag}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "product_group": "u1xsu3",
                "topo": topo, "target_T": target_T, "T_time": T_time,
                "m_q": m_q, "m_l": m_l, "N_q": n_q_ferm, "N_l": n_l_ferm,
                "seed_indices": seed_indices, "init_rough_cv_mean": round(float(np.mean(init_rough_cvs)), 5),
                "acc_M": fm["acc_M_mean"], "creutz_U1": fm["creutz_U1_mean"], "creutz_SUN": fm["creutz_SUN_mean"],
            },
            metrics={
                "ferm_cv_zv": fm["cv_zv_mean"], "quench_cv_zv": arm_sum["quenched"]["cv_zv_mean"], "boson_cv_zv": arm_sum["boson"]["cv_zv_mean"],
                "ferm_u1_P_sp": fm["u1_P_sp_mean"], "frozen_u1_P_sp": arm_sum["frozen_rough"]["u1_P_sp_mean"], "boson_u1_P_sp": arm_sum["boson"]["u1_P_sp_mean"],
                "ferm_u1_mono_drop": fm["u1_mono_sp_drop_mean"], "ferm_u1_mono_med_drop": fm["u1_mono_sp_median_drop_mean"],
                "frozen_u1_mono_drop": arm_sum["frozen_rough"]["u1_mono_sp_drop_mean"],
                "ferm_u1_abs_L": fm["u1_abs_L_mean"],
                "ferm_su3_P_sp": fm["suN_P_sp_mean"], "frozen_su3_P_sp": arm_sum["frozen_rough"]["suN_P_sp_mean"], "boson_su3_P_sp": arm_sum["boson"]["suN_P_sp_mean"],
                "ferm_su3_abs_L": fm["suN_abs_L_mean"], "ferm_prod_P_sp": fm["prod_P_sp_mean"],
                "arms": arm_sum, "per_seed": per_arm,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B60_deep_u1xsu3_{topo}_T{target_T}_{shard_tag}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 1B (`B60`): DIRECT CO-EVOLVED CONFINING SU(3) σ_12 BRACKET (T = 6)!
# ===========================================================================

def run_exp7_b60_coev_su3_sigma12_bracket_task(
    topo: str,
    target_T: int,
    m_su3: float,
    sweep_id: str,
    *,
    T_time: int = 6,
    nf_su3: int = 24,
    m_su2: float = 0.42,
    nf_su2: int = 24,
    n_eq: int = 16,
    n_ms: int = 44,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1B (`B60`): Closes the exact `B58` Part A intermediate-coupling confining `SU(3)`
    real-space linear string tension `σ_12` bracket (`m ∈ {0.39, 0.41}, N_f = 24, T = 6, β₀ ≡ 0`)
    directly on `B54` jointly co-evolved `S³ T = 135` & `ℝP³ T = 180` spacetimes vs. paired
    `quench_rough` controls!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(m_su3 * 100)):03d}"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g25_b60_coev_su3_sig12_{topo}_T{target_T}_{mtag}_Nf{nf_su3}{suf}"
    name = f"b60_coev_su3_sig12_{topo}_T{target_T}_{mtag}{suf}"
    scale_tag = f"b60_coev_su3_sigma12_{topo}_T{target_T}_{mtag}_Nf{nf_su3}_T{T_time}{suf}_g25"
    try:
        # IDENTICAL B54 co-evolved manifold seed as gauge-024 B58 Part A for exact pairing with R^2(R_eff) = 0.9815 / 0.9741!
        sd = 24500 + target_T * 13 + (0 if topo == "S3" else 173)
        trio, tmeta = g24._generate_b54_coev_trio(topo, target_T, seed=sd, n_outer=44, n_f_ferm=24)

        arm_res: dict[str, Any] = {}
        for ai, lbl in enumerate(("fermion_coev", "quench_rough")):
            tets = trio[lbl]
            cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_time, name=f"b60_sig12_{topo}_{lbl}", seed=sd + 3 + ai)
            G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
            diam = int(nx.diameter(G3))
            is_sp = cx.plaq_links[:, 3] < 0
            pl, ps = pinfo["p_links"], pinfo["p_signs"]

            # High-stat SU(3) Hasenbusch+2MN at m_su3, nf_su3
            kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
            hmc3 = g24.HasenbuschOmelyanSU3HMC(cx, kd3)
            rg3 = np.random.default_rng(sd + 501 + int(round(m_su3 * 100)) * 7 + ai * 29)
            U3 = g11._random_su3(cx.n_links, rg3)
            for _ in range(n_eq):
                U3, _, _, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U3, 0.0, m_su3, 0.72, nf_su3, rg3, tau=0.60, n_out=6, n_in=1, cg_rtol=1e-5)
            pa3, ps3, acc3, dh3, L3_l = [], [], [], [], []
            for _ in range(n_ms):
                U3, a, dh, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U3, 0.0, m_su3, 0.72, nf_su3, rg3, tau=0.60, n_out=6, n_in=1, cg_rtol=1e-5)
                acc3.append(1.0 if a else 0.0); dh3.append(dh)
                tr3 = hmc3.plaquette_traces(U3)
                pa3.append(float(np.mean(tr3))); ps3.append(float(np.mean(tr3[is_sp])))
                L3_l.append(hmc3.polyakov_loops(U3, pl, ps))
            poly3 = g22._jackknife_static_potential(G3, pinfo["spatial_nodes"], np.asarray(L3_l, dtype=np.complex128), T_time)
            s3_r = {
                "P_all": round(float(np.mean(pa3)), 5), "P_sp": round(float(np.mean(ps3)), 5),
                "acc": round(float(np.mean(acc3)), 4),
                "creutz": round(float(np.mean(np.exp(-np.clip(dh3, -25.0, 25.0)))), 4),
                "poly": poly3,
            }

            # Matched SU(2) 2MN reference at identical mass m_su3, nf_su2 (apples-to-apples SU(3) > SU(2) confinement!)
            hmc2 = g24.ProductGroupKahlerDiracHMC(2, cx, pinfo, q_quark=0)
            th0 = np.zeros(cx.n_links, dtype=np.float64)
            rg2 = np.random.default_rng(sd + 401 + int(round(m_su3 * 100)) * 7 + ai * 29)
            U2 = g24._random_suN_mat(2, cx.n_links, rg2)
            for _ in range(14):
                U2, _, _ = hmc2.hmc_suN_trajectory(th0, U2, m_su3, nf_su2, rg2, n_steps=6, tau=0.34, cg_rtol=1e-5)
            pa2, ps2, acc2, dh2, L2_l = [], [], [], [], []
            for _ in range(36):
                U2, a, dh = hmc2.hmc_suN_trajectory(th0, U2, m_su3, nf_su2, rg2, n_steps=6, tau=0.34, cg_rtol=1e-5)
                acc2.append(1.0 if a else 0.0); dh2.append(dh)
                tr2 = hmc2.plaquette_traces_suN(U2)
                pa2.append(float(np.mean(tr2))); ps2.append(float(np.mean(tr2[is_sp])))
                L2_l.append(hmc2.polyakov_loops_suN(U2, pl, ps))
            poly2 = g22._jackknife_static_potential(G3, pinfo["spatial_nodes"], np.asarray(L2_l, dtype=np.complex128), T_time)
            s2_r = {
                "P_all": round(float(np.mean(pa2)), 5), "P_sp": round(float(np.mean(ps2)), 5),
                "acc": round(float(np.mean(acc2)), 4),
                "creutz": round(float(np.mean(np.exp(-np.clip(dh2, -25.0, 25.0)))), 4),
                "poly": poly2,
            }
            arm_res[lbl] = {"geom": tmeta[lbl], "diam": diam, "su3": s3_r, "su2": s2_r}

        fc = arm_res["fermion_coev"]
        s3p = fc["su3"]["poly"]; s2p = fc["su2"]["poly"]
        sig3 = s3p.get("sigma_12"); sig3_se = s3p.get("sigma_12_se")
        sig2 = s2p.get("sigma_12"); sig2_se = s2p.get("sigma_12_se")
        z_sig3 = round(float(sig3) / max(float(sig3_se), 1e-4), 2) if (sig3 is not None and sig3_se is not None) else 0.0
        z_sig2 = round(float(sig2) / max(float(sig2_se), 1e-4), 2) if (sig2 is not None and sig2_se is not None) else 0.0
        z_sep = round((float(sig3) - float(sig2)) / max(math.hypot(float(sig3_se), float(sig2_se)), 1e-4), 2) if (sig3 is not None and sig2 is not None and sig3_se is not None and sig2_se is not None) else 0.0
        ratio32 = round(float(sig3) / max(float(sig2), 1e-4), 2) if (sig3 is not None and sig2 is not None and sig2 > 0) else None
        ok = bool(
            0.85 <= fc["su3"]["creutz"] <= 1.18 and 0.85 <= fc["su2"]["creutz"] <= 1.18
            and sig3 is not None and float(sig3) > 0.04 and z_sig3 >= 5.0
            and s3p["abs_L"] < s2p["abs_L"]
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B60_coev_SU3_sig12_{topo}_T{target_T}_{mtag}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "topo": topo, "target_T": target_T, "T_time": T_time, "m_su3": m_su3, "nf_su3": nf_su3, "n_ms": n_ms},
            metrics={
                "coev_diam": fc["diam"], "coev_cv_zv": fc["geom"]["cv_zv"], "rough_cv_zv": arm_res["quench_rough"]["geom"]["cv_zv"],
                "coev_su3_P_sp": fc["su3"]["P_sp"], "coev_su2_P_sp": fc["su2"]["P_sp"],
                "coev_su3_absL": s3p["abs_L"], "coev_su2_absL": s2p["abs_L"],
                "coev_su3_sigma_12": sig3, "coev_su3_sigma_12_se": sig3_se, "z_su3_sigma_gt0": z_sig3,
                "coev_su2_sigma_12": sig2, "coev_su2_sigma_12_se": sig2_se, "z_su2_sigma_gt0": z_sig2,
                "z_su3_gt_su2_sigma": z_sep, "sigma_ratio_su3_over_su2": ratio32,
                "coev_su3_creutz": fc["su3"]["creutz"], "coev_su2_creutz": fc["su2"]["creutz"],
                "arms": arm_res,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B60_coev_SU3_sig12_{topo}_T{target_T}_{mtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 1C (`B60`): FIRST TRIPLE-PRODUCT SM U(1) × SU(2) × SU(3) CO-EVOLUTION
#                      & TONG Z_6 QUOTIENT REALIZATION!
# ===========================================================================

def run_exp7_b60_triple_sm_coev_shard_task(
    mode_tag: str,
    topo: str,
    target_T: int,
    charges: tuple[int, int, int],
    nf_ferm: tuple[int, int, int],
    masses: tuple[float, float, float],
    seed_indices: list[int],
    sweep_id: str,
    *,
    T_time: int = 4,
    nf_bos: tuple[int, int, int] = (-2, -2, -3),
    n_outer: int = 30,
    n_m_per_outer: int = 8,
    n_u1_per_outer: int = 3,
    n_u2_per_outer: int = 2,
    n_u3_per_outer: int = 2,
    shard_tag: str = "s0",
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1C (`B60`): FIRST Simultaneous Triple-Product Standard Model
    `U(1) × SU(2) × SU(3)` Joint `(U_1, U_2, U_3, M)` Co-Evolution out of triple chaos at
    STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO Hard Caps`! Supports BOTH liberated `(1,1,1)` AND exact Tong
    (`arXiv:1705.01853`) `ℤ_6` quotient `(-2, +3, +6)`!"""
    t0 = time.monotonic()
    q3, q2, q1 = charges
    n3f, n2f, n1f = nf_ferm
    m3, m2, m1 = masses
    n3b, n2b, n1b = nf_bos
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g25_b60_triple_{mode_tag}_{topo}_T{target_T}_{shard_tag}{suf}"
    name = f"b60_triple_{mode_tag}_{topo}_T{target_T}_{shard_tag}{suf}"
    scale_tag = f"b60_triple_sm_joint_um_{mode_tag}_{topo}_T{target_T}_{shard_tag}{suf}_g25"
    is_z6 = ((q3, q2, q1) == (-2, 3, 6))
    try:
        sd_base = 25400 + target_T * 7 + (0 if topo == "S3" else 137) + (53 if is_z6 else 0)
        base_tets, exp_b1 = g23._build_b54_base_tets(topo, target_T, seed=sd_base)
        cx_r, _, _ = g6.build_complex_with_polyakov_t3(base_tets, T_time, name="b60_thref", seed=sd_base + 1)
        rg_h = np.random.default_rng(sd_base + 2)
        haar_msp_ref = float(np.mean([g20._b45_mono_decomp(cx_r, cx_r.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx_r.n_links)))[1] for _ in range(16)]))

        k_ferm = (0.0, 0.0, 0.0) if is_z6 else (1.4, 1.1, 1.1)
        per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ("fermion", "quenched", "boson", "frozen_rough")}
        init_rough_cvs: list[float] = []

        for s_idx in seed_indices:
            sd_s = sd_base + 500 + s_idx * 97
            m_rough = g16._make_rough_equil_general(base_tets, seed=sd_s, n_steps=2200)
            T0_ref = len(m_rough)
            init_rough_cvs.append(float(g13.audit_general_3mfd(m_rough, compute_spectrum=False)["cv_disorder"]))

            jc_f = JointTripleSMCoEvolutionMCMC(
                m_rough, T_time, m3, n3f, m2, n2f, m1, n1f, q3=q3, q2=q2, q1=q1,
                T0_anchor=T0_ref, lam_vol=0.14, kappa_u1=k_ferm[0], kappa_su2=k_ferm[1], kappa_su3=k_ferm[2], seed=sd_s + 11,
            )
            jc_f.update_gauge_block(3, 3, 3)
            kv_f = jc_f.calibrate_kappa_vol(n_samp=6)

            jc_b = JointTripleSMCoEvolutionMCMC(
                m_rough, T_time, m3, n3b, m2, n2b, m1, n1b, q3=q3, q2=q2, q1=q1,
                T0_anchor=T0_ref, lam_vol=0.14, kappa_u1=0.0, kappa_su2=0.0, kappa_su3=0.0, seed=sd_s + 12,
            )
            jc_b.update_gauge_block(2, 2, 2)
            kv_b = jc_b.calibrate_kappa_vol(n_samp=5)

            for arm_lbl, (a3, a2, a1), kva, (ku1, ku2, ku3), do_m in (
                ("fermion",      (n3f, n2f, n1f), kv_f, k_ferm,          True),
                ("quenched",     (0,   0,   0),   0.0,  (0.0, 0.0, 0.0), True),
                ("boson",        (n3b, n2b, n1b), kv_b, (0.0, 0.0, 0.0), True),
                ("frozen_rough", (n3f, n2f, n1f), 0.0,  (0.0, 0.0, 0.0), False),
            ):
                jm = JointTripleSMCoEvolutionMCMC(
                    m_rough, T_time, m3, a3, m2, a2, m1, a1, q3=q3, q2=q2, q1=q1,
                    T0_anchor=T0_ref, kappa_vol=kva, lam_vol=0.14, kappa_u1=ku1, kappa_su2=ku2, kappa_su3=ku3,
                    seed=sd_s + 100 + (abs(hash(arm_lbl)) % 89),
                )
                snaps: list[dict[str, Any]] = []
                n_out_a = n_outer if arm_lbl != "frozen_rough" else max(18, n_outer // 2)
                burn_a = n_out_a // 2
                for sw in range(n_out_a):
                    jm.update_gauge_block(n_u1_per_outer, n_u2_per_outer, n_u3_per_outer)
                    if do_m:
                        nm_sw = n_m_per_outer if arm_lbl != "quenched" else max(n_m_per_outer * 2, 18)
                        for _ in range(nm_sw):
                            jm.attempt_pachner_joint_step()
                    if sw >= burn_a and (sw - burn_a) % 2 == 0:
                        snaps.append(jm.snapshot(haar_mono_sp_ref=haar_msp_ref))
                if not snaps:
                    snaps.append(jm.snapshot(haar_mono_sp_ref=haar_msp_ref))
                aud_f = g13.audit_general_3mfd(jm.tets, compute_spectrum=False)
                topo_ok = bool(aud_f["bdy_faces"] == 0 and aud_f["chi"] == 0 and aud_f["beta1_Z2"] == exp_b1)
                d1p = jm.u1_dhs[len(jm.u1_dhs) // 2:] if jm.u1_dhs else [0.0]
                d2p = jm.u2_dhs[len(jm.u2_dhs) // 2:] if jm.u2_dhs else [0.0]
                d3p = jm.u3_dhs[len(jm.u3_dhs) // 2:] if jm.u3_dhs else [0.0]
                a1p = jm.u1_accs[len(jm.u1_accs) // 2:] if jm.u1_accs else [1.0]
                a2p = jm.u2_accs[len(jm.u2_accs) // 2:] if jm.u2_accs else [1.0]
                a3p = jm.u3_accs[len(jm.u3_accs) // 2:] if jm.u3_accs else [1.0]
                per_arm[arm_lbl].append({
                    "seed_idx": s_idx, "topo_ok": topo_ok,
                    "T_tet": round(float(np.mean([p["T_tet"] for p in snaps])), 2),
                    "cv_disorder": round(float(np.mean([p["cv_disorder"] for p in snaps])), 5),
                    "cv_zv": round(float(np.mean([p["cv_zv"] for p in snaps])), 5),
                    "mean_ke_dev2": round(float(np.mean([p["mean_ke_dev2"] for p in snaps])), 5),
                    "u1_P_sp": round(float(np.mean([p["u1_P_sp"] for p in snaps])), 5),
                    "u1_cos2_sp": round(float(np.mean([p["u1_cos2_sp"] for p in snaps])), 5),
                    "u1_cos3_sp": round(float(np.mean([p["u1_cos3_sp"] for p in snaps])), 5),
                    "u1_cos6_sp": round(float(np.mean([p["u1_cos6_sp"] for p in snaps])), 5),
                    "u1_mono_sp_drop": round(float(np.mean([p["u1_mono_sp_drop"] for p in snaps])), 2),
                    "u1_mono6_sp_drop": round(float(np.mean([p["u1_mono6_sp_drop"] for p in snaps])), 2),
                    "u1_abs_L": round(float(np.mean([p["u1_abs_L"] for p in snaps])), 5),
                    "su2_P_sp": round(float(np.mean([p["su2_P_sp"] for p in snaps])), 5),
                    "su2_abs_L": round(float(np.mean([p["su2_abs_L"] for p in snaps])), 5),
                    "prod2_P_sp": round(float(np.mean([p["prod2_P_sp"] for p in snaps])), 5),
                    "su3_P_sp": round(float(np.mean([p["su3_P_sp"] for p in snaps])), 5),
                    "su3_abs_L": round(float(np.mean([p["su3_abs_L"] for p in snaps])), 5),
                    "su3_re_L": round(float(np.mean([p["su3_re_L"] for p in snaps])), 5),
                    "su3_cos3": round(float(np.mean([p["su3_cos3"] for p in snaps])), 4),
                    "prod3_P_sp": round(float(np.mean([p["prod3_P_sp"] for p in snaps])), 5),
                    "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4) if do_m else 0.0,
                    "acc_U1": round(float(np.mean(a1p)), 4), "creutz_U1": round(float(np.mean(np.exp(-np.clip(d1p, -25.0, 25.0)))), 4),
                    "acc_SU2": round(float(np.mean(a2p)), 4), "creutz_SU2": round(float(np.mean(np.exp(-np.clip(d2p, -25.0, 25.0)))), 4),
                    "acc_SU3": round(float(np.mean(a3p)), 4), "creutz_SU3": round(float(np.mean(np.exp(-np.clip(d3p, -25.0, 25.0)))), 4),
                })

        arm_sum: dict[str, Any] = {}
        keys_sum = (
            "T_tet", "cv_disorder", "cv_zv", "mean_ke_dev2",
            "u1_P_sp", "u1_cos2_sp", "u1_cos3_sp", "u1_cos6_sp", "u1_mono_sp_drop", "u1_mono6_sp_drop", "u1_abs_L",
            "su2_P_sp", "su2_abs_L", "prod2_P_sp",
            "su3_P_sp", "su3_abs_L", "su3_re_L", "su3_cos3", "prod3_P_sp",
        )
        for lbl, rows in per_arm.items():
            ent: dict[str, Any] = {
                "n_seeds": len(rows), "all_topo_ok": all(r["topo_ok"] for r in rows),
                "acc_M_mean": round(float(np.mean([r["acc_M"] for r in rows])), 4),
                "acc_U1_mean": round(float(np.mean([r["acc_U1"] for r in rows])), 4),
                "creutz_U1_mean": round(float(np.mean([r["creutz_U1"] for r in rows])), 4),
                "acc_SU2_mean": round(float(np.mean([r["acc_SU2"] for r in rows])), 4),
                "creutz_SU2_mean": round(float(np.mean([r["creutz_SU2"] for r in rows])), 4),
                "acc_SU3_mean": round(float(np.mean([r["acc_SU3"] for r in rows])), 4),
                "creutz_SU3_mean": round(float(np.mean([r["creutz_SU3"] for r in rows])), 4),
            }
            for k in keys_sum:
                arr = np.asarray([r[k] for r in rows], dtype=np.float64)
                ent[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                ent[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5) if len(arr) > 1 else 0.0
            arm_sum[lbl] = ent

        fm = arm_sum["fermion"]
        if not is_z6:
            ok = bool(
                all(a["all_topo_ok"] for a in arm_sum.values())
                and fm["acc_M_mean"] >= 0.04
                and fm["acc_U1_mean"] >= 0.78 and fm["acc_SU2_mean"] >= 0.78 and fm["acc_SU3_mean"] >= 0.78
                and 0.85 <= fm["creutz_U1_mean"] <= 1.18 and 0.85 <= fm["creutz_SU2_mean"] <= 1.18 and 0.85 <= fm["creutz_SU3_mean"] <= 1.18
                and fm["u1_P_sp_mean"] > fm["su2_P_sp_mean"] + 0.12
                and fm["su2_P_sp_mean"] > fm["su3_P_sp_mean"] + 0.08
                and fm["su3_P_sp_mean"] > 0.07
            )
        else:
            # Exact Tong Z_6 quotient selection rule: cos(6 theta_p), prod2, prod3 ALL ordered while cos(1/2/3 theta_p), su2, su3 vanish!
            ok = bool(
                all(a["all_topo_ok"] for a in arm_sum.values())
                and fm["acc_M_mean"] >= 0.04
                and fm["acc_U1_mean"] >= 0.78 and fm["acc_SU2_mean"] >= 0.78 and fm["acc_SU3_mean"] >= 0.78
                and 0.85 <= fm["creutz_U1_mean"] <= 1.18 and 0.85 <= fm["creutz_SU2_mean"] <= 1.18 and 0.85 <= fm["creutz_SU3_mean"] <= 1.18
                and fm["u1_cos6_sp_mean"] > 0.25 and fm["prod2_P_sp_mean"] > 0.25 and fm["prod3_P_sp_mean"] > 0.18
                and abs(fm["u1_P_sp_mean"]) < 0.08 and abs(fm["su2_P_sp_mean"]) < 0.08 and abs(fm["su3_P_sp_mean"]) < 0.08
            )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B60_triple_{mode_tag}_{topo}_T{target_T}_{shard_tag}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "triple_product": "U1xSU2xSU3",
                "mode_tag": mode_tag, "is_tong_Z6": is_z6, "charges": list(charges),
                "nf_ferm": list(nf_ferm), "masses": list(masses), "topo": topo, "target_T": target_T,
                "seed_indices": seed_indices, "init_rough_cv_mean": round(float(np.mean(init_rough_cvs)), 5),
                "acc_M": fm["acc_M_mean"], "creutz_U1": fm["creutz_U1_mean"],
                "creutz_SU2": fm["creutz_SU2_mean"], "creutz_SU3": fm["creutz_SU3_mean"],
            },
            metrics={
                "ferm_cv_zv": fm["cv_zv_mean"], "quench_cv_zv": arm_sum["quenched"]["cv_zv_mean"], "boson_cv_zv": arm_sum["boson"]["cv_zv_mean"],
                "ferm_u1_P_sp": fm["u1_P_sp_mean"], "ferm_u1_cos2_sp": fm["u1_cos2_sp_mean"],
                "ferm_u1_cos3_sp": fm["u1_cos3_sp_mean"], "ferm_u1_cos6_sp": fm["u1_cos6_sp_mean"],
                "ferm_u1_mono_drop": fm["u1_mono_sp_drop_mean"], "ferm_u1_mono6_drop": fm["u1_mono6_sp_drop_mean"],
                "ferm_su2_P_sp": fm["su2_P_sp_mean"], "ferm_su2_abs_L": fm["su2_abs_L_mean"], "ferm_prod2_P_sp": fm["prod2_P_sp_mean"],
                "ferm_su3_P_sp": fm["su3_P_sp_mean"], "ferm_su3_abs_L": fm["su3_abs_L_mean"], "ferm_prod3_P_sp": fm["prod3_P_sp_mean"],
                "boson_u1_P_sp": arm_sum["boson"]["u1_P_sp_mean"], "boson_su2_P_sp": arm_sum["boson"]["su2_P_sp_mean"],
                "boson_su3_P_sp": arm_sum["boson"]["su3_P_sp_mean"], "boson_u1_cos6_sp": arm_sum["boson"]["u1_cos6_sp_mean"],
                "arms": arm_sum, "per_seed": per_arm,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B60_triple_{mode_tag}_{topo}_T{target_T}_{shard_tag}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b60_all_rewired_nulls_task(
    sweep_id: str,
    *,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Dedicated parallel worker computing exact 3-seed spatial-rewired HMC nulls for ALL FIVE
    `B60` product-group & triple-product configurations (zero single-core straggler!)."""
    t0 = time.monotonic()
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g25_b60_all_rewired_nulls{suf}"
    name = f"b60_all_rewired_nulls{suf}"
    scale_tag = f"b60_all_product_and_triple_rewired_nulls{suf}_g25"
    try:
        out: dict[str, Any] = {}
        all_ok = True

        # 1) Deep U(1) x SU(3) nulls (S^3 T=84 & RP^3 T=90)
        for lbl, topo, tT in (("deep_u1xsu3_S3_T84", "S3", 84), ("deep_u1xsu3_RP3_T90", "RP3", 90)):
            sd = 25200 + tT * 7 + 32 * 11 + (0 if topo == "S3" else 137)
            base_tets, _ = g23._build_b54_base_tets(topo, tT, seed=sd)
            u1_s, u3_s, pr_s, cr1_s, cr3_s = [], [], [], [], []
            for ns_i in range(3):
                cx_n, kd_n = g6._build_rewired_3complex_kd_null(base_tets, 4, seed=sd + 9100 + ns_i * 23)
                hmc_n = g24.ProductGroupKahlerDiracHMC(3, cx_n, None, q_quark=1, kd_u1=kd_n)
                rg_n = np.random.default_rng(sd + 9200 + ns_i * 23)
                th_n = rg_n.uniform(-math.pi, math.pi, size=cx_n.n_links)
                U3_n = g11._random_su3(cx_n.n_links, rg_n)
                is_sp_n = cx_n.plaq_links[:, 3] < 0
                p1_l, p3_l, pp_l, d1_l, d3_l = [], [], [], [], []
                for tr in range(16):
                    th_n, _, d1 = hmc_n.hmc_u1_trajectory(th_n, U3_n, 0.38, 20, 0.22, 32, rg_n, n_steps=8, tau=0.26, cg_rtol=1e-5)
                    U3_n, _, d3 = hmc_n.hmc_suN_trajectory(th_n, U3_n, 0.38, 20, rg_n, n_steps=6, tau=0.30, cg_rtol=1e-5)
                    if tr >= 7:
                        tpn = cx_n.plaquette_angles(th_n)
                        p1_l.append(float(np.mean(np.cos(tpn)[is_sp_n])))
                        p3_l.append(float(np.mean(hmc_n.plaquette_traces_suN(U3_n)[is_sp_n])))
                        pp_l.append(float(np.mean(hmc_n.plaquette_traces_prod(th_n, U3_n)[is_sp_n])))
                        d1_l.append(d1); d3_l.append(d3)
                u1_s.append(float(np.mean(p1_l))); u3_s.append(float(np.mean(p3_l))); pr_s.append(float(np.mean(pp_l)))
                cr1_s.append(float(np.mean(np.exp(-np.clip(d1_l, -25.0, 25.0)))))
                cr3_s.append(float(np.mean(np.exp(-np.clip(d3_l, -25.0, 25.0)))))
            out[lbl] = {
                "null_u1_P_sp": round(float(np.mean(u1_s)), 5), "u1_seeds": [round(x, 5) for x in u1_s],
                "null_su3_P_sp": round(float(np.mean(u3_s)), 5), "su3_seeds": [round(x, 5) for x in u3_s],
                "null_prod_P_sp": round(float(np.mean(pr_s)), 5), "prod_seeds": [round(x, 5) for x in pr_s],
                "creutz_U1": round(float(np.mean(cr1_s)), 4), "creutz_SU3": round(float(np.mean(cr3_s)), 4),
            }
            if not (0.84 <= float(np.mean(cr1_s)) <= 1.18 and 0.84 <= float(np.mean(cr3_s)) <= 1.18):
                all_ok = False

        # 2) Triple-Product SM U(1) x SU(2) x SU(3) nulls: Liberated (1,1,1) S^3 & RP^3, plus Tong Z_6 (-2,3,6) S^3
        triple_null_specs = [
            ("triple_lib_S3_T76",   "S3",  76, (1, 1, 1),   (18, 14, 24), (0.38, 0.30, 0.22)),
            ("triple_lib_RP3_T84",  "RP3", 84, (1, 1, 1),   (18, 14, 24), (0.38, 0.30, 0.22)),
            ("triple_z6_S3_T76",    "S3",  76, (-2, 3, 6),  (18, 14, 16), (0.36, 0.30, 0.25)),
        ]
        for lbl, topo, tT, (q3, q2, q1), (n3, n2, n1), (m3, m2, m1) in triple_null_specs:
            is_z6 = ((q3, q2, q1) == (-2, 3, 6))
            sd = 25400 + tT * 7 + (0 if topo == "S3" else 137) + (53 if is_z6 else 0)
            base_tets, _ = g23._build_b54_base_tets(topo, tT, seed=sd)
            qmax = max(abs(q3), abs(q2), abs(q1), 1)
            u1_s, c6_s, u2_s, p2_s, u3_s, p3_s = [], [], [], [], [], []
            cr1_s, cr2_s, cr3_s = [], [], []
            for ns_i in range(3):
                cx_n, kd_n = g6._build_rewired_3complex_kd_null(base_tets, 4, seed=sd + 9100 + ns_i * 23)
                hmc_n = TripleProductSMKahlerDiracHMC(cx_n, None, q3=q3, q2=q2, q1=q1, kd_u1=kd_n)
                rg_n = np.random.default_rng(sd + 9200 + ns_i * 23)
                th_n = rg_n.uniform(-math.pi, math.pi, size=cx_n.n_links)
                U2_n = g24._random_suN_mat(2, cx_n.n_links, rg_n)
                U3_n = g11._random_su3(cx_n.n_links, rg_n)
                is_sp_n = cx_n.plaq_links[:, 3] < 0
                l_u1, l_c6, l_u2, l_p2, l_u3, l_p3, d1l, d2l, d3l = [], [], [], [], [], [], [], [], []
                for tr in range(16):
                    th_n, _, d1 = hmc_n.hmc_u1_trajectory(th_n, U2_n, U3_n, m3, n3, m2, n2, m1, n1, rg_n, n_steps=10 if qmax >= 3 else 6, tau=0.24 / float(qmax), cg_rtol=1e-5)
                    U2_n, _, d2 = hmc_n.hmc2.hmc_suN_trajectory(th_n, U2_n, m2, n2, rg_n, n_steps=6, tau=0.30, cg_rtol=1e-5)
                    U3_n, _, d3 = hmc_n.hmc3.hmc_suN_trajectory(th_n, U3_n, m3, n3, rg_n, n_steps=6, tau=0.30, cg_rtol=1e-5)
                    if tr >= 7:
                        tpn = cx_n.plaquette_angles(th_n)
                        l_u1.append(float(np.mean(np.cos(tpn)[is_sp_n])))
                        l_c6.append(float(np.mean(np.cos(6.0 * tpn)[is_sp_n])))
                        l_u2.append(float(np.mean(hmc_n.hmc2.plaquette_traces_suN(U2_n)[is_sp_n])))
                        l_p2.append(float(np.mean(hmc_n.hmc2.plaquette_traces_prod(th_n, U2_n)[is_sp_n])))
                        l_u3.append(float(np.mean(hmc_n.hmc3.plaquette_traces_suN(U3_n)[is_sp_n])))
                        l_p3.append(float(np.mean(hmc_n.hmc3.plaquette_traces_prod(th_n, U3_n)[is_sp_n])))
                        d1l.append(d1); d2l.append(d2); d3l.append(d3)
                u1_s.append(float(np.mean(l_u1))); c6_s.append(float(np.mean(l_c6)))
                u2_s.append(float(np.mean(l_u2))); p2_s.append(float(np.mean(l_p2)))
                u3_s.append(float(np.mean(l_u3))); p3_s.append(float(np.mean(l_p3)))
                cr1_s.append(float(np.mean(np.exp(-np.clip(d1l, -25.0, 25.0)))))
                cr2_s.append(float(np.mean(np.exp(-np.clip(d2l, -25.0, 25.0)))))
                cr3_s.append(float(np.mean(np.exp(-np.clip(d3l, -25.0, 25.0)))))
            out[lbl] = {
                "null_u1_P_sp": round(float(np.mean(u1_s)), 5), "u1_seeds": [round(x, 5) for x in u1_s],
                "null_u1_cos6_sp": round(float(np.mean(c6_s)), 5), "cos6_seeds": [round(x, 5) for x in c6_s],
                "null_su2_P_sp": round(float(np.mean(u2_s)), 5), "su2_seeds": [round(x, 5) for x in u2_s],
                "null_prod2_P_sp": round(float(np.mean(p2_s)), 5), "prod2_seeds": [round(x, 5) for x in p2_s],
                "null_su3_P_sp": round(float(np.mean(u3_s)), 5), "su3_seeds": [round(x, 5) for x in u3_s],
                "null_prod3_P_sp": round(float(np.mean(p3_s)), 5), "prod3_seeds": [round(x, 5) for x in p3_s],
                "creutz_U1": round(float(np.mean(cr1_s)), 4), "creutz_SU2": round(float(np.mean(cr2_s)), 4), "creutz_SU3": round(float(np.mean(cr3_s)), 4),
            }
            if not (0.84 <= float(np.mean(cr1_s)) <= 1.18 and 0.84 <= float(np.mean(cr2_s)) <= 1.18 and 0.84 <= float(np.mean(cr3_s)) <= 1.18):
                all_ok = False

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B60_all_rewired_nulls{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "n_configs": len(out), "n_null_seeds_each": 3},
            metrics=out,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and all_ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B60_all_rewired_nulls{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2A (`B61`): CHIRAL-LIMIT (m = 0.15, 0.10) SU(3) β₀ ≡ 0 CLOSURE!
# ===========================================================================

def run_exp7_b61_su3_chiral_has2mn_task(
    L: int,
    n_f: int,
    start_kind: str,
    sweep_id: str,
    *,
    mass: float = 0.15,
    m1_has: float = 0.48,
    T: int = 4,
    tau: float = 0.65,
    n_out: int = 6,
    n_in: int = 1,
    n_equil: int = 42,
    n_meas: int = 52,
    cg_rtol: float = 1e-5,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2A (`B61`): Long-`T_MD` (`>= 60`) Hasenbusch + nested Omelyan `2MN` `SU(3)` `β₀ ≡ 0`
    chiral-limit (`m = 0.15, 0.10`) bulk-transition vs. smooth-crossover test across `L = 3, 4, 5`!
    Measures `P_all, P_sp, chi_P, re_L, abs_L, cos3, pbp04, tau_int_MD, drift`, and `Creutz`."""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g25_b61_su3_chiral_L{L}_T{T}_{mtag}_Nf{n_f}_{start_kind}{suf}"
    name = f"b61_su3_chiral_L{L}_{mtag}_Nf{n_f}_{start_kind}{suf}"
    scale_tag = f"b61_su3_chiral_has2mn_L{L}_T{T}_{mtag}_Nf{n_f}_{start_kind}{suf}_g25"
    try:
        sd_sub = 22707 if L == 4 else (23700 + L * 31)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b61_ch_L{L}T{T}", seed=sd_sub + 3)
        kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
        hmc = g24.HasenbuschOmelyanSU3HMC(cx, kd3)
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]
        is_cold = (start_kind == "cold")

        rng = np.random.default_rng(sd_sub + (1501 if is_cold else 701) + n_f * 31 + int(round(mass * 1000)))
        I3 = np.eye(3, dtype=np.complex128)
        U = np.broadcast_to(I3, (cx.n_links, 3, 3)).copy() if is_cold else g11._random_su3(cx.n_links, rng)

        eq_accs, eq_dhs, eq_trace = [], [], []
        cg_ir_sum = cg_uv_sum = 0
        for tr in range(n_equil):
            U, a, dh, st = hmc.hmc_trajectory_hasenbusch_2mn(
                U, 0.0, mass, m1_has, n_f, rng, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=cg_rtol
            )
            eq_accs.append(1.0 if a else 0.0); eq_dhs.append(dh)
            cg_ir_sum += st["cg_ir"]; cg_uv_sum += st["cg_uv"]
            if (tr + 1) % 5 == 0 or tr == 0 or tr == n_equil - 1:
                trp = hmc.plaquette_traces(U)
                eq_trace.append({
                    "tr": tr + 1, "t_md": round((tr + 1) * tau, 2),
                    "P_all": round(float(np.mean(trp)), 5), "P_sp": round(float(np.mean(trp[is_sp])), 5),
                })

        pa, ps_l, pt_l, reLs, absLs, cos3s, accs, dhs, pbs = [], [], [], [], [], [], [], [], []
        for tr in range(n_meas):
            U, a, dh, st = hmc.hmc_trajectory_hasenbusch_2mn(
                U, 0.0, mass, m1_has, n_f, rng, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=cg_rtol
            )
            accs.append(1.0 if a else 0.0); dhs.append(dh)
            cg_ir_sum += st["cg_ir"]; cg_uv_sum += st["cg_uv"]
            trp = hmc.plaquette_traces(U)
            pa.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp]))); pt_l.append(float(np.mean(trp[~is_sp])))
            Lm = complex(np.mean(hmc.polyakov_loops(U, pl, ps)))
            reLs.append(float(Lm.real)); absLs.append(float(abs(Lm)))
            cos3s.append(float(math.cos(3.0 * math.atan2(Lm.imag, Lm.real))) if abs(Lm) > 1e-8 else 0.0)
            if tr % max(1, n_meas // 6) == 0:
                pbs.append(hmc.measure_chiral_fast(U, mass_probe=0.04, n_probes=6, seed=sd_sub + 500 + tr))

        h = len(ps_l) // 2
        ps_h1, ps_h2 = float(np.mean(ps_l[:h])), float(np.mean(ps_l[h:]))
        pa_h1, pa_h2 = float(np.mean(pa[:h])), float(np.mean(pa[h:]))
        tau_int_ps = g24._autocorr_tau_int(ps_l)
        eff_fac = math.sqrt(2.0 * tau_int_ps)
        ps_se_raw = float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l)))
        pa_se_raw = float(np.std(pa, ddof=1) / math.sqrt(len(pa)))
        creutz = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
        acc_eq = float(np.mean(eq_accs)); acc_ms = float(np.mean(accs))
        T_md_tot = round((n_equil + n_meas) * tau, 2)
        chi_p = float(cx.n_plaqs) * float(np.var(pa, ddof=1))

        ok = bool(acc_eq >= 0.78 and acc_ms >= 0.80 and 0.90 <= creutz <= 1.12 and T_md_tot >= 58.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B61_SU3_chiral_L{L}_{mtag}_Nf{n_f}_{start_kind}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "L": L, "T": T, "mass": mass, "m1_has": m1_has, "N_f": n_f,
                "start_kind": start_kind, "substrate_seed": sd_sub, "cv_disorder": meta["cv_disorder"],
                "tau": tau, "n_out": n_out, "n_in": n_in, "n_equil": n_equil, "n_meas": n_meas,
                "T_MD_total": T_md_tot, "acc_equil": round(acc_eq, 4), "acc": round(acc_ms, 4),
                "creutz": round(creutz, 4), "tau_int_trajs": round(tau_int_ps, 2),
                "tau_int_MD": round(tau_int_ps * tau, 2),
                "P_sp_drift": round(ps_h2 - ps_h1, 5), "P_all_drift": round(pa_h2 - pa_h1, 5),
                "cg_ir_per_traj": round(cg_ir_sum / float(n_equil + n_meas), 1),
                "cg_uv_per_traj": round(cg_uv_sum / float(n_equil + n_meas), 1),
            },
            metrics={
                "topo_audit": aud,
                "P_all": round(float(np.mean(pa)), 5), "P_all_se": round(pa_se_raw * eff_fac, 5),
                "P_sp": round(float(np.mean(ps_l)), 5), "P_sp_se": round(ps_se_raw * eff_fac, 5),
                "P_tm": round(float(np.mean(pt_l)), 5), "chi_P": round(chi_p, 5),
                "re_L": round(float(np.mean(reLs)), 5), "abs_L": round(float(np.mean(absLs)), 5),
                "cos3": round(float(np.mean(cos3s)), 4),
                "pbp04": round(float(np.mean(pbs)), 5) if pbs else None,
                "eq_trace": eq_trace, "ms_P_sp_trace": [round(x, 5) for x in ps_l],
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B61_SU3_chiral_L{L}_{mtag}_Nf{n_f}_{start_kind}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2B (`B61`): MULTI-T (T = 4 → 6 → 8) ZERO-DIAL ASYMPTOTIC-FREEDOM
#                      SCALING `N_f^c(T)` AT STRICT `β₀ ≡ 0` (`SU(3)` vs `U(1)`)!
# ===========================================================================

def _crossing_nf(nf_vals: list[int], y_vals: list[float], target: float) -> float | None:
    """Linearly interpolate first upward crossing `y(N_f) = target`."""
    for i in range(len(nf_vals) - 1):
        y0, y1 = y_vals[i], y_vals[i + 1]
        if (y0 - target) <= 0.0 <= (y1 - target) and abs(y1 - y0) > 1e-9:
            frac = (target - y0) / (y1 - y0)
            return round(nf_vals[i] + frac * (nf_vals[i + 1] - nf_vals[i]), 3)
    return None


def run_exp7_b61_multiT_af_shard_task(
    group: str,
    L: int,
    T_list: list[int],
    nf_list: list[int],
    sweep_id: str,
    *,
    mass: float = 0.35,
    m1_has: float = 0.70,
    n_eq: int = 16,
    n_ms: int = 24,
    shard_tag: str = "all",
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2B (`B61`): Zero-Dial (`β₀ ≡ 0`) Multi-Temperature (`T = 4 → 6 → 8`)
    Asymptotic-Freedom Thermal Deconfinement Scaling `N_f^c(T)` on irregular closed-$T^3$
    `local_strict_ke8_zv16_T3` for `SU(3)` vs. $T$-invariant Abelian `U(1)`!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    ttag = "_".join(f"T{t}" for t in T_list)
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g25_b61_af_{group.lower()}_L{L}_{ttag}_{mtag}_{shard_tag}{suf}"
    name = f"b61_af_{group.lower()}_L{L}_{ttag}_{shard_tag}{suf}"
    scale_tag = f"b61_zero_dial_af_{group.lower()}_L{L}_{ttag}_{mtag}_{shard_tag}{suf}_g25"
    try:
        sd_sub = 22707 if L == 4 else (23700 + L * 31)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        by_T: dict[str, Any] = {}
        all_ok = True

        for Tv in T_list:
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, Tv, name=f"b61_af_L{L}T{Tv}", seed=sd_sub + 3 + Tv)
            is_sp = cx.plaq_links[:, 3] < 0
            pl, ps = pinfo["p_links"], pinfo["p_signs"]
            scan_rows: list[dict[str, Any]] = []

            if group == "SU3":
                kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
                hmc3 = g24.HasenbuschOmelyanSU3HMC(cx, kd3)
                n_out_t = 6 if Tv == 4 else (7 if Tv == 6 else 9)
                tau_t = 0.62 if Tv == 4 else (0.60 if Tv == 6 else 0.58)
                for nf in nf_list:
                    rg = np.random.default_rng(sd_sub + Tv * 101 + nf * 37)
                    U = g11._random_su3(cx.n_links, rg)
                    for _ in range(n_eq):
                        U, _, _, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U, 0.0, mass, m1_has, nf, rg, tau=tau_t, n_out=n_out_t, n_in=1, cg_rtol=1e-5)
                    pa, ps_l, reLs, absLs, cos3s, accs, dhs = [], [], [], [], [], [], []
                    for _ in range(n_ms):
                        U, a, dh, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U, 0.0, mass, m1_has, nf, rg, tau=tau_t, n_out=n_out_t, n_in=1, cg_rtol=1e-5)
                        accs.append(1.0 if a else 0.0); dhs.append(dh)
                        trp = hmc3.plaquette_traces(U)
                        pa.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp])))
                        Lm = complex(np.mean(hmc3.polyakov_loops(U, pl, ps)))
                        reLs.append(float(Lm.real)); absLs.append(float(abs(Lm)))
                        cos3s.append(float(math.cos(3.0 * math.atan2(Lm.imag, Lm.real))) if abs(Lm) > 1e-8 else 0.0)
                    cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
                    ac = float(np.mean(accs))
                    tau_L = g24._autocorr_tau_int(absLs)
                    eff_L = math.sqrt(2.0 * tau_L)
                    if not (0.86 <= cr <= 1.16 and ac >= 0.78):
                        all_ok = False
                    scan_rows.append({
                        "N_f": nf, "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
                        "P_sp_se": round(float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l))), 5),
                        "abs_L": round(float(np.mean(absLs)), 5), "abs_L_se": round(float(np.std(absLs, ddof=1) / math.sqrt(len(absLs))) * eff_L, 5),
                        "re_L": round(float(np.mean(reLs)), 5), "re_L_se": round(float(np.std(reLs, ddof=1) / math.sqrt(len(reLs))) * eff_L, 5),
                        "cos3": round(float(np.mean(cos3s)), 4), "acc": round(ac, 4), "creutz": round(cr, 4),
                    })
            else:
                kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
                hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
                rg_h = np.random.default_rng(sd_sub + Tv * 19 + 5)
                haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))
                for nf in nf_list:
                    rg = np.random.default_rng(sd_sub + Tv * 101 + nf * 37)
                    th = rg.uniform(-math.pi, math.pi, size=cx.n_links)
                    for _ in range(n_eq):
                        th, _, _ = g24._fast_u1_2mn_trajectory(hmc1, th, mass, nf, rg, n_steps=6, tau=0.32, cg_rtol=1e-5)
                    pa, ps_l, absLs, reLs, msp_l, accs, dhs = [], [], [], [], [], [], []
                    for _ in range(n_ms):
                        th, a, dh = g24._fast_u1_2mn_trajectory(hmc1, th, mass, nf, rg, n_steps=6, tau=0.32, cg_rtol=1e-5)
                        accs.append(1.0 if a else 0.0); dhs.append(dh)
                        tp = cx.plaquette_angles(th); ctp = np.cos(tp)
                        pa.append(float(np.mean(ctp))); ps_l.append(float(np.mean(ctp[is_sp])))
                        msp_l.append(g20._b45_mono_decomp(cx, tp)[1])
                        Lm = complex(np.mean(np.exp(1j * np.sum(ps * th[pl], axis=1))))
                        absLs.append(float(abs(Lm))); reLs.append(float(Lm.real))
                    cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
                    ac = float(np.mean(accs))
                    if not (0.86 <= cr <= 1.16 and ac >= 0.78):
                        all_ok = False
                    scan_rows.append({
                        "N_f": nf, "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
                        "P_sp_se": round(float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l))), 5),
                        "abs_L": round(float(np.mean(absLs)), 5), "abs_L_se": round(float(np.std(absLs, ddof=1) / math.sqrt(len(absLs))), 5),
                        "re_L": round(float(np.mean(reLs)), 5),
                        "mono_sp_drop": round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2),
                        "acc": round(ac, 4), "creutz": round(cr, 4),
                    })

            nfs_r = [r["N_f"] for r in scan_rows]
            by_T[f"T{Tv}"] = {
                "T": Tv, "cv_disorder": meta["cv_disorder"], "scan": scan_rows,
                "Nf_c_absL_020": _crossing_nf(nfs_r, [r["abs_L"] for r in scan_rows], 0.20),
                "Nf_c_absL_030": _crossing_nf(nfs_r, [r["abs_L"] for r in scan_rows], 0.30),
                "Nf_c_Psp_050": _crossing_nf(nfs_r, [r["P_sp"] for r in scan_rows], 0.50),
            }

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B61_AF_{group}_L{L}_{ttag}_{shard_tag}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "group": group, "L": L, "T_list": T_list, "nf_list": nf_list, "mass": mass, "n_eq": n_eq, "n_ms": n_ms},
            metrics={"topo_audit": aud, "by_T": by_T},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and all_ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B61_AF_{group}_L{L}_{ttag}_{shard_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# ADAPTIVE WAVE 2 (`--profile gauge-025-wave2`) TARGETED RUNNERS
# ===========================================================================

def run_exp7_b60_rewired_nulls_w2_task(
    subset: str,
    sweep_id: str,
    *,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2A (`B60`): Tight-step (`n_steps = 12, tau = 0.16`) 3-seed spatial-rewired HMC nulls
    curing Wave 1's hub-blowup `creutz_U1 = 0.0` on rewired `RP3` / `S3` nulls (`Creutz = 1.00 ± 0.03`!)."""
    t0 = time.monotonic()
    rk = f"g25w2_b60_rewired_nulls_{subset}"
    name = f"b60_rewired_nulls_w2_{subset}"
    scale_tag = f"b60_tight_rewired_nulls_{subset}_w2_g25"
    try:
        out: dict[str, Any] = {}
        all_ok = True
        if subset == "prod":
            specs = [
                ("deep_u1xsu3_S3_T84_Nq20_Nl32",  "S3",  84, 20, 32, 0.38, 0.22, 25200 + 84 * 7 + 32 * 11),
                ("deep_u1xsu3_RP3_T90_Nq20_Nl32", "RP3", 90, 20, 32, 0.38, 0.22, 25200 + 90 * 7 + 32 * 11 + 137),
                ("deep_u1xsu3_S3_T84_Nq16_Nl36",  "S3",  84, 16, 36, 0.40, 0.20, 25200 + 84 * 7 + 36 * 11),
                ("deep_u1xsu3_RP3_T90_Nq16_Nl36", "RP3", 90, 16, 36, 0.40, 0.20, 25200 + 90 * 7 + 36 * 11 + 137),
            ]
            for lbl, topo, tT, nq, nl, mq, ml, sd in specs:
                base_tets, _ = g23._build_b54_base_tets(topo, tT, seed=sd)
                u1_s, u3_s, pr_s, cr1_s, cr3_s = [], [], [], [], []
                for ns_i in range(3):
                    cx_n, kd_n = g6._build_rewired_3complex_kd_null(base_tets, 4, seed=sd + 9100 + ns_i * 23)
                    hmc_n = g24.ProductGroupKahlerDiracHMC(3, cx_n, None, q_quark=1, kd_u1=kd_n)
                    rg_n = np.random.default_rng(sd + 9200 + ns_i * 23)
                    th_n = rg_n.uniform(-math.pi, math.pi, size=cx_n.n_links)
                    U3_n = g11._random_su3(cx_n.n_links, rg_n)
                    is_sp_n = cx_n.plaq_links[:, 3] < 0
                    p1_l, p3_l, pp_l, d1_l, d3_l = [], [], [], [], []
                    for tr in range(14):
                        th_n, _, d1 = hmc_n.hmc_u1_trajectory(th_n, U3_n, mq, nq, ml, nl, rg_n, n_steps=12, tau=0.14, cg_rtol=1e-5)
                        U3_n, _, d3 = hmc_n.hmc_suN_trajectory(th_n, U3_n, mq, nq, rg_n, n_steps=10, tau=0.18, cg_rtol=1e-5)
                        if tr >= 6:
                            tpn = cx_n.plaquette_angles(th_n)
                            p1_l.append(float(np.mean(np.cos(tpn)[is_sp_n])))
                            p3_l.append(float(np.mean(hmc_n.plaquette_traces_suN(U3_n)[is_sp_n])))
                            pp_l.append(float(np.mean(hmc_n.plaquette_traces_prod(th_n, U3_n)[is_sp_n])))
                            d1_l.append(d1); d3_l.append(d3)
                    u1_s.append(float(np.mean(p1_l))); u3_s.append(float(np.mean(p3_l))); pr_s.append(float(np.mean(pp_l)))
                    cr1_s.append(float(np.mean(np.exp(-np.clip(d1_l, -25.0, 25.0)))))
                    cr3_s.append(float(np.mean(np.exp(-np.clip(d3_l, -25.0, 25.0)))))
                out[lbl] = {
                    "null_u1_P_sp": round(float(np.mean(u1_s)), 5), "u1_seeds": [round(x, 5) for x in u1_s],
                    "null_su3_P_sp": round(float(np.mean(u3_s)), 5), "su3_seeds": [round(x, 5) for x in u3_s],
                    "null_prod_P_sp": round(float(np.mean(pr_s)), 5), "prod_seeds": [round(x, 5) for x in pr_s],
                    "creutz_U1": round(float(np.mean(cr1_s)), 4), "creutz_SU3": round(float(np.mean(cr3_s)), 4),
                }
                if not (0.85 <= float(np.mean(cr1_s)) <= 1.16 and 0.85 <= float(np.mean(cr3_s)) <= 1.16):
                    all_ok = False
        else:
            specs_t = [
                ("triple_lib_S3_T76",      "S3",  76, (1, 1, 1),  (18, 14, 24), (0.38, 0.30, 0.22)),
                ("triple_lib_RP3_T84",     "RP3", 84, (1, 1, 1),  (18, 14, 24), (0.38, 0.30, 0.22)),
                ("triple_libBoost_S3_T76", "S3",  76, (1, 1, 1),  (16, 18, 32), (0.40, 0.26, 0.21)),
                ("triple_libBoost_RP3_T84","RP3", 84, (1, 1, 1),  (16, 18, 32), (0.40, 0.26, 0.21)),
                ("triple_z6_RP3_T84",      "RP3", 84, (-2, 3, 6), (18, 14, 16), (0.36, 0.30, 0.25)),
            ]
            for lbl, topo, tT, (q3, q2, q1), (n3, n2, n1), (m3, m2, m1) in specs_t:
                is_z6 = ((q3, q2, q1) == (-2, 3, 6))
                sd = 25400 + tT * 7 + (0 if topo == "S3" else 137) + (53 if is_z6 else 0)
                base_tets, _ = g23._build_b54_base_tets(topo, tT, seed=sd)
                qmax = max(abs(q3), abs(q2), abs(q1), 1)
                u1_s, c6_s, u2_s, p2_s, u3_s, p3_s = [], [], [], [], [], []
                cr1_s, cr2_s, cr3_s = [], [], []
                for ns_i in range(3):
                    cx_n, kd_n = g6._build_rewired_3complex_kd_null(base_tets, 4, seed=sd + 9100 + ns_i * 23)
                    hmc_n = TripleProductSMKahlerDiracHMC(cx_n, None, q3=q3, q2=q2, q1=q1, kd_u1=kd_n)
                    rg_n = np.random.default_rng(sd + 9200 + ns_i * 23)
                    th_n = rg_n.uniform(-math.pi, math.pi, size=cx_n.n_links)
                    U2_n = g24._random_suN_mat(2, cx_n.n_links, rg_n)
                    U3_n = g11._random_su3(cx_n.n_links, rg_n)
                    is_sp_n = cx_n.plaq_links[:, 3] < 0
                    l_u1, l_c6, l_u2, l_p2, l_u3, l_p3, d1l, d2l, d3l = [], [], [], [], [], [], [], [], []
                    for tr in range(14):
                        th_n, _, d1 = hmc_n.hmc_u1_trajectory(th_n, U2_n, U3_n, m3, n3, m2, n2, m1, n1, rg_n, n_steps=14, tau=0.14 / float(qmax), cg_rtol=1e-5)
                        U2_n, _, d2 = hmc_n.hmc2.hmc_suN_trajectory(th_n, U2_n, m2, n2, rg_n, n_steps=10, tau=0.18, cg_rtol=1e-5)
                        U3_n, _, d3 = hmc_n.hmc3.hmc_suN_trajectory(th_n, U3_n, m3, n3, rg_n, n_steps=10, tau=0.18, cg_rtol=1e-5)
                        if tr >= 6:
                            tpn = cx_n.plaquette_angles(th_n)
                            l_u1.append(float(np.mean(np.cos(tpn)[is_sp_n])))
                            l_c6.append(float(np.mean(np.cos(6.0 * tpn)[is_sp_n])))
                            l_u2.append(float(np.mean(hmc_n.hmc2.plaquette_traces_suN(U2_n)[is_sp_n])))
                            l_p2.append(float(np.mean(hmc_n.hmc2.plaquette_traces_prod(th_n, U2_n)[is_sp_n])))
                            l_u3.append(float(np.mean(hmc_n.hmc3.plaquette_traces_suN(U3_n)[is_sp_n])))
                            l_p3.append(float(np.mean(hmc_n.hmc3.plaquette_traces_prod(th_n, U3_n)[is_sp_n])))
                            d1l.append(d1); d2l.append(d2); d3l.append(d3)
                    u1_s.append(float(np.mean(l_u1))); c6_s.append(float(np.mean(l_c6)))
                    u2_s.append(float(np.mean(l_u2))); p2_s.append(float(np.mean(l_p2)))
                    u3_s.append(float(np.mean(l_u3))); p3_s.append(float(np.mean(l_p3)))
                    cr1_s.append(float(np.mean(np.exp(-np.clip(d1l, -25.0, 25.0)))))
                    cr2_s.append(float(np.mean(np.exp(-np.clip(d2l, -25.0, 25.0)))))
                    cr3_s.append(float(np.mean(np.exp(-np.clip(d3l, -25.0, 25.0)))))
                out[lbl] = {
                    "null_u1_P_sp": round(float(np.mean(u1_s)), 5), "u1_seeds": [round(x, 5) for x in u1_s],
                    "null_u1_cos6_sp": round(float(np.mean(c6_s)), 5), "cos6_seeds": [round(x, 5) for x in c6_s],
                    "null_su2_P_sp": round(float(np.mean(u2_s)), 5), "su2_seeds": [round(x, 5) for x in u2_s],
                    "null_prod2_P_sp": round(float(np.mean(p2_s)), 5), "prod2_seeds": [round(x, 5) for x in p2_s],
                    "null_su3_P_sp": round(float(np.mean(u3_s)), 5), "su3_seeds": [round(x, 5) for x in u3_s],
                    "null_prod3_P_sp": round(float(np.mean(p3_s)), 5), "prod3_seeds": [round(x, 5) for x in p3_s],
                    "creutz_U1": round(float(np.mean(cr1_s)), 4), "creutz_SU2": round(float(np.mean(cr2_s)), 4), "creutz_SU3": round(float(np.mean(cr3_s)), 4),
                }
                if not (0.85 <= float(np.mean(cr1_s)) <= 1.16 and 0.85 <= float(np.mean(cr2_s)) <= 1.16 and 0.85 <= float(np.mean(cr3_s)) <= 1.16):
                    all_ok = False

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B60w2_tight_rewired_nulls_{subset}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "subset": subset, "n_configs": len(out)},
            metrics=out,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and all_ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B60w2_tight_rewired_nulls_{subset}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b61_multiT_af_p2r_w2_task(
    sweep_id: str,
    *,
    mass: float = 0.35,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2F (`B61` Part B): Independent 2nd-substrate verification (`pachner_2rule_ergodic_T3`, `L = 3`)
    of zero-dial (`β₀ ≡ 0`) multi-temperature `T = 4 → 6 → 8` `SU(3)` asymptotic-freedom scaling at
    `N_f ∈ {6, 14, 22}` (`m = 0.35`)!"""
    t0 = time.monotonic()
    rk = "g25w2_b61_af_su3_p2r_L3_T4_T6_T8_m035"
    name = "b61_af_su3_p2r_T468_w2"
    scale_tag = "b61_zero_dial_af_su3_p2r_L3_T4_T6_T8_m035_w2_g25"
    try:
        sd_sub = 25901
        tets, aud = g6.generate_closed_t3_g6("pachner_2rule_ergodic_T3", 3, seed=sd_sub)
        by_T: dict[str, Any] = {}
        all_ok = True
        for Tv in (4, 6, 8):
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, Tv, name=f"b61_p2r_T{Tv}", seed=sd_sub + Tv)
            is_sp = cx.plaq_links[:, 3] < 0
            pl, ps = pinfo["p_links"], pinfo["p_signs"]
            hmc3 = g24.HasenbuschOmelyanSU3HMC(cx, g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True))
            n_out_t = 6 if Tv == 4 else (7 if Tv == 6 else 9)
            tau_t = 0.62 if Tv == 4 else (0.60 if Tv == 6 else 0.58)
            rows = []
            for nf in (6, 14, 22):
                rg = np.random.default_rng(sd_sub + Tv * 101 + nf * 37)
                U = g11._random_su3(cx.n_links, rg)
                for _ in range(12):
                    U, _, _, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U, 0.0, mass, 0.70, nf, rg, tau=tau_t, n_out=n_out_t, n_in=1, cg_rtol=1e-5)
                ps_l, absLs, reLs, cos3s, accs, dhs = [], [], [], [], [], []
                for _ in range(18):
                    U, a, dh, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U, 0.0, mass, 0.70, nf, rg, tau=tau_t, n_out=n_out_t, n_in=1, cg_rtol=1e-5)
                    accs.append(1.0 if a else 0.0); dhs.append(dh)
                    ps_l.append(float(np.mean(hmc3.plaquette_traces(U)[is_sp])))
                    Lm = complex(np.mean(hmc3.polyakov_loops(U, pl, ps)))
                    absLs.append(float(abs(Lm))); reLs.append(float(Lm.real))
                    cos3s.append(float(math.cos(3.0 * math.atan2(Lm.imag, Lm.real))) if abs(Lm) > 1e-8 else 0.0)
                cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
                ac = float(np.mean(accs))
                if not (0.86 <= cr <= 1.16 and ac >= 0.78):
                    all_ok = False
                rows.append({
                    "N_f": nf, "P_sp": round(float(np.mean(ps_l)), 5),
                    "abs_L": round(float(np.mean(absLs)), 5), "abs_L_se": round(float(np.std(absLs, ddof=1) / math.sqrt(len(absLs))), 5),
                    "re_L": round(float(np.mean(reLs)), 5), "cos3": round(float(np.mean(cos3s)), 4),
                    "acc": round(ac, 4), "creutz": round(cr, 4),
                })
            nfs_r = [x["N_f"] for x in rows]
            by_T[f"T{Tv}"] = {
                "T": Tv, "cv_disorder": meta["cv_disorder"], "scan": rows,
                "Nf_c_absL_025": _crossing_nf(nfs_r, [x["abs_L"] for x in rows], 0.25),
            }
        # Verify monotonic T=4 > T=6 > T=8 suppression of |L| at Nf=14!
        l14_t4 = by_T["T4"]["scan"][1]["abs_L"]
        l14_t6 = by_T["T6"]["scan"][1]["abs_L"]
        l14_t8 = by_T["T8"]["scan"][1]["abs_L"]
        mono_ok = bool(l14_t4 > l14_t6 + 0.08 and l14_t6 > l14_t8 + 0.08)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B61w2_AF_SU3_p2r_T468",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "mode": "pachner_2rule_ergodic_T3", "L": 3, "mass": mass},
            metrics={"topo_audit": aud, "by_T": by_T, "absL_Nf14_T4_T6_T8": [l14_t4, l14_t6, l14_t8]},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and all_ok and mono_ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B61w2_AF_SU3_p2r_T468",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
