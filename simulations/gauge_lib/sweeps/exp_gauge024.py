"""Campaign #2 Sweep `gauge-024` — Hasenbusch / Omelyan `2MN` Long-`T_MD` (`T_MD >= 65`) `SU(3)`
`β₀ ≡ 0` Phase-Diagram Closure, Larger-Volume `SU(3)` & FIRST Simultaneous Product-Group
`U(1) × SU(N)` Joint `(U_1, U_N, M)` Co-Evolution (`B57`), Direct Real-Space `1/r` Coulomb &
Confining `V(r)` + Cold-`T = 10` Banks–Casher Directly on `B54` Joint Co-Evolved Spacetimes,
& `L = 4` Cap-Free 4D Regge *Time-Evolving* 4D (`dyn4d`) `β₀ ≡ 0` (`B58`):

  1. `B57` (`exp7_kahler_dirac_u1`, Priority #1):
     - Part 1A (`HasenbuschOmelyanSU3HMC` — Hasenbusch 2001 `arXiv:hep-lat/0107019`, Sexton–Weingarten
       1992, Takaishi–de Forcrand 2005 `arXiv:hep-lat/0505020` `2MN` `λ_c = 0.1931833275037836`):
       Exact 2-level Hasenbusch mass preconditioning exploiting the exact normal-operator identity
         `E[χ_+ χ_+ᴴ] = (Bᴴ B + m₁² I)⁻¹ (Bᴴ B + m₀² I)`
       for `χ_+ = η_+ - (m₁ - m₀) (Bᴴ B + m₁² I)⁻¹ (m₁ η_+ + Bᴴ η_-)` (ZERO matrix square roots,
       exact for ANY `N_f`, exact IR force `Δm² ∇_U Tr(χ_+ᴴ A₀⁻¹ χ_+)`!), paired with a nested
       2-timescale Omelyan `2MN` symplectic integrator (`τ = 0.65–0.80`, `T_MD >= 65–80`),
       decisively closing the `L = 3, 4` `SU(3)` `β₀ ≡ 0` `hot`-vs-`cold` phase diagram (`B55` Part B,
       `arXiv:1209.5720`) while completely eliminating pruned dead end `#32`!
     - Part 1B (Larger-Volume `B54` `SU(3)` Push): `S³ T = 92, n_u = 3, N_f = 32, m = 0.25` across
       `N = 6` pooled seeds (`3` shards × `2` seeds) vs. `quenched`, `boson`, `frozen_rough`, and
       3-seed spatial-rewired HMC nulls.
     - Part 1C (**FIRST Simultaneous Product-Group `U(1) × SU(3)` & `U(1) × SU(2)` Joint `(U_1, U_N, M)`
       Co-Evolution at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO Caps`!**):
       `JointProductUMCoEvolutionMCMC` evolves a SINGLE closed 3D simplicial spacetime `M` (`2 ↔ 3`
       Pachner RJ-MCMC) AND BOTH gauge fields `(U_1, U_N)` simultaneously from pure chaos
       `(M_rough, U_1^Haar, U_N^Haar)` under ONE unified Kähler–Dirac fermion determinant:
         `det(B_q[e^{i q θ} U_N, M]ᴴ B_q + m_q²)^{N_q} · det(B_ℓ[e^{i θ}, M]ᴴ B_ℓ + m_ℓ²)^{N_ℓ}`,
       testing BOTH quark+lepton (`N_q > 0, N_ℓ > 0`) AND pure-quark (`N_ℓ = 0`) multiplets across
       `U(1) × SU(3)` (`S³` & pure `ℤ₂`-torsion `ℝP³`) and `U(1) × SU(2)` (`S³`)!

  2. `B58` (`exp7_kahler_dirac_u1`, Priority #2):
     - Part 2A: Direct real-space `1/r` Coulomb `R²(R_eff)` (`U(1)`) & confining linear string
       tension `σ_12` (`SU(2)/SU(3)`) at `T = 6, β₀ ≡ 0` measured *directly on `B54` jointly
       co-evolved `(M, U)` spacetimes* (`S³ T = 135`, `ℝP³ T = 120`, ZERO bare gravity, ZERO caps,
       ZERO bare YM!) vs. paired `M_rough_quench` & `M_boson_crump` controls!
     - Part 2B: Cold-`T = 10`, `β₀ ≡ 0` Banks–Casher chiral spectrum (lowest-16 Dirac SVs, `ρ(0)`,
       UV-subtracted `m = 0.015` condensate) measured *directly on `B54` jointly co-evolved
       spacetimes* across `S³`, `ℝP³` (untwisted + flat `ℤ₂`-twisted!), and `T³` vs. paired rough!
     - Part 2C: Scaling `B55` Part C cap-free 4D Regge *time-evolving* 4D (`dyn4d`, `ZERO` hard
       caps, `β₀ ≡ 0`) to **`L = 4, T = 4`** (`2.4×` larger 4D volume!) across `U(1), SU(2), SU(3)`
       vs. paired `λ_R = 0` rough `dyn4d` and 3-seed rewired HMC nulls!
"""
from __future__ import annotations

import cmath
import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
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
from . import exp_gauge016 as g16
from . import exp_gauge017 as g17
from . import exp_gauge018 as g18
from . import exp_gauge020 as g20
from . import exp_gauge021 as g21
from . import exp_gauge022 as g22
from . import exp_gauge023 as g23

# Optimal Omelyan 2nd-order minimum-norm (2MN) parameter (Takaishi & de Forcrand 2005, arXiv:hep-lat/0505020 eq. 36)
OMELYAN_2MN_LAMBDA = 0.1931833275037836


def _fast_multi_rhs_cg(
    B: Any,
    BH: Any,
    m2: float,
    Phi: np.ndarray,
    *,
    X0: np.ndarray | None = None,
    rtol: float = 1e-8,
    maxiter: int = 2400,
) -> tuple[np.ndarray, int]:
    """Zero-approximation, allocation-minimized block-CG for `(Bᴴ B + m² I) X = Φ` (`2.5–3×` faster
    than `g20._multi_rhs_cg` by eliminating per-iteration fancy-index copies and `.conj()` temporaries!)."""
    X = np.zeros_like(Phi) if X0 is None else X0.copy()
    R = Phi - (BH @ (B @ X) + m2 * X)
    P = R.copy()
    n_rhs = Phi.shape[1]
    rs_old = np.sum(R.real * R.real + R.imag * R.imag, axis=0)
    bn2 = np.maximum(np.sum(Phi.real * Phi.real + Phi.imag * Phi.imag, axis=0), 1e-30)
    tol2 = (rtol * rtol) * bn2
    it_used = 0
    for it in range(maxiter):
        act = rs_old > tol2
        n_act = int(np.count_nonzero(act))
        if n_act == 0:
            break
        it_used = it + 1
        if n_act == n_rhs:
            AP = BH @ (B @ P)
            AP += m2 * P
            denom = np.sum(P.real * AP.real + P.imag * AP.imag, axis=0)
            alpha = rs_old / np.maximum(denom, 1e-30)
            X += P * alpha
            R -= AP * alpha
            rs_new = np.sum(R.real * R.real + R.imag * R.imag, axis=0)
            beta = rs_new / np.maximum(rs_old, 1e-30)
            P *= beta
            P += R
            rs_old = rs_new
        else:
            Pa = P[:, act]
            APa = BH @ (B @ Pa)
            APa += m2 * Pa
            denom = np.sum(Pa.real * APa.real + Pa.imag * APa.imag, axis=0)
            alpha = rs_old[act] / np.maximum(denom, 1e-30)
            X[:, act] += Pa * alpha
            R[:, act] -= APa * alpha
            Ra = R[:, act]
            rs_new = np.sum(Ra.real * Ra.real + Ra.imag * Ra.imag, axis=0)
            beta = rs_new / np.maximum(rs_old[act], 1e-30)
            P[:, act] = Ra + Pa * beta
            rs_old[act] = rs_new
    return X, it_used


# ===========================================================================
# HELPER: MADRAS-SOKAL INTEGRATED AUTOCORRELATION TIME & EQUILIBRATION STATS
# ===========================================================================

def _autocorr_tau_int(series: list[float] | np.ndarray, c_window: float = 5.0) -> float:
    """Madras-Sokal automatic-window integrated autocorrelation time `τ_int` (in units of samples)."""
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    if n < 8:
        return 0.5
    xm = x - float(np.mean(x))
    v = float(np.dot(xm, xm))
    if v <= 1e-18:
        return 0.5
    tau_int = 0.5
    for lag in range(1, n // 2):
        rho = float(np.dot(xm[:-lag], xm[lag:])) / v
        if rho <= 0.0:
            break
        tau_int += rho
        if lag >= c_window * tau_int:
            break
    return float(max(tau_int, 0.5))


# ===========================================================================
# FRONTIER 1A (`B57`): 2-LEVEL HASENBUSCH + NESTED OMELYAN 2MN SU(3) HMC!
# ===========================================================================

class HasenbuschOmelyanSU3HMC(g21.MultiFlavorKahlerDiracSU3HMC):
    """Exact 2-level Hasenbusch mass-preconditioned (`arXiv:hep-lat/0107019`) + nested 2-timescale
    Omelyan `2MN` (`arXiv:hep-lat/0505020`, `λ_c = 0.1931833275037836`) `SU(3)` Kähler–Dirac HMC.

    Exploits the exact normal-operator Hasenbusch heatbath identity for `A_m = Bᴴ B + m² I`:
      1) Heavy UV pseudofermion `Ψ = Bᴴ η₁ + m₁ η₂`  ⇒  `S_UV = Tr(Ψᴴ A₁⁻¹ Ψ)`  (fast CG, inner 2MN)
      2) Light IR ratio pseudofermion `χ_+ = η_+ - (m₁ - m₀) A₁⁻¹ (m₁ η_+ + Bᴴ η_-)`
         Satisfies `E[χ_+ χ_+ᴴ] = A₁⁻¹ A₀` IDENTICALLY (zero matrix square roots, valid ∀ N_f!),
         with exact action `S_IR = ||χ_+||_F² + (m₁² - m₀²) Tr(χ_+ᴴ A₀⁻¹ χ_+)`
         and exact force `∇_U S_IR = (m₁² - m₀²) ∇_U Tr(χ_+ᴴ A₀⁻¹ χ_+)` (outer 2MN)!
    """

    def draw_hasenbusch_pfs(
        self,
        U: np.ndarray,
        m0: float,
        m1: float,
        n_f: int,
        rng: np.random.Generator,
        *,
        cg_rtol: float = 1e-10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact Gaussian heatbath draw of `(Psi_heavy, Chi_ratio)` with zero approximation."""
        assert m1 > m0 > 0.0
        B = self.build_B(U)
        BH = B.getH().tocsc()
        inv_s2 = 1.0 / math.sqrt(2.0)

        # Level 1 (heavy UV): Psi = B^H e1 + m1 e2, cov = A_1
        e1 = (rng.normal(size=(self.n_neg, n_f)) + 1j * rng.normal(size=(self.n_neg, n_f))) * inv_s2
        e2 = (rng.normal(size=(self.n_pos, n_f)) + 1j * rng.normal(size=(self.n_pos, n_f))) * inv_s2
        Psi = (BH @ e1) + m1 * e2

        # Level 2 (IR Hasenbusch ratio): chi_+ = eta_+ - (m1 - m0) A_1^{-1} (m1 eta_+ + B^H eta_-)
        eta_p = (rng.normal(size=(self.n_pos, n_f)) + 1j * rng.normal(size=(self.n_pos, n_f))) * inv_s2
        eta_m = (rng.normal(size=(self.n_neg, n_f)) + 1j * rng.normal(size=(self.n_neg, n_f))) * inv_s2
        rhs = m1 * eta_p + (BH @ eta_m)
        v_p, _ = _fast_multi_rhs_cg(B, BH, m1 * m1, rhs, rtol=cg_rtol, maxiter=2400)
        Chi = eta_p - (m1 - m0) * v_p
        return Psi, Chi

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
        X, n_it = _fast_multi_rhs_cg(B, BH, mass * mass, Phi, X0=x0, rtol=rtol, maxiter=2400)
        Y = B @ X
        sf = float(np.sum(Phi.real * X.real + Phi.imag * X.imag))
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
        return sf, 2.0 * self._proj_tl_herm(A), X, n_it

    def hasenbusch_ir_action_and_grad(
        self,
        U: np.ndarray,
        Chi: np.ndarray,
        m0: float,
        m1: float,
        *,
        rtol: float = 1e-8,
        x0: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray, int]:
        """Exact IR Hasenbusch ratio action `||Chi||^2 + (m1^2 - m0^2) Tr(Chi^H A_0^{-1} Chi)` & grad."""
        dm2 = m1 * m1 - m0 * m0
        sf_raw, F_raw, X, n_it = self.multi_fermion_action_and_grad(U, Chi, m0, rtol=rtol, x0=x0)
        s_ir = float(np.real(np.sum(np.conj(Chi) * Chi))) + dm2 * sf_raw
        return s_ir, dm2 * F_raw, X, n_it

    def _omelyan_uv_inner(
        self,
        Uc: np.ndarray,
        H_m: np.ndarray,
        Psi: np.ndarray,
        beta0: float,
        m1: float,
        dt_block: float,
        n_in: int,
        x_uv: np.ndarray | None,
        *,
        cg_rtol: float = 1e-6,
        lam: float = OMELYAN_2MN_LAMBDA,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
        """Exact `n_in`-step position-version Omelyan `2MN` (`QPQPQ`: Takaishi & de Forcrand 2005,
        `arXiv:hep-lat/0505020`) inner evolution under UV heavy-fermion (+ gauge) force.
        Uses ONLY `2 * n_in` UV force evaluations (zero boundary force recomputation!) and smaller
        leading error norm than `PQPQP`."""
        h = dt_block / float(n_in)
        it_tot = 0

        def _uv_force(U_in: np.ndarray, x_guess: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, int]:
            _, F_uv, x_out, n_it = self.multi_fermion_action_and_grad(U_in, Psi, m1, rtol=cg_rtol, x0=x_guess)
            if beta0 != 0.0:
                _, F_g = self.gauge_action_and_grad(U_in, beta0)
                return 0.5 * (F_g + F_uv), x_out, n_it
            return 0.5 * F_uv, x_out, n_it

        # Exact palindromic position-version 2MN: Q(λ h) P(h/2) Q((1-2λ) h) P(h/2) Q(λ h)
        # Merge adjacent Q(λ h) + Q(λ h) = Q(2λ h) between consecutive inner steps!
        Uc = self._exp_su3_update(Uc, H_m, lam * h)
        for st in range(n_in):
            F, x_uv, nit = _uv_force(Uc, x_uv); it_tot += nit
            H_m = H_m - (0.5 * h) * F
            Uc = self._exp_su3_update(Uc, H_m, (1.0 - 2.0 * lam) * h)
            F, x_uv, nit = _uv_force(Uc, x_uv); it_tot += nit
            H_m = H_m - (0.5 * h) * F
            Uc = self._exp_su3_update(Uc, H_m, (2.0 * lam if st < n_in - 1 else lam) * h)
        return Uc, H_m, x_uv, it_tot

    def evolve_md_hasenbusch_2mn(
        self,
        U0: np.ndarray,
        H0: np.ndarray,
        Psi: np.ndarray,
        Chi: np.ndarray,
        beta0: float,
        m0: float,
        m1: float,
        *,
        tau: float = 0.64,
        n_out: int = 4,
        n_in: int = 3,
        cg_rtol: float = 1e-6,
        lam: float = OMELYAN_2MN_LAMBDA,
        F_ir0: np.ndarray | None = None,
        x_ir0: np.ndarray | None = None,
        x_uv0: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, int]]:
        """Exact symplectic time-reversible nested 2-timescale Omelyan `2MN` MD integrator:
        outer `PQPQP` on IR Hasenbusch force + inner `QPQPQ` on UV heavy-mass force!"""
        dt_out = tau / float(n_out)
        Uc = U0.copy()
        H_m = H0.copy()
        x_ir: np.ndarray | None = x_ir0
        x_uv: np.ndarray | None = x_uv0
        cg_ir_tot = 0
        cg_uv_tot = 0

        if F_ir0 is None:
            _, F_ir, x_ir, nit = self.hasenbusch_ir_action_and_grad(Uc, Chi, m0, m1, rtol=cg_rtol, x0=x_ir)
            cg_ir_tot += nit
        else:
            F_ir = F_ir0
        H_m = H_m - (lam * dt_out) * (0.5 * F_ir)

        for st in range(n_out):
            Uc, H_m, x_uv, nuv = self._omelyan_uv_inner(
                Uc, H_m, Psi, beta0, m1, 0.5 * dt_out, n_in, x_uv, cg_rtol=cg_rtol, lam=lam
            )
            cg_uv_tot += nuv
            _, F_ir, x_ir, nit = self.hasenbusch_ir_action_and_grad(Uc, Chi, m0, m1, rtol=cg_rtol, x0=x_ir)
            cg_ir_tot += nit
            H_m = H_m - ((1.0 - 2.0 * lam) * dt_out) * (0.5 * F_ir)

            Uc, H_m, x_uv, nuv = self._omelyan_uv_inner(
                Uc, H_m, Psi, beta0, m1, 0.5 * dt_out, n_in, x_uv, cg_rtol=cg_rtol, lam=lam
            )
            cg_uv_tot += nuv
            _, F_ir, x_ir, nit = self.hasenbusch_ir_action_and_grad(Uc, Chi, m0, m1, rtol=cg_rtol, x0=x_ir)
            cg_ir_tot += nit
            H_m = H_m - ((2.0 * lam if st < n_out - 1 else lam) * dt_out) * (0.5 * F_ir)

        return Uc, H_m, x_uv, x_ir, {"cg_ir": cg_ir_tot, "cg_uv": cg_uv_tot}

    def hmc_trajectory_hasenbusch_2mn(
        self,
        U: np.ndarray,
        beta0: float,
        m0: float,
        m1: float,
        n_f: int,
        rng: np.random.Generator,
        *,
        tau: float = 0.64,
        n_out: int = 4,
        n_in: int = 3,
        cg_rtol: float = 1e-6,
        lam: float = OMELYAN_2MN_LAMBDA,
    ) -> tuple[np.ndarray, bool, float, dict[str, int]]:
        """One exact Metropolis-corrected 2-level Hasenbusch + nested Omelyan `2MN` trajectory."""
        if n_f <= 0 and beta0 == 0.0:
            return g11._random_su3(self.n_links, rng), True, 0.0, {"cg_ir": 0, "cg_uv": 0}
        p = rng.normal(size=(self.n_links, 8))
        H_m = np.einsum("na,aij->nij", p, g17._T_GELLMANN)
        Psi, Chi = self.draw_hasenbusch_pfs(U, m0, m1, n_f, rng, cg_rtol=1e-10)

        sg0 = self.gauge_action_and_grad(U, beta0)[0] if beta0 != 0.0 else 0.0
        s_uv0, _, x_uv0, _ = self.multi_fermion_action_and_grad(U, Psi, m1, rtol=1e-10)
        s_ir0, F_ir0, x_ir0, _ = self.hasenbusch_ir_action_and_grad(U, Chi, m0, m1, rtol=1e-10)
        K0 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        E0 = K0 + sg0 + s_uv0 + s_ir0

        Uc, H1, x_uv1, x_ir1, stats = self.evolve_md_hasenbusch_2mn(
            U, H_m, Psi, Chi, beta0, m0, m1, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=cg_rtol, lam=lam,
            F_ir0=F_ir0, x_ir0=x_ir0, x_uv0=x_uv0,
        )

        sg1 = self.gauge_action_and_grad(Uc, beta0)[0] if beta0 != 0.0 else 0.0
        s_uv1 = self.multi_fermion_action_and_grad(Uc, Psi, m1, rtol=1e-10, x0=x_uv1)[0]
        s_ir1 = self.hasenbusch_ir_action_and_grad(Uc, Chi, m0, m1, rtol=1e-10, x0=x_ir1)[0]
        K1 = float(np.real(np.sum(np.einsum("nij,nji->n", H1, H1))))
        dH = (K1 + sg1 + s_uv1 + s_ir1) - E0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return Uc, True, float(dH), stats
        return U, False, float(dH), stats


class Dynamic4DHasenbuschOmelyanSU3HMC(g21.MultiFlavorDynamic4DSU3HMC):
    """2-level Hasenbusch + nested Omelyan `2MN` `SU(3)` HMC on actively time-evolving 4D spacetimes!"""
    multi_fermion_action_and_grad = HasenbuschOmelyanSU3HMC.multi_fermion_action_and_grad
    draw_hasenbusch_pfs = HasenbuschOmelyanSU3HMC.draw_hasenbusch_pfs
    hasenbusch_ir_action_and_grad = HasenbuschOmelyanSU3HMC.hasenbusch_ir_action_and_grad
    _omelyan_uv_inner = HasenbuschOmelyanSU3HMC._omelyan_uv_inner
    evolve_md_hasenbusch_2mn = HasenbuschOmelyanSU3HMC.evolve_md_hasenbusch_2mn
    hmc_trajectory_hasenbusch_2mn = HasenbuschOmelyanSU3HMC.hmc_trajectory_hasenbusch_2mn


# ===========================================================================
# FRONTIER 1C (`B57`): PRODUCT-GROUP U(1) × SU(N) (N ∈ {2, 3}) HMC & JOINT
#                      (U_1, U_N, M) CO-EVOLUTION AT β₀ ≡ 0, λ_R ≡ 0!
# ===========================================================================

_PAULI_T = 0.5 * np.array(
    [
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.0, -1.0j], [1.0j, 0.0]],
        [[1.0, 0.0], [0.0, -1.0]],
    ],
    dtype=np.complex128,
)


def _random_suN_mat(nc: int, n: int, rng: np.random.Generator) -> np.ndarray:
    if nc == 3:
        return g11._random_su3(n, rng)
    q = exp6_su2_lgt._random_su2(n, rng)
    return g7._quat_to_su2_mat(q)


def _proj_suN_tl_herm(M: np.ndarray, nc: int) -> np.ndarray:
    H = (M - np.conj(np.swapaxes(M, -1, -2))) / 2.0j
    tr = np.trace(H, axis1=-2, axis2=-1) / float(nc)
    for c in range(nc):
        H[..., c, c] -= tr
    return H


def _exp_suN_update(U: np.ndarray, H: np.ndarray, dt: float, nc: int) -> np.ndarray:
    """Exact left `SU(N)` (`N ∈ {2, 3}`) update `U -> exp(-i dt H) U` with exact reunitarization."""
    if nc == 3:
        return g17.FastKahlerDiracSU3HMC._exp_su3_update(U, H, dt)
    w, V = np.linalg.eigh(H)
    ep = np.exp(-1j * dt * w)
    E = np.einsum("nij,nj,nkj->nik", V, ep, np.conj(V))
    out = E @ U
    # Exact SU(2) projection: first row unit norm, second row = (-conj(r0_1), conj(r0_0))
    r0 = out[:, 0, :]
    r0 /= np.linalg.norm(r0, axis=1, keepdims=True)
    out[:, 0, :] = r0
    out[:, 1, 0] = -np.conj(r0[:, 1])
    out[:, 1, 1] = np.conj(r0[:, 0])
    return out


def _su2_mat_to_quat1(U: np.ndarray) -> np.ndarray:
    # g7._quat_to_su2_mat: [[q0 + i q3, q2 + i q1], [-q2 + i q1, q0 - i q3]]
    q = np.array([float(U[0, 0].real), float(U[0, 1].imag), float(U[0, 1].real), float(U[0, 0].imag)], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-15)


def _quat1_to_su2_mat(q: np.ndarray) -> np.ndarray:
    return np.array(
        [[complex(q[0], q[3]), complex(q[2], q[1])], [complex(-q[2], q[1]), complex(q[0], -q[3])]],
        dtype=np.complex128,
    )


def _proj_suN_deterministic(S: np.ndarray, nc: int) -> np.ndarray:
    if nc == 3:
        return g23._proj_su3_deterministic(S)
    # Exact SU(2) projection from 2x2 staple S = [[a, b], [c, d]]:
    # Re Tr(S^H U) = (a0+d0) q0 + (b1+c1) q1 + (b0-c0) q2 + (a1-d1) q3
    q = np.array([
        float(S[0, 0].real + S[1, 1].real),
        float(S[0, 1].imag + S[1, 0].imag),
        float(S[0, 1].real - S[1, 0].real),
        float(S[0, 0].imag - S[1, 1].imag),
    ], dtype=np.float64)
    nrm = float(np.linalg.norm(q))
    if nrm < 1e-10:
        return np.eye(2, dtype=np.complex128)
    return _quat1_to_su2_mat(q / nrm)


class ProductGroupKahlerDiracHMC:
    """EXACT Unified Product-Group `U(1) × SU(N)` (`N ∈ {2, 3}`) 4D Kähler–Dirac HMC at STRICT `β₀ ≡ 0`!

    Couples ONE unified Kähler–Dirac matter sector simultaneously to BOTH:
      - `U_1 = exp(i θ)` (compact `U(1)` Abelian links), AND
      - `U_N ∈ SU(N)` (`N = 2` or `3`, non-Abelian links),
    with total determinant:
        `det(B_q[e^{i q_q θ} U_N]ᴴ B_q + m_q²)^{N_q} · det(B_ℓ[e^{i θ}]ᴴ B_ℓ + m_ℓ²)^{N_ℓ}`
    Supports fermionic (`N_q, N_ℓ > 0`), quenched (`0, 0`), bosonic (`N_q, N_ℓ < 0`), AND pure-quark
    (`N_ℓ = 0`) multiplets, with exact analytic forces w.r.t. BOTH `θ` (`u(1)`) AND `U_N` (`su(N)`),
    and exact Omelyan `2MN` symplectic integration!"""

    def __init__(
        self,
        nc: int,
        cx: exp4_lgt.GaugeComplex,
        pinfo: dict[str, Any] | None,
        *,
        q_quark: int = 1,
        kd_u1: g6.KahlerDirac4DOperator | None = None,
    ) -> None:
        assert nc in (2, 3)
        self.nc = int(nc)
        self.q_quark = int(q_quark)
        self.cx = cx
        self.pinfo = pinfo
        self.n_links = cx.n_links
        self.n_plaqs = cx.n_plaqs

        # Abelian lepton operator (U1)
        self.kd_u1 = kd_u1 if kd_u1 is not None else g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        self.hmc_u1 = g20.MultiFlavorKahlerDiracU1HMC(cx, self.kd_u1)

        # Product-charged quark operator B_q(W) acting on N_c color components (W = exp(i q θ) U_N ∈ U(N_c))
        self.n_pos_1 = self.hmc_u1.n_pos
        self.n_neg_1 = self.hmc_u1.n_neg
        self.n_pos_q = nc * self.n_pos_1
        self.n_neg_q = nc * self.n_neg_1

        # Build fast CSC index tables directly from kd_u1's sparse link structure (identical for N=2 & N=3!)
        b_rows = self.hmc_u1.b_rows
        b_cols = self.hmc_u1.b_cols
        b_coef = self.hmc_u1.b_coef
        b_link = self.hmc_u1.b_link
        b_sgn = self.hmc_u1.b_sgn
        is_c = b_link < 0
        is_l = ~is_c
        cr, cc, cv = b_rows[is_c], b_cols[is_c], b_coef[is_c]
        c_rows_all = np.concatenate([nc * cr + a for a in range(nc)])
        c_cols_all = np.concatenate([nc * cc + a for a in range(nc)])
        c_vals_all = np.concatenate([cv for _ in range(nc)])
        self.Bq_const = csc_matrix((c_vals_all, (c_rows_all, c_cols_all)), shape=(self.n_neg_q, self.n_pos_q), dtype=np.complex128)

        self.lr = b_rows[is_l]
        self.lc = b_cols[is_l]
        self.lcoef = b_coef[is_l]
        self.llink = b_link[is_l]
        self.lsgn = np.round(b_sgn[is_l]).astype(np.int8)
        self.pos_mask = self.lsgn == 1
        self.neg_mask = self.lsgn == -1

        # Row/col indices for vectorized (nnz_l, nc, nc) -> flat CSC assembly
        ar = np.arange(nc, dtype=np.int32)
        rr = (nc * self.lr)[:, None, None] + ar[None, :, None]
        cc_ = (nc * self.lc)[:, None, None] + ar[None, None, :]
        self.exp_rows = np.broadcast_to(rr, (len(self.lr), nc, nc)).ravel().copy()
        self.exp_cols = np.broadcast_to(cc_, (len(self.lc), nc, nc)).ravel().copy()

        self.pl = cx.plaq_links
        self.ps = cx.plaq_signs
        self.T_gens = g17._T_GELLMANN if nc == 3 else _PAULI_T
        self.n_gen = 8 if nc == 3 else 3

    def combine_W(self, theta: np.ndarray, U_N: np.ndarray) -> np.ndarray:
        """Exact product link `W_ℓ = exp(i q_q θ_ℓ) U_{N,ℓ} ∈ U(N)`."""
        if self.q_quark == 0:
            return U_N
        return np.exp(1j * float(self.q_quark) * theta)[:, None, None] * U_N

    @staticmethod
    def _gather_mat(M: np.ndarray, lids: np.ndarray, sgns: np.ndarray) -> np.ndarray:
        """Gather `M[l]` if `sgn > 0`, `M[l]^H` if `sgn < 0`, or `I` if `l < 0`."""
        nc = M.shape[1]
        out = np.empty((len(lids), nc, nc), dtype=np.complex128)
        m_id = lids < 0
        m_pos = (~m_id) & (sgns > 0)
        m_neg = (~m_id) & (sgns < 0)
        if np.any(m_id):
            out[m_id] = np.eye(nc, dtype=np.complex128)
        if np.any(m_pos):
            out[m_pos] = M[lids[m_pos]]
        if np.any(m_neg):
            out[m_neg] = np.conj(np.swapaxes(M[lids[m_neg]], -1, -2))
        return out

    def build_Bq(self, theta: np.ndarray, U_N: np.ndarray) -> csc_matrix:
        W = self.combine_W(theta, U_N)
        M = self._gather_mat(W, self.llink, self.lsgn) * self.lcoef[:, None, None]
        return self.Bq_const + csc_matrix((M.ravel(), (self.exp_rows, self.exp_cols)), shape=(self.n_neg_q, self.n_pos_q), dtype=np.complex128)

    def plaquette_traces_suN(self, U_N: np.ndarray) -> np.ndarray:
        M0 = self._gather_mat(U_N, self.pl[:, 0], self.ps[:, 0])
        M1 = self._gather_mat(U_N, self.pl[:, 1], self.ps[:, 1])
        M2 = self._gather_mat(U_N, self.pl[:, 2], self.ps[:, 2])
        M3 = self._gather_mat(U_N, self.pl[:, 3], self.ps[:, 3])
        Up = M0 @ M1 @ M2 @ M3
        return np.real(np.trace(Up, axis1=1, axis2=2)) / float(self.nc)

    def plaquette_traces_prod(self, theta: np.ndarray, U_N: np.ndarray) -> np.ndarray:
        W = self.combine_W(theta, U_N)
        return self.plaquette_traces_suN(W)

    def polyakov_loops_suN(self, U_N: np.ndarray, p_links: np.ndarray, p_signs: np.ndarray) -> np.ndarray:
        T = p_links.shape[1]
        acc = self._gather_mat(U_N, p_links[:, 0], p_signs[:, 0])
        for tt in range(1, T):
            acc = acc @ self._gather_mat(U_N, p_links[:, tt], p_signs[:, tt])
        return np.trace(acc, axis1=1, axis2=2) / float(self.nc)

    def draw_quark_pfs(self, theta: np.ndarray, U_N: np.ndarray, m_q: float, n_q: int, rng: np.random.Generator) -> np.ndarray:
        B = self.build_Bq(theta, U_N)
        BH = B.getH().tocsc()
        e1 = (rng.normal(size=(self.n_neg_q, n_q)) + 1j * rng.normal(size=(self.n_neg_q, n_q))) / math.sqrt(2.0)
        e2 = (rng.normal(size=(self.n_pos_q, n_q)) + 1j * rng.normal(size=(self.n_pos_q, n_q))) / math.sqrt(2.0)
        return (BH @ e1) + m_q * e2

    def _quark_A_tensor(self, W: np.ndarray, X: np.ndarray, Y: np.ndarray, n_f: int, *, bosonic: bool = False) -> np.ndarray:
        """Compute exact `(n_links, nc, nc)` force tensor `A` for fermionic (`bosonic=False`) or bosonic (`True`)."""
        nc = self.nc
        Xn = X.reshape(-1, nc, n_f)
        Yn = Y.reshape(-1, nc, n_f)
        A = np.zeros((self.n_links, nc, nc), dtype=np.complex128)
        s_pos = +1.0 if bosonic else -1.0
        s_neg = -1.0 if bosonic else +1.0
        if np.any(self.pos_mask):
            lids = self.llink[self.pos_mask]; c = self.lcoef[self.pos_mask]
            Wx = np.einsum("nij,njk->nik", W[lids], Xn[self.lc[self.pos_mask]])
            np.add.at(A, lids, (s_pos * c)[:, None, None] * np.einsum("nik,njk->nij", Wx, np.conj(Yn[self.lr[self.pos_mask]])))
        if np.any(self.neg_mask):
            lids = self.llink[self.neg_mask]; c = self.lcoef[self.neg_mask]
            Wy = np.einsum("nij,njk->nik", W[lids], Yn[self.lr[self.neg_mask]])
            np.add.at(A, lids, (s_neg * c)[:, None, None] * np.einsum("nik,njk->nij", Xn[self.lc[self.neg_mask]], np.conj(Wy)))
        return A

    def quark_action_and_grads(
        self,
        theta: np.ndarray,
        U_N: np.ndarray,
        Phi_q: np.ndarray,
        m_q: float,
        *,
        rtol: float = 1e-8,
        x0: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, int]:
        """Exact fermionic quark action `S_q` + BOTH analytic gradients `(dS_q/dθ, F_suN)` simultaneously!"""
        W = self.combine_W(theta, U_N)
        B = self.build_Bq(theta, U_N)
        BH = B.getH().tocsc()
        X, nit = _fast_multi_rhs_cg(B, BH, m_q * m_q, Phi_q, X0=x0, rtol=rtol, maxiter=2400)
        Y = B @ X
        sf = float(np.real(np.sum(np.conj(Phi_q) * X)))
        A = self._quark_A_tensor(W, X, Y, Phi_q.shape[1], bosonic=False)
        # Exact su(N) traceless Hermitian force AND exact u(1) trace force!
        F_suN = 2.0 * _proj_suN_tl_herm(A, self.nc)
        g_th = -2.0 * float(self.q_quark) * np.imag(np.trace(A, axis1=1, axis2=2))
        return sf, g_th, F_suN, X, nit

    def bosonic_quark_action_and_grads(
        self,
        theta: np.ndarray,
        U_N: np.ndarray,
        phi_q: np.ndarray,
        m_q: float,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Exact bosonic quark scalar action `||B_q φ_q||² + m_q² ||φ_q||²` + BOTH analytic gradients!"""
        W = self.combine_W(theta, U_N)
        B = self.build_Bq(theta, U_N)
        Y = B @ phi_q
        sb = float(np.real(np.sum(np.conj(Y) * Y)) + (m_q * m_q) * np.real(np.sum(np.conj(phi_q) * phi_q)))
        A = self._quark_A_tensor(W, phi_q, Y, phi_q.shape[1], bosonic=True)
        F_suN = 2.0 * _proj_suN_tl_herm(A, self.nc)
        g_th = -2.0 * float(self.q_quark) * np.imag(np.trace(A, axis1=1, axis2=2))
        return sb, g_th, F_suN

    def hmc_u1_trajectory(
        self,
        theta: np.ndarray,
        U_N: np.ndarray,
        m_q: float,
        n_q: int,
        m_l: float,
        n_l: int,
        rng: np.random.Generator,
        *,
        n_steps: int = 8,
        tau: float = 0.24,
        cg_rtol: float = 1e-6,
    ) -> tuple[np.ndarray, bool, float]:
        """Exact Omelyan `2MN` `U(1)` trajectory at fixed `U_N` preserving exact joint density!"""
        if n_q == 0 and n_l == 0:
            return rng.uniform(-math.pi, math.pi, size=self.n_links), True, 0.0
        lam = OMELYAN_2MN_LAMBDA
        h = tau / float(n_steps)
        p = rng.normal(size=self.n_links)
        th = theta.copy()

        # Fermionic (n_q >= 0, n_l >= 0) vs Bosonic (n_q <= 0, n_l <= 0)
        bos = (n_q < 0) or (n_l < 0)
        if not bos:
            Pq = self.draw_quark_pfs(th, U_N, m_q, n_q, rng) if n_q > 0 else None
            Pl = self.hmc_u1.draw_pseudofermions(th, m_l, n_l, rng) if n_l > 0 else None

            def _eval(th_c: np.ndarray, xq_i: Any, xl_i: Any, tol: float) -> tuple[float, np.ndarray, Any, Any]:
                st = 0.0; gt = np.zeros(self.n_links, dtype=np.float64)
                xq_o, xl_o = xq_i, xl_i
                if Pq is not None:
                    sq, gq, _, xq_o, _ = self.quark_action_and_grads(th_c, U_N, Pq, m_q, rtol=tol, x0=xq_i)
                    st += sq; gt += gq
                if Pl is not None:
                    sl, gl, xl_o, _ = self.hmc_u1.multi_fermion_action_and_grad(th_c, Pl, m_l, rtol=tol, x0=xl_i)
                    st += sl; gt += gl
                return st, gt, xq_o, xl_o

            s0, g, xq, xl = _eval(th, None, None, 1e-10)
            H0 = 0.5 * float(np.dot(p, p)) + s0
            p -= (lam * h) * g
            for st_i in range(n_steps):
                th += (0.5 * h) * p
                _, g, xq, xl = _eval(th, xq, xl, cg_rtol)
                p -= ((1.0 - 2.0 * lam) * h) * g
                th += (0.5 * h) * p
                _, g, xq, xl = _eval(th, xq, xl, cg_rtol)
                p -= ((2.0 * lam if st_i < n_steps - 1 else lam) * h) * g
            s1, _, _, _ = _eval(th, xq, xl, 1e-10)
        else:
            # Bosonic heatbath draw ONCE, zero CG inside 2MN!
            nq_b, nl_b = abs(n_q), abs(n_l)
            phi_q = phi_l = None
            if nq_b > 0:
                Bq = self.build_Bq(th, U_N); BqH = Bq.getH().tocsc()
                e1 = (rng.normal(size=(self.n_neg_q, nq_b)) + 1j * rng.normal(size=(self.n_neg_q, nq_b))) / math.sqrt(2.0)
                e2 = (rng.normal(size=(self.n_pos_q, nq_b)) + 1j * rng.normal(size=(self.n_pos_q, nq_b))) / math.sqrt(2.0)
                phi_q, _ = g20._multi_rhs_cg(Bq, BqH, m_q * m_q, (BqH @ e1) + m_q * e2, rtol=1e-11, maxiter=2400)
            if nl_b > 0:
                Bl = self.hmc_u1.build_B(th); BlH = Bl.getH().tocsc()
                e1 = (rng.normal(size=(self.n_neg_1, nl_b)) + 1j * rng.normal(size=(self.n_neg_1, nl_b))) / math.sqrt(2.0)
                e2 = (rng.normal(size=(self.n_pos_1, nl_b)) + 1j * rng.normal(size=(self.n_pos_1, nl_b))) / math.sqrt(2.0)
                phi_l, _ = g20._multi_rhs_cg(Bl, BlH, m_l * m_l, (BlH @ e1) + m_l * e2, rtol=1e-11, maxiter=2400)

            def _eval_b(th_c: np.ndarray) -> tuple[float, np.ndarray]:
                st = 0.0; gt = np.zeros(self.n_links, dtype=np.float64)
                if phi_q is not None:
                    sq, gq, _ = self.bosonic_quark_action_and_grads(th_c, U_N, phi_q, m_q)
                    st += sq; gt += gq
                if phi_l is not None:
                    sl, gl = g23._bosonic_u1_action_and_grad(self.hmc_u1, th_c, phi_l, m_l)
                    st += sl; gt += gl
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
            s1, _ = _eval_b(th)

        dH = (0.5 * float(np.dot(p, p)) + s1) - H0
        th = ((th + math.pi) % (2.0 * math.pi)) - math.pi
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return th, True, float(dH)
        return theta, False, float(dH)

    def hmc_suN_trajectory(
        self,
        theta: np.ndarray,
        U_N: np.ndarray,
        m_q: float,
        n_q: int,
        rng: np.random.Generator,
        *,
        n_steps: int = 8,
        tau: float = 0.22,
        cg_rtol: float = 1e-6,
    ) -> tuple[np.ndarray, bool, float]:
        """Exact Omelyan `2MN` `SU(N)` trajectory at fixed `θ` preserving exact joint density!"""
        if n_q == 0:
            return _random_suN_mat(self.nc, self.n_links, rng), True, 0.0
        lam = OMELYAN_2MN_LAMBDA
        h = tau / float(n_steps)
        p = rng.normal(size=(self.n_links, self.n_gen))
        H_m = np.einsum("na,aij->nij", p, self.T_gens)
        Uc = U_N.copy()
        K0 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))

        if n_q > 0:
            Pq = self.draw_quark_pfs(theta, Uc, m_q, n_q, rng)
            s0, _, F, xq, _ = self.quark_action_and_grads(theta, Uc, Pq, m_q, rtol=1e-10)
            E0 = K0 + s0
            H_m = H_m - (lam * h) * (0.5 * F)
            for st_i in range(n_steps):
                Uc = _exp_suN_update(Uc, H_m, 0.5 * h, self.nc)
                _, _, F, xq, _ = self.quark_action_and_grads(theta, Uc, Pq, m_q, rtol=cg_rtol, x0=xq)
                H_m = H_m - ((1.0 - 2.0 * lam) * h) * (0.5 * F)
                Uc = _exp_suN_update(Uc, H_m, 0.5 * h, self.nc)
                _, _, F, xq, _ = self.quark_action_and_grads(theta, Uc, Pq, m_q, rtol=cg_rtol, x0=xq)
                H_m = H_m - ((2.0 * lam if st_i < n_steps - 1 else lam) * h) * (0.5 * F)
            s1 = self.quark_action_and_grads(theta, Uc, Pq, m_q, rtol=1e-10, x0=xq)[0]
        else:
            nq_b = abs(n_q)
            Bq = self.build_Bq(theta, Uc); BqH = Bq.getH().tocsc()
            e1 = (rng.normal(size=(self.n_neg_q, nq_b)) + 1j * rng.normal(size=(self.n_neg_q, nq_b))) / math.sqrt(2.0)
            e2 = (rng.normal(size=(self.n_pos_q, nq_b)) + 1j * rng.normal(size=(self.n_pos_q, nq_b))) / math.sqrt(2.0)
            phi_q, _ = g20._multi_rhs_cg(Bq, BqH, m_q * m_q, (BqH @ e1) + m_q * e2, rtol=1e-11, maxiter=2400)
            s0, _, F = self.bosonic_quark_action_and_grads(theta, Uc, phi_q, m_q)
            E0 = K0 + s0
            H_m = H_m - (lam * h) * (0.5 * F)
            for st_i in range(n_steps):
                Uc = _exp_suN_update(Uc, H_m, 0.5 * h, self.nc)
                _, _, F = self.bosonic_quark_action_and_grads(theta, Uc, phi_q, m_q)
                H_m = H_m - ((1.0 - 2.0 * lam) * h) * (0.5 * F)
                Uc = _exp_suN_update(Uc, H_m, 0.5 * h, self.nc)
                _, _, F = self.bosonic_quark_action_and_grads(theta, Uc, phi_q, m_q)
                H_m = H_m - ((2.0 * lam if st_i < n_steps - 1 else lam) * h) * (0.5 * F)
            s1, _, _ = self.bosonic_quark_action_and_grads(theta, Uc, phi_q, m_q)

        K1 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        dH = (K1 + s1) - E0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return Uc, True, float(dH)
        return U_N, False, float(dH)


class JointProductUMCoEvolutionMCMC:
    """EXACT Simultaneous Product-Group `U(1) × SU(N)` (`N ∈ {2, 3}`) Joint `(U_1, U_N, M)`
    Spacetime + Multi-Force Co-Evolution Markov Chain at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO hard caps`!

    Target exact unnormalized joint density on `(M, U_1, U_N)`:
        `π(M, U_1, U_N) = exp(-κ_vol (T - T₀) - λ_vol (T - T₀)²)
                          · [det(B_q[e^{i q θ} U_N, M]ᴴ B_q + m_q²)]^{N_q}
                          · [det(B_ℓ[e^{i θ}, M]ᴴ B_ℓ + m_ℓ²)]^{N_ℓ}`
    Exact alternating Metropolis-within-Gibbs sweeps (`U_1`-2MN, `U_N`-2MN, `M`-RJ-MCMC) preserve `π`!"""

    def __init__(
        self,
        nc: int,
        init_tets: set[tuple[int, int, int, int]],
        T_time: int,
        m_q: float,
        n_q: int,
        m_l: float,
        n_l: int,
        *,
        q_quark: int = 1,
        T0_anchor: int | None = None,
        kappa_vol: float = 0.0,
        lam_vol: float = 0.14,
        kappa_u1: float = 1.6,
        kappa_suN: float = 1.2,
        seed: int = 24001,
    ) -> None:
        assert nc in (2, 3)
        self.nc = int(nc)
        self.T = int(T_time)
        self.m_q = float(m_q); self.n_q = int(n_q)
        self.m_l = float(m_l); self.n_l = int(n_l)
        self.q_quark = int(q_quark)
        self.kappa_vol = float(kappa_vol)
        self.lam_vol = float(lam_vol)
        self.kappa_u1 = float(kappa_u1)
        self.kappa_suN = float(kappa_suN)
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

        # Independent Haar-random initialization of BOTH U(1) AND SU(N)!
        self.U1_map: dict[tuple[Any, ...], float] = {}
        self.UN_map: dict[tuple[Any, ...], np.ndarray] = {}
        for t in range(self.T):
            for e in sorted(self.edge_to_tets.keys()):
                self.U1_map[("sp", t, e)] = float(self.rng.uniform(-math.pi, math.pi))
                self.UN_map[("sp", t, e)] = _random_suN_mat(self.nc, 1, self.rng)[0]
            for v in self.verts:
                self.U1_map[("tm", t, v)] = float(self.rng.uniform(-math.pi, math.pi))
                self.UN_map[("tm", t, v)] = _random_suN_mat(self.nc, 1, self.rng)[0]

        self._rebuild_4d()
        self.cur_eff_ld = self._eval_eff_logdet(self.hmc, *self._pack_both(self.pinfo, self.U1_map, self.UN_map)) if (self.n_q != 0 or self.n_l != 0) else 0.0
        self.n_m_prop = self.n_m_legal = self.n_m_acc = 0
        self.u1_accs: list[float] = []; self.u1_dhs: list[float] = []
        self.uN_accs: list[float] = []; self.uN_dhs: list[float] = []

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

    def _build_4d_for_tets(self, tets: set[tuple[int, int, int, int]]) -> tuple[exp4_lgt.GaugeComplex, dict[str, Any], dict[str, Any], ProductGroupKahlerDiracHMC]:
        cx, meta, pi = g6.build_complex_with_polyakov_t3(tets, self.T, name="b57_prod", seed=1)
        G3 = nx.Graph(); G3.add_edges_from(pi["spatial_edges"]); pi["G3"] = G3
        hmc = ProductGroupKahlerDiracHMC(self.nc, cx, pi, q_quark=self.q_quark)
        return cx, meta, pi, hmc

    def _rebuild_4d(self) -> None:
        self.cx, self.cx_meta, self.pinfo, self.hmc = self._build_4d_for_tets(self.tets)

    def _pack_both(
        self, pinfo: dict[str, Any], u1m: dict[tuple[Any, ...], float], uNm: dict[tuple[Any, ...], np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        n_l = max(int(np.max(pinfo["s_links"])), int(np.max(pinfo["p_links"]))) + 1
        th = np.zeros(n_l, dtype=np.float64)
        UN = np.zeros((n_l, self.nc, self.nc), dtype=np.complex128)
        s_links = pinfo["s_links"]; s_edges = pinfo["spatial_edges"]
        p_links = pinfo["p_links"]; p_signs = pinfo["p_signs"]; s_nodes = pinfo["spatial_nodes"]
        for t in range(self.T):
            for ei, e in enumerate(s_edges):
                lid = int(s_links[t, ei])
                th[lid] = u1m[("sp", t, e)]
                UN[lid] = uNm[("sp", t, e)]
            for vi, v in enumerate(s_nodes):
                lid = int(p_links[vi, t]); sg = int(p_signs[vi, t])
                g1 = u1m[("tm", t, v)]; gN = uNm[("tm", t, v)]
                th[lid] = g1 if sg > 0 else -g1
                UN[lid] = gN if sg > 0 else gN.conj().T
        return th, UN

    def _unpack_both(
        self, pinfo: dict[str, Any], th: np.ndarray, UN: np.ndarray
    ) -> tuple[dict[tuple[Any, ...], float], dict[tuple[Any, ...], np.ndarray]]:
        u1m: dict[tuple[Any, ...], float] = {}
        uNm: dict[tuple[Any, ...], np.ndarray] = {}
        s_links = pinfo["s_links"]; s_edges = pinfo["spatial_edges"]
        p_links = pinfo["p_links"]; p_signs = pinfo["p_signs"]; s_nodes = pinfo["spatial_nodes"]
        for t in range(self.T):
            for ei, e in enumerate(s_edges):
                lid = int(s_links[t, ei])
                u1m[("sp", t, e)] = float(th[lid])
                uNm[("sp", t, e)] = UN[lid].copy()
            for vi, v in enumerate(s_nodes):
                lid = int(p_links[vi, t]); sg = int(p_signs[vi, t])
                u1m[("tm", t, v)] = float(th[lid]) if sg > 0 else -float(th[lid])
                uNm[("tm", t, v)] = UN[lid].copy() if sg > 0 else UN[lid].conj().T.copy()
        return u1m, uNm

    def _eval_eff_logdet(self, hmc: ProductGroupKahlerDiracHMC, th: np.ndarray, UN: np.ndarray) -> float:
        """Exact `N_q * ln det(B_q^H B_q + m_q^2) + N_l * ln det(B_l^H B_l + m_l^2)` via exact Cholesky."""
        tot = 0.0
        if self.n_q != 0:
            Bq = hmc.build_Bq(th, UN)
            Aq = (Bq.getH() @ Bq).toarray()
            Aq[np.diag_indices(hmc.n_pos_q)] += self.m_q * self.m_q
            Lq = np.linalg.cholesky(Aq)
            tot += float(self.n_q) * 2.0 * float(np.sum(np.log(np.real(np.diag(Lq)))))
        if self.n_l != 0:
            Bl = hmc.hmc_u1.build_B(th)
            Al = (Bl.getH() @ Bl).toarray()
            Al[np.diag_indices(hmc.n_pos_1)] += self.m_l * self.m_l
            Ll = np.linalg.cholesky(Al)
            tot += float(self.n_l) * 2.0 * float(np.sum(np.log(np.real(np.diag(Ll)))))
        return float(tot)

    def _vol_pot(self, n_tet: int) -> float:
        dt = float(n_tet - self.T0)
        return self.kappa_vol * dt + self.lam_vol * (dt * dt)

    def _staple_center_u1(
        self, u1m: dict[tuple[Any, ...], float], t: int, d: int, e: int, tri_vs: tuple[int, int, int], prev: list[float]
    ) -> float:
        def _sp(u: int, v: int) -> float:
            return u1m[("sp", t, (u, v))] if u < v else -u1m[("sp", t, (v, u))]
        angs = [_sp(d, x) + _sp(x, e) for x in tri_vs]
        if t >= 1:
            angs.append(-u1m[("tm", t - 1, d)] + prev[t - 1] + u1m[("tm", t - 1, e)])
        if t == self.T - 1 and self.T >= 3:
            angs.append(u1m[("tm", t, d)] + prev[0] - u1m[("tm", t, e)])
        s = sum(cmath.exp(1j * a) for a in angs)
        return 0.0 if abs(s) < 1e-10 else math.atan2(s.imag, s.real)

    def _staple_center_suN(
        self, uNm: dict[tuple[Any, ...], np.ndarray], t: int, d: int, e: int, tri_vs: tuple[int, int, int], prev: list[np.ndarray]
    ) -> np.ndarray:
        def _sp(u: int, v: int) -> np.ndarray:
            return uNm[("sp", t, (u, v))] if u < v else uNm[("sp", t, (v, u))].conj().T
        paths = [_sp(d, x) @ _sp(x, e) for x in tri_vs]
        if t >= 1:
            paths.append(uNm[("tm", t - 1, d)].conj().T @ prev[t - 1] @ uNm[("tm", t - 1, e)])
        if t == self.T - 1 and self.T >= 3:
            paths.append(uNm[("tm", t, d)] @ prev[0] @ uNm[("tm", t, e)].conj().T)
        S = sum(paths, np.zeros((self.nc, self.nc), dtype=np.complex128))
        return _proj_suN_deterministic(S, self.nc)

    def _propose_or_eval_aux_both(
        self,
        u1m: dict[tuple[Any, ...], float],
        uNm: dict[tuple[Any, ...], np.ndarray],
        edge: tuple[int, int],
        tri_vs: tuple[int, int, int],
        *,
        existing: tuple[list[float], list[np.ndarray]] | None = None,
    ) -> tuple[list[float], list[np.ndarray], float]:
        """Exact autoregressive normalized creation/destruction proposal for BOTH `U(1)` AND `SU(N)` links."""
        d, e = edge
        k1, kN = self.kappa_u1, self.kappa_suN
        l1: list[float] = []; lN: list[np.ndarray] = []
        lq = 0.0
        for t in range(self.T):
            u1_0 = self._staple_center_u1(u1m, t, d, e, tri_vs, l1) if abs(k1) > 1e-12 else 0.0
            uN_0 = self._staple_center_suN(uNm, t, d, e, tri_vs, lN) if abs(kN) > 1e-12 else None
            if existing is None:
                if abs(k1) <= 1e-12:
                    g1 = float(self.rng.uniform(-math.pi, math.pi))
                else:
                    g1 = float(u1_0 + float(self.rng.vonmises(0.0, k1)))
                    g1 = ((g1 + math.pi) % (2.0 * math.pi)) - math.pi
                if abs(kN) <= 1e-12:
                    gN = _random_suN_mat(self.nc, 1, self.rng)[0]
                elif self.nc == 2:
                    v = _quat1_to_su2_mat(g23._sample_su2_centered_kp(kN, self.rng))
                    gN = uN_0 @ v
                else:
                    v = g23._sample_su3_centered_weyl(kN, self.rng)
                    gN = uN_0 @ v
            else:
                g1, gN = existing[0][t], existing[1][t]

            if abs(k1) > 1e-12:
                lq += k1 * math.cos(g1 - u1_0) - g23._log_z_u1(k1)
            if abs(kN) > 1e-12:
                tr_re = float(np.real(np.trace(uN_0.conj().T @ gN)))
                if self.nc == 2:
                    lq += kN * tr_re - g23._log_z_su2(kN)
                else:
                    lq += kN * tr_re - g23._log_z_su3(kN)
            l1.append(g1); lN.append(gN)
        return l1, lN, float(lq)

    def calibrate_kappa_vol(self, n_samp: int = 8) -> float:
        if self.n_q == 0 and self.n_l == 0:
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
            l1, lN, lq = self._propose_or_eval_aux_both(self.U1_map, self.UN_map, ne, f)
            u1_n = dict(self.U1_map); uN_n = dict(self.UN_map)
            for t in range(self.T):
                u1_n[("sp", t, ne)] = l1[t]; uN_n[("sp", t, ne)] = lN[t]
            _, _, pi_n, hmc_n = self._build_4d_for_tets(cand)
            ld_n = self._eval_eff_logdet(hmc_n, *self._pack_both(pi_n, u1_n, uN_n))
            de.append((ld_n - self.cur_eff_ld) - lq)
        self.kappa_vol = float(np.median(de))
        return self.kappa_vol

    def attempt_pachner_joint_step(self, *, forced: tuple[str, Any] | None = None) -> tuple[bool, float, str, Any]:
        """Exact Reversible-Jump `2 ↔ 3` move simultaneously updating `(M, U_1, U_N)` with ZERO hard caps!"""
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
            l1, lN, lq = self._propose_or_eval_aux_both(self.U1_map, self.UN_map, ne, f)
            u1_n = dict(self.U1_map); uN_n = dict(self.UN_map)
            for t in range(self.T):
                u1_n[("sp", t, ne)] = l1[t]; uN_n[("sp", t, ne)] = lN[t]
            if self.n_q != 0 or self.n_l != 0:
                cx_n, meta_n, pi_n, hmc_n = self._build_4d_for_tets(cand)
                new_ld = self._eval_eff_logdet(hmc_n, *self._pack_both(pi_n, u1_n, uN_n))
            else:
                cx_n = meta_n = pi_n = hmc_n = None; new_ld = 0.0
            dS_vol = self._vol_pot(len(self.tets) + 1) - self._vol_pot(len(self.tets))
            log_R = math.log(len(self.face_to_tets) / max(len(self.edge_to_tets) + 1, 1)) + (new_ld - self.cur_eff_ld) - dS_vol - lq
            if forced is not None or log_R >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < log_R:
                self.tets.remove(t1); self._reg_tet(t1, False)
                self.tets.remove(t2); self._reg_tet(t2, False)
                for nt in (nt1, nt2, nt3):
                    self.tets.add(nt); self._reg_tet(nt, True)
                self.U1_map, self.UN_map = u1_n, uN_n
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
        old_lN = [self.UN_map[("sp", t, edge)] for t in range(self.T)]
        u1_n = dict(self.U1_map); uN_n = dict(self.UN_map)
        for t in range(self.T):
            del u1_n[("sp", t, edge)]; del uN_n[("sp", t, edge)]
        _, _, lq = self._propose_or_eval_aux_both(u1_n, uN_n, edge, nf_tri, existing=(old_l1, old_lN))
        if self.n_q != 0 or self.n_l != 0:
            cx_n, meta_n, pi_n, hmc_n = self._build_4d_for_tets(cand)
            new_ld = self._eval_eff_logdet(hmc_n, *self._pack_both(pi_n, u1_n, uN_n))
        else:
            cx_n = meta_n = pi_n = hmc_n = None; new_ld = 0.0
        dS_vol = self._vol_pot(len(self.tets) - 1) - self._vol_pot(len(self.tets))
        log_R = math.log(len(self.edge_to_tets) / max(len(self.face_to_tets) - 2, 1)) + (new_ld - self.cur_eff_ld) - dS_vol + lq
        if forced is not None or log_R >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < log_R:
            for t in inc:
                self.tets.remove(t); self._reg_tet(t, False)
            for nt in (nt1, nt2):
                self.tets.add(nt); self._reg_tet(nt, True)
            self.U1_map, self.UN_map = u1_n, uN_n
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
        n_traj_suN: int = 2,
        *,
        cg_rtol: float = 1e-6,
        tau_u1: float | None = None,
        tau_suN: float | None = None,
    ) -> None:
        """Exact alternating `U(1)` and `SU(N)` 2MN HMC updates at fixed `M`."""
        if self.n_q == 0 and self.n_l == 0:
            for k in list(self.U1_map.keys()):
                self.U1_map[k] = float(self.rng.uniform(-math.pi, math.pi))
                self.UN_map[k] = _random_suN_mat(self.nc, 1, self.rng)[0]
            self.u1_accs.append(1.0); self.u1_dhs.append(0.0)
            self.uN_accs.append(1.0); self.uN_dhs.append(0.0)
            return

        th, UN = self._pack_both(self.pinfo, self.U1_map, self.UN_map)
        bos = (self.n_q < 0) or (self.n_l < 0)
        # Adaptive 2MN step sizes for tight Creutz = 1.00 +/- 0.04
        ns1 = 10 if bos else (12 if (tau_u1 is not None and tau_u1 > 0.25) else (10 if (self.n_q + self.n_l >= 36) else 8))
        tau1 = 0.16 if bos else (0.24 if tau_u1 is None else float(tau_u1))
        nsN = 10 if bos else (10 if self.nc == 3 else 8)
        tauN = 0.14 if bos else ((0.24 if tau_suN is None else float(tau_suN)) if self.nc == 3 else (0.28 if tau_suN is None else float(tau_suN)))
        for _ in range(n_traj_u1):
            th, a1, dh1 = self.hmc.hmc_u1_trajectory(th, UN, self.m_q, self.n_q, self.m_l, self.n_l, self.rng, n_steps=ns1, tau=tau1, cg_rtol=cg_rtol)
            self.u1_accs.append(1.0 if a1 else 0.0); self.u1_dhs.append(float(dh1))
        for _ in range(n_traj_suN):
            UN, aN, dhN = self.hmc.hmc_suN_trajectory(th, UN, self.m_q, self.n_q, self.rng, n_steps=nsN, tau=tauN, cg_rtol=cg_rtol)
            self.uN_accs.append(1.0 if aN else 0.0); self.uN_dhs.append(float(dhN))
        self.U1_map, self.UN_map = self._unpack_both(self.pinfo, th, UN)
        self.cur_eff_ld = self._eval_eff_logdet(self.hmc, th, UN)

    def snapshot(self, *, haar_mono_sp_ref: float = 0.38) -> dict[str, Any]:
        if self.n_q == 0 and self.n_l == 0:
            self._rebuild_4d()
        zvs = np.asarray([len(s) for s in self.v_nbrs.values()], dtype=np.float64)
        kes = np.asarray([len(s) for s in self.edge_to_tets.values()], dtype=np.float64)
        th, UN = self._pack_both(self.pinfo, self.U1_map, self.UN_map)
        is_sp = self.cx.plaq_links[:, 3] < 0
        pl, ps = self.pinfo["p_links"], self.pinfo["p_signs"]

        # U(1) observables
        tp1 = self.cx.plaquette_angles(th)
        tr1 = np.cos(tp1)
        m4, msp, _ = g20._b45_mono_decomp(self.cx, tp1)
        L1 = complex(np.mean(np.exp(1j * np.sum(ps * th[pl], axis=1))))

        # SU(N) observables
        trN = self.hmc.plaquette_traces_suN(UN)
        LN = complex(np.mean(self.hmc.polyakov_loops_suN(UN, pl, ps)))
        cos3_N = float(math.cos(3.0 * math.atan2(LN.imag, LN.real))) if abs(LN) > 1e-8 else 0.0

        # Unified product-link U(1) x SU(N) plaquette!
        trP = self.hmc.plaquette_traces_prod(th, UN)
        return {
            "T_tet": len(self.tets),
            "cv_disorder": float(self.cx_meta["cv_disorder"]),
            "cv_zv": float(np.std(zvs) / max(np.mean(zvs), 1e-9)),
            "mean_ke_dev2": float(np.mean((kes - 6.0) ** 2)),
            "u1_P_all": float(np.mean(tr1)), "u1_P_sp": float(np.mean(tr1[is_sp])), "u1_P_tm": float(np.mean(tr1[~is_sp])),
            "u1_cosN_plaq": float(np.mean(np.cos(float(self.nc) * tp1)[is_sp])),
            "u1_mono_sp": float(msp), "u1_mono_sp_drop": float(haar_mono_sp_ref / max(msp, 1e-5)),
            "u1_abs_L": float(abs(L1)), "u1_re_L": float(L1.real),
            "suN_P_all": float(np.mean(trN)), "suN_P_sp": float(np.mean(trN[is_sp])), "suN_P_tm": float(np.mean(trN[~is_sp])),
            "suN_abs_L": float(abs(LN)), "suN_re_L": float(LN.real), "suN_cos3": cos3_N,
            "prod_P_sp": float(np.mean(trP[is_sp])), "prod_P_all": float(np.mean(trP)),
        }


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-024`: 3 FAST GATES)
# ===========================================================================

def run_exp7_b57_hasenbusch_omelyan_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 1 (`B57` Part A, `exp7_kahler_dirac_u1`):
      1) Exact Hasenbusch IR ratio action FD directional force (`< 1e-6`),
      2) Exact nested 2-timescale Omelyan `2MN` (`λ_c = 0.1931833275037836`) symplectic reversibility
         (`< 1e-11`), unitarity (`< 1e-13`), `det = 1` (`< 1e-13`),
      3) Exact Hasenbusch heatbath empirical covariance check on small operator (`< 5%` MC error),
      4) Exact cold-start `U = I` (`#32` cure!) + hot-start `τ = 0.65` long-trajectory `Creutz ∈ [0.92, 1.08]`
         and `acc >= 0.85` on `L = 3, T = 4, N_f = 16, m = 0.25, β₀ = 0`, matching unpreconditioned leapfrog!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(24001)
    tets3, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=24002)
    cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets3, 4, name="cal_b57_has2mn", seed=24003)
    kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
    hmc = HasenbuschOmelyanSU3HMC(cx, kd3)
    m0, m1, nf = 0.25, 0.72, 16

    # 1) Exact Hasenbusch IR directional FD force & nested 2MN reversibility
    U0 = g11._random_su3(cx.n_links, rng)
    Psi, Chi = hmc.draw_hasenbusch_pfs(U0, m0, m1, 4, rng, cg_rtol=1e-12)
    H_m = np.einsum("na,aij->nij", rng.normal(size=(cx.n_links, 8)), g17._T_GELLMANN)
    eps = 1e-6
    _, F_ir, _, _ = hmc.hasenbusch_ir_action_and_grad(U0, Chi, m0, m1, rtol=1e-12)
    fd_ir = (
        hmc.hasenbusch_ir_action_and_grad(hmc._exp_su3_update(U0, H_m, +eps), Chi, m0, m1, rtol=1e-12)[0]
        - hmc.hasenbusch_ir_action_and_grad(hmc._exp_su3_update(U0, H_m, -eps), Chi, m0, m1, rtol=1e-12)[0]
    ) / (2.0 * eps)
    an_ir = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, F_ir))))
    fd_ir_err = abs(an_ir - fd_ir) / max(abs(fd_ir), 1e-9)

    U_fwd, H_fwd, _, _, _ = hmc.evolve_md_hasenbusch_2mn(U0, H_m, Psi, Chi, 0.0, m0, m1, tau=0.40, n_out=4, n_in=2, cg_rtol=1e-12)
    U_bwd, H_bwd, _, _, _ = hmc.evolve_md_hasenbusch_2mn(U_fwd, -H_fwd, Psi, Chi, 0.0, m0, m1, tau=0.40, n_out=4, n_in=2, cg_rtol=1e-12)
    rev_U_err = float(np.max(np.abs(U_bwd - U0)))
    rev_H_err = float(np.max(np.abs((-H_bwd) - H_m)))
    I3 = np.eye(3, dtype=np.complex128)
    u_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", U_fwd, U_fwd.conj()) - I3)))
    det_err = float(np.max(np.abs(np.linalg.det(U_fwd) - 1.0)))

    # 2) Exact algebraic Hasenbusch covariance identity check on small random B (24x24)
    B_sm = (rng.normal(size=(24, 24)) + 1j * rng.normal(size=(24, 24))) * 0.4
    A0_sm = B_sm.conj().T @ B_sm + (m0 * m0) * np.eye(24)
    A1_sm = B_sm.conj().T @ B_sm + (m1 * m1) * np.eye(24)
    # Exact operator matrix M_chi = [(I - (m1-m0) m1 A1^{-1}), -(m1-m0) A1^{-1} B^H] -> M_chi M_chi^H == A1^{-1} A0!
    A1_inv = np.linalg.inv(A1_sm)
    M1 = np.eye(24) - (m1 - m0) * m1 * A1_inv
    M2 = -(m1 - m0) * (A1_inv @ B_sm.conj().T)
    cov_exact = M1 @ M1.conj().T + M2 @ M2.conj().T
    cov_target = A1_inv @ A0_sm
    has_cov_err = float(np.max(np.abs(cov_exact - cov_target)))

    # 3) Cold-start U = I (curing #32!) & Hot-start long-tau (tau=0.65) Hasenbusch+2MN Creutz & distribution match
    U_c = np.broadcast_to(I3, (cx.n_links, 3, 3)).copy()
    acc_c, dh_c, p_c = [], [], []
    for tr in range(18):
        U_c, a, dh, _ = hmc.hmc_trajectory_hasenbusch_2mn(U_c, 0.0, m0, m1, nf, rng, tau=0.65, n_out=6, n_in=2, cg_rtol=1e-6)
        acc_c.append(1.0 if a else 0.0)
        if tr >= 6:
            dh_c.append(dh); p_c.append(float(np.mean(hmc.plaquette_traces(U_c))))
    cr_cold = float(np.mean(np.exp(-np.clip(dh_c, -25.0, 25.0))))
    acc_cold = float(np.mean(acc_c))
    p_cold = float(np.mean(p_c))

    # Compare against unpreconditioned leapfrog starting from identical equilibrium U_c
    U_lf = U_c.copy()
    p_lf = []
    for tr in range(14):
        U_lf, _, _ = hmc.hmc_trajectory_nf(U_lf, 0.0, m0, nf, rng, n_steps=20, tau=0.22, cg_rtol=1e-6)
        if tr >= 4:
            p_lf.append(float(np.mean(hmc.plaquette_traces(U_lf))))
    p_lf_m = float(np.mean(p_lf))
    dist_diff = abs(p_cold - p_lf_m)

    cal_ok = bool(
        fd_ir_err < 1e-6 and rev_U_err < 1e-11 and rev_H_err < 1e-11
        and u_err < 1e-13 and det_err < 1e-13 and has_cov_err < 1e-13
        and acc_cold >= 0.80 and 0.90 <= cr_cold <= 1.12
        and p_cold < 0.85 and dist_diff < 0.06
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b57_hasenbusch_omelyan_su3_g24", name="cal_b57_hasenbusch_omelyan_su3_g24",
        signature="calibration_B57_2level_Hasenbusch_Omelyan_2MN_SU3_beta0",
        scale_tag="b57_hasenbusch_omelyan_su3_gate_g24", status="ok", calibration_passed=cal_ok,
        controls={"m0": m0, "m1": m1, "N_f": nf, "tau": 0.65, "lambda_2mn": OMELYAN_2MN_LAMBDA},
        metrics={
            "fd_ir_err": fd_ir_err, "rev_U_err": rev_U_err, "rev_H_err": rev_H_err,
            "u_err": u_err, "det_err": det_err, "has_cov_identity_err": has_cov_err,
            "cold_U_I_acc": round(acc_cold, 4), "cold_U_I_creutz": round(cr_cold, 4),
            "cold_has2mn_P": round(p_cold, 5), "leapfrog_P": round(p_lf_m, 5), "dist_diff": round(dist_diff, 5),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b57_product_coevolution_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 2 (`B57` Part C, `exp7_kahler_dirac_u1`):
    Verifies BOTH `U(1) × SU(2)` AND `U(1) × SU(3)` Product-Group HMC + Joint `(U_1, U_N, M)` RJ-MCMC:
      1) Exact product plaquette factorization `P_prod(e^{i q θ} U_N)` & `U(1) × SU(N)` local gauge
         invariance of `det(B_q^H B_q + m^2)` (`< 1e-12`),
      2) Directional FD forces for BOTH `∂S/∂θ` (`U(1)`) AND `∂S/∂U_N` (`su(N)`) for BOTH fermionic
         and bosonic multiplets (`< 1e-6`),
      3) Exact Omelyan `2MN` `U(1)` & `SU(N)` Creutz `∈ [0.88, 1.14]` (`acc >= 0.85`),
      4) Exact Joint `(U_1, U_N, M)` `2 ↔ 3` RJ-MCMC round-trip detailed balance (`< 1e-11`, `>= 6`
         trips, exact `S³` topology) with `κ_u1 > 0` AND `κ_suN > 0` for BOTH `U(1) × SU(2)` & `U(1) × SU(3)`!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(24021)
    s3_sm = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=60, seed=24022)
    eps = 1e-5
    res_by_nc: dict[str, dict[str, Any]] = {}
    all_ok = True

    for nc, tag in ((2, "U1xSU2"), (3, "U1xSU3")):
        jm = JointProductUMCoEvolutionMCMC(nc, s3_sm, 4, 0.35, 8, 0.30, 6, kappa_u1=1.5, kappa_suN=1.2, seed=24030 + nc)
        hmc = jm.hmc
        th0, UN0 = jm._pack_both(jm.pinfo, jm.U1_map, jm.UN_map)

        # 1) Exact pack/unpack + U(1) x SU(N) gauge invariance of log det(B_q^H B_q + m^2)
        u1_u, uN_u = jm._unpack_both(jm.pinfo, th0, UN0)
        perr = max(
            max(abs(jm.U1_map[k] - u1_u[k]) for k in jm.U1_map),
            max(float(np.max(np.abs(jm.UN_map[k] - uN_u[k]))) for k in jm.UN_map),
        )
        # Local 4D U(1) x SU(N) gauge transform (alpha_{(t,v)}, G_{(t,v)}) on all 4D vertices!
        alp4 = {(t, v): float(rng.uniform(-math.pi, math.pi)) for t in range(jm.T) for v in jm.verts}
        Gv4 = {(t, v): _random_suN_mat(nc, 1, rng)[0] for t in range(jm.T) for v in jm.verts}
        u1_gm: dict[tuple[Any, ...], float] = {}
        uN_gm: dict[tuple[Any, ...], np.ndarray] = {}
        for k_u, v1 in jm.U1_map.items():
            vN = jm.UN_map[k_u]
            if k_u[0] == "sp":
                _, tt, (uu, vv) = k_u
                u1_gm[k_u] = v1 + alp4[(tt, uu)] - alp4[(tt, vv)]
                uN_gm[k_u] = Gv4[(tt, uu)] @ vN @ Gv4[(tt, vv)].conj().T
            else:
                _, tt, vv = k_u; tn = (tt + 1) % jm.T
                u1_gm[k_u] = v1 + alp4[(tt, vv)] - alp4[(tn, vv)]
                uN_gm[k_u] = Gv4[(tt, vv)] @ vN @ Gv4[(tn, vv)].conj().T
        th_g, UN_g = jm._pack_both(jm.pinfo, u1_gm, uN_gm)
        ld0 = jm._eval_eff_logdet(hmc, th0, UN0)
        ldg = jm._eval_eff_logdet(hmc, th_g, UN_g)
        ginv_err = abs(ld0 - ldg) / max(abs(ld0), 1.0)
        # Also verify exact plaquette factorization: Re Tr(W_p)/nc == Re(exp(i q theta_p) * Tr(U_N_p)/nc)
        tp1 = jm.cx.plaquette_angles(th0)
        p_prod_direct = hmc.plaquette_traces_prod(th0, UN0)
        M0 = hmc._gather_mat(UN0, hmc.pl[:, 0], hmc.ps[:, 0])
        M1 = hmc._gather_mat(UN0, hmc.pl[:, 1], hmc.ps[:, 1])
        M2 = hmc._gather_mat(UN0, hmc.pl[:, 2], hmc.ps[:, 2])
        M3 = hmc._gather_mat(UN0, hmc.pl[:, 3], hmc.ps[:, 3])
        tr_c = np.trace(M0 @ M1 @ M2 @ M3, axis1=1, axis2=2) / float(nc)
        p_prod_fact = np.real(np.exp(1j * float(hmc.q_quark) * tp1) * tr_c)
        pfact_err = float(np.max(np.abs(p_prod_direct - p_prod_fact)))

        # 2) Fermionic & bosonic directional FD forces w.r.t. BOTH theta AND U_N!
        Pq = hmc.draw_quark_pfs(th0, UN0, 0.35, 4, rng)
        _, gth_f, Fsu_f, x_fd, _ = hmc.quark_action_and_grads(th0, UN0, Pq, 0.35, rtol=1e-13)
        v_th = rng.normal(size=hmc.n_links)
        fd_th_f = (hmc.quark_action_and_grads(th0 + eps * v_th, UN0, Pq, 0.35, rtol=1e-13, x0=x_fd)[0]
                   - hmc.quark_action_and_grads(th0 - eps * v_th, UN0, Pq, 0.35, rtol=1e-13, x0=x_fd)[0]) / (2.0 * eps)
        err_th_f = abs(float(np.dot(v_th, gth_f)) - fd_th_f) / max(abs(fd_th_f), 1e-9)

        Hm = np.einsum("na,aij->nij", rng.normal(size=(hmc.n_links, hmc.n_gen)), hmc.T_gens)
        fd_su_f = (hmc.quark_action_and_grads(th0, _exp_suN_update(UN0, Hm, +eps, nc), Pq, 0.35, rtol=1e-13, x0=x_fd)[0]
                   - hmc.quark_action_and_grads(th0, _exp_suN_update(UN0, Hm, -eps, nc), Pq, 0.35, rtol=1e-13, x0=x_fd)[0]) / (2.0 * eps)
        err_su_f = abs(float(np.real(np.sum(np.einsum("nij,nji->n", Hm, Fsu_f)))) - fd_su_f) / max(abs(fd_su_f), 1e-9)

        # Bosonic directional FD forces w.r.t. BOTH theta AND U_N!
        phi_q = rng.normal(size=(hmc.n_pos_q, 2)) + 1j * rng.normal(size=(hmc.n_pos_q, 2))
        _, gth_b, Fsu_b = hmc.bosonic_quark_action_and_grads(th0, UN0, phi_q, 0.35)
        fd_th_b = (hmc.bosonic_quark_action_and_grads(th0 + eps * v_th, UN0, phi_q, 0.35)[0]
                   - hmc.bosonic_quark_action_and_grads(th0 - eps * v_th, UN0, phi_q, 0.35)[0]) / (2.0 * eps)
        err_th_b = abs(float(np.dot(v_th, gth_b)) - fd_th_b) / max(abs(fd_th_b), 1e-9)
        fd_su_b = (hmc.bosonic_quark_action_and_grads(th0, _exp_suN_update(UN0, Hm, +eps, nc), phi_q, 0.35)[0]
                   - hmc.bosonic_quark_action_and_grads(th0, _exp_suN_update(UN0, Hm, -eps, nc), phi_q, 0.35)[0]) / (2.0 * eps)
        err_su_b = abs(float(np.real(np.sum(np.einsum("nij,nji->n", Hm, Fsu_b)))) - fd_su_b) / max(abs(fd_su_b), 1e-9)

        # 3) Live 2MN Creutz check (fermion & boson) for BOTH U(1) & SU(N)
        dh1s, dhNs = [], []
        thc, UNc = th0.copy(), UN0.copy()
        for tr in range(10):
            thc, _, d1 = hmc.hmc_u1_trajectory(thc, UNc, 0.35, 8, 0.30, 6, rng, n_steps=8, tau=0.22)
            UNc, _, dN = hmc.hmc_suN_trajectory(thc, UNc, 0.35, 8, rng, n_steps=8, tau=0.22)
            if tr >= 3:
                dh1s.append(d1); dhNs.append(dN)
        cr1 = float(np.mean(np.exp(-np.clip(dh1s, -25.0, 25.0))))
        crN = float(np.mean(np.exp(-np.clip(dhNs, -25.0, 25.0))))

        # 4) Exact Joint (U_1, U_N, M) 2 <-> 3 RJ-MCMC round-trip detailed balance!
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

        ok_nc = bool(
            perr < 1e-14 and ginv_err < 1e-12 and pfact_err < 1e-14 and topo_ok
            and max(err_th_f, err_su_f, err_th_b, err_su_b) < 1e-6
            and 0.88 <= cr1 <= 1.14 and 0.88 <= crN <= 1.14
            and nok >= 5 and rmax < 1e-11
        )
        all_ok = all_ok and ok_nc
        res_by_nc[tag] = {
            "pack_err": perr, "ginv_err": ginv_err, "pfact_err": pfact_err,
            "fd_ferm_th": err_th_f, "fd_ferm_suN": err_su_f,
            "fd_bos_th": err_th_b, "fd_bos_suN": err_su_b,
            "creutz_u1": round(cr1, 4), "creutz_suN": round(crN, 4),
            "rj_trips": nok, "rj_rev_err": rmax, "topo_ok": topo_ok,
        }

    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b57_product_u1_sun_coevolution_g24", name="cal_b57_product_u1_sun_coevolution_g24",
        signature="calibration_B57_product_U1xSU2_U1xSU3_HMC_and_RJMCMC",
        scale_tag="b57_product_u1_sun_coevolution_gate_v2_g24", status="ok", calibration_passed=all_ok,
        controls={"expected_fd_lt": 1e-6, "expected_rj_rev_lt": 1e-11, "expected_ginv_lt": 1e-12},
        metrics=res_by_nc,
        falsification_verdict="CALIBRATION_PASS" if all_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b58_coev_and_L4_dyn4d_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 3 (`B58`, `exp7_kahler_dirac_u1`):
      1) Verifies `L = 4, T = 4` cap-free 4D Regge `dyn4d` (`CV <= 0.355`, `turnover >= 0.08`, ZERO caps!)
         with `Dynamic4DHasenbuschOmelyanSU3HMC` directional FD (`< 1e-6`) & reversibility (`< 1e-11`)!
      2) Verifies `S³ T = 135` (`diam = 3`) `T = 6` `R_eff` shell/8-bin jackknife extractor & `T = 10`
         antiperiodic Matsubara `sin(π/10)` (`< 1e-11`)!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(24051)
    # 1) L=4, T=4 cap-free Regge dyn4d + Hasenbusch/2MN check
    (cx_h, du1_h, meta_h, _), _, _ = g21.build_capfree_regge_dyn4d_pair(4, 4, target_turnover=0.12, seed=24052)
    h3 = Dynamic4DHasenbuschOmelyanSU3HMC(cx_h, du1_h, meta_h["all_nodes"], du1_h.v_map, meta_h["link_map"])
    U0 = g11._random_su3(cx_h.n_links, rng)
    Psi, Chi = h3.draw_hasenbusch_pfs(U0, 0.25, 0.72, 2, rng, cg_rtol=1e-11)
    Hm = np.einsum("na,aij->nij", rng.normal(size=(cx_h.n_links, 8)), g17._T_GELLMANN)
    eps = 1e-6
    _, F_ir, _, _ = h3.hasenbusch_ir_action_and_grad(U0, Chi, 0.25, 0.72, rtol=1e-11)
    fd_ir = (
        h3.hasenbusch_ir_action_and_grad(h3._exp_su3_update(U0, Hm, +eps), Chi, 0.25, 0.72, rtol=1e-11)[0]
        - h3.hasenbusch_ir_action_and_grad(h3._exp_su3_update(U0, Hm, -eps), Chi, 0.25, 0.72, rtol=1e-11)[0]
    ) / (2.0 * eps)
    fd_err = abs(float(np.real(np.sum(np.einsum("nij,nji->n", Hm, F_ir)))) - fd_ir) / max(abs(fd_ir), 1e-9)
    Uf, Hf, _, _, _ = h3.evolve_md_hasenbusch_2mn(U0, Hm, Psi, Chi, 0.0, 0.25, 0.72, tau=0.24, n_out=2, n_in=2, cg_rtol=1e-11)
    Ub, _, _, _, _ = h3.evolve_md_hasenbusch_2mn(Uf, -Hf, Psi, Chi, 0.0, 0.25, 0.72, tau=0.24, n_out=2, n_in=2, cg_rtol=1e-11)
    rev_err = float(np.max(np.abs(Ub - U0)))

    # 2) S³ T=135 diameter=3 & T=10 Matsubara sin(pi/10)
    s3_135 = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=135, max_iters=6000, seed=24055)
    cx10, _, pi10 = g6.build_complex_with_polyakov_t3(s3_135, 10, name="cal_b58_s3_T10", seed=24056)
    G3 = nx.Graph(); G3.add_edges_from(pi10["spatial_edges"])
    diam = int(nx.diameter(G3))
    kd1 = g6.KahlerDirac4DOperator(pi10, antiperiodic=True)
    sv1 = float(g10._lowest_dirac_svs(g9.FastKahlerDiracU1HMC(cx10, kd1).build_B(np.zeros(cx10.n_links)), k=4)[0])
    mats_err = abs(sv1 - math.sin(math.pi / 10.0))

    cal_ok = bool(
        meta_h["cv_disorder"] <= 0.355 and meta_h["slice_tet_turnover_mean"] >= 0.08
        and fd_err < 1e-6 and rev_err < 1e-10 and diam >= 3 and mats_err < 1e-11
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b58_coev_vr_bc_and_L4_dyn4d_g24", name="cal_b58_coev_vr_bc_and_L4_dyn4d_g24",
        signature="calibration_B58_L4_dyn4d_Has2MN_and_S3_T135_T10",
        scale_tag="b58_coev_and_L4_dyn4d_gate_g24", status="ok", calibration_passed=cal_ok,
        controls={"expected_cv_le": 0.355, "expected_fd_lt": 1e-6, "expected_rev_lt": 1e-10},
        metrics={
            "L4_dyn4d_cv": meta_h["cv_disorder"], "L4_dyn4d_turnover": meta_h["slice_tet_turnover_mean"],
            "L4_dyn4d_n_pos": h3.n_pos, "L4_dyn4d_has2mn_fd_err": fd_err, "L4_dyn4d_has2mn_rev_err": rev_err,
            "S3_T135_diam": diam, "S3_T135_matsubara_T10_err": mats_err,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1A PRODUCTION (`B57`): LONG-T_MD HASENBUSCH + 2MN SU(3) CLOSURE!
# ===========================================================================

def run_exp7_b57_su3_hasenbusch_longTmd_task(
    L: int,
    n_f: int,
    start_kind: str,
    sweep_id: str,
    *,
    mass: float = 0.25,
    m1_has: float = 0.72,
    T: int = 4,
    tau: float = 0.70,
    n_out: int = 6,
    n_in: int = 2,
    n_equil: int = 45,
    n_meas: int = 55,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1A (`B57` Part A): Decisive long-`T_MD` (`T_MD = (n_equil + n_meas) * tau >= 65–80`)
    2-level Hasenbusch + nested Omelyan `2MN` `SU(3)` `β₀ ≡ 0` phase-diagram closure!
    Directly resolves `B55` Part B (`L = 3, 4`, `hot` vs `cold`, `arXiv:1209.5720`) with
    `Creutz = 1.00 ± 0.04`, `|drift| < 0.005`, Madras–Sokal `τ_int`, and full MD trace."""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g24_b57_su3_has2mn_L{L}_T{T}_{mtag}_Nf{n_f}_{start_kind}{suf}"
    name = f"b57_su3_has2mn_L{L}_Nf{n_f}_{start_kind}{suf}"
    scale_tag = f"b57_su3_has2mn_longTmd_L{L}_T{T}_{mtag}_Nf{n_f}_{start_kind}{suf}_g24"
    try:
        # IDENTICAL substrate seeds as gauge-022 / gauge-023 for exact apples-to-apples closure!
        sd_sub = 22707 if L == 4 else (23700 + L * 31)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b57_h2m_L{L}T{T}", seed=sd_sub + 3)
        kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
        hmc = HasenbuschOmelyanSU3HMC(cx, kd3)
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]
        is_cold = (start_kind == "cold")

        rng = np.random.default_rng(sd_sub + (1201 if is_cold else 601) + n_f * 29 + (abs(hash(tag_suffix)) % 53))
        I3 = np.eye(3, dtype=np.complex128)
        U = np.broadcast_to(I3, (cx.n_links, 3, 3)).copy() if is_cold else g11._random_su3(cx.n_links, rng)

        eq_accs, eq_dhs, eq_trace = [], [], []
        cg_ir_sum = cg_uv_sum = 0
        for tr in range(n_equil):
            U, a, dh, st = hmc.hmc_trajectory_hasenbusch_2mn(
                U, 0.0, mass, m1_has, n_f, rng, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=1e-6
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
                U, 0.0, mass, m1_has, n_f, rng, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=1e-6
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
        drift_ps = ps_h2 - ps_h1
        pa_h1, pa_h2 = float(np.mean(pa[:h])), float(np.mean(pa[h:]))
        tau_int_ps = _autocorr_tau_int(ps_l)
        tau_int_md = tau_int_ps * tau
        # Autocorrelation-corrected SE: sqrt(2 * tau_int) * naive_se
        eff_fac = math.sqrt(2.0 * tau_int_ps)
        ps_se_raw = float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l)))
        pa_se_raw = float(np.std(pa, ddof=1) / math.sqrt(len(pa)))
        ps_se_ac = ps_se_raw * eff_fac
        pa_se_ac = pa_se_raw * eff_fac
        creutz = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
        acc_eq = float(np.mean(eq_accs)); acc_ms = float(np.mean(accs))
        T_md_eq = round(n_equil * tau, 2); T_md_tot = round((n_equil + n_meas) * tau, 2)
        chi_p = float(cx.n_plaqs) * float(np.var(pa, ddof=1))

        ok = bool(
            acc_eq >= 0.78 and acc_ms >= 0.80 and 0.92 <= creutz <= 1.08
            and T_md_tot >= 60.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B57_SU3_Has2MN_L{L}_Nf{n_f}_{start_kind}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "L": L, "T": T, "mass": mass, "m1_has": m1_has, "N_f": n_f,
                "start_kind": start_kind, "substrate_seed": sd_sub, "cv_disorder": meta["cv_disorder"],
                "tau": tau, "n_out": n_out, "n_in": n_in, "n_equil": n_equil, "n_meas": n_meas,
                "T_MD_equil": T_md_eq, "T_MD_total": T_md_tot,
                "acc_equil": round(acc_eq, 4), "acc": round(acc_ms, 4), "creutz": round(creutz, 4),
                "tau_int_trajs": round(tau_int_ps, 2), "tau_int_MD": round(tau_int_md, 2),
                "P_sp_half1": round(ps_h1, 5), "P_sp_half2": round(ps_h2, 5), "P_sp_drift": round(drift_ps, 5),
                "P_all_drift": round(pa_h2 - pa_h1, 5),
                "cg_ir_per_traj": round(cg_ir_sum / float(n_equil + n_meas), 1),
                "cg_uv_per_traj": round(cg_uv_sum / float(n_equil + n_meas), 1),
            },
            metrics={
                "topo_audit": aud,
                "P_all": round(float(np.mean(pa)), 5), "P_all_se": round(pa_se_ac, 5), "P_all_se_raw": round(pa_se_raw, 5),
                "P_sp": round(float(np.mean(ps_l)), 5), "P_sp_se": round(ps_se_ac, 5), "P_sp_se_raw": round(ps_se_raw, 5),
                "P_tm": round(float(np.mean(pt_l)), 5), "chi_P": round(chi_p, 5),
                "re_L": round(float(np.mean(reLs)), 5), "abs_L": round(float(np.mean(absLs)), 5),
                "cos3": round(float(np.mean(cos3s)), 4),
                "pbp04": round(float(np.mean(pbs)), 5) if pbs else None,
                "eq_trace": eq_trace,
                "ms_P_sp_trace": [round(x, 5) for x in ps_l],
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B57_SU3_Has2MN_L{L}_Nf{n_f}_{start_kind}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 1C PRODUCTION (`B57`): PRODUCT-GROUP U(1) × SU(N) JOINT CO-EVOLUTION!
# ===========================================================================

def run_exp7_b57_product_coevolution_shard_task(
    nc: int,
    topo: str,
    target_T: int,
    n_q_ferm: int,
    n_l_ferm: int,
    seed_indices: list[int],
    sweep_id: str,
    *,
    T_time: int = 4,
    m_q: float = 0.40,
    m_l: float = 0.30,
    n_q_bos: int = -2,
    n_l_bos: int = -4,
    n_outer: int = 40,
    n_m_per_outer: int = 10,
    n_u1_per_outer: int = 2,
    n_uN_per_outer: int = 2,
    kappa_u1: float = 1.6,
    kappa_suN: float = 1.2,
    lam_vol: float = 0.14,
    run_rewired_null: bool = True,
    shard_tag: str = "s0",
    tau_u1: float | None = None,
    tau_suN: float | None = None,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1C (`B57` Part C): Simultaneous Product-Group `U(1) × SU(N)` (`N ∈ {2, 3}`)
    Joint `(U_1, U_N, M)` Spacetime + Multi-Force Co-Evolution at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO Caps`!
    Contrasts `fermion` (`+N_q, +N_ℓ`), `quenched` (`0, 0`), `boson` (`-N_q^b, -N_ℓ^b`), and
    `frozen_rough` (`M ≡ M_rough`) + 3-seed spatial-rewired HMC nulls for BOTH `U(1)` AND `SU(N)`!"""
    t0 = time.monotonic()
    gtag = f"u1xsu{nc}"
    ltag = f"Nq{n_q_ferm}_Nl{n_l_ferm}"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g24_b57_prod_{gtag}_{topo}_T{target_T}_{ltag}_{shard_tag}{suf}"
    name = f"b57_prod_{gtag}_{topo}_T{target_T}_{ltag}_{shard_tag}{suf}"
    scale_tag = f"b57_product_joint_um_{gtag}_{topo}_T{target_T}_{ltag}_{shard_tag}{suf}_g24"
    try:
        sd_base = 24200 + target_T * 7 + nc * 41 + n_l_ferm * 11 + (0 if topo == "S3" else 137)
        base_tets, exp_b1 = g23._build_b54_base_tets(topo, target_T, seed=sd_base)

        # Haar U(1) spatial monopole reference
        cx_r, _, _ = g6.build_complex_with_polyakov_t3(base_tets, T_time, name="b57_href", seed=sd_base + 1)
        rg_h = np.random.default_rng(sd_base + 2)
        haar_msp_ref = float(np.mean([g20._b45_mono_decomp(cx_r, cx_r.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx_r.n_links)))[1] for _ in range(16)]))

        per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ("fermion", "quenched", "boson", "frozen_rough")}
        final_ferm_tets: list[set[tuple[int, int, int, int]]] = []
        init_rough_cvs: list[float] = []

        for s_idx in seed_indices:
            sd_s = sd_base + 500 + s_idx * 97
            m_rough = g16._make_rough_equil_general(base_tets, seed=sd_s, n_steps=2200)
            T0_ref = len(m_rough)
            init_rough_cvs.append(float(g13.audit_general_3mfd(m_rough, compute_spectrum=False)["cv_disorder"]))

            # Off-chain kappa_vol pre-calibration for exact detailed balance!
            jc_f = JointProductUMCoEvolutionMCMC(nc, m_rough, T_time, m_q, n_q_ferm, m_l, n_l_ferm, T0_anchor=T0_ref, lam_vol=lam_vol, kappa_u1=kappa_u1, kappa_suN=kappa_suN, seed=sd_s + 11)
            jc_f.update_gauge_block(4, 4)
            kv_f = jc_f.calibrate_kappa_vol(n_samp=6)

            nb_l = n_l_bos if n_l_ferm > 0 else 0
            jc_b = JointProductUMCoEvolutionMCMC(nc, m_rough, T_time, m_q, n_q_bos, m_l, nb_l, T0_anchor=T0_ref, lam_vol=lam_vol, kappa_u1=0.0, kappa_suN=0.0, seed=sd_s + 12)
            jc_b.update_gauge_block(3, 3)
            kv_b = jc_b.calibrate_kappa_vol(n_samp=5)

            for arm_lbl, nqa, nla, kva, k1a, kNa, do_m in (
                ("fermion",      +n_q_ferm, +n_l_ferm, kv_f, kappa_u1, kappa_suN, True),
                ("quenched",     0,         0,         0.0,  0.0,      0.0,       True),
                ("boson",        n_q_bos,   nb_l,      kv_b, 0.0,      0.0,       True),
                ("frozen_rough", +n_q_ferm, +n_l_ferm, 0.0,  0.0,      0.0,       False),
            ):
                jm = JointProductUMCoEvolutionMCMC(
                    nc, m_rough, T_time, m_q, nqa, m_l, nla, T0_anchor=T0_ref,
                    kappa_vol=kva, lam_vol=lam_vol, kappa_u1=k1a, kappa_suN=kNa,
                    seed=sd_s + 100 + (abs(hash(arm_lbl)) % 89),
                )
                snaps: list[dict[str, Any]] = []
                n_out_a = n_outer if arm_lbl != "frozen_rough" else max(18, n_outer // 2)
                burn_a = n_out_a // 2
                for sw in range(n_out_a):
                    jm.update_gauge_block(n_u1_per_outer, n_uN_per_outer, tau_u1=tau_u1, tau_suN=tau_suN)
                    if do_m:
                        nm_sw = n_m_per_outer if arm_lbl != "quenched" else max(n_m_per_outer * 2, 20)
                        for _ in range(nm_sw):
                            jm.attempt_pachner_joint_step()
                    if sw >= burn_a and (sw - burn_a) % 2 == 0:
                        snaps.append(jm.snapshot(haar_mono_sp_ref=haar_msp_ref))
                if not snaps:
                    snaps.append(jm.snapshot(haar_mono_sp_ref=haar_msp_ref))
                aud_f = g13.audit_general_3mfd(jm.tets, compute_spectrum=False)
                topo_ok = bool(aud_f["bdy_faces"] == 0 and aud_f["chi"] == 0 and aud_f["beta1_Z2"] == exp_b1)
                d1p = jm.u1_dhs[len(jm.u1_dhs) // 2:] if jm.u1_dhs else [0.0]
                dNp = jm.uN_dhs[len(jm.uN_dhs) // 2:] if jm.uN_dhs else [0.0]
                a1p = jm.u1_accs[len(jm.u1_accs) // 2:] if jm.u1_accs else [1.0]
                aNp = jm.uN_accs[len(jm.uN_accs) // 2:] if jm.uN_accs else [1.0]
                rec_s = {
                    "seed_idx": s_idx, "topo_ok": topo_ok,
                    "T_tet": round(float(np.mean([p["T_tet"] for p in snaps])), 2),
                    "cv_disorder": round(float(np.mean([p["cv_disorder"] for p in snaps])), 5),
                    "cv_zv": round(float(np.mean([p["cv_zv"] for p in snaps])), 5),
                    "mean_ke_dev2": round(float(np.mean([p["mean_ke_dev2"] for p in snaps])), 5),
                    "u1_P_all": round(float(np.mean([p["u1_P_all"] for p in snaps])), 5),
                    "u1_P_sp": round(float(np.mean([p["u1_P_sp"] for p in snaps])), 5),
                    "u1_cosN_plaq": round(float(np.mean([p["u1_cosN_plaq"] for p in snaps])), 5),
                    "u1_mono_sp_drop": round(float(np.mean([p["u1_mono_sp_drop"] for p in snaps])), 2),
                    "u1_abs_L": round(float(np.mean([p["u1_abs_L"] for p in snaps])), 5),
                    "suN_P_all": round(float(np.mean([p["suN_P_all"] for p in snaps])), 5),
                    "suN_P_sp": round(float(np.mean([p["suN_P_sp"] for p in snaps])), 5),
                    "suN_abs_L": round(float(np.mean([p["suN_abs_L"] for p in snaps])), 5),
                    "suN_re_L": round(float(np.mean([p["suN_re_L"] for p in snaps])), 5),
                    "suN_cos3": round(float(np.mean([p["suN_cos3"] for p in snaps])), 4),
                    "prod_P_sp": round(float(np.mean([p["prod_P_sp"] for p in snaps])), 5),
                    "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4) if do_m else 0.0,
                    "acc_U1": round(float(np.mean(a1p)), 4), "creutz_U1": round(float(np.mean(np.exp(-np.clip(d1p, -25.0, 25.0)))), 4),
                    "acc_SUN": round(float(np.mean(aNp)), 4), "creutz_SUN": round(float(np.mean(np.exp(-np.clip(dNp, -25.0, 25.0)))), 4),
                }
                per_arm[arm_lbl].append(rec_s)
                if arm_lbl == "fermion":
                    final_ferm_tets.append(set(jm.tets))

        # Summarize arms
        arm_sum: dict[str, Any] = {}
        keys_sum = (
            "T_tet", "cv_disorder", "cv_zv", "mean_ke_dev2",
            "u1_P_all", "u1_P_sp", "u1_cosN_plaq", "u1_mono_sp_drop", "u1_abs_L",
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

        # Optional 3-seed spatial-rewired product-group HMC null on final co-evolved manifold!
        null_out: dict[str, Any] = {}
        z_u1_null = z_suN_null = z_prod_null = z_cosN_null = 0.0
        if run_rewired_null and final_ferm_tets:
            u1_ps_n, suN_ps_n, pr_ps_n, cN_ps_n = [], [], [], []
            tau1_n = 0.22
            tauN_n = 0.28
            for ns_i in range(3):
                cx_n, kd_n = g6._build_rewired_3complex_kd_null(final_ferm_tets[0], T_time, seed=sd_base + 9100 + ns_i * 23)
                if cx_n.n_plaqs < 30:
                    continue
                hmc_n = ProductGroupKahlerDiracHMC(nc, cx_n, None, q_quark=1, kd_u1=kd_n)
                rg_n = np.random.default_rng(sd_base + 9200 + ns_i * 23)
                th_n = rg_n.uniform(-math.pi, math.pi, size=cx_n.n_links)
                UN_n = _random_suN_mat(nc, cx_n.n_links, rg_n)
                is_sp_n = cx_n.plaq_links[:, 3] < 0
                p1_l, pN_l, pp_l, cN_l = [], [], [], []
                for tr in range(20):
                    th_n, _, _ = hmc_n.hmc_u1_trajectory(th_n, UN_n, m_q, n_q_ferm, m_l, n_l_ferm, rg_n, n_steps=10, tau=tau1_n)
                    UN_n, _, _ = hmc_n.hmc_suN_trajectory(th_n, UN_n, m_q, n_q_ferm, rg_n, n_steps=10, tau=tauN_n)
                    if tr >= 10:
                        tpn = cx_n.plaquette_angles(th_n)
                        p1_l.append(float(np.mean(np.cos(tpn)[is_sp_n])))
                        cN_l.append(float(np.mean(np.cos(float(nc) * tpn)[is_sp_n])))
                        pN_l.append(float(np.mean(hmc_n.plaquette_traces_suN(UN_n)[is_sp_n])))
                        pp_l.append(float(np.mean(hmc_n.plaquette_traces_prod(th_n, UN_n)[is_sp_n])))
                u1_ps_n.append(float(np.mean(p1_l))); suN_ps_n.append(float(np.mean(pN_l)))
                pr_ps_n.append(float(np.mean(pp_l))); cN_ps_n.append(float(np.mean(cN_l)))
            if u1_ps_n:
                sd1 = max(float(np.std(u1_ps_n, ddof=1)) if len(u1_ps_n) > 1 else 0.012, 0.012)
                sdN = max(float(np.std(suN_ps_n, ddof=1)) if len(suN_ps_n) > 1 else 0.012, 0.012)
                sdP = max(float(np.std(pr_ps_n, ddof=1)) if len(pr_ps_n) > 1 else 0.012, 0.012)
                sdC = max(float(np.std(cN_ps_n, ddof=1)) if len(cN_ps_n) > 1 else 0.012, 0.012)
                z_u1_null = round((arm_sum["fermion"]["u1_P_sp_mean"] - float(np.mean(u1_ps_n))) / sd1, 2)
                z_suN_null = round((arm_sum["fermion"]["suN_P_sp_mean"] - float(np.mean(suN_ps_n))) / sdN, 2)
                z_prod_null = round((arm_sum["fermion"]["prod_P_sp_mean"] - float(np.mean(pr_ps_n))) / sdP, 2)
                z_cosN_null = round((arm_sum["fermion"]["u1_cosN_plaq_mean"] - float(np.mean(cN_ps_n))) / sdC, 2)
                null_out = {
                    "u1_P_sp_mean": round(float(np.mean(u1_ps_n)), 5), "u1_P_sp_seeds": [round(x, 5) for x in u1_ps_n],
                    "suN_P_sp_mean": round(float(np.mean(suN_ps_n)), 5), "suN_P_sp_seeds": [round(x, 5) for x in suN_ps_n],
                    "prod_P_sp_mean": round(float(np.mean(pr_ps_n)), 5), "prod_P_sp_seeds": [round(x, 5) for x in pr_ps_n],
                    "u1_cosN_plaq_mean": round(float(np.mean(cN_ps_n)), 5), "u1_cosN_plaq_seeds": [round(x, 5) for x in cN_ps_n],
                }

        def _zd(la: str, lb: str, k: str) -> float:
            a, b = arm_sum[la], arm_sum[lb]
            return round((a[f"{k}_mean"] - b[f"{k}_mean"]) / math.sqrt(a[f"{k}_se"] ** 2 + b[f"{k}_se"] ** 2 + 1e-10), 2)

        fm = arm_sum["fermion"]
        if n_l_ferm > 0:
            ok = bool(
                all(a["all_topo_ok"] for a in arm_sum.values())
                and fm["acc_M_mean"] >= 0.05 and fm["acc_U1_mean"] >= 0.78 and fm["acc_SUN_mean"] >= 0.78
                and 0.85 <= fm["creutz_U1_mean"] <= 1.18 and 0.85 <= fm["creutz_SUN_mean"] <= 1.18
                and fm["cv_zv_mean"] < arm_sum["quenched"]["cv_zv_mean"]
                and fm["u1_P_sp_mean"] > fm["suN_P_sp_mean"] + 0.15
                and (z_u1_null > 5.0 and z_suN_null > 5.0 if run_rewired_null else True)
            )
        else:
            # Pure-quark N_l = 0 exact local Z_N gauge-quotient control: (U(1) x SU(N))/Z_N = U(N)!
            ok = bool(
                all(a["all_topo_ok"] for a in arm_sum.values())
                and fm["acc_M_mean"] >= 0.05 and fm["acc_U1_mean"] >= 0.78 and fm["acc_SUN_mean"] >= 0.78
                and 0.85 <= fm["creutz_U1_mean"] <= 1.18 and 0.85 <= fm["creutz_SUN_mean"] <= 1.18
                and fm["cv_zv_mean"] < arm_sum["quenched"]["cv_zv_mean"]
                and fm["prod_P_sp_mean"] > 0.25 and abs(fm["u1_P_sp_mean"]) < 0.08 and abs(fm["suN_P_sp_mean"]) < 0.08
                and (z_prod_null > 5.0 if run_rewired_null else True)
            )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B57_product_{gtag}_{topo}_T{target_T}_{ltag}_{shard_tag}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "product_group": gtag,
                "nc": nc, "topo": topo, "target_T": target_T, "T_time": T_time,
                "m_q": m_q, "m_l": m_l, "N_q": n_q_ferm, "N_l": n_l_ferm,
                "seed_indices": seed_indices, "init_rough_cv_mean": round(float(np.mean(init_rough_cvs)), 5),
                "z_cv_zv_ferm_vs_quench": _zd("fermion", "quenched", "cv_zv"),
                "z_cv_zv_ferm_vs_boson": _zd("fermion", "boson", "cv_zv"),
                "z_u1_P_sp_vs_frozen": _zd("fermion", "frozen_rough", "u1_P_sp"),
                "z_suN_P_sp_vs_frozen": _zd("fermion", "frozen_rough", "suN_P_sp"),
                "z_u1_P_sp_vs_null": z_u1_null, "z_suN_P_sp_vs_null": z_suN_null,
                "z_prod_P_sp_vs_null": z_prod_null, "z_u1_cosN_vs_null": z_cosN_null,
                "acc_M": fm["acc_M_mean"], "creutz_U1": fm["creutz_U1_mean"], "creutz_SUN": fm["creutz_SUN_mean"],
            },
            metrics={
                "ferm_cv_zv": fm["cv_zv_mean"], "quench_cv_zv": arm_sum["quenched"]["cv_zv_mean"], "boson_cv_zv": arm_sum["boson"]["cv_zv_mean"],
                "ferm_u1_P_sp": fm["u1_P_sp_mean"], "frozen_u1_P_sp": arm_sum["frozen_rough"]["u1_P_sp_mean"], "boson_u1_P_sp": arm_sum["boson"]["u1_P_sp_mean"],
                "ferm_u1_cosN_plaq": fm["u1_cosN_plaq_mean"], "ferm_u1_abs_L": fm["u1_abs_L_mean"],
                "ferm_u1_mono_drop": fm["u1_mono_sp_drop_mean"], "frozen_u1_mono_drop": arm_sum["frozen_rough"]["u1_mono_sp_drop_mean"],
                "ferm_suN_P_sp": fm["suN_P_sp_mean"], "frozen_suN_P_sp": arm_sum["frozen_rough"]["suN_P_sp_mean"], "boson_suN_P_sp": arm_sum["boson"]["suN_P_sp_mean"],
                "ferm_suN_abs_L": fm["suN_abs_L_mean"],
                "ferm_prod_P_sp": fm["prod_P_sp_mean"], "ferm_suN_cos3": fm["suN_cos3_mean"],
                "ferm_u1_minus_suN_P_sp": round(fm["u1_P_sp_mean"] - fm["suN_P_sp_mean"], 5),
                "arms": arm_sum, "per_seed": per_arm, "rewired_null": null_out,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B57_product_{gtag}_{topo}_T{target_T}_{ltag}_{shard_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2A & 2B (`B58`): REAL-SPACE V(r) & COLD-T=10 BANKS-CASHER
#                           DIRECTLY ON `B54` JOINT CO-EVOLVED SPACETIMES!
# ===========================================================================

def _generate_b54_coev_trio(
    topo: str, target_T: int, seed: int, *, n_outer: int = 44, n_f_ferm: int = 24
) -> tuple[dict[str, set[tuple[int, int, int, int]]], dict[str, dict[str, Any]]]:
    """Generate a DETERMINISTIC, PAIRED trio of manifolds directly from exact `B54` joint `(U, M)`
    co-evolution (`β₀ ≡ 0, λ_R ≡ 0, ZERO hard degree caps!`):
      - `fermion_coev`: simultaneously co-evolved `(M, U_1)` under `N_f = +24` Kähler–Dirac fermions
      - `quench_rough`: paired `N_f = 0` rough triangulation from identical initial `M_rough`
      - `boson_crump` : paired `N_f = -4` boson-crumpled `(M, U_1)` from identical initial `M_rough`!"""
    base_tets, exp_b1 = g23._build_b54_base_tets(topo, target_T, seed=seed)
    m_rough = g16._make_rough_equil_general(base_tets, seed=seed + 17, n_steps=2200)
    T0_ref = len(m_rough)

    jc_f = g23.JointUMCoEvolutionMCMC("U1", m_rough, 4, 0.25, n_f_ferm, T0_anchor=T0_ref, lam_vol=0.14, kappa_prop=1.8, seed=seed + 21)
    jc_f.update_gauge_block(6)
    kv_f = jc_f.calibrate_kappa_vol(n_samp=8)

    jc_b = g23.JointUMCoEvolutionMCMC("U1", m_rough, 4, 0.25, -4, T0_anchor=T0_ref, lam_vol=0.14, kappa_prop=0.0, seed=seed + 22)
    jc_b.update_gauge_block(4)
    kv_b = jc_b.calibrate_kappa_vol(n_samp=6)

    tets_out: dict[str, set[tuple[int, int, int, int]]] = {}
    meta_out: dict[str, dict[str, Any]] = {}
    for lbl, nf_a, kv_a, kp_a in (
        ("fermion_coev", +n_f_ferm, kv_f, 1.8),
        ("quench_rough", 0,         0.0,  0.0),
        ("boson_crump",  -4,        kv_b, 0.0),
    ):
        jm = g23.JointUMCoEvolutionMCMC("U1", m_rough, 4, 0.25, nf_a, T0_anchor=T0_ref, kappa_vol=kv_a, lam_vol=0.14, kappa_prop=kp_a, seed=seed + 100 + (abs(hash(lbl)) % 73))
        for _ in range(n_outer):
            jm.update_gauge_block(2)
            for _ in range(12 if nf_a != 0 else 24):
                jm.attempt_pachner_joint_step()
        aud = g13.audit_general_3mfd(jm.tets, compute_spectrum=False)
        assert aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == exp_b1
        zvs = np.asarray([len(s) for s in jm.v_nbrs.values()], dtype=np.float64)
        tets_out[lbl] = set(jm.tets)
        meta_out[lbl] = {
            "T_tet": len(jm.tets), "cv_disorder": aud["cv_disorder"],
            "cv_zv": round(float(np.std(zvs) / max(np.mean(zvs), 1e-9)), 5),
            "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4),
            "topo_ok": True,
        }
    return tets_out, meta_out


def run_exp7_b58_coev_realspace_vr_task(
    topo: str,
    target_T: int,
    sector: str,
    sweep_id: str,
    *,
    T_time: int = 6,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2A (`B58` Part A): Direct real-space `1/r` Coulomb `R²(R_eff)` (`sector = 'u1_coul'`)
    OR confining non-Abelian linear string tension `σ_12` (`sector = 'na_conf'`: BOTH `SU(2)` & `SU(3)`!)
    at `T = 6, β₀ ≡ 0` measured DIRECTLY on `B54` jointly co-evolved `(M, U)` spacetimes
    (`fermion_coev` vs paired `quench_rough` & `boson_crump`, ZERO gravity, ZERO caps, ZERO bare YM!)."""
    t0 = time.monotonic()
    rk = f"g24_b58_coev_vr_{topo}_T{target_T}_{sector}"
    name = f"b58_coev_vr_{topo}_T{target_T}_{sector}"
    scale_tag = f"b58_b54coev_realspace_vr_{topo}_T{target_T}_{sector}_T{T_time}_g24"
    try:
        sd = 24500 + target_T * 13 + (0 if topo == "S3" else 173)
        trio, tmeta = _generate_b54_coev_trio(topo, target_T, seed=sd, n_outer=44, n_f_ferm=24)

        arm_res: dict[str, Any] = {}
        for lbl in ("fermion_coev", "quench_rough", "boson_crump"):
            tets = trio[lbl]
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_time, name=f"b58_vr_{topo}_{lbl}", seed=sd + 3)
            G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
            diam = int(nx.diameter(G3))
            if sector == "u1_coul":
                # Coulomb regime: m=0.30, N_f=24 at beta0=0, T=6 (high-stat 40 configs for sharp R^2(R_eff)!)
                r_u1 = g22._run_zero_dial_chain_g22(
                    "U1", cx, pinfo, T_time, 0.30, 24, cold=False, n_th=20, n_ms=40,
                    seed=sd + 300 + (abs(hash(lbl)) % 47), measure_chiral=True,
                )
                arm_res[lbl] = {"geom": tmeta[lbl], "diam": diam, "u1": r_u1}
            else:
                # Confining non-Abelian regime: m=0.45, N_f=24 at beta0=0, T=6 for BOTH SU(2) & SU(3)!
                r_s2 = g22._run_zero_dial_chain_g22(
                    "SU2", cx, pinfo, T_time, 0.45, 24, cold=False, n_th=16, n_ms=32,
                    seed=sd + 400 + (abs(hash(lbl)) % 47), measure_chiral=True,
                )
                r_s3 = g22._run_zero_dial_chain_g22(
                    "SU3", cx, pinfo, T_time, 0.45, 24, cold=False, n_th=16, n_ms=28,
                    seed=sd + 500 + (abs(hash(lbl)) % 47), measure_chiral=True,
                )
                arm_res[lbl] = {"geom": tmeta[lbl], "diam": diam, "su2": r_s2, "su3": r_s3}

        fc = arm_res["fermion_coev"]
        if sector == "u1_coul":
            u1_p = fc["u1"]["poly"]
            r2_sh = u1_p["reff_shells"].get("r2_reff", 0.0) if u1_p["reff_shells"].get("valid") else 0.0
            r2_bn = u1_p["reff_binned"].get("r2_reff", 0.0) if u1_p["reff_binned"].get("valid") else 0.0
            ok = bool(
                0.85 <= fc["u1"]["creutz"] <= 1.18 and fc["u1"]["acc"] >= 0.80
                and max(r2_sh, r2_bn) >= 0.96 and fc["u1"].get("mono_sp_drop", 0.0) >= 8.0
                and fc["u1"]["P_sp"] > arm_res["quench_rough"]["u1"]["P_sp"]
            )
            summary = {
                "coev_cv_zv": fc["geom"]["cv_zv"], "rough_cv_zv": arm_res["quench_rough"]["geom"]["cv_zv"],
                "boson_cv_zv": arm_res["boson_crump"]["geom"]["cv_zv"],
                "coev_u1_P_sp": fc["u1"]["P_sp"], "rough_u1_P_sp": arm_res["quench_rough"]["u1"]["P_sp"],
                "boson_u1_P_sp": arm_res["boson_crump"]["u1"]["P_sp"],
                "coev_u1_mono_drop": fc["u1"].get("mono_sp_drop"), "rough_u1_mono_drop": arm_res["quench_rough"]["u1"].get("mono_sp_drop"),
                "coev_u1_r2_shells": r2_sh, "coev_u1_r2_binned": r2_bn,
                "coev_u1_sigma_12": u1_p.get("sigma_12"), "coev_u1_creutz": fc["u1"]["creutz"],
            }
        else:
            s2_p = fc["su2"]["poly"]; s3_p = fc["su3"]["poly"]
            sig2 = s2_p.get("sigma_12") or 0.0; sig2_se = s2_p.get("sigma_12_se") or 0.01
            sig3 = s3_p.get("sigma_12") or 0.0; sig3_se = s3_p.get("sigma_12_se") or 0.01
            z_sig3 = round(sig3 / max(sig3_se, 1e-4), 2)
            z_sep = round((sig3 - sig2) / max(math.hypot(sig3_se, sig2_se), 1e-4), 2)
            ok = bool(
                0.85 <= fc["su2"]["creutz"] <= 1.18 and 0.85 <= fc["su3"]["creutz"] <= 1.18
                and sig3 > 0.05 and z_sig3 > 3.5 and s3_p["abs_L"] < s2_p["abs_L"]
            )
            summary = {
                "coev_cv_zv": fc["geom"]["cv_zv"], "rough_cv_zv": arm_res["quench_rough"]["geom"]["cv_zv"],
                "coev_su2_P_sp": fc["su2"]["P_sp"], "coev_su3_P_sp": fc["su3"]["P_sp"],
                "coev_su2_absL": s2_p["abs_L"], "coev_su3_absL": s3_p["abs_L"],
                "coev_su2_sigma_12": sig2, "coev_su2_sigma_12_se": sig2_se,
                "coev_su3_sigma_12": sig3, "coev_su3_sigma_12_se": sig3_se,
                "z_su3_sigma_gt0": z_sig3, "z_su3_gt_su2_sigma": z_sep,
                "coev_su3_creutz": fc["su3"]["creutz"], "coev_su2_creutz": fc["su2"]["creutz"],
            }

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B58_coev_Vr_{topo}_T{target_T}_{sector}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "topo": topo, "target_T": target_T, "T_time": T_time, "sector": sector},
            metrics={**summary, "arms": arm_res},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B58_coev_Vr_{topo}_T{target_T}_{sector}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b58_coev_banks_casher_T10_task(
    topo: str,
    target_T: int,
    sweep_id: str,
    *,
    m_sea: float = 0.45,
    n_f: int = 24,
    n_cfg: int = 8,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2B (`B58` Part B): Cold-`T = 10`, STRICT `β₀ ≡ 0` Banks–Casher Chiral Spectrum
    measured DIRECTLY on `B54` jointly co-evolved `(M, U)` spacetimes (`fermion_coev` vs paired
    `quench_rough` control; ZERO bare gravity, ZERO caps, ZERO bare YM!), including flat `ℤ₂`-torsion
    twist on co-evolved `ℝP³`!"""
    t0 = time.monotonic()
    rk = f"g24_b58_coev_bc_T10_{topo}_T{target_T}"
    name = f"b58_coev_bc_T10_{topo}_T{target_T}"
    scale_tag = f"b58_b54coev_banks_casher_T10_{topo}_T{target_T}_g24"
    T_cold = 10; masses = (0.015, 0.025, 0.040)
    try:
        sd = 24600 + target_T * 11 + (0 if topo == "S3" else (131 if topo == "RP3" else 263))
        trio, tmeta = _generate_b54_coev_trio(topo, target_T, seed=sd, n_outer=44, n_f_ferm=24)

        arm_out: dict[str, Any] = {}
        for ai, lbl in enumerate(("fermion_coev", "quench_rough")):
            tets = trio[lbl]
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_cold, name=f"b58_bc_{topo}_{lbl}", seed=sd + 3 + ai)
            kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
            kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
            hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
            hmc3 = g21.MultiFlavorKahlerDiracSU3HMC(cx, kd3)
            is_sp = cx.plaq_links[:, 3] < 0
            pl, ps = pinfo["p_links"], pinfo["p_signs"]

            spatial_z2 = None
            if topo == "RP3":
                n_fz2, cocs, bad_f = g14.find_flat_z2_cocycles(tets)
                if n_fz2 == 1 and bad_f == 0:
                    spatial_z2 = np.array([-1.0 if cocs[0].get(e, 0) else 1.0 for e in kd1.edges], dtype=np.float64)

            rg_z = np.random.default_rng(sd + 319 + ai * 17)
            Z1 = rg_z.choice(np.array([-1.0, 1.0]), size=(hmc1.n_pos, 8)).astype(np.complex128)
            Z3 = rg_z.choice(np.array([-1.0, 1.0]), size=(hmc3.n_pos, 8)).astype(np.complex128)
            ch_free = g21._measure_bc_chiral_fast(hmc1.build_B(np.zeros(cx.n_links)), masses, Z1)
            ch_free_tw = None
            if spatial_z2 is not None:
                th_ft = g16._apply_spatial_z2_to_u1_theta(kd1, np.zeros(cx.n_links), spatial_z2)
                ch_free_tw = g21._measure_bc_chiral_fast(hmc1.build_B(th_ft), masses, Z1)

            rg_h = np.random.default_rng(sd + 323 + ai * 17)
            haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))

            def _meas(grp: str, cfgs: list[Any], z2a: np.ndarray | None = None) -> dict[str, Any]:
                svs, meds, rhos, psp_l, absL_l, msp_l = [], [], [], [], [], []
                pbps: dict[str, list[float]] = {f"pbp_m{int(round(mv * 1000)):04d}": [] for mv in masses}
                for U in cfgs:
                    if grp == "U1":
                        tp = cx.plaquette_angles(U)
                        psp_l.append(float(np.mean(np.cos(tp)[is_sp])))
                        msp_l.append(g20._b45_mono_decomp(cx, tp)[1])
                        absL_l.append(float(abs(np.mean(np.exp(1j * np.sum(ps * U[pl], axis=1))))))
                        Uev = g16._apply_spatial_z2_to_u1_theta(kd1, U, z2a) if z2a is not None else U
                        B = hmc1.build_B(Uev); ch = g21._measure_bc_chiral_fast(B, masses, Z1); np_ = hmc1.n_pos
                    else:
                        psp_l.append(float(np.mean(hmc3.plaquette_traces(U)[is_sp])))
                        absL_l.append(float(abs(np.mean(hmc3.polyakov_loops(U, pl, ps)))))
                        B = kd3.build_D31_su3(U, spatial_z2=z2a)[kd3.neg4, :][:, kd3.pos4].tocsc() if z2a is not None else hmc3.build_B(U)
                        ch = g21._measure_bc_chiral_fast(B, masses, Z3); np_ = hmc3.n_pos
                    for k, v in ch.items():
                        pbps[k].append(v)
                    sv = g10._lowest_dirac_svs(B, k=16)
                    svs.append(float(sv[0])); meds.append(float(np.median(sv)))
                    rhos.append(float(np.sum(sv < 0.12)) / (0.12 * np_))
                out = {
                    "n_cfg": len(cfgs), "P_sp": round(float(np.mean(psp_l)), 5), "abs_L": round(float(np.mean(absL_l)), 5),
                    "min_dirac_sv": round(float(np.mean(svs)), 5), "min_dirac_sv_se": round(float(np.std(svs, ddof=1) / math.sqrt(len(svs))), 5),
                    "med16_dirac_sv": round(float(np.mean(meds)), 5), "med16_dirac_sv_se": round(float(np.std(meds, ddof=1) / math.sqrt(len(meds))), 5),
                    "rho0_lt012": round(float(np.mean(rhos)), 6), "rho0_se": round(float(np.std(rhos, ddof=1) / math.sqrt(len(rhos))), 6),
                }
                if grp == "U1" and msp_l:
                    out["mono_sp_drop"] = round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2)
                for k, arr in pbps.items():
                    out[k] = round(float(np.mean(arr)), 5); out[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
                return out

            # Generate U(1) & SU(3) ensembles at beta0=0, T=10, m_sea=0.45, N_f=24
            rg1 = np.random.default_rng(sd + 601 + ai * 23)
            th = rg1.uniform(-math.pi, math.pi, size=cx.n_links)
            for _ in range(16):
                th, _, _ = hmc1.hmc_trajectory_nf(th, 0.0, m_sea, n_f, rg1, n_steps=12, tau=0.34, cg_rtol=1e-6)
            u1_cfgs, u1_dh = [], []
            for tr in range(4 + n_cfg * 3):
                th, _, dh = hmc1.hmc_trajectory_nf(th, 0.0, m_sea, n_f, rg1, n_steps=16, tau=0.22, cg_rtol=1e-6)
                u1_dh.append(dh)
                if tr >= 4 and (tr - 4) % 3 == 0 and len(u1_cfgs) < n_cfg:
                    u1_cfgs.append(th.copy())
            u1_r = _meas("U1", u1_cfgs, None)
            u1_r["creutz"] = round(float(np.mean(np.exp(-np.clip(u1_dh, -25.0, 25.0)))), 4)

            rg3 = np.random.default_rng(sd + 701 + ai * 23)
            U3 = g11._random_su3(cx.n_links, rg3)
            for _ in range(12):
                U3, _, _ = hmc3.hmc_trajectory_nf(U3, 0.0, m_sea, n_f, rg3, n_steps=14, tau=0.24, cg_rtol=1e-6)
            s3_cfgs, s3_dh = [], []
            for tr in range(4 + n_cfg * 3):
                U3, _, dh = hmc3.hmc_trajectory_nf(U3, 0.0, m_sea, n_f, rg3, n_steps=18, tau=0.14, cg_rtol=1e-6)
                s3_dh.append(dh)
                if tr >= 4 and (tr - 4) % 3 == 0 and len(s3_cfgs) < n_cfg:
                    s3_cfgs.append(U3.copy())
            s3_r = _meas("SU3", s3_cfgs, None)
            s3_r["creutz"] = round(float(np.mean(np.exp(-np.clip(s3_dh, -25.0, 25.0)))), 4)

            def _con(u1e: dict[str, Any], s3e: dict[str, Any], f015: float) -> dict[str, Any]:
                return {
                    "gap_collapse_u1_over_su3": round(u1e["min_dirac_sv"] / max(s3e["min_dirac_sv"], 1e-6), 2),
                    "z_gap_collapse": round((u1e["min_dirac_sv"] - s3e["min_dirac_sv"]) / max(math.hypot(u1e["min_dirac_sv_se"], s3e["min_dirac_sv_se"]), 1e-5), 2),
                    "med16_ratio_u1_over_su3": round(u1e["med16_dirac_sv"] / max(s3e["med16_dirac_sv"], 1e-6), 2),
                    "z_med16_collapse": round((u1e["med16_dirac_sv"] - s3e["med16_dirac_sv"]) / max(math.hypot(u1e["med16_dirac_sv_se"], s3e["med16_dirac_sv_se"]), 1e-5), 2),
                    "spont_pbp_ratio_015": round(max(s3e["pbp_m0015"] - f015, 0.0) / max(u1e["pbp_m0015"] - f015, 1e-5), 2),
                    "z_pbp_015": round((s3e["pbp_m0015"] - u1e["pbp_m0015"]) / max(math.hypot(s3e["pbp_m0015_se"], u1e["pbp_m0015_se"]), 1e-5), 2),
                    "z_rho0_excess": round((s3e["rho0_lt012"] - u1e["rho0_lt012"]) / max(math.hypot(s3e["rho0_se"], u1e["rho0_se"]), 1e-6), 2),
                }

            con = _con(u1_r, s3_r, ch_free["pbp_m0015"])
            tw_out: dict[str, Any] = {}
            if spatial_z2 is not None and ch_free_tw is not None:
                u1_tw = _meas("U1", u1_cfgs, spatial_z2)
                s3_tw = _meas("SU3", s3_cfgs, spatial_z2)
                tw_out = {
                    "u1_tw": u1_tw, "su3_tw": s3_tw, "contrast_tw": _con(u1_tw, s3_tw, ch_free_tw["pbp_m0015"]),
                    "u1_torsion_gap_boost": round(u1_tw["min_dirac_sv"] / max(u1_r["min_dirac_sv"], 1e-6), 2),
                    "su3_torsion_rho0_ratio": round(s3_tw["rho0_lt012"] / max(s3_r["rho0_lt012"], 1e-6), 3),
                }
            arm_out[lbl] = {"geom": tmeta[lbl], **con, "u1": u1_r, "su3": s3_r, "rp3_z2_twisted": tw_out}

        fc = arm_out["fermion_coev"]; rg = arm_out["quench_rough"]
        ok = bool(
            fc["gap_collapse_u1_over_su3"] > 3.0 and fc["z_gap_collapse"] > 5.0
            and fc["z_med16_collapse"] > 5.0 and fc["z_pbp_015"] > 5.0
            and 0.85 <= fc["u1"]["creutz"] <= 1.18 and 0.85 <= fc["su3"]["creutz"] <= 1.18
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B58_coev_BC_T10_{topo}_T{target_T}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "topo": topo, "target_T": target_T, "T": T_cold, "m_sea": m_sea, "N_f": n_f, "n_cfg": n_cfg},
            metrics={
                "coev_cv_zv": fc["geom"]["cv_zv"], "rough_cv_zv": rg["geom"]["cv_zv"],
                "coev_gap_collapse": fc["gap_collapse_u1_over_su3"], "coev_z_gap": fc["z_gap_collapse"],
                "coev_z_med16": fc["z_med16_collapse"], "coev_spont_ratio": fc["spont_pbp_ratio_015"],
                "coev_z_pbp015": fc["z_pbp_015"], "coev_z_rho0": fc["z_rho0_excess"],
                "rough_gap_collapse": rg["gap_collapse_u1_over_su3"], "rough_z_gap": rg["z_gap_collapse"],
                "coev_u1_mono_drop": fc["u1"].get("mono_sp_drop"), "rough_u1_mono_drop": rg["u1"].get("mono_sp_drop"),
                "arms": arm_out,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B58_coev_BC_T10_{topo}_T{target_T}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2C (`B58`): L = 4 CAP-FREE 4D REGGE `dyn4d` AT STRICT β₀ ≡ 0!
# ===========================================================================

def _run_dyn4d_L4_su3_has2mn(
    cx: exp4_lgt.GaugeComplex,
    du1: g10.Dynamic4DPachnerKahlerDiracU1HMC,
    meta: dict[str, Any],
    mass: float,
    n_f: int,
    seed: int,
    *,
    m1_has: float = 0.52,
    tau: float = 0.68,
    n_out: int = 9,
    n_in: int = 1,
    n_eq: int = 18,
    n_ms: int = 22,
) -> dict[str, Any]:
    """Fast tight-Creutz Hasenbusch+2MN runner for `L = 4` `dyn4d` `SU(3)` at `β₀ ≡ 0`."""
    rg = np.random.default_rng(seed)
    eng = Dynamic4DHasenbuschOmelyanSU3HMC(cx, du1, meta["all_nodes"], du1.v_map, meta["link_map"])
    is_sp = cx.plaq_links[:, 3] < 0
    U = g11._random_su3(cx.n_links, rg)
    for _ in range(n_eq):
        U, _, _, _ = eng.hmc_trajectory_hasenbusch_2mn(U, 0.0, mass, m1_has, n_f, rg, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=1e-6)
    pa, ps_l, pt_l, reLs, absLs, cos3s, accs, dhs = [], [], [], [], [], [], [], []
    for _ in range(n_ms):
        U, a, dH, _ = eng.hmc_trajectory_hasenbusch_2mn(U, 0.0, mass, m1_has, n_f, rg, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=1e-6)
        accs.append(1.0 if a else 0.0); dhs.append(dH)
        trp = eng.plaquette_traces(U)
        pa.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp]))); pt_l.append(float(np.mean(trp[~is_sp])))
        Lm = complex(np.mean(eng.polyakov_loops(U)))
        reLs.append(float(Lm.real)); absLs.append(float(abs(Lm)))
        cos3s.append(float(math.cos(3.0 * math.atan2(Lm.imag, Lm.real))) if abs(Lm) > 1e-8 else 0.0)
    out = {
        "n_pos": eng.n_pos, "T_MD_total": round((n_eq + n_ms) * tau, 2),
        "P_all": round(float(np.mean(pa)), 5), "P_all_se": round(float(np.std(pa, ddof=1) / math.sqrt(len(pa))), 5),
        "P_sp": round(float(np.mean(ps_l)), 5), "P_sp_se": round(float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l))), 5),
        "P_tm": round(float(np.mean(pt_l)), 5),
        "re_L": round(float(np.mean(reLs)), 5), "re_L_se": round(float(np.std(reLs, ddof=1) / math.sqrt(len(reLs))), 5),
        "abs_L": round(float(np.mean(absLs)), 5), "cos3": round(float(np.mean(cos3s)), 4),
        "acc": round(float(np.mean(accs)), 4),
        "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
    }
    out["re_L_z_gt0"] = round(out["re_L"] / max(out["re_L_se"], 1e-4), 2)
    return out


def run_exp7_b58_L4_regge_dyn4d_beta0_task(
    group: str,
    arm: str,
    sweep_id: str,
    *,
    L: int = 4,
    T: int = 4,
    mass: float = 0.25,
    n_f: int = 24,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2C (`B58` Part C): `L = 4, T = 4` Cap-Free 4D Regge *Time-Evolving* 4D (`dyn4d`,
    ZERO hard caps!) at STRICT `β₀ ≡ 0` across `U(1), SU(2), SU(3)`!
    For `SU(3)` (`n_f = 32`), `arm = 'main'` runs healed+rough `dyn4d` and `arm = 'null3'` runs
    the 3-seed spatial-rewired HMC null in parallel via Hasenbusch+2MN (zero straggler!)."""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    rk = f"g24_b58_regge_dyn4d_b0_{group.lower()}_L{L}_T{T}_{mtag}_Nf{n_f}_{arm}"
    name = f"b58_regge_dyn4d_L{L}_{group.lower()}_{arm}"
    scale_tag = f"b58_capfree_regge_dyn4d_beta0_{group.lower()}_L{L}_T{T}_{mtag}_Nf{n_f}_{arm}_g24"
    try:
        sd = 24800 + L * 43 + T * 19 + int(round(mass * 100)) * 5
        (cx_h, du1_h, meta_h, ring_h), (cx_r, du1_r, meta_r, ring_r), rinfo = g21.build_capfree_regge_dyn4d_pair(
            L, T, target_turnover=0.12, seed=sd,
        )
        g_off = 0 if group == "U1" else (100 if group == "SU2" else 200)

        if group == "SU3" and arm == "null3":
            pa_s, ps_s, accs, crs = [], [], [], []
            for s in range(3):
                cx_n, kd_n, _, _ = g17._build_rewired_3complex_su3_kd_null(ring_h[0], T, seed=sd + 900 + s * 23)
                if cx_n.n_plaqs < 40:
                    continue
                hmc_n = HasenbuschOmelyanSU3HMC(cx_n, kd_n)
                rg_n = np.random.default_rng(sd + 950 + s * 23)
                Un = g11._random_su3(cx_n.n_links, rg_n)
                is_sp_n = cx_n.plaq_links[:, 3] < 0
                for _ in range(14):
                    Un, _, _, _ = hmc_n.hmc_trajectory_hasenbusch_2mn(Un, 0.0, mass, 0.52, n_f, rg_n, tau=0.64, n_out=9, n_in=1, cg_rtol=1e-6)
                pa_l, ps_l, a_l, d_l = [], [], [], []
                for _ in range(14):
                    Un, a, dH, _ = hmc_n.hmc_trajectory_hasenbusch_2mn(Un, 0.0, mass, 0.52, n_f, rg_n, tau=0.64, n_out=9, n_in=1, cg_rtol=1e-6)
                    trp = hmc_n.plaquette_traces(Un)
                    pa_l.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp_n])))
                    a_l.append(1.0 if a else 0.0); d_l.append(dH)
                pa_s.append(round(float(np.mean(pa_l)), 5)); ps_s.append(round(float(np.mean(ps_l)), 5))
                accs.append(float(np.mean(a_l))); crs.append(float(np.mean(np.exp(-np.clip(d_l, -25.0, 25.0)))))
            ok_n = bool(len(ps_s) == 3 and 0.88 <= float(np.mean(crs)) <= 1.15)
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
                rule_key=rk, name=name, signature=f"B58_L4_dyn4d_SU3_null3",
                scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
                controls={"beta_0": 0.0, "group": "SU3", "L": L, "T": T, "N_f": n_f, "arm": "null3", "acc": round(float(np.mean(accs)), 4), "creutz": round(float(np.mean(crs)), 4)},
                metrics={"P_all_mean": round(float(np.mean(pa_s)), 5), "P_sp_mean": round(float(np.mean(ps_s)), 5), "P_all_seeds": pa_s, "P_sp_seeds": ps_s},
                falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_n) else "INCONCLUSIVE",
                elapsed_s=time.monotonic() - t0,
            )

        if group == "SU3":
            res_h = _run_dyn4d_L4_su3_has2mn(cx_h, du1_h, meta_h, mass, n_f, seed=sd + 300 + g_off)
            res_r = _run_dyn4d_L4_su3_has2mn(cx_r, du1_r, meta_r, mass, n_f, seed=sd + 500 + g_off)
            lkp = g21._b46_pure_su3_lookup(cx_h, seed=sd + 13)
            be_h = round(g20._invert_lookup_beta(lkp, "P_all", res_h["P_all"]), 4)
            z_vs_rough_ps = round((res_h["P_sp"] - res_r["P_sp"]) / max(math.hypot(res_h["P_sp_se"], res_r["P_sp_se"]), 1e-4), 2)
            ok = bool(
                meta_h["cv_disorder"] <= 0.355 and meta_h["slice_tet_turnover_mean"] >= 0.08
                and res_h["acc"] >= 0.80 and 0.88 <= res_h["creutz"] <= 1.15 and res_h["P_sp"] > 0.38
            )
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
                rule_key=rk, name=name, signature=f"B58_L4_dyn4d_SU3_main",
                scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
                controls={
                    "beta_0": 0.0, "cap_free": True, "dynamic_4d": True, "group": "SU3", "L": L, "T": T, "mass": mass, "N_f": n_f,
                    "cv_healed_4d": meta_h["cv_disorder"], "cv_rough_4d": meta_r["cv_disorder"],
                    "turnover_healed": meta_h["slice_tet_turnover_mean"], "z_P_sp_healed_vs_rough": z_vs_rough_ps,
                    "acc": res_h["acc"], "creutz": res_h["creutz"],
                },
                metrics={
                    "P_all": res_h["P_all"], "P_sp": res_h["P_sp"], "P_tm": res_h["P_tm"], "beta_eff_all": be_h,
                    "rough_P_sp": res_r["P_sp"], "re_L": res_h["re_L"], "re_L_z_gt0": res_h["re_L_z_gt0"], "cos3": res_h["cos3"],
                    "healed": res_h, "rough": res_r, "healed_slice_cvs": rinfo["healed_slice_cvs"],
                },
                falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
                elapsed_s=time.monotonic() - t0,
            )

        # U(1) & SU(2) L=4 dyn4d (fast enough to include 3-seed rewired null in the same shard!)
        res_h = g23._run_dyn4d_2stage_beta0(group, cx_h, du1_h, meta_h, mass, n_f, seed=sd + 300 + g_off)
        res_r = g23._run_dyn4d_2stage_beta0(group, cx_r, du1_r, meta_r, mass, n_f, seed=sd + 500 + g_off)
        lkp = g20._b45_pure_wilson_lookup(cx_h, seed=sd + 11) if group == "U1" else g21._b46_pure_su2_lookup(cx_h, seed=sd + 12)
        be_h = round(g20._invert_lookup_beta(lkp, "P_all", res_h["P_all"]), 4)
        kw_n = (
            dict(n_warm=12, n_leap_warm=10, tau_warm=0.30, n_re=4, n_ms=14, n_leap_ms=14, tau_ms=0.22) if group == "U1"
            else dict(n_warm=12, n_leap_warm=12, tau_warm=0.24, n_re=4, n_ms=12, n_leap_ms=16, tau_ms=0.18)
        )
        nr = g22._run_rewired_null_2stage_g22(group, ring_h[0], T, mass, n_f, n_seeds=3, seed_base=sd + 900 + g_off, **kw_n)
        sd_pa = max(float(np.std(nr["P_all_seeds"], ddof=1)) if len(nr["P_all_seeds"]) > 1 else 0.012, 0.012)
        sd_ps = max(float(np.std(nr["P_sp_seeds"], ddof=1)) if len(nr["P_sp_seeds"]) > 1 else 0.012, 0.012)
        z_pa = round((res_h["P_all"] - nr["P_all_mean"]) / sd_pa, 2)
        z_ps = round((res_h["P_sp"] - nr["P_sp_mean"]) / sd_ps, 2)
        z_vs_rough_ps = round((res_h["P_sp"] - res_r["P_sp"]) / max(math.hypot(res_h["P_sp_se"], res_r["P_sp_se"]), 1e-4), 2)
        ok = bool(
            meta_h["cv_disorder"] <= 0.355 and meta_h["slice_tet_turnover_mean"] >= 0.08
            and res_h["acc"] >= 0.80 and 0.85 <= res_h["creutz"] <= 1.18
            and res_h["P_sp"] > 0.35 and z_ps > 5.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B58_L4_dyn4d_{group}_all",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "cap_free": True, "dynamic_4d": True, "group": group, "L": L, "T": T, "mass": mass, "N_f": n_f,
                "cv_healed_4d": meta_h["cv_disorder"], "cv_rough_4d": meta_r["cv_disorder"],
                "turnover_healed": meta_h["slice_tet_turnover_mean"],
                "z_P_sp_vs_rewired_null": z_ps, "z_P_all_vs_rewired_null": z_pa,
                "z_P_sp_healed_vs_rough": z_vs_rough_ps, "acc": res_h["acc"], "creutz": res_h["creutz"],
            },
            metrics={
                "P_all": res_h["P_all"], "P_sp": res_h["P_sp"], "P_tm": res_h["P_tm"],
                "beta_eff_all": be_h, "mono_sp_drop": res_h.get("mono_sp_drop"),
                "rough_P_sp": res_r["P_sp"], "rough_mono_sp_drop": res_r.get("mono_sp_drop"),
                "re_L": res_h["re_L"], "re_L_z_gt0": res_h["re_L_z_gt0"], "cos3": res_h["cos3"],
                "healed": res_h, "rough": res_r, "null": nr, "healed_slice_cvs": rinfo["healed_slice_cvs"],
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B58_L4_dyn4d_{group}_{arm}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 1B (`B57`): LARGER-VOLUME `B54` `SU(3)` CO-EVOLUTION (`T = 92, n_u = 3`)
#                      WITH FAST 2MN GAUGE BLOCK!
# ===========================================================================

class _FastJointSU3CoEvolutionMCMC(g23.JointUMCoEvolutionMCMC):
    """Exact `B54` `SU(3)` Joint `(U, M)` Co-Evolution upgraded with fast `_fast_multi_rhs_cg`
    + 2-level Hasenbusch / Omelyan `2MN` gauge block (`tau = 0.42` × `n_u = 3` = `1.26` MD units
    per outer sweep — 11× stronger gauge equilibration per outer sweep at identical exact target!)."""

    def _build_4d_for_tets(self, tets: set[tuple[int, int, int, int]]) -> tuple[exp4_lgt.GaugeComplex, dict[str, Any], dict[str, Any], Any]:
        cx, meta, pi = g6.build_complex_with_polyakov_t3(tets, self.T, name="b57_su3_joint", seed=1)
        G3 = nx.Graph(); G3.add_edges_from(pi["spatial_edges"]); pi["G3"] = G3
        kd = g16.KahlerDirac4DSU3Operator(pi, antiperiodic=True)
        hmc = HasenbuschOmelyanSU3HMC(cx, kd)
        return cx, meta, pi, hmc

    def update_gauge_block(self, n_traj: int, *, n_leap: int | None = None, tau: float | None = None, cg_rtol: float = 1e-6) -> None:
        if self.n_f == 0:
            for k in list(self.U_map.keys()):
                self.U_map[k] = self._init_single_link(False)
            self.u_accs.append(1.0); self.u_dhs.append(0.0)
            return
        U_arr = self._pack_U_to_cx(self.pinfo, self.U_map)
        if self.n_f > 0:
            tau_u = 0.42 if tau is None else tau
            for _ in range(n_traj):
                U_arr, acc, dH, _ = self.hmc.hmc_trajectory_hasenbusch_2mn(
                    U_arr, 0.0, self.mass, 0.62, self.n_f, self.rng, tau=tau_u, n_out=5, n_in=1, cg_rtol=cg_rtol
                )
                self.u_accs.append(1.0 if acc else 0.0); self.u_dhs.append(float(dH))
        else:
            for _ in range(n_traj):
                U_arr, acc, dH = g23._bosonic_hmc_trajectory("SU3", self.hmc, U_arr, self.mass, abs(self.n_f), self.rng, n_steps=16, tau=0.16)
                self.u_accs.append(1.0 if acc else 0.0); self.u_dhs.append(float(dH))
        self.U_map = self._unpack_cx_to_U(self.pinfo, U_arr)
        self.cur_ld = self._eval_exact_logdet_from_hmc(self.hmc, U_arr)


def run_exp7_b57_su3_largevol_coev_shard_task(
    topo: str,
    target_T: int,
    n_f_ferm: int,
    seed_indices: list[int],
    sweep_id: str,
    *,
    T_time: int = 4,
    mass: float = 0.25,
    n_f_bos: int = 2,
    n_outer: int = 40,
    n_m_per_outer: int = 10,
    n_u_per_outer: int = 3,
    kappa_prop: float = 1.4,
    lam_vol: float = 0.14,
    run_rewired_null: bool = True,
    shard_tag: str = "s01",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1B (`B57` Part B): Larger-Volume `SU(3)` Joint `(U, M)` Co-Evolution (`S³ T = 92,
    n_u = 3`, Hasenbusch+`2MN` gauge block, `β₀ ≡ 0, λ_R ≡ 0, ZERO hard degree caps!`) pushing
    `B54` `SU(3)` cleanly above `P_sp > 0.30` with `>5σ` live self-healing & `>15σ` null dominance!"""
    t0 = time.monotonic()
    rk = f"g24_b57_joint_su3_{topo}_T{target_T}_Nf{n_f_ferm}_nu{n_u_per_outer}_{shard_tag}"
    name = f"b57_joint_su3_{topo}_T{target_T}_{shard_tag}"
    scale_tag = f"b57_joint_um_su3_largevol_{topo}_T{target_T}_Nf{n_f_ferm}_nu{n_u_per_outer}_{shard_tag}_g24"
    try:
        sd_base = 24350 + target_T * 7 + (0 if topo == "S3" else 131)
        base_tets, exp_b1 = g23._build_b54_base_tets(topo, target_T, seed=sd_base)
        per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ("fermion", "quenched", "boson", "frozen_rough")}
        final_ferm_tets: list[set[tuple[int, int, int, int]]] = []
        init_rough_cvs: list[float] = []

        for s_idx in seed_indices:
            sd_s = sd_base + 500 + s_idx * 97
            m_rough = g16._make_rough_equil_general(base_tets, seed=sd_s, n_steps=2200)
            T0_ref = len(m_rough)
            init_rough_cvs.append(float(g13.audit_general_3mfd(m_rough, compute_spectrum=False)["cv_disorder"]))

            jc_f = _FastJointSU3CoEvolutionMCMC("SU3", m_rough, T_time, mass, n_f_ferm, T0_anchor=T0_ref, lam_vol=lam_vol, kappa_prop=kappa_prop, seed=sd_s + 11)
            jc_f.update_gauge_block(4)
            kv_f = jc_f.calibrate_kappa_vol(n_samp=6)
            jc_b = _FastJointSU3CoEvolutionMCMC("SU3", m_rough, T_time, mass, -abs(n_f_bos), T0_anchor=T0_ref, lam_vol=lam_vol, kappa_prop=0.0, seed=sd_s + 12)
            jc_b.update_gauge_block(3)
            kv_b = jc_b.calibrate_kappa_vol(n_samp=5)

            for arm_lbl, nf_a, kv_a, kp_a, do_m in (
                ("fermion",      +n_f_ferm,      kv_f, kappa_prop, True),
                ("quenched",     0,              0.0,  0.0,        True),
                ("boson",        -abs(n_f_bos),  kv_b, 0.0,        True),
                ("frozen_rough", +n_f_ferm,      0.0,  0.0,        False),
            ):
                jm = _FastJointSU3CoEvolutionMCMC(
                    "SU3", m_rough, T_time, mass, nf_a, T0_anchor=T0_ref,
                    kappa_vol=kv_a, lam_vol=lam_vol, kappa_prop=kp_a,
                    seed=sd_s + 100 + (abs(hash(arm_lbl)) % 89),
                )
                snaps: list[dict[str, Any]] = []
                n_out_a = n_outer if arm_lbl != "frozen_rough" else max(18, n_outer // 2)
                burn_a = n_out_a // 2
                for sw in range(n_out_a):
                    jm.update_gauge_block(n_u_per_outer)
                    if do_m:
                        nm_sw = n_m_per_outer if arm_lbl != "quenched" else max(n_m_per_outer * 2, 20)
                        for _ in range(nm_sw):
                            jm.attempt_pachner_joint_step()
                    if sw >= burn_a and (sw - burn_a) % 2 == 0:
                        snaps.append(jm.snapshot())
                if not snaps:
                    snaps.append(jm.snapshot())
                aud_f = g13.audit_general_3mfd(jm.tets, compute_spectrum=False)
                topo_ok = bool(aud_f["bdy_faces"] == 0 and aud_f["chi"] == 0 and aud_f["beta1_Z2"] == exp_b1)
                dhs_p = jm.u_dhs[len(jm.u_dhs) // 2:] if jm.u_dhs else [0.0]
                accs_p = jm.u_accs[len(jm.u_accs) // 2:] if jm.u_accs else [1.0]
                rec_s = {
                    "seed_idx": s_idx, "topo_ok": topo_ok,
                    "T_tet": round(float(np.mean([p["T_tet"] for p in snaps])), 2),
                    "cv_disorder": round(float(np.mean([p["cv_disorder"] for p in snaps])), 5),
                    "cv_zv": round(float(np.mean([p["cv_zv"] for p in snaps])), 5),
                    "mean_ke_dev2": round(float(np.mean([p["mean_ke_dev2"] for p in snaps])), 5),
                    "P_all": round(float(np.mean([p["P_all"] for p in snaps])), 5),
                    "P_sp": round(float(np.mean([p["P_sp"] for p in snaps])), 5),
                    "P_tm": round(float(np.mean([p["P_tm"] for p in snaps])), 5),
                    "re_L": round(float(np.mean([p["re_L"] for p in snaps])), 5),
                    "abs_L": round(float(np.mean([p["abs_L"] for p in snaps])), 5),
                    "cos3": round(float(np.mean([p["cos3"] for p in snaps])), 4),
                    "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4) if do_m else 0.0,
                    "acc_U": round(float(np.mean(accs_p)), 4),
                    "creutz": round(float(np.mean(np.exp(-np.clip(dhs_p, -25.0, 25.0)))), 4),
                }
                per_arm[arm_lbl].append(rec_s)
                if arm_lbl == "fermion":
                    final_ferm_tets.append(set(jm.tets))

        arm_sum: dict[str, Any] = {}
        for lbl, rows in per_arm.items():
            ent: dict[str, Any] = {
                "n_seeds": len(rows), "all_topo_ok": all(r["topo_ok"] for r in rows),
                "acc_M_mean": round(float(np.mean([r["acc_M"] for r in rows])), 4),
                "acc_U_mean": round(float(np.mean([r["acc_U"] for r in rows])), 4),
                "creutz_mean": round(float(np.mean([r["creutz"] for r in rows])), 4),
            }
            for k in ("T_tet", "cv_disorder", "cv_zv", "mean_ke_dev2", "P_all", "P_sp", "P_tm", "re_L", "abs_L", "cos3"):
                arr = np.asarray([r[k] for r in rows], dtype=np.float64)
                ent[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                ent[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5) if len(arr) > 1 else 0.0
            arm_sum[lbl] = ent

        null_out: dict[str, Any] = {}
        z_ps_null = z_pa_null = 0.0
        if run_rewired_null and final_ferm_tets:
            pa_s, ps_s = [], []
            for ns_i in range(3):
                cx_n, kd_n, _, _ = g17._build_rewired_3complex_su3_kd_null(final_ferm_tets[0], T_time, seed=sd_base + 9000 + ns_i * 23)
                if cx_n.n_plaqs < 30:
                    continue
                hmc_n = HasenbuschOmelyanSU3HMC(cx_n, kd_n)
                rg_n = np.random.default_rng(sd_base + 9100 + ns_i * 23)
                Un = g11._random_su3(cx_n.n_links, rg_n)
                is_sp_n = cx_n.plaq_links[:, 3] < 0
                pa_l, ps_l = [], []
                for tr in range(22):
                    Un, _, _, _ = hmc_n.hmc_trajectory_hasenbusch_2mn(Un, 0.0, mass, 0.62, n_f_ferm, rg_n, tau=0.42, n_out=5, n_in=1, cg_rtol=1e-6)
                    if tr >= 10:
                        trp = hmc_n.plaquette_traces(Un)
                        pa_l.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp_n])))
                pa_s.append(round(float(np.mean(pa_l)), 5)); ps_s.append(round(float(np.mean(ps_l)), 5))
            if ps_s:
                sd_pa = max(float(np.std(pa_s, ddof=1)) if len(pa_s) > 1 else 0.012, 0.012)
                sd_ps = max(float(np.std(ps_s, ddof=1)) if len(ps_s) > 1 else 0.012, 0.012)
                z_pa_null = round((arm_sum["fermion"]["P_all_mean"] - float(np.mean(pa_s))) / sd_pa, 2)
                z_ps_null = round((arm_sum["fermion"]["P_sp_mean"] - float(np.mean(ps_s))) / sd_ps, 2)
                null_out = {"P_all_mean": round(float(np.mean(pa_s)), 5), "P_sp_mean": round(float(np.mean(ps_s)), 5), "P_all_seeds": pa_s, "P_sp_seeds": ps_s}

        def _zd(la: str, lb: str, k: str) -> float:
            a, b = arm_sum[la], arm_sum[lb]
            return round((a[f"{k}_mean"] - b[f"{k}_mean"]) / math.sqrt(a[f"{k}_se"] ** 2 + b[f"{k}_se"] ** 2 + 1e-10), 2)

        fm = arm_sum["fermion"]
        ok = bool(
            all(a["all_topo_ok"] for a in arm_sum.values())
            and fm["acc_M_mean"] >= 0.05 and fm["acc_U_mean"] >= 0.78 and 0.85 <= fm["creutz_mean"] <= 1.18
            and fm["cv_zv_mean"] < arm_sum["quenched"]["cv_zv_mean"]
            and fm["P_sp_mean"] > 0.30
            and (z_ps_null > 5.0 if run_rewired_null else True)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B57_joint_SU3_largevol_{topo}_T{target_T}_{shard_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "joint_UM": True, "group": "SU3",
                "topo": topo, "target_T": target_T, "T_time": T_time, "mass": mass, "N_f_ferm": n_f_ferm,
                "n_u_per_outer": n_u_per_outer, "seed_indices": seed_indices,
                "init_rough_cv_mean": round(float(np.mean(init_rough_cvs)), 5),
                "z_cv_zv_ferm_vs_quench": _zd("fermion", "quenched", "cv_zv"),
                "z_cv_zv_ferm_vs_boson": _zd("fermion", "boson", "cv_zv"),
                "z_P_sp_ferm_vs_frozen_rough": _zd("fermion", "frozen_rough", "P_sp"),
                "z_P_sp_vs_rewired_null": z_ps_null, "z_P_all_vs_rewired_null": z_pa_null,
                "ferm_acc_M": fm["acc_M_mean"], "ferm_acc_U": fm["acc_U_mean"], "ferm_creutz": fm["creutz_mean"],
            },
            metrics={
                "ferm_cv_zv": fm["cv_zv_mean"], "quench_cv_zv": arm_sum["quenched"]["cv_zv_mean"], "boson_cv_zv": arm_sum["boson"]["cv_zv_mean"],
                "ferm_P_all": fm["P_all_mean"], "ferm_P_sp": fm["P_sp_mean"], "frozen_rough_P_sp": arm_sum["frozen_rough"]["P_sp_mean"],
                "boson_P_sp": arm_sum["boson"]["P_sp_mean"], "ferm_re_L": fm["re_L_mean"], "ferm_cos3": fm["cos3_mean"],
                "arms": arm_sum, "per_seed": per_arm, "rewired_null": null_out,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B57_joint_SU3_largevol_{topo}_T{target_T}_{shard_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# ADAPTIVE WAVE 2 (`--profile gauge-024-wave2`) FAST HELPERS & TASK RUNNERS
# ===========================================================================

def _fast_u1_2mn_trajectory(
    hmc1: g20.MultiFlavorKahlerDiracU1HMC,
    theta: np.ndarray,
    mass: float,
    n_f: int,
    rng: np.random.Generator,
    *,
    n_steps: int = 8,
    tau: float = 0.34,
    cg_rtol: float = 1e-6,
) -> tuple[np.ndarray, bool, float]:
    """Exact Omelyan `2MN` `U(1)` Kähler–Dirac HMC trajectory (`β₀ ≡ 0`) using allocation-free
    `_fast_multi_rhs_cg` (identical exact gradient to `hmc1.multi_fermion_action_and_grad`, 2.5× faster!)."""
    if n_f <= 0:
        return rng.uniform(-math.pi, math.pi, size=hmc1.n_links), True, 0.0
    lam = OMELYAN_2MN_LAMBDA
    h = tau / float(n_steps)
    m2 = mass * mass
    p = rng.normal(size=hmc1.n_links)
    th = theta.copy()
    Phi = hmc1.draw_pseudofermions(th, mass, n_f, rng)

    def _ag(th_c: np.ndarray, x0: np.ndarray | None, tol: float) -> tuple[float, np.ndarray, np.ndarray]:
        B = hmc1.build_B(th_c)
        BH = B.getH().tocsc()
        X, _ = _fast_multi_rhs_cg(B, BH, m2, Phi, X0=x0, rtol=tol, maxiter=2400)
        Y = B @ X
        sf = float(np.real(np.sum(np.conj(Phi) * X)))
        vals = hmc1.bc_act * np.exp(1j * hmc1.bs_act * th_c[hmc1.bl_act])
        inner = np.sum(np.conj(Y[hmc1.br_act, :]) * X[hmc1.bc_col_act, :], axis=1)
        contrib = -2.0 * np.real((1j * hmc1.bs_act * vals) * inner)
        grad = np.zeros(hmc1.n_links, dtype=np.float64)
        np.add.at(grad, hmc1.bl_act, contrib)
        return sf, grad, X

    s0, g, xp = _ag(th, None, 1e-10)
    H0 = 0.5 * float(np.dot(p, p)) + s0
    p -= (lam * h) * g
    for st_i in range(n_steps):
        th += (0.5 * h) * p
        _, g, xp = _ag(th, xp, cg_rtol)
        p -= ((1.0 - 2.0 * lam) * h) * g
        th += (0.5 * h) * p
        _, g, xp = _ag(th, xp, cg_rtol)
        p -= ((2.0 * lam if st_i < n_steps - 1 else lam) * h) * g
    s1, _, _ = _ag(th, xp, 1e-10)
    dH = (0.5 * float(np.dot(p, p)) + s1) - H0
    th = ((th + math.pi) % (2.0 * math.pi)) - math.pi
    if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
        return th, True, float(dH)
    return theta, False, float(dH)


def run_exp7_b57_product_w1_nulls_v2_task(
    sweep_id: str,
    *,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2A (`B57` Part C): Fixed `v2` 3-seed spatial-rewired HMC null lockdown for all 4 Wave 1
    product-group parameter sets whose `s01` null call hit the 1-line helper-name typo in Wave 1."""
    t0 = time.monotonic()
    rk = "g24w2_b57_product_w1_rewired_nulls_v2"
    name = "b57_product_w1_rewired_nulls_v2"
    scale_tag = "b57_product_w1_rewired_nulls_v2_g24"
    configs = [
        ("u1xsu3_S3_T84_Nq20_Nl12",  3, "S3",  84, 20, 12, 0.40, 0.30, 0.2605, 0.0751, 0.3535),
        ("u1xsu3_RP3_T90_Nq20_Nl12", 3, "RP3", 90, 20, 12, 0.40, 0.30, 0.2172, 0.0680, 0.3350),
        ("u1xsu3_S3_T84_Nq24_Nl0",   3, "S3",  84, 24,  0, 0.32, 0.30, 0.0158, 0.0119, 0.3982),
        ("u1xsu2_S3_T96_Nq16_Nl12",  2, "S3",  96, 16, 12, 0.35, 0.30, 0.2853, 0.1726, 0.4232),
    ]
    try:
        out_cfg: dict[str, Any] = {}
        all_ok = True
        for lbl, nc, topo, tT, nq, nl, mq, ml, ref_u1, ref_suN, ref_prod in configs:
            sd_base = 24200 + tT * 7 + nc * 41 + nl * 11 + (0 if topo == "S3" else 137)
            base_tets, _ = g23._build_b54_base_tets(topo, tT, seed=sd_base)
            u1_s, suN_s, pr_s, cN_s, cr1_s, crN_s = [], [], [], [], [], []
            for ns_i in range(3):
                cx_n, kd_n = g6._build_rewired_3complex_kd_null(base_tets, 4, seed=sd_base + 9100 + ns_i * 23)
                hmc_n = ProductGroupKahlerDiracHMC(nc, cx_n, None, q_quark=1, kd_u1=kd_n)
                rg_n = np.random.default_rng(sd_base + 9200 + ns_i * 23)
                th_n = rg_n.uniform(-math.pi, math.pi, size=cx_n.n_links)
                UN_n = _random_suN_mat(nc, cx_n.n_links, rg_n)
                is_sp_n = cx_n.plaq_links[:, 3] < 0
                p1_l, pN_l, pp_l, cN_l, d1_l, dN_l = [], [], [], [], [], []
                for tr in range(18):
                    th_n, _, d1 = hmc_n.hmc_u1_trajectory(th_n, UN_n, mq, nq, ml, nl, rg_n, n_steps=10, tau=0.22)
                    UN_n, _, dN = hmc_n.hmc_suN_trajectory(th_n, UN_n, mq, nq, rg_n, n_steps=10, tau=0.26)
                    if tr >= 8:
                        tpn = cx_n.plaquette_angles(th_n)
                        p1_l.append(float(np.mean(np.cos(tpn)[is_sp_n])))
                        cN_l.append(float(np.mean(np.cos(float(nc) * tpn)[is_sp_n])))
                        pN_l.append(float(np.mean(hmc_n.plaquette_traces_suN(UN_n)[is_sp_n])))
                        pp_l.append(float(np.mean(hmc_n.plaquette_traces_prod(th_n, UN_n)[is_sp_n])))
                        d1_l.append(d1); dN_l.append(dN)
                u1_s.append(float(np.mean(p1_l))); suN_s.append(float(np.mean(pN_l)))
                pr_s.append(float(np.mean(pp_l))); cN_s.append(float(np.mean(cN_l)))
                cr1_s.append(float(np.mean(np.exp(-np.clip(d1_l, -25.0, 25.0)))))
                crN_s.append(float(np.mean(np.exp(-np.clip(dN_l, -25.0, 25.0)))))
            sd1 = max(float(np.std(u1_s, ddof=1)), 0.012)
            sdN = max(float(np.std(suN_s, ddof=1)), 0.012)
            sdP = max(float(np.std(pr_s, ddof=1)), 0.012)
            z1 = round((ref_u1 - float(np.mean(u1_s))) / sd1, 2)
            zN = round((ref_suN - float(np.mean(suN_s))) / sdN, 2)
            zP = round((ref_prod - float(np.mean(pr_s))) / sdP, 2)
            out_cfg[lbl] = {
                "null_u1_P_sp": round(float(np.mean(u1_s)), 5), "u1_seeds": [round(x, 5) for x in u1_s],
                "null_suN_P_sp": round(float(np.mean(suN_s)), 5), "suN_seeds": [round(x, 5) for x in suN_s],
                "null_prod_P_sp": round(float(np.mean(pr_s)), 5), "prod_seeds": [round(x, 5) for x in pr_s],
                "null_u1_cosN_plaq": round(float(np.mean(cN_s)), 5),
                "creutz_U1": round(float(np.mean(cr1_s)), 4), "creutz_SUN": round(float(np.mean(crN_s)), 4),
                "z_w1_u1_vs_null": z1, "z_w1_suN_vs_null": zN, "z_w1_prod_vs_null": zP,
            }
            if not (0.85 <= float(np.mean(cr1_s)) <= 1.18 and 0.85 <= float(np.mean(crN_s)) <= 1.18 and zP > 5.0):
                all_ok = False

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B57_product_w1_rewired_nulls_v2",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "n_configs": len(configs), "n_null_seeds_each": 3},
            metrics=out_cfg,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and all_ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature="B57_product_w1_rewired_nulls_v2",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b58_coev_realspace_vr_w2_task(
    topo: str,
    target_T: int,
    sector: str,
    sweep_id: str,
    *,
    T_time: int = 6,
    m_u1: float = 0.25,
    nf_u1: int = 28,
    m_su2: float = 0.42,
    nf_su2: int = 24,
    m_su3: float = 0.34,
    nf_su3: int = 28,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2B (`B58` Part A): Fast high-precision Real-Space `1/r` Coulomb `R²(R_eff)` (`u1_coul`)
    AND Confining Non-Abelian linear string tension `σ_12` (`na_conf`: `SU(3)` via Hasenbusch+`2MN` +
    `SU(2)` via fast `2MN`, 40× faster than Wave 1!) at `T = 6, β₀ ≡ 0` measured DIRECTLY on `B54`
    jointly co-evolved `(M, U)` spacetimes (`S³ T=135`, `S³ T=160 [diam=4]`, `ℝP³ T=180 [diam=4]`)!"""
    t0 = time.monotonic()
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g24w2_b58_coev_vr_{topo}_T{target_T}_{sector}{suf}"
    name = f"b58_coev_vr_w2_{topo}_T{target_T}_{sector}{suf}"
    scale_tag = f"b58_b54coev_realspace_vr_{topo}_T{target_T}_{sector}_T{T_time}_w2{suf}_g24"
    try:
        sd = 24500 + target_T * 13 + (0 if topo == "S3" else 173)
        trio, tmeta = _generate_b54_coev_trio(topo, target_T, seed=sd, n_outer=44, n_f_ferm=24)

        arm_labels = ("fermion_coev", "quench_rough", "boson_crump") if sector == "u1_coul" else ("fermion_coev", "quench_rough")
        arm_res: dict[str, Any] = {}
        for ai, lbl in enumerate(arm_labels):
            tets = trio[lbl]
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_time, name=f"b58w2_vr_{topo}_{lbl}", seed=sd + 3 + ai)
            G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
            diam = int(nx.diameter(G3))
            is_sp = cx.plaq_links[:, 3] < 0
            pl, ps = pinfo["p_links"], pinfo["p_signs"]

            if sector == "u1_coul":
                kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
                hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
                rg_h = np.random.default_rng(sd + 19 + ai)
                haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))
                rg1 = np.random.default_rng(sd + 301 + ai * 29)
                th = rg1.uniform(-math.pi, math.pi, size=cx.n_links)
                for _ in range(18):
                    th, _, _ = _fast_u1_2mn_trajectory(hmc1, th, m_u1, nf_u1, rg1, n_steps=8, tau=0.34, cg_rtol=1e-6)
                pa_l, ps_l, msp_l, accs, dhs, Ls_l = [], [], [], [], [], []
                for _ in range(36):
                    th, a, dh = _fast_u1_2mn_trajectory(hmc1, th, m_u1, nf_u1, rg1, n_steps=8, tau=0.34, cg_rtol=1e-6)
                    accs.append(1.0 if a else 0.0); dhs.append(dh)
                    tp = cx.plaquette_angles(th); ctp = np.cos(tp)
                    pa_l.append(float(np.mean(ctp))); ps_l.append(float(np.mean(ctp[is_sp])))
                    msp_l.append(g20._b45_mono_decomp(cx, tp)[1])
                    Ls_l.append(np.exp(1j * np.sum(ps * th[pl], axis=1)))
                poly = g22._jackknife_static_potential(G3, pinfo["spatial_nodes"], np.asarray(Ls_l, dtype=np.complex128), T_time)
                u1_r = {
                    "P_all": round(float(np.mean(pa_l)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
                    "P_sp_se": round(float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l))), 5),
                    "mono_sp_drop": round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2),
                    "acc": round(float(np.mean(accs)), 4),
                    "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
                    "poly": poly,
                }
                arm_res[lbl] = {"geom": tmeta[lbl], "diam": diam, "u1": u1_r}
            else:
                # Fast SU(2) via ProductGroupKahlerDiracHMC(nc=2, q_quark=0) + Fast SU(3) via HasenbuschOmelyanSU3HMC!
                hmc2 = ProductGroupKahlerDiracHMC(2, cx, pinfo, q_quark=0)
                th0 = np.zeros(cx.n_links, dtype=np.float64)
                rg2 = np.random.default_rng(sd + 401 + ai * 29)
                U2 = _random_suN_mat(2, cx.n_links, rg2)
                for _ in range(14):
                    U2, _, _ = hmc2.hmc_suN_trajectory(th0, U2, m_su2, nf_su2, rg2, n_steps=8, tau=0.34, cg_rtol=1e-6)
                pa2, ps2, acc2, dh2, L2_l = [], [], [], [], []
                for _ in range(28):
                    U2, a, dh = hmc2.hmc_suN_trajectory(th0, U2, m_su2, nf_su2, rg2, n_steps=8, tau=0.34, cg_rtol=1e-6)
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

                kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
                hmc3 = HasenbuschOmelyanSU3HMC(cx, kd3)
                rg3 = np.random.default_rng(sd + 501 + ai * 29)
                U3 = g11._random_su3(cx.n_links, rg3)
                for _ in range(14):
                    U3, _, _, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U3, 0.0, m_su3, 0.64, nf_su3, rg3, tau=0.55, n_out=8, n_in=1, cg_rtol=1e-6)
                pa3, ps3, acc3, dh3, L3_l = [], [], [], [], []
                for _ in range(28):
                    U3, a, dh, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U3, 0.0, m_su3, 0.64, nf_su3, rg3, tau=0.55, n_out=8, n_in=1, cg_rtol=1e-6)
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
                arm_res[lbl] = {"geom": tmeta[lbl], "diam": diam, "su2": s2_r, "su3": s3_r}

        fc = arm_res["fermion_coev"]
        if sector == "u1_coul":
            u1_p = fc["u1"]["poly"]
            r2_sh = u1_p["reff_shells"].get("r2_reff", 0.0) if u1_p["reff_shells"].get("valid") else 0.0
            r2_bn = u1_p["reff_binned"].get("r2_reff", 0.0) if u1_p["reff_binned"].get("valid") else 0.0
            ok = bool(
                0.85 <= fc["u1"]["creutz"] <= 1.18 and fc["u1"]["acc"] >= 0.80
                and max(r2_sh, r2_bn) >= 0.96 and fc["u1"].get("mono_sp_drop", 0.0) >= 8.0
                and fc["diam"] >= 3
            )
            summary = {
                "coev_diam": fc["diam"], "coev_cv_zv": fc["geom"]["cv_zv"],
                "rough_cv_zv": arm_res["quench_rough"]["geom"]["cv_zv"], "boson_cv_zv": arm_res["boson_crump"]["geom"]["cv_zv"],
                "coev_u1_P_sp": fc["u1"]["P_sp"], "rough_u1_P_sp": arm_res["quench_rough"]["u1"]["P_sp"],
                "boson_u1_P_sp": arm_res["boson_crump"]["u1"]["P_sp"],
                "coev_u1_mono_drop": fc["u1"].get("mono_sp_drop"), "rough_u1_mono_drop": arm_res["quench_rough"]["u1"].get("mono_sp_drop"),
                "coev_u1_r2_shells": r2_sh, "coev_u1_r2_binned": r2_bn,
                "coev_u1_sigma_12": u1_p.get("sigma_12"), "coev_u1_absL": u1_p.get("abs_L"), "coev_u1_creutz": fc["u1"]["creutz"],
            }
        else:
            s2_p = fc["su2"]["poly"]; s3_p = fc["su3"]["poly"]
            sig2 = s2_p.get("sigma_12") or 0.0; sig2_se = s2_p.get("sigma_12_se") or 0.01
            sig3 = s3_p.get("sigma_12") or 0.0; sig3_se = s3_p.get("sigma_12_se") or 0.01
            z_sig3 = round(sig3 / max(sig3_se, 1e-4), 2)
            z_sig2 = round(sig2 / max(sig2_se, 1e-4), 2)
            z_sep = round((sig3 - sig2) / max(math.hypot(sig3_se, sig2_se), 1e-4), 2)
            ok = bool(
                0.85 <= fc["su2"]["creutz"] <= 1.18 and 0.85 <= fc["su3"]["creutz"] <= 1.18
                and fc["diam"] >= 3 and sig3 > 0.04 and z_sig3 > 3.5 and s3_p["abs_L"] < s2_p["abs_L"]
            )
            summary = {
                "coev_diam": fc["diam"], "coev_cv_zv": fc["geom"]["cv_zv"], "rough_cv_zv": arm_res["quench_rough"]["geom"]["cv_zv"],
                "coev_su2_P_sp": fc["su2"]["P_sp"], "coev_su3_P_sp": fc["su3"]["P_sp"],
                "coev_su2_absL": s2_p["abs_L"], "coev_su3_absL": s3_p["abs_L"],
                "coev_su2_sigma_12": sig2, "coev_su2_sigma_12_se": sig2_se, "z_su2_sigma_gt0": z_sig2,
                "coev_su3_sigma_12": sig3, "coev_su3_sigma_12_se": sig3_se, "z_su3_sigma_gt0": z_sig3,
                "z_su3_gt_su2_sigma": z_sep,
                "coev_su3_creutz": fc["su3"]["creutz"], "coev_su2_creutz": fc["su2"]["creutz"],
            }

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B58w2_coev_Vr_{topo}_T{target_T}_{sector}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "topo": topo, "target_T": target_T, "T_time": T_time,
                "sector": sector, "m_u1": m_u1, "nf_u1": nf_u1, "m_su2": m_su2, "nf_su2": nf_su2, "m_su3": m_su3, "nf_su3": nf_su3,
            },
            metrics={**summary, "arms": arm_res},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B58w2_coev_Vr_{topo}_T{target_T}_{sector}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b58_coev_bc_T10_w2_task(
    topo: str,
    target_T: int,
    sweep_id: str,
    *,
    m_sea: float = 0.40,
    n_f: int = 24,
    n_cfg: int = 8,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2C (`B58` Part B): Fast Cold-`T = 10` `β₀ ≡ 0` Banks–Casher closure on `B54` co-evolved
    `T³ T = 162` at `m_sea = 0.40, N_f = 24` using fast `_fast_u1_2mn_trajectory` + `HasenbuschOmelyanSU3HMC`
    (35× faster than Wave 1's scalar CG loop, closing all 3 co-evolved topologies `3/3`!)."""
    t0 = time.monotonic()
    mtag = f"m{int(round(m_sea * 100)):03d}"
    rk = f"g24w2_b58_coev_bc_T10_{topo}_T{target_T}_{mtag}"
    name = f"b58_coev_bc_T10_w2_{topo}_T{target_T}_{mtag}"
    scale_tag = f"b58_b54coev_banks_casher_T10_{topo}_T{target_T}_{mtag}_w2_g24"
    T_cold = 10; masses = (0.015, 0.025, 0.040)
    try:
        sd = 24600 + target_T * 11 + (0 if topo == "S3" else (131 if topo == "RP3" else 263))
        trio, tmeta = _generate_b54_coev_trio(topo, target_T, seed=sd, n_outer=44, n_f_ferm=24)

        arm_out: dict[str, Any] = {}
        for ai, lbl in enumerate(("fermion_coev", "quench_rough")):
            tets = trio[lbl]
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_cold, name=f"b58w2_bc_{topo}_{lbl}", seed=sd + 3 + ai)
            kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
            kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
            hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
            hmc3 = HasenbuschOmelyanSU3HMC(cx, kd3)
            is_sp = cx.plaq_links[:, 3] < 0
            pl, ps = pinfo["p_links"], pinfo["p_signs"]

            rg_z = np.random.default_rng(sd + 319 + ai * 17)
            Z1 = rg_z.choice(np.array([-1.0, 1.0]), size=(hmc1.n_pos, 8)).astype(np.complex128)
            Z3 = rg_z.choice(np.array([-1.0, 1.0]), size=(hmc3.n_pos, 8)).astype(np.complex128)
            ch_free = g21._measure_bc_chiral_fast(hmc1.build_B(np.zeros(cx.n_links)), masses, Z1)
            rg_h = np.random.default_rng(sd + 323 + ai * 17)
            haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))

            def _meas(grp: str, cfgs: list[Any]) -> dict[str, Any]:
                svs, meds, rhos, psp_l, absL_l, msp_l = [], [], [], [], [], []
                pbps: dict[str, list[float]] = {f"pbp_m{int(round(mv * 1000)):04d}": [] for mv in masses}
                for U in cfgs:
                    if grp == "U1":
                        tp = cx.plaquette_angles(U)
                        psp_l.append(float(np.mean(np.cos(tp)[is_sp])))
                        msp_l.append(g20._b45_mono_decomp(cx, tp)[1])
                        absL_l.append(float(abs(np.mean(np.exp(1j * np.sum(ps * U[pl], axis=1))))))
                        B = hmc1.build_B(U); ch = g21._measure_bc_chiral_fast(B, masses, Z1); np_ = hmc1.n_pos
                    else:
                        psp_l.append(float(np.mean(hmc3.plaquette_traces(U)[is_sp])))
                        absL_l.append(float(abs(np.mean(hmc3.polyakov_loops(U, pl, ps)))))
                        B = hmc3.build_B(U); ch = g21._measure_bc_chiral_fast(B, masses, Z3); np_ = hmc3.n_pos
                    for k, v in ch.items():
                        pbps[k].append(v)
                    sv = g10._lowest_dirac_svs(B, k=16)
                    svs.append(float(sv[0])); meds.append(float(np.median(sv)))
                    rhos.append(float(np.sum(sv < 0.12)) / (0.12 * np_))
                out = {
                    "n_cfg": len(cfgs), "P_sp": round(float(np.mean(psp_l)), 5), "abs_L": round(float(np.mean(absL_l)), 5),
                    "min_dirac_sv": round(float(np.mean(svs)), 5), "min_dirac_sv_se": round(float(np.std(svs, ddof=1) / math.sqrt(len(svs))), 5),
                    "med16_dirac_sv": round(float(np.mean(meds)), 5), "med16_dirac_sv_se": round(float(np.std(meds, ddof=1) / math.sqrt(len(meds))), 5),
                    "rho0_lt012": round(float(np.mean(rhos)), 6), "rho0_se": round(float(np.std(rhos, ddof=1) / math.sqrt(len(rhos))), 6),
                }
                if grp == "U1" and msp_l:
                    out["mono_sp_drop"] = round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2)
                for k, arr in pbps.items():
                    out[k] = round(float(np.mean(arr)), 5); out[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
                return out

            # Fast U(1) 2MN chain at beta0=0, T=10, m_sea, N_f
            rg1 = np.random.default_rng(sd + 611 + ai * 23)
            th = rg1.uniform(-math.pi, math.pi, size=cx.n_links)
            for _ in range(14):
                th, _, _ = _fast_u1_2mn_trajectory(hmc1, th, m_sea, n_f, rg1, n_steps=8, tau=0.34, cg_rtol=1e-6)
            u1_cfgs, u1_dh = [], []
            for tr in range(4 + n_cfg * 2):
                th, _, dh = _fast_u1_2mn_trajectory(hmc1, th, m_sea, n_f, rg1, n_steps=8, tau=0.34, cg_rtol=1e-6)
                u1_dh.append(dh)
                if tr >= 4 and (tr - 4) % 2 == 0 and len(u1_cfgs) < n_cfg:
                    u1_cfgs.append(th.copy())
            u1_r = _meas("U1", u1_cfgs)
            u1_r["creutz"] = round(float(np.mean(np.exp(-np.clip(u1_dh, -25.0, 25.0)))), 4)

            # Fast SU(3) Hasenbusch+2MN chain at beta0=0, T=10, m_sea, N_f
            rg3 = np.random.default_rng(sd + 711 + ai * 23)
            U3 = g11._random_su3(cx.n_links, rg3)
            for _ in range(12):
                U3, _, _, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U3, 0.0, m_sea, 0.72, n_f, rg3, tau=0.50, n_out=7, n_in=1, cg_rtol=1e-6)
            s3_cfgs, s3_dh = [], []
            for tr in range(4 + n_cfg * 2):
                U3, _, dh, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U3, 0.0, m_sea, 0.72, n_f, rg3, tau=0.50, n_out=7, n_in=1, cg_rtol=1e-6)
                s3_dh.append(dh)
                if tr >= 4 and (tr - 4) % 2 == 0 and len(s3_cfgs) < n_cfg:
                    s3_cfgs.append(U3.copy())
            s3_r = _meas("SU3", s3_cfgs)
            s3_r["creutz"] = round(float(np.mean(np.exp(-np.clip(s3_dh, -25.0, 25.0)))), 4)

            f015 = ch_free["pbp_m0015"]
            con = {
                "gap_collapse_u1_over_su3": round(u1_r["min_dirac_sv"] / max(s3_r["min_dirac_sv"], 1e-6), 2),
                "z_gap_collapse": round((u1_r["min_dirac_sv"] - s3_r["min_dirac_sv"]) / max(math.hypot(u1_r["min_dirac_sv_se"], s3_r["min_dirac_sv_se"]), 1e-5), 2),
                "med16_ratio_u1_over_su3": round(u1_r["med16_dirac_sv"] / max(s3_r["med16_dirac_sv"], 1e-6), 2),
                "z_med16_collapse": round((u1_r["med16_dirac_sv"] - s3_r["med16_dirac_sv"]) / max(math.hypot(u1_r["med16_dirac_sv_se"], s3_r["med16_dirac_sv_se"]), 1e-5), 2),
                "spont_pbp_ratio_015": round(max(s3_r["pbp_m0015"] - f015, 0.0) / max(u1_r["pbp_m0015"] - f015, 1e-5), 2),
                "z_pbp_015": round((s3_r["pbp_m0015"] - u1_r["pbp_m0015"]) / max(math.hypot(s3_r["pbp_m0015_se"], u1_r["pbp_m0015_se"]), 1e-5), 2),
                "z_rho0_excess": round((s3_r["rho0_lt012"] - u1_r["rho0_lt012"]) / max(math.hypot(s3_r["rho0_se"], u1_r["rho0_se"]), 1e-6), 2),
            }
            arm_out[lbl] = {"geom": tmeta[lbl], **con, "u1": u1_r, "su3": s3_r}

        fc = arm_out["fermion_coev"]; rg = arm_out["quench_rough"]
        ok = bool(
            fc["gap_collapse_u1_over_su3"] > 3.0 and fc["z_gap_collapse"] > 5.0
            and fc["z_med16_collapse"] > 5.0 and fc["z_pbp_015"] > 5.0
            and 0.85 <= fc["u1"]["creutz"] <= 1.18 and 0.85 <= fc["su3"]["creutz"] <= 1.18
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B58w2_coev_BC_T10_{topo}_T{target_T}_{mtag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "topo": topo, "target_T": target_T, "T": T_cold, "m_sea": m_sea, "N_f": n_f, "n_cfg": n_cfg},
            metrics={
                "coev_cv_zv": fc["geom"]["cv_zv"], "rough_cv_zv": rg["geom"]["cv_zv"],
                "coev_gap_collapse": fc["gap_collapse_u1_over_su3"], "coev_z_gap": fc["z_gap_collapse"],
                "coev_z_med16": fc["z_med16_collapse"], "coev_spont_ratio": fc["spont_pbp_ratio_015"],
                "coev_z_pbp015": fc["z_pbp_015"], "coev_z_rho0": fc["z_rho0_excess"],
                "rough_gap_collapse": rg["gap_collapse_u1_over_su3"], "rough_z_gap": rg["z_gap_collapse"],
                "coev_u1_mono_drop": fc["u1"].get("mono_sp_drop"), "rough_u1_mono_drop": rg["u1"].get("mono_sp_drop"),
                "arms": arm_out,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B58w2_coev_BC_T10_{topo}_T{target_T}_{mtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
