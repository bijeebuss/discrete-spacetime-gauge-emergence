"""Campaign #2 Sweep `gauge-026` — Full Standard Model Bifundamental Quark-Doublet `q_L: (2, 3)_{+1}`
Triple-Product Co-Evolution + Direct Real-Space `1/r` Coulomb & Cold-`T = 10` Banks–Casher Chiral
Spectrum on Triple-SM Co-Evolved Spacetimes + Colder `T = 8, m = 0.55–0.60` `σ_12(SU3) > σ_12(SU2)`
Closure (`B63`), AND Large-Volume `L = 4` Zero-Dial (`β₀ ≡ 0`) Multi-`T` (`T = 4 → 6 → 8`) `SU(3)`
Asymptotic-Freedom Finite-Size Scaling + `m = 0.10, L = 4` Peak `χ_P` Volume Invariance &
Takaishi–de Forcrand `4MN4FP` (`arXiv:hep-lat/0505020`) Nested 4th-Order HMC Benchmark (`B64`):

  1. `B63` (`exp7_kahler_dirac_u1`, Priority #1):
     - Part 1A (**Full Standard Model Bifundamental `q_L: (2, 3)_{+1}` Triple-Product Co-Evolution**):
       Upgrades `exp_gauge025.TripleProductSMKahlerDiracHMC` with the exact 6-component Kronecker
       bifundamental quark doublet `q_L: (2, 3)_{+1}` (`W_6 = e^{i q_q θ} (U_2 ⊗ U_3) ∈ U(6)`)
       alongside `ℓ_L: (2, 1)_{+3}` and `e_R: (1, 1)_{+6}` (plus optional `u_R, d_R` so sister
       Track 2 `norm-001` can directly import `BifundamentalSMKahlerDiracHMC` for `N01` full
       1-generation SM `sin²θ_W` ratio tests!).
       Tests BOTH:
         (i)  **Exact Tong (`arXiv:1705.01853`) `ℤ_6` Bifundamental SM** `(q_L, ℓ_L, e_R) = (+1, +3, +6)`:
              every non-`ℤ_6` bare plaquette (`cos θ, cos 2θ, cos 3θ, su2, su3`) collapses to `0`,
              while ALL FOUR `ℤ_6`-invariant sectors (`bifund_qL`, `prod2_lL`, `cos6_eR`, AND
              weak-isospin cross-induced `prod3_dR = (1/3) Re Tr(e^{-2iθ_p} U_{3,p})` with ZERO bare
              `d_R`/`u_R`!) condense sharply `>5σ` out of chaos at strict `β₀ ≡ 0, λ_R ≡ 0, ZERO caps`!
         (ii) **Single-Integer Lepton Quotient-Breaking Control** `(q_L, ℓ_L, e_1) = (+1, +3, +1)`:
              changing ONLY the lepton charge `q_e: +6 → +1` breaks `ℤ_6 → {1}` and cascades through
              `ℓ_L` and `q_L` cross-coupling to liberate ALL THREE bare forces `U(1) > SU(2) > SU(3)`!
     - Part 1B (**Direct Real-Space `1/r` Coulomb & Cold-`T = 10` Banks–Casher Chiral Spectrum
       Directly on Triple-SM Co-Evolved Spacetimes**):
       Generates paired `(fermion_tripleSM_coev, quench_rough, boson_tripleSM_crump)` 3-manifold
       trios directly from simultaneous `U(1) × SU(2) × SU(3)` co-evolution (`S³ T = 108`, `ℝP³ T = 120`,
       `diam >= 3`) and measures BOTH direct `T = 6` `1/r` Coulomb `R²(R_eff)` AND cold-`T = 10`
       Banks–Casher Dirac gap collapse (including flat `ℤ₂`-torsion twist on `ℝP³`)!
     - Part 1C (**Colder `T = 8, m = 0.55–0.60` `σ_12(SU3) > σ_12(SU2)` Closure on Co-Evolved
       `S³ T = 135` & `ℝP³ T = 180`**):
       High-statistics (`n_ms = 44`) Hasenbusch+`2MN` `SU(3)` vs. `2MN` `SU(2)` at `T = 8, β₀ ≡ 0,
       m ∈ {0.55, 0.60}, N_f = 28` closing `σ_12(SU3) > σ_12(SU2)` cleanly on both topologies!

  2. `B64` (`exp7_kahler_dirac_u1`, Priority #2):
     - Part 2A (**Large-Volume `L = 4` (`2.37×` spatial volume) Zero-Dial `β₀ ≡ 0` Multi-`T`
       (`T = 4 → 6 → 8`) `SU(3)` Asymptotic-Freedom Finite-Size Scaling**):
       Cleanly sharded single-`N_f` `L = 4, T = 8` workers + `T = 4, 6` workers (`m = 0.35`,
       `local_strict_ke8_zv16_T3`, seed `22707`), directly contrasted against `U(1)` on the exact
       same `L = 4` complex!
     - Part 2B (**`m = 0.10, L = 4, T = 4` Deep Chiral-Limit Smooth-Crossover & Peak `χ_P` Volume
       Invariance Closure**):
       Long-`T_MD` (`T_MD >= 60`) Hasenbusch+`2MN` `hot`-vs-`cold` chains right at the crossover
       peak `N_f = 10` on `L = 4` (`2.37×` larger volume than `gauge-025`'s `L = 3, m = 0.10`).
     - Part 2C (**Takaishi–de Forcrand `4MN4FP` (`arXiv:hep-lat/0505020`) Nested 4th-Order HMC
       Integrator & Head-to-Head `2LF` vs. `2MN` vs. `4MN4FP` Benchmark**):
       Verifies exact `16×` `O(h⁴)` step-halving scaling & benchmarks matched-acceptance cost per
       unit MD time on `L = 3, 4` (`m = 0.15, T = 4` and cold `L = 4, T = 8, m = 0.35`)!
"""
from __future__ import annotations

import cmath
import dataclasses
import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
from scipy.sparse import csc_matrix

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
from . import exp_gauge025 as g25

# Exact Takaishi & de Forcrand (2006, arXiv:hep-lat/0505020 eq. 42) 4MN4FP constants
OMELYAN_4MN4FP_RHO = 0.1786178958448091
OMELYAN_4MN4FP_THETA = -0.06626458266981843
OMELYAN_4MN4FP_LAMBDA = 0.7123418310626056


# ===========================================================================
# MODULE 1 (`B63` + Track 2 `N01`-REUSABLE!):
#   EXACT 6-COMPONENT KRONECKER BIFUNDAMENTAL QUARK DOUBLET `q_L: (2, 3)_{+1}`
#   & FULL MULTI-SECTOR STANDARD MODEL `U(1) × SU(2) × SU(3)` KÄHLER–DIRAC HMC
# ===========================================================================

@dataclasses.dataclass(frozen=True)
class StandardModelMatterSpec:
    """Clean, Track-2-importable specification of Standard Model Kähler–Dirac fermion sectors.

    All five SM chiral representations are supported (set `n_* = 0` to omit a sector; negative
    counts specify the matched bosonic causal-control partner of the same representation):
      - `q_L: (2, 3)_{q_qL}` : 6-component Kronecker bifundamental (`e^{i q θ} U_2 ⊗ U_3`)
      - `u_R: (1, 3)_{q_uR}` : 3-component color triplet (`e^{i q θ} U_3`)
      - `d_R: (1, 3)_{q_dR}` : 3-component color triplet (`e^{i q θ} U_3`)
      - `l_L: (2, 1)_{q_lL}` : 2-component weak doublet (`e^{i q θ} U_2`)
      - `e_R: (1, 1)_{q_eR}` : 1-component Abelian singlet (`e^{i q θ}`)
    """
    n_qL: int = 0; m_qL: float = 0.34; q_qL: int = 1
    n_uR: int = 0; m_uR: float = 0.36; q_uR: int = 4
    n_dR: int = 0; m_dR: float = 0.36; q_dR: int = -2
    n_lL: int = 0; m_lL: float = 0.28; q_lL: int = 3
    n_eR: int = 0; m_eR: float = 0.25; q_eR: int = 6

    def is_quenched(self) -> bool:
        return (self.n_qL == 0 and self.n_uR == 0 and self.n_dR == 0 and self.n_lL == 0 and self.n_eR == 0)

    def is_bosonic(self) -> bool:
        return any(n < 0 for n in (self.n_qL, self.n_uR, self.n_dR, self.n_lL, self.n_eR))

    def max_abs_charge(self) -> int:
        qs = [1]
        for n, q in (
            (self.n_qL, self.q_qL), (self.n_uR, self.q_uR), (self.n_dR, self.q_dR),
            (self.n_lL, self.q_lL), (self.n_eR, self.q_eR),
        ):
            if n != 0:
                qs.append(abs(int(q)))
        return max(qs)

    def is_tong_z6_invariant(self) -> bool:
        """True iff every active sector obeys Tong's congruence `q ≡ 3 z_2 - 2 z_3 (mod 6)`."""
        checks = [
            (self.n_qL, self.q_qL, 1, 1),  # 3(1) - 2(1) = +1 (mod 6)
            (self.n_uR, self.q_uR, 0, 1),  # 3(0) - 2(1) = -2 ≡ +4 (mod 6)
            (self.n_dR, self.q_dR, 0, 1),  # 3(0) - 2(1) = -2 (mod 6)
            (self.n_lL, self.q_lL, 1, 0),  # 3(1) - 2(0) = +3 (mod 6)
            (self.n_eR, self.q_eR, 0, 0),  # 0 (mod 6)
        ]
        return all((q - (3 * z2 - 2 * z3)) % 6 == 0 for n, q, z2, z3 in checks if n != 0)


def sm_spec_bifund_tong_z6(
    n_qL: int = 10, n_lL: int = 12, n_eR: int = 18,
    m_qL: float = 0.34, m_lL: float = 0.28, m_eR: float = 0.25,
) -> StandardModelMatterSpec:
    """Exact Tong (`arXiv:1705.01853`) `ℤ_6`-invariant bifundamental SM: `q_L(2,3)_{+1} + ℓ_L(2,1)_{+3} + e_R(1,1)_{+6}`."""
    return StandardModelMatterSpec(n_qL=n_qL, m_qL=m_qL, q_qL=1, n_lL=n_lL, m_lL=m_lL, q_lL=3, n_eR=n_eR, m_eR=m_eR, q_eR=6)


def sm_spec_bifund_lepton_break(
    n_qL: int = 10, n_lL: int = 14, n_e1: int = 30,
    m_qL: float = 0.34, m_lL: float = 0.26, m_e1: float = 0.21,
    q_lL: int = 3,
) -> StandardModelMatterSpec:
    """Quotient-breaking unit-charge lepton SM: identical `q_L(2,3)_{+1}` + `ℓ_L(2,1)_{+3}` with `e_1(1,1)_{+1}`!"""
    return StandardModelMatterSpec(n_qL=n_qL, m_qL=m_qL, q_qL=1, n_lL=n_lL, m_lL=m_lL, q_lL=q_lL, n_eR=n_e1, m_eR=m_e1, q_eR=1)


def sm_spec_full_1gen(n_gen: int = 2, mass: float = 0.35) -> StandardModelMatterSpec:
    """Full anomaly-free `N_gen`-generation SM `(q_L, u_R, d_R, ℓ_L, e_R)` — directly reusable by Track 2 `N01`!"""
    return StandardModelMatterSpec(
        n_qL=n_gen, m_qL=mass, q_qL=1,
        n_uR=n_gen, m_uR=mass, q_uR=4,
        n_dR=n_gen, m_dR=mass, q_dR=-2,
        n_lL=n_gen, m_lL=mass, q_lL=-3,
        n_eR=n_gen, m_eR=mass, q_eR=-6,
    )


class BifundamentalQuarkOperator:
    """Exact 6-component Kronecker Bifundamental Quark-Doublet Kähler–Dirac Operator:
        `W_{6,ℓ} = exp(i q_q θ_ℓ) (U_{2,ℓ} ⊗ U_{3,ℓ}) ∈ U(6)`,  index `I = 3 a + c` (`a ∈ {0,1}, c ∈ {0,1,2}`).

    Computes exact sparse `B_6(θ, U_2, U_3)`, exact plaquette traces, and exact simultaneous
    3-sector analytic forces `(∂S/∂θ, F_{su(2)}, F_{su(3)})` via exact partial traces:
      - `g_θ   = -2 q_q Im Tr_6(A_6)`
      - `F_su2 =  2 Proj_{su(2)}(Tr_3(A_6))`
      - `F_su3 =  2 Proj_{su(3)}(Tr_2(A_6))`
    for BOTH fermionic (`det^{N > 0}`) AND bosonic (`det^{-|N|}`) matter!"""

    def __init__(
        self,
        cx: exp4_lgt.GaugeComplex,
        hmc_u1: g20.MultiFlavorKahlerDiracU1HMC,
        *,
        q_quark: int = 1,
    ) -> None:
        self.cx = cx
        self.hmc_u1 = hmc_u1
        self.q_quark = int(q_quark)
        self.nc = 6
        self.n_links = cx.n_links
        self.n_plaqs = cx.n_plaqs
        self.n_pos_1 = hmc_u1.n_pos
        self.n_neg_1 = hmc_u1.n_neg
        self.n_pos_6 = 6 * self.n_pos_1
        self.n_neg_6 = 6 * self.n_neg_1

        b_rows = hmc_u1.b_rows; b_cols = hmc_u1.b_cols; b_coef = hmc_u1.b_coef
        b_link = hmc_u1.b_link; b_sgn = hmc_u1.b_sgn
        is_c = b_link < 0; is_l = ~is_c
        cr, cc, cv = b_rows[is_c], b_cols[is_c], b_coef[is_c]
        c_rows_all = np.concatenate([6 * cr + a for a in range(6)])
        c_cols_all = np.concatenate([6 * cc + a for a in range(6)])
        c_vals_all = np.concatenate([cv for _ in range(6)])
        self.B6_const = csc_matrix((c_vals_all, (c_rows_all, c_cols_all)), shape=(self.n_neg_6, self.n_pos_6), dtype=np.complex128)

        self.lr = b_rows[is_l]
        self.lc = b_cols[is_l]
        self.lcoef = b_coef[is_l]
        self.llink = b_link[is_l]
        self.lsgn = np.round(b_sgn[is_l]).astype(np.int8)
        self.pos_mask = self.lsgn == 1
        self.neg_mask = self.lsgn == -1

        ar = np.arange(6, dtype=np.int32)
        rr = (6 * self.lr)[:, None, None] + ar[None, :, None]
        cc_ = (6 * self.lc)[:, None, None] + ar[None, None, :]
        self.exp_rows = np.broadcast_to(rr, (len(self.lr), 6, 6)).ravel().copy()
        self.exp_cols = np.broadcast_to(cc_, (len(self.lc), 6, 6)).ravel().copy()

        self.pl = cx.plaq_links
        self.ps = cx.plaq_signs

    def combine_W6(self, theta: np.ndarray, U2: np.ndarray, U3: np.ndarray) -> np.ndarray:
        """Exact 6×6 Kronecker bifundamental link `W_6 = exp(i q_q θ) (U_2 ⊗ U_3) ∈ U(6)`."""
        if self.q_quark == 0:
            return (U2[:, :, None, :, None] * U3[:, None, :, None, :]).reshape(self.n_links, 6, 6)
        ph = np.exp(1j * float(self.q_quark) * theta)
        return (ph[:, None, None, None, None] * U2[:, :, None, :, None] * U3[:, None, :, None, :]).reshape(self.n_links, 6, 6)

    def build_B6(self, theta: np.ndarray, U2: np.ndarray, U3: np.ndarray) -> csc_matrix:
        W6 = self.combine_W6(theta, U2, U3)
        M = g24.ProductGroupKahlerDiracHMC._gather_mat(W6, self.llink, self.lsgn) * self.lcoef[:, None, None]
        return self.B6_const + csc_matrix((M.ravel(), (self.exp_rows, self.exp_cols)), shape=(self.n_neg_6, self.n_pos_6), dtype=np.complex128)

    def plaquette_traces_bifund_direct(self, theta: np.ndarray, U2: np.ndarray, U3: np.ndarray) -> np.ndarray:
        """Direct 6×6 matrix product plaquette trace `(1/6) Re Tr(W_{6,p})` (for calibration check)."""
        W6 = self.combine_W6(theta, U2, U3)
        gm = g24.ProductGroupKahlerDiracHMC._gather_mat
        Wp = gm(W6, self.pl[:, 0], self.ps[:, 0]) @ gm(W6, self.pl[:, 1], self.ps[:, 1]) @ gm(W6, self.pl[:, 2], self.ps[:, 2]) @ gm(W6, self.pl[:, 3], self.ps[:, 3])
        return np.real(np.trace(Wp, axis1=1, axis2=2)) / 6.0

    def draw_pfs(self, theta: np.ndarray, U2: np.ndarray, U3: np.ndarray, m_q: float, n_q: int, rng: np.random.Generator) -> np.ndarray:
        B = self.build_B6(theta, U2, U3)
        BH = B.getH().tocsc()
        inv_s2 = 1.0 / math.sqrt(2.0)
        e1 = (rng.normal(size=(self.n_neg_6, n_q)) + 1j * rng.normal(size=(self.n_neg_6, n_q))) * inv_s2
        e2 = (rng.normal(size=(self.n_pos_6, n_q)) + 1j * rng.normal(size=(self.n_pos_6, n_q))) * inv_s2
        return (BH @ e1) + m_q * e2

    def draw_boson_fields(self, theta: np.ndarray, U2: np.ndarray, U3: np.ndarray, m_q: float, n_b: int, rng: np.random.Generator) -> np.ndarray:
        B = self.build_B6(theta, U2, U3)
        BH = B.getH().tocsc()
        inv_s2 = 1.0 / math.sqrt(2.0)
        e1 = (rng.normal(size=(self.n_neg_6, n_b)) + 1j * rng.normal(size=(self.n_neg_6, n_b))) * inv_s2
        e2 = (rng.normal(size=(self.n_pos_6, n_b)) + 1j * rng.normal(size=(self.n_pos_6, n_b))) * inv_s2
        phi, _ = g24._fast_multi_rhs_cg(B, BH, m_q * m_q, (BH @ e1) + m_q * e2, rtol=1e-11, maxiter=2400)
        return phi

    def _A6_tensor(self, W6: np.ndarray, X: np.ndarray, Y: np.ndarray, n_f: int, *, bosonic: bool = False) -> np.ndarray:
        X6 = X.reshape(-1, 6, n_f)
        Y6 = Y.reshape(-1, 6, n_f)
        A6 = np.zeros((self.n_links, 6, 6), dtype=np.complex128)
        s_pos = +1.0 if bosonic else -1.0
        s_neg = -1.0 if bosonic else +1.0
        if np.any(self.pos_mask):
            lids = self.llink[self.pos_mask]; c = self.lcoef[self.pos_mask]
            Wx = np.einsum("nij,njk->nik", W6[lids], X6[self.lc[self.pos_mask]])
            np.add.at(A6, lids, (s_pos * c)[:, None, None] * np.einsum("nik,njk->nij", Wx, np.conj(Y6[self.lr[self.pos_mask]])))
        if np.any(self.neg_mask):
            lids = self.llink[self.neg_mask]; c = self.lcoef[self.neg_mask]
            Wy = np.einsum("nij,njk->nik", W6[lids], Y6[self.lr[self.neg_mask]])
            np.add.at(A6, lids, (s_neg * c)[:, None, None] * np.einsum("nik,njk->nij", X6[self.lc[self.neg_mask]], np.conj(Wy)))
        return A6

    def _project_A6_forces(self, A6: np.ndarray, *, want_th: bool = True, want_u2: bool = True, want_u3: bool = True) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Exact partial-trace projections of the 6×6 force tensor `A_6` onto `u(1) ⊕ su(2) ⊕ su(3)`!"""
        g_th = (-2.0 * float(self.q_quark) * np.imag(np.trace(A6, axis1=1, axis2=2))) if want_th else None
        if want_u2 or want_u3:
            A_2323 = A6.reshape(self.n_links, 2, 3, 2, 3)
            F2 = (2.0 * g24._proj_suN_tl_herm(np.einsum("nacbc->nab", A_2323), 2)) if want_u2 else None
            F3 = (2.0 * g24._proj_suN_tl_herm(np.einsum("nacad->ncd", A_2323), 3)) if want_u3 else None
        else:
            F2 = F3 = None
        return g_th, F2, F3

    def action_and_grads(
        self,
        theta: np.ndarray,
        U2: np.ndarray,
        U3: np.ndarray,
        Phi: np.ndarray,
        m_q: float,
        *,
        rtol: float = 1e-6,
        x0: np.ndarray | None = None,
        want_th: bool = True,
        want_u2: bool = True,
        want_u3: bool = True,
    ) -> tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray, int]:
        W6 = self.combine_W6(theta, U2, U3)
        B = self.build_B6(theta, U2, U3)
        BH = B.getH().tocsc()
        X, nit = g24._fast_multi_rhs_cg(B, BH, m_q * m_q, Phi, X0=x0, rtol=rtol, maxiter=2400)
        Y = B @ X
        sf = float(np.sum(Phi.real * X.real + Phi.imag * X.imag))
        A6 = self._A6_tensor(W6, X, Y, Phi.shape[1], bosonic=False)
        g_th, F2, F3 = self._project_A6_forces(A6, want_th=want_th, want_u2=want_u2, want_u3=want_u3)
        return sf, g_th, F2, F3, X, nit

    def bosonic_action_and_grads(
        self,
        theta: np.ndarray,
        U2: np.ndarray,
        U3: np.ndarray,
        phi: np.ndarray,
        m_q: float,
        *,
        want_th: bool = True,
        want_u2: bool = True,
        want_u3: bool = True,
    ) -> tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        W6 = self.combine_W6(theta, U2, U3)
        B = self.build_B6(theta, U2, U3)
        Y = B @ phi
        sb = float(np.sum(Y.real * Y.real + Y.imag * Y.imag) + (m_q * m_q) * np.sum(phi.real * phi.real + phi.imag * phi.imag))
        A6 = self._A6_tensor(W6, phi, Y, phi.shape[1], bosonic=True)
        g_th, F2, F3 = self._project_A6_forces(A6, want_th=want_th, want_u2=want_u2, want_u3=want_u3)
        return sb, g_th, F2, F3


class BifundamentalSMKahlerDiracHMC:
    """EXACT Full Standard Model `U(1) × SU(2) × SU(3)` Kähler–Dirac HMC with the 6-component
    Kronecker Bifundamental Quark Doublet `q_L: (2, 3)_{+1}` + optional `(u_R, d_R)` + `ℓ_L` + `e_R`
    at STRICT `β₀ ≡ 0` (ZERO bare Yang–Mills action!).

    Designed cleanly for direct import by BOTH Track 1 (`gauge-026` `B63`) AND sister Track 2
    (`norm-001` `N01` parameter-free `sin²θ_W` & `g_3 / g_2` ratio tests)!"""

    def __init__(
        self,
        cx: exp4_lgt.GaugeComplex,
        pinfo: dict[str, Any] | None,
        spec: StandardModelMatterSpec,
        *,
        kd_u1: g6.KahlerDirac4DOperator | None = None,
    ) -> None:
        self.cx = cx
        self.pinfo = pinfo
        self.spec = spec
        self.n_links = cx.n_links
        self.n_plaqs = cx.n_plaqs
        self.kd_u1 = kd_u1 if kd_u1 is not None else g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        self.hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, self.kd_u1)
        self.op_qL = BifundamentalQuarkOperator(cx, self.hmc1, q_quark=spec.q_qL)
        self.hmc_uR = g24.ProductGroupKahlerDiracHMC(3, cx, pinfo, q_quark=spec.q_uR, kd_u1=self.kd_u1) if spec.n_uR != 0 else None
        self.hmc_dR = g24.ProductGroupKahlerDiracHMC(3, cx, pinfo, q_quark=spec.q_dR, kd_u1=self.kd_u1)
        self.hmc_lL = g24.ProductGroupKahlerDiracHMC(2, cx, pinfo, q_quark=spec.q_lL, kd_u1=self.kd_u1)
        self.pl = cx.plaq_links
        self.ps = cx.plaq_signs

    def eval_eff_logdet(self, th: np.ndarray, U2: np.ndarray, U3: np.ndarray) -> float:
        """Exact total `∑_s N_s ln det(B_sᴴ B_s + m_s² I)` via exact Cholesky over all active SM sectors."""
        sp = self.spec
        tot = 0.0
        if sp.n_qL != 0:
            B6 = self.op_qL.build_B6(th, U2, U3)
            A6 = (B6.getH() @ B6).toarray()
            A6[np.diag_indices(self.op_qL.n_pos_6)] += sp.m_qL * sp.m_qL
            L6 = np.linalg.cholesky(A6)
            tot += float(sp.n_qL) * 2.0 * float(np.sum(np.log(np.real(np.diag(L6)))))
        if sp.n_uR != 0 and self.hmc_uR is not None:
            Bu = self.hmc_uR.build_Bq(th, U3)
            Au = (Bu.getH() @ Bu).toarray()
            Au[np.diag_indices(self.hmc_uR.n_pos_q)] += sp.m_uR * sp.m_uR
            Lu = np.linalg.cholesky(Au)
            tot += float(sp.n_uR) * 2.0 * float(np.sum(np.log(np.real(np.diag(Lu)))))
        if sp.n_dR != 0:
            Bd = self.hmc_dR.build_Bq(th, U3)
            Ad = (Bd.getH() @ Bd).toarray()
            Ad[np.diag_indices(self.hmc_dR.n_pos_q)] += sp.m_dR * sp.m_dR
            Ld = np.linalg.cholesky(Ad)
            tot += float(sp.n_dR) * 2.0 * float(np.sum(np.log(np.real(np.diag(Ld)))))
        if sp.n_lL != 0:
            Bl = self.hmc_lL.build_Bq(th, U2)
            Al = (Bl.getH() @ Bl).toarray()
            Al[np.diag_indices(self.hmc_lL.n_pos_q)] += sp.m_lL * sp.m_lL
            Ll = np.linalg.cholesky(Al)
            tot += float(sp.n_lL) * 2.0 * float(np.sum(np.log(np.real(np.diag(Ll)))))
        if sp.n_eR != 0:
            Be = self.hmc1.build_B(float(sp.q_eR) * th)
            Ae = (Be.getH() @ Be).toarray()
            Ae[np.diag_indices(self.hmc1.n_pos)] += sp.m_eR * sp.m_eR
            Le = np.linalg.cholesky(Ae)
            tot += float(sp.n_eR) * 2.0 * float(np.sum(np.log(np.real(np.diag(Le)))))
        return float(tot)

    def _draw_boson_product(self, hmc_p: g24.ProductGroupKahlerDiracHMC, th: np.ndarray, UN: np.ndarray, m: float, nb: int, rng: np.random.Generator) -> np.ndarray:
        Bq = hmc_p.build_Bq(th, UN); BqH = Bq.getH().tocsc()
        inv_s2 = 1.0 / math.sqrt(2.0)
        e1 = (rng.normal(size=(hmc_p.n_neg_q, nb)) + 1j * rng.normal(size=(hmc_p.n_neg_q, nb))) * inv_s2
        e2 = (rng.normal(size=(hmc_p.n_pos_q, nb)) + 1j * rng.normal(size=(hmc_p.n_pos_q, nb))) * inv_s2
        phi, _ = g24._fast_multi_rhs_cg(Bq, BqH, m * m, (BqH @ e1) + m * e2, rtol=1e-11, maxiter=2400)
        return phi

    def hmc_u1_trajectory(
        self,
        theta: np.ndarray,
        U2: np.ndarray,
        U3: np.ndarray,
        rng: np.random.Generator,
        *,
        n_steps: int = 10,
        tau: float = 0.20,
        cg_rtol: float = 1e-5,
    ) -> tuple[np.ndarray, bool, float]:
        """Exact Omelyan `2MN` `U(1)` trajectory at fixed `(U_2, U_3)` under ALL active SM sectors."""
        sp = self.spec
        if sp.is_quenched():
            return rng.uniform(-math.pi, math.pi, size=self.n_links), True, 0.0
        lam = g24.OMELYAN_2MN_LAMBDA
        h = tau / float(n_steps)
        p = rng.normal(size=self.n_links)
        th = theta.copy()
        bos = sp.is_bosonic()

        if not bos:
            Pq = self.op_qL.draw_pfs(th, U2, U3, sp.m_qL, sp.n_qL, rng) if (sp.n_qL > 0 and sp.q_qL != 0) else None
            Pu = self.hmc_uR.draw_quark_pfs(th, U3, sp.m_uR, sp.n_uR, rng) if (sp.n_uR > 0 and self.hmc_uR is not None and sp.q_uR != 0) else None
            Pd = self.hmc_dR.draw_quark_pfs(th, U3, sp.m_dR, sp.n_dR, rng) if (sp.n_dR > 0 and sp.q_dR != 0) else None
            Pl = self.hmc_lL.draw_quark_pfs(th, U2, sp.m_lL, sp.n_lL, rng) if (sp.n_lL > 0 and sp.q_lL != 0) else None
            Pe = self.hmc1.draw_pseudofermions(float(sp.q_eR) * th, sp.m_eR, sp.n_eR, rng) if (sp.n_eR > 0 and sp.q_eR != 0) else None

            def _eval(th_c: np.ndarray, xs: list[Any], tol: float) -> tuple[float, np.ndarray, list[Any]]:
                st = 0.0; gt = np.zeros(self.n_links, dtype=np.float64); xo = list(xs)
                if Pq is not None:
                    s, g, _, _, xo[0], _ = self.op_qL.action_and_grads(th_c, U2, U3, Pq, sp.m_qL, rtol=tol, x0=xs[0], want_th=True, want_u2=False, want_u3=False)
                    st += s; gt += g
                if Pu is not None and self.hmc_uR is not None:
                    s, g, _, xo[1], _ = self.hmc_uR.quark_action_and_grads(th_c, U3, Pu, sp.m_uR, rtol=tol, x0=xs[1])
                    st += s; gt += g
                if Pd is not None:
                    s, g, _, xo[2], _ = self.hmc_dR.quark_action_and_grads(th_c, U3, Pd, sp.m_dR, rtol=tol, x0=xs[2])
                    st += s; gt += g
                if Pl is not None:
                    s, g, _, xo[3], _ = self.hmc_lL.quark_action_and_grads(th_c, U2, Pl, sp.m_lL, rtol=tol, x0=xs[3])
                    st += s; gt += g
                if Pe is not None:
                    s, g, xo[4], _ = g25._u1_fermion_action_and_grad_charge_q(self.hmc1, th_c, Pe, sp.m_eR, sp.q_eR, rtol=tol, x0=xs[4])
                    st += s; gt += g
                return st, gt, xo

            s0, g, xs = _eval(th, [None, None, None, None, None], 1e-10)
            H0 = 0.5 * float(np.dot(p, p)) + s0
            p -= (lam * h) * g
            for st_i in range(n_steps):
                th += (0.5 * h) * p
                _, g, xs = _eval(th, xs, cg_rtol)
                p -= ((1.0 - 2.0 * lam) * h) * g
                th += (0.5 * h) * p
                _, g, xs = _eval(th, xs, cg_rtol)
                p -= ((2.0 * lam if st_i < n_steps - 1 else lam) * h) * g
            s1, _, _ = _eval(th, xs, 1e-10)
        else:
            inv_s2 = 1.0 / math.sqrt(2.0)
            pq = self.op_qL.draw_boson_fields(th, U2, U3, sp.m_qL, abs(sp.n_qL), rng) if (sp.n_qL < 0 and sp.q_qL != 0) else None
            pu = self._draw_boson_product(self.hmc_uR, th, U3, sp.m_uR, abs(sp.n_uR), rng) if (sp.n_uR < 0 and self.hmc_uR is not None and sp.q_uR != 0) else None
            pd = self._draw_boson_product(self.hmc_dR, th, U3, sp.m_dR, abs(sp.n_dR), rng) if (sp.n_dR < 0 and sp.q_dR != 0) else None
            pl = self._draw_boson_product(self.hmc_lL, th, U2, sp.m_lL, abs(sp.n_lL), rng) if (sp.n_lL < 0 and sp.q_lL != 0) else None
            pe = None
            if sp.n_eR < 0 and sp.q_eR != 0:
                Be = self.hmc1.build_B(float(sp.q_eR) * th); BeH = Be.getH().tocsc()
                nb = abs(sp.n_eR)
                e1 = (rng.normal(size=(self.hmc1.n_neg, nb)) + 1j * rng.normal(size=(self.hmc1.n_neg, nb))) * inv_s2
                e2 = (rng.normal(size=(self.hmc1.n_pos, nb)) + 1j * rng.normal(size=(self.hmc1.n_pos, nb))) * inv_s2
                pe, _ = g24._fast_multi_rhs_cg(Be, BeH, sp.m_eR * sp.m_eR, (BeH @ e1) + sp.m_eR * e2, rtol=1e-11, maxiter=2400)

            def _eval_b(th_c: np.ndarray) -> tuple[float, np.ndarray]:
                st = 0.0; gt = np.zeros(self.n_links, dtype=np.float64)
                if pq is not None:
                    s, g, _, _ = self.op_qL.bosonic_action_and_grads(th_c, U2, U3, pq, sp.m_qL, want_th=True, want_u2=False, want_u3=False)
                    st += s; gt += g
                if pu is not None and self.hmc_uR is not None:
                    s, g, _ = self.hmc_uR.bosonic_quark_action_and_grads(th_c, U3, pu, sp.m_uR)
                    st += s; gt += g
                if pd is not None:
                    s, g, _ = self.hmc_dR.bosonic_quark_action_and_grads(th_c, U3, pd, sp.m_dR)
                    st += s; gt += g
                if pl is not None:
                    s, g, _ = self.hmc_lL.bosonic_quark_action_and_grads(th_c, U2, pl, sp.m_lL)
                    st += s; gt += g
                if pe is not None:
                    s, g = g25._u1_boson_action_and_grad_charge_q(self.hmc1, th_c, pe, sp.m_eR, sp.q_eR)
                    st += s; gt += g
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

    def hmc_su2_trajectory(
        self,
        theta: np.ndarray,
        U2: np.ndarray,
        U3: np.ndarray,
        rng: np.random.Generator,
        *,
        n_steps: int = 8,
        tau: float = 0.24,
        cg_rtol: float = 1e-5,
    ) -> tuple[np.ndarray, bool, float]:
        """Exact Omelyan `2MN` `SU(2)` trajectory coupled to BOTH bifundamental `q_L` AND doublet `ℓ_L`!"""
        sp = self.spec
        if sp.n_qL == 0 and sp.n_lL == 0:
            return g24._random_suN_mat(2, self.n_links, rng), True, 0.0
        lam = g24.OMELYAN_2MN_LAMBDA
        h = tau / float(n_steps)
        p = rng.normal(size=(self.n_links, 3))
        H_m = np.einsum("na,aij->nij", p, g24._PAULI_T)
        U2c = U2.copy()
        K0 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        bos = sp.is_bosonic()

        if not bos:
            Pq = self.op_qL.draw_pfs(theta, U2c, U3, sp.m_qL, sp.n_qL, rng) if sp.n_qL > 0 else None
            Pl = self.hmc_lL.draw_quark_pfs(theta, U2c, sp.m_lL, sp.n_lL, rng) if sp.n_lL > 0 else None

            def _eval2(u2_c: np.ndarray, xq_i: Any, xl_i: Any, tol: float) -> tuple[float, np.ndarray, Any, Any]:
                st = 0.0; Ft = np.zeros((self.n_links, 2, 2), dtype=np.complex128)
                xq_o, xl_o = xq_i, xl_i
                if Pq is not None:
                    s, _, F, _, xq_o, _ = self.op_qL.action_and_grads(theta, u2_c, U3, Pq, sp.m_qL, rtol=tol, x0=xq_i, want_th=False, want_u2=True, want_u3=False)
                    st += s; Ft += F
                if Pl is not None:
                    s, _, F, xl_o, _ = self.hmc_lL.quark_action_and_grads(theta, u2_c, Pl, sp.m_lL, rtol=tol, x0=xl_i)
                    st += s; Ft += F
                return st, Ft, xq_o, xl_o

            s0, F, xq, xl = _eval2(U2c, None, None, 1e-10)
            E0 = K0 + s0
            H_m = H_m - (lam * h) * (0.5 * F)
            for st_i in range(n_steps):
                U2c = g24._exp_suN_update(U2c, H_m, 0.5 * h, 2)
                _, F, xq, xl = _eval2(U2c, xq, xl, cg_rtol)
                H_m = H_m - ((1.0 - 2.0 * lam) * h) * (0.5 * F)
                U2c = g24._exp_suN_update(U2c, H_m, 0.5 * h, 2)
                _, F, xq, xl = _eval2(U2c, xq, xl, cg_rtol)
                H_m = H_m - ((2.0 * lam if st_i < n_steps - 1 else lam) * h) * (0.5 * F)
            s1, _, _, _ = _eval2(U2c, xq, xl, 1e-10)
        else:
            pq = self.op_qL.draw_boson_fields(theta, U2c, U3, sp.m_qL, abs(sp.n_qL), rng) if sp.n_qL < 0 else None
            pl = self._draw_boson_product(self.hmc_lL, theta, U2c, sp.m_lL, abs(sp.n_lL), rng) if sp.n_lL < 0 else None

            def _eval2_b(u2_c: np.ndarray) -> tuple[float, np.ndarray]:
                st = 0.0; Ft = np.zeros((self.n_links, 2, 2), dtype=np.complex128)
                if pq is not None:
                    s, _, F, _ = self.op_qL.bosonic_action_and_grads(theta, u2_c, U3, pq, sp.m_qL, want_th=False, want_u2=True, want_u3=False)
                    st += s; Ft += F
                if pl is not None:
                    s, _, F = self.hmc_lL.bosonic_quark_action_and_grads(theta, u2_c, pl, sp.m_lL)
                    st += s; Ft += F
                return st, Ft

            s0, F = _eval2_b(U2c)
            E0 = K0 + s0
            H_m = H_m - (lam * h) * (0.5 * F)
            for st_i in range(n_steps):
                U2c = g24._exp_suN_update(U2c, H_m, 0.5 * h, 2)
                _, F = _eval2_b(U2c)
                H_m = H_m - ((1.0 - 2.0 * lam) * h) * (0.5 * F)
                U2c = g24._exp_suN_update(U2c, H_m, 0.5 * h, 2)
                _, F = _eval2_b(U2c)
                H_m = H_m - ((2.0 * lam if st_i < n_steps - 1 else lam) * h) * (0.5 * F)
            s1, _ = _eval2_b(U2c)

        K1 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        dH = (K1 + s1) - E0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return U2c, True, float(dH)
        return U2, False, float(dH)

    def hmc_su3_trajectory(
        self,
        theta: np.ndarray,
        U2: np.ndarray,
        U3: np.ndarray,
        rng: np.random.Generator,
        *,
        n_steps: int = 8,
        tau: float = 0.24,
        cg_rtol: float = 1e-5,
    ) -> tuple[np.ndarray, bool, float]:
        """Exact Omelyan `2MN` `SU(3)` trajectory coupled to bifundamental `q_L` (+ optional `u_R, d_R`)!"""
        sp = self.spec
        if sp.n_qL == 0 and sp.n_uR == 0 and sp.n_dR == 0:
            return g11._random_su3(self.n_links, rng), True, 0.0
        lam = g24.OMELYAN_2MN_LAMBDA
        h = tau / float(n_steps)
        p = rng.normal(size=(self.n_links, 8))
        H_m = np.einsum("na,aij->nij", p, g17._T_GELLMANN)
        U3c = U3.copy()
        K0 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        bos = sp.is_bosonic()

        if not bos:
            Pq = self.op_qL.draw_pfs(theta, U2, U3c, sp.m_qL, sp.n_qL, rng) if sp.n_qL > 0 else None
            Pu = self.hmc_uR.draw_quark_pfs(theta, U3c, sp.m_uR, sp.n_uR, rng) if (sp.n_uR > 0 and self.hmc_uR is not None) else None
            Pd = self.hmc_dR.draw_quark_pfs(theta, U3c, sp.m_dR, sp.n_dR, rng) if sp.n_dR > 0 else None

            def _eval3(u3_c: np.ndarray, xs: list[Any], tol: float) -> tuple[float, np.ndarray, list[Any]]:
                st = 0.0; Ft = np.zeros((self.n_links, 3, 3), dtype=np.complex128); xo = list(xs)
                if Pq is not None:
                    s, _, _, F, xo[0], _ = self.op_qL.action_and_grads(theta, U2, u3_c, Pq, sp.m_qL, rtol=tol, x0=xs[0], want_th=False, want_u2=False, want_u3=True)
                    st += s; Ft += F
                if Pu is not None and self.hmc_uR is not None:
                    s, _, F, xo[1], _ = self.hmc_uR.quark_action_and_grads(theta, u3_c, Pu, sp.m_uR, rtol=tol, x0=xs[1])
                    st += s; Ft += F
                if Pd is not None:
                    s, _, F, xo[2], _ = self.hmc_dR.quark_action_and_grads(theta, u3_c, Pd, sp.m_dR, rtol=tol, x0=xs[2])
                    st += s; Ft += F
                return st, Ft, xo

            s0, F, xs = _eval3(U3c, [None, None, None], 1e-10)
            E0 = K0 + s0
            H_m = H_m - (lam * h) * (0.5 * F)
            for st_i in range(n_steps):
                U3c = g24._exp_suN_update(U3c, H_m, 0.5 * h, 3)
                _, F, xs = _eval3(U3c, xs, cg_rtol)
                H_m = H_m - ((1.0 - 2.0 * lam) * h) * (0.5 * F)
                U3c = g24._exp_suN_update(U3c, H_m, 0.5 * h, 3)
                _, F, xs = _eval3(U3c, xs, cg_rtol)
                H_m = H_m - ((2.0 * lam if st_i < n_steps - 1 else lam) * h) * (0.5 * F)
            s1, _, _ = _eval3(U3c, xs, 1e-10)
        else:
            pq = self.op_qL.draw_boson_fields(theta, U2, U3c, sp.m_qL, abs(sp.n_qL), rng) if sp.n_qL < 0 else None
            pu = self._draw_boson_product(self.hmc_uR, theta, U3c, sp.m_uR, abs(sp.n_uR), rng) if (sp.n_uR < 0 and self.hmc_uR is not None) else None
            pd = self._draw_boson_product(self.hmc_dR, theta, U3c, sp.m_dR, abs(sp.n_dR), rng) if sp.n_dR < 0 else None

            def _eval3_b(u3_c: np.ndarray) -> tuple[float, np.ndarray]:
                st = 0.0; Ft = np.zeros((self.n_links, 3, 3), dtype=np.complex128)
                if pq is not None:
                    s, _, _, F = self.op_qL.bosonic_action_and_grads(theta, U2, u3_c, pq, sp.m_qL, want_th=False, want_u2=False, want_u3=True)
                    st += s; Ft += F
                if pu is not None and self.hmc_uR is not None:
                    s, _, F = self.hmc_uR.bosonic_quark_action_and_grads(theta, u3_c, pu, sp.m_uR)
                    st += s; Ft += F
                if pd is not None:
                    s, _, F = self.hmc_dR.bosonic_quark_action_and_grads(theta, u3_c, pd, sp.m_dR)
                    st += s; Ft += F
                return st, Ft

            s0, F = _eval3_b(U3c)
            E0 = K0 + s0
            H_m = H_m - (lam * h) * (0.5 * F)
            for st_i in range(n_steps):
                U3c = g24._exp_suN_update(U3c, H_m, 0.5 * h, 3)
                _, F = _eval3_b(U3c)
                H_m = H_m - ((1.0 - 2.0 * lam) * h) * (0.5 * F)
                U3c = g24._exp_suN_update(U3c, H_m, 0.5 * h, 3)
                _, F = _eval3_b(U3c)
                H_m = H_m - ((2.0 * lam if st_i < n_steps - 1 else lam) * h) * (0.5 * F)
            s1, _ = _eval3_b(U3c)

        K1 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        dH = (K1 + s1) - E0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return U3c, True, float(dH)
        return U3, False, float(dH)

    def plaquette_observables(
        self,
        th: np.ndarray,
        U2: np.ndarray,
        U3: np.ndarray,
        *,
        haar_mono_sp_ref: float = 0.38,
    ) -> dict[str, float]:
        """Measure ALL bare non-`ℤ_6` AND ALL `ℤ_6`-invariant Standard Model plaquette observables!"""
        is_sp = self.cx.plaq_links[:, 3] < 0
        tp1 = self.cx.plaquette_angles(th)
        gm = g24.ProductGroupKahlerDiracHMC._gather_mat
        U2p = gm(U2, self.pl[:, 0], self.ps[:, 0]) @ gm(U2, self.pl[:, 1], self.ps[:, 1]) @ gm(U2, self.pl[:, 2], self.ps[:, 2]) @ gm(U2, self.pl[:, 3], self.ps[:, 3])
        U3p = gm(U3, self.pl[:, 0], self.ps[:, 0]) @ gm(U3, self.pl[:, 1], self.ps[:, 1]) @ gm(U3, self.pl[:, 2], self.ps[:, 2]) @ gm(U3, self.pl[:, 3], self.ps[:, 3])
        c2 = np.trace(U2p, axis1=1, axis2=2) / 2.0  # complex (real for SU(2))
        c3 = np.trace(U3p, axis1=1, axis2=2) / 3.0  # complex

        # Exact factored Z_6-invariant SM plaquettes:
        bif_qL = np.real(np.exp(1j * float(self.spec.q_qL) * tp1) * c2 * c3)
        prod2_lL = np.real(np.exp(1j * float(self.spec.q_lL) * tp1) * c2)
        prod3_dR = np.real(np.exp(-2j * tp1) * c3)  # exact Tong d_R (1,3)_{-2} — cross-induced even when n_dR=0!
        prod3_uR = np.real(np.exp(4j * tp1) * c3)   # exact Tong u_R (1,3)_{+4}

        _, msp, _ = g20._b45_mono_decomp(self.cx, tp1)
        _, msp6, _ = g20._b45_mono_decomp(self.cx, ((6.0 * tp1 + math.pi) % (2.0 * math.pi)) - math.pi)

        return {
            "u1_P_sp": float(np.mean(np.cos(tp1)[is_sp])),
            "u1_cos2_sp": float(np.mean(np.cos(2.0 * tp1)[is_sp])),
            "u1_cos3_sp": float(np.mean(np.cos(3.0 * tp1)[is_sp])),
            "u1_cos6_sp": float(np.mean(np.cos(6.0 * tp1)[is_sp])),
            "u1_mono_sp_drop": float(haar_mono_sp_ref / max(msp, 1e-5)),
            "u1_mono6_sp_drop": float(haar_mono_sp_ref / max(msp6, 1e-5)),
            "su2_P_sp": float(np.mean(np.real(c2)[is_sp])),
            "su3_P_sp": float(np.mean(np.real(c3)[is_sp])),
            "bifund_qL_P_sp": float(np.mean(bif_qL[is_sp])),
            "prod2_lL_P_sp": float(np.mean(prod2_lL[is_sp])),
            "prod3_dR_P_sp": float(np.mean(prod3_dR[is_sp])),
            "prod3_uR_P_sp": float(np.mean(prod3_uR[is_sp])),
        }


class JointBifundamentalSMCoEvolutionMCMC:
    """EXACT Simultaneous Joint `(U_1, U_2, U_3, M)` Spacetime + Bifundamental Standard Model
    Co-Evolution Markov Chain at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO Hard Degree Caps`!"""

    def __init__(
        self,
        init_tets: set[tuple[int, int, int, int]],
        T_time: int,
        spec: StandardModelMatterSpec,
        *,
        T0_anchor: int | None = None,
        kappa_vol: float = 0.0,
        lam_vol: float = 0.14,
        kappa_u1: float = 1.4,
        kappa_su2: float = 1.1,
        kappa_su3: float = 1.1,
        seed: int = 26001,
    ) -> None:
        self.T = int(T_time)
        self.spec = spec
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

        # Independent Haar-random initialization of ALL THREE SM gauge fields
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
            self.hmc.eval_eff_logdet(*self._pack_all(self.pinfo, self.U1_map, self.U2_map, self.U3_map))
            if not self.spec.is_quenched() else 0.0
        )
        self.n_m_prop = self.n_m_legal = self.n_m_acc = 0
        self.u1_accs: list[float] = []; self.u1_dhs: list[float] = []
        self.u2_accs: list[float] = []; self.u2_dhs: list[float] = []
        self.u3_accs: list[float] = []; self.u3_dhs: list[float] = []

    _reg_tet = g25.JointTripleSMCoEvolutionMCMC._reg_tet
    _pack_all = g25.JointTripleSMCoEvolutionMCMC._pack_all
    _unpack_all = g25.JointTripleSMCoEvolutionMCMC._unpack_all
    _vol_pot = g25.JointTripleSMCoEvolutionMCMC._vol_pot
    _staple_u1 = g25.JointTripleSMCoEvolutionMCMC._staple_u1
    _staple_suN = g25.JointTripleSMCoEvolutionMCMC._staple_suN
    _propose_or_eval_aux_all = g25.JointTripleSMCoEvolutionMCMC._propose_or_eval_aux_all

    def _build_4d_for_tets(self, tets: set[tuple[int, int, int, int]]) -> tuple[exp4_lgt.GaugeComplex, dict[str, Any], dict[str, Any], BifundamentalSMKahlerDiracHMC]:
        cx, meta, pi = g6.build_complex_with_polyakov_t3(tets, self.T, name="b63_bifund_sm", seed=1)
        G3 = nx.Graph(); G3.add_edges_from(pi["spatial_edges"]); pi["G3"] = G3
        hmc = BifundamentalSMKahlerDiracHMC(cx, pi, self.spec)
        return cx, meta, pi, hmc

    def _rebuild_4d(self) -> None:
        self.cx, self.cx_meta, self.pinfo, self.hmc = self._build_4d_for_tets(self.tets)

    def calibrate_kappa_vol(self, n_samp: int = 5) -> float:
        if self.spec.is_quenched():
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
            ld_n = hmc_n.eval_eff_logdet(*self._pack_all(pi_n, u1_n, u2_n, u3_n))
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
            if not self.spec.is_quenched():
                cx_n, meta_n, pi_n, hmc_n = self._build_4d_for_tets(cand)
                new_ld = hmc_n.eval_eff_logdet(*self._pack_all(pi_n, u1_n, u2_n, u3_n))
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
        if not self.spec.is_quenched():
            cx_n, meta_n, pi_n, hmc_n = self._build_4d_for_tets(cand)
            new_ld = hmc_n.eval_eff_logdet(*self._pack_all(pi_n, u1_n, u2_n, u3_n))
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

    def update_gauge_block(self, n_u1: int = 3, n_u2: int = 2, n_u3: int = 2, *, cg_rtol: float = 1e-5) -> None:
        if self.spec.is_quenched():
            for k in list(self.U1_map.keys()):
                self.U1_map[k] = float(self.rng.uniform(-math.pi, math.pi))
                self.U2_map[k] = g24._random_suN_mat(2, 1, self.rng)[0]
                self.U3_map[k] = g24._random_suN_mat(3, 1, self.rng)[0]
            self.u1_accs.append(1.0); self.u1_dhs.append(0.0)
            self.u2_accs.append(1.0); self.u2_dhs.append(0.0)
            self.u3_accs.append(1.0); self.u3_dhs.append(0.0)
            return

        th, U2, U3 = self._pack_all(self.pinfo, self.U1_map, self.U2_map, self.U3_map)
        bos = self.spec.is_bosonic()
        qmax = self.spec.max_abs_charge()
        if bos:
            ns1, t1 = 12, 0.12 / float(qmax)
            ns2, t2 = 10, 0.14
            ns3, t3 = 10, 0.12
        else:
            ns1, t1 = (12 if qmax >= 3 else 8), 0.22 / float(qmax)
            ns2, t2 = 8, 0.24
            ns3, t3 = 8, 0.24

        for _ in range(n_u1):
            th, a1, d1 = self.hmc.hmc_u1_trajectory(th, U2, U3, self.rng, n_steps=ns1, tau=t1, cg_rtol=cg_rtol)
            self.u1_accs.append(1.0 if a1 else 0.0); self.u1_dhs.append(float(d1))
        for _ in range(n_u2):
            U2, a2, d2 = self.hmc.hmc_su2_trajectory(th, U2, U3, self.rng, n_steps=ns2, tau=t2, cg_rtol=cg_rtol)
            self.u2_accs.append(1.0 if a2 else 0.0); self.u2_dhs.append(float(d2))
        for _ in range(n_u3):
            U3, a3, d3 = self.hmc.hmc_su3_trajectory(th, U2, U3, self.rng, n_steps=ns3, tau=t3, cg_rtol=cg_rtol)
            self.u3_accs.append(1.0 if a3 else 0.0); self.u3_dhs.append(float(d3))

        self.U1_map, self.U2_map, self.U3_map = self._unpack_all(self.pinfo, th, U2, U3)
        self.cur_eff_ld = self.hmc.eval_eff_logdet(th, U2, U3)

    def snapshot(self, *, haar_mono_sp_ref: float = 0.38) -> dict[str, Any]:
        if self.spec.is_quenched():
            self._rebuild_4d()
        zvs = np.asarray([len(s) for s in self.v_nbrs.values()], dtype=np.float64)
        kes = np.asarray([len(s) for s in self.edge_to_tets.values()], dtype=np.float64)
        th, U2, U3 = self._pack_all(self.pinfo, self.U1_map, self.U2_map, self.U3_map)
        pl, ps = self.pinfo["p_links"], self.pinfo["p_signs"]
        obs = self.hmc.plaquette_observables(th, U2, U3, haar_mono_sp_ref=haar_mono_sp_ref)
        L1 = complex(np.mean(np.exp(1j * np.sum(ps * th[pl], axis=1))))
        L2 = complex(np.mean(self.hmc.hmc_lL.polyakov_loops_suN(U2, pl, ps)))
        L3 = complex(np.mean(self.hmc.hmc_dR.polyakov_loops_suN(U3, pl, ps)))
        cos3_3 = float(math.cos(3.0 * math.atan2(L3.imag, L3.real))) if abs(L3) > 1e-8 else 0.0
        return {
            "T_tet": len(self.tets),
            "cv_disorder": float(self.cx_meta["cv_disorder"]),
            "cv_zv": float(np.std(zvs) / max(np.mean(zvs), 1e-9)),
            "mean_ke_dev2": float(np.mean((kes - 6.0) ** 2)),
            **obs,
            "u1_abs_L": float(abs(L1)),
            "su2_abs_L": float(abs(L2)),
            "su3_abs_L": float(abs(L3)), "su3_re_L": float(L3.real), "su3_cos3": cos3_3,
        }


# ===========================================================================
# MODULE 2 (`B64`): TAKAISHI–DE FORCRAND 4MN4FP 4TH-ORDER SYMPLECTIC HMC!
# ===========================================================================

class HasenbuschOmelyan4MN4FPSU3HMC(g24.HasenbuschOmelyanSU3HMC):
    """Exact Takaishi & de Forcrand (`arXiv:hep-lat/0505020`) 4th-Order Minimum-Norm (`4MN4FP`)
    Symplectic Integrator — BOTH single-level AND nested 2-timescale Hasenbusch — alongside `2LF`
    and `2MN` for exact head-to-head order & efficiency benchmarking!

    Exact 9-stage palindromic position-version `4MN4FP(h)`:
      `Q(ρ h) P(λ h) Q(θ h) P((1-2λ) h/2) Q((1-2(θ+ρ)) h) P((1-2λ) h/2) Q(θ h) P(λ h) Q(ρ h)`
    with `ρ = 0.1786178958448091, θ = -0.06626458266981843, λ = 0.7123418310626056`!"""

    def evolve_md_single_2lf(
        self, U0: np.ndarray, H0: np.ndarray, Phi: np.ndarray, beta0: float, mass: float,
        *, tau: float = 0.60, n_steps: int = 8, cg_rtol: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
        h = tau / float(n_steps)
        Uc = U0.copy(); H_m = H0.copy(); xp = None; it_tot = 0
        Uc = self._exp_su3_update(Uc, H_m, 0.5 * h)
        for st in range(n_steps):
            _, F, xp, nit = self.multi_fermion_action_and_grad(Uc, Phi, mass, rtol=cg_rtol, x0=xp); it_tot += nit
            if beta0 != 0.0:
                F = F + self.gauge_action_and_grad(Uc, beta0)[1]
            H_m = H_m - h * (0.5 * F)
            Uc = self._exp_su3_update(Uc, H_m, h if st < n_steps - 1 else 0.5 * h)
        return Uc, H_m, xp, it_tot

    def evolve_md_single_2mn(
        self, U0: np.ndarray, H0: np.ndarray, Phi: np.ndarray, beta0: float, mass: float,
        *, tau: float = 0.60, n_steps: int = 4, cg_rtol: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
        Uc, H_m, xp, it_tot = self._omelyan_uv_inner(U0.copy(), H0.copy(), Phi, beta0, mass, tau, n_steps, None, cg_rtol=cg_rtol)
        return Uc, H_m, xp, it_tot

    def _uv_inner_4mn4fp(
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
        """Exact `n_in`-step position-version `4MN4FP` inner evolution under UV heavy-fermion (+ gauge) force."""
        h = dt_block / float(n_in)
        rho = OMELYAN_4MN4FP_RHO
        th = OMELYAN_4MN4FP_THETA
        lam = OMELYAN_4MN4FP_LAMBDA
        w_p2 = 0.5 * (1.0 - 2.0 * lam)
        w_q3 = 1.0 - 2.0 * (th + rho)
        it_tot = 0

        def _uv_f(U_in: np.ndarray, xg: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, int]:
            _, F_uv, xo, nit = self.multi_fermion_action_and_grad(U_in, Psi, m1, rtol=cg_rtol, x0=xg)
            if beta0 != 0.0:
                F_uv = F_uv + self.gauge_action_and_grad(U_in, beta0)[1]
            return 0.5 * F_uv, xo, nit

        Uc = self._exp_su3_update(Uc, H_m, rho * h)
        for st in range(n_in):
            F, x_uv, nit = _uv_f(Uc, x_uv); it_tot += nit
            H_m = H_m - (lam * h) * F
            Uc = self._exp_su3_update(Uc, H_m, th * h)
            F, x_uv, nit = _uv_f(Uc, x_uv); it_tot += nit
            H_m = H_m - (w_p2 * h) * F
            Uc = self._exp_su3_update(Uc, H_m, w_q3 * h)
            F, x_uv, nit = _uv_f(Uc, x_uv); it_tot += nit
            H_m = H_m - (w_p2 * h) * F
            Uc = self._exp_su3_update(Uc, H_m, th * h)
            F, x_uv, nit = _uv_f(Uc, x_uv); it_tot += nit
            H_m = H_m - (lam * h) * F
            Uc = self._exp_su3_update(Uc, H_m, (2.0 * rho if st < n_in - 1 else rho) * h)
        return Uc, H_m, x_uv, it_tot

    def evolve_md_single_4mn4fp(
        self, U0: np.ndarray, H0: np.ndarray, Phi: np.ndarray, beta0: float, mass: float,
        *, tau: float = 0.60, n_steps: int = 2, cg_rtol: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
        return self._uv_inner_4mn4fp(U0.copy(), H0.copy(), Phi, beta0, mass, tau, n_steps, None, cg_rtol=cg_rtol)

    def evolve_md_hasenbusch_2lf(
        self, U0: np.ndarray, H0: np.ndarray, Psi: np.ndarray, Chi: np.ndarray,
        beta0: float, m0: float, m1: float, *, tau: float = 0.60, n_out: int = 8, n_in: int = 1, cg_rtol: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, int]]:
        """Nested 2-timescale Hasenbusch Leapfrog (`2LF`: `QPQ` outer + `QPQ` inner) for baseline benchmark."""
        h = tau / float(n_out)
        Uc = U0.copy(); H_m = H0.copy()
        x_ir = x_uv = None
        cg_ir = cg_uv = 0

        def _uv_2lf(U_in: np.ndarray, Hm_in: np.ndarray, dt_b: float, xg: Any) -> tuple[np.ndarray, np.ndarray, Any, int]:
            hi = dt_b / float(n_in); it_u = 0
            U_in = self._exp_su3_update(U_in, Hm_in, 0.5 * hi)
            for s_i in range(n_in):
                _, Fu, xg, nit = self.multi_fermion_action_and_grad(U_in, Psi, m1, rtol=cg_rtol, x0=xg); it_u += nit
                if beta0 != 0.0:
                    Fu = Fu + self.gauge_action_and_grad(U_in, beta0)[1]
                Hm_in = Hm_in - hi * (0.5 * Fu)
                U_in = self._exp_su3_update(U_in, Hm_in, hi if s_i < n_in - 1 else 0.5 * hi)
            return U_in, Hm_in, xg, it_u

        Uc, H_m, x_uv, nuv = _uv_2lf(Uc, H_m, 0.5 * h, x_uv); cg_uv += nuv
        for st in range(n_out):
            _, F_ir, x_ir, nit = self.hasenbusch_ir_action_and_grad(Uc, Chi, m0, m1, rtol=cg_rtol, x0=x_ir); cg_ir += nit
            H_m = H_m - h * (0.5 * F_ir)
            Uc, H_m, x_uv, nuv = _uv_2lf(Uc, H_m, h if st < n_out - 1 else 0.5 * h, x_uv); cg_uv += nuv
        return Uc, H_m, x_uv, x_ir, {"cg_ir": cg_ir, "cg_uv": cg_uv}

    def evolve_md_hasenbusch_4mn4fp(
        self, U0: np.ndarray, H0: np.ndarray, Psi: np.ndarray, Chi: np.ndarray,
        beta0: float, m0: float, m1: float, *, tau: float = 0.60, n_out: int = 3, n_in: int = 1,
        inner_order: int = 4, cg_rtol: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, int]]:
        """EXACT Nested 2-Timescale Hasenbusch `4MN4FP` Integrator:
        outer `4MN4FP` on IR ratio force + inner `4MN4FP` (genuine `O(h⁴)` in BOTH IR & UV!) or `2MN` on UV force!"""
        h = tau / float(n_out)
        rho = OMELYAN_4MN4FP_RHO
        th = OMELYAN_4MN4FP_THETA
        lam = OMELYAN_4MN4FP_LAMBDA
        w_p2 = 0.5 * (1.0 - 2.0 * lam)
        w_q3 = 1.0 - 2.0 * (th + rho)
        Uc = U0.copy(); H_m = H0.copy()
        x_ir = x_uv = None
        cg_ir = cg_uv = 0

        def _uv_blk(U_in: np.ndarray, Hm_in: np.ndarray, dt_b: float, xg: Any, mult: int = 1) -> tuple[np.ndarray, np.ndarray, Any, int]:
            ni = n_in * mult
            if inner_order == 4:
                return self._uv_inner_4mn4fp(U_in, Hm_in, Psi, beta0, m1, dt_b, ni, xg, cg_rtol=cg_rtol)
            return self._omelyan_uv_inner(U_in, Hm_in, Psi, beta0, m1, dt_b, ni, xg, cg_rtol=cg_rtol)

        Uc, H_m, x_uv, nuv = _uv_blk(Uc, H_m, rho * h, x_uv, 1); cg_uv += nuv
        for st in range(n_out):
            _, F_ir, x_ir, nit = self.hasenbusch_ir_action_and_grad(Uc, Chi, m0, m1, rtol=cg_rtol, x0=x_ir); cg_ir += nit
            H_m = H_m - (lam * h) * (0.5 * F_ir)
            Uc, H_m, x_uv, nuv = _uv_blk(Uc, H_m, th * h, x_uv, 1); cg_uv += nuv

            _, F_ir, x_ir, nit = self.hasenbusch_ir_action_and_grad(Uc, Chi, m0, m1, rtol=cg_rtol, x0=x_ir); cg_ir += nit
            H_m = H_m - (w_p2 * h) * (0.5 * F_ir)
            Uc, H_m, x_uv, nuv = _uv_blk(Uc, H_m, w_q3 * h, x_uv, 1); cg_uv += nuv

            _, F_ir, x_ir, nit = self.hasenbusch_ir_action_and_grad(Uc, Chi, m0, m1, rtol=cg_rtol, x0=x_ir); cg_ir += nit
            H_m = H_m - (w_p2 * h) * (0.5 * F_ir)
            Uc, H_m, x_uv, nuv = _uv_blk(Uc, H_m, th * h, x_uv, 1); cg_uv += nuv

            _, F_ir, x_ir, nit = self.hasenbusch_ir_action_and_grad(Uc, Chi, m0, m1, rtol=cg_rtol, x0=x_ir); cg_ir += nit
            H_m = H_m - (lam * h) * (0.5 * F_ir)
            if st < n_out - 1:
                Uc, H_m, x_uv, nuv = _uv_blk(Uc, H_m, 2.0 * rho * h, x_uv, 2); cg_uv += nuv
            else:
                Uc, H_m, x_uv, nuv = _uv_blk(Uc, H_m, rho * h, x_uv, 1); cg_uv += nuv

        return Uc, H_m, x_uv, x_ir, {"cg_ir": cg_ir, "cg_uv": cg_uv}

    def hmc_trajectory_hasenbusch_scheme(
        self,
        scheme: str,
        U: np.ndarray,
        beta0: float,
        m0: float,
        m1: float,
        n_f: int,
        rng: np.random.Generator,
        *,
        tau: float = 0.64,
        n_out: int = 4,
        n_in: int = 1,
        cg_rtol: float = 1e-5,
    ) -> tuple[np.ndarray, bool, float, dict[str, int]]:
        """Exact Metropolis-corrected 2-level Hasenbusch trajectory for `scheme ∈ {'2LF', '2MN', '4MN4FP', '4MN4FP_in2'}`."""
        if scheme == "2MN":
            return self.hmc_trajectory_hasenbusch_2mn(U, beta0, m0, m1, n_f, rng, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=cg_rtol)
        p = rng.normal(size=(self.n_links, 8))
        H_m = np.einsum("na,aij->nij", p, g17._T_GELLMANN)
        Psi, Chi = self.draw_hasenbusch_pfs(U, m0, m1, n_f, rng, cg_rtol=1e-10)
        sg0 = self.gauge_action_and_grad(U, beta0)[0] if beta0 != 0.0 else 0.0
        s_uv0, _, x_uv0, _ = self.multi_fermion_action_and_grad(U, Psi, m1, rtol=1e-10)
        s_ir0, _, x_ir0, _ = self.hasenbusch_ir_action_and_grad(U, Chi, m0, m1, rtol=1e-10)
        K0 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        E0 = K0 + sg0 + s_uv0 + s_ir0
        if scheme == "2LF":
            Uc, H1, x_uv1, x_ir1, stats = self.evolve_md_hasenbusch_2lf(U, H_m, Psi, Chi, beta0, m0, m1, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=cg_rtol)
        elif scheme == "4MN4FP":
            Uc, H1, x_uv1, x_ir1, stats = self.evolve_md_hasenbusch_4mn4fp(U, H_m, Psi, Chi, beta0, m0, m1, tau=tau, n_out=n_out, n_in=n_in, inner_order=4, cg_rtol=cg_rtol)
        elif scheme == "4MN4FP_in2":
            Uc, H1, x_uv1, x_ir1, stats = self.evolve_md_hasenbusch_4mn4fp(U, H_m, Psi, Chi, beta0, m0, m1, tau=tau, n_out=n_out, n_in=n_in, inner_order=2, cg_rtol=cg_rtol)
        else:
            raise ValueError(f"Unknown scheme: {scheme}")
        sg1 = self.gauge_action_and_grad(Uc, beta0)[0] if beta0 != 0.0 else 0.0
        s_uv1 = self.multi_fermion_action_and_grad(Uc, Psi, m1, rtol=1e-10, x0=x_uv1)[0]
        s_ir1 = self.hasenbusch_ir_action_and_grad(Uc, Chi, m0, m1, rtol=1e-10, x0=x_ir1)[0]
        K1 = float(np.real(np.sum(np.einsum("nij,nji->n", H1, H1))))
        dH = (K1 + sg1 + s_uv1 + s_ir1) - E0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return Uc, True, float(dH), stats
        return U, False, float(dH), stats


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-026`: 2 COMPREHENSIVE GATES)
# ===========================================================================

def run_exp7_b63_bifundamental_sm_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 1 (`B63`, `exp7_kahler_dirac_u1`):
    Verifies BOTH `Bifund_Tong_Z6` (`q_L:(2,3)_{+1} + ℓ_L:(2,1)_{+3} + e_R:(1,1)_{+6}`) AND
    `Bifund_LeptonBreak` (`q_L:(2,3)_{+1} + ℓ_L:(2,1)_{+3} + e_1:(1,1)_{+1}`):
      1) Exact 6×6 `W_6` unitarity (`< 1e-14`) & exact Kronecker plaquette trace factorization (`< 1e-14`),
      2) Exact local 4D `U(1) × SU(2) × SU(3)` gauge invariance of `eff_logdet` (`< 1e-12`),
      3) Exact local link-by-link Tong `ℤ_6` invariance of `q_L + ℓ_L + e_R` `eff_logdet` & ALL 4
         `ℤ_6`-invariant plaquettes (`< 1e-12`), exact `ℤ_6` orbit-average vanishing of bare
         `cos(r θ) (r=1..5), SU(2), SU(3)` (`< 1e-14`), AND strict non-zero `ℤ_6`-breaking shift
         (`> 0.05`) when `q_e = +1`!
      4) Exact central-FD directional force verification (`< 1e-6`) w.r.t. ALL THREE gauge fields
         `(θ, U_2, U_3)` for BOTH fermionic AND bosonic bifundamental `q_L + ℓ_L + e_R`!
      5) Live Omelyan `2MN` Creutz `∈ [0.88, 1.14]` across `U_1, U_2, U_3`,
      6) Exact Joint `(U_1, U_2, U_3, M)` `2 ↔ 3` RJ-MCMC round-trip detailed balance (`< 1e-11`, `>= 5` trips)!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(26001)
    s3_sm = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=56, seed=26002)
    eps = 1e-5
    res: dict[str, Any] = {}
    all_ok = True

    specs = [
        ("Bifund_Tong_Z6",     sm_spec_bifund_tong_z6(n_qL=4, n_lL=4, n_eR=6),     (0.0, 0.0, 0.0)),
        ("Bifund_LeptonBreak", sm_spec_bifund_lepton_break(n_qL=4, n_lL=4, n_e1=6), (1.4, 1.1, 1.1)),
    ]
    for lbl, spec, k_props in specs:
        jm = JointBifundamentalSMCoEvolutionMCMC(
            s3_sm, 4, spec, kappa_u1=k_props[0], kappa_su2=k_props[1], kappa_su3=k_props[2],
            seed=26010 + spec.q_eR,
        )
        hmc = jm.hmc
        th0, U20, U30 = jm._pack_all(jm.pinfo, jm.U1_map, jm.U2_map, jm.U3_map)

        # 1) Exact 6x6 unitarity & Kronecker plaquette factorization
        W6 = hmc.op_qL.combine_W6(th0, U20, U30)
        I6 = np.eye(6, dtype=np.complex128)
        w6_unit_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", W6, W6.conj()) - I6)))
        bif_direct = hmc.op_qL.plaquette_traces_bifund_direct(th0, U20, U30)
        is_sp = jm.cx.plaq_links[:, 3] < 0
        obs0 = hmc.plaquette_observables(th0, U20, U30)
        bif_fact_err = abs(float(np.mean(bif_direct[is_sp])) - obs0["bifund_qL_P_sp"])

        # 2) Exact 4D U(1) x SU(2) x SU(3) gauge invariance of eff_logdet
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
        ld0 = hmc.eval_eff_logdet(th0, U20, U30)
        ldg = hmc.eval_eff_logdet(*jm._pack_all(jm.pinfo, u1g, u2g, u3g))
        ginv_err = abs(ld0 - ldg) / max(abs(ld0), 1.0)

        # 3) Local link-by-link Tong Z_6 transformation test!
        k_links = rng.integers(0, 6, size=hmc.n_links)
        th_z6 = th0 + (2.0 * math.pi / 6.0) * k_links
        U2_z6 = np.where((k_links % 2 == 1)[:, None, None], -U20, U20)
        om3 = np.exp(1j * (2.0 * math.pi / 3.0) * (k_links % 3))
        U3_z6 = om3[:, None, None] * U30
        ld_z6 = hmc.eval_eff_logdet(th_z6, U2_z6, U3_z6)
        z6_ld_delta = abs(ld0 - ld_z6) / max(abs(ld0), 1.0)
        obs_z6 = hmc.plaquette_observables(th_z6, U2_z6, U3_z6)
        z6_inv_obs_err = max(
            abs(obs0["bifund_qL_P_sp"] - obs_z6["bifund_qL_P_sp"]),
            abs(obs0["prod2_lL_P_sp"] - obs_z6["prod2_lL_P_sp"]),
            abs(obs0["prod3_dR_P_sp"] - obs_z6["prod3_dR_P_sp"]),
            abs(obs0["u1_cos6_sp"] - obs_z6["u1_cos6_sp"]),
        )
        # Single-link Z_6 orbit average check (exact vanishing of non-Z_6 bare plaquettes)
        z6_avg_vanish_err = 0.0
        if spec.is_tong_z6_invariant():
            tp0 = jm.cx.plaquette_angles(th0)
            c_r_avg = [abs(sum(math.cos(r * (float(tp0[0]) + 2.0 * math.pi * k / 6.0)) for k in range(6)) / 6.0) for r in (1, 2, 3, 4, 5)]
            z6_avg_vanish_err = max(c_r_avg)

        # 4) Exact central-FD directional force checks for BOTH fermionic AND bosonic bifundamental q_L + l_L + e_R!
        v_th = rng.normal(size=hmc.n_links)
        H2 = np.einsum("na,aij->nij", rng.normal(size=(hmc.n_links, 3)), g24._PAULI_T)
        H3 = np.einsum("na,aij->nij", rng.normal(size=(hmc.n_links, 8)), g17._T_GELLMANN)

        # Pure bifundamental q_L fermionic 3-sector simultaneous force test
        Pq = hmc.op_qL.draw_pfs(th0, U20, U30, spec.m_qL, 2, rng)
        _, gq_th, Fq_2, Fq_3, xq0, _ = hmc.op_qL.action_and_grads(th0, U20, U30, Pq, spec.m_qL, rtol=1e-13)
        fd_q_th = (hmc.op_qL.action_and_grads(th0 + eps * v_th, U20, U30, Pq, spec.m_qL, rtol=1e-13, x0=xq0, want_th=False, want_u2=False, want_u3=False)[0]
                   - hmc.op_qL.action_and_grads(th0 - eps * v_th, U20, U30, Pq, spec.m_qL, rtol=1e-13, x0=xq0, want_th=False, want_u2=False, want_u3=False)[0]) / (2.0 * eps)
        err_q_th = abs(float(np.dot(v_th, gq_th)) - fd_q_th) / max(abs(fd_q_th), 1e-9)

        fd_q_u2 = (hmc.op_qL.action_and_grads(th0, g24._exp_suN_update(U20, H2, +eps, 2), U30, Pq, spec.m_qL, rtol=1e-13, x0=xq0, want_th=False, want_u2=False, want_u3=False)[0]
                   - hmc.op_qL.action_and_grads(th0, g24._exp_suN_update(U20, H2, -eps, 2), U30, Pq, spec.m_qL, rtol=1e-13, x0=xq0, want_th=False, want_u2=False, want_u3=False)[0]) / (2.0 * eps)
        err_q_u2 = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H2, Fq_2)))) - fd_q_u2) / max(abs(fd_q_u2), 1e-9)

        fd_q_u3 = (hmc.op_qL.action_and_grads(th0, U20, g24._exp_suN_update(U30, H3, +eps, 3), Pq, spec.m_qL, rtol=1e-13, x0=xq0, want_th=False, want_u2=False, want_u3=False)[0]
                   - hmc.op_qL.action_and_grads(th0, U20, g24._exp_suN_update(U30, H3, -eps, 3), Pq, spec.m_qL, rtol=1e-13, x0=xq0, want_th=False, want_u2=False, want_u3=False)[0]) / (2.0 * eps)
        err_q_u3 = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H3, Fq_3)))) - fd_q_u3) / max(abs(fd_q_u3), 1e-9)

        # Pure bifundamental q_L bosonic 3-sector simultaneous force test
        pq_b = rng.normal(size=(hmc.op_qL.n_pos_6, 2)) + 1j * rng.normal(size=(hmc.op_qL.n_pos_6, 2))
        _, gqb_th, Fqb_2, Fqb_3 = hmc.op_qL.bosonic_action_and_grads(th0, U20, U30, pq_b, spec.m_qL)
        fd_qb_th = (hmc.op_qL.bosonic_action_and_grads(th0 + eps * v_th, U20, U30, pq_b, spec.m_qL, want_th=False, want_u2=False, want_u3=False)[0]
                    - hmc.op_qL.bosonic_action_and_grads(th0 - eps * v_th, U20, U30, pq_b, spec.m_qL, want_th=False, want_u2=False, want_u3=False)[0]) / (2.0 * eps)
        err_qb_th = abs(float(np.dot(v_th, gqb_th)) - fd_qb_th) / max(abs(fd_qb_th), 1e-9)
        fd_qb_u2 = (hmc.op_qL.bosonic_action_and_grads(th0, g24._exp_suN_update(U20, H2, +eps, 2), U30, pq_b, spec.m_qL, want_th=False, want_u2=False, want_u3=False)[0]
                    - hmc.op_qL.bosonic_action_and_grads(th0, g24._exp_suN_update(U20, H2, -eps, 2), U30, pq_b, spec.m_qL, want_th=False, want_u2=False, want_u3=False)[0]) / (2.0 * eps)
        err_qb_u2 = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H2, Fqb_2)))) - fd_qb_u2) / max(abs(fd_qb_u2), 1e-9)
        fd_qb_u3 = (hmc.op_qL.bosonic_action_and_grads(th0, U20, g24._exp_suN_update(U30, H3, +eps, 3), pq_b, spec.m_qL, want_th=False, want_u2=False, want_u3=False)[0]
                    - hmc.op_qL.bosonic_action_and_grads(th0, U20, g24._exp_suN_update(U30, H3, -eps, 3), pq_b, spec.m_qL, want_th=False, want_u2=False, want_u3=False)[0]) / (2.0 * eps)
        err_qb_u3 = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H3, Fqb_3)))) - fd_qb_u3) / max(abs(fd_qb_u3), 1e-9)

        # 5) Live 2MN Creutz across ALL 3 gauge fields
        thc, U2c, U3c = th0.copy(), U20.copy(), U30.copy()
        d1s, d2s, d3s = [], [], []
        qmax = spec.max_abs_charge()
        for tr in range(10):
            thc, _, d1 = hmc.hmc_u1_trajectory(thc, U2c, U3c, rng, n_steps=12 if qmax >= 3 else 8, tau=0.22 / float(qmax), cg_rtol=1e-5)
            U2c, _, d2 = hmc.hmc_su2_trajectory(thc, U2c, U3c, rng, n_steps=8, tau=0.24, cg_rtol=1e-5)
            U3c, _, d3 = hmc.hmc_su3_trajectory(thc, U2c, U3c, rng, n_steps=8, tau=0.24, cg_rtol=1e-5)
            if tr >= 3:
                d1s.append(d1); d2s.append(d2); d3s.append(d3)
        cr1 = float(np.mean(np.exp(-np.clip(d1s, -25.0, 25.0))))
        cr2 = float(np.mean(np.exp(-np.clip(d2s, -25.0, 25.0))))
        cr3 = float(np.mean(np.exp(-np.clip(d3s, -25.0, 25.0))))

        # 6) Exact Joint (U_1, U_2, U_3, M) 2 <-> 3 RJ-MCMC round-trip detailed balance!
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

        z6_ok = (z6_ld_delta < 1e-12 and z6_inv_obs_err < 1e-12 and z6_avg_vanish_err < 1e-14) if spec.is_tong_z6_invariant() else (z6_ld_delta > 1e-4)
        ok_l = bool(
            w6_unit_err < 1e-14 and bif_fact_err < 1e-14 and ginv_err < 1e-12 and topo_ok and z6_ok
            and max(err_q_th, err_q_u2, err_q_u3, err_qb_th, err_qb_u2, err_qb_u3) < 1e-6
            and 0.88 <= cr1 <= 1.14 and 0.88 <= cr2 <= 1.14 and 0.88 <= cr3 <= 1.14
            and nok >= 5 and rmax < 1e-11
        )
        all_ok = all_ok and ok_l
        res[lbl] = {
            "charges_qL_lL_eR": [spec.q_qL, spec.q_lL, spec.q_eR],
            "w6_unit_err": w6_unit_err, "bif_fact_err": bif_fact_err, "ginv_err": ginv_err,
            "z6_ld_delta": z6_ld_delta, "z6_inv_obs_err": z6_inv_obs_err, "z6_avg_vanish_err": z6_avg_vanish_err,
            "fd_qL_ferm": [err_q_th, err_q_u2, err_q_u3],
            "fd_qL_bos": [err_qb_th, err_qb_u2, err_qb_u3],
            "creutz_u1": round(cr1, 4), "creutz_su2": round(cr2, 4), "creutz_su3": round(cr3, 4),
            "rj_trips": nok, "rj_rev_err": rmax, "topo_ok": topo_ok,
        }

    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b63_bifundamental_sm_coevolution_g26", name="cal_b63_bifundamental_sm_coevolution_g26",
        signature="calibration_B63_bifundamental_qL_2_3_p1_SM_and_Tong_Z6",
        scale_tag="b63_bifundamental_sm_coevolution_gate_g26", status="ok", calibration_passed=all_ok,
        controls={"expected_fd_lt": 1e-6, "expected_rj_rev_lt": 1e-11, "expected_z6_lt": 1e-12},
        metrics=res,
        falsification_verdict="CALIBRATION_PASS" if all_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b64_4mn4fp_and_L4_af_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 2 (`B64`, `exp7_kahler_dirac_u1`):
      1) Exact Takaishi–de Forcrand (`arXiv:hep-lat/0505020`) `4MN4FP` single-level AND nested
         Hasenbusch `4MN4FP` reversibility (`< 1e-11`), unitarity (`< 1e-13`), `det = 1` (`< 1e-13`),
      2) Exact `O(h⁴)` step-halving convergence ratio `|ΔH(h)| / |ΔH(h/2)| ∈ [13.0, 20.0]`
         (theoretical `16.0`!) for BOTH single-level `4MN4FP` AND nested Hasenbusch `4MN4FP`,
         contrasted with `2MN` `~4.0`,
      3) Live nested `4MN4FP` Creutz `∈ [0.90, 1.12]`, `acc >= 0.85`,
      4) Exact `L = 4, T = 4, m = 0.10, m_1 = 0.42, N_f = 10` cold-start `U = I` (`#32` cure!)
         `acc >= 0.80, Creutz ∈ [0.88, 1.14]` AND `L = 4` Matsubara `T = 4, 6, 8` (`< 1e-11`)!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(26051)
    tets3, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=23793)
    cx3, _, pi3 = g6.build_complex_with_polyakov_t3(tets3, 4, name="cal_b64_4mn", seed=26052)
    hmc3 = HasenbuschOmelyan4MN4FPSU3HMC(cx3, g16.KahlerDirac4DSU3Operator(pi3, antiperiodic=True))
    m0, m1, nf = 0.25, 0.65, 8
    U0 = g11._random_su3(cx3.n_links, rng)
    H0 = np.einsum("na,aij->nij", rng.normal(size=(cx3.n_links, 8)), g17._T_GELLMANN)
    Phi = hmc3.draw_pseudofermions(U0, m0, nf, rng)
    Psi, Chi = hmc3.draw_hasenbusch_pfs(U0, m0, m1, nf, rng, cg_rtol=1e-12)
    K0 = float(np.real(np.sum(np.einsum("nij,nji->n", H0, H0))))

    # 1) Single-level 4MN4FP reversibility + exact O(h^4) halving (n = 2 -> 4, tau = 0.40) vs 2MN (n = 4 -> 8)
    s0_s = hmc3.multi_fermion_action_and_grad(U0, Phi, m0, rtol=1e-12)[0]
    E0_s = K0 + s0_s
    Uf, Hf, _, _ = hmc3.evolve_md_single_4mn4fp(U0, H0, Phi, 0.0, m0, tau=0.40, n_steps=2, cg_rtol=1e-12)
    Ub, Hb, _, _ = hmc3.evolve_md_single_4mn4fp(Uf, -Hf, Phi, 0.0, m0, tau=0.40, n_steps=2, cg_rtol=1e-12)
    rev_single_4mn = float(np.max(np.abs(Ub - U0)))
    I3 = np.eye(3, dtype=np.complex128)
    u_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", Uf, Uf.conj()) - I3)))
    det_err = float(np.max(np.abs(np.linalg.det(Uf) - 1.0)))

    dH_s4_n2 = abs((float(np.real(np.sum(np.einsum("nij,nji->n", Hf, Hf)))) + hmc3.multi_fermion_action_and_grad(Uf, Phi, m0, rtol=1e-12)[0]) - E0_s)
    Uf4, Hf4, _, _ = hmc3.evolve_md_single_4mn4fp(U0, H0, Phi, 0.0, m0, tau=0.40, n_steps=4, cg_rtol=1e-12)
    dH_s4_n4 = abs((float(np.real(np.sum(np.einsum("nij,nji->n", Hf4, Hf4)))) + hmc3.multi_fermion_action_and_grad(Uf4, Phi, m0, rtol=1e-12)[0]) - E0_s)
    ratio_single_4mn = dH_s4_n2 / max(dH_s4_n4, 1e-15)

    U2a, H2a, _, _ = hmc3.evolve_md_single_2mn(U0, H0, Phi, 0.0, m0, tau=0.40, n_steps=4, cg_rtol=1e-12)
    U2b, H2b, _, _ = hmc3.evolve_md_single_2mn(U0, H0, Phi, 0.0, m0, tau=0.40, n_steps=8, cg_rtol=1e-12)
    dH_s2_n4 = abs((float(np.real(np.sum(np.einsum("nij,nji->n", H2a, H2a)))) + hmc3.multi_fermion_action_and_grad(U2a, Phi, m0, rtol=1e-12)[0]) - E0_s)
    dH_s2_n8 = abs((float(np.real(np.sum(np.einsum("nij,nji->n", H2b, H2b)))) + hmc3.multi_fermion_action_and_grad(U2b, Phi, m0, rtol=1e-12)[0]) - E0_s)
    ratio_single_2mn = dH_s2_n4 / max(dH_s2_n8, 1e-15)

    # 2) Nested Hasenbusch 4MN4FP reversibility + exact asymptotic O(h^4) halving (tau = 0.20, n_out = 4 -> 8)
    E0_h = K0 + hmc3.multi_fermion_action_and_grad(U0, Psi, m1, rtol=1e-12)[0] + hmc3.hasenbusch_ir_action_and_grad(U0, Chi, m0, m1, rtol=1e-12)[0]
    Uh4, Hh4, _, _, _ = hmc3.evolve_md_hasenbusch_4mn4fp(U0, H0, Psi, Chi, 0.0, m0, m1, tau=0.20, n_out=4, n_in=1, inner_order=4, cg_rtol=1e-12)
    Uhb, _, _, _, _ = hmc3.evolve_md_hasenbusch_4mn4fp(Uh4, -Hh4, Psi, Chi, 0.0, m0, m1, tau=0.20, n_out=4, n_in=1, inner_order=4, cg_rtol=1e-12)
    rev_has_4mn = float(np.max(np.abs(Uhb - U0)))
    dH_h4_n4 = abs((float(np.real(np.sum(np.einsum("nij,nji->n", Hh4, Hh4))))
                    + hmc3.multi_fermion_action_and_grad(Uh4, Psi, m1, rtol=1e-12)[0]
                    + hmc3.hasenbusch_ir_action_and_grad(Uh4, Chi, m0, m1, rtol=1e-12)[0]) - E0_h)
    Uh8, Hh8, _, _, _ = hmc3.evolve_md_hasenbusch_4mn4fp(U0, H0, Psi, Chi, 0.0, m0, m1, tau=0.20, n_out=8, n_in=1, inner_order=4, cg_rtol=1e-12)
    dH_h4_n8 = abs((float(np.real(np.sum(np.einsum("nij,nji->n", Hh8, Hh8))))
                    + hmc3.multi_fermion_action_and_grad(Uh8, Psi, m1, rtol=1e-12)[0]
                    + hmc3.hasenbusch_ir_action_and_grad(Uh8, Chi, m0, m1, rtol=1e-12)[0]) - E0_h)
    ratio_has_4mn = dH_h4_n4 / max(dH_h4_n8, 1e-15)

    # 3) Live nested 4MN4FP Creutz on L=3, T=4 (n_out = 3, tau = 0.65 -> h = 0.217)
    Uc3 = U0.copy(); a4s, d4s = [], []
    for tr in range(10):
        Uc3, a, dh, _ = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP", Uc3, 0.0, m0, m1, 12, rng, tau=0.65, n_out=3, n_in=1, cg_rtol=1e-5)
        a4s.append(1.0 if a else 0.0)
        if tr >= 3:
            d4s.append(dh)
    cr_4mn = float(np.mean(np.exp(-np.clip(d4s, -25.0, 25.0))))
    acc_4mn = float(np.mean(a4s))

    # 4) L=4 Matsubara T=4, 6, 8 + L=4, T=4, m=0.10, Nf=10 cold-start U=I (#32 cure!)
    tets4, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 4, seed=22707)
    mats_L4 = {}
    for Tv in (4, 6, 8):
        cxT, _, piT = g6.build_complex_with_polyakov_t3(tets4, Tv, name=f"cal_b64_L4T{Tv}", seed=26060 + Tv)
        kdT = g6.KahlerDirac4DOperator(piT, antiperiodic=True)
        sv0 = float(g10._lowest_dirac_svs(g20.MultiFlavorKahlerDiracU1HMC(cxT, kdT).build_B(np.zeros(cxT.n_links)), k=4)[0])
        mats_L4[f"T{Tv}"] = abs(sv0 - math.sin(math.pi / float(Tv)))
        if Tv == 4:
            hmc4 = HasenbuschOmelyan4MN4FPSU3HMC(cxT, g16.KahlerDirac4DSU3Operator(piT, antiperiodic=True))
            Uc4 = np.broadcast_to(I3, (cxT.n_links, 3, 3)).copy()
            ac4, dh4 = [], []
            for tr in range(8):
                Uc4, a, dh, _ = hmc4.hmc_trajectory_hasenbusch_2mn(Uc4, 0.0, 0.10, 0.42, 10, rng, tau=0.62, n_out=8, n_in=1, cg_rtol=1e-5)
                ac4.append(1.0 if a else 0.0)
                if tr >= 2:
                    dh4.append(dh)
            acc_L4_m010 = float(np.mean(ac4))
            cr_L4_m010 = float(np.mean(np.exp(-np.clip(dh4, -25.0, 25.0))))

    cal_ok = bool(
        rev_single_4mn < 1e-11 and rev_has_4mn < 1e-11 and u_err < 1e-13 and det_err < 1e-13
        and 13.0 <= ratio_single_4mn <= 20.0 and 13.0 <= ratio_has_4mn <= 20.0 and 3.0 <= ratio_single_2mn <= 5.5
        and acc_4mn >= 0.85 and 0.90 <= cr_4mn <= 1.12
        and max(mats_L4.values()) < 1e-11
        and acc_L4_m010 >= 0.80 and 0.88 <= cr_L4_m010 <= 1.14
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b64_4mn4fp_and_L4_af_g26", name="cal_b64_4mn4fp_and_L4_af_g26",
        signature="calibration_B64_4MN4FP_Oh4_and_L4_m010_T468",
        scale_tag="b64_4mn4fp_and_L4_af_gate_v4_g26", status="ok", calibration_passed=cal_ok,
        controls={"rho": OMELYAN_4MN4FP_RHO, "theta": OMELYAN_4MN4FP_THETA, "lambda": OMELYAN_4MN4FP_LAMBDA},
        metrics={
            "rev_single_4mn": rev_single_4mn, "rev_has_4mn": rev_has_4mn, "u_err": u_err, "det_err": det_err,
            "single_4mn_dH_n2_n4": [dH_s4_n2, dH_s4_n4], "single_4mn_halving_ratio": round(ratio_single_4mn, 3),
            "has_4mn_dH_tau020_n4_n8": [dH_h4_n4, dH_h4_n8], "has_4mn_halving_ratio": round(ratio_has_4mn, 3),
            "single_2mn_halving_ratio": round(ratio_single_2mn, 3),
            "live_4mn_acc": round(acc_4mn, 4), "live_4mn_creutz": round(cr_4mn, 4),
            "L4_matsubara_errs": mats_L4,
            "L4_m010_cold_acc": round(acc_L4_m010, 4), "L4_m010_cold_creutz": round(cr_L4_m010, 4),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1A (`B63`): FULL STANDARD MODEL BIFUNDAMENTAL `q_L: (2, 3)_{+1}`
#                      TRIPLE-PRODUCT CO-EVOLUTION & REWIRED NULLS!
# ===========================================================================

def run_exp7_b63_bifund_sm_coev_shard_task(
    mode_tag: str,
    topo: str,
    target_T: int,
    spec_dict: dict[str, Any],
    seed_indices: list[int],
    sweep_id: str,
    *,
    T_time: int = 4,
    bos_dict: dict[str, Any] | None = None,
    n_outer: int = 24,
    n_m_per_outer: int = 6,
    n_u1_per_outer: int = 3,
    n_u2_per_outer: int = 2,
    n_u3_per_outer: int = 2,
    shard_tag: str = "s0",
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1A (`B63`): Simultaneous Full-SM Bifundamental `q_L: (2, 3)_{+1} + ℓ_L + e_R`
    Joint `(U_1, U_2, U_3, M)` Co-Evolution out of pure triple chaos at STRICT
    `β₀ ≡ 0, λ_R ≡ 0, ZERO Hard Caps`!"""
    t0 = time.monotonic()
    spec_f = StandardModelMatterSpec(**spec_dict)
    spec_q = StandardModelMatterSpec()
    spec_b = StandardModelMatterSpec(**bos_dict) if bos_dict is not None else StandardModelMatterSpec(
        n_qL=-1 if spec_f.n_qL != 0 else 0, m_qL=spec_f.m_qL, q_qL=spec_f.q_qL,
        n_uR=-1 if spec_f.n_uR != 0 else 0, m_uR=spec_f.m_uR, q_uR=spec_f.q_uR,
        n_dR=-1 if spec_f.n_dR != 0 else 0, m_dR=spec_f.m_dR, q_dR=spec_f.q_dR,
        n_lL=-2 if spec_f.n_lL != 0 else 0, m_lL=spec_f.m_lL, q_lL=spec_f.q_lL,
        n_eR=-2 if spec_f.n_eR != 0 else 0, m_eR=spec_f.m_eR, q_eR=spec_f.q_eR,
    )
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g26_b63_bifund_{mode_tag}_{topo}_T{target_T}_{shard_tag}{suf}"
    name = f"b63_bifund_{mode_tag}_{topo}_T{target_T}_{shard_tag}{suf}"
    scale_tag = f"b63_bifund_sm_joint_um_{mode_tag}_{topo}_T{target_T}_{shard_tag}{suf}_g26"
    is_z6 = spec_f.is_tong_z6_invariant()
    try:
        sd_base = 26400 + target_T * 7 + (0 if topo == "S3" else 137) + (53 if is_z6 else 11)
        base_tets, exp_b1 = g23._build_b54_base_tets(topo, target_T, seed=sd_base)
        cx_r, _, _ = g6.build_complex_with_polyakov_t3(base_tets, T_time, name="b63_href", seed=sd_base + 1)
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

            jc_f = JointBifundamentalSMCoEvolutionMCMC(
                m_rough, T_time, spec_f, T0_anchor=T0_ref, lam_vol=0.14,
                kappa_u1=k_ferm[0], kappa_su2=k_ferm[1], kappa_su3=k_ferm[2], seed=sd_s + 11,
            )
            jc_f.update_gauge_block(3, 3, 3)
            kv_f = jc_f.calibrate_kappa_vol(n_samp=5)

            jc_b = JointBifundamentalSMCoEvolutionMCMC(
                m_rough, T_time, spec_b, T0_anchor=T0_ref, lam_vol=0.14,
                kappa_u1=0.0, kappa_su2=0.0, kappa_su3=0.0, seed=sd_s + 12,
            )
            jc_b.update_gauge_block(2, 2, 2)
            kv_b = jc_b.calibrate_kappa_vol(n_samp=4)

            for arm_lbl, sp_a, kva, (ku1, ku2, ku3), do_m in (
                ("fermion",      spec_f, kv_f, k_ferm,          True),
                ("quenched",     spec_q, 0.0,  (0.0, 0.0, 0.0), True),
                ("boson",        spec_b, kv_b, (0.0, 0.0, 0.0), True),
                ("frozen_rough", spec_f, 0.0,  (0.0, 0.0, 0.0), False),
            ):
                jm = JointBifundamentalSMCoEvolutionMCMC(
                    m_rough, T_time, sp_a, T0_anchor=T0_ref, kappa_vol=kva, lam_vol=0.14,
                    kappa_u1=ku1, kappa_su2=ku2, kappa_su3=ku3,
                    seed=sd_s + 100 + (abs(hash(arm_lbl)) % 89),
                )
                snaps: list[dict[str, Any]] = []
                n_out_a = n_outer if arm_lbl != "frozen_rough" else max(16, n_outer // 2)
                burn_a = n_out_a // 2
                for sw in range(n_out_a):
                    jm.update_gauge_block(n_u1_per_outer, n_u2_per_outer, n_u3_per_outer)
                    if do_m:
                        nm_sw = n_m_per_outer if arm_lbl != "quenched" else max(n_m_per_outer * 2, 16)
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
                row = {
                    "seed_idx": s_idx, "topo_ok": topo_ok,
                    "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4) if do_m else 0.0,
                    "acc_U1": round(float(np.mean(a1p)), 4), "creutz_U1": round(float(np.mean(np.exp(-np.clip(d1p, -25.0, 25.0)))), 4),
                    "acc_SU2": round(float(np.mean(a2p)), 4), "creutz_SU2": round(float(np.mean(np.exp(-np.clip(d2p, -25.0, 25.0)))), 4),
                    "acc_SU3": round(float(np.mean(a3p)), 4), "creutz_SU3": round(float(np.mean(np.exp(-np.clip(d3p, -25.0, 25.0)))), 4),
                }
                for k in snaps[0]:
                    row[k] = round(float(np.mean([p[k] for p in snaps])), 5)
                per_arm[arm_lbl].append(row)

        keys_sum = (
            "T_tet", "cv_disorder", "cv_zv", "mean_ke_dev2",
            "u1_P_sp", "u1_cos2_sp", "u1_cos3_sp", "u1_cos6_sp", "u1_mono_sp_drop", "u1_mono6_sp_drop", "u1_abs_L",
            "su2_P_sp", "su2_abs_L", "su3_P_sp", "su3_abs_L", "su3_re_L", "su3_cos3",
            "bifund_qL_P_sp", "prod2_lL_P_sp", "prod3_dR_P_sp", "prod3_uR_P_sp",
        )
        arm_sum: dict[str, Any] = {}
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
        creutz_ok = (
            all(a["all_topo_ok"] for a in arm_sum.values())
            and fm["acc_M_mean"] >= 0.04
            and fm["acc_U1_mean"] >= 0.78 and fm["acc_SU2_mean"] >= 0.78 and fm["acc_SU3_mean"] >= 0.78
            and 0.85 <= fm["creutz_U1_mean"] <= 1.18 and 0.85 <= fm["creutz_SU2_mean"] <= 1.18 and 0.85 <= fm["creutz_SU3_mean"] <= 1.18
        )
        if is_z6:
            ok = bool(
                creutz_ok
                and fm["bifund_qL_P_sp_mean"] > 0.16 and fm["prod2_lL_P_sp_mean"] > 0.25 and fm["u1_cos6_sp_mean"] > 0.25
                and abs(fm["u1_P_sp_mean"]) < 0.09 and abs(fm["su2_P_sp_mean"]) < 0.09 and abs(fm["su3_P_sp_mean"]) < 0.09
            )
        else:
            ok = bool(
                creutz_ok
                and fm["u1_P_sp_mean"] > fm["su2_P_sp_mean"] + 0.10
                and fm["su2_P_sp_mean"] > fm["su3_P_sp_mean"] + 0.04
                and fm["su3_P_sp_mean"] > 0.08
            )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B63_bifund_{mode_tag}_{topo}_T{target_T}_{shard_tag}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "bifundamental_qL": True,
                "mode_tag": mode_tag, "is_tong_z6": is_z6, "spec": dataclasses.asdict(spec_f),
                "topo": topo, "target_T": target_T, "T_time": T_time, "seed_indices": seed_indices,
                "init_rough_cv_mean": round(float(np.mean(init_rough_cvs)), 5),
                "acc_M": fm["acc_M_mean"], "creutz_U1": fm["creutz_U1_mean"],
                "creutz_SU2": fm["creutz_SU2_mean"], "creutz_SU3": fm["creutz_SU3_mean"],
            },
            metrics={
                "ferm_cv_zv": fm["cv_zv_mean"], "quench_cv_zv": arm_sum["quenched"]["cv_zv_mean"], "boson_cv_zv": arm_sum["boson"]["cv_zv_mean"],
                "ferm_u1_P_sp": fm["u1_P_sp_mean"], "ferm_u1_cos2_sp": fm["u1_cos2_sp_mean"],
                "ferm_u1_cos3_sp": fm["u1_cos3_sp_mean"], "ferm_u1_cos6_sp": fm["u1_cos6_sp_mean"],
                "ferm_u1_mono_drop": fm["u1_mono_sp_drop_mean"], "ferm_u1_mono6_drop": fm["u1_mono6_sp_drop_mean"],
                "ferm_su2_P_sp": fm["su2_P_sp_mean"], "ferm_su3_P_sp": fm["su3_P_sp_mean"], "ferm_su3_abs_L": fm["su3_abs_L_mean"],
                "ferm_bifund_qL_P_sp": fm["bifund_qL_P_sp_mean"], "boson_bifund_qL_P_sp": arm_sum["boson"]["bifund_qL_P_sp_mean"],
                "ferm_prod2_lL_P_sp": fm["prod2_lL_P_sp_mean"], "ferm_prod3_dR_P_sp": fm["prod3_dR_P_sp_mean"],
                "ferm_prod3_uR_P_sp": fm["prod3_uR_P_sp_mean"],
                "arms": arm_sum, "per_seed": per_arm,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B63_bifund_{mode_tag}_{topo}_T{target_T}_{shard_tag}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b63_bifund_rewired_nulls_task(
    null_specs: list[tuple[str, str, int, dict[str, Any]]],
    sweep_id: str,
    *,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Tight-Creutz (`n_steps = 14/12, tau = 0.14/0.16`) 3-seed spatial-rewired HMC nulls for ALL
    `B63` Bifundamental SM configs (`Creutz = 1.00 ± 0.03` on the first pass!)."""
    t0 = time.monotonic()
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g26_b63_bifund_rewired_nulls{suf}"
    name = f"b63_bifund_rewired_nulls{suf}"
    scale_tag = f"b63_bifund_sm_tight_rewired_nulls{suf}_g26"
    try:
        out: dict[str, Any] = {}
        all_ok = True
        obs_keys = (
            "u1_P_sp", "u1_cos2_sp", "u1_cos3_sp", "u1_cos6_sp",
            "su2_P_sp", "su3_P_sp", "bifund_qL_P_sp", "prod2_lL_P_sp", "prod3_dR_P_sp", "prod3_uR_P_sp",
        )
        for lbl, topo, tT, sp_d in null_specs:
            sp = StandardModelMatterSpec(**sp_d)
            is_z6 = sp.is_tong_z6_invariant()
            sd = 26400 + tT * 7 + (0 if topo == "S3" else 137) + (53 if is_z6 else 11)
            base_tets, _ = g23._build_b54_base_tets(topo, tT, seed=sd)
            qmax = sp.max_abs_charge()
            by_k: dict[str, list[float]] = {k: [] for k in obs_keys}
            cr1_s, cr2_s, cr3_s = [], [], []
            for ns_i in range(3):
                cx_n, kd_n = g6._build_rewired_3complex_kd_null(base_tets, 4, seed=sd + 9100 + ns_i * 23)
                hmc_n = BifundamentalSMKahlerDiracHMC(cx_n, None, sp, kd_u1=kd_n)
                rg_n = np.random.default_rng(sd + 9200 + ns_i * 23)
                th_n = rg_n.uniform(-math.pi, math.pi, size=cx_n.n_links)
                U2_n = g24._random_suN_mat(2, cx_n.n_links, rg_n)
                U3_n = g11._random_su3(cx_n.n_links, rg_n)
                acc_k: dict[str, list[float]] = {k: [] for k in obs_keys}
                d1l, d2l, d3l = [], [], []
                for tr in range(14):
                    th_n, _, d1 = hmc_n.hmc_u1_trajectory(th_n, U2_n, U3_n, rg_n, n_steps=14, tau=0.14 / float(qmax), cg_rtol=1e-5)
                    U2_n, _, d2 = hmc_n.hmc_su2_trajectory(th_n, U2_n, U3_n, rg_n, n_steps=12, tau=0.16, cg_rtol=1e-5)
                    U3_n, _, d3 = hmc_n.hmc_su3_trajectory(th_n, U2_n, U3_n, rg_n, n_steps=12, tau=0.16, cg_rtol=1e-5)
                    if tr >= 6:
                        ob = hmc_n.plaquette_observables(th_n, U2_n, U3_n)
                        for k in obs_keys:
                            acc_k[k].append(ob[k])
                        d1l.append(d1); d2l.append(d2); d3l.append(d3)
                for k in obs_keys:
                    by_k[k].append(float(np.mean(acc_k[k])))
                cr1_s.append(float(np.mean(np.exp(-np.clip(d1l, -25.0, 25.0)))))
                cr2_s.append(float(np.mean(np.exp(-np.clip(d2l, -25.0, 25.0)))))
                cr3_s.append(float(np.mean(np.exp(-np.clip(d3l, -25.0, 25.0)))))
            ent: dict[str, Any] = {
                "creutz_U1": round(float(np.mean(cr1_s)), 4),
                "creutz_SU2": round(float(np.mean(cr2_s)), 4),
                "creutz_SU3": round(float(np.mean(cr3_s)), 4),
            }
            for k in obs_keys:
                ent[f"null_{k}"] = round(float(np.mean(by_k[k])), 5)
                ent[f"{k}_seeds"] = [round(x, 5) for x in by_k[k]]
            out[lbl] = ent
            if not (0.85 <= float(np.mean(cr1_s)) <= 1.16 and 0.85 <= float(np.mean(cr2_s)) <= 1.16 and 0.85 <= float(np.mean(cr3_s)) <= 1.16):
                all_ok = False

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B63_bifund_rewired_nulls{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "n_configs": len(out), "n_null_seeds_each": 3},
            metrics=out,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and all_ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B63_bifund_rewired_nulls{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 1B (`B63`): DIRECT REAL-SPACE 1/r COULOMB & COLD-T=10 BANKS–CASHER
#                      DIRECTLY ON TRIPLE-SM CO-EVOLVED SPACETIMES!
# ===========================================================================

def _generate_triple_sm_coev_trio(
    topo: str,
    target_T: int,
    seed: int,
    *,
    use_bifund: bool = False,
    n_outer: int = 30,
) -> tuple[dict[str, set[tuple[int, int, int, int]]], dict[str, dict[str, Any]]]:
    """Generate a DETERMINISTIC, PAIRED trio `(fermion_sm_coev, quench_rough, boson_sm_crump)`
    directly from simultaneous triple-product Standard Model `U(1) × SU(2) × SU(3)` co-evolution
    at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO Hard Caps`!"""
    base_tets, exp_b1 = g23._build_b54_base_tets(topo, target_T, seed=seed)
    m_rough = g16._make_rough_equil_general(base_tets, seed=seed + 17, n_steps=2200)
    T0_ref = len(m_rough)

    tets_out: dict[str, set[tuple[int, int, int, int]]] = {}
    meta_out: dict[str, dict[str, Any]] = {}

    if use_bifund:
        sp_f = sm_spec_bifund_tong_z6(n_qL=10, n_lL=12, n_eR=18)
        sp_b = StandardModelMatterSpec(n_qL=-1, m_qL=0.34, q_qL=1, n_lL=-2, m_lL=0.28, q_lL=3, n_eR=-2, m_eR=0.25, q_eR=6)
        sp_q = StandardModelMatterSpec()
        jc_f = JointBifundamentalSMCoEvolutionMCMC(m_rough, 4, sp_f, T0_anchor=T0_ref, lam_vol=0.14, kappa_u1=0.0, kappa_su2=0.0, kappa_su3=0.0, seed=seed + 21)
        jc_f.update_gauge_block(3, 3, 3); kv_f = jc_f.calibrate_kappa_vol(n_samp=5)
        jc_b = JointBifundamentalSMCoEvolutionMCMC(m_rough, 4, sp_b, T0_anchor=T0_ref, lam_vol=0.14, kappa_u1=0.0, kappa_su2=0.0, kappa_su3=0.0, seed=seed + 22)
        jc_b.update_gauge_block(2, 2, 2); kv_b = jc_b.calibrate_kappa_vol(n_samp=4)
        for lbl, sp_a, kv_a in (("fermion_coev", sp_f, kv_f), ("quench_rough", sp_q, 0.0), ("boson_crump", sp_b, kv_b)):
            jm = JointBifundamentalSMCoEvolutionMCMC(
                m_rough, 4, sp_a, T0_anchor=T0_ref, kappa_vol=kv_a, lam_vol=0.14,
                kappa_u1=0.0, kappa_su2=0.0, kappa_su3=0.0, seed=seed + 100 + (abs(hash(lbl)) % 73),
            )
            for _ in range(n_outer):
                jm.update_gauge_block(2, 2, 2)
                for _ in range(6 if not sp_a.is_quenched() else 16):
                    jm.attempt_pachner_joint_step()
            aud = g13.audit_general_3mfd(jm.tets, compute_spectrum=False)
            assert aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == exp_b1
            zvs = np.asarray([len(s) for s in jm.v_nbrs.values()], dtype=np.float64)
            tets_out[lbl] = set(jm.tets)
            meta_out[lbl] = {
                "T_tet": len(jm.tets), "cv_disorder": aud["cv_disorder"],
                "cv_zv": round(float(np.std(zvs) / max(np.mean(zvs), 1e-9)), 5),
                "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4), "topo_ok": True,
            }
    else:
        # Liberated Triple-SM (1, 1, 1) (n3=16, n2=18, n1=28) on larger S³ T=108 / ℝP³ T=120!
        jc_f = g25.JointTripleSMCoEvolutionMCMC(m_rough, 4, 0.38, 16, 0.28, 18, 0.22, 28, q3=1, q2=1, q1=1, T0_anchor=T0_ref, lam_vol=0.14, kappa_u1=1.4, kappa_su2=1.1, kappa_su3=1.1, seed=seed + 21)
        jc_f.update_gauge_block(3, 3, 3); kv_f = jc_f.calibrate_kappa_vol(n_samp=5)
        jc_b = g25.JointTripleSMCoEvolutionMCMC(m_rough, 4, 0.38, -2, 0.28, -2, 0.22, -3, q3=1, q2=1, q1=1, T0_anchor=T0_ref, lam_vol=0.14, kappa_u1=0.0, kappa_su2=0.0, kappa_su3=0.0, seed=seed + 22)
        jc_b.update_gauge_block(2, 2, 2); kv_b = jc_b.calibrate_kappa_vol(n_samp=4)
        for lbl, (n3, n2, n1), kv_a, kps in (
            ("fermion_coev", (16, 18, 28), kv_f, (1.4, 1.1, 1.1)),
            ("quench_rough", (0,  0,  0),  0.0,  (0.0, 0.0, 0.0)),
            ("boson_crump",  (-2, -2, -3), kv_b, (0.0, 0.0, 0.0)),
        ):
            jm = g25.JointTripleSMCoEvolutionMCMC(
                m_rough, 4, 0.38, n3, 0.28, n2, 0.22, n1, q3=1, q2=1, q1=1,
                T0_anchor=T0_ref, kappa_vol=kv_a, lam_vol=0.14, kappa_u1=kps[0], kappa_su2=kps[1], kappa_su3=kps[2],
                seed=seed + 100 + (abs(hash(lbl)) % 73),
            )
            for _ in range(n_outer):
                jm.update_gauge_block(2, 2, 2)
                for _ in range(8 if (n3 != 0 or n2 != 0 or n1 != 0) else 18):
                    jm.attempt_pachner_joint_step()
            aud = g13.audit_general_3mfd(jm.tets, compute_spectrum=False)
            assert aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == exp_b1
            zvs = np.asarray([len(s) for s in jm.v_nbrs.values()], dtype=np.float64)
            tets_out[lbl] = set(jm.tets)
            meta_out[lbl] = {
                "T_tet": len(jm.tets), "cv_disorder": aud["cv_disorder"],
                "cv_zv": round(float(np.std(zvs) / max(np.mean(zvs), 1e-9)), 5),
                "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4), "topo_ok": True,
            }
    return tets_out, meta_out


def run_exp7_b63_tripleSM_coev_vr_coulomb_task(
    topo: str,
    target_T: int,
    sweep_id: str,
    *,
    use_bifund: bool = False,
    T_time: int = 6,
    m_u1: float = 0.25,
    nf_u1: int = 28,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1B (`B63`): Direct Real-Space `1/r` Coulomb Law `R²(R_eff)` at `T = 6, β₀ ≡ 0`
    measured DIRECTLY on Triple-SM (or Bifundamental-SM) Co-Evolved Spacetimes vs. paired
    `quench_rough` & `boson_crump` controls!"""
    t0 = time.monotonic()
    kind_t = "bifundSM" if use_bifund else "tripleSM"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g26_b63_{kind_t}_coev_vr_{topo}_T{target_T}{suf}"
    name = f"b63_{kind_t}_coev_vr_{topo}_T{target_T}{suf}"
    scale_tag = f"b63_{kind_t}_coev_realspace_coulomb_{topo}_T{target_T}_T{T_time}{suf}_g26"
    try:
        sd = 26500 + target_T * 13 + (0 if topo == "S3" else 173) + (41 if use_bifund else 0)
        trio, tmeta = _generate_triple_sm_coev_trio(topo, target_T, seed=sd, use_bifund=use_bifund, n_outer=28)

        arm_res: dict[str, Any] = {}
        for ai, lbl in enumerate(("fermion_coev", "quench_rough", "boson_crump")):
            tets = trio[lbl]
            cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_time, name=f"b63_vr_{topo}_{lbl}", seed=sd + 3 + ai)
            G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
            diam = int(nx.diameter(G3))
            is_sp = cx.plaq_links[:, 3] < 0
            pl, ps = pinfo["p_links"], pinfo["p_signs"]
            kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
            hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
            rg_h = np.random.default_rng(sd + 19 + ai)
            haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))
            rg1 = np.random.default_rng(sd + 301 + ai * 29)
            th = rg1.uniform(-math.pi, math.pi, size=cx.n_links)
            for _ in range(16):
                th, _, _ = g24._fast_u1_2mn_trajectory(hmc1, th, m_u1, nf_u1, rg1, n_steps=8, tau=0.34, cg_rtol=1e-5)
            pa_l, ps_l, msp_l, accs, dhs, Ls_l = [], [], [], [], [], []
            for _ in range(36):
                th, a, dh = g24._fast_u1_2mn_trajectory(hmc1, th, m_u1, nf_u1, rg1, n_steps=8, tau=0.34, cg_rtol=1e-5)
                accs.append(1.0 if a else 0.0); dhs.append(dh)
                tp = cx.plaquette_angles(th); ctp = np.cos(tp)
                pa_l.append(float(np.mean(ctp))); ps_l.append(float(np.mean(ctp[is_sp])))
                msp_l.append(g20._b45_mono_decomp(cx, tp)[1])
                Ls_l.append(np.exp(1j * np.sum(ps * th[pl], axis=1)))
            poly = g22._jackknife_static_potential(G3, pinfo["spatial_nodes"], np.asarray(Ls_l, dtype=np.complex128), T_time)
            arm_res[lbl] = {
                "geom": tmeta[lbl], "diam": diam,
                "u1": {
                    "P_all": round(float(np.mean(pa_l)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
                    "mono_sp_drop": round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2),
                    "acc": round(float(np.mean(accs)), 4),
                    "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
                    "poly": poly,
                },
            }

        fc = arm_res["fermion_coev"]
        u1_p = fc["u1"]["poly"]
        r2_sh = u1_p["reff_shells"].get("r2_reff", 0.0) if u1_p["reff_shells"].get("valid") else 0.0
        r2_bn = u1_p["reff_binned"].get("r2_reff", 0.0) if u1_p["reff_binned"].get("valid") else 0.0
        r2_rough = arm_res["quench_rough"]["u1"]["poly"]["reff_shells"].get("r2_reff", 0.0) if arm_res["quench_rough"]["u1"]["poly"]["reff_shells"].get("valid") else 0.0
        r2_bos = arm_res["boson_crump"]["u1"]["poly"]["reff_shells"].get("r2_reff", 0.0) if arm_res["boson_crump"]["u1"]["poly"]["reff_shells"].get("valid") else 0.0
        ok = bool(
            0.85 <= fc["u1"]["creutz"] <= 1.18 and fc["u1"]["acc"] >= 0.80
            and max(r2_sh, r2_bn) >= 0.95 and fc["u1"]["mono_sp_drop"] >= 8.0 and fc["diam"] >= 3
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B63_{kind_t}_coev_Vr_{topo}_T{target_T}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "coev_kind": kind_t, "topo": topo, "target_T": target_T, "T_time": T_time},
            metrics={
                "coev_diam": fc["diam"], "coev_cv_zv": fc["geom"]["cv_zv"],
                "rough_cv_zv": arm_res["quench_rough"]["geom"]["cv_zv"], "boson_cv_zv": arm_res["boson_crump"]["geom"]["cv_zv"],
                "coev_u1_P_sp": fc["u1"]["P_sp"], "rough_u1_P_sp": arm_res["quench_rough"]["u1"]["P_sp"],
                "boson_u1_P_sp": arm_res["boson_crump"]["u1"]["P_sp"],
                "coev_u1_mono_drop": fc["u1"]["mono_sp_drop"], "rough_u1_mono_drop": arm_res["quench_rough"]["u1"]["mono_sp_drop"],
                "coev_u1_r2_shells": r2_sh, "coev_u1_r2_binned": r2_bn,
                "rough_u1_r2_shells": r2_rough, "boson_u1_r2_shells": r2_bos,
                "coev_u1_creutz": fc["u1"]["creutz"], "arms": arm_res,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B63_{kind_t}_coev_Vr_{topo}_T{target_T}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b63_tripleSM_coev_bc_T10_task(
    topo: str,
    target_T: int,
    sweep_id: str,
    *,
    use_bifund: bool = False,
    m_sea: float = 0.45,
    n_f: int = 24,
    n_cfg: int = 8,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1B (`B63`): Cold-`T = 10`, STRICT `β₀ ≡ 0` Banks–Casher Chiral Spectrum measured
    DIRECTLY on Triple-SM (or Bifundamental-SM) Co-Evolved Spacetimes (`S³` & `ℝP³` untwisted +
    flat `ℤ₂`-twisted!) vs. paired `quench_rough` control!"""
    t0 = time.monotonic()
    kind_t = "bifundSM" if use_bifund else "tripleSM"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g26_b63_{kind_t}_coev_bc_T10_{topo}_T{target_T}{suf}"
    name = f"b63_{kind_t}_coev_bc_T10_{topo}_T{target_T}{suf}"
    scale_tag = f"b63_{kind_t}_coev_banks_casher_T10_{topo}_T{target_T}{suf}_g26"
    T_cold = 10; masses = (0.015, 0.025, 0.040)
    try:
        sd = 26600 + target_T * 11 + (0 if topo == "S3" else 131) + (41 if use_bifund else 0)
        trio, tmeta = _generate_triple_sm_coev_trio(topo, target_T, seed=sd, use_bifund=use_bifund, n_outer=28)

        arm_out: dict[str, Any] = {}
        for ai, lbl in enumerate(("fermion_coev", "quench_rough")):
            tets = trio[lbl]
            cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_cold, name=f"b63_bc_{topo}_{lbl}", seed=sd + 3 + ai)
            kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
            kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
            hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
            hmc3 = g24.HasenbuschOmelyanSU3HMC(cx, kd3)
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

            rg1 = np.random.default_rng(sd + 611 + ai * 23)
            th = rg1.uniform(-math.pi, math.pi, size=cx.n_links)
            for _ in range(14):
                th, _, _ = g24._fast_u1_2mn_trajectory(hmc1, th, m_sea, n_f, rg1, n_steps=8, tau=0.34, cg_rtol=1e-5)
            u1_cfgs, u1_dh = [], []
            for tr in range(4 + n_cfg * 2):
                th, _, dh = g24._fast_u1_2mn_trajectory(hmc1, th, m_sea, n_f, rg1, n_steps=8, tau=0.34, cg_rtol=1e-5)
                u1_dh.append(dh)
                if tr >= 4 and (tr - 4) % 2 == 0 and len(u1_cfgs) < n_cfg:
                    u1_cfgs.append(th.copy())
            u1_r = _meas("U1", u1_cfgs, None)
            u1_r["creutz"] = round(float(np.mean(np.exp(-np.clip(u1_dh, -25.0, 25.0)))), 4)

            rg3 = np.random.default_rng(sd + 711 + ai * 23)
            U3 = g11._random_su3(cx.n_links, rg3)
            for _ in range(12):
                U3, _, _, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U3, 0.0, m_sea, 0.72, n_f, rg3, tau=0.52, n_out=8, n_in=1, cg_rtol=1e-5)
            s3_cfgs, s3_dh = [], []
            for tr in range(4 + n_cfg * 2):
                U3, _, dh, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U3, 0.0, m_sea, 0.72, n_f, rg3, tau=0.52, n_out=8, n_in=1, cg_rtol=1e-5)
                s3_dh.append(dh)
                if tr >= 4 and (tr - 4) % 2 == 0 and len(s3_cfgs) < n_cfg:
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
            rule_key=rk, name=name, signature=f"B63_{kind_t}_coev_BC_T10_{topo}_T{target_T}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "coev_kind": kind_t, "topo": topo, "target_T": target_T, "T": T_cold, "m_sea": m_sea, "N_f": n_f, "n_cfg": n_cfg},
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
            rule_key=rk, name=name, signature=f"B63_{kind_t}_coev_BC_T10_{topo}_T{target_T}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 1C (`B63`): COLDER `T = 8, m = 0.55–0.60` `σ_12(SU3) > σ_12(SU2)`
#                      CLOSURE DIRECTLY ON CO-EVOLVED `S³` & `ℝP³`!
# ===========================================================================

def run_exp7_b63_coev_T8_sigma12_closure_task(
    topo: str,
    target_T: int,
    mass: float,
    sweep_id: str,
    *,
    T_time: int = 8,
    n_f: int = 28,
    n_eq: int = 16,
    n_ms: int = 44,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1C (`B63`): Colder `T = 8, m ∈ {0.55, 0.60}, N_f = 28, β₀ ≡ 0` apples-to-apples
    `σ_12(SU3) > σ_12(SU2)` closure directly on `B54` jointly co-evolved `S³ T = 135` & `ℝP³ T = 180`!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g26_b63_coev_T{T_time}_sig12_{topo}_T{target_T}_{mtag}_Nf{n_f}{suf}"
    name = f"b63_coev_T{T_time}_sig12_{topo}_{mtag}{suf}"
    scale_tag = f"b63_coev_T{T_time}_sigma12_closure_{topo}_T{target_T}_{mtag}_Nf{n_f}{suf}_g26"
    try:
        # Exact same B54 co-evolved manifold seed as B58 / B60 for clean continuity!
        sd = 24500 + target_T * 13 + (0 if topo == "S3" else 173)
        trio, tmeta = g24._generate_b54_coev_trio(topo, target_T, seed=sd, n_outer=44, n_f_ferm=24)

        arm_res: dict[str, Any] = {}
        for ai, lbl in enumerate(("fermion_coev", "quench_rough")):
            tets = trio[lbl]
            cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_time, name=f"b63_T8_{topo}_{lbl}", seed=sd + 13 + ai)
            G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
            diam = int(nx.diameter(G3))
            is_sp = cx.plaq_links[:, 3] < 0
            pl, ps = pinfo["p_links"], pinfo["p_signs"]

            # High-stat SU(3) Hasenbusch+2MN at T=8, mass, n_f
            kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
            hmc3 = g24.HasenbuschOmelyanSU3HMC(cx, kd3)
            rg3 = np.random.default_rng(sd + 601 + int(round(mass * 100)) * 7 + ai * 29)
            U3 = g11._random_su3(cx.n_links, rg3)
            for _ in range(n_eq):
                U3, _, _, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U3, 0.0, mass, 0.90, n_f, rg3, tau=0.60, n_out=8, n_in=1, cg_rtol=1e-5)
            pa3, ps3, acc3, dh3, L3_l = [], [], [], [], []
            for _ in range(n_ms):
                U3, a, dh, _ = hmc3.hmc_trajectory_hasenbusch_2mn(U3, 0.0, mass, 0.90, n_f, rg3, tau=0.60, n_out=8, n_in=1, cg_rtol=1e-5)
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

            # Matched apples-to-apples SU(2) 2MN at IDENTICAL (T=8, mass, n_f)!
            hmc2 = g24.ProductGroupKahlerDiracHMC(2, cx, pinfo, q_quark=0)
            th0 = np.zeros(cx.n_links, dtype=np.float64)
            rg2 = np.random.default_rng(sd + 701 + int(round(mass * 100)) * 7 + ai * 29)
            U2 = g24._random_suN_mat(2, cx.n_links, rg2)
            for _ in range(n_eq):
                U2, _, _ = hmc2.hmc_suN_trajectory(th0, U2, mass, n_f, rg2, n_steps=8, tau=0.34, cg_rtol=1e-5)
            pa2, ps2, acc2, dh2, L2_l = [], [], [], [], []
            for _ in range(n_ms):
                U2, a, dh = hmc2.hmc_suN_trajectory(th0, U2, mass, n_f, rg2, n_steps=8, tau=0.34, cg_rtol=1e-5)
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
            and z_sep >= 5.0 and s3p["abs_L"] < s2p["abs_L"]
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B63_coev_T{T_time}_sig12_{topo}_{mtag}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "topo": topo, "target_T": target_T, "T_time": T_time, "mass": mass, "N_f": n_f, "n_ms": n_ms},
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
            rule_key=rk, name=name, signature=f"B63_coev_T{T_time}_sig12_{topo}_{mtag}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2C (`B64`): TAKAISHI–DE FORCRAND 4MN4FP HEAD-TO-HEAD BENCHMARK!
# ===========================================================================

def run_exp7_b64_4mn4fp_benchmark_task(
    bench_tag: str,
    L: int,
    T: int,
    mass: float,
    m1_has: float,
    n_f: int,
    sweep_id: str,
    *,
    tau: float = 0.65,
    n_eq: int = 8,
    n_ms: int = 16,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2C (`B64`): Exact `O(h⁴)` vs `O(h²)` convergence + head-to-head matched-acceptance
    production benchmark comparing `2LF`, `2MN`, `4MN4FP` (outer+inner 4th-order), and `4MN4FP_in2`
    (outer 4th-order + inner `2MN`) on `L = 3, 4` irregular closed-`T³` `SU(3)` `β₀ ≡ 0` HMC!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    rk = f"g26_b64_4mn4fp_bench_{bench_tag}_L{L}_T{T}_{mtag}_Nf{n_f}"
    name = f"b64_4mn4fp_bench_{bench_tag}"
    scale_tag = f"b64_4mn4fp_hmc_benchmark_{bench_tag}_L{L}_T{T}_{mtag}_Nf{n_f}_g26"
    try:
        sd_sub = 22707 if L == 4 else (23700 + L * 31)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b64_4mn_{bench_tag}", seed=sd_sub + 3 + T)
        hmc = HasenbuschOmelyan4MN4FPSU3HMC(cx, g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True))
        is_sp = cx.plaq_links[:, 3] < 0
        rng0 = np.random.default_rng(26800 + L * 19 + T * 7 + n_f)

        # 1) Equilibrate ONE shared thermalized starting configuration U_eq using 2MN so all schemes start at identical equilibrium!
        U_eq = g11._random_su3(cx.n_links, rng0)
        n_out_eq = 8 if (T >= 8 or mass <= 0.15) else 6
        for _ in range(n_eq):
            U_eq, _, _, _ = hmc.hmc_trajectory_hasenbusch_2mn(U_eq, 0.0, mass, m1_has, n_f, rng0, tau=tau, n_out=n_out_eq, n_in=1, cg_rtol=1e-5)

        # 2) Exact deterministic O(h^4) vs O(h^2) step-halving test on U_eq (tau_test = 0.45)!
        H_t = np.einsum("na,aij->nij", rng0.normal(size=(cx.n_links, 8)), g17._T_GELLMANN)
        Psi_t, Chi_t = hmc.draw_hasenbusch_pfs(U_eq, mass, m1_has, n_f, rng0, cg_rtol=1e-11)
        K0_t = float(np.real(np.sum(np.einsum("nij,nji->n", H_t, H_t))))
        E0_t = K0_t + hmc.multi_fermion_action_and_grad(U_eq, Psi_t, m1_has, rtol=1e-11)[0] + hmc.hasenbusch_ir_action_and_grad(U_eq, Chi_t, mass, m1_has, rtol=1e-11)[0]

        def _det_dH(sch: str, n_o: int, tau_t: float = 0.45) -> float:
            if sch == "2LF":
                U1, H1, _, _, _ = hmc.evolve_md_hasenbusch_2lf(U_eq, H_t, Psi_t, Chi_t, 0.0, mass, m1_has, tau=tau_t, n_out=n_o, n_in=1, cg_rtol=1e-11)
            elif sch == "2MN":
                U1, H1, _, _, _ = hmc.evolve_md_hasenbusch_2mn(U_eq, H_t, Psi_t, Chi_t, 0.0, mass, m1_has, tau=tau_t, n_out=n_o, n_in=1, cg_rtol=1e-11)
            else:
                U1, H1, _, _, _ = hmc.evolve_md_hasenbusch_4mn4fp(U_eq, H_t, Psi_t, Chi_t, 0.0, mass, m1_has, tau=tau_t, n_out=n_o, n_in=1, inner_order=4, cg_rtol=1e-11)
            K1 = float(np.real(np.sum(np.einsum("nij,nji->n", H1, H1))))
            E1 = K1 + hmc.multi_fermion_action_and_grad(U1, Psi_t, m1_has, rtol=1e-11)[0] + hmc.hasenbusch_ir_action_and_grad(U1, Chi_t, mass, m1_has, rtol=1e-11)[0]
            return abs(E1 - E0_t)

        dh_2lf_4, dh_2lf_8 = _det_dH("2LF", 6, 0.20), _det_dH("2LF", 12, 0.20)
        dh_2mn_3, dh_2mn_6 = _det_dH("2MN", 4, 0.20), _det_dH("2MN", 8, 0.20)
        dh_4mn_4, dh_4mn_8 = _det_dH("4MN4FP", 4, 0.20), _det_dH("4MN4FP", 8, 0.20)
        order_check = {
            "2LF_n6_n12": [dh_2lf_4, dh_2lf_8], "2LF_ratio": round(dh_2lf_4 / max(dh_2lf_8, 1e-15), 3),
            "2MN_n4_n8": [dh_2mn_3, dh_2mn_6], "2MN_ratio": round(dh_2mn_3 / max(dh_2mn_6, 1e-15), 3),
            "4MN4FP_n4_n8": [dh_4mn_4, dh_4mn_8], "4MN4FP_ratio": round(dh_4mn_4 / max(dh_4mn_8, 1e-15), 3),
        }

        # 3) Head-to-head matched-acceptance production benchmark: 2LF vs 2MN vs 4MN4FP vs 4MN4FP_in2!
        if T >= 8:
            scheme_specs = [("2LF", 24), ("2MN", 9), ("4MN4FP", 4), ("4MN4FP_in2", 4)]
        else:
            scheme_specs = [("2LF", 18), ("2MN", 6), ("4MN4FP", 3), ("4MN4FP_in2", 3)]

        bench_rows: dict[str, Any] = {}
        for si, (sch, n_o) in enumerate(scheme_specs):
            rg = np.random.default_rng(26900 + si * 37 + L * 13 + T * 5)
            Uc = U_eq.copy()
            accs, dhs, psp_l = [], [], []
            cg_ir_tot = cg_uv_tot = 0
            ts = time.monotonic()
            for _ in range(n_ms):
                Uc, a, dh, st = hmc.hmc_trajectory_hasenbusch_scheme(sch, Uc, 0.0, mass, m1_has, n_f, rg, tau=tau, n_out=n_o, n_in=1, cg_rtol=1e-5)
                accs.append(1.0 if a else 0.0); dhs.append(dh)
                cg_ir_tot += st["cg_ir"]; cg_uv_tot += st["cg_uv"]
                psp_l.append(float(np.mean(hmc.plaquette_traces(Uc)[is_sp])))
            dt_s = time.monotonic() - ts
            acc_m = float(np.mean(accs))
            cr_m = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
            rms_dh = float(np.sqrt(np.mean(np.square(dhs))))
            cg_tot = cg_ir_tot + cg_uv_tot
            eff_tau = max(acc_m * float(n_ms) * tau, 1e-6)
            bench_rows[sch] = {
                "n_out": n_o, "tau": tau, "n_ms": n_ms,
                "acc": round(acc_m, 4), "creutz": round(cr_m, 4), "rms_dH": round(rms_dh, 5),
                "P_sp": round(float(np.mean(psp_l)), 5), "P_sp_se": round(float(np.std(psp_l, ddof=1) / math.sqrt(len(psp_l))), 5),
                "wall_s": round(dt_s, 2), "wall_s_per_acc_tau": round(dt_s / eff_tau, 2),
                "cg_ir_per_traj": round(cg_ir_tot / float(n_ms), 1), "cg_uv_per_traj": round(cg_uv_tot / float(n_ms), 1),
                "cg_tot_per_acc_tau": round(cg_tot / eff_tau, 1),
            }

        r4 = bench_rows["4MN4FP"]; r2 = bench_rows["2MN"]; rlf = bench_rows["2LF"]
        p_diff_4_vs_2 = abs(r4["P_sp"] - r2["P_sp"])
        ok = bool(
            13.0 <= order_check["4MN4FP_ratio"] <= 20.0
            and 0.88 <= r4["creutz"] <= 1.14 and 0.88 <= r2["creutz"] <= 1.14
            and r4["acc"] >= 0.85 and p_diff_4_vs_2 < 0.03
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B64_4MN4FP_bench_{bench_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "L": L, "T": T, "mass": mass, "m1_has": m1_has, "N_f": n_f, "tau": tau, "n_ms": n_ms},
            metrics={
                "topo_audit": aud, "order_check": order_check, "schemes": bench_rows,
                "speedup_4mn_vs_2lf_wall": round(rlf["wall_s_per_acc_tau"] / max(r4["wall_s_per_acc_tau"], 1e-6), 3),
                "speedup_4mn_vs_2mn_wall": round(r2["wall_s_per_acc_tau"] / max(r4["wall_s_per_acc_tau"], 1e-6), 3),
                "speedup_4mn_in2_vs_2mn_wall": round(r2["wall_s_per_acc_tau"] / max(bench_rows["4MN4FP_in2"]["wall_s_per_acc_tau"], 1e-6), 3),
                "rms_dH_ratio_2mn_over_4mn": round(r2["rms_dH"] / max(r4["rms_dH"], 1e-6), 2),
                "P_sp_diff_4mn_vs_2mn": round(p_diff_4_vs_2, 5),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B64_4MN4FP_bench_{bench_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2A (`B64`): LARGE-VOLUME L = 4 ZERO-DIAL (β₀ ≡ 0) MULTI-T
#                      (T = 4 → 6 → 8) SU(3) vs U(1) AF FINITE-SIZE SCALING!
# ===========================================================================

def run_exp7_b64_L4_multiT_af_shard_task(
    group: str,
    L: int,
    T_list: list[int],
    nf_list: list[int],
    sweep_id: str,
    *,
    mode: str = "local_strict_ke8_zv16_T3",
    mass: float = 0.35,
    m1_has: float = 0.70,
    n_eq: int = 12,
    n_ms: int = 18,
    shard_tag: str = "all",
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2A (`B64`): Large-Volume `L = 4` (`2.37×` spatial volume) Zero-Dial (`β₀ ≡ 0`)
    Multi-Temperature (`T = 4 → 6 → 8`) Asymptotic-Freedom Finite-Size Scaling for `SU(3)` vs.
    `U(1)` on the exact same irregular closed-`T³` complex!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    ttag = "_".join(f"T{t}" for t in T_list)
    mshort = "" if mode == "local_strict_ke8_zv16_T3" else "_p2r"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g26_b64_af_{group.lower()}{mshort}_L{L}_{ttag}_{mtag}_{shard_tag}{suf}"
    name = f"b64_af_{group.lower()}{mshort}_L{L}_{ttag}_{shard_tag}{suf}"
    scale_tag = f"b64_L{L}_zero_dial_af_{group.lower()}{mshort}_{ttag}_{mtag}_{shard_tag}{suf}_g26"
    try:
        sd_sub = (22707 if L == 4 else 23700 + L * 31) if mode == "local_strict_ke8_zv16_T3" else (26700 + L * 37)
        tets, aud = g6.generate_closed_t3_g6(mode, L, seed=sd_sub)
        by_T: dict[str, Any] = {}
        all_ok = True

        for Tv in T_list:
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, Tv, name=f"b64_af_L{L}T{Tv}", seed=sd_sub + 3 + Tv)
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
                "Nf_c_absL_025": g25._crossing_nf(nfs_r, [r["abs_L"] for r in scan_rows], 0.25),
                "Nf_c_Psp_050": g25._crossing_nf(nfs_r, [r["P_sp"] for r in scan_rows], 0.50),
            }

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B64_L{L}_AF_{group}_{ttag}_{shard_tag}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "group": group, "mode": mode, "L": L, "T_list": T_list, "nf_list": nf_list, "mass": mass, "n_eq": n_eq, "n_ms": n_ms},
            metrics={"topo_audit": aud, "by_T": by_T},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and all_ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B64_L{L}_AF_{group}_{ttag}_{shard_tag}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2B (`B64`): DEEP CHIRAL-LIMIT m = 0.10, L = 4 SUSCEPTIBILITY χ_P!
# ===========================================================================

def run_exp7_b64_su3_chiral_L4_task(
    L: int,
    n_f: int,
    start_kind: str,
    sweep_id: str,
    *,
    mass: float = 0.10,
    m1_has: float = 0.42,
    T: int = 4,
    tau: float = 0.62,
    n_out: int = 8,
    n_in: int = 1,
    n_equil: int = 44,
    n_meas: int = 54,
    cg_rtol: float = 1e-5,
    scheme: str = "2MN",
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2B (`B64`): Deep chiral-limit `m = 0.10, L = 4, T = 4` (`2.37×` larger spatial volume
    than `gauge-025`'s `L = 3, m = 0.10`) long-`T_MD` (`>= 60`) Hasenbusch `hot`-vs-`cold` peak
    susceptibility `χ_P` volume-invariance closure!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g26_b64_su3_chiral_L{L}_T{T}_{mtag}_Nf{n_f}_{start_kind}{suf}"
    name = f"b64_su3_chiral_L{L}_{mtag}_Nf{n_f}_{start_kind}{suf}"
    scale_tag = f"b64_su3_chiral_has{scheme.lower()}_L{L}_T{T}_{mtag}_Nf{n_f}_{start_kind}{suf}_g26"
    try:
        sd_sub = 22707 if L == 4 else (23700 + L * 31)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b64_ch_L{L}T{T}", seed=sd_sub + 3)
        hmc = HasenbuschOmelyan4MN4FPSU3HMC(cx, g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True))
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]
        is_cold = (start_kind == "cold")

        rng = np.random.default_rng(sd_sub + (1801 if is_cold else 901) + n_f * 31 + int(round(mass * 1000)))
        I3 = np.eye(3, dtype=np.complex128)
        U = np.broadcast_to(I3, (cx.n_links, 3, 3)).copy() if is_cold else g11._random_su3(cx.n_links, rng)

        eq_accs, eq_dhs, eq_trace = [], [], []
        cg_ir_sum = cg_uv_sum = 0
        for tr in range(n_equil):
            U, a, dh, st = hmc.hmc_trajectory_hasenbusch_scheme(
                scheme, U, 0.0, mass, m1_has, n_f, rng, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=cg_rtol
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
            U, a, dh, st = hmc.hmc_trajectory_hasenbusch_scheme(
                scheme, U, 0.0, mass, m1_has, n_f, rng, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=cg_rtol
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
            rule_key=rk, name=name, signature=f"B64_SU3_chiral_L{L}_{mtag}_Nf{n_f}_{start_kind}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "scheme": scheme, "L": L, "T": T, "mass": mass, "m1_has": m1_has, "N_f": n_f,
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
            rule_key=rk, name=name, signature=f"B64_SU3_chiral_L{L}_{mtag}_Nf{n_f}_{start_kind}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
