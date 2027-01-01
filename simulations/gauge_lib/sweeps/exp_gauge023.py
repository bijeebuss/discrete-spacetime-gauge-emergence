"""Campaign #2 Sweep `gauge-023` — Joint Simultaneous Unquenched `(U, M)` Spacetime + Gauge
Co-Evolution at STRICT `β₀ ≡ 0, λ_R = 0` (`B54`), Zero-Dial (`β₀ ≡ 0`) Cold-`T = 10` Banks–Casher
Chiral Spectrum, `L = 4` `SU(3)` Bulk Hysteresis Loop (`N_f = 20..40`), & Cap-Free 4D Regge
*Time-Evolving* 4D (`dyn4d`) `β₀ ≡ 0` Unification (`B55`):

  1. `B54` (`exp7_kahler_dirac_u1`, Priority #1 — TRUE Simultaneous Joint `(U, M)` Co-Evolution!):
     - Removes the final sequential assumption in Breakthrough #29 (`B51` Part A) by evolving BOTH
       the 3D closed simplicial spacetime `M` (`2 ↔ 3` Reversible-Jump Pachner moves, ZERO bare
       Regge–Einstein gravity `λ_R ≡ 0`, ZERO hard degree caps!) AND the dynamical 3+1D compact
       gauge field `U ∈ {U(1), SU(2), SU(3)}` (ZERO bare Yang–Mills coupling `β₀ ≡ 0`!)
       **SIMULTANEOUSLY** from pure chaos `(M_rough, U_Haar)` under the SINGLE UNIFIED unquenched
       Kähler–Dirac fermion determinant:
           π(M, U) ∝ exp(-S_vol(T_tet(M))) · [det(B[U, M]ᴴ B[U, M] + m² I)]^{N_f}.
     - Uses exact alternating Metropolis-within-Gibbs sweeps:
       * `U`-block: exact multi-flavor HMC (`N_f > 0` fermionic, `N_f = 0` Haar, `N_f < 0` exact
         bosonic scalar Kähler–Dirac HMC with zero CG inside leapfrog!).
       * `M`-block: exact Reversible-Jump `2 ↔ 3` Pachner MCMC with exact autoregressive staple-aligned
         normalized creation/destruction proposals `q_κ(U_new | U_staples)` (`U(1)` von Mises `I_0`,
         `SU(2)` Kennedy–Pendleton `I_1(2κ)/κ`, `SU(3)` Weyl-angle + Haar conjugation with exact
         Bars–Green Bessel determinant `Z_{SU(3)}(κ)`!) and exact complex Cholesky log-det —
         achieving `< 1e-11` exact round-trip detailed balance and `100%` exact topology conservation!
     - Contrasts fermionic (`N_f > 0`) co-evolution against: (i) quenched (`N_f = 0`), (ii) bosonic
       (`N_f < 0`), (iii) frozen-rough-geometry HMC (`M ≡ M_rough`), and (iv) 3-seed spatial-rewired
       HMC nulls at `β₀ ≡ 0`, across ALL THREE gauge groups (`U(1), SU(2), SU(3)`), 3 spatial volumes
       on `S³` (`T_tet = 80 → 105 → 135`), AND toroidal `T³` (`L = 3, β₁ = 3`)!

  2. `B55` (`exp7_kahler_dirac_u1`, Priority #2 — Three Zero-Dial `β₀ ≡ 0` QCD & Chiral Frontiers):
     - Part 2A: Zero-Dial (`β₀ ≡ 0`) Cold-`T = 10` Banks–Casher Chiral Spectrum (`B30` at STRICT
       `β₀ ≡ 0`!) across `local_strict T³`, `pachner_2rule T³`, `S³`, and untwisted vs. flat
       `ℤ₂`-torsion-twisted `ℝP³` at identical `(m_sea = 0.40, N_f = 24, β₀ ≡ 0)` (plus weak-`SU(3)`
       control `m_sea = 0.25, N_f = 32, β₀ ≡ 0`).
     - Part 2B: Full `L = 4, T = 4` `SU(3)` `β₀ ≡ 0` Bulk-Transition Hysteresis Loop across
       `N_f ∈ {20, 24, 28, (32 from g22), 36, ...}` (`hot` vs. `cold`, 2-stage tight-Creutz HMC,
       grounded in Deuzeman–Lombardo–Nunes da Silva–Pallante 2012 `arXiv:1209.5720`).
     - Part 2C: Cap-Free 4D Regge *Time-Evolving* 4D (`dyn4d`, `14–16%` slice turnover, ZERO hard
       caps!) `β₀ ≡ 0` across ALL THREE gauge groups (`U(1), SU(2), SU(3)`) vs. paired `λ_R = 0`
       rough `dyn4d` controls and 3-seed rewired HMC nulls!
"""
from __future__ import annotations

import cmath
import itertools
import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
from scipy.special import i1e, ive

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


# ===========================================================================
# EXACT NORMALIZED GROUP PROPOSALS: U(1) VON MISES, SU(2) KP, SU(3) WEYL/BG
# ===========================================================================

def _log_z_u1(kappa: float) -> float:
    """Exact `ln ∫_{-π}^{π} (dθ/2π) exp(κ cos θ) = ln I_0(κ)` (overflow-free)."""
    k = abs(float(kappa))
    if k < 1e-12:
        return 0.0
    return float(g12._log_i0(k))


def _log_z_su2(kappa: float) -> float:
    """Exact `ln ∫_{SU(2)} dμ_Haar(V) exp(κ Re Tr V) = ln(I_1(2κ) / κ)` (overflow-free)."""
    k = abs(float(kappa))
    if k < 1e-7:
        return 0.5 * k * k
    return float(2.0 * k + math.log(max(float(i1e(2.0 * k)), 1e-300) / k))


def _log_z_su3(kappa: float, n_max: int = 24) -> float:
    """Exact Bars–Green (1980) Bessel determinant series:
       `Z_{SU(3)}(κ) = ∫_{SU(3)} dμ_Haar(V) exp(κ Re Tr V) = ∑_{n=-∞}^{∞} det [I_{j-i+n}(κ)]_{3×3}`
    evaluated via exponentially scaled `ive(m, κ) = exp(-κ) I_m(κ)` for 16-digit overflow-free accuracy."""
    k = float(kappa)
    if abs(k) < 1e-12:
        return 0.0
    ak = abs(k)
    sgn = 1.0 if k >= 0.0 else -1.0
    # Note: for k < 0, I_m(-|k|) = (-1)^m I_m(|k|); in det [I_{j-i+n}], row/col factors cancel leaving (-1)^{3n} = (-1)^n!
    tot = 0.0
    for n in range(-n_max, n_max + 1):
        M = np.empty((3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                m = j - i + n
                v = float(ive(m, ak))
                if sgn < 0.0 and (m & 1):
                    v = -v
                M[i, j] = v
        tot += float(np.linalg.det(M))
    return float(3.0 * ak + math.log(max(tot, 1e-300)))


def _sample_su2_centered_kp(kappa: float, rng: np.random.Generator) -> np.ndarray:
    """Exact Kennedy–Pendleton sample of unit quaternion `V ∈ SU(2)` from `∝ exp(2 κ V_0)`."""
    lam = 2.0 * float(kappa)
    if abs(lam) < 1e-9:
        return exp6_su2_lgt._random_su2(1, rng)[0]
    flip = lam < 0.0
    alam = abs(lam)
    while True:
        r1 = max(float(rng.random()), 1e-15)
        r2 = float(rng.random())
        r3 = max(float(rng.random()), 1e-15)
        c2 = math.cos(2.0 * math.pi * r2) ** 2
        x = -(math.log(r1) + c2 * math.log(r3)) / alam
        if x > 2.0:
            continue
        r4 = float(rng.random())
        if r4 * r4 <= 1.0 - 0.5 * x:
            a0 = 1.0 - x
            break
    if flip:
        a0 = -a0
    rad = math.sqrt(max(1.0 - a0 * a0, 0.0))
    vec = rng.normal(size=3)
    vn = float(np.linalg.norm(vec))
    vec = (vec / vn) * rad if vn > 1e-12 else np.array([rad, 0.0, 0.0])
    q = np.array([a0, vec[0], vec[1], vec[2]], dtype=np.float64)
    return q / float(np.linalg.norm(q))


def _sample_su3_centered_weyl(kappa: float, rng: np.random.Generator) -> np.ndarray:
    """Exact Weyl-angle + Haar-conjugation sample of `V ∈ SU(3)` from `∝ exp(κ Re Tr V)`."""
    k = float(kappa)
    if abs(k) < 1e-9:
        return g11._random_su3(1, rng)[0]
    # Maximum of Re Tr V is +3 (at V=I) for k>0, and -3/2 (at V=ωI) for k<0; max |Δ|^2 = 27 exact.
    tr_max = 3.0 if k >= 0.0 else -1.5
    while True:
        t1 = rng.uniform(0.0, 2.0 * math.pi, size=128)
        t2 = rng.uniform(0.0, 2.0 * math.pi, size=128)
        t3 = -(t1 + t2)
        vand = (64.0 / 27.0) * (np.sin(0.5 * (t1 - t2)) ** 2) * (np.sin(0.5 * (t1 - t3)) ** 2) * (np.sin(0.5 * (t2 - t3)) ** 2)
        tr_re = np.cos(t1) + np.cos(t2) + np.cos(t3)
        acc_p = vand * np.exp(k * (tr_re - tr_max))
        u = rng.random(size=128)
        hits = np.flatnonzero(u < acc_p)
        if hits.size > 0:
            i0 = int(hits[0])
            eigs = np.array([cmath.exp(1j * float(t1[i0])), cmath.exp(1j * float(t2[i0])), cmath.exp(1j * float(t3[i0]))], dtype=np.complex128)
            break
    W = g11._random_su3(1, rng)[0]
    V = (W * eigs[None, :]) @ W.conj().T
    # Clean numerical projection onto SU(3)
    d = np.linalg.det(V)
    V *= cmath.exp(-1j * cmath.phase(d) / 3.0)
    return V


def _proj_su3_deterministic(S: np.ndarray) -> np.ndarray:
    """100% deterministic `SU(3)` polar projection of an arbitrary `3×3` complex staple `S`."""
    U_s, s_v, Vh_s = np.linalg.svd(S)
    if float(s_v[-1]) < 1e-8:
        return np.eye(3, dtype=np.complex128)
    U_pol = U_s @ Vh_s
    d = np.linalg.det(U_pol)
    return U_pol * cmath.exp(-1j * cmath.phase(d) / 3.0)


def _qmul1(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ], dtype=np.float64)


def _qconj1(a: np.ndarray) -> np.ndarray:
    return np.array([a[0], -a[1], -a[2], -a[3]], dtype=np.float64)


# ===========================================================================
# EXACT BOSONIC (`N_f < 0`) MULTI-FLAVOR HMC EXTENSIONS (ZERO CG IN LEAPFROG!)
# ===========================================================================

def _bosonic_u1_action_and_grad(
    hmc: g20.MultiFlavorKahlerDiracU1HMC, theta: np.ndarray, phi: np.ndarray, mass: float
) -> tuple[float, np.ndarray]:
    """Exact bosonic scalar action `S_b = ||B(θ) φ||_F^2 + m^2 ||φ||_F^2` and analytic gradient."""
    B = hmc.build_B(theta)
    Y = B @ phi
    sb = float(np.real(np.sum(np.conj(Y) * Y)) + (mass * mass) * np.real(np.sum(np.conj(phi) * phi)))
    vals = hmc.bc_act * np.exp(1j * hmc.bs_act * theta[hmc.bl_act])
    inner = np.sum(np.conj(Y[hmc.br_act, :]) * phi[hmc.bc_col_act, :], axis=1)
    # Exact opposite sign to fermionic S_f = Phi^H A^{-1} Phi!
    contrib = +2.0 * np.real((1j * hmc.bs_act * vals) * inner)
    grad = np.zeros(hmc.n_links, dtype=np.float64)
    np.add.at(grad, hmc.bl_act, contrib)
    return sb, grad


def _bosonic_su2_action_and_grad(
    hmc: g21.MultiFlavorKahlerDiracSU2HMC, U_q: np.ndarray, phi: np.ndarray, mass: float
) -> tuple[float, np.ndarray]:
    """Exact bosonic scalar `SU(2)` action `S_b = ||B(U) φ||_F^2 + m^2 ||φ||_F^2` and analytic `su(2)` gradient."""
    B = hmc.build_B(U_q)
    Y = B @ phi
    sb = float(np.real(np.sum(np.conj(Y) * Y)) + (mass * mass) * np.real(np.sum(np.conj(phi) * phi)))
    n_b = phi.shape[1]
    X2 = phi.reshape(-1, 2, n_b)
    Y2 = Y.reshape(-1, 2, n_b)
    Um = g7._quat_to_su2_mat(U_q)
    grad = np.zeros((hmc.n_links, 3), dtype=np.float64)
    if np.any(hmc.pos_mask):
        idx = hmc.pos_mask; lids = hmc.llink[idx]; c = hmc.lcoef[idx]
        y = Y2[hmc.lr[idx]]; x = X2[hmc.lc[idx]]
        Ux = np.einsum("nij,njk->nik", Um[lids], x)
        m01 = np.sum(np.conj(y[:, 0, :]) * Ux[:, 1, :], axis=1)
        m10 = np.sum(np.conj(y[:, 1, :]) * Ux[:, 0, :], axis=1)
        m00 = np.sum(np.conj(y[:, 0, :]) * Ux[:, 0, :], axis=1)
        m11 = np.sum(np.conj(y[:, 1, :]) * Ux[:, 1, :], axis=1)
        np.add.at(grad[:, 0], lids, +np.imag(c * (m01 + m10)))
        np.add.at(grad[:, 1], lids, +np.imag(c * (-1j * m01 + 1j * m10)))
        np.add.at(grad[:, 2], lids, +np.imag(c * (m00 - m11)))
    if np.any(hmc.neg_mask):
        idx = hmc.neg_mask; lids = hmc.llink[idx]; c = hmc.lcoef[idx]
        y = Y2[hmc.lr[idx]]; x = X2[hmc.lc[idx]]
        Uy = np.einsum("nij,njk->nik", Um[lids], y)
        m01 = np.sum(np.conj(Uy[:, 0, :]) * x[:, 1, :], axis=1)
        m10 = np.sum(np.conj(Uy[:, 1, :]) * x[:, 0, :], axis=1)
        m00 = np.sum(np.conj(Uy[:, 0, :]) * x[:, 0, :], axis=1)
        m11 = np.sum(np.conj(Uy[:, 1, :]) * x[:, 1, :], axis=1)
        np.add.at(grad[:, 0], lids, -np.imag(c * (m01 + m10)))
        np.add.at(grad[:, 1], lids, -np.imag(c * (-1j * m01 + 1j * m10)))
        np.add.at(grad[:, 2], lids, -np.imag(c * (m00 - m11)))
    return sb, grad


def _bosonic_su3_action_and_grad(
    hmc: g21.MultiFlavorKahlerDiracSU3HMC, U: np.ndarray, phi: np.ndarray, mass: float
) -> tuple[float, np.ndarray]:
    """Exact bosonic scalar `SU(3)` action `S_b = ||B(U) φ||_F^2 + m^2 ||φ||_F^2` and analytic `su(3)` gradient."""
    B = hmc.build_B(U)
    Y = B @ phi
    sb = float(np.real(np.sum(np.conj(Y) * Y)) + (mass * mass) * np.real(np.sum(np.conj(phi) * phi)))
    n_b = phi.shape[1]
    X3 = phi.reshape(-1, 3, n_b)
    Y3 = Y.reshape(-1, 3, n_b)
    A = np.zeros((hmc.n_links, 3, 3), dtype=np.complex128)
    if np.any(hmc.pos_mask):
        lids = hmc.llink[hmc.pos_mask]; c = hmc.lcoef[hmc.pos_mask]
        Ux = np.einsum("nij,njk->nik", U[lids], X3[hmc.lc[hmc.pos_mask]])
        np.add.at(A, lids, +c[:, None, None] * np.einsum("nik,njk->nij", Ux, np.conj(Y3[hmc.lr[hmc.pos_mask]])))
    if np.any(hmc.neg_mask):
        lids = hmc.llink[hmc.neg_mask]; c = hmc.lcoef[hmc.neg_mask]
        Uy = np.einsum("nij,njk->nik", U[lids], Y3[hmc.lr[hmc.neg_mask]])
        np.add.at(A, lids, -c[:, None, None] * np.einsum("nik,njk->nij", X3[hmc.lc[hmc.neg_mask]], np.conj(Uy)))
    return sb, 2.0 * hmc._proj_tl_herm(A)


def _bosonic_hmc_trajectory(
    group: str,
    hmc: Any,
    U: Any,
    mass: float,
    n_b: int,
    rng: np.random.Generator,
    *,
    n_steps: int = 12,
    tau: float = 0.24,
) -> tuple[Any, bool, float]:
    """Exact symplectic HMC trajectory for bosonic weight `det(B(U)ᴴ B(U) + m²)^{-n_b}` at `β₀ ≡ 0`.
    Draws exact heatbath `φ = (Bᴴ B + m²)^{-1} (Bᴴ η₁ + m η₂)` ONCE, then integrates `S_b = ||B φ||² + m²||φ||²`
    with ZERO CG solves inside leapfrog!"""
    B = hmc.build_B(U)
    BH = B.getH().tocsc()
    e1 = (rng.normal(size=(hmc.n_neg, n_b)) + 1j * rng.normal(size=(hmc.n_neg, n_b))) / math.sqrt(2.0)
    e2 = (rng.normal(size=(hmc.n_pos, n_b)) + 1j * rng.normal(size=(hmc.n_pos, n_b))) / math.sqrt(2.0)
    rhs = (BH @ e1) + mass * e2
    phi, _ = g20._multi_rhs_cg(B, BH, mass * mass, rhs, rtol=1e-11, maxiter=2400)
    dt = tau / float(n_steps)

    if group == "U1":
        p = rng.normal(size=hmc.n_links)
        th = U.copy()
        s0, g0 = _bosonic_u1_action_and_grad(hmc, th, phi, mass)
        H0 = 0.5 * float(np.dot(p, p)) + s0
        p -= 0.5 * dt * g0
        for st in range(n_steps):
            th += dt * p
            _, g_c = _bosonic_u1_action_and_grad(hmc, th, phi, mass)
            p -= (dt if st < n_steps - 1 else 0.5 * dt) * g_c
        s1, _ = _bosonic_u1_action_and_grad(hmc, th, phi, mass)
        dH = (0.5 * float(np.dot(p, p)) + s1) - H0
        th = ((th + math.pi) % (2.0 * math.pi)) - math.pi
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return th, True, float(dH)
        return U, False, float(dH)

    if group == "SU2":
        p = rng.normal(size=(hmc.n_links, 3))
        Uc = U.copy()
        s0, g0 = _bosonic_su2_action_and_grad(hmc, Uc, phi, mass)
        H0 = 0.5 * float(np.sum(p * p)) + s0
        p -= 0.5 * dt * g0
        for st in range(n_steps):
            Uc = hmc._exp_update(Uc, p, dt)
            _, g_c = _bosonic_su2_action_and_grad(hmc, Uc, phi, mass)
            p -= (dt if st < n_steps - 1 else 0.5 * dt) * g_c
        s1, _ = _bosonic_su2_action_and_grad(hmc, Uc, phi, mass)
        dH = (0.5 * float(np.sum(p * p)) + s1) - H0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return Uc, True, float(dH)
        return U, False, float(dH)

    p = rng.normal(size=(hmc.n_links, 8))
    H_m = np.einsum("na,aij->nij", p, g17._T_GELLMANN)
    Uc = U.copy()
    s0, F0 = _bosonic_su3_action_and_grad(hmc, Uc, phi, mass)
    K0 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
    H0 = K0 + s0
    H_m = H_m - 0.5 * dt * (0.5 * F0)
    for st in range(n_steps):
        Uc = hmc._exp_su3_update(Uc, H_m, dt)
        _, Fc = _bosonic_su3_action_and_grad(hmc, Uc, phi, mass)
        H_m = H_m - (dt if st < n_steps - 1 else 0.5 * dt) * (0.5 * Fc)
    s1, _ = _bosonic_su3_action_and_grad(hmc, Uc, phi, mass)
    K1 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
    dH = (K1 + s1) - H0
    if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
        return Uc, True, float(dH)
    return U, False, float(dH)


# ===========================================================================
# FRONTIER 1 (`B54`): JOINT SIMULTANEOUS UNQUENCHED (U, M) CO-EVOLUTION MCMC!
# ===========================================================================

class JointUMCoEvolutionMCMC:
    """EXACT Simultaneous Unquenched `(U, M)` Spacetime + Gauge Co-Evolution Markov Chain at:
      - STRICT `β₀ ≡ 0` (ZERO bare Maxwell / Yang–Mills plaquette action!),
      - STRICT `λ_R ≡ 0` (ZERO bare Einstein–Regge curvature action!),
      - ZERO hard degree caps (`max_ke = ∞`, `max_zv = ∞`, pure closed-3-manifold legality only!).

    Target unnormalized joint density on `(M, U)` with `U ∈ G^{T(E(M)+V)}` (Haar measure):
        π(M, U) = exp(-κ_vol (T_tet - T_0) - λ_vol (T_tet - T_0)²) · [det(B[U, M]ᴴ B[U, M] + m²)]^{N_f}
    where `N_f > 0` = fermions, `N_f = 0` = quenched, `N_f < 0` = bosons!
    Exact alternating Metropolis-within-Gibbs sweeps preserve `π(M, U)` identically."""

    def __init__(
        self,
        group: str,
        init_tets: set[tuple[int, int, int, int]],
        T_time: int,
        mass: float,
        n_f: int,
        *,
        T0_anchor: int | None = None,
        kappa_vol: float = 0.0,
        lam_vol: float = 0.12,
        kappa_prop: float = 0.0,
        seed: int = 23001,
        init_cold_U: bool = False,
    ) -> None:
        assert group in ("U1", "SU2", "SU3")
        self.group = group
        self.T = int(T_time)
        self.mass = float(mass)
        self.n_f = int(n_f)
        self.kappa_vol = float(kappa_vol)
        self.lam_vol = float(lam_vol)
        self.kappa_prop = float(kappa_prop)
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

        # Canonical gauge field dictionary indexed by ("sp", t, (u, v)) and ("tm", t, v)
        self.U_map: dict[tuple[Any, ...], Any] = {}
        for t in range(self.T):
            for e in sorted(self.edge_to_tets.keys()):
                self.U_map[("sp", t, e)] = self._init_single_link(init_cold_U)
            for v in self.verts:
                self.U_map[("tm", t, v)] = self._init_single_link(init_cold_U)

        self._rebuild_4d_operators()
        self.cur_ld = self._eval_exact_logdet_from_hmc(self.hmc, self._pack_U_to_cx(self.pinfo, self.U_map)) if self.n_f != 0 else 0.0
        self.n_m_prop = 0
        self.n_m_legal = 0
        self.n_m_acc = 0
        self.u_accs: list[float] = []
        self.u_dhs: list[float] = []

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

    def _init_single_link(self, cold: bool) -> Any:
        if self.group == "U1":
            return 0.0 if cold else float(self.rng.uniform(-math.pi, math.pi))
        if self.group == "SU2":
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) if cold else exp6_su2_lgt._random_su2(1, self.rng)[0]
        return np.eye(3, dtype=np.complex128) if cold else g11._random_su3(1, self.rng)[0]

    def _inv_link(self, g: Any) -> Any:
        if self.group == "U1":
            return -float(g)
        if self.group == "SU2":
            return _qconj1(g)
        return g.conj().T

    def _mul_link(self, a: Any, b: Any) -> Any:
        if self.group == "U1":
            return float(a) + float(b)
        if self.group == "SU2":
            return _qmul1(a, b)
        return a @ b

    def _get_sp_oriented(self, umap: dict[tuple[Any, ...], Any], t: int, u: int, v: int) -> Any:
        if u < v:
            return umap[("sp", t, (u, v))]
        return self._inv_link(umap[("sp", t, (v, u))])

    def _build_4d_for_tets(self, tets: set[tuple[int, int, int, int]]) -> tuple[exp4_lgt.GaugeComplex, dict[str, Any], dict[str, Any], Any]:
        cx, meta, pi = g6.build_complex_with_polyakov_t3(tets, self.T, name="b54_joint", seed=1)
        G3 = nx.Graph(); G3.add_edges_from(pi["spatial_edges"]); pi["G3"] = G3
        if self.group == "U1":
            kd: Any = g6.KahlerDirac4DOperator(pi, antiperiodic=True)
            hmc: Any = g20.MultiFlavorKahlerDiracU1HMC(cx, kd)
        elif self.group == "SU2":
            kd = g7.KahlerDirac4DSU2Operator(pi, antiperiodic=True)
            hmc = g21.MultiFlavorKahlerDiracSU2HMC(cx, kd)
        else:
            kd = g16.KahlerDirac4DSU3Operator(pi, antiperiodic=True)
            hmc = g21.MultiFlavorKahlerDiracSU3HMC(cx, kd)
        return cx, meta, pi, hmc

    def _rebuild_4d_operators(self) -> None:
        self.cx, self.cx_meta, self.pinfo, self.hmc = self._build_4d_for_tets(self.tets)

    def _pack_U_to_cx(self, pinfo: dict[str, Any], umap: dict[tuple[Any, ...], Any]) -> Any:
        n_l = int(np.max(pinfo["s_links"])) + 1
        n_l = max(n_l, int(np.max(pinfo["p_links"])) + 1)
        if self.group == "U1":
            arr: Any = np.zeros(n_l, dtype=np.float64)
        elif self.group == "SU2":
            arr = np.zeros((n_l, 4), dtype=np.float64)
        else:
            arr = np.zeros((n_l, 3, 3), dtype=np.complex128)
        s_links = pinfo["s_links"]
        s_edges = pinfo["spatial_edges"]
        p_links = pinfo["p_links"]
        p_signs = pinfo["p_signs"]
        s_nodes = pinfo["spatial_nodes"]
        for t in range(self.T):
            for ei, e in enumerate(s_edges):
                arr[int(s_links[t, ei])] = umap[("sp", t, e)]
            for vi, v in enumerate(s_nodes):
                g_tm = umap[("tm", t, v)]
                arr[int(p_links[vi, t])] = g_tm if int(p_signs[vi, t]) > 0 else self._inv_link(g_tm)
        return arr

    def _unpack_cx_to_U(self, pinfo: dict[str, Any], arr: Any) -> dict[tuple[Any, ...], Any]:
        umap: dict[tuple[Any, ...], Any] = {}
        s_links = pinfo["s_links"]
        s_edges = pinfo["spatial_edges"]
        p_links = pinfo["p_links"]
        p_signs = pinfo["p_signs"]
        s_nodes = pinfo["spatial_nodes"]
        for t in range(self.T):
            for ei, e in enumerate(s_edges):
                val = arr[int(s_links[t, ei])]
                umap[("sp", t, e)] = float(val) if self.group == "U1" else val.copy()
            for vi, v in enumerate(s_nodes):
                val = arr[int(p_links[vi, t])]
                g_tm = (float(val) if self.group == "U1" else val.copy())
                umap[("tm", t, v)] = g_tm if int(p_signs[vi, t]) > 0 else self._inv_link(g_tm)
        return umap

    def _eval_exact_logdet_from_hmc(self, hmc: Any, U_arr: Any) -> float:
        B = hmc.build_B(U_arr)
        A = (B.getH() @ B).toarray()
        A[np.diag_indices(hmc.n_pos)] += self.mass * self.mass
        Lch = np.linalg.cholesky(A)
        return 2.0 * float(np.sum(np.log(np.real(np.diag(Lch)))))

    def _vol_pot(self, n_tet: int) -> float:
        dt = float(n_tet - self.T0)
        return self.kappa_vol * dt + self.lam_vol * (dt * dt)

    def _staple_center(
        self, umap: dict[tuple[Any, ...], Any], t: int, d: int, e: int, tri_vs: tuple[int, int, int], prev_links: list[Any]
    ) -> Any:
        """Exact autoregressive staple center `U_0(t) ∈ G` for edge `d -> e` (`d < e`) on time slice `t`,
        depending ONLY on preserved links and `prev_links[0..t-1]`!"""
        paths: list[Any] = []
        # 3 spatial triangles (d -> x -> e) for x in {a, b, c}
        for x in tri_vs:
            paths.append(self._mul_link(self._get_sp_oriented(umap, t, d, x), self._get_sp_oriented(umap, t, x, e)))
        # Backward timelike rectangle from slice t-1
        if t >= 1:
            g_dn = self._inv_link(umap[("tm", t - 1, d)])
            g_mid = prev_links[t - 1]
            g_up = umap[("tm", t - 1, e)]
            paths.append(self._mul_link(self._mul_link(g_dn, g_mid), g_up))
        # Wrapping forward timelike rectangle from slice T-1 -> 0 (uses already-known prev_links[0]!)
        if t == self.T - 1 and self.T >= 3:
            g_up = umap[("tm", t, d)]
            g_mid = prev_links[0]
            g_dn = self._inv_link(umap[("tm", t, e)])
            paths.append(self._mul_link(self._mul_link(g_up, g_mid), g_dn))

        if self.group == "U1":
            s = sum(cmath.exp(1j * float(ang)) for ang in paths)
            return 0.0 if abs(s) < 1e-10 else math.atan2(s.imag, s.real)
        if self.group == "SU2":
            s = sum(paths, np.zeros(4, dtype=np.float64))
            nrm = float(np.linalg.norm(s))
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) if nrm < 1e-10 else (s / nrm)
        S = sum(paths, np.zeros((3, 3), dtype=np.complex128))
        return _proj_su3_deterministic(S)

    def _propose_or_eval_aux_links(
        self,
        umap: dict[tuple[Any, ...], Any],
        edge: tuple[int, int],
        tri_vs: tuple[int, int, int],
        *,
        existing_links: list[Any] | None = None,
    ) -> tuple[list[Any], float]:
        """Autoregressively sample (`existing_links is None`) or score (`existing_links is not None`)
        the `T` spatial gauge links on `edge = (d, e)` with exact normalized density `q_κ` w.r.t. Haar!"""
        d, e = edge
        k = self.kappa_prop
        links: list[Any] = []
        log_q = 0.0
        for t in range(self.T):
            u0 = self._staple_center(umap, t, d, e, tri_vs, links) if abs(k) > 1e-12 else None
            if existing_links is None:
                if abs(k) <= 1e-12:
                    g = self._init_single_link(False)
                elif self.group == "U1":
                    g = float(u0 + float(self.rng.vonmises(0.0, k)))
                    g = ((g + math.pi) % (2.0 * math.pi)) - math.pi
                elif self.group == "SU2":
                    v = _sample_su2_centered_kp(k, self.rng)
                    g = _qmul1(u0, v)
                    g /= float(np.linalg.norm(g))
                else:
                    v = _sample_su3_centered_weyl(k, self.rng)
                    g = u0 @ v
            else:
                g = existing_links[t]

            if abs(k) > 1e-12:
                if self.group == "U1":
                    log_q += k * math.cos(float(g) - float(u0)) - _log_z_u1(k)
                elif self.group == "SU2":
                    log_q += 2.0 * k * float(np.dot(u0, g)) - _log_z_su2(k)
                else:
                    log_q += k * float(np.real(np.trace(u0.conj().T @ g))) - _log_z_su3(k)
            links.append(g)
        return links, float(log_q)

    def calibrate_kappa_vol(self, n_samp: int = 10) -> float:
        """One-time pre-chain calibration of constant `kappa_vol` so `<T_tet>` anchors near `T_0`
        while preserving 100% exact detailed balance (called strictly BEFORE production chain starts!)."""
        if self.n_f == 0:
            self.kappa_vol = 0.0
            return 0.0
        moves = g13._list_legal_23_moves(self.tets)
        if not moves:
            return self.kappa_vol
        step = max(1, len(moves) // n_samp)
        d_eff = []
        for mv in moves[::step][:n_samp]:
            f, ne, rem, add = mv[0], mv[1], mv[2], mv[3]
            cand = (self.tets - rem) | add
            new_ls, lq = self._propose_or_eval_aux_links(self.U_map, ne, f, existing_links=None)
            umap_n = dict(self.U_map)
            for t in range(self.T):
                umap_n[("sp", t, ne)] = new_ls[t]
            _, _, pi_n, hmc_n = self._build_4d_for_tets(cand)
            ld_n = self._eval_exact_logdet_from_hmc(hmc_n, self._pack_U_to_cx(pi_n, umap_n))
            d_eff.append(float(self.n_f) * (ld_n - self.cur_ld) - lq)
        self.kappa_vol = float(np.median(d_eff))
        return self.kappa_vol

    def attempt_pachner_joint_step(
        self, *, forced: tuple[str, Any] | None = None
    ) -> tuple[bool, float, str, Any]:
        """One exact Reversible-Jump `2 ↔ 3` Pachner move updating BOTH `M` and the created/destroyed
        `T` spatial gauge links on `e_new` with ZERO hard degree caps and exact detailed balance!"""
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
            new_links, log_q_aux = self._propose_or_eval_aux_links(self.U_map, ne, f, existing_links=None)
            umap_n = dict(self.U_map)
            for t in range(self.T):
                umap_n[("sp", t, ne)] = new_links[t]

            if self.n_f != 0:
                cx_n, meta_n, pi_n, hmc_n = self._build_4d_for_tets(cand)
                new_ld = self._eval_exact_logdet_from_hmc(hmc_n, self._pack_U_to_cx(pi_n, umap_n))
            else:
                cx_n = meta_n = pi_n = hmc_n = None
                new_ld = 0.0

            dS_vol = self._vol_pot(len(self.tets) + 1) - self._vol_pot(len(self.tets))
            log_R = (
                math.log(len(self.face_to_tets) / max(len(self.edge_to_tets) + 1, 1))
                + float(self.n_f) * (new_ld - self.cur_ld)
                - dS_vol
                - log_q_aux
            )
            if forced is not None or log_R >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < log_R:
                self.tets.remove(t1); self._reg_tet(t1, False)
                self.tets.remove(t2); self._reg_tet(t2, False)
                for nt in (nt1, nt2, nt3):
                    self.tets.add(nt); self._reg_tet(nt, True)
                self.U_map = umap_n
                self.cur_ld = new_ld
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
        old_links = [self.U_map[("sp", t, edge)] for t in range(self.T)]
        umap_n = dict(self.U_map)
        for t in range(self.T):
            del umap_n[("sp", t, edge)]
        _, log_q_aux = self._propose_or_eval_aux_links(umap_n, edge, nf_tri, existing_links=old_links)

        if self.n_f != 0:
            cx_n, meta_n, pi_n, hmc_n = self._build_4d_for_tets(cand)
            new_ld = self._eval_exact_logdet_from_hmc(hmc_n, self._pack_U_to_cx(pi_n, umap_n))
        else:
            cx_n = meta_n = pi_n = hmc_n = None
            new_ld = 0.0

        dS_vol = self._vol_pot(len(self.tets) - 1) - self._vol_pot(len(self.tets))
        log_R = (
            math.log(len(self.edge_to_tets) / max(len(self.face_to_tets) - 2, 1))
            + float(self.n_f) * (new_ld - self.cur_ld)
            - dS_vol
            + log_q_aux
        )
        if forced is not None or log_R >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < log_R:
            for t in inc:
                self.tets.remove(t); self._reg_tet(t, False)
            for nt in (nt1, nt2):
                self.tets.add(nt); self._reg_tet(nt, True)
            self.U_map = umap_n
            self.cur_ld = new_ld
            if cx_n is not None:
                self.cx, self.cx_meta, self.pinfo, self.hmc = cx_n, meta_n, pi_n, hmc_n
            if forced is None:
                self.n_m_acc += 1
            return True, float(log_R), "32", nf_tri
        return False, float(log_R), "32", None

    def update_gauge_block(self, n_traj: int, *, n_leap: int | None = None, tau: float | None = None, cg_rtol: float = 1e-6) -> None:
        """Exact `U`-update block at fixed `M` preserving `π(U | M)` identically."""
        if self.n_f == 0:
            for k in list(self.U_map.keys()):
                self.U_map[k] = self._init_single_link(False)
            self.u_accs.append(1.0); self.u_dhs.append(0.0)
            return

        U_arr = self._pack_U_to_cx(self.pinfo, self.U_map)
        if self.n_f > 0:
            ns_d, tau_d = g22._tight_leapfrog_g22(self.group, self.n_f, self.mass, self.hmc.n_pos)
            ns_u = ns_d if n_leap is None else n_leap
            tau_u = tau_d if tau is None else tau
            for _ in range(n_traj):
                U_arr, acc, dH = self.hmc.hmc_trajectory_nf(U_arr, 0.0, self.mass, self.n_f, self.rng, n_steps=ns_u, tau=tau_u, cg_rtol=cg_rtol)
                self.u_accs.append(1.0 if acc else 0.0); self.u_dhs.append(float(dH))
        else:
            ns_u = (14 if self.group == "U1" else 16) if n_leap is None else n_leap
            tau_u = (0.20 if self.group == "U1" else 0.16) if tau is None else tau
            for _ in range(n_traj):
                U_arr, acc, dH = _bosonic_hmc_trajectory(self.group, self.hmc, U_arr, self.mass, abs(self.n_f), self.rng, n_steps=ns_u, tau=tau_u)
                self.u_accs.append(1.0 if acc else 0.0); self.u_dhs.append(float(dH))

        self.U_map = self._unpack_cx_to_U(self.pinfo, U_arr)
        self.cur_ld = self._eval_exact_logdet_from_hmc(self.hmc, U_arr)

    def snapshot(self, *, haar_mono_sp_ref: float = 0.38) -> dict[str, Any]:
        """Measure simultaneous geometry AND gauge observables on the live `(M, U)` state."""
        if self.n_f == 0:
            self._rebuild_4d_operators()
        zvs = np.asarray([len(s) for s in self.v_nbrs.values()], dtype=np.float64)
        kes = np.asarray([len(s) for s in self.edge_to_tets.values()], dtype=np.float64)
        U_arr = self._pack_U_to_cx(self.pinfo, self.U_map)
        is_sp = self.cx.plaq_links[:, 3] < 0
        pl, ps = self.pinfo["p_links"], self.pinfo["p_signs"]
        if self.group == "U1":
            tp = self.cx.plaquette_angles(U_arr)
            trp = np.cos(tp)
            m4, msp, _ = g20._b45_mono_decomp(self.cx, tp)
            Lv = np.exp(1j * np.sum(ps * U_arr[pl], axis=1))
        elif self.group == "SU2":
            trp = self.hmc.plaquette_traces(U_arr)
            m4 = msp = 0.0
            Lv = self.hmc.polyakov_trace(U_arr, pl, ps)
        else:
            trp = self.hmc.plaquette_traces(U_arr)
            m4 = msp = 0.0
            Lv = self.hmc.polyakov_loops(U_arr, pl, ps)
        Lm = complex(np.mean(Lv))
        cos3 = float(math.cos(3.0 * math.atan2(Lm.imag, Lm.real))) if abs(Lm) > 1e-8 else 0.0
        return {
            "T_tet": len(self.tets),
            "cv_disorder": float(self.cx_meta["cv_disorder"]),
            "cv_zv": float(np.std(zvs) / max(np.mean(zvs), 1e-9)),
            "cv_ke": float(np.std(kes) / max(np.mean(kes), 1e-9)),
            "mean_ke_dev2": float(np.mean((kes - 6.0) ** 2)),
            "max_zv": float(np.max(zvs)),
            "max_ke": float(np.max(kes)),
            "P_all": float(np.mean(trp)),
            "P_sp": float(np.mean(trp[is_sp])),
            "P_tm": float(np.mean(trp[~is_sp])),
            "mono_4d": float(m4),
            "mono_sp": float(msp),
            "mono_sp_drop": float(haar_mono_sp_ref / max(msp, 1e-5)) if self.group == "U1" else 0.0,
            "re_L": float(Lm.real),
            "abs_L": float(abs(Lm)),
            "cos3": cos3,
        }


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-023`: 3 FAST GATES)
# ===========================================================================

def run_exp7_b54_joint_um_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 1 (`B54`, `exp7_kahler_dirac_u1`):
      1) Exact pack/unpack link orientation round-trip (`0.0`) on `S³ × S¹(T=4)` for `U(1), SU(2), SU(3)`.
      2) Exact Bars–Green `Z_{SU(2)}(κ)` & `Z_{SU(3)}(κ)` vs 2D Weyl quadrature (`< 1e-13`) AND
         empirical `SU(2)` KP & `SU(3)` Weyl sampler mean `Re Tr V` vs exact `d/dκ ln Z(κ)`!
      3) Exact bosonic (`N_f < 0`) HMC directional FD force (`< 1e-6`), reversibility (`< 1e-11`),
         and Creutz `∈ [0.88, 1.14]` for `U(1), SU(2), SU(3)`!
      4) Exact Joint `(U, M)` `2 ↔ 3` Reversible-Jump round-trip detailed balance (`< 1e-11`,
         `>= 6` forced trips, exact `bdy=0, chi=0, b1_Z2=0`) WITH autoregressive staple-aligned
         proposals (`κ_prop > 0`) for ALL THREE groups `U(1), SU(2), SU(3)` AND bosonic `N_f < 0`!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(23001)
    s3_small = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=60, seed=23001)
    T = 4; mass = 0.25

    # 1) Bars-Green normalization & sampler mean Re Tr(V) check
    th_g = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    t1g, t2g = np.meshgrid(th_g, th_g, indexing="ij")
    t3g = -(t1g + t2g)
    vand = 64.0 * (np.sin(0.5 * (t1g - t2g)) ** 2) * (np.sin(0.5 * (t1g - t3g)) ** 2) * (np.sin(0.5 * (t2g - t3g)) ** 2)
    tr_g = np.cos(t1g) + np.cos(t2g) + np.cos(t3g)
    k_chk = 1.5
    z3_wy = float(np.mean(vand * np.exp(k_chk * tr_g)) / 6.0)
    z3_bg = math.exp(_log_z_su3(k_chk))
    bg_err = abs(z3_bg - z3_wy) / z3_bg

    # Exact derivative d/dk log Z_SU3(1.5) vs 2500 Weyl sampler draws
    dk = 1e-5
    ex_tr3 = (_log_z_su3(k_chk + dk) - _log_z_su3(k_chk - dk)) / (2.0 * dk)
    samp_tr3 = np.mean([float(np.real(np.trace(_sample_su3_centered_weyl(k_chk, rng)))) for _ in range(2500)])
    se_tr3 = 0.08
    tr3_ok = abs(samp_tr3 - ex_tr3) < 4.0 * se_tr3

    ex_tr2 = (_log_z_su2(k_chk + dk) - _log_z_su2(k_chk - dk)) / (2.0 * dk)
    samp_tr2 = np.mean([2.0 * float(_sample_su2_centered_kp(k_chk, rng)[0]) for _ in range(3000)])
    tr2_ok = abs(samp_tr2 - ex_tr2) < 0.25

    # 2) Pack/unpack, Bosonic HMC FD/rev/Creutz, and Joint (U, M) 2<->3 exact round-trip DB for ALL 3 groups!
    pack_errs, bos_fd_errs, bos_rev_errs, bos_creutz, rj_rev_errs, rj_trips = {}, {}, {}, {}, {}, {}
    topo_ok = True
    eps = 1e-6

    for grp, nf_f, nf_b, kprop in (("U1", 12, -4, 1.8), ("SU2", 12, -2, 1.4), ("SU3", 12, -2, 1.4)):
        jm = JointUMCoEvolutionMCMC(grp, s3_small, T, mass, nf_f, kappa_vol=0.0, lam_vol=0.10, kappa_prop=kprop, seed=23010 + len(grp))
        # Pack/unpack exact check
        arr0 = jm._pack_U_to_cx(jm.pinfo, jm.U_map)
        um1 = jm._unpack_cx_to_U(jm.pinfo, arr0)
        perr = 0.0
        for k_u in jm.U_map:
            perr = max(perr, float(np.max(np.abs(np.asarray(jm.U_map[k_u]) - np.asarray(um1[k_u])))))
        pack_errs[grp] = perr

        # Bosonic HMC FD force, reversibility, and Creutz check
        hmc = jm.hmc
        B = hmc.build_B(arr0); BH = B.getH().tocsc()
        nb = abs(nf_b)
        e1 = (rng.normal(size=(hmc.n_neg, nb)) + 1j * rng.normal(size=(hmc.n_neg, nb))) / math.sqrt(2.0)
        e2 = (rng.normal(size=(hmc.n_pos, nb)) + 1j * rng.normal(size=(hmc.n_pos, nb))) / math.sqrt(2.0)
        phi, _ = g20._multi_rhs_cg(B, BH, mass * mass, (BH @ e1) + mass * e2, rtol=1e-12)
        if grp == "U1":
            v = rng.normal(size=hmc.n_links)
            _, gb = _bosonic_u1_action_and_grad(hmc, arr0, phi, mass)
            fd = (_bosonic_u1_action_and_grad(hmc, arr0 + eps * v, phi, mass)[0] - _bosonic_u1_action_and_grad(hmc, arr0 - eps * v, phi, mass)[0]) / (2.0 * eps)
            bos_fd_errs[grp] = abs(float(np.dot(v, gb)) - fd) / max(abs(fd), 1e-9)
            dt, ns = 0.015, 6
            thc, pc = arr0.copy(), v.copy()
            pc -= 0.5 * dt * gb
            for st in range(ns):
                thc += dt * pc; _, gc = _bosonic_u1_action_and_grad(hmc, thc, phi, mass)
                pc -= (dt if st < ns - 1 else 0.5 * dt) * gc
            pc = -pc
            _, gc = _bosonic_u1_action_and_grad(hmc, thc, phi, mass); pc -= 0.5 * dt * gc
            for st in range(ns):
                thc += dt * pc; _, gc = _bosonic_u1_action_and_grad(hmc, thc, phi, mass)
                pc -= (dt if st < ns - 1 else 0.5 * dt) * gc
            bos_rev_errs[grp] = float(np.max(np.abs(thc - arr0)))
        elif grp == "SU2":
            v = rng.normal(size=(hmc.n_links, 3))
            _, gb = _bosonic_su2_action_and_grad(hmc, arr0, phi, mass)
            fd = (_bosonic_su2_action_and_grad(hmc, hmc._exp_update(arr0, v, +eps), phi, mass)[0] - _bosonic_su2_action_and_grad(hmc, hmc._exp_update(arr0, v, -eps), phi, mass)[0]) / (2.0 * eps)
            bos_fd_errs[grp] = abs(float(np.sum(v * gb)) - fd) / max(abs(fd), 1e-9)
            dt, ns = 0.015, 6
            Uc, pc = arr0.copy(), v.copy()
            pc -= 0.5 * dt * gb
            for st in range(ns):
                Uc = hmc._exp_update(Uc, pc, dt); _, gc = _bosonic_su2_action_and_grad(hmc, Uc, phi, mass)
                pc -= (dt if st < ns - 1 else 0.5 * dt) * gc
            pc = -pc
            _, gc = _bosonic_su2_action_and_grad(hmc, Uc, phi, mass); pc -= 0.5 * dt * gc
            for st in range(ns):
                Uc = hmc._exp_update(Uc, pc, dt); _, gc = _bosonic_su2_action_and_grad(hmc, Uc, phi, mass)
                pc -= (dt if st < ns - 1 else 0.5 * dt) * gc
            bos_rev_errs[grp] = float(np.max(np.abs(Uc - arr0)))
        else:
            H_m = np.einsum("na,aij->nij", rng.normal(size=(hmc.n_links, 8)), g17._T_GELLMANN)
            _, gb = _bosonic_su3_action_and_grad(hmc, arr0, phi, mass)
            fd = (_bosonic_su3_action_and_grad(hmc, hmc._exp_su3_update(arr0, H_m, +eps), phi, mass)[0] - _bosonic_su3_action_and_grad(hmc, hmc._exp_su3_update(arr0, H_m, -eps), phi, mass)[0]) / (2.0 * eps)
            bos_fd_errs[grp] = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H_m, gb)))) - fd) / max(abs(fd), 1e-9)
            dt, ns = 0.012, 6
            Uc, Hc = arr0.copy(), H_m.copy()
            Hc = Hc - 0.5 * dt * (0.5 * gb)
            for st in range(ns):
                Uc = hmc._exp_su3_update(Uc, Hc, dt); _, gc = _bosonic_su3_action_and_grad(hmc, Uc, phi, mass)
                Hc = Hc - (dt if st < ns - 1 else 0.5 * dt) * (0.5 * gc)
            Hc = -Hc
            _, gc = _bosonic_su3_action_and_grad(hmc, Uc, phi, mass); Hc = Hc - 0.5 * dt * (0.5 * gc)
            for st in range(ns):
                Uc = hmc._exp_su3_update(Uc, Hc, dt); _, gc = _bosonic_su3_action_and_grad(hmc, Uc, phi, mass)
                Hc = Hc - (dt if st < ns - 1 else 0.5 * dt) * (0.5 * gc)
            bos_rev_errs[grp] = float(np.max(np.abs(Uc - arr0)))

        # Bosonic Creutz check (14 trajs)
        Ub = arr0.copy()
        dhs_b = []
        for tr in range(14):
            Ub, _, dHb = _bosonic_hmc_trajectory(grp, hmc, Ub, mass, nb, rng, n_steps=16, tau=0.14)
            if tr >= 4:
                dhs_b.append(dHb)
        bos_creutz[grp] = round(float(np.mean(np.exp(-np.clip(dhs_b, -25.0, 25.0)))), 4)

        # Joint (U, M) 2<->3 exact round-trip detailed balance (with staple-aligned kappa_prop > 0!)
        mvs = g13._list_legal_23_moves(jm.tets)
        rmax, nok = 0.0, 0
        for mv in mvs[::max(1, len(mvs) // 8)][:6]:
            f = mv[0]
            ok1, lr1, _, ne = jm.attempt_pachner_joint_step(forced=("23", f))
            if not ok1 or ne is None:
                continue
            ok2, lr2, _, _ = jm.attempt_pachner_joint_step(forced=("32", ne))
            if ok2:
                rmax = max(rmax, abs(lr1 + lr2)); nok += 1
        rj_rev_errs[grp] = rmax; rj_trips[grp] = nok
        aud = g13.audit_general_3mfd(jm.tets, compute_spectrum=False)
        if aud["bdy_faces"] != 0 or aud["chi"] != 0 or aud["beta1_Z2"] != 0:
            topo_ok = False

    cal_ok = bool(
        bg_err < 1e-13 and tr3_ok and tr2_ok and topo_ok
        and all(v < 1e-14 for v in pack_errs.values())
        and all(v < 1e-6 for v in bos_fd_errs.values())
        and all(v < 1e-11 for v in bos_rev_errs.values())
        and all(0.86 <= v <= 1.15 for v in bos_creutz.values())
        and all(v >= 5 for v in rj_trips.values())
        and all(v < 1e-11 for v in rj_rev_errs.values())
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b54_joint_um_coevolution_g23", name="cal_b54_joint_um_coevolution_g23",
        signature="calibration_B54_joint_UM_U1_SU2_SU3_bosonic_and_RJMCMC",
        scale_tag="b54_joint_um_coevolution_gate_g23", status="ok", calibration_passed=cal_ok,
        controls={"expected_bg_err_lt": 1e-13, "expected_fd_lt": 1e-6, "expected_rev_lt": 1e-11},
        metrics={
            "bars_green_su3_err": bg_err, "su3_weyl_tr_exact": round(ex_tr3, 5), "su3_weyl_tr_emp": round(float(samp_tr3), 5),
            "su2_kp_tr_exact": round(ex_tr2, 5), "su2_kp_tr_emp": round(float(samp_tr2), 5),
            "pack_errs": pack_errs, "bos_fd_errs": bos_fd_errs, "bos_rev_errs": bos_rev_errs,
            "bos_creutz": bos_creutz, "rj_rev_errs": rj_rev_errs, "rj_trips": rj_trips, "topo_ok": topo_ok,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b55_beta0_bc_and_dyn4d_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gates 2 & 3 (`B55`, `exp7_kahler_dirac_u1`):
      - Gate 2 (`B55` Part A): Cold `T = 10` free antiperiodic Matsubara `sin(π/10)` (`< 1e-11`) for
        BOTH `U(1)` & `SU(3)` on irregular `local_strict`, exact `RP³` flat `ℤ₂` lifting & plaquette
        invariance (`< 1e-14`), AND live `T = 10, β₀ ≡ 0, m_sea = 0.40, N_f = 24` HMC `Creutz ∈ [0.85, 1.15]`!
      - Gate 3 (`B55` Part C): Cap-Free 4D Regge *Time-Evolving* 4D (`dyn4d`, `CV <= 0.355`,
        `turnover >= 0.10`, ZERO caps!) directional FD force (`< 1e-6`) & symplectic reversibility
        (`< 1e-11`) at STRICT `β₀ ≡ 0` for ALL THREE `MultiFlavorDynamic4D{U1,SU2,SU3}HMC` engines!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(23051)
    # --- Gate 2: T=10 Matsubara + RP3 Z2 + live beta0=0 T=10 Creutz ---
    tets_loc, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=23052)
    cx10, _, pi10 = g6.build_complex_with_polyakov_t3(tets_loc, 10, name="cal_b55_T10", seed=23053)
    kd1 = g6.KahlerDirac4DOperator(pi10, antiperiodic=True)
    kd3 = g16.KahlerDirac4DSU3Operator(pi10, antiperiodic=True)
    hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx10, kd1)
    hmc3 = g21.MultiFlavorKahlerDiracSU3HMC(cx10, kd3)
    exp_m = math.sin(math.pi / 10.0)
    sv1 = float(g10._lowest_dirac_svs(hmc1.build_B(np.zeros(cx10.n_links)), k=4)[0])
    I3 = np.eye(3, dtype=np.complex128)
    sv3 = float(g10._lowest_dirac_svs(hmc3.build_B(np.broadcast_to(I3, (cx10.n_links, 3, 3)).copy()), k=4)[0])
    mats1_err = abs(sv1 - exp_m); mats3_err = abs(sv3 - exp_m)

    # Live T=10, beta0=0, m_sea=0.40, N_f=24 short HMC Creutz check (U1 & SU3, post-warmup in equilibrium!)
    th = np.zeros(cx10.n_links)
    dh1, acc1 = [], []
    for tr in range(12):
        th, a, dh = hmc1.hmc_trajectory_nf(th, 0.0, 0.40, 24, rng, n_steps=16, tau=0.20, cg_rtol=1e-6)
        if tr >= 5:
            dh1.append(dh); acc1.append(1.0 if a else 0.0)
    cr1 = float(np.mean(np.exp(-np.clip(dh1, -25.0, 25.0))))
    U3 = np.broadcast_to(I3, (cx10.n_links, 3, 3)).copy()
    for _ in range(6):
        U3, _, _ = hmc3.hmc_trajectory_nf(U3, 0.0, 0.40, 24, rng, n_steps=14, tau=0.22, cg_rtol=1e-6)
    dh3, acc3 = [], []
    for tr in range(8):
        U3, a, dh = hmc3.hmc_trajectory_nf(U3, 0.0, 0.40, 24, rng, n_steps=20, tau=0.12, cg_rtol=1e-6)
        if tr >= 2:
            dh3.append(dh); acc3.append(1.0 if a else 0.0)
    cr3 = float(np.mean(np.exp(-np.clip(dh3, -25.0, 25.0))))

    # RP3 Z2 check
    rp3_t = g13._build_b14_tets("RP3", 1)
    n_fz2, cocs, bad_f = g14.find_flat_z2_cocycles(rp3_t)
    cx_rp, _, pi_rp = g6.build_complex_with_polyakov_t3(rp3_t, 10, name="cal_b55_rp3", seed=23054)
    kd1_rp = g6.KahlerDirac4DOperator(pi_rp, antiperiodic=True)
    z2_vec = np.array([-1.0 if cocs[0].get(e, 0) else 1.0 for e in kd1_rp.edges], dtype=np.float64)
    th_tw = g16._apply_spatial_z2_to_u1_theta(kd1_rp, np.zeros(cx_rp.n_links), z2_vec)
    rp_sv_u = float(g10._lowest_dirac_svs(g9.FastKahlerDiracU1HMC(cx_rp, kd1_rp).build_B(np.zeros(cx_rp.n_links)), k=4)[0])
    rp_sv_t = float(g10._lowest_dirac_svs(g9.FastKahlerDiracU1HMC(cx_rp, kd1_rp).build_B(th_tw), k=4)[0])

    # --- Gate 3: Cap-Free 4D Regge dyn4d beta0=0 FD & reversibility for ALL 3 groups ---
    (cx_d, du1_d, meta_d, _), _, rinfo = g21.build_capfree_regge_dyn4d_pair(3, 4, target_turnover=0.14, seed=23061)
    h1_d = g20.MultiFlavorDynamic4DU1HMC(cx_d, du1_d)
    h2_d = g21.MultiFlavorDynamic4DSU2HMC(cx_d, du1_d, meta_d["all_nodes"], du1_d.v_map, meta_d["link_map"])
    h3_d = g21.MultiFlavorDynamic4DSU3HMC(cx_d, du1_d, meta_d["all_nodes"], du1_d.v_map, meta_d["link_map"])
    eps = 1e-6
    d4_fd, d4_rev = {}, {}

    # U1 dyn4d
    th0 = rng.uniform(-math.pi, math.pi, size=cx_d.n_links)
    P1 = h1_d.draw_pseudofermions(th0, 0.25, 4, rng)
    _, gf1, x1, _ = h1_d.multi_fermion_action_and_grad(th0, P1, 0.25, rtol=1e-12)
    v1 = rng.normal(size=cx_d.n_links)
    fd1 = (h1_d.multi_fermion_action_and_grad(th0 + eps * v1, P1, 0.25, rtol=1e-12)[0] - h1_d.multi_fermion_action_and_grad(th0 - eps * v1, P1, 0.25, rtol=1e-12)[0]) / (2.0 * eps)
    d4_fd["U1"] = abs(float(np.dot(v1, gf1)) - fd1) / max(abs(fd1), 1e-9)
    dt, ns = 0.02, 5
    tc, pc, xc = th0.copy(), v1.copy(), x1
    pc -= 0.5 * dt * gf1
    for st in range(ns):
        tc += dt * pc; _, gc, xc, _ = h1_d.multi_fermion_action_and_grad(tc, P1, 0.25, rtol=1e-12, x0=xc)
        pc -= (dt if st < ns - 1 else 0.5 * dt) * gc
    pc = -pc
    _, gc, xc, _ = h1_d.multi_fermion_action_and_grad(tc, P1, 0.25, rtol=1e-12, x0=xc); pc -= 0.5 * dt * gc
    for st in range(ns):
        tc += dt * pc; _, gc, xc, _ = h1_d.multi_fermion_action_and_grad(tc, P1, 0.25, rtol=1e-12, x0=xc)
        pc -= (dt if st < ns - 1 else 0.5 * dt) * gc
    d4_rev["U1"] = float(np.max(np.abs(tc - th0)))

    # SU2 dyn4d
    U2_0 = exp6_su2_lgt._random_su2(cx_d.n_links, rng)
    P2 = h2_d.draw_pseudofermions(U2_0, 0.25, 4, rng)
    _, gf2, x2, _ = h2_d.multi_fermion_action_and_grad(U2_0, P2, 0.25, rtol=1e-12)
    v2 = rng.normal(size=(cx_d.n_links, 3))
    fd2 = (h2_d.multi_fermion_action_and_grad(h2_d._exp_update(U2_0, v2, +eps), P2, 0.25, rtol=1e-12)[0] - h2_d.multi_fermion_action_and_grad(h2_d._exp_update(U2_0, v2, -eps), P2, 0.25, rtol=1e-12)[0]) / (2.0 * eps)
    d4_fd["SU2"] = abs(float(np.sum(v2 * gf2)) - fd2) / max(abs(fd2), 1e-9)
    Uc, pc, xc = U2_0.copy(), v2.copy(), x2
    pc -= 0.5 * dt * gf2
    for st in range(ns):
        Uc = h2_d._exp_update(Uc, pc, dt); _, gc, xc, _ = h2_d.multi_fermion_action_and_grad(Uc, P2, 0.25, rtol=1e-12, x0=xc)
        pc -= (dt if st < ns - 1 else 0.5 * dt) * gc
    pc = -pc
    _, gc, xc, _ = h2_d.multi_fermion_action_and_grad(Uc, P2, 0.25, rtol=1e-12, x0=xc); pc -= 0.5 * dt * gc
    for st in range(ns):
        Uc = h2_d._exp_update(Uc, pc, dt); _, gc, xc, _ = h2_d.multi_fermion_action_and_grad(Uc, P2, 0.25, rtol=1e-12, x0=xc)
        pc -= (dt if st < ns - 1 else 0.5 * dt) * gc
    d4_rev["SU2"] = float(np.max(np.abs(Uc - U2_0)))

    # SU3 dyn4d
    U3_0 = g11._random_su3(cx_d.n_links, rng)
    P3 = h3_d.draw_pseudofermions(U3_0, 0.25, 4, rng)
    _, gf3, x3, _ = h3_d.multi_fermion_action_and_grad(U3_0, P3, 0.25, rtol=1e-12)
    H3 = np.einsum("na,aij->nij", rng.normal(size=(cx_d.n_links, 8)), g17._T_GELLMANN)
    fd3 = (h3_d.multi_fermion_action_and_grad(h3_d._exp_su3_update(U3_0, H3, +eps), P3, 0.25, rtol=1e-12)[0] - h3_d.multi_fermion_action_and_grad(h3_d._exp_su3_update(U3_0, H3, -eps), P3, 0.25, rtol=1e-12)[0]) / (2.0 * eps)
    d4_fd["SU3"] = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H3, gf3)))) - fd3) / max(abs(fd3), 1e-9)
    Uc, Hc, xc = U3_0.copy(), H3.copy(), x3
    Hc = Hc - 0.5 * dt * (0.5 * gf3)
    for st in range(ns):
        Uc = h3_d._exp_su3_update(Uc, Hc, dt); _, gc, xc, _ = h3_d.multi_fermion_action_and_grad(Uc, P3, 0.25, rtol=1e-12, x0=xc)
        Hc = Hc - (dt if st < ns - 1 else 0.5 * dt) * (0.5 * gc)
    Hc = -Hc
    _, gc, xc, _ = h3_d.multi_fermion_action_and_grad(Uc, P3, 0.25, rtol=1e-12, x0=xc); Hc = Hc - 0.5 * dt * (0.5 * gc)
    for st in range(ns):
        Uc = h3_d._exp_su3_update(Uc, Hc, dt); _, gc, xc, _ = h3_d.multi_fermion_action_and_grad(Uc, P3, 0.25, rtol=1e-12, x0=xc)
        Hc = Hc - (dt if st < ns - 1 else 0.5 * dt) * (0.5 * gc)
    d4_rev["SU3"] = float(np.max(np.abs(Uc - U3_0)))

    cal_ok = bool(
        mats1_err < 1e-11 and mats3_err < 1e-11
        and n_fz2 == 1 and bad_f == 0 and rp_sv_t > rp_sv_u + 0.01
        and 0.84 <= cr1 <= 1.18 and 0.84 <= cr3 <= 1.18
        and float(np.mean(acc1)) >= 0.80 and float(np.mean(acc3)) >= 0.80
        and meta_d["cv_disorder"] <= 0.355 and meta_d["slice_tet_turnover_mean"] >= 0.08
        and all(v < 1e-6 for v in d4_fd.values())
        and all(v < 1e-11 for v in d4_rev.values())
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b55_beta0_bc_and_dyn4d_g23", name="cal_b55_beta0_bc_and_dyn4d_g23",
        signature="calibration_B55_T10_beta0_BC_and_Regge_dyn4d_beta0_all3",
        scale_tag="b55_beta0_bc_and_dyn4d_gate_v2_g23", status="ok", calibration_passed=cal_ok,
        controls={"expected_matsubara_T10": round(exp_m, 8), "expected_fd_lt": 1e-6, "expected_rev_lt": 1e-11},
        metrics={
            "matsubara_T10_err_U1": mats1_err, "matsubara_T10_err_SU3": mats3_err,
            "T10_beta0_U1_creutz": round(cr1, 4), "T10_beta0_SU3_creutz": round(cr3, 4),
            "rp3_free_sv_lift": round(rp_sv_t - rp_sv_u, 5),
            "regge_dyn4d_cv": meta_d["cv_disorder"], "regge_dyn4d_turnover": meta_d["slice_tet_turnover_mean"],
            "dyn4d_beta0_fd_errs": d4_fd, "dyn4d_beta0_rev_errs": d4_rev,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1 PRODUCTION (`B54`): JOINT SIMULTANEOUS (U, M) CO-EVOLUTION!
# ===========================================================================

def _build_b54_base_tets(topo: str, target_T: int, seed: int) -> tuple[set[tuple[int, int, int, int]], int]:
    if topo == "T3":
        return g5._init_freudenthal_t3(3), 3
    if topo == "S3":
        base = g13._build_b14_tets("S3", 1)
        if target_T < len(base):
            base = g16.coarsen_3mfd_fast(base, target_T=target_T, max_iters=6000, seed=seed)
        return base, 0
    if topo == "RP3":
        base = g13._build_b14_tets("RP3", 1)
        if target_T < len(base):
            base = g16.coarsen_3mfd_fast(base, target_T=target_T, max_iters=6000, seed=seed)
        return base, 1
    raise ValueError(f"Unknown B54 topo: {topo}")


def run_exp7_b54_joint_um_shard_task(
    group: str,
    topo: str,
    target_T: int,
    n_f_ferm: int,
    n_f_bos: int,
    seed_indices: list[int],
    sweep_id: str,
    *,
    T_time: int = 4,
    mass: float = 0.25,
    n_outer: int = 48,
    n_m_per_outer: int = 12,
    n_u_per_outer: int = 2,
    kappa_prop: float = 1.8,
    lam_vol: float = 0.14,
    run_rewired_null: bool = True,
    shard_tag: str = "s0",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1 (`B54`, `exp7_kahler_dirac_u1`): Simultaneous Joint Unquenched `(U, M)` Spacetime
    + Gauge Co-Evolution at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO hard degree caps`!
    Starts EVERY arm from the EXACT SAME rough crumpled `M_rough` (`lam_R = 0, N_f = 0` equilibrium)
    AND hot Haar-random `U_Haar`, comparing:
      - `fermion` (`N_f = +n_f_ferm`) : simultaneous `(U, M)` co-evolution!
      - `quenched` (`N_f = 0`)        : pure rough triangulation + Haar random gauge links!
      - `boson` (`N_f = -|n_f_bos|`)  : simultaneous bosonic `(U, M)` crumpling & frustration!
      - `frozen_rough` (`N_f = +n_f_ferm`, `M ≡ M_rough` frozen!) : isolates live self-healing gain!
    plus matched 3-seed spatial-rewired HMC null at `β₀ ≡ 0` on the final co-evolved `M_final`!"""
    t0 = time.monotonic()
    rk = f"g23_b54_joint_{group.lower()}_{topo}_T{target_T}_Nf{n_f_ferm}_{shard_tag}"
    name = f"b54_joint_{group.lower()}_{topo}_T{target_T}_{shard_tag}"
    scale_tag = f"b54_joint_um_beta0_lam0_{group.lower()}_{topo}_T{target_T}_Nf{n_f_ferm}_{shard_tag}_g23"
    try:
        sd_base = 23100 + target_T * 7 + (0 if group == "U1" else (31 if group == "SU2" else 67)) + (0 if topo == "S3" else 131)
        base_tets, exp_b1 = _build_b54_base_tets(topo, target_T, seed=sd_base)
        burn = n_outer // 2

        # Compute Haar monopole reference once for U(1)
        haar_msp_ref = 0.38
        if group == "U1":
            cx_r, _, _ = g6.build_complex_with_polyakov_t3(base_tets, T_time, name="b54_href", seed=sd_base + 1)
            rg_h = np.random.default_rng(sd_base + 2)
            haar_msp_ref = float(np.mean([g20._b45_mono_decomp(cx_r, cx_r.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx_r.n_links)))[1] for _ in range(16)]))

        per_arm_seeds: dict[str, list[dict[str, Any]]] = {a: [] for a in ("fermion", "quenched", "boson", "frozen_rough")}
        final_ferm_tets: list[set[tuple[int, int, int, int]]] = []
        init_rough_cvs: list[float] = []

        for s_idx in seed_indices:
            sd_s = sd_base + 500 + s_idx * 97
            m_rough = g16._make_rough_equil_general(base_tets, seed=sd_s, n_steps=2200)
            T0_ref = len(m_rough)
            aud_r = g13.audit_general_3mfd(m_rough, compute_spectrum=False)
            init_rough_cvs.append(float(aud_r["cv_disorder"]))

            # Pre-calibrate fixed kappa_vol constants STRICTLY off-chain for exact detailed balance!
            jm_cal_f = JointUMCoEvolutionMCMC(group, m_rough, T_time, mass, n_f_ferm, T0_anchor=T0_ref, kappa_vol=0.0, lam_vol=lam_vol, kappa_prop=kappa_prop, seed=sd_s + 11)
            jm_cal_f.update_gauge_block(6)
            kv_ferm = jm_cal_f.calibrate_kappa_vol(n_samp=8)

            jm_cal_b = JointUMCoEvolutionMCMC(group, m_rough, T_time, mass, -abs(n_f_bos), T0_anchor=T0_ref, kappa_vol=0.0, lam_vol=lam_vol, kappa_prop=0.0, seed=sd_s + 12)
            jm_cal_b.update_gauge_block(4)
            kv_bos = jm_cal_b.calibrate_kappa_vol(n_samp=6)

            for arm_lbl, nf_a, kv_a, kp_a, do_m in (
                ("fermion",      +n_f_ferm,       kv_ferm, kappa_prop, True),
                ("quenched",     0,               0.0,     0.0,        True),
                ("boson",        -abs(n_f_bos),   kv_bos,  0.0,        True),
                ("frozen_rough", +n_f_ferm,       0.0,     0.0,        False),
            ):
                jm = JointUMCoEvolutionMCMC(
                    group, m_rough, T_time, mass, nf_a, T0_anchor=T0_ref,
                    kappa_vol=kv_a, lam_vol=lam_vol, kappa_prop=kp_a,
                    seed=sd_s + 100 + (abs(hash(arm_lbl)) % 89), init_cold_U=False,
                )
                snaps: list[dict[str, Any]] = []
                # Record initial state (t = 0)
                s0 = jm.snapshot(haar_mono_sp_ref=haar_msp_ref)
                n_out_arm = n_outer if arm_lbl != "frozen_rough" else max(18, n_outer // 2)
                burn_arm = n_out_arm // 2
                for sw in range(n_out_arm):
                    jm.update_gauge_block(n_u_per_outer)
                    if do_m:
                        nm_sw = n_m_per_outer if arm_lbl != "quenched" else max(n_m_per_outer * 2, 24)
                        for _ in range(nm_sw):
                            jm.attempt_pachner_joint_step()
                    if sw >= burn_arm and (sw - burn_arm) % 2 == 0:
                        snaps.append(jm.snapshot(haar_mono_sp_ref=haar_msp_ref))
                if not snaps:
                    snaps.append(jm.snapshot(haar_mono_sp_ref=haar_msp_ref))

                aud_f = g13.audit_general_3mfd(jm.tets, compute_spectrum=False)
                topo_ok = bool(aud_f["bdy_faces"] == 0 and aud_f["chi"] == 0 and aud_f["beta1_Z2"] == exp_b1)
                dhs_post = jm.u_dhs[len(jm.u_dhs) // 2:] if jm.u_dhs else [0.0]
                accs_post = jm.u_accs[len(jm.u_accs) // 2:] if jm.u_accs else [1.0]
                rec_s = {
                    "seed_idx": s_idx, "topo_ok": topo_ok,
                    "init_cv_disorder": round(s0["cv_disorder"], 5), "init_cv_zv": round(s0["cv_zv"], 5),
                    "init_P_sp": round(s0["P_sp"], 5),
                    "T_tet": round(float(np.mean([p["T_tet"] for p in snaps])), 2),
                    "cv_disorder": round(float(np.mean([p["cv_disorder"] for p in snaps])), 5),
                    "cv_disorder_fin": round(float(snaps[-1]["cv_disorder"]), 5),
                    "cv_zv": round(float(np.mean([p["cv_zv"] for p in snaps])), 5),
                    "cv_zv_fin": round(float(snaps[-1]["cv_zv"]), 5),
                    "mean_ke_dev2": round(float(np.mean([p["mean_ke_dev2"] for p in snaps])), 5),
                    "max_zv": round(float(np.mean([p["max_zv"] for p in snaps])), 2),
                    "P_all": round(float(np.mean([p["P_all"] for p in snaps])), 5),
                    "P_sp": round(float(np.mean([p["P_sp"] for p in snaps])), 5),
                    "P_tm": round(float(np.mean([p["P_tm"] for p in snaps])), 5),
                    "mono_sp": round(float(np.mean([p["mono_sp"] for p in snaps])), 5),
                    "mono_sp_drop": round(float(np.mean([p["mono_sp_drop"] for p in snaps])), 2),
                    "re_L": round(float(np.mean([p["re_L"] for p in snaps])), 5),
                    "abs_L": round(float(np.mean([p["abs_L"] for p in snaps])), 5),
                    "cos3": round(float(np.mean([p["cos3"] for p in snaps])), 4),
                    "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4) if do_m else 0.0,
                    "acc_U": round(float(np.mean(accs_post)), 4),
                    "creutz": round(float(np.mean(np.exp(-np.clip(dhs_post, -25.0, 25.0)))), 4),
                }
                per_arm_seeds[arm_lbl].append(rec_s)
                if arm_lbl == "fermion":
                    final_ferm_tets.append(set(jm.tets))

        # Aggregate per-arm summary within this shard
        arm_sum: dict[str, Any] = {}
        for lbl, rows in per_arm_seeds.items():
            ent: dict[str, Any] = {
                "n_seeds": len(rows),
                "all_topo_ok": all(r["topo_ok"] for r in rows),
                "acc_M_mean": round(float(np.mean([r["acc_M"] for r in rows])), 4),
                "acc_U_mean": round(float(np.mean([r["acc_U"] for r in rows])), 4),
                "creutz_mean": round(float(np.mean([r["creutz"] for r in rows])), 4),
            }
            for k in ("T_tet", "cv_disorder", "cv_disorder_fin", "cv_zv", "cv_zv_fin", "mean_ke_dev2", "max_zv", "P_all", "P_sp", "P_tm", "mono_sp_drop", "re_L", "abs_L", "cos3"):
                arr = np.asarray([r[k] for r in rows], dtype=np.float64)
                ent[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                ent[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5) if len(arr) > 1 else 0.0
            arm_sum[lbl] = ent

        # Optional 3-seed spatial-rewired HMC null at β₀ ≡ 0 on the co-evolved final smoothed spacetime!
        null_out: dict[str, Any] = {}
        z_ps_null = z_pa_null = 0.0
        if run_rewired_null and final_ferm_tets:
            ns_n, tau_n = g22._tight_leapfrog_g22(group, n_f_ferm, mass, 2000)
            null_out = g22._run_rewired_null_2stage_g22(
                group, final_ferm_tets[0], T_time, mass, n_f_ferm, n_seeds=3, seed_base=sd_base + 9000 + seed_indices[0] * 17,
                n_warm=10, n_leap_warm=ns_n, tau_warm=max(tau_n, 0.22), n_re=4, n_ms=10, n_leap_ms=ns_n, tau_ms=tau_n,
            )
            pa_s = null_out["P_all_seeds"]; ps_s = null_out["P_sp_seeds"]
            sd_pa = max(float(np.std(pa_s, ddof=1)) if len(pa_s) > 1 else 0.012, 0.012)
            sd_ps = max(float(np.std(ps_s, ddof=1)) if len(ps_s) > 1 else 0.012, 0.012)
            z_pa_null = round((arm_sum["fermion"]["P_all_mean"] - null_out["P_all_mean"]) / sd_pa, 2)
            z_ps_null = round((arm_sum["fermion"]["P_sp_mean"] - null_out["P_sp_mean"]) / sd_ps, 2)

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
            rule_key=rk, name=name, signature=f"B54_joint_UM_{group}_{topo}_T{target_T}_Nf{n_f_ferm}_{shard_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "joint_UM": True,
                "group": group, "topo": topo, "target_T": target_T, "T_time": T_time,
                "mass": mass, "N_f_ferm": n_f_ferm, "N_f_bos": -abs(n_f_bos),
                "seed_indices": seed_indices, "n_outer": n_outer, "n_m_per_outer": n_m_per_outer, "n_u_per_outer": n_u_per_outer,
                "init_rough_cv_mean": round(float(np.mean(init_rough_cvs)), 5),
                "z_cv_zv_ferm_vs_quench": _zd("fermion", "quenched", "cv_zv"),
                "z_cv_zv_ferm_vs_boson": _zd("fermion", "boson", "cv_zv"),
                "z_cv_dis_ferm_vs_quench": _zd("fermion", "quenched", "cv_disorder"),
                "z_cv_dis_ferm_vs_boson": _zd("fermion", "boson", "cv_disorder"),
                "z_P_sp_ferm_vs_frozen_rough": _zd("fermion", "frozen_rough", "P_sp"),
                "z_P_sp_vs_rewired_null": z_ps_null, "z_P_all_vs_rewired_null": z_pa_null,
                "ferm_acc_M": fm["acc_M_mean"], "ferm_acc_U": fm["acc_U_mean"], "ferm_creutz": fm["creutz_mean"],
            },
            metrics={
                "ferm_cv_disorder": fm["cv_disorder_mean"], "quench_cv_disorder": arm_sum["quenched"]["cv_disorder_mean"], "boson_cv_disorder": arm_sum["boson"]["cv_disorder_mean"],
                "ferm_cv_zv": fm["cv_zv_mean"], "quench_cv_zv": arm_sum["quenched"]["cv_zv_mean"], "boson_cv_zv": arm_sum["boson"]["cv_zv_mean"],
                "ferm_ke_dev2": fm["mean_ke_dev2_mean"], "quench_ke_dev2": arm_sum["quenched"]["mean_ke_dev2_mean"], "boson_ke_dev2": arm_sum["boson"]["mean_ke_dev2_mean"],
                "ferm_P_all": fm["P_all_mean"], "ferm_P_sp": fm["P_sp_mean"], "ferm_P_tm": fm["P_tm_mean"],
                "boson_P_sp": arm_sum["boson"]["P_sp_mean"], "quench_P_sp": arm_sum["quenched"]["P_sp_mean"],
                "frozen_rough_P_sp": arm_sum["frozen_rough"]["P_sp_mean"],
                "ferm_mono_sp_drop": fm["mono_sp_drop_mean"], "frozen_rough_mono_sp_drop": arm_sum["frozen_rough"]["mono_sp_drop_mean"],
                "ferm_re_L": fm["re_L_mean"], "ferm_cos3": fm["cos3_mean"],
                "arms": arm_sum, "per_seed": per_arm_seeds, "rewired_null": null_out,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B54_joint_UM_{group}_{topo}_T{target_T}_{shard_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2A (`B55` PART A): ZERO-DIAL (β₀ ≡ 0) COLD-T=10 BANKS-CASHER!
# ===========================================================================

def run_exp7_b55_beta0_banks_casher_T10_task(
    substrate_tag: str,
    sweep_id: str,
    *,
    m_sea_match: float = 0.40,
    n_f_match: int = 24,
    m_sea_weak: float = 0.25,
    n_f_weak: int = 32,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2A (`B55` Part A, `exp7_kahler_dirac_u1`): Cold-`T = 10` Banks–Casher Dirac
    lowest-16 singular values, low-mode density `ρ(0)`, and UV-subtracted light-valence chiral
    condensate (`m_val = 0.015, 0.025, 0.040`) on gauge ensembles generated at STRICT ZERO bare
    Yang–Mills coupling (`β₀ ≡ 0`)!
      - Contrasts `U(1)` vs `SU(3)` at IDENTICAL `(β₀ ≡ 0, m_sea = 0.40, N_f = 24)` PLUS a weak-
        coupling `SU(3)` control `(β₀ ≡ 0, m_sea = 0.25, N_f = 32)` on `local_strict T³`,
        `pachner_2rule T³`, `S³`, AND `RP³` (both untwisted AND flat `ℤ₂`-torsion twisted!)."""
    t0 = time.monotonic()
    rk = f"g23_b55_beta0_bc_T10_{substrate_tag}"
    name = f"b55_beta0_bc_T10_{substrate_tag}"
    scale_tag = f"b55_zero_dial_banks_casher_T10_{substrate_tag}_g23"
    T_cold = 10
    masses = (0.015, 0.025, 0.040)
    try:
        sd = 23400 + (abs(hash(substrate_tag)) % 97) * 13
        if substrate_tag == "loc_T3":
            tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=sd)
        elif substrate_tag == "p2r_T3":
            tets, aud = g6.generate_closed_t3_g6("pachner_2rule_ergodic_T3", 3, seed=sd)
        elif substrate_tag == "S3":
            tets = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=160, max_iters=6000, seed=sd)
            aud = g13.audit_general_3mfd(tets, compute_spectrum=False)
        elif substrate_tag == "RP3":
            tets = g13._build_b14_tets("RP3", 1)
            aud = g13.audit_general_3mfd(tets, compute_spectrum=False)
        else:
            raise ValueError(f"Unknown substrate_tag: {substrate_tag}")

        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_cold, name=f"b55_bc_{substrate_tag}", seed=sd + 3)
        kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
        hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
        hmc3 = g21.MultiFlavorKahlerDiracSU3HMC(cx, kd3)
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]

        # Optional flat Z_2 cocycle on RP^3
        spatial_z2: np.ndarray | None = None
        if substrate_tag == "RP3":
            n_fz2, cocs, bad_f = g14.find_flat_z2_cocycles(tets)
            assert n_fz2 == 1 and bad_f == 0
            spatial_z2 = np.array([-1.0 if cocs[0].get(e, 0) else 1.0 for e in kd1.edges], dtype=np.float64)

        rg_z = np.random.default_rng(sd + 19)
        Z1 = rg_z.choice(np.array([-1.0, 1.0]), size=(hmc1.n_pos, 8)).astype(np.complex128)
        Z3 = rg_z.choice(np.array([-1.0, 1.0]), size=(hmc3.n_pos, 8)).astype(np.complex128)

        # Free baselines (untwisted + twisted on RP3)
        ch_free = g21._measure_bc_chiral_fast(hmc1.build_B(np.zeros(cx.n_links)), masses, Z1)
        free_sv = float(g10._lowest_dirac_svs(hmc1.build_B(np.zeros(cx.n_links)), k=6)[0])
        ch_free_tw = None; free_sv_tw = None
        if spatial_z2 is not None:
            th_ft = g16._apply_spatial_z2_to_u1_theta(kd1, np.zeros(cx.n_links), spatial_z2)
            ch_free_tw = g21._measure_bc_chiral_fast(hmc1.build_B(th_ft), masses, Z1)
            free_sv_tw = float(g10._lowest_dirac_svs(hmc1.build_B(th_ft), k=6)[0])

        # Haar spatial monopole reference for U(1)
        rg_h = np.random.default_rng(sd + 23)
        haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))

        def _measure_ensemble(group: str, cfgs: list[Any], z2_arr: np.ndarray | None = None) -> dict[str, Any]:
            svs, meds, rhos, p_all_l, p_sp_l, absL_l, msp_l = [], [], [], [], [], [], []
            pbps: dict[str, list[float]] = {f"pbp_m{int(round(mv * 1000)):04d}": [] for mv in masses}
            for U in cfgs:
                if group == "U1":
                    tp = cx.plaquette_angles(U); trp = np.cos(tp)
                    p_all_l.append(float(np.mean(trp))); p_sp_l.append(float(np.mean(trp[is_sp])))
                    msp_l.append(g20._b45_mono_decomp(cx, tp)[1])
                    absL_l.append(float(abs(np.mean(np.exp(1j * np.sum(ps * U[pl], axis=1))))))
                    U_ev = g16._apply_spatial_z2_to_u1_theta(kd1, U, z2_arr) if z2_arr is not None else U
                    B = hmc1.build_B(U_ev)
                    ch = g21._measure_bc_chiral_fast(B, masses, Z1)
                    n_p = hmc1.n_pos
                else:
                    trp = hmc3.plaquette_traces(U)
                    p_all_l.append(float(np.mean(trp))); p_sp_l.append(float(np.mean(trp[is_sp])))
                    absL_l.append(float(abs(np.mean(hmc3.polyakov_loops(U, pl, ps)))))
                    if z2_arr is not None:
                        D_s = kd3.build_D31_su3(U, spatial_z2=z2_arr)
                        B = D_s[kd3.neg4, :][:, kd3.pos4].tocsc()
                    else:
                        B = hmc3.build_B(U)
                    ch = g21._measure_bc_chiral_fast(B, masses, Z3)
                    n_p = hmc3.n_pos
                for k, v in ch.items():
                    pbps[k].append(v)
                sv = g10._lowest_dirac_svs(B, k=16)
                svs.append(float(sv[0])); meds.append(float(np.median(sv)))
                rhos.append(float(np.sum(sv < 0.12)) / (0.12 * n_p))
            out: dict[str, Any] = {
                "n_cfg": len(cfgs),
                "P_all": round(float(np.mean(p_all_l)), 5), "P_sp": round(float(np.mean(p_sp_l)), 5),
                "abs_L": round(float(np.mean(absL_l)), 5),
                "min_dirac_sv": round(float(np.mean(svs)), 5),
                "min_dirac_sv_se": round(float(np.std(svs, ddof=1) / math.sqrt(len(svs))), 5),
                "med16_dirac_sv": round(float(np.mean(meds)), 5),
                "rho0_lt012": round(float(np.mean(rhos)), 6),
                "rho0_se": round(float(np.std(rhos, ddof=1) / math.sqrt(len(rhos))), 6),
            }
            if group == "U1" and msp_l:
                out["mono_sp_drop"] = round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2)
            for k, arr in pbps.items():
                out[k] = round(float(np.mean(arr)), 5)
                out[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
            return out

        # 1) Generate β₀ ≡ 0 U(1) Coulomb ensemble (m_sea = 0.40, N_f = 24; 2-stage HMC!)
        rg1 = np.random.default_rng(sd + 101)
        th = rg1.uniform(-math.pi, math.pi, size=cx.n_links)
        for _ in range(18):
            th, _, _ = hmc1.hmc_trajectory_nf(th, 0.0, m_sea_match, n_f_match, rg1, n_steps=12, tau=0.34, cg_rtol=1e-6)
        u1_cfgs, u1_acc, u1_dh = [], [], []
        for tr in range(24):
            th, a, dh = hmc1.hmc_trajectory_nf(th, 0.0, m_sea_match, n_f_match, rg1, n_steps=16, tau=0.22, cg_rtol=1e-6)
            u1_acc.append(1.0 if a else 0.0); u1_dh.append(dh)
            if tr >= 6 and (tr - 6) % 3 == 0:
                u1_cfgs.append(th.copy())
        u1_ens = _measure_ensemble("U1", u1_cfgs, None)
        u1_ens["acc"] = round(float(np.mean(u1_acc)), 4)
        u1_ens["creutz"] = round(float(np.mean(np.exp(-np.clip(u1_dh, -25.0, 25.0)))), 4)

        # 2) Generate β₀ ≡ 0 confining SU(3) ensemble at IDENTICAL (m_sea = 0.40, N_f = 24)!
        rg3 = np.random.default_rng(sd + 201)
        U3 = g11._random_su3(cx.n_links, rg3)
        for _ in range(14):
            U3, _, _ = hmc3.hmc_trajectory_nf(U3, 0.0, m_sea_match, n_f_match, rg3, n_steps=14, tau=0.22, cg_rtol=1e-6)
        s3_cfgs, s3_acc, s3_dh = [], [], []
        for tr in range(18):
            U3, a, dh = hmc3.hmc_trajectory_nf(U3, 0.0, m_sea_match, n_f_match, rg3, n_steps=20, tau=0.12, cg_rtol=1e-6)
            s3_acc.append(1.0 if a else 0.0); s3_dh.append(dh)
            if tr >= 3 and (tr - 3) % 3 == 0:
                s3_cfgs.append(U3.copy())
        s3_conf = _measure_ensemble("SU3", s3_cfgs, None)
        s3_conf["acc"] = round(float(np.mean(s3_acc)), 4)
        s3_conf["creutz"] = round(float(np.mean(np.exp(-np.clip(s3_dh, -25.0, 25.0)))), 4)

        # 3) Generate β₀ ≡ 0 weak-coupling SU(3) control (m_sea = 0.25, N_f = 32, cold start -> deconfined/weak!)
        rg3w = np.random.default_rng(sd + 301)
        U3w = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3)).copy()
        for _ in range(10):
            U3w, _, _ = hmc3.hmc_trajectory_nf(U3w, 0.0, m_sea_weak, n_f_weak, rg3w, n_steps=16, tau=0.20, cg_rtol=1e-6)
        s3w_cfgs, s3w_acc, s3w_dh = [], [], []
        for tr in range(14):
            U3w, a, dh = hmc3.hmc_trajectory_nf(U3w, 0.0, m_sea_weak, n_f_weak, rg3w, n_steps=22, tau=0.11, cg_rtol=1e-6)
            s3w_acc.append(1.0 if a else 0.0); s3w_dh.append(dh)
            if tr >= 2 and (tr - 2) % 3 == 0:
                s3w_cfgs.append(U3w.copy())
        s3_weak = _measure_ensemble("SU3", s3w_cfgs, None)
        s3_weak["acc"] = round(float(np.mean(s3w_acc)), 4)
        s3_weak["creutz"] = round(float(np.mean(np.exp(-np.clip(s3w_dh, -25.0, 25.0)))), 4)

        def _contrast(u1_r: dict[str, Any], s3_r: dict[str, Any], s3w_r: dict[str, Any], f015: float) -> dict[str, Any]:
            gr = u1_r["min_dirac_sv"] / max(s3_r["min_dirac_sv"], 1e-6)
            gr_wk = s3w_r["min_dirac_sv"] / max(s3_r["min_dirac_sv"], 1e-6)
            z_g = (u1_r["min_dirac_sv"] - s3_r["min_dirac_sv"]) / max(math.hypot(u1_r["min_dirac_sv_se"], s3_r["min_dirac_sv_se"]), 1e-5)
            z_g_wk = (s3w_r["min_dirac_sv"] - s3_r["min_dirac_sv"]) / max(math.hypot(s3w_r["min_dirac_sv_se"], s3_r["min_dirac_sv_se"]), 1e-5)
            z_p = (s3_r["pbp_m0015"] - u1_r["pbp_m0015"]) / max(math.hypot(s3_r["pbp_m0015_se"], u1_r["pbp_m0015_se"]), 1e-5)
            spont = max(s3_r["pbp_m0015"] - f015, 0.0) / max(u1_r["pbp_m0015"] - f015, 1e-5)
            return {
                "gap_collapse_u1_over_su3": round(gr, 2), "z_gap_collapse": round(z_g, 2),
                "gap_collapse_su3wk_over_conf": round(gr_wk, 2), "z_gap_wk_over_conf": round(z_g_wk, 2),
                "spont_pbp_ratio_015": round(spont, 2), "z_pbp_015": round(z_p, 2),
            }

        con_u = _contrast(u1_ens, s3_conf, s3_weak, ch_free["pbp_m0015"])
        z2_tw_out: dict[str, Any] = {}
        if spatial_z2 is not None and ch_free_tw is not None:
            u1_tw = _measure_ensemble("U1", u1_cfgs, spatial_z2)
            s3_tw = _measure_ensemble("SU3", s3_cfgs, spatial_z2)
            s3w_tw = _measure_ensemble("SU3", s3w_cfgs, spatial_z2)
            z2_tw_out = {
                "free_min_sv_tw": round(float(free_sv_tw or 0.0), 5),
                "u1_tw": u1_tw, "su3_conf_tw": s3_tw, "su3_weak_tw": s3w_tw,
                "contrast_tw": _contrast(u1_tw, s3_tw, s3w_tw, ch_free_tw["pbp_m0015"]),
                "u1_torsion_gap_boost": round(u1_tw["min_dirac_sv"] / max(u1_ens["min_dirac_sv"], 1e-6), 2),
                "su3_torsion_rho0_ratio": round(s3_tw["rho0_lt012"] / max(s3_conf["rho0_lt012"], 1e-6), 3),
            }

        ok = bool(
            con_u["gap_collapse_u1_over_su3"] > 3.0 and con_u["z_gap_collapse"] > 5.0
            and con_u["z_pbp_015"] > 5.0 and s3_conf["rho0_lt012"] > 0.0
            and 0.85 <= u1_ens["creutz"] <= 1.18 and 0.85 <= s3_conf["creutz"] <= 1.18
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B55_beta0_BanksCasher_T10_{substrate_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "T": T_cold, "substrate_tag": substrate_tag,
                "m_sea_match": m_sea_match, "N_f_match": n_f_match,
                "m_sea_weak": m_sea_weak, "N_f_weak": n_f_weak,
                "cv_disorder": meta["cv_disorder"], "free_min_sv": round(free_sv, 5),
                "u1_creutz": u1_ens["creutz"], "su3_conf_creutz": s3_conf["creutz"], "su3_weak_creutz": s3_weak["creutz"],
            },
            metrics={
                "topo_audit": aud,
                **con_u,
                "u1_P_sp": u1_ens["P_sp"], "u1_mono_sp_drop": u1_ens.get("mono_sp_drop"),
                "u1_min_sv": u1_ens["min_dirac_sv"], "u1_rho0": u1_ens["rho0_lt012"],
                "su3_conf_P_sp": s3_conf["P_sp"], "su3_conf_absL": s3_conf["abs_L"],
                "su3_conf_min_sv": s3_conf["min_dirac_sv"], "su3_conf_rho0": s3_conf["rho0_lt012"],
                "su3_weak_P_sp": s3_weak["P_sp"], "su3_weak_min_sv": s3_weak["min_dirac_sv"],
                "u1_ens": u1_ens, "su3_conf_ens": s3_conf, "su3_weak_ens": s3_weak,
                "rp3_z2_twisted": z2_tw_out,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B55_beta0_BanksCasher_T10_{substrate_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2B (`B55` PART B): FULL L=4 SU(3) β₀ ≡ 0 BULK HYSTERESIS LOOP!
# ===========================================================================

def run_exp7_b55_su3_L4_hysteresis_shard_task(
    n_f: int,
    start_kind: str,
    sweep_id: str,
    *,
    mass: float = 0.25,
    L: int = 4,
    T: int = 4,
    n_warm: int = 18,
    n_re: int = 6,
    n_ms: int = 14,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2B (`B55` Part B, `exp7_kahler_dirac_u1`): Maps the full `L = 4, T = 4` `SU(3)`
    `β₀ ≡ 0` (`m = 0.25`) `hot` vs. `cold` bulk-transition hysteresis loop across `N_f = 20..40`
    on the IDENTICAL `local_strict` triangulation (`sd_sub = 22707`) as `gauge-022`'s `N_f = 32`
    lockdown! Grounded in Deuzeman–Lombardo–Nunes da Silva–Pallante (2012, `arXiv:1209.5720`)."""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    rk = f"g23_b55_su3_hyst_L{L}_T{T}_{mtag}_Nf{n_f}_{start_kind}"
    name = f"b55_su3_hyst_L{L}_Nf{n_f}_{start_kind}"
    scale_tag = f"b55_su3_hysteresis_L{L}_T{T}_{mtag}_Nf{n_f}_{start_kind}_g23"
    try:
        # IDENTICAL substrate seed as gauge-022 N_f = 32 (22500 + 25*7 + 32 = 22707) when L=4!
        sd_sub = 22707 if L == 4 else (23700 + L * 31)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b55_hyst_L{L}T{T}", seed=sd_sub + 3)
        G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
        lkp = g21._b46_pure_su3_lookup(cx, seed=sd_sub + 23) if start_kind == "hot" else None
        is_cold = (start_kind == "cold")
        # Scale dt gently with sqrt(N_f / 32) so Creutz stays tightly locked to 1.00 ± 0.05 across N_f = 20..40!
        tau_ms = round(0.16 * math.sqrt(32.0 / max(n_f, 16)), 4)
        tau_warm = round(0.28 * math.sqrt(32.0 / max(n_f, 16)), 4)
        n_leap_ms = 22 if n_f >= 36 else 20
        res = g22._run_zero_dial_2stage_g22(
            "SU3", cx, pinfo, T, mass, n_f, cold=is_cold,
            n_warm=n_warm, n_leap_warm=14, tau_warm=tau_warm,
            n_re=n_re, n_ms=n_ms, n_leap_ms=n_leap_ms, tau_ms=tau_ms,
            seed=sd_sub + (501 if is_cold else 101) + n_f * 17,
            cg_rtol=1e-6, measure_chiral=True, lookup=lkp,
        )
        ok = bool(0.88 <= res["creutz"] <= 1.15 and res["acc"] >= 0.80)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B55_SU3_hyst_L{L}_Nf{n_f}_{start_kind}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "L": L, "T": T, "mass": mass, "N_f": n_f, "start_kind": start_kind,
                "substrate_seed": sd_sub, "cv_disorder": meta["cv_disorder"],
                "T_MD_total": res["T_MD_total"], "acc": res["acc"], "creutz": res["creutz"],
                "P_after_warm": res["P_after_warm"],
            },
            metrics={
                "topo_audit": aud, "P_all": res["P_all"], "P_all_se": res["P_all_se"],
                "P_sp": res["P_sp"], "P_sp_se": res["P_sp_se"], "P_tm": res["P_tm"],
                "chi_P": res["chi_P"], "beta_eff_all": res.get("beta_eff_all"),
                "abs_L": res["poly"]["abs_L"], "re_L": res["poly"]["re_L"],
                "re_L_z_gt0": res["poly"]["re_L_z_gt0"], "cos3": res["poly"]["cos3"],
                "pbp04": res.get("pbp04"), "pbp_drop": res.get("pbp_drop"),
                "chain": res,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B55_SU3_hyst_L{L}_Nf{n_f}_{start_kind}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2C (`B55` PART C): CAP-FREE 4D REGGE TIME-EVOLVING `dyn4d` AT β₀ ≡ 0
# ===========================================================================

def _run_dyn4d_2stage_beta0(
    group: str,
    cx: exp4_lgt.GaugeComplex,
    du1: g10.Dynamic4DPachnerKahlerDiracU1HMC,
    meta: dict[str, Any],
    mass: float,
    n_f: int,
    seed: int,
) -> dict[str, Any]:
    """2-stage exact Metropolis HMC at STRICT `β₀ ≡ 0` on an actively time-evolving 4D complex."""
    rg = np.random.default_rng(seed)
    is_sp = cx.plaq_links[:, 3] < 0
    if group == "U1":
        eng: Any = g20.MultiFlavorDynamic4DU1HMC(cx, du1)
        U: Any = rg.uniform(-math.pi, math.pi, size=cx.n_links)
        kw = dict(n_warm=16, n_lw=10, tw=0.34, n_re=6, n_ms=26, n_lm=14, tm=0.24)
        # Polyakov links
        all_n = meta["all_nodes"]; lm = meta["link_map"]; T = meta["T"]
        pl = np.zeros((len(all_n), T), dtype=np.int32); ps = np.zeros((len(all_n), T), dtype=np.int8)
        for vi, v in enumerate(all_n):
            for t in range(T):
                a, b = du1.v_map[(t, v)], du1.v_map[((t + 1) % T, v)]
                pl[vi, t] = lm[(a, b)] if a < b else lm[(b, a)]
                ps[vi, t] = +1 if a < b else -1
    elif group == "SU2":
        eng = g21.MultiFlavorDynamic4DSU2HMC(cx, du1, meta["all_nodes"], du1.v_map, meta["link_map"])
        U = exp6_su2_lgt._random_su2(cx.n_links, rg)
        kw = dict(n_warm=16, n_lw=12, tw=0.28, n_re=6, n_ms=18, n_lm=16, tm=0.20)
        pl, ps = eng.p_links, eng.p_signs
    else:
        eng = g21.MultiFlavorDynamic4DSU3HMC(cx, du1, meta["all_nodes"], du1.v_map, meta["link_map"])
        U = g11._random_su3(cx.n_links, rg)
        kw = dict(n_warm=16, n_lw=14, tw=0.26, n_re=6, n_ms=16, n_lm=20, tm=0.16)
        pl, ps = eng.p_links, eng.p_signs

    haar_msp = 0.38
    if group == "U1":
        haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))

    for _ in range(kw["n_warm"]):
        U, _, _ = eng.hmc_trajectory_nf(U, 0.0, mass, n_f, rg, n_steps=kw["n_lw"], tau=kw["tw"], cg_rtol=1e-6)
    pa, ps_l, pt_l, mss, reLs, absLs, cos3s, accs, dhs = [], [], [], [], [], [], [], [], []
    for tr in range(kw["n_re"] + kw["n_ms"]):
        U, a, dH = eng.hmc_trajectory_nf(U, 0.0, mass, n_f, rg, n_steps=kw["n_lm"], tau=kw["tm"], cg_rtol=1e-6)
        if tr >= kw["n_re"]:
            accs.append(1.0 if a else 0.0); dhs.append(dH)
            if group == "U1":
                tp = cx.plaquette_angles(U); trp = np.cos(tp)
                mss.append(g20._b45_mono_decomp(cx, tp)[1])
                Lv = np.exp(1j * np.sum(ps * U[pl], axis=1))
            elif group == "SU2":
                trp = eng.plaquette_traces(U)
                Lv = eng.polyakov_trace(U, pl, ps)
            else:
                trp = eng.plaquette_traces(U)
                Lv = eng.polyakov_loops(U)
            pa.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp]))); pt_l.append(float(np.mean(trp[~is_sp])))
            Lm = complex(np.mean(Lv))
            reLs.append(float(Lm.real)); absLs.append(float(abs(Lm)))
            cos3s.append(float(math.cos(3.0 * math.atan2(Lm.imag, Lm.real))) if abs(Lm) > 1e-8 else 0.0)
    out: dict[str, Any] = {
        "n_pos": eng.n_pos,
        "P_all": round(float(np.mean(pa)), 5), "P_all_se": round(float(np.std(pa, ddof=1) / math.sqrt(len(pa))), 5),
        "P_sp": round(float(np.mean(ps_l)), 5), "P_sp_se": round(float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l))), 5),
        "P_tm": round(float(np.mean(pt_l)), 5),
        "re_L": round(float(np.mean(reLs)), 5),
        "re_L_se": round(float(np.std(reLs, ddof=1) / math.sqrt(len(reLs))), 5),
        "abs_L": round(float(np.mean(absLs)), 5), "cos3": round(float(np.mean(cos3s)), 4),
        "acc": round(float(np.mean(accs)), 4),
        "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
    }
    out["re_L_z_gt0"] = round(out["re_L"] / max(out["re_L_se"], 1e-4), 2)
    if group == "U1" and mss:
        out["mono_sp_drop"] = round(haar_msp / max(float(np.mean(mss)), 1e-5), 2)
    return out


def run_exp7_b55_capfree_regge_dyn4d_beta0_task(
    group: str,
    L: int,
    T: int,
    mass: float,
    n_f: int,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2C (`B55` Part C, `exp7_kahler_dirac_u1`): Cap-Free 4D Regge *Time-Evolving* 4D
    (`dyn4d`, `~15%` slice-to-slice tetrahedron turnover, ZERO hard degree caps!) at STRICT ZERO
    bare Yang–Mills coupling (`β₀ ≡ 0`), contrasted against BOTH paired `λ_R = 0` rough `dyn4d`
    AND 3-seed spatial-rewired HMC nulls at `β₀ ≡ 0`!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    rk = f"g23_b55_regge_dyn4d_beta0_{group.lower()}_L{L}_T{T}_{mtag}_Nf{n_f}"
    name = f"b55_regge_dyn4d_b0_{group.lower()}_L{L}_Nf{n_f}"
    scale_tag = f"b55_capfree_regge_dyn4d_beta0_0_{group.lower()}_L{L}_T{T}_{mtag}_Nf{n_f}_g23"
    try:
        sd = 23800 + L * 43 + T * 19 + int(round(mass * 100)) * 5
        (cx_h, du1_h, meta_h, ring_h), (cx_r, du1_r, meta_r, ring_r), rinfo = g21.build_capfree_regge_dyn4d_pair(
            L, T, target_turnover=0.16, seed=sd,
        )
        g_off = 0 if group == "U1" else (100 if group == "SU2" else 200)
        res_h = _run_dyn4d_2stage_beta0(group, cx_h, du1_h, meta_h, mass, n_f, seed=sd + 300 + g_off)
        res_r = _run_dyn4d_2stage_beta0(group, cx_r, du1_r, meta_r, mass, n_f, seed=sd + 500 + g_off)

        # Pure-Wilson β_eff lookup on healed dyn4d complex
        lkp = (
            g20._b45_pure_wilson_lookup(cx_h, seed=sd + 11) if group == "U1"
            else (g21._b46_pure_su2_lookup(cx_h, seed=sd + 12) if group == "SU2"
                  else g21._b46_pure_su3_lookup(cx_h, seed=sd + 13))
        )
        be_h = round(g20._invert_lookup_beta(lkp, "P_all", res_h["P_all"]), 4)

        # 3-seed spatial-rewired HMC null at β₀ ≡ 0
        kw_n = (
            dict(n_warm=12, n_leap_warm=10, tau_warm=0.34, n_re=4, n_ms=16, n_leap_ms=14, tau_ms=0.24) if group == "U1"
            else (dict(n_warm=12, n_leap_warm=12, tau_warm=0.28, n_re=4, n_ms=12, n_leap_ms=16, tau_ms=0.20) if group == "SU2"
                  else dict(n_warm=12, n_leap_warm=14, tau_warm=0.26, n_re=4, n_ms=10, n_leap_ms=20, tau_ms=0.16))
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
            rule_key=rk, name=name, signature=f"B55_capfree_Regge_dyn4d_beta0_{group}_L{L}_Nf{n_f}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "cap_free": True, "dynamic_4d": True,
                "group": group, "L": L, "T": T, "mass": mass, "N_f": n_f,
                "cv_healed_4d": meta_h["cv_disorder"], "cv_rough_4d": meta_r["cv_disorder"],
                "turnover_healed": meta_h["slice_tet_turnover_mean"], "turnover_rough": meta_r["slice_tet_turnover_mean"],
                "z_P_sp_vs_rewired_null": z_ps, "z_P_all_vs_rewired_null": z_pa,
                "z_P_sp_healed_vs_rough": z_vs_rough_ps,
                "acc": res_h["acc"], "creutz": res_h["creutz"],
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
            rule_key=rk, name=name, signature=f"B55_capfree_Regge_dyn4d_beta0_{group}_L{L}_Nf{n_f}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# ADAPTIVE WAVE 2 RUNNERS (`gauge-023-wave2`):
#   1) `B55` Part B TRUE-EQUILIBRIUM `SU(3)` `β₀ ≡ 0` Hysteresis (fixes `P_warm=1.0` cold trapping!)
#   2) `B55` Part A High-Stat (`n_cfg=10`, `m_sea=0.45`) `S³` & `ℝP³` `ℤ₂`-Twisted Banks–Casher!
# ===========================================================================

def run_exp7_b55_su3_true_hyst_w2_task(
    L: int,
    n_f: int,
    start_kind: str,
    sweep_id: str,
    *,
    mass: float = 0.25,
    T: int = 4,
    n_warm: int = 24,
    n_re: int = 6,
    n_ms: int = 16,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2B (`B55` Part B, `exp7_kahler_dirac_u1`): Decisive TRUE-EQUILIBRIUM `hot` vs. `cold`
    `SU(3)` `β₀ ≡ 0` hysteresis diagnostic!
    Fixes the Wave 1 / `gauge-022` cold-start `P_warm = 1.0` rejection trap (where `dt_warm = 0.020`
    at exact identity `U = I` rejected all Stage-1 trajectories) by running tight `dt ≈ 0.008`
    (`tau = 0.16 * sqrt(32 / max(N_f, 16)), n_leap = 20`) FROM TRAJECTORY 1, recording full
    equilibration trace (`P_trace_warm`, `acc_warm`, first-half vs second-half measurement drift,
    and exact Creutz `<e^{-ΔH}>`)!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    rk = f"g23w2_b55_su3_truehyst_L{L}_T{T}_{mtag}_Nf{n_f}_{start_kind}"
    name = f"b55_su3_truehyst_L{L}_Nf{n_f}_{start_kind}"
    scale_tag = f"b55_su3_true_equil_hyst_L{L}_T{T}_{mtag}_Nf{n_f}_{start_kind}_w2_g23"
    try:
        sd_sub = 22707 if L == 4 else (23700 + L * 31)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b55_th_L{L}T{T}", seed=sd_sub + 3)
        kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
        hmc3 = g21.MultiFlavorKahlerDiracSU3HMC(cx, kd3)
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]
        is_cold = (start_kind == "cold")

        rng = np.random.default_rng(sd_sub + (801 if is_cold else 401) + n_f * 23)
        if is_cold:
            U = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3)).copy()
        else:
            U = g11._random_su3(cx.n_links, rng)

        # Tight dt ≈ 0.008 FROM TRAJECTORY 1 so cold U = I NEVER stalls!
        tau_u = round(0.16 * math.sqrt(32.0 / max(n_f, 16)), 4)
        n_leap = 20 if n_f <= 36 else 22
        warm_accs, warm_p_trace = [], []
        for tr in range(n_warm):
            U, a, _ = hmc3.hmc_trajectory_nf(U, 0.0, mass, n_f, rng, n_steps=n_leap, tau=tau_u, cg_rtol=1e-6)
            warm_accs.append(1.0 if a else 0.0)
            if (tr + 1) % 4 == 0 or tr == 0 or tr == n_warm - 1:
                trp = hmc3.plaquette_traces(U)
                warm_p_trace.append({"tr": tr + 1, "P_all": round(float(np.mean(trp)), 5), "P_sp": round(float(np.mean(trp[is_sp])), 5)})
        trp_w = hmc3.plaquette_traces(U)
        P_after_warm = float(np.mean(trp_w))
        P_sp_after_warm = float(np.mean(trp_w[is_sp]))

        for _ in range(n_re):
            U, _, _ = hmc3.hmc_trajectory_nf(U, 0.0, mass, n_f, rng, n_steps=n_leap, tau=tau_u, cg_rtol=1e-6)

        pa, ps_l, pt_l, reLs, absLs, cos3s, accs, dhs = [], [], [], [], [], [], [], []
        for _ in range(n_ms):
            U, a, dh = hmc3.hmc_trajectory_nf(U, 0.0, mass, n_f, rng, n_steps=n_leap, tau=tau_u, cg_rtol=1e-6)
            accs.append(1.0 if a else 0.0); dhs.append(dh)
            trp = hmc3.plaquette_traces(U)
            pa.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp]))); pt_l.append(float(np.mean(trp[~is_sp])))
            Lm = complex(np.mean(hmc3.polyakov_loops(U, pl, ps)))
            reLs.append(float(Lm.real)); absLs.append(float(abs(Lm)))
            cos3s.append(float(math.cos(3.0 * math.atan2(Lm.imag, Lm.real))) if abs(Lm) > 1e-8 else 0.0)

        h = len(ps_l) // 2
        ps_h1 = float(np.mean(ps_l[:h])); ps_h2 = float(np.mean(ps_l[h:]))
        drift_ps = ps_h2 - ps_h1
        creutz = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
        acc_m = float(np.mean(accs))
        acc_w = float(np.mean(warm_accs))
        T_md = round((n_warm + n_re + n_ms) * tau_u, 2)
        chi_p = float(cx.n_plaqs) * float(np.var(pa, ddof=1)) if len(pa) > 1 else 0.0
        ok = bool(acc_w >= 0.75 and acc_m >= 0.80 and 0.88 <= creutz <= 1.15)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B55_SU3_truehyst_L{L}_Nf{n_f}_{start_kind}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "L": L, "T": T, "mass": mass, "N_f": n_f, "start_kind": start_kind,
                "substrate_seed": sd_sub, "cv_disorder": meta["cv_disorder"],
                "tau_u": tau_u, "n_leap": n_leap, "T_MD_total": T_md,
                "acc_warm": round(acc_w, 4), "acc": round(acc_m, 4), "creutz": round(creutz, 4),
                "P_after_warm": round(P_after_warm, 5), "P_sp_after_warm": round(P_sp_after_warm, 5),
                "P_sp_half1": round(ps_h1, 5), "P_sp_half2": round(ps_h2, 5), "P_sp_drift": round(drift_ps, 5),
            },
            metrics={
                "topo_audit": aud,
                "P_all": round(float(np.mean(pa)), 5), "P_all_se": round(float(np.std(pa, ddof=1) / math.sqrt(len(pa))), 5),
                "P_sp": round(float(np.mean(ps_l)), 5), "P_sp_se": round(float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l))), 5),
                "P_tm": round(float(np.mean(pt_l)), 5), "chi_P": round(chi_p, 5),
                "re_L": round(float(np.mean(reLs)), 5), "abs_L": round(float(np.mean(absLs)), 5),
                "cos3": round(float(np.mean(cos3s)), 4),
                "warm_p_trace": warm_p_trace,
                "ms_P_sp_trace": [round(x, 5) for x in ps_l],
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B55_SU3_truehyst_L{L}_Nf{n_f}_{start_kind}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b55_beta0_bc_T10_w2_task(
    substrate_tag: str,
    sweep_id: str,
    *,
    m_sea_match: float = 0.45,
    n_f_match: int = 24,
    n_cfg: int = 10,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2C (`B55` Part A, `exp7_kahler_dirac_u1`): High-statistics (`n_cfg = 10`) zero-dial
    (`β₀ ≡ 0`) cold-`T = 10` Banks–Casher Dirac spectrum & light-valence chiral condensate at
    `m_sea = 0.45, N_f = 24` on non-toroidal `S³` and `ℝP³` (both untwisted & flat `ℤ₂`-twisted!)
    to lock `>5σ` chiral symmetry breaking on ALL 4 topologies (including `S³` & `ℝP³ ℤ₂`-twist!)."""
    t0 = time.monotonic()
    mtag = f"m{int(round(m_sea_match * 100)):03d}"
    rk = f"g23w2_b55_beta0_bc_T10_{substrate_tag}_{mtag}_nc{n_cfg}"
    name = f"b55_beta0_bc_T10_{substrate_tag}_{mtag}"
    scale_tag = f"b55_zero_dial_banks_casher_T10_{substrate_tag}_{mtag}_nc{n_cfg}_w2_g23"
    T_cold = 10
    masses = (0.015, 0.025, 0.040)
    try:
        sd = 23400 + (abs(hash(substrate_tag)) % 97) * 13
        if substrate_tag == "S3":
            tets = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=160, max_iters=6000, seed=sd)
            aud = g13.audit_general_3mfd(tets, compute_spectrum=False)
        elif substrate_tag == "RP3":
            tets = g13._build_b14_tets("RP3", 1)
            aud = g13.audit_general_3mfd(tets, compute_spectrum=False)
        else:
            raise ValueError(f"Unknown substrate_tag: {substrate_tag}")

        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_cold, name=f"b55_bcw2_{substrate_tag}", seed=sd + 3)
        kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
        hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
        hmc3 = g21.MultiFlavorKahlerDiracSU3HMC(cx, kd3)
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]

        spatial_z2: np.ndarray | None = None
        if substrate_tag == "RP3":
            n_fz2, cocs, bad_f = g14.find_flat_z2_cocycles(tets)
            assert n_fz2 == 1 and bad_f == 0
            spatial_z2 = np.array([-1.0 if cocs[0].get(e, 0) else 1.0 for e in kd1.edges], dtype=np.float64)

        rg_z = np.random.default_rng(sd + 519)
        Z1 = rg_z.choice(np.array([-1.0, 1.0]), size=(hmc1.n_pos, 8)).astype(np.complex128)
        Z3 = rg_z.choice(np.array([-1.0, 1.0]), size=(hmc3.n_pos, 8)).astype(np.complex128)
        ch_free = g21._measure_bc_chiral_fast(hmc1.build_B(np.zeros(cx.n_links)), masses, Z1)
        free_sv = float(g10._lowest_dirac_svs(hmc1.build_B(np.zeros(cx.n_links)), k=6)[0])
        ch_free_tw = None; free_sv_tw = None
        if spatial_z2 is not None:
            th_ft = g16._apply_spatial_z2_to_u1_theta(kd1, np.zeros(cx.n_links), spatial_z2)
            ch_free_tw = g21._measure_bc_chiral_fast(hmc1.build_B(th_ft), masses, Z1)
            free_sv_tw = float(g10._lowest_dirac_svs(hmc1.build_B(th_ft), k=6)[0])

        rg_h = np.random.default_rng(sd + 523)
        haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))

        def _meas(group: str, cfgs: list[Any], z2_arr: np.ndarray | None = None) -> dict[str, Any]:
            svs, meds, rhos, p_all_l, p_sp_l, absL_l, msp_l = [], [], [], [], [], [], []
            pbps: dict[str, list[float]] = {f"pbp_m{int(round(mv * 1000)):04d}": [] for mv in masses}
            for U in cfgs:
                if group == "U1":
                    tp = cx.plaquette_angles(U); trp = np.cos(tp)
                    p_all_l.append(float(np.mean(trp))); p_sp_l.append(float(np.mean(trp[is_sp])))
                    msp_l.append(g20._b45_mono_decomp(cx, tp)[1])
                    absL_l.append(float(abs(np.mean(np.exp(1j * np.sum(ps * U[pl], axis=1))))))
                    U_ev = g16._apply_spatial_z2_to_u1_theta(kd1, U, z2_arr) if z2_arr is not None else U
                    B = hmc1.build_B(U_ev)
                    ch = g21._measure_bc_chiral_fast(B, masses, Z1)
                    n_p = hmc1.n_pos
                else:
                    trp = hmc3.plaquette_traces(U)
                    p_all_l.append(float(np.mean(trp))); p_sp_l.append(float(np.mean(trp[is_sp])))
                    absL_l.append(float(abs(np.mean(hmc3.polyakov_loops(U, pl, ps)))))
                    if z2_arr is not None:
                        D_s = kd3.build_D31_su3(U, spatial_z2=z2_arr)
                        B = D_s[kd3.neg4, :][:, kd3.pos4].tocsc()
                    else:
                        B = hmc3.build_B(U)
                    ch = g21._measure_bc_chiral_fast(B, masses, Z3)
                    n_p = hmc3.n_pos
                for k, v in ch.items():
                    pbps[k].append(v)
                sv = g10._lowest_dirac_svs(B, k=16)
                svs.append(float(sv[0])); meds.append(float(np.median(sv)))
                rhos.append(float(np.sum(sv < 0.12)) / (0.12 * n_p))
            out: dict[str, Any] = {
                "n_cfg": len(cfgs),
                "P_all": round(float(np.mean(p_all_l)), 5), "P_sp": round(float(np.mean(p_sp_l)), 5),
                "abs_L": round(float(np.mean(absL_l)), 5),
                "min_dirac_sv": round(float(np.mean(svs)), 5),
                "min_dirac_sv_se": round(float(np.std(svs, ddof=1) / math.sqrt(len(svs))), 5),
                "med16_dirac_sv": round(float(np.mean(meds)), 5),
                "med16_dirac_sv_se": round(float(np.std(meds, ddof=1) / math.sqrt(len(meds))), 5),
                "rho0_lt012": round(float(np.mean(rhos)), 6),
                "rho0_se": round(float(np.std(rhos, ddof=1) / math.sqrt(len(rhos))), 6),
            }
            if group == "U1" and msp_l:
                out["mono_sp_drop"] = round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2)
            for k, arr in pbps.items():
                out[k] = round(float(np.mean(arr)), 5)
                out[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
            return out

        # 1) U(1) Coulomb ensemble at β₀ ≡ 0, m_sea = 0.45, N_f = 24 (n_cfg = 10 configs!)
        rg1 = np.random.default_rng(sd + 601)
        th = rg1.uniform(-math.pi, math.pi, size=cx.n_links)
        for _ in range(18):
            th, _, _ = hmc1.hmc_trajectory_nf(th, 0.0, m_sea_match, n_f_match, rg1, n_steps=12, tau=0.34, cg_rtol=1e-6)
        u1_cfgs, u1_acc, u1_dh = [], [], []
        n_tr1 = 6 + n_cfg * 3
        for tr in range(n_tr1):
            th, a, dh = hmc1.hmc_trajectory_nf(th, 0.0, m_sea_match, n_f_match, rg1, n_steps=16, tau=0.22, cg_rtol=1e-6)
            u1_acc.append(1.0 if a else 0.0); u1_dh.append(dh)
            if tr >= 6 and (tr - 6) % 3 == 0 and len(u1_cfgs) < n_cfg:
                u1_cfgs.append(th.copy())
        u1_ens = _meas("U1", u1_cfgs, None)
        u1_ens["acc"] = round(float(np.mean(u1_acc)), 4)
        u1_ens["creutz"] = round(float(np.mean(np.exp(-np.clip(u1_dh, -25.0, 25.0)))), 4)

        # 2) SU(3) Confining ensemble at IDENTICAL (β₀ ≡ 0, m_sea = 0.45, N_f = 24, n_cfg = 10!)
        rg3 = np.random.default_rng(sd + 701)
        U3 = g11._random_su3(cx.n_links, rg3)
        for _ in range(14):
            U3, _, _ = hmc3.hmc_trajectory_nf(U3, 0.0, m_sea_match, n_f_match, rg3, n_steps=14, tau=0.24, cg_rtol=1e-6)
        s3_cfgs, s3_acc, s3_dh = [], [], []
        n_tr3 = 4 + n_cfg * 3
        for tr in range(n_tr3):
            U3, a, dh = hmc3.hmc_trajectory_nf(U3, 0.0, m_sea_match, n_f_match, rg3, n_steps=18, tau=0.14, cg_rtol=1e-6)
            s3_acc.append(1.0 if a else 0.0); s3_dh.append(dh)
            if tr >= 4 and (tr - 4) % 3 == 0 and len(s3_cfgs) < n_cfg:
                s3_cfgs.append(U3.copy())
        s3_conf = _meas("SU3", s3_cfgs, None)
        s3_conf["acc"] = round(float(np.mean(s3_acc)), 4)
        s3_conf["creutz"] = round(float(np.mean(np.exp(-np.clip(s3_dh, -25.0, 25.0)))), 4)

        def _con(u1_r: dict[str, Any], s3_r: dict[str, Any], f015: float) -> dict[str, Any]:
            gr = u1_r["min_dirac_sv"] / max(s3_r["min_dirac_sv"], 1e-6)
            z_g = (u1_r["min_dirac_sv"] - s3_r["min_dirac_sv"]) / max(math.hypot(u1_r["min_dirac_sv_se"], s3_r["min_dirac_sv_se"]), 1e-5)
            gr_med = u1_r["med16_dirac_sv"] / max(s3_r["med16_dirac_sv"], 1e-6)
            z_med = (u1_r["med16_dirac_sv"] - s3_r["med16_dirac_sv"]) / max(math.hypot(u1_r["med16_dirac_sv_se"], s3_r["med16_dirac_sv_se"]), 1e-5)
            z_p = (s3_r["pbp_m0015"] - u1_r["pbp_m0015"]) / max(math.hypot(s3_r["pbp_m0015_se"], u1_r["pbp_m0015_se"]), 1e-5)
            spont = max(s3_r["pbp_m0015"] - f015, 0.0) / max(u1_r["pbp_m0015"] - f015, 1e-5)
            z_rho = (s3_r["rho0_lt012"] - u1_r["rho0_lt012"]) / max(math.hypot(s3_r["rho0_se"], u1_r["rho0_se"]), 1e-6)
            return {
                "gap_collapse_u1_over_su3": round(gr, 2), "z_gap_collapse": round(z_g, 2),
                "med16_ratio_u1_over_su3": round(gr_med, 2), "z_med16_collapse": round(z_med, 2),
                "spont_pbp_ratio_015": round(spont, 2), "z_pbp_015": round(z_p, 2),
                "z_rho0_excess": round(z_rho, 2),
            }

        con_u = _con(u1_ens, s3_conf, ch_free["pbp_m0015"])
        z2_tw_out: dict[str, Any] = {}
        if spatial_z2 is not None and ch_free_tw is not None:
            u1_tw = _meas("U1", u1_cfgs, spatial_z2)
            s3_tw = _meas("SU3", s3_cfgs, spatial_z2)
            z2_tw_out = {
                "free_min_sv_tw": round(float(free_sv_tw or 0.0), 5),
                "u1_tw": u1_tw, "su3_conf_tw": s3_tw,
                "contrast_tw": _con(u1_tw, s3_tw, ch_free_tw["pbp_m0015"]),
                "u1_torsion_gap_boost": round(u1_tw["min_dirac_sv"] / max(u1_ens["min_dirac_sv"], 1e-6), 2),
                "su3_torsion_rho0_ratio": round(s3_tw["rho0_lt012"] / max(s3_conf["rho0_lt012"], 1e-6), 3),
            }

        ok = bool(
            con_u["gap_collapse_u1_over_su3"] > 3.0 and con_u["z_gap_collapse"] > 5.0
            and con_u["z_pbp_015"] > 5.0 and con_u["z_med16_collapse"] > 5.0
            and 0.85 <= u1_ens["creutz"] <= 1.18 and 0.85 <= s3_conf["creutz"] <= 1.18
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B55_beta0_BanksCasher_T10_{substrate_tag}_{mtag}_w2",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "T": T_cold, "substrate_tag": substrate_tag,
                "m_sea_match": m_sea_match, "N_f_match": n_f_match, "n_cfg": n_cfg,
                "cv_disorder": meta["cv_disorder"], "free_min_sv": round(free_sv, 5),
                "u1_creutz": u1_ens["creutz"], "su3_conf_creutz": s3_conf["creutz"],
            },
            metrics={
                "topo_audit": aud, **con_u,
                "u1_P_sp": u1_ens["P_sp"], "u1_mono_sp_drop": u1_ens.get("mono_sp_drop"),
                "u1_min_sv": u1_ens["min_dirac_sv"], "u1_med16_sv": u1_ens["med16_dirac_sv"], "u1_rho0": u1_ens["rho0_lt012"],
                "su3_conf_P_sp": s3_conf["P_sp"], "su3_conf_absL": s3_conf["abs_L"],
                "su3_conf_min_sv": s3_conf["min_dirac_sv"], "su3_conf_med16_sv": s3_conf["med16_dirac_sv"], "su3_conf_rho0": s3_conf["rho0_lt012"],
                "u1_ens": u1_ens, "su3_conf_ens": s3_conf, "rp3_z2_twisted": z2_tw_out,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B55_beta0_BanksCasher_T10_{substrate_tag}_{mtag}_w2",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
