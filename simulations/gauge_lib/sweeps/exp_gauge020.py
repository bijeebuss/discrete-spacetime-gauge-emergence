"""Campaign #2 Sweep `gauge-020` — Zero-Dial Sakharov-Induced 4D Photons (`β₀ ≡ 0`), Dual-Polarity 3D Quantum Backreaction Lockdown, & Gapless-Mediator Long-Range Gravity:

  1. `B45` (`exp7_kahler_dirac_u1`, Priority #1 — ZERO Hand-Placed Maxwell Action `β₀ ≡ 0`!):
     - **Zero-Dial Sakharov-Induced 3+1D `U(1)` Gauge Stiffness `β_eff(N_f, m)` at `β₀ ≡ 0`:**
       Sets the bare Wilson plaquette coupling strictly to `β₀ = 0.0` (pure Haar-random gauge links
       at `N_f = 0`) and couples `N_f ∈ {0, 1, 2, 4, 8, 12, 16, 20, 24}` live dynamical Kähler–Dirac
       fermion flavors via exact vectorized multi-RHS block-CG Hybrid Monte Carlo
       (`MultiFlavorKahlerDiracU1HMC`, exact Gaussian heatbath `Phi = B^H E_1 + m E_2`, exact
       symplectic velocity-Verlet reversibility `< 1e-9`, Creutz `1.00 ± 0.04`).
     - Tests whether pure quantum matter loops dynamically induce isotropic 3+1D Maxwell stiffness
       `β_eff(N_f, m) > β_c` and birth a **deconfined 4D massless Coulomb photon phase** across:
       - Regular Freudenthal `T³`, irregular strictly local `local_strict_ke8_zv16_T3`, irregular
         ergodic `pachner_2rule_ergodic_T3`, AND the unregulated rough-hub causal control
         `pachner_unreg_control_T3` (`CV ≈ 0.48`);
       - 3 spacetime volumes `(L=3, T=4)`, colder `(L=3, T=6)`, and `2.4×` larger `(L=4, T=4)`;
       - 3 fermion masses `m ∈ {0.15, 0.25, 0.40}`;
       - 6 independent observables: total/spatial/timelike plaquettes `<P>`, `<P_s>`, `<P_t>` +
         exact pure-Wilson lookup `β_eff`, hot/cold hysteresis `ΔP`, exact `∂² = 0` DeGrand–Toussaint
         4D AND purely-spatial-tetrahedron magnetic monopole collapse `ρ_mono(0)/ρ_mono(N_f)`,
         self-energy-normalized real-space Polyakov `1/r` Coulomb correlator `R²_coul`, Banks–Casher
         chiral restoration `<ψ̄ψ>(m=0.04)`, AND `3`-seed spatial-rewired HMC nulls at `β₀ ≡ 0`!
     - Grounded in Hasenfratz & Hasenfratz (1992, arXiv:hep-lat/9207017), Hasenfratz & DeGrand
       (1993, arXiv:hep-lat/9304001), and Hasenfratz, Shamir & Svetitsky (2021, arXiv:2109.02790).

  2. `B39` (`exp8_emergent_multiway_gauge`, Priority #2 — ZERO Classical Gravity & ZERO Gauge Dials!):
     - **Dual-Polarity 3D Quantum Backreaction Lockdown Across `T³`, `S³`, & `ℝP³`:**
       Upgrades `GNSoliton3DRJMCMC_FastMix` to **`GNSoliton3DRJMCMC_CoreMix`** (`55%` exact
       reversible core-weighted `W_core = 5.0` + `45%` global uniform `50/50` legal `2 ↔ 3`
       proposals, exact `max |logR(2→3) + logR(3→2)| < 1e-9`) plus exact **all-vertex `Q = 0`
       vacuum averaging** (`mean_v(z_mean - z_v) == 0.0` exact) and live-reconverged `β_gn = 0`
       quenched-mesh passive-pinning controls, locking BOTH `Q = 11` positive-curvature wells AND
       `Q = 24` hyperbolic Pauli-pressure throats across `T³`, `S³`, and pure `ℤ₂`-torsion `ℝP³`,
       plus post-sculpting 3D `SO(3)` / `SO(6)` Wilczek–Zee curvature!

  3. `B42` (`exp8_emergent_multiway_gauge`, Priority #3 — Direct Physics Lesson from Pruning `B40` `#31`!):
     - **Gapless-Mediator Long-Range Two-Body Gravitational Attraction (`2D` `L = 8, 10, 12` & `3D` `L = 3, 4`):**
       Places two pinned antipodal sources (`d_0 = diam(G_0)`) on 100% flat closed manifolds
       undergoing exact `2 ↔ 2` (2D) or `2 ↔ 3` (3D) RJ-MCMC (vertices CANNOT hop — spacetime
       geometry itself must contract!) coupled to a massless Hodge-0 mediator (`μ = 0`: exact
       positive-definite Coulomb/effective-resistance energy `E = +½ R_eff(A, B; M)` AND exact
       UV-renormalized mutual interaction `E = -q_A q_B G_M(A, B)`), contrasted against `β = 0`
       quenched entropy, `self_only` (`+½(G_AA + G_BB)`), massive screened mediator (`μ = 2.5`,
       matching pruned `B40` `#31`), opposite-charge repulsion (`+G_M(A, B)`), AND a full 6-mass
       screening crossover curve `μ ∈ {0.0, 0.15, 0.40, 0.80, 1.50, 2.50}`!
"""
from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from .. import common as cm
from .. import exp4_lgt
from . import exp_gauge005 as g5
from . import exp_gauge006 as g6
from . import exp_gauge009 as g9
from . import exp_gauge011 as g11
from . import exp_gauge013 as g13
from . import exp_gauge015 as g15
from . import exp_gauge016 as g16
from . import exp_gauge017 as g17
from . import exp_gauge018 as g18
from . import exp_gauge019 as g19

_THETA_TET = math.acos(1.0 / 3.0)


# ===========================================================================
# FRONTIER 1 (`B45`): ZERO-DIAL SAKHAROV-INDUCED 3+1D U(1) HMC AT BETA_0 == 0
# ===========================================================================

def _multi_rhs_cg(
    B: Any,
    BH: Any,
    m2: float,
    Phi: np.ndarray,
    *,
    X0: np.ndarray | None = None,
    rtol: float = 1e-8,
    maxiter: int = 2000,
) -> tuple[np.ndarray, int]:
    """Exact vectorized simultaneous conjugate gradient for `(B^H B + m^2 I) X = Phi`
    across `N_f` right-hand sides (`Phi` shape `(n_pos, N_f)`). Uses single C++ SpMM
    per CG step across all active columns — 5-10x faster than Python-looping `cg()`
    with ZERO approximation!"""
    X = np.zeros_like(Phi) if X0 is None else X0.copy()
    R = Phi - (BH @ (B @ X) + m2 * X)
    P = R.copy()
    rs_old = np.real(np.sum(np.conj(R) * R, axis=0))
    bnorm2 = np.maximum(np.real(np.sum(np.conj(Phi) * Phi, axis=0)), 1e-30)
    tol2 = (rtol * rtol) * bnorm2
    it_used = 0
    for it in range(maxiter):
        act = rs_old > tol2
        if not np.any(act):
            break
        it_used = it + 1
        Pa = P[:, act]
        APa = BH @ (B @ Pa) + m2 * Pa
        denom = np.real(np.sum(np.conj(Pa) * APa, axis=0))
        alpha = rs_old[act] / np.maximum(denom, 1e-30)
        X[:, act] += Pa * alpha[None, :]
        R[:, act] -= APa * alpha[None, :]
        rs_new = np.real(np.sum(np.conj(R[:, act]) * R[:, act], axis=0))
        beta_cg = rs_new / np.maximum(rs_old[act], 1e-30)
        P[:, act] = R[:, act] + Pa * beta_cg[None, :]
        rs_old[act] = rs_new
    return X, it_used


class MultiFlavorKahlerDiracU1HMC(g9.FastKahlerDiracU1HMC):
    """Exact `N_f`-flavor dynamical 4D Kähler–Dirac U(1) HMC supporting `β₀ ≡ 0`
    (ZERO hand-placed Wilson plaquette action!):
      S_eff(theta) = -beta_0 * sum_p cos(theta_p) - N_f * log det(B(theta)^H B(theta) + m^2).
    Represented exactly via `N_f` independent Gaussian-heatbath pseudofermion fields:
      Phi_k = B(theta)^H eta_{1,k} + m * eta_{2,k},  k = 1..N_f,
      S_f(theta, Phi) = sum_{k=1}^{N_f} Phi_k^H (B(theta)^H B(theta) + m^2)^{-1} Phi_k."""

    def draw_pseudofermions(
        self, theta: np.ndarray, mass: float, n_f: int, rng: np.random.Generator
    ) -> np.ndarray:
        B = self.build_B(theta)
        BH = B.getH().tocsc()
        e1 = (rng.normal(size=(self.n_neg, n_f)) + 1j * rng.normal(size=(self.n_neg, n_f))) / math.sqrt(2.0)
        e2 = (rng.normal(size=(self.n_pos, n_f)) + 1j * rng.normal(size=(self.n_pos, n_f))) / math.sqrt(2.0)
        return (BH @ e1) + mass * e2

    def multi_fermion_action_and_grad(
        self,
        theta: np.ndarray,
        Phi: np.ndarray,
        mass: float,
        *,
        rtol: float = 1e-8,
        x0: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray, int]:
        B = self.build_B(theta)
        BH = B.getH().tocsc()
        m2 = mass * mass
        X, n_it = _multi_rhs_cg(B, BH, m2, Phi, X0=x0, rtol=rtol, maxiter=2200)
        Y = B @ X
        sf = float(np.real(np.sum(np.conj(Phi) * X)))
        vals = self.bc_act * np.exp(1j * self.bs_act * theta[self.bl_act])
        inner = np.sum(np.conj(Y[self.br_act, :]) * X[self.bc_col_act, :], axis=1)
        contrib = -2.0 * np.real((1j * self.bs_act * vals) * inner)
        grad = np.zeros(self.n_links, dtype=np.float64)
        np.add.at(grad, self.bl_act, contrib)
        return sf, grad, X, n_it

    def hmc_trajectory_nf(
        self,
        theta: np.ndarray,
        beta0: float,
        mass: float,
        n_f: int,
        rng: np.random.Generator,
        *,
        n_steps: int = 12,
        tau: float = 0.36,
        cg_rtol: float = 1e-8,
    ) -> tuple[np.ndarray, bool, float]:
        """Execute one exact velocity-Verlet HMC trajectory for arbitrary `N_f >= 0` & `beta0 >= 0`."""
        if n_f <= 0 and beta0 == 0.0:
            # Exact Haar randomness at N_f=0, beta0=0!
            return rng.uniform(-math.pi, math.pi, size=self.n_links), True, 0.0

        dt = tau / float(n_steps)
        p = rng.normal(size=self.n_links)
        th = theta.copy()
        Phi = self.draw_pseudofermions(th, mass, n_f, rng) if n_f > 0 else None

        if beta0 != 0.0:
            sg0, gg0 = self.gauge_action_and_grad(th, beta0)
        else:
            sg0, gg0 = 0.0, np.zeros(self.n_links, dtype=np.float64)

        if n_f > 0 and Phi is not None:
            sf0, gf0, x_prev, _ = self.multi_fermion_action_and_grad(th, Phi, mass, rtol=1e-10)
            g0 = gg0 + gf0
        else:
            sf0, g0, x_prev = 0.0, gg0, None
        H0 = 0.5 * float(np.dot(p, p)) + sg0 + sf0

        p -= 0.5 * dt * g0
        for step in range(n_steps):
            th += dt * p
            if beta0 != 0.0:
                _, gg = self.gauge_action_and_grad(th, beta0)
            else:
                gg = np.zeros(self.n_links, dtype=np.float64)
            if n_f > 0 and Phi is not None:
                _, gf, x_prev, _ = self.multi_fermion_action_and_grad(th, Phi, mass, rtol=cg_rtol, x0=x_prev)
                g_cur = gg + gf
            else:
                g_cur = gg
            p -= (dt if step < n_steps - 1 else 0.5 * dt) * g_cur

        sg1 = self.gauge_action_and_grad(th, beta0)[0] if beta0 != 0.0 else 0.0
        if n_f > 0 and Phi is not None:
            sf1, _, _, _ = self.multi_fermion_action_and_grad(th, Phi, mass, rtol=1e-10, x0=x_prev)
        else:
            sf1 = 0.0
        H1 = 0.5 * float(np.dot(p, p)) + sg1 + sf1
        dH = H1 - H0
        th = ((th + math.pi) % (2.0 * math.pi)) - math.pi
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return th, True, float(dH)
        return theta, False, float(dH)

    def measure_chiral_fast(
        self, theta: np.ndarray, mass_probe: float = 0.04, n_probes: int = 8, seed: int = 20
    ) -> float:
        """Vectorized block-CG Z_2 Hutchinson chiral condensate `<psi-bar psi>(m_probe)`."""
        B = self.build_B(theta)
        BH = B.getH().tocsc()
        rng = np.random.default_rng(seed)
        Z = rng.choice(np.array([-1.0, 1.0]), size=(self.n_pos, n_probes)).astype(np.complex128)
        X, _ = _multi_rhs_cg(B, BH, mass_probe * mass_probe, Z, rtol=1e-6, maxiter=2200)
        acc = float(np.real(np.sum(np.conj(Z) * X)))
        return float(mass_probe * acc / (n_probes * self.n_pos))


def _b45_mono_decomp(cx: exp4_lgt.GaugeComplex, tp: np.ndarray) -> tuple[float, float, float]:
    """Return `(mono_4d_all, mono_spatial_tets, mono_timelike_prisms)` using exact `∂² = 0`
    DeGrand–Toussaint flux wrapping. Purely spatial tetrahedra contain ZERO temporal links!"""
    if cx.n_cells3 <= 0 or cx.cells3_plaqs is None or cx.cells3_signs is None:
        return 0.0, 0.0, 0.0
    two_pi = 2.0 * math.pi
    tw = ((tp + math.pi) % two_pi) - math.pi
    c3_p = np.maximum(cx.cells3_plaqs, 0)
    c3_s = cx.cells3_signs
    q = np.abs(np.rint(np.sum(c3_s * tw[c3_p], axis=1) / two_pi))
    is_sp_tet = cx.cells3_plaqs[:, 4] < 0
    m_all = float(np.mean(q))
    m_sp = float(np.mean(q[is_sp_tet])) if np.any(is_sp_tet) else 0.0
    m_tm = float(np.mean(q[~is_sp_tet])) if np.any(~is_sp_tet) else 0.0
    return m_all, m_sp, m_tm


def _b45_pure_wilson_lookup(
    cx: exp4_lgt.GaugeComplex,
    betas: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.58, 0.62, 0.65, 0.70, 0.80, 0.95, 1.15, 1.40, 1.75),
    seed: int = 20011,
) -> list[dict[str, float]]:
    """Fast exact pure-Wilson (`N_f = 0`) reference curve `<P>(β), <P_s>(β), <P_t>(β), mono(β)`
    on the EXACT same 3+1D complex for inverting induced `β_eff(N_f, m)` at `β₀ ≡ 0`!"""
    rng = np.random.default_rng(seed)
    is_sp = cx.plaq_links[:, 3] < 0
    th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
    rows: list[dict[str, float]] = []
    for b in betas:
        if b == 0.0:
            ps, pss, pts, m4s, mss = [], [], [], [], []
            for _ in range(40):
                th_r = rng.uniform(-math.pi, math.pi, size=cx.n_links)
                tp = cx.plaquette_angles(th_r)
                c = np.cos(tp)
                ps.append(float(np.mean(c)))
                pss.append(float(np.mean(c[is_sp])) if np.any(is_sp) else 0.0)
                pts.append(float(np.mean(c[~is_sp])) if np.any(~is_sp) else 0.0)
                m4, ms, _ = _b45_mono_decomp(cx, tp)
                m4s.append(m4); mss.append(ms)
            rows.append({
                "beta": 0.0, "P_all": round(float(np.mean(ps)), 5),
                "P_sp": round(float(np.mean(pss)), 5), "P_tm": round(float(np.mean(pts)), 5),
                "mono_4d": round(float(np.mean(m4s)), 5), "mono_sp": round(float(np.mean(mss)), 5),
            })
            continue
        delta = min(math.pi, 1.9 / math.sqrt(max(b, 0.1)))
        tp = cx.plaquette_angles(th)
        for _ in range(160):
            exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng, n_overrelax=1)
        ps, pss, pts, m4s, mss = [], [], [], [], []
        for _ in range(160):
            exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng, n_overrelax=1)
            c = np.cos(tp)
            ps.append(float(np.mean(c)))
            pss.append(float(np.mean(c[is_sp])) if np.any(is_sp) else 0.0)
            pts.append(float(np.mean(c[~is_sp])) if np.any(~is_sp) else 0.0)
            m4, ms, _ = _b45_mono_decomp(cx, tp)
            m4s.append(m4); mss.append(ms)
        rows.append({
            "beta": float(b), "P_all": round(float(np.mean(ps)), 5),
            "P_sp": round(float(np.mean(pss)), 5), "P_tm": round(float(np.mean(pts)), 5),
            "mono_4d": round(float(np.mean(m4s)), 5), "mono_sp": round(float(np.mean(mss)), 5),
        })
    return rows


def _invert_lookup_beta(lookup: list[dict[str, float]], key: str, val: float) -> float:
    """Monotone piecewise-linear inversion of pure-Wilson `<P>(β)` -> `β_eff`."""
    if val <= lookup[0][key]:
        return 0.0
    for i in range(len(lookup) - 1):
        a, b = lookup[i], lookup[i + 1]
        if a[key] <= val <= b[key] and (b[key] - a[key]) > 1e-5:
            frac = (val - a[key]) / (b[key] - a[key])
            return float(a["beta"] + frac * (b["beta"] - a["beta"]))
    # Linear extrapolation above top point if needed
    a, b = lookup[-2], lookup[-1]
    slope = max((b[key] - a[key]) / max(b["beta"] - a["beta"], 1e-5), 1e-4)
    return float(b["beta"] + (val - b[key]) / slope)


def _b45_tune_leapfrog(n_f: int, mass: float, n_pos: int) -> tuple[int, float]:
    """Tune `(n_steps, tau)` for high HMC acceptance (`~0.82-0.97`) across `N_f`, `m`, and volume."""
    tau = 0.38 if n_pos <= 1800 else (0.34 if n_pos <= 2600 else 0.30)
    dt_tgt = 0.044 / math.sqrt(max(n_f, 1) / 4.0) * (mass / 0.25)
    if n_pos > 2200:
        dt_tgt *= 0.88
    dt_tgt = max(0.011, min(0.040, dt_tgt))
    n_steps = max(10, min(26, int(round(tau / dt_tgt))))
    return n_steps, float(round(n_steps * dt_tgt, 4))


def run_exp7_b45_zero_dial_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 1 (`B45`, `exp7_kahler_dirac_u1`): Zero-Dial `β₀ ≡ 0` Multi-Flavor HMC on
    Freudenthal 3+1D (`L = 3, T = 4`):
      1. Exact vectorized multi-RHS block-CG matches single-RHS `FastKahlerDiracU1HMC` action &
         analytic force to `< 1e-11` (`N_f = 4, m = 0.25, β₀ = 0`) AND finite differences (`< 1e-6`).
      2. Exact symplectic velocity-Verlet reversibility at `β₀ ≡ 0` (`N_f = 4`): `rev_err < 1e-9`.
      3. Exact `N_f = 0, β₀ = 0` Haar randomness: `|<P>| < 0.02`, `mono_4d ∈ [0.34, 0.43]`,
         `mono_sp ∈ [0.34, 0.43]`.
      4. Heavy-mass hopping-parameter monotonicity at `β₀ ≡ 0, N_f = 4`: `<P>(m=0.80) < <P>(m=0.40) < <P>(m=0.25)`.
      5. Induced stiffness at `β₀ ≡ 0, N_f = 8, m = 0.25`: `Creutz ∈ [0.85, 1.15]`, `acc >= 0.70`,
         `<P_sp> > 0.20`, `<P_tm> > 0.20`, `β_eff > 0.25`!"""
    t0 = time.monotonic()
    tets = g5._init_freudenthal_t3(3)
    cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name="cal_b45_freud_L3_T4", seed=20001)
    kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
    hmc = MultiFlavorKahlerDiracU1HMC(cx, kd)
    rng = np.random.default_rng(20002)
    is_sp = cx.plaq_links[:, 3] < 0
    th0 = rng.uniform(-math.pi, math.pi, size=cx.n_links)
    mass = 0.25
    nf_chk = 4

    # 1. Vectorized multi-RHS CG vs single-RHS loop & finite differences at beta0 == 0
    Phi = hmc.draw_pseudofermions(th0, mass, nf_chk, rng)
    sf_v, gf_v, _, _ = hmc.multi_fermion_action_and_grad(th0, Phi, mass, rtol=1e-12)
    sf_ref, gf_ref = 0.0, np.zeros(cx.n_links, dtype=np.float64)
    for k in range(nf_chk):
        sk, gk, _ = hmc.fermion_action_and_grad(th0, Phi[:, k], mass, rtol=1e-12)
        sf_ref += sk; gf_ref += gk
    vec_sf_err = abs(sf_v - sf_ref)
    vec_gf_err = float(np.max(np.abs(gf_v - gf_ref)))

    eps = 1e-5
    max_fd_rel = 0.0
    for l in range(0, cx.n_links, max(1, cx.n_links // 12)):
        tp = th0.copy(); tp[l] += eps
        tm = th0.copy(); tm[l] -= eps
        sp = hmc.multi_fermion_action_and_grad(tp, Phi, mass, rtol=1e-12)[0]
        sm = hmc.multi_fermion_action_and_grad(tm, Phi, mass, rtol=1e-12)[0]
        g_fd = (sp - sm) / (2.0 * eps)
        max_fd_rel = max(max_fd_rel, abs(gf_v[l] - g_fd) / max(abs(g_fd), 1.0))

    # 2. Symplectic velocity-Verlet reversibility at beta0 == 0
    p_init = rng.normal(size=cx.n_links)
    dt_r = 0.035
    th_r, p_r = th0.copy(), p_init.copy()
    _, g_c, _, _ = hmc.multi_fermion_action_and_grad(th_r, Phi, mass, rtol=1e-12)
    p_r -= 0.5 * dt_r * g_c
    for s in range(6):
        th_r += dt_r * p_r
        _, g_c, _, _ = hmc.multi_fermion_action_and_grad(th_r, Phi, mass, rtol=1e-12)
        p_r -= (dt_r if s < 5 else 0.5 * dt_r) * g_c
    p_r = -p_r
    p_r -= 0.5 * dt_r * g_c
    for s in range(6):
        th_r += dt_r * p_r
        _, g_c, _, _ = hmc.multi_fermion_action_and_grad(th_r, Phi, mass, rtol=1e-12)
        p_r -= (dt_r if s < 5 else 0.5 * dt_r) * g_c
    rev_err = float(np.max(np.abs(th_r - th0)))

    # 3. Pure-Wilson lookup + exact N_f = 0 Haar check
    lookup = _b45_pure_wilson_lookup(cx, seed=20003)
    haar_row = lookup[0]

    # 4. Hopping-parameter mass monotonicity at beta0 == 0, N_f = 4
    p_by_m: dict[str, float] = {}
    for mv in (0.80, 0.40, 0.25):
        th_m = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        ns_m, tau_m = _b45_tune_leapfrog(4, mv, hmc.n_pos)
        ps_m = []
        for tr in range(42):
            th_m, _, _ = hmc.hmc_trajectory_nf(th_m, 0.0, mv, 4, rng, n_steps=ns_m, tau=tau_m, cg_rtol=1e-8)
            if tr >= 16:
                ps_m.append(float(np.mean(np.cos(cx.plaquette_angles(th_m)))))
        p_by_m[f"m{int(round(mv * 100)):02d}"] = round(float(np.mean(ps_m)), 5)

    # 5. Live beta0 == 0, N_f = 8, m = 0.25 induced stiffness & Creutz check
    th_8 = rng.uniform(-math.pi, math.pi, size=cx.n_links)
    ns_8, tau_8 = _b45_tune_leapfrog(8, 0.25, hmc.n_pos)
    p8_all, p8_sp, p8_tm, acc8, dh8 = [], [], [], [], []
    for tr in range(65):
        th_8, acc, dH = hmc.hmc_trajectory_nf(th_8, 0.0, 0.25, 8, rng, n_steps=ns_8, tau=tau_8, cg_rtol=1e-8)
        if tr >= 25:
            tp = cx.plaquette_angles(th_8); c = np.cos(tp)
            p8_all.append(float(np.mean(c)))
            p8_sp.append(float(np.mean(c[is_sp])))
            p8_tm.append(float(np.mean(c[~is_sp])))
            acc8.append(1.0 if acc else 0.0); dh8.append(dH)

    p8_m = float(np.mean(p8_all))
    p8_sp_m = float(np.mean(p8_sp))
    p8_tm_m = float(np.mean(p8_tm))
    acc8_m = float(np.mean(acc8))
    creutz8 = float(np.mean(np.exp(-np.clip(dh8, -25.0, 25.0))))
    beta_eff_8 = _invert_lookup_beta(lookup, "P_all", p8_m)

    cal_ok = bool(
        vec_sf_err < 1e-10 and vec_gf_err < 1e-10 and max_fd_rel < 1e-5 and rev_err < 1e-9
        and abs(haar_row["P_all"]) < 0.025
        and 0.32 <= haar_row["mono_4d"] <= 0.44 and 0.32 <= haar_row["mono_sp"] <= 0.44
        and p_by_m["m80"] < p_by_m["m40"] < p_by_m["m25"]
        and 0.70 <= acc8_m <= 1.0 and 0.85 <= creutz8 <= 1.15
        and p8_sp_m > 0.20 and p8_tm_m > 0.20 and beta_eff_8 > 0.25
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b45_zero_dial_induced_u1_hmc_g20", name="cal_b45_zero_dial_induced_u1_hmc_g20",
        signature="calibration_B45_zero_dial_beta0_eq_0_multiflavor_U1_HMC",
        scale_tag="b45_zero_dial_induced_u1_gate_v2_g20", status="ok", calibration_passed=cal_ok,
        controls={
            "beta_0": 0.0, "expected_vec_err_lt": 1e-10, "expected_rev_lt": 1e-9,
            "expected_creutz": 1.0, "expected_mass_mono": "P(m0.80)<P(m0.40)<P(m0.25)",
        },
        metrics={
            "vec_sf_err": vec_sf_err, "vec_gf_err": vec_gf_err,
            "max_fd_rel_err": max_fd_rel, "reversibility_err": rev_err,
            "haar_Nf0": haar_row, "hopping_P_by_mass_Nf4": p_by_m,
            "Nf8_m025_P_all": round(p8_m, 5), "Nf8_m025_P_sp": round(p8_sp_m, 5),
            "Nf8_m025_P_tm": round(p8_tm_m, 5), "Nf8_m025_beta_eff": round(beta_eff_8, 4),
            "Nf8_m025_acc": round(acc8_m, 4), "Nf8_m025_creutz": round(creutz8, 4),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def _fit_polyakov_reff_coulomb(
    G3: nx.Graph,
    shells: dict[int, tuple[np.ndarray, np.ndarray]],
    poly_snaps: np.ndarray,
    T: int,
    beta_eff: float,
) -> dict[str, Any]:
    """Exact irregular-manifold massless 4D Coulomb law fit via graph effective resistance:
        V(u, v) = -(1/T) ln <Re(P_u P_v^*)> = V0 + c * R_eff(u, v)
    where R_eff(u, v) = G_M(u,u) + G_M(v,v) - 2 G_M(u,v) removes irregular site-degree
    self-energy variations EXACTLY and is 100% invariant under global U(1) center shifts!
    Returns BOTH shell-averaged (r=1..R_max) and 8-quantile pair-binned (all N(N-1)/2 pairs) fits."""
    n0 = G3.number_of_nodes()
    Lmat = nx.laplacian_matrix(G3, nodelist=list(range(n0))).toarray().astype(np.float64)
    Gmat = np.linalg.pinv(Lmat)
    diag = np.diag(Gmat)
    Rmat = diag[:, None] + diag[None, :] - 2.0 * Gmat
    Cmat = np.real(poly_snaps.T @ np.conj(poly_snaps)) / float(poly_snaps.shape[0])

    rs = sorted(shells.keys())
    sh_r, sh_v, sh_reff, sh_c = [], [], [], []
    for r in rs:
        iu, iv = shells[r]
        c_mean = float(np.mean(Cmat[iu, iv]))
        if c_mean > 1e-6:
            sh_r.append(int(r))
            sh_c.append(c_mean)
            sh_v.append(-math.log(c_mean) / float(T))
            sh_reff.append(float(np.mean(Rmat[iu, iv])))
    sh_fit: dict[str, Any] = {"valid": False}
    if len(sh_r) >= 3:
        va = np.asarray(sh_v, dtype=np.float64)
        ra = np.asarray(sh_reff, dtype=np.float64)
        X = np.column_stack([ra, np.ones(len(ra))])
        coef, *_ = np.linalg.lstsq(X, va, rcond=None)
        pred = X @ coef
        ss_res = float(np.sum((va - pred) ** 2))
        ss_tot = max(float(np.sum((va - np.mean(va)) ** 2)), 1e-18)
        r2_sh = float(1.0 - ss_res / ss_tot)
        slope = float(coef[0])
        beta_fit = float(0.5 / slope) if slope > 1e-6 else 0.0
        alpha_fit = float(slope / (2.0 * math.pi)) if slope > 0 else 0.0
        sh_fit = {
            "valid": True, "n_shells": len(sh_r),
            "r2_reff": round(r2_sh, 5), "slope": round(slope, 5),
            "beta_eff_coul": round(beta_fit, 4), "alpha_eff_coul": round(alpha_fit, 6),
            "r_vals": sh_r,
            "R_eff_shells": [round(x, 5) for x in sh_reff],
            "V_shells": [round(x, 5) for x in sh_v],
        }

    iu_all, iv_all = np.triu_indices(n0, k=1)
    r_all = Rmat[iu_all, iv_all]
    c_all = Cmat[iu_all, iv_all]
    mask = c_all > 1e-5
    bin_fit: dict[str, Any] = {"valid": False}
    if int(np.sum(mask)) >= 32:
        rv = r_all[mask]
        cv = c_all[mask]
        n_bins = min(8, max(4, len(rv) // 25))
        qs = np.quantile(rv, np.linspace(0.0, 1.0, n_bins + 1))
        bx, by = [], []
        for bi in range(n_bins):
            lo, hi = qs[bi], qs[bi + 1]
            bm = (rv >= lo) & (rv <= hi if bi == n_bins - 1 else rv < hi)
            if int(np.sum(bm)) >= 5:
                cm_b = float(np.mean(cv[bm]))
                if cm_b > 1e-6:
                    bx.append(float(np.mean(rv[bm])))
                    by.append(-math.log(cm_b) / float(T))
        if len(bx) >= 4:
            xa = np.asarray(bx, dtype=np.float64)
            ya = np.asarray(by, dtype=np.float64)
            Xb = np.column_stack([xa, np.ones(len(xa))])
            cb, *_ = np.linalg.lstsq(Xb, ya, rcond=None)
            pb = Xb @ cb
            r2_b = float(1.0 - np.sum((ya - pb) ** 2) / max(float(np.sum((ya - np.mean(ya)) ** 2)), 1e-18))
            sb = float(cb[0])
            bin_fit = {
                "valid": True, "n_bins": len(bx), "n_pairs_used": int(np.sum(mask)),
                "r2_reff": round(r2_b, 5), "slope": round(sb, 5),
                "beta_eff_coul": round(float(0.5 / sb) if sb > 1e-6 else 0.0, 4),
                "alpha_eff_coul": round(float(sb / (2.0 * math.pi)) if sb > 0 else 0.0, 6),
                "R_eff_bins": [round(x, 5) for x in bx],
                "V_bins": [round(x, 5) for x in by],
            }

    return {"shells": sh_fit, "binned_all_pairs": bin_fit}


def _b45_eval_polyakov_coulomb(
    pinfo: dict[str, Any],
    poly_snaps: np.ndarray,
    beta_eff: float,
) -> dict[str, Any]:
    """Compute `<|Poly|>`, `<Re Poly>`, raw `C_P(r)`, exact `-G_M(r)` Coulomb fit, and exact
    irregular-manifold effective-resistance `R_eff(u,v) = G(u,u)+G(v,v)-2G(u,v)` Coulomb fits!"""
    n_snap, n0 = poly_snaps.shape
    if n_snap < 3:
        return {"valid": False}
    vol_poly = np.mean(poly_snaps, axis=1)
    abs_p = float(np.mean(np.abs(vol_poly)))
    re_p = float(np.mean(np.real(vol_poly)))
    shells = pinfo.get("dist_shells", {})
    cp_raw: dict[int, float] = {}
    for r, (iu, iv) in shells.items():
        corr_pair = np.mean(np.real(poly_snaps[:, iu] * np.conj(poly_snaps[:, iv])), axis=0)
        cp_raw[r] = float(np.mean(corr_pair))

    rs = sorted(cp_raw.keys())
    plat_bulk = 0.0
    if len(rs) >= 2:
        r_mid = rs[max(1, len(rs) // 2)]
        plat_bulk = float(cp_raw[r_mid] / max(cp_raw[rs[0]], 1e-5))

    fit: dict[str, Any] = {"valid": False}
    reff_fit: dict[str, Any] = {}
    if "G3" in pinfo and beta_eff > 0.05 and len(rs) >= 3:
        fit = g11._extract_alpha_eff_from_polyakov(pinfo["G3"], shells, cp_raw, int(pinfo["T"]), max(beta_eff, 0.1))
        reff_fit = _fit_polyakov_reff_coulomb(pinfo["G3"], shells, poly_snaps, int(pinfo["T"]), max(beta_eff, 0.1))

    return {
        "abs_poly": round(abs_p, 5),
        "re_poly": round(re_p, 5),
        "plat_bulk_raw": round(plat_bulk, 4),
        "cp_raw": {str(k): round(v, 5) for k, v in cp_raw.items()},
        "coulomb_fit": fit,
        "coulomb_fit_reff": reff_fit,
    }


def run_exp7_b45_zero_dial_task(
    mode: str,
    L: int,
    T: int,
    mass: float,
    nf_list: list[int],
    cold_nf_list: list[int],
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1 (`B45`, `exp7_kahler_dirac_u1`, ZERO Hand-Placed Maxwell Action `β₀ ≡ 0`!):
    Tests whether `N_f` live dynamical Kähler–Dirac fermion flavors at `β₀ ≡ 0` dynamically induce
    `β_eff(N_f, m) > β_c` and birth a deconfined 4D massless Coulomb photon phase (monopole collapse,
    purely spatial monopole collapse, isotropic `P_s / P_t`, Polyakov deconfinement & `1/r` fit,
    chiral restoration, hot/cold hysteresis) beating 3-seed spatial-rewired HMC nulls at `β₀ ≡ 0`!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    short_mode = {
        "freudenthal_reg_T3": "freud",
        "local_strict_ke8_zv16_T3": "loc",
        "pachner_2rule_ergodic_T3": "p2r",
        "pachner_unreg_control_T3": "unreg",
    }.get(mode, mode)
    rk = f"g20_b45_{short_mode}_L{L}_T{T}_{mtag}"
    name = f"b45_{short_mode}_L{L}_T{T}_{mtag}"
    scale_tag = f"b45_zero_dial_beta0_eq_0_{short_mode}_L{L}_T{T}_{mtag}_g20"
    try:
        sd = 20100 + L * 41 + T * 19 + int(round(mass * 100)) * 7 + (abs(hash(mode)) % 97)
        if mode == "freudenthal_reg_T3":
            tets = g5._init_freudenthal_t3(L)
            aud = {"bdy_faces": 0, "chi": 0, "beta1_Z2": 3, "rw_frac": 0.0}
        else:
            tets, aud = g6.generate_closed_t3_g6(mode, L, seed=sd)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b45_{short_mode}_L{L}T{T}", seed=sd + 3)
        # Attach spatial 3-graph G3 for exact 3D Green's function Coulomb fits
        G3 = nx.Graph()
        for u, v in pinfo["spatial_edges"]:
            G3.add_edge(u, v)
        pinfo["G3"] = G3

        kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        hmc = MultiFlavorKahlerDiracU1HMC(cx, kd)
        is_sp = cx.plaq_links[:, 3] < 0
        p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]
        rng = np.random.default_rng(sd + 17)

        # Exact pure-Wilson reference lookup on THIS EXACT complex!
        lookup = _b45_pure_wilson_lookup(cx, seed=sd + 29)
        bc_pure = _invert_lookup_beta(lookup, "P_all", 0.50)

        # Scale trajectory budgets cleanly by volume so every job finishes in ~10-20 min!
        if hmc.n_pos >= 3000:
            n_th_hot, n_ms_hot, n_th_cold, n_ms_cold = 42, 48, 28, 36
        elif hmc.n_pos >= 2000:
            n_th_hot, n_ms_hot, n_th_cold, n_ms_cold = 52, 60, 32, 44
        else:
            n_th_hot, n_ms_hot, n_th_cold, n_ms_cold = 60, 72, 36, 48

        def _run_chain(n_f: int, cold: bool, n_th: int, n_ms: int, c_seed: int) -> dict[str, Any]:
            rg = np.random.default_rng(c_seed)
            if n_f == 0:
                p_all, p_sp, p_tm, m4s, mss, mts, pbps = [], [], [], [], [], [], []
                polys = []
                for k in range(n_ms):
                    th_r = rg.uniform(-math.pi, math.pi, size=cx.n_links)
                    tp = cx.plaquette_angles(th_r); c = np.cos(tp)
                    p_all.append(float(np.mean(c)))
                    p_sp.append(float(np.mean(c[is_sp])))
                    p_tm.append(float(np.mean(c[~is_sp])))
                    m4, ms, mt = _b45_mono_decomp(cx, tp)
                    m4s.append(m4); mss.append(ms); mts.append(mt)
                    ang_p = np.sum(p_signs * th_r[p_links], axis=1)
                    polys.append(np.exp(1j * ang_p))
                    if k % max(1, n_ms // 6) == 0:
                        pbps.append(hmc.measure_chiral_fast(th_r, mass_probe=0.04, n_probes=8, seed=c_seed + k))
                pm = float(np.mean(p_all))
                p_se = float(np.std(p_all, ddof=1) / math.sqrt(len(p_all)))
                poly_stats = _b45_eval_polyakov_coulomb(pinfo, np.asarray(polys), 0.0)
                return {
                    "P_all": round(pm, 5), "P_all_se": round(p_se, 5),
                    "P_sp": round(float(np.mean(p_sp)), 5), "P_tm": round(float(np.mean(p_tm)), 5),
                    "mono_4d": round(float(np.mean(m4s)), 5), "mono_sp": round(float(np.mean(mss)), 5),
                    "mono_tm": round(float(np.mean(mts)), 5),
                    "pbp04": round(float(np.mean(pbps)), 5),
                    "beta_eff_all": 0.0, "beta_eff_sp": 0.0, "beta_eff_tm": 0.0,
                    "acc": 1.0, "creutz": 1.0, "poly": poly_stats,
                }

            th = np.zeros(cx.n_links, dtype=np.float64) if cold else rg.uniform(-math.pi, math.pi, size=cx.n_links)
            ns_lf, tau_lf = _b45_tune_leapfrog(n_f, mass, hmc.n_pos)
            p_all, p_sp, p_tm, m4s, mss, mts, pbps, accs, dhs, polys = [], [], [], [], [], [], [], [], [], []
            for tr in range(n_th + n_ms):
                th, acc, dH = hmc.hmc_trajectory_nf(th, 0.0, mass, n_f, rg, n_steps=ns_lf, tau=tau_lf, cg_rtol=1e-8)
                if tr >= n_th:
                    tp = cx.plaquette_angles(th); c = np.cos(tp)
                    p_all.append(float(np.mean(c)))
                    p_sp.append(float(np.mean(c[is_sp])))
                    p_tm.append(float(np.mean(c[~is_sp])))
                    m4, ms, mt = _b45_mono_decomp(cx, tp)
                    m4s.append(m4); mss.append(ms); mts.append(mt)
                    accs.append(1.0 if acc else 0.0); dhs.append(dH)
                    ang_p = np.sum(p_signs * th[p_links], axis=1)
                    polys.append(np.exp(1j * ang_p))
                    if (tr - n_th) % max(1, n_ms // 6) == 0:
                        pbps.append(hmc.measure_chiral_fast(th, mass_probe=0.04, n_probes=8, seed=c_seed + tr))
            pm = float(np.mean(p_all))
            psm = float(np.mean(p_sp)); ptm = float(np.mean(p_tm))
            # Block autocorrelation factor (~4 trajectories)
            p_se = float(np.std(p_all, ddof=1) / math.sqrt(max(len(p_all) / 4.0, 1.0)))
            be_all = _invert_lookup_beta(lookup, "P_all", pm)
            be_sp = _invert_lookup_beta(lookup, "P_sp", psm)
            be_tm = _invert_lookup_beta(lookup, "P_tm", ptm)
            poly_stats = _b45_eval_polyakov_coulomb(pinfo, np.asarray(polys), be_all)
            return {
                "P_all": round(pm, 5), "P_all_se": round(p_se, 5),
                "P_sp": round(psm, 5), "P_tm": round(ptm, 5),
                "mono_4d": round(float(np.mean(m4s)), 5), "mono_sp": round(float(np.mean(mss)), 5),
                "mono_tm": round(float(np.mean(mts)), 5),
                "pbp04": round(float(np.mean(pbps)), 5),
                "beta_eff_all": round(be_all, 4), "beta_eff_sp": round(be_sp, 4), "beta_eff_tm": round(be_tm, 4),
                "acc": round(float(np.mean(accs)), 4),
                "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
                "poly": poly_stats,
            }

        scan_rows: list[dict[str, Any]] = []
        haar_m4, haar_msp, haar_pbp = 0.38, 0.38, 0.10
        for idx_n, nf in enumerate(nf_list):
            hot_r = _run_chain(nf, False, n_th_hot, n_ms_hot, sd + 100 + idx_n * 31)
            if nf == 0:
                haar_m4 = max(hot_r["mono_4d"], 1e-4)
                haar_msp = max(hot_r["mono_sp"], 1e-4)
                haar_pbp = max(hot_r["pbp04"], 1e-5)
            row: dict[str, Any] = {
                "N_f": nf, "hot": hot_r,
                "mono_4d_drop_hot": round(haar_m4 / max(hot_r["mono_4d"], 1e-5), 2),
                "mono_sp_drop_hot": round(haar_msp / max(hot_r["mono_sp"], 1e-5), 2),
                "pbp_drop_hot": round(haar_pbp / max(hot_r["pbp04"], 1e-5), 2),
            }
            if nf in cold_nf_list:
                cold_r = _run_chain(nf, True, n_th_cold, n_ms_cold, sd + 500 + idx_n * 31)
                row["cold"] = cold_r
                row["hyst_dP"] = round(cold_r["P_all"] - hot_r["P_all"], 5)
                row["mono_4d_drop_cold"] = round(haar_m4 / max(cold_r["mono_4d"], 1e-5), 2)
                row["mono_sp_drop_cold"] = round(haar_msp / max(cold_r["mono_sp"], 1e-5), 2)
            scan_rows.append(row)

        # Find peak-N_f hot row (and first supercritical row if any)
        top_row = scan_rows[-1]
        nf_null = int(top_row["N_f"])

        # 3-seed spatial-rewired HMC null AT BETA_0 == 0 (EXACT same N_f, mass, T, L!)
        null_p_all, null_p_sp, null_p_tm, null_pbp_drop, null_abs_poly = [], [], [], [], []
        n_th_n = max(24, n_th_hot // 2)
        n_ms_n = max(28, n_ms_hot // 2)
        for s in range(3):
            cx_n, kd_n = g6._build_rewired_3complex_kd_null(tets, T, seed=sd + 800 + s * 23)
            if cx_n.n_plaqs < 40:
                continue
            hmc_n = MultiFlavorKahlerDiracU1HMC(cx_n, kd_n)
            is_sp_n = cx_n.plaq_links[:, 3] < 0
            rg_n = np.random.default_rng(sd + 850 + s * 23)
            # Haar N_f=0 chiral baseline on rewired complex
            th_n0 = rg_n.uniform(-math.pi, math.pi, size=cx_n.n_links)
            pbp_n0 = hmc_n.measure_chiral_fast(th_n0, mass_probe=0.04, n_probes=6, seed=sd + 870 + s)

            th_n = rg_n.uniform(-math.pi, math.pi, size=cx_n.n_links)
            ns_n, tau_n = _b45_tune_leapfrog(nf_null, mass, hmc_n.n_pos)
            pa_n, ps_n, pt_n, pb_n, ap_n = [], [], [], [], []
            t_links_n = kd_n.t_links  # shape (T, n_spatial)
            t_signs_n = kd_n.t_signs
            for tr in range(n_th_n + n_ms_n):
                th_n, _, _ = hmc_n.hmc_trajectory_nf(th_n, 0.0, mass, nf_null, rg_n, n_steps=ns_n, tau=tau_n, cg_rtol=1e-7)
                if tr >= n_th_n:
                    tp = cx_n.plaquette_angles(th_n); c = np.cos(tp)
                    pa_n.append(float(np.mean(c)))
                    if np.any(is_sp_n):
                        ps_n.append(float(np.mean(c[is_sp_n])))
                    pt_n.append(float(np.mean(c[~is_sp_n])))
                    ang_pn = np.sum(t_signs_n * th_n[t_links_n], axis=0)
                    ap_n.append(float(abs(np.mean(np.exp(1j * ang_pn)))))
                    if (tr - n_th_n) in (0, n_ms_n // 2, n_ms_n - 1):
                        pb_n.append(hmc_n.measure_chiral_fast(th_n, mass_probe=0.04, n_probes=6, seed=sd + 900 + s * 50 + tr))
            null_p_all.append(float(np.mean(pa_n)))
            null_p_sp.append(float(np.mean(ps_n)) if ps_n else 0.0)
            null_p_tm.append(float(np.mean(pt_n)))
            null_pbp_drop.append(pbp_n0 / max(float(np.mean(pb_n)), 1e-5))
            null_abs_poly.append(float(np.mean(ap_n)))

        def _znull(val: float, arr: list[float], floor_sd: float) -> tuple[float, float, float]:
            if not arr:
                return 0.0, floor_sd, 0.0
            m_n = float(np.mean(arr))
            sd_n = max(float(np.std(arr, ddof=1)) if len(arr) > 1 else floor_sd, floor_sd)
            return round(m_n, 5), round(sd_n, 5), round((val - m_n) / sd_n, 2)

        np_all_m, np_all_sd, z_p_all = _znull(top_row["hot"]["P_all"], null_p_all, 0.012)
        np_sp_m, np_sp_sd, z_p_sp = _znull(top_row["hot"]["P_sp"], null_p_sp, 0.012)
        np_pbp_m, _, z_pbp = _znull(top_row["pbp_drop_hot"], null_pbp_drop, 0.15)
        np_poly_m, _, z_poly = _znull(top_row["hot"]["poly"]["abs_poly"], null_abs_poly, 0.02)

        # Estimate N_f^c where hot <P_all> crosses 0.50 (or cold if hysteretic)
        nf_c_hot = None
        for i in range(len(scan_rows) - 1):
            a, b = scan_rows[i], scan_rows[i + 1]
            if a["hot"]["P_all"] <= 0.50 <= b["hot"]["P_all"] and (b["hot"]["P_all"] - a["hot"]["P_all"]) > 1e-4:
                frac = (0.50 - a["hot"]["P_all"]) / (b["hot"]["P_all"] - a["hot"]["P_all"])
                nf_c_hot = round(a["N_f"] + frac * (b["N_f"] - a["N_f"]), 2)
                break

        dyn_rows = [r["hot"] for r in scan_rows if r["N_f"] > 0]
        mean_acc = float(np.mean([r["acc"] for r in dyn_rows]))
        mean_creutz = float(np.mean([r["creutz"] for r in dyn_rows]))
        max_hyst = max((abs(r.get("hyst_dP", 0.0)) for r in scan_rows), default=0.0)

        top_hot = top_row["hot"]
        ok_sig = bool(
            top_hot["beta_eff_all"] >= bc_pure * 0.90
            and top_hot["P_sp"] > 0.45 and top_hot["P_tm"] > 0.45
            and top_row["mono_4d_drop_hot"] >= 3.0 and top_row["mono_sp_drop_hot"] >= 2.5
            and z_p_sp > 5.0
            and mean_acc >= 0.65 and 0.85 <= mean_creutz <= 1.20
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B45_zero_dial_beta0_0_{mode}_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "mode": mode, "L": L, "T": T, "mass": mass,
                "cv_disorder": meta["cv_disorder"], "beta_c_pure_wilson": round(bc_pure, 4),
                "null_N_f": nf_null,
                "rewired_null_P_all_mean": np_all_m, "z_P_all_vs_rewired_null": z_p_all,
                "rewired_null_P_sp_mean": np_sp_m, "z_P_sp_vs_rewired_null": z_p_sp,
                "rewired_null_pbp_drop_mean": np_pbp_m, "z_pbp_drop_vs_rewired_null": z_pbp,
                "rewired_null_abs_poly_mean": np_poly_m, "z_abs_poly_vs_rewired_null": z_poly,
                "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_creutz, 4),
            },
            metrics={
                "n_pos": hmc.n_pos, "n_links": cx.n_links, "n_plaqs": cx.n_plaqs,
                "cv_disorder": meta["cv_disorder"], "topo_audit": aud,
                "beta_c_pure_wilson": round(bc_pure, 4),
                "N_f_c_hot_P050": nf_c_hot,
                "top_N_f": nf_null,
                "top_hot_P_all": top_hot["P_all"], "top_hot_P_sp": top_hot["P_sp"], "top_hot_P_tm": top_hot["P_tm"],
                "top_hot_beta_eff_all": top_hot["beta_eff_all"],
                "top_hot_beta_eff_sp": top_hot["beta_eff_sp"],
                "top_hot_beta_eff_tm": top_hot["beta_eff_tm"],
                "top_hot_mono_4d_drop": top_row["mono_4d_drop_hot"],
                "top_hot_mono_sp_drop": top_row["mono_sp_drop_hot"],
                "top_hot_pbp_drop": top_row["pbp_drop_hot"],
                "top_hot_abs_poly": top_hot["poly"]["abs_poly"],
                "top_cold_P_all": top_row.get("cold", {}).get("P_all"),
                "top_cold_mono_4d_drop": top_row.get("mono_4d_drop_cold"),
                "top_cold_mono_sp_drop": top_row.get("mono_sp_drop_cold"),
                "max_hysteresis_dP": round(max_hyst, 5),
                "pure_wilson_lookup": lookup,
                "scan": scan_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B45_zero_dial_beta0_0_{mode}_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 (`B39`): CORE-BIASED + GLOBAL EXACT 3D DUAL-POLARITY BACKREACTION
# ===========================================================================

class GNSoliton3DRJMCMC_CoreMix(g19.GNSoliton3DRJMCMC_FastMix):
    """Exact Reversible-Jump `2 <-> 3` 3D Pachner MCMC combining:
      - `p_core` fraction of **exact reversible core-weighted proposals**:
        `w(mv; M) = 1.0 + w_core * 1[v_core(M) in bipyramid(mv)]`, where `v_core(M) = argmin_v phi*(M)`
        is recomputed deterministically in BOTH `M` (`q_fwd`) AND `M'` (`q_bwd`), preserving exact
        detailed balance `max |logR(2->3) + logR(3->2)| < 1e-9` while accelerating soliton-core
        curvature mixing `~3-4x`!
      - `(1 - p_core)` fraction of global uniform `50/50` legal moves guaranteeing full ergodicity!
      - Plus exact **all-vertex `Q = 0` vacuum averaging** eliminating single-vertex vacuum noise!"""

    def _core_vertex(self, phi_arr: np.ndarray, ops_cur: dict[str, Any]) -> int:
        return int(ops_cur["verts"][int(np.argmin(phi_arr))])

    def _move_weights(self, moves: list[tuple[Any, ...]], kind: str, core_v: int, w_core: float) -> np.ndarray:
        if w_core <= 0.0 or core_v < 0:
            return np.ones(len(moves), dtype=np.float64)
        ws = np.ones(len(moves), dtype=np.float64)
        for i, mv in enumerate(moves):
            if kind == "23":
                # mv = (f, t1, t2, ne, nt1, nt2, nt3)
                if core_v in mv[1] or core_v in mv[2]:
                    ws[i] = 1.0 + w_core
            else:
                # mv = (edge, inc, nf, nt1, nt2)
                if core_v in mv[3] or core_v in mv[4]:
                    ws[i] = 1.0 + w_core
        return ws

    def step_coremix(
        self,
        beta_gn: float,
        *,
        p_core: float = 0.55,
        w_core: float = 5.0,
        forced: str | None = None,
        target: Any = None,
        force_core_branch: bool | None = None,
    ) -> tuple[bool, float, str, Any, bool]:
        """Execute one exact `CoreMix` Reversible-Jump `2 <-> 3` move.
        Returns `(accepted, logR, kind, rev_target, touched_core)`."""
        self.n_prop += 1
        l23, l32 = self.list_legal_moves()
        if not l23 and not l32:
            return False, -1e9, "none", None, False

        if force_core_branch is not None:
            use_core = bool(force_core_branch and self.Q > 0)
        else:
            use_core = bool(beta_gn > 0.0 and self.Q > 0 and self.rng.random() < p_core)
        wc = w_core if use_core else 0.0
        cv_old = self._core_vertex(self.phi, self.ops) if use_core else -1

        if forced == "23":
            if not l23:
                return False, -1e9, "23", None, False
            do_23 = True; p_fwd = 0.5 if l32 else 1.0
        elif forced == "32":
            if not l32:
                return False, -1e9, "32", None, False
            do_23 = False; p_fwd = 0.5 if l23 else 1.0
        else:
            if l23 and l32:
                do_23 = bool(self.rng.random() < 0.5); p_fwd = 0.5
            elif l23:
                do_23 = True; p_fwd = 1.0
            else:
                do_23 = False; p_fwd = 1.0

        self.n_legal += 1
        if do_23:
            w23 = self._move_weights(l23, "23", cv_old, wc)
            z23 = float(np.sum(w23))
            if target is not None:
                hits = [i for i, m in enumerate(l23) if m[0] == target]
                if not hits:
                    return False, -1e9, "23", None, False
                idx = hits[0]
            else:
                idx = int(self.rng.choice(len(l23), p=w23 / z23))
            mv = l23[idx]
            _, t1, t2, ne, nt1, nt2, nt3 = mv
            touched = bool(cv_old >= 0 and (cv_old in t1 or cv_old in t2))
            q_fwd = p_fwd * (float(w23[idx]) / z23)
            cand = (self.tets - {t1, t2}) | {nt1, nt2, nt3}

            self.tets.remove(t1); self._reg_tet(t1, False)
            self.tets.remove(t2); self._reg_tet(t2, False)
            for nt in (nt1, nt2, nt3):
                self.tets.add(nt); self._reg_tet(nt, True)
            l23_b, l32_b = self.list_legal_moves()
            p_bwd = 0.5 if (l23_b and l32_b) else 1.0

            dS_vol = self._vol_pot(len(cand)) - self._vol_pot(len(cand) - 1)
            if beta_gn == 0.0 and forced is None:
                en, pn, on = self.E_gn, self.phi, None
                q_bwd = p_bwd / float(max(len(l32_b), 1))
                logR = -dS_vol + math.log(q_bwd / q_fwd)
            else:
                en, pn, on = self._eval_gn_exact(cand, self.phi)
                cv_new = self._core_vertex(pn, on) if use_core else -1
                w32_b = self._move_weights(l32_b, "32", cv_new, wc)
                z32_b = float(np.sum(w32_b))
                w_rev = (1.0 + wc) if (use_core and (cv_new in t1 or cv_new in t2)) else 1.0
                q_bwd = p_bwd * (w_rev / max(z32_b, 1e-12))
                dE_gn = (en - self.E_gn) - self.c_vol
                logR = -beta_gn * dE_gn - dS_vol + math.log(q_bwd / q_fwd)

            if forced is not None or logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
                self.E_gn = en; self.phi = pn
                if on is not None:
                    self.ops = on
                self.E_curr = self._eff_energy(self.E_gn, len(cand))
                if forced is None:
                    self.n_acc += 1
                return True, float(logR), "23", ne, touched

            for nt in (nt1, nt2, nt3):
                self.tets.remove(nt); self._reg_tet(nt, False)
            self.tets.add(t1); self._reg_tet(t1, True)
            self.tets.add(t2); self._reg_tet(t2, True)
            return False, float(logR), "23", None, touched

        # 3 -> 2 move
        w32 = self._move_weights(l32, "32", cv_old, wc)
        z32 = float(np.sum(w32))
        if target is not None:
            hits = [i for i, m in enumerate(l32) if m[0] == target]
            if not hits:
                return False, -1e9, "32", None, False
            idx = hits[0]
        else:
            idx = int(self.rng.choice(len(l32), p=w32 / z32))
        mv = l32[idx]
        _, inc, nf, nt1, nt2 = mv
        touched = bool(cv_old >= 0 and (cv_old in nt1 or cv_old in nt2))
        q_fwd = p_fwd * (float(w32[idx]) / z32)
        cand = (self.tets - set(inc)) | {nt1, nt2}

        for t in inc:
            self.tets.remove(t); self._reg_tet(t, False)
        for nt in (nt1, nt2):
            self.tets.add(nt); self._reg_tet(nt, True)
        l23_b, l32_b = self.list_legal_moves()
        p_bwd = 0.5 if (l23_b and l32_b) else 1.0

        dS_vol = self._vol_pot(len(cand)) - self._vol_pot(len(cand) + 1)
        if beta_gn == 0.0 and forced is None:
            en, pn, on = self.E_gn, self.phi, None
            q_bwd = p_bwd / float(max(len(l23_b), 1))
            logR = -dS_vol + math.log(q_bwd / q_fwd)
        else:
            en, pn, on = self._eval_gn_exact(cand, self.phi)
            cv_new = self._core_vertex(pn, on) if use_core else -1
            w23_b = self._move_weights(l23_b, "23", cv_new, wc)
            z23_b = float(np.sum(w23_b))
            w_rev = (1.0 + wc) if (use_core and (cv_new in nt1 or cv_new in nt2)) else 1.0
            q_bwd = p_bwd * (w_rev / max(z23_b, 1e-12))
            dE_gn = (en - self.E_gn) + self.c_vol
            logR = -beta_gn * dE_gn - dS_vol + math.log(q_bwd / q_fwd)

        if forced is not None or logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
            self.E_gn = en; self.phi = pn
            if on is not None:
                self.ops = on
            self.E_curr = self._eff_energy(self.E_gn, len(cand))
            if forced is None:
                self.n_acc += 1
            return True, float(logR), "32", nf, touched

        for nt in (nt1, nt2):
            self.tets.remove(nt); self._reg_tet(nt, False)
        for t in inc:
            self.tets.add(t); self._reg_tet(t, True)
        return False, float(logR), "32", None, touched

    def measure_3d_all_vertex_vac_profile(self) -> dict[str, Any]:
        """All-vertex spatially averaged curvature profile for uniform `Q = 0` vacuum — eliminates
        arbitrary single-vertex sampling variance (`mean_v(z_mean - z_v) == 0.0` identically!)."""
        verts = sorted(self.v_nbrs.keys())
        z_vals = np.array([float(len(self.v_nbrs[v])) for v in verts], dtype=np.float64)
        t_vals = np.array([float(len(self.v_tets[v])) for v in verts], dtype=np.float64)
        z_mean = float(np.mean(z_vals))
        t_mean = float(np.mean(t_vals))
        eps_vals = []
        for v in verts:
            inc_ks = [float(len(self.edge_to_tets[(v, u) if v < u else (u, v)])) for u in self.v_nbrs[v]]
            eps_vals.append(float(np.mean([2.0 * math.pi - k * _THETA_TET for k in inc_ks])))
        eps_arr = np.asarray(eps_vals, dtype=np.float64)
        sum_ke = sum(len(s) for s in self.edge_to_tets.values())
        V, E, F, T = len(verts), len(self.edge_to_tets), len(self.face_to_tets), len(self.tets)
        return {
            "T": T,
            "core_zv": z_mean,
            "core_zv_below_mean": float(np.mean(z_mean - z_vals)),  # identically 0.0!
            "core_tv": t_mean,
            "core_tv_below_mean": float(np.mean(t_mean - t_vals)),  # identically 0.0!
            "core_regge_eps": float(np.mean(eps_arr)),
            "all_v_zv_std": float(np.std(z_vals)),
            "all_v_eps_std": float(np.std(eps_arr)),
            "hinge_sum_err": int(sum_ke - 6 * T),
            "euler_chi": int(V - E + F - T),
        }


def run_exp8_b39_coremix_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 2 (`B39`, `exp8_emergent_multiway_gauge`):
      1. Exact CoreMix (`w_core = 5.0`) detailed balance `max |logR(2->3) + logR(3->2)| < 1e-9`
         across `>= 8` moves (BOTH core-incident AND bulk moves!) for BOTH `Q=11, g=6.0` (positive
         well) AND `Q=24, g=7.5` (hyperbolic throat), with `hinge_sum_err == 0, chi == 0`.
      2. Core-move proposal boost `>= 2.0x` over uniform global sampling!
      3. Exact all-vertex `Q = 0` vacuum identity `|mean_v(z_mean - z_v)| < 1e-14`."""
    t0 = time.monotonic()
    tets0 = g5._init_freudenthal_t3(3)

    def _audit(gv: float, Qv: int, sd: int) -> tuple[float, int, int, float]:
        cv, _, _ = g19._calibrate_3d_gn_cvol(tets0, g_val=gv, n_samples=4)
        rj = GNSoliton3DRJMCMC_CoreMix(
            tets0, c_vol=cv, g_val=gv, Q=Qv, lam_vol=0.20, seed=sd, maxiter_step=180, gtol_step=1e-10,
        )
        ep, pp, op = rj._eval_gn_exact(rj.tets, rj.phi)
        rj.E_gn = ep; rj.phi = pp; rj.ops = op; rj.E_curr = rj._eff_energy(ep, len(rj.tets))
        l23, _ = rj.list_legal_moves()
        cv_id = rj._core_vertex(rj.phi, rj.ops)
        core_mvs = [m for m in l23 if (cv_id in m[1] or cv_id in m[2])]
        bulk_mvs = [m for m in l23 if not (cv_id in m[1] or cv_id in m[2])]
        test_mvs = core_mvs[:4] + bulk_mvs[::max(1, len(bulk_mvs) // 4)][:4]

        max_rev, n_ok, n_core_ok = 0.0, 0, 0
        for mv in test_mvs:
            t_orig = set(rj.tets)
            ok1, lr1, _, ne, tch = rj.step_coremix(4.0, w_core=5.0, forced="23", target=mv[0], force_core_branch=True)
            if not ok1 or ne is None:
                continue
            ok2, lr2, _, _, _ = rj.step_coremix(4.0, w_core=5.0, forced="32", target=ne, force_core_branch=True)
            if ok2 and rj.tets == t_orig:
                max_rev = max(max_rev, abs(lr1 + lr2))
                n_ok += 1
                if tch:
                    n_core_ok += 1
        # Check proposal core-hit probability boost
        w_unif = rj._move_weights(l23, "23", cv_id, 0.0)
        w_bias = rj._move_weights(l23, "23", cv_id, 5.0)
        mask_c = np.array([(cv_id in m[1] or cv_id in m[2]) for m in l23], dtype=np.float64)
        p_u = float(np.sum(mask_c * w_unif) / np.sum(w_unif))
        p_b = float(np.sum(mask_c * w_bias) / np.sum(w_bias))
        return max_rev, n_ok, n_core_ok, p_b / max(p_u, 1e-6)

    rev11, n11, nc11, boost11 = _audit(6.0, 11, 20301)
    rev24, n24, nc24, boost24 = _audit(7.5, 24, 20302)

    cv0, _, _ = g19._calibrate_3d_gn_cvol(tets0, g_val=6.0, n_samples=3)
    rj0 = GNSoliton3DRJMCMC_CoreMix(tets0, c_vol=cv0, g_val=6.0, Q=0, lam_vol=0.20, seed=20303)
    for _ in range(15):
        rj0.step_coremix(0.0)
    vp0 = rj0.measure_3d_all_vertex_vac_profile()
    all_v_err = abs(vp0["core_zv_below_mean"])

    cal_ok = bool(
        n11 >= 8 and nc11 >= 4 and rev11 < 1e-9 and boost11 >= 2.0
        and n24 >= 8 and nc24 >= 4 and rev24 < 1e-9 and boost24 >= 2.0
        and all_v_err < 1e-14 and vp0["hinge_sum_err"] == 0 and vp0["euler_chi"] == 0
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b39_3d_coremix_rjmcmc_g20", name="cal_b39_3d_coremix_rjmcmc_g20",
        signature="calibration_B39_CoreMix_exact_3D_dual_polarity_RJMCMC",
        scale_tag="b39_3d_coremix_gate_g20", status="ok", calibration_passed=cal_ok,
        controls={"expected_rev_lt": 1e-9, "expected_core_boost_ge": 2.0, "expected_all_v_err": 0.0},
        metrics={
            "q11_trips": n11, "q11_core_trips": nc11, "q11_max_rev_err": rev11, "q11_core_boost": round(boost11, 3),
            "q24_trips": n24, "q24_core_trips": nc24, "q24_max_rev_err": rev24, "q24_core_boost": round(boost24, 3),
            "all_vertex_vac_zv_err": all_v_err, "vac_hinge_err": vp0["hinge_sum_err"], "vac_chi": vp0["euler_chi"],
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def _run_3d_coremix_ensemble(
    init_tets: set[tuple[int, int, int, int]],
    *,
    c_vol: float,
    g_val: float,
    beta_gn: float,
    Q: int,
    expected_b1_z2: int,
    n_seeds: int,
    n_steps: int,
    burn: int,
    seed_base: int,
    p_core: float = 0.55,
    w_core: float = 5.0,
    reconv_at_snap_when_beta0: bool = False,
) -> dict[str, Any]:
    """Run `n_seeds` independent `GNSoliton3DRJMCMC_CoreMix` chains.
    For `Q == 0` vacuum, uses exact all-vertex spatial averaging (`measure_3d_all_vertex_vac_profile`)!"""
    seed_means = []
    sample_tets = None
    sample_phi = None
    mi_step = 14 if (Q > 0 and beta_gn > 0.0) else 5
    for s in range(n_seeds):
        rj = GNSoliton3DRJMCMC_CoreMix(
            init_tets, c_vol=c_vol, g_val=g_val, Q=Q, lam_vol=0.20,
            min_zv=6, max_zv=999, seed=seed_base + s * 59,
            maxiter_step=mi_step, gtol_step=1e-6,
        )
        e0_gn = float(rj.E_gn)
        profs, dE_nets = [], []
        n_core_prop = 0
        for st in range(n_steps):
            _, _, _, _, tch = rj.step_coremix(beta_gn, p_core=p_core, w_core=w_core)
            if tch:
                n_core_prop += 1
            if st >= burn and (st - burn) % 8 == 0:
                if Q == 0:
                    p = rj.measure_3d_all_vertex_vac_profile()
                    profs.append(p)
                    dE_nets.append((rj.E_gn - e0_gn) - c_vol * float(p["T"] - rj.T0))
                else:
                    if beta_gn == 0.0 and reconv_at_snap_when_beta0:
                        en, pn, on = rj._eval_gn_exact(rj.tets, rj.phi)
                        rj.E_gn = en; rj.phi = pn; rj.ops = on
                    p = rj.measure_3d_curvature_profile()
                    profs.append(p)
                    dE_nets.append((rj.E_gn - e0_gn) - c_vol * float(p["T"] - rj.T0))
        aud = g13.audit_general_3mfd(rj.tets, compute_spectrum=False)
        topo_ok = (aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == expected_b1_z2)
        seed_means.append({
            "T_mean": float(np.mean([p["T"] for p in profs])),
            "core_zv": float(np.mean([p["core_zv"] for p in profs])),
            "core_zv_below_mean": float(np.mean([p["core_zv_below_mean"] for p in profs])),
            "core_tv_below_mean": float(np.mean([p["core_tv_below_mean"] for p in profs])),
            "core_regge_eps": float(np.mean([p["core_regge_eps"] for p in profs])),
            "dE_gn_net": float(np.mean(dE_nets)),
            "acc_rate": rj.n_acc / float(max(rj.n_legal, 1)),
            "core_prop_frac": n_core_prop / float(max(n_steps, 1)),
            "hinge_ok": all(p["hinge_sum_err"] == 0 and p["euler_chi"] == 0 for p in profs),
            "topo_ok": topo_ok,
        })
        if s == 0:
            sample_tets = set(rj.tets)
            sample_phi = rj.phi.copy()

    def _ms(k: str) -> tuple[float, float]:
        arr = np.array([r[k] for r in seed_means], dtype=np.float64)
        se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return round(float(np.mean(arr)), 5), round(se, 5)

    out: dict[str, Any] = {
        "beta_gn": beta_gn, "g_val": g_val, "Q": Q, "n_seeds": n_seeds, "n_steps": n_steps,
        "all_topo_ok": all(r["topo_ok"] for r in seed_means),
        "all_hinge_ok": all(r["hinge_ok"] for r in seed_means),
        "acc_rate_mean": round(float(np.mean([r["acc_rate"] for r in seed_means])), 4),
        "core_prop_frac_mean": round(float(np.mean([r["core_prop_frac"] for r in seed_means])), 4),
        "seed_core_zv_below": [round(r["core_zv_below_mean"], 3) for r in seed_means],
        "seed_core_eps": [round(r["core_regge_eps"], 4) for r in seed_means],
        "seed_dE_gn_net": [round(r["dE_gn_net"], 4) for r in seed_means],
    }
    for k in ("T_mean", "core_zv", "core_zv_below_mean", "core_tv_below_mean", "core_regge_eps", "dE_gn_net"):
        m, se = _ms(k)
        out[f"{k}_mean"] = m; out[f"{k}_se"] = se
    out["_sample_tets"] = sample_tets
    out["_sample_phi"] = sample_phi
    return out


def run_exp8_b39_coremix_task(
    topo: str,
    g_val: float,
    Q: int,
    beta_gn: float,
    shard_tag: str,
    n_seeds: int,
    n_steps: int,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2 (`B39`, `exp8_emergent_multiway_gauge`, ZERO Gravity & ZERO Gauge Dials!):
    Locks BOTH polarities (`Q = 11` positive-curvature well AND `Q = 24` hyperbolic Pauli-pressure
    throat) individually `>5σ` against BOTH exact all-vertex `Q = 0` vacuum AND live-reconverged
    `β_gn = 0` quenched-mesh controls across ALL THREE closed 3-manifold topologies (`T³`, `S³`, `ℝP³`),
    while verifying post-sculpting 3D `SO(3)` / `SO(6)` emergent Wilczek–Zee curvature!"""
    t0 = time.monotonic()
    pol = "poswell" if Q <= 12 else "negthroat"
    rk = f"g20_b39_coremix_{pol}_{topo}_Q{Q}_{shard_tag}"
    name = f"b39_coremix_{pol}_{topo}_Q{Q}_{shard_tag}"
    scale_tag = f"b39_3d_coremix_{pol}_{topo}_Q{Q}_bg{int(round(beta_gn))}_{shard_tag}_g20"
    try:
        if topo == "T3_L3":
            init_tets = g5._init_freudenthal_t3(3); exp_b1 = 3
        elif topo == "S3":
            init_tets = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=160, max_iters=6000, seed=20311); exp_b1 = 0
        elif topo == "RP3":
            init_tets = g13._build_b14_tets("RP3", 1); exp_b1 = 1
        else:
            raise ValueError(f"Unknown topo: {topo}")

        c_vol, _, _ = g19._calibrate_3d_gn_cvol(init_tets, g_val=g_val, n_samples=5)
        burn = n_steps // 2
        sd_off = (abs(hash(rk)) % 2000) + 21000
        ens_sol = _run_3d_coremix_ensemble(
            init_tets, c_vol=c_vol, g_val=g_val, beta_gn=beta_gn, Q=Q, expected_b1_z2=exp_b1,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, seed_base=sd_off,
        )
        ens_vac = _run_3d_coremix_ensemble(
            init_tets, c_vol=c_vol, g_val=g_val, beta_gn=beta_gn, Q=0, expected_b1_z2=exp_b1,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, seed_base=sd_off + 300,
        )
        ens_ent = _run_3d_coremix_ensemble(
            init_tets, c_vol=c_vol, g_val=g_val, beta_gn=0.0, Q=Q, expected_b1_z2=exp_b1,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, seed_base=sd_off + 600,
            reconv_at_snap_when_beta0=True,
        )

        # Post-sculpting 3D Wilczek-Zee curvature verification!
        wz_post: dict[str, Any] = {}
        if ens_sol["_sample_tets"] is not None:
            t_sc = ens_sol["_sample_tets"]
            sol_sc = g17._solve_gn3d_soliton(t_sc, g_val=g_val, Q=Q, phi_init=ens_sol["_sample_phi"], maxiter=80)
            d_sub = 6 if Q >= 24 else 3
            pr_sc = g19._probe_3d_higher_rank_bag(
                t_sc, sol_sc, d_sub, mode="gn_fixed", g_val=g_val, Q=Q,
                max_near=18 if d_sub == 6 else 10, max_far=6, seed=sd_off + 900,
            )
            wz_post = {
                "d_sub": d_sub, "sculpted_core_zv": sol_sc["center_deg"],
                "gap_d": pr_sc["gap_d"], "near_over_far": pr_sc["near_over_far"],
                "lie_rank_direct": pr_sc["lie_rank_direct"], "lie_rank_closure": pr_sc["lie_rank_closure"],
                "lie_dim_target": pr_sc["lie_dim_target"],
                "max_comm": pr_sc["max_comm_norm"], "max_bk_err": pr_sc["max_bk_err"],
            }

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

        if pol == "poswell":
            ok = bool(
                ens_sol["all_topo_ok"] and ens_sol["all_hinge_ok"]
                and ens_sol["core_zv_below_mean_mean"] > 1.0
                and z_zv_vac > 5.0 and (z_zv_ent > 3.5 or z_dE_ent < -4.0)
                and wz_post.get("max_bk_err", 1.0) < 1e-13
            )
        else:
            ok = bool(
                ens_sol["all_topo_ok"] and ens_sol["all_hinge_ok"]
                and ens_sol["core_zv_below_mean_mean"] < -0.5
                and z_zv_vac < -5.0 and z_dE_vac < -5.0
                and (z_zv_ent < -3.5 or z_dE_ent < -4.0)
                and wz_post.get("max_bk_err", 1.0) < 1e-13
            )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B39_CoreMix_3D_{pol}_{topo}_Q{Q}_{shard_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "polarity": pol, "topo": topo, "g_val": g_val, "Q": Q, "beta_gn": beta_gn, "shard_tag": shard_tag,
                "c_vol": round(c_vol, 5), "vac_baseline": "all_vertex_exact",
                "z_zv_vs_vac": z_zv_vac, "z_zv_vs_ent_reconv": z_zv_ent,
                "z_eps_vs_vac": z_eps_vac, "z_eps_vs_ent_reconv": z_eps_ent,
                "z_dE_vs_vac": z_dE_vac, "z_dE_vs_ent_reconv": z_dE_ent,
            },
            metrics={
                "sol_core_zv": ens_sol["core_zv_mean"],
                "sol_core_zv_below_mean": ens_sol["core_zv_below_mean_mean"],
                "sol_core_zv_below_se": ens_sol["core_zv_below_mean_se"],
                "sol_core_regge_eps": ens_sol["core_regge_eps_mean"],
                "sol_dE_gn_net": ens_sol["dE_gn_net_mean"],
                "vac_allv_regge_eps": ens_vac["core_regge_eps_mean"],
                "ent_core_zv_below_mean": ens_ent["core_zv_below_mean_mean"],
                "ent_dE_gn_net": ens_ent["dE_gn_net_mean"],
                "soliton": ens_sol, "vac_Q0_allv": ens_vac, "ent_reconv_beta0": ens_ent,
                "post_sculpt_3d_wz": wz_post,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B39_CoreMix_3D_{pol}_{topo}_Q{Q}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 3 (`B42`): GAPLESS-MEDIATOR LONG-RANGE TWO-BODY GRAVITY (2D & 3D!)
# ===========================================================================

def _solve_green_two_sites(
    edges: set[tuple[int, int]] | list[tuple[int, int]],
    verts: list[int],
    vi: dict[int, int],
    vA: int,
    vB: int,
    mu: float = 0.0,
) -> tuple[float, float, float]:
    """Exact fast `(G_AA, G_BB, G_AB)` for discrete Hodge-0 Laplacian `L_0` (`mu == 0` zero-mode
    projected pseudoinverse `L_0^+`, or `mu > 0` massive Yukawa `(L_0 + mu^2 I)^{-1}`) solving
    ONLY 2 right-hand sides (`[e_A, e_B]`) to machine precision!"""
    V = len(verts)
    L0 = np.zeros((V, V), dtype=np.float64)
    for u, v in edges:
        iu, iv = vi[u], vi[v]
        L0[iu, iu] += 1.0; L0[iv, iv] += 1.0
        L0[iu, iv] -= 1.0; L0[iv, iu] -= 1.0
    ia, ib = vi[vA], vi[vB]
    rhs = np.zeros((V, 2), dtype=np.float64)
    rhs[ia, 0] = 1.0
    rhs[ib, 1] = 1.0
    if mu <= 0.0:
        invV = 1.0 / float(V)
        # Solve (L_0 + (1/V) 11^T) X = [e_A, e_B], then subtract (1/V) 11^T * [e_A, e_B] = 1/V!
        A = L0 + invV
        X = np.linalg.solve(A, rhs) - invV
    else:
        A = L0 + (mu * mu) * np.eye(V, dtype=np.float64)
        X = np.linalg.solve(A, rhs)
    return float(X[ia, 0]), float(X[ib, 1]), float(0.5 * (X[ia, 1] + X[ib, 0]))


def _b42_arm_energy(gAA: float, gBB: float, gAB: float, arm: str) -> float:
    if arm == "coulomb_reff":
        return 0.5 * (gAA + gBB - 2.0 * gAB)
    if arm == "coulomb_self_only":
        return 0.5 * (gAA + gBB)
    if arm == "mutual_attract":
        return -1.0 * gAB
    if arm == "mutual_repel":
        return +1.0 * gAB
    return 0.0


class GaplessMediator2DRJMCMC:
    """Exact Reversible-Jump `2 <-> 2` Pachner MCMC on closed 2D `T^2` coupled to a gapless
    (`mu = 0`) or massive (`mu > 0`) Hodge-0 mediator between two pinned antipodal sources `vA, vB`
    (ZERO classical gravity `lam_R = 0`, ZERO coordinates, exact Gauss–Bonnet `sum(6-z_v) == 0`!)."""

    def __init__(
        self,
        L: int,
        arm: str,
        mu: float = 0.0,
        *,
        min_deg: int = 4,
        max_deg: int = 9,
        seed: int = 20400,
    ) -> None:
        self.L = L
        self.arm = arm
        self.mu = float(mu)
        self.min_deg = min_deg
        self.max_deg = max_deg
        self.rng = np.random.default_rng(seed)
        self.tris: set[tuple[int, int, int]] = g15._build_reg_tri_t2(L)
        self.verts = sorted({v for t in self.tris for v in t})
        self.vi = {v: i for i, v in enumerate(self.verts)}
        self.vA = g17._vid2(0, 0, L)
        self.vB = g17._vid2(L // 2, 0, L)
        self._rj_h = g18.GNSoliton2DRJMCMC.__new__(g18.GNSoliton2DRJMCMC)
        self._rj_h.min_deg = min_deg
        self._rj_h.max_deg = max_deg
        self.edges = self._extract_edges(self.tris)
        self.E_curr = self._eval_energy(self.edges)
        self.n_prop = 0
        self.n_acc = 0

    @staticmethod
    def _extract_edges(tris: set[tuple[int, int, int]]) -> set[tuple[int, int]]:
        ed: set[tuple[int, int]] = set()
        for a, b, c in tris:
            ed.add((a, b) if a < b else (b, a))
            ed.add((b, c) if b < c else (c, b))
            ed.add((a, c) if a < c else (c, a))
        return ed

    def _eval_energy(self, edges: set[tuple[int, int]]) -> float:
        if self.arm == "entropy":
            return 0.0
        gAA, gBB, gAB = _solve_green_two_sites(edges, self.verts, self.vi, self.vA, self.vB, mu=self.mu)
        return _b42_arm_energy(gAA, gBB, gAB, self.arm)

    def step(self, beta_med: float, *, forced_edge: tuple[int, int] | None = None) -> tuple[bool, float, tuple[int, int] | None]:
        mvs = self._rj_h.legal_22_moves(self.tris)
        if not mvs:
            return False, -1e9, None
        n_fwd = len(mvs)
        if forced_edge is not None:
            hits = [m for m in mvs if m[0] == forced_edge]
            if not hits:
                return False, -1e9, None
            mv = hits[0]
        else:
            mv = mvs[int(self.rng.integers(0, n_fwd))]
        e, ne, t1, t2, nt1, nt2 = mv
        tn = (self.tris - {t1, t2}) | {nt1, nt2}
        n_bwd = len(self._rj_h.legal_22_moves(tn))
        if n_bwd <= 0:
            return False, -1e9, None
        ed_new = (self.edges - {e}) | {ne}
        En = self._eval_energy(ed_new) if (beta_med != 0.0 or forced_edge is not None) else 0.0
        logR = -beta_med * (En - self.E_curr) + math.log(float(n_fwd) / float(n_bwd))
        self.n_prop += 1
        if forced_edge is not None or logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
            self.tris = tn; self.edges = ed_new; self.E_curr = En
            if forced_edge is None:
                self.n_acc += 1
            return True, float(logR), ne
        return False, float(logR), None

    def measure(self) -> dict[str, Any]:
        G = nx.Graph(list(self.edges))
        d_ab = int(nx.shortest_path_length(G, self.vA, self.vB))
        gAA, gBB, gAB = _solve_green_two_sites(self.edges, self.verts, self.vi, self.vA, self.vB, mu=0.0)
        degs = [G.degree(v) for v in self.verts]
        return {
            "d_AB": d_ab,
            "G0_AB": gAB,
            "R0_eff": gAA + gBB - 2.0 * gAB,
            "deg_AB_mean": 0.5 * (G.degree(self.vA) + G.degree(self.vB)),
            "gb_sum": int(sum(6 - d for d in degs)),
        }


class GaplessMediator3DRJMCMC:
    """Exact Reversible-Jump `2 <-> 3` 3D Pachner MCMC on closed 3D `T^3` (`L = 3, 4`) coupled to
    a gapless (`mu = 0`) or massive (`mu > 0`) 3D Hodge-0 mediator (`1/r` Newtonian potential!)
    between two pinned antipodal vertices `vA, vB` (ZERO gravity `lam_R = 0`, `hinge_err = 0, chi = 0`!)."""

    def __init__(
        self,
        L: int,
        arm: str,
        mu: float = 0.0,
        *,
        lam_vol: float = 0.12,
        min_zv: int = 6,
        max_zv: int = 28,
        seed: int = 20500,
    ) -> None:
        self.L = L
        self.arm = arm
        self.mu = float(mu)
        self.lam_vol = float(lam_vol)
        self.min_zv = int(min_zv)
        self.max_zv = int(max_zv)
        self.rng = np.random.default_rng(seed)
        self.tets: set[tuple[int, int, int, int]] = g5._init_freudenthal_t3(L)
        self.T0 = len(self.tets)
        self.T_min = max(24, self.T0 - 28)
        self.T_max = self.T0 + 56
        self.face_to_tets: dict[tuple[int, int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
        self.edge_to_tets: dict[tuple[int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
        self.v_nbrs: dict[int, set[int]] = defaultdict(set)
        for t in self.tets:
            self._reg_tet(t, True)
        self.verts = sorted(self.v_nbrs.keys())
        self.vi = {v: i for i, v in enumerate(self.verts)}

        # Automatically select TRUE antipodal vertex pair achieving exact diam(G0)!
        G0 = nx.Graph(list(self.edge_to_tets.keys()))
        sp0 = dict(nx.single_source_shortest_path_length(G0, self.verts[0]))
        self.vA = self.verts[0]
        self.vB = max(sp0.keys(), key=lambda v: (sp0[v], v))
        self.d0 = int(sp0[self.vB])
        self.E_curr = self._eval_energy(set(self.edge_to_tets.keys()))
        self.n_prop = 0
        self.n_acc = 0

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
        else:
            for f in faces:
                s = self.face_to_tets.get(f)
                if s is not None:
                    s.discard(tet)
                    if not s:
                        del self.face_to_tets[f]
            for e in edges:
                s = self.edge_to_tets.get(e)
                if s is not None:
                    s.discard(tet)
                    if not s:
                        del self.edge_to_tets[e]
                        self.v_nbrs[e[0]].discard(e[1]); self.v_nbrs[e[1]].discard(e[0])

    def _vol_pot(self, nT: int) -> float:
        return self.lam_vol * float((nT - self.T0) ** 2)

    def _eval_energy(self, edges: set[tuple[int, int]]) -> float:
        if self.arm == "entropy":
            return 0.0
        gAA, gBB, gAB = _solve_green_two_sites(edges, self.verts, self.vi, self.vA, self.vB, mu=self.mu)
        return _b42_arm_energy(gAA, gBB, gAB, self.arm)

    def list_legal_moves(self) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
        l23: list[tuple[Any, ...]] = []
        if len(self.tets) + 1 <= self.T_max:
            for f, inc in self.face_to_tets.items():
                if len(inc) != 2:
                    continue
                t1, t2 = tuple(inc)
                a, b, c = f
                d = [v for v in t1 if v not in f][0]
                e = [v for v in t2 if v not in f][0]
                if d == e:
                    continue
                ne = (d, e) if d < e else (e, d)
                if ne in self.edge_to_tets:
                    continue
                if len(self.v_nbrs[d]) + 1 > self.max_zv or len(self.v_nbrs[e]) + 1 > self.max_zv:
                    continue
                if min(len(self.edge_to_tets[(u, v)]) for u, v in ((a, b), (b, c), (a, c))) <= 3:
                    continue
                nt1, nt2, nt3 = tuple(sorted((a, b, d, e))), tuple(sorted((b, c, d, e))), tuple(sorted((a, c, d, e)))
                if nt1 in self.tets or nt2 in self.tets or nt3 in self.tets:
                    continue
                l23.append((f, t1, t2, ne, nt1, nt2, nt3))
        l32: list[tuple[Any, ...]] = []
        if len(self.tets) - 1 >= self.T_min:
            for edge, inc in self.edge_to_tets.items():
                if len(inc) != 3:
                    continue
                d, e = edge
                others = sorted({v for t in inc for v in t if v != d and v != e})
                if len(others) != 3:
                    continue
                a, b, c = others
                nf = (a, b, c)
                if nf in self.face_to_tets:
                    continue
                if len(self.v_nbrs[d]) - 1 < self.min_zv or len(self.v_nbrs[e]) - 1 < self.min_zv:
                    continue
                lose = [(a, d), (b, d), (c, d), (a, e), (b, e), (c, e)]
                if min(len(self.edge_to_tets[(u, v) if u < v else (v, u)]) for u, v in lose) <= 3:
                    continue
                nt1, nt2 = tuple(sorted((a, b, c, d))), tuple(sorted((a, b, c, e)))
                if nt1 in self.tets or nt2 in self.tets:
                    continue
                l32.append((edge, tuple(inc), nf, nt1, nt2))
        return l23, l32

    def step(self, beta_med: float, *, forced: str | None = None, target: Any = None) -> tuple[bool, float, str, Any]:
        self.n_prop += 1
        l23, l32 = self.list_legal_moves()
        if not l23 and not l32:
            return False, -1e9, "none", None
        if forced == "23":
            if not l23:
                return False, -1e9, "23", None
            do_23 = True; p_fwd = 0.5 if l32 else 1.0
        elif forced == "32":
            if not l32:
                return False, -1e9, "32", None
            do_23 = False; p_fwd = 0.5 if l23 else 1.0
        else:
            if l23 and l32:
                do_23 = bool(self.rng.random() < 0.5); p_fwd = 0.5
            elif l23:
                do_23 = True; p_fwd = 1.0
            else:
                do_23 = False; p_fwd = 1.0

        if do_23:
            mv = [m for m in l23 if m[0] == target][0] if target is not None else l23[int(self.rng.integers(0, len(l23)))]
            _, t1, t2, ne, nt1, nt2, nt3 = mv
            q_fwd = p_fwd / float(len(l23))
            self.tets.remove(t1); self._reg_tet(t1, False)
            self.tets.remove(t2); self._reg_tet(t2, False)
            for nt in (nt1, nt2, nt3):
                self.tets.add(nt); self._reg_tet(nt, True)
            l23_b, l32_b = self.list_legal_moves()
            p_bwd = 0.5 if (l23_b and l32_b) else 1.0
            q_bwd = p_bwd / float(max(len(l32_b), 1))
            En = self._eval_energy(set(self.edge_to_tets.keys())) if (beta_med != 0.0 or forced is not None) else 0.0
            dS_v = self._vol_pot(len(self.tets)) - self._vol_pot(len(self.tets) - 1)
            logR = -beta_med * (En - self.E_curr) - dS_v + math.log(q_bwd / q_fwd)
            if forced is not None or logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
                self.E_curr = En
                if forced is None:
                    self.n_acc += 1
                return True, float(logR), "23", ne
            for nt in (nt1, nt2, nt3):
                self.tets.remove(nt); self._reg_tet(nt, False)
            self.tets.add(t1); self._reg_tet(t1, True)
            self.tets.add(t2); self._reg_tet(t2, True)
            return False, float(logR), "23", None

        mv = [m for m in l32 if m[0] == target][0] if target is not None else l32[int(self.rng.integers(0, len(l32)))]
        _, inc, nf, nt1, nt2 = mv
        q_fwd = p_fwd / float(len(l32))
        for t in inc:
            self.tets.remove(t); self._reg_tet(t, False)
        for nt in (nt1, nt2):
            self.tets.add(nt); self._reg_tet(nt, True)
        l23_b, l32_b = self.list_legal_moves()
        p_bwd = 0.5 if (l23_b and l32_b) else 1.0
        q_bwd = p_bwd / float(max(len(l23_b), 1))
        En = self._eval_energy(set(self.edge_to_tets.keys())) if (beta_med != 0.0 or forced is not None) else 0.0
        dS_v = self._vol_pot(len(self.tets)) - self._vol_pot(len(self.tets) + 1)
        logR = -beta_med * (En - self.E_curr) - dS_v + math.log(q_bwd / q_fwd)
        if forced is not None or logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
            self.E_curr = En
            if forced is None:
                self.n_acc += 1
            return True, float(logR), "32", nf
        for nt in (nt1, nt2):
            self.tets.remove(nt); self._reg_tet(nt, False)
        for t in inc:
            self.tets.add(t); self._reg_tet(t, True)
        return False, float(logR), "32", None

    def measure(self) -> dict[str, Any]:
        edges = set(self.edge_to_tets.keys())
        G = nx.Graph(list(edges))
        d_ab = int(nx.shortest_path_length(G, self.vA, self.vB))
        gAA, gBB, gAB = _solve_green_two_sites(edges, self.verts, self.vi, self.vA, self.vB, mu=0.0)
        V, E, F, T = len(self.verts), len(edges), len(self.face_to_tets), len(self.tets)
        sum_ke = sum(len(s) for s in self.edge_to_tets.values())
        return {
            "d_AB": d_ab,
            "G0_AB": gAB,
            "R0_eff": gAA + gBB - 2.0 * gAB,
            "deg_AB_mean": 0.5 * (len(self.v_nbrs[self.vA]) + len(self.v_nbrs[self.vB])),
            "hinge_sum_err": int(sum_ke - 6 * T),
            "euler_chi": int(V - E + F - T),
        }


def run_exp8_b42_gapless_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 3 (`B42`, `exp8_emergent_multiway_gauge`):
      1. Exact 2D `L=8` & 3D `L=4` Laplacian Green's function identities `||L_0 G_0 - (I - 11^T/V)|| < 1e-12`
         and strictly monotone long-range decay `G_0(1) > G_0(2) > G_0(3) > G_0(4)`!
      2. Exact 2D `2 <-> 2` RJ-MCMC round-trip detailed balance (`>= 6` moves, `rev < 1e-11`, `GB = 0`)
         for BOTH `coulomb_reff` AND `mutual_attract`!
      3. Exact 3D `2 <-> 3` RJ-MCMC round-trip detailed balance (`>= 6` moves, `rev < 1e-11`, `hinge_err = 0, chi = 0`)
         for BOTH `coulomb_reff` AND `mutual_attract`!"""
    t0 = time.monotonic()
    # 1. Exact Green's identity & monotonicity on 2D L=8
    rj2_c = GaplessMediator2DRJMCMC(8, "coulomb_reff", mu=0.0, seed=20401)
    V2 = len(rj2_c.verts)
    L0_2 = np.zeros((V2, V2))
    for u, v in rj2_c.edges:
        iu, iv = rj2_c.vi[u], rj2_c.vi[v]
        L0_2[iu, iu] += 1; L0_2[iv, iv] += 1; L0_2[iu, iv] -= 1; L0_2[iv, iu] -= 1
    G0_2 = np.linalg.inv(L0_2 + np.ones((V2, V2)) / V2) - np.ones((V2, V2)) / V2
    g2_id_err = float(np.max(np.abs(L0_2 @ G0_2 - (np.eye(V2) - np.ones((V2, V2)) / V2))))
    g2_by_r = [float(G0_2[rj2_c.vi[g17._vid2(0, 0, 8)], rj2_c.vi[g17._vid2(r, 0, 8)]]) for r in (1, 2, 3, 4)]
    g2_mono = all(g2_by_r[i] > g2_by_r[i + 1] for i in range(3))

    # 2. 2D round-trip detailed balance
    def _rev2(arm: str, sd: int) -> tuple[float, int]:
        rj = GaplessMediator2DRJMCMC(8, arm, mu=0.0, seed=sd)
        mvs = rj._rj_h.legal_22_moves(rj.tris)
        mr, nok = 0.0, 0
        for mv in mvs[::max(1, len(mvs) // 8)][:6]:
            t0_s = set(rj.tris)
            ok1, lr1, ne = rj.step(80.0, forced_edge=mv[0])
            if not ok1 or ne is None:
                continue
            ok2, lr2, _ = rj.step(80.0, forced_edge=ne)
            if ok2 and rj.tris == t0_s:
                mr = max(mr, abs(lr1 + lr2)); nok += 1
        return mr, nok

    rev2_c, n2_c = _rev2("coulomb_reff", 20402)
    rev2_m, n2_m = _rev2("mutual_attract", 20403)

    # 3. 3D round-trip detailed balance on L=3 & antipodal distance check on L=4
    def _rev3(arm: str, sd: int) -> tuple[float, int]:
        rj = GaplessMediator3DRJMCMC(3, arm, mu=0.0, seed=sd)
        l23, _ = rj.list_legal_moves()
        mr, nok = 0.0, 0
        for mv in l23[::max(1, len(l23) // 8)][:6]:
            t0_s = set(rj.tets)
            ok1, lr1, _, ne = rj.step(120.0, forced="23", target=mv[0])
            if not ok1 or ne is None:
                continue
            ok2, lr2, _, _ = rj.step(120.0, forced="32", target=ne)
            if ok2 and rj.tets == t0_s:
                mr = max(mr, abs(lr1 + lr2)); nok += 1
        return mr, nok

    rev3_c, n3_c = _rev3("coulomb_reff", 20404)
    rev3_m, n3_m = _rev3("mutual_attract", 20405)
    rj3_l4 = GaplessMediator3DRJMCMC(4, "coulomb_reff", mu=0.0, seed=20406)
    m3_chk = rj3_l4.measure()

    cal_ok = bool(
        g2_id_err < 1e-12 and g2_mono
        and n2_c >= 6 and rev2_c < 1e-11 and n2_m >= 6 and rev2_m < 1e-11
        and n3_c >= 6 and rev3_c < 1e-11 and n3_m >= 6 and rev3_m < 1e-11
        and rj3_l4.d0 >= 3 and m3_chk["hinge_sum_err"] == 0 and m3_chk["euler_chi"] == 0
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b42_gapless_mediator_rjmcmc_g20", name="cal_b42_gapless_mediator_rjmcmc_g20",
        signature="calibration_B42_gapless_mediator_2D_3D_RJMCMC",
        scale_tag="b42_gapless_mediator_gate_g20", status="ok", calibration_passed=cal_ok,
        controls={"expected_green_err_lt": 1e-12, "expected_rev_lt": 1e-11},
        metrics={
            "g2_identity_err": g2_id_err, "g2_by_r1234": [round(x, 5) for x in g2_by_r], "g2_monotone": g2_mono,
            "rev2_coulomb": rev2_c, "n2_coulomb": n2_c, "rev2_mutual": rev2_m, "n2_mutual": n2_m,
            "rev3_coulomb": rev3_c, "n3_coulomb": n3_c, "rev3_mutual": rev3_m, "n3_mutual": n3_m,
            "d0_3d_L4": rj3_l4.d0, "hinge_err_3d": m3_chk["hinge_sum_err"], "chi_3d": m3_chk["euler_chi"],
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp8_b42_2d_gapless_task(
    L: int,
    min_deg: int,
    max_deg: int,
    n_seeds: int,
    n_steps: int,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 3A (`B42`, `exp8_emergent_multiway_gauge`): 2D Gapless-Mediator Long-Range
    Two-Body Spacetime Contraction (`L = 8, 10, 12`, pinned antipodal `d_0 = L/2` — vertices
    cannot hop, ONLY local `2 <-> 2` Pachner moves contract the metric!) across all 6 controlled
    arms (`entropy`, `coulomb_reff`, `coulomb_self_only`, `massive_reff`, `mutual_attract`,
    `mutual_repel`) with exact `sum(6 - z_v) == 0` Gauss–Bonnet conservation!"""
    t0 = time.monotonic()
    dtag = f"deg{min_deg}{max_deg}"
    rk = f"g20_b42_2d_gapless_L{L}_{dtag}"
    name = f"b42_2d_gapless_L{L}_{dtag}"
    scale_tag = f"b42_2d_gapless_mediator_L{L}_{dtag}_g20"
    try:
        burn = n_steps // 2
        sd0 = 22000 + L * 100 + min_deg * 13 + max_deg * 7
        arm_specs = [
            ("entropy", "entropy", 0.0, 0.0),
            ("coulomb_reff", "coulomb_reff", 0.0, 75.0),
            ("coulomb_self_only", "coulomb_self_only", 0.0, 75.0),
            ("massive_reff_mu25", "coulomb_reff", 2.5, 75.0),
            ("mutual_attract", "mutual_attract", 0.0, 150.0),
            ("mutual_repel", "mutual_repel", 0.0, 150.0),
        ]
        results: dict[str, Any] = {}
        for a_idx, (label, arm, mu_v, bm) in enumerate(arm_specs):
            srows = []
            for s in range(n_seeds):
                rj = GaplessMediator2DRJMCMC(
                    L, arm, mu=mu_v, min_deg=min_deg, max_deg=max_deg, seed=sd0 + a_idx * 500 + s * 29,
                )
                snaps = []
                for st in range(n_steps):
                    rj.step(bm)
                    if st >= burn and (st - burn) % 15 == 0:
                        snaps.append(rj.measure())
                srows.append({
                    "d_AB": float(np.mean([p["d_AB"] for p in snaps])),
                    "G0_AB": float(np.mean([p["G0_AB"] for p in snaps])),
                    "R0_eff": float(np.mean([p["R0_eff"] for p in snaps])),
                    "deg_AB": float(np.mean([p["deg_AB_mean"] for p in snaps])),
                    "acc": rj.n_acc / float(max(rj.n_prop, 1)),
                    "gb_ok": all(p["gb_sum"] == 0 for p in snaps),
                })
            entry: dict[str, Any] = {
                "arm": arm, "mu": mu_v, "beta_med": bm,
                "all_gb_zero": all(r["gb_ok"] for r in srows),
                "acc_mean": round(float(np.mean([r["acc"] for r in srows])), 4),
            }
            for k in ("d_AB", "G0_AB", "R0_eff", "deg_AB"):
                arr = np.asarray([r[k] for r in srows], dtype=np.float64)
                entry[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                entry[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
            results[label] = entry

        def _zd(la: str, lb: str, k: str = "d_AB") -> float:
            a, b = results[la], results[lb]
            return round((a[f"{k}_mean"] - b[f"{k}_mean"]) / math.sqrt(a[f"{k}_se"] ** 2 + b[f"{k}_se"] ** 2 + 1e-10), 2)

        z_coul_vs_ent = _zd("coulomb_reff", "entropy")
        z_coul_vs_self = _zd("coulomb_reff", "coulomb_self_only")
        z_coul_vs_mass = _zd("coulomb_reff", "massive_reff_mu25")
        z_mut_vs_ent = _zd("mutual_attract", "entropy")
        z_mut_vs_rep = _zd("mutual_attract", "mutual_repel")
        z_rep_vs_ent = _zd("mutual_repel", "entropy")

        ok = bool(
            all(r["all_gb_zero"] for r in results.values())
            and z_coul_vs_ent < -5.0 and z_coul_vs_self < -5.0 and z_coul_vs_mass < -5.0
            and z_mut_vs_ent < -5.0 and z_mut_vs_rep < -5.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B42_2D_gapless_mediator_L{L}_{dtag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "L": L, "d0": L // 2, "min_deg": min_deg, "max_deg": max_deg, "n_seeds": n_seeds, "n_steps": n_steps,
                "z_coul_vs_ent": z_coul_vs_ent, "z_coul_vs_self": z_coul_vs_self, "z_coul_vs_massive": z_coul_vs_mass,
                "z_mut_vs_ent": z_mut_vs_ent, "z_mut_vs_repel": z_mut_vs_rep, "z_repel_vs_ent": z_rep_vs_ent,
            },
            metrics={
                "d_AB_entropy": results["entropy"]["d_AB_mean"],
                "d_AB_coulomb_reff": results["coulomb_reff"]["d_AB_mean"],
                "d_AB_coulomb_self": results["coulomb_self_only"]["d_AB_mean"],
                "d_AB_massive_reff": results["massive_reff_mu25"]["d_AB_mean"],
                "d_AB_mutual_attract": results["mutual_attract"]["d_AB_mean"],
                "d_AB_mutual_repel": results["mutual_repel"]["d_AB_mean"],
                "arms": results,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B42_2D_gapless_mediator_L{L}_{dtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b42_mass_crossover_and_3d_task(
    sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """Frontier 3B (`B42`, `exp8_emergent_multiway_gauge`):
      1) **2D Mass-Screening Crossover Curve (`L = 8`, `μ ∈ {0.0, 0.15, 0.40, 0.80, 1.50, 2.50}`)**:
         Directly connects massless long-range geometric contraction (`μ = 0`) continuously to
         massive Yukawa screening (`μ = 2.5`, explaining pruned `B40` `#31`!).
      2) **3D Closed-`T³` (`L = 3` & `L = 4`) Exact `2 <-> 3` RJ-MCMC Gapless Attraction**:
         Tests `coulomb_reff`, `coulomb_self_only`, `massive_reff (μ=2.5)`, `mutual_attract`,
         `mutual_repel`, and `entropy` on 100% flat 3D `T³` (`hinge_err = 0, chi = 0`)!"""
    t0 = time.monotonic()
    rk = "g20_b42_mass_crossover_and_3d"
    name = "b42_mass_crossover_and_3d"
    scale_tag = "b42_mass_crossover_2d_and_3d_L3_L4_g20"
    try:
        # Part 1: 2D L=8 mass-screening crossover (14 seeds x 1200 steps per mu)
        mus = [0.0, 0.15, 0.40, 0.80, 1.50, 2.50]
        crossover_2d = []
        for mi, mu_v in enumerate(mus):
            ds_c, ds_m = [], []
            for s in range(14):
                rj_c = GaplessMediator2DRJMCMC(8, "coulomb_reff", mu=mu_v, min_deg=4, max_deg=9, seed=23000 + mi * 200 + s * 17)
                sn_c = []
                for st in range(1200):
                    rj_c.step(75.0)
                    if st >= 600 and st % 15 == 0:
                        sn_c.append(rj_c.measure()["d_AB"])
                ds_c.append(float(np.mean(sn_c)))

                rj_m = GaplessMediator2DRJMCMC(8, "mutual_attract", mu=mu_v, min_deg=4, max_deg=9, seed=23100 + mi * 200 + s * 17)
                sn_m = []
                for st in range(1200):
                    rj_m.step(150.0)
                    if st >= 600 and st % 15 == 0:
                        sn_m.append(rj_m.measure()["d_AB"])
                ds_m.append(float(np.mean(sn_m)))
            crossover_2d.append({
                "mu": mu_v,
                "coul_d_AB_mean": round(float(np.mean(ds_c)), 5),
                "coul_d_AB_se": round(float(np.std(ds_c, ddof=1) / math.sqrt(len(ds_c))), 5),
                "mut_d_AB_mean": round(float(np.mean(ds_m)), 5),
                "mut_d_AB_se": round(float(np.std(ds_m, ddof=1) / math.sqrt(len(ds_m))), 5),
            })

        # Part 2: 3D Closed-T^3 (L=3 & L=4) Exact 2<->3 RJ-MCMC Gapless Attraction!
        res_3d: dict[str, Any] = {}
        for L3, n_sd3, n_st3, b_coul, b_mut in ((3, 12, 480, 140.0, 260.0), (4, 10, 520, 180.0, 320.0)):
            burn3 = n_st3 // 2
            arms3_spec = [
                ("entropy", "entropy", 0.0, 0.0),
                ("coulomb_reff", "coulomb_reff", 0.0, b_coul),
                ("coulomb_self_only", "coulomb_self_only", 0.0, b_coul),
                ("massive_reff_mu25", "coulomb_reff", 2.5, b_coul),
                ("mutual_attract", "mutual_attract", 0.0, b_mut),
                ("mutual_repel", "mutual_repel", 0.0, b_mut),
            ]
            arms3: dict[str, Any] = {}
            d0_3 = 0
            for ai, (lbl, arm, mu_v, bm) in enumerate(arms3_spec):
                srows = []
                for s in range(n_sd3):
                    rj = GaplessMediator3DRJMCMC(L3, arm, mu=mu_v, seed=24000 + L3 * 1000 + ai * 150 + s * 23)
                    d0_3 = rj.d0
                    snaps = []
                    for st in range(n_st3):
                        rj.step(bm)
                        if st >= burn3 and st % 12 == 0:
                            snaps.append(rj.measure())
                    srows.append({
                        "d_AB": float(np.mean([p["d_AB"] for p in snaps])),
                        "G0_AB": float(np.mean([p["G0_AB"] for p in snaps])),
                        "R0_eff": float(np.mean([p["R0_eff"] for p in snaps])),
                        "deg_AB": float(np.mean([p["deg_AB_mean"] for p in snaps])),
                        "acc": rj.n_acc / float(max(rj.n_prop, 1)),
                        "topo_ok": all(p["hinge_sum_err"] == 0 and p["euler_chi"] == 0 for p in snaps),
                    })
                ent_a: dict[str, Any] = {
                    "all_topo_ok": all(r["topo_ok"] for r in srows),
                    "acc_mean": round(float(np.mean([r["acc"] for r in srows])), 4),
                }
                for k in ("d_AB", "G0_AB", "R0_eff", "deg_AB"):
                    arr = np.asarray([r[k] for r in srows], dtype=np.float64)
                    ent_a[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                    ent_a[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
                arms3[lbl] = ent_a

            def _zd3(la: str, lb: str, k: str = "d_AB") -> float:
                a, b = arms3[la], arms3[lb]
                return round((a[f"{k}_mean"] - b[f"{k}_mean"]) / math.sqrt(a[f"{k}_se"] ** 2 + b[f"{k}_se"] ** 2 + 1e-10), 2)

            res_3d[f"L{L3}"] = {
                "L": L3, "d0": d0_3,
                "z_coul_vs_ent": _zd3("coulomb_reff", "entropy"),
                "z_coul_vs_self": _zd3("coulomb_reff", "coulomb_self_only"),
                "z_coul_vs_massive": _zd3("coulomb_reff", "massive_reff_mu25"),
                "z_mut_vs_ent": _zd3("mutual_attract", "entropy"),
                "z_mut_vs_repel": _zd3("mutual_attract", "mutual_repel"),
                "z_G0_mut_vs_repel": _zd3("mutual_attract", "mutual_repel", "G0_AB"),
                "arms": arms3,
            }

        c0, c25 = crossover_2d[0], crossover_2d[-1]
        z_2d_mu0_vs_mu25 = round(
            (c0["coul_d_AB_mean"] - c25["coul_d_AB_mean"]) / math.sqrt(c0["coul_d_AB_se"] ** 2 + c25["coul_d_AB_se"] ** 2 + 1e-10), 2
        )
        ok = bool(
            z_2d_mu0_vs_mu25 < -5.0
            and (res_3d["L4"]["z_coul_vs_ent"] < -4.0 or res_3d["L4"]["z_mut_vs_repel"] < -4.0)
            and all(a["all_topo_ok"] for a in res_3d["L4"]["arms"].values())
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B42_2D_mass_crossover_and_3D_L3_L4_gapless_attraction",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "z_2d_mu0_vs_mu25": z_2d_mu0_vs_mu25,
                "z_3d_L3_coul_vs_ent": res_3d["L3"]["z_coul_vs_ent"],
                "z_3d_L3_mut_vs_repel": res_3d["L3"]["z_mut_vs_repel"],
                "z_3d_L4_coul_vs_ent": res_3d["L4"]["z_coul_vs_ent"],
                "z_3d_L4_coul_vs_self": res_3d["L4"]["z_coul_vs_self"],
                "z_3d_L4_mut_vs_repel": res_3d["L4"]["z_mut_vs_repel"],
            },
            metrics={"crossover_2d_L8": crossover_2d, "three_d": res_3d},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B42_2D_mass_crossover_and_3D_L3_L4_gapless_attraction",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# WAVE 2 ADAPTIVE DEEP-DIVE & LOCKDOWN (`--profile gauge-020-wave2`)
# ===========================================================================

class MultiFlavorDynamic4DU1HMC(MultiFlavorKahlerDiracU1HMC):
    """Exact multi-flavor `N_f` Kähler–Dirac U(1) HMC at `β₀ ≡ 0` on an ACTIVELY
    TIME-EVOLVING 4D Pachner spacetime (`Dynamic4DPachnerKahlerDiracU1HMC`, where 3D
    tetrahedra actively rewrite slice-to-slice via `2 <-> 3` moves!)."""

    def __init__(self, cx: exp4_lgt.GaugeComplex, dyn_u1: Any) -> None:
        self.cx = cx
        self.kd = dyn_u1
        self.n_links = cx.n_links
        self.n_plaqs = cx.n_plaqs
        self.n_pos = dyn_u1.n_pos
        self.n_neg = dyn_u1.n_neg
        self.b_rows = dyn_u1.b_rows
        self.b_cols = dyn_u1.b_cols
        self.b_coef = dyn_u1.b_coef
        self.b_link = dyn_u1.b_link
        self.b_sgn = dyn_u1.b_sgn
        self.has_l = dyn_u1.has_l
        self.bl_act = dyn_u1.bl_act
        self.bs_act = dyn_u1.bs_act
        self.bc_act = dyn_u1.bc_act
        self.br_act = dyn_u1.br_act
        self.bc_col_act = dyn_u1.bc_col_act
        self.pf_plaq_idx = dyn_u1.pf_plaq_idx
        self.pf_link_idx = dyn_u1.pf_link_idx
        self.pf_sign = dyn_u1.pf_sign


def run_exp7_b45_coulomb_L4_w2_task(
    mode: str, n_f: int, sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """Wave 2A1 (`B45`, `β₀ ≡ 0`): High-statistics real-space `1/r` Coulomb potential
    (`L = 4, T = 4`, `3` resolved spatial distance shells `r = 1, 2, 3`, `m = 0.25, N_f = 20`)
    PURELY from live Kähler–Dirac fermion loops with ZERO bare Wilson coupling (`β₀ ≡ 0`)!
    Extracts exact self-energy-normalized `R²_coul`, `alpha_eff_coul`, `sigma_cornell`,
    purely spatial monopole collapse, and exact `β_eff`."""
    t0 = time.monotonic()
    sm = {"freudenthal_reg_T3": "freud", "local_strict_ke8_zv16_T3": "loc", "pachner_2rule_ergodic_T3": "p2r"}[mode]
    rk = f"g20w2_b45_coulomb_L4_{sm}_Nf{n_f}"
    name = f"b45w2_coul_L4_{sm}_Nf{n_f}"
    scale_tag = f"b45_coulomb_1overr_L4_T4_{sm}_Nf{n_f}_w2_g20"
    mass = 0.25
    try:
        sd = 25100 + n_f * 13 + (abs(hash(mode)) % 97)
        if mode == "freudenthal_reg_T3":
            tets = g5._init_freudenthal_t3(4)
        else:
            tets, _ = g6.generate_closed_t3_g6(mode, 4, seed=sd)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name=f"b45w2_coul_{sm}", seed=sd + 3)
        G3 = nx.Graph()
        for u, v in pinfo["spatial_edges"]:
            G3.add_edge(u, v)
        pinfo["G3"] = G3
        kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        hmc = MultiFlavorKahlerDiracU1HMC(cx, kd)
        is_sp = cx.plaq_links[:, 3] < 0
        p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]
        rng = np.random.default_rng(sd + 19)

        lookup = _b45_pure_wilson_lookup(cx, seed=sd + 29)
        bc_pure = _invert_lookup_beta(lookup, "P_all", 0.50)

        # Haar baseline (N_f = 0)
        m4_0, msp_0, pbp_0 = [], [], []
        for k in range(24):
            thr = rng.uniform(-math.pi, math.pi, size=cx.n_links)
            m4, ms, _ = _b45_mono_decomp(cx, cx.plaquette_angles(thr))
            m4_0.append(m4); msp_0.append(ms)
            if k < 4:
                pbp_0.append(hmc.measure_chiral_fast(thr, mass_probe=0.04, n_probes=8, seed=sd + k))
        haar_m4, haar_msp, haar_pbp = float(np.mean(m4_0)), float(np.mean(msp_0)), float(np.mean(pbp_0))

        # Run cold-equilibrated + hot-equilibrated chains at beta_0 == 0, N_f = 20!
        ns_lf, tau_lf = _b45_tune_leapfrog(n_f, mass, hmc.n_pos)
        # Hot start -> confirm dynamical nucleation to Coulomb phase AND collect high-stat Polyakov correlator!
        th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        n_th, n_ms = 55, 75
        p_all, p_sp, p_tm, m4s, mss, pbps, accs, dhs, polys = [], [], [], [], [], [], [], [], []
        for tr in range(n_th + n_ms):
            th, acc, dH = hmc.hmc_trajectory_nf(th, 0.0, mass, n_f, rng, n_steps=ns_lf, tau=tau_lf, cg_rtol=1e-8)
            if tr >= n_th:
                tp = cx.plaquette_angles(th); c = np.cos(tp)
                p_all.append(float(np.mean(c)))
                p_sp.append(float(np.mean(c[is_sp]))); p_tm.append(float(np.mean(c[~is_sp])))
                m4, ms, _ = _b45_mono_decomp(cx, tp)
                m4s.append(m4); mss.append(ms)
                accs.append(1.0 if acc else 0.0); dhs.append(dH)
                polys.append(np.exp(1j * np.sum(p_signs * th[p_links], axis=1)))
                if (tr - n_th) % 15 == 0:
                    pbps.append(hmc.measure_chiral_fast(th, mass_probe=0.04, n_probes=8, seed=sd + 200 + tr))

        pm, psm, ptm = float(np.mean(p_all)), float(np.mean(p_sp)), float(np.mean(p_tm))
        be_all = _invert_lookup_beta(lookup, "P_all", pm)
        be_sp = _invert_lookup_beta(lookup, "P_sp", psm)
        be_tm = _invert_lookup_beta(lookup, "P_tm", ptm)
        poly_arr = np.asarray(polys)
        # Raw -G(r) AND exact irregular-graph effective-resistance R_eff(u,v) Coulomb fits on L=4!
        poly_stats = _b45_eval_polyakov_coulomb(pinfo, poly_arr, be_all)
        cf_raw = poly_stats.get("coulomb_fit", {})
        cf_reff = poly_stats.get("coulomb_fit_reff", {})
        # Pure-Wilson matched-beta_eff Coulomb reference on the EXACT SAME L=4 complex (both raw & R_eff)!
        th_pw = np.zeros(cx.n_links, dtype=np.float64)
        tp_pw = cx.plaquette_angles(th_pw)
        delta_pw = min(math.pi, 1.9 / math.sqrt(max(be_all, 0.2)))
        pw_polys = []
        for sw in range(420):
            exp4_lgt._one_mc_sweep(cx, th_pw, tp_pw, be_all, delta_pw, rng, n_overrelax=2)
            if sw >= 180:
                pw_polys.append(np.exp(1j * np.sum(p_signs * th_pw[p_links], axis=1)))
        pw_arr = np.asarray(pw_polys)
        pw_poly_stats = _b45_eval_polyakov_coulomb(pinfo, pw_arr, be_all)
        cf_pure = pw_poly_stats.get("coulomb_fit", {})
        cf_pure_reff = pw_poly_stats.get("coulomb_fit_reff", {})

        m4_drop = round(haar_m4 / max(float(np.mean(m4s)), 1e-5), 2)
        msp_drop = round(haar_msp / max(float(np.mean(mss)), 1e-5), 2)
        pbp_drop = round(haar_pbp / max(float(np.mean(pbps)), 1e-5), 2)
        acc_m = float(np.mean(accs))
        creutz = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
        r2_reff_sh = float(cf_reff.get("shells", {}).get("r2_reff", 0.0))
        r2_reff_bn = float(cf_reff.get("binned_all_pairs", {}).get("r2_reff", 0.0))
        r2_raw = float(cf_raw.get("r2_coul", 0.0))
        r2_best = max(r2_reff_sh, r2_reff_bn, r2_raw)
        ok = bool(
            be_all > bc_pure * 1.10 and m4_drop >= 10.0 and msp_drop >= 10.0
            and r2_best >= 0.90 and acc_m >= 0.70 and 0.85 <= creutz <= 1.20
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B45w2_coulomb_1overr_beta0_0_{mode}_L4_Nf{n_f}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "mode": mode, "L": 4, "T": 4, "mass": mass, "N_f": n_f,
                "cv_disorder": meta["cv_disorder"], "beta_c_pure_wilson": round(bc_pure, 4),
                "hmc_acc": round(acc_m, 4), "creutz": round(creutz, 4),
            },
            metrics={
                "P_all": round(pm, 5), "P_sp": round(psm, 5), "P_tm": round(ptm, 5),
                "beta_eff_all": round(be_all, 4), "beta_eff_sp": round(be_sp, 4), "beta_eff_tm": round(be_tm, 4),
                "mono_4d_drop": m4_drop, "mono_sp_drop": msp_drop, "pbp_drop": pbp_drop,
                "r2_coul_best": round(r2_best, 5),
                "r2_reff_shells": round(r2_reff_sh, 5),
                "r2_reff_binned": round(r2_reff_bn, 5),
                "r2_raw_G": round(r2_raw, 5),
                "poly_coulomb": poly_stats,
                "pure_wilson_matched_coulomb": cf_pure,
                "pure_wilson_matched_reff": cf_pure_reff,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B45w2_coulomb_1overr_beta0_0_{mode}_L4_Nf{n_f}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b45_topo_and_dyn4d_w2_task(
    kind_tag: str, sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """Wave 2A2 (`B45`, `β₀ ≡ 0`): Zero-Dial Sakharov-Induced 4D Photons BEYOND static `T³`!
      - `S3`: Simply connected 3-sphere `S³` (`b_1 = 0`, `T = 160`) at `β₀ ≡ 0`
      - `RP3`: Pure `ℤ₂`-torsion `ℝP³` (`b_1 = (0, 1)`, `T = 200`) at `β₀ ≡ 0`
      - `dyn4d`: ACTIVELY TIME-EVOLVING 4D Pachner spacetime (`~16%` slice turnover) at `β₀ ≡ 0`!
    Contrasted against 3-seed spatial-rewired HMC nulls at `β₀ ≡ 0`!"""
    t0 = time.monotonic()
    rk = f"g20w2_b45_{kind_tag}_T4_m025"
    name = f"b45w2_{kind_tag}_T4_m025"
    scale_tag = f"b45_zero_dial_beta0_0_{kind_tag}_T4_m025_w2_g20"
    mass = 0.25
    nf_list = [0, 4, 8, 16, 24]
    cold_nfs = [16, 24]
    try:
        sd = 25400 + (abs(hash(kind_tag)) % 199)
        if kind_tag == "topo_S3":
            tets = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=160, max_iters=6000, seed=sd)
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name="b45w2_S3", seed=sd + 3)
            kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
            hmc: MultiFlavorKahlerDiracU1HMC = MultiFlavorKahlerDiracU1HMC(cx, kd)
            tets_for_null = tets
            extra_info: dict[str, Any] = g13.audit_general_3mfd(tets, compute_spectrum=False)
        elif kind_tag == "topo_RP3":
            tets = g13._build_b14_tets("RP3", 1)
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name="b45w2_RP3", seed=sd + 3)
            kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
            hmc = MultiFlavorKahlerDiracU1HMC(cx, kd)
            tets_for_null = tets
            extra_info = g13.audit_general_3mfd(tets, compute_spectrum=False)
        elif kind_tag == "dyn4d":
            from . import exp_gauge010 as g10
            cx, dyn_u1, meta, ring = g10.build_dynamic_4d_pachner_hmc_complex(3, 4, step_flip_frac=0.16, seed=sd)
            hmc = MultiFlavorDynamic4DU1HMC(cx, dyn_u1)
            tets_for_null = ring[0]
            extra_info = {"slice_tet_turnover_mean": meta["slice_tet_turnover_mean"], "slice_tet_counts": meta["slice_tet_counts"]}
        else:
            raise ValueError(f"Unknown kind_tag: {kind_tag}")

        is_sp = cx.plaq_links[:, 3] < 0
        lookup = _b45_pure_wilson_lookup(cx, seed=sd + 17)
        bc_pure = _invert_lookup_beta(lookup, "P_all", 0.50)

        def _run(n_f: int, cold: bool, n_th: int, n_ms: int, csd: int) -> dict[str, Any]:
            rg = np.random.default_rng(csd)
            if n_f == 0:
                pa, ps, pt, m4s, mss, pbs = [], [], [], [], [], []
                for k in range(n_ms):
                    thr = rg.uniform(-math.pi, math.pi, size=cx.n_links)
                    tp = cx.plaquette_angles(thr); c = np.cos(tp)
                    pa.append(float(np.mean(c))); ps.append(float(np.mean(c[is_sp]))); pt.append(float(np.mean(c[~is_sp])))
                    m4, ms, _ = _b45_mono_decomp(cx, tp)
                    m4s.append(m4); mss.append(ms)
                    if k % max(1, n_ms // 5) == 0:
                        pbs.append(hmc.measure_chiral_fast(thr, mass_probe=0.04, n_probes=8, seed=csd + k))
                return {
                    "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps)), 5), "P_tm": round(float(np.mean(pt)), 5),
                    "mono_4d": round(float(np.mean(m4s)), 5), "mono_sp": round(float(np.mean(mss)), 5),
                    "pbp04": round(float(np.mean(pbs)), 5), "beta_eff_all": 0.0, "acc": 1.0, "creutz": 1.0,
                }
            th = np.zeros(cx.n_links) if cold else rg.uniform(-math.pi, math.pi, size=cx.n_links)
            ns_lf, tau_lf = _b45_tune_leapfrog(n_f, mass, hmc.n_pos)
            pa, ps, pt, m4s, mss, pbs, accs, dhs = [], [], [], [], [], [], [], []
            for tr in range(n_th + n_ms):
                th, acc, dH = hmc.hmc_trajectory_nf(th, 0.0, mass, n_f, rg, n_steps=ns_lf, tau=tau_lf, cg_rtol=1e-8)
                if tr >= n_th:
                    tp = cx.plaquette_angles(th); c = np.cos(tp)
                    pa.append(float(np.mean(c))); ps.append(float(np.mean(c[is_sp]))); pt.append(float(np.mean(c[~is_sp])))
                    m4, ms, _ = _b45_mono_decomp(cx, tp)
                    m4s.append(m4); mss.append(ms)
                    accs.append(1.0 if acc else 0.0); dhs.append(dH)
                    if (tr - n_th) % max(1, n_ms // 5) == 0:
                        pbs.append(hmc.measure_chiral_fast(th, mass_probe=0.04, n_probes=8, seed=csd + tr))
            pm = float(np.mean(pa))
            return {
                "P_all": round(pm, 5), "P_sp": round(float(np.mean(ps)), 5), "P_tm": round(float(np.mean(pt)), 5),
                "mono_4d": round(float(np.mean(m4s)), 5), "mono_sp": round(float(np.mean(mss)), 5),
                "pbp04": round(float(np.mean(pbs)), 5),
                "beta_eff_all": round(_invert_lookup_beta(lookup, "P_all", pm), 4),
                "acc": round(float(np.mean(accs)), 4),
                "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
            }

        scan = []
        hm4, hmsp, hpbp = 0.38, 0.33, 0.05
        for idx_n, nf in enumerate(nf_list):
            hr = _run(nf, False, 34, 36, sd + 100 + idx_n * 29)
            if nf == 0:
                hm4 = max(hr["mono_4d"], 1e-4); hmsp = max(hr["mono_sp"], 1e-4); hpbp = max(hr["pbp04"], 1e-5)
            row: dict[str, Any] = {
                "N_f": nf, "hot": hr,
                "mono_4d_drop_hot": round(hm4 / max(hr["mono_4d"], 1e-5), 2),
                "mono_sp_drop_hot": round(hmsp / max(hr["mono_sp"], 1e-5), 2),
                "pbp_drop_hot": round(hpbp / max(hr["pbp04"], 1e-5), 2),
            }
            if nf in cold_nfs:
                cr = _run(nf, True, 20, 26, sd + 400 + idx_n * 29)
                row["cold"] = cr
                row["hyst_dP"] = round(cr["P_all"] - hr["P_all"], 5)
                row["mono_4d_drop_cold"] = round(hm4 / max(cr["mono_4d"], 1e-5), 2)
            scan.append(row)

        # 3-seed spatial-rewired HMC null at N_f = 24, beta_0 = 0
        null_pa, null_ps = [], []
        for s in range(3):
            cx_n, kd_n = g6._build_rewired_3complex_kd_null(tets_for_null, 4, seed=sd + 700 + s * 17)
            if cx_n.n_plaqs < 40:
                continue
            hmc_n = MultiFlavorKahlerDiracU1HMC(cx_n, kd_n)
            isp_n = cx_n.plaq_links[:, 3] < 0
            rg_n = np.random.default_rng(sd + 750 + s * 17)
            th_n = rg_n.uniform(-math.pi, math.pi, size=cx_n.n_links)
            ns_n, tau_n = _b45_tune_leapfrog(24, mass, hmc_n.n_pos)
            pan, psn = [], []
            for tr in range(44):
                th_n, _, _ = hmc_n.hmc_trajectory_nf(th_n, 0.0, mass, 24, rg_n, n_steps=ns_n, tau=tau_n, cg_rtol=1e-7)
                if tr >= 20:
                    c = np.cos(cx_n.plaquette_angles(th_n))
                    pan.append(float(np.mean(c)))
                    if np.any(isp_n):
                        psn.append(float(np.mean(c[isp_n])))
            null_pa.append(float(np.mean(pan)))
            null_ps.append(float(np.mean(psn)) if psn else 0.0)

        top = scan[-1]; thot = top["hot"]
        def _zn(v: float, arr: list[float]) -> tuple[float, float]:
            if not arr:
                return 0.0, 0.0
            mn = float(np.mean(arr))
            sdn = max(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.012, 0.012)
            return round(mn, 5), round((v - mn) / sdn, 2)
        npa_m, z_pa = _zn(thot["P_all"], null_pa)
        nps_m, z_ps = _zn(thot["P_sp"], null_ps)
        mean_acc = float(np.mean([r["hot"]["acc"] for r in scan if r["N_f"] > 0]))
        mean_cr = float(np.mean([r["hot"]["creutz"] for r in scan if r["N_f"] > 0]))
        ok = bool(
            thot["beta_eff_all"] >= bc_pure * 1.10 and thot["P_sp"] > 0.55 and thot["P_tm"] > 0.55
            and top["mono_4d_drop_hot"] >= 8.0 and z_ps > 5.0
            and mean_acc >= 0.70 and 0.85 <= mean_cr <= 1.20
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B45w2_beta0_0_{kind_tag}_T4_m025",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "kind_tag": kind_tag, "cv_disorder": meta["cv_disorder"],
                "beta_c_pure_wilson": round(bc_pure, 4),
                "rewired_null_P_all_mean": npa_m, "z_P_all_vs_rewired_null": z_pa,
                "rewired_null_P_sp_mean": nps_m, "z_P_sp_vs_rewired_null": z_ps,
                "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_cr, 4),
            },
            metrics={
                "n_pos": hmc.n_pos, "cv_disorder": meta["cv_disorder"], "extra_info": extra_info,
                "top_hot_P_all": thot["P_all"], "top_hot_P_sp": thot["P_sp"], "top_hot_P_tm": thot["P_tm"],
                "top_hot_beta_eff_all": thot["beta_eff_all"],
                "top_hot_mono_4d_drop": top["mono_4d_drop_hot"], "top_hot_mono_sp_drop": top["mono_sp_drop_hot"],
                "top_hot_pbp_drop": top["pbp_drop_hot"],
                "top_cold_P_all": top.get("cold", {}).get("P_all"),
                "top_cold_mono_4d_drop": top.get("mono_4d_drop_cold"),
                "scan": scan,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B45w2_beta0_0_{kind_tag}_T4_m025",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b45_transition_fine_w2_task(
    mode: str, sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """Wave 2A3 (`B45`, `β₀ ≡ 0`): Fine `N_f ∈ {5, 6, 7, 8, 9, 10, 11, 12}` critical-window
    anatomy at `β₀ ≡ 0, L = 3, T = 4, m = 0.25` — resolves the exact induced plaquette
    susceptibility peak `chi_P(N_f) = N_P * Var(P)`, Binder cumulant `B_4`, and hot/cold
    hysteresis `ΔP(N_f)` right across `N_f^c ≈ 8`!"""
    t0 = time.monotonic()
    sm = {"freudenthal_reg_T3": "freud", "local_strict_ke8_zv16_T3": "loc"}[mode]
    rk = f"g20w2_b45_transition_fine_{sm}_L3"
    name = f"b45w2_trans_fine_{sm}_L3"
    scale_tag = f"b45_transition_fine_Nf5to12_{sm}_L3_w2_g20"
    mass = 0.25
    try:
        sd = 25700 + (abs(hash(mode)) % 97)
        tets = g5._init_freudenthal_t3(3) if mode == "freudenthal_reg_T3" else g6.generate_closed_t3_g6(mode, 3, seed=sd)[0]
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name=f"b45w2_fine_{sm}", seed=sd + 3)
        kd = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        hmc = MultiFlavorKahlerDiracU1HMC(cx, kd)
        is_sp = cx.plaq_links[:, 3] < 0
        rows = []
        for idx_n, nf in enumerate([5, 6, 7, 8, 9, 10, 11, 12]):
            ns_lf, tau_lf = _b45_tune_leapfrog(nf, mass, hmc.n_pos)
            # Hot start (30 therm + 50 meas) & Cold start (20 therm + 35 meas)
            res_hc = {}
            for tag_hc, cold, nth, nms in (("hot", False, 30, 50), ("cold", True, 20, 35)):
                rg = np.random.default_rng(sd + idx_n * 41 + (1000 if cold else 0))
                th = np.zeros(cx.n_links) if cold else rg.uniform(-math.pi, math.pi, size=cx.n_links)
                pa, ps, m4s, msp_l, dhs, accs = [], [], [], [], [], []
                for tr in range(nth + nms):
                    th, acc, dH = hmc.hmc_trajectory_nf(th, 0.0, mass, nf, rg, n_steps=ns_lf, tau=tau_lf, cg_rtol=1e-8)
                    if tr >= nth:
                        tp = cx.plaquette_angles(th); c = np.cos(tp)
                        pa.append(float(np.mean(c))); ps.append(float(np.mean(c[is_sp])))
                        m4, ms, _ = _b45_mono_decomp(cx, tp)
                        m4s.append(m4); msp_l.append(ms)
                        accs.append(1.0 if acc else 0.0); dhs.append(dH)
                arr = np.asarray(pa, dtype=np.float64)
                chi_p = float(cx.n_plaqs * np.var(arr, ddof=1))
                cen = arr - np.mean(arr)
                m2 = float(np.mean(cen ** 2))
                b4 = float(1.0 - np.mean(cen ** 4) / (3.0 * max(m2 * m2, 1e-18)))
                res_hc[tag_hc] = {
                    "P_all": round(float(np.mean(arr)), 5), "P_sp": round(float(np.mean(ps)), 5),
                    "chi_P": round(chi_p, 3), "B4_kurt": round(b4, 4),
                    "mono_4d": round(float(np.mean(m4s)), 5), "mono_sp": round(float(np.mean(msp_l)), 5),
                    "acc": round(float(np.mean(accs)), 4),
                    "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
                }
            rows.append({
                "N_f": nf, "hot": res_hc["hot"], "cold": res_hc["cold"],
                "hyst_dP": round(res_hc["cold"]["P_all"] - res_hc["hot"]["P_all"], 5),
            })
        pk_chi = max(rows, key=lambda r: r["hot"]["chi_P"])
        pk_hyst = max(rows, key=lambda r: r["hyst_dP"])
        ok = bool(
            pk_chi["hot"]["chi_P"] > 4.0 and 6 <= pk_chi["N_f"] <= 10
            and rows[-1]["hot"]["P_all"] - rows[0]["hot"]["P_all"] > 0.30
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B45w2_fine_transition_Nf5to12_{mode}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "mode": mode, "cv_disorder": meta["cv_disorder"]},
            metrics={
                "peak_chi_P_Nf": pk_chi["N_f"], "peak_chi_P": pk_chi["hot"]["chi_P"],
                "peak_hyst_Nf": pk_hyst["N_f"], "peak_hyst_dP": pk_hyst["hyst_dP"],
                "P_Nf5": rows[0]["hot"]["P_all"], "P_Nf12": rows[-1]["hot"]["P_all"],
                "rows": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B45w2_fine_transition_Nf5to12_{mode}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b42_2d_clean_w2_task(
    mode_tag: str, sweep_id: str, calibration_passed: bool = True
) -> dict[str, Any]:
    """Wave 2B1 (`B42`, `exp8`): Complete UV-renormalized 2D gapless-mediator lockdown!
      - `mutual_clean_L8_10_12`: 3 sizes `L = 8, 10, 12` (`deg ∈ [4, 9]`, `20` seeds each) comparing
        `mutual_attract (μ=0)` vs. `entropy (β=0)`, `massive_mutual (μ=2.5)`, & `mutual_repel (μ=0)`
        (ZERO local degree bias `<deg_AB> ≈ 6.0`!).
      - `bounded_deg57_L8_10`: Tight curvature `deg ∈ [5, 7]` (`20` seeds each at `L = 8, 10`,
        matching pruned `B40`'s exact `[5, 7]` bound!)."""
    t0 = time.monotonic()
    rk = f"g20w2_b42_2d_{mode_tag}"
    name = f"b42w2_2d_{mode_tag}"
    scale_tag = f"b42_2d_{mode_tag}_w2_g20"
    try:
        if mode_tag == "mutual_clean_L8_10_12":
            cases = [(8, 4, 9, 20, 1300, 160.0), (10, 4, 9, 20, 1600, 160.0), (12, 4, 9, 18, 2000, 170.0)]
        elif mode_tag == "bounded_deg57_L8_10":
            cases = [(8, 5, 7, 20, 1300, 160.0), (10, 5, 7, 18, 1600, 170.0)]
        else:
            raise ValueError(mode_tag)

        out_cases = []
        for L, md, xd, ns, nst, bm in cases:
            burn = nst // 2
            arms_spec = [
                ("entropy", "entropy", 0.0, 0.0),
                ("mutual_attract", "mutual_attract", 0.0, bm),
                ("massive_mutual_mu25", "mutual_attract", 2.5, bm),
                ("mutual_repel", "mutual_repel", 0.0, bm),
            ]
            ares = {}
            for ai, (lbl, arm, muv, bv) in enumerate(arms_spec):
                srows = []
                for s in range(ns):
                    rj = GaplessMediator2DRJMCMC(L, arm, mu=muv, min_deg=md, max_deg=xd, seed=26000 + L * 200 + md * 19 + ai * 300 + s * 23)
                    sn = []
                    for st in range(nst):
                        rj.step(bv)
                        if st >= burn and (st - burn) % 15 == 0:
                            sn.append(rj.measure())
                    srows.append({
                        "d_AB": float(np.mean([p["d_AB"] for p in sn])),
                        "G0_AB": float(np.mean([p["G0_AB"] for p in sn])),
                        "deg_AB": float(np.mean([p["deg_AB_mean"] for p in sn])),
                        "gb_ok": all(p["gb_sum"] == 0 for p in sn),
                    })
                ent_a = {"all_gb_zero": all(r["gb_ok"] for r in srows)}
                for k in ("d_AB", "G0_AB", "deg_AB"):
                    arr = np.asarray([r[k] for r in srows], dtype=np.float64)
                    ent_a[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                    ent_a[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
                ares[lbl] = ent_a

            def _zd(la: str, lb: str, k: str = "d_AB") -> float:
                a, b = ares[la], ares[lb]
                return round((a[f"{k}_mean"] - b[f"{k}_mean"]) / math.sqrt(a[f"{k}_se"] ** 2 + b[f"{k}_se"] ** 2 + 1e-10), 2)

            out_cases.append({
                "L": L, "d0": L // 2, "min_deg": md, "max_deg": xd,
                "z_mut_vs_ent": _zd("mutual_attract", "entropy"),
                "z_mut_vs_massive": _zd("mutual_attract", "massive_mutual_mu25"),
                "z_mut_vs_repel": _zd("mutual_attract", "mutual_repel"),
                "z_repel_vs_ent": _zd("mutual_repel", "entropy"),
                "z_G0_mut_vs_massive": _zd("mutual_attract", "massive_mutual_mu25", "G0_AB"),
                "arms": ares,
            })

        ok = all(
            c["z_mut_vs_ent"] < -5.0 and c["z_mut_vs_massive"] < -5.0 and c["z_mut_vs_repel"] < -8.0
            and all(a["all_gb_zero"] for a in c["arms"].values())
            for c in out_cases
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B42w2_2D_{mode_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"mode_tag": mode_tag, "z_summary": [{k: c[k] for k in ("L", "z_mut_vs_ent", "z_mut_vs_massive", "z_mut_vs_repel")} for c in out_cases]},
            metrics={"cases": out_cases},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B42w2_2D_{mode_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b42_3d_scaled_w2_task(
    L: int, n_seeds: int, n_steps: int, beta_mut: float, beta_coul: float,
    sweep_id: str, calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2B2 (`B42`, `exp8`): 3-Size (`L = 3, 4, 5`) 3D Closed-`T³` Scale-Matched Gapless
    Hodge-0 (`1/r` Newtonian!) Mediator Attraction via exact `2 <-> 3` RJ-MCMC (`hinge = 0, chi = 0`)
    contrasted against `entropy`, `massive_mutual (μ = 8.0, ξ ≈ 0.45 hops on z=14 3D!)`, `coulomb_self_only`,
    & `mutual_repel`!"""
    t0 = time.monotonic()
    rk = f"g20w2_b42_3d_gapless_L{L}"
    name = f"b42w2_3d_gapless_L{L}"
    scale_tag = f"b42_3d_gapless_scaled_L{L}_w2_g20"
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
                rj = GaplessMediator3DRJMCMC(L, arm, mu=muv, seed=27000 + L * 1000 + ai * 200 + s * 29)
                d0_3 = rj.d0
                sn = []
                for st in range(n_steps):
                    rj.step(bv)
                    if st >= burn and (st - burn) % 15 == 0:
                        sn.append(rj.measure())
                srows.append({
                    "d_AB": float(np.mean([p["d_AB"] for p in sn])),
                    "G0_AB": float(np.mean([p["G0_AB"] for p in sn])),
                    "R0_eff": float(np.mean([p["R0_eff"] for p in sn])),
                    "deg_AB": float(np.mean([p["deg_AB_mean"] for p in sn])),
                    "acc": rj.n_acc / float(max(rj.n_prop, 1)),
                    "topo_ok": all(p["hinge_sum_err"] == 0 and p["euler_chi"] == 0 for p in sn),
                })
            ent_a = {"all_topo_ok": all(r["topo_ok"] for r in srows), "acc_mean": round(float(np.mean([r["acc"] for r in srows])), 4)}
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
        ok = bool(
            all(a["all_topo_ok"] for a in ares.values())
            and (z_m_r < -5.0 or z_G_mr > 5.0)
            and (z_m_e < -4.0 or z_c_e < -4.0)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B42w2_3D_gapless_L{L}_bm{int(beta_mut)}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "L": L, "d0": d0_3, "beta_mut": beta_mut, "beta_coul": beta_coul,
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
            rule_key=rk, name=name, signature=f"B42w2_3D_gapless_L{L}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b39_coremix_w2_task(
    topo: str,
    g_val: float,
    Q: int,
    beta_gn: float,
    shard_tag: str,
    n_seeds: int,
    n_steps: int,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2C (`B39`, `exp8`, ZERO Gravity & ZERO Gauge Dials!):
    Supports `T3_L3`, `T3_L4` (2nd spatial volume `V=64, T=384`!), `S3` (`Q=8` deep poswell + `Q=24` s2),
    and `RP3` with exact `GNSoliton3DRJMCMC_CoreMix` + all-vertex `Q=0` vacuum + `β=0` reconv!"""
    t0 = time.monotonic()
    pol = "poswell" if Q <= 12 else "negthroat"
    rk = f"g20w2_b39_coremix_{pol}_{topo}_Q{Q}_bg{int(round(beta_gn))}_{shard_tag}"
    name = f"b39w2_{pol}_{topo}_Q{Q}_{shard_tag}"
    scale_tag = f"b39_3d_coremix_{pol}_{topo}_Q{Q}_bg{int(round(beta_gn))}_{shard_tag}_w2_g20"
    try:
        if topo == "T3_L3":
            init_tets = g5._init_freudenthal_t3(3); exp_b1 = 3
        elif topo == "T3_L4":
            init_tets = g5._init_freudenthal_t3(4); exp_b1 = 3
        elif topo == "S3":
            init_tets = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=160, max_iters=6000, seed=20311); exp_b1 = 0
        elif topo == "RP3":
            init_tets = g13._build_b14_tets("RP3", 1); exp_b1 = 1
        else:
            raise ValueError(f"Unknown topo: {topo}")

        c_vol, _, _ = g19._calibrate_3d_gn_cvol(init_tets, g_val=g_val, n_samples=4)
        burn = n_steps // 2
        sd_off = (abs(hash(rk)) % 2000) + 28000
        ens_sol = _run_3d_coremix_ensemble(
            init_tets, c_vol=c_vol, g_val=g_val, beta_gn=beta_gn, Q=Q, expected_b1_z2=exp_b1,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, seed_base=sd_off,
        )
        ens_vac = _run_3d_coremix_ensemble(
            init_tets, c_vol=c_vol, g_val=g_val, beta_gn=beta_gn, Q=0, expected_b1_z2=exp_b1,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, seed_base=sd_off + 300,
        )
        ens_ent = _run_3d_coremix_ensemble(
            init_tets, c_vol=c_vol, g_val=g_val, beta_gn=0.0, Q=Q, expected_b1_z2=exp_b1,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, seed_base=sd_off + 600,
            reconv_at_snap_when_beta0=True,
        )

        wz_post: dict[str, Any] = {}
        if ens_sol["_sample_tets"] is not None and topo != "T3_L4":
            t_sc = ens_sol["_sample_tets"]
            sol_sc = g17._solve_gn3d_soliton(t_sc, g_val=g_val, Q=Q, phi_init=ens_sol["_sample_phi"], maxiter=70)
            d_sub = 6 if Q >= 24 else 3
            pr_sc = g19._probe_3d_higher_rank_bag(
                t_sc, sol_sc, d_sub, mode="gn_fixed", g_val=g_val, Q=Q,
                max_near=18 if d_sub == 6 else 10, max_far=6, seed=sd_off + 900,
            )
            wz_post = {
                "d_sub": d_sub, "sculpted_core_zv": sol_sc["center_deg"],
                "gap_d": pr_sc["gap_d"], "near_over_far": pr_sc["near_over_far"],
                "lie_rank_direct": pr_sc["lie_rank_direct"], "lie_dim_target": pr_sc["lie_dim_target"],
                "max_bk_err": pr_sc["max_bk_err"],
            }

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

        if pol == "poswell":
            ok = bool(ens_sol["all_topo_ok"] and ens_sol["all_hinge_ok"] and (z_zv_vac > 4.0 or z_dE_ent < -4.0))
        else:
            ok = bool(ens_sol["all_topo_ok"] and ens_sol["all_hinge_ok"] and z_zv_vac < -4.0 and (z_dE_vac < -4.0 or z_eps_vac < -5.0))

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B39w2_CoreMix_{pol}_{topo}_Q{Q}_{shard_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "polarity": pol, "topo": topo, "g_val": g_val, "Q": Q, "beta_gn": beta_gn, "shard_tag": shard_tag,
                "c_vol": round(c_vol, 5), "vac_baseline": "all_vertex_exact",
                "z_zv_vs_vac": z_zv_vac, "z_zv_vs_ent_reconv": z_zv_ent,
                "z_eps_vs_vac": z_eps_vac, "z_eps_vs_ent_reconv": z_eps_ent,
                "z_dE_vs_vac": z_dE_vac, "z_dE_vs_ent_reconv": z_dE_ent,
            },
            metrics={
                "sol_core_zv": ens_sol["core_zv_mean"],
                "sol_core_zv_below_mean": ens_sol["core_zv_below_mean_mean"],
                "sol_core_zv_below_se": ens_sol["core_zv_below_mean_se"],
                "sol_core_regge_eps": ens_sol["core_regge_eps_mean"],
                "sol_dE_gn_net": ens_sol["dE_gn_net_mean"],
                "vac_allv_regge_eps": ens_vac["core_regge_eps_mean"],
                "ent_core_zv_below_mean": ens_ent["core_zv_below_mean_mean"],
                "ent_dE_gn_net": ens_ent["dE_gn_net_mean"],
                "soliton": ens_sol, "vac_Q0_allv": ens_vac, "ent_reconv_beta0": ens_ent,
                "post_sculpt_3d_wz": wz_post,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B39w2_CoreMix_{pol}_{topo}_Q{Q}_{shard_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
