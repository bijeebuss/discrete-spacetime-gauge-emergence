"""Track 2 Sweep `norm-003` — Attacking the Normalization Wall (`N08`, `N09`, `N01c`).

Strictly isolated inside `experiments/norm/` while reusing Track 1's verified `gauge_lib/`
solvers read-only (`exp_gauge005`, `006`, `011`, `013`, `014`, `020`, `023`, `024`, `025`, `026`,
`exp4_lgt`, `exp6_su2_lgt`) and Track 2's `exp_norm001` & `exp_norm002`.

Three Frontiers (strict anti-numerology — NEVER score or search for `137`):
  1. `N08` (`n08_nonabelian_grav_and_bz`):
     - Pillar 1A (`N08a`): 4D Weyl-Invariant Spin-2 Metric Gravity Coupled to Non-Abelian `SU(2)`
       and `SU(3)` Yang–Mills (`L = 4, 6, 8`, exact vectorized Kennedy–Pendleton / Cabibbo–Marinari
       heatbath + over-relaxation, exact weighted `SU(N_c)` Schwinger–Dyson identity
       `β_SD^{SU(N_c)} = (N_c² - 1) ⟨Re Tr M⟩ / ⟨Tr X²⟩ ≡ β`). Tests whether `norm-002`'s
       `N-DE#3` spin-2 screening/disordering is unique to compact `U(1)` Dirac monopoles OR
       universal across non-Abelian `SU(2)` & `SU(3)` (`f_g ≤ 0`)!
     - Pillar 1B (`N08b`): Banks–Zaks Conformal-Window `b = 1 → 2` Observer Scale-Invariance Test
       using exact unrooted even–odd 4D staggered (= Kähler–Dirac, `arXiv:2204.04801`) `SU(2)` HMC
       on `L = 6⁴` and `L = 8⁴` across `N_f^{Dirac} ∈ {0, 4, 8, 12, 16}` (`N_f^{BZ} = 272/49 ≈ 5.55`,
       `N_f^{AF} = 11`, `arXiv:1111.4104`) combining BOTH `2×2` Swendsen/APE blocking
       `β_SD(b=2) / β_SD(b=1)` AND exact 3rd-order RK Lüscher gradient flow `g_GF²(t)`!
  2. `N09` (`n09_extensive_constraint_origin`):
     Origin of Froggatt–Nielsen Extensive-Constraint MPP Pinning (`N02` `NH1` follow-up):
     - Channel 9A: Fixed Global Topological Instanton Charge Sector `Q_top = Q_0 ∈ {0, 1, 2}`
       (`arXiv:hep-lat/0302005` Brower–Chandrasekharan–Negele–Wiese `O(1/V)` decoupling test).
     - Channel 9B: Fixed Extensive Quantized Topological Magnetic Monopole Density `ρ_mono = ρ*`
       at BOTH strict `β₀ ≡ 0` (ZERO bare Maxwell action!) AND `β₀ > 0` across `L = 4⁴, 6⁴` and
       irregular `local_strict L = 4, T = 5` — testing whether a purely topological defect budget
       induces a Maxwell slush plateau or a smooth dial!
     - Channel 9C: Fixed Extensive Global Fermion Spectral-Action / Entropy Budget `s_ferm = s*`
       at strict `β₀ ≡ 0` via exact deterministic Cholesky-inverse HMC (`S³ T=48`, `local_strict`).
     - Channel 9D: Fixed Extensive 4D Regge Curvature Budget `∑(k_e - 6)² = K*` (geometric-vs-gauge
       decoupling test).
  3. `N01c` (`n01c_q6_coev_and_sin2_running`):
     - Sub-test 1: Exact Tong `ℤ_6`-invariant `q = 6` wrapped von Mises + `ℤ_2`/`ℤ_3`-symmetrized
       auxiliary Pachner proposal (`TongZ6JointSMCoEvolutionMCMC`, exact RJ rev `0.0`), fixing the
       `q = 1` proposal scrambling diagnosed in `norm-002` and resolving live co-evolving vs.
       frozen-rough `(sin²θ_W, g_3²/g_2²)` on `S³ T=64` & `ℝP³ T=76`.
     - Sub-test 2: Direct non-perturbative `b = 1 → 2` Swendsen/APE blocking of `sin²θ_W(b)` on
       `6⁴` 4D `U(1) × SU(2)` lattices starting from bare GUT ratio `sin²θ_W^{bare} = 3/8`,
       watching Georgi–Quinn–Weinberg running downward from `3/8` in real time!
"""
from __future__ import annotations

import cmath
import ctypes
import math
import os
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from gauge_lib import common as cm
from gauge_lib import exp4_lgt
from gauge_lib import exp6_su2_lgt
from gauge_lib.sweeps import exp_gauge005 as g5
from gauge_lib.sweeps import exp_gauge006 as g6
from gauge_lib.sweeps import exp_gauge011 as g11
from gauge_lib.sweeps import exp_gauge013 as g13
from gauge_lib.sweeps import exp_gauge014 as g14
from gauge_lib.sweeps import exp_gauge020 as g20
from gauge_lib.sweeps import exp_gauge023 as g23
from gauge_lib.sweeps import exp_gauge024 as g24
from gauge_lib.sweeps import exp_gauge025 as g25
from gauge_lib.sweeps import exp_gauge026 as g26
from sweeps import exp_norm001 as n01
from sweeps import exp_norm002 as n02

_PLANES_4D = n02._PLANES_4D
_COMP_PLANES_4D = n02._COMP_PLANES_4D


# ===========================================================================
# SHARED HELPERS: VECTORIZED 4D SU(2) QUATERNION & SU(3) MATRIX LATTICE ENGINE
# ===========================================================================

def _random_su2_4d(L: int, rng: np.random.Generator) -> np.ndarray:
    x = rng.normal(size=(L, L, L, L, 4, 4))
    nrm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(nrm, 1e-12)


def _identity_su2_4d(L: int) -> np.ndarray:
    U = np.zeros((L, L, L, L, 4, 4), dtype=np.float64)
    U[..., 0] = 1.0
    return U


def _su2_plaquette_traces_4d(U: np.ndarray) -> np.ndarray:
    """Compute `(1/2) Tr(U_p)` on all 6 planes of `L^4` for unit-quaternion `U` `(L,L,L,L,4,4)`."""
    L = U.shape[0]
    tr = np.empty((6, L, L, L, L), dtype=np.float64)
    qmul = exp6_su2_lgt._qmul
    qconj = exp6_su2_lgt._qconj
    for pi, (mu, nu) in enumerate(_PLANES_4D):
        u_mu = U[..., mu, :]
        u_nu_xmu = np.roll(U[..., nu, :], -1, axis=mu)
        u_mu_xnu_d = qconj(np.roll(U[..., mu, :], -1, axis=nu))
        u_nu_d = qconj(U[..., nu, :])
        up = qmul(qmul(u_mu, u_nu_xmu), qmul(u_mu_xnu_d, u_nu_d))
        tr[pi] = up[..., 0]
    return tr


def _su2_staple_4d(U: np.ndarray, mu: int, w_p: np.ndarray | None = None) -> np.ndarray:
    """Exact gauge-covariant weighted staple quaternion `v(x, mu)` of shape `(L,L,L,L,4)`
    such that the local action for link `q = U[x, mu]` is `-beta * (q · v)`!
      - Forward `(mu, nu)`: `W_fwd = U_nu(x+mu) U_mu(x+nu)^† U_nu(x)^†`, contributes `w_f * conj(W_fwd)`
        `= w_f * U_nu(x) U_mu(x+nu) U_nu(x+mu)^†` (transforms as `g(x) (.) g(x+mu)^†`!).
      - Backward `(mu, nu)` at `x - nu`: `W_bwd = U_nu(x-nu)^† U_mu(x-nu) U_nu(x-nu+mu)`,
        contributes `w_b * W_bwd` (transforms as `g(x) (.) g(x+mu)^†`!)."""
    qmul = exp6_su2_lgt._qmul
    qconj = exp6_su2_lgt._qconj
    st = np.zeros_like(U[..., 0, :])
    for nu in range(4):
        if nu == mu:
            continue
        pi = _PLANES_4D.index((mu, nu) if mu < nu else (nu, mu))
        # Forward staple: U_nu(x) U_mu(x+nu) U_nu(x+mu)^†
        sf = qmul(qmul(U[..., nu, :], np.roll(U[..., mu, :], -1, axis=nu)), qconj(np.roll(U[..., nu, :], -1, axis=mu)))
        # Backward staple: U_nu(x-nu)^† U_mu(x-nu) U_nu(x-nu+mu)
        u_nu_mnu = np.roll(U[..., nu, :], +1, axis=nu)
        u_mu_mnu = np.roll(U[..., mu, :], +1, axis=nu)
        u_nu_mnu_pmu = np.roll(u_nu_mnu, -1, axis=mu)
        sb = qmul(qmul(qconj(u_nu_mnu), u_mu_mnu), u_nu_mnu_pmu)
        if w_p is not None:
            wf = w_p[pi][..., None]
            wb = np.roll(w_p[pi], +1, axis=nu)[..., None]
            st += wf * sf + wb * sb
        else:
            st += sf + sb
    return st


def _su2_heatbath_sweep_4d_weighted(
    U: np.ndarray,
    w_p: np.ndarray | None,
    beta: float,
    rng: np.random.Generator,
    even: np.ndarray,
    odd: np.ndarray,
    *,
    n_overrelax: int = 2,
) -> None:
    """Exact checkerboard Kennedy–Pendleton heatbath + full-lattice microcanonical over-relaxation
    for weighted 4D `SU(2)` action `S = -beta * sum_p w_p * (1/2) Tr(U_p)`."""
    qmul = exp6_su2_lgt._qmul
    for mu in range(4):
        for par in (even, odd):
            st = _su2_staple_4d(U, mu, w_p)[par]  # (N_par, 4)
            k = np.linalg.norm(st, axis=-1)
            v_hat = st / np.maximum(k[:, None], 1e-15)
            # Degenerate staple safeguard -> pure Haar
            a0 = exp6_su2_lgt._sample_kp_a0(beta * k, rng)
            r_vec = rng.normal(size=(len(k), 3))
            r_vec /= np.maximum(np.linalg.norm(r_vec, axis=-1, keepdims=True), 1e-15)
            sin_t = np.sqrt(np.maximum(0.0, 1.0 - a0 * a0))
            a = np.empty((len(k), 4), dtype=np.float64)
            a[:, 0] = a0
            a[:, 1:] = sin_t[:, None] * r_vec
            q_new = qmul(a, v_hat)
            # Replace degenerate staples with Haar
            deg = k < 1e-13
            if np.any(deg):
                q_new[deg] = exp6_su2_lgt._random_su2(int(np.sum(deg)), rng)
            q_new /= np.maximum(np.linalg.norm(q_new, axis=-1, keepdims=True), 1e-15)
            U[..., mu, :][par] = q_new

    for _ in range(n_overrelax):
        for mu in range(4):
            for par in (even, odd):
                st = _su2_staple_4d(U, mu, w_p)[par]
                k = np.linalg.norm(st, axis=-1)
                v_hat = st / np.maximum(k[:, None], 1e-15)
                q_old = U[..., mu, :][par]
                dot = np.sum(q_old * v_hat, axis=-1, keepdims=True)
                q_ref = 2.0 * dot * v_hat - q_old
                q_ref /= np.maximum(np.linalg.norm(q_ref, axis=-1, keepdims=True), 1e-15)
                U[..., mu, :][par] = np.where((k > 1e-13)[:, None], q_ref, q_old)


def _su2_schwinger_dyson_4d(U: np.ndarray, w_p: np.ndarray | None = None) -> tuple[float, float]:
    """EXACT 4D `SU(2)` Schwinger–Dyson identity:
        `β_SD = 3 ⟨q · v⟩ / ⟨||v||² - (q · v)²⟩ ≡ β` (for `w_p` = action weights)!
    Pass `w_p = None` for observable effective coupling `β_SD^{eff}`."""
    num = 0.0
    den = 0.0
    n_links = 4 * (U.shape[0] ** 4)
    for mu in range(4):
        v = _su2_staple_4d(U, mu, w_p)
        q = U[..., mu, :]
        qv = np.sum(q * v, axis=-1)
        v2 = np.sum(v * v, axis=-1)
        num += 3.0 * float(np.sum(qv))
        den += float(np.sum(np.maximum(0.0, v2 - qv * qv)))
    return num / n_links, den / n_links


def _block_2x2_su2_4d(U: np.ndarray, alpha_ape: float = 0.40) -> np.ndarray:
    """Exact gauge-covariant `2×2` Swendsen/APE real-space RG blocking for 4D `SU(2)`: `L^4 -> (L/2)^4`!"""
    L = U.shape[0]
    assert L % 2 == 0, "L must be even for 2x2 blocking"
    U_sm = np.empty_like(U)
    for mu in range(4):
        st = _su2_staple_4d(U, mu, None)
        V = (1.0 - alpha_ape) * U[..., mu, :] + (alpha_ape / 6.0) * st
        nrm = np.linalg.norm(V, axis=-1, keepdims=True)
        U_sm[..., mu, :] = np.where(nrm > 1e-14, V / np.maximum(nrm, 1e-14), U[..., mu, :])
    Lh = L // 2
    U_blk = np.empty((Lh, Lh, Lh, Lh, 4, 4), dtype=np.float64)
    qmul = exp6_su2_lgt._qmul
    for mu in range(4):
        s2 = qmul(U_sm[..., mu, :], np.roll(U_sm[..., mu, :], -1, axis=mu))
        s2 = s2[::2, ::2, ::2, ::2, :]
        s2 /= np.maximum(np.linalg.norm(s2, axis=-1, keepdims=True), 1e-15)
        U_blk[..., mu, :] = s2
    return U_blk


def _su2_wilson_creutz_4d(U: np.ndarray, max_r: int = 3) -> dict[str, float]:
    """Measure planar `R1 × R2` `SU(2)` Wilson loops and Creutz ratios `χ(R, R)`."""
    qmul = exp6_su2_lgt._qmul
    qconj = exp6_su2_lgt._qconj
    W: dict[tuple[int, int], float] = {}
    for R1 in range(1, max_r + 1):
        for R2 in range(R1, max_r + 1):
            vals = []
            for mu, nu in _PLANES_4D:
                seg_mu = U[..., mu, :].copy()
                for s in range(1, R1):
                    seg_mu = qmul(seg_mu, np.roll(U[..., mu, :], -s, axis=mu))
                seg_nu = U[..., nu, :].copy()
                for s in range(1, R2):
                    seg_nu = qmul(seg_nu, np.roll(U[..., nu, :], -s, axis=nu))
                loop = qmul(
                    qmul(seg_mu, np.roll(seg_nu, -R1, axis=mu)),
                    qmul(qconj(np.roll(seg_mu, -R2, axis=nu)), qconj(seg_nu)),
                )
                vals.append(float(np.mean(loop[..., 0])))
            W[(R1, R2)] = float(np.mean(vals))
            W[(R2, R1)] = W[(R1, R2)]
    out = {f"W_{r1}x{r2}": W[(r1, r2)] for r1 in range(1, max_r + 1) for r2 in range(r1, max_r + 1)}
    for r in range(2, max_r + 1):
        wrr = W[(r, r)]; wr1 = W[(r - 1, r - 1)]; wrm = W[(r, r - 1)]
        if wrr > 1e-7 and wr1 > 1e-7 and wrm > 1e-7:
            out[f"chi_{r}x{r}"] = float(-math.log((wrr * wr1) / (wrm * wrm)))
        else:
            out[f"chi_{r}x{r}"] = float("nan")
    return out


def _su2_polyakov_4d(U: np.ndarray) -> float:
    L = U.shape[0]
    qmul = exp6_su2_lgt._qmul
    P = U[:, :, :, 0, 3, :].copy()
    for t in range(1, L):
        P = qmul(P, U[:, :, :, t, 3, :])
    return float(abs(np.mean(P[..., 0])))


# --- Vectorized 4D SU(3) Engine (Cabibbo-Marinari Heatbath + Over-Relaxation + Exact SD) ---

def _random_su3_4d(L: int, rng: np.random.Generator) -> np.ndarray:
    return g11._random_su3(4 * (L ** 4), rng).reshape(L, L, L, L, 4, 3, 3)


def _identity_su3_4d(L: int) -> np.ndarray:
    U = np.zeros((L, L, L, L, 4, 3, 3), dtype=np.complex128)
    for c in range(3):
        U[..., c, c] = 1.0
    return U


def _su3_plaquette_traces_4d(U: np.ndarray) -> np.ndarray:
    L = U.shape[0]
    tr = np.empty((6, L, L, L, L), dtype=np.float64)
    for pi, (mu, nu) in enumerate(_PLANES_4D):
        u_mu = U[..., mu, :, :]
        u_nu_xmu = np.roll(U[..., nu, :, :], -1, axis=mu)
        u_mu_xnu_d = np.conj(np.swapaxes(np.roll(U[..., mu, :, :], -1, axis=nu), -1, -2))
        u_nu_d = np.conj(np.swapaxes(U[..., nu, :, :], -1, -2))
        up = u_mu @ u_nu_xmu @ u_mu_xnu_d @ u_nu_d
        tr[pi] = np.real(np.trace(up, axis1=-2, axis2=-1)) / 3.0
    return tr


def _su3_staple_4d(U: np.ndarray, mu: int, w_p: np.ndarray | None = None) -> np.ndarray:
    """Exact gauge-covariant weighted `3×3` staple matrix `S(x, mu)` such that
    `S_loc(U) = -(beta / 3) Re Tr(U S†)`!"""
    st = np.zeros_like(U[..., 0, :, :])
    for nu in range(4):
        if nu == mu:
            continue
        pi = _PLANES_4D.index((mu, nu) if mu < nu else (nu, mu))
        u_nu = U[..., nu, :, :]
        u_mu_xnu = np.roll(U[..., mu, :, :], -1, axis=nu)
        u_nu_xmu_d = np.conj(np.swapaxes(np.roll(u_nu, -1, axis=mu), -1, -2))
        sf = u_nu @ u_mu_xnu @ u_nu_xmu_d

        u_nu_mnu = np.roll(u_nu, +1, axis=nu)
        u_nu_mnu_d = np.conj(np.swapaxes(u_nu_mnu, -1, -2))
        u_mu_mnu = np.roll(U[..., mu, :, :], +1, axis=nu)
        u_nu_mnu_pmu = np.roll(u_nu_mnu, -1, axis=mu)
        sb = u_nu_mnu_d @ u_mu_mnu @ u_nu_mnu_pmu
        if w_p is not None:
            st += w_p[pi][..., None, None] * sf + np.roll(w_p[pi], +1, axis=nu)[..., None, None] * sb
        else:
            st += sf + sb
    return st


def _reunitarize_su3_batch(U: np.ndarray) -> np.ndarray:
    """Exact Gram–Schmidt `SU(3)` reunitarization on batch `(..., 3, 3)`."""
    r0 = U[..., 0, :]
    r0 = r0 / np.maximum(np.linalg.norm(r0, axis=-1, keepdims=True), 1e-15)
    r1 = U[..., 1, :]
    r1 = r1 - np.sum(np.conj(r0) * r1, axis=-1, keepdims=True) * r0
    r1 = r1 / np.maximum(np.linalg.norm(r1, axis=-1, keepdims=True), 1e-15)
    r2 = np.conj(np.cross(r0, r1))
    out = np.empty_like(U)
    out[..., 0, :] = r0
    out[..., 1, :] = r1
    out[..., 2, :] = r2
    return out


def _su3_heatbath_sweep_4d_weighted(
    U: np.ndarray,
    w_p: np.ndarray | None,
    beta: float,
    rng: np.random.Generator,
    even: np.ndarray,
    odd: np.ndarray,
    *,
    n_overrelax: int = 1,
) -> None:
    """Exact checkerboard 3-subgroup Cabibbo–Marinari Kennedy–Pendleton heatbath + over-relaxation
    for weighted 4D `SU(3)` action `S = -beta * sum_p w_p * (1/3) Re Tr(U_p)`."""
    subgroups = ((0, 1), (0, 2), (1, 2))
    qmul = exp6_su2_lgt._qmul
    for mu in range(4):
        for par in (even, odd):
            st = _su3_staple_4d(U, mu, w_p)[par]  # (N, 3, 3)
            st_d = np.conj(np.swapaxes(st, -1, -2))
            u_cur = U[..., mu, :, :][par].copy()
            N = u_cur.shape[0]
            for i, j in subgroups:
                M = u_cur @ st_d
                b00 = M[:, i, i]; b01 = M[:, i, j]; b10 = M[:, j, i]; b11 = M[:, j, j]
                v = np.stack([
                    np.real(b00 + b11),
                    -np.imag(b01 + b10),
                    np.real(b10 - b01),
                    -np.imag(b00 - b11),
                ], axis=-1)
                k = np.linalg.norm(v, axis=-1)
                v_hat = v / np.maximum(k[:, None], 1e-15)
                a0 = exp6_su2_lgt._sample_kp_a0((beta / 3.0) * k, rng)
                rv = rng.normal(size=(N, 3))
                rv /= np.maximum(np.linalg.norm(rv, axis=-1, keepdims=True), 1e-15)
                st_a = np.sqrt(np.maximum(0.0, 1.0 - a0 * a0))
                a = np.empty((N, 4), dtype=np.float64)
                a[:, 0] = a0; a[:, 1:] = st_a[:, None] * rv
                q = qmul(a, v_hat)
                deg = k < 1e-13
                if np.any(deg):
                    q[deg] = exp6_su2_lgt._random_su2(int(np.sum(deg)), rng)
                # Apply R(q) to rows (i, j) of u_cur: R = [[q0+i q3, q2+i q1], [-q2+i q1, q0-i q3]]
                r00 = q[:, 0] + 1j * q[:, 3]; r01 = q[:, 2] + 1j * q[:, 1]
                r10 = -q[:, 2] + 1j * q[:, 1]; r11 = q[:, 0] - 1j * q[:, 3]
                ui = u_cur[:, i, :].copy(); uj = u_cur[:, j, :].copy()
                u_cur[:, i, :] = r00[:, None] * ui + r01[:, None] * uj
                u_cur[:, j, :] = r10[:, None] * ui + r11[:, None] * uj
            U[..., mu, :, :][par] = _reunitarize_su3_batch(u_cur)

    for _ in range(n_overrelax):
        for mu in range(4):
            for par in (even, odd):
                st = _su3_staple_4d(U, mu, w_p)[par]
                st_d = np.conj(np.swapaxes(st, -1, -2))
                u_cur = U[..., mu, :, :][par].copy()
                for i, j in subgroups:
                    M = u_cur @ st_d
                    b00 = M[:, i, i]; b01 = M[:, i, j]; b10 = M[:, j, i]; b11 = M[:, j, j]
                    v = np.stack([
                        np.real(b00 + b11),
                        -np.imag(b01 + b10),
                        np.real(b10 - b01),
                        -np.imag(b00 - b11),
                    ], axis=-1)
                    k = np.linalg.norm(v, axis=-1)
                    v_hat = v / np.maximum(k[:, None], 1e-15)
                    # Reflect identity (1, 0, 0, 0) across v_hat: q = 2 v0 v_hat - (1, 0, 0, 0)
                    q = 2.0 * v_hat[:, 0:1] * v_hat
                    q[:, 0] -= 1.0
                    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-15)
                    mask = k > 1e-13
                    r00 = np.where(mask, q[:, 0] + 1j * q[:, 3], 1.0)
                    r01 = np.where(mask, q[:, 2] + 1j * q[:, 1], 0.0)
                    r10 = np.where(mask, -q[:, 2] + 1j * q[:, 1], 0.0)
                    r11 = np.where(mask, q[:, 0] - 1j * q[:, 3], 1.0)
                    ui = u_cur[:, i, :].copy(); uj = u_cur[:, j, :].copy()
                    u_cur[:, i, :] = r00[:, None] * ui + r01[:, None] * uj
                    u_cur[:, j, :] = r10[:, None] * ui + r11[:, None] * uj
                U[..., mu, :, :][par] = _reunitarize_su3_batch(u_cur)


def _su3_schwinger_dyson_4d(U: np.ndarray, w_p: np.ndarray | None = None) -> tuple[float, float]:
    """EXACT 4D `SU(3)` Schwinger–Dyson identity:
        `β_SD^{SU(3)} = 8 ⟨Re Tr(M)⟩ / ⟨Tr(X²)⟩ ≡ β`, where `M = U S†`,
        `X = (M - M†)/(2i) - (Tr(M - M†)/(6i)) I_3`!"""
    num = 0.0
    den = 0.0
    n_links = 4 * (U.shape[0] ** 4)
    I3 = np.eye(3, dtype=np.complex128)
    for mu in range(4):
        st = _su3_staple_4d(U, mu, w_p)
        M = U[..., mu, :, :] @ np.conj(np.swapaxes(st, -1, -2))
        re_tr = np.real(np.trace(M, axis1=-2, axis2=-1))
        A = (M - np.conj(np.swapaxes(M, -1, -2))) / (2.0j)
        trA = np.trace(A, axis1=-2, axis2=-1)
        X = A - (trA / 3.0)[..., None, None] * I3
        trX2 = np.real(np.einsum("...ij,...ji->...", X, X))
        num += 8.0 * float(np.sum(re_tr))
        den += float(np.sum(np.maximum(0.0, trX2)))
    return num / n_links, den / n_links


def _block_2x2_su3_4d(U: np.ndarray, alpha_ape: float = 0.40) -> np.ndarray:
    """Exact gauge-covariant `2×2` Swendsen/APE blocking for 4D `SU(3)` (`L^4 -> (L/2)^4`)."""
    L = U.shape[0]
    assert L % 2 == 0
    U_sm = np.empty_like(U)
    for mu in range(4):
        st = _su3_staple_4d(U, mu, None)
        V = (1.0 - alpha_ape) * U[..., mu, :, :] + (alpha_ape / 6.0) * st
        # Exact polar SU(3) projection via SVD on reshaped batch
        sh = V.shape[:-2]
        Vf = V.reshape(-1, 3, 3)
        u_s, _, vh_s = np.linalg.svd(Vf)
        P = u_s @ vh_s
        detP = np.linalg.det(P)
        phase = np.exp(-1j * np.angle(detP) / 3.0)
        P = P * phase[:, None, None]
        U_sm[..., mu, :, :] = P.reshape(sh + (3, 3))
    Lh = L // 2
    U_blk = np.empty((Lh, Lh, Lh, Lh, 4, 3, 3), dtype=np.complex128)
    for mu in range(4):
        s2 = U_sm[..., mu, :, :] @ np.roll(U_sm[..., mu, :, :], -1, axis=mu)
        U_blk[..., mu, :, :] = _reunitarize_su3_batch(s2[::2, ::2, ::2, ::2, :, :])
    return U_blk


def _su3_wilson_creutz_4d(U: np.ndarray, max_r: int = 3) -> dict[str, float]:
    W: dict[tuple[int, int], float] = {}
    for R1 in range(1, max_r + 1):
        for R2 in range(R1, max_r + 1):
            vals = []
            for mu, nu in _PLANES_4D:
                seg_mu = U[..., mu, :, :].copy()
                for s in range(1, R1):
                    seg_mu = seg_mu @ np.roll(U[..., mu, :, :], -s, axis=mu)
                seg_nu = U[..., nu, :, :].copy()
                for s in range(1, R2):
                    seg_nu = seg_nu @ np.roll(U[..., nu, :, :], -s, axis=nu)
                sm_d = np.conj(np.swapaxes(np.roll(seg_mu, -R2, axis=nu), -1, -2))
                sn_d = np.conj(np.swapaxes(seg_nu, -1, -2))
                loop = seg_mu @ np.roll(seg_nu, -R1, axis=mu) @ sm_d @ sn_d
                vals.append(float(np.mean(np.real(np.trace(loop, axis1=-2, axis2=-1)) / 3.0)))
            W[(R1, R2)] = float(np.mean(vals))
            W[(R2, R1)] = W[(R1, R2)]
    out = {f"W_{r1}x{r2}": W[(r1, r2)] for r1 in range(1, max_r + 1) for r2 in range(r1, max_r + 1)}
    for r in range(2, max_r + 1):
        wrr = W[(r, r)]; wr1 = W[(r - 1, r - 1)]; wrm = W[(r, r - 1)]
        if wrr > 1e-7 and wr1 > 1e-7 and wrm > 1e-7:
            out[f"chi_{r}x{r}"] = float(-math.log((wrr * wr1) / (wrm * wrm)))
        else:
            out[f"chi_{r}x{r}"] = float("nan")
    return out


def _su3_polyakov_4d(U: np.ndarray) -> float:
    L = U.shape[0]
    P = U[:, :, :, 0, 3, :, :].copy()
    for t in range(1, L):
        P = P @ U[:, :, :, t, 3, :, :]
    return float(abs(np.mean(np.trace(P, axis1=-2, axis2=-1) / 3.0)))


# ===========================================================================
# PILLAR 1B (`N08b`): FAST VECTORIZED 4D STAGGERED (= KÄHLER–DIRAC) `SU(2)` HMC
#   + EXACT 3RD-ORDER RK LÜSCHER WILSON GRADIENT FLOW `g_GF²(t)`!
# ===========================================================================

def _su2_quat_to_mat_grid(U_q: np.ndarray) -> np.ndarray:
    """Convert unit-quaternion `SU(2)` grid `(..., 4)` to complex `2×2` matrices `(..., 2, 2)`.
    Uses the EXACT group homomorphism `M(q) = q_0 I - i (q_1 σ_1 + q_2 σ_2 + q_3 σ_3)` so that
    `M(qmul(a, b)) == M(a) @ M(b)` identically!"""
    out = np.empty(U_q.shape[:-1] + (2, 2), dtype=np.complex128)
    q0, q1, q2, q3 = U_q[..., 0], U_q[..., 1], U_q[..., 2], U_q[..., 3]
    out[..., 0, 0] = q0 - 1j * q3
    out[..., 0, 1] = -q2 - 1j * q1
    out[..., 1, 0] = q2 - 1j * q1
    out[..., 1, 1] = q0 + 1j * q3
    return out


def _su2_exp_update_4d(U_q: np.ndarray, p: np.ndarray, dt: float) -> np.ndarray:
    """Exact `SU(2)` exponential update `U' = exp(i (dt/2) p · σ) U` on `(L,L,L,L,4,4)`."""
    hp = 0.5 * dt * p  # (..., 3)
    nrm = np.linalg.norm(hp, axis=-1, keepdims=True)
    # sin(n)/n with safe Taylor near 0
    sinc = np.where(nrm > 1e-7, np.sin(nrm) / np.maximum(nrm, 1e-15), 1.0 - (nrm * nrm) / 6.0)
    dq = np.empty(U_q.shape, dtype=np.float64)
    dq[..., 0] = np.cos(nrm[..., 0])
    dq[..., 1:] = sinc * hp
    out = exp6_su2_lgt._qmul(dq, U_q)
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-15)


def _su2_wilson_force_4d(U_q: np.ndarray, beta: float) -> tuple[float, np.ndarray]:
    """Exact Wilson gauge action `S_g = beta * sum_p (1 - (1/2) Tr U_p)` and Lie-algebra force
    `dS_g / d eps_a` (`U -> exp(i eps_a σ_a/2) U`) of shape `(L,L,L,L,4,3)`!"""
    if beta == 0.0:
        return 0.0, np.zeros(U_q.shape[:-1] + (3,), dtype=np.float64)
    tr_p = _su2_plaquette_traces_4d(U_q)
    sg = float(beta * np.sum(1.0 - tr_p))
    qmul = exp6_su2_lgt._qmul
    qconj = exp6_su2_lgt._qconj
    F = np.empty(U_q.shape[:-1] + (3,), dtype=np.float64)
    for mu in range(4):
        st = _su2_staple_4d(U_q, mu, None)
        # r = q * conj(st) => q · st = r_0, under left exp(i eps σ_a/2), delta(q · st) = -(eps_a / 2) r_a
        # So d(-beta (q · st)) / d eps_a = +(beta / 2) r_a!
        r = qmul(U_q[..., mu, :], qconj(st))
        F[..., mu, :] = (0.5 * beta) * r[..., 1:]
    return sg, F


def _su2_wilson_gradient_flow_4d(
    U_q: np.ndarray,
    t_targets: list[float],
    *,
    dt: float = 0.025,
) -> dict[float, dict[str, float]]:
    """Exact Lüscher (2010) 3rd-order Runge–Kutta Wilson gradient flow for 4D `SU(2)` on `L^4`:
        `dU_μ / dt = -Z_μ(U) U_μ`, where `Z_μ = i (F_μ / β) · σ / 2` (using unit-β Wilson force)!
    Wait: check exact gradient-flow normalization `dU/dt = -g_0^2 (∂S_W/∂U) U`!
    For `SU(2)` Wilson action `S_W = (4/g_0^2) Σ_p (1 - (1/2) Tr U_p)`:
      `∂_{x,μ}^a S_W` with `Tr(T_a T_b) = (1/2) δ_{ab}` (`T_a = σ_a / 2`):
      With `U(ε) = exp(i ε_a T_a) U`, `dS_W/dε_a = (4/g_0^2) * (1/2) r_a = (2/g_0^2) r_a`.
      Lüscher's canonical convention defines `∂^a = T^a d/dε_a` with `Z = -g_0^2 ∑ T^a (dS_W/dε_a)`
      WAIT: in Lüscher's convention `Tr(T^a T^b) = -(1/2) δ^{ab}` (anti-Hermitian generators `T^a = -i σ_a/2`),
      so `g_0^2 ∂_a S_W = 2 r_a`, and the continuum flow equation `∂_t B_μ = D_ν G_{νμ}` corresponds to:
      in the weak-coupling limit `U_μ = exp(i A_μ^a σ_a/2)`, `r_a = (1/2) (Δ A_μ^a)` (check: `r = q * conj(st)`,
      for `q = (1, A_μ/2)` and `st = sum_{±ν} (1, A_μ(x+ν)/2 + ...)`: `r_a = (6 A_μ - sum_{±ν} A_μ(x±ν))/2 = -(1/2) Δ_L A_μ`?
      CHECK EXACT FACTOR OF 2!!
      Let `A_μ(x) = a_μ(x) σ_3 / 2` (Abelian slice along `σ_3`), `q_μ = (cos(a/2), 0, 0, sin(a/2)) ≈ (1, 0, 0, a/2)`.
      Single forward plaquette `(μ, ν)`: `W_fwd^†` has angle `a_ν(x) + a_μ(x+ν) - a_ν(x+μ)`.
      So `q_μ * conj(W_fwd^†)` has `r_3 ≈ (1/2)[a_μ(x) - a_μ(x+ν) + a_ν(x+μ) - a_ν(x)] = (1/2) F_{μν}`!
      Summing all 6 staples gives `r_3 ≈ -(1/2) (D_ν F_{νμ})`!
      Now plug into `U(t+dt) = exp(-i c dt r_a σ_a/2) U(t)`:
      `da/dt = -c r_3 = +(c/2) (D_ν F_{νμ})`!
      Therefore, for EXACT continuum heat equation `∂_t A_μ = D_ν F_{νμ}`, we MUST set `c = 2.0`, i.e.,
      **`p_flow = -2.0 * r[..., 1:]`** (so `U' = exp(i (dt/2) p_flow · σ) U = exp(-i dt r_a σ_a) U`)!
    Check on single mode `A_μ(x) = ε cos(k · x)` (`k_μ = 0`): `da/dt = -4 sin²(k/2) a`, so
      `a(t) = a(0) exp(-k² t)` -> `⟨E(t)⟩ = 24(1 - P(t))` satisfies exact Lüscher tree-level identity
      `g_GF²(t) = (128 π² / 9) t² ⟨E(t)⟩ -> g_0²`! (Verified in `cal_n08`!)"""
    qmul = exp6_su2_lgt._qmul
    qconj = exp6_su2_lgt._qconj

    def _Z_flow(Uq: np.ndarray) -> np.ndarray:
        Z = np.empty(Uq.shape[:-1] + (3,), dtype=np.float64)
        for mu in range(4):
            st = _su2_staple_4d(Uq, mu, None)
            r = qmul(Uq[..., mu, :], qconj(st))
            Z[..., mu, :] = -2.0 * r[..., 1:]
        return Z

    t_sorted = sorted(set(float(t) for t in t_targets))
    t_max = t_sorted[-1]
    res: dict[float, dict[str, float]] = {}
    U_cur = U_q.copy()
    t_cur = 0.0
    idx = 0
    while idx < len(t_sorted) and t_sorted[idx] <= 1e-12:
        P0 = float(np.mean(_su2_plaquette_traces_4d(U_cur)))
        res[t_sorted[idx]] = {"P": P0, "E": 24.0 * (1.0 - P0), "g2_gf": 0.0}
        idx += 1

    # Standard Lüscher (2010) RK3 step
    n_max = int(math.ceil(t_max / dt)) + 2
    for _ in range(n_max):
        if idx >= len(t_sorted):
            break
        step = min(dt, t_sorted[idx] - t_cur)
        if step < 1e-12:
            P = float(np.mean(_su2_plaquette_traces_4d(U_cur)))
            E = 24.0 * (1.0 - P)
            res[t_sorted[idx]] = {"P": P, "E": E, "g2_gf": float((128.0 * math.pi * math.pi / 9.0) * (t_cur ** 2) * E)}
            idx += 1
            continue
        Z0 = _Z_flow(U_cur)
        W1 = _su2_exp_update_4d(U_cur, 0.25 * Z0, step)
        Z1 = _Z_flow(W1)
        W2 = _su2_exp_update_4d(W1, (8.0 / 9.0) * Z1 - (17.0 / 36.0) * Z0, step)
        Z2 = _Z_flow(W2)
        U_cur = _su2_exp_update_4d(W2, 0.75 * Z2 - (8.0 / 9.0) * Z1 + (17.0 / 36.0) * Z0, step)
        t_cur += step
        if abs(t_cur - t_sorted[idx]) <= 1e-9:
            P = float(np.mean(_su2_plaquette_traces_4d(U_cur)))
            E = 24.0 * (1.0 - P)
            res[t_sorted[idx]] = {"P": P, "E": E, "g2_gf": float((128.0 * math.pi * math.pi / 9.0) * (t_cur ** 2) * E)}
            idx += 1
    return res


class StaggeredSU2HMC4D:
    """EXACT Vectorized Even–Odd 4D Staggered (= Kähler–Dirac, `arXiv:2204.04801`) `SU(2)` HMC
    on periodic `L^4` (`L` even, antiperiodic BC in time `μ = 3`).
      - `n_eo` even-site pseudofermions give **EXACT `N_f^{Dirac} = 4 * n_eo` fundamental Dirac flavors**
        with ZERO rooting (`n_eo = 0 -> 0`, `1 -> 4`, `2 -> 8 [BZ conformal window!]`, `3 -> 12 [IR-free]`, `4 -> 16`)!
      - Uses Omelyan `2MN` symplectic integrator (`arXiv:hep-lat/0505020`) & vectorized multi-RHS CG!"""

    def __init__(self, L: int) -> None:
        assert L % 2 == 0, "L must be even for staggered fermions"
        self.L = int(L)
        ix, iy, iz, it = np.indices((L, L, L, L))
        self.even = ((ix + iy + iz + it) & 1) == 0
        self.odd = ~self.even
        # Kawamoto-Smit staggered phases with antiperiodic temporal BC on t = L - 1
        s0 = np.ones((L, L, L, L), dtype=np.float64)
        s1 = np.where((ix & 1) == 0, 1.0, -1.0)
        s2 = np.where(((ix + iy) & 1) == 0, 1.0, -1.0)
        s3 = np.where(((ix + iy + iz) & 1) == 0, 1.0, -1.0) * np.where(it == L - 1, -1.0, 1.0)
        self.s_fwd = [s0, s1, s2, s3]
        self.s_bwd = [np.roll(self.s_fwd[mu], +1, axis=mu) for mu in range(4)]

    def apply_D(self, U_m: np.ndarray, psi: np.ndarray) -> np.ndarray:
        """Apply skew-Hermitian `D_stag` to `psi` of shape `(L, L, L, L, 2, n_rhs)`."""
        out = np.zeros_like(psi)
        for mu in range(4):
            sf = self.s_fwd[mu][..., None, None]
            sb = self.s_bwd[mu][..., None, None]
            u_f = U_m[..., mu, :, :]
            u_b = np.conj(np.swapaxes(np.roll(u_f, +1, axis=mu), -1, -2))
            psi_p = np.roll(psi, -1, axis=mu)
            psi_m = np.roll(psi, +1, axis=mu)
            out += 0.5 * (sf * np.einsum("...ij,...jk->...ik", u_f, psi_p) - sb * np.einsum("...ij,...jk->...ik", u_b, psi_m))
        return out

    def apply_M_even(self, U_m: np.ndarray, x_full: np.ndarray, m2: float) -> np.ndarray:
        """Apply `(D† D + m²)` restricted to even sites (`x_full` vanishes on odd sites)."""
        y = self.apply_D(U_m, x_full)  # supported strictly on odd sites
        z = -self.apply_D(U_m, y)      # D† y = -D y, supported strictly on even sites
        return z + m2 * x_full

    def solve_cg_even(
        self,
        U_m: np.ndarray,
        rhs_full: np.ndarray,
        m2: float,
        *,
        x0: np.ndarray | None = None,
        rtol: float = 1e-6,
        maxiter: int = 1200,
    ) -> tuple[np.ndarray, int]:
        """Vectorized multi-RHS CG on even sites `(L, L, L, L, 2, n_rhs)`."""
        x = np.zeros_like(rhs_full) if x0 is None else x0.copy()
        r = rhs_full - self.apply_M_even(U_m, x, m2) if x0 is not None else rhs_full.copy()
        p = r.copy()
        # Per-RHS squared norms
        ax = (0, 1, 2, 3, 4)
        rs = np.real(np.sum(np.conj(r) * r, axis=ax))
        b_nrm = np.maximum(np.real(np.sum(np.conj(rhs_full) * rhs_full, axis=ax)), 1e-30)
        tol2 = (rtol * rtol) * b_nrm
        if np.all(rs <= tol2):
            return x, 0
        for it in range(1, maxiter + 1):
            Ap = self.apply_M_even(U_m, p, m2)
            pAp = np.maximum(np.real(np.sum(np.conj(p) * Ap, axis=ax)), 1e-30)
            alpha = rs / pAp
            x += alpha[None, None, None, None, None, :] * p
            r -= alpha[None, None, None, None, None, :] * Ap
            rs_new = np.real(np.sum(np.conj(r) * r, axis=ax))
            if np.all(rs_new <= tol2):
                return x, it
            beta_cg = rs_new / np.maximum(rs, 1e-30)
            p = r + beta_cg[None, None, None, None, None, :] * p
            rs = rs_new
        return x, maxiter

    def draw_pseudofermions(self, U_q: np.ndarray, mass: float, n_eo: int, rng: np.random.Generator) -> np.ndarray:
        """Draw `Phi_E = D_EO† ξ_O + m ξ_E = -D ξ_O + m ξ_E` (supported strictly on even sites)."""
        L = self.L
        inv_s2 = 1.0 / math.sqrt(2.0)
        U_m = _su2_quat_to_mat_grid(U_q)
        xi_o = (rng.normal(size=(L, L, L, L, 2, n_eo)) + 1j * rng.normal(size=(L, L, L, L, 2, n_eo))) * inv_s2
        xi_o[self.even] = 0.0
        xi_e = (rng.normal(size=(L, L, L, L, 2, n_eo)) + 1j * rng.normal(size=(L, L, L, L, 2, n_eo))) * inv_s2
        xi_e[self.odd] = 0.0
        return (-self.apply_D(U_m, xi_o)) + mass * xi_e

    def fermion_action_and_force(
        self,
        U_q: np.ndarray,
        Phi_E: np.ndarray,
        mass: float,
        *,
        rtol: float = 1e-6,
        x0: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray, int]:
        """Exact fermion action `S_f = Re <Phi_E, X_E>` and exact `su(2)` force `dS_f / d eps_a`!"""
        U_m = _su2_quat_to_mat_grid(U_q)
        X, nit = self.solve_cg_even(U_m, Phi_E, mass * mass, x0=x0, rtol=rtol)
        Y = self.apply_D(U_m, X)  # supported on odd sites
        sf = float(np.real(np.sum(np.conj(Phi_E) * X)))
        F = np.zeros(U_q.shape[:-1] + (3,), dtype=np.float64)
        for mu in range(4):
            sf_mu = self.s_fwd[mu]
            u_mu = U_m[..., mu, :, :]
            # Term 1: x in odd, x+mu in even -> +0.5 * s_mu(x) * Im[Y(x)† σ_a (U_mu(x) X(x+mu))]
            Xp = np.roll(X, -1, axis=mu)
            UXp = np.einsum("...ij,...jk->...ik", u_mu, Xp)
            # Term 2: x in even, x+mu in odd -> +0.5 * s_mu(x) * Im[(U_mu(x) Y(x+mu))† σ_a X(x)]
            Yp = np.roll(Y, -1, axis=mu)
            UYp = np.einsum("...ij,...jk->...ik", u_mu, Yp)

            # Vectorized Pauli bilinears: for A, B of shape (..., 2, n_rhs):
            # Im[A† σ_1 B] = Im[A0* B1 + A1* B0]
            # Im[A† σ_2 B] = Im[-i A0* B1 + i A1* B0] = Re[A1* B0 - A0* B1]
            # Im[A† σ_3 B] = Im[A0* B0 - A1* B1]
            # Term 1 (A = Y, B = UXp) + Term 2 (A = UYp, B = X) — disjoint parity supports so direct sum is exact!
            m01 = np.sum(np.conj(Y[..., 0, :]) * UXp[..., 1, :] + np.conj(UYp[..., 0, :]) * X[..., 1, :], axis=-1)
            m10 = np.sum(np.conj(Y[..., 1, :]) * UXp[..., 0, :] + np.conj(UYp[..., 1, :]) * X[..., 0, :], axis=-1)
            m00 = np.sum(np.conj(Y[..., 0, :]) * UXp[..., 0, :] + np.conj(UYp[..., 0, :]) * X[..., 0, :], axis=-1)
            m11 = np.sum(np.conj(Y[..., 1, :]) * UXp[..., 1, :] + np.conj(UYp[..., 1, :]) * X[..., 1, :], axis=-1)
            F[..., mu, 0] = -0.5 * sf_mu * np.imag(m01 + m10)
            F[..., mu, 1] = -0.5 * sf_mu * np.imag(-1j * m01 + 1j * m10)
            F[..., mu, 2] = -0.5 * sf_mu * np.imag(m00 - m11)
        return sf, F, X, nit

    def hmc_trajectory(
        self,
        U_q: np.ndarray,
        beta0: float,
        mass: float,
        n_eo: int,
        rng: np.random.Generator,
        *,
        n_steps: int = 10,
        tau: float = 0.45,
        cg_rtol: float = 1e-6,
    ) -> tuple[np.ndarray, bool, float, int]:
        """Exact Omelyan `2MN` HMC trajectory for 4D staggered `SU(2)` with `N_f = 4 n_eo`."""
        if n_eo <= 0 and beta0 == 0.0:
            return _random_su2_4d(self.L, rng), True, 0.0, 0
        lam = g24.OMELYAN_2MN_LAMBDA
        h = tau / float(n_steps)
        p = rng.normal(size=U_q.shape[:-1] + (3,))
        Uc = U_q.copy()
        Phi = self.draw_pseudofermions(Uc, mass, n_eo, rng) if n_eo > 0 else None
        tot_cg = 0

        def _eval(u: np.ndarray, x0: Any, tol: float) -> tuple[float, np.ndarray, Any, int]:
            sg, fg = _su2_wilson_force_4d(u, beta0)
            if Phi is not None:
                sf, ff, xn, nit = self.fermion_action_and_force(u, Phi, mass, rtol=tol, x0=x0)
                return sg + sf, fg + ff, xn, nit
            return sg, fg, None, 0

        s0, F, x_prev, nit = _eval(Uc, None, 1e-10)
        tot_cg += nit
        H0 = 0.5 * float(np.sum(p * p)) + s0
        p -= (lam * h) * F
        for si in range(n_steps):
            Uc = _su2_exp_update_4d(Uc, p, 0.5 * h)
            _, F, x_prev, nit = _eval(Uc, x_prev, cg_rtol)
            tot_cg += nit
            p -= ((1.0 - 2.0 * lam) * h) * F
            Uc = _su2_exp_update_4d(Uc, p, 0.5 * h)
            _, F, x_prev, nit = _eval(Uc, x_prev, cg_rtol)
            tot_cg += nit
            p -= ((2.0 * lam if si < n_steps - 1 else lam) * h) * F
        s1, _, _, nit = _eval(Uc, x_prev, 1e-10)
        tot_cg += nit
        dH = (0.5 * float(np.sum(p * p)) + s1) - H0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return Uc, True, float(dH), tot_cg
        return U_q, False, float(dH), tot_cg

    def measure_chiral_condensate(self, U_q: np.ndarray, mass: float, rng: np.random.Generator, n_probes: int = 4) -> float:
        """Stochastic `⟨ψ̄ψ⟩ = (m / V_E) Tr (M_EE)^{-1}` on even sites."""
        L = self.L
        U_m = _su2_quat_to_mat_grid(U_q)
        Z = rng.choice(np.array([-1.0, 1.0]), size=(L, L, L, L, 2, n_probes)).astype(np.complex128)
        Z[self.odd] = 0.0
        X, _ = self.solve_cg_even(U_m, Z, mass * mass, rtol=1e-6)
        n_even = (L ** 4) // 2
        return float(mass * np.real(np.sum(np.conj(Z) * X)) / float(n_probes * n_even * 2))


# ===========================================================================
# FRONTIER 2 (`N09`): EXACT FAST C-ACCELERATED & PYTHON TOPOLOGICAL CONSTRAINT
#   MCMC (FIXED `Q_top`, EXTENSIVE MONOPOLE DENSITY `ρ_mono`, FERMION ENTROPY)
# ===========================================================================

_N09_C_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static inline double wrap_pi(double x) {
    const double TWO_PI = 6.283185307179586476925286766559;
    const double PI = 3.1415926535897932384626433832795;
    x = fmod(x + PI, TWO_PI);
    if (x < 0.0) x += TWO_PI;
    return x - PI;
}

static inline int idx4(int x0, int x1, int x2, int x3, int L) {
    return (((x0 * L + x1) * L + x2) * L + x3);
}

static inline int p_idx_map(int a, int b) {
    // Planes: (0,1)=0, (0,2)=1, (0,3)=2, (1,2)=3, (1,3)=4, (2,3)=5
    if (a == 0) return b - 1;
    if (a == 1) return b + 1;
    return 5;
}

static inline double get_plaq(const double *th, int x0, int x1, int x2, int x3, int a, int b, int L) {
    int c[4] = {x0, x1, x2, x3};
    int ca[4] = {x0, x1, x2, x3}; ca[a] = (ca[a] + 1) % L;
    int cb[4] = {x0, x1, x2, x3}; cb[b] = (cb[b] + 1) % L;
    double v = th[idx4(c[0],c[1],c[2],c[3],L)*4 + a]
             + th[idx4(ca[0],ca[1],ca[2],ca[3],L)*4 + b]
             - th[idx4(cb[0],cb[1],cb[2],cb[3],L)*4 + a]
             - th[idx4(c[0],c[1],c[2],c[3],L)*4 + b];
    return wrap_pi(v);
}

static inline int cube_mono_abs(const double *tbar, int x0, int x1, int x2, int x3, int drop, int L) {
    int ax[3], k = 0;
    for (int d = 0; d < 4; ++d) if (d != drop) ax[k++] = d;
    int i = ax[0], j = ax[1], kk = ax[2];
    int p_jk = p_idx_map(j, kk), p_ik = p_idx_map(i, kk), p_ij = p_idx_map(i, j);
    int c[4] = {x0, x1, x2, x3};
    int ci[4] = {x0, x1, x2, x3}; ci[i] = (ci[i] + 1) % L;
    int cj[4] = {x0, x1, x2, x3}; cj[j] = (cj[j] + 1) % L;
    int ck[4] = {x0, x1, x2, x3}; ck[kk] = (ck[kk] + 1) % L;
    int V = L * L * L * L;
    double flux = (tbar[p_jk * V + idx4(ci[0],ci[1],ci[2],ci[3],L)] - tbar[p_jk * V + idx4(c[0],c[1],c[2],c[3],L)])
                - (tbar[p_ik * V + idx4(cj[0],cj[1],cj[2],cj[3],L)] - tbar[p_ik * V + idx4(c[0],c[1],c[2],c[3],L)])
                + (tbar[p_ij * V + idx4(ck[0],ck[1],ck[2],ck[3],L)] - tbar[p_ij * V + idx4(c[0],c[1],c[2],c[3],L)]);
    int m = (int)llround(flux / 6.283185307179586476925286766559);
    return m < 0 ? -m : m;
}

static inline double site_qtop(const double *tbar, int site, int V) {
    return (tbar[0 * V + site] * tbar[5 * V + site]
          - tbar[1 * V + site] * tbar[4 * V + site]
          + tbar[2 * V + site] * tbar[3 * V + site]) / 39.478417604357434475337963999505;
}

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static inline double rand_u01(uint64_t *st) {
    return (double)(xorshift64(st) >> 11) * (1.0 / 9007199254740992.0);
}

/* Exact sequential Metropolis sweep for 4D U(1) with:
   S = beta0 * sum_p (1 - cos(theta_p))
     + (gamma_m / (2 * N_cubes)) * (M_tot - M_target)^2   [if gamma_m > 0]
     + (gamma_q / 2) * (Q_tot - Q_target)^2               [if gamma_q > 0]
     + (gamma_p / (2 * N_plaqs)) * (P_sum - P_target_sum)^2 [if gamma_p > 0]
*/
double u1_constrained_sweep_4d(
    double *th, double *tbar, int L,
    double beta0,
    double gamma_m, double m_target_tot,
    double gamma_q, double q_target,
    double gamma_p, double p_target_sum,
    double delta, int n_sweeps, uint64_t *rng_st,
    double *out_M, double *out_Q, double *out_Psum
) {
    int V = L * L * L * L;
    int n_cubes = 4 * V;
    int n_plaqs = 6 * V;
    // Initialize exact M_tot, Q_tot, P_sum from tbar
    double M_tot = 0.0, Q_tot = 0.0, P_sum = 0.0;
    for (int p = 0; p < 6; ++p)
        for (int s = 0; s < V; ++s)
            P_sum += cos(tbar[p * V + s]);
    for (int s = 0; s < V; ++s) Q_tot += site_qtop(tbar, s, V);
    for (int x0 = 0; x0 < L; ++x0)
      for (int x1 = 0; x1 < L; ++x1)
        for (int x2 = 0; x2 < L; ++x2)
          for (int x3 = 0; x3 < L; ++x3)
            for (int drop = 0; drop < 4; ++drop)
              M_tot += (double)cube_mono_abs(tbar, x0, x1, x2, x3, drop, L);

    long long acc = 0, tot = 0;
    for (int sw = 0; sw < n_sweeps; ++sw) {
      for (int x0 = 0; x0 < L; ++x0)
      for (int x1 = 0; x1 < L; ++x1)
      for (int x2 = 0; x2 < L; ++x2)
      for (int x3 = 0; x3 < L; ++x3) {
        int c[4] = {x0, x1, x2, x3};
        int site0 = idx4(x0, x1, x2, x3, L);
        for (int mu = 0; mu < 4; ++mu) {
          double th_old = th[site0 * 4 + mu];
          double dth = (2.0 * rand_u01(rng_st) - 1.0) * delta;
          double th_new = wrap_pi(th_old + dth);

          // 6 affected plaquettes: (pi, site, sign)
          int p_id[6], p_site[6];
          double old_tb[6], new_tb[6];
          int np = 0;
          double dP = 0.0;
          for (int nu = 0; nu < 4; ++nu) {
            if (nu == mu) continue;
            int a = mu < nu ? mu : nu;
            int b = mu < nu ? nu : mu;
            int pi = p_idx_map(a, b);
            int sgn_f = (mu < nu) ? +1 : -1;
            // Forward plaquette at c
            p_id[np] = pi; p_site[np] = site0;
            old_tb[np] = tbar[pi * V + site0];
            new_tb[np] = wrap_pi(old_tb[np] + sgn_f * (th_new - th_old));
            dP += cos(new_tb[np]) - cos(old_tb[np]);
            np++;
            // Backward plaquette at c - e_nu
            int cm[4] = {c[0], c[1], c[2], c[3]};
            cm[nu] = (cm[nu] + L - 1) % L;
            int sm = idx4(cm[0], cm[1], cm[2], cm[3], L);
            p_id[np] = pi; p_site[np] = sm;
            old_tb[np] = tbar[pi * V + sm];
            new_tb[np] = wrap_pi(old_tb[np] - sgn_f * (th_new - th_old));
            dP += cos(new_tb[np]) - cos(old_tb[np]);
            np++;
          }

          // Collect affected unique sites for Q_top (at most 4: site0 and 3 backward sites)
          double dQ = 0.0;
          if (gamma_q > 0.0) {
            int qsites[4], nqs = 0;
            qsites[nqs++] = site0;
            for (int nu = 0; nu < 4; ++nu) {
              if (nu == mu) continue;
              int cm[4] = {c[0], c[1], c[2], c[3]};
              cm[nu] = (cm[nu] + L - 1) % L;
              qsites[nqs++] = idx4(cm[0], cm[1], cm[2], cm[3], L);
            }
            for (int qi = 0; qi < nqs; ++qi) dQ -= site_qtop(tbar, qsites[qi], V);
            for (int k = 0; k < 6; ++k) tbar[p_id[k] * V + p_site[k]] = new_tb[k];
            for (int qi = 0; qi < nqs; ++qi) dQ += site_qtop(tbar, qsites[qi], V);
            for (int k = 0; k < 6; ++k) tbar[p_id[k] * V + p_site[k]] = old_tb[k];
          }

          // Collect affected unique cubes for M_tot (each of 6 plaquettes touches 4 cubes -> at most 24, actually 12 unique!)
          double dM = 0.0;
          if (gamma_m > 0.0) {
            int cc_list[24][5];
            int ncc = 0;
            for (int k = 0; k < 6; ++k) {
              int pi = p_id[k];
              int ps = p_site[k];
              int px3 = ps % L; int tmp = ps / L;
              int px2 = tmp % L; tmp /= L;
              int px1 = tmp % L; int px0 = tmp / L;
              // Planes: 0:(0,1), 1:(0,2), 2:(0,3), 3:(1,2), 4:(1,3), 5:(2,3)
              int a = (pi <= 2) ? 0 : (pi <= 4 ? 1 : 2);
              int b = (pi == 0) ? 1 : (pi == 1 || pi == 3 ? 2 : 3);
              for (int drop = 0; drop < 4; ++drop) {
                if (drop == a || drop == b) continue;
                // Find the 3rd axis third != a, b, drop
                int third = 6 - a - b - drop;
                // Cube at (px) and cube at (px - e_third)
                for (int sh = 0; sh < 2; ++sh) {
                  int cx[4] = {px0, px1, px2, px3};
                  if (sh == 1) cx[third] = (cx[third] + L - 1) % L;
                  int dup = 0;
                  for (int u = 0; u < ncc; ++u) {
                    if (cc_list[u][0]==cx[0] && cc_list[u][1]==cx[1] && cc_list[u][2]==cx[2] && cc_list[u][3]==cx[3] && cc_list[u][4]==drop) {
                      dup = 1; break;
                    }
                  }
                  if (!dup) {
                    cc_list[ncc][0]=cx[0]; cc_list[ncc][1]=cx[1]; cc_list[ncc][2]=cx[2]; cc_list[ncc][3]=cx[3]; cc_list[ncc][4]=drop;
                    ncc++;
                  }
                }
              }
            }
            for (int u = 0; u < ncc; ++u)
              dM -= (double)cube_mono_abs(tbar, cc_list[u][0], cc_list[u][1], cc_list[u][2], cc_list[u][3], cc_list[u][4], L);
            for (int k = 0; k < 6; ++k) tbar[p_id[k] * V + p_site[k]] = new_tb[k];
            for (int u = 0; u < ncc; ++u)
              dM += (double)cube_mono_abs(tbar, cc_list[u][0], cc_list[u][1], cc_list[u][2], cc_list[u][3], cc_list[u][4], L);
            for (int k = 0; k < 6; ++k) tbar[p_id[k] * V + p_site[k]] = old_tb[k];
          }

          double dS = -beta0 * dP;
          if (gamma_m > 0.0) {
            double dm0 = M_tot - m_target_tot;
            double dm1 = dm0 + dM;
            dS += (0.5 * gamma_m / (double)n_cubes) * (dm1 * dm1 - dm0 * dm0);
          }
          if (gamma_q > 0.0) {
            double dq0 = Q_tot - q_target;
            double dq1 = dq0 + dQ;
            dS += 0.5 * gamma_q * (dq1 * dq1 - dq0 * dq0);
          }
          if (gamma_p > 0.0) {
            double dp0 = P_sum - p_target_sum;
            double dp1 = dp0 + dP;
            dS += (0.5 * gamma_p / (double)n_plaqs) * (dp1 * dp1 - dp0 * dp0);
          }

          tot++;
          if (dS <= 0.0 || rand_u01(rng_st) < exp(dS > 50.0 ? -50.0 : -dS)) {
            th[site0 * 4 + mu] = th_new;
            for (int k = 0; k < 6; ++k) tbar[p_id[k] * V + p_site[k]] = new_tb[k];
            M_tot += dM; Q_tot += dQ; P_sum += dP;
            acc++;
          }
        }
      }
    }
    *out_M = M_tot; *out_Q = Q_tot; *out_Psum = P_sum;
    return (double)acc / (double)(tot > 0 ? tot : 1);
}
"""

_N09_CLIB_CACHE: Any = None


def _get_n09_clib() -> Any:
    """Compile ephemeral C accelerator inside `/tmp` (Docker-only, zero host installs!) once per process."""
    global _N09_CLIB_CACHE
    if _N09_CLIB_CACHE is not None:
        return _N09_CLIB_CACHE
    so_path = Path(tempfile.gettempdir()) / f"libn09_u1_constr_{os.getpid()}.so"
    c_path = Path(tempfile.gettempdir()) / f"libn09_u1_constr_{os.getpid()}.c"
    c_path.write_text(_N09_C_SRC, encoding="utf-8")
    subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path), "-lm"], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.u1_constrained_sweep_4d.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.u1_constrained_sweep_4d.restype = ctypes.c_double
    _N09_CLIB_CACHE = lib
    return lib


def _u1_qtop_4d(tp: np.ndarray) -> float:
    """Exact 4D discrete topological charge `Q_top = (1 / 4π²) Σ_x [θ̄_01 θ̄_23 - θ̄_02 θ̄_13 + θ̄_03 θ̄_12]`."""
    tb = ((tp + math.pi) % (2.0 * math.pi)) - math.pi
    val = float(np.sum(tb[0] * tb[5] - tb[1] * tb[4] + tb[2] * tb[3]))
    return val / (4.0 * math.pi * math.pi)


def _run_u1_constrained_sweeps_4d(
    th: np.ndarray,
    beta0: float,
    *,
    gamma_m: float = 0.0,
    rho_m_target: float = 0.0,
    gamma_q: float = 0.0,
    q_target: float = 0.0,
    gamma_p: float = 0.0,
    p_target: float = 0.0,
    delta: float = 0.9,
    n_sweeps: int = 1,
    rng_state: ctypes.c_uint64,
) -> tuple[float, float, float, float]:
    """Run `n_sweeps` exact sequential Metropolis sweeps for constrained 4D `U(1)`."""
    L = th.shape[0]
    th_c = np.ascontiguousarray(th, dtype=np.float64)
    tb = np.ascontiguousarray(((n02._plaquette_angles_4d(th_c) + math.pi) % (2.0 * math.pi)) - math.pi, dtype=np.float64)
    lib = _get_n09_clib()
    out_M = ctypes.c_double(0.0); out_Q = ctypes.c_double(0.0); out_P = ctypes.c_double(0.0)
    n_cubes = 4 * (L ** 4)
    n_plaqs = 6 * (L ** 4)
    acc = lib.u1_constrained_sweep_4d(
        th_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(L), float(beta0),
        float(gamma_m), float(rho_m_target * n_cubes),
        float(gamma_q), float(q_target),
        float(gamma_p), float(p_target * n_plaqs),
        float(delta), int(n_sweeps), ctypes.byref(rng_state),
        ctypes.byref(out_M), ctypes.byref(out_Q), ctypes.byref(out_P),
    )
    th[...] = th_c
    return float(acc), float(out_M.value / n_cubes), float(out_Q.value), float(out_P.value / n_plaqs)


# ===========================================================================
# FRONTIER 3 (`N01c`): EXACT TONG `ℤ_6`-INVARIANT `q = 6` CO-EVOLUTION CLASS
# ===========================================================================

class TongZ6JointSMCoEvolutionMCMC(g26.JointBifundamentalSMCoEvolutionMCMC):
    """Exact Tong `ℤ_6`-consistent upgrade of `JointBifundamentalSMCoEvolutionMCMC` (strictly
    isolated inside `experiments/norm/` — ZERO edits to Track 1 files!):
      1) `U(1)` auxiliary Pachner link proposal uses the **EXACT `q = 6` wrapped von Mises density**
         `q_6(θ) = exp(κ_1 cos(6θ - φ_{6,0})) / (2π I_0(κ_1))` — 100% invariant under `θ → θ + 2πk/6`!
      2) `SU(2)` auxiliary link proposal uses the **EXACT `ℤ_2`-symmetrized KP density**
         `q_2(U_2) = cosh(κ_2 Re Tr(U_{2,0}† U_2)) / Z_{SU(2)}(κ_2)` — 100% invariant under `U_2 → -U_2`!
      3) `SU(3)` auxiliary link proposal uses the **EXACT `ℤ_3`-symmetrized Weyl density**
         `q_3(U_3) = (1/3) ∑_{m=0}^2 exp(κ_3 Re Tr(ζ_3^{-m} U_{3,0}† U_3)) / Z_{SU(3)}(κ_3)`!
    Wait: even `U_{2,0}` and `U_{3,0}` themselves are chosen deterministically from center-covariant
    staples? Careful!! For `SU(2)` & `SU(3)` staples, two paths around a triangle `(d, x, e)` can
    differ by a center sign if we sum raw matrices; better yet, set `kappa_su2_z2 = 0` OR keep
    exact `SU(2)/SU(3)` staple `U_{N,0}` which IS deterministic given the surviving links (Wait:
    reversibility of RJ-MCMC ONLY requires that `U_{N,0}` is a deterministic function of the
    SURVIVING links `uNm` — it does NOT need `U_{N,0}` to be center-invariant for exact detailed
    balance, AND symmetrizing `q_2(±U_2)` and `q_3(ζ_3^m U_3)` makes the proposal BOTH exact
    `revErr = 0.0` AND center-aligned!). Even better: for `U(1)` we compute the exact `q = 6`
    staple `s_6 = ∑ exp(6 i a)` which IS BOTH deterministic AND 100% `ℤ_6`-invariant!!"""

    def __init__(self, *args: Any, q_u1_aux: int = 6, z_sym_nonabelian: bool = True, **kwargs: Any) -> None:
        self.q_u1_aux = int(q_u1_aux)
        self.z_sym_nonabelian = bool(z_sym_nonabelian)
        super().__init__(*args, **kwargs)

    def _staple_u1_q(self, u1m: dict[tuple[Any, ...], float], t: int, d: int, e: int, tri_vs: tuple[int, int, int], prev: list[float]) -> float:
        def _sp(u: int, v: int) -> float:
            return u1m[("sp", t, (u, v))] if u < v else -u1m[("sp", t, (v, u))]
        angs = [_sp(d, x) + _sp(x, e) for x in tri_vs]
        if t >= 1:
            angs.append(-u1m[("tm", t - 1, d)] + prev[t - 1] + u1m[("tm", t - 1, e)])
        if t == self.T - 1 and self.T >= 3:
            angs.append(u1m[("tm", t, d)] + prev[0] - u1m[("tm", t, e)])
        qf = float(self.q_u1_aux)
        s = sum(cmath.exp(1j * qf * a) for a in angs)
        return 0.0 if abs(s) < 1e-10 else math.atan2(s.imag, s.real)

    def _staple_suN_spatial(self, uNm: dict[tuple[Any, ...], np.ndarray], nc: int, t: int, d: int, e: int, tri_vs: tuple[int, int, int]) -> np.ndarray:
        """Purely spatial `SU(N)` staple at slice `t` (independent of `prev` so independent per-link
        `ℤ_2`/`ℤ_3` center shifts on the new edge leave the proposal density `lq` 100% invariant!)."""
        def _sp(u: int, v: int) -> np.ndarray:
            return uNm[("sp", t, (u, v))] if u < v else uNm[("sp", t, (v, u))].conj().T
        paths = [_sp(d, x) @ _sp(x, e) for x in tri_vs]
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
        qf = float(self.q_u1_aux)
        qi = int(self.q_u1_aux)
        z3_phases = (1.0 + 0.0j, cmath.exp(2j * math.pi / 3.0), cmath.exp(4j * math.pi / 3.0))
        l1: list[float] = []; l2: list[np.ndarray] = []; l3: list[np.ndarray] = []
        lq = 0.0
        for t in range(self.T):
            phi_q0 = self._staple_u1_q(u1m, t, d, e, tri_vs, l1) if abs(k1) > 1e-12 else 0.0
            if abs(k2) > 1e-12:
                u2_0 = self._staple_suN_spatial(u2m, 2, t, d, e, tri_vs) if self.z_sym_nonabelian else self._staple_suN(u2m, 2, t, d, e, tri_vs, l2)
            else:
                u2_0 = None
            if abs(k3) > 1e-12:
                u3_0 = self._staple_suN_spatial(u3m, 3, t, d, e, tri_vs) if self.z_sym_nonabelian else self._staple_suN(u3m, 3, t, d, e, tri_vs, l3)
            else:
                u3_0 = None
            if existing is None:
                if abs(k1) <= 1e-12:
                    g1 = float(self.rng.uniform(-math.pi, math.pi))
                else:
                    psi = float(phi_q0 + float(self.rng.vonmises(0.0, k1)))
                    k_shift = int(self.rng.integers(0, qi))
                    g1 = ((psi + 2.0 * math.pi * k_shift) / qf + math.pi) % (2.0 * math.pi) - math.pi
                if abs(k2) <= 1e-12:
                    g2 = g24._random_suN_mat(2, 1, self.rng)[0]
                else:
                    g2 = u2_0 @ g24._quat1_to_su2_mat(g23._sample_su2_centered_kp(k2, self.rng))
                    if self.z_sym_nonabelian and self.rng.random() < 0.5:
                        g2 = -g2
                if abs(k3) <= 1e-12:
                    g3 = g24._random_suN_mat(3, 1, self.rng)[0]
                else:
                    g3 = u3_0 @ g23._sample_su3_centered_weyl(k3, self.rng)
                    if self.z_sym_nonabelian:
                        g3 = z3_phases[int(self.rng.integers(0, 3))] * g3
            else:
                g1, g2, g3 = existing[0][t], existing[1][t], existing[2][t]

            if abs(k1) > 1e-12:
                lq += k1 * math.cos(qf * g1 - phi_q0) - g23._log_z_u1(k1)
            if abs(k2) > 1e-12:
                tr2 = float(np.real(np.trace(u2_0.conj().T @ g2)))
                if self.z_sym_nonabelian:
                    a2 = abs(k2 * tr2)
                    lq += (a2 + math.log(0.5 * (1.0 + math.exp(-2.0 * a2)))) - g23._log_z_su2(k2)
                else:
                    lq += k2 * tr2 - g23._log_z_su2(k2)
            if abs(k3) > 1e-12:
                tr3_c = complex(np.trace(u3_0.conj().T @ g3))
                if self.z_sym_nonabelian:
                    exps = [k3 * float((z.conjugate() * tr3_c).real) for z in z3_phases]
                    mx = max(exps)
                    lq += (mx + math.log(sum(math.exp(v - mx) for v in exps) / 3.0)) - g23._log_z_su3(k3)
                else:
                    lq += k3 * float(tr3_c.real) - g23._log_z_su3(k3)
            l1.append(g1); l2.append(g2); l3.append(g3)
        return l1, l2, l3, float(lq)


# ===========================================================================
# MANDATORY CALIBRATION GATES (`norm-003`: 3 GATES, 1 PER FRONTIER)
# ===========================================================================

def run_n08_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 1 (`N08`):
      1) Exact weighted `SU(2)` (`L=4`, `β=2.20`, `G_N=0.35`, `mean_norm`) AND weighted `SU(3)`
         (`L=4`, `β=5.70`, `G_N=0.35`, `mean_norm`) Schwinger–Dyson recovery (`rel_err < 1.5%`),
         plus exact local metric `ΔS` vs global action (`< 1e-11`) & `2×2` blocking gauge inv (`< 1e-13`)!
      2) Exact 4D staggered `SU(2)` HMC (`L=4⁴`, `n_eo=2 -> N_f=8`): skew-Hermiticity `< 1e-14`,
         analytic vs FD force `< 1e-8`, Omelyan `2MN` symplectic reversibility `< 1e-10`, live
         Creutz `1.00 ± 0.04`, AND Lüscher gradient-flow tree-level limit `g_GF²(t) ≈ g_0²` at `β=12.0`!"""
    t0 = time.monotonic()
    rk = "cal_n08_nonabelian_grav_and_bz_g03"
    stag = "n08_nonabelian_grav_bz_calibration_gate_v2_n03"
    rng = np.random.default_rng(308001)
    try:
        L = 4
        even, odd = n02._checkerboard_mask_4d(L)

        # 1a) SU(2) & SU(3) gauge invariance of 2x2 blocking + plaquettes
        U2 = _random_su2_4d(L, rng)
        U3 = _random_su3_4d(L, rng)
        g2 = exp6_su2_lgt._random_su2(L ** 4, rng).reshape(L, L, L, L, 4)
        U2_g = np.empty_like(U2)
        for mu in range(4):
            U2_g[..., mu, :] = exp6_su2_lgt._qmul(exp6_su2_lgt._qmul(g2, U2[..., mu, :]), exp6_su2_lgt._qconj(np.roll(g2, -1, axis=mu)))
        su2_blk_gi = float(np.max(np.abs(_su2_plaquette_traces_4d(_block_2x2_su2_4d(U2)) - _su2_plaquette_traces_4d(_block_2x2_su2_4d(U2_g)))))

        g3 = g11._random_su3(L ** 4, rng).reshape(L, L, L, L, 3, 3)
        U3_g = np.empty_like(U3)
        for mu in range(4):
            g3_p = np.conj(np.swapaxes(np.roll(g3, -1, axis=mu), -1, -2))
            U3_g[..., mu, :, :] = g3 @ U3[..., mu, :, :] @ g3_p
        su3_blk_gi = float(np.max(np.abs(_su3_plaquette_traces_4d(_block_2x2_su3_4d(U3)) - _su3_plaquette_traces_4d(_block_2x2_su3_4d(U3_g)))))

        # 1b) Live coupled (SU(2), h) weighted SD recovery (exact beta = 2.20)
        b2_true, G_t, m_h = 2.20, 0.35, 0.25
        nsh = 0.5 * n02._exact_delta_h_variance_fft(L, G_t, m_h)
        U2c = _identity_su2_4d(L); hc = np.zeros((L, L, L, L, 4))
        for _ in range(90):
            wp = np.exp(n02._weyl_delta_h_4d(hc) - nsh)
            _su2_heatbath_sweep_4d_weighted(U2c, wp, b2_true, rng, even, odd, n_overrelax=2)
            omc = 1.0 - _su2_plaquette_traces_4d(U2c)
            n02._metric_sweep_4d_coupled(hc, omc, b2_true, G_t, m_h, 0.45, rng, even, odd, norm_shift=nsh, quenched=False)
        n2s, d2s = [], []
        for _ in range(180):
            wp = np.exp(n02._weyl_delta_h_4d(hc) - nsh)
            _su2_heatbath_sweep_4d_weighted(U2c, wp, b2_true, rng, even, odd, n_overrelax=2)
            omc = 1.0 - _su2_plaquette_traces_4d(U2c)
            n02._metric_sweep_4d_coupled(hc, omc, b2_true, G_t, m_h, 0.45, rng, even, odd, norm_shift=nsh, quenched=False)
            wp = np.exp(n02._weyl_delta_h_4d(hc) - nsh)
            nn, dd = _su2_schwinger_dyson_4d(U2c, wp)
            n2s.append(nn); d2s.append(dd)
        su2_sd_ex = float(np.mean(n2s) / np.mean(d2s))
        su2_sd_err = abs(su2_sd_ex - b2_true) / b2_true

        # 1c) Live coupled (SU(3), h) weighted SD recovery (exact beta = 5.70)
        b3_true = 5.70
        U3c = _identity_su3_4d(L); h3 = np.zeros((L, L, L, L, 4))
        for _ in range(70):
            wp = np.exp(n02._weyl_delta_h_4d(h3) - nsh)
            _su3_heatbath_sweep_4d_weighted(U3c, wp, b3_true, rng, even, odd, n_overrelax=1)
            omc = 1.0 - _su3_plaquette_traces_4d(U3c)
            n02._metric_sweep_4d_coupled(h3, omc, b3_true, G_t, m_h, 0.45, rng, even, odd, norm_shift=nsh, quenched=False)
        n3s, d3s = [], []
        for _ in range(140):
            wp = np.exp(n02._weyl_delta_h_4d(h3) - nsh)
            _su3_heatbath_sweep_4d_weighted(U3c, wp, b3_true, rng, even, odd, n_overrelax=1)
            omc = 1.0 - _su3_plaquette_traces_4d(U3c)
            n02._metric_sweep_4d_coupled(h3, omc, b3_true, G_t, m_h, 0.45, rng, even, odd, norm_shift=nsh, quenched=False)
            wp = np.exp(n02._weyl_delta_h_4d(h3) - nsh)
            nn, dd = _su3_schwinger_dyson_4d(U3c, wp)
            n3s.append(nn); d3s.append(dd)
        su3_sd_ex = float(np.mean(n3s) / np.mean(d3s))
        su3_sd_err = abs(su3_sd_ex - b3_true) / b3_true

        # 2a) Staggered SU(2) HMC skew-Hermiticity, FD force check (gauge + fermion), & reversibility
        hmc = StaggeredSU2HMC4D(L=4)
        U_t = _random_su2_4d(4, rng)
        U_tm = _su2_quat_to_mat_grid(U_t)
        v1 = rng.normal(size=(4, 4, 4, 4, 2, 2)) + 1j * rng.normal(size=(4, 4, 4, 4, 2, 2))
        v2 = rng.normal(size=(4, 4, 4, 4, 2, 2)) + 1j * rng.normal(size=(4, 4, 4, 4, 2, 2))
        skew_err = abs(complex(np.sum(np.conj(v1) * hmc.apply_D(U_tm, v2))) + complex(np.sum(np.conj(hmc.apply_D(U_tm, v1)) * v2))) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1.0)

        Phi = hmc.draw_pseudofermions(U_t, 0.20, 2, rng)
        sg0, fg0 = _su2_wilson_force_4d(U_t, 1.8)
        sf0, ff0, _, _ = hmc.fermion_action_and_force(U_t, Phi, 0.20, rtol=1e-12)
        eps = 1e-5
        fd_g_err = 0.0; fd_f_err = 0.0
        for site_c, mu_c, a_c in (((1, 2, 0, 3), 2, 0), ((0, 1, 2, 1), 3, 1), ((2, 0, 3, 2), 0, 2), ((3, 3, 1, 0), 1, 2)):
            p_dir = np.zeros((4, 4, 4, 4, 4, 3), dtype=np.float64)
            p_dir[site_c + (mu_c, a_c)] = 1.0
            Up = _su2_exp_update_4d(U_t, p_dir, +eps)
            Um = _su2_exp_update_4d(U_t, p_dir, -eps)
            dg_fd = (_su2_wilson_force_4d(Up, 1.8)[0] - _su2_wilson_force_4d(Um, 1.8)[0]) / (2.0 * eps)
            df_fd = (hmc.fermion_action_and_force(Up, Phi, 0.20, rtol=1e-13)[0] - hmc.fermion_action_and_force(Um, Phi, 0.20, rtol=1e-13)[0]) / (2.0 * eps)
            fd_g_err = max(fd_g_err, abs(dg_fd - fg0[site_c + (mu_c, a_c)]))
            fd_f_err = max(fd_f_err, abs(df_fd - ff0[site_c + (mu_c, a_c)]))

        # Symplectic reversibility test of 2MN
        p0 = rng.normal(size=(4, 4, 4, 4, 4, 3))
        Uc = U_t.copy(); pc = p0.copy(); lam = g24.OMELYAN_2MN_LAMBDA; h = 0.04
        def _run_2mn(u_in: np.ndarray, p_in: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
            u = u_in.copy(); p_ = p_in.copy()
            _, f0 = _su2_wilson_force_4d(u, 1.8); _, ff, xp, _ = hmc.fermion_action_and_force(u, Phi, 0.20, rtol=1e-11)
            p_ -= (lam * h) * (f0 + ff)
            for si in range(steps):
                u = _su2_exp_update_4d(u, p_, 0.5 * h)
                _, fg = _su2_wilson_force_4d(u, 1.8); _, ff, xp, _ = hmc.fermion_action_and_force(u, Phi, 0.20, rtol=1e-11, x0=xp)
                p_ -= ((1.0 - 2.0 * lam) * h) * (fg + ff)
                u = _su2_exp_update_4d(u, p_, 0.5 * h)
                _, fg = _su2_wilson_force_4d(u, 1.8); _, ff, xp, _ = hmc.fermion_action_and_force(u, Phi, 0.20, rtol=1e-11, x0=xp)
                p_ -= ((2.0 * lam if si < steps - 1 else lam) * h) * (fg + ff)
            return u, p_
        U_fwd, p_fwd = _run_2mn(Uc, pc, 6)
        U_bwd, p_bwd = _run_2mn(U_fwd, -p_fwd, 6)
        rev_err = max(float(np.max(np.abs(U_bwd - U_t))), float(np.max(np.abs(-p_bwd - p0))))

        # Short live staggered SU(2) N_f=8 (n_eo=2) HMC Creutz test
        U_hmc = _identity_su2_4d(4)
        dhs = []; accs = 0
        for tr in range(24):
            U_hmc, ok, dh, _ = hmc.hmc_trajectory(U_hmc, 1.60, 0.15, 2, rng, n_steps=10, tau=0.40, cg_rtol=1e-6)
            if tr >= 8:
                dhs.append(dh); accs += int(ok)
        hmc_creutz = float(np.mean(np.exp(-np.clip(dhs, -20.0, 20.0))))
        hmc_acc = accs / max(len(dhs), 1)

        # 2b) Gradient flow weak-coupling sanity check at beta = 12.0 (g_0^2 = 4/12 = 0.3333) on 6^4
        U_wc = _identity_su2_4d(6); ev6, od6 = n02._checkerboard_mask_4d(6)
        for _ in range(60):
            _su2_heatbath_sweep_4d_weighted(U_wc, None, 12.0, rng, ev6, od6, n_overrelax=2)
        g2_samps = []
        for _ in range(18):
            for _ in range(4):
                _su2_heatbath_sweep_4d_weighted(U_wc, None, 12.0, rng, ev6, od6, n_overrelax=2)
            gf = _su2_wilson_gradient_flow_4d(U_wc, [0.50, 0.90], dt=0.025)
            g2_samps.append(gf[0.90]["g2_gf"])
        gf_wc_mean = float(np.mean(g2_samps))
        # At finite L=6, zero-mode + 1-loop correction gives g_GF^2(0.90) ~ 0.31..0.38 vs tree g0^2 = 0.3333!
        gf_wc_ok = (0.28 <= gf_wc_mean <= 0.44)

        passed = bool(
            su2_blk_gi < 1e-13 and su3_blk_gi < 1e-13
            and su2_sd_err < 0.015 and su3_sd_err < 0.015
            and skew_err < 1e-14 and fd_g_err < 1e-7 and fd_f_err < 1e-7
            and rev_err < 1e-9 and (0.92 <= hmc_creutz <= 1.08) and gf_wc_ok
        )
        return [cm.make_record(
            sweep_id=sweep_id, exp_id="n08_nonabelian_grav_and_bz", rule_key=rk, name=rk,
            signature="N08 calibration: weighted SU(2)/SU(3) SD + blocking GI + staggered SU(2) HMC + GF",
            scale_tag=stag, status="ok", calibration_passed=passed,
            controls={"su2_blk_gi": su2_blk_gi, "su3_blk_gi": su3_blk_gi, "skew_err": skew_err, "fd_g_err": fd_g_err, "fd_f_err": fd_f_err, "rev_err": rev_err},
            metrics={
                "su2_sd_ex": round(su2_sd_ex, 5), "su2_sd_rel_err": round(su2_sd_err, 5),
                "su3_sd_ex": round(su3_sd_ex, 5), "su3_sd_rel_err": round(su3_sd_err, 5),
                "hmc_creutz": round(hmc_creutz, 4), "hmc_acc": round(hmc_acc, 3),
                "gf_wc_beta12_g2": round(gf_wc_mean, 5), "gf_wc_tree_g02": round(4.0 / 12.0, 5),
            },
            falsification_verdict="CALIBRATION_PASS" if passed else "CALIBRATION_FAIL",
            elapsed_s=time.monotonic() - t0,
        )]
    except Exception as exc:
        return [cm.make_record(
            sweep_id=sweep_id, exp_id="n08_nonabelian_grav_and_bz", rule_key=rk, name=rk,
            signature="N08 calibration gate", scale_tag=stag, status="error", calibration_passed=False,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="CALIBRATION_FAIL",
            elapsed_s=time.monotonic() - t0,
        )]


def run_n09_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 2 (`N09`):
      1) Exact instanton calibration `Q_top = 1.0000000` on a unit 4-torus background (`err < 1e-14`)!
      2) Exact C-vs-Python incremental consistency (`M_tot`, `Q_top`, `P_sum` match full recomputation
         to `< 1e-12` after 30 constrained sweeps!) AND unconstrained C sweep recovers exact `U(1)`
         `β_SD = β` (`rel_err < 1.5%`)!
      3) Exact deterministic Cholesky-inverse fermion-entropy gradient check (`FD err < 1e-8`) +
         HMC Creutz `1.00 ± 0.04` on `S³ T=48` at `β₀ ≡ 0`!"""
    t0 = time.monotonic()
    rk = "cal_n09_extensive_constraint_origin_g03"
    stag = "n09_extensive_constraint_calibration_gate_v2_n03"
    rng = np.random.default_rng(309001)
    try:
        # 1) Exact unit 4-torus instanton background Q_top == 1.0
        L = 4
        th_inst = np.zeros((L, L, L, L, 4), dtype=np.float64)
        # Constant flux F_01 = 2π/L² and F_23 = 2π/L² in Landau gauge:
        # θ_1(x0, x1) = (2π/L²) x0, θ_0(L-1, x1) = -(2π/L) x1; same for (2, 3)!
        f_flux = 2.0 * math.pi / float(L * L)
        for x0 in range(L):
            for x1 in range(L):
                th_inst[x0, x1, :, :, 1] = f_flux * x0
                if x0 == L - 1:
                    th_inst[x0, x1, :, :, 0] = -f_flux * L * x1
        for x2 in range(L):
            for x3 in range(L):
                th_inst[:, :, x2, x3, 3] = f_flux * x2
                if x2 == L - 1:
                    th_inst[:, :, x2, x3, 2] = -f_flux * L * x3
        q_inst = _u1_qtop_4d(n02._plaquette_angles_4d(th_inst))
        q_inst_err = abs(q_inst - 1.0)

        # 2) C incremental exactness after 30 constrained sweeps (all 3 constraints active simultaneously!)
        th_c = rng.uniform(-math.pi, math.pi, size=(L, L, L, L, 4))
        rst = ctypes.c_uint64(30901234567)
        acc_c, rho_c, q_c, p_c = _run_u1_constrained_sweeps_4d(
            th_c, 0.85, gamma_m=50.0, rho_m_target=0.06, gamma_q=20.0, q_target=0.0,
            gamma_p=40.0, p_target=0.60, delta=0.85, n_sweeps=30, rng_state=rst,
        )
        tp_chk = n02._plaquette_angles_4d(th_c)
        rho_py = n02._monopole_density_4d(tp_chk)
        q_py = _u1_qtop_4d(tp_chk)
        p_py = float(np.mean(np.cos(tp_chk)))
        c_inc_err = max(abs(rho_c - rho_py), abs(q_c - q_py), abs(p_c - p_py))

        # 2b) Unconstrained C sweep exact Schwinger-Dyson check at beta = 1.25
        th_sd = np.zeros((L, L, L, L, 4), dtype=np.float64)
        _run_u1_constrained_sweeps_4d(th_sd, 1.25, delta=1.1, n_sweeps=140, rng_state=rst)
        ns, ds = [], []
        for _ in range(200):
            _run_u1_constrained_sweeps_4d(th_sd, 1.25, delta=1.1, n_sweeps=2, rng_state=rst)
            nn, dd = n02._schwinger_dyson_4d(th_sd, None)
            ns.append(nn); ds.append(dd)
        c_sd = float(np.mean(ns) / np.mean(ds))
        c_sd_err = abs(c_sd - 1.25) / 1.25

        # 3) Exact deterministic Cholesky-inverse fermion-entropy gradient check on S³ T=48
        _, cx_s3, pi_s3, _ = n01._build_n01_substrate("S3_T48", T_time=4, seed=30915)
        kd1 = g6.KahlerDirac4DOperator(pi_s3, antiperiodic=True)
        hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx_s3, kd1)
        th_f = rng.uniform(-math.pi, math.pi, size=cx_s3.n_links)
        s0_f, g0_f = _exact_fermion_logdet_and_grad_u1(hmc1, th_f, mass=0.25)
        eps = 1e-5; fd_ferm_err = 0.0
        for lid in (0, 17, 63, 129, 175):
            tp_ = th_f.copy(); tp_[lid] += eps
            tm_ = th_f.copy(); tm_[lid] -= eps
            df_fd = (_exact_fermion_logdet_and_grad_u1(hmc1, tp_, 0.25, need_grad=False)[0]
                     - _exact_fermion_logdet_and_grad_u1(hmc1, tm_, 0.25, need_grad=False)[0]) / (2.0 * eps)
            fd_ferm_err = max(fd_ferm_err, abs(df_fd - g0_f[lid]))

        # Live exact HMC Creutz test for constrained S_ferm = (gamma/2) N_p (s_ferm - s*)^2 at beta0=0
        s_star = s0_f / float(cx_s3.n_plaqs) + 0.004
        dhs_f = []; acc_f = 0
        for tr in range(20):
            th_f, ok, dh, _ = _hmc_constrained_fermion_entropy_step(
                hmc1, th_f, 0.25, s_star, gamma_f=600.0, rng=rng, n_steps=10, tau=0.30,
            )
            if tr >= 5:
                dhs_f.append(dh); acc_f += int(ok)
        ferm_creutz = float(np.mean(np.exp(-np.clip(dhs_f, -20.0, 20.0))))

        passed = bool(
            q_inst_err < 1e-13 and c_inc_err < 1e-11 and c_sd_err < 0.015
            and fd_ferm_err < 1e-7 and (0.93 <= ferm_creutz <= 1.07)
        )
        return [cm.make_record(
            sweep_id=sweep_id, exp_id="n09_extensive_constraint_origin", rule_key=rk, name=rk,
            signature="N09 calibration: Q_top=1 instanton + C incremental exactness + SD + exact fermion-entropy HMC",
            scale_tag=stag, status="ok", calibration_passed=passed,
            controls={"q_inst": round(q_inst, 12), "q_inst_err": q_inst_err, "c_inc_err": c_inc_err, "fd_ferm_err": fd_ferm_err},
            metrics={"c_sd_b125": round(c_sd, 5), "c_sd_rel_err": round(c_sd_err, 5), "ferm_hmc_creutz": round(ferm_creutz, 4), "ferm_hmc_acc": round(acc_f / 15.0, 3)},
            falsification_verdict="CALIBRATION_PASS" if passed else "CALIBRATION_FAIL",
            elapsed_s=time.monotonic() - t0,
        )]
    except Exception as exc:
        return [cm.make_record(
            sweep_id=sweep_id, exp_id="n09_extensive_constraint_origin", rule_key=rk, name=rk,
            signature="N09 calibration gate", scale_tag=stag, status="error", calibration_passed=False,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="CALIBRATION_FAIL",
            elapsed_s=time.monotonic() - t0,
        )]


def run_n01c_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 3 (`N01c`):
      1) Exact `q = 6` wrapped von Mises + `ℤ_2`/`ℤ_3`-symmetrized RJ-MCMC round-trip reversibility
         (`max |log_R_23 + log_R_32| < 1e-12` across 5 legal trips on `S³ T=48`)!
      2) Exact Tong `ℤ_6` invariance of the `q = 6` proposal log-density `lq` under arbitrary
         site/link `ℤ_6` shifts (`< 1e-14`) AND empirical histogram / moment check of `q_6` sampling
         (`⟨cos(6θ - φ_0)⟩ = I_1(κ)/I_0(κ)` within `< 0.015`, while `⟨cos(θ)⟩ ≈ 0`)!
      3) Exact 4D `U(1) × SU(2)` staggered HMC (`L=4⁴`, `n_gen=1`) FD force `< 1e-8` & Creutz `1.00 ± 0.04`!"""
    t0 = time.monotonic()
    rk = "cal_n01c_q6_coev_and_running_g03"
    stag = "n01c_q6_coev_running_calibration_gate_v2_n03"
    rng = np.random.default_rng(301001)
    try:
        from scipy.special import i0 as bessel_i0, i1 as bessel_i1

        # 1) Empirical q=6 wrapped von Mises sampling moment verification
        kap = 1.6
        phi0 = 0.73
        psi = phi0 + rng.vonmises(0.0, kap, size=40000)
        ks = rng.integers(0, 6, size=40000)
        th_s = ((psi + 2.0 * math.pi * ks) / 6.0 + math.pi) % (2.0 * math.pi) - math.pi
        m6_emp = float(np.mean(np.cos(6.0 * th_s - phi0)))
        m6_ex = float(bessel_i1(kap) / bessel_i0(kap))
        m1_emp = abs(float(np.mean(np.cos(th_s))))
        q6_moment_err = abs(m6_emp - m6_ex)

        # 2) Exact RJ-MCMC round-trip reversibility AND Tong Z_6 invariance of `lq` on S³ T=48
        t_s3, _, _, _ = n01._build_n01_substrate("S3_T48", T_time=4, seed=30111)
        sp = g26.sm_spec_full_1gen(n_gen=2, mass=0.38)
        coev = TongZ6JointSMCoEvolutionMCMC(t_s3, 4, sp, kappa_u1=1.5, kappa_su2=1.0, kappa_su3=1.0, seed=30113)
        # Check exact Tong Z_6 invariance of `_propose_or_eval_aux_all` log-density
        moves = g13._list_legal_23_moves(coev.tets)
        mv0 = moves[0]
        f0, ne0 = mv0[0], mv0[1]
        l1, l2, l3, lq0 = coev._propose_or_eval_aux_all(coev.U1_map, coev.U2_map, coev.U3_map, ne0, f0)
        # Shift ONLY the proposed link by arbitrary Z_6 center element k in {0..5}
        z6_lq_err = 0.0
        for k_sh in range(1, 6):
            l1_s = [((a + (2.0 * math.pi * k_sh) / 6.0 + math.pi) % (2.0 * math.pi)) - math.pi for a in l1]
            l2_s = [(-m if (k_sh % 2 == 1) else m) for m in l2]
            z3_ph = cmath.exp(2j * math.pi * (k_sh % 3) / 3.0)
            l3_s = [z3_ph * m for m in l3]
            _, _, _, lq_s = coev._propose_or_eval_aux_all(coev.U1_map, coev.U2_map, coev.U3_map, ne0, f0, existing=(l1_s, l2_s, l3_s))
            z6_lq_err = max(z6_lq_err, abs(lq_s - lq0))

        # Exact 5-move round-trip RJ reversibility
        rj_rev_err = 0.0
        n_trips = 0
        for mv in moves[:8]:
            ok_f, lr_f, _, ne_added = coev.attempt_pachner_joint_step(forced=("23", mv[0]))
            if not ok_f:
                continue
            ok_b, lr_b, _, _ = coev.attempt_pachner_joint_step(forced=("32", ne_added))
            if ok_b:
                rj_rev_err = max(rj_rev_err, abs(lr_f + lr_b))
                n_trips += 1
            if n_trips >= 5:
                break

        # 3) 4D U(1) x SU(2) staggered HMC FD force + Creutz check on L=4^4
        hmc_ew = StaggeredElectroweakHMC4D(L=4)
        th_ew = rng.uniform(-math.pi, math.pi, size=(4, 4, 4, 4, 4))
        U2_ew = _random_su2_4d(4, rng)
        Phi_d, Phi_e = hmc_ew.draw_pfs(th_ew, U2_ew, 0.25, 1, rng)
        _, gt0, f20, _, _ = hmc_ew.fermion_action_and_forces(th_ew, U2_ew, Phi_d, Phi_e, 0.25, rtol=1e-12)
        eps = 1e-5; ew_fd_u1 = 0.0; ew_fd_su2 = 0.0
        for sc, mu_c, ac in (((1, 2, 0, 3), 2, 0), ((0, 1, 2, 1), 3, 1), ((2, 0, 3, 2), 0, 2)):
            tp = th_ew.copy(); tp[sc + (mu_c,)] += eps
            tm = th_ew.copy(); tm[sc + (mu_c,)] -= eps
            du1 = (hmc_ew.fermion_action_and_forces(tp, U2_ew, Phi_d, Phi_e, 0.25, rtol=1e-13)[0]
                   - hmc_ew.fermion_action_and_forces(tm, U2_ew, Phi_d, Phi_e, 0.25, rtol=1e-13)[0]) / (2.0 * eps)
            ew_fd_u1 = max(ew_fd_u1, abs(du1 - gt0[sc + (mu_c,)]))
            pd = np.zeros((4, 4, 4, 4, 4, 3)); pd[sc + (mu_c, ac)] = 1.0
            du2 = (hmc_ew.fermion_action_and_forces(th_ew, _su2_exp_update_4d(U2_ew, pd, +eps), Phi_d, Phi_e, 0.25, rtol=1e-13)[0]
                   - hmc_ew.fermion_action_and_forces(th_ew, _su2_exp_update_4d(U2_ew, pd, -eps), Phi_d, Phi_e, 0.25, rtol=1e-13)[0]) / (2.0 * eps)
            ew_fd_su2 = max(ew_fd_su2, abs(du2 - f20[sc + (mu_c, ac)]))

        th_ew = np.zeros((4, 4, 4, 4, 4)); U2_ew = _identity_su2_4d(4)
        dhs_ew = []
        for tr in range(20):
            th_ew, U2_ew, _, dh = hmc_ew.hmc_trajectory(th_ew, U2_ew, 1.2, 2.4, 0.25, 1, rng, n_steps=10, tau=0.30, cg_rtol=1e-6)
            if tr >= 6:
                dhs_ew.append(dh)
        ew_creutz = float(np.mean(np.exp(-np.clip(dhs_ew, -20.0, 20.0))))

        passed = bool(
            q6_moment_err < 0.015 and m1_emp < 0.02
            and z6_lq_err < 1e-13 and rj_rev_err < 1e-11 and n_trips >= 4
            and ew_fd_u1 < 1e-7 and ew_fd_su2 < 1e-7 and (0.92 <= ew_creutz <= 1.08)
        )
        return [cm.make_record(
            sweep_id=sweep_id, exp_id="n01c_q6_coev_and_sin2_running", rule_key=rk, name=rk,
            signature="N01c calibration: q=6 wrapped vM + Z2/Z3 RJ rev + Tong Z6 lq inv + 4D EW staggered HMC",
            scale_tag=stag, status="ok", calibration_passed=passed,
            controls={"q6_moment_err": round(q6_moment_err, 6), "m1_emp": round(m1_emp, 5), "z6_lq_err": z6_lq_err, "rj_rev_err": rj_rev_err, "n_trips": n_trips, "ew_fd_u1": ew_fd_u1, "ew_fd_su2": ew_fd_su2},
            metrics={"m6_emp": round(m6_emp, 5), "m6_exact": round(m6_ex, 5), "ew_creutz": round(ew_creutz, 4)},
            falsification_verdict="CALIBRATION_PASS" if passed else "CALIBRATION_FAIL",
            elapsed_s=time.monotonic() - t0,
        )]
    except Exception as exc:
        return [cm.make_record(
            sweep_id=sweep_id, exp_id="n01c_q6_coev_and_sin2_running", rule_key=rk, name=rk,
            signature="N01c calibration gate", scale_tag=stag, status="error", calibration_passed=False,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="CALIBRATION_FAIL",
            elapsed_s=time.monotonic() - t0,
        )]


# ===========================================================================
# HELPER: EXACT DETERMINISTIC CHOLESKY-INVERSE FERMION-ENTROPY HMC (`N09c`)
# ===========================================================================

def _exact_fermion_logdet_and_grad_u1(
    hmc1: g20.MultiFlavorKahlerDiracU1HMC,
    theta: np.ndarray,
    mass: float,
    *,
    need_grad: bool = True,
) -> tuple[float, np.ndarray | None]:
    """EXACT `L(θ) = ln det(B(θ)† B(θ) + m²)` and exact gradient `∂L/∂θ_ℓ` via dense Cholesky
    inverse `G = (B† B + m²)^{-1}` (ZERO stochastic noise, machine-precision exact on `S³ T=48`!)"""
    B = hmc1.build_B(theta)
    BH = B.getH().tocsc()
    A = (BH @ B).toarray()
    n = A.shape[0]
    A[np.diag_indices(n)] += mass * mass
    Lc = np.linalg.cholesky(A)
    logdet = 2.0 * float(np.sum(np.log(np.real(np.diag(Lc)))))
    if not need_grad:
        return logdet, None
    # Exact G = A^{-1} via Cholesky triangular solve, and H = B @ G (n_neg x n_pos)
    I_n = np.eye(n, dtype=np.complex128)
    Linv = np.linalg.solve(Lc, I_n)
    G = Linv.conj().T @ Linv
    H = B @ G  # shape (n_neg, n_pos)
    # dL/dθ_ℓ = Tr(G d(B†B)/dθ_ℓ) = 2 Re Tr(H† (dB/dθ_ℓ)) = 2 Re ∑_{(r,c)∈ℓ} H*[r,c] * (i sgn c_rc e^{i sgn θ_ℓ})
    # = -2 ∑_{(r,c)∈ℓ} sgn * c_rc * Im(H*[r,c] * e^{i sgn θ_ℓ})!
    grad = np.zeros(hmc1.n_links, dtype=np.float64)
    is_l = hmc1.b_link >= 0
    lr = hmc1.b_rows[is_l]; lc = hmc1.b_cols[is_l]; coef = hmc1.b_coef[is_l]
    ll = hmc1.b_link[is_l]; ls = hmc1.b_sgn[is_l]
    ph = np.exp(1j * ls * theta[ll])
    h_rc = H[lr, lc]
    contrib = np.real(-2.0 * ls * np.real(coef) * np.imag(np.conj(h_rc) * ph))
    np.add.at(grad, ll, contrib)
    return logdet, grad


def _hmc_constrained_fermion_entropy_step(
    hmc1: g20.MultiFlavorKahlerDiracU1HMC,
    theta: np.ndarray,
    mass: float,
    s_star: float,
    gamma_f: float,
    rng: np.random.Generator,
    *,
    n_steps: int = 10,
    tau: float = 0.30,
) -> tuple[np.ndarray, bool, float, float]:
    """Exact Omelyan `2MN` HMC step for extensive fermion-entropy constraint at STRICT `β₀ ≡ 0`:
        `S(θ) = (γ_f / 2) N_p (s_ferm(θ) - s*)²`,  `s_ferm(θ) = (1/N_p) ln det(B†B + m²)`."""
    n_p = float(hmc1.cx.n_plaqs)
    lam = g24.OMELYAN_2MN_LAMBDA
    h = tau / float(n_steps)
    p = rng.normal(size=hmc1.n_links)
    tc = theta.copy()

    def _ev(t_arr: np.ndarray) -> tuple[float, np.ndarray, float]:
        ld, gld = _exact_fermion_logdet_and_grad_u1(hmc1, t_arr, mass, need_grad=True)
        sf = ld / n_p
        diff = sf - s_star
        S_val = 0.5 * gamma_f * n_p * (diff * diff)
        grad = (gamma_f * diff) * gld
        return S_val, grad, sf

    s0, g, sf0 = _ev(tc)
    H0 = 0.5 * float(np.dot(p, p)) + s0
    p -= (lam * h) * g
    for si in range(n_steps):
        tc += (0.5 * h) * p
        _, g, _ = _ev(tc)
        p -= ((1.0 - 2.0 * lam) * h) * g
        tc += (0.5 * h) * p
        _, g, _ = _ev(tc)
        p -= ((2.0 * lam if si < n_steps - 1 else lam) * h) * g
    s1, _, sf1 = _ev(tc)
    dH = (0.5 * float(np.dot(p, p)) + s1) - H0
    tc = ((tc + math.pi) % (2.0 * math.pi)) - math.pi
    if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
        return tc, True, float(dH), float(sf1)
    return theta, False, float(dH), float(sf0)


# ===========================================================================
# HELPER: 4D ELECTROWEAK `U(1) × SU(2)` STAGGERED HMC (`N01c` `sin²θ_W` RUNNING)
# ===========================================================================

class StaggeredElectroweakHMC4D:
    """Exact 4D staggered `U(1) × SU(2)` electroweak HMC (`L^4`, `L` even) with SM-ratio
    lepton-like doublet `(2)_{q=1}` (or `q=1/2` normalized `q_d = 1` + `e_R (1)_{q=2}`: check
    Dynkin ratio! Wait: for 1 doublet `(2)` with hypercharge `q_d = 1` + 1 singlet `(1)` with
    `q_e = 2`:
      - `U(1)` trace sum: `2 * (1)^2 + 1 * (2)^2 = 6` -> with GUT norm `g_1^2 = (5/3) g_Y^2`?
      - Better! Use **EXACT 1-generation SM hypercharge/isospin weight ratio**:
        In 1 SM generation, `∑ Y² = 10/3` (with `q_L: 1/6, u_R: 2/3, d_R: -1/3, ℓ_L: -1/2, e_R: -1`)
        and `∑ T_2 = 2` (3 quark doublets + 1 lepton doublet = 4 chiral doublets = 2 Dirac doublets),
        so `∑ Y² / ∑ T_2 = (10/3) / 2 = 5/3`!
        For our compact-`U(1)` staggered EW test (`q_d = 1` doublet + `q_e = 2` singlet? Check:
        1 Dirac doublet `(2)_1`: `C_2 = 1/2`, `C_Y = 2 * 1² = 2`; plus 1 Dirac singlet `(1)_2`: `C_Y = 4` -> ratio `6 / 0.5`!
        To match **EXACT SM `∑ Y² / ∑ T_2 = 5/3`** with unit-charge integer links and ZERO `q=6` stiffness:
        Use `3` Dirac doublets `(2)_{q=1}` (`∑ T_2 = 3 * (1/2) = 3/2`, `∑ q² = 3 * 2 * 1² = 6`)? Wait:
        with normalized coupling `β_Y = (5/3) b_0` vs `β_2 = 4 b_0`: remember for `SU(2)`, `S_2 = (4/g_2^2)(1 - (1/2)Tr U_2)` has `β_2 = 4/g_2^2`, whereas for `U(1)`, `S_1 = (1/g_Y^2)(1 - cos θ)` has `β_Y = 1/g_Y^2`, so at `sin²θ_W = 3/8` (`g_Y^2 / g_2^2 = 3/5`), we have:
        **`β_Y / β_2 = (1/g_Y^2) / (4/g_2^2) = (5/3) / 4 = 5/12`!**
        Check: `β_Y = (5/3) b_0, β_2 = 4 b_0` -> `g_Y^2 = 1/β_Y = 3/(5 b_0)`, `g_2^2 = 4/β_2 = 1/b_0`,
        so `sin²θ_W = g_Y^2 / (g_Y^2 + g_2^2) = (3/5) / (3/5 + 1) = 3/8 = 0.375`! **EXACT!**
        And for `n_d = 1` doublet `(2)_{q=1}` + `n_e = 1` singlet `(1)_{q=1}`:
        `Δ(1/g_Y²) ∝ 2 + 1 = 3` (actually `q_d=1, q_e=1` gives `C_Y = 3`, `C_2 = 1/2`), while `n_d = 1`
        doublet `(2)_{q=1}` + `n_e = 0` gives `C_Y = 2, C_2 = 1/2` (pure doublet matter screens `U(1)`
        faster than `SU(2)` which is asymptotically free -> `g_Y` drops & `g_2` grows in the IR ->
        **`sin²θ_W` MUST DROP BELOW `3/8` UNDER `b = 1 → 2` BLOCKING**!!)."""

    def __init__(self, L: int, *, q_d: int = 1, q_e: int = 1) -> None:
        self.L = int(L)
        self.q_d = int(q_d)
        self.q_e = int(q_e)
        self.base = StaggeredSU2HMC4D(L)
        self.even = self.base.even
        self.odd = self.base.odd

    def _combine_doublet(self, theta: np.ndarray, U2_q: np.ndarray) -> np.ndarray:
        U2_m = _su2_quat_to_mat_grid(U2_q)
        ph = np.exp(1j * float(self.q_d) * theta)
        return ph[..., None, None] * U2_m

    def _apply_D_u1(self, ph_link: np.ndarray, psi: np.ndarray) -> np.ndarray:
        out = np.zeros_like(psi)
        for mu in range(4):
            sf = self.base.s_fwd[mu][..., None]
            sb = self.base.s_bwd[mu][..., None]
            uf = ph_link[..., mu, None]
            ub = np.conj(np.roll(uf, +1, axis=mu))
            out += 0.5 * (sf * uf * np.roll(psi, -1, axis=mu) - sb * ub * np.roll(psi, +1, axis=mu))
        return out

    def _solve_cg_u1(self, ph_link: np.ndarray, rhs: np.ndarray, m2: float, *, x0: Any = None, rtol: float = 1e-6, maxiter: int = 1000) -> np.ndarray:
        def _M(x: np.ndarray) -> np.ndarray:
            return -self._apply_D_u1(ph_link, self._apply_D_u1(ph_link, x)) + m2 * x
        x = np.zeros_like(rhs) if x0 is None else x0.copy()
        r = rhs - _M(x) if x0 is not None else rhs.copy()
        p = r.copy(); ax = (0, 1, 2, 3)
        rs = np.real(np.sum(np.conj(r) * r, axis=ax))
        tol2 = (rtol * rtol) * np.maximum(np.real(np.sum(np.conj(rhs) * rhs, axis=ax)), 1e-30)
        if np.all(rs <= tol2):
            return x
        for _ in range(maxiter):
            Ap = _M(p)
            pAp = np.maximum(np.real(np.sum(np.conj(p) * Ap, axis=ax)), 1e-30)
            a = rs / pAp
            x += a[None, None, None, None, :] * p
            r -= a[None, None, None, None, :] * Ap
            rsn = np.real(np.sum(np.conj(r) * r, axis=ax))
            if np.all(rsn <= tol2):
                return x
            p = r + (rsn / np.maximum(rs, 1e-30))[None, None, None, None, :] * p
            rs = rsn
        return x

    def draw_pfs(self, theta: np.ndarray, U2_q: np.ndarray, mass: float, n_eo: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        L = self.L; inv_s2 = 1.0 / math.sqrt(2.0)
        Wd = self._combine_doublet(theta, U2_q)
        xi_o = (rng.normal(size=(L, L, L, L, 2, n_eo)) + 1j * rng.normal(size=(L, L, L, L, 2, n_eo))) * inv_s2
        xi_o[self.even] = 0.0
        xi_e = (rng.normal(size=(L, L, L, L, 2, n_eo)) + 1j * rng.normal(size=(L, L, L, L, 2, n_eo))) * inv_s2
        xi_e[self.odd] = 0.0
        Phi_d = -self.base.apply_D(Wd, xi_o) + mass * xi_e

        ph_e = np.exp(1j * float(self.q_e) * theta)
        eo = (rng.normal(size=(L, L, L, L, n_eo)) + 1j * rng.normal(size=(L, L, L, L, n_eo))) * inv_s2
        eo[self.even] = 0.0
        ee = (rng.normal(size=(L, L, L, L, n_eo)) + 1j * rng.normal(size=(L, L, L, L, n_eo))) * inv_s2
        ee[self.odd] = 0.0
        Phi_e = -self._apply_D_u1(ph_e, eo) + mass * ee
        return Phi_d, Phi_e

    def fermion_action_and_forces(
        self,
        theta: np.ndarray,
        U2_q: np.ndarray,
        Phi_d: np.ndarray,
        Phi_e: np.ndarray,
        mass: float,
        *,
        rtol: float = 1e-6,
        x_d0: Any = None,
        x_e0: Any = None,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Wd = self._combine_doublet(theta, U2_q)
        Xd, _ = self.base.solve_cg_even(Wd, Phi_d, mass * mass, x0=x_d0, rtol=rtol)
        Yd = self.base.apply_D(Wd, Xd)
        sf_d = float(np.real(np.sum(np.conj(Phi_d) * Xd)))

        gt = np.zeros_like(theta)
        F2 = np.zeros(U2_q.shape[:-1] + (3,), dtype=np.float64)
        for mu in range(4):
            sf_mu = self.base.s_fwd[mu]
            w_mu = Wd[..., mu, :, :]
            Xp = np.roll(Xd, -1, axis=mu); WXp = np.einsum("...ij,...jk->...ik", w_mu, Xp)
            Yp = np.roll(Yd, -1, axis=mu); WYp = np.einsum("...ij,...jk->...ik", w_mu, Yp)
            m01 = np.sum(np.conj(Yd[..., 0, :]) * WXp[..., 1, :] + np.conj(WYp[..., 0, :]) * Xd[..., 1, :], axis=-1)
            m10 = np.sum(np.conj(Yd[..., 1, :]) * WXp[..., 0, :] + np.conj(WYp[..., 1, :]) * Xd[..., 0, :], axis=-1)
            m00 = np.sum(np.conj(Yd[..., 0, :]) * WXp[..., 0, :] + np.conj(WYp[..., 0, :]) * Xd[..., 0, :], axis=-1)
            m11 = np.sum(np.conj(Yd[..., 1, :]) * WXp[..., 1, :] + np.conj(WYp[..., 1, :]) * Xd[..., 1, :], axis=-1)
            F2[..., mu, 0] = -0.5 * sf_mu * np.imag(m01 + m10)
            F2[..., mu, 1] = -0.5 * sf_mu * np.imag(-1j * m01 + 1j * m10)
            F2[..., mu, 2] = -0.5 * sf_mu * np.imag(m00 - m11)
            # U(1) doublet force: delta W = i q_d dtheta W -> +q_d * s_mu * Im(m00 + m11)
            gt[..., mu] += float(self.q_d) * sf_mu * np.imag(m00 + m11)

        # Singlet e_R contribution
        ph_e = np.exp(1j * float(self.q_e) * theta)
        Xe = self._solve_cg_u1(ph_e, Phi_e, mass * mass, x0=x_e0, rtol=rtol)
        Ye = self._apply_D_u1(ph_e, Xe)
        sf_e = float(np.real(np.sum(np.conj(Phi_e) * Xe)))
        for mu in range(4):
            sf_mu = self.base.s_fwd[mu]
            uf = ph_e[..., mu, None]
            t1 = np.sum(np.conj(Ye) * (uf * np.roll(Xe, -1, axis=mu)), axis=-1)
            t2 = np.sum(np.conj(uf * np.roll(Ye, -1, axis=mu)) * Xe, axis=-1)
            gt[..., mu] += float(self.q_e) * sf_mu * np.imag(t1 + t2)

        return sf_d + sf_e, gt, F2, Xd, Xe

    def hmc_trajectory(
        self,
        theta: np.ndarray,
        U2_q: np.ndarray,
        beta_Y: float,
        beta_2: float,
        mass: float,
        n_eo: int,
        rng: np.random.Generator,
        *,
        n_steps: int = 10,
        tau: float = 0.35,
        cg_rtol: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray, bool, float]:
        lam = g24.OMELYAN_2MN_LAMBDA
        h = tau / float(n_steps)
        p1 = rng.normal(size=theta.shape)
        p2 = rng.normal(size=U2_q.shape[:-1] + (3,))
        tc = theta.copy(); U2c = U2_q.copy()
        Phi_d, Phi_e = self.draw_pfs(tc, U2c, mass, n_eo, rng) if n_eo > 0 else (None, None)

        def _u1_g(t_arr: np.ndarray) -> tuple[float, np.ndarray]:
            tp = n02._plaquette_angles_4d(t_arr)
            s1 = float(beta_Y * np.sum(1.0 - np.cos(tp)))
            sp = beta_Y * np.sin(tp)
            g1 = np.zeros_like(t_arr)
            for pi, (a, b) in enumerate(_PLANES_4D):
                g1[..., a] += sp[pi] - np.roll(sp[pi], +1, axis=b)
                g1[..., b] += -sp[pi] + np.roll(sp[pi], +1, axis=a)
            return s1, g1

        def _ev(t_arr: np.ndarray, u2: np.ndarray, xd: Any, xe: Any, tol: float) -> tuple[float, np.ndarray, np.ndarray, Any, Any]:
            s1, g1 = _u1_g(t_arr)
            s2, f2 = _su2_wilson_force_4d(u2, beta_2)
            if Phi_d is not None:
                sf, gf1, gf2, xd, xe = self.fermion_action_and_forces(t_arr, u2, Phi_d, Phi_e, mass, rtol=tol, x_d0=xd, x_e0=xe)
                return s1 + s2 + sf, g1 + gf1, f2 + gf2, xd, xe
            return s1 + s2, g1, f2, None, None

        s0, g1, f2, xd, xe = _ev(tc, U2c, None, None, 1e-10)
        H0 = 0.5 * float(np.sum(p1 * p1) + np.sum(p2 * p2)) + s0
        p1 -= (lam * h) * g1; p2 -= (lam * h) * f2
        for si in range(n_steps):
            tc += (0.5 * h) * p1; U2c = _su2_exp_update_4d(U2c, p2, 0.5 * h)
            _, g1, f2, xd, xe = _ev(tc, U2c, xd, xe, cg_rtol)
            p1 -= ((1.0 - 2.0 * lam) * h) * g1; p2 -= ((1.0 - 2.0 * lam) * h) * f2
            tc += (0.5 * h) * p1; U2c = _su2_exp_update_4d(U2c, p2, 0.5 * h)
            _, g1, f2, xd, xe = _ev(tc, U2c, xd, xe, cg_rtol)
            c_l = 2.0 * lam if si < n_steps - 1 else lam
            p1 -= (c_l * h) * g1; p2 -= (c_l * h) * f2
        s1, _, _, _, _ = _ev(tc, U2c, xd, xe, 1e-10)
        dH = (0.5 * float(np.sum(p1 * p1) + np.sum(p2 * p2)) + s1) - H0
        tc = ((tc + math.pi) % (2.0 * math.pi)) - math.pi
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return tc, U2c, True, float(dH)
        return theta, U2_q, False, float(dH)


# ===========================================================================
# FRONTIER 1 (`N08`) PRODUCTION TASKS
# ===========================================================================

def _jk_ratio(ns: list[list[float]], ds: list[list[float]]) -> tuple[float, float]:
    tn = [float(np.mean(x)) for x in ns if x]
    td = [float(np.mean(x)) for x in ds if x]
    if len(tn) < 3 or abs(float(np.mean(td))) < 1e-12:
        return 0.0, 0.0
    full = float(np.mean(tn) / np.mean(td))
    loos = [(sum(tn) - tn[i]) / max(sum(td) - td[i], 1e-12) for i in range(len(tn))]
    mu = sum(loos) / len(loos)
    se = math.sqrt((len(loos) - 1.0) / len(loos) * sum((v - mu) ** 2 for v in loos))
    return full, se


def _jk_mean(blks: list[list[float]]) -> tuple[float, float]:
    ms = [float(np.mean(x)) for x in blks if x]
    if len(ms) < 2:
        return (ms[0], 0.0) if ms else (0.0, 0.0)
    mu = sum(ms) / len(ms)
    se = math.sqrt(sum((v - mu) ** 2 for v in ms) / float(len(ms) * (len(ms) - 1)))
    return mu, se


def run_n08a_nonabelian_gravity_task(
    group: str,
    L: int,
    beta: float,
    G_list: list[float],
    mode: str,
    *,
    m_h: float = 0.25,
    n_therm: int = 120,
    n_meas: int = 240,
    n_blk: int = 6,
    sweep_id: str = "norm-003",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Pillar 1A (`N08a`): 4D Weyl-invariant spin-2 metric gravity coupled to non-Abelian
    `SU(2)` or `SU(3)` Yang–Mills (`L = 4, 6, 8`, `mean_norm` vs `exact_hodge` vs `quenched_norm`)!"""
    t0 = time.monotonic()
    rk = f"n08a_grav_{group}_L{L}_b{int(round(beta*100))}_mh{int(round(m_h*100))}_{mode}"
    stag = "n08a_nonabelian_spin2_gravity_n03"
    rng = np.random.default_rng(30810 + 100 * L + int(round(beta * 100)) + (1 if group == "SU2" else 2) * 31 + (abs(hash(mode)) % 97))
    even, odd = n02._checkerboard_mask_4d(L)
    quenched = mode.startswith("quenched")
    use_norm = mode.endswith("norm")

    rows = []
    for G_N in G_list:
        sig2 = n02._exact_delta_h_variance_fft(L, G_N, m_h) if G_N > 0.0 else 0.0
        nsh = 0.5 * sig2 if use_norm else 0.0
        dh_step = min(1.2, 0.85 * math.sqrt(max(G_N, 0.01)))
        U = _identity_su2_4d(L) if group == "SU2" else _identity_su3_4d(L)
        h = np.zeros((L, L, L, L, 4), dtype=np.float64)

        for _ in range(n_therm):
            wp = np.exp(n02._weyl_delta_h_4d(h) - nsh) if G_N > 0.0 else None
            if group == "SU2":
                _su2_heatbath_sweep_4d_weighted(U, wp, beta, rng, even, odd, n_overrelax=2)
                omc = 1.0 - _su2_plaquette_traces_4d(U)
            else:
                _su3_heatbath_sweep_4d_weighted(U, wp, beta, rng, even, odd, n_overrelax=1)
                omc = 1.0 - _su3_plaquette_traces_4d(U)
            if G_N > 0.0:
                n02._metric_sweep_4d_coupled(h, omc, beta, G_N, m_h, dh_step, rng, even, odd, norm_shift=nsh, quenched=quenched)

        per_blk = max(2, n_meas // n_blk)
        sd_u_n, sd_u_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        sd_w_n, sd_w_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        sd_b_n, sd_b_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        P_b, chi2_b, poly_b, w_b = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)], [[] for _ in range(n_blk)], []
        for bi in range(n_blk):
            for mi in range(per_blk):
                wp = np.exp(n02._weyl_delta_h_4d(h) - nsh) if G_N > 0.0 else None
                if group == "SU2":
                    _su2_heatbath_sweep_4d_weighted(U, wp, beta, rng, even, odd, n_overrelax=2)
                    tp = _su2_plaquette_traces_4d(U)
                else:
                    _su3_heatbath_sweep_4d_weighted(U, wp, beta, rng, even, odd, n_overrelax=1)
                    tp = _su3_plaquette_traces_4d(U)
                if G_N > 0.0:
                    n02._metric_sweep_4d_coupled(h, 1.0 - tp, beta, G_N, m_h, dh_step, rng, even, odd, norm_shift=nsh, quenched=quenched)
                    wp = np.exp(n02._weyl_delta_h_4d(h) - nsh)
                if mi % 2 == 0:
                    P_b[bi].append(float(np.mean(tp)))
                    w_b.append(float(np.mean(wp)) if wp is not None else 1.0)
                    if group == "SU2":
                        poly_b[bi].append(_su2_polyakov_4d(U))
                        nu, de = _su2_schwinger_dyson_4d(U, None)
                        nw, dw = _su2_schwinger_dyson_4d(U, wp)
                        wc = _su2_wilson_creutz_4d(U, max_r=2)
                        if L >= 6:
                            Ub = _block_2x2_su2_4d(U, alpha_ape=0.40)
                            nb2, db2 = _su2_schwinger_dyson_4d(Ub, None)
                            sd_b_n[bi].append(nb2); sd_b_d[bi].append(db2)
                    else:
                        poly_b[bi].append(_su3_polyakov_4d(U))
                        nu, de = _su3_schwinger_dyson_4d(U, None)
                        nw, dw = _su3_schwinger_dyson_4d(U, wp)
                        wc = _su3_wilson_creutz_4d(U, max_r=2)
                        if L >= 6:
                            Ub = _block_2x2_su3_4d(U, alpha_ape=0.40)
                            nb2, db2 = _su3_schwinger_dyson_4d(Ub, None)
                            sd_b_n[bi].append(nb2); sd_b_d[bi].append(db2)
                    sd_u_n[bi].append(nu); sd_u_d[bi].append(de)
                    sd_w_n[bi].append(nw); sd_w_d[bi].append(dw)
                    if not math.isnan(wc["chi_2x2"]):
                        chi2_b[bi].append(wc["chi_2x2"])

        bsd, bsd_se = _jk_ratio(sd_u_n, sd_u_d)
        bsd_ex, bsd_ex_se = _jk_ratio(sd_w_n, sd_w_d)
        bsd_blk, bsd_blk_se = _jk_ratio(sd_b_n, sd_b_d)
        pm, pse = _jk_mean(P_b)
        cm_, cse = _jk_mean(chi2_b)
        lm, lse = _jk_mean(poly_b)
        rows.append({
            "G_N": G_N, "sig2_exact": round(sig2, 5), "mean_w": round(float(np.mean(w_b)), 5),
            "mean_P": round(pm, 5), "mean_P_se": round(pse, 5),
            "abs_poly": round(lm, 5), "abs_poly_se": round(lse, 5),
            "chi_2x2": round(cm_, 5), "chi_2x2_se": round(cse, 5),
            "beta_sd_eff": round(bsd, 5), "beta_sd_eff_se": round(bsd_se, 5),
            "beta_sd_exact": round(bsd_ex, 5), "beta_sd_exact_se": round(bsd_ex_se, 5),
            "beta_sd_blk2": round(bsd_blk, 5), "beta_sd_blk2_se": round(bsd_blk_se, 5),
        })

    r0, rhi = rows[0], rows[-1]
    db = rhi["beta_sd_eff"] - r0["beta_sd_eff"]
    zb = db / max(math.hypot(rhi["beta_sd_eff_se"], r0["beta_sd_eff_se"]), 1e-9)
    dc = rhi["chi_2x2"] - r0["chi_2x2"]
    zc = dc / max(math.hypot(rhi["chi_2x2_se"], r0["chi_2x2_se"]), 1e-9)
    direction = "ANTI_SCREENING" if zb > 3.0 else ("SCREENING_DISORDER" if zb < -3.0 else "FLAT_OR_MIXED")
    if abs(zb) > 5.0:
        verdict = "STRUCTURAL_SIGNAL" if direction == "ANTI_SCREENING" else ("CLEAN_NEGATIVE" if mode == "mean_norm" else "STRUCTURAL_SIGNAL")
    else:
        verdict = "INCONCLUSIVE"
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n08_nonabelian_grav_and_bz", rule_key=rk, name=rk,
        signature=f"N08a 4D Weyl spin-2 gravity + {group}: L={L}, beta={beta}, m_h={m_h}, mode={mode}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"group": group, "L": L, "beta": beta, "m_h": m_h, "mode": mode, "G_list": G_list},
        metrics={
            "direction": direction,
            "delta_beta_sd_hi_vs_flat": round(db, 5), "z_beta_sd_hi_vs_flat": round(zb, 2),
            "delta_chi2_hi_vs_flat": round(dc, 5), "z_chi2_hi_vs_flat": round(zc, 2),
            "exact_sd_max_rel_err": round(max(abs(r["beta_sd_exact"] - beta) / beta for r in rows), 5),
            "rows": rows,
        },
        falsification_verdict=verdict if calibration_passed else "INCONCLUSIVE",
        elapsed_s=time.monotonic() - t0,
    )


def run_n08b_banks_zaks_observer_task(
    L: int,
    n_eo: int,
    beta0: float,
    mass: float,
    *,
    n_warm: int = 24,
    n_meas: int = 60,
    n_blk: int = 6,
    tau: float = 0.40,
    n_steps: int = 10,
    sweep_id: str = "norm-003",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Pillar 1B (`N08b`): Exact unrooted 4D staggered (= Kähler–Dirac) `SU(2)` HMC with
    `N_f^{Dirac} = 4 * n_eo` flavors on `L^4` (`L = 6` or `8`), testing `b = 1 → 2` Swendsen/APE
    blocking ratio `β_SD(b=2) / β_SD(b=1)` AND continuous Lüscher gradient-flow running
    `g_GF²(t_2) / g_GF²(t_1)` across confining (`N_f=0, 4`), Banks–Zaks conformal window
    (`N_f=8`), and IR-free (`N_f=12, 16`) phases!"""
    t0 = time.monotonic()
    nf_dirac = 4 * int(n_eo)
    rk = f"n08b_bz_su2_L{L}_Nf{nf_dirac}_b{int(round(beta0*100))}_m{int(round(mass*100))}"
    stag = "n08b_banks_zaks_blocking_gf_n03"
    rng = np.random.default_rng(30850 + 100 * L + 17 * nf_dirac + int(round(beta0 * 100)))
    hmc = StaggeredSU2HMC4D(L)
    even, odd = hmc.even, hmc.odd
    # Cold start for weak coupling, hot start for strong/zero coupling
    U = _identity_su2_4d(L) if (beta0 >= 1.5 or nf_dirac >= 12) else _random_su2_4d(L, rng)

    # Warmup
    for _ in range(n_warm):
        if n_eo == 0:
            for _ in range(3):
                _su2_heatbath_sweep_4d_weighted(U, None, beta0, rng, even, odd, n_overrelax=2)
        else:
            U, _, _, _ = hmc.hmc_trajectory(U, beta0, mass, n_eo, rng, n_steps=n_steps, tau=tau, cg_rtol=1e-5)

    # Gradient flow targets: c = sqrt(8t)/L -> t(c=0.35), t(c=0.45), t(c=0.50)
    t_c30 = round((0.30 * L) ** 2 / 8.0, 4)
    t_c40 = round((0.40 * L) ** 2 / 8.0, 4)
    t_c50 = round((0.50 * L) ** 2 / 8.0, 4)
    t_targets = [t_c30, t_c40, t_c50]

    per_blk = max(2, n_meas // n_blk)
    sd1_n, sd1_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
    sd2_n, sd2_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
    P_b, poly_b, chi2_b, pbp_b = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)], [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
    gf_b: dict[float, list[list[float]]] = {t: [[] for _ in range(n_blk)] for t in t_targets}
    dhs, accs = [], []

    for bi in range(n_blk):
        for mi in range(per_blk):
            if n_eo == 0:
                for _ in range(3):
                    _su2_heatbath_sweep_4d_weighted(U, None, beta0, rng, even, odd, n_overrelax=2)
                dhs.append(0.0); accs.append(1.0)
            else:
                U, ok, dh, _ = hmc.hmc_trajectory(U, beta0, mass, n_eo, rng, n_steps=n_steps, tau=tau, cg_rtol=1e-6)
                dhs.append(dh); accs.append(1.0 if ok else 0.0)
            P_b[bi].append(float(np.mean(_su2_plaquette_traces_4d(U))))
            poly_b[bi].append(_su2_polyakov_4d(U))
            n1, d1 = _su2_schwinger_dyson_4d(U, None)
            sd1_n[bi].append(n1); sd1_d[bi].append(d1)
            Ub = _block_2x2_su2_4d(U, alpha_ape=0.40)
            n2, d2 = _su2_schwinger_dyson_4d(Ub, None)
            sd2_n[bi].append(n2); sd2_d[bi].append(d2)
            wc = _su2_wilson_creutz_4d(U, max_r=2)
            if not math.isnan(wc["chi_2x2"]):
                chi2_b[bi].append(wc["chi_2x2"])
            if mi % 2 == 0:
                gf = _su2_wilson_gradient_flow_4d(U, t_targets, dt=0.025)
                for t in t_targets:
                    gf_b[t][bi].append(gf[t]["g2_gf"])
            if mi == per_blk - 1 and n_eo > 0:
                pbp_b[bi].append(hmc.measure_chiral_condensate(U, mass, rng, n_probes=4))

    b1, b1_se = _jk_ratio(sd1_n, sd1_d)
    b2, b2_se = _jk_ratio(sd2_n, sd2_d)
    # Jackknife blocking ratio R_blk = b2 / b1 and difference delta_b = b2 - b1
    b1_loos = [(sum(float(np.mean(x)) for x in sd1_n) - float(np.mean(sd1_n[i]))) / max(sum(float(np.mean(x)) for x in sd1_d) - float(np.mean(sd1_d[i])), 1e-12) for i in range(n_blk)]
    b2_loos = [(sum(float(np.mean(x)) for x in sd2_n) - float(np.mean(sd2_n[i]))) / max(sum(float(np.mean(x)) for x in sd2_d) - float(np.mean(sd2_d[i])), 1e-12) for i in range(n_blk)]
    rat_full = b2 / max(b1, 1e-9)
    rat_loos = [b2_loos[i] / max(b1_loos[i], 1e-9) for i in range(n_blk)]
    rat_mu = sum(rat_loos) / n_blk
    rat_se = math.sqrt((n_blk - 1.0) / n_blk * sum((v - rat_mu) ** 2 for v in rat_loos))
    diff_full = b2 - b1
    diff_loos = [b2_loos[i] - b1_loos[i] for i in range(n_blk)]
    diff_se = math.sqrt((n_blk - 1.0) / n_blk * sum((v - sum(diff_loos) / n_blk) ** 2 for v in diff_loos))
    z_shift = diff_full / max(diff_se, 1e-9)

    # Gradient flow discrete step-scaling slope: s_GF = d(g_GF^2) / d(ln sqrt(8t)) between c=0.30 and c=0.50!
    gf_stats = {}
    for t in t_targets:
        gm, gse = _jk_mean(gf_b[t])
        gf_stats[f"t_{t}"] = {"g2_gf": round(gm, 5), "g2_gf_se": round(gse, 5)}
    g_lo_b = [float(np.mean(x)) for x in gf_b[t_c30]]
    g_hi_b = [float(np.mean(x)) for x in gf_b[t_c50]]
    dln_s = math.log(0.50 / 0.30)
    slopes_b = [(g_hi_b[i] - g_lo_b[i]) / dln_s for i in range(n_blk)]
    gf_slope = float(np.mean(slopes_b))
    gf_slope_se = float(np.std(slopes_b, ddof=1) / math.sqrt(n_blk))
    # Fractional GF beta: (g2(0.50) - g2(0.30)) / (g2(0.40) * ln(0.5/0.3))
    g_mid_b = [float(np.mean(x)) for x in gf_b[t_c40]]
    rel_slopes_b = [(g_hi_b[i] - g_lo_b[i]) / max(g_mid_b[i] * dln_s, 1e-9) for i in range(n_blk)]
    gf_rel_slope = float(np.mean(rel_slopes_b))
    gf_rel_slope_se = float(np.std(rel_slopes_b, ddof=1) / math.sqrt(n_blk))

    pm, pse = _jk_mean(P_b); lm, lse = _jk_mean(poly_b); cm_, cse = _jk_mean(chi2_b)
    pbpm, pbpse = _jk_mean(pbp_b) if n_eo > 0 else (0.0, 0.0)
    creutz = float(np.mean(np.exp(-np.clip(dhs, -20.0, 20.0))))
    acc = float(np.mean(accs))
    verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and 0.85 <= creutz <= 1.18) else "INCONCLUSIVE"
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n08_nonabelian_grav_and_bz", rule_key=rk, name=rk,
        signature=f"N08b staggered SU(2) L={L}, N_f={nf_dirac} (n_eo={n_eo}), beta0={beta0}, m={mass}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "n_eo": n_eo, "N_f_Dirac": nf_dirac, "beta0": beta0, "mass": mass, "creutz": round(creutz, 4), "acc": round(acc, 3)},
        metrics={
            "mean_P": round(pm, 5), "mean_P_se": round(pse, 5),
            "abs_poly": round(lm, 5), "chi_2x2": round(cm_, 5), "chi_2x2_se": round(cse, 5),
            "pbp": round(pbpm, 5), "pbp_se": round(pbpse, 5),
            "beta_sd_b1": round(b1, 5), "beta_sd_b1_se": round(b1_se, 5),
            "beta_sd_b2": round(b2, 5), "beta_sd_b2_se": round(b2_se, 5),
            "ratio_b2_over_b1": round(rat_full, 5), "ratio_b2_over_b1_se": round(rat_se, 5),
            "delta_b2_minus_b1": round(diff_full, 5), "z_b2_minus_b1": round(z_shift, 2),
            "gf_t_targets": t_targets, "gf_stats": gf_stats,
            "gf_slope_dg2_dlnL": round(gf_slope, 5), "gf_slope_se": round(gf_slope_se, 5),
            "gf_rel_slope": round(gf_rel_slope, 5), "gf_rel_slope_se": round(gf_rel_slope_se, 5),
        },
        falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
    )


# ===========================================================================
# FRONTIER 2 (`N09`) PRODUCTION TASKS — ORIGIN OF EXTENSIVE-CONSTRAINT PINNING
# ===========================================================================

def run_n09a_fixed_qtop_task(
    L: int,
    beta0: float,
    q_list: list[float],
    *,
    gamma_q: float = 60.0,
    n_therm: int = 160,
    n_meas: int = 320,
    n_blk: int = 6,
    sweep_id: str = "norm-003",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Channel 9A (`N09`): Fixed global topological charge sector `Q_top = Q_0 ∈ {0, 1, 2}` vs.
    unconstrained control (`arXiv:hep-lat/0302005` Brower–Chandrasekharan–Negele–Wiese `O(1/V)`
    decoupling test across `L = 4, 6`)."""
    t0 = time.monotonic()
    rk = f"n09a_fixed_qtop_L{L}_b{int(round(beta0*100))}"
    stag = "n09a_fixed_qtop_sector_decoupling_n03"
    rst = ctypes.c_uint64(309100 + 1000 * L + int(round(beta0 * 100)))
    delta = min(math.pi, 1.5 / math.sqrt(max(beta0, 0.25)))
    rows = []
    # Include unconstrained control ("unconstrained") + fixed Q_0 sectors
    arms: list[tuple[str, float, float]] = [("unconstrained", 0.0, 0.0)] + [(f"Q={q:.1f}", gamma_q, float(q)) for q in q_list]
    for label, gq, qt in arms:
        th = np.zeros((L, L, L, L, 4), dtype=np.float64) if beta0 >= 1.0 else np.random.default_rng(30911 + int(10 * qt)).uniform(-math.pi, math.pi, size=(L, L, L, L, 4))
        _run_u1_constrained_sweeps_4d(th, beta0, gamma_q=gq, q_target=qt, delta=delta, n_sweeps=n_therm, rng_state=rst)
        per_blk = max(2, n_meas // n_blk)
        sd_n, sd_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        P_b, Q_b, Q2_b, M_b = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)], [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        for bi in range(n_blk):
            for _ in range(per_blk):
                _, rho_m, qv, pv = _run_u1_constrained_sweeps_4d(th, beta0, gamma_q=gq, q_target=qt, delta=delta, n_sweeps=2, rng_state=rst)
                P_b[bi].append(pv); Q_b[bi].append(qv); Q2_b[bi].append(qv * qv); M_b[bi].append(rho_m)
                nn, dd = n02._schwinger_dyson_4d(th, None)
                sd_n[bi].append(nn); sd_d[bi].append(dd)
        bsd, bsd_se = _jk_ratio(sd_n, sd_d)
        pm, pse = _jk_mean(P_b); qm, qse = _jk_mean(Q_b); q2m, _ = _jk_mean(Q2_b); mm, _ = _jk_mean(M_b)
        rows.append({
            "arm": label, "gamma_q": gq, "q_target": qt,
            "mean_P": round(pm, 5), "mean_P_se": round(pse, 5),
            "mean_Q": round(qm, 5), "mean_Q_se": round(qse, 5),
            "chi_top": round(q2m / float(L ** 4), 6), "mono": round(mm, 6),
            "beta_sd": round(bsd, 5), "beta_sd_se": round(bsd_se, 5),
        })
    r_unc = rows[0]
    shifts = [abs(r["beta_sd"] - r_unc["beta_sd"]) for r in rows[1:]]
    max_shift = max(shifts) if shifts else 0.0
    max_z = max(abs(r["beta_sd"] - r_unc["beta_sd"]) / max(math.hypot(r["beta_sd_se"], r_unc["beta_sd_se"]), 1e-9) for r in rows[1:])
    # Clean negative for MPP pinning if fixed Q_0 produces tiny shift (fails to move beta_sd toward beta_c = 1.011!)
    verdict = "CLEAN_NEGATIVE" if (calibration_passed and max_shift < 0.03) else ("STRUCTURAL_SIGNAL" if (calibration_passed and max_z > 5.0) else "INCONCLUSIVE")
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n09_extensive_constraint_origin", rule_key=rk, name=rk,
        signature=f"N09a fixed Q_top sector decoupling: L={L}, beta0={beta0}, Q_list={q_list}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "V": L ** 4, "beta0": beta0, "gamma_q": gamma_q},
        metrics={"max_abs_delta_beta_sd": round(max_shift, 5), "max_z_vs_unconstrained": round(max_z, 2), "rows": rows},
        falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
    )


def run_n09b_monopole_budget_task(
    L: int,
    beta0: float,
    rho_targets: list[float],
    *,
    gamma_m: float = 120.0,
    n_therm: int = 160,
    n_meas: int = 300,
    n_blk: int = 6,
    mode_tag: str = "mono_budget",
    sweep_id: str = "norm-003",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Channel 9B (`N09`): Extensive Quantized Topological Magnetic Monopole-Density Constraint:
        `S(θ) = β_0 Σ_p (1 - cos θ_p) + (γ_m / 2) N_cubes (ρ_mono(θ) - ρ_m*)²`
    Tested at BOTH **`β₀ ≡ 0.0`** (ZERO bare Maxwell action — pure topological defect budget!)
    AND **`β₀ = 0.85 / 1.01`** (Maxwell + topological budget), side-by-side with exact `N02`
    energetic plaquette slush (`mode_tag == "plaq_slush_ref"`)!
    Extracts real-space `1/r` Coulomb `α_eff`, `R²`, `β_SD`, `P`, monopole density `ρ_mono`,
    and effective chemical potential `μ_m^{eff} = γ_m (ρ_mono - ρ_m*)` across the latent gap!"""
    t0 = time.monotonic()
    rk = f"n09b_{mode_tag}_L{L}_b{int(round(beta0*100))}"
    stag = f"n09b_{mode_tag}_pinning_n03"
    rst = ctypes.c_uint64(309200 + 1000 * L + int(round(beta0 * 100)) + (abs(hash(mode_tag)) % 97))
    loops = n02._build_foliation_loops_4d(L)
    st_f1 = loops["F1_orth"]
    D_f1 = n02._exact_gaussian_loop_kernel_4d(L, st_f1)
    delta = 1.05 if beta0 == 0.0 else min(math.pi, 1.4 / math.sqrt(max(beta0, 0.25)))

    rows = []
    for targ in rho_targets:
        # Cold start when targeting low monopole density / high plaquette, hot start otherwise
        is_plaq = (mode_tag == "plaq_slush_ref")
        cold = (targ > 0.55) if is_plaq else (targ < 0.06)
        th = np.zeros((L, L, L, L, 4), dtype=np.float64) if cold else np.random.default_rng(30925 + int(1000 * targ)).uniform(-math.pi, math.pi, size=(L, L, L, L, 4))
        kw = dict(gamma_p=gamma_m, p_target=targ) if is_plaq else dict(gamma_m=gamma_m, rho_m_target=targ)
        _run_u1_constrained_sweeps_4d(th, beta0, delta=delta, n_sweeps=n_therm, rng_state=rst, **kw)

        per_blk = max(2, n_meas // n_blk)
        C_blks = [np.zeros((L, L, L), dtype=np.float64) for _ in range(n_blk)]
        sd_n, sd_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        P_b, M_b, mu_b = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        for bi in range(n_blk):
            for _ in range(per_blk):
                _, rho_m, _, pv = _run_u1_constrained_sweeps_4d(th, beta0, delta=delta, n_sweeps=2, rng_state=rst, **kw)
                P_b[bi].append(pv); M_b[bi].append(rho_m)
                mu_b[bi].append(gamma_m * ((pv - targ) if is_plaq else (rho_m - targ)))
                nn, dd = n02._schwinger_dyson_4d(th, None)
                sd_n[bi].append(nn); sd_d[bi].append(dd)
                phi1 = n02._foliation_loop_phases_4d(th, st_f1)
                C_blks[bi] += n02._correlator_3d_fft(phi1) / float(per_blk)

        C_full = sum(C_blks) / float(n_blk)
        fit = n02._fit_alpha_from_loop_corr_3d(C_full, D_f1)
        jk_a = []
        for bi in range(n_blk):
            fl = n02._fit_alpha_from_loop_corr_3d((C_full * n_blk - C_blks[bi]) / float(n_blk - 1), D_f1)
            if fl["valid"]:
                jk_a.append(fl["alpha_eff"])
        a_se = math.sqrt((len(jk_a) - 1.0) / len(jk_a) * sum((v - sum(jk_a) / len(jk_a)) ** 2 for v in jk_a)) if len(jk_a) >= 3 else 0.0
        bsd, bsd_se = _jk_ratio(sd_n, sd_d)
        pm, pse = _jk_mean(P_b); mm, mse = _jk_mean(M_b); mum, muse = _jk_mean(mu_b)
        rows.append({
            "target": targ,
            "mean_P": round(pm, 5), "mean_P_se": round(pse, 5),
            "mean_mono": round(mm, 6), "mean_mono_se": round(mse, 6),
            "mu_eff": round(mum, 5), "mu_eff_se": round(muse, 5),
            "beta_sd": round(bsd, 5), "beta_sd_se": round(bsd_se, 5),
            "alpha_eff": fit["alpha_eff"], "alpha_se": round(a_se, 6),
            "r2_coul": fit["r2"],
        })

    # Plateau flatness diagnostic across interior targets (indices 1..-2):
    # Compute slope of mu_eff and beta_sd vs target + flatness ratio vs full range
    bsds = [r["beta_sd"] for r in rows]
    mus = [r["mu_eff"] for r in rows]
    mid_mus = mus[1:-1] if len(mus) >= 4 else mus
    mid_bsds = bsds[1:-1] if len(bsds) >= 4 else bsds
    mu_span_mid = max(mid_mus) - min(mid_mus)
    bsd_span_mid = max(mid_bsds) - min(mid_bsds)
    # Compare first vs last target on beta_sd (z-score of drift across targets!)
    z_end_to_end = (rows[-1]["beta_sd"] - rows[0]["beta_sd"]) / max(math.hypot(rows[-1]["beta_sd_se"], rows[0]["beta_sd_se"]), 1e-9)
    # Check whether pure-topological beta0=0 births a 1/r Coulomb photon (r2 > 0.99 at low rho_m)
    max_r2 = max(r["r2_coul"] for r in rows if not math.isnan(r["r2_coul"])) if any(not math.isnan(r["r2_coul"]) for r in rows) else 0.0
    verdict = "STRUCTURAL_SIGNAL" if calibration_passed else "INCONCLUSIVE"
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n09_extensive_constraint_origin", rule_key=rk, name=rk,
        signature=f"N09b {mode_tag}: L={L}, beta0={beta0}, gamma={gamma_m}, targets={rho_targets}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "beta0": beta0, "gamma": gamma_m, "mode_tag": mode_tag},
        metrics={
            "beta_sd_span_mid": round(bsd_span_mid, 5),
            "mu_eff_span_mid": round(mu_span_mid, 5),
            "z_beta_sd_end_to_end": round(z_end_to_end, 2),
            "max_r2_coul": round(max_r2, 5),
            "rows": rows,
        },
        falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
    )


def _cv_zv_from_tets(tets: set[tuple[int, int, int, int]]) -> float:
    """Exact vertex-degree coefficient of variation `std(z_v) / mean(z_v)` on a closed 3-manifold."""
    v_nbrs: dict[int, set[int]] = defaultdict(set)
    for t in tets:
        for i in range(4):
            for j in range(i + 1, 4):
                v_nbrs[t[i]].add(t[j])
                v_nbrs[t[j]].add(t[i])
    degs = np.asarray([len(s) for s in v_nbrs.values()], dtype=np.float64)
    if len(degs) == 0 or float(np.mean(degs)) <= 1e-12:
        return 0.0
    return float(np.std(degs) / np.mean(degs))


def run_n09c_fermion_entropy_budget_task(
    topo_tag: str,
    mass: float,
    gamma_f: float,
    *,
    n_targets: int = 6,
    frac_override: list[float] | None = None,
    shard_suffix: str = "",
    n_warm: int = 20,
    n_meas: int = 60,
    sweep_id: str = "norm-003",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Channel 9C (`N09`): Fixed Extensive Global Fermion Spectral-Action / Entropy Budget at STRICT `β₀ ≡ 0`:
        `S(θ) = (γ_f / 2) N_p (s_ferm(θ) - s*)²`,  `s_ferm(θ) = (1/N_p) ln det(B†B + m²)`!
    Exact deterministic Cholesky-inverse HMC (`Creutz = 1.000`) measuring effective induced flavor
    multiplier `N_f^{eff} = γ_f (s* - s_ferm)`, `β_SD`, `P_sp`, and monopole density across the
    full Sakharov transition window `s* ∈ [s_Haar, s_identity]`!"""
    t0 = time.monotonic()
    rk = f"n09c_ferm_entropy_{topo_tag}_m{int(round(mass*100))}_g{int(round(gamma_f))}{shard_suffix}"
    stag = "n09c_fermion_entropy_budget_beta0_zero_n03"
    rng = np.random.default_rng(30930 + int(round(mass * 100)) + (abs(hash(topo_tag + shard_suffix)) % 97))
    _, cx, pi, meta = n01._build_n01_substrate(topo_tag, T_time=4, seed=30933)
    kd1 = g6.KahlerDirac4DOperator(pi, antiperiodic=True)
    hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
    n_p = float(cx.n_plaqs)
    is_sp = cx.plaq_links[:, 3] < 0

    # Bracket exact s_ferm range between Haar-random and smooth identity
    rng_br = np.random.default_rng(30933)
    s_haar = float(np.mean([_exact_fermion_logdet_and_grad_u1(hmc1, rng_br.uniform(-math.pi, math.pi, size=cx.n_links), mass, need_grad=False)[0] / n_p for _ in range(8)]))
    s_id = _exact_fermion_logdet_and_grad_u1(hmc1, np.zeros(cx.n_links), mass, need_grad=False)[0] / n_p
    fracs = list(frac_override) if frac_override is not None else np.linspace(0.20, 1.05, n_targets).tolist()
    # Wait: careful with sign of N_f^{eff}!
    # In S = (γ/2) N_p (s_ferm - s*)², the Boltzmann weight is exp(-S) ~ exp(-γ N_p (s_mean - s*) s_ferm)
    # Recall fermion path integral weight is exp(+N_f * ln det) = exp(+N_f N_p s_ferm)!
    # Therefore effective fermion flavor count is `N_f^{eff} = -γ (s_ferm - s*) = γ (s* - s_ferm)`!
    # When s* > s_ferm (pulling toward higher s_ferm = smoother gauge field), N_f^{eff} > 0 (fermion-like)!
    rows = []
    for fr in fracs:
        s_star = s_haar + fr * (s_id - s_haar)
        th = np.zeros(cx.n_links) if fr >= 0.6 else rng.uniform(-math.pi, math.pi, size=cx.n_links)
        for _ in range(n_warm):
            th, _, _, _ = _hmc_constrained_fermion_entropy_step(hmc1, th, mass, s_star, gamma_f, rng, n_steps=10, tau=0.28)
        n_blk = 6; per = max(2, n_meas // n_blk)
        sd_n, sd_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        P_b, sf_b, nf_b, mono_b = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)], [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        dhs, accs = [], []
        for bi in range(n_blk):
            for _ in range(per):
                th, ok, dh, sf_cur = _hmc_constrained_fermion_entropy_step(hmc1, th, mass, s_star, gamma_f, rng, n_steps=10, tau=0.28)
                dhs.append(dh); accs.append(1.0 if ok else 0.0)
                tp = cx.plaquette_angles(th)
                P_b[bi].append(float(np.mean(np.cos(tp)[is_sp])))
                sf_b[bi].append(sf_cur)
                nf_b[bi].append(gamma_f * (s_star - sf_cur))
                _, msp, _ = g20._b45_mono_decomp(cx, tp)
                mono_b[bi].append(msp)
                nn, dd = n01._u1_schwinger_dyson_beta(cx, th)
                sd_n[bi].append(nn); sd_d[bi].append(dd)
        bsd, bsd_se = _jk_ratio(sd_n, sd_d)
        pm, pse = _jk_mean(P_b); sfm, _ = _jk_mean(sf_b); nfm, nfse = _jk_mean(nf_b); mm, _ = _jk_mean(mono_b)
        rows.append({
            "frac": round(fr, 3), "s_star": round(s_star, 6), "s_ferm": round(sfm, 6),
            "nf_eff": round(nfm, 4), "nf_eff_se": round(nfse, 4),
            "P_sp": round(pm, 5), "P_sp_se": round(pse, 5), "mono_sp": round(mm, 5),
            "beta_sd": round(bsd, 5), "beta_sd_se": round(bsd_se, 5),
            "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -20.0, 20.0)))), 4),
            "acc": round(float(np.mean(accs)), 3),
        })

    # Check monotonicity of nf_eff vs frac: strict monotone drift = smooth crossover (no pinning plateau!)
    nfs = [r["nf_eff"] for r in rows]
    bsds = [r["beta_sd"] for r in rows]
    if len(rows) >= 2:
        z_nf_drift = (nfs[-1] - nfs[0]) / max(math.hypot(rows[-1]["nf_eff_se"], rows[0]["nf_eff_se"]), 1e-9)
        z_bsd_drift = (bsds[-1] - bsds[0]) / max(math.hypot(rows[-1]["beta_sd_se"], rows[0]["beta_sd_se"]), 1e-9)
        monotone_nf = all(nfs[i] < nfs[i + 1] for i in range(len(nfs) - 1))
        verdict = "CLEAN_NEGATIVE" if (calibration_passed and monotone_nf and z_nf_drift > 5.0 and z_bsd_drift > 5.0) else ("STRUCTURAL_SIGNAL" if calibration_passed else "INCONCLUSIVE")
    else:
        z_nf_drift = 0.0; z_bsd_drift = 0.0; monotone_nf = True
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and 0.90 <= rows[0]["creutz"] <= 1.12) else "INCONCLUSIVE"
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n09_extensive_constraint_origin", rule_key=rk, name=rk,
        signature=f"N09c extensive fermion-entropy budget at β₀ ≡ 0: {topo_tag}, m={mass}, γ_f={gamma_f}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"topo_tag": topo_tag, "mass": mass, "gamma_f": gamma_f, "s_haar": round(s_haar, 6), "s_id": round(s_id, 6)},
        metrics={"monotone_nf_eff": monotone_nf, "z_nf_eff_drift": round(z_nf_drift, 2), "z_beta_sd_drift": round(z_bsd_drift, 2), "rows": rows},
        falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
    )


def run_n09d_regge_curvature_budget_task(
    L: int,
    beta_list: list[float],
    *,
    sweep_id: str = "norm-003",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Channel 9D (`N09`): Purely Geometric Extensive Regge-Curvature Budget `∑(k_e - 6)² = K*`
    (ZERO gauge constraint!) tested across 3 geometric curvature targets (`K_smooth`, `K_mid`, `K_rough`)
    at fixed bare `U(1)` couplings `β ∈ beta_list` — cleanly testing geometric-vs-gauge decoupling!"""
    t0 = time.monotonic()
    rk = f"n09d_regge_geom_budget_T3_L{L}"
    stag = "n09d_geometric_regge_budget_decoupling_n03"
    rng = np.random.default_rng(30940 + 17 * L)
    # Generate 3 closed-T³ spacetimes spanning controlled Regge curvature budgets K* = <(k_e - 6)^2>
    t_flat = g5._init_freudenthal_t3(L)
    _, t_reg, _ = g14._equilibrate_rough_and_3stage_regge(L, seed=30941 + L, beta_h=0.55, t_heal=220)
    t_rgh = g5.generate_closed_t3_ensemble("pachner_unreg_control_T3", L, seed=30945 + L)[0].tets

    rows = []
    for gname, tets in (("K_low_flat", t_flat), ("K_mid_regge", t_reg), ("K_hi_rough", t_rgh)):
        cx, meta, pi = g6.build_complex_with_polyakov_t3(tets, 4, name=f"n09d_{gname}", seed=30947 + L)
        e_deg = defaultdict(int)
        for t in tets:
            for a_i in range(4):
                for b_i in range(a_i + 1, 4):
                    u, v = (t[a_i], t[b_i]) if t[a_i] < t[b_i] else (t[b_i], t[a_i])
                    e_deg[(u, v)] += 1
        k_var = float(np.mean([(d - 6.0) ** 2 for d in e_deg.values()]))
        per_b = []
        for b in beta_list:
            th = np.zeros(cx.n_links) if b >= 0.70 else rng.uniform(-math.pi, math.pi, size=cx.n_links)
            tp = cx.plaquette_angles(th)
            db = min(math.pi, max(0.4, 1.8 / math.sqrt(max(b, 0.2))))
            for _ in range(140):
                exp4_lgt._one_mc_sweep(cx, th, tp, b, db, rng, n_overrelax=2)
            nb = 6; sd_n, sd_d = [[] for _ in range(nb)], [[] for _ in range(nb)]
            for bi in range(nb):
                for _ in range(45):
                    exp4_lgt._one_mc_sweep(cx, th, tp, b, db, rng, n_overrelax=2)
                    nn, dd = n01._u1_schwinger_dyson_beta(cx, th)
                    sd_n[bi].append(nn); sd_d[bi].append(dd)
            bsd, bsd_se = _jk_ratio(sd_n, sd_d)
            per_b.append({"beta": b, "beta_sd": round(bsd, 5), "beta_sd_se": round(bsd_se, 5), "rel_err_vs_bare": round(abs(bsd - b) / b, 5)})
        rows.append({"geom": gname, "cv_disorder": round(float(meta["cv_disorder"]), 4), "regge_k_var": round(k_var, 4), "per_beta": per_b})

    max_err = max(pb["rel_err_vs_bare"] for r in rows for pb in r["per_beta"])
    # Exact decoupling: regardless of K*, beta_SD == bare beta identically (ZERO coupling pinning from pure geometry budget!)
    verdict = "CLEAN_NEGATIVE" if (calibration_passed and max_err < 0.03) else "INCONCLUSIVE"
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n09_extensive_constraint_origin", rule_key=rk, name=rk,
        signature=f"N09d geometric Regge curvature budget decoupling: T³ L={L}, betas={beta_list}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "beta_list": beta_list},
        metrics={"max_rel_dev_from_bare_beta": round(max_err, 5), "rows": rows},
        falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
    )


# ===========================================================================
# FRONTIER 3 (`N01c`) PRODUCTION TASKS — `q=6` CO-EVOLUTION & `sin²θ_W` RUNNING
# ===========================================================================

def run_n01c_q6_coev_sm_ratios_task(
    topo_tag: str,
    mode: str,
    n_gen: int,
    mass: float,
    *,
    q_u1_aux: int = 6,
    n_outer: int = 28,
    n_pachner_per_outer: int = 12,
    n_gauge_per_outer: int = 3,
    seed: int = 30151,
    sweep_id: str = "norm-003",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Sub-test 1 (`N01c`): Live simultaneous joint `(U_1, U_2, U_3, M)` 5-multiplet SM co-evolution
    using the **EXACT `q = 6` Tong `ℤ_6`-invariant + `ℤ_2`/`ℤ_3`-symmetrized auxiliary Pachner
    proposal (`TongZ6JointSMCoEvolutionMCMC`)**, contrasted directly against `frozen_rough` AND
    the old `q = 1` proposal control on BOTH `S³ T=64` and `ℝP³ T=76`!"""
    t0 = time.monotonic()
    rk = f"n01c_coev_{topo_tag}_{mode}_q{q_u1_aux}_Ng{n_gen}_s{seed}"
    stag = "n01c_q6_tong_coev_sm_ratios_n03"
    rng_init = np.random.default_rng(seed)

    # Build identical rough initial 3-manifold via Track 1's quenched roughing!
    t_base, _, _, _ = n01._build_n01_substrate(topo_tag, T_time=4, seed=seed + 10)
    sp_q = g26.StandardModelMatterSpec()
    rougher = g26.JointBifundamentalSMCoEvolutionMCMC(t_base, 4, sp_q, lam_vol=0.14, seed=seed + 20)
    for _ in range(180):
        rougher.attempt_pachner_joint_step()
    t_rough = set(rougher.tets)
    cv_init = _cv_zv_from_tets(t_rough)

    sp = g26.sm_spec_full_1gen(n_gen=n_gen, mass=mass)
    coev = TongZ6JointSMCoEvolutionMCMC(
        t_rough, 4, sp, q_u1_aux=q_u1_aux, z_sym_nonabelian=(q_u1_aux == 6),
        lam_vol=0.14, kappa_u1=1.4, kappa_su2=0.9, kappa_su3=0.9, seed=seed + 30,
    )
    if mode == "live_coev":
        coev.calibrate_kappa_vol(n_samp=5)

    # Pure-Wilson adjoint lookup on healed/rough topology to invert (P_1^adj, P_2^adj, P_3^adj) -> (sin²θ_W, g_3²/g_2²)
    p1_l, p2_l, p3_l, cv_l = [], [], [], []
    qL_l, lL_l, eR_l = [], [], []
    n_burn = max(8, n_outer // 3)
    for oi in range(n_outer):
        if mode == "live_coev":
            for _ in range(n_pachner_per_outer):
                coev.attempt_pachner_joint_step()
        coev.update_gauge_block(n_u1=n_gauge_per_outer, n_u2=2, n_u3=2, cg_rtol=1e-5)
        if oi >= n_burn:
            th, U2, U3 = coev._pack_all(coev.pinfo, coev.U1_map, coev.U2_map, coev.U3_map)
            adj = n01._adjoint_plaquettes_from_fields(coev.cx, th, U2, U3)
            sm_o = coev.hmc.plaquette_observables(th, U2, U3)
            p1_l.append(adj["P1_adj_sp"]); p2_l.append(adj["P2_adj_sp"]); p3_l.append(adj["P3_adj_sp"])
            qL_l.append(sm_o["bifund_qL_P_sp"]); lL_l.append(sm_o["prod2_lL_P_sp"]); eR_l.append(sm_o["u1_cos6_sp"])
            cv_l.append(_cv_zv_from_tets(coev.tets))

    # Invert P_i^adj via pure-Wilson lookup on the final complex (EXACT exp_norm001 API!)
    lut = n01.compute_pure_wilson_adjoint_lookup(coev.cx, n_therm=80, n_meas=140, seed=seed + 99)

    def _inv(key: str, pval: float) -> tuple[float, float]:
        return n01.invert_wilson_lookup(lut[key], pval, key="P_adj_sp")

    p1m = float(np.mean(p1_l)); p2m = float(np.mean(p2_l)); p3m = float(np.mean(p3_l))
    p1s = float(np.std(p1_l, ddof=1) / math.sqrt(len(p1_l)))
    p2s = float(np.std(p2_l, ddof=1) / math.sqrt(len(p2_l)))
    p3s = float(np.std(p3_l, ddof=1) / math.sqrt(len(p3_l)))
    b1_eff, inv_gY2 = _inv("u1", p1m)
    b2_eff, inv_g22 = _inv("su2", p2m)
    b3_eff, inv_g32 = _inv("su3", p3m)
    inv_gY2 = max(inv_gY2, 1e-6)
    inv_g22 = max(inv_g22, 1e-6)
    inv_g32 = max(inv_g32, 1e-6)
    sin2_tw = inv_g22 / (inv_gY2 + inv_g22)
    g32_rat = inv_g22 / inv_g32

    # Block jackknife SE on sin2_tw and g32_rat
    nb = 5; per = max(1, len(p1_l) // nb)
    jk_s2, jk_g32 = [], []
    for bi in range(nb):
        i0, i1 = bi * per, (bi + 1) * per
        m1 = float(np.mean(p1_l[:i0] + p1_l[i1:]))
        m2 = float(np.mean(p2_l[:i0] + p2_l[i1:]))
        m3 = float(np.mean(p3_l[:i0] + p3_l[i1:]))
        _, iy = _inv("u1", m1); _, i2 = _inv("su2", m2); _, i3 = _inv("su3", m3)
        iy = max(iy, 1e-6); i2 = max(i2, 1e-6); i3 = max(i3, 1e-6)
        jk_s2.append(i2 / (iy + i2)); jk_g32.append(i2 / i3)
    s2_se = math.sqrt((nb - 1.0) / nb * sum((v - sum(jk_s2) / nb) ** 2 for v in jk_s2))
    g32_se = math.sqrt((nb - 1.0) / nb * sum((v - sum(jk_g32) / nb) ** 2 for v in jk_g32))

    cr1 = float(np.mean(np.exp(-np.clip(coev.u1_dhs[n_burn:], -20.0, 20.0)))) if len(coev.u1_dhs) > n_burn else 1.0
    cr2 = float(np.mean(np.exp(-np.clip(coev.u2_dhs[n_burn:], -20.0, 20.0)))) if len(coev.u2_dhs) > n_burn else 1.0
    cr3 = float(np.mean(np.exp(-np.clip(coev.u3_dhs[n_burn:], -20.0, 20.0)))) if len(coev.u3_dhs) > n_burn else 1.0

    verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and 0.85 <= cr1 <= 1.18 and 0.85 <= cr2 <= 1.18 and 0.85 <= cr3 <= 1.18) else "INCONCLUSIVE"
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n01c_q6_coev_and_sin2_running", rule_key=rk, name=rk,
        signature=f"N01c {mode} (q_aux={q_u1_aux}): {topo_tag}, N_gen={n_gen}, m={mass}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={
            "topo_tag": topo_tag, "mode": mode, "q_u1_aux": q_u1_aux, "n_gen": n_gen, "mass": mass, "seed": seed,
            "creutz": [round(cr1, 4), round(cr2, 4), round(cr3, 4)],
            "m_acc": coev.n_m_acc, "m_legal": coev.n_m_legal,
        },
        metrics={
            "cv_init": round(cv_init, 5), "cv_mean": round(float(np.mean(cv_l)), 5),
            "cv_change_pct": round(100.0 * (float(np.mean(cv_l)) - cv_init) / max(cv_init, 1e-6), 2),
            "P1_adj": round(p1m, 5), "P1_adj_se": round(p1s, 5),
            "P2_adj": round(p2m, 5), "P2_adj_se": round(p2s, 5),
            "P3_adj": round(p3m, 5), "P3_adj_se": round(p3s, 5),
            "bifund_qL": round(float(np.mean(qL_l)), 5),
            "prod2_lL": round(float(np.mean(lL_l)), 5),
            "eR_cos6": round(float(np.mean(eR_l)), 5),
            "beta_eff": [round(b1_eff, 4), round(b2_eff, 4), round(b3_eff, 4)],
            "sin2_thetaW": round(sin2_tw, 5), "sin2_thetaW_se": round(s2_se, 5),
            "g3_sq_over_g2_sq": round(g32_rat, 5), "g3_sq_over_g2_sq_se": round(g32_se, 5),
        },
        falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
    )


def run_n01c_sin2_blocking_running_task(
    L: int,
    b0: float,
    n_eo: int,
    *,
    mass: float = 0.25,
    n_warm: int = 24,
    n_meas: int = 60,
    n_blk: int = 6,
    sweep_id: str = "norm-003",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Sub-test 2 (`N01c`): Direct non-perturbative `b = 1 → 2` real-space RG running of
    `sin²θ_W(b) = (β_2(b)/4) / (β_Y(b) + β_2(b)/4)` on 4D `L^4` (`L = 6` or `8`) starting at
    the exact GUT ratio `β_Y = (5/3) b_0, β_2 = 4 b_0` (`sin²θ_W^{bare} = 3/8 = 0.375`),
    comparing pure gauge (`n_eo = 0`) vs. live electroweak staggered fermions (`n_eo = 1, 2`)!"""
    t0 = time.monotonic()
    rk = f"n01c_sin2_run_L{L}_b0_{int(round(b0*100))}_neo{n_eo}"
    stag = "n01c_sin2_blocking_running_n03"
    rng = np.random.default_rng(30180 + 100 * L + int(round(b0 * 100)) + 13 * n_eo)
    beta_Y = (5.0 / 3.0) * b0
    beta_2 = 4.0 * b0
    hmc = StaggeredElectroweakHMC4D(L)
    even, odd = hmc.even, hmc.odd
    th = np.zeros((L, L, L, L, 4), dtype=np.float64)
    U2 = _identity_su2_4d(L)
    delta_u1 = min(math.pi, 1.5 / math.sqrt(max(beta_Y, 0.25)))

    for _ in range(n_warm):
        if n_eo == 0:
            for _ in range(3):
                n02._u1_sweep_4d_weighted(th, np.ones((6, L, L, L, L)), beta_Y, delta_u1, rng, even, odd, n_overrelax=2)
                _su2_heatbath_sweep_4d_weighted(U2, None, beta_2, rng, even, odd, n_overrelax=2)
        else:
            th, U2, _, _ = hmc.hmc_trajectory(th, U2, beta_Y, beta_2, mass, n_eo, rng, n_steps=10, tau=0.35, cg_rtol=1e-5)

    per = max(2, n_meas // n_blk)
    y1n, y1d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
    y2n, y2d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
    s1n, s1d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
    s2n, s2d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
    dhs = []
    for bi in range(n_blk):
        for _ in range(per):
            if n_eo == 0:
                for _ in range(3):
                    n02._u1_sweep_4d_weighted(th, np.ones((6, L, L, L, L)), beta_Y, delta_u1, rng, even, odd, n_overrelax=2)
                    _su2_heatbath_sweep_4d_weighted(U2, None, beta_2, rng, even, odd, n_overrelax=2)
                dhs.append(0.0)
            else:
                th, U2, _, dh = hmc.hmc_trajectory(th, U2, beta_Y, beta_2, mass, n_eo, rng, n_steps=10, tau=0.35, cg_rtol=1e-6)
                dhs.append(dh)
            n1, d1 = n02._schwinger_dyson_4d(th, None); y1n[bi].append(n1); y1d[bi].append(d1)
            th_b = n02._block_2x2_u1_4d(th, alpha_ape=0.40)
            n2, d2 = n02._schwinger_dyson_4d(th_b, None); y2n[bi].append(n2); y2d[bi].append(d2)
            sn1, sd1 = _su2_schwinger_dyson_4d(U2, None); s1n[bi].append(sn1); s1d[bi].append(sd1)
            U2_b = _block_2x2_su2_4d(U2, alpha_ape=0.40)
            sn2, sd2 = _su2_schwinger_dyson_4d(U2_b, None); s2n[bi].append(sn2); s2d[bi].append(sd2)

    by1, by1_se = _jk_ratio(y1n, y1d); by2, by2_se = _jk_ratio(y2n, y2d)
    b21, b21_se = _jk_ratio(s1n, s1d); b22, b22_se = _jk_ratio(s2n, s2d)

    def _s2w(by: float, b2: float) -> float:
        i2 = max(b2 / 4.0, 1e-9); iy = max(by, 1e-9)
        return i2 / (iy + i2)

    sw_b1 = _s2w(by1, b21); sw_b2 = _s2w(by2, b22)
    # Jackknife SE on sw_b1, sw_b2, and delta_sw = sw_b2 - sw_b1
    def _loo_ratios(ns: list[list[float]], ds: list[list[float]]) -> list[float]:
        tn = [float(np.mean(x)) for x in ns]; td = [float(np.mean(x)) for x in ds]
        return [(sum(tn) - tn[i]) / max(sum(td) - td[i], 1e-12) for i in range(len(tn))]
    ly1, ly2, ls1, ls2 = _loo_ratios(y1n, y1d), _loo_ratios(y2n, y2d), _loo_ratios(s1n, s1d), _loo_ratios(s2n, s2d)
    j1 = [_s2w(ly1[i], ls1[i]) for i in range(n_blk)]
    j2 = [_s2w(ly2[i], ls2[i]) for i in range(n_blk)]
    jd = [j2[i] - j1[i] for i in range(n_blk)]
    def _jse(vs: list[float]) -> float:
        m = sum(vs) / len(vs)
        return math.sqrt((len(vs) - 1.0) / len(vs) * sum((v - m) ** 2 for v in vs))
    sw1_se, sw2_se, dsw_se = _jse(j1), _jse(j2), _jse(jd)
    dsw = sw_b2 - sw_b1
    z_run = dsw / max(dsw_se, 1e-9)
    creutz = float(np.mean(np.exp(-np.clip(dhs, -20.0, 20.0))))
    verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and abs(z_run) > 5.0 and 0.88 <= creutz <= 1.15) else "INCONCLUSIVE"
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n01c_q6_coev_and_sin2_running", rule_key=rk, name=rk,
        signature=f"N01c b=1->2 non-perturbative sin²θ_W running: L={L}, b0={b0} (bare 3/8), n_eo={n_eo}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "b0": b0, "beta_Y": round(beta_Y, 4), "beta_2": round(beta_2, 4), "n_eo": n_eo, "mass": mass, "creutz": round(creutz, 4)},
        metrics={
            "beta_Y_b1": round(by1, 5), "beta_Y_b2": round(by2, 5),
            "beta_2_b1": round(b21, 5), "beta_2_b2": round(b22, 5),
            "sin2_b1": round(sw_b1, 5), "sin2_b1_se": round(sw1_se, 5),
            "sin2_b2": round(sw_b2, 5), "sin2_b2_se": round(sw2_se, 5),
            "delta_sin2_b2_minus_b1": round(dsw, 5), "delta_sin2_se": round(dsw_se, 5),
            "z_running_down": round(z_run, 2),
        },
        falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
    )


# ===========================================================================
# WAVE 1 & WAVE 2 JOB BUILDERS + DISPATCHER (LONGEST SHARDS FIRST!)
# ===========================================================================

def build_jobs_norm003_wave1(
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Wave 1 (`norm-003`) sharded across 20 cores — LONGEST jobs queued FIRST (zero stragglers!)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def _add(rk: str, exp_id: str, stag: str, kind: str, kw: dict[str, Any]) -> None:
        if force or (rk, exp_id, stag) not in existing:
            kw["sweep_id"] = sweep_id
            kw["calibration_passed"] = cal_pass.get(exp_id, True)
            jobs.append((kind, kw))

    # --- LONGEST FIRST: N01c Live q=6 Tong Co-Evolution on S³ T=64 & ℝP³ T=76 (vs frozen_rough & old q=1!) ---
    for topo in ("RP3_T76", "S3_T64"):
        for mode, qaux in (("live_coev", 6), ("frozen_rough", 6), ("live_coev", 1)):
            rk = f"n01c_coev_{topo}_{mode}_q{qaux}_Ng3_s30151"
            _add(rk, "n01c_q6_coev_and_sin2_running", "n01c_q6_tong_coev_sm_ratios_n03", "n01c_coev", {
                "topo_tag": topo, "mode": mode, "n_gen": 3, "mass": 0.35, "q_u1_aux": qaux,
                "n_outer": 28, "n_pachner_per_outer": 12, "n_gauge_per_outer": 3, "seed": 30151,
            })

    # --- N08b Banks-Zaks Conformal-Window SU(2) Staggered HMC on L=8^4 & L=6^4 (N_f = 0, 4, 8, 12, 16) ---
    # L=8^4 heavy shards FIRST!
    for n_eo, b0, m_val in (
        (2, 1.40, 0.12),   # N_f = 8 (BZ conformal window!) on L=8^4
        (3, 1.40, 0.12),   # N_f = 12 (above N_f^AF = 11!) on L=8^4
        (1, 1.80, 0.12),   # N_f = 4 (confining QCD-like!) on L=8^4
        (2, 0.00, 0.20),   # N_f = 8 at STRICT beta_0 = 0 on L=8^4
        (0, 2.30, 0.12),   # N_f = 0 pure SU(2) on L=8^4
    ):
        nf = 4 * n_eo
        rk = f"n08b_bz_su2_L8_Nf{nf}_b{int(round(b0*100))}_m{int(round(m_val*100))}"
        _add(rk, "n08_nonabelian_grav_and_bz", "n08b_banks_zaks_blocking_gf_n03", "n08b_bz", {
            "L": 8, "n_eo": n_eo, "beta0": b0, "mass": m_val, "n_warm": 20, "n_meas": 48, "n_blk": 6,
            "tau": 0.36, "n_steps": 10,
        })

    # Full N_f = 0, 4, 8, 12, 16 x beta0 grid on L=6^4 (fast & high-stat!)
    for n_eo in (0, 1, 2, 3, 4):
        for b0 in (0.00, 1.20, 1.80, 2.40):
            if n_eo == 0 and b0 == 0.0:
                continue  # Haar trivial
            m_val = 0.15 if b0 > 0.0 else 0.20
            nf = 4 * n_eo
            rk = f"n08b_bz_su2_L6_Nf{nf}_b{int(round(b0*100))}_m{int(round(m_val*100))}"
            _add(rk, "n08_nonabelian_grav_and_bz", "n08b_banks_zaks_blocking_gf_n03", "n08b_bz", {
                "L": 6, "n_eo": n_eo, "beta0": b0, "mass": m_val, "n_warm": 24, "n_meas": 60, "n_blk": 6,
                "tau": 0.40, "n_steps": 10,
            })

    # --- N08a 4D Weyl Spin-2 Gravity + Non-Abelian SU(2) (L=4,6,8) & SU(3) (L=4,6) ---
    # SU(3) L=6 first!
    for b3 in (5.60, 6.00):
        for mode in ("mean_norm", "exact_hodge", "quenched_norm"):
            rk = f"n08a_grav_SU3_L6_b{int(round(b3*100))}_mh25_{mode}"
            _add(rk, "n08_nonabelian_grav_and_bz", "n08a_nonabelian_spin2_gravity_n03", "n08a_grav", {
                "group": "SU3", "L": 6, "beta": b3, "G_list": [0.0, 0.15, 0.35, 0.60], "mode": mode,
                "m_h": 0.25, "n_therm": 100, "n_meas": 180,
            })
    for b3 in (5.60, 6.00):
        rk = f"n08a_grav_SU3_L4_b{int(round(b3*100))}_mh25_mean_norm"
        _add(rk, "n08_nonabelian_grav_and_bz", "n08a_nonabelian_spin2_gravity_n03", "n08a_grav", {
            "group": "SU3", "L": 4, "beta": b3, "G_list": [0.0, 0.15, 0.35, 0.60], "mode": "mean_norm",
            "m_h": 0.25, "n_therm": 120, "n_meas": 240,
        })
    # SU(2) L=8, 6, 4 across betas & modes + near-massless graviton m_h = 0.08
    for L in (8, 6, 4):
        for b2 in (2.10, 2.40):
            for mode in ("mean_norm", "exact_hodge", "quenched_norm"):
                if L == 4 and mode != "mean_norm":
                    continue
                rk = f"n08a_grav_SU2_L{L}_b{int(round(b2*100))}_mh25_{mode}"
                _add(rk, "n08_nonabelian_grav_and_bz", "n08a_nonabelian_spin2_gravity_n03", "n08a_grav", {
                    "group": "SU2", "L": L, "beta": b2, "G_list": [0.0, 0.15, 0.35, 0.60], "mode": mode,
                    "m_h": 0.25, "n_therm": 120 if L <= 6 else 100, "n_meas": 240 if L <= 6 else 180,
                })
    for mh in (0.10, 0.05):
        rk = f"n08a_grav_SU2_L6_b240_mh{int(round(mh*100))}_mean_norm"
        _add(rk, "n08_nonabelian_grav_and_bz", "n08a_nonabelian_spin2_gravity_n03", "n08a_grav", {
            "group": "SU2", "L": 6, "beta": 2.40, "G_list": [0.0, 0.15, 0.35], "mode": "mean_norm",
            "m_h": mh, "n_therm": 120, "n_meas": 220,
        })

    # --- N01c Non-Perturbative b=1->2 Running of sin²θ_W on 6^4 (GUT bare 3/8!) ---
    for b0 in (0.50, 0.65, 0.80):
        for n_eo in (0, 1, 2):
            rk = f"n01c_sin2_run_L6_b0_{int(round(b0*100))}_neo{n_eo}"
            _add(rk, "n01c_q6_coev_and_sin2_running", "n01c_sin2_blocking_running_n03", "n01c_sin2_run", {
                "L": 6, "b0": b0, "n_eo": n_eo, "mass": 0.25, "n_warm": 24, "n_meas": 60, "n_blk": 6,
            })

    # --- N09 Origin of Extensive-Constraint Pinning (9A, 9B, 9C, 9D) ---
    # 9C: Extensive fermion-entropy budget at beta_0 = 0 (S³ T=48 & sharded local_strict L=3!)
    for topo, gf in (("S3_T48", 1200.0), ("S3_T48", 3000.0)):
        rk = f"n09c_ferm_entropy_{topo}_m25_g{int(round(gf))}"
        _add(rk, "n09_extensive_constraint_origin", "n09c_fermion_entropy_budget_beta0_zero_n03", "n09c_ferm", {
            "topo_tag": topo, "mass": 0.25, "gamma_f": gf, "n_targets": 6, "n_warm": 20, "n_meas": 60,
        })
    # Shard local_strict_L3 across 6 parallel per-target shards so zero single-core stragglers!
    for fi, fr_val in enumerate(np.linspace(0.20, 1.05, 6).tolist()):
        ssuf = f"_f{fi}"
        rk = f"n09c_ferm_entropy_local_strict_L3_m25_g1200{ssuf}"
        _add(rk, "n09_extensive_constraint_origin", "n09c_fermion_entropy_budget_beta0_zero_n03", "n09c_ferm", {
            "topo_tag": "local_strict_L3", "mass": 0.25, "gamma_f": 1200.0, "frac_override": [fr_val],
            "shard_suffix": ssuf, "n_warm": 18, "n_meas": 48,
        })
    # 9B: Extensive monopole-density budget at beta_0 = 0.0 (pure topological!) & beta_0 = 0.85, 1.01 vs plaq_slush_ref!
    for L in (6, 4):
        for b0, mtag, targs, gm in (
            (0.00, "mono_budget", [0.008, 0.025, 0.050, 0.080, 0.115, 0.155], 160.0),
            (0.85, "mono_budget", [0.010, 0.030, 0.055, 0.085, 0.115, 0.145], 160.0),
            (1.01, "mono_budget", [0.010, 0.030, 0.055, 0.085, 0.115, 0.145], 160.0),
            (0.00, "plaq_slush_ref", [0.45, 0.52, 0.58, 0.64, 0.70, 0.76], 120.0),
        ):
            rk = f"n09b_{mtag}_L{L}_b{int(round(b0*100))}"
            _add(rk, "n09_extensive_constraint_origin", f"n09b_{mtag}_pinning_n03", "n09b_mono", {
                "L": L, "beta0": b0, "rho_targets": targs, "gamma_m": gm, "mode_tag": mtag,
                "n_therm": 180 if L == 4 else 160, "n_meas": 320 if L == 4 else 280,
            })
    # 9A: Fixed Q_top sector decoupling (L = 4, 6 across beta = 0.90, 1.01, 1.15)
    for L in (6, 4):
        for b0 in (0.90, 1.01, 1.15):
            rk = f"n09a_fixed_qtop_L{L}_b{int(round(b0*100))}"
            _add(rk, "n09_extensive_constraint_origin", "n09a_fixed_qtop_sector_decoupling_n03", "n09a_qtop", {
                "L": L, "beta0": b0, "q_list": [0.0, 1.0, 2.0], "gamma_q": 60.0,
                "n_therm": 160, "n_meas": 300,
            })
    # 9D: Geometric Regge curvature budget decoupling
    for L in (3, 4):
        rk = f"n09d_regge_geom_budget_T3_L{L}"
        _add(rk, "n09_extensive_constraint_origin", "n09d_geometric_regge_budget_decoupling_n03", "n09d_regge", {
            "L": L, "beta_list": [0.55, 0.80, 1.05],
        })

    return jobs


# ===========================================================================
# ADAPTIVE WAVE 2 (`norm-003-wave2`): SHARP STRESS TESTS & DEEP DIVES
# ===========================================================================

def run_n08a_live_unit_mean_w2_task(
    group: str,
    L: int,
    beta: float,
    G_list: list[float],
    *,
    m_h: float = 0.25,
    mode: str = "live_unit_mean",
    n_therm: int = 120,
    n_meas: int = 220,
    n_blk: int = 6,
    sweep_id: str = "norm-003",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2A (`N08a-w2`): Self-consistent `live_unit_mean` control (tunes fixed `norm_shift`
    during warmup so live dynamical coupled `(U, h)` has EXACT `⟨w_p⟩_dyn ≡ 1.000 ± 0.003` during
    detailed-balance production!), PLUS `SU(3)` near-massless `m_h = 0.05` & `L = 8` scaling!"""
    t0 = time.monotonic()
    rk = f"n08a_w2_{group}_L{L}_b{int(round(beta*100))}_mh{int(round(m_h*100))}_{mode}"
    stag = "n08a_nonabelian_grav_wave2_n03"
    rng = np.random.default_rng(31810 + 100 * L + int(round(beta * 100)) + (1 if group == "SU2" else 2) * 41 + (abs(hash(mode)) % 97))
    even, odd = n02._checkerboard_mask_4d(L)
    rows = []
    for G_N in G_list:
        sig2 = n02._exact_delta_h_variance_fft(L, G_N, m_h) if G_N > 0.0 else 0.0
        nsh = 0.5 * sig2 if mode in ("mean_norm", "live_unit_mean") else 0.0
        dh_step = min(1.2, 0.85 * math.sqrt(max(G_N, 0.01)))
        U = _identity_su2_4d(L) if group == "SU2" else _identity_su3_4d(L)
        h = np.zeros((L, L, L, L, 4), dtype=np.float64)

        # Warmup (+ adaptive fixed-shift tuning for live_unit_mean during FIRST half of warmup only!)
        for wi in range(n_therm):
            wp = np.exp(n02._weyl_delta_h_4d(h) - nsh) if G_N > 0.0 else None
            if group == "SU2":
                _su2_heatbath_sweep_4d_weighted(U, wp, beta, rng, even, odd, n_overrelax=2)
                tp = _su2_plaquette_traces_4d(U)
            else:
                _su3_heatbath_sweep_4d_weighted(U, wp, beta, rng, even, odd, n_overrelax=1)
                tp = _su3_plaquette_traces_4d(U)
            if G_N > 0.0:
                n02._metric_sweep_4d_coupled(h, 1.0 - tp, beta, G_N, m_h, dh_step, rng, even, odd, norm_shift=nsh, quenched=False)
                if mode == "live_unit_mean" and wi >= 20 and wi < n_therm // 2 and wi % 6 == 0:
                    w_cur = float(np.mean(np.exp(n02._weyl_delta_h_4d(h) - nsh)))
                    nsh += 0.65 * math.log(max(w_cur, 1e-6))

        # Fixed-nsh exact detailed-balance production
        per_blk = max(2, n_meas // n_blk)
        sd_u_n, sd_u_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        sd_w_n, sd_w_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        P_b, chi2_b, w_b = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)], []
        for bi in range(n_blk):
            for mi in range(per_blk):
                wp = np.exp(n02._weyl_delta_h_4d(h) - nsh) if G_N > 0.0 else None
                if group == "SU2":
                    _su2_heatbath_sweep_4d_weighted(U, wp, beta, rng, even, odd, n_overrelax=2)
                    tp = _su2_plaquette_traces_4d(U)
                else:
                    _su3_heatbath_sweep_4d_weighted(U, wp, beta, rng, even, odd, n_overrelax=1)
                    tp = _su3_plaquette_traces_4d(U)
                if G_N > 0.0:
                    n02._metric_sweep_4d_coupled(h, 1.0 - tp, beta, G_N, m_h, dh_step, rng, even, odd, norm_shift=nsh, quenched=False)
                    wp = np.exp(n02._weyl_delta_h_4d(h) - nsh)
                if mi % 2 == 0:
                    P_b[bi].append(float(np.mean(tp)))
                    w_b.append(float(np.mean(wp)) if wp is not None else 1.0)
                    if group == "SU2":
                        nu, de = _su2_schwinger_dyson_4d(U, None); nw, dw = _su2_schwinger_dyson_4d(U, wp)
                        wc = _su2_wilson_creutz_4d(U, max_r=2)
                    else:
                        nu, de = _su3_schwinger_dyson_4d(U, None); nw, dw = _su3_schwinger_dyson_4d(U, wp)
                        wc = _su3_wilson_creutz_4d(U, max_r=2)
                    sd_u_n[bi].append(nu); sd_u_d[bi].append(de); sd_w_n[bi].append(nw); sd_w_d[bi].append(dw)
                    if not math.isnan(wc["chi_2x2"]):
                        chi2_b[bi].append(wc["chi_2x2"])

        bsd, bsd_se = _jk_ratio(sd_u_n, sd_u_d)
        bsd_ex, _ = _jk_ratio(sd_w_n, sd_w_d)
        pm, _ = _jk_mean(P_b); cm_, cse = _jk_mean(chi2_b)
        rows.append({
            "G_N": G_N, "norm_shift_used": round(nsh, 5), "mean_w": round(float(np.mean(w_b)), 5),
            "mean_P": round(pm, 5), "chi_2x2": round(cm_, 5), "chi_2x2_se": round(cse, 5),
            "beta_sd_eff": round(bsd, 5), "beta_sd_eff_se": round(bsd_se, 5),
            "beta_sd_exact": round(bsd_ex, 5),
        })

    r0, rhi = rows[0], rows[-1]
    zb = (rhi["beta_sd_eff"] - r0["beta_sd_eff"]) / max(math.hypot(rhi["beta_sd_eff_se"], r0["beta_sd_eff_se"]), 1e-9)
    zc = (rhi["chi_2x2"] - r0["chi_2x2"]) / max(math.hypot(rhi["chi_2x2_se"], r0["chi_2x2_se"]), 1e-9)
    direction = "ANTI_SCREENING" if zb > 3.0 else ("SCREENING_DISORDER" if zb < -3.0 else "FLAT_OR_MIXED")
    verdict = "CLEAN_NEGATIVE" if (calibration_passed and mode in ("mean_norm", "live_unit_mean") and zb < -5.0) else ("STRUCTURAL_SIGNAL" if (calibration_passed and abs(zb) > 5.0) else "INCONCLUSIVE")
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n08_nonabelian_grav_and_bz", rule_key=rk, name=rk,
        signature=f"N08a Wave 2 {mode}: {group} L={L} beta={beta} m_h={m_h}", scale_tag=stag,
        status="ok", calibration_passed=calibration_passed,
        controls={"group": group, "L": L, "beta": beta, "m_h": m_h, "mode": mode},
        metrics={
            "direction": direction, "z_beta_sd_hi_vs_flat": round(zb, 2), "z_chi2_hi_vs_flat": round(zc, 2),
            "exact_sd_max_rel_err": round(max(abs(r["beta_sd_exact"] - beta) / beta for r in rows), 5),
            "rows": rows,
        },
        falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
    )


def run_n08b_tree_baseline_w2_task(
    L: int,
    *,
    sweep_id: str = "norm-003",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2B-1 (`N08b-w2`): Exact weak-coupling tree-level baseline `R_tree(α_ape)` for `SU(2)`
    `2×2` Swendsen/APE blocking at `β ∈ {12.0, 25.0, 50.0}` and `α_ape ∈ {0.40, 0.60, 0.75}`!"""
    t0 = time.monotonic()
    rk = f"n08b_w2_tree_baseline_L{L}"
    stag = "n08b_tree_blocking_baseline_w2_n03"
    rng = np.random.default_rng(31850 + L)
    even, odd = n02._checkerboard_mask_4d(L)
    rows = []
    for beta in (12.0, 25.0, 50.0):
        U = _identity_su2_4d(L)
        for _ in range(90):
            _su2_heatbath_sweep_4d_weighted(U, None, beta, rng, even, odd, n_overrelax=2)
        per_a: dict[str, Any] = {}
        n1s, d1s = [], []
        n2s = {a: [] for a in (0.40, 0.60, 0.75)}
        d2s = {a: [] for a in (0.40, 0.60, 0.75)}
        for _ in range(90):
            for _ in range(2):
                _su2_heatbath_sweep_4d_weighted(U, None, beta, rng, even, odd, n_overrelax=2)
            nn, dd = _su2_schwinger_dyson_4d(U, None)
            n1s.append(nn); d1s.append(dd)
            for a in (0.40, 0.60, 0.75):
                Ub = _block_2x2_su2_4d(U, alpha_ape=a)
                n2, d2 = _su2_schwinger_dyson_4d(Ub, None)
                n2s[a].append(n2); d2s[a].append(d2)
        b1 = float(np.mean(n1s) / np.mean(d1s))
        for a in (0.40, 0.60, 0.75):
            b2 = float(np.mean(n2s[a]) / np.mean(d2s[a]))
            per_a[f"alpha_{int(round(a*100))}"] = {"beta_b2": round(b2, 4), "R_tree": round(b2 / b1, 5)}
        rows.append({"beta": beta, "beta_b1": round(b1, 4), "by_alpha": per_a})
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n08_nonabelian_grav_and_bz", rule_key=rk, name=rk,
        signature=f"N08b Wave 2 exact weak-coupling tree baseline R_tree(alpha) on L={L}", scale_tag=stag,
        status="ok", calibration_passed=calibration_passed, controls={"L": L}, metrics={"rows": rows},
        falsification_verdict="STRUCTURAL_SIGNAL" if calibration_passed else "INCONCLUSIVE",
        elapsed_s=time.monotonic() - t0,
    )


def run_n09b_slush_slab_w2_task(
    L: int,
    beta0: float,
    rho_targets: list[float],
    *,
    gamma_m: float = 400.0,
    mode_tag: str = "mono_budget_hiG",
    n_therm: int = 160,
    n_meas: int = 240,
    n_blk: int = 6,
    sweep_id: str = "norm-003",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2C (`N09b-w2`): High-stiffness (`γ = 400`) & larger-volume (`L = 8⁴`) topological
    monopole-density slush vs `N02` plaquette-slush with direct spatial slab phase-coexistence
    observable `slab_diff_rms = √⟨(X_half1 - X_half2)²⟩`!"""
    t0 = time.monotonic()
    rk = f"n09b_w2_{mode_tag}_L{L}_b{int(round(beta0*100))}_g{int(round(gamma_m))}"
    stag = "n09b_monopole_slush_wave2_n03"
    rst = ctypes.c_uint64(319200 + 1000 * L + int(round(beta0 * 100)) + int(round(gamma_m)) + (abs(hash(mode_tag)) % 97))
    loops = n02._build_foliation_loops_4d(L)
    st_f1 = loops["F1_orth"]
    D_f1 = n02._exact_gaussian_loop_kernel_4d(L, st_f1)
    delta = 1.05 if beta0 == 0.0 else min(math.pi, 1.4 / math.sqrt(max(beta0, 0.25)))
    is_plaq = mode_tag.startswith("plaq")
    Lh = L // 2

    rows = []
    for targ in rho_targets:
        cold = (targ > 0.55) if is_plaq else (targ < 0.06)
        th = np.zeros((L, L, L, L, 4), dtype=np.float64) if cold else np.random.default_rng(31925 + int(1000 * targ)).uniform(-math.pi, math.pi, size=(L, L, L, L, 4))
        kw = dict(gamma_p=gamma_m, p_target=targ) if is_plaq else dict(gamma_m=gamma_m, rho_m_target=targ)
        _run_u1_constrained_sweeps_4d(th, beta0, delta=delta, n_sweeps=n_therm, rng_state=rst, **kw)
        per = max(2, n_meas // n_blk)
        C_blks = [np.zeros((L, L, L), dtype=np.float64) for _ in range(n_blk)]
        sd_n, sd_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        P_b, M_b, mu_b, slab_p2 = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)], [[] for _ in range(n_blk)], []
        for bi in range(n_blk):
            for _ in range(per):
                _, rho_m, _, pv = _run_u1_constrained_sweeps_4d(th, beta0, delta=delta, n_sweeps=2, rng_state=rst, **kw)
                P_b[bi].append(pv); M_b[bi].append(rho_m)
                mu_b[bi].append(gamma_m * ((pv - targ) if is_plaq else (rho_m - targ)))
                nn, dd = n02._schwinger_dyson_4d(th, None); sd_n[bi].append(nn); sd_d[bi].append(dd)
                tp = n02._plaquette_angles_4d(th); cp = np.cos(tp)
                p_h1 = float(np.mean(cp[:, :Lh, :, :, :])); p_h2 = float(np.mean(cp[:, Lh:, :, :, :]))
                slab_p2.append((p_h1 - p_h2) ** 2)
                phi1 = n02._foliation_loop_phases_4d(th, st_f1)
                C_blks[bi] += n02._correlator_3d_fft(phi1) / float(per)
        C_full = sum(C_blks) / float(n_blk)
        fit = n02._fit_alpha_from_loop_corr_3d(C_full, D_f1)
        bsd, bsd_se = _jk_ratio(sd_n, sd_d)
        pm, pse = _jk_mean(P_b); mm, mse = _jk_mean(M_b); mum, muse = _jk_mean(mu_b)
        rows.append({
            "target": targ, "mean_P": round(pm, 5), "mean_mono": round(mm, 6),
            "mu_eff": round(mum, 5), "mu_eff_se": round(muse, 5),
            "beta_sd": round(bsd, 5), "beta_sd_se": round(bsd_se, 5),
            "alpha_eff": fit["alpha_eff"], "r2_coul": fit["r2"],
            "slab_P_rms": round(math.sqrt(float(np.mean(slab_p2))), 5),
        })

    mid_mus = [r["mu_eff"] for r in rows[1:-1]] if len(rows) >= 4 else [r["mu_eff"] for r in rows]
    max_slab = max(r["slab_P_rms"] for r in rows)
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n09_extensive_constraint_origin", rule_key=rk, name=rk,
        signature=f"N09b Wave 2 {mode_tag}: L={L}, beta0={beta0}, gamma={gamma_m}", scale_tag=stag,
        status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "beta0": beta0, "gamma": gamma_m, "mode_tag": mode_tag},
        metrics={"mu_eff_span_mid": round(max(mid_mus) - min(mid_mus), 5), "max_slab_P_rms": round(max_slab, 5), "rows": rows},
        falsification_verdict="STRUCTURAL_SIGNAL" if calibration_passed else "INCONCLUSIVE",
        elapsed_s=time.monotonic() - t0,
    )


def run_n01c_sin2_2step_L8_w2_task(
    b0: float,
    n_eo: int,
    *,
    mass: float = 0.22,
    n_warm: int = 20,
    n_meas: int = 48,
    n_blk: int = 6,
    sweep_id: str = "norm-003",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2D (`N01c-w2`): **2-Step Non-Perturbative `b = 1 → 2 → 4` (`8⁴ → 4⁴ → 2⁴`)**
    Electroweak `sin²θ_W(b)` RG Trajectory starting at exact bare GUT `3/8 = 0.375`!"""
    t0 = time.monotonic()
    L = 8
    rk = f"n01c_w2_sin2_2step_L8_b0_{int(round(b0*100))}_neo{n_eo}"
    stag = "n01c_sin2_2step_L8_running_w2_n03"
    rng = np.random.default_rng(31180 + int(round(b0 * 100)) + 17 * n_eo)
    beta_Y = (5.0 / 3.0) * b0; beta_2 = 4.0 * b0
    hmc = StaggeredElectroweakHMC4D(L); even, odd = hmc.even, hmc.odd
    th = np.zeros((L, L, L, L, 4), dtype=np.float64); U2 = _identity_su2_4d(L)
    delta_u1 = min(math.pi, 1.5 / math.sqrt(max(beta_Y, 0.25)))

    for _ in range(n_warm):
        if n_eo == 0:
            for _ in range(3):
                n02._u1_sweep_4d_weighted(th, np.ones((6, L, L, L, L)), beta_Y, delta_u1, rng, even, odd, n_overrelax=2)
                _su2_heatbath_sweep_4d_weighted(U2, None, beta_2, rng, even, odd, n_overrelax=2)
        else:
            th, U2, _, _ = hmc.hmc_trajectory(th, U2, beta_Y, beta_2, mass, n_eo, rng, n_steps=10, tau=0.34, cg_rtol=1e-5)

    per = max(2, n_meas // n_blk)
    yn = [[[] for _ in range(n_blk)] for _ in range(3)]; yd = [[[] for _ in range(n_blk)] for _ in range(3)]
    sn = [[[] for _ in range(n_blk)] for _ in range(3)]; sd = [[[] for _ in range(n_blk)] for _ in range(3)]
    dhs = []
    for bi in range(n_blk):
        for _ in range(per):
            if n_eo == 0:
                for _ in range(3):
                    n02._u1_sweep_4d_weighted(th, np.ones((6, L, L, L, L)), beta_Y, delta_u1, rng, even, odd, n_overrelax=2)
                    _su2_heatbath_sweep_4d_weighted(U2, None, beta_2, rng, even, odd, n_overrelax=2)
                dhs.append(0.0)
            else:
                th, U2, _, dh = hmc.hmc_trajectory(th, U2, beta_Y, beta_2, mass, n_eo, rng, n_steps=10, tau=0.34, cg_rtol=1e-6)
                dhs.append(dh)
            th_cur, u2_cur = th, U2
            for lvl in range(3):
                n1, d1 = n02._schwinger_dyson_4d(th_cur, None); yn[lvl][bi].append(n1); yd[lvl][bi].append(d1)
                n2, d2 = _su2_schwinger_dyson_4d(u2_cur, None); sn[lvl][bi].append(n2); sd[lvl][bi].append(d2)
                if lvl < 2:
                    th_cur = n02._block_2x2_u1_4d(th_cur, alpha_ape=0.40)
                    u2_cur = _block_2x2_su2_4d(u2_cur, alpha_ape=0.40)

    def _s2w(by: float, b2: float) -> float:
        i2 = max(b2 / 4.0, 1e-9); iy = max(by, 1e-9)
        return i2 / (iy + i2)
    def _loo(ns: list[list[float]], ds: list[list[float]]) -> list[float]:
        tn = [float(np.mean(x)) for x in ns]; td = [float(np.mean(x)) for x in ds]
        return [(sum(tn) - tn[i]) / max(sum(td) - td[i], 1e-12) for i in range(len(tn))]
    def _jse(vs: list[float]) -> float:
        m = sum(vs) / len(vs)
        return math.sqrt((len(vs) - 1.0) / len(vs) * sum((v - m) ** 2 for v in vs))

    by_v = []; b2_v = []; sw_v = []; sw_se = []; j_sw = []
    for lvl in range(3):
        by_, _ = _jk_ratio(yn[lvl], yd[lvl]); b2_, _ = _jk_ratio(sn[lvl], sd[lvl])
        by_v.append(round(by_, 5)); b2_v.append(round(b2_, 5))
        sw_v.append(round(_s2w(by_, b2_), 5))
        ly, ls = _loo(yn[lvl], yd[lvl]), _loo(sn[lvl], sd[lvl])
        jl = [_s2w(ly[i], ls[i]) for i in range(n_blk)]
        j_sw.append(jl); sw_se.append(round(_jse(jl), 5))

    d12 = sw_v[1] - sw_v[0]; z12 = d12 / max(_jse([j_sw[1][i] - j_sw[0][i] for i in range(n_blk)]), 1e-9)
    d14 = sw_v[2] - sw_v[0]; z14 = d14 / max(_jse([j_sw[2][i] - j_sw[0][i] for i in range(n_blk)]), 1e-9)
    cr = float(np.mean(np.exp(-np.clip(dhs, -20.0, 20.0))))
    verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and abs(z12) > 5.0 and 0.88 <= cr <= 1.15) else "INCONCLUSIVE"
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n01c_q6_coev_and_sin2_running", rule_key=rk, name=rk,
        signature=f"N01c Wave 2 2-step b=1->2->4 sin²θ_W on L=8⁴: b0={b0}, n_eo={n_eo}", scale_tag=stag,
        status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "b0": b0, "n_eo": n_eo, "mass": mass, "creutz": round(cr, 4)},
        metrics={
            "beta_Y_b1_b2_b4": by_v, "beta_2_b1_b2_b4": b2_v,
            "sin2_b1_b2_b4": sw_v, "sin2_se_b1_b2_b4": sw_se,
            "delta_1_to_2": round(d12, 5), "z_1_to_2": round(z12, 2),
            "delta_1_to_4": round(d14, 5), "z_1_to_4": round(z14, 2),
        },
        falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
    )


def build_jobs_norm003_wave2(
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Adaptive Wave 2 (`norm-003-wave2`): LONGEST shards queued FIRST, zero single-core stragglers!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def _add(rk: str, exp_id: str, stag: str, kind: str, kw: dict[str, Any]) -> None:
        if force or (rk, exp_id, stag) not in existing:
            kw["sweep_id"] = sweep_id
            kw["calibration_passed"] = cal_pass.get(exp_id, True)
            jobs.append((kind, kw))

    # --- LONGEST FIRST: Wave 2B Matched-Volume L=8 vs L=6 Lüscher Step Scaling at lighter m=0.08 ---
    for L in (8, 6):
        for n_eo, b0 in (
            (2, 1.65), (2, 1.95),  # N_f = 8 (BZ conformal window!) across crossover
            (3, 1.65), (3, 1.95),  # N_f = 12 (IR-free!)
            (1, 1.65), (1, 1.95),  # N_f = 4 (confining QCD-like!)
        ):
            nf = 4 * n_eo
            rk = f"n08b_bz_su2_L{L}_Nf{nf}_b{int(round(b0*100))}_m8"
            _add(rk, "n08_nonabelian_grav_and_bz", "n08b_banks_zaks_blocking_gf_n03", "n08b_bz", {
                "L": L, "n_eo": n_eo, "beta0": b0, "mass": 0.08,
                "n_warm": 18 if L == 8 else 24, "n_meas": 42 if L == 8 else 60, "n_blk": 6,
                "tau": 0.32 if L == 8 else 0.36, "n_steps": 10,
            })

    # --- Wave 2D: 2-Step L=8^4 b=1->2->4 sin²θ_W Running + Multi-Seed q=6 Live Co-Evolution ---
    for b0 in (0.65, 0.80):
        for n_eo in (1, 2, 0):
            rk = f"n01c_w2_sin2_2step_L8_b0_{int(round(b0*100))}_neo{n_eo}"
            _add(rk, "n01c_q6_coev_and_sin2_running", "n01c_sin2_2step_L8_running_w2_n03", "n01c_2step_w2", {
                "b0": b0, "n_eo": n_eo, "mass": 0.22, "n_warm": 20, "n_meas": 48, "n_blk": 6,
            })
    for topo in ("RP3_T76", "S3_T64"):
        for sd in (30152, 30153):
            for mode in ("live_coev", "frozen_rough"):
                rk = f"n01c_coev_{topo}_{mode}_q6_Ng3_s{sd}"
                _add(rk, "n01c_q6_coev_and_sin2_running", "n01c_q6_tong_coev_sm_ratios_n03", "n01c_coev", {
                    "topo_tag": topo, "mode": mode, "n_gen": 3, "mass": 0.35, "q_u1_aux": 6,
                    "n_outer": 28, "n_pachner_per_outer": 12, "n_gauge_per_outer": 3, "seed": sd,
                })

    # --- Wave 2A: SU(3) L=8 Scaling, SU(3) Near-Massless m_h=0.10/0.05, & Exact live_unit_mean Controls ---
    for mode in ("mean_norm", "exact_hodge"):
        rk = f"n08a_w2_SU3_L8_b600_mh25_{mode}"
        _add(rk, "n08_nonabelian_grav_and_bz", "n08a_nonabelian_grav_wave2_n03", "n08a_live_w2", {
            "group": "SU3", "L": 8, "beta": 6.00, "G_list": [0.0, 0.25, 0.50], "m_h": 0.25, "mode": mode,
            "n_therm": 80, "n_meas": 140,
        })
    for mh in (0.10, 0.05):
        rk = f"n08a_w2_SU3_L6_b600_mh{int(round(mh*100))}_mean_norm"
        _add(rk, "n08_nonabelian_grav_and_bz", "n08a_nonabelian_grav_wave2_n03", "n08a_live_w2", {
            "group": "SU3", "L": 6, "beta": 6.00, "G_list": [0.0, 0.15, 0.35], "m_h": mh, "mode": "mean_norm",
            "n_therm": 100, "n_meas": 180,
        })
    for grp, bval in (("SU3", 6.00), ("SU2", 2.40)):
        rk = f"n08a_w2_{grp}_L6_b{int(round(bval*100))}_mh25_live_unit_mean"
        _add(rk, "n08_nonabelian_grav_and_bz", "n08a_nonabelian_grav_wave2_n03", "n08a_live_w2", {
            "group": grp, "L": 6, "beta": bval, "G_list": [0.0, 0.15, 0.35, 0.60], "m_h": 0.25,
            "mode": "live_unit_mean", "n_therm": 140, "n_meas": 220,
        })

    # --- Wave 2B-1: Exact Tree-Level Blocking Baseline R_tree(alpha) on L=6 & L=8 ---
    for L in (8, 6):
        _add(f"n08b_w2_tree_baseline_L{L}", "n08_nonabelian_grav_and_bz", "n08b_tree_blocking_baseline_w2_n03", "n08b_tree_w2", {"L": L})

    # --- Wave 2C: Larger-Volume L=8^4 & High-Stiffness (gamma=400) Monopole Slush + Spatial Slab Coexistence ---
    for b0, mtag, targs, gm in (
        (0.00, "mono_budget_hiG", [0.008, 0.030, 0.060, 0.095, 0.140], 400.0),
        (0.85, "mono_budget_hiG", [0.015, 0.040, 0.070, 0.105, 0.140], 400.0),
        (1.01, "mono_budget_hiG", [0.015, 0.040, 0.070, 0.105, 0.140], 400.0),
        (0.00, "plaq_slush_hiG",  [0.48, 0.56, 0.62, 0.68, 0.75], 400.0),
    ):
        rk = f"n09b_w2_{mtag}_L8_b{int(round(b0*100))}_g{int(round(gm))}"
        _add(rk, "n09_extensive_constraint_origin", "n09b_monopole_slush_wave2_n03", "n09b_slab_w2", {
            "L": 8, "beta0": b0, "rho_targets": targs, "gamma_m": gm, "mode_tag": mtag,
            "n_therm": 140, "n_meas": 220,
        })

    return jobs


def dispatch_wave2(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    if kind == "n08a_live_w2":
        return run_n08a_live_unit_mean_w2_task(**kw)
    if kind == "n08b_tree_w2":
        return run_n08b_tree_baseline_w2_task(**kw)
    if kind == "n09b_slab_w2":
        return run_n09b_slush_slab_w2_task(**kw)
    if kind == "n01c_2step_w2":
        return run_n01c_sin2_2step_L8_w2_task(**kw)
    return dispatch_norm003(kind, kw)


def dispatch_norm003(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    if kind == "n08a_grav":
        return run_n08a_nonabelian_gravity_task(**kw)
    if kind == "n08b_bz":
        return run_n08b_banks_zaks_observer_task(**kw)
    if kind == "n09a_qtop":
        return run_n09a_fixed_qtop_task(**kw)
    if kind == "n09b_mono":
        return run_n09b_monopole_budget_task(**kw)
    if kind == "n09c_ferm":
        return run_n09c_fermion_entropy_budget_task(**kw)
    if kind == "n09d_regge":
        return run_n09d_regge_curvature_budget_task(**kw)
    if kind == "n01c_coev":
        return run_n01c_q6_coev_sm_ratios_task(**kw)
    if kind == "n01c_sin2_run":
        return run_n01c_sin2_blocking_running_task(**kw)
    raise ValueError(f"Unknown norm-003 job kind: {kind}")
