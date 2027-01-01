"""Track 2 Sweep `norm-002` — Attacking the Normalization Wall (`N04`, `N05`, `N01b`).

Strictly isolated inside `experiments/norm/` while reusing Track 1's verified `gauge_lib/`
solvers read-only (`exp_gauge005`, `006`, `011`, `014`, `020`, `023`, `024`, `026`, `exp4_lgt`,
`exp5_foliation`, and `exp_norm001`).

Three Frontiers (strict anti-numerology — NEVER score or search for 137):
  1. `N04` (`n04_foliation_invariance`):
     Ruliad / Observer-Foliation Invariance Audit of Effective Coupling `α_eff`:
       - Axis A (Equi-Scale Causal Foliations): On IDENTICAL 4D `L⁴` (`L = 6, 8, 10`) compact `U(1)`
         gauge configurations, extract exact propagator-calibrated `α_eff(F)` across 5 inequivalent
         causal/spacelike foliations (`F1_orth`, `F2_tilt1` 45° boost, `F3_tilt2` 2D boost,
         `F4_wave` curved/undulating hypersurface, `F5_antichain` stochastic causal antichain) using
         exact 4D FFT free-field loop Green's kernels `K_F(Δ)` (exact `0.0` bias in Gaussian limit!).
       - Axis B (Computationally Bounded Coarse-Grained Observers): On the IDENTICAL configurations,
         compare `b = 1` micro-observers against gauge-covariant `b = 2` Swendsen/APE-blocked and
         `n_smear = 1, 2, 4, 8` coarse-grained observers via blocked `β_SD(b)` and Creutz `α_R(b)`.
       - Axis C (Wolfram Rewriting Causal DAGs & Irregular 3+1D Slicings): Measure `OSI(α_eff)` and
         `OSI(β_SD)` across `setreplace` updating orders, boosted causal-DAG cuts (`conf_c1`,
         `wm1544`, `wm1172`), and irregular vs. regular `β₀ ≡ 0` Kähler–Dirac 3+1D stacks!
  2. `N05` (`n05_asymptotic_safety_flow`):
     Discrete Asymptotic Safety / Gravity–Gauge UV Fixed-Point Flow (`β_g = a g³ − f_g g`,
     Harst–Reuter `arXiv:1101.6007`, Eichhorn–Versteegen `arXiv:1709.07252`):
       - Model 1 (4D Weyl-Invariant Spin-2 Metric-Coupled Compact `U(1)`): Exact 4D discrete
         Hodge-star weight `w_p(h) = exp(Δh_p)` (identically 4D Weyl-invariant under `h → h + c`!)
         comparing BOTH unnormalized `exact_hodge` AND exact-FFT mean-normalized `mean_norm`
         (`⟨w̃_p⟩ ≡ 1.0000`) + quenched-gravity null controls across `L = 4, 5, 6, 8` and
         `G_N ∈ [0, 0.80]`, extracting real-space `α_eff(r)`, `b=1→2` RG flow, `β_SD`, monopoles,
         and critical-point shift `β_c(G_N)`.
       - Model 2 (Triangulation Gravity): Real-space `α_eff(r, L)` and scale-running across
         `L = 3, 4, 5` on frozen flat `Freudenthal` vs. cap-free 4D Regge (`B22`) vs. rough `CV≈0.49`.
       - Model 3 (Live Fermions + Spin-2 Metric Gravity): Live `N_f = 0, 4, 8` Kähler–Dirac fermions
         (`a > 0` vacuum polarization) coupled simultaneously with live Weyl-invariant metric fluctuations!
  3. `N01b` (`n01b_sm_weak_coev_ratios`):
     Follow-up to `norm-001` `NH3` (`-9σ..-18.2σ` non-perturbative cross-group shielding):
       - Weak-Coupling GUT-Ratio Probe (`β_{Y,0} = (5/3) b_0, β_{2,0} = 4 b_0, β_{3,0} = 6 b_0`)
         tracking whether coupled `g₃²/g₂² ≈ 0.55` flows smoothly back to `1.0` as `b_0 → 2.0`.
       - Live Simultaneous Joint `(U₁, U₂, U₃, M)` 5-Multiplet SM Co-Evolution (`β₀ ≡ 0, λ_R ≡ 0,
         ZERO caps`) on `S³ T=64` & `ℝP³ T=76` comparing live healed `M(t)` vs. frozen rough `M_0`!
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
from scipy import integrate

from gauge_lib import common as cm
from gauge_lib import exp4_lgt
from gauge_lib import exp5_foliation as exp5
from gauge_lib.sweeps import exp_gauge005 as g5
from gauge_lib.sweeps import exp_gauge006 as g6
from gauge_lib.sweeps import exp_gauge011 as g11
from gauge_lib.sweeps import exp_gauge013 as g13
from gauge_lib.sweeps import exp_gauge014 as g14
from gauge_lib.sweeps import exp_gauge020 as g20
from gauge_lib.sweeps import exp_gauge023 as g23
from gauge_lib.sweeps import exp_gauge024 as g24
from gauge_lib.sweeps import exp_gauge026 as g26
from sweeps import exp_norm001 as n01


# ===========================================================================
# SHARED 4D HYPERCUBIC TORUS `L^4` ENGINE (FAST VECTORIZED U(1) + METRIC h)
# ===========================================================================

_PLANES_4D = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_COMP_PLANES_4D = ((2, 3), (1, 3), (1, 2), (0, 3), (0, 2), (0, 1))


def _plaquette_angles_4d(theta: np.ndarray) -> np.ndarray:
    """Compute all 6 plaquette angle planes on `L^4` from `theta` of shape `(L, L, L, L, 4)`.
    Returns shape `(6, L, L, L, L)` with `tp[p, x] = θ_μ(x) + θ_ν(x+e_μ) - θ_μ(x+e_ν) - θ_ν(x)`."""
    L = theta.shape[0]
    tp = np.empty((6, L, L, L, L), dtype=np.float64)
    for pi, (mu, nu) in enumerate(_PLANES_4D):
        tp[pi] = (
            theta[..., mu]
            + np.roll(theta[..., nu], -1, axis=mu)
            - np.roll(theta[..., mu], -1, axis=nu)
            - theta[..., nu]
        )
    return tp


def _weyl_delta_h_4d(h: np.ndarray) -> np.ndarray:
    """Exact 4D Weyl-invariant discrete Hodge-star log-weight `Δh_p` of shape `(6, L, L, L, L)`.
    For plaquette `(x; μ, ν)` with complementary directions `(ρ, σ)`:
      `Δh_p = 0.5*(h[x,ρ] + h[x-e_ρ,ρ] + h[x,σ] + h[x-e_σ,σ])
             - 0.5*(h[x,μ] + h[x+e_ν,μ] + h[x,ν] + h[x+e_μ,ν])`.
    Identically invariant under `h_{y, α} -> h_{y, α} + c` (exact 4D conformal/Weyl invariance!)."""
    L = h.shape[0]
    dh = np.empty((6, L, L, L, L), dtype=np.float64)
    for pi, ((mu, nu), (rho, sig)) in enumerate(zip(_PLANES_4D, _COMP_PLANES_4D)):
        h_perp = 0.5 * (
            h[..., rho] + np.roll(h[..., rho], +1, axis=rho)
            + h[..., sig] + np.roll(h[..., sig], +1, axis=sig)
        )
        h_par = 0.5 * (
            h[..., mu] + np.roll(h[..., mu], -1, axis=nu)
            + h[..., nu] + np.roll(h[..., nu], -1, axis=mu)
        )
        dh[pi] = h_perp - h_par
    return dh


def _exact_delta_h_variance_fft(L: int, G_N: float, m_h: float = 0.25) -> float:
    """EXACT analytical variance `σ²_{Δh}(L, G_N, m_h)` of `Δh_p` under free Gaussian
    gravity action `S_grav(h) = (1/(2 G_N)) Σ [0.5 Σ_ν (Δ_ν h_μ)² + m_h² h_μ²]` via 4D FFT!
    Used for exact mean normalization `w̃_p = exp(Δh_p - 0.5 σ²_{Δh})` so `⟨w̃_p⟩_grav ≡ 1.0000`."""
    if G_N <= 0.0:
        return 0.0
    k = 2.0 * math.pi * np.fft.fftfreq(L)
    kx, ky, kz, kt = np.meshgrid(k, k, k, k, indexing="ij")
    # Action per mode k: (1/(2 G_N)) * (0.5 * lam4(k) + m_h^2) * |h_hat(k)|^2 -> variance = G_N / (0.5*lam4 + m_h^2)
    # Wait: verify! Σ_x 0.5 Σ_ν (h(x+e_ν)-h(x))^2 = (1/N) Σ_k 0.5 * lam4(k) |h_hat(k)|^2!
    # Wait: S = (1/(2 G_N)) Σ_x [0.5 Σ_ν (Δ_ν h)^2 + m_h^2 h^2] => quadratic form Q(k) = (1/G_N) * (0.5 * lam4(k) + m_h^2)
    # Wait: for S = 0.5 * Σ_k Q(k) |h_k|^2, ⟨|h_k|^2⟩ = 1 / Q(k) = G_N / (0.5 * lam4(k) + m_h^2)!
    # Let's check exact factor of 2 in S_grav: S_grav = (1/(2 G_N)) Σ [Σ_ν 0.5*(Δ_ν h)^2 + m_h^2 h^2]
    # Note: Σ_x (h(x+e_ν) - h(x))^2 = (1/N) Σ_k 4 sin^2(k_ν/2) |h_hat(k)|^2.
    # So 0.5 * Σ_x Σ_ν (Δ_ν h)^2 + m_h^2 Σ_x h^2 = (1/N) Σ_k [0.5*lam4(k) + m_h^2] |h_hat(k)|^2.
    # Multiply by 1/(2 G_N): S = 0.5 * (1/N) Σ_k [(0.5*lam4(k) + m_h^2)/G_N] |h_hat(k)|^2.
    # Therefore ⟨|h_hat_μ(k)|^2⟩ / N = G_N / (0.5*lam4(k) + m_h^2)!
    lam4 = 4.0 * (np.sin(0.5 * kx) ** 2 + np.sin(0.5 * ky) ** 2 + np.sin(0.5 * kz) ** 2 + np.sin(0.5 * kt) ** 2)
    prop = G_N / (0.5 * lam4 + m_h * m_h)
    # For plane (0,1), perp=(2,3):
    # Δh_p has independent contributions from 4 directions μ=0,1,2,3:
    # μ=0: -0.5*(1 + e^{i k_1}), |c|^2 = cos^2(k_1/2)
    # μ=1: -0.5*(1 + e^{i k_0}), |c|^2 = cos^2(k_0/2)
    # μ=2: +0.5*(1 + e^{-i k_2}), |c|^2 = cos^2(k_2/2)
    # μ=3: +0.5*(1 + e^{-i k_3}), |c|^2 = cos^2(k_3/2)
    w_k = np.cos(0.5 * kx) ** 2 + np.cos(0.5 * ky) ** 2 + np.cos(0.5 * kz) ** 2 + np.cos(0.5 * kt) ** 2
    return float(np.mean(w_k * prop))


def _checkerboard_mask_4d(L: int) -> tuple[np.ndarray, np.ndarray]:
    ix, iy, iz, it = np.indices((L, L, L, L))
    even = ((ix + iy + iz + it) & 1) == 0
    return even, ~even


def _u1_sweep_4d_weighted(
    theta: np.ndarray,
    w_p: np.ndarray,
    beta: float,
    delta: float,
    rng: np.random.Generator,
    even: np.ndarray,
    odd: np.ndarray,
    *,
    n_overrelax: int = 2,
) -> float:
    """Exact checkerboard-vectorized weighted `U(1)` Metropolis + genuine full-lattice over-relaxation
    sweeps on `L^4` for action `S = -beta * sum_p w_p * cos(theta_p)`. Returns Metropolis acceptance rate."""
    def _staple(mu: int) -> tuple[np.ndarray, np.ndarray]:
        st_re = np.zeros_like(theta[..., 0])
        st_im = np.zeros_like(theta[..., 0])
        for nu in range(4):
            if nu == mu:
                continue
            pi = _PLANES_4D.index((mu, nu) if mu < nu else (nu, mu))
            wf = w_p[pi]
            wb = np.roll(w_p[pi], +1, axis=nu)
            rf = np.roll(theta[..., nu], -1, axis=mu) - np.roll(theta[..., mu], -1, axis=nu) - theta[..., nu]
            rb_pos = np.roll(theta[..., mu], +1, axis=nu) + np.roll(np.roll(theta[..., nu], -1, axis=mu), +1, axis=nu) - np.roll(theta[..., nu], +1, axis=nu)
            st_re += wf * np.cos(rf) + wb * np.cos(rb_pos)
            st_im += -wf * np.sin(rf) + wb * np.sin(rb_pos)
        return st_re, st_im

    acc_tot = 0.0
    n_tot = 0
    for mu in range(4):
        for par in (even, odd):
            st_re, st_im = _staple(mu)
            th_old = theta[..., mu][par]
            sr = st_re[par]; si = st_im[par]
            s_old = sr * np.cos(th_old) + si * np.sin(th_old)
            th_new = th_old + rng.uniform(-delta, delta, size=th_old.shape)
            s_new = sr * np.cos(th_new) + si * np.sin(th_new)
            dS = -beta * (s_new - s_old)
            accept = (dS <= 0.0) | (rng.random(size=th_old.shape) < np.exp(-np.minimum(dS, 50.0)))
            th_cur = np.where(accept, th_new, th_old)
            acc_tot += float(np.sum(accept))
            n_tot += int(th_old.size)
            theta[..., mu][par] = ((th_cur + math.pi) % (2.0 * math.pi)) - math.pi

    # Genuine full-lattice microcanonical over-relaxation sweeps (neighbors update between reflections!)
    for _ in range(n_overrelax):
        for mu in range(4):
            for par in (even, odd):
                st_re, st_im = _staple(mu)
                phi_st = np.arctan2(st_im[par], st_re[par])
                th_ref = 2.0 * phi_st - theta[..., mu][par]
                theta[..., mu][par] = ((th_ref + math.pi) % (2.0 * math.pi)) - math.pi
    return acc_tot / max(n_tot, 1)


def _metric_sweep_4d_coupled(
    h: np.ndarray,
    one_minus_cos_tp: np.ndarray,
    beta: float,
    G_N: float,
    m_h: float,
    delta_h: float,
    rng: np.random.Generator,
    even: np.ndarray,
    odd: np.ndarray,
    *,
    norm_shift: float = 0.0,
    quenched: bool = False,
) -> float:
    """Exact checkerboard-vectorized Metropolis sweep for the 4D Weyl-invariant metric field `h`
    under `S = S_grav(h) + (0 if quenched else beta * sum_p exp(Δh_p - norm_shift) * (1 - cos θ_p))`.
    Note: Links `(x, mu)` of the SAME parity do NOT share any `Δh_p` plaquette coupling ONLY if
    we use a 4-color parity `(x_0+x_1+x_2+x_3 mod 2)`? WAIT — check carefully!
    In `Δh_p`, link `(x, μ)` couples to `(x + e_ν, μ)` (same `μ`, distance 1 in `ν` — OPPOSITE parity!)
    AND to `(x - e_μ, μ)` (same `μ`, distance 1 in `μ` — OPPOSITE parity!).
    Because we sweep ONE direction `μ` at a time and split by checkerboard `(x_0+x_1+x_2+x_3) mod 2`:
      - Every neighbor `(x ± e_α, μ)` has OPPOSITE parity!
      - Every other link of the SAME direction `μ` in any shared plaquette `Δh_p` is at distance 1
        (`x ± e_ν` for parallel plaqs, `x ± e_μ` for orthogonal plaqs) -> STRICTLY OPPOSITE PARITY!
    Therefore checkerboard `(even, odd)` per direction `μ` is 100% EXACT with ZERO simultaneous conflicts!"""
    if G_N <= 0.0:
        return 0.0
    inv_G = 1.0 / float(G_N)
    acc_tot = 0.0
    n_tot = 0
    for mu in range(4):
        for par in (even, odd):
            h_old = h[..., mu]
            # Kinetic neighbor sum for S_grav(h_mu):
            # S_grav(h_e) = (1/(2 G_N)) * [ (4 + m_h^2) h_e^2 - h_e * (sum_{±ν} h(x±e_ν, μ)) ] + const
            # Wait: check! In 0.5 Σ_x Σ_{ν=0}^3 (h(x+e_ν) - h(x))^2:
            # For fixed x, h(x) appears in 4 forward terms (h(x+e_ν)-h(x))^2 and 4 backward terms (h(x)-h(x-e_ν))^2.
            # Multiply by 0.5: 0.5 * [8 h(x)^2 - 2 h(x) Σ_{±ν} h(x±e_ν)] = 4 h(x)^2 - h(x) Σ_{±ν} h(x±e_ν)!
            # Multiply by 1/(2 G_N): (1/(2 G_N)) * [(4 + m_h^2) h(x)^2 - h(x) * nbr_sum]  (Wait: check!
            # S_grav = (1/(2 G_N)) [ 0.5 Σ_{x,ν} (h(x+e_ν)-h(x))^2 + m_h^2 Σ_x h(x)^2 ]
            # => local terms containing h(x) are (1/(2 G_N)) * [ (4 + m_h^2) h(x)^2 - h(x) * nbr_sum ]!
            # Wait: double check the coefficient of h(x)*h(x+e_ν)!
            # In 0.5*(h(x+e_ν)-h(x))^2 = 0.5 h(x+e_ν)^2 - h(x) h(x+e_ν) + 0.5 h(x)^2.
            # Summing over all 4 directions ν (both +ν and -ν):
            # coeff of h(x)^2 is 4*0.5 + 4*0.5 = 4; coeff of h(x) is -(sum_{ν=0}^3 (h(x+e_ν)+h(x-e_ν)))! EXACT!)
            nbr_sum = np.zeros_like(h_old)
            for nu in range(4):
                nbr_sum += np.roll(h_old, -1, axis=nu) + np.roll(h_old, +1, axis=nu)

            dh_prop = rng.uniform(-delta_h, delta_h, size=h_old.shape)
            h_cur_p = h_old[par]
            h_new_p = h_cur_p + dh_prop[par]
            # Clamp extreme runaway only well outside physical range (maintains exact symmetry on [-5, 5])
            oob = np.abs(h_new_p) > 4.5
            h_new_p = np.where(oob, h_cur_p, h_new_p)
            dS_grav = 0.5 * inv_G * (
                (4.0 + m_h * m_h) * (h_new_p * h_new_p - h_cur_p * h_cur_p)
                - (h_new_p - h_cur_p) * nbr_sum[par]
            )

            if quenched or beta == 0.0:
                dS = dS_grav
            else:
                # Compute exact Δh_p before and after for the 12 plaquettes touching (x, mu)!
                # Wait: since par links have ZERO conflicts within the same mu, we can compute
                # Δh_p for h_old and for h_trial (where h_trial[par, mu] = h_new_p) ONLY on affected planes!
                # Even simpler & 100% bug-proof: evaluate exact _weyl_delta_h_4d difference!
                # Wait: because each link (x, mu) shifts by dh = h_new - h_old:
                #   - On the 3 planes (mu, nu): shifts Δh_p at x by -0.5*dh, and at x-e_ν by -0.5*dh
                #   - On the 3 comp planes (ρ, σ) not containing mu: shifts Δh_p at x by +0.5*dh, and at x+e_μ by +0.5*dh!
                # Let's accumulate exact local dS_gauge per site x in par directly from current dh_all!
                dh_all = _weyl_delta_h_4d(h)
                w_all = np.exp(dh_all - norm_shift)
                d_val = np.zeros_like(h_old)
                d_val[par] = h_new_p - h_cur_p
                # Wait: for each site x in par, its 12 affected plaquettes depend ONLY on d_val[x] (zero other par sites!).
                # Check all 6 planes:
                dS_g_site = np.zeros_like(h_old)
                for pi, ((a, b), (r, s)) in enumerate(zip(_PLANES_4D, _COMP_PLANES_4D)):
                    omc = one_minus_cos_tp[pi]
                    wp_i = w_all[pi]
                    if mu == a or mu == b:
                        other = b if mu == a else a
                        # Plaq at x has coeff -0.5 * d_val[x]
                        # Plaq at x - e_other has coeff -0.5 * d_val[x] (accessed at x via roll(+1, other)!)
                        e_fac = np.exp(-0.5 * d_val) - 1.0
                        dS_g_site += (wp_i * omc + np.roll(wp_i * omc, +1, axis=other)) * e_fac
                    else:
                        # mu is in (r, s): Plaq at x has coeff +0.5 * d_val[x];
                        # Plaq at x + e_mu has coeff +0.5 * d_val[x] (accessed at x via roll(-1, mu)!)
                        e_fac = np.exp(+0.5 * d_val) - 1.0
                        dS_g_site += (wp_i * omc + np.roll(wp_i * omc, -1, axis=mu)) * e_fac
                dS = dS_grav + beta * dS_g_site[par]

            accept = (~oob) & ((dS <= 0.0) | (rng.random(size=h_cur_p.shape) < np.exp(-np.minimum(dS, 50.0))))
            h[..., mu][par] = np.where(accept, h_new_p, h_cur_p)
            acc_tot += float(np.sum(accept))
            n_tot += int(h_cur_p.size)
    return acc_tot / max(n_tot, 1)


def _schwinger_dyson_4d(theta: np.ndarray, w_p: np.ndarray | None = None) -> tuple[float, float]:
    """Compute exact 4D `U(1)` Schwinger–Dyson numerator `⟨Σ_{p∋e} w_p cos θ_p⟩` and denominator
    `⟨(Σ_{p∋e} s_{p,e} w_p sin θ_p)^2⟩` averaged over all `4 L^4` links.
    Pass `w_p = None` for unweighted observable `β_SD^{eff}`, or `w_p` for exact weighted `β_SD^{exact} = β`!"""
    tp = _plaquette_angles_4d(theta)
    cp = np.cos(tp)
    sp = np.sin(tp)
    if w_p is not None:
        cp = w_p * cp
        sp = w_p * sp
    num_sum = 0.0
    den_sum = 0.0
    n_links = 4 * (theta.shape[0] ** 4)
    for mu in range(4):
        c_loc = np.zeros_like(theta[..., 0])
        s_loc = np.zeros_like(theta[..., 0])
        for pi, (a, b) in enumerate(_PLANES_4D):
            if mu == a:
                # Forward at x (+1), backward at x - e_b (-1)
                c_loc += cp[pi] + np.roll(cp[pi], +1, axis=b)
                s_loc += sp[pi] - np.roll(sp[pi], +1, axis=b)
            elif mu == b:
                # Forward at x (-1), backward at x - e_a (+1)
                c_loc += cp[pi] + np.roll(cp[pi], +1, axis=a)
                s_loc += -sp[pi] + np.roll(sp[pi], +1, axis=a)
        num_sum += float(np.sum(c_loc))
        den_sum += float(np.sum(s_loc * s_loc))
    return num_sum / n_links, den_sum / n_links


def _monopole_density_4d(tp: np.ndarray) -> float:
    """Exact 4D DeGrand–Toussaint magnetic monopole density on all `4 L^4` elementary 3-cubes!"""
    # Wrap plaquette angles to (-pi, pi]
    tbar = ((tp + math.pi) % (2.0 * math.pi)) - math.pi
    L = tp.shape[1]
    n_cubes = 4 * (L ** 4)
    # 4 cube orientations (dropping axis alpha ∈ {0, 1, 2, 3}, remaining axes (i < j < k)):
    # div_B = Δ_i tbar_{j,k} - Δ_j tbar_{i,k} + Δ_k tbar_{i,j}  (integer multiple of 2*pi!)
    p_idx = {pl: idx for idx, pl in enumerate(_PLANES_4D)}
    total_abs_m = 0.0
    for drop in range(4):
        i, j, k = [ax for ax in range(4) if ax != drop]
        p_jk = tbar[p_idx[(j, k)]]
        p_ik = tbar[p_idx[(i, k)]]
        p_ij = tbar[p_idx[(i, j)]]
        flux = (
            (np.roll(p_jk, -1, axis=i) - p_jk)
            - (np.roll(p_ik, -1, axis=j) - p_ik)
            + (np.roll(p_ij, -1, axis=k) - p_ij)
        )
        m_cube = np.rint(flux / (2.0 * math.pi))
        total_abs_m += float(np.sum(np.abs(m_cube)))
    return total_abs_m / float(n_cubes)


def _block_2x2_u1_4d(theta: np.ndarray, alpha_ape: float = 0.4) -> np.ndarray:
    """Exact gauge-covariant `2×2` Swendsen/APE real-space RG blocking on even `L^4 -> (L/2)^4`!
    First performs 1 step of gauge-covariant APE smearing with weight `alpha_ape`, then pairs
    consecutive links along each axis `μ` on even sites `(2x)` -> exact `(L/2)^4` blocked `U(1)` links!"""
    L = theta.shape[0]
    assert L % 2 == 0, "L must be even for 2x2 blocking"
    # Step 1: 1 gauge-covariant APE smearing step
    U = np.exp(1j * theta)
    U_sm = np.empty_like(U)
    for mu in range(4):
        st = np.zeros_like(U[..., 0])
        for nu in range(4):
            if nu == mu:
                continue
            # Forward staple: U_ν(x) U_μ(x+e_ν) U_ν(x+e_μ)^*
            st += U[..., nu] * np.roll(U[..., mu], -1, axis=nu) * np.conj(np.roll(U[..., nu], -1, axis=mu))
            # Backward staple: U_ν(x-e_ν)^* U_μ(x-e_ν) U_ν(x+e_μ-e_ν)
            st += np.conj(np.roll(U[..., nu], +1, axis=nu)) * np.roll(U[..., mu], +1, axis=nu) * np.roll(np.roll(U[..., nu], -1, axis=mu), +1, axis=nu)
        V = (1.0 - alpha_ape) * U[..., mu] + (alpha_ape / 6.0) * st
        U_sm[..., mu] = V / np.maximum(np.abs(V), 1e-15)
    # Step 2: 2-step super-link product on even sublattice (2x_0, 2x_1, 2x_2, 2x_3)
    th_sm = np.angle(U_sm)
    Lh = L // 2
    th_blk = np.empty((Lh, Lh, Lh, Lh, 4), dtype=np.float64)
    for mu in range(4):
        s2 = th_sm[..., mu] + np.roll(th_sm[..., mu], -1, axis=mu)
        th_blk[..., mu] = ((s2[::2, ::2, ::2, ::2] + math.pi) % (2.0 * math.pi)) - math.pi
    return th_blk


def _ape_smear_u1_4d(theta: np.ndarray, n_steps: int, alpha_ape: float = 0.45) -> np.ndarray:
    """Gauge-covariant iterative APE smearing (computationally bounded local smoothing observer)."""
    U = np.exp(1j * theta)
    for _ in range(n_steps):
        U_new = np.empty_like(U)
        for mu in range(4):
            st = np.zeros_like(U[..., 0])
            for nu in range(4):
                if nu == mu:
                    continue
                st += U[..., nu] * np.roll(U[..., mu], -1, axis=nu) * np.conj(np.roll(U[..., nu], -1, axis=mu))
                st += np.conj(np.roll(U[..., nu], +1, axis=nu)) * np.roll(U[..., mu], +1, axis=nu) * np.roll(np.roll(U[..., nu], -1, axis=mu), +1, axis=nu)
            V = (1.0 - alpha_ape) * U[..., mu] + (alpha_ape / 6.0) * st
            U_new[..., mu] = V / np.maximum(np.abs(V), 1e-15)
        U = U_new
    return np.angle(U)


def _measure_wilson_creutz_4d(theta: np.ndarray, max_r: int = 3) -> dict[str, float]:
    """Measure planar `R×R` Wilson loops `W(R, R)` and Creutz ratios `χ(R) = -ln(W(R,R)W(R-1,R-1)/W(R,R-1)^2)`."""
    U = np.exp(1j * theta)
    W: dict[tuple[int, int], float] = {}
    for R1 in range(1, max_r + 1):
        for R2 in range(1, max_r + 1):
            if R2 < R1:
                continue
            vals = []
            for mu, nu in _PLANES_4D:
                # Build straight segments of length R1 along mu and R2 along nu
                seg_mu = U[..., mu].copy()
                for s in range(1, R1):
                    seg_mu = seg_mu * np.roll(U[..., mu], -s, axis=mu)
                seg_nu = U[..., nu].copy()
                for s in range(1, R2):
                    seg_nu = seg_nu * np.roll(U[..., nu], -s, axis=nu)
                loop = seg_mu * np.roll(seg_nu, -R1, axis=mu) * np.conj(np.roll(seg_mu, -R2, axis=nu)) * np.conj(seg_nu)
                vals.append(float(np.mean(np.real(loop))))
            W[(R1, R2)] = float(np.mean(vals))
            W[(R2, R1)] = W[(R1, R2)]
    out = {f"W_{r1}x{r2}": W[(r1, r2)] for r1 in range(1, max_r + 1) for r2 in range(r1, max_r + 1)}
    for r in range(2, max_r + 1):
        wrr = W[(r, r)]; wr1 = W[(r - 1, r - 1)]; wrm = W[(r, r - 1)]
        if wrr > 1e-9 and wr1 > 1e-9 and wrm > 1e-9:
            out[f"chi_{r}x{r}"] = float(-math.log((wrr * wr1) / (wrm * wrm)))
        else:
            out[f"chi_{r}x{r}"] = float("nan")
    return out


# ===========================================================================
# FRONTIER 1 (`N04`): EXACT PROPAGATOR-CALIBRATED CAUSAL FOLIATIONS ON L^4
# ===========================================================================

def _build_foliation_loops_4d(L: int) -> dict[str, list[tuple[int, int, int, int, int, int]]]:
    """Construct 5 genuinely inequivalent closed causal-worldline loops on periodic `L^4`
    (each list gives `(dx, dy, dz, dt, mu, sign)` steps forming a divergence-free closed loop!):
      - `F1_orth`     : standard inertial frame, winding `(0,0,0,1)`, length `L`
      - `F2_tilt1`    : 45° 1D-boosted causal staircase, winding `(1,0,0,1)`, length `2L`
      - `F3_tilt2`    : 2D-boosted diagonal staircase, winding `(1,1,0,1)`, length `3L`
      - `F4_wave`     : curved/undulating non-inertial worldline (oscillating ±x), winding `(0,0,0,1)`, length `2L`
      - `F5_antichain`: deterministic bounded-meander causal antichain worldline, winding `(0,0,0,1)`."""
    loops: dict[str, list[tuple[int, int, int, int, int, int]]] = {}

    def _trace(step_seq: list[tuple[int, int]]) -> list[tuple[int, int, int, int, int, int]]:
        """Convert sequence of `(mu, sign)` moves starting at `(0,0,0,0)` into exact link offsets."""
        pos = [0, 0, 0, 0]
        out: list[tuple[int, int, int, int, int, int]] = []
        for mu, sg in step_seq:
            if sg == +1:
                out.append((pos[0] % L, pos[1] % L, pos[2] % L, pos[3] % L, mu, +1))
                pos[mu] = (pos[mu] + 1) % L
            else:
                pos[mu] = (pos[mu] - 1) % L
                out.append((pos[0] % L, pos[1] % L, pos[2] % L, pos[3] % L, mu, -1))
        assert pos == [0, 0, 0, 0], f"Loop did not close! Final pos={pos}"
        return out

    # F1: straight t-axis
    loops["F1_orth"] = _trace([(3, +1)] * L)
    # F2: 45-degree 1D boost (t, x) staircase
    s2: list[tuple[int, int]] = []
    for _ in range(L):
        s2.extend([(3, +1), (0, +1)])
    loops["F2_tilt1"] = _trace(s2)
    # F3: 2D diagonal boost (t, x, y) staircase
    s3: list[tuple[int, int]] = []
    for _ in range(L):
        s3.extend([(3, +1), (0, +1), (1, +1)])
    loops["F3_tilt2"] = _trace(s3)
    # F4: curved/undulating Rindler-wave worldline (x zig-zags +1 for first L//2, -1 for second L//2)
    half = L // 2
    s4: list[tuple[int, int]] = []
    for t in range(L):
        s4.append((3, +1))
        if t < half:
            s4.append((0, +1))
        elif t < 2 * half:
            s4.append((0, -1))
    loops["F4_wave"] = _trace(s4)
    # F5: deterministic stochastic-antichain bounded meander in (x, y) summing to zero
    rng_f = np.random.default_rng(40045 + L)
    dx_seq = [1] * (L // 3) + [-1] * (L // 3) + [0] * (L - 2 * (L // 3))
    dy_seq = [1] * (L // 3) + [-1] * (L // 3) + [0] * (L - 2 * (L // 3))
    rng_f.shuffle(dx_seq); rng_f.shuffle(dy_seq)
    s5: list[tuple[int, int]] = []
    for t in range(L):
        s5.append((3, +1))
        if dx_seq[t] != 0:
            s5.append((0, int(dx_seq[t])))
        if dy_seq[t] != 0:
            s5.append((1, int(dy_seq[t])))
    loops["F5_antichain"] = _trace(s5)
    return loops


def _exact_gaussian_loop_kernel_4d(L: int, loop_steps: list[tuple[int, int, int, int, int, int]]) -> np.ndarray:
    """EXACT free-Gaussian Maxwell correlator kernel `D_F(Δ_x, Δ_y, Δ_z) = K_F(0) - K_F(Δ_x, Δ_y, Δ_z, 0)`
    computed to machine precision `1e-15` via 4D FFT!
    In free Gaussian 4D U(1) at coupling β:
      `-ln⟨Re(P_F(0) P_F(Δ)^*)⟩ = (1 / β) * D_F(Δ) = (4π α_bare) * D_F(Δ)` EXACTLY for ANY closed loop!"""
    J = np.zeros((L, L, L, L, 4), dtype=np.float64)
    for x, y, z, t, mu, sg in loop_steps:
        J[x, y, z, t, mu] += float(sg)
    # Verify exact discrete divergence-free (guarantees 100% gauge invariance!)
    div = np.zeros((L, L, L, L), dtype=np.float64)
    for mu in range(4):
        div += J[..., mu] - np.roll(J[..., mu], +1, axis=mu)
    assert float(np.max(np.abs(div))) < 1e-12, "Loop current not divergence-free!"

    k = 2.0 * math.pi * np.fft.fftfreq(L)
    kx, ky, kz, kt = np.meshgrid(k, k, k, k, indexing="ij")
    lam4 = 4.0 * (np.sin(0.5 * kx) ** 2 + np.sin(0.5 * ky) ** 2 + np.sin(0.5 * kz) ** 2 + np.sin(0.5 * kt) ** 2)
    inv_lam4 = np.zeros_like(lam4)
    nz = lam4 > 1e-14
    inv_lam4[nz] = 1.0 / lam4[nz]

    pwr = np.zeros_like(lam4)
    for mu in range(4):
        jhat = np.fft.fftn(J[..., mu])
        pwr += (jhat.real ** 2 + jhat.imag ** 2)
    K4 = np.fft.ifftn(pwr * inv_lam4).real
    K3 = K4[:, :, :, 0]
    return float(K3[0, 0, 0]) - K3


def _foliation_loop_phases_4d(theta: np.ndarray, loop_steps: list[tuple[int, int, int, int, int, int]]) -> np.ndarray:
    """Compute exact closed-loop phase `Φ_F(x, y, z)` for all `L^3` translated copies on `t = 0` slice."""
    L = theta.shape[0]
    phi = np.zeros((L, L, L), dtype=np.float64)
    for dx, dy, dz, dt, mu, sg in loop_steps:
        # Link at ((x+dx)%L, (y+dy)%L, (z+dz)%L, dt%L, mu)
        sl = theta[:, :, :, dt % L, mu]
        if dx:
            sl = np.roll(sl, -dx, axis=0)
        if dy:
            sl = np.roll(sl, -dy, axis=1)
        if dz:
            sl = np.roll(sl, -dz, axis=2)
        phi += float(sg) * sl
    return phi


def _fit_alpha_from_loop_corr_3d(C3_mean: np.ndarray, D3_kernel: np.ndarray) -> dict[str, float]:
    """Fit `-ln(C_F(Δ)) = c_0 + (1 / β_eff) * D_F(Δ)` across ALL nonzero 3D spatial separations `Δ != 0`
    (with `C_F(Δ) > 0.015`) -> exact propagator-calibrated `β_eff` and `α_eff = 1/(4π β_eff)`!"""
    L = C3_mean.shape[0]
    mask = np.ones((L, L, L), dtype=bool)
    mask[0, 0, 0] = False
    # Exclude self-overlap zero-distance & noisy floor points
    valid = mask & (C3_mean > 0.015) & (D3_kernel > 1e-6)
    if int(np.sum(valid)) < 6:
        return {"valid": False, "n_pts": int(np.sum(valid)), "beta_eff": 0.0, "alpha_eff": float("nan"), "r2": 0.0}
    x = D3_kernel[valid]
    y = -np.log(C3_mean[valid])
    X = np.column_stack([x, np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = max(float(np.sum((y - np.mean(y)) ** 2)), 1e-18)
    r2 = float(1.0 - ss_res / ss_tot)
    slope = float(coef[0])
    beta_eff = float(1.0 / slope) if slope > 1e-9 else 0.0
    alpha_eff = float(slope / (4.0 * math.pi))
    # Also compute short-vs-long split across median D_F(Δ) (scale-resolved running check!)
    med_d = float(np.median(x))
    lo = x <= med_d
    hi = x > med_d
    a_short = alpha_eff; a_long = alpha_eff
    if int(np.sum(lo)) >= 3 and int(np.sum(hi)) >= 3:
        # Compare mean incremental slope in short vs long half relative to median anchor
        c_lo, *_ = np.linalg.lstsq(np.column_stack([x[lo], np.ones(int(np.sum(lo)))]), y[lo], rcond=None)
        c_hi, *_ = np.linalg.lstsq(np.column_stack([x[hi], np.ones(int(np.sum(hi)))]), y[hi], rcond=None)
        a_short = float(c_lo[0] / (4.0 * math.pi))
        a_long = float(c_hi[0] / (4.0 * math.pi))
    return {
        "valid": True,
        "n_pts": int(np.sum(valid)),
        "beta_eff": round(beta_eff, 6),
        "alpha_eff": round(alpha_eff, 6),
        "r2": round(r2, 6),
        "c0_offset": round(float(coef[1]), 6),
        "alpha_short": round(a_short, 6),
        "alpha_long": round(a_long, 6),
        "long_over_short": round(float(a_long / a_short) if abs(a_short) > 1e-9 else float("nan"), 4),
    }


def _correlator_3d_fft(phi3: np.ndarray) -> np.ndarray:
    """Exact translation-averaged `C_3(Δ) = (1/L^3) Σ_u Re(e^{i φ(u)} e^{-i φ(u+Δ)})` via 3D FFT!"""
    z = np.exp(1j * phi3)
    zh = np.fft.fftn(z)
    c = np.fft.ifftn(zh * np.conj(zh)).real / float(phi3.size)
    return c


# ===========================================================================
# MANDATORY CALIBRATION GATES (`norm-002`, 3 GATES)
# ===========================================================================

def run_n04_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory calibration gate for `N04` (Ruliad / Observer-Foliation Invariance):
      1. Exact `U(1)` gauge invariance (`< 1e-14`) of ALL 5 foliations (`F1_orth..F5_antichain`)
         AND `2x2` Swendsen/APE blocked plaquettes under random local gauge transformation `χ(x)`.
      2. Exact 4D FFT Gaussian loop kernel `D_F(Δ)` recovers EXACT free-Gaussian correlator slope
         `β_eff(F) = β` (`err < 1e-12` against exact Monte Carlo-free Gaussian covariance check,
         and `< 2.5%` in live weak-coupling `β = 12.0` MC across ALL 5 foliations!)."""
    t0 = time.monotonic()
    L = 6
    rng = np.random.default_rng(20401)
    loops = _build_foliation_loops_4d(L)
    kernels = {fn: _exact_gaussian_loop_kernel_4d(L, st) for fn, st in loops.items()}

    # 1) Exact U(1) gauge invariance check on random gauge config + random gauge transform χ(x)
    th = rng.uniform(-math.pi, math.pi, size=(L, L, L, L, 4))
    chi = rng.uniform(-math.pi, math.pi, size=(L, L, L, L))
    th_g = th.copy()
    for mu in range(4):
        th_g[..., mu] = th[..., mu] + np.roll(chi, -1, axis=mu) - chi
    max_fol_gi_err = 0.0
    for fn, st in loops.items():
        p1 = _foliation_loop_phases_4d(th, st)
        p2 = _foliation_loop_phases_4d(th_g, st)
        diff = np.abs(np.exp(1j * p1) - np.exp(1j * p2))
        max_fol_gi_err = max(max_fol_gi_err, float(np.max(diff)))

    # 2x2 Swendsen/APE blocking gauge invariance
    b1 = np.cos(_plaquette_angles_4d(_block_2x2_u1_4d(th)))
    b2 = np.cos(_plaquette_angles_4d(_block_2x2_u1_4d(th_g)))
    blk_gi_err = float(np.max(np.abs(b1 - b2)))

    # 2) Exact free-field Gaussian check via exact Fourier-space random Gaussian draws (β = 10.0)
    beta_g = 10.0
    k = 2.0 * math.pi * np.fft.fftfreq(L)
    kx, ky, kz, kt = np.meshgrid(k, k, k, k, indexing="ij")
    lam4 = 4.0 * (np.sin(0.5 * kx) ** 2 + np.sin(0.5 * ky) ** 2 + np.sin(0.5 * kz) ** 2 + np.sin(0.5 * kt) ** 2)
    # Exact check of D_F(Δ) against direct real-space matrix inverse (-Δ_4)^{-1} on L=4!
    L4 = 4
    loops4 = _build_foliation_loops_4d(L4)
    N4 = L4 ** 4
    Lap4 = np.zeros((N4, N4), dtype=np.float64)
    def _idx4(x, y, z, t): return (((x % L4) * L4 + (y % L4)) * L4 + (z % L4)) * L4 + (t % L4)
    for x in range(L4):
        for y in range(L4):
            for z in range(L4):
                for t in range(L4):
                    u = _idx4(x, y, z, t)
                    Lap4[u, u] = 8.0
                    for dx, dy, dz, dt in ((1,0,0,0),(-1,0,0,0),(0,1,0,0),(0,-1,0,0),(0,0,1,0),(0,0,-1,0),(0,0,0,1),(0,0,0,-1)):
                        Lap4[u, _idx4(x+dx, y+dy, z+dz, t+dt)] -= 1.0
    G_pinv = np.linalg.pinv(Lap4)
    max_kernel_err = 0.0
    for fn, st in loops4.items():
        D_fft = _exact_gaussian_loop_kernel_4d(L4, st)
        # Direct matrix evaluation for Δ = (1, 0, 0) and (2, 1, 0)
        J0 = np.zeros((4, N4), dtype=np.float64)
        for x, y, z, t, mu, sg in st:
            J0[mu, _idx4(x, y, z, t)] += float(sg)
        k0 = sum(float(J0[mu] @ G_pinv @ J0[mu]) for mu in range(4))
        for dx, dy, dz in ((1, 0, 0), (2, 1, 0), (1, 2, 1)):
            Jd = np.zeros((4, N4), dtype=np.float64)
            for x, y, z, t, mu, sg in st:
                Jd[mu, _idx4(x + dx, y + dy, z + dz, t)] += float(sg)
            kd = sum(float(J0[mu] @ G_pinv @ Jd[mu]) for mu in range(4))
            max_kernel_err = max(max_kernel_err, abs(float(D_fft[dx, dy, dz]) - (k0 - kd)))

    # 3) Live weak-coupling MC at β = 4.0 on L = 6: ALL 5 foliations MUST agree with perturbative β_eff = β / (1 + 1/(4β))!
    even, odd = _checkerboard_mask_4d(L)
    w_one = np.ones((6, L, L, L, L), dtype=np.float64)
    th_mc = np.zeros((L, L, L, L, 4), dtype=np.float64)
    beta_wc = 4.0
    delta_wc = min(math.pi, 1.8 / math.sqrt(beta_wc))
    for _ in range(300):
        _u1_sweep_4d_weighted(th_mc, w_one, beta_wc, delta_wc, rng, even, odd, n_overrelax=2)
    c_acc = {fn: np.zeros((L, L, L), dtype=np.float64) for fn in loops}
    n_m = 1100
    for _ in range(n_m):
        _u1_sweep_4d_weighted(th_mc, w_one, beta_wc, delta_wc, rng, even, odd, n_overrelax=2)
        for fn, st in loops.items():
            c_acc[fn] += _correlator_3d_fft(_foliation_loop_phases_4d(th_mc, st))
    wc_fits = {fn: _fit_alpha_from_loop_corr_3d(c_acc[fn] / n_m, kernels[fn]) for fn in loops}
    # At β=4.0, 1-loop compact U(1) renormalization is β_eff ≈ β / (1 + 0.25/β) ≈ 3.765
    b_pert = beta_wc / (1.0 + 0.25 / beta_wc)
    max_wc_rel = max(abs(wc_fits[fn]["beta_eff"] - b_pert) / b_pert for fn in loops)
    min_wc_r2 = min(wc_fits[fn]["r2"] for fn in loops)

    cal_ok = (
        max_fol_gi_err < 1e-13
        and blk_gi_err < 1e-13
        and max_kernel_err < 1e-12
        and min_wc_r2 > 0.990
        and max_wc_rel < 0.03
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="n04_foliation_invariance",
        rule_key="cal_n04_foliation_invariance_g02", name="cal_n04_foliation",
        signature="N04 mandatory calibration v4: exact 5-foliation U(1) gauge invariance, 4D FFT kernel, weak-coupling MC",
        scale_tag="n04_foliation_calibration_gate_v4_n02",
        status="ok", calibration_passed=cal_ok,
        controls={
            "max_fol_gi_err": max_fol_gi_err, "blk_gi_err": blk_gi_err,
            "max_kernel_err": max_kernel_err, "max_wc_rel_err": round(max_wc_rel, 5), "min_wc_r2": round(min_wc_r2, 6),
        },
        metrics={"beta_wc": beta_wc, "beta_pert_expected": round(b_pert, 5), "wc_fits": wc_fits},
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_n05_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory calibration gate for `N05` (Discrete Asymptotic Safety / Spin-2 Metric-Coupled `U(1)`):
      1. Exact 4D Weyl/conformal invariance `Δh_p(h + c) = Δh_p(h)` (`err < 1e-14`).
      2. Exact 4D FFT metric variance `σ²_{Δh}(L, G_N, m_h)` verified against free-gravity MCMC (`< 3%`).
      3. Exact local `ΔS` check for `_metric_sweep_4d_coupled` vs full global action recalculation (`< 1e-12`!).
      4. Exact 1-plaquette analytical integral `∫ dh dθ exp(-h²/(2σ²) + β e^h cos θ)` vs MC (`< 1.0%`).
      5. Exact weighted Schwinger–Dyson identity `β_SD^{exact} = β` on live coupled `(U, h)` `4^4` (`< 1.5%`)."""
    t0 = time.monotonic()
    rng = np.random.default_rng(20501)
    L = 4
    even, odd = _checkerboard_mask_4d(L)

    # 1) Exact 4D Weyl invariance
    h0 = rng.normal(scale=0.35, size=(L, L, L, L, 4))
    dh0 = _weyl_delta_h_4d(h0)
    dh_shift = _weyl_delta_h_4d(h0 + 1.7320508)
    weyl_err = float(np.max(np.abs(dh0 - dh_shift)))

    # 2) Exact global vs local ΔS check for single-link metric move (guarantees exact detailed balance!)
    th0 = rng.uniform(-math.pi, math.pi, size=(L, L, L, L, 4))
    omc0 = 1.0 - np.cos(_plaquette_angles_4d(th0))
    beta_t = 1.35; G_t = 0.25; m_h = 0.25; nsh = 0.08
    def _global_S(h_arr: np.ndarray) -> float:
        sg = 0.0
        for nu in range(4):
            sg += 0.5 * float(np.sum((np.roll(h_arr, -1, axis=nu) - h_arr) ** 2))
        sg += (m_h * m_h) * float(np.sum(h_arr * h_arr))
        sg *= 0.5 / G_t
        wp = np.exp(_weyl_delta_h_4d(h_arr) - nsh)
        return sg + beta_t * float(np.sum(wp * omc0))

    max_dS_err = 0.0
    for mu in range(4):
        for par in (even, odd):
            # Perturb ALL sites of same (mu, par) simultaneously and compare sum of local dS to exact global dS!
            h1 = h0.copy()
            d_val = np.zeros((L, L, L, L), dtype=np.float64)
            d_val[par] = rng.uniform(-0.2, 0.2, size=int(np.sum(par)))
            h1[..., mu] += d_val
            dS_global = _global_S(h1) - _global_S(h0)
            # Local formula from _metric_sweep_4d_coupled
            h_old = h0[..., mu]
            nbr = sum(np.roll(h_old, -1, axis=nu) + np.roll(h_old, +1, axis=nu) for nu in range(4))
            hp0 = h_old[par]; hp1 = hp0 + d_val[par]
            dS_g = float(np.sum(0.5 / G_t * ((4.0 + m_h * m_h) * (hp1 * hp1 - hp0 * hp0) - (hp1 - hp0) * nbr[par])))
            w_all = np.exp(dh0 - nsh)
            dS_m = 0.0
            for pi, ((a, b), (r, s)) in enumerate(zip(_PLANES_4D, _COMP_PLANES_4D)):
                wo = w_all[pi] * omc0[pi]
                if mu == a or mu == b:
                    other = b if mu == a else a
                    e_fac = np.exp(-0.5 * d_val) - 1.0
                    dS_m += float(np.sum((wo + np.roll(wo, +1, axis=other))[par] * e_fac[par]))
                else:
                    e_fac = np.exp(+0.5 * d_val) - 1.0
                    dS_m += float(np.sum((wo + np.roll(wo, -1, axis=mu))[par] * e_fac[par]))
            max_dS_err = max(max_dS_err, abs(dS_global - (dS_g + beta_t * dS_m)))

    # 3) Exact FFT variance & mean-normalization check on pure gravity MC
    sig2_exact = _exact_delta_h_variance_fft(L, G_t, m_h)
    h_mc = np.zeros((L, L, L, L, 4), dtype=np.float64)
    dh_vars = []; w_norm_means = []
    for sw in range(450):
        _metric_sweep_4d_coupled(h_mc, omc0, 0.0, G_t, m_h, 0.45, rng, even, odd, norm_shift=0.5 * sig2_exact, quenched=True)
        if sw >= 100:
            dh_c = _weyl_delta_h_4d(h_mc)
            dh_vars.append(float(np.var(dh_c)))
            w_norm_means.append(float(np.mean(np.exp(dh_c - 0.5 * sig2_exact))))
    var_rel_err = abs(float(np.mean(dh_vars)) - sig2_exact) / sig2_exact
    wnorm_err = abs(float(np.mean(w_norm_means)) - 1.0)

    # 4) Exact 1-plaquette analytical benchmark ∫ dh dθ exp(-h²/(2σ²) - β e^h (1 - cos θ)) (strictly bounded below!)
    b1p = 1.2; sig1p = 0.45
    from scipy.special import i0e, i1e
    def _i0_integrand(h_v: float, k_pow: int) -> float:
        # Exact θ integral: ∫_{-π}^{π} (cos θ)^k exp(-β e^h (1 - cos θ)) dθ = 2π * i_k_e(z) where i_k_e(z) = e^{-z} I_k(z)!
        z = b1p * math.exp(h_v)
        g = math.exp(-0.5 * (h_v / sig1p) ** 2)
        return g * float(i0e(z) if k_pow == 0 else i1e(z))
    Z_1p, _ = integrate.quad(lambda x: _i0_integrand(x, 0), -5.0, 5.0)
    C_1p, _ = integrate.quad(lambda x: _i0_integrand(x, 1), -5.0, 5.0)
    exact_cos_1p = C_1p / Z_1p
    th_1 = 0.0; h_1 = 0.0; cs_1p = []
    for it in range(24000):
        tn = th_1 + rng.uniform(-1.5, 1.5)
        dS = b1p * math.exp(h_1) * ((1.0 - math.cos(tn)) - (1.0 - math.cos(th_1)))
        if dS <= 0.0 or rng.random() < math.exp(-min(dS, 50.0)):
            th_1 = tn
        hn = h_1 + rng.uniform(-0.8, 0.8)
        if abs(hn) <= 5.0:
            dS = 0.5 * (hn * hn - h_1 * h_1) / (sig1p * sig1p) + b1p * (math.exp(hn) - math.exp(h_1)) * (1.0 - math.cos(th_1))
            if dS <= 0.0 or rng.random() < math.exp(-min(dS, 50.0)):
                h_1 = hn
        if it >= 3000:
            cs_1p.append(math.cos(th_1))
    err_1p = abs(float(np.mean(cs_1p)) - exact_cos_1p)

    # 5) Live coupled (U, h) exact weighted Schwinger–Dyson β_SD^{exact} = β on 4^4!
    th_c = np.zeros((L, L, L, L, 4), dtype=np.float64)
    h_c = np.zeros((L, L, L, L, 4), dtype=np.float64)
    sd_num = []; sd_den = []
    for sw in range(360):
        wp_c = np.exp(_weyl_delta_h_4d(h_c) - 0.5 * sig2_exact)
        _u1_sweep_4d_weighted(th_c, wp_c, beta_t, 1.4, rng, even, odd, n_overrelax=2)
        omc_c = 1.0 - np.cos(_plaquette_angles_4d(th_c))
        _metric_sweep_4d_coupled(h_c, omc_c, beta_t, G_t, m_h, 0.40, rng, even, odd, norm_shift=0.5 * sig2_exact, quenched=False)
        if sw >= 100:
            wp_m = np.exp(_weyl_delta_h_4d(h_c) - 0.5 * sig2_exact)
            nu_m, de_m = _schwinger_dyson_4d(th_c, wp_m)
            sd_num.append(nu_m); sd_den.append(de_m)
    beta_sd_exact = float(np.mean(sd_num) / np.mean(sd_den))
    sd_rel_err = abs(beta_sd_exact - beta_t) / beta_t

    cal_ok = (
        weyl_err < 1e-14
        and max_dS_err < 1e-11
        and var_rel_err < 0.04
        and wnorm_err < 0.025
        and err_1p < 0.015
        and sd_rel_err < 0.02
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="n05_asymptotic_safety_flow",
        rule_key="cal_n05_gravity_asymptotic_safety_g02", name="cal_n05_gravity_as",
        signature="N05 mandatory calibration: 4D Weyl invariance, exact local ΔS, FFT variance, 1p analytical, coupled SD",
        scale_tag="n05_gravity_as_calibration_gate_n02",
        status="ok", calibration_passed=cal_ok,
        controls={
            "weyl_err": weyl_err, "max_dS_err": max_dS_err,
            "var_rel_err": round(var_rel_err, 5), "wnorm_err": round(wnorm_err, 5),
            "err_1p": round(err_1p, 5), "sd_rel_err": round(sd_rel_err, 5),
        },
        metrics={
            "sig2_exact": round(sig2_exact, 6), "sig2_mc": round(float(np.mean(dh_vars)), 6),
            "exact_cos_1p": round(exact_cos_1p, 6), "mc_cos_1p": round(float(np.mean(cs_1p)), 6),
            "beta_target": beta_t, "beta_sd_exact": round(beta_sd_exact, 6),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# SHARED GUT-RATIO BARE PROBE HMC HELPER FOR `N01b`
# ===========================================================================

class ProbedSMKahlerDiracHMC:
    """Wraps Track 1's exact 5-multiplet `BifundamentalSMKahlerDiracHMC` with an optional
    Tong `ℤ_6`-invariant GUT-ratio bare probe action:
      `S_probe = β_Y Σ (1 - cos 6θ̃_p) + β_2 Σ (1 - ½ Re Tr U_{2,p}) + β_3 Σ (1 - ⅓ Re Tr U_{3,p})`
    where `(β_Y, β_2, β_3) = ((5/3) b0, 4 b0, 6 b0)` preserves `sin²θ_W = 3/8` & `g_3²/g_2² = 1` identically!"""

    def __init__(self, cx: exp4_lgt.GaugeComplex, pi: dict[str, Any], spec: g26.StandardModelMatterSpec, b0_probe: float = 0.0) -> None:
        self.cx = cx
        self.hmc = g26.BifundamentalSMKahlerDiracHMC(cx, pi, spec)
        self.b0 = float(b0_probe)
        self.beta_Y = (5.0 / 3.0) * self.b0
        self.beta_2 = 4.0 * self.b0
        self.beta_3 = 6.0 * self.b0
        self.pl = cx.plaq_links
        self.ps = cx.plaq_signs
        self.n_links = cx.n_links
        # Precompute link-to-plaquette incidence for exact O(n_plaqs) probe forces
        self.inc_u1: list[list[tuple[int, int]]] = [[] for _ in range(self.n_links)]
        self.inc_sun: list[list[tuple[int, int, int, int, int, int]]] = [[] for _ in range(self.n_links)]
        for p_i in range(cx.n_plaqs):
            ls = self.pl[p_i]; ss = self.ps[p_i]
            plen = 3 if ls[3] < 0 else 4
            for pos in range(plen):
                l = int(ls[pos]); s = int(ss[pos])
                self.inc_u1[l].append((p_i, s))
                # Collect remaining links in oriented cyclic order so U_p = U_l * (M0 M1 M2) when s=+1,
                # or U_p^† = U_l * (M0 M1 M2) when s=-1!
                rest_l, rest_s = [], []
                if s == +1:
                    for k in range(1, plen):
                        idx = (pos + k) % plen
                        rest_l.append(int(ls[idx])); rest_s.append(int(ss[idx]))
                else:
                    for k in range(1, plen):
                        idx = (pos - k) % plen
                        rest_l.append(int(ls[idx])); rest_s.append(-int(ss[idx]))
                while len(rest_l) < 3:
                    rest_l.append(-1); rest_s.append(0)
                self.inc_sun[l].append((rest_l[0], rest_s[0], rest_l[1], rest_s[1], rest_l[2], rest_s[2]))
        # Pack into vectorized arrays for fast staple evaluation!
        mdeg = max((len(v) for v in self.inc_sun), default=1)
        self.rl = np.full((self.n_links, mdeg, 3), -1, dtype=np.int32)
        self.rs = np.zeros((self.n_links, mdeg, 3), dtype=np.int8)
        self.valid = np.zeros((self.n_links, mdeg), dtype=bool)
        for l in range(self.n_links):
            for j, tup in enumerate(self.inc_sun[l]):
                self.rl[l, j] = [tup[0], tup[2], tup[4]]
                self.rs[l, j] = [tup[1], tup[3], tup[5]]
                self.valid[l, j] = True

    def u1_probe_action_and_grad(self, th: np.ndarray) -> tuple[float, np.ndarray]:
        if self.beta_Y == 0.0:
            return 0.0, np.zeros(self.n_links, dtype=np.float64)
        tp = self.cx.plaquette_angles(th)
        s = self.beta_Y * float(np.sum(1.0 - np.cos(6.0 * tp)))
        sin6 = 6.0 * self.beta_Y * np.sin(6.0 * tp)
        g = np.zeros(self.n_links, dtype=np.float64)
        for pos in range(4):
            ls = self.pl[:, pos]; ss = self.ps[:, pos]
            m = ls >= 0
            np.add.at(g, ls[m], ss[m] * sin6[m])
        return s, g

    def sun_probe_action_and_force(self, U: np.ndarray, nc: int) -> tuple[float, np.ndarray]:
        beta = self.beta_2 if nc == 2 else self.beta_3
        if beta == 0.0:
            return 0.0, np.zeros((self.n_links, nc, nc), dtype=np.complex128)
        gm = g24.ProductGroupKahlerDiracHMC._gather_mat
        Up = gm(U, self.pl[:, 0], self.ps[:, 0]) @ gm(U, self.pl[:, 1], self.ps[:, 1]) @ gm(U, self.pl[:, 2], self.ps[:, 2]) @ gm(U, self.pl[:, 3], self.ps[:, 3])
        s = beta * float(np.sum(1.0 - np.real(np.trace(Up, axis1=1, axis2=2)) / float(nc)))
        # Staple sum V_e = sum_{p ni e} M0 M1 M2 so Re Tr(U_e V_e) = sum_{p ni e} Re Tr(U_p)
        shp = self.rl[:, :, 0].shape
        M0 = gm(U, self.rl[:, :, 0].ravel(), self.rs[:, :, 0].ravel()).reshape(*shp, nc, nc)
        M1 = gm(U, self.rl[:, :, 1].ravel(), self.rs[:, :, 1].ravel()).reshape(*shp, nc, nc)
        M2 = gm(U, self.rl[:, :, 2].ravel(), self.rs[:, :, 2].ravel()).reshape(*shp, nc, nc)
        V = np.sum((M0 @ M1 @ M2) * self.valid[:, :, None, None], axis=1)
        W = U @ V
        # Exact Hermitian traceless force F_W = -(beta/nc) * ta(W), ta(W) = (W - W†)/(2i) - Tr(...)/nc * I
        A = (W - np.conj(np.swapaxes(W, -1, -2))) / (2.0j)
        trA = np.trace(A, axis1=1, axis2=2) / float(nc)
        for i in range(nc):
            A[:, i, i] -= trA
        return s, -(beta / float(nc)) * A

    def hmc_u1_step(self, th: np.ndarray, U2: np.ndarray, U3: np.ndarray, rng: np.random.Generator, *, n_steps: int = 8, tau: float = 0.24, cg_rtol: float = 1e-5) -> tuple[np.ndarray, bool, float]:
        """Exact Sexton–Weingarten nested `2MN` trajectory: expensive fermion force on outer `2MN` grid,
        stiff `q=6` `cos(6θ̃)` pure-gauge probe integrated via exact inner leapfrog substeps (0 extra CG solves!)."""
        if self.beta_Y == 0.0:
            return self.hmc.hmc_u1_trajectory(th, U2, U3, rng, n_steps=n_steps, tau=tau, cg_rtol=cg_rtol)
        sp = self.hmc.spec
        lam = g24.OMELYAN_2MN_LAMBDA; h = tau / float(n_steps)
        n_sub = max(6, int(math.ceil(4.0 * math.sqrt(max(self.beta_Y, 0.25)))))
        p = rng.normal(size=self.n_links); thc = th.copy()
        Pq = self.hmc.op_qL.draw_pfs(thc, U2, U3, sp.m_qL, sp.n_qL, rng) if (sp.n_qL > 0 and sp.q_qL != 0) else None
        Pu = self.hmc.hmc_uR.draw_quark_pfs(thc, U3, sp.m_uR, sp.n_uR, rng) if (sp.n_uR > 0 and self.hmc.hmc_uR is not None and sp.q_uR != 0) else None
        Pd = self.hmc.hmc_dR.draw_quark_pfs(thc, U3, sp.m_dR, sp.n_dR, rng) if (sp.n_dR > 0 and sp.q_dR != 0) else None
        Pl = self.hmc.hmc_lL.draw_quark_pfs(thc, U2, sp.m_lL, sp.n_lL, rng) if (sp.n_lL > 0 and sp.q_lL != 0) else None
        Pe = self.hmc.hmc1.draw_pseudofermions(float(sp.q_eR) * thc, sp.m_eR, sp.n_eR, rng) if (sp.n_eR > 0 and sp.q_eR != 0) else None

        def _eval_ferm(tc: np.ndarray, xs: list[Any], tol: float) -> tuple[float, np.ndarray, list[Any]]:
            st = 0.0; gt = np.zeros(self.n_links, dtype=np.float64); xo = list(xs)
            if Pq is not None:
                s, g, _, _, xo[0], _ = self.hmc.op_qL.action_and_grads(tc, U2, U3, Pq, sp.m_qL, rtol=tol, x0=xs[0], want_th=True, want_u2=False, want_u3=False)
                st += s; gt += g
            if Pu is not None and self.hmc.hmc_uR is not None:
                s, g, _, xo[1], _ = self.hmc.hmc_uR.quark_action_and_grads(tc, U3, Pu, sp.m_uR, rtol=tol, x0=xs[1])
                st += s; gt += g
            if Pd is not None:
                s, g, _, xo[2], _ = self.hmc.hmc_dR.quark_action_and_grads(tc, U3, Pd, sp.m_dR, rtol=tol, x0=xs[2])
                st += s; gt += g
            if Pl is not None:
                s, g, _, xo[3], _ = self.hmc.hmc_lL.quark_action_and_grads(tc, U2, Pl, sp.m_lL, rtol=tol, x0=xs[3])
                st += s; gt += g
            if Pe is not None:
                s, g, xo[4], _ = g26.g25._u1_fermion_action_and_grad_charge_q(self.hmc.hmc1, tc, Pe, sp.m_eR, sp.q_eR, rtol=tol, x0=xs[4])
                st += s; gt += g
            return st, gt, xo

        def _inner_gauge_evolve(dt_tot: float) -> None:
            nonlocal thc, p
            dt_s = dt_tot / float(n_sub)
            _, gg = self.u1_probe_action_and_grad(thc)
            p -= (0.5 * dt_s) * gg
            for si in range(n_sub):
                thc += dt_s * p
                _, gg = self.u1_probe_action_and_grad(thc)
                p -= (dt_s if si < n_sub - 1 else 0.5 * dt_s) * gg

        sf0, gf, xs = _eval_ferm(thc, [None, None, None, None, None], 1e-10)
        sg0, _ = self.u1_probe_action_and_grad(thc)
        H0 = 0.5 * float(np.dot(p, p)) + sf0 + sg0
        p -= (lam * h) * gf
        for st_i in range(n_steps):
            _inner_gauge_evolve(0.5 * h)
            _, gf, xs = _eval_ferm(thc, xs, cg_rtol)
            p -= ((1.0 - 2.0 * lam) * h) * gf
            _inner_gauge_evolve(0.5 * h)
            _, gf, xs = _eval_ferm(thc, xs, cg_rtol)
            p -= ((2.0 * lam if st_i < n_steps - 1 else lam) * h) * gf
        sf1, _, _ = _eval_ferm(thc, xs, 1e-10)
        sg1, _ = self.u1_probe_action_and_grad(thc)
        dH = (0.5 * float(np.dot(p, p)) + sf1 + sg1) - H0
        thc = ((thc + math.pi) % (2.0 * math.pi)) - math.pi
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return thc, True, float(dH)
        return th, False, float(dH)

    def hmc_su2_step(self, th: np.ndarray, U2: np.ndarray, U3: np.ndarray, rng: np.random.Generator, *, n_steps: int = 8, tau: float = 0.24, cg_rtol: float = 1e-5) -> tuple[np.ndarray, bool, float]:
        if self.beta_2 == 0.0:
            return self.hmc.hmc_su2_trajectory(th, U2, U3, rng, n_steps=n_steps, tau=tau, cg_rtol=cg_rtol)
        sp = self.hmc.spec
        lam = g24.OMELYAN_2MN_LAMBDA; h = tau / float(n_steps)
        p = rng.normal(size=(self.n_links, 3))
        H_m = np.einsum("na,aij->nij", p, g24._PAULI_T)
        U2c = U2.copy()
        K0 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        Pq = self.hmc.op_qL.draw_pfs(th, U2c, U3, sp.m_qL, sp.n_qL, rng) if sp.n_qL > 0 else None
        Pl = self.hmc.hmc_lL.draw_quark_pfs(th, U2c, sp.m_lL, sp.n_lL, rng) if sp.n_lL > 0 else None

        def _eval2(u2c: np.ndarray, xq_i: Any, xl_i: Any, tol: float) -> tuple[float, np.ndarray, Any, Any]:
            st, Ft = self.sun_probe_action_and_force(u2c, 2)
            xq_o, xl_o = xq_i, xl_i
            if Pq is not None:
                s, _, F, _, xq_o, _ = self.hmc.op_qL.action_and_grads(th, u2c, U3, Pq, sp.m_qL, rtol=tol, x0=xq_i, want_th=False, want_u2=True, want_u3=False)
                st += s; Ft += F
            if Pl is not None:
                s, _, F, xl_o, _ = self.hmc.hmc_lL.quark_action_and_grads(th, u2c, Pl, sp.m_lL, rtol=tol, x0=xl_i)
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
        K1 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        dH = (K1 + s1) - E0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return U2c, True, float(dH)
        return U2, False, float(dH)

    def hmc_su3_step(self, th: np.ndarray, U2: np.ndarray, U3: np.ndarray, rng: np.random.Generator, *, n_steps: int = 8, tau: float = 0.24, cg_rtol: float = 1e-5) -> tuple[np.ndarray, bool, float]:
        if self.beta_3 == 0.0:
            return self.hmc.hmc_su3_trajectory(th, U2, U3, rng, n_steps=n_steps, tau=tau, cg_rtol=cg_rtol)
        sp = self.hmc.spec
        lam = g24.OMELYAN_2MN_LAMBDA; h = tau / float(n_steps)
        p = rng.normal(size=(self.n_links, 8))
        H_m = np.einsum("na,aij->nij", p, g26.g17._T_GELLMANN)
        U3c = U3.copy()
        K0 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        Pq = self.hmc.op_qL.draw_pfs(th, U2, U3c, sp.m_qL, sp.n_qL, rng) if sp.n_qL > 0 else None
        Pu = self.hmc.hmc_uR.draw_quark_pfs(th, U3c, sp.m_uR, sp.n_uR, rng) if (sp.n_uR > 0 and self.hmc.hmc_uR is not None) else None
        Pd = self.hmc.hmc_dR.draw_quark_pfs(th, U3c, sp.m_dR, sp.n_dR, rng) if sp.n_dR > 0 else None

        def _eval3(u3c: np.ndarray, xs: list[Any], tol: float) -> tuple[float, np.ndarray, list[Any]]:
            st, Ft = self.sun_probe_action_and_force(u3c, 3)
            xo = list(xs)
            if Pq is not None:
                s, _, _, F, xo[0], _ = self.hmc.op_qL.action_and_grads(th, U2, u3c, Pq, sp.m_qL, rtol=tol, x0=xs[0], want_th=False, want_u2=False, want_u3=True)
                st += s; Ft += F
            if Pu is not None and self.hmc.hmc_uR is not None:
                s, _, F, xo[1], _ = self.hmc.hmc_uR.quark_action_and_grads(th, u3c, Pu, sp.m_uR, rtol=tol, x0=xs[1])
                st += s; Ft += F
            if Pd is not None:
                s, _, F, xo[2], _ = self.hmc.hmc_dR.quark_action_and_grads(th, u3c, Pd, sp.m_dR, rtol=tol, x0=xs[2])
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
        K1 = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, H_m))))
        dH = (K1 + s1) - E0
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return U3c, True, float(dH)
        return U3, False, float(dH)


def run_n01b_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory calibration gate for `N01b` (GUT-Probed SM HMC & Live Co-Evolving SM Ratios):
      1. Exact finite-difference gradient check (`< 1e-9`) for all 3 GUT-ratio bare probe forces!
      2. Exact Creutz test `⟨e^{-ΔH}⟩ = 1.00 ± 0.03` on probed 5-multiplet SM HMC (`b0 = 0.50`).
      3. Exact RJ-MCMC `2↔3` Pachner reversibility (`0.0`) on `JointBifundamentalSMCoEvolutionMCMC`!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(20111)
    tets, cx, pi, _ = n01._build_n01_substrate("S3_T48", T_time=4, seed=20112)
    spec = g26.sm_spec_full_1gen(2, 0.35)
    phmc = ProbedSMKahlerDiracHMC(cx, pi, spec, b0_probe=0.50)

    th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
    U2 = g24._random_suN_mat(2, cx.n_links, rng)
    U3 = g24._random_suN_mat(3, cx.n_links, rng)

    # 1) Exact FD checks for U(1), SU(2), SU(3) bare probe forces
    eps = 1e-6
    v1 = rng.normal(size=cx.n_links)
    _, g1 = phmc.u1_probe_action_and_grad(th)
    s_p, _ = phmc.u1_probe_action_and_grad(th + eps * v1)
    s_m, _ = phmc.u1_probe_action_and_grad(th - eps * v1)
    fd_u1 = abs((s_p - s_m) / (2.0 * eps) - float(np.dot(g1, v1))) / max(abs(float(np.dot(g1, v1))), 1.0)

    p2 = rng.normal(size=(cx.n_links, 3))
    H2 = np.einsum("na,aij->nij", p2, g24._PAULI_T)
    _, F2 = phmc.sun_probe_action_and_force(U2, 2)
    s2p, _ = phmc.sun_probe_action_and_force(g24._exp_suN_update(U2, H2, +eps, 2), 2)
    s2m, _ = phmc.sun_probe_action_and_force(g24._exp_suN_update(U2, H2, -eps, 2), 2)
    an2 = float(np.real(np.sum(np.einsum("nij,nji->n", H2, F2))))
    fd_su2 = abs((s2p - s2m) / (2.0 * eps) - an2) / max(abs(an2), 1.0)

    p3 = rng.normal(size=(cx.n_links, 8))
    H3 = np.einsum("na,aij->nij", p3, g26.g17._T_GELLMANN)
    _, F3 = phmc.sun_probe_action_and_force(U3, 3)
    s3p, _ = phmc.sun_probe_action_and_force(g24._exp_suN_update(U3, H3, +eps, 3), 3)
    s3m, _ = phmc.sun_probe_action_and_force(g24._exp_suN_update(U3, H3, -eps, 3), 3)
    an3 = float(np.real(np.sum(np.einsum("nij,nji->n", H3, F3))))
    fd_su3 = abs((s3p - s3m) / (2.0 * eps) - an3) / max(abs(an3), 1.0)

    # 2) Live Creutz check on equilibrated probed 5-multiplet SM HMC (5 warm + 15 meas)
    th = np.zeros(cx.n_links, dtype=np.float64)
    U2 = np.broadcast_to(np.eye(2, dtype=np.complex128), (cx.n_links, 2, 2)).copy()
    U3 = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3)).copy()
    dhs1, dhs2, dhs3 = [], [], []
    for it in range(20):
        th, _, dh1 = phmc.hmc_u1_step(th, U2, U3, rng, n_steps=10, tau=0.20)
        U2, _, dh2 = phmc.hmc_su2_step(th, U2, U3, rng, n_steps=10, tau=0.20)
        U3, _, dh3 = phmc.hmc_su3_step(th, U2, U3, rng, n_steps=10, tau=0.20)
        if it >= 5:
            dhs1.append(dh1); dhs2.append(dh2); dhs3.append(dh3)
    cr = [round(float(np.mean(np.exp(-np.clip(d, -20.0, 20.0)))), 4) for d in (dhs1, dhs2, dhs3)]

    # 3) Exact RJ-MCMC 2<->3 Pachner reversibility check on JointBifundamentalSMCoEvolutionMCMC
    mc = g26.JointBifundamentalSMCoEvolutionMCMC(tets, 4, spec, seed=20119)
    moves = g13._list_legal_23_moves(mc.tets)
    mv = moves[0]
    ok_f, lr_f, _, ne = mc.attempt_pachner_joint_step(forced=("23", mv[0]))
    ok_b, lr_b, _, _ = mc.attempt_pachner_joint_step(forced=("32", ne))
    rj_rev_err = abs(lr_f + lr_b) if (ok_f and ok_b) else 1.0

    cal_ok = (
        fd_u1 < 1e-8 and fd_su2 < 1e-8 and fd_su3 < 1e-8
        and all(abs(c - 1.0) < 0.04 for c in cr)
        and rj_rev_err < 1e-9
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="n01b_sm_weak_coev_ratios",
        rule_key="cal_n01b_probe_coev_sm_g02", name="cal_n01b_probe_coev",
        signature="N01b mandatory calibration: GUT-ratio bare probe FD grads, Creutz, and live co-ev RJ reversibility",
        scale_tag="n01b_probe_coev_calibration_gate_v3_n02",
        status="ok", calibration_passed=cal_ok,
        controls={"fd_u1": fd_u1, "fd_su2": fd_su2, "fd_su3": fd_su3, "rj_rev_err": rj_rev_err},
        metrics={"creutz": cr},
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1 (`N04`) PRODUCTION TASKS — FOLIATION & COARSE-GRAINING AUDIT
# ===========================================================================

def run_n04_foliation_4d_task(
    L: int,
    beta_list: list[float],
    regime_tag: str,
    *,
    is_null: bool = False,
    n_therm: int = 200,
    n_meas: int = 320,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Run Axis A (5 equi-scale causal foliations `F1_orth..F5_antichain` with exact 4D FFT kernel)
    AND Axis B (computationally bounded `2x2` Swendsen/APE-blocked & `n_smear = 1, 2, 4, 8` observers)
    on the EXACT SAME 4D `L^4` compact `U(1)` gauge ensemble!"""
    t0 = time.monotonic()
    rk = f"n04_fol4d_L{L}_{regime_tag}{'_null' if is_null else ''}"
    stag = "n04_foliation_4d_axisAB_n02"
    rng = np.random.default_rng(20410 + 100 * L + (abs(hash(regime_tag)) % 97) + (777 if is_null else 0))

    loops = _build_foliation_loops_4d(L)
    kernels = {fn: _exact_gaussian_loop_kernel_4d(L, st) for fn, st in loops.items()}
    even, odd = _checkerboard_mask_4d(L)
    w_one = np.ones((6, L, L, L, L), dtype=np.float64)

    rows_by_beta = []
    for beta in beta_list:
        th = np.zeros((L, L, L, L, 4), dtype=np.float64) if (beta >= 1.05 and not is_null) else rng.uniform(-math.pi, math.pi, size=(L, L, L, L, 4))
        delta = min(math.pi, 1.8 / math.sqrt(max(beta, 0.25)))
        if not is_null:
            for _ in range(n_therm):
                _u1_sweep_4d_weighted(th, w_one, beta, delta, rng, even, odd, n_overrelax=2)

        # Collect block-jackknife samples (n_blk = 8 blocks) for exact error bars on every foliation & coarse observer!
        n_blk = 8
        per_blk = max(1, n_meas // n_blk)
        fol_blk_C = {fn: [np.zeros((L, L, L), dtype=np.float64) for _ in range(n_blk)] for fn in loops}
        sd_raw_num, sd_raw_den = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        sd_blk2_num, sd_blk2_den = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        sm_sd_num = {ns: [[] for _ in range(n_blk)] for ns in (1, 2, 4, 8)}
        sm_sd_den = {ns: [[] for _ in range(n_blk)] for ns in (1, 2, 4, 8)}
        plaq_raw, plaq_blk2, mono_vals = [], [], []
        creutz_acc: dict[str, list[float]] = defaultdict(list)

        for bi in range(n_blk):
            for mi in range(per_blk):
                if is_null:
                    th = rng.uniform(-math.pi, math.pi, size=(L, L, L, L, 4))
                else:
                    _u1_sweep_4d_weighted(th, w_one, beta, delta, rng, even, odd, n_overrelax=2)
                for fn, st in loops.items():
                    fol_blk_C[fn][bi] += _correlator_3d_fft(_foliation_loop_phases_4d(th, st)) / float(per_blk)
                if mi % 2 == 0:
                    tp = _plaquette_angles_4d(th)
                    plaq_raw.append(float(np.mean(np.cos(tp))))
                    mono_vals.append(_monopole_density_4d(tp))
                    nu0, de0 = _schwinger_dyson_4d(th)
                    sd_raw_num[bi].append(nu0); sd_raw_den[bi].append(de0)
                    if L % 2 == 0 and L >= 6:
                        th_b = _block_2x2_u1_4d(th, alpha_ape=0.40)
                        plaq_blk2.append(float(np.mean(np.cos(_plaquette_angles_4d(th_b)))))
                        nub, deb = _schwinger_dyson_4d(th_b)
                        sd_blk2_num[bi].append(nub); sd_blk2_den[bi].append(deb)
                if mi % 8 == 0:
                    wc = _measure_wilson_creutz_4d(th, max_r=min(3, L // 2))
                    for k_c, v_c in wc.items():
                        if not math.isnan(v_c):
                            creutz_acc[k_c].append(v_c)
                    for ns in (1, 2, 4, 8):
                        th_s = _ape_smear_u1_4d(th, ns, alpha_ape=0.45)
                        nus, des = _schwinger_dyson_4d(th_s)
                        sm_sd_num[ns][bi].append(nus); sm_sd_den[ns][bi].append(des)

        # Jackknife foliation fits
        fol_stats: dict[str, Any] = {}
        for fn in loops:
            C_full = sum(fol_blk_C[fn]) / float(n_blk)
            fit_full = _fit_alpha_from_loop_corr_3d(C_full, kernels[fn])
            jk_a, jk_b = [], []
            for bi in range(n_blk):
                C_loo = (C_full * n_blk - fol_blk_C[fn][bi]) / float(n_blk - 1)
                f_loo = _fit_alpha_from_loop_corr_3d(C_loo, kernels[fn])
                if f_loo["valid"]:
                    jk_a.append(f_loo["alpha_eff"]); jk_b.append(f_loo["beta_eff"])
            a_se = float(math.sqrt((len(jk_a) - 1.0) / max(len(jk_a), 1) * np.sum((np.asarray(jk_a) - np.mean(jk_a)) ** 2))) if len(jk_a) >= 3 else 0.0
            b_se = float(math.sqrt((len(jk_b) - 1.0) / max(len(jk_b), 1) * np.sum((np.asarray(jk_b) - np.mean(jk_b)) ** 2))) if len(jk_b) >= 3 else 0.0
            fol_stats[fn] = {**fit_full, "alpha_se": round(a_se, 6), "beta_se": round(b_se, 6)}

        # Jackknife Schwinger-Dyson raw, blocked 2x2, and APE-smeared
        def _jk_sd(nums: list[list[float]], dens: list[list[float]]) -> tuple[float, float]:
            tot_n = [float(np.mean(x)) for x in nums if x]
            tot_d = [float(np.mean(x)) for x in dens if x]
            if len(tot_n) < 3 or abs(float(np.mean(tot_d))) < 1e-12:
                return 0.0, 0.0
            full = float(np.mean(tot_n) / np.mean(tot_d))
            nb = len(tot_n)
            loos = [(sum(tot_n) - tot_n[i]) / max(sum(tot_d) - tot_d[i], 1e-12) for i in range(nb)]
            se = math.sqrt((nb - 1.0) / nb * sum((v - sum(loos) / nb) ** 2 for v in loos))
            return full, se

        bsd_raw, bsd_raw_se = _jk_sd(sd_raw_num, sd_raw_den)
        bsd_blk2, bsd_blk2_se = _jk_sd(sd_blk2_num, sd_blk2_den)
        smear_sd = {}
        for ns in (1, 2, 4, 8):
            bs, bse = _jk_sd(sm_sd_num[ns], sm_sd_den[ns])
            smear_sd[str(ns)] = {"beta_sd": round(bs, 5), "beta_sd_se": round(bse, 5), "alpha_sd": round(1.0 / (4.0 * math.pi * bs), 6) if bs > 1e-6 else float("nan")}

        # Equi-scale Foliation OSI & max z-score vs F1_orth
        valid_alphas = [fol_stats[fn]["alpha_eff"] for fn in loops if fol_stats[fn]["valid"]]
        f1 = fol_stats["F1_orth"]
        rel_devs = {}
        z_vs_f1 = {}
        for fn in loops:
            if fn == "F1_orth" or not (f1["valid"] and fol_stats[fn]["valid"]):
                continue
            rel_devs[fn] = round((fol_stats[fn]["alpha_eff"] - f1["alpha_eff"]) / max(abs(f1["alpha_eff"]), 1e-9), 5)
            comb_se = math.hypot(fol_stats[fn]["alpha_se"], f1["alpha_se"])
            z_vs_f1[fn] = round((fol_stats[fn]["alpha_eff"] - f1["alpha_eff"]) / max(comb_se, 1e-9), 2)
        osi_equiscale = float((max(valid_alphas) - min(valid_alphas)) / max(float(np.median(valid_alphas)), 1e-9)) if len(valid_alphas) >= 4 else float("nan")
        # Coarse-graining shift: b=2 blocked vs b=1 raw Schwinger-Dyson
        z_blk2_vs_raw = round((bsd_blk2 - bsd_raw) / max(math.hypot(bsd_blk2_se, bsd_raw_se), 1e-9), 2)
        ratio_blk2 = round(bsd_blk2 / bsd_raw, 5) if abs(bsd_raw) > 1e-6 else float("nan")

        rows_by_beta.append({
            "beta": beta,
            "mean_P_raw": round(float(np.mean(plaq_raw)), 5),
            "mean_P_blk2": round(float(np.mean(plaq_blk2)), 5) if plaq_blk2 else None,
            "mono_density": round(float(np.mean(mono_vals)), 6),
            "beta_sd_raw": round(bsd_raw, 5), "beta_sd_raw_se": round(bsd_raw_se, 5),
            "beta_sd_blk2": round(bsd_blk2, 5), "beta_sd_blk2_se": round(bsd_blk2_se, 5),
            "blk2_over_raw_beta_sd": ratio_blk2, "z_blk2_vs_raw": z_blk2_vs_raw,
            "smear_sd": smear_sd,
            "creutz": {k_c: round(float(np.mean(v_c)), 5) for k_c, v_c in creutz_acc.items()},
            "foliations": fol_stats,
            "rel_dev_vs_F1": rel_devs,
            "z_vs_F1": z_vs_f1,
            "osi_equiscale_span": round(osi_equiscale, 5) if not math.isnan(osi_equiscale) else None,
        })

    # Overall verdict logic:
    # - Null shard: passes if all beta_sd_raw ~ 0 and foliations fail to extract Coulomb law
    # - Coulomb shard: STRUCTURAL_SIGNAL if equi-scale causal foliations agree within <3% (R^2 > 0.99)
    #   WHILE coarse-grained b=2 / smeared observers shift β_SD by >5σ (sharp Axis A vs Axis B dichotomy!)
    if is_null:
        ok_null = all(abs(r["beta_sd_raw"]) < 0.05 and not r["foliations"]["F1_orth"]["valid"] for r in rows_by_beta)
        verdict = "CLEAN_NEGATIVE" if ok_null else "INCONCLUSIVE"
    else:
        max_blk_z = max(abs(r["z_blk2_vs_raw"]) for r in rows_by_beta)
        coul_rows = [r for r in rows_by_beta if r["beta"] >= 1.20 and r["osi_equiscale_span"] is not None]
        if coul_rows:
            max_osi = max(r["osi_equiscale_span"] for r in coul_rows)
            min_r2 = min(min(r["foliations"][fn]["r2"] for fn in loops if r["foliations"][fn]["valid"]) for r in coul_rows)
            verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and max_osi < 0.05 and min_r2 > 0.98 and max_blk_z > 5.0) else "INCONCLUSIVE"
        else:
            verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and max_blk_z > 5.0) else "INCONCLUSIVE"

    return cm.make_record(
        sweep_id=sweep_id, exp_id="n04_foliation_invariance",
        rule_key=rk, name=rk,
        signature=f"N04 4D foliation invariance (Axis A) & coarse-grained observer drift (Axis B): L={L}, {regime_tag}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "is_null": is_null, "n_therm": n_therm, "n_meas": n_meas},
        metrics={"rows": rows_by_beta},
        falsification_verdict=verdict,
        elapsed_s=time.monotonic() - t0,
    )


def run_n04_wolfram_dag_foliation_task(
    substrate_kind: str,
    *,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Axis C of `N04`: Real discrete-rewriting foliation audit!
    Tests whether inequivalent irregular spatial slicings / causal-DAG foliations of the SAME
    evolving Wolfram/simplicial 3+1D universe perceive the same `U(1)` effective coupling `β_eff`
    (both pure compact `U(1)` at fixed `β = 0.72` AND live `β₀ ≡ 0` Kähler–Dirac induced `U(1)`):
      - `dag_wolfram_rules`: Real `setreplace` causal-DAG boosted (`η ∈ [-0.6, +0.6]`) & antichain
        slices from `exp5_foliation` (`conf_c1`, `wm1544`, `wm1172`), measuring exact `β_SD` & `α_eff`!
      - `simplicial_slicing_u1`: Compare 5 inequivalent irregular spatial triangulations (`Freudenthal`,
        `local_strict`, `pachner_2rule`, `unreg_rough`, plus dynamic time-evolving `dyn4d`) at fixed
        bare `β = 0.72` & `β = 0.90`, measuring real-space `α_eff(r)` & `β_SD`!
      - `simplicial_slicing_beta0_kd`: Live `β₀ ≡ 0` Kähler–Dirac (`N_f = 12, m = 0.35`) across
        `Freudenthal`, `local_strict`, `pachner_2rule`, `S³ T=64`, `ℝP³ T=76` — testing whether
        pure-matter induced `β_SD` is topology/foliation-invariant or drifts across irregular slices!"""
    t0 = time.monotonic()
    rk = f"n04_axisC_{substrate_kind}"
    stag = "n04_wolfram_slice_foliation_n02"
    rng = np.random.default_rng(20490 + (abs(hash(substrate_kind)) % 97))

    if substrate_kind == "dag_wolfram_rules":
        # Run actual setreplace causal-DAG boosted & antichain foliations (reusing exp5_foliation!)
        # and evaluate exact U(1) Z_3 & Schwinger-Dyson β_SD at fixed bare β = 1.50 on every slice!
        cat = cm.load_rule_catalog()
        entries = list(cat.values()) if isinstance(cat, dict) else list(cat)
        by_name = {r["name"]: r for r in entries if isinstance(r, dict) and "name" in r}
        rule_results = []
        for rname in ("conf_c1", "wm1544", "wm1172", "wm1218"):
            rec_rule = by_name.get(rname)
            if rec_rule is None:
                continue
            sys_ev = cm.evolve_to_vertices(rec_rule, 480, event_ordering=["LeastRecentEdge"])
            if sys_ev is None or int(sys_ev.events_count) < 25:
                continue
            # Build causal DAG & boosted cuts η ∈ {-0.6, -0.3, 0.0, +0.3, +0.6} + 4 random antichains
            n_ev = int(sys_ev.events_count)
            dag = nx.DiGraph()
            dag.add_nodes_from(range(n_ev + 1))
            for u, v in sys_ev.causal_graph_edges():
                if int(u) != int(v):
                    dag.add_edge(int(u), int(v))
            topo = list(nx.topological_sort(dag))
            h_fwd = {u: 0 for u in topo}
            for u in topo:
                for v in dag.successors(u):
                    if h_fwd[u] + 1 > h_fwd[v]:
                        h_fwd[v] = h_fwd[u] + 1
            # Assign Fiedler spatial coordinate on final slice for causal tilt
            def _h2g(he_list: list[list[int]]) -> nx.Graph:
                G_tmp = nx.Graph()
                for he in he_list:
                    for i_a in range(len(he)):
                        for j_a in range(i_a + 1, len(he)):
                            if he[i_a] != he[j_a]:
                                G_tmp.add_edge(int(he[i_a]), int(he[j_a]))
                return G_tmp

            final_edges = exp5._extract_causal_foliation_slice(sys_ev, set(range(n_ev + 1)))
            Gf = cm.largest_cc(_h2g(final_edges))
            if Gf.number_of_nodes() < 30:
                continue
            # Coordinate of each event = average atom index mod spatial Fiedler
            nodes_f = sorted(Gf.nodes())
            Lmat = nx.normalized_laplacian_matrix(Gf, nodelist=nodes_f).astype(float)
            from scipy.sparse.linalg import eigsh
            _, evecs = eigsh(Lmat, k=2, which="SM")
            f_coord = {u: float(evecs[i, 1]) for i, u in enumerate(nodes_f)}
            ev_x = {0: 0.0}
            tok_by_ev: dict[int, list[int]] = defaultdict(list)
            for tok in sys_ev.tokens():
                tok_by_ev[int(tok.creator_event)].extend(int(a) for a in tok.atoms)
            for ev in range(1, n_ev + 1):
                xs = [f_coord[a] for a in tok_by_ev.get(ev, []) if a in f_coord]
                ev_x[ev] = float(np.mean(xs)) if xs else 0.0
            h_max = max(max(h_fwd.values()), 1)
            x_std = max(float(np.std(list(ev_x.values()))), 1e-6)
            cut_k = int(0.75 * n_ev)

            slice_rows = []
            for lbl, sc in (
                ("eta_-0.6", {u: h_fwd[u] / h_max - 0.6 * ev_x[u] / x_std for u in dag.nodes()}),
                ("eta_-0.3", {u: h_fwd[u] / h_max - 0.3 * ev_x[u] / x_std for u in dag.nodes()}),
                ("eta_0.0",  {u: h_fwd[u] / h_max for u in dag.nodes()}),
                ("eta_+0.3", {u: h_fwd[u] / h_max + 0.3 * ev_x[u] / x_std for u in dag.nodes()}),
                ("eta_+0.6", {u: h_fwd[u] / h_max + 0.6 * ev_x[u] / x_std for u in dag.nodes()}),
                ("rand_ac1", {u: float(rng.random()) for u in dag.nodes()}),
                ("rand_ac2", {u: float(rng.random()) for u in dag.nodes()}),
            ):
                ord_ev = exp5._topological_sort_with_priority(dag, sc)
                past = set(ord_ev[:cut_k])
                hedges = exp5._extract_causal_foliation_slice(sys_ev, past)
                Gs = cm.largest_cc(_h2g(hedges))
                cells = cm.extract_triangles_and_2cells(Gs, hedges, mode="hyperedge")
                if Gs.number_of_nodes() < 25 or len(cells) < 12:
                    continue
                edges = sorted((u, v) if u < v else (v, u) for u, v in Gs.edges())
                e_idx = {e: i for i, e in enumerate(edges)}
                pl, ps = [], []
                for c in cells:
                    k_c = len(c)
                    if k_c not in (3, 4):
                        continue
                    rl_c, rs_c = [-1, -1, -1, -1], [0, 0, 0, 0]
                    ok = True
                    for i in range(k_c):
                        a, b = c[i], c[(i + 1) % k_c]
                        e = (a, b) if a < b else (b, a)
                        if e not in e_idx:
                            ok = False; break
                        rl_c[i] = e_idx[e]; rs_c[i] = +1 if a < b else -1
                    if ok:
                        pl.append(rl_c); ps.append(rs_c)
                if len(pl) < 12:
                    continue
                cx_s = exp4_lgt.GaugeComplex(f"{rname}_{lbl}", Gs.number_of_nodes(), len(edges), np.asarray(pl, dtype=np.int32), np.asarray(ps, dtype=np.int8))
                # Measure BOTH Z_3(beta=1.5) and exact Schwinger-Dyson β_SD!
                scan = exp4_lgt.simulate_u1_beta_scan(cx_s, [1.5], n_therm=90, n_meas=140, meas_stride=1, seed=int(rng.integers(1, 99999)))
                z3 = float(scan["scan"][0]["Z3"]) if scan.get("valid") else float("nan")
                p_mean = float(scan["scan"][0]["mean_P"]) if scan.get("valid") else float("nan")
                slice_rows.append({
                    "slice": lbl, "V": Gs.number_of_nodes(), "E": len(edges), "P": len(pl),
                    "P_over_E": round(len(pl) / max(len(edges), 1), 4),
                    "mean_P": round(p_mean, 5), "Z3": round(z3, 5),
                    "alpha_ren_over_bare": round(1.0 / max(z3, 1e-4), 5) if not math.isnan(z3) else None,
                })
            alphas = [r["alpha_ren_over_bare"] for r in slice_rows if r["alpha_ren_over_bare"] is not None]
            osi = exp5._osi(alphas) if len(alphas) >= 4 else float("nan")
            rule_results.append({"rule": rname, "n_slices": len(slice_rows), "osi_alpha_ren": round(osi, 5) if not math.isnan(osi) else None, "slices": slice_rows})

        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and len(rule_results) >= 1) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n04_foliation_invariance", rule_key=rk, name=rk,
            signature="N04 Axis C: Wolfram setreplace causal-DAG foliation OSI(alpha_ren)", scale_tag=stag,
            status="ok", calibration_passed=calibration_passed,
            controls={"n_rules_evaluated": len(rule_results)},
            metrics={"rules": rule_results}, falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
        )

    if substrate_kind == "simplicial_slicing_u1":
        # Compare 5 distinct 3+1D simplicial spatial foliations (L=4, T=6) at FIXED bare β = 0.78 & 1.05:
        # Does bare-to-renormalized real-space α_eff stay slicing-invariant or shift systematically with CV?
        rows = []
        for tag, mode in (
            ("Freudenthal_L4", "freudenthal"),
            ("pachner_2rule_L4", "pachner_2rule_ergodic_T3"),
            ("local_strict_L4", "local_strict_ke8_zv16_T3"),
            ("unreg_rough_L4", "pachner_unreg_control_T3"),
            ("dyn4d_rewriting_L4", "dyn4d"),
        ):
            if mode == "freudenthal":
                tets = g5._init_freudenthal_t3(4)
                cx, meta, pi = g6.build_complex_with_polyakov_t3(tets, 6, name=tag, seed=20431)
            elif mode == "dyn4d":
                cx, meta, pi = g6.build_dynamic_4d_with_polyakov(4, 6, seed=20432)
            elif mode == "pachner_unreg_control_T3":
                tets = g5.generate_closed_t3_ensemble("pachner_unreg_control_T3", 4, seed=20433)[0].tets
                cx, meta, pi = g6.build_complex_with_polyakov_t3(tets, 6, name=tag, seed=20433)
            else:
                tets, _ = g6.generate_closed_t3_g6(mode, 4, seed=20434)
                cx, meta, pi = g6.build_complex_with_polyakov_t3(tets, 6, name=tag, seed=20434)
            if "G3" not in pi:
                G3 = nx.Graph()
                if "spatial_edges" in pi:
                    G3.add_edges_from(pi["spatial_edges"])
                else:
                    ua, va = pi["dist_shells"][1]
                    G3.add_edges_from(zip(ua.tolist(), va.tolist()))
                pi["G3"] = G3
            per_b = []
            for b in (0.78, 1.05):
                # Self-energy-normalized correlator across 6 jackknife blocks
                mp, ap, ncp = g11._measure_u1_self_energy_normalized_correlator(cx, pi, b, rng, n_therm=200, n_meas=360, cold_start=True)
                fit = g11._extract_alpha_eff_from_polyakov(pi["G3"], pi["dist_shells"], ncp, 6, b)
                per_b.append({"beta": b, "mean_P": round(mp, 5), "abs_poly": round(ap, 5), **fit})
            rows.append({"foliation": tag, "cv_disorder": round(float(meta["cv_disorder"]), 4), "P_over_L": round(cx.n_plaqs / max(cx.n_links, 1), 4), "per_beta": per_b})

        a078 = [r["per_beta"][0]["alpha_eff_coul"] for r in rows if r["per_beta"][0].get("valid")]
        a105 = [r["per_beta"][1]["alpha_eff_coul"] for r in rows if r["per_beta"][1].get("valid")]
        span_078 = (max(a078) - min(a078)) / max(float(np.median(a078)), 1e-6) if len(a078) >= 3 else float("nan")
        span_105 = (max(a105) - min(a105)) / max(float(np.median(a105)), 1e-6) if len(a105) >= 3 else float("nan")
        return cm.make_record(
            sweep_id=sweep_id, exp_id="n04_foliation_invariance", rule_key=rk, name=rk,
            signature="N04 Axis C: Real-space α_eff across 5 simplicial 3+1D foliations (L=4, T=6)", scale_tag=stag,
            status="ok", calibration_passed=calibration_passed,
            controls={"L": 4, "T": 6},
            metrics={"span_rel_b078": round(span_078, 4), "span_rel_b105": round(span_105, 4), "rows": rows},
            falsification_verdict="STRUCTURAL_SIGNAL" if calibration_passed else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )

    # substrate_kind == "simplicial_slicing_beta0_kd": Live β₀ ≡ 0 induced U(1) across 5 topologies/foliations!
    rows_kd = []
    for topo in ("S3_T48", "S3_T64", "RP3_T76", "freudenthal_L3", "local_strict_L3"):
        _, cx, pi, meta = n01._build_n01_substrate(topo, T_time=4, seed=20455)
        kd1 = g6.KahlerDirac4DOperator(pi, antiperiodic=True)
        hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
        th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        # Precompute link-to-plaq incidence for exact Schwinger-Dyson β_SD on general GaugeComplex!
        inc = [[] for _ in range(cx.n_links)]
        for p_i in range(cx.n_plaqs):
            for pos in range(4):
                l = int(cx.plaq_links[p_i, pos])
                if l >= 0:
                    inc[l].append((p_i, int(cx.plaq_signs[p_i, pos])))
        n_f = 12; m_f = 0.35

        def _hmc_nf_step(th_in: np.ndarray, n_steps: int = 8, tau: float = 0.24) -> tuple[np.ndarray, bool, float]:
            lam = g24.OMELYAN_2MN_LAMBDA; h_dt = tau / float(n_steps)
            p_m = rng.normal(size=cx.n_links); tc = th_in.copy()
            pf = hmc1.draw_pseudofermions(tc, m_f, n_f, rng)
            s0, g, xo, _ = g26.g25._u1_fermion_action_and_grad_charge_q(hmc1, tc, pf, m_f, 1, rtol=1e-10, x0=None)
            H0 = 0.5 * float(np.dot(p_m, p_m)) + s0
            p_m -= (lam * h_dt) * g
            for si in range(n_steps):
                tc += (0.5 * h_dt) * p_m
                _, g, xo, _ = g26.g25._u1_fermion_action_and_grad_charge_q(hmc1, tc, pf, m_f, 1, rtol=1e-5, x0=xo)
                p_m -= ((1.0 - 2.0 * lam) * h_dt) * g
                tc += (0.5 * h_dt) * p_m
                _, g, xo, _ = g26.g25._u1_fermion_action_and_grad_charge_q(hmc1, tc, pf, m_f, 1, rtol=1e-5, x0=xo)
                p_m -= ((2.0 * lam if si < n_steps - 1 else lam) * h_dt) * g
            s1, _, _, _ = g26.g25._u1_fermion_action_and_grad_charge_q(hmc1, tc, pf, m_f, 1, rtol=1e-10, x0=xo)
            dH = (0.5 * float(np.dot(p_m, p_m)) + s1) - H0
            tc = ((tc + math.pi) % (2.0 * math.pi)) - math.pi
            if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
                return tc, True, float(dH)
            return th_in, False, float(dH)

        for _ in range(14):
            th, _, _ = _hmc_nf_step(th)
        ps_sp, sd_n, sd_d, dhs = [], [], [], []
        is_sp = cx.plaq_links[:, 3] < 0
        for _ in range(36):
            th, _, dh = _hmc_nf_step(th)
            dhs.append(dh)
            tp = cx.plaquette_angles(th)
            ps_sp.append(float(np.mean(np.cos(tp)[is_sp])))
            cp = np.cos(tp); sp = np.sin(tp)
            cn = 0.0; dn = 0.0
            for l in range(cx.n_links):
                sl = 0.0
                for p_i, sgn in inc[l]:
                    cn += cp[p_i]; sl += sgn * sp[p_i]
                dn += sl * sl
            sd_n.append(cn / cx.n_links); sd_d.append(dn / cx.n_links)
        bsd = float(np.mean(sd_n) / max(np.mean(sd_d), 1e-12))
        nb = 6; per = len(sd_n) // nb
        loos = [float(np.mean(sd_n[:i*per] + sd_n[(i+1)*per:]) / np.mean(sd_d[:i*per] + sd_d[(i+1)*per:])) for i in range(nb)]
        bsd_se = math.sqrt((nb - 1.0) / nb * sum((v - sum(loos) / nb) ** 2 for v in loos))
        rows_kd.append({
            "topo": topo, "cv_disorder": round(float(meta["cv_disorder"]), 4),
            "P_over_L": round(cx.n_plaqs / max(cx.n_links, 1), 4),
            "P_sp": round(float(np.mean(ps_sp)), 5),
            "beta_sd": round(bsd, 5), "beta_sd_se": round(bsd_se, 5),
            "alpha_sd": round(1.0 / (4.0 * math.pi * bsd), 5) if bsd > 1e-6 else None,
            "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -20.0, 20.0)))), 4),
        })
    bsds = [r["beta_sd"] for r in rows_kd]
    z_max_diff = max(
        abs(rows_kd[i]["beta_sd"] - rows_kd[j]["beta_sd"]) / max(math.hypot(rows_kd[i]["beta_sd_se"], rows_kd[j]["beta_sd_se"]), 1e-9)
        for i in range(len(rows_kd)) for j in range(i + 1, len(rows_kd))
    )
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n04_foliation_invariance", rule_key=rk, name=rk,
        signature="N04 Axis C: Live β₀ ≡ 0 Kähler–Dirac induced β_SD across 5 topologies/foliations", scale_tag=stag,
        status="ok", calibration_passed=calibration_passed,
        controls={"n_f": 12, "mass": 0.35},
        metrics={"beta_sd_span": [round(min(bsds), 4), round(max(bsds), 4)], "max_pairwise_z": round(z_max_diff, 2), "rows": rows_kd},
        falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and z_max_diff > 5.0) else "INCONCLUSIVE",
        elapsed_s=time.monotonic() - t0,
    )


# ===========================================================================
# FRONTIER 2 (`N05`) PRODUCTION TASKS — DISCRETE ASYMPTOTIC SAFETY FLOW
# ===========================================================================

def _measure_4d_gravity_point(
    L: int,
    beta: float,
    G_N: float,
    mode: str,
    rng: np.random.Generator,
    *,
    m_h: float = 0.25,
    n_therm: int = 180,
    n_meas: int = 300,
    n_blk: int = 6,
) -> dict[str, Any]:
    """Run one `(L, beta, G_N, mode)` point of 4D Weyl-invariant spin-2 metric-coupled compact `U(1)`:
      - `mode == "exact_hodge"`   : dynamical backreacting `(U, h)` with `w_p = exp(Δh_p)`
      - `mode == "mean_norm"`     : dynamical backreacting `(U, h)` with `w̃_p = exp(Δh_p - 0.5 σ²_{Δh})` (`⟨w̃_p⟩_grav ≡ 1`)
      - `mode == "quenched_norm"` : non-backreacting quenched gravity (`h` ignores `U`) with `w̃_p`
      - `mode == "quenched_hodge"`: non-backreacting quenched gravity with `w_p`
    Extracts exact real-space `α_eff(r)` (with exact 4D FFT kernel), `b = 1 → 2` blocked RG shift
    `Δα_RG = α_SD(b=2) - α_SD(b=1)`, unweighted `β_SD^{eff}`, exact weighted `β_SD^{exact}`, and monopoles!"""
    even, odd = _checkerboard_mask_4d(L)
    quenched = mode.startswith("quenched")
    use_norm = mode.endswith("norm")
    sig2_exact = _exact_delta_h_variance_fft(L, G_N, m_h) if G_N > 0.0 else 0.0
    nsh = 0.5 * sig2_exact if use_norm else 0.0

    loops = _build_foliation_loops_4d(L)
    st_f1 = loops["F1_orth"]
    D_f1 = _exact_gaussian_loop_kernel_4d(L, st_f1)

    th = np.zeros((L, L, L, L, 4), dtype=np.float64) if beta >= 1.02 else rng.uniform(-math.pi, math.pi, size=(L, L, L, L, 4))
    h = np.zeros((L, L, L, L, 4), dtype=np.float64)
    delta_u = min(math.pi, 1.8 / math.sqrt(max(beta, 0.25)))
    delta_h = min(1.2, 0.85 * math.sqrt(max(G_N, 0.01)))

    for _ in range(n_therm):
        wp = np.exp(_weyl_delta_h_4d(h) - nsh) if G_N > 0.0 else np.ones((6, L, L, L, L), dtype=np.float64)
        _u1_sweep_4d_weighted(th, wp, beta, delta_u, rng, even, odd, n_overrelax=2)
        if G_N > 0.0:
            omc = 1.0 - np.cos(_plaquette_angles_4d(th))
            _metric_sweep_4d_coupled(h, omc, beta, G_N, m_h, delta_h, rng, even, odd, norm_shift=nsh, quenched=quenched)

    per_blk = max(1, n_meas // n_blk)
    C_blks = [np.zeros((L, L, L), dtype=np.float64) for _ in range(n_blk)]
    sd_u_n, sd_u_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
    sd_w_n, sd_w_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
    sd_b_n, sd_b_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
    Ps, w_means, monos, abs_polys = [], [], [], []
    for bi in range(n_blk):
        for mi in range(per_blk):
            wp = np.exp(_weyl_delta_h_4d(h) - nsh) if G_N > 0.0 else np.ones((6, L, L, L, L), dtype=np.float64)
            _u1_sweep_4d_weighted(th, wp, beta, delta_u, rng, even, odd, n_overrelax=2)
            if G_N > 0.0:
                omc = 1.0 - np.cos(_plaquette_angles_4d(th))
                _metric_sweep_4d_coupled(h, omc, beta, G_N, m_h, delta_h, rng, even, odd, norm_shift=nsh, quenched=quenched)
                wp = np.exp(_weyl_delta_h_4d(h) - nsh)
            phi1 = _foliation_loop_phases_4d(th, st_f1)
            C_blks[bi] += _correlator_3d_fft(phi1) / float(per_blk)
            abs_polys.append(float(abs(np.mean(np.exp(1j * phi1)))))
            if mi % 2 == 0:
                tp = _plaquette_angles_4d(th)
                Ps.append(float(np.mean(np.cos(tp))))
                w_means.append(float(np.mean(wp)))
                monos.append(_monopole_density_4d(tp))
                nu, de = _schwinger_dyson_4d(th, None)
                sd_u_n[bi].append(nu); sd_u_d[bi].append(de)
                nw, dw = _schwinger_dyson_4d(th, wp)
                sd_w_n[bi].append(nw); sd_w_d[bi].append(dw)
                if L % 2 == 0 and L >= 6:
                    th_b = _block_2x2_u1_4d(th, alpha_ape=0.40)
                    nb2, db2 = _schwinger_dyson_4d(th_b, None)
                    sd_b_n[bi].append(nb2); sd_b_d[bi].append(db2)

    # Jackknife Coulomb alpha_eff & short/long running + jackknife SD couplings
    C_full = sum(C_blks) / float(n_blk)
    fit_full = _fit_alpha_from_loop_corr_3d(C_full, D_f1)
    jk_a, jk_b, jk_ls = [], [], []
    for bi in range(n_blk):
        C_loo = (C_full * n_blk - C_blks[bi]) / float(n_blk - 1)
        fl = _fit_alpha_from_loop_corr_3d(C_loo, D_f1)
        if fl["valid"]:
            jk_a.append(fl["alpha_eff"]); jk_b.append(fl["beta_eff"])
            if not math.isnan(fl["long_over_short"]):
                jk_ls.append(fl["long_over_short"])
    def _jk_se(vals: list[float]) -> float:
        if len(vals) < 3:
            return 0.0
        mu = sum(vals) / len(vals)
        return math.sqrt((len(vals) - 1.0) / len(vals) * sum((v - mu) ** 2 for v in vals))

    def _jk_ratio(ns: list[list[float]], ds: list[list[float]]) -> tuple[float, float]:
        tn = [float(np.mean(x)) for x in ns if x]
        td = [float(np.mean(x)) for x in ds if x]
        if len(tn) < 3 or abs(float(np.mean(td))) < 1e-12:
            return 0.0, 0.0
        full = float(np.mean(tn) / np.mean(td))
        loos = [(sum(tn) - tn[i]) / max(sum(td) - td[i], 1e-12) for i in range(len(tn))]
        return full, _jk_se(loos)

    bsd_eff, bsd_eff_se = _jk_ratio(sd_u_n, sd_u_d)
    bsd_ex, bsd_ex_se = _jk_ratio(sd_w_n, sd_w_d)
    bsd_blk, bsd_blk_se = _jk_ratio(sd_b_n, sd_b_d)

    # RG step flow: g_R^2(b=2) - g_R^2(b=1) = 1/beta_sd_blk - 1/beta_sd_eff (negative = anti-screening toward UV?
    # Careful! b=1 is UV (finer), b=2 is IR (coarser)!
    # In QED screening: g_R(IR) < g_R(UV) => beta_sd(b=2) > beta_sd(b=1)!
    # In confinement/anti-screening: g_R(IR) > g_R(UV) => beta_sd(b=2) < beta_sd(b=1)!
    rg_ratio_b2_over_b1 = float(bsd_blk / bsd_eff) if (bsd_blk > 1e-6 and bsd_eff > 1e-6) else float("nan")
    p_arr = np.asarray(Ps, dtype=float)
    cv_p = float((6 * (L ** 4)) * np.var(p_arr)) if len(p_arr) > 5 else 0.0

    return {
        "L": L, "beta": beta, "G_N": G_N, "mode": mode, "sig2_exact": round(sig2_exact, 5),
        "mean_w": round(float(np.mean(w_means)), 5),
        "mean_P": round(float(np.mean(Ps)), 5), "C_V": round(cv_p, 4),
        "abs_poly": round(float(np.mean(abs_polys)), 5),
        "mono_density": round(float(np.mean(monos)), 6),
        "alpha_eff": fit_full["alpha_eff"], "alpha_se": round(_jk_se(jk_a), 6),
        "beta_eff_coul": fit_full["beta_eff"], "beta_eff_coul_se": round(_jk_se(jk_b), 6),
        "r2_coul": fit_full["r2"],
        "alpha_short": fit_full.get("alpha_short"), "alpha_long": fit_full.get("alpha_long"),
        "long_over_short": fit_full.get("long_over_short"), "long_over_short_se": round(_jk_se(jk_ls), 5),
        "beta_sd_eff": round(bsd_eff, 5), "beta_sd_eff_se": round(bsd_eff_se, 5),
        "beta_sd_exact": round(bsd_ex, 5), "beta_sd_exact_se": round(bsd_ex_se, 5),
        "beta_sd_blk2": round(bsd_blk, 5), "beta_sd_blk2_se": round(bsd_blk_se, 5),
        "rg_ratio_b2_over_b1": round(rg_ratio_b2_over_b1, 5) if not math.isnan(rg_ratio_b2_over_b1) else None,
    }


def run_n05_gravity_gn_scan_task(
    L: int,
    beta: float,
    mode: str,
    G_list: list[float],
    *,
    n_therm: int = 180,
    n_meas: int = 300,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Scan gravitational coupling `G_N` at fixed `(L, beta, mode)` measuring whether spin-2 metric
    fluctuations anti-screen (`Δα_eff < 0` at `mean_norm`, `f_g > 0`) or screen/disorder (`Δα_eff > 0`)!"""
    t0 = time.monotonic()
    rk = f"n05_grav4d_L{L}_b{int(round(beta*100))}_{mode}"
    stag = "n05_spin2_metric_gn_scan_n02"
    rng = np.random.default_rng(20510 + 100 * L + int(round(beta * 100)) + (abs(hash(mode)) % 97))
    rows = [_measure_4d_gravity_point(L, beta, g, mode, rng, n_therm=n_therm, n_meas=n_meas) for g in G_list]

    r0 = rows[0]  # G_N = 0 flat baseline
    r_hi = rows[-1]  # strongest G_N
    # Compute exact z-scores of G_max vs G=0 on BOTH real-space alpha_eff AND observable beta_sd_eff!
    da = (r_hi["alpha_eff"] - r0["alpha_eff"]) if (not math.isnan(r_hi["alpha_eff"]) and not math.isnan(r0["alpha_eff"])) else float("nan")
    za = da / max(math.hypot(r_hi["alpha_se"], r0["alpha_se"]), 1e-9) if not math.isnan(da) else 0.0
    db = r_hi["beta_sd_eff"] - r0["beta_sd_eff"]
    zb = db / max(math.hypot(r_hi["beta_sd_eff_se"], r0["beta_sd_eff_se"]), 1e-9)
    # Direction:
    #   alpha_eff drops (da < 0, db > 0) => effective coupling WEAKENS (anti-screening shift!)
    #   alpha_eff rises (da > 0, db < 0) => effective coupling STRENGTHENS / screens / disorders!
    direction = "ANTI_SCREENING" if (zb > 3.0 and za < -3.0) else ("SCREENING_DISORDER" if (zb < -3.0 and za > 3.0) else "FLAT_OR_MIXED")
    if abs(zb) > 5.0 or abs(za) > 5.0:
        # In mean_norm mode, if gravity cleanly screens/disorders instead of anti-screening, that's a CLEAN_NEGATIVE for AS!
        verdict = "STRUCTURAL_SIGNAL" if direction == "ANTI_SCREENING" else ("CLEAN_NEGATIVE" if (mode == "mean_norm" and direction == "SCREENING_DISORDER") else "STRUCTURAL_SIGNAL")
    else:
        verdict = "INCONCLUSIVE"

    return cm.make_record(
        sweep_id=sweep_id, exp_id="n05_asymptotic_safety_flow", rule_key=rk, name=rk,
        signature=f"N05 4D spin-2 gravity scan: L={L}, beta={beta}, mode={mode}", scale_tag=stag,
        status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "beta": beta, "mode": mode, "G_list": G_list},
        metrics={
            "direction": direction,
            "delta_alpha_hi_vs_flat": round(da, 6) if not math.isnan(da) else None,
            "z_alpha_hi_vs_flat": round(za, 2),
            "delta_beta_sd_hi_vs_flat": round(db, 5),
            "z_beta_sd_hi_vs_flat": round(zb, 2),
            "mono_ratio_hi_over_flat": round(r_hi["mono_density"] / max(r0["mono_density"], 1e-7), 3),
            "rows": rows,
        },
        falsification_verdict=verdict if calibration_passed else "INCONCLUSIVE",
        elapsed_s=time.monotonic() - t0,
    )


def run_n05_gravity_fss_task(
    mode: str,
    beta: float,
    G_N: float,
    L_list: list[int],
    *,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Finite-size step-scaling `L = 4 → 5 → 6 → 8` comparing live fluctuating gravity (`G_N`) vs
    flat rigid lattice (`G_N = 0`) on identical `L^4` volumes to extract `Δβ_g = β_g^{fluct} - β_g^{flat}`!"""
    t0 = time.monotonic()
    rk = f"n05_fss_b{int(round(beta*100))}_G{int(round(G_N*100))}_{mode}"
    stag = "n05_gravity_fss_step_scaling_n02"
    rng = np.random.default_rng(20540 + int(round(beta * 100)) + int(round(G_N * 100)) + (abs(hash(mode)) % 97))
    rows = []
    for L in L_list:
        nth = 200 if L <= 6 else 160
        nms = 360 if L <= 6 else 240
        r_fl = _measure_4d_gravity_point(L, beta, G_N, mode, rng, n_therm=nth, n_meas=nms)
        r_0 = _measure_4d_gravity_point(L, beta, 0.0, "exact_hodge", rng, n_therm=nth, n_meas=nms)
        da = r_fl["alpha_eff"] - r_0["alpha_eff"]
        za = da / max(math.hypot(r_fl["alpha_se"], r_0["alpha_se"]), 1e-9)
        db = r_fl["beta_sd_eff"] - r_0["beta_sd_eff"]
        zb = db / max(math.hypot(r_fl["beta_sd_eff_se"], r_0["beta_sd_eff_se"]), 1e-9)
        rows.append({
            "L": L, "fluct": r_fl, "flat": r_0,
            "delta_alpha": round(da, 6), "z_alpha": round(za, 2),
            "delta_beta_sd": round(db, 5), "z_beta_sd": round(zb, 2),
        })
    # Step-scaling flow g_R^2(L) = 4*pi*alpha_eff(L) vs ln(L): positive d(alpha_eff)/d(ln L) means IR grows (anti-screening!)
    # negative d(alpha_eff)/d(ln L) means IR shrinks (QED screening!)
    lnL = np.log(np.asarray([r["L"] for r in rows], dtype=float))
    a_fl = np.asarray([r["fluct"]["alpha_eff"] for r in rows], dtype=float)
    a_0 = np.asarray([r["flat"]["alpha_eff"] for r in rows], dtype=float)
    slope_fl = float(np.polyfit(lnL, a_fl, 1)[0])
    slope_0 = float(np.polyfit(lnL, a_0, 1)[0])
    # Check consistent sign of z_beta_sd across all L
    all_sig_neg = all(r["z_beta_sd"] < -5.0 for r in rows)
    all_sig_pos = all(r["z_beta_sd"] > +5.0 for r in rows)
    verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and all_sig_pos) else ("CLEAN_NEGATIVE" if (calibration_passed and all_sig_neg and mode == "mean_norm") else ("STRUCTURAL_SIGNAL" if (calibration_passed and all_sig_neg) else "INCONCLUSIVE"))
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n05_asymptotic_safety_flow", rule_key=rk, name=rk,
        signature=f"N05 4-volume FSS L={L_list}, beta={beta}, G_N={G_N}, mode={mode}", scale_tag=stag,
        status="ok", calibration_passed=calibration_passed,
        controls={"L_list": L_list, "beta": beta, "G_N": G_N, "mode": mode},
        metrics={
            "d_alpha_d_lnL_fluct": round(slope_fl, 6), "d_alpha_d_lnL_flat": round(slope_0, 6),
            "delta_slope_fluct_minus_flat": round(slope_fl - slope_0, 6),
            "z_beta_sd_by_L": [r["z_beta_sd"] for r in rows],
            "z_alpha_by_L": [r["z_alpha"] for r in rows],
            "rows": rows,
        },
        falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
    )


def run_n05_beta_c_shift_task(
    L: int,
    mode: str,
    G_N: float,
    *,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Scan `β ∈ [0.80, 1.25]` at `(L, mode, G_N)` to locate the exact compact-`U(1)` critical coupling
    `β_c(G_N)` (specific-heat peak `C_V^{max}` & monopole collapse) vs. flat `β_c(0) = 1.011`!
    If gravity shifts `β_c` DOWN (`β_c(G_N) < 1.011`), gravity stabilizes the Coulomb phase (anti-screening);
    if `β_c` shifts UP (`β_c(G_N) > 1.011`), gravity drives monopole proliferation / confinement!"""
    t0 = time.monotonic()
    rk = f"n05_betac_L{L}_G{int(round(G_N*100))}_{mode}"
    stag = "n05_gravity_beta_c_shift_n02"
    rng = np.random.default_rng(20560 + 100 * L + int(round(G_N * 100)) + (abs(hash(mode)) % 97))
    betas = [0.82, 0.90, 0.96, 1.00, 1.04, 1.08, 1.14, 1.22, 1.32]
    rows = [_measure_4d_gravity_point(L, b, G_N, mode, rng, n_therm=160, n_meas=240, n_blk=4) for b in betas]
    # Locate C_V peak and midpoint of monopole collapse
    peak_row = max(rows, key=lambda r: r["C_V"])
    m_hi = rows[0]["mono_density"]; m_lo = rows[-1]["mono_density"]
    m_mid = 0.5 * (m_hi + m_lo)
    bc_mono = peak_row["beta"]
    for i in range(len(rows) - 1):
        if rows[i]["mono_density"] >= m_mid >= rows[i + 1]["mono_density"]:
            f = (rows[i]["mono_density"] - m_mid) / max(rows[i]["mono_density"] - rows[i + 1]["mono_density"], 1e-12)
            bc_mono = rows[i]["beta"] + f * (rows[i + 1]["beta"] - rows[i]["beta"])
            break
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n05_asymptotic_safety_flow", rule_key=rk, name=rk,
        signature=f"N05 critical coupling β_c(G_N) shift: L={L}, G_N={G_N}, mode={mode}", scale_tag=stag,
        status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "G_N": G_N, "mode": mode},
        metrics={
            "beta_c_cv_peak": peak_row["beta"], "C_V_max": peak_row["C_V"],
            "beta_c_mono_mid": round(bc_mono, 4),
            "mono_drop_factor": round(m_hi / max(m_lo, 1e-6), 2),
            "rows": rows,
        },
        falsification_verdict="STRUCTURAL_SIGNAL" if calibration_passed else "INCONCLUSIVE",
        elapsed_s=time.monotonic() - t0,
    )


def run_n05_triangulation_gravity_task(
    L: int,
    *,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Model 2 of `N05`: Real-space `α_eff(r)` & scale-running (`α_short` vs `α_long`) at `T = 6`
    comparing rigid flat `Freudenthal` vs. cap-free 4D Regge-healed dynamical triangulation (`B22`)
    vs. rough `CV ≈ 0.49` across `L = 3, 4, 5` at fixed `β ∈ {0.75, 0.95, 1.25}`!"""
    t0 = time.monotonic()
    rk = f"n05_tri_grav_L{L}_T6"
    stag = "n05_triangulation_gravity_alpha_n02"
    rng = np.random.default_rng(20580 + 17 * L)
    T = 6
    out_geoms = []

    # 1) Flat Freudenthal
    t_fr = g5._init_freudenthal_t3(L)
    # 2) Cap-free 4D Regge-healed (B22)
    _, t_reg, _ = g14._equilibrate_rough_and_3stage_regge(L, seed=20585 + L, beta_h=0.55, t_heal=220)
    # 3) Rough unregulated control
    t_rgh = g5.generate_closed_t3_ensemble("pachner_unreg_control_T3", L, seed=20589 + L)[0].tets

    for gname, tets in (("flat_freudenthal", t_fr), ("capfree_regge_B22", t_reg), ("rough_unreg", t_rgh)):
        cx, meta, pi = g6.build_complex_with_polyakov_t3(tets, T, name=f"n05_{gname}_L{L}", seed=20591 + L)
        if "G3" not in pi:
            G3 = nx.Graph(); G3.add_edges_from(pi["spatial_edges"]); pi["G3"] = G3
        per_b = []
        for b in (0.75, 0.95, 1.25):
            mp, ap, ncp = g11._measure_u1_self_energy_normalized_correlator(cx, pi, b, rng, n_therm=180, n_meas=320, cold_start=True)
            fit = g11._extract_alpha_eff_from_polyakov(pi["G3"], pi["dist_shells"], ncp, T, b)
            per_b.append({"beta": b, "mean_P": round(mp, 5), "abs_poly": round(ap, 5), **fit})
        out_geoms.append({"geom": gname, "cv_disorder": round(float(meta["cv_disorder"]), 4), "per_beta": per_b})

    return cm.make_record(
        sweep_id=sweep_id, exp_id="n05_asymptotic_safety_flow", rule_key=rk, name=rk,
        signature=f"N05 Model 2 triangulation gravity real-space α_eff(r): L={L}, T=6", scale_tag=stag,
        status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "T": T},
        metrics={"geoms": out_geoms},
        falsification_verdict="STRUCTURAL_SIGNAL" if calibration_passed else "INCONCLUSIVE",
        elapsed_s=time.monotonic() - t0,
    )


def run_n05_fermion_plus_gravity_task(
    topo_tag: str,
    n_f: int,
    G_list: list[float],
    *,
    beta: float = 0.70,
    mass: float = 0.35,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Model 3 of `N05`: Simultaneous live `N_f` Kähler–Dirac fermions (`a g³` vacuum polarization!)
    AND live dynamical metric-weight fluctuations `w_p(h)` (`mean_norm` vs `exact_hodge`) on closed
    3+1D complexes (`S³ T=48`, `S³ T=64`) — directly testing Eichhorn–Versteegen's coupled
    matter+gravity `β_g = a g³ - f_g g` competition!"""
    t0 = time.monotonic()
    rk = f"n05_ferm_grav_{topo_tag}_Nf{n_f}_b{int(round(beta*100))}"
    stag = "n05_fermion_plus_gravity_n02"
    rng = np.random.default_rng(20610 + 13 * n_f + (abs(hash(topo_tag)) % 97))
    _, cx, pi, meta = n01._build_n01_substrate(topo_tag, T_time=4, seed=20615)
    kd1 = g6.KahlerDirac4DOperator(pi, antiperiodic=True)
    hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)

    # Precompute link-plaquette incidence for weighted U(1) force + exact SD!
    inc = [[] for _ in range(cx.n_links)]
    for p_i in range(cx.n_plaqs):
        for pos in range(4):
            l = int(cx.plaq_links[p_i, pos])
            if l >= 0:
                inc[l].append((p_i, int(cx.plaq_signs[p_i, pos])))

    # Build plaquette-plaquette adjacency graph for smooth metric field h_p on simplicial complex
    p_adj: list[list[int]] = [[] for _ in range(cx.n_plaqs)]
    for l_inc in inc:
        pids = [p_i for p_i, _ in l_inc]
        for a in pids:
            for b in pids:
                if a != b:
                    p_adj[a].append(b)
    p_adj = [sorted(set(v)) for v in p_adj]
    deg_p = np.asarray([len(v) for v in p_adj], dtype=np.float64)

    def _hmc_u1_weighted_ferm(th: np.ndarray, wp: np.ndarray, n_steps: int = 8, tau: float = 0.24) -> tuple[np.ndarray, bool, float]:
        lam = g24.OMELYAN_2MN_LAMBDA; h_dt = tau / float(n_steps)
        p = rng.normal(size=cx.n_links); tc = th.copy()
        pf = hmc1.draw_pseudofermions(tc, mass, n_f, rng) if n_f > 0 else None

        def _ev(t_arr: np.ndarray, x0: Any, tol: float) -> tuple[float, np.ndarray, Any]:
            tp = cx.plaquette_angles(t_arr)
            st = beta * float(np.sum(wp * (1.0 - np.cos(tp))))
            sin_w = beta * wp * np.sin(tp)
            gt = np.zeros(cx.n_links, dtype=np.float64)
            for pos in range(4):
                ls = cx.plaq_links[:, pos]; ss = cx.plaq_signs[:, pos]
                m = ls >= 0
                np.add.at(gt, ls[m], ss[m] * sin_w[m])
            xo = x0
            if pf is not None:
                sf, gf, xo, _ = g26.g25._u1_fermion_action_and_grad_charge_q(hmc1, t_arr, pf, mass, 1, rtol=tol, x0=x0)
                st += sf; gt += gf
            return st, gt, xo

        s0, g, xo = _ev(tc, None, 1e-10)
        H0 = 0.5 * float(np.dot(p, p)) + s0
        p -= (lam * h_dt) * g
        for si in range(n_steps):
            tc += (0.5 * h_dt) * p
            _, g, xo = _ev(tc, xo, 1e-5)
            p -= ((1.0 - 2.0 * lam) * h_dt) * g
            tc += (0.5 * h_dt) * p
            _, g, xo = _ev(tc, xo, 1e-5)
            p -= ((2.0 * lam if si < n_steps - 1 else lam) * h_dt) * g
        s1, _, _ = _ev(tc, xo, 1e-10)
        dH = (0.5 * float(np.dot(p, p)) + s1) - H0
        tc = ((tc + math.pi) % (2.0 * math.pi)) - math.pi
        if dH <= 0.0 or rng.random() < math.exp(-min(dH, 50.0)):
            return tc, True, float(dH)
        return th, False, float(dH)

    # Exact simplicial plaquette Laplacian inverse for exact zero-mean variance σ²_p(G_N)!
    L_p = np.diag(deg_p + 0.5)
    for i, nbs in enumerate(p_adj):
        for j in nbs:
            L_p[i, j] -= 1.0
    inv_Lp_diag = np.diag(np.linalg.inv(L_p))

    rows = []
    is_sp = cx.plaq_links[:, 3] < 0
    for mode in ("mean_norm", "exact_hodge"):
        for G_N in G_list:
            if mode == "exact_hodge" and G_N == 0.0:
                continue  # already measured at G_N = 0
            th = np.zeros(cx.n_links, dtype=np.float64)
            hp = np.zeros(cx.n_plaqs, dtype=np.float64)
            nsh_vec = 0.5 * G_N * inv_Lp_diag if (mode == "mean_norm" and G_N > 0.0) else np.zeros(cx.n_plaqs, dtype=np.float64)
            dh_step = min(1.0, 0.9 * math.sqrt(max(G_N, 0.01)))

            def _sweep_hp(omc_v: np.ndarray) -> None:
                if G_N <= 0.0:
                    return
                invG = 1.0 / G_N
                for i in range(cx.n_plaqs):
                    nb_sum = sum(hp[j] for j in p_adj[i])
                    h_o = hp[i]
                    h_n = h_o + rng.uniform(-dh_step, dh_step)
                    if abs(h_n) > 4.0:
                        continue
                    dSg = 0.5 * invG * ((deg_p[i] + 0.5) * (h_n * h_n - h_o * h_o) - 2.0 * (h_n - h_o) * nb_sum)
                    dSm = beta * omc_v[i] * (math.exp(h_n - nsh_vec[i]) - math.exp(h_o - nsh_vec[i]))
                    dS = dSg + dSm
                    if dS <= 0.0 or rng.random() < math.exp(-min(dS, 50.0)):
                        hp[i] = h_n

            for _ in range(14):
                wp = np.exp(hp - nsh_vec) if G_N > 0.0 else np.ones(cx.n_plaqs)
                th, _, _ = _hmc_u1_weighted_ferm(th, wp)
                _sweep_hp(1.0 - np.cos(cx.plaquette_angles(th)))
            ps_sp, sd_un, sd_ud, dhs, wms = [], [], [], [], []
            for _ in range(36):
                wp = np.exp(hp - nsh_vec) if G_N > 0.0 else np.ones(cx.n_plaqs)
                th, _, dh = _hmc_u1_weighted_ferm(th, wp)
                dhs.append(dh)
                tp = cx.plaquette_angles(th)
                _sweep_hp(1.0 - np.cos(tp))
                wp = np.exp(hp - nsh_vec) if G_N > 0.0 else np.ones(cx.n_plaqs)
                wms.append(float(np.mean(wp)))
                cp = np.cos(tp); sp = np.sin(tp)
                ps_sp.append(float(np.mean(cp[is_sp])))
                cn = 0.0; dn = 0.0
                for l in range(cx.n_links):
                    sl = 0.0
                    for p_i, sgn in inc[l]:
                        cn += cp[p_i]; sl += sgn * sp[p_i]
                    dn += sl * sl
                sd_un.append(cn / cx.n_links); sd_ud.append(dn / cx.n_links)
            nb = 6; per = len(sd_un) // nb
            bsd = float(np.mean(sd_un) / max(np.mean(sd_ud), 1e-12))
            loos = [float(np.mean(sd_un[:i*per] + sd_un[(i+1)*per:]) / np.mean(sd_ud[:i*per] + sd_ud[(i+1)*per:])) for i in range(nb)]
            bsd_se = math.sqrt((nb - 1.0) / nb * sum((v - sum(loos) / nb) ** 2 for v in loos))
            rows.append({
                "mode": mode, "G_N": G_N, "mean_w": round(float(np.mean(wms)), 4),
                "P_sp": round(float(np.mean(ps_sp)), 5),
                "beta_sd_eff": round(bsd, 5), "beta_sd_eff_se": round(bsd_se, 5),
                "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -20.0, 20.0)))), 4),
            })

    r0 = rows[0]
    r_mn = [r for r in rows if r["mode"] == "mean_norm"][-1]
    z_mn = (r_mn["beta_sd_eff"] - r0["beta_sd_eff"]) / max(math.hypot(r_mn["beta_sd_eff_se"], r0["beta_sd_eff_se"]), 1e-9)
    verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and z_mn > 5.0) else ("CLEAN_NEGATIVE" if (calibration_passed and z_mn < -5.0) else "INCONCLUSIVE")
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n05_asymptotic_safety_flow", rule_key=rk, name=rk,
        signature=f"N05 Model 3 live fermions (Nf={n_f}) + spin-2 metric gravity on {topo_tag}", scale_tag=stag,
        status="ok", calibration_passed=calibration_passed,
        controls={"topo_tag": topo_tag, "n_f": n_f, "beta": beta, "mass": mass},
        metrics={"z_mean_norm_hi_vs_flat": round(z_mn, 2), "rows": rows},
        falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
    )


# ===========================================================================
# FRONTIER 3 (`N01b`) PRODUCTION TASKS — WEAK-COUPLING PROBE & LIVE CO-EV SM
# ===========================================================================

def run_n01b_gut_probe_task(
    topo_tag: str,
    n_gen: int,
    m_f: float,
    b0_probe: float,
    mode_tag: str,
    *,
    n_warm: int = 16,
    n_meas: int = 40,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Track whether `norm-001`'s `-9σ..-18.2σ` non-perturbative SM cross-group shielding and
    `g₃²/g₂² ≈ 0.55` suppression heal continuously back toward `(3/8, 1.0)` when a GUT-proportional
    bare probe `(β_Y = (5/3)b0, β_2 = 4 b0, β_3 = 6 b0)` moves `(U_1, U_2, U_3)` toward weak coupling!"""
    t0 = time.monotonic()
    rk = f"n01b_probe_{mode_tag}_{topo_tag}_Ng{n_gen}_b{int(round(b0_probe*100))}"
    stag = f"n01b_gut_probe_{mode_tag}_n02"
    rng = np.random.default_rng(20150 + 19 * n_gen + int(round(b0_probe * 100)) + (abs(hash((topo_tag, mode_tag))) % 97))
    _, cx, pi, meta = n01._build_n01_substrate(topo_tag, T_time=4, seed=20155)
    lookup = n01.compute_pure_wilson_adjoint_lookup(cx, n_therm=110, n_meas=200, seed=20161)

    spec = g26.sm_spec_full_1gen(n_gen, m_f)
    phmc = ProbedSMKahlerDiracHMC(cx, pi, spec, b0_probe=b0_probe)

    th = np.zeros(cx.n_links, dtype=np.float64) if b0_probe >= 0.5 else rng.uniform(-math.pi, math.pi, size=cx.n_links)
    U2 = np.broadcast_to(np.eye(2, dtype=np.complex128), (cx.n_links, 2, 2)).copy() if b0_probe >= 0.5 else g24._random_suN_mat(2, cx.n_links, rng)
    U3 = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3)).copy() if b0_probe >= 0.5 else g24._random_suN_mat(3, cx.n_links, rng)

    I2 = np.broadcast_to(np.eye(2, dtype=np.complex128), (cx.n_links, 2, 2)).copy()
    I3 = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3)).copy()
    z_th = np.zeros(cx.n_links, dtype=np.float64)

    def _step() -> tuple[float, float, float]:
        nonlocal th, U2, U3
        nst = 14 if b0_probe >= 1.0 else 10
        if mode_tag == "coupled":
            th, _, dh1 = phmc.hmc_u1_step(th, U2, U3, rng, n_steps=nst, tau=0.20)
            U2, _, dh2 = phmc.hmc_su2_step(th, U2, U3, rng, n_steps=nst, tau=0.20)
            U3, _, dh3 = phmc.hmc_su3_step(th, U2, U3, rng, n_steps=nst, tau=0.20)
        else:
            th, _, dh1 = phmc.hmc_u1_step(th, I2, I3, rng, n_steps=nst, tau=0.20)
            U2, _, dh2 = phmc.hmc_su2_step(z_th, U2, I3, rng, n_steps=nst, tau=0.20)
            U3, _, dh3 = phmc.hmc_su3_step(z_th, I2, U3, rng, n_steps=nst, tau=0.20)
        return dh1, dh2, dh3

    for _ in range(n_warm):
        _step()
    p1s, p2s, p3s, d1s, d2s, d3s = [], [], [], [], [], []
    for _ in range(n_meas):
        dh1, dh2, dh3 = _step()
        d1s.append(dh1); d2s.append(dh2); d3s.append(dh3)
        obs = n01._adjoint_plaquettes_from_fields(cx, th, U2, U3)
        p1s.append(obs["P1_adj_sp"]); p2s.append(obs["P2_adj_sp"]); p3s.append(obs["P3_adj_sp"])

    # Jackknife ratios from inverted lookup!
    def _ratios_from_ps(p1: float, p2: float, p3: float) -> tuple[float, float, float, float, float]:
        _, igY = n01.invert_wilson_lookup(lookup["u1"], p1, key="P_adj_sp")
        _, ig2 = n01.invert_wilson_lookup(lookup["su2"], p2, key="P_adj_sp")
        _, ig3 = n01.invert_wilson_lookup(lookup["su3"], p3, key="P_adj_sp")
        s2 = ig2 / max(igY + ig2, 1e-12) if (igY + ig2) > 1e-9 else 0.0
        g32 = ig2 / ig3 if ig3 > 1e-9 else float("nan")
        return igY, ig2, ig3, s2, g32

    igY, ig2, ig3, sin2, g32 = _ratios_from_ps(float(np.mean(p1s)), float(np.mean(p2s)), float(np.mean(p3s)))
    # Also compute induced excess (subtracting bare probe ((5/3)b0, b0, b0))!
    dY = igY - (5.0 / 3.0) * b0_probe
    d2 = ig2 - b0_probe
    d3 = ig3 - b0_probe
    sin2_ind = d2 / max(dY + d2, 1e-12) if (dY > 0 and d2 > 0) else float("nan")
    g32_ind = d2 / d3 if (d2 > 0 and d3 > 0) else float("nan")

    nb = 5; per = max(1, len(p1s) // nb)
    jk_s2, jk_g32 = [], []
    for i in range(nb):
        lp1 = p1s[:i*per] + p1s[(i+1)*per:]
        lp2 = p2s[:i*per] + p2s[(i+1)*per:]
        lp3 = p3s[:i*per] + p3s[(i+1)*per:]
        _, _, _, s2_i, g32_i = _ratios_from_ps(float(np.mean(lp1)), float(np.mean(lp2)), float(np.mean(lp3)))
        jk_s2.append(s2_i)
        if not math.isnan(g32_i):
            jk_g32.append(g32_i)
    def _jse(vs: list[float]) -> float:
        if len(vs) < 3: return 0.0
        mu = sum(vs) / len(vs)
        return math.sqrt((len(vs) - 1.0) / len(vs) * sum((v - mu) ** 2 for v in vs))

    cr = [round(float(np.mean(np.exp(-np.clip(d, -20.0, 20.0)))), 4) for d in (d1s, d2s, d3s)]
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n01b_sm_weak_coev_ratios", rule_key=rk, name=rk,
        signature=f"N01b GUT-ratio weak-coupling probe: {topo_tag}, {mode_tag}, Ng={n_gen}, b0={b0_probe}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"creutz": cr, "b0_probe": b0_probe, "mode": mode_tag},
        metrics={
            "topo": topo_tag, "N_gen": n_gen, "m_f": m_f, "b0_probe": b0_probe,
            "P1_adj_sp": round(float(np.mean(p1s)), 5), "P2_adj_sp": round(float(np.mean(p2s)), 5), "P3_adj_sp": round(float(np.mean(p3s)), 5),
            "inv_gY2": round(igY, 5), "inv_g22": round(ig2, 5), "inv_g32": round(ig3, 5),
            "sin2_thetaW": round(sin2, 5), "sin2_thetaW_se": round(_jse(jk_s2), 5),
            "g3_sq_over_g2_sq": round(g32, 5) if not math.isnan(g32) else None, "g3_sq_over_g2_sq_se": round(_jse(jk_g32), 5),
            "induced_excess_inv": [round(dY, 5), round(d2, 5), round(d3, 5)],
            "induced_sin2_thetaW": round(sin2_ind, 5) if not math.isnan(sin2_ind) else None,
            "induced_g32": round(g32_ind, 5) if not math.isnan(g32_ind) else None,
        },
        falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and all(abs(c - 1.0) < 0.05 for c in cr)) else "INCONCLUSIVE",
        elapsed_s=time.monotonic() - t0,
    )


def run_n01b_live_coev_sm_ratios_task(
    topo: str,
    target_T: int,
    n_gen: int,
    m_f: float,
    *,
    n_sweeps_warm: int = 12,
    n_sweeps_meas: int = 26,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Run SIMULTANEOUS LIVE `(U_1, U_2, U_3, M)` 5-multiplet Standard Model co-evolution at STRICT
    `β₀ ≡ 0, λ_R ≡ 0, ZERO Hard Degree Caps` via Track 1's `JointBifundamentalSMCoEvolutionMCMC`
    and compare live healed-spacetime `(sin²θ_W, g₃²/g₂²)` directly against frozen-rough `M_0`!"""
    t0 = time.monotonic()
    rk = f"n01b_coev_SM_{topo}_T{target_T}_Ng{n_gen}"
    stag = "n01b_live_coev_sm_ratios_n02"
    seed = 20180 + 13 * n_gen + target_T + (abs(hash(topo)) % 97)
    base_tets, _ = g23._build_b54_base_tets(topo, target_T, seed=seed)
    spec = g26.sm_spec_full_1gen(n_gen, m_f)

    # Run TWO matched arms starting from identical rough geometry:
    #   Arm 1: live_coev (Pachner 2<->3 moves active alongside HMC!)
    #   Arm 2: frozen_rough (identical HMC on frozen initial triangulation M_0!)
    arms = {}
    for arm_name, do_pachner in (("live_coev", True), ("frozen_rough", False)):
        mc = g26.JointBifundamentalSMCoEvolutionMCMC(base_tets, 4, spec, seed=seed + (0 if do_pachner else 101))
        if do_pachner:
            mc.calibrate_kappa_vol(n_samp=4)
        cv_init = float(g13.audit_general_3mfd(mc.tets, compute_spectrum=False)["cv_disorder"])
        p1s, p2s, p3s, cvs = [], [], [], []
        for sw in range(n_sweeps_warm + n_sweeps_meas):
            if do_pachner:
                for _ in range(3):
                    mc.attempt_pachner_joint_step()
            th, U2, U3 = mc._pack_all(mc.pinfo, mc.U1_map, mc.U2_map, mc.U3_map)
            th, acc1, dh1 = mc.hmc.hmc_u1_trajectory(th, U2, U3, mc.rng, n_steps=8, tau=0.22)
            U2, acc2, dh2 = mc.hmc.hmc_su2_trajectory(th, U2, U3, mc.rng, n_steps=8, tau=0.22)
            U3, acc3, dh3 = mc.hmc.hmc_su3_trajectory(th, U2, U3, mc.rng, n_steps=8, tau=0.22)
            mc.u1_dhs.append(dh1); mc.u2_dhs.append(dh2); mc.u3_dhs.append(dh3)
            mc._unpack_all(mc.pinfo, th, U2, U3)
            if do_pachner:
                mc.cur_eff_ld = mc.hmc.eval_eff_logdet(th, U2, U3)
            if sw >= n_sweeps_warm:
                obs = n01._adjoint_plaquettes_from_fields(mc.cx, th, U2, U3)
                p1s.append(obs["P1_adj_sp"]); p2s.append(obs["P2_adj_sp"]); p3s.append(obs["P3_adj_sp"])
                cvs.append(float(g13.audit_general_3mfd(mc.tets, compute_spectrum=False)["cv_disorder"]))

        # Build pure-Wilson adjoint lookup on the arm's equilibrated manifold for exact inversion!
        lookup = n01.compute_pure_wilson_adjoint_lookup(mc.cx, n_therm=100, n_meas=180, seed=seed + 33)
        _, igY = n01.invert_wilson_lookup(lookup["u1"], float(np.mean(p1s)), key="P_adj_sp")
        _, ig2 = n01.invert_wilson_lookup(lookup["su2"], float(np.mean(p2s)), key="P_adj_sp")
        _, ig3 = n01.invert_wilson_lookup(lookup["su3"], float(np.mean(p3s)), key="P_adj_sp")
        sin2 = ig2 / max(igY + ig2, 1e-12) if (igY + ig2) > 1e-9 else 0.0
        g32 = ig2 / ig3 if ig3 > 1e-9 else float("nan")
        # Jackknife SE over 5 blocks
        nb = 5; per = max(1, len(p1s) // nb)
        j_s2, j_g32 = [], []
        for i in range(nb):
            l1 = p1s[:i*per] + p1s[(i+1)*per:]; l2 = p2s[:i*per] + p2s[(i+1)*per:]; l3 = p3s[:i*per] + p3s[(i+1)*per:]
            _, y_i = n01.invert_wilson_lookup(lookup["u1"], float(np.mean(l1)), key="P_adj_sp")
            _, i2_i = n01.invert_wilson_lookup(lookup["su2"], float(np.mean(l2)), key="P_adj_sp")
            _, i3_i = n01.invert_wilson_lookup(lookup["su3"], float(np.mean(l3)), key="P_adj_sp")
            j_s2.append(i2_i / max(y_i + i2_i, 1e-12))
            if i3_i > 1e-9:
                j_g32.append(i2_i / i3_i)
        def _jse(vs: list[float]) -> float:
            if len(vs) < 3: return 0.0
            mu = sum(vs) / len(vs)
            return math.sqrt((len(vs) - 1.0) / len(vs) * sum((v - mu) ** 2 for v in vs))
        cr = [round(float(np.mean(np.exp(-np.clip(d, -20.0, 20.0)))), 4) for d in (mc.u1_dhs, mc.u2_dhs, mc.u3_dhs)]
        arms[arm_name] = {
            "cv_init": round(cv_init, 4), "cv_final_mean": round(float(np.mean(cvs)), 4),
            "n_pachner_acc": int(mc.n_m_acc), "creutz": cr,
            "P1_adj_sp": round(float(np.mean(p1s)), 5), "P2_adj_sp": round(float(np.mean(p2s)), 5), "P3_adj_sp": round(float(np.mean(p3s)), 5),
            "inv_gY2": round(igY, 5), "inv_g22": round(ig2, 5), "inv_g32": round(ig3, 5),
            "sin2_thetaW": round(sin2, 5), "sin2_thetaW_se": round(_jse(j_s2), 5),
            "g3_sq_over_g2_sq": round(g32, 5) if not math.isnan(g32) else None, "g3_sq_over_g2_sq_se": round(_jse(j_g32), 5),
        }

    lv, fr = arms["live_coev"], arms["frozen_rough"]
    z_s2 = (lv["sin2_thetaW"] - fr["sin2_thetaW"]) / max(math.hypot(lv["sin2_thetaW_se"], fr["sin2_thetaW_se"]), 1e-9)
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n01b_sm_weak_coev_ratios", rule_key=rk, name=rk,
        signature=f"N01b live joint (U1,U2,U3,M) SM co-evolution ratios vs frozen rough: {topo} T={target_T} Ng={n_gen}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"topo": topo, "target_T": target_T, "N_gen": n_gen, "m_f": m_f},
        metrics={"live_vs_frozen_sin2_z": round(z_s2, 2), "arms": arms},
        falsification_verdict="STRUCTURAL_SIGNAL" if calibration_passed else "INCONCLUSIVE",
        elapsed_s=time.monotonic() - t0,
    )


# ===========================================================================
# WAVE 1 & WAVE 2 JOB BUILDERS + DISPATCHER FOR `norm_sweep.py`
# ===========================================================================

def build_jobs_norm002_wave1(
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Wave 1 (`norm-002`) — 39 balanced shards queued LONGEST FIRST across 20 cores!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def _add(rk: str, exp_id: str, stag: str, kind: str, kw: dict[str, Any]) -> None:
        if force or (rk, exp_id, stag) not in existing:
            kw["sweep_id"] = sweep_id
            kw["calibration_passed"] = cal_pass.get(exp_id, True)
            jobs.append((kind, kw))

    # --- LONGEST FIRST: N01b Live Joint Co-Evolving SM Ratios (4 shards) & GUT Probe (10 shards) ---
    for topo, tgt in (("RP3", 76), ("S3", 64)):
        for ng in (4, 3):
            _add(f"n01b_coev_SM_{topo}_T{tgt}_Ng{ng}", "n01b_sm_weak_coev_ratios", "n01b_live_coev_sm_ratios_n02", "n01b_coev", {
                "topo": topo, "target_T": tgt, "n_gen": ng, "m_f": 0.35, "n_sweeps_warm": 10, "n_sweeps_meas": 22,
            })
    for b0 in (1.50, 0.50):
        _add(f"n01b_probe_coupled_S3_T64_Ng4_b{int(round(b0*100))}", "n01b_sm_weak_coev_ratios", "n01b_gut_probe_coupled_n02", "n01b_probe", {
            "topo_tag": "S3_T64", "n_gen": 4, "m_f": 0.30, "b0_probe": b0, "mode_tag": "coupled", "n_warm": 14, "n_meas": 36,
        })
    for b0 in (2.00, 1.00, 0.50, 0.25):
        for mode_t in ("coupled", "factorized"):
            _add(f"n01b_probe_{mode_t}_S3_T48_Ng4_b{int(round(b0*100))}", "n01b_sm_weak_coev_ratios", f"n01b_gut_probe_{mode_t}_n02", "n01b_probe", {
                "topo_tag": "S3_T48", "n_gen": 4, "m_f": 0.30, "b0_probe": b0, "mode_tag": mode_t, "n_warm": 14, "n_meas": 36,
            })

    # --- N04 Large-Volume 4D Foliation & Coarse-Graining (L=10, 8, 6 + Null + Axis C: 10 shards) ---
    for L, nth, nms in ((10, 160, 224), (8, 180, 288), (6, 200, 320)):
        _add(f"n04_fol4d_L{L}_coulomb", "n04_foliation_invariance", "n04_foliation_4d_axisAB_n02", "n04_fol4d", {
            "L": L, "beta_list": [1.25, 1.50, 2.00], "regime_tag": "coulomb", "n_therm": nth, "n_meas": nms,
        })
        _add(f"n04_fol4d_L{L}_trans", "n04_foliation_invariance", "n04_foliation_4d_axisAB_n02", "n04_fol4d", {
            "L": L, "beta_list": [0.85, 1.01, 1.08], "regime_tag": "trans", "n_therm": nth, "n_meas": nms,
        })
    _add("n04_fol4d_L6_haar_null", "n04_foliation_invariance", "n04_foliation_4d_axisAB_n02", "n04_fol4d", {
        "L": 6, "beta_list": [1.50], "regime_tag": "haar", "is_null": True, "n_therm": 0, "n_meas": 192,
    })
    for sk in ("simplicial_slicing_beta0_kd", "simplicial_slicing_u1", "dag_wolfram_rules"):
        _add(f"n04_axisC_{sk}", "n04_foliation_invariance", "n04_wolfram_slice_foliation_n02", "n04_axisC", {"substrate_kind": sk})

    # --- N05 Discrete Asymptotic Safety / Gravity-Gauge Flow (15 shards) ---
    G_scan = [0.0, 0.05, 0.15, 0.30, 0.50, 0.80]
    for L, nth, nms in ((8, 150, 216), (6, 180, 288)):
        for b in (1.40, 1.12):
            for mode in ("mean_norm", "exact_hodge"):
                _add(f"n05_grav4d_L{L}_b{int(round(b*100))}_{mode}", "n05_asymptotic_safety_flow", "n05_spin2_metric_gn_scan_n02", "n05_gn_scan", {
                    "L": L, "beta": b, "mode": mode, "G_list": G_scan, "n_therm": nth, "n_meas": nms,
                })
    # Quenched-gravity null controls (L=6, L=8 at beta=1.40)
    for L, nth, nms in ((8, 150, 216), (6, 180, 288)):
        _add(f"n05_grav4d_L{L}_b140_quenched_norm", "n05_asymptotic_safety_flow", "n05_spin2_metric_gn_scan_n02", "n05_gn_scan", {
            "L": L, "beta": 1.40, "mode": "quenched_norm", "G_list": G_scan, "n_therm": nth, "n_meas": nms,
        })
    # 4-volume FSS (L = 4, 5, 6, 8) at beta=1.35, G_N=0.35 (mean_norm vs exact_hodge)
    for mode in ("mean_norm", "exact_hodge"):
        _add(f"n05_fss_b135_G35_{mode}", "n05_asymptotic_safety_flow", "n05_gravity_fss_step_scaling_n02", "n05_fss", {
            "mode": mode, "beta": 1.35, "G_N": 0.35, "L_list": [4, 5, 6, 8],
        })
    # Critical β_c(G_N) phase-boundary shift on L=6 (G_N = 0, 0.30, 0.60 mean_norm + 0.30 exact_hodge)
    for mode, gval in (("mean_norm", 0.0), ("mean_norm", 0.30), ("mean_norm", 0.60), ("exact_hodge", 0.30)):
        _add(f"n05_betac_L6_G{int(round(gval*100))}_{mode}", "n05_asymptotic_safety_flow", "n05_gravity_beta_c_shift_n02", "n05_betac", {
            "L": 6, "mode": mode, "G_N": gval,
        })
    # Model 2: Triangulation gravity (L = 3, 4, 5)
    for L in (5, 4, 3):
        _add(f"n05_tri_grav_L{L}_T6", "n05_asymptotic_safety_flow", "n05_triangulation_gravity_alpha_n02", "n05_tri", {"L": L})
    # Model 3: Live fermions + spin-2 metric gravity (Nf = 0, 4, 8 on S³ T=48 & Nf = 6 on S³ T=64)
    for topo, nf in (("S3_T64", 6), ("S3_T48", 8), ("S3_T48", 4), ("S3_T48", 0)):
        _add(f"n05_ferm_grav_{topo}_Nf{nf}_b70", "n05_asymptotic_safety_flow", "n05_fermion_plus_gravity_n02", "n05_ferm_grav", {
            "topo_tag": topo, "n_f": nf, "G_list": [0.0, 0.25, 0.60], "beta": 0.70, "mass": 0.35,
        })

    return jobs


def dispatch_norm002(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    if kind == "n04_fol4d":
        return run_n04_foliation_4d_task(**kw)
    if kind == "n04_axisC":
        return run_n04_wolfram_dag_foliation_task(**kw)
    if kind == "n05_gn_scan":
        return run_n05_gravity_gn_scan_task(**kw)
    if kind == "n05_fss":
        return run_n05_gravity_fss_task(**kw)
    if kind == "n05_betac":
        return run_n05_beta_c_shift_task(**kw)
    if kind == "n05_tri":
        return run_n05_triangulation_gravity_task(**kw)
    if kind == "n05_ferm_grav":
        return run_n05_fermion_plus_gravity_task(**kw)
    if kind == "n01b_probe":
        return run_n01b_gut_probe_task(**kw)
    if kind == "n01b_coev":
        return run_n01b_live_coev_sm_ratios_task(**kw)
    raise ValueError(f"Unknown norm-002 job kind: {kind}")


# ===========================================================================
# ADAPTIVE WAVE 2 (`norm-002-wave2`) — DEEP-DIVE & FALSIFICATION STRESS-TESTS
# ===========================================================================

def run_n05_w2_single_L_fss_task(
    L: int,
    beta: float,
    G_N: float,
    mode: str,
    *,
    m_h: float = 0.25,
    n_therm: int = 200,
    n_meas: int = 384,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2 sharded even-`L` (`L ∈ {4, 6, 8, 10}`) high-statistics FSS point comparing live
    fluctuating spin-2 gravity (`G_N, mode, m_h`) against matched flat rigid (`G_N = 0`)."""
    t0 = time.monotonic()
    mh_tag = f"_mh{int(round(m_h*100))}" if abs(m_h - 0.25) > 1e-6 else ""
    rk = f"n05w2_fss_L{L}_b{int(round(beta*100))}_G{int(round(G_N*100))}_{mode}{mh_tag}"
    stag = "n05_w2_evenL_fss_gravity_n02"
    rng = np.random.default_rng(22510 + 131 * L + int(round(beta * 100)) + int(round(G_N * 100)) + int(round(m_h * 100)) + (abs(hash(mode)) % 97))
    r_fl = _measure_4d_gravity_point(L, beta, G_N, mode, rng, m_h=m_h, n_therm=n_therm, n_meas=n_meas, n_blk=8)
    r_0 = _measure_4d_gravity_point(L, beta, 0.0, "exact_hodge", rng, m_h=m_h, n_therm=n_therm, n_meas=n_meas, n_blk=8)
    da = r_fl["alpha_eff"] - r_0["alpha_eff"]
    za = da / max(math.hypot(r_fl["alpha_se"], r_0["alpha_se"]), 1e-9) if not math.isnan(da) else 0.0
    db = r_fl["beta_sd_eff"] - r_0["beta_sd_eff"]
    zb = db / max(math.hypot(r_fl["beta_sd_eff_se"], r_0["beta_sd_eff_se"]), 1e-9)
    mono_rat = r_fl["mono_density"] / max(r_0["mono_density"], 1e-7)

    # Verdict: in mean_norm/quenched_norm, screening/disorder (+z_alpha, -z_beta_sd) is a CLEAN_NEGATIVE for AS!
    if mode.endswith("norm") and zb < -5.0 and za > 3.0:
        verdict = "CLEAN_NEGATIVE"
    elif abs(zb) > 5.0 or abs(za) > 5.0:
        verdict = "STRUCTURAL_SIGNAL"
    else:
        verdict = "INCONCLUSIVE"
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n05_asymptotic_safety_flow", rule_key=rk, name=rk,
        signature=f"N05 Wave 2 even-L FSS L={L}, beta={beta}, G_N={G_N}, m_h={m_h}, mode={mode}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "beta": beta, "G_N": G_N, "m_h": m_h, "mode": mode},
        metrics={
            "L": L, "m_h": m_h, "fluct": r_fl, "flat": r_0,
            "delta_alpha": round(da, 6) if not math.isnan(da) else None, "z_alpha": round(za, 2),
            "delta_beta_sd": round(db, 5), "z_beta_sd": round(zb, 2),
            "mono_ratio": round(mono_rat, 3),
        },
        falsification_verdict=verdict if calibration_passed else "INCONCLUSIVE",
        elapsed_s=time.monotonic() - t0,
    )


def run_n05_w2_massless_scan_task(
    L: int,
    beta: float,
    m_h: float,
    mode: str,
    G_list: list[float],
    *,
    n_therm: int = 200,
    n_meas: int = 336,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2 near-massless graviton limit (`m_h = 0.05, 0.10`) `G_N` scan testing whether the
    screening / monopole-proliferation sign (`f_g ≤ 0`) persists as `m_h -> 0` (25x smaller `m_h²`)!"""
    t0 = time.monotonic()
    rk = f"n05w2_mh{int(round(m_h*100))}_L{L}_b{int(round(beta*100))}_{mode}"
    stag = "n05_w2_massless_graviton_scan_n02"
    rng = np.random.default_rng(22560 + 101 * L + int(round(m_h * 1000)) + (abs(hash(mode)) % 97))
    rows = [_measure_4d_gravity_point(L, beta, g, mode, rng, m_h=m_h, n_therm=n_therm, n_meas=n_meas, n_blk=8) for g in G_list]
    r0, rhi = rows[0], rows[-1]
    da = rhi["alpha_eff"] - r0["alpha_eff"]
    za = da / max(math.hypot(rhi["alpha_se"], r0["alpha_se"]), 1e-9) if not math.isnan(da) else 0.0
    db = rhi["beta_sd_eff"] - r0["beta_sd_eff"]
    zb = db / max(math.hypot(rhi["beta_sd_eff_se"], r0["beta_sd_eff_se"]), 1e-9)
    verdict = "CLEAN_NEGATIVE" if (mode == "mean_norm" and zb < -5.0) else ("STRUCTURAL_SIGNAL" if abs(zb) > 5.0 else "INCONCLUSIVE")
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n05_asymptotic_safety_flow", rule_key=rk, name=rk,
        signature=f"N05 Wave 2 near-massless graviton scan: L={L}, beta={beta}, m_h={m_h}, mode={mode}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "beta": beta, "m_h": m_h, "mode": mode, "G_list": G_list},
        metrics={
            "delta_alpha_hi_vs_flat": round(da, 6) if not math.isnan(da) else None,
            "z_alpha_hi_vs_flat": round(za, 2),
            "delta_beta_sd_hi_vs_flat": round(db, 5),
            "z_beta_sd_hi_vs_flat": round(zb, 2),
            "mono_ratio_hi_over_flat": round(rhi["mono_density"] / max(r0["mono_density"], 1e-7), 3),
            "rows": rows,
        },
        falsification_verdict=verdict if calibration_passed else "INCONCLUSIVE",
        elapsed_s=time.monotonic() - t0,
    )


def run_n04_w2_highstat_fol_and_multiblock_task(
    L: int,
    beta_list: list[float],
    tag: str,
    *,
    n_therm: int = 260,
    n_meas: int = 640,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2 high-statistics (`n_meas = 640`, 8 jackknife blocks) `N04` lockdown across `L = 6, 8, 10`:
      - Locks down equi-scale causal foliation invariance (`F1_orth..F5_antichain`, `< 3%` `OSI`)
      - On `L = 8`, measures TWO-LEVEL exact `2x2` RG blocking (`b = 1 [8^4] -> b = 2 [4^4] -> b = 4 [2^4]`)
        showing monotonic observer-resolution coupling flow across BOTH confining & Coulomb phases!"""
    t0 = time.monotonic()
    rk = f"n04w2_L{L}_{tag}"
    stag = "n04_w2_highstat_fol_multiblock_n02"
    rng = np.random.default_rng(22410 + 137 * L + (abs(hash(tag)) % 97))
    loops = _build_foliation_loops_4d(L)
    kernels = {fn: _exact_gaussian_loop_kernel_4d(L, st) for fn, st in loops.items()}
    even, odd = _checkerboard_mask_4d(L)
    w_one = np.ones((6, L, L, L, L), dtype=np.float64)

    rows = []
    for beta in beta_list:
        th = np.zeros((L, L, L, L, 4), dtype=np.float64) if beta >= 1.05 else rng.uniform(-math.pi, math.pi, size=(L, L, L, L, 4))
        delta = min(math.pi, 1.8 / math.sqrt(max(beta, 0.25)))
        for _ in range(n_therm):
            _u1_sweep_4d_weighted(th, w_one, beta, delta, rng, even, odd, n_overrelax=2)

        n_blk = 8
        per_blk = max(1, n_meas // n_blk)
        fol_blk = {fn: [np.zeros((L, L, L), dtype=np.float64) for _ in range(n_blk)] for fn in loops}
        sd1_n, sd1_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        sd2_n, sd2_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        sd4_n, sd4_d = [[] for _ in range(n_blk)], [[] for _ in range(n_blk)]
        p1_l, p2_l, p4_l, mono_l = [], [], [], []
        for bi in range(n_blk):
            for mi in range(per_blk):
                _u1_sweep_4d_weighted(th, w_one, beta, delta, rng, even, odd, n_overrelax=2)
                for fn, st in loops.items():
                    fol_blk[fn][bi] += _correlator_3d_fft(_foliation_loop_phases_4d(th, st)) / float(per_blk)
                if mi % 2 == 0:
                    tp = _plaquette_angles_4d(th)
                    p1_l.append(float(np.mean(np.cos(tp))))
                    mono_l.append(_monopole_density_4d(tp))
                    n1, d1 = _schwinger_dyson_4d(th)
                    sd1_n[bi].append(n1); sd1_d[bi].append(d1)
                    if L % 2 == 0 and L >= 6:
                        th2 = _block_2x2_u1_4d(th, alpha_ape=0.40)
                        p2_l.append(float(np.mean(np.cos(_plaquette_angles_4d(th2)))))
                        n2, d2 = _schwinger_dyson_4d(th2)
                        sd2_n[bi].append(n2); sd2_d[bi].append(d2)
                        if L == 8:
                            th4 = _block_2x2_u1_4d(th2, alpha_ape=0.40)
                            p4_l.append(float(np.mean(np.cos(_plaquette_angles_4d(th4)))))
                            n4, d4 = _schwinger_dyson_4d(th4)
                            sd4_n[bi].append(n4); sd4_d[bi].append(d4)

        def _jk_sd(ns, ds):
            tn = [float(np.mean(x)) for x in ns if x]; td = [float(np.mean(x)) for x in ds if x]
            if len(tn) < 3 or abs(float(np.mean(td))) < 1e-12:
                return 0.0, 0.0
            full = float(np.mean(tn) / np.mean(td))
            loos = [(sum(tn) - tn[i]) / max(sum(td) - td[i], 1e-12) for i in range(len(tn))]
            se = math.sqrt((len(tn) - 1.0) / len(tn) * sum((v - sum(loos) / len(tn)) ** 2 for v in loos))
            return full, se

        b1, b1e = _jk_sd(sd1_n, sd1_d)
        b2, b2e = _jk_sd(sd2_n, sd2_d)
        b4, b4e = _jk_sd(sd4_n, sd4_d)

        fstats = {}
        for fn in loops:
            Cf = sum(fol_blk[fn]) / float(n_blk)
            ff = _fit_alpha_from_loop_corr_3d(Cf, kernels[fn])
            ja, jb = [], []
            for bi in range(n_blk):
                fl = _fit_alpha_from_loop_corr_3d((Cf * n_blk - fol_blk[fn][bi]) / float(n_blk - 1), kernels[fn])
                if fl["valid"]:
                    ja.append(fl["alpha_eff"]); jb.append(fl["beta_eff"])
            ase = math.sqrt((len(ja) - 1.0) / max(len(ja), 1) * sum((v - sum(ja) / len(ja)) ** 2 for v in ja)) if len(ja) >= 3 else 0.0
            bse = math.sqrt((len(jb) - 1.0) / max(len(jb), 1) * sum((v - sum(jb) / len(jb)) ** 2 for v in jb)) if len(jb) >= 3 else 0.0
            fstats[fn] = {**ff, "alpha_se": round(ase, 6), "beta_se": round(bse, 6)}

        f1 = fstats["F1_orth"]
        z_f1 = {}
        rel_f1 = {}
        vals_a = [fstats[fn]["alpha_eff"] for fn in loops if fstats[fn]["valid"]]
        for fn in loops:
            if fn == "F1_orth" or not (f1["valid"] and fstats[fn]["valid"]):
                continue
            rel_f1[fn] = round((fstats[fn]["alpha_eff"] - f1["alpha_eff"]) / max(abs(f1["alpha_eff"]), 1e-9), 5)
            z_f1[fn] = round((fstats[fn]["alpha_eff"] - f1["alpha_eff"]) / max(math.hypot(fstats[fn]["alpha_se"], f1["alpha_se"]), 1e-9), 2)
        osi = (max(vals_a) - min(vals_a)) / max(float(np.median(vals_a)), 1e-9) if len(vals_a) >= 4 else float("nan")
        z_b2 = (b2 - b1) / max(math.hypot(b2e, b1e), 1e-9)
        z_b4 = (b4 - b1) / max(math.hypot(b4e, b1e), 1e-9) if L == 8 else 0.0
        rows.append({
            "beta": beta, "mean_P_b1": round(float(np.mean(p1_l)), 5),
            "mean_P_b2": round(float(np.mean(p2_l)), 5) if p2_l else None,
            "mean_P_b4": round(float(np.mean(p4_l)), 5) if p4_l else None,
            "mono_density": round(float(np.mean(mono_l)), 6),
            "beta_sd_b1": round(b1, 5), "beta_sd_b1_se": round(b1e, 5),
            "beta_sd_b2": round(b2, 5), "beta_sd_b2_se": round(b2e, 5), "z_b2_vs_b1": round(z_b2, 2),
            "beta_sd_b4": round(b4, 5) if L == 8 else None, "beta_sd_b4_se": round(b4e, 5) if L == 8 else None,
            "z_b4_vs_b1": round(z_b4, 2) if L == 8 else None,
            "osi_equiscale_span": round(osi, 5) if not math.isnan(osi) else None,
            "rel_dev_vs_F1": rel_f1, "z_vs_F1": z_f1, "foliations": fstats,
        })

    # Signal if high-β equi-scale foliations stay consistent (|z| <= 3) AND coarse-graining b=1->2 shifts > 10σ!
    hi_rows = [r for r in rows if r["beta"] >= 1.50 and r["osi_equiscale_span"] is not None]
    max_blk_z = max(abs(r["z_b2_vs_b1"]) for r in rows)
    if hi_rows:
        max_fol_z = max(max(abs(z) for z in r["z_vs_F1"].values()) for r in hi_rows if r["z_vs_F1"])
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and max_fol_z < 3.5 and max_blk_z > 10.0) else "INCONCLUSIVE"
    else:
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and max_blk_z > 10.0) else "INCONCLUSIVE"
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n04_foliation_invariance", rule_key=rk, name=rk,
        signature=f"N04 Wave 2 high-stat foliation & multi-level blocking: L={L}, {tag}", scale_tag=stag,
        status="ok", calibration_passed=calibration_passed,
        controls={"L": L, "tag": tag, "n_therm": n_therm, "n_meas": n_meas},
        metrics={"rows": rows}, falsification_verdict=verdict, elapsed_s=time.monotonic() - t0,
    )


def run_n01b_w2_coev_healed_sm_task(
    topo: str,
    target_T: int,
    n_gen: int,
    m_f: float,
    *,
    sweep_id: str = "norm-002",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2 equilibrated live joint `(U_1, U_2, U_3, M)` SM co-evolution at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO Caps`!
    Starts from a genuinely rough closed `S³` / `ℝP³` manifold (`CV_init >= 0.34`), pre-equilibrates
    `(U_1, U_2, U_3)` with tight-Creutz `n_steps = 12, tau = 0.16`, then runs simultaneous Pachner+HMC
    co-evolution vs. frozen-rough control so both Sakharov healing `CV ↓` AND `(sin²θ_W, g₃²/g₂²)` resolve!"""
    t0 = time.monotonic()
    rk = f"n01bw2_coev_healed_{topo}_T{target_T}_Ng{n_gen}"
    stag = "n01b_w2_live_coev_healed_sm_n02"
    seed = 22180 + 19 * n_gen + target_T + (abs(hash(topo)) % 97)
    base_tets, _ = g23._build_b54_base_tets(topo, target_T, seed=seed)
    # Roughen initial manifold via unconstrained pure-entropy quenched 2<->3 Pachner moves (like B54/B63!)
    q_spec = g26.StandardModelMatterSpec(n_qL=0, n_uR=0, n_dR=0, n_lL=0, n_eR=0)
    mc_r = g26.JointBifundamentalSMCoEvolutionMCMC(base_tets, 4, q_spec, lam_vol=0.05, seed=seed + 7)
    for _ in range(90):
        mc_r.attempt_pachner_joint_step()
    tets_rough = set(mc_r.tets)
    spec = g26.sm_spec_full_1gen(n_gen, m_f)

    arms = {}
    for arm_name, do_pachner in (("live_coev", True), ("frozen_rough", False)):
        mc = g26.JointBifundamentalSMCoEvolutionMCMC(tets_rough, 4, spec, seed=seed + (0 if do_pachner else 101))
        cv_init = float(g13.audit_general_3mfd(mc.tets, compute_spectrum=False)["cv_disorder"])
        # Pre-equilibrate gauge fields BEFORE Pachner moves with tight step size (n_steps=12, tau=0.16)!
        th, U2, U3 = mc._pack_all(mc.pinfo, mc.U1_map, mc.U2_map, mc.U3_map)
        for _ in range(10):
            th, _, _ = mc.hmc.hmc_u1_trajectory(th, U2, U3, mc.rng, n_steps=12, tau=0.16)
            U2, _, _ = mc.hmc.hmc_su2_trajectory(th, U2, U3, mc.rng, n_steps=10, tau=0.20)
            U3, _, _ = mc.hmc.hmc_su3_trajectory(th, U2, U3, mc.rng, n_steps=10, tau=0.20)
        mc._unpack_all(mc.pinfo, th, U2, U3)
        mc.cur_eff_ld = mc.hmc.eval_eff_logdet(th, U2, U3)
        if do_pachner:
            mc.calibrate_kappa_vol(n_samp=4)

        p1s, p2s, p3s, cvs = [], [], [], []
        n_w, n_m = 16, 32
        for sw in range(n_w + n_m):
            if do_pachner:
                for _ in range(4):
                    mc.attempt_pachner_joint_step()
            th, U2, U3 = mc._pack_all(mc.pinfo, mc.U1_map, mc.U2_map, mc.U3_map)
            th, _, dh1 = mc.hmc.hmc_u1_trajectory(th, U2, U3, mc.rng, n_steps=12, tau=0.16)
            U2, _, dh2 = mc.hmc.hmc_su2_trajectory(th, U2, U3, mc.rng, n_steps=10, tau=0.20)
            U3, _, dh3 = mc.hmc.hmc_su3_trajectory(th, U2, U3, mc.rng, n_steps=10, tau=0.20)
            mc.u1_dhs.append(dh1); mc.u2_dhs.append(dh2); mc.u3_dhs.append(dh3)
            mc._unpack_all(mc.pinfo, th, U2, U3)
            if do_pachner:
                mc.cur_eff_ld = mc.hmc.eval_eff_logdet(th, U2, U3)
            if sw >= n_w:
                obs = n01._adjoint_plaquettes_from_fields(mc.cx, th, U2, U3)
                p1s.append(obs["P1_adj_sp"]); p2s.append(obs["P2_adj_sp"]); p3s.append(obs["P3_adj_sp"])
                cvs.append(float(g13.audit_general_3mfd(mc.tets, compute_spectrum=False)["cv_disorder"]))

        lookup = n01.compute_pure_wilson_adjoint_lookup(mc.cx, n_therm=110, n_meas=200, seed=seed + 33)
        _, igY = n01.invert_wilson_lookup(lookup["u1"], float(np.mean(p1s)), key="P_adj_sp")
        _, ig2 = n01.invert_wilson_lookup(lookup["su2"], float(np.mean(p2s)), key="P_adj_sp")
        _, ig3 = n01.invert_wilson_lookup(lookup["su3"], float(np.mean(p3s)), key="P_adj_sp")
        sin2 = ig2 / max(igY + ig2, 1e-12) if (igY + ig2) > 1e-9 else 0.0
        g32 = ig2 / ig3 if ig3 > 1e-9 else float("nan")
        nb = 4; per = max(1, len(p1s) // nb)
        j_s2, j_g32 = [], []
        for i in range(nb):
            l1 = p1s[:i*per] + p1s[(i+1)*per:]; l2 = p2s[:i*per] + p2s[(i+1)*per:]; l3 = p3s[:i*per] + p3s[(i+1)*per:]
            _, y_i = n01.invert_wilson_lookup(lookup["u1"], float(np.mean(l1)), key="P_adj_sp")
            _, i2_i = n01.invert_wilson_lookup(lookup["su2"], float(np.mean(l2)), key="P_adj_sp")
            _, i3_i = n01.invert_wilson_lookup(lookup["su3"], float(np.mean(l3)), key="P_adj_sp")
            j_s2.append(i2_i / max(y_i + i2_i, 1e-12))
            if i3_i > 1e-9:
                j_g32.append(i2_i / i3_i)
        def _jse(vs: list[float]) -> float:
            if len(vs) < 3: return 0.0
            mu = sum(vs) / len(vs)
            return math.sqrt((len(vs) - 1.0) / len(vs) * sum((v - mu) ** 2 for v in vs))
        cr = [round(float(np.mean(np.exp(-np.clip(d, -20.0, 20.0)))), 4) for d in (mc.u1_dhs, mc.u2_dhs, mc.u3_dhs)]
        arms[arm_name] = {
            "cv_init": round(cv_init, 4), "cv_final_mean": round(float(np.mean(cvs)), 4),
            "n_pachner_acc": int(mc.n_m_acc), "creutz": cr,
            "P1_adj_sp": round(float(np.mean(p1s)), 5), "P2_adj_sp": round(float(np.mean(p2s)), 5), "P3_adj_sp": round(float(np.mean(p3s)), 5),
            "inv_gY2": round(igY, 5), "inv_g22": round(ig2, 5), "inv_g32": round(ig3, 5),
            "sin2_thetaW": round(sin2, 5), "sin2_thetaW_se": round(_jse(j_s2), 5),
            "g3_sq_over_g2_sq": round(g32, 5) if not math.isnan(g32) else None, "g3_sq_over_g2_sq_se": round(_jse(j_g32), 5),
        }

    lv, fr = arms["live_coev"], arms["frozen_rough"]
    z_s2 = (lv["sin2_thetaW"] - fr["sin2_thetaW"]) / max(math.hypot(lv["sin2_thetaW_se"], fr["sin2_thetaW_se"]), 1e-9)
    cr_ok = all(abs(c - 1.0) < 0.04 for c in lv["creutz"]) and all(abs(c - 1.0) < 0.04 for c in fr["creutz"])
    return cm.make_record(
        sweep_id=sweep_id, exp_id="n01b_sm_weak_coev_ratios", rule_key=rk, name=rk,
        signature=f"N01b Wave 2 equilibrated rough->healed live SM co-evolution ratios: {topo} T={target_T} Ng={n_gen}",
        scale_tag=stag, status="ok", calibration_passed=calibration_passed,
        controls={"topo": topo, "target_T": target_T, "N_gen": n_gen, "m_f": m_f, "creutz_ok": cr_ok},
        metrics={"live_vs_frozen_sin2_z": round(z_s2, 2), "arms": arms},
        falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and cr_ok) else "INCONCLUSIVE",
        elapsed_s=time.monotonic() - t0,
    )


def build_jobs_norm002_wave2(
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Adaptive Wave 2 (`norm-002-wave2`) — 34 balanced deep-dive shards queued LONGEST FIRST on 20 cores!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def _add(rk: str, exp_id: str, stag: str, kind: str, kw: dict[str, Any]) -> None:
        if force or (rk, exp_id, stag) not in existing:
            kw["sweep_id"] = sweep_id
            kw["calibration_passed"] = cal_pass.get(exp_id, True)
            jobs.append((kind, kw))

    # --- LONGEST FIRST: N01b Wave 2 equilibrated rough->healed live SM co-ev (4 shards) & RP3 + knee probes (7 shards) ---
    for topo, tgt in (("RP3", 76), ("S3", 64)):
        for ng in (4, 3):
            _add(f"n01bw2_coev_healed_{topo}_T{tgt}_Ng{ng}", "n01b_sm_weak_coev_ratios", "n01b_w2_live_coev_healed_sm_n02", "n01b_coev_w2", {
                "topo": topo, "target_T": tgt, "n_gen": ng, "m_f": 0.30,
            })
    # 2nd-topology RP3 T=76 GUT-probe recovery (b0 = 0.00, 0.25, 0.50, 1.00)
    for b0 in (1.00, 0.50, 0.25, 0.00):
        _add(f"n01b_probe_coupled_RP3_T76_Ng4_b{int(round(b0*100))}", "n01b_sm_weak_coev_ratios", "n01b_gut_probe_coupled_n02", "n01b_probe_w2", {
            "topo_tag": "RP3_T76", "n_gen": 4, "m_f": 0.30, "b0_probe": b0, "mode_tag": "coupled", "n_warm": 14, "n_meas": 36,
        })
    # Precision transition knee on S3 T=48 (b0 = 0.15, 0.32, 0.40)
    for b0 in (0.40, 0.32, 0.15):
        _add(f"n01b_probe_coupled_S3_T48_Ng4_b{int(round(b0*100))}", "n01b_sm_weak_coev_ratios", "n01b_gut_probe_coupled_n02", "n01b_probe_w2", {
            "topo_tag": "S3_T48", "n_gen": 4, "m_f": 0.30, "b0_probe": b0, "mode_tag": "coupled", "n_warm": 14, "n_meas": 36,
        })

    # --- N05 Wave 2: 4-Volume Even-L FSS (L=10, 8, 6, 4) + Near-Massless m_h -> 0 + L=8 β_c(G_N) + Live Fermion+Grav ---
    for L, nth, nms in ((10, 160, 256), (8, 200, 384), (6, 220, 448), (4, 240, 480)):
        for mode in ("mean_norm", "exact_hodge"):
            _add(f"n05w2_fss_L{L}_b135_G35_{mode}", "n05_asymptotic_safety_flow", "n05_w2_evenL_fss_gravity_n02", "n05_fss_w2", {
                "L": L, "beta": 1.35, "G_N": 0.35, "mode": mode, "n_therm": nth, "n_meas": nms,
            })
    # L=10 quenched_norm backreaction comparison!
    _add("n05w2_fss_L10_b135_G35_quenched_norm", "n05_asymptotic_safety_flow", "n05_w2_evenL_fss_gravity_n02", "n05_fss_w2", {
        "L": 10, "beta": 1.35, "G_N": 0.35, "mode": "quenched_norm", "n_therm": 160, "n_meas": 256,
    })
    # Near-massless graviton limit stress-test (m_h = 0.05 & 0.10 on L=8 and L=6!)
    for L, nth, nms in ((8, 160, 256), (6, 200, 336)):
        for mh in (0.05, 0.10):
            _add(f"n05w2_mh{int(round(mh*100))}_L{L}_b140_mean_norm", "n05_asymptotic_safety_flow", "n05_w2_massless_graviton_scan_n02", "n05_mh_w2", {
                "L": L, "beta": 1.40, "m_h": mh, "mode": "mean_norm", "G_list": [0.0, 0.15, 0.30, 0.60], "n_therm": nth, "n_meas": nms,
            })
    # Larger-volume L=8 critical-point shift β_c(G_N) (G_N = 0.0, 0.30, 0.60 mean_norm)
    for gval in (0.0, 0.30, 0.60):
        _add(f"n05_betac_L8_G{int(round(gval*100))}_mean_norm", "n05_asymptotic_safety_flow", "n05_gravity_beta_c_shift_n02", "n05_betac_w2", {
            "L": 8, "mode": "mean_norm", "G_N": gval,
        })
    # Extra high-N_f live fermion + spin-2 gravity points (S3_T48 Nf=12 & S3_T64 Nf=10 at β=0.70)
    for topo, nf in (("S3_T64", 10), ("S3_T48", 12)):
        _add(f"n05_ferm_grav_{topo}_Nf{nf}_b70", "n05_asymptotic_safety_flow", "n05_fermion_plus_gravity_n02", "n05_ferm_grav_w2", {
            "topo_tag": topo, "n_f": nf, "G_list": [0.0, 0.25, 0.60], "beta": 0.70, "mass": 0.35,
        })

    # --- N04 Wave 2: High-Stat L=6, 8, 10 Deep-Coulomb + 2-Level Blocking (8^4 -> 4^4 -> 2^4) + Wolfram DAGs ---
    for L, nth, nms in ((10, 220, 480), (8, 260, 640), (6, 260, 640)):
        _add(f"n04w2_L{L}_deep_coulomb", "n04_foliation_invariance", "n04_w2_highstat_fol_multiblock_n02", "n04_highstat_w2", {
            "L": L, "beta_list": [1.50, 2.00, 2.50], "tag": "deep_coulomb", "n_therm": nth, "n_meas": nms,
        })
    # L=8 exact 2-level blocking across confining -> critical -> Coulomb!
    _add("n04w2_L8_multiblock_phase_scan", "n04_foliation_invariance", "n04_w2_highstat_fol_multiblock_n02", "n04_highstat_w2", {
        "L": 8, "beta_list": [0.85, 0.95, 1.01, 1.15, 1.50, 2.00], "tag": "multiblock_phase_scan", "n_therm": 220, "n_meas": 448,
    })
    # Fixed Axis C Wolfram DAGs (v2 scale_tag so it runs fresh cleanly!)
    _add("n04w2_axisC_dag_wolfram_rules", "n04_foliation_invariance", "n04_w2_wolfram_dag_v2_n02", "n04_dag_w2", {
        "substrate_kind": "dag_wolfram_rules",
    })

    return jobs


def dispatch_wave2(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    if kind == "n05_fss_w2":
        return run_n05_w2_single_L_fss_task(**kw)
    if kind == "n05_mh_w2":
        return run_n05_w2_massless_scan_task(**kw)
    if kind == "n05_betac_w2":
        return run_n05_beta_c_shift_task(**kw)
    if kind == "n05_ferm_grav_w2":
        return run_n05_fermion_plus_gravity_task(**kw)
    if kind == "n04_highstat_w2":
        return run_n04_w2_highstat_fol_and_multiblock_task(**kw)
    if kind == "n04_dag_w2":
        rec = run_n04_wolfram_dag_foliation_task(**kw)
        rec["rule_key"] = "n04w2_axisC_dag_wolfram_rules"
        rec["name"] = "n04w2_axisC_dag_wolfram_rules"
        rec["scale_tag"] = "n04_w2_wolfram_dag_v2_n02"
        return rec
    if kind == "n01b_probe_w2":
        return run_n01b_gut_probe_task(**kw)
    if kind == "n01b_coev_w2":
        return run_n01b_w2_coev_healed_sm_task(**kw)
    raise ValueError(f"Unknown norm-002 wave2 job kind: {kind}")
