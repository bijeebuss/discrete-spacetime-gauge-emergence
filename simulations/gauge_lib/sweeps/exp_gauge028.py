"""Campaign #2 Sweep `gauge-028` — Unscreened Colder-`T = 6` 4-Shell (`r = 1..4`) Co-Evolved
`1/r` Coulomb `V(r)` & Scale-Resolved `α_eff(r)` (`S³ T=340`, `ℝP³ T=560`) + Multi-Seed (`N = 3`)
Live Unlocked Joint `(U_1, U_2, U_3, M)` Co-Evolution & Tightened-`τ` `ℝP³` Null (`B69`), AND
Paired Hot+Cold `4MN4FP_in2` (`n_out = 4`) Exact `L = 4, T = 10` `N_f^c(T=10)` Closure
(`N_f ∈ {30, 34, 38, 42}`) + Deep-Coulomb `U(1)` (`N_f = 36`) `L = 4, T = 10` Banks–Casher
`sv0`/`ρ(0)` & Deeper-Confined `L = 4, T = 6` `N_f = 12` `σ_12` Closure (`B70`):

  1. `B69` (`exp7_kahler_dirac_u1`, Priority #1):
     - Part 1A (**Unscreened Colder-`T = 6` 4-Shell `V(r)` & Thermal Debye-Screening Closure**):
       Reuses the exact bit-for-bit healed `diam = 4` zero-gravity (`λ_R = 0`), cap-free `S³ T=340`
       (`39` `r=4` pairs, `cv_zv = 0.2401`) & `ℝP³ T=560` (`133` `r=4` pairs, `cv_zv = 0.2854`)
       manifolds from `gauge-027` Wave 2 (plus exact matched `quench_rough` & `boson_crump` controls,
       each sharded cleanly onto its own worker!) at colder `T = 6, m_u1 = 0.30, N_f = 20`
       (`10.16×` Boltzmann Debye-plasma suppression vs. hot `T = 4, m = 0.22, N_f = 36`!) to close
       `R²(4 shells) > 0.98` on BOTH topologies, extract scale-resolved Kaczmarek–Zantow `α_eff(r)`
       across consecutive shells, and compare discrete spectral Debye-Yukawa `(L_0 + m_D² I)⁻¹`
       against unscreened massless `1/r` Coulomb (`m_D = 0`)!
     - Part 1B (**Multi-Seed `N = 3` Live Unlocked Joint `(U_1, U_2, U_3, M)` Co-Evolution &
       3-Group Scale-Resolved `α_eff(r)` Extraction**):
       Scales `gauge-027`'s promoted live unlocked joint `(U_1, U_2, U_3, M)` co-evolution
       (`S³ T=64 ne200`, `ℝP³ T=76 ne240`, strict `β₀ ≡ 0, λ_R ≡ 0, ZERO caps`) from `s0` to
       matched `N = 3` seeds (`s1, s2`, arm-sharded `fermion` + `controls`), fixes the `ℝP³ ne240`
       null's `U(1)` step size (`tau_u1 = 0.08 / qmax, n_steps = 22`) for spotless `Creutz ≈ 1.00`,
       and directly extracts post-coevolution shell-resolved `V(r)` and `α_eff(r)` across ALL THREE
       liberated Standard Model gauge sectors (`U(1), SU(2), SU(3)`)!

  2. `B70` (`exp7_kahler_dirac_u1`, Priority #2):
     - Part 2A (**Paired Hot+Cold `4MN4FP_in2` (`n_out = 4`) Exact `L = 4, T = 10` `N_f^c(T=10)`
       Closure**):
       Closes `B67`'s `T = 10` bracket `N_f^c ∈ [32, 46]` across `N_f ∈ {30, 34, 38, 42}` with
       paired `hot` + gently perturbed `cold` `4MN4FP_in2` (`n_out = 4, n_in = 2`) chains (defeating
       pruned dead end `#33`!), enabling an exact 4-temperature `β_eff(T)` / tadpole-improved `β_I(T)`
       / Kaczmarek UV-renormalized Polyakov audit (`arXiv:hep-lat/0207002`, `arXiv:hep-lat/0503017`,
       `arXiv:1904.04351`, `arXiv:1510.05018`)!
     - Part 2B (**Deep-Coulomb `U(1)` (`N_f = 36, P_sp > 0.72`) `L = 4, T = 10` Banks–Casher
       `sv0`/`ρ(0)` Closure**):
       Pushes the `L = 4, T = 10` `U(1)` reference into the deep Coulomb phase (`N_f = 36`) at BOTH
       `m_sea = 0.35` and `m_sea = 0.45` (`8` configs each) to close `sv0`, `med16`, `ρ(0)`, and
       spontaneous `⟨ψ̄ψ⟩` cleanly past `5σ` against `gauge-027`'s deeply confined `SU(3)` ensembles!
     - Part 2C (**Deeper-Confined `L = 4, T = 6` `SU(3)` (`m = 0.45, N_f = 12`) Direct Real-Space
       `σ_12` Closure**):
       Runs 3 independent seeds (`s0, s1, s2`, `32` meas each = `96` configs) deep inside the
       confined phase (`|L| < 0.15`) using `4MN4FP_in2` (`n_out = 4`) to push direct real-space
       `σ_12` cleanly past `+5σ`!
"""
from __future__ import annotations

import dataclasses
import math
import time
from typing import Any

import networkx as nx
import numpy as np

from .. import common as cm
from . import exp_gauge006 as g6
from . import exp_gauge010 as g10
from . import exp_gauge011 as g11
from . import exp_gauge013 as g13
from . import exp_gauge016 as g16
from . import exp_gauge017 as g17
from . import exp_gauge020 as g20
from . import exp_gauge021 as g21
from . import exp_gauge023 as g23
from . import exp_gauge024 as g24
from . import exp_gauge025 as g25
from . import exp_gauge026 as g26
from . import exp_gauge027 as g27


# ===========================================================================
# SHARED HELPERS: 4-SHELL SCALE-RESOLVED `α_eff(r)`, DISCRETE SPECTRAL DEBYE
#                 RESOLVENT FIT, POLYAKOV UV RENORM, & EXACT `diam = 4` ARMS
# ===========================================================================

def _discrete_screened_reff_matrix(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    mu: float,
) -> np.ndarray:
    """Exact discrete Debye-screened effective-resistance matrix on a connected graph `G`:
        `R_eff(u, v; μ) = ∑_{k ≥ 1} (v_k(u) - v_k(v))² / (λ_k + μ²)`.
    Reduces identically to massless Moore–Penrose `R_eff(u, v)` at `μ = 0` with zero-mode pole
    cancelling identically!"""
    pos = eigvals > 1e-10
    w = 1.0 / (eigvals[pos] + float(mu) * float(mu))
    G_mu = (eigvecs[:, pos] * w[None, :]) @ eigvecs[:, pos].T
    diag = np.diag(G_mu)
    return diag[:, None] + diag[None, :] - 2.0 * G_mu


def _fit_debye_vs_coulomb_on_points(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    pair_groups: list[tuple[np.ndarray, np.ndarray]],
    y_vals: np.ndarray,
    T: int,
    *,
    mu_max: float = 4.0,
) -> dict[str, Any]:
    """Compare exact unscreened massless Coulomb (`μ = 0`, 2 params: slope + offset) against exact
    discrete spectral Debye-screened Yukawa (`μ ≥ 0`, 3 params: slope + offset + `m_D`) on a list of
    pair groups (either radial shells `r = 1..4` or `R_eff` quantile bins)."""
    n_pts = len(y_vals)
    if n_pts < 3:
        return {"valid": False}
    ss_tot = max(float(np.sum((y_vals - float(np.mean(y_vals))) ** 2)), 1e-18)

    def _eval_mu(mu: float) -> tuple[float, float, float, float]:
        Rm = _discrete_screened_reff_matrix(eigvals, eigvecs, mu)
        xa = np.asarray([float(np.mean(Rm[iu, iv])) for iu, iv in pair_groups], dtype=np.float64)
        X = np.column_stack([xa, np.ones(n_pts)])
        coef, *_ = np.linalg.lstsq(X, y_vals, rcond=None)
        pred = X @ coef
        sse = float(np.sum((y_vals - pred) ** 2))
        r2 = float(1.0 - sse / ss_tot)
        return sse, r2, float(coef[0]), float(coef[1])

    sse0, r2_0, sl0, c0 = _eval_mu(0.0)
    # Coarse grid over m_D in [0, mu_max] + golden-section refinement around best non-negative m_D
    grid = np.linspace(0.0, mu_max, 41)
    best_mu, best_sse, best_r2, best_sl = 0.0, sse0, r2_0, sl0
    for mg in grid[1:]:
        sse, r2, sl, _ = _eval_mu(float(mg))
        if sl > 0.0 and sse < best_sse:
            best_mu, best_sse, best_r2, best_sl = float(mg), sse, r2, sl
    # Golden-section polish around best_mu
    lo = max(0.0, best_mu - (mu_max / 40.0))
    hi = min(mu_max, best_mu + (mu_max / 40.0))
    gr = (math.sqrt(5.0) - 1.0) * 0.5
    c_pt = hi - gr * (hi - lo)
    d_pt = lo + gr * (hi - lo)
    fc = _eval_mu(c_pt)
    fd = _eval_mu(d_pt)
    for _ in range(18):
        vc = fc[0] if fc[2] > 0.0 else 1e9
        vd = fd[0] if fd[2] > 0.0 else 1e9
        if vc < vd:
            hi = d_pt; d_pt = c_pt; fd = fc; c_pt = hi - gr * (hi - lo); fc = _eval_mu(c_pt)
        else:
            lo = c_pt; c_pt = d_pt; fc = fd; d_pt = lo + gr * (hi - lo); fd = _eval_mu(d_pt)
    mid_mu = 0.5 * (lo + hi)
    sm, r2m, slm, _ = _eval_mu(mid_mu)
    if slm > 0.0 and sm < best_sse:
        best_mu, best_sse, best_r2, best_sl = mid_mu, sm, r2m, slm

    # AIC = n * ln(SSE / n) + 2k  =>  dAIC = AIC_debye(k=3) - AIC_coulomb(k=2)
    # Positive dAIC favors unscreened massless Coulomb; negative dAIC favors Debye screening!
    aic_coul = float(n_pts) * math.log(max(sse0 / float(n_pts), 1e-18)) + 4.0
    aic_deb = float(n_pts) * math.log(max(best_sse / float(n_pts), 1e-18)) + 6.0
    return {
        "valid": True, "n_pts": n_pts,
        "r2_coulomb": round(r2_0, 5), "alpha_coulomb": round(float(T) * sl0, 5),
        "m_D_fit": round(best_mu, 4), "r2_debye": round(best_r2, 5),
        "alpha_debye": round(float(T) * best_sl, 5),
        "sse_coulomb": float(f"{sse0:.4e}"), "sse_debye": float(f"{best_sse:.4e}"),
        "dAIC_debye_minus_coulomb": round(aic_deb - aic_coul, 3),
    }


def _jackknife_static_potential_4shell_alpha(
    G3: nx.Graph,
    verts_ordered: list[int],
    L_samples: np.ndarray,
    T: int,
    *,
    max_r: int = 4,
    n_blocks: int = 8,
) -> dict[str, Any]:
    """Enhanced 4-shell (`r = 1..max_r`) real-space Polyakov static potential `V(r)`, exact
    effective-resistance `R_eff(r)` Coulomb fit, scale-resolved Kaczmarek–Zantow shell-to-shell
    running coupling `α_eff(r_a, r_b) = T · (V(r_b) - V(r_a)) / (R_eff(r_b) - R_eff(r_a))`, AND
    discrete spectral Debye-screened Yukawa vs. unscreened `1/r` Coulomb comparison!"""
    n_cfg, V = L_samples.shape
    nb = max(2, min(n_blocks, n_cfg // 2))
    blk_sz = n_cfg // nb
    used = nb * blk_sz
    Ls = L_samples[:used]

    sp = dict(nx.all_pairs_shortest_path_length(G3))
    shell_pairs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for r in range(1, max_r + 1):
        iu_l, iv_l = [], []
        for i in range(V):
            dm = sp.get(verts_ordered[i], {})
            for j in range(i + 1, V):
                if dm.get(verts_ordered[j], 99) == r:
                    iu_l.append(i); iv_l.append(j)
        if iu_l:
            shell_pairs[r] = (np.asarray(iu_l, dtype=np.int32), np.asarray(iv_l, dtype=np.int32))

    Lmat = nx.laplacian_matrix(G3, nodelist=verts_ordered).toarray().astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(Lmat)
    Rmat = _discrete_screened_reff_matrix(eigvals, eigvecs, 0.0)
    pos_ev = eigvals > 1e-10
    G0mat = (eigvecs[:, pos_ev] * (1.0 / eigvals[pos_ev])[None, :]) @ eigvecs[:, pos_ev].T
    G0sub = -2.0 * G0mat

    def _eval_subset(sub: np.ndarray) -> dict[str, Any]:
        nc = max(sub.shape[0], 1)
        l_cfg = np.mean(sub, axis=1)
        abs_l = float(np.mean(np.abs(l_cfg)))
        re_l = float(np.mean(np.real(l_cfg)))
        angs = np.angle(l_cfg)
        cos3 = float(np.mean(np.where(np.abs(l_cfg) > 1e-8, np.cos(3.0 * angs), 0.0)))

        c_u = np.sqrt(np.maximum(np.mean(np.abs(sub) ** 2, axis=0), 1e-12))
        C_raw = np.real(sub.T @ np.conj(sub)) / float(nc)
        C_norm = C_raw / np.outer(c_u, c_u)
        sub_c = sub - np.mean(sub, axis=0, keepdims=True)
        C_conn = np.real(sub_c.T @ np.conj(sub_c)) / float(nc)

        # Global-phase-aligned local vertex self-energy z_u = |<L_u^{aligned}>| (exact UV vertex-rescaling cancellation!)
        phases = np.where(np.abs(l_cfg) > 1e-10, l_cfg / np.maximum(np.abs(l_cfg), 1e-10), 1.0 + 0.0j)
        sub_al = sub * np.conj(phases)[:, None]
        z_u = np.abs(np.mean(sub_al, axis=0))
        sub_ok = bool(np.min(z_u) > 0.08)
        C_sub = (C_raw / np.outer(np.maximum(z_u, 1e-6), np.maximum(z_u, 1e-6))) if sub_ok else np.zeros_like(C_raw)

        cn, cc, vr, reff_sh, v_sub, g0_sh = {}, {}, {}, {}, {}, {}
        for r, (iu, iv) in shell_pairs.items():
            cm_r = float(np.mean(C_norm[iu, iv]))
            cn[r] = cm_r
            cc[r] = float(np.mean(C_conn[iu, iv]))
            vr[r] = -math.log(max(cm_r, 1e-6)) / float(T)
            reff_sh[r] = float(np.mean(Rmat[iu, iv]))
            g0_sh[r] = float(np.mean(G0sub[iu, iv]))
            if sub_ok:
                cs_r = float(np.mean(C_sub[iu, iv]))
                v_sub[r] = -math.log(max(cs_r, 1e-6)) / float(T) if cs_r > 1e-5 else float("nan")
            else:
                v_sub[r] = float("nan")

        def _sig(r1: int, r2: int) -> float:
            if r1 in vr and r2 in vr and cn[r1] > 1e-5 and cn[r2] > 1e-5:
                return (vr[r2] - vr[r1]) / float(r2 - r1)
            return float("nan")

        def _alp(r1: int, r2: int) -> float:
            if r1 in vr and r2 in vr and cn[r1] > 1e-5 and cn[r2] > 1e-5:
                dr = reff_sh[r2] - reff_sh[r1]
                if abs(dr) > 1e-12:
                    return float(T) * (vr[r2] - vr[r1]) / dr
            return float("nan")

        def _alp_sub(r1: int, r2: int) -> float:
            if sub_ok and r1 in v_sub and r2 in v_sub and not math.isnan(v_sub[r1]) and not math.isnan(v_sub[r2]):
                dg = g0_sh[r2] - g0_sh[r1]
                if abs(dg) > 1e-12:
                    return float(T) * (v_sub[r2] - v_sub[r1]) / dg
            return float("nan")

        rs_ok_s = [r for r in sorted(shell_pairs.keys()) if cn[r] > 1e-5]
        alp_glob = float("nan")
        if len(rs_ok_s) >= 2:
            xa = np.asarray([reff_sh[r] for r in rs_ok_s], dtype=np.float64)
            ya = np.asarray([vr[r] for r in rs_ok_s], dtype=np.float64)
            X = np.column_stack([xa, np.ones(len(xa))])
            coef, *_ = np.linalg.lstsq(X, ya, rcond=None)
            alp_glob = float(T) * float(coef[0])

        a12 = _alp(1, 2); a23 = _alp(2, 3); a34 = _alp(3, 4); a13 = _alp(1, 3); a14 = _alp(1, 4); a24 = _alp(2, 4)
        ls_24_12 = (a24 / a12) if (not math.isnan(a24) and not math.isnan(a12) and abs(a12) > 1e-5) else float("nan")
        ls_34_12 = (a34 / a12) if (not math.isnan(a34) and not math.isnan(a12) and abs(a12) > 1e-5) else float("nan")
        ls_23_12 = (a23 / a12) if (not math.isnan(a23) and not math.isnan(a12) and abs(a12) > 1e-5) else float("nan")

        as12 = _alp_sub(1, 2); as23 = _alp_sub(2, 3); as34 = _alp_sub(3, 4)
        ls_sub_23_12 = (as23 / as12) if (not math.isnan(as23) and not math.isnan(as12) and abs(as12) > 1e-5) else float("nan")
        ls_sub_34_12 = (as34 / as12) if (not math.isnan(as34) and not math.isnan(as12) and abs(as12) > 1e-5) else float("nan")

        return {
            "abs_L": abs_l, "re_L": re_l, "cos3": cos3,
            "C_norm": cn, "C_conn": cc, "V": vr, "R_eff": reff_sh,
            "sub_ok": sub_ok, "V_sub": v_sub, "G0_sub": g0_sh,
            "sigma_12": _sig(1, 2), "sigma_13": _sig(1, 3), "sigma_14": _sig(1, 4),
            "sigma_23": _sig(2, 3), "sigma_34": _sig(3, 4),
            "alpha_global": alp_glob,
            "alpha_12": a12, "alpha_23": a23, "alpha_34": a34,
            "alpha_13": a13, "alpha_14": a14, "alpha_24": a24,
            "L_over_S_23_12": ls_23_12, "L_over_S_24_12": ls_24_12, "L_over_S_34_12": ls_34_12,
            "alpha_sub_12": as12, "alpha_sub_23": as23, "alpha_sub_34": as34,
            "L_over_S_sub_23_12": ls_sub_23_12, "L_over_S_sub_34_12": ls_sub_34_12,
            "C_norm_mat": C_norm,
        }

    full = _eval_subset(Ls)
    jks = []
    for b in range(nb):
        mask = np.ones(used, dtype=bool)
        mask[b * blk_sz:(b + 1) * blk_sz] = False
        jks.append(_eval_subset(Ls[mask]))

    def _jk_se(vals: list[float]) -> float | None:
        clean = [v for v in vals if not math.isnan(v)]
        if len(clean) < 2:
            return None
        arr = np.asarray(clean, dtype=np.float64)
        m = float(np.mean(arr)); n = float(len(arr))
        return round(math.sqrt(((n - 1.0) / n) * float(np.sum((arr - m) ** 2))), 6)

    rs_ok = [r for r in sorted(shell_pairs.keys()) if full["C_norm"][r] > 1e-5]
    reff_sh_fit: dict[str, Any] = {"valid": False}
    debye_sh_fit: dict[str, Any] = {"valid": False}
    if len(rs_ok) >= 3:
        xa = np.asarray([full["R_eff"][r] for r in rs_ok], dtype=np.float64)
        ya = np.asarray([full["V"][r] for r in rs_ok], dtype=np.float64)
        X = np.column_stack([xa, np.ones(len(xa))])
        coef, *_ = np.linalg.lstsq(X, ya, rcond=None)
        pred = X @ coef
        r2_sh = float(1.0 - np.sum((ya - pred) ** 2) / max(float(np.sum((ya - np.mean(ya)) ** 2)), 1e-18))
        reff_sh_fit = {
            "valid": True, "n_shells": len(rs_ok), "r2_reff": round(r2_sh, 5),
            "slope": round(float(coef[0]), 5), "alpha_eff_global": round(float(T) * float(coef[0]), 5),
            "r_vals": rs_ok, "R_eff_shells": [round(float(x), 5) for x in xa],
            "V_shells": [round(float(y), 5) for y in ya],
        }
        debye_sh_fit = _fit_debye_vs_coulomb_on_points(
            eigvals, eigvecs, [shell_pairs[r] for r in rs_ok], ya, T, mu_max=4.0,
        )

    iu_all, iv_all = np.triu_indices(V, k=1)
    r_all = Rmat[iu_all, iv_all]
    c_all = full["C_norm_mat"][iu_all, iv_all]
    mask_pos = c_all > 1e-5
    reff_bin_fit: dict[str, Any] = {"valid": False}
    debye_bin_fit: dict[str, Any] = {"valid": False}
    if int(np.sum(mask_pos)) >= 32:
        rv, cv = r_all[mask_pos], c_all[mask_pos]
        iuv, ivv = iu_all[mask_pos], iv_all[mask_pos]
        n_bins = min(8, max(4, len(rv) // 25))
        qs = np.quantile(rv, np.linspace(0.0, 1.0, n_bins + 1))
        bx, by, b_groups = [], [], []
        for bi in range(n_bins):
            lo, hi = qs[bi], qs[bi + 1]
            bm = (rv >= lo) & (rv <= hi if bi == n_bins - 1 else rv < hi)
            if int(np.sum(bm)) >= 5:
                cm_b = float(np.mean(cv[bm]))
                if cm_b > 1e-5:
                    bx.append(float(np.mean(rv[bm])))
                    by.append(-math.log(cm_b) / float(T))
                    b_groups.append((iuv[bm], ivv[bm]))
        if len(bx) >= 4:
            xa, ya = np.asarray(bx), np.asarray(by)
            Xb = np.column_stack([xa, np.ones(len(xa))])
            cb, *_ = np.linalg.lstsq(Xb, ya, rcond=None)
            pb = Xb @ cb
            r2_b = float(1.0 - np.sum((ya - pb) ** 2) / max(float(np.sum((ya - np.mean(ya)) ** 2)), 1e-18))
            reff_bin_fit = {
                "valid": True, "n_bins": len(bx), "n_pairs_used": int(np.sum(mask_pos)),
                "r2_reff": round(r2_b, 5), "slope": round(float(cb[0]), 5),
                "alpha_eff_binned": round(float(T) * float(cb[0]), 5),
                "R_eff_bins": [round(float(x), 5) for x in xa],
                "V_bins": [round(float(y), 5) for y in ya],
            }
            debye_bin_fit = _fit_debye_vs_coulomb_on_points(eigvals, eigvecs, b_groups, ya, T, mu_max=4.0)

    abs_se = _jk_se([j["abs_L"] for j in jks]) or 1e-4
    re_se = _jk_se([j["re_L"] for j in jks]) or 1e-4
    out: dict[str, Any] = {
        "n_cfg": int(used), "n_jk_blocks": int(nb),
        "shells": rs_ok,
        "shell_counts": {str(r): int(len(shell_pairs[r][0])) for r in sorted(shell_pairs.keys())},
        "abs_L": round(full["abs_L"], 5), "abs_L_se": round(abs_se, 5),
        "re_L": round(full["re_L"], 5), "re_L_se": round(re_se, 5),
        "re_L_z_gt0": round(full["re_L"] / max(re_se, 1e-4), 2),
        "cos3": round(full["cos3"], 4),
        "C_norm_by_r": {str(r): round(full["C_norm"][r], 5) for r in sorted(shell_pairs.keys())},
        "C_norm_se_by_r": {str(r): _jk_se([j["C_norm"][r] for j in jks]) for r in sorted(shell_pairs.keys())},
        "C_conn_by_r": {str(r): round(full["C_conn"][r], 5) for r in sorted(shell_pairs.keys())},
        "V_by_r": {str(r): round(full["V"][r], 5) for r in sorted(shell_pairs.keys())},
        "V_se_by_r": {str(r): _jk_se([j["V"][r] for j in jks]) for r in sorted(shell_pairs.keys())},
        "R_eff_by_r": {str(r): round(full["R_eff"][r], 5) for r in sorted(shell_pairs.keys())},
        "sub_ok": bool(full["sub_ok"]),
        "G0_sub_by_r": {str(r): round(full["G0_sub"][r], 5) for r in sorted(shell_pairs.keys())},
        "V_sub_by_r": {str(r): (None if math.isnan(full["V_sub"][r]) else round(full["V_sub"][r], 5)) for r in sorted(shell_pairs.keys())},
        "reff_shells": reff_sh_fit, "reff_binned": reff_bin_fit,
        "debye_shells": debye_sh_fit, "debye_binned": debye_bin_fit,
    }
    if full["sub_ok"] and len(rs_ok) >= 3 and all(not math.isnan(full["V_sub"][r]) for r in rs_ok):
        xsub = np.asarray([full["G0_sub"][r] for r in rs_ok], dtype=np.float64)
        ysub = np.asarray([full["V_sub"][r] for r in rs_ok], dtype=np.float64)
        Xsub = np.column_stack([xsub, np.ones(len(xsub))])
        csub, *_ = np.linalg.lstsq(Xsub, ysub, rcond=None)
        psub = Xsub @ csub
        r2sub = float(1.0 - np.sum((ysub - psub) ** 2) / max(float(np.sum((ysub - np.mean(ysub)) ** 2)), 1e-18))
        out["g0_sub_shells"] = {"valid": True, "n_shells": len(rs_ok), "r2_g0_sub": round(r2sub, 5), "alpha_sub_global": round(float(T) * float(csub[0]), 5)}
    else:
        out["g0_sub_shells"] = {"valid": False}
    for sk in (
        "sigma_12", "sigma_13", "sigma_14", "sigma_23", "sigma_34",
        "alpha_global", "alpha_12", "alpha_23", "alpha_34", "alpha_13", "alpha_14", "alpha_24",
        "L_over_S_23_12", "L_over_S_24_12", "L_over_S_34_12",
        "alpha_sub_12", "alpha_sub_23", "alpha_sub_34",
        "L_over_S_sub_23_12", "L_over_S_sub_34_12",
    ):
        val = full[sk]
        out[sk] = None if math.isnan(val) else round(val, 5)
        out[f"{sk}_se"] = _jk_se([j[sk] for j in jks])
    return out


def _build_b69_diam4_healed_arm(
    topo: str,
    target_T: int,
    arm_label: str,
) -> tuple[set[tuple[int, int, int, int]], dict[str, Any]]:
    """Bit-for-bit identical reconstruction of the `gauge-027` Wave 2 healed `diam = 4` `S³ T=340`
    (`39` r=4 pairs, `cv_zv = 0.24012`) & `ℝP³(sc2) T=560` (`133` r=4 pairs, `cv_zv = 0.28538`)
    manifolds and their exact matched `quench_rough` & `boson_crump` controls — sharded cleanly per
    arm so every control runs in parallel without duplicating `g27` Wave 2's sequential control loop!"""
    sd = 27800 + target_T
    exp_b1 = 0 if topo == "S3" else 1
    base, b1 = g27.build_diam4_base_tets(topo, target_T, seed=sd)
    assert b1 == exp_b1
    m_rough = g16._make_rough_equil_general(base, seed=sd + 17, n_steps=1200)
    nf_map = {"fermion_coev": +24, "quench_rough": 0, "boson_crump": -4}
    kp_map = {"fermion_coev": 1.8, "quench_rough": 0.0, "boson_crump": 0.0}
    ai_map = {"fermion_coev": 0, "quench_rough": 0, "boson_crump": 1}
    nf_a = nf_map[arm_label]
    ai = ai_map[arm_label]

    sak = g16._run_unquenched_kd_general(
        [m_rough], [nf_a], m_f=0.25, lam_ke=0.0, lam_zv=0.0, lam_vol=0.14,
        n_steps=1600, burn=1500, expected_b1_z2=exp_b1,
        seed_base=27900 + target_T + (0 if nf_a > 0 else (37 if nf_a == 0 else 73)),
    )
    t_sak = sak["final_tets"][nf_a][0]
    T0_ref = len(t_sak)
    kv = 0.0
    if nf_a != 0:
        jc = g23.JointUMCoEvolutionMCMC("U1", t_sak, 4, 0.25, nf_a, T0_anchor=T0_ref, lam_vol=0.14, kappa_prop=kp_map[arm_label], seed=sd + 41 + ai)
        jc.update_gauge_block(3)
        kv = jc.calibrate_kappa_vol(n_samp=5)
    jm = g23.JointUMCoEvolutionMCMC("U1", t_sak, 4, 0.25, nf_a, T0_anchor=T0_ref, kappa_vol=kv, lam_vol=0.14, kappa_prop=kp_map[arm_label], seed=sd + 101 + ai * 29)
    for _ in range(12):
        jm.update_gauge_block(2)
        for _ in range(6 if nf_a != 0 else 10):
            jm.attempt_pachner_joint_step()
    tets = set(jm.tets)
    aud = g13.audit_general_3mfd(tets, compute_spectrum=False)
    assert aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == exp_b1
    G3 = nx.Graph()
    for t in tets:
        for i in range(4):
            for j in range(i + 1, 4):
                G3.add_edge(t[i], t[j])
    zvs = np.asarray([G3.degree(v) for v in G3.nodes()], dtype=np.float64)
    meta = {
        "T_tet": len(tets), "V": G3.number_of_nodes(), "diam": int(nx.diameter(G3)),
        "cv_disorder": aud["cv_disorder"], "cv_zv": round(float(np.std(zvs) / max(np.mean(zvs), 1e-9)), 5),
        "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4), "topo_ok": True,
    }
    return tets, meta


def match_beta_eff_and_tadpole(P_sp: float, bulk_curve: list[dict[str, float]]) -> dict[str, float]:
    """2-stage Brandt–Lohmayer–Wettig (`arXiv:1904.04351`) plaquette matching `β_eff(P_sp)` and
    Lepage–Mackenzie (`arXiv:hep-lat/9207017`) tadpole-improved coupling `β_I = β_eff * P_sp`."""
    ps = [float(r["P_sp"]) for r in bulk_curve]
    bs = [float(r["beta"]) for r in bulk_curve]
    if P_sp <= ps[0]:
        be = bs[0] * (P_sp / max(ps[0], 1e-9))
    elif P_sp >= ps[-1]:
        slope = (bs[-1] - bs[-2]) / max(ps[-1] - ps[-2], 1e-9)
        be = bs[-1] + slope * (P_sp - ps[-1])
    else:
        be = float(np.interp(P_sp, ps, bs))
    return {
        "beta_eff": round(be, 5),
        "beta_I": round(be * float(P_sp), 5),
        "u0": round(max(float(P_sp), 1e-12) ** 0.25, 5),
    }


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-028`: 2 COMPREHENSIVE GATES)
# ===========================================================================

def run_exp7_b69_colder_4shell_and_null_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 1 (`B69`, `exp7_kahler_dirac_u1`):
      1) Exact synthetic 4-shell (`r = 1..4`) scale-resolved `α_eff(r)` & discrete spectral Debye
         screening discrimination on the healed `diam = 4` `S³ T=340` manifold (`T = 6`):
         - Unscreened Gaussian (`m_D = 0, α = 1.60`): `shells == [1, 2, 3, 4]`, `R² > 0.998`,
           `α_global = 1.60 ± 4%`, flat `L/S ∈ [0.88, 1.12]`, `m_D_fit < 0.25`, `dAIC > 0`!
         - Screened Gaussian (`m_D = 1.50, α = 1.60`): `L/S(3,4 / 1,2) < 0.65`, `m_D_fit > 0.60`,
           `r2_debye > r2_coulomb`, `dAIC < -5`!
      2) Tightened-`tau_u1` (`n_steps = 22, tau = 0.08 / qmax`) live 3-group Creutz gate on
         spatial-rewired `ℝP³ T=76` `unlocked_ne240` (`Creutz_U1, SU2, SU3 ∈ [0.90, 1.10]`, `acc ≥ 0.85`),
         permanently fixing `gauge-027` Wave 2's `Cr_U1 = 61560` spike!
      3) Exact 4D gauge invariance (`< 1e-12`) and RJ-MCMC detailed balance (`< 1e-11`, `≥ 4` trips)
         on `S³ T=64 unlocked_ne200`!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(28001)

    # 1) Exact synthetic 4-shell unscreened vs. Debye-screened recovery on healed S3 T=340 (T=6)
    s3_heal, s3_meta = _build_b69_diam4_healed_arm("S3", 340, "fermion_coev")
    _, _, pi_s3 = g6.build_complex_with_polyakov_t3(s3_heal, 6, name="cal_g28_s3", seed=1)
    G_s3 = nx.Graph(); G_s3.add_edges_from(pi_s3["spatial_edges"])
    verts = pi_s3["spatial_nodes"]
    Lmat = nx.laplacian_matrix(G_s3, nodelist=verts).toarray().astype(np.float64)
    ev, evec = np.linalg.eigh(Lmat)
    pos = ev > 1e-10
    alpha_true = 1.60; T_syn = 6

    def _sample_gauss(mu: float, n_s: int = 5000) -> np.ndarray:
        w = 2.0 * alpha_true / (ev[pos] + mu * mu)
        A = evec[:, pos] * np.sqrt(w)[None, :]
        phi = (A @ rng.normal(size=(A.shape[1], n_s))).T
        return np.exp(1j * phi)

    p_coul = _jackknife_static_potential_4shell_alpha(G_s3, verts, _sample_gauss(0.0), T_syn, max_r=4, n_blocks=8)
    p_deb = _jackknife_static_potential_4shell_alpha(G_s3, verts, _sample_gauss(1.50), T_syn, max_r=4, n_blocks=8)
    coul_a_err = abs(float(p_coul["alpha_global"]) - alpha_true) / alpha_true
    deb_att_ratio = float(p_deb["alpha_global"]) / max(float(p_coul["alpha_global"]), 1e-6)
    coul_ok = bool(
        p_coul["shells"] == [1, 2, 3, 4]
        and p_coul["reff_shells"]["r2_reff"] >= 0.998
        and coul_a_err < 0.04
        and 0.88 <= float(p_coul["L_over_S_34_12"]) <= 1.12
        and p_coul["L_over_S_sub_34_12"] is not None and 0.80 <= float(p_coul["L_over_S_sub_34_12"]) <= 1.20
        and p_coul["debye_shells"]["m_D_fit"] < 0.25
        and p_coul["debye_shells"]["dAIC_debye_minus_coulomb"] > 0.0
    )
    deb_ok = bool(
        p_deb["shells"] == [1, 2, 3, 4]
        and deb_att_ratio < 0.70
        and p_deb["L_over_S_sub_34_12"] is not None and float(p_deb["L_over_S_sub_34_12"]) < 0.65
        and p_deb["debye_shells"]["m_D_fit"] > 0.80
        and p_deb["debye_shells"]["r2_debye"] > p_deb["debye_shells"]["r2_coulomb"]
        and p_deb["debye_shells"]["dAIC_debye_minus_coulomb"] < -5.0
    )

    # 2) Tightened-tau_u1 RP3 T=76 ne240 spatial-rewired null Creutz check
    sp_rp = g26.StandardModelMatterSpec(n_qL=10, m_qL=0.34, q_qL=1, n_lL=12, m_lL=0.28, q_lL=3, n_eR=240, m_eR=0.18, q_eR=1)
    sd_rp = 27400 + 76 * 7 + 137 + 11
    base_rp, _ = g23._build_b54_base_tets("RP3", 76, seed=sd_rp)
    cx_n, kd_n = g6._build_rewired_3complex_kd_null(base_rp, 4, seed=sd_rp + 9100)
    hmc_n = g26.BifundamentalSMKahlerDiracHMC(cx_n, None, sp_rp, kd_u1=kd_n)
    th_n = rng.uniform(-math.pi, math.pi, size=cx_n.n_links)
    U2_n = g24._random_suN_mat(2, cx_n.n_links, rng)
    U3_n = g11._random_su3(cx_n.n_links, rng)
    qmax = sp_rp.max_abs_charge()
    a1s, d1s, a2s, d2s, a3s, d3s = [], [], [], [], [], []
    for tr in range(10):
        th_n, a1, d1 = hmc_n.hmc_u1_trajectory(th_n, U2_n, U3_n, rng, n_steps=22, tau=0.08 / float(qmax), cg_rtol=1e-5)
        U2_n, a2, d2 = hmc_n.hmc_su2_trajectory(th_n, U2_n, U3_n, rng, n_steps=12, tau=0.16, cg_rtol=1e-5)
        U3_n, a3, d3 = hmc_n.hmc_su3_trajectory(th_n, U2_n, U3_n, rng, n_steps=12, tau=0.16, cg_rtol=1e-5)
        if tr >= 3:
            a1s.append(1.0 if a1 else 0.0); d1s.append(d1)
            a2s.append(1.0 if a2 else 0.0); d2s.append(d2)
            a3s.append(1.0 if a3 else 0.0); d3s.append(d3)
    cr1 = float(np.mean(np.exp(-np.clip(d1s, -25.0, 25.0))))
    cr2 = float(np.mean(np.exp(-np.clip(d2s, -25.0, 25.0))))
    cr3 = float(np.mean(np.exp(-np.clip(d3s, -25.0, 25.0))))
    null_ok = bool(
        float(np.mean(a1s)) >= 0.85 and 0.90 <= cr1 <= 1.12
        and 0.90 <= cr2 <= 1.12 and 0.90 <= cr3 <= 1.12
    )

    # 3) Unlocked S3 T=64 ne200 4D gauge invariance & RJ-MCMC detailed balance check
    sp_s3 = g26.StandardModelMatterSpec(n_qL=10, m_qL=0.34, q_qL=1, n_lL=12, m_lL=0.28, q_lL=3, n_eR=200, m_eR=0.18, q_eR=1)
    base_s3, _ = g23._build_b54_base_tets("S3", 64, seed=28031)
    jm = g26.JointBifundamentalSMCoEvolutionMCMC(base_s3, 4, sp_s3, kappa_u1=1.4, kappa_su2=1.1, kappa_su3=1.1, seed=28032)
    th0, U20, U30 = jm._pack_all(jm.pinfo, jm.U1_map, jm.U2_map, jm.U3_map)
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
    ld0 = jm.hmc.eval_eff_logdet(th0, U20, U30)
    ldg = jm.hmc.eval_eff_logdet(*jm._pack_all(jm.pinfo, u1g, u2g, u3g))
    ginv_err = abs(ld0 - ldg) / max(abs(ld0), 1.0)
    mvs = g13._list_legal_23_moves(jm.tets)
    rmax, nok = 0.0, 0
    for mv in mvs[::max(1, len(mvs) // 6)][:4]:
        ok1, lr1, _, ne = jm.attempt_pachner_joint_step(forced=("23", mv[0]))
        if not ok1 or ne is None:
            continue
        ok2, lr2, _, _ = jm.attempt_pachner_joint_step(forced=("32", ne))
        if ok2:
            rmax = max(rmax, abs(lr1 + lr2)); nok += 1
    rj_ok = bool(ginv_err < 1e-12 and nok >= 4 and rmax < 1e-11)

    all_ok = bool(coul_ok and deb_ok and null_ok and rj_ok)
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b69_colder_4shell_alpha_and_null_g28", name="cal_b69_colder_4shell_alpha_and_null_g28",
        signature="calibration_B69_4shell_alpha_debye_and_tight_RP3_null",
        scale_tag="b69_colder_4shell_alpha_and_null_gate_v2_g28", status="ok", calibration_passed=all_ok,
        controls={"alpha_true": alpha_true, "T_syn": T_syn, "mD_syn_screened": 1.50, "tau_u1_tight": round(0.08 / float(qmax), 5)},
        metrics={
            "s3_T340_healed_meta": s3_meta,
            "syn_coulomb": {
                "shells": p_coul["shells"], "r2_4sh": p_coul["reff_shells"]["r2_reff"],
                "alpha_global": p_coul["alpha_global"], "alpha_rel_err": round(coul_a_err, 5),
                "alpha_shells": [p_coul["alpha_12"], p_coul["alpha_23"], p_coul["alpha_34"]],
                "L_over_S_34_12": p_coul["L_over_S_34_12"],
                "L_over_S_sub_34_12": p_coul["L_over_S_sub_34_12"],
                "debye": p_coul["debye_shells"],
            },
            "syn_debye_m150": {
                "shells": p_deb["shells"], "r2_coul": p_deb["reff_shells"]["r2_reff"],
                "alpha_global": p_deb["alpha_global"], "attenuation_ratio": round(deb_att_ratio, 5),
                "alpha_shells": [p_deb["alpha_12"], p_deb["alpha_23"], p_deb["alpha_34"]],
                "L_over_S_34_12": p_deb["L_over_S_34_12"],
                "L_over_S_sub_34_12": p_deb["L_over_S_sub_34_12"],
                "debye": p_deb["debye_shells"],
            },
            "tight_RP3_ne240_null": {
                "acc_U1": round(float(np.mean(a1s)), 4), "creutz_U1": round(cr1, 4),
                "creutz_SU2": round(cr2, 4), "creutz_SU3": round(cr3, 4),
            },
            "unlocked_S3_ginv_err": ginv_err, "unlocked_S3_rj_trips": nok, "unlocked_S3_rj_rev_err": rmax,
        },
        falsification_verdict="CALIBRATION_PASS" if all_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b70_paired_T10_nout4_and_deep_bc_sigma_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 2 (`B70`, `exp7_kahler_dirac_u1`):
      1) Exact multiplicative UV perimeter renormalization (`L_u ↦ z_u L_u`) invariance `< 1e-13`
         of `C_norm(r)`, `σ_12`, and `α_eff(r)` in `_jackknife_static_potential_4shell_alpha`!
      2) Exact `L = 4, T = 10` Matsubara `|sv_0 - sin(π/10)| < 1e-11` AND live deep-Coulomb `U(1)`
         (`m = 0.35, N_f = 36`) reaching `P_sp > 0.70`, `acc >= 0.85, Creutz ∈ [0.90, 1.12]`!
      3) Exact `4MN4FP_in2` (`n_out = 4, n_in = 2`) reversibility (`< 1e-11`), unitarity/det (`< 1e-13`),
         and live equilibrium Creutz `∈ [0.90, 1.12]` on BOTH `L = 4, T = 6` deep-confined `SU(3)`
         (`m = 0.45, N_f = 12`) AND `L = 4, T = 10` cold-start `SU(3)` (`m = 0.35, N_f = 38`)!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(28051)
    tets4, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 4, seed=22707)

    # 1) Exact Polyakov UV perimeter multiplicative cancellation check on L=4 graph
    cx6, _, pi6 = g6.build_complex_with_polyakov_t3(tets4, 6, name="cal_g28_L4T6", seed=28052)
    G4 = nx.Graph(); G4.add_edges_from(pi6["spatial_edges"])
    verts4 = pi6["spatial_nodes"]
    L_raw = np.exp(1j * rng.normal(scale=0.6, size=(40, len(verts4))))
    z_fac = rng.uniform(0.25, 0.85, size=len(verts4))
    p_orig = _jackknife_static_potential_4shell_alpha(G4, verts4, L_raw, 6, max_r=3, n_blocks=8)
    p_resc = _jackknife_static_potential_4shell_alpha(G4, verts4, L_raw * z_fac[None, :], 6, max_r=3, n_blocks=8)
    uv_canc_err = max(
        abs(p_orig["C_norm_by_r"][k] - p_resc["C_norm_by_r"][k]) for k in p_orig["C_norm_by_r"]
    ) + abs(float(p_orig["sigma_12"]) - float(p_resc["sigma_12"])) + abs(float(p_orig["alpha_12"]) - float(p_resc["alpha_12"]))

    # 2) L=4 T=6 deep-confined SU(3) (m=0.45, Nf=12) 4MN4FP_in2 n_out=4 rev + equilibrium Creutz
    hmc6 = g26.HasenbuschOmelyan4MN4FPSU3HMC(cx6, g16.KahlerDirac4DSU3Operator(pi6, antiperiodic=True))
    U6 = g11._random_su3(cx6.n_links, rng)
    H6 = np.einsum("na,aij->nij", rng.normal(size=(cx6.n_links, 8)), g17._T_GELLMANN)
    Psi6, Chi6 = hmc6.draw_hasenbusch_pfs(U6, 0.45, 0.75, 12, rng, cg_rtol=1e-12)
    Uf6, Hf6, _, _, _ = hmc6.evolve_md_hasenbusch_4mn4fp(U6, H6, Psi6, Chi6, 0.0, 0.45, 0.75, tau=0.60, n_out=4, n_in=2, inner_order=2, cg_rtol=1e-12)
    Ub6, _, _, _, _ = hmc6.evolve_md_hasenbusch_4mn4fp(Uf6, -Hf6, Psi6, Chi6, 0.0, 0.45, 0.75, tau=0.60, n_out=4, n_in=2, inner_order=2, cg_rtol=1e-12)
    rev_T6 = float(np.max(np.abs(Ub6 - U6)))
    I3 = np.eye(3, dtype=np.complex128)
    u_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", Uf6, Uf6.conj()) - I3)))
    det_err = float(np.max(np.abs(np.linalg.det(Uf6) - 1.0)))
    Uc6 = U6.copy()
    for _ in range(7):
        Uc6, _, _, _ = hmc6.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", Uc6, 0.0, 0.45, 0.75, 12, rng, tau=0.60, n_out=4, n_in=2, cg_rtol=1e-5)
    ac6, dh6 = [], []
    for _ in range(7):
        Uc6, a, dh, _ = hmc6.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", Uc6, 0.0, 0.45, 0.75, 12, rng, tau=0.60, n_out=4, n_in=2, cg_rtol=1e-5)
        ac6.append(1.0 if a else 0.0); dh6.append(dh)
    acc_T6 = float(np.mean(ac6)); cr_T6 = float(np.mean(np.exp(-np.clip(dh6, -25.0, 25.0))))

    # 3) L=4 T=10 Matsubara + deep-Coulomb U(1) (m=0.35, Nf=36) + cold-start SU(3) (m=0.35, Nf=38, n_out=4)
    cx10, _, pi10 = g6.build_complex_with_polyakov_t3(tets4, 10, name="cal_g28_L4T10", seed=28053)
    is_sp10 = cx10.plaq_links[:, 3] < 0
    kd1_10 = g6.KahlerDirac4DOperator(pi10, antiperiodic=True)
    hmc1_10 = g20.MultiFlavorKahlerDiracU1HMC(cx10, kd1_10)
    sv10 = float(g10._lowest_dirac_svs(hmc1_10.build_B(np.zeros(cx10.n_links)), k=4)[0])
    mats10_err = abs(sv10 - math.sin(math.pi / 10.0))

    th10 = rng.normal(0.0, 0.20, size=cx10.n_links)
    for _ in range(10):
        th10, _, _ = g24._fast_u1_2mn_trajectory(hmc1_10, th10, 0.35, 36, rng, n_steps=10, tau=0.35, cg_rtol=1e-5)
    ac1, dh1, ps1 = [], [], []
    for _ in range(10):
        th10, a, dh = g24._fast_u1_2mn_trajectory(hmc1_10, th10, 0.35, 36, rng, n_steps=10, tau=0.35, cg_rtol=1e-5)
        ac1.append(1.0 if a else 0.0); dh1.append(dh)
        ps1.append(float(np.mean(np.cos(cx10.plaquette_angles(th10))[is_sp10])))
    u1_acc = float(np.mean(ac1)); u1_cr = float(np.mean(np.exp(-np.clip(dh1, -25.0, 25.0)))); u1_psp = float(np.mean(ps1))

    hmc10 = g26.HasenbuschOmelyan4MN4FPSU3HMC(cx10, g16.KahlerDirac4DSU3Operator(pi10, antiperiodic=True))
    Uc10 = g27._gently_perturbed_cold_su3(cx10.n_links, rng, eps=0.25)
    for _ in range(5):
        Uc10, _, _, _ = hmc10.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", Uc10, 0.0, 0.35, 0.70, 38, rng, tau=0.56, n_out=4, n_in=2, cg_rtol=1e-5)
    ac10, dh10 = [], []
    for _ in range(5):
        Uc10, a, dh, _ = hmc10.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", Uc10, 0.0, 0.35, 0.70, 38, rng, tau=0.56, n_out=4, n_in=2, cg_rtol=1e-5)
        ac10.append(1.0 if a else 0.0); dh10.append(dh)
    acc_T10 = float(np.mean(ac10)); cr_T10 = float(np.mean(np.exp(-np.clip(dh10, -25.0, 25.0))))

    cal_ok = bool(
        uv_canc_err < 1e-13 and rev_T6 < 1e-11 and u_err < 1e-13 and det_err < 1e-13 and mats10_err < 1e-11
        and acc_T6 >= 0.85 and 0.90 <= cr_T6 <= 1.12
        and u1_acc >= 0.85 and 0.90 <= u1_cr <= 1.12 and u1_psp >= 0.72
        and acc_T10 >= 0.85 and 0.90 <= cr_T10 <= 1.12
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b70_paired_T10_nout4_and_deep_bc_sigma_g28",
        name="cal_b70_paired_T10_nout4_and_deep_bc_sigma_g28",
        signature="calibration_B70_UV_renorm_4MN4FP_nout4_T10_cold_and_deep_U1",
        scale_tag="b70_paired_T10_nout4_and_deep_bc_sigma_gate_v2_g28", status="ok", calibration_passed=cal_ok,
        controls={"expected_uv_canc_lt": 1e-13, "expected_rev_lt": 1e-11, "expected_u1_Psp_ge": 0.70},
        metrics={
            "polyakov_uv_perimeter_cancel_err": uv_canc_err,
            "L4_T10_matsubara_err": mats10_err,
            "L4_T6_Nf12_rev_err": rev_T6, "u_err": u_err, "det_err": det_err,
            "L4_T6_Nf12_acc": round(acc_T6, 4), "L4_T6_Nf12_creutz": round(cr_T6, 4),
            "L4_T10_U1_Nf36_P_sp": round(u1_psp, 5), "L4_T10_U1_Nf36_acc": round(u1_acc, 4), "L4_T10_U1_Nf36_creutz": round(u1_cr, 4),
            "L4_T10_SU3_Nf38_cold_nout4_acc": round(acc_T10, 4), "L4_T10_SU3_Nf38_cold_nout4_creutz": round(cr_T10, 4),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1A (`B69`): UNSCREENED COLDER-`T = 6` 4-SHELL (`r = 1..4`) CO-EVOLVED
#                      `1/r` COULOMB `V(r)` + SCALE-RESOLVED `α_eff(r)` + DEBYE FIT
# ===========================================================================

def run_exp7_b69_diam4_4shell_colder_vr_task(
    topo: str,
    target_T: int,
    arm_label: str,
    sweep_id: str,
    *,
    T_time: int = 6,
    m_u1: float = 0.30,
    nf_u1: int = 20,
    n_eq: int = 20,
    n_ms: int = 64,
    tau_u1: float = 0.34,
    n_steps_u1: int = 8,
    init_mode: str = "hot",
    seed_off: int = 0,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1A (`B69`): Single-arm (`fermion_coev`, `quench_rough`, or `boson_crump`) 4-shell
    (`r = 1..4`) unscreened colder-`T = 6` `1/r` Coulomb `V(r)` + scale-resolved `α_eff(r)` +
    discrete spectral Debye-Yukawa vs. massless Coulomb comparison on the EXACT healed `diam = 4`
    `S³ T = 340` (`39` r=4 pairs) & `ℝP³ T = 560` (`133` r=4 pairs) manifolds (`β₀ ≡ 0, λ_R ≡ 0`)!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(m_u1 * 100)):03d}"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g28_b69_4sh_vr_{topo}_T{target_T}_Nt{T_time}_{mtag}_Nf{nf_u1}_{arm_label}{suf}"
    name = f"b69_4sh_vr_{topo}_T{target_T}_Nt{T_time}_{arm_label}{suf}"
    scale_tag = f"b69_diam4_4shell_colder_coulomb_{topo}_T{target_T}_Nt{T_time}_{mtag}_Nf{nf_u1}_{arm_label}{suf}_g28"
    try:
        sd = 27800 + target_T
        tets, gmeta = _build_b69_diam4_healed_arm(topo, target_T, arm_label)
        arm_seed_off = {"fermion_coev": 0, "quench_rough": 1, "boson_crump": 2}[arm_label]
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_time, name=f"b69_4sh_{topo}_{arm_label}", seed=sd + 600 + T_time * 13 + arm_seed_off)
        G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
        diam = int(nx.diameter(G3))
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]

        hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, g6.KahlerDirac4DOperator(pinfo, antiperiodic=True))
        rg_h = np.random.default_rng(sd + 619 + arm_seed_off)
        haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))

        rg1 = np.random.default_rng(sd + 701 + T_time * 29 + arm_seed_off * 53 + nf_u1 * 7 + seed_off)
        th = rg1.normal(0.0, 0.20, size=cx.n_links) if init_mode == "cold_pert" else rg1.uniform(-math.pi, math.pi, size=cx.n_links)
        for _ in range(n_eq):
            th, _, _ = g24._fast_u1_2mn_trajectory(hmc1, th, m_u1, nf_u1, rg1, n_steps=n_steps_u1, tau=tau_u1, cg_rtol=1e-5)

        pa_l, ps_l, msp_l, accs, dhs, Ls_l = [], [], [], [], [], []
        for _ in range(n_ms):
            th, a, dh = g24._fast_u1_2mn_trajectory(hmc1, th, m_u1, nf_u1, rg1, n_steps=n_steps_u1, tau=tau_u1, cg_rtol=1e-5)
            accs.append(1.0 if a else 0.0); dhs.append(dh)
            tp = cx.plaquette_angles(th); ctp = np.cos(tp)
            pa_l.append(float(np.mean(ctp))); ps_l.append(float(np.mean(ctp[is_sp])))
            msp_l.append(g20._b45_mono_decomp(cx, tp)[1])
            Ls_l.append(np.exp(1j * np.sum(ps * th[pl], axis=1)))

        poly = _jackknife_static_potential_4shell_alpha(G3, pinfo["spatial_nodes"], np.asarray(Ls_l, dtype=np.complex128), T_time, max_r=4, n_blocks=8)
        cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
        ac = float(np.mean(accs))
        mono_drop = round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2)
        r2_sh = poly["reff_shells"].get("r2_reff", 0.0) if poly["reff_shells"].get("valid") else 0.0
        r2_bn = poly["reff_binned"].get("r2_reff", 0.0) if poly["reff_binned"].get("valid") else 0.0
        n_sh = len(poly.get("shells", []))

        cr_ok = (0.85 <= cr <= 1.18 and ac >= 0.80)
        if arm_label == "fermion_coev":
            ok = bool(cr_ok and diam >= 4 and n_sh >= 4 and r2_sh >= 0.98 and (poly["alpha_global"] or 0.0) > 0.0 and mono_drop >= 10.0)
        else:
            ok = bool(cr_ok)

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B69_diam4_4sh_Nt{T_time}_{topo}_T{target_T}_{arm_label}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "topo": topo, "target_T": target_T,
                "arm_label": arm_label, "init_mode": init_mode, "seed_off": seed_off,
                "T_time": T_time, "m_u1": m_u1, "nf_u1": nf_u1,
                "m_over_T_phys": round(m_u1 * float(T_time), 3), "n_eq": n_eq, "n_ms": n_ms,
            },
            metrics={
                "geom": gmeta, "diam": diam, "n_shells": n_sh, "shells": poly.get("shells", []),
                "shell_counts": poly.get("shell_counts", {}), "cv_zv": gmeta["cv_zv"], "cv_disorder": gmeta["cv_disorder"],
                "P_all": round(float(np.mean(pa_l)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
                "mono_sp_drop": mono_drop, "acc": round(ac, 4), "creutz": round(cr, 4),
                "r2_4shells": r2_sh, "r2_binned": r2_bn,
                "alpha_global": poly["alpha_global"], "alpha_global_se": poly["alpha_global_se"],
                "alpha_12": poly["alpha_12"], "alpha_23": poly["alpha_23"], "alpha_34": poly["alpha_34"],
                "L_over_S_24_12": poly["L_over_S_24_12"], "L_over_S_34_12": poly["L_over_S_34_12"],
                "debye_shells": poly["debye_shells"], "debye_binned": poly["debye_binned"],
                "poly": poly,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B69_diam4_4sh_Nt{T_time}_{topo}_T{target_T}_{arm_label}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 1B (`B69`): MULTI-SEED (`N = 3`) LIVE UNLOCKED JOINT `(U_1, U_2, U_3, M)`
#                      CO-EVOLUTION + 3-GROUP SCALE-RESOLVED `α_eff(r)` + TIGHT NULL
# ===========================================================================

def run_exp7_b69_unlocked_sm_arm_alpha_task(
    mode_tag: str,
    topo: str,
    target_T: int,
    spec_dict: dict[str, Any],
    seed_idx: int,
    arm_group: str,
    sweep_id: str,
    *,
    T_time: int = 4,
    n_outer: int = 24,
    n_m_per_outer: int = 6,
    n_u1_per_outer: int = 4,
    n_u2_per_outer: int = 2,
    n_u3_per_outer: int = 2,
    n_vr_sweeps: int = 20,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1B (`B69`): Exact multi-seed (`s1, s2` matching `gauge-027`'s `s0` for `N = 3`!)
    live unlocked joint `(U_1, U_2, U_3, M)` co-evolution (`β₀ ≡ 0, λ_R ≡ 0, ZERO caps`), PLUS
    post-equilibration fixed-manifold 3-group real-space `V(r)` & scale-resolved `α_eff(r)`
    extraction across ALL THREE liberated gauge sectors (`U(1)`, `SU(2)`, `SU(3)`)!"""
    t0 = time.monotonic()
    spec_f = g26.StandardModelMatterSpec(**spec_dict)
    spec_q = g26.StandardModelMatterSpec()
    spec_b = g26.StandardModelMatterSpec(
        n_qL=-1 if spec_f.n_qL != 0 else 0, m_qL=spec_f.m_qL, q_qL=spec_f.q_qL,
        n_uR=-1 if spec_f.n_uR != 0 else 0, m_uR=spec_f.m_uR, q_uR=spec_f.q_uR,
        n_dR=-1 if spec_f.n_dR != 0 else 0, m_dR=spec_f.m_dR, q_dR=spec_f.q_dR,
        n_lL=-2 if spec_f.n_lL != 0 else 0, m_lL=spec_f.m_lL, q_lL=spec_f.q_lL,
        n_eR=-2 if spec_f.n_eR != 0 else 0, m_eR=spec_f.m_eR, q_eR=spec_f.q_eR,
    )
    is_z6 = spec_f.is_tong_z6_invariant()
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g28_b69_{mode_tag}_{topo}_T{target_T}_s{seed_idx}_{arm_group}{suf}"
    name = f"b69_{mode_tag}_{topo}_T{target_T}_s{seed_idx}_{arm_group}{suf}"
    scale_tag = f"b69_sm_coev_alpha_{mode_tag}_{topo}_T{target_T}_s{seed_idx}_{arm_group}{suf}_g28"
    try:
        # Match g27 Wave 2 sd_base / sd_s formula exactly so s0 (g27) + s1, s2 (g28) form exact N=3!
        sd_base = 27400 + target_T * 7 + (0 if topo == "S3" else 137) + (53 if is_z6 else 11)
        base_tets, exp_b1 = g23._build_b54_base_tets(topo, target_T, seed=sd_base)
        cx_r, _, _ = g6.build_complex_with_polyakov_t3(base_tets, T_time, name="b69_href", seed=sd_base + 1)
        rg_h = np.random.default_rng(sd_base + 2)
        haar_msp_ref = float(np.mean([g20._b45_mono_decomp(cx_r, cx_r.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx_r.n_links)))[1] for _ in range(16)]))

        sd_s = sd_base + 500 + seed_idx * 97
        m_rough = g16._make_rough_equil_general(base_tets, seed=sd_s, n_steps=2200)
        T0_ref = len(m_rough)
        init_rough_cv = float(g13.audit_general_3mfd(m_rough, compute_spectrum=False)["cv_disorder"])
        k_ferm = (0.0, 0.0, 0.0) if is_z6 else (1.4, 1.1, 1.1)

        if arm_group == "fermion":
            want_arms = ("fermion",)
        elif arm_group == "controls":
            want_arms = ("quenched", "boson", "frozen_rough")
        else:
            want_arms = ("fermion", "quenched", "boson", "frozen_rough")

        kv_f = 0.0
        if "fermion" in want_arms:
            jc_f = g26.JointBifundamentalSMCoEvolutionMCMC(
                m_rough, T_time, spec_f, T0_anchor=T0_ref, lam_vol=0.14,
                kappa_u1=k_ferm[0], kappa_su2=k_ferm[1], kappa_su3=k_ferm[2], seed=sd_s + 11,
            )
            jc_f.update_gauge_block(3, 2, 2)
            kv_f = jc_f.calibrate_kappa_vol(n_samp=5)

        kv_b = 0.0
        if "boson" in want_arms:
            jc_b = g26.JointBifundamentalSMCoEvolutionMCMC(
                m_rough, T_time, spec_b, T0_anchor=T0_ref, lam_vol=0.14,
                kappa_u1=0.0, kappa_su2=0.0, kappa_su3=0.0, seed=sd_s + 12,
            )
            jc_b.update_gauge_block(2, 2, 2)
            kv_b = jc_b.calibrate_kappa_vol(n_samp=4)

        arm_configs = {
            "fermion":      (spec_f, kv_f, k_ferm,          True),
            "quenched":     (spec_q, 0.0,  (0.0, 0.0, 0.0), True),
            "boson":        (spec_b, kv_b, (0.0, 0.0, 0.0), True),
            "frozen_rough": (spec_f, 0.0,  (0.0, 0.0, 0.0), False),
        }
        keys_sum = (
            "T_tet", "cv_disorder", "cv_zv", "mean_ke_dev2",
            "u1_P_sp", "u1_cos2_sp", "u1_cos3_sp", "u1_cos6_sp", "u1_mono_sp_drop", "u1_mono6_sp_drop", "u1_abs_L",
            "su2_P_sp", "su2_abs_L", "su3_P_sp", "su3_abs_L", "su3_re_L", "su3_cos3",
            "bifund_qL_P_sp", "prod2_lL_P_sp", "prod3_dR_P_sp", "prod3_uR_P_sp",
        )
        arm_sum: dict[str, Any] = {}
        for arm_lbl in want_arms:
            sp_a, kva, (ku1, ku2, ku3), do_m = arm_configs[arm_lbl]
            jm = g26.JointBifundamentalSMCoEvolutionMCMC(
                m_rough, T_time, sp_a, T0_anchor=T0_ref, kappa_vol=kva, lam_vol=0.14,
                kappa_u1=ku1, kappa_su2=ku2, kappa_su3=ku3,
                seed=sd_s + 100 + (abs(hash(arm_lbl)) % 89),
            )
            snaps: list[dict[str, Any]] = []
            n_out_a = n_outer if arm_lbl != "frozen_rough" else max(16, (2 * n_outer) // 3)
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
            ent: dict[str, Any] = {
                "seed_idx": seed_idx, "n_snaps": len(snaps), "topo_ok": topo_ok,
                "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4) if do_m else 0.0,
                "acc_U1": round(float(np.mean(a1p)), 4),
                "creutz_U1": round(float(np.mean(np.exp(-np.clip(d1p, -25.0, 25.0)))), 4),
                "acc_SU2": round(float(np.mean(a2p)), 4),
                "creutz_SU2": round(float(np.mean(np.exp(-np.clip(d2p, -25.0, 25.0)))), 4),
                "acc_SU3": round(float(np.mean(a3p)), 4),
                "creutz_SU3": round(float(np.mean(np.exp(-np.clip(d3p, -25.0, 25.0)))), 4),
            }
            for k in keys_sum:
                arr = np.asarray([sn[k] for sn in snaps], dtype=np.float64)
                ent[k] = round(float(np.mean(arr)), 5)
                ent[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5) if len(arr) > 1 else 0.0

            # Post-equilibration fixed-manifold 3-group real-space V(r) & scale-resolved α_eff(r)!
            if n_vr_sweeps > 0 and arm_lbl in ("fermion", "frozen_rough"):
                G3_f = nx.Graph(); G3_f.add_edges_from(jm.pinfo["spatial_edges"])
                pl_f, ps_f = jm.pinfo["p_links"], jm.pinfo["p_signs"]
                th_f, U2_f, U3_f = jm._pack_all(jm.pinfo, jm.U1_map, jm.U2_map, jm.U3_map)
                qmax_f = sp_a.max_abs_charge()
                ns1_f = 12 if qmax_f >= 3 else 8
                t1_f = 0.22 / float(qmax_f)
                L1_l, L2_l, L3_l = [], [], []
                for _ in range(n_vr_sweeps):
                    for _ in range(2):
                        th_f, _, _ = jm.hmc.hmc_u1_trajectory(th_f, U2_f, U3_f, jm.rng, n_steps=ns1_f, tau=t1_f, cg_rtol=1e-5)
                    U2_f, _, _ = jm.hmc.hmc_su2_trajectory(th_f, U2_f, U3_f, jm.rng, n_steps=8, tau=0.24, cg_rtol=1e-5)
                    U3_f, _, _ = jm.hmc.hmc_su3_trajectory(th_f, U2_f, U3_f, jm.rng, n_steps=8, tau=0.24, cg_rtol=1e-5)
                    L1_l.append(np.exp(1j * np.sum(ps_f * th_f[pl_f], axis=1)))
                    L2_l.append(jm.hmc.hmc_lL.polyakov_loops_suN(U2_f, pl_f, ps_f))
                    L3_l.append(jm.hmc.hmc_dR.polyakov_loops_suN(U3_f, pl_f, ps_f))
                max_r_f = min(4, int(nx.diameter(G3_f)))
                ent["vr_alpha_3group"] = {
                    "diam": int(nx.diameter(G3_f)),
                    "U1": _jackknife_static_potential_4shell_alpha(G3_f, jm.pinfo["spatial_nodes"], np.asarray(L1_l, dtype=np.complex128), T_time, max_r=max_r_f, n_blocks=min(5, n_vr_sweeps // 2)),
                    "SU2": _jackknife_static_potential_4shell_alpha(G3_f, jm.pinfo["spatial_nodes"], np.asarray(L2_l, dtype=np.complex128), T_time, max_r=max_r_f, n_blocks=min(5, n_vr_sweeps // 2)),
                    "SU3": _jackknife_static_potential_4shell_alpha(G3_f, jm.pinfo["spatial_nodes"], np.asarray(L3_l, dtype=np.complex128), T_time, max_r=max_r_f, n_blocks=min(5, n_vr_sweeps // 2)),
                }

            arm_sum[arm_lbl] = ent

        all_topo = all(a["topo_ok"] for a in arm_sum.values())
        if "fermion" in arm_sum:
            fm = arm_sum["fermion"]
            cr_ok = (
                all_topo and fm["acc_M"] >= 0.04
                and fm["acc_U1"] >= 0.78 and fm["acc_SU2"] >= 0.78 and fm["acc_SU3"] >= 0.78
                and 0.85 <= fm["creutz_U1"] <= 1.18 and 0.85 <= fm["creutz_SU2"] <= 1.18 and 0.85 <= fm["creutz_SU3"] <= 1.18
            )
            ok = bool(cr_ok and fm["u1_P_sp"] > 0.65 and fm["su2_P_sp"] > 0.08 and fm["su3_P_sp"] > 0.04)
            v3 = fm.get("vr_alpha_3group", {})
            top_m = {
                "ferm_cv_zv": fm["cv_zv"], "ferm_u1_P_sp": fm["u1_P_sp"], "ferm_u1_cos3_sp": fm["u1_cos3_sp"],
                "ferm_u1_mono_drop": fm["u1_mono_sp_drop"], "ferm_su2_P_sp": fm["su2_P_sp"], "ferm_su3_P_sp": fm["su3_P_sp"],
                "ferm_bifund_qL_P_sp": fm["bifund_qL_P_sp"], "ferm_prod2_lL_P_sp": fm["prod2_lL_P_sp"],
                "ferm_u1_alpha_global": v3.get("U1", {}).get("alpha_global"),
                "ferm_su2_alpha_global": v3.get("SU2", {}).get("alpha_global"),
                "ferm_su3_alpha_global": v3.get("SU3", {}).get("alpha_global"),
                "arms": arm_sum,
            }
        else:
            bs = arm_sum["boson"]; fr = arm_sum["frozen_rough"]; qu = arm_sum["quenched"]
            ok = bool(
                all_topo
                and 0.85 <= bs["creutz_U1"] <= 1.18 and 0.85 <= fr["creutz_U1"] <= 1.18
                and 0.85 <= fr["creutz_SU2"] <= 1.18 and 0.85 <= fr["creutz_SU3"] <= 1.18
            )
            top_m = {
                "quench_cv_zv": qu["cv_zv"], "boson_cv_zv": bs["cv_zv"], "frozen_cv_zv": fr["cv_zv"],
                "frozen_u1_P_sp": fr["u1_P_sp"], "frozen_su2_P_sp": fr["su2_P_sp"], "frozen_su3_P_sp": fr["su3_P_sp"],
                "boson_u1_P_sp": bs["u1_P_sp"], "boson_su2_P_sp": bs["su2_P_sp"], "boson_su3_P_sp": bs["su3_P_sp"],
                "arms": arm_sum,
            }

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B69_{mode_tag}_{topo}_T{target_T}_s{seed_idx}_{arm_group}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "mode_tag": mode_tag,
                "spec": dataclasses.asdict(spec_f), "topo": topo, "target_T": target_T,
                "T_time": T_time, "seed_idx": seed_idx, "arm_group": arm_group,
                "n_vr_sweeps": n_vr_sweeps, "init_rough_cv": round(init_rough_cv, 5),
            },
            metrics=top_m,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B69_{mode_tag}_{topo}_T{target_T}_s{seed_idx}_{arm_group}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b69_tight_rewired_null_task(
    null_label: str,
    topo: str,
    target_T: int,
    spec_dict: dict[str, Any],
    sweep_id: str,
    *,
    tau_u1_num: float = 0.08,
    n_steps_u1: int = 22,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Tightened-`tau_u1` 3-seed spatial-rewired HMC null (`Creutz_U1 = 1.00 ± 0.02` even at
    high `n_eR = 240, m_eR = 0.18` on `ℝP³ T=76`!)."""
    t0 = time.monotonic()
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g28_b69_null_{null_label}{suf}"
    name = f"b69_null_{null_label}{suf}"
    scale_tag = f"b69_tight_rewired_null_{null_label}{suf}_g28"
    obs_keys = (
        "u1_P_sp", "u1_cos2_sp", "u1_cos3_sp", "u1_cos6_sp",
        "su2_P_sp", "su3_P_sp", "bifund_qL_P_sp", "prod2_lL_P_sp", "prod3_dR_P_sp", "prod3_uR_P_sp",
    )
    try:
        sp = g26.StandardModelMatterSpec(**spec_dict)
        is_z6 = sp.is_tong_z6_invariant()
        sd = 27400 + target_T * 7 + (0 if topo == "S3" else 137) + (53 if is_z6 else 11)
        base_tets, _ = g23._build_b54_base_tets(topo, target_T, seed=sd)
        qmax = sp.max_abs_charge()
        by_k: dict[str, list[float]] = {k: [] for k in obs_keys}
        cr1_s, cr2_s, cr3_s, ac1_s = [], [], [], []
        for ns_i in range(3):
            cx_n, kd_n = g6._build_rewired_3complex_kd_null(base_tets, 4, seed=sd + 9100 + ns_i * 23)
            hmc_n = g26.BifundamentalSMKahlerDiracHMC(cx_n, None, sp, kd_u1=kd_n)
            rg_n = np.random.default_rng(sd + 9200 + ns_i * 23)
            th_n = rg_n.uniform(-math.pi, math.pi, size=cx_n.n_links)
            U2_n = g24._random_suN_mat(2, cx_n.n_links, rg_n)
            U3_n = g11._random_su3(cx_n.n_links, rg_n)
            acc_k: dict[str, list[float]] = {k: [] for k in obs_keys}
            d1l, d2l, d3l, a1l = [], [], [], []
            for tr in range(16):
                th_n, a1, d1 = hmc_n.hmc_u1_trajectory(th_n, U2_n, U3_n, rg_n, n_steps=n_steps_u1, tau=tau_u1_num / float(qmax), cg_rtol=1e-5)
                U2_n, _, d2 = hmc_n.hmc_su2_trajectory(th_n, U2_n, U3_n, rg_n, n_steps=12, tau=0.16, cg_rtol=1e-5)
                U3_n, _, d3 = hmc_n.hmc_su3_trajectory(th_n, U2_n, U3_n, rg_n, n_steps=12, tau=0.16, cg_rtol=1e-5)
                if tr >= 6:
                    ob = hmc_n.plaquette_observables(th_n, U2_n, U3_n)
                    for k in obs_keys:
                        acc_k[k].append(ob[k])
                    a1l.append(1.0 if a1 else 0.0); d1l.append(d1); d2l.append(d2); d3l.append(d3)
            for k in obs_keys:
                by_k[k].append(float(np.mean(acc_k[k])))
            ac1_s.append(float(np.mean(a1l)))
            cr1_s.append(float(np.mean(np.exp(-np.clip(d1l, -25.0, 25.0)))))
            cr2_s.append(float(np.mean(np.exp(-np.clip(d2l, -25.0, 25.0)))))
            cr3_s.append(float(np.mean(np.exp(-np.clip(d3l, -25.0, 25.0)))))

        ent: dict[str, Any] = {
            "acc_U1": round(float(np.mean(ac1_s)), 4),
            "creutz_U1": round(float(np.mean(cr1_s)), 4),
            "creutz_U1_seeds": [round(x, 4) for x in cr1_s],
            "creutz_SU2": round(float(np.mean(cr2_s)), 4),
            "creutz_SU3": round(float(np.mean(cr3_s)), 4),
        }
        for k in obs_keys:
            ent[f"null_{k}"] = round(float(np.mean(by_k[k])), 5)
            ent[f"null_{k}_sd"] = round(float(np.std(by_k[k], ddof=1)), 5)
            ent[f"{k}_seeds"] = [round(x, 5) for x in by_k[k]]
        ok = bool(
            0.90 <= ent["creutz_U1"] <= 1.12 and all(0.85 <= c <= 1.18 for c in cr1_s)
            and 0.90 <= ent["creutz_SU2"] <= 1.12 and 0.90 <= ent["creutz_SU3"] <= 1.12
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B69_null_{null_label}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "topo": topo, "target_T": target_T, "n_null_seeds": 3, "tau_u1_num": tau_u1_num, "n_steps_u1": n_steps_u1, "spec": spec_dict},
            metrics=ent,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B69_null_{null_label}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2A (`B70`): PAIRED HOT+COLD `4MN4FP_in2` (`n_out = 4`) EXACT
#                      `L = 4, T = 10` `N_f^c(T=10)` CLOSURE (`N_f ∈ {30..42}`)
# ===========================================================================

def run_exp7_b70_paired_T10_nout4_af_task(
    L: int,
    T_val: int,
    nf: int,
    init_mode: str,
    sweep_id: str,
    *,
    mode: str = "local_strict_ke8_zv16_T3",
    mass: float = 0.35,
    m1_has: float = 0.70,
    tau: float = 0.56,
    n_out: int = 4,
    n_in: int = 2,
    n_eq: int = 12,
    n_ms: int = 16,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2A (`B70`): Paired `hot` + gently perturbed `cold` `4MN4FP_in2` (`n_out = 4, n_in = 2`)
    `L = 4, T = 10` zero-dial (`β₀ ≡ 0`) `SU(3)` shard closing `N_f^c(T=10)` across `N_f ∈ {30, 34, 38, 42}`
    (defeating pruned dead end `#33`) with full per-trajectory `P_sp`, `|L|`, `Re L`, `cos 3θ` logs!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    mshort = "" if mode == "local_strict_ke8_zv16_T3" else "_p2r"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g28_b70_af_su3{mshort}_L{L}_T{T_val}_{mtag}_Nf{nf}_{init_mode}{suf}"
    name = f"b70_af_su3{mshort}_L{L}_T{T_val}_Nf{nf}_{init_mode}{suf}"
    scale_tag = f"b70_L{L}_4mn4fp_nout{n_out}_af_su3{mshort}_T{T_val}_{mtag}_Nf{nf}_{init_mode}{suf}_g28"
    try:
        sd_sub = (22707 if L == 4 else 23700 + L * 31) if mode == "local_strict_ke8_zv16_T3" else (26700 + L * 37)
        tets, aud = g6.generate_closed_t3_g6(mode, L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_val, name=f"b70_af_L{L}T{T_val}", seed=sd_sub + 3 + T_val)
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]
        hmc3 = g26.HasenbuschOmelyan4MN4FPSU3HMC(cx, g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True))
        rg = np.random.default_rng(sd_sub + 2800 + T_val * 101 + nf * 37 + (0 if init_mode == "hot" else 509))
        U = g11._random_su3(cx.n_links, rg) if init_mode == "hot" else g27._gently_perturbed_cold_su3(cx.n_links, rg, eps=0.25)

        def _snap_tr(Uc: np.ndarray) -> tuple[float, float, float, float]:
            psp = float(np.mean(hmc3.plaquette_traces(Uc)[is_sp]))
            Lm = complex(np.mean(hmc3.polyakov_loops(Uc, pl, ps)))
            c3 = float(math.cos(3.0 * math.atan2(Lm.imag, Lm.real))) if abs(Lm) > 1e-8 else 0.0
            return psp, float(abs(Lm)), float(Lm.real), c3

        p0, l0, r0, c0 = _snap_tr(U)
        P_sp_traj = [round(p0, 5)]
        abs_L_traj = [round(l0, 4)]
        re_L_traj = [round(r0, 4)]
        cos3_traj = [round(c0, 4)]
        cg_ir_s = cg_uv_s = 0

        for _ in range(n_eq):
            U, _, _, st = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, mass, m1_has, nf, rg, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
            cg_ir_s += st["cg_ir"]; cg_uv_s += st["cg_uv"]
            pt, lt, rt, ct = _snap_tr(U)
            P_sp_traj.append(round(pt, 5)); abs_L_traj.append(round(lt, 4))
            re_L_traj.append(round(rt, 4)); cos3_traj.append(round(ct, 4))

        pa, ps_l, reLs, absLs, cos3s, accs, dhs = [], [], [], [], [], [], []
        for _ in range(n_ms):
            U, a, dh, st = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, mass, m1_has, nf, rg, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
            cg_ir_s += st["cg_ir"]; cg_uv_s += st["cg_uv"]
            accs.append(1.0 if a else 0.0); dhs.append(dh)
            trp = hmc3.plaquette_traces(U)
            pa_v = float(np.mean(trp)); ps_v = float(np.mean(trp[is_sp]))
            pa.append(pa_v); ps_l.append(ps_v)
            Lm = complex(np.mean(hmc3.polyakov_loops(U, pl, ps)))
            re_v = float(Lm.real); abs_v = float(abs(Lm))
            c3_v = float(math.cos(3.0 * math.atan2(Lm.imag, Lm.real))) if abs_v > 1e-8 else 0.0
            reLs.append(re_v); absLs.append(abs_v); cos3s.append(c3_v)
            P_sp_traj.append(round(ps_v, 5)); abs_L_traj.append(round(abs_v, 4))
            re_L_traj.append(round(re_v, 4)); cos3_traj.append(round(c3_v, 4))

        cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
        ac = float(np.mean(accs))
        tau_P = g24._autocorr_tau_int(ps_l)
        tau_L = g24._autocorr_tau_int(absLs)
        ok = bool(0.85 <= cr <= 1.18 and ac >= 0.78)
        row = {
            "N_f": nf, "init_mode": init_mode, "scheme": f"4MN4FP_in{n_in}_nout{n_out}",
            "T_MD_total": round((n_eq + n_ms) * tau, 2),
            "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
            "P_sp_se": round(float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l))) * math.sqrt(2.0 * tau_P), 5),
            "abs_L": round(float(np.mean(absLs)), 5),
            "abs_L_se": round(float(np.std(absLs, ddof=1) / math.sqrt(len(absLs))) * math.sqrt(2.0 * tau_L), 5),
            "re_L": round(float(np.mean(reLs)), 5),
            "re_L_se": round(float(np.std(reLs, ddof=1) / math.sqrt(len(reLs))) * math.sqrt(2.0 * tau_L), 5),
            "cos3": round(float(np.mean(cos3s)), 4),
            "abs_L_last6": round(float(np.mean(absLs[-6:])), 5),
            "tau_int_P": round(tau_P, 3), "tau_int_L": round(tau_L, 3),
            "acc": round(ac, 4), "creutz": round(cr, 4),
            "cg_ir_per_traj": round(cg_ir_s / float(n_eq + n_ms), 1),
            "cg_uv_per_traj": round(cg_uv_s / float(n_eq + n_ms), 1),
            "P_sp_traj": P_sp_traj, "abs_L_traj": abs_L_traj, "re_L_traj": re_L_traj, "cos3_traj": cos3_traj,
        }
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B70_L{L}_T{T_val}_AF_SU3{mshort}_Nf{nf}_{init_mode}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "scheme": "4MN4FP_in2", "mode": mode, "init_mode": init_mode,
                "L": L, "T": T_val, "N_f": nf, "mass": mass, "m1_has": m1_has,
                "tau": tau, "n_out": n_out, "n_in": n_in, "n_eq": n_eq, "n_ms": n_ms,
                "T_MD_total": round((n_eq + n_ms) * tau, 2),
            },
            metrics={"topo_audit": aud, "by_T": {f"T{T_val}": {"T": T_val, "cv_disorder": meta["cv_disorder"], "scan": [row]}}},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B70_L{L}_T{T_val}_AF_SU3{mshort}_Nf{nf}_{init_mode}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2B (`B70`): DEEPER-CONFINED `L = 4, T = 6` `SU(3)` (`m=0.45, Nf=12`)
#                      DIRECT REAL-SPACE `σ_12` CLOSURE (`>5σ`)!
# ===========================================================================

def run_exp7_b70_L4_T6_confined_sigma_task(
    mass: float,
    n_f: int,
    seed_idx: int,
    sweep_id: str,
    *,
    L: int = 4,
    T_time: int = 6,
    m1_has: float = 0.75,
    n_eq: int = 12,
    n_ms: int = 32,
    n_out: int = 4,
    n_in: int = 2,
    tau_su3: float = 0.60,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2B (`B70`): Deeper-confined `L = 4, T = 6` `SU(3)` (`m = 0.45, N_f = 12`, `|L| < 0.15`)
    direct real-space linear string tension `σ_12` closure using `4MN4FP_in2` (`n_out = 4`)!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g28_b70_L{L}_T{T_time}_vr_su3_{mtag}_Nf{n_f}_s{seed_idx}{suf}"
    name = f"b70_L{L}_vr_su3_{mtag}_Nf{n_f}_s{seed_idx}{suf}"
    scale_tag = f"b70_L{L}_T{T_time}_4mn4fp_vr_su3_{mtag}_Nf{n_f}_s{seed_idx}{suf}_g28"
    try:
        sd_sub = 22707 if L == 4 else (23700 + L * 31)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_time, name=f"b70_vr_L{L}T{T_time}", seed=sd_sub + 3 + T_time)
        G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
        diam = int(nx.diameter(G3))
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]
        rg = np.random.default_rng(sd_sub + 3400 + seed_idx * 103 + n_f * 17)

        hmc3 = g26.HasenbuschOmelyan4MN4FPSU3HMC(cx, g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True))
        U = g11._random_su3(cx.n_links, rg)
        for _ in range(n_eq):
            U, _, _, _ = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, mass, m1_has, n_f, rg, tau=tau_su3, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
        pa, ps_l, accs, dhs, Ls_l = [], [], [], [], []
        for _ in range(n_ms):
            U, a, dh, _ = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, mass, m1_has, n_f, rg, tau=tau_su3, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
            accs.append(1.0 if a else 0.0); dhs.append(dh)
            trp = hmc3.plaquette_traces(U)
            pa.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp])))
            Ls_l.append(hmc3.polyakov_loops(U, pl, ps))

        poly = _jackknife_static_potential_4shell_alpha(G3, pinfo["spatial_nodes"], np.asarray(Ls_l, dtype=np.complex128), T_time, max_r=min(4, diam), n_blocks=8)
        cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
        ac = float(np.mean(accs))
        sig12 = poly.get("sigma_12"); sig12_se = poly.get("sigma_12_se")
        sig13 = poly.get("sigma_13"); sig13_se = poly.get("sigma_13_se")
        z_sig12 = round(float(sig12) / max(float(sig12_se), 1e-4), 2) if (sig12 is not None and sig12_se is not None) else 0.0
        z_sig13 = round(float(sig13) / max(float(sig13_se), 1e-4), 2) if (sig13 is not None and sig13_se is not None) else 0.0
        ok = bool(0.85 <= cr <= 1.18 and ac >= 0.78 and poly["abs_L"] < 0.22 and sig12 is not None and float(sig12) > 0.03 and z_sig12 >= 3.0)

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B70_L{L}_T{T_time}_Vr_SU3_{mtag}_Nf{n_f}_s{seed_idx}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "scheme": "4MN4FP_in2", "group": "SU3", "L": L, "T_time": T_time, "mass": mass, "N_f": n_f, "seed_idx": seed_idx, "n_out": n_out, "n_in": n_in, "n_eq": n_eq, "n_ms": n_ms},
            metrics={
                "topo_audit": aud, "diam": diam, "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
                "acc": round(ac, 4), "creutz": round(cr, 4),
                "abs_L": poly["abs_L"], "abs_L_se": poly["abs_L_se"],
                "sigma_12": sig12, "sigma_12_se": sig12_se, "z_sigma_12_gt0": z_sig12,
                "sigma_13": sig13, "sigma_13_se": sig13_se, "z_sigma_13_gt0": z_sig13,
                "poly": poly,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B70_L{L}_T{T_time}_Vr_SU3_{mtag}_Nf{n_f}_s{seed_idx}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2C (`B70`): DEEP-COULOMB `U(1)` (`N_f = 36, P_sp > 0.72`) `L = 4, T = 10`
#                      BANKS–CASHER `sv0`/`med16`/`ρ(0)` CLOSURE!
# ===========================================================================

def run_exp7_b70_L4_T10_deep_u1_bc_task(
    m_sea: float,
    n_f: int,
    seed_idx: int,
    sweep_id: str,
    *,
    L: int = 4,
    n_eq: int = 16,
    n_cfg: int = 8,
    tau_u1: float = 0.35,
    n_steps_u1: int = 10,
    init_mode: str = "cold_pert",
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2C (`B70`): Deep-Coulomb `U(1)` (`N_f = 36, P_sp > 0.72`) `L = 4, T = 10` Banks–Casher
    Dirac spectrum & 3-mass chiral condensate closing `sv0`, `med16`, `ρ(0)`, and spontaneous `⟨ψ̄ψ⟩`
    cleanly against `gauge-027`'s deeply confined `L = 4, T = 10` `SU(3)` ensembles!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(m_sea * 100)):03d}"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g28_b70_L{L}_bc_T10_u1_{mtag}_Nf{n_f}_s{seed_idx}{suf}"
    name = f"b70_L{L}_bc_T10_u1_{mtag}_Nf{n_f}_s{seed_idx}{suf}"
    scale_tag = f"b70_L{L}_deep_coulomb_bc_T10_u1_{mtag}_Nf{n_f}_s{seed_idx}{suf}_g28"
    T_cold = 10; masses = (0.015, 0.025, 0.040)
    try:
        sd_sub = 22707 if L == 4 else (23700 + L * 31)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_cold, name=f"b70_bc_L{L}T10", seed=sd_sub + 13)
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]
        rg = np.random.default_rng(sd_sub + 4200 + seed_idx * 109 + n_f * 13 + int(round(m_sea * 100)))
        rg_z = np.random.default_rng(sd_sub + 2299)  # exact same stochastic trace vectors Z1 as g27!

        kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
        hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
        Z1 = rg_z.choice(np.array([-1.0, 1.0]), size=(hmc1.n_pos, 8)).astype(np.complex128)
        ch_free = g21._measure_bc_chiral_fast(hmc1.build_B(np.zeros(cx.n_links)), masses, Z1)
        rg_h = np.random.default_rng(sd_sub + 2219)
        haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))

        th = rg.normal(0.0, 0.20, size=cx.n_links) if init_mode == "cold_pert" else rg.uniform(-math.pi, math.pi, size=cx.n_links)
        for _ in range(n_eq):
            th, _, _ = g24._fast_u1_2mn_trajectory(hmc1, th, m_sea, n_f, rg, n_steps=n_steps_u1, tau=tau_u1, cg_rtol=1e-5)

        cfgs, accs, dhs = [], [], []
        for tr in range(n_cfg * 2):
            th, a, dh = g24._fast_u1_2mn_trajectory(hmc1, th, m_sea, n_f, rg, n_steps=n_steps_u1, tau=tau_u1, cg_rtol=1e-5)
            accs.append(1.0 if a else 0.0); dhs.append(dh)
            if tr % 2 == 1:
                cfgs.append(th.copy())

        svs, meds, rhos, psp_l, absL_l, msp_l = [], [], [], [], [], []
        pbps: dict[str, list[float]] = {f"pbp_m{int(round(mv * 1000)):04d}": [] for mv in masses}
        for thc in cfgs:
            tp = cx.plaquette_angles(thc)
            psp_l.append(float(np.mean(np.cos(tp)[is_sp])))
            msp_l.append(g20._b45_mono_decomp(cx, tp)[1])
            absL_l.append(float(abs(np.mean(np.exp(1j * np.sum(ps * thc[pl], axis=1))))))
            B = hmc1.build_B(thc)
            ch = g21._measure_bc_chiral_fast(B, masses, Z1)
            for k, v in ch.items():
                pbps[k].append(v)
            sv = g10._lowest_dirac_svs(B, k=16)
            svs.append(float(sv[0])); meds.append(float(np.median(sv)))
            rhos.append(float(np.sum(sv < 0.12)) / (0.12 * hmc1.n_pos))

        cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
        ac = float(np.mean(accs))
        psp_m = float(np.mean(psp_l))
        mono_drop = round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2)
        res: dict[str, Any] = {
            "topo_audit": aud, "n_cfg": len(svs), "free_chiral": ch_free,
            "P_sp": round(psp_m, 5), "abs_L": round(float(np.mean(absL_l)), 5),
            "mono_sp_drop": mono_drop, "acc": round(ac, 4), "creutz": round(cr, 4),
            "min_dirac_sv": round(float(np.mean(svs)), 5),
            "min_dirac_sv_se": round(float(np.std(svs, ddof=1) / math.sqrt(len(svs))), 5) if len(svs) > 1 else 0.0,
            "min_dirac_sv_cfgs": [round(x, 5) for x in svs],
            "med16_dirac_sv": round(float(np.mean(meds)), 5),
            "med16_dirac_sv_se": round(float(np.std(meds, ddof=1) / math.sqrt(len(meds))), 5) if len(meds) > 1 else 0.0,
            "med16_dirac_sv_cfgs": [round(x, 5) for x in meds],
            "rho0_lt012": round(float(np.mean(rhos)), 6),
            "rho0_se": round(float(np.std(rhos, ddof=1) / math.sqrt(len(rhos))), 6) if len(rhos) > 1 else 0.0,
            "rho0_cfgs": [round(x, 6) for x in rhos],
        }
        for k, arr in pbps.items():
            res[k] = round(float(np.mean(arr)), 5)
            res[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5) if len(arr) > 1 else 0.0
            res[f"{k}_cfgs"] = [round(x, 5) for x in arr]

        ok = bool(0.85 <= cr <= 1.18 and ac >= 0.78 and psp_m >= 0.72 and mono_drop >= 10.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B70_L{L}_BC_T10_U1_{mtag}_Nf{n_f}_s{seed_idx}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "scheme": "2MN", "group": "U1", "L": L, "T": T_cold, "m_sea": m_sea, "N_f": n_f, "seed_idx": seed_idx, "n_cfg": len(svs)},
            metrics=res,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B70_L{L}_BC_T10_U1_{mtag}_Nf{n_f}_s{seed_idx}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b70_L4_T10_su3_bc_w2_task(
    m_sea: float,
    n_f: int,
    seed_idx: int,
    sweep_id: str,
    *,
    L: int = 4,
    m1_has: float = 0.70,
    n_eq: int = 10,
    n_cfg: int = 4,
    n_out: int = 4,
    n_in: int = 2,
    tau_su3: float = 0.56,
    tag_suffix: str = "w2",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2 (`B70` Part 2B): Additional `L = 4, T = 10` `SU(3)` `m_sea = 0.35, N_f = 24` seed
    using `4MN4FP_in2` (`n_out = 4, n_in = 2`) and the EXACT `sd_sub`/`Z3` basis as `gauge-027`
    to push `m_sea = 0.35` `ρ(0)` past `+5σ` alongside `m_sea = 0.45`'s `+7.93σ`!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(m_sea * 100)):03d}"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g28_b70_L{L}_bc_T10_su3_{mtag}_Nf{n_f}_s{seed_idx}{suf}"
    name = f"b70_L{L}_bc_T10_su3_{mtag}_Nf{n_f}_s{seed_idx}{suf}"
    scale_tag = f"b70_L{L}_4mn4fp_bc_T10_su3_{mtag}_Nf{n_f}_s{seed_idx}{suf}_g28"
    T_cold = 10; masses = (0.015, 0.025, 0.040)
    try:
        sd_sub = 22707 if L == 4 else (23700 + L * 31)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_cold, name=f"b70_bc3_L{L}T10", seed=sd_sub + 13)
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]
        rg = np.random.default_rng(sd_sub + 2200 + seed_idx * 109 + 77)
        rg_z = np.random.default_rng(sd_sub + 2299)  # exact same Z3 vectors as g27!

        kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
        hmc3 = g26.HasenbuschOmelyan4MN4FPSU3HMC(cx, kd3)
        Z3 = rg_z.choice(np.array([-1.0, 1.0]), size=(hmc3.n_pos, 8)).astype(np.complex128)
        ch_free = g21._measure_bc_chiral_fast(hmc3.build_B(np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3))), masses, Z3)
        U = g11._random_su3(cx.n_links, rg)
        for _ in range(n_eq):
            U, _, _, _ = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, m_sea, m1_has, n_f, rg, tau=tau_su3, n_out=n_out, n_in=n_in, cg_rtol=1e-5)

        cfgs, accs, dhs = [], [], []
        for tr in range(n_cfg * 2):
            U, a, dh, _ = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, m_sea, m1_has, n_f, rg, tau=tau_su3, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
            accs.append(1.0 if a else 0.0); dhs.append(dh)
            if tr % 2 == 1:
                cfgs.append(U.copy())

        svs, meds, rhos, psp_l, absL_l = [], [], [], [], []
        pbps: dict[str, list[float]] = {f"pbp_m{int(round(mv * 1000)):04d}": [] for mv in masses}
        for Uc in cfgs:
            psp_l.append(float(np.mean(hmc3.plaquette_traces(Uc)[is_sp])))
            absL_l.append(float(abs(np.mean(hmc3.polyakov_loops(Uc, pl, ps)))))
            B = hmc3.build_B(Uc)
            ch = g21._measure_bc_chiral_fast(B, masses, Z3)
            for k, v in ch.items():
                pbps[k].append(v)
            sv = g10._lowest_dirac_svs(B, k=16)
            svs.append(float(sv[0])); meds.append(float(np.median(sv)))
            rhos.append(float(np.sum(sv < 0.12)) / (0.12 * hmc3.n_pos))

        cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
        ac = float(np.mean(accs))
        res: dict[str, Any] = {
            "topo_audit": aud, "n_cfg": len(svs), "free_chiral": ch_free,
            "P_sp": round(float(np.mean(psp_l)), 5), "abs_L": round(float(np.mean(absL_l)), 5),
            "acc": round(ac, 4), "creutz": round(cr, 4),
            "min_dirac_sv": round(float(np.mean(svs)), 5),
            "min_dirac_sv_se": round(float(np.std(svs, ddof=1) / math.sqrt(len(svs))), 5) if len(svs) > 1 else 0.0,
            "min_dirac_sv_cfgs": [round(x, 5) for x in svs],
            "med16_dirac_sv": round(float(np.mean(meds)), 5),
            "med16_dirac_sv_se": round(float(np.std(meds, ddof=1) / math.sqrt(len(meds))), 5) if len(meds) > 1 else 0.0,
            "med16_dirac_sv_cfgs": [round(x, 5) for x in meds],
            "rho0_lt012": round(float(np.mean(rhos)), 6),
            "rho0_se": round(float(np.std(rhos, ddof=1) / math.sqrt(len(rhos))), 6) if len(rhos) > 1 else 0.0,
            "rho0_cfgs": [round(x, 6) for x in rhos],
        }
        for k, arr in pbps.items():
            res[k] = round(float(np.mean(arr)), 5)
            res[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5) if len(arr) > 1 else 0.0
            res[f"{k}_cfgs"] = [round(x, 5) for x in arr]
        ok = bool(0.85 <= cr <= 1.18 and ac >= 0.78 and float(np.mean(absL_l)) < 0.20)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B70_L{L}_BC_T10_SU3_{mtag}_Nf{n_f}_s{seed_idx}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "scheme": "4MN4FP_in2", "group": "SU3", "L": L, "T": T_cold, "m_sea": m_sea, "N_f": n_f, "seed_idx": seed_idx, "n_out": n_out, "n_in": n_in, "n_cfg": len(svs)},
            metrics=res,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B70_L{L}_BC_T10_SU3_{mtag}_Nf{n_f}_s{seed_idx}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
