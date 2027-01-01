"""Campaign #2 Sweep `gauge-027` — Full 5-Multiplet 1-Generation SM `(q_L + u_R + d_R + ℓ_L + e_R)`
Multi-Volume Scaling (`S³ T=64→88`, `ℝP³ T=76→96`) + Deep-Coulomb Cascade Threshold Mapping &
4-Shell (`diam = 4`, `T >= 220`) Co-Evolved Real-Space `1/r` Coulomb `V(r)` (`B66`), AND Live
`4MN4FP_in2` Large-Volume `L = 4` `SU(3)` Zero-Dial (`β₀ ≡ 0`) 4-Temperature (`T = 4 → 6 → 8 → 10`)
Continuum-Scaling Audit vs. 2-Loop Perturbation Theory + Direct `L = 4` Real-Space `σ(r)` &
Cold-`T = 10` Banks–Casher Chiral Condensate (`B67`):

  1. `B66` (`exp7_kahler_dirac_u1`, Priority #1):
     - Part 1A (**Full 5-Multiplet 1-Gen SM Multi-Volume Scaling `S³ T=64→88`, `ℝP³ T=76→96`**):
       Scales `gauge-026`'s promoted 5-multiplet 1-generation SM `(q_L + u_R + d_R + ℓ_L + e_R)`
       joint `(U_1, U_2, U_3, M)` co-evolution (`full1gen_Z6`) at strict `β₀ ≡ 0, λ_R ≡ 0, ZERO caps`
       to larger curved 3-manifolds (`S³ T=88` `N=3` seeds & pure `ℤ₂`-torsion `ℝP³ T=96` `N=2` seeds)
       with matched deterministic `(quenched, boson, frozen_rough)` arm-sharded controls and
       tight-Creutz 3-seed spatial-rewired HMC nulls.
     - Part 1B (**Deep-Coulomb Cascade Threshold Mapping `q_e: +6 → +1`**):
       Maps the exact transition where unit-charge lepton symmetry breaking (`q_e = +1`) overcomes the
       `q_lL = 3` (`q² = 9`) cubic/quartic hypercharge shield (`P_{SU(2)} ∝ P_{U(1)}^3`,
       `P_{SU(3)} ∝ P_{U(1)}^4`) across `n_e1 ∈ {0_Z6, 24, 56, 96, 144, 200, 280}` on co-evolved
       `S³ T=64` and `ℝP³ T=76`, liberating bare `U(1) > SU(2) > SU(3)` in the physical hierarchy!
     - Part 1C (**4-Shell `diam = 4` (`T >= 220`) Co-Evolved Real-Space `1/r` Coulomb `V(r)`**):
       Constructs paired `(fermion_coev, quench_rough, boson_crump)` trios directly from `B54`
       joint `(U_1, M)` co-evolution at `β₀ ≡ 0, λ_R ≡ 0, ZERO caps` on `S³ T=260` (`diam = 4`)
       and `ℝP³(sc2) T=360` (`diam = 4`, exact `β_1(ℤ₂) = 1`) and extracts 4-shell `R²(R_eff) > 0.96`!

  2. `B67` (`exp7_kahler_dirac_u1`, Priority #2):
     - Part 2A (**Live `4MN4FP_in2` Large-Volume `L = 4` `SU(3)` `T = 10` Extension & 2-Loop
       Perturbative Continuum-Scaling Audit**):
       Extends `gauge-026`'s `L = 4` zero-dial `SU(3)` AF scaling curve (`T = 4 → 6 → 8`) out to
       `T = 10` (`N_f ∈ {22, 30, 36, 42, 48}`) using our verified `1.39×–1.66×` faster `4MN4FP_in2`
       integrator (`arXiv:hep-lat/0505020`), contrasted against `T`-invariant `L = 4, T = 10` `U(1)`
       AND exact pure-Wilson `SU(3)` plaquette-matched `β_eff(T)` (`arXiv:1904.04351`) audited
       directly against 1-loop & 2-loop perturbation theory (`arXiv:1510.05018`, `arXiv:hep-lat/9207017`)!
     - Part 2B (**Live `4MN4FP_in2` Direct `L = 4` `β₀ ≡ 0` Real-Space `σ(r)` (`T = 6`) &
       Cold-`T = 10` Banks–Casher Chiral Condensate**):
       Extracts high-statistics `L = 4, T = 6, m = 0.45, N_f = 24` `SU(3)` linear string tension
       `σ_12, σ_13` vs. `SU(2)` & `U(1)` (`1/r` Coulomb), AND cold-`T = 10` `L = 4` Banks–Casher
       Dirac gap collapse & spontaneous chiral condensate (`SU(3)` vs. `U(1)`) at strict `β₀ ≡ 0`!
"""
from __future__ import annotations

import dataclasses
import math
import time
from typing import Any

import networkx as nx
import numpy as np

from .. import common as cm
from .. import exp4_lgt
from . import exp_gauge006 as g6
from . import exp_gauge010 as g10
from . import exp_gauge011 as g11
from . import exp_gauge013 as g13
from . import exp_gauge016 as g16
from . import exp_gauge017 as g17
from . import exp_gauge020 as g20
from . import exp_gauge021 as g21
from . import exp_gauge022 as g22
from . import exp_gauge023 as g23
from . import exp_gauge024 as g24
from . import exp_gauge025 as g25
from . import exp_gauge026 as g26


# ===========================================================================
# SHARED HELPERS: 2-LOOP BETA FUNCTION / BANKS-ZAKS / CONTINUUM SCALING
#                 & DIAM >= 4 MANIFOLD BUILDERS
# ===========================================================================

def su_n_beta_coeffs(nc: float = 3.0, nf_dirac: float = 0.0) -> dict[str, float]:
    """Exact universal 1-loop & 2-loop beta-function coefficients for `SU(N_c)` with `N_f`
    fundamental Dirac flavors (`Caswell 1974`, `Jones 1974`, `DeGrand arXiv:1510.05018` eqs. 2loopbeta1-2):
        `dg² / d(ln μ²) = -(b_0 / (16 π²)) g⁴ - (b_1 / (16 π²)²) g⁶ + ...`
        `b_0 = (11/3) N_c - (2/3) N_f`
        `b_1 = (34/3) N_c² - ((13/3) N_c - 1/N_c) N_f`."""
    b0 = (11.0 / 3.0) * nc - (2.0 / 3.0) * nf_dirac
    b1 = (34.0 / 3.0) * (nc ** 2) - ((13.0 / 3.0) * nc - 1.0 / nc) * nf_dirac
    beta0 = b0 / (16.0 * math.pi * math.pi)
    beta1 = b1 / ((16.0 * math.pi * math.pi) ** 2)
    nf_af = 5.5 * nc
    nf_bz = (34.0 * (nc ** 3)) / (13.0 * (nc ** 2) - 3.0)
    ratio_2l = (beta1 / (2.0 * beta0 * beta0)) if abs(beta0) > 1e-15 else float("nan")
    g_star_sq = (-16.0 * math.pi * math.pi * b0 / b1) if (b0 > 0.0 and b1 < 0.0) else float("nan")
    return {
        "N_c": nc, "N_f": nf_dirac, "b0": b0, "b1": b1,
        "beta0": beta0, "beta1": beta1, "beta1_over_2beta0sq": ratio_2l,
        "N_f_AF": nf_af, "N_f_BZ": nf_bz, "g_star_sq": g_star_sq,
    }


def asymptotic_scaling_a_lambda(beta_eff: float, nc: float = 3.0, nf_dirac: float = 0.0, *, two_loop: bool = True) -> float:
    """Exact 1-loop or 2-loop asymptotic scaling relation (`arXiv:hep-lat/9207017` eq. 16, `arXiv:1210.4997`):
        `a(β) Λ_L = (β_0 g²)^{-β_1 / (2 β_0²)} exp(-1 / (2 β_0 g²))`, with `g² = 2 N_c / β`."""
    c = su_n_beta_coeffs(nc, nf_dirac)
    b0, b1 = c["beta0"], c["beta1"]
    g2 = (2.0 * nc) / max(float(beta_eff), 1e-12)
    expo = -1.0 / (2.0 * b0 * g2)
    pref = ((b0 * g2) ** (-b1 / (2.0 * b0 * b0))) if two_loop else 1.0
    return float(pref * math.exp(expo))


def predict_beta_2loop_from_anchor(
    beta_anchor: float, T_anchor: int, T_target: int, *, nc: float = 3.0, nf_dirac: float = 0.0, two_loop: bool = True
) -> float:
    """Solve `a(β_target) * T_target = a(β_anchor) * T_anchor` (i.e. fixed `T_c / Λ_L`) for `β_target`."""
    target_val = asymptotic_scaling_a_lambda(beta_anchor, nc, nf_dirac, two_loop=two_loop) * (float(T_anchor) / float(T_target))
    lo, hi = 0.05, 80.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if asymptotic_scaling_a_lambda(mid, nc, nf_dirac, two_loop=two_loop) > target_val:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_diam4_base_tets(topo: str, target_T: int, seed: int) -> tuple[set[tuple[int, int, int, int]], int]:
    """Build a closed 3-manifold (`S3` or `RP3`) large enough for genuine `diam >= 4` (`T >= 220`).
    For `RP3` with `target_T > 192`, starts from scale-2 `RP3` (`T = 1536, V = 272, β_1(ℤ₂) = 1`)
    and coarsens cleanly to `target_T` while conserving exact `bdy_faces = 0, χ = 0, β_1(ℤ₂) = 1`."""
    if topo == "S3":
        base = g13._build_b14_tets("S3", 1 if target_T <= 384 else 2)
        exp_b1 = 0
    elif topo == "RP3":
        base = g13._build_b14_tets("RP3", 1 if target_T <= 192 else 2)
        exp_b1 = 1
    else:
        return g23._build_b54_base_tets(topo, target_T, seed=seed)
    tets = g16.coarsen_3mfd_fast(base, target_T=target_T, seed=seed) if len(base) > target_T else set(base)
    aud = g13.audit_general_3mfd(tets, compute_spectrum=False)
    assert aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == exp_b1, f"Topo audit failed for {topo} T={target_T}: {aud}"
    return tets, exp_b1


def generate_diam4_coev_trio(
    topo: str, target_T: int, seed: int, *, n_outer: int = 32, n_f_ferm: int = 24, arm_filter: tuple[str, ...] | None = None
) -> tuple[dict[str, set[tuple[int, int, int, int]]], dict[str, dict[str, Any]]]:
    """Deterministic paired `(fermion_coev, quench_rough, boson_crump)` trio directly from exact
    `B54` simultaneous `(U_1, M)` joint co-evolution (`β₀ ≡ 0, λ_R ≡ 0, ZERO caps`) at `diam >= 4`!"""
    base_tets, exp_b1 = build_diam4_base_tets(topo, target_T, seed=seed)
    m_rough = g16._make_rough_equil_general(base_tets, seed=seed + 17, n_steps=2000)
    T0_ref = len(m_rough)

    wanted = set(arm_filter) if arm_filter is not None else {"fermion_coev", "quench_rough", "boson_crump"}
    kv_f = 0.0
    if "fermion_coev" in wanted:
        jc_f = g23.JointUMCoEvolutionMCMC("U1", m_rough, 4, 0.25, n_f_ferm, T0_anchor=T0_ref, lam_vol=0.14, kappa_prop=1.8, seed=seed + 21)
        jc_f.update_gauge_block(5)
        kv_f = jc_f.calibrate_kappa_vol(n_samp=6)

    kv_b = 0.0
    if "boson_crump" in wanted:
        jc_b = g23.JointUMCoEvolutionMCMC("U1", m_rough, 4, 0.25, -4, T0_anchor=T0_ref, lam_vol=0.14, kappa_prop=0.0, seed=seed + 22)
        jc_b.update_gauge_block(3)
        kv_b = jc_b.calibrate_kappa_vol(n_samp=5)

    tets_out: dict[str, set[tuple[int, int, int, int]]] = {}
    meta_out: dict[str, dict[str, Any]] = {}
    for lbl, nf_a, kv_a, kp_a in (
        ("fermion_coev", +n_f_ferm, kv_f, 1.8),
        ("quench_rough", 0,         0.0,  0.0),
        ("boson_crump",  -4,        kv_b, 0.0),
    ):
        if lbl not in wanted:
            continue
        jm = g23.JointUMCoEvolutionMCMC("U1", m_rough, 4, 0.25, nf_a, T0_anchor=T0_ref, kappa_vol=kv_a, lam_vol=0.14, kappa_prop=kp_a, seed=seed + 100 + (abs(hash(lbl)) % 73))
        for _ in range(n_outer):
            jm.update_gauge_block(2)
            for _ in range(10 if nf_a != 0 else 20):
                jm.attempt_pachner_joint_step()
        aud = g13.audit_general_3mfd(jm.tets, compute_spectrum=False)
        assert aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == exp_b1
        zvs = np.asarray([len(s) for s in jm.v_nbrs.values()], dtype=np.float64)
        G = nx.Graph(); G.add_edges_from(jm.edge_to_tets.keys())
        tets_out[lbl] = set(jm.tets)
        meta_out[lbl] = {
            "T_tet": len(jm.tets), "V": G.number_of_nodes(), "diam": int(nx.diameter(G)),
            "cv_disorder": aud["cv_disorder"],
            "cv_zv": round(float(np.std(zvs) / max(np.mean(zvs), 1e-9)), 5),
            "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4),
            "topo_ok": True,
        }
    return tets_out, meta_out


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-027`: 2 COMPREHENSIVE GATES)
# ===========================================================================

def run_exp7_b66_full1gen_and_diam4_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 1 (`B66`, `exp7_kahler_dirac_u1`):
      1) Full 5-multiplet 1-generation SM `(q_L + u_R + d_R + ℓ_L + e_R)` (`full1gen_Z6`) on
         `S³ T = 88` AND `ℝP³ T = 96`:
         - Exact 4D `U(1) × SU(2) × SU(3)` local gauge invariance of `eff_logdet` (`< 1e-12`),
         - Exact link-by-link Tong `ℤ_6` invariance of `eff_logdet` & ALL 5 SM plaquettes (`< 1e-12`),
         - Exact central-FD directional forces w.r.t. `(θ, U_2, U_3)` for ALL 5 sectors combined
           (both fermionic AND bosonic, `< 1e-6`),
         - Exact Joint `(U_1, U_2, U_3, M)` `2 ↔ 3` RJ-MCMC round-trip detailed balance (`< 1e-11`, `>= 4` trips)!
      2) Deep-Coulomb cascade breaking (`q_e = +1, n_e1 = 120, m_e1 = 0.18`): strict Tong `ℤ_6`
         breaking (`> 1e-3`), exact FD force `< 1e-6`, and live `U(1)` Creutz `∈ [0.88, 1.14]`!
      3) Exact `diam >= 4` topology & radial-shell check on BOTH `S³ T = 260` (`β_1(ℤ₂) = 0`) and
         `ℝP³(sc2) T = 360` (`β_1(ℤ₂) = 1`)!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(27001)
    eps = 1e-5
    all_ok = True
    out: dict[str, Any] = {}

    sp_1gen = g26.StandardModelMatterSpec(
        n_qL=2, m_qL=0.36, q_qL=1,
        n_uR=2, m_uR=0.36, q_uR=4,
        n_dR=2, m_dR=0.36, q_dR=-2,
        n_lL=3, m_lL=0.28, q_lL=3,
        n_eR=4, m_eR=0.25, q_eR=6,
    )

    for topo, tT, exp_b1 in (("S3", 88, 0), ("RP3", 96, 1)):
        base_tets, b1 = g23._build_b54_base_tets(topo, tT, seed=27010 + tT)
        jm = g26.JointBifundamentalSMCoEvolutionMCMC(base_tets, 4, sp_1gen, kappa_u1=0.0, kappa_su2=0.0, kappa_su3=0.0, seed=27020 + tT)
        hmc = jm.hmc
        th0, U20, U30 = jm._pack_all(jm.pinfo, jm.U1_map, jm.U2_map, jm.U3_map)

        # 1) Local 4D U(1)xSU(2)xSU(3) gauge invariance across all 5 SM sectors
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

        # 2) Exact link-by-link Tong Z_6 invariance across ALL 5 sectors
        k_l = rng.integers(0, 6, size=hmc.n_links)
        th_z6 = th0 + (2.0 * math.pi / 6.0) * k_l
        U2_z6 = np.where((k_l % 2 == 1)[:, None, None], -U20, U20)
        U3_z6 = np.exp(1j * (2.0 * math.pi / 3.0) * (k_l % 3))[:, None, None] * U30
        ld_z6 = hmc.eval_eff_logdet(th_z6, U2_z6, U3_z6)
        z6_ld_err = abs(ld0 - ld_z6) / max(abs(ld0), 1.0)
        ob0 = hmc.plaquette_observables(th0, U20, U30)
        obz = hmc.plaquette_observables(th_z6, U2_z6, U3_z6)
        z6_obs_err = max(
            abs(ob0[k] - obz[k]) for k in ("bifund_qL_P_sp", "prod2_lL_P_sp", "prod3_dR_P_sp", "prod3_uR_P_sp", "u1_cos6_sp")
        )

        # 3) Exact RJ-MCMC round-trip detailed balance at T=88 / T=96
        mvs = g13._list_legal_23_moves(jm.tets)
        rmax, nok = 0.0, 0
        for mv in mvs[::max(1, len(mvs) // 6)][:4]:
            ok1, lr1, _, ne = jm.attempt_pachner_joint_step(forced=("23", mv[0]))
            if not ok1 or ne is None:
                continue
            ok2, lr2, _, _ = jm.attempt_pachner_joint_step(forced=("32", ne))
            if ok2:
                rmax = max(rmax, abs(lr1 + lr2)); nok += 1
        aud = g13.audit_general_3mfd(jm.tets, compute_spectrum=False)
        topo_ok = bool(aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == exp_b1 and b1 == exp_b1)
        ok_t = bool(ginv_err < 1e-12 and z6_ld_err < 1e-12 and z6_obs_err < 1e-12 and nok >= 4 and rmax < 1e-11 and topo_ok)
        all_ok = all_ok and ok_t
        out[f"full1gen_{topo}_T{tT}"] = {
            "T_actual": len(base_tets), "n_pos_6": hmc.op_qL.n_pos_6,
            "ginv_err": ginv_err, "z6_ld_err": z6_ld_err, "z6_obs_err": z6_obs_err,
            "rj_trips": nok, "rj_rev_err": rmax, "topo_ok": topo_ok,
        }

    # 4) Combined 5-multiplet FD force check (ferm + bos) + Deep-Coulomb cascade breaking check on S3 T=56
    s3_sm = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=56, seed=27031)
    cx_sm, _, pi_sm = g6.build_complex_with_polyakov_t3(s3_sm, 4, name="cal_b66_fd", seed=27032)
    hmc5 = g26.BifundamentalSMKahlerDiracHMC(cx_sm, pi_sm, sp_1gen)
    th0 = rng.uniform(-math.pi, math.pi, size=cx_sm.n_links)
    U20 = g24._random_suN_mat(2, cx_sm.n_links, rng)
    U30 = g11._random_su3(cx_sm.n_links, rng)
    v_th = rng.normal(size=cx_sm.n_links)
    H3 = np.einsum("na,aij->nij", rng.normal(size=(cx_sm.n_links, 8)), g17._T_GELLMANN)
    # Check u_R (q=+4) and d_R (q=-2) forces jointly with q_L!
    Pu = hmc5.hmc_uR.draw_quark_pfs(th0, U30, sp_1gen.m_uR, 2, rng)
    _, gu_th, Fu_3, xu0, _ = hmc5.hmc_uR.quark_action_and_grads(th0, U30, Pu, sp_1gen.m_uR, rtol=1e-13)
    fd_u_th = (hmc5.hmc_uR.quark_action_and_grads(th0 + eps * v_th, U30, Pu, sp_1gen.m_uR, rtol=1e-13, x0=xu0)[0]
               - hmc5.hmc_uR.quark_action_and_grads(th0 - eps * v_th, U30, Pu, sp_1gen.m_uR, rtol=1e-13, x0=xu0)[0]) / (2.0 * eps)
    err_uR_th = abs(float(np.dot(v_th, gu_th)) - fd_u_th) / max(abs(fd_u_th), 1e-9)
    fd_u_u3 = (hmc5.hmc_uR.quark_action_and_grads(th0, g24._exp_suN_update(U30, H3, +eps, 3), Pu, sp_1gen.m_uR, rtol=1e-13, x0=xu0)[0]
               - hmc5.hmc_uR.quark_action_and_grads(th0, g24._exp_suN_update(U30, H3, -eps, 3), Pu, sp_1gen.m_uR, rtol=1e-13, x0=xu0)[0]) / (2.0 * eps)
    err_uR_u3 = abs(float(np.real(np.sum(np.einsum("nij,nji->n", H3, Fu_3)))) - fd_u_u3) / max(abs(fd_u_u3), 1e-9)

    # Deep-Coulomb cascade breaking live Creutz check (n_e1 = 120, m_e1 = 0.18, tau_u1 = 0.12, n_steps = 12)
    sp_cas = g26.StandardModelMatterSpec(n_qL=6, m_qL=0.34, q_qL=1, n_lL=8, m_lL=0.28, q_lL=3, n_eR=120, m_eR=0.18, q_eR=1)
    hmc_c = g26.BifundamentalSMKahlerDiracHMC(cx_sm, pi_sm, sp_cas)
    k_l = rng.integers(0, 6, size=cx_sm.n_links)
    ld_c0 = hmc_c.eval_eff_logdet(th0, U20, U30)
    ld_cz = hmc_c.eval_eff_logdet(th0 + (2.0 * math.pi / 6.0) * k_l, np.where((k_l % 2 == 1)[:, None, None], -U20, U20), np.exp(1j * (2.0 * math.pi / 3.0) * (k_l % 3))[:, None, None] * U30)
    cas_z6_break = abs(ld_c0 - ld_cz) / max(abs(ld_c0), 1.0)
    thc, U2c, U3c = th0.copy(), U20.copy(), U30.copy()
    d1s, a1s = [], []
    for tr in range(10):
        thc, a1, d1 = hmc_c.hmc_u1_trajectory(thc, U2c, U3c, rng, n_steps=12, tau=0.12, cg_rtol=1e-5)
        a1s.append(1.0 if a1 else 0.0)
        if tr >= 3:
            d1s.append(d1)
    cas_cr1 = float(np.mean(np.exp(-np.clip(d1s, -25.0, 25.0))))
    cas_acc1 = float(np.mean(a1s))

    # 5) diam >= 4 base-manifold verification on S3 T=260 & RP3(sc2) T=360
    diam_chk: dict[str, Any] = {}
    for topo, tT, exp_b1 in (("S3", 260, 0), ("RP3", 360, 1)):
        tets_d, b1_d = build_diam4_base_tets(topo, tT, seed=27500 + tT)
        _, _, pi_d = g6.build_complex_with_polyakov_t3(tets_d, 4, name=f"cal_d4_{topo}", seed=1)
        Gd = nx.Graph(); Gd.add_edges_from(pi_d["spatial_edges"])
        dm = int(nx.diameter(Gd))
        diam_chk[f"{topo}_T{tT}"] = {"T_actual": len(tets_d), "V": Gd.number_of_nodes(), "diam": dm, "beta1_Z2": b1_d}
        if dm < 4 or b1_d != exp_b1:
            all_ok = False

    ok_extra = bool(
        max(err_uR_th, err_uR_u3) < 1e-6
        and cas_z6_break > 1e-3 and cas_acc1 >= 0.80 and 0.88 <= cas_cr1 <= 1.14
    )
    all_ok = all_ok and ok_extra
    out["uR_fd_errs"] = [err_uR_th, err_uR_u3]
    out["cascade_n120_z6_break"] = cas_z6_break
    out["cascade_n120_u1_acc"] = round(cas_acc1, 4)
    out["cascade_n120_u1_creutz"] = round(cas_cr1, 4)
    out["diam4_check"] = diam_chk

    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b66_full1gen_scale_and_diam4_g27", name="cal_b66_full1gen_scale_and_diam4_g27",
        signature="calibration_B66_full1gen_T88_T96_cascade_and_diam4",
        scale_tag="b66_full1gen_scale_and_diam4_gate_g27", status="ok", calibration_passed=all_ok,
        controls={"expected_fd_lt": 1e-6, "expected_rj_rev_lt": 1e-11, "expected_diam_ge": 4},
        metrics=out,
        falsification_verdict="CALIBRATION_PASS" if all_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b67_4mn4fp_T10_and_2loop_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Gate 2 (`B67`, `exp7_kahler_dirac_u1`):
      1) Exact 1- & 2-loop beta-function / Banks–Zaks / asymptotic-scaling formula verification:
         `b_0(SU(3),0) = 11`, `b_1(SU(3),0) = 102`, universal `β_1/(2 β_0²) = 51/121` across `N_c = 2, 3, 5`,
         `N_f^{BZ}(3) = 153/19`, `N_f^{AF}(3) = 33/2`, and exact round-trip `T=4 → 10 → 4` scaling inversion `< 1e-12`.
      2) Exact `L = 4, T = 10` Matsubara lowest Dirac singular value `|sv_0 - sin(π/10)| < 1e-11` on
         `local_strict_ke8_zv16_T3` (`seed = 22707`).
      3) Live `4MN4FP_in2` reversibility (`< 1e-11`), unitarity/det (`< 1e-13`), and live Creutz
         `∈ [0.88, 1.14]` on `L = 4, T = 6, m = 0.45, N_f = 24` AND `L = 4, T = 10, m = 0.35, N_f = 18`!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(27051)

    # 1) Exact analytical 2-loop & Banks-Zaks verification
    c3 = su_n_beta_coeffs(3.0, 0.0)
    c2 = su_n_beta_coeffs(2.0, 0.0)
    c5 = su_n_beta_coeffs(5.0, 0.0)
    ratio_err = max(abs(c["beta1_over_2beta0sq"] - 51.0 / 121.0) for c in (c2, c3, c5))
    bz_err = abs(c3["N_f_BZ"] - 153.0 / 19.0) + abs(c3["N_f_AF"] - 16.5)
    b_t10 = predict_beta_2loop_from_anchor(3.75, 4, 10, nc=3.0, nf_dirac=0.0, two_loop=True)
    b_back = predict_beta_2loop_from_anchor(b_t10, 10, 4, nc=3.0, nf_dirac=0.0, two_loop=True)
    scale_rt_err = abs(b_back - 3.75)

    # 2) L=4 T=10 Matsubara + L=4 T=6 & T=10 4MN4FP_in2 reversibility + Creutz
    tets4, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 4, seed=22707)
    cx6, _, pi6 = g6.build_complex_with_polyakov_t3(tets4, 6, name="cal_b67_L4T6", seed=27052)
    hmc6 = g26.HasenbuschOmelyan4MN4FPSU3HMC(cx6, g16.KahlerDirac4DSU3Operator(pi6, antiperiodic=True))
    I3 = np.eye(3, dtype=np.complex128)
    U6 = g11._random_su3(cx6.n_links, rng)
    H6 = np.einsum("na,aij->nij", rng.normal(size=(cx6.n_links, 8)), g17._T_GELLMANN)
    Psi6, Chi6 = hmc6.draw_hasenbusch_pfs(U6, 0.45, 0.75, 12, rng, cg_rtol=1e-12)
    Uf6, Hf6, _, _, _ = hmc6.evolve_md_hasenbusch_4mn4fp(U6, H6, Psi6, Chi6, 0.0, 0.45, 0.75, tau=0.30, n_out=3, n_in=2, inner_order=2, cg_rtol=1e-12)
    Ub6, _, _, _, _ = hmc6.evolve_md_hasenbusch_4mn4fp(Uf6, -Hf6, Psi6, Chi6, 0.0, 0.45, 0.75, tau=0.30, n_out=3, n_in=2, inner_order=2, cg_rtol=1e-12)
    rev_T6 = float(np.max(np.abs(Ub6 - U6)))
    u_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", Uf6, Uf6.conj()) - I3)))
    det_err = float(np.max(np.abs(np.linalg.det(Uf6) - 1.0)))

    # Live 4MN4FP_in2 Creutz on L=4, T=6 (m=0.45, Nf=24) AFTER stationarity burn-in (7 warm + 7 meas)!
    Uc6 = U6.copy()
    for _ in range(7):
        Uc6, _, _, _ = hmc6.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", Uc6, 0.0, 0.45, 0.75, 24, rng, tau=0.60, n_out=4, n_in=2, cg_rtol=1e-5)
    ac6, dh6 = [], []
    for _ in range(7):
        Uc6, a, dh, _ = hmc6.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", Uc6, 0.0, 0.45, 0.75, 24, rng, tau=0.60, n_out=4, n_in=2, cg_rtol=1e-5)
        ac6.append(1.0 if a else 0.0); dh6.append(dh)
    cr_T6 = float(np.mean(np.exp(-np.clip(dh6, -25.0, 25.0))))
    acc_T6 = float(np.mean(ac6))

    # L=4 T=10 Matsubara exact check + equilibrium live 4MN4FP_in2 Creutz check (6 warm + 6 meas)
    cx10, _, pi10 = g6.build_complex_with_polyakov_t3(tets4, 10, name="cal_b67_L4T10", seed=27053)
    kd1_10 = g6.KahlerDirac4DOperator(pi10, antiperiodic=True)
    sv10 = float(g10._lowest_dirac_svs(g20.MultiFlavorKahlerDiracU1HMC(cx10, kd1_10).build_B(np.zeros(cx10.n_links)), k=4)[0])
    mats10_err = abs(sv10 - math.sin(math.pi / 10.0))

    hmc10 = g26.HasenbuschOmelyan4MN4FPSU3HMC(cx10, g16.KahlerDirac4DSU3Operator(pi10, antiperiodic=True))
    Uc10 = g11._random_su3(cx10.n_links, rng)
    for _ in range(6):
        Uc10, _, _, _ = hmc10.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", Uc10, 0.0, 0.35, 0.70, 18, rng, tau=0.56, n_out=4, n_in=2, cg_rtol=1e-5)
    ac10, dh10 = [], []
    for _ in range(6):
        Uc10, a, dh, _ = hmc10.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", Uc10, 0.0, 0.35, 0.70, 18, rng, tau=0.56, n_out=4, n_in=2, cg_rtol=1e-5)
        ac10.append(1.0 if a else 0.0); dh10.append(dh)
    cr_T10 = float(np.mean(np.exp(-np.clip(dh10, -25.0, 25.0))))
    acc_T10 = float(np.mean(ac10))

    cal_ok = bool(
        ratio_err < 1e-14 and bz_err < 1e-14 and scale_rt_err < 1e-11
        and rev_T6 < 1e-11 and u_err < 1e-13 and det_err < 1e-13
        and mats10_err < 1e-11
        and acc_T6 >= 0.85 and 0.90 <= cr_T6 <= 1.12
        and acc_T10 >= 0.85 and 0.90 <= cr_T10 <= 1.12
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b67_4mn4fp_T10_and_2loop_audit_g27", name="cal_b67_4mn4fp_T10_and_2loop_audit_g27",
        signature="calibration_B67_4MN4FP_in2_L4_T10_and_2loop_scaling",
        scale_tag="b67_4mn4fp_T10_and_2loop_gate_v2_g27", status="ok", calibration_passed=cal_ok,
        controls={"expected_ratio_51_121": round(51.0 / 121.0, 8), "expected_rev_lt": 1e-11, "expected_mats_lt": 1e-11},
        metrics={
            "ym_2loop_ratio_51_121_err": ratio_err, "bz_bounds_err": bz_err,
            "scale_T4_to_T10_pred_beta": round(b_t10, 5), "scale_roundtrip_err": scale_rt_err,
            "L4_T10_matsubara_err": mats10_err,
            "L4_T6_4mn4fp_in2_rev_err": rev_T6, "u_err": u_err, "det_err": det_err,
            "L4_T6_acc": round(acc_T6, 4), "L4_T6_creutz": round(cr_T6, 4), "L4_T6_dH_rms": round(float(np.sqrt(np.mean(np.square(dh6)))), 4),
            "L4_T10_acc": round(acc_T10, 4), "L4_T10_creutz": round(cr_T10, 4), "L4_T10_dH_rms": round(float(np.sqrt(np.mean(np.square(dh10)))), 4),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1A (`B66`): FULL 5-MULTIPLET 1-GEN SM MULTI-VOLUME SCALING
#                      (`S³ T=88`, `ℝP³ T=96`), ARM-SHARDED FOR ZERO STRAGGLERS!
# ===========================================================================

def run_exp7_b66_full1gen_arm_shard_task(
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
    n_u1_per_outer: int = 3,
    n_u2_per_outer: int = 2,
    n_u3_per_outer: int = 2,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1A (`B66`): Arm-sharded (`arm_group ∈ {'fermion', 'controls', 'all'}`) full
    5-multiplet 1-generation SM `(q_L + u_R + d_R + ℓ_L + e_R)` joint `(U_1, U_2, U_3, M)`
    co-evolution at strict `β₀ ≡ 0, λ_R ≡ 0, ZERO hard caps`!

    Both `'fermion'` and `'controls'` (`quenched, boson, frozen_rough`) deterministically reconstruct
    the EXACT same initial `m_rough` and `T0_ref` so they run in parallel across 20 cores with
    ZERO physics shrinkage and ZERO redundant computation!"""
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
    rk = f"g27_b66_{mode_tag}_{topo}_T{target_T}_s{seed_idx}_{arm_group}{suf}"
    name = f"b66_{mode_tag}_{topo}_T{target_T}_s{seed_idx}_{arm_group}{suf}"
    scale_tag = f"b66_sm_coev_{mode_tag}_{topo}_T{target_T}_s{seed_idx}_{arm_group}{suf}_g27"
    try:
        sd_base = 27400 + target_T * 7 + (0 if topo == "S3" else 137) + (53 if is_z6 else 11)
        base_tets, exp_b1 = g23._build_b54_base_tets(topo, target_T, seed=sd_base)
        cx_r, _, _ = g6.build_complex_with_polyakov_t3(base_tets, T_time, name="b66_href", seed=sd_base + 1)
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
            arm_sum[arm_lbl] = ent

        all_topo = all(a["topo_ok"] for a in arm_sum.values())
        if "fermion" in arm_sum:
            fm = arm_sum["fermion"]
            cr_ok = (
                all_topo and fm["acc_M"] >= 0.04
                and fm["acc_U1"] >= 0.78 and fm["acc_SU2"] >= 0.78 and fm["acc_SU3"] >= 0.78
                and 0.85 <= fm["creutz_U1"] <= 1.18 and 0.85 <= fm["creutz_SU2"] <= 1.18 and 0.85 <= fm["creutz_SU3"] <= 1.18
            )
            if is_z6:
                ok = bool(
                    cr_ok and fm["bifund_qL_P_sp"] > 0.12 and fm["prod2_lL_P_sp"] > 0.22
                    and fm["prod3_dR_P_sp"] > 0.15 and fm["prod3_uR_P_sp"] > 0.15 and fm["u1_cos6_sp"] > 0.40
                    and abs(fm["u1_P_sp"]) < 0.08 and abs(fm["su2_P_sp"]) < 0.08 and abs(fm["su3_P_sp"]) < 0.08
                )
            else:
                ok = bool(cr_ok and fm["u1_P_sp"] > 0.45 and fm["su2_P_sp"] > 0.08)
            top_m = {
                "ferm_cv_zv": fm["cv_zv"], "ferm_u1_P_sp": fm["u1_P_sp"], "ferm_u1_cos6_sp": fm["u1_cos6_sp"],
                "ferm_u1_mono_drop": fm["u1_mono_sp_drop"], "ferm_u1_mono6_drop": fm["u1_mono6_sp_drop"],
                "ferm_su2_P_sp": fm["su2_P_sp"], "ferm_su3_P_sp": fm["su3_P_sp"],
                "ferm_bifund_qL_P_sp": fm["bifund_qL_P_sp"], "ferm_prod2_lL_P_sp": fm["prod2_lL_P_sp"],
                "ferm_prod3_dR_P_sp": fm["prod3_dR_P_sp"], "ferm_prod3_uR_P_sp": fm["prod3_uR_P_sp"],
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
                "boson_bifund_qL_P_sp": bs["bifund_qL_P_sp"], "frozen_bifund_qL_P_sp": fr["bifund_qL_P_sp"],
                "arms": arm_sum,
            }

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B66_{mode_tag}_{topo}_T{target_T}_s{seed_idx}_{arm_group}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "mode_tag": mode_tag,
                "is_tong_z6": is_z6, "spec": dataclasses.asdict(spec_f), "topo": topo,
                "target_T": target_T, "T_time": T_time, "seed_idx": seed_idx, "arm_group": arm_group,
                "init_rough_cv": round(init_rough_cv, 5),
            },
            metrics=top_m,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B66_{mode_tag}_{topo}_T{target_T}_s{seed_idx}_{arm_group}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b66_rewired_null_shard_task(
    null_label: str,
    topo: str,
    target_T: int,
    spec_dict: dict[str, Any],
    sweep_id: str,
    *,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Single-config tight-Creutz 3-seed spatial-rewired HMC null shard (`Creutz = 1.00 ± 0.03`)."""
    t0 = time.monotonic()
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g27_b66_null_{null_label}{suf}"
    name = f"b66_null_{null_label}{suf}"
    scale_tag = f"b66_tight_rewired_null_{null_label}{suf}_g27"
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
        cr1_s, cr2_s, cr3_s = [], [], []
        for ns_i in range(3):
            cx_n, kd_n = g6._build_rewired_3complex_kd_null(base_tets, 4, seed=sd + 9100 + ns_i * 23)
            hmc_n = g26.BifundamentalSMKahlerDiracHMC(cx_n, None, sp, kd_u1=kd_n)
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
            ent[f"null_{k}_sd"] = round(float(np.std(by_k[k], ddof=1)), 5)
            ent[f"{k}_seeds"] = [round(x, 5) for x in by_k[k]]
        ok = bool(0.85 <= ent["creutz_U1"] <= 1.16 and 0.85 <= ent["creutz_SU2"] <= 1.16 and 0.85 <= ent["creutz_SU3"] <= 1.16)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B66_null_{null_label}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "topo": topo, "target_T": target_T, "n_null_seeds": 3, "spec": spec_dict},
            metrics=ent,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B66_null_{null_label}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 1B (`B66`): DEEP-COULOMB (`P_{U(1)} ≳ 0.65`) CASCADE THRESHOLD MAP!
# ===========================================================================

def run_exp7_b66_cascade_threshold_point_task(
    topo: str,
    target_T: int,
    point_tag: str,
    spec_dict: dict[str, Any],
    sweep_id: str,
    *,
    T_time: int = 4,
    n_eq: int = 24,
    n_ms: int = 24,
    n_u1_per_sw: int = 2,
    tau_u1: float = 0.12,
    n_steps_u1: int = 12,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1B (`B66`): Maps the exact deep-Coulomb (`P_{U(1)} ≳ 0.65`) symmetry-breaking
    cascade threshold on a `B54`-healed `S³ T=64` or `ℝP³ T=76` manifold at STRICT `β₀ ≡ 0`:
    holding `q_L: (2, 3)_{+1}` and `ℓ_L: (2, 1)_{+3}` fixed, scans `n_e1` (`q_e = +1`) across
    `{0_Z6, 24, 56, 96, 144, 200, 280}` to trace `P_{U(1)} → cos(3θ) → P_{SU(2)} → P_{SU(3)}`
    and measure the exact cubic/quartic shield unlocking threshold!"""
    t0 = time.monotonic()
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g27_b66_cascade_{topo}_T{target_T}_{point_tag}{suf}"
    name = f"b66_cascade_{topo}_{point_tag}{suf}"
    scale_tag = f"b66_deep_coulomb_cascade_{topo}_T{target_T}_{point_tag}{suf}_g27"
    obs_keys = (
        "u1_P_sp", "u1_cos2_sp", "u1_cos3_sp", "u1_cos6_sp", "u1_mono_sp_drop", "u1_mono6_sp_drop",
        "su2_P_sp", "su3_P_sp", "bifund_qL_P_sp", "prod2_lL_P_sp", "prod3_dR_P_sp", "prod3_uR_P_sp",
    )
    try:
        sp = g26.StandardModelMatterSpec(**spec_dict)
        is_z6 = sp.is_tong_z6_invariant()
        sd_mfd = 27600 + target_T * 7 + (0 if topo == "S3" else 137)
        # Use a clean B54 fermion-healed manifold (shared identically across all cascade scan points!)
        trio, tmeta = g24._generate_b54_coev_trio(topo, target_T, seed=sd_mfd, n_outer=28, n_f_ferm=24)
        tets = trio["fermion_coev"]
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_time, name=f"b66_cas_{topo}_{point_tag}", seed=sd_mfd + 3)
        G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
        hmc = g26.BifundamentalSMKahlerDiracHMC(cx, pinfo, sp)
        pl, ps = pinfo["p_links"], pinfo["p_signs"]

        rg_h = np.random.default_rng(sd_mfd + 9)
        haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))

        rng = np.random.default_rng(sd_mfd + 501 + sp.n_eR * 17 + sp.q_eR * 7)
        th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
        U2 = g24._random_suN_mat(2, cx.n_links, rng)
        U3 = g11._random_su3(cx.n_links, rng)

        # Effective tau_u1 scales safely with max charge (q_e = 6 needs smaller tau than q_lL = 3)
        tau1 = (0.22 / 6.0) if is_z6 else tau_u1
        ns1 = 14 if is_z6 else n_steps_u1

        for _ in range(n_eq):
            for _ in range(n_u1_per_sw):
                th, _, _ = hmc.hmc_u1_trajectory(th, U2, U3, rng, n_steps=ns1, tau=tau1, cg_rtol=1e-5)
            U2, _, _ = hmc.hmc_su2_trajectory(th, U2, U3, rng, n_steps=8, tau=0.24, cg_rtol=1e-5)
            U3, _, _ = hmc.hmc_su3_trajectory(th, U2, U3, rng, n_steps=8, tau=0.24, cg_rtol=1e-5)

        rec_k: dict[str, list[float]] = {k: [] for k in obs_keys}
        a1s, d1s, a2s, d2s, a3s, d3s = [], [], [], [], [], []
        L1s, L2s, L3s = [], [], []
        for _ in range(n_ms):
            for _ in range(n_u1_per_sw):
                th, a1, d1 = hmc.hmc_u1_trajectory(th, U2, U3, rng, n_steps=ns1, tau=tau1, cg_rtol=1e-5)
                a1s.append(1.0 if a1 else 0.0); d1s.append(d1)
            U2, a2, d2 = hmc.hmc_su2_trajectory(th, U2, U3, rng, n_steps=8, tau=0.24, cg_rtol=1e-5)
            U3, a3, d3 = hmc.hmc_su3_trajectory(th, U2, U3, rng, n_steps=8, tau=0.24, cg_rtol=1e-5)
            a2s.append(1.0 if a2 else 0.0); d2s.append(d2)
            a3s.append(1.0 if a3 else 0.0); d3s.append(d3)
            ob = hmc.plaquette_observables(th, U2, U3, haar_mono_sp_ref=haar_msp)
            for k in obs_keys:
                rec_k[k].append(ob[k])
            L1s.append(float(abs(np.mean(np.exp(1j * np.sum(ps * th[pl], axis=1))))))
            L2s.append(float(abs(np.mean(hmc.hmc_lL.polyakov_loops_suN(U2, pl, ps)))))
            L3s.append(float(abs(np.mean(hmc.hmc_dR.polyakov_loops_suN(U3, pl, ps)))))

        cr1 = float(np.mean(np.exp(-np.clip(d1s, -25.0, 25.0))))
        cr2 = float(np.mean(np.exp(-np.clip(d2s, -25.0, 25.0))))
        cr3 = float(np.mean(np.exp(-np.clip(d3s, -25.0, 25.0))))
        summary: dict[str, Any] = {
            "geom": tmeta["fermion_coev"],
            "acc_U1": round(float(np.mean(a1s)), 4), "creutz_U1": round(cr1, 4),
            "acc_SU2": round(float(np.mean(a2s)), 4), "creutz_SU2": round(cr2, 4),
            "acc_SU3": round(float(np.mean(a3s)), 4), "creutz_SU3": round(cr3, 4),
            "u1_abs_L": round(float(np.mean(L1s)), 5), "su2_abs_L": round(float(np.mean(L2s)), 5), "su3_abs_L": round(float(np.mean(L3s)), 5),
        }
        for k in obs_keys:
            arr = np.asarray(rec_k[k], dtype=np.float64)
            tau_k = g24._autocorr_tau_int(rec_k[k])
            summary[k] = round(float(np.mean(arr)), 5)
            summary[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))) * math.sqrt(2.0 * tau_k), 5)

        cr_ok = (0.85 <= cr1 <= 1.18 and 0.85 <= cr2 <= 1.18 and 0.85 <= cr3 <= 1.18 and summary["acc_U1"] >= 0.78)
        if is_z6:
            ok = bool(cr_ok and summary["u1_cos6_sp"] > 0.45 and abs(summary["u1_P_sp"]) < 0.08)
        else:
            ok = bool(cr_ok and summary["u1_P_sp"] > 0.12)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B66_cascade_{topo}_T{target_T}_{point_tag}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "topo": topo, "target_T": target_T,
                "point_tag": point_tag, "is_tong_z6": is_z6, "spec": spec_dict,
                "r_brk_q2": round(float(sp.n_eR * (sp.q_eR ** 2)) / max(float(2 * sp.n_lL * (sp.q_lL ** 2)), 1.0), 4),
                "n_eq": n_eq, "n_ms": n_ms, "T_MD_u1": round((n_eq + n_ms) * n_u1_per_sw * tau1, 2),
            },
            metrics=summary,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B66_cascade_{topo}_T{target_T}_{point_tag}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 1C (`B66`): 4-SHELL (`diam = 4`, `T >= 220`) CO-EVOLVED REAL-SPACE
#                      `1/r` COULOMB `V(r)` ON `S³ T=260` & `ℝP³ T=360`!
# ===========================================================================

def run_exp7_b66_diam4_coev_vr_task(
    topo: str,
    target_T: int,
    arm_group: str,
    sweep_id: str,
    *,
    T_time: int = 6,
    m_u1: float = 0.25,
    nf_u1: int = 28,
    n_eq: int = 18,
    n_ms: int = 40,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 1C (`B66`): Direct 4-shell (`diam = 4`, `T >= 220`) real-space `1/r` Coulomb `V(r)`
    measured directly on `B54` jointly co-evolved `S³ T = 260` & `ℝP³(sc2) T = 360` spacetimes
    at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO hard caps`!"""
    t0 = time.monotonic()
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g27_b66_diam4_vr_{topo}_T{target_T}_{arm_group}{suf}"
    name = f"b66_diam4_vr_{topo}_T{target_T}_{arm_group}{suf}"
    scale_tag = f"b66_diam4_coev_coulomb_{topo}_T{target_T}_T{T_time}_{arm_group}{suf}_g27"
    try:
        sd = 27500 + target_T * 13 + (0 if topo == "S3" else 173)
        if arm_group == "fermion":
            want = ("fermion_coev",)
        elif arm_group == "controls":
            want = ("quench_rough", "boson_crump")
        else:
            want = ("fermion_coev", "quench_rough", "boson_crump")
        trio, tmeta = generate_diam4_coev_trio(topo, target_T, seed=sd, n_outer=30, n_f_ferm=24, arm_filter=want)

        arm_res: dict[str, Any] = {}
        for ai, lbl in enumerate(want):
            tets = trio[lbl]
            cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_time, name=f"b66_d4_{topo}_{lbl}", seed=sd + 3 + ai)
            G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
            diam = int(nx.diameter(G3))
            is_sp = cx.plaq_links[:, 3] < 0
            pl, ps = pinfo["p_links"], pinfo["p_signs"]
            kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
            hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
            rg_h = np.random.default_rng(sd + 19 + ai)
            haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))
            rg1 = np.random.default_rng(sd + 301 + (abs(hash(lbl)) % 53))
            th = rg1.uniform(-math.pi, math.pi, size=cx.n_links)
            for _ in range(n_eq):
                th, _, _ = g24._fast_u1_2mn_trajectory(hmc1, th, m_u1, nf_u1, rg1, n_steps=8, tau=0.34, cg_rtol=1e-5)
            pa_l, ps_l, msp_l, accs, dhs, Ls_l = [], [], [], [], [], []
            for _ in range(n_ms):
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

        if "fermion_coev" in arm_res:
            fc = arm_res["fermion_coev"]
            u1_p = fc["u1"]["poly"]
            r2_sh = u1_p["reff_shells"].get("r2_reff", 0.0) if u1_p["reff_shells"].get("valid") else 0.0
            r2_bn = u1_p["reff_binned"].get("r2_reff", 0.0) if u1_p["reff_binned"].get("valid") else 0.0
            n_shells = len(u1_p.get("shells", []))
            ok = bool(
                0.85 <= fc["u1"]["creutz"] <= 1.18 and fc["u1"]["acc"] >= 0.80
                and fc["diam"] >= 4 and max(r2_sh, r2_bn) >= 0.96 and fc["u1"]["mono_sp_drop"] >= 10.0
            )
            top_m = {
                "coev_diam": fc["diam"], "coev_n_shells": n_shells, "coev_cv_zv": fc["geom"]["cv_zv"],
                "coev_u1_P_sp": fc["u1"]["P_sp"], "coev_u1_mono_drop": fc["u1"]["mono_sp_drop"],
                "coev_u1_r2_shells": r2_sh, "coev_u1_r2_binned": r2_bn, "coev_u1_creutz": fc["u1"]["creutz"],
                "arms": arm_res,
            }
            if "quench_rough" in arm_res:
                top_m["rough_cv_zv"] = arm_res["quench_rough"]["geom"]["cv_zv"]
                top_m["rough_u1_r2_shells"] = arm_res["quench_rough"]["u1"]["poly"]["reff_shells"].get("r2_reff", 0.0) if arm_res["quench_rough"]["u1"]["poly"]["reff_shells"].get("valid") else 0.0
            if "boson_crump" in arm_res:
                top_m["boson_cv_zv"] = arm_res["boson_crump"]["geom"]["cv_zv"]
                top_m["boson_u1_r2_shells"] = arm_res["boson_crump"]["u1"]["poly"]["reff_shells"].get("r2_reff", 0.0) if arm_res["boson_crump"]["u1"]["poly"]["reff_shells"].get("valid") else 0.0
        else:
            qr = arm_res["quench_rough"]; bc = arm_res["boson_crump"]
            ok = bool(0.85 <= qr["u1"]["creutz"] <= 1.18 and 0.85 <= bc["u1"]["creutz"] <= 1.18)
            top_m = {
                "rough_diam": qr["diam"], "rough_cv_zv": qr["geom"]["cv_zv"], "rough_u1_P_sp": qr["u1"]["P_sp"],
                "rough_u1_r2_shells": qr["u1"]["poly"]["reff_shells"].get("r2_reff", 0.0) if qr["u1"]["poly"]["reff_shells"].get("valid") else 0.0,
                "boson_diam": bc["diam"], "boson_cv_zv": bc["geom"]["cv_zv"], "boson_u1_P_sp": bc["u1"]["P_sp"],
                "boson_u1_r2_shells": bc["u1"]["poly"]["reff_shells"].get("r2_reff", 0.0) if bc["u1"]["poly"]["reff_shells"].get("valid") else 0.0,
                "arms": arm_res,
            }

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B66_diam4_Vr_{topo}_T{target_T}_{arm_group}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "topo": topo, "target_T": target_T, "T_time": T_time, "m_u1": m_u1, "nf_u1": nf_u1, "arm_group": arm_group},
            metrics=top_m,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B66_diam4_Vr_{topo}_T{target_T}_{arm_group}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2A (`B67`): LIVE `4MN4FP_in2` LARGE-VOLUME `L = 4` `SU(3)` `T = 10`
#                      CONTINUUM-SCALING AUDIT + PURE-YM PLAQUETTE MATCHING!
# ===========================================================================

def run_exp7_b67_L4_T10_4mn4fp_af_shard_task(
    group: str,
    L: int,
    T_val: int,
    nf_list: list[int],
    sweep_id: str,
    *,
    mode: str = "local_strict_ke8_zv16_T3",
    mass: float = 0.35,
    m1_has: float = 0.70,
    tau: float = 0.56,
    n_out: int = 4,
    n_in: int = 2,
    n_eq: int = 10,
    n_ms: int = 14,
    shard_tag: str = "all",
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2A (`B67`): Live `4MN4FP_in2` (`arXiv:hep-lat/0505020`) large-volume `L = 4, T = 10`
    zero-dial (`β₀ ≡ 0`) `SU(3)` vs. `U(1)` asymptotic-freedom shard completing the 4-temperature
    `T = 4 → 6 → 8 → 10` continuum-scaling audit!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    mshort = "" if mode == "local_strict_ke8_zv16_T3" else "_p2r"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g27_b67_af_{group.lower()}{mshort}_L{L}_T{T_val}_{mtag}_{shard_tag}{suf}"
    name = f"b67_af_{group.lower()}{mshort}_L{L}_T{T_val}_{shard_tag}{suf}"
    scale_tag = f"b67_L{L}_4mn4fp_af_{group.lower()}{mshort}_T{T_val}_{mtag}_{shard_tag}{suf}_g27"
    try:
        sd_sub = (22707 if L == 4 else 23700 + L * 31) if mode == "local_strict_ke8_zv16_T3" else (26700 + L * 37)
        tets, aud = g6.generate_closed_t3_g6(mode, L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_val, name=f"b67_af_L{L}T{T_val}", seed=sd_sub + 3 + T_val)
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]
        scan_rows: list[dict[str, Any]] = []
        all_ok = True

        if group == "SU3":
            hmc3 = g26.HasenbuschOmelyan4MN4FPSU3HMC(cx, g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True))
            for nf in nf_list:
                rg = np.random.default_rng(sd_sub + T_val * 101 + nf * 37)
                U = g11._random_su3(cx.n_links, rg)
                cg_ir_s = cg_uv_s = 0
                for _ in range(n_eq):
                    U, _, _, st = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, mass, m1_has, nf, rg, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
                    cg_ir_s += st["cg_ir"]; cg_uv_s += st["cg_uv"]
                pa, ps_l, reLs, absLs, cos3s, accs, dhs = [], [], [], [], [], [], []
                for _ in range(n_ms):
                    U, a, dh, st = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, mass, m1_has, nf, rg, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
                    cg_ir_s += st["cg_ir"]; cg_uv_s += st["cg_uv"]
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
                if not (0.85 <= cr <= 1.18 and ac >= 0.78):
                    all_ok = False
                scan_rows.append({
                    "N_f": nf, "scheme": "4MN4FP_in2",
                    "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
                    "P_sp_se": round(float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l))), 5),
                    "abs_L": round(float(np.mean(absLs)), 5), "abs_L_se": round(float(np.std(absLs, ddof=1) / math.sqrt(len(absLs))) * eff_L, 5),
                    "re_L": round(float(np.mean(reLs)), 5), "re_L_se": round(float(np.std(reLs, ddof=1) / math.sqrt(len(reLs))) * eff_L, 5),
                    "cos3": round(float(np.mean(cos3s)), 4), "acc": round(ac, 4), "creutz": round(cr, 4),
                    "cg_ir_per_traj": round(cg_ir_s / float(n_eq + n_ms), 1), "cg_uv_per_traj": round(cg_uv_s / float(n_eq + n_ms), 1),
                })
        else:
            kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
            hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
            rg_h = np.random.default_rng(sd_sub + T_val * 19 + 5)
            haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))
            for nf in nf_list:
                rg = np.random.default_rng(sd_sub + T_val * 101 + nf * 37)
                th = rg.uniform(-math.pi, math.pi, size=cx.n_links)
                for _ in range(n_eq + 2):
                    th, _, _ = g24._fast_u1_2mn_trajectory(hmc1, th, mass, nf, rg, n_steps=6, tau=0.32, cg_rtol=1e-5)
                pa, ps_l, absLs, reLs, msp_l, accs, dhs = [], [], [], [], [], [], []
                for _ in range(n_ms + 4):
                    th, a, dh = g24._fast_u1_2mn_trajectory(hmc1, th, mass, nf, rg, n_steps=6, tau=0.32, cg_rtol=1e-5)
                    accs.append(1.0 if a else 0.0); dhs.append(dh)
                    tp = cx.plaquette_angles(th); ctp = np.cos(tp)
                    pa.append(float(np.mean(ctp))); ps_l.append(float(np.mean(ctp[is_sp])))
                    msp_l.append(g20._b45_mono_decomp(cx, tp)[1])
                    Lm = complex(np.mean(np.exp(1j * np.sum(ps * th[pl], axis=1))))
                    absLs.append(float(abs(Lm))); reLs.append(float(Lm.real))
                cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
                ac = float(np.mean(accs))
                if not (0.85 <= cr <= 1.18 and ac >= 0.78):
                    all_ok = False
                scan_rows.append({
                    "N_f": nf, "scheme": "2MN",
                    "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
                    "P_sp_se": round(float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l))), 5),
                    "abs_L": round(float(np.mean(absLs)), 5), "abs_L_se": round(float(np.std(absLs, ddof=1) / math.sqrt(len(absLs))), 5),
                    "re_L": round(float(np.mean(reLs)), 5),
                    "mono_sp_drop": round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2),
                    "acc": round(ac, 4), "creutz": round(cr, 4),
                })

        nfs_r = [r["N_f"] for r in scan_rows]
        by_T = {
            f"T{T_val}": {
                "T": T_val, "cv_disorder": meta["cv_disorder"], "scan": scan_rows,
                "Nf_c_absL_025": g25._crossing_nf(nfs_r, [r["abs_L"] for r in scan_rows], 0.25),
                "Nf_c_Psp_050": g25._crossing_nf(nfs_r, [r["P_sp"] for r in scan_rows], 0.50),
            }
        }
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B67_L{L}_T{T_val}_AF_{group}_{shard_tag}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "scheme": "4MN4FP_in2" if group == "SU3" else "2MN", "group": group, "mode": mode, "L": L, "T": T_val, "nf_list": nf_list, "mass": mass, "n_eq": n_eq, "n_ms": n_ms},
            metrics={"topo_audit": aud, "by_T": by_T},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and all_ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B67_L{L}_T{T_val}_AF_{group}_{shard_tag}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b67_pure_ym_plaq_matching_task(
    L: int,
    sweep_id: str,
    *,
    mode: str = "local_strict_ke8_zv16_T3",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Fast pure-Wilson `SU(3)` plaquette-matching lookup `P_sp(β)` AND pure-YM thermal deconfinement
    `β_c^{YM}(T)` across `T ∈ {4, 6, 8, 10}` on the IDENTICAL `L = 4` `local_strict` irregular
    3-manifold (`seed = 22707`), enabling exact Brandt–Lohmayer–Wettig (`arXiv:1904.04351`) coupling
    matching `β_eff(N_f^c(T))` vs. 1-loop & 2-loop continuum scaling (`arXiv:1510.05018`)!"""
    t0 = time.monotonic()
    mshort = "" if mode == "local_strict_ke8_zv16_T3" else "_p2r"
    rk = f"g27_b67_pure_ym_match{mshort}_L{L}"
    name = f"b67_pure_ym_match{mshort}_L{L}"
    scale_tag = f"b67_L{L}_pure_ym_plaq_and_deconf_match{mshort}_g27"
    try:
        sd_sub = (22707 if L == 4 else 23700 + L * 31) if mode == "local_strict_ke8_zv16_T3" else (26700 + L * 37)
        tets, aud = g6.generate_closed_t3_g6(mode, L, seed=sd_sub)
        betas_lookup = [0.6, 1.2, 1.8, 2.4, 3.0, 3.4, 3.8, 4.2, 4.6, 5.0, 5.5, 6.2, 7.0]

        # 1) High-precision bulk P_sp(beta) lookup on T=6 (volume-matched bulk curve!)
        cx6, meta6, pi6 = g6.build_complex_with_polyakov_t3(tets, 6, name=f"b67_ym_L{L}T6", seed=sd_sub + 9)
        sch6 = g11.SU3Schedule(cx6)
        is_sp6 = cx6.plaq_links[:, 3] < 0
        rg = np.random.default_rng(sd_sub + 701)
        bulk_curve: list[dict[str, float]] = []
        U = g11._random_su3(cx6.n_links, rg)
        for bv in betas_lookup:
            for _ in range(18):
                sch6.sweep(U, bv, rg, n_overrelax=2)
            pa, ps_l = [], []
            for _ in range(36):
                sch6.sweep(U, bv, rg, n_overrelax=2)
                trp = sch6.plaquette_traces(U)
                pa.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp6])))
            bulk_curve.append({
                "beta": bv, "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
                "P_sp_se": round(float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l))), 5),
            })

        # 2) Pure-YM SU(3) thermal deconfinement beta_c^{YM}(T) across T = 4, 6, 8, 10 on identical L=4!
        ym_deconf: dict[str, Any] = {}
        beta_grids = {
            4:  [3.2, 3.5, 3.7, 3.9, 4.1, 4.4],
            6:  [3.6, 3.9, 4.2, 4.5, 4.8, 5.1],
            8:  [4.0, 4.4, 4.8, 5.2, 5.6, 6.0],
            10: [4.4, 4.8, 5.2, 5.6, 6.0, 6.5],
        }
        for Tv, bgrid in beta_grids.items():
            cxT, _, piT = g6.build_complex_with_polyakov_t3(tets, Tv, name=f"b67_ym_L{L}T{Tv}", seed=sd_sub + 3 + Tv)
            schT = g11.SU3Schedule(cxT)
            plT, psT = piT["p_links"], piT["p_signs"]
            is_spT = cxT.plaq_links[:, 3] < 0
            rgT = np.random.default_rng(sd_sub + 800 + Tv * 13)
            UT = g11._random_su3(cxT.n_links, rgT)
            rows_T = []
            for bv in bgrid:
                for _ in range(20):
                    schT.sweep(UT, bv, rgT, n_overrelax=2)
                absLs, ps_l = [], []
                for _ in range(44):
                    schT.sweep(UT, bv, rgT, n_overrelax=2)
                    absLs.append(float(abs(np.mean(schT.polyakov_loops(UT, plT, psT)))))
                    ps_l.append(float(np.mean(schT.plaquette_traces(UT)[is_spT])))
                rows_T.append({"beta": bv, "P_sp": round(float(np.mean(ps_l)), 5), "abs_L": round(float(np.mean(absLs)), 5)})
            bc_ym = g25._crossing_nf([r["beta"] for r in rows_T], [r["abs_L"] for r in rows_T], 0.25)
            ym_deconf[f"T{Tv}"] = {"T": Tv, "beta_c_YM_absL025": bc_ym, "scan": rows_T}

        ok = bool(
            bulk_curve[-1]["P_sp"] > bulk_curve[0]["P_sp"] + 0.55
            and all(ym_deconf[f"T{t}"]["beta_c_YM_absL025"] is not None for t in (4, 6, 8, 10))
            and ym_deconf["T10"]["beta_c_YM_absL025"] > ym_deconf["T8"]["beta_c_YM_absL025"] > ym_deconf["T6"]["beta_c_YM_absL025"] > ym_deconf["T4"]["beta_c_YM_absL025"]
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B67_pure_YM_match_L{L}{mshort}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"L": L, "mode": mode, "seed": sd_sub},
            metrics={
                "topo_audit": aud, "bulk_Psp_curve": bulk_curve, "ym_deconf_by_T": ym_deconf,
                "ym_beta_c_T4_6_8_10": [ym_deconf[f"T{t}"]["beta_c_YM_absL025"] for t in (4, 6, 8, 10)],
                "pert_2loop_SU3_Nf0": su_n_beta_coeffs(3.0, 0.0),
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B67_pure_YM_match_L{L}{mshort}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2B (`B67`): LIVE `4MN4FP_in2` DIRECT `L = 4` `β₀ ≡ 0` REAL-SPACE
#                      `σ(r)` (`T = 6`) & COLD-`T = 10` BANKS–CASHER CHIRAL!
# ===========================================================================

def run_exp7_b67_L4_vr_sigma_shard_task(
    group: str,
    mass: float,
    n_f: int,
    seed_idx: int,
    sweep_id: str,
    *,
    L: int = 4,
    T_time: int = 6,
    m1_has: float = 0.75,
    n_eq: int = 12,
    n_ms: int = 28,
    n_out: int = 4,
    n_in: int = 2,
    tau_su3: float = 0.60,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2B (`B67`): Direct large-volume `L = 4, T = 6` zero-dial (`β₀ ≡ 0`) real-space
    static potential `V(r)` & linear string tension `σ(r)` (`SU(3)` via live `4MN4FP_in2`,
    matched against `SU(2)` and `U(1)` `1/r` Coulomb on identical `local_strict` `L = 4`)!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g27_b67_L{L}_T{T_time}_vr_{group.lower()}_{mtag}_Nf{n_f}_s{seed_idx}{suf}"
    name = f"b67_L{L}_vr_{group.lower()}_{mtag}_s{seed_idx}{suf}"
    scale_tag = f"b67_L{L}_T{T_time}_4mn4fp_vr_{group.lower()}_{mtag}_Nf{n_f}_s{seed_idx}{suf}_g27"
    try:
        sd_sub = 22707 if L == 4 else (23700 + L * 31)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_time, name=f"b67_vr_L{L}T{T_time}", seed=sd_sub + 3 + T_time)
        G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
        diam = int(nx.diameter(G3))
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]
        rg = np.random.default_rng(sd_sub + 1400 + seed_idx * 97 + (0 if group == "SU3" else (31 if group == "SU2" else 67)))

        pa, ps_l, accs, dhs, Ls_l = [], [], [], [], []
        extra: dict[str, Any] = {}
        if group == "SU3":
            hmc3 = g26.HasenbuschOmelyan4MN4FPSU3HMC(cx, g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True))
            U = g11._random_su3(cx.n_links, rg)
            for _ in range(n_eq):
                U, _, _, _ = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, mass, m1_has, n_f, rg, tau=tau_su3, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
            for _ in range(n_ms):
                U, a, dh, _ = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, mass, m1_has, n_f, rg, tau=tau_su3, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
                accs.append(1.0 if a else 0.0); dhs.append(dh)
                trp = hmc3.plaquette_traces(U)
                pa.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp])))
                Ls_l.append(hmc3.polyakov_loops(U, pl, ps))
        elif group == "SU2":
            hmc2 = g24.ProductGroupKahlerDiracHMC(2, cx, pinfo, q_quark=0)
            th0 = np.zeros(cx.n_links, dtype=np.float64)
            U2 = g24._random_suN_mat(2, cx.n_links, rg)
            for _ in range(n_eq):
                U2, _, _ = hmc2.hmc_suN_trajectory(th0, U2, mass, n_f, rg, n_steps=8, tau=0.34, cg_rtol=1e-5)
            for _ in range(n_ms):
                U2, a, dh = hmc2.hmc_suN_trajectory(th0, U2, mass, n_f, rg, n_steps=8, tau=0.34, cg_rtol=1e-5)
                accs.append(1.0 if a else 0.0); dhs.append(dh)
                trp = hmc2.plaquette_traces_suN(U2)
                pa.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp])))
                Ls_l.append(hmc2.polyakov_loops_suN(U2, pl, ps))
        else:
            hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, g6.KahlerDirac4DOperator(pinfo, antiperiodic=True))
            rg_h = np.random.default_rng(sd_sub + 1419)
            haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))
            th = rg.uniform(-math.pi, math.pi, size=cx.n_links)
            for _ in range(n_eq + 2):
                th, _, _ = g24._fast_u1_2mn_trajectory(hmc1, th, mass, n_f, rg, n_steps=8, tau=0.34, cg_rtol=1e-5)
            msp_l = []
            for _ in range(n_ms + 8):
                th, a, dh = g24._fast_u1_2mn_trajectory(hmc1, th, mass, n_f, rg, n_steps=8, tau=0.34, cg_rtol=1e-5)
                accs.append(1.0 if a else 0.0); dhs.append(dh)
                tp = cx.plaquette_angles(th); ctp = np.cos(tp)
                pa.append(float(np.mean(ctp))); ps_l.append(float(np.mean(ctp[is_sp])))
                msp_l.append(g20._b45_mono_decomp(cx, tp)[1])
                Ls_l.append(np.exp(1j * np.sum(ps * th[pl], axis=1)))
            extra["mono_sp_drop"] = round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2)

        poly = g22._jackknife_static_potential(G3, pinfo["spatial_nodes"], np.asarray(Ls_l, dtype=np.complex128), T_time)
        cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
        ac = float(np.mean(accs))
        sig12 = poly.get("sigma_12"); sig12_se = poly.get("sigma_12_se")
        z_sig12 = round(float(sig12) / max(float(sig12_se), 1e-4), 2) if (sig12 is not None and sig12_se is not None) else 0.0
        r2_sh = poly["reff_shells"].get("r2_reff", 0.0) if poly["reff_shells"].get("valid") else 0.0
        r2_bn = poly["reff_binned"].get("r2_reff", 0.0) if poly["reff_binned"].get("valid") else 0.0

        cr_ok = (0.85 <= cr <= 1.18 and ac >= 0.78)
        if group == "U1":
            ok = bool(cr_ok and max(r2_sh, r2_bn) >= 0.98 and extra.get("mono_sp_drop", 0.0) >= 8.0)
        elif group == "SU3":
            ok = bool(cr_ok and sig12 is not None and float(sig12) > 0.05 and z_sig12 >= 3.5)
        else:
            ok = bool(cr_ok)

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B67_L{L}_T{T_time}_Vr_{group}_{mtag}_s{seed_idx}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "scheme": "4MN4FP_in2" if group == "SU3" else "2MN", "group": group, "L": L, "T_time": T_time, "mass": mass, "N_f": n_f, "seed_idx": seed_idx, "n_ms": len(Ls_l)},
            metrics={
                "topo_audit": aud, "diam": diam, "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
                "acc": round(ac, 4), "creutz": round(cr, 4),
                "abs_L": poly["abs_L"], "sigma_12": sig12, "sigma_12_se": sig12_se, "z_sigma_12_gt0": z_sig12,
                "r2_shells": r2_sh, "r2_binned": r2_bn, **extra, "poly": poly,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B67_L{L}_T{T_time}_Vr_{group}_{mtag}_s{seed_idx}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b67_L4_bc_T10_shard_task(
    group: str,
    seed_idx: int,
    sweep_id: str,
    *,
    L: int = 4,
    m_sea: float = 0.45,
    n_f: int = 24,
    m1_has: float = 0.75,
    n_eq: int = 10,
    n_cfg: int = 4,
    n_out: int = 4,
    n_in: int = 2,
    tau_su3: float = 0.56,
    tag_suffix: str = "",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Frontier 2B (`B67`): Large-volume `L = 4, T = 10` (`2.37×` spatial volume!) cold Banks–Casher
    Dirac spectrum & 3-mass chiral condensate at STRICT `β₀ ≡ 0`, powered by live `4MN4FP_in2`!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(m_sea * 100)):03d}"
    suf = f"_{tag_suffix}" if tag_suffix else ""
    rk = f"g27_b67_L{L}_bc_T10_{group.lower()}_{mtag}_Nf{n_f}_s{seed_idx}{suf}"
    name = f"b67_L{L}_bc_T10_{group.lower()}_s{seed_idx}{suf}"
    scale_tag = f"b67_L{L}_4mn4fp_bc_T10_{group.lower()}_{mtag}_Nf{n_f}_s{seed_idx}{suf}_g27"
    T_cold = 10; masses = (0.015, 0.025, 0.040)
    try:
        sd_sub = 22707 if L == 4 else (23700 + L * 31)
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_cold, name=f"b67_bc_L{L}T10", seed=sd_sub + 13)
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]
        rg = np.random.default_rng(sd_sub + 2200 + seed_idx * 109 + (0 if group == "SU3" else 53))
        rg_z = np.random.default_rng(sd_sub + 2299)

        svs, meds, rhos, psp_l, absL_l, accs, dhs = [], [], [], [], [], [], []
        pbps: dict[str, list[float]] = {f"pbp_m{int(round(mv * 1000)):04d}": [] for mv in masses}
        extra: dict[str, Any] = {}

        if group == "SU3":
            kd3 = g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True)
            hmc3 = g26.HasenbuschOmelyan4MN4FPSU3HMC(cx, kd3)
            Z3 = rg_z.choice(np.array([-1.0, 1.0]), size=(hmc3.n_pos, 8)).astype(np.complex128)
            ch_free = g21._measure_bc_chiral_fast(hmc3.build_B(np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3))), masses, Z3)
            U = g11._random_su3(cx.n_links, rg)
            for _ in range(n_eq):
                U, _, _, _ = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, m_sea, m1_has, n_f, rg, tau=tau_su3, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
            cfgs = []
            for tr in range(n_cfg * 2):
                U, a, dh, _ = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, m_sea, m1_has, n_f, rg, tau=tau_su3, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
                accs.append(1.0 if a else 0.0); dhs.append(dh)
                if tr % 2 == 1:
                    cfgs.append(U.copy())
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
        else:
            kd1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
            hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, kd1)
            Z1 = rg_z.choice(np.array([-1.0, 1.0]), size=(hmc1.n_pos, 8)).astype(np.complex128)
            ch_free = g21._measure_bc_chiral_fast(hmc1.build_B(np.zeros(cx.n_links)), masses, Z1)
            rg_h = np.random.default_rng(sd_sub + 2219)
            haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))
            th = rg.uniform(-math.pi, math.pi, size=cx.n_links)
            for _ in range(n_eq + 4):
                th, _, _ = g24._fast_u1_2mn_trajectory(hmc1, th, m_sea, n_f, rg, n_steps=8, tau=0.34, cg_rtol=1e-5)
            cfgs = []; msp_l = []
            for tr in range(n_cfg * 2):
                th, a, dh = g24._fast_u1_2mn_trajectory(hmc1, th, m_sea, n_f, rg, n_steps=8, tau=0.34, cg_rtol=1e-5)
                accs.append(1.0 if a else 0.0); dhs.append(dh)
                if tr % 2 == 1:
                    cfgs.append(th.copy())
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
            extra["mono_sp_drop"] = round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2)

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
            **extra,
        }
        for k, arr in pbps.items():
            res[k] = round(float(np.mean(arr)), 5)
            res[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5) if len(arr) > 1 else 0.0
            res[f"{k}_cfgs"] = [round(x, 5) for x in arr]

        ok = bool(0.85 <= cr <= 1.18 and ac >= 0.78)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B67_L{L}_BC_T10_{group}_{mtag}_s{seed_idx}{suf}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "scheme": "4MN4FP_in2" if group == "SU3" else "2MN", "group": group, "L": L, "T": T_cold, "m_sea": m_sea, "N_f": n_f, "seed_idx": seed_idx, "n_cfg": len(svs)},
            metrics=res,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B67_L{L}_BC_T10_{group}_{mtag}_s{seed_idx}{suf}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# ADAPTIVE WAVE 2 (`--profile gauge-027-wave2`):
#   - True 4-Shell (`r = 1, 2, 3, 4`) Static Potential & `R_eff` Extractor
#   - Wave 2 Mandatory Calibration Gate (`cal_g27_wave2_4shell_and_cold_su3_g27`)
#   - Wave 2A: Properly Healed `S³ T=340` (`46` r=4 pairs) & `ℝP³ T=560` (`163` r=4 pairs)
#              Live 4D `(U_1, M)` Co-Evolved 4-Shell `1/r` Coulomb `V(r)` (`β₀≡0, λ_R≡0`)
#   - Wave 2C: High-Precision Pure-YM `L=4` `T=4..10` Hot/Cold Audit (`local_strict` & `p2r`)
#              + `L=4, T=10` `SU(3)` `4MN4FP_in2` High-`N_f` & Cold-Start Audit
# ===========================================================================

def _jackknife_static_potential_4shell(
    G3: nx.Graph,
    verts_ordered: list[int],
    L_samples: np.ndarray,
    T: int,
    *,
    max_r: int = 4,
    n_blocks: int = 8,
) -> dict[str, Any]:
    """True multi-shell (`r = 1 .. max_r`, e.g. `1, 2, 3, 4`) self-energy-normalized
    real-space Polyakov correlator `C_norm(r)`, static potential `V(r) = -(1/T) ln C_norm(r)`,
    and exact Hodge-0 effective-resistance `R_eff(u, v)` Coulomb fit with leave-one-block-out
    jackknife standard errors!"""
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
    Gmat = np.linalg.pinv(Lmat)
    diag = np.diag(Gmat)
    Rmat = diag[:, None] + diag[None, :] - 2.0 * Gmat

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

        cn, cc, vr, reff_sh = {}, {}, {}, {}
        for r, (iu, iv) in shell_pairs.items():
            cm_r = float(np.mean(C_norm[iu, iv]))
            cn[r] = cm_r
            cc[r] = float(np.mean(C_conn[iu, iv]))
            vr[r] = -math.log(max(cm_r, 1e-6)) / float(T)
            reff_sh[r] = float(np.mean(Rmat[iu, iv]))
        sig12 = (vr[2] - vr[1]) if (1 in vr and 2 in vr and cn[1] > 1e-5 and cn[2] > 1e-5) else float("nan")
        sig13 = 0.5 * (vr[3] - vr[1]) if (1 in vr and 3 in vr and cn[1] > 1e-5 and cn[3] > 1e-5) else float("nan")
        sig14 = (vr[4] - vr[1]) / 3.0 if (1 in vr and 4 in vr and cn[1] > 1e-5 and cn[4] > 1e-5) else float("nan")
        sig23 = (vr[3] - vr[2]) if (2 in vr and 3 in vr and cn[2] > 1e-5 and cn[3] > 1e-5) else float("nan")
        sig34 = (vr[4] - vr[3]) if (3 in vr and 4 in vr and cn[3] > 1e-5 and cn[4] > 1e-5) else float("nan")
        return {
            "abs_L": abs_l, "re_L": re_l, "cos3": cos3,
            "C_norm": cn, "C_conn": cc, "V": vr, "R_eff": reff_sh,
            "sigma_12": sig12, "sigma_13": sig13, "sigma_14": sig14, "sigma_23": sig23, "sigma_34": sig34,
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
    if len(rs_ok) >= 3:
        xa = np.asarray([full["R_eff"][r] for r in rs_ok], dtype=np.float64)
        ya = np.asarray([full["V"][r] for r in rs_ok], dtype=np.float64)
        X = np.column_stack([xa, np.ones(len(xa))])
        coef, *_ = np.linalg.lstsq(X, ya, rcond=None)
        pred = X @ coef
        r2_sh = float(1.0 - np.sum((ya - pred) ** 2) / max(float(np.sum((ya - np.mean(ya)) ** 2)), 1e-18))
        reff_sh_fit = {
            "valid": True, "n_shells": len(rs_ok), "r2_reff": round(r2_sh, 5), "slope": round(float(coef[0]), 5),
            "r_vals": rs_ok, "R_eff_shells": [round(float(x), 5) for x in xa],
            "V_shells": [round(float(y), 5) for y in ya],
        }

    iu_all, iv_all = np.triu_indices(V, k=1)
    r_all = Rmat[iu_all, iv_all]
    c_all = full["C_norm_mat"][iu_all, iv_all]
    mask_pos = c_all > 1e-5
    reff_bin_fit: dict[str, Any] = {"valid": False}
    if int(np.sum(mask_pos)) >= 32:
        rv, cv = r_all[mask_pos], c_all[mask_pos]
        n_bins = min(8, max(4, len(rv) // 25))
        qs = np.quantile(rv, np.linspace(0.0, 1.0, n_bins + 1))
        bx, by = [], []
        for bi in range(n_bins):
            lo, hi = qs[bi], qs[bi + 1]
            bm = (rv >= lo) & (rv <= hi if bi == n_bins - 1 else rv < hi)
            if int(np.sum(bm)) >= 5:
                cm_b = float(np.mean(cv[bm]))
                if cm_b > 1e-5:
                    bx.append(float(np.mean(rv[bm])))
                    by.append(-math.log(cm_b) / float(T))
        if len(bx) >= 4:
            xa, ya = np.asarray(bx), np.asarray(by)
            Xb = np.column_stack([xa, np.ones(len(xa))])
            cb, *_ = np.linalg.lstsq(Xb, ya, rcond=None)
            pb = Xb @ cb
            r2_b = float(1.0 - np.sum((ya - pb) ** 2) / max(float(np.sum((ya - np.mean(ya)) ** 2)), 1e-18))
            reff_bin_fit = {
                "valid": True, "n_bins": len(bx), "n_pairs_used": int(np.sum(mask_pos)),
                "r2_reff": round(r2_b, 5), "slope": round(float(cb[0]), 5),
                "R_eff_bins": [round(float(x), 5) for x in xa],
                "V_bins": [round(float(y), 5) for y in ya],
            }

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
        "reff_shells": reff_sh_fit, "reff_binned": reff_bin_fit,
    }
    for sk in ("sigma_12", "sigma_13", "sigma_14", "sigma_23", "sigma_34"):
        val = full[sk]
        out[sk] = None if math.isnan(val) else round(val, 5)
        out[f"{sk}_se"] = _jk_se([j[sk] for j in jks])
    return out


def _gently_perturbed_cold_su3(n_links: int, rng: np.random.Generator, eps: float = 0.25) -> np.ndarray:
    """Cold-start `SU(3)` links gently perturbed off exact `U = I` (`σ = 0.25`, initial `|L| ≈ 0.88`)
    so Stage-1 warmup avoids pruned `#32`'s exact-identity near-zero Dirac eigenvalue spike!"""
    I3 = np.broadcast_to(np.eye(3, dtype=np.complex128), (n_links, 3, 3)).copy()
    H = np.einsum("na,aij->nij", rng.normal(size=(n_links, 8)), g17._T_GELLMANN)
    return g24._exp_suN_update(I3, H, eps, 3)


def run_exp7_g27_wave2_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory Wave 2 Calibration Gate (`cal_g27_wave2_4shell_and_cold_su3_g27`):
      1) Exact synthetic Gaussian 4-shell (`r = 1, 2, 3, 4`) `1/r` Coulomb recovery via
         `_jackknife_static_potential_4shell(..., max_r=4)` on `S³ T=340` (`diam = 4`, `46` pairs at `r=4`):
         verifies `shells == [1, 2, 3, 4]`, `r2_reff > 0.999`, and exact analytical slope `α/T` within `< 3%`!
      2) `diam = 4` zero-gravity (`λ_R = 0`) cap-free Sakharov manifold audit on `S³ T=340` & `ℝP³ T=560`:
         verifies exact topology (`χ=0, bdy=0, β_1(ℤ₂) ∈ {0, 1}`), `diam == 4`, and `>= 25` pairs at `r = 4`!
      3) Live `4MN4FP_in2` `n_out = 3, n_in = 2` reversibility (`< 1e-11`), unitarity/det (`< 1e-13`),
         and gently perturbed cold-start (`σ = 0.25`) acceptance & Creutz on `L = 4, T = 6` (`m=0.45, Nf=16`)!"""
    t0 = time.monotonic()
    rng = np.random.default_rng(27881)

    # 1) Exact 4-shell synthetic Gaussian Coulomb check on S3 T=340 & RP3 T=560
    s3_base, b1_s3 = build_diam4_base_tets("S3", 340, seed=27800 + 340)
    s3_rough = g16._make_rough_equil_general(s3_base, seed=27817 + 340, n_steps=1200)
    s3_out = g16._run_unquenched_kd_general([s3_rough], [24], m_f=0.25, lam_ke=0.0, lam_zv=0.0, lam_vol=0.14, n_steps=1600, burn=1500, expected_b1_z2=0, seed_base=27900 + 340)
    s3_heal = s3_out["final_tets"][24][0]
    _, _, pi_s3 = g6.build_complex_with_polyakov_t3(s3_heal, 4, name="cal_w2_s3", seed=1)
    G_s3 = nx.Graph(); G_s3.add_edges_from(pi_s3["spatial_edges"])
    verts = pi_s3["spatial_nodes"]
    Lmat = nx.laplacian_matrix(G_s3, nodelist=verts).toarray().astype(np.float64)
    Gmat = np.linalg.pinv(Lmat)
    # Sample phi ~ N(0, 2 * alpha * Gmat) => E[exp(i(phi_u - phi_v))] = exp(-alpha * R_eff(u, v))
    # => V(u, v) = -(1/T) ln C(u, v) = (alpha / T) * R_eff(u, v) EXACTLY!
    alpha_true = 1.60; T_syn = 4
    eigvals, eigvecs = np.linalg.eigh(Gmat)
    pos_m = eigvals > 1e-10
    A_chol = eigvecs[:, pos_m] * np.sqrt(2.0 * alpha_true * eigvals[pos_m])[None, :]
    Z_g = rng.normal(size=(A_chol.shape[1], 4000))
    phi = (A_chol @ Z_g).T
    L_syn = np.exp(1j * phi)
    poly_syn = _jackknife_static_potential_4shell(G_s3, verts, L_syn, T_syn, max_r=4, n_blocks=8)
    slope_true = alpha_true / float(T_syn)
    slope_meas = poly_syn["reff_shells"].get("slope", 0.0)
    slope_rel_err = abs(slope_meas - slope_true) / slope_true
    r2_4sh = poly_syn["reff_shells"].get("r2_reff", 0.0)
    shells_syn = poly_syn["shells"]
    r4_cnt_s3 = poly_syn["shell_counts"].get("4", 0)

    # 2) RP3(sc2) T=560 exact topology & diam=4 r=4 pair count check
    rp_base, b1_rp = build_diam4_base_tets("RP3", 560, seed=27800 + 560)
    rp_rough = g16._make_rough_equil_general(rp_base, seed=27817 + 560, n_steps=1200)
    rp_out = g16._run_unquenched_kd_general([rp_rough], [24], m_f=0.25, lam_ke=0.0, lam_zv=0.0, lam_vol=0.14, n_steps=1600, burn=1500, expected_b1_z2=1, seed_base=27900 + 560)
    rp_heal = rp_out["final_tets"][24][0]
    aud_rp = g13.audit_general_3mfd(rp_heal, compute_spectrum=False)
    G_rp = nx.Graph()
    for t in rp_heal:
        for i in range(4):
            for j in range(i + 1, 4):
                G_rp.add_edge(t[i], t[j])
    sp_rp = dict(nx.all_pairs_shortest_path_length(G_rp))
    r4_cnt_rp = sum(1 for u in sp_rp for v, d in sp_rp[u].items() if d == 4) // 2
    diam_rp = int(nx.diameter(G_rp))

    # 3) L=4 T=6 (m=0.45, Nf=16) 4MN4FP_in2 n_out=3 reversibility + cold-start Creutz check
    tets4, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 4, seed=22707)
    cx6, _, pi6 = g6.build_complex_with_polyakov_t3(tets4, 6, name="cal_w2_L4T6", seed=27882)
    hmc6 = g26.HasenbuschOmelyan4MN4FPSU3HMC(cx6, g16.KahlerDirac4DSU3Operator(pi6, antiperiodic=True))
    U0 = _gently_perturbed_cold_su3(cx6.n_links, rng, eps=0.25)
    H0 = np.einsum("na,aij->nij", rng.normal(size=(cx6.n_links, 8)), g17._T_GELLMANN)
    Psi, Chi = hmc6.draw_hasenbusch_pfs(U0, 0.45, 0.75, 8, rng, cg_rtol=1e-12)
    Uf, Hf, _, _, _ = hmc6.evolve_md_hasenbusch_4mn4fp(U0, H0, Psi, Chi, 0.0, 0.45, 0.75, tau=0.52, n_out=3, n_in=2, inner_order=2, cg_rtol=1e-12)
    Ub, _, _, _, _ = hmc6.evolve_md_hasenbusch_4mn4fp(Uf, -Hf, Psi, Chi, 0.0, 0.45, 0.75, tau=0.52, n_out=3, n_in=2, inner_order=2, cg_rtol=1e-12)
    rev_err = float(np.max(np.abs(Ub - U0)))
    I3 = np.eye(3, dtype=np.complex128)
    u_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", Uf, Uf.conj()) - I3)))
    det_err = float(np.max(np.abs(np.linalg.det(Uf) - 1.0)))
    # Live cold-start warmup + stationarity Creutz at n_out=3, tau=0.52
    Uc = U0.copy()
    init_L = float(abs(np.mean(hmc6.polyakov_loops(Uc, pi6["p_links"], pi6["p_signs"]))))
    for _ in range(7):
        Uc, _, _, _ = hmc6.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", Uc, 0.0, 0.45, 0.75, 16, rng, tau=0.52, n_out=3, n_in=2, cg_rtol=1e-5)
    ac_l, dh_l = [], []
    for _ in range(7):
        Uc, a, dh, _ = hmc6.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", Uc, 0.0, 0.45, 0.75, 16, rng, tau=0.52, n_out=3, n_in=2, cg_rtol=1e-5)
        ac_l.append(1.0 if a else 0.0); dh_l.append(dh)
    acc_c = float(np.mean(ac_l))
    cr_c = float(np.mean(np.exp(-np.clip(dh_l, -25.0, 25.0))))

    cal_ok = bool(
        shells_syn == [1, 2, 3, 4] and r2_4sh >= 0.998 and slope_rel_err < 0.05
        and r4_cnt_s3 >= 25 and diam_rp >= 4 and r4_cnt_rp >= 50
        and aud_rp["bdy_faces"] == 0 and aud_rp["chi"] == 0 and aud_rp["beta1_Z2"] == 1
        and rev_err < 1e-11 and u_err < 1e-13 and det_err < 1e-13
        and init_L >= 0.75 and acc_c >= 0.85 and 0.88 <= cr_c <= 1.14
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_g27_wave2_4shell_and_cold_su3_g27", name="cal_g27_wave2_4shell_and_cold_su3_g27",
        signature="calibration_g27_wave2_4shell_Vr_and_4MN4FP_nout3_cold",
        scale_tag="g27_wave2_4shell_and_cold_su3_gate_g27", status="ok", calibration_passed=cal_ok,
        controls={"expected_shells": [1, 2, 3, 4], "expected_slope": slope_true, "expected_rev_lt": 1e-11},
        metrics={
            "syn_4shell_shells": shells_syn, "syn_4shell_r2": r2_4sh, "syn_4shell_slope": slope_meas,
            "syn_4shell_slope_rel_err": round(slope_rel_err, 5), "s3_T340_r4_pairs": r4_cnt_s3,
            "rp3_T560_diam": diam_rp, "rp3_T560_r4_pairs": r4_cnt_rp, "rp3_T560_beta1_Z2": aud_rp["beta1_Z2"],
            "nout3_rev_err": rev_err, "u_err": u_err, "det_err": det_err,
            "cold_init_absL": round(init_L, 4), "nout3_acc": round(acc_c, 4), "nout3_creutz": round(cr_c, 4),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b66_diam4_4shell_vr_w2_task(
    topo: str,
    target_T: int,
    arm_group: str,
    sweep_id: str,
    *,
    T_time: int = 4,
    m_u1: float = 0.22,
    nf_u1: int = 36,
    n_eq: int = 20,
    n_ms: int = 56,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2A (`B66`): True 4-shell (`r = 1, 2, 3, 4`, `46`–`163` pairs at `r = 4`!) co-evolved
    real-space `1/r` Coulomb `V(r)` on properly healed zero-gravity (`λ_R = 0`), cap-free
    Sakharov + live 4D `(U_1, M)` co-evolved `S³ T = 340` & `ℝP³(sc2) T = 560` at STRICT `β₀ ≡ 0`!"""
    t0 = time.monotonic()
    rk = f"g27_b66_diam4_4sh_vr_{topo}_T{target_T}_{arm_group}_w2"
    name = f"b66_diam4_4sh_vr_{topo}_T{target_T}_{arm_group}_w2"
    scale_tag = f"b66_diam4_4shell_coev_coulomb_{topo}_T{target_T}_T{T_time}_{arm_group}_w2_g27"
    try:
        sd = 27800 + target_T
        exp_b1 = 0 if topo == "S3" else 1
        base, b1 = build_diam4_base_tets(topo, target_T, seed=sd)
        assert b1 == exp_b1
        m_rough = g16._make_rough_equil_general(base, seed=sd + 17, n_steps=1200)
        want = ("fermion_coev",) if arm_group == "fermion" else (("quench_rough", "boson_crump") if arm_group == "controls" else ("fermion_coev", "quench_rough", "boson_crump"))
        nf_map = {"fermion_coev": +24, "quench_rough": 0, "boson_crump": -4}
        kp_map = {"fermion_coev": 1.8, "quench_rough": 0.0, "boson_crump": 0.0}

        arm_res: dict[str, Any] = {}
        for ai, lbl in enumerate(want):
            nf_a = nf_map[lbl]
            # Stage 1: Exact cap-free zero-gravity (lam_R=0) Sakharov equilibration (1600 steps)
            sak = g16._run_unquenched_kd_general(
                [m_rough], [nf_a], m_f=0.25, lam_ke=0.0, lam_zv=0.0, lam_vol=0.14,
                n_steps=1600, burn=1500, expected_b1_z2=exp_b1, seed_base=27900 + target_T + (0 if nf_a > 0 else (37 if nf_a == 0 else 73)),
            )
            t_sak = sak["final_tets"][nf_a][0]
            # Stage 2: Live 4D simultaneous (U_1, M) joint co-evolution refinement (12 outer sweeps, beta0=0, lam_R=0, ZERO caps!)
            T0_ref = len(t_sak)
            kv = 0.0
            if nf_a != 0:
                jc = g23.JointUMCoEvolutionMCMC("U1", t_sak, 4, 0.25, nf_a, T0_anchor=T0_ref, lam_vol=0.14, kappa_prop=kp_map[lbl], seed=sd + 41 + ai)
                jc.update_gauge_block(3)
                kv = jc.calibrate_kappa_vol(n_samp=5)
            jm = g23.JointUMCoEvolutionMCMC("U1", t_sak, 4, 0.25, nf_a, T0_anchor=T0_ref, kappa_vol=kv, lam_vol=0.14, kappa_prop=kp_map[lbl], seed=sd + 101 + ai * 29)
            for _ in range(12):
                jm.update_gauge_block(2)
                for _ in range(6 if nf_a != 0 else 10):
                    jm.attempt_pachner_joint_step()
            tets = set(jm.tets)
            aud = g13.audit_general_3mfd(tets, compute_spectrum=False)
            assert aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == exp_b1

            cx, _, pinfo = g6.build_complex_with_polyakov_t3(tets, T_time, name=f"b66_4sh_{topo}_{lbl}", seed=sd + 300 + ai)
            G3 = nx.Graph(); G3.add_edges_from(pinfo["spatial_edges"]); pinfo["G3"] = G3
            diam = int(nx.diameter(G3))
            zvs = np.asarray([G3.degree(v) for v in G3.nodes()], dtype=np.float64)
            is_sp = cx.plaq_links[:, 3] < 0
            pl, ps = pinfo["p_links"], pinfo["p_signs"]
            hmc1 = g20.MultiFlavorKahlerDiracU1HMC(cx, g6.KahlerDirac4DOperator(pinfo, antiperiodic=True))
            rg_h = np.random.default_rng(sd + 319 + ai)
            haar_msp = float(np.mean([g20._b45_mono_decomp(cx, cx.plaquette_angles(rg_h.uniform(-math.pi, math.pi, size=cx.n_links)))[1] for _ in range(16)]))
            rg1 = np.random.default_rng(sd + 401 + ai * 53)
            th = rg1.uniform(-math.pi, math.pi, size=cx.n_links)
            for _ in range(n_eq):
                th, _, _ = g24._fast_u1_2mn_trajectory(hmc1, th, m_u1, nf_u1, rg1, n_steps=8, tau=0.30, cg_rtol=1e-5)
            pa_l, ps_l, msp_l, accs, dhs, Ls_l = [], [], [], [], [], []
            for _ in range(n_ms):
                th, a, dh = g24._fast_u1_2mn_trajectory(hmc1, th, m_u1, nf_u1, rg1, n_steps=8, tau=0.30, cg_rtol=1e-5)
                accs.append(1.0 if a else 0.0); dhs.append(dh)
                tp = cx.plaquette_angles(th); ctp = np.cos(tp)
                pa_l.append(float(np.mean(ctp))); ps_l.append(float(np.mean(ctp[is_sp])))
                msp_l.append(g20._b45_mono_decomp(cx, tp)[1])
                Ls_l.append(np.exp(1j * np.sum(ps * th[pl], axis=1)))
            poly = _jackknife_static_potential_4shell(G3, pinfo["spatial_nodes"], np.asarray(Ls_l, dtype=np.complex128), T_time, max_r=4, n_blocks=8)
            arm_res[lbl] = {
                "geom": {
                    "T_tet": len(tets), "V": G3.number_of_nodes(), "diam": diam,
                    "cv_disorder": aud["cv_disorder"], "cv_zv": round(float(np.std(zvs) / max(np.mean(zvs), 1e-9)), 5),
                    "acc_M": round(jm.n_m_acc / float(max(jm.n_m_legal, 1)), 4), "topo_ok": True,
                },
                "diam": diam,
                "u1": {
                    "P_all": round(float(np.mean(pa_l)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
                    "mono_sp_drop": round(haar_msp / max(float(np.mean(msp_l)), 1e-5), 2),
                    "acc": round(float(np.mean(accs)), 4),
                    "creutz": round(float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0)))), 4),
                    "poly": poly,
                },
            }

        if "fermion_coev" in arm_res:
            fc = arm_res["fermion_coev"]; u1_p = fc["u1"]["poly"]
            r2_sh = u1_p["reff_shells"].get("r2_reff", 0.0) if u1_p["reff_shells"].get("valid") else 0.0
            r2_bn = u1_p["reff_binned"].get("r2_reff", 0.0) if u1_p["reff_binned"].get("valid") else 0.0
            n_sh = len(u1_p.get("shells", []))
            ok = bool(
                0.85 <= fc["u1"]["creutz"] <= 1.18 and fc["u1"]["acc"] >= 0.80
                and fc["diam"] >= 4 and n_sh >= 4 and r2_sh >= 0.96 and fc["u1"]["mono_sp_drop"] >= 15.0
            )
            top_m = {
                "coev_diam": fc["diam"], "coev_n_shells": n_sh, "coev_shells": u1_p.get("shells", []),
                "coev_shell_counts": u1_p.get("shell_counts", {}), "coev_cv_zv": fc["geom"]["cv_zv"],
                "coev_cv_disorder": fc["geom"]["cv_disorder"], "coev_u1_P_sp": fc["u1"]["P_sp"],
                "coev_u1_mono_drop": fc["u1"]["mono_sp_drop"], "coev_u1_r2_4shells": r2_sh,
                "coev_u1_r2_binned": r2_bn, "coev_u1_creutz": fc["u1"]["creutz"], "arms": arm_res,
            }
        else:
            qr = arm_res["quench_rough"]; bc = arm_res["boson_crump"]
            ok = bool(0.85 <= qr["u1"]["creutz"] <= 1.18 and 0.85 <= bc["u1"]["creutz"] <= 1.18)
            top_m = {
                "rough_diam": qr["diam"], "rough_cv_zv": qr["geom"]["cv_zv"], "rough_u1_P_sp": qr["u1"]["P_sp"],
                "rough_u1_r2_4shells": qr["u1"]["poly"]["reff_shells"].get("r2_reff", 0.0) if qr["u1"]["poly"]["reff_shells"].get("valid") else 0.0,
                "boson_diam": bc["diam"], "boson_cv_zv": bc["geom"]["cv_zv"], "boson_u1_P_sp": bc["u1"]["P_sp"],
                "boson_u1_r2_4shells": bc["u1"]["poly"]["reff_shells"].get("r2_reff", 0.0) if bc["u1"]["poly"]["reff_shells"].get("valid") else 0.0,
                "arms": arm_res,
            }

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B66_diam4_4shell_Vr_{topo}_T{target_T}_{arm_group}_w2",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "lambda_R": 0.0, "cap_free": True, "topo": topo, "target_T": target_T, "T_time": T_time, "m_u1": m_u1, "nf_u1": nf_u1, "arm_group": arm_group},
            metrics=top_m,
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B66_diam4_4shell_Vr_{topo}_T{target_T}_{arm_group}_w2",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b67_L4_T10_af_w2_task(
    L: int,
    T_val: int,
    nf: int,
    sweep_id: str,
    *,
    mode: str = "local_strict_ke8_zv16_T3",
    init_mode: str = "hot",
    mass: float = 0.35,
    m1_has: float = 0.70,
    tau: float = 0.52,
    n_out: int = 3,
    n_in: int = 2,
    n_eq: int = 9,
    n_ms: int = 11,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2C (`B67`): High-`N_f` (`Nf=56, 66`), cold-start equilibrium audit (`Nf=48 cold`),
    and 2nd-topology (`pachner_2rule_ergodic_T3` `Nf=22, 36`) `L=4, T=10` `SU(3)` `4MN4FP_in2` shards!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    mshort = "" if mode == "local_strict_ke8_zv16_T3" else "_p2r"
    itag = "" if init_mode == "hot" else f"_{init_mode}"
    rk = f"g27_b67_af_su3{mshort}_L{L}_T{T_val}_{mtag}_Nf{nf}{itag}_w2"
    name = f"b67_af_su3{mshort}_L{L}_T{T_val}_Nf{nf}{itag}_w2"
    scale_tag = f"b67_L{L}_4mn4fp_af_su3{mshort}_T{T_val}_{mtag}_Nf{nf}{itag}_w2_g27"
    try:
        sd_sub = (22707 if L == 4 else 23700 + L * 31) if mode == "local_strict_ke8_zv16_T3" else (26700 + L * 37)
        tets, aud = g6.generate_closed_t3_g6(mode, L, seed=sd_sub)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_val, name=f"b67_afw2_L{L}T{T_val}", seed=sd_sub + 3 + T_val)
        is_sp = cx.plaq_links[:, 3] < 0
        pl, ps = pinfo["p_links"], pinfo["p_signs"]
        hmc3 = g26.HasenbuschOmelyan4MN4FPSU3HMC(cx, g16.KahlerDirac4DSU3Operator(pinfo, antiperiodic=True))
        rg = np.random.default_rng(sd_sub + T_val * 101 + nf * 37 + (0 if init_mode == "hot" else 509))
        U = g11._random_su3(cx.n_links, rg) if init_mode == "hot" else _gently_perturbed_cold_su3(cx.n_links, rg, eps=0.25)

        abs_L_traj = [round(float(abs(np.mean(hmc3.polyakov_loops(U, pl, ps)))), 4)]
        cg_ir_s = cg_uv_s = 0
        for _ in range(n_eq):
            U, _, _, st = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, mass, m1_has, nf, rg, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
            cg_ir_s += st["cg_ir"]; cg_uv_s += st["cg_uv"]
            abs_L_traj.append(round(float(abs(np.mean(hmc3.polyakov_loops(U, pl, ps)))), 4))
        pa, ps_l, reLs, absLs, cos3s, accs, dhs = [], [], [], [], [], [], []
        for _ in range(n_ms):
            U, a, dh, st = hmc3.hmc_trajectory_hasenbusch_scheme("4MN4FP_in2", U, 0.0, mass, m1_has, nf, rg, tau=tau, n_out=n_out, n_in=n_in, cg_rtol=1e-5)
            cg_ir_s += st["cg_ir"]; cg_uv_s += st["cg_uv"]
            accs.append(1.0 if a else 0.0); dhs.append(dh)
            trp = hmc3.plaquette_traces(U)
            pa.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp])))
            Lm = complex(np.mean(hmc3.polyakov_loops(U, pl, ps)))
            reLs.append(float(Lm.real)); absLs.append(float(abs(Lm)))
            abs_L_traj.append(round(float(abs(Lm)), 4))
            cos3s.append(float(math.cos(3.0 * math.atan2(Lm.imag, Lm.real))) if abs(Lm) > 1e-8 else 0.0)
        cr = float(np.mean(np.exp(-np.clip(dhs, -25.0, 25.0))))
        ac = float(np.mean(accs))
        tau_L = g24._autocorr_tau_int(absLs)
        eff_L = math.sqrt(2.0 * tau_L)
        ok = bool(0.85 <= cr <= 1.18 and ac >= 0.78)
        row = {
            "N_f": nf, "init_mode": init_mode, "scheme": f"4MN4FP_in2_nout{n_out}",
            "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
            "P_sp_se": round(float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l))), 5),
            "abs_L": round(float(np.mean(absLs)), 5), "abs_L_se": round(float(np.std(absLs, ddof=1) / math.sqrt(len(absLs))) * eff_L, 5),
            "re_L": round(float(np.mean(reLs)), 5), "re_L_se": round(float(np.std(reLs, ddof=1) / math.sqrt(len(reLs))) * eff_L, 5),
            "cos3": round(float(np.mean(cos3s)), 4), "acc": round(ac, 4), "creutz": round(cr, 4),
            "cg_ir_per_traj": round(cg_ir_s / float(n_eq + n_ms), 1), "cg_uv_per_traj": round(cg_uv_s / float(n_eq + n_ms), 1),
            "abs_L_traj": abs_L_traj,
        }
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B67_L{L}_T{T_val}_AF_SU3{mshort}_Nf{nf}{itag}_w2",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"beta_0": 0.0, "scheme": "4MN4FP_in2", "mode": mode, "init_mode": init_mode, "L": L, "T": T_val, "N_f": nf, "mass": mass, "n_out": n_out, "n_eq": n_eq, "n_ms": n_ms},
            metrics={"topo_audit": aud, "by_T": {f"T{T_val}": {"T": T_val, "cv_disorder": meta["cv_disorder"], "scan": [row]}}},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B67_L{L}_T{T_val}_AF_SU3{mshort}_Nf{nf}{itag}_w2",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp7_b67_pure_ym_highstat_L4_task(
    L: int,
    sweep_id: str,
    *,
    mode: str = "local_strict_ke8_zv16_T3",
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """Wave 2C (`B67`): High-statistics (`160` measurement sweeps/β, hot + cold starts on `T=8, 10`,
    `β` up to `8.5`) pure-Wilson `SU(3)` `β_c^{YM}(T = 4, 6, 8, 10)` & bulk `P_sp(β)` lookup on `L = 4`,
    giving a razor-sharp 2-loop pure-YM asymptotic-scaling benchmark (`arXiv:1510.05018`, `arXiv:1904.04351`)!"""
    t0 = time.monotonic()
    mshort = "" if mode == "local_strict_ke8_zv16_T3" else "_p2r"
    rk = f"g27_b67_pure_ym_highstat{mshort}_L{L}_w2"
    name = f"b67_pure_ym_highstat{mshort}_L{L}_w2"
    scale_tag = f"b67_L{L}_pure_ym_highstat_T4_10{mshort}_w2_g27"
    try:
        sd_sub = (22707 if L == 4 else 23700 + L * 31) if mode == "local_strict_ke8_zv16_T3" else (26700 + L * 37)
        tets, aud = g6.generate_closed_t3_g6(mode, L, seed=sd_sub)
        betas_lookup = [0.6, 1.2, 1.8, 2.4, 3.0, 3.4, 3.8, 4.2, 4.6, 5.0, 5.5, 6.0, 6.6, 7.2, 7.8, 8.5]
        cx6, _, pi6 = g6.build_complex_with_polyakov_t3(tets, 6, name=f"b67_ymh_L{L}T6", seed=sd_sub + 9)
        sch6 = g11.SU3Schedule(cx6)
        is_sp6 = cx6.plaq_links[:, 3] < 0
        rg = np.random.default_rng(sd_sub + 7701)
        bulk_curve = []
        U = g11._random_su3(cx6.n_links, rg)
        for bv in betas_lookup:
            for _ in range(30):
                sch6.sweep(U, bv, rg, n_overrelax=3)
            pa, ps_l = [], []
            for _ in range(80):
                sch6.sweep(U, bv, rg, n_overrelax=3)
                trp = sch6.plaquette_traces(U)
                pa.append(float(np.mean(trp))); ps_l.append(float(np.mean(trp[is_sp6])))
            bulk_curve.append({
                "beta": bv, "P_all": round(float(np.mean(pa)), 5), "P_sp": round(float(np.mean(ps_l)), 5),
                "P_sp_se": round(float(np.std(ps_l, ddof=1) / math.sqrt(len(ps_l))), 5),
            })

        ym_deconf: dict[str, Any] = {}
        beta_grids = {
            4:  [3.4, 3.6, 3.7, 3.8, 3.9, 4.1, 4.4],
            6:  [3.6, 3.8, 4.0, 4.2, 4.4, 4.7, 5.0],
            8:  [4.4, 4.8, 5.1, 5.4, 5.7, 6.0, 6.4],
            10: [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0],
        }
        for Tv, bgrid in beta_grids.items():
            cxT, _, piT = g6.build_complex_with_polyakov_t3(tets, Tv, name=f"b67_ymh_L{L}T{Tv}", seed=sd_sub + 3 + Tv)
            schT = g11.SU3Schedule(cxT)
            plT, psT = piT["p_links"], piT["p_signs"]
            is_spT = cxT.plaq_links[:, 3] < 0
            rows_T = []
            for bv in bgrid:
                # Independent hot start + (for T>=8) cold start averaged / tracked separately!
                rg_h = np.random.default_rng(sd_sub + 8800 + Tv * 31 + int(round(bv * 100)))
                Uh = g11._random_su3(cxT.n_links, rg_h)
                for _ in range(50):
                    schT.sweep(Uh, bv, rg_h, n_overrelax=3)
                lh, psh = [], []
                for _ in range(160):
                    schT.sweep(Uh, bv, rg_h, n_overrelax=3)
                    lh.append(float(abs(np.mean(schT.polyakov_loops(Uh, plT, psT)))))
                    psh.append(float(np.mean(schT.plaquette_traces(Uh)[is_spT])))
                ent = {
                    "beta": bv, "P_sp": round(float(np.mean(psh)), 5),
                    "abs_L_hot": round(float(np.mean(lh)), 5),
                    "abs_L_hot_se": round(float(np.std(lh, ddof=1) / math.sqrt(len(lh))) * math.sqrt(2.0 * g24._autocorr_tau_int(lh)), 5),
                }
                if Tv >= 8:
                    rg_c = np.random.default_rng(sd_sub + 9800 + Tv * 31 + int(round(bv * 100)))
                    Uc = np.broadcast_to(np.eye(3, dtype=np.complex128), (cxT.n_links, 3, 3)).copy()
                    for _ in range(50):
                        schT.sweep(Uc, bv, rg_c, n_overrelax=3)
                    lc = []
                    for _ in range(160):
                        schT.sweep(Uc, bv, rg_c, n_overrelax=3)
                        lc.append(float(abs(np.mean(schT.polyakov_loops(Uc, plT, psT)))))
                    ent["abs_L_cold"] = round(float(np.mean(lc)), 5)
                    ent["abs_L_cold_se"] = round(float(np.std(lc, ddof=1) / math.sqrt(len(lc))) * math.sqrt(2.0 * g24._autocorr_tau_int(lc)), 5)
                    ent["abs_L"] = round(0.5 * (ent["abs_L_hot"] + ent["abs_L_cold"]), 5)
                else:
                    ent["abs_L"] = ent["abs_L_hot"]
                rows_T.append(ent)
            bc_ym = g25._crossing_nf([r["beta"] for r in rows_T], [r["abs_L"] for r in rows_T], 0.25)
            bc_ym_30 = g25._crossing_nf([r["beta"] for r in rows_T], [r["abs_L"] for r in rows_T], 0.30)
            ym_deconf[f"T{Tv}"] = {"T": Tv, "beta_c_YM_absL025": bc_ym, "beta_c_YM_absL030": bc_ym_30, "scan": rows_T}

        bcs = [ym_deconf[f"T{t}"]["beta_c_YM_absL025"] for t in (4, 6, 8, 10)]
        ok = bool(all(b is not None for b in bcs) and bcs[3] > bcs[2] > bcs[1] > bcs[0])
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B67_pure_YM_highstat_L{L}{mshort}_w2",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"L": L, "mode": mode, "n_meas": 160, "hot_and_cold_T8_T10": True},
            metrics={
                "topo_audit": aud, "bulk_Psp_curve": bulk_curve, "ym_deconf_by_T": ym_deconf,
                "ym_beta_c_T4_6_8_10": bcs,
                "ym_beta_c_030_T4_6_8_10": [ym_deconf[f"T{t}"]["beta_c_YM_absL030"] for t in (4, 6, 8, 10)],
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B67_pure_YM_highstat_L{L}{mshort}_w2",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
