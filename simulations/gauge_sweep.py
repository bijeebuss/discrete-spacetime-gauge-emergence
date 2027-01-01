#!/usr/bin/env python3
"""Track 1 — Reusable, Resumable Multi-Core Discrete-Spacetime Gauge & Matter Sweep Runner.

Implements the Track 1 gauge, Hodge-Laplacian, Kähler–Dirac fermion, Regge gravity,
pure-emergence holonomy, and simultaneous Standard Model co-evolution experiments:
  - exp1_holonomy_fibration        : Discrete Voronoi-fibration & multiway diamond holonomy
  - exp2_branchial_rg_flow         : Branchial-vs-spatial coarse-graining RG flow & MI decay
  - exp3_topological_charges_green : Gapless transverse Hodge-1 modes, Coulomb vs Yukawa, H^1 lifetimes
  - exp4_compact_u1_lgt            : Compact U(1) Wilson LGT & dynamical geometry on 3+1D simplicial complexes
  - exp5_foliation_invariance_audit: Observer/foliation sensitivity (OSI, boost tilt, ANOVA) vs Minkowski control
  - exp6_su2_vs_u1_lgt             : Non-Abelian SU(2) & SU(3) confinement vs Abelian U(1) Coulomb separation
  - exp7_kahler_dirac_u1           : Live unquenched Kähler–Dirac HMC (U(1), SU(2), SU(3), & joint SM co-evolution)
  - exp8_emergent_multiway_gauge   : Zero-dial pure-emergence non-Abelian holonomy & Gross–Neveu solitons

Run inside Docker (zero host package installs; single-threaded BLAS):
  docker build -f docker/Dockerfile.playground -t discrete-spacetime-sim:v1 .
  docker run --rm -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -v "$PWD:/workspace" discrete-spacetime-sim:v1 \
    python3 /workspace/simulations/gauge_sweep.py \
      --profile gauge-005 --sweep-id gauge-005 --workers 8 \
      --ledger /workspace/repro_out/gauge_results.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE / "simulations"))

from gauge_lib import common as cm  # noqa: E402
from gauge_lib import exp1_holonomy, exp2_branchial, exp3_hodge, exp4_lgt, exp5_foliation, exp6_su2_lgt  # noqa: E402
from gauge_lib.sweeps import exp_gauge005, exp_gauge006, exp_gauge007, exp_gauge008, exp_gauge009, exp_gauge010, exp_gauge011, exp_gauge012, exp_gauge013, exp_gauge014, exp_gauge015, exp_gauge016, exp_gauge017, exp_gauge018, exp_gauge019, exp_gauge020, exp_gauge021, exp_gauge022, exp_gauge023, exp_gauge024, exp_gauge025, exp_gauge026, exp_gauge027, exp_gauge028  # noqa: E402

EXP_ALIASES = {
    "exp1": "exp1_holonomy_fibration",
    "exp1_holonomy_fibration": "exp1_holonomy_fibration",
    "exp2": "exp2_branchial_rg_flow",
    "exp2_branchial_rg_flow": "exp2_branchial_rg_flow",
    "exp3": "exp3_topological_charges_green",
    "exp3_topological_charges_green": "exp3_topological_charges_green",
    "exp4": "exp4_compact_u1_lgt",
    "exp4_compact_u1_lgt": "exp4_compact_u1_lgt",
    "exp5": "exp5_foliation_invariance_audit",
    "exp5_foliation_invariance_audit": "exp5_foliation_invariance_audit",
    "exp6": "exp6_su2_vs_u1_lgt",
    "exp6_su2_vs_u1_lgt": "exp6_su2_vs_u1_lgt",
    "exp7": "exp7_kahler_dirac_u1",
    "exp7_kahler_dirac_u1": "exp7_kahler_dirac_u1",
    "exp8": "exp8_emergent_multiway_gauge",
    "exp8_emergent_multiway_gauge": "exp8_emergent_multiway_gauge",
}

ALL_EXPS = [
    "exp1_holonomy_fibration",
    "exp2_branchial_rg_flow",
    "exp3_topological_charges_green",
    "exp4_compact_u1_lgt",
    "exp5_foliation_invariance_audit",
    "exp6_su2_vs_u1_lgt",
    "exp7_kahler_dirac_u1",
    "exp8_emergent_multiway_gauge",
]


def _write_record(fh: Any, rec: dict[str, Any], existing: set[tuple[str, str, str]]) -> None:
    fh.write(json.dumps(rec, sort_keys=False) + "\n")
    fh.flush()
    existing.add((str(rec["rule_key"]), str(rec["exp_id"]), str(rec["scale_tag"])))


def _run_calibrations(
    selected_exps: list[str],
    sweep_id: str,
    ledger_path: Path,
    existing: set[tuple[str, str, str]],
    force: bool,
) -> dict[str, bool]:
    """Run mandatory calibration controls for each selected experiment and return pass status."""
    cal_pass: dict[str, bool] = {e: True for e in selected_exps}

    # First check if a passing calibration already exists in ledger (when not --force)
    if not force and ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("rule_key") == "cal_4d_torus_L4_5_6" and r.get("exp_id") == "exp4_compact_u1_lgt":
                cal_pass["exp4_compact_u1_lgt"] = bool(r.get("calibration_passed", False))
            if r.get("rule_key") == "cal_su2_4d_torus_L4_5_6" and r.get("exp_id") == "exp6_su2_vs_u1_lgt":
                cal_pass["exp6_su2_vs_u1_lgt"] = bool(r.get("calibration_passed", False))
            if r.get("rule_key") == "cal_su2_vs_u1_freudenthal_L4_5" and r.get("exp_id") == "exp6_su2_vs_u1_lgt":
                cal_pass["exp6_su2_vs_u1_lgt"] = cal_pass.get("exp6_su2_vs_u1_lgt", True) and bool(r.get("calibration_passed", False))
            if r.get("rule_key") == "cal_kd_fermion_freudenthal_3p1d" and r.get("exp_id") == "exp7_kahler_dirac_u1":
                cal_pass["exp7_kahler_dirac_u1"] = bool(r.get("calibration_passed", False))
            if r.get("rule_key") in ("cal_exp8A_flat_commuting", "cal_exp8A_nonabelian_twist") and r.get("scale_tag") == "untruncated_samepatch_steps3_g8":
                cal_pass["exp8_emergent_multiway_gauge"] = cal_pass.get("exp8_emergent_multiway_gauge", True) and bool(r.get("calibration_passed", False))
            if r.get("rule_key") == "cal_exp8B_bargmann_gauge_and_monopole" and r.get("exp_id") == "exp8_emergent_multiway_gauge":
                cal_pass["exp8_emergent_multiway_gauge"] = cal_pass.get("exp8_emergent_multiway_gauge", True) and bool(r.get("calibration_passed", False))

    cal_dispatch = {
        "exp1_holonomy_fibration": (["cal_torus_2d_12x12", "cal_torus_3d_6x6x6"], "k1_flat_calibration", exp1_holonomy.run_exp1_calibration),
        "exp2_branchial_rg_flow": (["cal_grid_product_12x12"], "k1to3_exact_fixed_point", exp2_branchial.run_exp2_calibration),
        "exp3_topological_charges_green": (["cal_torus_3d_L6_8_10", "cal_torus_2d_L20"], None, exp3_hodge.run_exp3_calibration),
        "exp4_compact_u1_lgt": (["cal_4d_torus_L4_5_6", "cal_3d_torus_L8_10"], None, exp4_lgt.run_exp4_calibration),
        "exp5_foliation_invariance_audit": (["cal_minkowski_2d", "cal_minkowski_3d"], "N400_900_1800", exp5_foliation.run_exp5_calibration),
        "exp6_su2_vs_u1_lgt": (["cal_su2_4d_torus_L4_5_6", "cal_su2_vs_u1_freudenthal_L4_5"], None, exp6_su2_lgt.run_exp6_calibration),
        "exp7_kahler_dirac_u1": (["cal_kd_fermion_freudenthal_3p1d"], "L3_T4_kd_fermion_gate_g6", exp_gauge006.run_exp7_kd_calibration),
        "exp8_emergent_multiway_gauge": (["cal_exp8A_flat_commuting", "cal_exp8A_nonabelian_twist"], "untruncated_samepatch_steps3_g8", exp_gauge008.run_exp8_calibrations),
    }

    with ledger_path.open("a", encoding="utf-8") as fh:
        for exp_id in selected_exps:
            rks, stag, fn = cal_dispatch[exp_id]
            already = all(
                any(k[0] == rk and k[1] == exp_id and (stag is None or k[2] == stag) for k in existing)
                for rk in rks
            )
            if already and not force:
                print(f"  [cal] {exp_id}: already calibrated in ledger (pass={cal_pass[exp_id]})", flush=True)
                continue
            print(f"  [cal] Running calibration controls for {exp_id}...", flush=True)
            recs = fn(sweep_id)
            all_ok = True
            for rec in recs:
                key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                if force or key not in existing:
                    _write_record(fh, rec, existing)
                ok = bool(rec.get("calibration_passed", False))
                all_ok = all_ok and ok
                print(
                    f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} "
                    f"({rec['elapsed_s']:.1f}s) metrics={_brief_cal_metrics(rec)}",
                    flush=True,
                )
            cal_pass[exp_id] = all_ok
    return cal_pass


def _brief_cal_metrics(rec: dict[str, Any]) -> str:
    m = rec.get("metrics", {})
    ei = rec.get("exp_id")
    if ei == "exp7_kahler_dirac_u1" and "syn_coulomb" in m and "tight_RP3_ne240_null" in m:
        sc = m["syn_coulomb"]; sd = m["syn_debye_m150"]; tn = m["tight_RP3_ne240_null"]
        return (
            f"B69 cal: Coul(r2={sc['r2_4sh']}, a={sc['alpha_global']}, L/S={sc['L_over_S_34_12']}, mD={sc['debye']['m_D_fit']}) | "
            f"Deb1.5(L/S={sd['L_over_S_34_12']}, mD={sd['debye']['m_D_fit']}, dAIC={sd['debye']['dAIC_debye_minus_coulomb']}) | "
            f"RP3Null(Cr={tn['creutz_U1']}/{tn['creutz_SU2']}/{tn['creutz_SU3']}) | S3rj={m['unlocked_S3_rj_rev_err']:.1e}"
        )
    if ei == "exp7_kahler_dirac_u1" and "polyakov_uv_perimeter_cancel_err" in m and "L4_T10_SU3_Nf38_cold_nout4_creutz" in m:
        return (
            f"B70 cal: uvCanc={m['polyakov_uv_perimeter_cancel_err']:.1e}, mats10={m['L4_T10_matsubara_err']:.1e}, "
            f"revT6={m['L4_T6_Nf12_rev_err']:.1e}, T6Nf12(acc={m['L4_T6_Nf12_acc']}, cr={m['L4_T6_Nf12_creutz']}), "
            f"U1Nf36(Ps={m['L4_T10_U1_Nf36_P_sp']}, cr={m['L4_T10_U1_Nf36_creutz']}), "
            f"T10Nf38c(acc={m['L4_T10_SU3_Nf38_cold_nout4_acc']}, cr={m['L4_T10_SU3_Nf38_cold_nout4_creutz']})"
        )
    if ei == "exp7_kahler_dirac_u1" and "full1gen_S3_T88" in m and "diam4_check" in m:
        s3 = m["full1gen_S3_T88"]; rp = m["full1gen_RP3_T96"]; d4 = m["diam4_check"]
        return (
            f"B66 cal: S3_T88(ginv={s3['ginv_err']:.1e}, z6={s3['z6_ld_err']:.1e}, rj={s3['rj_rev_err']:.1e}) | "
            f"RP3_T96(ginv={rp['ginv_err']:.1e}, z6={rp['z6_ld_err']:.1e}, rj={rp['rj_rev_err']:.1e}) | "
            f"uR_fd={max(m['uR_fd_errs']):.1e}, casCr={m['cascade_n120_u1_creutz']}, diam4={ {k: v['diam'] for k, v in d4.items()} }"
        )
    if ei == "exp7_kahler_dirac_u1" and "ym_2loop_ratio_51_121_err" in m and "L4_T10_matsubara_err" in m:
        return (
            f"B67 cal: 51/121={m['ym_2loop_ratio_51_121_err']:.1e}, mats10={m['L4_T10_matsubara_err']:.1e}, "
            f"revT6={m['L4_T6_4mn4fp_in2_rev_err']:.1e}, T6(acc={m['L4_T6_acc']}, cr={m['L4_T6_creutz']}), "
            f"T10(acc={m['L4_T10_acc']}, cr={m['L4_T10_creutz']})"
        )
    if ei == "exp7_kahler_dirac_u1" and "Bifund_Tong_Z6" in m and "Bifund_LeptonBreak" in m:
        sz, sb = m["Bifund_Tong_Z6"], m["Bifund_LeptonBreak"]
        return (
            f"B63 Bifund SM cal: Z6(w6={sz['w6_unit_err']:.1e}, z6ld={sz['z6_ld_delta']:.1e}, fd={max(sz['fd_qL_ferm']):.1e}, rj={sz['rj_rev_err']:.1e}, cr={sz['creutz_u1']}/{sz['creutz_su2']}/{sz['creutz_su3']}) | "
            f"Break(z6d={sb['z6_ld_delta']:.2e}, fd={max(sb['fd_qL_ferm']):.1e}, rj={sb['rj_rev_err']:.1e}, cr={sb['creutz_u1']}/{sb['creutz_su2']}/{sb['creutz_su3']})"
        )
    if ei == "exp7_kahler_dirac_u1" and "has_4mn_halving_ratio" in m and "L4_m010_cold_creutz" in m:
        return (
            f"B64 4MN4FP+L4 cal: rev={m['rev_single_4mn']:.1e}/{m['rev_has_4mn']:.1e}, "
            f"halving(4MN={m['single_4mn_halving_ratio']}x, Has4MN={m['has_4mn_halving_ratio']}x, 2MN={m['single_2mn_halving_ratio']}x), "
            f"live4MN(acc={m['live_4mn_acc']}, cr={m['live_4mn_creutz']}), L4m010(acc={m['L4_m010_cold_acc']}, cr={m['L4_m010_cold_creutz']})"
        )
    if ei == "exp7_kahler_dirac_u1" and "SM_liberated_111" in m and "SM_tong_Z6_m236" in m:
        s1, sz = m["SM_liberated_111"], m["SM_tong_Z6_m236"]
        return f"B60 Triple SM cal: 111(fd={max(s1['fd_ferm_th'],s1['fd_ferm_u2'],s1['fd_ferm_u3']):.1e}, rj={s1['rj_rev_err']:.1e}, cr={s1['creutz_u1']}/{s1['creutz_su2']}/{s1['creutz_su3']}) | Z6(z6ld={sz['z6_ld_err']:.1e}, z6avg={sz['z6_avg_vanish_err']:.1e}, rj={sz['rj_rev_err']:.1e}, cr={sz['creutz_u1']}/{sz['creutz_su2']}/{sz['creutz_su3']})"
    if ei == "exp7_kahler_dirac_u1" and "m015_fd_ir_err" in m and "T8_m035_Nf24_creutz" in m:
        return f"B60+B61 cal: deepCr={m['deep_u1xsu3_creutz_u1']}/{m['deep_u1xsu3_creutz_su3']}, m015(fd={m['m015_fd_ir_err']:.1e}, rev={m['m015_rev_err']:.1e}, coldAcc={m['m015_cold_acc']}, coldCr={m['m015_cold_creutz']}), T8Cr={m['T8_m035_Nf24_creutz']}"
    if ei == "exp7_kahler_dirac_u1" and "has_cov_identity_err" in m and "cold_U_I_creutz" in m:
        return f"B57 Has+2MN cal: fd={m['fd_ir_err']:.1e}, rev={m['rev_U_err']:.1e}, cov={m['has_cov_identity_err']:.1e}, coldAcc={m['cold_U_I_acc']}, coldCr={m['cold_U_I_creutz']}, dP={m['dist_diff']}"
    if ei == "exp7_kahler_dirac_u1" and "U1xSU2" in m and "U1xSU3" in m:
        u2, u3 = m["U1xSU2"], m["U1xSU3"]
        return f"B57 Prod cal: U1xSU2(ginv={u2['ginv_err']:.1e}, rj={u2['rj_rev_err']:.1e}, cr={u2['creutz_u1']}/{u2['creutz_suN']}) | U1xSU3(ginv={u3['ginv_err']:.1e}, rj={u3['rj_rev_err']:.1e}, cr={u3['creutz_u1']}/{u3['creutz_suN']})"
    if ei == "exp7_kahler_dirac_u1" and "L4_dyn4d_has2mn_rev_err" in m:
        return f"B58 cal: L4dynCV={m['L4_dyn4d_cv']}, turn={m['L4_dyn4d_turnover']}, fd={m['L4_dyn4d_has2mn_fd_err']:.1e}, rev={m['L4_dyn4d_has2mn_rev_err']:.1e}, S3d={m['S3_T135_diam']}, mats10={m['S3_T135_matsubara_T10_err']:.1e}"
    if ei == "exp7_kahler_dirac_u1" and "bars_green_su3_err" in m and "rj_rev_errs" in m:
        return f"B54 joint (U,M) cal: BG3={m['bars_green_su3_err']:.1e}, bosFD={m['bos_fd_errs']}, bosRev={m['bos_rev_errs']}, bosCr={m['bos_creutz']}, rjRev={m['rj_rev_errs']}, trips={m['rj_trips']}"
    if ei == "exp7_kahler_dirac_u1" and "dyn4d_beta0_fd_errs" in m and "matsubara_T10_err_SU3" in m:
        return f"B55 BC+dyn4d cal: mats10={m['matsubara_T10_err_U1']:.1e}/{m['matsubara_T10_err_SU3']:.1e}, T10Cr={m['T10_beta0_U1_creutz']}/{m['T10_beta0_SU3_creutz']}, RP3lift=+{m['rp3_free_sv_lift']}, dyn4dCV={m['regge_dyn4d_cv']}, fd={m['dyn4d_beta0_fd_errs']}, rev={m['dyn4d_beta0_rev_errs']}"
    if ei == "exp7_kahler_dirac_u1" and "L4_SU3_Nf32_creutz" in m and "sigma_ratio_su3_over_u1" in m:
        return f"B50 L4 Vr+Creutz cal: U1(R2={m['u1_coul_r2_reff']}, s12={m['u1_sigma_12']}), SU3(s12={m['su3_conf_sigma_12']}, ratio={m['sigma_ratio_su3_over_u1']}x), L4_SU3_Nf32(acc={m['L4_SU3_Nf32_acc']}, cr={m['L4_SU3_Nf32_creutz']})"
    if ei == "exp7_kahler_dirac_u1" and "sakharov_S3_cv_fermion" in m and "regge_SU3_beta0_rev_err" in m:
        return f"B51 cap-free beta0=0 cal: ReggeCV={m['regge_T3_cv_healed']}/{m['regge_T3_cv_rough']}, SakhS3CV={m['sakharov_S3_cv_fermion']}/{m['sakharov_S3_cv_rough']}/{m['sakharov_S3_cv_boson']}, fd={m['regge_SU3_beta0_fd_err']:.1e}/{m['sakharov_S3_U1_beta0_fd_err']:.1e}, rev={m['regge_SU3_beta0_rev_err']:.1e}"
    if ei == "exp8_emergent_multiway_gauge" and "long_range_slope_ratio_mu0_over_mu6" in m:
        return f"B51 3D 2-sol gapless cal: selfErr={m['max_self_energy_err']:.1e}, fd={m['fd_errs']}, rev={m['rev_errs']}, slopeRatio={m['long_range_slope_ratio_mu0_over_mu6']}x, L4init={m['L4_static_flat_k350_init']}"
    if ei == "exp7_kahler_dirac_u1" and "su2_vec_gf_err" in m and "su3_vec_gf_err" in m:
        return f"B46 beta0=0 SU2/SU3 cal: SU2(fd={m['su2_fd_err']:.1e}, rev={m['su2_rev_err']:.1e}, Ps={m['su2_Nf8_P_sp']}, cr={m['su2_Nf8_creutz']}) | SU3(fd={m['su3_fd_err']:.1e}, rev={m['su3_rev_err']:.1e}, Ps={m['su3_Nf8_P_sp']}, cr={m['su3_Nf8_creutz']})"
    if ei == "exp8_emergent_multiway_gauge" and "max_self_energy_err" in m and "long_range_slope_ratio_mu0_over_mu25" in m:
        return f"B47 2-sol gapless cal: selfErr={m['max_self_energy_err']:.1e}, fd={m['fd_errs']}, rev={m['rev_errs']}, slopeRatio={m['long_range_slope_ratio_mu0_over_mu25']}x"
    if ei == "exp7_kahler_dirac_u1" and "matsubara_T10_err" in m and "healed_slice_cvs" in m:
        return f"B43 Regge dyn4d cal: turn={m['slice_tet_turnover']}, cov={m['cov_err']:.1e}, rev={m['rev_err']:.1e}, cr={m['creutz']}, dP={m['dP_screen']:+.4f}, mats10={m['matsubara_T10_err']:.1e}"
    if ei == "exp7_kahler_dirac_u1" and "vec_sf_err" in m and "Nf8_m025_beta_eff" in m:
        hp = m["hopping_P_by_mass_Nf4"]
        return f"B45 beta0=0 cal: vec={m['vec_gf_err']:.1e}, fd={m['max_fd_rel_err']:.1e}, rev={m['reversibility_err']:.1e}, HaarP={m['haar_Nf0']['P_all']:+.4f}, hop={hp['m80']}<{hp['m40']}<{hp['m25']}, Nf8(Ps={m['Nf8_m025_P_sp']}, Pt={m['Nf8_m025_P_tm']}, beff={m['Nf8_m025_beta_eff']}, acc={m['Nf8_m025_acc']}, cr={m['Nf8_m025_creutz']})"
    if ei == "exp8_emergent_multiway_gauge" and "q11_core_boost" in m:
        return f"B39 CoreMix cal: Q11(rev={m['q11_max_rev_err']:.1e}, boost={m['q11_core_boost']}x) | Q24(rev={m['q24_max_rev_err']:.1e}, boost={m['q24_core_boost']}x) | allV_err={m['all_vertex_vac_zv_err']:.1e}"
    if ei == "exp8_emergent_multiway_gauge" and "g2_identity_err" in m and "rev3_coulomb" in m:
        return f"B42 gapless cal: G2err={m['g2_identity_err']:.1e}, mono={m['g2_monotone']}, rev2={m['rev2_coulomb']:.1e}/{m['rev2_mutual']:.1e}, rev3={m['rev3_coulomb']:.1e}/{m['rev3_mutual']:.1e}, d0_3dL4={m['d0_3d_L4']}"
    if ei == "exp8_emergent_multiway_gauge" and "q11_max_rev_err" in m:
        pd = m["polarity_deltas"]
        return f"B39 Wave 2 FastMix cal: Q11(rev={m['q11_max_rev_err']:.1e}, dE12={pd['Q11']['dE_z12_minus_z14']:+.3f}, dE15={pd['Q11']['dE_z15_minus_z14_net']:+.3f}) | Q24(rev={m['q24_max_rev_err']:.1e}, dE10={pd['Q24']['dE_z10_minus_z14']:+.3f}, dE15={pd['Q24']['dE_z15_minus_z14_net']:+.3f}) | Q0(dE12={pd['Q0']['dE_z12_minus_z14']:+.3f})"
    if ei == "exp8_emergent_multiway_gauge" and "q10_max_rev_err" in m:
        pd = m["polarity_deltas"]
        return f"B39 Wave 2 FastMix cal: Q10(rev={m['q10_max_rev_err']:.1e}, dE10={pd['Q10']['dE_z10_minus_z14']:+.3f}, dE15={pd['Q10']['dE_z15_minus_z14_net']:+.3f}) | Q24(rev={m['q24_max_rev_err']:.1e}, dE10={pd['Q24']['dE_z10_minus_z14']:+.3f}, dE15={pd['Q24']['dE_z15_minus_z14_net']:+.3f}) | Q0(dE10={pd['Q0']['dE_z10_minus_z14']:+.3f})"
    if ei == "exp8_emergent_multiway_gauge" and "q14_max_rev_err" in m:
        return f"B39 3D GN RJ-MCMC cal: cVol={m['c_vol']} (sd={m['c_vol_std']}), q14Rev={m['q14_max_rev_err']:.1e}, q0Rev={m['q0_max_rev_err']:.1e}, dEec={m['dE_net_23_new_edge_core']:+.4f}, dEfc={m['dE_net_23_face_core']:+.4f}, dEfar={m['dE_net_23_far']:+.4f}"
    if ei == "exp8_emergent_multiway_gauge" and "q8_max_rev_err" in m:
        return f"B40 2-sol cal: q8Trips={m['q8_trips']} rev={m['q8_max_rev_err']:.1e}, GB={m['gb_sum']}, dE_dimer={m['dE_dimer_d2_minus_d4']:+.4f}, dE_pauli={m['dE_pauli_d1_minus_d4']:+.4f}"
    if ei == "exp8_emergent_multiway_gauge" and "so6" in m and "so8" in m:
        return f"B38 3D SO6/SO8 cal: SO6(gap={m['so6']['gap_d']}, bk={m['so6']['bk_err']:.1e}, O6={m['so6']['o_ginv_err']:.1e}) | SO8(gap={m['so8']['gap_d']}, bk={m['so8']['bk_err']:.1e}, O8={m['so8']['o_ginv_err']:.1e})"
    if ei == "exp7_kahler_dirac_u1" and "cv_healed" in m and "su3_hmc_rev_err" in m:
        return f"B37 Regge SU(3) HMC cal: CV={m['cv_healed']}, Bdiff={m['B_diff']:.1e}, gF={m['su3_gauge_force_rel_err']:.1e}, fF={m['su3_fermion_force_rel_err']:.1e}, rev={m['su3_hmc_rev_err']:.1e}, acc={m['hmc_acc']}, cr={m['creutz_exp_neg_dH']}, dP={m['dP_dynamical_screening']:+.4f}"
    if ei == "exp8_emergent_multiway_gauge" and "bk_3d_so8_err" in m:
        return f"B34 cal: 3D 2sol nNeg={m['gn3d_2sol_n_neg']}, gap8={m['gn3d_2sol_gap8']}, PA={m['pa_eigs'][:2]}/{m['pa_eigs'][-2:]}, bkSO8={m['bk_3d_so8_err']:.1e}, irWarn={m['irreg_braid_n_warn']}, irBk={m['irreg_braid_bk']:.1e}"
    if ei == "exp7_kahler_dirac_u1" and "su3_4d_gauge_cov_err" in m:
        return f"B35 dyn4D SU(3) HMC cal: turn={m['slice_tet_turnover_mean']}, skew={m['skew_err']:.1e}, cov={m['su3_4d_gauge_cov_err']:.1e}, gF={m['su3_gauge_force_rel_err']:.1e}, fF={m['su3_fermion_force_rel_err']:.1e}, rev={m['su3_hmc_rev_err']:.1e}, acc={m['hmc_acc']}, creutz={m['creutz_exp_neg_dH']}, dP={m['dP_dynamical_screening']:+.4f}"
    if ei == "exp8_emergent_multiway_gauge" and "q4_max_rev_err" in m:
        return f"B36 GN RJ-MCMC cal: q4Trips={m['q4_trips']} rev4={m['q4_max_rev_err']:.1e}, q0Trips={m['q0_trips']} rev0={m['q0_max_rev_err']:.1e}, dEcore={m['q4_dE_core_flip']}, dEfar={m['q4_dE_far_flip']}, GB={m['gb_sum_q4']}"
    if ei == "exp8_emergent_multiway_gauge" and "gn3d_bk_err" in m:
        return f"B31 cal: 3D gapG={m['gn3d_gap_grad_err']:.1e}, Z2={m['gn3d_z2_sym_err']:.1e}, fdG={m['gn3d_fd_grad_err']:.1e}, dE={m['gn3d_dE_bind']}, gap4={m['gn3d_gap4']}, bk3D={m['gn3d_bk_err']:.1e}, O4={m['gn3d_o4_ginv_err']:.1e}, brBk={m['braid_cal_bk_err']:.1e}"
    if ei == "exp7_kahler_dirac_u1" and "su3_hmc_rev_err" in m:
        return f"B32 SU(3) HMC cal: Bdiff={m['B_fast_diff']:.1e}, gF={m['su3_gauge_force_rel_err']:.1e}, fF={m['su3_fermion_force_rel_err']:.1e}, rev={m['su3_hmc_rev_err']:.1e}, uErr={m['su3_unitarity_err']:.1e}, acc={m['hmc_acc']}, creutz={m['creutz_exp_neg_dH']}, dP={m['dP_dynamical_screening']:+.4f}"
    if ei == "exp4_compact_u1_lgt" and "s3_V650_max_rev_err" in m:
        return f"B32 S3 3-vol cal: topoOk={m['topo_ok']}, susy={m['susy_errs']}, trips={m['s3_V650_trips']}, rev={m['s3_V650_max_rev_err']:.1e}"
    if ei == "exp8_emergent_multiway_gauge" and "gn_bk_err" in m:
        return f"B28 cal: gapG={m['gap_grad_err']:.1e}, Z2={m['z2_sym_err']:.1e}, fdG={m['fd_grad_err']:.1e}, bk={m['gn_bk_err']:.1e}, O3={m['gn_o3_ginv_err']:.1e}, dE={m['sol_dE_bind']}"
    if ei == "exp4_compact_u1_lgt" and "susy_err_rp3" in m:
        return f"B29 cal: topoOk={m['topo_ok']}, susyS3={m['susy_err_s3']:.1e}, susyRP3={m['susy_err_rp3']:.1e}, rp3T={m['rp3_coarsened_T']}, trips={m['n_trips']}, rev={m['max_rev_err']:.1e}"
    if ei == "exp7_kahler_dirac_u1" and "s3_su3_cov_err" in m:
        return f"B30 cal: covS3={m['s3_su3_cov_err']:.1e}, covRP3={m['rp3_su3_cov_err']:.1e}, mats={m['matsubara_err']:.1e}, z2Act={m['z2_su3_plaq_inv_err']:.1e}, rp3Lift=+{m['rp3_free_sv_lift']}"
    if ei == "exp8_emergent_multiway_gauge" and "braid_bk_err" in m:
        return f"B25 cal: braidBk={m['braid_bk_err']:.1e}, O6inv={m['o6_ginv_err']:.1e}, pachSym={m['pachner_sym_err']:.1e}, pachBk={m['pachner_bk_err']:.1e}, gap={m['braid_min_gap']}"
    if ei == "exp4_compact_u1_lgt" and "susy_hodge_logdet_err" in m:
        return f"B26 cal: susyErr={m['susy_hodge_logdet_err']:.1e}, trips={m['n_round_trips']}, revErr={m['max_logR_rev_err']:.1e}, u1Rev={m['regge_u1_hmc_rev_err']:.1e}, su2Rev={m['regge_su2_hmc_rev_err']:.1e}"
    if ei == "exp6_su2_vs_u1_lgt" and "su3_z3_polyakov_rot_err" in m:
        return f"B27 cal: topoOk={m['topo_ok']}, unitErr={m['su3_max_unitarity_err']:.1e}, z3Act={m['su3_z3_action_inv_err']:.1e}, z3Poly={m['su3_z3_polyakov_rot_err']:.1e}"
    if ei == "exp4_compact_u1_lgt" and "L3_mono_drop_full" in m:
        return f"B22 3-stage cal: trips={m['n_round_trips']}, revErr={m['max_logR_rev_err']:.1e}, actErr={m['max_regge_act_err']:.1e}, L3 CV {m['L3_cv_rough']:.3f}->{m['L3_cv_healed']:.3f}, monoFull={m['L3_mono_drop_full']}x"
    if ei == "exp8_emergent_multiway_gauge" and "sym_err_2d" in m:
        return f"B23 cal: sym2D={m['sym_err_2d']:.1e}, bk2D={m['bk_err_2d']:.1e}, bk3D={m['bk_err_3d']:.1e}, O4inv={m['o4_basis_gauge_inv_err']:.1e}, loc={m['loc_weight_island_R3']}/{m['loc_weight_unif_R3']}"
    if ei == "exp7_kahler_dirac_u1" and "rp3_twist_ab_gap" in m:
        return f"B24 cal: RP3 z2={m['rp3_n_free_z2']}/bad={m['rp3_bad_faces']} zeros={m['rp3_triv_zeros']}->{m['rp3_twist_zeros']} gap={m['rp3_twist_ab_gap']:.4f}, Sig2 rev={m['sig2_u1_rev_err']:.1e}/{m['sig2_su2_rev_err']:.1e}"
    if ei == "exp8_emergent_multiway_gauge" and "qwz_chern_top" in m:
        return f"B20 cal: QWZ Chern={m['qwz_chern_top']}/{m['qwz_chern_triv']}, pbErr={m['pullback_path_indep_err']:.1e}, bkErr={m['backtrack_loop_err']:.1e}, O3inv={m['o3_basis_gauge_inv_err']:.1e}"
    if ei == "exp4_compact_u1_lgt" and "max_regge_act_err" in m:
        return f"B22 4D-Regge cal: trips={m['n_round_trips']}, revErr={m['max_logR_rev_err']:.1e}, actErr={m['max_regge_act_err']:.1e}, acc={m['acc_rate']}, chi={m['chi']}, b1={m['beta1_Z2']}"
    if ei == "exp3_topological_charges_green" and "sigma2_5x5_poincare_det" in m:
        return f"B14 cal: S3=({m['S3']['beta1_R']},{m['S3']['beta1_Z2']}), RP3=({m['RP3']['beta1_R']},{m['RP3']['beta1_Z2']}), Sig2=({m['Sigma2_x_S1']['beta1_R']},{m['Sigma2_x_S1']['beta1_Z2']}), rp3G={m['rp3_cup_u1_ginv_err']:.1e}, det5={m['sigma2_5x5_poincare_det']:.2e}"
    if ei == "exp4_compact_u1_lgt" and "max_logR_reversibility_err" in m:
        return f"B04 RJ-MCMC cal: trips={m.get('n_round_trips')}, revErr={m.get('max_logR_reversibility_err'):.1e}, acc={m.get('rjmcmc_acc_rate')}, chi={m.get('euler_chi')}, b1={m.get('beta1')}"
    if ei == "exp4_compact_u1_lgt" and "freud_L4_q_toron" in m:
        return f"B11 Cup Q_top cal: Q_tor={m.get('freud_L4_q_toron')}, cohomErr={m.get('pachner_cohomology_inv_err'):.1e}, u1G={m.get('pachner_u1_gauge_inv_err'):.1e}, su2G={m.get('pachner_su2_gauge_inv_err'):.1e}, drop={m.get('u1_chi_top_collapse_ratio')}x"
    if ei == "exp7_kahler_dirac_u1" and "fermion_force_max_rel_err" in m:
        return f"B10 SU(2) HMC cal: Bdiff={m.get('B_fast_diff'):.1e}, gF={m.get('gauge_force_max_rel_err'):.1e}, fF={m.get('fermion_force_max_rel_err'):.1e}, rev={m.get('reversibility_err'):.1e}, acc={m.get('hmc_acceptance')}, creutz={m.get('creutz_exp_neg_dH')}, dP={m.get('dP_dynamical_screening'):+.4f}, dL={m.get('d_absL_dynamical'):+.4f}"
    if ei == "exp4_compact_u1_lgt" and "rel_err_165" in m:
        r165 = m["scan"][-1]
        return f"B08 alpha_eff cal: L6^4 R2={r165.get('r2_coul')}, alpha(1.65)={r165.get('alpha_eff_coul')}, relErr={m.get('rel_err_165')}"
    if ei == "exp6_su2_vs_u1_lgt" and "absL_beta6.05_deconf" in m:
        return f"B09 SU(3) cal: u_err={m.get('unitarity_err'):.1e}, P(1.0)={m.get('P_beta1.0')}, 1-P(8.0)={m.get('one_minus_P_beta8.0')}, |L|(5.3->6.05)={m.get('absL_beta5.30_conf')}->{m.get('absL_beta6.05_deconf')}, cos3={m.get('cos3arg_beta6.05')}"
    if ei == "exp8_emergent_multiway_gauge" and "ep_s5" in m:
        ir = m["irreg_T2_info"]; s5 = m["ep_s5"]
        return f"B19+B02 cal: irreg chi={ir['chi']} deg=[{ir['min_deg']}..{ir['max_deg']}] flat={m['flat_on_irreg']['n_active']} | S5 phases={s5['n_distinct_nonzero_phases']} gap={s5['max_u1_gap_rad']}"
    if ei == "exp4_compact_u1_lgt" and "beta_c_L6" in m:
        return f"beta_c(L4/5/6)={m['beta_c_L4']}/{m['beta_c_L5']}/{m['beta_c_L6']}, CV={m['C_V_max_L4']}->{m['C_V_max_L5']}->{m['C_V_max_L6']}, monoDrop={m['mono_drop_L6']}x"
    if ei == "exp4_compact_u1_lgt" and "C_V_max_L10" in m:
        return f"3D CV(L8/L10)={m['C_V_max_L8']}/{m['C_V_max_L10']}"
    if ei == "exp3_topological_charges_green" and "nu_hodge1" in m:
        return f"nu={m['nu_hodge1']} (exp 0.667), greenR2={m.get('green',{}).get('coulomb_r2')}"
    if ei == "exp3_topological_charges_green" and "green" in m:
        return f"2D greenR2={m.get('green',{}).get('coulomb_r2')} ({m.get('green',{}).get('coulomb_form')})"
    if ei == "exp5_foliation_invariance_audit":
        return f"osi_by_N={m.get('osi_by_N')}, gamma={m.get('shrink_gamma')}"
    if ei == "exp2_branchial_rg_flow":
        return f"ratios={m.get('ratios')}, beta_abs={m.get('beta_final_abs')}"
    if ei == "exp6_su2_vs_u1_lgt" and "P_beta0.4_L6" in m:
        return f"4D SU(2) P(0.4)={m['P_beta0.4_L6']}, 1-P(3.0)={m['one_minus_P_beta3.0_L6']}, CV_L6={m['C_V_max_L6']}, chi22(2.15/2.35)={m['chi22_beta2.15_L6']}/{m['chi22_beta2.35_L6']}"
    if ei == "exp6_su2_vs_u1_lgt" and "su2_CV_L4_L5" in m:
        return f"Freud SU2 CV={m['su2_CV_L4_L5']} vs U1 CV={m['u1_CV_L5']}, sigma(U1/SU2)={m['sigma_u1_matched']}/{m['sigma_su2_matched']}"
    if ei == "exp6_su2_vs_u1_lgt" and ("su2_deconf_shift_T4_to_T6" in m or "su2_deconf_shift_T4_to_T8" in m):
        sh = m.get("su2_deconf_shift_T4_to_T8", m.get("su2_deconf_shift_T4_to_T6"))
        return f"Polyakov U1 bc={m['u1_beta_c_by_T']}, SU2 deconf={m['su2_beta_deconf_cross020_by_T']} (shift={sh})"
    if ei == "exp3_topological_charges_green" and ("freudenthal_L16" in m or "freudenthal_L12" in m):
        f = m.get("freudenthal_L16", m.get("freudenthal_L12", {}))
        return f"Ewald massless R2={f.get('ewald_massless_r2')}, m={f.get('ewald_mass_fit_graph')}, dAIC_yuk={f.get('ewald_dAIC_yuk_minus_coul')}, dAIC_exp={f.get('ewald_dAIC_exp_minus_coul')}"
    if ei == "exp3_topological_charges_green" and "freudenthal_L12_massive" in m:
        f = m["freudenthal_L12_massive"]
        return f"Ewald massive m={f.get('ewald_mass_fit_graph')}, dAIC_yuk={f.get('ewald_dAIC_yuk_minus_coul')}"
    if ei == "exp3_topological_charges_green" and "massless_L16_L20" in m:
        r20 = m["massless_L16_L20"][-1]
        rm = m["massive_L16_m065"]
        return f"Ewald L24: L20 R2={r20.get('ewald_massless_r2')}, m={r20.get('ewald_mass_fit_graph')}, dAIC_exp={r20.get('ewald_dAIC_exp_minus_coul')} | m065->{rm.get('ewald_mass_fit_graph')}"
    if ei == "exp7_kahler_dirac_u1":
        if "gauge_cov_err" in m and "slice_tet_turnover_mean" in m:
            return f"B07 dyn4D: turn={m.get('slice_tet_turnover_mean')}, antiH={m.get('anti_herm_err'):.1e}, cov={m.get('gauge_cov_err'):.1e}, rev={m.get('reversibility_err'):.1e}, dP={m.get('dP_dynamical_screening'):+.4f}"
        if "strong_gap_collapse_ratio" in m:
            return f"T10 BC: u1_err={m.get('err_u1_matsubara'):.1e}, su2_err={m.get('err_su2_matsubara'):.1e}, per_zero={m.get('u1_free_per_min_sv'):.1e}, collapse={m.get('strong_gap_collapse_ratio')}x"
        if "creutz_exp_neg_dH" in m:
            return f"HMC forceErr={m.get('max_force_rel_err'):.2e}, rev={m.get('reversibility_err'):.2e}, acc={m.get('hmc_acceptance')}, creutz={m.get('creutz_exp_neg_dH')}, dP={m.get('dP_dynamical_screening')}"
        if "free_3d_zeros" in m:
            return f"SU2-KD cov={m.get('algebra',{}).get('su2_kd_gauge_cov_err')}, zeros={m.get('free_3d_zeros')}, drop04={m.get('pbp_drop_m004')}x"
        return f"KD drop04={m.get('pbp_drop_m004')}x, gap={m.get('gap_open_ratio')}x, VP={m.get('peak_dP_dNf_m20')} (z={m.get('peak_vp_z')}), zero={m.get('algebra',{}).get('free_3d_zero_modes')}"
    if ei == "exp8_emergent_multiway_gauge":
        if "swap_cyc4_signal" in m:
            f, s = m["flat_cyc4_control"], m["swap_cyc4_signal"]
            return f"blind BFS: flat={f['n_active']}/{f['n_balls']} vs cyc4={s['n_active']}/{s['n_balls']} ({s['composed_group']})"
        if "composed_spatial_group" in m:
            return f"loop active={m.get('n_active_plaquettes')}/{m.get('n_plaquettes')}, hol={m.get('mean_plaq_holonomy')}, grp={m.get('composed_spatial_group')}"
        if "cp1_chern_abs" in m:
            return f"CP1 Chern={m['cp1_chern_abs']}, reph_err={m['u1_rephase_err']:.1e}, flat_flux={m['flat_commuting_max_flux']:.1e}"
        if "asym_path" in m:
            return f"flat asym_nt={m['asym_path'].get('n_nontrivial_diamonds')}, sym_nt={m['sym_triangle'].get('n_nontrivial_diamonds')}"
        return f"twist nt={m.get('n_nontrivial_diamonds')}, grp={m.get('holonomy_group')}"
    return f"defect={m.get('mean_holonomy_defect')}, I={m.get('holonomy_morans_I')}"


def _dispatch_worker(job: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    kind, kw = job
    if kind == "exp1_holonomy_fibration":
        return exp1_holonomy.run_exp1_task(**kw)
    if kind == "exp2_branchial_rg_flow":
        return exp2_branchial.run_exp2_task(**kw)
    if kind == "exp3_topological_charges_green":
        return exp3_hodge.run_exp3_task(**kw)
    if kind == "exp3_scaleup":
        return exp3_hodge.run_exp3_scaleup_task(**kw)
    if kind == "exp3_gauge003":
        return exp3_hodge.run_exp3_gauge003_task(**kw)
    if kind == "exp4_compact_u1_lgt":
        return exp4_lgt.run_exp4_task(**kw)
    if kind == "exp4_gauge002":
        return exp4_lgt.run_exp4_gauge002_task(**kw)
    if kind == "exp4_disorder_ramp":
        return exp4_lgt.run_exp4_disorder_ramp_task(**kw)
    if kind == "exp4_gauge003_deep":
        return exp4_lgt.run_exp4_gauge003_deep_task(**kw)
    if kind == "exp5_foliation_invariance_audit":
        return exp5_foliation.run_exp5_task(**kw)
    if kind == "exp5_gen_matched":
        return exp5_foliation.run_exp5_gen_matched_task(**kw)
    if kind == "exp5_gauge003":
        return exp5_foliation.run_exp5_gauge003_task(**kw)
    if kind == "exp6_su2_vs_u1_lgt":
        return exp6_su2_lgt.run_exp6_task(**kw)
    if kind == "exp4_closed_t3_g5":
        return exp_gauge005.run_exp4_closed_t3_pachner_task(**kw)
    if kind == "exp6_closed_t3_g5":
        return exp_gauge005.run_exp6_closed_t3_pachner_task(**kw)
    if kind == "exp5_milestone3_g5":
        return exp_gauge005.run_exp5_milestone3_audit_task(**kw)
    if kind == "exp3_v6000_g5":
        return exp_gauge005.run_exp3_v6000_null5_task(**kw)
    if kind == "exp6_polyakov_g6":
        return exp_gauge006.run_exp6_polyakov_task(**kw)
    if kind == "exp4_local_sr_g6":
        return exp_gauge006.run_exp4_local_and_setreplace_task(**kw)
    if kind == "exp3_closed_t3_g6":
        return exp_gauge006.run_exp3_closed_t3_hodge_task(**kw)
    if kind == "exp7_kd_u1_g6":
        return exp_gauge006.run_exp7_kd_u1_task(**kw)
    if kind == "exp6_wave2_m4_g7":
        return exp_gauge007.run_exp6_wave2_m4_task(**kw)
    if kind == "exp7_wave2_fss_g7":
        return exp_gauge007.run_exp7_wave2_fss_and_su2_task(**kw)
    if kind == "exp3_wave2_large_g7":
        return exp_gauge007.run_exp3_wave2_large_t3_task(**kw)
    if kind == "exp8_emergent_g8":
        return exp_gauge008.run_exp8_task(**kw)
    if kind == "exp6_m4_t10_g8":
        return exp_gauge008.run_exp6_m4_t10_task(**kw)
    if kind == "exp7_su2_rw_g8":
        return exp_gauge008.run_exp7_su2_contrast_and_reweight_task(**kw)
    if kind == "exp3_fixednull_m2_g8":
        return exp_gauge008.run_exp3_fixednull_m2_task(**kw)
    if kind == "exp8d_loop_g9":
        return exp_gauge009.run_exp8d_spatial_loop_task(**kw)
    if kind == "exp3_ewald_g9":
        return exp_gauge009.run_exp3_ewald_m2_task(**kw)
    if kind == "exp7_hmc_qed_g9":
        return exp_gauge009.run_exp7_hmc_dynamical_qed_task(**kw)
    if kind == "exp7_cold_t10_su2_g9":
        return exp_gauge009.run_exp7_cold_t10_su2_chiral_task(**kw)
    if kind == "exp7_hmc_fss_g10":
        return exp_gauge010.run_exp7_hmc_fss_mass_task(**kw)
    if kind == "exp7_cold_bc_g10":
        return exp_gauge010.run_exp7_cold_t10_banks_casher_task(**kw)
    if kind == "exp3_ewald24_g10":
        return exp_gauge010.run_exp3_ewald_l24_task(**kw)
    if kind == "exp8d_man_g10":
        return exp_gauge010.run_exp8d_manifold_selective_task(**kw)
    if kind == "exp7_dyn4d_hmc_g10":
        return exp_gauge010.run_exp7_dynamic_4d_hmc_task(**kw)
    if kind == "exp8d_w2_wilson_g10":
        return exp_gauge010.run_exp8d_w2_wilson_loop_task(**kw)
    if kind == "exp3_w2_specmass_g10":
        return exp_gauge010.run_exp3_spectral_mass_resolution_task(**kw)
    if kind == "exp8_b19_g11":
        return exp_gauge011.run_exp8_b19_irregular_task(**kw)
    if kind == "exp8_b02_g11":
        return exp_gauge011.run_exp8_b02_eigenphase_task(**kw)
    if kind == "exp4_b08_g11":
        return exp_gauge011.run_exp4_b08_alpha_eff_task(**kw)
    if kind == "exp6_b09_tscale_g11":
        return exp_gauge011.run_exp6_b09_su3_tscaling_task(**kw)
    if kind == "exp6_b09_fss_g11":
        return exp_gauge011.run_exp6_b09_su3_fss_task(**kw)
    if kind == "exp4_b08_selfnorm_g11":
        return exp_gauge011.run_exp4_b08_selfnorm_task(**kw)
    if kind == "exp8_b02_w2_g11":
        return exp_gauge011.run_exp8_b02_w2_fullclosure_task(**kw)
    if kind == "exp6_b09_fss_w2_g11":
        return exp_gauge011.run_exp6_b09_su3_fss_highstat_task(**kw)
    if kind == "exp7_b10_su2_hmc_g12":
        return exp_gauge012.run_exp7_b10_su2_hmc_task(**kw)
    if kind == "exp4_b04_backreact_g12":
        return exp_gauge012.run_exp4_b04_backreaction_task(**kw)
    if kind == "exp4_b11_qtop_g12":
        return exp_gauge012.run_exp4_b11_topological_charge_task(**kw)
    if kind == "exp6_b21_su3_t8_g12":
        return exp_gauge012.run_exp6_b21_su3_t8_string_tension_task(**kw)
    if kind == "exp7_b10_su2_hmc_w2_g12":
        return exp_gauge012.run_exp7_b10_su2_hmc_w2_task(**kw)
    if kind == "exp4_b11_l5_w2_g12":
        return exp_gauge012.run_exp4_b11_l5_w2_task(**kw)
    if kind == "exp4_b04_regge_w2_g12":
        return exp_gauge012.run_exp4_b04_regge_contrast_w2_task(**kw)
    if kind == "exp8_b20_h1_wz_g13":
        return exp_gauge013.run_exp8_b20_h1_wilczek_zee_task(**kw)
    if kind == "exp8_b20_dir_berry_g13":
        return exp_gauge013.run_exp8_b20_dir_cyc4_berry_task(**kw)
    if kind == "exp4_b22_smooth_g13":
        return exp_gauge013.run_exp4_b22_regge_smooth_task(**kw)
    if kind == "exp4_b22_photon_g13":
        return exp_gauge013.run_exp4_b22_spontaneous_photon_phase_task(**kw)
    if kind == "exp3_b14_hodge_g13":
        return exp_gauge013.run_exp3_b14_non_torus_hodge_task(**kw)
    if kind == "exp4_b14_u1_cup_g13":
        return exp_gauge013.run_exp4_b14_non_torus_u1_and_cup_task(**kw)
    if kind == "exp4_b22_anneal_w2_g13":
        return exp_gauge013.run_exp4_b22_anneal_w2_task(**kw)
    if kind == "exp4_b22_resurrect_w2_g13":
        return exp_gauge013.run_exp4_b22_photon_resurrect_w2_task(**kw)
    if kind == "exp4_b14_u1_cup_w2_g13":
        return exp_gauge013.run_exp4_b14_u1_cup_w2_task(**kw)
    if kind == "exp8_b20_h1_wz_macro_w2_g13":
        return exp_gauge013.run_exp8_b20_h1_wz_macro_w2_task(**kw)
    if kind == "exp8_b20_dir_berry_w2_g13":
        return exp_gauge013.run_exp8_b20_dir_cyc4_berry_w2_task(**kw)
    if kind == "exp4_b22_3stage_anneal_g14":
        return exp_gauge014.run_exp4_b22_3stage_anneal_task(**kw)
    if kind == "exp4_b22_resurrect_u1_g14":
        return exp_gauge014.run_exp4_b22_resurrect_u1_3size_task(**kw)
    if kind == "exp6_b22_restore_su3_g14":
        return exp_gauge014.run_exp6_b22_restore_su3_3size_task(**kw)
    if kind == "exp8_b23_local_wz_2d_g14":
        return exp_gauge014.run_exp8_b23_local_wz_2d_task(**kw)
    if kind == "exp8_b23_two_defect_g14":
        return exp_gauge014.run_exp8_b23_two_defect_local_gauge_2d_task(**kw)
    if kind == "exp8_b23_local_wz_3d_g14":
        return exp_gauge014.run_exp8_b23_local_wz_3d_t3_task(**kw)
    if kind == "exp3_b24_rp3_ab_g14":
        return exp_gauge014.run_exp3_b24_rp3_z2_torsion_ab_task(**kw)
    if kind == "exp6_b24_su2_af_cup_g14":
        return exp_gauge014.run_exp6_b24_su2_af_and_cup_task(**kw)
    if kind == "exp7_b24_dyn_u1_hmc_g14":
        return exp_gauge014.run_exp7_b24_dyn_u1_hmc_task(**kw)
    if kind == "exp7_b24_dyn_su2_hmc_g14":
        return exp_gauge014.run_exp7_b24_dyn_su2_hmc_task(**kw)
    if kind == "exp4_b22_4stage_all3_w2_g14":
        return exp_gauge014.run_exp4_b22_4stage_all3_w2_task(**kw)
    if kind == "exp4_b22_resurrect_u1_fine_w2_g14":
        return exp_gauge014.run_exp4_b22_resurrect_u1_fine_w2_task(**kw)
    if kind == "exp8_b23_local_wz_2d_w2_g14":
        return exp_gauge014.run_exp8_b23_local_wz_2d_w2_task(**kw)
    if kind == "exp8_b23_two_defect_w2_g14":
        return exp_gauge014.run_exp8_b23_two_defect_balanced_w2_task(**kw)
    if kind == "exp8_b23_local_wz_3d_L6_w2_g14":
        return exp_gauge014.run_exp8_b23_local_wz_3d_L6_w2_task(**kw)
    if kind == "exp6_b24_su2_af_cup_w2_g14":
        return exp_gauge014.run_exp6_b24_su2_af_and_cup_w2_task(**kw)
    if kind == "exp7_b24_dyn_u1_hmc_w2_g14":
        return exp_gauge014.run_exp7_b24_dyn_u1_hmc_w2_task(**kw)
    if kind == "exp7_b24_dyn_su2_hmc_w2_g14":
        return exp_gauge014.run_exp7_b24_dyn_su2_hmc_w2_task(**kw)
    if kind == "exp8_b25_braid_g15":
        return exp_gauge015.run_exp8_b25_defect_braiding_task(**kw)
    if kind == "exp8_b25_ym_2d_g15":
        return exp_gauge015.run_exp8_b25_induced_ym_2d_task(**kw)
    if kind == "exp8_b25_ym_3d_g15":
        return exp_gauge015.run_exp8_b25_emergent_ym_3d_task(**kw)
    if kind == "exp4_b26_lam0_L3_g15":
        return exp_gauge015.run_exp4_b26_unquenched_kd_lam0_L3_task(**kw)
    if kind == "exp4_b26_mass_regge_L3_g15":
        return exp_gauge015.run_exp4_b26_mass_and_regge_L3_task(**kw)
    if kind == "exp4_b26_lam0_L4_g15":
        return exp_gauge015.run_exp4_b26_unquenched_kd_lam0_L4_task(**kw)
    if kind == "exp4_b26_fermion_gauge_g15":
        return exp_gauge015.run_exp4_b26_fermion_smoothed_gauge_test_task(**kw)
    if kind == "exp7_b26_regge_u1_hmc_g15":
        return exp_gauge015.run_exp7_b26_regge_healed_dyn_u1_hmc_task(**kw)
    if kind == "exp7_b26_regge_su2_hmc_g15":
        return exp_gauge015.run_exp7_b26_regge_healed_dyn_su2_hmc_task(**kw)
    if kind == "exp6_b27_su3_af_g15":
        return exp_gauge015.run_exp6_b27_su3_af_z3_task(**kw)
    if kind == "exp6_b27_su3_t8_g15":
        return exp_gauge015.run_exp6_b27_su3_T8_string_tension_task(**kw)
    if kind == "exp8_b25_braid_w2_g15":
        return exp_gauge015.run_exp8_b25_defect_braiding_w2_task(**kw)
    if kind == "exp8_b25_ym_2d_w2_g15":
        return exp_gauge015.run_exp8_b25_induced_ym_2d_w2_task(**kw)
    if kind == "exp4_b26_lam0_L3_w2_g15":
        return exp_gauge015.run_exp4_b26_unquenched_kd_lam0_L3_w2_task(**kw)
    if kind == "exp4_b26_lam0_L4_w2_g15":
        return exp_gauge015.run_exp4_b26_unquenched_kd_lam0_L4_w2_task(**kw)
    if kind == "exp4_b26_fermion_gauge_w2_g15":
        return exp_gauge015.run_exp4_b26_fermion_smoothed_gauge_w2_task(**kw)
    if kind == "exp7_b26_regge_u1_hmc_w2_g15":
        return exp_gauge015.run_exp7_b26_regge_healed_dyn_u1_hmc_w2_task(**kw)
    if kind == "exp7_b26_regge_su2_hmc_w2_g15":
        return exp_gauge015.run_exp7_b26_regge_healed_dyn_su2_hmc_w2_task(**kw)
    if kind == "exp6_b27_su3_af_w2_g15":
        return exp_gauge015.run_exp6_b27_su3_af_z3_w2_task(**kw)
    if kind == "exp6_b27_su3_t8_all3_w2_g15":
        return exp_gauge015.run_exp6_b27_su3_T8_string_tension_all3_w2_task(**kw)
    if kind == "exp7_b26_regge_u1_hmc_w2b_g15":
        return exp_gauge015.run_exp7_b26_regge_healed_dyn_u1_hmc_w2b_task(**kw)
    if kind == "exp7_b26_regge_su2_hmc_w2b_g15":
        return exp_gauge015.run_exp7_b26_regge_healed_dyn_su2_hmc_w2b_task(**kw)
    if kind == "exp6_b27_su3_af_hotlock_w2b_g15":
        return exp_gauge015.run_exp6_b27_su3_af_z3_hotlock_w2b_task(**kw)
    if kind == "exp6_b27_su3_t8_sigma2_w2b_g15":
        return exp_gauge015.run_exp6_b27_su3_T8_sigma2_w2b_task(**kw)
    if kind == "exp8_b28_partA_m0_g16":
        return exp_gauge016.run_exp8_b28_partA_pure_m0_task(**kw)
    if kind == "exp8_b28_partB_curv_g16":
        return exp_gauge016.run_exp8_b28_partB_intrinsic_curv_task(**kw)
    if kind == "exp8_b28_partC_gn_reg_g16":
        return exp_gauge016.run_exp8_b28_partC_gn_soliton_reg_task(**kw)
    if kind == "exp8_b28_partC_gn_irreg_g16":
        return exp_gauge016.run_exp8_b28_partC_gn_soliton_irreg_task(**kw)
    if kind == "exp8_b28_partC_gn_ym_g16":
        return exp_gauge016.run_exp8_b28_partC_gn_phase_and_ym_task(**kw)
    if kind == "exp4_b29_joint_grid_g16":
        return exp_gauge016.run_exp4_b29_joint_regge_nf_grid_task(**kw)
    if kind == "exp4_b29_synergy_gauge_g16":
        return exp_gauge016.run_exp4_b29_synergy_gauge_rescue_task(**kw)
    if kind == "exp4_b29_nontorus_kd_g16":
        return exp_gauge016.run_exp4_b29_nontorus_pure_fermion_task(**kw)
    if kind == "exp7_b30_su3_bc_g16":
        return exp_gauge016.run_exp7_b30_su3_banks_casher_task(**kw)
    if kind == "exp8_b28_irreg_pin_w2_g16":
        return exp_gauge016.run_exp8_b28_irreg_pinning_and_wz_w2_task(**kw)
    if kind == "exp8_b28_ym_q68_w2_g16":
        return exp_gauge016.run_exp8_b28_two_soliton_and_ym_L12_w2_task(**kw)
    if kind == "exp4_b29_s3_gauge_w2_g16":
        return exp_gauge016.run_exp4_b29_pure_fermion_S3_gauge_resurrection_w2_task(**kw)
    if kind == "exp4_b29_dichotomy_w2_g16":
        return exp_gauge016.run_exp4_b29_joint_mechanism_audit_w2_task(**kw)
    if kind == "exp7_b30_su3_bc_w2_g16":
        return exp_gauge016.run_exp7_b30_su3_banks_casher_w2_task(**kw)
    if kind == "exp8_b31_gn3d_reg_g17":
        return exp_gauge017.run_exp8_b31_gn3d_reg_task(**kw)
    if kind == "exp8_b31_gn3d_irreg_g17":
        return exp_gauge017.run_exp8_b31_gn3d_irreg_task(**kw)
    if kind == "exp8_b31_gn3d_phase_g17":
        return exp_gauge017.run_exp8_b31_gn3d_phase_scan_task(**kw)
    if kind == "exp8_b31_pachner_braid_g17":
        return exp_gauge017.run_exp8_b31_zero_scaffold_braiding_task(**kw)
    if kind == "exp7_b32_su3_hmc_g17":
        return exp_gauge017.run_exp7_b32_dyn_su3_hmc_task(**kw)
    if kind == "exp4_b32_s3_temp_fss_g17":
        return exp_gauge017.run_exp4_b32_s3_temporal_fss_task(**kw)
    if kind == "exp4_b32_s3_spat_vol_g17":
        return exp_gauge017.run_exp4_b32_s3_spatial_vol_task(**kw)
    if kind == "exp8_b33_log_core_ym_g17":
        return exp_gauge017.run_exp8_b33_log_core_ym_3size_task(**kw)
    if kind == "exp8_b33_kxk_stokes_g17":
        return exp_gauge017.run_exp8_b33_kxk_stokes_task(**kw)
    if kind == "exp8_b33_so6_bags_g17":
        return exp_gauge017.run_exp8_b33_multimode_so6_bags_task(**kw)
    if kind == "exp8_b31_gn3d_reg_w2_g17":
        return exp_gauge017.run_exp8_b31_gn3d_reg_w2_task(**kw)
    if kind == "exp8_b31_gn3d_irreg_w2_g17":
        return exp_gauge017.run_exp8_b31_gn3d_irreg_w2_task(**kw)
    if kind == "exp8_b31_hex_2sol_w2_g17":
        return exp_gauge017.run_exp8_b31_hex_braid_2sol_w2_task(**kw)
    if kind == "exp8_b31_hex_3sol_w2_g17":
        return exp_gauge017.run_exp8_b31_hex_braid_3sol_pure_w2_task(**kw)
    if kind == "exp7_b32_su3_hmc_w2_g17":
        return exp_gauge017.run_exp7_b32_dyn_su3_hmc_w2_task(**kw)
    if kind == "exp8_b33_log_core_L14_w2_g17":
        return exp_gauge017.run_exp8_b33_log_core_ym_L14_w2_task(**kw)
    if kind == "exp8_b34_3d_2sol_g18":
        return exp_gauge018.run_exp8_b34_3d_2sol_isolation_task(**kw)
    if kind == "exp8_b34_3d_kxk_g18":
        return exp_gauge018.run_exp8_b34_3d_kxk_stokes_task(**kw)
    if kind == "exp8_b34_irreg_2sol_g18":
        return exp_gauge018.run_exp8_b34_irreg_2sol_braid_task(**kw)
    if kind == "exp8_b34_irreg_3sol_g18":
        return exp_gauge018.run_exp8_b34_irreg_3sol_braid_task(**kw)
    if kind == "exp7_b35_dyn4d_su3_g18":
        return exp_gauge018.run_exp7_b35_dyn4d_su3_hmc_task(**kw)
    if kind == "exp7_b35_sigma2_su3_g18":
        return exp_gauge018.run_exp7_b35_sigma2_su3_hmc_task(**kw)
    if kind == "exp7_b35_cold_t6_m016_g18":
        return exp_gauge018.run_exp7_b35_cold_T6_and_m016_tunnel_task(**kw)
    if kind == "exp4_b35_s3_longequil_g18":
        return exp_gauge018.run_exp4_b35_s3_longequil_task(**kw)
    if kind == "exp8_b36_backreact_g18":
        return exp_gauge018.run_exp8_b36_soliton_backreaction_task(**kw)
    if kind == "exp8_b36_temp_phase_g18":
        return exp_gauge018.run_exp8_b36_temp_phase_task(**kw)
    if kind == "exp8_b34_3d_2sol_w2_g18":
        return exp_gauge018.run_exp8_b34_3d_2sol_antipodal_w2_task(**kw)
    if kind == "exp8_b34_irreg_2sol_w2_g18":
        return exp_gauge018.run_exp8_b34_irreg_2sol_buf2_w2_task(**kw)
    if kind == "exp8_b34_irreg_3sol_w2_g18":
        return exp_gauge018.run_exp8_b34_irreg_3sol_buf2_w2_task(**kw)
    if kind == "exp8_b36_backreact_w2_g18":
        return exp_gauge018.run_exp8_b36_soliton_backreaction_w2_task(**kw)
    if kind == "exp8_b36_temp_12s_w2_g18":
        return exp_gauge018.run_exp8_b36_temp_phase_12seed_w2_task(**kw)
    if kind == "exp7_b35_dyn4d_su3_w2_g18":
        return exp_gauge018.run_exp7_b35_dyn4d_su3_w2_task(**kw)
    if kind == "exp4_b35_s3_nf24_w2_g18":
        return exp_gauge018.run_exp4_b35_s3_nf24_flavor_threshold_w2_task(**kw)
    if kind == "exp8_b39_3d_backreact_g19":
        return exp_gauge019.run_exp8_b39_3d_backreact_task(**kw)
    if kind == "exp8_b39_3d_temp_g19":
        return exp_gauge019.run_exp8_b39_3d_temp_curve_task(**kw)
    if kind == "exp8_b40_2sol_merger_g19":
        return exp_gauge019.run_exp8_b40_2sol_merger_task(**kw)
    if kind == "exp8_b40_2sol_pot_g19":
        return exp_gauge019.run_exp8_b40_2sol_potential_task(**kw)
    if kind == "exp8_b38_3d_so6_g19":
        return exp_gauge019.run_exp8_b38_3d_so6_bags_task(**kw)
    if kind == "exp8_b38_3d_so8_g19":
        return exp_gauge019.run_exp8_b38_3d_so8_dimer_task(**kw)
    if kind == "exp7_b37_regge_su3_g19":
        return exp_gauge019.run_exp7_b37_regge_su3_hmc_task(**kw)
    if kind == "exp8_b39_fastmix_w2_g19":
        return exp_gauge019.run_exp8_b39_fastmix_w2_task(**kw)
    if kind == "exp8_b39_polarity_w2_g19":
        return exp_gauge019.run_exp8_b39_charge_polarity_ladder_w2_task(**kw)
    if kind == "exp8_b38_so6_L5_w2_g19":
        return exp_gauge019.run_exp8_b38_3d_so6_L5_w2_task(**kw)
    if kind == "exp8_b38_so6_irreg_w2_g19":
        return exp_gauge019.run_exp8_b38_3d_so6_irreg_g80_w2_task(**kw)
    if kind == "exp8_b38_so8_clean_w2_g19":
        return exp_gauge019.run_exp8_b38_3d_so8_clean_w2_task(**kw)
    if kind == "exp7_b37_regge_su3_w2_g19":
        return exp_gauge019.run_exp7_b37_regge_su3_hmc_w2_task(**kw)
    if kind == "exp8_b40_3size_pot_w2_g19":
        return exp_gauge019.run_exp8_b40_3size_coop_potential_w2_task(**kw)
    if kind == "exp8_b40_shortrange_w2_g19":
        return exp_gauge019.run_exp8_b40_shortrange_contact_w2_task(**kw)
    if kind == "exp7_b45_zero_dial_g20":
        return exp_gauge020.run_exp7_b45_zero_dial_task(**kw)
    if kind == "exp8_b39_coremix_g20":
        return exp_gauge020.run_exp8_b39_coremix_task(**kw)
    if kind == "exp8_b42_2d_gapless_g20":
        return exp_gauge020.run_exp8_b42_2d_gapless_task(**kw)
    if kind == "exp8_b42_cross_3d_g20":
        return exp_gauge020.run_exp8_b42_mass_crossover_and_3d_task(**kw)
    if kind == "exp7_b45_coulomb_L4_w2_g20":
        return exp_gauge020.run_exp7_b45_coulomb_L4_w2_task(**kw)
    if kind == "exp7_b45_topo_dyn4d_w2_g20":
        return exp_gauge020.run_exp7_b45_topo_and_dyn4d_w2_task(**kw)
    if kind == "exp7_b45_trans_fine_w2_g20":
        return exp_gauge020.run_exp7_b45_transition_fine_w2_task(**kw)
    if kind == "exp8_b42_2d_clean_w2_g20":
        return exp_gauge020.run_exp8_b42_2d_clean_w2_task(**kw)
    if kind == "exp8_b42_3d_scaled_w2_g20":
        return exp_gauge020.run_exp8_b42_3d_scaled_w2_task(**kw)
    if kind == "exp8_b39_coremix_w2_g20":
        return exp_gauge020.run_exp8_b39_coremix_w2_task(**kw)
    if kind == "exp7_b46_nonabelian_g21":
        return exp_gauge021.run_exp7_b46_nonabelian_zero_dial_task(**kw)
    if kind == "exp7_b46_force_sep_g21":
        return exp_gauge021.run_exp7_b46_force_separation_task(**kw)
    if kind == "exp7_b45_s3_null6_g21":
        return exp_gauge021.run_exp7_b45_s3_null6_lockdown_task(**kw)
    if kind == "exp8_b47_2sol_merger_g21":
        return exp_gauge021.run_exp8_b47_gapless_2sol_merger_task(**kw)
    if kind == "exp8_b47_b39_L4_q11_g21":
        return exp_gauge021.run_exp8_b47_b39_L4_q11_shard_task(**kw)
    if kind == "exp8_b47_b42_3d_hs_g21":
        return exp_gauge021.run_exp8_b47_b42_3d_highstat_task(**kw)
    if kind == "exp7_b43_regge_dyn4d_su3_g21":
        return exp_gauge021.run_exp7_b43_regge_dyn4d_su3_hmc_task(**kw)
    if kind == "exp7_b43_regge_bc_T10_g21":
        return exp_gauge021.run_exp7_b43_regge_banks_casher_T10_task(**kw)
    if kind == "exp7_b46_sep_group_w2_g21":
        return exp_gauge021.run_exp7_b46_sep_group_w2_task(**kw)
    if kind == "exp8_b47_2sol_arm_w2_g21":
        return exp_gauge021.run_exp8_b47_2sol_arm_w2_task(**kw)
    if kind == "exp8_b47_b42_3d_w2_g21":
        return exp_gauge021.run_exp8_b47_b42_3d_w2_shard_task(**kw)
    if kind == "exp7_b50_su3_L4_tight_g22":
        return exp_gauge022.run_exp7_b50_su3_L4_tight_shard_task(**kw)
    if kind == "exp7_b50_vr_g22":
        return exp_gauge022.run_exp7_b50_static_potential_shard_task(**kw)
    if kind == "exp7_b51_capfree_g22":
        return exp_gauge022.run_exp7_b51_capfree_zero_dial_task(**kw)
    if kind == "exp7_b51_regge_sep_g22":
        return exp_gauge022.run_exp7_b51_regge_3group_sep_task(**kw)
    if kind == "exp8_b51_3d_2sol_L3_g22":
        return exp_gauge022.run_exp8_b51_3d_2sol_L3_all_arms_task(**kw)
    if kind == "exp8_b51_3d_2sol_L4_arm_g22":
        return exp_gauge022.run_exp8_b51_3d_2sol_L4_arm_task(**kw)
    if kind == "exp7_b50_su3_L4_2stage_w2_g22":
        return exp_gauge022.run_exp7_b50_su3_L4_2stage_w2_task(**kw)
    if kind == "exp7_b50_vr_2stage_w2_g22":
        return exp_gauge022.run_exp7_b50_vr_2stage_w2_task(**kw)
    if kind == "exp7_b51_capfree_2stage_w2_g22":
        return exp_gauge022.run_exp7_b51_capfree_2stage_w2_task(**kw)
    if kind == "exp8_b51_3d_2sol_mfd_w2_g22":
        return exp_gauge022.run_exp8_b51_3d_2sol_mfd_w2_task(**kw)
    if kind == "exp7_b54_joint_um_g23":
        return exp_gauge023.run_exp7_b54_joint_um_shard_task(**kw)
    if kind == "exp7_b55_beta0_bc_T10_g23":
        return exp_gauge023.run_exp7_b55_beta0_banks_casher_T10_task(**kw)
    if kind == "exp7_b55_su3_hyst_g23":
        return exp_gauge023.run_exp7_b55_su3_L4_hysteresis_shard_task(**kw)
    if kind == "exp7_b55_regge_dyn4d_b0_g23":
        return exp_gauge023.run_exp7_b55_capfree_regge_dyn4d_beta0_task(**kw)
    if kind == "exp7_b55_su3_true_hyst_w2_g23":
        return exp_gauge023.run_exp7_b55_su3_true_hyst_w2_task(**kw)
    if kind == "exp7_b55_beta0_bc_T10_w2_g23":
        return exp_gauge023.run_exp7_b55_beta0_bc_T10_w2_task(**kw)
    if kind == "exp7_b57_su3_has2mn_g24":
        return exp_gauge024.run_exp7_b57_su3_hasenbusch_longTmd_task(**kw)
    if kind == "exp7_b57_su3_largevol_coev_g24":
        return exp_gauge024.run_exp7_b57_su3_largevol_coev_shard_task(**kw)
    if kind == "exp7_b57_product_coev_g24":
        return exp_gauge024.run_exp7_b57_product_coevolution_shard_task(**kw)
    if kind == "exp7_b58_coev_vr_g24":
        return exp_gauge024.run_exp7_b58_coev_realspace_vr_task(**kw)
    if kind == "exp7_b58_coev_bc_T10_g24":
        return exp_gauge024.run_exp7_b58_coev_banks_casher_T10_task(**kw)
    if kind == "exp7_b58_L4_regge_dyn4d_g24":
        return exp_gauge024.run_exp7_b58_L4_regge_dyn4d_beta0_task(**kw)
    if kind == "exp7_b57_product_w1_nulls_v2_g24":
        return exp_gauge024.run_exp7_b57_product_w1_nulls_v2_task(**kw)
    if kind == "exp7_b58_coev_vr_w2_g24":
        return exp_gauge024.run_exp7_b58_coev_realspace_vr_w2_task(**kw)
    if kind == "exp7_b58_coev_bc_T10_w2_g24":
        return exp_gauge024.run_exp7_b58_coev_bc_T10_w2_task(**kw)
    if kind == "exp7_b60_deep_u1xsu3_g25":
        return exp_gauge025.run_exp7_b60_deep_u1xsu3_coev_shard_task(**kw)
    if kind == "exp7_b60_coev_su3_sig12_g25":
        return exp_gauge025.run_exp7_b60_coev_su3_sigma12_bracket_task(**kw)
    if kind == "exp7_b60_triple_sm_g25":
        return exp_gauge025.run_exp7_b60_triple_sm_coev_shard_task(**kw)
    if kind == "exp7_b60_all_nulls_g25":
        return exp_gauge025.run_exp7_b60_all_rewired_nulls_task(**kw)
    if kind == "exp7_b61_su3_chiral_g25":
        return exp_gauge025.run_exp7_b61_su3_chiral_has2mn_task(**kw)
    if kind == "exp7_b61_multiT_af_g25":
        return exp_gauge025.run_exp7_b61_multiT_af_shard_task(**kw)
    if kind == "exp7_b60_nulls_w2_g25":
        return exp_gauge025.run_exp7_b60_rewired_nulls_w2_task(**kw)
    if kind == "exp7_b61_af_p2r_w2_g25":
        return exp_gauge025.run_exp7_b61_multiT_af_p2r_w2_task(**kw)
    if kind == "exp7_b63_bifund_sm_g26":
        return exp_gauge026.run_exp7_b63_bifund_sm_coev_shard_task(**kw)
    if kind == "exp7_b63_bifund_nulls_g26":
        return exp_gauge026.run_exp7_b63_bifund_rewired_nulls_task(**kw)
    if kind == "exp7_b63_tripleSM_vr_g26":
        return exp_gauge026.run_exp7_b63_tripleSM_coev_vr_coulomb_task(**kw)
    if kind == "exp7_b63_tripleSM_bc_g26":
        return exp_gauge026.run_exp7_b63_tripleSM_coev_bc_T10_task(**kw)
    if kind == "exp7_b63_coev_T8_sig12_g26":
        return exp_gauge026.run_exp7_b63_coev_T8_sigma12_closure_task(**kw)
    if kind == "exp7_b64_L4_af_g26":
        return exp_gauge026.run_exp7_b64_L4_multiT_af_shard_task(**kw)
    if kind == "exp7_b64_su3_chiral_g26":
        return exp_gauge026.run_exp7_b64_su3_chiral_L4_task(**kw)
    if kind == "exp7_b64_4mn4fp_bench_g26":
        return exp_gauge026.run_exp7_b64_4mn4fp_benchmark_task(**kw)
    if kind == "exp7_b66_full1gen_arm_g27":
        return exp_gauge027.run_exp7_b66_full1gen_arm_shard_task(**kw)
    if kind == "exp7_b66_null_shard_g27":
        return exp_gauge027.run_exp7_b66_rewired_null_shard_task(**kw)
    if kind == "exp7_b66_cascade_pt_g27":
        return exp_gauge027.run_exp7_b66_cascade_threshold_point_task(**kw)
    if kind == "exp7_b66_diam4_vr_g27":
        return exp_gauge027.run_exp7_b66_diam4_coev_vr_task(**kw)
    if kind == "exp7_b67_L4_T10_af_g27":
        return exp_gauge027.run_exp7_b67_L4_T10_4mn4fp_af_shard_task(**kw)
    if kind == "exp7_b67_pure_ym_match_g27":
        return exp_gauge027.run_exp7_b67_pure_ym_plaq_matching_task(**kw)
    if kind == "exp7_b67_L4_vr_sigma_g27":
        return exp_gauge027.run_exp7_b67_L4_vr_sigma_shard_task(**kw)
    if kind == "exp7_b67_L4_bc_T10_g27":
        return exp_gauge027.run_exp7_b67_L4_bc_T10_shard_task(**kw)
    if kind == "exp7_b66_diam4_4sh_vr_w2_g27":
        return exp_gauge027.run_exp7_b66_diam4_4shell_vr_w2_task(**kw)
    if kind == "exp7_b67_L4_T10_af_w2_g27":
        return exp_gauge027.run_exp7_b67_L4_T10_af_w2_task(**kw)
    if kind == "exp7_b67_pure_ym_highstat_w2_g27":
        return exp_gauge027.run_exp7_b67_pure_ym_highstat_L4_task(**kw)
    if kind == "exp7_b69_diam4_4sh_colder_vr_g28":
        return exp_gauge028.run_exp7_b69_diam4_4shell_colder_vr_task(**kw)
    if kind == "exp7_b69_unlocked_sm_alpha_g28":
        return exp_gauge028.run_exp7_b69_unlocked_sm_arm_alpha_task(**kw)
    if kind == "exp7_b69_tight_null_g28":
        return exp_gauge028.run_exp7_b69_tight_rewired_null_task(**kw)
    if kind == "exp7_b70_paired_T10_af_g28":
        return exp_gauge028.run_exp7_b70_paired_T10_nout4_af_task(**kw)
    if kind == "exp7_b70_L4_T6_sigma_g28":
        return exp_gauge028.run_exp7_b70_L4_T6_confined_sigma_task(**kw)
    if kind == "exp7_b70_L4_T10_deep_u1_bc_g28":
        return exp_gauge028.run_exp7_b70_L4_T10_deep_u1_bc_task(**kw)
    if kind == "exp7_b70_L4_T10_su3_bc_w2_g28":
        return exp_gauge028.run_exp7_b70_L4_T10_su3_bc_w2_task(**kw)
    raise ValueError(f"Unknown job kind: {kind}")


def build_jobs_gauge028(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Wave 1 (`--profile gauge-028`, 28 cleanly balanced shards across 20 CPU cores, longest first!):
      - Frontier 2A (`B70`, 8 shards): Paired `hot` + `cold` `4MN4FP_in2` (`n_out = 4, n_in = 2`)
        exact `L = 4, T = 10, m = 0.35` `SU(3)` `N_f^c(T=10)` closure across `N_f ∈ {30, 34, 38, 42}`!
      - Frontier 1B (`B69`, 9 shards): Multi-seed (`s1, s2` pairing with `g27`'s `s0` for `N = 3`!)
        live unlocked joint `(U_1, U_2, U_3, M)` co-evolution (`S³ T=64 ne200` & `ℝP³ T=76 ne240`,
        arm-sharded `fermion` + `controls`) + post-coevolution 3-group scale-resolved `α_eff(r)`
        + tightened-`tau_u1` 3-seed spatial-rewired null for `ℝP³ T=76 ne240`!
      - Frontier 1A (`B69`, 6 shards): Unscreened colder-`T = 6, m_u1 = 0.30, N_f = 20` 4-shell
        (`r = 1..4`) co-evolved `1/r` Coulomb `V(r)` + scale-resolved `α_eff(r)` + discrete spectral
        Debye-Yukawa fit on the exact healed `diam = 4` `S³ T=340` (`39` r=4 pairs) & `ℝP³ T=560`
        (`133` r=4 pairs) manifolds (`fermion_coev`, `quench_rough`, `boson_crump` separately sharded)!
      - Frontier 2B (`B70`, 3 shards): Deeper-confined `L = 4, T = 6` `SU(3)` (`m = 0.45, N_f = 12`,
        `|L| < 0.15`, `s0..s2`, `32` meas each = `96` configs) direct real-space `σ_12` closure!
      - Frontier 2C (`B70`, 2 shards): Deep-Coulomb `U(1)` (`N_f = 36, P_sp > 0.72`) `L = 4, T = 10`
        Banks–Casher `sv0`/`med16`/`ρ(0)` closure at BOTH `m_sea = 0.35` and `m_sea = 0.45`!"""
    import dataclasses as _dc
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # 1. LONGEST FIRST: B70 Paired hot+cold 4MN4FP_in2 (n_out=4) L=4 T=10 SU(3) N_f in {42, 38, 34, 30} (8 shards)
        for nf in (42, 38, 34, 30):
            for imode in ("cold", "hot"):
                add_if_needed(
                    "exp7_b70_paired_T10_af_g28", "exp7_kahler_dirac_u1",
                    f"g28_b70_af_su3_L4_T10_m035_Nf{nf}_{imode}",
                    f"b70_L4_4mn4fp_nout4_af_su3_T10_m035_Nf{nf}_{imode}_g28",
                    {
                        "L": 4, "T_val": 10, "nf": nf, "init_mode": imode, "sweep_id": sweep_id,
                        "mode": "local_strict_ke8_zv16_T3", "mass": 0.35, "m1_has": 0.70,
                        "tau": 0.56, "n_out": 4, "n_in": 2, "n_eq": 10, "n_ms": 12,
                        "calibration_passed": True,
                    },
                )
        # 2. B69 Part 1B: Multi-seed (s1, s2) live unlocked joint (U_1, U_2, U_3, M) + 3-group α_eff(r) (8 shards)
        for topo, tT, ne1 in (("RP3", 76, 240), ("S3", 64, 200)):
            sp_unl = _dc.asdict(exp_gauge026.StandardModelMatterSpec(
                n_qL=10, m_qL=0.34, q_qL=1, n_lL=12, m_lL=0.28, q_lL=3, n_eR=ne1, m_eR=0.18, q_eR=1,
            ))
            for s_i in (1, 2):
                for ag in ("fermion", "controls"):
                    add_if_needed(
                        "exp7_b69_unlocked_sm_alpha_g28", "exp7_kahler_dirac_u1",
                        f"g28_b69_unlocked_ne{ne1}_{topo}_T{tT}_s{s_i}_{ag}",
                        f"b69_sm_coev_alpha_unlocked_ne{ne1}_{topo}_T{tT}_s{s_i}_{ag}_g28",
                        {
                            "mode_tag": f"unlocked_ne{ne1}", "topo": topo, "target_T": tT,
                            "spec_dict": sp_unl, "seed_idx": s_i, "arm_group": ag, "sweep_id": sweep_id,
                            "n_outer": 24, "n_m_per_outer": 6, "n_u1_per_outer": 4, "n_u2_per_outer": 2,
                            "n_u3_per_outer": 2, "n_vr_sweeps": 20, "calibration_passed": True,
                        },
                    )
        # 3. B69 Part 1A: Unscreened colder-T=6 (m=0.30, Nf=20) 4-shell V(r) + α_eff(r) + Debye fit (6 shards)
        for topo, tT in (("RP3", 560), ("S3", 340)):
            for arm in ("fermion_coev", "quench_rough", "boson_crump"):
                add_if_needed(
                    "exp7_b69_diam4_4sh_colder_vr_g28", "exp7_kahler_dirac_u1",
                    f"g28_b69_4sh_vr_{topo}_T{tT}_Nt6_m030_Nf20_{arm}",
                    f"b69_diam4_4shell_colder_coulomb_{topo}_T{tT}_Nt6_m030_Nf20_{arm}_g28",
                    {
                        "topo": topo, "target_T": tT, "arm_label": arm, "sweep_id": sweep_id,
                        "T_time": 6, "m_u1": 0.30, "nf_u1": 20, "n_eq": 20, "n_ms": 64,
                        "tau_u1": 0.34, "n_steps_u1": 8, "calibration_passed": True,
                    },
                )
        # 4. B69 Tightened-tau_u1 RP3 T=76 ne240 3-seed spatial-rewired HMC null (1 shard)
        sp_rp240 = _dc.asdict(exp_gauge026.StandardModelMatterSpec(
            n_qL=10, m_qL=0.34, q_qL=1, n_lL=12, m_lL=0.28, q_lL=3, n_eR=240, m_eR=0.18, q_eR=1,
        ))
        add_if_needed(
            "exp7_b69_tight_null_g28", "exp7_kahler_dirac_u1",
            "g28_b69_null_cascade_RP3_T76_ne240",
            "b69_tight_rewired_null_cascade_RP3_T76_ne240_g28",
            {
                "null_label": "cascade_RP3_T76_ne240", "topo": "RP3", "target_T": 76,
                "spec_dict": sp_rp240, "sweep_id": sweep_id, "tau_u1_num": 0.08,
                "n_steps_u1": 22, "calibration_passed": True,
            },
        )
        # 5. B70 Part 2B: Deeper-confined L=4 T=6 SU(3) (m=0.45, Nf=12) 3-seed direct σ_12 closure (3 shards)
        for s_i in (0, 1, 2):
            add_if_needed(
                "exp7_b70_L4_T6_sigma_g28", "exp7_kahler_dirac_u1",
                f"g28_b70_L4_T6_vr_su3_m045_Nf12_s{s_i}",
                f"b70_L4_T6_4mn4fp_vr_su3_m045_Nf12_s{s_i}_g28",
                {
                    "mass": 0.45, "n_f": 12, "seed_idx": s_i, "sweep_id": sweep_id,
                    "L": 4, "T_time": 6, "m1_has": 0.75, "n_eq": 12, "n_ms": 32,
                    "n_out": 4, "n_in": 2, "tau_su3": 0.60, "calibration_passed": True,
                },
            )
        # 6. B70 Part 2C: Deep-Coulomb U(1) (Nf=36, P_sp > 0.72) L=4 T=10 Banks-Casher (2 shards: m=0.35 & 0.45)
        for m_sea in (0.35, 0.45):
            mtag = f"m{int(round(m_sea * 100)):03d}"
            add_if_needed(
                "exp7_b70_L4_T10_deep_u1_bc_g28", "exp7_kahler_dirac_u1",
                f"g28_b70_L4_bc_T10_u1_{mtag}_Nf36_s0",
                f"b70_L4_deep_coulomb_bc_T10_u1_{mtag}_Nf36_s0_g28",
                {
                    "m_sea": m_sea, "n_f": 36, "seed_idx": 0, "sweep_id": sweep_id,
                    "L": 4, "n_eq": 16, "n_cfg": 8, "tau_u1": 0.28, "n_steps_u1": 8,
                    "calibration_passed": True,
                },
            )
    return jobs


def build_jobs_gauge028_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Adaptive Wave 2 (`--profile gauge-028-wave2`, 12 surgical shards across dedicated physical cores,
    longest first!):
      1. `B70` Part 2A lower spinodal / cold-melting closure (`3` shards): `L = 4, T = 10` `SU(3)`
         `4MN4FP_in2` (`n_out = 4, n_in = 2`) cold starts at `N_f ∈ {28, 26, 22}` to nail the exact
         lower edge of the first-order coexistence loop below Wave 1's `N_f = 30` (`|L| = 0.427`)
         and `N_f = 38` hot-start live tunneling (`|L| = 0.011 -> 0.347`)!
      2. `B70` Part 2C direct real-space `σ_12` & `σ_13` `> +6σ` closure (`2` shards): seeds `s3, s4`
         on deeper-confined `L = 4, T = 6` `SU(3)` (`m = 0.45, N_f = 12`, pushing Wave 1's `+4.84σ`
         `N = 3` ensemble to `N = 5` / `160` configs cleanly past `+6σ`)!
      3. `B69` Part 1A healed `S³ T=340` & `ℝP³ T=560` 4-shell `R² > 0.98` + zero-hysteresis +
         fixed-`(m=0.30, Nf=20)` hot-`T = 4` vs colder-`T = 6` thermal Debye closure (`5` shards):
         - `ℝP³ T=560 Nt=6 fermion_coev` cold_pert zero-hysteresis confirmation of Wave 1's `R² = 0.98725`,
         - `S³ T=340 Nt=6 fermion_coev` cold_pert × 2 independent seeds (`w2c0, w2c1`) + long-eq hot (`w2h`,
           `n_eq = 48`) defeating Wave 1's single trapped hot-start vortex (`641` negative pairs),
         - `S³ T=340 Nt=4 fermion_coev` cold_pert (`w2t4`) for an exact fixed-`(m, N_f)` `T = 4 → 6`
           Boltzmann Debye-suppression comparison on the identical healed manifold!
      4. `B70` Part 2B `m = 0.35` `ρ(0)` + `U(1)` long-hot zero-hysteresis control (`2` shards):
         `SU(3)` `m = 0.35, N_f = 24` seed `s2` (`4MN4FP_in2` `n_out = 4`) + `U(1)` `m = 0.35, N_f = 36`
         long-eq hot-start (`n_eq = 48`) zero-hysteresis check!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # 1. LONGEST FIRST: B70 Part 2A L=4 T=10 SU(3) cold-melting spinodal (N_f in {28, 26, 22}, 3 shards)
        for nf in (28, 26, 22):
            add_if_needed(
                "exp7_b70_paired_T10_af_g28", "exp7_kahler_dirac_u1",
                f"g28_b70_af_su3_L4_T10_m035_Nf{nf}_cold_w2",
                f"b70_L4_4mn4fp_nout4_af_su3_T10_m035_Nf{nf}_cold_w2_g28",
                {
                    "L": 4, "T_val": 10, "nf": nf, "init_mode": "cold", "sweep_id": sweep_id,
                    "mode": "local_strict_ke8_zv16_T3", "mass": 0.35, "m1_has": 0.70,
                    "tau": 0.56, "n_out": 4, "n_in": 2, "n_eq": 10, "n_ms": 12,
                    "tag_suffix": "w2", "calibration_passed": True,
                },
            )
        # 2. B70 Part 2B: Extra SU(3) m=0.35 Nf=24 BC seed s2 (4MN4FP_in2 n_out=4, 1 shard)
        add_if_needed(
            "exp7_b70_L4_T10_su3_bc_w2_g28", "exp7_kahler_dirac_u1",
            "g28_b70_L4_bc_T10_su3_m035_Nf24_s2_w2",
            "b70_L4_4mn4fp_bc_T10_su3_m035_Nf24_s2_w2_g28",
            {
                "m_sea": 0.35, "n_f": 24, "seed_idx": 2, "sweep_id": sweep_id,
                "L": 4, "m1_has": 0.70, "n_eq": 10, "n_cfg": 4, "n_out": 4, "n_in": 2,
                "tau_su3": 0.56, "tag_suffix": "w2", "calibration_passed": True,
            },
        )
        # 3. B69 Part 1A: RP3 T=560 & S3 T=340 healed 4-shell closure + zero-hysteresis + T=4 vs T=6 (5 shards)
        for topo, tT, Nt, imode, neq, nms, soff, tsuf in [
            ("RP3", 560, 6, "cold_pert", 24, 64, 101, "w2c0"),
            ("S3",  340, 6, "cold_pert", 24, 80, 101, "w2c0"),
            ("S3",  340, 6, "cold_pert", 24, 80, 203, "w2c1"),
            ("S3",  340, 6, "hot",       48, 64, 307, "w2h"),
            ("S3",  340, 4, "cold_pert", 24, 80, 409, "w2t4"),
        ]:
            add_if_needed(
                "exp7_b69_diam4_4sh_colder_vr_g28", "exp7_kahler_dirac_u1",
                f"g28_b69_4sh_vr_{topo}_T{tT}_Nt{Nt}_m030_Nf20_fermion_coev_{tsuf}",
                f"b69_diam4_4shell_colder_coulomb_{topo}_T{tT}_Nt{Nt}_m030_Nf20_fermion_coev_{tsuf}_g28",
                {
                    "topo": topo, "target_T": tT, "arm_label": "fermion_coev", "sweep_id": sweep_id,
                    "T_time": Nt, "m_u1": 0.30, "nf_u1": 20, "n_eq": neq, "n_ms": nms,
                    "tau_u1": 0.34, "n_steps_u1": 8, "init_mode": imode, "seed_off": soff,
                    "tag_suffix": tsuf, "calibration_passed": True,
                },
            )
        # 4. B70 Part 2C: Deeper-confined L=4 T=6 SU(3) (m=0.45, Nf=12) seeds s3, s4 -> N=5 (>6σ!) (2 shards)
        for s_i in (3, 4):
            add_if_needed(
                "exp7_b70_L4_T6_sigma_g28", "exp7_kahler_dirac_u1",
                f"g28_b70_L4_T6_vr_su3_m045_Nf12_s{s_i}_w2",
                f"b70_L4_T6_4mn4fp_vr_su3_m045_Nf12_s{s_i}_w2_g28",
                {
                    "mass": 0.45, "n_f": 12, "seed_idx": s_i, "sweep_id": sweep_id,
                    "L": 4, "T_time": 6, "m1_has": 0.75, "n_eq": 12, "n_ms": 32,
                    "n_out": 4, "n_in": 2, "tau_su3": 0.60, "tag_suffix": "w2", "calibration_passed": True,
                },
            )
        # 5. B70 Part 2B: Long-equilibrated hot-start U(1) Nf=36 m=0.35 zero-hysteresis check (1 shard)
        add_if_needed(
            "exp7_b70_L4_T10_deep_u1_bc_g28", "exp7_kahler_dirac_u1",
            "g28_b70_L4_bc_T10_u1_m035_Nf36_s1_w2hot",
            "b70_L4_deep_coulomb_bc_T10_u1_m035_Nf36_s1_w2hot_g28",
            {
                "m_sea": 0.35, "n_f": 36, "seed_idx": 1, "sweep_id": sweep_id,
                "L": 4, "n_eq": 48, "n_cfg": 8, "tau_u1": 0.35, "n_steps_u1": 10,
                "init_mode": "hot", "tag_suffix": "w2hot", "calibration_passed": True,
            },
        )
    return jobs


def build_jobs_gauge027(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Wave 1 (`--profile gauge-027`, 37 cleanly balanced shards across 20 CPU cores, longest first!):
      - Frontier 2A (`B67`, 7 shards): Live `4MN4FP_in2` large-volume `L=4, T=10` `SU(3)` `β₀≡0` AF
        (`N_f ∈ {22, 30, 36, 42, 48}` = 5 shards) + `L=4, T=10` `U(1)` control (1 shard) + exact
        `L=4` pure-Wilson `SU(3)` plaquette & `T=4,6,8,10` deconfinement lookup (1 shard)!
      - Frontier 2B (`B67`, 6 shards): Live `4MN4FP_in2` direct `L=4, T=6` `σ(r)` (`SU(3)` `s0, s1` +
        matched `SU(2)` & `U(1)` `1/r`) AND cold-`T=10` `L=4` Banks–Casher (`SU(3)` `s0, s1` + `U(1)`)!
      - Frontier 1A (`B66`, 12 shards): Full 5-multiplet 1-gen SM `(q_L+u_R+d_R+ℓ_L+e_R)` multi-volume
        scaling (`S³ T=88` `s0..s2` & `ℝP³ T=96` `s0..s1`, arm-sharded `fermion` + `controls` = 10 shards)
        + tight-Creutz 3-seed rewired nulls (`S³ T=88` & `ℝP³ T=96` = 2 shards)!
      - Frontier 1B (`B66`, 9 shards): Deep-Coulomb (`P_{U(1)} ≳ 0.65`) cascade threshold mapping
        (`n_e1 ∈ {0_Z6, 24, 56, 96, 144, 200, 280}` on `S³ T=64` + `n_e1 ∈ {144, 240}` on `ℝP³ T=76`
        [using 6 `S³` + 2 `ℝP³` + 1 deep-unlocked null = 9 shards])!
      - Frontier 1C (`B66`, 3 shards): 4-shell (`diam = 4`, `T >= 220`) co-evolved real-space `1/r`
        Coulomb `V(r)` on `S³ T=260` (all 3 arms) & `ℝP³(sc2) T=360` (`fermion` + `controls`)!"""
    import dataclasses as _dc
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # 1. LONGEST FIRST: B67 Part 2A Live 4MN4FP_in2 L=4 T=10 m=0.35 SU(3) AF single-Nf shards (5 shards)
        for nf in (48, 42, 36, 30, 22):
            stag = f"Nf{nf}"
            add_if_needed(
                "exp7_b67_L4_T10_af_g27", "exp7_kahler_dirac_u1",
                f"g27_b67_af_su3_L4_T10_m035_{stag}",
                f"b67_L4_4mn4fp_af_su3_T10_m035_{stag}_g27",
                {
                    "group": "SU3", "L": 4, "T_val": 10, "nf_list": [nf], "sweep_id": sweep_id,
                    "mass": 0.35, "m1_has": 0.70, "tau": 0.56, "n_out": 4, "n_in": 2,
                    "n_eq": 12, "n_ms": 14, "shard_tag": stag, "calibration_passed": True,
                },
            )
        # 2. B67 Part 2B LONG: Cold-T=10 L=4 Banks-Casher SU(3) (2 independent seeds, 4MN4FP_in2, 4 cfgs each = 8 cfgs!)
        for s_i in (0, 1):
            add_if_needed(
                "exp7_b67_L4_bc_T10_g27", "exp7_kahler_dirac_u1",
                f"g27_b67_L4_bc_T10_su3_m045_Nf24_s{s_i}",
                f"b67_L4_4mn4fp_bc_T10_su3_m045_Nf24_s{s_i}_g27",
                {"group": "SU3", "seed_idx": s_i, "sweep_id": sweep_id, "L": 4, "m_sea": 0.45, "n_f": 24, "m1_has": 0.75, "n_eq": 10, "n_cfg": 4, "calibration_passed": True},
            )
        # 3. B67 Part 2B: Direct L=4 T=6 sigma(r) SU(3) (2 independent seeds, 4MN4FP_in2, 28 ms each = 56 cfgs!)
        for s_i in (0, 1):
            add_if_needed(
                "exp7_b67_L4_vr_sigma_g27", "exp7_kahler_dirac_u1",
                f"g27_b67_L4_T6_vr_su3_m045_Nf24_s{s_i}",
                f"b67_L4_T6_4mn4fp_vr_su3_m045_Nf24_s{s_i}_g27",
                {"group": "SU3", "mass": 0.45, "n_f": 24, "seed_idx": s_i, "sweep_id": sweep_id, "L": 4, "T_time": 6, "m1_has": 0.75, "n_eq": 12, "n_ms": 28, "calibration_passed": True},
            )
        # 4. B66 Part 1A: Full 5-Multiplet 1-Gen SM Multi-Volume Scaling (S3 T=88 s0..s2, RP3 T=96 s0..s1 — arm-sharded!)
        sp_1gen = _dc.asdict(exp_gauge026.StandardModelMatterSpec(
            n_qL=6, m_qL=0.36, q_qL=1,
            n_uR=6, m_uR=0.36, q_uR=4,
            n_dR=6, m_dR=0.36, q_dR=-2,
            n_lL=10, m_lL=0.28, q_lL=3,
            n_eR=16, m_eR=0.25, q_eR=6,
        ))
        for topo, tT, s_ids in (("RP3", 96, (0, 1)), ("S3", 88, (0, 1, 2))):
            for s_i in s_ids:
                for ag in ("fermion", "controls"):
                    add_if_needed(
                        "exp7_b66_full1gen_arm_g27", "exp7_kahler_dirac_u1",
                        f"g27_b66_full1gen_Z6_{topo}_T{tT}_s{s_i}_{ag}",
                        f"b66_sm_coev_full1gen_Z6_{topo}_T{tT}_s{s_i}_{ag}_g27",
                        {
                            "mode_tag": "full1gen_Z6", "topo": topo, "target_T": tT, "spec_dict": sp_1gen,
                            "seed_idx": s_i, "arm_group": ag, "sweep_id": sweep_id,
                            "n_outer": 24, "n_m_per_outer": 6, "n_u1_per_outer": 3, "n_u2_per_outer": 2, "n_u3_per_outer": 2,
                            "calibration_passed": True,
                        },
                    )
        for lbl, topo, tT in (("full1gen_Z6_RP3_T96", "RP3", 96), ("full1gen_Z6_S3_T88", "S3", 88)):
            add_if_needed(
                "exp7_b66_null_shard_g27", "exp7_kahler_dirac_u1",
                f"g27_b66_null_{lbl}",
                f"b66_tight_rewired_null_{lbl}_g27",
                {"null_label": lbl, "topo": topo, "target_T": tT, "spec_dict": sp_1gen, "sweep_id": sweep_id, "calibration_passed": True},
            )
        # 5. B66 Part 1C: 4-Shell (diam = 4, T >= 220) Co-Evolved Real-Space 1/r Coulomb V(r) (3 shards!)
        for ag in ("fermion", "controls"):
            add_if_needed(
                "exp7_b66_diam4_vr_g27", "exp7_kahler_dirac_u1",
                f"g27_b66_diam4_vr_RP3_T360_{ag}",
                f"b66_diam4_coev_coulomb_RP3_T360_T6_{ag}_g27",
                {"topo": "RP3", "target_T": 360, "arm_group": ag, "sweep_id": sweep_id, "T_time": 6, "m_u1": 0.25, "nf_u1": 28, "n_eq": 18, "n_ms": 40, "calibration_passed": True},
            )
        add_if_needed(
            "exp7_b66_diam4_vr_g27", "exp7_kahler_dirac_u1",
            "g27_b66_diam4_vr_S3_T260_all",
            "b66_diam4_coev_coulomb_S3_T260_T6_all_g27",
            {"topo": "S3", "target_T": 260, "arm_group": "all", "sweep_id": sweep_id, "T_time": 6, "m_u1": 0.25, "nf_u1": 28, "n_eq": 18, "n_ms": 40, "calibration_passed": True},
        )
        # 6. B66 Part 1B: Deep-Coulomb Cascade Threshold Map (n_e1 = 0_Z6, 32, 72, 128, 200, 280 on S3 + 128, 240 on RP3 + null!)
        def _cas_spec(ne1: int, z6: bool = False) -> dict[str, Any]:
            if z6:
                return _dc.asdict(exp_gauge026.StandardModelMatterSpec(n_qL=10, m_qL=0.34, q_qL=1, n_lL=12, m_lL=0.28, q_lL=3, n_eR=18, m_eR=0.25, q_eR=6))
            return _dc.asdict(exp_gauge026.StandardModelMatterSpec(n_qL=10, m_qL=0.34, q_qL=1, n_lL=12, m_lL=0.28, q_lL=3, n_eR=ne1, m_eR=0.18, q_eR=1))

        cascade_pts = [
            ("RP3", 76, "ne240", _cas_spec(240)),
            ("RP3", 76, "ne128", _cas_spec(128)),
            ("S3",  64, "ne280", _cas_spec(280)),
            ("S3",  64, "ne200", _cas_spec(200)),
            ("S3",  64, "ne128", _cas_spec(128)),
            ("S3",  64, "ne72",  _cas_spec(72)),
            ("S3",  64, "ne32",  _cas_spec(32)),
            ("S3",  64, "z6_ref", _cas_spec(0, z6=True)),
        ]
        for topo, tT, ptag, spd in cascade_pts:
            add_if_needed(
                "exp7_b66_cascade_pt_g27", "exp7_kahler_dirac_u1",
                f"g27_b66_cascade_{topo}_T{tT}_{ptag}",
                f"b66_deep_coulomb_cascade_{topo}_T{tT}_{ptag}_g27",
                {"topo": topo, "target_T": tT, "point_tag": ptag, "spec_dict": spd, "sweep_id": sweep_id, "n_eq": 24, "n_ms": 24, "n_u1_per_sw": 2, "tau_u1": 0.12, "n_steps_u1": 12, "calibration_passed": True},
            )
        add_if_needed(
            "exp7_b66_null_shard_g27", "exp7_kahler_dirac_u1",
            "g27_b66_null_cascade_S3_T64_ne200",
            "b66_tight_rewired_null_cascade_S3_T64_ne200_g27",
            {"null_label": "cascade_S3_T64_ne200", "topo": "S3", "target_T": 64, "spec_dict": _cas_spec(200), "sweep_id": sweep_id, "calibration_passed": True},
        )
        # 7. B67 Shorter Controls: L=4 T=10 U(1) AF, L=4 T=10 U(1) BC, L=4 T=6 SU(2) & U(1) Vr, and pure-YM lookup!
        add_if_needed(
            "exp7_b67_L4_bc_T10_g27", "exp7_kahler_dirac_u1",
            "g27_b67_L4_bc_T10_u1_m045_Nf24_s0",
            "b67_L4_4mn4fp_bc_T10_u1_m045_Nf24_s0_g27",
            {"group": "U1", "seed_idx": 0, "sweep_id": sweep_id, "L": 4, "m_sea": 0.45, "n_f": 24, "n_eq": 10, "n_cfg": 8, "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b67_L4_vr_sigma_g27", "exp7_kahler_dirac_u1",
            "g27_b67_L4_T6_vr_su2_m045_Nf24_s0",
            "b67_L4_T6_4mn4fp_vr_su2_m045_Nf24_s0_g27",
            {"group": "SU2", "mass": 0.45, "n_f": 24, "seed_idx": 0, "sweep_id": sweep_id, "L": 4, "T_time": 6, "n_eq": 14, "n_ms": 36, "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b67_L4_vr_sigma_g27", "exp7_kahler_dirac_u1",
            "g27_b67_L4_T6_vr_u1_m030_Nf20_s0",
            "b67_L4_T6_4mn4fp_vr_u1_m030_Nf20_s0_g27",
            {"group": "U1", "mass": 0.30, "n_f": 20, "seed_idx": 0, "sweep_id": sweep_id, "L": 4, "T_time": 6, "n_eq": 14, "n_ms": 36, "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b67_L4_T10_af_g27", "exp7_kahler_dirac_u1",
            "g27_b67_af_u1_L4_T10_m035_all",
            "b67_L4_4mn4fp_af_u1_T10_m035_all_g27",
            {"group": "U1", "L": 4, "T_val": 10, "nf_list": [10, 14, 18, 22], "sweep_id": sweep_id, "mass": 0.35, "n_eq": 12, "n_ms": 16, "shard_tag": "all", "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b67_pure_ym_match_g27", "exp7_kahler_dirac_u1",
            "g27_b67_pure_ym_match_L4",
            "b67_L4_pure_ym_plaq_and_deconf_match_g27",
            {"L": 4, "sweep_id": sweep_id, "mode": "local_strict_ke8_zv16_T3", "calibration_passed": True},
        )
    return jobs


def build_jobs_gauge027_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Adaptive Wave 2 (`--profile gauge-027-wave2`, 22 balanced shards across 20 CPU cores, longest first!):
      - Wave 2C (`B67`, 11 shards):
        * High-`N_f` `L=4, T=10` `SU(3)` `4MN4FP_in2` (`n_out=3`) crossing (`Nf=56, 66`) + cold-start
          equilibrium audit (`Nf=48 cold`) + 2nd-topology `pachner_2rule` `L=4, T=10` (`Nf=22, 36`) (5 shards)
        * Confined-phase `L=4, T=6` `SU(3)` direct real-space linear string tension `σ(r)` at
          `m=0.45, N_f=16` (`4MN4FP_in2` `n_out=3`, 2 seeds `s0, s1` — strictly below `T=6` deconfinement!) (2 shards)
        * Deep-Coulomb vs. confining `L=4, T=10` Banks–Casher at `m_sea=0.35, N_f=24` (`SU(3)` `s0, s1`
          + `U(1)` `s0` — deep Coulomb `U(1)` `P_sp > 0.68` vs. deeply confined `SU(3)` `|L| ~ 0.05`!) (3 shards)
        * High-statistics (`160` sweeps/β, hot+cold `T=8, 10`) pure-YM `L=4` `T=4..10` 2-loop benchmark (1 shard)
      - Wave 2B (`B66`, 7 shards):
        * `full1gen_Z6` `ℝP³ T=96` 3rd seed `s2` (`fermion` + `controls`) → matched `N=3` seeds on both topologies! (2 shards)
        * Live simultaneous joint `(U_1, U_2, U_3, M)` co-evolution (`β₀≡0, λ_R≡0, ZERO caps`) at the
          Wave-1-discovered deep-Coulomb unlocked cascade point (`n_e1=200` `S³ T=64` & `n_e1=240` `ℝP³ T=76`,
          arm-sharded `fermion` + `controls`) (4 shards)
        * Tight-Creutz 3-seed spatial-rewired null for `ℝP³ T=76 ne240` (1 shard)
      - Wave 2A (`B66`, 4 shards):
        * True 4-shell (`r = 1, 2, 3, 4`!) co-evolved real-space `1/r` Coulomb `V(r)` on properly healed
          zero-gravity (`λ_R=0`), cap-free Sakharov + live 4D `(U_1, M)` co-evolved `S³ T=340` (`46` r=4 pairs)
          & `ℝP³(sc2) T=560` (`163` r=4 pairs) at `T=4, m_u1=0.22, nf_u1=36` (`fermion` + `controls`) (4 shards)!"""
    import dataclasses as _dc
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # 1. LONGEST FIRST: B67 L=4 T=10 SU(3) 4MN4FP_in2 (n_out=3) high-Nf + cold-start + p2r shards (5 shards)
        for mode, nf, imode in (
            ("local_strict_ke8_zv16_T3", 66, "hot"),
            ("local_strict_ke8_zv16_T3", 56, "hot"),
            ("local_strict_ke8_zv16_T3", 48, "cold"),
            ("pachner_2rule_ergodic_T3", 36, "hot"),
            ("pachner_2rule_ergodic_T3", 22, "hot"),
        ):
            mshort = "" if mode == "local_strict_ke8_zv16_T3" else "_p2r"
            itag = "" if imode == "hot" else f"_{imode}"
            add_if_needed(
                "exp7_b67_L4_T10_af_w2_g27", "exp7_kahler_dirac_u1",
                f"g27_b67_af_su3{mshort}_L4_T10_m035_Nf{nf}{itag}_w2",
                f"b67_L4_4mn4fp_af_su3{mshort}_T10_m035_Nf{nf}{itag}_w2_g27",
                {"L": 4, "T_val": 10, "nf": nf, "sweep_id": sweep_id, "mode": mode, "init_mode": imode, "mass": 0.35, "m1_has": 0.70, "tau": 0.52, "n_out": 3, "n_in": 2, "n_eq": 9, "n_ms": 11, "calibration_passed": True},
            )
        # 2. B67 Deep-Coulomb vs Confining L=4 T=10 Banks-Casher (m_sea=0.35, Nf=24 — SU3 s0, s1 + U1 s0) (3 shards)
        for s_i in (0, 1):
            add_if_needed(
                "exp7_b67_L4_bc_T10_g27", "exp7_kahler_dirac_u1",
                f"g27_b67_L4_bc_T10_su3_m035_Nf24_s{s_i}_w2",
                f"b67_L4_4mn4fp_bc_T10_su3_m035_Nf24_s{s_i}_w2_g27",
                {"group": "SU3", "seed_idx": s_i, "sweep_id": sweep_id, "L": 4, "m_sea": 0.35, "n_f": 24, "m1_has": 0.70, "n_eq": 8, "n_cfg": 4, "n_out": 3, "n_in": 2, "tau_su3": 0.52, "tag_suffix": "w2", "calibration_passed": True},
            )
        # 3. B67 Confined-Phase L=4 T=6 SU(3) Direct Linear String Tension sigma(r) (m=0.45, Nf=16, s0 & s1) (2 shards)
        for s_i in (0, 1):
            add_if_needed(
                "exp7_b67_L4_vr_sigma_g27", "exp7_kahler_dirac_u1",
                f"g27_b67_L4_T6_vr_su3_m045_Nf16_s{s_i}_w2",
                f"b67_L4_T6_4mn4fp_vr_su3_m045_Nf16_s{s_i}_w2_g27",
                {"group": "SU3", "mass": 0.45, "n_f": 16, "seed_idx": s_i, "sweep_id": sweep_id, "L": 4, "T_time": 6, "m1_has": 0.75, "n_eq": 10, "n_ms": 24, "n_out": 3, "n_in": 2, "tau_su3": 0.52, "tag_suffix": "w2", "calibration_passed": True},
            )
        # 4. B66 Wave 2B: Live Joint (U_1, U_2, U_3, M) Co-Evolution at Unlocked Cascade Point + RP3 T=96 s2! (7 shards)
        sp_1gen = _dc.asdict(exp_gauge026.StandardModelMatterSpec(
            n_qL=6, m_qL=0.36, q_qL=1, n_uR=6, m_uR=0.36, q_uR=4,
            n_dR=6, m_dR=0.36, q_dR=-2, n_lL=10, m_lL=0.28, q_lL=3, n_eR=16, m_eR=0.25, q_eR=6,
        ))
        for ag in ("fermion", "controls"):
            add_if_needed(
                "exp7_b66_full1gen_arm_g27", "exp7_kahler_dirac_u1",
                f"g27_b66_full1gen_Z6_RP3_T96_s2_{ag}_w2",
                f"b66_sm_coev_full1gen_Z6_RP3_T96_s2_{ag}_w2_g27",
                {"mode_tag": "full1gen_Z6", "topo": "RP3", "target_T": 96, "spec_dict": sp_1gen, "seed_idx": 2, "arm_group": ag, "sweep_id": sweep_id, "n_outer": 24, "n_m_per_outer": 6, "n_u1_per_outer": 3, "n_u2_per_outer": 2, "n_u3_per_outer": 2, "tag_suffix": "w2", "calibration_passed": True},
            )
        for topo, tT, ne1 in (("RP3", 76, 240), ("S3", 64, 200)):
            sp_unl = _dc.asdict(exp_gauge026.StandardModelMatterSpec(
                n_qL=10, m_qL=0.34, q_qL=1, n_lL=12, m_lL=0.28, q_lL=3, n_eR=ne1, m_eR=0.18, q_eR=1,
            ))
            for ag in ("fermion", "controls"):
                add_if_needed(
                    "exp7_b66_full1gen_arm_g27", "exp7_kahler_dirac_u1",
                    f"g27_b66_unlocked_ne{ne1}_{topo}_T{tT}_s0_{ag}_w2",
                    f"b66_sm_coev_unlocked_ne{ne1}_{topo}_T{tT}_s0_{ag}_w2_g27",
                    {"mode_tag": f"unlocked_ne{ne1}", "topo": topo, "target_T": tT, "spec_dict": sp_unl, "seed_idx": 0, "arm_group": ag, "sweep_id": sweep_id, "n_outer": 24, "n_m_per_outer": 6, "n_u1_per_outer": 4, "n_u2_per_outer": 2, "n_u3_per_outer": 2, "tag_suffix": "w2", "calibration_passed": True},
                )
        sp_rp240 = _dc.asdict(exp_gauge026.StandardModelMatterSpec(n_qL=10, m_qL=0.34, q_qL=1, n_lL=12, m_lL=0.28, q_lL=3, n_eR=240, m_eR=0.18, q_eR=1))
        add_if_needed(
            "exp7_b66_null_shard_g27", "exp7_kahler_dirac_u1",
            "g27_b66_null_cascade_RP3_T76_ne240_w2",
            "b66_tight_rewired_null_cascade_RP3_T76_ne240_w2_g27",
            {"null_label": "cascade_RP3_T76_ne240", "topo": "RP3", "target_T": 76, "spec_dict": sp_rp240, "sweep_id": sweep_id, "tag_suffix": "w2", "calibration_passed": True},
        )
        # 5. B66 Wave 2A: True 4-Shell (r=1..4) Co-Evolved Real-Space 1/r Coulomb V(r) on S3 T=340 & RP3 T=560 (4 shards)
        for topo, tT in (("RP3", 560), ("S3", 340)):
            for ag in ("fermion", "controls"):
                add_if_needed(
                    "exp7_b66_diam4_4sh_vr_w2_g27", "exp7_kahler_dirac_u1",
                    f"g27_b66_diam4_4sh_vr_{topo}_T{tT}_{ag}_w2",
                    f"b66_diam4_4shell_coev_coulomb_{topo}_T{tT}_T4_{ag}_w2_g27",
                    {"topo": topo, "target_T": tT, "arm_group": ag, "sweep_id": sweep_id, "T_time": 4, "m_u1": 0.22, "nf_u1": 36, "n_eq": 20, "n_ms": 56, "calibration_passed": True},
                )
        # 6. B67 Shorter Controls: L=4 T=10 U(1) BC (m_sea=0.35, Nf=24) & High-Stat Pure-YM T=4..10 Benchmark (2 shards)
        add_if_needed(
            "exp7_b67_L4_bc_T10_g27", "exp7_kahler_dirac_u1",
            "g27_b67_L4_bc_T10_u1_m035_Nf24_s0_w2",
            "b67_L4_4mn4fp_bc_T10_u1_m035_Nf24_s0_w2_g27",
            {"group": "U1", "seed_idx": 0, "sweep_id": sweep_id, "L": 4, "m_sea": 0.35, "n_f": 24, "n_eq": 10, "n_cfg": 6, "tag_suffix": "w2", "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b67_pure_ym_highstat_w2_g27", "exp7_kahler_dirac_u1",
            "g27_b67_pure_ym_highstat_L4_w2",
            "b67_L4_pure_ym_highstat_T4_10_w2_g27",
            {"L": 4, "sweep_id": sweep_id, "mode": "local_strict_ke8_zv16_T3", "calibration_passed": True},
        )
    return jobs


def build_jobs_gauge026(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Wave 1 (`--profile gauge-026`, 31 cleanly balanced shards across 20 CPU cores, longest first!):
      - Frontier 2B (`B64`, 2 shards): `m = 0.10, L = 4, T = 4` peak `χ_P` volume invariance (`Nf=10`, hot/cold, `T_MD = 60.8`)!
      - Frontier 2A (`B64`, 10 shards): Large-volume `L = 4` (`2.37×` vol) zero-dial (`β₀ ≡ 0`) multi-`T` (`T=4→6→8`)
        `SU(3)` AF scaling (5 single-`Nf` `T=8` shards + 2 `T=6` + 2 `T=4`) vs. `U(1)` on identical `L=4` complex (1 shard)!
      - Frontier 1C (`B63`, 4 shards): Colder `T = 8, m ∈ {0.55, 0.60}, N_f = 28` `σ_12(SU3) > σ_12(SU2)` closure on
        co-evolved `S³ T=135` & `ℝP³ T=180`!
      - Frontier 1A (`B63`, 9 shards): Full SM Bifundamental `q_L: (2, 3)_{+1} + ℓ_L: (2, 1)_{+3} + e_R` joint `(U_1,U_2,U_3,M)`
        co-evolution (`Tong Z_6` `(+1,+3,+6)` `S³ T=64` `s0..s2` & `ℝP³ T=76` `s0..s1`; single-integer quotient-breaking
        `e_1:(1,1)_{+1}` `(+1,+3,+1)` `S³ T=64` `s0..s1` & `ℝP³ T=76` `s0`) + tight-Creutz 3-seed rewired nulls shard!
      - Frontier 1B (`B63`, 4 shards): Direct real-space `1/r` Coulomb (`T=6`) & cold-`T=10` Banks–Casher chiral spectrum
        directly on triple-SM co-evolved `S³ T=108` & `ℝP³ T=120` (incl. flat `ℤ₂`-torsion twist)!
      - Frontier 2C (`B64`, 2 shards): Takaishi–de Forcrand `4MN4FP` (`arXiv:hep-lat/0505020`) `O(h⁴)` & head-to-head
        benchmark (`2LF` vs `2MN` vs `4MN4FP` vs `4MN4FP_in2`) on `L=4, T=4, m=0.15` & `L=4, T=8, m=0.35`!"""
    import dataclasses as _dc
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # 1. LONGEST FIRST: B64 Part 2B L=4, T=4, m=0.10, Nf=10 hot/cold chiral susceptibility (2 shards, T_MD=60.8)
        for sk in ("hot", "cold"):
            add_if_needed(
                "exp7_b64_su3_chiral_g26", "exp7_kahler_dirac_u1",
                f"g26_b64_su3_chiral_L4_T4_m010_Nf10_{sk}",
                f"b64_su3_chiral_has2mn_L4_T4_m010_Nf10_{sk}_g26",
                {
                    "L": 4, "n_f": 10, "start_kind": sk, "sweep_id": sweep_id,
                    "mass": 0.10, "m1_has": 0.42, "T": 4, "tau": 0.62,
                    "n_out": 8, "n_in": 1, "n_equil": 44, "n_meas": 54, "cg_rtol": 1e-5,
                    "scheme": "2MN", "calibration_passed": True,
                },
            )
        # 2. B64 Part 2A LONGEST: L=4, T=8, m=0.35 SU(3) AF single-Nf shards (5 shards!)
        for nf in (26, 22, 18, 14, 10):
            stag = f"Nf{nf}"
            add_if_needed(
                "exp7_b64_L4_af_g26", "exp7_kahler_dirac_u1",
                f"g26_b64_af_su3_L4_T8_m035_{stag}",
                f"b64_L4_zero_dial_af_su3_T8_m035_{stag}_g26",
                {
                    "group": "SU3", "L": 4, "T_list": [8], "nf_list": [nf], "sweep_id": sweep_id,
                    "mass": 0.35, "m1_has": 0.70, "n_eq": 12, "n_ms": 18, "shard_tag": stag,
                    "calibration_passed": True,
                },
            )
        # 3. B63 Part 1C: Colder T=8, m=0.55 & 0.60, Nf=28 sigma_12(SU3) > sigma_12(SU2) on co-evolved S3 & RP3 (4 shards!)
        for topo, tT in (("RP3", 180), ("S3", 135)):
            for mv in (0.55, 0.60):
                mtag = f"m{int(round(mv * 100)):03d}"
                add_if_needed(
                    "exp7_b63_coev_T8_sig12_g26", "exp7_kahler_dirac_u1",
                    f"g26_b63_coev_T8_sig12_{topo}_T{tT}_{mtag}_Nf28",
                    f"b63_coev_T8_sigma12_closure_{topo}_T{tT}_{mtag}_Nf28_g26",
                    {"topo": topo, "target_T": tT, "mass": mv, "sweep_id": sweep_id, "T_time": 8, "n_f": 28, "n_eq": 16, "n_ms": 44, "calibration_passed": True},
                )
        # 4. B63 Part 1A: Full SM Bifundamental q_L:(2,3)_{+1} + l_L:(2,1)_{+3} + e_R Joint (U1,U2,U3,M) Co-Evolution (8 shards + 1 nulls shard!)
        sp_z6 = _dc.asdict(exp_gauge026.sm_spec_bifund_tong_z6(n_qL=10, n_lL=12, n_eR=18, m_qL=0.34, m_lL=0.28, m_eR=0.25))
        sp_brk = _dc.asdict(exp_gauge026.sm_spec_bifund_lepton_break(n_qL=10, n_lL=14, n_e1=30, m_qL=0.34, m_lL=0.26, m_e1=0.21, q_lL=3))
        bifund_specs = [
            ("tongZ6_qL", "RP3", 76, sp_z6,  [0], "s0"),
            ("tongZ6_qL", "RP3", 76, sp_z6,  [1], "s1"),
            ("tongZ6_qL", "S3",  64, sp_z6,  [0], "s0"),
            ("tongZ6_qL", "S3",  64, sp_z6,  [1], "s1"),
            ("tongZ6_qL", "S3",  64, sp_z6,  [2], "s2"),
            ("lepBrk_qL", "RP3", 76, sp_brk, [0], "s0"),
            ("lepBrk_qL", "S3",  64, sp_brk, [0], "s0"),
            ("lepBrk_qL", "S3",  64, sp_brk, [1], "s1"),
        ]
        for mtag, topo, tT, spd, sids, stag in bifund_specs:
            add_if_needed(
                "exp7_b63_bifund_sm_g26", "exp7_kahler_dirac_u1",
                f"g26_b63_bifund_{mtag}_{topo}_T{tT}_{stag}",
                f"b63_bifund_sm_joint_um_{mtag}_{topo}_T{tT}_{stag}_g26",
                {
                    "mode_tag": mtag, "topo": topo, "target_T": tT, "spec_dict": spd,
                    "seed_indices": sids, "sweep_id": sweep_id,
                    "n_outer": 24, "n_m_per_outer": 6, "n_u1_per_outer": 3, "n_u2_per_outer": 2, "n_u3_per_outer": 2,
                    "shard_tag": stag, "calibration_passed": True,
                },
            )
        add_if_needed(
            "exp7_b63_bifund_nulls_g26", "exp7_kahler_dirac_u1",
            "g26_b63_bifund_rewired_nulls_w1",
            "b63_bifund_sm_tight_rewired_nulls_w1_g26",
            {
                "null_specs": [
                    ("tongZ6_qL_S3_T64",  "S3",  64, sp_z6),
                    ("tongZ6_qL_RP3_T76", "RP3", 76, sp_z6),
                    ("lepBrk_qL_S3_T64",  "S3",  64, sp_brk),
                    ("lepBrk_qL_RP3_T76", "RP3", 76, sp_brk),
                ],
                "sweep_id": sweep_id, "tag_suffix": "w1", "calibration_passed": True,
            },
        )
        # 5. B64 Part 2C: 4MN4FP Head-to-Head Benchmark (2 shards!)
        add_if_needed(
            "exp7_b64_4mn4fp_bench_g26", "exp7_kahler_dirac_u1",
            "g26_b64_4mn4fp_bench_coldT8_L4_T8_m035_Nf18",
            "b64_4mn4fp_hmc_benchmark_coldT8_L4_T8_m035_Nf18_g26",
            {"bench_tag": "coldT8", "L": 4, "T": 8, "mass": 0.35, "m1_has": 0.70, "n_f": 18, "sweep_id": sweep_id, "tau": 0.60, "n_eq": 8, "n_ms": 14, "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b64_4mn4fp_bench_g26", "exp7_kahler_dirac_u1",
            "g26_b64_4mn4fp_bench_chiral_L4_T4_m015_Nf12",
            "b64_4mn4fp_hmc_benchmark_chiral_L4_T4_m015_Nf12_g26",
            {"bench_tag": "chiral", "L": 4, "T": 4, "mass": 0.15, "m1_has": 0.48, "n_f": 12, "sweep_id": sweep_id, "tau": 0.65, "n_eq": 8, "n_ms": 16, "calibration_passed": True},
        )
        # 6. B63 Part 1B: Direct 1/r Coulomb & Cold-T=10 Banks-Casher directly on Triple-SM Co-Evolved Spacetimes (4 shards!)
        for topo, tT in (("RP3", 120), ("S3", 108)):
            add_if_needed(
                "exp7_b63_tripleSM_bc_g26", "exp7_kahler_dirac_u1",
                f"g26_b63_tripleSM_coev_bc_T10_{topo}_T{tT}",
                f"b63_tripleSM_coev_banks_casher_T10_{topo}_T{tT}_g26",
                {"topo": topo, "target_T": tT, "sweep_id": sweep_id, "use_bifund": False, "m_sea": 0.45, "n_f": 24, "n_cfg": 8, "calibration_passed": True},
            )
            add_if_needed(
                "exp7_b63_tripleSM_vr_g26", "exp7_kahler_dirac_u1",
                f"g26_b63_tripleSM_coev_vr_{topo}_T{tT}",
                f"b63_tripleSM_coev_realspace_coulomb_{topo}_T{tT}_T6_g26",
                {"topo": topo, "target_T": tT, "sweep_id": sweep_id, "use_bifund": False, "T_time": 6, "m_u1": 0.25, "nf_u1": 28, "calibration_passed": True},
            )
        # 7. B64 Part 2A Remaining: L=4 T=6 (2 shards), T=4 (2 shards), and L=4 U(1) control T=4,6,8 (1 shard)
        for grp, tlist, nfl, stag, neq, nms in (
            ("SU3", [6], [16, 22], "hi", 12, 18),
            ("SU3", [6], [8, 12],  "lo", 12, 18),
            ("SU3", [4], [14, 22], "hi", 14, 20),
            ("SU3", [4], [4, 8],   "lo", 14, 20),
            ("U1",  [4, 6, 8], [6, 10, 14, 18], "all", 14, 20),
        ):
            ttag = "_".join(f"T{t}" for t in tlist)
            add_if_needed(
                "exp7_b64_L4_af_g26", "exp7_kahler_dirac_u1",
                f"g26_b64_af_{grp.lower()}_L4_{ttag}_m035_{stag}",
                f"b64_L4_zero_dial_af_{grp.lower()}_{ttag}_m035_{stag}_g26",
                {
                    "group": grp, "L": 4, "T_list": tlist, "nf_list": nfl, "sweep_id": sweep_id,
                    "mass": 0.35, "m1_has": 0.70, "n_eq": neq, "n_ms": nms, "shard_tag": stag,
                    "calibration_passed": True,
                },
            )
    return jobs


def build_jobs_gauge026_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Adaptive Wave 2 (`--profile gauge-026-wave2`, 19 balanced shards on 20 CPU cores — ZERO queue tail!):
      - Wave 2A (`B63`, 7 shards):
          * FIRST Full 5-Multiplet 1-Generation SM `(q_L + u_R + d_R + ℓ_L + e_R)` joint `(U_1, U_2, U_3, M)`
            co-evolution (`full1gen_Z6`, exact Tong `ℤ_6` across ALL 5 SM matter sectors on `S³ T=64` & `ℝP³ T=76`)!
          * Deep Coulomb-phase single-integer quotient breaking (`lepBrk_deep_qL`, `n_e1=44, m_e1=0.16`) testing
            the full two-step cascade `U(1) → SU(2) → SU(3)` directly through bifundamental `q_L: (2, 3)_{+1}`!
          * Tight-Creutz 3-seed spatial-rewired nulls (`w2`) for all 4 Wave 2 bifundamental SM configs!
      - Wave 2B (`B63`, 5 shards):
          * `S³ T=135` colder `T = 8, m ∈ {0.64, 0.68}, N_f = 28` `σ_12(SU3) > σ_12(SU2)` `> 5σ` closure
            (matching Wave 1's `+6.93σ` `ℝP³` sweet spot `P_sp(SU3) ≈ 0.50–0.54`)!
          * Larger `diam = 4` (`S³ T=144` & `ℝP³ T=156`) triple-SM co-evolved real-space `1/r` Coulomb (`m_u1=0.22, nf_u1=36`)!
          * Deeper-Coulomb cold-`T = 10` Banks–Casher on triple-SM co-evolved `S³ T=108` (`m_sea=0.40, N_f=30`)!
      - Wave 2C (`B64`, 7 shards):
          * LIVE `4MN4FP_in2` production deployment (`n_out=4, n_in=2, T_MD = 60.8`) at the EXACT chiral-limit
            `m = 0.10, L = 4, T = 4` susceptibility peak (`N_f ∈ {6, 8}`, `hot` & `cold` = 4 shards)!
          * Independent 2nd-topology `pachner_2rule_ergodic_T3` `L = 4` `SU(3)` AF universality (`T=4` + `T=8 Nf=14, 26` = 3 shards)!"""
    import dataclasses as _dc
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # 1. Wave 2B: S³ T=135 T=8 m=0.64, 0.68 sigma_12(SU3) > sigma_12(SU2) closure (2 shards)
        for mv in (0.64, 0.68):
            mtag = f"m{int(round(mv * 100)):03d}"
            add_if_needed(
                "exp7_b63_coev_T8_sig12_g26", "exp7_kahler_dirac_u1",
                f"g26_b63_coev_T8_sig12_S3_T135_{mtag}_Nf28_w2",
                f"b63_coev_T8_sigma12_closure_S3_T135_{mtag}_Nf28_w2_g26",
                {"topo": "S3", "target_T": 135, "mass": mv, "sweep_id": sweep_id, "T_time": 8, "n_f": 28, "n_eq": 14, "n_ms": 44, "tag_suffix": "w2", "calibration_passed": True},
            )
        # 2. Wave 2C: Independent 2nd-topology pachner_2rule_ergodic_T3 L=4 SU(3) AF universality (3 shards)
        for tlist, nfl, stag, neq, nms in (
            ([8], [26],        "Nf26", 12, 18),
            ([8], [14],        "Nf14", 12, 18),
            ([4], [4, 8, 14],  "all",  14, 20),
        ):
            ttag = "_".join(f"T{t}" for t in tlist)
            add_if_needed(
                "exp7_b64_L4_af_g26", "exp7_kahler_dirac_u1",
                f"g26_b64_af_su3_p2r_L4_{ttag}_m035_{stag}_w2",
                f"b64_L4_zero_dial_af_su3_p2r_{ttag}_m035_{stag}_w2_g26",
                {
                    "group": "SU3", "L": 4, "T_list": tlist, "nf_list": nfl, "sweep_id": sweep_id,
                    "mode": "pachner_2rule_ergodic_T3", "mass": 0.35, "m1_has": 0.70,
                    "n_eq": neq, "n_ms": nms, "shard_tag": stag, "tag_suffix": "w2", "calibration_passed": True,
                },
            )
        # 3. Wave 2C: Live 4MN4FP_in2 production deployment on L=4, T=4, m=0.10 exact peak χ_P (Nf=6, 8 hot/cold = 4 shards)
        for nf in (8, 6):
            for sk in ("hot", "cold"):
                add_if_needed(
                    "exp7_b64_su3_chiral_g26", "exp7_kahler_dirac_u1",
                    f"g26_b64_su3_chiral_L4_T4_m010_Nf{nf}_{sk}_w2",
                    f"b64_su3_chiral_has4mn4fp_in2_L4_T4_m010_Nf{nf}_{sk}_w2_g26",
                    {
                        "L": 4, "n_f": nf, "start_kind": sk, "sweep_id": sweep_id,
                        "mass": 0.10, "m1_has": 0.42, "T": 4, "tau": 0.62,
                        "n_out": 4, "n_in": 2, "n_equil": 44, "n_meas": 54, "cg_rtol": 1e-5,
                        "scheme": "4MN4FP_in2", "tag_suffix": "w2", "calibration_passed": True,
                    },
                )
        # 4. Wave 2A: Full 5-multiplet 1-gen SM (full1gen_Z6) + Deep Coulomb Quotient Breaking (lepBrk_deep_qL) + Nulls (7 shards)
        sp_1gen = _dc.asdict(exp_gauge026.StandardModelMatterSpec(
            n_qL=6, m_qL=0.36, q_qL=1,
            n_uR=6, m_uR=0.36, q_uR=4,
            n_dR=6, m_dR=0.36, q_dR=-2,
            n_lL=10, m_lL=0.28, q_lL=3,
            n_eR=16, m_eR=0.25, q_eR=6,
        ))
        sp_deep = _dc.asdict(exp_gauge026.sm_spec_bifund_lepton_break(
            n_qL=10, n_lL=16, n_e1=44, m_qL=0.34, m_lL=0.24, m_e1=0.16, q_lL=3,
        ))
        for mtag, topo, tT, spd, sids, stag in (
            ("full1gen_Z6",   "RP3", 76, sp_1gen, [0], "s0"),
            ("full1gen_Z6",   "S3",  64, sp_1gen, [0], "s0"),
            ("full1gen_Z6",   "S3",  64, sp_1gen, [1], "s1"),
            ("lepBrk_deep_qL","RP3", 76, sp_deep, [0], "s0"),
            ("lepBrk_deep_qL","S3",  64, sp_deep, [0], "s0"),
            ("lepBrk_deep_qL","S3",  64, sp_deep, [1], "s1"),
        ):
            add_if_needed(
                "exp7_b63_bifund_sm_g26", "exp7_kahler_dirac_u1",
                f"g26_b63_bifund_{mtag}_{topo}_T{tT}_{stag}_w2",
                f"b63_bifund_sm_joint_um_{mtag}_{topo}_T{tT}_{stag}_w2_g26",
                {
                    "mode_tag": mtag, "topo": topo, "target_T": tT, "spec_dict": spd,
                    "seed_indices": sids, "sweep_id": sweep_id,
                    "n_outer": 24, "n_m_per_outer": 6, "n_u1_per_outer": 3, "n_u2_per_outer": 2, "n_u3_per_outer": 2,
                    "shard_tag": stag, "tag_suffix": "w2", "calibration_passed": True,
                },
            )
        add_if_needed(
            "exp7_b63_bifund_nulls_g26", "exp7_kahler_dirac_u1",
            "g26_b63_bifund_rewired_nulls_w2",
            "b63_bifund_sm_tight_rewired_nulls_w2_g26",
            {
                "null_specs": [
                    ("full1gen_Z6_S3_T64",     "S3",  64, sp_1gen),
                    ("full1gen_Z6_RP3_T76",    "RP3", 76, sp_1gen),
                    ("lepBrk_deep_qL_S3_T64",  "S3",  64, sp_deep),
                    ("lepBrk_deep_qL_RP3_T76", "RP3", 76, sp_deep),
                ],
                "sweep_id": sweep_id, "tag_suffix": "w2", "calibration_passed": True,
            },
        )
        # 5. Wave 2B: diam=4 Triple-SM V(r) Coulomb (S³ T=144, ℝP³ T=156) + Deeper S³ T=10 Banks-Casher (3 shards)
        for topo, tT in (("RP3", 156), ("S3", 144)):
            add_if_needed(
                "exp7_b63_tripleSM_vr_g26", "exp7_kahler_dirac_u1",
                f"g26_b63_tripleSM_coev_vr_{topo}_T{tT}_w2",
                f"b63_tripleSM_coev_realspace_coulomb_{topo}_T{tT}_T6_w2_g26",
                {"topo": topo, "target_T": tT, "sweep_id": sweep_id, "use_bifund": False, "T_time": 6, "m_u1": 0.22, "nf_u1": 36, "tag_suffix": "w2", "calibration_passed": True},
            )
        add_if_needed(
            "exp7_b63_tripleSM_bc_g26", "exp7_kahler_dirac_u1",
            "g26_b63_tripleSM_coev_bc_T10_S3_T108_w2",
            "b63_tripleSM_coev_banks_casher_T10_S3_T108_w2_g26",
            {"topo": "S3", "target_T": 108, "sweep_id": sweep_id, "use_bifund": False, "m_sea": 0.40, "n_f": 30, "n_cfg": 8, "tag_suffix": "w2", "calibration_passed": True},
        )
    return jobs


def build_jobs_gauge025(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Wave 1 (`--profile gauge-025`, 32 finely-sharded balanced jobs across 20 CPU cores, longest first!):
      - Frontier 2A (`B61` Part A, 10 shards): Chiral-limit `m = 0.15` (`m_1 = 0.48`) long-`T_MD` (`>= 60`)
        Hasenbusch+`2MN` `SU(3)` `β₀ ≡ 0` `hot`-vs-`cold` phase-diagram test on `L = 4` (`N_f ∈ {16, 12}`)
        and `L = 3` (`N_f ∈ {16, 12, 8}`)!
      - Frontier 2B (`B61` Part B, 7 shards): Multi-temperature (`T = 4 → 6 → 8`) zero-dial (`β₀ ≡ 0`)
        asymptotic-freedom scaling `N_f^c(T)` at `m = 0.35` (`N_f ∈ {8, 14, 20, 26, 32, 38}`) for `SU(3)`
        (6 balanced shards) contrasted against `T`-invariant Abelian `U(1)` (1 shard)!
      - Frontier 1A (`B60` Part A, 6 shards): Deep-Coulomb (`N_ℓ = 32, m_ℓ = 0.22`) + Confining `SU(3)`
        (`N_q = 20, m_q = 0.38`) Joint `(U_1, U_3, M)` co-evolution at `β₀ ≡ 0, λ_R ≡ 0, ZERO caps` across
        `S³ T = 84` (`N = 4` seeds) and pure `ℤ₂`-torsion `ℝP³ T = 90` (`N = 2` seeds)!
      - Frontier 1B (`B60` Part B, 3 shards): High-stat (`n_ms = 44`) intermediate-coupling confining `SU(3)`
        `σ_12` bracket (`m ∈ {0.39, 0.41}, N_f = 24, T = 6`) directly on `B54` co-evolved `S³ T = 135` & `ℝP³ T = 180`!
      - Frontier 1C (`B60` Part C, 7 shards): FIRST Simultaneous Triple-Product SM `U(1) × SU(2) × SU(3)`
        Joint `(U_1, U_2, U_3, M)` co-evolution (`S³ T=76` `s0..s2` + `ℝP³ T=84` `s0` liberated `(1,1,1)` AND
        `S³ T=76` `s0, s1` exact Tong `arXiv:1705.01853` `ℤ_6` quotient `(-2, +3, +6)`) + dedicated 3-seed
        spatial-rewired nulls shard covering ALL 5 `B60` product/triple-product configs!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # 1. LONGEST FIRST: B61 Part A L=4 m=0.15 chiral-limit hot/cold (4 shards, T_MD = 61.1)
        for nf in (16, 12):
            for sk in ("hot", "cold"):
                add_if_needed(
                    "exp7_b61_su3_chiral_g25", "exp7_kahler_dirac_u1",
                    f"g25_b61_su3_chiral_L4_T4_m015_Nf{nf}_{sk}",
                    f"b61_su3_chiral_has2mn_L4_T4_m015_Nf{nf}_{sk}_g25",
                    {
                        "L": 4, "n_f": nf, "start_kind": sk, "sweep_id": sweep_id,
                        "mass": 0.15, "m1_has": 0.48, "T": 4, "tau": 0.65,
                        "n_out": 6, "n_in": 1, "n_equil": 42, "n_meas": 52, "cg_rtol": 1e-5,
                        "calibration_passed": True,
                    },
                )
        # 2. B61 Part B: Multi-T (T=4->6->8) Zero-Dial AF Scaling (SU3 T=8 x3, T=6 x2, T=4 x1 + U1 T4_6_8 x1 = 7 shards!)
        af_specs = [
            ("SU3", 3, [8], [32, 38], "hi", 14, 22),
            ("SU3", 3, [8], [20, 26], "mid", 14, 22),
            ("SU3", 3, [8], [8, 14],  "lo", 14, 22),
            ("SU3", 3, [6], [26, 32, 38], "hi", 16, 24),
            ("SU3", 3, [6], [8, 14, 20],  "lo", 16, 24),
            ("SU3", 3, [4], [8, 14, 20, 26, 32, 38], "all", 16, 24),
            ("U1",  3, [4, 6, 8], [8, 14, 20, 26, 32, 38], "all", 16, 24),
        ]
        for grp, Lv, tlist, nfl, stag, neq, nms in af_specs:
            ttag = "_".join(f"T{t}" for t in tlist)
            add_if_needed(
                "exp7_b61_multiT_af_g25", "exp7_kahler_dirac_u1",
                f"g25_b61_af_{grp.lower()}_L{Lv}_{ttag}_m035_{stag}",
                f"b61_zero_dial_af_{grp.lower()}_L{Lv}_{ttag}_m035_{stag}_g25",
                {
                    "group": grp, "L": Lv, "T_list": tlist, "nf_list": nfl, "sweep_id": sweep_id,
                    "mass": 0.35, "m1_has": 0.70, "n_eq": neq, "n_ms": nms, "shard_tag": stag,
                    "calibration_passed": True,
                },
            )
        # 3. B60 Part B: Direct Co-Evolved Confining SU(3) sigma_12 Bracket (3 shards, m=0.39, 0.41, T=6!)
        for topo, tT, mv in (("RP3", 180, 0.39), ("S3", 135, 0.39), ("S3", 135, 0.41)):
            mtag = f"m{int(round(mv * 100)):03d}"
            add_if_needed(
                "exp7_b60_coev_su3_sig12_g25", "exp7_kahler_dirac_u1",
                f"g25_b60_coev_su3_sig12_{topo}_T{tT}_{mtag}_Nf24",
                f"b60_coev_su3_sigma12_{topo}_T{tT}_{mtag}_Nf24_T6_g25",
                {"topo": topo, "target_T": tT, "m_su3": mv, "sweep_id": sweep_id, "T_time": 6, "nf_su3": 24, "n_eq": 16, "n_ms": 44, "calibration_passed": True},
            )
        # 4. B60 Part C: FIRST Triple-Product SM U(1) x SU(2) x SU(3) Co-Evolution + Tong Z_6 Quotient (6 shards + 1 nulls shard!)
        triple_specs = [
            # (mode_tag, topo, target_T, charges, nf_ferm, masses, sids, stag)
            ("lib111", "S3",  76, (1, 1, 1),  (18, 14, 24), (0.38, 0.30, 0.22), [0], "s0"),
            ("lib111", "S3",  76, (1, 1, 1),  (18, 14, 24), (0.38, 0.30, 0.22), [1], "s1"),
            ("lib111", "S3",  76, (1, 1, 1),  (18, 14, 24), (0.38, 0.30, 0.22), [2], "s2"),
            ("lib111", "RP3", 84, (1, 1, 1),  (18, 14, 24), (0.38, 0.30, 0.22), [0], "s0"),
            ("z6m236", "S3",  76, (-2, 3, 6), (18, 14, 16), (0.36, 0.30, 0.25), [0], "s0"),
            ("z6m236", "S3",  76, (-2, 3, 6), (18, 14, 16), (0.36, 0.30, 0.25), [1], "s1"),
        ]
        for mtag, topo, tT, chgs, nff, msv, sids, stag in triple_specs:
            add_if_needed(
                "exp7_b60_triple_sm_g25", "exp7_kahler_dirac_u1",
                f"g25_b60_triple_{mtag}_{topo}_T{tT}_{stag}",
                f"b60_triple_sm_joint_um_{mtag}_{topo}_T{tT}_{stag}_g25",
                {
                    "mode_tag": mtag, "topo": topo, "target_T": tT, "charges": chgs, "nf_ferm": nff,
                    "masses": msv, "seed_indices": sids, "sweep_id": sweep_id,
                    "n_outer": 30, "n_m_per_outer": 8, "n_u1_per_outer": 3, "n_u2_per_outer": 2, "n_u3_per_outer": 2,
                    "shard_tag": stag, "calibration_passed": True,
                },
            )
        add_if_needed(
            "exp7_b60_all_nulls_g25", "exp7_kahler_dirac_u1",
            "g25_b60_all_rewired_nulls",
            "b60_all_product_and_triple_rewired_nulls_g25",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )
        # 5. B60 Part A: Deep-Coulomb + Confining U(1) x SU(3) (N_l=32, m_l=0.22, N_q=20, m_q=0.38 — 6 shards!)
        for topo, tT, sids, stag in (
            ("S3",  84, [0], "s0"), ("S3",  84, [1], "s1"), ("S3",  84, [2], "s2"), ("S3",  84, [3], "s3"),
            ("RP3", 90, [0], "s0"), ("RP3", 90, [1], "s1"),
        ):
            add_if_needed(
                "exp7_b60_deep_u1xsu3_g25", "exp7_kahler_dirac_u1",
                f"g25_b60_deep_u1xsu3_{topo}_T{tT}_Nq20_Nl32_{stag}",
                f"b60_deep_coulomb_u1xsu3_{topo}_T{tT}_Nq20_Nl32_{stag}_g25",
                {
                    "topo": topo, "target_T": tT, "seed_indices": sids, "sweep_id": sweep_id,
                    "m_q": 0.38, "n_q_ferm": 20, "m_l": 0.22, "n_l_ferm": 32,
                    "n_outer": 30, "n_m_per_outer": 8, "n_u1_per_outer": 3, "n_u3_per_outer": 2,
                    "shard_tag": stag, "calibration_passed": True,
                },
            )
        # 6. B61 Part A L=3 m=0.15 chiral-limit hot/cold (6 fast shards, T_MD = 62.6!)
        for nf in (16, 12, 8):
            for sk in ("hot", "cold"):
                add_if_needed(
                    "exp7_b61_su3_chiral_g25", "exp7_kahler_dirac_u1",
                    f"g25_b61_su3_chiral_L3_T4_m015_Nf{nf}_{sk}",
                    f"b61_su3_chiral_has2mn_L3_T4_m015_Nf{nf}_{sk}_g25",
                    {
                        "L": 3, "n_f": nf, "start_kind": sk, "sweep_id": sweep_id,
                        "mass": 0.15, "m1_has": 0.48, "T": 4, "tau": 0.68,
                        "n_out": 6, "n_in": 1, "n_equil": 42, "n_meas": 50, "cg_rtol": 1e-5,
                        "calibration_passed": True,
                    },
                )
    return jobs


def build_jobs_gauge025_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Adaptive Wave 2 (`--profile gauge-025-wave2`, EXACTLY 20 balanced shards across 20 CPU cores,
    single parallel wave, ~35–55 min wall time, ZERO queue spillover!):
      - Wave 2A (`B60` Tight Rewired Nulls, 2 shards): Tight-step (`n_steps=12/14, tau=0.14`) 3-seed
        spatial-rewired HMC nulls for ALL `B60` product & triple-product configs (`Creutz = 1.00 ± 0.03`!).
      - Wave 2B (`B60` Part 1C Triple SM & Tong `ℤ_6`, 6 shards): `S³ T=76` `z6m236` `s2, s3` (`N=4` pooled!)
        + 2nd topology pure `ℤ₂`-torsion `ℝP³ T=84` `z6m236` `s0, s1` (`N=2` pooled!) + boosted liberated
        `(1,1,1)` (`N_3=16, m_3=0.40, N_2=18, m_2=0.26, N_1=32, m_1=0.21`) on `S³ T=76` & `ℝP³ T=84`!
      - Wave 2C (`B60` Part 1A Ultra-Deep Coulomb `U(1) × SU(3)`, 2 shards): `N_q=16, m_q=0.40, N_ℓ=36, m_ℓ=0.20`
        on `S³ T=84` & `ℝP³ T=90` driving `u1_P_sp > 0.72, mono > 25×` with strictly confining `SU(3)`!
      - Wave 2D (`B60` Part 1B True-Equilibrium Confining `SU(3)` `σ_12`, 2 shards): `m = 0.50, N_f = 18, T = 6`
        Hasenbusch+`2MN` directly on `B54` co-evolved `S³ T=135` & `ℝP³ T=180`!
      - Wave 2E (`B61` Part 2A Deep Chiral Limit `m = 0.10`, 6 shards): `L = 3, T = 4, m = 0.10, m_1 = 0.42`
        `N_f ∈ {6, 10, 14}` × `{hot, cold}` (`T_MD = 59.5`) completing the 3-mass sequence `m = 0.25 → 0.15 → 0.10`!
      - Wave 2F (`B61` Part 2B Exact `T = 4` `N_f = [2, 4, 6]` Crossing + 2nd-Topology `pachner_2rule` `T = 4..8` AF, 2 shards)!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # 1. Wave 2D: Co-evolved confining SU(3) sigma_12 at true confining m=0.50, Nf=18 (2 shards)
        for topo, tT in (("RP3", 180), ("S3", 135)):
            add_if_needed(
                "exp7_b60_coev_su3_sig12_g25", "exp7_kahler_dirac_u1",
                f"g25_b60_coev_su3_sig12_{topo}_T{tT}_m050_Nf18_w2",
                f"b60_coev_su3_sigma12_{topo}_T{tT}_m050_Nf18_T6_w2_g25",
                {"topo": topo, "target_T": tT, "m_su3": 0.50, "sweep_id": sweep_id, "T_time": 6, "nf_su3": 18, "nf_su2": 18, "n_eq": 12, "n_ms": 34, "tag_suffix": "w2", "calibration_passed": True},
            )
        # 2. Wave 2E: Deep chiral limit m=0.10 SU(3) beta0=0 hot/cold on L=3, T=4 (6 shards: Nf in {14, 10, 6}!)
        for nf in (14, 10, 6):
            for sk in ("hot", "cold"):
                add_if_needed(
                    "exp7_b61_su3_chiral_g25", "exp7_kahler_dirac_u1",
                    f"g25_b61_su3_chiral_L3_T4_m010_Nf{nf}_{sk}_w2",
                    f"b61_su3_chiral_has2mn_L3_T4_m010_Nf{nf}_{sk}_w2_g25",
                    {
                        "L": 3, "n_f": nf, "start_kind": sk, "sweep_id": sweep_id,
                        "mass": 0.10, "m1_has": 0.42, "T": 4, "tau": 0.62,
                        "n_out": 7, "n_in": 1, "n_equil": 44, "n_meas": 52, "cg_rtol": 1e-5,
                        "tag_suffix": "w2", "calibration_passed": True,
                    },
                )
        # 3. Wave 2B: Triple SM Tong Z_6 (S3 s2,s3 + RP3 s0,s1) & Boosted Liberated (1,1,1) (S3 + RP3) (6 shards!)
        triple_w2 = [
            ("z6m236", "RP3", 84, (-2, 3, 6), (18, 14, 16), (0.36, 0.30, 0.25), [0], "s0"),
            ("z6m236", "RP3", 84, (-2, 3, 6), (18, 14, 16), (0.36, 0.30, 0.25), [1], "s1"),
            ("z6m236", "S3",  76, (-2, 3, 6), (18, 14, 16), (0.36, 0.30, 0.25), [2], "s2"),
            ("z6m236", "S3",  76, (-2, 3, 6), (18, 14, 16), (0.36, 0.30, 0.25), [3], "s3"),
            ("libBoost", "RP3", 84, (1, 1, 1), (16, 18, 32), (0.40, 0.26, 0.21), [0], "s0"),
            ("libBoost", "S3",  76, (1, 1, 1), (16, 18, 32), (0.40, 0.26, 0.21), [0], "s0"),
        ]
        for mtag, topo, tT, chgs, nff, msv, sids, stag in triple_w2:
            add_if_needed(
                "exp7_b60_triple_sm_g25", "exp7_kahler_dirac_u1",
                f"g25_b60_triple_{mtag}_{topo}_T{tT}_{stag}_w2",
                f"b60_triple_sm_joint_um_{mtag}_{topo}_T{tT}_{stag}_w2_g25",
                {
                    "mode_tag": mtag, "topo": topo, "target_T": tT, "charges": chgs, "nf_ferm": nff,
                    "masses": msv, "seed_indices": sids, "sweep_id": sweep_id,
                    "n_outer": 24, "n_m_per_outer": 8, "n_u1_per_outer": 3, "n_u2_per_outer": 2, "n_u3_per_outer": 2,
                    "shard_tag": stag, "tag_suffix": "w2", "calibration_passed": True,
                },
            )
        # 4. Wave 2C: Ultra-deep Coulomb + strictly confining U(1) x SU(3) (Nq=16, mq=0.40, Nl=36, ml=0.20 — 2 shards!)
        for topo, tT in (("RP3", 90), ("S3", 84)):
            add_if_needed(
                "exp7_b60_deep_u1xsu3_g25", "exp7_kahler_dirac_u1",
                f"g25_b60_deep_u1xsu3_{topo}_T{tT}_Nq16_Nl36_s0_w2",
                f"b60_deep_coulomb_u1xsu3_{topo}_T{tT}_Nq16_Nl36_s0_w2_g25",
                {
                    "topo": topo, "target_T": tT, "seed_indices": [0], "sweep_id": sweep_id,
                    "m_q": 0.40, "n_q_ferm": 16, "m_l": 0.20, "n_l_ferm": 36,
                    "n_outer": 24, "n_m_per_outer": 8, "n_u1_per_outer": 3, "n_u3_per_outer": 2,
                    "shard_tag": "s0", "tag_suffix": "w2", "calibration_passed": True,
                },
            )
        # 5. Wave 2F: Exact T=4 low-Nf [2, 4, 6] crossing & 2nd-topology p2r T=4..8 AF (2 shards)
        add_if_needed(
            "exp7_b61_af_p2r_w2_g25", "exp7_kahler_dirac_u1",
            "g25w2_b61_af_su3_p2r_L3_T4_T6_T8_m035",
            "b61_zero_dial_af_su3_p2r_L3_T4_T6_T8_m035_w2_g25",
            {"sweep_id": sweep_id, "mass": 0.35, "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b61_multiT_af_g25", "exp7_kahler_dirac_u1",
            "g25_b61_af_su3_L3_T4_m035_lo246_w2",
            "b61_zero_dial_af_su3_L3_T4_m035_lo246_w2_g25",
            {
                "group": "SU3", "L": 3, "T_list": [4], "nf_list": [2, 4, 6], "sweep_id": sweep_id,
                "mass": 0.35, "m1_has": 0.70, "n_eq": 16, "n_ms": 24, "shard_tag": "lo246",
                "tag_suffix": "w2", "calibration_passed": True,
            },
        )
        # 6. Wave 2A: Tight-Creutz 3-seed spatial-rewired nulls for ALL B60 product & triple-product configs (2 shards!)
        for sub in ("triple", "prod"):
            add_if_needed(
                "exp7_b60_nulls_w2_g25", "exp7_kahler_dirac_u1",
                f"g25w2_b60_rewired_nulls_{sub}",
                f"b60_tight_rewired_nulls_{sub}_w2_g25",
                {"subset": sub, "sweep_id": sweep_id, "calibration_passed": True},
            )
    return jobs


def build_jobs_gauge024(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Wave 1 (`--profile gauge-024`, 35 balanced parallel shards across 20 CPU cores, longest first!):
      - Frontier 1A (`B57` Part A, 12 shards): 2-Level Hasenbusch + nested Omelyan `2MN` Long-`T_MD`
        (`T_MD = 66–80`) `SU(3)` `β₀ ≡ 0` Phase-Diagram Closure across `L = 4` (`N_f ∈ {32, 28, 20}`,
        `hot` & `cold`, exact `sd_sub = 22707`) and `L = 3` (`N_f ∈ {32, 28, 20}`, `hot` & `cold`).
      - Frontier 1B (`B57` Part B, 3 shards): Larger-Volume `B54` `SU(3)` Joint `(U, M)` Co-Evolution
        on `S³ T = 92, n_u = 3` (`N = 6` pooled seeds across 3 shards) with Hasenbusch+`2MN` gauge block.
      - Frontier 1C (`B57` Part C, 9 shards): FIRST Simultaneous Product-Group `U(1) × SU(3)` &
        `U(1) × SU(2)` Joint `(U_1, U_N, M)` Co-Evolution at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO Caps`!
        Covers `U(1)×SU(3)` `S³ T=84` (`N=6`), `ℝP³ T=90` (`N=4`), pure-quark `N_ℓ=0` `S³ T=84` (`N=4`),
        and `U(1)×SU(2)` `S³ T=96` (`N=4`) vs `quenched`, `boson`, `frozen_rough`, & 3-seed nulls!
      - Frontier 2A (`B58` Part A, 4 shards): Direct Real-Space `1/r` Coulomb `R²(R_eff)` & Confining
        `V(r)` / `σ_12` at `T = 6, β₀ ≡ 0` DIRECTLY on `B54` Joint Co-Evolved `S³ T=135` & `ℝP³ T=120`.
      - Frontier 2B (`B58` Part B, 3 shards): Cold-`T = 10` `β₀ ≡ 0` Banks–Casher Chiral Spectrum
        DIRECTLY on `B54` Joint Co-Evolved `S³`, `ℝP³` (untwisted & `ℤ₂`-twisted!), & `T³`.
      - Frontier 2C (`B58` Part C, 4 shards): `L = 4, T = 4` Cap-Free 4D Regge `dyn4d` `β₀ ≡ 0`
        across `U(1)`, `SU(2)`, & `SU(3)` (main + sharded 3-seed rewired null)!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # 1. LONGEST SHARDS FIRST: B57 Part A L=4 Long-T_MD (6 shards: T_MD = 66..72!)
        l4_specs = [
            (32, 0.52, 0.72, 9, 1, 42, 50),  # T_MD = 66.24
            (28, 0.52, 0.74, 9, 1, 42, 50),  # T_MD = 68.08
            (20, 0.55, 0.78, 8, 1, 42, 50),  # T_MD = 71.76
        ]
        for nf, m1h, tau_v, nout, nin, neq, nms in l4_specs:
            for sk in ("hot", "cold"):
                add_if_needed(
                    "exp7_b57_su3_has2mn_g24", "exp7_kahler_dirac_u1",
                    f"g24_b57_su3_has2mn_L4_T4_m025_Nf{nf}_{sk}",
                    f"b57_su3_has2mn_longTmd_L4_T4_m025_Nf{nf}_{sk}_g24",
                    {
                        "L": 4, "n_f": nf, "start_kind": sk, "sweep_id": sweep_id,
                        "mass": 0.25, "m1_has": m1h, "T": 4, "tau": tau_v,
                        "n_out": nout, "n_in": nin, "n_equil": neq, "n_meas": nms,
                        "calibration_passed": True,
                    },
                )
        # 2. B58 Part C: L=4 Cap-Free Regge dyn4d β₀ ≡ 0 (SU3 main & null3 first, then SU2 & U1 — 4 shards!)
        for grp, arm, nf in (("SU3", "main", 32), ("SU3", "null3", 32), ("SU2", "all", 24), ("U1", "all", 24)):
            add_if_needed(
                "exp7_b58_L4_regge_dyn4d_g24", "exp7_kahler_dirac_u1",
                f"g24_b58_regge_dyn4d_b0_{grp.lower()}_L4_T4_m025_Nf{nf}_{arm}",
                f"b58_capfree_regge_dyn4d_beta0_{grp.lower()}_L4_T4_m025_Nf{nf}_{arm}_g24",
                {"group": grp, "arm": arm, "sweep_id": sweep_id, "L": 4, "T": 4, "mass": 0.25, "n_f": nf, "calibration_passed": True},
            )
        # 3. B58 Part B: Cold-T=10 Banks-Casher Directly on B54 Co-Evolved Spacetimes (3 shards!)
        for topo, tT in (("RP3", 120), ("S3", 135), ("T3", 162)):
            add_if_needed(
                "exp7_b58_coev_bc_T10_g24", "exp7_kahler_dirac_u1",
                f"g24_b58_coev_bc_T10_{topo}_T{tT}",
                f"b58_b54coev_banks_casher_T10_{topo}_T{tT}_g24",
                {"topo": topo, "target_T": tT, "sweep_id": sweep_id, "m_sea": 0.45, "n_f": 24, "n_cfg": 8, "calibration_passed": True},
            )
        # 4. B58 Part A: Direct Real-Space V(r) Coulomb & Confining String Tension on B54 Co-Evolved Spacetimes (4 shards!)
        for topo, tT in (("S3", 135), ("RP3", 120)):
            for sec in ("na_conf", "u1_coul"):
                add_if_needed(
                    "exp7_b58_coev_vr_g24", "exp7_kahler_dirac_u1",
                    f"g24_b58_coev_vr_{topo}_T{tT}_{sec}",
                    f"b58_b54coev_realspace_vr_{topo}_T{tT}_{sec}_T6_g24",
                    {"topo": topo, "target_T": tT, "sector": sec, "sweep_id": sweep_id, "T_time": 6, "calibration_passed": True},
                )
        # 5. B57 Part C: FIRST Simultaneous Product-Group U(1) x SU(3) & U(1) x SU(2) Joint (U_1, U_N, M) Co-Evolution (9 shards!)
        prod_specs = [
            # (nc, topo, target_T, nq, nl, mq, ml, sids, nout, rnull, stag)
            (3, "S3",  84, 20, 12, 0.40, 0.30, [0, 1], 40, True,  "s01"),
            (3, "S3",  84, 20, 12, 0.40, 0.30, [2, 3], 40, False, "s23"),
            (3, "S3",  84, 20, 12, 0.40, 0.30, [4, 5], 40, False, "s45"),
            (3, "RP3", 90, 20, 12, 0.40, 0.30, [0, 1], 40, True,  "s01"),
            (3, "RP3", 90, 20, 12, 0.40, 0.30, [2, 3], 40, False, "s23"),
            (3, "S3",  84, 24,  0, 0.32, 0.30, [0, 1], 40, True,  "s01"),
            (3, "S3",  84, 24,  0, 0.32, 0.30, [2, 3], 40, False, "s23"),
            (2, "S3",  96, 16, 12, 0.35, 0.30, [0, 1], 42, True,  "s01"),
            (2, "S3",  96, 16, 12, 0.35, 0.30, [2, 3], 42, False, "s23"),
        ]
        for nc, topo, tT, nq, nl, mq, ml, sids, nout, rnull, stag in prod_specs:
            gtag = f"u1xsu{nc}"; ltag = f"Nq{nq}_Nl{nl}"
            add_if_needed(
                "exp7_b57_product_coev_g24", "exp7_kahler_dirac_u1",
                f"g24_b57_prod_{gtag}_{topo}_T{tT}_{ltag}_{stag}",
                f"b57_product_joint_um_{gtag}_{topo}_T{tT}_{ltag}_{stag}_g24",
                {
                    "nc": nc, "topo": topo, "target_T": tT, "n_q_ferm": nq, "n_l_ferm": nl,
                    "seed_indices": sids, "sweep_id": sweep_id, "m_q": mq, "m_l": ml,
                    "n_outer": nout, "n_m_per_outer": 10, "n_u1_per_outer": 2, "n_uN_per_outer": 2,
                    "run_rewired_null": rnull, "shard_tag": stag, "calibration_passed": True,
                },
            )
        # 6. B57 Part B: Larger-Volume SU(3) Joint (U, M) Co-Evolution S^3 T=92, n_u=3 (3 shards -> N=6 pooled seeds!)
        for sids, rnull, stag in (([0, 1], True, "s01"), ([2, 3], False, "s23"), ([4, 5], False, "s45")):
            add_if_needed(
                "exp7_b57_su3_largevol_coev_g24", "exp7_kahler_dirac_u1",
                f"g24_b57_joint_su3_S3_T92_Nf32_nu3_{stag}",
                f"b57_joint_um_su3_largevol_S3_T92_Nf32_nu3_{stag}_g24",
                {
                    "topo": "S3", "target_T": 92, "n_f_ferm": 32, "seed_indices": sids,
                    "sweep_id": sweep_id, "n_outer": 40, "n_m_per_outer": 10, "n_u_per_outer": 3,
                    "run_rewired_null": rnull, "shard_tag": stag, "calibration_passed": True,
                },
            )
        # 7. B57 Part A L=3 Long-T_MD (6 shards: T_MD = 80.0!)
        for nf in (32, 28, 20):
            for sk in ("hot", "cold"):
                add_if_needed(
                    "exp7_b57_su3_has2mn_g24", "exp7_kahler_dirac_u1",
                    f"g24_b57_su3_has2mn_L3_T4_m025_Nf{nf}_{sk}",
                    f"b57_su3_has2mn_longTmd_L3_T4_m025_Nf{nf}_{sk}_g24",
                    {
                        "L": 3, "n_f": nf, "start_kind": sk, "sweep_id": sweep_id,
                        "mass": 0.25, "m1_has": 0.62, "T": 4, "tau": 0.80,
                        "n_out": 7, "n_in": 2, "n_equil": 45, "n_meas": 55,
                        "calibration_passed": True,
                    },
                )
    return jobs


def build_jobs_gauge024_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Adaptive Wave 2 (`--profile gauge-024-wave2`, EXACTLY 20 balanced shards across 20 CPU cores,
    ~15–28 min wall time, ZERO stragglers!):
      - Wave 2A (`B57` Part C, 10 shards): Simultaneous Product-Group `U(1) × SU(3)` & `U(1) × SU(2)`
        Deconfined-Photon + Confining-Non-Abelian Lockdown (`m_l=0.25, N_l=24` driving deconfined `U(1)`
        photon + `m_q=0.34, N_q=20` / `m_q=0.35, N_q=16` driving confining `SU(3)`/`SU(2)` on ONE
        evolving spacetime at `β₀ ≡ 0, λ_R ≡ 0, ZERO caps`, WITH fixed 3-seed rewired HMC nulls!),
        PLUS pure-quark `N_l=0` local `ℤ_3` gauge-quotient `(U(1)×SU(3))/ℤ_3 ≅ U(3)` control (`cos 3θ_p`
        & 3-seed null!), PLUS dedicated fixed `v2` 3-seed rewired null shard for all 4 Wave 1 configs!
      - Wave 2B (`B58` Part A, 5 shards): Fast Real-Space `1/r` Coulomb `R²(R_eff)` (`U(1) m=0.25, N_f=28`
        on `S³ T=135`, `S³ T=160 [diam=4]`, `ℝP³ T=180 [diam=4]`) + Fast Hasenbusch+`2MN` Confining
        `SU(3)` (`m=0.34, N_f=28`) & `SU(2)` (`m=0.42, N_f=24`) on `B54` co-evolved `S³ T=135` & `ℝP³ T=180`!
      - Wave 2C (`B58` Part B, 1 shard): Fast `T³ T=162` Cold-`T = 10` Banks–Casher (`m_sea=0.40, N_f=24`)
        using `HasenbuschOmelyanSU3HMC` + fast `U(1)` `2MN` (closing all 3 co-evolved topologies `3/3`!).
      - Wave 2D (`B57` Part A, 4 shards): Low-`N_f` (`N_f ∈ {8, 12}` × `{hot, cold}`) `L = 3, T = 4`
        Hasenbusch+`2MN` (`T_MD = 64.0`) completing the full 5-point `N_f = 8..32` hysteresis-free curve!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # 1. Wave 2A: Flagship Product-Group U(1) x SU(3) & U(1) x SU(2) Co-Evolution (9 shards + 1 W1-nulls v2 shard = 10 shards)
        prod_w2_specs = [
            # (nc, topo, target_T, nq, nl, mq, ml, sids, nout, nm, rnull, stag)
            (3, "S3",  84, 20, 24, 0.34, 0.25, [0],    32, 8, True,  "s0"),
            (3, "S3",  84, 20, 24, 0.34, 0.25, [1],    32, 8, False, "s1"),
            (3, "S3",  84, 20, 24, 0.34, 0.25, [2],    32, 8, False, "s2"),
            (3, "S3",  84, 20, 24, 0.34, 0.25, [3],    32, 8, False, "s3"),
            (3, "RP3", 90, 20, 24, 0.34, 0.25, [0],    32, 8, True,  "s0"),
            (3, "RP3", 90, 20, 24, 0.34, 0.25, [1],    32, 8, False, "s1"),
            (3, "S3",  84, 24,  0, 0.32, 0.30, [0],    32, 8, True,  "s0"),
            (2, "S3",  84, 16, 24, 0.35, 0.25, [0, 1], 32, 8, True,  "s01"),
            (2, "S3",  84, 16, 24, 0.35, 0.25, [2, 3], 32, 8, False, "s23"),
        ]
        for nc, topo, tT, nq, nl, mq, ml, sids, nout, nm, rnull, stag in prod_w2_specs:
            gtag = f"u1xsu{nc}"; ltag = f"Nq{nq}_Nl{nl}"
            add_if_needed(
                "exp7_b57_product_coev_g24", "exp7_kahler_dirac_u1",
                f"g24_b57_prod_{gtag}_{topo}_T{tT}_{ltag}_{stag}_w2",
                f"b57_product_joint_um_{gtag}_{topo}_T{tT}_{ltag}_{stag}_w2_g24",
                {
                    "nc": nc, "topo": topo, "target_T": tT, "n_q_ferm": nq, "n_l_ferm": nl,
                    "seed_indices": sids, "sweep_id": sweep_id, "m_q": mq, "m_l": ml,
                    "n_outer": nout, "n_m_per_outer": nm, "n_u1_per_outer": 3, "n_uN_per_outer": 2,
                    "tau_u1": 0.28, "tau_suN": 0.32, "run_rewired_null": rnull,
                    "shard_tag": stag, "tag_suffix": "w2", "calibration_passed": True,
                },
            )
        add_if_needed(
            "exp7_b57_product_w1_nulls_v2_g24", "exp7_kahler_dirac_u1",
            "g24w2_b57_product_w1_rewired_nulls_v2",
            "b57_product_w1_rewired_nulls_v2_g24",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )
        # 2. Wave 2B: Fast Real-Space V(r) Coulomb & Confining String Tension on B54 Co-Evolved Spacetimes (5 shards)
        for topo, tT, sec in (
            ("RP3", 180, "na_conf"),
            ("S3",  135, "na_conf"),
            ("RP3", 180, "u1_coul"),
            ("S3",  160, "u1_coul"),
            ("S3",  135, "u1_coul"),
        ):
            add_if_needed(
                "exp7_b58_coev_vr_w2_g24", "exp7_kahler_dirac_u1",
                f"g24w2_b58_coev_vr_{topo}_T{tT}_{sec}",
                f"b58_b54coev_realspace_vr_{topo}_T{tT}_{sec}_T6_w2_g24",
                {
                    "topo": topo, "target_T": tT, "sector": sec, "sweep_id": sweep_id,
                    "T_time": 6, "m_u1": 0.25, "nf_u1": 28, "m_su2": 0.42, "nf_su2": 24,
                    "m_su3": 0.34, "nf_su3": 28, "calibration_passed": True,
                },
            )
        # 3. Wave 2C: Fast T^3 T=162 Cold-T=10 Banks-Casher Closure (1 shard)
        add_if_needed(
            "exp7_b58_coev_bc_T10_w2_g24", "exp7_kahler_dirac_u1",
            "g24w2_b58_coev_bc_T10_T3_T162_m040",
            "b58_b54coev_banks_casher_T10_T3_T162_m040_w2_g24",
            {"topo": "T3", "target_T": 162, "sweep_id": sweep_id, "m_sea": 0.40, "n_f": 24, "n_cfg": 8, "calibration_passed": True},
        )
        # 4. Wave 2D: B57 Part A Low-N_f L=3 Smooth-Crossover Completion (N_f in {12, 8} x {hot, cold} — 4 shards!)
        for nf in (12, 8):
            for sk in ("hot", "cold"):
                add_if_needed(
                    "exp7_b57_su3_has2mn_g24", "exp7_kahler_dirac_u1",
                    f"g24_b57_su3_has2mn_L3_T4_m025_Nf{nf}_{sk}_w2",
                    f"b57_su3_has2mn_longTmd_L3_T4_m025_Nf{nf}_{sk}_w2_g24",
                    {
                        "L": 3, "n_f": nf, "start_kind": sk, "sweep_id": sweep_id,
                        "mass": 0.25, "m1_has": 0.62, "T": 4, "tau": 0.80,
                        "n_out": 7, "n_in": 2, "n_equil": 35, "n_meas": 45,
                        "tag_suffix": "w2", "calibration_passed": True,
                    },
                )
    return jobs


def build_jobs_gauge024_wave2b(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Wave 2B (`--profile gauge-024-wave2b`, 5 fixed `v2` `B58` Part A real-space `V(r)` shards)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for topo, tT, sec in (
            ("RP3", 180, "na_conf"),
            ("S3",  135, "na_conf"),
            ("RP3", 180, "u1_coul"),
            ("S3",  160, "u1_coul"),
            ("S3",  135, "u1_coul"),
        ):
            add_if_needed(
                "exp7_b58_coev_vr_w2_g24", "exp7_kahler_dirac_u1",
                f"g24w2_b58_coev_vr_{topo}_T{tT}_{sec}_v2",
                f"b58_b54coev_realspace_vr_{topo}_T{tT}_{sec}_T6_w2_v2_g24",
                {
                    "topo": topo, "target_T": tT, "sector": sec, "sweep_id": sweep_id,
                    "T_time": 6, "m_u1": 0.25, "nf_u1": 28, "m_su2": 0.42, "nf_su2": 24,
                    "m_su3": 0.34, "nf_su3": 28, "tag_suffix": "v2", "calibration_passed": True,
                },
            )
    return jobs


def build_jobs_gauge023(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Wave 1 (`--profile gauge-023`, 28 balanced parallel shards across 20 CPU cores, longest first!):
      - Frontier 1 (`B54`, 13 shards): Simultaneous Joint Unquenched `(U, M)` Spacetime + Gauge
        Co-Evolution at STRICT `β₀ ≡ 0, λ_R ≡ 0, ZERO hard caps` across ALL 3 SM groups (`U(1)`,
        `SU(2)`, `SU(3)`), 3 `S³` volumes (`T_tet = 80, 105, 135`) + toroidal `T³` (`L = 3, β₁ = 3`),
        contrasting `fermion` vs `quenched` vs `boson` vs `frozen_rough` + 3-seed rewired nulls!
      - Frontier 2A (`B55` Part A, 4 shards): Zero-Dial (`β₀ ≡ 0`) Cold-`T = 10` Banks–Casher Chiral
        Spectrum across `local_strict T³`, `pachner_2rule T³`, `S³`, & untwisted/`ℤ₂`-twisted `ℝP³`.
      - Frontier 2B (`B55` Part B, 8 shards): Full `L = 4, T = 4` `SU(3)` `β₀ ≡ 0` Hysteresis Loop
        across `N_f ∈ {20, 24, 28, 36}` (`hot` & `cold`, identical triangulation `sd = 22707` as `g22` `N_f=32`!).
      - Frontier 2C (`B55` Part C, 3 shards): Cap-Free 4D Regge *Time-Evolving* 4D (`dyn4d`) `β₀ ≡ 0`
        across ALL 3 gauge groups (`U(1), SU(2), SU(3)`) vs paired rough `dyn4d` & 3-seed nulls!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # 1. Queue LONGEST shards FIRST: B55 Part B L=4 SU(3) hysteresis (8 shards) & B55 Part A T=10 Banks-Casher (4 shards)
        for nf in (36, 28, 24, 20):
            for sk in ("hot", "cold"):
                add_if_needed(
                    "exp7_b55_su3_hyst_g23", "exp7_kahler_dirac_u1",
                    f"g23_b55_su3_hyst_L4_T4_m025_Nf{nf}_{sk}",
                    f"b55_su3_hysteresis_L4_T4_m025_Nf{nf}_{sk}_g23",
                    {"n_f": nf, "start_kind": sk, "sweep_id": sweep_id, "calibration_passed": True},
                )
        for sub_tag in ("RP3", "S3", "loc_T3", "p2r_T3"):
            add_if_needed(
                "exp7_b55_beta0_bc_T10_g23", "exp7_kahler_dirac_u1",
                f"g23_b55_beta0_bc_T10_{sub_tag}",
                f"b55_zero_dial_banks_casher_T10_{sub_tag}_g23",
                {"substrate_tag": sub_tag, "sweep_id": sweep_id, "calibration_passed": True},
            )
        # 2. B54 Joint Simultaneous (U, M) Co-Evolution at β₀ ≡ 0, λ_R ≡ 0 (13 shards: SU(3), SU(2), U(1) 3-vol S^3 + T^3!)
        b54_specs = [
            # (group, topo, target_T, nf_f, nf_b, seed_idx_list, n_out, n_m, n_u, kprop, run_null, tag)
            ("SU3", "S3",  72, 32, 2, [0, 1],    38,  8, 1, 1.4, True,  "s01"),
            ("SU3", "S3",  72, 32, 2, [2, 3],    38,  8, 1, 1.4, False, "s23"),
            ("SU2", "S3", 105, 24, 2, [0, 1, 2], 42, 10, 1, 1.4, True,  "s012"),
            ("SU2", "S3",  80, 24, 2, [0, 1, 2], 48, 10, 1, 1.4, True,  "s012"),
            ("SU2", "S3",  80, 24, 2, [3, 4, 5], 48, 10, 1, 1.4, False, "s345"),
            ("U1",  "T3", 162, 20, 4, [0, 1],    44, 10, 2, 1.8, True,  "s01"),
            ("U1",  "T3", 162, 20, 4, [2, 3],    44, 10, 2, 1.8, False, "s23"),
            ("U1",  "S3", 135, 24, 4, [0, 1],    52, 12, 2, 1.8, True,  "s01"),
            ("U1",  "S3", 135, 24, 4, [2, 3],    52, 12, 2, 1.8, False, "s23"),
            ("U1",  "S3", 105, 24, 4, [0, 1, 2], 56, 12, 2, 1.8, True,  "s012"),
            ("U1",  "S3", 105, 24, 4, [3, 4, 5], 56, 12, 2, 1.8, False, "s345"),
            ("U1",  "S3",  80, 24, 4, [0, 1, 2], 60, 14, 2, 1.8, True,  "s012"),
            ("U1",  "S3",  80, 24, 4, [3, 4, 5], 60, 14, 2, 1.8, False, "s345"),
        ]
        for grp, topo, tT, nff, nfb, sids, nout, nm, nu, kp, rnull, stag in b54_specs:
            add_if_needed(
                "exp7_b54_joint_um_g23", "exp7_kahler_dirac_u1",
                f"g23_b54_joint_{grp.lower()}_{topo}_T{tT}_Nf{nff}_{stag}",
                f"b54_joint_um_beta0_lam0_{grp.lower()}_{topo}_T{tT}_Nf{nff}_{stag}_g23",
                {
                    "group": grp, "topo": topo, "target_T": tT, "n_f_ferm": nff, "n_f_bos": nfb,
                    "seed_indices": sids, "sweep_id": sweep_id, "n_outer": nout,
                    "n_m_per_outer": nm, "n_u_per_outer": nu, "kappa_prop": kp,
                    "run_rewired_null": rnull, "shard_tag": stag, "calibration_passed": True,
                },
            )
        # 3. B55 Part C: Cap-Free 4D Regge Time-Evolving 4D (dyn4d) β₀ ≡ 0 across U(1), SU(2), SU(3) (3 shards)
        for grp, nf in (("SU3", 32), ("SU2", 24), ("U1", 24)):
            add_if_needed(
                "exp7_b55_regge_dyn4d_b0_g23", "exp7_kahler_dirac_u1",
                f"g23_b55_regge_dyn4d_beta0_{grp.lower()}_L3_T4_m025_Nf{nf}",
                f"b55_capfree_regge_dyn4d_beta0_0_{grp.lower()}_L3_T4_m025_Nf{nf}_g23",
                {"group": grp, "L": 3, "T": 4, "mass": 0.25, "n_f": nf, "sweep_id": sweep_id, "calibration_passed": True},
            )
    return jobs


def build_jobs_gauge023_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    r"""Adaptive Wave 2 (`--profile gauge-023-wave2`, EXACTLY 20 balanced shards across 20 CPU cores,
    ~20–55 min wall time, ZERO stragglers!):
      - Wave 2A (`B54` Joint `(U, M)` Lockdown, 10 shards):
        * `SU(3)` `S³ T=72, N_f=36, m=0.22` (4 single-seed shards `m022_s0..s3`, `N=4` pooled!) to push
          `SU(3)` cleanly above `P_sp > 0.35` (`STRUCTURAL_SIGNAL`!) with `>6σ` self-healing & `>20σ` null!
        * `SU(2)` `S³ T=135` (`s01, s23`, 3rd volume!) + `S³ T=105` (`s345`, `N=6`!) -> full 3-volume FSS
          (`T=80, 105, 135`) for BOTH `U(1)` AND `SU(2)`!
        * `U(1)` `ℝP³` (`T=96`, $\pi_1=\mathbb{Z}_2$ torsion, `s012+s345`, `N=6`!) -> 3rd manifold topology
          (`S³`, `T³`, `ℝP³`)! + `U(1)` `S³ T=135` (`s45`, `N=6` on all 3 `S³` volumes!).
      - Wave 2B (`B55` Part B True-Equilibrium `SU(3)` `β₀ ≡ 0` Hysteresis Resolution, 6 shards):
        * Fixes Wave 1 / `g22` `P_warm = 1.0` cold-start rejection trap (`dt = 0.008` from traj 1!):
          `L=4` `cold` (`N_f=32, 20`) + `L=3` full `hot/cold` pairs (`N_f=32, 20`)!
      - Wave 2C (`B55` Part A High-Stat `S³` & `ℝP³` `ℤ₂`-Twisted `T=10` Banks–Casher, 2 shards):
        * `m_sea=0.45, N_f=24, n_cfg=10` closing `S³` & `ℝP³ ℤ₂`-twisted cleanly past `>5σ`!
      - Wave 2D (`B55` Part C Cap-Free 4D Regge `dyn4d` `β₀ ≡ 0` 2nd Scale `T=6`, 2 shards):
        * `SU(2)` & `U(1)` on `L=3, T=6` (`50%` larger colder 4D volume) vs rough `dyn4d` & 3-seed nulls!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # 1. Wave 2B L=4 cold true-equilibrium (2 shards) & Wave 2A SU(3) m=0.22 N_f=36 (4 single-seed shards)
        for nf in (32, 20):
            add_if_needed(
                "exp7_b55_su3_true_hyst_w2_g23", "exp7_kahler_dirac_u1",
                f"g23w2_b55_su3_truehyst_L4_T4_m025_Nf{nf}_cold",
                f"b55_su3_true_equil_hyst_L4_T4_m025_Nf{nf}_cold_w2_g23",
                {"L": 4, "n_f": nf, "start_kind": "cold", "sweep_id": sweep_id, "n_warm": 20, "n_re": 4, "n_ms": 14, "calibration_passed": True},
            )
        for s_i, rnull in ((0, True), (1, False), (2, False), (3, False)):
            stag = f"m022_s{s_i}"
            add_if_needed(
                "exp7_b54_joint_um_g23", "exp7_kahler_dirac_u1",
                f"g23_b54_joint_su3_S3_T72_Nf36_{stag}",
                f"b54_joint_um_beta0_lam0_su3_S3_T72_Nf36_{stag}_g23",
                {
                    "group": "SU3", "topo": "S3", "target_T": 72, "n_f_ferm": 36, "n_f_bos": 2,
                    "seed_indices": [s_i], "sweep_id": sweep_id, "mass": 0.22,
                    "n_outer": 32, "n_m_per_outer": 8, "n_u_per_outer": 1, "kappa_prop": 1.4,
                    "run_rewired_null": rnull, "shard_tag": stag, "calibration_passed": True,
                },
            )
        # 2. Wave 2A SU(2) 3rd volume T=135 (2 shards) + T=105 s345 (1 shard)
        for tT, sids, nout, rnull, stag in (
            (135, [0, 1],    36, True,  "s01"),
            (135, [2, 3],    36, False, "s23"),
            (105, [3, 4, 5], 42, False, "s345"),
        ):
            add_if_needed(
                "exp7_b54_joint_um_g23", "exp7_kahler_dirac_u1",
                f"g23_b54_joint_su2_S3_T{tT}_Nf24_{stag}",
                f"b54_joint_um_beta0_lam0_su2_S3_T{tT}_Nf24_{stag}_g23",
                {
                    "group": "SU2", "topo": "S3", "target_T": tT, "n_f_ferm": 24, "n_f_bos": 2,
                    "seed_indices": sids, "sweep_id": sweep_id, "n_outer": nout,
                    "n_m_per_outer": 10, "n_u_per_outer": 1, "kappa_prop": 1.4,
                    "run_rewired_null": rnull, "shard_tag": stag, "calibration_passed": True,
                },
            )
        # 3. Wave 2C High-stat S^3 & RP^3 Banks-Casher T=10 (2 shards)
        for sub_tag in ("RP3", "S3"):
            add_if_needed(
                "exp7_b55_beta0_bc_T10_w2_g23", "exp7_kahler_dirac_u1",
                f"g23w2_b55_beta0_bc_T10_{sub_tag}_m045_nc10",
                f"b55_zero_dial_banks_casher_T10_{sub_tag}_m045_nc10_w2_g23",
                {"substrate_tag": sub_tag, "sweep_id": sweep_id, "m_sea_match": 0.45, "n_f_match": 24, "n_cfg": 10, "calibration_passed": True},
            )
        # 4. Wave 2D Cap-free Regge dyn4d T=6 (2 shards: SU2, U1)
        for grp, nf in (("SU2", 24), ("U1", 24)):
            add_if_needed(
                "exp7_b55_regge_dyn4d_b0_g23", "exp7_kahler_dirac_u1",
                f"g23_b55_regge_dyn4d_beta0_{grp.lower()}_L3_T6_m025_Nf{nf}",
                f"b55_capfree_regge_dyn4d_beta0_0_{grp.lower()}_L3_T6_m025_Nf{nf}_g23",
                {"group": grp, "L": 3, "T": 6, "mass": 0.25, "n_f": nf, "sweep_id": sweep_id, "calibration_passed": True},
            )
        # 5. Wave 2A U(1) RP^3 (2 shards, 3rd topology!) + U(1) S^3 T=135 s45 (1 shard -> N=6!)
        for topo, tT, sids, nout, rnull, stag in (
            ("RP3",  96, [0, 1, 2], 50, True,  "s012"),
            ("RP3",  96, [3, 4, 5], 50, False, "s345"),
            ("S3",  135, [4, 5],    52, False, "s45"),
        ):
            add_if_needed(
                "exp7_b54_joint_um_g23", "exp7_kahler_dirac_u1",
                f"g23_b54_joint_u1_{topo}_T{tT}_Nf24_{stag}",
                f"b54_joint_um_beta0_lam0_u1_{topo}_T{tT}_Nf24_{stag}_g23",
                {
                    "group": "U1", "topo": topo, "target_T": tT, "n_f_ferm": 24, "n_f_bos": 4,
                    "seed_indices": sids, "sweep_id": sweep_id, "n_outer": nout,
                    "n_m_per_outer": 12, "n_u_per_outer": 2, "kappa_prop": 1.8,
                    "run_rewired_null": rnull, "shard_tag": stag, "calibration_passed": True,
                },
            )
        # 6. Wave 2B L=3 full hot/cold true-equilibrium hysteresis (4 fast shards!)
        for nf in (32, 20):
            for sk in ("cold", "hot"):
                add_if_needed(
                    "exp7_b55_su3_true_hyst_w2_g23", "exp7_kahler_dirac_u1",
                    f"g23w2_b55_su3_truehyst_L3_T4_m025_Nf{nf}_{sk}",
                    f"b55_su3_true_equil_hyst_L3_T4_m025_Nf{nf}_{sk}_w2_g23",
                    {"L": 3, "n_f": nf, "start_kind": sk, "sweep_id": sweep_id, "n_warm": 28, "n_re": 6, "n_ms": 20, "calibration_passed": True},
                )
    return jobs


def build_jobs_gauge022_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Adaptive Wave 2 (`--profile gauge-022-wave2`, 20 finely-sharded jobs on 20 CPU cores, longest first!):
      - Wave 2A (`B50` Part 1A, 5 shards): 2-stage exact Metropolis HMC (`tau_warm=0.28×18 -> tau_ms=0.16×20`,
        `T_MD=8.24`) `L=4, T=4` `SU(3)` `N_f=32, m=0.25` at `β₀ ≡ 0` (`hot`, `cold`, `null_s0/1/2`) closing
        BOTH `gauge-021` `Creutz=1.536` AND Wave 1 short-`tau` hysteresis!
      - Wave 2B (`B50` Part 1B, 5 shards): 2-stage real-space static potential `V(r)` & string tension `σ_12`
        at deep-Coulomb sweet spot `m=0.30, N_f=20` on `L=4, T=6` (`U(1)` vs `SU(2)` vs `SU(3)` `c0+c1`) +
        fixed `SU(2)` `m=0.45, N_f=24` completion!
      - Wave 2C (`B51` Part A, 7 shards): 2-stage Zero-Dial (`β₀ ≡ 0`) + Cap-Free Unification lockdown across
        Zero-Gravity Pure-Sakharov `S³` (`SU(2) N_f=24` + `SU(3) N_f=32 sm/ctrl/null`) & Cap-Free 4D Regge
        `T³` (`L=3 SU(3) N_f=32` + 2nd volume `L=4 U(1)/SU(2)`)!
      - Wave 2D (`B51` Part B, 3 shards): 3D `L=4` `entropy_beta0` completion + 3rd 3D closed-manifold
        substrate (irregular `local_strict` 3D `T³ L=3`, all 6 arms sharded across 2 workers)!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    # 1. Queue longest shards FIRST: Wave 2A L=4 SU(3) 2-stage hot/cold/nulls (5 shards) & Wave 2B L=4 T=6 SU(3) V(r) (2 shards)
    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for arm in ("hot", "cold", "null_s0", "null_s1", "null_s2"):
            add_if_needed(
                "exp7_b50_su3_L4_2stage_w2_g22", "exp7_kahler_dirac_u1",
                f"g22w2_b50_su3_loc_L4_T4_m025_Nf32_{arm}",
                f"b50_2stage_tight_su3_loc_L4_T4_m025_Nf32_{arm}_w2_g22",
                {"arm": arm, "sweep_id": sweep_id, "mass": 0.25, "n_f": 32, "calibration_passed": True},
            )
        for ctag in ("c0", "c1"):
            add_if_needed(
                "exp7_b50_vr_2stage_w2_g22", "exp7_kahler_dirac_u1",
                f"g22w2_b50_vr_su3_loc_L4_T6_m030_Nf20_{ctag}",
                f"b50_2stage_Vr_su3_loc_L4_T6_m030_Nf20_{ctag}_w2_g22",
                {"group": "SU3", "L": 4, "T": 6, "mass": 0.30, "n_f": 20, "sweep_id": sweep_id, "chain_tag": ctag, "calibration_passed": True},
            )
        # Wave 2C: Cap-Free Regge L=4 SU(2) & L=3 SU(3), Sakharov S^3 SU(3) (sm/ctrl/null) & SU(2)
        add_if_needed(
            "exp7_b51_capfree_2stage_w2_g22", "exp7_kahler_dirac_u1",
            "g22w2_b51_regge_T3_su2_L4_T4_m025_Nf24",
            "b51_2stage_capfree_beta0_0_regge_T3_su2_L4_T4_m025_Nf24_w2_g22",
            {"substrate_kind": "regge_T3", "group": "SU2", "L": 4, "T": 4, "mass": 0.25, "n_f": 24, "sweep_id": sweep_id, "mode_role": "full", "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b51_capfree_2stage_w2_g22", "exp7_kahler_dirac_u1",
            "g22w2_b51_regge_T3_su3_L3_T4_m025_Nf32",
            "b51_2stage_capfree_beta0_0_regge_T3_su3_L3_T4_m025_Nf32_w2_g22",
            {"substrate_kind": "regge_T3", "group": "SU3", "L": 3, "T": 4, "mass": 0.25, "n_f": 32, "sweep_id": sweep_id, "mode_role": "full", "calibration_passed": True},
        )
        for role in ("ctrl", "null", "sm"):
            add_if_needed(
                "exp7_b51_capfree_2stage_w2_g22", "exp7_kahler_dirac_u1",
                f"g22w2_b51_sakharov_S3_su3_L3_T4_m025_Nf32_{role}",
                f"b51_2stage_capfree_beta0_0_sakharov_S3_su3_L3_T4_m025_Nf32_{role}_w2_g22",
                {"substrate_kind": "sakharov_S3", "group": "SU3", "L": 3, "T": 4, "mass": 0.25, "n_f": 32, "sweep_id": sweep_id, "mode_role": role, "calibration_passed": True},
            )
        add_if_needed(
            "exp7_b51_capfree_2stage_w2_g22", "exp7_kahler_dirac_u1",
            "g22w2_b51_sakharov_S3_su2_L3_T4_m025_Nf24",
            "b51_2stage_capfree_beta0_0_sakharov_S3_su2_L3_T4_m025_Nf24_w2_g22",
            {"substrate_kind": "sakharov_S3", "group": "SU2", "L": 3, "T": 4, "mass": 0.25, "n_f": 24, "sweep_id": sweep_id, "mode_role": "full", "calibration_passed": True},
        )
        # Wave 2B medium/fast: SU(2) m=0.30 & m=0.45, U(1) m=0.30, Regge L=4 U(1)
        add_if_needed(
            "exp7_b50_vr_2stage_w2_g22", "exp7_kahler_dirac_u1",
            "g22w2_b50_vr_su2_loc_L4_T6_m030_Nf20",
            "b50_2stage_Vr_su2_loc_L4_T6_m030_Nf20_w2_g22",
            {"group": "SU2", "L": 4, "T": 6, "mass": 0.30, "n_f": 20, "sweep_id": sweep_id, "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b50_vr_2stage_w2_g22", "exp7_kahler_dirac_u1",
            "g22w2_b50_vr_su2_loc_L4_T6_m045_Nf24",
            "b50_2stage_Vr_su2_loc_L4_T6_m045_Nf24_w2_g22",
            {"group": "SU2", "L": 4, "T": 6, "mass": 0.45, "n_f": 24, "sweep_id": sweep_id, "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b51_capfree_2stage_w2_g22", "exp7_kahler_dirac_u1",
            "g22w2_b51_regge_T3_u1_L4_T4_m025_Nf20",
            "b51_2stage_capfree_beta0_0_regge_T3_u1_L4_T4_m025_Nf20_w2_g22",
            {"substrate_kind": "regge_T3", "group": "U1", "L": 4, "T": 4, "mass": 0.25, "n_f": 20, "sweep_id": sweep_id, "mode_role": "full", "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b50_vr_2stage_w2_g22", "exp7_kahler_dirac_u1",
            "g22w2_b50_vr_u1_loc_L4_T6_m030_Nf20",
            "b50_2stage_Vr_u1_loc_L4_T6_m030_Nf20_w2_g22",
            {"group": "U1", "L": 4, "T": 6, "mass": 0.30, "n_f": 20, "sweep_id": sweep_id, "calibration_passed": True},
        )

    # 2. Wave 2D (`B51` Part B): L=4 entropy_beta0 (~3 min!) + 3rd long-range 3D torus T3(3x3x6) (V=54, d_0=3.0, 4 single-arm shards) + Non-toroidal RP^3 (V=40, d_0=4.0, 2 shards)!
    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for sh_lbl, specs in (
            ("gapless", [("gapless_coupled", "coupled", +280.0, 0.0, 12.0)]),
            ("massive", [("massive_mu6",     "coupled", +280.0, 6.0, 12.0)]),
            ("repel",   [("repel_coupled",   "coupled", -280.0, 0.0, 12.0)]),
            ("gn_ent",  [("pure_gn_b40",     "geom_only",  0.0, 0.0, 12.0), ("entropy_beta0", "geom_only", 0.0, 0.0, 0.0)]),
        ):
            add_if_needed(
                "exp8_b51_3d_2sol_mfd_w2_g22", "exp8_emergent_multiway_gauge",
                f"g22w2_b51_3d_2sol_T3_3x3x6_{sh_lbl}",
                f"b51_3d_gapless_2sol_T3_3x3x6_{sh_lbl}_n4_s80_w2_g22",
                {
                    "mfd_kind": "T3_3x3x6", "shard_label": sh_lbl, "arms_spec": specs,
                    "n_seeds": 4, "n_steps": 80, "sweep_id": sweep_id, "Q": 28, "calibration_passed": True,
                },
            )
        add_if_needed(
            "exp8_b51_3d_2sol_mfd_w2_g22", "exp8_emergent_multiway_gauge",
            "g22w2_b51_3d_2sol_RP3_gapless_mass_rep",
            "b51_3d_gapless_2sol_RP3_gapless_mass_rep_n6_s100_w2_g22",
            {
                "mfd_kind": "RP3", "shard_label": "gapless_mass_rep",
                "arms_spec": [
                    ("gapless_coupled", "coupled", +240.0, 0.0, 12.0),
                    ("massive_mu6",     "coupled", +240.0, 6.0, 12.0),
                    ("repel_coupled",   "coupled", -240.0, 0.0, 12.0),
                ],
                "n_seeds": 6, "n_steps": 100, "sweep_id": sweep_id, "Q": 18, "calibration_passed": True,
            },
        )
        add_if_needed(
            "exp8_b51_3d_2sol_mfd_w2_g22", "exp8_emergent_multiway_gauge",
            "g22w2_b51_3d_2sol_RP3_gn_ent_geom",
            "b51_3d_gapless_2sol_RP3_gn_ent_geom_n6_s100_w2_g22",
            {
                "mfd_kind": "RP3", "shard_label": "gn_ent_geom",
                "arms_spec": [
                    ("pure_gn_b40",       "geom_only",    0.0, 0.0, 12.0),
                    ("entropy_beta0",     "geom_only",    0.0, 0.0,  0.0),
                    ("gapless_geom_only", "geom_only", +320.0, 0.0, 12.0),
                ],
                "n_seeds": 6, "n_steps": 100, "sweep_id": sweep_id, "Q": 18, "calibration_passed": True,
            },
        )
        add_if_needed(
            "exp8_b51_3d_2sol_L4_arm_g22", "exp8_emergent_multiway_gauge",
            "g22_b51_3d_2sol_L4_entropy_beta0_k0_w2",
            "b51_3d_gapless_2sol_L4_entropy_beta0_k0_n4_s100_w2_g22",
            {
                "arm_label": "entropy_beta0", "med_mode": "geom_only", "kappa_med": 0.0, "mu": 0.0,
                "beta_geom": 0.0, "n_seeds": 4, "n_steps": 100, "sweep_id": sweep_id,
                "L": 4, "Q": 28, "shard_tag": "w2", "maxiter_step": 14, "calibration_passed": True,
            },
        )

    return jobs


def build_jobs_gauge022(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-022` Wave 1) 26-job finely-sharded parallel suite (`B50`, `B51`)
    on 20 CPU cores. Every shard sized to ~5–17 min (longest first, zero stragglers!)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    # 1. Queue longest shards FIRST (~12–17 min each): B50 L=4 SU(3) tight-Creutz lockdown (5 shards)
    #    & B50 L=4 T=6 SU(3) static potential chains (3 shards) & B51 cap-free SU(3) + 3D L=4 merger!
    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for arm in ("hot", "null_s0", "null_s1", "null_s2", "cold"):
            add_if_needed(
                "exp7_b50_su3_L4_tight_g22", "exp7_kahler_dirac_u1",
                f"g22_b50_su3_loc_L4_T4_m025_Nf32_{arm}",
                f"b50_tight_creutz_su3_loc_L4_T4_m025_Nf32_{arm}_g22",
                {"arm": arm, "sweep_id": sweep_id, "mass": 0.25, "n_f": 32, "n_leap": 20, "tau": 0.072, "calibration_passed": True},
            )

        # B51 Part A: Cap-free Regge T^3 SU(3) + Sakharov S^3 SU(2)/SU(3)
        add_if_needed(
            "exp7_b51_capfree_g22", "exp7_kahler_dirac_u1",
            "g22_b51_regge_T3_su3_L3_T4_m025",
            "b51_capfree_beta0_0_regge_T3_su3_L3_T4_m025_g22",
            {"substrate_kind": "regge_T3", "group": "SU3", "L": 3, "T": 4, "mass": 0.25, "nf_list": [0, 16, 24], "sweep_id": sweep_id, "n_th": 12, "n_ms": 16, "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b51_capfree_g22", "exp7_kahler_dirac_u1",
            "g22_b51_sakharov_S3_su2_L3_T4_m025",
            "b51_capfree_beta0_0_sakharov_S3_su2_L3_T4_m025_g22",
            {"substrate_kind": "sakharov_S3", "group": "SU2", "L": 3, "T": 4, "mass": 0.25, "nf_list": [0, 20], "sweep_id": sweep_id, "n_th": 14, "n_ms": 16, "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b51_capfree_g22", "exp7_kahler_dirac_u1",
            "g22_b51_sakharov_S3_su3_L3_T4_m025_sm",
            "b51_capfree_beta0_0_sakharov_S3_su3_L3_T4_m025_sm_g22",
            {"substrate_kind": "sakharov_S3", "group": "SU3", "L": 3, "T": 4, "mass": 0.25, "nf_list": [24], "sweep_id": sweep_id, "run_controls": False, "run_rewired_null": False, "n_th": 12, "n_ms": 16, "shard_tag": "sm", "calibration_passed": True},
        )

        # B50 Part 1B: Direct Real-Space Static Potential V(r) & String Tension at L=4, T=6, m=0.45, beta_0 === 0!
        for nf_v, ctag in ((24, "c0"), (24, "c1"), (16, "")):
            suf = f"_{ctag}" if ctag else ""
            add_if_needed(
                "exp7_b50_vr_g22", "exp7_kahler_dirac_u1",
                f"g22_b50_vr_su3_loc_L4_T6_m045_Nf{nf_v}{suf}",
                f"b50_beta0_0_Vr_su3_loc_L4_T6_m045_Nf{nf_v}{suf}_g22",
                {"group": "SU3", "mode": "local_strict_ke8_zv16_T3", "L": 4, "T": 6, "mass": 0.45, "n_f": nf_v, "sweep_id": sweep_id, "chain_tag": ctag, "n_th": 16, "n_ms": 26, "calibration_passed": True},
            )

    # 2. B51 Part B: Full 3D Gapless-Mediated Two-Soliton Merger on L=4 (5 single-arm shards, ~12–15 min each!)
    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for albl, mm, kap, muv in (
            ("gapless_coupled",   "coupled",   +280.0, 0.0),
            ("gapless_geom_only", "geom_only", +360.0, 0.0),
            ("massive_mu6",       "coupled",   +280.0, 6.0),
            ("pure_gn",           "geom_only",    0.0, 0.0),
            ("repel_coupled",     "coupled",   -280.0, 0.0),
        ):
            ktag = f"k{int(round(abs(kap)))}"
            add_if_needed(
                "exp8_b51_3d_2sol_L4_arm_g22", "exp8_emergent_multiway_gauge",
                f"g22_b51_3d_2sol_L4_{albl}_{ktag}",
                f"b51_3d_gapless_2sol_L4_{albl}_{ktag}_n4_s100_g22",
                {"arm_label": albl, "med_mode": mm, "kappa_med": kap, "mu": muv, "beta_geom": 12.0, "n_seeds": 4, "n_steps": 100, "sweep_id": sweep_id, "L": 4, "Q": 28, "maxiter_step": 14, "calibration_passed": True},
            )

    # 3. Medium shards (~5–11 min): B51 Regge 3-group sep, Regge SU(2)/U(1), Sakharov S^3 U(1), B50 SU(2)/U(1) V(r), & 3D L=3 merger!
    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        add_if_needed(
            "exp7_b51_regge_sep_g22", "exp7_kahler_dirac_u1",
            "g22_b51_regge_sep_L3_T6_m045_su3",
            "b51_capfree_regge_beta0_0_sep_L3_T6_m045_su3_g22",
            {"groups": ["SU3"], "L": 3, "T": 6, "mass": 0.45, "nf_list": [12, 24], "sweep_id": sweep_id, "shard_tag": "su3", "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b51_capfree_g22", "exp7_kahler_dirac_u1",
            "g22_b51_regge_T3_su2_L3_T4_m025",
            "b51_capfree_beta0_0_regge_T3_su2_L3_T4_m025_g22",
            {"substrate_kind": "regge_T3", "group": "SU2", "L": 3, "T": 4, "mass": 0.25, "nf_list": [0, 8, 16, 24], "sweep_id": sweep_id, "calibration_passed": True},
        )
        for nf_v in (24, 16):
            add_if_needed(
                "exp7_b50_vr_g22", "exp7_kahler_dirac_u1",
                f"g22_b50_vr_su2_loc_L4_T6_m045_Nf{nf_v}",
                f"b50_beta0_0_Vr_su2_loc_L4_T6_m045_Nf{nf_v}_g22",
                {"group": "SU2", "mode": "local_strict_ke8_zv16_T3", "L": 4, "T": 6, "mass": 0.45, "n_f": nf_v, "sweep_id": sweep_id, "n_th": 20, "n_ms": 44, "calibration_passed": True},
            )
        add_if_needed(
            "exp7_b51_regge_sep_g22", "exp7_kahler_dirac_u1",
            "g22_b51_regge_sep_L3_T6_m045_u1_su2",
            "b51_capfree_regge_beta0_0_sep_L3_T6_m045_u1_su2_g22",
            {"groups": ["U1", "SU2"], "L": 3, "T": 6, "mass": 0.45, "nf_list": [12, 24], "sweep_id": sweep_id, "shard_tag": "u1_su2", "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b51_capfree_g22", "exp7_kahler_dirac_u1",
            "g22_b51_sakharov_S3_u1_L3_T4_m025",
            "b51_capfree_beta0_0_sakharov_S3_u1_L3_T4_m025_g22",
            {"substrate_kind": "sakharov_S3", "group": "U1", "L": 3, "T": 4, "mass": 0.25, "nf_list": [0, 12, 24], "sweep_id": sweep_id, "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b51_capfree_g22", "exp7_kahler_dirac_u1",
            "g22_b51_regge_T3_u1_L3_T4_m025",
            "b51_capfree_beta0_0_regge_T3_u1_L3_T4_m025_g22",
            {"substrate_kind": "regge_T3", "group": "U1", "L": 3, "T": 4, "mass": 0.25, "nf_list": [0, 8, 16, 24], "sweep_id": sweep_id, "calibration_passed": True},
        )
        for nf_v in (24, 16):
            add_if_needed(
                "exp7_b50_vr_g22", "exp7_kahler_dirac_u1",
                f"g22_b50_vr_u1_loc_L4_T6_m045_Nf{nf_v}",
                f"b50_beta0_0_Vr_u1_loc_L4_T6_m045_Nf{nf_v}_g22",
                {"group": "U1", "mode": "local_strict_ke8_zv16_T3", "L": 4, "T": 6, "mass": 0.45, "n_f": nf_v, "sweep_id": sweep_id, "n_th": 26, "n_ms": 68, "calibration_passed": True},
            )

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        add_if_needed(
            "exp8_b51_3d_2sol_L3_g22", "exp8_emergent_multiway_gauge",
            "g22_b51_3d_2sol_merger_L3_k260",
            "b51_3d_gapless_2sol_L3_k260_n10_s150_g22",
            {"n_seeds": 10, "n_steps": 150, "kappa_med": 260.0, "beta_geom": 12.0, "sweep_id": sweep_id, "calibration_passed": True},
        )

    return jobs


def build_jobs_gauge021_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Adaptive Wave 2 (`--profile gauge-021-wave2`, 23 finely-sharded jobs, ~10-28 min each, zero stragglers):
      - Wave 2A (`B47`, 12 single-arm jobs): Strong-coupling gapless 2-soliton merger (`κ=+60` coupled,
        pure-geometric `κ=+80` geom_only, massive `μ=2.5`, repulsive `κ=-60`) across ALL 3 sizes `L=8, 10, 12`.
      - Wave 2B (`B46`, 6 single-group jobs): Tight-Creutz zero-dial (`β₀ ≡ 0`) 3-group staircase (`U(1)/SU(2)/SU(3)`)
        on `pachner_2rule L=3 T=6 m=0.45` (`N_f=8..24`) and colder `local_strict L=3 T=8 m=0.45` (`N_f=12,18,24`).
      - Wave 2C (`B43`, 3 jobs): Cap-free 4D Regge time-evolving `SU(3)` HMC at lighter quark mass `m = 0.16`
        (`L3T4, L3T6, L4T4`) to lock `Δβ_c < -0.15` & `>5σ` dynamical screening vs rewired null.
      - Wave 2D (`B47`/`B42`, 2 jobs): Independent 2nd 16-seed shards for 3D `L=4, 5` gapless mediator lockdown."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    # Queue longest Wave 2 shards first (L=12 single arms, SU3 T=8/T=6, B43 L=4 m=0.16)!
    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for L2, ns2, nst2, mit2 in ((12, 6, 75, 30), (10, 8, 90, 32), (8, 12, 100, 32)):
            for albl, mm, kap, muv in (
                ("gapless_coupled",   "coupled",   +60.0, 0.0),
                ("gapless_geom_only", "geom_only", +80.0, 0.0),
                ("massive_mu25",      "coupled",   +60.0, 2.5),
                ("repel_coupled",     "coupled",   -60.0, 0.0),
            ):
                ktag = f"k{int(round(abs(kap)))}"
                add_if_needed(
                    "exp8_b47_2sol_arm_w2_g21", "exp8_emergent_multiway_gauge",
                    f"g21w2_b47_2sol_L{L2}_{albl}_{ktag}",
                    f"b47_strong_2sol_L{L2}_{albl}_{ktag}_w2_g21",
                    {
                        "L": L2, "arm_label": albl, "med_mode": mm, "kappa_med": kap, "mu": muv,
                        "beta_geom": 18.0, "n_seeds": ns2, "n_steps": nst2, "maxiter_step": mit2,
                        "min_deg": 5, "max_deg": 7, "sweep_id": sweep_id, "calibration_passed": True,
                    },
                )

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # Wave 2B: B46 3-group zero-dial staircase (SU3 first -> SU2 -> U1)
        for mode, sm, T_v, nfl in (
            ("local_strict_ke8_zv16_T3", "loc", 8, [12, 18, 24]),
            ("pachner_2rule_ergodic_T3", "p2r", 6, [8, 12, 16, 20, 24]),
        ):
            for grp in ("SU3", "SU2", "U1"):
                add_if_needed(
                    "exp7_b46_sep_group_w2_g21", "exp7_kahler_dirac_u1",
                    f"g21w2_b46_sep_{grp.lower()}_{sm}_L3_T{T_v}_m045",
                    f"b46_zero_dial_staircase_{grp.lower()}_{sm}_L3_T{T_v}_m045_w2_g21",
                    {
                        "group": grp, "mode": mode, "L": 3, "T": T_v, "mass": 0.45,
                        "nf_list": nfl, "sweep_id": sweep_id, "calibration_passed": True,
                    },
                )
        # Wave 2C: B43 cap-free Regge dyn4d SU(3) lighter quark mass m = 0.16!
        for L3, T3 in ((4, 4), (3, 6), (3, 4)):
            add_if_needed(
                "exp7_b43_regge_dyn4d_su3_g21", "exp7_kahler_dirac_u1",
                f"g21_b43_regge_dyn4d_su3_L{L3}_T{T3}_m016",
                f"b43_capfree_regge_dyn4d_su3_L{L3}_T{T3}_m016_g21",
                {"L": L3, "T": T3, "mass": 0.16, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        # Wave 2D: Independent 2nd 16-seed shards for 3D B42 L=4, 5 lockdown
        for L3, ns3, nst3, bmut, bcoul in ((5, 16, 1100, 14000.0, 3600.0), (4, 16, 1100, 10000.0, 2800.0)):
            add_if_needed(
                "exp8_b47_b42_3d_w2_g21", "exp8_emergent_multiway_gauge",
                f"g21w2_b47_b42_3d_L{L3}_s2",
                f"b47_b42_3d_highstat_L{L3}_n{ns3}_s{nst3}_s2_w2_g21",
                {"L": L3, "n_seeds": ns3, "n_steps": nst3, "beta_mut": bmut, "beta_coul": bcoul, "shard_tag": "s2", "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge021(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-021` Wave 1) 29-job balanced parallel suite (`B46`, `B47`, `B43`)
    on 20 CPU cores. Longest shards queued FIRST to prevent single-core stragglers (~18-28 min wall)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    # 1. Queue longest jobs FIRST: sharded L=4 SU(3)/SU(2) B46, B43 L=4 dyn4d/BC, B47 L=12/L=10 & B39 L=4 Q=11!
    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for grp, kind, L, T_v, mv, nfl, cnfl, msc, rnull, stag in (
            ("SU3", "local_strict_ke8_zv16_T3", 4, 4, 0.25, [0, 8, 16, 24], [24], None, False, "lo"),
            ("SU3", "local_strict_ke8_zv16_T3", 4, 4, 0.25, [32], [32], None, True, "hi"),
            ("SU2", "local_strict_ke8_zv16_T3", 4, 4, 0.25, [0, 4, 8, 16, 24], [24], None, True, ""),
        ):
            mtag = f"m{int(round(mv * 100)):03d}"
            sk = {"freudenthal_reg_T3": "freud", "local_strict_ke8_zv16_T3": "loc", "pachner_2rule_ergodic_T3": "p2r"}.get(kind, kind)
            suf = f"_{stag}" if stag else ""
            add_if_needed(
                "exp7_b46_nonabelian_g21", "exp7_kahler_dirac_u1",
                f"g21_b46_{grp.lower()}_{sk}_L{L}_T{T_v}_{mtag}{suf}",
                f"b46_beta0_0_{grp.lower()}_{sk}_L{L}_T{T_v}_{mtag}{suf}_v2_g21",
                {"group": grp, "kind": kind, "L": L, "T": T_v, "mass": mv, "nf_list": nfl, "cold_nf_list": cnfl, "mass_scan": msc, "run_null": rnull, "shard_tag": stag, "sweep_id": sweep_id, "calibration_passed": True},
            )
        # B43 L=4 dyn4d SU(3) HMC & L=4 cold T=10 Banks-Casher
        add_if_needed(
            "exp7_b43_regge_dyn4d_su3_g21", "exp7_kahler_dirac_u1",
            "g21_b43_regge_dyn4d_su3_L4_T4_m025", "b43_capfree_regge_dyn4d_su3_L4_T4_m025_g21",
            {"L": 4, "T": 4, "mass": 0.25, "sweep_id": sweep_id, "calibration_passed": True},
        )
        add_if_needed(
            "exp7_b43_regge_bc_T10_g21", "exp7_kahler_dirac_u1",
            "g21_b43_regge_bc_T10_L4_static", "b43_capfree_regge_banks_casher_T10_L4_static_v2_g21",
            {"L": 4, "dynamic_4d": False, "sweep_id": sweep_id, "calibration_passed": True},
        )
        # B46 cold T=6 3-group force separation (U(1) vs SU(2) vs SU(3) at beta_0 === 0!)
        for mode, mv in (
            ("local_strict_ke8_zv16_T3", 0.45),
            ("pachner_2rule_ergodic_T3", 0.45),
            ("local_strict_ke8_zv16_T3", 0.25),
        ):
            sm = {"local_strict_ke8_zv16_T3": "loc", "pachner_2rule_ergodic_T3": "p2r"}[mode]
            mtag = f"m{int(round(mv * 100)):03d}"
            add_if_needed(
                "exp7_b46_force_sep_g21", "exp7_kahler_dirac_u1",
                f"g21_b46_sep_{sm}_L3_T6_{mtag}", f"b46_zero_dial_3group_sep_{sm}_L3_T6_{mtag}_v2_g21",
                {"mode": mode, "L": 3, "T": 6, "mass": mv, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        # B39 T^3 L=4 Q=11 longer-chain (150-step) positive-well shards
        for stag in ("s1", "s2"):
            add_if_needed(
                "exp8_b47_b39_L4_q11_g21", "exp8_emergent_multiway_gauge",
                f"g21_b47_b39_T3_L4_Q11_{stag}", f"b47_b39_T3_L4_Q11_long150_{stag}_g21",
                {"shard_tag": stag, "n_seeds": 2, "n_steps": 150, "sweep_id": sweep_id, "calibration_passed": True},
            )
        # B47 2-soliton gapless merger across L=12 (sharded s1/s2), L=10, L=8 (tight [5,7] + wide [4,9])
        for L2, dmin, dmax, ns, nst, kap, bg, stag in (
            (12, 5, 7, 4, 80, 12.0, 18.0, "s1"),
            (12, 5, 7, 4, 80, 12.0, 18.0, "s2"),
            (10, 5, 7, 8, 85, 12.0, 18.0, ""),
            (10, 4, 9, 8, 85, 12.0, 18.0, ""),
            ( 8, 5, 7, 12, 95, 12.0, 18.0, ""),
            ( 8, 4, 9, 12, 95, 12.0, 18.0, ""),
        ):
            dtag = f"deg{dmin}{dmax}"
            suf = f"_{stag}" if stag else ""
            add_if_needed(
                "exp8_b47_2sol_merger_g21", "exp8_emergent_multiway_gauge",
                f"g21_b47_2sol_merger_L{L2}_{dtag}{suf}",
                f"b47_gapless_2sol_merger_L{L2}_{dtag}_k{int(round(kap))}{suf}_g21",
                {"L": L2, "min_deg": dmin, "max_deg": dmax, "n_seeds": ns, "n_steps": nst, "kappa_med": kap, "beta_geom": bg, "shard_tag": stag, "sweep_id": sweep_id, "calibration_passed": True},
            )

    # 2. Mid-weight B46 L=3 SU(3) & SU(2) across regular, irregular, non-toroidal (RP^3, S^3) & dyn4d!
    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        b46_mid = [
            ("SU3", "local_strict_ke8_zv16_T3", 3, 4, 0.25, [0, 8, 16, 24, 32], [32], None),
            ("SU3", "pachner_2rule_ergodic_T3", 3, 4, 0.25, [0, 8, 16, 24, 32], [32], None),
            ("SU3", "freudenthal_reg_T3",       3, 4, 0.25, [0, 8, 16, 24, 32], [32], [0.25, 0.45, 0.70]),
            ("SU3", "topo_RP3",                 3, 4, 0.25, [0, 8, 16, 24, 32], [32], None),
            ("SU3", "topo_S3",                  3, 4, 0.25, [0, 8, 16, 24, 32], [32], None),
            ("SU3", "dyn4d",                    3, 4, 0.25, [0, 8, 16, 24, 36], [36], None),
            ("SU2", "local_strict_ke8_zv16_T3", 3, 4, 0.25, [0, 4, 8, 16, 24], [24], [0.25, 0.45, 0.70]),
            ("SU2", "pachner_2rule_ergodic_T3", 3, 4, 0.25, [0, 4, 8, 16, 24], [24], None),
            ("SU2", "topo_RP3",                 3, 4, 0.25, [0, 4, 8, 16, 24], [24], None),
            ("SU2", "topo_S3",                  3, 4, 0.25, [0, 4, 8, 16, 24], [24], None),
            ("SU2", "dyn4d",                    3, 4, 0.25, [0, 4, 8, 16, 24], [24], None),
        ]
        for grp, kind, L, T_v, mv, nfl, cnfl, msc in b46_mid:
            mtag = f"m{int(round(mv * 100)):03d}"
            sk = {"freudenthal_reg_T3": "freud", "local_strict_ke8_zv16_T3": "loc", "pachner_2rule_ergodic_T3": "p2r"}.get(kind, kind)
            vtag = "" if kind == "dyn4d" else "_v2"
            add_if_needed(
                "exp7_b46_nonabelian_g21", "exp7_kahler_dirac_u1",
                f"g21_b46_{grp.lower()}_{sk}_L{L}_T{T_v}_{mtag}",
                f"b46_beta0_0_{grp.lower()}_{sk}_L{L}_T{T_v}_{mtag}{vtag}_g21",
                {"group": grp, "kind": kind, "L": L, "T": T_v, "mass": mv, "nf_list": nfl, "cold_nf_list": cnfl, "mass_scan": msc, "sweep_id": sweep_id, "calibration_passed": True},
            )
        # B43 L=3 dyn4d SU(3) HMC (T=4, T=6) + L=3 cold T=10 Banks-Casher (static + dyn4d!) + B45 S3 null6
        for L3, T3 in ((3, 6), (3, 4)):
            add_if_needed(
                "exp7_b43_regge_dyn4d_su3_g21", "exp7_kahler_dirac_u1",
                f"g21_b43_regge_dyn4d_su3_L{L3}_T{T3}_m025", f"b43_capfree_regge_dyn4d_su3_L{L3}_T{T3}_m025_g21",
                {"L": L3, "T": T3, "mass": 0.25, "sweep_id": sweep_id, "calibration_passed": True},
            )
        for dyn_flag in (True, False):
            dtag = "dyn4d" if dyn_flag else "static"
            add_if_needed(
                "exp7_b43_regge_bc_T10_g21", "exp7_kahler_dirac_u1",
                f"g21_b43_regge_bc_T10_L3_{dtag}", f"b43_capfree_regge_banks_casher_T10_L3_{dtag}{'_v2' if not dyn_flag else ''}_g21",
                {"L": 3, "dynamic_4d": dyn_flag, "sweep_id": sweep_id, "calibration_passed": True},
            )
        add_if_needed(
            "exp7_b45_s3_null6_g21", "exp7_kahler_dirac_u1",
            "g21_b45_s3_null6_lockdown", "b45_beta0_0_S3_null6_lockdown_g21",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )

    # 3. B42 3D high-stat lockdown (L=4, 5)
    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for L3, ns3, nst3, bmut, bcoul in ((5, 16, 1100, 14000.0, 3600.0), (4, 24, 1100, 10000.0, 2800.0)):
            add_if_needed(
                "exp8_b47_b42_3d_hs_g21", "exp8_emergent_multiway_gauge",
                f"g21_b47_b42_3d_L{L3}_highstat", f"b47_b42_3d_highstat_L{L3}_n{ns3}_s{nst3}_g21",
                {"L": L3, "n_seeds": ns3, "n_steps": nst3, "beta_mut": bmut, "beta_coul": bcoul, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge020_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-020` Wave 2) 19-job balanced adaptive lockdown suite on 20 CPU cores.
    Longest jobs queued FIRST (~8-16 min wall time, zero single-core stragglers)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    # 1. Longest Wave 2C B39 shards (T3_L4 2-seed shards & sharded S3/T3_L3) + B45 topology/dyn4d/L4 Coulomb FIRST!
    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for topo, gv, Qv, bg, stag, ns, nst in (
            ("T3_L4", 6.0, 11, 10.0, "s1", 2, 60),
            ("T3_L4", 6.0, 11, 10.0, "s2", 2, 60),
            ("T3_L4", 7.5, 24,  8.0, "s1", 2, 60),
            ("T3_L4", 7.5, 24,  8.0, "s2", 2, 60),
            ("S3",    7.5, 24,  8.0, "s2", 2, 125),
            ("S3",    7.5, 24,  8.0, "s3", 2, 125),
            ("S3",    5.5,  8, 10.0, "s1", 2, 125),
            ("T3_L3", 7.5, 24, 12.0, "s1", 3, 115),
        ):
            pol = "poswell" if Qv <= 12 else "negthroat"
            add_if_needed(
                "exp8_b39_coremix_w2_g20", "exp8_emergent_multiway_gauge",
                f"g20w2_b39_coremix_{pol}_{topo}_Q{Qv}_bg{int(round(bg))}_{stag}",
                f"b39_3d_coremix_{pol}_{topo}_Q{Qv}_bg{int(round(bg))}_{stag}_w2_g20",
                {"topo": topo, "g_val": gv, "Q": Qv, "beta_gn": bg, "shard_tag": stag, "n_seeds": ns, "n_steps": nst, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # Wave 2A2: B45 beta_0 == 0 on S^3, RP^3, and Time-Evolving 4D Pachner spacetime!
        for ktag in ("topo_RP3", "topo_S3", "dyn4d"):
            add_if_needed(
                "exp7_b45_topo_dyn4d_w2_g20", "exp7_kahler_dirac_u1",
                f"g20w2_b45_{ktag}_T4_m025", f"b45_zero_dial_beta0_0_{ktag}_T4_m025_w2_g20",
                {"kind_tag": ktag, "sweep_id": sweep_id, "calibration_passed": True},
            )
        # Wave 2A1: B45 beta_0 == 0 L=4 real-space 1/r Coulomb potential (R^2_coul, 3 substrates!)
        for mode, nf in (("local_strict_ke8_zv16_T3", 20), ("pachner_2rule_ergodic_T3", 20), ("freudenthal_reg_T3", 20)):
            sm = {"freudenthal_reg_T3": "freud", "local_strict_ke8_zv16_T3": "loc", "pachner_2rule_ergodic_T3": "p2r"}[mode]
            add_if_needed(
                "exp7_b45_coulomb_L4_w2_g20", "exp7_kahler_dirac_u1",
                f"g20w2_b45_coulomb_L4_{sm}_Nf{nf}", f"b45_coulomb_1overr_L4_T4_{sm}_Nf{nf}_w2_g20",
                {"mode": mode, "n_f": nf, "sweep_id": sweep_id, "calibration_passed": True},
            )
        # Wave 2A3: B45 fine N_f = 5..12 susceptibility peak chi_P & hysteresis anatomy!
        for mode in ("local_strict_ke8_zv16_T3", "freudenthal_reg_T3"):
            sm = {"freudenthal_reg_T3": "freud", "local_strict_ke8_zv16_T3": "loc"}[mode]
            add_if_needed(
                "exp7_b45_trans_fine_w2_g20", "exp7_kahler_dirac_u1",
                f"g20w2_b45_transition_fine_{sm}_L3", f"b45_transition_fine_Nf5to12_{sm}_L3_w2_g20",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        # Wave 2B: B42 3-size 3D scaled gapless attraction (L=5, 4, 3) + 2D clean mutual & bounded [5,7]!
        for L3, ns3, nst3, bmut, bcoul in ((5, 10, 680, 10000.0, 2600.0), (4, 14, 650, 8000.0, 2200.0), (3, 16, 550, 6000.0, 1800.0)):
            add_if_needed(
                "exp8_b42_3d_scaled_w2_g20", "exp8_emergent_multiway_gauge",
                f"g20w2_b42_3d_gapless_L{L3}", f"b42_3d_gapless_scaled_L{L3}_w2_g20",
                {"L": L3, "n_seeds": ns3, "n_steps": nst3, "beta_mut": bmut, "beta_coul": bcoul, "sweep_id": sweep_id, "calibration_passed": True},
            )
        for mtag in ("mutual_clean_L8_10_12", "bounded_deg57_L8_10"):
            add_if_needed(
                "exp8_b42_2d_clean_w2_g20", "exp8_emergent_multiway_gauge",
                f"g20w2_b42_2d_{mtag}", f"b42_2d_{mtag}_w2_g20",
                {"mode_tag": mtag, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge020(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-020` Wave 1) 24-job balanced parallel suite (`B45`, `B39`, `B42`) on 20 CPU cores.
    Longest shards are queued FIRST so all 20 cores stay saturated with zero single-core stragglers (~12-22 min wall)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    # 1. Queue longest B45 (L=4 T=4 & T=6) & B39 (RP3 & S3 shards) FIRST!
    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        b45_heavy = [
            ("local_strict_ke8_zv16_T3", 4, 4, 0.25, [0, 2, 4, 8, 12, 16, 20, 24], [12, 16, 24]),
            ("local_strict_ke8_zv16_T3", 3, 6, 0.25, [0, 2, 4, 8, 12, 16, 20, 24], [12, 16, 24]),
            ("pachner_2rule_ergodic_T3", 3, 6, 0.25, [0, 2, 4, 8, 12, 16, 20, 24], [12, 16, 24]),
            ("freudenthal_reg_T3",       3, 6, 0.25, [0, 2, 4, 8, 12, 16, 20, 24], [12, 16, 24]),
        ]
        for mode, L, T_v, mv, nfl, cnfl in b45_heavy:
            sm = {"freudenthal_reg_T3": "freud", "local_strict_ke8_zv16_T3": "loc", "pachner_2rule_ergodic_T3": "p2r", "pachner_unreg_control_T3": "unreg"}[mode]
            mtag = f"m{int(round(mv * 100)):03d}"
            add_if_needed(
                "exp7_b45_zero_dial_g20", "exp7_kahler_dirac_u1",
                f"g20_b45_{sm}_L{L}_T{T_v}_{mtag}", f"b45_zero_dial_beta0_eq_0_{sm}_L{L}_T{T_v}_{mtag}_g20",
                {"mode": mode, "L": L, "T": T_v, "mass": mv, "nf_list": nfl, "cold_nf_list": cnfl, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        # B39 CoreMix Dual-Polarity 3D Quantum Backreaction (10 balanced shards across T^3, S^3, RP^3!)
        b39_specs = [
            ("RP3",   6.0, 11, 10.0, "s1", 3, 150),
            ("RP3",   6.0, 11, 10.0, "s2", 3, 150),
            ("RP3",   7.5, 24,  8.0, "s1", 3, 150),
            ("RP3",   7.5, 24,  8.0, "s2", 3, 150),
            ("S3",    6.0, 11, 10.0, "s1", 4, 170),
            ("S3",    6.0, 11, 10.0, "s2", 4, 170),
            ("S3",    7.5, 24,  8.0, "s1", 4, 170),
            ("T3_L3", 6.0, 11, 10.0, "s1", 5, 190),
            ("T3_L3", 6.0, 11, 10.0, "s2", 5, 190),
            ("T3_L3", 7.5, 24,  8.0, "s1", 5, 190),
            ("T3_L3", 7.5, 24,  8.0, "s2", 5, 190),
        ]
        for topo, gv, Qv, bg, stag, ns, nst in b39_specs:
            pol = "poswell" if Qv <= 12 else "negthroat"
            add_if_needed(
                "exp8_b39_coremix_g20", "exp8_emergent_multiway_gauge",
                f"g20_b39_coremix_{pol}_{topo}_Q{Qv}_{stag}",
                f"b39_3d_coremix_{pol}_{topo}_Q{Qv}_bg{int(round(bg))}_{stag}_g20",
                {"topo": topo, "g_val": gv, "Q": Qv, "beta_gn": bg, "shard_tag": stag, "n_seeds": ns, "n_steps": nst, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # Remaining B45 L=3 T=4 (3 masses + 3 substrates + unregulated causal control = 6 jobs)
        b45_mid = [
            ("local_strict_ke8_zv16_T3", 3, 4, 0.15, [0, 1, 2, 4, 8, 12, 16, 20],     [8, 12, 16, 20]),
            ("local_strict_ke8_zv16_T3", 3, 4, 0.25, [0, 1, 2, 4, 8, 12, 16, 20, 24], [8, 12, 16, 20, 24]),
            ("local_strict_ke8_zv16_T3", 3, 4, 0.40, [0, 2, 4, 8, 12, 16, 24, 32],    [16, 24, 32]),
            ("pachner_2rule_ergodic_T3", 3, 4, 0.25, [0, 1, 2, 4, 8, 12, 16, 20, 24], [12, 16, 20, 24]),
            ("freudenthal_reg_T3",       3, 4, 0.25, [0, 1, 2, 4, 8, 12, 16, 20, 24], [12, 16, 20, 24]),
            ("pachner_unreg_control_T3", 3, 4, 0.25, [0, 2, 4, 8, 12, 16, 20, 24],    [12, 16, 24]),
        ]
        for mode, L, T_v, mv, nfl, cnfl in b45_mid:
            sm = {"freudenthal_reg_T3": "freud", "local_strict_ke8_zv16_T3": "loc", "pachner_2rule_ergodic_T3": "p2r", "pachner_unreg_control_T3": "unreg"}[mode]
            mtag = f"m{int(round(mv * 100)):03d}"
            add_if_needed(
                "exp7_b45_zero_dial_g20", "exp7_kahler_dirac_u1",
                f"g20_b45_{sm}_L{L}_T{T_v}_{mtag}", f"b45_zero_dial_beta0_eq_0_{sm}_L{L}_T{T_v}_{mtag}_g20",
                {"mode": mode, "L": L, "T": T_v, "mass": mv, "nf_list": nfl, "cold_nf_list": cnfl, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        # B42 Gapless-Mediator Long-Range Two-Body Attraction (4 fast-to-medium jobs: 3-size 2D + mass crossover & 3D!)
        add_if_needed(
            "exp8_b42_cross_3d_g20", "exp8_emergent_multiway_gauge",
            "g20_b42_mass_crossover_and_3d", "b42_mass_crossover_2d_and_3d_L3_L4_g20",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )
        for L, md, xd, ns, nst in ((12, 4, 9, 14, 1800), (10, 4, 9, 16, 1500), (8, 4, 9, 18, 1200)):
            dtag = f"deg{md}{xd}"
            add_if_needed(
                "exp8_b42_2d_gapless_g20", "exp8_emergent_multiway_gauge",
                f"g20_b42_2d_gapless_L{L}_{dtag}", f"b42_2d_gapless_mediator_L{L}_{dtag}_g20",
                {"L": L, "min_deg": md, "max_deg": xd, "n_seeds": ns, "n_steps": nst, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge019_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-019` Wave 2) 18-job parallel adaptive deep-dive & lockdown suite on 20 CPU cores.
    Longest shards are queued first so all 18 jobs finish cleanly within ~15-20 min wall time."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        # Wave 2A: B39 Dual-Polarity 3D Quantum Backreaction (8 sharded jobs, longest first!)
        for topo, gv, Qv, bg, stag, ns, nst in (
            ("RP3", 6.0, 11, 8.0, "s1", 5, 240),
            ("T3_L3", 6.0, 11, 8.0, "s1", 5, 260),
            ("T3_L3", 6.0, 11, 8.0, "s2", 5, 260),
            ("T3_L3", 6.0, 11, 14.0, "s1", 5, 260),
            ("S3", 6.0, 11, 8.0, "s1", 5, 240),
            ("T3_L3", 7.5, 24, 6.0, "s1", 5, 260),
            ("T3_L3", 7.5, 24, 6.0, "s2", 5, 260),
        ):
            pol = "poswell" if Qv <= 12 else "negthroat"
            add_if_needed(
                "exp8_b39_fastmix_w2_g19", "exp8_emergent_multiway_gauge",
                f"g19w2_b39_3d_{pol}_{topo}_Q{Qv}_bg{int(round(bg))}_{stag}",
                f"b39_3d_fastmix_{pol}_{topo}_Q{Qv}_bg{int(round(bg))}_{stag}_w2_g19",
                {"topo": topo, "g_val": gv, "Q": Qv, "beta_gn": bg, "shard_tag": stag, "n_seeds": ns, "n_steps": nst, "sweep_id": sweep_id, "calibration_passed": True},
            )
        add_if_needed(
            "exp8_b39_polarity_w2_g19", "exp8_emergent_multiway_gauge",
            "g19w2_b39_3d_charge_polarity_ladder", "b39_3d_charge_polarity_ladder_L3_L4_w2_g19",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # Wave 2C: B37 Cap-Free 4D Regge-Healed Live SU(3) HMC Lockdown (4 jobs, L=4 first!)
        for L, T_val, mv in ((4, 4, 0.18), (4, 4, 0.25), (3, 6, 0.25), (3, 4, 0.18)):
            mtag = f"m{int(round(mv * 100)):03d}"
            add_if_needed(
                "exp7_b37_regge_su3_w2_g19", "exp7_kahler_dirac_u1",
                f"g19w2_b37_regge_su3_L{L}_T{T_val}_{mtag}", f"b37_capfree_regge_su3_L{L}_T{T_val}_{mtag}_w2_g19",
                {"L": L, "T": T_val, "mass": mv, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        # Wave 2D: B40 Short-Range Contact Binding & 3-Size Cooperative Potential (2 jobs)
        add_if_needed(
            "exp8_b40_shortrange_w2_g19", "exp8_emergent_multiway_gauge",
            "g19w2_b40_shortrange_d1_d2_binding_L8", "b40_shortrange_contact_binding_L8_w2_g19",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )
        add_if_needed(
            "exp8_b40_3size_pot_w2_g19", "exp8_emergent_multiway_gauge",
            "g19w2_b40_3size_coop_potential_L8_10_12", "b40_3size_coop_contact_vs_dipole_screen_w2_g19",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )

        # Wave 2B: B38 3-Size SO(6) L=5, Irreg g=8.0, & Clean SO(8) / RP^3 (4 jobs)
        add_if_needed(
            "exp8_b38_so6_L5_w2_g19", "exp8_emergent_multiway_gauge",
            "g19w2_b38_3d_so6_L5_reg", "b38_3d_so6_flavor_bag_L5_reg_w2_g19",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )
        add_if_needed(
            "exp8_b38_so8_clean_w2_g19", "exp8_emergent_multiway_gauge",
            "g19w2_b38_3d_so8_reg_L3_L4", "b38_3d_so8_clean_reg_L3_L4_w2_g19",
            {"mode_tag": "reg_L3_L4", "sweep_id": sweep_id, "calibration_passed": True},
        )
        add_if_needed(
            "exp8_b38_so8_clean_w2_g19", "exp8_emergent_multiway_gauge",
            "g19w2_b38_3d_so8_irreg_and_rp3", "b38_3d_so8_clean_irreg_and_rp3_w2_g19",
            {"mode_tag": "irreg_and_rp3", "sweep_id": sweep_id, "calibration_passed": True},
        )
        add_if_needed(
            "exp8_b38_so6_irreg_w2_g19", "exp8_emergent_multiway_gauge",
            "g19w2_b38_3d_so6_irreg_g80_L3_L4", "b38_3d_so6_irreg_g80_L3_L4_w2_g19",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )

    return jobs


def build_jobs_gauge019(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-019` Wave 1) 18-job parallel 4-frontier suite (`B39`, `B40`, `B38`, `B37`) on 20 CPU cores."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        # B39: 3D Dynamical Gross-Neveu Soliton -> 3D Spacetime Curvature Backreaction (6 jobs)
        for topo, btag, mnz, mxz, ns, nst in (
            ("T3_L3", "capfree", 6, 999, 8, 450),
            ("T3_L3", "bounded", 10, 18, 8, 450),
            ("S3", "capfree", 6, 999, 6, 400),
            ("RP3", "capfree", 6, 999, 5, 320),
        ):
            add_if_needed(
                "exp8_b39_3d_backreact_g19", "exp8_emergent_multiway_gauge",
                f"g19_b39_3d_backreact_{topo}_{btag}", f"b39_3d_gn_soliton_backreact_{topo}_{btag}_g19",
                {"topo": topo, "bound_tag": btag, "min_zv": mnz, "max_zv": mxz, "n_seeds": ns, "n_steps": nst, "sweep_id": sweep_id, "calibration_passed": True},
            )
        add_if_needed(
            "exp8_b39_3d_temp_g19", "exp8_emergent_multiway_gauge",
            "g19_b39_3d_backreact_T3_L3_temp_lo", "b39_3d_gn_temp_curve_lo_g19",
            {"part": "lo", "betas_gn": [0.0, 0.25, 0.5, 1.0], "sweep_id": sweep_id, "calibration_passed": True},
        )
        add_if_needed(
            "exp8_b39_3d_temp_g19", "exp8_emergent_multiway_gauge",
            "g19_b39_3d_backreact_T3_L3_temp_hi", "b39_3d_gn_temp_curve_hi_g19",
            {"part": "hi", "betas_gn": [2.0, 4.0, 8.0], "sweep_id": sweep_id, "calibration_passed": True},
        )

        # B40: 2D Two-Soliton Dynamic Gravitational Attraction, Merger & Dipole Screening (5 jobs)
        for L, gv, md, xd, ns, nst in (
            (8, 5.0, 5, 7, 10, 140),
            (8, 5.0, 4, 9, 10, 140),
            (8, 5.6, 5, 7, 10, 140),
            (10, 5.0, 5, 7, 6, 120),
        ):
            gtag = f"g{int(round(gv * 10)):02d}"
            dtag = f"deg{md}{xd}"
            lbl = "tight" if gv > 5.3 else "merger"
            add_if_needed(
                "exp8_b40_2sol_merger_g19", "exp8_emergent_multiway_gauge",
                f"g19_b40_2sol_{lbl}_L{L}_{gtag}_{dtag}", f"b40_2sol_dyn_grav_L{L}_{gtag}_{dtag}_g19",
                {"L": L, "g_val": gv, "min_deg": md, "max_deg": xd, "n_seeds": ns, "n_steps": nst, "sweep_id": sweep_id, "calibration_passed": True},
            )
        add_if_needed(
            "exp8_b40_2sol_pot_g19", "exp8_emergent_multiway_gauge",
            "g19_b40_2sol_potential_L8_L10", "b40_2sol_flat_vs_sculpted_potential_g19",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )

        # B38: Higher-Rank 3D SO(6) & SO(8) Flavor-Multiplet Bags (3 jobs)
        add_if_needed(
            "exp8_b38_3d_so6_g19", "exp8_emergent_multiway_gauge",
            "g19_b38_3d_so6_bags_reg_L3_L4", "b38_3d_so6_flavor_bags_reg_L3_L4_g19",
            {"irreg": False, "sweep_id": sweep_id, "calibration_passed": True},
        )
        add_if_needed(
            "exp8_b38_3d_so6_g19", "exp8_emergent_multiway_gauge",
            "g19_b38_3d_so6_bags_irreg_L3_L4", "b38_3d_so6_flavor_bags_irreg_L3_L4_g19",
            {"irreg": True, "sweep_id": sweep_id, "calibration_passed": True},
        )
        add_if_needed(
            "exp8_b38_3d_so8_g19", "exp8_emergent_multiway_gauge",
            "g19_b38_3d_so8_dimer_bag_L3_L4", "b38_3d_so8_dimer_bag_L3_L4_g19",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # B37: Live Dynamical 3-Color SU(3) HMC on Cap-Free 4D Regge-Healed Spacetimes (4 jobs)
        for L, T_val, mv in ((3, 4, 0.25), (3, 4, 0.18), (3, 6, 0.25), (4, 4, 0.25)):
            mtag = f"m{int(round(mv * 100)):03d}"
            add_if_needed(
                "exp7_b37_regge_su3_g19", "exp7_kahler_dirac_u1",
                f"g19_b37_regge_su3_hmc_L{L}_T{T_val}_{mtag}", f"b37_capfree_regge_su3_hmc_L{L}_T{T_val}_{mtag}_g19",
                {"L": L, "T": T_val, "mass": mv, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge018_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-018` Wave 2) 14-job surgical lockdown suite (16 CPU cores)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for L in (4, 5, 6):
            add_if_needed("exp8_b34_3d_2sol_w2_g18", "exp8_emergent_multiway_gauge", f"g18w2_b34_3d_2sol_antipodal_L{L}", f"b34_3d_2sol_antipodal_L{L}_w2_g18", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b34_irreg_2sol_w2_g18", "exp8_emergent_multiway_gauge", "g18w2_b34_irreg2d_2sol_buf2_L18", "b34_irreg2d_zero_scaffold_2sol_buf2_w2_g18", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b34_irreg_3sol_w2_g18", "exp8_emergent_multiway_gauge", "g18w2_b34_irreg2d_3sol_buf2_L18", "b34_irreg2d_zero_scaffold_3sol_buf2_w2_g18", {"sweep_id": sweep_id, "calibration_passed": True})
        for L, md, xd in ((6, 4, 9), (8, 4, 9), (10, 4, 9), (8, 5, 7)):
            dtag = f"deg{md}{xd}"
            add_if_needed("exp8_b36_backreact_w2_g18", "exp8_emergent_multiway_gauge", f"g18w2_b36_backreact_L{L}_{dtag}", f"b36_gn_soliton_backreact_L{L}_{dtag}_w2_g18", {"L": L, "min_deg": md, "max_deg": xd, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b36_temp_12s_w2_g18", "exp8_emergent_multiway_gauge", "g18w2_b36_temp_phase_12seed_L8", "b36_gn_soliton_backreact_temp_12s_w2_g18", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for L, T_val, fl in ((3, 4, 0.12), (3, 6, 0.18), (4, 4, 0.16)):
            ftag = f"flip{int(round(fl * 100)):02d}"
            add_if_needed("exp7_b35_dyn4d_su3_w2_g18", "exp7_kahler_dirac_u1", f"g18w2_b35_dyn4d_su3_L{L}_T{T_val}_{ftag}", f"b35_dyn4d_su3_hmc_L{L}_T{T_val}_{ftag}_w2_g18", {"L": L, "T": T_val, "step_flip_frac": fl, "sweep_id": sweep_id, "calibration_passed": True})

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        add_if_needed("exp4_b35_s3_nf24_w2_g18", "exp4_compact_u1_lgt", "g18w2_b35_s3_lam0_Nf24_V650_T5", "b35_s3_lam0_nf24_flavor_thresh_w2_g18", {"sweep_id": sweep_id, "calibration_passed": True})

    return jobs


def build_jobs_gauge018(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-018` Wave 1) 16-job parallel 3-frontier suite (`B34`, `B35`, `B36`)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for L in (4, 5):
            add_if_needed("exp8_b34_3d_2sol_g18", "exp8_emergent_multiway_gauge", f"g18_b34_3d_2sol_so4xso4_L{L}", f"b34_3d_2sol_local_gauge_L{L}_g18", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b34_3d_kxk_g18", "exp8_emergent_multiway_gauge", "g18_b34_3d_kxk_stokes_reg_irreg_L4", "b34_3d_kxk_emergent_wilson_stokes_g18", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b34_irreg_2sol_g18", "exp8_emergent_multiway_gauge", "g18_b34_irreg2d_zero_scaffold_2sol_braid_L16", "b34_irreg2d_zero_scaffold_2sol_braid_g18", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b34_irreg_3sol_g18", "exp8_emergent_multiway_gauge", "g18_b34_irreg2d_zero_scaffold_3sol_braid_L16", "b34_irreg2d_zero_scaffold_3sol_pure_braid_g18", {"sweep_id": sweep_id, "calibration_passed": True})
        for L in (8, 10):
            add_if_needed("exp8_b36_backreact_g18", "exp8_emergent_multiway_gauge", f"g18_b36_gn_soliton_curv_backreact_L{L}", f"b36_gn_soliton_spacetime_backreact_L{L}_g18", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b36_temp_phase_g18", "exp8_emergent_multiway_gauge", "g18_b36_gn_soliton_temp_phase_L8", "b36_gn_soliton_backreact_temp_curve_g18", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for T_val, fl in ((4, 0.10), (4, 0.18), (4, 0.26), (6, 0.16)):
            ftag = f"flip{int(round(fl * 100)):02d}"
            add_if_needed("exp7_b35_dyn4d_su3_g18", "exp7_kahler_dirac_u1", f"g18_b35_dyn4d_su3_hmc_T{T_val}_{ftag}", f"b35_dyn4d_su3_hmc_L3_T{T_val}_{ftag}_g18", {"L": 3, "T": T_val, "step_flip_frac": fl, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp7_b35_sigma2_su3_g18", "exp7_kahler_dirac_u1", "g18_b35_dyn_su3_hmc_Sigma2xS1", "b35_dyn_su3_kd_hmc_Sigma2xS1_T4_g18", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp7_b35_cold_t6_m016_g18", "exp7_kahler_dirac_u1", "g18_b35_dyn_su3_hmc_T3_cold_T6_and_m016", "b35_dyn_su3_T3_cold_T6_and_z3_tunnel_g18", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        add_if_needed("exp4_b35_s3_longequil_g18", "exp4_compact_u1_lgt", "g18_b35_s3_lam0_longequil_V650_T5", "b35_s3_lam0_longequil_3vol_fss_g18", {"target_T": 650, "T_time": 5, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp4_b35_s3_longequil_g18", "exp4_compact_u1_lgt", "g18_b35_s3_lam0_longequil_V940_T6", "b35_s3_lam0_longequil_3vol_fss_g18", {"target_T": 940, "T_time": 6, "sweep_id": sweep_id, "calibration_passed": True})

    return jobs


def build_jobs_gauge017_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-017` Wave 2) 15-job adaptive deep-dive suite (16 CPU cores)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for L in (3, 4, 5):
            add_if_needed("exp8_b31_gn3d_reg_w2_g17", "exp8_emergent_multiway_gauge", f"g17w2_b31_gn3d_soliton_reg_L{L}", f"b31_gn3d_zero_masswall_L{L}_w2_g17", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b31_gn3d_irreg_w2_g17", "exp8_emergent_multiway_gauge", "g17w2_b31_gn3d_soliton_irreg_L3_L4", "b31_gn3d_zero_masswall_irreg_w2_g17", {"sweep_id": sweep_id, "calibration_passed": True})
        for L in (14, 15, 16):
            add_if_needed("exp8_b31_hex_2sol_w2_g17", "exp8_emergent_multiway_gauge", f"g17w2_b31_hex_braid_2sol_L{L}", f"b31_gn2d_zero_scaffold_hex_braid_L{L}_w2_g17", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b31_hex_3sol_w2_g17", "exp8_emergent_multiway_gauge", "g17w2_b31_hex_braid_3sol_pure_L16", "b31_gn2d_zero_scaffold_3sol_pure_braid_w2_g17", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b33_log_core_L14_w2_g17", "exp8_emergent_multiway_gauge", "g17w2_b33_gn_log_core_ym_L14_highstat", "b33_gn_log_core_ym_L14_highstat_w2_g17", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for spec in exp_gauge017.B32_SU3_HMC_W2_SPECS:
            st = f"b32_dyn_su3_kd_hmc_T4_m{int(round(float(spec['mass']) * 100)):03d}_w2_g17"
            add_if_needed("exp7_b32_su3_hmc_w2_g17", "exp7_kahler_dirac_u1", spec["rule_key"], st, {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True})

    return jobs


def build_jobs_gauge017(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-017` Wave 1) 16-job parallel 3-frontier suite (`B31`, `B32`, `B33`)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for L in (3, 4):
            add_if_needed("exp8_b31_gn3d_reg_g17", "exp8_emergent_multiway_gauge", f"g17_b31_gn3d_soliton_reg_L{L}", f"b31_gn3d_zero_masswall_L{L}_g17", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b31_gn3d_irreg_g17", "exp8_emergent_multiway_gauge", "g17_b31_gn3d_soliton_irreg_L3_L4", "b31_gn3d_zero_masswall_irreg_g17", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b31_gn3d_phase_g17", "exp8_emergent_multiway_gauge", "g17_b31_gn3d_phase_and_Q_scan", "b31_gn3d_phase_diagram_and_multiplet_g17", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b31_pachner_braid_g17", "exp8_emergent_multiway_gauge", "g17_b31_zero_scaffold_2soliton_braid_L14", "b31_gn2d_zero_scaffold_pachner_braid_g17", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b33_log_core_ym_g17", "exp8_emergent_multiway_gauge", "g17_b33_gn_log_core_ym_reg_L10_L12_L14", "b33_gn_log_core_ym_3size_g17", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b33_kxk_stokes_g17", "exp8_emergent_multiway_gauge", "g17_b33_gn_kxk_wilson_stokes_reg_irreg", "b33_gn_kxk_wilson_stokes_g17", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b33_so6_bags_g17", "exp8_emergent_multiway_gauge", "g17_b33_gn_multimode_Q6_Q8_so6_bags", "b33_gn_multimode_so6_bags_g17", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for spec in exp_gauge017.B32_SU3_HMC_SPECS:
            add_if_needed("exp7_b32_su3_hmc_g17", "exp7_kahler_dirac_u1", spec["rule_key"], "b32_dyn_su3_kd_hmc_T4_m025_g17", {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True})

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        add_if_needed("exp4_b32_s3_temp_fss_g17", "exp4_compact_u1_lgt", "g17_b32_s3_lam0_sakharov_fss_V415_T4_6_8", "b32_s3_lam0_pure_sakharov_temporal_fss_g17", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp4_b32_s3_spat_vol_g17", "exp4_compact_u1_lgt", "g17_b32_s3_lam0_sakharov_fss_V650_T5", "b32_s3_lam0_pure_sakharov_spatial_fss_g17", {"target_T": 650, "T_time": 5, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp4_b32_s3_spat_vol_g17", "exp4_compact_u1_lgt", "g17_b32_s3_lam0_sakharov_fss_V940_T6", "b32_s3_lam0_pure_sakharov_spatial_fss_g17", {"target_T": 940, "T_time": 6, "sweep_id": sweep_id, "calibration_passed": True})

    return jobs


def build_jobs_gauge016_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-016` Wave 2) 9-job surgical lockdown suite (all 9 parallel on 16 cores)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        add_if_needed("exp8_b28_irreg_pin_w2_g16", "exp8_emergent_multiway_gauge", "g16_b28_irreg_pinning_and_wz_L12_L14_w2", "b28_gn_irreg_pinning_12seed_and_L12_L14_w2_g16", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b28_ym_q68_w2_g16", "exp8_emergent_multiway_gauge", "g16_b28_two_soliton_and_ym_L12_w2", "b28_gn_ym_L12_highstat_and_Q6_Q8_w2_g16", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        add_if_needed("exp4_b29_s3_gauge_w2_g16", "exp4_compact_u1_lgt", "g16_b29_pure_fermion_S3_u1_su3_resurrection_w2", "b29_S3_lam0_pure_sakharov_u1_su3_resurrection_w2_g16", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp4_b29_dichotomy_w2_g16", "exp4_compact_u1_lgt", "g16_b29_joint_mechanism_audit_L3_w2", "b29_L3_12seed_regge_vs_fermion_dichotomy_w2_g16", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for spec in exp_gauge016.B30_W2_SPECS:
            add_if_needed("exp7_b30_su3_bc_w2_g16", "exp7_kahler_dirac_u1", spec["rule_key"], "b30_su3_banks_casher_T10_highstat_w2_g16", {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True})

    return jobs


def build_jobs_gauge016(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-016`) 3-frontier jobs (16 jobs parallel across 16 CPU cores):
      - B28 (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!): pure M=0 disclination check, intrinsic
        Gauss curvature mass, & self-consistent Gross-Neveu soliton (reg L=10/12, irreg L=10/12,
        phase scan & induced YM free-energy correspondence);
      - B29 (`exp4`, ZERO Hard Caps!): 2D (lam_R, N_f) synergy phase diagrams (L=3, L=4), sub-critical
        4D U(1)+SU(3) gauge rescue, & pure-fermion lam_R=0 smoothing on S^3 & pure-Z_2-torsion RP^3;
      - B30 (`exp7`): cold T=10 3-color SU(3) Banks-Casher chiral symmetry breaking on T^3, S^3,
        RP^3 (untwisted AND flat Z_2-torsion twisted!), & genus-2 Sigma_2 x S^1."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        add_if_needed("exp8_b28_partA_m0_g16", "exp8_emergent_multiway_gauge", "g16_b28_partA_pure_m0_disclination_2d", "b28_pure_m0_disclination_L10_L12_g16", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b28_partB_curv_g16", "exp8_emergent_multiway_gauge", "g16_b28_partB_intrinsic_curv_mass_2d", "b28_intrinsic_curv_mass_L12_L16_g16", {"sweep_id": sweep_id, "calibration_passed": True})
        for L in (10, 12):
            add_if_needed("exp8_b28_partC_gn_reg_g16", "exp8_emergent_multiway_gauge", f"g16_b28_partC_gn_soliton_reg_L{L}", f"b28_gn_soliton_zero_masswall_L{L}_g16", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b28_partC_gn_irreg_g16", "exp8_emergent_multiway_gauge", "g16_b28_partC_gn_soliton_irreg_L10_L12", "b28_gn_soliton_irregular_L10_L12_g16", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b28_partC_gn_ym_g16", "exp8_emergent_multiway_gauge", "g16_b28_partC_gn_phase_and_induced_ym", "b28_gn_phase_and_induced_ym_L10_g16", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        for L in (3, 4):
            add_if_needed("exp4_b29_joint_grid_g16", "exp4_compact_u1_lgt", f"g16_b29_joint_regge_nf_grid_L{L}", f"L{L}_joint_regge_kd_phase_diagram_zerocap_g16", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp4_b29_synergy_gauge_g16", "exp4_compact_u1_lgt", "g16_b29_synergy_u1_su3_gauge_test_L3_L4", "L3_L4_subcritical_regge_fermion_gauge_rescue_g16", {"sweep_id": sweep_id, "calibration_passed": True})
        for topo in ("S3", "RP3"):
            add_if_needed("exp4_b29_nontorus_kd_g16", "exp4_compact_u1_lgt", f"g16_b29_pure_fermion_smoothing_{topo}", f"b29_nontorus_lam0_zerocap_8seed_{topo}_g16", {"topo": topo, "sweep_id": sweep_id, "calibration_passed": True})

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for spec in exp_gauge016.B30_SPECS:
            add_if_needed("exp7_b30_su3_bc_g16", "exp7_kahler_dirac_u1", spec["rule_key"], "b30_su3_banks_casher_T10_m015_g16", {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True})

    return jobs


def build_jobs_gauge015_wave2b(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-015` Wave 2B) 5-job surgical closure (n_pos fix + Z_3 hotlock + Sigma_2 T=8)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        add_if_needed("exp7_b26_regge_u1_hmc_w2b_g15", "exp7_kahler_dirac_u1", "g15_b26_regge_healed_dyn_u1_hmc_w2b", "L3_L4_T4_capfree_regge_dyn_u1_hmc_w2b_g15", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp7_b26_regge_su2_hmc_w2b_g15", "exp7_kahler_dirac_u1", "g15_b26_regge_healed_dyn_su2_hmc_w2b", "L3_L4_T4_capfree_regge_dyn_su2_hmc_w2b_g15", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp6_su2_vs_u1_lgt" in selected_exps and cal_pass.get("exp6_su2_vs_u1_lgt", False):
        for topo in ("S3", "RP3"):
            add_if_needed("exp6_b27_su3_af_hotlock_w2b_g15", "exp6_su2_vs_u1_lgt", f"g15_b27_su3_af_z3_{topo}_w2b", "b27_nontorus_su3_af_T4to10_z3_hotlock_w2b_g15", {"topo": topo, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp6_b27_su3_t8_sigma2_w2b_g15", "exp6_su2_vs_u1_lgt", "g15_b27_su3_T8_Sigma2_b368_w2b", "b27_sigma2_su3_T8_resolved_w2b_g15", {"sweep_id": sweep_id, "calibration_passed": True})

    return jobs


def build_jobs_gauge015_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-015` Wave 2) 14-job airtight lockdown suite (all 14 parallel on 16 cores)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for spec in exp_gauge015.B25_BRAID_W2_SPECS:
            add_if_needed("exp8_b25_braid_w2_g15", "exp8_emergent_multiway_gauge", spec["rule_key"], "b25_pure_braid_monodromy_w2_g15", {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True})
        for L in (10, 14):
            add_if_needed("exp8_b25_ym_2d_w2_g15", "exp8_emergent_multiway_gauge", f"g15_b25_induced_ym_2d_L{L}_w2", "b25_induced_ym_fixed_d0_highstat_w2_g15", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        add_if_needed("exp4_b26_lam0_L3_w2_g15", "exp4_compact_u1_lgt", "g15_b26_unquenched_kd_lam0_L3_12seed_w2", "L3_unquenched_kd_lam0_zerocap_12seed_w2_g15", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp4_b26_lam0_L4_w2_g15", "exp4_compact_u1_lgt", "g15_b26_unquenched_kd_lam0_L4_8seed_w2", "L4_unquenched_kd_lam0_zerocap_8seed_w2_g15", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp4_b26_fermion_gauge_w2_g15", "exp4_compact_u1_lgt", "g15_b26_fermion_smoothed_gauge_w2", "L3_L4_pure_fermion_smoothed_u1_su3_w2_g15", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        add_if_needed("exp7_b26_regge_u1_hmc_w2_g15", "exp7_kahler_dirac_u1", "g15_b26_regge_healed_dyn_u1_hmc_w2", "L3_L4_T4_capfree_regge_dyn_u1_hmc_w2_g15", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp7_b26_regge_su2_hmc_w2_g15", "exp7_kahler_dirac_u1", "g15_b26_regge_healed_dyn_su2_hmc_w2", "L3_L4_T4_capfree_regge_dyn_su2_hmc_w2_g15", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp6_su2_vs_u1_lgt" in selected_exps and cal_pass.get("exp6_su2_vs_u1_lgt", False):
        for spec in exp_gauge015.B27_AF_TOPOS:
            add_if_needed("exp6_b27_su3_af_w2_g15", "exp6_su2_vs_u1_lgt", f"{spec['rule_key']}_w2", "b27_nontorus_su3_af_T4to10_z3_w2_g15", {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp6_b27_su3_t8_all3_w2_g15", "exp6_su2_vs_u1_lgt", "g15_b27_su3_T8_string_tension_all3_w2", "b27_nontorus_su3_T8_matched_coulomb_w2_g15", {"sweep_id": sweep_id, "calibration_passed": True})

    return jobs


def build_jobs_gauge015(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-015`) 3-frontier jobs (18 jobs on 16 CPU cores):
      - B25 (`exp8`, Zero Dials): 3 2D adiabatic & Pachner defect braiding + pure-braid monodromy (L=16, 20),
        2 2D induced YM spectral-action & KxK Wilson loops (L=10, 14), 1 3D T^3 emergent YM loops (L=4, 5).
      - B26 (`exp4`+`exp7`, ZERO Caps): 3 exact unquenched KD RJ-MCMC Sakharov smoothing (L=3, chiral-m+Regge, L=4),
        1 pure fermion-smoothed U(1)/SU(3) test, 2 live cap-free Regge dynamical U(1) & SU(2) HMC (L=3, 4).
      - B27 (`exp6`): 3 non-torus 4-scale SU(3) AF + Z_3 (S^3, RP^3, Sigma_2xS^1) + 3 cold-T=8 string tension."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for spec in exp_gauge015.B25_BRAID_SPECS:
            add_if_needed("exp8_b25_braid_g15", "exp8_emergent_multiway_gauge", spec["rule_key"], "b25_nonabelian_defect_braiding_purebraid_g15", {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True})
        for L in (10, 14):
            add_if_needed("exp8_b25_ym_2d_g15", "exp8_emergent_multiway_gauge", f"g15_b25_induced_ym_spectral_2d_L{L}", "b25_induced_ym_spectral_and_wilson_2d_g15", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b25_ym_3d_g15", "exp8_emergent_multiway_gauge", "g15_b25_emergent_ym_loops_3d_T3_L4_L5", "b25_induced_ym_wilson_3d_L4_L5_g15", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        add_if_needed("exp4_b26_lam0_L3_g15", "exp4_compact_u1_lgt", "g15_b26_unquenched_kd_smoothing_lam0_L3", "L3_unquenched_kd_lam0_zerocap_6seed_g15", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp4_b26_mass_regge_L3_g15", "exp4_compact_u1_lgt", "g15_b26_unquenched_kd_mass_and_regge_L3", "L3_unquenched_kd_chiral_mass_and_regge_synergy_g15", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp4_b26_lam0_L4_g15", "exp4_compact_u1_lgt", "g15_b26_unquenched_kd_smoothing_lam0_L4", "L4_unquenched_kd_lam0_zerocap_4seed_g15", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp4_b26_fermion_gauge_g15", "exp4_compact_u1_lgt", "g15_b26_fermion_smoothed_u1_photon_test", "L3_L4_pure_fermion_smoothed_u1_su3_zerocap_g15", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        add_if_needed("exp7_b26_regge_u1_hmc_g15", "exp7_kahler_dirac_u1", "g15_b26_regge_healed_dyn_u1_hmc_L3_L4", "L3_L4_T4_capfree_regge_dyn_u1_hmc_g15", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp7_b26_regge_su2_hmc_g15", "exp7_kahler_dirac_u1", "g15_b26_regge_healed_dyn_su2_hmc_L3_L4", "L3_L4_T4_capfree_regge_dyn_su2_hmc_g15", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp6_su2_vs_u1_lgt" in selected_exps and cal_pass.get("exp6_su2_vs_u1_lgt", False):
        for spec in exp_gauge015.B27_AF_TOPOS:
            add_if_needed("exp6_b27_su3_af_g15", "exp6_su2_vs_u1_lgt", spec["rule_key"], "b27_nontorus_su3_af_T4to10_z3_g15", {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True})
        for spec in exp_gauge015.B27_T8_TOPOS:
            add_if_needed("exp6_b27_su3_t8_g15", "exp6_su2_vs_u1_lgt", spec["rule_key"], "b27_nontorus_su3_T8_string_tension_g15", {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True})

    return jobs


def build_jobs_gauge014_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-014` Wave 2) 14-job lockdown suite (all 14 run in parallel on 16 CPU cores):
      - Wave 2A (`B22`): 4-stage cap-free 4D Regge closure (all 3 sizes) + fine-beta 3-size U(1) resurrection.
      - Wave 2B (`B23`, Zero Dials): fixed 2D L=10,14,18 localized SO(4) WZ (+ uniform-mass null), balanced 3+3
        Two-Defect SO(3)_A x SO(3)_B local gauge independence, and 3rd 3D scale (L=6) localized WZ.
      - Wave 2C (`B24`): fixed non-torus SU(2) AF+Cup (RP^3, Sigma_2 x S^1, S^3) + pre-thermalized live U(1) & SU(2) HMC."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        add_if_needed("exp4_b22_4stage_all3_w2_g14", "exp4_compact_u1_lgt", "g14_b22_4stage_anneal_all3_w2", "b22_4stage_regge_all3_zerocap_w2_g14", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp4_b22_resurrect_u1_fine_w2_g14", "exp4_compact_u1_lgt", "g14_b22_regge_resurrect_u1_fine_w2", "L3_4_5_T4_5_6_4stage_regge_finebeta_w2_g14", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for L in (10, 14, 18):
            add_if_needed("exp8_b23_local_wz_2d_w2_g14", "exp8_emergent_multiway_gauge", f"g14_b23_local_wz_2d_L{L}_w2", "b23_localized_wz_so4_2d_3size_w2_g14", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b23_two_defect_w2_g14", "exp8_emergent_multiway_gauge", "g14_b23_two_defect_local_gauge_2d_w2", "b23_two_defect_balanced_3p3_w2_g14", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b23_local_wz_3d_L6_w2_g14", "exp8_emergent_multiway_gauge", "g14_b23_local_wz_3d_T3_L6_w2", "b23_localized_wz_so4_3d_L6_w2_g14", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp6_su2_vs_u1_lgt" in selected_exps and cal_pass.get("exp6_su2_vs_u1_lgt", False):
        for spec in exp_gauge014.B24_SU2_TOPOS:
            add_if_needed("exp6_b24_su2_af_cup_w2_g14", "exp6_su2_vs_u1_lgt", f"g14_b24_su2_af_cup_{spec['topo']}_w2", "b24_non_torus_su2_af_T4to10_and_cup_w2_g14", {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True})

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for topo in ("RP3", "Sigma2_x_S1"):
            add_if_needed("exp7_b24_dyn_u1_hmc_w2_g14", "exp7_kahler_dirac_u1", f"g14_b24_dyn_u1_hmc_{topo}_w2", "b24_non_torus_dyn_u1_hmc_pretherm_w2_g14", {"topo": topo, "sweep_id": sweep_id, "calibration_passed": True})
            add_if_needed("exp7_b24_dyn_su2_hmc_w2_g14", "exp7_kahler_dirac_u1", f"g14_b24_dyn_su2_hmc_{topo}_w2", "b24_non_torus_dyn_su2_hmc_pretherm_w2_g14", {"topo": topo, "sweep_id": sweep_id, "calibration_passed": True})

    return jobs


def build_jobs_gauge014(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-014`) 3-frontier jobs (18 jobs on 16 CPU cores):
      - B22 (`exp4`+`exp6`): 3 cap-free 3-stage Regge annealing (L=3,4,5) + 1 3-size U(1) photon resurrection + 1 3-size SU(3) confinement restoration.
      - B23 (`exp8`, Zero Dials): 3 2D localized SO(4) WZ (L=10,14,18) + 1 Two-Defect Local Gauge Block-Diagonality + 1 3D T^3 localized WZ.
      - B24 (`exp3`+`exp6`+`exp7`): 1 RP^3 3-scale Z_2-torsion AB + 3 non-torus SU(2) AF & Cup (RP^3, Sigma_2xS^1, S^3) + 4 live dynamical U(1)/SU(2) HMC."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        for L in (3, 4, 5):
            add_if_needed("exp4_b22_3stage_anneal_g14", "exp4_compact_u1_lgt", f"g14_b22_3stage_anneal_L{L}", "b22_3stage_regge_zerocap_3size_g14", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp4_b22_resurrect_u1_g14", "exp4_compact_u1_lgt", "g14_b22_regge_resurrect_u1_3size", "L3_4_5_T4_5_6_3stage_regge_u1_g14", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp6_su2_vs_u1_lgt" in selected_exps and cal_pass.get("exp6_su2_vs_u1_lgt", False):
        add_if_needed("exp6_b22_restore_su3_g14", "exp6_su2_vs_u1_lgt", "g14_b22_regge_restore_su3_3size", "L3_4_5_T6_regge_su3_confinement_restore_g14", {"sweep_id": sweep_id, "calibration_passed": True})
        for spec in exp_gauge014.B24_SU2_TOPOS:
            add_if_needed("exp6_b24_su2_af_cup_g14", "exp6_su2_vs_u1_lgt", f"g14_b24_su2_af_cup_{spec['topo']}", "b24_non_torus_su2_af_T4to10_and_cup_g14", {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True})

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for L in (10, 14, 18):
            add_if_needed("exp8_b23_local_wz_2d_g14", "exp8_emergent_multiway_gauge", f"g14_b23_local_wz_2d_L{L}", "b23_localized_wz_so4_2d_3size_g14", {"L": L, "sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b23_two_defect_g14", "exp8_emergent_multiway_gauge", "g14_b23_two_defect_local_gauge_2d", "b23_two_defect_block_diag_L12_16_20_g14", {"sweep_id": sweep_id, "calibration_passed": True})
        add_if_needed("exp8_b23_local_wz_3d_g14", "exp8_emergent_multiway_gauge", "g14_b23_local_wz_3d_T3_L4_L5", "b23_localized_wz_so4_3d_L4_L5_g14", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp3_topological_charges_green" in selected_exps and cal_pass.get("exp3_topological_charges_green", False):
        add_if_needed("exp3_b24_rp3_ab_g14", "exp3_topological_charges_green", "g14_b24_rp3_z2_torsion_ab_3size", "b24_rp3_flat_z2_ab_3size_g14", {"sweep_id": sweep_id, "calibration_passed": True})

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for topo in ("RP3", "Sigma2_x_S1"):
            add_if_needed("exp7_b24_dyn_u1_hmc_g14", "exp7_kahler_dirac_u1", f"g14_b24_dyn_u1_hmc_{topo}", "b24_non_torus_dyn_u1_hmc_g14", {"topo": topo, "sweep_id": sweep_id, "calibration_passed": True})
            add_if_needed("exp7_b24_dyn_su2_hmc_g14", "exp7_kahler_dirac_u1", f"g14_b24_dyn_su2_hmc_{topo}", "b24_non_torus_dyn_su2_hmc_g14", {"topo": topo, "sweep_id": sweep_id, "calibration_passed": True})

    return jobs


def build_jobs_gauge013_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-013` Wave 2) adaptive lockdown jobs (11 jobs on 16 CPU cores):
      - Wave 2A (`B22`, exp4): 3 cap-free 2-stage annealed 4D Regge smoothing jobs (L=3,4,5) +
        1 crown-jewel 3-size photon resurrection job starting from lam_R=0 Imry-Ma-dead rough equilibria!
      - Wave 2B (`B14`, exp4): 3 fine-beta peak-bracketed live 4D U(1)+CochainCup jobs (S^3, RP^3, Sigma_2 x S^1).
      - Wave 2C (`B20`, exp8): 2 macroscopic KxK Wilczek-Zee SO(3)/SO(5) area-scaling jobs + 2 fixed directed cyc4 Berry jobs."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        for L in exp_gauge013.B22_SMOOTH_LS:
            add_if_needed(
                "exp4_b22_anneal_w2_g13", "exp4_compact_u1_lgt", f"g13_b22_4d_regge_anneal_L{L}", "b22_4d_regge_anneal_zerocap_w2_g13",
                {"L": L, "sweep_id": sweep_id, "calibration_passed": True},
            )
        add_if_needed(
            "exp4_b22_resurrect_w2_g13", "exp4_compact_u1_lgt", "g13_b22_regge_resurrect_photon_3size", "L3_4_5_T4_5_6_regge_resurrect_u1_w2_g13",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )
        for spec in exp_gauge013.B14_TOPOS:
            add_if_needed(
                "exp4_b14_u1_cup_w2_g13", "exp4_compact_u1_lgt", f"g13_b14_u1_cup_{spec['topo']}_w2", "b14_non_torus_u1_and_cup_finebeta_w2_g13",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for fam in ("T3_SO3", "Sigma2_SO5"):
            add_if_needed(
                "exp8_b20_h1_wz_macro_w2_g13", "exp8_emergent_multiway_gauge", f"g13_b20_h1_wz_macro_{fam}_w2", "b20_h1_wz_macro_area_scaling_w2_g13",
                {"topo_family": fam, "sweep_id": sweep_id, "calibration_passed": True},
            )
        for spec in exp_gauge013.B20_DIR_SPECS:
            add_if_needed(
                "exp8_b20_dir_berry_w2_g13", "exp8_emergent_multiway_gauge", f"{spec['rule_key']}_w2", "b20_dir_cyc4_u1_berry_null20_w2_g13",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge013(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-013`) 3-frontier jobs (16 jobs on 16 CPU cores):
      - B20 (`exp8`, Zero Dials): 4 H^1 photon-bundle Wilczek-Zee SO(3)/SO(5) + 2 directed cyc4 U(1) Berry jobs.
      - B22 (`exp4`): 3 cap-free 4D Regge self-smoothing (L=3,4,5) + 1 crown-jewel 3-size live U(1) photon FSS job.
      - B14 (`exp3`+`exp4`): 3 non-torus Hodge-1/torsion (S^3, RP^3, Sigma_2 x S^1) + 3 live 4D U(1)+Cup jobs."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for spec in exp_gauge013.B20_H1_SPECS:
            add_if_needed(
                "exp8_b20_h1_wz_g13", "exp8_emergent_multiway_gauge", spec["rule_key"], "b20_h1_photon_bundle_wilczek_zee_g13",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )
        for spec in exp_gauge013.B20_DIR_SPECS:
            add_if_needed(
                "exp8_b20_dir_berry_g13", "exp8_emergent_multiway_gauge", spec["rule_key"], "b20_dir_cyc4_u1_berry_null20_g13",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        for L in exp_gauge013.B22_SMOOTH_LS:
            add_if_needed(
                "exp4_b22_smooth_g13", "exp4_compact_u1_lgt", f"g13_b22_4d_regge_smooth_L{L}", "b22_4d_regge_zerocap_3size_g13",
                {"L": L, "sweep_id": sweep_id, "calibration_passed": True},
            )
        add_if_needed(
            "exp4_b22_photon_g13", "exp4_compact_u1_lgt", "g13_b22_regge_healed_u1_photon_3size", "L3_4_5_T4_5_6_regge_healed_u1_fss_g13",
            {"sweep_id": sweep_id, "calibration_passed": True},
        )
        for spec in exp_gauge013.B14_TOPOS:
            add_if_needed(
                "exp4_b14_u1_cup_g13", "exp4_compact_u1_lgt", f"g13_b14_u1_cup_{spec['topo']}", "b14_non_torus_u1_and_cup_g13",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp3_topological_charges_green" in selected_exps and cal_pass.get("exp3_topological_charges_green", False):
        for spec in exp_gauge013.B14_TOPOS:
            add_if_needed(
                "exp3_b14_hodge_g13", "exp3_topological_charges_green", f"g13_b14_hodge_{spec['topo']}", "b14_non_torus_3mfd_hodge1_null5_g13",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge012_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-012` Wave 2) adaptive stress-tests (12 jobs on 16 CPU cores):
      - Wave 2A (`B10`, exp7): 6 dynamical SU(2) Kahler-Dirac HMC runs (fixed 3-seed rewired null,
        4 modes at L3,T4,m=0.25 + T=6 & m=0.15 stress-tests on local_strict).
      - Wave 2B (`B11`, exp4): 4 L=5,T=4 3rd-size FSS CochainCup Q_top runs (closing Breakthrough #7!).
      - Wave 2C (`B04`, exp4): 2 rough L=4 contrast runs (pure U(1) up to beta=2.50 vs local Regge curvature)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for spec in exp_gauge012.B10_W2_SPECS:
            add_if_needed(
                "exp7_b10_su2_hmc_w2_g12", "exp7_kahler_dirac_u1", spec["rule_key"], spec["scale_tag"],
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        for mode in exp_gauge012.B11_MODES:
            add_if_needed(
                "exp4_b11_l5_w2_g12", "exp4_compact_u1_lgt", f"g12w2_b11_qtop_L5_{mode}", "L5_T4_cup_chi_top_u1_vs_su2_w2_g12",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )
        for spec in exp_gauge012.B04_W2_SPECS:
            add_if_needed(
                "exp4_b04_regge_w2_g12", "exp4_compact_u1_lgt", spec["rule_key"], "coupled_u1_vs_regge_L4_rough_w2_g12",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge012(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-012`) 4-frontier jobs (18 jobs on 16 CPU cores):
      - B10 (`exp7`): 4 dynamical unquenched SU(2) Kahler-Dirac HMC runs + 3-seed rewired nulls.
      - B04 (`exp4`): 6 coupled U(1)+Pachner RJ-MCMC backreaction runs (L=3,4,5 x smooth/rough, ZERO caps).
      - B11 (`exp4`): 4 exact CochainCup topological charge Q_top & chi_top (U(1) vs SU(2)) runs.
      - B21 (`exp6`): 4 cold-T=8 resolved 3-size SU(3) vs U(1) Polyakov string-tension runs."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for mode in exp_gauge012.B10_MODES:
            add_if_needed(
                "exp7_b10_su2_hmc_g12", "exp7_kahler_dirac_u1", f"g12_b10_su2_hmc_{mode}", "L3_T4_m25_su2_dynamical_HMC_null3_g12",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        for spec in exp_gauge012.B04_SPECS:
            add_if_needed(
                "exp4_b04_backreact_g12", "exp4_compact_u1_lgt", spec["rule_key"], "coupled_u1_pachner_rjmcmc_zerocap_g12",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )
        for mode in exp_gauge012.B11_MODES:
            add_if_needed(
                "exp4_b11_qtop_g12", "exp4_compact_u1_lgt", f"g12_b11_qtop_{mode}", "L3_L4_T4_cup_chi_top_u1_vs_su2_g12",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp6_su2_vs_u1_lgt" in selected_exps and cal_pass.get("exp6_su2_vs_u1_lgt", False):
        for mode in exp_gauge011.B09_MODES:
            add_if_needed(
                "exp6_b21_su3_t8_g12", "exp6_su2_vs_u1_lgt", f"g12_b21_su3_T8_sig_{mode}", "L3_4_5_T8_su3_vs_u1_string_tension_g12",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge011_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-011` Wave 2) adaptive stress-tests:
      - Wave 2A (`B09`, exp6): 4 high-stat SU(3)-vs-U(1) 3-size FSS runs (resolved beta=3.80 sigma_12!).
      - Wave 2B (`B08`, exp4): 5 exact single-site self-energy-normalized alpha_eff(r; beta) runs.
      - Wave 2C (`B02`, exp8): 5 full group-word BFS-closure U(1) eigenphase circle-filling runs."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp6_su2_vs_u1_lgt" in selected_exps and cal_pass.get("exp6_su2_vs_u1_lgt", False):
        for mode in exp_gauge011.B09_MODES:
            add_if_needed(
                "exp6_b09_fss_w2_g11", "exp6_su2_vs_u1_lgt", f"g11_w2_b09_su3_fss_{mode}", "L3_4_5_T6_su3_vs_u1_highstat_w2_g11",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        for mode in exp_gauge011.B08_MODES:
            add_if_needed(
                "exp4_b08_selfnorm_g11", "exp4_compact_u1_lgt", f"g11_w2_b08_selfnorm_{mode}", "L6_T6_alpha_eff_selfnorm_null5_w2_g11",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for spec in exp_gauge011.B02_W2_SPECS:
            add_if_needed(
                "exp8_b02_w2_g11", "exp8_emergent_multiway_gauge", spec["rule_key"], "b02_u1_eigenphase_fullclosure_w2_g11",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge011(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-011`) Wave 1 Three-Frontier jobs (B19+B02, B08, B09):
      - Frontier 1A (`B19`, exp8): 6 irregular 2D/3D manifold pure-emergence runs (zero dials!).
      - Frontier 1B (`B02`, exp8): 5 unitary permutation eigenphase U(1) circle-filling runs.
      - Frontier 2 (`B08`, exp4): 5 real-space alpha_eff(r; beta) & Z_3^Coul disorder runs.
      - Frontier 3 (`B09`, exp6): 4 SU(3) asymptotic-freedom T-scaling + 4 fixed-T=6 3-size FSS runs."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for spec in exp_gauge011.B19_SPECS:
            add_if_needed(
                "exp8_b19_g11", "exp8_emergent_multiway_gauge", spec["rule_key"], "b19_irregular_manifold_null20_g11",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )
        for spec in exp_gauge011.B02_SPECS:
            add_if_needed(
                "exp8_b02_g11", "exp8_emergent_multiway_gauge", spec["rule_key"], "b02_u1_eigenphase_loop_filling_g11",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp4_compact_u1_lgt" in selected_exps and cal_pass.get("exp4_compact_u1_lgt", False):
        for mode in exp_gauge011.B08_MODES:
            add_if_needed(
                "exp4_b08_g11", "exp4_compact_u1_lgt", f"g11_b08_alpha_eff_{mode}", "L6_T6_alpha_eff_running_null5_g11",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp6_su2_vs_u1_lgt" in selected_exps and cal_pass.get("exp6_su2_vs_u1_lgt", False):
        for mode in exp_gauge011.B09_MODES:
            add_if_needed(
                "exp6_b09_tscale_g11", "exp6_su2_vs_u1_lgt", f"g11_b09_su3_tscale_{mode}", "L4_T4_6_8_10_su3_asymptotic_freedom_g11",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )
            add_if_needed(
                "exp6_b09_fss_g11", "exp6_su2_vs_u1_lgt", f"g11_b09_su3_fss_{mode}", "L3_4_5_T6_su3_vs_u1_fss_null5_g11",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge010_wave2(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-010` Wave 2) adaptive stress-test & B07 backlog jobs:
      - Wave 2A (`B07`, exp7): 5 live time-evolving 4D Pachner spacetime dynamical QED HMC runs
        (L=3 T=4 at flip=0.08/0.18/0.30, L=3 T=6 flip=0.16, L=4 T=4 flip=0.14).
      - Wave 2B (`B01` Closure, exp8): 5 multi-scale blind-BFS + contiguous overlapping Wilson-loop
        non-Abelian composition runs (2D T^2 6^2..20^2 + 3D T^3 4^3..8^3 ball_size=12).
      - Wave 2C (`B12` Resolution, exp3): 4 template-free spectral photon mass + L_vol Ewald checks."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for L, T, fl in ((3, 4, 0.08), (3, 4, 0.18), (3, 4, 0.30), (3, 6, 0.16), (4, 4, 0.14)):
            ftag = f"flip{int(round(fl * 100)):02d}"
            add_if_needed(
                "exp7_dyn4d_hmc_g10", "exp7_kahler_dirac_u1", f"g10_b07_dyn4d_hmc_{ftag}", f"L{L}_T{T}_{ftag}_dyn4d_HMC_g10",
                {"L": L, "T": T, "step_flip_frac": fl, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for spec in exp_gauge010.EXP8D_W2_SPECS:
            add_if_needed(
                "exp8d_w2_wilson_g10", "exp8_emergent_multiway_gauge", spec["rule_key"], "blind_bfs_plus_wilson_loop_null20_w2_g10",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp3_topological_charges_green" in selected_exps and cal_pass.get("exp3_topological_charges_green", False):
        for mode in exp_gauge010.G10_EWALD_L24_SPECS:
            add_if_needed(
                "exp3_w2_specmass_g10", "exp3_topological_charges_green", f"g10_w2_specmass_{mode}", "closed_T3_spectral_mass_and_Lvol_g10",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge010(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-010`) Wave 1 Four-Frontier jobs (B05, B06, B12, B01):
      - Frontier 1 (`B05`, exp7): Multi-volume ((L=3,T=6) & (L=4,T=4), m=0.20) + light-mass (m=0.12 & m=0.08 at L=3,T=4)
        dynamical 4D QED HMC across local_strict, pachner_2rule, and unreg_control (12 jobs).
      - Frontier 2 (`B06`, exp7): Cold-T=10 Banks-Casher Dirac low modes + m=0.015 chiral contrast across 4 modes (4 jobs).
      - Frontier 3 (`B12`, exp3): Adaptive L_eff=24 Ewald 3D zero-mass photon across 4 modes (4 jobs).
      - Frontier 4 (`B01`, exp8): 100% blind BFS-ball multi-scale manifold-selective spatial-loop holonomy (8 jobs)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        # B05: Multi-volume FSS (L=3,T=6 & L=4,T=4 at m=0.20) + Chiral-limit mass scan (m=0.12 & m=0.08 at L=3,T=4)
        hmc_modes = ("local_strict_ke8_zv16_T3", "pachner_2rule_ergodic_T3", "pachner_unreg_control_T3")
        for L, T, mass in ((3, 6, 0.20), (4, 4, 0.20), (3, 4, 0.12), (3, 4, 0.08)):
            m_tag = f"m{int(round(mass * 100)):02d}"
            for mode in hmc_modes:
                add_if_needed(
                    "exp7_hmc_fss_g10", "exp7_kahler_dirac_u1", f"g10_hmc_qed_{mode}", f"L{L}_T{T}_{m_tag}_HMC_Nf1_g10",
                    {"mode": mode, "L": L, "T": T, "mass": mass, "sweep_id": sweep_id, "calibration_passed": True},
                )
        # B06: Cold-T=10 Banks-Casher low-mode Dirac spectrum + m=0.015 chiral contrast
        for mode in ("local_strict_ke8_zv16_T3", "pachner_2rule_ergodic_T3", "pachner_grow20_degreg_T3", "pachner_unreg_control_T3"):
            add_if_needed(
                "exp7_cold_bc_g10", "exp7_kahler_dirac_u1", f"g10_banks_casher_T10_{mode}", "L3_T10_banks_casher_m015_g10",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp3_topological_charges_green" in selected_exps and cal_pass.get("exp3_topological_charges_green", False):
        for mode in exp_gauge010.G10_EWALD_L24_SPECS:
            add_if_needed(
                "exp3_ewald24_g10", "exp3_topological_charges_green", f"g10_ewald24_{mode}", "closed_T3_ewald_matchedL_4scale_null5_g10",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for spec in exp_gauge010.EXP8D_G10_SPECS:
            add_if_needed(
                "exp8d_man_g10", "exp8_emergent_multiway_gauge", spec["rule_key"], "blind_bfs_multiscale_null16_g10",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def build_jobs_gauge009(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-009`) Three-Frontier jobs:
      - Frontier 1 (`exp8`): 9 spatial-loop multiway holonomy composition rules (zero hand-painted dials!)
      - Frontier 2 (`exp3`): 5 closed-T^3 Ewald 3D torus Green's function + harmonic H^1 targets (V<=5866)
      - Frontier 3A (`exp7`): 4 closed-T^3 true dynamical unquenched N_f^{KD}=1 4D QED HMC runs
      - Frontier 3B (`exp7`): 4 closed-T^3 cold-confining T=10 SU(2)-vs-U(1) chiral contrast runs."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps and cal_pass.get("exp8_emergent_multiway_gauge", False):
        for spec in exp_gauge009.EXP8D_LOOP_SPECS:
            add_if_needed(
                "exp8d_loop_g9", "exp8_emergent_multiway_gauge", spec["rule_key"], "spatial_loop_T2_and_grid_g9",
                {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp3_topological_charges_green" in selected_exps and cal_pass.get("exp3_topological_charges_green", False):
        for mode in exp_gauge009.G9_EWALD_SPECS:
            add_if_needed(
                "exp3_ewald_g9", "exp3_topological_charges_green", f"g9_ewald_{mode}", "closed_T3_ewald_4scale_null5_g9",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for mode in ("local_strict_ke8_zv16_T3", "pachner_2rule_ergodic_T3", "pachner_grow20_degreg_T3", "pachner_unreg_control_T3"):
            add_if_needed(
                "exp7_hmc_qed_g9", "exp7_kahler_dirac_u1", f"g9_hmc_qed_{mode}", "L3_T4_dynamical_HMC_Nf1_v3_g9",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )
            add_if_needed(
                "exp7_cold_t10_su2_g9", "exp7_kahler_dirac_u1", f"g9_cold_T10_su2_kd_{mode}", "L3_T10_cold_su2_vs_u1_v2_g9",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    return jobs


def _parse_hg_rules_from_catalog(rule_entry: dict[str, Any]) -> Any:
    """Parse 1-rule or multi-rule catalog entry into hgevolve-compatible rule tuples."""
    rs = rule_entry.get("rule_setreplace")
    if isinstance(rs, list) and len(rs) >= 2:
        out = []
        for s in rs:
            lhs_p, rhs_p = cm.parse_rule_int(s)
            out.append(([[f"v{a}" for a in e] for e in lhs_p], [[f"v{a}" for a in e] for e in rhs_p]))
        return out
    return ([[f"v{a}" for a in e] for e in rule_entry["lhs"]], [[f"v{a}" for a in e] for e in rule_entry["rhs"]])


def build_jobs_gauge008(
    selected_exps: list[str],
    catalog: dict[str, dict[str, Any]],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-008` Pure-Emergence Multiway Gauge + Final Milestone Closure) jobs:
      - Frontier A (`exp8`): 19 un-truncated multiway rules (15 catalog + 4 reversible closed-manifold/twist)
      - Frontier B (`exp6`): Fixed T=10 high-stat coexistence 3-size FSS (Milestone #4 closure, 4 modes)
      - Frontier C (`exp7`): Verified SU(2)-vs-U(1) 4D Kahler-Dirac + exact N_f=1,2 reweighting (4 modes)
      - Frontier D (`exp3`): Fixed-null (nswap<=150k) closed-T^3 Hodge-1 + 3D 1/r Coulomb up to V~5800 (4 modes)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp8_emergent_multiway_gauge" in selected_exps:
        if not cal_pass.get("exp8_emergent_multiway_gauge", False):
            print("  [WARN] exp8 calibrations FAILED; skipping Frontier A.", flush=True)
        else:
            for spec in exp_gauge008.EXP8_SYNTHETIC_SPECS:
                add_if_needed(
                    "exp8_emergent_g8", "exp8_emergent_multiway_gauge", spec["rule_key"], "untruncated_mw_8abc_g8",
                    {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
                )
            for nm in exp_gauge008.EXP8_CATALOG_NAMES:
                if nm not in catalog:
                    continue
                r = catalog[nm]
                spec = {
                    "rule_key": r["rule_key"],
                    "name": r["name"],
                    "signature": r["signature"],
                    "hg_rules": _parse_hg_rules_from_catalog(r),
                    "init": r["init_condition"],
                }
                add_if_needed(
                    "exp8_emergent_g8", "exp8_emergent_multiway_gauge", r["rule_key"], "untruncated_mw_8abc_g8",
                    {"spec": spec, "sweep_id": sweep_id, "calibration_passed": True},
                )

    if "exp6_su2_vs_u1_lgt" in selected_exps and cal_pass.get("exp6_su2_vs_u1_lgt", False):
        for mode in g7_modes_g8():
            add_if_needed(
                "exp6_m4_t10_g8", "exp6_su2_vs_u1_lgt", f"g8_m4_T10_{mode}", "closed_T3_fixed_T10_3size_coex_g8",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for mode in ("pachner_grow20_degreg_T3", "pachner_2rule_ergodic_T3", "local_strict_ke8_zv16_T3", "pachner_unreg_control_T3"):
            add_if_needed(
                "exp7_su2_rw_g8", "exp7_kahler_dirac_u1", f"g8_kd_su2_rw_{mode}", "L3_T4_T6_su2_contrast_and_Nf2_reweight_g8",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp3_topological_charges_green" in selected_exps:
        for mode in exp_gauge008.G8_HODGE_FIXEDNULL_SPECS:
            add_if_needed(
                "exp3_fixednull_m2_g8", "exp3_topological_charges_green", f"g8_hodge_fixednull_{mode}", "closed_T3_V5800_fixednull5_g8",
                {"mode": mode, "sweep_id": sweep_id},
            )

    return jobs


def g7_modes_g8() -> tuple[str, ...]:
    return tuple(exp_gauge007.G7_M4_MODES.keys())


def build_jobs_gauge007(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-007` Wave 2 Adaptive Stress-Test) jobs:
      - Wave 2A (`exp6`): Self-energy-normalized Polyakov T=4..12 + fixed-T=8 3-size FSS (4 modes)
      - Wave 2B (`exp7`): 3-volume 4D Kahler-Dirac FSS + SU(2) doublet chiral contrast (4 modes)
      - Wave 2C (`exp3`): High-volume L<=16 (V~4,100-4,600) closed-T^3 1/r Coulomb & Hodge-1 (4 modes)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp6_su2_vs_u1_lgt" in selected_exps and cal_pass.get("exp6_su2_vs_u1_lgt", False):
        for mode in exp_gauge007.G7_M4_MODES:
            add_if_needed(
                "exp6_wave2_m4_g7", "exp6_su2_vs_u1_lgt", f"g7_m4_{mode}", "closed_T3_T4to12_and_T8_3size_g7",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp7_kahler_dirac_u1" in selected_exps and cal_pass.get("exp7_kahler_dirac_u1", False):
        for mode in ("pachner_2rule_ergodic_T3", "pachner_grow20_degreg_T3", "local_strict_ke8_zv16_T3", "pachner_unreg_control_T3"):
            add_if_needed(
                "exp7_wave2_fss_g7", "exp7_kahler_dirac_u1", f"g7_kd_fss_{mode}", "kd4d_3vol_fss_and_su2_contrast_g7",
                {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
            )

    if "exp3_topological_charges_green" in selected_exps:
        for mode in exp_gauge007.G7_HODGE_LARGE_SPECS:
            add_if_needed(
                "exp3_wave2_large_g7", "exp3_topological_charges_green", f"g7_hodge_large_{mode}", "closed_T3_V4500_null5_g7",
                {"mode": mode, "sweep_id": sweep_id},
            )

    return jobs


def build_jobs_gauge006(
    selected_exps: list[str],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-006` Wave 1) Heavy-Duty 4-Frontier jobs:
      - Frontier A (`exp6`): Polyakov-loop correlators & asymptotic-freedom T-scaling (7 closed-T^3 modes)
      - Frontier B (`exp4`): Strictly local (zero-global-CV) + pure SetReplace closed-T^3 U(1) (7 modes)
      - Frontier C (`exp3`): 4-scale closed-T^3 Hodge-1 + 3D 1/r Coulomb + 5-seed nulls (6 modes)
      - Frontier D (`exp7`): 4D Kahler-Dirac fermions coupled to compact U(1) + QED VP screening (6 modes)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp6_su2_vs_u1_lgt" in selected_exps:
        if not cal_pass.get("exp6_su2_vs_u1_lgt", False):
            print("  [WARN] exp6 Polyakov calibration FAILED; skipping Frontier A.", flush=True)
        else:
            for mode in exp_gauge006.G6_POLYAKOV_SPECS:
                add_if_needed(
                    "exp6_polyakov_g6", "exp6_su2_vs_u1_lgt", f"g6_poly_{mode}", "closed_T3_3size_T468_polyakov_g6",
                    {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
                )

    if "exp4_compact_u1_lgt" in selected_exps:
        if not cal_pass.get("exp4_compact_u1_lgt", False):
            print("  [WARN] exp4 4D L^4 calibration FAILED; skipping Frontier B.", flush=True)
        else:
            for mode in exp_gauge006.G6_LOCAL_EXP4_SPECS:
                add_if_needed(
                    "exp4_local_sr_g6", "exp4_compact_u1_lgt", f"g6_exp4_{mode}", "closed_T3_local_sr_3size_g6",
                    {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
                )

    if "exp3_topological_charges_green" in selected_exps:
        for mode in exp_gauge006.G6_HODGE_T3_SPECS:
            add_if_needed(
                "exp3_closed_t3_g6", "exp3_topological_charges_green", f"g6_hodge_{mode}", "closed_T3_4scale_null5_g6",
                {"mode": mode, "sweep_id": sweep_id},
            )

    if "exp7_kahler_dirac_u1" in selected_exps:
        if not cal_pass.get("exp7_kahler_dirac_u1", False):
            print("  [WARN] exp7 Kahler-Dirac calibration FAILED; skipping Frontier D.", flush=True)
        else:
            for mode in exp_gauge006.G6_KD_MODES:
                add_if_needed(
                    "exp7_kd_u1_g6", "exp7_kahler_dirac_u1", f"g6_kd_{mode}", "L3_T4_kd4d_plus_L4_slice_g6",
                    {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
                )

    return jobs


def build_jobs_gauge005(
    selected_exps: list[str],
    catalog: dict[str, dict[str, Any]],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-005`) jobs:
      1. Degree-regulated zero-boundary closed T^3 interior Pachner exp4 & exp6 (CV <= 0.33 + controls)
      2. Milestone #3 Audit (`m2_sim4_166_22`, `sim4_68`, `m1_sim4_68_e0s0v4`): exact critical-pair
         overlap analysis + fixed-V (1500..7000) & large-DAG foliation invariance audit
      3. `rpach4_101` scale-up to V = 6000 (+ `sim4_68`, `m2_sim4_166_22` comparators, 5 null seeds/scale)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp4_compact_u1_lgt" in selected_exps:
        if not cal_pass.get("exp4_compact_u1_lgt", False):
            print("  [WARN] exp4 mandatory 4D 6^4 beta_c=1.01+/-0.05 calibration FAILED; skipping exp4.", flush=True)
        else:
            for mode in (
                "pachner_2rule_ergodic_T3",
                "pachner_grow15_degreg_T3",
                "pachner_grow20_degreg_T3",
                "pachner_dynamic_4d_T3",
                "pachner_midcv_boundary_T3",
                "pachner_unreg_control_T3",
            ):
                add_if_needed(
                    "exp4_closed_t3_g5", "exp4_compact_u1_lgt", f"g5_{mode}", "closed_T3_3size_highstat_g5",
                    {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
                )

    if "exp6_su2_vs_u1_lgt" in selected_exps:
        if not cal_pass.get("exp6_su2_vs_u1_lgt", False):
            print("  [WARN] exp6 mandatory 4D SU(2) calibration FAILED; skipping exp6.", flush=True)
        else:
            for mode in (
                "pachner_2rule_ergodic_T3",
                "pachner_grow15_degreg_T3",
                "pachner_grow20_degreg_T3",
                "pachner_dynamic_4d_T3",
                "pachner_unreg_control_T3",
            ):
                add_if_needed(
                    "exp6_closed_t3_g5", "exp6_su2_vs_u1_lgt", f"g5_{mode}", "closed_T3_3size_su2_vs_u1_g5",
                    {"mode": mode, "sweep_id": sweep_id, "calibration_passed": True},
                )

    if "exp5_foliation_invariance_audit" in selected_exps:
        for nm in ("m2_sim4_166_22", "sim4_68", "m1_sim4_68_e0s0v4"):
            if nm not in catalog:
                continue
            r = catalog[nm]
            add_if_needed(
                "exp5_milestone3_g5", "exp5_foliation_invariance_audit", r["rule_key"], "milestone3_overlap_V1500_7000_g5",
                {"rule_entry": r, "sweep_id": sweep_id},
            )

    if "exp3_topological_charges_green" in selected_exps:
        for nm in ("rpach4_101", "sim4_68", "m2_sim4_166_22"):
            if nm not in catalog:
                continue
            r = catalog[nm]
            add_if_needed(
                "exp3_v6000_g5", "exp3_topological_charges_green", r["rule_key"], "V1000_2200_4000_6000_null5_g5",
                {"rule_entry": r, "sweep_id": sweep_id},
            )

    return jobs


def build_jobs_gauge003(
    selected_exps: list[str],
    catalog: dict[str, dict[str, Any]],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #3 (`gauge-003` Wave 1) Heavy-Duty jobs from Stage-1 survivors +
    Controlled Imry-Ma Disorder Ramp + Deep Exp 3 (V<=4800 + Torus) + Deep Exp 4 FSS + Exp 6 SU(2) vs U(1)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rk: str, scale_tag: str, kw: dict[str, Any]) -> None:
        if not force and (rk, exp_id, scale_tag) in existing:
            return
        jobs.append((worker_kind, kw))

    # Load Stage-1 survivor rankings from gauge003_survivors.json
    surv_summaries: list[dict[str, Any]] = []
    if cm.SURVIVORS_CATALOG_PATH.exists():
        surv_data = json.loads(cm.SURVIVORS_CATALOG_PATH.read_text(encoding="utf-8"))
        surv_summaries = surv_data.get("survivor_summaries", [])

    # Sort survivors by (CV_disorder asc, -P_over_L) for LGT, and by stage1_score for Exp 3/5
    surv_low_dis_high_pl = sorted(
        [s for s in surv_summaries if s.get("P_over_L", 0) >= 4.8 and s.get("dual_gc_hyp", 0) >= 0.80],
        key=lambda s: (s.get("CV_disorder", 9.0), -s.get("P_over_L", 0.0)),
    )
    surv_all_names = [s["name"] for s in surv_summaries if s["name"] in catalog]

    # 1. Exp 4: Controlled Imry-Ma Disorder-Interpolation Ramp (Freudenthal Pachner + 4D L^4 Bond Disorder)
    #    + High-Statistics 3-Size FSS (T=6,10,14, Binder V4/B4, hysteresis) on top low-disorder Wolfram stacks!
    if "exp4_compact_u1_lgt" in selected_exps:
        if not cal_pass.get("exp4_compact_u1_lgt", False):
            print("  [WARN] exp4 mandatory 4D calibration FAILED; skipping exp4.", flush=True)
        else:
            # 1A. Controlled Freudenthal 3+1D Pachner disorder ramp (7 levels: 0.00 -> 0.55)
            for frac in (0.00, 0.03, 0.07, 0.14, 0.25, 0.40, 0.60):
                rk = f"imry_ma_freudenthal_pachner_{frac:.3f}"
                add_if_needed(
                    "exp4_disorder_ramp", "exp4_compact_u1_lgt", rk, "L4_5_6_imry_ma_highstat",
                    {"kind": "freudenthal_pachner", "disorder_param": frac, "sweep_id": sweep_id, "calibration_passed": True},
                )
            # 1B. Controlled 4D L^4 quenched plaquette-weight disorder ramp (7 levels: 0.00 -> 0.90)
            for delta in (0.00, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90):
                rk = f"imry_ma_torus4d_bond_disorder_{delta:.3f}"
                add_if_needed(
                    "exp4_disorder_ramp", "exp4_compact_u1_lgt", rk, "L4_5_6_imry_ma_highstat",
                    {"kind": "torus4d_bond_disorder", "disorder_param": delta, "sweep_id": sweep_id, "calibration_passed": True},
                )
            # 1C. High-statistics 3-size FSS on top 14 lowest-disorder high-P/L Wolfram substrates + sim4_68 anchor
            exp4_pool = []
            for s in surv_low_dis_high_pl[:14]:
                if s["name"] in catalog and s["name"] not in exp4_pool:
                    exp4_pool.append(s["name"])
            for anchor in ("sim4_68", "sim4_166", "sim4_55"):
                if anchor in catalog and anchor not in exp4_pool:
                    exp4_pool.append(anchor)
            for nm in exp4_pool[:15]:
                r = catalog[nm]
                add_if_needed(
                    "exp4_gauge003_deep", "exp4_compact_u1_lgt", r["rule_key"], "T6_10_14_highstat_binder",
                    {"rule_entry": r, "sweep_id": sweep_id, "calibration_passed": True},
                )

    # 2. Exp 3: High-Precision Exact Dual Hodge-1 (up to V=3000-4800) + Toroidal Defect Test
    #    on top 28 Stage-1 survivors + 5 gauge-002 anchors (sim4_68, sim4_166, sim4_55, conf_bary2d, conf_bary3d)
    if "exp3_topological_charges_green" in selected_exps:
        exp3_pool: list[str] = ["sim4_68", "sim4_166", "sim4_55", "conf_bary2d", "conf_bary3d"]
        for nm in surv_all_names[:30]:
            if nm not in exp3_pool:
                exp3_pool.append(nm)
        for nm in exp3_pool:
            if nm not in catalog:
                continue
            r = catalog[nm]
            add_if_needed(
                "exp3_gauge003", "exp3_topological_charges_green", r["rule_key"], "V1000_2500_4500_torus",
                {"rule_entry": r, "sweep_id": sweep_id},
            )

    # 3. Exp 6: Non-Abelian SU(2) vs Abelian U(1) Phase Separation on top 10 Wolfram 3+1D substrates
    if "exp6_su2_vs_u1_lgt" in selected_exps:
        if not cal_pass.get("exp6_su2_vs_u1_lgt", False):
            print("  [WARN] exp6 mandatory 4D SU(2) calibration FAILED; skipping exp6.", flush=True)
        else:
            exp6_pool: list[str] = []
            for s in surv_low_dis_high_pl[:8]:
                if s["name"] in catalog and s["name"] not in exp6_pool:
                    exp6_pool.append(s["name"])
            for anchor in ("sim4_68", "sim4_166", "rand23_bowtie_vtx_18"):
                if anchor in catalog and anchor not in exp6_pool:
                    exp6_pool.append(anchor)
            for nm in exp6_pool[:9]:
                r = catalog[nm]
                add_if_needed(
                    "exp6_su2_vs_u1_lgt", "exp6_su2_vs_u1_lgt", r["rule_key"], "T6_T10_su2_vs_u1",
                    {"rule_entry": r, "sweep_id": sweep_id, "calibration_passed": True},
                )

    # 4. Exp 5: Complete-generation 11-policy OSI + multiway --check-confluence on top 18 dual-percolating rules
    if "exp5_foliation_invariance_audit" in selected_exps:
        exp5_pool: list[str] = ["sim4_68", "sim4_166", "sim4_55"]
        for nm in surv_all_names[:18]:
            if nm not in exp5_pool:
                exp5_pool.append(nm)
        for nm in exp5_pool[:20]:
            if nm not in catalog:
                continue
            r = catalog[nm]
            add_if_needed(
                "exp5_gauge003", "exp5_foliation_invariance_audit", r["rule_key"], "gen_matched_11pol_conf",
                {"rule_entry": r, "stratum": r.get("stratum", "simplicial_g3"), "sweep_id": sweep_id},
            )

    return jobs


def build_jobs_gauge002(
    selected_exps: list[str],
    catalog: dict[str, dict[str, Any]],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Build Campaign #2 (`gauge-002`) targeted scale-up & follow-up jobs (pruning dead ends exp1-spatial & exp2)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(worker_kind: str, exp_id: str, rule_entry: dict[str, Any], scale_tag: str, kw: dict[str, Any]) -> None:
        key = (rule_entry["rule_key"], exp_id, scale_tag)
        if not force and key in existing:
            return
        jobs.append((worker_kind, kw))

    if "exp3_topological_charges_green" in selected_exps:
        dense_set = {"conf_bary2d", "conf_bary3d", "sim4_68", "sim4_166", "sim4_55", "wm6457"}
        for nm in exp3_hodge.EXP3_GAUGE002_RULES:
            if nm not in catalog:
                continue
            r = catalog[nm]
            stag = "V350_850_1600_exact_dual" if nm in dense_set else "V1000_2200_3500_exact_dual"
            add_if_needed("exp3_scaleup", "exp3_topological_charges_green", r, stag, {"rule_entry": r, "sweep_id": sweep_id})

    if "exp4_compact_u1_lgt" in selected_exps:
        if not cal_pass.get("exp4_compact_u1_lgt", False):
            print("  [WARN] exp4 mandatory 4D beta_c=1.01+/-0.05 calibration FAILED; skipping Wolfram LGT runs.", flush=True)
        else:
            for nm in exp4_lgt.EXP4_GAUGE002_HIGH_COORD:
                if nm not in catalog:
                    continue
                r = catalog[nm]
                add_if_needed(
                    "exp4_gauge002", "exp4_compact_u1_lgt", r, "T6_T10_high_coord",
                    {"rule_entry": r, "sweep_id": sweep_id, "calibration_passed": True, "mode": "high_coord"},
                )
            for nm in exp4_lgt.EXP4_GAUGE002_SCALEUP:
                if nm not in catalog:
                    continue
                r = catalog[nm]
                add_if_needed(
                    "exp4_gauge002", "exp4_compact_u1_lgt", r, "T8_T12_V240_scaleup",
                    {"rule_entry": r, "sweep_id": sweep_id, "calibration_passed": True, "mode": "scaleup"},
                )

    if "exp5_foliation_invariance_audit" in selected_exps:
        for nm, (stratum, gens) in exp5_foliation.EXP5_GEN_SCHEDULE.items():
            if nm not in catalog:
                continue
            r = catalog[nm]
            add_if_needed(
                "exp5_gen_matched", "exp5_foliation_invariance_audit", r, "gen_matched_11pol",
                {"rule_entry": r, "stratum": stratum, "gens": gens, "sweep_id": sweep_id},
            )

    return jobs


def build_jobs(
    selected_exps: list[str],
    catalog: dict[str, dict[str, Any]],
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    jobs: list[tuple[str, dict[str, Any]]] = []

    def add_if_needed(exp_id: str, rule_entry: dict[str, Any], scale_tag: str, kw: dict[str, Any]) -> None:
        key = (rule_entry["rule_key"], exp_id, scale_tag)
        if not force and key in existing:
            return
        jobs.append((exp_id, kw))

    if "exp1_holonomy_fibration" in selected_exps:
        diamond_set = set(exp1_holonomy.EXP1_MULTIWAY_DIAMOND_RULES)
        for nm in exp1_holonomy.EXP1_RULES:
            if nm not in catalog:
                continue
            r = catalog[nm]
            for tv, kr in [(300, 1), (800, 1), (800, 2)]:
                add_if_needed(
                    "exp1_holonomy_fibration", r, f"V{tv}_k{kr}",
                    {"rule_entry": r, "target_v": tv, "k_radius": kr, "sweep_id": sweep_id, "include_diamond": nm in diamond_set},
                )
        # Also include the 2 confluent diamond controls at V300_k1
        for nm in ("conf_c1", "conf_c3"):
            if nm in catalog:
                r = catalog[nm]
                add_if_needed(
                    "exp1_holonomy_fibration", r, "V300_k1",
                    {"rule_entry": r, "target_v": 300, "k_radius": 1, "sweep_id": sweep_id, "include_diamond": True},
                )

    if "exp2_branchial_rg_flow" in selected_exps:
        for nm in exp2_branchial.EXP2_RULES:
            if nm not in catalog:
                continue
            r = catalog[nm]
            steps = 6
            add_if_needed(
                "exp2_branchial_rg_flow", r, f"steps{steps}_caps100_250_500",
                {"rule_entry": r, "steps": steps, "sweep_id": sweep_id},
            )

    if "exp3_topological_charges_green" in selected_exps:
        for nm in exp3_hodge.EXP3_RULES:
            if nm not in catalog:
                continue
            r = catalog[nm]
            add_if_needed(
                "exp3_topological_charges_green", r, "V450_1000_1800",
                {"rule_entry": r, "sweep_id": sweep_id},
            )

    if "exp4_compact_u1_lgt" in selected_exps:
        if not cal_pass.get("exp4_compact_u1_lgt", False):
            print("  [WARN] exp4 mandatory 4D beta_c=1.01+/-0.05 calibration FAILED; skipping Wolfram LGT runs.", flush=True)
        else:
            for nm in exp4_lgt.EXP4_RULES:
                if nm not in catalog:
                    continue
                r = catalog[nm]
                add_if_needed(
                    "exp4_compact_u1_lgt", r, "T6_T8_spacetime",
                    {"rule_entry": r, "sweep_id": sweep_id, "calibration_passed": True},
                )

    if "exp5_foliation_invariance_audit" in selected_exps:
        for stratum, names in exp5_foliation.EXP5_STRATA.items():
            for nm in names:
                if nm not in catalog:
                    continue
                r = catalog[nm]
                add_if_needed(
                    "exp5_foliation_invariance_audit", r, "V450_1000_1800_7pol_fol",
                    {"rule_entry": r, "stratum": stratum, "sweep_id": sweep_id},
                )

    return jobs


def main() -> None:
    p = argparse.ArgumentParser(description="Campaign #2 (gauge-bridge-001) Resumable Overnight Sweep Runner")
    p.add_argument("--exp", default="all", help="Experiment ID or comma-separated list, or 'all'")
    p.add_argument("--sweep-id", default="gauge-001", help="Sweep identifier logged to gauge_results.jsonl")
    p.add_argument("--profile", default="gauge-001", choices=["gauge-001", "gauge-002", "gauge-003", "gauge-005", "gauge-006", "gauge-007", "gauge-008", "gauge-009", "gauge-010", "gauge-010-wave2", "gauge-011", "gauge-011-wave2", "gauge-012", "gauge-012-wave2", "gauge-013", "gauge-013-wave2", "gauge-014", "gauge-014-wave2", "gauge-015", "gauge-015-wave2", "gauge-015-wave2b", "gauge-016", "gauge-016-wave2", "gauge-017", "gauge-017-wave2", "gauge-018", "gauge-018-wave2", "gauge-019", "gauge-019-wave2", "gauge-020", "gauge-020-wave2", "gauge-021", "gauge-021-wave2", "gauge-022", "gauge-022-wave2", "gauge-023", "gauge-023-wave2", "gauge-024", "gauge-024-wave2", "gauge-024-wave2b", "gauge-025", "gauge-025-wave2", "gauge-026", "gauge-026-wave2", "gauge-027", "gauge-027-wave2", "gauge-028", "gauge-028-wave2"], help="Sweep profile (gauge-001..028)")
    p.add_argument("--workers", type=int, default=16, help="Parallel worker processes")
    p.add_argument("--ledger", default=str(cm.DEFAULT_GAUGE_LEDGER), help="Path to gauge_results.jsonl")
    p.add_argument("--calibrate-only", action="store_true", help="Run mandatory calibration gates only and exit")
    p.add_argument("--force", action="store_true", help="Re-evaluate existing (rule_key, exp_id, scale_tag) entries")
    args = p.parse_args()

    if args.exp.strip().lower() == "all":
        selected = list(ALL_EXPS)
    else:
        selected = []
        for tok in args.exp.split(","):
            t = tok.strip()
            if t not in EXP_ALIASES:
                p.error(f"Unknown --exp {t!r}. Valid: all, {', '.join(ALL_EXPS)}")
            if EXP_ALIASES[t] not in selected:
                selected.append(EXP_ALIASES[t])

    ledger_path = Path(args.ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    existing = set() if args.force else cm.load_existing_gauge_keys(ledger_path)
    catalog = cm.load_rule_catalog()

    print(f"[{args.sweep_id}] Selected experiments: {', '.join(selected)}")
    print(f"[{args.sweep_id}] Rule catalog: {len(catalog)} rules | Existing ledger entries: {len(existing)}")

    cal_pass = _run_calibrations(selected, args.sweep_id, ledger_path, existing, args.force)

    # For gauge-002, also run the mixed-plaquette 3+1D Freudenthal prism torus calibration control
    if args.profile == "gauge-002" and "exp4_compact_u1_lgt" in selected:
        f_key = ("cal_freudenthal_3p1d_L4_5", "exp4_compact_u1_lgt", "L4_5_prism_control")
        if args.force or f_key not in existing:
            print("  [cal] Running 3+1D Freudenthal simplicial-prism calibration control...", flush=True)
            frec = exp4_lgt.run_exp4_freudenthal_calibration(args.sweep_id)
            with ledger_path.open("a", encoding="utf-8") as fh:
                _write_record(fh, frec, existing)
            m = frec["metrics"]
            print(
                f"    -> {frec['name']} [{frec['scale_tag']}]: {frec['falsification_verdict']} ({frec['elapsed_s']:.1f}s) "
                f"P/L={m['P_over_L']}, beta_c(L4/L5)={m['beta_c_L4']}/{m['beta_c_L5']}, "
                f"CV={m['C_V_max_L4']}->{m['C_V_max_L5']}, monoDrop={m['mono_drop_L5']}x",
                flush=True,
            )

    # For gauge-005, verify mandatory 4D 6^4 beta_c = 1.01 +/- 0.05 gate live AND extended Minkowski control
    if args.profile == "gauge-005":
        if "exp4_compact_u1_lgt" in selected:
            g5_cal_key = ("cal_4d_torus_L4_5_6", "exp4_compact_u1_lgt", "L4_5_6_gauge005_gate")
            if args.force or g5_cal_key not in existing:
                print("  [cal] Verifying mandatory 4D 6^4 compact U(1) beta_c = 1.01 +/- 0.05 gate live for gauge-005...", flush=True)
                cal_recs = exp4_lgt.run_exp4_calibration(args.sweep_id)
                cal4_ok = False
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in cal_recs:
                        if rec["rule_key"] == "cal_4d_torus_L4_5_6":
                            rec["scale_tag"] = "L4_5_6_gauge005_gate"
                            cal4_ok = bool(rec.get("calibration_passed", False))
                            _write_record(fh, rec, existing)
                            print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass["exp4_compact_u1_lgt"] = cal4_ok
            else:
                # Read existing gauge-005 gate status from ledger
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if rr.get("rule_key") == "cal_4d_torus_L4_5_6" and rr.get("scale_tag") == "L4_5_6_gauge005_gate":
                        cal_pass["exp4_compact_u1_lgt"] = bool(rr.get("calibration_passed", False))
        if "exp5_foliation_invariance_audit" in selected:
            m_key = ("cal_minkowski_3d", "exp5_foliation_invariance_audit", "N400_900_1800_3600_g5")
            if args.force or m_key not in existing:
                print("  [cal] Running extended 4-size Minkowski Lorentz-boost control (N=400..3600)...", flush=True)
                mrecs = exp_gauge005.run_exp5_minkowski_extended_calibration(args.sweep_id)
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in mrecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)

    # For gauge-006, run mandatory Polyakov-loop calibrations for exp6 (4D L^3xT + Freudenthal 3+1D T=4,6,8)
    # (exp7 Kahler-Dirac calibration is already dispatched by _run_calibrations!)
    if args.profile == "gauge-006" and "exp6_su2_vs_u1_lgt" in selected:
        p4_key = ("cal_polyakov_4d_torus_T4_5_6", "exp6_su2_vs_u1_lgt", "L6_T4_5_6_polyakov_gate_g6")
        pf_key = ("cal_polyakov_freudenthal_3p1d_T4_6_8", "exp6_su2_vs_u1_lgt", "L5_T4_6_8_freud_polyakov_gate_g6")
        if args.force or p4_key not in existing or pf_key not in existing:
            print("  [cal] Running mandatory Polyakov-loop calibration gates (4D L^3xT + Freudenthal T=4,6,8)...", flush=True)
            precs = exp_gauge006.run_exp6_polyakov_calibrations(args.sweep_id, skip_4d=(not args.force and p4_key in existing))
            poly_ok = True
            with ledger_path.open("a", encoding="utf-8") as fh:
                for rec in precs:
                    key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                    if args.force or key not in existing:
                        _write_record(fh, rec, existing)
                    ok = bool(rec.get("calibration_passed", False))
                    poly_ok = poly_ok and ok
                    print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
            cal_pass["exp6_su2_vs_u1_lgt"] = cal_pass.get("exp6_su2_vs_u1_lgt", True) and poly_ok
        else:
            p_ok = True
            for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rr = json.loads(ln)
                if rr.get("rule_key") in ("cal_polyakov_4d_torus_T4_5_6", "cal_polyakov_freudenthal_3p1d_T4_6_8"):
                    p_ok = p_ok and bool(rr.get("calibration_passed", False))
            cal_pass["exp6_su2_vs_u1_lgt"] = cal_pass.get("exp6_su2_vs_u1_lgt", True) and p_ok

    # For gauge-008, run mandatory SU(2)-doublet Kahler-Dirac calibration gate for exp7
    if args.profile == "gauge-008" and "exp7_kahler_dirac_u1" in selected:
        s2kd_key = ("cal_kd_su2_freudenthal_3p1d", "exp7_kahler_dirac_u1", "L3_T4_su2_kd_gate_g8")
        if args.force or s2kd_key not in existing:
            print("  [cal] Running mandatory SU(2)-doublet 4D Kahler-Dirac calibration gate (Freudenthal L=3, T=4)...", flush=True)
            srecs = exp_gauge008.run_exp7_su2_kd_calibration(args.sweep_id)
            s_ok = True
            with ledger_path.open("a", encoding="utf-8") as fh:
                for rec in srecs:
                    key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                    if args.force or key not in existing:
                        _write_record(fh, rec, existing)
                    ok = bool(rec.get("calibration_passed", False))
                    s_ok = s_ok and ok
                    print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
            cal_pass["exp7_kahler_dirac_u1"] = cal_pass.get("exp7_kahler_dirac_u1", True) and s_ok
        else:
            for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rr = json.loads(ln)
                if rr.get("rule_key") == "cal_kd_su2_freudenthal_3p1d":
                    cal_pass["exp7_kahler_dirac_u1"] = cal_pass.get("exp7_kahler_dirac_u1", True) and bool(rr.get("calibration_passed", False))

    # For gauge-009, run mandatory calibrations for exp8D spatial loops, exp3 Ewald 3D torus, and exp7 HMC!
    if args.profile == "gauge-009":
        g9_cals = []
        if "exp8_emergent_multiway_gauge" in selected:
            g9_cals.append(("exp8_emergent_multiway_gauge", [("cal_exp8D_flat_torus_loop", "spatial_loop_1ring_g9"), ("cal_exp8D_nonabelian_torus_loop", "spatial_loop_1ring_g9")], exp_gauge009.run_exp8_loop_calibrations))
        if "exp3_topological_charges_green" in selected:
            g9_cals.append(("exp3_topological_charges_green", [("cal_ewald_torus_3d_massless", "ewald_freud14_L16_gate_g9"), ("cal_ewald_torus_3d_massive", "ewald_freud14_L16_gate_g9")], exp_gauge009.run_exp3_ewald_calibrations))
        if "exp7_kahler_dirac_u1" in selected:
            g9_cals.append(("exp7_kahler_dirac_u1", [("cal_hmc_kd_u1_freudenthal_3p1d", "L3_T4_hmc_gate_g9")], exp_gauge009.run_exp7_hmc_calibration))
        for ei_c, rk_tags, cfn in g9_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-009 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    # For gauge-010, run mandatory calibration gates for Ewald L24, T=10 Banks-Casher Dirac, and blind BFS exp8D!
    if args.profile == "gauge-010":
        g10_cals = []
        if "exp3_topological_charges_green" in selected:
            g10_cals.append(("exp3_topological_charges_green", [("cal_ewald_freud14_matched_L_gate_g10", "ewald_freud14_matched_L_gate_g10")], exp_gauge010.run_exp3_ewald_l24_calibration))
        if "exp7_kahler_dirac_u1" in selected:
            g10_cals.append(("exp7_kahler_dirac_u1", [("cal_banks_casher_dirac_T10_g10", "L3_T10_banks_casher_gate_g10")], exp_gauge010.run_exp7_banks_casher_calibration))
        if "exp8_emergent_multiway_gauge" in selected:
            g10_cals.append(("exp8_emergent_multiway_gauge", [("cal_exp8D_blind_bfs_loop_g10", "blind_bfs_loop_gate_g10")], exp_gauge010.run_exp8_blind_bfs_calibration))
        for ei_c, rk_tags, cfn in g10_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-010 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile == "gauge-010-wave2" and "exp7_kahler_dirac_u1" in selected:
        d4_key = ("cal_dynamic_4d_pachner_hmc_g10", "exp7_kahler_dirac_u1", "L3_T4_dyn4d_hmc_gate_v2_g10")
        if args.force or d4_key not in existing:
            print("  [cal] Running Wave 2 mandatory B07 time-evolving 4D Pachner HMC calibration gate...", flush=True)
            drecs = exp_gauge010.run_exp7_dynamic_4d_hmc_calibration(args.sweep_id)
            d_ok = True
            with ledger_path.open("a", encoding="utf-8") as fh:
                for rec in drecs:
                    key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                    if args.force or key not in existing:
                        _write_record(fh, rec, existing)
                    ok = bool(rec.get("calibration_passed", False))
                    d_ok = d_ok and ok
                    print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
            cal_pass["exp7_kahler_dirac_u1"] = cal_pass.get("exp7_kahler_dirac_u1", True) and d_ok
        else:
            for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rr = json.loads(ln)
                if rr.get("rule_key") == "cal_dynamic_4d_pachner_hmc_g10" and rr.get("scale_tag") == "L3_T4_dyn4d_hmc_gate_v2_g10":
                    cal_pass["exp7_kahler_dirac_u1"] = cal_pass.get("exp7_kahler_dirac_u1", True) and bool(rr.get("calibration_passed", False))

    if args.profile in ("gauge-028", "gauge-028-wave2"):
        g28_cals = []
        if "exp7_kahler_dirac_u1" in selected:
            g28_cals.append(("exp7_kahler_dirac_u1", [("cal_b69_colder_4shell_alpha_and_null_g28", "b69_colder_4shell_alpha_and_null_gate_v2_g28")], exp_gauge028.run_exp7_b69_colder_4shell_and_null_calibration))
            g28_cals.append(("exp7_kahler_dirac_u1", [("cal_b70_paired_T10_nout4_and_deep_bc_sigma_g28", "b70_paired_T10_nout4_and_deep_bc_sigma_gate_v2_g28")], exp_gauge028.run_exp7_b70_paired_T10_nout4_and_deep_bc_sigma_calibration))
        for ei_c, rk_tags, cfn in g28_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-028 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-027", "gauge-027-wave2"):
        g27_cals = []
        if "exp7_kahler_dirac_u1" in selected:
            g27_cals.append(("exp7_kahler_dirac_u1", [("cal_b66_full1gen_scale_and_diam4_g27", "b66_full1gen_scale_and_diam4_gate_g27")], exp_gauge027.run_exp7_b66_full1gen_and_diam4_calibration))
            g27_cals.append(("exp7_kahler_dirac_u1", [("cal_b67_4mn4fp_T10_and_2loop_audit_g27", "b67_4mn4fp_T10_and_2loop_gate_v2_g27")], exp_gauge027.run_exp7_b67_4mn4fp_T10_and_2loop_calibration))
            if args.profile == "gauge-027-wave2":
                g27_cals.append(("exp7_kahler_dirac_u1", [("cal_g27_wave2_4shell_and_cold_su3_g27", "g27_wave2_4shell_and_cold_su3_gate_g27")], exp_gauge027.run_exp7_g27_wave2_calibration))
        for ei_c, rk_tags, cfn in g27_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-027 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-026", "gauge-026-wave2"):
        g26_cals = []
        if "exp7_kahler_dirac_u1" in selected:
            g26_cals.append(("exp7_kahler_dirac_u1", [("cal_b63_bifundamental_sm_coevolution_g26", "b63_bifundamental_sm_coevolution_gate_g26")], exp_gauge026.run_exp7_b63_bifundamental_sm_calibration))
            g26_cals.append(("exp7_kahler_dirac_u1", [("cal_b64_4mn4fp_and_L4_af_g26", "b64_4mn4fp_and_L4_af_gate_v4_g26")], exp_gauge026.run_exp7_b64_4mn4fp_and_L4_af_calibration))
        for ei_c, rk_tags, cfn in g26_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-026 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-025", "gauge-025-wave2"):
        g25_cals = []
        if "exp7_kahler_dirac_u1" in selected:
            g25_cals.append(("exp7_kahler_dirac_u1", [("cal_b60_triple_sm_coevolution_g25", "b60_triple_sm_coevolution_gate_g25")], exp_gauge025.run_exp7_b60_triple_sm_calibration))
            g25_cals.append(("exp7_kahler_dirac_u1", [("cal_b60_deep_and_b61_chiral_af_g25", "b60_deep_and_b61_chiral_af_gate_v2_g25")], exp_gauge025.run_exp7_b60_deep_prod_and_b61_chiral_af_calibration))
        for ei_c, rk_tags, cfn in g25_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-025 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-024", "gauge-024-wave2", "gauge-024-wave2b"):
        g24_cals = []
        if "exp7_kahler_dirac_u1" in selected:
            g24_cals.append(("exp7_kahler_dirac_u1", [("cal_b57_hasenbusch_omelyan_su3_g24", "b57_hasenbusch_omelyan_su3_gate_g24")], exp_gauge024.run_exp7_b57_hasenbusch_omelyan_calibration))
            g24_cals.append(("exp7_kahler_dirac_u1", [("cal_b57_product_u1_sun_coevolution_g24", "b57_product_u1_sun_coevolution_gate_v2_g24")], exp_gauge024.run_exp7_b57_product_coevolution_calibration))
            g24_cals.append(("exp7_kahler_dirac_u1", [("cal_b58_coev_vr_bc_and_L4_dyn4d_g24", "b58_coev_and_L4_dyn4d_gate_g24")], exp_gauge024.run_exp7_b58_coev_and_L4_dyn4d_calibration))
        for ei_c, rk_tags, cfn in g24_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-024 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-023", "gauge-023-wave2"):
        g23_cals = []
        if "exp7_kahler_dirac_u1" in selected:
            g23_cals.append(("exp7_kahler_dirac_u1", [("cal_b54_joint_um_coevolution_g23", "b54_joint_um_coevolution_gate_g23")], exp_gauge023.run_exp7_b54_joint_um_calibration))
            g23_cals.append(("exp7_kahler_dirac_u1", [("cal_b55_beta0_bc_and_dyn4d_g23", "b55_beta0_bc_and_dyn4d_gate_v2_g23")], exp_gauge023.run_exp7_b55_beta0_bc_and_dyn4d_calibration))
        for ei_c, rk_tags, cfn in g23_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-023 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-022", "gauge-022-wave2"):
        g22_cals = []
        if "exp7_kahler_dirac_u1" in selected:
            g22_cals.append(("exp7_kahler_dirac_u1", [("cal_b50_tight_creutz_and_vr_g22", "b50_tight_creutz_and_vr_gate_v2_g22")], exp_gauge022.run_exp7_b50_tight_creutz_and_vr_calibration))
            g22_cals.append(("exp7_kahler_dirac_u1", [("cal_b51_capfree_zero_dial_g22", "b51_capfree_zero_dial_gate_g22")], exp_gauge022.run_exp7_b51_capfree_zero_dial_calibration))
        if "exp8_emergent_multiway_gauge" in selected:
            g22_cals.append(("exp8_emergent_multiway_gauge", [("cal_b51_3d_gapless_2sol_merger_g22", "b51_3d_gapless_2sol_merger_gate_v5_g22")], exp_gauge022.run_exp8_b51_3d_gapless_2sol_calibration))
        for ei_c, rk_tags, cfn in g22_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-022 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-021", "gauge-021-wave2"):
        g21_cals = []
        if "exp7_kahler_dirac_u1" in selected:
            g21_cals.append(("exp7_kahler_dirac_u1", [("cal_b46_zero_dial_nonabelian_hmc_g21", "b46_zero_dial_nonabelian_gate_v2_g21")], exp_gauge021.run_exp7_b46_zero_dial_nonabelian_calibration))
            g21_cals.append(("exp7_kahler_dirac_u1", [("cal_b43_regge_dyn4d_su3_and_bc_g21", "b43_regge_dyn4d_su3_bc_gate_g21")], exp_gauge021.run_exp7_b43_regge_dyn4d_calibration))
        if "exp8_emergent_multiway_gauge" in selected:
            g21_cals.append(("exp8_emergent_multiway_gauge", [("cal_b47_gapless_2sol_merger_g21", "b47_gapless_2sol_merger_gate_v5_g21")], exp_gauge021.run_exp8_b47_gapless_2sol_calibration))
        for ei_c, rk_tags, cfn in g21_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-021 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-020", "gauge-020-wave2"):
        g20_cals = []
        if "exp7_kahler_dirac_u1" in selected:
            g20_cals.append(("exp7_kahler_dirac_u1", [("cal_b45_zero_dial_induced_u1_hmc_g20", "b45_zero_dial_induced_u1_gate_v2_g20")], exp_gauge020.run_exp7_b45_zero_dial_calibration))
        if "exp8_emergent_multiway_gauge" in selected:
            g20_cals.append(("exp8_emergent_multiway_gauge", [("cal_b39_3d_coremix_rjmcmc_g20", "b39_3d_coremix_gate_g20")], exp_gauge020.run_exp8_b39_coremix_calibration))
            g20_cals.append(("exp8_emergent_multiway_gauge", [("cal_b42_gapless_mediator_rjmcmc_g20", "b42_gapless_mediator_gate_g20")], exp_gauge020.run_exp8_b42_gapless_calibration))
        for ei_c, rk_tags, cfn in g20_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-020 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-019", "gauge-019-wave2"):
        g19_cals = []
        if "exp8_emergent_multiway_gauge" in selected:
            g19_cals.append(("exp8_emergent_multiway_gauge", [("cal_b39_3d_gn_rjmcmc_g19", "b39_3d_gn_rjmcmc_gate_g19")], exp_gauge019.run_exp8_b39_3d_rjmcmc_calibration))
            g19_cals.append(("exp8_emergent_multiway_gauge", [("cal_b40_2sol_merger_rjmcmc_g19", "b40_2sol_merger_gate_v2_g19")], exp_gauge019.run_exp8_b40_2sol_calibration))
            g19_cals.append(("exp8_emergent_multiway_gauge", [("cal_b38_3d_higher_rank_bags_g19", "b38_3d_higher_rank_gate_g19")], exp_gauge019.run_exp8_b38_higher_rank_calibration))
            if args.profile == "gauge-019-wave2":
                g19_cals.append(("exp8_emergent_multiway_gauge", [("cal_b39_3d_fastmix_rjmcmc_g19", "b39_3d_fastmix_gate_v3_g19")], exp_gauge019.run_exp8_b39_fastmix_calibration))
        if "exp7_kahler_dirac_u1" in selected:
            g19_cals.append(("exp7_kahler_dirac_u1", [("cal_b37_regge_healed_su3_hmc_g19", "b37_regge_su3_hmc_gate_g19")], exp_gauge019.run_exp7_b37_regge_su3_hmc_calibration))
        for ei_c, rk_tags, cfn in g19_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-019 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-018", "gauge-018-wave2"):
        g18_cals = []
        if "exp8_emergent_multiway_gauge" in selected:
            g18_cals.append(("exp8_emergent_multiway_gauge", [("cal_b34_3d_2sol_and_irreg_braid_g18", "b34_3d_2sol_and_irreg_braid_gate_v2_g18")], exp_gauge018.run_exp8_b34_calibration))
            g18_cals.append(("exp8_emergent_multiway_gauge", [("cal_b36_gn_soliton_rjmcmc_g18", "b36_gn_soliton_rjmcmc_gate_v2_g18")], exp_gauge018.run_exp8_b36_rjmcmc_calibration))
        if "exp7_kahler_dirac_u1" in selected:
            g18_cals.append(("exp7_kahler_dirac_u1", [("cal_b35_dyn4d_su3_hmc_g18", "b35_dyn4d_su3_hmc_exact_gate_v2_g18")], exp_gauge018.run_exp7_b35_dyn4d_su3_hmc_calibration))
        for ei_c, rk_tags, cfn in g18_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-018 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-017", "gauge-017-wave2"):
        g17_cals = []
        if "exp8_emergent_multiway_gauge" in selected:
            g17_cals.append(("exp8_emergent_multiway_gauge", [("cal_b31_gn3d_and_pachner_braid_g17", "b31_gn3d_soliton_and_pachner_braid_gate_g17")], exp_gauge017.run_exp8_b31_calibration))
        if "exp7_kahler_dirac_u1" in selected:
            g17_cals.append(("exp7_kahler_dirac_u1", [("cal_b32_su3_kd_hmc_g17", "b32_su3_kd_hmc_exact_gate_g17")], exp_gauge017.run_exp7_b32_su3_hmc_calibration))
        if "exp4_compact_u1_lgt" in selected:
            g17_cals.append(("exp4_compact_u1_lgt", [("cal_b32_s3_multivol_sakharov_g17", "b32_s3_coarsened_3vol_susy_gate_v2_g17")], exp_gauge017.run_exp4_b32_s3_multivol_calibration))
        for ei_c, rk_tags, cfn in g17_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-017 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-016", "gauge-016-wave2"):
        g16_cals = []
        if "exp8_emergent_multiway_gauge" in selected:
            g16_cals.append(("exp8_emergent_multiway_gauge", [("cal_b28_gn_soliton_and_curv_g16", "b28_zero_masswall_gate_v2_g16")], exp_gauge016.run_exp8_b28_calibration))
        if "exp4_compact_u1_lgt" in selected:
            g16_cals.append(("exp4_compact_u1_lgt", [("cal_b29_joint_regge_kd_nontorus_g16", "b29_joint_regge_nontorus_kd_gate_g16")], exp_gauge016.run_exp4_b29_calibration))
        if "exp7_kahler_dirac_u1" in selected:
            g16_cals.append(("exp7_kahler_dirac_u1", [("cal_b30_su3_kd_nontorus_torsion_g16", "b30_su3_kd_nontorus_gate_v2_g16")], exp_gauge016.run_exp7_b30_calibration))
        for ei_c, rk_tags, cfn in g16_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-016 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-015", "gauge-015-wave2", "gauge-015-wave2b"):
        g15_cals = []
        if "exp8_emergent_multiway_gauge" in selected:
            g15_cals.append(("exp8_emergent_multiway_gauge", [("cal_b25_braid_and_ym_spectral_g15", "b25_braid_ym_gate_v2_g15")], exp_gauge015.run_exp8_b25_calibration))
        if "exp4_compact_u1_lgt" in selected:
            g15_cals.append(("exp4_compact_u1_lgt", [("cal_b26_susy_hodge_kd_rjmcmc_g15", "b26_susy_kd_rjmcmc_gate_g15")], exp_gauge015.run_exp4_b26_calibration))
        if "exp6_su2_vs_u1_lgt" in selected:
            g15_cals.append(("exp6_su2_vs_u1_lgt", [("cal_b27_nontorus_su3_z3_g15", "b27_nontorus_su3_z3_gate_g15")], exp_gauge015.run_exp6_b27_calibration))
        for ei_c, rk_tags, cfn in g15_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-015 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-014", "gauge-014-wave2"):
        g14_cals = []
        if "exp4_compact_u1_lgt" in selected:
            g14_cals.append(("exp4_compact_u1_lgt", [("cal_b22_3stage_regge_su3_g14", "b22_regge_3stage_gate_g14")], exp_gauge014.run_exp4_b22_3stage_calibration))
        if "exp8_emergent_multiway_gauge" in selected:
            g14_cals.append(("exp8_emergent_multiway_gauge", [("cal_b23_sym_refinement_local_wz_g14", "b23_sym_refinement_wz_gate_v2_g14")], exp_gauge014.run_exp8_b23_calibration))
        if "exp7_kahler_dirac_u1" in selected:
            g14_cals.append(("exp7_kahler_dirac_u1", [("cal_b24_rp3_flat_z2_and_su2_hmc_g14", "b24_rp3_torsion_and_kd_gate_g14")], exp_gauge014.run_exp7_b24_calibration))
        for ei_c, rk_tags, cfn in g14_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-014 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile in ("gauge-013", "gauge-013-wave2"):
        g13_cals = []
        if "exp8_emergent_multiway_gauge" in selected:
            g13_cals.append(("exp8_emergent_multiway_gauge", [("cal_b20_berry_chern_and_h1_wilczek_zee_g13", "b20_chern_and_wz_gate_g13")], exp_gauge013.run_exp8_b20_calibration))
        if "exp4_compact_u1_lgt" in selected:
            g13_cals.append(("exp4_compact_u1_lgt", [("cal_b22_4d_regge_rjmcmc_g13", "L3_T2_4d_regge_rjmcmc_gate_v2_g13")], exp_gauge013.run_exp4_b22_calibration))
        if "exp3_topological_charges_green" in selected:
            g13_cals.append(("exp3_topological_charges_green", [("cal_b14_s3_rp3_sigma2_topology_g13", "b14_3manifold_topology_gate_g13")], exp_gauge013.run_exp3_b14_calibration))
        for ei_c, rk_tags, cfn in g13_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-013 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile == "gauge-012":
        g12_cals = []
        if "exp7_kahler_dirac_u1" in selected:
            g12_cals.append(("exp7_kahler_dirac_u1", [("cal_hmc_kd_su2_freudenthal_3p1d_g12", "L3_T4_su2_hmc_gate_v2_g12")], exp_gauge012.run_exp7_b10_su2_hmc_calibration))
        if "exp4_compact_u1_lgt" in selected:
            g12_cals.append((
                "exp4_compact_u1_lgt",
                [
                    ("cal_b04_coupled_gauge_pachner_rjmcmc_g12", "L3_T2_rjmcmc_gate_g12"),
                    ("cal_b11_cup_topological_charge_g12", "L4_T4_cup_qtop_gate_g12"),
                ],
                exp_gauge012.run_exp4_b04_b11_calibrations,
            ))
        if "exp6_su2_vs_u1_lgt" in selected:
            g12_cals.append(("exp6_su2_vs_u1_lgt", [("cal_su3_4d_torus_and_z3_g11", "L6_T4_su3_z3_gate_v4_g11")], exp_gauge011.run_exp6_su3_calibration))
        for ei_c, rk_tags, cfn in g12_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-012 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.profile == "gauge-011-wave2":
        jobs = build_jobs_gauge011_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-011":
        g11_cals = []
        if "exp8_emergent_multiway_gauge" in selected:
            g11_cals.append(("exp8_emergent_multiway_gauge", [("cal_b19_b02_irreg_and_eigenphase_g11", "b19_b02_gate_v2_g11")], exp_gauge011.run_exp8_b19_b02_calibration))
        if "exp4_compact_u1_lgt" in selected:
            g11_cals.append(("exp4_compact_u1_lgt", [("cal_alpha_eff_4d_torus_g11", "L6_T6_alpha_eff_gate_g11")], exp_gauge011.run_exp4_alpha_eff_calibration))
        if "exp6_su2_vs_u1_lgt" in selected:
            g11_cals.append(("exp6_su2_vs_u1_lgt", [("cal_su3_4d_torus_and_z3_g11", "L6_T4_su3_z3_gate_v4_g11")], exp_gauge011.run_exp6_su3_calibration))
        for ei_c, rk_tags, cfn in g11_cals:
            need = args.force or any((rk, ei_c, st) not in existing for rk, st in rk_tags)
            if need:
                print(f"  [cal] Running gauge-011 calibration gates for {ei_c}...", flush=True)
                crecs = cfn(args.sweep_id)
                c_ok = True
                with ledger_path.open("a", encoding="utf-8") as fh:
                    for rec in crecs:
                        key = (rec["rule_key"], rec["exp_id"], rec["scale_tag"])
                        if args.force or key not in existing:
                            _write_record(fh, rec, existing)
                        ok = bool(rec.get("calibration_passed", False))
                        c_ok = c_ok and ok
                        print(f"    -> {rec['name']} [{rec['scale_tag']}]: {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) {_brief_cal_metrics(rec)}", flush=True)
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok
            else:
                c_ok = True
                rk_st_set = set(rk_tags)
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    rr = json.loads(ln)
                    if (rr.get("rule_key"), rr.get("scale_tag")) in rk_st_set and rr.get("exp_id") == ei_c:
                        c_ok = c_ok and bool(rr.get("calibration_passed", False))
                cal_pass[ei_c] = cal_pass.get(ei_c, True) and c_ok

    if args.calibrate_only:
        all_ok = all(cal_pass.values())
        print(f"\nCalibration summary: {cal_pass} (all_passed={all_ok})")
        sys.exit(0 if all_ok else 2)

    if args.profile == "gauge-028-wave2":
        jobs = build_jobs_gauge028_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-028":
        jobs = build_jobs_gauge028(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-027-wave2":
        jobs = build_jobs_gauge027_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-027":
        jobs = build_jobs_gauge027(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-026-wave2":
        jobs = build_jobs_gauge026_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-026":
        jobs = build_jobs_gauge026(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-025-wave2":
        jobs = build_jobs_gauge025_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-025":
        jobs = build_jobs_gauge025(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-024-wave2b":
        jobs = build_jobs_gauge024_wave2b(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-024-wave2":
        jobs = build_jobs_gauge024_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-024":
        jobs = build_jobs_gauge024(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-023-wave2":
        jobs = build_jobs_gauge023_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-023":
        jobs = build_jobs_gauge023(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-022-wave2":
        jobs = build_jobs_gauge022_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-022":
        jobs = build_jobs_gauge022(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-021-wave2":
        jobs = build_jobs_gauge021_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-021":
        jobs = build_jobs_gauge021(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-020-wave2":
        jobs = build_jobs_gauge020_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-020":
        jobs = build_jobs_gauge020(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-019-wave2":
        jobs = build_jobs_gauge019_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-019":
        jobs = build_jobs_gauge019(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-018-wave2":
        jobs = build_jobs_gauge018_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-018":
        jobs = build_jobs_gauge018(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-017-wave2":
        jobs = build_jobs_gauge017_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-017":
        jobs = build_jobs_gauge017(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-016-wave2":
        jobs = build_jobs_gauge016_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-016":
        jobs = build_jobs_gauge016(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-015-wave2b":
        jobs = build_jobs_gauge015_wave2b(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-015-wave2":
        jobs = build_jobs_gauge015_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-015":
        jobs = build_jobs_gauge015(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-014-wave2":
        jobs = build_jobs_gauge014_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-014":
        jobs = build_jobs_gauge014(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-013-wave2":
        jobs = build_jobs_gauge013_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-013":
        jobs = build_jobs_gauge013(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-012-wave2":
        jobs = build_jobs_gauge012_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-012":
        jobs = build_jobs_gauge012(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-011-wave2":
        jobs = build_jobs_gauge011_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-011":
        jobs = build_jobs_gauge011(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-010-wave2":
        jobs = build_jobs_gauge010_wave2(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-010":
        jobs = build_jobs_gauge010(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-009":
        jobs = build_jobs_gauge009(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-008":
        jobs = build_jobs_gauge008(selected, catalog, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-007":
        jobs = build_jobs_gauge007(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-006":
        jobs = build_jobs_gauge006(selected, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-005":
        jobs = build_jobs_gauge005(selected, catalog, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-003":
        jobs = build_jobs_gauge003(selected, catalog, args.sweep_id, existing, cal_pass, args.force)
    elif args.profile == "gauge-002":
        jobs = build_jobs_gauge002(selected, catalog, args.sweep_id, existing, cal_pass, args.force)
    else:
        jobs = build_jobs(selected, catalog, args.sweep_id, existing, cal_pass, args.force)
    by_exp = Counter(j[0] for j in jobs)
    print(f"\n[{args.sweep_id}] Queued new jobs: {len(jobs)}")
    for ei, cnt in sorted(by_exp.items()):
        print(f"  - {ei:34s}: {cnt}")

    if not jobs:
        print("All requested (rule_key, exp_id, scale_tag) tasks are already in ledger. Exiting cleanly.")
        return

    t0 = time.monotonic()
    done = 0
    verdicts = Counter()

    with ledger_path.open("a", encoding="utf-8") as fh:
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {ex.submit(_dispatch_worker, j): j for j in jobs}
            for fut in as_completed(futs):
                kind, kw = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    re_ = kw.get("rule_entry", {})
                    rec = cm.make_record(
                        sweep_id=args.sweep_id,
                        exp_id=kind,
                        rule_key=re_.get("rule_key", "unknown"),
                        name=re_.get("name", "unknown"),
                        signature=re_.get("signature", ""),
                        scale_tag="worker_crash",
                        status="error",
                        calibration_passed=cal_pass.get(kind, True),
                        controls={},
                        metrics={"error": str(exc)},
                        falsification_verdict="INCONCLUSIVE",
                        elapsed_s=0.0,
                    )
                _write_record(fh, rec, existing)
                done += 1
                verdicts[(rec["exp_id"], rec["falsification_verdict"])] += 1
                if done % 2 == 0 or done == len(jobs) or len(jobs) <= 35:
                    dt = time.monotonic() - t0
                    print(f"  progress: {done}/{len(jobs)} in {dt:.1f}s | last={rec['exp_id']}:{rec['name']}->{rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s)", flush=True)

    print(f"\nCompleted {done} jobs in {time.monotonic() - t0:.1f}s.")
    print("Verdict Summary:")
    for (ei, vd), cnt in sorted(verdicts.items()):
        print(f"  {ei:34s} | {vd:18s}: {cnt}")


if __name__ == "__main__":
    main()
