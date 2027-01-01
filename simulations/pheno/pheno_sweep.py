#!/usr/bin/env python3
"""Track 3 (`simulations/pheno/`) — Reusable, Resumable Multi-Core Phenomenology Sweep Runner.

Completely isolated from Track 1 (`data/ledgers/gauge_results.jsonl`) and Track 2
(`data/ledgers/norm_results.jsonl`), importing `simulations/gauge_lib/` strictly read-only.

Run inside Docker (zero host installs; single-threaded BLAS):
  docker run --rm -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -v "$PWD:/workspace" discrete-spacetime-sim:v1 \
    python3 /workspace/simulations/pheno/pheno_sweep.py --profile pheno-001 --workers 8 \
      --ledger /workspace/repro_out/pheno_results.jsonl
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

WORKSPACE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(WORKSPACE / "simulations"))
sys.path.insert(0, str(WORKSPACE / "simulations" / "pheno"))

from sweeps import exp_pheno001 as p01  # noqa: E402
from sweeps import exp_pheno001_w2 as p01w2  # noqa: E402
from sweeps import exp_pheno002 as p02  # noqa: E402

DEFAULT_LEDGER = WORKSPACE / "data" / "ledgers" / "pheno_results.jsonl"


def _load_existing_keys(path: Path) -> set[tuple[str, str, str]]:
    keys: set[tuple[str, str, str]] = set()
    if not path.exists():
        return keys
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            keys.add((str(r["rule_key"]), str(r["exp_id"]), str(r["scale_tag"])))
        except Exception:
            continue
    return keys


def _write_record(fh: Any, rec: dict[str, Any], existing: set[tuple[str, str, str]]) -> None:
    fh.write(json.dumps(rec, sort_keys=False) + "\n")
    fh.flush()
    existing.add((str(rec["rule_key"]), str(rec["exp_id"]), str(rec["scale_tag"])))


def _run_calibrations(
    profile: str,
    sweep_id: str,
    ledger_path: Path,
    existing: set[tuple[str, str, str]],
    force: bool,
) -> dict[str, bool]:
    cal_pass: dict[str, bool] = {}
    cal_pass_by_key: dict[tuple[str, str, str], bool] = {}
    if not force and ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("falsification_verdict") in ("CALIBRATION_PASS", "CALIBRATION_FAIL"):
                k3 = (str(r["rule_key"]), str(r["exp_id"]), str(r["scale_tag"]))
                cal_pass_by_key[k3] = bool(r.get("calibration_passed", False))

    gates: list[tuple[str, str, str, Any]] = []
    if profile == "pheno-001":
        gates = [
            ("cal_p01_maxwell_helicity_liv_p01", "p01_photon_liv_birefringence", "p01_liv_birefringence_calibration_gate_p01", p01.run_p01_calibration),
            ("cal_p03a_multispin_kabat_rjmcmc_p01", "p03a_multispin_kabat_stability", "p03a_multispin_calibration_gate_v2_p01", p01.run_p03a_calibration),
            ("cal_p04_su3_cup_strong_cp_p01", "p04_strong_cp_su3_theta", "p04_strong_cp_calibration_gate_p01", p01.run_p04_calibration),
        ]
    elif profile == "pheno-001-wave2":
        gates = [
            ("cal_p01_maxwell_helicity_liv_p01", "p01_photon_liv_birefringence", "p01_liv_birefringence_calibration_gate_p01", p01.run_p01_calibration),
            ("cal_p03a_multispin_kabat_rjmcmc_p01", "p03a_multispin_kabat_stability", "p03a_multispin_calibration_gate_v2_p01", p01.run_p03a_calibration),
            ("cal_p04w2_ape_cooled_cup_p01", "p04_strong_cp_su3_theta", "p04w2_ape_calibration_gate_p01", p01w2.run_p04w2_ape_calibration),
        ]
    elif profile == "pheno-002":
        gates = [
            ("cal_p01w3_dec_hodge_star_p02", "p01_photon_liv_birefringence", "p01w3_dec_calibration_gate_p02", p02.run_p01w3_calibration),
            ("cal_p03b_dark_photon_holdom_p02", "p03b_dark_photon_kinetic_mixing", "p03b_holdom_calibration_gate_v2_p02", p02.run_p03b_calibration),
            ("cal_p02_cl6_majorana_seesaw_p02", "p02_cl6_majorana_seesaw_and_generations", "p02_majorana_calibration_gate_v2_p02", p02.run_p02_calibration),
            ("cal_p05_wep_bmv_entanglement_p02", "p05_wep_and_bmv_entanglement", "p05_wep_bmv_calibration_gate_v2_p02", p02.run_p05_calibration),
        ]

    with ledger_path.open("a", encoding="utf-8") as fh:
        for rk, exp_id, stag, fn in gates:
            if not force and cal_pass_by_key.get((rk, exp_id, stag), False):
                cal_pass[exp_id] = True
                print(f"  [cal] {exp_id}: already PASS in ledger", flush=True)
                continue
            print(f"  [cal] Running mandatory calibration gate for {exp_id}...", flush=True)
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
                    f"({rec['elapsed_s']:.1f}s) metrics={ {k: v for k, v in rec['metrics'].items() if not isinstance(v, (dict, list))} }",
                    flush=True,
                )
            cal_pass[exp_id] = all_ok
    return cal_pass


def _build_jobs_pheno001(
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Wave 1 (`pheno-001`) — Longest jobs FIRST so workers stay balanced with zero stragglers."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def _add(rk: str, exp_id: str, stag: str, kind: str, kw: dict[str, Any]) -> None:
        if force or (rk, exp_id, stag) not in existing:
            kw["sweep_id"] = sweep_id
            kw["calibration_passed"] = cal_pass.get(exp_id, True)
            jobs.append((kind, kw))

    # --- 1) Longest jobs FIRST: P04 Dynamical Kahler-Dirac chiral suppression (SU(2) HMC m->0) ---
    for topo, L, beta in (
        ("local_strict_ke8_zv16_T3", 3, 1.50),
        ("freudenthal_reg_T3",       3, 1.50),
        ("RP3_local",                2, 1.50),
    ):
        rk = f"p04_kd_chiral_qtop_{topo}_L{L}_T4_b{int(round(beta * 100))}"
        _add(rk, "p04_strong_cp_su3_theta", "p04_kd_chiral_suppression_p01", "p04_kd_chiral", {
            "topo_mode": topo, "L": L, "T": 4, "beta": beta,
            "masses": [0.50, 0.25, 0.14, 0.08], "n_warm": 22, "n_meas": 54,
        })

    # --- 2) P04 Full 3-Color SU(3) CochainCup theta-vacua (L=4 first, then L=3, S^3, RP^3, T=6!) ---
    for topo, L, T, nth, nms in (
        ("local_strict_ke8_zv16_T3", 4, 4, 85, 150),
        ("freudenthal_reg_T3",       4, 4, 85, 150),
        ("pachner_unreg_control_T3", 4, 4, 85, 150),
        ("local_strict_ke8_zv16_T3", 3, 6, 90, 160),
        ("local_strict_ke8_zv16_T3", 3, 4, 90, 180),
        ("pachner_2rule_ergodic_T3", 3, 4, 90, 180),
        ("freudenthal_reg_T3",       3, 4, 90, 180),
        ("pachner_unreg_control_T3", 3, 4, 90, 180),
        ("S3_local",                 2, 4, 90, 180),
        ("RP3_local",                2, 4, 90, 180),
    ):
        rk = f"p04_su3_theta_{topo}_L{L}_T{T}"
        _add(rk, "p04_strong_cp_su3_theta", "p04_su3_theta_vacua_p01", "p04_su3_theta", {
            "topo_mode": topo, "L": L, "T": T,
            "betas": [3.40, 3.85, 4.35, 5.00], "n_therm": nth, "n_meas": nms,
        })

    # --- 3) P03a Physical Multi-Spin Sakharov-Kabat SM Species Stability (3 topologies!) ---
    # Species table:
    #   pure_grav          : N = 0 entropic baseline
    #   spin0_s12          : 12 real Spin-0 scalars (L0)
    #   spin0_s48          : 48 real Spin-0 scalars (L0)
    #   spin1_tr_v12       : 12 physical ghost-subtracted transverse Spin-1 gauge vectors (L1 - L0 -> Kabat!)
    #   spin1_raw_v12      : 12 un-ghosted raw 1-form vectors (L1 -> isolates exact Kabat ghost sign!)
    #   spin12_kd4         : 4 Kahler-Dirac (= 16 Weyl) fermions
    #   sm_exact           : Standard Model (N_s=4, N_v=12 transverse, N_f=45 Weyl = 11.25 KD)
    #   sm_plus_3nuR       : SM + 3 sterile nu_R (N_s=4, N_v=12 transverse, N_f=48 Weyl = 12.0 KD)
    #   sm_boson_heavy40   : SM + 36 extra dark scalars (N_s=40, N_v=12, N_f=45 Weyl)
    #   sm_boson_heavy120  : SM + 116 extra dark scalars (N_s=120, N_v=12, N_f=45 Weyl)
    #   sm_dark_vec36      : SM + 24 extra dark gauge vectors (N_s=4, N_v=36 transverse, N_f=45 Weyl)
    #   sm_dof_norm        : Continuum-DOF-rescaled SM (correcting simplicial mode multiplicity V:6V:26V!)
    #     Note: On closed 3-manifold, per-vertex modes are 1 (L0), ~6 (L1_tr, continuum=2 -> /3), ~26 (L_kd, 4 Weyl=8 real -> /3.25)!
    species_defs = [
        ("pure_grav",         dict(w_s0=0.0,   w_v1_tr=0.0,  w_v1_raw=0.0,  w_kd=0.0)),
        ("spin0_s12",         dict(w_s0=12.0,  w_v1_tr=0.0,  w_v1_raw=0.0,  w_kd=0.0)),
        ("spin0_s48",         dict(w_s0=48.0,  w_v1_tr=0.0,  w_v1_raw=0.0,  w_kd=0.0)),
        ("spin1_tr_v12",      dict(w_s0=0.0,   w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=0.0)),
        ("spin1_raw_v12",     dict(w_s0=0.0,   w_v1_tr=0.0,  w_v1_raw=12.0, w_kd=0.0)),
        ("spin12_kd4",        dict(w_s0=0.0,   w_v1_tr=0.0,  w_v1_raw=0.0,  w_kd=4.0)),
        ("sm_exact",          dict(w_s0=4.0,   w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=11.25)),
        ("sm_plus_3nuR",      dict(w_s0=4.0,   w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=12.0)),
        ("sm_boson_heavy40",  dict(w_s0=40.0,  w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=11.25)),
        ("sm_boson_heavy120", dict(w_s0=120.0, w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=11.25)),
        ("sm_dark_vec36",     dict(w_s0=4.0,   w_v1_tr=36.0, w_v1_raw=0.0,  w_kd=11.25)),
        ("sm_dof_norm",       dict(w_s0=4.0,   w_v1_tr=4.0,  w_v1_raw=0.0,  w_kd=3.46)),
    ]
    for topo_key, n_burn, n_prod in (
        ("T3_L3",  850, 1300),
        ("S3_n2",  800, 1200),
        ("RP3_n2", 750, 1100),
    ):
        for stag_sp, wdict in species_defs:
            # On RP3_n2 run core 8 species to keep Wave 1 brisk alongside Track 1!
            if topo_key == "RP3_n2" and stag_sp in ("spin0_s48", "sm_plus_3nuR", "sm_boson_heavy40", "sm_dark_vec36"):
                continue
            rk = f"p03a_{topo_key}_{stag_sp}_m25"
            _add(rk, "p03a_multispin_kabat_stability", "p03a_multispin_kabat_sm_stability_p01", "p03a_multispin", {
                "topo_key": topo_key, "species_tag": stag_sp, "m_field": 0.25,
                "n_seeds": 6, "n_burn": n_burn, "n_prod": n_prod, **wdict,
            })

    # --- 4) P01 Photon Dispersion (xi_1, xi_2) & Exact Helicity Birefringence (Static + Active dyn4d!) ---
    for topo, L, n_sd in (
        ("local_strict_ke8_zv16_T3", 6, 4),
        ("pachner_2rule_ergodic_T3", 6, 4),
        ("pachner_unreg_control_T3", 6, 4),
        ("freudenthal_reg_T3",       6, 1),
        ("local_strict_ke8_zv16_T3", 5, 4),
        ("pachner_2rule_ergodic_T3", 5, 4),
        ("pachner_unreg_control_T3", 5, 4),
        ("freudenthal_reg_T3",       5, 1),
        ("local_strict_ke8_zv16_T3", 4, 5),
        ("pachner_2rule_ergodic_T3", 4, 5),
        ("pachner_unreg_control_T3", 4, 5),
        ("freudenthal_reg_T3",       4, 1),
        ("S3_local",                 2, 4),
        ("RP3_local",                2, 4),
    ):
        rk = f"p01_spec_{topo}_L{L}"
        _add(rk, "p01_photon_liv_birefringence", "p01_helicity_biref_and_dispersion_p01", "p01_static_spec", {
            "topo_mode": topo, "L": L, "n_seeds": n_sd,
        })

    # Active time-evolving 4D `dyn4d` photon wave-packet propagation across rewrite rates p_rw = 0%, 4%, 10%, 20%
    for L in (5, 4):
        for p_rw in (0.00, 0.04, 0.10, 0.20):
            rk = f"p01_dyn4d_wp_L{L}_prw{int(round(p_rw * 100)):02d}"
            _add(rk, "p01_photon_liv_birefringence", "p01_dyn4d_wavepacket_liv_p01", "p01_dyn4d_wp", {
                "L": L, "p_rw": p_rw, "n_seeds": 4, "n_steps": 75,
            })

    return jobs


def _build_jobs_pheno001_wave2(
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Wave 2 (`pheno-001-wave2`) — Deep closure across all 3 Track 3 frontiers!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def _add(rk: str, exp_id: str, stag: str, kind: str, kw: dict[str, Any]) -> None:
        if force or (rk, exp_id, stag) not in existing:
            kw["sweep_id"] = sweep_id
            kw["calibration_passed"] = cal_pass.get(exp_id, True)
            jobs.append((kind, kw))

    # --- Longest first: P04-W2 APE-Cooled KD Chiral HMC (m = 0.40 -> 0.04) ---
    for topo, L in (("local_strict_ke8_zv16_T3", 3), ("freudenthal_reg_T3", 3), ("RP3_local", 2)):
        rk = f"p04w2_cool_kd_{topo}_L{L}_T4_b165"
        _add(rk, "p04_strong_cp_su3_theta", "p04w2_ape_cooled_kd_chiral_p01", "p04w2_cool_kd", {
            "topo_mode": topo, "L": L, "T": 4, "beta": 1.65,
            "masses": [0.40, 0.18, 0.08, 0.04], "n_warm": 24, "n_meas": 60,
        })

    # --- P04-W2 APE-Cooled 3-Color SU(3) CochainCup across 6 topologies ---
    for topo, L, T in (
        ("local_strict_ke8_zv16_T3", 4, 4),
        ("freudenthal_reg_T3",       4, 4),
        ("local_strict_ke8_zv16_T3", 3, 6),
        ("local_strict_ke8_zv16_T3", 3, 4),
        ("pachner_2rule_ergodic_T3", 3, 4),
        ("pachner_unreg_control_T3", 3, 4),
        ("freudenthal_reg_T3",       3, 4),
        ("S3_local",                 2, 4),
        ("RP3_local",                2, 4),
    ):
        rk = f"p04w2_cool_su3_{topo}_L{L}_T{T}_b435"
        _add(rk, "p04_strong_cp_su3_theta", "p04w2_ape_cooled_su3_theta_p01", "p04w2_cool_su3", {
            "topo_mode": topo, "L": L, "T": T, "beta": 4.35, "n_therm": 85, "n_meas": 110,
        })

    # --- P03a-W2: Generation Ladder (Ng=0..4), Exact MSSM, Fine Scalar Ceiling, Kabat Ghost & 3-Vol S^3 FSS ---
    # 1) 3-Volume S^3 FSS (T = 220, 140, 100) + direct live 4D U(1) photon probe on T=140!
    core_w2_species = [
        ("pure_grav",         dict(w_s0=0.0,   w_v1_tr=0.0,  w_v1_raw=0.0,  w_kd=0.0)),
        ("sm_Ng0",            dict(w_s0=4.0,   w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=0.0)),
        ("sm_Ng1",            dict(w_s0=4.0,   w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=3.75)),
        ("sm_Ng2",            dict(w_s0=4.0,   w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=7.50)),
        ("sm_Ng3_exact",      dict(w_s0=4.0,   w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=11.25)),
        ("sm_Ng3_3nuR",       dict(w_s0=4.0,   w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=12.0)),
        ("sm_Ng4",            dict(w_s0=4.0,   w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=15.0)),
        ("mssm_exact",        dict(w_s0=98.0,  w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=15.25)),
        ("sm_s16",            dict(w_s0=16.0,  w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=11.25)),
        ("sm_s32",            dict(w_s0=32.0,  w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=11.25)),
        ("sm_s64",            dict(w_s0=64.0,  w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=11.25)),
        ("sm_s96",            dict(w_s0=96.0,  w_v1_tr=12.0, w_v1_raw=0.0,  w_kd=11.25)),
        ("spin1_tr_v24",      dict(w_s0=0.0,   w_v1_tr=24.0, w_v1_raw=0.0,  w_kd=0.0)),
        ("spin1_raw_v24",     dict(w_s0=0.0,   w_v1_tr=0.0,  w_v1_raw=24.0, w_kd=0.0)),
    ]
    # Full 14-point scan on S3_T140 (with live 4D U(1) photon probe on key arms!)
    u1_probe_set = {"pure_grav", "sm_Ng0", "sm_Ng2", "sm_Ng3_exact", "mssm_exact", "sm_s96"}
    for stag_sp, wdict in core_w2_species:
        rk = f"p03aw2_S3_T140_{stag_sp}_m25"
        do_u1 = stag_sp in u1_probe_set
        st_name = "p03a_w2_sm_gen_mssm_u1probe_v2_p01" if do_u1 else "p03a_w2_sm_gen_mssm_fss_p01"
        _add(rk, "p03a_multispin_kabat_stability", st_name, "p03a_w2", {
            "topo_key": "S3_T140", "species_tag": stag_sp, "m_field": 0.25,
            "n_seeds": 8, "n_burn": 900, "n_prod": 1400,
            "run_u1_probe": do_u1, **wdict,
        })
    # Multi-volume S^3 FSS (T=100 & T=220) + RP3_T140 + T3_L3 + light mass m=0.10 on key 7 arms!
    fss_subset = [x for x in core_w2_species if x[0] in ("pure_grav", "sm_Ng1", "sm_Ng2", "sm_Ng3_exact", "mssm_exact", "spin1_tr_v24", "spin1_raw_v24")]
    for tkey, n_sd, nb, npd in (
        ("S3_T220",  6, 900, 1400),
        ("S3_T100",  8, 800, 1200),
        ("RP3_T140", 8, 850, 1300),
        ("T3_L3",    8, 850, 1300),
    ):
        for stag_sp, wdict in fss_subset:
            rk = f"p03aw2_{tkey}_{stag_sp}_m25"
            do_u1 = (tkey == "S3_T220" and stag_sp in ("pure_grav", "sm_Ng3_exact", "mssm_exact"))
            st_name = "p03a_w2_sm_gen_mssm_u1probe_v2_p01" if do_u1 else "p03a_w2_sm_gen_mssm_fss_p01"
            _add(rk, "p03a_multispin_kabat_stability", st_name, "p03a_w2", {
                "topo_key": tkey, "species_tag": stag_sp, "m_field": 0.25,
                "n_seeds": n_sd, "n_burn": nb, "n_prod": npd,
                "run_u1_probe": do_u1, **wdict,
            })
    # Chiral light-mass m = 0.10 check on S3_T140 (verifying mass independence!)
    for stag_sp, wdict in fss_subset:
        rk = f"p03aw2_S3_T140_{stag_sp}_m10"
        _add(rk, "p03a_multispin_kabat_stability", "p03a_w2_sm_gen_mssm_fss_p01", "p03a_w2", {
            "topo_key": "S3_T140", "species_tag": stag_sp, "m_field": 0.10,
            "n_seeds": 8, "n_burn": 900, "n_prod": 1400, **wdict,
        })

    # --- P01-W2: Basis-Free 4-Scale FSS (L = 4, 5, 6, 8) including fixed rough CV=0.48! ---
    for L, n_sd in ((8, 3), (6, 4), (5, 4), (4, 5)):
        for topo in ("local_strict_ke8_zv16_T3", "pachner_2rule_ergodic_T3", "pachner_unreg_control_T3", "freudenthal_reg_T3"):
            ns_eff = 1 if topo == "freudenthal_reg_T3" else n_sd
            rk = f"p01w2_bf_{topo}_L{L}"
            _add(rk, "p01_photon_liv_birefringence", "p01w2_basis_free_fss_p01", "p01w2_bf", {
                "topo_mode": topo, "L": L, "n_seeds": ns_eff,
            })

    # --- P01-W2: Exact-Eigenmode Real-Time dyn4d Foam Decoherence (Gamma(p_rw=0) === 0!) ---
    for L in (6, 5, 4):
        for p_rw in (0.00, 0.02, 0.05, 0.10, 0.20):
            rk = f"p01w2_eig_dyn4d_L{L}_prw{int(round(p_rw * 100)):02d}"
            _add(rk, "p01_photon_liv_birefringence", "p01w2_exact_eig_dyn4d_foam_p01", "p01w2_eig_dyn4d", {
                "L": L, "p_rw": p_rw, "n_seeds": 4 if L == 6 else 5,
            })

    return jobs


def _build_jobs_pheno002(
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """`pheno-002` — 4 Positive-Prediction & Experimental Falsification Frontiers (longest first)."""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def _add(rk: str, exp_id: str, stag: str, kind: str, kw: dict[str, Any]) -> None:
        if force or (rk, exp_id, stag) not in existing:
            kw["sweep_id"] = sweep_id
            kw["calibration_passed"] = cal_pass.get(exp_id, True)
            jobs.append((kind, kw))

    # --- 1) Fast high-value jobs first + balanced ordering (zero multi-minute stragglers!) ---
    # P02 Part B — Unified Generation Window (SU(3) HMC + Banks-Casher at T=4, beta=4.35 across 3 topologies!)
    for topo in ("local_strict_ke8_zv16_T3", "S3_local", "RP3_local"):
        for n_kd in (5, 4, 3, 2, 1, 0):
            rk = f"p02_ngwin_{topo}_Ng{n_kd}_T4_b435"
            _add(rk, "p02_cl6_majorana_seesaw_and_generations", "p02_generation_window_qcd_v2_p02", "p02_ng_window", {
                "topo_mode": topo, "N_g": n_kd, "beta": 4.35, "m_q": 0.18, "T": 4, "n_warm": 10, "n_meas": 18,
            })

    # --- 2) P03b — Holdom Dark-Photon Kinetic Mixing (beta_V0 = beta_D0 = eps_0 = 0!) ---
    holdom_arms = [
        ("sym_M2eqM1", dict(m_p1=0.25, m_p2=0.25, q_vis=1, q_portal_v=1)),
        ("split_1p5",  dict(m_p1=0.25, m_p2=0.375, q_vis=1, q_portal_v=1)),
        ("split_2p5",  dict(m_p1=0.25, m_p2=0.625, q_vis=1, q_portal_v=1)),
        ("split_4p0",  dict(m_p1=0.25, m_p2=1.00, q_vis=1, q_portal_v=1)),
        ("chiral_inf", dict(m_p1=0.25, m_p2=0.0, q_vis=1, q_portal_v=1)),
    ]
    # L=4 larger volume (sym null vs split_4p0 vs chiral_inf) — lean tuned CG for brisk L=4 runtime!
    for topo in ("local_strict_ke8_zv16_T3", "freudenthal_reg_T3"):
        for atag, akw in (holdom_arms[0], holdom_arms[3], holdom_arms[4]):
            rk = f"p03b_{topo}_L4_T4_{atag}"
            _add(rk, "p03b_dark_photon_kinetic_mixing", "p03b_dark_photon_holdom_p02", "p03b_holdom", {
                "topo_mode": topo, "L": 4, "T": 4, "arm_tag": atag,
                "n_vis": 4, "n_dark": 4, "n_p": 4, "n_warm": 10, "n_meas": 20,
                "n_steps": 8, "tau": 0.22, "cg_rtol": 1e-5, **akw,
            })
    # Full 5-point Holdom mass-ratio curve across 4 topologies (L=3 + S^3 + RP^3) + rough CV=0.48!
    for topo, L in (
        ("local_strict_ke8_zv16_T3", 3),
        ("freudenthal_reg_T3", 3),
        ("pachner_unreg_control_T3", 3),
        ("S3_local", 2),
        ("RP3_local", 2),
    ):
        for atag, akw in holdom_arms:
            if topo == "pachner_unreg_control_T3" and atag in ("split_1p5", "split_2p5"):
                continue
            rk = f"p03b_{topo}_L{L}_T4_{atag}"
            _add(rk, "p03b_dark_photon_kinetic_mixing", "p03b_dark_photon_holdom_p02", "p03b_holdom", {
                "topo_mode": topo, "L": L, "T": 4, "arm_tag": atag,
                "n_vis": 6, "n_dark": 6, "n_p": 5, "n_warm": 12, "n_meas": 24,
                "n_steps": 8, "cg_rtol": 6e-6, **akw,
            })
    # Tong Z_6 fractional-charge (millicharge q_v=1 vs integer q_v=6) portal breaking test!
    for topo, L in (("local_strict_ke8_zv16_T3", 3), ("RP3_local", 2)):
        for atag, qpv in (("tong_z6_int_q6", 6), ("tong_z6_milli_q1", 1)):
            rk = f"p03b_{topo}_L{L}_T4_{atag}"
            _add(rk, "p03b_dark_photon_kinetic_mixing", "p03b_dark_photon_holdom_p02", "p03b_holdom", {
                "topo_mode": topo, "L": L, "T": 4, "arm_tag": atag,
                "m_p1": 0.28, "m_p2": 0.0, "q_vis": 6, "q_portal_v": qpv,
                "n_vis": 5, "n_dark": 5, "n_p": 5, "n_warm": 12, "n_meas": 24,
                "n_steps": 10, "cg_rtol": 6e-6,
            })

    # --- 3) P01-W3 — Metric-Weighted DEC Hodge Stars & Fixed-L Multi-Shell (L = 4..10) ---
    # L=10 first (longest eigsh)
    for topo, wm, jit, nsd in (
        ("freudenthal_reg_T3", "unweighted", 0.0, 1),
        ("freudenthal_reg_T3", "bary_geom", 0.0, 1),
        ("geom_perturbed_T3",  "unweighted", 0.14, 2),
        ("geom_perturbed_T3",  "bary_geom", 0.14, 2),
        ("local_strict_ke8_zv16_T3", "unweighted", 0.0, 2),
        ("local_strict_ke8_zv16_T3", "deg_norm", 0.0, 2),
    ):
        jtag = f"_j{int(round(jit * 100)):02d}" if topo == "geom_perturbed_T3" else ""
        rk = f"p01w3_{topo}{jtag}_{wm}_L10"
        _add(rk, "p01_photon_liv_birefringence", "p01w3_dec_hodge_multishell_p02", "p01w3_dec", {
            "topo_mode": topo, "weight_mode": wm, "L": 10, "jitter": jit, "n_seeds": nsd,
        })
    for L in (8, 6, 5, 4):
        for topo, wm, jit, nsd in (
            ("freudenthal_reg_T3", "unweighted", 0.0, 1),
            ("freudenthal_reg_T3", "bary_geom", 0.0, 1),
            ("geom_perturbed_T3",  "unweighted", 0.14, 3),
            ("geom_perturbed_T3",  "bary_geom", 0.14, 3),
            ("geom_perturbed_T3",  "bary_geom", 0.22, 3),
            ("local_strict_ke8_zv16_T3", "unweighted", 0.0, 3),
            ("local_strict_ke8_zv16_T3", "deg_norm", 0.0, 3),
            ("pachner_2rule_ergodic_T3", "unweighted", 0.0, 3),
            ("pachner_2rule_ergodic_T3", "deg_norm", 0.0, 3),
            ("pachner_unreg_control_T3", "unweighted", 0.0, 3),
            ("pachner_unreg_control_T3", "deg_norm", 0.0, 3),
        ):
            jtag = f"_j{int(round(jit * 100)):02d}" if topo == "geom_perturbed_T3" else ""
            rk = f"p01w3_{topo}{jtag}_{wm}_L{L}"
            _add(rk, "p01_photon_liv_birefringence", "p01w3_dec_hodge_multishell_p02", "p01w3_dec", {
                "topo_mode": topo, "weight_mode": wm, "L": L, "jitter": jit, "n_seeds": nsd,
            })

    # --- 4) P02 Part A — 16-State Cl(6)/SO(10) Majorana nu_R Seesaw & Z' Higgsing ---
    for topo, tgt in (
        ("S3", 60), ("RP3", 60), ("S3", 44), ("RP3", 44),
        ("freudenthal_T3_L2", 48), ("local_strict_T3_L2", 48),
    ):
        rk = f"p02_maj16_{topo}_T{tgt}_Ts2"
        _add(rk, "p02_cl6_majorana_seesaw_and_generations", "p02_majorana_nuR_higgsing_p02", "p02_majorana", {
            "topo_mode": topo, "target_T": tgt, "T": 2,
        })

    # --- 5) P05 Part A (WEP Binding Energy) & Part B (BMV Entanglement vs Foam) ---
    for topo, nrj in (
        ("freudenthal_T3_L4", 0),
        ("freudenthal_T3_L3", 4),
        ("local_strict_T3_L3", 4),
        ("S3_local", 4),
        ("RP3_local", 4),
    ):
        rk = f"p05_wep_{topo}_Q14_Q28"
        st_wep = "p05_wep_binding_energy_v2_p02" if nrj > 0 else "p05_wep_binding_energy_p02"
        _add(rk, "p05_wep_and_bmv_entanglement", st_wep, "p05_wep", {
            "topo_mode": topo, "Q1": 14, "g_val": 6.0, "n_rj_seeds": nrj, "n_rj_steps": 60,
        })

    for topo, L in (
        ("local_strict_ke8_zv16_T3", 6),
        ("local_strict_ke8_zv16_T3", 5),
        ("local_strict_ke8_zv16_T3", 4),
        ("S3_local", 2),
        ("RP3_local", 2),
    ):
        for p_rw in (0.00, 0.02, 0.05, 0.10, 0.20):
            rk = f"p05_bmv_{topo}_L{L}_prw{int(round(p_rw * 100)):02d}"
            _add(rk, "p05_wep_and_bmv_entanglement", "p05_bmv_entanglement_foam_p02", "p05_bmv", {
                "topo_mode": topo, "L": L, "p_rw": p_rw, "n_traj": 24, "n_steps": 20,
            })

    return jobs


def _run_one_job(item: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    kind, kw = item
    if kind == "p01_static_spec":
        return p01.run_p01_static_spectrum_task(kw)
    if kind == "p01_dyn4d_wp":
        return p01.run_p01_dyn4d_wavepacket_task(kw)
    if kind == "p01w2_bf":
        return p01w2.run_p01w2_basis_free_task(kw)
    if kind == "p01w2_eig_dyn4d":
        return p01w2.run_p01w2_exact_eig_dyn4d_task(kw)
    if kind == "p01w3_dec":
        return p02.run_p01w3_dec_task(kw)
    if kind == "p03a_multispin":
        return p01.run_p03a_multispin_task(kw)
    if kind == "p03a_w2":
        return p01w2.run_p03a_w2_task(kw)
    if kind == "p03b_holdom":
        return p02.run_p03b_holdom_task(kw)
    if kind == "p02_majorana":
        return p02.run_p02_majorana_scan_task(kw)
    if kind == "p02_ng_window":
        return p02.run_p02_ng_window_task(kw)
    if kind == "p04_su3_theta":
        return p01.run_p04_su3_theta_task(kw)
    if kind == "p04_kd_chiral":
        return p01.run_p04_chiral_suppression_task(kw)
    if kind == "p04w2_cool_su3":
        return p01w2.run_p04w2_cooled_su3_task(kw)
    if kind == "p04w2_cool_kd":
        return p01w2.run_p04w2_cooled_kd_chiral_task(kw)
    if kind == "p05_wep":
        return p02.run_p05_wep_binding_task(kw)
    if kind == "p05_bmv":
        return p02.run_p05_bmv_foam_task(kw)
    raise ValueError(f"Unknown Track 3 job kind: {kind}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 3 Real-World Phenomenology Sweep Runner")
    ap.add_argument("--profile", required=True, choices=["pheno-001", "pheno-001-wave2", "pheno-002"])
    ap.add_argument("--sweep-id", default=None)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only-cal", action="store_true")
    args = ap.parse_args()

    sweep_id = args.sweep_id or args.profile
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_keys(args.ledger)

    print(f"=== Track 3 Sweep Runner | profile={args.profile} | sweep_id={sweep_id} | workers={args.workers} ===", flush=True)
    print(f"  Ledger: {args.ledger} ({len(existing)} existing keys)", flush=True)
    t_start = time.monotonic()

    cal_pass = _run_calibrations(args.profile, sweep_id, args.ledger, existing, args.force)
    print(f"  Calibration summary: {cal_pass}", flush=True)
    if args.only_cal:
        return 0 if all(cal_pass.values()) else 2

    if not all(cal_pass.values()):
        print("  ABORT: One or more mandatory calibration gates FAILED!", flush=True)
        return 2

    if args.profile == "pheno-001":
        jobs = _build_jobs_pheno001(sweep_id, existing, cal_pass, args.force)
    elif args.profile == "pheno-001-wave2":
        jobs = _build_jobs_pheno001_wave2(sweep_id, existing, cal_pass, args.force)
    else:
        jobs = _build_jobs_pheno002(sweep_id, existing, cal_pass, args.force)
    print(f"  Queued new jobs: {len(jobs)}", flush=True)
    if not jobs:
        print("  Nothing new to run (all keys present in ledger).", flush=True)
        return 0

    verdicts: Counter[str] = Counter()
    cpu_tot = 0.0
    with args.ledger.open("a", encoding="utf-8") as fh:
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(_run_one_job, j) for j in jobs]
            for done_i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                _write_record(fh, rec, existing)
                verdicts[rec["falsification_verdict"]] += 1
                cpu_tot += float(rec.get("elapsed_s", 0.0))
                print(
                    f"  [{done_i:02d}/{len(jobs):02d}] {rec['exp_id']} | {rec['name']} -> "
                    f"{rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s) status={rec['status']}",
                    flush=True,
                )

    wall = time.monotonic() - t_start
    print(
        f"=== DONE {sweep_id} | wall={wall:.1f}s | cpu={cpu_tot:.1f}s | verdicts={dict(verdicts)} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
