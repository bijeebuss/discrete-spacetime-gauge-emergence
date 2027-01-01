#!/usr/bin/env python3
"""Track 2 (`simulations/norm/`) — Reusable, Resumable Multi-Core Coupling-Normalization Sweep Runner.

Completely isolated from Track 1's ledger (`data/ledgers/gauge_results.jsonl`),
while importing `simulations/gauge_lib/` solvers read-only.

Run inside Docker (zero host installs; single-threaded BLAS):
  docker run --rm -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -v "$PWD:/workspace" discrete-spacetime-sim:v1 \
    python3 /workspace/simulations/norm/norm_sweep.py --profile norm-001 --workers 8 \
      --ledger /workspace/repro_out/norm_results.jsonl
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
sys.path.insert(0, str(WORKSPACE / "simulations" / "norm"))

from gauge_lib import common as cm  # noqa: E402
from sweeps import exp_norm001 as n01  # noqa: E402
from sweeps import exp_norm002 as n02  # noqa: E402
from sweeps import exp_norm003 as n03  # noqa: E402
from sweeps import exp_norm004 as n04  # noqa: E402

DEFAULT_LEDGER = WORKSPACE / "data" / "ledgers" / "norm_results.jsonl"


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
    if profile in ("norm-001", "norm-001-wave2"):
        gates = [
            ("cal_n01_sm_coupling_ratios_g01", "n01_sm_coupling_ratios", "n01_sm_ratios_calibration_gate_v2_n01", n01.run_n01_calibration),
            ("cal_n02_mpp_ensembles_g01", "n02_mpp_attractor", "n02_mpp_calibration_gate_v2_n01", n01.run_n02_calibration),
            ("cal_n03_wz_stiffness_rigidity_g01", "n03_wz_stiffness_rigidity", "n03_wz_rigidity_calibration_gate_n01", n01.run_n03_calibration),
        ]
    elif profile in ("norm-002", "norm-002-wave2"):
        gates = [
            ("cal_n04_foliation_invariance_g02", "n04_foliation_invariance", "n04_foliation_calibration_gate_v4_n02", n02.run_n04_calibration),
            ("cal_n05_gravity_asymptotic_safety_g02", "n05_asymptotic_safety_flow", "n05_gravity_as_calibration_gate_n02", n02.run_n05_calibration),
            ("cal_n01b_probe_coev_sm_g02", "n01b_sm_weak_coev_ratios", "n01b_probe_coev_calibration_gate_v3_n02", n02.run_n01b_calibration),
        ]
    elif profile in ("norm-003", "norm-003-wave2"):
        gates = [
            ("cal_n08_nonabelian_grav_and_bz_g03", "n08_nonabelian_grav_and_bz", "n08_nonabelian_grav_bz_calibration_gate_v2_n03", n03.run_n08_calibration),
            ("cal_n09_extensive_constraint_origin_g03", "n09_extensive_constraint_origin", "n09_extensive_constraint_calibration_gate_v2_n03", n03.run_n09_calibration),
            ("cal_n01c_q6_coev_and_running_g03", "n01c_q6_coev_and_sin2_running", "n01c_q6_coev_running_calibration_gate_v2_n03", n03.run_n01c_calibration),
        ]
    elif profile in ("norm-004", "norm-004-wave2"):
        gates = [
            ("cal_n10_pv_su2_su3_hmc_g04", "n10_pv_conformal_step_scaling", "n10_pv_conformal_calibration_gate_v3_n04", n04.run_n10_calibration),
            ("cal_n11_spectral_action_and_entanglement_g04", "n11_spectral_action_and_entanglement", "n11_spectral_entanglement_calibration_gate_v3_n04", n04.run_n11_calibration),
            ("cal_n12_three_group_gqw_g04", "n12_three_group_gqw_running", "n12_three_group_gqw_calibration_gate_n04", n04.run_n12_calibration),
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
                    f"({rec['elapsed_s']:.1f}s) controls={rec.get('controls', {})}",
                    flush=True,
                )
            cal_pass[exp_id] = all_ok
    return cal_pass


def _build_jobs_norm001(
    sweep_id: str,
    existing: set[tuple[str, str, str]],
    cal_pass: dict[str, bool],
    force: bool,
) -> list[tuple[str, dict[str, Any]]]:
    """Wave 1 (`norm-001`) sharded across 20 cores — LONGEST jobs queued FIRST so zero single-core stragglers!"""
    jobs: list[tuple[str, dict[str, Any]]] = []

    def _add(rk: str, exp_id: str, stag: str, kind: str, kw: dict[str, Any]) -> None:
        if force or (rk, exp_id, stag) not in existing:
            kw["sweep_id"] = sweep_id
            kw["calibration_passed"] = cal_pass.get(exp_id, True)
            jobs.append((kind, kw))

    # --- Longest jobs FIRST: N01 Live 5-Multiplet SM HMC (L=3 T=4 Freudenthal & local_strict, N_gen=4,3,2 + mass-split) ---
    for ng in (4, 3, 2):
        for topo in ("freudenthal_L3", "local_strict_L3"):
            rk = f"n01_live_sm_coupled_{topo}_Ng{ng}_m38"
            _add(rk, "n01_sm_coupling_ratios", "n01_live_sm_hmc_coupled_n01", "n01_live_sm", {
                "topo_tag": topo, "n_gen": ng, "m_q": 0.38, "m_l": 0.38, "n_warm": 16, "n_meas": 36, "mode_tag": "coupled",
            })
    # Heavier mass m=0.55 & quark/lepton mass-splitting (m_q=0.50, m_l=0.28) on BOTH Freudenthal & local_strict
    for topo in ("freudenthal_L3", "local_strict_L3"):
        _add(f"n01_live_sm_coupled_{topo}_Ng3_m55", "n01_sm_coupling_ratios", "n01_live_sm_hmc_coupled_n01", "n01_live_sm", {
            "topo_tag": topo, "n_gen": 3, "m_q": 0.55, "m_l": 0.55, "n_warm": 16, "n_meas": 36, "mode_tag": "coupled",
        })
        _add(f"n01_live_sm_coupled_{topo}_Ng3_mq50_ml28", "n01_sm_coupling_ratios", "n01_live_sm_hmc_coupled_n01", "n01_live_sm", {
            "topo_tag": topo, "n_gen": 3, "m_q": 0.50, "m_l": 0.28, "n_warm": 16, "n_meas": 36, "mode_tag": "coupled",
        })
    # Curved non-toroidal S³ T=64 across N_gen=2,3,4 + factorized single-group cross-coupling check!
    for ng in (4, 3, 2):
        _add(f"n01_live_sm_coupled_S3_T64_Ng{ng}_m38", "n01_sm_coupling_ratios", "n01_live_sm_hmc_coupled_n01", "n01_live_sm", {
            "topo_tag": "S3_T64", "n_gen": ng, "m_q": 0.38, "m_l": 0.38, "n_warm": 18, "n_meas": 42, "mode_tag": "coupled",
        })
    _add("n01_live_sm_factorized_local_strict_L3_Ng3_m38", "n01_sm_coupling_ratios", "n01_live_sm_hmc_factorized_n01", "n01_live_sm", {
        "topo_tag": "local_strict_L3", "n_gen": 3, "m_q": 0.38, "m_l": 0.38, "n_warm": 16, "n_meas": 36, "mode_tag": "factorized",
    })
    # 3-seed spatial-rewired HMC nulls for local_strict L=3 Ng=3 m=0.38
    for ns in range(3):
        _add(f"n01_live_sm_coupled_local_strict_L3_Ng3_m38_nulls{ns}", "n01_sm_coupling_ratios", "n01_live_sm_hmc_coupled_n01", "n01_live_sm", {
            "topo_tag": "local_strict_L3", "n_gen": 3, "m_q": 0.38, "m_l": 0.38, "is_rewired_null": True, "null_seed": ns,
            "n_warm": 14, "n_meas": 30, "mode_tag": "coupled",
        })

    # --- N02 Extensive Slush (longest large-volume first!) + Live GC (U, N_f) + GC (U, β) ---
    for kind, grp, L, T, gam, nth, nms in (
        ("local_strict", "U1",  5, 6, 80.0, 180, 260),
        ("local_strict", "SU2", 4, 5, 70.0, 140, 200),
        ("torus4d",      "U1",  5, 5, 80.0, 180, 260),
        ("local_strict", "U1",  4, 5, 70.0, 180, 260),
        ("unreg_rough",  "U1",  4, 5, 70.0, 180, 260),
        ("local_strict", "U1",  3, 4, 60.0, 180, 260),
    ):
        _add(f"n02_slush_{grp}_{kind}_L{L}_T{T}", "n02_mpp_attractor", "n02_extensive_slush_pinning_n01", "n02_slush", {
            "kind": kind, "group": grp, "L": L, "T": T, "gamma": gam, "n_therm": nth, "n_meas": nms,
        })
    for topo in ("S3_T64", "S3_T48"):
        _add(f"n02_gc_nf_live_{topo}", "n02_mpp_attractor", "n02_gc_nf_live_runaway_n01", "n02_gc_nf", {"topo_tag": topo})
    for kind, L, T in (("local_strict", 5, 6), ("local_strict", 4, 5), ("local_strict", 3, 4), ("torus4d", 5, 5)):
        _add(f"n02_gc_beta_{kind}_L{L}_T{T}", "n02_mpp_attractor", "n02_gc_beta_runaway_n01", "n02_gc_beta", {
            "kind": kind, "L": L, "T": T,
        })

    # --- N03 Zero-Fiber Wilczek-Zee Stiffness Rigidity (3D, 2D, and Zero-Param B20) ---
    _add("n03_gn3d_rigidity_reg_T3_L4", "n03_wz_stiffness_rigidity", "n03_wz_stiffness_rigidity_3d_n01", "n03_gn3d", {
        "geom": "reg_T3", "L": 4, "g_list": [5.6, 6.0, 6.8],
    })
    _add("n03_gn3d_rigidity_reg_T3_L3", "n03_wz_stiffness_rigidity", "n03_wz_stiffness_rigidity_3d_n01", "n03_gn3d", {
        "geom": "reg_T3", "L": 3, "g_list": [5.5, 6.0, 6.8, 7.6],
    })
    _add("n03_gn3d_rigidity_local_strict_T3_L3", "n03_wz_stiffness_rigidity", "n03_wz_stiffness_rigidity_3d_n01", "n03_gn3d", {
        "geom": "local_strict_T3", "L": 3, "g_list": [5.5, 6.0, 6.8, 7.6],
    })
    _add("n03_gn2d_rigidity_reg_T2_L14_g2", "n03_wz_stiffness_rigidity", "n03_wz_stiffness_rigidity_2d_n01", "n03_gn2d", {
        "geom": "reg_T2", "L": 14, "g_list": [5.0, 6.2],
    })
    _add("n03_gn2d_rigidity_reg_T2_L12_g5", "n03_wz_stiffness_rigidity", "n03_wz_stiffness_rigidity_2d_n01", "n03_gn2d", {
        "geom": "reg_T2", "L": 12, "g_list": [4.4, 4.8, 5.0, 5.8, 6.8],
    })
    _add("n03_gn2d_rigidity_irreg_57_T2_L12_g5", "n03_wz_stiffness_rigidity", "n03_wz_stiffness_rigidity_2d_n01", "n03_gn2d", {
        "geom": "irreg_57_T2", "L": 12, "g_list": [4.4, 4.8, 5.0, 5.8, 6.8],
    })
    _add("n03_gn2d_rigidity_reg_T2_L10_g5", "n03_wz_stiffness_rigidity", "n03_wz_stiffness_rigidity_2d_n01", "n03_gn2d", {
        "geom": "reg_T2", "L": 10, "g_list": [4.4, 4.8, 5.0, 5.8, 6.8],
    })
    for rtag in ("freudenthal", "local_strict", "pachner_2rule"):
        _add(f"n03_harm_b20_scaling_{rtag}", "n03_wz_stiffness_rigidity", "n03_zero_param_harmonic_scaling_n01", "n03_b20", {
            "rule_tag": rtag, "L_list": [3, 4, 5],
        })

    # --- N01 Exact Background-Field & Pure-Wilson Lookups (fast!) ---
    _add("n01_bf_exact_torus_family", "n01_sm_coupling_ratios", "n01_bf_exact_ratios_n01", "n01_bf", {
        "topo_list": ["freudenthal_L3", "local_strict_L3", "pachner_2rule_L3", "unreg_rough_L3"], "tag": "torus_family",
    })
    _add("n01_bf_exact_curved_family", "n01_sm_coupling_ratios", "n01_bf_exact_ratios_n01", "n01_bf", {
        "topo_list": ["S3_T64", "RP3_T76"], "tag": "curved_family",
    })
    for topo in ("freudenthal_L3", "local_strict_L3", "S3_T64"):
        _add(f"n01_wilson_lookup_{topo}", "n01_sm_coupling_ratios", "n01_pure_wilson_adj_lookup_n01", "n01_lookup", {"topo_tag": topo})

    return jobs


def _dispatch_worker(job: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    kind, kw = job
    if kind == "n01_bf":
        return n01.run_n01_bf_exact_scan_task(**kw)
    if kind == "n01_lookup":
        return n01.run_n01_pure_wilson_lookup_task(**kw)
    if kind == "n01_live_sm":
        return n01.run_n01_live_sm_hmc_task(**kw)
    if kind == "n02_gc_beta":
        return n01.run_n02_gc_beta_runaway_task(**kw)
    if kind == "n02_gc_nf":
        return n01.run_n02_gc_nf_live_runaway_task(**kw)
    if kind == "n02_slush":
        return n01.run_n02_extensive_slush_task(**kw)
    if kind == "n03_gn2d":
        return n01.run_n03_gn2d_rigidity_task(**kw)
    if kind == "n03_gn3d":
        return n01.run_n03_gn3d_rigidity_task(**kw)
    if kind == "n03_b20":
        return n01.run_n03_harmonic_b20_scaling_task(**kw)
    if kind.startswith(("n10_", "n11", "n12_")):
        if hasattr(n04, "dispatch_wave2") and kind.endswith("_w2"):
            return n04.dispatch_wave2(kind, kw)
        return n04.dispatch_norm004(kind, kw)
    if kind.startswith(("n08", "n09", "n01c_")):
        if hasattr(n03, "dispatch_wave2") and kind.endswith("_w2"):
            return n03.dispatch_wave2(kind, kw)
        return n03.dispatch_norm003(kind, kw)
    if kind.startswith(("n04_", "n05_", "n01b_")):
        if hasattr(n02, "dispatch_wave2") and kind.endswith("_w2"):
            return n02.dispatch_wave2(kind, kw)
        return n02.dispatch_norm002(kind, kw)
    if hasattr(n01, "dispatch_wave2"):
        return n01.dispatch_wave2(kind, kw)
    raise ValueError(f"Unknown job kind: {kind}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Track 2 Parameter-Free Normalization Sweep Runner")
    ap.add_argument("--profile", required=True, choices=["norm-001", "norm-001-wave2", "norm-002", "norm-002-wave2", "norm-003", "norm-003-wave2", "norm-004", "norm-004-wave2"])
    ap.add_argument("--sweep-id", default=None)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--cal-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    sweep_id = args.sweep_id or args.profile.split("-wave")[0]
    ledger_path = Path(args.ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_keys(ledger_path)

    print(f"=== Track 2 Sweep Runner: profile={args.profile} sweep_id={sweep_id} workers={args.workers} ===", flush=True)
    print(f"Ledger: {ledger_path} ({len(existing)} existing unique keys)", flush=True)

    cal_pass = _run_calibrations(args.profile, sweep_id, ledger_path, existing, args.force)
    if args.cal_only:
        print(f"Calibration-only mode done. cal_pass={cal_pass}", flush=True)
        if not all(cal_pass.values()):
            sys.exit(1)
        return

    if not all(cal_pass.values()):
        print(f"ERROR: One or more mandatory calibration gates FAILED: {cal_pass}. Aborting production!", flush=True)
        sys.exit(1)

    if args.profile == "norm-001":
        jobs = _build_jobs_norm001(sweep_id, existing, cal_pass, args.force)
    elif args.profile == "norm-001-wave2":
        jobs = n01.build_jobs_norm001_wave2(sweep_id, existing, cal_pass, args.force)
    elif args.profile == "norm-002":
        jobs = n02.build_jobs_norm002_wave1(sweep_id, existing, cal_pass, args.force)
    elif args.profile == "norm-002-wave2":
        jobs = n02.build_jobs_norm002_wave2(sweep_id, existing, cal_pass, args.force)
    elif args.profile == "norm-003":
        jobs = n03.build_jobs_norm003_wave1(sweep_id, existing, cal_pass, args.force)
    elif args.profile == "norm-003-wave2":
        jobs = n03.build_jobs_norm003_wave2(sweep_id, existing, cal_pass, args.force)
    elif args.profile == "norm-004":
        jobs = n04.build_jobs_norm004_wave1(sweep_id, existing, cal_pass, args.force)
    elif args.profile == "norm-004-wave2":
        jobs = n04.build_jobs_norm004_wave2(sweep_id, existing, cal_pass, args.force)
    else:
        jobs = []

    by_kind = Counter(j[0] for j in jobs)
    print(f"\n[{sweep_id}] Queued new jobs: {len(jobs)}", flush=True)
    for k, cnt in sorted(by_kind.items()):
        print(f"  - {k:24s}: {cnt}", flush=True)

    if not jobs:
        print("All requested (rule_key, exp_id, scale_tag) tasks are already in ledger. Exiting cleanly.", flush=True)
        return

    t0 = time.monotonic()
    done = 0
    verdicts = Counter()
    total_cpu_s = 0.0

    with ledger_path.open("a", encoding="utf-8") as fh:
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {ex.submit(_dispatch_worker, j): j for j in jobs}
            for fut in as_completed(futs):
                kind, kw = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    rec = cm.make_record(
                        sweep_id=sweep_id, exp_id=kind, rule_key=f"crash_{kind}", name=f"crash_{kind}",
                        signature=str(kw), scale_tag="worker_crash", status="error",
                        calibration_passed=False, controls={}, metrics={"error": str(exc)},
                        falsification_verdict="INCONCLUSIVE", elapsed_s=0.0,
                    )
                _write_record(fh, rec, existing)
                done += 1
                total_cpu_s += float(rec.get("elapsed_s", 0.0))
                verdicts[(rec["exp_id"], rec["falsification_verdict"])] += 1
                dt = time.monotonic() - t0
                print(
                    f"  progress: {done}/{len(jobs)} in {dt:.1f}s (cpu={total_cpu_s:.1f}s) | "
                    f"{rec['exp_id']}:{rec['name']} -> {rec['falsification_verdict']} ({rec['elapsed_s']:.1f}s)",
                    flush=True,
                )

    print(f"\nCompleted {done} jobs in {time.monotonic() - t0:.1f}s wall ({total_cpu_s:.1f}s CPU / {total_cpu_s/3600.0:.2f} CPU-h).", flush=True)
    print("Verdict Summary:", flush=True)
    for (ei, vd), cnt in sorted(verdicts.items()):
        print(f"  {ei:30s} | {vd:18s}: {cnt}", flush=True)


if __name__ == "__main__":
    main()
