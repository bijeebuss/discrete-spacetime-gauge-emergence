"""Experiment 2 (`exp2_branchial_rg_flow`):
Coarse-graining RG flow of branchial-to-spatial spectral & entanglement stiffness ratios
across beam caps {100, 250, 500} and Voronoi coarse-graining radii k=1..4."""
from __future__ import annotations

import math
import time
from typing import Any

import hgevolve as hg
import networkx as nx
import numpy as np
from scipy.optimize import curve_fit
from scipy.sparse.linalg import eigsh

from . import common as cm

EXP2_RULES = [
    # 11 high-reconvergence rules from results.jsonl
    "wm1544", "wm1333", "wm1368", "wm1477", "wm1433", "wm1172",
    "wm2892", "wm2936", "wm1794", "wm1316", "wm1824",
    # 4 low-reconvergence bounded 3D rules
    "rand23_bowtie_vtx_18", "simp23_bowtie1", "wm1446", "wm1158",
    # 5 proven-confluent controls
    "conf_c1", "conf_c2", "conf_c3", "conf_bary2d", "wm271",
]


def _fiedler_lambda2(G: nx.Graph) -> float:
    Gcc = cm.largest_cc(G)
    n = Gcc.number_of_nodes()
    if n < 3:
        return 0.0
    L = nx.laplacian_matrix(Gcc).astype(np.float64)
    try:
        if n <= 300:
            ev = np.linalg.eigvalsh(L.toarray())
        else:
            ev = eigsh(L, k=min(6, n - 1), sigma=1e-5, which="LM", return_eigenvectors=False, maxiter=2500)
        pos = np.sort(ev[ev > 1e-7])
        return float(pos[0]) if len(pos) > 0 else 0.0
    except Exception:
        return 0.0


def _coarse_grain_lap_flow(G_B: nx.Graph, G_S: nx.Graph, max_k: int = 4) -> dict[str, Any]:
    """Compute Fiedler spectral stiffness ratio R_Lap(k) = lambda2(L_B^(k)) / lambda2(L_S^(k))
    under Voronoi coarse-graining k=1..max_k plus discrete beta function & log-running fit."""
    G_Bc = cm.largest_cc(G_B)
    G_Sc = cm.largest_cc(G_S)
    if G_Bc.number_of_nodes() < 6 or G_Sc.number_of_nodes() < 6:
        return {"valid": False, "ratios": {}, "betas": {}, "log_r2": 0.0}

    dd_B = cm.all_pairs_dist(G_Bc)
    dd_S = cm.all_pairs_dist(G_Sc)

    ratios: dict[int, float] = {}
    # k=0 is un-coarse-grained base graphs
    lB0 = _fiedler_lambda2(G_Bc)
    lS0 = _fiedler_lambda2(G_Sc)
    if lB0 > 1e-8 and lS0 > 1e-8:
        ratios[0] = lB0 / lS0

    for k in range(1, max_k + 1):
        cB = cm.find_separating_net(G_Bc, k=k, dist_data=dd_B)
        _, B_B = cm.find_neighborhood_tiling(G_Bc, cB, dist_data=dd_B)
        cS = cm.find_separating_net(G_Sc, k=k, dist_data=dd_S)
        _, B_S = cm.find_neighborhood_tiling(G_Sc, cS, dist_data=dd_S)
        if B_B.number_of_nodes() < 4 or B_S.number_of_nodes() < 4:
            break
        lB = _fiedler_lambda2(B_B)
        lS = _fiedler_lambda2(B_S)
        if lB > 1e-8 and lS > 1e-8:
            ratios[k] = float(lB / lS)

    ks = sorted(k for k in ratios if k >= 1)
    betas: dict[str, float] = {}
    for i in range(len(ks) - 1):
        k1, k2 = ks[i], ks[i + 1]
        betas[f"{k1}->{k2}"] = round((ratios[k2] - ratios[k1]) / math.log(k2 / k1), 5)

    # Fit logarithmic running X^-1(k) = a - b ln(k) across available k >= 1
    log_r2 = 0.0
    log_slope = 0.0
    if len(ks) >= 3:
        xs = np.log(np.array(ks, dtype=float))
        ys = np.array([1.0 / max(ratios[k], 1e-9) for k in ks], dtype=float)
        sl, ic = np.polyfit(xs, ys, 1)
        pred = ic + sl * xs
        ss_res = float(np.sum((ys - pred) ** 2))
        ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
        log_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
        log_slope = float(-sl)

    # Check contraction |beta(k)| -> 0
    beta_vals = [abs(v) for v in betas.values()]
    beta_contracting = len(beta_vals) >= 2 and beta_vals[-1] < beta_vals[0] and beta_vals[-1] < 0.25

    return {
        "valid": len(ratios) >= 2,
        "ratios": {str(k): round(v, 5) for k, v in ratios.items()},
        "betas": betas,
        "beta_final_abs": round(beta_vals[-1], 5) if beta_vals else None,
        "beta_contracting": beta_contracting,
        "log_r2": round(log_r2, 4),
        "log_slope": round(log_slope, 5),
    }


def _fit_overlap_decay(overlap_by_dist: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Compare power-law d_B^(-eta) vs exponential exp(-d_B/xi) on OverlapByBranchialDistance."""
    pts = []
    for d_key, stat in sorted(overlap_by_dist.items(), key=lambda kv: int(kv[0])):
        d = int(d_key)
        m = stat.get("Mean") if isinstance(stat, dict) else None
        if d >= 1 and m is not None and m > 1e-6:
            pts.append((float(d), float(m)))
    if len(pts) < 4:
        return {"valid": False, "delta_aic_exp_minus_pow": 0.0, "eta": 0.0, "xi": 0.0}

    ds = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)
    n = len(ds)

    try:
        popt_p, _ = curve_fit(lambda x, a, eta: a * (x ** (-eta)), ds, ys, p0=[ys[0], 1.0], bounds=([0, 0], [10, 15]), maxfev=3000)
        rss_p = max(float(np.sum((ys - popt_p[0] * (ds ** (-popt_p[1]))) ** 2)), 1e-15)
        aic_p = n * math.log(rss_p / n) + 4.0
        eta = float(popt_p[1])
    except Exception:
        aic_p, eta = 1e9, 0.0

    try:
        popt_e, _ = curve_fit(lambda x, a, xi: a * np.exp(-x / xi), ds, ys, p0=[ys[0], 2.0], bounds=([0, 0.05], [10, 200]), maxfev=3000)
        rss_e = max(float(np.sum((ys - popt_e[0] * np.exp(-ds / popt_e[1])) ** 2)), 1e-15)
        aic_e = n * math.log(rss_e / n) + 4.0
        xi = float(popt_e[1])
    except Exception:
        aic_e, xi = 1e9, 0.0

    return {
        "valid": True,
        "n_dists": n,
        "eta": round(eta, 4),
        "xi": round(xi, 4),
        "delta_aic_exp_minus_pow": round(aic_e - aic_p, 3),
        "curve": [[int(d), round(y, 4)] for d, y in pts[:12]],
    }


def _branchial_graph_from_result(res: Any, last_ss: dict[str, Any]) -> nx.Graph:
    """Reconstruct branchial graph at final step from branchial_state_edges or StateOverlap matrix."""
    G_B = nx.Graph()
    # Try StateMatrices StateOverlap first (exact final-step slice!)
    sm = last_ss.get("StateMatrices") or {}
    st_ids = sm.get("States") or []
    ov_mat = sm.get("StateOverlap")
    if st_ids and ov_mat is not None:
        arr = np.asarray(ov_mat, dtype=float)
        n = len(st_ids)
        for i in range(n):
            G_B.add_node(i)
        if arr.ndim == 2 and arr.shape[0] == n:
            # Threshold at median positive overlap to extract sparse branchial neighborhood graph
            tri = arr[np.triu_indices(n, k=1)]
            pos = tri[tri > 1e-6]
            thr = float(np.quantile(pos, 0.60)) if len(pos) > 0 else 0.0
            for i in range(n):
                for j in range(i + 1, n):
                    if arr[i, j] >= max(thr, 1e-6):
                        G_B.add_edge(i, j, weight=float(arr[i, j]))
    # Augment with direct branchial_state_edges if available and sparse
    if G_B.number_of_edges() < 4 and getattr(res, "branchial_state_edges", None) is not None:
        try:
            for row in res.branchial_state_edges.array:
                if len(row) >= 2 and int(row[0]) != int(row[1]):
                    G_B.add_edge(int(row[0]), int(row[1]))
        except Exception:
            pass
    return G_B


def run_exp2_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Calibration: identical Cartesian grids G_{10x10} vs G_{10x10} must yield R_Lap(k) == 1.0 and beta == 0."""
    t0 = time.monotonic()
    G1 = cm.make_torus_graph((12, 12))
    G2 = cm.make_torus_graph((12, 12))
    flow = _coarse_grain_lap_flow(G1, G2, max_k=3)
    b_abs = flow.get("beta_final_abs")
    cal_ok = flow["valid"] and (b_abs is not None and b_abs < 1e-6)
    return [cm.make_record(
        sweep_id=sweep_id,
        exp_id="exp2_branchial_rg_flow",
        rule_key="cal_grid_product_12x12",
        name="cal_grid_product_12x12",
        signature="calibration_grid",
        scale_tag="k1to3_exact_fixed_point",
        status="ok",
        calibration_passed=cal_ok,
        controls={"expected_ratio": 1.0, "expected_beta": 0.0},
        metrics=flow,
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp2_task(rule_entry: dict[str, Any], steps: int, sweep_id: str) -> dict[str, Any]:
    t0 = time.monotonic()
    scale_tag = f"steps{steps}_caps100_250_500"
    hg_lhs = [[f"v{a}" for a in e] for e in rule_entry["lhs"]]
    hg_rhs = [[f"v{a}" for a in e] for e in rule_entry["rhs"]]

    cap_results: dict[int, dict[str, Any]] = {}
    last_G_B: nx.Graph | None = None
    last_decay: dict[str, Any] = {"valid": False, "delta_aic_exp_minus_pow": 0.0}

    try:
        for cap in (100, 250, 500):
            res = hg.evolve(
                (hg_lhs, hg_rhs),
                rule_entry["init_condition"],
                steps,
                data=["step_statistics", "branchial_state_edges"],
                canonicalize_states="Automatic",
                max_states_per_step=cap,
                max_successor_states_per_parent=25,
                step_statistics_measures=["VolumeGrowth", "EdgeCurvature"],
                step_statistics_branchial="all",
                step_statistics_matrices=["StateOverlap", "StateEdgeMutualInformation"],
                step_statistics_matrix_limit=30_000_000,
                threads=1,
            )
            ss = res.step_statistics
            if not ss:
                continue
            # Pick last step that has >= 8 raw states (in case rule terminates early)
            chosen = ss[-1]
            for srec in reversed(ss):
                if srec.get("RawStates", 0) >= 8:
                    chosen = srec
                    break
            inv = chosen.get("Invariants", {})
            d_s = float(inv.get("BallDimension", {}).get("Mean") or inv.get("WolframHausdorffDimension", {}).get("Mean") or 1.0)
            d_b = float(chosen.get("BranchialDimension") or 0.0)
            k_s = float(inv.get("OllivierRicciCurvature", {}).get("Mean") or 0.0)
            mi_mean = float(chosen.get("StateMutualInformation", {}).get("Mean") or 0.0)
            ov_mean = float(chosen.get("StateOverlap", {}).get("Mean") or 0.0)
            rho_d = d_b / max(d_s, 0.25)

            cap_results[cap] = {
                "step": int(chosen.get("Step", steps)),
                "raw_states": int(chosen.get("RawStates", 0)),
                "classes": int(chosen.get("Classes", 0)),
                "d_spatial": round(d_s, 4),
                "d_branchial": round(d_b, 4),
                "rho_d": round(rho_d, 4),
                "kappa_spatial": round(k_s, 4),
                "mi_mean": round(mi_mean, 5),
                "overlap_mean": round(ov_mean, 5),
            }
            if cap == 500 or (cap == 250 and 500 not in cap_results):
                last_G_B = _branchial_graph_from_result(res, chosen)
                last_decay = _fit_overlap_decay(chosen.get("OverlapByBranchialDistance") or {})

        if not cap_results or last_G_B is None or last_G_B.number_of_nodes() < 6:
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp2_branchial_rg_flow",
                rule_key=rule_entry["rule_key"], name=rule_entry["name"],
                signature=rule_entry["signature"], scale_tag=scale_tag,
                status="degenerate_small_branchial", calibration_passed=True,
                controls={}, metrics={"cap_results": cap_results},
                falsification_verdict="CLEAN_NEGATIVE", elapsed_s=time.monotonic() - t0,
            )

        # Representative spatial hypergraph at matched scale (~200-350 vertices) for Voronoi RG flow
        sys_s = cm.evolve_to_vertices(rule_entry, 320)
        G_S = cm.largest_cc(cm.hypergraph_to_2section(sys_s.final_state))
        rg_flow = _coarse_grain_lap_flow(last_G_B, G_S, max_k=4)

        # Null: degree-preserving rewired branchial graph (x6)
        rw_r0, rw_log_r2 = [], []
        for s in range(6):
            G_Brw = cm.rewire_degree_preserving(last_G_B, seed=300 + s, nswap_mult=2.5)
            fl_rw = _coarse_grain_lap_flow(G_Brw, G_S, max_k=3)
            if fl_rw["valid"] and "1" in fl_rw["ratios"]:
                rw_r0.append(fl_rw["ratios"]["1"])
                rw_log_r2.append(fl_rw["log_r2"])

        # Beam-cap sensitivity between 250 and 500 on rho_d and mi_mean
        c250 = cap_results.get(250, {})
        c500 = cap_results.get(500, {})
        sens_rho = abs(c500.get("rho_d", 0.0) - c250.get("rho_d", 0.0)) / max(abs(c500.get("rho_d", 0.0)), 0.05)
        sens_mi = abs(c500.get("mi_mean", 0.0) - c250.get("mi_mean", 0.0)) / max(abs(c500.get("mi_mean", 0.0)), 1e-4)
        beam_sens = max(sens_rho, sens_mi)

        # Branchial vs spatial curvature ratio at cap 500
        or_B = cm.fast_ollivier_ricci_summary(cm.largest_cc(last_G_B), max_edges=180)
        k_s_500 = c500.get("kappa_spatial", 0.0)
        rho_kappa = or_B["mean"] / (abs(k_s_500) + 0.1)

        r1_val = float(rg_flow["ratios"].get("1", 0.0)) if rg_flow["valid"] else 0.0
        rw_m = float(np.mean(rw_r0)) if rw_r0 else 0.0
        rw_s = max(float(np.std(rw_r0)), 1e-4) if rw_r0 else 1.0
        z_vs_rw = (r1_val - rw_m) / rw_s

        # Falsification gate (exact Section 4.3 criteria)
        rg_signal = (
            beam_sens < 0.10
            and rg_flow["valid"]
            and (rg_flow["beta_contracting"] or rg_flow["log_r2"] > 0.90)
            and last_decay.get("delta_aic_exp_minus_pow", 0.0) > 10.0
            and abs(z_vs_rw) > 3.0
        )
        clean_neg = (
            beam_sens > 0.25
            or (not rg_flow["valid"])
            or (abs(z_vs_rw) < 2.0 and last_decay.get("delta_aic_exp_minus_pow", 0.0) <= 2.0)
        )
        if rg_signal:
            verdict = "STRUCTURAL_SIGNAL"
        elif clean_neg:
            verdict = "CLEAN_NEGATIVE"
        else:
            verdict = "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id,
            exp_id="exp2_branchial_rg_flow",
            rule_key=rule_entry["rule_key"],
            name=rule_entry["name"],
            signature=rule_entry["signature"],
            scale_tag=scale_tag,
            status="ok",
            calibration_passed=True,
            controls={
                "rewired_null_mean": round(rw_m, 5),
                "rewired_null_std": round(rw_s, 5),
                "z_score_vs_null": round(z_vs_rw, 3),
                "beam_cap_sensitivity_250_500": round(beam_sens, 4),
            },
            metrics={
                "branchial_nodes": last_G_B.number_of_nodes(),
                "branchial_edges": last_G_B.number_of_edges(),
                "spatial_nodes": G_S.number_of_nodes(),
                "cap_results": cap_results,
                "rg_flow": rg_flow,
                "overlap_decay": last_decay,
                "or_branchial_mean": round(or_B["mean"], 4),
                "rho_kappa": round(rho_kappa, 4),
                "beam_sens_rho_d": round(sens_rho, 4),
                "beam_sens_mi": round(sens_mi, 4),
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp2_branchial_rg_flow",
            rule_key=rule_entry["rule_key"], name=rule_entry["name"],
            signature=rule_entry["signature"], scale_tag=scale_tag,
            status="error", calibration_passed=True,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
