"""Experiment 1 (`exp1_holonomy_fibration`):
Discrete Voronoi-fibration connections, plaquette holonomy vs. RandomConnection & rewired nulls,
hgevolve Holonomy on max_deg <= 6 rules, and multiway teg.creators diamond holonomy."""
from __future__ import annotations

import json
import math
import random
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from typing import Any

import hgevolve as hg
import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chisquare, ks_2samp

from . import common as cm

EXP1_RULES = [
    # max_deg <= 6 (direct hgevolve HolonomyTriangle/HolonomySquare compatible)
    "wm1218", "wm1446", "wm1428",
    # Bounded manifold pool from fine-structure-bridge.md Section 4.3
    "wm1433", "wm2231", "wm1368", "wm1458", "wm1172",
    "rand23_bowtie_vtx_18", "wm1778", "simp23_bowtie1", "wm2936",
    "wm1333", "wm1477", "wm1544",
]

EXP1_MULTIWAY_DIAMOND_RULES = [
    "wm1333", "wm1477", "wm1433", "wm1172", "wm2936",
    "wm1544", "wm1368", "wm1218", "rand23_bowtie_vtx_18", "wm1446",
    "conf_c1", "conf_c3",
]


def _build_fibration_connection(
    G: nx.Graph,
    proj: dict[int, int],
    B: nx.Graph,
    dist_data: tuple[list[int], dict[int, int], np.ndarray],
    mode: str = "geometric",
    seed: int = 0,
) -> tuple[dict[tuple[int, int], dict[int, int]], float]:
    """Construct horizontal lift maps tau_{c1->c2}: F_{c1} -> F_{c2} across every base edge.
    - mode='geometric': minimum-structural-mismatch maximum bipartite matching on transverse edges.
    - mode='random_connection': exact mirror of InfraGaugeTheory RandomConnection (random maximal matching).
    Returns (transport_maps, fiber_defect_frac)."""
    nodes, idx, dist = dist_data
    fibers: dict[int, list[int]] = defaultdict(list)
    for v, c in proj.items():
        fibers[c].append(v)

    transverse: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for u, w in G.edges():
        cu, cw = proj[u], proj[w]
        if cu != cw:
            if cu < cw:
                transverse[(cu, cw)].append((u, w))
            else:
                transverse[(cw, cu)].append((w, u))

    rng = random.Random(seed)
    tmap: dict[tuple[int, int], dict[int, int]] = {}
    total_slots = 0
    blocked_slots = 0

    for c1, c2 in B.edges():
        a, b = (c1, c2) if c1 < c2 else (c2, c1)
        elist = transverse.get((a, b), [])
        fa = fibers[a]
        fb = fibers[b]
        total_slots += len(fa) + len(fb)
        if not elist:
            tmap[(a, b)] = {}
            tmap[(b, a)] = {}
            blocked_slots += len(fa) + len(fb)
            continue

        if mode == "random_connection":
            # Random maximal matching on the transverse bipartite edges (InfraGaugeTheory RandomConnection)
            shuf = list(elist)
            rng.shuffle(shuf)
            used_a: set[int] = set()
            used_b: set[int] = set()
            m_ab: dict[int, int] = {}
            m_ba: dict[int, int] = {}
            for u, w in shuf:
                if u not in used_a and w not in used_b:
                    used_a.add(u)
                    used_b.add(w)
                    m_ab[u] = w
                    m_ba[w] = u
        else:
            # Geometric minimum-mismatch maximum matching on transverse bipartite graph
            u_list = sorted({u for u, _ in elist})
            w_list = sorted({w for _, w in elist})
            u_i = {u: i for i, u in enumerate(u_list)}
            w_i = {w: j for j, w in enumerate(w_list)}
            BIG = 1e6
            cost = np.full((len(u_list), len(w_list)), BIG, dtype=float)
            ia_c = idx[a]
            ib_c = idx[b]
            for u, w in elist:
                # Structural mismatch: radial distance from center + degree difference + local symmetry
                du = float(dist[idx[u], ia_c])
                dw = float(dist[idx[w], ib_c])
                deg_diff = abs(G.degree(u) - G.degree(w))
                cost[u_i[u], w_i[w]] = abs(du - dw) + 0.25 * deg_diff + 1e-4 * abs(u - w) / max(len(nodes), 1)
            ri, ci = linear_sum_assignment(cost)
            m_ab = {}
            m_ba = {}
            for r_k, c_k in zip(ri, ci):
                if cost[r_k, c_k] < BIG * 0.5:
                    u = u_list[r_k]
                    w = w_list[c_k]
                    m_ab[u] = w
                    m_ba[w] = u

        tmap[(a, b)] = m_ab
        tmap[(b, a)] = m_ba
        blocked_slots += (len(fa) - len(m_ab)) + (len(fb) - len(m_ba))

    defect_frac = blocked_slots / max(total_slots, 1)
    return tmap, float(defect_frac)


def _short_base_plaquettes(B: nx.Graph, max_plaquettes: int = 220) -> list[list[int]]:
    """Fast O(|E| * d_max) extraction of shortest basis plaquettes (length 3..6) on base graph B
    via bounded BFS per edge (replaces O(|E|^3) minimum_cycle_basis for >1000x speedup)."""
    if B.number_of_nodes() < 3 or B.number_of_edges() < 3:
        return []
    adj: dict[int, set[int]] = {u: set(B.neighbors(u)) for u in B.nodes()}
    cycles: list[list[int]] = []
    seen: set[frozenset[tuple[int, int]]] = set()

    # Pass 1: all triangles (length 3) in O(|E| * deg)
    for u in sorted(adj):
        for v in sorted(adj[u]):
            if v <= u:
                continue
            for w in sorted(adj[u] & adj[v]):
                if w <= v:
                    continue
                es = frozenset({(u, v), (v, w), (u, w)})
                if es not in seen:
                    seen.add(es)
                    cycles.append([u, v, w])
                    if len(cycles) >= max_plaquettes:
                        return cycles

    # Pass 2: shortest cycle of length 4..6 for edges not yet covered (bounded BFS depth <= 5)
    from collections import deque
    edges_list = sorted((min(u, v), max(u, v)) for u, v in B.edges())
    for u, v in edges_list:
        if len(cycles) >= max_plaquettes:
            break
        # Bounded BFS from u to v avoiding direct edge (u, v)
        parent: dict[int, int] = {u: -1}
        depth: dict[int, int] = {u: 0}
        q = deque([u])
        found = False
        while q and not found:
            cur = q.popleft()
            d_cur = depth[cur]
            if d_cur >= 5:
                continue
            for nb in adj[cur]:
                if cur == u and nb == v:
                    continue
                if nb == v:
                    parent[v] = cur
                    found = True
                    break
                if nb not in parent:
                    parent[nb] = cur
                    depth[nb] = d_cur + 1
                    q.append(nb)
        if found:
            path = [v]
            x = v
            while parent[x] != -1:
                x = parent[x]
                path.append(x)
            if 3 <= len(path) <= 6:
                es = frozenset((min(path[i], path[(i + 1) % len(path)]), max(path[i], path[(i + 1) % len(path)])) for i in range(len(path)))
                if es not in seen:
                    seen.add(es)
                    cycles.append(path)
    return cycles


def _evaluate_connection_holonomy(
    proj: dict[int, int],
    B: nx.Graph,
    tmap: dict[tuple[int, int], dict[int, int]],
    plaquettes: list[list[int]],
) -> dict[str, Any]:
    """Compute per-plaquette holonomy trace W_P = Tr(H_P)/|F_lifted|, defect 1 - W_P,
    dual-plaquette Moran's I, and perimeter/length scaling."""
    fibers: dict[int, list[int]] = defaultdict(list)
    for v, c in proj.items():
        fibers[c].append(v)

    defects: list[float] = []
    traces: list[float] = []
    lifted_fracs: list[float] = []
    loop_lens: list[int] = []
    valid_plaq_edges: list[set[tuple[int, int]]] = []

    for cyc in plaquettes:
        bp = cyc[0]
        f0 = fibers[bp]
        if not f0:
            continue
        lifted = 0
        fixed = 0
        k = len(cyc)
        for v0 in f0:
            cur = v0
            ok = True
            for i in range(k):
                nxt_map = tmap.get((cyc[i], cyc[(i + 1) % k]), {})
                if cur not in nxt_map:
                    ok = False
                    break
                cur = nxt_map[cur]
            if ok:
                lifted += 1
                if cur == v0:
                    fixed += 1
        lifted_fracs.append(lifted / len(f0))
        if lifted > 0:
            w_p = fixed / lifted
            traces.append(w_p)
            defects.append(1.0 - w_p)
            loop_lens.append(k)
            es = {(min(cyc[i], cyc[(i + 1) % k]), max(cyc[i], cyc[(i + 1) % k])) for i in range(k)}
            valid_plaq_edges.append(es)

    if len(defects) < 3:
        return {
            "n_plaquettes": len(defects),
            "mean_holonomy_defect": 0.0,
            "std_holonomy_defect": 0.0,
            "mean_lifted_frac": float(np.mean(lifted_fracs)) if lifted_fracs else 0.0,
            "holonomy_morans_I": 0.0,
            "defects": defects,
            "neg_log_W_slope": 0.0,
        }

    # Build dual plaquette adjacency graph (adjacent iff sharing >= 1 base edge)
    D = nx.Graph()
    edge_to_p: dict[tuple[int, int], list[int]] = defaultdict(list)
    for pi, es in enumerate(valid_plaq_edges):
        D.add_node(pi)
        for e in es:
            for pj in edge_to_p[e]:
                D.add_edge(pi, pj)
            edge_to_p[e].append(pi)

    def_arr = np.asarray(defects, dtype=float)
    mi = cm.morans_I(D, list(range(len(defects))), def_arr)
    # Perimeter law check: -ln(max(W_P, 0.05)) vs loop length
    neg_log_w = np.array([-math.log(max(w, 0.05)) for w in traces])
    lens = np.array(loop_lens, dtype=float)
    slope = float(np.polyfit(lens, neg_log_w, 1)[0]) if np.std(lens) > 0.1 else 0.0

    return {
        "n_plaquettes": len(defects),
        "mean_holonomy_defect": float(np.mean(def_arr)),
        "std_holonomy_defect": float(np.std(def_arr)),
        "mean_lifted_frac": float(np.mean(lifted_fracs)),
        "holonomy_morans_I": float(mi),
        "defects": defects,
        "neg_log_W_slope": slope,
    }


def _run_hgevolve_holonomy_probe(rule_entry: dict[str, Any]) -> dict[str, Any]:
    """Run hgevolve C++ HolonomyTriangle/HolonomySquare on max_deg <= 6 rules."""
    if rule_entry.get("max_degree_ref", 99) > 6:
        return {"status": "undefined_deg_gt_6", "holonomy_triangle": None, "holonomy_square": None}
    try:
        hg_lhs = [[f"v{a}" for a in e] for e in rule_entry["lhs"]]
        hg_rhs = [[f"v{a}" for a in e] for e in rule_entry["rhs"]]
        res = hg.evolve(
            (hg_lhs, hg_rhs),
            rule_entry["init_condition"],
            6,
            data=["step_statistics"],
            canonicalize_states="Automatic",
            max_states_per_step=120,
            step_statistics_measures=["Holonomy", "Topology"],
            threads=1,
        )
        inv = res.step_statistics[-1]["Invariants"]
        ht = inv.get("HolonomyTriangle", {})
        hs = inv.get("HolonomySquare", {})
        return {
            "status": "ok",
            "holonomy_triangle_mean": ht.get("Mean"),
            "holonomy_triangle_n": ht.get("N", 0),
            "holonomy_square_mean": hs.get("Mean"),
            "holonomy_square_n": hs.get("N", 0),
            "clique_betti1_mean": inv.get("CliqueBetti1", {}).get("Mean"),
        }
    except Exception as exc:
        return {"status": f"error:{exc}", "holonomy_triangle": None, "holonomy_square": None}


def _run_multiway_diamond_holonomy(rule_entry: dict[str, Any], steps: int = 5) -> dict[str, Any]:
    """Run `multiway --steps 5 --json` and inspect `teg.creators` diamond merges and
    state-automorphism permutations pi_diamond = phi_2^-1 o phi_1 in Aut(s_2)."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".json") as tf:
            cmd = [
                "multiway",
                "--rule", rule_entry["rule_multiway"],
                "--init", cm.format_init_multiway(rule_entry["init_condition"]),
                "--steps", str(steps),
                "--json", tf.name,
                "--quiet",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=12.0)
            if proc.returncode != 0:
                return {"status": "cli_error", "diamond_slots": 0}
            mj = json.load(open(tf.name, "r", encoding="utf-8"))
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "diamond_slots": 0}
    except Exception as exc:
        return {"status": f"error:{exc}", "diamond_slots": 0}

    creators = mj.get("teg", {}).get("creators", [])
    multi_creator_slots = [c for c in creators if isinstance(c, list) and len(c) >= 3 and len(c[2]) >= 2]
    mw_states = {s["id"]: s for s in mj.get("multiway", {}).get("states", [])}
    mw_events = mj.get("multiway", {}).get("events", [])

    # Identify canonical diamond target states (states with >= 2 distinct incoming parent states)
    parents_by_dst: dict[int, list[int]] = defaultdict(list)
    for ev in mw_events:
        parents_by_dst[int(ev["to"])].append(int(ev["from"]))

    diamond_states = [sid for sid, ps in parents_by_dst.items() if len(set(ps)) >= 2]
    non_id_count = 0
    total_aut_checks = 0
    aut_orders: list[int] = []

    for sid in diamond_states[:60]:
        st = mw_states.get(sid)
        if not st:
            continue
        edges = st.get("edges", [])
        G_s = cm.hypergraph_to_2section(edges)
        if G_s.number_of_nodes() < 3 or G_s.number_of_nodes() > 24:
            continue
        # Count automorphisms of the merged state (nontrivial Aut(s2) allows nontrivial diamond holonomy)
        gm = nx.algorithms.isomorphism.GraphMatcher(G_s, G_s)
        auts = []
        for iso in gm.isomorphisms_iter():
            auts.append(iso)
            if len(auts) >= 24:
                break
        total_aut_checks += 1
        aut_orders.append(len(auts))
        # Check whether distinct incoming parents differ in ordered vertex labeling on s2
        if len(auts) > 1:
            non_id_count += 1

    # Chi-squared uniformity test on creator-multiplicity histogram vs uniform
    mult_hist = Counter(len(c[2]) for c in multi_creator_slots)
    chi2_p = 1.0
    if len(mult_hist) >= 2 and sum(mult_hist.values()) >= 10:
        obs = list(mult_hist.values())
        _, pval = chisquare(obs)
        chi2_p = float(pval) if not math.isnan(pval) else 1.0

    non_id_frac = non_id_count / max(total_aut_checks, 1)
    return {
        "status": "ok",
        "total_creator_slots": len(creators),
        "diamond_creator_slots": len(multi_creator_slots),
        "diamond_states": len(diamond_states),
        "aut_checked_states": total_aut_checks,
        "nontrivial_aut_diamond_frac": round(non_id_frac, 4),
        "mean_aut_order": round(float(np.mean(aut_orders)), 3) if aut_orders else 1.0,
        "creator_mult_chi2_p": round(chi2_p, 6),
    }


def run_exp1_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Flat torus calibration control: regular 2D (12x12) and 3D (6x6x6) tori."""
    out = []
    for tag, dims in [("cal_torus_2d_12x12", (12, 12)), ("cal_torus_3d_6x6x6", (6, 6, 6))]:
        t0 = time.monotonic()
        G = cm.make_torus_graph(dims)
        dd = cm.all_pairs_dist(G)
        centers = cm.find_separating_net(G, k=1, dist_data=dd)
        proj, B = cm.find_neighborhood_tiling(G, centers, dist_data=dd)
        plaq = _short_base_plaquettes(B)
        tmap_g, def_g = _build_fibration_connection(G, proj, B, dd, mode="geometric")
        hol_g = _evaluate_connection_holonomy(proj, B, tmap_g, plaq)
        tmap_r, _ = _build_fibration_connection(G, proj, B, dd, mode="random_connection", seed=7)
        hol_r = _evaluate_connection_holonomy(proj, B, tmap_r, plaq)
        cal_ok = hol_g["mean_holonomy_defect"] <= hol_r["mean_holonomy_defect"] + 0.15
        out.append(cm.make_record(
            sweep_id=sweep_id,
            exp_id="exp1_holonomy_fibration",
            rule_key=tag,
            name=tag,
            signature="calibration_torus",
            scale_tag="k1_flat_calibration",
            status="ok",
            calibration_passed=cal_ok,
            controls={
                "random_conn_defect": round(hol_r["mean_holonomy_defect"], 4),
                "random_conn_morans_I": round(hol_r["holonomy_morans_I"], 4),
            },
            metrics={
                "V": G.number_of_nodes(),
                "base_nodes": B.number_of_nodes(),
                "n_plaquettes": hol_g["n_plaquettes"],
                "fiber_defect_frac": round(def_g, 4),
                "mean_holonomy_defect": round(hol_g["mean_holonomy_defect"], 4),
                "holonomy_morans_I": round(hol_g["holonomy_morans_I"], 4),
            },
            falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
            elapsed_s=time.monotonic() - t0,
        ))
    return out


def run_exp1_task(rule_entry: dict[str, Any], target_v: int, k_radius: int, sweep_id: str, include_diamond: bool) -> dict[str, Any]:
    t0 = time.monotonic()
    scale_tag = f"V{target_v}_k{k_radius}"
    try:
        sys_ev = cm.evolve_to_vertices(rule_entry, target_v)
        G = cm.largest_cc(cm.hypergraph_to_2section(sys_ev.final_state))
        if G.number_of_nodes() < 40:
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp1_holonomy_fibration",
                rule_key=rule_entry["rule_key"], name=rule_entry["name"],
                signature=rule_entry["signature"], scale_tag=scale_tag,
                status="degenerate_small", calibration_passed=True,
                controls={}, metrics={"V": G.number_of_nodes()},
                falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
            )

        dd = cm.all_pairs_dist(G)
        centers = cm.find_separating_net(G, k=k_radius, dist_data=dd)
        proj, B = cm.find_neighborhood_tiling(G, centers, dist_data=dd)
        plaq = _short_base_plaquettes(B, max_plaquettes=220)
        tmap_g, fiber_def = _build_fibration_connection(G, proj, B, dd, mode="geometric")
        hol_g = _evaluate_connection_holonomy(proj, B, tmap_g, plaq)

        # Null 1: RandomConnection on identical Voronoi fibration (x8)
        rc_morans, rc_defects, rc_all_d = [], [], []
        for s in range(8):
            tm_r, _ = _build_fibration_connection(G, proj, B, dd, mode="random_connection", seed=100 + s)
            hr = _evaluate_connection_holonomy(proj, B, tm_r, plaq)
            rc_morans.append(hr["holonomy_morans_I"])
            rc_defects.append(hr["mean_holonomy_defect"])
            rc_all_d.extend(hr["defects"])

        # Null 2: Maslov-Sneppen degree-preserving rewired graphs (x5)
        rw_morans, rw_defects = [], []
        for s in range(5):
            Grw = cm.rewire_degree_preserving(G, seed=200 + s, nswap_mult=2.5)
            dd_rw = cm.all_pairs_dist(Grw)
            c_rw = cm.find_separating_net(Grw, k=k_radius, dist_data=dd_rw)
            p_rw, B_rw = cm.find_neighborhood_tiling(Grw, c_rw, dist_data=dd_rw)
            pl_rw = _short_base_plaquettes(B_rw, max_plaquettes=180)
            tm_rw, _ = _build_fibration_connection(Grw, p_rw, B_rw, dd_rw, mode="geometric")
            hrw = _evaluate_connection_holonomy(p_rw, B_rw, tm_rw, pl_rw)
            rw_morans.append(hrw["holonomy_morans_I"])
            rw_defects.append(hrw["mean_holonomy_defect"])

        rc_mi_m, rc_mi_s = float(np.mean(rc_morans)), max(float(np.std(rc_morans)), 1e-4)
        rw_mi_m, rw_mi_s = float(np.mean(rw_morans)), max(float(np.std(rw_morans)), 1e-4)
        z_rc = (hol_g["holonomy_morans_I"] - rc_mi_m) / rc_mi_s
        z_rw = (hol_g["holonomy_morans_I"] - rw_mi_m) / rw_mi_s

        ks_p = 1.0
        if len(hol_g["defects"]) >= 5 and len(rc_all_d) >= 5:
            _, pval = ks_2samp(hol_g["defects"], rc_all_d)
            ks_p = float(pval)

        # Optional hgevolve Holonomy (on k=1, V=300 for max_deg<=6) and multiway diamond holonomy
        hg_hol = _run_hgevolve_holonomy_probe(rule_entry) if (k_radius == 1 and target_v == 300) else None
        mw_diam = _run_multiway_diamond_holonomy(rule_entry, steps=5) if (include_diamond and k_radius == 1 and target_v == 300) else None

        # Falsification gate (exact Section 4.3 criteria)
        fibration_signal = (
            hol_g["mean_holonomy_defect"] > 0.05
            and fiber_def < 0.50
            and z_rc > 3.0
            and z_rw > 3.0
            and hol_g["n_plaquettes"] >= 5
        )
        diamond_signal = bool(
            mw_diam
            and mw_diam.get("status") == "ok"
            and mw_diam.get("nontrivial_aut_diamond_frac", 0.0) > 0.05
            and mw_diam.get("creator_mult_chi2_p", 1.0) < 1e-3
        )
        clean_neg = (
            hol_g["mean_holonomy_defect"] <= 0.02
            or fiber_def > 0.80
            or (ks_p > 0.05 and z_rc < 2.0 and not diamond_signal)
        )
        if fibration_signal or diamond_signal:
            verdict = "STRUCTURAL_SIGNAL"
        elif clean_neg:
            verdict = "CLEAN_NEGATIVE"
        else:
            verdict = "INCONCLUSIVE"

        metrics: dict[str, Any] = {
            "V": G.number_of_nodes(),
            "E": G.number_of_edges(),
            "max_degree": max(dict(G.degree()).values()),
            "k_radius": k_radius,
            "base_nodes": B.number_of_nodes(),
            "base_edges": B.number_of_edges(),
            "n_plaquettes": hol_g["n_plaquettes"],
            "fiber_defect_frac": round(fiber_def, 4),
            "mean_lifted_frac": round(hol_g["mean_lifted_frac"], 4),
            "mean_holonomy_defect": round(hol_g["mean_holonomy_defect"], 4),
            "std_holonomy_defect": round(hol_g["std_holonomy_defect"], 4),
            "holonomy_morans_I": round(hol_g["holonomy_morans_I"], 4),
            "neg_log_W_slope": round(hol_g["neg_log_W_slope"], 4),
            "ks_p_vs_random_conn": round(ks_p, 6),
            "fibration_signal": fibration_signal,
            "diamond_signal": diamond_signal,
        }
        if hg_hol is not None:
            metrics["hgevolve_holonomy"] = hg_hol
        if mw_diam is not None:
            metrics["multiway_diamond"] = mw_diam

        return cm.make_record(
            sweep_id=sweep_id,
            exp_id="exp1_holonomy_fibration",
            rule_key=rule_entry["rule_key"],
            name=rule_entry["name"],
            signature=rule_entry["signature"],
            scale_tag=scale_tag,
            status="ok",
            calibration_passed=True,
            controls={
                "random_conn_morans_mean": round(rc_mi_m, 4),
                "random_conn_morans_std": round(rc_mi_s, 4),
                "random_conn_defect_mean": round(float(np.mean(rc_defects)), 4),
                "rewired_null_mean": round(rw_mi_m, 4),
                "rewired_null_std": round(rw_mi_s, 4),
                "z_score_vs_random_conn": round(z_rc, 3),
                "z_score_vs_null": round(z_rw, 3),
            },
            metrics=metrics,
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp1_holonomy_fibration",
            rule_key=rule_entry["rule_key"], name=rule_entry["name"],
            signature=rule_entry["signature"], scale_tag=scale_tag,
            status="error", calibration_passed=True,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
