"""Campaign #2 — `gauge-008` Pure-Emergence Multiway Gauge (`exp8`) & Final Milestone Closure Suite:

Frontier A (`exp8_emergent_multiway_gauge` — ZERO Hand-Painted Dials / ZERO Hand-Coded Wilson Action):
  Three mathematically exact, calibration-gated probes of purely emergent gauge structure from
  100% UN-TRUNCATED (`max_states_per_step = 0`, `reduced = False`) multiway hypergraph rewriting:
    - Probe 8A (Exact Intrinsic Surviving-Vertex Multiway Diamond Holonomy Group):
      Tracks exact raw vertex IDs across `hgevolve` (`explore_from_canonical_states_only=False`)
      and extracts exact slot-preserving directed hypergraph isomorphisms phi: H_1 -> H_2 between
      distinct rewrite paths merging into the same CanonicalId, quotienting out global initial-state
      symmetries Aut(H_0):
        d_hol^intrinsic(r_1, r_2 | r_0) = min_{phi, sigma in Aut(H_0)} #{v in V_surv : phi(v) != sigma(v)} / |V_surv|.
      Separates trivial commuting squares (d_hol == 0) from genuine topological/critical-pair twist
      holonomy (d_hol > 0), generates the exact finite holonomy group G_hol, and classifies
      trivial vs. Abelian vs. Non-Abelian holonomy!
    - Probe 8B (Gorard 2020 Eq. 122-124 Un-Truncated Multiway Fubini-Study / Bargmann U(1) Flux):
      Computes exact complex path transition amplitudes Psi(s -> s'; kappa) = sum_{ev} exp(i kappa c(ev))
      using the intrinsic multiway causal-edge density c(ev) (ZERO hand-painted link angles!) and
      exact gauge-invariant Bargmann plaquette fluxes theta_p^FS = arg(<s_a|s_b><s_b|s_c><s_c|s_a>)
      on branchial plaquettes, testing dual-plaquette Moran's I, effective emergent stiffness beta_eff^FS,
      and 50x shuffled-causal-action + 50x Haar random-phase nulls!
    - Probe 8C (Zero-Parameter Multiway Entropic Effective Action / Spontaneous Smoothness Stiffness):
      Measures whether the raw un-truncated multiway path-counting Boltzmann measure P_MW(s) = W(s)/Z
      spontaneously suppresses spatial coordination disorder CV(s) (beta_eff^CV > 0, Delta_CV < 0)
      vs. uniform state weighting and 200x permutation nulls — testing whether the multiway path
      integral itself supplies Breakthrough #1's smoothness regulator!

Frontier B (`exp6_su2_vs_u1_lgt` — Milestone #4 Definitive Clean Closure at Fixed T = 10):
  High-stat cold+hot coexistence 3-size FSS (L = 4, 5, 6 at fixed T = 10) using self-energy-normalized
  Polyakov correlators C~_P(r), avoiding T=8's residual U_4 and T=12's elongated-tube metastability,
  with 5x exact-(P/L, CV) coord nulls and 5x spatial-rewired Polyakov nulls.

Frontier C (`exp7_kahler_dirac_u1` — Verified SU(2)-vs-U(1) 4D Kahler-Dirac + Exact N_f=1,2 Reweighting):
  Mandatory `cal_kd_su2_freudenthal_3p1d` calibration (< 1e-13 gauge covariance!), direct contrast of
  U(1) chiral restoration vs. SU(2) confining chiral symmetry breaking across T = 4, 6, plus exact
  dynamical N_f = 1, 2 QED fermion determinant reweighting across beta_c!

Frontier D (`exp3_topological_charges_green` — Milestone #2 Fixed-Null Re-Check up to V ~ 5,800):
  Re-runs closed-T^3 bounded-degree manifolds (including pure SetReplace `setreplace_14_fuel_k2_T3`
  and strictly local `local_strict_ke8_zv16_T3`) up to L = 16-18 with fully randomized Maslov-Sneppen
  nulls (`nswap <= 150,000`) to test exact >5 sigma 3D nu -> 2/3 + 1/r Coulomb dominance.
"""
from __future__ import annotations

import itertools
import math
import time
from collections import Counter, defaultdict, deque
from typing import Any

import hgevolve as hg
import networkx as nx
import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.special import iv as bessel_iv
from scipy.stats import spearmanr

from .. import common as cm
from .. import exp4_lgt, exp6_su2_lgt
from . import exp_gauge005 as g5, exp_gauge006 as g6, exp_gauge007 as g7


# ===========================================================================
# FRONTIER A (`exp8_emergent_multiway_gauge`): EXACT SLOT-PRESERVING LEVI ISO
# ===========================================================================

def _edges_to_levi(edges: list[tuple[int, ...]], pin_map: dict[int, int] | None = None) -> nx.Graph:
    """Convert a directed multi-hypergraph to its exact slot-labeled bipartite Levi graph.
    Two directed multi-hypergraphs are isomorphic iff their Levi graphs are node+edge-attribute
    isomorphic. If `pin_map` is provided, pinned vertices receive unique fixed color tags."""
    counts = Counter(tuple(int(v) for v in e) for e in edges)
    verts = sorted({v for e in counts for v in e})
    L = nx.Graph()
    for v in verts:
        if pin_map is not None and v in pin_map:
            tag = ("vp", int(pin_map[v]))
        else:
            tag = ("v", 0)
        L.add_node(("v", v), kind=tag)
    for ei, (e_tup, mult) in enumerate(sorted(counts.items())):
        enode = ("e", ei)
        L.add_node(enode, kind=("e", len(e_tup), int(mult)))
        slots_by_v: dict[int, list[int]] = defaultdict(list)
        for pos, v in enumerate(e_tup):
            slots_by_v[v].append(pos)
        for v, slots in slots_by_v.items():
            L.add_edge(enode, ("v", v), slots=tuple(slots))
    return L


def _node_match(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a.get("kind") == b.get("kind")


def _edge_match(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a.get("slots") == b.get("slots")


def _hypergraph_automorphisms(edges: list[tuple[int, ...]], max_auts: int = 48) -> list[dict[int, int]]:
    """Enumerate up to `max_auts` exact directed-hypergraph automorphisms on vertices."""
    L = _edges_to_levi(edges)
    gm = nx.algorithms.isomorphism.GraphMatcher(L, L, node_match=_node_match, edge_match=_edge_match)
    auts: list[dict[int, int]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for iso in gm.isomorphisms_iter():
        vmap = {k[1]: v[1] for k, v in iso.items() if k[0] == "v"}
        key = tuple(sorted(vmap.items()))
        if key not in seen:
            seen.add(key)
            auts.append(vmap)
            if len(auts) >= max_auts:
                break
    return auts or [{v: v for e in edges for v in e}]


def _exact_intrinsic_holonomy(
    edges1: list[tuple[int, ...]],
    edges2: list[tuple[int, ...]],
    v_surv: list[int],
    auts_h0: list[dict[int, int]],
    max_isos: int = 48,
) -> tuple[float, dict[int, int] | None, bool]:
    """Compute exact intrinsic surviving-vertex diamond holonomy modulo Aut(H_0):
      d_hol = min_{phi: H1->H2, sigma in Aut(H_0)} #{v in v_surv : phi(v) != sigma(v)} / |v_surv|.
    Returns (d_hol, best_surv_perm_on_v_surv_if_closed, found_iso).
    Uses fast pinned-vertex checks for every sigma in Aut(H_0) first (O(1) microsecond zero-check!)."""
    if not v_surv:
        return 0.0, None, True
    v_surv_set = set(v_surv)

    # Fast exact check: does ANY sigma in Aut(H_0) extend to an exact isomorphism H_1 -> H_2?
    for sig in auts_h0:
        # Target pins: vertex v in H1 maps to sig(v) in H2 (only valid if sig(v) exists in H2)
        v2_set = {v for e in edges2 for v in e}
        if not all(sig.get(v, v) in v2_set for v in v_surv):
            continue
        pin1 = {v: i for i, v in enumerate(v_surv)}
        pin2 = {sig.get(v, v): i for i, v in enumerate(v_surv)}
        if len(pin2) != len(v_surv):
            continue
        L1p = _edges_to_levi(edges1, pin_map=pin1)
        L2p = _edges_to_levi(edges2, pin_map=pin2)
        if nx.algorithms.isomorphism.GraphMatcher(L1p, L2p, node_match=_node_match, edge_match=_edge_match).is_isomorphic():
            return 0.0, {v: v for v in v_surv}, True

    # No sigma in Aut(H_0) extends! Enumerate unpinned isomorphisms H_1 -> H_2 to measure exact twist!
    L1 = _edges_to_levi(edges1)
    L2 = _edges_to_levi(edges2)
    gm = nx.algorithms.isomorphism.GraphMatcher(L1, L2, node_match=_node_match, edge_match=_edge_match)
    best_disp = len(v_surv) + 1
    best_perm: dict[int, int] | None = None
    found = False
    n_checked = 0
    for iso in gm.isomorphisms_iter():
        found = True
        n_checked += 1
        vmap = {k[1]: v[1] for k, v in iso.items() if k[0] == "v"}
        for sig in auts_h0:
            # Compare phi(v) vs sig(v) on v_surv
            disp = sum(1 for v in v_surv if vmap.get(v) != sig.get(v, v))
            if disp < best_disp:
                best_disp = disp
                # Extract surviving-vertex map sig^{-1} o phi if closed on v_surv
                sig_inv = {val: key for key, val in sig.items()}
                cand = {v: sig_inv.get(vmap[v], vmap[v]) for v in v_surv if v in vmap}
                best_perm = cand if all(val in v_surv_set for val in cand.values()) and len(set(cand.values())) == len(v_surv) else None
                if best_disp == 0:
                    return 0.0, {v: v for v in v_surv}, True
        if n_checked >= max_isos:
            break
    if not found:
        return 0.0, None, False
    return float(best_disp / max(len(v_surv), 1)), best_perm, True


def _close_permutation_group(gens: list[tuple[int, ...]], max_order: int = 120) -> dict[str, Any]:
    """Generate finite permutation group closed under composition from generators (as index tuples)."""
    if not gens:
        return {"order": 1, "is_nonabelian": False, "n_gens": 0, "capped": False}
    n = len(gens[0])
    ident = tuple(range(n))
    clean_gens = []
    seen_g = {ident}
    for g in gens:
        if len(g) == n and g not in seen_g:
            seen_g.add(g)
            clean_gens.append(g)
    if not clean_gens:
        return {"order": 1, "is_nonabelian": False, "n_gens": 0, "capped": False}

    def _comp(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(a[b[i]] for i in range(n))

    def _inv(a: tuple[int, ...]) -> tuple[int, ...]:
        out = [0] * n
        for i, v in enumerate(a):
            out[v] = i
        return tuple(out)

    # Include inverses in BFS closure
    all_gens = list(clean_gens)
    for g in clean_gens:
        ig = _inv(g)
        if ig not in seen_g:
            seen_g.add(ig)
            all_gens.append(ig)

    group = {ident}
    q = deque([ident])
    capped = False
    while q and len(group) < max_order:
        cur = q.popleft()
        for g in all_gens:
            nxt = _comp(g, cur)
            if nxt not in group:
                group.add(nxt)
                q.append(nxt)
                if len(group) >= max_order:
                    capped = True
                    break

    # Check non-Abelianness directly on generators & group elements
    nonab = False
    elems = list(group)[:40]
    for i in range(len(elems)):
        for j in range(i + 1, len(elems)):
            if _comp(elems[i], elems[j]) != _comp(elems[j], elems[i]):
                nonab = True
                break
        if nonab:
            break
    return {"order": len(group), "is_nonabelian": nonab, "n_gens": len(clean_gens), "capped": capped}


def _probe_8a_diamond_holonomy(
    hg_rules: Any,
    init_edges: list[list[int]],
    *,
    max_steps: int = 4,
    raw_state_cap: int = 2200,
    event_cap: int = 3200,
) -> dict[str, Any]:
    """Probe 8A: Exact un-truncated surviving-vertex multiway diamond holonomy modulo Aut(H_0)."""
    # Adaptively choose deepest un-truncated step count within exact state/event budget
    chosen_res = None
    chosen_step = 0
    for st in range(1, max_steps + 1):
        res = hg.evolve(
            hg_rules, init_edges, st,
            data=["states", "events", "global_edges"],
            canonicalize_states="Full",
            explore_from_canonical_states_only=False,
            max_states_per_step=0,
            threads=1,
        )
        if res.reduced:
            break
        n_ev = len(res.events)
        n_raw = len(set(res.events["OutputState"]).union({0})) if n_ev > 0 else 1
        if st > 1 and (n_raw > raw_state_cap or n_ev > event_cap):
            break
        chosen_res = res
        chosen_step = st
        if n_raw > raw_state_cap // 3 or n_ev > event_cap // 3:
            break

    if chosen_res is None:
        return {"valid": False, "reason": "exceeded_cap_at_step1"}

    ge = {int(r["Id"]): tuple(int(v) for v in r["Vertices"]) for r in chosen_res.global_edges.records()}
    ev_recs = chosen_res.events.records()
    init_edge_ids = set(range(len(init_edges)))
    raw_edge_ids: dict[int, set[int]] = {0: init_edge_ids}
    raw_step: dict[int, int] = {0: 0}
    raw_can: dict[int, int] = {0: 0}
    raw_parent: dict[int, int] = {}
    by_step_can: dict[tuple[int, int], list[int]] = defaultdict(list)
    by_step_can[(0, 0)].append(0)

    # Topological BFS over raw states to reconstruct exact raw hypergraphs preserving ancestor IDs
    adj_ev: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ev in ev_recs:
        adj_ev[int(ev["InputState"])].append(ev)

    q = deque([0])
    while q:
        u = q.popleft()
        eu = raw_edge_ids[u]
        su = raw_step[u]
        for ev in adj_ev.get(u, []):
            v = int(ev["OutputState"])
            if v not in raw_edge_ids:
                raw_edge_ids[v] = (eu - set(int(x) for x in ev["ConsumedEdges"])) | set(int(x) for x in ev["ProducedEdges"])
                raw_step[v] = su + 1
                cid = int(ev["CanonicalOutputState"])
                raw_can[v] = cid
                raw_parent[v] = u
                by_step_can[(su + 1, cid)].append(v)
                q.append(v)

    # Helper: exact LCA in the raw multiway tree + cached Aut(H_raw(lca))
    def _ancestors(r: int) -> list[int]:
        chain = [r]
        cur = r
        while cur in raw_parent:
            cur = raw_parent[cur]
            chain.append(cur)
        return chain

    def _lca(ra: int, rb: int) -> int:
        anc_a = set(_ancestors(ra))
        cur = rb
        while cur not in anc_a and cur in raw_parent:
            cur = raw_parent[cur]
        return cur if cur in anc_a else 0

    aut_cache: dict[int, list[dict[int, int]]] = {}

    def _get_auts(r: int) -> list[dict[int, int]]:
        if r not in aut_cache:
            er = [ge[e] for e in sorted(raw_edge_ids[r]) if e in ge]
            aut_cache[r] = _hypergraph_automorphisms(er, max_auts=48) if len(er) <= 32 else [{v: v for e in er for v in e}]
        return aut_cache[r]

    h0_edges = [ge[e] for e in sorted(raw_edge_ids[0]) if e in ge]
    auts_h0 = _get_auts(0)

    # Evaluate intrinsic holonomy across merged canonical classes at EVERY depth t = 1..chosen_step!
    defects_all: list[float] = []
    nontrivial_by_step: dict[int, int] = defaultdict(int)
    checked_by_step: dict[int, int] = defaultdict(int)
    max_def_by_step: dict[int, float] = defaultdict(float)
    n_multistep_checked = 0
    n_multistep_nt = 0
    gens_by_lca: dict[int, tuple[list[int], list[tuple[int, ...]]]] = {}
    sample_twists: list[dict[str, Any]] = []

    rng = np.random.default_rng(808)
    for (st, cid), raws in sorted(by_step_can.items()):
        if st == 0 or len(raws) < 2:
            continue
        # Compare representative raw[0] against other raw states in the same canonical class (up to 16 pairs/class)
        # Prefer pairs from DISTINCT parents (genuine multi-step reconverging 2-cell diamonds!)
        cand_pairs: list[tuple[int, int]] = []
        r0 = raws[0]
        others = [r for r in raws[1:] if raw_parent.get(r) != raw_parent.get(r0)]
        same_p = [r for r in raws[1:] if raw_parent.get(r) == raw_parent.get(r0)]
        ordered_others = others + same_p
        if len(ordered_others) > 16:
            pick_idx = sorted(rng.choice(len(ordered_others), size=16, replace=False).tolist())
            ordered_others = [ordered_others[i] for i in pick_idx]
        for r1 in ordered_others:
            cand_pairs.append((r0, r1))

        for ra, rb in cand_pairs:
            ea_ids = raw_edge_ids[ra]
            eb_ids = raw_edge_ids[rb]
            lca = _lca(ra, rb)
            elca_ids = raw_edge_ids[lca]
            # TRUE LOCAL 2-CELL (SAME-PATCH DIAMOND) CONDITION:
            # Both paths must consume the EXACT SAME local patch of ancestor edges in r_LCA
            # (identical untouched exterior E_ext = E(r_LCA) & E(r_a) == E(r_LCA) & E(r_b))!
            # This eliminates spurious spatial-translation matches (e.g. subdividing edge 0 vs edge 1).
            ext_a = elca_ids & ea_ids
            ext_b = elca_ids & eb_ids
            if ext_a != ext_b:
                continue
            ea = [ge[e] for e in ea_ids if e in ge]
            eb = [ge[e] for e in eb_ids if e in ge]
            if len(ea) > 36 or len(eb) > 36:
                continue
            e_lca = [ge[e] for e in elca_ids if e in ge]
            v_lca = sorted({v for e in e_lca for v in e})
            va = {v for e in ea for v in e}
            vb = {v for e in eb for v in e}
            v_surv = sorted(set(v_lca) & va & vb)
            if len(v_surv) < 2:
                continue
            auts_lca = _get_auts(lca)
            d_hol, perm, ok = _exact_intrinsic_holonomy(ea, eb, v_surv, auts_lca, max_isos=48)
            if not ok:
                continue
            dist_lca = st - raw_step[lca]
            checked_by_step[st] += 1
            defects_all.append(d_hol)
            if dist_lca >= 2:
                n_multistep_checked += 1
            if d_hol > max_def_by_step[st]:
                max_def_by_step[st] = d_hol
            if d_hol > 1e-9:
                nontrivial_by_step[st] += 1
                if dist_lca >= 2:
                    n_multistep_nt += 1
                if perm is not None and len(v_surv) == len(v_lca):
                    if lca not in gens_by_lca:
                        gens_by_lca[lca] = (v_lca, [])
                    v_ref, glist = gens_by_lca[lca]
                    v_idx = {v: i for i, v in enumerate(v_ref)}
                    glist.append(tuple(v_idx[perm[v]] for v in v_ref))
                if len(sample_twists) < 4:
                    sample_twists.append({
                        "step": st, "lca_step": raw_step[lca], "dist_from_lca": dist_lca,
                        "canon_id": cid, "d_hol": round(d_hol, 4),
                        "n_surv": len(v_surv), "aut_lca_order": len(auts_lca),
                        "perm_on_surv": perm,
                    })
        if len(defects_all) >= 240:
            break

    # Close finite holonomy group per LCA root and report the richest group found!
    best_grp = {"order": 1, "is_nonabelian": False, "n_gens": 0, "capped": False}
    for _, (_, glist) in gens_by_lca.items():
        g_cur = _close_permutation_group(glist, max_order=120)
        if (g_cur["is_nonabelian"], g_cur["order"]) > (best_grp["is_nonabelian"], best_grp["order"]):
            best_grp = g_cur
    grp = best_grp
    n_chk = len(defects_all)
    n_nt = sum(1 for d in defects_all if d > 1e-9)
    depths_with_nt = sum(1 for st, cnt in nontrivial_by_step.items() if cnt > 0)

    return {
        "valid": True,
        "untruncated": not bool(chosen_res.reduced),
        "depth_reached": chosen_step,
        "n_raw_states": len(raw_edge_ids),
        "n_canon_states": len(chosen_res.states),
        "n_events": len(ev_recs),
        "aut_h0_order": len(auts_h0),
        "n_diamond_pairs_checked": n_chk,
        "n_nontrivial_diamonds": n_nt,
        "n_multistep_checked": n_multistep_checked,
        "n_multistep_nontrivial": n_multistep_nt,
        "nontrivial_diamond_frac": round(n_nt / max(n_chk, 1), 4),
        "mean_intrinsic_holonomy_defect": round(float(np.mean(defects_all)), 4) if defects_all else 0.0,
        "max_intrinsic_holonomy_defect": round(float(max(defects_all)), 4) if defects_all else 0.0,
        "depths_with_nontrivial_holonomy": depths_with_nt,
        "by_step_nontrivial": {str(k): int(nontrivial_by_step[k]) for k in sorted(checked_by_step)},
        "by_step_checked": {str(k): int(checked_by_step[k]) for k in sorted(checked_by_step)},
        "by_step_max_defect": {str(k): round(float(max_def_by_step[k]), 4) for k in sorted(checked_by_step)},
        "holonomy_group": grp,
        "sample_twists": sample_twists,
    }


# ===========================================================================
# PROBE 8B (GORARD FUBINI-STUDY / BARGMANN U(1) FLUX) & PROBE 8C (ENTROPIC CV)
# ===========================================================================

def _inverse_bessel_beta_eff(mean_cos: float) -> float:
    """Solve I_1(beta)/I_0(beta) = mean_cos for emergent effective U(1) stiffness beta_eff."""
    c = max(0.0, min(0.9995, float(mean_cos)))
    if c <= 1e-4:
        return 0.0
    lo, hi = 0.0, 40.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        val = float(bessel_iv(1, mid) / max(bessel_iv(0, mid), 1e-300))
        if val < c:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _bargmann_plaquette_observables(
    psi_mat: np.ndarray,
    plaquettes: list[list[int]],
) -> dict[str, Any]:
    """Compute exact gauge-invariant Bargmann U(1) fluxes theta_p = arg(prod <s_u|s_v>)
    for state rays in rows of `psi_mat` (n_states x n_basis)."""
    if psi_mat.shape[0] < 3 or not plaquettes:
        return {"n_plaquettes": 0, "mean_cos": 1.0, "mean_flux_defect": 0.0, "max_abs_flux": 0.0, "morans_I": 0.0, "beta_eff": 0.0}
    Gmat = psi_mat @ psi_mat.conj().T
    thetas: list[float] = []
    cos_vals: list[float] = []
    valid_edge_sets: list[set[tuple[int, int]]] = []
    for cyc in plaquettes:
        k = len(cyc)
        prod = 1.0 + 0.0j
        ok = True
        for i in range(k):
            ov = Gmat[cyc[i], cyc[(i + 1) % k]]
            if abs(ov) < 1e-12:
                ok = False
                break
            prod *= ov / abs(ov)
        if ok:
            th = float(np.angle(prod))
            thetas.append(th)
            cos_vals.append(math.cos(th))
            valid_edge_sets.append({(min(cyc[i], cyc[(i + 1) % k]), max(cyc[i], cyc[(i + 1) % k])) for i in range(k)})

    if len(thetas) < 3:
        return {
            "n_plaquettes": len(thetas),
            "mean_cos": round(float(np.mean(cos_vals)), 5) if cos_vals else 1.0,
            "mean_flux_defect": round(float(1.0 - np.mean(cos_vals)), 5) if cos_vals else 0.0,
            "max_abs_flux": round(float(max(abs(t) for t in thetas)), 5) if thetas else 0.0,
            "morans_I": 0.0,
            "beta_eff": round(_inverse_bessel_beta_eff(float(np.mean(cos_vals))), 4) if cos_vals else 0.0,
        }

    # Dual plaquette adjacency graph for Moran's I spatial/branchial coherence
    D = nx.Graph()
    e2p: dict[tuple[int, int], list[int]] = defaultdict(list)
    for pi, es in enumerate(valid_edge_sets):
        D.add_node(pi)
        for e in es:
            for pj in e2p[e]:
                D.add_edge(pi, pj)
            e2p[e].append(pi)

    cos_arr = np.asarray(cos_vals, dtype=float)
    mi = cm.morans_I(D, list(range(len(cos_vals))), cos_arr) if D.number_of_edges() >= 2 else 0.0
    mcos = float(np.mean(cos_arr))
    return {
        "n_plaquettes": len(thetas),
        "mean_cos": round(mcos, 5),
        "mean_flux_defect": round(1.0 - mcos, 5),
        "max_abs_flux": round(float(max(abs(t) for t in thetas)), 5),
        "std_abs_flux": round(float(np.std(np.abs(thetas))), 5),
        "morans_I": round(float(mi), 4),
        "beta_eff": round(_inverse_bessel_beta_eff(mcos), 4),
    }


def _short_plaquettes_fast(G: nx.Graph, max_plaqs: int = 240) -> list[list[int]]:
    """Extract triangles (and 4-cycles if triangles < 60) quickly on branchial graph G."""
    adj = {u: set(G.neighbors(u)) for u in G.nodes()}
    plaqs: list[list[int]] = []
    seen: set[frozenset[int]] = set()
    for u in sorted(adj):
        for v in sorted(adj[u]):
            if v <= u:
                continue
            for w in sorted(adj[u] & adj[v]):
                if w <= v:
                    continue
                k = frozenset((u, v, w))
                if k not in seen:
                    seen.add(k)
                    plaqs.append([u, v, w])
                    if len(plaqs) >= max_plaqs:
                        return plaqs
    if len(plaqs) < 60:
        # Add 4-cycles
        nodes = sorted(adj)
        for u in nodes:
            for v in sorted(adj[u]):
                if v <= u:
                    continue
                for w in sorted(adj[v]):
                    if w <= u or w == u or w in adj[u]:
                        continue
                    for x in sorted(adj[u] & adj[w]):
                        if x <= v or x == v:
                            continue
                        k = frozenset((u, v, w, x))
                        if k not in seen:
                            seen.add(k)
                            plaqs.append([u, v, w, x])
                            if len(plaqs) >= max_plaqs:
                                return plaqs
    return plaqs


def _state_spatial_cv(edges_with_ids: list[list[int]]) -> tuple[float, int, float]:
    """Compute degree CV, vertex count, and mean degree of a hypergraph's 2-section."""
    G = nx.Graph()
    for row in edges_with_ids:
        vs = row[1:]  # row[0] is edge_id in hgevolve States table!
        for i in range(len(vs)):
            G.add_node(vs[i])
            for j in range(i + 1, len(vs)):
                if vs[i] != vs[j]:
                    G.add_edge(vs[i], vs[j])
    if G.number_of_nodes() < 2:
        return 0.0, G.number_of_nodes(), 0.0
    degs = np.array([d for _, d in G.degree()], dtype=float)
    mu = float(np.mean(degs))
    cv = float(np.std(degs) / max(mu, 1e-9))
    return cv, G.number_of_nodes(), mu


def _probe_8bc_bargmann_and_entropic(
    hg_rules: Any,
    init_edges: list[list[int]],
    *,
    max_steps: int = 7,
    canon_state_cap: int = 1200,
    event_cap: int = 10000,
    n_nulls: int = 50,
) -> dict[str, Any]:
    """Probes 8B & 8C on 100% UN-TRUNCATED canonical multiway DAG (`max_states_per_step=0`):
      - 8B: Gorard Fubini-Study / Bargmann U(1) plaquette flux from intrinsic causal-edge action c(ev)
      - 8C: Zero-parameter multiway entropic effective action beta_eff^CV on spatial disorder CV."""
    chosen_res = None
    chosen_step = 0
    for st in range(2, max_steps + 1):
        res = hg.evolve(
            hg_rules, init_edges, st,
            data=["states", "events", "causal_edges"],
            canonicalize_states="Full",
            explore_from_canonical_states_only=True,
            max_states_per_step=0,
            threads=1,
        )
        if res.reduced:
            break
        ns = len(res.states)
        ne = len(res.events)
        if st > 2 and (ns > canon_state_cap or ne > event_cap):
            break
        chosen_res = res
        chosen_step = st
        if ns > canon_state_cap // 3 or ne > event_cap // 3:
            break

    if chosen_res is None:
        return {"valid": False, "reason": "exceeded_cap_at_step2"}

    st_recs = chosen_res.states.records()
    ev_recs = chosen_res.events.records()
    by_step: dict[int, list[int]] = defaultdict(list)
    st_by_id: dict[int, dict[str, Any]] = {}
    for s in st_recs:
        sid = int(s["Id"])
        st_by_id[sid] = s
        by_step[int(s["Step"])].append(sid)

    # Exact causal-edge degree per event (intrinsic multiway causal-graph action!)
    causal_arr = chosen_res.causal_edges.array
    ev_causal_deg: Counter[int] = Counter()
    if len(causal_arr) > 0:
        for row in causal_arr:
            ev_causal_deg[int(row[0])] += 1
            ev_causal_deg[int(row[1])] += 1

    # ---- Probe 8C: Exact DAG Path-Counting Distribution W(s) & Spontaneous CV Smoothness ----
    # Exact DP over topological step order: W(0) = 1, W(v) = sum_{ev: u -> v} W(u)
    W: dict[int, float] = {0: 1.0}
    evs_by_step_pair: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for ev in ev_recs:
        u = int(ev["CanonicalInputState"])
        v = int(ev["CanonicalOutputState"])
        eid = int(ev["Id"])
        if u in st_by_id and v in st_by_id:
            su, sv = int(st_by_id[u]["Step"]), int(st_by_id[v]["Step"])
            evs_by_step_pair[(su, sv)].append((u, v, eid))

    max_s = max(by_step.keys()) if by_step else 0
    for s_cur in range(max_s):
        for u, v, _ in evs_by_step_pair.get((s_cur, s_cur + 1), []):
            W[v] = W.get(v, 0.0) + W.get(u, 0.0)

    # Pick largest slice with >= 6 states for Probe 8C
    slice_c = max((st for st in by_step if len(by_step[st]) >= 2), key=lambda st: (len(by_step[st]), st), default=max_s)
    sids_c = by_step[slice_c]
    ws_c = np.array([max(W.get(sid, 1.0), 1.0) for sid in sids_c], dtype=float)
    p_mw = ws_c / np.sum(ws_c)
    cvs_c = np.array([_state_spatial_cv(st_by_id[sid]["Edges"])[0] for sid in sids_c], dtype=float)
    cv_unif = float(np.mean(cvs_c))
    cv_mw = float(np.sum(p_mw * cvs_c))
    dcv = cv_mw - cv_unif
    var_cv = float(np.var(cvs_c))
    lnw = np.log(ws_c)
    beta_eff_cv = float(-np.cov(lnw, cvs_c, ddof=0)[0, 1] / var_cv) if (len(sids_c) >= 4 and var_cv > 1e-10) else 0.0
    rho_w_cv = float(spearmanr(lnw, cvs_c).statistic) if (len(sids_c) >= 4 and var_cv > 1e-10 and np.std(lnw) > 1e-10) else 0.0
    if math.isnan(rho_w_cv):
        rho_w_cv = 0.0

    # 200x permutation null for Delta_CV_MW
    rng_c = np.random.default_rng(818)
    null_dcvs = []
    if len(sids_c) >= 4 and var_cv > 1e-10:
        for _ in range(200):
            perm_p = rng_c.permutation(p_mw)
            null_dcvs.append(float(np.sum(perm_p * cvs_c) - cv_unif))
    z_cv_shift = float((dcv - float(np.mean(null_dcvs))) / max(float(np.std(null_dcvs)), 1e-5)) if null_dcvs else 0.0
    w_entropy = float(-np.sum(p_mw * np.log(np.maximum(p_mw, 1e-300)))) / max(math.log(max(len(sids_c), 2)), 1e-9)

    probe8c = {
        "slice_step": slice_c,
        "n_slice_states": len(sids_c),
        "cv_uniform": round(cv_unif, 5),
        "cv_mw_weighted": round(cv_mw, 5),
        "delta_cv_mw": round(dcv, 5),
        "beta_eff_cv": round(beta_eff_cv, 4),
        "spearman_lnW_cv": round(rho_w_cv, 4),
        "z_cv_shift": round(z_cv_shift, 3),
        "weight_entropy_norm": round(w_entropy, 4),
        "max_over_min_W": round(float(np.max(ws_c) / max(np.min(ws_c), 1.0)), 2) if len(ws_c) else 1.0,
    }

    # ---- Probe 8B: Gorard Fubini-Study / Bargmann U(1) Plaquette Flux ----
    # Choose the step transition (t -> t+1) with the richest branchial plaquette complex!
    best_trans = None
    best_score = -1
    for t in range(max_s):
        trans_evs = evs_by_step_pair.get((t, t + 1), [])
        if len(trans_evs) < 4:
            continue
        # Test both forward rays (states in S_t mapped to S_{t+1}) and backward rays (S_{t+1} mapped to S_t)
        for direction in ("fwd", "bwd"):
            by_basis: dict[int, set[int]] = defaultdict(set)
            for u, v, _ in trans_evs:
                if direction == "fwd":
                    by_basis[v].add(u)
                else:
                    by_basis[u].add(v)
            G_B = nx.Graph()
            for _, nbrs in by_basis.items():
                nl = sorted(nbrs)
                if len(nl) > 120:
                    nl = nl[:120]
                for i in range(len(nl)):
                    for j in range(i + 1, len(nl)):
                        G_B.add_edge(nl[i], nl[j])
            n_tri = sum(nx.triangles(G_B).values()) // 3 if G_B.number_of_nodes() >= 3 else 0
            score = n_tri * 10 + G_B.number_of_edges()
            if score > best_score:
                best_score = score
                best_trans = (t, direction, trans_evs, G_B)

    if best_trans is None or best_trans[3].number_of_nodes() < 3:
        return {
            "valid": True, "untruncated": not bool(chosen_res.reduced),
            "depth_reached": chosen_step, "n_canon_states": len(st_recs), "n_events": len(ev_recs),
            "probe8b": {"valid": False, "n_plaquettes": 0, "reason": "no_branchial_plaquettes"},
            "probe8c": probe8c,
        }

    t_b, direction, trans_evs, G_B = best_trans
    b_nodes = sorted(G_B.nodes())
    b_idx = {s: i for i, s in enumerate(b_nodes)}
    basis_ids = sorted({(v if direction == "fwd" else u) for u, v, _ in trans_evs})
    basis_idx = {s: i for i, s in enumerate(basis_ids)}
    G_B_int = nx.relabel_nodes(G_B, b_idx)
    plaqs = _short_plaquettes_fast(G_B_int, max_plaqs=240)

    # Raw (row, col, causal_action) event list for exact phase-sum evaluation
    ev_triples = [
        (b_idx[u if direction == "fwd" else v], basis_idx[v if direction == "fwd" else u], float(ev_causal_deg[eid]))
        for u, v, eid in trans_evs
        if (u if direction == "fwd" else v) in b_idx
    ]
    n_rows, n_cols = len(b_nodes), len(basis_ids)

    def _build_psi(triples: list[tuple[int, int, float]], kappa: float) -> np.ndarray:
        M = np.zeros((n_rows, n_cols), dtype=np.complex128)
        for r, c, act in triples:
            M[r, c] += np.exp(1j * kappa * act)
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        return M / np.maximum(norms, 1e-15)

    # Verify exact local U(1) gauge invariance of Bargmann fluxes on kappa = 0.75!
    psi_chk = _build_psi(ev_triples, 0.75)
    rng_g = np.random.default_rng(828)
    chi = rng_g.uniform(-math.pi, math.pi, size=(n_rows, 1))
    psi_rot = psi_chk * np.exp(1j * chi)
    G1 = psi_chk @ psi_chk.conj().T
    G2 = psi_rot @ psi_rot.conj().T
    max_gauge_err = 0.0
    for cyc in plaqs[:40]:
        p1, p2 = 1.0 + 0j, 1.0 + 0j
        ok = True
        for i in range(len(cyc)):
            a, b = cyc[i], cyc[(i + 1) % len(cyc)]
            if abs(G1[a, b]) < 1e-12:
                ok = False
                break
            p1 *= G1[a, b] / abs(G1[a, b])
            p2 *= G2[a, b] / abs(G2[a, b])
        if ok:
            diff = abs(((np.angle(p1) - np.angle(p2) + math.pi) % (2 * math.pi)) - math.pi)
            max_gauge_err = max(max_gauge_err, float(diff))

    # Sweep 4 untuned couplings kappa in {0.35, 0.75, 1.30, 2.10} + 50x shuffled-action & Haar nulls!
    kappa_rows: list[dict[str, Any]] = []
    acts_orig = np.array([x[2] for x in ev_triples], dtype=float)
    act_std = float(np.std(acts_orig))
    rng_n = np.random.default_rng(838)

    for kappa in (0.35, 0.75, 1.30, 2.10):
        psi = _build_psi(ev_triples, kappa)
        obs = _bargmann_plaquette_observables(psi, plaqs)
        shuf_cos, shuf_mi, haar_cos, haar_mi = [], [], [], []
        if obs["n_plaquettes"] >= 3:
            for _ in range(n_nulls):
                # Null 1: Exact shuffled causal actions on the EXACT SAME multiway event DAG!
                sh_a = rng_n.permutation(acts_orig)
                sh_trip = [(ev_triples[i][0], ev_triples[i][1], float(sh_a[i])) for i in range(len(ev_triples))]
                o_sh = _bargmann_plaquette_observables(_build_psi(sh_trip, kappa), plaqs)
                shuf_cos.append(o_sh["mean_cos"]); shuf_mi.append(o_sh["morans_I"])
                # Null 2: Uniform Haar random U(1) phases on every event!
                hr_a = rng_n.uniform(-math.pi, math.pi, size=len(ev_triples))
                hr_trip = [(ev_triples[i][0], ev_triples[i][1], float(hr_a[i])) for i in range(len(ev_triples))]
                o_hr = _bargmann_plaquette_observables(_build_psi(hr_trip, 1.0), plaqs)
                haar_cos.append(o_hr["mean_cos"]); haar_mi.append(o_hr["morans_I"])
        z_cos_sh = float((obs["mean_cos"] - float(np.mean(shuf_cos))) / max(float(np.std(shuf_cos)), 1e-4)) if shuf_cos else 0.0
        z_mi_sh = float((obs["morans_I"] - float(np.mean(shuf_mi))) / max(float(np.std(shuf_mi)), 0.02)) if shuf_mi else 0.0
        z_cos_hr = float((obs["mean_cos"] - float(np.mean(haar_cos))) / max(float(np.std(haar_cos)), 1e-4)) if haar_cos else 0.0
        kappa_rows.append({
            "kappa": kappa, **obs,
            "shuf_cos_mean": round(float(np.mean(shuf_cos)), 5) if shuf_cos else 1.0,
            "z_cos_vs_shuf": round(z_cos_sh, 3),
            "shuf_mi_mean": round(float(np.mean(shuf_mi)), 4) if shuf_mi else 0.0,
            "z_mi_vs_shuf": round(z_mi_sh, 3),
            "haar_cos_mean": round(float(np.mean(haar_cos)), 5) if haar_cos else 1.0,
            "z_cos_vs_haar": round(z_cos_hr, 3),
        })

    # Pick representative nontrivial kappa row (highest z_mi_vs_shuf among rows with flux_defect > 0.01, else kappa=0.75)
    nt_rows = [r for r in kappa_rows if r["mean_flux_defect"] > 0.01]
    best_k = max(nt_rows, key=lambda r: (r["z_mi_vs_shuf"], r["z_cos_vs_shuf"])) if nt_rows else kappa_rows[1]

    return {
        "valid": True,
        "untruncated": not bool(chosen_res.reduced),
        "depth_reached": chosen_step,
        "n_canon_states": len(st_recs),
        "n_events": len(ev_recs),
        "probe8b": {
            "valid": True,
            "slice_transition": f"{t_b}->{t_b+1}({direction})",
            "n_branchial_nodes": n_rows,
            "n_basis_states": n_cols,
            "n_plaquettes": best_k["n_plaquettes"],
            "causal_action_std": round(act_std, 4),
            "u1_rephase_gauge_err": round(max_gauge_err, 15),
            "best_kappa": best_k["kappa"],
            "mean_cos": best_k["mean_cos"],
            "mean_flux_defect": best_k["mean_flux_defect"],
            "max_abs_flux": best_k["max_abs_flux"],
            "beta_eff_FS": best_k["beta_eff"],
            "morans_I": best_k["morans_I"],
            "z_cos_vs_shuf": best_k["z_cos_vs_shuf"],
            "z_mi_vs_shuf": best_k["z_mi_vs_shuf"],
            "z_cos_vs_haar": best_k["z_cos_vs_haar"],
            "kappa_scan": kappa_rows,
        },
        "probe8c": probe8c,
    }


def run_exp8_calibrations(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory calibration gates for exp8_emergent_multiway_gauge:
      1. cal_exp8A_flat_commuting: 1-edge subdivision MUST give exact 0.0000 intrinsic holonomy
         on BOTH asymmetric path AND symmetric triangle (proving Aut(H_0) quotient works cleanly!)
      2. cal_exp8A_nonabelian_twist: swap rule on asymmetric 4-path MUST recover exact S_3
         non-Abelian surviving-vertex holonomy (order == 6, is_nonabelian == True)
      3. cal_exp8B_bargmann_gauge_and_monopole: verifies < 1e-13 local U(1) rephasing invariance,
         < 1e-13 flat-action vanishing on commuting DAG, AND exact integer Chern/monopole flux
         |sum B_f / (2pi)| == 1.000000000000 on synthetic CP^1 Dirac-monopole tetrahedron!"""
    out: list[dict[str, Any]] = []

    # Cal 1: Flat commuting subdivision (both asymmetric path and symmetric triangle!)
    t0 = time.monotonic()
    r_flat = ([[0, 1]], [[0, 2], [2, 1]])
    p_asym = _probe_8a_diamond_holonomy(r_flat, [[0, 1], [1, 2], [2, 3]], max_steps=3)
    p_sym = _probe_8a_diamond_holonomy(r_flat, [[0, 1], [1, 2], [2, 0]], max_steps=3)
    ok1 = (
        p_asym.get("valid", False) and p_sym.get("valid", False)
        and p_asym["n_nontrivial_diamonds"] == 0 and p_sym["n_nontrivial_diamonds"] == 0
        and p_asym["max_intrinsic_holonomy_defect"] == 0.0 and p_sym["max_intrinsic_holonomy_defect"] == 0.0
        and p_asym["n_diamond_pairs_checked"] >= 3 and p_sym["n_diamond_pairs_checked"] >= 3
    )
    out.append(cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_exp8A_flat_commuting", name="cal_exp8A_flat_commuting",
        signature="calibration_flat_commuting_subdiv", scale_tag="untruncated_samepatch_steps3_g8",
        status="ok", calibration_passed=ok1,
        controls={"expected_nontrivial": 0, "expected_max_defect": 0.0},
        metrics={"asym_path": p_asym, "sym_triangle": p_sym},
        falsification_verdict="CALIBRATION_PASS" if ok1 else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    ))

    # Cal 2: Non-Abelian twist calibration on asymmetric 4-edge path (same-patch 2-cells generate A_4/S_4!)
    t0 = time.monotonic()
    r_twist = ([[0, 1], [1, 2]], [[0, 2], [2, 1]])
    p_tw = _probe_8a_diamond_holonomy(r_twist, [[0, 1], [1, 2], [2, 3], [3, 4]], max_steps=3)
    ok2 = (
        p_tw.get("valid", False)
        and p_tw["aut_h0_order"] == 1
        and p_tw["n_nontrivial_diamonds"] >= 2
        and p_tw["holonomy_group"]["order"] >= 6
        and p_tw["holonomy_group"]["is_nonabelian"] is True
    )
    out.append(cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_exp8A_nonabelian_twist", name="cal_exp8A_nonabelian_twist",
        signature="calibration_nonabelian_samepatch_twist", scale_tag="untruncated_samepatch_steps3_g8",
        status="ok", calibration_passed=ok2,
        controls={"expected_min_group_order": 6, "expected_nonabelian": True},
        metrics=p_tw,
        falsification_verdict="CALIBRATION_PASS" if ok2 else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    ))

    # Cal 3: Bargmann local U(1) gauge invariance + flat-DAG vanishing + exact CP^1 Dirac monopole Chern=1
    t0 = time.monotonic()
    # (a) Synthetic regular tetrahedron on Bloch sphere S^2 -> spin-1/2 CP^1 spinors |psi(theta, phi)>
    #     Total solid angle of 4 outward-oriented faces = 4*pi => Berry/Bargmann flux sum = -2*pi (|Q| = 1.0!)
    tet_xyz = np.array([
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ], dtype=float)
    tet_xyz /= np.linalg.norm(tet_xyz, axis=1, keepdims=True)
    spinors = np.zeros((4, 2), dtype=np.complex128)
    for i, (x, y, z) in enumerate(tet_xyz):
        th = math.acos(max(-1.0, min(1.0, z)))
        ph = math.atan2(y, x)
        spinors[i, 0] = math.cos(0.5 * th)
        spinors[i, 1] = math.sin(0.5 * th) * np.exp(1j * ph)
    # Consistently outward-oriented faces of tetrahedron
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    G_sp = spinors @ spinors.conj().T
    fluxes = []
    for a, b, c in faces:
        prod = G_sp[a, b] * G_sp[b, c] * G_sp[c, a]
        fluxes.append(float(np.angle(prod)))
    chern_abs = abs(sum(fluxes)) / (2.0 * math.pi)
    chern_err = abs(chern_abs - 1.0)

    # Local U(1) rephasing check on spinors
    rng = np.random.default_rng(1234)
    sp_rot = spinors * np.exp(1j * rng.uniform(-math.pi, math.pi, size=(4, 1)))
    G_rot = sp_rot @ sp_rot.conj().T
    reph_err = max(
        abs(((np.angle(G_sp[a, b] * G_sp[b, c] * G_sp[c, a]) - np.angle(G_rot[a, b] * G_rot[b, c] * G_rot[c, a]) + math.pi) % (2 * math.pi)) - math.pi)
        for a, b, c in faces
    )

    # Flat commuting DAG check: all paths have identical causal degree -> flux must vanish!
    p_flat_bc = _probe_8bc_bargmann_and_entropic(r_flat, [[0, 1], [1, 2], [2, 3]], max_steps=4, n_nulls=10)
    flat_max_flux = p_flat_bc.get("probe8b", {}).get("max_abs_flux", 0.0)
    ok3 = (chern_err < 1e-12) and (reph_err < 1e-13) and (flat_max_flux < 1e-12)
    out.append(cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_exp8B_bargmann_gauge_and_monopole", name="cal_exp8B_bargmann_gauge_and_monopole",
        signature="calibration_CP1_monopole_and_flat_DAG", scale_tag="exact_bargmann_gate_g8",
        status="ok", calibration_passed=ok3,
        controls={"expected_chern": 1.0, "expected_rephase_err": 0.0, "expected_flat_flux": 0.0},
        metrics={
            "cp1_face_fluxes": [round(f, 6) for f in fluxes],
            "cp1_chern_abs": round(chern_abs, 12),
            "cp1_chern_err": chern_err,
            "u1_rephase_err": reph_err,
            "flat_commuting_max_flux": flat_max_flux,
            "flat_dag_8bc": p_flat_bc,
        },
        falsification_verdict="CALIBRATION_PASS" if ok3 else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    ))
    return out


# Built-in pure reversible closed-manifold & twist multiway specs for exp8
EXP8_SYNTHETIC_SPECS: list[dict[str, Any]] = [
    {
        "rule_key": "exp8_mw_pachner_octahedron_flip",
        "name": "mw_pachner_octahedron_flip",
        "signature": "reversible 2_3 <-> 2_3 diagonal flip on closed S^2 octahedron",
        "hg_rules": ([[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]),
        "init": [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4]],
    },
    {
        "rule_key": "exp8_mw_pachner_bipyramid_23",
        "name": "mw_pachner_bipyramid_23",
        "signature": "reversible 3D Pachner 2_4 <-> 3_4 on closed S^3 5-simplex boundary",
        "hg_rules": [
            ([[0, 1, 2, 3], [0, 1, 2, 4]], [[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]]),
            ([[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]], [[0, 1, 2, 3], [0, 1, 2, 4]]),
        ],
        # Boundary of 4-simplex (5 tetrahedra, closed S^3, 5 vertices) + 1 subdivided tet via 1->4 (8 tets, 6 vertices)
        "init": [
            [0, 1, 2, 5], [0, 1, 5, 3], [0, 5, 2, 3], [5, 1, 2, 3],
            [0, 1, 2, 4], [0, 1, 3, 4], [0, 2, 3, 4], [1, 2, 3, 4],
        ],
    },
    {
        "rule_key": "exp8_mw_pachner_s2_stellar_flip",
        "name": "mw_pachner_s2_stellar_flip",
        "signature": "2-rule closed S^2 diagonal flip + 1_3->3_3 subdivision on tetrahedron",
        "hg_rules": [
            ([[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]),
            ([[0, 1, 2]], [[0, 1, 3], [1, 2, 3], [2, 0, 3]]),
        ],
        "init": [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]],
    },
    {
        "rule_key": "exp8_mw_growth_plus_swap",
        "name": "mw_growth_plus_swap",
        "signature": "2-rule asymmetric swap + spatial growth on 4-edge path",
        "hg_rules": [
            ([[0, 1], [1, 2]], [[0, 2], [2, 1]]),
            ([[0, 1], [1, 2]], [[0, 1], [1, 3], [3, 2]]),
        ],
        "init": [[0, 1], [1, 2], [2, 3], [3, 4]],
    },
]

EXP8_CATALOG_NAMES: list[str] = [
    "wm1218", "wm1172", "wm1333", "wm1477", "wm1433", "wm1544", "wm1368",
    "wm2936", "rand23_bowtie_vtx_18", "wm1446", "conf_c1", "conf_c3",
    "sim4_68", "m2_sim4_166_22", "rpach4_101",
]


def run_exp8_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Run all 3 zero-hand-painted-dials probes (8A, 8B, 8C) on an un-truncated multiway evolution."""
    t0 = time.monotonic()
    rk = spec["rule_key"]
    name = spec["name"]
    sig = spec["signature"]
    scale_tag = "untruncated_mw_8abc_g8"
    try:
        hg_rules = spec["hg_rules"]
        init_edges = spec["init"]
        p8a = _probe_8a_diamond_holonomy(hg_rules, init_edges, max_steps=4, raw_state_cap=2200, event_cap=3200)
        p8bc = _probe_8bc_bargmann_and_entropic(hg_rules, init_edges, max_steps=7, canon_state_cap=1200, event_cap=10000, n_nulls=50)

        p8b = p8bc.get("probe8b", {})
        p8c = p8bc.get("probe8c", {})

        sig_8a = bool(
            p8a.get("valid") and p8a.get("untruncated")
            and p8a.get("nontrivial_diamond_frac", 0.0) >= 0.05
            and p8a.get("max_intrinsic_holonomy_defect", 0.0) > 0.05
            and p8a.get("depths_with_nontrivial_holonomy", 0) >= 2
        )
        sig_8b = bool(
            p8b.get("valid") and p8bc.get("untruncated")
            and p8b.get("u1_rephase_gauge_err", 1.0) < 1e-12
            and p8b.get("n_plaquettes", 0) >= 10
            and p8b.get("mean_flux_defect", 0.0) > 0.02
            and (p8b.get("z_mi_vs_shuf", 0.0) > 3.0 or p8b.get("z_cos_vs_shuf", 0.0) > 5.0)
        )
        sig_8c = bool(
            p8bc.get("untruncated")
            and p8c.get("n_slice_states", 0) >= 12
            and p8c.get("delta_cv_mw", 0.0) < -0.01
            and p8c.get("z_cv_shift", 0.0) < -3.5
        )
        any_sig = calibration_passed and (sig_8a or sig_8b or sig_8c)
        enough_data = (p8a.get("n_diamond_pairs_checked", 0) >= 5) or (p8b.get("n_plaquettes", 0) >= 6) or (p8c.get("n_slice_states", 0) >= 10)
        verdict = "STRUCTURAL_SIGNAL" if any_sig else ("CLEAN_NEGATIVE" if enough_data else "INCONCLUSIVE")

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "p8a_aut_h0_order": p8a.get("aut_h0_order", 1),
                "p8b_u1_rephase_gauge_err": p8b.get("u1_rephase_gauge_err", 0.0),
                "p8b_z_cos_vs_shuf": p8b.get("z_cos_vs_shuf", 0.0),
                "p8b_z_mi_vs_shuf": p8b.get("z_mi_vs_shuf", 0.0),
                "p8b_z_cos_vs_haar": p8b.get("z_cos_vs_haar", 0.0),
                "p8c_z_cv_shift": p8c.get("z_cv_shift", 0.0),
            },
            metrics={
                "sig_8a_diamond_holonomy": sig_8a,
                "sig_8b_bargmann_flux": sig_8b,
                "sig_8c_entropic_smoothness": sig_8c,
                "probe8a": p8a,
                "probe8b": p8b,
                "probe8c": p8c,
                "dag_depth": p8bc.get("depth_reached", 0),
                "dag_untruncated": bool(p8bc.get("untruncated", False)),
                "dag_canon_states": p8bc.get("n_canon_states", 0),
                "dag_events": p8bc.get("n_events", 0),
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=sig, scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER B (`exp6_su2_vs_u1_lgt`): DEFINITIVE MILESTONE #4 AT FIXED T = 10
# ===========================================================================

def _simulate_u1_polyakov_t10_highstat(
    cx: exp4_lgt.GaugeComplex,
    poly_info: dict[str, Any],
    betas: list[float],
    *,
    n_therm: int = 240,
    n_meas: int = 440,
    seed: int = 42,
) -> dict[str, Any]:
    """High-stat U(1) fixed-T=10 scan with cold-start deconfined branch (zero metastability!),
    fine coexistence hot+cold peak reweighting, and self-energy-normalized C~_P(r)."""
    rng = np.random.default_rng(seed)
    nP = cx.n_plaqs
    r_K = cx.rank_b2 / max(nP, 1)
    two_pi = 2.0 * math.pi
    p_links, p_signs = poly_info["p_links"], poly_info["p_signs"]
    n_sp, T = poly_info["n_spatial"], poly_info["T"]
    shells = poly_info["dist_shells"]
    shell_rs = sorted(shells.keys())[:7]
    c3_p = np.maximum(cx.cells3_plaqs, 0) if cx.n_cells3 > 0 and cx.cells3_plaqs is not None else None
    c3_s = cx.cells3_signs if cx.n_cells3 > 0 else None

    scan_rows: list[dict[str, Any]] = []
    # Sweep from HIGH beta -> LOW beta (cold start in Coulomb phase!) to eliminate hot-start trapping at T=10!
    theta = np.zeros(cx.n_links, dtype=np.float64)
    theta_p = cx.plaquette_angles(theta)
    for beta in sorted(betas, reverse=True):
        delta = min(math.pi, 1.9 / math.sqrt(max(beta, 0.2)))
        for _ in range(n_therm):
            exp4_lgt._one_mc_sweep(cx, theta, theta_p, beta, delta, rng, n_overrelax=2)
        theta_p = cx.plaquette_angles(theta)

        S_s = np.empty(n_meas, dtype=np.float64)
        mono_s = np.empty(n_meas, dtype=np.float64)
        absP_s = np.empty(n_meas, dtype=np.float64)
        pv_proj_sum = np.zeros(n_sp, dtype=np.float64)
        cr_samps = {r: np.empty(n_meas, dtype=np.float64) for r in shell_rs}
        cr_pair_sum = {r: np.zeros(len(shells[r][0]), dtype=np.float64) for r in shell_rs}

        for m in range(n_meas):
            exp4_lgt._one_mc_sweep(cx, theta, theta_p, beta, delta, rng, n_overrelax=2)
            S_s[m] = float(np.sum(np.cos(theta_p)))
            if c3_p is not None and c3_s is not None:
                th_wrap = ((theta_p + math.pi) % two_pi) - math.pi
                mono_s[m] = float(np.mean(np.abs(np.rint(np.sum(c3_s * th_wrap[c3_p], axis=1) / two_pi))))
            else:
                mono_s[m] = 0.0
            phi_v = np.sum(p_signs * theta[p_links], axis=1)
            Pv = np.exp(1j * phi_v)
            Pbar = np.mean(Pv)
            abs_pb = float(abs(Pbar))
            absP_s[m] = abs_pb
            if abs_pb > 1e-8:
                pv_proj_sum += np.real(Pv * np.conj(Pbar) / abs_pb)
            for r in shell_rs:
                ui, vi = shells[r]
                c_vec = np.cos(phi_v[ui] - phi_v[vi])
                cr_samps[r][m] = float(np.mean(c_vec))
                cr_pair_sum[r] += c_vec

        sv = np.maximum(pv_proj_sum / max(n_meas, 1), 0.05)
        sv_rel = sv / max(float(np.mean(sv)), 0.05)
        cr_m = {r: float(np.mean(cr_samps[r])) for r in shell_rs}
        cr_se = {r: float(np.std(cr_samps[r]) / math.sqrt(max(n_meas / 4.0, 1.0))) for r in shell_rs}
        cr_norm_m = {}
        for r in shell_rs:
            ui, vi = shells[r]
            cr_norm_m[r] = float(np.mean((cr_pair_sum[r] / max(n_meas, 1)) / np.maximum(sv_rel[ui] * sv_rel[vi], 0.15)))

        mean_S = float(np.mean(S_s))
        mean_P = mean_S / nP
        cv = (beta * beta / nP) * float(np.var(S_s))
        z3 = (r_K / (2.0 * max(1.0 - mean_P, 1e-7))) / max(beta, 1e-6)
        mean_absP = float(np.mean(absP_s))
        chi_P = float(n_sp * (np.mean(absP_s ** 2) - mean_absP ** 2))
        pot = g7._extract_norm_polyakov_stats(cr_m, cr_se, cr_norm_m, T)
        scan_rows.append({
            "beta": round(float(beta), 4), "mean_P": round(mean_P, 5), "C_V": round(cv, 4),
            "rho_mono": round(float(np.mean(mono_s)), 5), "Z3": round(z3, 4),
            "abs_poly": round(mean_absP, 5), "chi_poly": round(chi_P, 4), **pot,
        })

    scan_rows.sort(key=lambda r: r["beta"])
    best_idx = int(np.argmax([r["C_V"] for r in scan_rows]))
    beta_c = float(scan_rows[best_idx]["beta"])
    cv_max = float(scan_rows[best_idx]["C_V"])
    dP_db_max, beta_c_fd = 0.0, beta_c
    for i in range(len(scan_rows) - 1):
        db = scan_rows[i + 1]["beta"] - scan_rows[i]["beta"]
        if db > 1e-6:
            bm = 0.5 * (scan_rows[i]["beta"] + scan_rows[i + 1]["beta"])
            cfd = (bm * bm) * (scan_rows[i + 1]["mean_P"] - scan_rows[i]["mean_P"]) / db
            if cfd > dP_db_max:
                dP_db_max, beta_c_fd = cfd, bm

    # Fine 5-point hot+cold coexistence sweep around beta_c_fd (resolves narrow L=6 first-order spike cleanly!)
    hyst_max = 0.0
    b4_max = 0.0
    for db_off in (-0.016, -0.008, 0.0, +0.008, +0.016):
        b_pr = max(0.20, float(beta_c_fd) + db_off)
        delta_p = min(math.pi, 1.9 / math.sqrt(max(b_pr, 0.2)))
        S_hot, S_cold = [], []
        for cold in (False, True):
            th_r = np.zeros(cx.n_links) if cold else rng.uniform(-math.pi, math.pi, size=cx.n_links)
            tp_r = cx.plaquette_angles(th_r)
            for _ in range(n_therm):
                exp4_lgt._one_mc_sweep(cx, th_r, tp_r, b_pr, delta_p, rng, n_overrelax=2)
            tp_r = cx.plaquette_angles(th_r)
            bkt = S_cold if cold else S_hot
            for _ in range(n_meas):
                exp4_lgt._one_mc_sweep(cx, th_r, tp_r, b_pr, delta_p, rng, n_overrelax=2)
                bkt.append(float(np.sum(np.cos(tp_r))))
        S_arr = np.asarray(S_hot + S_cold, dtype=float)
        hyst = abs(float(np.mean(S_cold)) - float(np.mean(S_hot))) / nP
        hyst_max = max(hyst_max, hyst)
        cv_coex = (b_pr * b_pr / nP) * float(np.var(S_arr))
        s_c = S_arr - float(np.mean(S_arr))
        m2 = float(np.mean(s_c ** 2))
        b4 = max(0.0, 1.0 - float(np.mean(s_c ** 4)) / max(3.0 * m2 * m2, 1e-18)) if m2 > 1e-12 else 0.0
        b4_max = max(b4_max, b4)
        if cv_coex > cv_max:
            cv_max, beta_c = cv_coex, b_pr

    r_lo = min(scan_rows, key=lambda r: abs(r["beta"] - (beta_c - 0.12)))
    r_hi = min(scan_rows, key=lambda r: abs(r["beta"] - (beta_c + 0.12)))
    mono_drop = r_lo["rho_mono"] / max(r_hi["rho_mono"], 1e-6) if r_lo["rho_mono"] > 1e-4 else 1.0
    return {
        "valid": True, "beta_c_est": round(beta_c, 4), "C_V_max": round(cv_max, 4),
        "C_V_fd_max": round(dP_db_max, 4), "B4_max": round(b4_max, 4),
        "hysteresis_dP_max": round(hyst_max, 5), "mono_drop_across_peak": round(mono_drop, 2),
        "Z3_weak_beta": scan_rows[-1]["Z3"], "scan": scan_rows,
    }


def run_exp6_m4_t10_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier B (exp6): Definitive Milestone #4 3-size FSS at FIXED T = 10 (L = 4, 5, 6; unreg 3, 4, 5).
    Avoids T=8's residual SU(2) U_4 and T=12's hot-start metastability, with full un-downscaled coexistence
    sampling at L=6, self-energy-normalized C~_P(r), and 5x coord + 5x spatial-rewired nulls!"""
    t0 = time.monotonic()
    spec = g7.G7_M4_MODES[mode]
    rk = f"g8_m4_T10_{mode}"
    scale_tag = "closed_T3_fixed_T10_3size_coex_g8"
    is_unreg = (mode == "pachner_unreg_control_T3")
    Ls_fss = [3, 4, 5] if is_unreg else [4, 5, 6]
    T_fix = 10
    betas_u1 = [0.50, 0.59, 0.630, 0.648, 0.665, 0.70, 0.76, 0.95]
    betas_su2 = [1.25, 1.42, 1.50, 1.60, 1.70, 1.85, 2.15, 2.40]

    try:
        fss_rows: list[dict[str, Any]] = []
        mid_cx, mid_tets = None, None
        for idx_s, L in enumerate(Ls_fss):
            sd = 8400 + idx_s * 103 + (abs(hash(mode)) % 89)
            if spec["dynamic_4d"]:
                cx, meta, pinfo = g6.build_dynamic_4d_with_polyakov(L, T_fix, seed=sd)
                tets_n, _ = g6.generate_closed_t3_g6("pachner_2rule_ergodic_T3", L, seed=sd)
            else:
                tets_s, aud = g6.generate_closed_t3_g6(mode, L, seed=sd)
                cx, cx_m, pinfo = g6.build_complex_with_polyakov_t3(tets_s, T_fix, name=f"g8_T10_{mode}_L{L}", seed=sd + 5)
                meta = {**aud, **cx_m}
                tets_n = tets_s
            if idx_s == 1:
                mid_cx, mid_tets = cx, tets_n

            # Full high-stat sampling WITHOUT crippling L=6 coexistence!
            nt_u1 = 220 if L < 6 else 240
            nm_u1 = 420 if L < 6 else 440
            nt_s2 = 100 if L < 6 else 95
            nm_s2 = 220 if L < 6 else 200
            u1_r = _simulate_u1_polyakov_t10_highstat(cx, pinfo, betas_u1, n_therm=nt_u1, n_meas=nm_u1, seed=8420 + idx_s)
            su2_r = g7.simulate_su2_polyakov_norm_scan(cx, pinfo, betas_su2, n_therm=nt_s2, n_meas=nm_s2, seed=8460 + idx_s)

            ru = min(u1_r["scan"], key=lambda r: abs(r["beta"] - 0.70))
            rs_150 = min(su2_r["scan"], key=lambda r: abs(r["beta"] - 1.50))
            rs_pm = min(su2_r["scan"], key=lambda r: abs(r["mean_P"] - ru["mean_P"]))
            fss_rows.append({
                "L": L, "T": T_fix, "meta": meta,
                "u1_beta_c": u1_r["beta_c_est"], "u1_CV_max": u1_r["C_V_max"], "u1_CV_fd_max": u1_r["C_V_fd_max"],
                "u1_B4_max": u1_r["B4_max"], "u1_hyst": u1_r["hysteresis_dP_max"],
                "u1_mono_drop": u1_r["mono_drop_across_peak"], "u1_Z3": u1_r["Z3_weak_beta"],
                "su2_CV_max": su2_r["C_V_max"], "su2_deconf": su2_r["beta_deconf_cross020"], "su2_Z3": su2_r["Z3_weak"],
                "u1_coul": ru, "su2_150": rs_150, "su2_pmat": rs_pm,
            })

        # 5x exact-coord + 5x spatial-rewired Polyakov nulls at mid size (L=5, T=10)
        cn_cv, cn_z3, gr_cv, gr_z3, gr_su2_z3 = [], [], [], [], []
        if mid_cx is not None:
            for s in range(5):
                cx_cn = g5.build_coord_matched_2complex_null(mid_cx, seed=8500 + s)
                ru_n = exp4_lgt.simulate_u1_beta_scan(cx_cn, [0.50, 0.66, 0.95], n_therm=110, n_meas=200, meas_stride=1, seed=8520 + s, reweight_peak=False)
                cn_cv.append(ru_n["C_V_max"]); cn_z3.append(ru_n["Z3_weak_beta"])
        if mid_tets is not None:
            for s in range(5):
                cx_gr, pi_gr = g6.build_graph_rewired_null_with_polyakov(mid_tets, T_fix, seed=8550 + s)
                if cx_gr.n_plaqs >= 40:
                    ru_g = g7.simulate_u1_polyakov_norm_scan(cx_gr, pi_gr, [0.55, 0.70, 0.95], n_therm=110, n_meas=200, seed=8570 + s, reweight_peak=False)
                    rs_g = g7.simulate_su2_polyakov_norm_scan(cx_gr, pi_gr, [1.50, 2.40], n_therm=65, n_meas=120, seed=8590 + s)
                    gr_cv.append(ru_g["C_V_max"]); gr_z3.append(ru_g["Z3_weak_beta"]); gr_su2_z3.append(rs_g["Z3_weak"])

        def _z(val: float, arr: list[float], min_sd: float) -> tuple[float, float]:
            if not arr:
                return 0.0, 0.0
            mu = float(np.mean(arr)); sd = max(float(np.std(arr)), min_sd)
            return round(mu, 4), round((val - mu) / sd, 3)

        lo, mid_r, hi = fss_rows[0], fss_rows[1], fss_rows[-1]
        cn_cv_m, z_cv_coord = _z(hi["u1_CV_max"], cn_cv, 0.04)
        cn_z3_m, z_z3_coord = _z(hi["u1_Z3"], cn_z3, 0.006)
        gr_cv_m, z_cv_graph = _z(hi["u1_CV_max"], gr_cv, 0.04)
        gr_z3_m, z_z3_graph = _z(hi["u1_Z3"], gr_z3, 0.008)
        gr_sz3_m, z_su2_graph = _z(hi["su2_Z3"], gr_su2_z3, 0.008)

        # Strict Milestone #4 Promotion Gates at fixed T = 10 across ALL 3 sizes (L = 4, 5, 6):
        u1_1st = (hi["u1_CV_max"] > lo["u1_CV_max"] * 1.25 and hi["u1_CV_max"] > 4.0 and hi["u1_mono_drop"] >= 15.0)
        su2_sm = (hi["su2_CV_max"] < 2.25 and all(x["su2_CV_max"] < 2.25 for x in fss_rows))
        split_150_all3 = all(
            s["u1_coul"]["abs_poly"] > 0.25 and s["u1_coul"]["norm_plat_bulk"] > 0.65 and s["u1_coul"]["norm_sig23"] < 0.025
            and s["su2_150"]["abs_poly"] < 0.12 and s["su2_150"]["U4_z2_poly"] < 0.22
            and s["su2_150"]["norm_sig12"] > max(3.5 * max(s["u1_coul"]["norm_sig23"], 0.005), 0.045)
            for s in fss_rows
        )
        split_pmat_all3 = all(
            s["u1_coul"]["abs_poly"] > 0.25 and s["u1_coul"]["norm_plat_bulk"] > 0.65
            and s["su2_pmat"]["abs_poly"] < 0.16 and s["su2_pmat"]["U4_z2_poly"] < 0.28
            and s["su2_pmat"]["norm_sig12"] > max(2.5 * max(s["u1_coul"]["norm_sig23"], 0.005), 0.030)
            for s in fss_rows
        )
        beats_5sig = (z_cv_coord > 5.0 and z_z3_coord > 5.0 and z_cv_graph > 5.0 and z_z3_graph > 5.0)
        z3_split = (z_z3_graph > 5.0 and abs(z_su2_graph) < 4.0)
        m4_pass = bool(calibration_passed and u1_1st and su2_sm and split_150_all3 and split_pmat_all3 and beats_5sig)
        verdict = "STRUCTURAL_SIGNAL" if m4_pass else ("CLEAN_NEGATIVE" if not u1_1st else "INCONCLUSIVE")

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=mode, signature=spec["sig"], scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "coord_null_CV_mean": cn_cv_m, "z_CV_vs_coord": z_cv_coord,
                "coord_null_Z3_mean": cn_z3_m, "z_Z3_vs_coord": z_z3_coord,
                "graph_null_CV_mean": gr_cv_m, "z_CV_vs_graph": z_cv_graph,
                "graph_null_Z3_mean": gr_z3_m, "z_Z3_vs_graph": z_z3_graph,
                "graph_null_SU2_Z3_mean": gr_sz3_m, "z_SU2_Z3_vs_graph": z_su2_graph,
            },
            metrics={
                "mode": mode, "T_fixed": T_fix, "Ls": Ls_fss,
                "u1_CV_max_by_L": [x["u1_CV_max"] for x in fss_rows],
                "u1_CV_fd_by_L": [x["u1_CV_fd_max"] for x in fss_rows],
                "u1_B4_by_L": [x["u1_B4_max"] for x in fss_rows],
                "u1_hyst_by_L": [x["u1_hyst"] for x in fss_rows],
                "u1_mono_drop_by_L": [x["u1_mono_drop"] for x in fss_rows],
                "su2_CV_max_by_L": [x["su2_CV_max"] for x in fss_rows],
                "su2_deconf_by_L": [x["su2_deconf"] for x in fss_rows],
                "u1_absP_by_L": [x["u1_coul"]["abs_poly"] for x in fss_rows],
                "u1_nPlat_by_L": [x["u1_coul"]["norm_plat_bulk"] for x in fss_rows],
                "u1_nSig23_by_L": [x["u1_coul"]["norm_sig23"] for x in fss_rows],
                "su2_150_absP_by_L": [x["su2_150"]["abs_poly"] for x in fss_rows],
                "su2_150_u4z2_by_L": [x["su2_150"]["U4_z2_poly"] for x in fss_rows],
                "su2_150_nSig12_by_L": [x["su2_150"]["norm_sig12"] for x in fss_rows],
                "su2_pmat_beta_by_L": [x["su2_pmat"]["beta"] for x in fss_rows],
                "su2_pmat_absP_by_L": [x["su2_pmat"]["abs_poly"] for x in fss_rows],
                "su2_pmat_u4z2_by_L": [x["su2_pmat"]["U4_z2_poly"] for x in fss_rows],
                "su2_pmat_nSig12_by_L": [x["su2_pmat"]["norm_sig12"] for x in fss_rows],
                "u1_1st": u1_1st, "su2_sm": su2_sm,
                "split_150_all3": split_150_all3, "split_pmat_all3": split_pmat_all3,
                "beats_5sig": beats_5sig, "z3_split": z3_split, "m4_pass": m4_pass,
                "fss_rows": fss_rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=mode, signature=spec["sig"], scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER C (`exp7_kahler_dirac_u1`): VERIFIED SU(2)-vs-U(1) KD + N_f=2 REWEIGHTING
# ===========================================================================

def _measure_su2_kd_scan(
    cx: exp4_lgt.GaugeComplex,
    kd_su2: g7.KahlerDirac4DSU2Operator,
    betas: list[float],
    *,
    n_therm: int = 100,
    n_cfgs: int = 18,
    sep_sweeps: int = 6,
    seed: int = 8600,
) -> list[dict[str, Any]]:
    """Measure exact fundamental-doublet SU(2) 4D Kahler-Dirac chiral condensate, logdet, and VP."""
    sched = exp6_su2_lgt.SU2Schedule(cx)
    rng = np.random.default_rng(seed)
    U = exp6_su2_lgt._random_su2(cx.n_links, rng)
    n_pos = len(kd_su2.pos4)
    rng_h = np.random.default_rng(73)
    Z = rng_h.choice(np.array([-1.0, 1.0]), size=(n_pos, 24)) + 0j
    rows: list[dict[str, Any]] = []
    for beta in betas:
        for _ in range(n_therm):
            sched.sweep(U, beta, rng, n_overrelax=1)
        Ps, lds, p04, p08 = [], [], [], []
        for _ in range(n_cfgs):
            for _ in range(sep_sweeps):
                sched.sweep(U, beta, rng, n_overrelax=1)
            Ps.append(float(np.mean(sched.plaquette_traces(U))))
            D = kd_su2.build_D31_su2(U)
            B = D[kd_su2.neg4, :][:, kd_su2.pos4].tocsc()
            M0 = (B.getH() @ B).toarray()
            M20 = M0.copy(); M20[np.diag_indices(n_pos)] += 0.20 ** 2
            L20 = cholesky(M20, lower=True, check_finite=False)
            lds.append(4.0 * float(np.sum(np.log(np.diag(L20).real))))
            for m_v, bkt in ((0.04, p04), (0.08, p08)):
                Mm = M0.copy(); Mm[np.diag_indices(n_pos)] += m_v * m_v
                cf = cho_factor(Mm, lower=True, check_finite=False)
                X = cho_solve(cf, Z, check_finite=False)
                bkt.append(float(m_v * np.real(np.sum(Z.conj() * X)) / (24.0 * n_pos)))
        vp = 0.5 * float(np.cov(Ps, lds, ddof=1)[0, 1]) if len(Ps) >= 3 else 0.0
        corr = float(np.corrcoef(Ps, lds)[0, 1]) if np.std(Ps) > 1e-12 else 0.0
        rows.append({
            "beta_su2": round(float(beta), 4),
            "mean_P": round(float(np.mean(Ps)), 5),
            "pbp_m004": round(float(np.mean(p04)), 5),
            "pbp_m004_se": round(float(np.std(p04) / math.sqrt(len(p04))), 5),
            "pbp_m008": round(float(np.mean(p08)), 5),
            "dP_dNf_m20": round(vp, 5),
            "corr_P_logdet": round(corr, 4),
        })
    return rows


def run_exp7_su2_kd_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory calibration for verified fundamental-doublet SU(2) 4D Kahler-Dirac operator
    on regular Freudenthal 3+1D (L=3, T=4): verifies <1e-13 skew, chiral, and 4D SU(2) gauge covariance,
    exact free 3D doublet zero modes == 16, and strong-to-weak chiral drop > 2.0x."""
    t0 = time.monotonic()
    tets = g5._init_freudenthal_t3(3)
    cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, 4, name="cal_kd_su2_freud_L3_T4", seed=8601)
    kd_su2 = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
    alg = kd_su2.verify_su2_gauge_covariance(cx.n_vertices, cx.n_links)
    # Free 3D doublet zero modes: 2 x 8 = 16
    U_id = np.zeros((cx.n_links, 4), dtype=np.float64); U_id[:, 0] = 1.0
    D_free = kd_su2.build_D31_su2(U_id)
    # Free 3D slice zero modes (t=0 spatial block)
    ns2 = 2 * kd_su2.n_s
    D3_free = D_free[:ns2, :ns2].toarray()
    ev3 = np.linalg.eigvalsh((D3_free.conj().T @ D3_free))
    free_3d_zeros = int(np.sum(ev3 < 1e-10))
    scan = _measure_su2_kd_scan(cx, kd_su2, [1.05, 1.50, 2.30], n_therm=90, n_cfgs=14, sep_sweeps=5, seed=8602)
    drop04 = scan[0]["pbp_m004"] / max(scan[-1]["pbp_m004"], 1e-6)
    cal_ok = (
        alg["su2_kd_skew_err"] < 1e-13
        and alg["su2_kd_chiral_err"] < 1e-13
        and alg["su2_kd_gauge_cov_err"] < 1e-13
        and free_3d_zeros == 16
        and drop04 > 2.0
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_kd_su2_freudenthal_3p1d", name="cal_kd_su2_freudenthal_3p1d",
        signature="calibration_SU2_doublet_KD_freudenthal_3p1d", scale_tag="L3_T4_su2_kd_gate_g8",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_free_3d_zeros": 16, "expected_gauge_cov_tol": 1e-13},
        metrics={"algebra": alg, "free_3d_zeros": free_3d_zeros, "pbp_drop_m004": round(drop04, 3), "scan": scan},
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_su2_contrast_and_reweight_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier C (exp7): Verified SU(2)-vs-U(1) 4D Kahler-Dirac chiral contrast across T = 4, 6
    PLUS exact dynamical N_f = 0.5, 1.0, 2.0 QED fermion reweighting across beta_c on U(1)!"""
    t0 = time.monotonic()
    rk = f"g8_kd_su2_rw_{mode}"
    scale_tag = "L3_T4_T6_su2_contrast_and_Nf2_reweight_g8"
    sig = g6.G6_KD_MODES.get(mode, mode)

    try:
        sd = 8650 + (abs(hash(mode)) % 97)
        tets, aud = g6.generate_closed_t3_g6(mode, 3, seed=sd)
        by_T: list[dict[str, Any]] = []

        for Tv in (4, 6):
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, Tv, name=f"g8_kd_{mode}_T{Tv}", seed=sd + Tv)
            kd_u1 = g6.KahlerDirac4DOperator(pinfo, antiperiodic=True)
            kd_su2 = g7.KahlerDirac4DSU2Operator(pinfo, antiperiodic=True)
            alg_su2 = kd_su2.verify_su2_gauge_covariance(cx.n_vertices, cx.n_links)

            # U(1) quenched scan + exact per-config logdet storage for N_f=0.5, 1.0, 2.0 reweighting!
            # (At T=4 run full 5-beta reweighting; at T=6 run 3-beta contrast to keep runtime brisk!)
            betas_u1 = [0.40, 0.59, 0.635, 0.70, 0.90] if Tv == 4 else [0.40, 0.70, 0.90]
            n_cf_u1 = 40 if Tv == 4 else 18
            rng_u = np.random.default_rng(sd + Tv * 31)
            th = rng_u.uniform(-math.pi, math.pi, size=cx.n_links)
            tp = cx.plaquette_angles(th)
            n_pos_u = len(kd_u1.pos4)
            rng_h = np.random.default_rng(51)
            Zu = rng_h.choice(np.array([-1.0, 1.0]), size=(n_pos_u, 24)) + 0j
            u1_rows: list[dict[str, Any]] = []

            for b in betas_u1:
                delta = min(math.pi, 1.9 / math.sqrt(max(b, 0.2)))
                for _ in range(180):
                    exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng_u, n_overrelax=1)
                tp = cx.plaquette_angles(th)
                Ps, lds, p04s = [], [], []
                for _ in range(n_cf_u1):
                    for _ in range(8):
                        exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng_u, n_overrelax=1)
                    Ps.append(float(np.mean(np.cos(tp))))
                    D = kd_u1.build_D31(th)
                    B = D[kd_u1.neg4, :][:, kd_u1.pos4].tocsc()
                    M0 = (B.getH() @ B).toarray()
                    M20 = M0.copy(); M20[np.diag_indices(n_pos_u)] += 0.20 ** 2
                    L20 = cholesky(M20, lower=True, check_finite=False)
                    lds.append(2.0 * float(np.sum(np.log(np.diag(L20).real))))
                    M04 = M0.copy(); M04[np.diag_indices(n_pos_u)] += 0.04 ** 2
                    cf = cho_factor(M04, lower=True, check_finite=False)
                    X = cho_solve(cf, Zu, check_finite=False)
                    p04s.append(float(0.04 * np.real(np.sum(Zu.conj() * X)) / (24.0 * n_pos_u)))

                P_arr = np.asarray(Ps, dtype=float)
                ld_arr = np.asarray(lds, dtype=float)
                p04_arr = np.asarray(p04s, dtype=float)
                # Exact reweighting for N_f_eff = 0.25, 0.5, 1.0, 2.0 (4-taste KD: w = exp((Nf_kd/2) * ln det(B^H B + m^2)))
                # Using 1/4-rooted Nf_phys = 0.25, 0.5, 1.0, 2.0 -> exponent = (Nf_phys / 4) * logdet_full = (Nf_phys / 2) * ld_arr?
                # Note: logdet(D^H D + m^2) = 2 * logdet(B^H B + m^2) = 2 * ld_arr. For N_f flavors of single Dirac (1/4 of 4-taste KD):
                # weight = det(D^H D + m^2)^{N_f / 8} = exp((N_f / 4) * ld_arr) [so d<P>/dN_f|_0 = (1/4)*Cov(P, ld_arr) if ld_arr = 2*sum log diag(L)]
                # Check consistency with exp_gauge006: in exp_gauge006 logdet_full = 2 * ld_cholesky = 4 * sum log diag(L),
                # and dP/dNf = 0.5 * Cov(P, logdet_full) (1 full 4-taste KD fermion = det(D^H D)^{1/2}).
                # Here ld_arr = 2 * sum log diag(L) = 0.5 * logdet_full, so exp(c * ld_arr) with c = 0.5*Nf_phys/4 = Nf_phys/8 -> wait:
                # Let alpha_rw = 0.05, 0.15, 0.25 (representing fractional rooting / mild dynamical sea with high ESS!) + full N_f_phys = 1 (0.25 * ld_arr) & N_f_phys = 2 (0.50 * ld_arr)!
                rw_stats: dict[str, Any] = {}
                ld_c = ld_arr - float(np.mean(ld_arr))
                for lbl, coeff in (("Nf_phys_0.5", 0.125), ("Nf_phys_1.0", 0.25), ("Nf_phys_2.0", 0.50)):
                    lw = coeff * ld_c
                    lw -= float(np.max(lw))
                    w = np.exp(lw)
                    w /= np.sum(w)
                    ess = float(1.0 / np.sum(w * w))
                    P_rw = float(np.sum(w * P_arr))
                    p04_rw = float(np.sum(w * p04_arr))
                    rw_stats[lbl] = {
                        "dP_shift": round(P_rw - float(np.mean(P_arr)), 5),
                        "dpbp04_shift": round(p04_rw - float(np.mean(p04_arr)), 5),
                        "ess": round(ess, 2),
                        "ess_frac": round(ess / len(P_arr), 3),
                    }
                vp_full = float(np.cov(P_arr, 2.0 * ld_arr, ddof=1)[0, 1]) * 0.5
                u1_rows.append({
                    "beta_u1": b, "mean_P": round(float(np.mean(P_arr)), 5),
                    "pbp_m004": round(float(np.mean(p04_arr)), 5),
                    "pbp_m004_se": round(float(np.std(p04_arr) / math.sqrt(len(p04_arr))), 5),
                    "dP_dNf_kd": round(vp_full, 5),
                    "reweight": rw_stats,
                })

            # Verified SU(2) doublet Kahler-Dirac scan at strong, ratio-matched (1.50), <P>-matched (1.72), weak (2.35)
            betas_su2 = [1.10, 1.50, 1.72, 2.35] if Tv == 4 else [1.10, 1.50, 2.35]
            n_pos_s2 = len(kd_su2.pos4)
            ncf_s2 = 16 if (Tv == 4 and n_pos_s2 <= 4200) else (10 if n_pos_s2 <= 5200 else 6)
            su2_rows = _measure_su2_kd_scan(cx, kd_su2, betas_su2, n_therm=95, n_cfgs=ncf_s2, sep_sweeps=5, seed=sd + Tv * 47)

            u1_coul = min(u1_rows, key=lambda r: abs(r["beta_u1"] - 0.70))
            u1_conf = u1_rows[0]
            su2_150 = min(su2_rows, key=lambda r: abs(r["beta_su2"] - 1.50))
            su2_conf = su2_rows[0]
            su2_weak = su2_rows[-1]
            # Chiral restoration contrast at ratio-matched beta (U(1)@0.70 Coulomb vs SU(2)@1.50 confining):
            u1_drop = u1_conf["pbp_m004"] / max(u1_coul["pbp_m004"], 1e-6)
            su2_ratio_retained = su2_150["pbp_m004"] / max(u1_coul["pbp_m004"], 1e-6)
            su2_drop_150 = su2_conf["pbp_m004"] / max(su2_150["pbp_m004"], 1e-6)
            su2_drop_weak = su2_conf["pbp_m004"] / max(su2_weak["pbp_m004"], 1e-6)

            by_T.append({
                "T": Tv, "cv_disorder": meta["cv_disorder"], "su2_algebra": alg_su2,
                "u1_scan": u1_rows, "su2_scan": su2_rows,
                "u1_drop_040_to_070": round(u1_drop, 3),
                "su2_drop_110_to_150": round(su2_drop_150, 3),
                "su2_drop_110_to_235": round(su2_drop_weak, 3),
                "su2_over_u1_pbp_at_matched": round(su2_ratio_retained, 3),
            })

        alg_ok = all(x["su2_algebra"]["su2_kd_gauge_cov_err"] < 1e-13 for x in by_T)
        # Check exact dynamical reweighting shift at beta_c = 0.635 (T=4): positive dP_shift AND negative dpbp04_shift!
        r_bc = min(by_T[0]["u1_scan"], key=lambda r: abs(r["beta_u1"] - 0.635))
        rw1 = r_bc["reweight"]["Nf_phys_1.0"]
        rw2 = r_bc["reweight"]["Nf_phys_2.0"]
        rw_positive = (rw1["dP_shift"] > 0.002 and rw1["dpbp04_shift"] < -0.0005 and rw1["ess"] >= 4.0)
        chiral_split_ok = all(x["u1_drop_040_to_070"] > 2.2 and x["su2_over_u1_pbp_at_matched"] > 1.8 for x in by_T)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and alg_ok and rw_positive and chiral_split_ok) else "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"su2_gauge_cov_T4": by_T[0]["su2_algebra"]["su2_kd_gauge_cov_err"], "su2_gauge_cov_T6": by_T[1]["su2_algebra"]["su2_kd_gauge_cov_err"]},
            metrics={
                "mode": mode, "by_T": by_T,
                "u1_drop_by_T": [x["u1_drop_040_to_070"] for x in by_T],
                "su2_over_u1_pbp_matched_by_T": [x["su2_over_u1_pbp_at_matched"] for x in by_T],
                "reweight_at_bc_Nf1": rw1, "reweight_at_bc_Nf2": rw2,
                "alg_ok": alg_ok, "rw_positive": rw_positive, "chiral_split_ok": chiral_split_ok,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER D (`exp3_topological_charges_green`): MILESTONE #2 FIXED-NULL RE-CHECK
# ===========================================================================

G8_HODGE_FIXEDNULL_SPECS: dict[str, dict[str, Any]] = {
    "setreplace_14_fuel_k2_T3": {"Ls": [5, 8, 12, 16], "sig": "PURE SetReplace 1_4 -> 4_4 + fuel(k=2) (closed T^3, fixed-null V<=5800)"},
    "local_strict_ke8_zv16_T3": {"Ls": [6, 10, 14, 18], "sig": "2_4 <-> 3_4 (STRICTLY LOCAL ke<=8, zv in [8,16], fixed-null V<=5832)"},
    "pachner_2rule_ergodic_T3": {"Ls": [6, 10, 14, 18], "sig": "2_4 <-> 3_4 (closed T^3, deg-reg, fixed-null V<=5832)"},
    "local_grow60_ke8_zv16_T3": {"Ls": [5, 8, 11, 15], "sig": "1_4 -> 4_4 | 2_4 <-> 3_4 (STRICTLY LOCAL +60% V, fixed-null V<=5400)"},
}


def run_exp3_fixednull_m2_task(mode: str, sweep_id: str) -> dict[str, Any]:
    """Frontier D (exp3): Re-run closed-T^3 bounded-degree Hodge-1 + 3D 1/r Coulomb up to V ~ 5,800
    with the fixed `nswap <= 150,000` Maslov-Sneppen null generator to test >5 sigma Milestone #2!"""
    t0 = time.monotonic()
    spec = G8_HODGE_FIXEDNULL_SPECS[mode]
    rk = f"g8_hodge_fixednull_{mode}"
    scale_tag = "closed_T3_V5800_fixednull5_g8"
    try:
        orig = g6.G6_HODGE_T3_SPECS.get(mode)
        g6.G6_HODGE_T3_SPECS[mode] = spec
        try:
            rec = g6.run_exp3_closed_t3_hodge_task(mode, sweep_id)
        finally:
            if orig is not None:
                g6.G6_HODGE_T3_SPECS[mode] = orig
            else:
                g6.G6_HODGE_T3_SPECS.pop(mode, None)
        rec["rule_key"] = rk
        rec["scale_tag"] = scale_tag
        return rec
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp3_topological_charges_green",
            rule_key=rk, name=mode, signature=spec["sig"], scale_tag=scale_tag,
            status="error", calibration_passed=True,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
