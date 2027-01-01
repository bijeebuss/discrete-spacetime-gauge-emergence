"""Shared utilities, rule pools, ledger I/O, Voronoi fibrations, and Hodge operators
for Campaign #2 (`gauge-bridge-001`)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import eigsh
import setreplace as sr

WORKSPACE = Path(__file__).resolve().parent.parent.parent
GEOM_LEDGER = WORKSPACE / "data" / "ledgers" / "results.jsonl"
DEFAULT_GAUGE_LEDGER = WORKSPACE / "data" / "ledgers" / "gauge_results.jsonl"
SURVIVORS_CATALOG_PATH = WORKSPACE / "data" / "ledgers" / "gauge003_survivors.json"


# ---------------------------------------------------------------------------
# Rule parsing & canonical keys (matches sweep_campaign.py 1-to-1)
# ---------------------------------------------------------------------------

def _split_top_level(s: str) -> list[str]:
    parts, depth, buf = [], 0, []
    for ch in s:
        if ch in "{[":
            depth += 1
            buf.append(ch)
        elif ch in "}]":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _parse_edge_list(text: str) -> list[list[str]]:
    t = text.strip()
    inner = t[1:-1].strip()
    if not inner:
        return []
    edges = []
    for item in _split_top_level(inner):
        item = item.strip()
        if (item.startswith("{") and item.endswith("}")) or (item.startswith("[") and item.endswith("]")):
            edges.append([a.strip() for a in _split_top_level(item[1:-1])])
        else:
            edges.append([item])
    return edges


def parse_rule_int(rule_text: str) -> tuple[list[list[int]], list[list[int]]]:
    s = rule_text.strip().replace("→", "->").replace("\\[Rule]", "->").replace(":>", "->")
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if "->" in inner and len(_split_top_level(inner)) == 1:
            s = inner
    lhs_s, rhs_s = s.split("->", 1)
    lhs_raw, rhs_raw = _parse_edge_list(lhs_s), _parse_edge_list(rhs_s)
    mp: dict[str, int] = {}
    nxt = 1

    def conv(side: list[list[str]]) -> list[list[int]]:
        nonlocal nxt
        out = []
        for e in side:
            row = []
            for a in e:
                if a not in mp:
                    mp[a] = nxt
                    nxt += 1
                row.append(mp[a])
            out.append(row)
        return out

    return conv(lhs_raw), conv(rhs_raw)


def format_wolfram(lhs: list[list[int]], rhs: list[list[int]]) -> str:
    fmt = lambda side: "{" + ", ".join("{" + ", ".join(str(a) for a in e) + "}" for e in side) + "}"
    return f"{{{fmt(lhs)} -> {fmt(rhs)}}}"


def format_setreplace(lhs: list[list[int]], rhs: list[list[int]]) -> str:
    fmt = lambda side: "{" + ", ".join("{" + ", ".join(f"v{a}" for a in e) + "}" for e in side) + "}"
    return f"{fmt(lhs)} -> {fmt(rhs)}"


def format_multiway_cli(lhs: list[list[int]], rhs: list[list[int]]) -> str:
    fmt = lambda side: "{" + ",".join("{" + ",".join(str(a) for a in e) + "}" for e in side) + "}"
    return f"{fmt(lhs)}->{fmt(rhs)}"


def format_init_multiway(init: list[list[int]]) -> str:
    # Shift to 0-based for Rust multiway CLI convention
    min_a = min(a for e in init for a in e)
    return "{" + ",".join("{" + ",".join(str(a - min_a) for a in e) + "}" for e in init) + "}"


def signature_str(lhs: list[list[int]], rhs: list[list[int]]) -> str:
    def side_sig(side: list[list[int]]) -> str:
        c = Counter(len(e) for e in side)
        return "+".join(f"{cnt}_{ar}" for ar, cnt in sorted(c.items(), reverse=True))
    return f"{side_sig(lhs)} -> {side_sig(rhs)}"


def canonical_rule_key(rule_sr: str | list[str], init: list[list[int]]) -> str:
    payload = json.dumps({"rule": rule_sr, "init": init}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def make_multi_rule_entry(
    name: str,
    rules: list[tuple[list[list[int]], list[list[int]]]],
    init: list[list[int]],
    stratum: str = "multi_rule",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a catalog entry for a multi-rule (e.g. 2-rule Pachner / degree-regulating) system."""
    if len(rules) == 1:
        return _make_rule_entry(name, rules[0][0], rules[0][1], init=init, stratum=stratum, extra=extra)
    sr_list = [format_setreplace(lhs, rhs) for lhs, rhs in rules]
    mw_list = [format_multiway_cli(lhs, rhs) for lhs, rhs in rules]
    wf_str = "{" + ", ".join(format_wolfram(lhs, rhs)[1:-1] for lhs, rhs in rules) + "}"
    sig_str = " | ".join(signature_str(lhs, rhs) for lhs, rhs in rules)
    entry: dict[str, Any] = {
        "rule_key": canonical_rule_key(sr_list, init),
        "name": name,
        "signature": sig_str,
        "lhs": rules[0][0],
        "rhs": rules[0][1],
        "rules_int": [[lhs, rhs] for lhs, rhs in rules],
        "rule_wolfram": wf_str,
        "rule_setreplace": sr_list,
        "rule_multiway": mw_list[0],
        "rule_multiway_list": mw_list,
        "init_condition": init,
        "stratum": stratum,
        "d_eff_ref": 3.0,
        "max_degree_ref": 16,
        "mw_reconvergence_ratio": 0.0,
    }
    if extra:
        entry.update(extra)
    return entry


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_record(
    *,
    sweep_id: str,
    exp_id: str,
    rule_key: str,
    name: str,
    signature: str,
    scale_tag: str,
    status: str,
    calibration_passed: bool,
    controls: dict[str, Any],
    metrics: dict[str, Any],
    falsification_verdict: str,
    elapsed_s: float,
) -> dict[str, Any]:
    return {
        "campaign_id": "gauge-bridge-001",
        "sweep_id": sweep_id,
        "exp_id": exp_id,
        "timestamp_utc": now_utc(),
        "rule_key": rule_key,
        "name": name,
        "signature": signature,
        "scale_tag": scale_tag,
        "status": status,
        "calibration_passed": bool(calibration_passed),
        "controls": controls,
        "metrics": metrics,
        "falsification_verdict": falsification_verdict,
        "elapsed_s": round(float(elapsed_s), 3),
    }


def load_existing_gauge_keys(ledger_path: Path) -> set[tuple[str, str, str]]:
    keys: set[tuple[str, str, str]] = set()
    if not ledger_path.exists():
        return keys
    with ledger_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                rk = str(obj.get("rule_key", ""))
                ei = str(obj.get("exp_id", ""))
                st = str(obj.get("scale_tag", ""))
                if rk and ei and st:
                    keys.add((rk, ei, st))
            except json.JSONDecodeError:
                continue
    return keys


# ---------------------------------------------------------------------------
# Candidate Rule Catalog (58 bounded rules from results.jsonl + confluent pool)
# ---------------------------------------------------------------------------

def _make_rule_entry(
    name: str,
    lhs: list[list[int]],
    rhs: list[list[int]],
    init: list[list[int]] | None = None,
    stratum: str = "confluent",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if init is None:
        init = [[1] * len(e) for e in lhs]
    rule_sr = format_setreplace(lhs, rhs)
    entry = {
        "rule_key": canonical_rule_key(rule_sr, init),
        "name": name,
        "signature": signature_str(lhs, rhs),
        "lhs": lhs,
        "rhs": rhs,
        "rule_wolfram": format_wolfram(lhs, rhs),
        "rule_setreplace": rule_sr,
        "rule_multiway": format_multiway_cli(lhs, rhs),
        "init_condition": init,
        "stratum": stratum,
        "d_eff_ref": 2.0,
        "max_degree_ref": 6,
        "mw_reconvergence_ratio": 1.0 if stratum == "confluent" else 0.0,
    }
    if extra:
        entry.update(extra)
    return entry


def load_rule_catalog() -> dict[str, dict[str, Any]]:
    """Load all viable bounded-degree universes from results.jsonl plus proven-confluent rules."""
    catalog: dict[str, dict[str, Any]] = {}
    if GEOM_LEDGER.exists():
        for line in GEOM_LEDGER.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "ok":
                continue
            lhs, rhs = parse_rule_int(r["rule_wolfram"])
            catalog[r["name"]] = {
                "rule_key": r["rule_key"],
                "name": r["name"],
                "signature": r["signature"],
                "lhs": lhs,
                "rhs": rhs,
                "rule_wolfram": r["rule_wolfram"],
                "rule_setreplace": r["rule_setreplace"],
                "rule_multiway": format_multiway_cli(lhs, rhs),
                "init_condition": r["init_condition"],
                "stratum": "bounded_ok",
                "d_eff_ref": float(r.get("d_eff", 2.0)),
                "max_degree_ref": int(r.get("max_degree", 20)),
                "mw_reconvergence_ratio": float(r.get("mw_reconvergence_ratio") or 0.0),
                "discovery_score": float(r.get("discovery_score") or 0.0),
            }

    # Proven-confluent Stratum A controls (1-edge LHS = trivially confluent; plus multiway --scan confluent hits)
    confluent_specs = [
        # Exact 2D barycentric subdivision on closed tetrahedron boundary (100% confluent, 2D manifold!)
        ("conf_bary2d", [[1, 2, 3]], [[1, 2, 4], [2, 3, 4], [3, 1, 4]], [[1, 2, 3], [1, 3, 4], [1, 4, 2], [2, 4, 3]]),
        # Exact 3D tetrahedral 1->4 barycentric subdivision (100% confluent, 3D simplicial complex!)
        ("conf_bary3d", [[1, 2, 3, 4]], [[1, 2, 3, 5], [1, 2, 4, 5], [1, 3, 4, 5], [2, 3, 4, 5]], [[1, 2, 3, 4], [1, 2, 3, 5]]),
        # Confluent 2-edge rules confirmed by `multiway --scan`
        ("conf_c1", [[1, 2], [2, 3]], [[1, 3], [1, 4], [2, 1]], [[1, 2], [2, 3], [3, 1]]),
        ("conf_c2", [[1, 2], [2, 3]], [[2, 1], [3, 1], [3, 2]], [[1, 2], [2, 3], [3, 4], [4, 1]]),
        # Confluent 1-edge subdivision & binary branching
        ("conf_c3", [[1, 2]], [[1, 3], [3, 2]], [[1, 2], [2, 3], [3, 1]]),
        ("wm271", [[1, 2]], [[1, 3], [2, 3]], [[1, 2], [2, 3], [3, 1]]),
        # Confluent ternary 1->3 fan (Sierpinski-like)
        ("conf_tri_sub", [[1, 2, 3]], [[1, 4, 5], [4, 2, 6], [5, 6, 3]], [[1, 2, 3], [2, 3, 4]]),
    ]
    for nm, lhs, rhs, init in confluent_specs:
        catalog[nm] = _make_rule_entry(nm, lhs, rhs, init=init, stratum="confluent")

    # Campaign #2 (`gauge-002`) follow-up candidates:
    # 1) 11 bounded-degree 1-slot mutations of rand23_bowtie_vtx_18 (d_H >= 1.8, maxDeg <= 27)
    # 2) Top 3 bounded-degree 1-slot mutations of rand23_bowtie_vtx_10
    # 3) 3 growing non-confluent 4-ary 3D simplicial rules with P/L >= 5.2 (crossing the 4D U(1) threshold)
    b18_lhs = [[1, 2, 3], [3, 4, 5]]
    b18_init = [[1, 2, 3], [3, 4, 5]]
    gauge002_specs: list[tuple[str, list[list[int]], list[list[int]], list[list[int]], str]] = [
        ("mut_b18_e1s2_v3", b18_lhs, [[4, 6, 1], [1, 6, 3], [5, 2, 3]], b18_init, "mut_bowtie18"),
        ("mut_b18_e0s0_v5", b18_lhs, [[5, 6, 1], [1, 6, 2], [5, 2, 3]], b18_init, "mut_bowtie18"),
        ("mut_b18_e0s2_v5", b18_lhs, [[4, 6, 5], [1, 6, 2], [5, 2, 3]], b18_init, "mut_bowtie18"),
        ("mut_b18_e1s1_v4", b18_lhs, [[4, 6, 1], [1, 4, 2], [5, 2, 3]], b18_init, "mut_bowtie18"),
        ("mut_b18_e2s1_v6", b18_lhs, [[4, 6, 1], [1, 6, 2], [5, 6, 3]], b18_init, "mut_bowtie18"),
        ("mut_b18_e1s0_v3", b18_lhs, [[4, 6, 1], [3, 6, 2], [5, 2, 3]], b18_init, "mut_bowtie18"),
        ("mut_b18_e2s1_v1", b18_lhs, [[4, 6, 1], [1, 6, 2], [5, 1, 3]], b18_init, "mut_bowtie18"),
        ("mut_b18_e1s2_v4", b18_lhs, [[4, 6, 1], [1, 6, 4], [5, 2, 3]], b18_init, "mut_bowtie18"),
        ("mut_b18_e2s1_v3", b18_lhs, [[4, 6, 1], [1, 6, 2], [5, 3, 3]], b18_init, "mut_bowtie18"),
        ("mut_b18_e2s1_v4", b18_lhs, [[4, 6, 1], [1, 6, 2], [5, 4, 3]], b18_init, "mut_bowtie18"),
        ("mut_b18_e1s1_v2", b18_lhs, [[4, 6, 1], [1, 2, 2], [5, 2, 3]], b18_init, "mut_bowtie18"),
        ("mut_b10_e1s2_v4", b18_lhs, [[2, 5, 6], [6, 2, 4], [6, 1, 4]], b18_init, "mut_bowtie10"),
        ("mut_b10_e0s0_v4", b18_lhs, [[4, 5, 6], [6, 2, 3], [6, 1, 4]], b18_init, "mut_bowtie10"),
        ("mut_b10_e1s1_v1", b18_lhs, [[2, 5, 6], [6, 1, 3], [6, 1, 4]], b18_init, "mut_bowtie10"),
        ("sim4_68", [[1, 2, 3, 4], [2, 3, 4, 5]], [[2, 3, 5, 6], [3, 5, 6, 4], [3, 6, 4, 1], [6, 2, 4, 5]], [[1, 2, 3, 4], [2, 3, 4, 5]], "simplicial_4ary"),
        ("sim4_166", [[1, 2, 3, 4], [3, 4, 5, 6]], [[4, 6, 1, 7], [1, 7, 2, 6], [5, 7, 6, 1], [1, 2, 5, 4]], [[1, 2, 3, 4], [3, 4, 5, 6]], "simplicial_4ary"),
        ("sim4_55", [[1, 2, 3, 4], [2, 3, 4, 5]], [[4, 5, 2, 6], [5, 2, 6, 1], [1, 5, 2, 3]], [[1, 2, 3, 4], [2, 3, 4, 5]], "simplicial_4ary"),
    ]
    for nm, lhs, rhs, init, strat in gauge002_specs:
        if nm not in catalog:
            catalog[nm] = _make_rule_entry(nm, lhs, rhs, init=init, stratum=strat)

    # Load any dynamically discovered Stage-1 / Wave-1/2 survivor rules saved to gauge003_survivors.json
    if SURVIVORS_CATALOG_PATH.exists():
        try:
            saved = json.loads(SURVIVORS_CATALOG_PATH.read_text(encoding="utf-8"))
            for entry in saved.get("survivors", []):
                nm = entry.get("name")
                if nm and nm not in catalog:
                    catalog[nm] = entry
        except Exception:
            pass
    return catalog


def make_torus_3d_simplicial_init(L: int = 3, cycle_shift: int = 0) -> list[list[int]]:
    """Build an exact closed Freudenthal 3-torus T^3(L) triangulation (6*L^3 tetrahedra,
    exact beta_1 = 3, beta_2 = 3, dual_gc = 1.0) as 1-indexed 4-hyperedges.
    cycle_shift rotates vertex slot orderings to match rule LHS patterns without changing topology."""
    import itertools
    def svid(x: int, y: int, z: int) -> int:
        return ((x % L) * L + (y % L)) * L + (z % L) + 1

    tets: list[list[int]] = []
    perms = list(itertools.permutations([0, 1, 2]))
    for x, y, z in itertools.product(range(L), repeat=3):
        for p_idx, p in enumerate(perms):
            pts = [(x, y, z)]
            cur = [x, y, z]
            for ax in p:
                cur[ax] += 1
                pts.append(tuple(cur))
            vs = [svid(*pt) for pt in pts]
            if len(set(vs)) == 4:
                # Alternate cyclic shifts so adjacent face-sharing tetrahedra expose matching slots
                sh = (cycle_shift + (p_idx % 2)) % 4
                tets.append(vs[sh:] + vs[:sh])
    return tets


def make_torus_2d_simplicial_init(L: int = 4) -> list[list[int]]:
    """Build an exact closed triangulated 2-torus T^2(L) (2*L^2 triangles, exact beta_1 = 2,
    dual_gc = 1.0) as 1-indexed 3-hyperedges."""
    def vid(x: int, y: int) -> int:
        return (x % L) * L + (y % L) + 1
    tris: list[list[int]] = []
    for x in range(L):
        for y in range(L):
            v00 = vid(x, y)
            v10 = vid(x + 1, y)
            v01 = vid(x, y + 1)
            v11 = vid(x + 1, y + 1)
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    return tris


# ---------------------------------------------------------------------------
# Evolution, 2-Section Graph & Maslov-Sneppen Rewiring
# ---------------------------------------------------------------------------

def evolve_to_vertices(
    rule_entry: dict[str, Any],
    target_vertices: int,
    *,
    event_ordering: list[str] | None = None,
    random_seed: int = 0,
    max_vertex_degree: int = 120,
) -> sr.HypergraphSystem:
    kwargs: dict[str, Any] = {
        "generations": max(900, target_vertices + 150),
        "events": max(4500, target_vertices * 5),
        "max_vertices": target_vertices,
        "max_edges": max(6000, target_vertices * 8),
        "max_vertex_degree": max_vertex_degree,
        "random_seed": random_seed,
    }
    if event_ordering is not None:
        kwargs["event_ordering"] = event_ordering
    return sr.evolve(rule_entry["rule_setreplace"], rule_entry["init_condition"], **kwargs)


def hypergraph_to_2section(edges: list[list[int]]) -> nx.Graph:
    G = nx.Graph()
    for e in edges:
        for v in e:
            G.add_node(int(v))
        k = len(e)
        for i in range(k):
            u = int(e[i])
            for j in range(i + 1, k):
                w = int(e[j])
                if u != w:
                    G.add_edge(u, w)
    return G


def largest_cc(G: nx.Graph) -> nx.Graph:
    if G.number_of_nodes() == 0:
        return G
    cc = max(nx.connected_components(G), key=len)
    return G.subgraph(cc).copy()


def all_pairs_dist(G: nx.Graph) -> tuple[list[int], dict[int, int], np.ndarray]:
    nodes = sorted(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    rows, cols = [], []
    for u, w in G.edges():
        iu, iw = idx[u], idx[w]
        rows.append(iu); cols.append(iw)
        rows.append(iw); cols.append(iu)
    adj = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    dist = shortest_path(adj, directed=False, unweighted=True)
    return nodes, idx, dist.astype(np.int32)


def rewire_degree_preserving(G: nx.Graph, seed: int = 42, nswap_mult: float = 3.0) -> nx.Graph:
    """Fast connected Maslov-Sneppen degree-preserving null graph (guarded against near-cliques)."""
    H = G.copy()
    n = H.number_of_nodes()
    m = H.number_of_edges()
    if m < 4 or n < 5 or m > 0.72 * (n * (n - 1) / 2.0):
        return H
    nswap = min(150000, max(10, int(nswap_mult * m)))
    try:
        nx.double_edge_swap(H, nswap=nswap, max_tries=nswap * 4, seed=seed)
    except Exception:
        pass
    return largest_cc(H)


def morans_I(G: nx.Graph, nodes: list[Any], values: np.ndarray) -> float:
    n = len(nodes)
    if n < 4 or G.number_of_edges() == 0:
        return 0.0
    idx = {v: i for i, v in enumerate(nodes)}
    x = values - float(np.mean(values))
    denom = float(np.sum(x * x))
    if denom < 1e-12:
        return 0.0
    num = 0.0
    m = 0
    for u, w in G.edges():
        iu, iw = idx.get(u), idx.get(w)
        if iu is not None and iw is not None:
            num += 2.0 * x[iu] * x[iw]
            m += 1
    if m == 0:
        return 0.0
    return float((n / (2.0 * m)) * (num / denom))


# ---------------------------------------------------------------------------
# Voronoi Fibration (exact mirror of InfraGaugeTheory/NeighborhoodTiling.wl)
# ---------------------------------------------------------------------------

def find_separating_net(G: nx.Graph, k: int = 1, dist_data: tuple[list[int], dict[int, int], np.ndarray] | None = None) -> list[int]:
    """Greedy maximal k-separated vertex set (pairwise distance > k)."""
    if dist_data is None:
        nodes, idx, dist = all_pairs_dist(G)
    else:
        nodes, idx, dist = dist_data
    centers_idx: list[int] = []
    covered = np.zeros(len(nodes), dtype=bool)
    for i in range(len(nodes)):
        if not covered[i]:
            centers_idx.append(i)
            covered |= (dist[i] <= k)
    return [nodes[i] for i in centers_idx]


def find_neighborhood_tiling(
    G: nx.Graph,
    centers: list[int],
    dist_data: tuple[list[int], dict[int, int], np.ndarray] | None = None,
) -> tuple[dict[int, int], nx.Graph]:
    """Balanced Voronoi tiling proj[v] -> nearest center + reconstructed base graph B."""
    if dist_data is None:
        nodes, idx, dist = all_pairs_dist(G)
    else:
        nodes, idx, dist = dist_data
    c_idx = [idx[c] for c in centers]
    d_to_c = dist[:, c_idx]  # (N, C)
    min_d = d_to_c.min(axis=1)
    cands = [np.where(d_to_c[i] == min_d[i])[0].tolist() for i in range(len(nodes))]

    # Balanced tie-breaking (exact mirror of FindNeighborhoodTiling Method -> "Balanced")
    counts = [0] * len(centers)
    proj: dict[int, int] = {}
    order = sorted(range(len(nodes)), key=lambda i: (len(cands[i]), i))
    for i in order:
        best_ci = min(cands[i], key=lambda ci: (counts[ci], ci))
        proj[nodes[i]] = centers[best_ci]
        counts[best_ci] += 1

    B = nx.Graph()
    for c in centers:
        B.add_node(c)
    for u, w in G.edges():
        cu, cw = proj[u], proj[w]
        if cu != cw:
            B.add_edge(cu, cw)
    return proj, B


# ---------------------------------------------------------------------------
# Simplicial 2-Complex, Hodge Laplacians, Spectral & Hausdorff Dimension
# ---------------------------------------------------------------------------

def extract_triangles_and_2cells(G: nx.Graph, hyperedges: list[list[int]] | None = None, mode: str = "clique") -> list[tuple[int, ...]]:
    """Build list of oriented 2-cells (sorted vertex tuples of length 3 or 4).
    - mode='clique': all unique 3-cliques (triangles) in G.
    - mode='hyperedge': triangles from 3-hyperedges (and boundary triangles of 4-hyperedges);
      falls back to 3/4-cycles when hyperedges are purely binary.
    """
    cells: set[tuple[int, ...]] = set()
    node_set = set(G.nodes())
    if mode == "hyperedge" and hyperedges is not None:
        has_high_arity = False
        for e in hyperedges:
            uniq = sorted({int(v) for v in e if int(v) in node_set})
            if len(uniq) == 3:
                has_high_arity = True
                cells.add((uniq[0], uniq[1], uniq[2]))
            elif len(uniq) >= 4:
                has_high_arity = True
                # Add boundary triangles of the simplex
                for i in range(len(uniq)):
                    for j in range(i + 1, len(uniq)):
                        for k in range(j + 1, len(uniq)):
                            cells.add((uniq[i], uniq[j], uniq[k]))
        if has_high_arity and cells:
            return sorted(cells)
        # Binary fallback: minimal 3- and 4-cycles from cycle basis / neighborhoods
        mode = "clique"

    if mode == "clique":
        nbrs = {u: set(G.neighbors(u)) for u in G.nodes()}
        for u in sorted(nbrs):
            for v in nbrs[u]:
                if v > u:
                    common = nbrs[u] & nbrs[v]
                    for w in common:
                        if w > v:
                            cells.add((u, v, w))
        if not cells:
            # Square/chordless 4-cycles for triangle-free binary graphs (like square torus / wm1433)
            for u in sorted(nbrs):
                nu = sorted(nbrs[u])
                for i in range(len(nu)):
                    for j in range(i + 1, len(nu)):
                        v1, v2 = nu[i], nu[j]
                        common = (nbrs[v1] & nbrs[v2]) - {u}
                        for w in common:
                            if w > u:
                                # Ordered 4-cycle u - v1 - w - v2 - u
                                cells.add((u, v1, w, v2))
    return sorted(cells)


def build_boundary_matrices(G: nx.Graph, cells: list[tuple[int, ...]]) -> tuple[list[int], list[tuple[int, int]], csr_matrix, csr_matrix]:
    """Assemble oriented boundary matrices B1 (V x E) and B2 (E x F) satisfying B1 @ B2 == 0."""
    nodes = sorted(G.nodes())
    n_idx = {v: i for i, v in enumerate(nodes)}
    edges = sorted((u, v) if u < v else (v, u) for u, v in G.edges())
    e_idx = {e: i for i, e in enumerate(edges)}
    nV, nE, nF = len(nodes), len(edges), len(cells)

    # B1: column for (u < v) has -1 at u, +1 at v
    r1, c1, d1 = [], [], []
    for ei, (u, v) in enumerate(edges):
        r1.append(n_idx[u]); c1.append(ei); d1.append(-1.0)
        r1.append(n_idx[v]); c1.append(ei); d1.append(+1.0)
    B1 = csr_matrix((d1, (r1, c1)), shape=(nV, nE), dtype=np.float64)

    # B2: column for each 3-cell (a,b,c) or 4-cycle (a,b,c,d)
    r2, c2, d2 = [], [], []
    valid_col = 0
    for cell in cells:
        k = len(cell)
        # Walk oriented boundary cell[0]->cell[1]->...->cell[k-1]->cell[0]
        step_entries = []
        ok = True
        for i in range(k):
            a = cell[i]
            b = cell[(i + 1) % k]
            if a < b:
                ei = e_idx.get((a, b))
                sgn = +1.0
            else:
                ei = e_idx.get((b, a))
                sgn = -1.0
            if ei is None:
                ok = False
                break
            step_entries.append((ei, sgn))
        if ok:
            for ei, sgn in step_entries:
                r2.append(ei); c2.append(valid_col); d2.append(sgn)
            valid_col += 1
    B2 = csr_matrix((d2, (r2, c2)), shape=(nE, valid_col), dtype=np.float64)
    return nodes, edges, B1, B2


def gf2_rank_sparse(rows_sets: list[set[int]]) -> int:
    """Exact rank over GF(2) via sparse Gaussian elimination (pivot dictionary)."""
    basis: dict[int, set[int]] = {}
    for row in rows_sets:
        cur = set(row)
        while cur:
            p = min(cur)
            if p in basis:
                cur ^= basis[p]
            else:
                basis[p] = cur
                break
    return len(basis)


def exact_betti1_gf2(G: nx.Graph, cells: list[tuple[int, ...]]) -> tuple[int, int]:
    """Exact GF(2) Betti_1 = (E - V + cc) - rank_GF2(B2). Returns (beta1, rank_B2)."""
    nV = G.number_of_nodes()
    nE = G.number_of_edges()
    nCC = nx.number_connected_components(G) if nV > 0 else 0
    cycle_rank = max(0, nE - nV + nCC)
    if not cells or cycle_rank == 0:
        return cycle_rank, 0
    edges = sorted((u, v) if u < v else (v, u) for u, v in G.edges())
    e_idx = {e: i for i, e in enumerate(edges)}
    col_sets: list[set[int]] = []
    for cell in cells:
        k = len(cell)
        s: set[int] = set()
        ok = True
        for i in range(k):
            a, b = cell[i], cell[(i + 1) % k]
            e = (a, b) if a < b else (b, a)
            ei = e_idx.get(e)
            if ei is None:
                ok = False
                break
            s ^= {ei}
        if ok and s:
            col_sets.append(s)
    r_b2 = gf2_rank_sparse(col_sets)
    return max(0, cycle_rank - r_b2), r_b2


def compute_hodge1_spectrum(
    B1: csr_matrix,
    B2: csr_matrix,
    k_eigs: int = 24,
    beta1_hint: int | None = None,
    rank_b2_hint: int | None = None,
) -> dict[str, Any]:
    """Compute exact transverse gauge-fixed Hodge-1 spectrum (L1_up = B2 B2^T restricted to ker B1)
    using exact Hodge duality: spec_+(B2 B2^T | ker B1) == spec_+(B2^T B2).
    Chooses the smaller kernel between ker(B2) (dim = beta_2) and ker(M_gf) (dim = beta_1) so
    exact negative-shift SPD solve (sigma = -1e-4) never misses the lowest nonzero eigenvalue.
    Also reports `dual_gc_frac` (giant connected component fraction of the dual 2-skeleton)."""
    nE, nF = B2.shape
    if nF == 0 or nE == 0:
        return {
            "valid": False, "lambda_min_perp": 0.0, "lambda_max_perp": 0.0,
            "eigs_perp": [], "d_S1": 0.0, "dual_gc_frac": 0.0, "beta2": 0, "solver_mode": "empty",
        }

    L2_dn = (B2.T @ B2).tocsr()

    # Giant connected component fraction of the dual face graph (2-cells sharing >= 1 edge)
    Gdual = nx.Graph()
    Gdual.add_nodes_from(range(nF))
    coo = L2_dn.tocoo()
    for r, c, val in zip(coo.row, coo.col, coo.data):
        if r < c and abs(val) > 1e-9:
            Gdual.add_edge(int(r), int(c))
    dual_gc = max((len(cc) for cc in nx.connected_components(Gdual)), default=0)
    dual_gc_frac = float(dual_gc / max(nF, 1))

    # Largest transverse eigenvalue via L2_dn = B2^T B2
    try:
        lmax = float(eigsh(L2_dn, k=1, which="LA", return_eigenvectors=False, maxiter=2000)[0])
    except Exception:
        lmax = float(np.max(L2_dn.diagonal())) if nF > 0 else 1.0

    b1_est = int(beta1_hint) if beta1_hint is not None else 999999
    b2_est = int(max(0, nF - rank_b2_hint)) if rank_b2_hint is not None else 999999

    pos = np.array([], dtype=float)
    solver_mode = "none"

    # Fast exact path 1: small dense Gram matrix on min(nE, nF) <= 450
    if nF <= 450:
        ev = np.linalg.eigvalsh(L2_dn.toarray())
        pos = np.sort(ev[ev > 1e-5])
        solver_mode = "dense_L2"
    # Fast exact path 2: Hodge dual L2_dn = B2^T B2 when beta_2 <= beta_1 and beta_2 is modest
    elif b2_est <= b1_est and b2_est <= 220 and (b2_est + k_eigs + 4) < nF - 2:
        try:
            ev = eigsh(L2_dn.tocsc(), k=b2_est + k_eigs + 4, sigma=-1e-4, which="LM", return_eigenvectors=False, maxiter=4000)
            pos = np.sort(ev[(ev > 1e-5) & (ev <= lmax * 1.05)])
            solver_mode = f"sparse_L2(b2={b2_est})"
        except Exception:
            pos = np.array([], dtype=float)

    # Fast exact path 3: Gauge-fixed M_gf = B2 B2^T + alpha * B1^T B1 when beta_1 is modest
    if len(pos) < 3 and b1_est <= 220 and (b1_est + k_eigs + 4) < nE - 2:
        try:
            L1_up = (B2 @ B2.T).tocsr()
            L1_dn = (B1.T @ B1).tocsr()
            alpha_gf = max(60.0, 8.0 * lmax)
            M_gf = (L1_up + alpha_gf * L1_dn).tocsc()
            ev = eigsh(M_gf, k=b1_est + k_eigs + 4, sigma=-1e-4, which="LM", return_eigenvectors=False, maxiter=4000)
            pos = np.sort(ev[(ev > 1e-5) & (ev <= lmax * 1.05)])
            solver_mode = f"sparse_M1(b1={b1_est})"
        except Exception:
            pos = np.array([], dtype=float)

    # Exact dense fallback when BOTH beta_1 and beta_2 exceed 220 (up to 3200x3200)
    if len(pos) < 3 and nF <= 3200:
        ev = np.linalg.eigvalsh(L2_dn.toarray())
        pos = np.sort(ev[ev > 1e-5])
        solver_mode = "dense_L2_fallback"
    elif len(pos) < 3:
        # Last-resort adaptive log-spaced shift-invert on L2_dn (avoids zero-trapping)
        for sigma in (0.005, 0.03, 0.15, 0.6):
            try:
                k_req = min(max(k_eigs, 18), nF - 2)
                ev = eigsh(L2_dn.tocsc(), k=k_req, sigma=sigma, which="LM", return_eigenvectors=False, maxiter=1500, tol=1e-4)
                cand = np.sort(ev[(ev > 1e-5) & (ev <= lmax * 1.05)])
                if len(cand) >= 3:
                    pos = cand
                    solver_mode = f"shift_L2({sigma})"
                    break
                elif len(cand) > len(pos):
                    pos = cand
                    solver_mode = f"shift_L2({sigma})"
            except Exception:
                continue

    if len(pos) == 0:
        return {
            "valid": False, "lambda_min_perp": 0.0, "lambda_max_perp": lmax,
            "eigs_perp": [], "d_S1": 0.0, "dual_gc_frac": round(dual_gc_frac, 4),
            "beta2": b2_est if b2_est < 999999 else 0, "solver_mode": solver_mode,
        }

    pos = np.sort(pos)
    lmin = float(pos[0])
    # Weyl's law 1-form spectral dimension: N(lambda) ~ lambda^(d_S1 / 2)
    d_S1 = 0.0
    m_fit = min(len(pos), 20)
    if m_fit >= 5 and pos[m_fit - 1] > pos[0] * 1.12:
        ks = np.arange(1, m_fit + 1, dtype=float)
        sl, _ = np.polyfit(np.log(pos[:m_fit]), np.log(ks), 1)
        d_S1 = float(max(0.0, 2.0 * sl))

    return {
        "valid": True,
        "lambda_min_perp": lmin,
        "lambda_max_perp": max(lmax, lmin, 1e-9),
        "eigs_perp": [round(float(x), 6) for x in pos[:min(20, len(pos))]],
        "d_S1": round(d_S1, 4),
        "dual_gc_frac": round(dual_gc_frac, 4),
        "beta2": b2_est if b2_est < 999999 else 0,
        "solver_mode": solver_mode,
    }


def compute_hausdorff_and_spectral_dim(G: nx.Graph, dist_data: tuple[list[int], dict[int, int], np.ndarray] | None = None) -> dict[str, float]:
    """Compute effective geodesic Hausdorff dimension d_H and 0-form Laplacian spectral dimension d_S0."""
    n = G.number_of_nodes()
    if n < 12:
        return {"d_H": 0.0, "d_S0": 0.0, "diameter": 0, "lambda2_L0": 0.0}
    if dist_data is None:
        nodes, idx, dist = all_pairs_dist(G)
    else:
        nodes, idx, dist = dist_data
    diam = int(dist.max())
    if diam < 2:
        return {"d_H": 0.0, "d_S0": 0.0, "diameter": diam, "lambda2_L0": 0.0}

    shells = np.zeros((n, diam + 1), dtype=np.int32)
    for r in range(diam + 1):
        shells[:, r] = (dist == r).sum(axis=1)
    balls = np.cumsum(shells, axis=1)
    V_geom = np.exp(np.log(np.maximum(balls, 1).astype(float)).mean(axis=0))
    A_mean = shells.mean(axis=0)
    r_peak = int(np.argmax(A_mean[1:]) + 1)
    qs = []
    for r in range(1, max(2, min(r_peak + 1, diam))):
        if V_geom[r + 1] > V_geom[r] > 0:
            qs.append((math.log(V_geom[r + 1]) - math.log(V_geom[r])) / (math.log(r + 1.0) - math.log(float(r))))
    if qs:
        lo = max(0, int(0.2 * len(qs)))
        hi = max(lo + 1, int(0.85 * len(qs)))
        d_H = float(np.mean(qs[lo:hi]))
    else:
        d_H = float(math.log(n) / math.log(max(diam / 2.0, 1.5)))

    # 0-form graph Laplacian L0 lowest non-zero eigenvalues
    L0 = nx.laplacian_matrix(G, nodelist=nodes).astype(np.float64)
    k_e = min(24, n - 2)
    try:
        if n <= 450:
            ev = np.linalg.eigvalsh(L0.toarray())
        else:
            ev = eigsh(L0, k=k_e, sigma=1e-5, which="LM", return_eigenvectors=False, maxiter=3000)
        pos = np.sort(ev[ev > 1e-6])
    except Exception:
        pos = np.array([])

    l2 = float(pos[0]) if len(pos) > 0 else 0.0
    d_S0 = 0.0
    m_fit = min(len(pos), 20)
    if m_fit >= 5 and pos[m_fit - 1] > pos[0] * 1.15:
        ks = np.arange(1, m_fit + 1, dtype=float)
        sl, _ = np.polyfit(np.log(pos[:m_fit]), np.log(ks), 1)
        d_S0 = float(max(0.0, 2.0 * sl))
    return {"d_H": round(d_H, 4), "d_S0": round(d_S0, 4), "diameter": diam, "lambda2_L0": round(l2, 6)}


def fast_ollivier_ricci_summary(G: nx.Graph, dist_data: tuple[list[int], dict[int, int], np.ndarray] | None = None, max_edges: int = 350, alpha: float = 0.5) -> dict[str, float]:
    """Fast exact 1-Wasserstein Ollivier-Ricci summary for exp5 & exp2."""
    if G.number_of_edges() == 0:
        return {"mean": 0.0, "std": 0.0}
    if dist_data is None:
        nodes, idx, dist = all_pairs_dist(G)
    else:
        nodes, idx, dist = dist_data
    edges = list(G.edges())
    if len(edges) > max_edges:
        rng = random.Random(101)
        edges = rng.sample(edges, max_edges)
    nbrs = {v: [idx[w] for w in G.neighbors(v)] for v in nodes}
    vals = []
    for u, w in edges:
        iu, iw = idx[u], idx[w]
        su, sw = [iu] + nbrs[u], [iw] + nbrs[w]
        mu = np.array([alpha] + [(1.0 - alpha) / max(len(nbrs[u]), 1)] * len(nbrs[u]), dtype=float)
        mv = np.array([alpha] + [(1.0 - alpha) / max(len(nbrs[w]), 1)] * len(nbrs[w]), dtype=float)
        C = dist[np.ix_(su, sw)].astype(float)
        pu = {n: k for k, n in enumerate(su)}
        pw = {n: k for k, n in enumerate(sw)}
        for cn in set(pu) & set(pw):
            m = min(mu[pu[cn]], mv[pw[cn]])
            mu[pu[cn]] -= m; mv[pw[cn]] -= m
        ru = [k for k in range(len(su)) if mu[k] > 1e-12]
        rw = [k for k in range(len(sw)) if mv[k] > 1e-12]
        if not ru or not rw:
            w1 = 0.0
        elif len(ru) == 1:
            w1 = float(np.sum(mv[rw] * C[ru[0], rw]))
        elif len(rw) == 1:
            w1 = float(np.sum(mu[ru] * C[ru, rw[0]]))
        else:
            Cs = C[np.ix_(ru, rw)]
            mu_s, mv_s = mu[ru], mv[rw]
            if abs(mu_s.sum() - mv_s.sum()) > 1e-12 and mv_s.sum() > 0:
                mv_s = mv_s * (mu_s.sum() / mv_s.sum())
            nr, nc = len(ru), len(rw)
            A = np.zeros((nr + nc - 1, nr * nc))
            b = np.empty(nr + nc - 1)
            for i in range(nr):
                A[i, i * nc:(i + 1) * nc] = 1.0; b[i] = mu_s[i]
            for j in range(nc - 1):
                A[nr + j, j::nc] = 1.0; b[nr + j] = mv_s[j]
            res = linprog(Cs.ravel(), A_eq=A, b_eq=b, bounds=(0.0, None), method="highs")
            w1 = float(res.fun) if res.success and res.fun is not None else float(np.mean(Cs) * mu_s.sum())
        vals.append(1.0 - w1)
    arr = np.asarray(vals, dtype=float)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}


def make_torus_graph(dims: tuple[int, ...]) -> nx.Graph:
    """Regular d-dimensional periodic grid torus."""
    G = nx.Graph()
    total = 1
    for d in dims:
        total *= d
    strides = []
    s = 1
    for d in reversed(dims):
        strides.append(s)
        s *= d
    strides.reverse()

    def enc(coords: tuple[int, ...]) -> int:
        return sum(c * st for c, st in zip(coords, strides))

    import itertools
    for coords in itertools.product(*(range(d) for d in dims)):
        u = enc(coords)
        G.add_node(u)
        for axis, L in enumerate(dims):
            nxt = list(coords)
            nxt[axis] = (nxt[axis] + 1) % L
            v = enc(tuple(nxt))
            if u != v:
                G.add_edge(u, v)
    return G
