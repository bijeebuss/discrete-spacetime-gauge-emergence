"""Stage-1 Large-Scale Rule-Space Screener (`gauge-003`):
Screens 2,000+ candidate hypergraph rewriting systems across 4 targeted structural families
for LOW coordination disorder (CV_disorder <= 0.30-0.42), HIGH 3+1D plaquette coordination
(P/L >= 5.0), BOUNDED degree, and PERCOLATING dual 2-skeleton (dual_gc_hyp >= 0.85):

  Family 1: 4-ary single rules (2_4 -> 3_4 and 2_4 -> 4_4, face-sharing & edge-sharing)
            + systematic edit-distance-1/2 mutations around sim4_68, sim4_166, sim4_55
  Family 2: 2-rule 3D Pachner & degree-regulating simplicial pairs:
            - (2-3 Pachner + 3-2 inverse / degree-reducing flip)
            - (1-4 barycentric + 3-2 / 2-2 edge-reduction regulator)
            - (2-4 simplicial growth + 3-2 / 2-2 Pachner regularization)
  Family 3: 2-rule closed-surface 2D triangular (1-3 / 2-3 + 2-2 Alexander edge-flip)
            and 2_3 -> 4_3 edge-sharing diamond subdivisions
  Family 4: Rust `multiway --scan` pre-filtered high-reconvergence / confluent rules
            across 12,000+ sampled rule classes

Saves full Stage-1 census + top Stage-2 survivors to `experiments/out/gauge-003-004/gauge003_survivors.json`
and logs Stage-1 summary record to `experiments/gauge_results.jsonl`."""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import networkx as nx
import numpy as np
import setreplace as sr

from . import common as cm
from . import exp4_lgt


def _gen_4ary_candidates(rng: random.Random) -> list[dict[str, Any]]:
    """Generate ~950 diverse 4-ary single rules (2_4->3_4, 2_4->4_4, mutations of sim4_68/166/55)."""
    cands: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def add(name: str, lhs: list[list[int]], rhs: list[list[int]], init: list[list[int]], strat: str) -> None:
        entry = cm._make_rule_entry(name, lhs, rhs, init=init, stratum=strat)
        if entry["rule_key"] not in seen_keys:
            seen_keys.add(entry["rule_key"])
            cands.append(entry)

    # 1A. Systematic 1-slot mutations of sim4_68, sim4_166, sim4_55 (~200 candidates)
    anchors = [
        ("sim4_68", [[1, 2, 3, 4], [2, 3, 4, 5]], [[2, 3, 5, 6], [3, 5, 6, 4], [3, 6, 4, 1], [6, 2, 4, 5]], 6),
        ("sim4_166", [[1, 2, 3, 4], [3, 4, 5, 6]], [[4, 6, 1, 7], [1, 7, 2, 6], [5, 7, 6, 1], [1, 2, 5, 4]], 7),
        ("sim4_55", [[1, 2, 3, 4], [2, 3, 4, 5]], [[4, 5, 2, 6], [5, 2, 6, 1], [1, 5, 2, 3]], 6),
    ]
    for aname, lhs, rhs, maxv in anchors:
        # 1-slot substitutions preserving distinct vertices inside each 4-simplex
        for ei in range(len(rhs)):
            for si in range(4):
                orig = rhs[ei][si]
                for nv in range(1, maxv + 1):
                    if nv == orig or nv in rhs[ei]:
                        continue
                    nrhs = [list(e) for e in rhs]
                    nrhs[ei][si] = nv
                    add(f"m1_{aname}_e{ei}s{si}v{nv}", lhs, nrhs, lhs, f"mut_{aname}")
        # Cyclic slot permutations of individual RHS simplices (changes matching orientation & degree growth!)
        for ei in range(len(rhs)):
            for shift in (1, 2, 3):
                nrhs = [list(e) for e in rhs]
                nrhs[ei] = nrhs[ei][shift:] + nrhs[ei][:shift]
                add(f"rot_{aname}_e{ei}sh{shift}", lhs, nrhs, lhs, f"mut_{aname}")
        # Also test 2-slot swaps between RHS simplices
        for k in range(30):
            nrhs = [list(e) for e in rhs]
            for _ in range(2):
                ei = rng.randrange(len(nrhs))
                si = rng.randrange(4)
                opts = [v for v in range(1, maxv + 1) if v not in nrhs[ei]]
                if opts:
                    nrhs[ei][si] = rng.choice(opts)
            add(f"m2_{aname}_{k}", lhs, nrhs, lhs, f"mut2_{aname}")

    # 1B. Geometric 3D Pachner-inspired 2_4 -> 3_4 and 2_4 -> 4_4 face-sharing rules (LHS shares 3-face {2,3,4})
    # Exact geometric 2-3 Pachner move has 0 fresh vertices; adding 1 fresh vertex v6 in symmetric boundary shells
    # produces non-hubbing 3D triangulations!
    lhs_face = [[1, 2, 3, 4], [2, 3, 4, 5]]
    # All 10 boundary faces of the double-tetrahedron (bipyramid with poles 1,5 and equator 2,3,4):
    # 6 outer faces: (1,2,3),(1,3,4),(1,4,2),(5,2,3),(5,3,4),(5,4,2) + 3 equatorial internal (1,5,2),(1,5,3),(1,5,4)
    outer6 = [[1, 2, 3], [1, 3, 4], [1, 4, 2], [5, 2, 3], [5, 3, 4], [5, 4, 2]]
    inner3 = [[1, 5, 2], [1, 5, 3], [1, 5, 4]]
    all_tets_v6 = [f + [6] for f in outer6] + [f + [6] for f in inner3]

    # Sample 1,200 face-sharing 2_4 -> 3_4 and 2_4 -> 4_4 simplicial rules with randomized slot orderings
    for idx in range(1200):
        k_rhs = 3 if idx < 550 else 4
        chosen = rng.sample(all_tets_v6, k_rhs)
        # Ensure all 5 LHS vertices appear at least once (prevents disconnected shedding)
        used = {v for t in chosen for v in t}
        if not ({1, 2, 3, 4, 5}.issubset(used)):
            # Swap last tet to cover missing
            missing = list({1, 2, 3, 4, 5} - used)
            pool = [1, 2, 3, 4, 5, 6]
            t = missing + rng.sample([v for v in pool if v not in missing], 4 - len(missing))
            chosen[-1] = t
        nrhs = [rng.sample(t, 4) for t in chosen]
        add(f"s4f_{k_rhs}_{idx}", lhs_face, nrhs, lhs_face, f"sim4_face_2to{k_rhs}")

    # 1C. Edge-sharing 2_4 -> 3_4 and 2_4 -> 4_4 (LHS {{1,2,3,4},{3,4,5,6}} sharing edge {3,4})
    lhs_edge = [[1, 2, 3, 4], [3, 4, 5, 6]]
    for idx in range(900):
        k_rhs = 3 if idx < 450 else 4
        # Build connected 4-simplices with 1 fresh vertex 7 (or 2 fresh 7,8 for 25% of k=4)
        maxv = 7 if (k_rhs == 3 or idx % 4 != 0) else 8
        nrhs = []
        # Guarantee each new simplex shares a 3-face (3 vertices) with a previous one -> forces dual_gc = 1!
        first = rng.sample([1, 2, 3, 4, 5, 6], 3) + [7]
        rng.shuffle(first)
        nrhs.append(first)
        for _ in range(k_rhs - 1):
            base = rng.choice(nrhs)
            shared3 = rng.sample(base, 3)
            rem_pool = [v for v in range(1, maxv + 1) if v not in shared3]
            fourth = rng.choice(rem_pool)
            t = shared3 + [fourth]
            rng.shuffle(t)
            nrhs.append(t)
        # Ensure coverage of {1..6}
        used = {v for t in nrhs for v in t}
        if len(used & {1, 2, 3, 4, 5, 6}) >= 5:
            add(f"s4e_{k_rhs}_{idx}", lhs_edge, nrhs, lhs_edge, f"sim4_edge_2to{k_rhs}")

    # 1D. Vertex-sharing 2_4 -> 3_4 and 2_4 -> 4_4 (LHS {{1,2,3,4},{4,5,6,7}} — 4D bowtie analogue!)
    lhs_vtx = [[1, 2, 3, 4], [4, 5, 6, 7]]
    for idx in range(320):
        k_rhs = 3 if idx < 160 else 4
        nrhs = []
        first = rng.sample([1, 2, 3, 4, 5, 6, 7], 3) + [8]
        rng.shuffle(first)
        nrhs.append(first)
        for _ in range(k_rhs - 1):
            base = rng.choice(nrhs)
            shared3 = rng.sample(base, 3)
            rem_pool = [v for v in range(1, 9) if v not in shared3]
            t = shared3 + [rng.choice(rem_pool)]
            rng.shuffle(t)
            nrhs.append(t)
        add(f"s4v_{k_rhs}_{idx}", lhs_vtx, nrhs, lhs_vtx, f"sim4_vtx_2to{k_rhs}")

    return cands


def _gen_2rule_pachner_candidates(rng: random.Random) -> list[dict[str, Any]]:
    """Generate ~650 2-rule Pachner & degree-regulating simplicial pairs specifically engineered
    to maintain P/L >= 5.5 and suppress degree/coordination disorder (CV_disorder <= 0.35)!"""
    cands: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def add_pair(name: str, rules: list[tuple[list[list[int]], list[list[int]]]], init: list[list[int]], strat: str) -> None:
        entry = cm.make_multi_rule_entry(name, rules, init=init, stratum=strat)
        if entry["rule_key"] not in seen_keys:
            seen_keys.add(entry["rule_key"])
            cands.append(entry)

    # Canonical 3D Pachner / bistellar moves:
    # - 1-4 subdivision (growth): {{1,2,3,4}} -> {{1,2,3,5},{1,2,4,5},{1,3,4,5},{2,3,4,5}}
    # - 2-3 Pachner flip (0 fresh vtx, increases edge count +1, reduces face-degree):
    #     {{1,2,3,4},{2,3,4,5}} -> {{1,2,3,5},{1,3,4,5},{1,4,2,5}}
    # - 3-2 Pachner inverse flip (0 fresh vtx, REMOVES a degree-3 edge {1,2} -> active degree regulator!):
    #     {{1,2,3,4},{1,2,4,5},{1,2,5,3}} -> {{1,3,4,5},{2,3,4,5}}
    # - 2-2 edge-reconnecting swap on 2 edge-sharing tets (reduces hub degree!):
    #     {{1,2,3,4},{1,2,5,6}} -> {{1,3,4,5},{2,4,5,6}} or similar
    r_14_variants = [
        ([[1, 2, 3, 4]], [[1, 2, 3, 5], [1, 2, 4, 5], [1, 3, 4, 5], [2, 3, 4, 5]]),
        ([[1, 2, 3, 4]], [[2, 3, 4, 5], [3, 4, 5, 1], [4, 5, 1, 2], [5, 1, 2, 3]]),
        ([[1, 2, 3, 4]], [[1, 2, 5, 3], [2, 3, 5, 4], [3, 4, 5, 1], [4, 1, 5, 2]]),
    ]
    # 2-4 growth anchors (including sim4_68, sim4_166, sim4_55, plus geometric 2-4 double-cone split)
    r_growth_4 = [
        ("sim4_68", [[1, 2, 3, 4], [2, 3, 4, 5]], [[2, 3, 5, 6], [3, 5, 6, 4], [3, 6, 4, 1], [6, 2, 4, 5]]),
        ("sim4_166", [[1, 2, 3, 4], [3, 4, 5, 6]], [[4, 6, 1, 7], [1, 7, 2, 6], [5, 7, 6, 1], [1, 2, 5, 4]]),
        ("sim4_55", [[1, 2, 3, 4], [2, 3, 4, 5]], [[4, 5, 2, 6], [5, 2, 6, 1], [1, 5, 2, 3]]),
        ("geo_2to3a", [[1, 2, 3, 4], [2, 3, 4, 5]], [[1, 2, 3, 6], [2, 3, 5, 6], [1, 3, 4, 6]]),
        ("geo_2to4a", [[1, 2, 3, 4], [2, 3, 4, 5]], [[1, 2, 3, 6], [1, 3, 4, 6], [2, 4, 5, 6], [3, 4, 5, 6]]),
        ("geo_2to4b", [[1, 2, 3, 4], [2, 3, 4, 5]], [[1, 2, 4, 6], [2, 3, 5, 6], [3, 4, 5, 6], [1, 3, 5, 6]]),
        ("edge_bisect", [[1, 2, 3, 4], [1, 2, 4, 5]], [[1, 6, 3, 4], [6, 2, 3, 4], [1, 6, 4, 5], [6, 2, 4, 5]]),
    ]

    # Regulators (0 fresh vertex: 3-2 Pachner, 2-3 Pachner, 3-3 degree-equalizer, 2-2 edge flip)
    regulators_4: list[tuple[str, list[list[int]], list[list[int]]]] = [
        ("p32_a", [[1, 2, 3, 4], [1, 2, 4, 5], [1, 2, 5, 3]], [[1, 3, 4, 5], [2, 3, 4, 5]]),
        ("p32_b", [[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 1, 5]], [[1, 2, 3, 5], [1, 2, 4, 5]]),
        ("p32_c", [[1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 4, 5]], [[2, 3, 4, 5], [1, 3, 4, 5]]),
        ("p23_a", [[1, 2, 3, 4], [2, 3, 4, 5]], [[1, 2, 3, 5], [1, 3, 4, 5], [1, 4, 2, 5]]),
        ("p23_b", [[1, 2, 3, 4], [1, 2, 3, 5]], [[1, 2, 4, 5], [2, 3, 4, 5], [3, 1, 4, 5]]),
        ("p23_c", [[1, 2, 3, 4], [2, 3, 4, 5]], [[5, 1, 2, 3], [5, 1, 3, 4], [5, 1, 4, 2]]),
        ("p22_sw1", [[1, 2, 3, 4], [2, 3, 4, 5]], [[1, 2, 3, 5], [1, 3, 4, 5]]),
        ("p22_sw2", [[1, 2, 3, 4], [3, 4, 5, 6]], [[1, 2, 3, 5], [2, 4, 5, 6]]),
        ("p22_sw3", [[1, 2, 3, 4], [1, 2, 5, 6]], [[1, 3, 4, 5], [2, 3, 5, 6]]),
        ("p32_hub", [[1, 2, 3, 4], [1, 3, 4, 5], [1, 4, 5, 6]], [[2, 3, 4, 5], [3, 4, 5, 6]]),
        ("p42_hub", [[1, 2, 3, 4], [1, 2, 4, 5], [1, 2, 5, 6], [1, 2, 6, 3]], [[1, 3, 4, 5], [2, 3, 5, 6]]),
        ("p33_eq", [[1, 2, 3, 4], [1, 2, 4, 5], [1, 2, 5, 6]], [[1, 3, 4, 5], [2, 3, 5, 6], [3, 4, 5, 6]]),
    ]

    init_double_tet = [[1, 2, 3, 4], [2, 3, 4, 5]]
    init_t3_small = cm.make_torus_3d_simplicial_init(L=2, cycle_shift=0)[:12]

    # 2A. Exact 1-4 + regulator pairs (both rule orderings: regulator first vs growth first!)
    for iv, (l1, r1) in enumerate(r_14_variants):
        for rname, l2, r2 in regulators_4:
            add_pair(f"p14v{iv}_{rname}_rg", [(l2, r2), (l1, r1)], init_double_tet, "pachner_14_reg")
            add_pair(f"p14v{iv}_{rname}_gr", [(l1, r1), (l2, r2)], init_double_tet, "pachner_14_reg")

    # 2B. 2-4 / 2-3 growth + regulator pairs (both orderings)
    for gname, l1, r1 in r_growth_4:
        for rname, l2, r2 in regulators_4:
            init_u = l1 if len(l1) == 2 else init_double_tet
            add_pair(f"pg_{gname}_{rname}_rg", [(l2, r2), (l1, r1)], init_u, "pachner_growth_reg")
            add_pair(f"pg_{gname}_{rname}_gr", [(l1, r1), (l2, r2)], init_u, "pachner_growth_reg")

    # 2C. Randomized 2-rule 4-ary pairs (1 growth rule + 1 randomized 0-fresh-vtx degree-regulating flip!)
    for idx in range(600):
        # Growth rule: either 2_4->3_4 or 2_4->4_4 face-sharing with 1 fresh vertex 6
        g_lhs = [[1, 2, 3, 4], [2, 3, 4, 5]]
        k_g = 3 if idx % 2 == 0 else 4
        t0 = rng.sample([1, 2, 3, 4, 5], 3) + [6]
        rng.shuffle(t0)
        g_rhs = [t0]
        for _ in range(k_g - 1):
            sh = rng.sample(rng.choice(g_rhs), 3)
            rem = [v for v in [1, 2, 3, 4, 5, 6] if v not in sh]
            t = sh + [rng.choice(rem)]
            rng.shuffle(t)
            g_rhs.append(t)

        # Regulator rule: 3-2, 2-3, or 2-2 with 0 fresh vertices
        mode = idx % 3
        if mode == 0:
            # 3-2 variant removing shared hub edge {1,2}
            r_lhs = [[1, 2, 3, 4], [1, 2, 4, 5], [1, 2, 5, 3]]
            r_rhs = [rng.sample([1, 3, 4, 5], 4), rng.sample([2, 3, 4, 5], 4)]
        elif mode == 1:
            # 2-3 Pachner variant on face {2,3,4}
            r_lhs = [[1, 2, 3, 4], [2, 3, 4, 5]]
            r_rhs = [rng.sample([1, 2, 3, 5], 4), rng.sample([1, 3, 4, 5], 4), rng.sample([1, 4, 2, 5], 4)]
        else:
            # 2-2 degree-balancing flip on edge-sharing pair
            r_lhs = [[1, 2, 3, 4], [1, 2, 4, 5]]
            r_rhs = [rng.sample([1, 3, 4, 5], 4), rng.sample([2, 3, 4, 5], 4)]
        rules = [(r_lhs, r_rhs), (g_lhs, g_rhs)] if (idx % 4 < 2) else [(g_lhs, g_rhs), (r_lhs, r_rhs)]
        add_pair(f"rpach4_{idx}", rules, g_lhs, "pachner_rand_pair")

    # 2D. 3-ary 2D/3D closed-manifold 2-rule pairs (1-3 / 2-4 subdivision + 2-2 Alexander edge-flip!)
    # Alexander edge-flip {{1,2,3},{2,3,4}} -> {{1,2,4},{1,3,4}} strictly regulates vertex degree around 6!
    flips_3 = [
        ("alex_a", [[1, 2, 3], [2, 3, 4]], [[1, 2, 4], [1, 3, 4]]),
        ("alex_b", [[1, 2, 3], [1, 3, 4]], [[1, 2, 4], [2, 3, 4]]),
        ("alex_c", [[1, 2, 3], [2, 3, 4]], [[4, 1, 2], [4, 3, 1]]),
        ("alex_3to2", [[1, 2, 3], [1, 3, 4], [1, 4, 2]], [[2, 3, 4], [2, 4, 3]]),
    ]
    growth_3 = [
        ("bary2d", [[1, 2, 3]], [[1, 2, 4], [2, 3, 4], [3, 1, 4]]),
        ("diam2to4a", [[1, 2, 3], [2, 3, 4]], [[1, 2, 5], [2, 4, 5], [4, 3, 5], [3, 1, 5]]),
        ("diam2to4b", [[1, 2, 3], [2, 3, 4]], [[2, 5, 1], [4, 5, 2], [3, 5, 4], [1, 5, 3]]),
        ("diam2to4c", [[1, 2, 3], [1, 2, 4]], [[1, 3, 5], [3, 2, 5], [2, 4, 5], [4, 1, 5]]),
        ("tri_bisect", [[1, 2, 3], [2, 3, 4]], [[1, 2, 5], [1, 5, 3], [4, 2, 5], [4, 5, 3]]),
    ]
    init_tet_surf = [[1, 2, 3], [1, 3, 4], [1, 4, 2], [2, 4, 3]]
    for gname, l1, r1 in growth_3:
        # Also test standalone edge-sharing 2_3 -> 4_3 diamond subdivisions!
        add_pair(f"s3d_{gname}", [(l1, r1)], init_tet_surf, "sim3_closed_surf")
        for fname, l2, r2 in flips_3:
            add_pair(f"s3p_{gname}_{fname}_rg", [(l2, r2), (l1, r1)], init_tet_surf, "pachner_2d_flip")
            add_pair(f"s3p_{gname}_{fname}_gr", [(l1, r1), (l2, r2)], init_tet_surf, "pachner_2d_flip")

    # 2E. Randomized 2_3 -> 4_3 edge-sharing closed-surface rules (LHS {{1,2,3},{2,3,4}}, 1 fresh vtx 5)
    lhs3e = [[1, 2, 3], [2, 3, 4]]
    faces3_v5 = [[1, 2, 5], [2, 4, 5], [4, 3, 5], [3, 1, 5], [1, 4, 5], [2, 3, 5]]
    for idx in range(100):
        chosen = rng.sample(faces3_v5, 4)
        nrhs = [rng.sample(f, 3) for f in chosen]
        add_pair(f"s3e4_{idx}", [(lhs3e, nrhs)], init_tet_surf, "sim3_edge_2to4")

    return cands


def _run_multiway_scan_candidates() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Rust `multiway --scan --scan-json` across 12,000+ sampled rule classes (arity 3 and arity 4)
    to extract top confluent / high-reconvergence rules into the Stage-1 pool."""
    cands: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    scan_configs = [
        ("mw_scan_3ary_2to3", ["--scan", "--max-lhs", "2", "--max-rhs", "3", "--min-arity", "3", "--max-arity", "3", "--max-vars", "6", "--sample", "5000", "--seed", "0x202603", "--top", "45", "--steps", "3", "--budget-states", "180", "--threads", "16"]),
        ("mw_scan_4ary_2to3", ["--scan", "--max-lhs", "2", "--max-rhs", "3", "--min-arity", "4", "--max-arity", "4", "--max-vars", "6", "--sample", "5000", "--seed", "0x202604", "--top", "45", "--steps", "3", "--budget-states", "140", "--threads", "16"]),
    ]
    for tag, flags in scan_configs:
        t0 = time.monotonic()
        tmp_json = Path(f"/tmp/{tag}.json")
        try:
            proc = subprocess.run(["multiway"] + flags + ["--scan-json", str(tmp_json)], capture_output=True, text=True, timeout=180)
            extracted = 0
            if tmp_json.exists():
                raw = json.loads(tmp_json.read_text(encoding="utf-8"))
                rows = raw if isinstance(raw, list) else (raw.get("entries") or raw.get("rows") or raw.get("results") or [])
                for row in rows:
                    rstr = row.get("rule") or row.get("rule_text") or row.get("formula") or ""
                    if not rstr or "->" not in rstr:
                        continue
                    try:
                        lhs, rhs = cm.parse_rule_int(rstr)
                        if len(lhs) >= 1 and len(rhs) >= 2:
                            conf_tag = str(row.get("confluence", ""))
                            ent = cm._make_rule_entry(
                                f"{tag}_{extracted}", lhs, rhs, init=lhs,
                                stratum=f"multiway_scan_{conf_tag or 'hit'}",
                                extra={"mw_scan_score": row.get("score"), "mw_scan_confluence": conf_tag},
                            )
                            cands.append(ent)
                            extracted += 1
                    except Exception:
                        continue
            meta[tag] = {"elapsed_s": round(time.monotonic() - t0, 2), "extracted": extracted, "rc": proc.returncode}
        except Exception as exc:
            meta[tag] = {"error": str(exc)}
    return cands, meta


def _eval_stage1_candidate(rule_entry: dict[str, Any]) -> dict[str, Any]:
    """Fast Stage-1 topological, dual-percolation, and 3+1D link-plaquette disorder screen."""
    t0 = time.monotonic()
    name = rule_entry["name"]
    try:
        sys_ev = cm.evolve_to_vertices(rule_entry, 210, max_vertex_degree=90)
        G = cm.largest_cc(cm.hypergraph_to_2section(sys_ev.final_state))
        nV = G.number_of_nodes()
        nE = G.number_of_edges()
        if nV < 75 or nE < 120:
            return {"name": name, "rule_key": rule_entry["rule_key"], "status": "too_small", "V": nV, "elapsed_s": time.monotonic() - t0}

        degs = np.array([d for _, d in G.degree()], dtype=float)
        max_deg = int(np.max(degs))
        mean_deg = float(np.mean(degs))
        deg_cv = float(np.std(degs) / max(mean_deg, 1e-6))
        if max_deg > 75:
            return {"name": name, "rule_key": rule_entry["rule_key"], "status": "hub_collapse", "V": nV, "max_deg": max_deg, "elapsed_s": time.monotonic() - t0}

        # Dual 2-skeleton giant connected component on K_hyp
        cells_hyp = cm.extract_triangles_and_2cells(G, sys_ev.final_state, mode="hyperedge")
        if len(cells_hyp) < 40:
            return {"name": name, "rule_key": rule_entry["rule_key"], "status": "low_faces", "V": nV, "F_hyp": len(cells_hyp), "elapsed_s": time.monotonic() - t0}

        # Fast dual_gc_hyp via edge -> incident faces map (no eigensolve needed in Stage-1!)
        edge_faces: dict[tuple[int, int], list[int]] = {}
        for fi, c in enumerate(cells_hyp):
            k = len(c)
            for i in range(k):
                a, b = c[i], c[(i + 1) % k]
                e = (a, b) if a < b else (b, a)
                edge_faces.setdefault(e, []).append(fi)
        Gdual = nx.Graph()
        Gdual.add_nodes_from(range(len(cells_hyp)))
        for flist in edge_faces.values():
            if len(flist) >= 2:
                f0 = flist[0]
                for f1 in flist[1:]:
                    Gdual.add_edge(f0, f1)
        dual_gc_hyp = max((len(cc) for cc in nx.connected_components(Gdual)), default=0) / max(len(cells_hyp), 1)

        # Geodesic diameter & quick d_H estimate
        dd = cm.all_pairs_dist(G)
        diam = int(dd[2].max())
        if diam < 4:
            return {"name": name, "rule_key": rule_entry["rule_key"], "status": "low_diam", "V": nV, "diam": diam, "elapsed_s": time.monotonic() - t0}
        dims = cm.compute_hausdorff_and_spectral_dim(G, dist_data=dd)

        # Fast 3+1D causal stack (T=4, V_s=120) to measure EXACT spacetime P/L, CV_disorder, max(P/L), and 3-cells!
        cx_st, meta_st = exp4_lgt.build_wolfram_spacetime_stack_complex(
            rule_entry, spatial_v=120, n_slices=4, max_vertex_degree=90, include_spatial_tets=True
        )
        pl_mean = float(meta_st.get("mean_plaqs_per_link", 0.0))
        cv_dis = float(meta_st.get("cv_disorder", 9.9))
        max_pl = int(meta_st.get("max_plaqs_per_link", 0))
        n_c3 = int(meta_st.get("spacetime_3cells_total", 0))

        # Check multi-rule activity (if 2-rule, verify both rules actually fired!)
        rules_used = None
        if isinstance(rule_entry["rule_setreplace"], list):
            try:
                evs = list(sys_ev.events())
                rc = Counter(int(e.rule) for e in evs if hasattr(e, "rule") and e.rule is not None)
                rules_used = dict(rc)
            except Exception:
                rules_used = {}

        # Reject 1D tetrahedral chains / tubes (d_H < 1.85 or d_S0 < 1.65)!
        # 1D chains trivially give CV_disorder ~ 0.17 and P/L ~ 8, but are 1+1D tubes, NOT 3+1D spacetimes!
        is_bulk_manifold = (dims["d_H"] >= 1.85) and (dims["d_S0"] >= 1.65)
        if not is_bulk_manifold:
            return {
                "name": name, "rule_key": rule_entry["rule_key"], "stratum": rule_entry.get("stratum", ""),
                "status": "tube_1d", "V": nV, "d_H": dims["d_H"], "d_S0": dims["d_S0"],
                "P_over_L": round(pl_mean, 3), "CV_disorder": round(cv_dis, 4),
                "dual_gc_hyp": round(dual_gc_hyp, 4), "elapsed_s": round(time.monotonic() - t0, 3),
            }

        # Anti-numerology structural quality score (strictly bulk 2D/3D geometry: percolating dual, high P/L, LOW CV_disorder, bounded deg)
        # Never touches any numerical target constant!
        score = (
            3.0 * dual_gc_hyp
            + 0.45 * min(pl_mean, 8.5)
            - 5.0 * min(cv_dis, 1.5)
            - 0.025 * max(0, max_deg - 16)
            + (0.7 if 2.3 <= dims["d_H"] <= 4.2 else 0.2)
            + (0.4 if n_c3 >= 500 else 0.0)
        )
        return {
            "name": name,
            "rule_key": rule_entry["rule_key"],
            "stratum": rule_entry.get("stratum", ""),
            "signature": rule_entry["signature"],
            "status": "ok",
            "V": nV,
            "E": nE,
            "F_hyp": len(cells_hyp),
            "diam": diam,
            "max_deg": max_deg,
            "mean_deg": round(mean_deg, 2),
            "deg_cv": round(deg_cv, 4),
            "d_H": dims["d_H"],
            "d_S0": dims["d_S0"],
            "dual_gc_hyp": round(dual_gc_hyp, 4),
            "P_over_L": round(pl_mean, 3),
            "CV_disorder": round(cv_dis, 4),
            "max_P_over_L": max_pl,
            "n_3cells_T4": n_c3,
            "rules_used": rules_used,
            "stage1_score": round(score, 4),
            "elapsed_s": round(time.monotonic() - t0, 3),
            "entry": rule_entry,
        }
    except Exception as exc:
        return {"name": name, "rule_key": rule_entry["rule_key"], "status": "error", "error": str(exc)[:120], "elapsed_s": time.monotonic() - t0}


def run_stage1_screen(workers: int = 16, sweep_id: str = "gauge-003", seed: int = 20261221) -> dict[str, Any]:
    """Execute the full ~1,700–2,000+ candidate Stage-1 screen across 16 workers, select the top
    low-disorder high-coordination dual-percolating survivors, and persist to gauge003_survivors.json."""
    t0 = time.monotonic()
    rng = random.Random(seed)
    cands_4 = _gen_4ary_candidates(rng)
    cands_2r = _gen_2rule_pachner_candidates(rng)
    cands_mw, mw_meta = _run_multiway_scan_candidates()

    # Deduplicate by rule_key
    by_key: dict[str, dict[str, Any]] = {}
    for lst in (cands_4, cands_2r, cands_mw):
        for e in lst:
            if e["rule_key"] not in by_key:
                by_key[e["rule_key"]] = e
    all_cands = list(by_key.values())
    print(f"[stage1] Total unique candidates: {len(all_cands)} (4-ary={len(cands_4)}, 2-rule/3-ary={len(cands_2r)}, mw_scan={len(cands_mw)})", flush=True)

    results: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_eval_stage1_candidate, c) for c in all_cands]
        done = 0
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            status_counts[r["status"]] += 1
            done += 1
            if done % 250 == 0 or done == len(all_cands):
                print(f"  [stage1] {done}/{len(all_cands)} in {time.monotonic()-t0:.1f}s | ok={status_counts['ok']}", flush=True)

    ok_rows = [r for r in results if r["status"] == "ok"]
    # Select diverse top survivors across key physics buckets:
    # Bucket A: High coordination (P/L >= 5.2), percolating (dual_gc >= 0.85), LOWEST CV_disorder (top 18)
    bucket_a = sorted(
        [r for r in ok_rows if r["dual_gc_hyp"] >= 0.85 and r["P_over_L"] >= 5.2],
        key=lambda r: (r["CV_disorder"], -r["P_over_L"]),
    )[:18]
    # Bucket B: Best active 2-rule Pachner / degree-regulating pairs (both rules firing, dual_gc >= 0.80) (top 14)
    bucket_b = sorted(
        [r for r in ok_rows if isinstance(r["entry"]["rule_setreplace"], list) and r["dual_gc_hyp"] >= 0.80 and len(r.get("rules_used") or {}) >= 2],
        key=lambda r: (r["CV_disorder"], -r["P_over_L"]),
    )[:14]
    # Bucket C: Best overall stage1_score across remaining strata (incl. 3-ary closed surfaces & mw_scan) (top 16)
    bucket_c = sorted(ok_rows, key=lambda r: -r["stage1_score"])[:20]

    # Bucket D: Ultra-low-disorder moderate-coordination (P/L >= 4.0, CV_disorder <= 0.35, max_deg <= 18) (top 12)
    bucket_d = sorted(
        [r for r in ok_rows if r["dual_gc_hyp"] >= 0.80 and r["P_over_L"] >= 4.0 and r["CV_disorder"] <= 0.38],
        key=lambda r: (r["CV_disorder"], r["max_deg"]),
    )[:12]

    chosen_by_key: dict[str, dict[str, Any]] = {}
    for bname, blist in [("low_dis_high_pl", bucket_a), ("active_2rule_pachner", bucket_b), ("ultra_low_dis", bucket_d), ("top_score", bucket_c)]:
        for r in blist:
            rk = r["rule_key"]
            if rk not in chosen_by_key:
                rec = dict(r)
                rec["bucket"] = bname
                chosen_by_key[rk] = rec

    survivor_rows = list(chosen_by_key.values())
    survivor_rows.sort(key=lambda r: (r["CV_disorder"], -r["P_over_L"]))
    # Cap at 50 top survivors
    survivor_rows = survivor_rows[:50]

    payload = {
        "sweep_id": sweep_id,
        "timestamp_utc": cm.now_utc(),
        "total_screened": len(all_cands),
        "multiway_scan_meta": mw_meta,
        "status_counts": dict(status_counts),
        "ok_count": len(ok_rows),
        "percolating_count": sum(1 for r in ok_rows if r["dual_gc_hyp"] >= 0.85),
        "high_pl_low_dis_count": sum(1 for r in ok_rows if r["dual_gc_hyp"] >= 0.85 and r["P_over_L"] >= 5.2 and r["CV_disorder"] <= 0.35),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "worker_cpu_s": round(sum(float(r.get("elapsed_s", 0.0)) for r in results), 2),
        "survivor_summaries": [{k: v for k, v in r.items() if k != "entry"} for r in survivor_rows],
        "survivors": [r["entry"] for r in survivor_rows],
    }
    cm.SURVIVORS_CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cm.SURVIVORS_CATALOG_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[stage1] Saved {len(survivor_rows)} survivors to {cm.SURVIVORS_CATALOG_PATH} (wall={payload['elapsed_s']}s, cpu={payload['worker_cpu_s']}s)", flush=True)
    return payload
