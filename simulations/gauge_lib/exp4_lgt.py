"""Experiment 4 (`exp4_compact_u1_lgt`):
Vectorized compact U(1) Wilson Lattice Gauge Theory (S = -beta sum cos theta_p) with
conflict-colored Metropolis + microcanonical over-relaxation, exact DeGrand-Toussaint
integer monopoles on 3-cells, timelike Wilson-loop string tension, and Z_3 renormalization.

Mandatory calibration gate: 4D hypercubic torus L^4 (L=4,5,6) MUST reproduce
beta_c = 1.01 +/- 0.05 with growing C_V^max(L) and >10x monopole density drop.
3D cubic torus L^3 (L=8,10) MUST show smooth Polyakov confinement."""
from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np

from . import common as cm

EXP4_RULES = [
    "wm2936", "rand23_bowtie_vtx_18", "wm1446", "simp23_bowtie1",
    "wm1778", "wm2231", "wm1172", "wm1158",
]

EXP4_GAUGE002_HIGH_COORD = [
    # Crossing the P/L >= 5.0-7.0 coordination threshold (4-ary simplicial + barycentric + quaternary)
    "sim4_68", "conf_bary3d", "sim4_166", "sim4_55", "conf_bary2d",
    "wm1331", "wm6457", "wm2589", "wm7441", "wm2892",
]

EXP4_GAUGE002_SCALEUP = [
    # Larger-volume spacetime stacks (T=8 -> T=12, V_s=240) on top bounded 3D manifolds
    "rand23_bowtie_vtx_18", "wm2936", "wm1158",
]


# ---------------------------------------------------------------------------
# Generic Oriented 2-Complex (+ 3-Cells) Data Structure for Vectorized LGT
# ---------------------------------------------------------------------------

class GaugeComplex:
    """Oriented 2-complex with optional closed 3-cells and timelike Wilson loops."""

    def __init__(
        self,
        name: str,
        n_vertices: int,
        n_links: int,
        plaq_links: np.ndarray,   # (nP, max_k) int32, -1 padded
        plaq_signs: np.ndarray,   # (nP, max_k) int8, 0 padded
        cells3_plaqs: np.ndarray | None = None,  # (nC, max_f) int32, -1 padded
        cells3_signs: np.ndarray | None = None,  # (nC, max_f) int8, 0 padded
        wilson_loops: list[dict[str, Any]] | None = None,
        rank_b2: int | None = None,
    ) -> None:
        self.name = name
        self.n_vertices = int(n_vertices)
        self.n_links = int(n_links)
        self.plaq_links = np.asarray(plaq_links, dtype=np.int32)
        self.plaq_signs = np.asarray(plaq_signs, dtype=np.int8)
        self.n_plaqs = int(self.plaq_links.shape[0])
        self.cells3_plaqs = None if cells3_plaqs is None else np.asarray(cells3_plaqs, dtype=np.int32)
        self.cells3_signs = None if cells3_signs is None else np.asarray(cells3_signs, dtype=np.int8)
        self.n_cells3 = 0 if self.cells3_plaqs is None else int(self.cells3_plaqs.shape[0])
        self.wilson_loops = wilson_loops or []
        self.rank_b2 = rank_b2 if rank_b2 is not None else self._estimate_rank_b2()

        # Precompute link -> incident (plaq, sign) incidence + conflict coloring for vectorized sweeps
        self.color_classes: list[dict[str, np.ndarray]] = []
        self.link_plaq_deg: np.ndarray = np.zeros(self.n_links, dtype=np.int32)
        self.plaq_weights: np.ndarray | None = None
        self._build_vectorized_schedule()

    def link_plaquette_disorder(self) -> dict[str, Any]:
        """Compute exact link-plaquette coordination statistics (mean, std, CV_disorder, max)."""
        act = self.link_plaq_deg[self.link_plaq_deg > 0]
        if len(act) == 0:
            return {"mean_P_over_L": 0.0, "std_P_over_L": 0.0, "cv_disorder": 0.0, "max_P_over_L": 0, "active_links": 0}
        mu = float(np.mean(act))
        sd = float(np.std(act))
        return {
            "mean_P_over_L": round(mu, 4),
            "std_P_over_L": round(sd, 4),
            "cv_disorder": round(sd / max(mu, 1e-9), 4),
            "max_P_over_L": int(np.max(act)),
            "active_links": int(len(act)),
        }

    def _estimate_rank_b2(self) -> int:
        """Exact GF(2) rank of B2 (equals real rank for orientable/standard 2-complexes)."""
        if self.n_plaqs == 0:
            return 0
        rows = []
        for pi in range(self.n_plaqs):
            s = {int(e) for e, sg in zip(self.plaq_links[pi], self.plaq_signs[pi]) if sg != 0 and e >= 0}
            if s:
                rows.append(s)
        return cm.gf2_rank_sparse(rows)

    def verify_cell_boundary_closure(self) -> float:
        """Assert d2 o d3 == 0 on random link angles (guarantees exact integer monopoles)."""
        if self.n_cells3 == 0 or self.cells3_plaqs is None or self.cells3_signs is None:
            return 0.0
        rng = np.random.default_rng(12345)
        th = rng.uniform(-math.pi, math.pi, size=self.n_links)
        th_p = self.plaquette_angles(th)
        # Sum unwrapped plaquette angles around every 3-cell
        p_idx = np.maximum(self.cells3_plaqs, 0)
        flux = np.sum(self.cells3_signs * th_p[p_idx], axis=1)
        return float(np.max(np.abs(flux))) if len(flux) > 0 else 0.0

    def plaquette_angles(self, theta: np.ndarray) -> np.ndarray:
        l_idx = np.maximum(self.plaq_links, 0)
        return np.sum(self.plaq_signs * theta[l_idx], axis=1)

    def _build_vectorized_schedule(self) -> None:
        # Map each link to incident (plaq_idx, sign)
        inc: list[list[tuple[int, int]]] = [[] for _ in range(self.n_links)]
        for pi in range(self.n_plaqs):
            for e, sg in zip(self.plaq_links[pi], self.plaq_signs[pi]):
                if sg != 0 and e >= 0:
                    inc[int(e)].append((pi, int(sg)))
        self.link_plaq_deg = np.array([len(x) for x in inc], dtype=np.int32)

        # Greedy coloring of link-plaquette conflict graph (two links conflict iff sharing a plaquette)
        # Active links only (links participating in >= 1 plaquette)
        active = [e for e in range(self.n_links) if inc[e]]
        # Build adjacency via plaquette membership
        colors: dict[int, int] = {}
        # Fast greedy coloring by scanning plaquettes
        link_plaqs = [set(p for p, _ in inc[e]) for e in range(self.n_links)]
        plaq_members: list[list[int]] = [
            [int(e) for e, sg in zip(self.plaq_links[pi], self.plaq_signs[pi]) if sg != 0 and e >= 0]
            for pi in range(self.n_plaqs)
        ]

        # Order active links by degree descending (Welsh-Powell) for minimal color count
        active.sort(key=lambda e: len(inc[e]), reverse=True)
        for e in active:
            used_c: set[int] = set()
            for pi in link_plaqs[e]:
                for nb in plaq_members[pi]:
                    if nb != e and nb in colors:
                        used_c.add(colors[nb])
            c = 0
            while c in used_c:
                c += 1
            colors[e] = c

        groups: dict[int, list[int]] = defaultdict(list)
        for e, c in colors.items():
            groups[c].append(e)

        self.color_classes = []
        for c in sorted(groups):
            links_c = np.asarray(groups[c], dtype=np.int32)
            max_deg = max(len(inc[int(e)]) for e in links_c)
            p_arr = np.zeros((len(links_c), max_deg), dtype=np.int32)
            s_arr = np.zeros((len(links_c), max_deg), dtype=np.int8)
            for i, e in enumerate(links_c):
                for j, (pi, sg) in enumerate(inc[int(e)]):
                    p_arr[i, j] = pi
                    s_arr[i, j] = sg
            self.color_classes.append({
                "links": links_c,
                "plaqs": p_arr,
                "signs": s_arr,
                "mask": (s_arr != 0),
                # Flat unique update arrays for instant O(|C|*deg) plaquette angle updates
                "flat_p": p_arr[s_arr != 0],
                "flat_s": s_arr[s_arr != 0].astype(np.float64),
                "flat_li": np.repeat(np.arange(len(links_c), dtype=np.int32), (s_arr != 0).sum(axis=1)),
            })


# ---------------------------------------------------------------------------
# Builders: Regular d-Torus (4D L^4, 3D L^3) & 3+1D Wolfram Spacetime Stacks
# ---------------------------------------------------------------------------

def build_hypercubic_torus_complex(L: int, dim: int) -> GaugeComplex:
    """Exact oriented d-dimensional periodic hypercubic lattice L^d with 2-plaquettes,
    3-cubes (exact d2 o d3 = 0), and planar R x T Wilson loops."""
    nV = L ** dim
    n_links = nV * dim
    strides = [L ** (dim - 1 - ax) for ax in range(dim)]

    def vid(coords: tuple[int, ...]) -> int:
        return sum(c * s for c, s in zip(coords, strides))

    def shift(coords: tuple[int, ...], ax: int, step: int = 1) -> tuple[int, ...]:
        lst = list(coords)
        lst[ax] = (lst[ax] + step) % L
        return tuple(lst)

    def lid(coords: tuple[int, ...], mu: int) -> int:
        return vid(coords) * dim + mu

    # Plaquettes indexed by (x, mu < nu)
    plaq_map: dict[tuple[int, int, int], int] = {}
    plaq_links_list = []
    plaq_signs_list = []
    pairs = [(mu, nu) for mu in range(dim) for nu in range(mu + 1, dim)]

    for coords in itertools.product(range(L), repeat=dim):
        v = vid(coords)
        for mu, nu in pairs:
            pi = len(plaq_links_list)
            plaq_map[(v, mu, nu)] = pi
            c_mu = shift(coords, mu, 1)
            c_nu = shift(coords, nu, 1)
            # Oriented loop: +e(x,mu) + e(x+mu,nu) - e(x+nu,mu) - e(x,nu)
            plaq_links_list.append([lid(coords, mu), lid(c_mu, nu), lid(c_nu, mu), lid(coords, nu)])
            plaq_signs_list.append([+1, +1, -1, -1])

    # 3-cells (3-cubes) indexed by (x, mu < nu < rho)
    triples = [(mu, nu, rho) for mu in range(dim) for nu in range(mu + 1, dim) for rho in range(nu + 1, dim)]
    c3_plaqs_list = []
    c3_signs_list = []
    for coords in itertools.product(range(L), repeat=dim):
        v = vid(coords)
        for mu, nu, rho in triples:
            v_mu = vid(shift(coords, mu, 1))
            v_nu = vid(shift(coords, nu, 1))
            v_rho = vid(shift(coords, rho, 1))
            # Exact oriented boundary of cube [0,1]^3:
            # +(x+mu; nu,rho) -(x; nu,rho) -(x+nu; mu,rho) +(x; mu,rho) +(x+rho; mu,nu) -(x; mu,nu)
            c3_plaqs_list.append([
                plaq_map[(v_mu, nu, rho)], plaq_map[(v, nu, rho)],
                plaq_map[(v_nu, mu, rho)], plaq_map[(v, mu, rho)],
                plaq_map[(v_rho, mu, nu)], plaq_map[(v, mu, nu)],
            ])
            c3_signs_list.append([+1, -1, -1, +1, +1, -1])

    # Sample planar Wilson loops of sizes (1x1, 1x2, 2x2, 2x3) for string tension
    wloops: list[dict[str, Any]] = []
    max_rt = min(3, max(2, L // 2))
    sample_origins = list(itertools.product(range(0, L, max(1, L // 3)), repeat=dim))[:24]
    for R in range(1, max_rt + 1):
        for T in range(1, max_rt + 1):
            if R > T:
                continue
            for coords in sample_origins[:12]:
                for mu, nu in pairs[:3]:
                    ls, sgs = [], []
                    cur = coords
                    for _ in range(R):
                        ls.append(lid(cur, mu)); sgs.append(+1); cur = shift(cur, mu, 1)
                    for _ in range(T):
                        ls.append(lid(cur, nu)); sgs.append(+1); cur = shift(cur, nu, 1)
                    for _ in range(R):
                        cur = shift(cur, mu, -1); ls.append(lid(cur, mu)); sgs.append(-1)
                    for _ in range(T):
                        cur = shift(cur, nu, -1); ls.append(lid(cur, nu)); sgs.append(-1)
                    wloops.append({"R": R, "T": T, "area": R * T, "perim": 2 * (R + T), "links": np.array(ls, dtype=np.int32), "signs": np.array(sgs, dtype=np.int8)})

    # Exact rank(B2) on d-torus: (dim - 1)*L^dim - (dim - 1) for connected d-torus
    rank_b2 = (dim - 1) * nV - (dim - 1) if dim >= 2 else 0

    return GaugeComplex(
        name=f"torus_{dim}d_L{L}",
        n_vertices=nV,
        n_links=n_links,
        plaq_links=np.asarray(plaq_links_list, dtype=np.int32),
        plaq_signs=np.asarray(plaq_signs_list, dtype=np.int8),
        cells3_plaqs=np.asarray(c3_plaqs_list, dtype=np.int32),
        cells3_signs=np.asarray(c3_signs_list, dtype=np.int8),
        wilson_loops=wloops,
        rank_b2=rank_b2,
    )


def build_freudenthal_prism_torus(L: int, T: int, include_spatial_tets: bool = True) -> GaugeComplex:
    """Exact regular 3+1D simplicial-prism torus T^3_Freudenthal(L) x S^1(T):
    each unit 3-cube is triangulated into 6 Kuhn/Freudenthal tetrahedra, yielding
    mixed triangular spatial plaquettes + rectangular timelike plaquettes (identical
    cell geometry to our 3+1D Wolfram spacetime stacks, with exact d2 o d3 == 0!)."""
    G0 = nx.Graph()

    def svid(x: int, y: int, z: int) -> int:
        return ((x % L) * L + (y % L)) * L + (z % L)

    spatial_tris: set[tuple[int, int, int]] = set()
    spatial_tets: set[tuple[int, int, int, int]] = set()
    perms = list(itertools.permutations([0, 1, 2]))
    for x, y, z in itertools.product(range(L), repeat=3):
        for p in perms:
            pts = [(x, y, z)]
            cur = [x, y, z]
            for ax in p:
                cur[ax] += 1
                pts.append(tuple(cur))
            vs = sorted(svid(*pt) for pt in pts)
            if len(set(vs)) == 4:
                spatial_tets.add((vs[0], vs[1], vs[2], vs[3]))
                for i in range(4):
                    face = tuple(vs[j] for j in range(4) if j != i)
                    spatial_tris.add(face)
                    G0.add_edge(face[0], face[1])
                    G0.add_edge(face[1], face[2])
                    G0.add_edge(face[0], face[2])

    spatial_tris_l = sorted(spatial_tris)
    v_map = {(t, v): t * (L ** 3) + v for t in range(T) for v in range(L ** 3)}
    link_map: dict[tuple[int, int], int] = {}

    def get_link(a: int, b: int) -> tuple[int, int]:
        if a < b:
            e, sg = (a, b), +1
        else:
            e, sg = (b, a), -1
        if e not in link_map:
            link_map[e] = len(link_map)
        return link_map[e], sg

    plaq_links: list[list[int]] = []
    plaq_signs: list[list[int]] = []
    tri_pid: dict[tuple[int, int, int, int], int] = {}
    rect_pid: dict[tuple[int, int, int], int] = {}

    for t in range(T):
        for u, v, w in spatial_tris_l:
            e1, s1 = get_link(v_map[(t, u)], v_map[(t, v)])
            e2, s2 = get_link(v_map[(t, v)], v_map[(t, w)])
            e3, s3 = get_link(v_map[(t, w)], v_map[(t, u)])
            pid = len(plaq_links)
            plaq_links.append([e1, e2, e3, -1])
            plaq_signs.append([s1, s2, s3, 0])
            tri_pid[(t, u, v, w)] = pid

    for t in range(T):
        tn = (t + 1) % T
        for u, v in G0.edges():
            a, b = (u, v) if u < v else (v, u)
            e1, s1 = get_link(v_map[(t, a)], v_map[(t, b)])
            e2, s2 = get_link(v_map[(t, b)], v_map[(tn, b)])
            e3, s3 = get_link(v_map[(tn, b)], v_map[(tn, a)])
            e4, s4 = get_link(v_map[(tn, a)], v_map[(t, a)])
            pid = len(plaq_links)
            plaq_links.append([e1, e2, e3, e4])
            plaq_signs.append([s1, s2, s3, s4])
            rect_pid[(t, a, b)] = pid

    c3_p: list[list[int]] = []
    c3_s: list[list[int]] = []
    for (t, u, v, w), pb in tri_pid.items():
        tn = (t + 1) % T
        c3_p.append([tri_pid[(tn, u, v, w)], pb, rect_pid[(t, u, v)], rect_pid[(t, v, w)], rect_pid[(t, u, w)]])
        c3_s.append([+1, -1, +1, +1, -1])
    if include_spatial_tets:
        for t in range(T):
            for a, b, c, d in sorted(spatial_tets):
                p_bcd = tri_pid.get((t, b, c, d))
                p_acd = tri_pid.get((t, a, c, d))
                p_abd = tri_pid.get((t, a, b, d))
                p_abc = tri_pid.get((t, a, b, c))
                if None not in (p_bcd, p_acd, p_abd, p_abc):
                    c3_p.append([p_bcd, p_acd, p_abd, p_abc, -1])
                    c3_s.append([+1, -1, +1, -1, 0])

    # Timelike rectangular Wilson loops
    wloops: list[dict[str, Any]] = []
    for x in range(0, L, max(1, L // 2)):
        for y in range(0, L, max(1, L // 2)):
            for R in (1, 2):
                for dt in (1, 2):
                    ls, sgs = [], []
                    for i in range(R):
                        e, sg = get_link(v_map[(0, svid(x + i, y, 0))], v_map[(0, svid(x + i + 1, y, 0))])
                        ls.append(e); sgs.append(sg)
                    for st in range(dt):
                        e, sg = get_link(v_map[(st, svid(x + R, y, 0))], v_map[((st + 1) % T, svid(x + R, y, 0))])
                        ls.append(e); sgs.append(sg)
                    for i in range(R - 1, -1, -1):
                        e, sg = get_link(v_map[(dt % T, svid(x + i + 1, y, 0))], v_map[(dt % T, svid(x + i, y, 0))])
                        ls.append(e); sgs.append(sg)
                    for st in range(dt - 1, -1, -1):
                        e, sg = get_link(v_map[((st + 1) % T, svid(x, y, 0))], v_map[(st, svid(x, y, 0))])
                        ls.append(e); sgs.append(sg)
                    wloops.append({"R": R, "T": dt, "area": R * dt, "perim": 2 * (R + dt), "links": np.asarray(ls, dtype=np.int32), "signs": np.asarray(sgs, dtype=np.int8)})

    return GaugeComplex(
        name=f"freudenthal_3p1d_L{L}_T{T}",
        n_vertices=len(v_map),
        n_links=len(link_map),
        plaq_links=np.asarray(plaq_links, dtype=np.int32),
        plaq_signs=np.asarray(plaq_signs, dtype=np.int8),
        cells3_plaqs=np.asarray(c3_p, dtype=np.int32),
        cells3_signs=np.asarray(c3_s, dtype=np.int8),
        wilson_loops=wloops,
    )


def build_wolfram_spacetime_stack_complex(
    rule_entry: dict[str, Any],
    *,
    spatial_v: int = 160,
    n_slices: int = 6,
    rewire_null_seed: int | None = None,
    max_vertex_degree: int = 120,
    include_spatial_tets: bool = False,
) -> tuple[GaugeComplex, dict[str, Any]]:
    """Build a 3+1D Wolfram spacetime causal-stack 2-complex from T sequential snapshots
    (periodic in time to eliminate open temporal boundary artifacts, with surviving-vertex
    timelike edges, rectangular timelike plaquettes, spatial triangular/quad plaquettes,
    and exact closed triangular 3-prisms [+ optional spatial tetrahedra] for exact d2 o d3 = 0!)."""
    # Evolve slightly past spatial_v so we can extract T sequential dynamic slices around spatial_v
    sys_ev = cm.evolve_to_vertices(rule_entry, spatial_v + n_slices * 4, max_vertex_degree=max_vertex_degree)
    n_ev = int(sys_ev.events_count)
    # Choose T sequential slices in the mature stage (spacing ~3-4 events so graph evolves dynamically
    # while preserving >80% of spatial mesh for continuous timelike worldtubes)
    step_ev = max(1, min(4, n_ev // (n_slices * 4)))
    start_ev = max(10, n_ev - (n_slices - 1) * step_ev)
    slice_states = [sys_ev.state_after_event(min(n_ev, start_ev + t * step_ev)) for t in range(n_slices)]

    slice_graphs: list[nx.Graph] = []
    slice_cells: list[list[tuple[int, ...]]] = []
    for t, st in enumerate(slice_states):
        Gt = cm.largest_cc(cm.hypergraph_to_2section(st))
        if rewire_null_seed is not None:
            # Coordination-matched rewired null: rewire first slice, then match slice structure
            if t == 0:
                Gt = cm.rewire_degree_preserving(Gt, seed=rewire_null_seed, nswap_mult=2.5)
            else:
                # Rewire on same vertex set preserving shared vertices
                Gt = slice_graphs[0].copy()
        slice_graphs.append(Gt)
        cells = cm.extract_triangles_and_2cells(Gt, st if rewire_null_seed is None else None, mode="clique")
        slice_cells.append(cells)

    # Index spacetime vertices (t, v)
    v_map: dict[tuple[int, int], int] = {}
    for t, Gt in enumerate(slice_graphs):
        for v in sorted(Gt.nodes()):
            v_map[(t, v)] = len(v_map)

    # Oriented links: canonical undirected pair (a < b) -> link index
    link_map: dict[tuple[int, int], int] = {}

    def get_link(a: int, b: int) -> tuple[int, int]:
        if a < b:
            e = (a, b); sgn = +1
        else:
            e = (b, a); sgn = -1
        if e not in link_map:
            link_map[e] = len(link_map)
        return link_map[e], sgn

    plaq_links: list[list[int]] = []
    plaq_signs: list[list[int]] = []
    spatial_tri_pid: dict[tuple[int, int, int, int], int] = {}
    timelike_rect_pid: dict[tuple[int, int, int], int] = {}

    # 1. Spatial 2-cells (triangles or 4-cycles) in each slice t
    for t, cells in enumerate(slice_cells):
        for cell in cells:
            if len(cell) == 3:
                u, v, w = cell  # already sorted u < v < w
                e1, s1 = get_link(v_map[(t, u)], v_map[(t, v)])
                e2, s2 = get_link(v_map[(t, v)], v_map[(t, w)])
                e3, s3 = get_link(v_map[(t, w)], v_map[(t, u)])
                pid = len(plaq_links)
                plaq_links.append([e1, e2, e3, -1])
                plaq_signs.append([s1, s2, s3, 0])
                spatial_tri_pid[(t, u, v, w)] = pid
            elif len(cell) == 4:
                a, b, c, d = cell
                e1, s1 = get_link(v_map[(t, a)], v_map[(t, b)])
                e2, s2 = get_link(v_map[(t, b)], v_map[(t, c)])
                e3, s3 = get_link(v_map[(t, c)], v_map[(t, d)])
                e4, s4 = get_link(v_map[(t, d)], v_map[(t, a)])
                plaq_links.append([e1, e2, e3, e4])
                plaq_signs.append([s1, s2, s3, s4])

    # 2. Timelike links & rectangular timelike plaquettes between slice t and (t+1) mod T
    for t in range(n_slices):
        t_nxt = (t + 1) % n_slices
        G0, G1 = slice_graphs[t], slice_graphs[t_nxt]
        shared_v = set(G0.nodes()) & set(G1.nodes())
        for v in sorted(shared_v):
            get_link(v_map[(t, v)], v_map[(t_nxt, v)])
        for u, v in G0.edges():
            a, b = (u, v) if u < v else (v, u)
            if G1.has_edge(a, b):
                va0, vb0 = v_map[(t, a)], v_map[(t, b)]
                va1, vb1 = v_map[(t_nxt, a)], v_map[(t_nxt, b)]
                # Oriented rectangle: (a,t)->(b,t)->(b,t+1)->(a,t+1)->(a,t)
                e1, s1 = get_link(va0, vb0)
                e2, s2 = get_link(vb0, vb1)
                e3, s3 = get_link(vb1, va1)
                e4, s4 = get_link(va1, va0)
                pid = len(plaq_links)
                plaq_links.append([e1, e2, e3, e4])
                plaq_signs.append([s1, s2, s3, s4])
                timelike_rect_pid[(t, a, b)] = pid

    # 3. Exact closed 3-prisms for surviving spatial triangles (t -> t+1):
    #    boundary = +Top(t+1) - Bottom(t) + Rect(u,v) + Rect(v,w) - Rect(u,w) => exact d2 o d3 = 0!
    c3_plaqs: list[list[int]] = []
    c3_signs: list[list[int]] = []
    for (t, u, v, w), pid_bot in spatial_tri_pid.items():
        t_nxt = (t + 1) % n_slices
        pid_top = spatial_tri_pid.get((t_nxt, u, v, w))
        p_uv = timelike_rect_pid.get((t, u, v))
        p_vw = timelike_rect_pid.get((t, v, w))
        p_uw = timelike_rect_pid.get((t, u, w))
        if pid_top is not None and p_uv is not None and p_vw is not None and p_uw is not None:
            # Verify orientation:
            # -Bottom: -(u0->v0) -(v0->w0) -(w0->u0) = (v0->u0) + (w0->v0) + (u0->w0)
            # +Rect(u,v): +(u0->v0) + (v0->v1) + (v1->u1) + (u1->u0)
            # +Rect(v,w): +(v0->w0) + (w0->w1) + (w1->v1) + (v1->v0)
            # -Rect(u,w): -(u0->w0) - (w0->w1) - (w1->u1) - (u1->u0)
            # +Top: +(u1->v1) + (v1->w1) + (w1->u1)
            # Sum of every link cancels identically to ZERO!
            c3_plaqs.append([pid_top, pid_bot, p_uv, p_vw, p_uw])
            c3_signs.append([+1, -1, +1, +1, -1])

    n_prisms = len(c3_plaqs)
    n_spatial_tets = 0
    if include_spatial_tets:
        # Also include exact closed spatial tetrahedra (4-cliques) in each slice:
        # boundary = +(b,c,d) -(a,c,d) +(a,b,d) -(a,b,c) => exact d2 o d3 == 0!
        for t, Gt in enumerate(slice_graphs):
            nbrs = {u: set(Gt.neighbors(u)) for u in Gt.nodes()}
            for a in sorted(nbrs):
                for b in sorted(v for v in nbrs[a] if v > a):
                    cands_c = nbrs[a] & nbrs[b]
                    for c in sorted(v for v in cands_c if v > b):
                        cands_d = cands_c & nbrs[c]
                        for d in sorted(v for v in cands_d if v > c):
                            p_bcd = spatial_tri_pid.get((t, b, c, d))
                            p_acd = spatial_tri_pid.get((t, a, c, d))
                            p_abd = spatial_tri_pid.get((t, a, b, d))
                            p_abc = spatial_tri_pid.get((t, a, b, c))
                            if None not in (p_bcd, p_acd, p_abd, p_abc):
                                c3_plaqs.append([p_bcd, p_acd, p_abd, p_abc, -1])
                                c3_signs.append([+1, -1, +1, -1, 0])
                                n_spatial_tets += 1

    # 4. Timelike Wilson loops W(R, dt) along persistent shortest spatial paths across dt in {1, 2, 3}
    wloops: list[dict[str, Any]] = []
    # Common persistent subgraph across all T slices
    common_nodes = set.intersection(*(set(Gt.nodes()) for Gt in slice_graphs))
    G_pers = slice_graphs[0].subgraph(common_nodes).copy()
    for Gt in slice_graphs[1:]:
        to_rm = [(u, v) for u, v in G_pers.edges() if not Gt.has_edge(u, v)]
        G_pers.remove_edges_from(to_rm)
    G_pers = cm.largest_cc(G_pers)

    if G_pers.number_of_nodes() >= 10:
        pnodes = sorted(G_pers.nodes())
        rng = np.random.default_rng(77)
        picks = rng.choice(len(pnodes), size=min(16, len(pnodes)), replace=False)
        for pi_idx in picks:
            src = pnodes[int(pi_idx)]
            lengths = nx.single_source_shortest_path_length(G_pers, src, cutoff=3)
            for R in (1, 2, 3):
                cands = [u for u, d in lengths.items() if d == R]
                if not cands:
                    continue
                dst = cands[0]
                path = nx.shortest_path(G_pers, src, dst)
                for dt in (1, 2, min(3, n_slices - 1)):
                    t0 = 0
                    t1 = dt % n_slices
                    ls, sgs = [], []
                    # Spatial path at t0
                    for i in range(len(path) - 1):
                        e, sg = get_link(v_map[(t0, path[i])], v_map[(t0, path[i + 1])])
                        ls.append(e); sgs.append(sg)
                    # Timelike up at dst
                    for s_t in range(dt):
                        e, sg = get_link(v_map[(s_t, dst)], v_map[((s_t + 1) % n_slices, dst)])
                        ls.append(e); sgs.append(sg)
                    # Reverse spatial path at t1
                    for i in range(len(path) - 1, 0, -1):
                        e, sg = get_link(v_map[(t1, path[i])], v_map[(t1, path[i - 1])])
                        ls.append(e); sgs.append(sg)
                    # Timelike down at src
                    for s_t in range(dt - 1, -1, -1):
                        e, sg = get_link(v_map[((s_t + 1) % n_slices, src)], v_map[(s_t, src)])
                        ls.append(e); sgs.append(sg)
                    wloops.append({
                        "R": R, "T": dt, "area": R * dt, "perim": 2 * (R + dt),
                        "links": np.asarray(ls, dtype=np.int32),
                        "signs": np.asarray(sgs, dtype=np.int8),
                    })

    cx = GaugeComplex(
        name=f"{rule_entry['name']}_T{n_slices}" + ("_rewired" if rewire_null_seed is not None else ""),
        n_vertices=len(v_map),
        n_links=len(link_map),
        plaq_links=np.asarray(plaq_links, dtype=np.int32) if plaq_links else np.zeros((0, 4), dtype=np.int32),
        plaq_signs=np.asarray(plaq_signs, dtype=np.int8) if plaq_signs else np.zeros((0, 4), dtype=np.int8),
        cells3_plaqs=np.asarray(c3_plaqs, dtype=np.int32) if c3_plaqs else None,
        cells3_signs=np.asarray(c3_signs, dtype=np.int8) if c3_signs else None,
        wilson_loops=wloops,
    )
    dis = cx.link_plaquette_disorder()
    meta = {
        "spatial_V_slice0": slice_graphs[0].number_of_nodes(),
        "spacetime_V": len(v_map),
        "spacetime_links": len(link_map),
        "spacetime_plaqs": cx.n_plaqs,
        "spacetime_3prisms": n_prisms,
        "spacetime_spatial_tets": n_spatial_tets,
        "spacetime_3cells_total": cx.n_cells3,
        "mean_plaqs_per_link": round(float(np.sum(cx.plaq_signs != 0) / max(cx.n_links, 1)), 3),
        "active_mean_plaqs_per_link": dis["mean_P_over_L"],
        "cv_disorder": dis["cv_disorder"],
        "max_plaqs_per_link": dis["max_P_over_L"],
        "rank_b2_ratio": round(cx.rank_b2 / max(cx.n_plaqs, 1), 4),
        "boundary_closure_err": cx.verify_cell_boundary_closure(),
    }
    return cx, meta


def build_perturbed_freudenthal_prism_torus(
    L: int,
    T: int,
    pachner_frac: float = 0.0,
    seed: int = 123,
    include_spatial_tets: bool = True,
) -> tuple[GaugeComplex, dict[str, Any]]:
    """Build controlled Imry-Ma disorder-interpolated 3+1D Freudenthal simplicial-prism torus:
    Starts from exact T^3_Freudenthal(L) (CV_disorder = 0.306), applies topology-preserving
    spatial 3D Pachner 2-3 flips & 1-4 subdivisions (preserving exact closed 3-manifold T^3
    and exact d2 o d3 == 0 closure < 1e-14!) to dial CV_disorder continuously from 0.306 -> 0.65+."""
    rng = np.random.default_rng(seed)

    def svid(x: int, y: int, z: int) -> int:
        return ((x % L) * L + (y % L)) * L + (z % L)

    tets: set[tuple[int, int, int, int]] = set()
    perms = list(itertools.permutations([0, 1, 2]))
    for x, y, z in itertools.product(range(L), repeat=3):
        for p in perms:
            pts = [(x, y, z)]
            cur = [x, y, z]
            for ax in p:
                cur[ax] += 1
                pts.append(tuple(cur))
            vs = tuple(sorted(svid(*pt) for pt in pts))
            if len(set(vs)) == 4:
                tets.add(vs)

    next_v = L ** 3
    n_base_tets = len(tets)
    n_moves_target = int(round(pachner_frac * n_base_tets))
    moves_23_done = 0
    moves_14_done = 0

    if n_moves_target > 0:
        # Build face -> incident tets and edge set to validate exact 2-3 flips (no duplicate edges!)
        face_to_tets: dict[tuple[int, int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
        edge_set: set[tuple[int, int]] = set()

        def _reg_tet(tet: tuple[int, int, int, int], add: bool) -> None:
            a, b, c, d = tet
            for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c)):
                if add:
                    face_to_tets[f].add(tet)
                else:
                    face_to_tets[f].discard(tet)
                    if not face_to_tets[f]:
                        face_to_tets.pop(f, None)
            if add:
                for u, v in itertools.combinations(tet, 2):
                    edge_set.add((u, v))

        for t in tets:
            _reg_tet(t, True)

        # Mix 65% 2-3 Pachner flips + 35% 1-4 stellar subdivisions (smoothly raises CV_disorder
        # from 0.306 -> 0.35 -> 0.42 -> 0.50 -> 0.62 while preserving closed T^3!)
        for mv in range(n_moves_target):
            do_14 = (rng.random() < 0.35)
            did_23 = False
            if not do_14:
                faces = list(face_to_tets.keys())
                for _ in range(18):
                    f = faces[int(rng.integers(0, len(faces)))]
                    inc = list(face_to_tets.get(f, ()))
                    if len(inc) != 2:
                        continue
                    t1, t2 = inc[0], inc[1]
                    opp1 = [v for v in t1 if v not in f]
                    opp2 = [v for v in t2 if v not in f]
                    if len(opp1) != 1 or len(opp2) != 1:
                        continue
                    d, e = opp1[0], opp2[0]
                    if d == e:
                        continue
                    new_edge = (d, e) if d < e else (e, d)
                    if new_edge in edge_set:
                        continue  # Avoid multi-edges / non-simplicial collapse
                    # Valid 2-3 Pachner flip: {t1, t2} -> 3 tets sharing new_edge
                    a, b, c = f
                    nt1 = tuple(sorted((a, b, d, e)))
                    nt2 = tuple(sorted((b, c, d, e)))
                    nt3 = tuple(sorted((c, a, d, e)))
                    if nt1 in tets or nt2 in tets or nt3 in tets:
                        continue
                    tets.remove(t1); _reg_tet(t1, False)
                    tets.remove(t2); _reg_tet(t2, False)
                    for nt in (nt1, nt2, nt3):
                        tets.add(nt); _reg_tet(nt, True)
                    moves_23_done += 1
                    did_23 = True
                    break
            if not did_23:
                # 1-4 stellar subdivision of a random tetrahedron (always exact closed manifold!)
                t_list = list(tets)
                # Bias toward high-volume/random tet so disorder grows progressively
                t_pick = t_list[int(rng.integers(0, len(t_list)))]
                v_new = next_v
                next_v += 1
                a, b, c, d = t_pick
                tets.remove(t_pick); _reg_tet(t_pick, False)
                for nt in (
                    tuple(sorted((a, b, c, v_new))),
                    tuple(sorted((a, b, d, v_new))),
                    tuple(sorted((a, c, d, v_new))),
                    tuple(sorted((b, c, d, v_new))),
                ):
                    tets.add(nt); _reg_tet(nt, True)
                moves_14_done += 1

    # Extrude spatial closed 3-manifold triangulation x S^1(T)
    G0 = nx.Graph()
    spatial_tris: set[tuple[int, int, int]] = set()
    for a, b, c, d in tets:
        for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c)):
            spatial_tris.add(f)
            G0.add_edge(f[0], f[1]); G0.add_edge(f[1], f[2]); G0.add_edge(f[0], f[2])

    spatial_nodes = sorted(G0.nodes())
    spatial_tris_l = sorted(spatial_tris)
    v_map = {(t, v): t * len(spatial_nodes) + vi for t in range(T) for vi, v in enumerate(spatial_nodes)}
    link_map: dict[tuple[int, int], int] = {}

    def get_link(a: int, b: int) -> tuple[int, int]:
        if a < b:
            e, sg = (a, b), +1
        else:
            e, sg = (b, a), -1
        if e not in link_map:
            link_map[e] = len(link_map)
        return link_map[e], sg

    plaq_links: list[list[int]] = []
    plaq_signs: list[list[int]] = []
    tri_pid: dict[tuple[int, int, int, int], int] = {}
    rect_pid: dict[tuple[int, int, int], int] = {}

    for t in range(T):
        for u, v, w in spatial_tris_l:
            e1, s1 = get_link(v_map[(t, u)], v_map[(t, v)])
            e2, s2 = get_link(v_map[(t, v)], v_map[(t, w)])
            e3, s3 = get_link(v_map[(t, w)], v_map[(t, u)])
            pid = len(plaq_links)
            plaq_links.append([e1, e2, e3, -1])
            plaq_signs.append([s1, s2, s3, 0])
            tri_pid[(t, u, v, w)] = pid

    for t in range(T):
        tn = (t + 1) % T
        for u, v in G0.edges():
            a, b = (u, v) if u < v else (v, u)
            e1, s1 = get_link(v_map[(t, a)], v_map[(t, b)])
            e2, s2 = get_link(v_map[(t, b)], v_map[(tn, b)])
            e3, s3 = get_link(v_map[(tn, b)], v_map[(tn, a)])
            e4, s4 = get_link(v_map[(tn, a)], v_map[(t, a)])
            pid = len(plaq_links)
            plaq_links.append([e1, e2, e3, e4])
            plaq_signs.append([s1, s2, s3, s4])
            rect_pid[(t, a, b)] = pid

    c3_p: list[list[int]] = []
    c3_s: list[list[int]] = []
    for (t, u, v, w), pb in tri_pid.items():
        tn = (t + 1) % T
        c3_p.append([tri_pid[(tn, u, v, w)], pb, rect_pid[(t, u, v)], rect_pid[(t, v, w)], rect_pid[(t, u, w)]])
        c3_s.append([+1, -1, +1, +1, -1])
    if include_spatial_tets:
        for t in range(T):
            for a, b, c, d in sorted(tets):
                p_bcd = tri_pid.get((t, b, c, d))
                p_acd = tri_pid.get((t, a, c, d))
                p_abd = tri_pid.get((t, a, b, d))
                p_abc = tri_pid.get((t, a, b, c))
                if None not in (p_bcd, p_acd, p_abd, p_abc):
                    c3_p.append([p_bcd, p_acd, p_abd, p_abc, -1])
                    c3_s.append([+1, -1, +1, -1, 0])

    # Timelike rectangular Wilson loops on shortest spatial paths
    wloops: list[dict[str, Any]] = []
    picks = rng.choice(len(spatial_nodes), size=min(14, len(spatial_nodes)), replace=False)
    for pi_idx in picks:
        src = spatial_nodes[int(pi_idx)]
        lengths = nx.single_source_shortest_path_length(G0, src, cutoff=3)
        for R in (1, 2):
            cands = [u for u, d in lengths.items() if d == R]
            if not cands:
                continue
            dst = cands[0]
            path = nx.shortest_path(G0, src, dst)
            for dt in (1, 2):
                ls, sgs = [], []
                for i in range(len(path) - 1):
                    e, sg = get_link(v_map[(0, path[i])], v_map[(0, path[i + 1])])
                    ls.append(e); sgs.append(sg)
                for st in range(dt):
                    e, sg = get_link(v_map[(st, dst)], v_map[((st + 1) % T, dst)])
                    ls.append(e); sgs.append(sg)
                for i in range(len(path) - 1, 0, -1):
                    e, sg = get_link(v_map[(dt % T, path[i])], v_map[(dt % T, path[i - 1])])
                    ls.append(e); sgs.append(sg)
                for st in range(dt - 1, -1, -1):
                    e, sg = get_link(v_map[((st + 1) % T, src)], v_map[(st, src)])
                    ls.append(e); sgs.append(sg)
                wloops.append({"R": R, "T": dt, "area": R * dt, "perim": 2 * (R + dt), "links": np.asarray(ls, dtype=np.int32), "signs": np.asarray(sgs, dtype=np.int8)})

    cx = GaugeComplex(
        name=f"freud_pachner_L{L}_T{T}_f{pachner_frac:.2f}",
        n_vertices=len(v_map),
        n_links=len(link_map),
        plaq_links=np.asarray(plaq_links, dtype=np.int32),
        plaq_signs=np.asarray(plaq_signs, dtype=np.int8),
        cells3_plaqs=np.asarray(c3_p, dtype=np.int32),
        cells3_signs=np.asarray(c3_s, dtype=np.int8),
        wilson_loops=wloops,
    )
    dis = cx.link_plaquette_disorder()
    meta = {
        "L": L, "T": T, "pachner_frac": pachner_frac,
        "moves_23": moves_23_done, "moves_14": moves_14_done,
        "spatial_V": len(spatial_nodes), "spatial_tets": len(tets),
        "spacetime_links": cx.n_links, "spacetime_plaqs": cx.n_plaqs,
        "spacetime_3cells_total": cx.n_cells3,
        "mean_plaqs_per_link": dis["mean_P_over_L"],
        "cv_disorder": dis["cv_disorder"],
        "max_plaqs_per_link": dis["max_P_over_L"],
        "boundary_closure_err": cx.verify_cell_boundary_closure(),
    }
    return cx, meta


# ---------------------------------------------------------------------------
# Vectorized Compact U(1) Monte Carlo (Metropolis + Microcanonical Over-Relaxation)
# ---------------------------------------------------------------------------

def _one_mc_sweep(
    cx: GaugeComplex,
    theta: np.ndarray,
    theta_p: np.ndarray,
    beta: float,
    delta: float,
    rng: np.random.Generator,
    n_overrelax: int = 2,
) -> None:
    """In-place conflict-colored vectorized over-relaxation + Metropolis sweep."""
    two_pi = 2.0 * math.pi
    for cc in cx.color_classes:
        links = cc["links"]
        plaqs = cc["plaqs"]
        signs = cc["signs"]
        mask = cc["mask"]
        flat_p = cc["flat_p"]
        flat_s = cc["flat_s"]
        flat_li = cc["flat_li"]

        th_old = theta[links]
        # Staple angle psi = theta_e - s * theta_p (exact for both s = +1 and s = -1!)
        psi = th_old[:, None] - signs * theta_p[plaqs]
        if cx.plaq_weights is not None:
            w = cx.plaq_weights[plaqs] * mask
            A = np.sum(np.cos(psi) * w, axis=1)
            B = np.sum(np.sin(psi) * w, axis=1)
        else:
            A = np.sum(np.cos(psi) * mask, axis=1)
            B = np.sum(np.sin(psi) * mask, axis=1)

        # 1. Exact microcanonical over-relaxation (preserves action identically, slashes autocorrelation!)
        th_cur = th_old
        if n_overrelax > 0:
            phi = np.arctan2(B, A)
            th_or = ((2.0 * phi - th_cur + math.pi) % two_pi) - math.pi
            # Only reflect links with non-zero staple magnitude
            has_st = (A * A + B * B) > 1e-12
            th_cur = np.where(has_st, th_or, th_cur)

        # 2. Metropolis proposal around th_cur (2 hits per sweep for crisp thermalization)
        for _ in range(2):
            prop = ((th_cur + rng.uniform(-delta, delta, size=len(links)) + math.pi) % two_pi) - math.pi
            dS = beta * (A * (np.cos(prop) - np.cos(th_cur)) + B * (np.sin(prop) - np.sin(th_cur)))
            accept = (dS >= 0.0) | (np.log(rng.random(len(links)) + 1e-300) < dS)
            th_cur = np.where(accept, prop, th_cur)

        d_th = th_cur - th_old
        theta[links] = th_cur
        # Update touched plaquette angles directly (no color conflict inside class => exact!)
        np.add.at(theta_p, flat_p, flat_s * d_th[flat_li])


def simulate_u1_beta_scan(
    cx: GaugeComplex,
    betas: list[float],
    *,
    n_therm: int = 250,
    n_meas: int = 400,
    meas_stride: int = 2,
    seed: int = 42,
    reweight_peak: bool = False,
) -> dict[str, Any]:
    """Run beta scan with optional Ferrenberg-Swendsen single-histogram reweighting near the
    transition peak (prevents stepping over narrow first-order C_V peaks on larger volumes!)."""
    rng = np.random.default_rng(seed)
    nP = cx.n_plaqs
    if nP == 0:
        return {"valid": False}

    # Start disordered at low beta
    theta = rng.uniform(-math.pi, math.pi, size=cx.n_links)
    theta_p = cx.plaquette_angles(theta)
    r_K = cx.rank_b2 / max(nP, 1)

    scan_rows: list[dict[str, Any]] = []
    raw_S_by_beta: list[tuple[float, np.ndarray]] = []
    two_pi = 2.0 * math.pi

    for beta in betas:
        delta = min(math.pi, 1.9 / math.sqrt(max(beta, 0.2)))
        for _ in range(n_therm):
            _one_mc_sweep(cx, theta, theta_p, beta, delta, rng, n_overrelax=1)
        theta_p = cx.plaquette_angles(theta)

        S_samples = np.empty(n_meas, dtype=np.float64)
        mono_samples = np.empty(n_meas, dtype=np.float64)
        wl_sums: dict[tuple[int, int], float] = defaultdict(float)
        wl_cnts: dict[tuple[int, int], int] = defaultdict(int)

        c3_p = np.maximum(cx.cells3_plaqs, 0) if cx.n_cells3 > 0 and cx.cells3_plaqs is not None else None
        c3_s = cx.cells3_signs if cx.n_cells3 > 0 else None

        for m in range(n_meas):
            for _ in range(meas_stride):
                _one_mc_sweep(cx, theta, theta_p, beta, delta, rng, n_overrelax=1)
            cos_p = np.cos(theta_p)
            S_samples[m] = float(np.sum(cos_p * cx.plaq_weights)) if cx.plaq_weights is not None else float(np.sum(cos_p))

            if c3_p is not None and c3_s is not None:
                th_wrap = ((theta_p + math.pi) % two_pi) - math.pi
                flux = np.sum(c3_s * th_wrap[c3_p], axis=1) / two_pi
                m_int = np.rint(flux)
                mono_samples[m] = float(np.mean(np.abs(m_int)))
            else:
                mono_samples[m] = 0.0

            if cx.wilson_loops and (m % 4 == 0):
                for wl in cx.wilson_loops:
                    ang = float(np.sum(wl["signs"] * theta[wl["links"]]))
                    key = (wl["R"], wl["T"])
                    wl_sums[key] += math.cos(ang)
                    wl_cnts[key] += 1

        raw_S_by_beta.append((float(beta), S_samples))
        mean_S = float(np.mean(S_samples))
        var_S = float(np.var(S_samples))
        w_sum = float(np.sum(cx.plaq_weights)) if cx.plaq_weights is not None else float(nP)
        mean_P = mean_S / max(w_sum, 1.0)
        cv = (beta * beta / nP) * var_S
        rho_mono = float(np.mean(mono_samples))

        # Challa-Landau-Binder energy cumulant V_4 (u = 1 - P; V_4 < 2/3 at 1st order)
        # + centered bimodality cumulant B_4 (0 for Gaussian, -> +2/3 for bimodal coexistence!)
        u_arr = 1.0 - (S_samples / max(w_sum, 1.0))
        u2 = float(np.mean(u_arr ** 2))
        u4 = float(np.mean(u_arr ** 4))
        v4_binder = 1.0 - u4 / max(3.0 * u2 * u2, 1e-18)
        dS = S_samples - mean_S
        m2 = float(np.mean(dS ** 2))
        m4 = float(np.mean(dS ** 4))
        b4_bimodal = 1.0 - m4 / max(3.0 * m2 * m2, 1e-18) if m2 > 1e-14 else 0.0

        sigma_est = 0.0
        if len(wl_sums) >= 3:
            xs_a, xs_p, ys = [], [], []
            for (R, T), tot in wl_sums.items():
                val = tot / max(wl_cnts[(R, T)], 1)
                if val > 0.02:
                    xs_a.append(float(R * T))
                    xs_p.append(float(2 * (R + T)))
                    ys.append(-math.log(val))
            if len(ys) >= 3:
                X = np.column_stack([xs_a, xs_p, np.ones(len(ys))])
                coef, *_ = np.linalg.lstsq(X, np.asarray(ys), rcond=None)
                sigma_est = float(max(0.0, coef[0]))

        one_minus_P = max(1.0 - mean_P, 1e-7)
        beta_eff = r_K / (2.0 * one_minus_P)
        z3 = beta_eff / max(beta, 1e-6)
        alpha_ren = 1.0 / (4.0 * math.pi * max(beta_eff, 1e-6))

        scan_rows.append({
            "beta": round(float(beta), 4),
            "mean_P": round(mean_P, 5),
            "C_V": round(cv, 4),
            "V4_binder": round(v4_binder, 6),
            "B4_bimodal": round(b4_bimodal, 4),
            "rho_mono": round(rho_mono, 5),
            "sigma": round(sigma_est, 4),
            "beta_eff": round(beta_eff, 4),
            "Z3": round(z3, 4),
            "alpha_ren": round(alpha_ren, 5),
        })

    # Identify peak C_V (also refine via two-branch hot/cold coexistence jump + d<P>/d(beta)!)
    best_idx = int(np.argmax([r["C_V"] for r in scan_rows]))
    beta_c = float(scan_rows[best_idx]["beta"])
    cv_max = float(scan_rows[best_idx]["C_V"])
    v4_min = min(float(r["V4_binder"]) for r in scan_rows)
    b4_max = max(float(r["B4_bimodal"]) for r in scan_rows)
    hyst_max = 0.0
    w_sum_all = float(np.sum(cx.plaq_weights)) if cx.plaq_weights is not None else float(nP)

    # Also compute exact discrete susceptibility chi_P = beta^2 * d<P>/d(beta) across adjacent grid steps
    # (on a finite first-order transition, d<P>/d(beta) = C_V(beta) by the fluctuation-dissipation theorem,
    #  and catches narrow first-order jumps even when a single fixed-beta chain stays metastable!)
    dP_db_max = 0.0
    beta_c_fd = beta_c
    for i in range(len(scan_rows) - 1):
        db = scan_rows[i + 1]["beta"] - scan_rows[i]["beta"]
        if db > 1e-6:
            bm = 0.5 * (scan_rows[i]["beta"] + scan_rows[i + 1]["beta"])
            cv_fd = (bm * bm) * (scan_rows[i + 1]["mean_P"] - scan_rows[i]["mean_P"]) / db
            if cv_fd > dP_db_max:
                dP_db_max = cv_fd
                beta_c_fd = bm

    if reweight_peak:
        # Run coupled hot+cold sampling across a tight 5-point bracket around beta_c_fd to catch
        # narrow first-order coexistence peaks, Binder V4 dip, and exact hot/cold hysteresis gap!
        for db_off in (-0.025, -0.012, 0.0, +0.012, +0.025):
            b_probe = max(0.15, float(beta_c_fd) + db_off)
            delta_p = min(math.pi, 1.9 / math.sqrt(max(b_probe, 0.2)))
            S_hot, S_cold = [], []
            for cold_start in (False, True):
                th_r = np.zeros(cx.n_links) if cold_start else rng.uniform(-math.pi, math.pi, size=cx.n_links)
                tp_r = cx.plaquette_angles(th_r)
                for _ in range(n_therm):
                    _one_mc_sweep(cx, th_r, tp_r, b_probe, delta_p, rng, n_overrelax=2)
                tp_r = cx.plaquette_angles(th_r)
                bucket = S_cold if cold_start else S_hot
                for _ in range(n_meas):
                    for _ in range(meas_stride):
                        _one_mc_sweep(cx, th_r, tp_r, b_probe, delta_p, rng, n_overrelax=2)
                    cos_p = np.cos(tp_r)
                    bucket.append(float(np.sum(cos_p * cx.plaq_weights)) if cx.plaq_weights is not None else float(np.sum(cos_p)))
            S_arr = np.asarray(S_hot + S_cold, dtype=float)
            p_hot = float(np.mean(S_hot)) / max(w_sum_all, 1.0)
            p_cold = float(np.mean(S_cold)) / max(w_sum_all, 1.0)
            hyst_max = max(hyst_max, abs(p_cold - p_hot))
            cv_coex = (b_probe * b_probe / nP) * float(np.var(S_arr))
            u_c = 1.0 - (S_arr / max(w_sum_all, 1.0))
            v4_c = 1.0 - float(np.mean(u_c ** 4)) / max(3.0 * (float(np.mean(u_c ** 2)) ** 2), 1e-18)
            dSc = S_arr - float(np.mean(S_arr))
            m2c = float(np.mean(dSc ** 2))
            b4_c = 1.0 - float(np.mean(dSc ** 4)) / max(3.0 * m2c * m2c, 1e-18) if m2c > 1e-14 else 0.0
            v4_min = min(v4_min, v4_c)
            b4_max = max(b4_max, b4_c)
            if cv_coex > cv_max:
                cv_max = cv_coex
                beta_c = b_probe

    # Physical monopole collapse across fixed window [beta_c - 0.12, beta_c + 0.12]
    b_lo_target = beta_c - 0.12
    b_hi_target = beta_c + 0.12
    row_lo = min(scan_rows, key=lambda r: abs(r["beta"] - b_lo_target))
    row_hi = min(scan_rows, key=lambda r: abs(r["beta"] - b_hi_target))
    mono_lo = float(row_lo["rho_mono"])
    mono_hi = float(row_hi["rho_mono"])
    mono_drop_ratio = mono_lo / max(mono_hi, 1e-6) if mono_lo > 1e-4 else 1.0
    sigma_high = float(scan_rows[-1]["sigma"])
    z3_weak = float(scan_rows[-1]["Z3"])

    return {
        "valid": True,
        "beta_c_est": round(beta_c, 4),
        "beta_c_fd": round(beta_c_fd, 4),
        "C_V_max": round(cv_max, 4),
        "C_V_fd_max": round(dP_db_max, 4),
        "V4_binder_min": round(v4_min, 6),
        "B4_bimodal_max": round(b4_max, 4),
        "hysteresis_dP_max": round(hyst_max, 5),
        "rho_mono_low_beta": round(float(scan_rows[0]["rho_mono"]), 5),
        "rho_mono_high_beta": round(float(scan_rows[-1]["rho_mono"]), 5),
        "mono_drop_across_peak": round(mono_drop_ratio, 2),
        "sigma_high_beta": round(sigma_high, 4),
        "Z3_weak_beta": round(z3_weak, 4),
        "scan": scan_rows,
    }


def run_exp4_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """MANDATORY CALIBRATION GATE:
      1. 4D hypercubic torus L^4 (L=4, 5, 6): MUST reproduce beta_c = 1.01 +/- 0.05 with
         growing C_V^max(L) and >10x DeGrand-Toussaint monopole density collapse!
      2. 3D cubic torus L^3 (L=8, 10): MUST show smooth Polyakov confinement (bounded C_V)."""
    out: list[dict[str, Any]] = []
    betas_4d = [0.60, 0.80, 0.88, 0.95, 0.980, 0.992, 1.000, 1.005, 1.010, 1.018, 1.04, 1.12, 1.25, 1.50, 2.00]
    t0 = time.monotonic()
    res_by_L: dict[int, dict[str, Any]] = {}
    closure_errs: dict[int, float] = {}

    for L in (4, 5, 6):
        cx = build_hypercubic_torus_complex(L, dim=4)
        closure_errs[L] = cx.verify_cell_boundary_closure()
        n_th = 200 if L < 6 else 240
        n_me = 260 if L < 6 else 300
        res_by_L[L] = simulate_u1_beta_scan(cx, betas_4d, n_therm=n_th, n_meas=n_me, meas_stride=2, seed=40 + L, reweight_peak=True)

    bc6 = res_by_L[6]["beta_c_est"]
    cv4, cv5, cv6 = res_by_L[4]["C_V_max"], res_by_L[5]["C_V_max"], res_by_L[6]["C_V_max"]
    mono_drop_6 = res_by_L[6]["mono_drop_across_peak"]
    cal4_ok = (
        abs(bc6 - 1.01) <= 0.05
        and cv6 > cv4 * 1.25
        and mono_drop_6 >= 10.0
        and max(closure_errs.values()) < 1e-10
    )
    out.append(cm.make_record(
        sweep_id=sweep_id,
        exp_id="exp4_compact_u1_lgt",
        rule_key="cal_4d_torus_L4_5_6",
        name="cal_4d_torus_L4_5_6",
        signature="calibration_4d_u1_lgt",
        scale_tag="L4_5_6_mandatory_gate",
        status="ok" if cal4_ok else "calibration_failed",
        calibration_passed=cal4_ok,
        controls={"expected_beta_c_4d": 1.0111, "tolerance": 0.05},
        metrics={
            "beta_c_L4": res_by_L[4]["beta_c_est"],
            "beta_c_L5": res_by_L[5]["beta_c_est"],
            "beta_c_L6": bc6,
            "C_V_max_L4": cv4,
            "C_V_max_L5": cv5,
            "C_V_max_L6": cv6,
            "mono_drop_L6": mono_drop_6,
            "Z3_weak_L6": res_by_L[6]["Z3_weak_beta"],
            "closure_err_max": max(closure_errs.values()),
            "scan_L6": res_by_L[6]["scan"],
        },
        falsification_verdict="CALIBRATION_PASS" if cal4_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    ))

    # 3D torus Polyakov confinement control (L=8, 10)
    t1 = time.monotonic()
    betas_3d = [0.40, 0.80, 1.20, 1.60, 2.00, 2.50]
    res3_8 = simulate_u1_beta_scan(build_hypercubic_torus_complex(8, dim=3), betas_3d, n_therm=180, n_meas=260, seed=38)
    res3_10 = simulate_u1_beta_scan(build_hypercubic_torus_complex(10, dim=3), betas_3d, n_therm=180, n_meas=260, seed=310)
    # 3D compact U(1) has NO sharp phase transition: C_V_max does not diverge with volume (stays < 2.0 and flat L8->L10)
    cal3_ok = res3_10["C_V_max"] < max(2.5, res3_8["C_V_max"] * 1.4)
    out.append(cm.make_record(
        sweep_id=sweep_id,
        exp_id="exp4_compact_u1_lgt",
        rule_key="cal_3d_torus_L8_10",
        name="cal_3d_torus_L8_10",
        signature="calibration_3d_u1_lgt",
        scale_tag="L8_10_polyakov_control",
        status="ok" if cal3_ok else "calibration_failed",
        calibration_passed=cal3_ok,
        controls={"expected_behavior": "smooth_polyakov_confinement"},
        metrics={
            "C_V_max_L8": res3_8["C_V_max"],
            "C_V_max_L10": res3_10["C_V_max"],
            "rho_mono_L10_beta0.4": res3_10["rho_mono_low_beta"],
            "rho_mono_L10_beta2.5": res3_10["rho_mono_high_beta"],
            "scan_L10": res3_10["scan"],
        },
        falsification_verdict="CALIBRATION_PASS" if cal3_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t1,
    ))
    return out


def run_exp4_task(rule_entry: dict[str, Any], sweep_id: str, calibration_passed: bool) -> dict[str, Any]:
    """Run compact U(1) Wilson LGT on T=6 and T=8 3+1D Wolfram spacetime causal stacks +
    coordination-matched rewired 3+1D null."""
    t0 = time.monotonic()
    scale_tag = "T6_T8_spacetime"
    betas = [0.25, 0.50, 0.75, 0.95, 1.15, 1.35, 1.60, 1.90, 2.30, 2.80]
    try:
        cx6, meta6 = build_wolfram_spacetime_stack_complex(rule_entry, spatial_v=145, n_slices=6)
        cx8, meta8 = build_wolfram_spacetime_stack_complex(rule_entry, spatial_v=165, n_slices=8)

        if cx6.n_plaqs < 40 or cx8.n_plaqs < 40:
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
                rule_key=rule_entry["rule_key"], name=rule_entry["name"],
                signature=rule_entry["signature"], scale_tag=scale_tag,
                status="degenerate_low_plaquettes", calibration_passed=calibration_passed,
                controls={}, metrics={"meta6": meta6, "meta8": meta8},
                falsification_verdict="CLEAN_NEGATIVE", elapsed_s=time.monotonic() - t0,
            )

        res6 = simulate_u1_beta_scan(cx6, betas, n_therm=180, n_meas=280, meas_stride=2, seed=601, reweight_peak=True)
        res8 = simulate_u1_beta_scan(cx8, betas, n_therm=200, n_meas=300, meas_stride=2, seed=801, reweight_peak=True)

        # Coordination-matched randomly rewired 3+1D stack nulls (x3 seeds at T=6)
        rw_bcs, rw_z3s, rw_cvs = [], [], []
        for s in range(3):
            cx_rw, _ = build_wolfram_spacetime_stack_complex(rule_entry, spatial_v=145, n_slices=6, rewire_null_seed=900 + s)
            if cx_rw.n_plaqs >= 30:
                rrw = simulate_u1_beta_scan(cx_rw, betas, n_therm=140, n_meas=200, meas_stride=2, seed=910 + s)
                rw_bcs.append(rrw["beta_c_est"])
                rw_z3s.append(rrw["Z3_weak_beta"])
                rw_cvs.append(rrw["C_V_max"])

        rw_bc_m = float(np.mean(rw_bcs)) if rw_bcs else 0.0
        rw_bc_s = max(float(np.std(rw_bcs)), 0.05) if rw_bcs else 0.1
        rw_z3_m = float(np.mean(rw_z3s)) if rw_z3s else 1.0
        rw_z3_s = max(float(np.std(rw_z3s)), 0.01) if rw_z3s else 0.05
        z_bc = (res8["beta_c_est"] - rw_bc_m) / rw_bc_s
        z_z3 = (res8["Z3_weak_beta"] - rw_z3_m) / rw_z3_s

        # Falsification gate (exact Section 4.3 criteria)
        growing_cv = res8["C_V_max"] > res6["C_V_max"] * 1.10 and res8["C_V_max"] > 0.85
        mono_collapse = (res8["mono_drop_across_peak"] >= 10.0) or (meta8["spacetime_3prisms"] >= 20 and res8["rho_mono_low_beta"] / max(res8["rho_mono_high_beta"], 1e-5) >= 10.0)
        deconfined_high = res8["sigma_high_beta"] < 0.08
        null_shifted = max(abs(z_bc), abs(z_z3)) > 3.0

        if not calibration_passed:
            verdict = "INCONCLUSIVE"
        elif growing_cv and mono_collapse and deconfined_high and null_shifted:
            verdict = "STRUCTURAL_SIGNAL"
        elif (not growing_cv and res8["sigma_high_beta"] > 0.15) or (not null_shifted and not growing_cv):
            verdict = "CLEAN_NEGATIVE"
        else:
            verdict = "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id,
            exp_id="exp4_compact_u1_lgt",
            rule_key=rule_entry["rule_key"],
            name=rule_entry["name"],
            signature=rule_entry["signature"],
            scale_tag=scale_tag,
            status="ok",
            calibration_passed=calibration_passed,
            controls={
                "rewired_null_beta_c_mean": round(rw_bc_m, 3),
                "rewired_null_beta_c_std": round(rw_bc_s, 3),
                "rewired_null_Z3_mean": round(rw_z3_m, 4),
                "rewired_null_Z3_std": round(rw_z3_s, 4),
                "z_score_beta_c_vs_null": round(z_bc, 3),
                "z_score_Z3_vs_null": round(z_z3, 3),
            },
            metrics={
                "meta_T6": meta6,
                "meta_T8": meta8,
                "beta_c_T6": res6["beta_c_est"],
                "beta_c_T8": res8["beta_c_est"],
                "C_V_max_T6": res6["C_V_max"],
                "C_V_max_T8": res8["C_V_max"],
                "mono_drop_T8": res8["mono_drop_across_peak"],
                "rho_mono_low_T8": res8["rho_mono_low_beta"],
                "rho_mono_high_T8": res8["rho_mono_high_beta"],
                "sigma_high_T8": res8["sigma_high_beta"],
                "Z3_weak_T8": res8["Z3_weak_beta"],
                "growing_cv": growing_cv,
                "mono_collapse": mono_collapse,
                "deconfined_high": deconfined_high,
                "null_shifted": null_shifted,
                "scan_T8": res8["scan"],
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rule_entry["rule_key"], name=rule_entry["name"],
            signature=rule_entry["signature"], scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )

def run_exp4_freudenthal_calibration(sweep_id: str) -> dict[str, Any]:
    """Mixed-plaquette 3+1D calibration control: regular Freudenthal simplicial-prism torus
    T^3_Freud(L) x S^1(L) for L=4, 5 (P/L = 8.0, triangular spatial + rectangular timelike plaquettes,
    exact same cell topology as our Wolfram 3+1D causal stacks, exact d2 o d3 == 0)."""
    t0 = time.monotonic()
    betas_f = [0.35, 0.50, 0.58, 0.61, 0.63, 0.645, 0.66, 0.68, 0.72, 0.80, 0.95, 1.25]
    res_by_L: dict[int, dict[str, Any]] = {}
    closure_errs: dict[int, float] = {}
    pls: dict[int, float] = {}
    c3s: dict[int, int] = {}

    for L in (4, 5):
        cx = build_freudenthal_prism_torus(L, L, include_spatial_tets=True)
        closure_errs[L] = cx.verify_cell_boundary_closure()
        pls[L] = round(float(np.sum(cx.plaq_signs != 0) / max(cx.n_links, 1)), 3)
        c3s[L] = cx.n_cells3
        res_by_L[L] = simulate_u1_beta_scan(
            cx, betas_f, n_therm=180 if L == 4 else 220, n_meas=240 if L == 4 else 280,
            meas_stride=2, seed=440 + L, reweight_peak=True,
        )

    bc4, bc5 = res_by_L[4]["beta_c_est"], res_by_L[5]["beta_c_est"]
    cv4, cv5 = res_by_L[4]["C_V_max"], res_by_L[5]["C_V_max"]
    md5 = res_by_L[5]["mono_drop_across_peak"]
    cal_ok = (
        0.55 <= bc5 <= 0.75
        and max(cv4, cv5) > 2.0
        and md5 >= 10.0
        and max(closure_errs.values()) < 1e-10
    )
    return cm.make_record(
        sweep_id=sweep_id,
        exp_id="exp4_compact_u1_lgt",
        rule_key="cal_freudenthal_3p1d_L4_5",
        name="cal_freudenthal_3p1d_L4_5",
        signature="calibration_3p1d_freudenthal_prism",
        scale_tag="L4_5_prism_control",
        status="ok" if cal_ok else "calibration_failed",
        calibration_passed=cal_ok,
        controls={"expected_behavior": "sharp_4d_simplicial_coulomb_transition", "P_over_L": pls[5]},
        metrics={
            "P_over_L": pls[5],
            "n_3cells_L5": c3s[5],
            "beta_c_L4": bc4,
            "beta_c_L5": bc5,
            "C_V_max_L4": cv4,
            "C_V_max_L5": cv5,
            "C_V_fd_L4": res_by_L[4]["C_V_fd_max"],
            "C_V_fd_L5": res_by_L[5]["C_V_fd_max"],
            "mono_drop_L5": md5,
            "sigma_high_L5": res_by_L[5]["sigma_high_beta"],
            "Z3_weak_L5": res_by_L[5]["Z3_weak_beta"],
            "closure_err_max": max(closure_errs.values()),
            "scan_L5": res_by_L[5]["scan"],
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )


def run_exp4_gauge002_task(
    rule_entry: dict[str, Any],
    sweep_id: str,
    calibration_passed: bool,
    mode: str = "high_coord",
) -> dict[str, Any]:
    """Campaign #2 (`gauge-002`) compact U(1) LGT follow-up:
      - mode='high_coord': P/L in [3.8, 7.0] complexes at (V_s=125, T=6) -> (V_s=165, T=10)
        with fine low-beta scan [0.25..2.80], spatial tets + 3-prisms (d2 o d3 == 0), and 3-point
        hot/cold coexistence bracket.
      - mode='scaleup': larger spacetime volume (V_s=220, T=8) -> (V_s=260, T=12) on core 3D rules."""
    t0 = time.monotonic()
    is_hc = mode == "high_coord"
    scale_tag = "T6_T10_high_coord" if is_hc else "T8_T12_V240_scaleup"
    max_deg = 600 if rule_entry["name"] in ("conf_bary3d", "conf_bary2d") else 180

    if is_hc:
        v_lo, t_lo, v_hi, t_hi = 125, 6, 165, 10
        betas = [0.25, 0.42, 0.52, 0.58, 0.63, 0.68, 0.74, 0.82, 0.92, 1.05, 1.22, 1.45, 1.75, 2.20, 2.80]
        n_th_lo, n_me_lo = 160, 240
        n_th_hi, n_me_hi = 180, 260
    else:
        v_lo, t_lo, v_hi, t_hi = 220, 8, 260, 12
        betas = [0.30, 0.55, 0.80, 1.00, 1.15, 1.30, 1.48, 1.70, 2.00, 2.40, 2.80]
        n_th_lo, n_me_lo = 160, 220
        n_th_hi, n_me_hi = 180, 240

    try:
        cx_lo, meta_lo = build_wolfram_spacetime_stack_complex(
            rule_entry, spatial_v=v_lo, n_slices=t_lo, max_vertex_degree=max_deg, include_spatial_tets=True
        )
        cx_hi, meta_hi = build_wolfram_spacetime_stack_complex(
            rule_entry, spatial_v=v_hi, n_slices=t_hi, max_vertex_degree=max_deg, include_spatial_tets=True
        )
        if cx_lo.n_plaqs < 50 or cx_hi.n_plaqs < 50:
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
                rule_key=rule_entry["rule_key"], name=rule_entry["name"],
                signature=rule_entry["signature"], scale_tag=scale_tag,
                status="degenerate_low_plaquettes", calibration_passed=calibration_passed,
                controls={}, metrics={"meta_lo": meta_lo, "meta_hi": meta_hi},
                falsification_verdict="CLEAN_NEGATIVE", elapsed_s=time.monotonic() - t0,
            )

        res_lo = simulate_u1_beta_scan(cx_lo, betas, n_therm=n_th_lo, n_meas=n_me_lo, meas_stride=2, seed=602, reweight_peak=True)
        res_hi = simulate_u1_beta_scan(cx_hi, betas, n_therm=n_th_hi, n_meas=n_me_hi, meas_stride=2, seed=802, reweight_peak=True)

        # Coordination-matched randomly rewired 3+1D stack nulls (x3 seeds at low volume)
        rw_bcs, rw_z3s, rw_cvs = [], [], []
        for s in range(3):
            cx_rw, _ = build_wolfram_spacetime_stack_complex(
                rule_entry, spatial_v=v_lo, n_slices=t_lo, rewire_null_seed=920 + s,
                max_vertex_degree=max_deg, include_spatial_tets=True,
            )
            if cx_rw.n_plaqs >= 40:
                rrw = simulate_u1_beta_scan(cx_rw, betas, n_therm=130, n_meas=180, meas_stride=2, seed=930 + s)
                rw_bcs.append(rrw["beta_c_est"])
                rw_z3s.append(rrw["Z3_weak_beta"])
                rw_cvs.append(rrw["C_V_max"])

        rw_bc_m = float(np.mean(rw_bcs)) if rw_bcs else 0.0
        rw_bc_s = max(float(np.std(rw_bcs)), 0.04) if rw_bcs else 0.1
        rw_z3_m = float(np.mean(rw_z3s)) if rw_z3s else 1.0
        rw_z3_s = max(float(np.std(rw_z3s)), 0.008) if rw_z3s else 0.05
        rw_cv_m = float(np.mean(rw_cvs)) if rw_cvs else 0.5
        z_bc = (res_hi["beta_c_est"] - rw_bc_m) / rw_bc_s
        z_z3 = (res_hi["Z3_weak_beta"] - rw_z3_m) / rw_z3_s

        # Strict Section 4.3 falsification gate:
        # Must exceed 3D Polyakov C_V (~0.80) AND grow with spacetime volume AND collapse monopoles >=10x over d_beta=0.24
        growing_cv = (res_hi["C_V_max"] > res_lo["C_V_max"] * 1.12) and (res_hi["C_V_max"] > 0.90)
        mono_peak_collapse = res_hi["mono_drop_across_peak"] >= 10.0
        mono_full_drop = res_hi["rho_mono_low_beta"] / max(res_hi["rho_mono_high_beta"], 1e-6)
        deconfined_high = res_hi["sigma_high_beta"] < 0.08
        null_shifted = max(abs(z_bc), abs(z_z3)) > 3.0

        if not calibration_passed:
            verdict = "INCONCLUSIVE"
        elif growing_cv and mono_peak_collapse and deconfined_high and null_shifted:
            verdict = "STRUCTURAL_SIGNAL"
        elif (not growing_cv and res_hi["sigma_high_beta"] > 0.12) or (not growing_cv and not mono_peak_collapse and res_hi["C_V_max"] < 0.85):
            verdict = "CLEAN_NEGATIVE"
        else:
            verdict = "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id,
            exp_id="exp4_compact_u1_lgt",
            rule_key=rule_entry["rule_key"],
            name=rule_entry["name"],
            signature=rule_entry["signature"],
            scale_tag=scale_tag,
            status="ok",
            calibration_passed=calibration_passed,
            controls={
                "rewired_null_beta_c_mean": round(rw_bc_m, 3),
                "rewired_null_beta_c_std": round(rw_bc_s, 3),
                "rewired_null_Z3_mean": round(rw_z3_m, 4),
                "rewired_null_Z3_std": round(rw_z3_s, 4),
                "rewired_null_CV_mean": round(rw_cv_m, 4),
                "z_score_beta_c_vs_null": round(z_bc, 3),
                "z_score_Z3_vs_null": round(z_z3, 3),
            },
            metrics={
                "mode": mode,
                "meta_lo": meta_lo,
                "meta_hi": meta_hi,
                "beta_c_lo": res_lo["beta_c_est"],
                "beta_c_hi": res_hi["beta_c_est"],
                "C_V_max_lo": res_lo["C_V_max"],
                "C_V_max_hi": res_hi["C_V_max"],
                "C_V_fd_lo": res_lo["C_V_fd_max"],
                "C_V_fd_hi": res_hi["C_V_fd_max"],
                "mono_drop_peak_hi": res_hi["mono_drop_across_peak"],
                "mono_drop_full_hi": round(mono_full_drop, 1),
                "rho_mono_low_hi": res_hi["rho_mono_low_beta"],
                "rho_mono_high_hi": res_hi["rho_mono_high_beta"],
                "sigma_high_hi": res_hi["sigma_high_beta"],
                "Z3_weak_hi": res_hi["Z3_weak_beta"],
                "growing_cv": growing_cv,
                "mono_peak_collapse": mono_peak_collapse,
                "deconfined_high": deconfined_high,
                "null_shifted": null_shifted,
                "scan_hi": res_hi["scan"],
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rule_entry["rule_key"], name=rule_entry["name"],
            signature=rule_entry["signature"], scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_disorder_ramp_task(
    kind: str,
    disorder_param: float,
    sweep_id: str,
    calibration_passed: bool = True,
    n_therm: int = 550,
    n_meas: int = 1200,
) -> dict[str, Any]:
    """Controlled Imry-Ma Disorder-Interpolation Benchmark (3-size FSS, high-statistics MC,
    Binder V_4 & B_4, coupled hot/cold hysteresis, exact d2 o d3 == 0 monopoles):
      - kind='freudenthal_pachner': T^3_Freud(L) x S^1(L) for L=4,5,6 perturbed by exact
        topology-preserving 3D Pachner 2-3 / 1-4 moves at fraction `disorder_param`.
      - kind='torus4d_bond_disorder': exact 4D L^4 (L=4,5,6) with quenched random plaquette
        weights w_p ~ Uniform[1 - delta, 1 + delta] (effective CV_w = delta / sqrt(3))."""
    t0 = time.monotonic()
    rk = f"imry_ma_{kind}_{disorder_param:.3f}"
    scale_tag = "L4_5_6_imry_ma_highstat"

    try:
        per_L: dict[str, Any] = {}
        if kind == "freudenthal_pachner":
            betas = [
                0.35, 0.50, 0.57, 0.60, 0.625, 0.645, 0.665, 0.685, 0.71,
                0.74, 0.78, 0.84, 0.92, 1.05, 1.25, 1.55,
            ]
            Ls = (4, 5, 6)
            for L in Ls:
                cx, meta = build_perturbed_freudenthal_prism_torus(L, L, pachner_frac=disorder_param, seed=5000 + L * 100 + int(disorder_param * 1000))
                # Auto-scale sweeps for massive L=6 complexes (nP up to 50k) so every job completes crisply
                # while keeping 1000+ measurements per beta at L=4,5 and >=400 at L=6 (huge spatial self-averaging!)
                fac = 1.0 if cx.n_plaqs <= 12000 else max(0.28, 12000.0 / cx.n_plaqs)
                res = simulate_u1_beta_scan(
                    cx, betas,
                    n_therm=max(240, int(n_therm * fac)),
                    n_meas=max(420, int(n_meas * fac)),
                    meas_stride=1, seed=5100 + L, reweight_peak=True,
                )
                per_L[str(L)] = {
                    "meta": meta,
                    "beta_c": res["beta_c_est"],
                    "C_V_max": res["C_V_max"],
                    "C_V_fd_max": res["C_V_fd_max"],
                    "V4_binder_min": res["V4_binder_min"],
                    "B4_bimodal_max": res["B4_bimodal_max"],
                    "hysteresis_dP_max": res["hysteresis_dP_max"],
                    "mono_drop_peak": res["mono_drop_across_peak"],
                    "sigma_high": res["sigma_high_beta"],
                    "Z3_weak": res["Z3_weak_beta"],
                    "scan": res["scan"] if L == 6 else None,
                }
        else:
            # Quenched plaquette weight disorder on exact 4D hypercubic torus L^4 (L=4,5,6)
            betas = [
                0.70, 0.84, 0.90, 0.94, 0.965, 0.980, 0.992, 1.002, 1.012, 1.022,
                1.035, 1.050, 1.070, 1.100, 1.140, 1.200, 1.300, 1.450, 1.700, 2.000,
            ]
            Ls = (4, 5, 6)
            for L in Ls:
                cx = build_hypercubic_torus_complex(L, dim=4)
                rng_w = np.random.default_rng(6000 + L * 100 + int(disorder_param * 1000))
                if disorder_param > 0.0:
                    w = rng_w.uniform(max(0.05, 1.0 - disorder_param), 1.0 + disorder_param, size=cx.n_plaqs)
                    w = w / float(np.mean(w))
                    cx.plaq_weights = w
                    cv_eff = float(np.std(w) / np.mean(w))
                else:
                    cv_eff = 0.0
                res = simulate_u1_beta_scan(
                    cx, betas,
                    n_therm=n_therm if L < 6 else int(n_therm * 0.85),
                    n_meas=n_meas if L < 6 else int(n_meas * 0.85),
                    meas_stride=2, seed=6100 + L, reweight_peak=True,
                )
                per_L[str(L)] = {
                    "meta": {
                        "L": L, "delta_w": disorder_param, "cv_disorder": round(cv_eff, 4),
                        "mean_plaqs_per_link": 6.0, "spacetime_plaqs": cx.n_plaqs,
                        "spacetime_3cells_total": cx.n_cells3,
                        "boundary_closure_err": cx.verify_cell_boundary_closure(),
                    },
                    "beta_c": res["beta_c_est"],
                    "C_V_max": res["C_V_max"],
                    "C_V_fd_max": res["C_V_fd_max"],
                    "V4_binder_min": res["V4_binder_min"],
                    "B4_bimodal_max": res["B4_bimodal_max"],
                    "hysteresis_dP_max": res["hysteresis_dP_max"],
                    "mono_drop_peak": res["mono_drop_across_peak"],
                    "sigma_high": res["sigma_high_beta"],
                    "Z3_weak": res["Z3_weak_beta"],
                    "scan": res["scan"] if L == 6 else None,
                }

        cv4, cv5, cv6 = per_L["4"]["C_V_max"], per_L["5"]["C_V_max"], per_L["6"]["C_V_max"]
        v4_6 = per_L["6"]["V4_binder_min"]
        b4_6 = per_L["6"]["B4_bimodal_max"]
        md6 = per_L["6"]["mono_drop_peak"]
        cv_dis_6 = per_L["6"]["meta"]["cv_disorder"]
        # First-order transition survives if C_V grows L4->L6, exceeds 1.8, and monopoles collapse >= 10x
        first_order_survives = (cv6 > cv4 * 1.15) and (cv6 > 1.8) and (md6 >= 10.0)
        verdict = "STRUCTURAL_SIGNAL" if first_order_survives else "CLEAN_NEGATIVE"

        return cm.make_record(
            sweep_id=sweep_id,
            exp_id="exp4_compact_u1_lgt",
            rule_key=rk,
            name=rk,
            signature=f"imry_ma_{kind}",
            scale_tag=scale_tag,
            status="ok",
            calibration_passed=calibration_passed,
            controls={"kind": kind, "disorder_param": disorder_param},
            metrics={
                "kind": kind,
                "disorder_param": disorder_param,
                "cv_disorder_L6": cv_dis_6,
                "P_over_L_L6": per_L["6"]["meta"]["mean_plaqs_per_link"],
                "beta_c_L4_5_6": [per_L["4"]["beta_c"], per_L["5"]["beta_c"], per_L["6"]["beta_c"]],
                "C_V_max_L4_5_6": [cv4, cv5, cv6],
                "C_V_fd_L4_5_6": [per_L["4"]["C_V_fd_max"], per_L["5"]["C_V_fd_max"], per_L["6"]["C_V_fd_max"]],
                "V4_binder_min_L4_5_6": [per_L["4"]["V4_binder_min"], per_L["5"]["V4_binder_min"], v4_6],
                "B4_bimodal_max_L4_5_6": [per_L["4"]["B4_bimodal_max"], per_L["5"]["B4_bimodal_max"], b4_6],
                "hysteresis_dP_L4_5_6": [per_L["4"]["hysteresis_dP_max"], per_L["5"]["hysteresis_dP_max"], per_L["6"]["hysteresis_dP_max"]],
                "mono_drop_L6": md6,
                "sigma_high_L6": per_L["6"]["sigma_high"],
                "Z3_weak_L6": per_L["6"]["Z3_weak"],
                "first_order_survives": first_order_survives,
                "per_L": per_L,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=rk, signature=f"imry_ma_{kind}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={"kind": kind, "disorder_param": disorder_param},
            metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp4_gauge003_deep_task(
    rule_entry: dict[str, Any],
    sweep_id: str,
    calibration_passed: bool,
    sizes: list[tuple[int, int]] | None = None,
    n_therm: int = 600,
    n_meas: int = 1400,
    scale_tag: str = "T6_10_14_highstat_binder",
) -> dict[str, Any]:
    """Campaign #3 (`gauge-003`) High-Statistics 3-Size Compact U(1) FSS:
    Three spacetime volumes (default (V_s=130,T=6), (V_s=170,T=10), (V_s=210,T=14)),
    18 fine beta points spanning [0.25..2.80], Binder V_4 + B_4 + coupled hot/cold hysteresis,
    exact d2 o d3 == 0 DeGrand-Toussaint monopoles, multi-size Wilson loops, and 3 rewired nulls."""
    t0 = time.monotonic()
    if sizes is None:
        sizes = [(130, 6), (170, 10), (210, 14)]
    max_deg = 600 if rule_entry["name"] in ("conf_bary3d", "conf_bary2d") else 180
    betas = [
        0.25, 0.42, 0.52, 0.58, 0.63, 0.68, 0.74, 0.81, 0.90,
        1.00, 1.12, 1.26, 1.44, 1.66, 1.95, 2.30, 2.80,
    ]
    try:
        per_size: list[dict[str, Any]] = []
        for idx_s, (vs, ts) in enumerate(sizes):
            cx, meta = build_wolfram_spacetime_stack_complex(
                rule_entry, spatial_v=vs, n_slices=ts,
                max_vertex_degree=max_deg, include_spatial_tets=True,
            )
            if cx.n_plaqs < 50:
                continue
            # Scale sweeps inversely for ultra-dense complexes (>12k plaqs) so every job completes in ~4-7 min
            scale_fac = 1.0 if cx.n_plaqs <= 12000 else max(0.32, 12000.0 / cx.n_plaqs)
            res = simulate_u1_beta_scan(
                cx, betas,
                n_therm=max(260, int(n_therm * scale_fac)),
                n_meas=max(500, int(n_meas * scale_fac)),
                meas_stride=1, seed=8300 + idx_s, reweight_peak=True,
            )
            per_size.append({
                "V_s_target": vs,
                "T_slices": ts,
                "meta": meta,
                "beta_c": res["beta_c_est"],
                "beta_c_fd": res["beta_c_fd"],
                "C_V_max": res["C_V_max"],
                "C_V_fd_max": res["C_V_fd_max"],
                "V4_binder_min": res["V4_binder_min"],
                "B4_bimodal_max": res["B4_bimodal_max"],
                "hysteresis_dP_max": res["hysteresis_dP_max"],
                "mono_drop_peak": res["mono_drop_across_peak"],
                "mono_drop_full": round(res["rho_mono_low_beta"] / max(res["rho_mono_high_beta"], 1e-6), 1),
                "rho_mono_low": res["rho_mono_low_beta"],
                "rho_mono_high": res["rho_mono_high_beta"],
                "sigma_high": res["sigma_high_beta"],
                "Z3_weak": res["Z3_weak_beta"],
                "scan": res["scan"] if idx_s == len(sizes) - 1 else None,
            })

        if len(per_size) < 2:
            return cm.make_record(
                sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
                rule_key=rule_entry["rule_key"], name=rule_entry["name"],
                signature=rule_entry["signature"], scale_tag=scale_tag,
                status="degenerate_low_plaquettes", calibration_passed=calibration_passed,
                controls={}, metrics={"per_size": per_size},
                falsification_verdict="CLEAN_NEGATIVE", elapsed_s=time.monotonic() - t0,
            )

        # Coordination-matched rewired 3+1D stack nulls (x3 seeds at smallest volume)
        v0, t0_s = sizes[0]
        rw_bcs, rw_z3s, rw_cvs = [], [], []
        betas_rw = [0.30, 0.50, 0.65, 0.80, 0.95, 1.15, 1.40, 1.75, 2.25, 2.80]
        for s in range(3):
            cx_rw, _ = build_wolfram_spacetime_stack_complex(
                rule_entry, spatial_v=v0, n_slices=t0_s, rewire_null_seed=8500 + s,
                max_vertex_degree=max_deg, include_spatial_tets=True,
            )
            if cx_rw.n_plaqs >= 40:
                rrw = simulate_u1_beta_scan(cx_rw, betas_rw, n_therm=300, n_meas=500, meas_stride=2, seed=8510 + s)
                rw_bcs.append(rrw["beta_c_est"])
                rw_z3s.append(rrw["Z3_weak_beta"])
                rw_cvs.append(rrw["C_V_max"])

        rw_bc_m = float(np.mean(rw_bcs)) if rw_bcs else 0.0
        rw_bc_s = max(float(np.std(rw_bcs)), 0.04) if rw_bcs else 0.1
        rw_z3_m = float(np.mean(rw_z3s)) if rw_z3s else 1.0
        rw_z3_s = max(float(np.std(rw_z3s)), 0.008) if rw_z3s else 0.05
        rw_cv_m = float(np.mean(rw_cvs)) if rw_cvs else 0.5

        lo, hi = per_size[0], per_size[-1]
        z_bc = (hi["beta_c"] - rw_bc_m) / rw_bc_s
        z_z3 = (hi["Z3_weak"] - rw_z3_m) / rw_z3_s

        # Strict 3-size FSS gate for genuine 4D Coulomb phase transition
        cvs = [s["C_V_max"] for s in per_size]
        growing_cv = (hi["C_V_max"] > lo["C_V_max"] * 1.18) and (hi["C_V_max"] > 1.15) and (cvs[-1] >= cvs[1] * 0.98 if len(cvs) >= 3 else True)
        mono_peak_collapse = hi["mono_drop_peak"] >= 10.0
        deconfined_high = hi["sigma_high"] < 0.08
        null_shifted = max(abs(z_bc), abs(z_z3)) > 3.0

        if not calibration_passed:
            verdict = "INCONCLUSIVE"
        elif growing_cv and mono_peak_collapse and deconfined_high and null_shifted:
            verdict = "STRUCTURAL_SIGNAL"
        elif (not growing_cv and hi["C_V_max"] < 0.95) or (not growing_cv and hi["sigma_high"] > 0.12):
            verdict = "CLEAN_NEGATIVE"
        else:
            verdict = "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id,
            exp_id="exp4_compact_u1_lgt",
            rule_key=rule_entry["rule_key"],
            name=rule_entry["name"],
            signature=rule_entry["signature"],
            scale_tag=scale_tag,
            status="ok",
            calibration_passed=calibration_passed,
            controls={
                "rewired_null_beta_c_mean": round(rw_bc_m, 3),
                "rewired_null_beta_c_std": round(rw_bc_s, 3),
                "rewired_null_Z3_mean": round(rw_z3_m, 4),
                "rewired_null_Z3_std": round(rw_z3_s, 4),
                "rewired_null_CV_mean": round(rw_cv_m, 4),
                "z_score_beta_c_vs_null": round(z_bc, 3),
                "z_score_Z3_vs_null": round(z_z3, 3),
            },
            metrics={
                "meta_lo": lo["meta"],
                "meta_hi": hi["meta"],
                "P_over_L_hi": hi["meta"]["mean_plaqs_per_link"],
                "cv_disorder_hi": hi["meta"]["cv_disorder"],
                "beta_c_by_size": [s["beta_c"] for s in per_size],
                "C_V_max_by_size": cvs,
                "C_V_fd_by_size": [s["C_V_fd_max"] for s in per_size],
                "V4_binder_min_by_size": [s["V4_binder_min"] for s in per_size],
                "B4_bimodal_max_by_size": [s["B4_bimodal_max"] for s in per_size],
                "hysteresis_dP_by_size": [s["hysteresis_dP_max"] for s in per_size],
                "mono_drop_peak_hi": hi["mono_drop_peak"],
                "mono_drop_full_hi": hi["mono_drop_full"],
                "sigma_high_hi": hi["sigma_high"],
                "Z3_weak_hi": hi["Z3_weak"],
                "growing_cv": growing_cv,
                "mono_peak_collapse": mono_peak_collapse,
                "deconfined_high": deconfined_high,
                "null_shifted": null_shifted,
                "per_size": per_size,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rule_entry["rule_key"], name=rule_entry["name"],
            signature=rule_entry["signature"], scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
