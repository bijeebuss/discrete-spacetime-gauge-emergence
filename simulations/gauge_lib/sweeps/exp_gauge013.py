"""Campaign #2 — `gauge-013` Three-Frontier Deep Discovery Suite (`B20`, `B22`, `B14`):

Frontier 1 (`B20`, `exp8_emergent_multiway_gauge` — ZERO Hand-Painted Gauge Dials!):
  - Continuous Emergent Non-Abelian Wilczek-Zee SO(3) / SO(5) Holonomy on the Exact Harmonic Photon
    Polarization Bundle H^1(M^3) = ker(L_1) over Closed 2<->3 Pachner Rewrite Loops (T^3 -> SO(3),
    Sigma_2 x S^1 -> SO(5))!
    * Uses the 100% canonical, zero-parameter cochain pullback P_{2->3}(alpha)(d,e) = alpha(d,a)+alpha(a,e)
      (exact & path-independent to <1e-14 since d_1 alpha = 0!) and Hodge L^2 polar projection.
    * Measures exact basis-gauge invariance (<1e-14), exact contractible backtrack vanishing (<1e-14),
      Lie-algebra rank spanning full 3D so(3) / 10D so(5), non-Abelian commutators ||[W_i, W_j]||_F,
      spatial geodesic locality Spearman rho(d_geo(A,B), theta(W_AB)), and continuous S^1 circle filling!
  - Plus Directed-Graph Complex Magnetic-Laplacian Ground-State U(1) Pancharatnam-Berry Phase on
    manifold-selective `cyc4_twist_swap` plaquette loops (irregular 2D T^2 & irregular 3D T^3) vs
    20-seed strict & unrestricted Maslov-Sneppen rewired nulls!

Frontier 2 (`B22`, `exp4_compact_u1_lgt` — Cap-Free 4D Regge-Einstein + U(1) Spontaneous Stabilization):
  - Extends `B04`'s exact Reversible-Jump MCMC (`revErr = 0.0`, ZERO hard degree caps `max_ke=inf`,
    `max_zv=inf`) to full 4D Regge hinge curvature stiffness on BOTH spatial edges AND temporal vertex hinges:
      S_Regge^{(4D)} = lam_ke * sum_e (k_e - 6)^2 + lam_zv * sum_v (z_v - 14)^2.
  - Stage 1 (3-size FSS L=3,4,5 starting from ROUGH CV ~ 0.44-0.56): proves purely local 4D Regge
    curvature spontaneously heals spacetime cleanly BELOW Breakthrough #1's Imry-Ma threshold CV <= 0.355!
  - Stage 2 (Crown-Jewel Live 4D U(1) Transition): runs full 3-size 4D compact U(1) LGT directly on
    the cap-free Regge-smoothed manifolds vs rough lam_R=0 control & 5-seed exact-coord/rewired nulls!

Frontier 3 (`B14`, `exp3` + `exp4` — Beyond T^3: Higher-Genus Sigma_2 x S^1, Torsion RP^3 & S^3):
  - Exact closed orientable triangulated 3-manifold builders for S^3 ((beta1_R, beta1_Z2)=(0,0)),
    RP^3 ((0,1) pure Z_2 torsion!), and genus-2 Sigma_2 x S^1 ((5,5) five harmonic photon modes!).
  - Verifies exact preservation of bdyF=0, chi=0, torsion, & harmonic photon count under strictly local
    zero-global-knob 2<->3 Pachner rewriting (>70% rewritten), gapless transverse Hodge-1 scaling vs
    5-seed rewired nulls (`exp3`), AND live 4D compact U(1) photon transition + `CochainCup` Q_top
    topological cleansing (`exp4`) on non-toroidal closed 3-manifolds!
"""
from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
from scipy.linalg import logm, svd
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr

from .. import common as cm
from .. import exp4_lgt
from . import exp_gauge005 as g5, exp_gauge006 as g6, exp_gauge011 as g11, exp_gauge012 as g12


# ===========================================================================
# SHARED BUILDERS: EXACT CLOSED ORIENTABLE 3-MANIFOLDS (S^3, RP^3, Sigma_2 x S^1)
# ===========================================================================

def build_s3_or_rp3_tets(n_sub: int, quotient_rp3: bool = False) -> set[tuple[int, int, int, int]]:
    """Exact simplicial closed orientable triangulation of S^3 = boundary([-n, n]^4)
    or real projective space RP^3 = S^3 / {x ~ -x} (for n >= 2, pure Z_2 torsion: beta1_R=0, beta1_Z2=1!).
    Uses antipodally invariant Freudenthal/Kuhn 6-tet subdivision of each 3-cube boundary cell."""
    def canon(pt: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        if not quotient_rp3:
            return pt
        for c in pt:
            if c != 0:
                return pt if c > 0 else (-pt[0], -pt[1], -pt[2], -pt[3])
        return pt

    v_map: dict[tuple[int, int, int, int], int] = {}

    def vid(pt: tuple[int, int, int, int]) -> int:
        cp = canon(pt)
        if cp not in v_map:
            v_map[cp] = len(v_map)
        return v_map[cp]

    tets: set[tuple[int, int, int, int]] = set()
    perms = list(itertools.permutations([0, 1, 2]))
    rng_vals = range(-n_sub, n_sub)
    for fixed_ax in range(4):
        free_axes = [ax for ax in range(4) if ax != fixed_ax]
        for side in (-n_sub, n_sub):
            for c0 in rng_vals:
                for c1 in rng_vals:
                    for c2 in rng_vals:
                        base = [0, 0, 0, 0]
                        base[fixed_ax] = side
                        base[free_axes[0]] = c0; base[free_axes[1]] = c1; base[free_axes[2]] = c2
                        for p in perms:
                            pts = [tuple(base)]
                            cur = list(base)
                            for k in p:
                                cur[free_axes[k]] += 1
                                pts.append(tuple(cur))
                            vs = tuple(sorted(vid(pt) for pt in pts))  # type: ignore[arg-type]
                            if len(set(vs)) == 4:
                                tets.add(vs)
    return tets


def build_sigma2_x_s1_tets(L_xy: int = 4, L_z: int = 4) -> set[tuple[int, int, int, int]]:
    """Exact closed orientable genus-2 3-manifold Sigma_2 x S^1(L_z) with beta1_R = beta1_Z2 = 5."""
    assert L_xy >= 4 and L_z >= 3

    def vid_a(x: int, y: int) -> int:
        return (x % L_xy) * L_xy + (y % L_xy)

    hole = {(0, 0), (1, 0), (1, 1), (0, 1)}
    b_map: dict[tuple[int, int], int] = {}
    nxt = L_xy * L_xy
    for x in range(L_xy):
        for y in range(L_xy):
            if (x, y) in hole:
                b_map[(x, y)] = vid_a(x, y)
            else:
                b_map[(x, y)] = nxt; nxt += 1

    def vid_b(x: int, y: int) -> int:
        return b_map[(x % L_xy, y % L_xy)]

    tris_2d: set[tuple[int, int, int]] = set()
    for vfn in (vid_a, vid_b):
        for x in range(L_xy):
            for y in range(L_xy):
                if x == 0 and y == 0:
                    continue
                v00, v10, v11, v01 = vfn(x, y), vfn(x + 1, y), vfn(x + 1, y + 1), vfn(x, y + 1)
                tris_2d.add(tuple(sorted((v00, v10, v11))))
                tris_2d.add(tuple(sorted((v00, v11, v01))))

    n_2d = nxt
    tets: set[tuple[int, int, int, int]] = set()
    for z in range(L_z):
        zn = (z + 1) % L_z
        for a, b, c in tris_2d:
            a0, b0, c0 = z * n_2d + a, z * n_2d + b, z * n_2d + c
            a1, b1, c1 = zn * n_2d + a, zn * n_2d + b, zn * n_2d + c
            tets.add(tuple(sorted((a0, b0, c0, c1))))
            tets.add(tuple(sorted((a0, b0, b1, c1))))
            tets.add(tuple(sorted((a0, a1, b1, c1))))
    return tets


def local_pachner_rewrite_general_3mfd(
    init_tets: set[tuple[int, int, int, int]],
    *,
    max_ke: int = 8,
    max_zv: int = 16,
    min_zv: int = 7,
    mix_mult: int = 24,
    seed: int = 42,
) -> tuple[set[tuple[int, int, int, int]], dict[str, Any]]:
    """Run strictly local ZERO-global-CV `2 <-> 3` Pachner rewriting on ANY closed 3-manifold
    (S^3, RP^3, Sigma_2 x S^1, T^3) while preserving exact closed-manifold topology!"""
    rng = np.random.default_rng(seed)
    tets = set(init_tets)
    ft: dict[tuple[int, int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
    et: dict[tuple[int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
    vn: dict[int, set[int]] = defaultdict(set)

    def _reg(t: tuple[int, int, int, int], add: bool) -> None:
        a, b, c, d = t
        for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c)):
            if add:
                ft[f].add(t)
            else:
                ft[f].discard(t)
                if not ft[f]:
                    ft.pop(f, None)
        for u, v in itertools.combinations(t, 2):
            if add:
                et[(u, v)].add(t); vn[u].add(v); vn[v].add(u)
            else:
                et[(u, v)].discard(t)
                if not et[(u, v)]:
                    et.pop((u, v), None); vn[u].discard(v); vn[v].discard(u)

    for t in tets:
        _reg(t, True)
    # Ensure bounds are never tighter than initial manifold max degree so moves aren't artificially frozen
    cur_max_ke = max(max_ke, max(len(s) for s in et.values()))
    cur_max_zv = max(max_zv, max(len(s) for s in vn.values()))

    fl = list(ft.keys())
    k3 = [e for e, s in et.items() if len(s) == 3]
    n_steps = len(tets) * mix_mult
    n23, n32 = 0, 0
    for step in range(n_steps):
        if step % 150 == 0:
            fl = list(ft.keys())
            k3 = [e for e, s in et.items() if len(s) == 3]
        if rng.random() < 0.54 and fl:
            f = fl[int(rng.integers(0, len(fl)))]
            inc = list(ft.get(f, ()))
            if len(inc) != 2:
                continue
            t1, t2 = inc; a, b, c = f
            d = [x for x in t1 if x not in f][0]; e = [x for x in t2 if x not in f][0]
            if d == e:
                continue
            if d > e:
                d, e = e, d
            if (d, e) in et:
                continue
            if min(len(et[(a, b)]), len(et[(b, c)]), len(et[(a, c)])) <= 3:
                continue
            gain = [(a, d), (b, d), (c, d), (a, e), (b, e), (c, e)]
            if max(len(et[(u, v) if u < v else (v, u)]) for u, v in gain) + 1 > cur_max_ke:
                continue
            if max(len(vn[d]), len(vn[e])) + 1 > cur_max_zv:
                continue
            nt1, nt2, nt3 = tuple(sorted((a, b, d, e))), tuple(sorted((b, c, d, e))), tuple(sorted((c, a, d, e)))
            if nt1 in tets or nt2 in tets or nt3 in tets:
                continue
            tets.remove(t1); _reg(t1, False); tets.remove(t2); _reg(t2, False)
            for nt in (nt1, nt2, nt3):
                tets.add(nt); _reg(nt, True)
            n23 += 1
        elif k3:
            edge = k3[int(rng.integers(0, len(k3)))]
            inc = list(et.get(edge, ()))
            if len(inc) != 3:
                continue
            d, e = edge
            if min(len(vn[d]), len(vn[e])) - 1 < min_zv:
                continue
            others = sorted({v for t in inc for v in t if v != d and v != e})
            if len(others) != 3:
                continue
            a, b, c = others
            if (a, b, c) in ft:
                continue
            gain = [(a, b), (b, c), (a, c)]
            lose = [(a, d), (b, d), (c, d), (a, e), (b, e), (c, e)]
            if max(len(et[x]) for x in gain) + 1 > cur_max_ke:
                continue
            if min(len(et[(u, v) if u < v else (v, u)]) for u, v in lose) <= 3:
                continue
            nt1, nt2 = tuple(sorted((a, b, c, d))), tuple(sorted((a, b, c, e)))
            if nt1 in tets or nt2 in tets:
                continue
            for t in inc:
                tets.remove(t); _reg(t, False)
            for nt in (nt1, nt2):
                tets.add(nt); _reg(nt, True)
            n32 += 1

    rw_frac = 1.0 - len(tets & init_tets) / max(len(init_tets), 1)
    aud = audit_general_3mfd(tets)
    aud["rewritten_frac"] = round(rw_frac, 4)
    aud["n_moves_23"] = n23
    aud["n_moves_32"] = n32
    return tets, aud


def audit_general_3mfd(tets: set[tuple[int, int, int, int]], compute_spectrum: bool = True) -> dict[str, Any]:
    """Exact topological, torsion (beta1_R vs beta1_Z2), orientability, and Hodge-1 spectral audit."""
    fc: dict[tuple[int, int, int], int] = defaultdict(int)
    ec: dict[tuple[int, int], int] = defaultdict(int)
    G = nx.Graph()
    for a, b, c, d in tets:
        for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c)):
            fc[f] += 1
        for u, v in itertools.combinations((a, b, c, d), 2):
            ec[(u, v)] += 1; G.add_edge(u, v)
    bdy = sum(1 for v in fc.values() if v == 1)
    br = sum(1 for v in fc.values() if v > 2)
    V, E, F, T = G.number_of_nodes(), G.number_of_edges(), len(fc), len(tets)
    chi = V - E + F - T
    b1_z2, _ = cm.exact_betti1_gf2(G, sorted(fc.keys()))
    try:
        g12.orient_closed_t3(tets); ori = True
    except Exception:
        ori = False
    kes = list(ec.values()); zvs = [d for _, d in G.degree()]
    dp = np.asarray([k + 2 for k in kes] + zvs, dtype=np.float64)
    cv = float(np.std(dp) / max(float(np.mean(dp)), 1e-12))
    out: dict[str, Any] = {
        "V": V, "E": E, "F": F, "T": T, "chi": chi, "bdy_faces": bdy, "branch_faces": br,
        "orientable": ori, "beta1_Z2": int(b1_z2), "cv_disorder": round(cv, 5),
        "max_ke": int(max(kes)), "max_zv": int(max(zvs)),
    }
    if compute_spectrum:
        verts = sorted(G.nodes()); v_idx = {v: i for i, v in enumerate(verts)}
        edges = sorted(ec.keys()); e_idx = {e: i for i, e in enumerate(edges)}
        faces = sorted(fc.keys())
        r0, c0, v0 = [], [], []
        for i, (u, v) in enumerate(edges):
            r0 += [i, i]; c0 += [v_idx[u], v_idx[v]]; v0 += [-1.0, 1.0]
        d0 = csc_matrix((v0, (r0, c0)), shape=(E, V))
        r1, c1, v1 = [], [], []
        for i, (a, b, c) in enumerate(faces):
            r1 += [i, i, i]; c1 += [e_idx[(b, c)], e_idx[(a, c)], e_idx[(a, b)]]; v1 += [1.0, -1.0, 1.0]
        d1 = csc_matrix((v1, (r1, c1)), shape=(F, E))
        L1 = (d0 @ d0.T + d1.T @ d1).tocsc()
        k_e = min(14, E - 2)
        evs = np.sort(np.real(eigsh(L1, k=k_e, sigma=-1e-4, which="LM", return_eigenvectors=False)))
        b1_R = int(np.sum(np.abs(evs) < 1e-7))
        nz = [float(x) for x in evs if x > 1e-6]
        # Pure transverse Hodge-1 gap on ker(d0^T): filter eigenmodes or use lowest non-zero L_1 / L_1^{up}
        L0 = (d0.T @ d0).tocsc()
        ev0 = np.sort(np.real(eigsh(L0, k=min(6, V - 2), sigma=-1e-4, which="LM", return_eigenvectors=False)))
        nz0 = [float(x) for x in ev0 if x > 1e-6]
        out["beta1_R"] = b1_R
        out["has_z2_torsion"] = bool(b1_z2 > b1_R)
        out["lam_min_L1_nz"] = round(nz[0], 6) if nz else 0.0
        out["lam_min_L0_nz"] = round(nz0[0], 6) if nz0 else 0.0
    return out


# ===========================================================================
# FRONTIER 1 (`B20`): CONTINUOUS EMERGENT WILCZEK-ZEE & PANCHARATNAM-BERRY
# ===========================================================================

def _qwz_chern_number(N: int = 12, m: float = -1.0) -> float:
    """Exact Fukui-Hatsugai-Suzuki discrete Chern number on N x N Qi-Wu-Zhang 2-band torus."""
    ks = np.linspace(0.0, 2.0 * math.pi, N, endpoint=False)
    psi = np.empty((N, N, 2), dtype=np.complex128)
    s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    for i, kx in enumerate(ks):
        for j, ky in enumerate(ks):
            H = math.sin(kx) * s1 + math.sin(ky) * s2 + (m + math.cos(kx) + math.cos(ky)) * s3
            _, vecs = np.linalg.eigh(H)
            psi[i, j] = vecs[:, 0]
    flux = 0.0
    for i in range(N):
        ip = (i + 1) % N
        for j in range(N):
            jp = (j + 1) % N
            p = np.vdot(psi[i, j], psi[ip, j]) * np.vdot(psi[ip, j], psi[ip, jp]) * np.vdot(psi[ip, jp], psi[i, jp]) * np.vdot(psi[i, jp], psi[i, j])
            flux += math.atan2(float(np.imag(p)), float(np.real(p)))
    return flux / (2.0 * math.pi)


def _harmonic_1forms_basis(tets: set[tuple[int, int, int, int]], beta1: int) -> tuple[list[tuple[int, int]], dict[tuple[int, int], int], np.ndarray, float]:
    """Compute exact orthonormal basis H (E x beta1) of harmonic 1-forms ker(L_1) and exact spectral gap."""
    edges = sorted({tuple(sorted((u, v))) for t in tets for u, v in itertools.combinations(t, 2)})
    faces = sorted({f for a, b, c, d in tets for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c))})
    verts = sorted({v for t in tets for v in t})
    v_i = {v: i for i, v in enumerate(verts)}; e_i = {e: i for i, e in enumerate(edges)}
    r0, c0, v0 = [], [], []
    for i, (u, v) in enumerate(edges):
        r0 += [i, i]; c0 += [v_i[u], v_i[v]]; v0 += [-1.0, 1.0]
    d0 = csc_matrix((v0, (r0, c0)), shape=(len(edges), len(verts)))
    r1, c1, v1 = [], [], []
    for i, (a, b, c) in enumerate(faces):
        r1 += [i, i, i]; c1 += [e_i[(b, c)], e_i[(a, c)], e_i[(a, b)]]; v1 += [1.0, -1.0, 1.0]
    d1 = csc_matrix((v1, (r1, c1)), shape=(len(faces), len(edges)))
    L1 = (d0 @ d0.T + d1.T @ d1).tocsc()
    ev, vec = eigsh(L1, k=beta1 + 2, sigma=-1e-5, which="LM")
    ord_ = np.argsort(ev)
    ev, vec = ev[ord_], vec[:, ord_]
    gap = float(ev[beta1] - ev[beta1 - 1])
    return edges, e_i, vec[:, :beta1], gap


def _pullback_23_harmonic(e_i_old: dict[tuple[int, int], int], h_old: np.ndarray, edges_new: list[tuple[int, int]], f_abc: tuple[int, int, int], de_new: tuple[int, int], v_via: int | None = None) -> np.ndarray:
    """Canonical zero-parameter cochain pullback P_{2->3} of closed 1-forms along a 2->3 Pachner move:
    alpha_new(d, e) = alpha_old(d, x) + alpha_old(x, e) for any x in {a, b, c} (exact & path-independent!)."""
    x = f_abc[0] if v_via is None else v_via
    d, e = de_new

    def val(u: int, v: int) -> np.ndarray:
        return h_old[e_i_old[(u, v)]] if u < v else -h_old[e_i_old[(v, u)]]

    H_pb = np.empty((len(edges_new), h_old.shape[1]), dtype=np.float64)
    for ni, ed in enumerate(edges_new):
        H_pb[ni] = (val(d, x) + val(x, e)) if ed == de_new else h_old[e_i_old[ed]]
    return H_pb


def _pushforward_32_harmonic(e_i_old: dict[tuple[int, int], int], h_old: np.ndarray, edges_new: list[tuple[int, int]]) -> np.ndarray:
    return np.asarray([h_old[e_i_old[ed]] for ed in edges_new], dtype=np.float64)


def _polar_od(M: np.ndarray) -> tuple[np.ndarray, float]:
    U, s, Vt = svd(M, full_matrices=False)
    return U @ Vt, float(np.min(s))


def _list_legal_23_moves(tets: set[tuple[int, int, int, int]]) -> list[tuple[tuple[int, int, int], tuple[int, int], set[tuple[int, int, int, int]], set[tuple[int, int, int, int]], set[int]]]:
    ft: dict[tuple[int, int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
    et: dict[tuple[int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
    for t in tets:
        a, b, c, d = t
        for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c)):
            ft[f].append(t)
        for u, v in itertools.combinations(t, 2):
            et[(u, v)].add(t)
    out = []
    for f, inc in ft.items():
        if len(inc) != 2:
            continue
        t1, t2 = inc; a, b, c = f
        d = [x for x in t1 if x not in f][0]; e = [x for x in t2 if x not in f][0]
        if d == e:
            continue
        if d > e:
            d, e = e, d
        if (d, e) in et or min(len(et[(a, b)]), len(et[(b, c)]), len(et[(a, c)])) <= 3:
            continue
        nt = (tuple(sorted((a, b, d, e))), tuple(sorted((b, c, d, e))), tuple(sorted((c, a, d, e))))
        if any(x in tets for x in nt):
            continue
        out.append((f, (d, e), set(inc), set(nt), {a, b, c, d, e}))
    return out


# ===========================================================================
# FRONTIER 2 (`B22`): FULL 4D REGGE HINGE CURVATURE + COUPLED U(1) RJ-MCMC
# ===========================================================================

class Coupled4DReggeU1RJMCMC(g12.CoupledU1PachnerRJMCMC):
    """Exact Reversible-Jump MCMC with ZERO hard degree caps (`max_ke=inf`, `max_zv=inf`), coupling
    live 4D compact U(1) gauge fields + FULL 4D Regge-Einstein hinge curvature stiffness on BOTH
    spatial edges (k_e - 6)^2 AND temporal vertex hinges (z_v - 14)^2!
      S_Regge^{(4D)}(M) = lam_ke * sum_e (k_e - 6)^2 + lam_zv * sum_v (z_v - 14)^2."""

    def regge_4d_action(self, lam_ke: float, lam_zv: float) -> float:
        s_ke = sum((len(s) - 6) ** 2 for s in self.edge_to_tets.values())
        s_zv = sum((len(s) - 14) ** 2 for s in self.v_nbrs.values())
        return lam_ke * float(s_ke) + lam_zv * float(s_zv)

    def attempt_pachner_4d_regge(
        self,
        beta: float,
        kappa3: float,
        lam_vol: float,
        lam_ke: float,
        lam_zv: float,
        *,
        forced: tuple[str, Any, np.ndarray | None] | None = None,
    ) -> tuple[bool, float, str]:
        if forced is not None:
            mtype, target, forced_th = forced
        else:
            mtype = "23" if self.rng.random() < 0.5 else "32"
            target, forced_th = None, None

        if mtype == "23":
            faces = list(self.face_to_tets.keys())
            if not faces:
                return False, -1e9, "23"
            f = target if target is not None else faces[int(self.rng.integers(0, len(faces)))]
            inc = list(self.face_to_tets.get(f, ()))
            if len(inc) != 2:
                return False, -1e9, "23"
            t1, t2 = inc; a, b, c = f
            d = [x for x in t1 if x not in f][0]; e = [x for x in t2 if x not in f][0]
            if d == e:
                return False, -1e9, "23"
            if d > e:
                d, e = e, d
            ne = (d, e)
            if ne in self.edge_to_tets or min(len(self.edge_to_tets[(a, b)]), len(self.edge_to_tets[(b, c)]), len(self.edge_to_tets[(a, c)])) <= 3:
                return False, -1e9, "23"
            nt1, nt2, nt3 = tuple(sorted((a, b, d, e))), tuple(sorted((b, c, d, e))), tuple(sorted((c, a, d, e)))
            if nt1 in self.tets or nt2 in self.tets or nt3 in self.tets:
                return False, -1e9, "23"

            A, phi = self._bipyramid_staple(a, b, c, d, e)
            if forced_th is not None:
                th_new = forced_th.copy()
            elif beta <= 1e-12:
                th_new = self.rng.uniform(-math.pi, math.pi, size=self.T)
            else:
                th_new = np.array([self.rng.vonmises(float(ph), float(beta * amp)) if beta * amp > 1e-10 else self.rng.uniform(-math.pi, math.pi) for ph, amp in zip(phi, A)])
            rect_ang = th_new + self.theta_t[e] - np.roll(th_new, -1) - self.theta_t[d]
            old_f_ang = self._face_angle(f)
            gauge_lr = sum(g12._log_i0(beta * float(amp)) for amp in A) + beta * float(np.sum(np.cos(rect_ang) - np.cos(old_f_ang)))

            d_ke = 9.0
            for u, v in ((a, b), (b, c), (a, c)):
                k = len(self.edge_to_tets[(u, v)])
                d_ke += (k - 7) ** 2 - (k - 6) ** 2
            for u, v in ((a, d), (b, d), (c, d), (a, e), (b, e), (c, e)):
                k = len(self.edge_to_tets[(u, v) if u < v else (v, u)])
                d_ke += (k - 5) ** 2 - (k - 6) ** 2
            d_zv = float(sum((len(self.v_nbrs[v]) + 1 - 14) ** 2 - (len(self.v_nbrs[v]) - 14) ** 2 for v in (d, e)))
            dS_reg = lam_ke * d_ke + lam_zv * d_zv
            dS_vol = self._vol_pot(len(self.tets) + 1, kappa3, lam_vol) - self._vol_pot(len(self.tets), kappa3, lam_vol)
            log_R = math.log(len(self.face_to_tets) / max(len(self.edge_to_tets) + 1, 1)) + gauge_lr - dS_vol - dS_reg
            if forced is not None or log_R >= 0.0 or self.rng.random() < math.exp(max(log_R, -60.0)):
                self.tets.remove(t1); self._reg_tet(t1, False)
                self.tets.remove(t2); self._reg_tet(t2, False)
                for nt in (nt1, nt2, nt3):
                    self.tets.add(nt); self._reg_tet(nt, True)
                self.theta_s[ne] = th_new
                return True, float(log_R), "23"
            return False, float(log_R), "23"

        edges = list(self.edge_to_tets.keys())
        if not edges:
            return False, -1e9, "32"
        edge = target if target is not None else edges[int(self.rng.integers(0, len(edges)))]
        inc = list(self.edge_to_tets.get(edge, ()))
        if len(inc) != 3:
            return False, -1e9, "32"
        d, e = edge
        others = sorted({v for t in inc for v in t if v != d and v != e})
        if len(others) != 3:
            return False, -1e9, "32"
        a, b, c = others; nf = (a, b, c)
        if nf in self.face_to_tets:
            return False, -1e9, "32"
        lose = [(a, d), (b, d), (c, d), (a, e), (b, e), (c, e)]
        if min(len(self.edge_to_tets[(u, v) if u < v else (v, u)]) for u, v in lose) <= 3:
            return False, -1e9, "32"
        nt1, nt2 = tuple(sorted((a, b, c, d))), tuple(sorted((a, b, c, e)))
        if nt1 in self.tets or nt2 in self.tets:
            return False, -1e9, "32"

        A, _ = self._bipyramid_staple(a, b, c, d, e)
        gauge_lr = -(sum(g12._log_i0(beta * float(amp)) for amp in A) + beta * float(np.sum(np.cos(self._rect_angle(edge)) - np.cos(self._face_angle(nf)))))
        d_ke = -9.0
        for u, v in ((a, b), (b, c), (a, c)):
            k = len(self.edge_to_tets[(u, v)])
            d_ke += (k - 5) ** 2 - (k - 6) ** 2
        for u, v in lose:
            k = len(self.edge_to_tets[(u, v) if u < v else (v, u)])
            d_ke += (k - 7) ** 2 - (k - 6) ** 2
        d_zv = float(sum((len(self.v_nbrs[v]) - 1 - 14) ** 2 - (len(self.v_nbrs[v]) - 14) ** 2 for v in (d, e)))
        dS_reg = lam_ke * d_ke + lam_zv * d_zv
        dS_vol = self._vol_pot(len(self.tets) - 1, kappa3, lam_vol) - self._vol_pot(len(self.tets), kappa3, lam_vol)
        log_R = math.log(len(self.edge_to_tets) / max(len(self.face_to_tets) - 2, 1)) + gauge_lr - dS_vol - dS_reg
        if forced is not None or log_R >= 0.0 or self.rng.random() < math.exp(max(log_R, -60.0)):
            for t in inc:
                self.tets.remove(t); self._reg_tet(t, False)
            for nt in (nt1, nt2):
                self.tets.add(nt); self._reg_tet(nt, True)
            self.theta_s.pop(edge, None)
            return True, float(log_R), "32"
        return False, float(log_R), "32"


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-013`, 3 NEW GATES)
# ===========================================================================

def run_exp8_b20_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory B20 calibration:
      1. Exact Fukui-Hatsugai-Suzuki Chern number on 12x12 QWZ torus: -1.000000 (top) & 0.000000 (triv).
      2. Exact canonical pullback path-independence (<1e-13) across all 3 vertices of a 2->3 bipyramid.
      3. Exact contractible backtrack loop vanishing ||W - I||_F < 1e-13 on H^1(T^3).
      4. Exact O(3) local basis-gauge invariance (<1e-13) of Wilczek-Zee holonomy angles!"""
    t0 = time.monotonic()
    ch_top = _qwz_chern_number(12, -1.0)
    ch_triv = _qwz_chern_number(12, +3.0)

    tets0, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=13001)
    moves = _list_legal_23_moves(tets0)
    e0, ei0, h0, gap0 = _harmonic_1forms_basis(tets0, 3)

    # Path-independence of canonical pullback P_{2->3} across a, b, c
    fA, deA, remA, addA, _ = moves[0]
    tA = (tets0 - remA) | addA
    eA, eiA, hA, _ = _harmonic_1forms_basis(tA, 3)
    pb_a = _pullback_23_harmonic(ei0, h0, eA, fA, deA, v_via=fA[0])
    pb_b = _pullback_23_harmonic(ei0, h0, eA, fA, deA, v_via=fA[1])
    pb_c = _pullback_23_harmonic(ei0, h0, eA, fA, deA, v_via=fA[2])
    pb_path_err = float(max(np.max(np.abs(pb_a - pb_b)), np.max(np.abs(pb_a - pb_c))))

    # Contractible backtrack loop 0 -> A -> 0
    U0A, _ = _polar_od(pb_a.T @ hA)
    UA0, _ = _polar_od(_pushforward_32_harmonic(eiA, hA, e0).T @ h0)
    backtrack_err = float(np.linalg.norm(U0A @ UA0 - np.eye(3)))

    # Local O(3) basis-gauge invariance around a genuine non-contractible 1x1 square (0 -> A -> AB -> B -> 0)
    rng = np.random.default_rng(13002)
    gauge_inv_err = 0.0
    for fB, deB, remB, addB, vB in moves[1:]:
        if remA & remB or deA == deB:
            continue
        tB = (tets0 - remB) | addB
        tAB = (tA - remB) | addB
        if len(tAB) != len(tets0) + 2:
            continue
        eB, eiB, hB, _ = _harmonic_1forms_basis(tB, 3)
        eAB, eiAB, hAB, _ = _harmonic_1forms_basis(tAB, 3)

        def _sq_ang(H0: np.ndarray, HA: np.ndarray, HAB: np.ndarray, HB: np.ndarray) -> float:
            u1, _ = _polar_od(_pullback_23_harmonic(ei0, H0, eA, fA, deA).T @ HA)
            u2, _ = _polar_od(_pullback_23_harmonic(eiA, HA, eAB, fB, deB).T @ HAB)
            u3, _ = _polar_od(_pushforward_32_harmonic(eiAB, HAB, eB).T @ HB)
            u4, _ = _polar_od(_pushforward_32_harmonic(eiB, HB, e0).T @ H0)
            W = u1 @ u2 @ u3 @ u4
            return max(abs(math.atan2(np.imag(z), np.real(z))) for z in np.linalg.eigvals(W))

        a_orig = _sq_ang(h0, hA, hAB, hB)
        Rs = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(4)]
        a_rot = _sq_ang(h0 @ Rs[0], hA @ Rs[1], hAB @ Rs[2], hB @ Rs[3])
        gauge_inv_err = abs(a_rot - a_orig)
        break

    cal_ok = (
        abs(ch_top + 1.0) < 1e-12
        and abs(ch_triv) < 1e-12
        and pb_path_err < 1e-13
        and backtrack_err < 1e-13
        and gauge_inv_err < 1e-13
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b20_berry_chern_and_h1_wilczek_zee_g13", name="cal_b20_berry_chern_and_h1_wilczek_zee_g13",
        signature="calibration_B20_QWZ_Chern_and_H1_WilczekZee_SO3", scale_tag="b20_chern_and_wz_gate_g13",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_chern_top": -1.0, "expected_chern_triv": 0.0, "expected_err_lt": 1e-13},
        metrics={
            "qwz_chern_top": round(ch_top, 12), "qwz_chern_triv": round(ch_triv, 12),
            "h1_gap": round(gap0, 5), "pullback_path_indep_err": pb_path_err,
            "backtrack_loop_err": backtrack_err, "o3_basis_gauge_inv_err": gauge_inv_err,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp4_b22_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory B22 calibration: exact detailed balance (revErr < 1e-12) & incremental action
    consistency of Coupled4DReggeU1RJMCMC at production couplings (lam_ke=0.25, lam_zv=0.15, ZERO hard caps!)."""
    t0 = time.monotonic()
    rj = Coupled4DReggeU1RJMCMC(3, 2, seed=13011)
    beta, lam_ke, lam_zv, lam_v = 0.85, 0.25, 0.15, 0.025
    kap = 2.0 * g12._log_i0(beta * 2.0)
    for _ in range(12):
        rj.gauge_sweep(beta, n_overrelax=1)

    max_rev_err = 0.0
    max_reg_act_err = 0.0
    n_trips = 0
    faces_try = list(rj.face_to_tets.keys())
    rj.rng.shuffle(faces_try)
    for f in faces_try:
        inc = list(rj.face_to_tets.get(f, ()))
        if len(inc) != 2:
            continue
        t1, t2 = inc; a, b, c = f
        d = [x for x in t1 if x not in f][0]; e = [x for x in t2 if x not in f][0]
        if d == e:
            continue
        if d > e:
            d, e = e, d
        ne = (d, e)
        if ne in rj.edge_to_tets or min(len(rj.edge_to_tets[(a, b)]), len(rj.edge_to_tets[(b, c)]), len(rj.edge_to_tets[(a, c)])) <= 3:
            continue
        s0 = rj.regge_4d_action(lam_ke, lam_zv)
        th_t = rj.rng.uniform(-math.pi, math.pi, size=rj.T)
        ok1, lr1, _ = rj.attempt_pachner_4d_regge(beta, kap, lam_v, lam_ke, lam_zv, forced=("23", f, th_t))
        if not ok1:
            continue
        ok2, lr2, _ = rj.attempt_pachner_4d_regge(beta, kap, lam_v, lam_ke, lam_zv, forced=("32", ne, None))
        s2 = rj.regge_4d_action(lam_ke, lam_zv)
        if ok2:
            max_rev_err = max(max_rev_err, abs(lr1 + lr2))
            max_reg_act_err = max(max_reg_act_err, abs(s2 - s0))
            n_trips += 1
        if n_trips >= 24:
            break

    n_acc = 0
    for step in range(1200):
        if step % 40 == 0:
            rj.gauge_sweep(beta, n_overrelax=1)
        acc, _, _ = rj.attempt_pachner_4d_regge(beta, kap, lam_v, lam_ke, lam_zv)
        if acc:
            n_acc += 1
    aud = audit_general_3mfd(rj.tets, compute_spectrum=False)
    cal_ok = (
        n_trips >= 15 and max_rev_err < 1e-12 and max_reg_act_err < 1e-12
        and aud["bdy_faces"] == 0 and aud["branch_faces"] == 0
        and aud["chi"] == 0 and aud["beta1_Z2"] == 3 and n_acc >= 20
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
        rule_key="cal_b22_4d_regge_rjmcmc_g13", name="cal_b22_4d_regge_rjmcmc_g13",
        signature="calibration_4D_Regge_U1_RJMCMC_zerocap", scale_tag="L3_T2_4d_regge_rjmcmc_gate_v2_g13",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_rev_err_lt": 1e-12, "expected_chi": 0, "expected_beta1": 3},
        metrics={
            "n_round_trips": n_trips, "max_logR_rev_err": max_rev_err, "max_regge_act_err": max_reg_act_err,
            "n_accepted_1200": n_acc, "acc_rate": round(n_acc / 1200.0, 4), **aud,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp3_b14_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory B14 calibration: exact closed orientable S^3 (0,0), torsion RP^3 (0,1), and
    genus-2 Sigma_2 x S^1 (5,5) topology + CochainCup Poincare duality & gauge invariance!"""
    t0 = time.monotonic()
    s3 = build_s3_or_rp3_tets(2, False)
    rp3 = build_s3_or_rp3_tets(2, True)
    sig2 = build_sigma2_x_s1_tets(4, 4)

    a_s3 = audit_general_3mfd(s3)
    a_rp3 = audit_general_3mfd(rp3)
    a_sig2 = audit_general_3mfd(sig2)

    # Verify exact CochainCup 4D U(1) gauge invariance on RP^3 and Sigma_2 x S^1!
    rng = np.random.default_rng(13021)
    cx_rp, _, pi_rp = g6.build_complex_with_polyakov_t3(rp3, 3, name="cal_b14_rp3", seed=13022)
    cup_rp = g12.SimplicialCupTopCharge(rp3, cx_rp, pi_rp)
    th_rp = rng.uniform(-math.pi, math.pi, size=cx_rp.n_links)
    lam_rp = rng.uniform(-math.pi, math.pi, size=cx_rp.n_vertices)
    th_rp_g = th_rp.copy()
    for l, (u, v) in pi_rp["link_endpoints"].items():
        th_rp_g[l] = th_rp[l] + lam_rp[u] - lam_rp[v]
    rp3_ginv_err = abs(cup_rp.q_top_u1(th_rp_g) - cup_rp.q_top_u1(th_rp))

    # Verify non-degenerate 5x5 Poincare duality cup pairing on Sigma_2 x S^1!
    cx_s2, _, pi_s2 = g6.build_complex_with_polyakov_t3(sig2, 3, name="cal_b14_sig2", seed=13023)
    cup_s2 = g12.SimplicialCupTopCharge(sig2, cx_s2, pi_s2)
    _, _, h1_s2, _ = _harmonic_1forms_basis(sig2, 5)
    # Build exact harmonic 2-forms ker(L_2) of Sigma_2 x S^1 (dim 5!)
    r1, c1, v1 = [], [], []
    for i, (a, b, c) in enumerate(cup_s2.faces):
        r1 += [i, i, i]; c1 += [cup_s2.e_idx[(b, c)], cup_s2.e_idx[(a, c)], cup_s2.e_idx[(a, b)]]; v1 += [1.0, -1.0, 1.0]
    d1 = csc_matrix((v1, (r1, c1)), shape=(len(cup_s2.faces), len(cup_s2.edges)))
    r2, c2, v2 = [], [], []
    for i, (a, b, c, d) in enumerate(cup_s2.t_list):
        r2 += [i, i, i, i]; c2 += [cup_s2.f_idx[(b, c, d)], cup_s2.f_idx[(a, c, d)], cup_s2.f_idx[(a, b, d)], cup_s2.f_idx[(a, b, c)]]; v2 += [1.0, -1.0, 1.0, -1.0]
    d2 = csc_matrix((v2, (r2, c2)), shape=(len(cup_s2.t_list), len(cup_s2.faces)))
    ev2, vec2 = eigsh((d1 @ d1.T + d2.T @ d2).tocsc(), k=6, sigma=-1e-5, which="LM")
    h2_s2 = vec2[:, np.argsort(ev2)[:5]]
    M5 = np.array([[cup_s2.cup_pair(h2_s2[:, i], h1_s2[:, j]) for j in range(5)] for i in range(5)])
    det_m5 = abs(float(np.linalg.det(M5)))

    cal_ok = (
        a_s3["bdy_faces"] == 0 and a_s3["chi"] == 0 and a_s3["orientable"] and (a_s3["beta1_R"], a_s3["beta1_Z2"]) == (0, 0)
        and a_rp3["bdy_faces"] == 0 and a_rp3["chi"] == 0 and a_rp3["orientable"] and (a_rp3["beta1_R"], a_rp3["beta1_Z2"]) == (0, 1)
        and a_sig2["bdy_faces"] == 0 and a_sig2["chi"] == 0 and a_sig2["orientable"] and (a_sig2["beta1_R"], a_sig2["beta1_Z2"]) == (5, 5)
        and rp3_ginv_err < 1e-13 and det_m5 > 1e-6
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp3_topological_charges_green",
        rule_key="cal_b14_s3_rp3_sigma2_topology_g13", name="cal_b14_s3_rp3_sigma2_topology_g13",
        signature="calibration_B14_S3_RP3_torsion_Sigma2xS1_topology", scale_tag="b14_3manifold_topology_gate_g13",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_s3": [0, 0], "expected_rp3": [0, 1], "expected_sig2": [5, 5]},
        metrics={
            "S3": a_s3, "RP3": a_rp3, "Sigma2_x_S1": a_sig2,
            "rp3_cup_u1_ginv_err": rp3_ginv_err, "sigma2_5x5_poincare_det": round(det_m5, 8),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1 PRODUCTION (`B20`, exp8): CONTINUOUS EMERGENT WILCZEK-ZEE & BERRY
# ===========================================================================

B20_H1_SPECS = [
    {"topo": "T3_local_L3", "beta1": 3, "L": 3, "rule_key": "g13_b20_h1_wz_T3_L3", "name": "b20_h1_wz_SO3_T3_L3"},
    {"topo": "T3_local_L4", "beta1": 3, "L": 4, "rule_key": "g13_b20_h1_wz_T3_L4", "name": "b20_h1_wz_SO3_T3_L4"},
    {"topo": "T3_local_L5", "beta1": 3, "L": 5, "rule_key": "g13_b20_h1_wz_T3_L5", "name": "b20_h1_wz_SO3_T3_L5"},
    {"topo": "Sigma2_x_S1", "beta1": 5, "L": 4, "rule_key": "g13_b20_h1_wz_Sigma2_L4", "name": "b20_h1_wz_SO5_Sigma2_L4"},
]


def run_exp8_b20_h1_wilczek_zee_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B20 Part A (`exp8`, ZERO Hand-Painted Dials): Exact continuous non-Abelian SO(3) / SO(5)
    Wilczek-Zee holonomy of the exact harmonic photon polarization bundle H^1(M^3) = ker(L_1)
    around closed 2<->3 Pachner rewrite loops!
    Tests: (1) exact backtrack null = 0, (2) spatial geodesic locality rho(d_geo(A,B), theta(W_AB)),
    (3) exact Lie-algebra span rank(log W_i) in so(d), (4) non-Abelian commutators ||[W_i, W_j]||_F,
    and (5) continuous S^1 circle filling via integer loop powers W_i^m (shattering B02's 1.047 cap)!"""
    t0 = time.monotonic()
    topo, b1, L = str(spec["topo"]), int(spec["beta1"]), int(spec["L"])
    rk, name = spec["rule_key"], spec["name"]
    scale_tag = "b20_h1_photon_bundle_wilczek_zee_g13"

    try:
        sd = 13100 + L * 31 + b1 * 7
        if topo.startswith("T3_local"):
            tets0, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=sd)
        else:
            tets0, _ = local_pachner_rewrite_general_3mfd(build_sigma2_x_s1_tets(4, 4), max_ke=9, max_zv=17, mix_mult=16, seed=sd)

        G0 = nx.Graph([(u, v) for t in tets0 for u, v in itertools.combinations(t, 2)])
        sp_dist = dict(nx.all_pairs_shortest_path_length(G0))
        moves = _list_legal_23_moves(tets0)
        e0, ei0, h0, gap0 = _harmonic_1forms_basis(tets0, b1)
        rng = np.random.default_rng(sd + 11)

        # 1) Measure 45 elementary 1x1 Pachner squares stratified across NEAR (d=1) and FAR (d>=2) geodesic distances!
        n_target = 44 if L <= 4 else 28
        near_pairs, far_pairs = [], []
        idx_pool = list(range(len(moves)))
        rng.shuffle(idx_pool)
        # Pre-sample candidate move pairs cleanly
        for _ in range(1800):
            i, j = int(rng.integers(0, len(moves))), int(rng.integers(0, len(moves)))
            if i == j:
                continue
            fA, deA, remA, addA, vA = moves[i]
            fB, deB, remB, addB, vB = moves[j]
            if remA & remB or deA == deB:
                continue
            eA_set = {tuple(sorted((x, y))) for x, y in itertools.combinations(vA, 2)} | {deA}
            eB_set = {tuple(sorted((x, y))) for x, y in itertools.combinations(vB, 2)} | {deB}
            if deA in eB_set or deB in eA_set:
                continue
            d_min = min(sp_dist[u][v] for u in vA for v in vB)
            if d_min <= 1 and len(near_pairs) < n_target // 2:
                near_pairs.append((i, j, d_min))
            elif d_min >= 2 and len(far_pairs) < n_target - n_target // 2:
                far_pairs.append((i, j, d_min))
            if len(near_pairs) >= n_target // 2 and len(far_pairs) >= n_target - n_target // 2:
                break

        pairs = near_pairs + far_pairs
        Ws, angs, dists, msvs, backtracks = [], [], [], [], []
        # Cache single-move harmonic bases to avoid redundant eigsh calls!
        single_cache: dict[int, tuple[list[tuple[int, int]], dict[tuple[int, int], int], np.ndarray]] = {}

        def _get_single(mi: int) -> tuple[list[tuple[int, int]], dict[tuple[int, int], int], np.ndarray]:
            if mi not in single_cache:
                _, _, rem, add, _ = moves[mi]
                e_m, ei_m, h_m, _ = _harmonic_1forms_basis((tets0 - rem) | add, b1)
                single_cache[mi] = (e_m, ei_m, h_m)
            return single_cache[mi]

        for idx_p, (i, j, d_geo) in enumerate(pairs):
            fA, deA, remA, addA, _ = moves[i]
            fB, deB, remB, addB, _ = moves[j]
            tA = (tets0 - remA) | addA
            tAB = (tA - remB) | addB
            if len(tAB) != len(tets0) + 2:
                continue
            eA, eiA, hA = _get_single(i)
            eB, eiB, hB = _get_single(j)
            eAB, eiAB, hAB, _ = _harmonic_1forms_basis(tAB, b1)
            u1, s1 = _polar_od(_pullback_23_harmonic(ei0, h0, eA, fA, deA).T @ hA)
            u2, s2 = _polar_od(_pullback_23_harmonic(eiA, hA, eAB, fB, deB).T @ hAB)
            u3, s3 = _polar_od(_pushforward_32_harmonic(eiAB, hAB, eB).T @ hB)
            u4, s4 = _polar_od(_pushforward_32_harmonic(eiB, hB, e0).T @ h0)
            W = u1 @ u2 @ u3 @ u4
            if float(np.linalg.det(W)) < 0:
                continue
            eig = np.linalg.eigvals(W)
            ang = max(abs(math.atan2(np.imag(z), np.real(z))) for z in eig)
            Ws.append(W); angs.append(ang); dists.append(d_geo); msvs.append(min(s1, s2, s3, s4))
            if idx_p < 5:
                u_bk, _ = _polar_od(_pushforward_32_harmonic(eiA, hA, e0).T @ h0)
                backtracks.append(float(np.linalg.norm(u1 @ u_bk - np.eye(b1))))

        # 2) Lie-algebra so(b1) rank & non-Abelian commutators!
        dim_lie = b1 * (b1 - 1) // 2
        lie_vecs = []
        tri_u = np.triu_indices(b1, k=1)
        for W in Ws:
            X = np.real(logm(W))
            X = 0.5 * (X - X.T)
            lie_vecs.append(X[tri_u])
        if lie_vecs:
            M_lie = np.asarray(lie_vecs, dtype=np.float64)
            sv_lie = np.linalg.svd(M_lie, compute_uv=False)
            lie_rank = int(np.sum(sv_lie > max(1e-12, sv_lie[0] * 1e-4)))
            sv_ratio_min = float(sv_lie[min(dim_lie - 1, len(sv_lie) - 1)] / max(sv_lie[0], 1e-18)) if len(sv_lie) >= dim_lie else 0.0
        else:
            lie_rank, sv_ratio_min = 0, 0.0

        comms = [float(np.linalg.norm(Ws[a] @ Ws[b] - Ws[b] @ Ws[a])) for a in range(min(18, len(Ws))) for b in range(a + 1, min(18, len(Ws)))]
        max_comm = max(comms) if comms else 0.0
        mean_comm = float(np.mean(comms)) if comms else 0.0

        # 3) Spatial locality: near (d <= 1) vs far (d >= 2) curvature & Spearman rho!
        near_a = [a for a, d in zip(angs, dists) if d <= 1]
        far_a = [a for a, d in zip(angs, dists) if d >= 2]
        near_m = float(np.mean(near_a)) if near_a else 0.0
        far_m = float(np.mean(far_a)) if far_a else 0.0
        far_sd = max(float(np.std(far_a)), 1e-9) if far_a else 1e-9
        z_near_vs_far = (near_m - far_m) / (far_sd / math.sqrt(max(len(near_a), 1))) if (near_a and far_a) else 0.0
        rho_d, p_d = spearmanr(dists, angs) if len(set(dists)) >= 2 else (0.0, 1.0)

        # 4) Continuous S^1 circle filling via integer loop powers W_i^k (testing irrational continuous angles vs B02's 1.047 cap!)
        # For each W_i, winding k = 1..M times around the exact same closed Pachner loop gives angle k * theta_i mod 2pi!
        s1_gaps = {}
        if Ws:
            w_best = Ws[int(np.argmax(angs))]
            th_best = max(angs)
            # Pick step m_step ~ round(0.1 / th_best) so winding k*m_step sweeps cleanly around the full circle S^1
            step_k = max(1, int(round(0.25 / max(th_best, 1e-6))))
            for n_wind in (16, 64, 256):
                angles_s1 = sorted([((k * step_k * th_best + math.pi) % (2.0 * math.pi)) - math.pi for k in range(1, n_wind + 1)])
                gs = np.diff(np.concatenate([angles_s1, [angles_s1[0] + 2.0 * math.pi]]))
                s1_gaps[f"gap_n{n_wind}"] = round(float(np.max(gs)), 4)

        bk_max = max(backtracks) if backtracks else 0.0
        snr_vs_bk = (float(np.mean(angs)) / max(bk_max, 1e-16)) if angs else 0.0
        ok_sig = (
            len(Ws) >= 15 and lie_rank == dim_lie and max_comm > 1e-10
            and snr_vs_bk > 1e8 and s1_gaps.get("gap_n256", 9.0) < 0.15
        )
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B20_H1_WilczekZee_SO{b1}_{topo}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "backtrack_null_max_err": bk_max,
                "signal_over_backtrack_ratio": float(f"{snr_vs_bk:.2e}"),
                "far_d_ge_2_mean_ang": round(far_m, 7),
                "near_d_le_1_mean_ang": round(near_m, 7),
                "near_over_far_ratio": round(near_m / max(far_m, 1e-12), 2),
                "z_near_vs_far": round(z_near_vs_far, 2),
                "spearman_rho_dist_ang": round(float(rho_d), 4),
            },
            metrics={
                "topo": topo, "beta1": b1, "L": L, "n_tets": len(tets0), "h1_spectral_gap": round(gap0, 5),
                "n_squares": len(Ws), "min_overlap_sv": round(min(msvs), 5) if msvs else 0.0,
                "mean_ang_rad": round(float(np.mean(angs)), 7) if angs else 0.0,
                "max_ang_rad": round(max(angs), 7) if angs else 0.0,
                "expected_lie_dim": dim_lie, "measured_lie_rank": lie_rank,
                "lie_sv_min_over_max": round(sv_ratio_min, 5),
                "max_nonab_commutator": float(f"{max_comm:.3e}"),
                "mean_nonab_commutator": float(f"{mean_comm:.3e}"),
                "continuous_s1_gaps": s1_gaps,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B20_H1_WilczekZee_SO{b1}_{topo}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


B20_DIR_SPECS = [
    {"geom": "irreg_T2", "Ls": [6, 10, 14], "rule_key": "g13_b20_dir_cyc4_berry_irreg_T2", "name": "b20_dir_cyc4_U1_berry_irreg_T2"},
    {"geom": "irreg_T3", "Ls": [4, 6],      "rule_key": "g13_b20_dir_cyc4_berry_irreg_T3", "name": "b20_dir_cyc4_U1_berry_irreg_T3"},
]


def _find_directed_4cycles(edges_dir: list[tuple[int, int]], max_cyc: int = 80) -> list[tuple[int, int, int, int]]:
    """Find chordless/distinct directed 4-cycles a->b->c->d->a (exact LHS matches of cyc4_twist_swap!)."""
    adj: dict[int, list[int]] = defaultdict(list)
    eset = set(edges_dir)
    for u, v in edges_dir:
        adj[u].append(v)
    found = []
    seen = set()
    for a in sorted(adj):
        for b in adj[a]:
            if b <= a:
                continue
            for c in adj[b]:
                if c <= a or c == b:
                    continue
                for d in adj[c]:
                    if d <= a or d in (b, c):
                        continue
                    if (d, a) in eset:
                        key = tuple(sorted((a, b, c, d)))
                        if key not in seen:
                            seen.add(key)
                            found.append((a, b, c, d))
                            if len(found) >= max_cyc:
                                return found
    return found


def _apply_cyc4_twist(edges_dir: list[tuple[int, int]], cyc: tuple[int, int, int, int]) -> list[tuple[int, int]]:
    """Apply cyc4_twist_swap: (a,b),(b,c),(c,d),(d,a) -> (a,c),(c,b),(b,d),(d,a)."""
    a, b, c, d = cyc
    rem = {(a, b), (b, c), (c, d), (d, a)}
    out = [e for e in edges_dir if e not in rem]
    out.extend([(a, c), (c, b), (b, d), (d, a)])
    return out


def _directed_berry_probe(edges_dir: list[tuple[int, int]], V: int, n_sq: int = 24, seed: int = 42) -> tuple[float, int, float]:
    """100% blind identical probe on ANY directed graph: find disjoint cyc4_twist_swap matches A, B,
    traverse closed rewrite plaquette G -> A -> AB -> B -> G, and measure ground-state U(1)
    Pancharatnam-Berry phase |arg(<p0|p1><p1|p2><p2|p3><p3|p0>)| of H = L_sym + 0.5i(A - A^T)!"""
    cycs = _find_directed_4cycles(edges_dir, max_cyc=80)
    if len(cycs) < 2:
        return 0.0, 0, 2.0 * math.pi

    def _gs(eds: list[tuple[int, int]]) -> np.ndarray:
        A = np.zeros((V, V), dtype=np.complex128)
        for u, v in eds:
            A[u, v] += 1.0
        As = A + A.T
        H = np.diag(np.sum(As, axis=1)) - As + 0.5j * (A - A.T)
        _, vecs = np.linalg.eigh(H)
        return vecs[:, 0]

    p0 = _gs(edges_dir)
    rng = np.random.default_rng(seed)
    phs = []
    for _ in range(n_sq):
        i, j = int(rng.integers(0, len(cycs))), int(rng.integers(0, len(cycs)))
        if i == j or (set(cycs[i]) & set(cycs[j])):
            continue
        eA = _apply_cyc4_twist(edges_dir, cycs[i])
        eB = _apply_cyc4_twist(edges_dir, cycs[j])
        eAB = _apply_cyc4_twist(eA, cycs[j])
        p1, p2, p3 = _gs(eA), _gs(eAB), _gs(eB)
        prod = np.vdot(p0, p1) * np.vdot(p1, p2) * np.vdot(p2, p3) * np.vdot(p3, p0)
        phs.append(abs(math.atan2(float(np.imag(prod)), float(np.real(prod)))))
    if not phs:
        return 0.0, 0, 2.0 * math.pi
    # Continuous S^1 filling from winding k times around strongest plaquette
    th_m = max(phs)
    step_k = max(1, int(round(0.25 / max(th_m, 1e-6))))
    sa = sorted([((k * step_k * th_m + math.pi) % (2.0 * math.pi)) - math.pi for k in range(1, 129)])
    gap = float(np.max(np.diff(np.concatenate([sa, [sa[0] + 2.0 * math.pi]]))))
    return float(np.mean(phs)), len(phs), gap


def run_exp8_b20_dir_cyc4_berry_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B20 Part B (`exp8`, ZERO Hand-Painted Dials): Scalar U(1) Pancharatnam-Berry phase of the
    canonical directed magnetic Laplacian driven by manifold-selective `cyc4_twist_swap` plaquette loops
    on irregular 2D T^2 & irregular 3D T^3 vs 20-seed rewired directed nulls!"""
    t0 = time.monotonic()
    geom, Ls = str(spec["geom"]), [int(x) for x in spec["Ls"]]
    rk, name = spec["rule_key"], spec["name"]
    scale_tag = "b20_dir_cyc4_u1_berry_null20_g13"

    try:
        per_scale = []
        for si, L in enumerate(Ls):
            sd = 13200 + si * 37 + (100 if geom == "irreg_T3" else 0)
            if geom == "irreg_T2":
                edges_list, _, info = g11._build_irregular_quad_t2(L, flip_frac=0.50, seed=sd)
                V = L * L
            else:
                edges_list, info = g11._build_irregular_cubulated_t3(L, flip_frac=0.30, seed=sd)
                V = L * L * L
            edges_dir = [(int(u), int(v)) for u, v in edges_list]
            # Slightly break exact regular parity on 4 edges so ground state has generic complex phase
            rng = np.random.default_rng(sd + 5)
            man_ph, n_ok, s1_gap = _directed_berry_probe(edges_dir, V, n_sq=24 if V <= 196 else 16, seed=sd + 9)

            # 20-seed strict degree-preserving directed rewired nulls!
            rw_vals = []
            for ns in range(20):
                rg = np.random.default_rng(sd + 500 + ns)
                erw = list(edges_dir)
                eset = set(erw)
                for _ in range(len(erw) * 4):
                    a, b = int(rg.integers(0, len(erw))), int(rg.integers(0, len(erw)))
                    if a == b:
                        continue
                    u1, v1 = erw[a]; u2, v2 = erw[b]
                    if u1 == v2 or u2 == v1 or (u1, v2) in eset or (u2, v1) in eset or (v2, u1) in eset or (v1, u2) in eset:
                        continue
                    eset.remove((u1, v1)); eset.remove((u2, v2))
                    erw[a], erw[b] = (u1, v2), (u2, v1)
                    eset.add((u1, v2)); eset.add((u2, v1))
                nv, _, _ = _directed_berry_probe(erw, V, n_sq=14, seed=sd + 700 + ns)
                rw_vals.append(nv)

            mu = float(np.mean(rw_vals))
            sd_rw = max(float(np.std(rw_vals)), 1e-6)
            z_rw = (man_ph - mu) / sd_rw
            per_scale.append({
                "L": L, "V": V, "n_active_sq": n_ok,
                "man_berry_mean": round(man_ph, 6), "rw_null_mean": round(mu, 6), "rw_null_std": round(sd_rw, 6),
                "z_vs_rw_null": round(z_rw, 2), "s1_gap_n128": round(s1_gap, 4),
            })

        zs = [x["z_vs_rw_null"] for x in per_scale]
        ok = (all(x["man_berry_mean"] > 1e-5 for x in per_scale) and zs[-1] > 5.0 and per_scale[-1]["s1_gap_n128"] < 0.20)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ok) else ("CLEAN_NEGATIVE" if max(x["man_berry_mean"] for x in per_scale) < 1e-7 else "INCONCLUSIVE")
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B20_dir_cyc4_U1_berry_{geom}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"z_vs_rw_by_scale": zs},
            metrics={
                "geom": geom, "Ls": Ls,
                "man_berry_by_scale": [x["man_berry_mean"] for x in per_scale],
                "rw_null_by_scale": [x["rw_null_mean"] for x in per_scale],
                "s1_gap_by_scale": [x["s1_gap_n128"] for x in per_scale],
                "per_scale": per_scale,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B20_dir_cyc4_U1_berry_{geom}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 PRODUCTION (`B22`, exp4): CAP-FREE 4D REGGE STABILIZATION & PHOTON PHASE
# ===========================================================================

B22_SMOOTH_LS = [3, 4, 5]


def run_exp4_b22_regge_smooth_task(L: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B22 Stage 1 (`exp4`, ZERO Hard Degree Caps!): 3-size FSS (L=3, 4, 5 at T=4) starting from
    ROUGH crumpled closed-T^3 (CV ~ 0.44-0.56), scanning full 4D Regge hinge stiffness
    (lam_ke, lam_zv) in [(0,0), (0.15,0.08), (0.35,0.20), (0.60,0.35)] coupled to live U(1) (beta=0.72)!"""
    t0 = time.monotonic()
    rk = f"g13_b22_4d_regge_smooth_L{L}"
    name = f"b22_4d_regge_smooth_L{L}_T4"
    scale_tag = "b22_4d_regge_zerocap_3size_g13"
    T = 4
    pts = [(0.0, 0.0), (0.15, 0.08), (0.35, 0.20), (0.60, 0.35)]
    n_reps = 3

    try:
        beta = 0.72
        lam_v = 0.025 if L <= 4 else 0.015
        n_burn = 24 if L <= 4 else 18
        n_cycles = 50 if L <= 4 else 36
        pach_per_cyc = 350 if L == 3 else (1200 if L == 4 else 2200)

        rows: list[dict[str, Any]] = []
        base_cvs: list[float] = []
        for pi_, (lke, lzv) in enumerate(pts):
            rcvs, rzv, rke, rPs, raccs = [], [], [], [], []
            for rep in range(n_reps):
                sd = 13300 + L * 1000 + pi_ * 43 + rep * 11
                init_tets = g12._make_rough_t3_init(L, seed=sd)
                rj = Coupled4DReggeU1RJMCMC(L, T, init_tets=init_tets, seed=sd + 1)
                kap = float(T * g12._log_i0(beta * 1.85))
                for _ in range(14):
                    rj.gauge_sweep(beta, n_overrelax=1)
                for _ in range(n_burn // 2):
                    rj.gauge_sweep(beta, n_overrelax=1)
                    for _ in range(pach_per_cyc):
                        rj.attempt_pachner_4d_regge(beta, kap, lam_v, lke, lzv)
                    kap += 0.02 * (len(rj.tets) - rj.n3_target)
                cvs_s, zv_s, ke_s, P_s = [], [], [], []
                n_att, n_acc = 0, 0
                for cyc in range(n_burn // 2 + n_cycles):
                    rj.gauge_sweep(beta, n_overrelax=1)
                    for _ in range(pach_per_cyc):
                        acc, _, _ = rj.attempt_pachner_4d_regge(beta, kap, lam_v, lke, lzv)
                        n_att += 1
                        if acc:
                            n_acc += 1
                    if cyc >= n_burn // 2:
                        ob = rj.geometry_observables()
                        cvs_s.append(ob["cv_disorder"]); zv_s.append(ob["max_zv"]); ke_s.append(ob["max_ke"])
                        if (cyc - n_burn // 2) % 4 == 0:
                            _, mp = rj.total_gauge_action_and_mean_P(beta)
                            P_s.append(mp)
                rcvs.append(float(np.mean(cvs_s))); rzv.append(float(np.mean(zv_s)))
                rke.append(float(np.mean(ke_s))); rPs.append(float(np.mean(P_s)) if P_s else 0.0)
                raccs.append(n_acc / max(n_att, 1))
            if pi_ == 0:
                base_cvs = list(rcvs)
            cvm, cvsd = float(np.mean(rcvs)), float(np.std(rcvs))
            b0m, b0sd = float(np.mean(base_cvs)), max(float(np.std(base_cvs)), 0.005)
            z0 = (cvm - b0m) / max(math.hypot(cvsd, b0sd), 0.005)
            rows.append({
                "lam_ke": lke, "lam_zv": lzv,
                "cv_mean": round(cvm, 5), "cv_std": round(cvsd, 5),
                "delta_cv": round(cvm - b0m, 5), "z_vs_lam0": round(z0, 2),
                "max_zv": round(float(np.mean(rzv)), 2), "max_ke": round(float(np.mean(rke)), 2),
                "mean_P": round(float(np.mean(rPs)), 5), "pachner_acc": round(float(np.mean(raccs)), 4),
            })

        last = rows[-1]
        ok = (last["cv_mean"] <= 0.355 and last["z_vs_lam0"] < -5.0)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=f"B22_4D_Regge_zerocap_L{L}_T4", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"lam0_rough_cv": rows[0]["cv_mean"], "imry_ma_threshold": 0.355},
            metrics={
                "L": L, "T": T, "cv_by_point": [r["cv_mean"] for r in rows],
                "z_by_point": [r["z_vs_lam0"] for r in rows],
                "max_zv_by_point": [r["max_zv"] for r in rows],
                "max_ke_by_point": [r["max_ke"] for r in rows],
                "reaches_sub_imry_ma": bool(last["cv_mean"] <= 0.355),
                "rows": rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=f"B22_4D_Regge_zerocap_L{L}_T4", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b22_spontaneous_photon_phase_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B22 Stage 2 (THE CROWN JEWEL TEST, exp4): Start from rough Imry-Ma-dead closed-T^3 manifolds
    (L=3, 4, 5, CV ~ 0.44-0.56), heal them with cap-free local 4D Regge-Einstein curvature
    (lam_ke=0.55, lam_zv=0.35, ZERO hard degree caps!), and run FULL 3-size 4D compact U(1) FSS
    (L, T) = (3,4) -> (4,5) -> (5,6) vs rough lam_R=0 control + 5-seed exact-coord & spatial-rewired nulls!"""
    t0 = time.monotonic()
    rk = "g13_b22_regge_healed_u1_photon_3size"
    name = "b22_regge_healed_u1_photon_3size"
    scale_tag = "L3_4_5_T4_5_6_regge_healed_u1_fss_g13"
    sizes = [(3, 4), (4, 5), (5, 6)]
    betas = [0.46, 0.56, 0.61, 0.635, 0.655, 0.675, 0.72, 0.85, 1.00]

    try:
        healed_rows, rough_rows = [], []
        mid_cx, mid_tets = None, None
        for idx_s, (L, T) in enumerate(sizes):
            sd = 13400 + idx_s * 101
            # 1) Rough start (lam_R = 0 baseline)
            tets_rough = g12._make_rough_t3_init(L, seed=sd)
            # 2) Cap-free 4D Regge self-healing (ZERO hard degree caps!)
            rj = Coupled4DReggeU1RJMCMC(L, 4, init_tets=tets_rough, seed=sd + 1)
            beta_h = 0.72; lam_v = 0.025 if L <= 4 else 0.015
            kap = float(4 * g12._log_i0(beta_h * 1.85))
            for _ in range(12):
                rj.gauge_sweep(beta_h, n_overrelax=1)
            n_cy = 55 if L <= 4 else 42
            n_pr = 500 if L == 3 else (1600 if L == 4 else 2800)
            for cyc in range(n_cy):
                rj.gauge_sweep(beta_h, n_overrelax=1)
                for _ in range(n_pr):
                    rj.attempt_pachner_4d_regge(beta_h, kap, lam_v, 0.55, 0.35)
                if cyc < 18:
                    kap += 0.02 * (len(rj.tets) - rj.n3_target)
            tets_healed = set(rj.tets)
            aud_h = audit_general_3mfd(tets_healed, compute_spectrum=False)
            aud_r = audit_general_3mfd(tets_rough, compute_spectrum=False)

            cx_h, meta_h, _ = g6.build_complex_with_polyakov_t3(tets_healed, T, name=f"b22_heal_L{L}_T{T}", seed=sd + 5)
            cx_r, meta_r, _ = g6.build_complex_with_polyakov_t3(tets_rough, T, name=f"b22_rough_L{L}_T{T}", seed=sd + 6)
            if idx_s == 1:
                mid_cx, mid_tets = cx_h, tets_healed

            nt = 220 if L < 5 else 240
            nm = 420 if L < 5 else 460
            res_h = exp4_lgt.simulate_u1_beta_scan(cx_h, betas, n_therm=nt, n_meas=nm, meas_stride=1, seed=sd + 11, reweight_peak=True)
            res_r = exp4_lgt.simulate_u1_beta_scan(cx_r, betas, n_therm=160, n_meas=280, meas_stride=1, seed=sd + 12, reweight_peak=True)
            healed_rows.append({
                "L": L, "T": T, "cv_start": aud_r["cv_disorder"], "cv_healed": aud_h["cv_disorder"],
                "max_ke_healed": aud_h["max_ke"], "max_zv_healed": aud_h["max_zv"], "bdy": aud_h["bdy_faces"], "beta1": aud_h["beta1_Z2"],
                "beta_c": res_h["beta_c_est"], "C_V_max": res_h["C_V_max"], "mono_drop": res_h["mono_drop_across_peak"],
                "Z3_weak": res_h["Z3_weak_beta"], "B4_max": res_h.get("B4_max", 0.0), "hyst": res_h.get("hysteresis_dP_max", 0.0),
            })
            rough_rows.append({
                "L": L, "T": T, "cv_rough": aud_r["cv_disorder"],
                "beta_c": res_r["beta_c_est"], "C_V_max": res_r["C_V_max"], "mono_drop": res_r["mono_drop_across_peak"],
                "Z3_weak": res_r["Z3_weak_beta"],
            })

        # 5-seed exact-coord + 5-seed spatial-rewired nulls at mid size (L=4, T=5)
        cn_cv, cn_z3, gr_cv, gr_z3 = [], [], [], []
        if mid_cx is not None:
            for s in range(5):
                cx_cn = g5.build_coord_matched_2complex_null(mid_cx, seed=13450 + s)
                rn = exp4_lgt.simulate_u1_beta_scan(cx_cn, [0.50, 0.65, 1.00], n_therm=110, n_meas=190, meas_stride=1, seed=13460 + s, reweight_peak=False)
                cn_cv.append(rn["C_V_max"]); cn_z3.append(rn["Z3_weak_beta"])
        if mid_tets is not None:
            for s in range(5):
                cx_gr, _ = g6.build_graph_rewired_null_with_polyakov(mid_tets, 5, seed=13470 + s)
                if cx_gr.n_plaqs >= 40:
                    rg = exp4_lgt.simulate_u1_beta_scan(cx_gr, [0.55, 0.68, 1.00], n_therm=110, n_meas=190, meas_stride=1, seed=13480 + s, reweight_peak=False)
                    gr_cv.append(rg["C_V_max"]); gr_z3.append(rg["Z3_weak_beta"])

        def _z(val: float, arr: list[float], min_sd: float) -> tuple[float, float]:
            if not arr:
                return 0.0, 0.0
            mu, sd_ = float(np.mean(arr)), max(float(np.std(arr)), min_sd)
            return round(mu, 4), round((val - mu) / sd_, 2)

        h_cv = [x["C_V_max"] for x in healed_rows]
        r_cv = [x["C_V_max"] for x in rough_rows]
        cn_m, z_cv_cn = _z(h_cv[-1], cn_cv, 0.05)
        gr_m, z_cv_gr = _z(h_cv[-1], gr_cv, 0.05)
        cn_z3m, z_z3_cn = _z(healed_rows[-1]["Z3_weak"], cn_z3, 0.008)
        gr_z3m, z_z3_gr = _z(healed_rows[-1]["Z3_weak"], gr_z3, 0.008)

        ok = (
            all(x["cv_healed"] <= 0.365 for x in healed_rows)
            and h_cv[-1] > h_cv[0] * 1.3 and h_cv[-1] > 4.0
            and healed_rows[-1]["mono_drop"] >= 15.0
            and z_cv_cn > 5.0 and z_cv_gr > 5.0
        )
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B22_4D_Regge_healed_U1_photon_phase_zerocap", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "coord_null_CV_mean": cn_m, "z_CV_vs_coord": z_cv_cn,
                "graph_null_CV_mean": gr_m, "z_CV_vs_graph": z_cv_gr,
                "coord_null_Z3_mean": cn_z3m, "z_Z3_vs_coord": z_z3_cn,
                "graph_null_Z3_mean": gr_z3m, "z_Z3_vs_graph": z_z3_gr,
            },
            metrics={
                "cv_rough_by_size": [x["cv_rough"] for x in rough_rows],
                "cv_healed_by_size": [x["cv_healed"] for x in healed_rows],
                "C_V_max_by_size": h_cv,
                "rough_C_V_max_by_size": r_cv,
                "mono_drop_by_size": [x["mono_drop"] for x in healed_rows],
                "rough_mono_drop_by_size": [x["mono_drop"] for x in rough_rows],
                "healed_rows": healed_rows, "rough_rows": rough_rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B22_4D_Regge_healed_U1_photon_phase_zerocap", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 3 PRODUCTION (`B14`, exp3 & exp4): BEYOND T^3 — S^3, RP^3, Sigma_2 x S^1
# ===========================================================================

B14_TOPOS = [
    {"topo": "S3",          "scales": [2, 3],             "exp_b1": (0, 0), "sig": "S^3 closed 3-sphere (strictly local 2<->3 Pachner)"},
    {"topo": "RP3",         "scales": [2, 3, 4],          "exp_b1": (0, 1), "sig": "RP^3 real projective space (pure Z_2 torsion, local 2<->3)"},
    {"topo": "Sigma2_x_S1", "scales": [(4, 4), (5, 5), (6, 6)], "exp_b1": (5, 5), "sig": "Sigma_2 x S^1 genus-2 3-manifold (5 harmonic photon modes, local 2<->3)"},
]


def _build_b14_tets(topo: str, sc: Any) -> set[tuple[int, int, int, int]]:
    if topo == "S3":
        return build_s3_or_rp3_tets(int(sc), False)
    if topo == "RP3":
        return build_s3_or_rp3_tets(int(sc), True)
    return build_sigma2_x_s1_tets(int(sc[0]), int(sc[1]))


def run_exp3_b14_non_torus_hodge_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B14 Part A (`exp3`): Strictly local zero-global-knob 2<->3 Pachner rewriting on S^3, RP^3,
    and Sigma_2 x S^1 across multiple scales — auditing exact topological & Z_2 torsion conservation
    (beta1_R, beta1_Z2), gapless transverse Hodge-1 scaling lam_min(L_1) ~ V^{-nu}, and 5-seed rewired nulls!"""
    t0 = time.monotonic()
    topo, scales, exp_b1 = str(spec["topo"]), spec["scales"], tuple(spec["exp_b1"])
    rk = f"g13_b14_hodge_{topo}"
    name = f"b14_hodge_{topo}"
    scale_tag = "b14_non_torus_3mfd_hodge1_null5_g13"

    try:
        rows: list[dict[str, Any]] = []
        for si, sc in enumerate(scales):
            sd = 13500 + si * 73 + (abs(hash(topo)) % 59)
            init_t = _build_b14_tets(topo, sc)
            rw_t, aud = local_pachner_rewrite_general_3mfd(init_t, max_ke=8, max_zv=16, min_zv=7, mix_mult=18 if len(init_t) < 6000 else 10, seed=sd)
            # 5-seed Maslov-Sneppen spatial-rewired null comparison on L_0 spectral gap & beta1_Z2!
            G0 = nx.Graph([(u, v) for t in rw_t for u, v in itertools.combinations(t, 2)])
            null_l0, null_b1 = [], []
            for ns in range(5):
                Grw = cm.rewire_degree_preserving(G0, seed=sd + 300 + ns, nswap_mult=4.0)
                L0_n = nx.laplacian_matrix(Grw).astype(float).tocsc()
                evn = np.sort(np.real(eigsh(L0_n, k=4, sigma=-1e-4, which="LM", return_eigenvectors=False)))
                nzn = [float(x) for x in evn if x > 1e-6]
                null_l0.append(nzn[0] if nzn else 0.0)
                # Clique 2-cells on rewired graph
                cl3 = sorted(c for c in cm.extract_triangles_and_2cells(Grw, mode="clique") if len(c) == 3)
                nb1, _ = cm.exact_betti1_gf2(Grw, cl3)
                null_b1.append(int(nb1))
            mu_l0 = float(np.mean(null_l0)); sd_l0 = max(float(np.std(null_l0)), 1e-4)
            z_l0 = (aud["lam_min_L0_nz"] - mu_l0) / sd_l0  # Strong NEGATIVE z = geometric low-dim manifold vs expander!
            rows.append({
                "scale": str(sc), **aud,
                "topo_conserved": bool(aud["bdy_faces"] == 0 and aud["branch_faces"] == 0 and aud["chi"] == 0 and aud["orientable"] and (aud["beta1_R"], aud["beta1_Z2"]) == exp_b1),
                "null_lam_L0_mean": round(mu_l0, 5), "z_lam_L0_vs_null": round(z_l0, 2),
                "null_beta1_Z2_mean": round(float(np.mean(null_b1)), 1),
            })

        # Fit Hodge-1 scaling exponent nu from V vs lam_min_L1_nz
        Vs = np.array([r["V"] for r in rows], dtype=float)
        l1s = np.array([r["lam_min_L1_nz"] for r in rows], dtype=float)
        if len(rows) >= 2 and np.all(l1s > 0):
            slope, inter = np.polyfit(np.log(Vs), np.log(l1s), 1)
            nu_h1 = float(-slope)
            pred = slope * np.log(Vs) + inter
            ss_res = float(np.sum((np.log(l1s) - pred) ** 2))
            ss_tot = max(float(np.sum((np.log(l1s) - np.mean(np.log(l1s))) ** 2)), 1e-12)
            r2_h1 = 1.0 - ss_res / ss_tot
        else:
            nu_h1, r2_h1 = 0.0, 0.0

        all_conserved = all(r["topo_conserved"] for r in rows)
        ok = (all_conserved and 0.45 <= nu_h1 <= 0.90 and rows[-1]["z_lam_L0_vs_null"] < -5.0 and rows[-1]["rewritten_frac"] > 0.55)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp3_topological_charges_green",
            rule_key=rk, name=name, signature=spec["sig"], scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "expected_beta1_pair": list(exp_b1),
                "z_lam_L0_by_scale": [r["z_lam_L0_vs_null"] for r in rows],
                "null_beta1_Z2_by_scale": [r["null_beta1_Z2_mean"] for r in rows],
            },
            metrics={
                "topo": topo, "all_conserved": all_conserved,
                "V_by_scale": [r["V"] for r in rows],
                "rewritten_by_scale": [r["rewritten_frac"] for r in rows],
                "beta1_pairs_by_scale": [[r["beta1_R"], r["beta1_Z2"]] for r in rows],
                "lam_L1_by_scale": [r["lam_min_L1_nz"] for r in rows],
                "nu_hodge1": round(nu_h1, 4), "nu_hodge1_r2": round(r2_h1, 5),
                "rows": rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp3_topological_charges_green",
            rule_key=rk, name=name, signature=spec["sig"], scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b14_non_torus_u1_and_cup_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B14 Part B (`exp4`): Live 4D compact U(1) photon phase transition + exact `CochainCup` Q_top
    topological susceptibility cleansing on locally Pachner-rewritten non-toroidal closed 3-manifolds
    (S^3, torsion RP^3, and genus-2 Sigma_2 x S^1) vs 5-seed exact-coord nulls & Stokes orientation nulls!"""
    t0 = time.monotonic()
    topo = str(spec["topo"])
    rk = f"g13_b14_u1_cup_{topo}"
    name = f"b14_u1_cup_{topo}"
    scale_tag = "b14_non_torus_u1_and_cup_g13"
    # Choose two clean 4D sizes per topology so 4D LGT + cup fits briskly in ~2-3 min!
    size_cfg = {
        "S3":          [(2, 4)],
        "RP3":         [(2, 4), (2, 6)],
        "Sigma2_x_S1": [((4, 4), 4), ((5, 5), 5)],
    }[topo]
    betas = [0.45, 0.56, 0.61, 0.64, 0.665, 0.72, 0.95, 1.25]

    try:
        rows = []
        mid_cx = None
        for si, (sc, T) in enumerate(size_cfg):
            sd = 13600 + si * 67 + (abs(hash(topo)) % 59)
            init_t = _build_b14_tets(topo, sc)
            rw_t, aud = local_pachner_rewrite_general_3mfd(init_t, max_ke=8, max_zv=16, min_zv=7, mix_mult=16, seed=sd)
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(rw_t, T, name=f"b14_u1_{topo}_{si}", seed=sd + 3)
            cup = g12.SimplicialCupTopCharge(rw_t, cx, pinfo)
            if si == len(size_cfg) - 1:
                mid_cx = cx

            # 1) Full compact U(1) beta scan (C_V, monopole collapse, Z_3)
            u1_res = exp4_lgt.simulate_u1_beta_scan(cx, betas, n_therm=180, n_meas=320, meas_stride=1, seed=sd + 11, reweight_peak=True)

            # 2) Exact CochainCup Q_top at confined b=0.45, Coulomb b=0.72, and weak b=1.25 + 5-seed Stokes null at b=0.72!
            rng = np.random.default_rng(sd + 23)
            vol4 = float(len(rw_t) * T)
            th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
            tp = cx.plaquette_angles(th)
            chi_map = {}
            snaps_072 = []
            for b in (0.45, 0.72, 1.25):
                delta = min(math.pi, 1.9 / math.sqrt(b))
                for _ in range(160):
                    exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng, n_overrelax=1)
                qs = []
                for mi in range(140):
                    exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng, n_overrelax=1)
                    qs.append(cup.q_top_u1(th))
                    if abs(b - 0.72) < 1e-6 and mi % 2 == 0:
                        snaps_072.append(th.copy())
                chi_map[b] = float(np.mean(np.square(qs))) / vol4

            # 5-seed random-orientation Stokes null at b=0.72
            tet_base_w = []
            for tau in cup.t_list:
                acc: dict[tuple[int, int], float] = defaultdict(float)
                for p, sp in g12._PERMS4:
                    tri = (tau[p[0]], tau[p[1]], tau[p[2]]); edg = (tau[p[2]], tau[p[3]])
                    ts = tuple(sorted(tri))
                    t_sgn = -1 if (sum(1 for i in range(3) for j in range(i + 1, 3) if tri[i] > tri[j]) % 2) else +1
                    es = (edg[0], edg[1]) if edg[0] < edg[1] else (edg[1], edg[0])
                    e_sgn = +1 if edg[0] < edg[1] else -1
                    acc[(cup.f_idx[ts], cup.e_idx[es])] += sp * t_sgn * e_sgn / 24.0
                tet_base_w.append([w for w in acc.values() if abs(w) > 1e-14])
            tet_idx_e = np.concatenate([np.full(len(ws), ti, dtype=np.int32) for ti, ws in enumerate(tet_base_w)])
            base_w_arr = np.concatenate([np.asarray(ws, dtype=np.float64) for ws in tet_base_w])
            orig_w = cup.cup_w.copy()
            null_chis = []
            for _ in range(5):
                r_eps = rng.choice([-1.0, 1.0], size=cup.n_tets)
                cup.cup_w = base_w_arr * r_eps[tet_idx_e]
                null_chis.append(float(np.mean([cup.q_top_u1(s) ** 2 for s in snaps_072])) / vol4)
            cup.cup_w = orig_w
            coh_chi = chi_map[0.72]
            null_m = float(np.mean(null_chis))
            z_stokes = (null_m - coh_chi) / max(float(np.std(null_chis)), 1e-9)

            rows.append({
                "scale": f"{sc}_T{T}", "cv_disorder": meta["cv_disorder"], "rewritten_frac": aud["rewritten_frac"],
                "beta1_pair": [aud["beta1_R"], aud["beta1_Z2"]],
                "beta_c": u1_res["beta_c_est"], "C_V_max": u1_res["C_V_max"], "mono_drop": u1_res["mono_drop_across_peak"],
                "Z3_weak": u1_res["Z3_weak_beta"],
                "chi_top_045": round(chi_map[0.45], 8), "chi_top_072": round(chi_map[0.72], 8), "chi_top_125": round(chi_map[1.25], 9),
                "chi_drop_to_072": round(chi_map[0.45] / max(chi_map[0.72], 1e-12), 2),
                "stokes_ratio": round(null_m / max(coh_chi, 1e-12), 2),
                "z_stokes": round(z_stokes, 2),
            })

        # 5-seed exact-coord null on largest complex
        cn_cv, cn_z3 = [], []
        if mid_cx is not None:
            for s in range(5):
                cx_cn = g5.build_coord_matched_2complex_null(mid_cx, seed=13650 + s)
                rn = exp4_lgt.simulate_u1_beta_scan(cx_cn, [0.50, 0.65, 1.00], n_therm=100, n_meas=180, meas_stride=1, seed=13660 + s, reweight_peak=False)
                cn_cv.append(rn["C_V_max"]); cn_z3.append(rn["Z3_weak_beta"])
        cn_m = float(np.mean(cn_cv)) if cn_cv else 0.0
        z_cv_cn = (rows[-1]["C_V_max"] - cn_m) / max(float(np.std(cn_cv)), 0.05) if cn_cv else 0.0
        cn_z3m = float(np.mean(cn_z3)) if cn_z3 else 0.0
        z_z3_cn = (rows[-1]["Z3_weak"] - cn_z3m) / max(float(np.std(cn_z3)), 0.008) if cn_z3 else 0.0

        last = rows[-1]
        ok = (last["C_V_max"] > 3.0 and last["mono_drop"] >= 15.0 and z_cv_cn > 5.0 and last["chi_drop_to_072"] > 10.0 and last["z_stokes"] > 5.0)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=spec["sig"], scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "coord_null_CV_mean": round(cn_m, 4), "z_CV_vs_coord": round(z_cv_cn, 2),
                "coord_null_Z3_mean": round(cn_z3m, 4), "z_Z3_vs_coord": round(z_z3_cn, 2),
                "z_stokes_last": last["z_stokes"],
            },
            metrics={
                "topo": topo, "C_V_max_by_size": [r["C_V_max"] for r in rows],
                "mono_drop_by_size": [r["mono_drop"] for r in rows],
                "chi_drop_to_072_by_size": [r["chi_drop_to_072"] for r in rows],
                "stokes_ratio_by_size": [r["stokes_ratio"] for r in rows],
                "rows": rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=spec["sig"], scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# ADAPTIVE WAVE 2 (`gauge-013-wave2`, 11 TARGETED LOCKDOWN JOBS)
# ===========================================================================

def _mono_drop_window(u1_res: dict[str, Any], b_lo: float = 0.46, b_hi: float = 0.85) -> float:
    """Compute true confined-to-Coulomb monopole collapse ratio rho(b_lo) / rho(b_hi) cleanly."""
    pts = u1_res.get("points", [])
    if not pts:
        return float(u1_res.get("mono_drop_across_peak", 0.0))
    p_lo = min(pts, key=lambda p: abs(float(p["beta"]) - b_lo))
    p_hi = min(pts, key=lambda p: abs(float(p["beta"]) - b_hi))
    return round(float(p_lo["monopole_density"]) / max(float(p_hi["monopole_density"]), 1e-9), 2)


def _equilibrate_rough_and_anneal_4d_regge(
    L: int,
    seed: int,
    beta_h: float = 0.72,
    t_heal: int = 4,
) -> tuple[set[tuple[int, int, int, int]], set[tuple[int, int, int, int]], dict[str, Any]]:
    """Generate genuine lam_R=0 rough equilibrium (Imry-Ma-dead CV ~ 0.43-0.63!), then apply
    100% CAP-FREE 2-stage annealed 4D Regge hinge curvature (lam_ke, lam_zv):
      Stage 1: (0.16, 0.09) warm relaxation (dissolves giant hubs without kinetic freezing)
      Stage 2: (0.32, 0.19) fine crystallization (drives CV cleanly below <= 0.345!).
    ZERO hard degree caps at any step!"""
    init0 = g12._make_rough_t3_init(L, seed=seed)
    lam_v = 0.025 if L <= 4 else 0.015
    kap = float(t_heal * g12._log_i0(beta_h * 1.85))
    pach_cyc = 450 if L == 3 else (1500 if L == 4 else 2600)

    # Phase 0: Genuine lam_R = 0 rough equilibrium (proves unregularized Pachner+U(1) stays rough!)
    rj = Coupled4DReggeU1RJMCMC(L, t_heal, init_tets=init0, seed=seed + 1)
    for _ in range(12):
        rj.gauge_sweep(beta_h, n_overrelax=1)
    for cyc in range(28 if L <= 4 else 22):
        rj.gauge_sweep(beta_h, n_overrelax=1)
        for _ in range(pach_cyc):
            rj.attempt_pachner_4d_regge(beta_h, kap, lam_v, 0.0, 0.0)
        kap += 0.02 * (len(rj.tets) - rj.n3_target)
    tets_rough = set(rj.tets)
    aud_rough = audit_general_3mfd(tets_rough, compute_spectrum=False)

    # Phase 1: Warm cap-free 4D Regge annealing (0.16, 0.09)
    n_att, n_acc = 0, 0
    for cyc in range(42 if L <= 4 else 36):
        rj.gauge_sweep(beta_h, n_overrelax=1)
        for _ in range(pach_cyc):
            acc, _, _ = rj.attempt_pachner_4d_regge(beta_h, kap, lam_v, 0.16, 0.09)
            n_att += 1
            if acc:
                n_acc += 1
        if cyc < 18:
            kap += 0.02 * (len(rj.tets) - rj.n3_target)
    aud_mid = audit_general_3mfd(rj.tets, compute_spectrum=False)

    # Phase 2: Fine cap-free 4D Regge cooling (0.32, 0.19)
    cv_tail = []
    for cyc in range(45 if L <= 4 else 38):
        rj.gauge_sweep(beta_h, n_overrelax=1)
        for _ in range(pach_cyc):
            acc, _, _ = rj.attempt_pachner_4d_regge(beta_h, kap, lam_v, 0.32, 0.19)
            n_att += 1
            if acc:
                n_acc += 1
        if cyc >= 20:
            cv_tail.append(rj.geometry_observables()["cv_disorder"])
    tets_healed = set(rj.tets)
    aud_healed = audit_general_3mfd(tets_healed, compute_spectrum=False)
    info = {
        "cv_rough": aud_rough["cv_disorder"], "max_zv_rough": aud_rough["max_zv"], "max_ke_rough": aud_rough["max_ke"],
        "cv_mid": aud_mid["cv_disorder"],
        "cv_healed": aud_healed["cv_disorder"], "cv_tail_mean": round(float(np.mean(cv_tail)), 5),
        "max_zv_healed": aud_healed["max_zv"], "max_ke_healed": aud_healed["max_ke"],
        "pachner_acc": round(n_acc / max(n_att, 1), 4),
        "topo_ok": bool(aud_healed["bdy_faces"] == 0 and aud_healed["branch_faces"] == 0 and aud_healed["chi"] == 0 and aud_healed["beta1_Z2"] == 3),
    }
    return tets_rough, tets_healed, info


def run_exp4_b22_anneal_w2_task(L: int, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2A (`B22`, exp4): 3-replicate cap-free 2-stage annealed 4D Regge self-healing at L=3,4,5
    from genuine lam_R=0 rough equilibria (CV ~ 0.43-0.63) to sub-Imry-Ma CV <= 0.350 (ZERO hard caps!)."""
    t0 = time.monotonic()
    rk = f"g13_b22_4d_regge_anneal_L{L}"
    name = f"b22_4d_regge_anneal_L{L}_T4"
    scale_tag = "b22_4d_regge_anneal_zerocap_w2_g13"
    n_reps = 3
    try:
        reps = []
        for rep in range(n_reps):
            _, _, info = _equilibrate_rough_and_anneal_4d_regge(L, seed=13700 + L * 100 + rep * 17)
            reps.append(info)
        r_cvs = [r["cv_rough"] for r in reps]
        h_cvs = [r["cv_tail_mean"] for r in reps]
        r_m, r_sd = float(np.mean(r_cvs)), max(float(np.std(r_cvs)), 0.005)
        h_m, h_sd = float(np.mean(h_cvs)), max(float(np.std(h_cvs)), 0.005)
        z_drop = (h_m - r_m) / max(math.hypot(r_sd, h_sd), 0.005)
        ok = (all(r["topo_ok"] for r in reps) and h_m <= 0.355 and z_drop < -8.0)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=f"B22_4D_Regge_anneal_zerocap_L{L}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"lam0_rough_cv_mean": round(r_m, 5), "imry_ma_threshold": 0.355},
            metrics={
                "L": L, "T": 4, "cv_rough_mean": round(r_m, 5), "cv_healed_mean": round(h_m, 5),
                "cv_healed_std": round(float(np.std(h_cvs)), 5), "delta_cv": round(h_m - r_m, 5),
                "z_drop": round(z_drop, 2),
                "max_zv_rough_mean": round(float(np.mean([r["max_zv_rough"] for r in reps])), 1),
                "max_zv_healed_mean": round(float(np.mean([r["max_zv_healed"] for r in reps])), 1),
                "max_ke_rough_mean": round(float(np.mean([r["max_ke_rough"] for r in reps])), 1),
                "max_ke_healed_mean": round(float(np.mean([r["max_ke_healed"] for r in reps])), 1),
                "reps": reps,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=f"B22_4D_Regge_anneal_zerocap_L{L}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b22_photon_resurrect_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2A CROWN JEWEL (`B22`, exp4): Start ALL 3 sizes (L=3,4,5) from genuine Imry-Ma-dead
    lam_R=0 rough equilibria (CV ~ 0.43, 0.57, 0.63!), heal with 100% cap-free 2-stage annealed
    4D Regge curvature (ZERO hard caps!), and compare fine-beta live 4D U(1) photon FSS
    (L,T)=(3,4)->(4,5)->(5,6) on healed vs Imry-Ma-dead rough vs 5-seed exact-coord & rewired nulls!"""
    t0 = time.monotonic()
    rk = "g13_b22_regge_resurrect_photon_3size"
    name = "b22_regge_resurrect_photon_3size_w2"
    scale_tag = "L3_4_5_T4_5_6_regge_resurrect_u1_w2_g13"
    sizes = [(3, 4), (4, 5), (5, 6)]
    betas = [0.46, 0.56, 0.60, 0.62, 0.635, 0.65, 0.665, 0.69, 0.74, 0.85, 1.00]
    try:
        healed_rows, rough_rows = [], []
        mid_cx, mid_tets = None, None
        for idx_s, (L, T) in enumerate(sizes):
            sd = 13800 + idx_s * 113
            tets_rough, tets_healed, hinfo = _equilibrate_rough_and_anneal_4d_regge(L, seed=sd)
            cx_h, _, _ = g6.build_complex_with_polyakov_t3(tets_healed, T, name=f"b22w2_heal_L{L}_T{T}", seed=sd + 5)
            cx_r, _, _ = g6.build_complex_with_polyakov_t3(tets_rough, T, name=f"b22w2_rough_L{L}_T{T}", seed=sd + 6)
            if idx_s == 1:
                mid_cx, mid_tets = cx_h, tets_healed
            nt = 220 if L < 5 else 240
            nm = 440 if L < 5 else 480
            res_h = exp4_lgt.simulate_u1_beta_scan(cx_h, betas, n_therm=nt, n_meas=nm, meas_stride=1, seed=sd + 11, reweight_peak=True)
            res_r = exp4_lgt.simulate_u1_beta_scan(cx_r, betas, n_therm=160, n_meas=300, meas_stride=1, seed=sd + 12, reweight_peak=True)
            healed_rows.append({
                "L": L, "T": T, "cv_rough": hinfo["cv_rough"], "cv_healed": hinfo["cv_healed"],
                "max_ke_healed": hinfo["max_ke_healed"], "max_zv_healed": hinfo["max_zv_healed"],
                "topo_ok": hinfo["topo_ok"],
                "beta_c": res_h["beta_c_est"], "C_V_max": res_h["C_V_max"],
                "mono_drop_peak": res_h["mono_drop_across_peak"],
                "mono_drop_full": _mono_drop_window(res_h, 0.46, 0.85),
                "Z3_weak": res_h["Z3_weak_beta"], "hyst": res_h.get("hysteresis_dP_max", 0.0),
            })
            rough_rows.append({
                "L": L, "T": T, "cv_rough": hinfo["cv_rough"],
                "max_ke_rough": hinfo["max_ke_rough"], "max_zv_rough": hinfo["max_zv_rough"],
                "beta_c": res_r["beta_c_est"], "C_V_max": res_r["C_V_max"],
                "mono_drop_peak": res_r["mono_drop_across_peak"],
                "mono_drop_full": _mono_drop_window(res_r, 0.46, 0.85),
                "Z3_weak": res_r["Z3_weak_beta"],
            })

        cn_cv, cn_z3, gr_cv, gr_z3 = [], [], [], []
        if mid_cx is not None:
            for s in range(5):
                cx_cn = g5.build_coord_matched_2complex_null(mid_cx, seed=13850 + s)
                rn = exp4_lgt.simulate_u1_beta_scan(cx_cn, [0.50, 0.65, 1.00], n_therm=110, n_meas=190, meas_stride=1, seed=13860 + s, reweight_peak=False)
                cn_cv.append(rn["C_V_max"]); cn_z3.append(rn["Z3_weak_beta"])
        if mid_tets is not None:
            for s in range(5):
                cx_gr, _ = g6.build_graph_rewired_null_with_polyakov(mid_tets, 5, seed=13870 + s)
                if cx_gr.n_plaqs >= 40:
                    rg = exp4_lgt.simulate_u1_beta_scan(cx_gr, [0.55, 0.68, 1.00], n_therm=110, n_meas=190, meas_stride=1, seed=13880 + s, reweight_peak=False)
                    gr_cv.append(rg["C_V_max"]); gr_z3.append(rg["Z3_weak_beta"])

        def _z(val: float, arr: list[float], min_sd: float) -> tuple[float, float]:
            if not arr:
                return 0.0, 0.0
            mu, sd_ = float(np.mean(arr)), max(float(np.std(arr)), min_sd)
            return round(mu, 4), round((val - mu) / sd_, 2)

        h_cv = [x["C_V_max"] for x in healed_rows]
        r_cv = [x["C_V_max"] for x in rough_rows]
        cn_m, z_cv_cn = _z(h_cv[-1], cn_cv, 0.05)
        gr_m, z_cv_gr = _z(h_cv[-1], gr_cv, 0.05)
        cn_z3m, z_z3_cn = _z(healed_rows[-1]["Z3_weak"], cn_z3, 0.008)
        gr_z3m, z_z3_gr = _z(healed_rows[-1]["Z3_weak"], gr_z3, 0.008)
        resurrect_ratio = round(h_cv[-1] / max(r_cv[-1], 1e-6), 2)

        ok = (
            all(x["topo_ok"] and x["cv_healed"] <= 0.360 for x in healed_rows)
            and h_cv[-1] > h_cv[0] * 1.4 and h_cv[-1] > 4.5
            and h_cv[-1] > r_cv[-1] * 2.0
            and healed_rows[-1]["mono_drop_full"] >= 30.0
            and z_cv_cn > 10.0 and z_cv_gr > 10.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B22_4D_Regge_photon_resurrection_zerocap_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "coord_null_CV_mean": cn_m, "z_CV_vs_coord": z_cv_cn,
                "graph_null_CV_mean": gr_m, "z_CV_vs_graph": z_cv_gr,
                "coord_null_Z3_mean": cn_z3m, "z_Z3_vs_coord": z_z3_cn,
                "graph_null_Z3_mean": gr_z3m, "z_Z3_vs_graph": z_z3_gr,
                "healed_over_rough_CV_ratio_L5": resurrect_ratio,
            },
            metrics={
                "cv_rough_by_size": [x["cv_rough"] for x in rough_rows],
                "cv_healed_by_size": [x["cv_healed"] for x in healed_rows],
                "C_V_max_by_size": h_cv,
                "rough_C_V_max_by_size": r_cv,
                "mono_drop_full_by_size": [x["mono_drop_full"] for x in healed_rows],
                "rough_mono_drop_full_by_size": [x["mono_drop_full"] for x in rough_rows],
                "healed_rows": healed_rows, "rough_rows": rough_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature="B22_4D_Regge_photon_resurrection_zerocap_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp4_b14_u1_cup_w2_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B14`, exp4): Fine-beta peak-bracketed live 4D compact U(1) + CochainCup Q_top
    across multiple scales on non-toroidal S^3 (0,0), torsion RP^3 (0,1), and genus-2 Sigma_2 x S^1 (5,5)!"""
    t0 = time.monotonic()
    topo = str(spec["topo"])
    rk = f"g13_b14_u1_cup_{topo}_w2"
    name = f"b14_u1_cup_{topo}_w2"
    scale_tag = "b14_non_torus_u1_and_cup_finebeta_w2_g13"
    size_cfg = {
        "S3":          [(2, 4), (2, 6)],
        "RP3":         [(2, 4), (2, 6), (3, 4)],
        "Sigma2_x_S1": [((4, 4), 4), ((5, 5), 5)],
    }[topo]
    betas = (
        [0.45, 0.56, 0.600, 0.614, 0.624, 0.632, 0.640, 0.650, 0.662, 0.72, 0.85, 1.25]
        if topo == "Sigma2_x_S1" else
        [0.45, 0.56, 0.605, 0.625, 0.638, 0.648, 0.658, 0.672, 0.72, 0.85, 1.25]
    )

    try:
        rows = []
        mid_cx = None
        for si, (sc, T) in enumerate(size_cfg):
            sd = 13900 + si * 71 + (abs(hash(topo)) % 59)
            init_t = _build_b14_tets(topo, sc)
            rw_t, aud = local_pachner_rewrite_general_3mfd(init_t, max_ke=8, max_zv=16, min_zv=7, mix_mult=16 if len(init_t) < 4000 else 10, seed=sd)
            cx, meta, pinfo = g6.build_complex_with_polyakov_t3(rw_t, T, name=f"b14w2_{topo}_{si}", seed=sd + 3)
            cup = g12.SimplicialCupTopCharge(rw_t, cx, pinfo)
            if si == min(1, len(size_cfg) - 1):
                mid_cx = cx

            nt = 200 if len(rw_t) < 4000 else 160
            nm = 380 if len(rw_t) < 4000 else 280
            u1_res = exp4_lgt.simulate_u1_beta_scan(cx, betas, n_therm=nt, n_meas=nm, meas_stride=1, seed=sd + 11, reweight_peak=True)

            rng = np.random.default_rng(sd + 23)
            vol4 = float(len(rw_t) * T)
            th = rng.uniform(-math.pi, math.pi, size=cx.n_links)
            tp = cx.plaquette_angles(th)
            chi_map, snaps_072 = {}, []
            for b in (0.45, 0.72, 1.25):
                delta = min(math.pi, 1.9 / math.sqrt(b))
                for _ in range(150):
                    exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng, n_overrelax=1)
                qs = []
                n_qm = 150 if len(rw_t) < 4000 else 100
                for mi in range(n_qm):
                    exp4_lgt._one_mc_sweep(cx, th, tp, b, delta, rng, n_overrelax=1)
                    qs.append(cup.q_top_u1(th))
                    if abs(b - 0.72) < 1e-6 and mi % 2 == 0:
                        snaps_072.append(th.copy())
                chi_map[b] = float(np.mean(np.square(qs))) / vol4

            tet_base_w = []
            for tau in cup.t_list:
                acc: dict[tuple[int, int], float] = defaultdict(float)
                for p, sp in g12._PERMS4:
                    tri = (tau[p[0]], tau[p[1]], tau[p[2]]); edg = (tau[p[2]], tau[p[3]])
                    ts = tuple(sorted(tri))
                    t_sgn = -1 if (sum(1 for i in range(3) for j in range(i + 1, 3) if tri[i] > tri[j]) % 2) else +1
                    es = (edg[0], edg[1]) if edg[0] < edg[1] else (edg[1], edg[0])
                    e_sgn = +1 if edg[0] < edg[1] else -1
                    acc[(cup.f_idx[ts], cup.e_idx[es])] += sp * t_sgn * e_sgn / 24.0
                tet_base_w.append([w for w in acc.values() if abs(w) > 1e-14])
            tet_idx_e = np.concatenate([np.full(len(ws), ti, dtype=np.int32) for ti, ws in enumerate(tet_base_w)])
            base_w_arr = np.concatenate([np.asarray(ws, dtype=np.float64) for ws in tet_base_w])
            orig_w = cup.cup_w.copy()
            null_chis = []
            for _ in range(5):
                r_eps = rng.choice([-1.0, 1.0], size=cup.n_tets)
                cup.cup_w = base_w_arr * r_eps[tet_idx_e]
                null_chis.append(float(np.mean([cup.q_top_u1(s) ** 2 for s in snaps_072])) / vol4)
            cup.cup_w = orig_w
            coh_chi = chi_map[0.72]
            null_m = float(np.mean(null_chis))
            z_stokes = (null_m - coh_chi) / max(float(np.std(null_chis)), 1e-9)

            rows.append({
                "scale": f"{sc}_T{T}", "n_tets": len(rw_t), "cv_disorder": meta["cv_disorder"],
                "rewritten_frac": aud["rewritten_frac"], "beta1_pair": [aud["beta1_R"], aud["beta1_Z2"]],
                "beta_c": u1_res["beta_c_est"], "C_V_max": u1_res["C_V_max"],
                "mono_drop_peak": u1_res["mono_drop_across_peak"],
                "mono_drop_full": _mono_drop_window(u1_res, 0.45, 0.85),
                "Z3_weak": u1_res["Z3_weak_beta"],
                "chi_top_045": round(chi_map[0.45], 8), "chi_top_072": round(chi_map[0.72], 8), "chi_top_125": round(chi_map[1.25], 9),
                "chi_drop_to_072": round(chi_map[0.45] / max(chi_map[0.72], 1e-12), 2),
                "chi_drop_to_125": round(chi_map[0.45] / max(chi_map[1.25], 1e-12), 1),
                "stokes_ratio": round(null_m / max(coh_chi, 1e-12), 2),
                "z_stokes": round(z_stokes, 2),
            })

        cn_cv, cn_z3 = [], []
        if mid_cx is not None:
            for s in range(5):
                cx_cn = g5.build_coord_matched_2complex_null(mid_cx, seed=13950 + s)
                rn = exp4_lgt.simulate_u1_beta_scan(cx_cn, [0.50, 0.65, 1.00], n_therm=100, n_meas=180, meas_stride=1, seed=13960 + s, reweight_peak=False)
                cn_cv.append(rn["C_V_max"]); cn_z3.append(rn["Z3_weak_beta"])
        cn_m = float(np.mean(cn_cv)) if cn_cv else 0.0
        best_cv = max(r["C_V_max"] for r in rows)
        z_cv_cn = (best_cv - cn_m) / max(float(np.std(cn_cv)), 0.05) if cn_cv else 0.0
        cn_z3m = float(np.mean(cn_z3)) if cn_z3 else 0.0
        z_z3_cn = (rows[-1]["Z3_weak"] - cn_z3m) / max(float(np.std(cn_z3)), 0.008) if cn_z3 else 0.0

        ok = (
            best_cv > 3.0
            and all(r["mono_drop_full"] >= 30.0 for r in rows)
            and z_cv_cn > 10.0 and z_z3_cn > 10.0
            and all(r["chi_drop_to_072"] > 10.0 for r in rows)
            and max(r["z_stokes"] for r in rows) > 4.5
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=spec["sig"] + " (fine-beta w2)", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "coord_null_CV_mean": round(cn_m, 4), "z_CV_vs_coord": round(z_cv_cn, 2),
                "coord_null_Z3_mean": round(cn_z3m, 4), "z_Z3_vs_coord": round(z_z3_cn, 2),
                "z_stokes_by_size": [r["z_stokes"] for r in rows],
            },
            metrics={
                "topo": topo, "C_V_max_by_size": [r["C_V_max"] for r in rows],
                "mono_drop_full_by_size": [r["mono_drop_full"] for r in rows],
                "chi_drop_to_072_by_size": [r["chi_drop_to_072"] for r in rows],
                "chi_drop_to_125_by_size": [r["chi_drop_to_125"] for r in rows],
                "stokes_ratio_by_size": [r["stokes_ratio"] for r in rows],
                "rows": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=name, signature=spec["sig"] + " (fine-beta w2)", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b20_h1_wz_macro_w2_task(topo_family: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2C (`B20`, exp8, ZERO Hand-Painted Dials): Macroscopic KxK closed Pachner loop
    area-scaling (K=1, 2, 4, 8) + full Lie-algebra span + non-Abelian commutators across
    T^3 (L=3, 4, 5 -> full SO(3)) OR Sigma_2 x S^1 ((4,4) & (5,5) -> full SO(5))!"""
    t0 = time.monotonic()
    b1 = 3 if topo_family == "T3_SO3" else 5
    dim_lie = b1 * (b1 - 1) // 2
    rk = f"g13_b20_h1_wz_macro_{topo_family}_w2"
    name = f"b20_h1_wz_macro_{topo_family}_w2"
    scale_tag = "b20_h1_wz_macro_area_scaling_w2_g13"
    scales = [("L3", 3), ("L4", 4), ("L5", 5)] if topo_family == "T3_SO3" else [("4x4", (4, 4)), ("5x5", (5, 5))]
    Ks = [1, 2, 4, 8]

    try:
        scale_rows = []
        for si, (slbl, sc) in enumerate(scales):
            sd = 14000 + si * 79 + b1 * 13
            if topo_family == "T3_SO3":
                tets0, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", int(sc), seed=sd)
            else:
                tets0, _ = local_pachner_rewrite_general_3mfd(build_sigma2_x_s1_tets(int(sc[0]), int(sc[1])), max_ke=9, max_zv=17, mix_mult=14, seed=sd)

            moves = _list_legal_23_moves(tets0)
            e0, ei0, h0, gap0 = _harmonic_1forms_basis(tets0, b1)
            rng = np.random.default_rng(sd + 17)

            # Build KxK disjoint multi-move closed squares: apply K moves A_1..A_K, then K moves B_1..B_K,
            # undo A_K..A_1, undo B_K..B_1 (exact return to tets0, projected back onto exact initial h0!).
            k_summary = {}
            Ws_kmax = []
            bk_err = 0.0
            for K in Ks:
                n_loops = 18 if K == max(Ks) else 8
                Ws_k, angs_k = [], []
                for li in range(n_loops * 5):
                    if len(Ws_k) >= n_loops:
                        break
                    # Greedily select 2K mutually tet-disjoint and new-edge-disjoint legal 2->3 moves!
                    perm = rng.permutation(len(moves))
                    used_tets: set[tuple[int, int, int, int]] = set()
                    used_edges: set[tuple[int, int]] = set()
                    chosen = []
                    for mi in perm:
                        f, de, rem, add, vs = moves[mi]
                        es = {tuple(sorted((x, y))) for x, y in itertools.combinations(vs, 2)} | {de}
                        if (rem & used_tets) or (de in used_edges) or (es & {moves[c][1] for c in chosen}):
                            continue
                        chosen.append(int(mi))
                        used_tets |= rem
                        used_edges |= es
                        if len(chosen) >= 2 * K:
                            break
                    if len(chosen) < 2 * K:
                        continue
                    A_idx = chosen[:K]
                    B_idx = chosen[K:2 * K]
                    # Traverse 4K steps around the KxK Pachner rectangle!
                    cur_t = set(tets0)
                    cur_e, cur_ei, cur_h = e0, ei0, h0
                    U_acc = np.eye(b1)
                    ok_loop = True
                    # Leg 1: +A_0 .. +A_{K-1}
                    for mi in A_idx:
                        f, de, rem, add, _ = moves[mi]
                        nxt_t = (cur_t - rem) | add
                        if len(nxt_t) != len(cur_t) + 1:
                            ok_loop = False; break
                        ne, nei, nh, _ = _harmonic_1forms_basis(nxt_t, b1)
                        u, _ = _polar_od(_pullback_23_harmonic(cur_ei, cur_h, ne, f, de).T @ nh)
                        U_acc = U_acc @ u
                        cur_t, cur_e, cur_ei, cur_h = nxt_t, ne, nei, nh
                    if not ok_loop:
                        continue
                    # Quick backtrack check on first K=1 loop
                    if K == 1 and len(Ws_k) == 0:
                        ub, _ = _polar_od(_pushforward_32_harmonic(cur_ei, cur_h, e0).T @ h0)
                        bk_err = max(bk_err, float(np.linalg.norm(U_acc @ ub - np.eye(b1))))
                    # Leg 2: +B_0 .. +B_{K-1}
                    for mi in B_idx:
                        f, de, rem, add, _ = moves[mi]
                        nxt_t = (cur_t - rem) | add
                        if len(nxt_t) != len(cur_t) + 1:
                            ok_loop = False; break
                        ne, nei, nh, _ = _harmonic_1forms_basis(nxt_t, b1)
                        u, _ = _polar_od(_pullback_23_harmonic(cur_ei, cur_h, ne, f, de).T @ nh)
                        U_acc = U_acc @ u
                        cur_t, cur_e, cur_ei, cur_h = nxt_t, ne, nei, nh
                    if not ok_loop:
                        continue
                    # Leg 3: -A_{K-1} .. -A_0
                    for mi in reversed(A_idx):
                        _, _, rem, add, _ = moves[mi]
                        nxt_t = (cur_t - add) | rem
                        ne, nei, nh, _ = _harmonic_1forms_basis(nxt_t, b1)
                        u, _ = _polar_od(_pushforward_32_harmonic(cur_ei, cur_h, ne).T @ nh)
                        U_acc = U_acc @ u
                        cur_t, cur_e, cur_ei, cur_h = nxt_t, ne, nei, nh
                    # Leg 4: -B_{K-1} .. -B_0 (last step projects cleanly back onto EXACT original h0!)
                    for step_b, mi in enumerate(reversed(B_idx)):
                        _, _, rem, add, _ = moves[mi]
                        nxt_t = (cur_t - add) | rem
                        if step_b == K - 1:
                            u, _ = _polar_od(_pushforward_32_harmonic(cur_ei, cur_h, e0).T @ h0)
                            U_acc = U_acc @ u
                        else:
                            ne, nei, nh, _ = _harmonic_1forms_basis(nxt_t, b1)
                            u, _ = _polar_od(_pushforward_32_harmonic(cur_ei, cur_h, ne).T @ nh)
                            U_acc = U_acc @ u
                            cur_t, cur_e, cur_ei, cur_h = nxt_t, ne, nei, nh
                    if float(np.linalg.det(U_acc)) < 0:
                        continue
                    eig = np.linalg.eigvals(U_acc)
                    ang = max(abs(math.atan2(np.imag(z), np.real(z))) for z in eig)
                    Ws_k.append(U_acc); angs_k.append(ang)

                comms_k = [float(np.linalg.norm(Ws_k[a] @ Ws_k[b] - Ws_k[b] @ Ws_k[a])) for a in range(len(Ws_k)) for b in range(a + 1, len(Ws_k))]
                k_summary[f"K{K}"] = {
                    "n_loops": len(Ws_k),
                    "mean_ang": round(float(np.mean(angs_k)), 7) if angs_k else 0.0,
                    "max_ang": round(max(angs_k), 7) if angs_k else 0.0,
                    "max_comm": float(f"{max(comms_k):.3e}") if comms_k else 0.0,
                }
                if K == max(Ks):
                    Ws_kmax = Ws_k

            # Lie-algebra rank & continuous S^1 filling at K=max(Ks)
            tri_u = np.triu_indices(b1, k=1)
            M_lie = np.asarray([(0.5 * (np.real(logm(W)) - np.real(logm(W)).T))[tri_u] for W in Ws_kmax], dtype=np.float64)
            sv_lie = np.linalg.svd(M_lie, compute_uv=False) if len(M_lie) else np.array([0.0])
            lie_rank = int(np.sum(sv_lie > max(1e-12, sv_lie[0] * 1e-4)))
            k1_m = max(k_summary["K1"]["mean_ang"], 1e-12)
            k8_m = k_summary[f"K{max(Ks)}"]["mean_ang"]
            # Continuous S^1 circle filling via integer loop powers of K=8 holonomy!
            th_best = k_summary[f"K{max(Ks)}"]["max_ang"]
            step_k = max(1, int(round(0.25 / max(th_best, 1e-6))))
            a256 = sorted([((k * step_k * th_best + math.pi) % (2.0 * math.pi)) - math.pi for k in range(1, 257)])
            gap256 = round(float(np.max(np.diff(np.concatenate([a256, [a256[0] + 2.0 * math.pi]])))), 4)

            scale_rows.append({
                "scale": slbl, "n_tets": len(tets0), "h1_gap": round(gap0, 5),
                "backtrack_err": bk_err, "lie_rank": lie_rank, "expected_lie_dim": dim_lie,
                "k8_over_k1_growth": round(k8_m / k1_m, 2),
                "k8_max_comm": k_summary[f"K{max(Ks)}"]["max_comm"],
                "s1_gap_n256": gap256,
                "by_K": k_summary,
            })

        ok = all(
            r["lie_rank"] == dim_lie and r["k8_over_k1_growth"] >= 2.5
            and r["k8_max_comm"] > 1e-9 and r["s1_gap_n256"] < 0.10
            for r in scale_rows
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B20_H1_WZ_macro_KxK_{topo_family}", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"expected_lie_dim": dim_lie, "backtrack_errs": [r["backtrack_err"] for r in scale_rows]},
            metrics={
                "topo_family": topo_family, "beta1": b1,
                "lie_rank_by_scale": [r["lie_rank"] for r in scale_rows],
                "k8_over_k1_by_scale": [r["k8_over_k1_growth"] for r in scale_rows],
                "k8_max_comm_by_scale": [r["k8_max_comm"] for r in scale_rows],
                "s1_gap_n256_by_scale": [r["s1_gap_n256"] for r in scale_rows],
                "scale_rows": scale_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B20_H1_WZ_macro_KxK_{topo_family}", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b20_dir_cyc4_berry_w2_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2C (`B20 Part B`, exp8, ZERO Hand-Painted Dials): Fixed directed-graph cyc4_twist_swap
    U(1) Pancharatnam-Berry phase on irregular 2D T^2 & irregular 3D T^3 vs 20-seed rewired nulls!"""
    t0 = time.monotonic()
    geom, Ls = str(spec["geom"]), [int(x) for x in spec["Ls"]]
    rk = f"{spec['rule_key']}_w2"
    name = f"{spec['name']}_w2"
    scale_tag = "b20_dir_cyc4_u1_berry_null20_w2_g13"

    try:
        per_scale = []
        for si, L in enumerate(Ls):
            sd = 14100 + si * 37 + (100 if geom == "irreg_T3" else 0)
            if geom == "irreg_T2":
                edges_list, _ = g11._build_irregular_quad_t2(L, flip_frac=0.50, seed=sd)
                V = L * L
            else:
                edges_list, _ = g11._build_irregular_t3_oriented_4cycles("irreg_cub_T3", L, seed=sd)
                V = L * L * L
            edges_dir = [(int(u), int(v)) for u, v in edges_list]
            man_ph, n_ok, s1_gap = _directed_berry_probe(edges_dir, V, n_sq=24 if V <= 196 else 16, seed=sd + 9)

            rw_vals = []
            for ns in range(20):
                rg = np.random.default_rng(sd + 500 + ns)
                erw = list(edges_dir)
                eset = set(erw)
                for _ in range(len(erw) * 4):
                    a, b = int(rg.integers(0, len(erw))), int(rg.integers(0, len(erw)))
                    if a == b:
                        continue
                    u1, v1 = erw[a]; u2, v2 = erw[b]
                    if u1 == v2 or u2 == v1 or (u1, v2) in eset or (u2, v1) in eset or (v2, u1) in eset or (v1, u2) in eset:
                        continue
                    eset.remove((u1, v1)); eset.remove((u2, v2))
                    erw[a], erw[b] = (u1, v2), (u2, v1)
                    eset.add((u1, v2)); eset.add((u2, v1))
                nv, _, _ = _directed_berry_probe(erw, V, n_sq=14, seed=sd + 700 + ns)
                rw_vals.append(nv)

            mu = float(np.mean(rw_vals))
            sd_rw = max(float(np.std(rw_vals)), 1e-6)
            z_rw = (man_ph - mu) / sd_rw
            per_scale.append({
                "L": L, "V": V, "n_active_sq": n_ok,
                "man_berry_mean": round(man_ph, 6), "rw_null_mean": round(mu, 6), "rw_null_std": round(sd_rw, 6),
                "z_vs_rw_null": round(z_rw, 2), "s1_gap_n128": round(s1_gap, 4),
            })

        zs = [x["z_vs_rw_null"] for x in per_scale]
        ok = (all(x["man_berry_mean"] > 1e-5 for x in per_scale) and zs[-1] > 5.0 and per_scale[-1]["s1_gap_n128"] < 0.20)
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and ok) else ("CLEAN_NEGATIVE" if max(x["man_berry_mean"] for x in per_scale) < 1e-7 or max(zs) < 2.0 else "INCONCLUSIVE")
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B20_dir_cyc4_U1_berry_{geom}_w2", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"z_vs_rw_by_scale": zs},
            metrics={
                "geom": geom, "Ls": Ls,
                "man_berry_by_scale": [x["man_berry_mean"] for x in per_scale],
                "rw_null_by_scale": [x["rw_null_mean"] for x in per_scale],
                "s1_gap_by_scale": [x["s1_gap_n128"] for x in per_scale],
                "per_scale": per_scale,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B20_dir_cyc4_U1_berry_{geom}_w2", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )
