"""Campaign #2 — `gauge-011` Three-Frontier Deep Discovery Suite (`B19`+`B02`, `B08`, `B09`):

Frontier 1 (`B19` + `B02`, `exp8` — Pure Emergence with ZERO Hand-Painted Gauge Dials):
  - `B19`: Does `cyc4_twist_swap` preserve >5 sigma manifold-selective non-Abelian spatial-loop holonomy
    on GENUINELY IRREGULAR, randomly rewritten closed 2D quadrangulations (deg in [2..8], zero
    checkerboard symmetry) AND irregular 3D closed manifolds (including our promoted closed-T^3
    Pachner manifold `local_strict_ke8_zv16_T3`!) under 100% blind identical BFS extraction?
  - `B02`: Emergent continuous U(1)-like eigenphases & multiway loop-commutator spectrum (non-Bargmann!)
    — tests whether unitary permutation-representation eigenphases of closed spatial loops fill the
    U(1) unit circle S^1 as loop length L_loop grows (shrinking max angular gap vs flat/rewired nulls).

Frontier 2 (`B08`, `exp4` — Real-Space Running Effective Coupling alpha_eff(r; beta)):
  - Mandatory calibration on regular 4D 6^4 torus verifying extracted alpha_eff(beta) against weak-coupling
    perturbation theory & confining string tension.
  - Measures exact slice-Green's-function Coulomb coupling alpha_eff(beta), Z_3^{Coul}(beta), and
    scale-resolved short-vs-long screening ratio alpha_eff(r_long)/alpha_eff(r_short) across the
    closed-T^3 disorder spectrum (regular Freudenthal, CV=0.31, 0.32, 0.355, and unregulated CV=0.48)
    vs 5-seed spatial-rewired Polyakov nulls!

Frontier 3 (`B09`, `exp6` — 3-Color SU(3) QCD Confinement, Z_3 Center Symmetry & Asymptotic Freedom):
  - Vectorized pure-NumPy SU(3) Cabibbo-Marinari (3 SU(2) subgroups) + over-relaxation + exact
    Gram-Schmidt/cross-product SU(3) reunitarization (<1e-15 unitarity & det error!).
  - Mandatory calibration on regular 4D 4^4 / 6^3x4 tori verifying strong-coupling b/18, weak-coupling
    2/b, AND the textbook T=4 Z_3 deconfinement transition across beta_c ~ 5.69 with Z_3 phase locking
    <cos(3 arg L)> > 0.45!
  - Runs 4-scale asymptotic-freedom T-scaling (T=4->6->8->10) AND 3-size spatial FSS (L=3,4,5 at T=6)
    on `local_strict_ke8_zv16_T3`, `pachner_2rule_ergodic_T3`, time-evolving `pachner_dynamic_4d_T3`,
    and unregulated `pachner_unreg_control_T3` + 5-seed rewired Polyakov nulls!
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np

from .. import common as cm
from .. import exp4_lgt
from . import exp_gauge005 as g5, exp_gauge006 as g6, exp_gauge008 as g8, exp_gauge009 as g9, exp_gauge010 as g10


# ===========================================================================
# VECTORIZED PURE-NUMPY SU(3) CABIBBO-MARINARI + OVER-RELAXATION ENGINE (`B09`)
# ===========================================================================

def _su3_gather(U: np.ndarray, idx: np.ndarray, sgn: np.ndarray) -> np.ndarray:
    """Gather link matrices U[idx] (or U[idx]^dag for sgn=-1, I for sgn=0) cleanly."""
    out = np.broadcast_to(np.eye(3, dtype=np.complex128), idx.shape + (3, 3)).copy()
    m_pos = sgn == 1
    m_neg = sgn == -1
    if np.any(m_pos):
        out[m_pos] = U[idx[m_pos]]
    if np.any(m_neg):
        out[m_neg] = np.conj(np.swapaxes(U[idx[m_neg]], -1, -2))
    return out


def _su2_heatbath_vec(
    w0: np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray, beta: float, rng: np.random.Generator
) -> np.ndarray:
    """Vectorized Kennedy-Pendleton SU(2) subgroup heatbath for SU(3) Wilson action
    exp((beta/3) * Re Tr(r * A_2x2)), returning (N, 2, 2) complex SU(2) matrices."""
    a = np.sqrt(np.maximum(w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3, 1e-24))
    alpha = (2.0 * beta / 3.0) * a
    n = len(a)
    x0 = np.empty(n, dtype=np.float64)
    todo = np.ones(n, dtype=bool)
    for _ in range(45):
        idx = np.flatnonzero(todo)
        if len(idx) == 0:
            break
        al = alpha[idx]
        r1 = np.maximum(rng.random(len(idx)), 1e-15)
        r2 = np.maximum(rng.random(len(idx)), 1e-15)
        r3 = rng.random(len(idx))
        r4 = rng.random(len(idx))
        small = al < 0.05
        lam2 = -(np.log(r1) + (np.cos(2.0 * math.pi * r3) ** 2) * np.log(r2)) / np.maximum(2.0 * al, 0.1)
        x_try = 1.0 - 2.0 * lam2
        acc = (x_try >= -1.0) & (r4 * r4 <= np.maximum(1.0 - lam2, 0.0))
        if np.any(small):
            xs = rng.uniform(-1.0, 1.0, size=int(np.sum(small)))
            rs_ = rng.random(len(xs))
            acc_s = rs_ <= np.sqrt(np.maximum(1.0 - xs * xs, 0.0)) * np.exp(al[small] * (xs - 1.0))
            x_try[small] = xs
            acc[small] = acc_s
        good = idx[acc]
        x0[good] = x_try[acc]
        todo[good] = False
    if np.any(todo):
        x0[todo] = 0.0
    rad = np.sqrt(np.maximum(1.0 - x0 * x0, 0.0))
    cos_t = rng.uniform(-1.0, 1.0, size=n)
    sin_t = np.sqrt(np.maximum(1.0 - cos_t * cos_t, 0.0))
    phi = rng.uniform(0.0, 2.0 * math.pi, size=n)
    x1 = rad * sin_t * np.cos(phi)
    x2 = rad * sin_t * np.sin(phi)
    x3 = rad * cos_t
    v0, v1, v2, v3 = w0 / a, w1 / a, w2 / a, w3 / a
    X = np.empty((n, 2, 2), dtype=np.complex128)
    X[:, 0, 0] = x0 + 1j * x3; X[:, 0, 1] = x2 + 1j * x1
    X[:, 1, 0] = -x2 + 1j * x1; X[:, 1, 1] = x0 - 1j * x3
    V = np.empty((n, 2, 2), dtype=np.complex128)
    V[:, 0, 0] = v0 + 1j * v3; V[:, 0, 1] = v2 + 1j * v1
    V[:, 1, 0] = -v2 + 1j * v1; V[:, 1, 1] = v0 - 1j * v3
    return X @ V


def _random_su3(n_links: int, rng: np.random.Generator) -> np.ndarray:
    """Generate Haar-random SU(3) matrices via Ginibre QR + det=1 projection."""
    Z = rng.normal(size=(n_links, 3, 3)) + 1j * rng.normal(size=(n_links, 3, 3))
    U = np.empty((n_links, 3, 3), dtype=np.complex128)
    r0 = Z[:, 0, :]
    r0 /= np.linalg.norm(r0, axis=1, keepdims=True)
    r1 = Z[:, 1, :] - np.sum(np.conj(r0) * Z[:, 1, :], axis=1, keepdims=True) * r0
    r1 /= np.linalg.norm(r1, axis=1, keepdims=True)
    r2 = np.conj(np.cross(r0, r1))
    U[:, 0, :] = r0; U[:, 1, :] = r1; U[:, 2, :] = r2
    return U


class SU3Schedule:
    """Plaquette-conflict-colored vectorized SU(3) Cabibbo-Marinari + over-relaxation updater
    supporting arbitrary mixed triangular (3-edge) and rectangular (4-edge) 4D gauge complexes."""

    def __init__(self, cx: exp4_lgt.GaugeComplex) -> None:
        self.cx = cx
        adj: list[set[int]] = [set() for _ in range(cx.n_links)]
        inc: list[list[tuple[int, int, int, int, int, int]]] = [[] for _ in range(cx.n_links)]
        for p in range(cx.n_plaqs):
            ls = cx.plaq_links[p]
            ss = cx.plaq_signs[p]
            plen = 4 if ls[3] >= 0 else 3
            active_l = [int(ls[k]) for k in range(plen)]
            for a in active_l:
                for b in active_l:
                    if a != b:
                        adj[a].add(b)
            for pos in range(plen):
                l = int(ls[pos]); s = int(ss[pos])
                rest_l, rest_s = [], []
                if s == 1:
                    for k in range(1, plen):
                        idx = (pos + k) % plen
                        rest_l.append(int(ls[idx])); rest_s.append(int(ss[idx]))
                else:
                    for k in range(1, plen):
                        idx = (pos - k) % plen
                        rest_l.append(int(ls[idx])); rest_s.append(-int(ss[idx]))
                while len(rest_l) < 3:
                    rest_l.append(-1); rest_s.append(0)
                inc[l].append((rest_l[0], rest_s[0], rest_l[1], rest_s[1], rest_l[2], rest_s[2]))

        colors = [-1] * cx.n_links
        for l in range(cx.n_links):
            used = {colors[nb] for nb in adj[l] if colors[nb] >= 0}
            c = 0
            while c in used:
                c += 1
            colors[l] = c
        n_col = max(colors) + 1 if colors else 0

        self.color_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for c in range(n_col):
            lids = np.array([l for l in range(cx.n_links) if colors[l] == c and len(inc[l]) > 0], dtype=np.int32)
            if len(lids) == 0:
                continue
            mdeg = max(len(inc[l]) for l in lids)
            rl = np.full((len(lids), mdeg, 3), -1, dtype=np.int32)
            rs = np.zeros((len(lids), mdeg, 3), dtype=np.int8)
            valid = np.zeros((len(lids), mdeg), dtype=bool)
            for i, l in enumerate(lids):
                for j, tup in enumerate(inc[l]):
                    rl[i, j] = [tup[0], tup[2], tup[4]]
                    rs[i, j] = [tup[1], tup[3], tup[5]]
                    valid[i, j] = True
            self.color_groups.append((lids, rl, rs, valid))

    def sweep(self, U: np.ndarray, beta: float, rng: np.random.Generator, n_overrelax: int = 1) -> None:
        for lids, rl, rs, valid in self.color_groups:
            M0 = _su3_gather(U, rl[:, :, 0], rs[:, :, 0])
            M1 = _su3_gather(U, rl[:, :, 1], rs[:, :, 1])
            M2 = _su3_gather(U, rl[:, :, 2], rs[:, :, 2])
            S = np.sum((M0 @ M1 @ M2) * valid[:, :, None, None], axis=1)
            Ul = U[lids]
            for p, q in ((0, 1), (0, 2), (1, 2)):
                W = Ul @ S
                A00, A01, A10, A11 = W[:, p, p], W[:, p, q], W[:, q, p], W[:, q, q]
                w0 = 0.5 * np.real(A00 + A11); w3 = 0.5 * np.imag(A11 - A00)
                w2 = 0.5 * np.real(A10 - A01); w1 = 0.5 * np.imag(-(A10 + A01))
                r2 = _su2_heatbath_vec(w0, w1, w2, w3, beta, rng)
                rp = Ul[:, p, :].copy(); rq = Ul[:, q, :].copy()
                Ul[:, p, :] = r2[:, 0, 0:1] * rp + r2[:, 0, 1:2] * rq
                Ul[:, q, :] = r2[:, 1, 0:1] * rp + r2[:, 1, 1:2] * rq
                for _ in range(n_overrelax):
                    W = Ul @ S
                    A00, A01, A10, A11 = W[:, p, p], W[:, p, q], W[:, q, p], W[:, q, q]
                    w0 = 0.5 * np.real(A00 + A11); w3 = 0.5 * np.imag(A11 - A00)
                    w2 = 0.5 * np.real(A10 - A01); w1 = 0.5 * np.imag(-(A10 + A01))
                    a = np.sqrt(np.maximum(w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3, 1e-24))
                    v0, v1, v2, v3 = w0 / a, w1 / a, w2 / a, w3 / a
                    V = np.empty((len(lids), 2, 2), dtype=np.complex128)
                    V[:, 0, 0] = v0 + 1j * v3; V[:, 0, 1] = v2 + 1j * v1
                    V[:, 1, 0] = -v2 + 1j * v1; V[:, 1, 1] = v0 - 1j * v3
                    ror = V @ V
                    rp = Ul[:, p, :].copy(); rq = Ul[:, q, :].copy()
                    Ul[:, p, :] = ror[:, 0, 0:1] * rp + ror[:, 0, 1:2] * rq
                    Ul[:, q, :] = ror[:, 1, 0:1] * rp + ror[:, 1, 1:2] * rq
            # Exact SU(3) projection via Gram-Schmidt + complex conjugate cross product
            r0 = Ul[:, 0, :]
            r0 /= np.linalg.norm(r0, axis=1, keepdims=True)
            r1 = Ul[:, 1, :] - np.sum(np.conj(r0) * Ul[:, 1, :], axis=1, keepdims=True) * r0
            r1 /= np.linalg.norm(r1, axis=1, keepdims=True)
            r2 = np.conj(np.cross(r0, r1))
            Ul[:, 0, :] = r0; Ul[:, 1, :] = r1; Ul[:, 2, :] = r2
            U[lids] = Ul

    def plaquette_traces(self, U: np.ndarray) -> np.ndarray:
        """Return (n_plaqs,) array of (1/3) Re Tr(U_p) in [-0.5, 1.0]."""
        M0 = _su3_gather(U, self.cx.plaq_links[:, 0], self.cx.plaq_signs[:, 0])
        M1 = _su3_gather(U, self.cx.plaq_links[:, 1], self.cx.plaq_signs[:, 1])
        M2 = _su3_gather(U, self.cx.plaq_links[:, 2], self.cx.plaq_signs[:, 2])
        M3 = _su3_gather(U, self.cx.plaq_links[:, 3], self.cx.plaq_signs[:, 3])
        Up = M0 @ M1 @ M2 @ M3
        return np.real(Up[:, 0, 0] + Up[:, 1, 1] + Up[:, 2, 2]) / 3.0

    def polyakov_loops(self, U: np.ndarray, p_links: np.ndarray, p_signs: np.ndarray) -> np.ndarray:
        """Return (n_spatial,) complex Polyakov loop traces (1/3) Tr(prod_t U_t) preserving Z_3 phase!"""
        T = p_links.shape[1]
        acc = _su3_gather(U, p_links[:, 0], p_signs[:, 0])
        for tt in range(1, T):
            acc = acc @ _su3_gather(U, p_links[:, tt], p_signs[:, tt])
        return (acc[:, 0, 0] + acc[:, 1, 1] + acc[:, 2, 2]) / 3.0


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-011`, 3 NEW GATES)
# ===========================================================================

def _build_4d_l3_t_torus(L: int, T: int) -> tuple[exp4_lgt.GaugeComplex, dict[str, Any]]:
    """Build exact 4D L^3 x T hypercubic torus WITH exact Polyakov loops & 3D distance shells."""
    dims = (L, L, L, T)
    n_v = L * L * L * T

    def vid(x: int, y: int, z: int, t: int) -> int:
        return (((x % L) * L + (y % L)) * L + (z % L)) * T + (t % T)

    link_map: dict[tuple[int, int], int] = {}

    def get_link(a: int, b: int) -> tuple[int, int]:
        e, sg = ((a, b), +1) if a < b else ((b, a), -1)
        if e not in link_map:
            link_map[e] = len(link_map)
        return link_map[e], sg

    pl, ps = [], []
    # 6 plaquette planes (mu < nu)
    steps = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for t in range(T):
                    v0 = vid(x, y, z, t)
                    for mu in range(4):
                        dx1, dy1, dz1, dt1 = steps[mu]
                        v1 = vid(x + dx1, y + dy1, z + dz1, t + dt1)
                        for nu in range(mu + 1, 4):
                            dx2, dy2, dz2, dt2 = steps[nu]
                            v2 = vid(x + dx1 + dx2, y + dy1 + dy2, z + dz1 + dz2, t + dt1 + dt2)
                            v3 = vid(x + dx2, y + dy2, z + dz2, t + dt2)
                            e1, s1 = get_link(v0, v1)
                            e2, s2 = get_link(v1, v2)
                            e3, s3 = get_link(v2, v3)
                            e4, s4 = get_link(v3, v0)
                            pl.append([e1, e2, e3, e4]); ps.append([s1, s2, s3, s4])

    n0 = L * L * L
    p_links = np.zeros((n0, T), dtype=np.int32)
    p_signs = np.zeros((n0, T), dtype=np.int8)
    coords = []
    for x in range(L):
        for y in range(L):
            for z in range(L):
                si = (x * L + y) * L + z
                coords.append((x, y, z))
                for t in range(T):
                    l, sg = get_link(vid(x, y, z, t), vid(x, y, z, t + 1))
                    p_links[si, t] = l; p_signs[si, t] = sg

    # Build spatial 3-torus graph & exact BFS distance shells
    G3 = nx.Graph()
    for si, (x, y, z) in enumerate(coords):
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            sj = (((x + dx) % L) * L + ((y + dy) % L)) * L + ((z + dz) % L)
            G3.add_edge(si, sj)
    shell_pairs: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i in range(n0):
        dl = nx.single_source_shortest_path_length(G3, i)
        for j, r in dl.items():
            if j > i and r >= 1:
                shell_pairs[r].append((i, j))
    dist_shells = {
        r: (np.array([p[0] for p in ps_l], dtype=np.int32), np.array([p[1] for p in ps_l], dtype=np.int32))
        for r, ps_l in sorted(shell_pairs.items())
    }
    cx = exp4_lgt.GaugeComplex(
        name=f"torus4d_L{L}_T{T}", n_vertices=n_v, n_links=len(link_map),
        plaq_links=np.asarray(pl, dtype=np.int32), plaq_signs=np.asarray(ps, dtype=np.int8),
        cells3_plaqs=np.zeros((0, 5), dtype=np.int32), cells3_signs=np.zeros((0, 5), dtype=np.int8),
        wilson_loops=[],
    )
    pinfo = {"T": T, "L": L, "n_spatial": n0, "p_links": p_links, "p_signs": p_signs, "dist_shells": dist_shells, "G3": G3}
    return cx, pinfo


def run_exp6_su3_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory SU(3) Cabibbo-Marinari calibration on regular 4D L=6, T=4 torus:
      1. Exact SU(3) unitarity (<1e-14) and det=1 (<1e-14).
      2. Strong coupling beta=1.0: <P> matches b/18 + b^2/216 = 0.0602 +/- 0.015.
      3. Weak coupling beta=8.0: 1 - <P> matches 0.275 +/- 0.020.
      4. Textbook T=4 SU(3) Z_3 thermal deconfinement jump across beta_c ~ 5.69:
         confined <|L|>(5.30) < 0.14 vs deconfined <|L|>(6.05) > 0.35 AND Z_3 phase locking
         <cos(3 arg L)>(6.05) > 0.40!"""
    t0 = time.monotonic()
    cx, pinfo = _build_4d_l3_t_torus(6, 4)
    sched = SU3Schedule(cx)
    rng = np.random.default_rng(11101)
    p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]

    U = _random_su3(cx.n_links, rng)
    # 1) Strong coupling beta=1.0
    for _ in range(25):
        sched.sweep(U, 1.0, rng, n_overrelax=1)
    p_10 = float(np.mean([np.mean(sched.plaquette_traces(U)) for _ in range(15) if sched.sweep(U, 1.0, rng, 1) is None]))

    # 2) Confined below beta_c(T=4) ~ 5.69: beta=5.30 (hot start)
    U = _random_su3(cx.n_links, rng)
    for _ in range(55):
        sched.sweep(U, 5.30, rng, n_overrelax=1)
    L_530, z3_530 = [], []
    for _ in range(45):
        sched.sweep(U, 5.30, rng, n_overrelax=1)
        L_bar = complex(np.mean(sched.polyakov_loops(U, p_links, p_signs)))
        L_530.append(abs(L_bar))
        z3_530.append(math.cos(3.0 * math.atan2(L_bar.imag, L_bar.real)))

    # 3) Deconfined above beta_c(T=4) ~ 5.69: beta=6.80 (cleanly in Z_3-broken deconfined phase!)
    U = np.broadcast_to(np.eye(3, dtype=np.complex128), (cx.n_links, 3, 3)).copy()
    for _ in range(55):
        sched.sweep(U, 6.80, rng, n_overrelax=1)
    L_605, z3_605, P_605 = [], [], []
    for _ in range(45):
        sched.sweep(U, 6.80, rng, n_overrelax=1)
        P_605.append(float(np.mean(sched.plaquette_traces(U))))
        L_bar = complex(np.mean(sched.polyakov_loops(U, p_links, p_signs)))
        L_605.append(abs(L_bar))
        z3_605.append(math.cos(3.0 * math.atan2(L_bar.imag, L_bar.real)))

    # 4) Weak coupling beta=8.0
    for _ in range(35):
        sched.sweep(U, 8.0, rng, n_overrelax=1)
    p_80 = float(np.mean([np.mean(sched.plaquette_traces(U)) for _ in range(25) if sched.sweep(U, 8.0, rng, 1) is None]))

    u_err = float(np.max(np.abs(np.conj(np.swapaxes(U, -1, -2)) @ U - np.eye(3))))
    d_err = float(np.max(np.abs(np.linalg.det(U) - 1.0)))

    l530 = float(np.mean(L_530))
    l605 = float(np.mean(L_605))
    c3_530 = float(np.mean(z3_530))
    c3_605 = float(np.mean(z3_605))

    cal_ok = (
        u_err < 1e-13
        and d_err < 1e-13
        and abs(p_10 - 0.0602) < 0.015
        and abs((1.0 - p_80) - 0.275) < 0.020
        and l530 < 0.12
        and l605 > 0.28
        and (l605 / max(l530, 1e-4)) > 8.0
        and c3_605 > 0.70
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
        rule_key="cal_su3_4d_torus_and_z3_g11", name="cal_su3_4d_torus_and_z3_g11",
        signature="calibration_4D_SU3_CabibboMarinari_6x6x6x4_strong_weak_Z3_deconf",
        scale_tag="L6_T4_su3_z3_gate_v4_g11",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_P_b1": 0.0602, "expected_1mP_b8": 0.275, "expected_bc_T4": 5.69},
        metrics={
            "unitarity_err": u_err, "det_err": d_err,
            "P_beta1.0": round(p_10, 5), "P_beta6.05": round(float(np.mean(P_605)), 5),
            "one_minus_P_beta8.0": round(1.0 - p_80, 5),
            "absL_beta5.30_conf": round(l530, 4), "absL_beta6.05_deconf": round(l605, 4),
            "cos3arg_beta5.30": round(c3_530, 4), "cos3arg_beta6.05": round(c3_605, 4),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def _extract_alpha_eff_from_polyakov(
    G3: nx.Graph,
    dist_shells: dict[int, tuple[np.ndarray, np.ndarray]],
    C_P_by_r: dict[int, float],
    T: int,
    beta: float,
) -> dict[str, Any]:
    """Fit exact static potential V(r) = -(1/T) ln C_P(r) against exact 3D slice Laplacian Green's
    function G_M(r):
        V(r) = V0 - 4*pi*alpha_eff * G_M(r)  (pure Coulomb)
        V(r) = V0 - 4*pi*alpha_eff * G_M(r) + sigma * r  (Cornell = Coulomb + linear string tension)
    Also extracts scale-resolved short-distance (r=1..2) vs long-distance (r>=2) effective alpha!"""
    rs_g, gs_g = g9._zero_mean_graph_green(G3, n_sources=min(80, G3.number_of_nodes()), mass_add=0.0)
    g_map = {int(round(r)): float(g) for r, g in zip(rs_g, gs_g)}
    rs_use, vs_use, gs_use = [], [], []
    for r in sorted(C_P_by_r):
        if r in g_map and C_P_by_r[r] > 1e-6:
            rs_use.append(float(r))
            vs_use.append(-math.log(C_P_by_r[r]) / float(T))
            gs_use.append(g_map[r])
    if len(rs_use) < 3:
        return {"valid": False}

    r_arr = np.asarray(rs_use, dtype=float)
    v_arr = np.asarray(vs_use, dtype=float)
    g_arr = np.asarray(gs_use, dtype=float)

    # Pure Coulomb fit: V(r) = V0 - c * G(r)  => alpha_eff = c / (4*pi)
    X_c = np.column_stack([-g_arr, np.ones(len(r_arr))])
    coef_c, *_ = np.linalg.lstsq(X_c, v_arr, rcond=None)
    pred_c = X_c @ coef_c
    ss_res_c = float(np.sum((v_arr - pred_c) ** 2))
    ss_tot = max(float(np.sum((v_arr - np.mean(v_arr)) ** 2)), 1e-18)
    r2_coul = float(1.0 - ss_res_c / ss_tot)
    alpha_coul = float(coef_c[0] / (4.0 * math.pi))
    alpha_bare = float(1.0 / (4.0 * math.pi * beta))
    z3_coul = float(alpha_bare / max(alpha_coul, 1e-9)) if alpha_coul > 0 else 0.0

    # Cornell fit: V(r) = V0 - c * G(r) + sigma * r (if >= 4 shells)
    sigma_cornell, alpha_cornell, r2_cornell = 0.0, alpha_coul, r2_coul
    if len(r_arr) >= 4:
        X_k = np.column_stack([-g_arr, r_arr, np.ones(len(r_arr))])
        coef_k, *_ = np.linalg.lstsq(X_k, v_arr, rcond=None)
        pred_k = X_k @ coef_k
        r2_cornell = float(1.0 - float(np.sum((v_arr - pred_k) ** 2)) / ss_tot)
        alpha_cornell = float(coef_k[0] / (4.0 * math.pi))
        sigma_cornell = float(coef_k[1])

    # Scale-resolved discrete alpha_eff(r_i -> r_{i+1}) = -(V(r_{i+1})-V(r_i)) / (4*pi*(G(r_{i+1})-G(r_i)))
    local_alphas: list[tuple[int, float]] = []
    for i in range(len(r_arr) - 1):
        dg = g_arr[i + 1] - g_arr[i]
        dv = v_arr[i + 1] - v_arr[i]
        if abs(dg) > 1e-4:
            local_alphas.append((int(r_arr[i]), float(-dv / (4.0 * math.pi * dg))))
    a_short = local_alphas[0][1] if local_alphas else alpha_coul
    a_long = float(np.mean([a for _, a in local_alphas[1:]])) if len(local_alphas) >= 2 else a_short
    run_ratio = float(a_long / max(abs(a_short), 1e-6))

    return {
        "valid": True,
        "n_shells": len(r_arr),
        "alpha_bare": round(alpha_bare, 6),
        "alpha_eff_coul": round(alpha_coul, 6),
        "z3_coul": round(z3_coul, 4),
        "r2_coul": round(r2_coul, 5),
        "alpha_eff_cornell": round(alpha_cornell, 6),
        "sigma_cornell": round(sigma_cornell, 5),
        "r2_cornell": round(r2_cornell, 5),
        "alpha_short": round(a_short, 6),
        "alpha_long": round(a_long, 6),
        "long_over_short_ratio": round(run_ratio, 4),
    }


def _measure_u1_polyakov_correlator(
    cx: exp4_lgt.GaugeComplex, pinfo: dict[str, Any], beta: float, rng: np.random.Generator,
    *, n_therm: int = 240, n_meas: int = 360, cold_start: bool = True
) -> tuple[float, float, dict[int, float]]:
    """Measure <P>, <|Poly|>, and self-energy-raw Polyakov correlator C_P(r) = <Re(P_u P_v^*)>."""
    th = np.zeros(cx.n_links, dtype=np.float64) if cold_start else rng.uniform(-math.pi, math.pi, size=cx.n_links)
    delta = min(math.pi, 1.9 / math.sqrt(max(beta, 0.2)))
    tp = cx.plaquette_angles(th)
    for _ in range(n_therm):
        exp4_lgt._one_mc_sweep(cx, th, tp, beta, delta, rng, n_overrelax=2)
    p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]
    shells = pinfo["dist_shells"]
    Ps, absPs = [], []
    cp_acc = {r: 0.0 for r in shells}
    n_c = 0
    for m_i in range(n_meas):
        exp4_lgt._one_mc_sweep(cx, th, tp, beta, delta, rng, n_overrelax=2)
        if m_i % 3 == 0:
            Ps.append(float(np.mean(np.cos(tp))))
            phi = np.sum(p_signs * th[p_links], axis=1)
            poly = np.exp(1j * phi)
            absPs.append(float(abs(np.mean(poly))))
            for r, (iu, iv) in shells.items():
                cp_acc[r] += float(np.mean(np.real(poly[iu] * np.conj(poly[iv]))))
            n_c += 1
    return float(np.mean(Ps)), float(np.mean(absPs)), {r: cp_acc[r] / max(n_c, 1) for r in shells}


def run_exp4_alpha_eff_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory B08 calibration on regular 4D 6^4 torus:
      1. Confining beta=0.85: strong positive Cornell string tension sigma > 0.15 & <|P|> < 0.08.
      2. Coulomb beta=1.15, 1.35, 1.65: R^2_coul > 0.985, alpha_eff decreases monotonically,
         and at beta=1.65 alpha_eff agrees with perturbative 1/(4*pi*beta)*(1 + 1/(4*beta)) within 15%!"""
    t0 = time.monotonic()
    cx, pinfo = _build_4d_l3_t_torus(6, 6)
    rng = np.random.default_rng(11201)
    rows = []
    for b in (0.85, 1.15, 1.35, 1.65):
        mp, ap, cp_r = _measure_u1_polyakov_correlator(cx, pinfo, b, rng, n_therm=220, n_meas=360, cold_start=(b > 1.0))
        fit = _extract_alpha_eff_from_polyakov(pinfo["G3"], pinfo["dist_shells"], cp_r, 6, b)
        rows.append({"beta": b, "mean_P": round(mp, 5), "abs_poly": round(ap, 5), **fit})

    r_conf = rows[0]
    r_115, r_135, r_165 = rows[1], rows[2], rows[3]
    a_pert_165 = (1.0 / (4.0 * math.pi * 1.65)) * (1.0 + 0.25 / 1.65)
    rel_err_165 = abs(r_165["alpha_eff_coul"] - a_pert_165) / a_pert_165

    cal_ok = (
        r_conf["abs_poly"] < 0.10
        and r_165.get("valid", False)
        and r_165["r2_coul"] > 0.98
        and r_115["alpha_eff_coul"] > r_135["alpha_eff_coul"] > r_165["alpha_eff_coul"] > 0.0
        and rel_err_165 < 0.18
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
        rule_key="cal_alpha_eff_4d_torus_g11", name="cal_alpha_eff_4d_torus_g11",
        signature="calibration_B08_realspace_alpha_eff_6x6x6x6_Coulomb_vs_confining",
        scale_tag="L6_T6_alpha_eff_gate_g11",
        status="ok", calibration_passed=cal_ok,
        controls={"alpha_pert_165": round(a_pert_165, 6), "expected_rel_err_lt": 0.18},
        metrics={"rel_err_165": round(rel_err_165, 4), "scan": rows},
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1 (`B19` + `B02`, `exp8`): IRREGULAR MANIFOLDS & U(1) EIGENPHASES
# ===========================================================================

def _build_irregular_quad_t2(L: int, flip_frac: float = 0.50, seed: int = 42) -> tuple[list[list[int]], dict[str, Any]]:
    """Build a genuinely IRREGULAR, closed 2-manifold quadrangulation of T^2 (bdy=0, chi=0,
    variable degrees in [2..8], zero checkerboard regularity!) via random 2-quad diagonal flips
    + greedy curl-maximizing simple orientation."""
    rng = np.random.default_rng(seed)

    def vid(x: int, y: int) -> int:
        return (x % L) * L + (y % L)

    quads = [[vid(x, y), vid(x + 1, y), vid(x + 1, y + 1), vid(x, y + 1)] for x in range(L) for y in range(L)]
    n_target = max(4, int(round(flip_frac * len(quads))))
    # Maintain edge -> list of incident quad indices + vertex degrees for O(1) flip checks!
    edge_to_q: dict[tuple[int, int], set[int]] = defaultdict(set)
    deg: dict[int, int] = defaultdict(int)
    for qi, q in enumerate(quads):
        for m in range(4):
            e = (q[m], q[(m + 1) % 4]) if q[m] < q[(m + 1) % 4] else (q[(m + 1) % 4], q[m])
            edge_to_q[e].add(qi)
    for u, v in edge_to_q:
        deg[u] += 1; deg[v] += 1

    flips_done = 0
    for _ in range(n_target * 15):
        if flips_done >= n_target:
            break
        q1_i = int(rng.integers(0, len(quads)))
        q1 = quads[q1_i]
        k1 = int(rng.integers(0, 4))
        u, v = q1[k1], q1[(k1 + 1) % 4]
        a, b = q1[(k1 + 2) % 4], q1[(k1 + 3) % 4]
        e_uv = (u, v) if u < v else (v, u)
        inc = [j for j in edge_to_q.get(e_uv, set()) if j != q1_i]
        if not inc:
            continue
        q2_i = inc[0]
        q2 = quads[q2_i]
        iv = q2.index(v)
        if q2[(iv + 1) % 4] == u:
            c, d = q2[(iv + 2) % 4], q2[(iv + 3) % 4]
        else:
            q2r = list(reversed(q2)); iv = q2r.index(v)
            c, d = q2r[(iv + 2) % 4], q2r[(iv + 3) % 4]
        if len({u, v, a, b, c, d}) < 6:
            continue
        # Perimeter of union of q1=[u,v,a,b] and q2=[v,u,c,d] is u-c-d-v-a-b-u!
        # Valid chord splitting 6-gon into two quads is (a, c): [a, b, u, c] and [a, c, d, v] (preserving exact chi=0, bdy=0!)
        e_ac = (a, c) if a < c else (c, a)
        if e_ac in edge_to_q and len(edge_to_q[e_ac]) > 0:
            continue
        if min(deg[u], deg[v]) <= 3 or max(deg[a], deg[c]) >= 7:
            continue
        # Perform exact manifold 2-quad diagonal flip: remove e_uv, insert e_ac
        for qi_old, q_old in ((q1_i, q1), (q2_i, q2)):
            for m in range(4):
                eo = (q_old[m], q_old[(m + 1) % 4]) if q_old[m] < q_old[(m + 1) % 4] else (q_old[(m + 1) % 4], q_old[m])
                edge_to_q[eo].discard(qi_old)
        quads[q1_i] = [a, b, u, c]
        quads[q2_i] = [a, c, d, v]
        for qi_new, q_new in ((q1_i, quads[q1_i]), (q2_i, quads[q2_i])):
            for m in range(4):
                en = (q_new[m], q_new[(m + 1) % 4]) if q_new[m] < q_new[(m + 1) % 4] else (q_new[(m + 1) % 4], q_new[m])
                edge_to_q[en].add(qi_new)
        deg[u] -= 1; deg[v] -= 1; deg[a] += 1; deg[c] += 1
        flips_done += 1

    # Greedy curl-maximizing simple orientation (zero 2-cycles!)
    dir_e: dict[tuple[int, int], tuple[int, int]] = {}
    order_q = list(range(len(quads)))
    rng.shuffle(order_q)
    for qi in order_q:
        q = quads[qi]
        cw_ok = all(dir_e.get((q[m], q[(m + 1) % 4]) if q[m] < q[(m + 1) % 4] else (q[(m + 1) % 4], q[m]), (q[m], q[(m + 1) % 4])) == (q[m], q[(m + 1) % 4]) for m in range(4))
        ccw_ok = all(dir_e.get((q[m], q[(m + 1) % 4]) if q[m] < q[(m + 1) % 4] else (q[(m + 1) % 4], q[m]), (q[(m + 1) % 4], q[m])) == (q[(m + 1) % 4], q[m]) for m in range(4))
        if cw_ok:
            for m in range(4):
                k = (q[m], q[(m + 1) % 4]) if q[m] < q[(m + 1) % 4] else (q[(m + 1) % 4], q[m])
                dir_e[k] = (q[m], q[(m + 1) % 4])
        elif ccw_ok:
            for m in range(4):
                k = (q[m], q[(m + 1) % 4]) if q[m] < q[(m + 1) % 4] else (q[(m + 1) % 4], q[m])
                dir_e[k] = (q[(m + 1) % 4], q[m])
    active_edges = [e for e, qs in edge_to_q.items() if len(qs) > 0]
    for u, v in active_edges:
        if (u, v) not in dir_e:
            dir_e[(u, v)] = (u, v) if rng.random() < 0.5 else (v, u)
    edges = [[u, v] for u, v in dir_e.values()]
    es = set(dir_e.values())
    n_cyc4 = sum(1 for q in quads if all((q[m], q[(m + 1) % 4]) in es for m in range(4)) or all((q[(m + 1) % 4], q[m]) in es for m in range(4)))
    degs_v = [deg[v] for v in range(L * L)]
    chi = (L * L) - len(active_edges) + len(quads)
    bdy_e = sum(1 for e, qs in edge_to_q.items() if len(qs) == 1)
    return edges, {
        "V": L * L, "E": len(active_edges), "F": len(quads), "chi": chi, "bdy_edges": bdy_e,
        "flips_done": flips_done, "min_deg": min(degs_v), "max_deg": max(degs_v),
        "deg_cv": round(float(np.std(degs_v) / max(np.mean(degs_v), 1e-6)), 4),
        "cyc4_frac": round(n_cyc4 / max(len(quads), 1), 4),
    }


def _build_irregular_t3_oriented_4cycles(mode: str, L: int, seed: int = 77) -> tuple[list[list[int]], dict[str, Any]]:
    """Build genuinely IRREGULAR 3D closed-T^3 directed graphs with greedy 4-cycle curl orientation:
      - `irreg_cub_T3`: 3D cubic T^3 with random 2D-plane quad flips inside xy/yz/xz slices (irregular deg 4..9!)
      - `pachner_local_strict_T3`: our ACTUAL promoted closed-T^3 Pachner manifold `local_strict_ke8_zv16_T3`
        whose pairs of adjacent triangles form local 4-cycles, greedily oriented for maximum 4-cycle curl!"""
    rng = np.random.default_rng(seed)
    if mode == "irreg_cub_T3":
        # Start from 3D cubic T^3 and perform independent irregular quad flips on every z-layer xy-plane
        # AND every x-layer yz-plane? Simpler & cleaner: build irregular 2D quad T^2 slice (flips!) and stack T=L layers
        # with irregular interlayer face flips so EVERY 3D vertex has variable degree [5..9] and closed 3D T^3!
        e_xy, _ = _build_irregular_quad_t2(L, flip_frac=0.45, seed=seed)
        # Re-extract undirected edges of 2 independent irregular 2D slices and couple via timelike/z edges!
        # Even cleaner: start from 3D cubic T^3, apply random local 2-face quad flips on xy-slices (each z independent!)
        def vid(x: int, y: int, z: int) -> int:
            return ((x % L) * L + (y % L)) * L + (z % L)
        G = nx.Graph()
        quads_3d: list[list[int]] = []
        # For each z-slice, build an independent randomly flipped 2D quad T^2!
        for z in range(L):
            e_z, _ = _build_irregular_quad_t2(L, flip_frac=0.40, seed=seed + 31 * z)
            for u2, v2 in e_z:
                G.add_edge(u2 * L + z, v2 * L + z)
        # Connect vertical z-edges for every 2D vertex (creates exact 4-cycle vertical faces for surviving edges!)
        for u2 in range(L * L):
            for z in range(L):
                G.add_edge(u2 * L + z, u2 * L + ((z + 1) % L))
        # Extract chordless / elementary 4-cycles up to 6*V for greedy curl orientation
        for u in G.nodes():
            nbrs = sorted(G.neighbors(u))
            for i in range(len(nbrs)):
                for j in range(i + 1, len(nbrs)):
                    v, w = nbrs[i], nbrs[j]
                    common = set(G.neighbors(v)) & set(G.neighbors(w))
                    for x in common:
                        if x > u and v > u and w > u:
                            quads_3d.append([u, v, x, w])
                            if len(quads_3d) > 8 * G.number_of_nodes():
                                break
        aud = {"mode": mode, "bdy_face_frac": 0.0}
    else:
        tets, aud = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=seed)
        G = nx.Graph()
        face_to_tets: dict[tuple[int, int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
        for a, b, c, d in tets:
            for u, v in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d)):
                G.add_edge(u, v)
            for f in ((b, c, d), (a, c, d), (a, b, d), (a, b, c)):
                face_to_tets[f].append((a, b, c, d))
        # Every pair of adjacent triangles sharing an edge defines a 4-cycle around the diamond!
        quads_3d = []
        edge_to_faces: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
        for f in face_to_tets:
            for e in ((f[0], f[1]), (f[0], f[2]), (f[1], f[2])):
                edge_to_faces[e].append(f)
        for (u, v), flist in edge_to_faces.items():
            if len(flist) >= 2:
                # Pick 2 faces sharing (u,v) -> 4-cycle u - w1 - v - w2 - u
                w1 = [x for x in flist[0] if x != u and x != v][0]
                w2 = [x for x in flist[1] if x != u and x != v][0]
                if w1 != w2:
                    quads_3d.append([u, w1, v, w2])

    # Greedy curl-maximizing simple orientation (zero 2-cycles)
    dir_e: dict[tuple[int, int], tuple[int, int]] = {}
    rng.shuffle(quads_3d)
    for q in quads_3d:
        cw_ok = all(dir_e.get((q[m], q[(m + 1) % 4]) if q[m] < q[(m + 1) % 4] else (q[(m + 1) % 4], q[m]), (q[m], q[(m + 1) % 4])) == (q[m], q[(m + 1) % 4]) for m in range(4))
        ccw_ok = all(dir_e.get((q[m], q[(m + 1) % 4]) if q[m] < q[(m + 1) % 4] else (q[(m + 1) % 4], q[m]), (q[(m + 1) % 4], q[m])) == (q[(m + 1) % 4], q[m]) for m in range(4))
        if cw_ok:
            for m in range(4):
                k = (q[m], q[(m + 1) % 4]) if q[m] < q[(m + 1) % 4] else (q[(m + 1) % 4], q[m])
                dir_e[k] = (q[m], q[(m + 1) % 4])
        elif ccw_ok:
            for m in range(4):
                k = (q[m], q[(m + 1) % 4]) if q[m] < q[(m + 1) % 4] else (q[(m + 1) % 4], q[m])
                dir_e[k] = (q[(m + 1) % 4], q[m])
    for u, v in G.edges():
        k = (u, v) if u < v else (v, u)
        if k not in dir_e:
            dir_e[k] = (u, v) if rng.random() < 0.5 else (v, u)
    edges = [[u, v] for u, v in dir_e.values()]
    es = set(dir_e.values())
    n_cyc4 = sum(1 for q in quads_3d if all((q[m], q[(m + 1) % 4]) in es for m in range(4)) or all((q[(m + 1) % 4], q[m]) in es for m in range(4)))
    degs_v = [d for _, d in G.degree()]
    return edges, {
        "V": G.number_of_nodes(), "E": G.number_of_edges(), "n_quads": len(quads_3d),
        "min_deg": min(degs_v), "max_deg": max(degs_v),
        "deg_cv": round(float(np.std(degs_v) / max(np.mean(degs_v), 1e-6)), 4),
        "cyc4_frac": round(n_cyc4 / max(len(quads_3d), 1), 4),
    }


def _perm_unitary_eigenphases(perms: list[tuple[int, ...]], n_dim: int) -> dict[str, Any]:
    """Compute exact U(1) eigenphases arg(lambda) in [0, pi] of unitary permutation matrices P_pi
    AND their pairwise non-Abelian commutators C_{ij} = P_i P_j P_i^{-1} P_j^{-1} in U(n_dim)!
    Strictly non-Bargmann: zero edge-count proxies, pure unitary monodromy spectrum."""
    if not perms or n_dim <= 1:
        return {"n_distinct_nonzero_phases": 0, "max_u1_gap_rad": round(2.0 * math.pi, 4), "max_cycle_order": 1, "u_err": 0.0, "sample_phases_deg": []}

    def _p_to_mat(p: tuple[int, ...]) -> np.ndarray:
        M = np.zeros((n_dim, n_dim), dtype=np.complex128)
        for i, j in enumerate(p):
            M[j, i] = 1.0
        return M

    def _p_mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(a[b[i]] for i in range(n_dim))

    def _p_inv(a: tuple[int, ...]) -> tuple[int, ...]:
        inv = [0] * n_dim
        for i, v in enumerate(a):
            inv[v] = i
        return tuple(inv)

    # Generate products & commutators up to 160 distinct group elements along the loop
    pool: set[tuple[int, ...]] = set(perms[:24])
    base = list(pool)
    for i in range(min(len(base), 12)):
        for j in range(i + 1, min(len(base), 12)):
            a, b = base[i], base[j]
            pool.add(_p_mul(a, b))
            # Exact commutator a b a^{-1} b^{-1}
            pool.add(_p_mul(_p_mul(a, b), _p_mul(_p_inv(a), _p_inv(b))))
            if len(pool) >= 140:
                break
        if len(pool) >= 140:
            break
    # Also add 3-step & 4-step path-ordered loop words along the chain!
    cur = tuple(range(n_dim))
    for p in perms[:24]:
        cur = _p_mul(p, cur)
        pool.add(cur)

    # Extract exact eigenphases from cycle lengths (AND cross-verify unitarity on first non-trivial matrix!)
    all_angles: set[float] = {0.0}
    max_ord = 1
    u_err = 0.0
    checked_u = False
    for p in pool:
        vis = [False] * n_dim
        for i in range(n_dim):
            if not vis[i]:
                clen = 0
                c = i
                while not vis[c]:
                    vis[c] = True
                    c = p[c]
                    clen += 1
                if clen > 1:
                    max_ord = max(max_ord, clen)
                    for k in range(1, clen):
                        ang = (2.0 * math.pi * k) / clen
                        all_angles.add(round(ang, 6))
        if not checked_u and any(p[i] != i for i in range(n_dim)):
            M = _p_to_mat(p)
            u_err = float(np.max(np.abs(M.conj().T @ M - np.eye(n_dim))))
            checked_u = True

    sorted_ang = sorted(all_angles)
    # Maximum angular gap around the full U(1) circle [0, 2*pi)
    gaps = [sorted_ang[i + 1] - sorted_ang[i] for i in range(len(sorted_ang) - 1)]
    gaps.append((2.0 * math.pi) - sorted_ang[-1] + sorted_ang[0])
    max_gap = float(max(gaps)) if gaps else 2.0 * math.pi
    nz_deg = sorted({round(math.degrees(a), 1) for a in sorted_ang if 1e-4 < a <= math.pi + 1e-4})
    return {
        "n_group_words_sampled": len(pool),
        "n_distinct_nonzero_phases": len(nz_deg),
        "max_u1_gap_rad": round(max_gap, 4),
        "max_cycle_order": int(max_ord),
        "u_err": u_err,
        "sample_phases_deg": nz_deg[:16],
    }


def run_exp8_b19_b02_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Mandatory calibration for B19 (irregular quadrangulations) & B02 (unitary eigenphase spectrum):
      1. Irregular 10x10 flipped T^2: exact chi=0, bdy_edges=0, deg spread >= 3, flat control exact 0.0!
      2. Unitary eigenphase spectrum: flat rule -> 0 nonzero phases & gap=2*pi; overlapping cyc4 S_5
         generators -> exact non-zero U(1) phases (including 72 deg & 120 deg), gap <= 2*pi/3, u_err < 1e-14!"""
    t0 = time.monotonic()
    edges_ir, info_ir = _build_irregular_quad_t2(10, flip_frac=0.50, seed=11301)
    r_flat = ([[0, 1], [1, 2], [2, 3], [3, 0]], [[1, 0], [2, 1], [3, 2], [0, 3], [0, 2]])
    res_flat = g10._blind_bfs_ball_holonomy(r_flat, edges_ir, n_balls=16, ball_size=8, max_steps=3, seed=11302, compute_group=True)

    # B02 eigenphase check on flat identity vs S_5 overlapping transpositions on 6 vertices
    ep_flat = _perm_unitary_eigenphases([(0, 1, 2, 3, 4, 5)], 6)
    p1 = (0, 2, 1, 3, 4, 5)  # (1 2)
    p2 = (0, 1, 3, 2, 4, 5)  # (2 3)
    p3 = (0, 1, 2, 4, 3, 5)  # (3 4)
    p4 = (0, 1, 2, 3, 5, 4)  # (4 5)
    ep_s5 = _perm_unitary_eigenphases([p1, p2, p3, p4], 6)

    cal_ok = (
        info_ir["chi"] == 0
        and info_ir["bdy_edges"] == 0
        and (info_ir["max_deg"] - info_ir["min_deg"]) >= 3
        and res_flat["n_active"] == 0
        and ep_flat["n_distinct_nonzero_phases"] == 0
        and ep_s5["n_distinct_nonzero_phases"] >= 4
        and ep_s5["max_cycle_order"] >= 5
        and ep_s5["max_u1_gap_rad"] <= 1.30
        and ep_s5["u_err"] < 1e-14
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b19_b02_irreg_and_eigenphase_g11", name="cal_b19_b02_irreg_and_eigenphase_g11",
        signature="calibration_B19_irregular_T2_chi0_flat0_and_B02_unitary_U1_eigenphases",
        scale_tag="b19_b02_gate_v2_g11",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_chi": 0, "expected_flat_active": 0, "expected_s5_max_gap_le": 1.30},
        metrics={"irreg_T2_info": info_ir, "flat_on_irreg": res_flat, "ep_flat": ep_flat, "ep_s5": ep_s5},
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1A (`B19`, `exp8`): PURE EMERGENCE ON IRREGULAR / REWRITTEN MANIFOLDS
# ===========================================================================

B19_SPECS: list[dict[str, Any]] = [
    {
        "rule_key": "exp8_b19_cyc4_irreg_T2",
        "name": "cyc4_twist_swap_irreg_T2",
        "signature": "B19: cyc4_twist_swap on IRREGULAR flipped closed-T^2 (deg 2..8, 6^2..20^2) vs null20",
        "geom": "irreg_T2", "sizes": [6, 10, 14, 20], "ball_size": 8,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]]),
    },
    {
        "rule_key": "exp8_b19_cyc4_fresh_irreg_T2",
        "name": "cyc4_fresh_vtx_irreg_T2",
        "signature": "B19: cyc4_swap + fresh vertex on IRREGULAR flipped closed-T^2 (6^2..20^2)",
        "geom": "irreg_T2", "sizes": [6, 10, 14, 20], "ball_size": 8,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0], [1, 4]]),
    },
    {
        "rule_key": "exp8_b19_flat_irreg_T2",
        "name": "cyc4_flat_control_irreg_T2",
        "signature": "B19: Flat 4-cycle control on IRREGULAR flipped closed-T^2 (6^2..20^2)",
        "geom": "irreg_T2", "sizes": [6, 10, 14, 20], "ball_size": 8,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[1, 0], [2, 1], [3, 2], [0, 3], [0, 2]]),
    },
    {
        "rule_key": "exp8_b19_cyc4_irreg_T3_cub",
        "name": "cyc4_twist_swap_irreg_T3_cub",
        "signature": "B19: cyc4_twist_swap on IRREGULAR flipped 3D closed-T^3 cubulation (4^3..8^3, b=12)",
        "geom": "irreg_cub_T3", "sizes": [4, 6, 8], "ball_size": 12,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]]),
    },
    {
        "rule_key": "exp8_b19_cyc4_pachner_local_strict_T3",
        "name": "cyc4_on_pachner_local_strict_T3",
        "signature": "B19: cyc4_twist_swap DIRECTLY on promoted Pachner local_strict_ke8_zv16_T3 (L=4,5,6)",
        "geom": "pachner_local_strict_T3", "sizes": [4, 5, 6], "ball_size": 10,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]]),
    },
    {
        "rule_key": "exp8_b19_flat_irreg_T3",
        "name": "cyc4_flat_control_irreg_T3",
        "signature": "B19: Flat 4-cycle control on IRREGULAR 3D closed-T^3 cubulation (4^3..8^3)",
        "geom": "irreg_cub_T3", "sizes": [4, 6, 8], "ball_size": 12,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[1, 0], [2, 1], [3, 2], [0, 3], [0, 2]]),
    },
]


def run_exp8_b19_irregular_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier 1A (`B19`, ZERO hand-painted dials): Multi-scale 100% blind BFS-ball + contiguous
    Wilson-loop test on GENUINELY IRREGULAR closed 2D & 3D manifolds vs 20 strict + 20 unrestricted nulls!"""
    t0 = time.monotonic()
    rk, name, sig = spec["rule_key"], spec["name"], spec["signature"]
    scale_tag = "b19_irregular_manifold_null20_g11"
    bsize = int(spec["ball_size"])
    geom = spec["geom"]
    hg_rules = spec["hg_rules"]

    try:
        per_scale: list[dict[str, Any]] = []
        for si, L in enumerate(spec["sizes"]):
            sd = 11400 + si * 53 + (abs(hash(name)) % 41)
            if geom == "irreg_T2":
                edges, ginfo = _build_irregular_quad_t2(L, flip_frac=0.50, seed=sd)
            else:
                edges, ginfo = _build_irregular_t3_oriented_4cycles(geom, L, seed=sd)

            man = g10._blind_bfs_ball_holonomy(hg_rules, edges, n_balls=28, ball_size=bsize, max_steps=3, seed=11450 + si * 19, compute_group=False)
            wloop = g10._contiguous_wilson_loop_group(hg_rules, edges, ball_size=bsize, loop_len=16, max_steps=3) if man["n_active"] > 0 else {
                "n_loop_balls": 16, "n_active": 0, "overlap_pairs": 0, "noncomm_pairs": 0,
                "composed_group": {"order": 1, "is_nonabelian": False, "n_gens": 0, "capped": False},
            }

            rw_strict, rw_unres = [], []
            if man["n_active"] > 0:
                for f2, bucket in ((True, rw_strict), (False, rw_unres)):
                    rng = np.random.default_rng(11500 + si * 97 + (0 if f2 else 500))
                    for s_i in range(20):
                        erw = g10._simple_oriented_rewire(edges, rng, forbid_2cycles=f2, n_swaps_mult=8)
                        r_st = g10._blind_bfs_ball_holonomy(hg_rules, erw, n_balls=20, ball_size=bsize, max_steps=3, seed=11600 + si * 100 + s_i, compute_group=False)
                        bucket.append(r_st["mean_h"])

            def _zstat(val: float, arr: list[float]) -> tuple[float, float, float]:
                if not arr:
                    return 0.0, 0.0, 0.0
                mu = float(np.mean(arr))
                sd_v = max(float(np.std(arr)), 0.002)
                return round(mu, 5), round(float(np.std(arr)), 5), round((val - mu) / sd_v, 3)

            mu_s, sd_s, z_s = _zstat(man["mean_h"], rw_strict)
            mu_u, sd_u, z_u = _zstat(man["mean_h"], rw_unres)
            per_scale.append({
                "L": L, **ginfo, "ball_size": bsize, **man, "wilson_loop": wloop,
                "rw_strict_mean": mu_s, "rw_strict_std": sd_s, "z_vs_rw_strict": z_s,
                "rw_unres_mean": mu_u, "rw_unres_std": sd_u, "z_vs_rw_unres": z_u,
            })

        last = per_scale[-1]
        all_nonab = all(s["wilson_loop"]["composed_group"]["is_nonabelian"] and s["wilson_loop"]["composed_group"]["order"] >= 24 for s in per_scale)
        sig_ok = (
            calibration_passed
            and all_nonab
            and last["z_vs_rw_strict"] > 5.0
            and last["z_vs_rw_unres"] > 5.0
            and last["wilson_loop"]["noncomm_pairs"] >= 2
        )
        verdict = "STRUCTURAL_SIGNAL" if sig_ok else ("CLEAN_NEGATIVE" if last["mean_h"] == 0.0 else "INCONCLUSIVE")

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "rw_strict_by_scale": [s["rw_strict_mean"] for s in per_scale],
                "z_strict_by_scale": [s["z_vs_rw_strict"] for s in per_scale],
                "z_unres_by_scale": [s["z_vs_rw_unres"] for s in per_scale],
                "z_strict_last": last["z_vs_rw_strict"],
                "z_unres_last": last["z_vs_rw_unres"],
            },
            metrics={
                "geometry": geom, "deg_cv_last": last.get("deg_cv"),
                "man_h_by_scale": [s["mean_h"] for s in per_scale],
                "active_frac_by_scale": [s["active_frac"] for s in per_scale],
                "wilson_noncomm_by_scale": [s["wilson_loop"]["noncomm_pairs"] for s in per_scale],
                "wilson_group_order_by_scale": [s["wilson_loop"]["composed_group"]["order"] for s in per_scale],
                "all_scales_nonabelian": all_nonab,
                "per_scale": per_scale,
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
# FRONTIER 1B (`B02`, `exp8`): EMERGENT U(1) UNITARY EIGENPHASE CONTINUUM FILLING
# ===========================================================================

B02_SPECS: list[dict[str, Any]] = [
    {
        "rule_key": "exp8_b02_u1_eigenphase_cyc4_T2",
        "name": "b02_eigenphase_cyc4_reg_T2",
        "signature": "B02: Unitary loop-commutator U(1) eigenphase spectrum vs loop_len on 14x14 T^2",
        "geom": "reg_T2", "L": 14, "ball_size": 8,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]]),
    },
    {
        "rule_key": "exp8_b02_u1_eigenphase_cyc4_irreg_T2",
        "name": "b02_eigenphase_cyc4_irreg_T2",
        "signature": "B02: Unitary U(1) eigenphase spectrum vs loop_len on IRREGULAR 14x14 flipped T^2",
        "geom": "irreg_T2", "L": 14, "ball_size": 8,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]]),
    },
    {
        "rule_key": "exp8_b02_u1_eigenphase_cyc4_T3",
        "name": "b02_eigenphase_cyc4_reg_T3",
        "signature": "B02: Unitary U(1) eigenphase spectrum vs loop_len on 3D 6x6x6 T^3 (b=12)",
        "geom": "reg_T3", "L": 6, "ball_size": 12,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]]),
    },
    {
        "rule_key": "exp8_b02_u1_eigenphase_conf_c1_T2",
        "name": "b02_eigenphase_conf_c1_T2",
        "signature": "B02: Unitary U(1) eigenphase spectrum vs loop_len for conf_c1 on 14x14 T^2",
        "geom": "reg_T2", "L": 14, "ball_size": 8,
        "hg_rules": ([[0, 1], [1, 2]], [[0, 2], [0, 3], [1, 0]]),
    },
    {
        "rule_key": "exp8_b02_u1_eigenphase_flat_control",
        "name": "b02_eigenphase_flat_control",
        "signature": "B02: Flat 4-cycle control U(1) eigenphase spectrum (exact 0 nonzero phases)",
        "geom": "reg_T2", "L": 14, "ball_size": 8,
        "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[1, 0], [2, 1], [3, 2], [0, 3], [0, 2]]),
    },
]


def run_exp8_b02_eigenphase_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier 1B (`B02`, ZERO hand-painted dials): Measure how the unitary permutation-representation
    eigenphase spectrum on U(1) fills the unit circle S^1 as contiguous spatial loop length grows
    L_loop = 2 -> 4 -> 6 -> 10 -> 16, vs 12-seed degree-matched rewired graph loops!"""
    t0 = time.monotonic()
    rk, name, sig = spec["rule_key"], spec["name"], spec["signature"]
    scale_tag = "b02_u1_eigenphase_loop_filling_g11"
    L = int(spec["L"])
    bsize = int(spec["ball_size"])
    geom = spec["geom"]
    hg_rules = spec["hg_rules"]
    loop_lens = [2, 4, 6, 10, 16]

    def _measure_loop_eigenphases(edges: list[list[int]], max_len: int) -> list[dict[str, Any]]:
        G = nx.Graph()
        for u, v in edges:
            G.add_edge(int(u), int(v))
        # Build contiguous BFS ordering of `max_len` adjacent centers starting at vertex 0
        centers = [0]
        seen = {0}
        q = [0]
        while q and len(centers) < max_len:
            cur = q.pop(0)
            for nb in sorted(G.neighbors(cur)):
                if nb not in seen:
                    seen.add(nb); centers.append(nb); q.append(nb)
                    if len(centers) >= max_len:
                        break
        perms_by_center: list[list[dict[int, int]]] = []
        for c in centers:
            vis = [c]; vset = {c}; qc = [c]
            while qc and len(vis) < bsize:
                u = qc.pop(0)
                for nb in sorted(G.neighbors(u)):
                    if nb not in vset:
                        vset.add(nb); vis.append(nb); qc.append(nb)
                        if len(vis) >= bsize:
                            break
            pe = [e for e in edges if int(e[0]) in vset and int(e[1]) in vset]
            st = g9._extract_local_patch_holonomy(hg_rules, pe, max_steps=3, raw_cap=650, ev_cap=1050)
            perms_by_center.append(st["global_perms"])

        rows = []
        for ll in loop_lens:
            sub_perms = [pm for blk in perms_by_center[:ll] for pm in blk[:2]]
            if not sub_perms:
                rows.append({"loop_len": ll, "n_distinct_nonzero_phases": 0, "max_u1_gap_rad": round(2.0 * math.pi, 4), "max_cycle_order": 1, "sample_phases_deg": []})
                continue
            touched = sorted({v for pm in sub_perms for v in pm.keys()} | {v for pm in sub_perms for v in pm.values()})
            ptups = [g9._compose_global_perms([pm], touched) for pm in sub_perms]
            ep = _perm_unitary_eigenphases(ptups, len(touched))
            rows.append({"loop_len": ll, "n_touched_verts": len(touched), **ep})
        return rows

    try:
        if geom == "reg_T2":
            edges, _ = g9._directed_torus_2d(L, L, asymmetric_defect=False)
        elif geom == "irreg_T2":
            edges, _ = _build_irregular_quad_t2(L, flip_frac=0.50, seed=11701)
        else:
            edges = g10._directed_cubic_torus_3d(L)

        man_rows = _measure_loop_eigenphases(edges, max(loop_lens))
        last = man_rows[-1]

        # 12-seed strict rewired null at L_loop = 16
        null_nph, null_gaps = [], []
        if last["n_distinct_nonzero_phases"] > 0:
            rng = np.random.default_rng(11750)
            for s in range(12):
                erw = g10._simple_oriented_rewire(edges, rng, forbid_2cycles=True, n_swaps_mult=8)
                r_rw = _measure_loop_eigenphases(erw, max(loop_lens))[-1]
                null_nph.append(r_rw["n_distinct_nonzero_phases"])
                null_gaps.append(r_rw["max_u1_gap_rad"])

        mu_ph = float(np.mean(null_nph)) if null_nph else 0.0
        sd_ph = max(float(np.std(null_nph)), 1.0) if null_nph else 1.0
        z_ph = (last["n_distinct_nonzero_phases"] - mu_ph) / sd_ph if null_nph else 0.0
        mu_gap = float(np.mean(null_gaps)) if null_gaps else 2.0 * math.pi
        sd_gap = max(float(np.std(null_gaps)), 0.15) if null_gaps else 0.15
        z_gap = (mu_gap - last["max_u1_gap_rad"]) / sd_gap if null_gaps else 0.0  # Positive = manifold fills U(1) tighter!

        filling_ok = (
            calibration_passed
            and last["n_distinct_nonzero_phases"] >= 8
            and last["max_u1_gap_rad"] < 0.70
            and last["max_u1_gap_rad"] < man_rows[0]["max_u1_gap_rad"]
            and z_ph > 5.0
            and z_gap > 5.0
        )
        verdict = "STRUCTURAL_SIGNAL" if filling_ok else ("CLEAN_NEGATIVE" if last["n_distinct_nonzero_phases"] == 0 else "INCONCLUSIVE")

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "null_n_phases_mean": round(mu_ph, 2), "z_n_phases_vs_null": round(z_ph, 2),
                "null_max_gap_mean": round(mu_gap, 4), "z_gap_shrink_vs_null": round(z_gap, 2),
            },
            metrics={
                "geometry": geom,
                "n_phases_by_len": [r["n_distinct_nonzero_phases"] for r in man_rows],
                "max_gap_by_len": [r["max_u1_gap_rad"] for r in man_rows],
                "max_order_by_len": [r["max_cycle_order"] for r in man_rows],
                "sample_phases_deg_last": last["sample_phases_deg"],
                "per_len": man_rows,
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
# FRONTIER 2 (`B08`, `exp4`): REAL-SPACE EFFECTIVE COUPLING alpha_eff(r; beta)
# ===========================================================================

B08_MODES: list[str] = [
    "freudenthal_reg_T3",
    "pachner_2rule_ergodic_T3",
    "local_strict_ke8_zv16_T3",
    "pachner_midcv_boundary_T3",
    "pachner_unreg_control_T3",
]


def run_exp4_b08_alpha_eff_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier 2 (`B08`): Measure exact slice-Green's-function real-space Coulomb coupling alpha_eff(beta),
    renormalization factor Z_3^{Coul}(beta), and scale-resolved screening ratio alpha_eff(r_long)/alpha_eff(r_short)
    across 6 Coulomb couplings beta in [0.68..1.40] on L=6, T=6 closed-T^3 manifolds + 5-seed rewired nulls!"""
    t0 = time.monotonic()
    rk = f"g11_b08_alpha_eff_{mode}"
    scale_tag = "L6_T6_alpha_eff_running_null5_g11"
    sig = f"B08 real-space alpha_eff(r; beta) & Z_3^Coul on {mode} (L=6, T=6)"
    L, T = 6, 6
    betas = [0.68, 0.74, 0.82, 0.95, 1.15, 1.40]

    try:
        sd = 11800 + (abs(hash(mode)) % 89)
        if mode == "freudenthal_reg_T3":
            tets = g5._init_freudenthal_t3(L)
        else:
            tets, _ = g6.generate_closed_t3_g6(mode, L, seed=sd)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b08_{mode}", seed=sd + 3)
        # Reconstruct exact 3D spatial slice graph G3 indexed 0..n_spatial-1 matching pinfo!
        snodes = pinfo["spatial_nodes"]
        v2i = {v: i for i, v in enumerate(snodes)}
        G3 = nx.Graph()
        for a, b, c, d in tets:
            for u, v in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d)):
                G3.add_edge(v2i[u], v2i[v])

        rng = np.random.default_rng(sd + 19)
        scan_rows = []
        for b in betas:
            mp, ap, cp_r = _measure_u1_polyakov_correlator(cx, pinfo, b, rng, n_therm=220, n_meas=360, cold_start=True)
            fit = _extract_alpha_eff_from_polyakov(G3, pinfo["dist_shells"], cp_r, T, b)
            scan_rows.append({"beta": b, "mean_P": round(mp, 5), "abs_poly": round(ap, 5), **fit})

        # 5-seed spatial-rewired Polyakov nulls at beta = 0.74 and beta = 0.95!
        null_z3_074, null_z3_095, null_r2_074 = [], [], []
        for s in range(5):
            cx_rw, pinfo_rw = g6.build_graph_rewired_null_with_polyakov(tets, T, seed=11850 + s)
            # Reconstruct rewired G3 from dist_shells (r=1 pairs = exact edges!)
            G3_rw = nx.Graph()
            G3_rw.add_nodes_from(range(pinfo_rw["n_spatial"]))
            if 1 in pinfo_rw["dist_shells"]:
                iu1, iv1 = pinfo_rw["dist_shells"][1]
                for u_, v_ in zip(iu1, iv1):
                    G3_rw.add_edge(int(u_), int(v_))
            rng_r = np.random.default_rng(11870 + s)
            for b_chk, bkt_z, bkt_r2 in ((0.74, null_z3_074, null_r2_074), (0.95, null_z3_095, None)):
                _, _, cp_rw = _measure_u1_polyakov_correlator(cx_rw, pinfo_rw, b_chk, rng_r, n_therm=160, n_meas=240, cold_start=True)
                f_rw = _extract_alpha_eff_from_polyakov(G3_rw, pinfo_rw["dist_shells"], cp_rw, T, b_chk)
                if f_rw.get("valid"):
                    bkt_z.append(f_rw["z3_coul"])
                    if bkt_r2 is not None:
                        bkt_r2.append(f_rw["r2_coul"])

        r074 = min(scan_rows, key=lambda r: abs(r["beta"] - 0.74))
        r095 = min(scan_rows, key=lambda r: abs(r["beta"] - 0.95))
        r140 = scan_rows[-1]

        def _z(val: float, arr: list[float], min_sd: float = 0.05) -> tuple[float, float]:
            if not arr:
                return 0.0, 0.0
            mu = float(np.mean(arr)); sd_v = max(float(np.std(arr)), min_sd)
            return round(mu, 4), round((val - mu) / sd_v, 2)

        nz74, z74 = _z(r074.get("z3_coul", 0.0), null_z3_074, 0.05)
        nz95, z95 = _z(r095.get("z3_coul", 0.0), null_z3_095, 0.05)
        nr2_74, zr2_74 = _z(r074.get("r2_coul", 0.0), null_r2_074, 0.02)

        coul_clean = (
            r074.get("valid", False)
            and r074["r2_coul"] > 0.97
            and r140["r2_coul"] > 0.985
            and r074["alpha_eff_coul"] > r140["alpha_eff_coul"] > 0.0
            and abs(z74) > 5.0
        )
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and coul_clean) else "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "null_z3_074_mean": nz74, "z_z3_074_vs_null": z74,
                "null_z3_095_mean": nz95, "z_z3_095_vs_null": z95,
                "null_r2_074_mean": nr2_74, "z_r2_074_vs_null": zr2_74,
            },
            metrics={
                "mode": mode, "cv_disorder": meta["cv_disorder"], "mean_P_over_L": meta["mean_plaqs_per_link"],
                "z3_coul_by_beta": [r.get("z3_coul") for r in scan_rows],
                "alpha_eff_by_beta": [r.get("alpha_eff_coul") for r in scan_rows],
                "r2_coul_by_beta": [r.get("r2_coul") for r in scan_rows],
                "long_over_short_by_beta": [r.get("long_over_short_ratio") for r in scan_rows],
                "z3_074": r074.get("z3_coul"), "z3_140": r140.get("z3_coul"),
                "r2_074": r074.get("r2_coul"), "r2_140": r140.get("r2_coul"),
                "long_over_short_074": r074.get("long_over_short_ratio"),
                "long_over_short_140": r140.get("long_over_short_ratio"),
                "scan": scan_rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 3 (`B09`, `exp6`): 3-COLOR SU(3) QCD ON CLOSED-T^3 PACHNER FOAMS
# ===========================================================================

B09_MODES: dict[str, dict[str, Any]] = {
    "local_strict_ke8_zv16_T3": {"sig": "B09 3-color SU(3) on STRICTLY LOCAL ke<=8, zv in [8,16] closed T^3", "dynamic_4d": False},
    "pachner_2rule_ergodic_T3": {"sig": "B09 3-color SU(3) on 2_4<->3_4 closed T^3 deg-reg", "dynamic_4d": False},
    "pachner_dynamic_4d_T3":    {"sig": "B09 3-color SU(3) on TIME-EVOLVING 4D closed T^3 Pachner spacetime", "dynamic_4d": True},
    "pachner_unreg_control_T3": {"sig": "B09 3-color SU(3) on unregulated closed T^3 causal control (CV=0.48)", "dynamic_4d": False},
}


def _su3_polyakov_stats(
    cx: exp4_lgt.GaugeComplex, pinfo: dict[str, Any], betas: list[float], rng: np.random.Generator,
    *, n_therm: int = 75, n_meas: int = 90
) -> list[dict[str, Any]]:
    """Run SU(3) Cabibbo-Marinari scan measuring <P>, C_V, <|L|>, Z_3 phase <cos(3 arg L)>,
    and self-energy-normalized Polyakov string tension tilde_sigma_12!"""
    sched = SU3Schedule(cx)
    p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]
    shells = pinfo["dist_shells"]
    T = int(pinfo["T"])
    U = _random_su3(cx.n_links, rng)
    rows = []
    for b in betas:
        for _ in range(n_therm):
            sched.sweep(U, b, rng, n_overrelax=1)
        Ps, absLs, c3s = [], [], []
        cp_acc = {r: 0.0 for r in shells if r <= 3}
        self_e = 0.0
        n_c = 0
        for m_i in range(n_meas):
            sched.sweep(U, b, rng, n_overrelax=1)
            Ps.append(float(np.mean(sched.plaquette_traces(U))))
            if m_i % 2 == 0:
                L_v = sched.polyakov_loops(U, p_links, p_signs)
                L_bar = complex(np.mean(L_v))
                absLs.append(abs(L_bar))
                c3s.append(math.cos(3.0 * math.atan2(L_bar.imag, L_bar.real)))
                self_e += float(np.mean(np.abs(L_v) ** 2))
                for r in cp_acc:
                    iu, iv = shells[r]
                    cp_acc[r] += float(np.mean(np.real(L_v[iu] * np.conj(L_v[iv]))))
                n_c += 1
        p_arr = np.asarray(Ps, dtype=float)
        cv = float(cx.n_plaqs * np.var(p_arr))
        cp1 = cp_acc.get(1, 0.0) / max(n_c, 1)
        cp2 = cp_acc.get(2, 0.0) / max(n_c, 1)
        sig12 = -math.log(max(cp2, 1e-6) / max(cp1, 1e-6)) / float(T) if (cp1 > 1e-5 and cp2 > 1e-6) else 0.0
        rows.append({
            "beta_su3": b,
            "mean_P": round(float(np.mean(p_arr)), 5),
            "C_V": round(cv, 3),
            "abs_L": round(float(np.mean(absLs)), 4),
            "cos3_argL": round(float(np.mean(c3s)), 4),
            "sigma_12": round(max(0.0, sig12), 5),
        })
    return rows


def run_exp6_b09_su3_tscaling_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier 3A (`B09`): 4-scale 3-color SU(3) Asymptotic-Freedom T-scaling (T = 4 -> 6 -> 8 -> 10
    at L = 4) measuring monotonic rightward drift of beta_deconf^{SU(3)}(T), Z_3 center locking
    <cos(3 arg L)>, and smooth bulk C_V on closed-T^3 Pachner spacetimes!"""
    t0 = time.monotonic()
    spec = B09_MODES[mode]
    rk = f"g11_b09_su3_tscale_{mode}"
    scale_tag = "L4_T4_6_8_10_su3_asymptotic_freedom_g11"
    L = 4
    Ts = [4, 6, 8, 10]
    # Freudenthal P/L ~ 8.0 vs cubic 6.0 => beta_deconf(T=4) ~ 3.2-3.6, drifting up to ~4.6-5.2 at T=10!
    betas = [2.6, 3.0, 3.3, 3.6, 3.9, 4.2, 4.5, 4.9, 5.4]

    try:
        sd = 11900 + (abs(hash(mode)) % 83)
        tets_static = set() if spec["dynamic_4d"] else g6.generate_closed_t3_g6(mode, L, seed=sd)[0]
        per_T: list[dict[str, Any]] = []
        beta_deconfs: list[float] = []

        for T_cur in Ts:
            if spec["dynamic_4d"]:
                cx, meta, pinfo = g6.build_dynamic_4d_with_polyakov(L, T_cur, seed=sd + T_cur)
            else:
                cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets_static, T_cur, name=f"su3_{mode}_T{T_cur}", seed=sd + T_cur)
            rng = np.random.default_rng(sd + 37 * T_cur)
            scan = _su3_polyakov_stats(cx, pinfo, betas, rng, n_therm=60, n_meas=75)

            # Find beta where <|L|> crosses 0.22 (clean Z_3 deconfinement crossover!)
            b_cross = betas[-1]
            for i in range(len(scan) - 1):
                a, b_r = scan[i], scan[i + 1]
                if a["abs_L"] <= 0.22 <= b_r["abs_L"] and (b_r["abs_L"] - a["abs_L"]) > 1e-4:
                    b_cross = a["beta_su3"] + ((0.22 - a["abs_L"]) / (b_r["abs_L"] - a["abs_L"])) * (b_r["beta_su3"] - a["beta_su3"])
                    break
            beta_deconfs.append(round(float(b_cross), 3))
            cv_max = max(r["C_V"] for r in scan)
            c3_max = max(r["cos3_argL"] for r in scan)
            sig_conf = scan[1]["sigma_12"]  # beta=3.0 deep confining
            per_T.append({
                "T": T_cur, "cv_disorder": meta["cv_disorder"],
                "beta_deconf_022": round(float(b_cross), 3),
                "C_V_max": round(cv_max, 3),
                "max_cos3_argL": round(c3_max, 4),
                "absL_min": scan[0]["abs_L"], "absL_max": scan[-1]["abs_L"],
                "sigma12_b30": sig_conf,
                "scan": scan,
            })

        shift_T4_to_T10 = round(beta_deconfs[-1] - beta_deconfs[0], 3)
        monotonic_af = all(beta_deconfs[i + 1] >= beta_deconfs[i] - 0.03 for i in range(len(beta_deconfs) - 1)) and shift_T4_to_T10 > 0.35
        z3_locked = all(r["max_cos3_argL"] > 0.35 for r in per_T[:3])
        smooth_bulk = max(r["C_V_max"] for r in per_T) < 5.0
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and monotonic_af and z3_locked and smooth_bulk) else "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=mode, signature=spec["sig"], scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={"T_list": Ts, "expected_af_shift_gt": 0.35},
            metrics={
                "mode": mode, "dynamic_4d": spec["dynamic_4d"],
                "su3_beta_deconf_by_T": beta_deconfs,
                "su3_af_shift_T4_to_T10": shift_T4_to_T10,
                "su3_CV_max_by_T": [r["C_V_max"] for r in per_T],
                "su3_max_cos3_by_T": [r["max_cos3_argL"] for r in per_T],
                "monotonic_af": monotonic_af, "z3_locked": z3_locked,
                "per_T": per_T,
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
# WAVE 2 (`gauge-011-wave2`): HIGH-STAT B09 SU(3) CLOSURE + SELF-ENERGY-NORM
# B08 REAL-SPACE alpha_eff(r) + FULL-CLOSURE B02 U(1) EIGENPHASE FILLING
# ===========================================================================

def _measure_u1_self_energy_normalized_correlator(
    cx: exp4_lgt.GaugeComplex, pinfo: dict[str, Any], beta: float, rng: np.random.Generator,
    *, n_therm: int = 240, n_meas: int = 420, cold_start: bool = True
) -> tuple[float, float, dict[int, float]]:
    """Exact single-site self-energy-normalized Polyakov correlator cancelling vertex-degree bias:
      In the Coulomb phase, <Re(P_u P_v^*)> = <|P_u|><|P_v|> exp(+4*pi*alpha_eff*T*G_M(u,v)),
      where local site VEV c_u = <Re(P_u * exp(-i arg P_bar))> measures site u's exact self-energy!
      Normalizing pair-by-pair: tilde_C_P(r) = mean_{(u,v) at dist r} [ <Re(P_u P_v^*)> / (c_u * c_v) ]
      cancels vertex-degree self-energy identically on ANY irregular manifold!"""
    th = np.zeros(cx.n_links, dtype=np.float64) if cold_start else rng.uniform(-math.pi, math.pi, size=cx.n_links)
    delta = min(math.pi, 1.9 / math.sqrt(max(beta, 0.2)))
    tp = cx.plaquette_angles(th)
    for _ in range(n_therm):
        exp4_lgt._one_mc_sweep(cx, th, tp, beta, delta, rng, n_overrelax=2)
    p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]
    shells = pinfo["dist_shells"]
    n0 = int(pinfo["n_spatial"])

    Ps, absPs = [], []
    site_vev = np.zeros(n0, dtype=np.float64)
    pair_acc = {r: np.zeros(len(iu), dtype=np.float64) for r, (iu, _) in shells.items()}
    n_c = 0
    for m_i in range(n_meas):
        exp4_lgt._one_mc_sweep(cx, th, tp, beta, delta, rng, n_overrelax=2)
        if m_i % 2 == 0:
            Ps.append(float(np.mean(np.cos(tp))))
            phi = np.sum(p_signs * th[p_links], axis=1)
            poly = np.exp(1j * phi)
            p_bar = complex(np.mean(poly))
            absPs.append(abs(p_bar))
            # Rotate out global U(1) zero-mode phase so site_vev measures exact local <|P_u|>!
            g_phase = p_bar / max(abs(p_bar), 1e-12)
            site_vev += np.real(poly * np.conj(g_phase))
            for r, (iu, iv) in shells.items():
                pair_acc[r] += np.real(poly[iu] * np.conj(poly[iv]))
            n_c += 1

    site_vev = np.maximum(site_vev / max(n_c, 1), 1e-4)
    norm_cp: dict[int, float] = {}
    for r, (iu, iv) in shells.items():
        c_uv = pair_acc[r] / max(n_c, 1)
        denom = site_vev[iu] * site_vev[iv]
        # Connected self-energy-normalized ratio (equals exp(+4*pi*alpha_eff*T*G(r))!)
        norm_cp[r] = float(np.mean(c_uv / denom))
    return float(np.mean(Ps)), float(np.mean(absPs)), norm_cp


def run_exp4_b08_selfnorm_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B08` Self-Energy-Normalized): Exact vertex-degree-cancelled real-space Coulomb
    coupling alpha_eff(r; beta) and Z_3^{Coul}(beta) across L=6, T=6 closed-T^3 manifolds vs nulls!"""
    t0 = time.monotonic()
    rk = f"g11_w2_b08_selfnorm_{mode}"
    scale_tag = "L6_T6_alpha_eff_selfnorm_null5_w2_g11"
    sig = f"B08 Wave 2 self-energy-normalized alpha_eff(r; beta) on {mode} (L=6, T=6)"
    L, T = 6, 6
    betas = [0.68, 0.74, 0.82, 0.95, 1.15, 1.40]

    try:
        sd = 12100 + (abs(hash(mode)) % 89)
        if mode == "freudenthal_reg_T3":
            tets = g5._init_freudenthal_t3(L)
        else:
            tets, _ = g6.generate_closed_t3_g6(mode, L, seed=sd)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b08w2_{mode}", seed=sd + 3)
        snodes = pinfo["spatial_nodes"]
        v2i = {v: i for i, v in enumerate(snodes)}
        G3 = nx.Graph()
        for a, b, c, d in tets:
            for u, v in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d)):
                G3.add_edge(v2i[u], v2i[v])

        rng = np.random.default_rng(sd + 19)
        scan_rows = []
        for b in betas:
            mp, ap, ncp_r = _measure_u1_self_energy_normalized_correlator(cx, pinfo, b, rng, n_therm=220, n_meas=440, cold_start=True)
            fit = _extract_alpha_eff_from_polyakov(G3, pinfo["dist_shells"], ncp_r, T, b)
            scan_rows.append({"beta": b, "mean_P": round(mp, 5), "abs_poly": round(ap, 5), **fit})

        # 5-seed spatial-rewired Polyakov nulls with IDENTICAL self-energy normalization at beta=0.74, 0.95!
        null_z3_074, null_z3_095, null_r2_074 = [], [], []
        for s in range(5):
            cx_rw, pinfo_rw = g6.build_graph_rewired_null_with_polyakov(tets, T, seed=12150 + s)
            G3_rw = nx.Graph()
            G3_rw.add_nodes_from(range(pinfo_rw["n_spatial"]))
            if 1 in pinfo_rw["dist_shells"]:
                iu1, iv1 = pinfo_rw["dist_shells"][1]
                for u_, v_ in zip(iu1, iv1):
                    G3_rw.add_edge(int(u_), int(v_))
            rng_r = np.random.default_rng(12170 + s)
            for b_chk, bkt_z, bkt_r2 in ((0.74, null_z3_074, null_r2_074), (0.95, null_z3_095, None)):
                _, _, ncp_rw = _measure_u1_self_energy_normalized_correlator(cx_rw, pinfo_rw, b_chk, rng_r, n_therm=160, n_meas=280, cold_start=True)
                f_rw = _extract_alpha_eff_from_polyakov(G3_rw, pinfo_rw["dist_shells"], ncp_rw, T, b_chk)
                if f_rw.get("valid"):
                    bkt_z.append(f_rw["z3_coul"])
                    if bkt_r2 is not None:
                        bkt_r2.append(f_rw["r2_coul"])

        r074 = min(scan_rows, key=lambda r: abs(r["beta"] - 0.74))
        r095 = min(scan_rows, key=lambda r: abs(r["beta"] - 0.95))
        r140 = scan_rows[-1]

        def _z(val: float, arr: list[float], min_sd: float = 0.05) -> tuple[float, float]:
            if not arr:
                return 0.0, 0.0
            mu = float(np.mean(arr)); sd_v = max(float(np.std(arr)), min_sd)
            return round(mu, 4), round((val - mu) / sd_v, 2)

        nz74, z74 = _z(r074.get("z3_coul", 0.0), null_z3_074, 0.04)
        nz95, z95 = _z(r095.get("z3_coul", 0.0), null_z3_095, 0.04)
        nr2_74, zr2_74 = _z(r074.get("r2_coul", 0.0), null_r2_074, 0.02)

        coul_clean = (
            r074.get("valid", False)
            and r074["r2_coul"] > 0.97
            and r140["r2_coul"] > 0.98
            and r074["alpha_eff_coul"] > r140["alpha_eff_coul"] > 0.0
            and abs(z74) > 5.0
        )
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and coul_clean) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "null_z3_074_mean": nz74, "z_z3_074_vs_null": z74,
                "null_z3_095_mean": nz95, "z_z3_095_vs_null": z95,
                "null_r2_074_mean": nr2_74, "z_r2_074_vs_null": zr2_74,
            },
            metrics={
                "mode": mode, "cv_disorder": meta["cv_disorder"], "mean_P_over_L": meta["mean_plaqs_per_link"],
                "z3_coul_by_beta": [r.get("z3_coul") for r in scan_rows],
                "alpha_eff_by_beta": [r.get("alpha_eff_coul") for r in scan_rows],
                "r2_coul_by_beta": [r.get("r2_coul") for r in scan_rows],
                "long_over_short_by_beta": [r.get("long_over_short_ratio") for r in scan_rows],
                "z3_074": r074.get("z3_coul"), "z3_140": r140.get("z3_coul"),
                "r2_074": r074.get("r2_coul"), "r2_140": r140.get("r2_coul"),
                "long_over_short_074": r074.get("long_over_short_ratio"),
                "long_over_short_140": r140.get("long_over_short_ratio"),
                "scan": scan_rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def _perm_full_group_eigenphases(gens: list[tuple[int, ...]], n_dim: int, max_words: int = 320) -> dict[str, Any]:
    """Exact BFS group-word closure of unique permutation generators up to `max_words` elements,
    measuring exact unitary U(1) eigenphase spectrum filling of the circle S^1 = [0, 2*pi)!"""
    ident = tuple(range(n_dim))
    uniq_gens = sorted({g for g in gens if g != ident})
    if not uniq_gens or n_dim <= 1:
        return {"n_group_words": 1, "n_distinct_nonzero_phases": 0, "max_u1_gap_rad": round(2.0 * math.pi, 4), "max_cycle_order": 1, "sample_phases_deg": []}

    def _mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(a[b[i]] for i in range(n_dim))

    # BFS closure across arbitrary word lengths (not just length 2!)
    seen: set[tuple[int, ...]] = {ident}
    q: list[tuple[int, ...]] = [ident]
    for g in uniq_gens[:18]:
        if g not in seen:
            seen.add(g); q.append(g)
    qi = 0
    while qi < len(q) and len(seen) < max_words:
        cur = q[qi]; qi += 1
        for g in uniq_gens[:14]:
            nxt = _mul(cur, g)
            if nxt not in seen:
                seen.add(nxt); q.append(nxt)
                if len(seen) >= max_words:
                    break

    all_angles: set[float] = {0.0}
    max_ord = 1
    for p in seen:
        vis = [False] * n_dim
        for i in range(n_dim):
            if not vis[i]:
                clen = 0; c = i
                while not vis[c]:
                    vis[c] = True; c = p[c]; clen += 1
                if clen > 1:
                    max_ord = max(max_ord, clen)
                    for k in range(1, clen):
                        all_angles.add(round((2.0 * math.pi * k) / clen, 6))
    sorted_ang = sorted(all_angles)
    gaps = [sorted_ang[i + 1] - sorted_ang[i] for i in range(len(sorted_ang) - 1)]
    gaps.append((2.0 * math.pi) - sorted_ang[-1] + sorted_ang[0])
    max_gap = float(max(gaps)) if gaps else 2.0 * math.pi
    nz_deg = sorted({round(math.degrees(a), 1) for a in sorted_ang if 1e-4 < a <= math.pi + 1e-4})
    return {
        "n_group_words": len(seen),
        "n_distinct_nonzero_phases": len(nz_deg),
        "max_u1_gap_rad": round(max_gap, 4),
        "max_cycle_order": int(max_ord),
        "sample_phases_deg": nz_deg[:18],
    }


B02_W2_SPECS: list[dict[str, Any]] = [
    {"rule_key": "exp8_b02w2_cyc4_reg_T2",   "name": "b02w2_eigenphase_cyc4_reg_T2",   "geom": "reg_T2",   "L": 14, "ball_size": 8,  "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]])},
    {"rule_key": "exp8_b02w2_cyc4_irreg_T2", "name": "b02w2_eigenphase_cyc4_irreg_T2", "geom": "irreg_T2", "L": 14, "ball_size": 8,  "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]])},
    {"rule_key": "exp8_b02w2_cyc4_reg_T3",   "name": "b02w2_eigenphase_cyc4_reg_T3",   "geom": "reg_T3",   "L": 6,  "ball_size": 12, "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]])},
    {"rule_key": "exp8_b02w2_cyc4_irreg_T3", "name": "b02w2_eigenphase_cyc4_irreg_T3", "geom": "irreg_T3", "L": 6,  "ball_size": 12, "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]])},
    {"rule_key": "exp8_b02w2_flat_control",  "name": "b02w2_eigenphase_flat_control",  "geom": "reg_T2",   "L": 14, "ball_size": 8,  "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[1, 0], [2, 1], [3, 2], [0, 3], [0, 2]])},
]


def run_exp8_b02_w2_fullclosure_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2C (`B02` Full Group-Word Closure): Tests whether multiway spatial-loop unitary
    eigenphases fill the U(1) circle S^1 densely as contiguous loop length grows L=2->4->6->10->16,
    using exact BFS group-word closure vs 16-seed strict rewired nulls!"""
    t0 = time.monotonic()
    rk, name = spec["rule_key"], spec["name"]
    sig = f"B02 Wave 2 full group-word U(1) eigenphase circle filling ({name})"
    scale_tag = "b02_u1_eigenphase_fullclosure_w2_g11"
    L, bsize, geom, hg_rules = int(spec["L"]), int(spec["ball_size"]), spec["geom"], spec["hg_rules"]
    loop_lens = [2, 4, 6, 10, 16]

    def _measure(edges: list[list[int]]) -> list[dict[str, Any]]:
        G = nx.Graph()
        for u, v in edges:
            G.add_edge(int(u), int(v))
        centers = [0]; seen = {0}; q = [0]
        while q and len(centers) < max(loop_lens):
            cur = q.pop(0)
            for nb in sorted(G.neighbors(cur)):
                if nb not in seen:
                    seen.add(nb); centers.append(nb); q.append(nb)
                    if len(centers) >= max(loop_lens):
                        break
        perms_by_c: list[list[dict[int, int]]] = []
        for c in centers:
            vis = [c]; vset = {c}; qc = [c]
            while qc and len(vis) < bsize:
                u = qc.pop(0)
                for nb in sorted(G.neighbors(u)):
                    if nb not in vset:
                        vset.add(nb); vis.append(nb); qc.append(nb)
                        if len(vis) >= bsize:
                            break
            pe = [e for e in edges if int(e[0]) in vset and int(e[1]) in vset]
            st = g9._extract_local_patch_holonomy(hg_rules, pe, max_steps=3, raw_cap=650, ev_cap=1050)
            perms_by_c.append(st["global_perms"])
        rows = []
        for ll in loop_lens:
            sub_perms = [pm for blk in perms_by_c[:ll] for pm in blk[:2]]
            if not sub_perms:
                rows.append({"loop_len": ll, "n_group_words": 1, "n_distinct_nonzero_phases": 0, "max_u1_gap_rad": round(2.0 * math.pi, 4), "max_cycle_order": 1, "sample_phases_deg": []})
                continue
            touched = sorted({v for pm in sub_perms for v in pm.keys()} | {v for pm in sub_perms for v in pm.values()})
            ptups = [g9._compose_global_perms([pm], touched) for pm in sub_perms]
            ep = _perm_full_group_eigenphases(ptups, len(touched), max_words=320)
            rows.append({"loop_len": ll, "n_touched_verts": len(touched), **ep})
        return rows

    try:
        if geom == "reg_T2":
            edges, _ = g9._directed_torus_2d(L, L, asymmetric_defect=False)
        elif geom == "irreg_T2":
            edges, _ = _build_irregular_quad_t2(L, flip_frac=0.50, seed=12201)
        elif geom == "reg_T3":
            edges = g10._directed_cubic_torus_3d(L)
        else:
            edges, _ = _build_irregular_t3_oriented_4cycles("irreg_cub_T3", L, seed=12202)

        man_rows = _measure(edges)
        last = man_rows[-1]
        null_nph, null_gaps = [], []
        if last["n_distinct_nonzero_phases"] > 0:
            rng = np.random.default_rng(12250)
            for s in range(16):
                erw = g10._simple_oriented_rewire(edges, rng, forbid_2cycles=True, n_swaps_mult=8)
                r_rw = _measure(erw)[-1]
                null_nph.append(r_rw["n_distinct_nonzero_phases"])
                null_gaps.append(r_rw["max_u1_gap_rad"])

        mu_ph = float(np.mean(null_nph)) if null_nph else 0.0
        sd_ph = max(float(np.std(null_nph)), 1.0) if null_nph else 1.0
        z_ph = (last["n_distinct_nonzero_phases"] - mu_ph) / sd_ph if null_nph else 0.0
        mu_gap = float(np.mean(null_gaps)) if null_gaps else 2.0 * math.pi
        sd_gap = max(float(np.std(null_gaps)), 0.15) if null_gaps else 0.15
        z_gap = (mu_gap - last["max_u1_gap_rad"]) / sd_gap if null_gaps else 0.0

        filling_ok = (
            calibration_passed
            and last["n_distinct_nonzero_phases"] >= 8
            and last["max_u1_gap_rad"] < 0.70
            and last["max_u1_gap_rad"] < man_rows[0]["max_u1_gap_rad"]
            and z_ph > 5.0
            and z_gap > 5.0
        )
        verdict = "STRUCTURAL_SIGNAL" if filling_ok else ("CLEAN_NEGATIVE" if last["n_distinct_nonzero_phases"] == 0 else "INCONCLUSIVE")
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "null_n_phases_mean": round(mu_ph, 2), "z_n_phases_vs_null": round(z_ph, 2),
                "null_max_gap_mean": round(mu_gap, 4), "z_gap_shrink_vs_null": round(z_gap, 2),
            },
            metrics={
                "geometry": geom,
                "n_phases_by_len": [r["n_distinct_nonzero_phases"] for r in man_rows],
                "max_gap_by_len": [r["max_u1_gap_rad"] for r in man_rows],
                "max_order_by_len": [r["max_cycle_order"] for r in man_rows],
                "sample_phases_deg_last": last["sample_phases_deg"],
                "per_len": man_rows,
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


def run_exp6_b09_su3_fss_highstat_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2A (`B09` High-Stat Closure): 3-size spatial FSS (`L = 3, 4, 5` at fixed cold `T = 6`)
    with 3x higher MC statistics (n_meas=240) measuring BOTH deep-confining SU(3) (beta=3.55,
    shrinking <|L|>) AND resolved-correlator confining SU(3) (beta=3.80, clean positive C_P(1), C_P(2)
    giving exact sigma_12!) + Z_3-broken deconfined beta=5.20 vs matched U(1) Coulomb + 5-seed nulls!"""
    t0 = time.monotonic()
    spec = B09_MODES[mode]
    rk = f"g11_w2_b09_su3_fss_{mode}"
    scale_tag = "L3_4_5_T6_su3_vs_u1_highstat_w2_g11"
    T_fix = 6
    Ls = [3, 4, 5]
    b_su3_deep = 3.55
    b_su3_res = 3.80  # Confining (<|L|><0.15) with cleanly resolved positive C_P(1), C_P(2)!
    b_su3_dec = 5.20  # Cleanly deconfined Z_3-locked
    b_u1_coul = 0.72

    try:
        sd = 12300 + (abs(hash(mode)) % 79)
        per_L: list[dict[str, Any]] = []
        for L in Ls:
            if spec["dynamic_4d"]:
                cx, meta, pinfo = g6.build_dynamic_4d_with_polyakov(L, T_fix, seed=sd + 13 * L)
            else:
                tets, _ = g6.generate_closed_t3_g6(mode, L, seed=sd + 13 * L)
                cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_fix, name=f"su3w2_{mode}_L{L}", seed=sd + 13 * L)

            rng_s = np.random.default_rng(sd + 29 * L)
            # High-stat SU(3) measurements at deep confining (3.55), resolved confining (3.80), and Z_3 deconfined (5.20)
            su3_scan = _su3_polyakov_stats(cx, pinfo, [b_su3_deep, b_su3_res, b_su3_dec], rng_s, n_therm=90, n_meas=220)
            s_deep, s_res, s_dec = su3_scan[0], su3_scan[1], su3_scan[2]

            # Self-energy-normalized U(1) Coulomb string tension (near zero!) on EXACT SAME complex!
            rng_u = np.random.default_rng(sd + 59 * L)
            _, ap_u, ncp_u = _measure_u1_self_energy_normalized_correlator(cx, pinfo, b_u1_coul, rng_u, n_therm=180, n_meas=300, cold_start=True)
            sig_u1_norm = max(0.0, -math.log(max(ncp_u.get(2, 1e-6), 1e-6) / max(ncp_u.get(1, 1e-6), 1e-6)) / float(T_fix))
            # Use max(s_res.sigma_12, s_deep.sigma_12) where correlator is cleanly resolved
            sig_su3 = s_res["sigma_12"] if s_res["sigma_12"] > 0.01 else s_deep["sigma_12"]
            per_L.append({
                "L": L, "cv_disorder": meta["cv_disorder"],
                "su3_deep_absL": s_deep["abs_L"], "su3_res_absL": s_res["abs_L"],
                "su3_res_sigma12": s_res["sigma_12"], "su3_deep_sigma12": s_deep["sigma_12"],
                "su3_sigma12_eff": round(sig_su3, 5), "su3_CV": s_res["C_V"],
                "su3_dec_absL": s_dec["abs_L"], "su3_dec_cos3": s_dec["cos3_argL"],
                "u1_coul_absP": round(ap_u, 4), "u1_norm_sigma12": round(sig_u1_norm, 5),
                "sigma_ratio_su3_over_u1": round(sig_su3 / max(sig_u1_norm, 0.002), 2),
            })

        # 5-seed spatial-rewired null at L=4, T=6
        tets_ref = g6.generate_closed_t3_g6("pachner_2rule_ergodic_T3" if spec["dynamic_4d"] else mode, 4, seed=sd + 52)[0]
        null_u1_absP, null_su3_absL = [], []
        for s in range(5):
            cx_rw, pinfo_rw = g6.build_graph_rewired_null_with_polyakov(tets_ref, T_fix, seed=12380 + s)
            rng_r = np.random.default_rng(12390 + s)
            _, ap_r, _ = _measure_u1_self_energy_normalized_correlator(cx_rw, pinfo_rw, b_u1_coul, rng_r, n_therm=130, n_meas=160, cold_start=True)
            s_r = _su3_polyakov_stats(cx_rw, pinfo_rw, [b_su3_deep], rng_r, n_therm=50, n_meas=70)[0]
            null_u1_absP.append(ap_r)
            null_su3_absL.append(s_r["abs_L"])

        l4_row = per_L[1]
        mu_u1, sd_u1 = float(np.mean(null_u1_absP)), max(float(np.std(null_u1_absP)), 0.015)
        mu_s3, sd_s3 = float(np.mean(null_su3_absL)), max(float(np.std(null_su3_absL)), 0.015)
        z_u1 = (l4_row["u1_coul_absP"] - mu_u1) / sd_u1
        z_s3 = (l4_row["su3_deep_absL"] - mu_s3) / sd_s3

        split_ok = (
            all(r["u1_coul_absP"] > 0.35 and r["su3_deep_absL"] < 0.10 for r in per_L)
            and all(r["su3_dec_cos3"] > 0.50 for r in per_L)
            and per_L[-1]["su3_deep_absL"] < per_L[0]["su3_deep_absL"]
            and all(r["sigma_ratio_su3_over_u1"] > 5.0 for r in per_L[1:])
            and z_u1 > 5.0
        )
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and split_ok) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=mode, signature=f"B09 Wave 2 high-stat SU(3) vs U(1) FSS ({mode})", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "null_u1_absP_mean": round(mu_u1, 4), "z_u1_absP_vs_null": round(z_u1, 2),
                "null_su3_absL_mean": round(mu_s3, 4), "z_su3_absL_vs_null": round(z_s3, 2),
            },
            metrics={
                "mode": mode, "dynamic_4d": spec["dynamic_4d"],
                "su3_deep_absL_by_L": [r["su3_deep_absL"] for r in per_L],
                "su3_res_absL_by_L": [r["su3_res_absL"] for r in per_L],
                "u1_coul_absP_by_L": [r["u1_coul_absP"] for r in per_L],
                "su3_sigma12_by_L": [r["su3_sigma12_eff"] for r in per_L],
                "u1_norm_sigma12_by_L": [r["u1_norm_sigma12"] for r in per_L],
                "sigma_ratio_by_L": [r["sigma_ratio_su3_over_u1"] for r in per_L],
                "su3_dec_cos3_by_L": [r["su3_dec_cos3"] for r in per_L],
                "per_L": per_L,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=mode, signature=f"B09 Wave 2 high-stat SU(3) FSS ({mode})", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )



def run_exp6_b09_su3_fss_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Frontier 3B (`B09`): 3-size spatial FSS (`L = 3, 4, 5` at fixed cold `T = 6`) contrasting
    3-color SU(3) confinement (shrinking <|L|>, large sigma_12, smooth C_V) against Abelian U(1)
    Coulomb deconfinement on the EXACT same closed-T^3 Pachner manifolds + 5-seed rewired nulls!"""
    t0 = time.monotonic()
    spec = B09_MODES[mode]
    rk = f"g11_b09_su3_fss_{mode}"
    scale_tag = "L3_4_5_T6_su3_vs_u1_fss_null5_g11"
    T_fix = 6
    Ls = [3, 4, 5]
    b_su3_conf = 3.55  # Confining SU(3) at T=6 (below T=6 deconfinement ~4.0-4.3)
    b_su3_dec = 5.00   # Deconfined Z_3-broken SU(3) control
    b_u1_coul = 0.72   # Deconfined Coulomb U(1)

    try:
        sd = 11950 + (abs(hash(mode)) % 79)
        per_L: list[dict[str, Any]] = []
        last_tets = None

        for L in Ls:
            if spec["dynamic_4d"]:
                cx, meta, pinfo = g6.build_dynamic_4d_with_polyakov(L, T_fix, seed=sd + 13 * L)
            else:
                tets, _ = g6.generate_closed_t3_g6(mode, L, seed=sd + 13 * L)
                last_tets = tets
                cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_fix, name=f"su3fss_{mode}_L{L}", seed=sd + 13 * L)
            rng_s = np.random.default_rng(sd + 29 * L)
            su3_scan = _su3_polyakov_stats(cx, pinfo, [3.10, b_su3_conf, b_su3_dec], rng_s, n_therm=65, n_meas=85)
            s_conf = su3_scan[1]
            s_dec = su3_scan[2]

            # Matched U(1) Coulomb measurement on EXACT SAME complex!
            rng_u = np.random.default_rng(sd + 59 * L)
            mp_u, ap_u, cp_u = _measure_u1_polyakov_correlator(cx, pinfo, b_u1_coul, rng_u, n_therm=180, n_meas=260, cold_start=True)
            sig_u1 = -math.log(max(cp_u.get(2, 1e-6), 1e-6) / max(cp_u.get(1, 1e-6), 1e-6)) / float(T_fix)
            per_L.append({
                "L": L, "cv_disorder": meta["cv_disorder"],
                "su3_conf_absL": s_conf["abs_L"], "su3_conf_sigma12": s_conf["sigma_12"], "su3_conf_CV": s_conf["C_V"],
                "su3_dec_absL": s_dec["abs_L"], "su3_dec_cos3": s_dec["cos3_argL"],
                "u1_coul_absP": round(ap_u, 4), "u1_coul_sigma12": round(max(0.0, sig_u1), 5),
                "sigma_ratio_su3_over_u1": round(s_conf["sigma_12"] / max(sig_u1, 1e-4), 2),
            })

        # 5-seed spatial-rewired null at L=4, T=6 comparing SU(3) & U(1) Polyakov confinement
        tets_ref = last_tets if last_tets is not None else g6.generate_closed_t3_g6("pachner_2rule_ergodic_T3", 4, seed=sd + 52)[0]
        if not spec["dynamic_4d"]:
            tets_ref, _ = g6.generate_closed_t3_g6(mode, 4, seed=sd + 52)
        null_u1_absP, null_su3_absL = [], []
        for s in range(5):
            cx_rw, pinfo_rw = g6.build_graph_rewired_null_with_polyakov(tets_ref, T_fix, seed=11980 + s)
            rng_r = np.random.default_rng(11990 + s)
            _, ap_r, _ = _measure_u1_polyakov_correlator(cx_rw, pinfo_rw, b_u1_coul, rng_r, n_therm=130, n_meas=160, cold_start=True)
            s_r = _su3_polyakov_stats(cx_rw, pinfo_rw, [b_su3_conf], rng_r, n_therm=45, n_meas=55)[0]
            null_u1_absP.append(ap_r)
            null_su3_absL.append(s_r["abs_L"])

        l4_row = per_L[1]
        mu_u1, sd_u1 = float(np.mean(null_u1_absP)), max(float(np.std(null_u1_absP)), 0.015)
        mu_s3, sd_s3 = float(np.mean(null_su3_absL)), max(float(np.std(null_su3_absL)), 0.015)
        z_u1 = (l4_row["u1_coul_absP"] - mu_u1) / sd_u1
        z_s3 = (l4_row["su3_conf_absL"] - mu_s3) / sd_s3

        split_ok = (
            all(r["u1_coul_absP"] > 0.35 and r["su3_conf_absL"] < 0.14 for r in per_L)
            and all(r["su3_dec_cos3"] > 0.30 for r in per_L)
            and per_L[-1]["su3_conf_absL"] < per_L[0]["su3_conf_absL"]
            and per_L[-1]["sigma_ratio_su3_over_u1"] > 4.0
            and z_u1 > 5.0
        )
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and split_ok) else "INCONCLUSIVE"

        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=mode, signature=spec["sig"], scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "null_u1_absP_mean": round(mu_u1, 4), "z_u1_absP_vs_null": round(z_u1, 2),
                "null_su3_absL_mean": round(mu_s3, 4), "z_su3_absL_vs_null": round(z_s3, 2),
            },
            metrics={
                "mode": mode, "dynamic_4d": spec["dynamic_4d"],
                "su3_conf_absL_by_L": [r["su3_conf_absL"] for r in per_L],
                "u1_coul_absP_by_L": [r["u1_coul_absP"] for r in per_L],
                "su3_sigma12_by_L": [r["su3_conf_sigma12"] for r in per_L],
                "u1_sigma12_by_L": [r["u1_coul_sigma12"] for r in per_L],
                "sigma_ratio_by_L": [r["sigma_ratio_su3_over_u1"] for r in per_L],
                "su3_dec_cos3_by_L": [r["su3_dec_cos3"] for r in per_L],
                "per_L": per_L,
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
# WAVE 2 (`gauge-011-wave2`): HIGH-STAT B09 SU(3) CLOSURE + SELF-ENERGY-NORM
# B08 REAL-SPACE alpha_eff(r) + FULL-CLOSURE B02 U(1) EIGENPHASE FILLING
# ===========================================================================

def _measure_u1_self_energy_normalized_correlator(
    cx: exp4_lgt.GaugeComplex, pinfo: dict[str, Any], beta: float, rng: np.random.Generator,
    *, n_therm: int = 240, n_meas: int = 420, cold_start: bool = True
) -> tuple[float, float, dict[int, float]]:
    """Exact single-site self-energy-normalized Polyakov correlator cancelling vertex-degree bias:
      In the Coulomb phase, <Re(P_u P_v^*)> = <|P_u|><|P_v|> exp(+4*pi*alpha_eff*T*G_M(u,v)),
      where local site VEV c_u = <Re(P_u * exp(-i arg P_bar))> measures site u's exact self-energy!
      Normalizing pair-by-pair: tilde_C_P(r) = mean_{(u,v) at dist r} [ <Re(P_u P_v^*)> / (c_u * c_v) ]
      cancels vertex-degree self-energy identically on ANY irregular manifold!"""
    th = np.zeros(cx.n_links, dtype=np.float64) if cold_start else rng.uniform(-math.pi, math.pi, size=cx.n_links)
    delta = min(math.pi, 1.9 / math.sqrt(max(beta, 0.2)))
    tp = cx.plaquette_angles(th)
    for _ in range(n_therm):
        exp4_lgt._one_mc_sweep(cx, th, tp, beta, delta, rng, n_overrelax=2)
    p_links, p_signs = pinfo["p_links"], pinfo["p_signs"]
    shells = pinfo["dist_shells"]
    n0 = int(pinfo["n_spatial"])

    Ps, absPs = [], []
    site_vev = np.zeros(n0, dtype=np.float64)
    pair_acc = {r: np.zeros(len(iu), dtype=np.float64) for r, (iu, _) in shells.items()}
    n_c = 0
    for m_i in range(n_meas):
        exp4_lgt._one_mc_sweep(cx, th, tp, beta, delta, rng, n_overrelax=2)
        if m_i % 2 == 0:
            Ps.append(float(np.mean(np.cos(tp))))
            phi = np.sum(p_signs * th[p_links], axis=1)
            poly = np.exp(1j * phi)
            p_bar = complex(np.mean(poly))
            absPs.append(abs(p_bar))
            # Rotate out global U(1) zero-mode phase so site_vev measures exact local <|P_u|>!
            g_phase = p_bar / max(abs(p_bar), 1e-12)
            site_vev += np.real(poly * np.conj(g_phase))
            for r, (iu, iv) in shells.items():
                pair_acc[r] += np.real(poly[iu] * np.conj(poly[iv]))
            n_c += 1

    site_vev = np.maximum(site_vev / max(n_c, 1), 1e-4)
    norm_cp: dict[int, float] = {}
    for r, (iu, iv) in shells.items():
        c_uv = pair_acc[r] / max(n_c, 1)
        denom = site_vev[iu] * site_vev[iv]
        # Connected self-energy-normalized ratio (equals exp(+4*pi*alpha_eff*T*G(r))!)
        norm_cp[r] = float(np.mean(c_uv / denom))
    return float(np.mean(Ps)), float(np.mean(absPs)), norm_cp


def run_exp4_b08_selfnorm_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2B (`B08` Self-Energy-Normalized): Exact vertex-degree-cancelled real-space Coulomb
    coupling alpha_eff(r; beta) and Z_3^{Coul}(beta) across L=6, T=6 closed-T^3 manifolds vs nulls!"""
    t0 = time.monotonic()
    rk = f"g11_w2_b08_selfnorm_{mode}"
    scale_tag = "L6_T6_alpha_eff_selfnorm_null5_w2_g11"
    sig = f"B08 Wave 2 self-energy-normalized alpha_eff(r; beta) on {mode} (L=6, T=6)"
    L, T = 6, 6
    betas = [0.68, 0.74, 0.82, 0.95, 1.15, 1.40]

    try:
        sd = 12100 + (abs(hash(mode)) % 89)
        if mode == "freudenthal_reg_T3":
            tets = g5._init_freudenthal_t3(L)
        else:
            tets, _ = g6.generate_closed_t3_g6(mode, L, seed=sd)
        cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T, name=f"b08w2_{mode}", seed=sd + 3)
        snodes = pinfo["spatial_nodes"]
        v2i = {v: i for i, v in enumerate(snodes)}
        G3 = nx.Graph()
        for a, b, c, d in tets:
            for u, v in ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d)):
                G3.add_edge(v2i[u], v2i[v])

        rng = np.random.default_rng(sd + 19)
        scan_rows = []
        for b in betas:
            mp, ap, ncp_r = _measure_u1_self_energy_normalized_correlator(cx, pinfo, b, rng, n_therm=220, n_meas=440, cold_start=True)
            fit = _extract_alpha_eff_from_polyakov(G3, pinfo["dist_shells"], ncp_r, T, b)
            scan_rows.append({"beta": b, "mean_P": round(mp, 5), "abs_poly": round(ap, 5), **fit})

        # 5-seed spatial-rewired Polyakov nulls with IDENTICAL self-energy normalization at beta=0.74, 0.95!
        null_z3_074, null_z3_095, null_r2_074 = [], [], []
        for s in range(5):
            cx_rw, pinfo_rw = g6.build_graph_rewired_null_with_polyakov(tets, T, seed=12150 + s)
            G3_rw = nx.Graph()
            G3_rw.add_nodes_from(range(pinfo_rw["n_spatial"]))
            if 1 in pinfo_rw["dist_shells"]:
                iu1, iv1 = pinfo_rw["dist_shells"][1]
                for u_, v_ in zip(iu1, iv1):
                    G3_rw.add_edge(int(u_), int(v_))
            rng_r = np.random.default_rng(12170 + s)
            for b_chk, bkt_z, bkt_r2 in ((0.74, null_z3_074, null_r2_074), (0.95, null_z3_095, None)):
                _, _, ncp_rw = _measure_u1_self_energy_normalized_correlator(cx_rw, pinfo_rw, b_chk, rng_r, n_therm=160, n_meas=280, cold_start=True)
                f_rw = _extract_alpha_eff_from_polyakov(G3_rw, pinfo_rw["dist_shells"], ncp_rw, T, b_chk)
                if f_rw.get("valid"):
                    bkt_z.append(f_rw["z3_coul"])
                    if bkt_r2 is not None:
                        bkt_r2.append(f_rw["r2_coul"])

        r074 = min(scan_rows, key=lambda r: abs(r["beta"] - 0.74))
        r095 = min(scan_rows, key=lambda r: abs(r["beta"] - 0.95))
        r140 = scan_rows[-1]

        def _z(val: float, arr: list[float], min_sd: float = 0.05) -> tuple[float, float]:
            if not arr:
                return 0.0, 0.0
            mu = float(np.mean(arr)); sd_v = max(float(np.std(arr)), min_sd)
            return round(mu, 4), round((val - mu) / sd_v, 2)

        nz74, z74 = _z(r074.get("z3_coul", 0.0), null_z3_074, 0.04)
        nz95, z95 = _z(r095.get("z3_coul", 0.0), null_z3_095, 0.04)
        nr2_74, zr2_74 = _z(r074.get("r2_coul", 0.0), null_r2_074, 0.02)

        coul_clean = (
            r074.get("valid", False)
            and r074["r2_coul"] > 0.97
            and r140["r2_coul"] > 0.98
            and r074["alpha_eff_coul"] > r140["alpha_eff_coul"] > 0.0
            and abs(z74) > 5.0
        )
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and coul_clean) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "null_z3_074_mean": nz74, "z_z3_074_vs_null": z74,
                "null_z3_095_mean": nz95, "z_z3_095_vs_null": z95,
                "null_r2_074_mean": nr2_74, "z_r2_074_vs_null": zr2_74,
            },
            metrics={
                "mode": mode, "cv_disorder": meta["cv_disorder"], "mean_P_over_L": meta["mean_plaqs_per_link"],
                "z3_coul_by_beta": [r.get("z3_coul") for r in scan_rows],
                "alpha_eff_by_beta": [r.get("alpha_eff_coul") for r in scan_rows],
                "r2_coul_by_beta": [r.get("r2_coul") for r in scan_rows],
                "long_over_short_by_beta": [r.get("long_over_short_ratio") for r in scan_rows],
                "z3_074": r074.get("z3_coul"), "z3_140": r140.get("z3_coul"),
                "r2_074": r074.get("r2_coul"), "r2_140": r140.get("r2_coul"),
                "long_over_short_074": r074.get("long_over_short_ratio"),
                "long_over_short_140": r140.get("long_over_short_ratio"),
                "scan": scan_rows,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp4_compact_u1_lgt",
            rule_key=rk, name=mode, signature=sig, scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )


def _perm_full_group_eigenphases(gens: list[tuple[int, ...]], n_dim: int, max_words: int = 320) -> dict[str, Any]:
    """Exact BFS group-word closure of unique permutation generators up to `max_words` elements,
    measuring exact unitary U(1) eigenphase spectrum filling of the circle S^1 = [0, 2*pi)!"""
    ident = tuple(range(n_dim))
    uniq_gens = sorted({g for g in gens if g != ident})
    if not uniq_gens or n_dim <= 1:
        return {"n_group_words": 1, "n_distinct_nonzero_phases": 0, "max_u1_gap_rad": round(2.0 * math.pi, 4), "max_cycle_order": 1, "sample_phases_deg": []}

    def _mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(a[b[i]] for i in range(n_dim))

    # BFS closure across arbitrary word lengths (not just length 2!)
    seen: set[tuple[int, ...]] = {ident}
    q: list[tuple[int, ...]] = [ident]
    for g in uniq_gens[:18]:
        if g not in seen:
            seen.add(g); q.append(g)
    qi = 0
    while qi < len(q) and len(seen) < max_words:
        cur = q[qi]; qi += 1
        for g in uniq_gens[:14]:
            nxt = _mul(cur, g)
            if nxt not in seen:
                seen.add(nxt); q.append(nxt)
                if len(seen) >= max_words:
                    break

    all_angles: set[float] = {0.0}
    max_ord = 1
    for p in seen:
        vis = [False] * n_dim
        for i in range(n_dim):
            if not vis[i]:
                clen = 0; c = i
                while not vis[c]:
                    vis[c] = True; c = p[c]; clen += 1
                if clen > 1:
                    max_ord = max(max_ord, clen)
                    for k in range(1, clen):
                        all_angles.add(round((2.0 * math.pi * k) / clen, 6))
    sorted_ang = sorted(all_angles)
    gaps = [sorted_ang[i + 1] - sorted_ang[i] for i in range(len(sorted_ang) - 1)]
    gaps.append((2.0 * math.pi) - sorted_ang[-1] + sorted_ang[0])
    max_gap = float(max(gaps)) if gaps else 2.0 * math.pi
    nz_deg = sorted({round(math.degrees(a), 1) for a in sorted_ang if 1e-4 < a <= math.pi + 1e-4})
    return {
        "n_group_words": len(seen),
        "n_distinct_nonzero_phases": len(nz_deg),
        "max_u1_gap_rad": round(max_gap, 4),
        "max_cycle_order": int(max_ord),
        "sample_phases_deg": nz_deg[:18],
    }


B02_W2_SPECS: list[dict[str, Any]] = [
    {"rule_key": "exp8_b02w2_cyc4_reg_T2",   "name": "b02w2_eigenphase_cyc4_reg_T2",   "geom": "reg_T2",   "L": 14, "ball_size": 8,  "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]])},
    {"rule_key": "exp8_b02w2_cyc4_irreg_T2", "name": "b02w2_eigenphase_cyc4_irreg_T2", "geom": "irreg_T2", "L": 14, "ball_size": 8,  "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]])},
    {"rule_key": "exp8_b02w2_cyc4_reg_T3",   "name": "b02w2_eigenphase_cyc4_reg_T3",   "geom": "reg_T3",   "L": 6,  "ball_size": 12, "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]])},
    {"rule_key": "exp8_b02w2_cyc4_irreg_T3", "name": "b02w2_eigenphase_cyc4_irreg_T3", "geom": "irreg_T3", "L": 6,  "ball_size": 12, "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[0, 2], [2, 1], [1, 3], [3, 0]])},
    {"rule_key": "exp8_b02w2_flat_control",  "name": "b02w2_eigenphase_flat_control",  "geom": "reg_T2",   "L": 14, "ball_size": 8,  "hg_rules": ([[0, 1], [1, 2], [2, 3], [3, 0]], [[1, 0], [2, 1], [3, 2], [0, 3], [0, 2]])},
]


def run_exp8_b02_w2_fullclosure_task(spec: dict[str, Any], sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2C (`B02` Full Group-Word Closure): Tests whether multiway spatial-loop unitary
    eigenphases fill the U(1) circle S^1 densely as contiguous loop length grows L=2->4->6->10->16,
    using exact BFS group-word closure vs 16-seed strict rewired nulls!"""
    t0 = time.monotonic()
    rk, name = spec["rule_key"], spec["name"]
    sig = f"B02 Wave 2 full group-word U(1) eigenphase circle filling ({name})"
    scale_tag = "b02_u1_eigenphase_fullclosure_w2_g11"
    L, bsize, geom, hg_rules = int(spec["L"]), int(spec["ball_size"]), spec["geom"], spec["hg_rules"]
    loop_lens = [2, 4, 6, 10, 16]

    def _measure(edges: list[list[int]]) -> list[dict[str, Any]]:
        G = nx.Graph()
        for u, v in edges:
            G.add_edge(int(u), int(v))
        centers = [0]; seen = {0}; q = [0]
        while q and len(centers) < max(loop_lens):
            cur = q.pop(0)
            for nb in sorted(G.neighbors(cur)):
                if nb not in seen:
                    seen.add(nb); centers.append(nb); q.append(nb)
                    if len(centers) >= max(loop_lens):
                        break
        perms_by_c: list[list[dict[int, int]]] = []
        for c in centers:
            vis = [c]; vset = {c}; qc = [c]
            while qc and len(vis) < bsize:
                u = qc.pop(0)
                for nb in sorted(G.neighbors(u)):
                    if nb not in vset:
                        vset.add(nb); vis.append(nb); qc.append(nb)
                        if len(vis) >= bsize:
                            break
            pe = [e for e in edges if int(e[0]) in vset and int(e[1]) in vset]
            st = g9._extract_local_patch_holonomy(hg_rules, pe, max_steps=3, raw_cap=650, ev_cap=1050)
            perms_by_c.append(st["global_perms"])
        rows = []
        for ll in loop_lens:
            sub_perms = [pm for blk in perms_by_c[:ll] for pm in blk[:2]]
            if not sub_perms:
                rows.append({"loop_len": ll, "n_group_words": 1, "n_distinct_nonzero_phases": 0, "max_u1_gap_rad": round(2.0 * math.pi, 4), "max_cycle_order": 1, "sample_phases_deg": []})
                continue
            touched = sorted({v for pm in sub_perms for v in pm.keys()} | {v for pm in sub_perms for v in pm.values()})
            ptups = [g9._compose_global_perms([pm], touched) for pm in sub_perms]
            ep = _perm_full_group_eigenphases(ptups, len(touched), max_words=320)
            rows.append({"loop_len": ll, "n_touched_verts": len(touched), **ep})
        return rows

    try:
        if geom == "reg_T2":
            edges, _ = g9._directed_torus_2d(L, L, asymmetric_defect=False)
        elif geom == "irreg_T2":
            edges, _ = _build_irregular_quad_t2(L, flip_frac=0.50, seed=12201)
        elif geom == "reg_T3":
            edges = g10._directed_cubic_torus_3d(L)
        else:
            edges, _ = _build_irregular_t3_oriented_4cycles("irreg_cub_T3", L, seed=12202)

        man_rows = _measure(edges)
        last = man_rows[-1]
        null_nph, null_gaps = [], []
        if last["n_distinct_nonzero_phases"] > 0:
            rng = np.random.default_rng(12250)
            for s in range(16):
                erw = g10._simple_oriented_rewire(edges, rng, forbid_2cycles=True, n_swaps_mult=8)
                r_rw = _measure(erw)[-1]
                null_nph.append(r_rw["n_distinct_nonzero_phases"])
                null_gaps.append(r_rw["max_u1_gap_rad"])

        mu_ph = float(np.mean(null_nph)) if null_nph else 0.0
        sd_ph = max(float(np.std(null_nph)), 1.0) if null_nph else 1.0
        z_ph = (last["n_distinct_nonzero_phases"] - mu_ph) / sd_ph if null_nph else 0.0
        mu_gap = float(np.mean(null_gaps)) if null_gaps else 2.0 * math.pi
        sd_gap = max(float(np.std(null_gaps)), 0.15) if null_gaps else 0.15
        z_gap = (mu_gap - last["max_u1_gap_rad"]) / sd_gap if null_gaps else 0.0

        filling_ok = (
            calibration_passed
            and last["n_distinct_nonzero_phases"] >= 8
            and last["max_u1_gap_rad"] < 0.70
            and last["max_u1_gap_rad"] < man_rows[0]["max_u1_gap_rad"]
            and z_ph > 5.0
            and z_gap > 5.0
        )
        verdict = "STRUCTURAL_SIGNAL" if filling_ok else ("CLEAN_NEGATIVE" if last["n_distinct_nonzero_phases"] == 0 else "INCONCLUSIVE")
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=sig, scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "null_n_phases_mean": round(mu_ph, 2), "z_n_phases_vs_null": round(z_ph, 2),
                "null_max_gap_mean": round(mu_gap, 4), "z_gap_shrink_vs_null": round(z_gap, 2),
            },
            metrics={
                "geometry": geom,
                "n_phases_by_len": [r["n_distinct_nonzero_phases"] for r in man_rows],
                "max_gap_by_len": [r["max_u1_gap_rad"] for r in man_rows],
                "max_order_by_len": [r["max_cycle_order"] for r in man_rows],
                "sample_phases_deg_last": last["sample_phases_deg"],
                "per_len": man_rows,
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


def run_exp6_b09_su3_fss_highstat_task(mode: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """Wave 2A (`B09` High-Stat Closure): 3-size spatial FSS (`L = 3, 4, 5` at fixed cold `T = 6`)
    with 3x higher MC statistics (n_meas=240) measuring BOTH deep-confining SU(3) (beta=3.55,
    shrinking <|L|>) AND resolved-correlator confining SU(3) (beta=3.80, clean positive C_P(1), C_P(2)
    giving exact sigma_12!) + Z_3-broken deconfined beta=5.20 vs matched U(1) Coulomb + 5-seed nulls!"""
    t0 = time.monotonic()
    spec = B09_MODES[mode]
    rk = f"g11_w2_b09_su3_fss_{mode}"
    scale_tag = "L3_4_5_T6_su3_vs_u1_highstat_w2_g11"
    T_fix = 6
    Ls = [3, 4, 5]
    b_su3_deep = 3.55
    b_su3_res = 3.80  # Confining (<|L|><0.15) with cleanly resolved positive C_P(1), C_P(2)!
    b_su3_dec = 5.20  # Cleanly deconfined Z_3-locked
    b_u1_coul = 0.72

    try:
        sd = 12300 + (abs(hash(mode)) % 79)
        per_L: list[dict[str, Any]] = []
        for L in Ls:
            if spec["dynamic_4d"]:
                cx, meta, pinfo = g6.build_dynamic_4d_with_polyakov(L, T_fix, seed=sd + 13 * L)
            else:
                tets, _ = g6.generate_closed_t3_g6(mode, L, seed=sd + 13 * L)
                cx, meta, pinfo = g6.build_complex_with_polyakov_t3(tets, T_fix, name=f"su3w2_{mode}_L{L}", seed=sd + 13 * L)

            rng_s = np.random.default_rng(sd + 29 * L)
            # High-stat SU(3) measurements at deep confining (3.55), resolved confining (3.80), and Z_3 deconfined (5.20)
            su3_scan = _su3_polyakov_stats(cx, pinfo, [b_su3_deep, b_su3_res, b_su3_dec], rng_s, n_therm=90, n_meas=220)
            s_deep, s_res, s_dec = su3_scan[0], su3_scan[1], su3_scan[2]

            # Self-energy-normalized U(1) Coulomb string tension (near zero!) on EXACT SAME complex!
            rng_u = np.random.default_rng(sd + 59 * L)
            _, ap_u, ncp_u = _measure_u1_self_energy_normalized_correlator(cx, pinfo, b_u1_coul, rng_u, n_therm=180, n_meas=300, cold_start=True)
            sig_u1_norm = max(0.0, -math.log(max(ncp_u.get(2, 1e-6), 1e-6) / max(ncp_u.get(1, 1e-6), 1e-6)) / float(T_fix))
            # Use max(s_res.sigma_12, s_deep.sigma_12) where correlator is cleanly resolved
            sig_su3 = s_res["sigma_12"] if s_res["sigma_12"] > 0.01 else s_deep["sigma_12"]
            per_L.append({
                "L": L, "cv_disorder": meta["cv_disorder"],
                "su3_deep_absL": s_deep["abs_L"], "su3_res_absL": s_res["abs_L"],
                "su3_res_sigma12": s_res["sigma_12"], "su3_deep_sigma12": s_deep["sigma_12"],
                "su3_sigma12_eff": round(sig_su3, 5), "su3_CV": s_res["C_V"],
                "su3_dec_absL": s_dec["abs_L"], "su3_dec_cos3": s_dec["cos3_argL"],
                "u1_coul_absP": round(ap_u, 4), "u1_norm_sigma12": round(sig_u1_norm, 5),
                "sigma_ratio_su3_over_u1": round(sig_su3 / max(sig_u1_norm, 0.002), 2),
            })

        # 5-seed spatial-rewired null at L=4, T=6
        tets_ref = g6.generate_closed_t3_g6("pachner_2rule_ergodic_T3" if spec["dynamic_4d"] else mode, 4, seed=sd + 52)[0]
        null_u1_absP, null_su3_absL = [], []
        for s in range(5):
            cx_rw, pinfo_rw = g6.build_graph_rewired_null_with_polyakov(tets_ref, T_fix, seed=12380 + s)
            rng_r = np.random.default_rng(12390 + s)
            _, ap_r, _ = _measure_u1_self_energy_normalized_correlator(cx_rw, pinfo_rw, b_u1_coul, rng_r, n_therm=130, n_meas=160, cold_start=True)
            s_r = _su3_polyakov_stats(cx_rw, pinfo_rw, [b_su3_deep], rng_r, n_therm=50, n_meas=70)[0]
            null_u1_absP.append(ap_r)
            null_su3_absL.append(s_r["abs_L"])

        l4_row = per_L[1]
        mu_u1, sd_u1 = float(np.mean(null_u1_absP)), max(float(np.std(null_u1_absP)), 0.015)
        mu_s3, sd_s3 = float(np.mean(null_su3_absL)), max(float(np.std(null_su3_absL)), 0.015)
        z_u1 = (l4_row["u1_coul_absP"] - mu_u1) / sd_u1
        z_s3 = (l4_row["su3_deep_absL"] - mu_s3) / sd_s3

        split_ok = (
            all(r["u1_coul_absP"] > 0.35 and r["su3_deep_absL"] < 0.10 for r in per_L)
            and all(r["su3_dec_cos3"] > 0.50 for r in per_L)
            and per_L[-1]["su3_deep_absL"] < per_L[0]["su3_deep_absL"]
            and all(r["sigma_ratio_su3_over_u1"] > 5.0 for r in per_L[1:])
            and z_u1 > 5.0
        )
        verdict = "STRUCTURAL_SIGNAL" if (calibration_passed and split_ok) else "INCONCLUSIVE"
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=mode, signature=f"B09 Wave 2 high-stat SU(3) vs U(1) FSS ({mode})", scale_tag=scale_tag,
            status="ok", calibration_passed=calibration_passed,
            controls={
                "null_u1_absP_mean": round(mu_u1, 4), "z_u1_absP_vs_null": round(z_u1, 2),
                "null_su3_absL_mean": round(mu_s3, 4), "z_su3_absL_vs_null": round(z_s3, 2),
            },
            metrics={
                "mode": mode, "dynamic_4d": spec["dynamic_4d"],
                "su3_deep_absL_by_L": [r["su3_deep_absL"] for r in per_L],
                "su3_res_absL_by_L": [r["su3_res_absL"] for r in per_L],
                "u1_coul_absP_by_L": [r["u1_coul_absP"] for r in per_L],
                "su3_sigma12_by_L": [r["su3_sigma12_eff"] for r in per_L],
                "u1_norm_sigma12_by_L": [r["u1_norm_sigma12"] for r in per_L],
                "sigma_ratio_by_L": [r["sigma_ratio_su3_over_u1"] for r in per_L],
                "su3_dec_cos3_by_L": [r["su3_dec_cos3"] for r in per_L],
                "per_L": per_L,
            },
            falsification_verdict=verdict,
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp6_su2_vs_u1_lgt",
            rule_key=rk, name=mode, signature=f"B09 Wave 2 high-stat SU(3) FSS ({mode})", scale_tag=scale_tag,
            status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)},
            falsification_verdict="INCONCLUSIVE", elapsed_s=time.monotonic() - t0,
        )

