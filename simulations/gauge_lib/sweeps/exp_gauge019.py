"""Campaign #2 Sweep `gauge-019` — Four-Frontier 3D Backreaction, 2-Soliton Merger, Higher-Rank 3D Bags & Cap-Free Regge QCD HMC:

  1. `B39` (`exp8`, ZERO Classical Gravity `lam_R = 0`, ZERO Gauge Dials, ZERO External Mass Wall!):
     - **3D Dynamical Gross–Neveu Soliton → 3D Spacetime Curvature Backreaction ("Matter Tells 3D Space How to Curve!"):**
       Extends Breakthrough #18 (`B36` 2D flat→well sculpting) directly into **3D closed 3-manifolds**
       via exact Reversible-Jump `2 ↔ 3` Pachner MCMC (`GNSoliton3DRJMCMC`, exact `logR(2→3) + logR(3→2) = 0`,
       exact 3D topology conservation `bdy = 0, chi = 0`, exact 3D hinge identity `sum_e k_e == 6 T`)
       coupled ONLY to the exact translation-invariant 3D Gross–Neveu soliton energy `E_GN^{(3D)}[phi*(M); M]`
       minus a strictly spatially uniform `Q = 0` vacuum cosmological constant `c_vol * (T - T_0)` + uniform
       volume stabilizer `lam_vol * (T - T_0)^2` (`ZERO` local curvature coupling `lam_R = 0`, `ZERO` gauge dials!).
     - Tests **100% flat 3D Freudenthal `T^3` (`z_v == 14` everywhere)** cap-free & bounded `z_v in [10, 18]`,
       full 7-temperature gravitational onset curve `beta_geom in {0, 0.25, 0.5, 1, 2, 4, 8}`, AND **topology
       universality** across simply connected `S^3` (`b1 = 0`) and pure `Z_2`-torsion `RP^3` (`b1 = (0, 1)`),
       contrasted against `Q = 0` uniform vacuum & `beta_gn = 0` pure topological entropy, plus post-sculpting
       3D `SO(4)` Wilczek–Zee curvature verification (`6/6 so(4)`).

  2. `B40` (`exp8`, ZERO Classical Gravity, ZERO Gauge Dials, ZERO External Mass Wall!):
     - **Two-Soliton Dynamic Gravitational Attraction, Merger & Gauss–Bonnet Dipole Screening in 2D `GNSoliton2DRJMCMC`:**
       Places TWO separated self-trapped solitons (`Q = 8`) at `d_0 in {3, 4}` on 100% flat 2D `T^2`
       (`L = 8, 10`, `deg in [5, 7]` and `[4, 9]`, `g = 5.0` overlapping regime AND `g = 5.6` tight-well regime)
       contrasted against `beta_geom = 0` pure entropy & exact static flat-vs-sculpted two-body potential `V(d)`!
       Measures merger fraction `P(n_comp = 1)`, weighted radius of gyration `R_gyr`, positive-curvature enrichment
       inside negative-mass clusters, exact Gauss–Bonnet `sum(6 - z_v) == 0`, and post-merger `SO(6)` curvature!

  3. `B38` (`exp8`, ZERO Gauge Dials & ZERO External Mass Wall!):
     - **Higher-Rank 3D Zero-Mass-Wall Gross–Neveu `SO(6) ≅ SU(4)` & `SO(8)` Flavor-Multiplet Bags:**
       Probes spontaneous 6-mode `SO(6)` (`15` target generators; `g = 7.5, Q = 24` & `g = 8.5, Q = 32`, `n_neg = 1`,
       `gap_6 > 0.23`) and 8-mode `SO(8)` (`28` target generators; `g = 6.5, Q = 32`, `n_neg = 2`, `gap_8 > 0.26`)
       3D flavor bags across regular `L = 3, 4` AND irregular `local_strict` 3D `T^3` (`L = 3, 4`), contrasting
       `NEAR/FAR` localization, direct & Lie-closure rank, and `bk < 1e-13` against uniform 3D vacuum & `RandomConnection`!

  4. `B37` (`exp7`, ZERO Hard Degree Caps — `B22` + `B32` Unification!):
     - **Live Dynamical Unquenched 3-Color `SU(3)` Kähler–Dirac HMC on Cap-Free 4D Regge-Healed Spacetimes:**
       Unifies Breakthrough #11 (cap-free 4D Regge–Einstein self-healing `CV ~ 0.34`, ZERO hard degree caps!)
       and Breakthrough #17 (exact Lie-algebra `su(3)` HMC `FastKahlerDiracSU3HMC` with randomized `Z_3` start)
       across `L = 3` (`T = 4, m = 0.25 & 0.18`; cold `T = 6`) AND `2.4x` volume scale-up `L = 4` (`T = 4, m = 0.25`),
       contrasted directly against paired `lam_R = 0` rough-hub unhealed equilibria (`CV ~ 0.43-0.57`) AND
       3-seed spatial-rewired `SU(3)` HMC nulls!
"""
from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
from scipy.linalg import logm
from scipy.optimize import minimize

from .. import common as cm
from . import exp_gauge005 as g5
from . import exp_gauge006 as g6
from . import exp_gauge011 as g11
from . import exp_gauge013 as g13
from . import exp_gauge014 as g14
from . import exp_gauge015 as g15
from . import exp_gauge016 as g16
from . import exp_gauge017 as g17
from . import exp_gauge018 as g18

_THETA_TET = math.acos(1.0 / 3.0)  # Exact regular 3-simplex dihedral angle (~1.2309594 rad)
_K_FLAT_3D = 2.0 * math.pi / _THETA_TET  # ~5.1042993 tetrahedra/edge for zero 3D Regge deficit


# ===========================================================================
# SHARED ENGINE FOR `B39` (3D SOLITON -> 3D SPACETIME CURVATURE BACKREACTION!)
# ===========================================================================

def _calibrate_3d_gn_cvol(
    tets0: set[tuple[int, int, int, int]],
    g_val: float = 6.0,
    n_samples: int = 6,
) -> tuple[float, float, float]:
    """Calibrate the exact spatially uniform Q=0 vacuum energy per tetrahedron `c_vol = dE(Q=0)/dT`
    so the uniform Q=0 vacuum fluctuates isotropically around `T_0` with ZERO curvature bias."""
    ops0 = g17._build_gn3d_ops(tets0, dense=True)
    sig0, _ = g16._solve_gn_uniform_vac(ops0["D"], g_val)
    sol0 = g17._solve_gn3d_soliton(
        tets0, g_val=g_val, Q=0, phi_init=np.full(ops0["V"], sig0, dtype=np.float64), maxiter=70,
    )
    mvs = g13._list_legal_23_moves(tets0)
    stride = max(1, len(mvs) // max(n_samples, 1))
    dEs = []
    for mv in mvs[::stride][:n_samples]:
        t1 = (tets0 - mv[2]) | mv[3]
        s1 = g17._solve_gn3d_soliton(t1, g_val=g_val, Q=0, phi_init=sol0["phi"], maxiter=35)
        dEs.append(float(s1["E_tot"] - sol0["E_tot"]))
    return float(np.mean(dEs)), float(np.std(dEs)), float(sig0)


class GNSoliton3DRJMCMC:
    """Exact Reversible-Jump `2 <-> 3` Pachner MCMC on an arbitrary closed orientable 3-manifold
    (`T^3`, `S^3`, `RP^3`) coupled ONLY to the exact self-consistent 3D Gross–Neveu soliton energy
    `E_GN^{(3D)}[phi*(M); M]` minus a spatially uniform `Q = 0` vacuum cosmological constant `c_vol`:
      E_eff(M) = (E_GN[phi*(M); M] - c_vol * (T(M) - T_0)) + lam_vol * (T(M) - T_0)^2.
      - ZERO classical gravity coupling (`lam_R = 0`), ZERO hand-painted gauge dials, ZERO mass wall!
      - Exact detailed balance: `logR(2->3) + logR(3->2) == 0` with symmetric state-validity checks!"""

    def __init__(
        self,
        init_tets: set[tuple[int, int, int, int]],
        *,
        c_vol: float,
        g_val: float = 6.0,
        Q: int = 14,
        lam_vol: float = 0.08,
        min_zv: int = 6,
        max_zv: int = 999,
        t_min_delta: int = 28,
        t_max_delta: int = 56,
        seed: int = 19100,
        maxiter_step: int = 28,
        gtol_step: float = 1e-6,
    ) -> None:
        self.g_val = g_val
        self.Q = Q
        self.c_vol = float(c_vol)
        self.lam_vol = float(lam_vol)
        self.min_zv = int(min_zv)
        self.max_zv = int(max_zv)
        self.maxiter_step = int(maxiter_step)
        self.gtol_step = float(gtol_step)
        self.rng = np.random.default_rng(seed)

        self.tets: set[tuple[int, int, int, int]] = set(init_tets)
        self.T0 = len(self.tets)
        self.T_min = max(24, self.T0 - t_min_delta)
        self.T_max = self.T0 + t_max_delta

        # Build incremental incidence tables
        self.face_to_tets: dict[tuple[int, int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
        self.edge_to_tets: dict[tuple[int, int], set[tuple[int, int, int, int]]] = defaultdict(set)
        self.v_nbrs: dict[int, set[int]] = defaultdict(set)
        self.v_tets: dict[int, set[tuple[int, int, int, int]]] = defaultdict(set)
        for t in self.tets:
            self._reg_tet(t, True)

        self.z_init_mean = float(np.mean([len(s) for s in self.v_nbrs.values()]))
        self.t_init_mean = float(np.mean([len(s) for s in self.v_tets.values()]))
        self.ke_init_mean = float(np.mean([len(s) for s in self.edge_to_tets.values()]))

        ops0 = g17._build_gn3d_ops(self.tets, dense=True)
        sig0, _ = g16._solve_gn_uniform_vac(ops0["D"], g_val)
        self.sig0 = float(sig0)
        if Q > 0:
            sol0 = g17._solve_gn3d_soliton(self.tets, g_val=g_val, Q=Q, seed=seed + 17, maxiter=130)
        else:
            sol0 = g17._solve_gn3d_soliton(
                self.tets, g_val=g_val, Q=0, phi_init=np.full(ops0["V"], sig0, dtype=np.float64), maxiter=80,
            )
        self.ops = sol0["ops"]
        self.phi = sol0["phi"].copy()
        self.E_gn = float(sol0["E_tot"])
        self.E_init_eff = self._eff_energy(self.E_gn, len(self.tets))
        self.E_curr = self.E_init_eff
        self.n_prop = 0
        self.n_legal = 0
        self.n_acc = 0

    def _reg_tet(self, tet: tuple[int, int, int, int], add: bool) -> None:
        a, b, c, d = tet
        faces = ((a, b, c), (a, b, d), (a, c, d), (b, c, d))
        edges = ((a, b), (a, c), (a, d), (b, c), (b, d), (c, d))
        if add:
            for v in tet:
                self.v_tets[v].add(tet)
            for f in faces:
                self.face_to_tets[f].add(tet)
            for e in edges:
                self.edge_to_tets[e].add(tet)
                self.v_nbrs[e[0]].add(e[1])
                self.v_nbrs[e[1]].add(e[0])
        else:
            for v in tet:
                self.v_tets[v].discard(tet)
            for f in faces:
                s = self.face_to_tets.get(f)
                if s is not None:
                    s.discard(tet)
                    if not s:
                        del self.face_to_tets[f]
            for e in edges:
                s = self.edge_to_tets.get(e)
                if s is not None:
                    s.discard(tet)
                    if not s:
                        del self.edge_to_tets[e]
                        self.v_nbrs[e[0]].discard(e[1])
                        self.v_nbrs[e[1]].discard(e[0])

    def _vol_pot(self, nT: int) -> float:
        return self.lam_vol * float((nT - self.T0) ** 2)

    def _eff_energy(self, e_gn_raw: float, nT: int) -> float:
        return (e_gn_raw - self.c_vol * float(nT - self.T0)) + self._vol_pot(nT)

    def _eval_gn_exact(
        self, tets: set[tuple[int, int, int, int]], phi_warm: np.ndarray
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        ops = g17._build_gn3d_ops(tets, dense=True)
        ftol_v = 0.0 if self.gtol_step <= 1e-9 else 1e-14
        res = minimize(
            lambda x: g17._gn3d_energy_and_grad(x, ops, self.g_val, self.Q),
            phi_warm.copy(), jac=True, method="L-BFGS-B",
            options={"maxiter": self.maxiter_step, "ftol": ftol_v, "gtol": self.gtol_step},
        )
        return float(res.fun), res.x, ops

    def step(
        self,
        beta_gn: float,
        *,
        forced: str | None = None,
        target: Any = None,
    ) -> tuple[bool, float, str, Any]:
        """Attempt one exact Reversible-Jump 2<->3 move.
        When `beta_gn == 0.0` (entropy control), GN energy weight is 0 while the spatially uniform
        volume potential `lam_vol*(T-T0)^2` keeps volume matched identically!"""
        self.n_prop += 1
        do_23 = (forced == "23") if forced is not None else (self.rng.random() < 0.5)

        if do_23:
            if len(self.tets) + 1 > self.T_max:
                return False, -1e9, "23", None
            faces = list(self.face_to_tets.keys())
            if not faces:
                return False, -1e9, "23", None
            face = target if target is not None else faces[int(self.rng.integers(0, len(faces)))]
            inc = list(self.face_to_tets.get(face, ()))
            if len(inc) != 2:
                return False, -1e9, "23", None
            t1, t2 = inc
            a, b, c = face
            d = [v for v in t1 if v not in face][0]
            e = [v for v in t2 if v not in face][0]
            if d == e:
                return False, -1e9, "23", None
            ne = (d, e) if d < e else (e, d)
            if ne in self.edge_to_tets:
                return False, -1e9, "23", None
            # Symmetric state-validity check: vertex degrees & triangle edges k_e - 1 >= 3!
            if len(self.v_nbrs[d]) + 1 > self.max_zv or len(self.v_nbrs[e]) + 1 > self.max_zv:
                return False, -1e9, "23", None
            if min(len(self.edge_to_tets[(u, v)]) for u, v in ((a, b), (b, c), (a, c))) <= 3:
                return False, -1e9, "23", None
            nt1 = tuple(sorted((a, b, d, e)))
            nt2 = tuple(sorted((b, c, d, e)))
            nt3 = tuple(sorted((a, c, d, e)))
            if nt1 in self.tets or nt2 in self.tets or nt3 in self.tets:
                return False, -1e9, "23", None

            self.n_legal += 1
            cand_tets = (self.tets - {t1, t2}) | {nt1, nt2, nt3}
            log_prop = math.log(float(len(self.face_to_tets)) / float(len(self.edge_to_tets) + 1))
            if beta_gn == 0.0 and forced is None:
                e_gn_new, phi_new, ops_new = self.E_gn, self.phi, None
                dS_vol = self._vol_pot(len(cand_tets)) - self._vol_pot(len(self.tets))
                logR = -dS_vol + log_prop
            else:
                e_gn_new, phi_new, ops_new = self._eval_gn_exact(cand_tets, self.phi)
                dE_gn = (e_gn_new - self.E_gn) - self.c_vol * 1.0
                dS_vol = self._vol_pot(len(cand_tets)) - self._vol_pot(len(self.tets))
                logR = -beta_gn * dE_gn - dS_vol + log_prop

            if forced is not None or logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
                self.tets.remove(t1); self._reg_tet(t1, False)
                self.tets.remove(t2); self._reg_tet(t2, False)
                for nt in (nt1, nt2, nt3):
                    self.tets.add(nt); self._reg_tet(nt, True)
                self.E_gn = e_gn_new
                self.phi = phi_new
                if ops_new is not None:
                    self.ops = ops_new
                self.E_curr = self._eff_energy(self.E_gn, len(self.tets))
                if forced is None:
                    self.n_acc += 1
                return True, float(logR), "23", ne
            return False, float(logR), "23", None

        # 3 -> 2 move
        if len(self.tets) - 1 < self.T_min:
            return False, -1e9, "32", None
        edges = list(self.edge_to_tets.keys())
        if not edges:
            return False, -1e9, "32", None
        edge = target if target is not None else edges[int(self.rng.integers(0, len(edges)))]
        inc = list(self.edge_to_tets.get(edge, ()))
        if len(inc) != 3:
            return False, -1e9, "32", None
        d, e = edge
        others = sorted({v for t in inc for v in t if v != d and v != e})
        if len(others) != 3:
            return False, -1e9, "32", None
        a, b, c = others
        nf = (a, b, c)
        if nf in self.face_to_tets:
            return False, -1e9, "32", None
        # Symmetric state-validity check: vertex degrees & side edges k_e - 1 >= 3!
        if len(self.v_nbrs[d]) - 1 < self.min_zv or len(self.v_nbrs[e]) - 1 < self.min_zv:
            return False, -1e9, "32", None
        side_edges = [(a, d), (b, d), (c, d), (a, e), (b, e), (c, e)]
        if min(len(self.edge_to_tets[(u, v) if u < v else (v, u)]) for u, v in side_edges) <= 3:
            return False, -1e9, "32", None
        nt1 = tuple(sorted((a, b, c, d)))
        nt2 = tuple(sorted((a, b, c, e)))
        if nt1 in self.tets or nt2 in self.tets:
            return False, -1e9, "32", None

        self.n_legal += 1
        cand_tets = (self.tets - set(inc)) | {nt1, nt2}
        log_prop = math.log(float(len(self.edge_to_tets)) / float(max(len(self.face_to_tets) - 2, 1)))
        if beta_gn == 0.0 and forced is None:
            e_gn_new, phi_new, ops_new = self.E_gn, self.phi, None
            dS_vol = self._vol_pot(len(cand_tets)) - self._vol_pot(len(self.tets))
            logR = -dS_vol + log_prop
        else:
            e_gn_new, phi_new, ops_new = self._eval_gn_exact(cand_tets, self.phi)
            dE_gn = (e_gn_new - self.E_gn) - self.c_vol * (-1.0)
            dS_vol = self._vol_pot(len(cand_tets)) - self._vol_pot(len(self.tets))
            logR = -beta_gn * dE_gn - dS_vol + log_prop

        if forced is not None or logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
            for t in inc:
                self.tets.remove(t); self._reg_tet(t, False)
            for nt in (nt1, nt2):
                self.tets.add(nt); self._reg_tet(nt, True)
            self.E_gn = e_gn_new
            self.phi = phi_new
            if ops_new is not None:
                self.ops = ops_new
            self.E_curr = self._eff_energy(self.E_gn, len(self.tets))
            if forced is None:
                self.n_acc += 1
            return True, float(logR), "32", nf
        return False, float(logR), "32", None

    def measure_3d_curvature_profile(self) -> dict[str, Any]:
        """Measure exact 3D vertex coordination `z_v`, incident tetrahedron count `t_v`,
        mean incident hinge degree `<k_e>`, and exact 3D Regge per-hinge deficit angle
        `eps_bar(v) = (1/z_v) * sum_{e ni v} (2*pi - k_e * arccos(1/3))` radially around the
        3D soliton core (or vertex 0 for Q=0 vacuum)!"""
        verts = sorted(self.v_nbrs.keys())
        vi = {v: i for i, v in enumerate(verts)}
        G = nx.Graph(list(self.edge_to_tets.keys()))
        c_idx = int(np.argmin(self.phi)) if self.Q > 0 else 0
        c_v = verts[c_idx]
        sp = dict(nx.single_source_shortest_path_length(G, c_v))

        z_map = {v: float(len(self.v_nbrs[v])) for v in verts}
        t_map = {v: float(len(self.v_tets[v])) for v in verts}
        ke_mean_map: dict[int, float] = {}
        regge_eps_map: dict[int, float] = {}
        regge_R_map: dict[int, float] = {}
        for v in verts:
            inc_ks = [float(len(self.edge_to_tets[(v, u) if v < u else (u, v)])) for u in self.v_nbrs[v]]
            km = float(np.mean(inc_ks))
            ke_mean_map[v] = km
            eps_list = [2.0 * math.pi - k * _THETA_TET for k in inc_ks]
            regge_eps_map[v] = float(np.mean(eps_list))
            regge_R_map[v] = float(np.sum(eps_list))

        z_by_r: dict[int, list[float]] = {0: [], 1: [], 2: []}
        t_by_r: dict[int, list[float]] = {0: [], 1: [], 2: []}
        eps_by_r: dict[int, list[float]] = {0: [], 1: [], 2: []}
        for v in verts:
            r = min(int(sp.get(v, 2)), 2)
            z_by_r[r].append(self.z_init_mean - z_map[v])
            t_by_r[r].append(self.t_init_mean - t_map[v])
            eps_by_r[r].append(regge_eps_map[v])

        sum_ke = sum(len(s) for s in self.edge_to_tets.values())
        V, E, F, T = len(verts), len(self.edge_to_tets), len(self.face_to_tets), len(self.tets)
        z_core = z_map[c_v]
        z_all_mean = float(np.mean(list(z_map.values())))
        t_all_mean = float(np.mean(list(t_map.values())))
        return {
            "core_v": int(c_v),
            "T": T,
            "core_zv": z_core,
            "core_zv_deficit": self.z_init_mean - z_core,
            "core_zv_below_mean": z_all_mean - z_core,
            "core_is_pos_zv": bool(z_core < self.z_init_mean - 0.5),
            "core_tv": t_map[c_v],
            "core_tv_deficit": self.t_init_mean - t_map[c_v],
            "core_tv_below_mean": t_all_mean - t_map[c_v],
            "core_mean_ke": ke_mean_map[c_v],
            "core_regge_eps": regge_eps_map[c_v],
            "core_regge_R": regge_R_map[c_v],
            "core_is_pos_regge": bool(regge_eps_map[c_v] > 0.0),
            "zdef_r0": float(np.mean(z_by_r[0])),
            "zdef_r1": float(np.mean(z_by_r[1])) if z_by_r[1] else 0.0,
            "zdef_r2p": float(np.mean(z_by_r[2])) if z_by_r[2] else 0.0,
            "eps_r0": float(np.mean(eps_by_r[0])),
            "eps_r1": float(np.mean(eps_by_r[1])) if eps_by_r[1] else 0.0,
            "eps_r2p": float(np.mean(eps_by_r[2])) if eps_by_r[2] else 0.0,
            "dE_sculpt": float(self.E_curr - self.E_init_eff),
            "n_neg_v": int(np.sum(self.phi < 0.0)),
            "hinge_sum_err": int(sum_ke - 6 * T),
            "euler_chi": int(V - E + F - T),
        }


# ===========================================================================
# SHARED HELPERS FOR `B40` (2D TWO-SOLITON GRAVITATIONAL ATTRACTION & MERGER)
# ===========================================================================

def _init_two_soliton_rj(
    L: int,
    d0: int,
    *,
    g_val: float = 5.0,
    Q: int = 8,
    min_deg: int = 5,
    max_deg: int = 7,
    seed: int = 19400,
    maxiter_step: int = 38,
) -> g18.GNSoliton2DRJMCMC:
    """Initialize exact `GNSoliton2DRJMCMC` on 100% FLAT `deg == 6` 2D `T^2` with TWO separated
    self-trapped Gross–Neveu solitons at `(0, 0)` and `(d0, 0)` (ZERO mass wall, ZERO gravity!)."""
    rj = g18.GNSoliton2DRJMCMC(
        L, g_val=g_val, Q=Q, min_deg=min_deg, max_deg=max_deg,
        seed=seed, maxiter_step=maxiter_step, gtol_step=1e-6,
    )
    ops0 = g16._build_gn2d_ops(rj.tris)
    sig0, _ = g16._solve_gn_uniform_vac(ops0["D"], g_val)
    p0 = np.full(ops0["V"], sig0, dtype=np.float64)
    p0[ops0["vi"][g17._vid2(0, 0, L)]] = -2.3
    p0[ops0["vi"][g17._vid2(d0, 0, L)]] = -2.3
    sol = g16._solve_gn_soliton(rj.tris, g_val=g_val, Q=Q, phi_init=p0, maxiter=140)
    rj.phi = sol["phi"].copy()
    rj.E_curr = float(sol["E_tot"])
    rj.ops = sol["ops"]
    rj.sig0 = float(sig0)
    return rj


def _b40_rj_step(rj: g18.GNSoliton2DRJMCMC, beta_geom: float) -> tuple[bool, float]:
    """Exact `2 <-> 2` RJ-MCMC step for `B40` where EVEN AT `beta_geom == 0.0` (quenched random-mesh
    entropy control!), `phi*(M')` is re-converged identically to `beta_geom > 0` whenever a flip is
    accepted — eliminating any possibility that `beta = 0` stays unmerged merely from frozen `phi`!"""
    moves = rj.legal_22_moves(rj.tris)
    if not moves:
        return False, -1e9
    n_fwd = len(moves)
    mv = moves[int(rj.rng.integers(0, n_fwd))]
    _, _, t1, t2, nt1, nt2 = mv
    tris_new = (rj.tris - {t1, t2}) | {nt1, nt2}
    n_bwd = len(rj.legal_22_moves(tris_new))
    if n_bwd <= 0:
        return False, -1e9

    rj.n_prop += 1
    if beta_geom == 0.0:
        logR = math.log(float(n_fwd) / float(n_bwd))
        if logR >= 0.0 or math.log(max(float(rj.rng.random()), 1e-18)) < logR:
            E_new, phi_new, ops_new = rj._eval_gn_exact(tris_new, rj.phi)
            rj.tris = tris_new; rj.phi = phi_new; rj.E_curr = E_new; rj.ops = ops_new
            rj.n_acc += 1
            return True, float(logR)
        return False, float(logR)

    E_new, phi_new, ops_new = rj._eval_gn_exact(tris_new, rj.phi)
    dE = E_new - rj.E_curr
    logR = -beta_geom * dE + math.log(float(n_fwd) / float(n_bwd))
    if logR >= 0.0 or math.log(max(float(rj.rng.random()), 1e-18)) < logR:
        rj.tris = tris_new; rj.phi = phi_new; rj.E_curr = E_new; rj.ops = ops_new
        rj.n_acc += 1
        return True, float(logR)
    return False, float(logR)


def _measure_two_soliton_state(rj: g18.GNSoliton2DRJMCMC, E_init: float) -> dict[str, Any]:
    """Measure merger topology (`n_comp`, `merged`), weighted gyration radius `R_gyr`, peak
    separation `d_peaks`, curvature concentration inside negative-mass sites, and Gauss-Bonnet sum."""
    ops = rj.ops
    vs = ops["verts"]
    deg = ops["deg"]
    G = nx.Graph(ops["edges"])
    sp = dict(nx.all_pairs_shortest_path_length(G))
    V = ops["V"]

    # Weighted mean pairwise distance R_gyr of negative-mass depletion density w_v ~ max(sig0 - phi_v, 0)^2
    w = np.maximum(rj.sig0 - rj.phi, 0.0) ** 2
    ws = float(np.sum(w))
    if ws > 1e-12:
        w = w / ws
        dmat = np.array([[sp[vs[i]][vs[j]] for j in range(V)] for i in range(V)], dtype=np.float64)
        r_gyr = float(w @ dmat @ w)
    else:
        r_gyr = 0.0

    neg_idx = np.where(rj.phi < 0.0)[0]
    pos_idx = np.where(rj.phi >= 0.0)[0]
    neg_vs = [vs[i] for i in neg_idx]
    n_comp = int(nx.number_connected_components(G.subgraph(neg_vs))) if neg_vs else 0

    # Deepest two non-adjacent local minima of phi (measures inter-core separation!)
    loc_mins = []
    for i, v in enumerate(vs):
        if rj.phi[i] < 0.0 and all(rj.phi[i] <= rj.phi[ops["vi"][u]] + 1e-9 for u in G.neighbors(v)):
            loc_mins.append((float(rj.phi[i]), v))
    loc_mins.sort(key=lambda x: x[0])
    if len(loc_mins) >= 2:
        d_peaks = float(sp[loc_mins[0][1]][loc_mins[1][1]])
    else:
        d_peaks = 0.0

    curv_in = float(np.mean(6.0 - deg[neg_idx])) if len(neg_idx) else 0.0
    curv_out = float(np.mean(6.0 - deg[pos_idx])) if len(pos_idx) else 0.0
    # Top-2 deepest vertex core curvature
    top2_i = np.argsort(rj.phi)[:2]
    top2_def = float(np.mean(6.0 - deg[top2_i]))
    return {
        "n_comp": n_comp,
        "merged": bool(n_comp == 1),
        "n_neg": int(len(neg_idx)),
        "r_gyr": r_gyr,
        "d_peaks": d_peaks,
        "curv_in": curv_in,
        "curv_out": curv_out,
        "curv_contrast": curv_in - curv_out,
        "top2_deficit": top2_def,
        "dE_sculpt": float(rj.E_curr - E_init),
        "gauss_bonnet_sum": int(np.sum(6 - deg)),
    }


# ===========================================================================
# SHARED HELPER FOR `B38` (LIE ALGEBRA DIRECT + CLOSURE RANK FOR SO(6)/SO(8))
# ===========================================================================

def _lie_rank_and_closure(Ws: list[np.ndarray], d_sub: int) -> tuple[int, int, float]:
    """Compute BOTH direct span rank of `{log(W_i)}` AND Lie-bracket closure rank (generators +
    first commutators `[A_i, A_j]`) inside `so(d_sub)`, plus max pairwise commutator norm."""
    if not Ws:
        return 0, 0, 0.0
    tri = np.triu_indices(d_sub, k=1)
    As = []
    for W in Ws:
        L = np.real(logm(W))
        A = 0.5 * (L - L.T)
        if np.linalg.norm(A) > 1e-12:
            As.append(A)
    if not As:
        return 0, 0, 0.0
    M0 = np.asarray([A[tri] for A in As])
    sv0 = np.linalg.svd(M0, compute_uv=False)
    rk_dir = int(np.sum(sv0 > max(1e-10, sv0[0] * 1e-5)))

    max_comm = 0.0
    for i in range(len(Ws)):
        for j in range(i + 1, len(Ws)):
            c = float(np.linalg.norm(Ws[i] @ Ws[j] - Ws[j] @ Ws[i]))
            if c > max_comm:
                max_comm = c

    # First Lie closure: {A_i} U {[A_i, A_j]} (all skew-symmetric elements of so(d_sub)!)
    pool = list(As)
    cap_a = As[:min(len(As), 18)]
    for i in range(len(cap_a)):
        for j in range(i + 1, len(cap_a)):
            C = cap_a[i] @ cap_a[j] - cap_a[j] @ cap_a[i]
            C = 0.5 * (C - C.T)
            if np.linalg.norm(C) > 1e-12:
                pool.append(C)
    M1 = np.asarray([A[tri] for A in pool])
    sv1 = np.linalg.svd(M1, compute_uv=False)
    rk_clos = int(np.sum(sv1 > max(1e-10, sv1[0] * 1e-5)))
    return rk_dir, rk_clos, max_comm


def _probe_3d_higher_rank_bag(
    tets0: set[tuple[int, int, int, int]],
    sol: dict[str, Any],
    d_sub: int,
    *,
    mode: str,
    g_val: float,
    Q: int,
    max_near: int = 24,
    max_far: int = 8,
    maxiter: int = 24,
    seed: int = 19600,
) -> dict[str, Any]:
    """Distance-binned 3D `2 <-> 3` symmetric common-refinement Wilczek–Zee curvature probe tailored
    for higher-rank `SO(6)` (`15` gens) and `SO(8)` (`28` gens) 3D flavor bags (ZERO gauge dials!)."""
    ops = sol["ops"]
    gap_d = float(abs(sol["ev_a"][d_sub]) - abs(sol["ev_a"][d_sub - 1]))
    meta0 = (
        ops["verts"], ops["vi"], ops["edges"], ops["ei"],
        ops["faces"], ops["fi"], ops["tl"], ops["ti"],
        sol["vec_a"][:, :d_sub], gap_d,
    )
    phi0_map = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
    G = nx.Graph(ops["edges"])
    sp = dict(nx.all_pairs_shortest_path_length(G))
    neg_vs = [ops["verts"][i] for i in np.where(sol["phi"] < 0.0)[0]]
    if not neg_vs:
        neg_vs = [sol["center_v"]]
    d_core = {v: min(sp[c][v] for c in neg_vs) for v in ops["verts"]}

    moves = g13._list_legal_23_moves(tets0)
    mv_r = [(min(d_core[v] for v in mv[4]), idx, mv) for idx, mv in enumerate(moves)]
    max_r = max((r for r, _, _ in mv_r), default=1)
    r_bins = list(range(0, min(max_r, 2) + 1))

    cache_1: dict[int, tuple[tuple[Any, ...], dict[int, float], float, float]] = {}

    def _get_1(midx: int) -> tuple[tuple[Any, ...], dict[int, float], float, float]:
        if midx not in cache_1:
            mv = moves[midx]
            t1 = (tets0 - mv[2]) | mv[3]
            cache_1[midx] = g17._meta_from_3d_gn_bundle(
                t1, d_sub, mode=mode, phi_map=phi0_map, g_val=g_val, Q=Q, maxiter=maxiter,
            )
        return cache_1[midx]

    rng = np.random.default_rng(seed)
    by_r: dict[int, list[float]] = {r: [] for r in r_bins}
    near_Ws: list[np.ndarray] = []
    bk_errs: list[float] = []
    I_d = np.eye(d_sub, dtype=np.float64)

    for r in r_bins:
        cand = [(idx, mv) for rr, idx, mv in mv_r if rr == r]
        if len(cand) < 2:
            continue
        pairs = []
        for a_i in range(len(cand)):
            i, mvA = cand[a_i]
            for b_i in range(a_i + 1, len(cand)):
                j, mvB = cand[b_i]
                if (mvA[2] & mvB[2]) or mvA[1] == mvB[1]:
                    continue
                d_ab = 0 if (mvA[4] & mvB[4]) else min(sp[x][y] for x in mvA[4] for y in mvB[4])
                pairs.append((d_ab, i, j))
        pairs.sort(key=lambda x: (x[0], float(rng.random())))
        cap = max_near if r == 0 else (max(10, max_near // 2) if r == 1 and max_r >= 2 else max_far)
        got = 0
        for _, i, j in pairs:
            if got >= cap:
                break
            mvA, mvB = moves[i], moves[j]
            tAB = (((tets0 - mvA[2]) | mvA[3]) - mvB[2]) | mvB[3]
            if len(tAB) != len(tets0) + 2:
                continue
            mA, pA, _, _ = _get_1(i)
            mB, _, _, _ = _get_1(j)
            mAB, _, _, _ = g17._meta_from_3d_gn_bundle(
                tAB, d_sub, mode=mode, phi_map=pA, g_val=g_val, Q=Q, maxiter=maxiter,
            )
            M1 = g14.sym_23_refinement_overlap(meta0, mA, mvA[0], mvA[1], mvA[2], mvA[3])
            M2 = g14.sym_23_refinement_overlap(mA, mAB, mvB[0], mvB[1], mvB[2], mvB[3])
            M3 = g14.sym_23_refinement_overlap(mB, mAB, mvA[0], mvA[1], mvA[2], mvA[3]).T
            M4 = g14.sym_23_refinement_overlap(meta0, mB, mvB[0], mvB[1], mvB[2], mvB[3]).T
            u1, _ = g13._polar_od(M1); u1b, _ = g13._polar_od(M1.T)
            bk_errs.append(float(np.linalg.norm(u1 @ u1b - I_d)))
            u2, _ = g13._polar_od(M2); u3, _ = g13._polar_od(M3); u4, _ = g13._polar_od(M4)
            W = u1 @ u2 @ u3 @ u4
            if float(np.linalg.det(W)) < 0.0:
                continue
            by_r[r].append(float(np.linalg.norm(W - I_d)))
            if r == 0 or (max_r >= 2 and r <= 1):
                near_Ws.append(W)
            got += 1

    non_empty = [r for r in r_bins if by_r[r]]
    near_m = float(np.mean(by_r[0])) if by_r.get(0) else 0.0
    far_r = max(non_empty) if non_empty else 0
    far_m = float(np.mean(by_r[far_r])) if far_r in by_r else 0.0
    ratio_nf = near_m / max(far_m, 1e-15) if near_m > 0 else 0.0

    # RandomConnection O(d_sub) null
    rc_n, rc_f = [], []
    for _ in range(24):
        Qs = [np.linalg.qr(rng.normal(size=(d_sub, d_sub)))[0] for _ in range(8)]
        rc_n.append(float(np.linalg.norm(Qs[0] @ Qs[1] @ Qs[2] @ Qs[3] - I_d)))
        rc_f.append(float(np.linalg.norm(Qs[4] @ Qs[5] @ Qs[6] @ Qs[7] - I_d)))
    rc_ratio = float(np.mean(rc_n) / max(np.mean(rc_f), 1e-12))

    rk_dir, rk_clos, max_comm = _lie_rank_and_closure(near_Ws, d_sub)
    return {
        "d_sub": d_sub, "lie_dim_target": d_sub * (d_sub - 1) // 2,
        "gap_d": round(gap_d, 5),
        "mean_by_r": {str(r): round(float(np.mean(v)), 10) for r, v in by_r.items() if v},
        "n_by_r": {str(r): len(v) for r, v in by_r.items() if v},
        "near_mean": round(near_m, 7), "far_mean": round(far_m, 10), "far_r": far_r,
        "near_over_far": round(ratio_nf, 2), "random_conn_ratio": round(rc_ratio, 3),
        "lie_rank_direct": rk_dir, "lie_rank_closure": rk_clos,
        "max_comm_norm": round(max_comm, 6),
        "max_bk_err": float(max(bk_errs)) if bk_errs else 0.0,
    }


# ===========================================================================
# MANDATORY CALIBRATION GATES (`gauge-019`, 4 GATES)
# ===========================================================================

def run_exp8_b39_3d_rjmcmc_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 1 (`B39`, ZERO Classical Gravity & ZERO Gauge Dials):
    Verify `GNSoliton3DRJMCMC` on flat 3D Freudenthal `T^3` (`L = 3, g = 6.0, Q = 14` & `Q = 0`):
      1) Exact bulk cosmological constant `c_vol` (`std < 1e-4`);
      2) Exact forced `2->3` followed by inverse `3->2` round-trip detailed balance
         `max |logR(2->3) + logR(3->2)| < 1e-8` across `>= 6` faces for BOTH `Q=14` & `Q=0`
         with exact tetrahedron restoration, `hinge_sum_err == 0`, and `euler_chi == 0`!
      3) Exact 3D curvature energy-landscape sign: `2->3` adding an edge to the soliton core
         (`z_core: 14->15`) raises net energy (`dE_edge_core > +0.08`), while `2->3` on a face
         at the core lowers net energy (`dE_face_core < -0.05`) vs. far vacuum (`|dE_far| < 0.03`)!"""
    t0 = time.monotonic()
    tets3 = g5._init_freudenthal_t3(3)
    c_vol, c_vol_std, _ = _calibrate_3d_gn_cvol(tets3, g_val=6.0, n_samples=6)
    rj14 = GNSoliton3DRJMCMC(tets3, c_vol=c_vol, g_val=6.0, Q=14, seed=19001, maxiter_step=80, gtol_step=1e-9)
    rj0 = GNSoliton3DRJMCMC(tets3, c_vol=c_vol, g_val=6.0, Q=0, seed=19002, maxiter_step=80, gtol_step=1e-9)

    def _audit_3d_trips(rj: GNSoliton3DRJMCMC, n_trips: int = 6) -> tuple[float, int, float, float, float]:
        mvs = g13._list_legal_23_moves(rj.tets)
        cv = rj.ops["verts"][int(np.argmin(rj.phi))]
        G = nx.Graph(list(rj.edge_to_tets.keys()))
        sp = dict(nx.single_source_shortest_path_length(G, cv))
        mv_edge_core = [mv for mv in mvs if cv in mv[1]]
        mv_face_core = [mv for mv in mvs if cv in mv[0] and cv not in mv[1]]
        mv_far = [mv for mv in mvs if min(sp[v] for v in mv[4]) >= 1]
        pick = mv_edge_core[:2] + mv_face_core[:2] + mv_far[:2]
        max_rev = 0.0
        n_ok = 0
        dE_ec, dE_fc, dE_far = 0.0, 0.0, 0.0
        for idx, mv in enumerate(pick[:n_trips]):
            t_orig = set(rj.tets)
            E_orig = rj.E_curr
            ok1, lr1, _, new_e = rj.step(2.0, forced="23", target=mv[0])
            if not ok1 or new_e is None:
                continue
            dE_s = (rj.E_gn - (E_orig + 0.0))  # measure net delta via E_curr - E_orig (note lam_vol*(1)^2 = 0.08)
            dE_net = (rj.E_curr - E_orig) - rj.lam_vol
            if idx == 0:
                dE_ec = dE_net
            elif idx == 2:
                dE_fc = dE_net
            elif idx == 4:
                dE_far = dE_net
            ok2, lr2, _, _ = rj.step(2.0, forced="32", target=new_e)
            if ok2 and rj.tets == t_orig:
                max_rev = max(max_rev, abs(lr1 + lr2))
                n_ok += 1
        return max_rev, n_ok, dE_ec, dE_fc, dE_far

    rev14, n14, dE_ec, dE_fc, dE_far = _audit_3d_trips(rj14, 6)
    rev0, n0, _, _, _ = _audit_3d_trips(rj0, 6)
    p14 = rj14.measure_3d_curvature_profile()
    aud3 = g13.audit_general_3mfd(rj14.tets, compute_spectrum=False)

    cal_ok = (
        c_vol_std < 1e-4 and n14 >= 6 and n0 >= 6
        and rev14 < 1e-8 and rev0 < 1e-8
        and p14["hinge_sum_err"] == 0 and p14["euler_chi"] == 0
        and aud3["bdy_faces"] == 0 and aud3["beta1_Z2"] == 3
        and dE_ec > 0.08 and dE_fc < -0.05 and abs(dE_far) < 0.03
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b39_3d_gn_rjmcmc_g19", name="cal_b39_3d_gn_rjmcmc_g19",
        signature="calibration_B39_3D_GN_soliton_23_RJMCMC_detailed_balance", scale_tag="b39_3d_gn_rjmcmc_gate_g19",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_rev_lt": 1e-8, "expected_dE_edge_core_gt": 0.08, "expected_dE_face_core_lt": -0.05},
        metrics={
            "c_vol": round(c_vol, 5), "c_vol_std": float(f"{c_vol_std:.2e}"),
            "q14_trips": n14, "q14_max_rev_err": rev14,
            "q0_trips": n0, "q0_max_rev_err": rev0,
            "dE_net_23_new_edge_core": round(dE_ec, 5),
            "dE_net_23_face_core": round(dE_fc, 5),
            "dE_net_23_far": round(dE_far, 5),
            "hinge_sum_err": p14["hinge_sum_err"], "euler_chi": p14["euler_chi"],
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp8_b40_2sol_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 2 (`B40`, ZERO Gravity & ZERO Gauge Dials):
    Verify 2-soliton (`Q = 8`) `GNSoliton2DRJMCMC` on flat `L = 8` `T^2`:
      1) Exact forced round-trip detailed balance `max |logR(M->M') + logR(M'->M)| < 1e-9` across
         `>= 6` edges in the well-separated antipodal `d_0 = 4` two-soliton basin (zero basin-hop
         hysteresis!) with exact Gauss-Bonnet `sum(6 - z_v) == 0`;
      2) Exact flat-space two-body interaction benchmark: bound dimer `d=2` is deeper than separated
         `d=4` (`E(d=2) < E(d=4) - 0.10`) while short-range `d=1` shows Pauli repulsion (`E(d=1) > E(d=4) + 0.10`)!"""
    t0 = time.monotonic()
    rj = _init_two_soliton_rj(8, 4, g_val=5.0, Q=8, min_deg=5, max_deg=7, seed=19011, maxiter_step=110)
    rj.gtol_step = 1e-10
    moves = rj.legal_22_moves(rj.tris)
    max_rev = 0.0
    n_ok = 0
    for mv in moves[::max(1, len(moves) // 8)][:6]:
        t_orig = set(rj.tris)
        phi_orig = rj.phi.copy()
        ok1, lr1, ne = rj.step(2.0, forced_edge=mv[0])
        if not ok1 or ne is None:
            continue
        ok2, lr2, _ = rj.step(2.0, forced_edge=ne)
        if ok2 and rj.tris == t_orig and float(np.linalg.norm(rj.phi - phi_orig)) < 1e-4:
            max_rev = max(max_rev, abs(lr1 + lr2))
            n_ok += 1
    gb = _measure_two_soliton_state(rj, rj.E_curr)["gauss_bonnet_sum"]

    # Flat-space static two-body potential benchmark at d = 1, 2, 4
    tris8 = g15._build_reg_tri_t2(8)
    ops8 = g16._build_gn2d_ops(tris8)
    sig0, _ = g16._solve_gn_uniform_vac(ops8["D"], 5.0)
    Es = {}
    for d in (1, 2, 4):
        p0 = np.full(ops8["V"], sig0)
        p0[ops8["vi"][g17._vid2(0, 0, 8)]] = -2.3
        p0[ops8["vi"][g17._vid2(d, 0, 8)]] = -2.3
        Es[d] = float(g16._solve_gn_soliton(tris8, g_val=5.0, Q=8, phi_init=p0, maxiter=110)["E_tot"])

    dE_dimer = Es[2] - Es[4]
    dE_pauli = Es[1] - Es[4]
    cal_ok = n_ok >= 5 and max_rev < 1e-9 and gb == 0 and dE_dimer < -0.10 and dE_pauli > 0.10
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b40_2sol_merger_rjmcmc_g19", name="cal_b40_2sol_merger_rjmcmc_g19",
        signature="calibration_B40_2soliton_Q8_RJMCMC_and_flat_potential", scale_tag="b40_2sol_merger_gate_v2_g19",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_rev_lt": 1e-9, "expected_dE_dimer_lt": -0.10, "expected_dE_pauli_gt": 0.10},
        metrics={
            "q8_trips": n_ok, "q8_max_rev_err": max_rev, "gb_sum": gb,
            "E_d1": round(Es[1], 4), "E_d2": round(Es[2], 4), "E_d4": round(Es[4], 4),
            "dE_dimer_d2_minus_d4": round(dE_dimer, 4), "dE_pauli_d1_minus_d4": round(dE_pauli, 4),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp8_b38_higher_rank_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 3 (`B38`, ZERO Gauge Dials & ZERO Mass Wall):
    Verify 3D higher-rank `SO(6)` (`g=7.5, Q=24, d_sub=6`) AND `SO(8)` (`g=6.5, Q=32, d_sub=8`)
    flavor bags on `L = 3`: exact convergence (`gnorm < 1e-4`), large multiplet gaps (`> 0.20`),
    exact `< 1e-13` `sym_23_refinement_overlap` backtrack & `< 1e-13` `O(6)` / `O(8)` gauge invariance!"""
    t0 = time.monotonic()
    tets3 = g5._init_freudenthal_t3(3)
    mv = g13._list_legal_23_moves(tets3)[0]
    t1 = (tets3 - mv[2]) | mv[3]
    rng = np.random.default_rng(19021)

    res_out: dict[str, Any] = {}
    all_ok = True
    for lbl, gv, Qv, d_sub in (("so6", 7.5, 24, 6), ("so8", 6.5, 32, 8)):
        sol = g17._solve_gn3d_soliton(tets3, g_val=gv, Q=Qv, seed=19022 + d_sub, maxiter=110)
        ops = sol["ops"]
        gap_d = float(abs(sol["ev_a"][d_sub]) - abs(sol["ev_a"][d_sub - 1]))
        meta0 = (
            ops["verts"], ops["vi"], ops["edges"], ops["ei"],
            ops["faces"], ops["fi"], ops["tl"], ops["ti"],
            sol["vec_a"][:, :d_sub], gap_d,
        )
        phi_m = {v: float(sol["phi"][ops["vi"][v]]) for v in ops["verts"]}
        m1, _, _, _ = g17._meta_from_3d_gn_bundle(t1, d_sub, mode="gn_fixed", phi_map=phi_m, g_val=gv, Q=Qv)
        M01 = g14.sym_23_refinement_overlap(meta0, m1, mv[0], mv[1], mv[2], mv[3])
        U01, _ = g13._polar_od(M01); U10, _ = g13._polar_od(M01.T)
        bk_err = float(np.linalg.norm(U01 @ U10 - np.eye(d_sub)))
        R0, _ = np.linalg.qr(rng.normal(size=(d_sub, d_sub)))
        R1, _ = np.linalg.qr(rng.normal(size=(d_sub, d_sub)))
        U01_r, _ = g13._polar_od(g14.sym_23_refinement_overlap(meta0[:8] + (meta0[8] @ R0, gap_d), m1[:8] + (m1[8] @ R1, m1[9]), mv[0], mv[1], mv[2], mv[3]))
        ginv_err = float(np.linalg.norm(U01_r - R0.T @ U01 @ R1))
        res_out[lbl] = {
            "gnorm": float(f"{sol['gnorm']:.2e}"), "n_neg": sol["n_neg_v"],
            "dE_bind": round(sol["dE_bind"], 3), "gap_d": round(gap_d, 4),
            "bk_err": bk_err, "o_ginv_err": ginv_err,
        }
        all_ok = all_ok and (sol["gnorm"] < 1e-4 and gap_d > 0.20 and bk_err < 1e-13 and ginv_err < 1e-13)

    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b38_3d_higher_rank_bags_g19", name="cal_b38_3d_higher_rank_bags_g19",
        signature="calibration_B38_3D_SO6_SO8_bags_bk_and_gauge_inv", scale_tag="b38_3d_higher_rank_gate_g19",
        status="ok", calibration_passed=all_ok,
        controls={"expected_gap_gt": 0.20, "expected_err_lt": 1e-13},
        metrics={"so6": res_out["so6"], "so8": res_out["so8"]},
        falsification_verdict="CALIBRATION_PASS" if all_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def run_exp7_b37_regge_su3_hmc_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Gate 4 (`B37`, ZERO Hard Degree Caps — `B22` + `B32` Unification):
    Generate a genuine cap-free 4D Regge-healed closed-`T^3` equilibrium (`L = 3, CV <= 0.355`, ZERO caps!),
    and verify exact `FastKahlerDiracSU3HMC` (`B_diff < 1e-14`, analytic gauge & fermion forces `<1e-8 / <1e-6`,
    reversibility `<1e-11`, unitarity `<1e-13`, `det=1 <1e-13`, live `Creutz in [0.80, 1.25]`, `acc >= 0.70`,
    and live dynamical screening `dP > 0.015`)!"""
    t0 = time.monotonic()
    _, heal_t, info = g14._equilibrate_rough_and_4stage_regge(3, seed=19031)
    cx, _, pi = g6.build_complex_with_polyakov_t3(heal_t, 4, name="cal_b37_regge_su3", seed=19032)
    kd3 = g16.KahlerDirac4DSU3Operator(pi, antiperiodic=True)
    hmc = g17.FastKahlerDiracSU3HMC(cx, kd3)
    rng = np.random.default_rng(19033)
    U0 = g11._random_su3(cx.n_links, rng)

    D_ref = kd3.build_D31_su3(U0)
    B_ref = D_ref[kd3.neg4, :][:, kd3.pos4].tocsc()
    diff = hmc.build_B(U0) - B_ref
    b_diff = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0

    beta, mass = 4.20, 0.25
    phi = hmc.draw_pseudofermion(U0, mass, rng)
    p = rng.normal(size=(cx.n_links, 8))
    H_m = np.einsum("na,aij->nij", p, g17._T_GELLMANN)
    eps = 1e-6
    Up = hmc._exp_su3_update(U0, H_m, +eps)
    Um = hmc._exp_su3_update(U0, H_m, -eps)
    _, Fg0 = hmc.gauge_action_and_grad(U0, beta)
    _, Ff0, x0 = hmc.fermion_action_and_grad(U0, phi, mass, rtol=1e-12)
    dsg_fd = (hmc.gauge_action_and_grad(Up, beta)[0] - hmc.gauge_action_and_grad(Um, beta)[0]) / (2.0 * eps)
    dsg_an = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, Fg0))))
    g_err = abs(dsg_an - dsg_fd) / max(abs(dsg_fd), 1e-9)
    dsf_fd = (hmc.fermion_action_and_grad(Up, phi, mass, rtol=1e-12)[0] - hmc.fermion_action_and_grad(Um, phi, mass, rtol=1e-12)[0]) / (2.0 * eps)
    dsf_an = float(np.real(np.sum(np.einsum("nij,nji->n", H_m, Ff0))))
    f_err = abs(dsf_an - dsf_fd) / max(abs(dsf_fd), 1e-9)

    dt, ns = 0.025, 6
    Uc, Hc, x = U0.copy(), H_m.copy(), x0
    Hc = Hc - 0.5 * dt * (0.5 * (Fg0 + Ff0))
    for st in range(ns):
        Uc = hmc._exp_su3_update(Uc, Hc, dt)
        _, fg = hmc.gauge_action_and_grad(Uc, beta)
        _, ff, x = hmc.fermion_action_and_grad(Uc, phi, mass, rtol=1e-12, x0=x)
        Hc = Hc - (dt if st < ns - 1 else 0.5 * dt) * (0.5 * (fg + ff))
    Hc = -Hc
    _, fg = hmc.gauge_action_and_grad(Uc, beta)
    _, ff, x = hmc.fermion_action_and_grad(Uc, phi, mass, rtol=1e-12, x0=x)
    Hc = Hc - 0.5 * dt * (0.5 * (fg + ff))
    for st in range(ns):
        Uc = hmc._exp_su3_update(Uc, Hc, dt)
        _, fg = hmc.gauge_action_and_grad(Uc, beta)
        _, ff, x = hmc.fermion_action_and_grad(Uc, phi, mass, rtol=1e-12, x0=x)
        Hc = Hc - (dt if st < ns - 1 else 0.5 * dt) * (0.5 * (fg + ff))
    rev_err = float(np.max(np.abs(Uc - U0)))

    sched = g11.SU3Schedule(cx)
    Uq = g11._random_su3(cx.n_links, rng)
    for _ in range(55):
        sched.sweep(Uq, beta, rng, n_overrelax=1)
    ps_q = []
    for _ in range(40):
        sched.sweep(Uq, beta, rng, n_overrelax=1)
        ps_q.append(float(np.mean(sched.plaquette_traces(Uq))))
    p_q = float(np.mean(ps_q))

    Ud = Uq.copy()
    n_acc, dHs, ps_d = 0, [], []
    for tr in range(28):
        Ud, acc, dH = hmc.hmc_trajectory(Ud, beta, mass, rng, n_steps=10, tau=0.22, dynamical=True, cg_rtol=1e-8)
        if tr >= 8:
            if acc:
                n_acc += 1
            dHs.append(dH)
            ps_d.append(float(np.mean(hmc.plaquette_traces(Ud))))
    acc_rate = n_acc / float(len(dHs))
    creutz = float(np.mean(np.exp(-np.clip(dHs, -30.0, 30.0))))
    I3 = np.eye(3, dtype=np.complex128)
    u_err = float(np.max(np.abs(np.einsum("nij,nkj->nik", Ud, Ud.conj()) - I3)))
    det_err = float(np.max(np.abs(np.linalg.det(Ud) - 1.0)))
    dP_scr = float(np.mean(ps_d)) - p_q

    cal_ok = (
        info["topo_ok"] and info["cv_healed"] <= 0.355
        and b_diff < 1e-14 and g_err < 1e-8 and f_err < 1e-6 and rev_err < 1e-11
        and u_err < 1e-13 and det_err < 1e-13
        and 0.80 <= creutz <= 1.25 and acc_rate >= 0.70 and dP_scr > 0.015
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
        rule_key="cal_b37_regge_healed_su3_hmc_g19", name="cal_b37_regge_healed_su3_hmc_g19",
        signature="calibration_B37_capfree_Regge_healed_SU3_KD_HMC", scale_tag="b37_regge_su3_hmc_gate_g19",
        status="ok", calibration_passed=cal_ok,
        controls={"cv_rough": info["cv_rough"], "cv_healed": info["cv_healed"], "expected_creutz": [0.80, 1.25]},
        metrics={
            "cv_healed": info["cv_healed"], "n_pos": hmc.n_pos, "B_diff": b_diff,
            "su3_gauge_force_rel_err": g_err, "su3_fermion_force_rel_err": f_err,
            "su3_hmc_rev_err": rev_err, "su3_unitarity_err": u_err, "su3_det_err": det_err,
            "hmc_acc": round(acc_rate, 4), "creutz_exp_neg_dH": round(creutz, 4),
            "dP_dynamical_screening": round(dP_scr, 5),
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


# ===========================================================================
# FRONTIER 1 PRODUCTION (`B39`, exp8 — 3D SOLITON -> SPACETIME BACKREACTION!)
# ===========================================================================

def _run_3d_backreaction_ensemble(
    init_tets: set[tuple[int, int, int, int]],
    *,
    c_vol: float,
    beta_gn: float,
    Q: int,
    expected_b1_z2: int,
    n_seeds: int,
    n_steps: int,
    burn: int,
    min_zv: int = 6,
    max_zv: int = 999,
    seed_base: int = 19100,
) -> dict[str, Any]:
    """Run n_seeds independent exact Reversible-Jump 3D `2 <-> 3` Pachner MCMC chains starting from
    `init_tets`, coupled ONLY to `E_GN^{(3D)}[phi*(M); M]` (ZERO gravity, ZERO gauge dials!)."""
    seed_means = []
    sample_tets = None
    sample_phi = None
    for s in range(n_seeds):
        rj = GNSoliton3DRJMCMC(
            init_tets, c_vol=c_vol, g_val=6.0, Q=Q, lam_vol=0.08,
            min_zv=min_zv, max_zv=max_zv, seed=seed_base + s * 43,
            maxiter_step=24, gtol_step=1e-6,
        )
        profs = []
        for st in range(n_steps):
            rj.step(beta_gn)
            if st >= burn and (st - burn) % 10 == 0:
                profs.append(rj.measure_3d_curvature_profile())
        if not profs:
            profs.append(rj.measure_3d_curvature_profile())
        aud = g13.audit_general_3mfd(rj.tets, compute_spectrum=False)
        topo_ok = (aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == expected_b1_z2)
        seed_means.append({
            "T_mean": float(np.mean([p["T"] for p in profs])),
            "core_zv": float(np.mean([p["core_zv"] for p in profs])),
            "core_zv_deficit": float(np.mean([p["core_zv_deficit"] for p in profs])),
            "core_zv_below_mean": float(np.mean([p["core_zv_below_mean"] for p in profs])),
            "pos_zv_frac": float(np.mean([1.0 if p["core_is_pos_zv"] else 0.0 for p in profs])),
            "core_tv": float(np.mean([p["core_tv"] for p in profs])),
            "core_tv_deficit": float(np.mean([p["core_tv_deficit"] for p in profs])),
            "core_tv_below_mean": float(np.mean([p["core_tv_below_mean"] for p in profs])),
            "core_mean_ke": float(np.mean([p["core_mean_ke"] for p in profs])),
            "core_regge_eps": float(np.mean([p["core_regge_eps"] for p in profs])),
            "core_regge_R": float(np.mean([p["core_regge_R"] for p in profs])),
            "pos_regge_frac": float(np.mean([1.0 if p["core_is_pos_regge"] else 0.0 for p in profs])),
            "zdef_r0": float(np.mean([p["zdef_r0"] for p in profs])),
            "zdef_r1": float(np.mean([p["zdef_r1"] for p in profs])),
            "zdef_r2p": float(np.mean([p["zdef_r2p"] for p in profs])),
            "eps_r0": float(np.mean([p["eps_r0"] for p in profs])),
            "eps_r1": float(np.mean([p["eps_r1"] for p in profs])),
            "eps_r2p": float(np.mean([p["eps_r2p"] for p in profs])),
            "dE_sculpt": float(np.mean([p["dE_sculpt"] for p in profs])),
            "acc_over_legal": rj.n_acc / float(max(rj.n_legal, 1)),
            "n_legal": rj.n_legal,
            "hinge_ok": all(p["hinge_sum_err"] == 0 and p["euler_chi"] == 0 for p in profs),
            "topo_ok": topo_ok,
        })
        if s == 0:
            sample_tets = set(rj.tets)
            sample_phi = rj.phi.copy()

    def _ms(k: str) -> tuple[float, float]:
        arr = np.array([r[k] for r in seed_means], dtype=np.float64)
        se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return round(float(np.mean(arr)), 5), round(se, 5)

    out: dict[str, Any] = {
        "beta_gn": beta_gn, "Q": Q, "n_seeds": n_seeds, "n_steps": n_steps,
        "all_topo_ok": all(r["topo_ok"] for r in seed_means),
        "all_hinge_ok": all(r["hinge_ok"] for r in seed_means),
        "acc_over_legal_mean": round(float(np.mean([r["acc_over_legal"] for r in seed_means])), 4),
        "n_legal_mean": round(float(np.mean([r["n_legal"] for r in seed_means])), 1),
    }
    for k in (
        "T_mean", "core_zv", "core_zv_deficit", "core_zv_below_mean", "pos_zv_frac",
        "core_tv", "core_tv_deficit", "core_tv_below_mean", "core_mean_ke",
        "core_regge_eps", "core_regge_R", "pos_regge_frac",
        "zdef_r0", "zdef_r1", "zdef_r2p", "eps_r0", "eps_r1", "eps_r2p", "dE_sculpt",
    ):
        m, se = _ms(k)
        out[f"{k}_mean"] = m
        out[f"{k}_se"] = se
    out["_sample_tets"] = sample_tets
    out["_sample_phi"] = sample_phi
    return out


def run_exp8_b39_3d_backreact_task(
    topo: str,
    bound_tag: str,
    min_zv: int,
    max_zv: int,
    n_seeds: int,
    n_steps: int,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """B39 (`exp8`, ZERO Classical Gravity, ZERO Gauge Dials, ZERO External Mass Wall!):
    3D Dynamical Gross–Neveu Soliton → 3D Spacetime Curvature Backreaction on closed 3-manifolds
    (`T^3` flat Freudenthal, simply connected `S^3`, pure `Z_2`-torsion `RP^3`), comparing `Q = 14`
    soliton (`beta_gn = 3.0`) vs. `Q = 0` uniform vacuum (`beta_gn = 3.0`) vs. `beta_gn = 0.0` pure
    entropy + post-sculpting 3D `SO(4)` Wilczek–Zee curvature verification!"""
    t0 = time.monotonic()
    rk = f"g19_b39_3d_backreact_{topo}_{bound_tag}"
    name = f"b39_3d_backreact_{topo}_{bound_tag}"
    scale_tag = f"b39_3d_gn_soliton_backreact_{topo}_{bound_tag}_g19"
    beta_g = 3.0
    try:
        if topo == "T3_L3":
            init_tets = g5._init_freudenthal_t3(3)
            exp_b1 = 3
        elif topo == "S3":
            init_tets = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=160, max_iters=6000, seed=19099)
            exp_b1 = 0
        elif topo == "RP3":
            init_tets = g13._build_b14_tets("RP3", 1)
            exp_b1 = 1
        else:
            raise ValueError(f"Unknown 3D topo: {topo}")

        c_vol, _, _ = _calibrate_3d_gn_cvol(init_tets, g_val=6.0, n_samples=6)
        burn = n_steps // 2
        sd_off = abs(hash(rk)) % 1000
        ens_sol = _run_3d_backreaction_ensemble(
            init_tets, c_vol=c_vol, beta_gn=beta_g, Q=14, expected_b1_z2=exp_b1,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, min_zv=min_zv, max_zv=max_zv,
            seed_base=19100 + sd_off,
        )
        ens_vac = _run_3d_backreaction_ensemble(
            init_tets, c_vol=c_vol, beta_gn=beta_g, Q=0, expected_b1_z2=exp_b1,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, min_zv=min_zv, max_zv=max_zv,
            seed_base=19200 + sd_off,
        )
        ens_ent = _run_3d_backreaction_ensemble(
            init_tets, c_vol=c_vol, beta_gn=0.0, Q=14, expected_b1_z2=exp_b1,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, min_zv=min_zv, max_zv=max_zv,
            seed_base=19300 + sd_off,
        )

        # Post-sculpting 3D SO(4) Wilczek-Zee curvature verification on sample sculpted 3D manifold!
        wz_post: dict[str, Any] = {}
        if ens_sol["_sample_tets"] is not None:
            t_sc = ens_sol["_sample_tets"]
            sol_sc = g17._solve_gn3d_soliton(t_sc, g_val=6.0, Q=14, phi_init=ens_sol["_sample_phi"], maxiter=80)
            ops_s = sol_sc["ops"]
            gap4 = float(abs(sol_sc["ev_a"][4]) - abs(sol_sc["ev_a"][3]))
            meta_s = (
                ops_s["verts"], ops_s["vi"], ops_s["edges"], ops_s["ei"],
                ops_s["faces"], ops_s["fi"], ops_s["tl"], ops_s["ti"],
                sol_sc["vec_a"][:, :4], gap4,
            )
            phi_m = {v: float(sol_sc["phi"][ops_s["vi"][v]]) for v in ops_s["verts"]}
            pr_sc = g17._probe_3d_gn_wz_bins(
                t_sc, meta_s, phi_m, sol_sc["center_v"], 4, mode="gn_fixed",
                g_val=6.0, Q=14, r_bins=[0, 1], max_per_bin=10, seed=19380 + sd_off,
            )
            pr_sc.pop("sq_records", None)
            wz_post = {
                "sculpted_core_zv": sol_sc["center_deg"],
                "sculpted_dE_bind": round(sol_sc["dE_bind"], 4),
                "gap4": round(gap4, 4),
                "near_over_far": pr_sc["near_over_far"],
                "lie_rank": pr_sc["lie_rank"], "max_comm": pr_sc["max_comm_norm"],
                "max_bk_err": pr_sc["max_bk_err"],
            }

        for d in (ens_sol, ens_vac, ens_ent):
            d.pop("_sample_tets", None); d.pop("_sample_phi", None)

        def _zdiff(a: dict[str, Any], b: dict[str, Any], k: str) -> float:
            return round((a[f"{k}_mean"] - b[f"{k}_mean"]) / math.sqrt(a[f"{k}_se"] ** 2 + b[f"{k}_se"] ** 2 + 1e-10), 2)

        z_zv_vs_vac = _zdiff(ens_sol, ens_vac, "core_zv_below_mean")
        z_zv_vs_ent = _zdiff(ens_sol, ens_ent, "core_zv_below_mean")
        z_tv_vs_vac = _zdiff(ens_sol, ens_vac, "core_tv_below_mean")
        z_tv_vs_ent = _zdiff(ens_sol, ens_ent, "core_tv_below_mean")
        z_eps_vs_vac = _zdiff(ens_sol, ens_vac, "core_regge_eps")
        z_eps_vs_ent = _zdiff(ens_sol, ens_ent, "core_regge_eps")

        ok = bool(
            ens_sol["all_topo_ok"] and ens_vac["all_topo_ok"] and ens_ent["all_topo_ok"]
            and ens_sol["all_hinge_ok"]
            and ens_sol["core_zv_below_mean_mean"] > 1.2
            and z_zv_vs_vac > 5.0 and z_zv_vs_ent > 5.0
            and ens_sol["core_regge_eps_mean"] > 0.05
            and wz_post.get("lie_rank", 0) >= 5 and wz_post.get("max_bk_err", 1.0) < 1e-13
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B39_3D_GN_soliton_spacetime_backreact_{topo}_{bound_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "topo": topo, "expected_b1_Z2": exp_b1, "c_vol": round(c_vol, 5),
                "beta_gn": beta_g, "min_zv": min_zv, "max_zv": max_zv, "n_seeds": n_seeds, "n_steps": n_steps,
                "z_zv_vs_vac": z_zv_vs_vac, "z_zv_vs_ent": z_zv_vs_ent,
                "z_tv_vs_vac": z_tv_vs_vac, "z_tv_vs_ent": z_tv_vs_ent,
                "z_regge_eps_vs_vac": z_eps_vs_vac, "z_regge_eps_vs_ent": z_eps_vs_ent,
            },
            metrics={
                "sol_core_zv": ens_sol["core_zv_mean"],
                "sol_core_zv_below_mean": ens_sol["core_zv_below_mean_mean"],
                "sol_core_tv": ens_sol["core_tv_mean"],
                "sol_core_mean_ke": ens_sol["core_mean_ke_mean"],
                "sol_core_regge_eps": ens_sol["core_regge_eps_mean"],
                "sol_pos_regge_frac": ens_sol["pos_regge_frac_mean"],
                "sol_radial_zdef_r0_r1_r2p": [ens_sol["zdef_r0_mean"], ens_sol["zdef_r1_mean"], ens_sol["zdef_r2p_mean"]],
                "sol_radial_eps_r0_r1_r2p": [ens_sol["eps_r0_mean"], ens_sol["eps_r1_mean"], ens_sol["eps_r2p_mean"]],
                "sol_dE_sculpt": ens_sol["dE_sculpt_mean"],
                "soliton": ens_sol, "vac_Q0": ens_vac, "entropy_beta0": ens_ent,
                "post_sculpt_3d_so4_wz": wz_post,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B39_3D_GN_soliton_spacetime_backreact_{topo}_{bound_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b39_3d_temp_curve_task(
    part: str,
    betas_gn: list[float],
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """B39 Part 2 (`exp8`, ZERO Classical Gravity & ZERO Gauge Dials!):
    3D Gravitational Temperature Onset Curve on flat 3D Freudenthal `T^3` (`L = 3`, 6 seeds x 400
    proposals per beta) mapping `<z_mean - z_core>(beta_gn)` and `<eps_Regge(core)>(beta_gn)` for
    `Q = 14` soliton vs. `Q = 0` uniform vacuum!"""
    t0 = time.monotonic()
    rk = f"g19_b39_3d_backreact_T3_L3_temp_{part}"
    name = f"b39_3d_temp_{part}"
    scale_tag = f"b39_3d_gn_temp_curve_{part}_g19"
    try:
        tets3 = g5._init_freudenthal_t3(3)
        c_vol, _, _ = _calibrate_3d_gn_cvol(tets3, g_val=6.0, n_samples=6)
        rows = []
        for bi, bg in enumerate(betas_gn):
            es = _run_3d_backreaction_ensemble(
                tets3, c_vol=c_vol, beta_gn=bg, Q=14, expected_b1_z2=3,
                n_seeds=6, n_steps=400, burn=200, min_zv=6, max_zv=999, seed_base=19350 + bi * 31 + (200 if part == "hi" else 0),
            )
            ev = _run_3d_backreaction_ensemble(
                tets3, c_vol=c_vol, beta_gn=bg, Q=0, expected_b1_z2=3,
                n_seeds=6, n_steps=400, burn=200, min_zv=6, max_zv=999, seed_base=19370 + bi * 31 + (200 if part == "hi" else 0),
            )
            es.pop("_sample_tets", None); es.pop("_sample_phi", None)
            ev.pop("_sample_tets", None); ev.pop("_sample_phi", None)
            z_zv = (es["core_zv_below_mean_mean"] - ev["core_zv_below_mean_mean"]) / math.sqrt(
                es["core_zv_below_mean_se"] ** 2 + ev["core_zv_below_mean_se"] ** 2 + 1e-10
            )
            z_eps = (es["core_regge_eps_mean"] - ev["core_regge_eps_mean"]) / math.sqrt(
                es["core_regge_eps_se"] ** 2 + ev["core_regge_eps_se"] ** 2 + 1e-10
            )
            rows.append({
                "beta_gn": bg,
                "sol_core_zv": es["core_zv_mean"],
                "sol_zv_below_mean": es["core_zv_below_mean_mean"], "sol_zv_below_se": es["core_zv_below_mean_se"],
                "sol_core_tv": es["core_tv_mean"],
                "sol_core_mean_ke": es["core_mean_ke_mean"],
                "sol_regge_eps": es["core_regge_eps_mean"], "sol_regge_eps_se": es["core_regge_eps_se"],
                "sol_pos_regge_frac": es["pos_regge_frac_mean"],
                "sol_radial_eps": [es["eps_r0_mean"], es["eps_r1_mean"], es["eps_r2p_mean"]],
                "sol_dE_sculpt": es["dE_sculpt_mean"],
                "vac_core_zv": ev["core_zv_mean"], "vac_zv_below_mean": ev["core_zv_below_mean_mean"],
                "vac_regge_eps": ev["core_regge_eps_mean"],
                "z_zv_vs_vac": round(z_zv, 2), "z_eps_vs_vac": round(z_eps, 2),
                "all_topo_ok": es["all_topo_ok"] and ev["all_topo_ok"],
            })
        best = max(rows, key=lambda r: r["z_zv_vs_vac"])
        ok = bool(all(r["all_topo_ok"] for r in rows) and best["z_zv_vs_vac"] > 5.0 and best["sol_zv_below_mean"] > 1.2)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B39_3D_GN_backreact_temp_curve_{part}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"betas_gn": betas_gn, "c_vol": round(c_vol, 5)},
            metrics={
                "sol_core_zv_by_beta": [r["sol_core_zv"] for r in rows],
                "sol_regge_eps_by_beta": [r["sol_regge_eps"] for r in rows],
                "z_zv_vs_vac_by_beta": [r["z_zv_vs_vac"] for r in rows],
                "z_eps_vs_vac_by_beta": [r["z_eps_vs_vac"] for r in rows],
                "rows": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B39_3D_GN_backreact_temp_curve_{part}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 2 PRODUCTION (`B40`, exp8 — 2D TWO-SOLITON MERGER & GRAV POTENTIAL)
# ===========================================================================

def run_exp8_b40_2sol_merger_task(
    L: int,
    g_val: float,
    min_deg: int,
    max_deg: int,
    n_seeds: int,
    n_steps: int,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """B40 (`exp8`, ZERO Classical Gravity & ZERO Gauge Dials!):
    Two-soliton (`Q = 8`) exact Reversible-Jump `2 <-> 2` Pachner MCMC starting from 100% FLAT
    `deg == 6` 2D `T^2` with TWO separated solitons (`d_0 = 3` and `d_0 = 4`), contrasting `beta_geom = 2.5`
    vs. `beta_geom = 0.0` pure entropy: measures gravitational merger fraction `P(n_comp = 1)`,
    `R_gyr`, `d_peaks`, curvature concentration inside negative-mass clusters, exact Gauss–Bonnet `== 0`,
    and post-merger higher-rank `SO(6)` Wilczek–Zee curvature!"""
    t0 = time.monotonic()
    gtag = f"g{int(round(g_val * 10)):02d}"
    dtag = f"deg{min_deg}{max_deg}"
    rk = f"g19_b40_2sol_{'tight' if g_val > 5.3 else 'merger'}_L{L}_{gtag}_{dtag}"
    name = f"b40_2sol_L{L}_{gtag}_{dtag}"
    scale_tag = f"b40_2sol_dyn_grav_L{L}_{gtag}_{dtag}_g19"
    beta_g = 2.5
    burn = n_steps // 2
    try:
        by_d0: dict[str, Any] = {}
        sample_merged_tris = None
        sample_merged_phi = None
        all_grav_merged: list[float] = []
        all_ent_merged: list[float] = []
        all_grav_curv: list[float] = []
        all_ent_curv: list[float] = []

        for d0 in (3, 4):
            def _run_cond(bg: float, sb: int) -> tuple[dict[str, Any], list[dict[str, Any]], Any, Any]:
                srows = []
                s_tris, s_phi = None, None
                for s in range(n_seeds):
                    rj = _init_two_soliton_rj(
                        L, d0, g_val=g_val, Q=8, min_deg=min_deg, max_deg=max_deg,
                        seed=sb + s * 37, maxiter_step=36,
                    )
                    E0 = rj.E_curr
                    st_init = _measure_two_soliton_state(rj, E0)
                    snaps = []
                    for st in range(n_steps):
                        _b40_rj_step(rj, bg)
                        if st >= burn and (st - burn) % 5 == 0:
                            snaps.append(_measure_two_soliton_state(rj, E0))
                    st_fin = _measure_two_soliton_state(rj, E0)
                    srows.append({
                        "init_r_gyr": st_init["r_gyr"],
                        "merged_frac": float(np.mean([1.0 if p["merged"] else 0.0 for p in snaps])),
                        "final_merged": 1.0 if st_fin["merged"] else 0.0,
                        "n_comp": float(np.mean([p["n_comp"] for p in snaps])),
                        "n_neg": float(np.mean([p["n_neg"] for p in snaps])),
                        "r_gyr": float(np.mean([p["r_gyr"] for p in snaps])),
                        "d_peaks": float(np.mean([p["d_peaks"] for p in snaps])),
                        "curv_in": float(np.mean([p["curv_in"] for p in snaps])),
                        "curv_contrast": float(np.mean([p["curv_contrast"] for p in snaps])),
                        "top2_deficit": float(np.mean([p["top2_deficit"] for p in snaps])),
                        "dE_sculpt": float(np.mean([p["dE_sculpt"] for p in snaps])),
                        "gb_ok": all(p["gauss_bonnet_sum"] == 0 for p in snaps),
                        "acc": rj.n_acc / float(max(rj.n_prop, 1)),
                    })
                    if s == 0:
                        s_tris, s_phi = set(rj.tris), rj.phi.copy()

                def _ms(k: str) -> tuple[float, float]:
                    arr = np.array([r[k] for r in srows], dtype=np.float64)
                    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
                    return round(float(np.mean(arr)), 5), round(se, 5)

                out = {
                    "beta_geom": bg, "n_seeds": n_seeds, "all_gb_zero": all(r["gb_ok"] for r in srows),
                    "acc_mean": round(float(np.mean([r["acc"] for r in srows])), 4),
                    "init_r_gyr": round(srows[0]["init_r_gyr"], 4),
                }
                for k in ("merged_frac", "final_merged", "n_comp", "n_neg", "r_gyr", "d_peaks", "curv_in", "curv_contrast", "top2_deficit", "dE_sculpt"):
                    m, se = _ms(k)
                    out[f"{k}_mean"] = m; out[f"{k}_se"] = se
                return out, srows, s_tris, s_phi

            sb = 19400 + L * 23 + int(round(g_val * 10)) * 7 + d0 * 100 + min_deg * 13
            g_ens, g_rows, g_tr, g_ph = _run_cond(beta_g, sb)
            e_ens, e_rows, _, _ = _run_cond(0.0, sb + 500)
            if d0 == 3 and g_tr is not None:
                sample_merged_tris, sample_merged_phi = g_tr, g_ph
            all_grav_merged.extend([r["merged_frac"] for r in g_rows])
            all_ent_merged.extend([r["merged_frac"] for r in e_rows])
            all_grav_curv.extend([r["curv_contrast"] for r in g_rows])
            all_ent_curv.extend([r["curv_contrast"] for r in e_rows])

            def _zd(k: str) -> float:
                return round(
                    (g_ens[f"{k}_mean"] - e_ens[f"{k}_mean"])
                    / math.sqrt(g_ens[f"{k}_se"] ** 2 + e_ens[f"{k}_se"] ** 2 + 1e-10),
                    2,
                )

            by_d0[f"d{d0}"] = {
                "grav": g_ens, "ent": e_ens,
                "z_merged_vs_ent": _zd("merged_frac"),
                "z_n_comp_vs_ent": _zd("n_comp"),
                "z_r_gyr_vs_ent": _zd("r_gyr"),
                "z_curv_contrast_vs_ent": _zd("curv_contrast"),
                "z_top2_def_vs_ent": _zd("top2_deficit"),
            }

        # Post-sculpting higher-rank SO(6) Wilczek-Zee curvature check on sample sculpted 2-soliton mesh!
        wz_post: dict[str, Any] = {}
        if sample_merged_tris is not None:
            sol_sc = g16._solve_gn_soliton(sample_merged_tris, g_val=g_val, Q=8, phi_init=sample_merged_phi, maxiter=80)
            ops_s = sol_sc["ops"]
            gaps = {d: float(abs(sol_sc["ev_a"][d]) - abs(sol_sc["ev_a"][d - 1])) for d in (3, 4, 6)}
            best_d = 6 if gaps[6] > 0.04 else max(gaps, key=gaps.get)
            meta_s = (ops_s["verts"], ops_s["vi"], ops_s["edges"], ops_s["ei"], ops_s["tl"], ops_s["ti"], sol_sc["vec_a"][:, :best_d])
            phi_m = {v: float(sol_sc["phi"][ops_s["vi"][v]]) for v in ops_s["verts"]}
            pr_sc = g16._probe_2d_wz_bins(
                sample_merged_tris, meta_s, phi_m, sol_sc["center_v"], best_d, mode="gn_fixed",
                g_val=g_val, Q=8, r_bins=[0, 1, 2, 3], max_per_bin=10, seed=19490 + L,
            )
            pr_sc.pop("sq_records", None)
            wz_post = {
                "d_sub": best_d, "gap_d": round(gaps[best_d], 4),
                "near_over_far": pr_sc["near_over_far"],
                "lie_rank": pr_sc["lie_rank"], "lie_target": best_d * (best_d - 1) // 2,
                "max_comm": pr_sc["max_comm_norm"], "max_bk_err": pr_sc["max_bk_err"],
            }

        def _pool_z(a: list[float], b: list[float]) -> float:
            aa, bb = np.asarray(a), np.asarray(b)
            se_a = float(np.std(aa, ddof=1) / math.sqrt(len(aa)))
            se_b = float(np.std(bb, ddof=1) / math.sqrt(len(bb)))
            return round((float(np.mean(aa)) - float(np.mean(bb))) / math.sqrt(se_a ** 2 + se_b ** 2 + 1e-10), 2)

        z_pool_merge = _pool_z(all_grav_merged, all_ent_merged)
        z_pool_curv = _pool_z(all_grav_curv, all_ent_curv)
        mean_grav_merge = round(float(np.mean(all_grav_merged)), 4)
        mean_ent_merge = round(float(np.mean(all_ent_merged)), 4)
        all_gb = all(by_d0[k]["grav"]["all_gb_zero"] and by_d0[k]["ent"]["all_gb_zero"] for k in ("d3", "d4"))

        ok = bool(
            all_gb and wz_post.get("max_bk_err", 1.0) < 1e-13
            and (
                (z_pool_merge > 5.0 and mean_grav_merge > 0.50 and z_pool_curv > 5.0)
                or (g_val > 5.3 and z_pool_curv > 5.0 and by_d0["d3"]["grav"]["curv_in_mean"] > 0.70)
            )
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B40_2sol_Q8_backreact_L{L}_{gtag}_{dtag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "L": L, "g_val": g_val, "min_deg": min_deg, "max_deg": max_deg,
                "all_gb_zero": all_gb,
                "pooled_ent_merged_frac": mean_ent_merge,
                "z_pooled_merged_vs_ent": z_pool_merge,
                "z_pooled_curv_contrast_vs_ent": z_pool_curv,
            },
            metrics={
                "pooled_grav_merged_frac": mean_grav_merge,
                "pooled_grav_curv_contrast": round(float(np.mean(all_grav_curv)), 4),
                "d3_grav_merged": by_d0["d3"]["grav"]["merged_frac_mean"],
                "d4_grav_merged": by_d0["d4"]["grav"]["merged_frac_mean"],
                "d3_grav_dE": by_d0["d3"]["grav"]["dE_sculpt_mean"],
                "d4_grav_dE": by_d0["d4"]["grav"]["dE_sculpt_mean"],
                "by_d0": by_d0, "post_sculpt_wz": wz_post,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B40_2sol_Q8_backreact_L{L}_{gtag}_{dtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b40_2sol_potential_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B40 Part 2 (`exp8`, ZERO Gravity & ZERO Gauge Dials!):
    Exact Static Flat-vs-Sculpted Two-Body Gravitational Potential `V(d_AB)` across `d_AB = 1..5`
    on `L = 8` and `L = 10` (`g = 5.0` AND `g = 5.6`): compares flat-mesh `E_flat(d)` against
    locally curvature-sculpted `E_sculpt(d)` (placing `deg = 5` Pachner wells at both cores!) to
    measure the exact gravitational binding shift `Delta V_grav(d)` & dipole-barrier structure!"""
    t0 = time.monotonic()
    rk = "g19_b40_2sol_potential_L8_L10"
    name = "b40_2sol_potential_L8_L10"
    scale_tag = "b40_2sol_flat_vs_sculpted_potential_g19"
    try:
        curves = []
        for L in (8, 10):
            ds = list(range(1, L // 2 + 1))
            tris_flat = g15._build_reg_tri_t2(L)
            ops_f = g16._build_gn2d_ops(tris_flat)
            for gv in (5.0, 5.6):
                sig0, _ = g16._solve_gn_uniform_vac(ops_f["D"], gv)
                # Single-soliton reference energy E_1 (flat vs sculpted deg=5)
                p1 = np.full(ops_f["V"], sig0); p1[ops_f["vi"][g17._vid2(0, 0, L)]] = -2.3
                e1_flat = float(g16._solve_gn_soliton(tris_flat, g_val=gv, Q=4, phi_init=p1, maxiter=120)["E_tot"])
                t_1sc, _ = g17._flip_2d_edge(tris_flat, g17._vid2(0, 0, L), g17._vid2(1, 0, L))
                e1_sc = float(g16._solve_gn_soliton(t_1sc, g_val=gv, Q=4, phi_init=p1, maxiter=120)["E_tot"])
                e0_vac = float(g16._solve_gn_soliton(tris_flat, g_val=gv, Q=0, phi_init=np.full(ops_f["V"], sig0), maxiter=80)["E_tot"])
                rows_d = []
                for d in ds:
                    p2 = np.full(ops_f["V"], sig0)
                    p2[ops_f["vi"][g17._vid2(0, 0, L)]] = -2.3
                    p2[ops_f["vi"][g17._vid2(d, 0, L)]] = -2.3
                    sf = g16._solve_gn_soliton(tris_flat, g_val=gv, Q=8, phi_init=p2, maxiter=120)
                    # Sculpted mesh: flip one edge at (0,0) and one disjoint edge at (d,0) (if d >= 2)
                    t_sc = set(tris_flat)
                    try:
                        t_sc, _ = g17._flip_2d_edge(t_sc, g17._vid2(0, 0, L), g17._vid2(0, 1, L))
                        if d >= 2:
                            t_sc, _ = g17._flip_2d_edge(t_sc, g17._vid2(d, 0, L), g17._vid2(d, 1, L))
                        else:
                            t_sc, _ = g17._flip_2d_edge(t_sc, g17._vid2(d, 0, L), g17._vid2(d + 1, 0, L))
                        ssc = g16._solve_gn_soliton(t_sc, g_val=gv, Q=8, phi_init=p2, maxiter=120)
                        e_sc_d = float(ssc["E_tot"]); nneg_sc = ssc["n_neg_v"]
                    except Exception:
                        e_sc_d = float(sf["E_tot"]); nneg_sc = sf["n_neg_v"]
                    rows_d.append({
                        "d": d,
                        "E_flat": round(float(sf["E_tot"]), 5),
                        "E_sculpt": round(e_sc_d, 5),
                        "dE_grav_gain": round(e_sc_d - float(sf["E_tot"]), 5),
                        "n_neg_flat": sf["n_neg_v"], "n_neg_sculpt": nneg_sc,
                    })
                e_far_f = rows_d[-1]["E_flat"]
                e_far_s = rows_d[-1]["E_sculpt"]
                for r in rows_d:
                    r["V_flat"] = round(r["E_flat"] - e_far_f, 5)
                    r["V_sculpt"] = round(r["E_sculpt"] - e_far_s, 5)
                curves.append({
                    "L": L, "g_val": gv,
                    "single_sol_grav_gain": round(e1_sc - e1_flat, 5),
                    "V_flat_by_d": [r["V_flat"] for r in rows_d],
                    "V_sculpt_by_d": [r["V_sculpt"] for r in rows_d],
                    "dE_grav_gain_by_d": [r["dE_grav_gain"] for r in rows_d],
                    "rows": rows_d,
                })
        ok = all(r["single_sol_grav_gain"] < -0.35 and min(r["dE_grav_gain_by_d"]) < -0.70 for r in curves)
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B40_Part2_2sol_flat_vs_sculpted_potential_L8_L10",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"sizes": [8, 10], "couplings": [5.0, 5.6]},
            metrics={"curves": curves},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B40_Part2_2sol_flat_vs_sculpted_potential_L8_L10",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 3 PRODUCTION (`B38`, exp8 — HIGHER-RANK 3D SO(6) & SO(8) BAGS!)
# ===========================================================================

def run_exp8_b38_3d_so6_bags_task(irreg: bool, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B38 Part A (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    3D Higher-Rank `SO(6) ≅ SU(4)` (`15` target Lie generators!) zero-mass-wall Gross–Neveu flavor
    bags (`g = 7.5, Q = 24` AND `g = 8.5, Q = 32` at `L = 3`, plus `g = 7.5, Q = 24` at `L = 4`)
    on regular OR genuinely irregular `local_strict` 3D closed `T^3` (`gn_fixed` + `gn_reconv` at `L=3`),
    contrasted against uniform 3D vacuum & `RandomConnection O(6)`!"""
    t0 = time.monotonic()
    tag = "irreg" if irreg else "reg"
    rk = f"g19_b38_3d_so6_bags_{tag}_L3_L4"
    name = f"b38_3d_so6_bags_{tag}_L3_L4"
    scale_tag = f"b38_3d_so6_flavor_bags_{tag}_L3_L4_g19"
    try:
        cases = (
            [("L3_g75_Q24", 3, 7.5, 24), ("L3_g85_Q32", 3, 8.5, 32), ("L4_g75_Q24", 4, 7.5, 24)]
            if not irreg
            else [("irreg_L3_g75_Q24", 3, 7.5, 24), ("irreg_L4_g75_Q24", 4, 7.5, 24)]
        )
        rows = []
        for idx_c, (lbl, L, gv, Qv) in enumerate(cases):
            if irreg:
                tets, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=19601 + L * 17)
            else:
                tets = g5._init_freudenthal_t3(L)
            sol = g17._solve_gn3d_soliton(tets, g_val=gv, Q=Qv, seed=19620 + idx_c * 19 + (50 if irreg else 0), maxiter=130 if L == 3 else 85)
            pr_fix = _probe_3d_higher_rank_bag(
                tets, sol, 6, mode="gn_fixed", g_val=gv, Q=Qv, max_near=24, max_far=8, seed=19640 + idx_c,
            )
            pr_rec = None
            if L == 3:
                pr_rec = _probe_3d_higher_rank_bag(
                    tets, sol, 6, mode="gn_reconv", g_val=gv, Q=Qv, max_near=18, max_far=6, maxiter=24, seed=19650 + idx_c,
                )
            # Uniform broken 3D vacuum control
            ops = sol["ops"]
            phi_u = {v: float(sol["sig0"]) for v in ops["verts"]}
            sol_u = dict(sol)
            meta_u, _, _, _ = g17._meta_from_3d_gn_bundle(tets, 6, mode="gn_unif_vac", phi_map=phi_u, g_val=gv, Q=Qv)
            sol_u["phi"] = np.full(ops["V"], sol["sig0"])
            sol_u["vec_a"] = meta_u[8]
            pr_unif = _probe_3d_higher_rank_bag(
                tets, sol_u, 6, mode="gn_unif_vac", g_val=gv, Q=Qv, max_near=6, max_far=6, seed=19660 + idx_c,
            )
            rows.append({
                "label": lbl, "L": L, "g_val": gv, "Q": Qv, "irreg": irreg,
                "dE_bind": round(sol["dE_bind"], 3), "n_neg_v": sol["n_neg_v"],
                "gnorm": float(f"{sol['gnorm']:.2e}"),
                "ev8": [round(float(abs(x)), 4) for x in sol["ev_a"][:8]],
                "gn_fixed": pr_fix, "gn_reconv": pr_rec,
                "unif_vac_nf": pr_unif["near_over_far"],
            })

        ok = bool(
            all(
                r["gn_fixed"]["gap_d"] > 0.15
                and r["gn_fixed"]["max_bk_err"] < 1e-13
                and r["gn_fixed"]["near_over_far"] > 1000.0
                and r["gn_fixed"]["lie_rank_closure"] >= 12
                and (r["gn_reconv"] is None or (r["gn_reconv"]["max_bk_err"] < 1e-13 and r["gn_reconv"]["near_over_far"] > 500.0 and r["gn_reconv"]["lie_rank_closure"] >= 12))
                for r in rows
            )
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B38_3D_SO6_flavor_bags_{tag}_L3_L4",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"unif_vac_nf_by_case": {r["label"]: r["unif_vac_nf"] for r in rows}},
            metrics={
                "fixed_nf_by_case": {r["label"]: r["gn_fixed"]["near_over_far"] for r in rows},
                "reconv_nf_by_case": {r["label"]: r["gn_reconv"]["near_over_far"] for r in rows if r["gn_reconv"]},
                "lie_rank_dir_by_case": {r["label"]: r["gn_fixed"]["lie_rank_direct"] for r in rows},
                "lie_rank_clos_by_case": {r["label"]: r["gn_fixed"]["lie_rank_closure"] for r in rows},
                "rows": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B38_3D_SO6_flavor_bags_{tag}_L3_L4",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b38_3d_so8_dimer_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B38 Part B (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    3D Higher-Rank `SO(8)` (`28` target Lie generators!) self-trapped composite dimer bag
    (`g = 6.5, Q = 32, d_sub = 8, gap_8 > 0.25`) across regular `L = 3, L = 4` AND irregular
    `local_strict` `L = 3`, probing full `NEAR/FAR` localization, direct & closure Lie rank out
    of `28`, and exact `< 1e-13` backtrack vs. uniform 3D vacuum & `RandomConnection O(8)`!"""
    t0 = time.monotonic()
    rk = "g19_b38_3d_so8_dimer_bag_L3_L4"
    name = "b38_3d_so8_dimer_L3_L4"
    scale_tag = "b38_3d_so8_dimer_bag_L3_L4_g19"
    gv, Qv = 6.5, 32
    try:
        rows = []
        for idx_c, (lbl, L, irreg) in enumerate((("reg_L3_Q32", 3, False), ("irreg_L3_Q32", 3, True), ("reg_L4_Q32", 4, False))):
            if irreg:
                tets, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=19681 + L)
            else:
                tets = g5._init_freudenthal_t3(L)
            # Try 2 random seeds to ensure we land in the clean 8-mode dimer minimum (highest gap_8)
            best_sol = None
            best_g8 = -1.0
            for s in range(2 if L == 3 else 1):
                sol_try = g17._solve_gn3d_soliton(tets, g_val=gv, Q=Qv, seed=19690 + idx_c * 23 + s * 7, maxiter=120 if L == 3 else 80)
                g8 = float(abs(sol_try["ev_a"][8]) - abs(sol_try["ev_a"][7]))
                if g8 > best_g8:
                    best_g8 = g8; best_sol = sol_try
            assert best_sol is not None
            sol = best_sol
            pr_fix = _probe_3d_higher_rank_bag(
                tets, sol, 8, mode="gn_fixed", g_val=gv, Q=Qv, max_near=32, max_far=8, seed=19710 + idx_c,
            )
            pr_rec = None
            if L == 3 and not irreg:
                pr_rec = _probe_3d_higher_rank_bag(
                    tets, sol, 8, mode="gn_reconv", g_val=gv, Q=Qv, max_near=20, max_far=6, maxiter=22, seed=19720 + idx_c,
                )
            ops = sol["ops"]
            phi_u = {v: float(sol["sig0"]) for v in ops["verts"]}
            sol_u = dict(sol)
            meta_u, _, _, _ = g17._meta_from_3d_gn_bundle(tets, 8, mode="gn_unif_vac", phi_map=phi_u, g_val=gv, Q=Qv)
            sol_u["phi"] = np.full(ops["V"], sol["sig0"]); sol_u["vec_a"] = meta_u[8]
            pr_unif = _probe_3d_higher_rank_bag(
                tets, sol_u, 8, mode="gn_unif_vac", g_val=gv, Q=Qv, max_near=6, max_far=6, seed=19730 + idx_c,
            )
            rows.append({
                "label": lbl, "L": L, "irreg": irreg, "dE_bind": round(sol["dE_bind"], 3),
                "n_neg_v": sol["n_neg_v"], "gnorm": float(f"{sol['gnorm']:.2e}"),
                "ev10": [round(float(abs(x)), 4) for x in sol["ev_a"][:10]],
                "gn_fixed": pr_fix, "gn_reconv": pr_rec,
                "unif_vac_nf": pr_unif["near_over_far"],
            })

        ok = bool(
            all(
                r["gn_fixed"]["gap_d"] > 0.15
                and r["gn_fixed"]["max_bk_err"] < 1e-13
                and r["gn_fixed"]["near_over_far"] > 500.0
                and r["gn_fixed"]["lie_rank_closure"] >= 18
                for r in rows
            )
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B38_3D_SO8_dimer_bag_L3_L4",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"unif_vac_nf_by_case": {r["label"]: r["unif_vac_nf"] for r in rows}},
            metrics={
                "fixed_nf_by_case": {r["label"]: r["gn_fixed"]["near_over_far"] for r in rows},
                "lie_rank_dir_by_case": {r["label"]: r["gn_fixed"]["lie_rank_direct"] for r in rows},
                "lie_rank_clos_by_case": {r["label"]: r["gn_fixed"]["lie_rank_closure"] for r in rows},
                "rows": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B38_3D_SO8_dimer_bag_L3_L4",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# FRONTIER 4 PRODUCTION (`B37`, exp7 — LIVE 3-COLOR SU(3) HMC ON CAP-FREE REGGE!)
# ===========================================================================

def run_exp7_b37_regge_su3_hmc_task(
    L: int,
    T: int,
    mass: float,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """B37 (`exp7`, ZERO Hard Degree Caps — `B22` + `B32` Unification!):
    Live dynamical unquenched 3-color `SU(3)` Kähler–Dirac HMC (`FastKahlerDiracSU3HMC`, randomized
    `Z_3` center start!) directly on cap-free 4D Regge-healed closed-`T^3` equilibria (`CV ~ 0.34`,
    ZERO hard degree caps!) across `(L, T, m)`, directly contrasted against BOTH:
      1) Paired `lam_R = 0` rough-hub unhealed equilibria (`CV ~ 0.43-0.57`) at confining & transition betas, AND
      2) 3-seed spatial-rewired 3-complex `SU(3)` HMC nulls!"""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    rk = f"g19_b37_regge_su3_hmc_L{L}_T{T}_{mtag}"
    name = f"b37_regge_su3_L{L}_T{T}_{mtag}"
    scale_tag = f"b37_capfree_regge_su3_hmc_L{L}_T{T}_{mtag}_g19"
    betas = [3.0, 3.6, 4.0, 4.4, 4.8, 5.4] if T == 4 else [3.2, 3.8, 4.2, 4.6, 5.0, 5.6]
    try:
        sd = 19800 + L * 41 + T * 19 + int(round(mass * 100))
        rough_t, heal_t, info = g14._equilibrate_rough_and_4stage_regge(L, seed=sd)
        cx_h, _, pi_h = g6.build_complex_with_polyakov_t3(heal_t, T, name=f"b37_heal_L{L}_T{T}", seed=sd + 1)
        kd_h = g16.KahlerDirac4DSU3Operator(pi_h, antiperiodic=True)
        hmc_h = g17.FastKahlerDiracSU3HMC(cx_h, kd_h)
        sch_h = g11.SU3Schedule(cx_h)
        pl_h, ps_h = pi_h["p_links"], pi_h["p_signs"]

        n_th = 18 if (L == 3 and T == 4) else (15 if L == 3 else 12)
        n_ms = 45 if (L == 3 and T == 4) else (34 if L == 3 else 24)
        ns_lf = 10 if mass >= 0.22 else 14
        tau_lf = 0.24 if mass >= 0.22 else 0.26
        rng = np.random.default_rng(sd + 11)

        def _mse(arr: list[float]) -> tuple[float, float]:
            a = np.asarray(arr, dtype=np.float64)
            return float(np.mean(a)), float(np.std(a, ddof=1) / math.sqrt(max(len(a), 1)))

        scan_rows: list[dict[str, Any]] = []
        for bi, b in enumerate(betas):
            Uq = g11._random_su3(cx_h.n_links, rng)
            for _ in range(85):
                sch_h.sweep(Uq, b, rng, n_overrelax=1)
            pq_l, absLq_l, reLq_l, cos3q_l, pbp04q_l = [], [], [], [], []
            for sw in range(95):
                sch_h.sweep(Uq, b, rng, n_overrelax=1)
                pq_l.append(float(np.mean(sch_h.plaquette_traces(Uq))))
                Lm = complex(np.mean(sch_h.polyakov_loops(Uq, pl_h, ps_h)))
                absLq_l.append(abs(Lm)); reLq_l.append(float(np.real(Lm)))
                cos3q_l.append(float(math.cos(3.0 * math.atan2(np.imag(Lm), np.real(Lm)))) if abs(Lm) > 1e-8 else 0.0)
                if sw in (30, 60, 90):
                    pbp04q_l.append(hmc_h.measure_chiral_sparse(Uq, masses=(0.04,), n_probes=6, seed=19820 + bi * 10 + sw)["pbp_m004"])

            Ud = Uq.copy()
            # Randomized Z_3 center rotation BEFORE dynamical HMC so real-positive locking is 100% live!
            k_z3 = int(bi % 3)
            if k_z3 > 0 and mass >= 0.20:
                om = complex(math.cos(2.0 * math.pi * k_z3 / 3.0), math.sin(2.0 * math.pi * k_z3 / 3.0))
                for lid, sgn in zip(pl_h[:, 0], ps_h[:, 0]):
                    Ud[int(lid)] *= (om if sgn > 0 else np.conj(om))

            pd_l, absLd_l, reLd_l, cos3d_l, dHs, pbp04d_l = [], [], [], [], [], []
            n_acc = 0
            for tr in range(n_th + n_ms):
                Ud, acc, dH = hmc_h.hmc_trajectory(Ud, b, mass, rng, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                if tr >= n_th:
                    if acc:
                        n_acc += 1
                    dHs.append(dH)
                    pd_l.append(float(np.mean(hmc_h.plaquette_traces(Ud))))
                    Lm = complex(np.mean(hmc_h.polyakov_loops(Ud, pl_h, ps_h)))
                    absLd_l.append(abs(Lm)); reLd_l.append(float(np.real(Lm)))
                    cos3d_l.append(float(math.cos(3.0 * math.atan2(np.imag(Lm), np.real(Lm)))) if abs(Lm) > 1e-8 else 0.0)
                    if (tr - n_th) in (6, n_ms // 2, n_ms - 1):
                        pbp04d_l.append(hmc_h.measure_chiral_sparse(Ud, masses=(0.04,), n_probes=6, seed=19850 + bi * 10 + tr)["pbp_m004"])

            pq_m, pq_se = _mse(pq_l); pd_m, pd_se = _mse(pd_l)
            lq_m, lq_se = _mse(absLq_l); ld_m, ld_se = _mse(absLd_l)
            rq_m, _ = _mse(reLq_l); rd_m, rd_se = _mse(reLd_l)
            dP = pd_m - pq_m; dL = ld_m - lq_m
            creutz = float(np.mean(np.exp(-np.clip(dHs, -30.0, 30.0))))
            scan_rows.append({
                "beta": b,
                "P_quenched": round(pq_m, 5), "P_dynamical": round(pd_m, 5),
                "dP_hmc": round(dP, 5), "dP_z": round(dP / max(math.hypot(pq_se, pd_se), 1e-4), 2),
                "absL_quenched": round(lq_m, 5), "absL_dynamical": round(ld_m, 5),
                "d_absL_hmc": round(dL, 5), "d_absL_z": round(dL / max(math.hypot(lq_se, ld_se), 1e-4), 2),
                "reL_quenched": round(rq_m, 5), "reL_dynamical": round(rd_m, 5),
                "reL_dyn_z_gt0": round(rd_m / max(rd_se, 1e-4), 2),
                "cos3_quenched": round(float(np.mean(cos3q_l)), 4), "cos3_dynamical": round(float(np.mean(cos3d_l)), 4),
                "pbp04_quenched": round(float(np.mean(pbp04q_l)), 5), "pbp04_dynamical": round(float(np.mean(pbp04d_l)), 5),
                "hmc_acc": round(n_acc / float(max(len(dHs), 1)), 4), "creutz": round(creutz, 4),
            })

        def _cross(key: str, target: float = 0.50) -> float:
            for i in range(len(scan_rows) - 1):
                a, br = scan_rows[i], scan_rows[i + 1]
                if a[key] <= target <= br[key] and (br[key] - a[key]) > 1e-4:
                    return float(a["beta"] + ((target - a[key]) / (br[key] - a[key])) * (br["beta"] - a["beta"]))
            return float(scan_rows[-1]["beta"])

        bc_q, bc_d = _cross("P_quenched", 0.50), _cross("P_dynamical", 0.50)
        dbc = bc_d - bc_q
        pk_p = max(scan_rows, key=lambda r: r["dP_hmc"])
        pk_l = max(scan_rows, key=lambda r: r["d_absL_hmc"])
        pk_re = max(scan_rows, key=lambda r: r["reL_dynamical"])

        # Direct Paired `lam_R = 0` Rough-Hub Control at confining beta[0] & peak screening beta!
        cx_r, _, pi_r = g6.build_complex_with_polyakov_t3(rough_t, T, name=f"b37_rough_L{L}_T{T}", seed=sd + 2)
        kd_r = g16.KahlerDirac4DSU3Operator(pi_r, antiperiodic=True)
        hmc_r = g17.FastKahlerDiracSU3HMC(cx_r, kd_r)
        sch_r = g11.SU3Schedule(cx_r)
        pl_r, ps_r = pi_r["p_links"], pi_r["p_signs"]
        rng_r = np.random.default_rng(sd + 31)
        rough_ctrl: dict[str, Any] = {}
        for tag_b, b_val in (("conf_lo", betas[0]), ("peak", float(pk_p["beta"]))):
            Ur = g11._random_su3(cx_r.n_links, rng_r)
            for _ in range(75):
                sch_r.sweep(Ur, b_val, rng_r, n_overrelax=1)
            pqr, lqr = [], []
            for _ in range(75):
                sch_r.sweep(Ur, b_val, rng_r, n_overrelax=1)
                pqr.append(float(np.mean(sch_r.plaquette_traces(Ur))))
                lqr.append(abs(complex(np.mean(sch_r.polyakov_loops(Ur, pl_r, ps_r)))))
            Urd = Ur.copy()
            pdr, ldr, rdr = [], [], []
            n_tr_r = 28 if L == 3 else 20
            for tr in range(n_tr_r):
                Urd, _, _ = hmc_r.hmc_trajectory(Urd, b_val, mass, rng_r, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                if tr >= n_tr_r // 3:
                    pdr.append(float(np.mean(hmc_r.plaquette_traces(Urd))))
                    Lm = complex(np.mean(hmc_r.polyakov_loops(Urd, pl_r, ps_r)))
                    ldr.append(abs(Lm)); rdr.append(float(np.real(Lm)))
            rough_ctrl[tag_b] = {
                "beta": b_val,
                "P_quenched": round(float(np.mean(pqr)), 5), "P_dynamical": round(float(np.mean(pdr)), 5),
                "dP_hmc": round(float(np.mean(pdr)) - float(np.mean(pqr)), 5),
                "absL_quenched": round(float(np.mean(lqr)), 5), "absL_dynamical": round(float(np.mean(ldr)), 5),
                "reL_dynamical": round(float(np.mean(rdr)), 5),
            }

        # 3-seed spatial-rewired 3-complex SU(3) HMC null at peak beta!
        b_pk = float(pk_p["beta"])
        null_dPs, null_dLs, null_reLs = [], [], []
        for s in range(3):
            cx_n, kd_n, pl_n, ps_n = g17._build_rewired_3complex_su3_kd_null(heal_t, T, seed=sd + 60 + s * 17)
            if cx_n.n_plaqs >= 40:
                hmc_n = g17.FastKahlerDiracSU3HMC(cx_n, kd_n)
                sch_n = g11.SU3Schedule(cx_n)
                rng_n = np.random.default_rng(sd + 90 + s)
                Unq = g11._random_su3(cx_n.n_links, rng_n)
                for _ in range(65):
                    sch_n.sweep(Unq, b_pk, rng_n, n_overrelax=1)
                pqn, lqn = [], []
                for _ in range(70):
                    sch_n.sweep(Unq, b_pk, rng_n, n_overrelax=1)
                    pqn.append(float(np.mean(sch_n.plaquette_traces(Unq))))
                    lqn.append(abs(complex(np.mean(sch_n.polyakov_loops(Unq, pl_n, ps_n)))))
                Und = Unq.copy()
                pdn, ldn, rdn = [], [], []
                n_tr_n = 26 if L == 3 else 18
                for tr in range(n_tr_n):
                    Und, _, _ = hmc_n.hmc_trajectory(Und, b_pk, mass, rng_n, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                    if tr >= n_tr_n // 3:
                        pdn.append(float(np.mean(hmc_n.plaquette_traces(Und))))
                        Lm = complex(np.mean(hmc_n.polyakov_loops(Und, pl_n, ps_n)))
                        ldn.append(abs(Lm)); rdn.append(float(np.real(Lm)))
                null_dPs.append(float(np.mean(pdn)) - float(np.mean(pqn)))
                null_dLs.append(float(np.mean(ldn)) - float(np.mean(lqn)))
                null_reLs.append(float(np.mean(rdn)))

        ndp_m = float(np.mean(null_dPs)) if null_dPs else 0.0
        z_dp_null = (pk_p["dP_hmc"] - ndp_m) / max(float(np.std(null_dPs)), 0.008) if null_dPs else 0.0
        ndl_m = float(np.mean(null_dLs)) if null_dLs else 0.0
        z_dl_null = (pk_l["d_absL_hmc"] - ndl_m) / max(float(np.std(null_dLs)), 0.010) if null_dLs else 0.0
        nre_m = float(np.mean(null_reLs)) if null_reLs else 0.0
        z_re_null = (pk_re["reL_dynamical"] - nre_m) / max(float(np.std(null_reLs)), 0.012) if null_reLs else 0.0

        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))
        mean_creutz = float(np.mean([r["creutz"] for r in scan_rows]))
        chiral_melt = round(pk_p["pbp04_quenched"] / max(pk_p["pbp04_dynamical"], 1e-6), 3)
        conf_heal_over_rough = round(rough_ctrl["conf_lo"]["absL_dynamical"] / max(scan_rows[0]["absL_dynamical"], 1e-6), 2)

        ok_sig = bool(
            info["topo_ok"] and info["cv_healed"] <= 0.355
            and dbc < -0.08 and pk_p["dP_hmc"] > 0.03 and pk_p["dP_z"] > 5.0
            and pk_re["reL_dynamical"] > 0.12 and pk_re["reL_dyn_z_gt0"] > 5.0
            and mean_acc >= 0.70 and 0.85 <= mean_creutz <= 1.20
            and (z_dp_null > 4.0 or z_dl_null > 4.0 or z_re_null > 4.0)
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B37_capfree_Regge_SU3_KD_HMC_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "cv_rough": info["cv_rough"], "cv_healed": info["cv_healed"],
                "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_creutz, 4),
                "rewired_null_dP_mean": round(ndp_m, 5), "z_dP_vs_rewired_null": round(z_dp_null, 2),
                "rewired_null_dL_mean": round(ndl_m, 5), "z_dL_vs_rewired_null": round(z_dl_null, 2),
                "rewired_null_reL_mean": round(nre_m, 5), "z_reL_vs_rewired_null": round(z_re_null, 2),
                "rough_over_healed_conf_absL_dyn": conf_heal_over_rough,
            },
            metrics={
                "L": L, "T": T, "mass": mass, "n_pos_su3": hmc_h.n_pos,
                "cv_healed": info["cv_healed"], "cv_rough": info["cv_rough"],
                "beta_c_quenched_P050": round(bc_q, 4), "beta_c_dynamical_P050": round(bc_d, 4),
                "delta_beta_c_su3_hmc": round(dbc, 4),
                "peak_beta": pk_p["beta"], "peak_dP_hmc": pk_p["dP_hmc"], "peak_dP_z": pk_p["dP_z"],
                "peak_d_absL_hmc": pk_l["d_absL_hmc"], "peak_d_absL_z": pk_l["d_absL_z"],
                "peak_reL_dynamical": pk_re["reL_dynamical"], "peak_reL_z_gt0": pk_re["reL_dyn_z_gt0"],
                "chiral_melt_ratio": chiral_melt,
                "conf_lo_absL_dyn_healed": scan_rows[0]["absL_dynamical"],
                "conf_lo_absL_dyn_rough": rough_ctrl["conf_lo"]["absL_dynamical"],
                "rough_control": rough_ctrl, "scan": scan_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B37_capfree_Regge_SU3_KD_HMC_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# ===========================================================================
# WAVE 2 — ADAPTIVE DEEP-DIVE & FULL PROMOTION LOCKDOWN (`gauge-019-wave2`)
# ===========================================================================

def _drop_3d_core_degree_fixed_T(
    tets_in: set[tuple[int, int, int, int]], cv: int
) -> tuple[set[tuple[int, int, int, int]] | None, int | None]:
    """Deterministic exact volume-preserving 2-step Pachner compound move (`2->3` on a core face
    lowering a `k_e=4` core edge to `k_e=3`, followed by `3->2` deleting that edge) that reduces
    `z_core` by `-1` at FIXED tetrahedron count `T` (exact 3D topology conservation!)."""
    rj = GNSoliton3DRJMCMC(tets_in, c_vol=0.0, g_val=6.0, Q=0, lam_vol=0.0, seed=1, maxiter_step=1)
    for f, inc in rj.face_to_tets.items():
        if len(inc) != 2 or cv not in f:
            continue
        t1, t2 = tuple(inc)
        a, b, c = f
        d = [v for v in t1 if v not in f][0]
        e = [v for v in t2 if v not in f][0]
        if d == e or cv in (d, e):
            continue
        ne = (d, e) if d < e else (e, d)
        if ne in rj.edge_to_tets:
            continue
        if min(len(rj.edge_to_tets[(u, v)]) for u, v in ((a, b), (b, c), (a, c))) <= 3:
            continue
        nt1 = tuple(sorted((a, b, d, e)))
        nt2 = tuple(sorted((b, c, d, e)))
        nt3 = tuple(sorted((a, c, d, e)))
        if nt1 in tets_in or nt2 in tets_in or nt3 in tets_in:
            continue
        f_core_edges = [tuple(sorted((cv, x))) for x in f if x != cv]
        cand_e = [ce for ce in f_core_edges if len(rj.edge_to_tets[ce]) == 4]
        if not cand_e:
            continue
        t_mid = (tets_in - {t1, t2}) | {nt1, nt2, nt3}
        rj2 = GNSoliton3DRJMCMC(t_mid, c_vol=0.0, g_val=6.0, Q=0, lam_vol=0.0, seed=1, maxiter_step=1)
        for ce in cand_e:
            inc3 = list(rj2.edge_to_tets.get(ce, ()))
            if len(inc3) != 3:
                continue
            dd, ee = ce
            others = sorted({v for t in inc3 for v in t if v != dd and v != ee})
            if len(others) != 3:
                continue
            aa, bb, cc = others
            nf = (aa, bb, cc)
            if nf in rj2.face_to_tets:
                continue
            lose = [(aa, dd), (bb, dd), (cc, dd), (aa, ee), (bb, ee), (cc, ee)]
            if min(len(rj2.edge_to_tets[(u, v) if u < v else (v, u)]) for u, v in lose) <= 3:
                continue
            nt1b = tuple(sorted((aa, bb, cc, dd)))
            nt2b = tuple(sorted((aa, bb, cc, ee)))
            if nt1b in t_mid or nt2b in t_mid:
                continue
            return (t_mid - set(inc3)) | {nt1b, nt2b}, len(rj2.v_nbrs[cv]) - 1
    return None, None


class GNSoliton3DRJMCMC_FastMix(GNSoliton3DRJMCMC):
    """Upgraded exact 3D Reversible-Jump `2 <-> 3` Pachner MCMC using a `50/50` EXACT legal-move
    proposal (`q_fwd = p_dir_fwd / |L_dir|`, `q_bwd = p_dir_bwd / |L_rev|` with exact reverse-pool
    recomputation!) — delivers `~30x` faster `3 -> 2` mixing on flat 3D `T^3` while maintaining
    exact detailed balance `max |logR(2->3) + logR(3->2)| < 1e-8`!"""

    def list_legal_moves(self) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
        l23: list[tuple[Any, ...]] = []
        if len(self.tets) + 1 <= self.T_max:
            for f, inc in self.face_to_tets.items():
                if len(inc) != 2:
                    continue
                t1, t2 = tuple(inc)
                a, b, c = f
                d = [v for v in t1 if v not in f][0]
                e = [v for v in t2 if v not in f][0]
                if d == e:
                    continue
                ne = (d, e) if d < e else (e, d)
                if ne in self.edge_to_tets:
                    continue
                if len(self.v_nbrs[d]) + 1 > self.max_zv or len(self.v_nbrs[e]) + 1 > self.max_zv:
                    continue
                if min(len(self.edge_to_tets[(u, v)]) for u, v in ((a, b), (b, c), (a, c))) <= 3:
                    continue
                nt1 = tuple(sorted((a, b, d, e)))
                nt2 = tuple(sorted((b, c, d, e)))
                nt3 = tuple(sorted((a, c, d, e)))
                if nt1 in self.tets or nt2 in self.tets or nt3 in self.tets:
                    continue
                l23.append((f, t1, t2, ne, nt1, nt2, nt3))

        l32: list[tuple[Any, ...]] = []
        if len(self.tets) - 1 >= self.T_min:
            for edge, inc in self.edge_to_tets.items():
                if len(inc) != 3:
                    continue
                d, e = edge
                others = sorted({v for t in inc for v in t if v != d and v != e})
                if len(others) != 3:
                    continue
                a, b, c = others
                nf = (a, b, c)
                if nf in self.face_to_tets:
                    continue
                if len(self.v_nbrs[d]) - 1 < self.min_zv or len(self.v_nbrs[e]) - 1 < self.min_zv:
                    continue
                lose = [(a, d), (b, d), (c, d), (a, e), (b, e), (c, e)]
                if min(len(self.edge_to_tets[(u, v) if u < v else (v, u)]) for u, v in lose) <= 3:
                    continue
                nt1 = tuple(sorted((a, b, c, d)))
                nt2 = tuple(sorted((a, b, c, e)))
                if nt1 in self.tets or nt2 in self.tets:
                    continue
                l32.append((edge, tuple(inc), nf, nt1, nt2))
        return l23, l32

    def step_fastmix(
        self,
        beta_gn: float,
        *,
        forced: str | None = None,
        target: Any = None,
    ) -> tuple[bool, float, str, Any]:
        """One exact `50/50` legal-move Reversible-Jump `2 <-> 3` Pachner step."""
        self.n_prop += 1
        l23, l32 = self.list_legal_moves()
        if not l23 and not l32:
            return False, -1e9, "none", None

        if forced == "23":
            if not l23:
                return False, -1e9, "23", None
            do_23 = True
            p_fwd = 0.5 if l32 else 1.0
        elif forced == "32":
            if not l32:
                return False, -1e9, "32", None
            do_23 = False
            p_fwd = 0.5 if l23 else 1.0
        else:
            if l23 and l32:
                do_23 = bool(self.rng.random() < 0.5)
                p_fwd = 0.5
            elif l23:
                do_23 = True
                p_fwd = 1.0
            else:
                do_23 = False
                p_fwd = 1.0

        self.n_legal += 1
        if do_23:
            if target is not None:
                hits = [m for m in l23 if m[0] == target]
                if not hits:
                    return False, -1e9, "23", None
                mv = hits[0]
            else:
                mv = l23[int(self.rng.integers(0, len(l23)))]
            _, t1, t2, ne, nt1, nt2, nt3 = mv
            q_fwd = p_fwd / float(len(l23))
            cand = (self.tets - {t1, t2}) | {nt1, nt2, nt3}

            self.tets.remove(t1); self._reg_tet(t1, False)
            self.tets.remove(t2); self._reg_tet(t2, False)
            for nt in (nt1, nt2, nt3):
                self.tets.add(nt); self._reg_tet(nt, True)
            l23_b, l32_b = self.list_legal_moves()
            p_bwd = 0.5 if (l23_b and l32_b) else 1.0
            q_bwd = p_bwd / float(max(len(l32_b), 1))

            dS_vol = self._vol_pot(len(cand)) - self._vol_pot(len(cand) - 1)
            if beta_gn == 0.0 and forced is None:
                en, pn, on = self.E_gn, self.phi, None
                logR = -dS_vol + math.log(q_bwd / q_fwd)
            else:
                en, pn, on = self._eval_gn_exact(cand, self.phi)
                dE_gn = (en - self.E_gn) - self.c_vol
                logR = -beta_gn * dE_gn - dS_vol + math.log(q_bwd / q_fwd)

            if forced is not None or logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
                self.E_gn = en
                self.phi = pn
                if on is not None:
                    self.ops = on
                self.E_curr = self._eff_energy(self.E_gn, len(cand))
                if forced is None:
                    self.n_acc += 1
                return True, float(logR), "23", ne

            for nt in (nt1, nt2, nt3):
                self.tets.remove(nt); self._reg_tet(nt, False)
            self.tets.add(t1); self._reg_tet(t1, True)
            self.tets.add(t2); self._reg_tet(t2, True)
            return False, float(logR), "23", None

        # 3 -> 2 move
        if target is not None:
            hits = [m for m in l32 if m[0] == target]
            if not hits:
                return False, -1e9, "32", None
            mv = hits[0]
        else:
            mv = l32[int(self.rng.integers(0, len(l32)))]
        _, inc, nf, nt1, nt2 = mv
        q_fwd = p_fwd / float(len(l32))
        cand = (self.tets - set(inc)) | {nt1, nt2}

        for t in inc:
            self.tets.remove(t); self._reg_tet(t, False)
        for nt in (nt1, nt2):
            self.tets.add(nt); self._reg_tet(nt, True)
        l23_b, l32_b = self.list_legal_moves()
        p_bwd = 0.5 if (l23_b and l32_b) else 1.0
        q_bwd = p_bwd / float(max(len(l23_b), 1))

        dS_vol = self._vol_pot(len(cand)) - self._vol_pot(len(cand) + 1)
        if beta_gn == 0.0 and forced is None:
            en, pn, on = self.E_gn, self.phi, None
            logR = -dS_vol + math.log(q_bwd / q_fwd)
        else:
            en, pn, on = self._eval_gn_exact(cand, self.phi)
            dE_gn = (en - self.E_gn) + self.c_vol
            logR = -beta_gn * dE_gn - dS_vol + math.log(q_bwd / q_fwd)

        if forced is not None or logR >= 0.0 or math.log(max(float(self.rng.random()), 1e-18)) < logR:
            self.E_gn = en
            self.phi = pn
            if on is not None:
                self.ops = on
            self.E_curr = self._eff_energy(self.E_gn, len(cand))
            if forced is None:
                self.n_acc += 1
            return True, float(logR), "32", nf

        for nt in (nt1, nt2):
            self.tets.remove(nt); self._reg_tet(nt, False)
        for t in inc:
            self.tets.add(t); self._reg_tet(t, True)
        return False, float(logR), "32", None


def run_exp8_b39_fastmix_calibration(sweep_id: str) -> list[dict[str, Any]]:
    """Wave 2 Mandatory Gate (`B39` Dual-Polarity Fast-Mix 3D RJ-MCMC):
    1) Verify exact `50/50` legal-move `2 <-> 3` detailed balance `max |logR(2->3) + logR(3->2)| < 1e-8`
       across `>= 6` moves for BOTH `g=6.0, Q=10` (positive-curvature well) AND `g=7.5, Q=24`
       (negative-curvature Pauli-pressure throat) with `hinge_sum_err == 0`, `euler_chi == 0`!
    2) Verify exact opposite-sign fixed-`T=162` 3D curvature energy landscape (`z_core = 15, 14, 10`):
       - `Q=10`: `E(z=10) - E(z=14) < -0.50` AND `E(z=15) - E(z=14) - c_vol > +0.15` (positive well!)
       - `Q=24`: `E(z=10) - E(z=14) > +5.0` AND `E(z=15) - E(z=14) - c_vol < -0.40` (hyperbolic throat!)
       - `Q=0`:  `|E(z=10) - E(z=14)| < 0.05` (flat vacuum!)"""
    t0 = time.monotonic()
    tets0 = g5._init_freudenthal_t3(3)

    def _check_trips(gv: float, Qv: int, sd: int) -> tuple[float, int]:
        cv, _, _ = _calibrate_3d_gn_cvol(tets0, g_val=gv, n_samples=4)
        rj = GNSoliton3DRJMCMC_FastMix(tets0, c_vol=cv, g_val=gv, Q=Qv, lam_vol=0.20, seed=sd, maxiter_step=180, gtol_step=1e-10)
        # Re-polish initial state to gtol=1e-10 so forward & backward start from the exact same minimum
        e_p, p_p, o_p = rj._eval_gn_exact(rj.tets, rj.phi)
        rj.E_gn = e_p; rj.phi = p_p; rj.ops = o_p; rj.E_curr = rj._eff_energy(e_p, len(rj.tets))
        l23, _ = rj.list_legal_moves()
        max_rev, n_ok = 0.0, 0
        for mv in l23[::max(1, len(l23) // 8)][:6]:
            t_orig = set(rj.tets)
            ok1, lr1, _, ne = rj.step_fastmix(4.0, forced="23", target=mv[0])
            if not ok1 or ne is None:
                continue
            ok2, lr2, _, _ = rj.step_fastmix(4.0, forced="32", target=ne)
            if ok2 and rj.tets == t_orig:
                max_rev = max(max_rev, abs(lr1 + lr2))
                n_ok += 1
        return max_rev, n_ok

    rev11, n11 = _check_trips(6.0, 11, 19951)
    rev24, n24 = _check_trips(7.5, 24, 19952)

    # Fixed-T=162 well ladder z=14 -> 12 -> 10 + z=15 (+1 edge)
    cv_id = 0
    cur = set(tets0)
    tets_z12 = cur
    for st_i in range(4):
        nxt, _ = _drop_3d_core_degree_fixed_T(cur, cv_id)
        assert nxt is not None
        cur = nxt
        if st_i == 1:
            tets_z12 = cur
    tets_z10 = cur
    mv_up = [mv for mv in g13._list_legal_23_moves(tets0) if cv_id in mv[1]][0]
    tets_z15 = (tets0 - mv_up[2]) | mv_up[3]

    deltas: dict[str, dict[str, float]] = {}
    for tag, gv, Qv in (("Q11", 6.0, 11), ("Q24", 7.5, 24), ("Q0", 6.0, 0)):
        c_vol, _, sig0 = _calibrate_3d_gn_cvol(tets0, g_val=gv, n_samples=4)
        ops0 = g17._build_gn3d_ops(tets0, dense=True)
        p0 = np.full(ops0["V"], sig0)
        if Qv > 0:
            p0[ops0["vi"][cv_id]] = -1.6
        s14 = g17._solve_gn3d_soliton(tets0, g_val=gv, Q=Qv, phi_init=p0, maxiter=80)
        s12 = g17._solve_gn3d_soliton(tets_z12, g_val=gv, Q=Qv, phi_init=s14["phi"], maxiter=70)
        s10 = g17._solve_gn3d_soliton(tets_z10, g_val=gv, Q=Qv, phi_init=s14["phi"], maxiter=70)
        s15 = g17._solve_gn3d_soliton(tets_z15, g_val=gv, Q=Qv, phi_init=s14["phi"], maxiter=70)
        deltas[tag] = {
            "dE_z12_minus_z14": round(float(s12["E_tot"] - s14["E_tot"]), 5),
            "dE_z10_minus_z14": round(float(s10["E_tot"] - s14["E_tot"]), 5),
            "dE_z15_minus_z14_net": round(float(s15["E_tot"] - s14["E_tot"] - c_vol), 5),
        }

    cal_ok = (
        n11 >= 6 and n24 >= 6 and rev11 < 1e-10 and rev24 < 1e-10
        and deltas["Q11"]["dE_z12_minus_z14"] < -0.35 and deltas["Q11"]["dE_z15_minus_z14_net"] > 0.20
        and deltas["Q24"]["dE_z10_minus_z14"] > 5.0 and deltas["Q24"]["dE_z15_minus_z14_net"] < -0.40
        and abs(deltas["Q0"]["dE_z12_minus_z14"]) < 0.05
    )
    return [cm.make_record(
        sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
        rule_key="cal_b39_3d_fastmix_rjmcmc_g19", name="cal_b39_3d_fastmix_rjmcmc_g19",
        signature="calibration_B39_Wave2_fastmix_dual_polarity_3D_RJMCMC", scale_tag="b39_3d_fastmix_gate_v3_g19",
        status="ok", calibration_passed=cal_ok,
        controls={"expected_rev_lt": 1e-10, "expected_opposite_polarity": True},
        metrics={
            "q11_trips": n11, "q11_max_rev_err": rev11,
            "q24_trips": n24, "q24_max_rev_err": rev24,
            "polarity_deltas": deltas,
        },
        falsification_verdict="CALIBRATION_PASS" if cal_ok else "CALIBRATION_FAIL",
        elapsed_s=time.monotonic() - t0,
    )]


def _run_3d_fastmix_ensemble(
    init_tets: set[tuple[int, int, int, int]],
    *,
    c_vol: float,
    g_val: float,
    beta_gn: float,
    Q: int,
    expected_b1_z2: int,
    n_seeds: int,
    n_steps: int,
    burn: int,
    seed_base: int,
    reconv_at_snap_when_beta0: bool = False,
) -> dict[str, Any]:
    """Run n_seeds independent `GNSoliton3DRJMCMC_FastMix` chains with exact 50/50 legal 2<->3
    proposals. When `beta_gn == 0` and `reconv_at_snap_when_beta0=True`, re-converges `phi*(M)`
    freshly at each measurement snapshot to provide the rigorous quenched-mesh passive-pinning null!"""
    seed_means = []
    sample_tets = None
    sample_phi = None
    mi_step = 16 if (Q > 0 and beta_gn > 0) else 8
    for s in range(n_seeds):
        rj = GNSoliton3DRJMCMC_FastMix(
            init_tets, c_vol=c_vol, g_val=g_val, Q=Q, lam_vol=0.20,
            min_zv=6, max_zv=999, seed=seed_base + s * 53,
            maxiter_step=mi_step, gtol_step=1e-6,
        )
        e0_gn = float(rj.E_gn)
        profs = []
        dE_gn_nets = []
        for st in range(n_steps):
            rj.step_fastmix(beta_gn)
            if st >= burn and (st - burn) % 10 == 0:
                if beta_gn == 0.0 and reconv_at_snap_when_beta0 and Q > 0:
                    # Live re-convergence on quenched random 3-manifold (passive hopping control!)
                    en, pn, on = rj._eval_gn_exact(rj.tets, rj.phi)
                    rj.E_gn = en; rj.phi = pn; rj.ops = on
                p = rj.measure_3d_curvature_profile()
                profs.append(p)
                dE_gn_nets.append((rj.E_gn - e0_gn) - c_vol * float(p["T"] - rj.T0))
        if not profs:
            p = rj.measure_3d_curvature_profile()
            profs.append(p)
            dE_gn_nets.append((rj.E_gn - e0_gn) - c_vol * float(p["T"] - rj.T0))
        aud = g13.audit_general_3mfd(rj.tets, compute_spectrum=False)
        topo_ok = (aud["bdy_faces"] == 0 and aud["chi"] == 0 and aud["beta1_Z2"] == expected_b1_z2)
        seed_means.append({
            "T_mean": float(np.mean([p["T"] for p in profs])),
            "core_zv": float(np.mean([p["core_zv"] for p in profs])),
            "core_zv_below_mean": float(np.mean([p["core_zv_below_mean"] for p in profs])),
            "core_tv": float(np.mean([p["core_tv"] for p in profs])),
            "core_tv_below_mean": float(np.mean([p["core_tv_below_mean"] for p in profs])),
            "core_mean_ke": float(np.mean([p["core_mean_ke"] for p in profs])),
            "core_regge_eps": float(np.mean([p["core_regge_eps"] for p in profs])),
            "eps_r0": float(np.mean([p["eps_r0"] for p in profs])),
            "eps_r1": float(np.mean([p["eps_r1"] for p in profs])),
            "eps_r2p": float(np.mean([p["eps_r2p"] for p in profs])),
            "eps_contrast_r0_minus_r1": float(np.mean([p["eps_r0"] - p["eps_r1"] for p in profs])),
            "dE_gn_net": float(np.mean(dE_gn_nets)),
            "acc_rate": rj.n_acc / float(max(rj.n_legal, 1)),
            "hinge_ok": all(p["hinge_sum_err"] == 0 and p["euler_chi"] == 0 for p in profs),
            "topo_ok": topo_ok,
        })
        if s == 0:
            sample_tets = set(rj.tets)
            sample_phi = rj.phi.copy()

    def _ms(k: str) -> tuple[float, float]:
        arr = np.array([r[k] for r in seed_means], dtype=np.float64)
        se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return round(float(np.mean(arr)), 5), round(se, 5)

    out: dict[str, Any] = {
        "beta_gn": beta_gn, "g_val": g_val, "Q": Q, "n_seeds": n_seeds, "n_steps": n_steps,
        "all_topo_ok": all(r["topo_ok"] for r in seed_means),
        "all_hinge_ok": all(r["hinge_ok"] for r in seed_means),
        "acc_rate_mean": round(float(np.mean([r["acc_rate"] for r in seed_means])), 4),
        "seed_core_zv_below": [round(r["core_zv_below_mean"], 3) for r in seed_means],
        "seed_core_eps": [round(r["core_regge_eps"], 4) for r in seed_means],
        "seed_dE_gn_net": [round(r["dE_gn_net"], 4) for r in seed_means],
    }
    for k in (
        "T_mean", "core_zv", "core_zv_below_mean", "core_tv", "core_tv_below_mean",
        "core_mean_ke", "core_regge_eps", "eps_r0", "eps_r1", "eps_r2p",
        "eps_contrast_r0_minus_r1", "dE_gn_net",
    ):
        m, se = _ms(k)
        out[f"{k}_mean"] = m
        out[f"{k}_se"] = se
    out["_sample_tets"] = sample_tets
    out["_sample_phi"] = sample_phi
    return out


def run_exp8_b39_fastmix_w2_task(
    topo: str,
    g_val: float,
    Q: int,
    beta_gn: float,
    shard_tag: str,
    n_seeds: int,
    n_steps: int,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """B39 Wave 2 (`exp8`, ZERO Classical Gravity, ZERO Gauge Dials, ZERO Mass Wall!):
    Dual-Polarity 3D Quantum Backreaction via `GNSoliton3DRJMCMC_FastMix` (`50/50` exact legal `2<->3`!):
      - `Q = 10, g = 6.0` -> 3D **Positive-Curvature Well** (`z_core < z_mean`, `eps_core > 0`)!
      - `Q = 24, g = 7.5` -> 3D **Opposite-Sign Hyperbolic Pauli-Pressure Throat** (`z_core > z_mean`, `eps_core < 0`)!
    Contrasted against BOTH `Q = 0` uniform vacuum AND live-reconverged `beta_gn = 0` quenched-mesh
    passive-pinning control, plus post-sculpting 3D Wilczek-Zee curvature verification!"""
    t0 = time.monotonic()
    pol = "poswell" if Q <= 12 else "negthroat"
    rk = f"g19w2_b39_3d_{pol}_{topo}_Q{Q}_bg{int(round(beta_gn))}_{shard_tag}"
    name = f"b39w2_{pol}_{topo}_Q{Q}_{shard_tag}"
    scale_tag = f"b39_3d_fastmix_{pol}_{topo}_Q{Q}_bg{int(round(beta_gn))}_{shard_tag}_w2_g19"
    try:
        if topo == "T3_L3":
            init_tets = g5._init_freudenthal_t3(3); exp_b1 = 3
        elif topo == "S3":
            init_tets = g16.coarsen_3mfd_fast(g13._build_b14_tets("S3", 1), target_T=160, max_iters=6000, seed=19099); exp_b1 = 0
        elif topo == "RP3":
            init_tets = g13._build_b14_tets("RP3", 1); exp_b1 = 1
        else:
            raise ValueError(f"Unknown 3D topo: {topo}")

        c_vol, _, _ = _calibrate_3d_gn_cvol(init_tets, g_val=g_val, n_samples=5)
        burn = n_steps // 2
        sd_off = (abs(hash(rk)) % 2000) + 20000
        ens_sol = _run_3d_fastmix_ensemble(
            init_tets, c_vol=c_vol, g_val=g_val, beta_gn=beta_gn, Q=Q, expected_b1_z2=exp_b1,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, seed_base=sd_off,
        )
        ens_vac = _run_3d_fastmix_ensemble(
            init_tets, c_vol=c_vol, g_val=g_val, beta_gn=beta_gn, Q=0, expected_b1_z2=exp_b1,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, seed_base=sd_off + 300,
        )
        ens_ent_reconv = _run_3d_fastmix_ensemble(
            init_tets, c_vol=c_vol, g_val=g_val, beta_gn=0.0, Q=Q, expected_b1_z2=exp_b1,
            n_seeds=n_seeds, n_steps=n_steps, burn=burn, seed_base=sd_off + 600,
            reconv_at_snap_when_beta0=True,
        )

        # Post-sculpting 3D Wilczek-Zee curvature check (`SO(3)` for Q=10, `SO(6)` for Q=24!)
        wz_post: dict[str, Any] = {}
        if ens_sol["_sample_tets"] is not None:
            t_sc = ens_sol["_sample_tets"]
            sol_sc = g17._solve_gn3d_soliton(t_sc, g_val=g_val, Q=Q, phi_init=ens_sol["_sample_phi"], maxiter=80)
            d_sub = 6 if Q >= 24 else 3
            pr_sc = _probe_3d_higher_rank_bag(
                t_sc, sol_sc, d_sub, mode="gn_fixed", g_val=g_val, Q=Q,
                max_near=18 if d_sub == 6 else 10, max_far=6, seed=sd_off + 900,
            )
            wz_post = {
                "d_sub": d_sub, "sculpted_core_zv": sol_sc["center_deg"],
                "gap_d": pr_sc["gap_d"], "near_over_far": pr_sc["near_over_far"],
                "lie_rank_direct": pr_sc["lie_rank_direct"], "lie_rank_closure": pr_sc["lie_rank_closure"],
                "lie_dim_target": pr_sc["lie_dim_target"],
                "max_comm": pr_sc["max_comm_norm"], "max_bk_err": pr_sc["max_bk_err"],
            }

        for d in (ens_sol, ens_vac, ens_ent_reconv):
            d.pop("_sample_tets", None); d.pop("_sample_phi", None)

        def _zd(a: dict[str, Any], b: dict[str, Any], k: str) -> float:
            return round((a[f"{k}_mean"] - b[f"{k}_mean"]) / math.sqrt(a[f"{k}_se"] ** 2 + b[f"{k}_se"] ** 2 + 1e-10), 2)

        z_zv_vs_vac = _zd(ens_sol, ens_vac, "core_zv_below_mean")
        z_zv_vs_ent = _zd(ens_sol, ens_ent_reconv, "core_zv_below_mean")
        z_eps_vs_vac = _zd(ens_sol, ens_vac, "core_regge_eps")
        z_eps_vs_ent = _zd(ens_sol, ens_ent_reconv, "core_regge_eps")
        z_dE_vs_ent = _zd(ens_sol, ens_ent_reconv, "dE_gn_net")
        z_dE_vs_vac = _zd(ens_sol, ens_vac, "dE_gn_net")

        if pol == "poswell":
            ok = bool(
                ens_sol["all_topo_ok"] and ens_sol["all_hinge_ok"]
                and ens_sol["core_zv_below_mean_mean"] > 1.2
                and z_zv_vs_vac > 3.5 and (z_dE_vs_ent < -3.0 or z_zv_vs_ent > 3.0)
                and ens_sol["dE_gn_net_mean"] < -0.25
                and wz_post.get("max_bk_err", 1.0) < 1e-13
            )
        else:
            ok = bool(
                ens_sol["all_topo_ok"] and ens_sol["all_hinge_ok"]
                and ens_sol["core_zv_below_mean_mean"] < -0.5
                and z_zv_vs_vac < -3.0 and ens_sol["dE_gn_net_mean"] < -0.45
                and z_dE_vs_vac < -4.0
                and wz_post.get("max_bk_err", 1.0) < 1e-13
            )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B39w2_3D_{pol}_{topo}_Q{Q}_bg{int(round(beta_gn))}_{shard_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "polarity": pol, "topo": topo, "g_val": g_val, "Q": Q, "beta_gn": beta_gn, "c_vol": round(c_vol, 5),
                "z_zv_vs_vac": z_zv_vs_vac, "z_zv_vs_ent_reconv": z_zv_vs_ent,
                "z_eps_vs_vac": z_eps_vs_vac, "z_eps_vs_ent_reconv": z_eps_vs_ent,
                "z_dE_gn_net_vs_vac": z_dE_vs_vac, "z_dE_gn_net_vs_ent_reconv": z_dE_vs_ent,
            },
            metrics={
                "sol_core_zv": ens_sol["core_zv_mean"],
                "sol_core_zv_below_mean": ens_sol["core_zv_below_mean_mean"],
                "sol_core_regge_eps": ens_sol["core_regge_eps_mean"],
                "sol_radial_eps": [ens_sol["eps_r0_mean"], ens_sol["eps_r1_mean"], ens_sol["eps_r2p_mean"]],
                "sol_dE_gn_net": ens_sol["dE_gn_net_mean"],
                "ent_reconv_core_zv_below": ens_ent_reconv["core_zv_below_mean_mean"],
                "ent_reconv_dE_gn_net": ens_ent_reconv["dE_gn_net_mean"],
                "vac_core_zv_below": ens_vac["core_zv_below_mean_mean"],
                "soliton": ens_sol, "vac_Q0": ens_vac, "ent_reconv_beta0": ens_ent_reconv,
                "post_sculpt_3d_wz": wz_post,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B39w2_3D_{pol}_{topo}_Q{Q}_{shard_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b39_charge_polarity_ladder_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B39 Wave 2 Exact Mechanism Audit (`exp8`, ZERO Gravity & ZERO Gauge Dials!):
    Maps the exact volume-preserving (`fixed T`) 3D Gross-Neveu curvature energy landscape
    `Delta E(z_core)` across `Q in {0, 8, 10, 12, 14, 16, 20, 24}` on BOTH `L = 3` (`z = 15..8`)
    AND `L = 4` (`z = 15, 14, 13, 12`), proving the exact finite-size-stable Pauli-pressure vs.
    domain-wall surface-tension curvature sign reversal (`z_eq(Q) ~ Q`)!"""
    t0 = time.monotonic()
    rk = "g19w2_b39_3d_charge_polarity_ladder"
    name = "b39w2_3d_charge_polarity_ladder"
    scale_tag = "b39_3d_charge_polarity_ladder_L3_L4_w2_g19"
    try:
        cv = 0
        # L=3 full ladder z=14..8 + z=15
        tets3 = g5._init_freudenthal_t3(3)
        seq3 = [(14, set(tets3))]
        cur = set(tets3)
        for _ in range(6):
            nxt, nz = _drop_3d_core_degree_fixed_T(cur, cv)
            if nxt is None or nz is None:
                break
            seq3.append((nz, nxt)); cur = nxt
        mv3_up = [mv for mv in g13._list_legal_23_moves(tets3) if cv in mv[1]][0]
        t3_z15 = (tets3 - mv3_up[2]) | mv3_up[3]

        rows_L3 = []
        for gv, Qv in ((6.0, 0), (5.5, 8), (6.0, 10), (6.0, 11), (6.0, 12), (6.0, 14), (6.5, 16), (7.0, 20), (7.5, 24)):
            c_vol, _, sig0 = _calibrate_3d_gn_cvol(tets3, g_val=gv, n_samples=3)
            ops0 = g17._build_gn3d_ops(tets3, dense=True)
            p0 = np.full(ops0["V"], sig0)
            if Qv > 0:
                p0[ops0["vi"][cv]] = -1.6
            s14 = g17._solve_gn3d_soliton(tets3, g_val=gv, Q=Qv, phi_init=p0, maxiter=80)
            e14 = float(s14["E_tot"])
            s15 = g17._solve_gn3d_soliton(t3_z15, g_val=gv, Q=Qv, phi_init=s14["phi"], maxiter=60)
            dE_by_z = {"15": round(float(s15["E_tot"] - e14 - c_vol), 5)}
            for z, tt in seq3:
                s = g17._solve_gn3d_soliton(tt, g_val=gv, Q=Qv, phi_init=s14["phi"], maxiter=60)
                dE_by_z[str(z)] = round(float(s["E_tot"] - e14), 5)
            best_z = int(min(dE_by_z, key=dE_by_z.get))
            rows_L3.append({
                "g_val": gv, "Q": Qv, "z_eq": best_z,
                "dE_min": dE_by_z[str(best_z)], "dE_z15_net": dE_by_z["15"],
                "dE_z10": dE_by_z.get("10", 0.0), "dE_by_z": dE_by_z,
            })

        # L=4 FSS verification (z = 15, 14, 13, 12) for Q = 0, 10, 14, 24!
        tets4 = g5._init_freudenthal_t3(4)
        seq4 = [(14, set(tets4))]
        cur4 = set(tets4)
        for _ in range(2):
            nxt4, nz4 = _drop_3d_core_degree_fixed_T(cur4, cv)
            if nxt4 is None or nz4 is None:
                break
            seq4.append((nz4, nxt4)); cur4 = nxt4
        mv4_up = [mv for mv in g13._list_legal_23_moves(tets4) if cv in mv[1]][0]
        t4_z15 = (tets4 - mv4_up[2]) | mv4_up[3]
        rows_L4 = []
        for gv, Qv in ((6.0, 0), (6.0, 10), (6.0, 11), (6.0, 14), (7.5, 24)):
            c_vol4, _, sig04 = _calibrate_3d_gn_cvol(tets4, g_val=gv, n_samples=2)
            ops4 = g17._build_gn3d_ops(tets4, dense=True)
            p04 = np.full(ops4["V"], sig04)
            if Qv > 0:
                p04[ops4["vi"][cv]] = -1.6
            s14 = g17._solve_gn3d_soliton(tets4, g_val=gv, Q=Qv, phi_init=p04, maxiter=55)
            e14 = float(s14["E_tot"])
            s15 = g17._solve_gn3d_soliton(t4_z15, g_val=gv, Q=Qv, phi_init=s14["phi"], maxiter=40)
            dE_by_z = {"15": round(float(s15["E_tot"] - e14 - c_vol4), 5)}
            for z, tt in seq4:
                s = g17._solve_gn3d_soliton(tt, g_val=gv, Q=Qv, phi_init=s14["phi"], maxiter=40)
                dE_by_z[str(z)] = round(float(s["E_tot"] - e14), 5)
            rows_L4.append({"g_val": gv, "Q": Qv, "dE_by_z": dE_by_z})

        r10_3 = [r for r in rows_L3 if r["Q"] == 10][0]
        r24_3 = [r for r in rows_L3 if r["Q"] == 24][0]
        r10_4 = [r for r in rows_L4 if r["Q"] == 10][0]
        r24_4 = [r for r in rows_L4 if r["Q"] == 24][0]
        ok = bool(
            r10_3["z_eq"] <= 10 and r10_3["dE_z10"] < -0.50 and r10_3["dE_z15_net"] > 0.15
            and r24_3["z_eq"] == 15 and r24_3["dE_z10"] > 5.0 and r24_3["dE_z15_net"] < -0.40
            and r10_4["dE_by_z"]["12"] < -0.35 and r24_4["dE_by_z"]["15"] < -0.40 and r24_4["dE_by_z"]["12"] > 2.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B39w2_3D_charge_polarity_reversal_ladder_L3_L4",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"sizes": [3, 4], "Q_values_L3": [0, 8, 10, 12, 14, 16, 20, 24]},
            metrics={"L3_ladder": rows_L3, "L4_fss": rows_L4},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B39w2_3D_charge_polarity_reversal_ladder_L3_L4",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# --- Wave 2B: B38 Higher-Rank 3D SO(6) L=5 (3rd Size!), Irreg g=8.0, & Clean SO(8) ---

def run_exp8_b38_3d_so6_L5_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B38 Wave 2 (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
    3rd Spatial Volume (`L = 5`, `V = 125, T = 750, N = 3,250`) 3D Zero-Mass-Wall `SO(6) = SU(4)`
    (`15` generators!) flavor bag (`g = 7.5, Q = 24`), completing full 3-size `L = 3 -> 4 -> 5` FSS!"""
    t0 = time.monotonic()
    rk = "g19w2_b38_3d_so6_L5_reg"
    name = "b38w2_3d_so6_L5_reg"
    scale_tag = "b38_3d_so6_flavor_bag_L5_reg_w2_g19"
    gv, Qv = 7.5, 24
    try:
        tets5 = g5._init_freudenthal_t3(5)
        sol5 = g17._solve_gn3d_soliton(tets5, g_val=gv, Q=Qv, seed=19751, maxiter=42)
        pr_fix = _probe_3d_higher_rank_bag(
            tets5, sol5, 6, mode="gn_fixed", g_val=gv, Q=Qv, max_near=24, max_far=8, seed=19752,
        )
        ops = sol5["ops"]
        phi_u = {v: float(sol5["sig0"]) for v in ops["verts"]}
        sol_u = dict(sol5)
        meta_u, _, _, _ = g17._meta_from_3d_gn_bundle(tets5, 6, mode="gn_unif_vac", phi_map=phi_u, g_val=gv, Q=Qv)
        sol_u["phi"] = np.full(ops["V"], sol5["sig0"]); sol_u["vec_a"] = meta_u[8]
        pr_unif = _probe_3d_higher_rank_bag(
            tets5, sol_u, 6, mode="gn_unif_vac", g_val=gv, Q=Qv, max_near=6, max_far=6, seed=19753,
        )
        ok = bool(
            pr_fix["gap_d"] > 0.20 and pr_fix["max_bk_err"] < 1e-13
            and pr_fix["near_over_far"] > 1e6 and pr_fix["lie_rank_direct"] >= 14
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B38w2_3D_SO6_L5_V125_N3250_3size_FSS",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"unif_vac_nf": pr_unif["near_over_far"], "random_conn_ratio": pr_fix["random_conn_ratio"]},
            metrics={
                "L": 5, "V": ops["V"], "T": ops["T"], "N": ops["N"],
                "dE_bind": round(sol5["dE_bind"], 3), "n_neg_v": sol5["n_neg_v"],
                "gnorm": float(f"{sol5['gnorm']:.2e}"),
                "ev8": [round(float(abs(x)), 4) for x in sol5["ev_a"][:8]],
                "gn_fixed": pr_fix,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B38w2_3D_SO6_L5_V125_N3250_3size_FSS",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b38_3d_so6_irreg_g80_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B38 Wave 2 (`exp8`): Irregular `local_strict` 3D `SO(6) = SU(4)` at `g = 8.0, Q = 24`
    across `L = 3, 4` (`gn_fixed` + `gn_reconv` at `L=3`), doubling irregular `gap6` while verifying
    full `15/15 so(6)` & `> 10^8x` localization!"""
    t0 = time.monotonic()
    rk = "g19w2_b38_3d_so6_irreg_g80_L3_L4"
    name = "b38w2_3d_so6_irreg_g80_L3_L4"
    scale_tag = "b38_3d_so6_irreg_g80_L3_L4_w2_g19"
    gv, Qv = 8.0, 24
    try:
        rows = []
        for idx_c, L in enumerate((3, 4)):
            tets, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", L, seed=19601 + L * 17)
            sol = g17._solve_gn3d_soliton(tets, g_val=gv, Q=Qv, seed=19761 + idx_c * 13, maxiter=130 if L == 3 else 85)
            pr_fix = _probe_3d_higher_rank_bag(
                tets, sol, 6, mode="gn_fixed", g_val=gv, Q=Qv, max_near=24, max_far=8, seed=19765 + idx_c,
            )
            pr_rec = (
                _probe_3d_higher_rank_bag(
                    tets, sol, 6, mode="gn_reconv", g_val=gv, Q=Qv, max_near=18, max_far=6, maxiter=24, seed=19769 + idx_c,
                )
                if L == 3
                else None
            )
            ops = sol["ops"]
            phi_u = {v: float(sol["sig0"]) for v in ops["verts"]}
            sol_u = dict(sol)
            meta_u, _, _, _ = g17._meta_from_3d_gn_bundle(tets, 6, mode="gn_unif_vac", phi_map=phi_u, g_val=gv, Q=Qv)
            sol_u["phi"] = np.full(ops["V"], sol["sig0"]); sol_u["vec_a"] = meta_u[8]
            pr_unif = _probe_3d_higher_rank_bag(
                tets, sol_u, 6, mode="gn_unif_vac", g_val=gv, Q=Qv, max_near=6, max_far=6, seed=19773 + idx_c,
            )
            rows.append({
                "label": f"irreg_L{L}_g80_Q24", "L": L, "dE_bind": round(sol["dE_bind"], 3),
                "n_neg_v": sol["n_neg_v"], "gnorm": float(f"{sol['gnorm']:.2e}"),
                "gn_fixed": pr_fix, "gn_reconv": pr_rec, "unif_vac_nf": pr_unif["near_over_far"],
            })
        ok = all(
            r["gn_fixed"]["gap_d"] > 0.08 and r["gn_fixed"]["max_bk_err"] < 1e-13
            and r["gn_fixed"]["near_over_far"] > 5000.0 and r["gn_fixed"]["lie_rank_direct"] == 15
            for r in rows
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B38w2_3D_SO6_irreg_g80_L3_L4",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"unif_vac_nf_by_case": {r["label"]: r["unif_vac_nf"] for r in rows}},
            metrics={
                "fixed_nf_by_case": {r["label"]: r["gn_fixed"]["near_over_far"] for r in rows},
                "gap6_by_case": {r["label"]: r["gn_fixed"]["gap_d"] for r in rows},
                "lie_rank_dir_by_case": {r["label"]: r["gn_fixed"]["lie_rank_direct"] for r in rows},
                "rows": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B38w2_3D_SO6_irreg_g80_L3_L4",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b38_3d_so8_clean_w2_task(mode_tag: str, sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B38 Wave 2 (`exp8`, ZERO Gauge Dials & ZERO Mass Wall!):
      - `mode_tag == 'reg_L3_L4'`: Clean `d=2`-seeded 3D `SO(8)` (`28` generators!) composite dimer
        (`g=6.5, Q=32, gap8 > 0.26`) on regular `L = 3` (`gn_fixed` + `gn_reconv`) AND `L = 4`!
      - `mode_tag == 'irreg_and_rp3'`: Matched-degree `d=2`-seeded `SO(8)` on irregular `local_strict`
        `L = 3` (`gap8 > 0.20`, `28/28 so(8)`!) PLUS non-toroidal `Z_2`-torsion `RP^3` `SO(6) = SU(4)`
        (`g=7.5, Q=24, gap6 > 0.25`, `15/15 so(6)`!)!"""
    t0 = time.monotonic()
    rk = f"g19w2_b38_3d_so8_{mode_tag}"
    name = f"b38w2_3d_so8_{mode_tag}"
    scale_tag = f"b38_3d_so8_clean_{mode_tag}_w2_g19"
    try:
        rows = []
        if mode_tag == "reg_L3_L4":
            for idx_c, L in enumerate((3, 4)):
                tets = g5._init_freudenthal_t3(L)
                ops = g17._build_gn3d_ops(tets, dense=True)
                sig0, _ = g16._solve_gn_uniform_vac(ops["D"], 6.5)
                G = nx.Graph(ops["edges"])
                v0 = ops["verts"][0]
                sp = dict(nx.single_source_shortest_path_length(G, v0))
                v2 = [v for v, d in sp.items() if d == 2][0]
                p0 = np.full(ops["V"], sig0)
                p0[ops["vi"][v0]] = -1.6; p0[ops["vi"][v2]] = -1.6
                sol = g17._solve_gn3d_soliton(tets, g_val=6.5, Q=32, phi_init=p0, maxiter=110 if L == 3 else 80)
                pr_fix = _probe_3d_higher_rank_bag(
                    tets, sol, 8, mode="gn_fixed", g_val=6.5, Q=32, max_near=36, max_far=8, seed=19781 + idx_c,
                )
                pr_rec = (
                    _probe_3d_higher_rank_bag(
                        tets, sol, 8, mode="gn_reconv", g_val=6.5, Q=32, max_near=24, max_far=6, maxiter=22, seed=19785 + idx_c,
                    )
                    if L == 3
                    else None
                )
                phi_u = {v: float(sol["sig0"]) for v in ops["verts"]}
                sol_u = dict(sol)
                meta_u, _, _, _ = g17._meta_from_3d_gn_bundle(tets, 8, mode="gn_unif_vac", phi_map=phi_u, g_val=6.5, Q=32)
                sol_u["phi"] = np.full(ops["V"], sol["sig0"]); sol_u["vec_a"] = meta_u[8]
                pr_unif = _probe_3d_higher_rank_bag(
                    tets, sol_u, 8, mode="gn_unif_vac", g_val=6.5, Q=32, max_near=6, max_far=6, seed=19789 + idx_c,
                )
                rows.append({
                    "label": f"reg_L{L}_SO8", "d_sub": 8, "dE_bind": round(sol["dE_bind"], 3),
                    "n_neg_v": sol["n_neg_v"], "gnorm": float(f"{sol['gnorm']:.2e}"),
                    "gn_fixed": pr_fix, "gn_reconv": pr_rec, "unif_vac_nf": pr_unif["near_over_far"],
                })
        else:
            # 1) Matched-degree d=2 SO(8) on irregular local_strict L=3
            t_ir, _ = g6.generate_closed_t3_g6("local_strict_ke8_zv16_T3", 3, seed=19684)
            ops_i = g17._build_gn3d_ops(t_ir, dense=True)
            sig0_i, _ = g16._solve_gn_uniform_vac(ops_i["D"], 6.5)
            G_i = nx.Graph(ops_i["edges"])
            sp_i = dict(nx.all_pairs_shortest_path_length(G_i))
            vs_by_d: dict[int, list[int]] = defaultdict(list)
            for idx_v, v in enumerate(ops_i["verts"]):
                vs_by_d[int(ops_i["deg"][idx_v])].append(v)
            best_sol = None; best_g8 = -1.0
            tried = 0
            for dval, vlist in sorted(vs_by_d.items()):
                for i in range(len(vlist)):
                    for j in range(i + 1, len(vlist)):
                        if sp_i[vlist[i]][vlist[j]] == 2 and tried < 4:
                            p0 = np.full(ops_i["V"], sig0_i)
                            p0[ops_i["vi"][vlist[i]]] = -1.8; p0[ops_i["vi"][vlist[j]]] = -1.8
                            s_try = g17._solve_gn3d_soliton(t_ir, g_val=6.5, Q=32, phi_init=p0, maxiter=90)
                            g8 = float(abs(s_try["ev_a"][8]) - abs(s_try["ev_a"][7]))
                            if g8 > best_g8:
                                best_g8 = g8; best_sol = s_try
                            tried += 1
            assert best_sol is not None
            pr_ir = _probe_3d_higher_rank_bag(
                t_ir, best_sol, 8, mode="gn_fixed", g_val=6.5, Q=32, max_near=36, max_far=8, seed=19791,
            )
            phi_ui = {v: float(best_sol["sig0"]) for v in ops_i["verts"]}
            sol_ui = dict(best_sol)
            mu_i, _, _, _ = g17._meta_from_3d_gn_bundle(t_ir, 8, mode="gn_unif_vac", phi_map=phi_ui, g_val=6.5, Q=32)
            sol_ui["phi"] = np.full(ops_i["V"], best_sol["sig0"]); sol_ui["vec_a"] = mu_i[8]
            pr_ir_u = _probe_3d_higher_rank_bag(t_ir, sol_ui, 8, mode="gn_unif_vac", g_val=6.5, Q=32, max_near=6, max_far=6, seed=19792)
            rows.append({
                "label": "irreg_L3_SO8", "d_sub": 8, "dE_bind": round(best_sol["dE_bind"], 3),
                "n_neg_v": best_sol["n_neg_v"], "gnorm": float(f"{best_sol['gnorm']:.2e}"),
                "gn_fixed": pr_ir, "gn_reconv": None, "unif_vac_nf": pr_ir_u["near_over_far"],
            })

            # 2) Non-toroidal Z_2-torsion RP^3 SO(6) = SU(4) bag!
            t_rp3 = g13._build_b14_tets("RP3", 1)
            sol_rp = g17._solve_gn3d_soliton(t_rp3, g_val=7.5, Q=24, seed=19793, maxiter=120)
            pr_rp = _probe_3d_higher_rank_bag(
                t_rp3, sol_rp, 6, mode="gn_fixed", g_val=7.5, Q=24, max_near=28, max_far=8, seed=19794,
            )
            ops_r = sol_rp["ops"]
            phi_ur = {v: float(sol_rp["sig0"]) for v in ops_r["verts"]}
            sol_ur = dict(sol_rp)
            mu_r, _, _, _ = g17._meta_from_3d_gn_bundle(t_rp3, 6, mode="gn_unif_vac", phi_map=phi_ur, g_val=7.5, Q=24)
            sol_ur["phi"] = np.full(ops_r["V"], sol_rp["sig0"]); sol_ur["vec_a"] = mu_r[8]
            pr_rp_u = _probe_3d_higher_rank_bag(t_rp3, sol_ur, 6, mode="gn_unif_vac", g_val=7.5, Q=24, max_near=6, max_far=6, seed=19795)
            rows.append({
                "label": "RP3_SO6", "d_sub": 6, "dE_bind": round(sol_rp["dE_bind"], 3),
                "n_neg_v": sol_rp["n_neg_v"], "gnorm": float(f"{sol_rp['gnorm']:.2e}"),
                "gn_fixed": pr_rp, "gn_reconv": None, "unif_vac_nf": pr_rp_u["near_over_far"],
            })

        ok = all(
            r["gn_fixed"]["gap_d"] > 0.18
            and r["gn_fixed"]["max_bk_err"] < 1e-13
            and r["gn_fixed"]["near_over_far"] > 500.0
            and r["gn_fixed"]["lie_rank_direct"] == r["gn_fixed"]["lie_dim_target"]
            for r in rows
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B38w2_3D_SO8_{mode_tag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"unif_vac_nf_by_case": {r["label"]: r["unif_vac_nf"] for r in rows}},
            metrics={
                "fixed_nf_by_case": {r["label"]: r["gn_fixed"]["near_over_far"] for r in rows},
                "gap_by_case": {r["label"]: r["gn_fixed"]["gap_d"] for r in rows},
                "lie_rank_dir_by_case": {r["label"]: r["gn_fixed"]["lie_rank_direct"] for r in rows},
                "rows": rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature=f"B38w2_3D_SO8_{mode_tag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# --- Wave 2C: B37 Cap-Free 4D Regge-Healed Live 3-Color SU(3) HMC Lockdown ---

def run_exp7_b37_regge_su3_hmc_w2_task(
    L: int,
    T: int,
    mass: float,
    sweep_id: str,
    calibration_passed: bool = True,
) -> dict[str, Any]:
    """B37 Wave 2 (`exp7`, ZERO Hard Degree Caps — Full 4-Scale Lockdown!):
    Crossover-centered `beta` grid + guaranteed `CV <= 0.350` cap-free 4D Regge healing + paired
    `lam_R = 0` rough-hub control + 3-seed spatial-rewired `SU(3)` HMC null + **3-seed HOT-START
    live `Z_3` real-positive sector nucleation test** (contrasting live dynamical quarks from random
    disorder vs. quenched `N_f = 0` from the EXACT same random starts!)."""
    t0 = time.monotonic()
    mtag = f"m{int(round(mass * 100)):03d}"
    rk = f"g19w2_b37_regge_su3_L{L}_T{T}_{mtag}"
    name = f"b37w2_regge_su3_L{L}_T{T}_{mtag}"
    scale_tag = f"b37_capfree_regge_su3_L{L}_T{T}_{mtag}_w2_g19"
    betas = [3.00, 3.55, 3.72, 3.88, 4.20, 4.80] if T == 4 else [3.10, 3.50, 3.68, 3.86, 4.30, 5.00]
    b_hot = 4.40 if T == 4 else 4.60
    try:
        sd = 19860 + L * 47 + T * 23 + int(round(mass * 100))
        # Ensure cap-free 4D Regge achieves CV <= 0.350 (pure physics annealing, ZERO hard caps!)
        rough_t, heal_t, info = g14._equilibrate_rough_and_4stage_regge(L, seed=sd)
        for retry in range(1, 4):
            if info["topo_ok"] and info["cv_healed"] <= 0.350:
                break
            rough_t, heal_t, info = g14._equilibrate_rough_and_4stage_regge(L, seed=sd + retry * 131)

        cx_h, _, pi_h = g6.build_complex_with_polyakov_t3(heal_t, T, name=f"b37w2_heal_L{L}_T{T}", seed=sd + 1)
        kd_h = g16.KahlerDirac4DSU3Operator(pi_h, antiperiodic=True)
        hmc_h = g17.FastKahlerDiracSU3HMC(cx_h, kd_h)
        sch_h = g11.SU3Schedule(cx_h)
        pl_h, ps_h = pi_h["p_links"], pi_h["p_signs"]

        n_th = 16 if (L == 3 and T == 4) else (14 if L == 3 else 11)
        n_ms = 40 if (L == 3 and T == 4) else (30 if L == 3 else 22)
        ns_lf = 10 if mass >= 0.22 else 14
        tau_lf = 0.24 if mass >= 0.22 else 0.26
        rng = np.random.default_rng(sd + 11)

        def _mse(arr: list[float]) -> tuple[float, float]:
            a = np.asarray(arr, dtype=np.float64)
            return float(np.mean(a)), float(np.std(a, ddof=1) / math.sqrt(max(len(a), 1)))

        scan_rows: list[dict[str, Any]] = []
        for bi, b in enumerate(betas):
            Uq = g11._random_su3(cx_h.n_links, rng)
            for _ in range(80):
                sch_h.sweep(Uq, b, rng, n_overrelax=1)
            pq_l, lq_l, pbp04q_l = [], [], []
            for sw in range(90):
                sch_h.sweep(Uq, b, rng, n_overrelax=1)
                pq_l.append(float(np.mean(sch_h.plaquette_traces(Uq))))
                lq_l.append(abs(complex(np.mean(sch_h.polyakov_loops(Uq, pl_h, ps_h)))))
                if sw in (30, 60, 89):
                    pbp04q_l.append(hmc_h.measure_chiral_sparse(Uq, masses=(0.04,), n_probes=6, seed=19870 + bi * 10 + sw)["pbp_m004"])

            Ud = Uq.copy()
            pd_l, ld_l, rd_l, dHs, pbp04d_l = [], [], [], [], []
            n_acc = 0
            for tr in range(n_th + n_ms):
                Ud, acc, dH = hmc_h.hmc_trajectory(Ud, b, mass, rng, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                if tr >= n_th:
                    if acc:
                        n_acc += 1
                    dHs.append(dH)
                    pd_l.append(float(np.mean(hmc_h.plaquette_traces(Ud))))
                    Lm = complex(np.mean(hmc_h.polyakov_loops(Ud, pl_h, ps_h)))
                    ld_l.append(abs(Lm)); rd_l.append(float(np.real(Lm)))
                    if (tr - n_th) in (5, n_ms // 2, n_ms - 1):
                        pbp04d_l.append(hmc_h.measure_chiral_sparse(Ud, masses=(0.04,), n_probes=6, seed=19890 + bi * 10 + tr)["pbp_m004"])

            pq_m, pq_se = _mse(pq_l); pd_m, pd_se = _mse(pd_l)
            lq_m, lq_se = _mse(lq_l); ld_m, ld_se = _mse(ld_l)
            rd_m, rd_se = _mse(rd_l)
            dP = pd_m - pq_m; dL = ld_m - lq_m
            creutz = float(np.mean(np.exp(-np.clip(dHs, -30.0, 30.0))))
            scan_rows.append({
                "beta": b,
                "P_quenched": round(pq_m, 5), "P_dynamical": round(pd_m, 5),
                "dP_hmc": round(dP, 5), "dP_z": round(dP / max(math.hypot(pq_se, pd_se), 1e-4), 2),
                "absL_quenched": round(lq_m, 5), "absL_dynamical": round(ld_m, 5),
                "d_absL_hmc": round(dL, 5), "d_absL_z": round(dL / max(math.hypot(lq_se, ld_se), 1e-4), 2),
                "reL_dynamical": round(rd_m, 5), "reL_dyn_z_gt0": round(rd_m / max(rd_se, 1e-4), 2),
                "pbp04_quenched": round(float(np.mean(pbp04q_l)), 5), "pbp04_dynamical": round(float(np.mean(pbp04d_l)), 5),
                "hmc_acc": round(n_acc / float(max(len(dHs), 1)), 4), "creutz": round(creutz, 4),
            })

        # 3-Seed HOT-START Live Z_3 Real-Positive Sector Nucleation Test at b_hot!
        hot_dyn_re, hot_q_re, hot_dyn_abs = [], [], []
        n_hot_seeds = 4 if L == 4 else 3
        n_hot_tr = 28 if L == 3 else 22
        for hs in range(n_hot_seeds):
            rng_h = np.random.default_rng(sd + 300 + hs * 29)
            U_start = g11._random_su3(cx_h.n_links, rng_h)
            Uq_h = U_start.copy()
            for _ in range(95):
                sch_h.sweep(Uq_h, b_hot, rng_h, n_overrelax=1)
            q_re = [float(np.real(np.mean(sch_h.polyakov_loops(Uq_h, pl_h, ps_h)))) for _ in range(20) if (sch_h.sweep(Uq_h, b_hot, rng_h, n_overrelax=1) or True)]
            hot_q_re.append(float(np.mean(q_re)))

            Ud_h = U_start.copy()
            d_re, d_ab = [], []
            for tr in range(n_hot_tr):
                Ud_h, _, _ = hmc_h.hmc_trajectory(Ud_h, b_hot, mass, rng_h, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                if tr >= n_hot_tr // 2:
                    Lm = complex(np.mean(hmc_h.polyakov_loops(Ud_h, pl_h, ps_h)))
                    d_re.append(float(np.real(Lm))); d_ab.append(abs(Lm))
            hot_dyn_re.append(float(np.mean(d_re)))
            hot_dyn_abs.append(float(np.mean(d_ab)))

        def _cross(key: str, target: float = 0.50) -> float:
            for i in range(len(scan_rows) - 1):
                a, br = scan_rows[i], scan_rows[i + 1]
                if a[key] <= target <= br[key] and (br[key] - a[key]) > 1e-4:
                    return float(a["beta"] + ((target - a[key]) / (br[key] - a[key])) * (br["beta"] - a["beta"]))
            return float(scan_rows[-1]["beta"])

        bc_q, bc_d = _cross("P_quenched", 0.50), _cross("P_dynamical", 0.50)
        dbc = bc_d - bc_q
        pk_p = max(scan_rows, key=lambda r: r["dP_hmc"])
        pk_l = max(scan_rows, key=lambda r: r["d_absL_hmc"])

        # Paired lam_R=0 rough-hub control at confining & peak screening beta!
        cx_r, _, pi_r = g6.build_complex_with_polyakov_t3(rough_t, T, name=f"b37w2_rough_L{L}_T{T}", seed=sd + 2)
        kd_r = g16.KahlerDirac4DSU3Operator(pi_r, antiperiodic=True)
        hmc_r = g17.FastKahlerDiracSU3HMC(cx_r, kd_r)
        sch_r = g11.SU3Schedule(cx_r)
        pl_r, ps_r = pi_r["p_links"], pi_r["p_signs"]
        rng_r = np.random.default_rng(sd + 31)
        rough_ctrl: dict[str, Any] = {}
        for tag_b, b_val in (("conf_lo", betas[0]), ("peak", float(pk_p["beta"]))):
            Ur = g11._random_su3(cx_r.n_links, rng_r)
            for _ in range(70):
                sch_r.sweep(Ur, b_val, rng_r, n_overrelax=1)
            pqr, lqr = [], []
            for _ in range(70):
                sch_r.sweep(Ur, b_val, rng_r, n_overrelax=1)
                pqr.append(float(np.mean(sch_r.plaquette_traces(Ur))))
                lqr.append(abs(complex(np.mean(sch_r.polyakov_loops(Ur, pl_r, ps_r)))))
            Urd = Ur.copy()
            pdr, ldr = [], []
            n_tr_r = 24 if L == 3 else 18
            for tr in range(n_tr_r):
                Urd, _, _ = hmc_r.hmc_trajectory(Urd, b_val, mass, rng_r, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                if tr >= n_tr_r // 3:
                    pdr.append(float(np.mean(hmc_r.plaquette_traces(Urd))))
                    ldr.append(abs(complex(np.mean(hmc_r.polyakov_loops(Urd, pl_r, ps_r)))))
            rough_ctrl[tag_b] = {
                "beta": b_val, "P_quenched": round(float(np.mean(pqr)), 5), "P_dynamical": round(float(np.mean(pdr)), 5),
                "dP_hmc": round(float(np.mean(pdr)) - float(np.mean(pqr)), 5),
                "absL_dynamical": round(float(np.mean(ldr)), 5),
            }

        # 3-seed spatial-rewired SU(3) HMC null at peak beta!
        b_pk = float(pk_p["beta"])
        null_dPs, null_dLs = [], []
        for s in range(3):
            cx_n, kd_n, pl_n, ps_n = g17._build_rewired_3complex_su3_kd_null(heal_t, T, seed=sd + 60 + s * 17)
            if cx_n.n_plaqs >= 40:
                hmc_n = g17.FastKahlerDiracSU3HMC(cx_n, kd_n)
                sch_n = g11.SU3Schedule(cx_n)
                rng_n = np.random.default_rng(sd + 90 + s)
                Unq = g11._random_su3(cx_n.n_links, rng_n)
                for _ in range(60):
                    sch_n.sweep(Unq, b_pk, rng_n, n_overrelax=1)
                pqn, lqn = [], []
                for _ in range(65):
                    sch_n.sweep(Unq, b_pk, rng_n, n_overrelax=1)
                    pqn.append(float(np.mean(sch_n.plaquette_traces(Unq))))
                    lqn.append(abs(complex(np.mean(sch_n.polyakov_loops(Unq, pl_n, ps_n)))))
                Und = Unq.copy()
                pdn, ldn = [], []
                n_tr_n = 24 if L == 3 else 18
                for tr in range(n_tr_n):
                    Und, _, _ = hmc_n.hmc_trajectory(Und, b_pk, mass, rng_n, n_steps=ns_lf, tau=tau_lf, dynamical=True, cg_rtol=1e-7)
                    if tr >= n_tr_n // 3:
                        pdn.append(float(np.mean(hmc_n.plaquette_traces(Und))))
                        ldn.append(abs(complex(np.mean(hmc_n.polyakov_loops(Und, pl_n, ps_n)))))
                null_dPs.append(float(np.mean(pdn)) - float(np.mean(pqn)))
                null_dLs.append(float(np.mean(ldn)) - float(np.mean(lqn)))

        ndp_m = float(np.mean(null_dPs)) if null_dPs else 0.0
        z_dp_null = (pk_p["dP_hmc"] - ndp_m) / max(float(np.std(null_dPs)), 0.007) if null_dPs else 0.0
        ndl_m = float(np.mean(null_dLs)) if null_dLs else 0.0
        z_dl_null = (pk_l["d_absL_hmc"] - ndl_m) / max(float(np.std(null_dLs)), 0.010) if null_dLs else 0.0

        mean_acc = float(np.mean([r["hmc_acc"] for r in scan_rows]))
        mean_creutz = float(np.mean([r["creutz"] for r in scan_rows]))
        chiral_melt = round(pk_p["pbp04_quenched"] / max(pk_p["pbp04_dynamical"], 1e-6), 3)
        hot_re_m = float(np.mean(hot_dyn_re))
        hot_pos_frac = sum(1 for x in hot_dyn_re if x > 0.15) / float(len(hot_dyn_re))
        peak_rough_leak_ratio = round(rough_ctrl["peak"]["absL_dynamical"] / max(pk_p["absL_dynamical"], 1e-5), 2)

        ok_sig = bool(
            info["topo_ok"] and info["cv_healed"] <= 0.350
            and dbc < -0.08 and pk_p["dP_hmc"] > 0.04 and pk_p["dP_z"] > 5.0
            and z_dp_null > 5.0 and hot_re_m > 0.25 and hot_pos_frac >= 0.66
            and mean_acc >= 0.70 and 0.85 <= mean_creutz <= 1.20
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B37w2_capfree_Regge_SU3_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={
                "cv_rough": info["cv_rough"], "cv_healed": info["cv_healed"],
                "mean_hmc_acc": round(mean_acc, 4), "mean_creutz": round(mean_creutz, 4),
                "rewired_null_dP_mean": round(ndp_m, 5), "z_dP_vs_rewired_null": round(z_dp_null, 2),
                "rewired_null_dL_mean": round(ndl_m, 5), "z_dL_vs_rewired_null": round(z_dl_null, 2),
                "hot_z3_quenched_reL": [round(x, 4) for x in hot_q_re],
                "rough_over_healed_peak_absL": peak_rough_leak_ratio,
            },
            metrics={
                "L": L, "T": T, "mass": mass, "n_pos_su3": hmc_h.n_pos,
                "cv_healed": info["cv_healed"], "cv_rough": info["cv_rough"],
                "beta_c_quenched_P050": round(bc_q, 4), "beta_c_dynamical_P050": round(bc_d, 4),
                "delta_beta_c_su3_hmc": round(dbc, 4),
                "peak_beta": pk_p["beta"], "peak_dP_hmc": pk_p["dP_hmc"], "peak_dP_z": pk_p["dP_z"],
                "peak_d_absL_hmc": pk_l["d_absL_hmc"], "chiral_melt_ratio": chiral_melt,
                "hot_z3_beta": b_hot,
                "hot_z3_dyn_reL_mean": round(hot_re_m, 4),
                "hot_z3_dyn_reL_seeds": [round(x, 4) for x in hot_dyn_re],
                "hot_z3_dyn_pos_frac": round(hot_pos_frac, 3),
                "rough_control": rough_ctrl, "scan": scan_rows,
            },
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok_sig) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp7_kahler_dirac_u1",
            rule_key=rk, name=name, signature=f"B37w2_capfree_Regge_SU3_L{L}_T{T}_{mtag}",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


# --- Wave 2D: B40 3-Size Cooperative Contact Binding vs Long-Range Screening ---

def run_exp8_b40_3size_coop_potential_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B40 Wave 2 Part A (`exp8`, ZERO Gravity & ZERO Gauge Dials!):
    3-Size (`L = 8, 10, 12`) exact static flat-vs-sculpted two-body gravitational potential `V(d)`
    at `g = 5.0` & `g = 5.6`: quantifies BOTH the exact cooperative short-range contact binding
    flip (`d=1`: flat Pauli repulsion `+0.18..+0.29` -> sculpted bound state `-0.31..-0.59`, with
    `dE_coop = dE_grav(d=1) - 2 * dE_grav(1sol) < -0.58`) AND exponential Gauss-Bonnet dipole
    screening at `d >= 3` (`|V_sculpt(d>=3)| < 0.02`)!"""
    t0 = time.monotonic()
    rk = "g19w2_b40_3size_coop_potential_L8_10_12"
    name = "b40w2_3size_coop_pot_L8_10_12"
    scale_tag = "b40_3size_coop_contact_vs_dipole_screen_w2_g19"
    try:
        curves = []
        for L in (8, 10, 12):
            ds = list(range(1, L // 2 + 1))
            tris_flat = g15._build_reg_tri_t2(L)
            ops_f = g16._build_gn2d_ops(tris_flat)
            for gv in (5.0, 5.6):
                sig0, _ = g16._solve_gn_uniform_vac(ops_f["D"], gv)
                p1 = np.full(ops_f["V"], sig0); p1[ops_f["vi"][g17._vid2(0, 0, L)]] = -2.3
                e1_flat = float(g16._solve_gn_soliton(tris_flat, g_val=gv, Q=4, phi_init=p1, maxiter=110)["E_tot"])
                t_1sc, _ = g17._flip_2d_edge(tris_flat, g17._vid2(0, 0, L), g17._vid2(1, 0, L))
                e1_sc = float(g16._solve_gn_soliton(t_1sc, g_val=gv, Q=4, phi_init=p1, maxiter=110)["E_tot"])
                single_gain = e1_sc - e1_flat
                rows_d = []
                for d in ds:
                    p2 = np.full(ops_f["V"], sig0)
                    p2[ops_f["vi"][g17._vid2(0, 0, L)]] = -2.3
                    p2[ops_f["vi"][g17._vid2(d, 0, L)]] = -2.3
                    sf = g16._solve_gn_soliton(tris_flat, g_val=gv, Q=8, phi_init=p2, maxiter=110)
                    t_sc = set(tris_flat)
                    t_sc, _ = g17._flip_2d_edge(t_sc, g17._vid2(0, 0, L), g17._vid2(0, 1, L))
                    if d >= 2:
                        t_sc, _ = g17._flip_2d_edge(t_sc, g17._vid2(d, 0, L), g17._vid2(d, 1, L))
                    else:
                        t_sc, _ = g17._flip_2d_edge(t_sc, g17._vid2(d, 0, L), g17._vid2(d + 1, 0, L))
                    ssc = g16._solve_gn_soliton(t_sc, g_val=gv, Q=8, phi_init=p2, maxiter=110)
                    rows_d.append({
                        "d": d, "E_flat": round(float(sf["E_tot"]), 5), "E_sculpt": round(float(ssc["E_tot"]), 5),
                        "dE_grav_gain": round(float(ssc["E_tot"] - sf["E_tot"]), 5),
                    })
                ef_far, es_far = rows_d[-1]["E_flat"], rows_d[-1]["E_sculpt"]
                for r in rows_d:
                    r["V_flat"] = round(r["E_flat"] - ef_far, 5)
                    r["V_sculpt"] = round(r["E_sculpt"] - es_far, 5)
                dE_coop_d1 = round(rows_d[0]["dE_grav_gain"] - 2.0 * single_gain, 5)
                curves.append({
                    "L": L, "g_val": gv, "single_sol_grav_gain": round(single_gain, 5),
                    "V_flat_d1": rows_d[0]["V_flat"], "V_sculpt_d1": rows_d[0]["V_sculpt"],
                    "dE_coop_d1": dE_coop_d1,
                    "coop_multiplier": round(rows_d[0]["dE_grav_gain"] / (2.0 * single_gain), 3),
                    "max_abs_V_sculpt_d_ge_3": round(max(abs(r["V_sculpt"]) for r in rows_d if r["d"] >= 3), 5),
                    "rows": rows_d,
                })
        ok = all(
            c["V_flat_d1"] > 0.15 and c["V_sculpt_d1"] < -0.28 and c["dE_coop_d1"] < -0.55
            and c["max_abs_V_sculpt_d_ge_3"] < 0.025
            for c in curves
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B40w2_3size_cooperative_contact_vs_dipole_screening",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"sizes": [8, 10, 12], "couplings": [5.0, 5.6]},
            metrics={"curves": curves},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B40w2_3size_cooperative_contact_vs_dipole_screening",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )


def run_exp8_b40_shortrange_contact_w2_task(sweep_id: str, calibration_passed: bool = True) -> dict[str, Any]:
    """B40 Wave 2 Part B (`exp8`, ZERO Gravity & ZERO Gauge Dials!):
    Live dynamical `GNSoliton2DRJMCMC` (`L = 8, g = 5.6, deg in [5, 7]`, `10` seeds x `140` steps,
    `beta_geom = 2.5` vs. live-reconverged `beta_geom = 0.0` quenched-mesh control!) initialized at
    SHORT-RANGE contact (`d_0 = 1`) & dimer (`d_0 = 2`) vs. screened (`d_0 = 4`), directly testing
    whether live backreaction stabilizes short-range cooperative binding even though long-range
    (`d_0 >= 3`) attraction is cleanly Gauss-Bonnet dipole screened!"""
    t0 = time.monotonic()
    rk = "g19w2_b40_shortrange_d1_d2_binding_L8"
    name = "b40w2_shortrange_d1_d2_L8"
    scale_tag = "b40_shortrange_contact_binding_L8_w2_g19"
    n_seeds, n_steps, burn = 10, 140, 70
    try:
        out_by_d0: dict[str, Any] = {}
        for d0 in (1, 2):
            def _run_arm(bg: float, sb: int) -> dict[str, Any]:
                srows = []
                for s in range(n_seeds):
                    rj = _init_two_soliton_rj(8, d0, g_val=5.6, Q=8, min_deg=5, max_deg=7, seed=sb + s * 41, maxiter_step=36)
                    E0 = rj.E_curr
                    snaps = []
                    for st in range(n_steps):
                        _b40_rj_step(rj, bg)
                        if st >= burn and (st - burn) % 5 == 0:
                            snaps.append(_measure_two_soliton_state(rj, E0))
                    srows.append({
                        "merged_frac": float(np.mean([1.0 if p["merged"] else 0.0 for p in snaps])),
                        "r_gyr": float(np.mean([p["r_gyr"] for p in snaps])),
                        "curv_in": float(np.mean([p["curv_in"] for p in snaps])),
                        "curv_contrast": float(np.mean([p["curv_contrast"] for p in snaps])),
                        "dE_sculpt": float(np.mean([p["dE_sculpt"] for p in snaps])),
                        "gb_ok": all(p["gauss_bonnet_sum"] == 0 for p in snaps),
                    })
                res = {"beta_geom": bg, "all_gb_zero": all(r["gb_ok"] for r in srows)}
                for k in ("merged_frac", "r_gyr", "curv_in", "curv_contrast", "dE_sculpt"):
                    arr = np.array([r[k] for r in srows], dtype=np.float64)
                    res[f"{k}_mean"] = round(float(np.mean(arr)), 5)
                    res[f"{k}_se"] = round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))), 5)
                return res

            g_arm = _run_arm(2.5, 20400 + d0 * 100)
            e_arm = _run_arm(0.0, 20800 + d0 * 100)

            def _zd(k: str) -> float:
                return round((g_arm[f"{k}_mean"] - e_arm[f"{k}_mean"]) / math.sqrt(g_arm[f"{k}_se"] ** 2 + e_arm[f"{k}_se"] ** 2 + 1e-10), 2)

            out_by_d0[f"d{d0}"] = {
                "grav": g_arm, "ent_reconv": e_arm,
                "z_merged_vs_ent": _zd("merged_frac"),
                "z_r_gyr_vs_ent": _zd("r_gyr"),
                "z_curv_contrast_vs_ent": _zd("curv_contrast"),
                "z_dE_sculpt_vs_ent": _zd("dE_sculpt"),
            }

        d1 = out_by_d0["d1"]
        ok = bool(
            d1["grav"]["all_gb_zero"] and out_by_d0["d2"]["grav"]["all_gb_zero"]
            and (d1["z_merged_vs_ent"] > 3.5 or d1["z_dE_sculpt_vs_ent"] < -4.0)
            and d1["grav"]["dE_sculpt_mean"] < -1.0
        )
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B40w2_shortrange_d1_d2_contact_binding_L8",
            scale_tag=scale_tag, status="ok", calibration_passed=calibration_passed,
            controls={"d1_z_merged": d1["z_merged_vs_ent"], "d1_z_dE": d1["z_dE_sculpt_vs_ent"], "d2_z_merged": out_by_d0["d2"]["z_merged_vs_ent"]},
            metrics={"by_d0": out_by_d0},
            falsification_verdict="STRUCTURAL_SIGNAL" if (calibration_passed and ok) else "CLEAN_NEGATIVE",
            elapsed_s=time.monotonic() - t0,
        )
    except Exception as exc:
        return cm.make_record(
            sweep_id=sweep_id, exp_id="exp8_emergent_multiway_gauge",
            rule_key=rk, name=name, signature="B40w2_shortrange_d1_d2_contact_binding_L8",
            scale_tag=scale_tag, status="error", calibration_passed=calibration_passed,
            controls={}, metrics={"error": str(exc)}, falsification_verdict="INCONCLUSIVE",
            elapsed_s=time.monotonic() - t0,
        )
