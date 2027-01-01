import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Data.Fintype.Option
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.Group
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Universal Gauss–Bonnet Pachner Conservation, Symmetric Common-Refinement Polar-Factor Gauge Covariance, and Non-Abelian Lattice Stokes Factorization (`B41`)

> **STATUS: PROVED** — All universal combinatorial, orthogonal polar-factor, Yang–Mills plaquette,
> and non-Abelian lattice Stokes theorems below are proved with zero `sorry`, zero `native_decide`,
> and strictly standard Lean axioms (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Universal 2D `2 ↔ 2` Pachner-Flip Gauss–Bonnet Curvature Conservation (`B36` / `B40`) &
   3D `2 ↔ 3` Incidence Conservation (`B39`)**:
   - On any finite vertex set `V` with integer degree function `deg : V → ℤ`, a `2 ↔ 2` edge flip
     across a distinct flip diamond `(u, v; w₁, w₂)` decrements `deg u, deg v` by `1` and
     increments `deg w₁, deg w₂` by `1`, preserving `∑ x, deg x` (`flipDeg_sum_eq`),
     preserving the discrete Gauss–Bonnet curvature deficit sum `∑ x, (6 - deg x)`
     (`flipDeg_gaussBonnet_invariant`), acting as an exact involution (`flipDeg_involutive`), and
     conserving curvature locally across the 4-vertex dipole diamond (`flipDeg_dipole_conservation`).
   - Starting from a flat 2D triangulation (`∀ x, deg x = 6`, e.g. a flat `T²` torus), any finite
     sequence `fs : List (FlipMove V)` of valid `2 ↔ 2` flips preserves total curvature deficit `0`
     (`applyFlips_flat_torus_zero`), forcing any positive curvature sculpted in a soliton core
     `Core` to expel exact equal-and-opposite negative curvature into the surrounding Einstein
     dipole halo `Coreᶜ` (`applyFlips_flat_torus_dipole_halo`).
   - For a 3D `2 → 3` Pachner move on a triangular bipyramid (`ΔE = +1`, `ΔT = +1`, `-1` on the 3
     equatorial shared-triangle edges whose incidence drops from 2 tets to 1, `+1` on the 6 outer
     apex-to-equator side edges whose incidence rises from 1 tet to 2, and `+3` on the newly
     created interior apex-to-apex hinge `none` shared by all 3 new tetrahedra), we prove
     `Δ(∑ k_e) = -3 + 6 + 3 = +6 = 6 ΔT` (`pachner23_hinge_sum_delta`,
     `pachner23_hinge_sum_invariant`) and `Δ(∑ z_v) = +2 = 2 ΔE` (`pachner23_vertex_deg_sum_delta`,
     `pachner23_vertex_deg_sum_invariant`), together with the inverse `3 → 2` move
     (`pachner32_hinge_sum_invariant`).

2. **Universal Symmetric Common-Refinement Overlap, Orthogonal Polar-Factor `O(k)` Basis-Gauge
   Covariance, Exact Backtrack Cancellation & Emergent Yang–Mills Plaquette Invariance
   (`B20` / `B23` / `B25` / `B28` / `B31` / `B34` / `B36`)**:
   - Over an arbitrary commutative ring `R`, `refinementOverlap P₁ P₂ Ψ₁ Ψ₂ := Ψ₁ᵀ * (P₁ᵀ * P₂) * Ψ₂`
     satisfies exact transpose symmetry (`refinementOverlap_transpose`) and exact right-basis
     covariance (`refinementOverlap_gauge_covariant`).
   - Over `ℝ`, a strict orthogonal polar factor `IsStrictPolarFactor M U` (`IsOrthogonal U` and
     `(Uᵀ * M).PosDef`) satisfies:
     - exact transpose / backtrack duality (`isStrictPolarFactor_transpose`),
     - exact `O(k)` basis-gauge covariance (`isStrictPolarFactor_gauge_covariant`),
     - exact uniqueness (`isStrictPolarFactor_unique`, proved via an eigenbasis uniqueness theorem
       `posDef_eq_of_sq_eq` for positive-definite square roots),
     - exact Wilczek–Zee backtrack cancellation (`isStrictPolarFactor_backtrack_eq_one`,
       `refinementOverlap_polar_backtrack_cancel`) and basis-gauge uniqueness
       (`refinementOverlap_polar_gauge_covariant`).
   - Under local orthogonal basis-gauge transformations around a 4-link plaquette, the holonomy
     conjugates at the basepoint (`plaquette_gauge_conjugation`), leaving the Wilson / Yang–Mills
     plaquette energy `Matrix.trace (1 - W)` (`plaquette_ym_energy_gauge_invariant`) and
     determinant `W.det` (`plaquette_det_gauge_invariant`) strictly invariant.

3. **Universal Non-Abelian `2 × 2` Wilson-Loop Stokes Factorization (`B25` / `B33` / `B34`)**:
   - For ANY group `G` (`[Group G]`) and arbitrary link variables on a `2 × 2` grid `Grid2x2 G`,
     we prove exact horizontal `2 × 1` stitching (`nonabelian_stokes_2x1`), vertical `1 × 2`
     stitching (`nonabelian_stokes_1x2`), macroscopic `2 × 2` Stokes factorization into lassoed
     conjugates rooted at `(0, 0)` (`nonabelian_stokes_2x2` and `nonabelian_stokes_2x2_short_lassos`),
     exact flatness propagation (`nonabelian_stokes_2x2_flat`), and the Abelian specialization
     (`nonabelian_stokes_2x2_abelian`).
-/

namespace WolframGauge
namespace GaussBonnetAndRefinement

open Matrix

/-! ## 1. Universal 2D `2 ↔ 2` Pachner-Flip Gauss–Bonnet Conservation & 3D `2 ↔ 3` Incidence Conservation -/

section PachnerConservation

variable {V E : Type*}

/-- Vertex degree update for a 2D `2 ↔ 2` Pachner edge flip collapsing edge `(u, v)` and inserting
edge `(w₁, w₂)`: decrements `u` and `v` by `1`, increments `w₁` and `w₂` by `1`, and leaves all
other vertices fixed. -/
def flipDeg [DecidableEq V] (deg : V → ℤ) (u v w₁ w₂ : V) (x : V) : ℤ :=
  deg x
    - (if x = u then 1 else 0)
    - (if x = v then 1 else 0)
    + (if x = w₁ then 1 else 0)
    + (if x = w₂ then 1 else 0)

/-- Discrete 2D Gauss–Bonnet curvature deficit `κ(x) = 6 - deg(x)` (proportional to the Regge
deficit angle `(π/3) (6 - deg(x))` on an equilateral triangulation). -/
def curvDeficit (deg : V → ℤ) (x : V) : ℤ :=
  6 - deg x

/-- A valid 2D `2 ↔ 2` flip diamond consists of four pairwise distinct vertices `u, v, w₁, w₂`. -/
structure FlipMove (V : Type*) where
  u : V
  v : V
  w₁ : V
  w₂ : V
  huv : u ≠ v
  huw₁ : u ≠ w₁
  huw₂ : u ≠ w₂
  hvw₁ : v ≠ w₁
  hvw₂ : v ≠ w₂
  hw₁w₂ : w₁ ≠ w₂

/-- Pointwise evaluation of `flipDeg` on the four vertices of a distinct flip diamond and outside. -/
theorem flipDeg_apply_u [DecidableEq V] (deg : V → ℤ) (f : FlipMove V) :
    flipDeg deg f.u f.v f.w₁ f.w₂ f.u = deg f.u - 1 := by
  simp [flipDeg, f.huv, f.huw₁, f.huw₂]

theorem flipDeg_apply_v [DecidableEq V] (deg : V → ℤ) (f : FlipMove V) :
    flipDeg deg f.u f.v f.w₁ f.w₂ f.v = deg f.v - 1 := by
  simp [flipDeg, f.huv.symm, f.hvw₁, f.hvw₂]

theorem flipDeg_apply_w₁ [DecidableEq V] (deg : V → ℤ) (f : FlipMove V) :
    flipDeg deg f.u f.v f.w₁ f.w₂ f.w₁ = deg f.w₁ + 1 := by
  simp [flipDeg, f.huw₁.symm, f.hvw₁.symm, f.hw₁w₂]

theorem flipDeg_apply_w₂ [DecidableEq V] (deg : V → ℤ) (f : FlipMove V) :
    flipDeg deg f.u f.v f.w₁ f.w₂ f.w₂ = deg f.w₂ + 1 := by
  simp [flipDeg, f.huw₂.symm, f.hvw₂.symm, f.hw₁w₂.symm]

theorem flipDeg_apply_other [DecidableEq V] (deg : V → ℤ) (u v w₁ w₂ x : V)
    (hu : x ≠ u) (hv : x ≠ v) (hw₁ : x ≠ w₁) (hw₂ : x ≠ w₂) :
    flipDeg deg u v w₁ w₂ x = deg x := by
  simp [flipDeg, hu, hv, hw₁, hw₂]

/-- Universal degree-sum conservation under any 2D `2 ↔ 2` Pachner flip:
`∑ x, flipDeg deg u v w₁ w₂ x = ∑ x, deg x`. -/
theorem flipDeg_sum_eq [Fintype V] [DecidableEq V] (deg : V → ℤ) (u v w₁ w₂ : V) :
    ∑ x, flipDeg deg u v w₁ w₂ x = ∑ x, deg x := by
  simp only [flipDeg, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_ite_eq',
    Finset.mem_univ, ite_true]
  ring

/-- Universal 2D Gauss–Bonnet curvature conservation under any `2 ↔ 2` Pachner flip:
`∑ x, curvDeficit (flipDeg deg u v w₁ w₂) x = ∑ x, curvDeficit deg x`. -/
theorem flipDeg_gaussBonnet_invariant [Fintype V] [DecidableEq V] (deg : V → ℤ) (u v w₁ w₂ : V) :
    ∑ x, curvDeficit (flipDeg deg u v w₁ w₂) x = ∑ x, curvDeficit deg x := by
  simp only [curvDeficit, Finset.sum_sub_distrib, flipDeg_sum_eq]

/-- Exact involutivity of a `2 ↔ 2` Pachner flip: flipping `(u, v) → (w₁, w₂)` and then flipping
`(w₁, w₂) → (u, v)` restores the exact degree field `deg`. -/
theorem flipDeg_involutive [DecidableEq V] (deg : V → ℤ) (u v w₁ w₂ : V) :
    flipDeg (flipDeg deg u v w₁ w₂) w₁ w₂ u v = deg := by
  funext x
  simp only [flipDeg]
  ring

/-- Exact local curvature dipole conservation across the 4-vertex flip diamond `{u, v, w₁, w₂}`:
positive curvature (`+1` each on `u, v`) is balanced identically by negative curvature
(`-1` each on `w₁, w₂`), leaving the diamond sum of `curvDeficit` strictly unchanged. -/
theorem flipDeg_dipole_conservation [DecidableEq V] (deg : V → ℤ) (u v w₁ w₂ : V) :
    ∑ x ∈ ({u, v, w₁, w₂} : Finset V), curvDeficit (flipDeg deg u v w₁ w₂) x =
      ∑ x ∈ ({u, v, w₁, w₂} : Finset V), curvDeficit deg x := by
  have hu : u ∈ ({u, v, w₁, w₂} : Finset V) := by simp
  have hv : v ∈ ({u, v, w₁, w₂} : Finset V) := by simp
  have hw₁ : w₁ ∈ ({u, v, w₁, w₂} : Finset V) := by simp
  have hw₂ : w₂ ∈ ({u, v, w₁, w₂} : Finset V) := by simp
  simp only [curvDeficit, flipDeg, Finset.sum_sub_distrib, Finset.sum_add_distrib,
    Finset.sum_ite_eq', hu, hv, hw₁, hw₂, ite_true]
  ring

/-- Explicit 4-vertex dipole sum identity for a pairwise-distinct flip diamond `f : FlipMove V`. -/
theorem flipDeg_dipole_four_sum [DecidableEq V] (deg : V → ℤ) (f : FlipMove V) :
    curvDeficit (flipDeg deg f.u f.v f.w₁ f.w₂) f.u +
      curvDeficit (flipDeg deg f.u f.v f.w₁ f.w₂) f.v +
      curvDeficit (flipDeg deg f.u f.v f.w₁ f.w₂) f.w₁ +
      curvDeficit (flipDeg deg f.u f.v f.w₁ f.w₂) f.w₂ =
    curvDeficit deg f.u + curvDeficit deg f.v + curvDeficit deg f.w₁ + curvDeficit deg f.w₂ := by
  simp only [curvDeficit, flipDeg_apply_u, flipDeg_apply_v, flipDeg_apply_w₁, flipDeg_apply_w₂]
  ring

/-- Sequential application of a finite list of valid `2 ↔ 2` Pachner flips. -/
def applyFlips [DecidableEq V] (deg : V → ℤ) : List (FlipMove V) → (V → ℤ)
  | [] => deg
  | f :: fs => applyFlips (flipDeg deg f.u f.v f.w₁ f.w₂) fs

/-- Any finite sequence of valid `2 ↔ 2` flips preserves the global vertex degree sum. -/
theorem applyFlips_sum_eq [Fintype V] [DecidableEq V] (deg : V → ℤ) (fs : List (FlipMove V)) :
    ∑ x, applyFlips deg fs x = ∑ x, deg x := by
  induction fs generalizing deg with
  | nil => rfl
  | cons f fs ih =>
    simpa [applyFlips, flipDeg_sum_eq] using ih (flipDeg deg f.u f.v f.w₁ f.w₂)

/-- Any finite sequence of valid `2 ↔ 2` flips preserves total discrete Gauss–Bonnet curvature. -/
theorem applyFlips_gaussBonnet_invariant [Fintype V] [DecidableEq V]
    (deg : V → ℤ) (fs : List (FlipMove V)) :
    ∑ x, curvDeficit (applyFlips deg fs) x = ∑ x, curvDeficit deg x := by
  induction fs generalizing deg with
  | nil => rfl
  | cons f fs ih =>
    simpa [applyFlips, flipDeg_gaussBonnet_invariant] using ih (flipDeg deg f.u f.v f.w₁ f.w₂)

/-- Flat-torus (`∀ x, deg x = 6`) Gauss–Bonnet zero theorem (`B36` / `B40`):
every triangulation reachable from a flat degree-6 torus via any finite list of valid `2 ↔ 2` flips
has identically zero total curvature deficit. -/
theorem applyFlips_flat_torus_zero [Fintype V] [DecidableEq V]
    (deg : V → ℤ) (hflat : ∀ x, deg x = 6) (fs : List (FlipMove V)) :
    ∑ x, curvDeficit (applyFlips deg fs) x = 0 := by
  rw [applyFlips_gaussBonnet_invariant]
  simp [curvDeficit, hflat]

/-- Einstein dipole halo theorem (`B40`): on any triangulation reached from a flat degree-6 torus by
valid `2 ↔ 2` flips, positive curvature sculpted inside any soliton core `Core : Finset V` MUST
expel exact equal-and-opposite negative curvature into the surrounding halo `Coreᶜ`. -/
theorem applyFlips_flat_torus_dipole_halo [Fintype V] [DecidableEq V]
    (deg : V → ℤ) (hflat : ∀ x, deg x = 6) (fs : List (FlipMove V)) (Core : Finset V) :
    ∑ x ∈ Coreᶜ, curvDeficit (applyFlips deg fs) x =
      - ∑ x ∈ Core, curvDeficit (applyFlips deg fs) x := by
  have hzero : ∑ x, curvDeficit (applyFlips deg fs) x = 0 :=
    applyFlips_flat_torus_zero deg hflat fs
  have hsplit :
      ∑ x ∈ Core, curvDeficit (applyFlips deg fs) x +
        ∑ x ∈ Coreᶜ, curvDeficit (applyFlips deg fs) x =
      ∑ x, curvDeficit (applyFlips deg fs) x :=
    Finset.sum_add_sum_compl Core (curvDeficit (applyFlips deg fs))
  linarith

/-- Hinge-valence (`k_e`, number of incident tetrahedra per edge) update for a 3D `2 → 3` Pachner
move on a triangular bipyramid (`ΔE = +1`, `ΔT = +1`):
- `none` is the newly inserted interior axis edge `(a, b)`, shared by all `3` new tetrahedra (`k = 3`);
- the `3` equatorial shared-triangle edges `t₁, t₂, t₃` drop from `2` bipyramid tetrahedra to `1` (`-1`);
- the `6` outer apex-to-equator side edges `s₁..s₆` rise from `1` bipyramid tetrahedron to `2` (`+1`). -/
def pachner23HingeDeg [DecidableEq E] (k : E → ℤ)
    (t₁ t₂ t₃ s₁ s₂ s₃ s₄ s₅ s₆ : E) : Option E → ℤ
  | none => 3
  | some e =>
      k e
        - (if e = t₁ then 1 else 0)
        - (if e = t₂ then 1 else 0)
        - (if e = t₃ then 1 else 0)
        + (if e = s₁ then 1 else 0)
        + (if e = s₂ then 1 else 0)
        + (if e = s₃ then 1 else 0)
        + (if e = s₄ then 1 else 0)
        + (if e = s₅ then 1 else 0)
        + (if e = s₆ then 1 else 0)

/-- Exact hinge-incidence delta under a 3D `2 → 3` Pachner move:
`Δ(∑ k_e) = -3 + 6 + 3 = +6 = 6 ΔT` (`B39`). -/
theorem pachner23_hinge_sum_delta [Fintype E] [DecidableEq E] (k : E → ℤ)
    (t₁ t₂ t₃ s₁ s₂ s₃ s₄ s₅ s₆ : E) :
    ∑ e : Option E, pachner23HingeDeg k t₁ t₂ t₃ s₁ s₂ s₃ s₄ s₅ s₆ e =
      (∑ e : E, k e) + 6 := by
  rw [Fintype.sum_option]
  simp only [pachner23HingeDeg, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  ring

/-- Universal 3D `2 → 3` Pachner hinge-incidence conservation (`B39`):
if `∑ k_e = 6 * T` before the move, then `∑ k'_e = 6 * (T + 1)` after the move. -/
theorem pachner23_hinge_sum_invariant [Fintype E] [DecidableEq E] (k : E → ℤ)
    (t₁ t₂ t₃ s₁ s₂ s₃ s₄ s₅ s₆ : E) (T : ℤ) (hk : ∑ e : E, k e = 6 * T) :
    ∑ e : Option E, pachner23HingeDeg k t₁ t₂ t₃ s₁ s₂ s₃ s₄ s₅ s₆ e = 6 * (T + 1) := by
  rw [pachner23_hinge_sum_delta, hk]
  ring

/-- Inverse 3D `3 → 2` Pachner hinge-valence update removing an interior axis edge `none` of
valence `3`: `+1` on the 3 equatorial edges `t₁, t₂, t₃`, `-1` on the 6 side edges `s₁..s₆`. -/
def pachner32HingeDeg [DecidableEq E] (k : Option E → ℤ)
    (t₁ t₂ t₃ s₁ s₂ s₃ s₄ s₅ s₆ : E) (e : E) : ℤ :=
  k (some e)
    + (if e = t₁ then 1 else 0)
    + (if e = t₂ then 1 else 0)
    + (if e = t₃ then 1 else 0)
    - (if e = s₁ then 1 else 0)
    - (if e = s₂ then 1 else 0)
    - (if e = s₃ then 1 else 0)
    - (if e = s₄ then 1 else 0)
    - (if e = s₅ then 1 else 0)
    - (if e = s₆ then 1 else 0)

/-- Universal 3D `3 → 2` Pachner hinge-incidence conservation: removing a valence-3 interior edge
preserves `∑ k_e = 6 * T` (`Δ(∑ k_e) = +3 - 6 - 3 = -6 = 6 ΔT`). -/
theorem pachner32_hinge_sum_invariant [Fintype E] [DecidableEq E] (k : Option E → ℤ)
    (t₁ t₂ t₃ s₁ s₂ s₃ s₄ s₅ s₆ : E) (T : ℤ)
    (haxis : k none = 3) (hk : ∑ e : Option E, k e = 6 * T) :
    ∑ e : E, pachner32HingeDeg k t₁ t₂ t₃ s₁ s₂ s₃ s₄ s₅ s₆ e = 6 * (T - 1) := by
  have hopt : ∑ e : Option E, k e = k none + ∑ e : E, k (some e) := Fintype.sum_option k
  have hsum : ∑ e : E, k (some e) = 6 * T - 3 := by linarith
  simp only [pachner32HingeDeg, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true, hsum]
  ring

/-- Vertex-degree (`z_v`) update for a 3D `2 → 3` Pachner move inserting the new axis edge `(a, b)`
between the two bipyramid apices `a, b` (`ΔE = +1`). -/
def pachner23VertexDeg [DecidableEq V] (z : V → ℤ) (a b : V) (v : V) : ℤ :=
  z v + (if v = a then 1 else 0) + (if v = b then 1 else 0)

/-- Exact vertex-degree-sum delta under a 3D `2 → 3` Pachner move:
`Δ(∑ z_v) = +2 = 2 ΔE` (`B39`). -/
theorem pachner23_vertex_deg_sum_delta [Fintype V] [DecidableEq V] (z : V → ℤ) (a b : V) :
    ∑ v : V, pachner23VertexDeg z a b v = (∑ v : V, z v) + 2 := by
  simp only [pachner23VertexDeg, Finset.sum_add_distrib, Finset.sum_ite_eq',
    Finset.mem_univ, ite_true]
  ring

/-- Universal 3D `2 → 3` Pachner handshaking conservation (`B39`):
if `∑ z_v = 2 * E_cnt` before the move, then `∑ z'_v = 2 * (E_cnt + 1)` after the move. -/
theorem pachner23_vertex_deg_sum_invariant [Fintype V] [DecidableEq V] (z : V → ℤ) (a b : V)
    (E_cnt : ℤ) (hz : ∑ v : V, z v = 2 * E_cnt) :
    ∑ v : V, pachner23VertexDeg z a b v = 2 * (E_cnt + 1) := by
  rw [pachner23_vertex_deg_sum_delta, hz]
  ring

end PachnerConservation

/-! ## 2. Symmetric Common-Refinement Overlap, Orthogonal Polar-Factor `O(k)` Gauge Covariance & Plaquette Invariance -/

section RefinementAndPlaquette

variable {R : Type*} [CommRing R]

/-- Symmetric common-refinement eigenmode overlap matrix `M₁₂ = Ψ₁ᵀ (P₁ᵀ P₂) Ψ₂` between two
hypergraph / simplicial-complex slices pulled back to a common refinement space `S` via
prolongation operators `P₁ : S × N₁` and `P₂ : S × N₂` (`B20` / `B23` / `B25`). -/
def refinementOverlap {S N₁ N₂ k : Type*} [Fintype S] [Fintype N₁] [Fintype N₂]
    (P₁ : Matrix S N₁ R) (P₂ : Matrix S N₂ R)
    (Ψ₁ : Matrix N₁ k R) (Ψ₂ : Matrix N₂ k R) : Matrix k k R :=
  Ψ₁ᵀ * (P₁ᵀ * P₂) * Ψ₂

/-- Exact transpose symmetry of the common-refinement overlap:
`M₁₂ᵀ = M₂₁` universally over any commutative ring `R`. -/
theorem refinementOverlap_transpose {S N₁ N₂ k : Type*} [Fintype S] [Fintype N₁] [Fintype N₂]
    (P₁ : Matrix S N₁ R) (P₂ : Matrix S N₂ R)
    (Ψ₁ : Matrix N₁ k R) (Ψ₂ : Matrix N₂ k R) :
    (refinementOverlap P₁ P₂ Ψ₁ Ψ₂)ᵀ = refinementOverlap P₂ P₁ Ψ₂ Ψ₁ := by
  simp [refinementOverlap, Matrix.transpose_mul, Matrix.mul_assoc]

/-- Exact basis-gauge covariance of the common-refinement overlap under right-action basis
rotations `Ψ₁ ↦ Ψ₁ * R₁` and `Ψ₂ ↦ Ψ₂ * R₂`: `M₁₂' = R₁ᵀ * M₁₂ * R₂`. -/
theorem refinementOverlap_gauge_covariant {S N₁ N₂ k : Type*}
    [Fintype S] [Fintype N₁] [Fintype N₂] [Fintype k]
    (P₁ : Matrix S N₁ R) (P₂ : Matrix S N₂ R)
    (Ψ₁ : Matrix N₁ k R) (Ψ₂ : Matrix N₂ k R)
    (R₁ R₂ : Matrix k k R) :
    refinementOverlap P₁ P₂ (Ψ₁ * R₁) (Ψ₂ * R₂) =
      R₁ᵀ * refinementOverlap P₁ P₂ Ψ₁ Ψ₂ * R₂ := by
  simp [refinementOverlap, Matrix.transpose_mul, Matrix.mul_assoc]

/-- Orthogonal matrix predicate `Uᵀ * U = 1 ∧ U * Uᵀ = 1` over any commutative ring `R`. -/
def IsOrthogonal {k : Type*} [Fintype k] [DecidableEq k] (U : Matrix k k R) : Prop :=
  Uᵀ * U = 1 ∧ U * Uᵀ = 1

theorem isOrthogonal_one {k : Type*} [Fintype k] [DecidableEq k] :
    IsOrthogonal (1 : Matrix k k R) := by
  simp [IsOrthogonal]

theorem isOrthogonal_transpose {k : Type*} [Fintype k] [DecidableEq k] {U : Matrix k k R}
    (hU : IsOrthogonal U) : IsOrthogonal Uᵀ :=
  ⟨by simpa using hU.2, by simpa using hU.1⟩

theorem isOrthogonal_mul {k : Type*} [Fintype k] [DecidableEq k] {U V : Matrix k k R}
    (hU : IsOrthogonal U) (hV : IsOrthogonal V) : IsOrthogonal (U * V) := by
  constructor
  · calc
      (U * V)ᵀ * (U * V) = Vᵀ * (Uᵀ * U) * V := by
        simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = Vᵀ * V := by rw [hU.1, Matrix.mul_one]
      _ = 1 := hV.1
  · calc
      (U * V) * (U * V)ᵀ = U * (V * Vᵀ) * Uᵀ := by
        simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = U * Uᵀ := by rw [hV.2, Matrix.mul_one]
      _ = 1 := hU.2

theorem isOrthogonal_mulVec_injective {k : Type*} [Fintype k] [DecidableEq k] {Q : Matrix k k R}
    (hQ : IsOrthogonal Q) : Function.Injective Q.mulVec := by
  intro x y hxy
  have h := congrArg Qᵀ.mulVec hxy
  simpa [Matrix.mulVec_mulVec, hQ.1] using h

/-- Local orthogonal basis-gauge conjugation of a 4-link plaquette holonomy (`B20` / `B25` / `B34`):
under `U₁' = R₀ᵀ U₁ R₁`, `U₂' = R₁ᵀ U₂ R₂`, `U₃' = R₂ᵀ U₃ R₃`, `U₄' = R₃ᵀ U₄ R₀`,
the plaquette loop holonomy transforms strictly by basepoint conjugation `W' = R₀ᵀ * W * R₀`. -/
theorem plaquette_gauge_conjugation {k : Type*} [Fintype k] [DecidableEq k]
    (U₁ U₂ U₃ U₄ R₀ R₁ R₂ R₃ : Matrix k k R)
    (hR₁ : IsOrthogonal R₁) (hR₂ : IsOrthogonal R₂) (hR₃ : IsOrthogonal R₃) :
    (R₀ᵀ * U₁ * R₁) * (R₁ᵀ * U₂ * R₂) * (R₂ᵀ * U₃ * R₃) * (R₃ᵀ * U₄ * R₀) =
      R₀ᵀ * (U₁ * U₂ * U₃ * U₄) * R₀ := by
  calc
    (R₀ᵀ * U₁ * R₁) * (R₁ᵀ * U₂ * R₂) * (R₂ᵀ * U₃ * R₃) * (R₃ᵀ * U₄ * R₀)
        = R₀ᵀ * U₁ * (R₁ * R₁ᵀ) * U₂ * (R₂ * R₂ᵀ) * U₃ * (R₃ * R₃ᵀ) * U₄ * R₀ := by
          simp [Matrix.mul_assoc]
    _ = R₀ᵀ * U₁ * 1 * U₂ * 1 * U₃ * 1 * U₄ * R₀ := by
          rw [hR₁.2, hR₂.2, hR₃.2]
    _ = R₀ᵀ * (U₁ * U₂ * U₃ * U₄) * R₀ := by
          simp [Matrix.mul_assoc]

/-- Exact basis-gauge invariance of the Wilson / Yang–Mills plaquette energy
`Matrix.trace (1 - W)` under arbitrary local orthogonal gauge transformations
(`B20` / `B25` / `B28` / `B31` / `B34` / `B36`). -/
theorem plaquette_ym_energy_gauge_invariant {k : Type*} [Fintype k] [DecidableEq k]
    (U₁ U₂ U₃ U₄ R₀ R₁ R₂ R₃ : Matrix k k R)
    (hR₀ : IsOrthogonal R₀) (hR₁ : IsOrthogonal R₁)
    (hR₂ : IsOrthogonal R₂) (hR₃ : IsOrthogonal R₃) :
    Matrix.trace (1 - (R₀ᵀ * U₁ * R₁) * (R₁ᵀ * U₂ * R₂) * (R₂ᵀ * U₃ * R₃) * (R₃ᵀ * U₄ * R₀)) =
      Matrix.trace (1 - U₁ * U₂ * U₃ * U₄) := by
  rw [plaquette_gauge_conjugation U₁ U₂ U₃ U₄ R₀ R₁ R₂ R₃ hR₁ hR₂ hR₃]
  rw [Matrix.trace_sub, Matrix.trace_sub]
  have htr : Matrix.trace (R₀ᵀ * (U₁ * U₂ * U₃ * U₄) * R₀) = Matrix.trace (U₁ * U₂ * U₃ * U₄) := by
    rw [Matrix.trace_mul_comm (R₀ᵀ * (U₁ * U₂ * U₃ * U₄)) R₀]
    rw [← Matrix.mul_assoc, hR₀.2, Matrix.one_mul]
  rw [htr]

/-- Exact basis-gauge invariance of the plaquette determinant `W.det` (distinguishing `SO(k)` vs
`O(k) \ SO(k)` holonomy parity) under arbitrary local orthogonal gauge transformations. -/
theorem plaquette_det_gauge_invariant {k : Type*} [Fintype k] [DecidableEq k]
    (U₁ U₂ U₃ U₄ R₀ R₁ R₂ R₃ : Matrix k k R)
    (hR₀ : IsOrthogonal R₀) (hR₁ : IsOrthogonal R₁)
    (hR₂ : IsOrthogonal R₂) (hR₃ : IsOrthogonal R₃) :
    ((R₀ᵀ * U₁ * R₁) * (R₁ᵀ * U₂ * R₂) * (R₂ᵀ * U₃ * R₃) * (R₃ᵀ * U₄ * R₀)).det =
      (U₁ * U₂ * U₃ * U₄).det := by
  rw [plaquette_gauge_conjugation U₁ U₂ U₃ U₄ R₀ R₁ R₂ R₃ hR₁ hR₂ hR₃]
  rw [Matrix.det_mul, Matrix.det_mul]
  have hdetR : R₀ᵀ.det * R₀.det = 1 := by
    rw [← Matrix.det_mul, hR₀.1, Matrix.det_one]
  calc
    R₀ᵀ.det * (U₁ * U₂ * U₃ * U₄).det * R₀.det
        = (R₀ᵀ.det * R₀.det) * (U₁ * U₂ * U₃ * U₄).det := by ring
    _ = (U₁ * U₂ * U₃ * U₄).det := by rw [hdetR, one_mul]

end RefinementAndPlaquette

section PolarFactorReal

variable {k : Type*} [Fintype k] [DecidableEq k]

/-- Strict orthogonal polar factor of a real `k × k` overlap matrix `M`:
`U` is orthogonal and `Uᵀ * M` is symmetric positive definite (`M = U * H` with `H.PosDef`). -/
def IsStrictPolarFactor (M U : Matrix k k ℝ) : Prop :=
  IsOrthogonal U ∧ (Uᵀ * M).PosDef

/-- Positive definiteness is preserved under orthogonal congruence `H ↦ Qᵀ * H * Q`. -/
theorem posDef_orthog_conj {H Q : Matrix k k ℝ}
    (hH : H.PosDef) (hQ : IsOrthogonal Q) : (Qᵀ * H * Q).PosDef := by
  have h := hH.conjTranspose_mul_mul_same (B := Q) (isOrthogonal_mulVec_injective hQ)
  simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using h

/-- Exact transpose / backtrack duality of strict polar factors (`B20` / `B23` / `B25`):
if `U` is a strict polar factor of `M`, then `Uᵀ` is a strict polar factor of `Mᵀ`. -/
theorem isStrictPolarFactor_transpose {M U : Matrix k k ℝ}
    (h : IsStrictPolarFactor M U) : IsStrictPolarFactor Mᵀ Uᵀ := by
  rcases h with ⟨hU, hH⟩
  refine ⟨isOrthogonal_transpose hU, ?_⟩
  have hHsym : (Uᵀ * M)ᵀ = Uᵀ * M := by
    simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using hH.isHermitian.eq
  have hident : Uᵀᵀ * (Uᵀ * M) * Uᵀ = Uᵀᵀ * Mᵀ := by
    calc
      Uᵀᵀ * (Uᵀ * M) * Uᵀ = U * (Uᵀ * M)ᵀ * Uᵀ := by rw [Matrix.transpose_transpose, hHsym]
      _ = U * (Mᵀ * U) * Uᵀ := by simp [Matrix.transpose_mul]
      _ = U * Mᵀ * (U * Uᵀ) := by simp [Matrix.mul_assoc]
      _ = U * Mᵀ := by rw [hU.2, Matrix.mul_one]
      _ = Uᵀᵀ * Mᵀ := by rw [Matrix.transpose_transpose]
  rw [← hident]
  exact posDef_orthog_conj hH (isOrthogonal_transpose hU)

/-- Exact `O(k)` basis-gauge covariance of strict polar factors (`B20` / `B25` / `B34`):
if `U` is a strict polar factor of `M` and `R₁, R₂` are orthogonal, then `R₁ᵀ * U * R₂` is a
strict polar factor of `R₁ᵀ * M * R₂`. -/
theorem isStrictPolarFactor_gauge_covariant {M U R₁ R₂ : Matrix k k ℝ}
    (h : IsStrictPolarFactor M U) (hR₁ : IsOrthogonal R₁) (hR₂ : IsOrthogonal R₂) :
    IsStrictPolarFactor (R₁ᵀ * M * R₂) (R₁ᵀ * U * R₂) := by
  rcases h with ⟨hU, hH⟩
  refine ⟨isOrthogonal_mul (isOrthogonal_mul (isOrthogonal_transpose hR₁) hU) hR₂, ?_⟩
  have hident : (R₁ᵀ * U * R₂)ᵀ * (R₁ᵀ * M * R₂) = R₂ᵀ * (Uᵀ * M) * R₂ := by
    calc
      (R₁ᵀ * U * R₂)ᵀ * (R₁ᵀ * M * R₂)
          = R₂ᵀ * Uᵀ * (R₁ * R₁ᵀ) * M * R₂ := by
            simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = R₂ᵀ * Uᵀ * 1 * M * R₂ := by rw [hR₁.2]
      _ = R₂ᵀ * (Uᵀ * M) * R₂ := by simp [Matrix.mul_assoc]
  rw [hident]
  exact posDef_orthog_conj hH hR₂

/-- Uniqueness of positive-definite square roots over `ℝ`:
if `H₁, H₂` are positive definite and `H₁ * H₁ = H₂ * H₂`, then `H₁ = H₂`. -/
theorem posDef_eq_of_sq_eq {H₁ H₂ : Matrix k k ℝ}
    (h₁ : H₁.PosDef) (h₂ : H₂.PosDef) (hsq : H₁ * H₁ = H₂ * H₂) :
    H₁ = H₂ := by
  have hH₁ : H₁.IsHermitian := h₁.isHermitian
  have heig_eq : ∀ j : k,
      H₂ *ᵥ ⇑(hH₁.eigenvectorBasis j) = H₁ *ᵥ ⇑(hH₁.eigenvectorBasis j) := by
    intro j
    let v : k → ℝ := ⇑(hH₁.eigenvectorBasis j)
    let μ : ℝ := hH₁.eigenvalues j
    have hv : H₁ *ᵥ v = μ • v := hH₁.mulVec_eigenvectorBasis j
    have hμ_pos : 0 < μ := h₁.eigenvalues_pos j
    let u : k → ℝ := H₂ *ᵥ v - μ • v
    have hu_eig : H₂ *ᵥ u = (-μ) • u := by
      calc
        H₂ *ᵥ u = H₂ *ᵥ (H₂ *ᵥ v) - H₂ *ᵥ (μ • v) := by
          simp [u, Matrix.mulVec_sub]
        _ = (H₂ * H₂) *ᵥ v - μ • (H₂ *ᵥ v) := by
          rw [Matrix.mulVec_mulVec, Matrix.mulVec_smul]
        _ = (H₁ * H₁) *ᵥ v - μ • (H₂ *ᵥ v) := by rw [hsq]
        _ = H₁ *ᵥ (H₁ *ᵥ v) - μ • (H₂ *ᵥ v) := by rw [Matrix.mulVec_mulVec]
        _ = H₁ *ᵥ (μ • v) - μ • (H₂ *ᵥ v) := by rw [hv]
        _ = μ • (μ • v) - μ • (H₂ *ᵥ v) := by rw [Matrix.mulVec_smul, hv]
        _ = (-μ) • (H₂ *ᵥ v - μ • v) := by
          ext i
          simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
          ring
        _ = (-μ) • u := rfl
    have hu_zero : u = 0 := by
      by_contra hne
      have hpos : 0 < star u ⬝ᵥ (H₂ *ᵥ u) := h₂.dotProduct_mulVec_pos hne
      have hdot_nonneg : 0 ≤ u ⬝ᵥ u := by
        simp only [dotProduct]
        exact Finset.sum_nonneg fun i _ => mul_self_nonneg (u i)
      have hle : star u ⬝ᵥ (H₂ *ᵥ u) ≤ 0 := by
        rw [hu_eig, star_trivial, dotProduct_smul, smul_eq_mul]
        nlinarith
      linarith
    have hsub : H₂ *ᵥ v - μ • v = 0 := hu_zero
    have hEq : H₂ *ᵥ v = μ • v := sub_eq_zero.mp hsub
    rw [hEq, hv]
  let Q : Matrix k k ℝ := (hH₁.eigenvectorUnitary : Matrix k k ℝ)
  have hMul : H₂ * Q = H₁ * Q := by
    ext i j
    have hcol := heig_eq j
    have hQcol : Q *ᵥ Pi.single j (1 : ℝ) = ⇑(hH₁.eigenvectorBasis j) :=
      hH₁.eigenvectorUnitary_mulVec j
    have hvec : (H₂ * Q) *ᵥ Pi.single j (1 : ℝ) = (H₁ * Q) *ᵥ Pi.single j (1 : ℝ) := by
      rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, hQcol, hcol]
    have hi := congrFun hvec i
    simpa [Matrix.mulVec_single_one] using hi
  have hQunit : Q * Qᴴ = 1 :=
    (Matrix.mem_unitaryGroup_iff.mp hH₁.eigenvectorUnitary.property)
  calc
    H₁ = H₁ * (Q * Qᴴ) := by rw [hQunit, Matrix.mul_one]
    _ = (H₁ * Q) * Qᴴ := by rw [Matrix.mul_assoc]
    _ = (H₂ * Q) * Qᴴ := by rw [hMul]
    _ = H₂ * (Q * Qᴴ) := by rw [Matrix.mul_assoc]
    _ = H₂ := by rw [hQunit, Matrix.mul_one]

/-- Exact uniqueness of the strict orthogonal polar factor (`B20` / `B23` / `B25`):
if `U₁` and `U₂` are both strict orthogonal polar factors of `M`, then `U₁ = U₂`. -/
theorem isStrictPolarFactor_unique {M U₁ U₂ : Matrix k k ℝ}
    (h₁ : IsStrictPolarFactor M U₁) (h₂ : IsStrictPolarFactor M U₂) :
    U₁ = U₂ := by
  rcases h₁ with ⟨hU₁, hH₁⟩
  rcases h₂ with ⟨hU₂, hH₂⟩
  have hsym₁ : (U₁ᵀ * M)ᵀ = U₁ᵀ * M := by
    simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using hH₁.isHermitian.eq
  have hsym₂ : (U₂ᵀ * M)ᵀ = U₂ᵀ * M := by
    simpa [Matrix.conjTranspose_eq_transpose_of_trivial] using hH₂.isHermitian.eq
  have hsq₁ : (U₁ᵀ * M) * (U₁ᵀ * M) = Mᵀ * M := by
    calc
      (U₁ᵀ * M) * (U₁ᵀ * M) = (U₁ᵀ * M)ᵀ * (U₁ᵀ * M) := by rw [hsym₁]
      _ = Mᵀ * (U₁ * U₁ᵀ) * M := by simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = Mᵀ * M := by rw [hU₁.2, Matrix.mul_one]
  have hsq₂ : (U₂ᵀ * M) * (U₂ᵀ * M) = Mᵀ * M := by
    calc
      (U₂ᵀ * M) * (U₂ᵀ * M) = (U₂ᵀ * M)ᵀ * (U₂ᵀ * M) := by rw [hsym₂]
      _ = Mᵀ * (U₂ * U₂ᵀ) * M := by simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = Mᵀ * M := by rw [hU₂.2, Matrix.mul_one]
  have hHeq : U₁ᵀ * M = U₂ᵀ * M := posDef_eq_of_sq_eq hH₁ hH₂ (hsq₁.trans hsq₂.symm)
  have hM₁ : U₁ * (U₁ᵀ * M) = M := by rw [← Matrix.mul_assoc, hU₁.2, Matrix.one_mul]
  have hM₂ : U₂ * (U₁ᵀ * M) = M := by rw [hHeq, ← Matrix.mul_assoc, hU₂.2, Matrix.one_mul]
  exact hH₁.isUnit.mul_right_cancel (hM₁.trans hM₂.symm)

/-- Exact backtrack cancellation for strict polar-factor parallel transport:
if `U` is the strict polar factor of `M` and `V` is the strict polar factor of `Mᵀ`,
then `V = Uᵀ`, hence `U * V = 1` and `V * U = 1`. -/
theorem isStrictPolarFactor_backtrack_eq_one {M U V : Matrix k k ℝ}
    (hU : IsStrictPolarFactor M U) (hV : IsStrictPolarFactor Mᵀ V) :
    U * V = 1 ∧ V * U = 1 := by
  have hVU : V = Uᵀ := isStrictPolarFactor_unique hV (isStrictPolarFactor_transpose hU)
  rw [hVU]
  exact ⟨hU.1.2, hU.1.1⟩

/-- Exact end-to-end common-refinement Wilczek–Zee backtrack cancellation:
the polar factors `U₁₂` of `refinementOverlap P₁ P₂ Ψ₁ Ψ₂` and `U₂₁` of
`refinementOverlap P₂ P₁ Ψ₂ Ψ₁` satisfy `U₁₂ * U₂₁ = 1 ∧ U₂₁ * U₁₂ = 1`. -/
theorem refinementOverlap_polar_backtrack_cancel {S N₁ N₂ : Type*}
    [Fintype S] [Fintype N₁] [Fintype N₂]
    (P₁ : Matrix S N₁ ℝ) (P₂ : Matrix S N₂ ℝ)
    (Ψ₁ : Matrix N₁ k ℝ) (Ψ₂ : Matrix N₂ k ℝ)
    (U₁₂ U₂₁ : Matrix k k ℝ)
    (h₁₂ : IsStrictPolarFactor (refinementOverlap P₁ P₂ Ψ₁ Ψ₂) U₁₂)
    (h₂₁ : IsStrictPolarFactor (refinementOverlap P₂ P₁ Ψ₂ Ψ₁) U₂₁) :
    U₁₂ * U₂₁ = 1 ∧ U₂₁ * U₁₂ = 1 := by
  rw [← refinementOverlap_transpose P₁ P₂ Ψ₁ Ψ₂] at h₂₁
  exact isStrictPolarFactor_backtrack_eq_one h₁₂ h₂₁

/-- Exact end-to-end common-refinement `O(k)` basis-gauge covariance:
if `U` is the strict polar factor of `refinementOverlap P₁ P₂ Ψ₁ Ψ₂` and `U'` is the strict polar
factor under rotated eigenbases `(Ψ₁ * R₁, Ψ₂ * R₂)`, then `U' = R₁ᵀ * U * R₂`. -/
theorem refinementOverlap_polar_gauge_covariant {S N₁ N₂ : Type*}
    [Fintype S] [Fintype N₁] [Fintype N₂]
    (P₁ : Matrix S N₁ ℝ) (P₂ : Matrix S N₂ ℝ)
    (Ψ₁ : Matrix N₁ k ℝ) (Ψ₂ : Matrix N₂ k ℝ)
    (R₁ R₂ U U' : Matrix k k ℝ)
    (hR₁ : IsOrthogonal R₁) (hR₂ : IsOrthogonal R₂)
    (hU : IsStrictPolarFactor (refinementOverlap P₁ P₂ Ψ₁ Ψ₂) U)
    (hU' : IsStrictPolarFactor (refinementOverlap P₁ P₂ (Ψ₁ * R₁) (Ψ₂ * R₂)) U') :
    U' = R₁ᵀ * U * R₂ := by
  rw [refinementOverlap_gauge_covariant] at hU'
  exact isStrictPolarFactor_unique hU' (isStrictPolarFactor_gauge_covariant hU hR₁ hR₂)

end PolarFactorReal

/-! ## 3. Universal Non-Abelian `2 × 2` Wilson-Loop Stokes Factorization (`B25` / `B33` / `B34`) -/

section NonAbelianStokes

/-- Link configuration on a `2 × 2` plaquette grid with vertices `(i, j)` (`0 ≤ i, j ≤ 2`):
- horizontal links `ux_{i,j} : (i, j) → (i+1, j)` (`ux00, ux10, ux01, ux11, ux02, ux12`),
- vertical links `uy_{i,j} : (i, j) → (i, j+1)` (`uy00, uy10, uy20, uy01, uy11, uy21`). -/
structure Grid2x2 (G : Type*) where
  ux00 : G
  ux10 : G
  ux01 : G
  ux11 : G
  ux02 : G
  ux12 : G
  uy00 : G
  uy10 : G
  uy20 : G
  uy01 : G
  uy11 : G
  uy21 : G

namespace Grid2x2

variable {G : Type*} [Group G]

/-- Bottom-left `1 × 1` elementary plaquette holonomy rooted at `(0, 0)`. -/
def W00 (g : Grid2x2 G) : G :=
  g.uy00 * g.ux01 * g.uy10⁻¹ * g.ux00⁻¹

/-- Bottom-right `1 × 1` elementary plaquette holonomy rooted at `(1, 0)`. -/
def W10 (g : Grid2x2 G) : G :=
  g.uy10 * g.ux11 * g.uy20⁻¹ * g.ux10⁻¹

/-- Top-right `1 × 1` elementary plaquette holonomy rooted at `(1, 1)`. -/
def W11 (g : Grid2x2 G) : G :=
  g.uy11 * g.ux12 * g.uy21⁻¹ * g.ux11⁻¹

/-- Top-left `1 × 1` elementary plaquette holonomy rooted at `(0, 1)`. -/
def W01 (g : Grid2x2 G) : G :=
  g.uy01 * g.ux02 * g.uy11⁻¹ * g.ux01⁻¹

/-- Basepoint-transport path ("lasso") from `(0, 0)` to `(1, 0)`. -/
def lasso10 (g : Grid2x2 G) : G :=
  g.ux00

/-- Basepoint-transport path ("lasso") from `(0, 0)` to `(1, 1)` along
`(0,0) → (1,0) → (2,0) → (2,1) → (1,1)`. -/
def lasso11 (g : Grid2x2 G) : G :=
  g.ux00 * g.ux10 * g.uy20 * g.ux11⁻¹

/-- Basepoint-transport path ("lasso") from `(0, 0)` to `(0, 1)` along
`(0,0) → (1,0) → (2,0) → (2,1) → (2,2) → (1,2) → (1,1) → (0,1)`. -/
def lasso01 (g : Grid2x2 G) : G :=
  g.ux00 * g.ux10 * g.uy20 * g.uy21 * g.ux12⁻¹ * g.uy11⁻¹ * g.ux01⁻¹

/-- Lassoed bottom-left plaquette rooted at `(0, 0)`. -/
def P00 (g : Grid2x2 G) : G :=
  g.W00

/-- Lassoed bottom-right plaquette rooted at `(0, 0)`: `ux00 * W10 * ux00⁻¹`. -/
def P10 (g : Grid2x2 G) : G :=
  g.lasso10 * g.W10 * g.lasso10⁻¹

/-- Lassoed top-right plaquette rooted at `(0, 0)`. -/
def P11 (g : Grid2x2 G) : G :=
  g.lasso11 * g.W11 * g.lasso11⁻¹

/-- Lassoed top-left plaquette rooted at `(0, 0)`. -/
def P01 (g : Grid2x2 G) : G :=
  g.lasso01 * g.W01 * g.lasso01⁻¹

/-- Horizontal `2 × 1` boundary Wilson loop rooted at `(0, 0)`. -/
def W2x1 (g : Grid2x2 G) : G :=
  g.uy00 * g.ux01 * g.ux11 * g.uy20⁻¹ * g.ux10⁻¹ * g.ux00⁻¹

/-- Vertical `1 × 2` boundary Wilson loop rooted at `(0, 0)`. -/
def W1x2 (g : Grid2x2 G) : G :=
  g.uy00 * g.uy01 * g.ux02 * g.uy11⁻¹ * g.uy10⁻¹ * g.ux00⁻¹

/-- Macroscopic `2 × 2` boundary Wilson loop rooted at `(0, 0)`. -/
def W2x2 (g : Grid2x2 G) : G :=
  g.uy00 * g.uy01 * g.ux02 * g.ux12 * g.uy21⁻¹ * g.uy20⁻¹ * g.ux10⁻¹ * g.ux00⁻¹

end Grid2x2

/-- Exact non-Abelian horizontal `2 × 1` plaquette stitching for ANY group `G`:
`W2x1 = W00 * (ux00 * W10 * ux00⁻¹)`. -/
theorem nonabelian_stokes_2x1 {G : Type*} [Group G] (g : Grid2x2 G) :
    g.W2x1 = g.W00 * (g.ux00 * g.W10 * g.ux00⁻¹) := by
  simp only [Grid2x2.W2x1, Grid2x2.W00, Grid2x2.W10]
  group

/-- Exact non-Abelian vertical `1 × 2` plaquette stitching for ANY group `G`:
`W1x2 = (uy00 * W01 * uy00⁻¹) * W00`. -/
theorem nonabelian_stokes_1x2 {G : Type*} [Group G] (g : Grid2x2 G) :
    g.W1x2 = (g.uy00 * g.W01 * g.uy00⁻¹) * g.W00 := by
  simp only [Grid2x2.W1x2, Grid2x2.W01, Grid2x2.W00]
  group

/-- Universal non-Abelian `2 × 2` Wilson-loop Stokes factorization (`B25` / `B33` / `B34`):
for EVERY group `G` and arbitrary link variables, `W2x2 = P00 * P10 * P11 * P01`. -/
theorem nonabelian_stokes_2x2 {G : Type*} [Group G] (g : Grid2x2 G) :
    g.W2x2 = g.P00 * g.P10 * g.P11 * g.P01 := by
  simp only [Grid2x2.W2x2, Grid2x2.P00, Grid2x2.P10, Grid2x2.P11, Grid2x2.P01,
    Grid2x2.W00, Grid2x2.W10, Grid2x2.W11, Grid2x2.W01,
    Grid2x2.lasso10, Grid2x2.lasso11, Grid2x2.lasso01]
  group

/-- Alternative minimal-lasso spanning-tree `2 × 2` non-Abelian Stokes factorization
(using lassos of lengths at most 2: `uy00`, `uy00 * ux01`, `1`, `ux00`). -/
theorem nonabelian_stokes_2x2_short_lassos {G : Type*} [Group G] (g : Grid2x2 G) :
    g.W2x2 =
      (g.uy00 * g.W01 * g.uy00⁻¹) *
        ((g.uy00 * g.ux01) * g.W11 * (g.uy00 * g.ux01)⁻¹) *
        g.W00 *
        (g.ux00 * g.W10 * g.ux00⁻¹) := by
  simp only [Grid2x2.W2x2, Grid2x2.W01, Grid2x2.W11, Grid2x2.W00, Grid2x2.W10]
  group

/-- Universal flatness propagation across a `2 × 2` patch for ANY non-Abelian group `G`:
if all four elementary `1 × 1` plaquettes are flat (`= 1`), then the macroscopic `2 × 2` Wilson
loop is identically `1`. -/
theorem nonabelian_stokes_2x2_flat {G : Type*} [Group G] (g : Grid2x2 G)
    (hflat : g.W00 = 1 ∧ g.W10 = 1 ∧ g.W11 = 1 ∧ g.W01 = 1) :
    g.W2x2 = 1 := by
  rcases hflat with ⟨h00, h10, h11, h01⟩
  rw [nonabelian_stokes_2x2]
  simp [Grid2x2.P00, Grid2x2.P10, Grid2x2.P11, Grid2x2.P01, h00, h10, h11, h01]

/-- Abelian specialization (`CommGroup G`): lasso conjugations drop out, recovering the exact
Abelian surface-flux factorization `W2x2 = W00 * W10 * W11 * W01`. -/
theorem nonabelian_stokes_2x2_abelian {G : Type*} [CommGroup G] (g : Grid2x2 G) :
    g.W2x2 = g.W00 * g.W10 * g.W11 * g.W01 := by
  rw [nonabelian_stokes_2x2]
  simp only [Grid2x2.P00, Grid2x2.P10, Grid2x2.P11, Grid2x2.P01]
  simp [mul_comm]

end NonAbelianStokes

end GaussBonnetAndRefinement
end WolframGauge
