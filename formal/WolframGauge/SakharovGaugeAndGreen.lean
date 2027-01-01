import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import WolframGauge.LatticeGaugeCenter

/-!
# Universal Graph-Laplacian Shifted Green's Identities, Discrete DeGrand–Toussaint Monopole Conservation, 3D Pachner Chiral-Balance Invariance, and Multi-Flavor `SU(N)` `β₀ = 0` Induced Gauge Action (`B48`)

> **STATUS: PROVED** — All universal graph-Laplacian / Moore–Penrose Green's function / effective
> resistance theorems, exact discrete DeGrand–Toussaint magnetic-monopole integrality and 4D
> worldline conservation theorems, 3D Pachner-move (`2 ↔ 3` & `1 ↔ 4`) Euler-characteristic and
> Kähler–Dirac chiral-balance theorems, and multi-flavor `N_f` `SU(N)` `β₀ = 0` induced gauge
> action and `ℤ_3`/`ℤ_2` center-breaking theorems below are proved with zero `sorry`, zero
> `native_decide`, and strictly standard Lean axioms (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Graph Laplacian Positive Semi-Definiteness, Shifted-Laplacian Moore–Penrose Green's Identity,
   & Effective-Resistance Positivity/Symmetry (`B42` / `B45`)**:
   - For any finite vertex set `V` and symmetric non-negative edge weight matrix `W : V → V → ℝ`,
     `graphLaplacian W` is symmetric (`graphLaplacian_transpose`), has identically vanishing row
     and column sums (`graphLaplacian_mulVec_one`, `graphLaplacian_vecMul_one`), satisfies the
     exact Dirichlet quadratic-form identity
     `x ⬝ᵥ (graphLaplacian W *ᵥ x) = (1 / 2) * ∑ u, ∑ v, W u v * (x u - x v) ^ 2`
     (`graphLaplacian_dirichlet_form`), and is positive semidefinite
     (`graphLaplacian_quadForm_nonneg`, `graphLaplacian_posSemidef`).
   - Exact shifted-Laplacian Moore–Penrose identity matching `B42`/`B45` `_solve_green_two_sites`:
     for any symmetric `L` with `L *ᵥ 1 = 0` on nonempty `V` and constant projector
     `J = (1 / |V|) 1 1ᵀ`, we prove `J * J = J`, `L * J = 0`, `J * L = 0`, and for any `A` with
     `(L + J) * A = 1`, the subtracted Green's operator `G := A - J` satisfies `G * J = 0`,
     `J * G = 0`, `G *ᵥ 1 = 0`, `L * G = 1 - J`, `G * L = 1 - J`, `Gᵀ = G`, the Moore–Penrose
     identities `G * L * G = G` and `L * G * L = L`, and inherits positive semi-definiteness
     (`shiftedLaplacianGreen_quadForm_nonneg`).
   - For ANY symmetric positive-semidefinite matrix `G : Matrix V V ℝ`, the effective resistance
     `effResistance G u v := G u u + G v v - G u v - G v u` satisfies `effResistance_eq_two`,
     `effResistance_symm`, `effResistance_self`, the dipole quadratic-form identity
     `effResistance_eq_dipole_quadForm`, universal non-negativity `effResistance_nonneg`,
     diagonal non-negativity `psd_diag_nonneg`, and Cauchy–Schwarz `psd_cauchy_schwarz`.

2. **Exact Discrete DeGrand–Toussaint Magnetic-Monopole Integrality, Closed-3-Manifold Charge
   Neutrality, & 4D Worldline Conservation (`∂₃* m = 0` / `div₄ m = 0`, `B05` / `B45`)**:
   - For arbitrary finite cell complexes `(E, P, C, H)` with integer incidence matrices `d1, d2, d3`,
     we prove the discrete Bianchi identity (`discrete_bianchi`), exact DeGrand–Toussaint integer
     quantization (`monopoleCharge_eq_int`, `monopoleCharge_of_plaqFlux_eq_int`), closed oriented
     3-manifold total monopole neutrality (`intMonopole_sum_zero`, `monopoleCharge_sum_zero`), and
     4D discrete monopole worldline conservation (`intMonopole_div4_zero`, `monopole_div4_zero`).

3. **Exact 3D Pachner-Move (`2 ↔ 3` & `1 ↔ 4`) Euler-Characteristic, Closed-Manifold `F = 2T`,
   & Kähler–Dirac Chiral-Balance Invariance (`B07` / `B35` / `B39` / `B43`)**:
   - For `SimplexCounts3` (`V, E, F, T : ℤ`) and `Pachner3Move` (`m23, m32, m14, m41`), we prove
     `nPos3_sub_nNeg3_eq_eulerChi3`, exact `eulerChi3` invariance under single moves and arbitrary
     finite move sequences (`applyPachner3_eulerChi3`, `applyPachner3List_eulerChi3`), exact
     `2 ↔ 3` and `1 ↔ 4` inverse identities, closed-3-manifold `F = 2T` invariance
     (`applyPachner3List_closed_F_eq_two_T`), and exact Kähler–Dirac chiral squareness
     `nPos3 = nNeg3` invariance (`applyPachner3List_chiral_balance`).

4. **Universal Multi-Flavor `N_f` Non-Abelian `SU(N)` `β₀ = 0` Induced Gauge Action Positivity,
   Gauge Invariance, & Strict `N_f`-Amplified `ℤ_3`/`ℤ_2` Center Breaking (`B46`)**:
   - Connected directly to `WolframGauge.LatticeGaugeCenter`, we prove that for every `N_f ≥ 1`
     and `m ≠ 0`, the `N_f`-flavor `S¹(T = 4)` weight `(|det(1)|²)^N_f` strictly dominates
     `(|det(P)|²)^N_f` for every unit-modulus `P ≠ 1` (`multiflavor_temporalDiracT4_strict_max`),
     and the log-ratio `N_f * log(|det(1)|² / |det(P)|²)` is strictly positive and strictly
     increasing in `N_f` (`multiflavor_logRatio_pos`, `multiflavor_logRatio_strictMono`,
     `multiflavor_z3_breaking_strict_mono`, `multiflavor_z2_breaking_strict_mono`).
   - For arbitrary `N`-color gauge links acting on `(Pos × Fin N)` and `(Neg × Fin N)`, we prove
     exact local `U(N)`/`SU(N)` block-diagonal gauge invariance and strict positivity of the
     `β₀ = 0` multi-flavor induced gauge action `S_eff[B] = -N_f log Re det(Bᴴ B + m² I)`
     (`multiflavor_suN_beta0_det_pos`, `multiflavor_suN_beta0_boltzmann_pos`,
     `multiflavor_suN_beta0_action_gauge_invariant`).
-/

namespace WolframGauge
namespace SakharovGaugeAndGreen

open Matrix

/-! ## 1. Graph Laplacian Positive Semi-Definiteness, Shifted-Laplacian Moore–Penrose Green's Identity, & Effective-Resistance Positivity/Symmetry (`B42` / `B45`) -/

section Section1GraphLaplacianAndGreen

section GraphLaplacian

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- Weighted combinatorial graph Laplacian `L = D - W` for edge weights `W : V → V → ℝ`:
diagonal entry `L u u = (∑ w, W u w) - W u u` and off-diagonal entry `L u v = -W u v` (`u ≠ v`).
Writing `L u v = (if u = v then ∑ w, W u w else 0) - W u v` handles arbitrary (including
possibly nonzero) diagonal entries `W u u` uniformly while matching `L u u = ∑ w, W u w` whenever
`W u u = 0`. -/
def graphLaplacian (W : V → V → ℝ) : Matrix V V ℝ :=
  Matrix.of fun u v => (if u = v then ∑ w, W u w else 0) - W u v

/-- Explicit diagonal formula when `W u u = 0`. -/
theorem graphLaplacian_diag_of_zero_diag (W : V → V → ℝ) (u : V) (hdiag : W u u = 0) :
    graphLaplacian W u u = ∑ w, W u w := by
  simp [graphLaplacian, hdiag]

/-- Explicit off-diagonal entry `L u v = -W u v` for `u ≠ v`. -/
theorem graphLaplacian_off_diag (W : V → V → ℝ) {u v : V} (huv : u ≠ v) :
    graphLaplacian W u v = -W u v := by
  simp [graphLaplacian, huv]

/-- Symmetry of the weighted graph Laplacian whenever edge weights are symmetric (`W u v = W v u`). -/
theorem graphLaplacian_transpose (W : V → V → ℝ) (hW_symm : ∀ u v, W u v = W v u) :
    (graphLaplacian W)ᵀ = graphLaplacian W := by
  ext u v
  simp only [Matrix.transpose_apply, graphLaplacian, Matrix.of_apply]
  by_cases huv : u = v
  · subst huv; rfl
  · have hvu : v ≠ u := Ne.symm huv
    simp [huv, hvu, hW_symm v u]

/-- Zero row-sum property of the weighted graph Laplacian: `graphLaplacian W *ᵥ (fun _ => 1) = 0`. -/
theorem graphLaplacian_mulVec_one (W : V → V → ℝ) :
    graphLaplacian W *ᵥ (fun _ => (1 : ℝ)) = 0 := by
  ext u
  simp only [Matrix.mulVec, dotProduct, graphLaplacian, Matrix.of_apply, Pi.zero_apply, mul_one,
    Finset.sum_sub_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true, sub_self]

/-- Zero column-sum property of the symmetric weighted graph Laplacian:
`(fun _ => 1) ᵥ* graphLaplacian W = 0`. -/
theorem graphLaplacian_vecMul_one (W : V → V → ℝ) (hW_symm : ∀ u v, W u v = W v u) :
    (fun _ => (1 : ℝ)) ᵥ* graphLaplacian W = 0 := by
  rw [← Matrix.mulVec_transpose, graphLaplacian_transpose W hW_symm]
  exact graphLaplacian_mulVec_one W

/-- Exact Dirichlet energy quadratic-form identity for any symmetric weight matrix `W`:
`x ⬝ᵥ (graphLaplacian W *ᵥ x) = (1 / 2) * ∑ u, ∑ v, W u v * (x u - x v) ^ 2`. -/
theorem graphLaplacian_dirichlet_form (W : V → V → ℝ) (hW_symm : ∀ u v, W u v = W v u)
    (x : V → ℝ) :
    x ⬝ᵥ (graphLaplacian W *ᵥ x) =
      (1 / 2 : ℝ) * ∑ u, ∑ v, W u v * (x u - x v) ^ 2 := by
  have hL :
      x ⬝ᵥ (graphLaplacian W *ᵥ x) =
        (∑ u, ∑ v, W u v * x u ^ 2) - ∑ u, ∑ v, W u v * x u * x v := by
    simp only [dotProduct, Matrix.mulVec, graphLaplacian, Matrix.of_apply]
    have hterm :
        ∀ u : V,
          x u * ∑ v, ((if u = v then ∑ w, W u w else 0) - W u v) * x v =
            (∑ v, W u v * x u ^ 2) - ∑ v, W u v * x u * x v := by
      intro u
      simp only [sub_mul, Finset.sum_sub_distrib, ite_mul, zero_mul, Finset.sum_ite_eq,
        Finset.mem_univ, ite_true, mul_sub]
      congr 1
      · rw [Finset.sum_mul, Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro v _
        ring
      · rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro v _
        ring
    simp_rw [hterm]
    rw [Finset.sum_sub_distrib]
  have hswap :
      (∑ u, ∑ v, W u v * x v ^ 2) = ∑ u, ∑ v, W u v * x u ^ 2 := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro u _
    apply Finset.sum_congr rfl
    intro v _
    rw [hW_symm v u]
  have hexpand :
      (∑ u, ∑ v, W u v * (x u - x v) ^ 2) =
        (∑ u, ∑ v, W u v * x u ^ 2) - 2 * (∑ u, ∑ v, W u v * x u * x v) +
          (∑ u, ∑ v, W u v * x v ^ 2) := by
    have hinner :
        ∀ u : V,
          ∑ v, W u v * (x u - x v) ^ 2 =
            (∑ v, W u v * x u ^ 2) - 2 * (∑ v, W u v * x u * x v) +
              (∑ v, W u v * x v ^ 2) := by
      intro u
      have h1 :
          ∀ v : V,
            W u v * (x u - x v) ^ 2 =
              W u v * x u ^ 2 - 2 * (W u v * x u * x v) + W u v * x v ^ 2 := by
        intro v; ring
      simp_rw [h1]
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    simp_rw [hinner]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hL, hexpand, hswap]
  ring

/-- Universal non-negativity of the graph Laplacian quadratic form whenever edge weights are
symmetric and non-negative (`0 ≤ W u v`). -/
theorem graphLaplacian_quadForm_nonneg (W : V → V → ℝ)
    (hW_symm : ∀ u v, W u v = W v u) (hW_nonneg : ∀ u v, 0 ≤ W u v) (x : V → ℝ) :
    0 ≤ x ⬝ᵥ (graphLaplacian W *ᵥ x) := by
  rw [graphLaplacian_dirichlet_form W hW_symm x]
  apply mul_nonneg (by norm_num)
  apply Finset.sum_nonneg
  intro u _
  apply Finset.sum_nonneg
  intro v _
  exact mul_nonneg (hW_nonneg u v) (sq_nonneg (x u - x v))

/-- Mathlib `Matrix.PosSemidef` certification of `graphLaplacian W` for symmetric non-negative `W`. -/
theorem graphLaplacian_posSemidef (W : V → V → ℝ)
    (hW_symm : ∀ u v, W u v = W v u) (hW_nonneg : ∀ u v, 0 ≤ W u v) :
    (graphLaplacian W).PosSemidef := by
  rw [Matrix.posSemidef_iff_dotProduct_mulVec]
  refine ⟨?_, ?_⟩
  · simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using
      graphLaplacian_transpose W hW_symm
  · intro x
    simpa [star_trivial] using graphLaplacian_quadForm_nonneg W hW_symm hW_nonneg x

/-- Constant zero-mode orthogonal projector `J = (1 / |V|) 1 1ᵀ` on finite vertex set `V`. -/
noncomputable def constProj (V : Type*) [Fintype V] : Matrix V V ℝ :=
  Matrix.of fun _ _ => (1 : ℝ) / Fintype.card V

end GraphLaplacian

section ShiftedGreen

variable {V : Type*} [Fintype V]

/-- Symmetry of the constant projector `Jᵀ = J`. -/
theorem constProj_transpose : (constProj V)ᵀ = constProj V := by
  ext u v
  rfl

/-- Idempotency of the constant projector on any nonempty finite vertex set: `J * J = J`. -/
theorem constProj_mul_self [Nonempty V] : constProj V * constProj V = constProj V := by
  have hcard : (Fintype.card V : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  ext u v
  simp only [Matrix.mul_apply, constProj, Matrix.of_apply, Finset.sum_const, Finset.card_univ,
    nsmul_eq_mul]
  field_simp [hcard]

/-- The constant vector `1` is a fixed point of `constProj V`: `J *ᵥ 1 = 1`. -/
theorem constProj_mulVec_one [Nonempty V] :
    constProj V *ᵥ (fun _ => (1 : ℝ)) = fun _ => (1 : ℝ) := by
  have hcard : (Fintype.card V : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  ext u
  simp only [Matrix.mulVec, dotProduct, constProj, Matrix.of_apply, mul_one, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul]
  field_simp [hcard]

/-- For any matrix `L` annihilating the constant vector (`L *ᵥ 1 = 0`), `L * J = 0`. -/
theorem mul_constProj_eq_zero (L : Matrix V V ℝ) (hL_one : L *ᵥ (fun _ => (1 : ℝ)) = 0) :
    L * constProj V = 0 := by
  ext u v
  have hu : ∑ w, L u w = 0 := by
    have h := congrFun hL_one u
    simpa [Matrix.mulVec, dotProduct] using h
  simp only [Matrix.mul_apply, constProj, Matrix.of_apply, Matrix.zero_apply]
  rw [← Finset.sum_mul, hu, zero_mul]

/-- For any symmetric matrix `L` with `L *ᵥ 1 = 0`, `J * L = 0`. -/
theorem constProj_mul_eq_zero (L : Matrix V V ℝ)
    (hL_symm : Lᵀ = L) (hL_one : L *ᵥ (fun _ => (1 : ℝ)) = 0) :
    constProj V * L = 0 := by
  have h := congrArg Matrix.transpose (mul_constProj_eq_zero L hL_one)
  simpa [Matrix.transpose_mul, constProj_transpose, hL_symm] using h

/-- Exact shifted-Laplacian Moore–Penrose Green's identity (`B42` / `B45` `_solve_green_two_sites`):
for any symmetric `L` with `L *ᵥ 1 = 0` on nonempty `V`, if `A` is the inverse of the shifted
operator `L + J` (`(L + J) * A = 1`), then `G := A - J` satisfies all Moore–Penrose Green's
identities: `G * J = 0`, `J * G = 0`, `G *ᵥ 1 = 0`, `L * G = 1 - J`, `G * L = 1 - J`,
`Gᵀ = G`, `G * L * G = G`, and `L * G * L = L`. -/
theorem shiftedLaplacianGreen_identities [DecidableEq V] [Nonempty V] (L A : Matrix V V ℝ)
    (hL_symm : Lᵀ = L) (hL_one : L *ᵥ (fun _ => (1 : ℝ)) = 0)
    (hRA : (L + constProj V) * A = 1) :
    let J := constProj V
    let G := A - J
    G * J = 0 ∧
      J * G = 0 ∧
      G *ᵥ (fun _ => (1 : ℝ)) = 0 ∧
      L * G = 1 - J ∧
      G * L = 1 - J ∧
      Gᵀ = G ∧
      G * L * G = G ∧
      L * G * L = L := by
  intro J G
  have hLA : A * (L + J) = 1 := mul_eq_one_comm.mp hRA
  have hJJ : J * J = J := constProj_mul_self
  have hLJ : L * J = 0 := mul_constProj_eq_zero L hL_one
  have hJL : J * L = 0 := constProj_mul_eq_zero L hL_symm hL_one
  have hAJ : A * J = J := by
    calc
      A * J = A * (L * J + J * J) := by rw [hLJ, zero_add, hJJ]
      _ = A * ((L + J) * J) := by rw [Matrix.add_mul]
      _ = (A * (L + J)) * J := by rw [Matrix.mul_assoc]
      _ = J := by rw [hLA, Matrix.one_mul]
  have hJA : J * A = J := by
    calc
      J * A = (J * L + J * J) * A := by rw [hJL, zero_add, hJJ]
      _ = (J * (L + J)) * A := by rw [Matrix.mul_add]
      _ = J * ((L + J) * A) := by rw [Matrix.mul_assoc]
      _ = J := by rw [hRA, Matrix.mul_one]
  have hGJ : G * J = 0 := by
    show (A - J) * J = 0
    rw [Matrix.sub_mul, hAJ, hJJ, sub_self]
  have hJG : J * G = 0 := by
    show J * (A - J) = 0
    rw [Matrix.mul_sub, hJA, hJJ, sub_self]
  have hGone : G *ᵥ (fun _ => (1 : ℝ)) = 0 := by
    calc
      G *ᵥ (fun _ => (1 : ℝ)) = G *ᵥ (J *ᵥ (fun _ => (1 : ℝ))) := by rw [constProj_mulVec_one]
      _ = (G * J) *ᵥ (fun _ => (1 : ℝ)) := by rw [Matrix.mulVec_mulVec]
      _ = 0 := by rw [hGJ, Matrix.zero_mulVec]
  have hLG : L * G = 1 - J := by
    show L * (A - J) = 1 - J
    have hLA_sum : L * A + J * A = 1 := by simpa [Matrix.add_mul] using hRA
    rw [Matrix.mul_sub, hLJ, sub_zero]
    rw [hJA] at hLA_sum
    exact eq_sub_of_add_eq hLA_sum
  have hGL : G * L = 1 - J := by
    show (A - J) * L = 1 - J
    have hAL_sum : A * L + A * J = 1 := by simpa [Matrix.mul_add] using hLA
    rw [Matrix.sub_mul, hJL, sub_zero]
    rw [hAJ] at hAL_sum
    exact eq_sub_of_add_eq hAL_sum
  have hA_symm : Aᵀ = A := by
    have hLJ_symm : (L + J)ᵀ = L + J := by
      rw [Matrix.transpose_add, hL_symm, constProj_transpose]
    have hAT : Aᵀ * (L + J) = 1 := by
      have h := congrArg Matrix.transpose hRA
      rw [Matrix.transpose_mul, hLJ_symm, Matrix.transpose_one] at h
      exact h
    calc
      Aᵀ = Aᵀ * 1 := by rw [Matrix.mul_one]
      _ = Aᵀ * ((L + J) * A) := by rw [hRA]
      _ = (Aᵀ * (L + J)) * A := by rw [Matrix.mul_assoc]
      _ = A := by rw [hAT, Matrix.one_mul]
  have hG_symm : Gᵀ = G := by
    show (A - J)ᵀ = A - J
    rw [Matrix.transpose_sub, hA_symm, constProj_transpose]
  have hGLG : G * L * G = G := by
    rw [hGL, Matrix.sub_mul, Matrix.one_mul, hJG, sub_zero]
  have hLGL : L * G * L = L := by
    rw [hLG, Matrix.sub_mul, Matrix.one_mul, hJL, sub_zero]
  exact ⟨hGJ, hJG, hGone, hLG, hGL, hG_symm, hGLG, hLGL⟩

/-- The shifted-Laplacian Moore–Penrose Green's function `G = A - J` of any symmetric
positive-semidefinite zero-row-sum Laplacian `L` is itself positive semidefinite:
`x ⬝ᵥ (G *ᵥ x) = (G *ᵥ x) ⬝ᵥ (L *ᵥ (G *ᵥ x)) ≥ 0`. -/
theorem shiftedLaplacianGreen_quadForm_nonneg [DecidableEq V] [Nonempty V] (L A : Matrix V V ℝ)
    (hL_symm : Lᵀ = L) (hL_one : L *ᵥ (fun _ => (1 : ℝ)) = 0)
    (hL_psd : ∀ y : V → ℝ, 0 ≤ y ⬝ᵥ (L *ᵥ y))
    (hRA : (L + constProj V) * A = 1) (x : V → ℝ) :
    0 ≤ x ⬝ᵥ ((A - constProj V) *ᵥ x) := by
  have hid := shiftedLaplacianGreen_identities L A hL_symm hL_one hRA
  rcases hid with ⟨_, _, _, _, _, hG_symm, hGLG, _⟩
  let G := A - constProj V
  have hrewrite : x ⬝ᵥ (G *ᵥ x) = (G *ᵥ x) ⬝ᵥ (L *ᵥ (G *ᵥ x)) := by
    calc
      x ⬝ᵥ (G *ᵥ x) = x ⬝ᵥ ((G * L * G) *ᵥ x) := by rw [hGLG]
      _ = x ⬝ᵥ (G *ᵥ (L *ᵥ (G *ᵥ x))) := by
        rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
      _ = (Gᵀ *ᵥ x) ⬝ᵥ (L *ᵥ (G *ᵥ x)) := by
        rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
      _ = (G *ᵥ x) ⬝ᵥ (L *ᵥ (G *ᵥ x)) := by rw [hG_symm]
  rw [hrewrite]
  exact hL_psd (G *ᵥ x)

end ShiftedGreen

section EffectiveResistance

variable {V : Type*}

/-- Effective resistance `R_eff(u, v) = G(u, u) + G(v, v) - G(u, v) - G(v, u)` induced by a
Green's matrix `G : Matrix V V ℝ`. -/
def effResistance (G : Matrix V V ℝ) (u v : V) : ℝ :=
  G u u + G v v - G u v - G v u

/-- Symmetric form `R_eff(u, v) = G(u, u) + G(v, v) - 2 * G(u, v)` when `Gᵀ = G`. -/
theorem effResistance_eq_two (G : Matrix V V ℝ) (hG_symm : Gᵀ = G) (u v : V) :
    effResistance G u v = G u u + G v v - 2 * G u v := by
  have hvu : G v u = G u v := by
    have h := congrFun (congrFun hG_symm u) v
    simpa [Matrix.transpose_apply] using h
  unfold effResistance
  rw [hvu]
  ring

/-- Symmetry of effective resistance: `R_eff(u, v) = R_eff(v, u)`. -/
theorem effResistance_symm (G : Matrix V V ℝ) (u v : V) :
    effResistance G u v = effResistance G v u := by
  unfold effResistance
  ring

/-- Zero self-resistance: `R_eff(u, u) = 0`. -/
theorem effResistance_self (G : Matrix V V ℝ) (u : V) :
    effResistance G u u = 0 := by
  unfold effResistance
  ring

/-- Standard unit basis vector `e_u : V → ℝ` supported at vertex `u`. -/
def basisVec [DecidableEq V] (u : V) : V → ℝ :=
  Pi.single u (1 : ℝ)

/-- Elementary quadratic-form extraction on a two-point linear combination
`a • e_u + b • e_v`:
`(a • e_u + b • e_v) ⬝ᵥ (G *ᵥ (a • e_u + b • e_v)) = a² G(u,u) + a b (G(u,v) + G(v,u)) + b² G(v,v)`. -/
theorem twoPoint_quadForm [Fintype V] [DecidableEq V] (G : Matrix V V ℝ) (u v : V) (a b : ℝ) :
    (a • basisVec u + b • basisVec v) ⬝ᵥ
        (G *ᵥ (a • basisVec u + b • basisVec v)) =
      a ^ 2 * G u u + a * b * (G u v + G v u) + b ^ 2 * G v v := by
  have hmul :
      ∀ w : V, G *ᵥ basisVec w = fun i => G i w := by
    intro w
    ext i
    simp [basisVec, Matrix.mulVec, dotProduct, Pi.single_apply]
  have hdot :
      ∀ (w : V) (y : V → ℝ), basisVec w ⬝ᵥ y = y w := by
    intro w y
    simp [basisVec, dotProduct, Pi.single_apply]
  rw [Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_smul, hmul u, hmul v,
    add_dotProduct, smul_dotProduct, smul_dotProduct,
    dotProduct_add, dotProduct_add,
    dotProduct_smul, dotProduct_smul, dotProduct_smul, dotProduct_smul,
    hdot u, hdot u, hdot v, hdot v]
  simp only [smul_eq_mul]
  ring

/-- Dipole quadratic-form identity for effective resistance:
`effResistance G u v = (e_u - e_v) ⬝ᵥ (G *ᵥ (e_u - e_v))`. -/
theorem effResistance_eq_dipole_quadForm [Fintype V] [DecidableEq V] (G : Matrix V V ℝ) (u v : V) :
    effResistance G u v =
      (basisVec u - basisVec v) ⬝ᵥ (G *ᵥ (basisVec u - basisVec v)) := by
  have hvec :
      (basisVec u - basisVec v) =
        (1 : ℝ) • basisVec u + (-1 : ℝ) • basisVec v := by
    ext i
    simp [sub_eq_add_neg]
  rw [hvec, twoPoint_quadForm]
  unfold effResistance
  ring

/-- Universal non-negativity of effective resistance for ANY positive-semidefinite matrix `G`:
`0 ≤ effResistance G u v`. -/
theorem effResistance_nonneg [Fintype V] [DecidableEq V] (G : Matrix V V ℝ)
    (hG_psd : ∀ x : V → ℝ, 0 ≤ x ⬝ᵥ (G *ᵥ x)) (u v : V) :
    0 ≤ effResistance G u v := by
  rw [effResistance_eq_dipole_quadForm]
  exact hG_psd (basisVec u - basisVec v)

/-- Universal diagonal non-negativity for ANY positive-semidefinite matrix `G`: `0 ≤ G u u`. -/
theorem psd_diag_nonneg [Fintype V] [DecidableEq V] (G : Matrix V V ℝ)
    (hG_psd : ∀ x : V → ℝ, 0 ≤ x ⬝ᵥ (G *ᵥ x)) (u : V) :
    0 ≤ G u u := by
  have h := twoPoint_quadForm G u u 1 0
  have h0 : 0 ≤ ((1 : ℝ) • basisVec u + (0 : ℝ) • basisVec u) ⬝ᵥ
      (G *ᵥ ((1 : ℝ) • basisVec u + (0 : ℝ) • basisVec u)) :=
    hG_psd _
  rw [h] at h0
  linarith

/-- Universal Cauchy–Schwarz inequality for ANY symmetric positive-semidefinite matrix `G`:
`(G u v) ^ 2 ≤ G u u * G v v`. -/
theorem psd_cauchy_schwarz [Fintype V] [DecidableEq V] (G : Matrix V V ℝ)
    (hG_symm : Gᵀ = G) (hG_psd : ∀ x : V → ℝ, 0 ≤ x ⬝ᵥ (G *ᵥ x)) (u v : V) :
    (G u v) ^ 2 ≤ G u u * G v v := by
  have hvu : G v u = G u v := by
    have h := congrFun (congrFun hG_symm u) v
    simpa [Matrix.transpose_apply] using h
  have hquad : ∀ a b : ℝ, 0 ≤ a ^ 2 * G u u + 2 * a * b * G u v + b ^ 2 * G v v := by
    intro a b
    have h := hG_psd (a • basisVec u + b • basisVec v)
    rw [twoPoint_quadForm, hvu] at h
    linarith
  have huu : 0 ≤ G u u := psd_diag_nonneg G hG_psd u
  by_cases hpos : 0 < G u u
  · have h := hquad (G u v) (-G u u)
    have hfac :
        (G u v) ^ 2 * G u u + 2 * G u v * (-G u u) * G u v + (-G u u) ^ 2 * G v v =
          G u u * (G u u * G v v - (G u v) ^ 2) := by
      ring
    rw [hfac] at h
    have hdiff : 0 ≤ G u u * G v v - (G u v) ^ 2 := nonneg_of_mul_nonneg_right h hpos
    linarith
  · have hzero : G u u = 0 := le_antisymm (not_lt.mp hpos) huu
    have huv_zero : G u v = 0 := by
      by_contra hne
      have h := hquad (-(G v v + 1) / (2 * G u v)) 1
      rw [hzero] at h
      have h2ne : 2 * G u v ≠ 0 := mul_ne_zero two_ne_zero hne
      have hsimp :
          (-(G v v + 1) / (2 * G u v)) ^ 2 * 0 +
              2 * (-(G v v + 1) / (2 * G u v)) * 1 * G u v + 1 ^ 2 * G v v = -1 := by
        field_simp [h2ne]
        ring
      linarith
    rw [hzero, huv_zero]
    norm_num

/-- End-to-end effective-resistance non-negativity for the shifted-Laplacian Moore–Penrose
Green's function `G = (graphLaplacian W + J)⁻¹ - J` of any weighted graph with symmetric
non-negative edge weights `W` (`B42` / `B45`). -/
theorem graphLaplacian_green_effResistance_nonneg [Fintype V] [DecidableEq V] [Nonempty V]
    (W : V → V → ℝ) (A : Matrix V V ℝ)
    (hW_symm : ∀ u v, W u v = W v u) (hW_nonneg : ∀ u v, 0 ≤ W u v)
    (hRA : (graphLaplacian W + constProj V) * A = 1) (u v : V) :
    0 ≤ effResistance (A - constProj V) u v :=
  effResistance_nonneg (A - constProj V)
    (shiftedLaplacianGreen_quadForm_nonneg (graphLaplacian W) A
      (graphLaplacian_transpose W hW_symm)
      (graphLaplacian_mulVec_one W)
      (graphLaplacian_quadForm_nonneg W hW_symm hW_nonneg)
      hRA)
    u v

end EffectiveResistance

end Section1GraphLaplacianAndGreen

/-! ## 2. Exact Discrete DeGrand–Toussaint Magnetic-Monopole Integrality, Closed-3-Manifold Charge Neutrality, & 4D Worldline Conservation (`∂₃* m = 0` / `div₄ m = 0`, `B05` / `B45`) -/

section Section2DeGrandToussaintMonopoles

variable {E P C H : Type*}

/-- Discrete coboundary 2-cell plaquette flux `θ_p = (d₁ A)_p = ∑_e d₁(p, e) A_e`. -/
def plaqFlux [Fintype E] (d1 : P → E → ℤ) (A : E → ℝ) (p : P) : ℝ :=
  ∑ e, (d1 p e : ℝ) * A e

/-- DeGrand–Toussaint wrapped plaquette angle `θ̄_p = θ_p - 2π k_p` (subtracting integer Dirac
string sheets `k_p ∈ ℤ`). -/
noncomputable def wrappedFlux (θ : P → ℝ) (k : P → ℤ) (p : P) : ℝ :=
  θ p - (2 * Real.pi) * (k p : ℝ)

/-- Real-valued DeGrand–Toussaint magnetic monopole charge inside 3-cell `c`:
`m_c = (1 / 2π) ∑_p d₂(c, p) θ̄_p`. -/
noncomputable def monopoleCharge [Fintype P] (d2 : C → P → ℤ) (θ : P → ℝ) (k : P → ℤ) (c : C) : ℝ :=
  (∑ p, (d2 c p : ℝ) * wrappedFlux θ k p) / (2 * Real.pi)

/-- Purely integer Dirac-string divergence inside 3-cell `c`: `m_c^ℤ = - ∑_p d₂(c, p) k_p`. -/
def intMonopole [Fintype P] (d2 : C → P → ℤ) (k : P → ℤ) (c : C) : ℤ :=
  -(∑ p, d2 c p * k p)

/-- Universal discrete Bianchi identity (`d₂ ∘ d₁ = 0`):
if `∀ c e, ∑ p, d₂(c, p) d₁(p, e) = 0`, then the coboundary sum of `plaqFlux d1 A` around every
3-cell `c` vanishes identically. -/
theorem discrete_bianchi [Fintype E] [Fintype P] (d1 : P → E → ℤ) (d2 : C → P → ℤ)
    (hchain21 : ∀ c e, ∑ p, d2 c p * d1 p e = 0) (A : E → ℝ) (c : C) :
    ∑ p, (d2 c p : ℝ) * plaqFlux d1 A p = 0 := by
  unfold plaqFlux
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_eq_zero
  intro e _
  have h0 : ∑ p, (d2 c p : ℝ) * (d1 p e : ℝ) = 0 := by
    exact_mod_cast hchain21 c e
  calc
    ∑ p, (d2 c p : ℝ) * ((d1 p e : ℝ) * A e)
        = (∑ p, (d2 c p : ℝ) * (d1 p e : ℝ)) * A e := by
          rw [Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro p _
          ring
    _ = 0 := by rw [h0, zero_mul]

/-- Exact DeGrand–Toussaint magnetic-monopole integrality (`B05` / `B45`):
whenever discrete Bianchi holds for `θ` on 3-cell `c` (`∑ p, d₂(c, p) θ_p = 0`), the monopole
charge equals the exact negative integer Dirac-string divergence `-((∑ p, d₂(c, p) k_p : ℤ) : ℝ)`. -/
theorem monopoleCharge_eq_int [Fintype P] (d2 : C → P → ℤ) (θ : P → ℝ) (k : P → ℤ) (c : C)
    (hbianchi : ∑ p, (d2 c p : ℝ) * θ p = 0) :
    monopoleCharge d2 θ k c = -((∑ p, d2 c p * k p : ℤ) : ℝ) := by
  unfold monopoleCharge wrappedFlux
  have h2pi : (2 * Real.pi : ℝ) ≠ 0 := mul_ne_zero two_ne_zero Real.pi_ne_zero
  have hsum :
      ∑ p, (d2 c p : ℝ) * (θ p - 2 * Real.pi * (k p : ℝ)) =
        (∑ p, (d2 c p : ℝ) * θ p) - (2 * Real.pi) * ∑ p, (d2 c p : ℝ) * (k p : ℝ) := by
    have hterm :
        ∀ p : P,
          (d2 c p : ℝ) * (θ p - 2 * Real.pi * (k p : ℝ)) =
            (d2 c p : ℝ) * θ p - (2 * Real.pi) * ((d2 c p : ℝ) * (k p : ℝ)) := by
      intro p; ring
    simp_rw [hterm]
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hsum, hbianchi, zero_sub, neg_div, mul_div_cancel_left₀ _ h2pi]
  push_cast
  rfl

/-- Exact DeGrand–Toussaint integrality expressed via `intMonopole`. -/
theorem monopoleCharge_eq_intMonopole [Fintype P] (d2 : C → P → ℤ) (θ : P → ℝ) (k : P → ℤ) (c : C)
    (hbianchi : ∑ p, (d2 c p : ℝ) * θ p = 0) :
    monopoleCharge d2 θ k c = (intMonopole d2 k c : ℝ) := by
  rw [monopoleCharge_eq_int d2 θ k c hbianchi]
  simp [intMonopole]

/-- End-to-end DeGrand–Toussaint integrality directly from a link gauge field `A : E → ℝ` and the
chain-complex identity `∂₂ ∘ ∂₃ = 0`. -/
theorem monopoleCharge_of_plaqFlux_eq_int [Fintype E] [Fintype P]
    (d1 : P → E → ℤ) (d2 : C → P → ℤ)
    (hchain21 : ∀ c e, ∑ p, d2 c p * d1 p e = 0) (A : E → ℝ) (k : P → ℤ) (c : C) :
    monopoleCharge d2 (plaqFlux d1 A) k c = -((∑ p, d2 c p * k p : ℤ) : ℝ) :=
  monopoleCharge_eq_int d2 (plaqFlux d1 A) k c (discrete_bianchi d1 d2 hchain21 A c)

/-- Closed oriented 3-manifold total integer monopole neutrality (`B05` / `B45`):
if every 2-face `p` is shared with opposite orientations by its incident 3-cells (`∑ c, d₂(c, p) = 0`),
then the total integer monopole charge vanishes identically: `∑ c, intMonopole d2 k c = 0`. -/
theorem intMonopole_sum_zero [Fintype P] [Fintype C] (d2 : C → P → ℤ)
    (hclosed : ∀ p, ∑ c, d2 c p = 0) (k : P → ℤ) :
    ∑ c, intMonopole d2 k c = 0 := by
  unfold intMonopole
  rw [Finset.sum_neg_distrib, Finset.sum_comm]
  have hzero : ∑ p, ∑ c, d2 c p * k p = 0 := by
    apply Finset.sum_eq_zero
    intro p _
    rw [← Finset.sum_mul, hclosed p, zero_mul]
  rw [hzero, neg_zero]

/-- Closed oriented 3-manifold total real monopole neutrality (`B05` / `B45`):
if every 2-face `p` has `∑ c, d₂(c, p) = 0`, then `∑ c, monopoleCharge d2 θ k c = 0` identically
for arbitrary plaquette angles `θ` and Dirac sheets `k`. -/
theorem monopoleCharge_sum_zero [Fintype P] [Fintype C] (d2 : C → P → ℤ)
    (hclosed : ∀ p, ∑ c, d2 c p = 0) (θ : P → ℝ) (k : P → ℤ) :
    ∑ c, monopoleCharge d2 θ k c = 0 := by
  unfold monopoleCharge
  rw [← Finset.sum_div, Finset.sum_comm]
  have hzero : ∑ p, ∑ c, (d2 c p : ℝ) * wrappedFlux θ k p = 0 := by
    apply Finset.sum_eq_zero
    intro p _
    have hc : ∑ c, (d2 c p : ℝ) = 0 := by exact_mod_cast hclosed p
    rw [← Finset.sum_mul, hc, zero_mul]
  rw [hzero, zero_div]

/-- Exact 4D discrete integer monopole worldline conservation (`∂₃* m = 0` / `div₄ m = 0`):
if `∀ h p, ∑ c, d₃(h, c) d₂(c, p) = 0` (`∂₃ ∘ ∂₄ = 0`), then every 4-cell `h` has zero net
monopole worldline divergence `∑ c, d₃(h, c) * intMonopole d2 k c = 0`. -/
theorem intMonopole_div4_zero [Fintype P] [Fintype C] (d2 : C → P → ℤ) (d3 : H → C → ℤ)
    (hchain32 : ∀ h p, ∑ c, d3 h c * d2 c p = 0) (k : P → ℤ) (h : H) :
    ∑ c, d3 h c * intMonopole d2 k c = 0 := by
  unfold intMonopole
  have hrewrite :
      ∑ c, d3 h c * -(∑ p, d2 c p * k p) = -(∑ p, (∑ c, d3 h c * d2 c p) * k p) := by
    simp_rw [mul_neg, Finset.sum_neg_distrib, Finset.mul_sum]
    rw [Finset.sum_comm]
    congr 1
    apply Finset.sum_congr rfl
    intro p _
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro c _
    ring
  rw [hrewrite]
  have hzero : ∑ p, (∑ c, d3 h c * d2 c p) * k p = 0 := by
    apply Finset.sum_eq_zero
    intro p _
    rw [hchain32 h p, zero_mul]
  rw [hzero, neg_zero]

/-- Exact 4D discrete real monopole worldline conservation (`∂₃* m = 0` / `div₄ m = 0`, `B05`/`B45`):
if `∀ h p, ∑ c, d₃(h, c) d₂(c, p) = 0` (`∂₃ ∘ ∂₄ = 0`), then for EVERY 4-cell `h`,
`∑ c, (d₃(h, c) : ℝ) * monopoleCharge d2 θ k c = 0` (magnetic monopole worldlines are strictly
closed loops with no endpoints in 4D). -/
theorem monopole_div4_zero [Fintype P] [Fintype C] (d2 : C → P → ℤ) (d3 : H → C → ℤ)
    (hchain32 : ∀ h p, ∑ c, d3 h c * d2 c p = 0) (θ : P → ℝ) (k : P → ℤ) (h : H) :
    ∑ c, (d3 h c : ℝ) * monopoleCharge d2 θ k c = 0 := by
  unfold monopoleCharge
  have hpull :
      ∑ c, (d3 h c : ℝ) * ((∑ p, (d2 c p : ℝ) * wrappedFlux θ k p) / (2 * Real.pi)) =
        (∑ p, (∑ c, (d3 h c : ℝ) * (d2 c p : ℝ)) * wrappedFlux θ k p) / (2 * Real.pi) := by
    simp_rw [← mul_div_assoc, ← Finset.sum_div]
    congr 1
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro p _
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro c _
    ring
  rw [hpull]
  have hzero : ∑ p, (∑ c, (d3 h c : ℝ) * (d2 c p : ℝ)) * wrappedFlux θ k p = 0 := by
    apply Finset.sum_eq_zero
    intro p _
    have hc : ∑ c, (d3 h c : ℝ) * (d2 c p : ℝ) = 0 := by exact_mod_cast hchain32 h p
    rw [hc, zero_mul]
  rw [hzero, zero_div]

end Section2DeGrandToussaintMonopoles

/-! ## 3. Exact 3D Pachner-Move (`2 ↔ 3` & `1 ↔ 4`) Euler-Characteristic, Closed-Manifold `F = 2T`, & Kähler–Dirac Chiral-Balance Invariance (`B07` / `B35` / `B39` / `B43`) -/

section Section3Pachner3D

/-- Simplex counts `(V, E, F, T)` (0-, 1-, 2-, and 3-simplices) of a 3-dimensional simplicial
complex. -/
structure SimplexCounts3 where
  V : ℤ
  E : ℤ
  F : ℤ
  T : ℤ
  deriving DecidableEq, Repr

/-- 3D Euler characteristic `χ = V - E + F - T`. -/
def eulerChi3 (s : SimplexCounts3) : ℤ :=
  s.V - s.E + s.F - s.T

/-- Positive-chirality (even-degree) Kähler–Dirac sector dimension `n_+ = V + F` (0- and 2-simplices). -/
def nPos3 (s : SimplexCounts3) : ℤ :=
  s.V + s.F

/-- Negative-chirality (odd-degree) Kähler–Dirac sector dimension `n_- = E + T` (1- and 3-simplices). -/
def nNeg3 (s : SimplexCounts3) : ℤ :=
  s.E + s.T

/-- The four elementary 3D bistellar Pachner moves: `2 → 3`, `3 → 2`, `1 → 4`, and `4 → 1`. -/
inductive Pachner3Move
  | m23
  | m32
  | m14
  | m41
  deriving DecidableEq, Repr

/-- Exact simplex-count update of a 3D Pachner move:
- `m23`: `(0, +1, +2, +1)`
- `m32`: `(0, -1, -2, -1)`
- `m14`: `(+1, +4, +6, +3)`
- `m41`: `(-1, -4, -6, -3)` -/
def applyPachner3 (s : SimplexCounts3) : Pachner3Move → SimplexCounts3
  | .m23 => ⟨s.V, s.E + 1, s.F + 2, s.T + 1⟩
  | .m32 => ⟨s.V, s.E - 1, s.F - 2, s.T - 1⟩
  | .m14 => ⟨s.V + 1, s.E + 4, s.F + 6, s.T + 3⟩
  | .m41 => ⟨s.V - 1, s.E - 4, s.F - 6, s.T - 3⟩

/-- Sequential application of a finite list of 3D Pachner moves. -/
def applyPachner3List (s : SimplexCounts3) : List Pachner3Move → SimplexCounts3
  | [] => s
  | m :: ms => applyPachner3List (applyPachner3 s m) ms

/-- Exact Kähler–Dirac chiral index identity: `n_+ - n_- = χ`. -/
theorem nPos3_sub_nNeg3_eq_eulerChi3 (s : SimplexCounts3) :
    nPos3 s - nNeg3 s = eulerChi3 s := by
  unfold nPos3 nNeg3 eulerChi3
  ring

/-- Kähler–Dirac chiral sector squareness (`n_+ = n_-`) holds if and only if `χ = 0`. -/
theorem chiral_balance_iff_eulerChi3_zero (s : SimplexCounts3) :
    nPos3 s = nNeg3 s ↔ eulerChi3 s = 0 := by
  rw [← sub_eq_zero, nPos3_sub_nNeg3_eq_eulerChi3]

/-- Exact 3D Euler-characteristic invariance under every elementary Pachner move. -/
theorem applyPachner3_eulerChi3 (s : SimplexCounts3) (m : Pachner3Move) :
    eulerChi3 (applyPachner3 s m) = eulerChi3 s := by
  cases m <;> simp [applyPachner3, eulerChi3] <;> ring

/-- Exact 3D Euler-characteristic invariance under ANY finite sequence of `2 ↔ 3` and `1 ↔ 4`
Pachner moves (`B07` / `B35` / `B39` / `B43`). -/
theorem applyPachner3List_eulerChi3 (s : SimplexCounts3) (ms : List Pachner3Move) :
    eulerChi3 (applyPachner3List s ms) = eulerChi3 s := by
  induction ms generalizing s with
  | nil => rfl
  | cons m ms ih =>
    simpa [applyPachner3List, applyPachner3_eulerChi3] using ih (applyPachner3 s m)

/-- Exact `2 → 3` followed by `3 → 2` inverse identity. -/
theorem applyPachner3_m23_m32 (s : SimplexCounts3) :
    applyPachner3 (applyPachner3 s .m23) .m32 = s := by
  cases s
  simp [applyPachner3]

/-- Exact `3 → 2` followed by `2 → 3` inverse identity. -/
theorem applyPachner3_m32_m23 (s : SimplexCounts3) :
    applyPachner3 (applyPachner3 s .m32) .m23 = s := by
  cases s
  simp [applyPachner3]

/-- Exact `1 → 4` followed by `4 → 1` inverse identity. -/
theorem applyPachner3_m14_m41 (s : SimplexCounts3) :
    applyPachner3 (applyPachner3 s .m14) .m41 = s := by
  cases s
  simp [applyPachner3]

/-- Exact `4 → 1` followed by `1 → 4` inverse identity. -/
theorem applyPachner3_m41_m14 (s : SimplexCounts3) :
    applyPachner3 (applyPachner3 s .m41) .m14 = s := by
  cases s
  simp [applyPachner3]

/-- Exact invariance of the closed-3-manifold face-tetrahedron excess `F - 2T` under every
elementary 3D Pachner move. -/
theorem applyPachner3_F_sub_two_T (s : SimplexCounts3) (m : Pachner3Move) :
    (applyPachner3 s m).F - 2 * (applyPachner3 s m).T = s.F - 2 * s.T := by
  cases m <;> simp [applyPachner3] <;> ring

/-- Exact invariance of `F - 2T` under any finite list of 3D Pachner moves. -/
theorem applyPachner3List_F_sub_two_T (s : SimplexCounts3) (ms : List Pachner3Move) :
    (applyPachner3List s ms).F - 2 * (applyPachner3List s ms).T = s.F - 2 * s.T := by
  induction ms generalizing s with
  | nil => rfl
  | cons m ms ih =>
    simpa [applyPachner3List, applyPachner3_F_sub_two_T] using ih (applyPachner3 s m)

/-- Exact closed-3-manifold `F = 2T` invariance under ANY finite sequence of 3D Pachner moves. -/
theorem applyPachner3List_closed_F_eq_two_T (s : SimplexCounts3) (ms : List Pachner3Move)
    (hclosed : s.F = 2 * s.T) :
    (applyPachner3List s ms).F = 2 * (applyPachner3List s ms).T := by
  have h := applyPachner3List_F_sub_two_T s ms
  linarith

/-- Dehn–Sommerville reduction on closed 3-manifolds (`F = 2T`): `χ = 0` iff `V + T = E`. -/
theorem closed_eulerChi3_zero_iff (s : SimplexCounts3) (hclosed : s.F = 2 * s.T) :
    eulerChi3 s = 0 ↔ s.V + s.T = s.E := by
  unfold eulerChi3
  omega

/-- Exact Kähler–Dirac chiral squareness `nPos3 = nNeg3` invariance under any finite sequence of
3D Pachner moves (`B07` / `B35` / `B39` / `B43`), preserving balanced chiral sectors (`|Pos| = |Neg|`)
across arbitrary 3D triangulation refinements and bistellar fluctuations! -/
theorem applyPachner3List_chiral_balance (s : SimplexCounts3) (ms : List Pachner3Move)
    (hbal : nPos3 s = nNeg3 s) :
    nPos3 (applyPachner3List s ms) = nNeg3 (applyPachner3List s ms) := by
  rw [chiral_balance_iff_eulerChi3_zero, applyPachner3List_eulerChi3,
    ← chiral_balance_iff_eulerChi3_zero]
  exact hbal

/-- Corollary: every `χ = 0` closed 3-manifold retains exact Kähler–Dirac chiral balance
`nPos3 = nNeg3` (and closedness `F = 2T`) after ANY finite sequence of `2 ↔ 3` and `1 ↔ 4`
Pachner moves. -/
theorem applyPachner3List_closed_chi_zero_chiral_balance (s : SimplexCounts3)
    (ms : List Pachner3Move) (hclosed : s.F = 2 * s.T) (hchi : eulerChi3 s = 0) :
    nPos3 (applyPachner3List s ms) = nNeg3 (applyPachner3List s ms) ∧
      (applyPachner3List s ms).F = 2 * (applyPachner3List s ms).T := by
  refine ⟨?_, applyPachner3List_closed_F_eq_two_T s ms hclosed⟩
  exact applyPachner3List_chiral_balance s ms ((chiral_balance_iff_eulerChi3_zero s).mpr hchi)

end Section3Pachner3D

/-! ## 4. Universal Multi-Flavor `N_f` Non-Abelian `SU(N)` `β₀ = 0` Induced Gauge Action Positivity, Gauge Invariance, & Strict `N_f`-Amplified `ℤ_3`/`ℤ_2` Center Breaking (`B46`) -/

section Section4MultiFlavorCenterAndInducedAction

open LatticeGaugeCenter

/-- Strict positivity of `|det(D_t(P, m))|²` for EVERY unit-modulus Polyakov phase `P`
(`P * star P = 1`) and EVERY nonzero real mass `m ≠ 0`. -/
theorem temporalDiracT4_det_sq_pos (P : ℂ) (m : ℝ) (hP : P * star P = 1) (hm : m ≠ 0) :
    0 < Complex.normSq (temporalDiracT4 P m).det := by
  rw [temporalDiracT4_det_sq_formula P m hP]
  have hnorm : P.re ^ 2 + P.im ^ 2 = 1 := by
    have hre := congrArg Complex.re hP
    simp only [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im,
      Complex.one_re] at hre
    linarith
  have hre_ge : -1 ≤ P.re := by nlinarith [sq_nonneg P.im]
  have hm2 : 0 < m ^ 2 := sq_pos_of_ne_zero hm
  have hm4 : 0 ≤ m ^ 4 := by positivity
  have hbase : 0 < 8 * m ^ 4 + 8 * m ^ 2 + P.re + 1 := by linarith
  positivity

/-- Multi-flavor `N_f` log-weight center-breaking ratio on `S¹(T = 4)`:
`ΔS_eff(P; m, N_f) = N_f * log(|det(D_t(1, m))|² / |det(D_t(P, m))|²)`. -/
noncomputable def multiflavorLogRatio (P : ℂ) (m : ℝ) (N_f : ℕ) : ℝ :=
  (N_f : ℝ) *
    Real.log (Complex.normSq (temporalDiracT4 1 m).det /
      Complex.normSq (temporalDiracT4 P m).det)

/-- Exact identity equating `log((|det(1)|²)^N_f / (|det(P)|²)^N_f)` with `multiflavorLogRatio`. -/
theorem multiflavorLogRatio_eq_log_pow_ratio (P : ℂ) (m : ℝ) (N_f : ℕ) :
    Real.log ((Complex.normSq (temporalDiracT4 1 m).det) ^ N_f /
        (Complex.normSq (temporalDiracT4 P m).det) ^ N_f) =
      multiflavorLogRatio P m N_f := by
  rw [← div_pow, Real.log_pow]
  rfl

/-- Strict positivity of the single-flavor log-ratio `log(|det(1)|² / |det(P)|²)` for every
unit-modulus `P ≠ 1` and every `m ≠ 0`. -/
theorem singleflavor_logRatio_pos (P : ℂ) (m : ℝ)
    (hP : P * star P = 1) (hne : P ≠ 1) (hm : m ≠ 0) :
    0 < Real.log (Complex.normSq (temporalDiracT4 1 m).det /
      Complex.normSq (temporalDiracT4 P m).det) := by
  have hposP : 0 < Complex.normSq (temporalDiracT4 P m).det :=
    temporalDiracT4_det_sq_pos P m hP hm
  have hgt : Complex.normSq (temporalDiracT4 P m).det <
      Complex.normSq (temporalDiracT4 1 m).det :=
    temporalDiracT4_real_positive_strict_max P m hP hne
  have hratio :
      1 < Complex.normSq (temporalDiracT4 1 m).det / Complex.normSq (temporalDiracT4 P m).det :=
    (one_lt_div hposP).mpr hgt
  exact Real.log_pos hratio

/-- Universal multi-flavor `N_f` strict maximality of the real-positive Polyakov sector `P = 1`
on `S¹(T = 4)` (`B46`): for EVERY `N_f ≥ 1`, EVERY nonzero real mass `m ≠ 0`, and EVERY
unit-modulus Polyakov phase `P ≠ 1`,
`(|det(1)|²)^N_f > (|det(P)|²)^N_f` AND `0 < multiflavorLogRatio P m N_f`. -/
theorem multiflavor_temporalDiracT4_strict_max (P : ℂ) (m : ℝ) (N_f : ℕ)
    (hP : P * star P = 1) (hne : P ≠ 1) (hm : m ≠ 0) (hNf : 1 ≤ N_f) :
    (Complex.normSq (temporalDiracT4 P m).det) ^ N_f <
        (Complex.normSq (temporalDiracT4 1 m).det) ^ N_f ∧
      0 < multiflavorLogRatio P m N_f := by
  have hgt : Complex.normSq (temporalDiracT4 P m).det <
      Complex.normSq (temporalDiracT4 1 m).det :=
    temporalDiracT4_real_positive_strict_max P m hP hne
  have hnonneg : 0 ≤ Complex.normSq (temporalDiracT4 P m).det := Complex.normSq_nonneg _
  have hNf_ne : N_f ≠ 0 := Nat.ne_of_gt hNf
  have hNf_pos : (0 : ℝ) < (N_f : ℝ) := Nat.cast_pos.mpr hNf
  refine ⟨pow_lt_pow_left₀ hgt hnonneg hNf_ne, ?_⟩
  exact mul_pos hNf_pos (singleflavor_logRatio_pos P m hP hne hm)

/-- Universal strict monotonicity in `N_f` of the multi-flavor center-breaking log-ratio
`N_f * log(|det(1)|² / |det(P)|²)` for EVERY unit-modulus `P ≠ 1` and `m ≠ 0` (`B46`). -/
theorem multiflavor_logRatio_strictMono (P : ℂ) (m : ℝ)
    (hP : P * star P = 1) (hne : P ≠ 1) (hm : m ≠ 0) :
    StrictMono (multiflavorLogRatio P m) := by
  intro N₁ N₂ hlt
  have hlog : 0 < Real.log (Complex.normSq (temporalDiracT4 1 m).det /
      Complex.normSq (temporalDiracT4 P m).det) :=
    singleflavor_logRatio_pos P m hP hne hm
  have hcast : (N₁ : ℝ) < (N₂ : ℝ) := Nat.cast_lt.mpr hlt
  exact mul_lt_mul_of_pos_right hcast hlog

/-- Exact `N_f`-amplified `ℤ_3` center-symmetry breaking (`B46`): for ANY `ℤ_3` complex center
phase (`P * star P = 1`, `Re P = -1/2`, witnessed by `omega3Pos` and `omega3Neg`) and ANY `m ≠ 0`,
the `ℤ_3` log-ratio `multiflavorLogRatio P m N_f` is strictly positive for all `N_f ≥ 1` and
strictly increasing in `N_f`. -/
theorem multiflavor_z3_breaking_strict_mono (P : ℂ) (m : ℝ)
    (hP : P * star P = 1) (hre : P.re = -(1 / 2 : ℝ)) (hm : m ≠ 0) :
    StrictMono (multiflavorLogRatio P m) ∧
      ∀ N_f : ℕ, 1 ≤ N_f →
        (Complex.normSq (temporalDiracT4 P m).det) ^ N_f <
            (Complex.normSq (temporalDiracT4 1 m).det) ^ N_f ∧
          0 < multiflavorLogRatio P m N_f := by
  have hne : P ≠ 1 := by
    intro hEq
    have hre1 : P.re = 1 := by rw [hEq]; simp
    linarith
  exact ⟨multiflavor_logRatio_strictMono P m hP hne hm,
    fun N_f hNf => multiflavor_temporalDiracT4_strict_max P m N_f hP hne hm hNf⟩

/-- Explicit `ℤ_3` instantiation at `omega3Pos` and `omega3Neg` for any `m ≠ 0`. -/
theorem multiflavor_z3_omega3_strict_mono (m : ℝ) (hm : m ≠ 0) :
    StrictMono (multiflavorLogRatio omega3Pos m) ∧
      StrictMono (multiflavorLogRatio omega3Neg m) := by
  rcases omega3Pos_spec with ⟨_, hP1, hre1⟩
  rcases omega3Neg_spec with ⟨_, hP2, hre2⟩
  exact ⟨(multiflavor_z3_breaking_strict_mono omega3Pos m hP1 hre1 hm).1,
    (multiflavor_z3_breaking_strict_mono omega3Neg m hP2 hre2 hm).1⟩

/-- Exact `N_f`-amplified `ℤ_2` center-symmetry breaking (`B46`): for the anti-aligned `ℤ_2`
Polyakov phase `P = -1` and ANY `m ≠ 0`, the `ℤ_2` log-ratio `multiflavorLogRatio (-1) m N_f` is
strictly positive for all `N_f ≥ 1` and strictly increasing in `N_f`. -/
theorem multiflavor_z2_breaking_strict_mono (m : ℝ) (hm : m ≠ 0) :
    StrictMono (multiflavorLogRatio (-1) m) ∧
      ∀ N_f : ℕ, 1 ≤ N_f →
        (Complex.normSq (temporalDiracT4 (-1) m).det) ^ N_f <
            (Complex.normSq (temporalDiracT4 1 m).det) ^ N_f ∧
          0 < multiflavorLogRatio (-1) m N_f := by
  have hm1 : (-1 : ℂ) * star (-1 : ℂ) = 1 := by simp
  have hne : (-1 : ℂ) ≠ 1 := by norm_num
  exact ⟨multiflavor_logRatio_strictMono (-1) m hm1 hne hm,
    fun N_f hNf => multiflavor_temporalDiracT4_strict_max (-1) m N_f hm1 hne hm hNf⟩

section MultiColorBeta0Action

variable {Pos Neg : Type*} [Fintype Pos] [Fintype Neg] [DecidableEq Pos]

/-- Block-diagonal local `N`-color unitary gauge transformation matrix on site-color space
`S × Fin N` built from per-site `N × N` unitary matrices `g : S → M_N(ℂ)` (specializing to local
`SU(N)` / `U(N)` gauge transformations). -/
def blockDiagGauge {S : Type*} [DecidableEq S] {N : ℕ}
    (g : S → Matrix (Fin N) (Fin N) ℂ) :
    Matrix (S × Fin N) (S × Fin N) ℂ :=
  Matrix.of fun p q => if p.1 = q.1 then g p.1 p.2 q.2 else 0

/-- A local per-site `U(N)`/`SU(N)` gauge transformation induces a globally unitary block-diagonal
operator on site-color space `S × Fin N`. -/
theorem blockDiagGauge_isUnitary {S : Type*} [Fintype S] [DecidableEq S] {N : ℕ}
    (g : S → Matrix (Fin N) (Fin N) ℂ) (hg : ∀ x, IsUnitary (g x)) :
    IsUnitary (blockDiagGauge g) := by
  constructor
  · ext ⟨x, a⟩ ⟨y, b⟩
    simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, blockDiagGauge, Matrix.of_apply,
      Fintype.sum_prod_type, Matrix.one_apply, Prod.mk.injEq]
    by_cases hxy : x = y
    · subst hxy
      have hunit := congrFun (congrFun (hg x).1 a) b
      simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Matrix.one_apply] at hunit
      have hsum :
          ∑ z : S, ∑ c : Fin N,
              star (if z = x then g z c a else 0) * (if z = x then g z c b else 0) =
            ∑ c : Fin N, star (g x c a) * g x c b := by
        rw [Finset.sum_eq_single x]
        · simp
        · intro z _ hzx
          simp [hzx]
        · intro hx
          exact (hx (Finset.mem_univ x)).elim
      simpa [hsum] using hunit
    · simp only [hxy, false_and, ite_false]
      apply Finset.sum_eq_zero
      intro z _
      apply Finset.sum_eq_zero
      intro c _
      by_cases hzx : z = x
      · subst hzx
        simp [hxy]
      · simp [hzx]
  · ext ⟨x, a⟩ ⟨y, b⟩
    simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, blockDiagGauge, Matrix.of_apply,
      Fintype.sum_prod_type, Matrix.one_apply, Prod.mk.injEq]
    by_cases hxy : x = y
    · subst hxy
      have hunit := congrFun (congrFun (hg x).2 a) b
      simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Matrix.one_apply] at hunit
      have hsum :
          ∑ z : S, ∑ c : Fin N,
              (if x = z then g x a c else 0) * star (if x = z then g x b c else 0) =
            ∑ c : Fin N, g x a c * star (g x b c) := by
        rw [Finset.sum_eq_single x]
        · simp
        · intro z _ hzx
          simp [Ne.symm hzx]
        · intro hx
          exact (hx (Finset.mem_univ x)).elim
      simpa [hsum] using hunit
    · simp only [hxy, false_and, ite_false]
      apply Finset.sum_eq_zero
      intro z _
      apply Finset.sum_eq_zero
      intro c _
      by_cases hxz : x = z
      · subst hxz
        simp [Ne.symm hxy]
      · simp [hxz]

/-- Exact blockwise gauge-link action: conjugating the `N`-color Kähler–Dirac chiral block `B` by
`blockDiagGauge g_neg` and `(blockDiagGauge g_pos)ᴴ` transforms every `(y, x)` color sub-block by
the exact `SU(N)`/`U(N)` link transformation `g_neg(y) * B(y, x) * g_pos(x)ᴴ`. -/
theorem blockDiagGauge_mul_entry [DecidableEq Neg] {N : ℕ}
    (g_neg : Neg → Matrix (Fin N) (Fin N) ℂ)
    (g_pos : Pos → Matrix (Fin N) (Fin N) ℂ)
    (B : Matrix (Neg × Fin N) (Pos × Fin N) ℂ) (y : Neg) (x : Pos) (a b : Fin N) :
    (blockDiagGauge g_neg * B * (blockDiagGauge g_pos)ᴴ) (y, a) (x, b) =
      (g_neg y * Matrix.of (fun c d => B (y, c) (x, d)) * (g_pos x)ᴴ) a b := by
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, blockDiagGauge, Matrix.of_apply,
    Fintype.sum_prod_type]
  rw [Finset.sum_eq_single x]
  · simp only [ite_true]
    apply Finset.sum_congr rfl
    intro d _
    congr 1
    rw [Finset.sum_eq_single y]
    · simp
    · intro z _ hzy
      simp [Ne.symm hzy]
    · intro hy
      exact (hy (Finset.mem_univ y)).elim
  · intro w _ hwx
    apply Finset.sum_eq_zero
    intro d _
    simp [Ne.symm hwx]
  · intro hx
    exact (hx (Finset.mem_univ x)).elim

/-- Zero-bare-coupling (`β₀ = 0`) multi-flavor `N_f` induced `N`-color gauge effective action:
`S_eff[B] = -N_f * log Re det(Bᴴ B + m² I)`. -/
noncomputable def beta0InducedAction {N : ℕ}
    (B : Matrix (Neg × Fin N) (Pos × Fin N) ℂ) (m : ℝ) (N_f : ℕ) : ℝ :=
  -(N_f : ℝ) *
    Real.log ((Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix (Pos × Fin N) (Pos × Fin N) ℂ)).det).re

/-- Strict positivity and exact reality of `det(Bᴴ B + m² I)` for ANY `N`-color gauge link
configuration `B` and ANY `m ≠ 0` (`B46`, via `LatticeGaugeCenter.chiralSq_det_pos`). -/
theorem multiflavor_suN_beta0_det_pos {N : ℕ}
    (B : Matrix (Neg × Fin N) (Pos × Fin N) ℂ) (m : ℝ) (hm : m ≠ 0) :
    0 < ((Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix (Pos × Fin N) (Pos × Fin N) ℂ)).det).re ∧
      ((Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix (Pos × Fin N) (Pos × Fin N) ℂ)).det).im = 0 :=
  chiralSq_det_pos B m hm

/-- Exact positivity and algebraic recovery of the `β₀ = 0` multi-flavor Boltzmann weight:
`exp(-S_eff[B]) = (Re det(Bᴴ B + m² I)) ^ N_f > 0` for all `N`-color gauge configurations `B`
and `m ≠ 0`. -/
theorem multiflavor_suN_beta0_boltzmann_pos {N : ℕ}
    (B : Matrix (Neg × Fin N) (Pos × Fin N) ℂ) (m : ℝ) (hm : m ≠ 0) (N_f : ℕ) :
    Real.exp (-beta0InducedAction B m N_f) =
        (((Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix (Pos × Fin N) (Pos × Fin N) ℂ)).det).re) ^ N_f ∧
      0 < Real.exp (-beta0InducedAction B m N_f) := by
  have hdet_pos :
      0 < ((Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix (Pos × Fin N) (Pos × Fin N) ℂ)).det).re :=
    (multiflavor_suN_beta0_det_pos B m hm).1
  have hexp :
      Real.exp (-beta0InducedAction B m N_f) =
        (((Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix (Pos × Fin N) (Pos × Fin N) ℂ)).det).re) ^
          N_f := by
    unfold beta0InducedAction
    rw [← neg_mul, neg_neg, ← Real.log_pow, Real.exp_log (pow_pos hdet_pos N_f)]
  exact ⟨hexp, hexp ▸ pow_pos hdet_pos N_f⟩

/-- Universal local `SU(N)`/`U(N)` gauge invariance of the `β₀ = 0` multi-flavor induced gauge
action `S_eff[U] = -N_f * log Re det(B(U)ᴴ B(U) + m² I)` (`B46`): invariant under arbitrary local
per-site unitary `N × N` color transformations `g_neg`, `g_pos` acting on `B(U)` via
`blockDiagGauge g_neg * B * (blockDiagGauge g_pos)ᴴ`. -/
theorem multiflavor_suN_beta0_action_gauge_invariant [DecidableEq Neg] {N : ℕ}
    (B : Matrix (Neg × Fin N) (Pos × Fin N) ℂ)
    (g_neg : Neg → Matrix (Fin N) (Fin N) ℂ)
    (g_pos : Pos → Matrix (Fin N) (Fin N) ℂ)
    (hgn : ∀ y, IsUnitary (g_neg y))
    (hgp : ∀ x, IsUnitary (g_pos x))
    (m : ℝ) (N_f : ℕ) :
    beta0InducedAction (blockDiagGauge g_neg * B * (blockDiagGauge g_pos)ᴴ) m N_f =
      beta0InducedAction B m N_f :=
  multiflavor_effective_action_gauge_invariant B
    (blockDiagGauge g_neg) (blockDiagGauge g_pos)
    (blockDiagGauge_isUnitary g_neg hgn)
    (blockDiagGauge_isUnitary g_pos hgp)
    m N_f

end MultiColorBeta0Action

end Section4MultiFlavorCenterAndInducedAction

end SakharovGaugeAndGreen
end WolframGauge
