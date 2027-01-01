import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.Dimension.Free
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.LinearAlgebra.Quotient.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import WolframGauge.SusyHodgeDet

/-!
# Universal Discrete Hodge Decomposition, Poincaré Duality & Stokes Invariance, `1/N_c` Casimir / Induced-Stiffness Scaling Staircase, and Regge Deficit Convexity & Gauss–Bonnet Hub-Recoil Bounds (`B52`)

> **STATUS: PROVED** — All universal discrete Hodge decomposition, cohomology isomorphism,
> Discrete Euler–Poincaré, cochain-equivalence invariance, non-degenerate Poincaré duality,
> discrete Stokes / topological-charge invariance, `1/N_c` Casimir / asymptotic-freedom /
> induced-stiffness / strong-coupling scaling, and Regge deficit convexity / bias–variance /
> CV-disorder / 2D Gauss–Bonnet hub-recoil theorems below are proved with zero `sorry`,
> zero `native_decide`, and strictly standard Lean axioms (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Pillar 1 — Exact Discrete Hodge Decomposition Orthogonality, Harmonic Kernel
   Characterization, & Cohomology Isomorphism (`B08` / `B14` / `B20` / `B26`)**:
   - For arbitrary finite index types `A, B, C` and real coboundary matrices
     `d_prev : Matrix B A ℝ`, `d_next : Matrix C B ℝ` with `d_next * d_prev = 0`, we define
     `hodgeLap d_prev d_next := d_prev * d_prevᵀ + d_nextᵀ * d_next`, `exactSubmodule`,
     `coexactSubmodule`, `cocycleSubmodule`, and `harmonicSubmodule`.
   - We prove symmetry, exact quadratic-form factorization, positive semi-definiteness
     (`hodgeLap_posSemidef`), exact harmonic characterization (`harmonic_iff_closed_coclosed`),
     pairwise Euclidean orthogonality (`exact_orth_coexact`, `exact_orth_harmonic`,
     `coexact_orth_harmonic`), Pythagorean norm identity (`hodge_pythagoras`), uniqueness
     (`hodge_decomp_unique`), universal existence (`hodge_decomposition_exists`), unique harmonic
     representatives of cocycles (`cocycle_decomp_unique_harmonic`), the exact linear equivalence
     `harmonic_equiv_cohomology` with discrete cohomology, the Betti identity
     `betti_eq_finrank_cocycle_sub_exact`, and the **Discrete Euler–Poincaré Theorem**
     (`discrete_euler_poincare`) and Morse inequalities on `SusyHodgeDet.FiniteCochain3`.

2. **Pillar 2 — Discrete Cohomology Invariance, Non-Degenerate Poincaré Duality Pairing, &
   Stokes / Gauge-Invariant Bilinear Pairings (`B11` / `B14` / `B24`)**:
   - Exact invariance of cohomology dimension under arbitrary invertible cochain equivalences
     (`betti_invariant_under_cochain_iso`, `betti_invariant_under_square_conj`) and orthogonal
     Hodge-Laplacian conjugation (`hodgeLap_orthog_conj`).
   - For any non-degenerate bilinear pairing `B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ` between finite-dimensional
     real vector spaces, we prove `poincare_dual_equiv : H₁ ≃ₗ[ℝ] Module.Dual ℝ H₂`,
     exact Betti equality `poincare_betti_eq`, vanishing Euler characteristic on closed
     3-manifolds (`closed_3mfd_euler_zero`, `closed_3mfd_poincare_euler_zero`), and the direct
     bridge to `SusyHodgeDet.FiniteCochain3.kahler_dirac_sq_det_chi_zero`
     (`closed_3mfd_poincare_susy_hodge_det`).
   - Discrete Stokes / Leibniz integration-by-parts bilinear pairing invariance under exact
     coboundary shifts (`stokes_pairing_exact_zero`, `stokes_pairing_cohomology_invariant`,
     `stokes_pairing_both_cohomology_invariant`) and topological charge invariance
     (`topologicalCharge_cohomology_invariant`), plus well-defined descent to cohomology.

3. **Pillar 3 — Exact `1/N_c` Casimir, Asymptotic-Freedom, Strong-Coupling, & `N_f / N_c`
   Induced-Stiffness Scaling Inequalities (`B46` / `B50`)**:
   - Exact values, positivity, upper bounds, strict monotonicity, and Casimir ratio bounds for
     `casimirFund` and `casimirAdj`.
   - Exact one-loop asymptotic-freedom equivalence `0 < beta0OneLoop N N_f ↔ 2 * N_f < 11 * N`
     with `SU(2)` and `SU(3)` specializations.
   - Exact `1 / N_c` induced-stiffness staircase `U(1) > SU(2) > SU(3)`
     (`three_group_stiffness_staircase`) and constructive simultaneous separation windows
     (`three_group_separation_window_exists`, `three_group_su2_deconfined_su3_confined_window`).
   - Exact strong-coupling plaquette and string-tension hierarchies
     (`strongPlaq_three_group_hierarchy`, `strongStringTension_three_group_hierarchy`,
     `strongStringTension_strictMono_N`, `strongStringTension_diff_eq`).

4. **Pillar 4 — Exact Regge Deficit Convexity, Bias–Variance / CV Identity, & Gauss–Bonnet
   Hub-Recoil Lower Bounds (`B22` / `B26` / `B36` / `B47`)**:
   - Exact parallel-axis / bias–variance decomposition (`reggeHingeAction_bias_variance`),
     global mean minimizer (`reggeHingeAction_min_at_mean`, `reggeHingeAction_bias_lower_bound`),
     exact convex-combination identity, strict convexity (`reggeHingeAction_strictConvex`), and
     parallelogram law (`reggeHingeAction_parallelogram`).
   - Exact CV-disorder identity (`reggeHingeAction_cv_identity`) and upper bound
     (`cv_sq_le_reggeHingeAction_normalized`) proving that minimizing cap-free Regge hinge action
     directly suppresses the Imry–Ma disorder parameter `CV²`.
   - Exact 2D flat-torus zero characterization (`curvEnergy2D_eq_zero_iff_flat`), finite
     Cauchy–Schwarz (`finset_sq_sum_le_card_mul_sum_sq`), and exact **Gauss–Bonnet Dipole Recoil
     Bound** (`curvEnergy2D_hub_recoil_bound`, `curvEnergy2D_halo_recoil_lower_bound`,
     `curvEnergy2D_strict_gt_single_defect`, `curvEnergy2D_hub_recoil_eq_iff`).
-/

namespace WolframGauge
namespace ContinuumAndCohomology

open Matrix
open WolframGauge.SusyHodgeDet

/-! ## Pillar 1: Exact Discrete Hodge Decomposition, Harmonic Kernel Characterization, & Cohomology Isomorphism (`B08` / `B14` / `B20` / `B26`) -/

section Pillar1HodgeDecomposition

section EuclideanHelpers

variable {B C : Type*} [Fintype B] [Fintype C]

/-- Non-negativity of the standard Euclidean dot product `x ⬝ᵥ x` on `B → ℝ`. -/
theorem dotProduct_self_nonneg (x : B → ℝ) : 0 ≤ x ⬝ᵥ x := by
  simp only [dotProduct]
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

/-- Strict positive-definiteness of the Euclidean dot product: `x ⬝ᵥ x = 0 ↔ x = 0`. -/
theorem dotProduct_self_eq_zero_iff (x : B → ℝ) : x ⬝ᵥ x = 0 ↔ x = 0 := by
  constructor
  · intro h
    have hsum : ∑ i : B, x i * x i = 0 := h
    have hall : ∀ i ∈ (Finset.univ : Finset B), x i * x i = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun i _ => mul_self_nonneg (x i)).mp hsum
    ext i
    exact mul_self_eq_zero.mp (hall i (Finset.mem_univ i))
  · intro h
    subst h
    simp

/-- Adjointness of matrix transpose with respect to the standard Euclidean dot product:
`y ⬝ᵥ (M *ᵥ x) = (Mᵀ *ᵥ y) ⬝ᵥ x`. -/
theorem dotProduct_mulVec_eq_transpose_mulVec (M : Matrix C B ℝ) (y : C → ℝ) (x : B → ℝ) :
    y ⬝ᵥ (M *ᵥ x) = (Mᵀ *ᵥ y) ⬝ᵥ x := by
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]

/-- Symmetric adjointness on the right: `(M *ᵥ x) ⬝ᵥ y = x ⬝ᵥ (Mᵀ *ᵥ y)`. -/
theorem mulVec_dotProduct_eq_dotProduct_transpose (M : Matrix C B ℝ) (x : B → ℝ) (y : C → ℝ) :
    (M *ᵥ x) ⬝ᵥ y = x ⬝ᵥ (Mᵀ *ᵥ y) := by
  rw [dotProduct_comm (M *ᵥ x) y, dotProduct_mulVec_eq_transpose_mulVec, dotProduct_comm]

/-- Kernel of `Mᵀ * M` equals the kernel of `M` over `ℝ`. -/
theorem ker_transpose_mul_self_eq_ker (M : Matrix C B ℝ) :
    LinearMap.ker (Mᵀ * M).mulVecLin = LinearMap.ker M.mulVecLin := by
  ext x
  simp only [LinearMap.mem_ker, Matrix.mulVecLin_apply]
  constructor
  · intro h
    have hdot : (M *ᵥ x) ⬝ᵥ (M *ᵥ x) = 0 := by
      calc
        (M *ᵥ x) ⬝ᵥ (M *ᵥ x) = x ⬝ᵥ (Mᵀ *ᵥ (M *ᵥ x)) :=
          mulVec_dotProduct_eq_dotProduct_transpose M x (M *ᵥ x)
        _ = x ⬝ᵥ ((Mᵀ * M) *ᵥ x) := by rw [Matrix.mulVec_mulVec]
        _ = x ⬝ᵥ 0 := by rw [h]
        _ = 0 := dotProduct_zero x
    exact (dotProduct_self_eq_zero_iff (M *ᵥ x)).mp hdot
  · intro h
    rw [← Matrix.mulVec_mulVec, h, Matrix.mulVec_zero]

/-- Row-rank equals column-rank for real matrices:
`finrank ℝ (range M.mulVecLin) = finrank ℝ (range Mᵀ.mulVecLin)`. -/
theorem finrank_range_mulVecLin_transpose (M : Matrix C B ℝ) :
    Module.finrank ℝ (LinearMap.range M.mulVecLin) =
      Module.finrank ℝ (LinearMap.range Mᵀ.mulVecLin) := by
  have hle : LinearMap.range (Mᵀ * M).mulVecLin ≤ LinearMap.range Mᵀ.mulVecLin := by
    rintro _ ⟨v, rfl⟩
    refine ⟨M *ᵥ v, ?_⟩
    change Mᵀ *ᵥ (M *ᵥ v) = (Mᵀ * M) *ᵥ v
    rw [Matrix.mulVec_mulVec]
  have hdisj : Disjoint (LinearMap.range Mᵀ.mulVecLin) (LinearMap.ker M.mulVecLin) := by
    rw [Submodule.disjoint_def]
    rintro x ⟨y, rfl⟩ hx
    have hMx : M *ᵥ (Mᵀ *ᵥ y) = 0 := hx
    have hdot : (Mᵀ *ᵥ y) ⬝ᵥ (Mᵀ *ᵥ y) = 0 := by
      calc
        (Mᵀ *ᵥ y) ⬝ᵥ (Mᵀ *ᵥ y) = y ⬝ᵥ (M *ᵥ (Mᵀ *ᵥ y)) :=
          (dotProduct_mulVec_eq_transpose_mulVec M y (Mᵀ *ᵥ y)).symm
        _ = y ⬝ᵥ 0 := by rw [hMx]
        _ = 0 := dotProduct_zero y
    exact (dotProduct_self_eq_zero_iff (Mᵀ *ᵥ y)).mp hdot
  have hsup :
      Module.finrank ℝ ↥(LinearMap.range Mᵀ.mulVecLin ⊔ LinearMap.ker M.mulVecLin) =
        Module.finrank ℝ (LinearMap.range Mᵀ.mulVecLin) +
          Module.finrank ℝ (LinearMap.ker M.mulVecLin) := by
    have h := Submodule.finrank_sup_add_finrank_inf_eq
      (LinearMap.range Mᵀ.mulVecLin) (LinearMap.ker M.mulVecLin)
    rw [hdisj.eq_bot, finrank_bot, add_zero] at h
    exact h
  have hle_top :
      Module.finrank ℝ ↥(LinearMap.range Mᵀ.mulVecLin ⊔ LinearMap.ker M.mulVecLin) ≤
        Module.finrank ℝ (B → ℝ) :=
    Submodule.finrank_le _
  have hrn_M := LinearMap.finrank_range_add_finrank_ker M.mulVecLin
  have hrn_MtM := LinearMap.finrank_range_add_finrank_ker (Mᵀ * M).mulVecLin
  rw [ker_transpose_mul_self_eq_ker M] at hrn_MtM
  have hmono :
      Module.finrank ℝ (LinearMap.range (Mᵀ * M).mulVecLin) ≤
        Module.finrank ℝ (LinearMap.range Mᵀ.mulVecLin) :=
    Submodule.finrank_mono hle
  omega

end EuclideanHelpers

section GeneralHodge

variable {A B C : Type*}
variable [Fintype A] [Fintype B] [Fintype C]

/-- Discrete Hodge Laplacian `Δ = d_prev * d_prevᵀ + d_nextᵀ * d_next` on cochains `B → ℝ`. -/
def hodgeLap (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) : Matrix B B ℝ :=
  d_prev * d_prevᵀ + d_nextᵀ * d_next

/-- Exact coboundary submodule `im(d_prev) ⊆ (B → ℝ)`. -/
noncomputable def exactSubmodule (d_prev : Matrix B A ℝ) : Submodule ℝ (B → ℝ) :=
  LinearMap.range d_prev.mulVecLin

/-- Coexact submodule `im(d_nextᵀ) ⊆ (B → ℝ)`. -/
noncomputable def coexactSubmodule (d_next : Matrix C B ℝ) : Submodule ℝ (B → ℝ) :=
  LinearMap.range d_nextᵀ.mulVecLin

/-- Cocycle (closed cochain) submodule `ker(d_next) ⊆ (B → ℝ)`. -/
noncomputable def cocycleSubmodule (d_next : Matrix C B ℝ) : Submodule ℝ (B → ℝ) :=
  LinearMap.ker d_next.mulVecLin

/-- Harmonic cochain submodule `ker(Δ) ⊆ (B → ℝ)`. -/
noncomputable def harmonicSubmodule (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) :
    Submodule ℝ (B → ℝ) :=
  LinearMap.ker (hodgeLap d_prev d_next).mulVecLin

omit [Fintype B] in
/-- Exactness of symmetry for the discrete Hodge Laplacian: `Δᵀ = Δ`. -/
theorem hodgeLap_transpose (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) :
    (hodgeLap d_prev d_next)ᵀ = hodgeLap d_prev d_next := by
  simp [hodgeLap, Matrix.transpose_add, Matrix.transpose_mul]

/-- Exact quadratic-form energy identity of the discrete Hodge Laplacian:
`x ⬝ᵥ (Δ *ᵥ x) = ‖d_prevᵀ x‖² + ‖d_next x‖²`. -/
theorem hodgeLap_quadForm (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) (x : B → ℝ) :
    x ⬝ᵥ (hodgeLap d_prev d_next *ᵥ x) =
      (d_prevᵀ *ᵥ x) ⬝ᵥ (d_prevᵀ *ᵥ x) + (d_next *ᵥ x) ⬝ᵥ (d_next *ᵥ x) := by
  calc
    x ⬝ᵥ (hodgeLap d_prev d_next *ᵥ x)
        = x ⬝ᵥ ((d_prev * d_prevᵀ) *ᵥ x + (d_nextᵀ * d_next) *ᵥ x) := by
          simp [hodgeLap, Matrix.add_mulVec]
    _ = x ⬝ᵥ (d_prev *ᵥ (d_prevᵀ *ᵥ x)) + x ⬝ᵥ (d_nextᵀ *ᵥ (d_next *ᵥ x)) := by
          rw [dotProduct_add, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
    _ = (d_prevᵀ *ᵥ x) ⬝ᵥ (d_prevᵀ *ᵥ x) + (d_next *ᵥ x) ⬝ᵥ (d_next *ᵥ x) := by
          rw [dotProduct_mulVec_eq_transpose_mulVec d_prev x (d_prevᵀ *ᵥ x),
            dotProduct_mulVec_eq_transpose_mulVec d_nextᵀ x (d_next *ᵥ x),
            Matrix.transpose_transpose]

/-- Universal non-negativity of the discrete Hodge Laplacian quadratic form. -/
theorem hodgeLap_quadForm_nonneg (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) (x : B → ℝ) :
    0 ≤ x ⬝ᵥ (hodgeLap d_prev d_next *ᵥ x) := by
  rw [hodgeLap_quadForm]
  exact add_nonneg (dotProduct_self_nonneg _) (dotProduct_self_nonneg _)

/-- Mathlib `Matrix.PosSemidef` certification of the discrete Hodge Laplacian. -/
theorem hodgeLap_posSemidef (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) :
    (hodgeLap d_prev d_next).PosSemidef := by
  rw [Matrix.posSemidef_iff_dotProduct_mulVec]
  refine ⟨?_, ?_⟩
  · simpa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] using
      hodgeLap_transpose d_prev d_next
  · intro x
    simpa [star_trivial] using hodgeLap_quadForm_nonneg d_prev d_next x

/-- Exact harmonic characterization (`B08` / `B14` / `B20` / `B26`):
a cochain `x` is harmonic (`Δ x = 0`) if and only if it is simultaneously coclosed
(`d_prevᵀ x = 0`) and closed (`d_next x = 0`). -/
theorem harmonic_iff_closed_coclosed (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) (x : B → ℝ) :
    hodgeLap d_prev d_next *ᵥ x = 0 ↔ d_prevᵀ *ᵥ x = 0 ∧ d_next *ᵥ x = 0 := by
  constructor
  · intro hx
    have hq : x ⬝ᵥ (hodgeLap d_prev d_next *ᵥ x) = 0 := by rw [hx, dotProduct_zero]
    rw [hodgeLap_quadForm] at hq
    have h1_nn : 0 ≤ (d_prevᵀ *ᵥ x) ⬝ᵥ (d_prevᵀ *ᵥ x) := dotProduct_self_nonneg _
    have h2_nn : 0 ≤ (d_next *ᵥ x) ⬝ᵥ (d_next *ᵥ x) := dotProduct_self_nonneg _
    have h1 : (d_prevᵀ *ᵥ x) ⬝ᵥ (d_prevᵀ *ᵥ x) = 0 := by linarith
    have h2 : (d_next *ᵥ x) ⬝ᵥ (d_next *ᵥ x) = 0 := by linarith
    exact ⟨(dotProduct_self_eq_zero_iff _).mp h1, (dotProduct_self_eq_zero_iff _).mp h2⟩
  · rintro ⟨h1, h2⟩
    calc
      hodgeLap d_prev d_next *ᵥ x
          = (d_prev * d_prevᵀ) *ᵥ x + (d_nextᵀ * d_next) *ᵥ x := by
            simp [hodgeLap, Matrix.add_mulVec]
      _ = d_prev *ᵥ (d_prevᵀ *ᵥ x) + d_nextᵀ *ᵥ (d_next *ᵥ x) := by
            rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
      _ = 0 := by rw [h1, h2, Matrix.mulVec_zero, Matrix.mulVec_zero, add_zero]

omit [Fintype C] in
/-- Every exact cochain is closed (`im(d_prev) ≤ ker(d_next)`) whenever `d_next * d_prev = 0`. -/
theorem exactSubmodule_le_cocycleSubmodule (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (hd : d_next * d_prev = 0) :
    exactSubmodule d_prev ≤ cocycleSubmodule d_next := by
  rintro _ ⟨α, rfl⟩
  change d_next *ᵥ (d_prev *ᵥ α) = 0
  rw [Matrix.mulVec_mulVec, hd, Matrix.zero_mulVec]

/-- Every harmonic cochain is closed (`ker(Δ) ≤ ker(d_next)`). -/
theorem harmonicSubmodule_le_cocycleSubmodule (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) :
    harmonicSubmodule d_prev d_next ≤ cocycleSubmodule d_next := by
  intro x hx
  have h := (harmonic_iff_closed_coclosed d_prev d_next x).mp hx
  exact h.2

/-- Exact Euclidean orthogonality between exact and coexact cochains whenever `d_next * d_prev = 0`. -/
theorem exact_orth_coexact (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (hd : d_next * d_prev = 0) {e c : B → ℝ}
    (he : e ∈ exactSubmodule d_prev) (hc : c ∈ coexactSubmodule d_next) :
    e ⬝ᵥ c = 0 := by
  rcases he with ⟨α, rfl⟩
  rcases hc with ⟨β, rfl⟩
  calc
    (d_prev *ᵥ α) ⬝ᵥ (d_nextᵀ *ᵥ β)
        = (d_next *ᵥ (d_prev *ᵥ α)) ⬝ᵥ β := by
          rw [dotProduct_comm, mulVec_dotProduct_eq_dotProduct_transpose,
            Matrix.transpose_transpose, dotProduct_comm]
    _ = ((d_next * d_prev) *ᵥ α) ⬝ᵥ β := by rw [Matrix.mulVec_mulVec]
    _ = 0 := by rw [hd, Matrix.zero_mulVec, zero_dotProduct]

/-- Exact Euclidean orthogonality between exact and harmonic cochains. -/
theorem exact_orth_harmonic (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    {e h : B → ℝ} (he : e ∈ exactSubmodule d_prev)
    (hh : h ∈ harmonicSubmodule d_prev d_next) :
    e ⬝ᵥ h = 0 := by
  rcases he with ⟨α, rfl⟩
  have hcl := ((harmonic_iff_closed_coclosed d_prev d_next h).mp hh).1
  change (d_prev *ᵥ α) ⬝ᵥ h = 0
  rw [mulVec_dotProduct_eq_dotProduct_transpose, hcl, dotProduct_zero]

/-- Exact Euclidean orthogonality between coexact and harmonic cochains. -/
theorem coexact_orth_harmonic (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    {c h : B → ℝ} (hc : c ∈ coexactSubmodule d_next)
    (hh : h ∈ harmonicSubmodule d_prev d_next) :
    c ⬝ᵥ h = 0 := by
  rcases hc with ⟨β, rfl⟩
  have hcl := ((harmonic_iff_closed_coclosed d_prev d_next h).mp hh).2
  change (d_nextᵀ *ᵥ β) ⬝ᵥ h = 0
  rw [mulVec_dotProduct_eq_dotProduct_transpose, Matrix.transpose_transpose, hcl, dotProduct_zero]

/-- Three-sector discrete Hodge Pythagorean norm identity:
`‖e + c + h‖² = ‖e‖² + ‖c‖² + ‖h‖²`. -/
theorem hodge_pythagoras (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (hd : d_next * d_prev = 0) {e c h : B → ℝ}
    (he : e ∈ exactSubmodule d_prev) (hc : c ∈ coexactSubmodule d_next)
    (hh : h ∈ harmonicSubmodule d_prev d_next) :
    (e + c + h) ⬝ᵥ (e + c + h) = e ⬝ᵥ e + c ⬝ᵥ c + h ⬝ᵥ h := by
  have hec : e ⬝ᵥ c = 0 := exact_orth_coexact d_prev d_next hd he hc
  have hce : c ⬝ᵥ e = 0 := by rw [dotProduct_comm, hec]
  have heh : e ⬝ᵥ h = 0 := exact_orth_harmonic d_prev d_next he hh
  have hhe : h ⬝ᵥ e = 0 := by rw [dotProduct_comm, heh]
  have hch : c ⬝ᵥ h = 0 := coexact_orth_harmonic d_prev d_next hc hh
  have hhc : h ⬝ᵥ c = 0 := by rw [dotProduct_comm, hch]
  simp only [add_dotProduct, dotProduct_add, hec, hce, heh, hhe, hch, hhc]
  ring

/-- Three-way Hodge sum-zero uniqueness: if `e + c + h = 0` with `e ∈ exact, c ∈ coexact,
h ∈ harmonic`, then `e = 0 ∧ c = 0 ∧ h = 0`. -/
theorem hodge_decomp_zero_of_sum_zero (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (hd : d_next * d_prev = 0) {e c h : B → ℝ}
    (he : e ∈ exactSubmodule d_prev) (hc : c ∈ coexactSubmodule d_next)
    (hh : h ∈ harmonicSubmodule d_prev d_next) (hsum : e + c + h = 0) :
    e = 0 ∧ c = 0 ∧ h = 0 := by
  have hpyth := hodge_pythagoras d_prev d_next hd he hc hh
  rw [hsum, zero_dotProduct] at hpyth
  have he_nn := dotProduct_self_nonneg e
  have hc_nn := dotProduct_self_nonneg c
  have hh_nn := dotProduct_self_nonneg h
  have he0 : e ⬝ᵥ e = 0 := by linarith
  have hc0 : c ⬝ᵥ c = 0 := by linarith
  have hh0 : h ⬝ᵥ h = 0 := by linarith
  exact ⟨(dotProduct_self_eq_zero_iff e).mp he0,
    (dotProduct_self_eq_zero_iff c).mp hc0,
    (dotProduct_self_eq_zero_iff h).mp hh0⟩

/-- Exact uniqueness of the three-way discrete Hodge decomposition (`B08` / `B14` / `B20` / `B26`). -/
theorem hodge_decomp_unique (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (hd : d_next * d_prev = 0) {e₁ c₁ h₁ e₂ c₂ h₂ : B → ℝ}
    (he₁ : e₁ ∈ exactSubmodule d_prev) (hc₁ : c₁ ∈ coexactSubmodule d_next)
    (hh₁ : h₁ ∈ harmonicSubmodule d_prev d_next)
    (he₂ : e₂ ∈ exactSubmodule d_prev) (hc₂ : c₂ ∈ coexactSubmodule d_next)
    (hh₂ : h₂ ∈ harmonicSubmodule d_prev d_next)
    (heq : e₁ + c₁ + h₁ = e₂ + c₂ + h₂) :
    e₁ = e₂ ∧ c₁ = c₂ ∧ h₁ = h₂ := by
  have hdiff : (e₁ - e₂) + (c₁ - c₂) + (h₁ - h₂) = 0 := by
    ext i
    have hi := congrFun heq i
    simp only [Pi.add_apply, Pi.sub_apply, Pi.zero_apply] at hi ⊢
    linarith
  have hz := hodge_decomp_zero_of_sum_zero d_prev d_next hd
    (Submodule.sub_mem _ he₁ he₂) (Submodule.sub_mem _ hc₁ hc₂)
    (Submodule.sub_mem _ hh₁ hh₂) hdiff
  exact ⟨sub_eq_zero.mp hz.1, sub_eq_zero.mp hz.2.1, sub_eq_zero.mp hz.2.2⟩

/-- Disjointness of `exactSubmodule ⊔ coexactSubmodule` and `harmonicSubmodule`. -/
theorem disjoint_exact_sup_coexact_harmonic (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) :
    Disjoint (exactSubmodule d_prev ⊔ coexactSubmodule d_next) (harmonicSubmodule d_prev d_next) := by
  rw [Submodule.disjoint_def]
  intro w hw hh
  rcases Submodule.mem_sup.mp hw with ⟨e, he, c, hc, rfl⟩
  have hdot : (e + c) ⬝ᵥ (e + c) = 0 := by
    rw [add_dotProduct, exact_orth_harmonic d_prev d_next he hh,
      coexact_orth_harmonic d_prev d_next hc hh, add_zero]
  exact (dotProduct_self_eq_zero_iff (e + c)).mp hdot

/-- Disjointness of `exactSubmodule` and `coexactSubmodule` whenever `d_next * d_prev = 0`. -/
theorem disjoint_exact_coexact (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (hd : d_next * d_prev = 0) :
    Disjoint (exactSubmodule d_prev) (coexactSubmodule d_next) := by
  rw [Submodule.disjoint_def]
  intro w he hc
  have hdot : w ⬝ᵥ w = 0 := exact_orth_coexact d_prev d_next hd he hc
  exact (dotProduct_self_eq_zero_iff w).mp hdot

/-- The image of the Hodge Laplacian equals `exactSubmodule ⊔ coexactSubmodule`, and together with
`harmonicSubmodule` spans the entire cochain space `B → ℝ`. -/
theorem hodge_sup_eq_top (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) :
    (exactSubmodule d_prev ⊔ coexactSubmodule d_next) ⊔ harmonicSubmodule d_prev d_next = ⊤ := by
  let W := exactSubmodule d_prev ⊔ coexactSubmodule d_next
  let H := harmonicSubmodule d_prev d_next
  let L := (hodgeLap d_prev d_next).mulVecLin
  have hrange_le : LinearMap.range L ≤ W := by
    rintro _ ⟨v, rfl⟩
    refine Submodule.mem_sup.mpr ⟨d_prev *ᵥ (d_prevᵀ *ᵥ v), ⟨d_prevᵀ *ᵥ v, rfl⟩,
      d_nextᵀ *ᵥ (d_next *ᵥ v), ⟨d_next *ᵥ v, rfl⟩, ?_⟩
    change d_prev *ᵥ (d_prevᵀ *ᵥ v) + d_nextᵀ *ᵥ (d_next *ᵥ v) = hodgeLap d_prev d_next *ᵥ v
    simp [hodgeLap, Matrix.add_mulVec, Matrix.mulVec_mulVec]
  have hdisj : Disjoint W H := disjoint_exact_sup_coexact_harmonic d_prev d_next
  have hsup_rank : Module.finrank ℝ ↥(W ⊔ H) = Module.finrank ℝ W + Module.finrank ℝ H := by
    have h := Submodule.finrank_sup_add_finrank_inf_eq W H
    rw [hdisj.eq_bot, finrank_bot, add_zero] at h
    exact h
  have hrn : Module.finrank ℝ (LinearMap.range L) + Module.finrank ℝ H =
      Module.finrank ℝ (B → ℝ) :=
    LinearMap.finrank_range_add_finrank_ker L
  have hmono : Module.finrank ℝ (LinearMap.range L) ≤ Module.finrank ℝ W :=
    Submodule.finrank_mono hrange_le
  have hle_top : Module.finrank ℝ ↥(W ⊔ H) ≤ Module.finrank ℝ (B → ℝ) :=
    Submodule.finrank_le _
  have heq : Module.finrank ℝ ↥(W ⊔ H) = Module.finrank ℝ (B → ℝ) := by omega
  exact Submodule.eq_top_of_finrank_eq heq

/-- Exact image characterization of the discrete Hodge Laplacian:
`im(Δ) = im(d_prev) ⊔ im(d_nextᵀ)`. -/
theorem hodgeLap_range_eq_exact_sup_coexact (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) :
    LinearMap.range (hodgeLap d_prev d_next).mulVecLin =
      exactSubmodule d_prev ⊔ coexactSubmodule d_next := by
  let W := exactSubmodule d_prev ⊔ coexactSubmodule d_next
  let H := harmonicSubmodule d_prev d_next
  let L := (hodgeLap d_prev d_next).mulVecLin
  have hrange_le : LinearMap.range L ≤ W := by
    rintro _ ⟨v, rfl⟩
    refine Submodule.mem_sup.mpr ⟨d_prev *ᵥ (d_prevᵀ *ᵥ v), ⟨d_prevᵀ *ᵥ v, rfl⟩,
      d_nextᵀ *ᵥ (d_next *ᵥ v), ⟨d_next *ᵥ v, rfl⟩, ?_⟩
    change d_prev *ᵥ (d_prevᵀ *ᵥ v) + d_nextᵀ *ᵥ (d_next *ᵥ v) = hodgeLap d_prev d_next *ᵥ v
    simp [hodgeLap, Matrix.add_mulVec, Matrix.mulVec_mulVec]
  have hdisj : Disjoint W H := disjoint_exact_sup_coexact_harmonic d_prev d_next
  have hsup_rank : Module.finrank ℝ ↥(W ⊔ H) = Module.finrank ℝ W + Module.finrank ℝ H := by
    have h := Submodule.finrank_sup_add_finrank_inf_eq W H
    rw [hdisj.eq_bot, finrank_bot, add_zero] at h
    exact h
  have htop : Module.finrank ℝ ↥(W ⊔ H) = Module.finrank ℝ (B → ℝ) := by
    rw [hodge_sup_eq_top d_prev d_next, finrank_top]
  have hrn : Module.finrank ℝ (LinearMap.range L) + Module.finrank ℝ H =
      Module.finrank ℝ (B → ℝ) :=
    LinearMap.finrank_range_add_finrank_ker L
  have hrank_eq : Module.finrank ℝ (LinearMap.range L) = Module.finrank ℝ W := by omega
  exact Submodule.eq_of_le_of_finrank_eq hrange_le hrank_eq

/-- Universal existence of the three-way discrete Hodge decomposition (`B08` / `B14` / `B20` / `B26`):
every cochain `x : B → ℝ` decomposes as `x = d_prev *ᵥ α + d_nextᵀ *ᵥ β + h` with `Δ *ᵥ h = 0`. -/
theorem hodge_decomposition_exists (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) (x : B → ℝ) :
    ∃ (α : A → ℝ) (β : C → ℝ) (h : B → ℝ),
      hodgeLap d_prev d_next *ᵥ h = 0 ∧ x = d_prev *ᵥ α + d_nextᵀ *ᵥ β + h := by
  have hx : x ∈ (exactSubmodule d_prev ⊔ coexactSubmodule d_next) ⊔
      harmonicSubmodule d_prev d_next := by
    rw [hodge_sup_eq_top]
    trivial
  rcases Submodule.mem_sup.mp hx with ⟨w, hw, h, hh, hwh⟩
  rcases Submodule.mem_sup.mp hw with ⟨e, he, c, hc, hec⟩
  rcases he with ⟨α, rfl⟩
  rcases hc with ⟨β, rfl⟩
  refine ⟨α, β, h, hh, ?_⟩
  rw [← hwh, ← hec]
  rfl

/-- Exact dimension splitting of the cochain space into exact, coexact, and harmonic sectors:
`|B| = dim(exact) + dim(coexact) + dim(harmonic)`. -/
theorem finrank_space_eq_exact_add_coexact_add_harmonic
    (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) (hd : d_next * d_prev = 0) :
    Fintype.card B =
      Module.finrank ℝ (exactSubmodule d_prev) +
        Module.finrank ℝ (coexactSubmodule d_next) +
        Module.finrank ℝ (harmonicSubmodule d_prev d_next) := by
  have htop : Module.finrank ℝ ↥((exactSubmodule d_prev ⊔ coexactSubmodule d_next) ⊔
      harmonicSubmodule d_prev d_next) = Fintype.card B := by
    rw [hodge_sup_eq_top, finrank_top, Module.finrank_fintype_fun_eq_card]
  have h1 := Submodule.finrank_sup_add_finrank_inf_eq
    (exactSubmodule d_prev ⊔ coexactSubmodule d_next) (harmonicSubmodule d_prev d_next)
  rw [(disjoint_exact_sup_coexact_harmonic d_prev d_next).eq_bot, finrank_bot, add_zero] at h1
  have h2 := Submodule.finrank_sup_add_finrank_inf_eq
    (exactSubmodule d_prev) (coexactSubmodule d_next)
  rw [(disjoint_exact_coexact d_prev d_next hd).eq_bot, finrank_bot, add_zero] at h2
  omega

/-- Unique harmonic decomposition of any closed cocycle `z` (`d_next *ᵥ z = 0`):
its coexact component vanishes identically and `z = d_prev *ᵥ α + h` with unique `d_prev *ᵥ α`
and unique harmonic representative `h`. -/
theorem cocycle_decomp_unique_harmonic (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (hd : d_next * d_prev = 0) {z : B → ℝ} (hz : d_next *ᵥ z = 0) :
    (∃ (α : A → ℝ) (h : B → ℝ), hodgeLap d_prev d_next *ᵥ h = 0 ∧ z = d_prev *ᵥ α + h) ∧
    (∀ {e₁ h₁ e₂ h₂ : B → ℝ},
      e₁ ∈ exactSubmodule d_prev → h₁ ∈ harmonicSubmodule d_prev d_next →
      e₂ ∈ exactSubmodule d_prev → h₂ ∈ harmonicSubmodule d_prev d_next →
      e₁ + h₁ = e₂ + h₂ → e₁ = e₂ ∧ h₁ = h₂) := by
  constructor
  · rcases hodge_decomposition_exists d_prev d_next z with ⟨α, β, h, hh, hdecomp⟩
    have hc_closed : d_next *ᵥ (d_nextᵀ *ᵥ β) = 0 := by
      have h1 : d_next *ᵥ (d_prev *ᵥ α) = 0 := by
        rw [Matrix.mulVec_mulVec, hd, Matrix.zero_mulVec]
      have h2 : d_next *ᵥ h = 0 := ((harmonic_iff_closed_coclosed d_prev d_next h).mp hh).2
      have h3 : d_next *ᵥ z =
          d_next *ᵥ (d_prev *ᵥ α) + d_next *ᵥ (d_nextᵀ *ᵥ β) + d_next *ᵥ h := by
        rw [hdecomp, Matrix.mulVec_add, Matrix.mulVec_add]
      rw [hz, h1, h2, zero_add, add_zero] at h3
      exact h3.symm
    have hc_zero : d_nextᵀ *ᵥ β = 0 := by
      have hdot : (d_nextᵀ *ᵥ β) ⬝ᵥ (d_nextᵀ *ᵥ β) = 0 := by
        rw [mulVec_dotProduct_eq_dotProduct_transpose, Matrix.transpose_transpose,
          hc_closed, dotProduct_zero]
      exact (dotProduct_self_eq_zero_iff _).mp hdot
    refine ⟨α, h, hh, ?_⟩
    rw [hdecomp, hc_zero, add_zero]
  · intro e₁ h₁ e₂ h₂ he₁ hh₁ he₂ hh₂ heq
    have hzero : (e₁ + 0 + h₁) = (e₂ + 0 + h₂) := by simpa using heq
    have hu := hodge_decomp_unique d_prev d_next hd
      he₁ (Submodule.zero_mem _) hh₁ he₂ (Submodule.zero_mem _) hh₂ hzero
    exact ⟨hu.1, hu.2.2⟩

/-- Exact submodule viewed inside `cocycleSubmodule d_next` (used to form the discrete cohomology
quotient `H = ker(d_next) / im(d_prev)`). -/
noncomputable def exactInCocycle (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) :
    Submodule ℝ (cocycleSubmodule d_next) :=
  Submodule.comap (cocycleSubmodule d_next).subtype (exactSubmodule d_prev)

/-- Discrete cohomology space `H = ker(d_next) / im(d_prev)`. -/
abbrev cohomologySpace (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) : Type _ :=
  cocycleSubmodule d_next ⧸ exactInCocycle d_prev d_next

/-- Canonical linear map sending a harmonic cochain to its discrete cohomology class. -/
noncomputable def harmonicToCohomology (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) :
    harmonicSubmodule d_prev d_next →ₗ[ℝ] cohomologySpace d_prev d_next :=
  (exactInCocycle d_prev d_next).mkQ.comp
    (Submodule.inclusion (harmonicSubmodule_le_cocycleSubmodule d_prev d_next))

/-- Exact Hodge Isomorphism Theorem (`B08` / `B14` / `B20` / `B26`):
the harmonic subspace is canonically linearly isomorphic to discrete cohomology
`ker(Δ) ≃ₗ[ℝ] ker(d_next) / im(d_prev)`. -/
noncomputable def harmonic_equiv_cohomology (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (hd : d_next * d_prev = 0) :
    harmonicSubmodule d_prev d_next ≃ₗ[ℝ] cohomologySpace d_prev d_next :=
  LinearEquiv.ofBijective (harmonicToCohomology d_prev d_next) <| by
    constructor
    · intro h₁ h₂ heq
      have hdiff : harmonicToCohomology d_prev d_next (h₁ - h₂) = 0 := by
        rw [map_sub, heq, sub_self]
      have hmem_exact : (h₁.1 - h₂.1) ∈ exactSubmodule d_prev := by
        change Submodule.Quotient.mk (⟨h₁.1 - h₂.1, _⟩ : cocycleSubmodule d_next) = 0 at hdiff
        rw [Submodule.Quotient.mk_eq_zero] at hdiff
        exact hdiff
      have hmem_harm : (h₁.1 - h₂.1) ∈ harmonicSubmodule d_prev d_next :=
        Submodule.sub_mem _ h₁.2 h₂.2
      have hdot : (h₁.1 - h₂.1) ⬝ᵥ (h₁.1 - h₂.1) = 0 :=
        exact_orth_harmonic d_prev d_next hmem_exact hmem_harm
      have hval : h₁.1 = h₂.1 := sub_eq_zero.mp ((dotProduct_self_eq_zero_iff _).mp hdot)
      exact Subtype.ext hval
    · intro q
      refine Quotient.inductionOn' q fun z => ?_
      rcases (cocycle_decomp_unique_harmonic d_prev d_next hd z.2).1 with ⟨α, h, hh, hdecomp⟩
      refine ⟨⟨h, hh⟩, ?_⟩
      change Submodule.Quotient.mk (⟨h, harmonicSubmodule_le_cocycleSubmodule d_prev d_next hh⟩ :
        cocycleSubmodule d_next) = Submodule.Quotient.mk z
      rw [Submodule.Quotient.eq]
      change (h - z.1) ∈ exactSubmodule d_prev
      refine ⟨-α, ?_⟩
      change d_prev *ᵥ (-α) = h - z.1
      rw [hdecomp, Matrix.mulVec_neg]
      ext i
      simp only [Pi.neg_apply, Pi.sub_apply, Pi.add_apply]
      ring

/-- Exact Betti-dimension equality between harmonic cochains and discrete cohomology:
`dim(ker Δ) = dim(ker d_next / im d_prev)`. -/
theorem finrank_harmonic_eq_finrank_cohomology (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (hd : d_next * d_prev = 0) :
    Module.finrank ℝ (harmonicSubmodule d_prev d_next) =
      Module.finrank ℝ (cohomologySpace d_prev d_next) :=
  (harmonic_equiv_cohomology d_prev d_next hd).finrank_eq

/-- Exact splitting of cocycles into exact and harmonic subspaces:
`ker(d_next) = im(d_prev) ⊔ ker(Δ)`. -/
theorem cocycle_eq_exact_sup_harmonic (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (hd : d_next * d_prev = 0) :
    cocycleSubmodule d_next = exactSubmodule d_prev ⊔ harmonicSubmodule d_prev d_next := by
  apply le_antisymm
  · intro z hz
    rcases (cocycle_decomp_unique_harmonic d_prev d_next hd hz).1 with ⟨α, h, hh, hdecomp⟩
    exact Submodule.mem_sup.mpr ⟨d_prev *ᵥ α, ⟨α, rfl⟩, h, hh, hdecomp.symm⟩
  · exact sup_le (exactSubmodule_le_cocycleSubmodule d_prev d_next hd)
      (harmonicSubmodule_le_cocycleSubmodule d_prev d_next)

/-- Exact additive Betti identity: `dim(harmonic) + dim(exact) = dim(cocycle)`. -/
theorem finrank_harmonic_add_exact_eq_cocycle (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (hd : d_next * d_prev = 0) :
    Module.finrank ℝ (harmonicSubmodule d_prev d_next) +
        Module.finrank ℝ (exactSubmodule d_prev) =
      Module.finrank ℝ (cocycleSubmodule d_next) := by
  have hdisj : Disjoint (exactSubmodule d_prev) (harmonicSubmodule d_prev d_next) := by
    rw [Submodule.disjoint_def]
    intro x he hh
    exact (dotProduct_self_eq_zero_iff x).mp (exact_orth_harmonic d_prev d_next he hh)
  have h := Submodule.finrank_sup_add_finrank_inf_eq
    (exactSubmodule d_prev) (harmonicSubmodule d_prev d_next)
  rw [← cocycle_eq_exact_sup_harmonic d_prev d_next hd, hdisj.eq_bot, finrank_bot, add_zero] at h
  omega

/-- Exact Betti number identity (`B08` / `B14` / `B20` / `B26`):
`dim(harmonic) = dim(cocycle) - dim(exact)`. -/
theorem betti_eq_finrank_cocycle_sub_exact (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (hd : d_next * d_prev = 0) :
    Module.finrank ℝ (harmonicSubmodule d_prev d_next) =
      Module.finrank ℝ (cocycleSubmodule d_next) - Module.finrank ℝ (exactSubmodule d_prev) := by
  have h := finrank_harmonic_add_exact_eq_cocycle d_prev d_next hd
  omega

end GeneralHodge

section DiscreteEulerPoincare

variable {V E F T : Type*}
variable [Fintype V] [Fintype E] [Fintype F] [Fintype T]
variable [DecidableEq V] [DecidableEq E] [DecidableEq F] [DecidableEq T]

/-- 0th Betti number `β₀ = dim(ker Δ₀)` of a finite 3-cochain complex `K`. -/
noncomputable def betti0 (K : FiniteCochain3 ℝ V E F T) : ℕ :=
  Module.finrank ℝ (LinearMap.ker K.delta0.mulVecLin)

/-- 1st Betti number `β₁ = dim(ker Δ₁)` of a finite 3-cochain complex `K`. -/
noncomputable def betti1 (K : FiniteCochain3 ℝ V E F T) : ℕ :=
  Module.finrank ℝ (harmonicSubmodule K.d0 K.d1)

/-- 2nd Betti number `β₂ = dim(ker Δ₂)` of a finite 3-cochain complex `K`. -/
noncomputable def betti2 (K : FiniteCochain3 ℝ V E F T) : ℕ :=
  Module.finrank ℝ (harmonicSubmodule K.d1 K.d2)

/-- 3rd Betti number `β₃ = dim(ker Δ₃)` of a finite 3-cochain complex `K`. -/
noncomputable def betti3 (K : FiniteCochain3 ℝ V E F T) : ℕ :=
  Module.finrank ℝ (LinearMap.ker K.delta3.mulVecLin)

/-- Identification of `K.delta1` with `hodgeLap K.d0 K.d1`. -/
theorem delta1_eq_hodgeLap (K : FiniteCochain3 ℝ V E F T) :
    K.delta1 = hodgeLap K.d0 K.d1 := rfl

/-- Identification of `K.delta2` with `hodgeLap K.d1 K.d2`. -/
theorem delta2_eq_hodgeLap (K : FiniteCochain3 ℝ V E F T) :
    K.delta2 = hodgeLap K.d1 K.d2 := rfl

/-- Exact 0-form harmonic kernel identity: `ker(Δ₀) = ker(d₀)`. -/
theorem ker_delta0_eq_ker_d0 (K : FiniteCochain3 ℝ V E F T) :
    LinearMap.ker K.delta0.mulVecLin = LinearMap.ker K.d0.mulVecLin :=
  ker_transpose_mul_self_eq_ker K.d0

/-- Exact 3-form harmonic kernel identity: `ker(Δ₃) = ker(d₂ᵀ)`. -/
theorem ker_delta3_eq_ker_d2T (K : FiniteCochain3 ℝ V E F T) :
    LinearMap.ker K.delta3.mulVecLin = LinearMap.ker K.d2ᵀ.mulVecLin := by
  have h : K.delta3 = K.d2ᵀᵀ * K.d2ᵀ := by
    simp [FiniteCochain3.delta3]
  rw [h]
  exact ker_transpose_mul_self_eq_ker K.d2ᵀ

/-- **Discrete Euler–Poincaré Theorem** for ANY finite real 3-cochain complex
`K : SusyHodgeDet.FiniteCochain3 ℝ V E F T` (`B08` / `B14` / `B20` / `B26`):
`(β₀ : ℤ) - β₁ + β₂ - β₃ = (|V| : ℤ) - |E| + |F| - |T|`. -/
theorem discrete_euler_poincare (K : FiniteCochain3 ℝ V E F T) :
    (betti0 K : ℤ) - betti1 K + betti2 K - betti3 K =
      (Fintype.card V : ℤ) - Fintype.card E + Fintype.card F - Fintype.card T := by
  have hV : Module.finrank ℝ (LinearMap.range K.d0.mulVecLin) + betti0 K = Fintype.card V := by
    have h := LinearMap.finrank_range_add_finrank_ker K.d0.mulVecLin
    rw [Module.finrank_fintype_fun_eq_card, ← ker_delta0_eq_ker_d0 K] at h
    exact h
  have hE : Fintype.card E =
      Module.finrank ℝ (LinearMap.range K.d0.mulVecLin) +
        Module.finrank ℝ (LinearMap.range K.d1.mulVecLin) + betti1 K := by
    have h := finrank_space_eq_exact_add_coexact_add_harmonic K.d0 K.d1 K.d1_mul_d0
    rw [coexactSubmodule, ← finrank_range_mulVecLin_transpose K.d1] at h
    exact h
  have hF : Fintype.card F =
      Module.finrank ℝ (LinearMap.range K.d1.mulVecLin) +
        Module.finrank ℝ (LinearMap.range K.d2.mulVecLin) + betti2 K := by
    have h := finrank_space_eq_exact_add_coexact_add_harmonic K.d1 K.d2 K.d2_mul_d1
    rw [coexactSubmodule, ← finrank_range_mulVecLin_transpose K.d2] at h
    exact h
  have hT : Module.finrank ℝ (LinearMap.range K.d2.mulVecLin) + betti3 K = Fintype.card T := by
    have h := LinearMap.finrank_range_add_finrank_ker K.d2ᵀ.mulVecLin
    rw [Module.finrank_fintype_fun_eq_card, ← ker_delta3_eq_ker_d2T K,
      ← finrank_range_mulVecLin_transpose K.d2] at h
    exact h
  omega

/-- Weak and strong discrete Morse inequalities for any finite 3-cochain complex `K`. -/
theorem discrete_morse_inequalities (K : FiniteCochain3 ℝ V E F T) :
    betti0 K ≤ Fintype.card V ∧
    betti3 K ≤ Fintype.card T ∧
    (betti1 K : ℤ) - betti0 K ≤ (Fintype.card E : ℤ) - Fintype.card V ∧
    (betti2 K : ℤ) - betti1 K + betti0 K ≤
      (Fintype.card F : ℤ) - Fintype.card E + Fintype.card V := by
  have hV : Module.finrank ℝ (LinearMap.range K.d0.mulVecLin) + betti0 K = Fintype.card V := by
    have h := LinearMap.finrank_range_add_finrank_ker K.d0.mulVecLin
    rw [Module.finrank_fintype_fun_eq_card, ← ker_delta0_eq_ker_d0 K] at h
    exact h
  have hE : Fintype.card E =
      Module.finrank ℝ (LinearMap.range K.d0.mulVecLin) +
        Module.finrank ℝ (LinearMap.range K.d1.mulVecLin) + betti1 K := by
    have h := finrank_space_eq_exact_add_coexact_add_harmonic K.d0 K.d1 K.d1_mul_d0
    rw [coexactSubmodule, ← finrank_range_mulVecLin_transpose K.d1] at h
    exact h
  have hF : Fintype.card F =
      Module.finrank ℝ (LinearMap.range K.d1.mulVecLin) +
        Module.finrank ℝ (LinearMap.range K.d2.mulVecLin) + betti2 K := by
    have h := finrank_space_eq_exact_add_coexact_add_harmonic K.d1 K.d2 K.d2_mul_d1
    rw [coexactSubmodule, ← finrank_range_mulVecLin_transpose K.d2] at h
    exact h
  have hT : Module.finrank ℝ (LinearMap.range K.d2.mulVecLin) + betti3 K = Fintype.card T := by
    have h := LinearMap.finrank_range_add_finrank_ker K.d2ᵀ.mulVecLin
    rw [Module.finrank_fintype_fun_eq_card, ← ker_delta3_eq_ker_d2T K,
      ← finrank_range_mulVecLin_transpose K.d2] at h
    exact h
  omega

/-- Closed-3-manifold `χ = 0` Betti parity balance: `|V| + |F| = |E| + |T| ↔ β₀ + β₂ = β₁ + β₃`. -/
theorem discrete_euler_poincare_chi_zero_iff (K : FiniteCochain3 ℝ V E F T) :
    Fintype.card V + Fintype.card F = Fintype.card E + Fintype.card T ↔
      betti0 K + betti2 K = betti1 K + betti3 K := by
  have h := discrete_euler_poincare K
  omega

end DiscreteEulerPoincare

end Pillar1HodgeDecomposition

/-! ## Pillar 2: Discrete Cohomology Invariance, Non-Degenerate Poincaré Duality Pairing, & Stokes / Gauge-Invariant Bilinear Pairings (`B11` / `B14` / `B24`) -/

section Pillar2CohomologyAndPoincare

section CochainIsoInvariance

variable {A B C A' B' C' : Type*}
variable [Fintype A] [Fintype B] [Fintype C] [Fintype A'] [Fintype B'] [Fintype C']
variable [DecidableEq A] [DecidableEq B] [DecidableEq C]
variable [DecidableEq A'] [DecidableEq B'] [DecidableEq C']

omit [DecidableEq C'] in
/-- Invertible cochain map preserves the cocycle dimension `dim(ker d_next)`. -/
theorem cochain_iso_cocycle_finrank_eq
    (d_next : Matrix C B ℝ) (d_next' : Matrix C' B' ℝ)
    (Q : Matrix B' B ℝ) (Qinv : Matrix B B' ℝ)
    (R : Matrix C' C ℝ) (Rinv : Matrix C C' ℝ)
    (hQQ : Q * Qinv = 1) (hQinvQ : Qinv * Q = 1)
    (hRinvR : Rinv * R = 1)
    (hcomm : d_next' * Q = R * d_next) :
    Module.finrank ℝ (cocycleSubmodule d_next) = Module.finrank ℝ (cocycleSubmodule d_next') := by
  have hcomm_inv : d_next * Qinv = Rinv * d_next' := by
    calc
      d_next * Qinv = (Rinv * R) * d_next * Qinv := by rw [hRinvR, Matrix.one_mul]
      _ = Rinv * (R * d_next) * Qinv := by simp [Matrix.mul_assoc]
      _ = Rinv * (d_next' * Q) * Qinv := by rw [← hcomm]
      _ = Rinv * d_next' * (Q * Qinv) := by simp [Matrix.mul_assoc]
      _ = Rinv * d_next' := by rw [hQQ, Matrix.mul_one]
  let f : cocycleSubmodule d_next →ₗ[ℝ] cocycleSubmodule d_next' :=
    { toFun := fun x =>
        ⟨Q *ᵥ x.1, by
          have hx : d_next *ᵥ x.1 = 0 := x.2
          change d_next' *ᵥ (Q *ᵥ x.1) = 0
          rw [Matrix.mulVec_mulVec, hcomm, ← Matrix.mulVec_mulVec, hx, Matrix.mulVec_zero]⟩
      map_add' := fun x y => Subtype.ext (Matrix.mulVec_add Q x.1 y.1)
      map_smul' := fun r x => Subtype.ext (Matrix.mulVec_smul Q r x.1) }
  let g : cocycleSubmodule d_next' →ₗ[ℝ] cocycleSubmodule d_next :=
    { toFun := fun y =>
        ⟨Qinv *ᵥ y.1, by
          have hy : d_next' *ᵥ y.1 = 0 := y.2
          change d_next *ᵥ (Qinv *ᵥ y.1) = 0
          rw [Matrix.mulVec_mulVec, hcomm_inv, ← Matrix.mulVec_mulVec, hy, Matrix.mulVec_zero]⟩
      map_add' := fun x y => Subtype.ext (Matrix.mulVec_add Qinv x.1 y.1)
      map_smul' := fun r x => Subtype.ext (Matrix.mulVec_smul Qinv r x.1) }
  let e : cocycleSubmodule d_next ≃ₗ[ℝ] cocycleSubmodule d_next' :=
    LinearEquiv.ofLinear f g
      (by ext y i; simp [f, g, Matrix.mulVec_mulVec, hQQ])
      (by ext x i; simp [f, g, Matrix.mulVec_mulVec, hQinvQ])
  exact e.finrank_eq

omit [DecidableEq A] in
/-- Invertible cochain map preserves the exact coboundary dimension `dim(im d_prev)`. -/
theorem cochain_iso_exact_finrank_eq
    (d_prev : Matrix B A ℝ) (d_prev' : Matrix B' A' ℝ)
    (P : Matrix A' A ℝ) (Pinv : Matrix A A' ℝ)
    (Q : Matrix B' B ℝ) (Qinv : Matrix B B' ℝ)
    (hPP : P * Pinv = 1)
    (hQQ : Q * Qinv = 1) (hQinvQ : Qinv * Q = 1)
    (hcomm : d_prev' * P = Q * d_prev) :
    Module.finrank ℝ (exactSubmodule d_prev) = Module.finrank ℝ (exactSubmodule d_prev') := by
  have hcomm_inv : Qinv * d_prev' = d_prev * Pinv := by
    calc
      Qinv * d_prev' = Qinv * d_prev' * (P * Pinv) := by rw [hPP, Matrix.mul_one]
      _ = Qinv * (d_prev' * P) * Pinv := by simp [Matrix.mul_assoc]
      _ = Qinv * (Q * d_prev) * Pinv := by rw [hcomm]
      _ = (Qinv * Q) * d_prev * Pinv := by simp [Matrix.mul_assoc]
      _ = d_prev * Pinv := by rw [hQinvQ, Matrix.one_mul]
  let f : exactSubmodule d_prev →ₗ[ℝ] exactSubmodule d_prev' :=
    { toFun := fun x =>
        ⟨Q *ᵥ x.1, by
          rcases x.2 with ⟨α, hα⟩
          have hα0 : d_prev *ᵥ α = x.1 := hα
          refine ⟨P *ᵥ α, ?_⟩
          change d_prev' *ᵥ (P *ᵥ α) = Q *ᵥ x.1
          rw [Matrix.mulVec_mulVec, hcomm, ← Matrix.mulVec_mulVec, hα0]⟩
      map_add' := fun x y => Subtype.ext (Matrix.mulVec_add Q x.1 y.1)
      map_smul' := fun r x => Subtype.ext (Matrix.mulVec_smul Q r x.1) }
  let g : exactSubmodule d_prev' →ₗ[ℝ] exactSubmodule d_prev :=
    { toFun := fun y =>
        ⟨Qinv *ᵥ y.1, by
          rcases y.2 with ⟨α', hα'⟩
          have hα0' : d_prev' *ᵥ α' = y.1 := hα'
          refine ⟨Pinv *ᵥ α', ?_⟩
          change d_prev *ᵥ (Pinv *ᵥ α') = Qinv *ᵥ y.1
          rw [Matrix.mulVec_mulVec, ← hcomm_inv, ← Matrix.mulVec_mulVec, hα0']⟩
      map_add' := fun x y => Subtype.ext (Matrix.mulVec_add Qinv x.1 y.1)
      map_smul' := fun r x => Subtype.ext (Matrix.mulVec_smul Qinv r x.1) }
  let e : exactSubmodule d_prev ≃ₗ[ℝ] exactSubmodule d_prev' :=
    LinearEquiv.ofLinear f g
      (by ext y i; simp [f, g, Matrix.mulVec_mulVec, hQQ])
      (by ext x i; simp [f, g, Matrix.mulVec_mulVec, hQinvQ])
  exact e.finrank_eq

omit [DecidableEq A] [DecidableEq C'] in
/-- **Universal Cochain-Equivalence Invariance of Discrete Betti Numbers (`B11` / `B14` / `B24`)**:
any invertible cochain isomorphism `(P, Q, R)` commuting with `d_prev, d_next` preserves the
cohomology / harmonic dimension identically. -/
theorem betti_invariant_under_cochain_iso
    (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) (hd : d_next * d_prev = 0)
    (d_prev' : Matrix B' A' ℝ) (d_next' : Matrix C' B' ℝ) (hd' : d_next' * d_prev' = 0)
    (P : Matrix A' A ℝ) (Pinv : Matrix A A' ℝ)
    (Q : Matrix B' B ℝ) (Qinv : Matrix B B' ℝ)
    (R : Matrix C' C ℝ) (Rinv : Matrix C C' ℝ)
    (hPP : P * Pinv = 1)
    (hQQ : Q * Qinv = 1) (hQinvQ : Qinv * Q = 1)
    (hRinvR : Rinv * R = 1)
    (hcomm_prev : d_prev' * P = Q * d_prev)
    (hcomm_next : d_next' * Q = R * d_next) :
    Module.finrank ℝ (harmonicSubmodule d_prev d_next) =
      Module.finrank ℝ (harmonicSubmodule d_prev' d_next') := by
  rw [betti_eq_finrank_cocycle_sub_exact d_prev d_next hd,
    betti_eq_finrank_cocycle_sub_exact d_prev' d_next' hd',
    cochain_iso_cocycle_finrank_eq d_next d_next' Q Qinv R Rinv hQQ hQinvQ hRinvR hcomm_next,
    cochain_iso_exact_finrank_eq d_prev d_prev' P Pinv Q Qinv hPP hQQ hQinvQ hcomm_prev]

/-- Specialization to basis-change conjugation on fixed index types `(A, B, C)`:
`d_prev' = Q * d_prev * Pinv` and `d_next' = R * d_next * Qinv` preserve exact Betti numbers. -/
theorem betti_invariant_under_square_conj
    (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ) (hd : d_next * d_prev = 0)
    (P Pinv : Matrix A A ℝ) (Q Qinv : Matrix B B ℝ) (R Rinv : Matrix C C ℝ)
    (hPP : P * Pinv = 1) (hPinvP : Pinv * P = 1)
    (hQQ : Q * Qinv = 1) (hQinvQ : Qinv * Q = 1)
    (hRinvR : Rinv * R = 1) :
    Module.finrank ℝ (harmonicSubmodule d_prev d_next) =
      Module.finrank ℝ (harmonicSubmodule (Q * d_prev * Pinv) (R * d_next * Qinv)) := by
  have hd' : (R * d_next * Qinv) * (Q * d_prev * Pinv) = 0 := by
    calc
      (R * d_next * Qinv) * (Q * d_prev * Pinv)
          = R * d_next * (Qinv * Q) * d_prev * Pinv := by simp [Matrix.mul_assoc]
      _ = R * (d_next * d_prev) * Pinv := by rw [hQinvQ]; simp [Matrix.mul_assoc]
      _ = 0 := by rw [hd]; simp
  have hcp : (Q * d_prev * Pinv) * P = Q * d_prev := by
    rw [Matrix.mul_assoc, hPinvP, Matrix.mul_one]
  have hcn : (R * d_next * Qinv) * Q = R * d_next := by
    rw [Matrix.mul_assoc, hQinvQ, Matrix.mul_one]
  exact betti_invariant_under_cochain_iso d_prev d_next hd
    (Q * d_prev * Pinv) (R * d_next * Qinv) hd'
    P Pinv Q Qinv R Rinv hPP hQQ hQinvQ hRinvR hcp hcn

omit [Fintype B'] [DecidableEq B] [DecidableEq A'] [DecidableEq B'] [DecidableEq C'] in
/-- Orthogonal basis transformations conjugate the full discrete Hodge Laplacian
`Δ' = Q * Δ * Qᵀ`, preserving the entire spectrum as well as harmonic dimension. -/
theorem hodgeLap_orthog_conj
    (d_prev : Matrix B A ℝ) (d_next : Matrix C B ℝ)
    (P : Matrix A' A ℝ) (Q : Matrix B' B ℝ) (R : Matrix C' C ℝ)
    (hP : Pᵀ * P = 1) (hR : Rᵀ * R = 1) :
    hodgeLap (Q * d_prev * Pᵀ) (R * d_next * Qᵀ) =
      Q * hodgeLap d_prev d_next * Qᵀ := by
  unfold hodgeLap
  calc
    (Q * d_prev * Pᵀ) * (Q * d_prev * Pᵀ)ᵀ + (R * d_next * Qᵀ)ᵀ * (R * d_next * Qᵀ)
        = Q * d_prev * (Pᵀ * P) * d_prevᵀ * Qᵀ + Q * d_nextᵀ * (Rᵀ * R) * d_next * Qᵀ := by
          simp [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = Q * (d_prev * d_prevᵀ) * Qᵀ + Q * (d_nextᵀ * d_next) * Qᵀ := by
          rw [hP, hR]
          simp [Matrix.mul_assoc]
    _ = Q * (d_prev * d_prevᵀ + d_nextᵀ * d_next) * Qᵀ := by
          rw [Matrix.mul_add, Matrix.add_mul]

end CochainIsoInvariance

section PoincareDuality

variable {H₁ H₂ : Type*}
variable [AddCommGroup H₁] [Module ℝ H₁] [AddCommGroup H₂] [Module ℝ H₂]

/-- Left non-degeneracy of a real bilinear pairing `B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ`. -/
def NonDegenerateLeft (B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ) : Prop :=
  ∀ x : H₁, (∀ y : H₂, B x y = 0) → x = 0

/-- Right non-degeneracy of a real bilinear pairing `B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ`. -/
def NonDegenerateRight (B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ) : Prop :=
  ∀ y : H₂, (∀ x : H₁, B x y = 0) → y = 0

/-- Full non-degeneracy of a real bilinear Poincaré pairing `B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ`. -/
def NonDegeneratePairing (B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ) : Prop :=
  NonDegenerateLeft B ∧ NonDegenerateRight B

/-- Left non-degeneracy implies injectivity of the adjoint dual map `B : H₁ →ₗ[ℝ] Dual ℝ H₂`. -/
theorem poincare_left_injective (B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ) (hL : NonDegenerateLeft B) :
    Function.Injective B := by
  intro x₁ x₂ h
  apply sub_eq_zero.mp
  apply hL
  intro y
  rw [map_sub, LinearMap.sub_apply, h, sub_self]

/-- Right non-degeneracy is left non-degeneracy of `B.flip`. -/
theorem poincare_flip_nonDegenerateLeft (B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ) (hR : NonDegenerateRight B) :
    NonDegenerateLeft B.flip :=
  fun y hy => hR y hy

/-- Left non-degeneracy implies `dim H₁ ≤ dim H₂` for finite-dimensional real vector spaces. -/
theorem poincare_finrank_le_of_left [FiniteDimensional ℝ H₁] [FiniteDimensional ℝ H₂]
    (B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ) (hL : NonDegenerateLeft B) :
    Module.finrank ℝ H₁ ≤ Module.finrank ℝ H₂ := by
  have h := LinearMap.finrank_le_finrank_of_injective (poincare_left_injective B hL)
  simpa [Subspace.dual_finrank_eq] using h

/-- Right non-degeneracy implies `dim H₂ ≤ dim H₁` for finite-dimensional real vector spaces. -/
theorem poincare_finrank_le_of_right [FiniteDimensional ℝ H₁] [FiniteDimensional ℝ H₂]
    (B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ) (hR : NonDegenerateRight B) :
    Module.finrank ℝ H₂ ≤ Module.finrank ℝ H₁ :=
  poincare_finrank_le_of_left B.flip (poincare_flip_nonDegenerateLeft B hR)

/-- **Poincaré Duality Betti Equality (`B11` / `B14` / `B24`)**:
any non-degenerate bilinear pairing `B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ` enforces `finrank ℝ H₁ = finrank ℝ H₂`. -/
theorem poincare_betti_eq [FiniteDimensional ℝ H₁] [FiniteDimensional ℝ H₂]
    (B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ) (hB : NonDegeneratePairing B) :
    Module.finrank ℝ H₁ = Module.finrank ℝ H₂ :=
  le_antisymm (poincare_finrank_le_of_left B hB.1) (poincare_finrank_le_of_right B hB.2)

/-- **Poincaré Duality Linear Isomorphism**:
any non-degenerate bilinear pairing `B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ` between finite-dimensional spaces
induces the canonical linear equivalence `H₁ ≃ₗ[ℝ] Module.Dual ℝ H₂`. -/
noncomputable def poincare_dual_equiv [FiniteDimensional ℝ H₁] [FiniteDimensional ℝ H₂]
    (B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ) (hB : NonDegeneratePairing B) :
    H₁ ≃ₗ[ℝ] Module.Dual ℝ H₂ := by
  have hinj : Function.Injective B := poincare_left_injective B hB.1
  have hdim : Module.finrank ℝ H₁ = Module.finrank ℝ (Module.Dual ℝ H₂) := by
    rw [Subspace.dual_finrank_eq]
    exact poincare_betti_eq B hB
  have hsurj : Function.Surjective B :=
    (LinearMap.injective_iff_surjective_of_finrank_eq_finrank hdim).mp hinj
  exact LinearEquiv.ofBijective B ⟨hinj, hsurj⟩

/-- Pointwise evaluation formula of `poincare_dual_equiv`. -/
theorem poincare_dual_equiv_apply [FiniteDimensional ℝ H₁] [FiniteDimensional ℝ H₂]
    (B : H₁ →ₗ[ℝ] H₂ →ₗ[ℝ] ℝ) (hB : NonDegeneratePairing B) (x : H₁) (y : H₂) :
    poincare_dual_equiv B hB x y = B x y := rfl

/-- Exact vanishing of the 3-manifold Euler characteristic from Poincaré duality (`β₀ = β₃, β₁ = β₂`). -/
theorem closed_3mfd_euler_zero (β₀ β₁ β₂ β₃ : ℕ) (h03 : β₀ = β₃) (h12 : β₁ = β₂) :
    (β₀ : ℤ) - β₁ + β₂ - β₃ = 0 := by
  omega

/-- Combined Discrete Euler–Poincaré + Poincaré Duality theorem on a 3-cochain complex `K`:
existence of non-degenerate pairings between `H⁰ ↔ H³` and `H¹ ↔ H²` forces exact vanishing of
the simplex Euler characteristic `|V| - |E| + |F| - |T| = 0` (`|V| + |F| = |E| + |T|`). -/
theorem closed_3mfd_poincare_euler_zero {V E F T : Type*}
    [Fintype V] [Fintype E] [Fintype F] [Fintype T]
    [DecidableEq V] [DecidableEq E] [DecidableEq F] [DecidableEq T]
    (K : FiniteCochain3 ℝ V E F T)
    (B03 : LinearMap.ker K.delta0.mulVecLin →ₗ[ℝ] LinearMap.ker K.delta3.mulVecLin →ₗ[ℝ] ℝ)
    (B12 : harmonicSubmodule K.d0 K.d1 →ₗ[ℝ] harmonicSubmodule K.d1 K.d2 →ₗ[ℝ] ℝ)
    (h03 : NonDegeneratePairing B03) (h12 : NonDegeneratePairing B12) :
    (Fintype.card V : ℤ) - Fintype.card E + Fintype.card F - Fintype.card T = 0 ∧
      Fintype.card V + Fintype.card F = Fintype.card E + Fintype.card T := by
  have hb03 : betti0 K = betti3 K := poincare_betti_eq B03 h03
  have hb12 : betti1 K = betti2 K := poincare_betti_eq B12 h12
  have hep := discrete_euler_poincare K
  have hz := closed_3mfd_euler_zero (betti0 K) (betti1 K) (betti2 K) (betti3 K) hb03 hb12
  omega

/-- End-to-end bridge connecting Poincaré Duality (`B14`) → `χ = 0` → Exact SUSY Hodge Kähler–Dirac
Determinant Pairing (`B26`, `SusyHodgeDet.FiniteCochain3.kahler_dirac_sq_det_chi_zero`). -/
theorem closed_3mfd_poincare_susy_hodge_det {V E F T : Type*}
    [Fintype V] [Fintype E] [Fintype F] [Fintype T]
    [DecidableEq V] [DecidableEq E] [DecidableEq F] [DecidableEq T]
    (K : FiniteCochain3 ℝ V E F T)
    (B03 : LinearMap.ker K.delta0.mulVecLin →ₗ[ℝ] LinearMap.ker K.delta3.mulVecLin →ₗ[ℝ] ℝ)
    (B12 : harmonicSubmodule K.d0 K.d1 →ₗ[ℝ] harmonicSubmodule K.d1 K.d2 →ₗ[ℝ] ℝ)
    (h03 : NonDegeneratePairing B03) (h12 : NonDegeneratePairing B12)
    (x : ℝ) (hx : x ≠ 0) :
    (K.delta0 + x • (1 : Matrix V V ℝ)).det *
      (K.delta1 + x • (1 : Matrix E E ℝ)).det *
      (K.delta2 + x • (1 : Matrix F F ℝ)).det *
      (K.delta3 + x • (1 : Matrix T T ℝ)).det =
    ((K.delta1 + x • (1 : Matrix E E ℝ)).det *
      (K.delta3 + x • (1 : Matrix T T ℝ)).det) ^ 2 :=
  K.kahler_dirac_sq_det_chi_zero
    (closed_3mfd_poincare_euler_zero K B03 B12 h03 h12).2 x hx

end PoincareDuality

section StokesPairings

variable {V₀ V₁ V₂ W_prev W₀ W₁ : Type*}
variable [AddCommGroup V₀] [Module ℝ V₀]
variable [AddCommGroup V₁] [Module ℝ V₁]
variable [AddCommGroup V₂] [Module ℝ V₂]
variable [AddCommGroup W_prev] [Module ℝ W_prev]
variable [AddCommGroup W₀] [Module ℝ W₀]
variable [AddCommGroup W₁] [Module ℝ W₁]

/-- **Discrete Stokes Pairing Vanishing on Exact Coboundaries (`B11` / `B14` / `B24`)**:
if a bilinear pairing `pair₁ : V₁ × W₀ → ℝ` satisfies discrete Stokes / Leibniz integration by
parts `pair₁ (dV α) β = s * pair₀ α (dW β)` and `β` is a closed cocycle (`dW β = 0`), then
pairing `β` with any exact coboundary `dV α` vanishes identically. -/
theorem stokes_pairing_exact_zero
    (dV : V₀ →ₗ[ℝ] V₁) (dW : W₀ →ₗ[ℝ] W₁)
    (pair₁ : V₁ →ₗ[ℝ] W₀ →ₗ[ℝ] ℝ) (pair₀ : V₀ →ₗ[ℝ] W₁ →ₗ[ℝ] ℝ) (s : ℝ)
    (hstokes : ∀ α β, pair₁ (dV α) β = s * pair₀ α (dW β))
    (α : V₀) {β : W₀} (hβ : dW β = 0) :
    pair₁ (dV α) β = 0 := by
  rw [hstokes α β, hβ, map_zero, mul_zero]

/-- **Discrete Stokes Cohomology Invariance (Left Shift)**:
adding any exact coboundary `dV α` to `x` leaves `pair₁ x β` strictly invariant whenever `dW β = 0`. -/
theorem stokes_pairing_cohomology_invariant
    (dV : V₀ →ₗ[ℝ] V₁) (dW : W₀ →ₗ[ℝ] W₁)
    (pair₁ : V₁ →ₗ[ℝ] W₀ →ₗ[ℝ] ℝ) (pair₀ : V₀ →ₗ[ℝ] W₁ →ₗ[ℝ] ℝ) (s : ℝ)
    (hstokes : ∀ α β, pair₁ (dV α) β = s * pair₀ α (dW β))
    (x : V₁) (α : V₀) {β : W₀} (hβ : dW β = 0) :
    pair₁ (x + dV α) β = pair₁ x β := by
  rw [map_add, LinearMap.add_apply, stokes_pairing_exact_zero dV dW pair₁ pair₀ s hstokes α hβ,
    add_zero]

/-- **Discrete Stokes Vanishing on Right Exact Coboundaries**:
if `pair₁ x (dW_prev γ) = t * pair₂ (dV_next x) γ` and `x` is closed (`dV_next x = 0`), then
`pair₁ x (dW_prev γ) = 0`. -/
theorem stokes_pairing_right_exact_zero
    (dV_next : V₁ →ₗ[ℝ] V₂) (dW_prev : W_prev →ₗ[ℝ] W₀)
    (pair₁ : V₁ →ₗ[ℝ] W₀ →ₗ[ℝ] ℝ) (pair₂ : V₂ →ₗ[ℝ] W_prev →ₗ[ℝ] ℝ) (t : ℝ)
    (hstokesR : ∀ x γ, pair₁ x (dW_prev γ) = t * pair₂ (dV_next x) γ)
    {x : V₁} (hx : dV_next x = 0) (γ : W_prev) :
    pair₁ x (dW_prev γ) = 0 := by
  rw [hstokesR x γ, hx, map_zero, LinearMap.zero_apply, mul_zero]

/-- **Bilateral Discrete Stokes Cohomology Invariance (`CochainCup` pairing, `B11` / `B14`)**:
for closed cocycles `x` (`dV_next x = 0`) and `β` (`dW β = 0`) in complexes with `dV_next ∘ dV = 0`,
shifting BOTH arguments by exact coboundaries leaves `pair₁ x β` identically invariant. -/
theorem stokes_pairing_both_cohomology_invariant
    (dV : V₀ →ₗ[ℝ] V₁) (dV_next : V₁ →ₗ[ℝ] V₂) (hdV : ∀ α, dV_next (dV α) = 0)
    (dW_prev : W_prev →ₗ[ℝ] W₀) (dW : W₀ →ₗ[ℝ] W₁)
    (pair₁ : V₁ →ₗ[ℝ] W₀ →ₗ[ℝ] ℝ) (pair₀ : V₀ →ₗ[ℝ] W₁ →ₗ[ℝ] ℝ)
    (pair₂ : V₂ →ₗ[ℝ] W_prev →ₗ[ℝ] ℝ) (s t : ℝ)
    (hstokesL : ∀ α β, pair₁ (dV α) β = s * pair₀ α (dW β))
    (hstokesR : ∀ x γ, pair₁ x (dW_prev γ) = t * pair₂ (dV_next x) γ)
    {x : V₁} (hx : dV_next x = 0) {β : W₀} (hβ : dW β = 0)
    (α : V₀) (γ : W_prev) :
    pair₁ (x + dV α) (β + dW_prev γ) = pair₁ x β := by
  have hx' : dV_next (x + dV α) = 0 := by rw [map_add, hx, hdV α, add_zero]
  rw [map_add, stokes_pairing_right_exact_zero dV_next dW_prev pair₁ pair₂ t hstokesR hx' γ,
    add_zero, stokes_pairing_cohomology_invariant dV dW pair₁ pair₀ s hstokesL x α hβ]

/-- **Discrete Topological Charge `Q_top(F) = ∫ F ∪ F` Gauge/Cohomology Invariance (`B11` / `B14`)**:
for any closed 2-form field strength `F` (`d₂ F = 0`) and bilinear cup-pairing satisfying graded
Stokes integration by parts on both arguments with `d₂ ∘ d₁ = 0`, shifting `F ↦ F + d₁ δA`
preserves the quadratic topological charge `cupPair F F` identically. -/
theorem topologicalCharge_cohomology_invariant
    (d₁ : V₀ →ₗ[ℝ] V₁) (d₂ : V₁ →ₗ[ℝ] V₂) (hd : ∀ δA, d₂ (d₁ δA) = 0)
    (cupPair : V₁ →ₗ[ℝ] V₁ →ₗ[ℝ] ℝ)
    (pairL : V₀ →ₗ[ℝ] V₂ →ₗ[ℝ] ℝ) (pairR : V₂ →ₗ[ℝ] V₀ →ₗ[ℝ] ℝ) (s t : ℝ)
    (hstokesL : ∀ δA G, cupPair (d₁ δA) G = s * pairL δA (d₂ G))
    (hstokesR : ∀ G δA, cupPair G (d₁ δA) = t * pairR (d₂ G) δA)
    {F : V₁} (hF : d₂ F = 0) (δA : V₀) :
    cupPair (F + d₁ δA) (F + d₁ δA) = cupPair F F :=
  stokes_pairing_both_cohomology_invariant d₁ d₂ hd d₁ d₂ cupPair pairL pairR s t
    hstokesL hstokesR hF hF δA δA

end StokesPairings

end Pillar2CohomologyAndPoincare

/-! ## Pillar 3: Exact `1/N_c` Casimir, Asymptotic-Freedom, Strong-Coupling, & `N_f / N_c` Induced-Stiffness Scaling Inequalities (`B46` / `B50`) -/

section Pillar3LargeNScaling

/-- Fundamental quadratic Casimir `C_F(N) = (N² - 1) / (2 N)` of `SU(N)`. -/
noncomputable def casimirFund (N : ℝ) : ℝ :=
  (N ^ 2 - 1) / (2 * N)

/-- Adjoint quadratic Casimir `C_A(N) = N` of `SU(N)`. -/
def casimirAdj (N : ℝ) : ℝ :=
  N

/-- One-loop Yang–Mills beta-function coefficient `b₀(N, N_f) = (11/3) N - (2/3) N_f`. -/
noncomputable def beta0OneLoop (N N_f : ℝ) : ℝ :=
  (11 / 3 : ℝ) * N - (2 / 3 : ℝ) * N_f

/-- Induced-stiffness to critical-coupling ratio
`R(N_f, N) = (c_ind * N_f * N) / (c_crit * N²)` governing the `β₀ = 0` multi-flavor
induced gauge-stiffness staircase (`B46` / `B50`). -/
noncomputable def stiffnessRatio (c_ind c_crit N_f N : ℝ) : ℝ :=
  (c_ind * N_f * N) / (c_crit * N ^ 2)

/-- Leading strong-coupling Wilson plaquette expectation `⟨P⟩_SC(β, N) = β / (2 N²)`. -/
noncomputable def strongPlaq (β N : ℝ) : ℝ :=
  β / (2 * N ^ 2)

/-- Leading strong-coupling area-law string tension `σ_SC(β, N) = -log(β / (2 N²))`. -/
noncomputable def strongStringTension (β N : ℝ) : ℝ :=
  -Real.log (β / (2 * N ^ 2))

/-- Exact `U(1)` / `N = 1` value: `C_F(1) = 0`. -/
theorem casimirFund_one : casimirFund 1 = 0 := by
  unfold casimirFund; norm_num

/-- Exact `SU(2)` fundamental Casimir: `C_F(2) = 3 / 4`. -/
theorem casimirFund_two : casimirFund 2 = 3 / 4 := by
  unfold casimirFund; norm_num

/-- Exact `SU(3)` fundamental Casimir: `C_F(3) = 4 / 3`. -/
theorem casimirFund_three : casimirFund 3 = 4 / 3 := by
  unfold casimirFund; norm_num

/-- Strict `SU(2) < SU(3)` fundamental Casimir ordering: `3 / 4 < 4 / 3`. -/
theorem casimirFund_two_lt_three : casimirFund 2 < casimirFund 3 := by
  rw [casimirFund_two, casimirFund_three]; norm_num

/-- Strict positivity of `C_F(N)` for all `N > 1` (in particular all `N ≥ 2`). -/
theorem casimirFund_pos {N : ℝ} (hN : 1 < N) : 0 < casimirFund N := by
  unfold casimirFund
  have hnum : 0 < N ^ 2 - 1 := by nlinarith
  have hden : 0 < 2 * N := by linarith
  exact div_pos hnum hden

/-- Strict positivity of `C_F(N)` for all `N ≥ 2`. -/
theorem casimirFund_pos_ge_two {N : ℝ} (hN : 2 ≤ N) : 0 < casimirFund N :=
  casimirFund_pos (by linarith)

/-- Exact upper bound `C_F(N) < N / 2` for all `N > 0`. -/
theorem casimirFund_lt_half_N {N : ℝ} (hN : 0 < N) : casimirFund N < N / 2 := by
  unfold casimirFund
  have hden : 0 < 2 * N := by linarith
  have hdiff : N / 2 - (N ^ 2 - 1) / (2 * N) = 1 / (2 * N) := by
    field_simp [hN.ne']
    ring
  have hpos : 0 < 1 / (2 * N) := div_pos one_pos hden
  linarith

/-- Strict domination of the adjoint Casimir over the fundamental Casimir: `C_F(N) < C_A(N)`
for all `N > 0`. -/
theorem casimirFund_lt_casimirAdj {N : ℝ} (hN : 0 < N) : casimirFund N < casimirAdj N := by
  have h1 := casimirFund_lt_half_N hN
  unfold casimirAdj
  linarith

/-- Strict monotonicity of the fundamental Casimir in `N > 0`: `N₁ < N₂ → C_F(N₁) < C_F(N₂)`. -/
theorem casimirFund_strictMono {N₁ N₂ : ℝ} (hN₁ : 0 < N₁) (hlt : N₁ < N₂) :
    casimirFund N₁ < casimirFund N₂ := by
  unfold casimirFund
  have hN₂ : 0 < N₂ := lt_trans hN₁ hlt
  have hdiff :
      (N₂ ^ 2 - 1) / (2 * N₂) - (N₁ ^ 2 - 1) / (2 * N₁) =
        (N₂ - N₁) * (N₁ * N₂ + 1) / (2 * N₁ * N₂) := by
    field_simp [hN₁.ne', hN₂.ne']
    ring
  have hpos : 0 < (N₂ - N₁) * (N₁ * N₂ + 1) / (2 * N₁ * N₂) := by
    apply div_pos
    · exact mul_pos (by linarith) (by nlinarith)
    · positivity
  linarith

/-- Exact closed form of the Casimir ratio `C_F(N) / C_A(N) = (N² - 1) / (2 N²)`. -/
theorem casimirFund_div_casimirAdj {N : ℝ} (hN : N ≠ 0) :
    casimirFund N / casimirAdj N = (N ^ 2 - 1) / (2 * N ^ 2) := by
  unfold casimirFund casimirAdj
  field_simp [hN]

/-- Universal Casimir ratio upper bound `C_F(N) / C_A(N) < 1 / 2` for all `N ≠ 0`. -/
theorem casimir_ratio_lt_half {N : ℝ} (hN : N ≠ 0) :
    casimirFund N / casimirAdj N < 1 / 2 := by
  rw [casimirFund_div_casimirAdj hN]
  have hN2 : 0 < N ^ 2 := sq_pos_of_ne_zero hN
  have hdiff : 1 / 2 - (N ^ 2 - 1) / (2 * N ^ 2) = 1 / (2 * N ^ 2) := by
    field_simp [hN]
    ring
  have hpos : 0 < 1 / (2 * N ^ 2) := div_pos one_pos (by linarith)
  linarith

/-- Strict monotonicity of the Casimir ratio `C_F(N) / C_A(N)` for `N > 0`. -/
theorem casimir_ratio_strictMono {N₁ N₂ : ℝ} (hN₁ : 0 < N₁) (hlt : N₁ < N₂) :
    casimirFund N₁ / casimirAdj N₁ < casimirFund N₂ / casimirAdj N₂ := by
  have hN₂ : 0 < N₂ := lt_trans hN₁ hlt
  rw [casimirFund_div_casimirAdj hN₁.ne', casimirFund_div_casimirAdj hN₂.ne']
  have hdiff :
      (N₂ ^ 2 - 1) / (2 * N₂ ^ 2) - (N₁ ^ 2 - 1) / (2 * N₁ ^ 2) =
        (N₂ - N₁) * (N₂ + N₁) / (2 * N₁ ^ 2 * N₂ ^ 2) := by
    field_simp [hN₁.ne', hN₂.ne']
    ring
  have hpos : 0 < (N₂ - N₁) * (N₂ + N₁) / (2 * N₁ ^ 2 * N₂ ^ 2) := by
    apply div_pos
    · exact mul_pos (by linarith) (by linarith)
    · positivity
  linarith

/-- Exact one-loop asymptotic-freedom threshold: `b₀(N, N_f) > 0 ↔ 2 N_f < 11 N`. -/
theorem beta0OneLoop_pos_iff (N N_f : ℝ) :
    0 < beta0OneLoop N N_f ↔ 2 * N_f < 11 * N := by
  unfold beta0OneLoop
  constructor <;> intro h <;> linarith

/-- Exact `SU(2)` one-loop asymptotic-freedom bound: `b₀(2, N_f) > 0 ↔ N_f < 11`. -/
theorem beta0OneLoop_su2_pos_iff (N_f : ℝ) :
    0 < beta0OneLoop 2 N_f ↔ N_f < 11 := by
  rw [beta0OneLoop_pos_iff]
  constructor <;> intro h <;> linarith

/-- Exact `SU(3)` one-loop asymptotic-freedom bound: `b₀(3, N_f) > 0 ↔ 2 N_f < 33` (`N_f < 16.5`). -/
theorem beta0OneLoop_su3_pos_iff (N_f : ℝ) :
    0 < beta0OneLoop 3 N_f ↔ 2 * N_f < 33 := by
  rw [beta0OneLoop_pos_iff]
  constructor <;> intro h <;> linarith

/-- One-loop `b₀` strictly decreases as the flavor count `N_f` increases (fermion screening). -/
theorem beta0OneLoop_strictAnti_Nf {N N_f₁ N_f₂ : ℝ} (h : N_f₁ < N_f₂) :
    beta0OneLoop N N_f₂ < beta0OneLoop N N_f₁ := by
  unfold beta0OneLoop; linarith

/-- Exact `1 / N_c` cancellation law for the induced stiffness-to-critical ratio (`B46` / `B50`):
`stiffnessRatio c_ind c_crit N_f N = (c_ind * N_f) / (c_crit * N)` for all `N ≠ 0`. -/
theorem stiffnessRatio_eq {c_ind c_crit N_f N : ℝ} (hN : N ≠ 0) :
    stiffnessRatio c_ind c_crit N_f N = (c_ind * N_f) / (c_crit * N) := by
  unfold stiffnessRatio
  have h1 : c_ind * N_f * N / (c_crit * N ^ 2) = (c_ind * N_f * N) / (c_crit * N * N) := by
    ring_nf
  rw [h1, mul_div_mul_right _ _ hN]

/-- Strict positivity of `stiffnessRatio` for positive couplings, flavors, and colors. -/
theorem stiffnessRatio_pos {c_ind c_crit N_f N : ℝ}
    (hci : 0 < c_ind) (hcc : 0 < c_crit) (hNf : 0 < N_f) (hN : 0 < N) :
    0 < stiffnessRatio c_ind c_crit N_f N := by
  rw [stiffnessRatio_eq hN.ne']
  exact div_pos (mul_pos hci hNf) (mul_pos hcc hN)

/-- Strict `1 / N_c` suppression of induced stiffness: increasing `N_c` strictly decreases
`stiffnessRatio c_ind c_crit N_f N`. -/
theorem stiffnessRatio_strictAnti_N {c_ind c_crit N_f N₁ N₂ : ℝ}
    (hci : 0 < c_ind) (hcc : 0 < c_crit) (hNf : 0 < N_f)
    (hN₁ : 0 < N₁) (hlt : N₁ < N₂) :
    stiffnessRatio c_ind c_crit N_f N₂ < stiffnessRatio c_ind c_crit N_f N₁ := by
  have hN₂ : 0 < N₂ := lt_trans hN₁ hlt
  rw [stiffnessRatio_eq hN₁.ne', stiffnessRatio_eq hN₂.ne']
  have hdiff :
      (c_ind * N_f) / (c_crit * N₁) - (c_ind * N_f) / (c_crit * N₂) =
        (c_ind * N_f * (N₂ - N₁)) / (c_crit * N₁ * N₂) := by
    field_simp [hcc.ne', hN₁.ne', hN₂.ne']
  have hpos : 0 < (c_ind * N_f * (N₂ - N₁)) / (c_crit * N₁ * N₂) := by
    apply div_pos
    · exact mul_pos (mul_pos hci hNf) (by linarith)
    · exact mul_pos (mul_pos hcc hN₁) hN₂
  linarith

/-- **Exact Three-Group Induced-Stiffness Staircase (`B46` / `B50`)**:
for EVERY positive `c_ind, c_crit, N_f`, `SU(3) < SU(2) < U(1)`. -/
theorem three_group_stiffness_staircase {c_ind c_crit N_f : ℝ}
    (hci : 0 < c_ind) (hcc : 0 < c_crit) (hNf : 0 < N_f) :
    stiffnessRatio c_ind c_crit N_f 3 < stiffnessRatio c_ind c_crit N_f 2 ∧
      stiffnessRatio c_ind c_crit N_f 2 < stiffnessRatio c_ind c_crit N_f 1 :=
  ⟨stiffnessRatio_strictAnti_N hci hcc hNf (by norm_num) (by norm_num),
   stiffnessRatio_strictAnti_N hci hcc hNf (by norm_num) (by norm_num)⟩

/-- Exact `1 : 1/2 : 1/3` scaling ratios of the `U(1) : SU(2) : SU(3)` induced stiffnesses. -/
theorem three_group_stiffness_exact_ratios (c_ind c_crit N_f : ℝ) :
    stiffnessRatio c_ind c_crit N_f 2 = (1 / 2 : ℝ) * stiffnessRatio c_ind c_crit N_f 1 ∧
      stiffnessRatio c_ind c_crit N_f 3 = (1 / 3 : ℝ) * stiffnessRatio c_ind c_crit N_f 1 := by
  unfold stiffnessRatio
  constructor <;> ring

/-- **Simultaneous Separation Window Existence Theorem (`B46` / `B50`)**:
for any positive `c_ind, c_crit`, there exists `N_f > 0` strictly separating the three gauge groups
with `U(1)` above threshold (`> 1`), `SU(3)` below threshold (`< 1`), and strict staircase
`SU(3) < SU(2) < U(1)`. -/
theorem three_group_separation_window_exists {c_ind c_crit : ℝ}
    (hci : 0 < c_ind) (hcc : 0 < c_crit) :
    ∃ N_f : ℝ, 0 < N_f ∧
      1 < stiffnessRatio c_ind c_crit N_f 1 ∧
      stiffnessRatio c_ind c_crit N_f 3 < 1 ∧
      stiffnessRatio c_ind c_crit N_f 3 < stiffnessRatio c_ind c_crit N_f 2 ∧
      stiffnessRatio c_ind c_crit N_f 2 < stiffnessRatio c_ind c_crit N_f 1 := by
  refine ⟨(5 / 2 : ℝ) * (c_crit / c_ind), ?_, ?_, ?_, ?_⟩
  · positivity
  · rw [stiffnessRatio_eq (by norm_num)]
    have hval : c_ind * ((5 / 2 : ℝ) * (c_crit / c_ind)) / (c_crit * 1) = 5 / 2 := by
      field_simp [hci.ne', hcc.ne']
    rw [hval]; norm_num
  · rw [stiffnessRatio_eq (by norm_num)]
    have hval : c_ind * ((5 / 2 : ℝ) * (c_crit / c_ind)) / (c_crit * 3) = 5 / 6 := by
      field_simp [hci.ne', hcc.ne']
      ring
    rw [hval]; norm_num
  · exact three_group_stiffness_staircase hci hcc (by positivity)

/-- Refined separation window witnessing `SU(3) < 1 < SU(2) < U(1)` simultaneously (matching the
`B46`/`B50` regime where `U(1)` and `SU(2)` deconfine while `SU(3)` remains confined). -/
theorem three_group_su2_above_su3_below_window {c_ind c_crit : ℝ}
    (hci : 0 < c_ind) (hcc : 0 < c_crit) :
    ∃ N_f : ℝ, 0 < N_f ∧
      stiffnessRatio c_ind c_crit N_f 3 < 1 ∧
      1 < stiffnessRatio c_ind c_crit N_f 2 ∧
      stiffnessRatio c_ind c_crit N_f 2 < stiffnessRatio c_ind c_crit N_f 1 := by
  refine ⟨(5 / 2 : ℝ) * (c_crit / c_ind), by positivity, ?_, ?_, ?_⟩
  · rw [stiffnessRatio_eq (by norm_num)]
    have hval : c_ind * ((5 / 2 : ℝ) * (c_crit / c_ind)) / (c_crit * 3) = 5 / 6 := by
      field_simp [hci.ne', hcc.ne']; ring
    rw [hval]; norm_num
  · rw [stiffnessRatio_eq (by norm_num)]
    have hval : c_ind * ((5 / 2 : ℝ) * (c_crit / c_ind)) / (c_crit * 2) = 5 / 4 := by
      field_simp [hci.ne', hcc.ne']; ring
    rw [hval]; norm_num
  · exact (three_group_stiffness_staircase hci hcc (by positivity)).2

/-- Strict positivity of the strong-coupling plaquette `β / (2 N²)` for `β > 0, N > 0`. -/
theorem strongPlaq_pos {β N : ℝ} (hβ : 0 < β) (hN : 0 < N) :
    0 < strongPlaq β N := by
  unfold strongPlaq
  positivity

/-- Strict `1 / N²` suppression of the strong-coupling plaquette expectation for `β > 0`. -/
theorem strongPlaq_strictAnti_N {β N₁ N₂ : ℝ} (hβ : 0 < β) (hN₁ : 0 < N₁) (hlt : N₁ < N₂) :
    strongPlaq β N₂ < strongPlaq β N₁ := by
  unfold strongPlaq
  have hN₂ : 0 < N₂ := lt_trans hN₁ hlt
  have hden : 2 * N₁ ^ 2 < 2 * N₂ ^ 2 := by nlinarith
  exact div_lt_div_of_pos_left hβ (by positivity) hden

/-- Exact three-group strong-coupling plaquette hierarchy: `⟨P⟩_{SU(3)} < ⟨P⟩_{SU(2)} < ⟨P⟩_{U(1)}`. -/
theorem strongPlaq_three_group_hierarchy {β : ℝ} (hβ : 0 < β) :
    strongPlaq β 3 < strongPlaq β 2 ∧ strongPlaq β 2 < strongPlaq β 1 :=
  ⟨strongPlaq_strictAnti_N hβ (by norm_num) (by norm_num),
   strongPlaq_strictAnti_N hβ (by norm_num) (by norm_num)⟩

/-- Strict positivity of the strong-coupling string tension whenever `0 < β < 2 N²`. -/
theorem strongStringTension_pos {β N : ℝ} (hβ : 0 < β) (hN : 0 < N) (hsmall : β < 2 * N ^ 2) :
    0 < strongStringTension β N := by
  unfold strongStringTension
  have hlt1 : β / (2 * N ^ 2) < 1 := (div_lt_one (by positivity)).mpr hsmall
  have hpos : 0 < β / (2 * N ^ 2) := by positivity
  have hlog : Real.log (β / (2 * N ^ 2)) < 0 := Real.log_neg hpos hlt1
  linarith

/-- Universal strict monotonicity of strong-coupling string tension in `N > 0`:
`σ_SC(β, N₁) < σ_SC(β, N₂)` whenever `0 < β` and `0 < N₁ < N₂`. -/
theorem strongStringTension_strictMono_N {β N₁ N₂ : ℝ}
    (hβ : 0 < β) (hN₁ : 0 < N₁) (hlt : N₁ < N₂) :
    strongStringTension β N₁ < strongStringTension β N₂ := by
  have hN₂ : 0 < N₂ := lt_trans hN₁ hlt
  have hplaq_lt : strongPlaq β N₂ < strongPlaq β N₁ := strongPlaq_strictAnti_N hβ hN₁ hlt
  have hplaq_pos : 0 < strongPlaq β N₂ := strongPlaq_pos hβ hN₂
  have hlog := Real.log_lt_log hplaq_pos hplaq_lt
  simp only [strongStringTension, strongPlaq] at hlog ⊢
  linarith

/-- Exact three-group strong-coupling string-tension hierarchy:
`σ_SC(β, 1) < σ_SC(β, 2) < σ_SC(β, 3)` for all `β > 0`. -/
theorem strongStringTension_three_group_hierarchy {β : ℝ} (hβ : 0 < β) :
    strongStringTension β 1 < strongStringTension β 2 ∧
      strongStringTension β 2 < strongStringTension β 3 :=
  ⟨strongStringTension_strictMono_N hβ (by norm_num) (by norm_num),
   strongStringTension_strictMono_N hβ (by norm_num) (by norm_num)⟩

/-- Exact `β`-independent strong-coupling string-tension step formula:
`σ_SC(β, N₂) - σ_SC(β, N₁) = 2 log(N₂ / N₁)`. -/
theorem strongStringTension_diff_eq {β N₁ N₂ : ℝ} (hβ : 0 < β) (hN₁ : 0 < N₁) (hN₂ : 0 < N₂) :
    strongStringTension β N₂ - strongStringTension β N₁ = 2 * Real.log (N₂ / N₁) := by
  unfold strongStringTension
  have hp1 : 0 < β / (2 * N₁ ^ 2) := by positivity
  have hp2 : 0 < β / (2 * N₂ ^ 2) := by positivity
  have hratio : (β / (2 * N₁ ^ 2)) / (β / (2 * N₂ ^ 2)) = (N₂ / N₁) ^ 2 := by
    field_simp [hβ.ne', hN₁.ne', hN₂.ne']
  calc
    -Real.log (β / (2 * N₂ ^ 2)) - -Real.log (β / (2 * N₁ ^ 2))
        = Real.log (β / (2 * N₁ ^ 2)) - Real.log (β / (2 * N₂ ^ 2)) := by ring
    _ = Real.log ((β / (2 * N₁ ^ 2)) / (β / (2 * N₂ ^ 2))) :=
          (Real.log_div hp1.ne' hp2.ne').symm
    _ = Real.log ((N₂ / N₁) ^ 2) := by rw [hratio]
    _ = 2 * Real.log (N₂ / N₁) := by rw [Real.log_pow]; norm_num

end Pillar3LargeNScaling

/-! ## Pillar 4: Exact Regge Deficit Convexity, Bias–Variance / CV Identity, & Gauss–Bonnet Hub-Recoil Lower Bounds (`B22` / `B26` / `B36` / `B47`) -/

section Pillar4ReggeConvexityAndHubRecoil

section ReggeHinge

variable {E : Type*} [Fintype E]

/-- Quadratic discrete Regge hinge-valence action `S_Regge(k; k₀) = ∑_e (k_e - k₀)²`. -/
def reggeHingeAction (k : E → ℝ) (k0 : ℝ) : ℝ :=
  ∑ e, (k e - k0) ^ 2

/-- Empirical mean hinge valence `k̄ = (1 / |E|) ∑_e k_e`. -/
noncomputable def meanVal (k : E → ℝ) : ℝ :=
  (∑ e, k e) / (Fintype.card E : ℝ)

/-- Empirical hinge-valence variance `Var(k) = (1 / |E|) ∑_e (k_e - k̄)²`. -/
noncomputable def varVal (k : E → ℝ) : ℝ :=
  (∑ e, (k e - meanVal k) ^ 2) / (Fintype.card E : ℝ)

/-- Universal non-negativity of the quadratic Regge hinge action. -/
theorem reggeHingeAction_nonneg (k : E → ℝ) (k0 : ℝ) :
    0 ≤ reggeHingeAction k k0 :=
  Finset.sum_nonneg fun e _ => sq_nonneg (k e - k0)

/-- Exact zero characterization: `S_Regge(k; k₀) = 0 ↔ ∀ e, k_e = k₀`. -/
theorem reggeHingeAction_eq_zero_iff (k : E → ℝ) (k0 : ℝ) :
    reggeHingeAction k k0 = 0 ↔ ∀ e, k e = k0 := by
  unfold reggeHingeAction
  rw [Finset.sum_eq_zero_iff_of_nonneg fun e _ => sq_nonneg (k e - k0)]
  constructor
  · intro h e
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp (h e (Finset.mem_univ e)))
  · intro h e _
    rw [h e, sub_self]
    norm_num

/-- Centered deviations sum to zero on any nonempty finite hinge set: `∑_e (k_e - k̄) = 0`. -/
theorem sum_sub_meanVal_eq_zero [Nonempty E] (k : E → ℝ) :
    ∑ e, (k e - meanVal k) = 0 := by
  have hcard : (Fintype.card E : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  unfold meanVal
  field_simp [hcard]
  ring

/-- **Exact Bias–Variance / Parallel-Axis Identity (`B22` / `B47`)**:
`∑_e (k_e - k₀)² = ∑_e (k_e - k̄)² + |E| (k̄ - k₀)²`. -/
theorem reggeHingeAction_bias_variance [Nonempty E] (k : E → ℝ) (k0 : ℝ) :
    reggeHingeAction k k0 =
      ∑ e, (k e - meanVal k) ^ 2 + (Fintype.card E : ℝ) * (meanVal k - k0) ^ 2 := by
  unfold reggeHingeAction
  have hexpand : ∀ e : E,
      (k e - k0) ^ 2 =
        (k e - meanVal k) ^ 2 + 2 * (meanVal k - k0) * (k e - meanVal k) + (meanVal k - k0) ^ 2 := by
    intro e; ring
  simp_rw [hexpand]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
    sum_sub_meanVal_eq_zero k, mul_zero, add_zero, Finset.sum_const, Finset.card_univ,
    nsmul_eq_mul]

/-- Exact global minimization in target valence `k₀`: `S_Regge(k; k̄) ≤ S_Regge(k; k₀)`. -/
theorem reggeHingeAction_min_at_mean [Nonempty E] (k : E → ℝ) (k0 : ℝ) :
    reggeHingeAction k (meanVal k) ≤ reggeHingeAction k k0 := by
  rw [reggeHingeAction_bias_variance k k0]
  unfold reggeHingeAction
  have hterm : 0 ≤ (Fintype.card E : ℝ) * (meanVal k - k0) ^ 2 := by positivity
  linarith

/-- Uniqueness of the global target-valence minimizer:
`S_Regge(k; k₀) = S_Regge(k; k̄) ↔ k₀ = k̄`. -/
theorem reggeHingeAction_eq_min_iff [Nonempty E] (k : E → ℝ) (k0 : ℝ) :
    reggeHingeAction k k0 = reggeHingeAction k (meanVal k) ↔ k0 = meanVal k := by
  rw [reggeHingeAction_bias_variance k k0]
  unfold reggeHingeAction
  have hcard : (Fintype.card E : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  constructor
  · intro h
    have hmul : (Fintype.card E : ℝ) * (meanVal k - k0) ^ 2 = 0 := by linarith
    have hsq : (meanVal k - k0) ^ 2 = 0 := (mul_eq_zero.mp hmul).resolve_left hcard
    linarith [sq_eq_zero_iff.mp hsq]
  · intro h
    rw [h, sub_self]
    ring

/-- Exact bias lower bound: `|E| (k̄ - k₀)² ≤ S_Regge(k; k₀)`. -/
theorem reggeHingeAction_bias_lower_bound [Nonempty E] (k : E → ℝ) (k0 : ℝ) :
    (Fintype.card E : ℝ) * (meanVal k - k0) ^ 2 ≤ reggeHingeAction k k0 := by
  rw [reggeHingeAction_bias_variance k k0]
  have hvar : 0 ≤ ∑ e, (k e - meanVal k) ^ 2 := Finset.sum_nonneg fun e _ => sq_nonneg _
  linarith

/-- Exact equality characterization in the bias lower bound:
`S_Regge(k; k₀) = |E| (k̄ - k₀)² ↔ ∀ e, k_e = k̄` (zero valence disorder). -/
theorem reggeHingeAction_bias_lower_bound_eq_iff [Nonempty E] (k : E → ℝ) (k0 : ℝ) :
    reggeHingeAction k k0 = (Fintype.card E : ℝ) * (meanVal k - k0) ^ 2 ↔
      ∀ e, k e = meanVal k := by
  rw [reggeHingeAction_bias_variance k k0]
  constructor
  · intro h
    have hzero : reggeHingeAction k (meanVal k) = 0 := by
      unfold reggeHingeAction; linarith
    exact (reggeHingeAction_eq_zero_iff k (meanVal k)).mp hzero
  · intro h
    have hzero : ∑ e, (k e - meanVal k) ^ 2 = 0 :=
      (reggeHingeAction_eq_zero_iff k (meanVal k)).mpr h
    linarith

/-- Exact quadratic convex-combination identity for `reggeHingeAction`:
`S((1 - t) k₁ + t k₂) = (1 - t) S(k₁) + t S(k₂) - t (1 - t) ∑_e (k₁ e - k₂ e)²`. -/
theorem reggeHingeAction_convex_combo (k₁ k₂ : E → ℝ) (k0 t : ℝ) :
    reggeHingeAction (fun e => (1 - t) * k₁ e + t * k₂ e) k0 =
      (1 - t) * reggeHingeAction k₁ k0 + t * reggeHingeAction k₂ k0 -
        t * (1 - t) * ∑ e, (k₁ e - k₂ e) ^ 2 := by
  unfold reggeHingeAction
  have hpt : ∀ e : E,
      ((1 - t) * k₁ e + t * k₂ e - k0) ^ 2 =
        (1 - t) * (k₁ e - k0) ^ 2 + t * (k₂ e - k0) ^ 2 - t * (1 - t) * (k₁ e - k₂ e) ^ 2 := by
    intro e; ring
  simp_rw [hpt]
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
    ← Finset.mul_sum]

/-- Universal convexity of the quadratic Regge hinge action in the hinge-valence field `k`. -/
theorem reggeHingeAction_convex (k₁ k₂ : E → ℝ) (k0 t : ℝ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    reggeHingeAction (fun e => (1 - t) * k₁ e + t * k₂ e) k0 ≤
      (1 - t) * reggeHingeAction k₁ k0 + t * reggeHingeAction k₂ k0 := by
  rw [reggeHingeAction_convex_combo]
  have hpen : 0 ≤ t * (1 - t) * ∑ e, (k₁ e - k₂ e) ^ 2 := by
    apply mul_nonneg (mul_nonneg ht0 (by linarith))
    exact Finset.sum_nonneg fun e _ => sq_nonneg _
  linarith

/-- **Exact Strict Convexity of `reggeHingeAction` in `k` (`B22` / `B47`)**:
for all `0 < t < 1` and distinct valence configurations `k₁ ≠ k₂`,
`S((1 - t) k₁ + t k₂) < (1 - t) S(k₁) + t S(k₂)`. -/
theorem reggeHingeAction_strictConvex (k₁ k₂ : E → ℝ) (k0 t : ℝ)
    (hne : k₁ ≠ k₂) (ht0 : 0 < t) (ht1 : t < 1) :
    reggeHingeAction (fun e => (1 - t) * k₁ e + t * k₂ e) k0 <
      (1 - t) * reggeHingeAction k₁ k0 + t * reggeHingeAction k₂ k0 := by
  rw [reggeHingeAction_convex_combo]
  have hex : ∃ e₀ : E, k₁ e₀ ≠ k₂ e₀ := by
    by_contra hall
    push Not at hall
    exact hne (funext hall)
  rcases hex with ⟨e₀, he₀⟩
  have hsingle : 0 < (k₁ e₀ - k₂ e₀) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr he₀)
  have hsum_ge : (k₁ e₀ - k₂ e₀) ^ 2 ≤ ∑ e, (k₁ e - k₂ e) ^ 2 :=
    Finset.single_le_sum (f := fun e => (k₁ e - k₂ e) ^ 2)
      (fun e _ => sq_nonneg _) (Finset.mem_univ e₀)
  have hsum_pos : 0 < ∑ e, (k₁ e - k₂ e) ^ 2 := lt_of_lt_of_le hsingle hsum_ge
  have hpen : 0 < t * (1 - t) * ∑ e, (k₁ e - k₂ e) ^ 2 :=
    mul_pos (mul_pos ht0 (by linarith)) hsum_pos
  linarith

/-- Exact quadratic midpoint identity (parallelogram law) for `reggeHingeAction`. -/
theorem reggeHingeAction_parallelogram (k₁ k₂ : E → ℝ) (k0 : ℝ) :
    reggeHingeAction (fun e => (k₁ e + k₂ e) / 2) k0 +
        (1 / 4 : ℝ) * ∑ e, (k₁ e - k₂ e) ^ 2 =
      (reggeHingeAction k₁ k0 + reggeHingeAction k₂ k0) / 2 := by
  have h := reggeHingeAction_convex_combo k₁ k₂ k0 (1 / 2)
  have hfun : (fun e => (1 - (1 / 2 : ℝ)) * k₁ e + (1 / 2 : ℝ) * k₂ e) =
      (fun e => (k₁ e + k₂ e) / 2) := by
    ext e; ring
  rw [hfun] at h
  linarith

/-- Non-negativity of the empirical hinge-valence variance `varVal k`. -/
theorem varVal_nonneg (k : E → ℝ) : 0 ≤ varVal k := by
  unfold varVal
  exact div_nonneg (Finset.sum_nonneg fun e _ => sq_nonneg _) (Nat.cast_nonneg _)

/-- Exact **CV-Disorder Identity** (`B47`): when `meanVal k ≠ 0`,
`S_Regge(k; k̄) = |E| k̄² * (Var(k) / k̄²)`. -/
theorem reggeHingeAction_cv_identity [Nonempty E] (k : E → ℝ) (hmean : meanVal k ≠ 0) :
    reggeHingeAction k (meanVal k) =
      (Fintype.card E : ℝ) * (meanVal k) ^ 2 * (varVal k / (meanVal k) ^ 2) := by
  have hcard : (Fintype.card E : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have hm2 : (meanVal k) ^ 2 ≠ 0 := pow_ne_zero 2 hmean
  unfold reggeHingeAction varVal
  field_simp [hcard, hm2]

/-- Exact **Imry–Ma CV² Disorder Upper Bound (`B22` / `B47`)**:
minimizing the cap-free local Regge hinge action `S_Regge(k; k₀)` directly upper-bounds the
squared coefficient of variation `CV² = Var(k) / k̄²` for every target `k₀`. -/
theorem cv_sq_le_reggeHingeAction_normalized [Nonempty E] (k : E → ℝ) (k0 : ℝ)
    (hmean : meanVal k ≠ 0) :
    varVal k / (meanVal k) ^ 2 ≤
      reggeHingeAction k k0 / ((Fintype.card E : ℝ) * (meanVal k) ^ 2) := by
  have hcard : (0 : ℝ) < Fintype.card E := Nat.cast_pos.mpr Fintype.card_pos
  have hm2 : 0 < (meanVal k) ^ 2 := sq_pos_of_ne_zero hmean
  have hden : 0 < (Fintype.card E : ℝ) * (meanVal k) ^ 2 := mul_pos hcard hm2
  have hmin := reggeHingeAction_min_at_mean k k0
  have hcv := reggeHingeAction_cv_identity k hmean
  have hdiv := div_le_div_of_nonneg_right hmin hden.le
  rw [hcv, mul_div_cancel_left₀ _ hden.ne'] at hdiv
  exact hdiv

/-- Exact equality of `CV²` with normalized mean-centered Regge hinge action. -/
theorem cv_sq_eq_reggeHingeAction_at_mean [Nonempty E] (k : E → ℝ) (hmean : meanVal k ≠ 0) :
    varVal k / (meanVal k) ^ 2 =
      reggeHingeAction k (meanVal k) / ((Fintype.card E : ℝ) * (meanVal k) ^ 2) := by
  have hcard : (Fintype.card E : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have hm2 : (meanVal k) ^ 2 ≠ 0 := pow_ne_zero 2 hmean
  have hden : (Fintype.card E : ℝ) * (meanVal k) ^ 2 ≠ 0 := mul_ne_zero hcard hm2
  rw [reggeHingeAction_cv_identity k hmean, mul_div_cancel_left₀ _ hden]

end ReggeHinge

section GaussBonnetHubRecoil

variable {V : Type*}

/-- Elementary finite-set Cauchy–Schwarz identity/inequality:
`(∑_{v ∈ S} f v)² ≤ |S| * ∑_{v ∈ S} (f v)²`. -/
theorem finset_sq_sum_le_card_mul_sum_sq (S : Finset V) (f : V → ℝ) :
    (∑ v ∈ S, f v) ^ 2 ≤ (S.card : ℝ) * ∑ v ∈ S, (f v) ^ 2 := by
  have hnonneg : 0 ≤ ∑ u ∈ S, ∑ v ∈ S, (f u - f v) ^ 2 :=
    Finset.sum_nonneg fun u _ => Finset.sum_nonneg fun v _ => sq_nonneg _
  have hident :
      ∑ u ∈ S, ∑ v ∈ S, (f u - f v) ^ 2 =
        2 * (S.card : ℝ) * (∑ u ∈ S, (f u) ^ 2) - 2 * (∑ u ∈ S, f u) ^ 2 := by
    have hinner : ∀ u : V,
        ∑ v ∈ S, (f u - f v) ^ 2 =
          (S.card : ℝ) * (f u) ^ 2 - 2 * f u * (∑ v ∈ S, f v) + ∑ v ∈ S, (f v) ^ 2 := by
      intro u
      have hpt : ∀ v : V, (f u - f v) ^ 2 = (f u) ^ 2 - 2 * f u * f v + (f v) ^ 2 := by
        intro v; ring
      simp_rw [hpt]
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul,
        ← Finset.mul_sum]
    simp_rw [hinner]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      Finset.sum_const, nsmul_eq_mul]
    have hcross : ∑ u ∈ S, 2 * f u * (∑ v ∈ S, f v) = 2 * (∑ u ∈ S, f u) ^ 2 := by
      rw [← Finset.sum_mul]
      have h2 : ∑ u ∈ S, 2 * f u = 2 * ∑ u ∈ S, f u := by rw [← Finset.mul_sum]
      rw [h2]
      ring
    rw [hcross]
    ring
  linarith

variable [Fintype V]

/-- 2D quadratic Gauss–Bonnet curvature energy `E_curv(deg) = ∑_v (6 - deg v)²`. -/
def curvEnergy2D (deg : V → ℝ) : ℝ :=
  ∑ v, (6 - deg v) ^ 2

/-- Universal non-negativity of the 2D curvature energy. -/
theorem curvEnergy2D_nonneg (deg : V → ℝ) : 0 ≤ curvEnergy2D deg :=
  Finset.sum_nonneg fun v _ => sq_nonneg (6 - deg v)

/-- Exact flat-torus characterization: `E_curv(deg) = 0 ↔ ∀ v, deg v = 6`. -/
theorem curvEnergy2D_eq_zero_iff_flat (deg : V → ℝ) :
    curvEnergy2D deg = 0 ↔ ∀ v, deg v = 6 := by
  unfold curvEnergy2D
  rw [Finset.sum_eq_zero_iff_of_nonneg fun v _ => sq_nonneg (6 - deg v)]
  constructor
  · intro h v
    linarith [sq_eq_zero_iff.mp (h v (Finset.mem_univ v))]
  · intro h v _
    rw [h v, sub_self]
    norm_num

variable [DecidableEq V]

/-- **Halo Recoil Lower Bound on a Closed 2-Torus (`B36` / `B47`)**:
whenever total curvature deficit vanishes (`∑_v (6 - deg v) = 0`) and `|V| ≥ 2`, a vertex `v₀`
with defect `Δ = 6 - deg v₀` forces the surrounding halo `V \ {v₀}` to carry curvature energy at
least `Δ² / (|V| - 1)`. -/
theorem curvEnergy2D_halo_recoil_lower_bound (deg : V → ℝ)
    (hgb : ∑ v, (6 - deg v) = 0) (hcard : 2 ≤ Fintype.card V) (v₀ : V) :
    (6 - deg v₀) ^ 2 / ((Fintype.card V : ℝ) - 1) ≤
      ∑ v ∈ Finset.univ.erase v₀, (6 - deg v) ^ 2 := by
  let S : Finset V := Finset.univ.erase v₀
  have hS_card : (S.card : ℝ) = (Fintype.card V : ℝ) - 1 := by
    have hnat : S.card = Fintype.card V - 1 := by
      simp [S, Finset.card_erase_of_mem (Finset.mem_univ v₀)]
    have h1 : 1 ≤ Fintype.card V := by omega
    rw [hnat, Nat.cast_sub h1, Nat.cast_one]
  have hden_pos : 0 < (Fintype.card V : ℝ) - 1 := by
    have h2 : (2 : ℝ) ≤ (Fintype.card V : ℝ) := by exact_mod_cast hcard
    linarith
  have hhalo_sum : ∑ v ∈ S, (6 - deg v) = -(6 - deg v₀) := by
    have hsplit := Finset.add_sum_erase Finset.univ (fun v => 6 - deg v) (Finset.mem_univ v₀)
    linarith
  have hcs := finset_sq_sum_le_card_mul_sum_sq S (fun v => 6 - deg v)
  rw [hhalo_sum, neg_sq, hS_card] at hcs
  exact (div_le_iff₀ hden_pos).mpr (by linarith)

/-- **Exact Gauss–Bonnet Dipole Hub-Recoil Lower Bound (`B36` / `B47`)**:
on any closed 2-torus triangulation (`∑_v (6 - deg v) = 0`, `|V| ≥ 2`), EVERY vertex `v₀` obeys
`(|V| / (|V| - 1)) * (6 - deg v₀)² ≤ curvEnergy2D deg`. -/
theorem curvEnergy2D_hub_recoil_bound (deg : V → ℝ)
    (hgb : ∑ v, (6 - deg v) = 0) (hcard : 2 ≤ Fintype.card V) (v₀ : V) :
    ((Fintype.card V : ℝ) / ((Fintype.card V : ℝ) - 1)) * (6 - deg v₀) ^ 2 ≤
      curvEnergy2D deg := by
  have hden_pos : 0 < (Fintype.card V : ℝ) - 1 := by
    have h2 : (2 : ℝ) ≤ (Fintype.card V : ℝ) := by exact_mod_cast hcard
    linarith
  have hhalo := curvEnergy2D_halo_recoil_lower_bound deg hgb hcard v₀
  have hsplit : curvEnergy2D deg =
      (6 - deg v₀) ^ 2 + ∑ v ∈ Finset.univ.erase v₀, (6 - deg v) ^ 2 := by
    unfold curvEnergy2D
    exact (Finset.add_sum_erase Finset.univ (fun v => (6 - deg v) ^ 2) (Finset.mem_univ v₀)).symm
  have halg :
      ((Fintype.card V : ℝ) / ((Fintype.card V : ℝ) - 1)) * (6 - deg v₀) ^ 2 =
        (6 - deg v₀) ^ 2 + (6 - deg v₀) ^ 2 / ((Fintype.card V : ℝ) - 1) := by
    field_simp [hden_pos.ne']
    ring
  rw [hsplit, halg]
  linarith

/-- Strict hub-recoil penalty: any non-flat vertex (`deg v₀ ≠ 6`) on a closed 2-torus (`|V| ≥ 2`)
forces total curvature energy to STRICTLY exceed the single-vertex defect energy `(6 - deg v₀)²`. -/
theorem curvEnergy2D_strict_gt_single_defect (deg : V → ℝ)
    (hgb : ∑ v, (6 - deg v) = 0) (hcard : 2 ≤ Fintype.card V) (v₀ : V) (hdef : deg v₀ ≠ 6) :
    (6 - deg v₀) ^ 2 < curvEnergy2D deg := by
  have hden_pos : 0 < (Fintype.card V : ℝ) - 1 := by
    have h2 : (2 : ℝ) ≤ (Fintype.card V : ℝ) := by exact_mod_cast hcard
    linarith
  have hsq_pos : 0 < (6 - deg v₀) ^ 2 := sq_pos_of_ne_zero (by intro h; exact hdef (by linarith))
  have hbound := curvEnergy2D_hub_recoil_bound deg hgb hcard v₀
  have hgt : (6 - deg v₀) ^ 2 <
      ((Fintype.card V : ℝ) / ((Fintype.card V : ℝ) - 1)) * (6 - deg v₀) ^ 2 := by
    have hfrac : 1 < (Fintype.card V : ℝ) / ((Fintype.card V : ℝ) - 1) := by
      rw [one_lt_div hden_pos]
      linarith
    nlinarith
  exact lt_of_lt_of_le hgt hbound

/-- Exact equality characterization for the Gauss–Bonnet dipole recoil bound:
equality holds if and only if the compensating curvature deficit `-(6 - deg v₀)` is spread
perfectly uniformly across all `|V| - 1` halo vertices `v ≠ v₀`. -/
theorem curvEnergy2D_hub_recoil_eq_iff (deg : V → ℝ)
    (hgb : ∑ v, (6 - deg v) = 0) (hcard : 2 ≤ Fintype.card V) (v₀ : V) :
    curvEnergy2D deg =
        ((Fintype.card V : ℝ) / ((Fintype.card V : ℝ) - 1)) * (6 - deg v₀) ^ 2 ↔
      ∀ v : V, v ≠ v₀ → 6 - deg v = -(6 - deg v₀) / ((Fintype.card V : ℝ) - 1) := by
  let S : Finset V := Finset.univ.erase v₀
  let c : ℝ := -(6 - deg v₀) / ((Fintype.card V : ℝ) - 1)
  have hden_pos : 0 < (Fintype.card V : ℝ) - 1 := by
    have h2 : (2 : ℝ) ≤ (Fintype.card V : ℝ) := by exact_mod_cast hcard
    linarith
  have hS_card : (S.card : ℝ) = (Fintype.card V : ℝ) - 1 := by
    have hnat : S.card = Fintype.card V - 1 := by
      simp [S, Finset.card_erase_of_mem (Finset.mem_univ v₀)]
    have h1 : 1 ≤ Fintype.card V := by omega
    rw [hnat, Nat.cast_sub h1, Nat.cast_one]
  have hhalo_sum : ∑ v ∈ S, (6 - deg v) = -(6 - deg v₀) := by
    have hsplit := Finset.add_sum_erase Finset.univ (fun v => 6 - deg v) (Finset.mem_univ v₀)
    linarith
  have hsplit_E : curvEnergy2D deg = (6 - deg v₀) ^ 2 + ∑ v ∈ S, (6 - deg v) ^ 2 := by
    unfold curvEnergy2D
    exact (Finset.add_sum_erase Finset.univ (fun v => (6 - deg v) ^ 2) (Finset.mem_univ v₀)).symm
  have hvar_ident :
      ∑ v ∈ S, (6 - deg v - c) ^ 2 =
        curvEnergy2D deg -
          ((Fintype.card V : ℝ) / ((Fintype.card V : ℝ) - 1)) * (6 - deg v₀) ^ 2 := by
    have hexp : ∀ v : V, (6 - deg v - c) ^ 2 = (6 - deg v) ^ 2 - 2 * c * (6 - deg v) + c ^ 2 := by
      intro v; ring
    simp_rw [hexp]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hhalo_sum,
      Finset.sum_const, nsmul_eq_mul, hS_card, hsplit_E]
    dsimp [c]
    field_simp [hden_pos.ne']
    ring
  constructor
  · intro heq v hv
    have hsum0 : ∑ u ∈ S, (6 - deg u - c) ^ 2 = 0 := by rw [hvar_ident, heq, sub_self]
    have hall := (Finset.sum_eq_zero_iff_of_nonneg fun u _ => sq_nonneg (6 - deg u - c)).mp hsum0
    have hvS : v ∈ S := Finset.mem_erase.mpr ⟨hv, Finset.mem_univ v⟩
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp (hall v hvS))
  · intro hall
    have hsum0 : ∑ u ∈ S, (6 - deg u - c) ^ 2 = 0 := by
      apply Finset.sum_eq_zero
      intro u hu
      have hne : u ≠ v₀ := (Finset.mem_erase.mp hu).1
      rw [hall u hne, sub_self]
      norm_num
    linarith

end GaussBonnetHubRecoil

end Pillar4ReggeConvexityAndHubRecoil

end ContinuumAndCohomology
end WolframGauge
