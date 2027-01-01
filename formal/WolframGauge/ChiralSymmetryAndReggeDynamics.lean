import Mathlib.Analysis.Complex.Order
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Data.Complex.Basic
import Mathlib.Data.Fintype.Option
import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import WolframGauge.ContinuumAndCohomology
import WolframGauge.GaussBonnetAndRefinement
import WolframGauge.KahlerDiracPairing
import WolframGauge.LatticeGaugeCenter
import WolframGauge.SpectralActionAndMonodromy

/-!
# Universal Chiral Symmetry & Matsubara Bounds, 4D Regge / Pachner `2 ↔ 3` Action Dynamics, Multi-Level Hasenbusch & Omelyan `2MN` Symplectic Integrators, and `U(1) × SU(N)` Product-Group Gauge & Kähler–Dirac Factorization (`B59`)

> **STATUS: PROVED** — All universal chiral anticommutation, Banks–Casher spectral pairing,
> antiperiodic Matsubara `sin(π/T)` lower-bound, 3D/4D Regge Pachner `2 ↔ 3` local action update
> & slice-averaged convexity, 2-level / `k`-level Hasenbusch mass-preconditioning, Omelyan `2MN`
> & nested Sexton–Weingarten symplectic reversibility / volume preservation (`Sp(2n, ℝ)`,
> `det J = 1`), and `U(1) × SU(N)` product-group gauge / center / unified Kähler–Dirac
> block-direct-sum theorems below are proved with zero `sorry`, zero `native_decide`, and strictly
> standard Lean axioms (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Pillar 1 — Exact Chiral Anticommutation, Banks–Casher Spectral Pairing, & Antiperiodic
   Matsubara `sin(π/T)` Lower Bound (`B30` / `B55` / `B58`)**:
   - Abstract chiral involution `Γ` (`Γ² = 1`) anticommuting with Dirac operator `D`
     (`D Γ + Γ D = 0`): exact `±λ` eigenvalue pairing (`chiral_eigenpair`), eigenvector
     non-vanishing, exact even/odd power conjugation (`chiral_conj_even_pow`,
     `chiral_conj_odd_pow`), exact odd-power trace vanishing (`chiral_trace_odd_pow_eq_zero`),
     characteristic shift symmetry `(D + x • 1).det = (-D + x • 1).det`, and direct corollaries
     for `KahlerDiracPairing.D_KD` and `KahlerDiracPairing.D4`.
   - Exact Banks–Casher spectral resolvent condensate `bcCondensate m σ`: exact odd parity in `m`,
     `±σ` pairing invariance, strict positivity for `m > 0`, exact UV upper bound `≤ 1 / m` with
     zero-mode equality characterization, exact strict monotonicity under gap collapse
     (`bcCondensate_strictAnti_gap_collapse`), spectral-gap upper bound, and low-mode density
     `lowModeDensity Λ σ` lower bounds.
   - Exact 1D antiperiodic temporal difference operator on `ZMod T` (`antiperiodicDiffOp`,
     `antiperiodicDiffMatrix`): exact skew-Hermiticity, explicit complex Fourier eigenmodes
     `matsubaraMode T k` with exact antiperiodic wraparound phase `-1` and eigenvalue
     `i sin((2k + 1) π / T)`, sharp Matsubara lower bound `sin(π / T) ≤ |sin((2k + 1) π / T)|`
     for all even `T ≥ 2` (plus exact odd-`T` doubler witness `matsubara_odd_doubler_vanishes`
     and universal all-`T ≥ 1` half-angle lower bound `sin(π / (2T)) ≤ |sin((2k+1)π/(2T))|`),
     exact closed form `Real.sin (Real.pi / 10) = (Real.sqrt 5 - 1) / 4 > 0`, and strict chain
     `sin(π / 4) > sin(π / 6) > sin(π / 8) > sin(π / 10) > 0`.

2. **Pillar 2 — Exact 4D Regge Hinge / Pachner `2 ↔ 3` Local Action Update, Reversibility, &
   Slice-Averaged Convexity (`B22` / `B55` / `B58`)**:
   - Local 3D `2 → 3` Pachner move `Pachner23Move E` with 3 equatorial and 6 polar edges:
     exact `2 ↔ 3` roundtrip invertibility, exact total degree conservation `Δ(∑ k_e) = +6`,
     exact closed-form quadratic Regge action increment `ΔS^{2→3}(k; k₀)` (general `k₀`,
     `k₀ = 6`, and exact equilateral `k₀ = 2π / arccos(1/3)`), exact `2 ↔ 3` inverse action
     cancellation `ΔS^{2→3} + ΔS^{3→2} = 0`, exact smoothing threshold criteria (both deviation
     form `∑(a_i - 6) - ∑(b_j - 6) > 9` and raw sum form `∑ a_i - ∑ b_j > -9`) & hub-splitting
     decrease theorem, and exact dihedral frustration bounds `5 < 2π / arccos(1/3) < 6` proving
     strict positivity of equilateral 3D Regge action on every integer triangulation.
   - Time-evolving 4D slice-averaged Regge action `sliceAvgReggeAction` / `spacetimeReggeAction`:
     non-negativity, global flat-crystal minimizer, exact quadratic convex-combination identity,
     strict convexity, single-slice `2 → 3` Pachner scaling, and slice-averaged `CV²` upper
     bounds in terms of 4D Regge action.

3. **Pillar 3 — Exact Hasenbusch 2-Level / Multi-Level Mass Preconditioning & Omelyan `2MN`
   Symplectic Time-Reversibility & Volume Preservation (`B57`)**:
   - Universal 2-level and telescopic `k`-level Hasenbusch determinant factorization for
     `chiralSqOp B m = Bᴴ B + m² I`: exact `det A₀ = det A₁ * det(A₁⁻¹ A₀)`, strict positivity
     and reality of `det(A₁⁻¹ A₀)`, log-det additivity, eigenvalue mass-ordering bound `≤ 1` /
     `< 1`, multi-flavor `N_f`-power and full `D4` factorizations, exact shifted-identity form
     `A₁⁻¹ A₀ = 1 + (m₀² - m₁²) • A₁⁻¹`, exact `U(N)/SU(N)` chiral gauge invariance of both heavy
     and ratio factors, and exact `k`-level telescopic product & log-sum factorizations.
   - Universal symplectic splitting-integrator algebra on `(n → ℝ) × (n → ℝ)`: involution
     `momFlip`, step inverses and time-reversibility of `driftStep` and `kickStep`, general
     palindromic sandwich & `m`-fold iteration reversibility and bijectivity, specialized to
     Velocity-Verlet / Leapfrog, Omelyan `2MN` (for ANY `λ : ℝ`, verifying exact weights
     `λ + (1 - 2λ) + λ = 1` and `1/2 + 1/2 = 1`, plus exact reduction to Leapfrog at `λ = 1/2`),
     and nested 2-timescale Sexton–Weingarten / Hasenbusch Omelyan `2MN`.
   - Linearized symplectic group `Sp(2n, ℝ)` (`Jᵀ Ω J = Ω`) and exact Liouville volume
     preservation (`det J = 1`): `det Ω = 1`, group closure under products/powers, exact
     symplecticity and `det = 1` of `driftJac` and `kickJac` (for symmetric Hessians `Hᵀ = H`),
     and exact symplecticity & `det = 1` of Leapfrog, Omelyan `2MN`, nested Hasenbusch `2MN`,
     and arbitrary `m`-step MD trajectories.

4. **Pillar 4 — Universal Product-Group `U(1) × SU(N)` Gauge Invariance, `U(1) × ℤ_N` Center
   Factorization, & Unified Kähler–Dirac Determinant Factorization (`B57`)**:
   - Product-group link embedding `prodLink q z U = (z ^ q) • U`: exact unitarity, determinant
     `z ^ (q * N)`, product homomorphism, inverse, local `U(1) × SU(N)` gauge covariance, exact
     plaquette & arbitrary path holonomy factorization `W_prod = W_{U(1)}^q • W_{SU(N)}`, trace
     and determinant factorizations, and independent gauge invariance of `U(1)`, `SU(N)`, and
     joint product Wilson plaquettes.
   - Exact Polyakov loop factorization `L_prod = L_{U(1)}^q • L_{SU(N)}`, independent `U(1) × ℤ_N`
     center action leaving all three timelike plaquettes strictly invariant, pure `ℤ_N` and pure
     `U(1)` sector decoupling theorems, and diagonal `(U(1) × SU(N)) / ℤ_N` center-locking
     invariance when `ζ ^ q * ω = 1`.
   - Unified multi-sector Kähler–Dirac block-direct-sum `blockDirectSum B₁ B₃`: exact
     determinant factorization `det((B₁ ⊕ B₃)ᴴ (B₁ ⊕ B₃) + m² I) = det(B₁ᴴ B₁ + m² I) *
     det(B₃ᴴ B₃ + m² I) > 0`, effective action additivity, exact `U(1) × SU(N)` gauge invariance,
     and exact chiral-condensate resolvent-trace additivity.
-/

namespace WolframGauge
namespace ChiralSymmetryAndReggeDynamics

open Matrix
open WolframGauge.KahlerDiracPairing (D_KD gamma3 D_KD_anticomm_gamma3 gamma3_sq
  D4 gamma4 D4_anticomm_gamma4)
open WolframGauge.LatticeGaugeCenter (IsUnitary isUnitary_one isUnitary_conjTranspose
  isUnitary_mul isUnitary_det_mul_conjTranspose gaugeLink plaqHolonomy pathHolonomy pathEnd
  centerMat centerTransform timelikePlaq polyakovLoop chiralSq_posDef posDef_det_pos_and_im_zero
  chiralSq_det_pos multiflavor_kd_det_factorization chiralSq_gauge_conjugation
  chiralSq_gauge_invariant_det)
open WolframGauge.ContinuumAndCohomology (reggeHingeAction meanVal varVal
  reggeHingeAction_nonneg reggeHingeAction_eq_zero_iff reggeHingeAction_convex_combo
  reggeHingeAction_convex reggeHingeAction_strictConvex cv_sq_le_reggeHingeAction_normalized)
open WolframGauge.SpectralActionAndMonodromy (unitary_conj_trace unitary_conj_inv
  chiralSq_isUnit_det blockDiag_mul blockDiag_det blockDiag_trace blockDiag_isUnitary)

/-! ## Pillar 1: Exact Chiral Anticommutation, Banks–Casher Spectral Pairing, & Antiperiodic Matsubara `sin(π/T)` Lower Bound (`B30` / `B55` / `B58`) -/

section Pillar1ChiralAndMatsubara

/-! ### 1A. Abstract Chiral Involution & Anticommuting Dirac Operator Algebra -/

section AbstractChiral

variable {R : Type*} [CommRing R]
variable {n : Type*} [Fintype n] [DecidableEq n]

omit [DecidableEq n] in
/-- Anticommutation `D * Γ + Γ * D = 0` rearranges to `D * Γ = -(Γ * D)`. -/
theorem chiral_mul_eq_neg_mul {D Γ : Matrix n n R} (hanti : D * Γ + Γ * D = 0) :
    D * Γ = -(Γ * D) :=
  eq_neg_of_add_eq_zero_left hanti

/-- Exact chiral involution conjugation identity: if `Γ² = 1` and `D Γ + Γ D = 0`, then
`Γ * D * Γ = -D`. -/
theorem chiral_conj_eq_neg {D Γ : Matrix n n R}
    (hΓ : Γ * Γ = 1) (hanti : D * Γ + Γ * D = 0) :
    Γ * D * Γ = -D := by
  have h1 : D * Γ = -(Γ * D) := eq_neg_of_add_eq_zero_left hanti
  calc
    Γ * D * Γ = Γ * (D * Γ) := by rw [Matrix.mul_assoc]
    _ = Γ * (-(Γ * D)) := by rw [h1]
    _ = -((Γ * Γ) * D) := by simp [Matrix.mul_assoc]
    _ = -D := by rw [hΓ, Matrix.one_mul]

/-- Exact involutivity of `Γ` acting on vectors: `Γ *ᵥ (Γ *ᵥ v) = v`. -/
theorem chiral_involution_mulVec {Γ : Matrix n n R} (hΓ : Γ * Γ = 1) (v : n → R) :
    Γ *ᵥ (Γ *ᵥ v) = v := by
  rw [Matrix.mulVec_mulVec, hΓ, Matrix.one_mulVec]

/-- Any chiral involution `Γ` (`Γ² = 1`) maps nonzero vectors to nonzero vectors. -/
theorem chiral_eigenvector_ne_zero {Γ : Matrix n n R} (hΓ : Γ * Γ = 1) {v : n → R} (hv : v ≠ 0) :
    Γ *ᵥ v ≠ 0 := by
  intro hzero
  apply hv
  have h := congrArg (Γ *ᵥ ·) hzero
  dsimp only at h
  rw [chiral_involution_mulVec hΓ v, Matrix.mulVec_zero] at h
  exact h

omit [DecidableEq n] in
/-- **Exact `±λ` Chiral Eigenvalue Pairing (`B30` / `B55`)**:
if `D * Γ + Γ * D = 0` and `D *ᵥ v = lam • v`, then `D *ᵥ (Γ *ᵥ v) = (-lam) • (Γ *ᵥ v)`. -/
theorem chiral_eigenpair {D Γ : Matrix n n R} (hanti : D * Γ + Γ * D = 0)
    (v : n → R) (lam : R) (heig : D *ᵥ v = lam • v) :
    D *ᵥ (Γ *ᵥ v) = (-lam) • (Γ *ᵥ v) := by
  have h1 : D * Γ = -(Γ * D) := eq_neg_of_add_eq_zero_left hanti
  calc
    D *ᵥ (Γ *ᵥ v) = (D * Γ) *ᵥ v := Matrix.mulVec_mulVec v D Γ
    _ = (-(Γ * D)) *ᵥ v := by rw [h1]
    _ = -((Γ * D) *ᵥ v) := Matrix.neg_mulVec v (Γ * D)
    _ = -(Γ *ᵥ (D *ᵥ v)) := by rw [← Matrix.mulVec_mulVec]
    _ = -(Γ *ᵥ (lam • v)) := by rw [heig]
    _ = -(lam • (Γ *ᵥ v)) := by rw [Matrix.mulVec_smul]
    _ = (-lam) • (Γ *ᵥ v) := by rw [neg_smul]

/-- Exact chiral conjugation of arbitrary matrix powers:
`Γ * D ^ k * Γ = (-1 : R) ^ k • D ^ k` for every `k : ℕ`. -/
theorem chiral_conj_pow {D Γ : Matrix n n R}
    (hΓ : Γ * Γ = 1) (hanti : D * Γ + Γ * D = 0) (k : ℕ) :
    Γ * D ^ k * Γ = (-1 : R) ^ k • D ^ k := by
  induction k with
  | zero =>
    simp [hΓ]
  | succ k ih =>
    calc
      Γ * D ^ (k + 1) * Γ = Γ * (D ^ k * D) * Γ := by rw [pow_succ]
      _ = (Γ * D ^ k * Γ) * (Γ * D * Γ) := by
            simp only [Matrix.mul_assoc]
            rw [← Matrix.mul_assoc Γ Γ (D * Γ), hΓ, Matrix.one_mul]
      _ = ((-1 : R) ^ k • D ^ k) * (-D) := by
            rw [ih, chiral_conj_eq_neg hΓ hanti]
      _ = -((-1 : R) ^ k • (D ^ k * D)) := by
            rw [Matrix.smul_mul, Matrix.mul_neg, smul_neg]
      _ = (-1 : R) ^ (k + 1) • D ^ (k + 1) := by
            rw [pow_succ, pow_succ, mul_neg, mul_one, neg_smul]

/-- Exact chiral invariance (`Γ`-conjugation) of all even powers of `D`:
`Γ * D ^ (2 * k) * Γ = D ^ (2 * k)`. -/
theorem chiral_conj_even_pow {D Γ : Matrix n n R}
    (hΓ : Γ * Γ = 1) (hanti : D * Γ + Γ * D = 0) (k : ℕ) :
    Γ * D ^ (2 * k) * Γ = D ^ (2 * k) := by
  rw [chiral_conj_pow hΓ hanti (2 * k), pow_mul, neg_one_sq, one_pow, one_smul]

/-- Every even power of `D` commutes identically with the chiral involution `Γ`:
`D ^ (2 * k) * Γ = Γ * D ^ (2 * k)`. -/
theorem chiral_comm_even_pow {D Γ : Matrix n n R}
    (hΓ : Γ * Γ = 1) (hanti : D * Γ + Γ * D = 0) (k : ℕ) :
    D ^ (2 * k) * Γ = Γ * D ^ (2 * k) := by
  calc
    D ^ (2 * k) * Γ = (Γ * Γ) * D ^ (2 * k) * Γ := by rw [hΓ, Matrix.one_mul]
    _ = Γ * (Γ * D ^ (2 * k) * Γ) := by simp [Matrix.mul_assoc]
    _ = Γ * D ^ (2 * k) := by rw [chiral_conj_even_pow hΓ hanti k]

/-- Exact chiral sign reversal of all odd powers of `D`:
`Γ * D ^ (2 * k + 1) * Γ = - D ^ (2 * k + 1)`. -/
theorem chiral_conj_odd_pow {D Γ : Matrix n n R}
    (hΓ : Γ * Γ = 1) (hanti : D * Γ + Γ * D = 0) (k : ℕ) :
    Γ * D ^ (2 * k + 1) * Γ = -D ^ (2 * k + 1) := by
  rw [chiral_conj_pow hΓ hanti (2 * k + 1), pow_succ, pow_mul, neg_one_sq, one_pow, one_mul,
    neg_one_smul]

/-- Every odd power of `D` anticommutes with the chiral involution `Γ`:
`D ^ (2 * k + 1) * Γ + Γ * D ^ (2 * k + 1) = 0`. -/
theorem chiral_anticomm_odd_pow {D Γ : Matrix n n R}
    (hΓ : Γ * Γ = 1) (hanti : D * Γ + Γ * D = 0) (k : ℕ) :
    D ^ (2 * k + 1) * Γ + Γ * D ^ (2 * k + 1) = 0 := by
  have h1 : D ^ (2 * k + 1) * Γ = -(Γ * D ^ (2 * k + 1)) := by
    calc
      D ^ (2 * k + 1) * Γ = (Γ * Γ) * D ^ (2 * k + 1) * Γ := by rw [hΓ, Matrix.one_mul]
      _ = Γ * (Γ * D ^ (2 * k + 1) * Γ) := by simp [Matrix.mul_assoc]
      _ = Γ * (-D ^ (2 * k + 1)) := by rw [chiral_conj_odd_pow hΓ hanti k]
      _ = -(Γ * D ^ (2 * k + 1)) := Matrix.mul_neg _ _
  rw [h1, neg_add_cancel]

/-- Trace invariance under involution conjugation: `tr(Γ * A * Γ) = tr(A)` whenever `Γ² = 1`. -/
theorem chiral_trace_conj_eq {Γ : Matrix n n R} (hΓ : Γ * Γ = 1) (A : Matrix n n R) :
    Matrix.trace (Γ * A * Γ) = Matrix.trace A := by
  rw [Matrix.trace_mul_comm (Γ * A) Γ, ← Matrix.mul_assoc, hΓ, Matrix.one_mul]

/-- Universal ring-level odd-power trace identity: `2 * tr(D ^ (2 * k + 1)) = 0`. -/
theorem chiral_trace_odd_pow_two_mul_eq_zero {D Γ : Matrix n n R}
    (hΓ : Γ * Γ = 1) (hanti : D * Γ + Γ * D = 0) (k : ℕ) :
    2 * Matrix.trace (D ^ (2 * k + 1)) = 0 := by
  have htr : Matrix.trace (D ^ (2 * k + 1)) = -Matrix.trace (D ^ (2 * k + 1)) := by
    calc
      Matrix.trace (D ^ (2 * k + 1))
          = Matrix.trace (Γ * D ^ (2 * k + 1) * Γ) := (chiral_trace_conj_eq hΓ _).symm
      _ = Matrix.trace (-D ^ (2 * k + 1)) := by rw [chiral_conj_odd_pow hΓ hanti k]
      _ = -Matrix.trace (D ^ (2 * k + 1)) := Matrix.trace_neg _
  calc
    2 * Matrix.trace (D ^ (2 * k + 1))
        = Matrix.trace (D ^ (2 * k + 1)) + Matrix.trace (D ^ (2 * k + 1)) := two_mul _
    _ = Matrix.trace (D ^ (2 * k + 1)) + -Matrix.trace (D ^ (2 * k + 1)) := by nth_rw 2 [htr]
    _ = 0 := add_neg_cancel _

/-- **Exact Odd-Power Trace Vanishing (`B30` / `B55`)**:
over any domain of characteristic not `2` (in particular `ℝ` and `ℂ`), `tr(D ^ (2 * k + 1)) = 0`
for every `k : ℕ`. -/
theorem chiral_trace_odd_pow_eq_zero [NoZeroDivisors R] (h2 : (2 : R) ≠ 0)
    {D Γ : Matrix n n R} (hΓ : Γ * Γ = 1) (hanti : D * Γ + Γ * D = 0) (k : ℕ) :
    Matrix.trace (D ^ (2 * k + 1)) = 0 :=
  (mul_eq_zero.mp (chiral_trace_odd_pow_two_mul_eq_zero hΓ hanti k)).resolve_left h2

/-- Exact tracelessness of any chirally anticommuting Dirac operator: `tr(D) = 0`. -/
theorem chiral_trace_eq_zero [NoZeroDivisors R] (h2 : (2 : R) ≠ 0)
    {D Γ : Matrix n n R} (hΓ : Γ * Γ = 1) (hanti : D * Γ + Γ * D = 0) :
    Matrix.trace D = 0 := by
  simpa using chiral_trace_odd_pow_eq_zero h2 hΓ hanti 0

/-- Exact determinant symmetry of `D + x • 1` under chiral negation `D ↦ -D`:
`det(D + x • 1) = det(-D + x • 1)` for all `x : R` (forcing odd spectral pairing). -/
theorem chiral_det_shift_sym {D Γ : Matrix n n R}
    (hΓ : Γ * Γ = 1) (hanti : D * Γ + Γ * D = 0) (x : R) :
    (D + x • (1 : Matrix n n R)).det = (-D + x • (1 : Matrix n n R)).det := by
  have hconj : Γ * (D + x • (1 : Matrix n n R)) * Γ = -D + x • (1 : Matrix n n R) := by
    rw [Matrix.mul_add, Matrix.add_mul, chiral_conj_eq_neg hΓ hanti]
    simp [hΓ]
  have hdetΓ : Γ.det * Γ.det = 1 := by
    rw [← Matrix.det_mul, hΓ, Matrix.det_one]
  calc
    (D + x • (1 : Matrix n n R)).det
        = (Γ.det * Γ.det) * (D + x • (1 : Matrix n n R)).det := by rw [hdetΓ, one_mul]
    _ = Γ.det * (D + x • (1 : Matrix n n R)).det * Γ.det := by ring
    _ = (Γ * (D + x • (1 : Matrix n n R)) * Γ).det := by rw [Matrix.det_mul, Matrix.det_mul]
    _ = (-D + x • (1 : Matrix n n R)).det := by rw [hconj]

/-- Exact chiral invariance of the shifted squared operator `D² + x • 1`:
`Γ * (D * D + x • 1) * Γ = D * D + x • 1`. -/
theorem chiral_conj_shifted_sq {D Γ : Matrix n n R}
    (hΓ : Γ * Γ = 1) (hanti : D * Γ + Γ * D = 0) (x : R) :
    Γ * (D * D + x • (1 : Matrix n n R)) * Γ = D * D + x • (1 : Matrix n n R) := by
  have hsq : Γ * (D * D) * Γ = D * D := by
    simpa [pow_two] using chiral_conj_even_pow hΓ hanti 1
  rw [Matrix.mul_add, Matrix.add_mul, hsq]
  simp [hΓ]

/-- `gamma4` from `KahlerDiracPairing` is a chiral involution: `gamma4 * gamma4 = 1`. -/
theorem gamma4_sq {Pos Neg : Type*} [Fintype Pos] [Fintype Neg]
    [DecidableEq Pos] [DecidableEq Neg] :
    (gamma4 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R) * gamma4 = 1 := by
  have hneg : - -(1 : Matrix Neg Neg R) = 1 := by ext i j; simp
  simp [gamma4, Matrix.fromBlocks_multiply, hneg]

/-- Direct corollary: every odd power of the 3D Kähler–Dirac operator `D_KD K` over `ℝ` or `ℂ`
has vanishing trace. -/
theorem chiral_D_KD_odd_pow_trace_zero [NoZeroDivisors R] (h2 : (2 : R) ≠ 0)
    {V E F T : Type*} [Fintype V] [Fintype E] [Fintype F] [Fintype T]
    [DecidableEq V] [DecidableEq E] [DecidableEq F] [DecidableEq T]
    (K : SusyHodgeDet.FiniteCochain3 R V E F T) (k : ℕ) :
    Matrix.trace (D_KD K ^ (2 * k + 1)) = 0 :=
  chiral_trace_odd_pow_eq_zero h2 gamma3_sq (D_KD_anticomm_gamma3 K) k

/-- Direct corollary: every odd power of the 4D skew-Hermitian chiral Dirac operator `D4 B`
has vanishing trace. -/
theorem chiral_D4_odd_pow_trace_zero [StarRing R] [NoZeroDivisors R] (h2 : (2 : R) ≠ 0)
    {Pos Neg : Type*} [Fintype Pos] [Fintype Neg] [DecidableEq Pos] [DecidableEq Neg]
    (B : Matrix Neg Pos R) (k : ℕ) :
    Matrix.trace (D4 B ^ (2 * k + 1)) = 0 :=
  chiral_trace_odd_pow_eq_zero h2 gamma4_sq (D4_anticomm_gamma4 B) k

end AbstractChiral

/-! ### 1B. Exact Banks–Casher Spectral Resolvent Chiral Condensate (`B30` / `B55` / `B58`) -/

section BanksCasher

variable {ι : Type*} [Fintype ι]

/-- Exact Banks–Casher spectral resolvent chiral condensate:
`bcCondensate m σ = (1 / |ι|) ∑_i m / (σ_i² + m²)`. -/
noncomputable def bcCondensate (m : ℝ) (σ : ι → ℝ) : ℝ :=
  (1 / (Fintype.card ι : ℝ)) * ∑ i : ι, m / ((σ i) ^ 2 + m ^ 2)

/-- Low-mode spectral density `ρ(Λ) = |{i | |σ_i| ≤ Λ}| / |ι|` below cutoff `Λ`. -/
noncomputable def lowModeDensity (Λ : ℝ) (σ : ι → ℝ) : ℝ :=
  ((Finset.univ.filter (fun i => |σ i| ≤ Λ)).card : ℝ) / (Fintype.card ι : ℝ)

/-- Exact vanishing of the spectral condensate at `m = 0` on any finite volume (`bcCondensate 0 σ = 0`). -/
theorem bcCondensate_zero_mass (σ : ι → ℝ) :
    bcCondensate 0 σ = 0 := by
  simp [bcCondensate]

/-- Exact odd parity of the Banks–Casher condensate under mass reversal `m ↦ -m`:
`bcCondensate (-m) σ = -bcCondensate m σ`. -/
theorem bcCondensate_neg_mass (m : ℝ) (σ : ι → ℝ) :
    bcCondensate (-m) σ = -bcCondensate m σ := by
  unfold bcCondensate
  have hterm : ∀ i : ι, (-m) / ((σ i) ^ 2 + (-m) ^ 2) = -(m / ((σ i) ^ 2 + m ^ 2)) := by
    intro i; rw [neg_sq, neg_div]
  simp_rw [hterm, Finset.sum_neg_distrib, mul_neg]

/-- Exact `±σ` chiral-pairing invariance of the Banks–Casher condensate:
negating the spectrum leaves `bcCondensate m σ` strictly unchanged. -/
theorem bcCondensate_neg_spectrum (m : ℝ) (σ : ι → ℝ) :
    bcCondensate m (fun i => -σ i) = bcCondensate m σ := by
  unfold bcCondensate
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  rw [neg_sq]

/-- Exact modulus invariance: `bcCondensate m (fun i => |σ i|) = bcCondensate m σ`. -/
theorem bcCondensate_abs_spectrum (m : ℝ) (σ : ι → ℝ) :
    bcCondensate m (fun i => |σ i|) = bcCondensate m σ := by
  unfold bcCondensate
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  rw [sq_abs]

/-- Non-negativity of the Banks–Casher condensate for all `m ≥ 0`. -/
theorem bcCondensate_nonneg {m : ℝ} (hm : 0 ≤ m) (σ : ι → ℝ) :
    0 ≤ bcCondensate m σ := by
  unfold bcCondensate
  apply mul_nonneg (by positivity)
  exact Finset.sum_nonneg fun i _ => div_nonneg hm (add_nonneg (sq_nonneg _) (sq_nonneg _))

/-- Exact strict positivity of the Banks–Casher chiral condensate for every `m > 0` on any
nonempty finite spectrum `σ : ι → ℝ`. -/
theorem bcCondensate_pos [Nonempty ι] {m : ℝ} (hm : 0 < m) (σ : ι → ℝ) :
    0 < bcCondensate m σ := by
  unfold bcCondensate
  have hcard : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  apply mul_pos (div_pos one_pos hcard)
  apply Finset.sum_pos
  · intro i _
    exact div_pos hm (add_pos_of_nonneg_of_pos (sq_nonneg (σ i)) (sq_pos_of_pos hm))
  · exact Finset.univ_nonempty

/-- Exact zero-spectrum saturation: when all eigenvalues vanish (`σ ≡ 0`),
`bcCondensate m 0 = 1 / m`. -/
theorem bcCondensate_zero_spectrum [Nonempty ι] {m : ℝ} (hm : m ≠ 0) :
    bcCondensate m (fun _ : ι => (0 : ℝ)) = 1 / m := by
  unfold bcCondensate
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_add,
    Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp [hcard, hm]

/-- **Exact UV Upper Bound (`B30` / `B55`)**:
for every `m > 0` and every finite spectrum `σ : ι → ℝ`, `bcCondensate m σ ≤ 1 / m`. -/
theorem bcCondensate_le_inv_mass [Nonempty ι] {m : ℝ} (hm : 0 < m) (σ : ι → ℝ) :
    bcCondensate m σ ≤ 1 / m := by
  unfold bcCondensate
  have hcard : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  have hsum : ∑ i : ι, m / ((σ i) ^ 2 + m ^ 2) ≤ ∑ _i : ι, (1 / m) := by
    apply Finset.sum_le_sum
    intro i _
    have hden_pos : 0 < (σ i) ^ 2 + m ^ 2 :=
      add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hm)
    have h1 : m / ((σ i) ^ 2 + m ^ 2) ≤ m / m ^ 2 :=
      div_le_div_of_nonneg_left hm.le (sq_pos_of_pos hm) (by linarith [sq_nonneg (σ i)])
    have h2 : m / m ^ 2 = 1 / m := by field_simp [hm.ne']
    linarith
  have hconst : ∑ _i : ι, (1 / m) = (Fintype.card ι : ℝ) * (1 / m) := by
    simp [Finset.sum_const, nsmul_eq_mul]
  rw [hconst] at hsum
  calc
    (1 / (Fintype.card ι : ℝ)) * ∑ i : ι, m / ((σ i) ^ 2 + m ^ 2)
        ≤ (1 / (Fintype.card ι : ℝ)) * ((Fintype.card ι : ℝ) * (1 / m)) :=
          mul_le_mul_of_nonneg_left hsum (div_nonneg zero_le_one hcard.le)
    _ = 1 / m := by field_simp [hcard.ne']

/-- Exact equality characterization in the UV bound:
`bcCondensate m σ = 1 / m ↔ ∀ i, σ i = 0` for `m > 0`. -/
theorem bcCondensate_eq_inv_mass_iff [Nonempty ι] {m : ℝ} (hm : 0 < m) (σ : ι → ℝ) :
    bcCondensate m σ = 1 / m ↔ ∀ i, σ i = 0 := by
  constructor
  · intro heq i
    by_contra hne
    have hcard : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
    have hle : ∀ j ∈ (Finset.univ : Finset ι), m / ((σ j) ^ 2 + m ^ 2) ≤ 1 / m := by
      intro j _
      have h1 : m / ((σ j) ^ 2 + m ^ 2) ≤ m / m ^ 2 :=
        div_le_div_of_nonneg_left hm.le (sq_pos_of_pos hm) (by linarith [sq_nonneg (σ j)])
      have h2 : m / m ^ 2 = 1 / m := by field_simp [hm.ne']
      linarith
    have hlt : m / ((σ i) ^ 2 + m ^ 2) < 1 / m := by
      have hsq : 0 < (σ i) ^ 2 := sq_pos_of_ne_zero hne
      have h1 : m / ((σ i) ^ 2 + m ^ 2) < m / m ^ 2 :=
        div_lt_div_of_pos_left hm (sq_pos_of_pos hm) (by linarith)
      have h2 : m / m ^ 2 = 1 / m := by field_simp [hm.ne']
      linarith
    have hsum_lt : ∑ j : ι, m / ((σ j) ^ 2 + m ^ 2) < ∑ _j : ι, (1 / m) :=
      Finset.sum_lt_sum hle ⟨i, Finset.mem_univ i, hlt⟩
    have hconst : ∑ _j : ι, (1 / m) = (Fintype.card ι : ℝ) * (1 / m) := by
      simp [Finset.sum_const, nsmul_eq_mul]
    rw [hconst] at hsum_lt
    have hbc_lt : bcCondensate m σ < 1 / m := by
      unfold bcCondensate
      calc
        (1 / (Fintype.card ι : ℝ)) * ∑ j : ι, m / ((σ j) ^ 2 + m ^ 2)
            < (1 / (Fintype.card ι : ℝ)) * ((Fintype.card ι : ℝ) * (1 / m)) :=
              mul_lt_mul_of_pos_left hsum_lt (div_pos one_pos hcard)
        _ = 1 / m := by field_simp [hcard.ne']
    linarith
  · intro hall
    have hfun : σ = fun _ => (0 : ℝ) := funext hall
    rw [hfun]
    exact bcCondensate_zero_spectrum hm.ne'

/-- Weak monotonicity of the Banks–Casher condensate under spectral magnitude comparison:
if `∀ i, |σ₁ i| ≤ |σ₂ i|`, then `bcCondensate m σ₂ ≤ bcCondensate m σ₁`. -/
theorem bcCondensate_antitone_abs {m : ℝ} (hm : 0 < m) (σ₁ σ₂ : ι → ℝ)
    (hle : ∀ i, |σ₁ i| ≤ |σ₂ i|) :
    bcCondensate m σ₂ ≤ bcCondensate m σ₁ := by
  unfold bcCondensate
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  apply Finset.sum_le_sum
  intro i _
  have hsq : (σ₁ i) ^ 2 ≤ (σ₂ i) ^ 2 := by
    rw [← sq_abs (σ₁ i), ← sq_abs (σ₂ i)]
    exact pow_le_pow_left₀ (abs_nonneg _) (hle i) 2
  have hden : 0 < (σ₁ i) ^ 2 + m ^ 2 := add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hm)
  exact div_le_div_of_nonneg_left hm.le hden (by linarith)

/-- **Exact Strict Monotonicity under Spectral Gap Collapse (`B30` / `B55` / `B58`)**:
for any `m > 0`, if every mode satisfies `|σ₁ i| ≤ |σ₂ i|` and at least one mode strictly
collapses (`|σ₁ i₀| < |σ₂ i₀|`), then `bcCondensate m σ₂ < bcCondensate m σ₁`. -/
theorem bcCondensate_strictAnti_gap_collapse {m : ℝ} (hm : 0 < m) (σ₁ σ₂ : ι → ℝ)
    (hle : ∀ i, |σ₁ i| ≤ |σ₂ i|) (hstrict : ∃ i₀ : ι, |σ₁ i₀| < |σ₂ i₀|) :
    bcCondensate m σ₂ < bcCondensate m σ₁ := by
  rcases hstrict with ⟨i₀, hi₀⟩
  haveI : Nonempty ι := ⟨i₀⟩
  have hcard : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  unfold bcCondensate
  apply mul_lt_mul_of_pos_left _ (div_pos one_pos hcard)
  apply Finset.sum_lt_sum
  · intro i _
    have hsq : (σ₁ i) ^ 2 ≤ (σ₂ i) ^ 2 := by
      rw [← sq_abs (σ₁ i), ← sq_abs (σ₂ i)]
      exact pow_le_pow_left₀ (abs_nonneg _) (hle i) 2
    have hden : 0 < (σ₁ i) ^ 2 + m ^ 2 :=
      add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hm)
    exact div_le_div_of_nonneg_left hm.le hden (by linarith)
  · refine ⟨i₀, Finset.mem_univ i₀, ?_⟩
    have hsq : (σ₁ i₀) ^ 2 < (σ₂ i₀) ^ 2 := by
      rw [← sq_abs (σ₁ i₀), ← sq_abs (σ₂ i₀)]
      nlinarith [abs_nonneg (σ₁ i₀), abs_nonneg (σ₂ i₀)]
    have hden : 0 < (σ₁ i₀) ^ 2 + m ^ 2 :=
      add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hm)
    exact div_lt_div_of_pos_left hm hden (by linarith)

/-- Exact spectral-gap upper bound: if every singular value is gapped above `Δ ≥ 0`
(`∀ i, Δ ≤ |σ i|`), then `bcCondensate m σ ≤ m / (Δ² + m²)`. -/
theorem bcCondensate_le_of_spectral_gap [Nonempty ι] {m Δ : ℝ} (hm : 0 < m) (hΔ : 0 ≤ Δ)
    (σ : ι → ℝ) (hgap : ∀ i, Δ ≤ |σ i|) :
    bcCondensate m σ ≤ m / (Δ ^ 2 + m ^ 2) := by
  unfold bcCondensate
  have hcard : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  have hden : 0 < Δ ^ 2 + m ^ 2 := add_pos_of_nonneg_of_pos (sq_nonneg Δ) (sq_pos_of_pos hm)
  have hsum : ∑ i : ι, m / ((σ i) ^ 2 + m ^ 2) ≤ ∑ _i : ι, (m / (Δ ^ 2 + m ^ 2)) := by
    apply Finset.sum_le_sum
    intro i _
    have hsq : Δ ^ 2 ≤ (σ i) ^ 2 := by
      rw [← sq_abs (σ i)]
      exact pow_le_pow_left₀ hΔ (hgap i) 2
    exact div_le_div_of_nonneg_left hm.le hden (by linarith)
  have hconst : ∑ _i : ι, (m / (Δ ^ 2 + m ^ 2)) = (Fintype.card ι : ℝ) * (m / (Δ ^ 2 + m ^ 2)) := by
    simp [Finset.sum_const, nsmul_eq_mul]
  rw [hconst] at hsum
  calc
    (1 / (Fintype.card ι : ℝ)) * ∑ i : ι, m / ((σ i) ^ 2 + m ^ 2)
        ≤ (1 / (Fintype.card ι : ℝ)) * ((Fintype.card ι : ℝ) * (m / (Δ ^ 2 + m ^ 2))) :=
          mul_le_mul_of_nonneg_left hsum (div_nonneg zero_le_one hcard.le)
    _ = m / (Δ ^ 2 + m ^ 2) := by field_simp [hcard.ne']

/-- **Banks–Casher Low-Mode Density Lower Bound (`B30` / `B55` / `B58`)**:
for any cutoff `Λ : ℝ` and any `m > 0`, the condensate is bounded below by the low-mode density
`ρ₀(Λ) = |{i | |σ_i| ≤ Λ}| / |ι|` times `m / (Λ² + m²)`. -/
theorem bcCondensate_lowMode_lower_bound [Nonempty ι] {m Λ : ℝ} (hm : 0 < m)
    (σ : ι → ℝ) :
    lowModeDensity Λ σ * (m / (Λ ^ 2 + m ^ 2)) ≤ bcCondensate m σ := by
  let S : Finset ι := Finset.univ.filter (fun i => |σ i| ≤ Λ)
  have hcard : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  have hsub : ∑ i ∈ S, m / ((σ i) ^ 2 + m ^ 2) ≤ ∑ i : ι, m / ((σ i) ^ 2 + m ^ 2) :=
    Finset.sum_le_univ_sum_of_nonneg fun i =>
      div_nonneg hm.le (add_nonneg (sq_nonneg _) (sq_nonneg _))
  have hlow : ∑ _i ∈ S, (m / (Λ ^ 2 + m ^ 2)) ≤ ∑ i ∈ S, m / ((σ i) ^ 2 + m ^ 2) := by
    apply Finset.sum_le_sum
    intro i hi
    have hle : |σ i| ≤ Λ := (Finset.mem_filter.mp hi).2
    have hsq : (σ i) ^ 2 ≤ Λ ^ 2 := by
      rw [← sq_abs (σ i)]
      exact pow_le_pow_left₀ (abs_nonneg _) hle 2
    have hden : 0 < (σ i) ^ 2 + m ^ 2 :=
      add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hm)
    exact div_le_div_of_nonneg_left hm.le hden (by linarith)
  have hconst : ∑ _i ∈ S, (m / (Λ ^ 2 + m ^ 2)) = (S.card : ℝ) * (m / (Λ ^ 2 + m ^ 2)) := by
    simp [Finset.sum_const, nsmul_eq_mul]
  rw [hconst] at hlow
  have hcomb : (S.card : ℝ) * (m / (Λ ^ 2 + m ^ 2)) ≤ ∑ i : ι, m / ((σ i) ^ 2 + m ^ 2) :=
    le_trans hlow hsub
  unfold lowModeDensity bcCondensate
  have hrew : ((S.card : ℝ) / (Fintype.card ι : ℝ)) * (m / (Λ ^ 2 + m ^ 2)) =
      (1 / (Fintype.card ι : ℝ)) * ((S.card : ℝ) * (m / (Λ ^ 2 + m ^ 2))) := by
    ring
  rw [hrew]
  exact mul_le_mul_of_nonneg_left hcomb (div_nonneg zero_le_one hcard.le)

/-- Banks–Casher resonant-band (`Λ = m`) lower bound:
`lowModeDensity m σ / (2 * m) ≤ bcCondensate m σ` for all `m > 0`. -/
theorem bcCondensate_lowMode_at_mass [Nonempty ι] {m : ℝ} (hm : 0 < m) (σ : ι → ℝ) :
    lowModeDensity m σ / (2 * m) ≤ bcCondensate m σ := by
  have h := bcCondensate_lowMode_lower_bound (Λ := m) hm σ
  have hsimp : lowModeDensity m σ * (m / (m ^ 2 + m ^ 2)) = lowModeDensity m σ / (2 * m) := by
    field_simp [hm.ne']
    ring
  linarith

/-- Banks–Casher exact zero-mode (`Λ = 0`) lower bound:
`lowModeDensity 0 σ / m ≤ bcCondensate m σ` for all `m > 0`. -/
theorem bcCondensate_zeroMode_lower_bound [Nonempty ι] {m : ℝ} (hm : 0 < m) (σ : ι → ℝ) :
    lowModeDensity 0 σ / m ≤ bcCondensate m σ := by
  have h := bcCondensate_lowMode_lower_bound (Λ := 0) hm σ
  have hsimp : lowModeDensity 0 σ * (m / (0 ^ 2 + m ^ 2)) = lowModeDensity 0 σ / m := by
    field_simp [hm.ne']
    ring
  linarith

end BanksCasher

/-! ### 1C. Exact 1D Antiperiodic Temporal Difference Operator on `ZMod T` & Matsubara `sin(π/T)` Lower Bound (`B30` / `B55` / `B58`) -/

section AntiperiodicMatsubara

/-- Forward shift on `ZMod T` with antiperiodic temporal boundary condition (`-1` on wraparound
`t = T - 1 → 0`). -/
noncomputable def antiperiodicFwdShift (T : ℕ) [NeZero T] (v : ZMod T → ℂ) (t : ZMod T) : ℂ :=
  (if t.val + 1 = T then (-1 : ℂ) else 1) * v (t + 1)

/-- Backward shift on `ZMod T` with antiperiodic temporal boundary condition (`-1` on wraparound
`t = 0 → T - 1`). -/
noncomputable def antiperiodicBwdShift (T : ℕ) [NeZero T] (v : ZMod T → ℂ) (t : ZMod T) : ℂ :=
  (if t.val = 0 then (-1 : ℂ) else 1) * v (t - 1)

/-- Exact 1D antiperiodic central temporal difference operator on `ZMod T`:
`(D_t v)(t) = (1/2) * (fwdShift v t - bwdShift v t)`. -/
noncomputable def antiperiodicDiffOp (T : ℕ) [NeZero T] (v : ZMod T → ℂ) (t : ZMod T) : ℂ :=
  (1 / 2 : ℂ) * (antiperiodicFwdShift T v t - antiperiodicBwdShift T v t)

/-- Matrix representation of the antiperiodic forward shift on `ZMod T`. -/
noncomputable def antiperiodicFwdMatrix (T : ℕ) [NeZero T] : Matrix (ZMod T) (ZMod T) ℂ :=
  fun t s => if s = t + 1 then (if t.val + 1 = T then (-1 : ℂ) else 1) else 0

/-- Matrix representation of the 1D antiperiodic central temporal difference operator on `ZMod T`:
`D_t = (1 / 2) • (U_+ - U_+ᴴ)`. -/
noncomputable def antiperiodicDiffMatrix (T : ℕ) [NeZero T] : Matrix (ZMod T) (ZMod T) ℂ :=
  (1 / 2 : ℂ) • (antiperiodicFwdMatrix T - (antiperiodicFwdMatrix T)ᴴ)

/-- Exact Matsubara Fourier eigenmode `ψ_k(t) = exp(i (2k + 1) π t / T)` on `ZMod T`. -/
noncomputable def matsubaraMode (T : ℕ) [NeZero T] (k : ℤ) (t : ZMod T) : ℂ :=
  Complex.exp ((((2 * k + 1 : ℤ) : ℝ) * Real.pi * (t.val : ℝ) / (T : ℝ) : ℝ) * Complex.I)

/-- Antiperiodic Matsubara frequency angle `θ_k(T) = (2k + 1) π / T`. -/
noncomputable def matsubaraAngle (T : ℕ) (k : ℤ) : ℝ :=
  ((2 * k + 1 : ℤ) : ℝ) * Real.pi / (T : ℝ)

/-- Exact skew-Hermiticity of `antiperiodicDiffMatrix T` for every `T ≥ 1`:
`(antiperiodicDiffMatrix T)ᴴ = -antiperiodicDiffMatrix T`. -/
theorem antiperiodicDiffMatrix_skewHerm (T : ℕ) [NeZero T] :
    (antiperiodicDiffMatrix T)ᴴ = -antiperiodicDiffMatrix T := by
  unfold antiperiodicDiffMatrix
  have hhalf : star (1 / 2 : ℂ) = (1 / 2 : ℂ) := by norm_num
  rw [Matrix.conjTranspose_smul, hhalf, Matrix.conjTranspose_sub,
    Matrix.conjTranspose_conjTranspose]
  ext t s
  simp only [Matrix.smul_apply, Matrix.sub_apply, Matrix.neg_apply, smul_eq_mul]
  ring

/-- Value of `(t + 1).val` on `ZMod T` when `t.val + 1 < T` versus `t.val + 1 = T`. -/
private theorem zmod_val_add_one {T : ℕ} [NeZero T] (t : ZMod T) :
    (t + 1).val = if t.val + 1 = T then 0 else t.val + 1 := by
  have hTpos : 0 < T := Nat.pos_of_ne_zero (NeZero.ne T)
  have hlt : t.val < T := ZMod.val_lt t
  have h1val : (1 : ZMod T).val = 1 % T := by
    simpa using ZMod.val_natCast T 1
  rw [ZMod.val_add, h1val, Nat.add_mod_mod]
  split_ifs with h
  · rw [h, Nat.mod_self]
  · have hlt' : t.val + 1 < T := by omega
    exact Nat.mod_eq_of_lt hlt'

/-- Value of `(t - 1).val` on `ZMod T`: `T - 1` when `t.val = 0`, and `t.val - 1` otherwise. -/
private theorem zmod_val_sub_one {T : ℕ} [NeZero T] (t : ZMod T) :
    (t - 1).val = if t.val = 0 then T - 1 else t.val - 1 := by
  have hTpos : 0 < T := Nat.pos_of_ne_zero (NeZero.ne T)
  have hlt : t.val < T := ZMod.val_lt t
  have hadd := zmod_val_add_one (t - 1)
  rw [sub_add_cancel] at hadd
  split_ifs at hadd with hwrap
  · rw [hadd]
    simp only [ite_true]
    omega
  · have hne0 : t.val ≠ 0 := by omega
    simp only [hne0, ite_false]
    omega

/-- Exact match between the matrix-vector product `antiperiodicDiffMatrix T *ᵥ v` and the
difference operator `antiperiodicDiffOp T v`. -/
theorem antiperiodicDiffMatrix_mulVec (T : ℕ) [NeZero T] (v : ZMod T → ℂ) :
    antiperiodicDiffMatrix T *ᵥ v = antiperiodicDiffOp T v := by
  ext t
  have hTpos : 0 < T := Nat.pos_of_ne_zero (NeZero.ne T)
  have hlt : t.val < T := ZMod.val_lt t
  have hfwd : (antiperiodicFwdMatrix T *ᵥ v) t = antiperiodicFwdShift T v t := by
    unfold antiperiodicFwdMatrix antiperiodicFwdShift
    simp only [Matrix.mulVec, dotProduct, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ,
      ite_true]
  have hbwd : ((antiperiodicFwdMatrix T)ᴴ *ᵥ v) t = antiperiodicBwdShift T v t := by
    simp only [Matrix.mulVec, dotProduct, Matrix.conjTranspose_apply, antiperiodicFwdMatrix]
    have hsum :
        ∑ s : ZMod T,
            star (if t = s + 1 then if s.val + 1 = T then (-1 : ℂ) else 1 else 0) * v s =
          ∑ s : ZMod T,
            (if s = t - 1 then (if (t - 1).val + 1 = T then (-1 : ℂ) else 1) * v s else 0) := by
      apply Finset.sum_congr rfl
      intro s _
      by_cases h : s = t - 1
      · subst h
        rw [if_pos (sub_add_cancel t 1).symm, if_pos rfl]
        split_ifs <;> simp
      · have ht : t ≠ s + 1 := by
          intro heq
          apply h
          exact eq_sub_of_add_eq heq.symm
        simp [ht, h]
    rw [hsum]
    simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    unfold antiperiodicBwdShift
    have hiff : (t - 1).val + 1 = T ↔ t.val = 0 := by
      rw [zmod_val_sub_one]
      split_ifs with h0
      · constructor <;> intro _ <;> omega
      · constructor <;> intro h <;> omega
    by_cases h0 : t.val = 0
    · have h1 : (t - 1).val + 1 = T := hiff.mpr h0
      simp [h0, h1]
    · have h1 : (t - 1).val + 1 ≠ T := fun hc => h0 (hiff.mp hc)
      simp [h0, h1]
  unfold antiperiodicDiffMatrix antiperiodicDiffOp
  rw [Matrix.smul_mulVec, Matrix.sub_mulVec]
  simp only [Pi.smul_apply, Pi.sub_apply, smul_eq_mul, hfwd, hbwd]

/-- Exact antiperiodic wraparound phase identity: `exp(i (2k + 1) π) = -1` for every `k : ℤ`. -/
theorem matsubaraMode_antiperiodic_phase (k : ℤ) :
    Complex.exp ((((2 * k + 1 : ℤ) : ℝ) * Real.pi : ℝ) * Complex.I) = -1 := by
  have hexp :
      ((((2 * k + 1 : ℤ) : ℝ) * Real.pi : ℝ) : ℂ) * Complex.I =
        ((2 * k + 1 : ℤ) : ℂ) * ((Real.pi : ℂ) * Complex.I) := by
    push_cast
    ring
  rw [hexp, Complex.exp_int_mul, Complex.exp_pi_mul_I]
  have hodd : (-1 : ℂ) ^ (2 * k + 1 : ℤ) = -1 := by
    rw [zpow_add₀ (by norm_num : (-1 : ℂ) ≠ 0), _root_.zpow_mul,
      show (-1 : ℂ) ^ (2 : ℤ) = 1 by norm_num, _root_.one_zpow, one_mul, zpow_one]
  exact hodd

/-- Every Matsubara mode satisfies `matsubaraMode T k 0 = 1`, hence is a nonzero eigenvector. -/
theorem matsubaraMode_apply_zero (T : ℕ) [NeZero T] (k : ℤ) :
    matsubaraMode T k 0 = 1 := by
  simp [matsubaraMode]

theorem matsubaraMode_ne_zero (T : ℕ) [NeZero T] (k : ℤ) :
    matsubaraMode T k ≠ 0 := by
  intro h
  have h0 := congrFun h 0
  rw [matsubaraMode_apply_zero] at h0
  exact one_ne_zero h0

/-- Exact forward-shift eigenvalue equation for `matsubaraMode T k`:
`(antiperiodicFwdShift T (matsubaraMode T k)) t = exp(i θ_k) * matsubaraMode T k t`. -/
theorem antiperiodicFwdShift_matsubaraMode (T : ℕ) [NeZero T] (k : ℤ) (t : ZMod T) :
    antiperiodicFwdShift T (matsubaraMode T k) t =
      Complex.exp ((matsubaraAngle T k : ℂ) * Complex.I) * matsubaraMode T k t := by
  have hTne : (T : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne T)
  unfold antiperiodicFwdShift matsubaraMode matsubaraAngle
  rw [zmod_val_add_one]
  split_ifs with hwrap
  · simp only [Nat.cast_zero, mul_zero, zero_div, Complex.ofReal_zero, zero_mul, Complex.exp_zero,
      mul_one]
    rw [← Complex.exp_add]
    have hsum :
        (((((2 * k + 1 : ℤ) : ℝ) * Real.pi / (T : ℝ) : ℝ) : ℂ) * Complex.I) +
          (((((2 * k + 1 : ℤ) : ℝ) * Real.pi * (t.val : ℝ) / (T : ℝ) : ℝ) : ℂ) * Complex.I) =
        ((((2 * k + 1 : ℤ) : ℝ) * Real.pi : ℝ) : ℂ) * Complex.I := by
      have hreal :
          ((2 * k + 1 : ℤ) : ℝ) * Real.pi / (T : ℝ) +
              ((2 * k + 1 : ℤ) : ℝ) * Real.pi * (t.val : ℝ) / (T : ℝ) =
            ((2 * k + 1 : ℤ) : ℝ) * Real.pi := by
        have hcast : (t.val : ℝ) + 1 = (T : ℝ) := by exact_mod_cast hwrap
        field_simp [hTne]
        rw [← hcast]
        ring
      rw [← add_mul, ← Complex.ofReal_add, hreal]
    rw [hsum, matsubaraMode_antiperiodic_phase]
  · rw [one_mul, ← Complex.exp_add]
    congr 1
    have hreal :
        ((2 * k + 1 : ℤ) : ℝ) * Real.pi * ((t.val + 1 : ℕ) : ℝ) / (T : ℝ) =
          ((2 * k + 1 : ℤ) : ℝ) * Real.pi / (T : ℝ) +
            ((2 * k + 1 : ℤ) : ℝ) * Real.pi * (t.val : ℝ) / (T : ℝ) := by
      push_cast
      field_simp [hTne]
      ring
    rw [hreal, Complex.ofReal_add, add_mul]

/-- Exact backward-shift eigenvalue equation for `matsubaraMode T k`:
`(antiperiodicBwdShift T (matsubaraMode T k)) t = exp(-i θ_k) * matsubaraMode T k t`. -/
theorem antiperiodicBwdShift_matsubaraMode (T : ℕ) [NeZero T] (k : ℤ) (t : ZMod T) :
    antiperiodicBwdShift T (matsubaraMode T k) t =
      Complex.exp ((-(matsubaraAngle T k : ℂ)) * Complex.I) * matsubaraMode T k t := by
  have hTpos : 0 < T := Nat.pos_of_ne_zero (NeZero.ne T)
  have hTne : (T : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne T)
  unfold antiperiodicBwdShift matsubaraMode matsubaraAngle
  rw [zmod_val_sub_one]
  split_ifs with h0
  · simp only [h0, Nat.cast_zero, mul_zero, zero_div, Complex.ofReal_zero, zero_mul,
      Complex.exp_zero, mul_one]
    have hneg1 : (-1 : ℂ) = Complex.exp ((((2 * k + 1 : ℤ) : ℝ) * Real.pi : ℝ) * Complex.I) :=
      (matsubaraMode_antiperiodic_phase k).symm
    have hsplit :
        (((((2 * k + 1 : ℤ) : ℝ) * Real.pi * ((T - 1 : ℕ) : ℝ) / (T : ℝ) : ℝ) : ℂ) * Complex.I) =
          ((((2 * k + 1 : ℤ) : ℝ) * Real.pi : ℝ) : ℂ) * Complex.I +
            (-((((2 * k + 1 : ℤ) : ℝ) * Real.pi / (T : ℝ) : ℝ) : ℂ) * Complex.I) := by
      have hcast : ((T - 1 : ℕ) : ℝ) = (T : ℝ) - 1 := by
        rw [Nat.cast_sub (by omega), Nat.cast_one]
      have hreal :
          ((2 * k + 1 : ℤ) : ℝ) * Real.pi * ((T - 1 : ℕ) : ℝ) / (T : ℝ) =
            ((2 * k + 1 : ℤ) : ℝ) * Real.pi +
              -(((2 * k + 1 : ℤ) : ℝ) * Real.pi / (T : ℝ)) := by
        rw [hcast]
        field_simp [hTne]
        ring
      rw [hreal, Complex.ofReal_add, Complex.ofReal_neg, add_mul]
    rw [hsplit, Complex.exp_add, ← hneg1]
    ring
  · rw [one_mul, ← Complex.exp_add]
    congr 1
    have hcast : ((t.val - 1 : ℕ) : ℝ) = (t.val : ℝ) - 1 := by
      rw [Nat.cast_sub (by omega), Nat.cast_one]
    have hreal :
        ((2 * k + 1 : ℤ) : ℝ) * Real.pi * ((t.val - 1 : ℕ) : ℝ) / (T : ℝ) =
          -(((2 * k + 1 : ℤ) : ℝ) * Real.pi / (T : ℝ)) +
            ((2 * k + 1 : ℤ) : ℝ) * Real.pi * (t.val : ℝ) / (T : ℝ) := by
      rw [hcast]
      field_simp [hTne]
      ring
    rw [hreal, Complex.ofReal_add, Complex.ofReal_neg, add_mul]

/-- **Exact 1D Antiperiodic Temporal Difference Eigenmode Equation (`B30` / `B55` / `B58`)**:
`antiperiodicDiffOp T (matsubaraMode T k) = (i * sin((2k + 1) π / T)) • matsubaraMode T k`. -/
theorem antiperiodicDiffOp_matsubaraMode (T : ℕ) [NeZero T] (k : ℤ) :
    antiperiodicDiffOp T (matsubaraMode T k) =
      (((Real.sin (matsubaraAngle T k) : ℝ) : ℂ) * Complex.I) • matsubaraMode T k := by
  ext t
  unfold antiperiodicDiffOp
  rw [antiperiodicFwdShift_matsubaraMode, antiperiodicBwdShift_matsubaraMode]
  simp only [Pi.smul_apply, smul_eq_mul]
  have htrig :
      (1 / 2 : ℂ) * (Complex.exp ((matsubaraAngle T k : ℂ) * Complex.I) -
          Complex.exp (-(matsubaraAngle T k : ℂ) * Complex.I)) =
        ((Real.sin (matsubaraAngle T k) : ℝ) : ℂ) * Complex.I := by
    rw [Complex.exp_mul_I, Complex.exp_mul_I, Complex.cos_neg, Complex.sin_neg,
      ← Complex.ofReal_sin]
    ring
  calc
    (1 / 2 : ℂ) *
        (Complex.exp ((matsubaraAngle T k : ℂ) * Complex.I) * matsubaraMode T k t -
          Complex.exp (-(matsubaraAngle T k : ℂ) * Complex.I) * matsubaraMode T k t)
        = ((1 / 2 : ℂ) * (Complex.exp ((matsubaraAngle T k : ℂ) * Complex.I) -
            Complex.exp (-(matsubaraAngle T k : ℂ) * Complex.I))) * matsubaraMode T k t := by
          ring
    _ = ((Real.sin (matsubaraAngle T k) : ℝ) : ℂ) * Complex.I * matsubaraMode T k t := by
          rw [htrig]

/-- Matrix-vector eigenmode theorem:
`antiperiodicDiffMatrix T *ᵥ matsubaraMode T k = (i * sin((2k + 1) π / T)) • matsubaraMode T k`. -/
theorem antiperiodicDiffMatrix_matsubaraMode (T : ℕ) [NeZero T] (k : ℤ) :
    antiperiodicDiffMatrix T *ᵥ matsubaraMode T k =
      (((Real.sin (matsubaraAngle T k) : ℝ) : ℂ) * Complex.I) • matsubaraMode T k := by
  rw [antiperiodicDiffMatrix_mulVec, antiperiodicDiffOp_matsubaraMode]

/-- Exact squared modulus of the antiperiodic Matsubara eigenvalue `i * sin((2k + 1) π / T)`. -/
theorem matsubara_eigenvalue_normSq (T : ℕ) (k : ℤ) :
    Complex.normSq (((Real.sin (matsubaraAngle T k) : ℝ) : ℂ) * Complex.I) =
      (Real.sin (matsubaraAngle T k)) ^ 2 := by
  rw [map_mul, Complex.normSq_ofReal, Complex.normSq_I, mul_one, pow_two]

/-- Strict positivity of the fundamental Matsubara gap `0 < sin(π / T)` for every `T ≥ 2`. -/
theorem matsubara_gap_pos {T : ℕ} (hT : 2 ≤ T) :
    0 < Real.sin (Real.pi / (T : ℝ)) := by
  have hTpos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast (by omega : 0 < T)
  have hTge2 : (2 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  apply Real.sin_pos_of_pos_of_lt_pi (div_pos Real.pi_pos hTpos)
  rw [div_lt_iff₀ hTpos]
  nlinarith [Real.pi_pos]

/-- **Exact Antiperiodic Matsubara Singular-Value Lower Bound for Even `T ≥ 2` (`B30`/`B55`/`B58`)**:
for every even temporal extent `T ≥ 2` (all bipartite / staggered / Kähler–Dirac lattices
`T = 2, 4, 6, 8, 10, ...`) and EVERY integer mode `k : ℤ`,
`sin(π / T) ≤ |sin((2k + 1) π / T)|`. -/
theorem matsubara_sin_lower_bound {T : ℕ} (hT : 2 ≤ T) (heven : Even T) (k : ℤ) :
    Real.sin (Real.pi / (T : ℝ)) ≤
      |Real.sin (((2 * k + 1 : ℤ) : ℝ) * Real.pi / (T : ℝ))| := by
  have hTpos_nat : 0 < T := by omega
  have hTpos_int : (0 : ℤ) < (T : ℤ) := by exact_mod_cast hTpos_nat
  have hTpos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hTpos_nat
  have hTge2 : (2 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
  let q : ℤ := (2 * k + 1) / (T : ℤ)
  let r : ℤ := (2 * k + 1) % (T : ℤ)
  have hdiv : (T : ℤ) * q + r = 2 * k + 1 := Int.mul_ediv_add_emod (2 * k + 1) (T : ℤ)
  have hr_nonneg : 0 ≤ r := Int.emod_nonneg (2 * k + 1) hTpos_int.ne'
  have hr_lt : r < (T : ℤ) := Int.emod_lt_of_pos (2 * k + 1) hTpos_int
  have hr_ne_zero : r ≠ 0 := by
    intro hr0
    rcases heven with ⟨M, hM⟩
    have h2dvd : (2 : ℤ) ∣ (T : ℤ) := ⟨(M : ℤ), by omega⟩
    have hmul : (T : ℤ) * q = 2 * k + 1 := by omega
    have h2odd : (2 : ℤ) ∣ 2 * k + 1 := by
      rw [← hmul]
      exact dvd_mul_of_dvd_left h2dvd q
    omega
  have hr_ge1 : (1 : ℝ) ≤ (r : ℝ) := by exact_mod_cast (by omega : (1 : ℤ) ≤ r)
  have hr_le : (r : ℝ) ≤ (T : ℝ) - 1 := by exact_mod_cast (by omega : r ≤ (T : ℤ) - 1)
  have harg :
      (((2 * k + 1 : ℤ) : ℝ) * Real.pi / (T : ℝ)) =
        ((r : ℝ) * Real.pi / (T : ℝ)) + (q : ℝ) * Real.pi := by
    have hcast : ((2 * k + 1 : ℤ) : ℝ) = (T : ℝ) * (q : ℝ) + (r : ℝ) := by
      exact_mod_cast hdiv.symm
    rw [hcast]
    field_simp [hTpos.ne']
    ring
  rw [harg, Real.sin_add_int_mul_pi, abs_mul]
  have habs_sign : |(-1 : ℝ) ^ q| = 1 := by
    rw [abs_zpow, abs_neg, abs_one, _root_.one_zpow]
  rw [habs_sign, one_mul]
  have hx_ge : Real.pi / (T : ℝ) ≤ (r : ℝ) * Real.pi / (T : ℝ) := by
    apply div_le_div_of_nonneg_right _ hTpos.le
    nlinarith [Real.pi_pos]
  have hx_le : (r : ℝ) * Real.pi / (T : ℝ) ≤ Real.pi - Real.pi / (T : ℝ) := by
    have h1 : (r : ℝ) * Real.pi / (T : ℝ) ≤ ((T : ℝ) - 1) * Real.pi / (T : ℝ) := by
      apply div_le_div_of_nonneg_right _ hTpos.le
      nlinarith [Real.pi_pos]
    have h2 : ((T : ℝ) - 1) * Real.pi / (T : ℝ) = Real.pi - Real.pi / (T : ℝ) := by
      field_simp [hTpos.ne']
    linarith
  have hpiT_le_half : Real.pi / (T : ℝ) ≤ Real.pi / 2 :=
    div_le_div_of_nonneg_left Real.pi_pos.le (by norm_num) hTge2
  have hpiT_mem : Real.pi / (T : ℝ) ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) := by
    refine ⟨?_, hpiT_le_half⟩
    have hpos : 0 < Real.pi / (T : ℝ) := div_pos Real.pi_pos hTpos
    linarith [Real.pi_pos]
  have hsin_le : Real.sin (Real.pi / (T : ℝ)) ≤ Real.sin ((r : ℝ) * Real.pi / (T : ℝ)) := by
    by_cases hhalf : (r : ℝ) * Real.pi / (T : ℝ) ≤ Real.pi / 2
    · have hmem : (r : ℝ) * Real.pi / (T : ℝ) ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) :=
        ⟨by linarith [hpiT_mem.1], hhalf⟩
      exact Real.strictMonoOn_sin.monotoneOn hpiT_mem hmem hx_ge
    · push Not at hhalf
      rw [← Real.sin_pi_sub ((r : ℝ) * Real.pi / (T : ℝ))]
      have hmem :
          Real.pi - (r : ℝ) * Real.pi / (T : ℝ) ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) :=
        ⟨by linarith [hpiT_mem.1], by linarith⟩
      exact Real.strictMonoOn_sin.monotoneOn hpiT_mem hmem (by linarith)
  exact le_trans hsin_le (le_abs_self _)

/-- Sharpness witness for odd temporal extents: on any odd `T = 2 * m + 1`, the antiperiodic
central-difference mode `k = m` hits the Brillouin-zone doubler `θ = π` with `sin(π) = 0`,
explaining why even `T` is both necessary and sufficient for the central-difference gap. -/
theorem matsubara_odd_doubler_vanishes (m : ℕ) :
    Real.sin (((2 * (m : ℤ) + 1 : ℤ) : ℝ) * Real.pi / ((2 * m + 1 : ℕ) : ℝ)) = 0 := by
  have hne : ((2 * m + 1 : ℕ) : ℝ) ≠ 0 := by positivity
  have harg : (((2 * (m : ℤ) + 1 : ℤ) : ℝ) * Real.pi / ((2 * m + 1 : ℕ) : ℝ)) = Real.pi := by
    push_cast
    field_simp [hne]
  rw [harg, Real.sin_pi]

/-- Universal half-angle Matsubara lower bound valid for EVERY `T ≥ 1` (even OR odd) and EVERY
`k : ℤ`: `sin(π / (2T)) ≤ |sin((2k + 1) π / (2T))|`. -/
theorem matsubara_half_angle_lower_bound {T : ℕ} (hT : 1 ≤ T) (k : ℤ) :
    Real.sin (Real.pi / (2 * (T : ℝ))) ≤
      |Real.sin (((2 * k + 1 : ℤ) : ℝ) * Real.pi / (2 * (T : ℝ)))| := by
  have h := matsubara_sin_lower_bound (T := 2 * T) (by omega) ⟨T, by omega⟩ k
  simpa [Nat.cast_mul, Nat.cast_ofNat] using h

/-- **Exact Closed-Form `T = 10` Matsubara Gap (`B58`)**:
`sin(π / 10) = (√5 - 1) / 4`. -/
theorem sin_pi_div_ten_eq :
    Real.sin (Real.pi / 10) = (Real.sqrt 5 - 1) / 4 := by
  let θ : ℝ := Real.pi / 10
  have hθ_pos : 0 < θ := by positivity
  have hθ_lt_half : θ < Real.pi / 2 := by
    dsimp [θ]; linarith [Real.pi_pos]
  have hs_pos : 0 < Real.sin θ :=
    Real.sin_pos_of_pos_of_lt_pi hθ_pos (by dsimp [θ]; linarith [Real.pi_pos])
  have hc_pos : 0 < Real.cos θ :=
    Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_pos], hθ_lt_half⟩
  have hcomp : Real.sin (2 * θ) = Real.cos (3 * θ) := by
    have harg : 2 * θ = Real.pi / 2 - 3 * θ := by dsimp [θ]; ring
    rw [harg, Real.sin_pi_div_two_sub]
  rw [Real.sin_two_mul, Real.cos_three_mul] at hcomp
  have hpyth : Real.cos θ ^ 2 = 1 - Real.sin θ ^ 2 := by
    linarith [Real.sin_sq_add_cos_sq θ]
  have hcube : Real.cos θ ^ 3 = Real.cos θ * (1 - Real.sin θ ^ 2) := by
    calc
      Real.cos θ ^ 3 = Real.cos θ * Real.cos θ ^ 2 := by ring
      _ = Real.cos θ * (1 - Real.sin θ ^ 2) := by rw [hpyth]
  rw [hcube] at hcomp
  have hfac : Real.cos θ * (4 * Real.sin θ ^ 2 + 2 * Real.sin θ - 1) = 0 := by linarith
  have hquad : 4 * Real.sin θ ^ 2 + 2 * Real.sin θ - 1 = 0 :=
    (mul_eq_zero.mp hfac).resolve_left hc_pos.ne'
  have hsq : (4 * Real.sin θ + 1) ^ 2 = 5 := by nlinarith
  have hsqrt : Real.sqrt ((4 * Real.sin θ + 1) ^ 2) = Real.sqrt 5 := congrArg Real.sqrt hsq
  rw [Real.sqrt_sq (by linarith)] at hsqrt
  linarith

/-- Strict positivity of the exact `T = 10` Matsubara gap `(√5 - 1) / 4 > 0`. -/
theorem sin_pi_div_ten_pos :
    0 < (Real.sqrt 5 - 1) / 4 := by
  have h5 : Real.sqrt 5 ^ 2 = 5 := Real.sq_sqrt (by norm_num)
  have hnn : 0 ≤ Real.sqrt 5 := Real.sqrt_nonneg 5
  nlinarith

/-- Strict monotonicity of the fundamental Matsubara gap in `T`:
`2 ≤ T₁ < T₂ → sin(π / T₂) < sin(π / T₁)`. -/
theorem sin_pi_div_strictAnti {T₁ T₂ : ℕ} (hT₁ : 2 ≤ T₁) (hlt : T₁ < T₂) :
    Real.sin (Real.pi / (T₂ : ℝ)) < Real.sin (Real.pi / (T₁ : ℝ)) := by
  have h1pos : (0 : ℝ) < (T₁ : ℝ) := by exact_mod_cast (by omega : 0 < T₁)
  have h2pos : (0 : ℝ) < (T₂ : ℝ) := by exact_mod_cast (by omega : 0 < T₂)
  have h1ge2 : (2 : ℝ) ≤ (T₁ : ℝ) := by exact_mod_cast hT₁
  have h1lt2 : (T₁ : ℝ) < (T₂ : ℝ) := by exact_mod_cast hlt
  have hdiv_lt : Real.pi / (T₂ : ℝ) < Real.pi / (T₁ : ℝ) :=
    div_lt_div_of_pos_left Real.pi_pos h1pos h1lt2
  have h1_le_half : Real.pi / (T₁ : ℝ) ≤ Real.pi / 2 :=
    div_le_div_of_nonneg_left Real.pi_pos.le (by norm_num) h1ge2
  have hmem2 : Real.pi / (T₂ : ℝ) ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) :=
    ⟨by linarith [div_pos Real.pi_pos h2pos, Real.pi_pos], le_trans hdiv_lt.le h1_le_half⟩
  have hmem1 : Real.pi / (T₁ : ℝ) ∈ Set.Icc (-(Real.pi / 2)) (Real.pi / 2) :=
    ⟨by linarith [div_pos Real.pi_pos h1pos, Real.pi_pos], h1_le_half⟩
  exact Real.strictMonoOn_sin hmem2 hmem1 hdiv_lt

/-- **Exact `T = 4, 6, 8, 10` Matsubara Gap Hierarchy (`B55` / `B58`)**:
`sin(π / 4) > sin(π / 6) > sin(π / 8) > sin(π / 10) > 0`. -/
theorem matsubara_gap_chain_T4_T6_T8_T10 :
    Real.sin (Real.pi / 4) > Real.sin (Real.pi / 6) ∧
      Real.sin (Real.pi / 6) > Real.sin (Real.pi / 8) ∧
      Real.sin (Real.pi / 8) > Real.sin (Real.pi / 10) ∧
      Real.sin (Real.pi / 10) > 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · simpa using sin_pi_div_strictAnti (T₁ := 4) (T₂ := 6) (by omega) (by omega)
  · simpa using sin_pi_div_strictAnti (T₁ := 6) (T₂ := 8) (by omega) (by omega)
  · simpa using sin_pi_div_strictAnti (T₁ := 8) (T₂ := 10) (by omega) (by omega)
  · rw [sin_pi_div_ten_eq]; exact sin_pi_div_ten_pos

/-- Combined Banks–Casher + Matsubara finite-`T` ceiling: if every Dirac singular value is bounded
below by the even-`T` antiperiodic Matsubara floor `sin(π / T)`, then
`bcCondensate m σ ≤ m / (sin(π / T)² + m²)`. -/
theorem bcCondensate_matsubara_gap_bound {ι : Type*} [Fintype ι] [Nonempty ι]
    {T : ℕ} (hT : 2 ≤ T) {m : ℝ} (hm : 0 < m) (σ : ι → ℝ)
    (hgap : ∀ i, Real.sin (Real.pi / (T : ℝ)) ≤ |σ i|) :
    bcCondensate m σ ≤ m / ((Real.sin (Real.pi / (T : ℝ))) ^ 2 + m ^ 2) :=
  bcCondensate_le_of_spectral_gap hm (matsubara_gap_pos hT).le σ hgap

end AntiperiodicMatsubara

end Pillar1ChiralAndMatsubara

/-! ## Pillar 2: Exact 4D Regge Hinge / Pachner `2 ↔ 3` Local Action Update, Reversibility, & Slice-Averaged Convexity (`B22` / `B55` / `B58`) -/

section Pillar2ReggePachnerDynamics

/-! ### 2A. Local 3D `2 ↔ 3` Pachner Move, Exact Quadratic Regge Action Increment, Reversibility, & Threshold Criteria -/

section LocalPachner23

variable {E : Type*}

/-- A valid 3D `2 → 3` Pachner bipyramid hinge neighborhood consisting of `3` equatorial triangle
edges `eqEdges : Fin 3 → E` and `6` polar cone edges `polarEdges : Fin 6 → E`, all `9` pairwise
distinct (`Function.Injective (Sum.elim eqEdges polarEdges)`). -/
structure Pachner23Move (E : Type*) where
  eqEdges : Fin 3 → E
  polarEdges : Fin 6 → E
  hDistinct : Function.Injective (Sum.elim eqEdges polarEdges)

theorem Pachner23Move.eq_injective (m : Pachner23Move E) :
    Function.Injective m.eqEdges := by
  intro i j hij
  have h := m.hDistinct (show Sum.elim m.eqEdges m.polarEdges (Sum.inl i) =
    Sum.elim m.eqEdges m.polarEdges (Sum.inl j) from hij)
  exact Sum.inl.inj h

theorem Pachner23Move.polar_injective (m : Pachner23Move E) :
    Function.Injective m.polarEdges := by
  intro i j hij
  have h := m.hDistinct (show Sum.elim m.eqEdges m.polarEdges (Sum.inr i) =
    Sum.elim m.eqEdges m.polarEdges (Sum.inr j) from hij)
  exact Sum.inr.inj h

theorem Pachner23Move.eq_ne_polar (m : Pachner23Move E) (i : Fin 3) (j : Fin 6) :
    m.eqEdges i ≠ m.polarEdges j := by
  intro hij
  have h := m.hDistinct (show Sum.elim m.eqEdges m.polarEdges (Sum.inl i) =
    Sum.elim m.eqEdges m.polarEdges (Sum.inr j) from hij)
  cases h

/-- Local 3D `2 → 3` Pachner edge-degree update on `Option E`:
- new interior axis edge `none` gets degree `3`,
- the `3` equatorial triangle edges decrement by `1`,
- the `6` polar cone edges increment by `1`,
- all remaining edges are unchanged. -/
def pachner23Deg [DecidableEq E] (m : Pachner23Move E) (k : E → ℝ) : Option E → ℝ
  | none => 3
  | some e =>
      k e - (∑ i : Fin 3, if e = m.eqEdges i then (1 : ℝ) else 0) +
        (∑ j : Fin 6, if e = m.polarEdges j then (1 : ℝ) else 0)

/-- Inverse 3D `3 → 2` Pachner edge-degree update deleting the interior axis edge `none`:
`+1` on the `3` equatorial edges, `-1` on the `6` polar cone edges. -/
def pachner32Deg [DecidableEq E] (m : Pachner23Move E) (k' : Option E → ℝ) (e : E) : ℝ :=
  k' (some e) + (∑ i : Fin 3, if e = m.eqEdges i then (1 : ℝ) else 0) -
    (∑ j : Fin 6, if e = m.polarEdges j then (1 : ℝ) else 0)

/-- Pointwise evaluation of `pachner23Deg` on the newly inserted interior axis edge `none`. -/
theorem pachner23Deg_none [DecidableEq E] (m : Pachner23Move E) (k : E → ℝ) :
    pachner23Deg m k none = 3 := rfl

/-- Pointwise evaluation of `pachner23Deg` on each equatorial triangle edge: `a_i ↦ a_i - 1`. -/
theorem pachner23Deg_eqEdge [DecidableEq E] (m : Pachner23Move E) (k : E → ℝ) (i : Fin 3) :
    pachner23Deg m k (some (m.eqEdges i)) = k (m.eqEdges i) - 1 := by
  dsimp only [pachner23Deg]
  have heq : ∑ i' : Fin 3, (if m.eqEdges i = m.eqEdges i' then (1 : ℝ) else 0) = 1 := by
    have hrewrite :
        ∑ i' : Fin 3, (if m.eqEdges i = m.eqEdges i' then (1 : ℝ) else 0) =
          ∑ i' : Fin 3, (if i = i' then (1 : ℝ) else 0) := by
      apply Finset.sum_congr rfl
      intro i' _
      by_cases h : i = i'
      · simp [h]
      · have hne : m.eqEdges i ≠ m.eqEdges i' := fun hc => h (m.eq_injective hc)
        simp [h, hne]
    rw [hrewrite]
    simp
  have hpol : ∑ j : Fin 6, (if m.eqEdges i = m.polarEdges j then (1 : ℝ) else 0) = 0 := by
    apply Finset.sum_eq_zero
    intro j _
    simp [m.eq_ne_polar i j]
  rw [heq, hpol, add_zero]

/-- Pointwise evaluation of `pachner23Deg` on each polar cone edge: `b_j ↦ b_j + 1`. -/
theorem pachner23Deg_polarEdge [DecidableEq E] (m : Pachner23Move E) (k : E → ℝ) (j : Fin 6) :
    pachner23Deg m k (some (m.polarEdges j)) = k (m.polarEdges j) + 1 := by
  dsimp only [pachner23Deg]
  have heq : ∑ i : Fin 3, (if m.polarEdges j = m.eqEdges i then (1 : ℝ) else 0) = 0 := by
    apply Finset.sum_eq_zero
    intro i _
    simp [(m.eq_ne_polar i j).symm]
  have hpol : ∑ j' : Fin 6, (if m.polarEdges j = m.polarEdges j' then (1 : ℝ) else 0) = 1 := by
    have hrewrite :
        ∑ j' : Fin 6, (if m.polarEdges j = m.polarEdges j' then (1 : ℝ) else 0) =
          ∑ j' : Fin 6, (if j = j' then (1 : ℝ) else 0) := by
      apply Finset.sum_congr rfl
      intro j' _
      by_cases h : j = j'
      · simp [h]
      · have hne : m.polarEdges j ≠ m.polarEdges j' := fun hc => h (m.polar_injective hc)
        simp [h, hne]
    rw [hrewrite]
    simp
  rw [heq, hpol, sub_zero]

/-- Pointwise evaluation of `pachner23Deg` on any spectator edge outside the bipyramid. -/
theorem pachner23Deg_other [DecidableEq E] (m : Pachner23Move E) (k : E → ℝ) (e : E)
    (heq : ∀ i : Fin 3, e ≠ m.eqEdges i) (hpol : ∀ j : Fin 6, e ≠ m.polarEdges j) :
    pachner23Deg m k (some e) = k e := by
  dsimp only [pachner23Deg]
  have h1 : ∑ i : Fin 3, (if e = m.eqEdges i then (1 : ℝ) else 0) = 0 :=
    Finset.sum_eq_zero fun i _ => by simp [heq i]
  have h2 : ∑ j : Fin 6, (if e = m.polarEdges j then (1 : ℝ) else 0) = 0 :=
    Finset.sum_eq_zero fun j _ => by simp [hpol j]
  rw [h1, h2, sub_zero, add_zero]

/-- Exact `2 → 3` followed by `3 → 2` roundtrip invertibility on edge-degree profiles. -/
theorem pachner32Deg_pachner23Deg [DecidableEq E] (m : Pachner23Move E) (k : E → ℝ) :
    pachner32Deg m (pachner23Deg m k) = k := by
  funext e
  unfold pachner32Deg pachner23Deg
  ring

/-- Exact `3 → 2` followed by `2 → 3` roundtrip invertibility whenever the interior axis edge
has degree `3`. -/
theorem pachner23Deg_pachner32Deg [DecidableEq E] (m : Pachner23Move E) (k' : Option E → ℝ)
    (haxis : k' none = 3) :
    pachner23Deg m (pachner32Deg m k') = k' := by
  funext x
  cases x with
  | none => exact haxis.symm
  | some e =>
    unfold pachner23Deg pachner32Deg
    ring

/-- Consistency bridge with `GaussBonnetAndRefinement.pachner23HingeDeg` (cast from `ℤ` to `ℝ`). -/
theorem pachner23Deg_eq_int_cast [DecidableEq E] (m : Pachner23Move E) (k : E → ℤ) (x : Option E) :
    pachner23Deg m (fun e => (k e : ℝ)) x =
      (GaussBonnetAndRefinement.pachner23HingeDeg k
        (m.eqEdges 0) (m.eqEdges 1) (m.eqEdges 2)
        (m.polarEdges 0) (m.polarEdges 1) (m.polarEdges 2)
        (m.polarEdges 3) (m.polarEdges 4) (m.polarEdges 5) x : ℝ) := by
  cases x with
  | none =>
    simp [pachner23Deg, GaussBonnetAndRefinement.pachner23HingeDeg]
  | some e =>
    unfold pachner23Deg GaussBonnetAndRefinement.pachner23HingeDeg
    simp only [Fin.sum_univ_three, Fin.sum_univ_six, Int.cast_add, Int.cast_sub]
    split_ifs <;> push_cast <;> ring

variable [Fintype E] [DecidableEq E]

/-- **Exact Total Edge-Degree Conservation under `2 → 3` Pachner Move (`B22` / `B55` / `B58`)**:
`∑_{e : Option E} k'_e - ∑_{e : E} k_e = +6` (matching `6 ΔT = 6`). -/
theorem pachner23Deg_sum_delta (m : Pachner23Move E) (k : E → ℝ) :
    (∑ e : Option E, pachner23Deg m k e) - (∑ e : E, k e) = 6 := by
  rw [Fintype.sum_option]
  unfold pachner23Deg
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  have h1 : ∑ e : E, ∑ i : Fin 3, (if e = m.eqEdges i then (1 : ℝ) else 0) = 3 := by
    rw [Finset.sum_comm]
    simp [Finset.sum_ite_eq']
  have h2 : ∑ e : E, ∑ j : Fin 6, (if e = m.polarEdges j then (1 : ℝ) else 0) = 6 := by
    rw [Finset.sum_comm]
    simp [Finset.sum_ite_eq']
  rw [h1, h2]
  ring

/-- Exact total edge-degree conservation under the inverse `3 → 2` Pachner move (`Δ(∑ k_e) = -6`). -/
theorem pachner32Deg_sum_delta (m : Pachner23Move E) (k' : Option E → ℝ) (haxis : k' none = 3) :
    (∑ e : E, pachner32Deg m k' e) - (∑ e : Option E, k' e) = -6 := by
  have hopt : ∑ e : Option E, k' e = 3 + ∑ e : E, k' (some e) := by
    rw [Fintype.sum_option, haxis]
  rw [hopt]
  unfold pachner32Deg
  simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib]
  have h1 : ∑ e : E, ∑ i : Fin 3, (if e = m.eqEdges i then (1 : ℝ) else 0) = 3 := by
    rw [Finset.sum_comm]
    simp [Finset.sum_ite_eq']
  have h2 : ∑ e : E, ∑ j : Fin 6, (if e = m.polarEdges j then (1 : ℝ) else 0) = 6 := by
    rw [Finset.sum_comm]
    simp [Finset.sum_ite_eq']
  rw [h1, h2]
  ring

/-- Local Regge hinge-action increment of a 3D `2 → 3` Pachner move at target valence `k₀`:
`ΔS_Regge^{2→3}(k; k₀) = S_Regge(pachner23Deg m k; k₀) - S_Regge(k; k₀)`. -/
def pachner23ActionDelta (m : Pachner23Move E) (k : E → ℝ) (k0 : ℝ) : ℝ :=
  reggeHingeAction (pachner23Deg m k) k0 - reggeHingeAction k k0

/-- Local Regge hinge-action increment of the inverse 3D `3 → 2` Pachner move at target `k₀`. -/
def pachner32ActionDelta (m : Pachner23Move E) (k' : Option E → ℝ) (k0 : ℝ) : ℝ :=
  reggeHingeAction (pachner32Deg m k') k0 - reggeHingeAction k' k0

/-- **Exact Closed-Form Quadratic Regge Hinge-Action Increment for General Target `k₀`
(`B22` / `B55` / `B58`)**:
`ΔS_Regge^{2→3}(k; k₀) = (3 - k₀)² + ∑_{i<3} (1 - 2 (a_i - k₀)) + ∑_{j<6} (1 + 2 (b_j - k₀))`. -/
theorem pachner23ActionDelta_formula (m : Pachner23Move E) (k : E → ℝ) (k0 : ℝ) :
    pachner23ActionDelta m k k0 =
      (3 - k0) ^ 2 +
        (∑ i : Fin 3, (1 - 2 * (k (m.eqEdges i) - k0))) +
        (∑ j : Fin 6, (1 + 2 * (k (m.polarEdges j) - k0))) := by
  unfold pachner23ActionDelta reggeHingeAction
  rw [Fintype.sum_option, pachner23Deg_none]
  have hsub :
      (3 - k0) ^ 2 + (∑ e : E, (pachner23Deg m k (some e) - k0) ^ 2) -
          ∑ e : E, (k e - k0) ^ 2 =
        (3 - k0) ^ 2 + ∑ e : E, ((pachner23Deg m k (some e) - k0) ^ 2 - (k e - k0) ^ 2) := by
    rw [Finset.sum_sub_distrib]
    ring
  rw [hsub]
  have hpt : ∀ e : E,
      (pachner23Deg m k (some e) - k0) ^ 2 - (k e - k0) ^ 2 =
        (∑ i : Fin 3, if e = m.eqEdges i then (1 - 2 * (k (m.eqEdges i) - k0)) else 0) +
        (∑ j : Fin 6, if e = m.polarEdges j then (1 + 2 * (k (m.polarEdges j) - k0)) else 0) := by
    intro e
    by_cases hEq : ∃ i : Fin 3, e = m.eqEdges i
    · rcases hEq with ⟨i, rfl⟩
      rw [pachner23Deg_eqEdge]
      have h1 :
          ∑ i' : Fin 3, (if m.eqEdges i = m.eqEdges i' then
              1 - 2 * (k (m.eqEdges i') - k0) else 0) =
            1 - 2 * (k (m.eqEdges i) - k0) := by
        have hrw :
            ∑ i' : Fin 3, (if m.eqEdges i = m.eqEdges i' then
                1 - 2 * (k (m.eqEdges i') - k0) else 0) =
              ∑ i' : Fin 3, (if i = i' then 1 - 2 * (k (m.eqEdges i') - k0) else 0) := by
          apply Finset.sum_congr rfl
          intro i' _
          by_cases h : i = i'
          · simp [h]
          · have hne : m.eqEdges i ≠ m.eqEdges i' := fun hc => h (m.eq_injective hc)
            simp [h, hne]
        rw [hrw]
        simp
      have h2 :
          ∑ j : Fin 6, (if m.eqEdges i = m.polarEdges j then
              1 + 2 * (k (m.polarEdges j) - k0) else 0) = 0 :=
        Finset.sum_eq_zero fun j _ => by simp [m.eq_ne_polar i j]
      rw [h1, h2, add_zero]
      ring
    · push Not at hEq
      by_cases hPol : ∃ j : Fin 6, e = m.polarEdges j
      · rcases hPol with ⟨j, rfl⟩
        rw [pachner23Deg_polarEdge]
        have h1 :
            ∑ i : Fin 3, (if m.polarEdges j = m.eqEdges i then
                1 - 2 * (k (m.eqEdges i) - k0) else 0) = 0 :=
          Finset.sum_eq_zero fun i _ => by simp [(m.eq_ne_polar i j).symm]
        have h2 :
            ∑ j' : Fin 6, (if m.polarEdges j = m.polarEdges j' then
                1 + 2 * (k (m.polarEdges j') - k0) else 0) =
              1 + 2 * (k (m.polarEdges j) - k0) := by
          have hrw :
              ∑ j' : Fin 6, (if m.polarEdges j = m.polarEdges j' then
                  1 + 2 * (k (m.polarEdges j') - k0) else 0) =
                ∑ j' : Fin 6, (if j = j' then 1 + 2 * (k (m.polarEdges j') - k0) else 0) := by
            apply Finset.sum_congr rfl
            intro j' _
            by_cases h : j = j'
            · simp [h]
            · have hne : m.polarEdges j ≠ m.polarEdges j' := fun hc => h (m.polar_injective hc)
              simp [h, hne]
          rw [hrw]
          simp
        rw [h1, h2, zero_add]
        ring
      · push Not at hPol
        rw [pachner23Deg_other m k e hEq hPol, sub_self]
        have h1 :
            ∑ i : Fin 3, (if e = m.eqEdges i then
                1 - 2 * (k (m.eqEdges i) - k0) else 0) = 0 :=
          Finset.sum_eq_zero fun i _ => by simp [hEq i]
        have h2 :
            ∑ j : Fin 6, (if e = m.polarEdges j then
                1 + 2 * (k (m.polarEdges j) - k0) else 0) = 0 :=
          Finset.sum_eq_zero fun j _ => by simp [hPol j]
        rw [h1, h2, add_zero]
  simp_rw [hpt]
  rw [Finset.sum_add_distrib]
  have hs1 :
      ∑ e : E, ∑ i : Fin 3, (if e = m.eqEdges i then 1 - 2 * (k (m.eqEdges i) - k0) else 0) =
        ∑ i : Fin 3, (1 - 2 * (k (m.eqEdges i) - k0)) := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    simp
  have hs2 :
      ∑ e : E, ∑ j : Fin 6, (if e = m.polarEdges j then 1 + 2 * (k (m.polarEdges j) - k0) else 0) =
        ∑ j : Fin 6, (1 + 2 * (k (m.polarEdges j) - k0)) := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro j _
    simp
  rw [hs1, hs2]
  ring

/-- Simplified general-target closed form:
`ΔS_Regge^{2→3}(k; k₀) = (3 - k₀)² + 9 - 2 ∑ (a_i - k₀) + 2 ∑ (b_j - k₀)`. -/
theorem pachner23ActionDelta_simplified (m : Pachner23Move E) (k : E → ℝ) (k0 : ℝ) :
    pachner23ActionDelta m k k0 =
      (3 - k0) ^ 2 + 9 - 2 * (∑ i : Fin 3, (k (m.eqEdges i) - k0)) +
        2 * (∑ j : Fin 6, (k (m.polarEdges j) - k0)) := by
  rw [pachner23ActionDelta_formula]
  simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum]
  norm_num
  ring

/-- **Exact `k₀ = 6` Regge Hinge-Action Increment (`B22` / `B55` / `B58`)**:
`ΔS_Regge^{2→3}(k; 6) = 18 - 2 ∑ (a_i - 6) + 2 ∑ (b_j - 6)`. -/
theorem pachner23ActionDelta_k6 (m : Pachner23Move E) (k : E → ℝ) :
    pachner23ActionDelta m k 6 =
      18 - 2 * (∑ i : Fin 3, (k (m.eqEdges i) - 6)) +
        2 * (∑ j : Fin 6, (k (m.polarEdges j) - 6)) := by
  rw [pachner23ActionDelta_simplified]
  ring

/-- Exact `k₀ = 6` expanded raw-degree-sum formula:
`ΔS_Regge^{2→3}(k; 6) = -18 - 2 ∑ a_i + 2 ∑ b_j` (accounting for the `3` vs `6` edge counts). -/
theorem pachner23ActionDelta_k6_raw (m : Pachner23Move E) (k : E → ℝ) :
    pachner23ActionDelta m k 6 =
      -18 - 2 * (∑ i : Fin 3, k (m.eqEdges i)) + 2 * (∑ j : Fin 6, k (m.polarEdges j)) := by
  rw [pachner23ActionDelta_k6]
  simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  norm_num
  ring

/-- Exact `2 → 3` action penalty on a flat `k ≡ 6` neighborhood: `ΔS_Regge^{2→3} = +18 > 0`. -/
theorem pachner23ActionDelta_flat_k6 (m : Pachner23Move E) :
    pachner23ActionDelta m (fun _ => (6 : ℝ)) 6 = 18 := by
  rw [pachner23ActionDelta_k6]
  simp

/-- **Exact `2 ↔ 3` Inverse Action Cancellation (`B22` / `B55` / `B58`)**:
`ΔS^{2→3}(k; k₀) + ΔS^{3→2}(pachner23Deg m k; k₀) = 0` for every target `k₀ : ℝ`. -/
theorem pachner_action_delta_inverse_cancel (m : Pachner23Move E) (k : E → ℝ) (k0 : ℝ) :
    pachner23ActionDelta m k k0 + pachner32ActionDelta m (pachner23Deg m k) k0 = 0 := by
  unfold pachner23ActionDelta pachner32ActionDelta
  rw [pachner32Deg_pachner23Deg]
  ring

/-- Exact general-target `2 → 3` smoothing threshold criterion:
`ΔS_Regge^{2→3}(k; k₀) < 0 ↔ ∑(a_i - k₀) - ∑(b_j - k₀) > ((3 - k₀)² + 9) / 2`. -/
theorem pachner23_smoothing_threshold_iff (m : Pachner23Move E) (k : E → ℝ) (k0 : ℝ) :
    pachner23ActionDelta m k k0 < 0 ↔
      ((3 - k0) ^ 2 + 9) / 2 <
        (∑ i : Fin 3, (k (m.eqEdges i) - k0)) - (∑ j : Fin 6, (k (m.polarEdges j) - k0)) := by
  rw [pachner23ActionDelta_simplified]
  constructor <;> intro h <;> linarith

/-- **Exact `k₀ = 6` Smoothing Threshold Criterion (Deviation Form)**:
`ΔS_Regge^{2→3}(k; 6) < 0 ↔ ∑_{i<3} (a_i - 6) - ∑_{j<6} (b_j - 6) > 9`. -/
theorem pachner23_smoothing_threshold_k6_iff (m : Pachner23Move E) (k : E → ℝ) :
    pachner23ActionDelta m k 6 < 0 ↔
      9 < (∑ i : Fin 3, (k (m.eqEdges i) - 6)) - (∑ j : Fin 6, (k (m.polarEdges j) - 6)) := by
  rw [pachner23ActionDelta_k6]
  constructor <;> intro h <;> linarith

/-- **Exact `k₀ = 6` Smoothing Threshold Criterion (Raw Degree-Sum Form)**:
because `3` equatorial edges drop by `1` while `6` polar edges rise by `1`,
`ΔS_Regge^{2→3}(k; 6) < 0 ↔ ∑_{j<6} b_j - ∑_{i<3} a_i < 9` (i.e. `∑ a_i - ∑ b_j > -9`). -/
theorem pachner23_smoothing_threshold_k6_raw_iff (m : Pachner23Move E) (k : E → ℝ) :
    pachner23ActionDelta m k 6 < 0 ↔
      -9 < (∑ i : Fin 3, k (m.eqEdges i)) - (∑ j : Fin 6, k (m.polarEdges j)) := by
  rw [pachner23ActionDelta_k6_raw]
  constructor <;> intro h <;> linarith

/-- **Hub-Splitting Regge Cooling Corollary (`B22` / `B55` / `B58`)**:
if the `6` polar cone edges have valence `≤ 6` and the `3` equatorial hub edges carry excess
valence `∑ (a_i - 6) > 9` (for example, all `a_i ≥ 10`), then the `2 → 3` Pachner move strictly
lowers the quadratic Regge action (`ΔS_Regge^{2→3} < 0`). -/
theorem pachner23_hub_splitting_strict_decrease (m : Pachner23Move E) (k : E → ℝ)
    (heq : 9 < ∑ i : Fin 3, (k (m.eqEdges i) - 6))
    (hpol : ∀ j : Fin 6, k (m.polarEdges j) ≤ 6) :
    pachner23ActionDelta m k 6 < 0 := by
  rw [pachner23_smoothing_threshold_k6_iff]
  have hpol_sum : ∑ j : Fin 6, (k (m.polarEdges j) - 6) ≤ 0 :=
    Finset.sum_nonpos fun j _ => sub_nonpos.mpr (hpol j)
  linarith

/-- Exact equilateral tetrahedral 3D Regge target valence `k_* = 2π / arccos(1/3) ≈ 5.1043`. -/
noncomputable def kReggeEquilateral : ℝ :=
  2 * Real.pi / Real.arccos (1 / 3 : ℝ)

/-- Exact closed-form `2 → 3` Pachner action increment at the exact equilateral 3D Regge target
`k_* = 2π / arccos(1/3)`. -/
theorem pachner23ActionDelta_equilateral (m : Pachner23Move E) (k : E → ℝ) :
    pachner23ActionDelta m k kReggeEquilateral =
      (3 - kReggeEquilateral) ^ 2 + 9 -
        2 * (∑ i : Fin 3, (k (m.eqEdges i) - kReggeEquilateral)) +
        2 * (∑ j : Fin 6, (k (m.polarEdges j) - kReggeEquilateral)) :=
  pachner23ActionDelta_simplified m k kReggeEquilateral

/-- **Exact Equilateral Tetrahedral Dihedral Packing Frustration (`5 < 2π / arccos(1/3) < 6`)**:
using `cos(2π/5) = sin(π/10) = (√5 - 1)/4 < 1/3 < 1/2 = cos(π/3)`, the exact 3D flat-space
hinge target `k_* = 2π / arccos(1/3)` lies strictly between `5` and `6`. -/
theorem kReggeEquilateral_bounds :
    5 < kReggeEquilateral ∧ kReggeEquilateral < 6 := by
  have hcos_third : Real.cos (Real.pi / 3) = 1 / 2 := Real.cos_pi_div_three
  have hcos_two_fifths : Real.cos (2 * Real.pi / 5) = (Real.sqrt 5 - 1) / 4 := by
    have harg : 2 * Real.pi / 5 = Real.pi / 2 - Real.pi / 10 := by ring
    rw [harg, Real.cos_pi_div_two_sub, sin_pi_div_ten_eq]
  have hsqrt5_lt : (Real.sqrt 5 - 1) / 4 < (1 / 3 : ℝ) := by
    have hsq : Real.sqrt 5 ^ 2 = 5 := Real.sq_sqrt (by norm_num)
    have hnn : 0 ≤ Real.sqrt 5 := Real.sqrt_nonneg 5
    nlinarith
  have harccos_gt : Real.pi / 3 < Real.arccos (1 / 3 : ℝ) := by
    have h := Real.arccos_lt_arccos (x := (1 / 3 : ℝ)) (y := (1 / 2 : ℝ))
      (by norm_num) (by norm_num) (by norm_num)
    rw [← hcos_third, Real.arccos_cos (by positivity) (by linarith [Real.pi_pos])] at h
    exact h
  have harccos_lt : Real.arccos (1 / 3 : ℝ) < 2 * Real.pi / 5 := by
    have h := Real.arccos_lt_arccos (x := (Real.sqrt 5 - 1) / 4) (y := (1 / 3 : ℝ))
      (by linarith [sin_pi_div_ten_pos]) hsqrt5_lt (by norm_num)
    rw [← hcos_two_fifths, Real.arccos_cos (by positivity) (by linarith [Real.pi_pos])] at h
    exact h
  have harccos_pos : 0 < Real.arccos (1 / 3 : ℝ) := lt_trans (by positivity) harccos_gt
  unfold kReggeEquilateral
  constructor
  · rw [lt_div_iff₀ harccos_pos]
    linarith
  · rw [div_lt_iff₀ harccos_pos]
    linarith

omit [DecidableEq E] in
/-- **Universal Geometric Frustration of Equilateral 3D Regge Triangulations**:
because `5 < 2π / arccos(1/3) < 6`, no integer edge valence can equal `kReggeEquilateral`, so
every nonempty integer-valued 3D triangulation has strictly positive equilateral Regge action. -/
theorem reggeHingeAction_equilateral_pos_of_int [Nonempty E] (k : E → ℤ) :
    0 < reggeHingeAction (fun e => (k e : ℝ)) kReggeEquilateral := by
  have hnn := reggeHingeAction_nonneg (fun e => (k e : ℝ)) kReggeEquilateral
  rcases lt_or_eq_of_le hnn with hpos | hzero
  · exact hpos
  · exfalso
    have hall := (reggeHingeAction_eq_zero_iff (fun e => (k e : ℝ)) kReggeEquilateral).mp hzero.symm
    obtain ⟨e₀⟩ := ‹Nonempty E›
    have heq := hall e₀
    rcases kReggeEquilateral_bounds with ⟨h5, h6⟩
    have h5' : (5 : ℝ) < (k e₀ : ℝ) := by linarith
    have h6' : (k e₀ : ℝ) < (6 : ℝ) := by linarith
    have h5z : (5 : ℤ) < k e₀ := by exact_mod_cast h5'
    have h6z : k e₀ < (6 : ℤ) := by exact_mod_cast h6'
    omega

end LocalPachner23

/-! ### 2B. Time-Evolving 4D Slice-Averaged Regge Action, Strict Convexity, & `CV²` Upper Bounds -/

section FourDSliceRegge

variable {S : Type*} [Fintype S]

/-- Varying-topology 4D spacetime slice-averaged Regge action over `T = |S|` spatial slices,
where slice `t` has spatial hinge set `E t` and valence profile `K t : E t → ℝ`. -/
noncomputable def spacetimeReggeAction (E : S → Type*) [∀ t, Fintype (E t)]
    (K : ∀ t, E t → ℝ) (k0 : ℝ) : ℝ :=
  (1 / (Fintype.card S : ℝ)) * ∑ t : S, reggeHingeAction (K t) k0

/-- Universal non-negativity of the varying-topology 4D spacetime Regge action. -/
theorem spacetimeReggeAction_nonneg (E : S → Type*) [∀ t, Fintype (E t)]
    (K : ∀ t, E t → ℝ) (k0 : ℝ) :
    0 ≤ spacetimeReggeAction E K k0 := by
  unfold spacetimeReggeAction
  exact mul_nonneg (by positivity) (Finset.sum_nonneg fun t _ => reggeHingeAction_nonneg _ _)

/-- Global flat-crystal minimizer characterization for varying-topology 4D spacetime Regge action:
`spacetimeReggeAction E K k₀ = 0 ↔ ∀ t e, K t e = k₀`. -/
theorem spacetimeReggeAction_eq_zero_iff [Nonempty S] (E : S → Type*) [∀ t, Fintype (E t)]
    (K : ∀ t, E t → ℝ) (k0 : ℝ) :
    spacetimeReggeAction E K k0 = 0 ↔ ∀ t e, K t e = k0 := by
  unfold spacetimeReggeAction
  have hcard : (0 : ℝ) < Fintype.card S := Nat.cast_pos.mpr Fintype.card_pos
  have hinv_ne : (1 / (Fintype.card S : ℝ)) ≠ 0 := (div_pos one_pos hcard).ne'
  rw [mul_eq_zero, or_iff_right hinv_ne,
    Finset.sum_eq_zero_iff_of_nonneg fun t _ => reggeHingeAction_nonneg (K t) k0]
  constructor
  · intro h t
    exact (reggeHingeAction_eq_zero_iff (K t) k0).mp (h t (Finset.mem_univ t))
  · intro h t _
    exact (reggeHingeAction_eq_zero_iff (K t) k0).mpr (h t)

/-- Exact single-slice `2 → 3` Pachner move increment in the 4D slice-averaged Regge action:
updating only slice `t₀` by a local `2 → 3` move shifts `spacetimeReggeAction` by exact
`(1 / |S|) * ΔS_Regge^{2→3}(K t₀; k₀)`. -/
theorem spacetimeReggeAction_single_slice_pachner23 [DecidableEq S]
    (E : S → Type*) [∀ t, Fintype (E t)] [∀ t, DecidableEq (E t)]
    (K : ∀ t, E t → ℝ) (t₀ : S) (m : Pachner23Move (E t₀)) (k0 : ℝ) :
    (1 / (Fintype.card S : ℝ)) *
        (reggeHingeAction (pachner23Deg m (K t₀)) k0 +
          ∑ t ∈ Finset.univ.erase t₀, reggeHingeAction (K t) k0) -
      spacetimeReggeAction E K k0 =
      (1 / (Fintype.card S : ℝ)) * pachner23ActionDelta m (K t₀) k0 := by
  unfold spacetimeReggeAction pachner23ActionDelta
  have hsplit :=
    Finset.add_sum_erase Finset.univ (fun t => reggeHingeAction (K t) k0) (Finset.mem_univ t₀)
  rw [← hsplit]
  ring

variable {E : Type*} [Fintype E]

/-- Fixed-mesh time-evolving 4D slice-averaged Regge action over `|S|` time slices. -/
noncomputable def sliceAvgReggeAction (K : S → E → ℝ) (k0 : ℝ) : ℝ :=
  (1 / (Fintype.card S : ℝ)) * ∑ t : S, reggeHingeAction (K t) k0

/-- Time-evolving 4D slice-averaged valence-disorder `CV²`:
`sliceAvgCvSq K = (1 / |S|) ∑_t Var(K t) / (meanVal (K t))²`. -/
noncomputable def sliceAvgCvSq (K : S → E → ℝ) : ℝ :=
  (1 / (Fintype.card S : ℝ)) * ∑ t : S, varVal (K t) / (meanVal (K t)) ^ 2

/-- Universal non-negativity of `sliceAvgReggeAction`. -/
theorem sliceAvgReggeAction_nonneg (K : S → E → ℝ) (k0 : ℝ) :
    0 ≤ sliceAvgReggeAction K k0 :=
  spacetimeReggeAction_nonneg (fun _ => E) K k0

/-- Exact global flat-crystal minimizer characterization for `sliceAvgReggeAction`. -/
theorem sliceAvgReggeAction_eq_zero_iff [Nonempty S] (K : S → E → ℝ) (k0 : ℝ) :
    sliceAvgReggeAction K k0 = 0 ↔ ∀ t e, K t e = k0 :=
  spacetimeReggeAction_eq_zero_iff (fun _ => E) K k0

/-- Exact identification of `sliceAvgReggeAction` with the pooled `S × E` Regge action divided by `|S|`. -/
theorem sliceAvgReggeAction_eq_pooled (K : S → E → ℝ) (k0 : ℝ) :
    sliceAvgReggeAction K k0 =
      (1 / (Fintype.card S : ℝ)) * reggeHingeAction (Function.uncurry K) k0 := by
  unfold sliceAvgReggeAction reggeHingeAction
  rw [Fintype.sum_prod_type]
  rfl

/-- Exact quadratic convex-combination identity for `sliceAvgReggeAction`:
`S_4D((1 - α) K₁ + α K₂) = (1 - α) S_4D(K₁) + α S_4D(K₂) - (α (1 - α) / |S|) ∑_{t, e} (K₁ t e - K₂ t e)²`. -/
theorem sliceAvgReggeAction_convex_combo (K₁ K₂ : S → E → ℝ) (k0 α : ℝ) :
    sliceAvgReggeAction (fun t e => (1 - α) * K₁ t e + α * K₂ t e) k0 =
      (1 - α) * sliceAvgReggeAction K₁ k0 + α * sliceAvgReggeAction K₂ k0 -
        (α * (1 - α) / (Fintype.card S : ℝ)) * ∑ t : S, ∑ e : E, (K₁ t e - K₂ t e) ^ 2 := by
  unfold sliceAvgReggeAction
  have hslice : ∀ t : S,
      reggeHingeAction (fun e => (1 - α) * K₁ t e + α * K₂ t e) k0 =
        (1 - α) * reggeHingeAction (K₁ t) k0 + α * reggeHingeAction (K₂ t) k0 -
          α * (1 - α) * ∑ e : E, (K₁ t e - K₂ t e) ^ 2 :=
    fun t => reggeHingeAction_convex_combo (K₁ t) (K₂ t) k0 α
  simp_rw [hslice]
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
    ← Finset.mul_sum]
  ring

/-- Universal convexity of the 4D slice-averaged Regge action under convex combinations of
time-evolving degree profiles. -/
theorem sliceAvgReggeAction_convex (K₁ K₂ : S → E → ℝ) (k0 α : ℝ) (h0 : 0 ≤ α) (h1 : α ≤ 1) :
    sliceAvgReggeAction (fun t e => (1 - α) * K₁ t e + α * K₂ t e) k0 ≤
      (1 - α) * sliceAvgReggeAction K₁ k0 + α * sliceAvgReggeAction K₂ k0 := by
  rw [sliceAvgReggeAction_convex_combo]
  have hpen : 0 ≤ (α * (1 - α) / (Fintype.card S : ℝ)) *
      ∑ t : S, ∑ e : E, (K₁ t e - K₂ t e) ^ 2 := by
    apply mul_nonneg (div_nonneg (mul_nonneg h0 (by linarith)) (Nat.cast_nonneg _))
    exact Finset.sum_nonneg fun t _ => Finset.sum_nonneg fun e _ => sq_nonneg _
  linarith

/-- **Exact Strict Convexity of the 4D Slice-Averaged Regge Action (`B22` / `B55` / `B58`)**:
for any distinct 4D degree profiles `K₁ ≠ K₂` and any `0 < α < 1`,
`S_4D((1 - α) K₁ + α K₂) < (1 - α) S_4D(K₁) + α S_4D(K₂)`. -/
theorem sliceAvgReggeAction_strictConvex [Nonempty S] (K₁ K₂ : S → E → ℝ) (k0 α : ℝ)
    (hne : K₁ ≠ K₂) (h0 : 0 < α) (h1 : α < 1) :
    sliceAvgReggeAction (fun t e => (1 - α) * K₁ t e + α * K₂ t e) k0 <
      (1 - α) * sliceAvgReggeAction K₁ k0 + α * sliceAvgReggeAction K₂ k0 := by
  rw [sliceAvgReggeAction_convex_combo]
  have hcard : (0 : ℝ) < Fintype.card S := Nat.cast_pos.mpr Fintype.card_pos
  have hex : ∃ t₀ : S, ∃ e₀ : E, K₁ t₀ e₀ ≠ K₂ t₀ e₀ := by
    by_contra hall
    push Not at hall
    exact hne (funext fun t => funext fun e => hall t e)
  rcases hex with ⟨t₀, e₀, hte⟩
  have hsingle : 0 < (K₁ t₀ e₀ - K₂ t₀ e₀) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hte)
  have hinner : (K₁ t₀ e₀ - K₂ t₀ e₀) ^ 2 ≤ ∑ e : E, (K₁ t₀ e - K₂ t₀ e) ^ 2 :=
    Finset.single_le_sum (f := fun e => (K₁ t₀ e - K₂ t₀ e) ^ 2)
      (fun e _ => sq_nonneg _) (Finset.mem_univ e₀)
  have houter : (∑ e : E, (K₁ t₀ e - K₂ t₀ e) ^ 2) ≤
      ∑ t : S, ∑ e : E, (K₁ t e - K₂ t e) ^ 2 :=
    Finset.single_le_sum (f := fun t => ∑ e : E, (K₁ t e - K₂ t e) ^ 2)
      (fun t _ => Finset.sum_nonneg fun e _ => sq_nonneg _) (Finset.mem_univ t₀)
  have hsum_pos : 0 < ∑ t : S, ∑ e : E, (K₁ t e - K₂ t e) ^ 2 :=
    lt_of_lt_of_le (lt_of_lt_of_le hsingle hinner) houter
  have hcoeff : 0 < α * (1 - α) / (Fintype.card S : ℝ) :=
    div_pos (mul_pos h0 (by linarith)) hcard
  have hpen : 0 < (α * (1 - α) / (Fintype.card S : ℝ)) *
      ∑ t : S, ∑ e : E, (K₁ t e - K₂ t e) ^ 2 := mul_pos hcoeff hsum_pos
  linarith

/-- Per-slice normalized `CV²` upper bound in terms of slice-local Regge actions. -/
theorem sliceAvgCvSq_le_per_slice_regge [Nonempty E] (K : S → E → ℝ) (k0 : ℝ)
    (hmean : ∀ t : S, meanVal (K t) ≠ 0) :
    sliceAvgCvSq K ≤
      (1 / (Fintype.card S : ℝ)) *
        ∑ t : S, reggeHingeAction (K t) k0 / ((Fintype.card E : ℝ) * (meanVal (K t)) ^ 2) := by
  unfold sliceAvgCvSq
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  exact Finset.sum_le_sum fun t _ => cv_sq_le_reggeHingeAction_normalized (K t) k0 (hmean t)

/-- **Uniform 4D Slice-Averaged `CV²` Upper Bound in Terms of 4D Regge Action (`B22` / `B55` / `B58`)**:
whenever every time slice has mean valence bounded below in magnitude by `μ > 0`
(`∀ t, μ ≤ |meanVal (K t)|`), the slice-averaged valence disorder satisfies
`sliceAvgCvSq K ≤ sliceAvgReggeAction K k₀ / (|E| * μ²)`. -/
theorem sliceAvgCvSq_le_sliceAvgReggeAction [Nonempty E] (K : S → E → ℝ) (k0 μ : ℝ)
    (hμ : 0 < μ) (hbound : ∀ t : S, μ ≤ |meanVal (K t)|) :
    sliceAvgCvSq K ≤ sliceAvgReggeAction K k0 / ((Fintype.card E : ℝ) * μ ^ 2) := by
  have hcardE : (0 : ℝ) < Fintype.card E := Nat.cast_pos.mpr Fintype.card_pos
  have hmean_ne : ∀ t : S, meanVal (K t) ≠ 0 := fun t h0 => by
    have h := hbound t
    rw [h0, abs_zero] at h
    linarith
  have hstep1 := sliceAvgCvSq_le_per_slice_regge K k0 hmean_ne
  have hstep2 :
      (1 / (Fintype.card S : ℝ)) *
          ∑ t : S, reggeHingeAction (K t) k0 / ((Fintype.card E : ℝ) * (meanVal (K t)) ^ 2) ≤
        (1 / (Fintype.card S : ℝ)) *
          ∑ t : S, reggeHingeAction (K t) k0 / ((Fintype.card E : ℝ) * μ ^ 2) := by
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    apply Finset.sum_le_sum
    intro t _
    have hsq : μ ^ 2 ≤ (meanVal (K t)) ^ 2 := by
      rw [← sq_abs (meanVal (K t))]
      exact pow_le_pow_left₀ hμ.le (hbound t) 2
    have hden_pos : 0 < (Fintype.card E : ℝ) * μ ^ 2 := mul_pos hcardE (sq_pos_of_pos hμ)
    exact div_le_div_of_nonneg_left (reggeHingeAction_nonneg (K t) k0) hden_pos
      (mul_le_mul_of_nonneg_left hsq hcardE.le)
  have heq :
      (1 / (Fintype.card S : ℝ)) *
          ∑ t : S, reggeHingeAction (K t) k0 / ((Fintype.card E : ℝ) * μ ^ 2) =
        sliceAvgReggeAction K k0 / ((Fintype.card E : ℝ) * μ ^ 2) := by
    unfold sliceAvgReggeAction
    rw [← Finset.sum_div]
    ring
  linarith

/-- Spacetime-pooled 4D `CV²` upper bound: treating `S × E` as a single 4D hinge ensemble,
`CV²(K) ≤ sliceAvgReggeAction K k₀ / (|E| * meanVal(K)²)`. -/
theorem pooled_cvSq_le_sliceAvgReggeAction [Nonempty S] [Nonempty E]
    (K : S → E → ℝ) (k0 : ℝ) (hmean : meanVal (Function.uncurry K) ≠ 0) :
    varVal (Function.uncurry K) / (meanVal (Function.uncurry K)) ^ 2 ≤
      sliceAvgReggeAction K k0 / ((Fintype.card E : ℝ) * (meanVal (Function.uncurry K)) ^ 2) := by
  have h := cv_sq_le_reggeHingeAction_normalized (Function.uncurry K) k0 hmean
  rw [sliceAvgReggeAction_eq_pooled]
  have hcard : (Fintype.card (S × E) : ℝ) = (Fintype.card S : ℝ) * (Fintype.card E : ℝ) := by
    rw [Fintype.card_prod, Nat.cast_mul]
  rw [hcard] at h
  have hcardS : (Fintype.card S : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have hcardE : (Fintype.card E : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have hm2 : (meanVal (Function.uncurry K)) ^ 2 ≠ 0 := pow_ne_zero 2 hmean
  have heq :
      reggeHingeAction (Function.uncurry K) k0 /
          ((Fintype.card S : ℝ) * (Fintype.card E : ℝ) * (meanVal (Function.uncurry K)) ^ 2) =
        (1 / (Fintype.card S : ℝ)) * reggeHingeAction (Function.uncurry K) k0 /
          ((Fintype.card E : ℝ) * (meanVal (Function.uncurry K)) ^ 2) := by
    field_simp [hcardS, hcardE, hm2]
  linarith

end FourDSliceRegge

end Pillar2ReggePachnerDynamics

/-! ## Pillar 3: Exact Hasenbusch 2-Level / Multi-Level Mass Preconditioning & Omelyan `2MN` Symplectic Time-Reversibility & Volume Preservation (`B57`) -/

section Pillar3HasenbuschAndOmelyan

/-! ### 3A. Universal 2-Level & Multi-Level (`k`-Level) Hasenbusch Mass Preconditioning -/

section HasenbuschPreconditioning

open scoped ComplexOrder

variable {Pos Neg : Type*} [Fintype Pos] [Fintype Neg] [DecidableEq Pos]

/-- Chiral squared Hermitian Kähler–Dirac operator `A(B, m) = Bᴴ * B + m² • 1`. -/
noncomputable def chiralSqOp (B : Matrix Neg Pos ℂ) (m : ℝ) : Matrix Pos Pos ℂ :=
  Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)

/-- Strict positive-definiteness of `chiralSqOp B m` for every nonzero real mass `m ≠ 0`. -/
theorem chiralSqOp_posDef (B : Matrix Neg Pos ℂ) {m : ℝ} (hm : m ≠ 0) :
    (chiralSqOp B m).PosDef :=
  chiralSq_posDef B m hm

/-- Strict positivity and exact reality of `(chiralSqOp B m).det` for every `m ≠ 0`. -/
theorem chiralSqOp_det_pos (B : Matrix Neg Pos ℂ) {m : ℝ} (hm : m ≠ 0) :
    0 < ((chiralSqOp B m).det).re ∧ ((chiralSqOp B m).det).im = 0 :=
  chiralSq_det_pos B m hm

/-- Nonsingularity (`IsUnit det`) of `chiralSqOp B m` for every `m ≠ 0`. -/
theorem chiralSqOp_isUnit_det (B : Matrix Neg Pos ℂ) {m : ℝ} (hm : m ≠ 0) :
    IsUnit (chiralSqOp B m).det :=
  chiralSq_isUnit_det B m hm

/-- Universal matrix determinant factorization `det A₀ = det A₁ * det(A₁⁻¹ * A₀)` whenever
`A₁` is nonsingular (`IsUnit A₁.det`). -/
theorem matrix_hasenbusch_det_factorization {R : Type*} [CommRing R] {ι : Type*}
    [Fintype ι] [DecidableEq ι] (A₀ A₁ : Matrix ι ι R) (hA₁ : IsUnit A₁.det) :
    A₀.det = A₁.det * (A₁⁻¹ * A₀).det := by
  have hmul : A₁ * (A₁⁻¹ * A₀) = A₀ := by
    rw [← Matrix.mul_assoc, Matrix.mul_nonsing_inv A₁ hA₁, Matrix.one_mul]
  calc
    A₀.det = (A₁ * (A₁⁻¹ * A₀)).det := by rw [hmul]
    _ = A₁.det * (A₁⁻¹ * A₀).det := Matrix.det_mul A₁ (A₁⁻¹ * A₀)

/-- **Universal 2-Level Hasenbusch Determinant Factorization (`B57`)**:
for any gauge configuration `B : Matrix Neg Pos ℂ` and nonzero masses `m₀, m₁ ≠ 0`,
`det(A₀) = det(A₁) * det(A₁⁻¹ * A₀)`. -/
theorem hasenbusch_det_factorization (B : Matrix Neg Pos ℂ) {m₀ m₁ : ℝ} (hm₁ : m₁ ≠ 0) :
    (chiralSqOp B m₀).det =
      (chiralSqOp B m₁).det * ((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det :=
  matrix_hasenbusch_det_factorization (chiralSqOp B m₀) (chiralSqOp B m₁)
    (chiralSq_isUnit_det B m₁ hm₁)

/-- Exact quotient form of the Hasenbusch ratio determinant:
`det(A₁⁻¹ * A₀) = det(A₀) / det(A₁)`. -/
theorem hasenbusch_ratio_det_eq_div (B : Matrix Neg Pos ℂ) {m₀ m₁ : ℝ} (hm₁ : m₁ ≠ 0) :
    ((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det =
      (chiralSqOp B m₀).det / (chiralSqOp B m₁).det := by
  have hne : (chiralSqOp B m₁).det ≠ 0 := (chiralSq_isUnit_det B m₁ hm₁).ne_zero
  have hfac := hasenbusch_det_factorization B (m₀ := m₀) hm₁
  exact eq_div_of_mul_eq hne (by rw [mul_comm, ← hfac])

/-- **Strict Positivity and Reality of the Hasenbusch Ratio Determinant (`B57`)**:
for EVERY gauge configuration `B` and EVERY `m₀ ≠ 0, m₁ ≠ 0`,
`0 < (det(A₁⁻¹ * A₀)).re` and `(det(A₁⁻¹ * A₀)).im = 0`. -/
theorem hasenbusch_ratio_det_pos_and_im_zero (B : Matrix Neg Pos ℂ)
    {m₀ m₁ : ℝ} (hm₀ : m₀ ≠ 0) (hm₁ : m₁ ≠ 0) :
    0 < (((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det).re ∧
      (((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det).im = 0 := by
  rw [hasenbusch_ratio_det_eq_div B hm₁]
  rcases chiralSqOp_det_pos B hm₀ with ⟨hre0, him0⟩
  rcases chiralSqOp_det_pos B hm₁ with ⟨hre1, him1⟩
  have hz0 : (chiralSqOp B m₀).det = (((chiralSqOp B m₀).det.re : ℝ) : ℂ) := by
    apply Complex.ext
    · simp
    · exact him0
  have hz1 : (chiralSqOp B m₁).det = (((chiralSqOp B m₁).det.re : ℝ) : ℂ) := by
    apply Complex.ext
    · simp
    · exact him1
  rw [hz0, hz1, ← Complex.ofReal_div, Complex.ofReal_re, Complex.ofReal_im]
  exact ⟨div_pos hre0 hre1, rfl⟩

/-- Exact real-part product identity for the 2-level Hasenbusch factorization:
`(det A₀).re = (det A₁).re * (det(A₁⁻¹ * A₀)).re`. -/
theorem hasenbusch_det_re_mul (B : Matrix Neg Pos ℂ) {m₀ m₁ : ℝ} (hm₀ : m₀ ≠ 0) (hm₁ : m₁ ≠ 0) :
    ((chiralSqOp B m₀).det).re =
      ((chiralSqOp B m₁).det).re * (((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det).re := by
  have hfac := congrArg Complex.re (hasenbusch_det_factorization B (m₀ := m₀) hm₁)
  rw [Complex.mul_re] at hfac
  have him1 : ((chiralSqOp B m₁).det).im = 0 := (chiralSq_det_pos B m₁ hm₁).2
  have himr : (((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det).im = 0 :=
    (hasenbusch_ratio_det_pos_and_im_zero B hm₀ hm₁).2
  rw [him1, himr, mul_zero, sub_zero] at hfac
  exact hfac

/-- Exact log-determinant additivity of 2-level Hasenbusch mass preconditioning:
`log (det A₀).re = log (det A₁).re + log (det(A₁⁻¹ * A₀)).re`. -/
theorem hasenbusch_log_det_add (B : Matrix Neg Pos ℂ) {m₀ m₁ : ℝ} (hm₀ : m₀ ≠ 0) (hm₁ : m₁ ≠ 0) :
    Real.log ((chiralSqOp B m₀).det).re =
      Real.log ((chiralSqOp B m₁).det).re +
        Real.log (((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det).re := by
  rw [hasenbusch_det_re_mul B hm₀ hm₁]
  exact Real.log_mul (chiralSq_det_pos B m₁ hm₁).1.ne'
    (hasenbusch_ratio_det_pos_and_im_zero B hm₀ hm₁).1.ne'

/-- Exact multi-flavor `N_f`-power 2-level Hasenbusch factorization:
`(det A₀) ^ N_f = (det A₁) ^ N_f * (det(A₁⁻¹ * A₀)) ^ N_f`. -/
theorem hasenbusch_multiflavor_det_factorization (B : Matrix Neg Pos ℂ)
    {m₀ m₁ : ℝ} (hm₁ : m₁ ≠ 0) (N_f : ℕ) :
    ((chiralSqOp B m₀).det) ^ N_f =
      ((chiralSqOp B m₁).det) ^ N_f * (((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det) ^ N_f := by
  rw [hasenbusch_det_factorization B (m₀ := m₀) hm₁, mul_pow]

/-- Exact full 4D skew-Hermitian Kähler–Dirac multi-flavor 2-level Hasenbusch factorization:
when `|Pos| = |Neg|`,
`det((D₄(B) + m₀)ᴴ (D₄(B) + m₀)) ^ N_f = (det A₁) ^ (2 N_f) * (det(A₁⁻¹ A₀)) ^ (2 N_f)`. -/
theorem hasenbusch_D4_multiflavor_factorization [DecidableEq Neg] (B : Matrix Neg Pos ℂ)
    (hsq : Fintype.card Pos = Fintype.card Neg) {m₀ m₁ : ℝ} (hm₁ : m₁ ≠ 0) (N_f : ℕ) :
    (((D4 B + (m₀ : ℂ) • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ))ᴴ *
        (D4 B + (m₀ : ℂ) • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ))).det) ^ N_f =
      ((chiralSqOp B m₁).det) ^ (2 * N_f) *
        (((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det) ^ (2 * N_f) := by
  rw [multiflavor_kd_det_factorization B hsq m₀ N_f]
  exact hasenbusch_multiflavor_det_factorization B hm₁ (2 * N_f)

/-- **Exact Shifted-Identity Form of the Hasenbusch Ratio Operator (`B57`)**:
`A₁⁻¹ * A₀ = 1 + (m₀² - m₁²) • A₁⁻¹` (explaining why the low-frequency Hasenbusch force scales
with `m₀² - m₁²` and stays bounded when `m₁ > m₀`). -/
theorem hasenbusch_shifted_identity_form (B : Matrix Neg Pos ℂ) {m₀ m₁ : ℝ} (hm₁ : m₁ ≠ 0) :
    (chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀ =
      (1 : Matrix Pos Pos ℂ) +
        (((m₀ * m₀ - m₁ * m₁ : ℝ) : ℂ) • (chiralSqOp B m₁)⁻¹) := by
  have hshift :
      chiralSqOp B m₀ =
        chiralSqOp B m₁ + (((m₀ * m₀ - m₁ * m₁ : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)) := by
    unfold chiralSqOp
    ext i j
    simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, Complex.ofReal_sub,
      Complex.ofReal_mul]
    ring
  rw [hshift, Matrix.mul_add, Matrix.nonsing_inv_mul _ (chiralSqOp_isUnit_det B hm₁),
    Matrix.mul_smul, Matrix.mul_one]

/-- Equal-mass collapse: when `m₀ = m₁ ≠ 0`, the Hasenbusch ratio operator is identically `1`. -/
theorem hasenbusch_equal_mass_eq_one (B : Matrix Neg Pos ℂ) {m : ℝ} (hm : m ≠ 0) :
    (chiralSqOp B m)⁻¹ * chiralSqOp B m = (1 : Matrix Pos Pos ℂ) := by
  rw [hasenbusch_shifted_identity_form B hm]
  simp

/-- Exact chiral gauge invariance of the heavy Hasenbusch factor `det(A₁)` under local
`U(N)/SU(N)` chiral gauge transformations `B' = G_neg * B * G_posᴴ`. -/
theorem hasenbusch_heavy_det_gauge_invariant [DecidableEq Neg] (B : Matrix Neg Pos ℂ)
    (G_neg : Matrix Neg Neg ℂ) (G_pos : Matrix Pos Pos ℂ)
    (hGn : IsUnitary G_neg) (hGp : IsUnitary G_pos) (m₁ : ℝ) :
    (chiralSqOp (G_neg * B * G_posᴴ) m₁).det = (chiralSqOp B m₁).det :=
  chiralSq_gauge_invariant_det B G_neg G_pos hGn hGp ((m₁ * m₁ : ℝ) : ℂ)

/-- Exact chiral gauge conjugation covariance of the Hasenbusch ratio operator `A₁⁻¹ * A₀` under
local `U(N)/SU(N)` chiral gauge transformations `B' = G_neg * B * G_posᴴ`. -/
theorem hasenbusch_ratio_gauge_conjugation [DecidableEq Neg] (B : Matrix Neg Pos ℂ)
    (G_neg : Matrix Neg Neg ℂ) (G_pos : Matrix Pos Pos ℂ)
    (hGn : IsUnitary G_neg) (hGp : IsUnitary G_pos) {m₀ m₁ : ℝ} (hm₁ : m₁ ≠ 0) :
    (chiralSqOp (G_neg * B * G_posᴴ) m₁)⁻¹ * chiralSqOp (G_neg * B * G_posᴴ) m₀ =
      G_pos * ((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀) * G_posᴴ := by
  have hA1 : chiralSqOp (G_neg * B * G_posᴴ) m₁ = G_pos * chiralSqOp B m₁ * G_posᴴ :=
    chiralSq_gauge_conjugation B G_neg G_pos hGn hGp ((m₁ * m₁ : ℝ) : ℂ)
  have hA0 : chiralSqOp (G_neg * B * G_posᴴ) m₀ = G_pos * chiralSqOp B m₀ * G_posᴴ :=
    chiralSq_gauge_conjugation B G_neg G_pos hGn hGp ((m₀ * m₀ : ℝ) : ℂ)
  rw [hA1, hA0, unitary_conj_inv G_pos _ hGp (chiralSqOp_isUnit_det B hm₁)]
  calc
    G_pos * (chiralSqOp B m₁)⁻¹ * G_posᴴ * (G_pos * chiralSqOp B m₀ * G_posᴴ)
        = G_pos * (chiralSqOp B m₁)⁻¹ * (G_posᴴ * G_pos) * chiralSqOp B m₀ * G_posᴴ := by
          simp [Matrix.mul_assoc]
    _ = G_pos * ((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀) * G_posᴴ := by
          rw [hGp.1, Matrix.mul_one]
          simp [Matrix.mul_assoc]

/-- **Exact `U(N)/SU(N)` Chiral Gauge Invariance of the Hasenbusch Ratio Determinant (`B57`)**:
`det((A₁')⁻¹ * A₀') = det(A₁⁻¹ * A₀)`. -/
theorem hasenbusch_ratio_det_gauge_invariant [DecidableEq Neg] (B : Matrix Neg Pos ℂ)
    (G_neg : Matrix Neg Neg ℂ) (G_pos : Matrix Pos Pos ℂ)
    (hGn : IsUnitary G_neg) (hGp : IsUnitary G_pos) {m₀ m₁ : ℝ} (hm₁ : m₁ ≠ 0) :
    ((chiralSqOp (G_neg * B * G_posᴴ) m₁)⁻¹ * chiralSqOp (G_neg * B * G_posᴴ) m₀).det =
      ((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det := by
  rw [hasenbusch_ratio_gauge_conjugation B G_neg G_pos hGn hGp hm₁,
    Matrix.det_mul, Matrix.det_mul]
  have hdet : G_pos.det * G_posᴴ.det = 1 := isUnitary_det_mul_conjTranspose hGp
  calc
    G_pos.det * ((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det * G_posᴴ.det
        = (G_pos.det * G_posᴴ.det) * ((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det := by ring
    _ = ((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀).det := by rw [hdet, one_mul]

/-- Exact chiral gauge invariance of the Hasenbusch ratio trace `tr(A₁⁻¹ * A₀)`. -/
theorem hasenbusch_ratio_trace_gauge_invariant [DecidableEq Neg] (B : Matrix Neg Pos ℂ)
    (G_neg : Matrix Neg Neg ℂ) (G_pos : Matrix Pos Pos ℂ)
    (hGn : IsUnitary G_neg) (hGp : IsUnitary G_pos) {m₀ m₁ : ℝ} (hm₁ : m₁ ≠ 0) :
    Matrix.trace ((chiralSqOp (G_neg * B * G_posᴴ) m₁)⁻¹ * chiralSqOp (G_neg * B * G_posᴴ) m₀) =
      Matrix.trace ((chiralSqOp B m₁)⁻¹ * chiralSqOp B m₀) := by
  rw [hasenbusch_ratio_gauge_conjugation B G_neg G_pos hGn hGp hm₁]
  exact unitary_conj_trace G_pos _ hGp

/-- **Exact Telescopic `k`-Level Hasenbusch Determinant Factorization (`B57`)**:
for any mass ladder `ms : ℕ → ℝ` with `∀ j ≤ k, ms j ≠ 0`,
`det(A(ms 0)) = det(A(ms k)) * ∏_{j < k} det(A(ms (j+1))⁻¹ * A(ms j))`. -/
theorem hasenbusch_telescopic_det_factorization (B : Matrix Neg Pos ℂ) (ms : ℕ → ℝ) (k : ℕ)
    (hms : ∀ j ≤ k, ms j ≠ 0) :
    (chiralSqOp B (ms 0)).det =
      (chiralSqOp B (ms k)).det *
        ∏ j ∈ Finset.range k, ((chiralSqOp B (ms (j + 1)))⁻¹ * chiralSqOp B (ms j)).det := by
  induction k with
  | zero =>
    simp
  | succ k ih =>
    have hms_k : ∀ j ≤ k, ms j ≠ 0 := fun j hj => hms j (by omega)
    have hnext : ms (k + 1) ≠ 0 := hms (k + 1) (le_refl _)
    rw [Finset.prod_range_succ, ih hms_k]
    rw [hasenbusch_det_factorization B (m₀ := ms k) hnext]
    ring

/-- Exact telescopic `k`-level multi-flavor `N_f`-power Hasenbusch factorization. -/
theorem hasenbusch_telescopic_multiflavor (B : Matrix Neg Pos ℂ) (ms : ℕ → ℝ) (k N_f : ℕ)
    (hms : ∀ j ≤ k, ms j ≠ 0) :
    ((chiralSqOp B (ms 0)).det) ^ N_f =
      ((chiralSqOp B (ms k)).det) ^ N_f *
        ∏ j ∈ Finset.range k,
          (((chiralSqOp B (ms (j + 1)))⁻¹ * chiralSqOp B (ms j)).det) ^ N_f := by
  rw [hasenbusch_telescopic_det_factorization B ms k hms, mul_pow, Finset.prod_pow]

/-- Exact telescopic `k`-level Hasenbusch log-determinant decomposition:
`log det A(ms 0) = log det A(ms k) + ∑_{j < k} log det(A(ms (j+1))⁻¹ * A(ms j))`. -/
theorem hasenbusch_telescopic_log_det (B : Matrix Neg Pos ℂ) (ms : ℕ → ℝ) (k : ℕ)
    (hms : ∀ j ≤ k, ms j ≠ 0) :
    Real.log ((chiralSqOp B (ms 0)).det).re =
      Real.log ((chiralSqOp B (ms k)).det).re +
        ∑ j ∈ Finset.range k,
          Real.log (((chiralSqOp B (ms (j + 1)))⁻¹ * chiralSqOp B (ms j)).det).re := by
  induction k with
  | zero =>
    simp
  | succ k ih =>
    have hms_k : ∀ j ≤ k, ms j ≠ 0 := fun j hj => hms j (by omega)
    have hk : ms k ≠ 0 := hms k (by omega)
    have hnext : ms (k + 1) ≠ 0 := hms (k + 1) (le_refl _)
    rw [Finset.sum_range_succ, ih hms_k, hasenbusch_log_det_add B hk hnext]
    ring

end HasenbuschPreconditioning

/-! ### 3B. Universal Symplectic Splitting-Integrator Algebra: Leapfrog, Omelyan `2MN`, & Nested Hasenbusch `2MN` -/

section SymplecticSplittingAlgebra

variable {n : Type*}

/-- Canonical drift substep on phase space `Q × P`: `(q, p) ↦ (q + h • p, p)`. -/
def driftStep (h : ℝ) (z : (n → ℝ) × (n → ℝ)) : (n → ℝ) × (n → ℝ) :=
  (z.1 + h • z.2, z.2)

/-- Canonical kick substep with force field `F : Q → P`: `(q, p) ↦ (q, p - h • F q)`. -/
def kickStep (F : (n → ℝ) → (n → ℝ)) (h : ℝ) (z : (n → ℝ) × (n → ℝ)) : (n → ℝ) × (n → ℝ) :=
  (z.1, z.2 - h • F z.1)

/-- Canonical time-reversal momentum-flip involution `R(q, p) = (q, -p)`. -/
def momFlip (z : (n → ℝ) × (n → ℝ)) : (n → ℝ) × (n → ℝ) :=
  (z.1, -z.2)

/-- Exact time-reversibility of a phase-space map `Φ` with respect to `momFlip`:
`R ∘ Φ ∘ R` is the two-sided inverse of `Φ`. -/
def IsTimeReversible (Φ : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ))) : Prop :=
  (momFlip ∘ Φ ∘ momFlip) ∘ Φ = id ∧ Φ ∘ (momFlip ∘ Φ ∘ momFlip) = id

/-- Exact involution property of momentum flip: `momFlip ∘ momFlip = id`. -/
theorem momFlip_involutive :
    (momFlip (n := n)) ∘ momFlip = id := by
  funext ⟨q, p⟩
  simp [momFlip]

/-- Drift substep additivity: `driftStep h₂ ∘ driftStep h₁ = driftStep (h₁ + h₂)`. -/
theorem driftStep_add (h₁ h₂ : ℝ) :
    (driftStep (n := n) h₂) ∘ driftStep h₁ = driftStep (h₁ + h₂) := by
  funext ⟨q, p⟩
  simp only [Function.comp_apply, driftStep, Prod.mk.injEq, and_true]
  ext i
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-- Zero-step drift is the identity map. -/
theorem driftStep_zero : (driftStep (n := n) 0) = id := by
  funext ⟨q, p⟩
  simp [driftStep]

/-- Exact drift step inverse: `driftStep (-h) ∘ driftStep h = id`. -/
theorem driftStep_inv (h : ℝ) :
    (driftStep (n := n) (-h)) ∘ driftStep h = id := by
  rw [driftStep_add, add_neg_cancel, driftStep_zero]

/-- Kick substep additivity: `kickStep F h₂ ∘ kickStep F h₁ = kickStep F (h₁ + h₂)`. -/
theorem kickStep_add (F : (n → ℝ) → (n → ℝ)) (h₁ h₂ : ℝ) :
    kickStep F h₂ ∘ kickStep F h₁ = kickStep F (h₁ + h₂) := by
  funext ⟨q, p⟩
  simp only [Function.comp_apply, kickStep, Prod.mk.injEq, true_and]
  ext i
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-- Zero-step kick is the identity map. -/
theorem kickStep_zero (F : (n → ℝ) → (n → ℝ)) : kickStep F 0 = id := by
  funext ⟨q, p⟩
  simp [kickStep]

/-- Exact kick step inverse: `kickStep F (-h) ∘ kickStep F h = id`. -/
theorem kickStep_inv (F : (n → ℝ) → (n → ℝ)) (h : ℝ) :
    kickStep F (-h) ∘ kickStep F h = id := by
  rw [kickStep_add, add_neg_cancel, kickStep_zero]

/-- Exact drift step time-reversibility: `momFlip ∘ driftStep h ∘ momFlip = driftStep (-h)`. -/
theorem momFlip_conj_driftStep (h : ℝ) :
    momFlip ∘ (driftStep (n := n) h) ∘ momFlip = driftStep (-h) := by
  funext ⟨q, p⟩
  simp only [Function.comp_apply, momFlip, driftStep, neg_neg, Prod.mk.injEq, and_true]
  ext i
  simp only [Pi.add_apply, Pi.smul_apply, Pi.neg_apply, smul_eq_mul]
  ring

/-- Exact kick step time-reversibility: `momFlip ∘ kickStep F h ∘ momFlip = kickStep F (-h)`. -/
theorem momFlip_conj_kickStep (F : (n → ℝ) → (n → ℝ)) (h : ℝ) :
    momFlip ∘ kickStep F h ∘ momFlip = kickStep F (-h) := by
  funext ⟨q, p⟩
  simp only [Function.comp_apply, momFlip, kickStep, Prod.mk.injEq, true_and]
  ext i
  simp only [Pi.sub_apply, Pi.smul_apply, Pi.neg_apply, smul_eq_mul]
  ring

/-- The identity map is time-reversible. -/
theorem isTimeReversible_id : IsTimeReversible (id : (n → ℝ) × (n → ℝ) → (n → ℝ) × (n → ℝ)) := by
  constructor <;> simp [momFlip_involutive]

/-- Every drift substep `driftStep h` is time-reversible. -/
theorem driftStep_isTimeReversible (h : ℝ) : IsTimeReversible (driftStep (n := n) h) := by
  constructor
  · rw [momFlip_conj_driftStep, driftStep_inv]
  · rw [momFlip_conj_driftStep, driftStep_add, neg_add_cancel, driftStep_zero]

/-- Every kick substep `kickStep F h` is time-reversible. -/
theorem kickStep_isTimeReversible (F : (n → ℝ) → (n → ℝ)) (h : ℝ) :
    IsTimeReversible (kickStep F h) := by
  constructor
  · rw [momFlip_conj_kickStep, kickStep_inv]
  · rw [momFlip_conj_kickStep, kickStep_add, neg_add_cancel, kickStep_zero]

/-- Every time-reversible phase-space map is an exact bijection (`Function.Bijective Φ`). -/
theorem isTimeReversible_bijective {Φ : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ))}
    (hΦ : IsTimeReversible Φ) : Function.Bijective Φ := by
  refine ⟨?_, ?_⟩
  · intro z₁ z₂ heq
    have h1 := congrFun hΦ.1 z₁
    have h2 := congrFun hΦ.1 z₂
    simp only [Function.comp_apply, id_eq] at h1 h2
    rw [heq] at h1
    rw [← h1, h2]
  · intro w
    refine ⟨(momFlip ∘ Φ ∘ momFlip) w, ?_⟩
    exact congrFun hΦ.2 w

/-- Explicit phase-space equivalence (`Equiv`) for any time-reversible integrator `Φ`, with
explicit inverse `momFlip ∘ Φ ∘ momFlip`. -/
def isTimeReversible_equiv {Φ : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ))}
    (hΦ : IsTimeReversible Φ) : ((n → ℝ) × (n → ℝ)) ≃ ((n → ℝ) × (n → ℝ)) where
  toFun := Φ
  invFun := momFlip ∘ Φ ∘ momFlip
  left_inv z := congrFun hΦ.1 z
  right_inv z := congrFun hΦ.2 z

/-- **Universal Palindromic Composition Time-Reversibility**:
if `A` and `B` are each time-reversible, then the palindromic sandwich `A ∘ B ∘ A` is
time-reversible! -/
theorem isTimeReversible_sandwich {A B : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ))}
    (hA : IsTimeReversible A) (hB : IsTimeReversible B) :
    IsTimeReversible (A ∘ B ∘ A) := by
  have hR2 : ∀ z : (n → ℝ) × (n → ℝ), momFlip (momFlip z) = z := congrFun momFlip_involutive
  have hconj :
      momFlip ∘ (A ∘ B ∘ A) ∘ momFlip =
        (momFlip ∘ A ∘ momFlip) ∘ (momFlip ∘ B ∘ momFlip) ∘ (momFlip ∘ A ∘ momFlip) := by
    funext z
    simp [Function.comp_apply, hR2]
  constructor
  · rw [hconj]
    funext z
    have hA1 : ∀ w, (momFlip ∘ A ∘ momFlip) (A w) = w := congrFun hA.1
    have hB1 : ∀ w, (momFlip ∘ B ∘ momFlip) (B w) = w := congrFun hB.1
    simp only [Function.comp_apply, id_eq]
    change (momFlip ∘ A ∘ momFlip) ((momFlip ∘ B ∘ momFlip)
      ((momFlip ∘ A ∘ momFlip) (A (B (A z))))) = z
    rw [hA1, hB1, hA1]
  · rw [hconj]
    funext z
    have hA2 : ∀ w, A ((momFlip ∘ A ∘ momFlip) w) = w := congrFun hA.2
    have hB2 : ∀ w, B ((momFlip ∘ B ∘ momFlip) w) = w := congrFun hB.2
    simp only [Function.comp_apply, id_eq]
    change A (B (A ((momFlip ∘ A ∘ momFlip)
      ((momFlip ∘ B ∘ momFlip) ((momFlip ∘ A ∘ momFlip) z))))) = z
    rw [hA2, hB2, hA2]

/-- General 5-stage palindromic composition `A ∘ B ∘ C ∘ B ∘ A` preserves exact time-reversibility. -/
theorem isTimeReversible_five_stage
    {A B C : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ))}
    (hA : IsTimeReversible A) (hB : IsTimeReversible B) (hC : IsTimeReversible C) :
    IsTimeReversible (A ∘ B ∘ C ∘ B ∘ A) := by
  have hmid : IsTimeReversible (B ∘ C ∘ B) := isTimeReversible_sandwich hB hC
  simpa [Function.comp_assoc] using isTimeReversible_sandwich hA hmid

/-- Conjugation of `m`-fold iteration by the momentum-flip involution:
`momFlip ∘ Φ^[m] ∘ momFlip = (momFlip ∘ Φ ∘ momFlip)^[m]`. -/
theorem momFlip_conj_iterate (Φ : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ))) (m : ℕ) :
    momFlip ∘ Φ^[m] ∘ momFlip = (momFlip ∘ Φ ∘ momFlip)^[m] := by
  have hR2 : ∀ z : (n → ℝ) × (n → ℝ), momFlip (momFlip z) = z := congrFun momFlip_involutive
  induction m with
  | zero =>
    funext z
    simp [hR2]
  | succ m ih =>
    funext z
    simp only [Function.comp_apply, Function.iterate_succ_apply']
    have hih := congrFun ih z
    simp only [Function.comp_apply] at hih
    rw [← hih, hR2]

/-- **Arbitrary `m`-Step MD Trajectory Iteration Time-Reversibility (`B57`)**:
if a single integrator step `Φ` is time-reversible, then the full `m`-step trajectory `Φ^[m]` is
time-reversible and hence an exact bijection for EVERY `m : ℕ`. -/
theorem isTimeReversible_iterate {Φ : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ))}
    (hΦ : IsTimeReversible Φ) (m : ℕ) :
    IsTimeReversible (Φ^[m]) := by
  let Ψ := momFlip ∘ Φ ∘ momFlip
  have hL : ∀ z, Ψ (Φ z) = z := congrFun hΦ.1
  have hR : ∀ z, Φ (Ψ z) = z := congrFun hΦ.2
  have hiterL : ∀ k z, Ψ^[k] (Φ^[k] z) = z := by
    intro k
    induction k with
    | zero => intro z; rfl
    | succ k ih =>
      intro z
      rw [Function.iterate_succ_apply, Function.iterate_succ_apply', hL, ih]
  have hiterR : ∀ k z, Φ^[k] (Ψ^[k] z) = z := by
    intro k
    induction k with
    | zero => intro z; rfl
    | succ k ih =>
      intro z
      rw [Function.iterate_succ_apply, Function.iterate_succ_apply', hR, ih]
  constructor
  · rw [momFlip_conj_iterate]
    funext z
    exact hiterL m z
  · rw [momFlip_conj_iterate]
    funext z
    exact hiterR m z

/-- Velocity-Verlet / Leapfrog symplectic integrator step:
`kick(dt/2) ∘ drift(dt) ∘ kick(dt/2)`. -/
noncomputable def leapfrogStep (F : (n → ℝ) → (n → ℝ)) (dt : ℝ) :
    ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ)) :=
  kickStep F (dt / 2) ∘ driftStep dt ∘ kickStep F (dt / 2)

/-- Exact Velocity-Verlet / Leapfrog time-reversibility. -/
theorem leapfrogStep_isTimeReversible (F : (n → ℝ) → (n → ℝ)) (dt : ℝ) :
    IsTimeReversible (leapfrogStep F dt) :=
  isTimeReversible_sandwich (kickStep_isTimeReversible F (dt / 2)) (driftStep_isTimeReversible dt)

/-- Exact `m`-step Leapfrog MD trajectory time-reversibility and bijectivity. -/
theorem leapfrogStep_iterate_bijective (F : (n → ℝ) → (n → ℝ)) (dt : ℝ) (m : ℕ) :
    IsTimeReversible ((leapfrogStep F dt)^[m]) ∧ Function.Bijective ((leapfrogStep F dt)^[m]) := by
  have h := isTimeReversible_iterate (leapfrogStep_isTimeReversible F dt) m
  exact ⟨h, isTimeReversible_bijective h⟩

/-- **Omelyan `2MN` Second-Order Minimum-Norm Symplectic Integrator (`B57`)**:
`kick(λ dt) ∘ drift(dt/2) ∘ kick((1 - 2λ) dt) ∘ drift(dt/2) ∘ kick(λ dt)` for arbitrary `λ : ℝ`. -/
noncomputable def omelyan2MN (F : (n → ℝ) → (n → ℝ)) (lam dt : ℝ) :
    ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ)) :=
  kickStep F (lam * dt) ∘ driftStep (dt / 2) ∘ kickStep F ((1 - 2 * lam) * dt) ∘
    driftStep (dt / 2) ∘ kickStep F (lam * dt)

/-- Exact total kick-weight consistency of Omelyan `2MN`: `λ + (1 - 2λ) + λ = 1` for EVERY `λ : ℝ`. -/
theorem omelyan2MN_kick_weights (lam : ℝ) :
    lam + (1 - 2 * lam) + lam = 1 := by ring

/-- Exact total drift-weight consistency of Omelyan `2MN`: `1/2 + 1/2 = 1`. -/
theorem omelyan2MN_drift_weights :
    (1 / 2 : ℝ) + (1 / 2 : ℝ) = 1 := by norm_num

/-- Exact total step-size consistency for Omelyan `2MN` kick and drift weights. -/
theorem omelyan2MN_step_weights (lam dt : ℝ) :
    lam * dt + (1 - 2 * lam) * dt + lam * dt = dt ∧ dt / 2 + dt / 2 = dt := by
  constructor <;> ring

/-- **Exact Time-Reversibility of Omelyan `2MN` for Arbitrary `λ, dt : ℝ` (`B57`)**. -/
theorem omelyan2MN_isTimeReversible (F : (n → ℝ) → (n → ℝ)) (lam dt : ℝ) :
    IsTimeReversible (omelyan2MN F lam dt) :=
  isTimeReversible_five_stage
    (kickStep_isTimeReversible F (lam * dt))
    (driftStep_isTimeReversible (dt / 2))
    (kickStep_isTimeReversible F ((1 - 2 * lam) * dt))

/-- Exact bijectivity of any `m`-step Omelyan `2MN` MD trajectory. -/
theorem omelyan2MN_iterate_reversible_bijective (F : (n → ℝ) → (n → ℝ)) (lam dt : ℝ) (m : ℕ) :
    IsTimeReversible ((omelyan2MN F lam dt)^[m]) ∧
      Function.Bijective ((omelyan2MN F lam dt)^[m]) := by
  have h := isTimeReversible_iterate (omelyan2MN_isTimeReversible F lam dt) m
  exact ⟨h, isTimeReversible_bijective h⟩

/-- Exact reduction identity: at `λ = 1/2`, Omelyan `2MN` collapses identically to Velocity-Verlet
/ Leapfrog (`omelyan2MN F (1/2) dt = leapfrogStep F dt`). -/
theorem omelyan2MN_half_eq_leapfrog (F : (n → ℝ) → (n → ℝ)) (dt : ℝ) :
    omelyan2MN F (1 / 2) dt = leapfrogStep F dt := by
  unfold omelyan2MN leapfrogStep
  have hmid : (1 - 2 * (1 / 2 : ℝ)) * dt = 0 := by ring
  have hlam : (1 / 2 : ℝ) * dt = dt / 2 := by ring
  rw [hmid, hlam, kickStep_zero]
  funext z
  have hdrift := congrFun (driftStep_add (n := n) (dt / 2) (dt / 2)) (kickStep F (dt / 2) z)
  simp only [Function.comp_apply, id_eq] at hdrift ⊢
  rw [show dt / 2 + dt / 2 = dt by ring] at hdrift
  rw [hdrift]

/-- **Nested 2-Timescale Sexton–Weingarten / Hasenbusch Omelyan `2MN` Integrator (`B57`)**:
`kick_low(λ dt) ∘ inner^[m] ∘ kick_low((1 - 2λ) dt) ∘ inner^[m] ∘ kick_low(λ dt)`. -/
def nestedHasenbusch2MN (F_low : (n → ℝ) → (n → ℝ))
    (inner : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ)))
    (m : ℕ) (lam dt : ℝ) : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ)) :=
  kickStep F_low (lam * dt) ∘ inner^[m] ∘ kickStep F_low ((1 - 2 * lam) * dt) ∘
    inner^[m] ∘ kickStep F_low (lam * dt)

/-- **Exact Time-Reversibility of Nested 2-Timescale Hasenbusch Omelyan `2MN` (`B57`)**:
whenever the fast inner integrator `inner` is time-reversible, the nested `2MN` step is
time-reversible for EVERY `m : ℕ` and EVERY `λ, dt : ℝ`. -/
theorem nestedHasenbusch2MN_isTimeReversible (F_low : (n → ℝ) → (n → ℝ))
    {inner : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ))}
    (hinner : IsTimeReversible inner) (m : ℕ) (lam dt : ℝ) :
    IsTimeReversible (nestedHasenbusch2MN F_low inner m lam dt) :=
  isTimeReversible_five_stage
    (kickStep_isTimeReversible F_low (lam * dt))
    (isTimeReversible_iterate hinner m)
    (kickStep_isTimeReversible F_low ((1 - 2 * lam) * dt))

/-- Exact `k`-step trajectory time-reversibility and bijectivity for nested Hasenbusch `2MN`
with an Omelyan `2MN` inner fast-force integrator (`B57`). -/
theorem nestedHasenbusch2MN_omelyan_trajectory (F_low F_high : (n → ℝ) → (n → ℝ))
    (m_in k_out : ℕ) (lam_out lam_in dt dt_in : ℝ) :
    let Φ := nestedHasenbusch2MN F_low (omelyan2MN F_high lam_in dt_in) m_in lam_out dt
    IsTimeReversible (Φ^[k_out]) ∧ Function.Bijective (Φ^[k_out]) := by
  dsimp only
  have hstep := nestedHasenbusch2MN_isTimeReversible F_low
    (omelyan2MN_isTimeReversible F_high lam_in dt_in) m_in lam_out dt
  have hiter := isTimeReversible_iterate hstep k_out
  exact ⟨hiter, isTimeReversible_bijective hiter⟩

end SymplecticSplittingAlgebra

/-! ### 3C. Linearized Symplectic Group `Sp(2n, ℝ)` & Exact Phase-Space Volume Preservation (`det J = 1`) -/

section LinearizedSymplecticGroup

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Canonical `2|n| × 2|n|` symplectic form `Ω = [[0, I], [-I, 0]]`. -/
def sympForm : Matrix (n ⊕ n) (n ⊕ n) ℝ :=
  Matrix.fromBlocks (0 : Matrix n n ℝ) 1 (-1) 0

/-- Symplectic group predicate `Sp(2n, ℝ)`: `Jᵀ * Ω * J = Ω`. -/
def IsSymplectic (J : Matrix (n ⊕ n) (n ⊕ n) ℝ) : Prop :=
  Jᵀ * sympForm * J = sympForm

/-- Linearized Jacobian matrix of `driftStep h`: `[[I, h I], [0, I]]`. -/
def driftJac (h : ℝ) : Matrix (n ⊕ n) (n ⊕ n) ℝ :=
  Matrix.fromBlocks (1 : Matrix n n ℝ) (h • (1 : Matrix n n ℝ)) 0 1

/-- Linearized Jacobian matrix of `kickStep F h` with Hessian `H = DF(q)`:
`[[I, 0], [-h H, I]]`. -/
def kickJac (H : Matrix n n ℝ) (h : ℝ) : Matrix (n ⊕ n) (n ⊕ n) ℝ :=
  Matrix.fromBlocks (1 : Matrix n n ℝ) 0 (-(h • H)) 1

omit [Fintype n] in
/-- Skew-symmetry of the canonical symplectic form: `Ωᵀ = -Ω`. -/
theorem sympForm_transpose : (sympForm (n := n))ᵀ = -sympForm := by
  have h1 : - -(1 : Matrix n n ℝ) = 1 := neg_neg _
  simp [sympForm, Matrix.fromBlocks_transpose, Matrix.fromBlocks_neg, h1]

/-- Exact complex-structure square identity of the symplectic form: `Ω * Ω = -1`. -/
theorem sympForm_sq : (sympForm (n := n)) * sympForm = -1 := by
  have h1 : (-1 : Matrix (n ⊕ n) (n ⊕ n) ℝ) = Matrix.fromBlocks (-1) 0 0 (-1) := by
    rw [← Matrix.fromBlocks_one, Matrix.fromBlocks_neg, neg_zero]
  rw [h1]
  simp [sympForm, Matrix.fromBlocks_multiply]

/-- Exact determinant of the canonical symplectic form: `det Ω = 1` for EVERY finite dimension `n`. -/
theorem sympForm_det : (sympForm (n := n)).det = 1 := by
  let L : Matrix (n ⊕ n) (n ⊕ n) ℝ := Matrix.fromBlocks 1 0 1 1
  have hL : L.det = 1 := by simp [L]
  have hprod : L * sympForm * L = Matrix.fromBlocks (1 : Matrix n n ℝ) 1 0 1 := by
    simp [L, sympForm, Matrix.fromBlocks_multiply]
  have hdet := congrArg Matrix.det hprod
  rw [Matrix.det_mul, Matrix.det_mul, hL, one_mul, mul_one,
    Matrix.det_fromBlocks_zero₂₁, Matrix.det_one, mul_one] at hdet
  exact hdet

/-- Every symplectic matrix `J ∈ Sp(2n, ℝ)` satisfies `(det J)² = 1`. -/
theorem isSymplectic_det_sq_eq_one {J : Matrix (n ⊕ n) (n ⊕ n) ℝ} (hJ : IsSymplectic J) :
    J.det ^ 2 = 1 := by
  have h := congrArg Matrix.det hJ
  rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, sympForm_det] at h
  linarith

/-- Identity matrix belongs to `Sp(2n, ℝ)`. -/
theorem isSymplectic_one : IsSymplectic (1 : Matrix (n ⊕ n) (n ⊕ n) ℝ) := by
  simp [IsSymplectic]

/-- Exact closure of the symplectic group `Sp(2n, ℝ)` under matrix multiplication. -/
theorem isSymplectic_mul {J₁ J₂ : Matrix (n ⊕ n) (n ⊕ n) ℝ}
    (h₁ : IsSymplectic J₁) (h₂ : IsSymplectic J₂) :
    IsSymplectic (J₁ * J₂) := by
  unfold IsSymplectic at *
  calc
    (J₁ * J₂)ᵀ * sympForm * (J₁ * J₂)
        = J₂ᵀ * (J₁ᵀ * sympForm * J₁) * J₂ := by simp [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = J₂ᵀ * sympForm * J₂ := by rw [h₁]
    _ = sympForm := h₂

/-- Exact closure of the symplectic group `Sp(2n, ℝ)` under arbitrary `m`-fold matrix powers. -/
theorem isSymplectic_pow {J : Matrix (n ⊕ n) (n ⊕ n) ℝ} (hJ : IsSymplectic J) (m : ℕ) :
    IsSymplectic (J ^ m) := by
  induction m with
  | zero => exact isSymplectic_one
  | succ m ih => rw [pow_succ]; exact isSymplectic_mul ih hJ

/-- Exact closure of unit-determinant volume-preserving matrices under products and powers. -/
theorem det_one_mul {J₁ J₂ : Matrix (n ⊕ n) (n ⊕ n) ℝ} (h₁ : J₁.det = 1) (h₂ : J₂.det = 1) :
    (J₁ * J₂).det = 1 := by
  rw [Matrix.det_mul, h₁, h₂, mul_one]

theorem det_one_pow {J : Matrix (n ⊕ n) (n ⊕ n) ℝ} (hJ : J.det = 1) (m : ℕ) :
    (J ^ m).det = 1 := by
  rw [Matrix.det_pow, hJ, one_pow]

/-- **Exact Symplecticity of the Linearized Drift Jacobian `driftJac h ∈ Sp(2n, ℝ)`**. -/
theorem driftJac_isSymplectic (h : ℝ) : IsSymplectic (driftJac (n := n) h) := by
  unfold IsSymplectic driftJac sympForm
  simp [Matrix.fromBlocks_transpose, Matrix.fromBlocks_multiply]

/-- **Exact Phase-Space Volume Preservation of Drift**: `det(driftJac h) = 1`. -/
theorem driftJac_det (h : ℝ) : (driftJac (n := n) h).det = 1 := by
  unfold driftJac
  simp

/-- **Exact Symplecticity of the Linearized Kick Jacobian `kickJac H h ∈ Sp(2n, ℝ)`** for ANY
symmetric Hessian `Hᵀ = H` (i.e., conservative gradient force `F = ∇V`). -/
theorem kickJac_isSymplectic {H : Matrix n n ℝ} (hH : Hᵀ = H) (h : ℝ) :
    IsSymplectic (kickJac H h) := by
  unfold IsSymplectic kickJac sympForm
  simp [Matrix.fromBlocks_transpose, Matrix.fromBlocks_multiply, hH]

/-- **Exact Phase-Space Volume Preservation of Kick**: `det(kickJac H h) = 1` for EVERY matrix `H`. -/
theorem kickJac_det (H : Matrix n n ℝ) (h : ℝ) : (kickJac H h).det = 1 := by
  unfold kickJac
  simp

/-- Linearized Jacobian of one Velocity-Verlet / Leapfrog step. -/
noncomputable def leapfrogJac (H₁ H₂ : Matrix n n ℝ) (dt : ℝ) : Matrix (n ⊕ n) (n ⊕ n) ℝ :=
  kickJac H₂ (dt / 2) * driftJac dt * kickJac H₁ (dt / 2)

/-- Exact symplecticity and Liouville volume preservation (`det = 1`) of Leapfrog. -/
theorem leapfrogJac_symplectic_and_det {H₁ H₂ : Matrix n n ℝ}
    (h₁ : H₁ᵀ = H₁) (h₂ : H₂ᵀ = H₂) (dt : ℝ) :
    IsSymplectic (leapfrogJac H₁ H₂ dt) ∧ (leapfrogJac H₁ H₂ dt).det = 1 := by
  refine ⟨?_, ?_⟩
  · exact isSymplectic_mul
      (isSymplectic_mul (kickJac_isSymplectic h₂ _) (driftJac_isSymplectic _))
      (kickJac_isSymplectic h₁ _)
  · exact det_one_mul (det_one_mul (kickJac_det _ _) (driftJac_det _)) (kickJac_det _ _)

/-- Linearized Jacobian of one Omelyan `2MN` step (`B57`). -/
noncomputable def omelyan2MNJac (H₁ H₂ H₃ : Matrix n n ℝ) (lam dt : ℝ) : Matrix (n ⊕ n) (n ⊕ n) ℝ :=
  kickJac H₃ (lam * dt) * driftJac (dt / 2) * kickJac H₂ ((1 - 2 * lam) * dt) *
    driftJac (dt / 2) * kickJac H₁ (lam * dt)

/-- **Exact Symplecticity & Volume Preservation (`det J = 1`) of Omelyan `2MN` (`B57`)** for
arbitrary `λ, dt : ℝ` and symmetric Hessians `H₁, H₂, H₃`. -/
theorem omelyan2MNJac_symplectic_and_det {H₁ H₂ H₃ : Matrix n n ℝ}
    (h₁ : H₁ᵀ = H₁) (h₂ : H₂ᵀ = H₂) (h₃ : H₃ᵀ = H₃) (lam dt : ℝ) :
    IsSymplectic (omelyan2MNJac H₁ H₂ H₃ lam dt) ∧ (omelyan2MNJac H₁ H₂ H₃ lam dt).det = 1 := by
  refine ⟨?_, ?_⟩
  · exact isSymplectic_mul
      (isSymplectic_mul
        (isSymplectic_mul
          (isSymplectic_mul (kickJac_isSymplectic h₃ _) (driftJac_isSymplectic _))
          (kickJac_isSymplectic h₂ _))
        (driftJac_isSymplectic _))
      (kickJac_isSymplectic h₁ _)
  · exact det_one_mul
      (det_one_mul
        (det_one_mul
          (det_one_mul (kickJac_det _ _) (driftJac_det _))
          (kickJac_det _ _))
        (driftJac_det _))
      (kickJac_det _ _)

/-- Linearized Jacobian of one nested 2-timescale Hasenbusch Omelyan `2MN` step (`B57`). -/
def nestedHasenbusch2MNJac (H₁ H₂ H₃ : Matrix n n ℝ)
    (J_in₁ J_in₂ : Matrix (n ⊕ n) (n ⊕ n) ℝ) (lam dt : ℝ) : Matrix (n ⊕ n) (n ⊕ n) ℝ :=
  kickJac H₃ (lam * dt) * J_in₂ * kickJac H₂ ((1 - 2 * lam) * dt) * J_in₁ * kickJac H₁ (lam * dt)

/-- **Exact Symplecticity & Volume Preservation (`det J = 1`) of Nested Hasenbusch `2MN` (`B57`)**:
whenever the slow Hessians `H₁, H₂, H₃` are symmetric and the fast inner trajectory Jacobians
`J_in₁, J_in₂` are symplectic with unit determinant, the full nested `2MN` step is symplectic
with exact `det = 1`. -/
theorem nestedHasenbusch2MNJac_symplectic_and_det {H₁ H₂ H₃ : Matrix n n ℝ}
    {J_in₁ J_in₂ : Matrix (n ⊕ n) (n ⊕ n) ℝ}
    (h₁ : H₁ᵀ = H₁) (h₂ : H₂ᵀ = H₂) (h₃ : H₃ᵀ = H₃)
    (hin₁ : IsSymplectic J_in₁) (hin₂ : IsSymplectic J_in₂)
    (hdet₁ : J_in₁.det = 1) (hdet₂ : J_in₂.det = 1) (lam dt : ℝ) :
    IsSymplectic (nestedHasenbusch2MNJac H₁ H₂ H₃ J_in₁ J_in₂ lam dt) ∧
      (nestedHasenbusch2MNJac H₁ H₂ H₃ J_in₁ J_in₂ lam dt).det = 1 := by
  refine ⟨?_, ?_⟩
  · exact isSymplectic_mul
      (isSymplectic_mul
        (isSymplectic_mul
          (isSymplectic_mul (kickJac_isSymplectic h₃ _) hin₂)
          (kickJac_isSymplectic h₂ _))
        hin₁)
      (kickJac_isSymplectic h₁ _)
  · exact det_one_mul
      (det_one_mul
        (det_one_mul
          (det_one_mul (kickJac_det _ _) hdet₂)
          (kickJac_det _ _))
        hdet₁)
      (kickJac_det _ _)

/-- Closure of symplecticity and exact unit-determinant volume preservation under arbitrary
finite lists of linearized MD trajectory steps (`List.foldl`). -/
theorem list_trajectory_symplectic_and_det (Js : List (Matrix (n ⊕ n) (n ⊕ n) ℝ))
    (hsymp : ∀ J ∈ Js, IsSymplectic J) (hdet : ∀ J ∈ Js, J.det = 1) :
    IsSymplectic (Js.foldl (· * ·) 1) ∧ (Js.foldl (· * ·) 1).det = 1 := by
  have hgen :
      ∀ (acc : Matrix (n ⊕ n) (n ⊕ n) ℝ), IsSymplectic acc → acc.det = 1 →
        IsSymplectic (Js.foldl (· * ·) acc) ∧ (Js.foldl (· * ·) acc).det = 1 := by
    induction Js with
    | nil =>
      intro acc ha hd
      exact ⟨ha, hd⟩
    | cons J rest ih =>
      intro acc ha hd
      simp only [List.foldl_cons]
      have hJ_s : IsSymplectic J := hsymp J (List.mem_cons_self ..)
      have hJ_d : J.det = 1 := hdet J (List.mem_cons_self ..)
      exact ih
        (fun X hX => hsymp X (List.mem_cons_of_mem J hX))
        (fun X hX => hdet X (List.mem_cons_of_mem J hX))
        (acc * J) (isSymplectic_mul ha hJ_s) (det_one_mul hd hJ_d)
  exact hgen 1 isSymplectic_one Matrix.det_one

end LinearizedSymplecticGroup

end Pillar3HasenbuschAndOmelyan

/-! ## Pillar 4: Universal Product-Group `U(1) × SU(N)` Gauge Invariance, `U(1) × ℤ_N` Center Factorization, & Unified Kähler–Dirac Determinant Factorization (`B57`) -/

section Pillar4ProductGroupAndUnifiedKD

/-! ### 4A. Product-Group `U(1) × SU(N)` Embedding, Homomorphism, Local Gauge Covariance, & Plaquette Factorization -/

section ProductGroupLinks

/-- Unit-modulus predicate on `U(1) ⊂ ℂ`: `z * star z = 1`. -/
def IsUnitMod (z : ℂ) : Prop :=
  z * star z = 1

theorem isUnitMod_ne_zero {z : ℂ} (hz : IsUnitMod z) : z ≠ 0 := by
  intro h0
  rw [IsUnitMod, h0, zero_mul] at hz
  exact zero_ne_one hz

theorem isUnitMod_one : IsUnitMod 1 := by
  simp [IsUnitMod]

theorem isUnitMod_star {z : ℂ} (hz : IsUnitMod z) : IsUnitMod (star z) := by
  unfold IsUnitMod at *
  rw [star_star, mul_comm]
  exact hz

theorem isUnitMod_mul {z₁ z₂ : ℂ} (h₁ : IsUnitMod z₁) (h₂ : IsUnitMod z₂) :
    IsUnitMod (z₁ * z₂) := by
  unfold IsUnitMod at *
  rw [StarMul.star_mul, mul_comm (star z₂) (star z₁)]
  calc
    z₁ * z₂ * (star z₁ * star z₂) = (z₁ * star z₁) * (z₂ * star z₂) := by ring
    _ = 1 := by rw [h₁, h₂, mul_one]

theorem isUnitMod_zpow {z : ℂ} (hz : IsUnitMod z) (q : ℤ) : IsUnitMod (z ^ q) := by
  unfold IsUnitMod at *
  have hstar : star (z ^ q) = (star z) ^ q := by
    simp only [Complex.star_def, map_zpow₀]
  rw [hstar, ← mul_zpow, hz, _root_.one_zpow]

/-- Product-group `U(1) × SU(N)` fundamental link embedding of charge `q : ℤ`:
`prodLink q z U = (z ^ q) • U`. -/
noncomputable def prodLink {N : ℕ} (q : ℤ) (z : ℂ) (U : Matrix (Fin N) (Fin N) ℂ) :
    Matrix (Fin N) (Fin N) ℂ :=
  (z ^ q) • U

/-- Exact unitarity of the product-group link `prodLink q z U ∈ U(N)` whenever `z ∈ U(1)` and
`U ∈ U(N)`. -/
theorem prodLink_isUnitary {N : ℕ} (q : ℤ) {z : ℂ} {U : Matrix (Fin N) (Fin N) ℂ}
    (hz : IsUnitMod z) (hU : IsUnitary U) :
    IsUnitary (prodLink q z U) := by
  have hzq : z ^ q * (starRingEnd ℂ) (z ^ q) = 1 := by
    have h1 := isUnitMod_zpow hz q
    unfold IsUnitMod at h1
    simpa [Complex.star_def] using h1
  have hzq' : (starRingEnd ℂ) (z ^ q) * z ^ q = 1 := by rw [mul_comm]; exact hzq
  have hstar : (starRingEnd ℂ) (z ^ q) = (starRingEnd ℂ) z ^ q := map_zpow₀ (starRingEnd ℂ) z q
  rw [hstar] at hzq hzq'
  constructor
  · simp [prodLink, Matrix.conjTranspose_smul, smul_smul, hzq, hU.1]
  · simp [prodLink, Matrix.conjTranspose_smul, smul_smul, hzq', hU.2]

/-- Exact determinant of `prodLink q z U`: `det((z ^ q) • U) = z ^ (q * N) * det U`. -/
theorem prodLink_det {N : ℕ} (q : ℤ) (z : ℂ) (U : Matrix (Fin N) (Fin N) ℂ) :
    (prodLink q z U).det = z ^ (q * (N : ℤ)) * U.det := by
  unfold prodLink
  rw [Matrix.det_smul, Fintype.card_fin]
  have hpow : (z ^ q) ^ N = z ^ (q * (N : ℤ)) := by
    rw [← zpow_natCast (z ^ q) N, ← _root_.zpow_mul]
  rw [hpow]

/-- Exact determinant of `prodLink q z U` for `U ∈ SU(N)` (`det U = 1`):
`det(prodLink q z U) = z ^ (q * N)`. -/
theorem prodLink_det_of_su {N : ℕ} (q : ℤ) (z : ℂ) {U : Matrix (Fin N) (Fin N) ℂ}
    (hdet : U.det = 1) :
    (prodLink q z U).det = z ^ (q * (N : ℤ)) := by
  rw [prodLink_det, hdet, mul_one]

/-- Exact product-group identity element: `prodLink q 1 1 = 1`. -/
theorem prodLink_one {N : ℕ} (q : ℤ) :
    prodLink q 1 (1 : Matrix (Fin N) (Fin N) ℂ) = 1 := by
  simp [prodLink]

/-- **Exact Product-Group Homomorphism (`B57`)**:
`prodLink q (z₁ * z₂) (U₁ * U₂) = prodLink q z₁ U₁ * prodLink q z₂ U₂`. -/
theorem prodLink_mul {N : ℕ} (q : ℤ) (z₁ z₂ : ℂ) (U₁ U₂ : Matrix (Fin N) (Fin N) ℂ) :
    prodLink q (z₁ * z₂) (U₁ * U₂) = prodLink q z₁ U₁ * prodLink q z₂ U₂ := by
  unfold prodLink
  rw [mul_zpow, Matrix.smul_mul, Matrix.mul_smul, smul_smul]

/-- **Exact Product-Group Inverse / Adjoint (`B57`)**:
`(prodLink q z U)ᴴ = prodLink q (star z) Uᴴ`. -/
theorem prodLink_conjTranspose {N : ℕ} (q : ℤ) (z : ℂ) (U : Matrix (Fin N) (Fin N) ℂ) :
    (prodLink q z U)ᴴ = prodLink q (star z) Uᴴ := by
  unfold prodLink
  rw [Matrix.conjTranspose_smul]
  have hstar : star (z ^ q) = (star z) ^ q := by
    simp only [Complex.star_def, map_zpow₀]
  rw [hstar]

/-- Charge-zero decoupling: `prodLink 0 z U = U`. -/
theorem prodLink_charge_zero {N : ℕ} (z : ℂ) (U : Matrix (Fin N) (Fin N) ℂ) :
    prodLink 0 z U = U := by
  simp [prodLink]

variable {V : Type*}

/-- Local `U(1)` multiplicative gauge transformation on a directed link `(u → v)`:
`z'(u, v) = α(u) * z * star (α(v))`. -/
noncomputable def u1LinkGauge (α : V → ℂ) (z : ℂ) (u v : V) : ℂ :=
  α u * z * star (α v)

/-- Local `U(1) × SU(N)` site gauge element `(α(v) ^ q) • g(v)`. -/
noncomputable def prodGaugeElem {N : ℕ} (q : ℤ) (α : V → ℂ) (g : V → Matrix (Fin N) (Fin N) ℂ) (v : V) :
    Matrix (Fin N) (Fin N) ℂ :=
  prodLink q (α v) (g v)

/-- Oriented 4-link `U(1)` plaquette holonomy `W_{U(1)} = z₁ * z₂ * star z₃ * star z₄`. -/
noncomputable def u1PlaqHolonomy (z₁ z₂ z₃ z₄ : ℂ) : ℂ :=
  z₁ * z₂ * star z₃ * star z₄

/-- Ordered `U(1)` path holonomy along an arbitrary finite sequence of vertices starting at `u`. -/
def u1PathHolonomy (z : V → V → ℂ) : V → List V → ℂ
  | _, [] => 1
  | u, v :: rest => z u v * u1PathHolonomy z v rest

/-- **Exact Local `U(1) × SU(N)` Gauge Covariance of Product Links (`B57`)**:
`prodLink q (α_u * z * star α_v) (g_u * U * g_vᴴ) = (α_u^q • g_u) * prodLink q z U * (α_v^q • g_v)ᴴ`. -/
theorem prodLink_gauge_covariant {N : ℕ} (q : ℤ) (α : V → ℂ)
    (g : V → Matrix (Fin N) (Fin N) ℂ) (z : ℂ) (U : Matrix (Fin N) (Fin N) ℂ) (u v : V) :
    prodLink q (u1LinkGauge α z u v) (gaugeLink g U u v) =
      gaugeLink (prodGaugeElem q α g) (prodLink q z U) u v := by
  unfold u1LinkGauge gaugeLink prodGaugeElem
  rw [prodLink_mul, prodLink_mul, ← prodLink_conjTranspose]

/-- Exact `U(1)` multiplicative plaquette holonomy gauge invariance for unit-modulus site phases. -/
theorem u1PlaqHolonomy_gauge_invariant (α : V → ℂ) (z₁ z₂ z₃ z₄ : ℂ) (v₀ v₁ v₂ v₃ : V)
    (hα₀ : IsUnitMod (α v₀)) (hα₁ : IsUnitMod (α v₁))
    (hα₂ : IsUnitMod (α v₂)) (hα₃ : IsUnitMod (α v₃)) :
    u1PlaqHolonomy (u1LinkGauge α z₁ v₀ v₁) (u1LinkGauge α z₂ v₁ v₂)
        (u1LinkGauge α z₃ v₃ v₂) (u1LinkGauge α z₄ v₀ v₃) =
      u1PlaqHolonomy z₁ z₂ z₃ z₄ := by
  unfold u1PlaqHolonomy u1LinkGauge
  simp only [StarMul.star_mul, star_star]
  have h0 : α v₀ * star (α v₀) = 1 := hα₀
  have h1 : α v₁ * star (α v₁) = 1 := hα₁
  have h2 : α v₂ * star (α v₂) = 1 := hα₂
  have h3 : α v₃ * star (α v₃) = 1 := hα₃
  calc
    α v₀ * z₁ * star (α v₁) * (α v₁ * z₂ * star (α v₂)) *
        (α v₂ * (star z₃ * star (α v₃))) * (α v₃ * (star z₄ * star (α v₀)))
        = (α v₀ * star (α v₀)) * (α v₁ * star (α v₁)) * (α v₂ * star (α v₂)) *
            (α v₃ * star (α v₃)) * (z₁ * z₂ * star z₃ * star z₄) := by ring
    _ = z₁ * z₂ * star z₃ * star z₄ := by rw [h0, h1, h2, h3]; ring

/-- **Exact Plaquette Holonomy Factorization (`B57`)**:
`W_prod = W_{U(1)}^q • W_{SU(N)}`. -/
theorem prodPlaqHolonomy_factorization {N : ℕ} (q : ℤ) (z₁ z₂ z₃ z₄ : ℂ)
    (U₁ U₂ U₃ U₄ : Matrix (Fin N) (Fin N) ℂ) :
    plaqHolonomy (prodLink q z₁ U₁) (prodLink q z₂ U₂)
        (prodLink q z₃ U₃) (prodLink q z₄ U₄) =
      prodLink q (u1PlaqHolonomy z₁ z₂ z₃ z₄) (plaqHolonomy U₁ U₂ U₃ U₄) := by
  unfold plaqHolonomy u1PlaqHolonomy
  rw [prodLink_conjTranspose, prodLink_conjTranspose,
    ← prodLink_mul, ← prodLink_mul, ← prodLink_mul]

/-- **Exact Plaquette Trace Factorization (`B57`)**:
`tr(W_prod) = W_{U(1)}^q * tr(W_{SU(N)})`. -/
theorem prodPlaqHolonomy_trace_factorization {N : ℕ} (q : ℤ) (z₁ z₂ z₃ z₄ : ℂ)
    (U₁ U₂ U₃ U₄ : Matrix (Fin N) (Fin N) ℂ) :
    (plaqHolonomy (prodLink q z₁ U₁) (prodLink q z₂ U₂)
        (prodLink q z₃ U₃) (prodLink q z₄ U₄)).trace =
      (u1PlaqHolonomy z₁ z₂ z₃ z₄) ^ q * (plaqHolonomy U₁ U₂ U₃ U₄).trace := by
  rw [prodPlaqHolonomy_factorization, prodLink, Matrix.trace_smul, smul_eq_mul]

/-- Exact plaquette determinant factorization:
`det(W_prod) = W_{U(1)}^(q * N) * det(W_{SU(N)})`. -/
theorem prodPlaqHolonomy_det_factorization {N : ℕ} (q : ℤ) (z₁ z₂ z₃ z₄ : ℂ)
    (U₁ U₂ U₃ U₄ : Matrix (Fin N) (Fin N) ℂ) :
    (plaqHolonomy (prodLink q z₁ U₁) (prodLink q z₂ U₂)
        (prodLink q z₃ U₃) (prodLink q z₄ U₄)).det =
      (u1PlaqHolonomy z₁ z₂ z₃ z₄) ^ (q * (N : ℤ)) * (plaqHolonomy U₁ U₂ U₃ U₄).det := by
  rw [prodPlaqHolonomy_factorization, prodLink_det]

/-- **Simultaneous Independent `U(1) × SU(N)` Gauge Invariance of All Three Plaquette Traces (`B57`)**:
under ANY independent local `U(1)` transformation `α : V → U(1)` and local `SU(N)` transformation
`g : V → SU(N)`, the `U(1)` plaquette, the `SU(N)` plaquette trace, AND the joint product
plaquette trace (and hence all three Wilson plaquette actions) are simultaneously invariant! -/
theorem prod_plaq_simultaneous_gauge_invariant {N : ℕ} (q : ℤ)
    (α : V → ℂ) (g : V → Matrix (Fin N) (Fin N) ℂ)
    (z₁ z₂ z₃ z₄ : ℂ) (U₁ U₂ U₃ U₄ : Matrix (Fin N) (Fin N) ℂ) (v₀ v₁ v₂ v₃ : V)
    (hα₀ : IsUnitMod (α v₀)) (hα₁ : IsUnitMod (α v₁))
    (hα₂ : IsUnitMod (α v₂)) (hα₃ : IsUnitMod (α v₃))
    (hg₀ : IsUnitary (g v₀)) (hg₁ : IsUnitary (g v₁))
    (hg₂ : IsUnitary (g v₂)) (hg₃ : IsUnitary (g v₃)) :
    u1PlaqHolonomy (u1LinkGauge α z₁ v₀ v₁) (u1LinkGauge α z₂ v₁ v₂)
        (u1LinkGauge α z₃ v₃ v₂) (u1LinkGauge α z₄ v₀ v₃) =
        u1PlaqHolonomy z₁ z₂ z₃ z₄ ∧
      (plaqHolonomy (gaugeLink g U₁ v₀ v₁) (gaugeLink g U₂ v₁ v₂)
          (gaugeLink g U₃ v₃ v₂) (gaugeLink g U₄ v₀ v₃)).trace =
        (plaqHolonomy U₁ U₂ U₃ U₄).trace ∧
      (plaqHolonomy
          (prodLink q (u1LinkGauge α z₁ v₀ v₁) (gaugeLink g U₁ v₀ v₁))
          (prodLink q (u1LinkGauge α z₂ v₁ v₂) (gaugeLink g U₂ v₁ v₂))
          (prodLink q (u1LinkGauge α z₃ v₃ v₂) (gaugeLink g U₃ v₃ v₂))
          (prodLink q (u1LinkGauge α z₄ v₀ v₃) (gaugeLink g U₄ v₀ v₃))).trace =
        (plaqHolonomy (prodLink q z₁ U₁) (prodLink q z₂ U₂)
          (prodLink q z₃ U₃) (prodLink q z₄ U₄)).trace := by
  have hu1 := u1PlaqHolonomy_gauge_invariant α z₁ z₂ z₃ z₄ v₀ v₁ v₂ v₃ hα₀ hα₁ hα₂ hα₃
  have hsu := LatticeGaugeCenter.plaqHolonomy_trace_gauge_invariant g U₁ U₂ U₃ U₄ v₀ v₁ v₂ v₃
    hg₀ hg₁ hg₂ hg₃
  refine ⟨hu1, hsu, ?_⟩
  rw [prodPlaqHolonomy_trace_factorization, prodPlaqHolonomy_trace_factorization, hu1, hsu]

/-- Exact finite-path holonomy factorization for arbitrary vertex lists:
`pathHolonomy (prodLink q z U) = prodLink q (u1PathHolonomy z) (pathHolonomy U)`. -/
theorem prodPathHolonomy_factorization {N : ℕ} (q : ℤ)
    (z : V → V → ℂ) (U : V → V → Matrix (Fin N) (Fin N) ℂ) (u : V) (vs : List V) :
    pathHolonomy (fun a b => prodLink q (z a b) (U a b)) u vs =
      prodLink q (u1PathHolonomy z u vs) (pathHolonomy U u vs) := by
  induction vs generalizing u with
  | nil =>
    simp [pathHolonomy, u1PathHolonomy, prodLink_one]
  | cons v rest ih =>
    simp only [pathHolonomy, u1PathHolonomy]
    rw [ih v, ← prodLink_mul]

end ProductGroupLinks

/-! ### 4B. Exact Polyakov Loop Factorization & Independent `U(1) × ℤ_N` Center Actions -/

section ProductCenterSymmetry

variable {V : Type*}

/-- Temporal `U(1)` Polyakov loop winding around `S¹(T)` at spatial site `v`. -/
noncomputable def u1PolyakovLoop {T : ℕ} (zt : V → ZMod T → ℂ) (v : V) : ℂ :=
  (List.finRange T).foldl (fun acc k => acc * zt v (k.val : ZMod T)) 1

/-- Global `U(1)` center twist multiplying every temporal `U(1)` link on time slice `t = 0` by `ζ`. -/
noncomputable def u1CenterTransform {T : ℕ} (ζ : ℂ) (zt : V → ZMod T → ℂ) :
    V → ZMod T → ℂ :=
  fun v t => if t = 0 then ζ * zt v t else zt v t

/-- `U(1)` timelike Wilson plaquette on spatial edge `(u, v)` at time slice `t : ZMod T`. -/
noncomputable def u1TimelikePlaq {T : ℕ} (zs : V → V → ZMod T → ℂ) (zt : V → ZMod T → ℂ)
    (u v : V) (t : ZMod T) : ℂ :=
  zs u v t * zt v t * star (zs u v (t + 1)) * star (zt u t)

/-- Full joint `U(1) × SU(N)` lattice gauge configuration `(zs, zt, Us, Ut)` on spatial vertices
`V` and periodic Euclidean time `ZMod T`. -/
structure ProdGaugeConfig (V : Type*) (N T : ℕ) where
  zs : V → V → ZMod T → ℂ
  zt : V → ZMod T → ℂ
  Us : V → V → ZMod T → Matrix (Fin N) (Fin N) ℂ
  Ut : V → ZMod T → Matrix (Fin N) (Fin N) ℂ

/-- Independent `U(1) × ℤ_N` center transformation acting by `(ζ, ω)` on `(zt, Ut)` and leaving
all spatial links `(zs, Us)` untouched. -/
noncomputable def prodCenterAction {N T : ℕ} (ζ ω : ℂ) (cfg : ProdGaugeConfig V N T) :
    ProdGaugeConfig V N T where
  zs := cfg.zs
  zt := u1CenterTransform ζ cfg.zt
  Us := cfg.Us
  Ut := centerTransform ω cfg.Ut

/-- Helper: product-link `List.foldl` factorization. -/
private theorem foldl_prodLink_factorization {α : Type*} {N : ℕ} (q : ℤ) (l : List α)
    (fz : α → ℂ) (fU : α → Matrix (Fin N) (Fin N) ℂ)
    (z0 : ℂ) (U0 : Matrix (Fin N) (Fin N) ℂ) :
    l.foldl (fun acc x => acc * prodLink q (fz x) (fU x)) (prodLink q z0 U0) =
      prodLink q (l.foldl (fun acc x => acc * fz x) z0)
        (l.foldl (fun acc x => acc * fU x) U0) := by
  induction l generalizing z0 U0 with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons, ← prodLink_mul]
    exact ih (z0 * fz x) (U0 * fU x)

/-- **Exact Polyakov Loop Factorization (`B57`)**:
`L_prod(v) = L_{U(1)}(v) ^ q • L_{SU(N)}(v)` for arbitrary `T : ℕ`, `N : ℕ`, `q : ℤ`. -/
theorem prodPolyakovLoop_factorization {N T : ℕ} (q : ℤ)
    (zt : V → ZMod T → ℂ) (Ut : V → ZMod T → Matrix (Fin N) (Fin N) ℂ) (v : V) :
    polyakovLoop (fun w t => prodLink q (zt w t) (Ut w t)) v =
      prodLink q (u1PolyakovLoop zt v) (polyakovLoop Ut v) := by
  unfold polyakovLoop u1PolyakovLoop
  simpa [prodLink_one] using
    foldl_prodLink_factorization q (List.finRange T)
      (fun k => zt v (k.val : ZMod T)) (fun k => Ut v (k.val : ZMod T)) 1 1

/-- Exact Polyakov loop trace factorization:
`tr(L_prod(v)) = L_{U(1)}(v) ^ q * tr(L_{SU(N)}(v))`. -/
theorem prodPolyakovTrace_factorization {N T : ℕ} (q : ℤ)
    (zt : V → ZMod T → ℂ) (Ut : V → ZMod T → Matrix (Fin N) (Fin N) ℂ) (v : V) :
    (polyakovLoop (fun w t => prodLink q (zt w t) (Ut w t)) v).trace =
      (u1PolyakovLoop zt v) ^ q * (polyakovLoop Ut v).trace := by
  rw [prodPolyakovLoop_factorization, prodLink, Matrix.trace_smul, smul_eq_mul]

/-- Exact invariance of `U(1)` timelike plaquettes under any unit-modulus `U(1)` center twist `ζ`. -/
theorem u1TimelikePlaq_center_invariant {T : ℕ} {ζ : ℂ} (hζ : IsUnitMod ζ)
    (zs : V → V → ZMod T → ℂ) (zt : V → ZMod T → ℂ) (u v : V) (t : ZMod T) :
    u1TimelikePlaq zs (u1CenterTransform ζ zt) u v t = u1TimelikePlaq zs zt u v t := by
  unfold u1TimelikePlaq u1CenterTransform
  by_cases ht : t = 0
  · subst ht
    simp only [ite_true, StarMul.star_mul]
    have h1 : ζ * star ζ = 1 := hζ
    calc
      zs u v 0 * (ζ * zt v 0) * star (zs u v (0 + 1)) * (star (zt u 0) * star ζ)
          = (ζ * star ζ) * (zs u v 0 * zt v 0 * star (zs u v (0 + 1)) * star (zt u 0)) := by ring
      _ = zs u v 0 * zt v 0 * star (zs u v (0 + 1)) * star (zt u 0) := by rw [h1, one_mul]
  · simp [ht]

/-- Helper: scalar pull-out for complex `List.foldl` products. -/
private theorem foldl_complex_mul_left {α : Type*} (l : List α) (f : α → ℂ) (ζ init : ℂ) :
    l.foldl (fun acc x => acc * f x) (ζ * init) = ζ * l.foldl (fun acc x => acc * f x) init := by
  induction l generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons, mul_assoc]
    exact ih (init * f x)

/-- Helper: congruence for complex `List.foldl` products. -/
private theorem foldl_complex_congr {α : Type*} (l : List α) (f g : α → ℂ) (init : ℂ)
    (h : ∀ x ∈ l, f x = g x) :
    l.foldl (fun acc x => acc * f x) init = l.foldl (fun acc x => acc * g x) init := by
  induction l generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [h x (List.mem_cons_self ..)]
    exact ih (init * g x) (fun y hy => h y (List.mem_cons_of_mem x hy))

/-- Exact `U(1)` Polyakov loop center rotation under `u1CenterTransform ζ`:
`L_{U(1)}'(v) = ζ * L_{U(1)}(v)` for every `T ≥ 1`. -/
theorem u1PolyakovLoop_centerTransform {T : ℕ} [NeZero T] (ζ : ℂ)
    (zt : V → ZMod T → ℂ) (v : V) :
    u1PolyakovLoop (u1CenterTransform ζ zt) v = ζ * u1PolyakovLoop zt v := by
  cases T with
  | zero => exact (NeZero.ne 0 rfl).elim
  | succ n =>
    unfold u1PolyakovLoop
    rw [List.finRange_succ, List.foldl_cons, List.foldl_cons]
    have h0 : u1CenterTransform ζ zt v ((0 : Fin (n + 1)).val : ZMod (n + 1)) =
        ζ * zt v ((0 : Fin (n + 1)).val : ZMod (n + 1)) := by
      simp [u1CenterTransform]
    rw [h0, one_mul, one_mul]
    have hrest :
        ∀ k ∈ (List.finRange n).map Fin.succ,
          u1CenterTransform ζ zt v (k.val : ZMod (n + 1)) = zt v (k.val : ZMod (n + 1)) := by
      intro k hk
      rcases List.mem_map.mp hk with ⟨j, _, rfl⟩
      have hne : ((j.succ).val : ZMod (n + 1)) ≠ 0 := by
        intro hzero
        have hdvd : (n + 1) ∣ (j.succ).val := (ZMod.natCast_eq_zero_iff _ _).mp hzero
        have hpos : 0 < (j.succ).val := Nat.succ_pos j.val
        have hlt : (j.succ).val < n + 1 := j.succ.isLt
        have hz : (j.succ).val = 0 := Nat.eq_zero_of_dvd_of_lt hdvd hlt
        omega
      simp only [u1CenterTransform, hne, ite_false]
    rw [foldl_complex_congr _ _ _ _ hrest]
    exact foldl_complex_mul_left _ _ ζ _

/-- Exact timelike plaquette factorization for a joint `U(1) × SU(N)` configuration:
`timelikePlaq(prodLink) = prodLink q (u1TimelikePlaq) (timelikePlaq)`. -/
theorem prodTimelikePlaq_factorization {N T : ℕ} (q : ℤ) (cfg : ProdGaugeConfig V N T)
    (u v : V) (t : ZMod T) :
    timelikePlaq (fun a b τ => prodLink q (cfg.zs a b τ) (cfg.Us a b τ))
        (fun a τ => prodLink q (cfg.zt a τ) (cfg.Ut a τ)) u v t =
      prodLink q (u1TimelikePlaq cfg.zs cfg.zt u v t) (timelikePlaq cfg.Us cfg.Ut u v t) := by
  unfold timelikePlaq u1TimelikePlaq
  rw [prodLink_conjTranspose, prodLink_conjTranspose,
    ← prodLink_mul, ← prodLink_mul, ← prodLink_mul]

/-- **Simultaneous Invariance of All Three Timelike Plaquettes (`U(1)`, `SU(N)`, & Joint Product)
under Independent `U(1) × ℤ_N` Center Action `(ζ, ω)` (`B57`)**. -/
theorem prodCenterAction_timelikePlaqs_invariant {N T : ℕ} (q : ℤ) {ζ ω : ℂ}
    (hζ : IsUnitMod ζ) (hω : IsUnitMod ω) (cfg : ProdGaugeConfig V N T) (u v : V) (t : ZMod T) :
    let cfg' := prodCenterAction ζ ω cfg
    u1TimelikePlaq cfg'.zs cfg'.zt u v t = u1TimelikePlaq cfg.zs cfg.zt u v t ∧
      timelikePlaq cfg'.Us cfg'.Ut u v t = timelikePlaq cfg.Us cfg.Ut u v t ∧
      timelikePlaq (fun a b τ => prodLink q (cfg'.zs a b τ) (cfg'.Us a b τ))
          (fun a τ => prodLink q (cfg'.zt a τ) (cfg'.Ut a τ)) u v t =
        timelikePlaq (fun a b τ => prodLink q (cfg.zs a b τ) (cfg.Us a b τ))
          (fun a τ => prodLink q (cfg.zt a τ) (cfg.Ut a τ)) u v t := by
  dsimp only
  have hu1 : u1TimelikePlaq (prodCenterAction ζ ω cfg).zs (prodCenterAction ζ ω cfg).zt u v t =
      u1TimelikePlaq cfg.zs cfg.zt u v t :=
    u1TimelikePlaq_center_invariant hζ cfg.zs cfg.zt u v t
  have hsu : timelikePlaq (prodCenterAction ζ ω cfg).Us (prodCenterAction ζ ω cfg).Ut u v t =
      timelikePlaq cfg.Us cfg.Ut u v t :=
    LatticeGaugeCenter.timelikePlaq_center_invariant ω hω cfg.Us cfg.Ut u v t
  refine ⟨hu1, hsu, ?_⟩
  rw [prodTimelikePlaq_factorization, prodTimelikePlaq_factorization, hu1, hsu]

/-- **Exact Independent `U(1) × ℤ_N` Polyakov Loop Rotations (`B57`)**:
under `prodCenterAction ζ ω`, `L_{U(1)} ↦ ζ * L_{U(1)}`, `L_{SU(N)} ↦ ω • L_{SU(N)}`, and
`L_prod ↦ (ζ ^ q * ω) • L_prod`. -/
theorem prodCenterAction_polyakov_rotations {N T : ℕ} [NeZero T] (q : ℤ) (ζ ω : ℂ)
    (cfg : ProdGaugeConfig V N T) (v : V) :
    let cfg' := prodCenterAction ζ ω cfg
    u1PolyakovLoop cfg'.zt v = ζ * u1PolyakovLoop cfg.zt v ∧
      polyakovLoop cfg'.Ut v = ω • polyakovLoop cfg.Ut v ∧
      polyakovLoop (fun w t => prodLink q (cfg'.zt w t) (cfg'.Ut w t)) v =
        (ζ ^ q * ω) • polyakovLoop (fun w t => prodLink q (cfg.zt w t) (cfg.Ut w t)) v := by
  dsimp only
  have hu1 : u1PolyakovLoop (prodCenterAction ζ ω cfg).zt v = ζ * u1PolyakovLoop cfg.zt v :=
    u1PolyakovLoop_centerTransform ζ cfg.zt v
  have hsu : polyakovLoop (prodCenterAction ζ ω cfg).Ut v = ω • polyakovLoop cfg.Ut v :=
    LatticeGaugeCenter.polyakovLoop_centerTransform ω cfg.Ut v
  refine ⟨hu1, hsu, ?_⟩
  rw [prodPolyakovLoop_factorization, prodPolyakovLoop_factorization, hu1, hsu]
  unfold prodLink
  rw [mul_zpow, smul_smul, smul_smul]
  congr 1
  ring

/-- **Exact `ℤ_N` Center Decoupling from `U(1)` (`B57`)**:
a pure `SU(N)` `ℤ_N` center flip `(1, ω)` leaves every `U(1)` link and `L_{U(1)}` strictly
untouched while rotating both `L_{SU(N)}` and `L_prod` by exact scalar factor `ω`. -/
theorem prodCenterAction_zn_decoupling {N T : ℕ} [NeZero T] (q : ℤ) (ω : ℂ)
    (cfg : ProdGaugeConfig V N T) (v : V) :
    let cfg' := prodCenterAction 1 ω cfg
    u1PolyakovLoop cfg'.zt v = u1PolyakovLoop cfg.zt v ∧
      polyakovLoop cfg'.Ut v = ω • polyakovLoop cfg.Ut v ∧
      polyakovLoop (fun w t => prodLink q (cfg'.zt w t) (cfg'.Ut w t)) v =
        ω • polyakovLoop (fun w t => prodLink q (cfg.zt w t) (cfg.Ut w t)) v := by
  simpa using prodCenterAction_polyakov_rotations q 1 ω cfg v

/-- **Exact `U(1)` Center Decoupling from `SU(N)` (`B57`)**:
a pure `U(1)` center twist `(ζ, 1)` leaves `L_{SU(N)}` strictly untouched while rotating `L_{U(1)}`
by `ζ` and `L_prod` by `ζ ^ q`. -/
theorem prodCenterAction_u1_decoupling {N T : ℕ} [NeZero T] (q : ℤ) (ζ : ℂ)
    (cfg : ProdGaugeConfig V N T) (v : V) :
    let cfg' := prodCenterAction ζ 1 cfg
    u1PolyakovLoop cfg'.zt v = ζ * u1PolyakovLoop cfg.zt v ∧
      polyakovLoop cfg'.Ut v = polyakovLoop cfg.Ut v ∧
      polyakovLoop (fun w t => prodLink q (cfg'.zt w t) (cfg'.Ut w t)) v =
        (ζ ^ q) • polyakovLoop (fun w t => prodLink q (cfg.zt w t) (cfg.Ut w t)) v := by
  simpa using prodCenterAction_polyakov_rotations q ζ 1 cfg v

/-- **Exact Diagonal `(U(1) × SU(N)) / ℤ_N` Center-Locking Invariance**:
whenever `ζ ^ q * ω = 1` (e.g. `q = 1, ζ = star ω`), the joint product Polyakov loop `L_prod` is
strictly invariant even while `L_{U(1)}` and `L_{SU(N)}` rotate oppositely! -/
theorem prodCenterAction_diagonal_center_invariant {N T : ℕ} [NeZero T] (q : ℤ) (ζ ω : ℂ)
    (hlock : ζ ^ q * ω = 1) (cfg : ProdGaugeConfig V N T) (v : V) :
    let cfg' := prodCenterAction ζ ω cfg
    polyakovLoop (fun w t => prodLink q (cfg'.zt w t) (cfg'.Ut w t)) v =
      polyakovLoop (fun w t => prodLink q (cfg.zt w t) (cfg.Ut w t)) v := by
  have h := (prodCenterAction_polyakov_rotations q ζ ω cfg v).2.2
  simpa [hlock] using h

end ProductCenterSymmetry

/-! ### 4C. Unified Multi-Sector Kähler–Dirac Block-Direct-Sum Determinant Factorization (`B57`) -/

section UnifiedKahlerDirac

variable {Pos₁ Neg₁ Pos₃ Neg₃ : Type*}
variable [Fintype Pos₁] [Fintype Neg₁] [Fintype Pos₃] [Fintype Neg₃]
variable [DecidableEq Pos₁] [DecidableEq Neg₁] [DecidableEq Pos₃] [DecidableEq Neg₃]

/-- Block-direct-sum chiral Kähler–Dirac coupling `B₁ ⊕ B₃` uniting the `U(1)` (`B₁`) and `SU(N)`
(`B₃`) gauge sectors on a shared spacetime triangulation (`B57`). -/
def blockDirectSum (B₁ : Matrix Neg₁ Pos₁ ℂ) (B₃ : Matrix Neg₃ Pos₃ ℂ) :
    Matrix (Neg₁ ⊕ Neg₃) (Pos₁ ⊕ Pos₃) ℂ :=
  Matrix.fromBlocks B₁ 0 0 B₃

omit [Fintype Pos₁] [Fintype Pos₃] [DecidableEq Neg₁] [DecidableEq Neg₃] in
/-- Exact block-diagonalization of `(B₁ ⊕ B₃)ᴴ * (B₁ ⊕ B₃) + x • 1`. -/
theorem blockDirectSum_chiralSq (B₁ : Matrix Neg₁ Pos₁ ℂ) (B₃ : Matrix Neg₃ Pos₃ ℂ) (x : ℂ) :
    (blockDirectSum B₁ B₃)ᴴ * (blockDirectSum B₁ B₃) +
        x • (1 : Matrix (Pos₁ ⊕ Pos₃) (Pos₁ ⊕ Pos₃) ℂ) =
      Matrix.fromBlocks
        (B₁ᴴ * B₁ + x • (1 : Matrix Pos₁ Pos₁ ℂ)) 0
        0 (B₃ᴴ * B₃ + x • (1 : Matrix Pos₃ Pos₃ ℂ)) := by
  unfold blockDirectSum
  have hct :
      (Matrix.fromBlocks B₁ (0 : Matrix Neg₁ Pos₃ ℂ) (0 : Matrix Neg₃ Pos₁ ℂ) B₃)ᴴ =
        Matrix.fromBlocks B₁ᴴ 0 0 B₃ᴴ := by
    ext i j
    cases i <;> cases j <;> simp
  rw [hct, Matrix.fromBlocks_multiply, ← Matrix.fromBlocks_one, Matrix.fromBlocks_smul,
    Matrix.fromBlocks_add]
  simp

omit [DecidableEq Neg₁] [DecidableEq Neg₃] in
/-- **Exact Unified Multi-Sector Kähler–Dirac Determinant Factorization (`B57`)**:
`det((B₁ ⊕ B₃)ᴴ (B₁ ⊕ B₃) + x • 1) = det(B₁ᴴ B₁ + x • 1) * det(B₃ᴴ B₃ + x • 1)` for ALL `x : ℂ`. -/
theorem unified_kd_det_factorization (B₁ : Matrix Neg₁ Pos₁ ℂ) (B₃ : Matrix Neg₃ Pos₃ ℂ) (x : ℂ) :
    ((blockDirectSum B₁ B₃)ᴴ * (blockDirectSum B₁ B₃) +
        x • (1 : Matrix (Pos₁ ⊕ Pos₃) (Pos₁ ⊕ Pos₃) ℂ)).det =
      (B₁ᴴ * B₁ + x • (1 : Matrix Pos₁ Pos₁ ℂ)).det *
        (B₃ᴴ * B₃ + x • (1 : Matrix Pos₃ Pos₃ ℂ)).det := by
  rw [blockDirectSum_chiralSq, blockDiag_det]

omit [DecidableEq Neg₁] [DecidableEq Neg₃] in
/-- **Strict Positivity and Reality of the Unified `(U₁, U₃, M)` Kähler–Dirac Determinant (`B57`)**:
for ALL `m ≠ 0` and ALL gauge configurations `(B₁, B₃)`,
`0 < (det((B₁ ⊕ B₃)ᴴ (B₁ ⊕ B₃) + m² • 1)).re` and `im = 0`. -/
theorem unified_kd_det_pos (B₁ : Matrix Neg₁ Pos₁ ℂ) (B₃ : Matrix Neg₃ Pos₃ ℂ)
    {m : ℝ} (hm : m ≠ 0) :
    0 < ((chiralSqOp (blockDirectSum B₁ B₃) m).det).re ∧
      ((chiralSqOp (blockDirectSum B₁ B₃) m).det).im = 0 :=
  chiralSqOp_det_pos (blockDirectSum B₁ B₃) hm

omit [DecidableEq Neg₁] [DecidableEq Neg₃] in
/-- Exact real-part factorization of the unified Kähler–Dirac determinant at nonzero real mass `m`. -/
theorem unified_kd_det_re_mul (B₁ : Matrix Neg₁ Pos₁ ℂ) (B₃ : Matrix Neg₃ Pos₃ ℂ)
    {m : ℝ} (hm : m ≠ 0) :
    ((chiralSqOp (blockDirectSum B₁ B₃) m).det).re =
      ((chiralSqOp B₁ m).det).re * ((chiralSqOp B₃ m).det).re := by
  have h := congrArg Complex.re (unified_kd_det_factorization B₁ B₃ ((m * m : ℝ) : ℂ))
  rw [Complex.mul_re, (chiralSq_det_pos B₁ m hm).2, (chiralSq_det_pos B₃ m hm).2,
    mul_zero, sub_zero] at h
  exact h

omit [DecidableEq Neg₁] [DecidableEq Neg₃] in
/-- **Exact Multi-Flavor Effective Action Additivity for Unified `(U₁, U₃, M)` Co-Evolution (`B57`)**:
`S_eff(B₁ ⊕ B₃) = S_eff(B₁) + S_eff(B₃)`. -/
theorem unified_kd_effective_action_add (B₁ : Matrix Neg₁ Pos₁ ℂ) (B₃ : Matrix Neg₃ Pos₃ ℂ)
    {m : ℝ} (hm : m ≠ 0) (N_f : ℕ) :
    -(N_f : ℝ) * Real.log ((chiralSqOp (blockDirectSum B₁ B₃) m).det).re =
      -(N_f : ℝ) * Real.log ((chiralSqOp B₁ m).det).re +
        -(N_f : ℝ) * Real.log ((chiralSqOp B₃ m).det).re := by
  rw [unified_kd_det_re_mul B₁ B₃ hm,
    Real.log_mul (chiralSqOp_det_pos B₁ hm).1.ne' (chiralSqOp_det_pos B₃ hm).1.ne']
  ring

/-- Exact full 4D skew-Hermitian `D4` multi-flavor determinant factorization for `B₁ ⊕ B₃`
whenever both chiral sectors are balanced (`|Pos₁| = |Neg₁|` and `|Pos₃| = |Neg₃|`). -/
theorem unified_kd_D4_multiflavor_factorization (B₁ : Matrix Neg₁ Pos₁ ℂ) (B₃ : Matrix Neg₃ Pos₃ ℂ)
    (hsq₁ : Fintype.card Pos₁ = Fintype.card Neg₁)
    (hsq₃ : Fintype.card Pos₃ = Fintype.card Neg₃) (m : ℝ) (N_f : ℕ) :
    (((D4 (blockDirectSum B₁ B₃) +
          (m : ℂ) • (1 : Matrix ((Pos₁ ⊕ Pos₃) ⊕ (Neg₁ ⊕ Neg₃))
            ((Pos₁ ⊕ Pos₃) ⊕ (Neg₁ ⊕ Neg₃)) ℂ))ᴴ *
        (D4 (blockDirectSum B₁ B₃) +
          (m : ℂ) • (1 : Matrix ((Pos₁ ⊕ Pos₃) ⊕ (Neg₁ ⊕ Neg₃))
            ((Pos₁ ⊕ Pos₃) ⊕ (Neg₁ ⊕ Neg₃)) ℂ))).det) ^ N_f =
      ((chiralSqOp B₁ m).det) ^ (2 * N_f) * ((chiralSqOp B₃ m).det) ^ (2 * N_f) := by
  have hsq : Fintype.card (Pos₁ ⊕ Pos₃) = Fintype.card (Neg₁ ⊕ Neg₃) := by
    simp [Fintype.card_sum, hsq₁, hsq₃]
  rw [multiflavor_kd_det_factorization (blockDirectSum B₁ B₃) hsq m N_f,
    unified_kd_det_factorization B₁ B₃ ((m * m : ℝ) : ℂ), mul_pow]
  rfl

omit [DecidableEq Pos₁] [DecidableEq Neg₁] [DecidableEq Pos₃] [DecidableEq Neg₃] in
/-- Exact block-direct-sum gauge transformation identity:
`(G₁_neg ⊕ G₃_neg) * (B₁ ⊕ B₃) * (G₁_pos ⊕ G₃_pos)ᴴ = (G₁_neg B₁ G₁_posᴴ) ⊕ (G₃_neg B₃ G₃_posᴴ)`. -/
theorem blockDirectSum_gauge_eq (B₁ : Matrix Neg₁ Pos₁ ℂ) (B₃ : Matrix Neg₃ Pos₃ ℂ)
    (G₁_neg : Matrix Neg₁ Neg₁ ℂ) (G₁_pos : Matrix Pos₁ Pos₁ ℂ)
    (G₃_neg : Matrix Neg₃ Neg₃ ℂ) (G₃_pos : Matrix Pos₃ Pos₃ ℂ) :
    Matrix.fromBlocks G₁_neg 0 0 G₃_neg * blockDirectSum B₁ B₃ *
        (Matrix.fromBlocks G₁_pos 0 0 G₃_pos)ᴴ =
      blockDirectSum (G₁_neg * B₁ * G₁_posᴴ) (G₃_neg * B₃ * G₃_posᴴ) := by
  unfold blockDirectSum
  have hct :
      (Matrix.fromBlocks G₁_pos 0 0 G₃_pos)ᴴ = Matrix.fromBlocks G₁_posᴴ 0 0 G₃_posᴴ := by
    ext i j
    cases i <;> cases j <;> simp
  rw [hct, Matrix.fromBlocks_multiply, Matrix.fromBlocks_multiply]
  simp

/-- **Exact `U(1) × SU(N)` Chiral Gauge Invariance of the Unified Kähler–Dirac Determinant (`B57`)**:
independent unitary gauge transformations on the `U(1)` (`B₁`) and `SU(N)` (`B₃`) sectors leave
`det((B₁ ⊕ B₃)ᴴ (B₁ ⊕ B₃) + x • 1)` strictly invariant. -/
theorem unified_kd_det_gauge_invariant (B₁ : Matrix Neg₁ Pos₁ ℂ) (B₃ : Matrix Neg₃ Pos₃ ℂ)
    (G₁_neg : Matrix Neg₁ Neg₁ ℂ) (G₁_pos : Matrix Pos₁ Pos₁ ℂ)
    (G₃_neg : Matrix Neg₃ Neg₃ ℂ) (G₃_pos : Matrix Pos₃ Pos₃ ℂ)
    (hG₁n : IsUnitary G₁_neg) (hG₁p : IsUnitary G₁_pos)
    (hG₃n : IsUnitary G₃_neg) (hG₃p : IsUnitary G₃_pos) (x : ℂ) :
    ((blockDirectSum (G₁_neg * B₁ * G₁_posᴴ) (G₃_neg * B₃ * G₃_posᴴ))ᴴ *
        (blockDirectSum (G₁_neg * B₁ * G₁_posᴴ) (G₃_neg * B₃ * G₃_posᴴ)) +
        x • (1 : Matrix (Pos₁ ⊕ Pos₃) (Pos₁ ⊕ Pos₃) ℂ)).det =
      ((blockDirectSum B₁ B₃)ᴴ * (blockDirectSum B₁ B₃) +
        x • (1 : Matrix (Pos₁ ⊕ Pos₃) (Pos₁ ⊕ Pos₃) ℂ)).det := by
  rw [← blockDirectSum_gauge_eq]
  exact chiralSq_gauge_invariant_det (blockDirectSum B₁ B₃)
    (Matrix.fromBlocks G₁_neg 0 0 G₃_neg) (Matrix.fromBlocks G₁_pos 0 0 G₃_pos)
    (blockDiag_isUnitary hG₁n hG₃n) (blockDiag_isUnitary hG₁p hG₃p) x

/-- Exact `U(1) × SU(N)` gauge invariance of the unified multi-flavor Kähler–Dirac effective action. -/
theorem unified_kd_effective_action_gauge_invariant
    (B₁ : Matrix Neg₁ Pos₁ ℂ) (B₃ : Matrix Neg₃ Pos₃ ℂ)
    (G₁_neg : Matrix Neg₁ Neg₁ ℂ) (G₁_pos : Matrix Pos₁ Pos₁ ℂ)
    (G₃_neg : Matrix Neg₃ Neg₃ ℂ) (G₃_pos : Matrix Pos₃ Pos₃ ℂ)
    (hG₁n : IsUnitary G₁_neg) (hG₁p : IsUnitary G₁_pos)
    (hG₃n : IsUnitary G₃_neg) (hG₃p : IsUnitary G₃_pos) (m : ℝ) (N_f : ℕ) :
    -(N_f : ℝ) * Real.log
        ((chiralSqOp (blockDirectSum (G₁_neg * B₁ * G₁_posᴴ) (G₃_neg * B₃ * G₃_posᴴ)) m).det).re =
      -(N_f : ℝ) * Real.log ((chiralSqOp (blockDirectSum B₁ B₃) m).det).re := by
  unfold chiralSqOp
  rw [unified_kd_det_gauge_invariant B₁ B₃ G₁_neg G₁_pos G₃_neg G₃_pos
    hG₁n hG₁p hG₃n hG₃p ((m * m : ℝ) : ℂ)]

/-- Exact inverse of a block-diagonal nonsingular matrix:
`(A₁ ⊕ A₃)⁻¹ = A₁⁻¹ ⊕ A₃⁻¹`. -/
theorem blockDiag_inv {R : Type*} [CommRing R] {k₁ k₃ : Type*}
    [Fintype k₁] [Fintype k₃] [DecidableEq k₁] [DecidableEq k₃]
    (A₁ : Matrix k₁ k₁ R) (A₃ : Matrix k₃ k₃ R)
    (h₁ : IsUnit A₁.det) (h₃ : IsUnit A₃.det) :
    (Matrix.fromBlocks A₁ 0 0 A₃)⁻¹ = Matrix.fromBlocks A₁⁻¹ 0 0 A₃⁻¹ := by
  apply Matrix.inv_eq_right_inv
  rw [blockDiag_mul, Matrix.mul_nonsing_inv A₁ h₁, Matrix.mul_nonsing_inv A₃ h₃,
    Matrix.fromBlocks_one]

omit [DecidableEq Neg₁] [DecidableEq Neg₃] in
/-- **Exact Chiral-Condensate Additivity across Unified `U(1) × SU(N)` Sectors (`B57`)**:
for any nonzero real mass `m ≠ 0`, the unified chiral condensate splits identically as the sum
of the `U(1)` and `SU(N)` sector condensates:
`m * tr((A₁ ⊕ A₃)⁻¹) = m * tr(A₁⁻¹) + m * tr(A₃⁻¹)`. -/
theorem unified_kd_condensate_add (B₁ : Matrix Neg₁ Pos₁ ℂ) (B₃ : Matrix Neg₃ Pos₃ ℂ)
    {m : ℝ} (hm : m ≠ 0) :
    (m : ℂ) * Matrix.trace (chiralSqOp (blockDirectSum B₁ B₃) m)⁻¹ =
      (m : ℂ) * Matrix.trace (chiralSqOp B₁ m)⁻¹ +
        (m : ℂ) * Matrix.trace (chiralSqOp B₃ m)⁻¹ := by
  have hsq : chiralSqOp (blockDirectSum B₁ B₃) m =
      Matrix.fromBlocks (chiralSqOp B₁ m) 0 0 (chiralSqOp B₃ m) :=
    blockDirectSum_chiralSq B₁ B₃ ((m * m : ℝ) : ℂ)
  rw [hsq, blockDiag_inv _ _ (chiralSqOp_isUnit_det B₁ hm) (chiralSqOp_isUnit_det B₃ hm),
    blockDiag_trace, mul_add]

end UnifiedKahlerDirac

end Pillar4ProductGroupAndUnifiedKD

end ChiralSymmetryAndReggeDynamics
end WolframGauge
