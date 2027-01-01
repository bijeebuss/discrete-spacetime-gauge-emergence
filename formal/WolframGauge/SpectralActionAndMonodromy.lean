import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Complex.Basic
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.LinearAlgebra.Matrix.Charpoly.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import WolframGauge.GaussBonnetAndRefinement
import WolframGauge.LatticeGaugeCenter

/-!
# Universal Spectral-Action & Wilson–Frobenius Bounds, `O(n)/U(n)` Path Holonomy & Pure-Braid Monodromy Algebra, Reversible-Jump / 2-Stage HMC Detailed Balance, and Fermion–Boson Induced-Action Duality (`B56`)

> **STATUS: PROVED** — All universal spectral-action / heat-kernel moment, chiral resolvent
> condensate, Wilson–Frobenius plaquette energy bound, mixed second-difference, `O(n)/SO(n)` &
> `U(n)/SU(n)` path holonomy, pure-braid monodromy / Lie-algebra / block-diagonal factorization,
> stochastic Markov-kernel / Metropolis–Hastings / Creutz / Reversible-Jump / alternating joint
> `(U, M)` stationarity, and Chebyshev / Gibbs fermion-vs-boson backreaction theorems below are
> proved with zero `sorry`, zero `native_decide`, and strictly standard Lean axioms
> (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Pillar 1 — Discrete Spectral-Action / Heat-Kernel Moment Gauge Invariance, Wilson–Frobenius
   Plaquette Bounds, & Mixed Second-Difference Identities (`B25` / `B33` / `B45` / `B54`)**:
   - Exact preservation of matrix powers `(G * H * Gᴴ) ^ k = G * H ^ k * Gᴴ`, shifted powers
     `(G * H * Gᴴ + x • 1) ^ k`, heat-kernel moments `tr(H^k)`, finite spectral-action polynomials
     `∑ k ∈ s, c k * tr(H^k)`, and real-orthogonal counterparts under arbitrary unitary/orthogonal
     gauge conjugation.
   - Exact conjugation covariance and trace invariance of matrix inverses `(G * A * Gᴴ)⁻¹` and
     chiral block resolvents `(Bᴴ B + m² I)⁻¹` under local chiral unitary gauge transformations
     `B' = G_neg * B * G_posᴴ`, yielding exact gauge invariance of the chiral condensate
     `m * tr((Bᴴ B + m² I)⁻¹)` (`chiralCondensate_gauge_invariant`).
   - Exact Wilson–Frobenius plaquette identities `realFrobNormSq (1 - W) = 2 * tr(1 - W)` (for
     orthogonal `W`) and `frobNormSq (1 - W) = 2 * Re tr(1 - W)` (for unitary `W`), yielding
     universal Yang–Mills plaquette energy bounds `0 ≤ E_YM(W) ≤ 2 |n|` with exact ground-state
     (`E_YM = 0 ↔ W = 1`) and maximal-frustration (`E_YM = 2 |n| ↔ W = -1`) characterizations.
   - Exact `2 × 2` mixed second-difference (`mixedDiff2`) symmetry, vanishing on additive
     observables, invariance under constants and additive linear volume terms `κ * (T_a + T_b)`,
     linearity, and triangle-inequality bounds.

2. **Pillar 2 — Universal `O(n)/SO(n)` & `U(n)/SU(n)` Wilczek–Zee Path Holonomy, Pure-Braid
   Monodromy Algebra, & Disjoint Two-Defect Block Factorization (`B20` / `B23` / `B25` / `B34` /
   `B38`)**:
   - Closure of `O(n)`, `SO(n)`, `U(n)`, and `SU(n)` under multiplication, transpose /
     conjugate-transpose, and arbitrary finite path-ordered products `listProd`.
   - Exact telescoping endpoint covariance, closed-loop basepoint conjugation, and exact
     invariance of loop trace, determinant, characteristic polynomial `charpoly`, and Yang–Mills /
     Wilson energy for arbitrary finite orthogonal and unitary link chains.
   - Pure-braid monodromy `pureBraid B = B * B`, commutator `matComm A B = A * B - B * A`, and
     Yang–Baxter defect `ybDefect`: conjugation covariance, Frobenius-norm gauge invariance,
     Jacobi identity, vanishing on commuting generators, `so(n)` and `su(n)` Lie-algebra closure,
     and `skewPart` covariance.
   - Exact disjoint two-defect block-diagonal factorization `fromBlocks W_A 0 0 W_B` in
     `SO(k_A) × SO(k_B)` and `SU(k_A) × SU(k_B)`: closure, determinant product, trace sum,
     exact Yang–Mills energy additivity, and exact vanishing commutator `[W_A ⊕ 1, 1 ⊕ W_B] = 0`.

3. **Pillar 3 — Exact 2-Stage Metropolis / Symplectic HMC & Alternating Joint `(U, M)`
   Reversible-Jump MCMC Detailed-Balance & Stationarity (`B50` / `B54`)**:
   - Finite-state stochastic kernel composition, power closure, `SatisfiesDetailedBalance →
     IsStationary`, composition/power stationarity (`B50` 2-stage HMC & `B54` alternating `(U, M)`),
     palindromic symmetric composition `K₁ ∘ K₂ ∘ K₁` detailed balance, and convex-mixture
     (`CoreMix`) detailed balance.
   - Exact Metropolis–Hastings acceptance detailed balance, stochasticity, and stationarity
     handling both positive and zero proposal probabilities cleanly.
   - Reversible-Jump log-ratio antisymmetry, joint `(U, M)` Haar-measure creation/destruction
     roundtrip cancellation (`B54`), and the exact finite-space Creutz identity `⟨e^{-ΔH}⟩ = 1`
     for arbitrary phase-space bijections `Φ : S ≃ S`.
   - Product/fibered `(M × U)` fiber-lift kernel stochasticity, detailed balance, and exact
     alternating co-evolution stationarity for the unquenched joint measure
     `π(M, U) = exp(-S_vol M) * (Re det(B[M, U]ᴴ B[M, U] + m² I))^N_f`.

4. **Pillar 4 — Universal Fermion vs. Boson Opposite-Sign Backreaction & Unified `(U, M)`
   Induced-Action Duality (`B26` / `B29` / `B51` / `B54`)**:
   - Exact fermion/boson action-difference sign reversal, strict monotonicity in `N_f`, and
     quenched midpoint identity for `S_eff(N_f, ld) = S_vol - N_f * ld`.
   - Purely algebraic weighted Chebyshev / FKG monotone-correlation identity and strict
     inequality, variance positivity characterization `Var_p(f) > 0 ↔ non-constant on support`,
     and exact finite-difference Gibbs expectation monotonicity `β₁ < β₂ → ⟨f⟩_{β₁} < ⟨f⟩_{β₂}`,
     proving universally that `⟨ln det(Bᴴ B + m²)⟩_{boson} < ⟨ln det(Bᴴ B + m²)⟩_{quenched} <
     ⟨ln det(Bᴴ B + m²)⟩_{fermion}`.
-/

namespace WolframGauge
namespace SpectralActionAndMonodromy

open Matrix
open WolframGauge.GaussBonnetAndRefinement (IsOrthogonal isOrthogonal_one isOrthogonal_transpose
  isOrthogonal_mul)
open WolframGauge.LatticeGaugeCenter (IsUnitary isUnitary_one isUnitary_conjTranspose
  isUnitary_mul isUnitary_det_mul_conjTranspose chiralSq_gauge_conjugation chiralSq_det_pos)

/-! ## Pillar 1: Discrete Spectral-Action / Heat-Kernel Moments, Wilson–Frobenius Bounds, & Mixed Second Differences (`B25` / `B33` / `B45` / `B54`) -/

section Pillar1SpectralActionAndBounds

section SpectralActionInvariance

variable {R : Type*} [CommRing R] [StarRing R]
variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Exact unitary conjugation covariance of arbitrary matrix powers:
`(G * H * Gᴴ) ^ k = G * H ^ k * Gᴴ` for every `k : ℕ`. -/
theorem unitary_conj_pow (G H : Matrix n n R) (hG : IsUnitary G) (k : ℕ) :
    (G * H * Gᴴ) ^ k = G * H ^ k * Gᴴ := by
  induction k with
  | zero =>
    simp [hG.2]
  | succ k ih =>
    calc
      (G * H * Gᴴ) ^ (k + 1) = (G * H * Gᴴ) ^ k * (G * H * Gᴴ) := by rw [pow_succ]
      _ = (G * H ^ k * Gᴴ) * (G * H * Gᴴ) := by rw [ih]
      _ = G * H ^ k * (Gᴴ * G) * H * Gᴴ := by simp [Matrix.mul_assoc]
      _ = G * H ^ k * 1 * H * Gᴴ := by rw [hG.1]
      _ = G * (H ^ k * H) * Gᴴ := by simp [Matrix.mul_assoc]
      _ = G * H ^ (k + 1) * Gᴴ := by rw [← pow_succ]

/-- Exact trace invariance under unitary conjugation: `tr(G * H * Gᴴ) = tr(H)`. -/
theorem unitary_conj_trace (G H : Matrix n n R) (hG : IsUnitary G) :
    Matrix.trace (G * H * Gᴴ) = Matrix.trace H := by
  rw [Matrix.trace_mul_comm (G * H) Gᴴ, ← Matrix.mul_assoc, hG.1, Matrix.one_mul]

/-- Universal heat-kernel / spectral-moment gauge invariance (`B25` / `B45`):
`tr((G * H * Gᴴ) ^ k) = tr(H ^ k)` for every `k : ℕ`. -/
theorem unitary_conj_moment_invariant (G H : Matrix n n R) (hG : IsUnitary G) (k : ℕ) :
    Matrix.trace ((G * H * Gᴴ) ^ k) = Matrix.trace (H ^ k) := by
  rw [unitary_conj_pow G H hG k, unitary_conj_trace G (H ^ k) hG]

/-- Exact unitary conjugation covariance of scalar-shifted operators `H + x • 1`. -/
theorem unitary_conj_shift (G H : Matrix n n R) (hG : IsUnitary G) (x : R) :
    G * H * Gᴴ + x • (1 : Matrix n n R) = G * (H + x • (1 : Matrix n n R)) * Gᴴ := by
  rw [Matrix.mul_add, Matrix.add_mul]
  congr 1
  simp [hG.2]

/-- Exact unitary conjugation covariance of shifted-operator powers `(H + x • 1) ^ k`. -/
theorem unitary_conj_shifted_pow (G H : Matrix n n R) (hG : IsUnitary G) (x : R) (k : ℕ) :
    (G * H * Gᴴ + x • (1 : Matrix n n R)) ^ k = G * (H + x • (1 : Matrix n n R)) ^ k * Gᴴ := by
  rw [unitary_conj_shift G H hG x, unitary_conj_pow G (H + x • 1) hG k]

/-- Exact gauge invariance of shifted-operator heat-kernel moments `tr((H + x • 1) ^ k)`. -/
theorem unitary_conj_shifted_moment_invariant (G H : Matrix n n R) (hG : IsUnitary G)
    (x : R) (k : ℕ) :
    Matrix.trace ((G * H * Gᴴ + x • (1 : Matrix n n R)) ^ k) =
      Matrix.trace ((H + x • (1 : Matrix n n R)) ^ k) := by
  rw [unitary_conj_shifted_pow G H hG x k, unitary_conj_trace G _ hG]

/-- Finite discrete spectral-action polynomial `∑ k ∈ s, c k * tr(H ^ k)` approximating a
heat-kernel or cutoff spectral action `Tr f(H)` over arbitrary finite index set `s : Finset ℕ`. -/
def spectralActionPoly (s : Finset ℕ) (c : ℕ → R) (H : Matrix n n R) : R :=
  ∑ k ∈ s, c k * Matrix.trace (H ^ k)

/-- Universal gauge invariance of any finite discrete spectral-action polynomial under unitary
conjugation `H ↦ G * H * Gᴴ`. -/
theorem spectralActionPoly_gauge_invariant (s : Finset ℕ) (c : ℕ → R)
    (G H : Matrix n n R) (hG : IsUnitary G) :
    spectralActionPoly s c (G * H * Gᴴ) = spectralActionPoly s c H := by
  unfold spectralActionPoly
  apply Finset.sum_congr rfl
  intro k _
  rw [unitary_conj_moment_invariant G H hG k]

/-- Universal gauge invariance of any shifted spectral-action polynomial
`∑ k ∈ s, c k * tr((H + x • 1) ^ k)` under unitary conjugation. -/
theorem shiftedSpectralActionPoly_gauge_invariant (s : Finset ℕ) (c : ℕ → R)
    (G H : Matrix n n R) (hG : IsUnitary G) (x : R) :
    spectralActionPoly s c (G * H * Gᴴ + x • (1 : Matrix n n R)) =
      spectralActionPoly s c (H + x • (1 : Matrix n n R)) := by
  rw [unitary_conj_shift G H hG x]
  exact spectralActionPoly_gauge_invariant s c G (H + x • 1) hG

/-- Exact orthogonal conjugation covariance of arbitrary matrix powers `(Rᵀ * H * R) ^ k`. -/
theorem orthog_conj_pow {R₀ : Type*} [CommRing R₀] (Q H : Matrix n n R₀)
    (hQ : IsOrthogonal Q) (k : ℕ) :
    (Qᵀ * H * Q) ^ k = Qᵀ * H ^ k * Q := by
  induction k with
  | zero =>
    simp [hQ.1]
  | succ k ih =>
    calc
      (Qᵀ * H * Q) ^ (k + 1) = (Qᵀ * H * Q) ^ k * (Qᵀ * H * Q) := by rw [pow_succ]
      _ = (Qᵀ * H ^ k * Q) * (Qᵀ * H * Q) := by rw [ih]
      _ = Qᵀ * H ^ k * (Q * Qᵀ) * H * Q := by simp [Matrix.mul_assoc]
      _ = Qᵀ * H ^ k * 1 * H * Q := by rw [hQ.2]
      _ = Qᵀ * (H ^ k * H) * Q := by simp [Matrix.mul_assoc]
      _ = Qᵀ * H ^ (k + 1) * Q := by rw [← pow_succ]

/-- Exact trace invariance of heat-kernel moments under real/ring orthogonal conjugation. -/
theorem orthog_conj_moment_invariant {R₀ : Type*} [CommRing R₀] (Q H : Matrix n n R₀)
    (hQ : IsOrthogonal Q) (k : ℕ) :
    Matrix.trace ((Qᵀ * H * Q) ^ k) = Matrix.trace (H ^ k) := by
  rw [orthog_conj_pow Q H hQ k, Matrix.trace_mul_comm (Qᵀ * H ^ k) Q, ← Matrix.mul_assoc, hQ.2,
    Matrix.one_mul]

/-- Exact unitary conjugation covariance of the nonsingular matrix inverse:
`(G * A * Gᴴ)⁻¹ = G * A⁻¹ * Gᴴ` whenever `IsUnit A.det` and `IsUnitary G`. -/
theorem unitary_conj_inv (G A : Matrix n n R) (hG : IsUnitary G) (hA : IsUnit A.det) :
    (G * A * Gᴴ)⁻¹ = G * A⁻¹ * Gᴴ := by
  apply Matrix.inv_eq_right_inv
  calc
    (G * A * Gᴴ) * (G * A⁻¹ * Gᴴ) = G * A * (Gᴴ * G) * A⁻¹ * Gᴴ := by simp [Matrix.mul_assoc]
    _ = G * (A * A⁻¹) * Gᴴ := by rw [hG.1, Matrix.mul_one]; simp [Matrix.mul_assoc]
    _ = G * 1 * Gᴴ := by rw [Matrix.mul_nonsing_inv A hA]
    _ = 1 := by simp [hG.2]

/-- Exact trace gauge invariance of the matrix resolvent inverse `tr((G * A * Gᴴ)⁻¹) = tr(A⁻¹)`. -/
theorem unitary_conj_inv_trace_invariant (G A : Matrix n n R)
    (hG : IsUnitary G) (hA : IsUnit A.det) :
    Matrix.trace (G * A * Gᴴ)⁻¹ = Matrix.trace A⁻¹ := by
  rw [unitary_conj_inv G A hG hA, unitary_conj_trace G A⁻¹ hG]

end SpectralActionInvariance

section ChiralResolventAndCondensate

variable {Pos Neg : Type*} [Fintype Pos] [Fintype Neg] [DecidableEq Pos] [DecidableEq Neg]

/-- Exact gauge invariance of all heat-kernel moments `tr((Bᴴ B + x • 1) ^ k)` under local chiral
unitary gauge transformations `B' = G_neg * B * G_posᴴ`. -/
theorem chiralSq_moment_gauge_invariant (B : Matrix Neg Pos ℂ)
    (G_neg : Matrix Neg Neg ℂ) (G_pos : Matrix Pos Pos ℂ)
    (hGn : IsUnitary G_neg) (hGp : IsUnitary G_pos) (x : ℂ) (k : ℕ) :
    Matrix.trace (((G_neg * B * G_posᴴ)ᴴ * (G_neg * B * G_posᴴ) + x • (1 : Matrix Pos Pos ℂ)) ^ k) =
      Matrix.trace ((Bᴴ * B + x • (1 : Matrix Pos Pos ℂ)) ^ k) := by
  rw [chiralSq_gauge_conjugation B G_neg G_pos hGn hGp x]
  exact unitary_conj_moment_invariant G_pos _ hGp k

omit [DecidableEq Neg] in
/-- For any nonzero real mass `m ≠ 0`, `Bᴴ * B + m² • 1` is nonsingular (`IsUnit det`). -/
theorem chiralSq_isUnit_det (B : Matrix Neg Pos ℂ) (m : ℝ) (hm : m ≠ 0) :
    IsUnit (Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det := by
  have hpos : 0 < ((Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det).re :=
    (chiralSq_det_pos B m hm).1
  have hne : (Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det ≠ 0 := by
    intro h0
    rw [h0, Complex.zero_re] at hpos
    linarith
  exact isUnit_iff_ne_zero.mpr hne

/-- Exact chiral gauge conjugation of the chiral block resolvent `(Bᴴ * B + x • 1)⁻¹` under
local chiral unitary transformations `B' = G_neg * B * G_posᴴ`. -/
theorem chiralResolvent_gauge_conjugation (B : Matrix Neg Pos ℂ)
    (G_neg : Matrix Neg Neg ℂ) (G_pos : Matrix Pos Pos ℂ)
    (hGn : IsUnitary G_neg) (hGp : IsUnitary G_pos) (x : ℂ)
    (hdet : IsUnit (Bᴴ * B + x • (1 : Matrix Pos Pos ℂ)).det) :
    ((G_neg * B * G_posᴴ)ᴴ * (G_neg * B * G_posᴴ) + x • (1 : Matrix Pos Pos ℂ))⁻¹ =
      G_pos * (Bᴴ * B + x • (1 : Matrix Pos Pos ℂ))⁻¹ * G_posᴴ := by
  rw [chiralSq_gauge_conjugation B G_neg G_pos hGn hGp x]
  exact unitary_conj_inv G_pos _ hGp hdet

/-- Exact gauge invariance of the chiral block resolvent trace `tr((Bᴴ * B + x • 1)⁻¹)`. -/
theorem chiralResolvent_trace_gauge_invariant (B : Matrix Neg Pos ℂ)
    (G_neg : Matrix Neg Neg ℂ) (G_pos : Matrix Pos Pos ℂ)
    (hGn : IsUnitary G_neg) (hGp : IsUnitary G_pos) (x : ℂ)
    (hdet : IsUnit (Bᴴ * B + x • (1 : Matrix Pos Pos ℂ)).det) :
    Matrix.trace ((G_neg * B * G_posᴴ)ᴴ * (G_neg * B * G_posᴴ) + x • (1 : Matrix Pos Pos ℂ))⁻¹ =
      Matrix.trace (Bᴴ * B + x • (1 : Matrix Pos Pos ℂ))⁻¹ := by
  rw [chiralResolvent_gauge_conjugation B G_neg G_pos hGn hGp x hdet]
  exact unitary_conj_trace G_pos _ hGp

/-- Exact gauge invariance of the Kähler–Dirac chiral condensate
`⟨ψ̄ψ⟩ = m * tr((Bᴴ * B + m² • 1)⁻¹)` for every nonzero real mass `m ≠ 0` and every local
chiral unitary gauge transformation `B' = G_neg * B * G_posᴴ` (`B45` / `B54`). -/
theorem chiralCondensate_gauge_invariant (B : Matrix Neg Pos ℂ)
    (G_neg : Matrix Neg Neg ℂ) (G_pos : Matrix Pos Pos ℂ)
    (hGn : IsUnitary G_neg) (hGp : IsUnitary G_pos) (m : ℝ) (hm : m ≠ 0) :
    (m : ℂ) * Matrix.trace
        ((G_neg * B * G_posᴴ)ᴴ * (G_neg * B * G_posᴴ) +
          ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ))⁻¹ =
      (m : ℂ) * Matrix.trace
        (Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ))⁻¹ := by
  rw [chiralResolvent_trace_gauge_invariant B G_neg G_pos hGn hGp ((m * m : ℝ) : ℂ)
    (chiralSq_isUnit_det B m hm)]

end ChiralResolventAndCondensate

section WilsonFrobeniusBounds

variable {n : Type*} [Fintype n]

/-- Squared Frobenius norm of a real square matrix: `‖A‖_F² = tr(Aᵀ * A)`. -/
def realFrobNormSq (A : Matrix n n ℝ) : ℝ :=
  Matrix.trace (Aᵀ * A)

/-- Explicit entrywise sum-of-squares expansion of `realFrobNormSq A`. -/
theorem realFrobNormSq_eq_sum_sq (A : Matrix n n ℝ) :
    realFrobNormSq A = ∑ i, ∑ j, (A i j) ^ 2 := by
  unfold realFrobNormSq
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- Universal non-negativity of the real squared Frobenius norm: `0 ≤ ‖A‖_F²`. -/
theorem realFrobNormSq_nonneg (A : Matrix n n ℝ) : 0 ≤ realFrobNormSq A := by
  rw [realFrobNormSq_eq_sum_sq]
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg (A i j)

/-- Definiteness of the real squared Frobenius norm: `‖A‖_F² = 0 ↔ A = 0`. -/
theorem realFrobNormSq_eq_zero_iff (A : Matrix n n ℝ) :
    realFrobNormSq A = 0 ↔ A = 0 := by
  rw [realFrobNormSq_eq_sum_sq]
  constructor
  · intro h
    have hi : ∀ i ∈ (Finset.univ : Finset n), ∑ j, (A i j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun i _ =>
        Finset.sum_nonneg fun j _ => sq_nonneg (A i j)).mp h
    ext i j
    have hj : ∀ j ∈ (Finset.univ : Finset n), (A i j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (A i j)).mp (hi i (Finset.mem_univ i))
    exact sq_eq_zero_iff.mp (hj j (Finset.mem_univ j))
  · intro h
    subst h
    simp

/-- Transpose invariance of the real squared Frobenius norm: `‖Aᵀ‖_F² = ‖A‖_F²`. -/
theorem realFrobNormSq_transpose (A : Matrix n n ℝ) :
    realFrobNormSq Aᵀ = realFrobNormSq A := by
  unfold realFrobNormSq
  rw [Matrix.transpose_transpose, Matrix.trace_mul_comm]

variable [DecidableEq n]

/-- Left orthogonal invariance of the real Frobenius norm: `‖Q * A‖_F² = ‖A‖_F²`. -/
theorem realFrobNormSq_orthog_left {Q : Matrix n n ℝ} (hQ : IsOrthogonal Q) (A : Matrix n n ℝ) :
    realFrobNormSq (Q * A) = realFrobNormSq A := by
  unfold realFrobNormSq
  rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Qᵀ Q A, hQ.1, Matrix.one_mul]

/-- Right orthogonal invariance of the real Frobenius norm: `‖A * Q‖_F² = ‖A‖_F²`. -/
theorem realFrobNormSq_orthog_right {Q : Matrix n n ℝ} (hQ : IsOrthogonal Q) (A : Matrix n n ℝ) :
    realFrobNormSq (A * Q) = realFrobNormSq A := by
  unfold realFrobNormSq
  rw [Matrix.transpose_mul, Matrix.trace_mul_comm (Qᵀ * Aᵀ) (A * Q), ← Matrix.mul_assoc,
    Matrix.mul_assoc A Q Qᵀ, hQ.2, Matrix.mul_one, Matrix.trace_mul_comm]

/-- Orthogonal conjugation invariance of the real Frobenius norm: `‖Qᵀ * A * Q‖_F² = ‖A‖_F²`. -/
theorem realFrobNormSq_orthog_conj {Q : Matrix n n ℝ} (hQ : IsOrthogonal Q) (A : Matrix n n ℝ) :
    realFrobNormSq (Qᵀ * A * Q) = realFrobNormSq A := by
  rw [realFrobNormSq_orthog_right hQ, realFrobNormSq_orthog_left (isOrthogonal_transpose hQ)]

/-- Exact **Wilson–Frobenius Plaquette Identity** for real orthogonal holonomies (`B25` / `B33`):
`‖1 - W‖_F² = 2 * tr(1 - W)` whenever `Wᵀ * W = 1`. -/
theorem realFrobNormSq_one_sub_orthog {W : Matrix n n ℝ} (hW : Wᵀ * W = 1) :
    realFrobNormSq (1 - W) = 2 * Matrix.trace (1 - W) := by
  have hexp : (1 - W)ᵀ * (1 - W) = (1 - W) + (1 - Wᵀ) := by
    calc
      (1 - W)ᵀ * (1 - W) = (1 - Wᵀ) * (1 - W) := by simp [Matrix.transpose_sub]
      _ = 1 - W - Wᵀ + Wᵀ * W := by noncomm_ring
      _ = 1 - W - Wᵀ + 1 := by rw [hW]
      _ = (1 - W) + (1 - Wᵀ) := by abel
  unfold realFrobNormSq
  rw [hexp, Matrix.trace_add, Matrix.trace_sub, Matrix.trace_sub, Matrix.trace_transpose]
  ring

/-- Dual Wilson–Frobenius identity for `1 + W`: `‖1 + W‖_F² = 2 * tr(1 + W)` whenever `Wᵀ * W = 1`. -/
theorem realFrobNormSq_one_add_orthog {W : Matrix n n ℝ} (hW : Wᵀ * W = 1) :
    realFrobNormSq (1 + W) = 2 * Matrix.trace (1 + W) := by
  have hexp : (1 + W)ᵀ * (1 + W) = (1 + W) + (1 + Wᵀ) := by
    calc
      (1 + W)ᵀ * (1 + W) = (1 + Wᵀ) * (1 + W) := by simp [Matrix.transpose_add]
      _ = 1 + W + Wᵀ + Wᵀ * W := by noncomm_ring
      _ = 1 + W + Wᵀ + 1 := by rw [hW]
      _ = (1 + W) + (1 + Wᵀ) := by abel
  unfold realFrobNormSq
  rw [hexp, Matrix.trace_add, Matrix.trace_add, Matrix.trace_add, Matrix.trace_transpose]
  ring

/-- Universal non-negativity of the real orthogonal Yang–Mills plaquette energy: `0 ≤ tr(1 - W)`. -/
theorem orthog_ym_energy_nonneg {W : Matrix n n ℝ} (hW : Wᵀ * W = 1) :
    0 ≤ Matrix.trace (1 - W) := by
  have h := realFrobNormSq_nonneg (1 - W)
  rw [realFrobNormSq_one_sub_orthog hW] at h
  linarith

/-- Exact ground-state characterization of real orthogonal Yang–Mills plaquette energy:
`tr(1 - W) = 0 ↔ W = 1`. -/
theorem orthog_ym_energy_eq_zero_iff {W : Matrix n n ℝ} (hW : Wᵀ * W = 1) :
    Matrix.trace (1 - W) = 0 ↔ W = 1 := by
  constructor
  · intro h
    have hf : realFrobNormSq (1 - W) = 0 := by rw [realFrobNormSq_one_sub_orthog hW, h]; ring
    have hsub : 1 - W = 0 := (realFrobNormSq_eq_zero_iff (1 - W)).mp hf
    exact (sub_eq_zero.mp hsub).symm
  · intro h
    subst h
    simp

/-- Universal upper bound on the real orthogonal Yang–Mills plaquette energy:
`tr(1 - W) ≤ 2 * |n|`. -/
theorem orthog_ym_energy_le_two_card {W : Matrix n n ℝ} (hW : Wᵀ * W = 1) :
    Matrix.trace (1 - W) ≤ 2 * (Fintype.card n : ℝ) := by
  have hadd_nn : 0 ≤ Matrix.trace (1 + W) := by
    have h := realFrobNormSq_nonneg (1 + W)
    rw [realFrobNormSq_one_add_orthog hW] at h
    linarith
  have hsum : Matrix.trace (1 - W) + Matrix.trace (1 + W) = 2 * (Fintype.card n : ℝ) := by
    rw [Matrix.trace_sub, Matrix.trace_add, Matrix.trace_one]
    ring
  linarith

/-- Exact maximal-frustration characterization for real orthogonal holonomies:
`tr(1 - W) = 2 * |n| ↔ W = -1`. -/
theorem orthog_ym_energy_eq_two_card_iff {W : Matrix n n ℝ} (hW : Wᵀ * W = 1) :
    Matrix.trace (1 - W) = 2 * (Fintype.card n : ℝ) ↔ W = -1 := by
  have hsum : Matrix.trace (1 - W) + Matrix.trace (1 + W) = 2 * (Fintype.card n : ℝ) := by
    rw [Matrix.trace_sub, Matrix.trace_add, Matrix.trace_one]
    ring
  constructor
  · intro h
    have hadd0 : Matrix.trace (1 + W) = 0 := by linarith
    have hf : realFrobNormSq (1 + W) = 0 := by rw [realFrobNormSq_one_add_orthog hW, hadd0]; ring
    have h1W : 1 + W = 0 := (realFrobNormSq_eq_zero_iff (1 + W)).mp hf
    exact eq_neg_of_add_eq_zero_right h1W
  · intro h
    subst h
    have htr : Matrix.trace (1 + (-1 : Matrix n n ℝ)) = 0 := by simp
    linarith

/-- Squared Frobenius norm of a complex square matrix: `‖A‖_F² = Re tr(Aᴴ * A)`. -/
noncomputable def frobNormSq (A : Matrix n n ℂ) : ℝ :=
  (Matrix.trace (Aᴴ * A)).re

omit [DecidableEq n] in
/-- Explicit entrywise sum-of-squared-moduli expansion of `frobNormSq A`. -/
theorem frobNormSq_eq_sum_normSq (A : Matrix n n ℂ) :
    frobNormSq A = ∑ i, ∑ j, Complex.normSq (A i j) := by
  unfold frobNormSq
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.conjTranspose_apply,
    Complex.re_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  have hmul : star (A i j) * A i j = (Complex.normSq (A i j) : ℂ) := by
    rw [mul_comm, Complex.star_def, Complex.mul_conj]
  rw [hmul, Complex.ofReal_re]

omit [DecidableEq n] in
/-- Universal non-negativity of the complex squared Frobenius norm: `0 ≤ ‖A‖_F²`. -/
theorem frobNormSq_nonneg (A : Matrix n n ℂ) : 0 ≤ frobNormSq A := by
  rw [frobNormSq_eq_sum_normSq]
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => Complex.normSq_nonneg (A i j)

omit [DecidableEq n] in
/-- Definiteness of the complex squared Frobenius norm: `‖A‖_F² = 0 ↔ A = 0`. -/
theorem frobNormSq_eq_zero_iff (A : Matrix n n ℂ) :
    frobNormSq A = 0 ↔ A = 0 := by
  rw [frobNormSq_eq_sum_normSq]
  constructor
  · intro h
    have hi : ∀ i ∈ (Finset.univ : Finset n), ∑ j, Complex.normSq (A i j) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun i _ =>
        Finset.sum_nonneg fun j _ => Complex.normSq_nonneg (A i j)).mp h
    ext i j
    have hj : ∀ j ∈ (Finset.univ : Finset n), Complex.normSq (A i j) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun j _ =>
        Complex.normSq_nonneg (A i j)).mp (hi i (Finset.mem_univ i))
    exact Complex.normSq_eq_zero.mp (hj j (Finset.mem_univ j))
  · intro h
    subst h
    simp

omit [DecidableEq n] in
/-- Conjugate-transpose invariance of the complex squared Frobenius norm: `‖Aᴴ‖_F² = ‖A‖_F²`. -/
theorem frobNormSq_conjTranspose (A : Matrix n n ℂ) :
    frobNormSq Aᴴ = frobNormSq A := by
  unfold frobNormSq
  rw [Matrix.conjTranspose_conjTranspose, Matrix.trace_mul_comm]

/-- Left unitary invariance of the complex Frobenius norm: `‖U * A‖_F² = ‖A‖_F²`. -/
theorem frobNormSq_unitary_left {U : Matrix n n ℂ} (hU : IsUnitary U) (A : Matrix n n ℂ) :
    frobNormSq (U * A) = frobNormSq A := by
  unfold frobNormSq
  rw [Matrix.conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Uᴴ U A, hU.1, Matrix.one_mul]

/-- Right unitary invariance of the complex Frobenius norm: `‖A * U‖_F² = ‖A‖_F²`. -/
theorem frobNormSq_unitary_right {U : Matrix n n ℂ} (hU : IsUnitary U) (A : Matrix n n ℂ) :
    frobNormSq (A * U) = frobNormSq A := by
  unfold frobNormSq
  rw [Matrix.conjTranspose_mul, Matrix.trace_mul_comm (Uᴴ * Aᴴ) (A * U), ← Matrix.mul_assoc,
    Matrix.mul_assoc A U Uᴴ, hU.2, Matrix.mul_one, Matrix.trace_mul_comm]

/-- Unitary conjugation invariance of the complex Frobenius norm: `‖U * A * Uᴴ‖_F² = ‖A‖_F²`. -/
theorem frobNormSq_unitary_conj {U : Matrix n n ℂ} (hU : IsUnitary U) (A : Matrix n n ℂ) :
    frobNormSq (U * A * Uᴴ) = frobNormSq A := by
  rw [frobNormSq_unitary_right (isUnitary_conjTranspose hU), frobNormSq_unitary_left hU]

/-- Exact **Complex Wilson–Frobenius Plaquette Identity** (`B25` / `B45`):
`‖1 - W‖_F² = 2 * Re tr(1 - W)` for every complex unitary matrix `W` (`Wᴴ * W = 1`). -/
theorem frobNormSq_one_sub_unitary {W : Matrix n n ℂ} (hW : Wᴴ * W = 1) :
    frobNormSq (1 - W) = 2 * (Matrix.trace (1 - W)).re := by
  have hexp : (1 - W)ᴴ * (1 - W) = (1 - W) + (1 - Wᴴ) := by
    calc
      (1 - W)ᴴ * (1 - W) = (1 - Wᴴ) * (1 - W) := by simp [Matrix.conjTranspose_sub]
      _ = 1 - W - Wᴴ + Wᴴ * W := by noncomm_ring
      _ = 1 - W - Wᴴ + 1 := by rw [hW]
      _ = (1 - W) + (1 - Wᴴ) := by abel
  have htr_re : (Matrix.trace Wᴴ).re = (Matrix.trace W).re := by
    rw [Matrix.trace_conjTranspose, Complex.star_def, Complex.conj_re]
  unfold frobNormSq
  rw [hexp, Matrix.trace_add, Matrix.trace_sub, Matrix.trace_sub, Complex.add_re, Complex.sub_re,
    Complex.sub_re, htr_re]
  ring

/-- Dual complex Wilson–Frobenius identity for `1 + W`:
`‖1 + W‖_F² = 2 * Re tr(1 + W)` whenever `Wᴴ * W = 1`. -/
theorem frobNormSq_one_add_unitary {W : Matrix n n ℂ} (hW : Wᴴ * W = 1) :
    frobNormSq (1 + W) = 2 * (Matrix.trace (1 + W)).re := by
  have hexp : (1 + W)ᴴ * (1 + W) = (1 + W) + (1 + Wᴴ) := by
    calc
      (1 + W)ᴴ * (1 + W) = (1 + Wᴴ) * (1 + W) := by simp [Matrix.conjTranspose_add]
      _ = 1 + W + Wᴴ + Wᴴ * W := by noncomm_ring
      _ = 1 + W + Wᴴ + 1 := by rw [hW]
      _ = (1 + W) + (1 + Wᴴ) := by abel
  have htr_re : (Matrix.trace Wᴴ).re = (Matrix.trace W).re := by
    rw [Matrix.trace_conjTranspose, Complex.star_def, Complex.conj_re]
  unfold frobNormSq
  rw [hexp, Matrix.trace_add, Matrix.trace_add, Matrix.trace_add, Complex.add_re, Complex.add_re,
    Complex.add_re, htr_re]
  ring

/-- Universal non-negativity of the complex unitary Wilson plaquette energy: `0 ≤ Re tr(1 - W)`. -/
theorem unitary_ym_energy_nonneg {W : Matrix n n ℂ} (hW : Wᴴ * W = 1) :
    0 ≤ (Matrix.trace (1 - W)).re := by
  have h := frobNormSq_nonneg (1 - W)
  rw [frobNormSq_one_sub_unitary hW] at h
  linarith

/-- Exact ground-state characterization of complex unitary Wilson plaquette energy:
`Re tr(1 - W) = 0 ↔ W = 1`. -/
theorem unitary_ym_energy_eq_zero_iff {W : Matrix n n ℂ} (hW : Wᴴ * W = 1) :
    (Matrix.trace (1 - W)).re = 0 ↔ W = 1 := by
  constructor
  · intro h
    have hf : frobNormSq (1 - W) = 0 := by rw [frobNormSq_one_sub_unitary hW, h]; ring
    have hsub : 1 - W = 0 := (frobNormSq_eq_zero_iff (1 - W)).mp hf
    exact (sub_eq_zero.mp hsub).symm
  · intro h
    subst h
    simp

/-- Universal upper bound on the complex unitary Wilson plaquette energy:
`Re tr(1 - W) ≤ 2 * |n|`. -/
theorem unitary_ym_energy_le_two_card {W : Matrix n n ℂ} (hW : Wᴴ * W = 1) :
    (Matrix.trace (1 - W)).re ≤ 2 * (Fintype.card n : ℝ) := by
  have hadd_nn : 0 ≤ (Matrix.trace (1 + W)).re := by
    have h := frobNormSq_nonneg (1 + W)
    rw [frobNormSq_one_add_unitary hW] at h
    linarith
  have hsum :
      (Matrix.trace (1 - W)).re + (Matrix.trace (1 + W)).re = 2 * (Fintype.card n : ℝ) := by
    rw [Matrix.trace_sub, Matrix.trace_add, Matrix.trace_one, Complex.sub_re, Complex.add_re,
      Complex.natCast_re]
    ring
  linarith

/-- Exact maximal-frustration characterization for complex unitary holonomies:
`Re tr(1 - W) = 2 * |n| ↔ W = -1`. -/
theorem unitary_ym_energy_eq_two_card_iff {W : Matrix n n ℂ} (hW : Wᴴ * W = 1) :
    (Matrix.trace (1 - W)).re = 2 * (Fintype.card n : ℝ) ↔ W = -1 := by
  have hsum :
      (Matrix.trace (1 - W)).re + (Matrix.trace (1 + W)).re = 2 * (Fintype.card n : ℝ) := by
    rw [Matrix.trace_sub, Matrix.trace_add, Matrix.trace_one, Complex.sub_re, Complex.add_re,
      Complex.natCast_re]
    ring
  constructor
  · intro h
    have hadd0 : (Matrix.trace (1 + W)).re = 0 := by linarith
    have hf : frobNormSq (1 + W) = 0 := by rw [frobNormSq_one_add_unitary hW, hadd0]; ring
    have h1W : 1 + W = 0 := (frobNormSq_eq_zero_iff (1 + W)).mp hf
    exact eq_neg_of_add_eq_zero_right h1W
  · intro h
    subst h
    have htr : (Matrix.trace (1 + (-1 : Matrix n n ℂ))).re = 0 := by simp
    linarith

end WilsonFrobeniusBounds

section MixedSecondDifference

/-- Discrete `2 × 2` mixed second-difference operator
`Δ²_{12} f = f(1,1) - f(1,0) - f(0,1) + f(0,0)` isolating non-additive interaction / curvature
across two commuting local moves (`B25` / `B33` / `B54`). -/
def mixedDiff2 (f00 f10 f01 f11 : ℝ) : ℝ :=
  f11 - f10 - f01 + f00

/-- Exact symmetry of `mixedDiff2` under swapping the two move directions. -/
theorem mixedDiff2_swap (f00 f10 f01 f11 : ℝ) :
    mixedDiff2 f00 f01 f10 f11 = mixedDiff2 f00 f10 f01 f11 := by
  unfold mixedDiff2
  ring

/-- Exact vanishing of `mixedDiff2` on any additive observable `f(a, b) = g(a) + h(b)`. -/
theorem mixedDiff2_additive_zero {α β : Type*} (g : α → ℝ) (h : β → ℝ)
    (a₀ a₁ : α) (b₀ b₁ : β) :
    mixedDiff2 (g a₀ + h b₀) (g a₁ + h b₀) (g a₀ + h b₁) (g a₁ + h b₁) = 0 := by
  unfold mixedDiff2
  ring

/-- Exact invariance of `mixedDiff2` under arbitrary global constant shifts. -/
theorem mixedDiff2_add_const (f00 f10 f01 f11 c : ℝ) :
    mixedDiff2 (f00 + c) (f10 + c) (f01 + c) (f11 + c) = mixedDiff2 f00 f10 f01 f11 := by
  unfold mixedDiff2
  ring

/-- Exact cancellation of additive linear volume / cosmological-constant terms `κ * (T_a + T_b)`
in `mixedDiff2`. -/
theorem mixedDiff2_add_linear_volume (f00 f10 f01 f11 κ Ta0 Ta1 Tb0 Tb1 : ℝ) :
    mixedDiff2 (f00 + κ * (Ta0 + Tb0)) (f10 + κ * (Ta1 + Tb0))
      (f01 + κ * (Ta0 + Tb1)) (f11 + κ * (Ta1 + Tb1)) =
      mixedDiff2 f00 f10 f01 f11 := by
  unfold mixedDiff2
  ring

/-- Additivity of `mixedDiff2`. -/
theorem mixedDiff2_add (f00 f10 f01 f11 g00 g10 g01 g11 : ℝ) :
    mixedDiff2 (f00 + g00) (f10 + g10) (f01 + g01) (f11 + g11) =
      mixedDiff2 f00 f10 f01 f11 + mixedDiff2 g00 g10 g01 g11 := by
  unfold mixedDiff2
  ring

/-- Scalar homogeneity of `mixedDiff2`. -/
theorem mixedDiff2_smul (c f00 f10 f01 f11 : ℝ) :
    mixedDiff2 (c * f00) (c * f10) (c * f01) (c * f11) =
      c * mixedDiff2 f00 f10 f01 f11 := by
  unfold mixedDiff2
  ring

/-- Row-difference triangle inequality for `mixedDiff2`:
`|Δ² f| ≤ |f11 - f10| + |f01 - f00|`. -/
theorem mixedDiff2_abs_le_diff_row (f00 f10 f01 f11 : ℝ) :
    |mixedDiff2 f00 f10 f01 f11| ≤ |f11 - f10| + |f01 - f00| := by
  have heq : mixedDiff2 f00 f10 f01 f11 = (f11 - f10) - (f01 - f00) := by
    unfold mixedDiff2
    ring
  rw [heq]
  exact abs_sub (f11 - f10) (f01 - f00)

/-- Full 4-corner triangle inequality for `mixedDiff2`. -/
theorem mixedDiff2_abs_le_sum (f00 f10 f01 f11 : ℝ) :
    |mixedDiff2 f00 f10 f01 f11| ≤ |f11| + |f10| + |f01| + |f00| := by
  have h1 := mixedDiff2_abs_le_diff_row f00 f10 f01 f11
  have h2 := abs_sub f11 f10
  have h3 := abs_sub f01 f00
  linarith

end MixedSecondDifference

end Pillar1SpectralActionAndBounds

/-! ## Pillar 2: Universal `O(n)/SO(n)` & `U(n)/SU(n)` Wilczek–Zee Path Holonomy, Pure-Braid Monodromy Algebra, & Disjoint Two-Defect Block Factorization (`B20` / `B23` / `B25` / `B34` / `B38`) -/

section Pillar2HolonomyMonodromyAndBlocks

section PathHolonomyGroups

variable {R : Type*} [CommRing R]
variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Special orthogonal predicate `SO(n)` (`Uᵀ * U = 1 ∧ U * Uᵀ = 1 ∧ det U = 1`). -/
def IsSpecialOrthogonal (U : Matrix n n R) : Prop :=
  IsOrthogonal U ∧ U.det = 1

/-- Special unitary predicate `SU(n)` (`Uᴴ * U = 1 ∧ U * Uᴴ = 1 ∧ det U = 1`). -/
def IsSpecialUnitary [StarRing R] (U : Matrix n n R) : Prop :=
  IsUnitary U ∧ U.det = 1

/-- Path-ordered matrix product along a finite list of link holonomies. -/
def listProd : List (Matrix n n R) → Matrix n n R
  | [] => 1
  | U :: Us => U * listProd Us

/-- Concatenation law for path-ordered matrix products:
`listProd (Us ++ Vs) = listProd Us * listProd Vs`. -/
theorem listProd_append (Us Vs : List (Matrix n n R)) :
    listProd (Us ++ Vs) = listProd Us * listProd Vs := by
  induction Us with
  | nil => simp [listProd]
  | cons U Us ih => simp [listProd, ih, Matrix.mul_assoc]

/-- Closure of `O(n)` under arbitrary finite path-ordered products `listProd`. -/
theorem isOrthogonal_listProd (Us : List (Matrix n n R))
    (hUs : ∀ U ∈ Us, IsOrthogonal U) :
    IsOrthogonal (listProd Us) := by
  induction Us with
  | nil => exact isOrthogonal_one
  | cons U Us ih =>
    exact isOrthogonal_mul (hUs U (by simp)) (ih fun V hV => hUs V (by simp [hV]))

/-- Identity lies in `SO(n)`. -/
theorem isSpecialOrthogonal_one : IsSpecialOrthogonal (1 : Matrix n n R) :=
  ⟨isOrthogonal_one, Matrix.det_one⟩

/-- Closure of `SO(n)` under matrix multiplication. -/
theorem isSpecialOrthogonal_mul {U V : Matrix n n R}
    (hU : IsSpecialOrthogonal U) (hV : IsSpecialOrthogonal V) :
    IsSpecialOrthogonal (U * V) :=
  ⟨isOrthogonal_mul hU.1 hV.1, by rw [Matrix.det_mul, hU.2, hV.2, mul_one]⟩

/-- Closure of `SO(n)` under transpose (inverse). -/
theorem isSpecialOrthogonal_transpose {U : Matrix n n R}
    (hU : IsSpecialOrthogonal U) :
    IsSpecialOrthogonal Uᵀ :=
  ⟨isOrthogonal_transpose hU.1, by rw [Matrix.det_transpose, hU.2]⟩

/-- Closure of `SO(n)` under arbitrary finite path-ordered products `listProd`. -/
theorem isSpecialOrthogonal_listProd (Us : List (Matrix n n R))
    (hUs : ∀ U ∈ Us, IsSpecialOrthogonal U) :
    IsSpecialOrthogonal (listProd Us) := by
  induction Us with
  | nil => exact isSpecialOrthogonal_one
  | cons U Us ih =>
    exact isSpecialOrthogonal_mul (hUs U (by simp)) (ih fun V hV => hUs V (by simp [hV]))

/-- Closure of `U(n)` under arbitrary finite path-ordered products `listProd`. -/
theorem isUnitary_listProd [StarRing R] (Us : List (Matrix n n R))
    (hUs : ∀ U ∈ Us, IsUnitary U) :
    IsUnitary (listProd Us) := by
  induction Us with
  | nil => exact isUnitary_one
  | cons U Us ih =>
    exact isUnitary_mul (hUs U (by simp)) (ih fun V hV => hUs V (by simp [hV]))

/-- Identity lies in `SU(n)`. -/
theorem isSpecialUnitary_one [StarRing R] : IsSpecialUnitary (1 : Matrix n n R) :=
  ⟨isUnitary_one, Matrix.det_one⟩

/-- Closure of `SU(n)` under matrix multiplication. -/
theorem isSpecialUnitary_mul [StarRing R] {U V : Matrix n n R}
    (hU : IsSpecialUnitary U) (hV : IsSpecialUnitary V) :
    IsSpecialUnitary (U * V) :=
  ⟨isUnitary_mul hU.1 hV.1, by rw [Matrix.det_mul, hU.2, hV.2, mul_one]⟩

/-- Closure of `SU(n)` under conjugate-transpose (inverse). -/
theorem isSpecialUnitary_conjTranspose [StarRing R] {U : Matrix n n R}
    (hU : IsSpecialUnitary U) :
    IsSpecialUnitary Uᴴ :=
  ⟨isUnitary_conjTranspose hU.1, by rw [Matrix.det_conjTranspose, hU.2, star_one]⟩

/-- Closure of `SU(n)` under arbitrary finite path-ordered products `listProd`. -/
theorem isSpecialUnitary_listProd [StarRing R] (Us : List (Matrix n n R))
    (hUs : ∀ U ∈ Us, IsSpecialUnitary U) :
    IsSpecialUnitary (listProd Us) := by
  induction Us with
  | nil => exact isSpecialUnitary_one
  | cons U Us ih =>
    exact isSpecialUnitary_mul (hUs U (by simp)) (ih fun V hV => hUs V (by simp [hV]))

/-- Local orthogonal basis-gauge transformation along an arbitrary finite chain of links paired
with target-site frames `(U_i, R_{i+1})`: `U_i ↦ R_iᵀ * U_i * R_{i+1}`. -/
def orthogGaugeLinks (R_prev : Matrix n n R) :
    List (Matrix n n R × Matrix n n R) → List (Matrix n n R)
  | [] => []
  | (U, R_next) :: rest => (R_prevᵀ * U * R_next) :: orthogGaugeLinks R_next rest

/-- Final basis frame reached at the end of a link-frame chain starting from `R_prev`. -/
def chainEndFrame (R_prev : Matrix n n R) :
    List (Matrix n n R × Matrix n n R) → Matrix n n R
  | [] => R_prev
  | (_, R_next) :: rest => chainEndFrame R_next rest

/-- Local unitary basis-gauge transformation along an arbitrary finite chain of links paired
with target-site frames `(U_i, R_{i+1})`: `U_i ↦ R_iᴴ * U_i * R_{i+1}`. -/
def unitaryGaugeLinks [StarRing R] (R_prev : Matrix n n R) :
    List (Matrix n n R × Matrix n n R) → List (Matrix n n R)
  | [] => []
  | (U, R_next) :: rest => (R_prevᴴ * U * R_next) :: unitaryGaugeLinks R_next rest

/-- Exact telescoping endpoint covariance of an arbitrary finite orthogonal Wilczek–Zee link chain:
`listProd (orthogGaugeLinks R₀ links) = R₀ᵀ * listProd (links.map Prod.fst) * R_end` (`B20`/`B25`). -/
theorem orthog_chain_gauge_telescoping (R₀ : Matrix n n R)
    (links : List (Matrix n n R × Matrix n n R))
    (hR₀ : IsOrthogonal R₀) (hlinks : ∀ p ∈ links, IsOrthogonal p.2) :
    listProd (orthogGaugeLinks R₀ links) =
      R₀ᵀ * listProd (links.map Prod.fst) * chainEndFrame R₀ links := by
  induction links generalizing R₀ with
  | nil =>
    simp [orthogGaugeLinks, chainEndFrame, listProd, hR₀.1]
  | cons p rest ih =>
    rcases p with ⟨U, R₁⟩
    have hR₁ : IsOrthogonal R₁ := hlinks (U, R₁) (by simp)
    have hrest : ∀ q ∈ rest, IsOrthogonal q.2 := fun q hq => hlinks q (by simp [hq])
    simp only [orthogGaugeLinks, chainEndFrame, listProd, List.map_cons]
    rw [ih R₁ hR₁ hrest]
    calc
      (R₀ᵀ * U * R₁) * (R₁ᵀ * listProd (rest.map Prod.fst) * chainEndFrame R₁ rest)
          = R₀ᵀ * U * (R₁ * R₁ᵀ) * listProd (rest.map Prod.fst) * chainEndFrame R₁ rest := by
            simp [Matrix.mul_assoc]
      _ = R₀ᵀ * (U * listProd (rest.map Prod.fst)) * chainEndFrame R₁ rest := by
            rw [hR₁.2]; simp [Matrix.mul_assoc]

/-- Exact closed-loop basepoint conjugation for any finite orthogonal Wilczek–Zee loop:
if `chainEndFrame R₀ links = R₀`, then `W' = R₀ᵀ * W * R₀`. -/
theorem orthog_loop_gauge_conjugation (R₀ : Matrix n n R)
    (links : List (Matrix n n R × Matrix n n R))
    (hR₀ : IsOrthogonal R₀) (hlinks : ∀ p ∈ links, IsOrthogonal p.2)
    (hclosed : chainEndFrame R₀ links = R₀) :
    listProd (orthogGaugeLinks R₀ links) =
      R₀ᵀ * listProd (links.map Prod.fst) * R₀ := by
  rw [orthog_chain_gauge_telescoping R₀ links hR₀ hlinks, hclosed]

/-- Exact trace invariance for any finite orthogonal Wilczek–Zee closed loop. -/
theorem orthog_loop_trace_gauge_invariant (R₀ : Matrix n n R)
    (links : List (Matrix n n R × Matrix n n R))
    (hR₀ : IsOrthogonal R₀) (hlinks : ∀ p ∈ links, IsOrthogonal p.2)
    (hclosed : chainEndFrame R₀ links = R₀) :
    Matrix.trace (listProd (orthogGaugeLinks R₀ links)) =
      Matrix.trace (listProd (links.map Prod.fst)) := by
  rw [orthog_loop_gauge_conjugation R₀ links hR₀ hlinks hclosed]
  rw [Matrix.trace_mul_comm (R₀ᵀ * listProd (links.map Prod.fst)) R₀, ← Matrix.mul_assoc, hR₀.2,
    Matrix.one_mul]

/-- Exact determinant invariance for any finite orthogonal Wilczek–Zee closed loop. -/
theorem orthog_loop_det_gauge_invariant (R₀ : Matrix n n R)
    (links : List (Matrix n n R × Matrix n n R))
    (hR₀ : IsOrthogonal R₀) (hlinks : ∀ p ∈ links, IsOrthogonal p.2)
    (hclosed : chainEndFrame R₀ links = R₀) :
    (listProd (orthogGaugeLinks R₀ links)).det =
      (listProd (links.map Prod.fst)).det := by
  rw [orthog_loop_gauge_conjugation R₀ links hR₀ hlinks hclosed, Matrix.det_mul, Matrix.det_mul]
  have hdet : R₀ᵀ.det * R₀.det = 1 := by
    rw [← Matrix.det_mul, hR₀.1, Matrix.det_one]
  calc
    R₀ᵀ.det * (listProd (links.map Prod.fst)).det * R₀.det
        = (R₀ᵀ.det * R₀.det) * (listProd (links.map Prod.fst)).det := by ring
    _ = (listProd (links.map Prod.fst)).det := by rw [hdet, one_mul]

/-- Exact characteristic-polynomial (hence full eigenvalue spectrum) gauge invariance for any
finite orthogonal Wilczek–Zee closed loop (`B20` / `B23` / `B34`). -/
theorem orthog_loop_charpoly_gauge_invariant (R₀ : Matrix n n R)
    (links : List (Matrix n n R × Matrix n n R))
    (hR₀ : IsOrthogonal R₀) (hlinks : ∀ p ∈ links, IsOrthogonal p.2)
    (hclosed : chainEndFrame R₀ links = R₀) :
    (listProd (orthogGaugeLinks R₀ links)).charpoly =
      (listProd (links.map Prod.fst)).charpoly := by
  rw [orthog_loop_gauge_conjugation R₀ links hR₀ hlinks hclosed]
  rw [Matrix.charpoly_mul_comm (R₀ᵀ * listProd (links.map Prod.fst)) R₀, ← Matrix.mul_assoc,
    hR₀.2, Matrix.one_mul]

/-- Exact Yang–Mills energy `tr(1 - W)` gauge invariance for any finite orthogonal closed loop. -/
theorem orthog_loop_ym_energy_gauge_invariant (R₀ : Matrix n n R)
    (links : List (Matrix n n R × Matrix n n R))
    (hR₀ : IsOrthogonal R₀) (hlinks : ∀ p ∈ links, IsOrthogonal p.2)
    (hclosed : chainEndFrame R₀ links = R₀) :
    Matrix.trace (1 - listProd (orthogGaugeLinks R₀ links)) =
      Matrix.trace (1 - listProd (links.map Prod.fst)) := by
  simp only [Matrix.trace_sub,
    orthog_loop_trace_gauge_invariant R₀ links hR₀ hlinks hclosed]

/-- Exact telescoping endpoint covariance of an arbitrary finite unitary link chain:
`listProd (unitaryGaugeLinks R₀ links) = R₀ᴴ * listProd (links.map Prod.fst) * R_end`. -/
theorem unitary_chain_gauge_telescoping [StarRing R] (R₀ : Matrix n n R)
    (links : List (Matrix n n R × Matrix n n R))
    (hR₀ : IsUnitary R₀) (hlinks : ∀ p ∈ links, IsUnitary p.2) :
    listProd (unitaryGaugeLinks R₀ links) =
      R₀ᴴ * listProd (links.map Prod.fst) * chainEndFrame R₀ links := by
  induction links generalizing R₀ with
  | nil =>
    simp [unitaryGaugeLinks, chainEndFrame, listProd, hR₀.1]
  | cons p rest ih =>
    rcases p with ⟨U, R₁⟩
    have hR₁ : IsUnitary R₁ := hlinks (U, R₁) (by simp)
    have hrest : ∀ q ∈ rest, IsUnitary q.2 := fun q hq => hlinks q (by simp [hq])
    simp only [unitaryGaugeLinks, chainEndFrame, listProd, List.map_cons]
    rw [ih R₁ hR₁ hrest]
    calc
      (R₀ᴴ * U * R₁) * (R₁ᴴ * listProd (rest.map Prod.fst) * chainEndFrame R₁ rest)
          = R₀ᴴ * U * (R₁ * R₁ᴴ) * listProd (rest.map Prod.fst) * chainEndFrame R₁ rest := by
            simp [Matrix.mul_assoc]
      _ = R₀ᴴ * (U * listProd (rest.map Prod.fst)) * chainEndFrame R₁ rest := by
            rw [hR₁.2]; simp [Matrix.mul_assoc]

/-- Exact closed-loop basepoint conjugation for any finite unitary link chain. -/
theorem unitary_loop_gauge_conjugation [StarRing R] (R₀ : Matrix n n R)
    (links : List (Matrix n n R × Matrix n n R))
    (hR₀ : IsUnitary R₀) (hlinks : ∀ p ∈ links, IsUnitary p.2)
    (hclosed : chainEndFrame R₀ links = R₀) :
    listProd (unitaryGaugeLinks R₀ links) =
      R₀ᴴ * listProd (links.map Prod.fst) * R₀ := by
  rw [unitary_chain_gauge_telescoping R₀ links hR₀ hlinks, hclosed]

/-- Exact trace gauge invariance for any finite unitary closed loop. -/
theorem unitary_loop_trace_gauge_invariant [StarRing R] (R₀ : Matrix n n R)
    (links : List (Matrix n n R × Matrix n n R))
    (hR₀ : IsUnitary R₀) (hlinks : ∀ p ∈ links, IsUnitary p.2)
    (hclosed : chainEndFrame R₀ links = R₀) :
    Matrix.trace (listProd (unitaryGaugeLinks R₀ links)) =
      Matrix.trace (listProd (links.map Prod.fst)) := by
  rw [unitary_loop_gauge_conjugation R₀ links hR₀ hlinks hclosed]
  rw [Matrix.trace_mul_comm (R₀ᴴ * listProd (links.map Prod.fst)) R₀, ← Matrix.mul_assoc, hR₀.2,
    Matrix.one_mul]

/-- Exact determinant gauge invariance for any finite unitary closed loop. -/
theorem unitary_loop_det_gauge_invariant [StarRing R] (R₀ : Matrix n n R)
    (links : List (Matrix n n R × Matrix n n R))
    (hR₀ : IsUnitary R₀) (hlinks : ∀ p ∈ links, IsUnitary p.2)
    (hclosed : chainEndFrame R₀ links = R₀) :
    (listProd (unitaryGaugeLinks R₀ links)).det =
      (listProd (links.map Prod.fst)).det := by
  rw [unitary_loop_gauge_conjugation R₀ links hR₀ hlinks hclosed, Matrix.det_mul, Matrix.det_mul]
  have hdet : R₀ᴴ.det * R₀.det = 1 := by
    rw [← Matrix.det_mul, hR₀.1, Matrix.det_one]
  calc
    R₀ᴴ.det * (listProd (links.map Prod.fst)).det * R₀.det
        = (R₀ᴴ.det * R₀.det) * (listProd (links.map Prod.fst)).det := by ring
    _ = (listProd (links.map Prod.fst)).det := by rw [hdet, one_mul]

/-- Exact characteristic-polynomial gauge invariance for any finite unitary closed loop. -/
theorem unitary_loop_charpoly_gauge_invariant [StarRing R] (R₀ : Matrix n n R)
    (links : List (Matrix n n R × Matrix n n R))
    (hR₀ : IsUnitary R₀) (hlinks : ∀ p ∈ links, IsUnitary p.2)
    (hclosed : chainEndFrame R₀ links = R₀) :
    (listProd (unitaryGaugeLinks R₀ links)).charpoly =
      (listProd (links.map Prod.fst)).charpoly := by
  rw [unitary_loop_gauge_conjugation R₀ links hR₀ hlinks hclosed]
  rw [Matrix.charpoly_mul_comm (R₀ᴴ * listProd (links.map Prod.fst)) R₀, ← Matrix.mul_assoc,
    hR₀.2, Matrix.one_mul]

/-- Exact complex Wilson loop energy `Re tr(1 - W)` gauge invariance for any finite unitary loop. -/
theorem unitary_loop_wilson_energy_gauge_invariant (R₀ : Matrix n n ℂ)
    (links : List (Matrix n n ℂ × Matrix n n ℂ))
    (hR₀ : IsUnitary R₀) (hlinks : ∀ p ∈ links, IsUnitary p.2)
    (hclosed : chainEndFrame R₀ links = R₀) :
    (Matrix.trace (1 - listProd (unitaryGaugeLinks R₀ links))).re =
      (Matrix.trace (1 - listProd (links.map Prod.fst))).re := by
  simp only [Matrix.trace_sub,
    unitary_loop_trace_gauge_invariant R₀ links hR₀ hlinks hclosed]

end PathHolonomyGroups

section PureBraidAndLieAlgebra

variable {R : Type*} [CommRing R]
variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Matrix commutator `[A, B] = A * B - B * A`. -/
def matComm (A B : Matrix n n R) : Matrix n n R :=
  A * B - B * A

/-- Pure-braid monodromy generator `P = B² = B * B` formed by a full double exchange (`B23`/`B38`). -/
def pureBraid (B : Matrix n n R) : Matrix n n R :=
  B * B

/-- Yang–Baxter braid defect `B₁₂ B₂₃ B₁₂ - B₂₃ B₁₂ B₂₃` (`B38`). -/
def ybDefect (B₁₂ B₂₃ : Matrix n n R) : Matrix n n R :=
  B₁₂ * B₂₃ * B₁₂ - B₂₃ * B₁₂ * B₂₃

/-- Skew-symmetric Lie-algebra predicate `so(n)`: `Aᵀ = -A`. -/
def IsSkewSymm (A : Matrix n n R) : Prop :=
  Aᵀ = -A

/-- Skew-Hermitian traceless Lie-algebra predicate `su(n)`: `Aᴴ = -A ∧ tr(A) = 0`. -/
def IsSkewHermTraceless [StarRing R] (A : Matrix n n R) : Prop :=
  Aᴴ = -A ∧ Matrix.trace A = 0

/-- Skew-symmetric projection `skewPart W = (1 / 2) • (W - Wᵀ)` into `so(n)`. -/
noncomputable def skewPart (W : Matrix n n ℝ) : Matrix n n ℝ :=
  (1 / 2 : ℝ) • (W - Wᵀ)

omit [DecidableEq n] in
/-- Antisymmetry of the matrix commutator: `[A, B] = -[B, A]`. -/
theorem matComm_antisymm (A B : Matrix n n R) :
    matComm A B = -matComm B A := by
  unfold matComm
  abel

omit [DecidableEq n] in
/-- Self-commutator vanishes identically: `[A, A] = 0`. -/
theorem matComm_self (A : Matrix n n R) :
    matComm A A = 0 := by
  simp [matComm]

omit [DecidableEq n] in
/-- Every matrix commutator is strictly traceless: `tr([A, B]) = 0`. -/
theorem matComm_trace_zero (A B : Matrix n n R) :
    Matrix.trace (matComm A B) = 0 := by
  unfold matComm
  rw [Matrix.trace_sub, Matrix.trace_mul_comm A B, sub_self]

omit [DecidableEq n] in
/-- Universal Jacobi identity for matrix commutators:
`[A, [B, C]] + [B, [C, A]] + [C, [A, B]] = 0`. -/
theorem matComm_jacobi (A B C : Matrix n n R) :
    matComm A (matComm B C) + matComm B (matComm C A) + matComm C (matComm A B) = 0 := by
  unfold matComm
  noncomm_ring

/-- Exact orthogonal conjugation covariance of the matrix commutator. -/
theorem matComm_orthog_conj (Q A B : Matrix n n R) (hQ : IsOrthogonal Q) :
    matComm (Qᵀ * A * Q) (Qᵀ * B * Q) = Qᵀ * matComm A B * Q := by
  unfold matComm
  have h1 : (Qᵀ * A * Q) * (Qᵀ * B * Q) = Qᵀ * (A * B) * Q := by
    calc
      (Qᵀ * A * Q) * (Qᵀ * B * Q) = Qᵀ * A * (Q * Qᵀ) * B * Q := by simp [Matrix.mul_assoc]
      _ = Qᵀ * (A * B) * Q := by rw [hQ.2]; simp [Matrix.mul_assoc]
  have h2 : (Qᵀ * B * Q) * (Qᵀ * A * Q) = Qᵀ * (B * A) * Q := by
    calc
      (Qᵀ * B * Q) * (Qᵀ * A * Q) = Qᵀ * B * (Q * Qᵀ) * A * Q := by simp [Matrix.mul_assoc]
      _ = Qᵀ * (B * A) * Q := by rw [hQ.2]; simp [Matrix.mul_assoc]
  rw [h1, h2, Matrix.mul_sub, Matrix.sub_mul]

/-- Exact unitary conjugation covariance of the matrix commutator. -/
theorem matComm_unitary_conj [StarRing R] (G A B : Matrix n n R) (hG : IsUnitary G) :
    matComm (G * A * Gᴴ) (G * B * Gᴴ) = G * matComm A B * Gᴴ := by
  unfold matComm
  have h1 : (G * A * Gᴴ) * (G * B * Gᴴ) = G * (A * B) * Gᴴ := by
    calc
      (G * A * Gᴴ) * (G * B * Gᴴ) = G * A * (Gᴴ * G) * B * Gᴴ := by simp [Matrix.mul_assoc]
      _ = G * (A * B) * Gᴴ := by rw [hG.1]; simp [Matrix.mul_assoc]
  have h2 : (G * B * Gᴴ) * (G * A * Gᴴ) = G * (B * A) * Gᴴ := by
    calc
      (G * B * Gᴴ) * (G * A * Gᴴ) = G * B * (Gᴴ * G) * A * Gᴴ := by simp [Matrix.mul_assoc]
      _ = G * (B * A) * Gᴴ := by rw [hG.1]; simp [Matrix.mul_assoc]
  rw [h1, h2, Matrix.mul_sub, Matrix.sub_mul]

/-- Exact orthogonal conjugation covariance of pure-braid monodromy `pureBraid B = B * B`. -/
theorem pureBraid_orthog_conj (Q B : Matrix n n R) (hQ : IsOrthogonal Q) :
    pureBraid (Qᵀ * B * Q) = Qᵀ * pureBraid B * Q := by
  unfold pureBraid
  calc
    (Qᵀ * B * Q) * (Qᵀ * B * Q) = Qᵀ * B * (Q * Qᵀ) * B * Q := by simp [Matrix.mul_assoc]
    _ = Qᵀ * (B * B) * Q := by rw [hQ.2]; simp [Matrix.mul_assoc]

/-- Exact unitary conjugation covariance of pure-braid monodromy `pureBraid B = B * B`. -/
theorem pureBraid_unitary_conj [StarRing R] (G B : Matrix n n R) (hG : IsUnitary G) :
    pureBraid (G * B * Gᴴ) = G * pureBraid B * Gᴴ := by
  unfold pureBraid
  calc
    (G * B * Gᴴ) * (G * B * Gᴴ) = G * B * (Gᴴ * G) * B * Gᴴ := by simp [Matrix.mul_assoc]
    _ = G * (B * B) * Gᴴ := by rw [hG.1]; simp [Matrix.mul_assoc]

/-- Exact orthogonal conjugation covariance of the Yang–Baxter defect `B₁₂ B₂₃ B₁₂ - B₂₃ B₁₂ B₂₃`. -/
theorem ybDefect_orthog_conj (Q B₁₂ B₂₃ : Matrix n n R) (hQ : IsOrthogonal Q) :
    ybDefect (Qᵀ * B₁₂ * Q) (Qᵀ * B₂₃ * Q) = Qᵀ * ybDefect B₁₂ B₂₃ * Q := by
  unfold ybDefect
  have h1 :
      (Qᵀ * B₁₂ * Q) * (Qᵀ * B₂₃ * Q) * (Qᵀ * B₁₂ * Q) = Qᵀ * (B₁₂ * B₂₃ * B₁₂) * Q := by
    calc
      (Qᵀ * B₁₂ * Q) * (Qᵀ * B₂₃ * Q) * (Qᵀ * B₁₂ * Q)
          = Qᵀ * B₁₂ * (Q * Qᵀ) * B₂₃ * (Q * Qᵀ) * B₁₂ * Q := by simp [Matrix.mul_assoc]
      _ = Qᵀ * (B₁₂ * B₂₃ * B₁₂) * Q := by rw [hQ.2]; simp [Matrix.mul_assoc]
  have h2 :
      (Qᵀ * B₂₃ * Q) * (Qᵀ * B₁₂ * Q) * (Qᵀ * B₂₃ * Q) = Qᵀ * (B₂₃ * B₁₂ * B₂₃) * Q := by
    calc
      (Qᵀ * B₂₃ * Q) * (Qᵀ * B₁₂ * Q) * (Qᵀ * B₂₃ * Q)
          = Qᵀ * B₂₃ * (Q * Qᵀ) * B₁₂ * (Q * Qᵀ) * B₂₃ * Q := by simp [Matrix.mul_assoc]
      _ = Qᵀ * (B₂₃ * B₁₂ * B₂₃) * Q := by rw [hQ.2]; simp [Matrix.mul_assoc]
  rw [h1, h2, Matrix.mul_sub, Matrix.sub_mul]

/-- Exact unitary conjugation covariance of the Yang–Baxter defect `B₁₂ B₂₃ B₁₂ - B₂₃ B₁₂ B₂₃`. -/
theorem ybDefect_unitary_conj [StarRing R] (G B₁₂ B₂₃ : Matrix n n R) (hG : IsUnitary G) :
    ybDefect (G * B₁₂ * Gᴴ) (G * B₂₃ * Gᴴ) = G * ybDefect B₁₂ B₂₃ * Gᴴ := by
  unfold ybDefect
  have h1 :
      (G * B₁₂ * Gᴴ) * (G * B₂₃ * Gᴴ) * (G * B₁₂ * Gᴴ) = G * (B₁₂ * B₂₃ * B₁₂) * Gᴴ := by
    calc
      (G * B₁₂ * Gᴴ) * (G * B₂₃ * Gᴴ) * (G * B₁₂ * Gᴴ)
          = G * B₁₂ * (Gᴴ * G) * B₂₃ * (Gᴴ * G) * B₁₂ * Gᴴ := by simp [Matrix.mul_assoc]
      _ = G * (B₁₂ * B₂₃ * B₁₂) * Gᴴ := by rw [hG.1]; simp [Matrix.mul_assoc]
  have h2 :
      (G * B₂₃ * Gᴴ) * (G * B₁₂ * Gᴴ) * (G * B₂₃ * Gᴴ) = G * (B₂₃ * B₁₂ * B₂₃) * Gᴴ := by
    calc
      (G * B₂₃ * Gᴴ) * (G * B₁₂ * Gᴴ) * (G * B₂₃ * Gᴴ)
          = G * B₂₃ * (Gᴴ * G) * B₁₂ * (Gᴴ * G) * B₂₃ * Gᴴ := by simp [Matrix.mul_assoc]
      _ = G * (B₂₃ * B₁₂ * B₂₃) * Gᴴ := by rw [hG.1]; simp [Matrix.mul_assoc]
  rw [h1, h2, Matrix.mul_sub, Matrix.sub_mul]

omit [DecidableEq n] in
/-- If two braid generators commute (`A * B = B * A`), their pure-braid monodromies commute:
`[P_A, P_B] = 0` (proving non-zero pure-braid commutator is a strict witness of non-Abelian
braiding). -/
theorem pureBraid_comm_zero_of_comm (A B : Matrix n n R) (hcomm : A * B = B * A) :
    matComm (pureBraid A) (pureBraid B) = 0 := by
  unfold matComm pureBraid
  have h : (A * A) * (B * B) = (B * B) * (A * A) := by
    calc
      (A * A) * (B * B) = A * (A * B) * B := by simp [Matrix.mul_assoc]
      _ = A * (B * A) * B := by rw [hcomm]
      _ = (A * B) * (A * B) := by simp [Matrix.mul_assoc]
      _ = (B * A) * (B * A) := by rw [hcomm]
      _ = B * (A * B) * A := by simp [Matrix.mul_assoc]
      _ = B * (B * A) * A := by rw [hcomm]
      _ = (B * B) * (A * A) := by simp [Matrix.mul_assoc]
  rw [h, sub_self]

/-- Exact `O(n)` basis-gauge invariance of the real Frobenius pure-braid commutator norm
`‖[P₁₂, P₂₃]‖_F²` (`B23` / `B38`). -/
theorem realFrobNormSq_comm_orthog_invariant (Q P₁₂ P₂₃ : Matrix n n ℝ) (hQ : IsOrthogonal Q) :
    realFrobNormSq (matComm (Qᵀ * P₁₂ * Q) (Qᵀ * P₂₃ * Q)) =
      realFrobNormSq (matComm P₁₂ P₂₃) := by
  rw [matComm_orthog_conj Q P₁₂ P₂₃ hQ, realFrobNormSq_orthog_conj hQ]

/-- Exact `U(n)` basis-gauge invariance of the complex Frobenius pure-braid commutator norm
`‖[P₁₂, P₂₃]‖_F²` (`B23` / `B38`). -/
theorem frobNormSq_comm_unitary_invariant (G P₁₂ P₂₃ : Matrix n n ℂ) (hG : IsUnitary G) :
    frobNormSq (matComm (G * P₁₂ * Gᴴ) (G * P₂₃ * Gᴴ)) =
      frobNormSq (matComm P₁₂ P₂₃) := by
  rw [matComm_unitary_conj G P₁₂ P₂₃ hG, frobNormSq_unitary_conj hG]

omit [DecidableEq n] in
/-- Exact `so(n)` Lie-algebra closure under commutators:
if `Aᵀ = -A` and `Bᵀ = -B`, then `[A, B]ᵀ = -[A, B]`. -/
theorem isSkewSymm_comm {A B : Matrix n n R} (hA : IsSkewSymm A) (hB : IsSkewSymm B) :
    IsSkewSymm (matComm A B) := by
  unfold IsSkewSymm matComm at *
  rw [Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_mul, hA, hB]
  simp only [neg_mul, mul_neg]
  abel

omit [DecidableEq n] in
/-- Exact `su(n)` Lie-algebra closure under commutators:
if `Aᴴ = -A, tr A = 0` and `Bᴴ = -B, tr B = 0`, then `[A, B]ᴴ = -[A, B]` and `tr([A, B]) = 0`. -/
theorem isSkewHermTraceless_comm [StarRing R] {A B : Matrix n n R}
    (hA : IsSkewHermTraceless A) (hB : IsSkewHermTraceless B) :
    IsSkewHermTraceless (matComm A B) := by
  refine ⟨?_, matComm_trace_zero A B⟩
  unfold matComm
  rw [Matrix.conjTranspose_sub, Matrix.conjTranspose_mul, Matrix.conjTranspose_mul, hA.1, hB.1]
  simp only [neg_mul, mul_neg]
  abel

omit [Fintype n] [DecidableEq n] in
/-- The skew-symmetric projection `skewPart W = (1 / 2) • (W - Wᵀ)` always lies in `so(n)`. -/
theorem skewPart_isSkewSymm (W : Matrix n n ℝ) :
    IsSkewSymm (skewPart W) := by
  unfold IsSkewSymm skewPart
  rw [Matrix.transpose_smul, Matrix.transpose_sub, Matrix.transpose_transpose]
  ext i j
  simp only [Matrix.smul_apply, Matrix.sub_apply, Matrix.neg_apply, smul_eq_mul]
  ring

omit [DecidableEq n] in
/-- Exact orthogonal conjugation covariance of the `so(n)` generator projection `skewPart W`. -/
theorem skewPart_orthog_conj (Q W : Matrix n n ℝ) :
    skewPart (Qᵀ * W * Q) = Qᵀ * skewPart W * Q := by
  unfold skewPart
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
  rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_sub, Matrix.sub_mul]
  simp [Matrix.mul_assoc]

end PureBraidAndLieAlgebra

section BlockDiagonalTwoDefects

variable {R : Type*} [CommRing R]
variable {kA kB : Type*} [Fintype kA] [Fintype kB] [DecidableEq kA] [DecidableEq kB]

omit [DecidableEq kA] [DecidableEq kB] in
/-- Exact multiplication law for block-diagonal two-defect holonomies
`(A₁ ⊕ B₁) * (A₂ ⊕ B₂) = (A₁ * A₂) ⊕ (B₁ * B₂)`. -/
theorem blockDiag_mul (A₁ A₂ : Matrix kA kA R) (B₁ B₂ : Matrix kB kB R) :
    Matrix.fromBlocks A₁ 0 0 B₁ * Matrix.fromBlocks A₂ 0 0 B₂ =
      Matrix.fromBlocks (A₁ * A₂) 0 0 (B₁ * B₂) := by
  simp [Matrix.fromBlocks_multiply]

/-- Exact closure of `O(k_A) × O(k_B) ⊆ O(k_A + k_B)` under block-diagonal embedding (`B23`/`B34`). -/
theorem blockDiag_isOrthogonal {W_A : Matrix kA kA R} {W_B : Matrix kB kB R}
    (hA : IsOrthogonal W_A) (hB : IsOrthogonal W_B) :
    IsOrthogonal (Matrix.fromBlocks W_A 0 0 W_B) := by
  constructor
  · simp only [Matrix.fromBlocks_transpose, Matrix.transpose_zero]
    rw [blockDiag_mul, hA.1, hB.1, Matrix.fromBlocks_one]
  · simp only [Matrix.fromBlocks_transpose, Matrix.transpose_zero]
    rw [blockDiag_mul, hA.2, hB.2, Matrix.fromBlocks_one]

/-- Exact determinant product law for block-diagonal two-defect holonomies:
`det(W_A ⊕ W_B) = det(W_A) * det(W_B)`. -/
theorem blockDiag_det (W_A : Matrix kA kA R) (W_B : Matrix kB kB R) :
    (Matrix.fromBlocks W_A 0 0 W_B).det = W_A.det * W_B.det :=
  Matrix.det_fromBlocks_zero₂₁ W_A 0 W_B

/-- Exact closure of `SO(k_A) × SO(k_B) ⊆ SO(k_A + k_B)` under block-diagonal embedding (`B23`/`B34`). -/
theorem blockDiag_isSpecialOrthogonal {W_A : Matrix kA kA R} {W_B : Matrix kB kB R}
    (hA : IsSpecialOrthogonal W_A) (hB : IsSpecialOrthogonal W_B) :
    IsSpecialOrthogonal (Matrix.fromBlocks W_A 0 0 W_B) :=
  ⟨blockDiag_isOrthogonal hA.1 hB.1, by rw [blockDiag_det, hA.2, hB.2, mul_one]⟩

omit [DecidableEq kA] [DecidableEq kB] in
/-- Exact trace additivity for block-diagonal two-defect holonomies:
`tr(W_A ⊕ W_B) = tr(W_A) + tr(W_B)`. -/
theorem blockDiag_trace (W_A : Matrix kA kA R) (W_B : Matrix kB kB R) :
    Matrix.trace (Matrix.fromBlocks W_A 0 0 W_B) = Matrix.trace W_A + Matrix.trace W_B := by
  simp [Matrix.trace, Matrix.diag, Fintype.sum_sum_type]

/-- Exact Yang–Mills plaquette energy additivity for disjoint two-defect holonomies (`B23`/`B34`):
`E_YM(W_A ⊕ W_B) = E_YM(W_A) + E_YM(W_B)`. -/
theorem blockDiag_ym_energy_add (W_A : Matrix kA kA R) (W_B : Matrix kB kB R) :
    Matrix.trace (1 - Matrix.fromBlocks W_A 0 0 W_B) =
      Matrix.trace (1 - W_A) + Matrix.trace (1 - W_B) := by
  rw [← Matrix.fromBlocks_one, Matrix.trace_sub, Matrix.trace_sub, Matrix.trace_sub,
    blockDiag_trace, blockDiag_trace]
  ring

/-- Exact vanishing commutator of disjoint defect sector holonomies (`B23` / `B34`):
`[W_A ⊕ 1, 1 ⊕ W_B] = 0`. -/
theorem blockDiag_disjoint_comm_zero (W_A : Matrix kA kA R) (W_B : Matrix kB kB R) :
    matComm (Matrix.fromBlocks W_A 0 0 (1 : Matrix kB kB R))
      (Matrix.fromBlocks (1 : Matrix kA kA R) 0 0 W_B) = 0 := by
  unfold matComm
  rw [blockDiag_mul, blockDiag_mul, Matrix.mul_one, Matrix.one_mul, Matrix.one_mul,
    Matrix.mul_one, sub_self]

/-- Exact vanishing pure-braid commutator for disjoint two-defect holonomies:
`[(W_A ⊕ 1)², (1 ⊕ W_B)²] = 0`. -/
theorem blockDiag_disjoint_pureBraid_comm_zero (W_A : Matrix kA kA R) (W_B : Matrix kB kB R) :
    matComm (pureBraid (Matrix.fromBlocks W_A 0 0 (1 : Matrix kB kB R)))
      (pureBraid (Matrix.fromBlocks (1 : Matrix kA kA R) 0 0 W_B)) = 0 := by
  apply pureBraid_comm_zero_of_comm
  exact sub_eq_zero.mp (blockDiag_disjoint_comm_zero W_A W_B)

/-- Exact closure of `U(k_A) × U(k_B) ⊆ U(k_A + k_B)` under block-diagonal embedding. -/
theorem blockDiag_isUnitary [StarRing R] {W_A : Matrix kA kA R} {W_B : Matrix kB kB R}
    (hA : IsUnitary W_A) (hB : IsUnitary W_B) :
    IsUnitary (Matrix.fromBlocks W_A 0 0 W_B) := by
  have hct :
      (Matrix.fromBlocks W_A 0 0 W_B)ᴴ = Matrix.fromBlocks W_Aᴴ 0 0 W_Bᴴ := by
    ext i j
    cases i <;> cases j <;> simp
  constructor
  · rw [hct, blockDiag_mul, hA.1, hB.1, Matrix.fromBlocks_one]
  · rw [hct, blockDiag_mul, hA.2, hB.2, Matrix.fromBlocks_one]

/-- Exact closure of `SU(k_A) × SU(k_B) ⊆ SU(k_A + k_B)` under block-diagonal embedding. -/
theorem blockDiag_isSpecialUnitary [StarRing R] {W_A : Matrix kA kA R} {W_B : Matrix kB kB R}
    (hA : IsSpecialUnitary W_A) (hB : IsSpecialUnitary W_B) :
    IsSpecialUnitary (Matrix.fromBlocks W_A 0 0 W_B) :=
  ⟨blockDiag_isUnitary hA.1 hB.1, by rw [blockDiag_det, hA.2, hB.2, mul_one]⟩

end BlockDiagonalTwoDefects

end Pillar2HolonomyMonodromyAndBlocks

/-! ## Pillar 3: Exact 2-Stage Metropolis / Symplectic HMC & Alternating Joint `(U, M)` Reversible-Jump MCMC Detailed-Balance & Stationarity (`B50` / `B54`) -/

section Pillar3MarkovAndRJMCMC

section MarkovKernels

variable {S : Type*} [Fintype S]

/-- Row-stochastic Markov transition kernel on a finite state space `S`:
every transition probability is non-negative and each row sums to `1`. -/
def IsStochastic (K : S → S → ℝ) : Prop :=
  (∀ x y, 0 ≤ K x y) ∧ (∀ x, ∑ y, K x y = 1)

/-- Stationarity (global balance) of a measure/distribution `π` under transition kernel `K`:
`∀ y, ∑ x, π x * K x y = π y`. -/
def IsStationary (π : S → ℝ) (K : S → S → ℝ) : Prop :=
  ∀ y, ∑ x, π x * K x y = π y

/-- Detailed balance (reversibility) of `π` with respect to transition kernel `K`:
`∀ x y, π x * K x y = π y * K y x`. -/
def SatisfiesDetailedBalance (π : S → ℝ) (K : S → S → ℝ) : Prop :=
  ∀ x y, π x * K x y = π y * K y x

/-- Identity (no-op) Markov transition kernel `I(x, y) = δ_{x, y}`. -/
def kernelId [DecidableEq S] (x y : S) : ℝ :=
  if x = y then 1 else 0

/-- Sequential composition of two Markov transition kernels:
`(K₁ ∘ K₂)(x, z) = ∑ y, K₁(x, y) * K₂(y, z)`. -/
def kernelComp (K₁ K₂ : S → S → ℝ) (x z : S) : ℝ :=
  ∑ y, K₁ x y * K₂ y z

/-- `n`-step iterate of a Markov transition kernel `K`. -/
def kernelPow [DecidableEq S] (K : S → S → ℝ) : ℕ → S → S → ℝ
  | 0 => kernelId
  | n + 1 => kernelComp (kernelPow K n) K

/-- Convex mixture of two Markov transition kernels (`CoreMix`, `B39` / `B51`):
`p * K₁ + (1 - p) * K₂`. -/
def kernelConvex (p : ℝ) (K₁ K₂ : S → S → ℝ) (x y : S) : ℝ :=
  p * K₁ x y + (1 - p) * K₂ x y

/-- The identity kernel `kernelId` is row-stochastic. -/
theorem kernelId_isStochastic [DecidableEq S] : IsStochastic (kernelId (S := S)) := by
  refine ⟨?_, ?_⟩
  · intro x y
    unfold kernelId
    split_ifs <;> norm_num
  · intro x
    simp [kernelId]

/-- Every distribution `π` is stationary under `kernelId`. -/
theorem kernelId_isStationary [DecidableEq S] (π : S → ℝ) :
    IsStationary π (kernelId (S := S)) := by
  intro y
  simp [kernelId]

omit [Fintype S] in
/-- Every distribution `π` satisfies detailed balance under `kernelId`. -/
theorem kernelId_detailedBalance [DecidableEq S] (π : S → ℝ) :
    SatisfiesDetailedBalance π (kernelId (S := S)) := by
  intro x y
  unfold kernelId
  by_cases hxy : x = y
  · subst hxy; simp
  · have hyx : y ≠ x := Ne.symm hxy
    simp [hxy, hyx]

/-- Associativity of Markov kernel composition: `(K₁ ∘ K₂) ∘ K₃ = K₁ ∘ (K₂ ∘ K₃)`. -/
theorem kernelComp_assoc (K₁ K₂ K₃ : S → S → ℝ) :
    kernelComp (kernelComp K₁ K₂) K₃ = kernelComp K₁ (kernelComp K₂ K₃) := by
  funext x w
  unfold kernelComp
  simp_rw [Finset.sum_mul, Finset.mul_sum, mul_assoc]
  exact Finset.sum_comm

/-- Closure of stochastic Markov kernels under sequential composition `kernelComp`. -/
theorem kernelComp_isStochastic {K₁ K₂ : S → S → ℝ}
    (h₁ : IsStochastic K₁) (h₂ : IsStochastic K₂) :
    IsStochastic (kernelComp K₁ K₂) := by
  refine ⟨?_, ?_⟩
  · intro x z
    exact Finset.sum_nonneg fun y _ => mul_nonneg (h₁.1 x y) (h₂.1 y z)
  · intro x
    unfold kernelComp
    rw [Finset.sum_comm]
    simp_rw [← Finset.mul_sum, h₂.2, mul_one]
    exact h₁.2 x

/-- Closure of stochastic Markov kernels under arbitrary `n`-step iteration `kernelPow`. -/
theorem kernelPow_isStochastic [DecidableEq S] {K : S → S → ℝ}
    (hK : IsStochastic K) (n : ℕ) :
    IsStochastic (kernelPow K n) := by
  induction n with
  | zero => exact kernelId_isStochastic
  | succ n ih => exact kernelComp_isStochastic ih hK

/-- Universal theorem that detailed balance implies stationarity (global balance) for any
row-stochastic kernel `K`. -/
theorem detailedBalance_implies_stationary {π : S → ℝ} {K : S → S → ℝ}
    (hK : IsStochastic K) (hdb : SatisfiesDetailedBalance π K) :
    IsStationary π K := by
  intro y
  calc
    ∑ x, π x * K x y = ∑ x, π y * K y x := Finset.sum_congr rfl fun x _ => hdb x y
    _ = π y * ∑ x, K y x := (Finset.mul_sum Finset.univ (fun x => K y x) (π y)).symm
    _ = π y * 1 := by rw [hK.2 y]
    _ = π y := mul_one (π y)

/-- Closure of stationarity under sequential kernel composition (`B50` 2-stage HMC
thermalization+measurement and `B54` alternating `(U, M)` Gibbs/MH cycles). -/
theorem kernelComp_isStationary {π : S → ℝ} {K₁ K₂ : S → S → ℝ}
    (h₁ : IsStationary π K₁) (h₂ : IsStationary π K₂) :
    IsStationary π (kernelComp K₁ K₂) := by
  intro z
  unfold kernelComp
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  calc
    ∑ y, ∑ x, π x * (K₁ x y * K₂ y z)
        = ∑ y, (∑ x, π x * K₁ x y) * K₂ y z := by
          apply Finset.sum_congr rfl
          intro y _
          rw [Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro x _
          ring
    _ = ∑ y, π y * K₂ y z := by
          apply Finset.sum_congr rfl
          intro y _
          rw [h₁ y]
    _ = π z := h₂ z

/-- Closure of stationarity under arbitrary `n`-step Markov chain iteration `kernelPow`. -/
theorem kernelPow_isStationary [DecidableEq S] {π : S → ℝ} {K : S → S → ℝ}
    (hπ : IsStationary π K) (n : ℕ) :
    IsStationary π (kernelPow K n) := by
  induction n with
  | zero => exact kernelId_isStationary π
  | succ n ih => exact kernelComp_isStationary ih hπ

/-- **Palindromic Symmetric Composition Detailed Balance**:
if `K₁` and `K₂` each satisfy detailed balance with respect to `π`, then the symmetric
Strang-type sandwich `K₁ ∘ K₂ ∘ K₁` preserves exact detailed balance! -/
theorem detailedBalance_palindrome {π : S → ℝ} {K₁ K₂ : S → S → ℝ}
    (h₁ : SatisfiesDetailedBalance π K₁) (h₂ : SatisfiesDetailedBalance π K₂) :
    SatisfiesDetailedBalance π (kernelComp (kernelComp K₁ K₂) K₁) := by
  intro x z
  unfold kernelComp
  calc
    π x * ∑ w, (∑ y, K₁ x y * K₂ y w) * K₁ w z
        = ∑ w, ∑ y, (π x * K₁ x y) * K₂ y w * K₁ w z := by
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro w _
          rw [Finset.sum_mul, Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro y _
          ring
    _ = ∑ w, ∑ y, K₁ y x * (π y * K₂ y w) * K₁ w z := by
          apply Finset.sum_congr rfl
          intro w _
          apply Finset.sum_congr rfl
          intro y _
          rw [h₁ x y]
          ring
    _ = ∑ w, ∑ y, K₁ y x * K₂ w y * (π w * K₁ w z) := by
          apply Finset.sum_congr rfl
          intro w _
          apply Finset.sum_congr rfl
          intro y _
          rw [h₂ y w]
          ring
    _ = ∑ w, ∑ y, K₁ y x * K₂ w y * (π z * K₁ z w) := by
          apply Finset.sum_congr rfl
          intro w _
          apply Finset.sum_congr rfl
          intro y _
          rw [h₁ w z]
    _ = ∑ y, ∑ w, π z * (K₁ z w * K₂ w y * K₁ y x) := by
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl
          intro y _
          apply Finset.sum_congr rfl
          intro w _
          ring
    _ = π z * ∑ y, (∑ w, K₁ z w * K₂ w y) * K₁ y x := by
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro y _
          rw [Finset.sum_mul, Finset.mul_sum]

omit [Fintype S] in
/-- Convex mixtures of detailed-balance kernels preserve exact detailed balance
(`CoreMix`, `B39` / `B51`). -/
theorem detailedBalance_convex_combo (p : ℝ) {π : S → ℝ} {K₁ K₂ : S → S → ℝ}
    (h₁ : SatisfiesDetailedBalance π K₁) (h₂ : SatisfiesDetailedBalance π K₂) :
    SatisfiesDetailedBalance π (kernelConvex p K₁ K₂) := by
  intro x y
  unfold kernelConvex
  have h1 := h₁ x y
  have h2 := h₂ x y
  calc
    π x * (p * K₁ x y + (1 - p) * K₂ x y)
        = p * (π x * K₁ x y) + (1 - p) * (π x * K₂ x y) := by ring
    _ = p * (π y * K₁ y x) + (1 - p) * (π y * K₂ y x) := by rw [h1, h2]
    _ = π y * (p * K₁ y x + (1 - p) * K₂ y x) := by ring

/-- Convex mixtures (`0 ≤ p ≤ 1`) of row-stochastic Markov kernels remain row-stochastic. -/
theorem isStochastic_convex_combo {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    {K₁ K₂ : S → S → ℝ} (h₁ : IsStochastic K₁) (h₂ : IsStochastic K₂) :
    IsStochastic (kernelConvex p K₁ K₂) := by
  refine ⟨?_, ?_⟩
  · intro x y
    unfold kernelConvex
    exact add_nonneg (mul_nonneg hp0 (h₁.1 x y)) (mul_nonneg (by linarith) (h₂.1 x y))
  · intro x
    unfold kernelConvex
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, h₁.2 x, h₂.2 x]
    ring

end MarkovKernels

section MetropolisAndCreutzAndRJ

variable {S : Type*} [Fintype S]

/-- Metropolis–Hastings acceptance probability `α(x → y) = min(1, (π(y) q(y, x)) / (π(x) q(x, y)))`
(with `0` when the denominator `π(x) q(x, y) = 0`). -/
noncomputable def metropolisAccept (π : S → ℝ) (q : S → S → ℝ) (x y : S) : ℝ :=
  if π x * q x y = 0 then 0 else min 1 ((π y * q y x) / (π x * q x y))

omit [Fintype S] in
/-- Exact symmetric flux formula for Metropolis–Hastings:
`π(x) * q(x, y) * α(x → y) = min (π(x) * q(x, y)) (π(y) * q(y, x))` for non-negative `π, q`. -/
theorem metropolis_flux_eq_min (π : S → ℝ) (q : S → S → ℝ) (x y : S)
    (hπx : 0 ≤ π x) (hπy : 0 ≤ π y) (hqxy : 0 ≤ q x y) (hqyx : 0 ≤ q y x) :
    π x * (q x y * metropolisAccept π q x y) = min (π x * q x y) (π y * q y x) := by
  have ha : 0 ≤ π x * q x y := mul_nonneg hπx hqxy
  have hb : 0 ≤ π y * q y x := mul_nonneg hπy hqyx
  unfold metropolisAccept
  by_cases h0 : π x * q x y = 0
  · rw [if_pos h0, mul_zero, mul_zero, h0, min_eq_left hb]
  · rw [if_neg h0, ← mul_assoc]
    rw [mul_min_of_nonneg _ _ ha, mul_one, mul_div_cancel₀ _ h0]

omit [Fintype S] in
/-- Universal **Metropolis–Hastings Detailed Balance** (`B50` / `B54`):
handles both positive and zero proposal weights without division-by-zero edge cases. -/
theorem metropolis_accept_detailedBalance (π : S → ℝ) (q : S → S → ℝ)
    (hπ : ∀ x, 0 ≤ π x) (hq : ∀ x y, 0 ≤ q x y) (x y : S) :
    π x * (q x y * metropolisAccept π q x y) =
      π y * (q y x * metropolisAccept π q y x) := by
  rw [metropolis_flux_eq_min π q x y (hπ x) (hπ y) (hq x y) (hq y x),
    metropolis_flux_eq_min π q y x (hπ y) (hπ x) (hq y x) (hq x y), min_comm]

omit [Fintype S] in
/-- Acceptance probability bounds `0 ≤ metropolisAccept π q x y ≤ 1`. -/
theorem metropolisAccept_bounds (π : S → ℝ) (q : S → S → ℝ)
    (hπ : ∀ x, 0 ≤ π x) (hq : ∀ x y, 0 ≤ q x y) (x y : S) :
    0 ≤ metropolisAccept π q x y ∧ metropolisAccept π q x y ≤ 1 := by
  unfold metropolisAccept
  split_ifs with h0
  · exact ⟨le_refl 0, by norm_num⟩
  · refine ⟨le_min (by norm_num) (div_nonneg (mul_nonneg (hπ y) (hq y x))
      (mul_nonneg (hπ x) (hq x y))), min_le_left _ _⟩

/-- Full finite-space Metropolis–Hastings transition kernel including self-rejection probability. -/
noncomputable def metropolisKernel [DecidableEq S] (π : S → ℝ) (q : S → S → ℝ) (x y : S) : ℝ :=
  if x = y then
    1 - ∑ z ∈ Finset.univ.erase x, q x z * metropolisAccept π q x z
  else
    q x y * metropolisAccept π q x y

/-- Full Metropolis–Hastings transition kernel is row-stochastic whenever `q` is stochastic and
`π ≥ 0`. -/
theorem metropolisKernel_isStochastic [DecidableEq S] (π : S → ℝ) (q : S → S → ℝ)
    (hπ : ∀ x, 0 ≤ π x) (hq : IsStochastic q) :
    IsStochastic (metropolisKernel π q) := by
  refine ⟨?_, ?_⟩
  · intro x y
    unfold metropolisKernel
    split_ifs with hxy
    · have hle1 :
          ∑ z ∈ Finset.univ.erase x, q x z * metropolisAccept π q x z ≤
            ∑ z ∈ Finset.univ.erase x, q x z := by
        apply Finset.sum_le_sum
        intro z _
        have hα := (metropolisAccept_bounds π q hπ hq.1 x z).2
        calc
          q x z * metropolisAccept π q x z ≤ q x z * 1 :=
            mul_le_mul_of_nonneg_left hα (hq.1 x z)
          _ = q x z := mul_one _
      have hle2 : ∑ z ∈ Finset.univ.erase x, q x z ≤ ∑ z, q x z :=
        Finset.sum_le_univ_sum_of_nonneg (fun z => hq.1 x z)
      have hsum : ∑ z, q x z = 1 := hq.2 x
      linarith
    · exact mul_nonneg (hq.1 x y) (metropolisAccept_bounds π q hπ hq.1 x y).1
  · intro x
    have hsplit :=
      Finset.add_sum_erase Finset.univ (fun y => metropolisKernel π q x y) (Finset.mem_univ x)
    dsimp only at hsplit
    rw [← hsplit]
    have hdiag :
        metropolisKernel π q x x =
          1 - ∑ z ∈ Finset.univ.erase x, q x z * metropolisAccept π q x z := by
      simp [metropolisKernel]
    have hoff :
        ∑ y ∈ Finset.univ.erase x, metropolisKernel π q x y =
          ∑ z ∈ Finset.univ.erase x, q x z * metropolisAccept π q x z := by
      apply Finset.sum_congr rfl
      intro y hy
      have hne : x ≠ y := (Finset.mem_erase.mp hy).1.symm
      simp [metropolisKernel, hne]
    rw [hdiag, hoff]
    ring

/-- Full Metropolis–Hastings transition kernel satisfies exact detailed balance with respect to `π`. -/
theorem metropolisKernel_detailedBalance [DecidableEq S] (π : S → ℝ) (q : S → S → ℝ)
    (hπ : ∀ x, 0 ≤ π x) (hq : ∀ x y, 0 ≤ q x y) :
    SatisfiesDetailedBalance π (metropolisKernel π q) := by
  intro x y
  unfold metropolisKernel
  by_cases hxy : x = y
  · subst hxy; simp
  · have hyx : y ≠ x := Ne.symm hxy
    simp only [if_neg hxy, if_neg hyx]
    exact metropolis_accept_detailedBalance π q hπ hq x y

/-- Full Metropolis–Hastings transition kernel leaves `π` strictly stationary. -/
theorem metropolisKernel_isStationary [DecidableEq S] (π : S → ℝ) (q : S → S → ℝ)
    (hπ : ∀ x, 0 ≤ π x) (hq : IsStochastic q) :
    IsStationary π (metropolisKernel π q) :=
  detailedBalance_implies_stationary (metropolisKernel_isStochastic π q hπ hq)
    (metropolisKernel_detailedBalance π q hπ hq.1)

/-- Reversible-Jump MCMC log-acceptance ratio `-(S_y - S_x) + (log_q_rev - log_q_fwd)` (`B54`). -/
def rjLogRatio (S_x S_y log_q_fwd log_q_rev : ℝ) : ℝ :=
  -(S_y - S_x) + (log_q_rev - log_q_fwd)

/-- Exact antisymmetry of the Reversible-Jump log-acceptance ratio under forward/reverse pairing. -/
theorem rj_logRatio_antisymm (S_x S_y log_q_fwd log_q_rev : ℝ) :
    rjLogRatio S_x S_y log_q_fwd log_q_rev = -rjLogRatio S_y S_x log_q_rev log_q_fwd := by
  unfold rjLogRatio
  ring

/-- Joint `(U, M)` Reversible-Jump log-ratio including the Haar-measure creation/destruction
log-Jacobian `log_haar` for inserting/deleting gauge links during a `2 ↔ 3` Pachner move (`B54`). -/
def jointUMRJLogRatio (S_x S_y log_q_fwd log_q_rev log_haar : ℝ) : ℝ :=
  -(S_y - S_x) + (log_q_rev - log_q_fwd) + log_haar

/-- Exact roundtrip cancellation of the joint `(U, M)` Haar-measure creation/destruction
Reversible-Jump log-ratio (`B54`): forward (`+log_haar`) + reverse (`-log_haar`) = `0`,
and the product of forward/reverse exponential acceptance weights equals `1`. -/
theorem joint_UM_rj_roundtrip_zero (S_x S_y log_q_fwd log_q_rev log_haar : ℝ) :
    jointUMRJLogRatio S_x S_y log_q_fwd log_q_rev log_haar +
        jointUMRJLogRatio S_y S_x log_q_rev log_q_fwd (-log_haar) = 0 ∧
      Real.exp (jointUMRJLogRatio S_x S_y log_q_fwd log_q_rev log_haar) *
        Real.exp (jointUMRJLogRatio S_y S_x log_q_rev log_q_fwd (-log_haar)) = 1 := by
  have hsum :
      jointUMRJLogRatio S_x S_y log_q_fwd log_q_rev log_haar +
        jointUMRJLogRatio S_y S_x log_q_rev log_q_fwd (-log_haar) = 0 := by
    unfold jointUMRJLogRatio
    ring
  refine ⟨hsum, ?_⟩
  rw [← Real.exp_add, hsum, Real.exp_zero]

/-- **Exact Finite-Space Creutz / Jarzynski Symplectic HMC Identity (`B50`)**:
for ANY phase-space bijection (e.g. a symplectic leapfrog integrator or momentum-flip involution)
`Φ : S ≃ S` and ANY Hamiltonian `H : S → ℝ`,
`∑ z, exp(-H z) * exp(-(H (Φ z) - H z)) = ∑ z, exp(-H z)`. -/
theorem creutz_expectation_eq_one (Φ : S ≃ S) (H : S → ℝ) :
    ∑ z : S, Real.exp (-H z) * Real.exp (-(H (Φ z) - H z)) = ∑ z : S, Real.exp (-H z) := by
  have hpt : ∀ z : S, Real.exp (-H z) * Real.exp (-(H (Φ z) - H z)) = Real.exp (-H (Φ z)) := by
    intro z
    rw [← Real.exp_add]
    congr 1
    ring
  simp_rw [hpt]
  exact Equiv.sum_comp Φ (fun z => Real.exp (-H z))

/-- Normalized finite-space Creutz identity on any nonempty phase space: `⟨e^{-ΔH}⟩ = 1`. -/
theorem creutz_normalized_expectation_eq_one [Nonempty S] (Φ : S ≃ S) (H : S → ℝ) :
    (∑ z : S, Real.exp (-H z) * Real.exp (-(H (Φ z) - H z))) / (∑ z : S, Real.exp (-H z)) = 1 := by
  have hZ : 0 < ∑ z : S, Real.exp (-H z) :=
    Finset.sum_pos (fun z _ => Real.exp_pos (-H z)) Finset.univ_nonempty
  rw [creutz_expectation_eq_one Φ H, div_self hZ.ne']

end MetropolisAndCreutzAndRJ

section JointUMCoEvolution

variable {M U : Type*} [Fintype M] [Fintype U] [DecidableEq M]

/-- Fiber-lifted gauge transition kernel `K_U` on the joint product space `M × U`: updates the
gauge configuration `u → u'` at fixed triangulation `m = m'`, leaving `m` unchanged (`B54`). -/
def liftFiberKernel (K_U : M → U → U → ℝ) (x y : M × U) : ℝ :=
  if x.1 = y.1 then K_U x.1 x.2 y.2 else 0

/-- Fiber-lifted gauge kernel is row-stochastic whenever every fixed-mesh kernel `K_U m` is
row-stochastic. -/
theorem liftFiberKernel_isStochastic (K_U : M → U → U → ℝ)
    (hK : ∀ m, IsStochastic (K_U m)) :
    IsStochastic (liftFiberKernel K_U) := by
  refine ⟨?_, ?_⟩
  · rintro ⟨m, u⟩ ⟨m', u'⟩
    unfold liftFiberKernel
    split_ifs
    · exact (hK m).1 u u'
    · exact le_refl 0
  · rintro ⟨m, u⟩
    rw [Fintype.sum_prod_type]
    simp only [liftFiberKernel]
    have hinner :
        ∀ m' : M, (∑ u' : U, if m = m' then K_U m u u' else 0) = if m = m' then 1 else 0 := by
      intro m'
      split_ifs
      · exact (hK m).2 u
      · simp
    simp_rw [hinner]
    simp

omit [Fintype M] [Fintype U] in
/-- Fiber-lifted gauge kernel preserves detailed balance for the joint distribution `π(m, u)`
whenever each fixed-mesh kernel `K_U m` satisfies detailed balance for the conditional slice
`u ↦ π(m, u)`. -/
theorem liftFiberKernel_detailedBalance (π : M × U → ℝ) (K_U : M → U → U → ℝ)
    (hdb : ∀ m, SatisfiesDetailedBalance (fun u => π (m, u)) (K_U m)) :
    SatisfiesDetailedBalance π (liftFiberKernel K_U) := by
  rintro ⟨m, u⟩ ⟨m', u'⟩
  unfold liftFiberKernel
  by_cases hm : m = m'
  · subst hm
    simp only [ite_true]
    exact hdb m u u'
  · have hm' : m' ≠ m := Ne.symm hm
    simp [hm, hm']

/-- Fiber-lifted gauge kernel leaves the joint distribution `π(m, u)` strictly stationary
whenever each fixed-mesh kernel `K_U m` leaves the conditional slice `u ↦ π(m, u)` stationary. -/
theorem liftFiberKernel_isStationary (π : M × U → ℝ) (K_U : M → U → U → ℝ)
    (hstat : ∀ m, IsStationary (fun u => π (m, u)) (K_U m)) :
    IsStationary π (liftFiberKernel K_U) := by
  rintro ⟨m', u'⟩
  rw [Fintype.sum_prod_type]
  simp only [liftFiberKernel]
  have hinner :
      ∀ m : M,
        (∑ u : U, π (m, u) * (if m = m' then K_U m u u' else 0)) =
          if m = m' then π (m', u') else 0 := by
    intro m
    by_cases hm : m = m'
    · subst hm
      simp only [ite_true]
      exact hstat m u'
    · simp [hm]
  simp_rw [hinner]
  simp

/-- **Exact Alternating Joint `(U, M)` Co-Evolution Stationarity (`B54`)**:
alternating a fixed-mesh gauge HMC/Metropolis sweep `liftFiberKernel K_U` with a joint
triangulation-updating RJMCMC sweep `K_M` preserves the exact joint measure `π(M, U)`. -/
theorem joint_UM_alternating_stationary (π : M × U → ℝ)
    (K_U : M → U → U → ℝ) (K_M : (M × U) → (M × U) → ℝ)
    (hU : ∀ m, IsStationary (fun u => π (m, u)) (K_U m))
    (hM : IsStationary π K_M) :
    IsStationary π (kernelComp (liftFiberKernel K_U) K_M) :=
  kernelComp_isStationary (liftFiberKernel_isStationary π K_U hU) hM

/-- Unquenched joint `(M, U)` Boltzmann–Kähler–Dirac measure weight (`B54`):
`π(M, U) = exp(-S_vol M) * (Re det(B[M, U]ᴴ B[M, U] + m² I)) ^ N_f`. -/
noncomputable def jointUnquenchedWeight {Pos Neg : Type*}
    [Fintype Pos] [Fintype Neg] [DecidableEq Pos]
    (S_vol : M → ℝ) (B : M → U → Matrix Neg Pos ℂ) (m : ℝ) (N_f : ℕ) (cfg : M × U) : ℝ :=
  Real.exp (-S_vol cfg.1) *
    (((B cfg.1 cfg.2)ᴴ * (B cfg.1 cfg.2) + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det.re) ^ N_f

omit [Fintype M] [Fintype U] [DecidableEq M] in
/-- Strict positivity of the unquenched joint `(M, U)` Boltzmann–Kähler–Dirac weight for every
nonzero mass `m ≠ 0` and every flavor count `N_f : ℕ` (sign-problem-free joint measure). -/
theorem jointUnquenchedWeight_pos {Pos Neg : Type*}
    [Fintype Pos] [Fintype Neg] [DecidableEq Pos]
    (S_vol : M → ℝ) (B : M → U → Matrix Neg Pos ℂ) (m : ℝ) (hm : m ≠ 0) (N_f : ℕ)
    (cfg : M × U) :
    0 < jointUnquenchedWeight S_vol B m N_f cfg := by
  unfold jointUnquenchedWeight
  have hdet :
      0 < ((B cfg.1 cfg.2)ᴴ * (B cfg.1 cfg.2) +
        ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det.re :=
    (chiralSq_det_pos (B cfg.1 cfg.2) m hm).1
  exact mul_pos (Real.exp_pos _) (pow_pos hdet N_f)

/-- End-to-end stationarity of alternating `(U, M)` co-evolution for the exact unquenched
Kähler–Dirac joint measure `jointUnquenchedWeight` (`B54`). -/
theorem joint_UM_unquenched_measure_stationary {Pos Neg : Type*}
    [Fintype Pos] [Fintype Neg] [DecidableEq Pos] [DecidableEq U]
    (S_vol : M → ℝ) (B : M → U → Matrix Neg Pos ℂ) (m : ℝ) (hm : m ≠ 0) (N_f : ℕ)
    (q_U : M → U → U → ℝ) (q_M : (M × U) → (M × U) → ℝ)
    (hqU : ∀ mesh, IsStochastic (q_U mesh)) (hqM : IsStochastic q_M) :
    IsStationary (jointUnquenchedWeight S_vol B m N_f)
      (kernelComp
        (liftFiberKernel (fun mesh =>
          metropolisKernel (fun u => jointUnquenchedWeight S_vol B m N_f (mesh, u)) (q_U mesh)))
        (metropolisKernel (jointUnquenchedWeight S_vol B m N_f) q_M)) := by
  have hπ_nn : ∀ cfg : M × U, 0 ≤ jointUnquenchedWeight S_vol B m N_f cfg :=
    fun cfg => (jointUnquenchedWeight_pos S_vol B m hm N_f cfg).le
  apply joint_UM_alternating_stationary
  · intro mesh
    exact metropolisKernel_isStationary
      (fun u => jointUnquenchedWeight S_vol B m N_f (mesh, u)) (q_U mesh)
      (fun u => hπ_nn (mesh, u)) (hqU mesh)
  · exact metropolisKernel_isStationary (jointUnquenchedWeight S_vol B m N_f) q_M hπ_nn hqM

end JointUMCoEvolution

end Pillar3MarkovAndRJMCMC

/-! ## Pillar 4: Universal Fermion vs. Boson Opposite-Sign Backreaction & Unified `(U, M)` Induced-Action Duality (`B26` / `B29` / `B51` / `B54`) -/

section Pillar4FermionBosonBackreaction

section UnifiedActionAlgebra

/-- Unified effective action `S_eff(N_f, ld) = S_vol - N_f * ld` coupling bare gravitational/volume
action `S_vol` to `N_f` flavors of determinant log-weight `ld = ln det(Bᴴ B + m² I)`
(`N_f > 0` fermions, `N_f = 0` quenched pure gravity, `N_f < 0` bosons) (`B26`/`B29`/`B51`/`B54`). -/
def unifiedEffAction (S_vol N_f ld : ℝ) : ℝ :=
  S_vol - N_f * ld

/-- Exact action-difference decomposition `ΔS_eff = ΔS_vol - N_f * Δld`. -/
theorem unifiedEffAction_delta (S_vol S_vol' N_f ld ld' : ℝ) :
    unifiedEffAction S_vol' N_f ld' - unifiedEffAction S_vol N_f ld =
      (S_vol' - S_vol) - N_f * (ld' - ld) := by
  unfold unifiedEffAction
  ring

/-- **Exact Fermion vs. Boson Opposite-Sign Backreaction Duality (`B26` / `B29` / `B51`)**:
the matter-induced action shift `ΔS_eff(N_f) - ΔS_vol` reverses sign identically under
`N_f ↦ -N_f`. -/
theorem unifiedEffAction_fermion_boson_duality (S_vol S_vol' N_f ld ld' : ℝ) :
    (unifiedEffAction S_vol' (-N_f) ld' - unifiedEffAction S_vol (-N_f) ld) - (S_vol' - S_vol) =
      -((unifiedEffAction S_vol' N_f ld' - unifiedEffAction S_vol N_f ld) - (S_vol' - S_vol)) := by
  unfold unifiedEffAction
  ring

/-- Strict anti-monotonicity of `ΔS_eff` in `N_f` whenever `Δld > 0`:
increasing `N_f` strictly lowers the action cost of transitions with larger `ln det(Bᴴ B + m²)`. -/
theorem unifiedEffAction_delta_strictAnti_Nf (S_vol S_vol' N₁ N₂ ld ld' : ℝ)
    (hld : ld < ld') (hN : N₁ < N₂) :
    unifiedEffAction S_vol' N₂ ld' - unifiedEffAction S_vol N₂ ld <
      unifiedEffAction S_vol' N₁ ld' - unifiedEffAction S_vol N₁ ld := by
  rw [unifiedEffAction_delta, unifiedEffAction_delta]
  nlinarith

/-- Quenched pure gravity (`N_f = 0`) is the exact arithmetic midpoint between fermionic (`+N_f`)
and bosonic (`-N_f`) effective actions. -/
theorem unifiedEffAction_quenched_midpoint (S_vol N_f ld : ℝ) :
    (unifiedEffAction S_vol N_f ld + unifiedEffAction S_vol (-N_f) ld) / 2 =
      unifiedEffAction S_vol 0 ld := by
  unfold unifiedEffAction
  ring

end UnifiedActionAlgebra

section ChebyshevAndGibbsBackreaction

variable {S : Type*} [Fintype S]

/-- **Exact Weighted Chebyshev Double-Sum Identity**:
`∑ i, ∑ j, p i * p j * (f i - f j) * (g i - g j) = 2 * ((∑ i, p i) * (∑ i, p i * f i * g i) - (∑ i, p i * f i) * (∑ j, p j * g j))`. -/
theorem weighted_chebyshev_identity (p f g : S → ℝ) :
    ∑ i, ∑ j, p i * p j * (f i - f j) * (g i - g j) =
      2 * ((∑ i, p i) * (∑ i, p i * f i * g i) - (∑ i, p i * f i) * (∑ j, p j * g j)) := by
  have hexp :
      ∀ i j : S,
        p i * p j * (f i - f j) * (g i - g j) =
          (p i * f i * g i) * p j - (p i * f i) * (p j * g j) -
            (p i * g i) * (p j * f j) + p i * (p j * f j * g j) := by
    intro i j
    ring
  simp_rw [hexp]
  have hinner :
      ∀ i : S,
        ∑ j, ((p i * f i * g i) * p j - (p i * f i) * (p j * g j) -
            (p i * g i) * (p j * f j) + p i * (p j * f j * g j)) =
          (p i * f i * g i) * (∑ j, p j) - (p i * f i) * (∑ j, p j * g j) -
            (p i * g i) * (∑ j, p j * f j) + p i * (∑ j, p j * f j * g j) := by
    intro i
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
      ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
  simp_rw [hinner]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
    ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_mul]
  ring

/-- **Weighted Chebyshev / FKG Monotone-Correlation Inequality**:
for any non-negative weights `p` and comonotone observables `f, g`,
`(∑ p_i f_i) (∑ p_j g_j) ≤ (∑ p_i) (∑ p_i f_i g_i)`. -/
theorem weighted_chebyshev_le (p f g : S → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hmono : ∀ i j, 0 ≤ (f i - f j) * (g i - g j)) :
    (∑ i, p i * f i) * (∑ j, p j * g j) ≤ (∑ i, p i) * (∑ i, p i * f i * g i) := by
  have hnn : 0 ≤ ∑ i, ∑ j, p i * p j * (f i - f j) * (g i - g j) := by
    apply Finset.sum_nonneg
    intro i _
    apply Finset.sum_nonneg
    intro j _
    have hmul : p i * p j * (f i - f j) * (g i - g j) =
        (p i * p j) * ((f i - f j) * (g i - g j)) := by ring
    rw [hmul]
    exact mul_nonneg (mul_nonneg (hp i) (hp j)) (hmono i j)
  rw [weighted_chebyshev_identity] at hnn
  linarith

/-- **Strict Weighted Chebyshev / FKG Monotone-Correlation Inequality**:
if in addition there exists a positively-weighted pair `(i₀, j₀)` with
`(f i₀ - f j₀) * (g i₀ - g j₀) > 0`, the correlation inequality is STRICT. -/
theorem weighted_chebyshev_lt (p f g : S → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hmono : ∀ i j, 0 ≤ (f i - f j) * (g i - g j))
    (hstrict : ∃ i₀ j₀, 0 < p i₀ ∧ 0 < p j₀ ∧ 0 < (f i₀ - f j₀) * (g i₀ - g j₀)) :
    (∑ i, p i * f i) * (∑ j, p j * g j) < (∑ i, p i) * (∑ i, p i * f i * g i) := by
  rcases hstrict with ⟨i₀, j₀, hpi₀, hpj₀, hfg₀⟩
  have hterm_nn : ∀ i j, 0 ≤ p i * p j * (f i - f j) * (g i - g j) := by
    intro i j
    have hmul : p i * p j * (f i - f j) * (g i - g j) =
        (p i * p j) * ((f i - f j) * (g i - g j)) := by ring
    rw [hmul]
    exact mul_nonneg (mul_nonneg (hp i) (hp j)) (hmono i j)
  have hsingle_pos : 0 < p i₀ * p j₀ * (f i₀ - f j₀) * (g i₀ - g j₀) := by
    have hmul : p i₀ * p j₀ * (f i₀ - f j₀) * (g i₀ - g j₀) =
        (p i₀ * p j₀) * ((f i₀ - f j₀) * (g i₀ - g j₀)) := by ring
    rw [hmul]
    exact mul_pos (mul_pos hpi₀ hpj₀) hfg₀
  have hinner_le :
      p i₀ * p j₀ * (f i₀ - f j₀) * (g i₀ - g j₀) ≤
        ∑ j, p i₀ * p j * (f i₀ - f j) * (g i₀ - g j) :=
    Finset.single_le_sum (f := fun j => p i₀ * p j * (f i₀ - f j) * (g i₀ - g j))
      (fun j _ => hterm_nn i₀ j) (Finset.mem_univ j₀)
  have houter_le :
      (∑ j, p i₀ * p j * (f i₀ - f j) * (g i₀ - g j)) ≤
        ∑ i, ∑ j, p i * p j * (f i - f j) * (g i - g j) :=
    Finset.single_le_sum (f := fun i => ∑ j, p i * p j * (f i - f j) * (g i - g j))
      (fun i _ => Finset.sum_nonneg fun j _ => hterm_nn i j) (Finset.mem_univ i₀)
  have hpos : 0 < ∑ i, ∑ j, p i * p j * (f i - f j) * (g i - g j) :=
    lt_of_lt_of_le hsingle_pos (le_trans hinner_le houter_le)
  rw [weighted_chebyshev_identity] at hpos
  linarith

/-- For any `δ ≥ 0`, `f` and `exp(δ * f)` are pointwise comonotone. -/
theorem exp_mul_comonotone (δ : ℝ) (hδ : 0 ≤ δ) (a b : ℝ) :
    0 ≤ (a - b) * (Real.exp (δ * a) - Real.exp (δ * b)) := by
  rcases le_total a b with hab | hba
  · have h1 : a - b ≤ 0 := by linarith
    have h2 : Real.exp (δ * a) ≤ Real.exp (δ * b) :=
      Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hab hδ)
    nlinarith
  · have h1 : 0 ≤ a - b := by linarith
    have h2 : Real.exp (δ * b) ≤ Real.exp (δ * a) :=
      Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hba hδ)
    nlinarith

/-- For any `δ > 0` and distinct values `a ≠ b`, `(a - b) * (exp(δ * a) - exp(δ * b)) > 0`. -/
theorem exp_mul_strict_comonotone (δ : ℝ) (hδ : 0 < δ) {a b : ℝ} (hne : a ≠ b) :
    0 < (a - b) * (Real.exp (δ * a) - Real.exp (δ * b)) := by
  rcases lt_or_gt_of_ne hne with hab | hba
  · have h1 : a - b < 0 := by linarith
    have h2 : Real.exp (δ * a) < Real.exp (δ * b) :=
      Real.exp_strictMono (mul_lt_mul_of_pos_left hab hδ)
    nlinarith
  · have h1 : 0 < a - b := by linarith
    have h2 : Real.exp (δ * b) < Real.exp (δ * a) :=
      Real.exp_strictMono (mul_lt_mul_of_pos_left hba hδ)
    nlinarith

/-- Exponentially tilted Gibbs weight `w(z) * exp(β * f(z))` (for `β = N_f`, `f = ln det(Bᴴ B + m²)`
and base quenched measure `w(z) = exp(-S_vol z)`). -/
noncomputable def gibbsWeight (w f : S → ℝ) (β : ℝ) (z : S) : ℝ :=
  w z * Real.exp (β * f z)

/-- Gibbs partition function `Z(β) = ∑ z, w(z) * exp(β * f(z))`. -/
noncomputable def gibbsPartition (w f : S → ℝ) (β : ℝ) : ℝ :=
  ∑ z, gibbsWeight w f β z

/-- Gibbs expectation value `⟨f⟩_β = (∑ z, w(z) * exp(β * f(z)) * f(z)) / Z(β)`. -/
noncomputable def gibbsExpect (w f : S → ℝ) (β : ℝ) : ℝ :=
  (∑ z, gibbsWeight w f β z * f z) / gibbsPartition w f β

/-- Variance of observable `f` under a normalized finite probability distribution `p` (`∑ p = 1`). -/
def gibbsVar (p f : S → ℝ) : ℝ :=
  ∑ i, p i * (f i - ∑ j, p j * f j) ^ 2

/-- Universal non-negativity of finite-distribution variance `Var_p(f) ≥ 0`. -/
theorem gibbsVar_nonneg (p f : S → ℝ) (hp : ∀ i, 0 ≤ p i) :
    0 ≤ gibbsVar p f :=
  Finset.sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)

/-- Exact double-sum identity for normalized finite-distribution variance (`∑ p = 1`):
`2 * Var_p(f) = ∑ i, ∑ j, p i * p j * (f i - f j)²`. -/
theorem two_mul_gibbsVar_eq_double_sum (p f : S → ℝ) (hsum : ∑ i, p i = 1) :
    2 * gibbsVar p f = ∑ i, ∑ j, p i * p j * (f i - f j) ^ 2 := by
  have hcheb := weighted_chebyshev_identity p f f
  have hsq :
      ∑ i, ∑ j, p i * p j * (f i - f j) ^ 2 =
        2 * ((∑ i, p i * f i ^ 2) - (∑ i, p i * f i) ^ 2) := by
    have hpt : ∀ i j : S,
        p i * p j * (f i - f j) ^ 2 = p i * p j * (f i - f j) * (f i - f j) := by
      intro i j; ring
    simp_rw [hpt, hcheb, hsum, one_mul]
    have hf2 : ∑ i, p i * f i * f i = ∑ i, p i * f i ^ 2 :=
      Finset.sum_congr rfl fun i _ => by ring
    rw [hf2]
    ring
  have hvar :
      gibbsVar p f = (∑ i, p i * f i ^ 2) - (∑ i, p i * f i) ^ 2 := by
    unfold gibbsVar
    set μ : ℝ := ∑ j, p j * f j
    have hpt : ∀ i : S, p i * (f i - μ) ^ 2 = p i * f i ^ 2 - 2 * μ * (p i * f i) + μ ^ 2 * p i := by
      intro i; ring
    simp_rw [hpt]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hsum]
    dsimp [μ]
    ring
  rw [hsq, hvar]

/-- Exact characterization of strictly positive variance on a finite probability space (`∑ p = 1`):
`Var_p(f) > 0 ↔ ∃ i j, 0 < p i ∧ 0 < p j ∧ f i ≠ f j`. -/
theorem gibbsVar_pos_iff_nonconst (p f : S → ℝ) (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i, p i = 1) :
    0 < gibbsVar p f ↔ ∃ i j, 0 < p i ∧ 0 < p j ∧ f i ≠ f j := by
  constructor
  · intro hpos
    by_contra hconst
    push Not at hconst
    have hzero : ∑ i, ∑ j, p i * p j * (f i - f j) ^ 2 = 0 := by
      apply Finset.sum_eq_zero
      intro i _
      apply Finset.sum_eq_zero
      intro j _
      by_cases hpi : p i = 0
      · simp [hpi]
      · by_cases hpj : p j = 0
        · simp [hpj]
        · have hpi_pos : 0 < p i := lt_of_le_of_ne (hp i) (Ne.symm hpi)
          have hpj_pos : 0 < p j := lt_of_le_of_ne (hp j) (Ne.symm hpj)
          have heq : f i = f j := hconst i j hpi_pos hpj_pos
          simp [heq]
    have h2 := two_mul_gibbsVar_eq_double_sum p f hsum
    linarith
  · rintro ⟨i₀, j₀, hpi₀, hpj₀, hne⟩
    have hterm_nn : ∀ i j, 0 ≤ p i * p j * (f i - f j) ^ 2 :=
      fun i j => mul_nonneg (mul_nonneg (hp i) (hp j)) (sq_nonneg _)
    have hsingle : 0 < p i₀ * p j₀ * (f i₀ - f j₀) ^ 2 :=
      mul_pos (mul_pos hpi₀ hpj₀) (sq_pos_of_ne_zero (sub_ne_zero.mpr hne))
    have hinner := Finset.single_le_sum (f := fun j => p i₀ * p j * (f i₀ - f j) ^ 2)
      (fun j _ => hterm_nn i₀ j) (Finset.mem_univ j₀)
    have houter := Finset.single_le_sum (f := fun i => ∑ j, p i * p j * (f i - f j) ^ 2)
      (fun i _ => Finset.sum_nonneg fun j _ => hterm_nn i j) (Finset.mem_univ i₀)
    have h2 := two_mul_gibbsVar_eq_double_sum p f hsum
    linarith

/-- Strict positivity of the Gibbs partition function `Z(β) > 0` whenever base weights `w ≥ 0`
have at least one strictly positive state. -/
theorem gibbsPartition_pos (w f : S → ℝ) (β : ℝ)
    (hw : ∀ z, 0 ≤ w z) (hsupp : ∃ z₀, 0 < w z₀) :
    0 < gibbsPartition w f β := by
  rcases hsupp with ⟨z₀, hz₀⟩
  have hsingle : 0 < gibbsWeight w f β z₀ := mul_pos hz₀ (Real.exp_pos _)
  have hle : gibbsWeight w f β z₀ ≤ gibbsPartition w f β :=
    Finset.single_le_sum (f := gibbsWeight w f β)
      (fun z _ => mul_nonneg (hw z) (Real.exp_pos _).le) (Finset.mem_univ z₀)
  exact lt_of_lt_of_le hsingle hle

/-- **Universal Finite-Difference Gibbs Monotonicity (`B26` / `B29` / `B51` / `B54`)**:
for any non-negative base measure `w` with non-empty support and any real observable `f`,
`β₁ ≤ β₂ → ⟨f⟩_{β₁} ≤ ⟨f⟩_{β₂}`. -/
theorem gibbsExpect_mono (w f : S → ℝ) (β₁ β₂ : ℝ)
    (hw : ∀ z, 0 ≤ w z) (hsupp : ∃ z₀, 0 < w z₀) (hβ : β₁ ≤ β₂) :
    gibbsExpect w f β₁ ≤ gibbsExpect w f β₂ := by
  have hZ1 : 0 < gibbsPartition w f β₁ := gibbsPartition_pos w f β₁ hw hsupp
  have hZ2 : 0 < gibbsPartition w f β₂ := gibbsPartition_pos w f β₂ hw hsupp
  let p : S → ℝ := gibbsWeight w f β₁
  let δ : ℝ := β₂ - β₁
  have hδ : 0 ≤ δ := by linarith
  have hp : ∀ z, 0 ≤ p z := fun z => mul_nonneg (hw z) (Real.exp_pos _).le
  have hshift : ∀ z, gibbsWeight w f β₂ z = p z * Real.exp (δ * f z) := by
    intro z
    dsimp only [p]
    unfold gibbsWeight
    rw [mul_assoc, ← Real.exp_add]
    congr 2
    dsimp [δ]
    ring
  have hZ2_eq : gibbsPartition w f β₂ = ∑ z, p z * Real.exp (δ * f z) := by
    unfold gibbsPartition
    exact Finset.sum_congr rfl fun z _ => hshift z
  have hnum2_eq :
      ∑ z, gibbsWeight w f β₂ z * f z = ∑ z, p z * f z * Real.exp (δ * f z) := by
    apply Finset.sum_congr rfl
    intro z _
    rw [hshift z]
    ring
  have hcheb := weighted_chebyshev_le p f (fun z => Real.exp (δ * f z)) hp
    (fun i j => exp_mul_comonotone δ hδ (f i) (f j))
  unfold gibbsExpect
  rw [div_le_div_iff₀ hZ1 hZ2, hZ2_eq, hnum2_eq]
  simpa [p, gibbsPartition, mul_comm] using hcheb

/-- **Strict Finite-Difference Gibbs Monotonicity (`B26` / `B29` / `B51` / `B54`)**:
whenever `f` is non-constant on the support of `w`, `β₁ < β₂ → ⟨f⟩_{β₁} < ⟨f⟩_{β₂}`. -/
theorem gibbsExpect_strictMono (w f : S → ℝ) (β₁ β₂ : ℝ)
    (hw : ∀ z, 0 ≤ w z) (hnonconst : ∃ i₀ j₀, 0 < w i₀ ∧ 0 < w j₀ ∧ f i₀ ≠ f j₀)
    (hβ : β₁ < β₂) :
    gibbsExpect w f β₁ < gibbsExpect w f β₂ := by
  rcases hnonconst with ⟨i₀, j₀, hwi₀, hwj₀, hne⟩
  have hsupp : ∃ z₀, 0 < w z₀ := ⟨i₀, hwi₀⟩
  have hZ1 : 0 < gibbsPartition w f β₁ := gibbsPartition_pos w f β₁ hw hsupp
  have hZ2 : 0 < gibbsPartition w f β₂ := gibbsPartition_pos w f β₂ hw hsupp
  let p : S → ℝ := gibbsWeight w f β₁
  let δ : ℝ := β₂ - β₁
  have hδ : 0 < δ := by linarith
  have hp : ∀ z, 0 ≤ p z := fun z => mul_nonneg (hw z) (Real.exp_pos _).le
  have hshift : ∀ z, gibbsWeight w f β₂ z = p z * Real.exp (δ * f z) := by
    intro z
    dsimp only [p]
    unfold gibbsWeight
    rw [mul_assoc, ← Real.exp_add]
    congr 2
    dsimp [δ]
    ring
  have hZ2_eq : gibbsPartition w f β₂ = ∑ z, p z * Real.exp (δ * f z) := by
    unfold gibbsPartition
    exact Finset.sum_congr rfl fun z _ => hshift z
  have hnum2_eq :
      ∑ z, gibbsWeight w f β₂ z * f z = ∑ z, p z * f z * Real.exp (δ * f z) := by
    apply Finset.sum_congr rfl
    intro z _
    rw [hshift z]
    ring
  have hstrict :
      ∃ i j, 0 < p i ∧ 0 < p j ∧ 0 < (f i - f j) * (Real.exp (δ * f i) - Real.exp (δ * f j)) :=
    ⟨i₀, j₀, mul_pos hwi₀ (Real.exp_pos _), mul_pos hwj₀ (Real.exp_pos _),
      exp_mul_strict_comonotone δ hδ hne⟩
  have hcheb := weighted_chebyshev_lt p f (fun z => Real.exp (δ * f z)) hp
    (fun i j => exp_mul_comonotone δ hδ.le (f i) (f j)) hstrict
  unfold gibbsExpect
  rw [div_lt_div_iff₀ hZ1 hZ2, hZ2_eq, hnum2_eq]
  simpa [p, gibbsPartition, mul_comm] using hcheb

/-- Variance-driven finite-difference Gibbs strict monotonicity:
if the normalized Gibbs distribution at `β₁` has strictly positive variance `Var_{p_{β₁}}(f) > 0`,
then for every `β₂ > β₁`, `⟨f⟩_{β₁} < ⟨f⟩_{β₂}`. -/
theorem gibbsExpect_strictMono_of_var_pos (w f : S → ℝ) (β₁ β₂ : ℝ)
    (hw : ∀ z, 0 ≤ w z) (hsupp : ∃ z₀, 0 < w z₀) (hβ : β₁ < β₂)
    (hvar : 0 < gibbsVar (fun z => gibbsWeight w f β₁ z / gibbsPartition w f β₁) f) :
    gibbsExpect w f β₁ < gibbsExpect w f β₂ := by
  have hZ1 : 0 < gibbsPartition w f β₁ := gibbsPartition_pos w f β₁ hw hsupp
  let p : S → ℝ := fun z => gibbsWeight w f β₁ z / gibbsPartition w f β₁
  have hp_nn : ∀ z, 0 ≤ p z :=
    fun z => div_nonneg (mul_nonneg (hw z) (Real.exp_pos _).le) hZ1.le
  have hp_sum : ∑ z, p z = 1 := by
    dsimp [p]
    rw [← Finset.sum_div]
    exact div_self hZ1.ne'
  rcases (gibbsVar_pos_iff_nonconst p f hp_nn hp_sum).mp hvar with ⟨i₀, j₀, hpi₀, hpj₀, hne⟩
  have hwi₀ : 0 < w i₀ := by
    have hmul : 0 < w i₀ * Real.exp (β₁ * f i₀) :=
      (div_pos_iff_of_pos_right hZ1).mp hpi₀
    exact (mul_pos_iff_of_pos_right (Real.exp_pos _)).mp hmul
  have hwj₀ : 0 < w j₀ := by
    have hmul : 0 < w j₀ * Real.exp (β₁ * f j₀) :=
      (div_pos_iff_of_pos_right hZ1).mp hpj₀
    exact (mul_pos_iff_of_pos_right (Real.exp_pos _)).mp hmul
  exact gibbsExpect_strictMono w f β₁ β₂ hw ⟨i₀, j₀, hwi₀, hwj₀, hne⟩ hβ

/-- **Universal Fermion Backreaction Theorem (`B26` / `B51` / `B54`)**:
turning on `N_f > 0` unquenched fermionic flavors (`w_ferm(z) = w(z) * exp(N_f * ld z)`)
strictly INCREASES `⟨ln det(Bᴴ B + m²)⟩` relative to quenched pure gravity (`N_f = 0`) whenever
`ld` is non-constant on the configuration space. -/
theorem fermion_backreaction_increases_logdet (w ld : S → ℝ) (N_f : ℝ)
    (hw : ∀ z, 0 ≤ w z) (hnonconst : ∃ i₀ j₀, 0 < w i₀ ∧ 0 < w j₀ ∧ ld i₀ ≠ ld j₀)
    (hNf : 0 < N_f) :
    gibbsExpect w ld 0 < gibbsExpect w ld N_f :=
  gibbsExpect_strictMono w ld 0 N_f hw hnonconst hNf

/-- **Universal Boson Backreaction Theorem (`B26` / `B29` / `B51`)**:
turning on `N_f > 0` unquenched bosonic flavors (`w_bos(z) = w(z) * exp(-N_f * ld z)`)
strictly DECREASES `⟨ln det(Bᴴ B + m²)⟩` relative to quenched pure gravity (`N_f = 0`) whenever
`ld` is non-constant on the configuration space. -/
theorem boson_backreaction_decreases_logdet (w ld : S → ℝ) (N_f : ℝ)
    (hw : ∀ z, 0 ≤ w z) (hnonconst : ∃ i₀ j₀, 0 < w i₀ ∧ 0 < w j₀ ∧ ld i₀ ≠ ld j₀)
    (hNf : 0 < N_f) :
    gibbsExpect w ld (-N_f) < gibbsExpect w ld 0 :=
  gibbsExpect_strictMono w ld (-N_f) 0 hw hnonconst (by linarith)

/-- **Universal Fermion vs. Quenched vs. Boson Strict Ordering (`B26` / `B29` / `B51` / `B54`)**:
for any `N_f > 0` and non-constant `ld = ln det(Bᴴ B + m²)`,
`⟨ld⟩_{boson(-N_f)} < ⟨ld⟩_{quenched(0)} < ⟨ld⟩_{fermion(+N_f)}`. -/
theorem fermion_vs_boson_strict_ordering (w ld : S → ℝ) (N_f : ℝ)
    (hw : ∀ z, 0 ≤ w z) (hnonconst : ∃ i₀ j₀, 0 < w i₀ ∧ 0 < w j₀ ∧ ld i₀ ≠ ld j₀)
    (hNf : 0 < N_f) :
    gibbsExpect w ld (-N_f) < gibbsExpect w ld 0 ∧
      gibbsExpect w ld 0 < gibbsExpect w ld N_f :=
  ⟨boson_backreaction_decreases_logdet w ld N_f hw hnonconst hNf,
    fermion_backreaction_increases_logdet w ld N_f hw hnonconst hNf⟩

end ChebyshevAndGibbsBackreaction

end Pillar4FermionBosonBackreaction

end SpectralActionAndMonodromy
end WolframGauge
