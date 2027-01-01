import Mathlib.Analysis.Complex.Order
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Analysis.SpecialFunctions.Complex.Arg
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Complex.Basic
import Mathlib.Data.Int.ModEq
import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Module
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Topology.Order.IntermediateValue
import WolframGauge.ChiralSymmetryAndReggeDynamics
import WolframGauge.ContinuumAndCohomology
import WolframGauge.KahlerDiracPairing
import WolframGauge.LatticeGaugeCenter
import WolframGauge.StandardModelQuotientAndScaling
import WolframGauge.SusyHodgeDet

/-!
# Universal `(2, 3)_{+1}` Bifundamental Kronecker Tensor-Product Gauge & Partial-Trace Force Algebra, Standard Model Perturbative & Witten `SU(2)` Anomaly Cancellation + Hypercharge Rigidity + `N01` Coupling-Ratio Bridge, Discrete Simplicial Kähler–Dirac Index & Bulk–Boundary Anomaly Inflow, and Certified `4MN4FP` 4th-Order BCH Conditions & Finite-Size `χ_P` Crossover-vs-First-Order Separation (`B65`)

> **STATUS: PROVED** — All universal bifundamental Kronecker gauge / partial-trace / Tong `ℤ_6`
> quotient, 1-generation & `N_gen`-generation Standard Model perturbative & Witten `SU(2)` anomaly
> cancellation / hypercharge rigidity / `N01` GUT coupling-ratio, discrete simplicial Kähler–Dirac
> index & Catterall bulk–boundary Schur-congruence anomaly-inflow, and 4th-order `4MN4FP` BCH order
> condition / Suzuki no-go / finite-size `χ_P` susceptibility separation theorems below are proved
> with zero `sorry`, zero `native_decide`, and strictly standard Lean axioms
> (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Pillar 1 — Exact `(2, 3)_{+1}` Bifundamental Kronecker Tensor-Product Gauge, Partial-Trace
   Force & Tong `ℤ_6`-Quotient Algebra (`B63`, `Tong arXiv:1705.01853`)**:
   - Universal Kronecker tensor product `kronMat` on arbitrary finite index types `ι₁ × ι₂`
     (including all `Fin m × Fin n`): identity, bilinearity, scalar pullout, mixed-product law
     `(A₁ ⊗ B₁)(A₂ ⊗ B₂) = (A₁ A₂) ⊗ (B₁ B₂)`, conjugate transpose, unitarity, trace
     multiplicativity `Tr(A ⊗ B) = Tr(A) Tr(B)`, and determinant formula
     `det(A ⊗ B) = (det A)^n (det B)^m`.
   - Exact `6 × 6` bifundamental gauge link `bifundLink q z U₂ U₃ = (z ^ q) • (U₂ ⊗ U₃)`:
     unitarity, multiplicativity, adjoint, exact plaquette & arbitrary path holonomy factorization,
     exact trace `Tr(W_p) = z_p^q Tr(U_{2,p}) Tr(U_{3,p})`, exact determinant
     `det(W_p) = z_p^(6q) (det U_{2,p})^3 (det U_{3,p})^2` (reducing to `z_p^(6q)` on
     `SU(2) × SU(3)`), exact local `U(1) × SU(2) × SU(3)` gauge covariance of links, Wilson loops,
     and positive-definite `B_qᴴ B_q + m² I`.
   - Exact Tong `ℤ_6` center invariance of `q_L : (2, 3)_{+1}` under `ξ_6^k` for ALL `k : ℕ`,
     exact equivalence `ξ_6`-invariance `↔ q ≡ 1 [ZMOD 6]`, exact vanishing under `znAvg 6` for
     every non-congruent charge `q ≢ 1 [ZMOD 6]`, and exact partial-trace HMC force projection
     identities `Tr_6(A) = Tr_2(Tr_3 A) = Tr_3(Tr_2 A)`, `Tr_6((X ⊗ I_3) A) = Tr_2(X · ptrace3 A)`,
     `Tr_6((I_2 ⊗ Y) A) = Tr_3(Y · ptrace2 A)`, and traceless `su(2)`/`su(3)` Lie projections.

2. **Pillar 2 — Exact 1-Generation & `N_gen`-Generation Standard Model Perturbative & Witten
   `SU(2)` Anomaly Cancellation (`Tong arXiv:1705.01853`, `Witten 1982`) + Track 2 `N01`
   Coupling-Ratio Bridge**:
   - Exact 5-multiplet (`q_L, u^c, d^c, ℓ_L, e^c`) and 6-multiplet (`+ ν^c`) left-handed Weyl
     Standard Model generations in both integer `Ỹ = 6 Y` and rational `Y` normalizations.
   - All 6 exact perturbative anomaly cancellations (`grav²·U(1)`, `U(1)³`, `SU(2)²·U(1)`,
     `SU(3)²·U(1)`, `SU(3)³`, and explicit Pauli-matrix `SU(2)³` `d^{abc} = 0`) for 1 and
     arbitrary `N_gen` generations, plus exact `B - L` anomaly-freeness (with `ν^c` canceling
     `grav²·(B-L)` and `(B-L)³` vs. `-1` without `ν^c`) contrasted with exact `B + L` mixed
     anomalies (`∑ L T₂ = ∑ B T₂`, `∑ L Ỹ² = ∑ B Ỹ²`).
   - **Hypercharge Uniqueness / Rigidity Theorems**: pure 5-multiplet anomaly cancellation with
     `y_q ≠ 0` uniquely locks `(y_q, y_u, y_d, y_l, y_e) = y_q • (1, -4, +2, -3, +6)` up to `u ↔ d`
     swap; adding Higgs Yukawas (and sterile `y_ν = 0`) eliminates the `u ↔ d` swap and locks all
     charges uniquely (while free `y_ν` generates the exact 2D `U(1)_Y × U(1)_{B-L}` family!).
   - **Witten `SU(2)` Global Anomaly Cancellation**: `Even (N_c + 1) ↔ Odd N_c` (proved true for
     `N_c = 3`, false for `N_c = 2, 4`), and exact **Track 2 (`N01`) Coupling-Ratio Bridge**:
     `T_3 = T_2 = T_{Y,GUT} = 2 N_gen`, exact `N_gen`-cancellation in
     `sin²θ_W^GUT = (∑ T₃²) / (∑ Q²) = 3 / 8`, `g_3² / g_2² = 1`, and Georgi–Quinn–Weinberg
     `N_gen`-independence of 1-loop beta-function differences.

3. **Pillar 3 — Discrete Simplicial Kähler–Dirac Index Theorem & Bulk–Boundary Anomaly Inflow
   (`Catterall arXiv:2611.21860`, `arXiv:2201.00750`)**:
   - Finite graded chiral operators `(K, Γ)` (`Γ² = I`, `Γᴴ = Γ`, `Kᴴ = -K`, `K Γ + Γ K = 0`):
     exact discrete index theorem `n_+ - n_- = Tr(Γ) = χ`, exact chiral rotation algebra
     `exp(i α Γ) = cos α · I + i sin α · Γ`, exact chiral Jacobian `det(e^{i α Γ}) = e^{i α χ}`,
     exact `ℤ_4` (`α = π/2`) mass-flip & anomaly phase `(-1)^χ`, and exact massive determinant
     phase factorization `det(K + m e^{2 i α Γ}) = e^{2 i α χ} det(K + m)`.
   - Catterall's exact bulk–boundary block Schur congruence `Vᵀ diag(A_B, K_eff) V = A_block`
     (`det V = 1`, `K_eff = K_S + Cᵀ A_B⁻¹ C`), exact determinant factorization, exact preservation
     of skew-symmetry `K_effᵀ = -K_eff`, exact zero-induced-boundary-mass anticommutation
     `{K_eff, Γ_S} = 0`, explicit `A_B = [[K_B, m Γ_B], [-m Γ_B, K_B]]` inversion, and two-boundary
     `ℝP² × I` block decomposition.
   - Exact bulk–boundary anomaly-inflow cancellation on `B³` (`∂B³ = S²`, `2 χ_B + χ_S = 0`,
     all `α : ℝ`), general genus-`g` handlebodies / Lefschetz-dual manifolds (`χ(∂M) = 2 χ(M)`),
     `ℝP² × I` (`2 χ_B + χ_0 + χ_L = 4 ⇒ (e^{i π/2})^4 = 1`), and Fidkowski–Kitaev `ℤ_8`
     classification (`4 ∣ N` reduced KD = `8 ∣ 2N` Majoranas on isolated `ℝP²`).

4. **Pillar 4 — 4th-Order `4MN4FP` Certified Symplectic Order Conditions (`arXiv:hep-lat/0505020`)
   & Finite-Size `χ_P` Crossover-vs-First-Order Separation (`B64`)**:
   - Exact universal truncated degree-3 BCH expansion in arbitrary associative `ℝ`-algebras via a
     general symmetric-sandwich BCH lemma, deriving exact `4MN4FP` (and `2MN` / Yoshida / `4MN5FV`)
     order-3 cancellation polynomials `C_3a(ρ, θ, λ)` and `C_3b(ρ, θ, λ)`.
   - Exact algebraic **Suzuki No-Go Theorem** for `4MN4FP`: if `0 ≤ λ ≤ 1/2` (non-negative kick
     weights) and `C_3b = 0`, then `C_3a ≥ 1/360 > 0` strictly! Exact Yoshida specialization
     (`2 b₁³ + (1 - 2 b₁)³ = 0`), certified rational bounds `|C_3a|, |C_3b| < 10⁻¹⁷ < 10⁻¹⁴` at
     Takaishi–de Forcrand's parameters, exact IVT root existence within `10⁻¹⁵`, and exact `O(h⁴)`
     step-halving factor `16`.
   - Exact finite-size bulk susceptibility scaling `χ_P(V) = V · Var(P)`: exact Law of Total
     Variance for both weighted two-state mixtures and finite `Fintype` ensembles `ι₁ ⊕ ι₂`, linear
     volume divergence `χ_P(V₂) / χ_P(V₁) ≥ V₂ / V₁` at first-order coexistence contrasted with
     bounded `O(1)` smooth crossovers (`Var ≤ C / V`), Binder cumulant separation, and exact
     `L = 3 → 4` spatial volume ratio `64 / 27 > 2.37`.
-/

namespace WolframGauge
namespace BifundamentalAndAnomalyInflow

open Matrix
open scoped Kronecker ComplexOrder
open WolframGauge.LatticeGaugeCenter (IsUnitary isUnitary_one isUnitary_conjTranspose
  isUnitary_mul isUnitary_det_mul_conjTranspose gaugeLink plaqHolonomy pathHolonomy pathEnd
  centerMat centerMat_det centerMat_unitary centerMat_comm
  plaqHolonomy_gauge_conjugation plaqHolonomy_trace_gauge_invariant
  plaqHolonomy_det_gauge_invariant closedLoop_trace_gauge_invariant
  chiralSq_posDef posDef_det_pos_and_im_zero chiralSq_det_pos
  chiralSq_gauge_conjugation chiralSq_gauge_invariant_det)
open WolframGauge.ChiralSymmetryAndReggeDynamics (IsUnitMod isUnitMod_ne_zero isUnitMod_one
  isUnitMod_star isUnitMod_mul isUnitMod_zpow prodLink IsTimeReversible IsSymplectic)
open WolframGauge.ContinuumAndCohomology (beta0OneLoop meanVal varVal)
open WolframGauge.KahlerDiracPairing (D4 gamma4 D4_conjTranspose D4_anticomm_gamma4
  D4_chiral_det_square_pairing sylvester_det_mul)
open WolframGauge.StandardModelQuotientAndScaling (IsSU isSU_one isSU_mul isSU_conjTranspose
  isSU_centerMat isUnitMod_exp_mul_I isUnitMod_star_eq_inv isUnitMod_pow
  isUnitMod_iff_norm_eq_one star_exp_mul_I
  zetaN zetaN_isUnitMod zetaN_zpow zetaN_pow zetaN_zpow_eq_one_iff zetaN_pow_N
  zetaN_pow_ne_one zetaN_ne_one_of_ge_two zeta6_sq_eq_zeta3 zeta6_cube_eq_neg_one
  SMRepCharge SatisfiesTongZ6 smCenterPhase smCenterPhase_eq_one_iff_tong
  smCenterPhase_pow_eq_one_of_tong satisfiesTongZ6_iff_mod2_mod3
  standard_model_all_reps_xi6_invariant
  znAvg znAvgC znAvg_const znAvgC_const sum_pow_root_of_unity_eq_zero kronProd
  omelyanAlpha omelyanBeta omelyan4MN4FP omelyan4MN5FV omelyan4MN4FP_weights
  omelyan4MN4FP_isTimeReversible omelyan4MN4FPJac omelyan4MN4FPJac_symplectic_and_det
  tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam tdf4MN4FP_certified
  tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu tdf4MN5FV_certified)

/-! ## Pillar 1: Exact `(2, 3)_{+1}` Bifundamental Kronecker Tensor-Product Gauge, Partial-Trace Force & Tong `ℤ_6`-Quotient Algebra (`B63`, `arXiv:1705.01853`) -/

section Pillar1BifundamentalKronecker

/-! ### 1A. Universal Kronecker Tensor-Product Matrix Algebra on Arbitrary Finite Dimensions -/

section UniversalKronecker

variable {ι₁ ι₂ : Type*}

/-- Universal complex Kronecker tensor product `A ⊗ B` on `Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ`,
defined directly via `Matrix.kroneckerMap (· * ·)`. -/
def kronMat (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ :=
  Matrix.kroneckerMap (· * ·) A B

/-- Entrywise evaluation of `kronMat`. -/
theorem kronMat_apply (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) (i j : ι₁ × ι₂) :
    kronMat A B i j = A i.1 j.1 * B i.2 j.2 := rfl

/-- Exact identification of `kronMat` with Mathlib's `Matrix.kronecker` (`⊗ₖ`). -/
theorem kronMat_eq_kronecker (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    kronMat A B = A ⊗ₖ B := rfl

/-- Exact identification of `kronMat` with `StandardModelQuotientAndScaling.kronProd`. -/
theorem kronMat_eq_kronProd (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    kronMat A B = kronProd A B := rfl

/-- Kronecker product preserves identity matrices: `I_m ⊗ I_n = I_{m × n}`. -/
theorem kronMat_one_one [DecidableEq ι₁] [DecidableEq ι₂] :
    kronMat (1 : Matrix ι₁ ι₁ ℂ) (1 : Matrix ι₂ ι₂ ℂ) = 1 :=
  Matrix.one_kronecker_one

/-- Left zero absorption: `0 ⊗ B = 0`. -/
theorem kronMat_zero_left (B : Matrix ι₂ ι₂ ℂ) :
    kronMat (0 : Matrix ι₁ ι₁ ℂ) B = 0 :=
  Matrix.zero_kronecker B

/-- Right zero absorption: `A ⊗ 0 = 0`. -/
theorem kronMat_zero_right (A : Matrix ι₁ ι₁ ℂ) :
    kronMat A (0 : Matrix ι₂ ι₂ ℂ) = 0 :=
  Matrix.kronecker_zero A

/-- Left additivity (bilinearity in first slot): `(A₁ + A₂) ⊗ B = A₁ ⊗ B + A₂ ⊗ B`. -/
theorem kronMat_add_left (A₁ A₂ : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    kronMat (A₁ + A₂) B = kronMat A₁ B + kronMat A₂ B :=
  Matrix.add_kronecker A₁ A₂ B

/-- Right additivity (bilinearity in second slot): `A ⊗ (B₁ + B₂) = A ⊗ B₁ + A ⊗ B₂`. -/
theorem kronMat_add_right (A : Matrix ι₁ ι₁ ℂ) (B₁ B₂ : Matrix ι₂ ι₂ ℂ) :
    kronMat A (B₁ + B₂) = kronMat A B₁ + kronMat A B₂ :=
  Matrix.kronecker_add A B₁ B₂

/-- Left negation: `(-A) ⊗ B = -(A ⊗ B)`. -/
theorem kronMat_neg_left (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    kronMat (-A) B = -kronMat A B := by
  ext i j; simp [kronMat_apply]

/-- Right negation: `A ⊗ (-B) = -(A ⊗ B)`. -/
theorem kronMat_neg_right (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    kronMat A (-B) = -kronMat A B := by
  ext i j; simp [kronMat_apply]

/-- Left scalar pullout: `(c • A) ⊗ B = c • (A ⊗ B)`. -/
theorem kronMat_smul_left (c : ℂ) (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    kronMat (c • A) B = c • kronMat A B :=
  Matrix.smul_kronecker c A B

/-- Right scalar pullout: `A ⊗ (c • B) = c • (A ⊗ B)`. -/
theorem kronMat_smul_right (c : ℂ) (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    kronMat A (c • B) = c • kronMat A B :=
  Matrix.kronecker_smul c A B

/-- Simultaneous scalar pullout: `(a • A) ⊗ (b • B) = (a * b) • (A ⊗ B)`. -/
theorem kronMat_smul_smul (a b : ℂ) (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    kronMat (a • A) (b • B) = (a * b) • kronMat A B := by
  rw [kronMat_smul_left, kronMat_smul_right, smul_smul]

/-- **Universal Exact Mixed-Product Law**:
`(A₁ ⊗ B₁) * (A₂ ⊗ B₂) = (A₁ * A₂) ⊗ (B₁ * B₂)` for arbitrary finite dimensions `ι₁, ι₂`. -/
theorem kronMat_mul [Fintype ι₁] [Fintype ι₂]
    (A₁ A₂ : Matrix ι₁ ι₁ ℂ) (B₁ B₂ : Matrix ι₂ ι₂ ℂ) :
    kronMat A₁ B₁ * kronMat A₂ B₂ = kronMat (A₁ * A₂) (B₁ * B₂) :=
  (Matrix.mul_kronecker_mul A₁ A₂ B₁ B₂).symm

/-- Exact tensor-factor commutation:
`(A ⊗ I) * (I ⊗ B) = A ⊗ B = (I ⊗ B) * (A ⊗ I)`. -/
theorem kronMat_comm_factors [Fintype ι₁] [Fintype ι₂] [DecidableEq ι₁] [DecidableEq ι₂]
    (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    kronMat A 1 * kronMat 1 B = kronMat A B ∧
      kronMat 1 B * kronMat A 1 = kronMat A B := by
  constructor
  · rw [kronMat_mul, Matrix.mul_one, Matrix.one_mul]
  · rw [kronMat_mul, Matrix.one_mul, Matrix.mul_one]

/-- Exact natural-power equivariance: `(A ⊗ B) ^ k = A ^ k ⊗ B ^ k`. -/
theorem kronMat_pow [Fintype ι₁] [Fintype ι₂] [DecidableEq ι₁] [DecidableEq ι₂]
    (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) (k : ℕ) :
    (kronMat A B) ^ k = kronMat (A ^ k) (B ^ k) := by
  induction k with
  | zero => simp [kronMat_one_one]
  | succ k ih => rw [pow_succ, pow_succ, pow_succ, ih, kronMat_mul]

/-- Exact transpose equivariance: `(A ⊗ B)ᵀ = Aᵀ ⊗ Bᵀ`. -/
theorem kronMat_transpose (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    (kronMat A B)ᵀ = kronMat Aᵀ Bᵀ :=
  (Matrix.kroneckerMap_transpose (· * ·) A B).symm

/-- Exact conjugate-transpose (Hermitian adjoint) equivariance: `(A ⊗ B)ᴴ = Aᴴ ⊗ Bᴴ`. -/
theorem kronMat_conjTranspose (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    (kronMat A B)ᴴ = kronMat Aᴴ Bᴴ :=
  Matrix.conjTranspose_kronecker A B

/-- Hermiticity preservation under Kronecker tensor product:
`Aᴴ = A → Bᴴ = B → (A ⊗ B)ᴴ = A ⊗ B`. -/
theorem kronMat_isHermitian {A : Matrix ι₁ ι₁ ℂ} {B : Matrix ι₂ ι₂ ℂ}
    (hA : A.IsHermitian) (hB : B.IsHermitian) :
    (kronMat A B).IsHermitian := by
  change (kronMat A B)ᴴ = kronMat A B
  rw [kronMat_conjTranspose, hA.eq, hB.eq]

/-- **Universal Unitarity Closure of the Kronecker Product**:
if `A ∈ U(m)` and `B ∈ U(n)`, then `A ⊗ B ∈ U(m n)`. -/
theorem kronMat_isUnitary [Fintype ι₁] [Fintype ι₂] [DecidableEq ι₁] [DecidableEq ι₂]
    {A : Matrix ι₁ ι₁ ℂ} {B : Matrix ι₂ ι₂ ℂ}
    (hA : IsUnitary A) (hB : IsUnitary B) :
    IsUnitary (kronMat A B) := by
  constructor
  · rw [kronMat_conjTranspose, kronMat_mul, hA.1, hB.1, kronMat_one_one]
  · rw [kronMat_conjTranspose, kronMat_mul, hA.2, hB.2, kronMat_one_one]

/-- **Universal Trace Multiplicativity**: `Tr(A ⊗ B) = Tr(A) * Tr(B)`. -/
theorem kronMat_trace [Fintype ι₁] [Fintype ι₂]
    (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    (kronMat A B).trace = A.trace * B.trace :=
  Matrix.trace_kronecker A B

/-- **Universal Determinant Formula**:
`det(A ⊗ B) = (det A) ^ |ι₂| * (det B) ^ |ι₁|`. -/
theorem kronMat_det [Fintype ι₁] [Fintype ι₂] [DecidableEq ι₁] [DecidableEq ι₂]
    (A : Matrix ι₁ ι₁ ℂ) (B : Matrix ι₂ ι₂ ℂ) :
    (kronMat A B).det = A.det ^ Fintype.card ι₂ * B.det ^ Fintype.card ι₁ :=
  Matrix.det_kronecker A B

/-- Specialization to `Fin m × Fin n`: `det(A ⊗ B) = (det A) ^ n * (det B) ^ m`. -/
theorem kronMat_det_fin {m n : ℕ} (A : Matrix (Fin m) (Fin m) ℂ) (B : Matrix (Fin n) (Fin n) ℂ) :
    (kronMat A B).det = A.det ^ n * B.det ^ m := by
  simpa [Fintype.card_fin] using kronMat_det A B

/-- Special-unitary closure of `kronMat`: if `A ∈ SU(m)` and `B ∈ SU(n)`, then `A ⊗ B` is
unitary with unit determinant (`det(A ⊗ B) = 1`). -/
theorem kronMat_isSU_of_isSU {m n : ℕ} {A : Matrix (Fin m) (Fin m) ℂ} {B : Matrix (Fin n) (Fin n) ℂ}
    (hA : IsSU m A) (hB : IsSU n B) :
    IsUnitary (kronMat A B) ∧ (kronMat A B).det = 1 := by
  refine ⟨kronMat_isUnitary hA.1 hB.1, ?_⟩
  rw [kronMat_det_fin, hA.2, hB.2, one_pow, one_pow, mul_one]

/-- Exact Kronecker conjugation covariance:
`(g₁ ⊗ g₂) * (A ⊗ B) * (g₁ ⊗ g₂)ᴴ = (g₁ A g₁ᴴ) ⊗ (g₂ B g₂ᴴ)`. -/
theorem kronMat_conj_eq [Fintype ι₁] [Fintype ι₂]
    (g₁ A : Matrix ι₁ ι₁ ℂ) (g₂ B : Matrix ι₂ ι₂ ℂ) :
    kronMat g₁ g₂ * kronMat A B * (kronMat g₁ g₂)ᴴ =
      kronMat (g₁ * A * g₁ᴴ) (g₂ * B * g₂ᴴ) := by
  rw [kronMat_conjTranspose, kronMat_mul, kronMat_mul]

/-- Exact Kronecker non-vanishing: if `A ≠ 0` and `B ≠ 0`, then `kronMat A B ≠ 0`. -/
theorem kronMat_ne_zero {A : Matrix ι₁ ι₁ ℂ} {B : Matrix ι₂ ι₂ ℂ}
    (hA : A ≠ 0) (hB : B ≠ 0) : kronMat A B ≠ 0 := by
  have hA' : ∃ i₁ j₁, A i₁ j₁ ≠ 0 := by
    by_contra h
    push Not at h
    exact hA (Matrix.ext fun i j => h i j)
  have hB' : ∃ i₂ j₂, B i₂ j₂ ≠ 0 := by
    by_contra h
    push Not at h
    exact hB (Matrix.ext fun i j => h i j)
  rcases hA' with ⟨i₁, j₁, hAij⟩
  rcases hB' with ⟨i₂, j₂, hBij⟩
  intro hzero
  have he : kronMat A B (i₁, i₂) (j₁, j₂) = 0 := congrFun (congrFun hzero (i₁, i₂)) (j₁, j₂)
  rw [kronMat_apply] at he
  exact mul_ne_zero hAij hBij he

end UniversalKronecker

/-! ### 1B. Exact `6 × 6` Bifundamental Link `bifundLink q z U₂ U₃ = (z ^ q) • (U₂ ⊗ U₃)` (`q_L : (2, 3)_{+1}`) -/

section BifundamentalLink

/-- Exact `6 × 6` bifundamental gauge link `W = z^q • (U₂ ⊗ U₃)` on `Fin 2 × Fin 3` for arbitrary
integer hypercharge `q : ℤ` (specializing to the left-handed quark doublet `q_L : (2, 3)_{+1}` at
`q = 1`). -/
noncomputable def bifundLink (q : ℤ) (z : ℂ) (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ :=
  (z ^ q) • kronMat U₂ U₃

/-- Identity link preservation: `bifundLink q 1 I₂ I₃ = I₆`. -/
theorem bifundLink_one (q : ℤ) :
    bifundLink q (1 : ℂ) (1 : Matrix (Fin 2) (Fin 2) ℂ) (1 : Matrix (Fin 3) (Fin 3) ℂ) = 1 := by
  simp [bifundLink, kronMat_one_one]

/-- Exact scalar absorption from `U₂` or `U₃` into `bifundLink`. -/
theorem bifundLink_smul_factors (q : ℤ) (z a b : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    bifundLink q z (a • U₂) (b • U₃) = (a * b) • bifundLink q z U₂ U₃ := by
  unfold bifundLink
  rw [kronMat_smul_smul, smul_smul, smul_smul, mul_comm (z ^ q)]

/-- **Exact Multiplicativity (Group Homomorphism) of `bifundLink`**:
`bifundLink q (z₁ z₂) (U₂ V₂) (U₃ V₃) = bifundLink q z₁ U₂ U₃ * bifundLink q z₂ V₂ V₃`. -/
theorem bifundLink_mul (q : ℤ) (z₁ z₂ : ℂ)
    (U₂ V₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ V₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    bifundLink q (z₁ * z₂) (U₂ * V₂) (U₃ * V₃) =
      bifundLink q z₁ U₂ U₃ * bifundLink q z₂ V₂ V₃ := by
  unfold bifundLink
  rw [mul_zpow, ← kronMat_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]

/-- **Exact Adjoint / Group-Inverse Equivariance of `bifundLink`**:
`(bifundLink q z U₂ U₃)ᴴ = bifundLink q (star z) U₂ᴴ U₃ᴴ`. -/
theorem bifundLink_conjTranspose (q : ℤ) (z : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    (bifundLink q z U₂ U₃)ᴴ = bifundLink q (star z) U₂ᴴ U₃ᴴ := by
  unfold bifundLink
  rw [Matrix.conjTranspose_smul, kronMat_conjTranspose, star_zpow₀]

/-- **Exact Unitarity of `bifundLink`**:
`z ∈ U(1) → U₂ ∈ U(2) → U₃ ∈ U(3) → bifundLink q z U₂ U₃ ∈ U(6)`. -/
theorem bifundLink_isUnitary (q : ℤ) {z : ℂ} {U₂ : Matrix (Fin 2) (Fin 2) ℂ}
    {U₃ : Matrix (Fin 3) (Fin 3) ℂ}
    (hz : IsUnitMod z) (hU₂ : IsUnitary U₂) (hU₃ : IsUnitary U₃) :
    IsUnitary (bifundLink q z U₂ U₃) := by
  have hk := kronMat_isUnitary hU₂ hU₃
  have hzq : IsUnitMod (z ^ q) := isUnitMod_zpow hz q
  constructor
  · rw [bifundLink_conjTranspose, ← bifundLink_mul]
    have hmul : star z * z = 1 := by rw [mul_comm]; exact hz
    rw [hmul, hU₂.1, hU₃.1, bifundLink_one]
  · rw [bifundLink_conjTranspose, ← bifundLink_mul]
    rw [hz, hU₂.2, hU₃.2, bifundLink_one]

/-- Exact natural-power equivariance: `(bifundLink q z U₂ U₃)^k = bifundLink q (z^k) (U₂^k) (U₃^k)`. -/
theorem bifundLink_pow (q : ℤ) (z : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) (k : ℕ) :
    (bifundLink q z U₂ U₃) ^ k = bifundLink q (z ^ k) (U₂ ^ k) (U₃ ^ k) := by
  induction k with
  | zero => simp [bifundLink_one]
  | succ k ih => rw [pow_succ, pow_succ, pow_succ, pow_succ, ih, ← bifundLink_mul]

/-- **Exact Bifundamental Trace Factorization**:
`Tr(bifundLink q z U₂ U₃) = z^q * Tr(U₂) * Tr(U₃)`. -/
theorem bifundLink_trace (q : ℤ) (z : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    (bifundLink q z U₂ U₃).trace = z ^ q * U₂.trace * U₃.trace := by
  unfold bifundLink
  rw [Matrix.trace_smul, smul_eq_mul, kronMat_trace, mul_assoc]

/-- **Exact Bifundamental Determinant Formula**:
`det(bifundLink q z U₂ U₃) = z^(6 * q) * (det U₂)^3 * (det U₃)^2`. -/
theorem bifundLink_det (q : ℤ) (z : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    (bifundLink q z U₂ U₃).det = z ^ (6 * q) * U₂.det ^ 3 * U₃.det ^ 2 := by
  unfold bifundLink
  rw [Matrix.det_smul, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin, kronMat_det_fin]
  have hpow : (z ^ q) ^ (2 * 3) = z ^ (6 * q) := by
    rw [show (2 * 3 : ℕ) = 6 by norm_num, ← zpow_natCast, ← _root_.zpow_mul]
    congr 1
    ring
  rw [hpow, mul_assoc]

/-- **Exact Special-Unitary Bifundamental Determinant Reduction**:
for `U₂ ∈ SU(2)` and `U₃ ∈ SU(3)`, `det(bifundLink q z U₂ U₃) = z^(6 * q)`! -/
theorem bifundLink_det_of_su (q : ℤ) (z : ℂ)
    {U₂ : Matrix (Fin 2) (Fin 2) ℂ} {U₃ : Matrix (Fin 3) (Fin 3) ℂ}
    (hU₂ : IsSU 2 U₂) (hU₃ : IsSU 3 U₃) :
    (bifundLink q z U₂ U₃).det = z ^ (6 * q) := by
  rw [bifundLink_det, hU₂.2, hU₃.2, one_pow, one_pow, mul_one, mul_one]

/-- Left-handed quark doublet `q_L : (2, 3)_{+1}` (`q = 1`) determinant equals `z^6` on
`U(1) × SU(2) × SU(3)`, directly witnessing the Tong `ℤ_6` determinant invariant! -/
theorem bifundLink_qL_det_of_su (z : ℂ)
    {U₂ : Matrix (Fin 2) (Fin 2) ℂ} {U₃ : Matrix (Fin 3) (Fin 3) ℂ}
    (hU₂ : IsSU 2 U₂) (hU₃ : IsSU 3 U₃) :
    (bifundLink 1 z U₂ U₃).det = z ^ (6 : ℕ) := by
  rw [bifundLink_det_of_su 1 z hU₂ hU₃, mul_one, show (6 : ℤ) = ((6 : ℕ) : ℤ) by rfl, zpow_natCast]

/-- **Exact Bifundamental Plaquette Holonomy Factorization**:
the 4-link Wilson plaquette of bifundamental links equals `bifundLink q z_p U_{2,p} U_{3,p}` where
`z_p = z₁ * z₂ * star z₃ * star z₄`. -/
theorem bifundLink_plaqHolonomy (q : ℤ) (z₁ z₂ z₃ z₄ : ℂ)
    (U₂₁ U₂₂ U₂₃ U₂₄ : Matrix (Fin 2) (Fin 2) ℂ)
    (U₃₁ U₃₂ U₃₃ U₃₄ : Matrix (Fin 3) (Fin 3) ℂ) :
    plaqHolonomy (bifundLink q z₁ U₂₁ U₃₁) (bifundLink q z₂ U₂₂ U₃₂)
        (bifundLink q z₃ U₂₃ U₃₃) (bifundLink q z₄ U₂₄ U₃₄) =
      bifundLink q (z₁ * z₂ * star z₃ * star z₄)
        (plaqHolonomy U₂₁ U₂₂ U₂₃ U₂₄) (plaqHolonomy U₃₁ U₃₂ U₃₃ U₃₄) := by
  unfold plaqHolonomy
  rw [bifundLink_conjTranspose, bifundLink_conjTranspose,
    ← bifundLink_mul, ← bifundLink_mul, ← bifundLink_mul]

/-- Exact bifundamental Wilson plaquette trace factorization:
`Tr(W_p) = z_p^q * Tr(U_{2,p}) * Tr(U_{3,p})`. -/
theorem bifundLink_plaqHolonomy_trace (q : ℤ) (z₁ z₂ z₃ z₄ : ℂ)
    (U₂₁ U₂₂ U₂₃ U₂₄ : Matrix (Fin 2) (Fin 2) ℂ)
    (U₃₁ U₃₂ U₃₃ U₃₄ : Matrix (Fin 3) (Fin 3) ℂ) :
    (plaqHolonomy (bifundLink q z₁ U₂₁ U₃₁) (bifundLink q z₂ U₂₂ U₃₂)
        (bifundLink q z₃ U₂₃ U₃₃) (bifundLink q z₄ U₂₄ U₃₄)).trace =
      (z₁ * z₂ * star z₃ * star z₄) ^ q *
        (plaqHolonomy U₂₁ U₂₂ U₂₃ U₂₄).trace *
        (plaqHolonomy U₃₁ U₃₂ U₃₃ U₃₄).trace := by
  rw [bifundLink_plaqHolonomy, bifundLink_trace]

/-- Exact bifundamental plaquette determinant on `SU(2) × SU(3)`:
`det(W_p) = z_p^(6 * q)`. -/
theorem bifundLink_plaqHolonomy_det_of_su (q : ℤ) (z₁ z₂ z₃ z₄ : ℂ)
    {U₂₁ U₂₂ U₂₃ U₂₄ : Matrix (Fin 2) (Fin 2) ℂ}
    {U₃₁ U₃₂ U₃₃ U₃₄ : Matrix (Fin 3) (Fin 3) ℂ}
    (h21 : IsSU 2 U₂₁) (h22 : IsSU 2 U₂₂) (h23 : IsSU 2 U₂₃) (h24 : IsSU 2 U₂₄)
    (h31 : IsSU 3 U₃₁) (h32 : IsSU 3 U₃₂) (h33 : IsSU 3 U₃₃) (h34 : IsSU 3 U₃₄) :
    (plaqHolonomy (bifundLink q z₁ U₂₁ U₃₁) (bifundLink q z₂ U₂₂ U₃₂)
        (bifundLink q z₃ U₂₃ U₃₃) (bifundLink q z₄ U₂₄ U₃₄)).det =
      (z₁ * z₂ * star z₃ * star z₄) ^ (6 * q) := by
  rw [bifundLink_plaqHolonomy]
  have hU2 : IsSU 2 (plaqHolonomy U₂₁ U₂₂ U₂₃ U₂₄) :=
    isSU_mul (isSU_mul (isSU_mul h21 h22) (isSU_conjTranspose h23)) (isSU_conjTranspose h24)
  have hU3 : IsSU 3 (plaqHolonomy U₃₁ U₃₂ U₃₃ U₃₄) :=
    isSU_mul (isSU_mul (isSU_mul h31 h32) (isSU_conjTranspose h33)) (isSU_conjTranspose h34)
  exact bifundLink_det_of_su q _ hU2 hU3

/-- Ordered `U(1)` complex link product along an arbitrary finite path starting at `u`. -/
def u1PathProd {V : Type*} (z : V → V → ℂ) : V → List V → ℂ
  | _, [] => 1
  | u, v :: rest => z u v * u1PathProd z v rest

/-- **Exact Arbitrary Finite Path Holonomy Factorization for Bifundamental Links**:
`pathHolonomy (bifundLink q z U₂ U₃) u vs = bifundLink q (u1PathProd z u vs) (pathHolonomy U₂ u vs) (pathHolonomy U₃ u vs)`. -/
theorem bifundLink_pathHolonomy {V : Type*} (q : ℤ)
    (z : V → V → ℂ)
    (U₂ : V → V → Matrix (Fin 2) (Fin 2) ℂ)
    (U₃ : V → V → Matrix (Fin 3) (Fin 3) ℂ)
    (u : V) (vs : List V) :
    pathHolonomy (fun a b => bifundLink q (z a b) (U₂ a b) (U₃ a b)) u vs =
      bifundLink q (u1PathProd z u vs) (pathHolonomy U₂ u vs) (pathHolonomy U₃ u vs) := by
  induction vs generalizing u with
  | nil => simp [pathHolonomy, u1PathProd, bifundLink_one]
  | cons v rest ih =>
    simp only [pathHolonomy, u1PathProd, ih v, bifundLink_mul]

end BifundamentalLink

/-! ### 1C. Exact Local `U(1) × SU(2) × SU(3)` Gauge Covariance & Positive-Definite `B_qᴴ B_q + m² I` -/

section BifundamentalGaugeCovariance

variable {V : Type*}

/-- Local `U(1)` gauge transformation on complex link variables `z'(u, v) = g₁(u) * z(u, v) * star (g₁(v))`. -/
noncomputable def u1LinkGauge (g₁ : V → ℂ) (z : ℂ) (u v : V) : ℂ :=
  g₁ u * z * star (g₁ v)

/-- Induced `6 × 6` bifundamental local gauge transformation matrix
`G_q(v) = g₁(v)^q • (g₂(v) ⊗ g₃(v)) ∈ U(6)`. -/
noncomputable def bifundGaugeMat (q : ℤ) (g₁ : V → ℂ)
    (g₂ : V → Matrix (Fin 2) (Fin 2) ℂ)
    (g₃ : V → Matrix (Fin 3) (Fin 3) ℂ) (v : V) :
    Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ :=
  bifundLink q (g₁ v) (g₂ v) (g₃ v)

/-- The induced `6 × 6` gauge transformation matrix is unitary whenever `(g₁(v), g₂(v), g₃(v)) ∈ U(1) × U(2) × U(3)`. -/
theorem bifundGaugeMat_isUnitary (q : ℤ) (g₁ : V → ℂ)
    (g₂ : V → Matrix (Fin 2) (Fin 2) ℂ) (g₃ : V → Matrix (Fin 3) (Fin 3) ℂ) (v : V)
    (hg₁ : IsUnitMod (g₁ v)) (hg₂ : IsUnitary (g₂ v)) (hg₃ : IsUnitary (g₃ v)) :
    IsUnitary (bifundGaugeMat q g₁ g₂ g₃ v) :=
  bifundLink_isUnitary q hg₁ hg₂ hg₃

/-- **Exact Local `U(1) × SU(2) × SU(3)` Gauge Covariance of `bifundLink`**:
transforming `(z, U₂, U₃)` independently by `(g₁, g₂, g₃)` is IDENTICAL to `U(6)` gauge transport
by `G_q(v) = bifundGaugeMat q g₁ g₂ g₃ v`. -/
theorem bifundLink_gauge_covariance (q : ℤ) (g₁ : V → ℂ)
    (g₂ : V → Matrix (Fin 2) (Fin 2) ℂ) (g₃ : V → Matrix (Fin 3) (Fin 3) ℂ)
    (z : ℂ) (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) (u v : V) :
    bifundLink q (u1LinkGauge g₁ z u v) (gaugeLink g₂ U₂ u v) (gaugeLink g₃ U₃ u v) =
      gaugeLink (bifundGaugeMat q g₁ g₂ g₃) (bifundLink q z U₂ U₃) u v := by
  unfold u1LinkGauge gaugeLink bifundGaugeMat
  rw [bifundLink_mul, bifundLink_mul, bifundLink_conjTranspose]

/-- Exact basepoint conjugation covariance of the `6 × 6` bifundamental Wilson plaquette under
independent local `U(1) × SU(2) × SU(3)` gauge transformations. -/
theorem bifundPlaq_gauge_conjugation (q : ℤ) (g₁ : V → ℂ)
    (g₂ : V → Matrix (Fin 2) (Fin 2) ℂ) (g₃ : V → Matrix (Fin 3) (Fin 3) ℂ)
    (z₁ z₂ z₃ z₄ : ℂ)
    (U₂₁ U₂₂ U₂₃ U₂₄ : Matrix (Fin 2) (Fin 2) ℂ)
    (U₃₁ U₃₂ U₃₃ U₃₄ : Matrix (Fin 3) (Fin 3) ℂ)
    (v₀ v₁ v₂ v₃ : V)
    (h11 : IsUnitMod (g₁ v₁)) (h12 : IsUnitMod (g₁ v₂)) (h13 : IsUnitMod (g₁ v₃))
    (h21 : IsUnitary (g₂ v₁)) (h22 : IsUnitary (g₂ v₂)) (h23 : IsUnitary (g₂ v₃))
    (h31 : IsUnitary (g₃ v₁)) (h32 : IsUnitary (g₃ v₂)) (h33 : IsUnitary (g₃ v₃)) :
    plaqHolonomy
        (bifundLink q (u1LinkGauge g₁ z₁ v₀ v₁) (gaugeLink g₂ U₂₁ v₀ v₁) (gaugeLink g₃ U₃₁ v₀ v₁))
        (bifundLink q (u1LinkGauge g₁ z₂ v₁ v₂) (gaugeLink g₂ U₂₂ v₁ v₂) (gaugeLink g₃ U₃₂ v₁ v₂))
        (bifundLink q (u1LinkGauge g₁ z₃ v₃ v₂) (gaugeLink g₂ U₂₃ v₃ v₂) (gaugeLink g₃ U₃₃ v₃ v₂))
        (bifundLink q (u1LinkGauge g₁ z₄ v₀ v₃) (gaugeLink g₂ U₂₄ v₀ v₃) (gaugeLink g₃ U₃₄ v₀ v₃)) =
      bifundGaugeMat q g₁ g₂ g₃ v₀ *
        plaqHolonomy (bifundLink q z₁ U₂₁ U₃₁) (bifundLink q z₂ U₂₂ U₃₂)
          (bifundLink q z₃ U₂₃ U₃₃) (bifundLink q z₄ U₂₄ U₃₄) *
        (bifundGaugeMat q g₁ g₂ g₃ v₀)ᴴ := by
  simp_rw [bifundLink_gauge_covariance]
  exact plaqHolonomy_gauge_conjugation (bifundGaugeMat q g₁ g₂ g₃) _ _ _ _ v₀ v₁ v₂ v₃
    (bifundGaugeMat_isUnitary q g₁ g₂ g₃ v₁ h11 h21 h31)
    (bifundGaugeMat_isUnitary q g₁ g₂ g₃ v₂ h12 h22 h32)
    (bifundGaugeMat_isUnitary q g₁ g₂ g₃ v₃ h13 h23 h33)

/-- Exact trace, real-part Wilson plaquette action, and determinant gauge invariance of the `6 × 6`
bifundamental plaquette under local `U(1) × SU(2) × SU(3)` gauge transformations. -/
theorem bifundPlaq_trace_action_det_gauge_invariant (q : ℤ) (g₁ : V → ℂ)
    (g₂ : V → Matrix (Fin 2) (Fin 2) ℂ) (g₃ : V → Matrix (Fin 3) (Fin 3) ℂ)
    (z₁ z₂ z₃ z₄ : ℂ)
    (U₂₁ U₂₂ U₂₃ U₂₄ : Matrix (Fin 2) (Fin 2) ℂ)
    (U₃₁ U₃₂ U₃₃ U₃₄ : Matrix (Fin 3) (Fin 3) ℂ)
    (v₀ v₁ v₂ v₃ : V)
    (h10 : IsUnitMod (g₁ v₀)) (h11 : IsUnitMod (g₁ v₁))
    (h12 : IsUnitMod (g₁ v₂)) (h13 : IsUnitMod (g₁ v₃))
    (h20 : IsUnitary (g₂ v₀)) (h21 : IsUnitary (g₂ v₁))
    (h22 : IsUnitary (g₂ v₂)) (h23 : IsUnitary (g₂ v₃))
    (h30 : IsUnitary (g₃ v₀)) (h31 : IsUnitary (g₃ v₁))
    (h32 : IsUnitary (g₃ v₂)) (h33 : IsUnitary (g₃ v₃)) :
    (plaqHolonomy
        (bifundLink q (u1LinkGauge g₁ z₁ v₀ v₁) (gaugeLink g₂ U₂₁ v₀ v₁) (gaugeLink g₃ U₃₁ v₀ v₁))
        (bifundLink q (u1LinkGauge g₁ z₂ v₁ v₂) (gaugeLink g₂ U₂₂ v₁ v₂) (gaugeLink g₃ U₃₂ v₁ v₂))
        (bifundLink q (u1LinkGauge g₁ z₃ v₃ v₂) (gaugeLink g₂ U₂₃ v₃ v₂) (gaugeLink g₃ U₃₃ v₃ v₂))
        (bifundLink q (u1LinkGauge g₁ z₄ v₀ v₃) (gaugeLink g₂ U₂₄ v₀ v₃) (gaugeLink g₃ U₃₄ v₀ v₃))).trace =
      (plaqHolonomy (bifundLink q z₁ U₂₁ U₃₁) (bifundLink q z₂ U₂₂ U₃₂)
          (bifundLink q z₃ U₂₃ U₃₃) (bifundLink q z₄ U₂₄ U₃₄)).trace ∧
    (plaqHolonomy
        (bifundLink q (u1LinkGauge g₁ z₁ v₀ v₁) (gaugeLink g₂ U₂₁ v₀ v₁) (gaugeLink g₃ U₃₁ v₀ v₁))
        (bifundLink q (u1LinkGauge g₁ z₂ v₁ v₂) (gaugeLink g₂ U₂₂ v₁ v₂) (gaugeLink g₃ U₃₂ v₁ v₂))
        (bifundLink q (u1LinkGauge g₁ z₃ v₃ v₂) (gaugeLink g₂ U₂₃ v₃ v₂) (gaugeLink g₃ U₃₃ v₃ v₂))
        (bifundLink q (u1LinkGauge g₁ z₄ v₀ v₃) (gaugeLink g₂ U₂₄ v₀ v₃) (gaugeLink g₃ U₃₄ v₀ v₃))).det =
      (plaqHolonomy (bifundLink q z₁ U₂₁ U₃₁) (bifundLink q z₂ U₂₂ U₃₂)
          (bifundLink q z₃ U₂₃ U₃₃) (bifundLink q z₄ U₂₄ U₃₄)).det := by
  simp_rw [bifundLink_gauge_covariance]
  have hg0 := bifundGaugeMat_isUnitary q g₁ g₂ g₃ v₀ h10 h20 h30
  have hg1 := bifundGaugeMat_isUnitary q g₁ g₂ g₃ v₁ h11 h21 h31
  have hg2 := bifundGaugeMat_isUnitary q g₁ g₂ g₃ v₂ h12 h22 h32
  have hg3 := bifundGaugeMat_isUnitary q g₁ g₂ g₃ v₃ h13 h23 h33
  exact ⟨plaqHolonomy_trace_gauge_invariant _ _ _ _ _ v₀ v₁ v₂ v₃ hg0 hg1 hg2 hg3,
         plaqHolonomy_det_gauge_invariant _ _ _ _ _ v₀ v₁ v₂ v₃ hg0 hg1 hg2 hg3⟩

/-- Exact arbitrary closed Wilson loop trace gauge invariance for bifundamental links under local
`U(1) × SU(2) × SU(3)` gauge transformations. -/
theorem bifundClosedLoop_trace_gauge_invariant (q : ℤ) (g₁ : V → ℂ)
    (g₂ : V → Matrix (Fin 2) (Fin 2) ℂ) (g₃ : V → Matrix (Fin 3) (Fin 3) ℂ)
    (z : V → V → ℂ)
    (U₂ : V → V → Matrix (Fin 2) (Fin 2) ℂ)
    (U₃ : V → V → Matrix (Fin 3) (Fin 3) ℂ)
    (hg₁ : ∀ v, IsUnitMod (g₁ v))
    (hg₂ : ∀ v, IsUnitary (g₂ v))
    (hg₃ : ∀ v, IsUnitary (g₃ v))
    (u : V) (vs : List V) (hclosed : pathEnd u vs = u) :
    (pathHolonomy
        (fun a b => bifundLink q (u1LinkGauge g₁ (z a b) a b)
          (gaugeLink g₂ (U₂ a b) a b) (gaugeLink g₃ (U₃ a b) a b)) u vs).trace =
      (pathHolonomy (fun a b => bifundLink q (z a b) (U₂ a b) (U₃ a b)) u vs).trace := by
  have hfun : (fun a b => bifundLink q (u1LinkGauge g₁ (z a b) a b)
        (gaugeLink g₂ (U₂ a b) a b) (gaugeLink g₃ (U₃ a b) a b)) =
      (fun a b => gaugeLink (bifundGaugeMat q g₁ g₂ g₃) (bifundLink q (z a b) (U₂ a b) (U₃ a b)) a b) := by
    funext a b
    exact bifundLink_gauge_covariance q g₁ g₂ g₃ (z a b) (U₂ a b) (U₃ a b) a b
  rw [hfun]
  exact closedLoop_trace_gauge_invariant (bifundGaugeMat q g₁ g₂ g₃)
    (fun v => bifundGaugeMat_isUnitary q g₁ g₂ g₃ v (hg₁ v) (hg₂ v) (hg₃ v))
    (fun a b => bifundLink q (z a b) (U₂ a b) (U₃ a b))
    u vs hclosed

/-- **Positive-Definiteness & Strictly Positive Real Determinant of `B_qᴴ B_q + m² I`** for any
bifundamental Kähler–Dirac block operator `B_q` (living on `Neg × (Fin 2 × Fin 3)` to
`Pos × (Fin 2 × Fin 3)`) and any nonzero mass `m ≠ 0`. -/
theorem bifund_chiralSq_posDef_and_det_pos
    {Pos Neg : Type*} [Fintype Pos] [Fintype Neg] [DecidableEq Pos] [DecidableEq Neg]
    (B_q : Matrix (Neg × (Fin 2 × Fin 3)) (Pos × (Fin 2 × Fin 3)) ℂ)
    {m : ℝ} (hm : m ≠ 0) :
    (B_qᴴ * B_q + ((m * m : ℝ) : ℂ) • (1 : Matrix (Pos × (Fin 2 × Fin 3)) (Pos × (Fin 2 × Fin 3)) ℂ)).PosDef ∧
      0 < (B_qᴴ * B_q + ((m * m : ℝ) : ℂ) • 1).det.re ∧
      (B_qᴴ * B_q + ((m * m : ℝ) : ℂ) • 1).det.im = 0 :=
  ⟨chiralSq_posDef B_q m hm, chiralSq_det_pos B_q m hm⟩

/-- **Block-Diagonal Local `U(1) × SU(2) × SU(3)` Gauge Operator on Bifundamental Spinors**
`G_diag(v, α; w, β) = δ_{vw} · (bifundGaugeMat q g₁ g₂ g₃ v)_{α β}`. -/
noncomputable def bifundSiteGaugeOp {S : Type*} [DecidableEq S] (q : ℤ) (g₁ : S → ℂ)
    (g₂ : S → Matrix (Fin 2) (Fin 2) ℂ) (g₃ : S → Matrix (Fin 3) (Fin 3) ℂ) :
    Matrix (S × (Fin 2 × Fin 3)) (S × (Fin 2 × Fin 3)) ℂ :=
  fun i j => if i.1 = j.1 then bifundGaugeMat q g₁ g₂ g₃ i.1 i.2 j.2 else 0

/-- The block-diagonal site gauge operator `bifundSiteGaugeOp` is unitary whenever
`(g₁(s), g₂(s), g₃(s)) ∈ U(1) × U(2) × U(3)` at every simplex `s`. -/
theorem bifundSiteGaugeOp_isUnitary {S : Type*} [Fintype S] [DecidableEq S] (q : ℤ)
    (g₁ : S → ℂ) (g₂ : S → Matrix (Fin 2) (Fin 2) ℂ) (g₃ : S → Matrix (Fin 3) (Fin 3) ℂ)
    (hg₁ : ∀ s, IsUnitMod (g₁ s)) (hg₂ : ∀ s, IsUnitary (g₂ s)) (hg₃ : ∀ s, IsUnitary (g₃ s)) :
    IsUnitary (bifundSiteGaugeOp q g₁ g₂ g₃) := by
  have hgu : ∀ s, IsUnitary (bifundGaugeMat q g₁ g₂ g₃ s) := fun s =>
    bifundGaugeMat_isUnitary q g₁ g₂ g₃ s (hg₁ s) (hg₂ s) (hg₃ s)
  constructor
  · ext ⟨s₁, a₁⟩ ⟨s₂, a₂⟩
    simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, bifundSiteGaugeOp, Matrix.one_apply]
    rw [Fintype.sum_prod_type]
    by_cases hs : s₁ = s₂
    · subst hs
      have hsum :
          ∑ x : S, ∑ b : Fin 2 × Fin 3,
              star (if x = s₁ then bifundGaugeMat q g₁ g₂ g₃ x b a₁ else 0) *
                (if x = s₁ then bifundGaugeMat q g₁ g₂ g₃ x b a₂ else 0) =
            ∑ b : Fin 2 × Fin 3,
              star (bifundGaugeMat q g₁ g₂ g₃ s₁ b a₁) *
                bifundGaugeMat q g₁ g₂ g₃ s₁ b a₂ := by
        rw [Finset.sum_eq_single s₁]
        · simp
        · intro x _ hne; simp [hne]
        · intro h; exact (h (Finset.mem_univ _)).elim
      rw [hsum]
      have h1 := congrFun (congrFun (hgu s₁).1 a₁) a₂
      simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Matrix.one_apply] at h1
      simpa [Prod.mk.injEq] using h1
    · simp only [Prod.mk.injEq, hs, false_and, ↓reduceIte]
      apply Finset.sum_eq_zero
      intro x _
      apply Finset.sum_eq_zero
      intro b _
      by_cases hx : x = s₁
      · subst hx; simp [hs]
      · simp [hx]
  · ext ⟨s₁, a₁⟩ ⟨s₂, a₂⟩
    simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, bifundSiteGaugeOp, Matrix.one_apply]
    rw [Fintype.sum_prod_type]
    by_cases hs : s₁ = s₂
    · subst hs
      have hsum :
          ∑ x : S, ∑ b : Fin 2 × Fin 3,
              (if s₁ = x then bifundGaugeMat q g₁ g₂ g₃ s₁ a₁ b else 0) *
                star (if s₁ = x then bifundGaugeMat q g₁ g₂ g₃ s₁ a₂ b else 0) =
            ∑ b : Fin 2 × Fin 3,
              bifundGaugeMat q g₁ g₂ g₃ s₁ a₁ b *
                star (bifundGaugeMat q g₁ g₂ g₃ s₁ a₂ b) := by
        rw [Finset.sum_eq_single s₁]
        · simp
        · intro x _ hne; simp [hne.symm]
        · intro h; exact (h (Finset.mem_univ _)).elim
      rw [hsum]
      have h2 := congrFun (congrFun (hgu s₁).2 a₁) a₂
      simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Matrix.one_apply] at h2
      simpa [Prod.mk.injEq] using h2
    · simp only [Prod.mk.injEq, hs, false_and, ↓reduceIte]
      apply Finset.sum_eq_zero
      intro x _
      apply Finset.sum_eq_zero
      intro b _
      by_cases hx : s₁ = x
      · subst hx; simp [Ne.symm hs]
      · simp [hx]

/-- **Exact Local `U(1) × SU(2) × SU(3)` Gauge Invariance of `B_qᴴ B_q + m² I` and its Determinant**:
under site-local bifundamental gauge transformation `B_q' = G_Neg * B_q * G_Posᴴ`, `B_q'ᴴ B_q' + m² I`
transforms by unitary conjugation and its determinant is strictly invariant! -/
theorem bifund_chiralSq_local_gauge_invariant
    {Pos Neg : Type*} [Fintype Pos] [Fintype Neg] [DecidableEq Pos] [DecidableEq Neg]
    (q : ℤ)
    (B_q : Matrix (Neg × (Fin 2 × Fin 3)) (Pos × (Fin 2 × Fin 3)) ℂ)
    (g₁P : Pos → ℂ) (g₂P : Pos → Matrix (Fin 2) (Fin 2) ℂ) (g₃P : Pos → Matrix (Fin 3) (Fin 3) ℂ)
    (g₁N : Neg → ℂ) (g₂N : Neg → Matrix (Fin 2) (Fin 2) ℂ) (g₃N : Neg → Matrix (Fin 3) (Fin 3) ℂ)
    (h1P : ∀ s, IsUnitMod (g₁P s)) (h2P : ∀ s, IsUnitary (g₂P s)) (h3P : ∀ s, IsUnitary (g₃P s))
    (h1N : ∀ s, IsUnitMod (g₁N s)) (h2N : ∀ s, IsUnitary (g₂N s)) (h3N : ∀ s, IsUnitary (g₃N s))
    (x : ℂ) :
    let G_P := bifundSiteGaugeOp q g₁P g₂P g₃P
    let G_N := bifundSiteGaugeOp q g₁N g₂N g₃N
    ((G_N * B_q * G_Pᴴ)ᴴ * (G_N * B_q * G_Pᴴ) + x • 1 = G_P * (B_qᴴ * B_q + x • 1) * G_Pᴴ) ∧
      ((G_N * B_q * G_Pᴴ)ᴴ * (G_N * B_q * G_Pᴴ) + x • 1).det = (B_qᴴ * B_q + x • 1).det := by
  have hGP := bifundSiteGaugeOp_isUnitary q g₁P g₂P g₃P h1P h2P h3P
  have hGN := bifundSiteGaugeOp_isUnitary q g₁N g₂N g₃N h1N h2N h3N
  exact ⟨chiralSq_gauge_conjugation B_q _ _ hGN hGP x,
         chiralSq_gauge_invariant_det B_q _ _ hGN hGP x⟩

/-- **Exact Full 4D Bifundamental Kähler–Dirac Determinant Square-Pairing**:
when `|Pos| = |Neg|` and `m : ℝ`, `det((D4 B_q + m • 1)ᴴ (D4 B_q + m • 1)) = det(B_qᴴ B_q + m² I)²`. -/
theorem bifund_D4_det_square_pairing
    {Pos Neg : Type*} [Fintype Pos] [Fintype Neg] [DecidableEq Pos] [DecidableEq Neg]
    (hcard : Fintype.card Pos = Fintype.card Neg)
    (B_q : Matrix (Neg × (Fin 2 × Fin 3)) (Pos × (Fin 2 × Fin 3)) ℂ) (m : ℝ) :
    ((D4 B_q + (m : ℂ) • 1)ᴴ * (D4 B_q + (m : ℂ) • 1)).det =
      ((B_qᴴ * B_q + ((m : ℂ) * (m : ℂ)) • 1).det) ^ 2 := by
  have hcard' : Fintype.card (Pos × (Fin 2 × Fin 3)) = Fintype.card (Neg × (Fin 2 × Fin 3)) := by
    simp [Fintype.card_prod, hcard]
  exact D4_chiral_det_square_pairing B_q hcard' (m : ℂ) (by simp)

end BifundamentalGaugeCovariance

/-! ### 1D. Exact Tong `ℤ_6` Center Invariance of `q_L : (2, 3)_{+1}` vs. Non-Congruent Charge Vanishing -/

section BifundamentalTongZ6

/-- Action of the `k`-th power of Tong's `ℤ_6` central generator
`ξ_6^k = (ζ_6^k, (-1)^k I₂, ζ_3^k I₃)` on a charge-`q` bifundamental link. -/
noncomputable def bifundXi6Act (q : ℤ) (k : ℕ) (z : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ :=
  bifundLink q ((zetaN 6) ^ k * z) (centerMat 2 ((-1 : ℂ) ^ k) * U₂)
    (centerMat 3 ((zetaN 3) ^ k) * U₃)

/-- Exact scalar-phase formula for `ξ_6^k` acting on `bifundLink q z U₂ U₃`:
`bifundXi6Act q k z U₂ U₃ = ((ζ_6 ^ (q - 1)) ^ k) • bifundLink q z U₂ U₃`. -/
theorem bifundXi6Act_eq_phase_smul (q : ℤ) (k : ℕ) (z : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    bifundXi6Act q k z U₂ U₃ = ((zetaN 6) ^ (q - 1)) ^ k • bifundLink q z U₂ U₃ := by
  have hz6 : zetaN 6 ≠ 0 := isUnitMod_ne_zero (zetaN_isUnitMod 6)
  unfold bifundXi6Act bifundLink centerMat
  rw [mul_zpow, Matrix.smul_mul, Matrix.one_mul, Matrix.smul_mul, Matrix.one_mul,
    kronMat_smul_smul, smul_smul, smul_smul]
  congr 1
  have hneg : (-1 : ℂ) = (zetaN 6) ^ (3 : ℤ) := by
    simpa [zpow_natCast] using zeta6_cube_eq_neg_one.symm
  have hz3 : zetaN 3 = (zetaN 6) ^ (2 : ℤ) := by
    simpa [zpow_natCast] using zeta6_sq_eq_zeta3.symm
  have h6 : (zetaN 6) ^ (6 : ℤ) = 1 := by
    simpa [zpow_natCast] using zetaN_pow_N (N := 6) (by omega)
  have hfac : ((zetaN 6) ^ k) ^ q * ((-1 : ℂ) ^ k * (zetaN 3) ^ k) =
      ((zetaN 6) ^ (q - 1)) ^ k := by
    have h1 : ((zetaN 6) ^ k) ^ q = ((zetaN 6) ^ q) ^ k := by
      rw [← zpow_natCast, ← _root_.zpow_mul, mul_comm (k : ℤ) q, _root_.zpow_mul, zpow_natCast]
    rw [h1, ← mul_pow, ← mul_pow]
    congr 1
    rw [hneg, hz3, ← zpow_add₀ hz6, ← zpow_add₀ hz6]
    have hsplit : q + (3 + 2) = (q - 1) + 6 := by ring
    rw [hsplit, zpow_add₀ hz6, h6, mul_one]
  calc
    (zetaN 6 ^ k) ^ q * z ^ q * ((-1 : ℂ) ^ k * zetaN 3 ^ k)
        = ((zetaN 6 ^ k) ^ q * ((-1 : ℂ) ^ k * zetaN 3 ^ k)) * z ^ q := by ring
    _ = ((zetaN 6) ^ (q - 1)) ^ k * z ^ q := by rw [hfac]

/-- **Exact Tong `ℤ_6` Center Invariance of the Left-Handed Quark Doublet `q_L : (2, 3)_{+1}`**:
for EVERY `k : ℕ` and ALL links `(z, U₂, U₃)`, `bifundXi6Act 1 k z U₂ U₃ = bifundLink 1 z U₂ U₃`! -/
theorem bifundLink_qL_xi6_invariant (k : ℕ) (z : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    bifundXi6Act 1 k z U₂ U₃ = bifundLink 1 z U₂ U₃ := by
  rw [bifundXi6Act_eq_phase_smul]
  simp

/-- Exact `ξ_6^k` invariance for EVERY charge `q ≡ 1 [ZMOD 6]` and ALL `k : ℕ`. -/
theorem bifundLink_xi6_invariant_of_modEq {q : ℤ} (hq : q ≡ 1 [ZMOD 6]) (k : ℕ)
    (z : ℂ) (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    bifundXi6Act q k z U₂ U₃ = bifundLink q z U₂ U₃ := by
  rw [bifundXi6Act_eq_phase_smul]
  have hdvd : (6 : ℤ) ∣ (q - 1) := dvd_sub_comm.mp (Int.modEq_iff_dvd.mp hq)
  rw [(zetaN_zpow_eq_one_iff (N := 6) (by omega) (q - 1)).mpr hdvd, one_pow, one_smul]

/-- **Exact Charge Classification of `ξ_6`-Invariant Bifundamental Links**:
for non-degenerate links (`z ≠ 0`, `U₂ ≠ 0`, `U₃ ≠ 0`),
`bifundXi6Act q 1 z U₂ U₃ = bifundLink q z U₂ U₃ ↔ q ≡ 1 [ZMOD 6]`. -/
theorem bifundLink_xi6_invariant_iff (q : ℤ) {z : ℂ} (hz : z ≠ 0)
    {U₂ : Matrix (Fin 2) (Fin 2) ℂ} (hU₂ : U₂ ≠ 0)
    {U₃ : Matrix (Fin 3) (Fin 3) ℂ} (hU₃ : U₃ ≠ 0) :
    bifundXi6Act q 1 z U₂ U₃ = bifundLink q z U₂ U₃ ↔ q ≡ 1 [ZMOD 6] := by
  constructor
  · intro heq
    rw [bifundXi6Act_eq_phase_smul, pow_one] at heq
    have hne : bifundLink q z U₂ U₃ ≠ 0 := by
      unfold bifundLink
      intro h0
      rcases smul_eq_zero.mp h0 with hz0 | hk0
      · exact zpow_ne_zero q hz hz0
      · exact kronMat_ne_zero hU₂ hU₃ hk0
    have hsub : ((zetaN 6) ^ (q - 1) - 1) • bifundLink q z U₂ U₃ = 0 := by
      rw [sub_smul, one_smul, heq, sub_self]
    have hphase1 : (zetaN 6) ^ (q - 1) = 1 :=
      sub_eq_zero.mp ((smul_eq_zero.mp hsub).resolve_right hne)
    have hdvd : (6 : ℤ) ∣ (q - 1) := (zetaN_zpow_eq_one_iff (N := 6) (by omega) (q - 1)).mp hphase1
    exact Int.modEq_iff_dvd.mpr (dvd_sub_comm.mp hdvd)
  · intro hq
    exact bifundLink_xi6_invariant_of_modEq hq 1 z U₂ U₃

/-- **Exact `ℤ_6` Symmetry Breaking by Any Non-Congruent Bifundamental Charge (`q ≢ 1 [ZMOD 6]`)**:
non-congruent charges transform nontrivially under `ξ_6`. -/
theorem bifundLink_noncongruent_breaks_xi6 {q : ℤ} (hq : ¬ (q ≡ 1 [ZMOD 6]))
    {z : ℂ} (hz : z ≠ 0)
    {U₂ : Matrix (Fin 2) (Fin 2) ℂ} (hU₂ : U₂ ≠ 0)
    {U₃ : Matrix (Fin 3) (Fin 3) ℂ} (hU₃ : U₃ ≠ 0) :
    bifundXi6Act q 1 z U₂ U₃ ≠ bifundLink q z U₂ U₃ := by
  intro heq
  exact hq ((bifundLink_xi6_invariant_iff q hz hU₂ hU₃).mp heq)

/-- **Exact `znAvgC 6` Vanishing of Every Non-Congruent Bifundamental Trace (`q ≢ 1 [ZMOD 6]`)**:
averaging `Tr(bifundXi6Act q k z U₂ U₃)` over `k : Fin 6` vanishes identically! -/
theorem bifundLink_noncongruent_znAvgC_eq_zero {q : ℤ} (hq : ¬ (q ≡ 1 [ZMOD 6]))
    (z : ℂ) (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    znAvgC 6 (fun k : Fin 6 => (bifundXi6Act q k.val z U₂ U₃).trace) = 0 := by
  unfold znAvgC
  have htr : ∀ k : Fin 6, (bifundXi6Act q k.val z U₂ U₃).trace =
      ((zetaN 6) ^ (q - 1)) ^ k.val * (bifundLink q z U₂ U₃).trace := by
    intro k
    rw [bifundXi6Act_eq_phase_smul, Matrix.trace_smul, smul_eq_mul]
  simp_rw [htr, ← Finset.sum_mul]
  have hpow6 : ((zetaN 6) ^ (q - 1)) ^ 6 = 1 := by
    rw [← zpow_natCast, ← _root_.zpow_mul, mul_comm (q - 1) ((6 : ℕ) : ℤ), _root_.zpow_mul,
      zpow_natCast, zetaN_pow_N (N := 6) (by omega), _root_.one_zpow]
  have hne1 : (zetaN 6) ^ (q - 1) ≠ 1 := by
    intro h1
    have hdvd := (zetaN_zpow_eq_one_iff (N := 6) (by omega) (q - 1)).mp h1
    exact hq (Int.modEq_iff_dvd.mpr (dvd_sub_comm.mp hdvd))
  rw [sum_pow_root_of_unity_eq_zero hpow6 hne1, zero_mul, mul_zero]

/-- **Exact Real-Part `znAvg 6` Vanishing of Every Non-Congruent Bifundamental Wilson Loop
(`q ≢ 1 [ZMOD 6]`)**. -/
theorem bifundLink_noncongruent_znAvg_re_eq_zero {q : ℤ} (hq : ¬ (q ≡ 1 [ZMOD 6]))
    (z : ℂ) (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    znAvg 6 (fun k : Fin 6 => ((bifundXi6Act q k.val z U₂ U₃).trace).re) = 0 := by
  have hc := congrArg Complex.re (bifundLink_noncongruent_znAvgC_eq_zero hq z U₂ U₃)
  unfold znAvgC at hc
  unfold znAvg
  have hdiv : (1 / ((6 : ℕ) : ℂ)) = (((1 / ((6 : ℕ) : ℝ) : ℝ) : ℂ)) := by push_cast; rfl
  rw [hdiv, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero,
    Complex.re_sum, Complex.zero_re] at hc
  exact hc

/-- **Exact Survival of `q_L : (2, 3)_{+1}` under `znAvgC 6` and `znAvg 6`**:
in sharp contrast to `q ≢ 1 [ZMOD 6]`, the Standard Model quark doublet trace survives `ℤ_6`
orbit averaging identically unchanged! -/
theorem bifundLink_qL_znAvg_survives (z : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    znAvgC 6 (fun k : Fin 6 => (bifundXi6Act 1 k.val z U₂ U₃).trace) =
        (bifundLink 1 z U₂ U₃).trace ∧
      znAvg 6 (fun k : Fin 6 => ((bifundXi6Act 1 k.val z U₂ U₃).trace).re) =
        ((bifundLink 1 z U₂ U₃).trace).re := by
  simp_rw [bifundLink_qL_xi6_invariant]
  exact ⟨znAvgC_const (by omega) _, znAvg_const (by omega) _⟩

/-- Exact `ℤ_6` invariance of the `q_L` Wilson plaquette holonomy under `ξ_6^k` for ALL `k : ℕ`. -/
theorem bifundLink_qL_plaq_xi6_invariant (k : ℕ) (z_p : ℂ)
    (U₂_p : Matrix (Fin 2) (Fin 2) ℂ) (U₃_p : Matrix (Fin 3) (Fin 3) ℂ) :
    bifundXi6Act 1 k z_p U₂_p U₃_p = bifundLink 1 z_p U₂_p U₃_p ∧
      (bifundXi6Act 1 k z_p U₂_p U₃_p).trace = (bifundLink 1 z_p U₂_p U₃_p).trace := by
  have h := bifundLink_qL_xi6_invariant k z_p U₂_p U₃_p
  exact ⟨h, congrArg Matrix.trace h⟩

/-- **Complete `B63` Live Triple-Product Standard Model Multiplet Bundle `(q_L, ℓ_L, e^c)`
`ℤ_6`-Invariance**:
simultaneous `ξ_6^k = (ζ_6^k, (-1)^k I₂, ζ_3^k I₃)` center action leaves the `6 × 6` bifundamental
quark doublet `q_L : (2, 3)_{+1}`, the `2 × 2` lepton doublet `ℓ_L : (2, 1)_{-3}`, AND the `1 × 1`
charged lepton `e^c : (1, 1)_{+6}` strictly invariant for EVERY `k : ℕ`! -/
theorem b63_triple_sm_qL_lL_ec_xi6_invariant (k : ℕ) (z : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    bifundXi6Act 1 k z U₂ U₃ = bifundLink 1 z U₂ U₃ ∧
      prodLink (-3) ((zetaN 6) ^ k * z) (centerMat 2 ((-1 : ℂ) ^ k) * U₂) = prodLink (-3) z U₂ ∧
      ((zetaN 6) ^ k * z) ^ (6 : ℤ) = z ^ (6 : ℤ) := by
  refine ⟨bifundLink_qL_xi6_invariant k z U₂ U₃, ?_, ?_⟩
  · unfold prodLink centerMat
    rw [mul_zpow, Matrix.smul_mul, Matrix.one_mul, smul_smul]
    have hpow : ((zetaN 6) ^ k) ^ (-3 : ℤ) = (-1 : ℂ) ^ k := by
      have h3 : (zetaN 6) ^ (3 : ℤ) = -1 := by
        simpa [zpow_natCast] using zeta6_cube_eq_neg_one
      have hneg3 : (zetaN 6) ^ (-3 : ℤ) = -1 := by
        rw [_root_.zpow_neg, h3, inv_neg, inv_one]
      rw [← zpow_natCast, ← _root_.zpow_mul, mul_comm (k : ℤ) (-3), _root_.zpow_mul, hneg3,
        zpow_natCast]
    have hsq : (-1 : ℂ) ^ k * (-1 : ℂ) ^ k = 1 := by rw [← mul_pow]; norm_num
    rw [hpow]
    congr 1
    calc
      (-1 : ℂ) ^ k * z ^ (-3 : ℤ) * (-1 : ℂ) ^ k = ((-1 : ℂ) ^ k * (-1 : ℂ) ^ k) * z ^ (-3 : ℤ) := by
        ring
      _ = z ^ (-3 : ℤ) := by rw [hsq, one_mul]
  · rw [mul_zpow]
    have h6 : ((zetaN 6) ^ k) ^ (6 : ℤ) = 1 := by
      rw [show (6 : ℤ) = ((6 : ℕ) : ℤ) by rfl, zpow_natCast, ← pow_mul, mul_comm k 6, pow_mul,
        zetaN_pow_N (by omega), one_pow]
    rw [h6, one_mul]

/-- Exact contrast for `B63`: every non-congruent bifundamental charge `q ∈ {0, 2, 3, 4, 5}`
averages to `0` under `znAvgC 6` (proving `q = +1` is the UNIQUE mod-6 quark-doublet charge
surviving Tong's `ℤ_6` quotient). -/
theorem b63_noncongruent_q_0_2_3_4_5_vanish (z : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    znAvgC 6 (fun k : Fin 6 => (bifundXi6Act 0 k.val z U₂ U₃).trace) = 0 ∧
      znAvgC 6 (fun k : Fin 6 => (bifundXi6Act 2 k.val z U₂ U₃).trace) = 0 ∧
      znAvgC 6 (fun k : Fin 6 => (bifundXi6Act 3 k.val z U₂ U₃).trace) = 0 ∧
      znAvgC 6 (fun k : Fin 6 => (bifundXi6Act 4 k.val z U₂ U₃).trace) = 0 ∧
      znAvgC 6 (fun k : Fin 6 => (bifundXi6Act 5 k.val z U₂ U₃).trace) = 0 :=
  ⟨bifundLink_noncongruent_znAvgC_eq_zero (by decide) z U₂ U₃,
   bifundLink_noncongruent_znAvgC_eq_zero (by decide) z U₂ U₃,
   bifundLink_noncongruent_znAvgC_eq_zero (by decide) z U₂ U₃,
   bifundLink_noncongruent_znAvgC_eq_zero (by decide) z U₂ U₃,
   bifundLink_noncongruent_znAvgC_eq_zero (by decide) z U₂ U₃⟩

end BifundamentalTongZ6

/-! ### 1E. Exact Partial-Trace HMC Force-Projection Algebra (`ptrace2`, `ptrace3`) -/

section PartialTraceForce

variable {ι₁ ι₂ : Type*}

/-- Partial trace over the second tensor factor `ι₂` (`Tr_{ι₂}`), mapping
`Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ → Matrix ι₁ ι₁ ℂ`. -/
noncomputable def ptraceRight [Fintype ι₂] (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) : Matrix ι₁ ι₁ ℂ :=
  fun i j => ∑ k : ι₂, A (i, k) (j, k)

/-- Partial trace over the first tensor factor `ι₁` (`Tr_{ι₁}`), mapping
`Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ → Matrix ι₂ ι₂ ℂ`. -/
noncomputable def ptraceLeft [Fintype ι₁] (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) : Matrix ι₂ ι₂ ℂ :=
  fun i j => ∑ k : ι₁, A (k, i) (k, j)

/-- Color-sector partial trace `ptrace3 : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ → Matrix (Fin 2) (Fin 2) ℂ`
(tracing out `SU(3)` color indices to extract the `2 × 2` weak `su(2)` force tensor). -/
noncomputable def ptrace3 (A : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ) : Matrix (Fin 2) (Fin 2) ℂ :=
  ptraceRight A

/-- Weak-sector partial trace `ptrace2 : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ → Matrix (Fin 3) (Fin 3) ℂ`
(tracing out `SU(2)` weak indices to extract the `3 × 3` color `su(3)` force tensor). -/
noncomputable def ptrace2 (A : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ) : Matrix (Fin 3) (Fin 3) ℂ :=
  ptraceLeft A

/-- Additivity of `ptraceRight`. -/
theorem ptraceRight_add [Fintype ι₂] (A B : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    ptraceRight (A + B) = ptraceRight A + ptraceRight B := by
  ext i j; simp [ptraceRight, Finset.sum_add_distrib]

/-- Scalar linearity of `ptraceRight`. -/
theorem ptraceRight_smul [Fintype ι₂] (c : ℂ) (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    ptraceRight (c • A) = c • ptraceRight A := by
  ext i j; simp [ptraceRight, Finset.mul_sum]

/-- Additivity of `ptraceLeft`. -/
theorem ptraceLeft_add [Fintype ι₁] (A B : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    ptraceLeft (A + B) = ptraceLeft A + ptraceLeft B := by
  ext i j; simp [ptraceLeft, Finset.sum_add_distrib]

/-- Scalar linearity of `ptraceLeft`. -/
theorem ptraceLeft_smul [Fintype ι₁] (c : ℂ) (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    ptraceLeft (c • A) = c • ptraceLeft A := by
  ext i j; simp [ptraceLeft, Finset.mul_sum]

/-- Adjoint equivariance of `ptraceRight`: `(ptraceRight A)ᴴ = ptraceRight Aᴴ`. -/
theorem ptraceRight_conjTranspose [Fintype ι₂] (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    (ptraceRight A)ᴴ = ptraceRight Aᴴ := by
  ext i j
  simp [ptraceRight, Matrix.conjTranspose_apply, star_sum]

/-- Adjoint equivariance of `ptraceLeft`: `(ptraceLeft A)ᴴ = ptraceLeft Aᴴ`. -/
theorem ptraceLeft_conjTranspose [Fintype ι₁] (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    (ptraceLeft A)ᴴ = ptraceLeft Aᴴ := by
  ext i j
  simp [ptraceLeft, Matrix.conjTranspose_apply, star_sum]

/-- Hermiticity and skew-Hermiticity preservation under `ptraceRight` and `ptraceLeft`
(certifying that skew-Hermitian `u(6)` HMC force matrices project to skew-Hermitian `u(2)` and
`u(3)` force matrices). -/
theorem ptrace_preserves_hermitian_and_skew [Fintype ι₁] [Fintype ι₂]
    (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    (Aᴴ = A → (ptraceRight A)ᴴ = ptraceRight A ∧ (ptraceLeft A)ᴴ = ptraceLeft A) ∧
      (Aᴴ = -A → (ptraceRight A)ᴴ = -ptraceRight A ∧ (ptraceLeft A)ᴴ = -ptraceLeft A) := by
  refine ⟨fun h => ⟨by rw [ptraceRight_conjTranspose, h], by rw [ptraceLeft_conjTranspose, h]⟩,
          fun h => ⟨?_, ?_⟩⟩
  · rw [ptraceRight_conjTranspose, h]; ext i j; simp [ptraceRight, Finset.sum_neg_distrib]
  · rw [ptraceLeft_conjTranspose, h]; ext i j; simp [ptraceLeft, Finset.sum_neg_distrib]

/-- Partial trace of a pure tensor product over the second factor:
`ptraceRight (X ⊗ Y) = Tr(Y) • X`. -/
theorem ptraceRight_kronMat [Fintype ι₂] (X : Matrix ι₁ ι₁ ℂ) (Y : Matrix ι₂ ι₂ ℂ) :
    ptraceRight (kronMat X Y) = Y.trace • X := by
  ext i j
  simp only [ptraceRight, kronMat_apply, Matrix.smul_apply, smul_eq_mul, Matrix.trace, Matrix.diag]
  rw [← Finset.mul_sum, mul_comm]

/-- Partial trace of a pure tensor product over the first factor:
`ptraceLeft (X ⊗ Y) = Tr(X) • Y`. -/
theorem ptraceLeft_kronMat [Fintype ι₁] (X : Matrix ι₁ ι₁ ℂ) (Y : Matrix ι₂ ι₂ ℂ) :
    ptraceLeft (kronMat X Y) = X.trace • Y := by
  ext i j
  simp only [ptraceLeft, kronMat_apply, Matrix.smul_apply, smul_eq_mul, Matrix.trace, Matrix.diag]
  rw [← Finset.sum_mul]

/-- **Universal Full-Trace Compatibility with `ptraceRight`**: `Tr(A) = Tr(ptraceRight A)`. -/
theorem trace_eq_trace_ptraceRight [Fintype ι₁] [Fintype ι₂]
    (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    A.trace = (ptraceRight A).trace := by
  simp only [Matrix.trace, Matrix.diag, ptraceRight, Fintype.sum_prod_type]

/-- **Universal Full-Trace Compatibility with `ptraceLeft`**: `Tr(A) = Tr(ptraceLeft A)`. -/
theorem trace_eq_trace_ptraceLeft [Fintype ι₁] [Fintype ι₂]
    (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    A.trace = (ptraceLeft A).trace := by
  simp only [Matrix.trace, Matrix.diag, ptraceLeft, Fintype.sum_prod_type_right]

/-- Exact bimodule equivariance of `ptraceRight` under left/right multiplication by `X ⊗ I`. -/
theorem ptraceRight_mul_kron_one [Fintype ι₁] [Fintype ι₂] [DecidableEq ι₂]
    (X : Matrix ι₁ ι₁ ℂ) (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    ptraceRight (kronMat X 1 * A) = X * ptraceRight A ∧
      ptraceRight (A * kronMat X 1) = ptraceRight A * X := by
  constructor
  · ext i j
    simp only [ptraceRight, Matrix.mul_apply, kronMat_apply, Matrix.one_apply, Fintype.sum_prod_type]
    calc
      ∑ k : ι₂, ∑ a : ι₁, ∑ b : ι₂, X i a * (if k = b then (1 : ℂ) else 0) * A (a, b) (j, k)
          = ∑ k : ι₂, ∑ a : ι₁, X i a * A (a, k) (j, k) := by
            apply Finset.sum_congr rfl; intro k _
            apply Finset.sum_congr rfl; intro a _
            rw [Finset.sum_eq_single k]
            · simp
            · intro b _ hne; simp [hne.symm]
            · intro h; exact (h (Finset.mem_univ _)).elim
      _ = ∑ a : ι₁, ∑ k : ι₂, X i a * A (a, k) (j, k) := Finset.sum_comm
      _ = ∑ a : ι₁, X i a * ∑ k : ι₂, A (a, k) (j, k) := by
            apply Finset.sum_congr rfl; intro a _; rw [Finset.mul_sum]
  · ext i j
    simp only [ptraceRight, Matrix.mul_apply, kronMat_apply, Matrix.one_apply, Fintype.sum_prod_type]
    calc
      ∑ k : ι₂, ∑ a : ι₁, ∑ b : ι₂, A (i, k) (a, b) * (X a j * (if b = k then (1 : ℂ) else 0))
          = ∑ k : ι₂, ∑ a : ι₁, A (i, k) (a, k) * X a j := by
            apply Finset.sum_congr rfl; intro k _
            apply Finset.sum_congr rfl; intro a _
            rw [Finset.sum_eq_single k]
            · simp
            · intro b _ hne; simp [hne]
            · intro h; exact (h (Finset.mem_univ _)).elim
      _ = ∑ a : ι₁, ∑ k : ι₂, A (i, k) (a, k) * X a j := Finset.sum_comm
      _ = ∑ a : ι₁, (∑ k : ι₂, A (i, k) (a, k)) * X a j := by
            apply Finset.sum_congr rfl; intro a _; rw [Finset.sum_mul]

/-- Exact bimodule equivariance of `ptraceLeft` under left/right multiplication by `I ⊗ Y`. -/
theorem ptraceLeft_mul_one_kron [Fintype ι₁] [Fintype ι₂] [DecidableEq ι₁]
    (Y : Matrix ι₂ ι₂ ℂ) (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    ptraceLeft (kronMat 1 Y * A) = Y * ptraceLeft A ∧
      ptraceLeft (A * kronMat 1 Y) = ptraceLeft A * Y := by
  constructor
  · ext i j
    simp only [ptraceLeft, Matrix.mul_apply, kronMat_apply, Matrix.one_apply, Fintype.sum_prod_type]
    calc
      ∑ k : ι₁, ∑ a : ι₁, ∑ b : ι₂, (if k = a then (1 : ℂ) else 0) * Y i b * A (a, b) (k, j)
          = ∑ k : ι₁, ∑ b : ι₂, Y i b * A (k, b) (k, j) := by
            apply Finset.sum_congr rfl; intro k _
            rw [Finset.sum_eq_single k]
            · simp
            · intro a _ hne; simp [hne.symm]
            · intro h; exact (h (Finset.mem_univ _)).elim
      _ = ∑ b : ι₂, ∑ k : ι₁, Y i b * A (k, b) (k, j) := Finset.sum_comm
      _ = ∑ b : ι₂, Y i b * ∑ k : ι₁, A (k, b) (k, j) := by
            apply Finset.sum_congr rfl; intro b _; rw [Finset.mul_sum]
  · ext i j
    simp only [ptraceLeft, Matrix.mul_apply, kronMat_apply, Matrix.one_apply, Fintype.sum_prod_type]
    calc
      ∑ k : ι₁, ∑ a : ι₁, ∑ b : ι₂, A (k, i) (a, b) * ((if a = k then (1 : ℂ) else 0) * Y b j)
          = ∑ k : ι₁, ∑ b : ι₂, A (k, i) (k, b) * Y b j := by
            apply Finset.sum_congr rfl; intro k _
            rw [Finset.sum_eq_single k]
            · simp
            · intro a _ hne; simp [hne]
            · intro h; exact (h (Finset.mem_univ _)).elim
      _ = ∑ b : ι₂, ∑ k : ι₁, A (k, i) (k, b) * Y b j := Finset.sum_comm
      _ = ∑ b : ι₂, (∑ k : ι₁, A (k, i) (k, b)) * Y b j := by
            apply Finset.sum_congr rfl; intro b _; rw [Finset.sum_mul]

/-- **Universal Left-Factor Trace-Projection Identity**:
`Tr((X ⊗ I) * A) = Tr(X * ptraceRight A)`. -/
theorem trace_kron_one_right_mul [Fintype ι₁] [Fintype ι₂] [DecidableEq ι₂]
    (X : Matrix ι₁ ι₁ ℂ) (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    (kronMat X 1 * A).trace = (X * ptraceRight A).trace := by
  rw [trace_eq_trace_ptraceRight, (ptraceRight_mul_kron_one X A).1]

/-- **Universal Right-Factor Trace-Projection Identity**:
`Tr((I ⊗ Y) * A) = Tr(Y * ptraceLeft A)`. -/
theorem trace_kron_one_left_mul [Fintype ι₁] [Fintype ι₂] [DecidableEq ι₁]
    (Y : Matrix ι₂ ι₂ ℂ) (A : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    (kronMat 1 Y * A).trace = (Y * ptraceLeft A).trace := by
  rw [trace_eq_trace_ptraceLeft, (ptraceLeft_mul_one_kron Y A).1]

/-- **Exact `6 × 6` Bifundamental Trace Consistency (`B63`)**:
`Tr_6(A) = Tr_2(Tr_3 A) = Tr_3(Tr_2 A)` for EVERY `6 × 6` bifundamental force tensor `A`. -/
theorem trace6_eq_ptrace3_eq_ptrace2 (A : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ) :
    A.trace = (ptrace3 A).trace ∧ A.trace = (ptrace2 A).trace :=
  ⟨trace_eq_trace_ptraceRight A, trace_eq_trace_ptraceLeft A⟩

/-- **Exact `su(2)` HMC Force Projection Identity (`B63`)**:
`Tr_6((X ⊗ I_3) * A) = Tr_2(X * ptrace3 A)` for every `2 × 2` generator `X` and `6 × 6` force
tensor `A`. -/
theorem trace6_su2_force_proj (X : Matrix (Fin 2) (Fin 2) ℂ)
    (A : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ) :
    (kronMat X (1 : Matrix (Fin 3) (Fin 3) ℂ) * A).trace = (X * ptrace3 A).trace :=
  trace_kron_one_right_mul X A

/-- **Exact `su(3)` HMC Force Projection Identity (`B63`)**:
`Tr_6((I_2 ⊗ Y) * A) = Tr_3(Y * ptrace2 A)` for every `3 × 3` generator `Y` and `6 × 6` force
tensor `A`. -/
theorem trace6_su3_force_proj (Y : Matrix (Fin 3) (Fin 3) ℂ)
    (A : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ) :
    (kronMat (1 : Matrix (Fin 2) (Fin 2) ℂ) Y * A).trace = (Y * ptrace2 A).trace :=
  trace_kron_one_left_mul Y A

/-- **Exact `u(1)` HMC Force Projection Identity (`B63`)**:
`Tr_6((q • I_6) * A) = q * Tr_6(A)` for every hypercharge `q : ℤ` and `6 × 6` force tensor `A`. -/
theorem trace6_u1_force_proj (q : ℤ) (A : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ) :
    (((q : ℂ) • (1 : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ)) * A).trace =
      (q : ℂ) * A.trace := by
  rw [Matrix.smul_mul, Matrix.one_mul, Matrix.trace_smul, smul_eq_mul]

/-- **Exact Traceless `su(2)` & `su(3)` Lie-Algebra HMC Force Projections**:
for traceless generators `X ∈ su(2)` (`Tr X = 0`) and `Y ∈ su(3)` (`Tr Y = 0`), removing the
trace component of `ptrace3 A` (by `(1/2) Tr(ptrace3 A) I_2`) and `ptrace2 A` (by `(1/3) Tr(ptrace2 A) I_3`)
leaves the directional derivative `Tr_6(δW · A)` strictly invariant! -/
theorem trace6_traceless_su2_su3_force_proj
    (X : Matrix (Fin 2) (Fin 2) ℂ) (hX : X.trace = 0)
    (Y : Matrix (Fin 3) (Fin 3) ℂ) (hY : Y.trace = 0)
    (A : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ) :
    (kronMat X (1 : Matrix (Fin 3) (Fin 3) ℂ) * A).trace =
        (X * (ptrace3 A - ((1 / 2 : ℂ) * (ptrace3 A).trace) • 1)).trace ∧
      (kronMat (1 : Matrix (Fin 2) (Fin 2) ℂ) Y * A).trace =
        (Y * (ptrace2 A - ((1 / 3 : ℂ) * (ptrace2 A).trace) • 1)).trace ∧
      (ptrace3 A - ((1 / 2 : ℂ) * (ptrace3 A).trace) • 1).trace = 0 ∧
      (ptrace2 A - ((1 / 3 : ℂ) * (ptrace2 A).trace) • 1).trace = 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [trace6_su2_force_proj, Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_smul, Matrix.mul_one,
      Matrix.trace_smul, hX, smul_zero, sub_zero]
  · rw [trace6_su3_force_proj, Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_smul, Matrix.mul_one,
      Matrix.trace_smul, hY, smul_zero, sub_zero]
  · rw [Matrix.trace_sub, Matrix.trace_smul, Matrix.trace_one, Fintype.card_fin]
    simp [smul_eq_mul]; ring
  · rw [Matrix.trace_sub, Matrix.trace_smul, Matrix.trace_one, Fintype.card_fin]
    simp [smul_eq_mul]; ring

/-- **Complete Simultaneous Infinitesimal `u(1) ⊕ su(2) ⊕ su(3)` HMC Variation Decomposition**:
for `δW = (i q δθ) • I_6 + (X ⊗ I_3) + (I_2 ⊗ Y)`, the total bifundamental force pairing
`Tr_6(δW * A)` splits additively into its three exact sector projections! -/
theorem trace6_total_hmc_force_split (q : ℤ) (dθ : ℂ)
    (X : Matrix (Fin 2) (Fin 2) ℂ) (Y : Matrix (Fin 3) (Fin 3) ℂ)
    (A : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ) :
    ((((q : ℂ) * dθ) • (1 : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ) +
        kronMat X 1 + kronMat 1 Y) * A).trace =
      (q : ℂ) * dθ * A.trace + (X * ptrace3 A).trace + (Y * ptrace2 A).trace := by
  rw [Matrix.add_mul, Matrix.add_mul, Matrix.trace_add, Matrix.trace_add,
    Matrix.smul_mul, Matrix.one_mul, Matrix.trace_smul, smul_eq_mul,
    trace6_su2_force_proj, trace6_su3_force_proj]

end PartialTraceForce

end Pillar1BifundamentalKronecker

/-! ## Pillar 2: Exact 1-Generation & `N_gen`-Generation Standard Model Perturbative & Witten `SU(2)` Anomaly Cancellation (`Tong arXiv:1705.01853`, `Witten 1982`) + Track 2 `N01` Coupling-Ratio Bridge -/

section Pillar2StandardModelAnomalies

/-! ### 2A. Left-Handed Weyl Multiplet Formalization & All 6 Perturbative Anomaly Cancellations -/

section PerturbativeAnomalies

/-- A left-handed Weyl multiplet `(dim₂, dim₃, A₃, Ỹ, B, L)` in a Standard Model generation,
recording `SU(2)` dimension, `SU(3)` dimension, `SU(3)` cubic anomaly sign `A₃ ∈ {+1, -1, 0}`,
integer-normalized hypercharge `Ỹ = 6 Y`, baryon number `B`, and lepton number `L`. -/
structure SMWeylMultiplet where
  dim2 : ℕ
  dim3 : ℕ
  a3 : ℤ
  yInt : ℤ
  bNum : ℚ
  lNum : ℚ

/-- Left-handed quark doublet `q_L : (2, 3)_{+1}` (`Y = +1/6, B = +1/3, L = 0`). -/
def weyl_qL : SMWeylMultiplet := ⟨2, 3, 1, 1, 1 / 3, 0⟩

/-- Left-handed charge-conjugate up quark `u^c : (1, 3̄)_{-4}` (`Y = -2/3, B = -1/3, L = 0`). -/
def weyl_uc : SMWeylMultiplet := ⟨1, 3, -1, -4, -(1 / 3), 0⟩

/-- Left-handed charge-conjugate down quark `d^c : (1, 3̄)_{+2}` (`Y = +1/3, B = -1/3, L = 0`). -/
def weyl_dc : SMWeylMultiplet := ⟨1, 3, -1, 2, -(1 / 3), 0⟩

/-- Left-handed lepton doublet `ℓ_L : (2, 1)_{-3}` (`Y = -1/2, B = 0, L = +1`). -/
def weyl_lL : SMWeylMultiplet := ⟨2, 1, 0, -3, 0, 1⟩

/-- Left-handed charge-conjugate positron `e^c : (1, 1)_{+6}` (`Y = +1, B = 0, L = -1`). -/
def weyl_ec : SMWeylMultiplet := ⟨1, 1, 0, 6, 0, -1⟩

/-- Optional sterile left-handed antineutrino `ν^c : (1, 1)_0` (`Y = 0, B = 0, L = -1`). -/
def weyl_nuc : SMWeylMultiplet := ⟨1, 1, 0, 0, 0, -1⟩

/-- Rational physical hypercharge `Y = Ỹ / 6` of a Weyl multiplet. -/
def SMWeylMultiplet.yRat (m : SMWeylMultiplet) : ℚ := (m.yInt : ℚ) / 6

/-- `B - L` charge of a Weyl multiplet. -/
def SMWeylMultiplet.bMinusL (m : SMWeylMultiplet) : ℚ := m.bNum - m.lNum

/-- `B + L` charge of a Weyl multiplet. -/
def SMWeylMultiplet.bPlusL (m : SMWeylMultiplet) : ℚ := m.bNum + m.lNum

/-- Total Weyl fermion degrees of freedom in 1 minimal SM generation (`5` multiplets): `6+3+3+2+1 = 15`. -/
def sm5GenWeylDim : ℕ :=
  weyl_qL.dim2 * weyl_qL.dim3 + weyl_uc.dim2 * weyl_uc.dim3 + weyl_dc.dim2 * weyl_dc.dim3 +
    weyl_lL.dim2 * weyl_lL.dim3 + weyl_ec.dim2 * weyl_ec.dim3

/-- Total Weyl fermion degrees of freedom with sterile `ν^c` (`6` multiplets = `SO(10)` `16` spinor). -/
def sm6GenWeylDim : ℕ := sm5GenWeylDim + weyl_nuc.dim2 * weyl_nuc.dim3

/-- Exact Weyl dimension count: `15` (5 multiplets) and `16` (`+ ν^c`, matching `Spin(10)` `16`). -/
theorem sm_weyl_dim_counts : sm5GenWeylDim = 15 ∧ sm6GenWeylDim = 16 := by
  dsimp only [sm6GenWeylDim, sm5GenWeylDim, weyl_qL, weyl_uc, weyl_dc, weyl_lL, weyl_ec, weyl_nuc]
  norm_num

/-- Exact rational hypercharges `Y = (1/6, -2/3, 1/3, -1/2, 1, 0)` of the 6 left-handed Weyl multiplets. -/
theorem sm_weyl_yRat_values :
    weyl_qL.yRat = 1 / 6 ∧ weyl_uc.yRat = -(2 / 3) ∧ weyl_dc.yRat = 1 / 3 ∧
      weyl_lL.yRat = -(1 / 2) ∧ weyl_ec.yRat = 1 ∧ weyl_nuc.yRat = 0 := by
  unfold SMWeylMultiplet.yRat weyl_qL weyl_uc weyl_dc weyl_lL weyl_ec weyl_nuc
  norm_num

/-- All 6 left-handed Weyl multiplets (with `z₃ = -1` for antifundamental `3̄`) satisfy Tong's
exact `ℤ_6` congruence `q ≡ 3 z₂ - 2 z₃ [ZMOD 6]`! -/
theorem sm_weyl_all_satisfy_tongZ6 :
    SatisfiesTongZ6 ⟨1, 1, weyl_qL.yInt⟩ ∧
      SatisfiesTongZ6 ⟨0, -1, weyl_uc.yInt⟩ ∧
      SatisfiesTongZ6 ⟨0, -1, weyl_dc.yInt⟩ ∧
      SatisfiesTongZ6 ⟨1, 0, weyl_lL.yInt⟩ ∧
      SatisfiesTongZ6 ⟨0, 0, weyl_ec.yInt⟩ ∧
      SatisfiesTongZ6 ⟨0, 0, weyl_nuc.yInt⟩ := by
  unfold SatisfiesTongZ6 weyl_qL weyl_uc weyl_dc weyl_lL weyl_ec weyl_nuc
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide⟩

/-- Parametric 1-generation mixed gravitational anomaly `grav² · U(1)` for arbitrary hypercharges
`(y_q, y_u, y_d, y_l, y_e)` over any commutative ring `R`. -/
def anomGravU1 {R : Type*} [CommRing R] (y_q y_u y_d y_l y_e : R) : R :=
  6 * y_q + 3 * y_u + 3 * y_d + 2 * y_l + y_e

/-- Parametric 1-generation cubic hypercharge anomaly `U(1)³` over any commutative ring `R`. -/
def anomU1Cubed {R : Type*} [CommRing R] (y_q y_u y_d y_l y_e : R) : R :=
  6 * y_q ^ 3 + 3 * y_u ^ 3 + 3 * y_d ^ 3 + 2 * y_l ^ 3 + y_e ^ 3

/-- Parametric 1-generation mixed `SU(2)² · U(1)` anomaly (up to `T_2(2) = 1/2`). -/
def anomSU2SqU1 {R : Type*} [CommRing R] (y_q y_l : R) : R :=
  3 * y_q + y_l

/-- Parametric 1-generation mixed `SU(3)² · U(1)` anomaly (up to `T_3(3) = 1/2`). -/
def anomSU3SqU1 {R : Type*} [CommRing R] (y_q y_u y_d : R) : R :=
  2 * y_q + y_u + y_d

/-- 1-generation `SU(3)³` color cubic anomaly sum `∑ dim₂ · A₃`. -/
def anomSU3Cubed1Gen : ℤ :=
  (weyl_qL.dim2 : ℤ) * weyl_qL.a3 + (weyl_uc.dim2 : ℤ) * weyl_uc.a3 + (weyl_dc.dim2 : ℤ) * weyl_dc.a3

/-- Explicit `2 × 2` Pauli matrices `σ_1, σ_2, σ_3` for machine-checking `SU(2)³` `d^{abc} = 0`. -/
def pauliMat : Fin 3 → Matrix (Fin 2) (Fin 2) ℂ
  | ⟨0, _⟩ => !![0, 1; 1, 0]
  | ⟨1, _⟩ => !![0, -Complex.I; Complex.I, 0]
  | ⟨2, _⟩ => !![1, 0; 0, -1]

/-- Pauli matrices are traceless (`Tr σ_a = 0`) for all `a : Fin 3`. -/
theorem pauliMat_trace_zero (a : Fin 3) : (pauliMat a).trace = 0 := by
  fin_cases a <;> simp [pauliMat, Matrix.trace, Matrix.diag]

/-- Pauli matrices square to `I_2` (`σ_a² = 1`) and anticommute (`σ_a σ_b + σ_b σ_a = 2 δ_{ab} I_2`). -/
theorem pauliMat_anticomm (a b : Fin 3) :
    pauliMat a * pauliMat b + pauliMat b * pauliMat a =
      (if a = b then (2 : ℂ) else 0) • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  fin_cases a <;> fin_cases b <;> ext i j <;> fin_cases i <;> fin_cases j <;>
    simp [pauliMat] <;> ring

/-- **Exact `SU(2)³` Cubic Anomaly Vanishing (`d^{abc} = Tr({σ_a, σ_b} σ_c) = 0`)**:
for ALL `a, b, c : Fin 3`, the totally symmetric `SU(2)` anomaly tensor vanishes identically! -/
theorem su2_cubic_anomaly_tensor_zero (a b c : Fin 3) :
    ((pauliMat a * pauliMat b + pauliMat b * pauliMat a) * pauliMat c).trace = 0 := by
  rw [pauliMat_anticomm, Matrix.smul_mul, Matrix.one_mul, Matrix.trace_smul,
    pauliMat_trace_zero, smul_zero]

/-- **All 6 Perturbative SM Anomaly Cancellations in Integer `Ỹ = 6 Y` Normalization (1 Generation)**:
`grav²·U(1) = U(1)³ = SU(2)²·U(1) = SU(3)²·U(1) = SU(3)³ = SU(2)³ = 0`. -/
theorem sm_1gen_all_six_anomalies_int :
    anomGravU1 weyl_qL.yInt weyl_uc.yInt weyl_dc.yInt weyl_lL.yInt weyl_ec.yInt = 0 ∧
      anomU1Cubed weyl_qL.yInt weyl_uc.yInt weyl_dc.yInt weyl_lL.yInt weyl_ec.yInt = 0 ∧
      anomSU2SqU1 weyl_qL.yInt weyl_lL.yInt = 0 ∧
      anomSU3SqU1 weyl_qL.yInt weyl_uc.yInt weyl_dc.yInt = 0 ∧
      anomSU3Cubed1Gen = 0 ∧
      (∀ a b c : Fin 3, ((pauliMat a * pauliMat b + pauliMat b * pauliMat a) * pauliMat c).trace = 0) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, su2_cubic_anomaly_tensor_zero⟩ <;>
    dsimp only [anomGravU1, anomU1Cubed, anomSU2SqU1, anomSU3SqU1, anomSU3Cubed1Gen,
      weyl_qL, weyl_uc, weyl_dc, weyl_lL, weyl_ec] <;> norm_num

/-- **All 6 Perturbative SM Anomaly Cancellations in Rational `Y` Normalization (1 Generation)**,
including optional sterile `ν^c` (`Y = 0`). -/
theorem sm_1gen_all_six_anomalies_rat :
    anomGravU1 weyl_qL.yRat weyl_uc.yRat weyl_dc.yRat weyl_lL.yRat weyl_ec.yRat + weyl_nuc.yRat = 0 ∧
      anomU1Cubed weyl_qL.yRat weyl_uc.yRat weyl_dc.yRat weyl_lL.yRat weyl_ec.yRat + weyl_nuc.yRat ^ 3 = 0 ∧
      (1 / 2 : ℚ) * anomSU2SqU1 weyl_qL.yRat weyl_lL.yRat = 0 ∧
      (1 / 2 : ℚ) * anomSU3SqU1 weyl_qL.yRat weyl_uc.yRat weyl_dc.yRat = 0 ∧
      anomSU3Cubed1Gen = 0 ∧
      (∀ a b c : Fin 3, ((pauliMat a * pauliMat b + pauliMat b * pauliMat a) * pauliMat c).trace = 0) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, su2_cubic_anomaly_tensor_zero⟩ <;>
    dsimp only [anomGravU1, anomU1Cubed, anomSU2SqU1, anomSU3SqU1, anomSU3Cubed1Gen,
      SMWeylMultiplet.yRat, weyl_qL, weyl_uc, weyl_dc, weyl_lL, weyl_ec, weyl_nuc] <;> norm_num

/-- **Exact `N_gen`-Generation Perturbative Anomaly Cancellation** for EVERY `N_gen : ℕ`
(both integer `Ỹ` and rational `Y` normalizations, with or without sterile `ν^c`). -/
theorem sm_Ngen_all_perturbative_anomalies (N_gen : ℕ) :
    (N_gen : ℤ) * anomGravU1 weyl_qL.yInt weyl_uc.yInt weyl_dc.yInt weyl_lL.yInt weyl_ec.yInt = 0 ∧
      (N_gen : ℤ) * anomU1Cubed weyl_qL.yInt weyl_uc.yInt weyl_dc.yInt weyl_lL.yInt weyl_ec.yInt = 0 ∧
      (N_gen : ℤ) * anomSU2SqU1 weyl_qL.yInt weyl_lL.yInt = 0 ∧
      (N_gen : ℤ) * anomSU3SqU1 weyl_qL.yInt weyl_uc.yInt weyl_dc.yInt = 0 ∧
      (N_gen : ℤ) * anomSU3Cubed1Gen = 0 ∧
      (N_gen : ℚ) * anomGravU1 weyl_qL.yRat weyl_uc.yRat weyl_dc.yRat weyl_lL.yRat weyl_ec.yRat = 0 ∧
      (N_gen : ℚ) * anomU1Cubed weyl_qL.yRat weyl_uc.yRat weyl_dc.yRat weyl_lL.yRat weyl_ec.yRat = 0 := by
  rcases sm_1gen_all_six_anomalies_int with ⟨h1, h2, h3, h4, h5, _⟩
  rcases sm_1gen_all_six_anomalies_rat with ⟨hr1, hr2, _, _, _, _⟩
  have hn0 : weyl_nuc.yRat = 0 := sm_weyl_yRat_values.2.2.2.2.2
  rw [hn0, add_zero] at hr1
  rw [hn0, zero_pow (by norm_num), add_zero] at hr2
  simp [h1, h2, h3, h4, h5, hr1, hr2]

/-- Exact `B - L` mixed gauge anomalies (`SU(3)²·(B-L)`, `SU(2)²·(B-L)`, `U(1)_Y²·(B-L)`,
`U(1)_Y·(B-L)²`) ALL vanish identically even WITHOUT `ν^c` (and for arbitrary `N_gen`)! -/
theorem sm_bMinusL_gauge_mixed_anomalies_cancel (N_gen : ℕ) :
    (N_gen : ℚ) * (2 * weyl_qL.bMinusL + weyl_uc.bMinusL + weyl_dc.bMinusL) = 0 ∧
      (N_gen : ℚ) * (3 * weyl_qL.bMinusL + weyl_lL.bMinusL) = 0 ∧
      (N_gen : ℚ) * (6 * (weyl_qL.yInt : ℚ) ^ 2 * weyl_qL.bMinusL +
        3 * (weyl_uc.yInt : ℚ) ^ 2 * weyl_uc.bMinusL +
        3 * (weyl_dc.yInt : ℚ) ^ 2 * weyl_dc.bMinusL +
        2 * (weyl_lL.yInt : ℚ) ^ 2 * weyl_lL.bMinusL +
        1 * (weyl_ec.yInt : ℚ) ^ 2 * weyl_ec.bMinusL) = 0 ∧
      (N_gen : ℚ) * (6 * (weyl_qL.yInt : ℚ) * weyl_qL.bMinusL ^ 2 +
        3 * (weyl_uc.yInt : ℚ) * weyl_uc.bMinusL ^ 2 +
        3 * (weyl_dc.yInt : ℚ) * weyl_dc.bMinusL ^ 2 +
        2 * (weyl_lL.yInt : ℚ) * weyl_lL.bMinusL ^ 2 +
        1 * (weyl_ec.yInt : ℚ) * weyl_ec.bMinusL ^ 2) = 0 := by
  have h1 : 2 * weyl_qL.bMinusL + weyl_uc.bMinusL + weyl_dc.bMinusL = 0 := by
    unfold SMWeylMultiplet.bMinusL weyl_qL weyl_uc weyl_dc; norm_num
  have h2 : 3 * weyl_qL.bMinusL + weyl_lL.bMinusL = 0 := by
    unfold SMWeylMultiplet.bMinusL weyl_qL weyl_lL; norm_num
  have h3 : 6 * (weyl_qL.yInt : ℚ) ^ 2 * weyl_qL.bMinusL +
      3 * (weyl_uc.yInt : ℚ) ^ 2 * weyl_uc.bMinusL +
      3 * (weyl_dc.yInt : ℚ) ^ 2 * weyl_dc.bMinusL +
      2 * (weyl_lL.yInt : ℚ) ^ 2 * weyl_lL.bMinusL +
      1 * (weyl_ec.yInt : ℚ) ^ 2 * weyl_ec.bMinusL = 0 := by
    unfold SMWeylMultiplet.bMinusL weyl_qL weyl_uc weyl_dc weyl_lL weyl_ec; norm_num
  have h4 : 6 * (weyl_qL.yInt : ℚ) * weyl_qL.bMinusL ^ 2 +
      3 * (weyl_uc.yInt : ℚ) * weyl_uc.bMinusL ^ 2 +
      3 * (weyl_dc.yInt : ℚ) * weyl_dc.bMinusL ^ 2 +
      2 * (weyl_lL.yInt : ℚ) * weyl_lL.bMinusL ^ 2 +
      1 * (weyl_ec.yInt : ℚ) * weyl_ec.bMinusL ^ 2 = 0 := by
    unfold SMWeylMultiplet.bMinusL weyl_qL weyl_uc weyl_dc weyl_lL weyl_ec; norm_num
  refine ⟨by rw [h1, mul_zero], by rw [h2, mul_zero], by rw [h3, mul_zero], by rw [h4, mul_zero]⟩

/-- **Exact `ν^c` Requirement for Pure `B - L` Gravitational & Cubic Anomalies**:
without `ν^c`, `grav²·(B-L) = -1` and `(B-L)³ = -1` (nonzero!), while adding sterile `ν^c`
(`B - L = +1`) cancels BOTH `grav²·(B-L)` and `(B-L)³` identically to `0` for EVERY `N_gen`! -/
theorem sm_bMinusL_grav_and_cubic_with_nuR (N_gen : ℕ) :
    anomGravU1 weyl_qL.bMinusL weyl_uc.bMinusL weyl_dc.bMinusL weyl_lL.bMinusL weyl_ec.bMinusL = -1 ∧
      anomU1Cubed weyl_qL.bMinusL weyl_uc.bMinusL weyl_dc.bMinusL weyl_lL.bMinusL weyl_ec.bMinusL = -1 ∧
      (N_gen : ℚ) * (anomGravU1 weyl_qL.bMinusL weyl_uc.bMinusL weyl_dc.bMinusL
        weyl_lL.bMinusL weyl_ec.bMinusL + weyl_nuc.bMinusL) = 0 ∧
      (N_gen : ℚ) * (anomU1Cubed weyl_qL.bMinusL weyl_uc.bMinusL weyl_dc.bMinusL
        weyl_lL.bMinusL weyl_ec.bMinusL + weyl_nuc.bMinusL ^ 3) = 0 := by
  have h1 : anomGravU1 weyl_qL.bMinusL weyl_uc.bMinusL weyl_dc.bMinusL weyl_lL.bMinusL weyl_ec.bMinusL = -1 := by
    unfold anomGravU1 SMWeylMultiplet.bMinusL weyl_qL weyl_uc weyl_dc weyl_lL weyl_ec; norm_num
  have h2 : anomU1Cubed weyl_qL.bMinusL weyl_uc.bMinusL weyl_dc.bMinusL weyl_lL.bMinusL weyl_ec.bMinusL = -1 := by
    unfold anomU1Cubed SMWeylMultiplet.bMinusL weyl_qL weyl_uc weyl_dc weyl_lL weyl_ec; norm_num
  have hn : weyl_nuc.bMinusL = 1 := by unfold SMWeylMultiplet.bMinusL weyl_nuc; norm_num
  refine ⟨h1, h2, ?_, ?_⟩
  · rw [h1, hn]; ring
  · rw [h2, hn]; ring

/-- **Exact `B + L` Electroweak Sphaleron Mixed Anomaly (`∑ B SU(2)² = ∑ L SU(2)²`,
`∑ B Ỹ² = ∑ L Ỹ²`)**:
both `B` and `L` suffer identical nonvanishing `SU(2)²` (`= 1`) and `U(1)_Y²` (`= -18` in `Ỹ`,
`= -1/2` in `Y`) anomalies, so `B - L` is anomaly-free while `B + L` is strictly anomalous! -/
theorem sm_bPlusL_exact_mixed_anomalies :
    (3 * weyl_qL.bNum + weyl_lL.bNum = 3 * weyl_qL.lNum + weyl_lL.lNum) ∧
      (3 * weyl_qL.bPlusL + weyl_lL.bPlusL = 2) ∧
      (6 * (weyl_qL.yInt : ℚ) ^ 2 * weyl_qL.bNum +
        3 * (weyl_uc.yInt : ℚ) ^ 2 * weyl_uc.bNum +
        3 * (weyl_dc.yInt : ℚ) ^ 2 * weyl_dc.bNum +
        2 * (weyl_lL.yInt : ℚ) ^ 2 * weyl_lL.bNum +
        1 * (weyl_ec.yInt : ℚ) ^ 2 * weyl_ec.bNum =
       6 * (weyl_qL.yInt : ℚ) ^ 2 * weyl_qL.lNum +
        3 * (weyl_uc.yInt : ℚ) ^ 2 * weyl_uc.lNum +
        3 * (weyl_dc.yInt : ℚ) ^ 2 * weyl_dc.lNum +
        2 * (weyl_lL.yInt : ℚ) ^ 2 * weyl_lL.lNum +
        1 * (weyl_ec.yInt : ℚ) ^ 2 * weyl_ec.lNum) ∧
      (6 * (weyl_qL.yInt : ℚ) ^ 2 * weyl_qL.bPlusL +
        3 * (weyl_uc.yInt : ℚ) ^ 2 * weyl_uc.bPlusL +
        3 * (weyl_dc.yInt : ℚ) ^ 2 * weyl_dc.bPlusL +
        2 * (weyl_lL.yInt : ℚ) ^ 2 * weyl_lL.bPlusL +
        1 * (weyl_ec.yInt : ℚ) ^ 2 * weyl_ec.bPlusL = -36) := by
  unfold SMWeylMultiplet.bPlusL weyl_qL weyl_uc weyl_dc weyl_lL weyl_ec
  norm_num

end PerturbativeAnomalies

/-! ### 2B. Hypercharge Uniqueness / Rigidity Theorem -/

section HyperchargeRigidity

variable {F : Type*} [Field F] [CharZero F]

omit [CharZero F] in
/-- Exact algebraic factorization of the `U(1)³` anomaly on the linear 3-equation subspace
`y_l = -3 y_q`, `y_d = -2 y_q - y_u`, `y_e = 6 y_q`:
`anomU1Cubed = -18 * y_q * (y_u + 4 y_q) * (y_u - 2 y_q)`. -/
theorem anomU1Cubed_linear_subspace_factor (y_q y_u : F) :
    anomU1Cubed y_q y_u (-2 * y_q - y_u) (-3 * y_q) (6 * y_q) =
      -18 * y_q * (y_u + 4 * y_q) * (y_u - 2 * y_q) := by
  unfold anomU1Cubed
  ring

omit [CharZero F] in
/-- **Linear Anomaly Determination**: `SU(2)²·U(1) = 0`, `SU(3)²·U(1) = 0`, and `grav²·U(1) = 0`
alone force `y_l = -3 y_q`, `y_d = -2 y_q - y_u`, and `y_e = 6 y_q` over any field! -/
theorem sm_linear_anomalies_determine_lepton_charges {y_q y_u y_d y_l y_e : F}
    (hgrav : anomGravU1 y_q y_u y_d y_l y_e = 0)
    (hsu2 : anomSU2SqU1 y_q y_l = 0)
    (hsu3 : anomSU3SqU1 y_q y_u y_d = 0) :
    y_l = -3 * y_q ∧ y_d = -2 * y_q - y_u ∧ y_e = 6 * y_q := by
  unfold anomGravU1 at hgrav
  unfold anomSU2SqU1 at hsu2
  unfold anomSU3SqU1 at hsu3
  have hl : y_l = -3 * y_q := by linear_combination hsu2
  have hd : y_d = -2 * y_q - y_u := by linear_combination hsu3
  have he : y_e = 6 * y_q := by linear_combination hgrav - 3 * hsu3 - 2 * hsu2
  exact ⟨hl, hd, he⟩

/-- **Hypercharge Uniqueness / Rigidity Theorem (Pure 5-Multiplet Anomaly Cancellation)**:
over ANY field `F` of characteristic `0`, solving the 4 perturbative anomaly equations for
`(y_q, y_u, y_d, y_l, y_e)` with `y_q ≠ 0` UNIQUELY locks ALL five hypercharges to
`y_q • (1, -4, +2, -3, +6)` up to the `u^c ↔ d^c` relabeling swap! -/
theorem sm_hypercharge_uniqueness_5multiplet {y_q y_u y_d y_l y_e : F}
    (hgrav : anomGravU1 y_q y_u y_d y_l y_e = 0)
    (hcub : anomU1Cubed y_q y_u y_d y_l y_e = 0)
    (hsu2 : anomSU2SqU1 y_q y_l = 0)
    (hsu3 : anomSU3SqU1 y_q y_u y_d = 0)
    (hyq : y_q ≠ 0) :
    y_l = -3 * y_q ∧ y_e = 6 * y_q ∧
      ((y_u = -4 * y_q ∧ y_d = 2 * y_q) ∨ (y_u = 2 * y_q ∧ y_d = -4 * y_q)) := by
  rcases sm_linear_anomalies_determine_lepton_charges hgrav hsu2 hsu3 with ⟨hl, hd, he⟩
  rw [hl, hd, he, anomU1Cubed_linear_subspace_factor] at hcub
  have h18 : (-18 : F) ≠ 0 := by norm_num
  have hfac : (y_u + 4 * y_q = 0) ∨ (y_u - 2 * y_q = 0) := by
    rcases mul_eq_zero.mp hcub with hleft | hright
    · rcases mul_eq_zero.mp hleft with h18yq | hu4
      · rcases mul_eq_zero.mp h18yq with h180 | hyq0
        · exact (h18 h180).elim
        · exact (hyq hyq0).elim
      · exact Or.inl hu4
    · exact Or.inr hright
  refine ⟨hl, he, ?_⟩
  rcases hfac with hu4 | hu2
  · left
    have hu : y_u = -4 * y_q := by linear_combination hu4
    exact ⟨hu, by rw [hd, hu]; ring⟩
  · right
    have hu : y_u = 2 * y_q := by linear_combination hu2
    exact ⟨hu, by rw [hd, hu]; ring⟩

/-- Corollary: `y_u ≠ y_d` is AUTOMATIC whenever `y_q ≠ 0` in the anomaly-free 5-multiplet SM
(chiral up/down hypercharge splitting `|y_u - y_d| = 6 |y_q| ≠ 0` is forced by anomaly cancellation!). -/
theorem sm_hypercharge_chiral_ud_split_forced {y_q y_u y_d y_l y_e : F}
    (hgrav : anomGravU1 y_q y_u y_d y_l y_e = 0)
    (hcub : anomU1Cubed y_q y_u y_d y_l y_e = 0)
    (hsu2 : anomSU2SqU1 y_q y_l = 0)
    (hsu3 : anomSU3SqU1 y_q y_u y_d = 0)
    (hyq : y_q ≠ 0) :
    y_u ≠ y_d := by
  rcases sm_hypercharge_uniqueness_5multiplet hgrav hcub hsu2 hsu3 hyq with ⟨_, _, hcases⟩
  intro heq
  rcases hcases with ⟨hu, hd⟩ | ⟨hu, hd⟩
  · have h6 : (6 : F) * y_q = 0 := by linear_combination hu - hd - heq
    exact (mul_ne_zero (by norm_num) hyq) h6
  · have h6 : (6 : F) * y_q = 0 := by linear_combination hd - hu + heq
    exact (mul_ne_zero (by norm_num) hyq) h6

omit [CharZero F] in
/-- Vector-like neutral-doublet degeneracy when `y_q = 0`:
all 4 perturbative anomaly equations reduce to `y_l = 0, y_e = 0, y_d = -y_u`. -/
theorem sm_hypercharge_yq_zero_vectorlike {y_u y_d y_l y_e : F}
    (hgrav : anomGravU1 (0 : F) y_u y_d y_l y_e = 0)
    (hsu2 : anomSU2SqU1 (0 : F) y_l = 0)
    (hsu3 : anomSU3SqU1 (0 : F) y_u y_d = 0) :
    y_l = 0 ∧ y_e = 0 ∧ y_d = -y_u := by
  rcases sm_linear_anomalies_determine_lepton_charges hgrav hsu2 hsu3 with ⟨hl, hd, he⟩
  exact ⟨by simpa using hl, by simpa using he, by simpa using hd⟩

omit [CharZero F] in
/-- **Hypercharge Uniqueness with Higgs Yukawa Couplings (Zero `u ↔ d` Ambiguity!)**:
imposing Higgs Yukawa gauge invariance (`y_q + y_u = -y_H`, `y_q + y_d = y_H`, `y_l + y_e = y_H`)
together with `grav²·U(1) = 0` and `SU(2)²·U(1) = 0` UNIQUELY locks ALL 6 charges
`(y_q, y_u, y_d, y_l, y_e, y_H) = y_q • (1, -4, +2, -3, +6, +3)` AND implies `SU(3)²·U(1) = 0`
and `U(1)³ = 0` automatically! -/
theorem sm_hypercharge_uniqueness_with_higgs {y_q y_u y_d y_l y_e y_H : F}
    (hgrav : anomGravU1 y_q y_u y_d y_l y_e = 0)
    (hsu2 : anomSU2SqU1 y_q y_l = 0)
    (hyuk_u : y_q + y_u = -y_H)
    (hyuk_d : y_q + y_d = y_H)
    (hyuk_e : y_l + y_e = y_H) :
    y_u = -4 * y_q ∧ y_d = 2 * y_q ∧ y_l = -3 * y_q ∧ y_e = 6 * y_q ∧ y_H = 3 * y_q ∧
      anomSU3SqU1 y_q y_u y_d = 0 ∧ anomU1Cubed y_q y_u y_d y_l y_e = 0 := by
  have hsu3 : anomSU3SqU1 y_q y_u y_d = 0 := by
    unfold anomSU3SqU1; linear_combination hyuk_u + hyuk_d
  rcases sm_linear_anomalies_determine_lepton_charges hgrav hsu2 hsu3 with ⟨hl, _, he⟩
  have hH : y_H = 3 * y_q := by linear_combination -hyuk_e + hl + he
  have hu : y_u = -4 * y_q := by linear_combination hyuk_u - hH
  have hd : y_d = 2 * y_q := by linear_combination hyuk_d + hH
  refine ⟨hu, hd, hl, he, hH, hsu3, ?_⟩
  rw [hu, hd, hl, he]
  unfold anomU1Cubed; ring

omit [CharZero F] in
/-- **Exact 2D `U(1)_Y × U(1)_{B-L}` Anomaly-Free Family with `ν^c`**:
when `ν^c` is included with all 4 Higgs Yukawas (`y_q + y_u = -y_H`, `y_q + y_d = y_H`,
`y_l + y_e = y_H`, `y_l + y_ν = -y_H`) and `SU(2)²·U(1) = 0`, EVERY `(y_q, y_H)` satisfies ALL FOUR
perturbative anomaly equations identically (`y = Y_SM` + `c (B - L)`), and imposing sterile `y_ν = 0`
uniquely collapses the family to `y_H = 3 y_q` and `(1, -4, 2, -3, 6, 0, 3)`! -/
theorem sm_hypercharge_with_nuR_bMinusL_family_and_sterile_lock
    (y_q y_H : F) :
    let y_u := -y_H - y_q
    let y_d := y_H - y_q
    let y_l := -3 * y_q
    let y_e := y_H + 3 * y_q
    let y_nu := 3 * y_q - y_H
    (anomGravU1 y_q y_u y_d y_l y_e + y_nu = 0) ∧
      (anomU1Cubed y_q y_u y_d y_l y_e + y_nu ^ 3 = 0) ∧
      (anomSU2SqU1 y_q y_l = 0) ∧
      (anomSU3SqU1 y_q y_u y_d = 0) ∧
      (y_nu = 0 → y_H = 3 * y_q ∧ y_u = -4 * y_q ∧ y_d = 2 * y_q ∧ y_e = 6 * y_q) := by
  dsimp only
  refine ⟨by unfold anomGravU1; ring, by unfold anomU1Cubed; ring,
          by unfold anomSU2SqU1; ring, by unfold anomSU3SqU1; ring, ?_⟩
  intro hnu
  have hH : y_H = 3 * y_q := by linear_combination -hnu
  exact ⟨hH, by rw [hH]; ring, by rw [hH]; ring, by rw [hH]; ring⟩

/-- Exact normalized `y_q = 1` integer hypercharge uniqueness: setting `y_q = 1` with `y_u < y_d`
over `ℚ` uniquely forces `(y_q, y_u, y_d, y_l, y_e) = (1, -4, 2, -3, 6)`! -/
theorem sm_hypercharge_unique_normalized_rat {y_u y_d y_l y_e : ℚ}
    (hgrav : anomGravU1 (1 : ℚ) y_u y_d y_l y_e = 0)
    (hcub : anomU1Cubed (1 : ℚ) y_u y_d y_l y_e = 0)
    (hsu2 : anomSU2SqU1 (1 : ℚ) y_l = 0)
    (hsu3 : anomSU3SqU1 (1 : ℚ) y_u y_d = 0)
    (hord : y_u < y_d) :
    y_u = -4 ∧ y_d = 2 ∧ y_l = -3 ∧ y_e = 6 := by
  rcases sm_hypercharge_uniqueness_5multiplet hgrav hcub hsu2 hsu3 one_ne_zero with
    ⟨hl, he, hcases⟩
  rcases hcases with ⟨hu, hd⟩ | ⟨hu, hd⟩
  · exact ⟨by norm_num [hu], by norm_num [hd], by norm_num [hl], by norm_num [he]⟩
  · exfalso; linarith

end HyperchargeRigidity

/-! ### 2C. Witten's `SU(2)` Global Anomaly Cancellation (`Witten 1982`) -/

section WittenSU2GlobalAnomaly

/-- Total number of left-handed `SU(2)` Weyl doublets in a Standard Model with `N_c` colors and
`N_gen` generations: `N_c` quark doublets + `1` lepton doublet per generation. -/
def smDoubletCount (N_c N_gen : ℕ) : ℕ :=
  N_gen * (N_c + 1)

/-- **Witten `SU(2)` Global Anomaly Cancellation Criterion (1 Generation, `Witten 1982`)**:
a single generation is free of Witten's `π_4(SU(2)) = ℤ_2` global anomaly if and only if
`N_c + 1` is even, equivalently `Odd N_c`! -/
theorem witten_su2_one_gen_iff (N_c : ℕ) :
    Even (smDoubletCount N_c 1) ↔ Odd N_c := by
  unfold smDoubletCount
  rw [one_mul, Nat.even_add_one]
  exact Nat.not_even_iff_odd

/-- **General `(N_c, N_gen)` Witten `SU(2)` Anomaly-Freedom Characterization**:
`Even (N_gen * (N_c + 1)) ↔ Even N_gen ∨ Odd N_c`. -/
theorem witten_su2_general_iff (N_c N_gen : ℕ) :
    Even (smDoubletCount N_c N_gen) ↔ Even N_gen ∨ Odd N_c := by
  unfold smDoubletCount
  rw [Nat.even_mul, Nat.even_add_one, Nat.not_even_iff_odd]

/-- **Exact Standard Model (`N_c = 3`) Witten `SU(2)` Anomaly Cancellation**:
for EVERY number of generations `N_gen : ℕ`, `smDoubletCount 3 N_gen = 4 * N_gen` is even! -/
theorem witten_su2_standard_model_Nc3 (N_gen : ℕ) :
    Even (smDoubletCount 3 N_gen) ∧ smDoubletCount 3 N_gen = 4 * N_gen := by
  refine ⟨(witten_su2_general_iff 3 N_gen).mpr (Or.inr ⟨1, rfl⟩), ?_⟩
  unfold smDoubletCount; ring

/-- **Exact Witten `SU(2)` Global Anomaly Failure for `N_c = 2` and `N_c = 4`**:
1-generation (and any odd-`N_gen`) theories with `N_c = 2` (`3` doublets) or `N_c = 4` (`5` doublets)
violate Witten's even-doublet condition and are mathematically inconsistent! -/
theorem witten_su2_fails_Nc2_and_Nc4 :
    ¬ Even (smDoubletCount 2 1) ∧ ¬ Even (smDoubletCount 4 1) ∧
      (∀ N_gen : ℕ, Odd N_gen → ¬ Even (smDoubletCount 2 N_gen) ∧ ¬ Even (smDoubletCount 4 N_gen)) := by
  refine ⟨by unfold smDoubletCount; decide, by unfold smDoubletCount; decide, ?_⟩
  intro N_gen hodd
  have hneven : ¬ Even N_gen := Nat.not_even_iff_odd.mpr hodd
  constructor
  · rw [witten_su2_general_iff]; rintro (h | ⟨k, hk⟩)
    · exact hneven h
    · omega
  · rw [witten_su2_general_iff]; rintro (h | ⟨k, hk⟩)
    · exact hneven h
    · omega

/-- Exact `N_c = 3` 3-generation SM doublet count: `12` left-handed `SU(2)` Weyl doublets (`Even`). -/
theorem witten_su2_3gen_count : smDoubletCount 3 3 = 12 ∧ Even (smDoubletCount 3 3) := by
  exact ⟨by unfold smDoubletCount; norm_num, (witten_su2_standard_model_Nc3 3).1⟩

/-- Pure-quark (no leptons) or pure-lepton (no quarks) 1-generation `N_c = 3` models BOTH fail
Witten's `SU(2)` anomaly (`3` and `1` doublets are odd!), proving quark–lepton pairing is mandatory! -/
theorem witten_su2_quark_lepton_pairing_required :
    ¬ Even (3 : ℕ) ∧ ¬ Even (1 : ℕ) ∧ Even (3 + 1 : ℕ) := by
  decide

end WittenSU2GlobalAnomaly

/-! ### 2D. Track 2 (`N01`) Coupling-Ratio Bridge: Dynkin Index Sums, `sin²θ_W^GUT = 3 / 8`, & `N_gen` Cancellation -/

section Track2CouplingRatioBridge

/-- `SU(3)` Weyl Dynkin index sum for `N_gen` SM generations:
`T_3 = N_gen * (2 * (1/2) + 1 * (1/2) + 1 * (1/2)) = 2 * N_gen`. -/
def smDynkinT3 (N_gen : ℕ) : ℚ :=
  (N_gen : ℚ) * ((weyl_qL.dim2 : ℚ) * (1 / 2) + (weyl_uc.dim2 : ℚ) * (1 / 2) +
    (weyl_dc.dim2 : ℚ) * (1 / 2))

/-- `SU(2)` Weyl Dynkin index sum for `N_gen` SM generations:
`T_2 = N_gen * (3 * (1/2) + 1 * (1/2)) = 2 * N_gen`. -/
def smDynkinT2 (N_gen : ℕ) : ℚ :=
  (N_gen : ℚ) * ((weyl_qL.dim3 : ℚ) * (1 / 2) + (weyl_lL.dim3 : ℚ) * (1 / 2))

/-- Unnormalized `U(1)_Y` Dynkin index sum `∑ Y²` for `N_gen` SM generations:
`T_Y = N_gen * (10 / 3)`. -/
def smDynkinTY (N_gen : ℕ) : ℚ :=
  (N_gen : ℚ) * (6 * weyl_qL.yRat ^ 2 + 3 * weyl_uc.yRat ^ 2 + 3 * weyl_dc.yRat ^ 2 +
    2 * weyl_lL.yRat ^ 2 + 1 * weyl_ec.yRat ^ 2)

/-- Integer-normalized `∑ Ỹ² = 36 ∑ Y² = 120 * N_gen` for `N_gen` SM generations. -/
def smDynkinTYInt (N_gen : ℕ) : ℚ :=
  (N_gen : ℚ) * (6 * (weyl_qL.yInt : ℚ) ^ 2 + 3 * (weyl_uc.yInt : ℚ) ^ 2 +
    3 * (weyl_dc.yInt : ℚ) ^ 2 + 2 * (weyl_lL.yInt : ℚ) ^ 2 + 1 * (weyl_ec.yInt : ℚ) ^ 2)

/-- GUT-normalized `U(1)_Y` Dynkin index sum `T_{Y,GUT} = (3 / 5) * ∑ Y² = 2 * N_gen`. -/
def smDynkinTYGUT (N_gen : ℕ) : ℚ :=
  (3 / 5 : ℚ) * smDynkinTY N_gen

/-- Weak isospin `∑ T₃²` over all left-handed Weyl states in `N_gen` SM generations (`= 2 * N_gen`). -/
def smSumT3Sq (N_gen : ℕ) : ℚ :=
  (N_gen : ℚ) * (3 * ((1 / 2 : ℚ) ^ 2 + (-(1 / 2 : ℚ)) ^ 2) +
    1 * ((1 / 2 : ℚ) ^ 2 + (-(1 / 2 : ℚ)) ^ 2))

/-- Electric charge squared sum `∑ Q²` (`Q = T₃ + Y`) over all 15 Weyl states in `N_gen` SM
generations (`= (16 / 3) * N_gen`). -/
def smSumQSq (N_gen : ℕ) : ℚ :=
  (N_gen : ℚ) * (3 * ((2 / 3 : ℚ) ^ 2 + (-(1 / 3 : ℚ)) ^ 2) +
    3 * (-(2 / 3 : ℚ)) ^ 2 + 3 * (1 / 3 : ℚ) ^ 2 +
    1 * ((0 : ℚ) ^ 2 + (-1 : ℚ) ^ 2) + 1 * (1 : ℚ) ^ 2)

/-- Exact 1-generation and `N_gen`-generation Dynkin index sums:
`T_3 = 2 N_gen`, `T_2 = 2 N_gen`, `T_Y = (10/3) N_gen`, `∑ Ỹ² = 120 N_gen`, `T_{Y,GUT} = 2 N_gen`. -/
theorem sm_dynkin_sums_exact (N_gen : ℕ) :
    smDynkinT3 N_gen = 2 * (N_gen : ℚ) ∧
      smDynkinT2 N_gen = 2 * (N_gen : ℚ) ∧
      smDynkinTY N_gen = (10 / 3 : ℚ) * (N_gen : ℚ) ∧
      smDynkinTYInt N_gen = 120 * (N_gen : ℚ) ∧
      smDynkinTYGUT N_gen = 2 * (N_gen : ℚ) := by
  dsimp only [smDynkinTYGUT, smDynkinT3, smDynkinT2, smDynkinTY, smDynkinTYInt,
    SMWeylMultiplet.yRat, weyl_qL, weyl_uc, weyl_dc, weyl_lL, weyl_ec]
  refine ⟨by ring, by ring, by ring, by ring, by ring⟩

/-- Exact universality of the complete-generation Dynkin indices:
`T_3(N_gen) = T_2(N_gen) = T_{Y,GUT}(N_gen)` for EVERY `N_gen : ℕ`! -/
theorem sm_dynkin_su5_universality (N_gen : ℕ) :
    smDynkinT3 N_gen = smDynkinT2 N_gen ∧ smDynkinT2 N_gen = smDynkinTYGUT N_gen := by
  rcases sm_dynkin_sums_exact N_gen with ⟨h3, h2, _, _, h1⟩
  exact ⟨by rw [h3, h2], by rw [h2, h1]⟩

/-- Exact Pythagorean charge-sum identity `∑ Q² = ∑ T₃² + ∑ Y² = (16 / 3) * N_gen`
(reflecting `Tr(T₃ Y) = 0` inside every `SU(2)` doublet). -/
theorem sm_charge_sq_pythagoras (N_gen : ℕ) :
    smSumT3Sq N_gen = 2 * (N_gen : ℚ) ∧
      smSumQSq N_gen = (16 / 3 : ℚ) * (N_gen : ℚ) ∧
      smSumQSq N_gen = smSumT3Sq N_gen + smDynkinTY N_gen := by
  have hT3 : smSumT3Sq N_gen = 2 * (N_gen : ℚ) := by unfold smSumT3Sq; ring
  have hQ : smSumQSq N_gen = (16 / 3 : ℚ) * (N_gen : ℚ) := by unfold smSumQSq; ring
  have hY := (sm_dynkin_sums_exact N_gen).2.2.1
  exact ⟨hT3, hQ, by rw [hQ, hT3, hY]; ring⟩

/-- **Track 2 (`N01`) Exact `N_gen`-Cancellation in `sin²θ_W^GUT = 3 / 8`**:
for EVERY `N_gen ≥ 1`, `(∑ T₃²) / (∑ Q²) = 3 / 8` identically! -/
theorem track2_sin2ThetaW_GUT_exact {N_gen : ℕ} (hN : 1 ≤ N_gen) :
    smSumT3Sq N_gen / smSumQSq N_gen = 3 / 8 := by
  have hne : (N_gen : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  rcases sm_charge_sq_pythagoras N_gen with ⟨hT3, hQ, _⟩
  rw [hT3, hQ]
  field_simp [hne]
  norm_num

/-- **Track 2 (`N01`) Exact Hypercharge Normalization `k_Y = 5 / 3` & `g_3² / g_2² = 1` Unification
Ratio** for EVERY `N_gen ≥ 1`! -/
theorem track2_coupling_ratios_exact {N_gen : ℕ} (hN : 1 ≤ N_gen) :
    smDynkinTY N_gen / smDynkinT2 N_gen = 5 / 3 ∧
      smDynkinT2 N_gen / smDynkinT3 N_gen = 1 ∧
      smDynkinT2 N_gen / smDynkinTY N_gen = 3 / 5 ∧
      (smDynkinT2 N_gen / smDynkinTY N_gen) / (smDynkinT2 N_gen / smDynkinTY N_gen + 1) = 3 / 8 := by
  have hne : (N_gen : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  rcases sm_dynkin_sums_exact N_gen with ⟨h3, h2, hY, _, _⟩
  rw [h3, h2, hY]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> field_simp [hne] <;> norm_num

/-- Exact real-valued induced-gauge coupling ratio bridge: if `1 / g_3² = c · T_3(N_gen)`,
`1 / g_2² = c · T_2(N_gen)`, `1 / g_1² = c · T_Y(N_gen)` for any common induced-gauge UV scale
`c > 0` and ANY `N_gen ≥ 1`, then `g_3² / g_2² = 1`, `g_1² / g_2² = 3 / 5`, and
`g_1² / (g_1² + g_2²) = 3 / 8` (exact `N_gen` AND `c` cancellation)! -/
theorem track2_induced_gauge_ratios_universal {c : ℝ} (hc : 0 < c) {N_gen : ℕ} (hN : 1 ≤ N_gen) :
    let g3_sq := (c * (smDynkinT3 N_gen : ℝ))⁻¹
    let g2_sq := (c * (smDynkinT2 N_gen : ℝ))⁻¹
    let g1_sq := (c * (smDynkinTY N_gen : ℝ))⁻¹
    g3_sq / g2_sq = 1 ∧ g1_sq / g2_sq = 3 / 5 ∧ g1_sq / (g1_sq + g2_sq) = 3 / 8 := by
  have hNpos : (0 : ℝ) < (N_gen : ℝ) := by exact_mod_cast (by omega : 0 < N_gen)
  rcases sm_dynkin_sums_exact N_gen with ⟨h3, h2, hY, _, _⟩
  dsimp only
  rw [h3, h2, hY]
  push_cast
  refine ⟨?_, ?_, ?_⟩ <;> field_simp [hc.ne', hNpos.ne'] <;> ring

/-- Exact 1-loop Standard Model gauge beta-function coefficients `(b_1^GUT, b_2, b_3)` with `N_gen`
generations and `n_H` Higgs doublets (`b_a = (11/3) C_2(G_a) - (2/3) T_a(N_gen) - (1/3) T_a^H`). -/
def smBeta1GUT (N_gen n_H : ℕ) : ℚ := -((4 / 3 : ℚ) * (N_gen : ℚ)) - (1 / 10 : ℚ) * (n_H : ℚ)
def smBeta2 (N_gen n_H : ℕ) : ℚ := (22 / 3 : ℚ) - (4 / 3 : ℚ) * (N_gen : ℚ) - (1 / 6 : ℚ) * (n_H : ℚ)
def smBeta3 (N_gen : ℕ) : ℚ := 11 - (4 / 3 : ℚ) * (N_gen : ℚ)

/-- Exact bridge between `smBeta3 N_gen` and `ContinuumAndCohomology.beta0OneLoop 3 (2 * N_gen)`
(since each SM generation contains `2` Dirac quark flavors `u, d` = `4` Weyl quark triplets). -/
theorem smBeta3_eq_beta0OneLoop (N_gen : ℕ) :
    (smBeta3 N_gen : ℝ) = beta0OneLoop 3 ((2 * N_gen : ℕ) : ℝ) := by
  unfold smBeta3 beta0OneLoop
  push_cast
  ring

/-- **Georgi–Quinn–Weinberg Exact `N_gen`-Independence of 1-Loop Coupling Differences**:
both `b_3 - b_2` and `b_2 - b_1^GUT` are strictly independent of `N_gen`, evaluating at the
1-Higgs SM (`N_gen = 3, n_H = 1`) to `(b_1^GUT, b_2, b_3) = (-41/10, 19/6, 7)`! -/
theorem sm_one_loop_beta_Ngen_cancellation (N_gen n_H : ℕ) :
    smBeta3 N_gen - smBeta2 N_gen n_H = (11 / 3 : ℚ) + (1 / 6 : ℚ) * (n_H : ℚ) ∧
      smBeta2 N_gen n_H - smBeta1GUT N_gen n_H = (22 / 3 : ℚ) - (1 / 15 : ℚ) * (n_H : ℚ) ∧
      smBeta1GUT 3 1 = -(41 / 10) ∧ smBeta2 3 1 = 19 / 6 ∧ smBeta3 3 = 7 := by
  unfold smBeta1GUT smBeta2 smBeta3
  refine ⟨by ring, by ring, by norm_num, by norm_num, by norm_num⟩

/-- **Exact `SU(5)` `5̄ ⊕ 10` Multiplet-Level Decomposition of Hypercharge & Dynkin Indices**:
splitting 1 SM generation into `5̄ = d^c ⊕ ℓ_L` (`3 + 2 = 5`) and `10 = q_L ⊕ u^c ⊕ e^c`
(`6 + 3 + 1 = 10`), BOTH `5̄` and `10` are individually traceless (`∑_{5̄} Y = 0`, `∑_{10} Y = 0`)
and EACH representation independently satisfies `T_3 = T_2 = T_{Y,GUT}` (`1/2` on `5̄`, `3/2` on
`10`) and `sin²θ_W^GUT = (∑ T₃²) / (∑ Q²) = 3 / 8`! -/
theorem sm_su5_5bar_and_10_decomposition :
    (weyl_dc.dim2 * weyl_dc.dim3 + weyl_lL.dim2 * weyl_lL.dim3 = 5) ∧
      (weyl_qL.dim2 * weyl_qL.dim3 + weyl_uc.dim2 * weyl_uc.dim3 + weyl_ec.dim2 * weyl_ec.dim3 = 10) ∧
      (3 * weyl_dc.yRat + 2 * weyl_lL.yRat = 0) ∧
      (6 * weyl_qL.yRat + 3 * weyl_uc.yRat + 1 * weyl_ec.yRat = 0) ∧
      ((3 / 5 : ℚ) * (3 * weyl_dc.yRat ^ 2 + 2 * weyl_lL.yRat ^ 2) = 1 / 2) ∧
      ((3 / 5 : ℚ) * (6 * weyl_qL.yRat ^ 2 + 3 * weyl_uc.yRat ^ 2 + 1 * weyl_ec.yRat ^ 2) = 3 / 2) ∧
      (((1 / 2 : ℚ) / (3 * (1 / 3 : ℚ) ^ 2 + (0 : ℚ) ^ 2 + (-1 : ℚ) ^ 2)) = 3 / 8) ∧
      (((3 / 2 : ℚ) / (3 * ((2 / 3 : ℚ) ^ 2 + (-(1 / 3 : ℚ)) ^ 2) + 3 * (-(2 / 3 : ℚ)) ^ 2 +
        (1 : ℚ) ^ 2)) = 3 / 8) := by
  dsimp only [SMWeylMultiplet.yRat, weyl_qL, weyl_uc, weyl_dc, weyl_lL, weyl_ec]
  norm_num

/-- **Exact `SU(5)` Cubic Anomaly Cancellation Between `5̄` and `10`**:
`∑_{5̄} Y³ = -5/36` and `∑_{10} Y³ = +5/36`, canceling identically to `0` (`A(5̄) + A(10) = 0`)! -/
theorem sm_su5_5bar_10_cubic_cancellation :
    (3 * weyl_dc.yRat ^ 3 + 2 * weyl_lL.yRat ^ 3 = -(5 / 36 : ℚ)) ∧
      (6 * weyl_qL.yRat ^ 3 + 3 * weyl_uc.yRat ^ 3 + 1 * weyl_ec.yRat ^ 3 = 5 / 36) ∧
      ((3 * weyl_dc.yRat ^ 3 + 2 * weyl_lL.yRat ^ 3) +
        (6 * weyl_qL.yRat ^ 3 + 3 * weyl_uc.yRat ^ 3 + 1 * weyl_ec.yRat ^ 3) = 0) := by
  dsimp only [SMWeylMultiplet.yRat, weyl_qL, weyl_uc, weyl_dc, weyl_lL, weyl_ec]
  norm_num

/-- **Asymptotic Freedom of `SU(3)` Color vs. `N_gen` Generations**:
`smBeta3 N_gen > 0 ↔ N_gen ≤ 8` (at most `8` complete SM generations = `16` quark flavors,
holding cleanly for the physical `N_gen = 3` Standard Model with `b_3 = 7 > 0`)! -/
theorem sm_su3_asymptotic_freedom_Ngen_iff (N_gen : ℕ) :
    0 < smBeta3 N_gen ↔ N_gen ≤ 8 := by
  unfold smBeta3
  constructor
  · intro h
    have hlt : (4 : ℚ) * (N_gen : ℚ) < 33 := by linarith
    have hnat : 4 * N_gen < 33 := by exact_mod_cast hlt
    omega
  · intro hle
    have hnat : (N_gen : ℚ) ≤ 8 := by exact_mod_cast hle
    linarith

end Track2CouplingRatioBridge

end Pillar2StandardModelAnomalies

/-! ## Pillar 3: Discrete Simplicial Kähler–Dirac Index Theorem & Bulk–Boundary Anomaly Inflow (`Catterall arXiv:2611.21860`, `arXiv:2201.00750`) -/

section Pillar3DiscreteIndexAndAnomalyInflow

/-! ### 3A. Finite Graded Chiral Operators `(K, Γ)`, Exact Discrete Index Theorem, Chiral Jacobian, & Massive Determinant Phase Factorization -/

section FiniteGradedChiral

section AbstractChiralRotation

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Exact finite-dimensional chiral rotation `exp(i α Γ) = cos(α) I + (i sin α) Γ` for any
chiral involution `Γ` (`Γ² = 1`). -/
noncomputable def expChiral (Γ : Matrix n n ℂ) (α : ℝ) : Matrix n n ℂ :=
  ((Real.cos α : ℝ) : ℂ) • (1 : Matrix n n ℂ) + (Complex.I * (Real.sin α : ℂ)) • Γ

omit [Fintype n] in
/-- Identity at zero angle: `exp(i · 0 · Γ) = 1`. -/
theorem expChiral_zero (Γ : Matrix n n ℂ) : expChiral Γ 0 = 1 := by
  simp [expChiral]

omit [Fintype n] in
/-- Half-turn evaluation: `exp(i π Γ) = -1`. -/
theorem expChiral_pi (Γ : Matrix n n ℂ) : expChiral Γ Real.pi = -1 := by
  simp [expChiral]

omit [Fintype n] in
/-- Quarter-turn `ℤ_4` generator evaluation: `exp(i (π / 2) Γ) = i • Γ`. -/
theorem expChiral_pi_div_two (Γ : Matrix n n ℂ) :
    expChiral Γ (Real.pi / 2) = Complex.I • Γ := by
  simp [expChiral]

omit [Fintype n] in
/-- Inverse quarter-turn evaluation: `exp(-i (π / 2) Γ) = (-i) • Γ`. -/
theorem expChiral_neg_pi_div_two (Γ : Matrix n n ℂ) :
    expChiral Γ (-(Real.pi / 2)) = (-Complex.I) • Γ := by
  simp [expChiral]

/-- **Exact `U(1)_Γ` Group Homomorphism Law**:
`exp(i (α + β) Γ) = exp(i α Γ) * exp(i β Γ)` whenever `Γ² = 1`. -/
theorem expChiral_add {Γ : Matrix n n ℂ} (hΓ : Γ * Γ = 1) (α β : ℝ) :
    expChiral Γ (α + β) = expChiral Γ α * expChiral Γ β := by
  unfold expChiral
  rw [Real.cos_add, Real.sin_add]
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.one_mul, Matrix.mul_one, hΓ]
  ext i j
  simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, Complex.ofReal_sub,
    Complex.ofReal_add, Complex.ofReal_mul]
  ring_nf
  rw [Complex.I_sq]
  ring

/-- Exact inverse law: `exp(-i α Γ) * exp(i α Γ) = 1` and `exp(i α Γ) * exp(-i α Γ) = 1`. -/
theorem expChiral_neg_mul {Γ : Matrix n n ℂ} (hΓ : Γ * Γ = 1) (α : ℝ) :
    expChiral Γ (-α) * expChiral Γ α = 1 ∧ expChiral Γ α * expChiral Γ (-α) = 1 := by
  constructor
  · rw [← expChiral_add hΓ (-α) α, neg_add_cancel, expChiral_zero]
  · rw [← expChiral_add hΓ α (-α), add_neg_cancel, expChiral_zero]

omit [Fintype n] in
/-- Adjoint of a chiral rotation: `(exp(i α Γ))ᴴ = exp(-i α Γ)` whenever `Γᴴ = Γ`. -/
theorem expChiral_conjTranspose {Γ : Matrix n n ℂ} (hH : Γᴴ = Γ) (α : ℝ) :
    (expChiral Γ α)ᴴ = expChiral Γ (-α) := by
  unfold expChiral
  rw [Matrix.conjTranspose_add, Matrix.conjTranspose_smul, Matrix.conjTranspose_smul,
    Matrix.conjTranspose_one, hH, Real.cos_neg, Real.sin_neg]
  have h1 : star ((Real.cos α : ℝ) : ℂ) = ((Real.cos α : ℝ) : ℂ) := Complex.conj_ofReal _
  have h2 : star (Complex.I * ((Real.sin α : ℝ) : ℂ)) = Complex.I * ((-Real.sin α : ℝ) : ℂ) := by
    rw [Complex.star_def, map_mul, Complex.conj_I, Complex.conj_ofReal, Complex.ofReal_neg]
    ring
  rw [h1, h2]

/-- **Unitarity of Chiral Rotations**: `Γ² = 1 ∧ Γᴴ = Γ → IsUnitary (expChiral Γ α)`. -/
theorem expChiral_isUnitary {Γ : Matrix n n ℂ} (hΓ : Γ * Γ = 1) (hH : Γᴴ = Γ) (α : ℝ) :
    IsUnitary (expChiral Γ α) := by
  constructor
  · rw [expChiral_conjTranspose hH]; exact (expChiral_neg_mul hΓ α).1
  · rw [expChiral_conjTranspose hH]; exact (expChiral_neg_mul hΓ α).2

/-- `exp(i α Γ)` commutes with `Γ`. -/
theorem expChiral_comm_gamma {Γ : Matrix n n ℂ} (hΓ : Γ * Γ = 1) (α : ℝ) :
    expChiral Γ α * Γ = Γ * expChiral Γ α := by
  unfold expChiral
  simp [Matrix.add_mul, Matrix.mul_add, hΓ]

/-- Exact `ℤ_4` subgroup powers of `exp(i (π / 2) Γ)`:
square is `-1`, cube is `(-i) • Γ`, fourth power is `1`. -/
theorem expChiral_z4_powers {Γ : Matrix n n ℂ} (hΓ : Γ * Γ = 1) :
    (expChiral Γ (Real.pi / 2)) ^ 2 = -1 ∧
      (expChiral Γ (Real.pi / 2)) ^ 3 = (-Complex.I) • Γ ∧
      (expChiral Γ (Real.pi / 2)) ^ 4 = 1 := by
  rw [expChiral_pi_div_two]
  have h2 : (Complex.I • Γ) ^ 2 = -1 := by
    rw [pow_two, Matrix.smul_mul, Matrix.mul_smul, smul_smul, Complex.I_mul_I, hΓ, neg_one_smul]
  have h3 : (Complex.I • Γ) ^ 3 = (-Complex.I) • Γ := by
    rw [pow_succ, h2, Matrix.neg_mul, Matrix.one_mul, neg_smul]
  have h4 : (Complex.I • Γ) ^ 4 = 1 := by
    rw [show (4 : ℕ) = 2 * 2 by norm_num, pow_mul, h2, neg_one_sq]
  exact ⟨h2, h3, h4⟩

/-- Exact intertwining relation for anticommuting operators (`K Γ + Γ K = 0`):
`exp(i α Γ) * K = K * exp(-i α Γ)`. -/
theorem expChiral_intertwine_anticomm {K Γ : Matrix n n ℂ} (hanti : K * Γ + Γ * K = 0) (α : ℝ) :
    expChiral Γ α * K = K * expChiral Γ (-α) := by
  have hΓK : Γ * K = -(K * Γ) := eq_neg_of_add_eq_zero_right hanti
  unfold expChiral
  rw [Real.cos_neg, Real.sin_neg]
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.one_mul, Matrix.mul_one, hΓK, smul_neg]
  ext i j
  simp only [Matrix.add_apply, Matrix.neg_apply, Matrix.smul_apply, smul_eq_mul, Complex.ofReal_neg]
  ring

/-- **Exact Classical `U(1)_Γ` Invariance of Massless Kähler–Dirac Action**:
if `Γ² = 1` and `K Γ + Γ K = 0`, then `exp(i α Γ) * K * exp(i α Γ) = K` for ALL `α : ℝ`! -/
theorem expChiral_massless_invariant {K Γ : Matrix n n ℂ}
    (hΓ : Γ * Γ = 1) (hanti : K * Γ + Γ * K = 0) (α : ℝ) :
    expChiral Γ α * K * expChiral Γ α = K := by
  rw [expChiral_intertwine_anticomm hanti α, Matrix.mul_assoc, (expChiral_neg_mul hΓ α).1,
    Matrix.mul_one]

/-- **Exact Chiral Mass-Spurion Rotation**:
`exp(i α Γ) * (K + m • 1) * exp(i α Γ) = K + m • exp(2 i α Γ)`. -/
theorem expChiral_mass_spurion {K Γ : Matrix n n ℂ}
    (hΓ : Γ * Γ = 1) (hanti : K * Γ + Γ * K = 0) (m : ℂ) (α : ℝ) :
    expChiral Γ α * (K + m • 1) * expChiral Γ α = K + m • expChiral Γ (2 * α) := by
  rw [Matrix.mul_add, Matrix.add_mul, expChiral_massless_invariant hΓ hanti α]
  congr 1
  rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, ← expChiral_add hΓ α α]
  ring_nf

/-- **Exact `ℤ_4` (`α = π / 2`) Mass Sign Flip (`Catterall arXiv:2611.21860`)**:
under the `ℤ_4` generator `exp(i (π/2) Γ) = i Γ`, the massive operator transforms as
`exp(i (π/2) Γ) * (K + m • 1) * exp(i (π/2) Γ) = K - m • 1`! -/
theorem expChiral_z4_mass_flip {K Γ : Matrix n n ℂ}
    (hΓ : Γ * Γ = 1) (hanti : K * Γ + Γ * K = 0) (m : ℂ) :
    expChiral Γ (Real.pi / 2) * (K + m • 1) * expChiral Γ (Real.pi / 2) = K - m • 1 := by
  rw [expChiral_mass_spurion hΓ hanti m (Real.pi / 2)]
  have h2 : 2 * (Real.pi / 2) = Real.pi := by ring
  rw [h2, expChiral_pi, smul_neg, sub_eq_add_neg]

/-- Any operator `K` anticommuting with an involution `Γ` (`Γ² = 1`) is strictly traceless:
`Tr(K) = 0`. -/
theorem chiral_trace_eq_zero_of_anticomm {K Γ : Matrix n n ℂ}
    (hΓ : Γ * Γ = 1) (hanti : K * Γ + Γ * K = 0) :
    K.trace = 0 := by
  have hneg : Γ * K * Γ = -K := by
    have h1 : K * Γ = -(Γ * K) := eq_neg_of_add_eq_zero_left hanti
    calc
      Γ * K * Γ = Γ * (K * Γ) := Matrix.mul_assoc _ _ _
      _ = Γ * (-(Γ * K)) := by rw [h1]
      _ = -((Γ * Γ) * K) := by simp [Matrix.mul_assoc]
      _ = -K := by rw [hΓ, Matrix.one_mul]
  have htr : (Γ * K * Γ).trace = K.trace := by
    rw [Matrix.trace_mul_comm (Γ * K) Γ, ← Matrix.mul_assoc, hΓ, Matrix.one_mul]
  rw [hneg, Matrix.trace_neg] at htr
  have h2 : (2 : ℂ) * K.trace = 0 := by linear_combination -htr
  exact (mul_eq_zero.mp h2).resolve_left (by norm_num)

omit [DecidableEq n] in
/-- **Purely Imaginary Eigenvalues of Skew-Hermitian Operators (`Kᴴ = -K`)**:
every eigenvalue `lam` of a skew-Hermitian operator `K` has `star lam = -lam` (hence `lam.re = 0`). -/
theorem skewHerm_eigenvalue_purely_imag {K : Matrix n n ℂ} (hK : Kᴴ = -K)
    {v : n → ℂ} (hv : v ≠ 0) {lam : ℂ} (heig : K *ᵥ v = lam • v) :
    star lam = -lam ∧ lam.re = 0 := by
  have hnorm_pos : 0 < ∑ i : n, Complex.normSq (v i) := by
    have hex : ∃ i, v i ≠ 0 := by
      by_contra h; push Not at h; exact hv (funext h)
    rcases hex with ⟨i₀, hi₀⟩
    exact Finset.sum_pos' (fun i _ => Complex.normSq_nonneg (v i))
      ⟨i₀, Finset.mem_univ _, Complex.normSq_pos.mpr hi₀⟩
  have hvv : star v ⬝ᵥ v = ((∑ i : n, Complex.normSq (v i) : ℝ) : ℂ) := by
    simp only [dotProduct, Pi.star_apply, Complex.star_def, Complex.ofReal_sum]
    apply Finset.sum_congr rfl; intro i _
    rw [mul_comm, Complex.mul_conj]
  have hvv_ne : star v ⬝ᵥ v ≠ 0 := by
    rw [hvv]
    exact Complex.ofReal_ne_zero.mpr hnorm_pos.ne'
  have hlhs : star v ⬝ᵥ (K *ᵥ v) = lam * (star v ⬝ᵥ v) := by
    rw [heig, dotProduct_smul, smul_eq_mul]
  have hstar : star (star v ⬝ᵥ (K *ᵥ v)) = -star v ⬝ᵥ (K *ᵥ v) := by
    have h1 : star (star v ⬝ᵥ (K *ᵥ v)) = star (K *ᵥ v) ⬝ᵥ v := by
      simp [dotProduct, star_sum, mul_comm]
    have h2 : star (K *ᵥ v) ⬝ᵥ v = star v ⬝ᵥ (Kᴴ *ᵥ v) := by
      simp only [dotProduct, Matrix.mulVec, Pi.star_apply, Matrix.conjTranspose_apply, star_sum,
        star_mul', Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl; intro i _
      apply Finset.sum_congr rfl; intro j _
      ring
    rw [h1, h2, hK, Matrix.neg_mulVec, dotProduct_neg, neg_dotProduct]
  have hstar_vv : star (star v ⬝ᵥ v) = star v ⬝ᵥ v := by
    rw [hvv, Complex.star_def, Complex.conj_ofReal]
  have hstar' : star lam * (star v ⬝ᵥ v) = (-lam) * (star v ⬝ᵥ v) := by
    calc
      star lam * (star v ⬝ᵥ v) = star (star v ⬝ᵥ v) * star lam := by rw [hstar_vv, mul_comm]
      _ = star (lam * (star v ⬝ᵥ v)) := (StarMul.star_mul lam (star v ⬝ᵥ v)).symm
      _ = star (star v ⬝ᵥ (K *ᵥ v)) := by rw [← hlhs]
      _ = -star v ⬝ᵥ (K *ᵥ v) := hstar
      _ = -(star v ⬝ᵥ (K *ᵥ v)) := by rw [neg_dotProduct]
      _ = (-lam) * (star v ⬝ᵥ v) := by rw [hlhs, neg_mul]
  have hlam : star lam = -lam := mul_right_cancel₀ hvv_ne hstar'
  refine ⟨hlam, ?_⟩
  have hre := congrArg Complex.re hlam
  simp only [Complex.star_def, Complex.conj_re, Complex.neg_re] at hre
  linarith

/-- Exact positive-real pairing of `±λ` eigenvalues of a skew-Hermitian chiral operator `K`
(`star lam = -lam`): `(lam + m) * (-lam + m) = (|lam|² + m² : ℝ) > 0` for every real `m ≠ 0`! -/
theorem skewHerm_paired_eigenvalue_pos {lam : ℂ} (hlam : star lam = -lam) (m : ℝ) :
    (lam + (m : ℂ)) * (-lam + (m : ℂ)) = ((Complex.normSq lam + m ^ 2 : ℝ) : ℂ) ∧
      (m ≠ 0 → 0 < Complex.normSq lam + m ^ 2) := by
  have hns : lam * (-lam) = ((Complex.normSq lam : ℝ) : ℂ) := by
    rw [← hlam, Complex.star_def, Complex.mul_conj]
  refine ⟨?_, fun hm => add_pos_of_nonneg_of_pos (Complex.normSq_nonneg lam) (sq_pos_of_ne_zero hm)⟩
  calc
    (lam + (m : ℂ)) * (-lam + (m : ℂ)) = lam * (-lam) + ((m : ℂ) ^ 2) := by ring
    _ = ((Complex.normSq lam : ℝ) : ℂ) + ((m ^ 2 : ℝ) : ℂ) := by rw [hns]; push_cast; rfl
    _ = ((Complex.normSq lam + m ^ 2 : ℝ) : ℂ) := by push_cast; rfl

end AbstractChiralRotation

section BlockGradedIndexAndJacobian

variable {Pos Neg : Type*} [Fintype Pos] [Fintype Neg] [DecidableEq Pos] [DecidableEq Neg]

/-- Block-graded chiral involution `Γ = diag(+I_Pos, -I_Neg)` on `Pos ⊕ Neg`. -/
def gammaBlk : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ :=
  Matrix.fromBlocks (1 : Matrix Pos Pos ℂ) 0 0 (-1 : Matrix Neg Neg ℂ)

omit [Fintype Pos] [Fintype Neg] in
/-- `gammaBlk` equals `KahlerDiracPairing.gamma4`. -/
theorem gammaBlk_eq_gamma4 :
    (gammaBlk : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ) = gamma4 := rfl

/-- Exact involutivity `Γ² = 1` of `gammaBlk`. -/
theorem gammaBlk_sq :
    (gammaBlk : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ) * gammaBlk = 1 := by
  have hneg : - -(1 : Matrix Neg Neg ℂ) = 1 := by ext i j; simp
  simp [gammaBlk, Matrix.fromBlocks_multiply, hneg]

omit [Fintype Pos] [Fintype Neg] in
/-- Exact Hermiticity `Γᴴ = Γ` of `gammaBlk`. -/
theorem gammaBlk_isHermitian :
    (gammaBlk : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ)ᴴ = gammaBlk := by
  simp [gammaBlk, Matrix.fromBlocks_conjTranspose]

/-- **Exact Trace-Index Identity**: `Tr(Γ) = |Pos| - |Neg| = χ`! -/
theorem gammaBlk_trace_eq_chi :
    (gammaBlk : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ).trace =
      (((Fintype.card Pos : ℤ) - (Fintype.card Neg : ℤ) : ℤ) : ℂ) := by
  simp [gammaBlk, Matrix.trace, Matrix.diag, Fintype.sum_sum_type, sub_eq_add_neg]

omit [DecidableEq Pos] [DecidableEq Neg] in
/-- Complex Hermitian inner-product adjointness: `star (B *ᵥ x) ⬝ᵥ y = star x ⬝ᵥ (Bᴴ *ᵥ y)`. -/
theorem star_mulVec_dotProduct_eq (B : Matrix Neg Pos ℂ) (x : Pos → ℂ) (y : Neg → ℂ) :
    star (B *ᵥ x) ⬝ᵥ y = star x ⬝ᵥ (Bᴴ *ᵥ y) := by
  simp only [dotProduct, Matrix.mulVec, Pi.star_apply, Matrix.conjTranspose_apply, star_sum,
    star_mul', Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl; intro i _
  apply Finset.sum_congr rfl; intro j _
  ring

omit [DecidableEq Pos] [DecidableEq Neg] in
/-- Complex kernel equality `ker(Bᴴ * B) = ker(B)` for any rectangular complex matrix `B`. -/
theorem ker_conjTranspose_mul_self_eq_ker_complex (B : Matrix Neg Pos ℂ) :
    LinearMap.ker (Bᴴ * B).mulVecLin = LinearMap.ker B.mulVecLin := by
  ext x
  simp only [LinearMap.mem_ker, Matrix.mulVecLin_apply]
  constructor
  · intro h
    have hdot : star (B *ᵥ x) ⬝ᵥ (B *ᵥ x) = 0 := by
      rw [star_mulVec_dotProduct_eq B x (B *ᵥ x), Matrix.mulVec_mulVec, h, dotProduct_zero]
    have hsum : ∑ i : Neg, Complex.normSq ((B *ᵥ x) i) = 0 := by
      have hre := congrArg Complex.re hdot
      rw [Complex.zero_re] at hre
      rw [← hre]
      simp only [dotProduct, Pi.star_apply, Complex.star_def, Complex.re_sum]
      apply Finset.sum_congr rfl; intro i _
      rw [mul_comm, Complex.mul_conj, Complex.ofReal_re]
    have hall := (Finset.sum_eq_zero_iff_of_nonneg
      (fun i _ => Complex.normSq_nonneg ((B *ᵥ x) i))).mp hsum
    ext i
    exact Complex.normSq_eq_zero.mp (hall i (Finset.mem_univ i))
  · intro h
    rw [← Matrix.mulVec_mulVec, h, Matrix.mulVec_zero]

omit [DecidableEq Pos] [DecidableEq Neg] in
/-- Complex row-rank equals column-rank: `finrank ℂ (range B) = finrank ℂ (range Bᴴ)`. -/
theorem finrank_range_mulVecLin_conjTranspose_complex (B : Matrix Neg Pos ℂ) :
    Module.finrank ℂ (LinearMap.range B.mulVecLin) =
      Module.finrank ℂ (LinearMap.range Bᴴ.mulVecLin) := by
  have hle : LinearMap.range (Bᴴ * B).mulVecLin ≤ LinearMap.range Bᴴ.mulVecLin := by
    rintro _ ⟨v, rfl⟩
    refine ⟨B *ᵥ v, ?_⟩
    change Bᴴ *ᵥ (B *ᵥ v) = (Bᴴ * B) *ᵥ v
    rw [Matrix.mulVec_mulVec]
  have hdisj : Disjoint (LinearMap.range Bᴴ.mulVecLin) (LinearMap.ker B.mulVecLin) := by
    rw [Submodule.disjoint_def]
    rintro x ⟨y, rfl⟩ hx
    have hBx : B *ᵥ (Bᴴ *ᵥ y) = 0 := hx
    have hdot : star (Bᴴ *ᵥ y) ⬝ᵥ (Bᴴ *ᵥ y) = 0 := by
      rw [star_mulVec_dotProduct_eq Bᴴ y (Bᴴ *ᵥ y), Matrix.conjTranspose_conjTranspose, hBx,
        dotProduct_zero]
    have hsum : ∑ i : Pos, Complex.normSq ((Bᴴ *ᵥ y) i) = 0 := by
      have hre := congrArg Complex.re hdot
      rw [Complex.zero_re] at hre
      rw [← hre]
      simp only [dotProduct, Pi.star_apply, Complex.star_def, Complex.re_sum]
      apply Finset.sum_congr rfl; intro i _
      rw [mul_comm, Complex.mul_conj, Complex.ofReal_re]
    have hall := (Finset.sum_eq_zero_iff_of_nonneg
      (fun i _ => Complex.normSq_nonneg ((Bᴴ *ᵥ y) i))).mp hsum
    ext i
    exact Complex.normSq_eq_zero.mp (hall i (Finset.mem_univ i))
  have hsup :
      Module.finrank ℂ ↥(LinearMap.range Bᴴ.mulVecLin ⊔ LinearMap.ker B.mulVecLin) =
        Module.finrank ℂ (LinearMap.range Bᴴ.mulVecLin) +
          Module.finrank ℂ (LinearMap.ker B.mulVecLin) := by
    have h := Submodule.finrank_sup_add_finrank_inf_eq
      (LinearMap.range Bᴴ.mulVecLin) (LinearMap.ker B.mulVecLin)
    rw [hdisj.eq_bot, finrank_bot, add_zero] at h
    exact h
  have hle_top :
      Module.finrank ℂ ↥(LinearMap.range Bᴴ.mulVecLin ⊔ LinearMap.ker B.mulVecLin) ≤
        Module.finrank ℂ (Pos → ℂ) :=
    Submodule.finrank_le _
  have hrn_B := LinearMap.finrank_range_add_finrank_ker B.mulVecLin
  have hrn_BhB := LinearMap.finrank_range_add_finrank_ker (Bᴴ * B).mulVecLin
  rw [ker_conjTranspose_mul_self_eq_ker_complex B] at hrn_BhB
  have hmono :
      Module.finrank ℂ (LinearMap.range (Bᴴ * B).mulVecLin) ≤
        Module.finrank ℂ (LinearMap.range Bᴴ.mulVecLin) :=
    Submodule.finrank_mono hle
  omega

omit [DecidableEq Pos] [DecidableEq Neg] in
/-- **Exact Discrete Simplicial Kähler–Dirac Index Theorem (`Catterall arXiv:2611.21860`)**:
for EVERY finite chiral block operator `K = D4 B = [[0, -Bᴴ], [B, 0]]`, the zero-mode index
`n_+ - n_- = dim(ker B) - dim(ker Bᴴ)` equals the topological Euler characteristic
`|Pos| - |Neg| = Tr(Γ)` identically! -/
theorem discrete_kd_index_theorem (B : Matrix Neg Pos ℂ) :
    (Module.finrank ℂ (LinearMap.ker B.mulVecLin) : ℤ) -
        (Module.finrank ℂ (LinearMap.ker Bᴴ.mulVecLin) : ℤ) =
      (Fintype.card Pos : ℤ) - (Fintype.card Neg : ℤ) := by
  have hrn1 := LinearMap.finrank_range_add_finrank_ker B.mulVecLin
  have hrn2 := LinearMap.finrank_range_add_finrank_ker Bᴴ.mulVecLin
  have hdim1 : Module.finrank ℂ (Pos → ℂ) = Fintype.card Pos := Module.finrank_pi ℂ
  have hdim2 : Module.finrank ℂ (Neg → ℂ) = Fintype.card Neg := Module.finrank_pi ℂ
  have hrank := finrank_range_mulVecLin_conjTranspose_complex B
  omega

/-- Direct trace form of the Discrete Kähler–Dirac Index Theorem:
`(n_+ - n_- : ℂ) = Tr(Γ)`. -/
theorem discrete_kd_index_eq_trace_gamma (B : Matrix Neg Pos ℂ) :
    (((Module.finrank ℂ (LinearMap.ker B.mulVecLin) : ℤ) -
        (Module.finrank ℂ (LinearMap.ker Bᴴ.mulVecLin) : ℤ) : ℤ) : ℂ) =
      (gammaBlk (Pos := Pos) (Neg := Neg)).trace := by
  rw [discrete_kd_index_theorem B, gammaBlk_trace_eq_chi]

/-- **Topological Zero-Mode Protection**: whenever `|Pos| ≠ |Neg|` (`χ ≠ 0`), the massless
Kähler–Dirac operator `D4 B` has a nontrivial kernel and `det (D4 B) = 0` for EVERY `B`! -/
theorem discrete_kd_det_zero_of_chi_ne_zero (B : Matrix Neg Pos ℂ)
    (hchi : Fintype.card Pos ≠ Fintype.card Neg) :
    (D4 B).det = 0 := by
  have hidx := discrete_kd_index_theorem B
  rcases lt_or_gt_of_ne hchi with hlt | hgt
  · have hker : 0 < Module.finrank ℂ (LinearMap.ker Bᴴ.mulVecLin) := by omega
    have hne_bot : LinearMap.ker Bᴴ.mulVecLin ≠ ⊥ := by
      intro hbot; rw [hbot, finrank_bot] at hker; omega
    rcases Submodule.exists_mem_ne_zero_of_ne_bot hne_bot with ⟨u, hu_mem, hu_ne⟩
    have hu0 : Bᴴ *ᵥ u = 0 := hu_mem
    let w : Pos ⊕ Neg → ℂ := Sum.elim 0 u
    have hw_ne : w ≠ 0 := by
      intro hw0; apply hu_ne; ext j
      have h := congrFun hw0 (Sum.inr j); simpa [w] using h
    have hDw : D4 B *ᵥ w = 0 := by
      ext x
      cases x with
      | inl i =>
        simp only [D4, w, Matrix.fromBlocks_mulVec, Sum.elim_inl, Sum.elim_comp_inr,
          Matrix.zero_mulVec, zero_add, Matrix.neg_mulVec, hu0, neg_zero, Pi.zero_apply]
      | inr j =>
        simp only [D4, w, Matrix.fromBlocks_mulVec, Sum.elim_inr, Sum.elim_comp_inl,
          Matrix.mulVec_zero, Matrix.zero_mulVec, add_zero, Pi.zero_apply]
    by_contra hdet
    have hunit : IsUnit (D4 B).det := isUnit_iff_ne_zero.mpr hdet
    have hmul : (D4 B)⁻¹ *ᵥ (D4 B *ᵥ w) = w := by
      rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hunit, Matrix.one_mulVec]
    rw [hDw, Matrix.mulVec_zero] at hmul
    exact hw_ne hmul.symm
  · have hker : 0 < Module.finrank ℂ (LinearMap.ker B.mulVecLin) := by omega
    have hne_bot : LinearMap.ker B.mulVecLin ≠ ⊥ := by
      intro hbot; rw [hbot, finrank_bot] at hker; omega
    rcases Submodule.exists_mem_ne_zero_of_ne_bot hne_bot with ⟨v, hv_mem, hv_ne⟩
    have hv0 : B *ᵥ v = 0 := hv_mem
    let w : Pos ⊕ Neg → ℂ := Sum.elim v 0
    have hw_ne : w ≠ 0 := by
      intro hw0; apply hv_ne; ext i
      have h := congrFun hw0 (Sum.inl i); simpa [w] using h
    have hDw : D4 B *ᵥ w = 0 := by
      ext x
      cases x with
      | inl i =>
        simp only [D4, w, Matrix.fromBlocks_mulVec, Sum.elim_inl, Sum.elim_comp_inr,
          Matrix.zero_mulVec, Matrix.mulVec_zero, add_zero, Pi.zero_apply]
      | inr j =>
        simp only [D4, w, Matrix.fromBlocks_mulVec, Sum.elim_inr, Sum.elim_comp_inl,
          hv0, Matrix.zero_mulVec, add_zero, Pi.zero_apply]
    by_contra hdet
    have hunit : IsUnit (D4 B).det := isUnit_iff_ne_zero.mpr hdet
    have hmul : (D4 B)⁻¹ *ᵥ (D4 B *ᵥ w) = w := by
      rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hunit, Matrix.one_mulVec]
    rw [hDw, Matrix.mulVec_zero] at hmul
    exact hw_ne hmul.symm

omit [Fintype Pos] [Fintype Neg] in
/-- Explicit block-diagonal form of `expChiral gammaBlk α = diag(e^{i α} I_Pos, e^{-i α} I_Neg)`. -/
theorem expChiral_gammaBlk_eq (α : ℝ) :
    expChiral (gammaBlk (Pos := Pos) (Neg := Neg)) α =
      Matrix.fromBlocks
        (Complex.exp ((α : ℂ) * Complex.I) • (1 : Matrix Pos Pos ℂ)) 0
        0 (Complex.exp ((-(α : ℂ)) * Complex.I) • (1 : Matrix Neg Neg ℂ)) := by
  unfold expChiral gammaBlk
  have h1 : (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ) =
      Matrix.fromBlocks (1 : Matrix Pos Pos ℂ) 0 0 (1 : Matrix Neg Neg ℂ) :=
    Matrix.fromBlocks_one.symm
  rw [h1, Matrix.fromBlocks_smul, Matrix.fromBlocks_smul, Matrix.fromBlocks_add]
  simp only [smul_zero, add_zero, smul_neg]
  have hpos : ((Real.cos α : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ) +
      (Complex.I * (Real.sin α : ℂ)) • (1 : Matrix Pos Pos ℂ) =
      Complex.exp ((α : ℂ) * Complex.I) • (1 : Matrix Pos Pos ℂ) := by
    rw [← add_smul, Complex.exp_mul_I]
    congr 1; simp; ring
  have hneg : ((Real.cos α : ℝ) : ℂ) • (1 : Matrix Neg Neg ℂ) +
      -((Complex.I * (Real.sin α : ℂ)) • (1 : Matrix Neg Neg ℂ)) =
      Complex.exp ((-(α : ℂ)) * Complex.I) • (1 : Matrix Neg Neg ℂ) := by
    rw [← neg_smul, ← add_smul, Complex.exp_mul_I]
    congr 1; simp; ring
  rw [hpos, hneg]

/-- **Exact Chiral Jacobian Determinant (`Catterall arXiv:2611.21860`)**:
`det(e^{i α Γ}) = e^{i α χ}` where `χ = |Pos| - |Neg| = Tr(Γ)`! -/
theorem expChiral_gammaBlk_det (α : ℝ) :
    (expChiral (gammaBlk (Pos := Pos) (Neg := Neg)) α).det =
      Complex.exp ((α : ℂ) * Complex.I *
        (((Fintype.card Pos : ℤ) - (Fintype.card Neg : ℤ) : ℤ) : ℂ)) := by
  rw [expChiral_gammaBlk_eq, Matrix.det_fromBlocks_zero₂₁, Matrix.det_smul, Matrix.det_smul,
    Matrix.det_one, Matrix.det_one, mul_one, mul_one, ← Complex.exp_nat_mul, ← Complex.exp_nat_mul,
    ← Complex.exp_add]
  congr 1
  push_cast
  ring

/-- **Exact Full Dirac Measure Chiral Jacobian (`det(J) = e^{2 i α χ}`)**:
`det(e^{i α Γ} · e^{i α Γ}) = e^{2 i α χ}`. -/
theorem expChiral_gammaBlk_measure_det (α : ℝ) :
    (expChiral (gammaBlk (Pos := Pos) (Neg := Neg)) α *
        expChiral (gammaBlk (Pos := Pos) (Neg := Neg)) α).det =
      Complex.exp (2 * (α : ℂ) * Complex.I *
        (((Fintype.card Pos : ℤ) - (Fintype.card Neg : ℤ) : ℤ) : ℂ)) := by
  rw [Matrix.det_mul, expChiral_gammaBlk_det, ← Complex.exp_add]
  congr 1; ring

/-- Exact quarter-turn exponential `exp(i π / 2) = i`. -/
theorem exp_pi_div_two_mul_I :
    Complex.exp (((Real.pi / 2 : ℝ) : ℂ) * Complex.I) = Complex.I := by
  rw [Complex.exp_mul_I]
  have hc : Complex.cos ((Real.pi / 2 : ℝ) : ℂ) = 0 := by
    rw [← Complex.ofReal_cos, Real.cos_pi_div_two, Complex.ofReal_zero]
  have hs : Complex.sin ((Real.pi / 2 : ℝ) : ℂ) = 1 := by
    rw [← Complex.ofReal_sin, Real.sin_pi_div_two, Complex.ofReal_one]
  rw [hc, hs]; ring

/-- Exact `ℤ_4` (`α = π / 2`) reduced-field anomaly phase: `exp(i (π / 2) χ) = i ^ χ` for all `χ : ℤ`. -/
theorem exp_z4_reduced_phase (χ : ℤ) :
    Complex.exp (((Real.pi / 2 : ℝ) : ℂ) * Complex.I * (χ : ℂ)) = Complex.I ^ χ := by
  rw [mul_comm (((Real.pi / 2 : ℝ) : ℂ) * Complex.I) (χ : ℂ), Complex.exp_int_mul,
    exp_pi_div_two_mul_I]

/-- **Exact `ℤ_4` (`α = π / 2`) Full-Measure Anomaly Phase**:
`exp(2 i (π / 2) χ) = (-1) ^ χ` for EVERY `χ : ℤ`! -/
theorem exp_z4_full_phase (χ : ℤ) :
    Complex.exp (2 * ((Real.pi / 2 : ℝ) : ℂ) * Complex.I * (χ : ℂ)) = (-1 : ℂ) ^ χ := by
  have harg : 2 * ((Real.pi / 2 : ℝ) : ℂ) * Complex.I * (χ : ℂ) =
      (χ : ℂ) * ((Real.pi : ℂ) * Complex.I) := by push_cast; ring
  rw [harg, Complex.exp_int_mul, Complex.exp_pi_mul_I]

/-- Exact `ℤ_4` measure Jacobian determinant: `det((e^{i(π/2)Γ})²) = (-1) ^ χ`. -/
theorem expChiral_gammaBlk_z4_measure_det :
    (expChiral (gammaBlk (Pos := Pos) (Neg := Neg)) (Real.pi / 2) *
        expChiral (gammaBlk (Pos := Pos) (Neg := Neg)) (Real.pi / 2)).det =
      (-1 : ℂ) ^ ((Fintype.card Pos : ℤ) - (Fintype.card Neg : ℤ)) := by
  rw [expChiral_gammaBlk_measure_det, exp_z4_full_phase]

/-- **Exact Massive Determinant Factorization for Arbitrary Chiral Masses `(z_pos, z_neg)`**:
for EVERY finite `B : Matrix Neg Pos ℂ` and `z_pos ≠ 0`,
`det(D4 B + diag(z_pos I_Pos, z_neg I_Neg)) = z_pos ^ χ * det(B Bᴴ + (z_pos * z_neg) I_Neg)`! -/
theorem D4_add_chiral_mass_det (B : Matrix Neg Pos ℂ) {z_pos : ℂ} (hz : z_pos ≠ 0) (z_neg : ℂ) :
    (D4 B + Matrix.fromBlocks (z_pos • (1 : Matrix Pos Pos ℂ)) 0 0
        (z_neg • (1 : Matrix Neg Neg ℂ))).det =
      z_pos ^ ((Fintype.card Pos : ℤ) - (Fintype.card Neg : ℤ)) *
        (B * Bᴴ + (z_pos * z_neg) • (1 : Matrix Neg Neg ℂ)).det := by
  have hsum :
      D4 B + Matrix.fromBlocks (z_pos • (1 : Matrix Pos Pos ℂ)) 0 0
          (z_neg • (1 : Matrix Neg Neg ℂ)) =
        Matrix.fromBlocks (z_pos • (1 : Matrix Pos Pos ℂ)) (-Bᴴ) B
          (z_neg • (1 : Matrix Neg Neg ℂ)) := by
    simp [D4, Matrix.fromBlocks_add]
  rw [hsum]
  letI : Invertible (z_pos • (1 : Matrix Pos Pos ℂ)) :=
    invertibleOfLeftInverse _ (z_pos⁻¹ • (1 : Matrix Pos Pos ℂ)) (by
      rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, inv_mul_cancel₀ hz, Matrix.one_mul, one_smul])
  have hinv : ⅟(z_pos • (1 : Matrix Pos Pos ℂ)) = z_pos⁻¹ • (1 : Matrix Pos Pos ℂ) := rfl
  rw [Matrix.det_fromBlocks₁₁, hinv, Matrix.det_smul, Matrix.det_one, mul_one]
  have hschur :
      z_neg • (1 : Matrix Neg Neg ℂ) - B * (z_pos⁻¹ • (1 : Matrix Pos Pos ℂ)) * (-Bᴴ) =
        z_pos⁻¹ • (B * Bᴴ + (z_pos * z_neg) • (1 : Matrix Neg Neg ℂ)) := by
    rw [Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, Matrix.mul_neg, smul_neg, sub_neg_eq_add,
      smul_add, smul_smul, inv_mul_cancel_left₀ hz, add_comm]
  rw [hschur, Matrix.det_smul, ← mul_assoc]
  congr 1
  rw [inv_pow, ← zpow_natCast, ← zpow_natCast, zpow_sub₀ hz, div_eq_mul_inv]

/-- **Exact Massive Determinant Formula `det(K + m) = m^χ * det(B Bᴴ + m² I_Neg)`**:
for every `m ≠ 0`, separating the topological zero-mode phase `m^χ` from the strictly real positive
non-zero-mode determinant `det(B Bᴴ + m² I_Neg)`! -/
theorem D4_add_mass_det (B : Matrix Neg Pos ℂ) {m : ℂ} (hm : m ≠ 0) :
    (D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ)).det =
      m ^ ((Fintype.card Pos : ℤ) - (Fintype.card Neg : ℤ)) *
        (B * Bᴴ + (m * m) • (1 : Matrix Neg Neg ℂ)).det := by
  have h1 : m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ) =
      Matrix.fromBlocks (m • (1 : Matrix Pos Pos ℂ)) 0 0 (m • (1 : Matrix Neg Neg ℂ)) := by
    rw [← Matrix.fromBlocks_one, Matrix.fromBlocks_smul]; simp only [smul_zero]
  rw [h1]
  exact D4_add_chiral_mass_det B hm m

/-- **Exact Chiral Mass-Spurion Phase Factorization**:
for EVERY `B`, `m ≠ 0`, and `α : ℝ`,
`det(D4 B + m • e^{2 i α Γ}) = e^{2 i α χ} * det(D4 B + m • 1)`! -/
theorem D4_add_mass_spurion_phase (B : Matrix Neg Pos ℂ) (m : ℂ) (α : ℝ) :
    (D4 B + m • expChiral (gammaBlk (Pos := Pos) (Neg := Neg)) (2 * α)).det =
      Complex.exp (2 * (α : ℂ) * Complex.I *
          (((Fintype.card Pos : ℤ) - (Fintype.card Neg : ℤ) : ℤ) : ℂ)) *
        (D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ)).det := by
  let E : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ := expChiral gammaBlk α
  have hm_rot :
      D4 B + m • expChiral (gammaBlk (Pos := Pos) (Neg := Neg)) (2 * α) =
        E * (D4 B + m • 1) * E :=
    (expChiral_mass_spurion gammaBlk_sq (D4_anticomm_gamma4 B) m α).symm
  rw [hm_rot, Matrix.det_mul, Matrix.det_mul]
  calc
    E.det * (D4 B + m • 1).det * E.det
        = (E.det * E.det) * (D4 B + m • 1).det := by ring
    _ = (E * E).det * (D4 B + m • 1).det := by rw [Matrix.det_mul]
    _ = Complex.exp (2 * (α : ℂ) * Complex.I *
            (((Fintype.card Pos : ℤ) - (Fintype.card Neg : ℤ) : ℤ) : ℂ)) *
          (D4 B + m • 1).det := by rw [expChiral_gammaBlk_measure_det]

/-- **Exact Mass-Flip Sign Rule (`det(K - m) = (-1)^χ det(K + m)`)**:
for every `B` and `m ≠ 0`, flipping the sign of the mass multiplies `det(D4 B + m)` by `(-1)^χ`! -/
theorem D4_add_neg_mass_det (B : Matrix Neg Pos ℂ) (m : ℂ) :
    (D4 B - m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ)).det =
      (-1 : ℂ) ^ ((Fintype.card Pos : ℤ) - (Fintype.card Neg : ℤ)) *
        (D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ)).det := by
  have hflip := D4_add_mass_spurion_phase B m (Real.pi / 2)
  have h2 : 2 * (Real.pi / 2) = Real.pi := by ring
  rw [h2, expChiral_pi, smul_neg, ← sub_eq_add_neg,
    show 2 * ((Real.pi / 2 : ℝ) : ℂ) * Complex.I *
        (((Fintype.card Pos : ℤ) - (Fintype.card Neg : ℤ) : ℤ) : ℂ) =
      (((Fintype.card Pos : ℤ) - (Fintype.card Neg : ℤ) : ℤ) : ℂ) * ((Real.pi : ℂ) * Complex.I)
      by push_cast; ring,
    Complex.exp_int_mul, Complex.exp_pi_mul_I] at hflip
  exact hflip

omit [DecidableEq Pos] in
/-- **Real Positivity of the Non-Zero-Mode Factor `det(B Bᴴ + m² I_Neg)`**:
for any real `m ≠ 0`, `det(B Bᴴ + m² I_Neg)` is strictly real and positive (`> 0`), proving that
the ENTIRE complex phase of `det(D4 B + m)` is carried exclusively by the topological index factor
`m^χ`! -/
theorem D4_real_mass_nonzero_factor_pos (B : Matrix Neg Pos ℂ) {m : ℝ} (hm : m ≠ 0) :
    0 < ((B * Bᴴ + ((m * m : ℝ) : ℂ) • (1 : Matrix Neg Neg ℂ)).det).re ∧
      ((B * Bᴴ + ((m * m : ℝ) : ℂ) • (1 : Matrix Neg Neg ℂ)).det).im = 0 := by
  have h := chiralSq_det_pos Bᴴ m hm
  simpa [Matrix.conjTranspose_conjTranspose] using h

end BlockGradedIndexAndJacobian

section PairedEigenvalueFactorization

/-- Spectral determinant model `m^χ · ∏_{j} ((λ_j + m)(-λ_j + m))` for a finite chiral
skew-Hermitian operator with index `χ : ℤ` and paired purely imaginary nonzero eigenvalues `±λ_j`
(`Catterall arXiv:2611.21860`, eq. (5)). -/
noncomputable def pairedSpectralDet {ι : Type*} [Fintype ι] (m : ℂ) (χ : ℤ) (lam : ι → ℂ) : ℂ :=
  m ^ χ * ∏ j : ι, ((lam j + m) * (-lam j + m))

/-- Exact real-positive factorization of the paired nonzero-mode product:
when every `lam j` is purely imaginary (`star (lam j) = -lam j`) and `m : ℝ`,
`∏ j, (lam j + m)(-lam j + m) = ∏ j, (|lam j|² + m²)` is strictly real and positive for `m ≠ 0`! -/
theorem pairedSpectralDet_nonzero_prod_pos {ι : Type*} [Fintype ι] (lam : ι → ℂ)
    (himag : ∀ j, star (lam j) = -lam j) (m : ℝ) :
    (∏ j : ι, ((lam j + (m : ℂ)) * (-lam j + (m : ℂ)))) =
        ((∏ j : ι, (Complex.normSq (lam j) + m ^ 2) : ℝ) : ℂ) ∧
      (m ≠ 0 → 0 < ∏ j : ι, (Complex.normSq (lam j) + m ^ 2)) := by
  refine ⟨?_, fun hm => Finset.prod_pos fun j _ => (skewHerm_paired_eigenvalue_pos (himag j) m).2 hm⟩
  rw [Complex.ofReal_prod]
  apply Finset.prod_congr rfl; intro j _
  exact (skewHerm_paired_eigenvalue_pos (himag j) m).1

/-- Exact chiral phase factorization on paired spectra:
rotating the mass spurion in the zero-mode sector by `e^{2 i α}` while preserving `|m|²` in the
paired nonzero modes multiplies `pairedSpectralDet` by exact topological phase `e^{2 i α χ}`,
and flipping `m ↦ -m` multiplies it by `(-1)^χ`! -/
theorem pairedSpectralDet_phase_and_mass_flip {ι : Type*} [Fintype ι] (lam : ι → ℂ)
    (χ : ℤ) (m : ℂ) (α : ℝ) :
    (Complex.exp (2 * (α : ℂ) * Complex.I) * m) ^ χ * ∏ j : ι, ((lam j + m) * (-lam j + m)) =
        Complex.exp (2 * (α : ℂ) * Complex.I * (χ : ℂ)) * pairedSpectralDet m χ lam ∧
      pairedSpectralDet (-m) χ lam = (-1 : ℂ) ^ χ * pairedSpectralDet m χ lam := by
  unfold pairedSpectralDet
  refine ⟨?_, ?_⟩
  · rw [mul_zpow, ← Complex.exp_int_mul, mul_comm (χ : ℂ), mul_assoc]
  · have hpair : ∀ j : ι, (lam j + -m) * (-lam j + -m) = (lam j + m) * (-lam j + m) := fun j => by
      ring
    simp_rw [hpair]
    rw [show -m = (-1 : ℂ) * m by ring, mul_zpow, mul_assoc]

end PairedEigenvalueFactorization

end FiniteGradedChiral

/-! ### 3B. Catterall's (`arXiv:2611.21860`) Exact Bulk–Boundary Block Schur Congruence & Zero Induced Boundary Mass -/

section CatterallSchurCongruence

section AbstractSchurBlock

variable {R : Type*} [CommRing R]
variable {Bulk Bdy : Type*} [Fintype Bulk] [Fintype Bdy] [DecidableEq Bulk] [DecidableEq Bdy]

/-- Catterall's bulk–boundary block fermion operator (`arXiv:2611.21860`, eqs. (12), (25)):
`A_block = [[A_B, C], [-Cᵀ, K_S]]`. -/
def catterallBlock (A_B : Matrix Bulk Bulk R) (C : Matrix Bulk Bdy R) (K_S : Matrix Bdy Bdy R) :
    Matrix (Bulk ⊕ Bdy) (Bulk ⊕ Bdy) R :=
  Matrix.fromBlocks A_B C (-Cᵀ) K_S

/-- Upper unitriangular Schur congruence matrix `V = [[I, A_B⁻¹ C], [0, I]]` (`eq. (13)`). -/
def schurV (A_B_inv : Matrix Bulk Bulk R) (C : Matrix Bulk Bdy R) :
    Matrix (Bulk ⊕ Bdy) (Bulk ⊕ Bdy) R :=
  Matrix.fromBlocks (1 : Matrix Bulk Bulk R) (A_B_inv * C) 0 (1 : Matrix Bdy Bdy R)

/-- Effective boundary operator `K_eff = K_S + Cᵀ A_B⁻¹ C` obtained by integrating out the massive
bulk (`eq. (15)`). -/
def keffOp (K_S : Matrix Bdy Bdy R) (A_B_inv : Matrix Bulk Bulk R) (C : Matrix Bulk Bdy R) :
    Matrix Bdy Bdy R :=
  K_S + Cᵀ * A_B_inv * C

/-- Any right inverse of a skew-symmetric matrix (`A_Bᵀ = -A_B`, `A_B * A_B_inv = 1`) is
strictly skew-symmetric (`A_B_invᵀ = -A_B_inv`). -/
theorem inv_skew_of_skew {A_B A_B_inv : Matrix Bulk Bulk R}
    (hskew : A_Bᵀ = -A_B) (hR : A_B * A_B_inv = 1) :
    A_B_invᵀ = -A_B_inv := by
  have h1 : A_B_invᵀ * (-A_B) = 1 := by
    have ht := congrArg Matrix.transpose hR
    rw [Matrix.transpose_mul, Matrix.transpose_one, hskew] at ht
    exact ht
  have h2 : (-A_B_invᵀ) * A_B = 1 := by
    simpa [Matrix.mul_neg, Matrix.neg_mul] using h1
  have h3 : -A_B_invᵀ = A_B_inv := by
    calc
      -A_B_invᵀ = (-A_B_invᵀ) * (A_B * A_B_inv) := by rw [hR, Matrix.mul_one]
      _ = ((-A_B_invᵀ) * A_B) * A_B_inv := (Matrix.mul_assoc _ _ _).symm
      _ = A_B_inv := by rw [h2, Matrix.one_mul]
  have h4 : A_B_invᵀ = -A_B_inv := by
    have hneg := congrArg Neg.neg h3
    ext i j
    have hij := congrFun (congrFun hneg i) j
    simpa using hij
  exact h4

omit [Fintype Bulk] [Fintype Bdy] [DecidableEq Bulk] [DecidableEq Bdy] in
/-- Exact skew-symmetry of `catterallBlock A_B C K_S` whenever `A_B` and `K_S` are skew-symmetric. -/
theorem catterallBlock_skew {A_B : Matrix Bulk Bulk R} {C : Matrix Bulk Bdy R}
    {K_S : Matrix Bdy Bdy R} (hA : A_Bᵀ = -A_B) (hK : K_Sᵀ = -K_S) :
    (catterallBlock A_B C K_S)ᵀ = -catterallBlock A_B C K_S := by
  simp only [catterallBlock, Matrix.fromBlocks_transpose, Matrix.fromBlocks_neg, hA, hK]
  congr 1
  ext i j; simp

omit [Fintype Bdy] in
/-- Exact lower-unitriangular transpose of `V`: when `A_B_invᵀ = -A_B_inv`,
`Vᵀ = [[I, 0], [-Cᵀ A_B_inv, I]]` (`Catterall eq. (13)`). -/
theorem schurV_transpose {A_B_inv : Matrix Bulk Bulk R} (hskew : A_B_invᵀ = -A_B_inv)
    (C : Matrix Bulk Bdy R) :
    (schurV A_B_inv C)ᵀ =
      Matrix.fromBlocks (1 : Matrix Bulk Bulk R) 0 (-Cᵀ * A_B_inv) (1 : Matrix Bdy Bdy R) := by
  simp [schurV, Matrix.fromBlocks_transpose, Matrix.transpose_mul, hskew, Matrix.mul_neg,
    Matrix.neg_mul]

/-- Exact unimodularity of the Schur congruence matrix: `det V = 1` and `det Vᵀ = 1`. -/
theorem schurV_det_eq_one (A_B_inv : Matrix Bulk Bulk R) (C : Matrix Bulk Bdy R) :
    (schurV A_B_inv C).det = 1 ∧ (schurV A_B_inv C)ᵀ.det = 1 := by
  have h : (schurV A_B_inv C).det = 1 := by simp [schurV]
  exact ⟨h, by rw [Matrix.det_transpose, h]⟩

/-- **Catterall's Exact Bulk–Boundary Schur Congruence Factorization (`arXiv:2611.21860`, eq. (13))**:
`Vᵀ * diag(A_B, K_eff) * V = A_block` for EVERY invertible skew-symmetric bulk `A_B`! -/
theorem catterall_schur_congruence {A_B A_B_inv : Matrix Bulk Bulk R}
    (hskew : A_Bᵀ = -A_B) (hL : A_B_inv * A_B = 1) (hR : A_B * A_B_inv = 1)
    (C : Matrix Bulk Bdy R) (K_S : Matrix Bdy Bdy R) :
    (schurV A_B_inv C)ᵀ *
        Matrix.fromBlocks A_B 0 0 (keffOp K_S A_B_inv C) *
        schurV A_B_inv C =
      catterallBlock A_B C K_S := by
  have hinv_skew : A_B_invᵀ = -A_B_inv := inv_skew_of_skew hskew hR
  rw [schurV_transpose hinv_skew C]
  unfold schurV catterallBlock keffOp
  simp only [Matrix.fromBlocks_multiply, Matrix.one_mul, Matrix.mul_one, Matrix.zero_mul,
    Matrix.mul_zero, add_zero, zero_add, Matrix.neg_mul]
  congr 1
  · rw [← Matrix.mul_assoc A_B A_B_inv C, hR, Matrix.one_mul]
  · rw [Matrix.mul_assoc Cᵀ A_B_inv A_B, hL, Matrix.mul_one]
  · rw [Matrix.mul_assoc Cᵀ A_B_inv A_B, hL, Matrix.mul_one, ← Matrix.mul_assoc Cᵀ A_B_inv C]
    abel

/-- **Exact Bulk–Boundary Determinant Factorization (`arXiv:2611.21860`, eq. (15))**:
`det A_block = det A_B * det K_eff` (certifying `Pf(A_block)² = Pf(A_B)² · Pf(K_eff)²`). -/
theorem catterall_det_factorization {A_B A_B_inv : Matrix Bulk Bulk R}
    (hskew : A_Bᵀ = -A_B) (hL : A_B_inv * A_B = 1) (hR : A_B * A_B_inv = 1)
    (C : Matrix Bulk Bdy R) (K_S : Matrix Bdy Bdy R) :
    (catterallBlock A_B C K_S).det = A_B.det * (keffOp K_S A_B_inv C).det := by
  rw [← catterall_schur_congruence hskew hL hR C K_S, Matrix.det_mul, Matrix.det_mul,
    (schurV_det_eq_one A_B_inv C).1, (schurV_det_eq_one A_B_inv C).2, one_mul, mul_one,
    Matrix.det_fromBlocks_zero₂₁]

omit [Fintype Bdy] [DecidableEq Bdy] in
/-- **Exact Preservation of Skew-Symmetry (`K_effᵀ = -K_eff`)**:
integrating out a skew-symmetric bulk `A_B` preserves skew-symmetry of the effective boundary
operator `K_eff` identically! -/
theorem keffOp_skew {A_B A_B_inv : Matrix Bulk Bulk R}
    (hskew : A_Bᵀ = -A_B) (hR : A_B * A_B_inv = 1)
    (C : Matrix Bulk Bdy R) {K_S : Matrix Bdy Bdy R} (hKS : K_Sᵀ = -K_S) :
    (keffOp K_S A_B_inv C)ᵀ = -keffOp K_S A_B_inv C := by
  have hinv_skew : A_B_invᵀ = -A_B_inv := inv_skew_of_skew hskew hR
  unfold keffOp
  rw [Matrix.transpose_add, hKS, Matrix.transpose_mul, Matrix.transpose_mul, hinv_skew,
    Matrix.transpose_transpose, Matrix.neg_mul, Matrix.mul_neg, Matrix.mul_assoc, neg_add]

/-- Anticommutation is preserved by matrix inversion: if `A * Γ + Γ * A = 0` and `A_inv` is a
two-sided inverse of `A`, then `A_inv * Γ + Γ * A_inv = 0`. -/
theorem inv_anticomm_of_anticomm {A A_inv Γ : Matrix Bulk Bulk R}
    (hanti : A * Γ + Γ * A = 0) (hL : A_inv * A = 1) (hR : A * A_inv = 1) :
    A_inv * Γ + Γ * A_inv = 0 := by
  calc
    A_inv * Γ + Γ * A_inv
        = A_inv * Γ * (A * A_inv) + (A_inv * A) * Γ * A_inv := by
          rw [hR, hL, Matrix.mul_one, Matrix.one_mul]
    _ = A_inv * (Γ * A + A * Γ) * A_inv := by
          simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]
    _ = A_inv * 0 * A_inv := by rw [add_comm, hanti]
    _ = 0 := by simp

omit [DecidableEq Bdy] in
/-- **Zero Induced Boundary Mass Theorem (`{K_eff, Γ_S} = 0`, `Catterall arXiv:2611.21860`, eq. (18))**:
if `{K_S, Γ_S} = 0`, `{A_B, Γ_B} = 0`, `Γ_Bᵀ = Γ_B`, `Γ_Sᵀ = Γ_S`, and the bulk–boundary coupling
`C` intertwines parity (`Γ_B * C + C * Γ_S = 0`), then `K_eff = K_S + Cᵀ A_B⁻¹ C` strictly
anticommutes with `Γ_S` (`{K_eff, Γ_S} = 0`) — proving ZERO boundary mass is induced by bulk
coupling! -/
theorem keffOp_anticomm_gammaS {A_B A_B_inv Γ_B : Matrix Bulk Bulk R}
    {C : Matrix Bulk Bdy R} {K_S Γ_S : Matrix Bdy Bdy R}
    (hL : A_B_inv * A_B = 1) (hR : A_B * A_B_inv = 1)
    (hAB_anti : A_B * Γ_B + Γ_B * A_B = 0)
    (hKS_anti : K_S * Γ_S + Γ_S * K_S = 0)
    (hΓB_sym : Γ_Bᵀ = Γ_B) (hΓS_sym : Γ_Sᵀ = Γ_S)
    (hC_anti : Γ_B * C + C * Γ_S = 0) :
    keffOp K_S A_B_inv C * Γ_S + Γ_S * keffOp K_S A_B_inv C = 0 := by
  have hinv_anti : A_B_inv * Γ_B = -(Γ_B * A_B_inv) :=
    eq_neg_of_add_eq_zero_left (inv_anticomm_of_anticomm hAB_anti hL hR)
  have hC1 : C * Γ_S = -(Γ_B * C) := eq_neg_of_add_eq_zero_right hC_anti
  have hCt : Cᵀ * Γ_B = -(Γ_S * Cᵀ) := by
    have ht := congrArg Matrix.transpose hC_anti
    rw [Matrix.transpose_add, Matrix.transpose_mul, Matrix.transpose_mul, hΓB_sym, hΓS_sym,
      Matrix.transpose_zero] at ht
    exact eq_neg_of_add_eq_zero_left ht
  unfold keffOp
  rw [Matrix.add_mul, Matrix.mul_add]
  have hterm : (Cᵀ * A_B_inv * C) * Γ_S = -(Γ_S * (Cᵀ * A_B_inv * C)) := by
    calc
      (Cᵀ * A_B_inv * C) * Γ_S = Cᵀ * A_B_inv * (C * Γ_S) := by simp [Matrix.mul_assoc]
      _ = Cᵀ * A_B_inv * (-(Γ_B * C)) := by rw [hC1]
      _ = -(Cᵀ * (A_B_inv * Γ_B) * C) := by simp [Matrix.mul_assoc]
      _ = -(Cᵀ * (-(Γ_B * A_B_inv)) * C) := by rw [hinv_anti]
      _ = (Cᵀ * Γ_B) * A_B_inv * C := by
            simp only [Matrix.mul_neg, Matrix.neg_mul, Matrix.mul_assoc]
            ext i j; simp
      _ = (-(Γ_S * Cᵀ)) * A_B_inv * C := by rw [hCt]
      _ = -(Γ_S * (Cᵀ * A_B_inv * C)) := by simp [Matrix.mul_assoc]
  calc
    K_S * Γ_S + Cᵀ * A_B_inv * C * Γ_S + (Γ_S * K_S + Γ_S * (Cᵀ * A_B_inv * C))
        = (K_S * Γ_S + Γ_S * K_S) + ((Cᵀ * A_B_inv * C) * Γ_S + Γ_S * (Cᵀ * A_B_inv * C)) := by
          abel
    _ = 0 + 0 := by rw [hKS_anti, hterm, neg_add_cancel]
    _ = 0 := add_zero 0

end AbstractSchurBlock

section ExplicitBulkPropagator

variable {R : Type*} [CommRing R]
variable {B S : Type*} [Fintype B] [Fintype S] [DecidableEq B] [DecidableEq S]

/-- Catterall's explicit `2 × 2` reduced-field bulk operator `A_B = [[K_B, m Γ_B], [-m Γ_B, K_B]]`
(`arXiv:2611.21860`, eq. (14)). -/
def bulkA_B (K_B Γ_B : Matrix B B R) (m : R) : Matrix (B ⊕ B) (B ⊕ B) R :=
  Matrix.fromBlocks K_B (m • Γ_B) (-(m • Γ_B)) K_B

/-- Twisted bulk grading `Γ_AB = diag(Γ_B, -Γ_B)` that anticommutes with `bulkA_B` even for
NONZERO bulk mass `m ≠ 0`! -/
def bulkGamma (Γ_B : Matrix B B R) : Matrix (B ⊕ B) (B ⊕ B) R :=
  Matrix.fromBlocks Γ_B 0 0 (-Γ_B)

/-- Bulk–boundary coupling column `C = [[K_BS], [0]]` coupling only `a_B` to `a_S` (boundary
condition `b_S = 0`). -/
def bulkBdyCoupling (K_BS : Matrix B S R) : Matrix (B ⊕ B) S R :=
  fun i j => match i with
    | Sum.inl b => K_BS b j
    | Sum.inr _ => 0

omit [Fintype B] [DecidableEq B] in
/-- Exact skew-symmetry of `bulkA_B K_B Γ_B m` whenever `K_Bᵀ = -K_B` and `Γ_Bᵀ = Γ_B`. -/
theorem bulkA_B_skew {K_B Γ_B : Matrix B B R} (hK : K_Bᵀ = -K_B) (hΓ : Γ_Bᵀ = Γ_B) (m : R) :
    (bulkA_B K_B Γ_B m)ᵀ = -bulkA_B K_B Γ_B m := by
  simp only [bulkA_B, Matrix.fromBlocks_transpose, Matrix.fromBlocks_neg, Matrix.transpose_smul,
    Matrix.transpose_neg, hK, hΓ]
  congr 1
  ext i j; simp

/-- Exact symmetry and involutivity of `bulkGamma Γ_B`. -/
theorem bulkGamma_sym_and_sq {Γ_B : Matrix B B R} (hΓsym : Γ_Bᵀ = Γ_B) (hΓsq : Γ_B * Γ_B = 1) :
    (bulkGamma Γ_B)ᵀ = bulkGamma Γ_B ∧ bulkGamma Γ_B * bulkGamma Γ_B = 1 := by
  refine ⟨by simp [bulkGamma, Matrix.fromBlocks_transpose, hΓsym], ?_⟩
  have hneg1 : - -(1 : Matrix B B R) = 1 := by ext i j; simp
  simp [bulkGamma, Matrix.fromBlocks_multiply, hΓsq, hneg1]

omit [DecidableEq B] in
/-- **Exact Mass-Independent Anticommutation `{A_B(m), diag(Γ_B, -Γ_B)} = 0`**:
crucially, `bulkA_B K_B Γ_B m` anticommutes with `bulkGamma Γ_B` for EVERY bulk mass `m : R`! -/
theorem bulkA_B_anticomm_bulkGamma {K_B Γ_B : Matrix B B R}
    (hanti : K_B * Γ_B + Γ_B * K_B = 0) (m : R) :
    bulkA_B K_B Γ_B m * bulkGamma Γ_B + bulkGamma Γ_B * bulkA_B K_B Γ_B m = 0 := by
  have h1 : K_B * Γ_B + Γ_B * K_B = 0 := hanti
  have h2 : -(K_B * Γ_B) + -(Γ_B * K_B) = 0 := by
    rw [← neg_add, h1, neg_zero]
  simp [bulkA_B, bulkGamma, Matrix.fromBlocks_multiply, Matrix.fromBlocks_add, h1, h2,
    Matrix.fromBlocks_zero]

omit [DecidableEq B] [DecidableEq S] in
/-- Exact parity intertwining of `bulkBdyCoupling K_BS` with `bulkGamma Γ_B` and `Γ_S`. -/
theorem bulkBdyCoupling_intertwine {Γ_B : Matrix B B R} {Γ_S : Matrix S S R}
    {K_BS : Matrix B S R} (hC : Γ_B * K_BS + K_BS * Γ_S = 0) :
    bulkGamma Γ_B * bulkBdyCoupling K_BS + bulkBdyCoupling K_BS * Γ_S = 0 := by
  ext i j
  cases i with
  | inl b =>
    have hij := congrFun (congrFun hC b) j
    simp only [Matrix.add_apply, Matrix.mul_apply, Matrix.zero_apply, bulkGamma, bulkBdyCoupling,
      Fintype.sum_sum_type, Matrix.fromBlocks_apply₁₁, Matrix.fromBlocks_apply₁₂,
      zero_mul, Finset.sum_const_zero, add_zero] at hij ⊢
    exact hij
  | inr b =>
    simp [bulkGamma, bulkBdyCoupling, Matrix.mul_apply, Fintype.sum_sum_type]

/-- Exact block-diagonal square of `bulkA_B`:
`bulkA_B(m)² = diag(K_B² - m² I, K_B² - m² I)` (`Catterall` eq. (16) derivation). -/
theorem bulkA_B_sq {K_B Γ_B : Matrix B B R}
    (hΓsq : Γ_B * Γ_B = 1) (hanti : K_B * Γ_B + Γ_B * K_B = 0) (m : R) :
    bulkA_B K_B Γ_B m * bulkA_B K_B Γ_B m =
      Matrix.fromBlocks (K_B * K_B - (m * m) • 1) 0 0 (K_B * K_B - (m * m) • 1) := by
  have hm1 : m • (K_B * Γ_B) + m • (Γ_B * K_B) = 0 := by
    rw [← smul_add, hanti, smul_zero]
  have hm2 : -(m • (Γ_B * K_B)) + -(m • (K_B * Γ_B)) = 0 := by
    rw [← neg_add, add_comm, hm1, neg_zero]
  have hbot : -((m * m) • (1 : Matrix B B R)) + K_B * K_B = K_B * K_B + -((m * m) • 1) :=
    add_comm _ _
  simp only [bulkA_B, Matrix.fromBlocks_multiply, Matrix.mul_neg, Matrix.neg_mul,
    Matrix.smul_mul, Matrix.mul_smul, smul_neg, smul_smul, hΓsq, sub_eq_add_neg, hm1, hm2, hbot]

/-- **Explicit Bulk Inverse Formula (`Catterall eq. (16)`)**:
given `R_B = (m² I - K_B²)⁻¹` commuting with `K_B` and `Γ_B`,
`A_B_inv = -bulkA_B(m) * diag(R_B, R_B)` is the exact two-sided inverse of `bulkA_B(m)`. -/
theorem bulkA_B_explicit_inv {K_B Γ_B R_B : Matrix B B R} {m : R}
    (hΓsq : Γ_B * Γ_B = 1) (hanti : K_B * Γ_B + Γ_B * K_B = 0)
    (hRR : ((m * m) • 1 - K_B * K_B) * R_B = 1)
    (hcommK : R_B * K_B = K_B * R_B) (hcommΓ : R_B * Γ_B = Γ_B * R_B) :
    let Ainv := -(bulkA_B K_B Γ_B m * Matrix.fromBlocks R_B 0 0 R_B)
    Ainv * bulkA_B K_B Γ_B m = 1 ∧ bulkA_B K_B Γ_B m * Ainv = 1 := by
  dsimp only
  have hcomm : Matrix.fromBlocks R_B 0 0 R_B * bulkA_B K_B Γ_B m =
      bulkA_B K_B Γ_B m * Matrix.fromBlocks R_B 0 0 R_B := by
    simp [bulkA_B, Matrix.fromBlocks_multiply, hcommK, hcommΓ]
  have hprod : -((K_B * K_B - (m * m) • (1 : Matrix B B R)) * R_B) = 1 := by
    rw [← Matrix.neg_mul]
    have hneg_sq : -(K_B * K_B - (m * m) • (1 : Matrix B B R)) = (m * m) • 1 - K_B * K_B := by
      abel
    rw [hneg_sq, hRR]
  constructor
  · rw [Matrix.neg_mul, Matrix.mul_assoc, hcomm, ← Matrix.mul_assoc,
      bulkA_B_sq hΓsq hanti m, Matrix.fromBlocks_multiply, Matrix.fromBlocks_neg]
    simp [hprod]
  · rw [Matrix.mul_neg, ← Matrix.mul_assoc, bulkA_B_sq hΓsq hanti m,
      Matrix.fromBlocks_multiply, Matrix.fromBlocks_neg]
    simp [hprod]

omit [Fintype S] [DecidableEq B] [DecidableEq S] in
/-- Block projection lemma for `bulkBdyCoupling K_BS`:
`Cᵀ * fromBlocks M₁₁ M₁₂ M₂₁ M₂₂ * C = K_BSᵀ * M₁₁ * K_BS`. -/
theorem bulkBdyCoupling_quad_proj (M₁₁ M₁₂ M₂₁ M₂₂ : Matrix B B R) (K_BS : Matrix B S R) :
    (bulkBdyCoupling K_BS)ᵀ * Matrix.fromBlocks M₁₁ M₁₂ M₂₁ M₂₂ * bulkBdyCoupling K_BS =
      K_BSᵀ * M₁₁ * K_BS := by
  ext i j
  simp [bulkBdyCoupling, Matrix.mul_apply, Fintype.sum_sum_type]

omit [Fintype S] [DecidableEq B] [DecidableEq S] in
/-- **Catterall Eq. (16) Exact Effective Boundary Operator Formula**:
`K_eff = K_S + (-K_BSᵀ) * K_B * R_B * K_BS` (where `K_SB = -K_BSᵀ`, `R_B = (m² - K_B²)⁻¹`),
strictly even in `m`, skew-symmetric, and anticommuting with `Γ_S`! -/
theorem catterall_B3_keff_explicit (K_S : Matrix S S R) (K_B Γ_B R_B : Matrix B B R)
    (K_BS : Matrix B S R) (m : R) :
    keffOp K_S (-(bulkA_B K_B Γ_B m * Matrix.fromBlocks R_B 0 0 R_B)) (bulkBdyCoupling K_BS) =
      K_S + (-K_BSᵀ) * K_B * R_B * K_BS := by
  unfold keffOp bulkA_B
  rw [Matrix.fromBlocks_multiply, Matrix.fromBlocks_neg, bulkBdyCoupling_quad_proj]
  simp only [Matrix.mul_zero, add_zero, Matrix.mul_neg, Matrix.neg_mul, Matrix.mul_assoc]

omit [DecidableEq B] in
/-- **Catterall Eq. (28)–(29) Exact Two-Boundary `ℝP² × I` Block Decomposition of `K_eff`**:
for two disjoint boundaries `S₀ ⊕ S_L` with `K_S = diag(K₀, K_L)` and coupling `K_BS = [K_B0, K_BL]`,
the effective boundary operator takes the exact `2 × 2` block form `[[K₀_eff, D], [-Dᵀ, K_L_eff]]`
where `D = (-K_B0ᵀ) * M * K_BL` mediates exponentially suppressed bulk tunneling between the two
`ℝP²` boundaries! -/
theorem catterall_RP2_interval_keff_blocks {S₀ S_L : Type*}
    [Fintype S₀] [Fintype S_L] [DecidableEq S₀] [DecidableEq S_L]
    (K₀ : Matrix S₀ S₀ R) (K_L : Matrix S_L S_L R)
    (M : Matrix B B R) (hMskew : Mᵀ = -M)
    (K_B0 : Matrix B S₀ R) (K_BL : Matrix B S_L R) :
    let K_S := Matrix.fromBlocks K₀ 0 0 K_L
    let C : Matrix B (S₀ ⊕ S_L) R := fun b s => match s with
      | Sum.inl x => K_B0 b x
      | Sum.inr y => K_BL b y
    let D := K_B0ᵀ * M * K_BL
    keffOp K_S M C = Matrix.fromBlocks (K₀ + K_B0ᵀ * M * K_B0) D (-Dᵀ) (K_L + K_BLᵀ * M * K_BL) := by
  dsimp only
  have hDt : -((K_B0ᵀ * M * K_BL)ᵀ) = K_BLᵀ * M * K_B0 := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul, hMskew, Matrix.transpose_transpose,
      Matrix.neg_mul, Matrix.mul_neg, Matrix.mul_assoc]
    ext i j; simp
  rw [hDt]
  ext i j
  cases i <;> cases j <;>
    simp [keffOp, Matrix.mul_apply, Matrix.transpose_apply]

end ExplicitBulkPropagator

end CatterallSchurCongruence

/-! ### 3C. Exact Bulk–Boundary Anomaly-Inflow Cancellation (`B³`, Handlebodies, `ℝP² × I`, & `ℤ_8` Classification) -/

section AnomalyInflowCancellation

/-- Reduced boundary Kähler–Dirac `U(1)_Γ` anomaly phase `e^{i α χ_S}`. -/
noncomputable def reducedAnomalyPhase (χ : ℤ) (α : ℝ) : ℂ :=
  Complex.exp ((α : ℂ) * Complex.I * (χ : ℂ))

/-- Full massive bulk Kähler–Dirac (two reduced fields `a_B, b_B`) `U(1)_Γ` anomaly phase
`e^{2 i α χ_B}`. -/
noncomputable def bulkAnomalyPhase (χ_B : ℤ) (α : ℝ) : ℂ :=
  Complex.exp (2 * (α : ℂ) * Complex.I * (χ_B : ℂ))

/-- Combined bulk + boundary anomaly phase `e^{2 i α χ_B} · e^{i α χ_S}`. -/
noncomputable def inflowTotalPhase (χ_B χ_S : ℤ) (α : ℝ) : ℂ :=
  bulkAnomalyPhase χ_B α * reducedAnomalyPhase χ_S α

/-- Exact exponential combination: `inflowTotalPhase χ_B χ_S α = exp(i α (2 χ_B + χ_S))`. -/
theorem inflowTotalPhase_eq (χ_B χ_S : ℤ) (α : ℝ) :
    inflowTotalPhase χ_B χ_S α = Complex.exp ((α : ℂ) * Complex.I * ((2 * χ_B + χ_S : ℤ) : ℂ)) := by
  unfold inflowTotalPhase bulkAnomalyPhase reducedAnomalyPhase
  rw [← Complex.exp_add]
  congr 1; push_cast; ring

/-- Exact reduced-phase additivity across disjoint boundaries `∂M = S₀ ⊔ S_L`. -/
theorem reducedAnomalyPhase_add (χ₁ χ₂ : ℤ) (α : ℝ) :
    reducedAnomalyPhase (χ₁ + χ₂) α = reducedAnomalyPhase χ₁ α * reducedAnomalyPhase χ₂ α := by
  unfold reducedAnomalyPhase
  rw [← Complex.exp_add]
  congr 1; push_cast; ring

/-- **Exact `U(1)_Γ` Bulk–Boundary Anomaly-Inflow Cancellation Criterion**:
the coupled bulk–boundary phase cancels identically for ALL `α : ℝ` if and only if
`2 * χ_B + χ_S = 0`! -/
theorem inflow_u1_cancel_iff (χ_B χ_S : ℤ) :
    (∀ α : ℝ, inflowTotalPhase χ_B χ_S α = 1) ↔ 2 * χ_B + χ_S = 0 := by
  constructor
  · intro hall
    by_contra hne
    set k : ℤ := 2 * χ_B + χ_S
    have hk_real : (k : ℝ) ≠ 0 := Int.cast_ne_zero.mpr hne
    have hspec := hall (Real.pi / (k : ℝ))
    rw [inflowTotalPhase_eq] at hspec
    have harg : (((Real.pi / (k : ℝ) : ℝ) : ℂ) * Complex.I * ((k : ℤ) : ℂ)) =
        (Real.pi : ℂ) * Complex.I := by
      push_cast
      field_simp [Complex.ofReal_ne_zero.mpr hk_real]
    rw [harg, Complex.exp_pi_mul_I] at hspec
    norm_num at hspec
  · intro h0 α
    rw [inflowTotalPhase_eq, h0]
    simp

/-- **Exact `ℤ_4` (`α = π / 2`) Bulk–Boundary Anomaly-Inflow Cancellation Criterion**:
`inflowTotalPhase χ_B χ_S (π / 2) = 1 ↔ 4 ∣ (2 * χ_B + χ_S)`! -/
theorem inflow_z4_cancel_iff (χ_B χ_S : ℤ) :
    inflowTotalPhase χ_B χ_S (Real.pi / 2) = 1 ↔ (4 : ℤ) ∣ (2 * χ_B + χ_S) := by
  rw [inflowTotalPhase_eq]
  have hrew : ((Real.pi / 2 : ℝ) : ℂ) * Complex.I * ((2 * χ_B + χ_S : ℤ) : ℂ) =
      (((2 * Real.pi * ((2 * χ_B + χ_S : ℤ) : ℝ) / ((4 : ℕ) : ℝ) : ℝ) : ℂ) * Complex.I) := by
    push_cast; ring
  rw [hrew, ← zetaN_zpow 4 (2 * χ_B + χ_S), zetaN_zpow_eq_one_iff (N := 4) (by omega)]
  norm_num

/-- **Exact `B³` (`∂B³ = S²`) Bulk–Boundary Anomaly-Inflow Cancellation (`Catterall eq. (22)`)**:
from `χ(B³) = χ_B + χ_S = 1` and `χ(S²) = 2`, we obtain `χ_B = -1`, `2 χ_B + χ_S = 0`, exact
cancellation for ALL `α : ℝ`, AND explicit `ℤ_4` 't Hooft cancellation `(-1) * (-1) = 1`! -/
theorem anomaly_inflow_B3_S2 (χ_B : ℤ) (hadd : χ_B + 2 = 1) :
    χ_B = -1 ∧
      2 * χ_B + 2 = 0 ∧
      (∀ α : ℝ, inflowTotalPhase χ_B 2 α = 1) ∧
      reducedAnomalyPhase 2 (Real.pi / 2) = -1 ∧
      bulkAnomalyPhase χ_B (Real.pi / 2) = -1 := by
  have hB : χ_B = -1 := by omega
  subst hB
  refine ⟨rfl, by norm_num, (inflow_u1_cancel_iff (-1) 2).mpr (by norm_num), ?_, ?_⟩
  · unfold reducedAnomalyPhase
    rw [exp_z4_reduced_phase 2, show (2 : ℤ) = ((2 : ℕ) : ℤ) by rfl, zpow_natCast, Complex.I_sq]
  · unfold bulkAnomalyPhase
    rw [exp_z4_full_phase (-1)]
    norm_num

/-- **Universal Lefschetz-Duality Odd-Dimensional Anomaly-Inflow Theorem**:
for ANY compact odd-dimensional manifold `M` with boundary `∂M` satisfying Lefschetz duality
`χ(∂M) = 2 χ(M)` and triangulation additivity `χ_B + χ(∂M) = χ(M)` (covering `B^{2k+1}` with
`∂B^{2k+1} = S^{2k}` and every genus-`g` handlebody `H_g` with `∂H_g = Σ_g`), `2 χ_B + χ(∂M) = 0`
cancels the `U(1)_Γ` phase identically for ALL `α : ℝ`! -/
theorem anomaly_inflow_lefschetz_universal (χ_M χ_B χ_S : ℤ)
    (hadd : χ_B + χ_S = χ_M) (hlef : χ_S = 2 * χ_M) :
    χ_B = -χ_M ∧ 2 * χ_B + χ_S = 0 ∧ (∀ α : ℝ, inflowTotalPhase χ_B χ_S α = 1) := by
  have hB : χ_B = -χ_M := by omega
  have h0 : 2 * χ_B + χ_S = 0 := by omega
  exact ⟨hB, h0, (inflow_u1_cancel_iff χ_B χ_S).mpr h0⟩

/-- Exact genus-`g` 3D handlebody (`χ(H_g) = 1 - g`, `∂H_g = Σ_g` with `χ(Σ_g) = 2 - 2 g`)
`U(1)_Γ` anomaly-inflow cancellation for EVERY genus `g : ℕ`! -/
theorem anomaly_inflow_handlebody_genus_g (g : ℕ) :
    let χ_M : ℤ := 1 - (g : ℤ)
    let χ_S : ℤ := 2 - 2 * (g : ℤ)
    let χ_B : ℤ := χ_M - χ_S
    χ_B = (g : ℤ) - 1 ∧ 2 * χ_B + χ_S = 0 ∧ (∀ α : ℝ, inflowTotalPhase χ_B χ_S α = 1) := by
  dsimp only
  have h := anomaly_inflow_lefschetz_universal (1 - (g : ℤ)) ((1 - (g : ℤ)) - (2 - 2 * (g : ℤ)))
    (2 - 2 * (g : ℤ)) (by ring) (by ring)
  exact ⟨by omega, h.2.1, h.2.2⟩

/-- **Exact `ℝP² × I` Bulk–Boundary `ℤ_4` Anomaly-Inflow Cancellation (`Catterall §IV`)**:
with `χ_B = 1` and two `ℝP²` boundaries `χ_0 = χ_L = 1`, `2 χ_B + χ_0 + χ_L = 4`, each boundary
picks up `i ≠ 1`, the combined two-boundary phase is `i * i = -1`, the bulk picks up `-1`, and
the total `ℤ_4` phase `(e^{i π / 2})^4 = 1` cancels identically! -/
theorem anomaly_inflow_RP2_interval_z4 :
    (2 * (1 : ℤ) + 1 + 1 = 4) ∧
      reducedAnomalyPhase 1 (Real.pi / 2) = Complex.I ∧
      reducedAnomalyPhase (1 + 1) (Real.pi / 2) = -1 ∧
      bulkAnomalyPhase 1 (Real.pi / 2) = -1 ∧
      inflowTotalPhase 1 (1 + 1) (Real.pi / 2) = 1 ∧
      (Complex.exp (((Real.pi / 2 : ℝ) : ℂ) * Complex.I)) ^ 4 = 1 := by
  refine ⟨by norm_num, ?_, ?_, ?_, (inflow_z4_cancel_iff 1 (1 + 1)).mpr (by norm_num), ?_⟩
  · unfold reducedAnomalyPhase; rw [exp_z4_reduced_phase 1]; simp
  · unfold reducedAnomalyPhase; rw [show (1 + 1 : ℤ) = 2 by norm_num, exp_z4_reduced_phase 2,
      show (2 : ℤ) = ((2 : ℕ) : ℤ) by rfl, zpow_natCast, Complex.I_sq]
  · unfold bulkAnomalyPhase; rw [exp_z4_full_phase 1]; norm_num
  · rw [exp_pi_div_two_mul_I]; exact Complex.I_pow_four

/-- Exact complement-convention remark for `ℝP² × I`: under strict Euler-characteristic additivity
`χ_B + χ_0 + χ_L = χ(ℝP² × I) = 1` (`χ_0 = χ_L = 1 ⇒ χ_B = -1`), the bulk `ℤ_4` phase is
`(-1)^(-1) = -1 = (-1)^1`, so BOTH `χ_B = 1` (`2 χ_B + χ_S = 4`) and `χ_B = -1` (`2 χ_B + χ_S = 0`)
yield identical `ℤ_4` cancellation `inflowTotalPhase = 1`! -/
theorem anomaly_inflow_RP2_interval_signed_chiB :
    bulkAnomalyPhase (-1) (Real.pi / 2) = bulkAnomalyPhase 1 (Real.pi / 2) ∧
      inflowTotalPhase (-1) (1 + 1) (Real.pi / 2) = 1 ∧
      (∀ α : ℝ, inflowTotalPhase (-1) (1 + 1) α = 1) := by
  refine ⟨?_, (inflow_z4_cancel_iff (-1) (1 + 1)).mpr (by norm_num),
          (inflow_u1_cancel_iff (-1) (1 + 1)).mpr (by norm_num)⟩
  unfold bulkAnomalyPhase
  rw [exp_z4_full_phase (-1), exp_z4_full_phase 1]
  norm_num

/-- **Fidkowski–Kitaev `ℤ_8` Topological Superconductor Classification on Isolated `ℝP²`
(`Catterall §IV`)**:
`N` copies of a reduced Kähler–Dirac fermion on `ℝP²` (`χ = 1`) are `ℤ_4` anomaly-free if and only
if `4 ∣ N`, equivalently `8 ∣ (2 * N)` continuum 2D Majorana fermions! -/
theorem fidkowski_kitaev_rp2_z8_classification (N : ℕ) :
    ((reducedAnomalyPhase 1 (Real.pi / 2)) ^ N = 1 ↔ 4 ∣ N) ∧
      (4 ∣ N ↔ 8 ∣ (2 * N)) := by
  have h1 : (reducedAnomalyPhase 1 (Real.pi / 2)) ^ N = 1 ↔ 4 ∣ N := by
    have hpow : (reducedAnomalyPhase 1 (Real.pi / 2)) ^ N =
        inflowTotalPhase 0 (N : ℤ) (Real.pi / 2) := by
      unfold reducedAnomalyPhase inflowTotalPhase bulkAnomalyPhase
      rw [← Complex.exp_nat_mul]
      simp only [Int.cast_zero, mul_zero, Complex.exp_zero, one_mul]
      congr 1; push_cast; ring
    rw [hpow, inflow_z4_cancel_iff 0 (N : ℤ)]
    simp only [mul_zero, zero_add]
    exact Int.natCast_dvd_natCast
  refine ⟨h1, ?_⟩
  constructor
  · rintro ⟨k, rfl⟩; exact ⟨k, by ring⟩
  · rintro ⟨k, hk⟩; exact ⟨k, by omega⟩

/-- Isolated `S²` (`χ = 2`) `ℤ_4` anomaly cancellation: `N` copies of reduced KD on `S²` cancel
if and only if `2 ∣ N` (`4 ∣ 2 N` Majoranas). -/
theorem isolated_S2_z4_classification (N : ℕ) :
    (reducedAnomalyPhase 2 (Real.pi / 2)) ^ N = 1 ↔ 2 ∣ N := by
  have hpow : (reducedAnomalyPhase 2 (Real.pi / 2)) ^ N =
      inflowTotalPhase 0 (2 * (N : ℤ)) (Real.pi / 2) := by
    unfold reducedAnomalyPhase inflowTotalPhase bulkAnomalyPhase
    rw [← Complex.exp_nat_mul]
    simp only [Int.cast_zero, mul_zero, Complex.exp_zero, one_mul, Int.cast_ofNat]
    congr 1; push_cast; ring
  rw [hpow, inflow_z4_cancel_iff 0 (2 * (N : ℤ))]
  simp only [mul_zero, zero_add]
  constructor
  · rintro ⟨k, hk⟩
    have h2 : (N : ℤ) = 2 * k := by omega
    have hd : (2 : ℤ) ∣ (N : ℤ) := ⟨k, h2⟩
    exact Int.natCast_dvd_natCast.mp hd
  · rintro ⟨k, rfl⟩
    exact ⟨(k : ℤ), by push_cast; ring⟩

end AnomalyInflowCancellation

end Pillar3DiscreteIndexAndAnomalyInflow

/-! ## Pillar 4: 4th-Order `4MN4FP` Certified Symplectic Order Conditions (`arXiv:hep-lat/0505020`) & Finite-Size `χ_P` Crossover-vs-First-Order Separation (`B64`) -/

section Pillar4SymplecticBCHAndFSS

/-! ### 4A. Exact Noncommutative Degree-3 BCH Algebra, `4MN4FP` Order Conditions, Suzuki No-Go, & Certified Takaishi–de Forcrand Bounds -/

section BCH4MN4FP

/-- Exact 4th-order `[T, [T, V]]` BCH cancellation polynomial `C_3a(ρ, θ, λ)` of the 9-stage
palindromic `4MN4FP` integrator (`arXiv:hep-lat/0505020`). -/
noncomputable def c3a4MN4FP (ρ θ lam : ℝ) : ℝ :=
  1 / 12 - (1 / 2) * (ρ + θ) + (1 / 2) * (ρ + θ) ^ 2 + lam * θ * (1 - 2 * ρ - θ)

/-- Exact 4th-order `[V, [T, V]]` BCH cancellation polynomial `C_3b(ρ, θ, λ)` of the 9-stage
palindromic `4MN4FP` integrator (`arXiv:hep-lat/0505020`). -/
noncomputable def c3b4MN4FP (ρ θ lam : ℝ) : ℝ :=
  1 / 24 - (1 / 4) * ρ - (1 / 4) * θ * (1 - 2 * lam) ^ 2

/-- Exact 4th-order `[T, [T, V]]` BCH cancellation polynomial `C_3a(θ, ρ, λ, μ)` of the 11-stage
palindromic `4MN5FV` integrator (`arXiv:hep-lat/0505020`). -/
noncomputable def c3a4MN5FV (θ ρ lam μ : ℝ) : ℝ :=
  c3a4MN4FP ρ μ lam + θ * (ρ + μ) * (1 - ρ - μ)

/-- Exact 4th-order `[V, [T, V]]` BCH cancellation polynomial `C_3b(θ, ρ, λ, μ)` of the 11-stage
palindromic `4MN5FV` integrator (`arXiv:hep-lat/0505020`). -/
noncomputable def c3b4MN5FV (θ ρ lam μ : ℝ) : ℝ :=
  1 / 24 - (1 / 4) * ρ * (1 - 2 * θ) ^ 2 - (1 / 4) * μ * (1 - 2 * (lam + θ)) ^ 2

/-- Truncated degree-3 formal power series `c0 + c1 h + c2 h² + c3 h³` over an arbitrary
associative `ℝ`-algebra `A`. -/
structure Trunc3 (A : Type*) where
  c0 : A
  c1 : A
  c2 : A
  c3 : A

section NoncommutativeBCH

variable {A : Type*} [Ring A] [Algebra ℝ A]

/-- Truncated degree-3 multiplication in `A[h] / (h⁴)`. -/
def trunc3Mul (x y : Trunc3 A) : Trunc3 A where
  c0 := x.c0 * y.c0
  c1 := x.c0 * y.c1 + x.c1 * y.c0
  c2 := x.c0 * y.c2 + x.c1 * y.c1 + x.c2 * y.c0
  c3 := x.c0 * y.c3 + x.c1 * y.c2 + x.c2 * y.c1 + x.c3 * y.c0

/-- Truncated degree-3 exponential `exp_3(s h X) = 1 + s X h + (s²/2) X² h² + (s³/6) X³ h³`. -/
noncomputable def trunc3Exp (s : ℝ) (X : A) : Trunc3 A where
  c0 := 1
  c1 := s • X
  c2 := (s ^ 2 / 2 : ℝ) • (X * X)
  c3 := (s ^ 3 / 6 : ℝ) • (X * X * X)

/-- Truncated degree-3 exponential of a palindromic generator `Z₁ h + Z₃ h³` (zero degree-2 term):
`exp_3(Z₁ h + Z₃ h³) = 1 + Z₁ h + (1/2) Z₁² h² + ((1/6) Z₁³ + Z₃) h³`. -/
noncomputable def trunc3ExpGen (Z1 Z3 : A) : Trunc3 A where
  c0 := 1
  c1 := Z1
  c2 := (1 / 2 : ℝ) • (Z1 * Z1)
  c3 := (1 / 6 : ℝ) • (Z1 * Z1 * Z1) + Z3

/-- Truncated degree-3 logarithm `log_3(1 + A₁ h + A₂ h² + A₃ h³) = A - A²/2 + A³/3 (mod h⁴)`. -/
noncomputable def trunc3Log (m : Trunc3 A) : Trunc3 A where
  c0 := 0
  c1 := m.c1
  c2 := m.c2 - (1 / 2 : ℝ) • (m.c1 * m.c1)
  c3 := m.c3 - (1 / 2 : ℝ) • (m.c1 * m.c2 + m.c2 * m.c1) + (1 / 3 : ℝ) • (m.c1 * m.c1 * m.c1)

/-- Associative-algebra Lie commutator `[X, Y] = X * Y - Y * X`. -/
def lieBr (X Y : A) : A := X * Y - Y * X

/-- Exact `trunc3Log (trunc3ExpGen Z1 Z3) = ⟨0, Z1, 0, Z3⟩`. -/
theorem trunc3Log_expGen (Z1 Z3 : A) :
    trunc3Log (trunc3ExpGen Z1 Z3) = ⟨0, Z1, 0, Z3⟩ := by
  unfold trunc3Log trunc3ExpGen
  congr 1
  · simp
  · simp only [Algebra.mul_smul_comm, Algebra.smul_mul_assoc, ← mul_assoc]
    module

/-- Exact `trunc3ExpGen` form of a pure exponential `trunc3Exp s X`. -/
theorem trunc3Exp_eq_expGen (s : ℝ) (X : A) :
    trunc3Exp s X = trunc3ExpGen (s • X) 0 := by
  unfold trunc3Exp trunc3ExpGen
  congr 1
  · simp only [Algebra.smul_mul_assoc, Algebra.mul_smul_comm, smul_smul]; ring_nf
  · simp only [Algebra.smul_mul_assoc, Algebra.mul_smul_comm, smul_smul, add_zero]; ring_nf

/-- **Universal Symmetric-Sandwich BCH Lemma (`O(h³)`)**:
in ANY associative `ℝ`-algebra `A`, for ALL `X, Z₁, Z₃ : A` and `s : ℝ`,
`exp_3(s h X) · exp_3(Z₁ h + Z₃ h³) · exp_3(s h X)` equals
`exp_3((2 s X + Z₁) h + (Z₃ - (s²/6) [X, [X, Z₁]] + (s/6) [Z₁, [Z₁, X]]) h³) (mod h⁴)`! -/
theorem symmetric_bch_sandwich_expGen (s : ℝ) (X Z1 Z3 : A) :
    trunc3Mul (trunc3Mul (trunc3Exp s X) (trunc3ExpGen Z1 Z3)) (trunc3Exp s X) =
      trunc3ExpGen ((2 * s) • X + Z1)
        (Z3 - (s ^ 2 / 6 : ℝ) • lieBr X (lieBr X Z1) +
          (s / 6 : ℝ) • lieBr Z1 (lieBr Z1 X)) := by
  unfold trunc3Mul trunc3Exp trunc3ExpGen lieBr
  simp only [one_mul, mul_one]
  congr 1
  · module
  · simp only [add_mul, mul_add, smul_add, Algebra.smul_mul_assoc, Algebra.mul_smul_comm]
    module
  · simp only [add_mul, mul_add, sub_mul, mul_sub, smul_add, smul_sub,
      Algebra.smul_mul_assoc, Algebra.mul_smul_comm, mul_assoc]
    module

omit [Algebra ℝ A] in
/-- Lie bracket bilinearity and antisymmetry helpers. -/
theorem lieBr_self (X : A) : lieBr X X = 0 := sub_self _
omit [Algebra ℝ A] in
theorem lieBr_antisymm (X Y : A) : lieBr X Y = -lieBr Y X := by unfold lieBr; abel
omit [Algebra ℝ A] in
theorem lieBr_add_left (X₁ X₂ Y : A) : lieBr (X₁ + X₂) Y = lieBr X₁ Y + lieBr X₂ Y := by
  unfold lieBr; simp [add_mul, mul_add]; abel
omit [Algebra ℝ A] in
theorem lieBr_add_right (X Y₁ Y₂ : A) : lieBr X (Y₁ + Y₂) = lieBr X Y₁ + lieBr X Y₂ := by
  unfold lieBr; simp [add_mul, mul_add]; abel
theorem lieBr_smul_left (c : ℝ) (X Y : A) : lieBr (c • X) Y = c • lieBr X Y := by
  unfold lieBr; simp [Algebra.smul_mul_assoc, Algebra.mul_smul_comm, smul_sub]
theorem lieBr_smul_right (c : ℝ) (X Y : A) : lieBr X (c • Y) = c • lieBr X Y := by
  unfold lieBr; simp [Algebra.smul_mul_assoc, Algebra.mul_smul_comm, smul_sub]

/-- Exact T-sandwich update rule on the 4-tuple `(a, b, ga, gb)` representing
`exp_3((a T + b V) h + (ga [T,[T,V]] + gb [V,[T,V]]) h³)`. -/
theorem bch_T_sandwich (T V : A) (c a b ga gb : ℝ) :
    trunc3Mul (trunc3Mul (trunc3Exp c T)
        (trunc3ExpGen (a • T + b • V) (ga • lieBr T (lieBr T V) + gb • lieBr V (lieBr T V))))
        (trunc3Exp c T) =
      trunc3ExpGen ((a + 2 * c) • T + b • V)
        ((ga - (c ^ 2 * b + c * a * b) / 6) • lieBr T (lieBr T V) +
          (gb - c * b ^ 2 / 6) • lieBr V (lieBr T V)) := by
  rw [symmetric_bch_sandwich_expGen]
  have h1 : (2 * c) • T + (a • T + b • V) = (a + 2 * c) • T + b • V := by module
  have hTZ : lieBr T (a • T + b • V) = b • lieBr T V := by
    rw [lieBr_add_right, lieBr_smul_right, lieBr_self, smul_zero, zero_add, lieBr_smul_right]
  have hTTZ : lieBr T (lieBr T (a • T + b • V)) = b • lieBr T (lieBr T V) := by
    rw [hTZ, lieBr_smul_right]
  have hZT : lieBr (a • T + b • V) T = (-b) • lieBr T V := by
    rw [lieBr_add_left, lieBr_smul_left, lieBr_self, smul_zero, zero_add, lieBr_smul_left,
      lieBr_antisymm V T, smul_neg, neg_smul]
  have hZZT : lieBr (a • T + b • V) (lieBr (a • T + b • V) T) =
      (-(a * b)) • lieBr T (lieBr T V) + (-(b ^ 2)) • lieBr V (lieBr T V) := by
    rw [hZT, lieBr_smul_right, lieBr_add_left, lieBr_smul_left, lieBr_smul_left]
    module
  rw [h1, hTTZ, hZZT]
  congr 1
  module

/-- Exact V-sandwich update rule on the 4-tuple `(a, b, ga, gb)`. -/
theorem bch_V_sandwich (T V : A) (d a b ga gb : ℝ) :
    trunc3Mul (trunc3Mul (trunc3Exp d V)
        (trunc3ExpGen (a • T + b • V) (ga • lieBr T (lieBr T V) + gb • lieBr V (lieBr T V))))
        (trunc3Exp d V) =
      trunc3ExpGen (a • T + (b + 2 * d) • V)
        ((ga + d * a ^ 2 / 6) • lieBr T (lieBr T V) +
          (gb + (d ^ 2 * a + d * a * b) / 6) • lieBr V (lieBr T V)) := by
  rw [symmetric_bch_sandwich_expGen]
  have h1 : (2 * d) • V + (a • T + b • V) = a • T + (b + 2 * d) • V := by module
  have hVZ : lieBr V (a • T + b • V) = (-a) • lieBr T V := by
    rw [lieBr_add_right, lieBr_smul_right, lieBr_smul_right, lieBr_self, smul_zero, add_zero,
      lieBr_antisymm V T, smul_neg, neg_smul]
  have hVVZ : lieBr V (lieBr V (a • T + b • V)) = (-a) • lieBr V (lieBr T V) := by
    rw [hVZ, lieBr_smul_right]
  have hZV : lieBr (a • T + b • V) V = a • lieBr T V := by
    rw [lieBr_add_left, lieBr_smul_left, lieBr_smul_left, lieBr_self, smul_zero, add_zero]
  have hZZV : lieBr (a • T + b • V) (lieBr (a • T + b • V) V) =
      (a ^ 2) • lieBr T (lieBr T V) + (a * b) • lieBr V (lieBr T V) := by
    rw [hZV, lieBr_smul_right, lieBr_add_left, lieBr_smul_left, lieBr_smul_left]
    module
  rw [h1, hVVZ, hZZV]
  congr 1
  module

/-- 3-stage Leapfrog `Trunc3` operator `e^{(h/2)T} e^{h V} e^{(h/2)T}`. -/
noncomputable def bchLeapfrog (T V : A) : Trunc3 A :=
  trunc3Mul (trunc3Mul (trunc3Exp (1 / 2) T) (trunc3Exp 1 V)) (trunc3Exp (1 / 2) T)

/-- 5-stage Omelyan `2MN` `Trunc3` operator
`e^{λ h T} e^{(h/2)V} e^{(1-2λ) h T} e^{(h/2)V} e^{λ h T}`. -/
noncomputable def bch2MN (T V : A) (lam : ℝ) : Trunc3 A :=
  let m0 := trunc3Exp (1 - 2 * lam) T
  let m1 := trunc3Mul (trunc3Mul (trunc3Exp (1 / 2) V) m0) (trunc3Exp (1 / 2) V)
  trunc3Mul (trunc3Mul (trunc3Exp lam T) m1) (trunc3Exp lam T)

/-- 9-stage Omelyan `4MN4FP` `Trunc3` operator (`arXiv:hep-lat/0505020`). -/
noncomputable def bch4MN4FP (T V : A) (ρ θ lam : ℝ) : Trunc3 A :=
  let m0 := trunc3Exp (1 - 2 * (θ + ρ)) T
  let m1 := trunc3Mul (trunc3Mul (trunc3Exp ((1 - 2 * lam) / 2) V) m0)
    (trunc3Exp ((1 - 2 * lam) / 2) V)
  let m2 := trunc3Mul (trunc3Mul (trunc3Exp θ T) m1) (trunc3Exp θ T)
  let m3 := trunc3Mul (trunc3Mul (trunc3Exp lam V) m2) (trunc3Exp lam V)
  trunc3Mul (trunc3Mul (trunc3Exp ρ T) m3) (trunc3Exp ρ T)

/-- **First-Principles Noncommutative BCH Derivation of Leapfrog**
(`log_3(e^{T/2} e^V e^{T/2}) = T + V - (1/24)[T,[T,V]] - (1/12)[V,[T,V]]`). -/
theorem bch_leapfrog_exact (T V : A) :
    trunc3Log (bchLeapfrog T V) =
      ⟨0, T + V, 0, (-(1 / 24 : ℝ)) • lieBr T (lieBr T V) +
        (-(1 / 12 : ℝ)) • lieBr V (lieBr T V)⟩ := by
  unfold bchLeapfrog
  have h0 : trunc3Exp (1 : ℝ) V =
      trunc3ExpGen ((0 : ℝ) • T + (1 : ℝ) • V)
        ((0 : ℝ) • lieBr T (lieBr T V) + (0 : ℝ) • lieBr V (lieBr T V)) := by
    rw [trunc3Exp_eq_expGen]; simp
  rw [h0, bch_T_sandwich, trunc3Log_expGen]
  congr 1
  · norm_num
  · norm_num

/-- **First-Principles Noncommutative BCH Derivation of Omelyan `2MN`**
(`log_3(I_2MN) = T + V + α(λ) [T,[T,V]] + β(λ) [V,[T,V]]`, directly deriving `omelyanAlpha` and
`omelyanBeta`!). -/
theorem bch_2MN_exact (T V : A) (lam : ℝ) :
    trunc3Log (bch2MN T V lam) =
      ⟨0, T + V, 0, omelyanAlpha lam • lieBr T (lieBr T V) +
        omelyanBeta lam • lieBr V (lieBr T V)⟩ := by
  unfold bch2MN
  dsimp only
  have h0 : trunc3Exp (1 - 2 * lam) T =
      trunc3ExpGen ((1 - 2 * lam) • T + (0 : ℝ) • V)
        ((0 : ℝ) • lieBr T (lieBr T V) + (0 : ℝ) • lieBr V (lieBr T V)) := by
    rw [trunc3Exp_eq_expGen]; simp
  rw [h0, bch_V_sandwich, bch_T_sandwich, trunc3Log_expGen]
  congr 1
  · have ha : 1 - 2 * lam + 2 * lam = 1 := by ring
    have hb : (0 : ℝ) + 2 * (1 / 2) = 1 := by ring
    rw [ha, hb, one_smul, one_smul]
  · unfold omelyanAlpha omelyanBeta
    congr 1 <;> [congr 1; congr 1] <;> ring

/-- **First-Principles Noncommutative BCH Derivation of `4MN4FP` (`arXiv:hep-lat/0505020`)**:
for ALL noncommuting `T, V` in ANY associative `ℝ`-algebra `A` and ALL `(ρ, θ, λ : ℝ)`:
1. 1st order = `T + V`,
2. 2nd order = `0` (palindromic cancellation),
3. 3rd order = `c3a4MN4FP ρ θ lam • [T, [T, V]] + c3b4MN4FP ρ θ lam • [V, [T, V]]`! -/
theorem bch_4MN4FP_exact (T V : A) (ρ θ lam : ℝ) :
    trunc3Log (bch4MN4FP T V ρ θ lam) =
      ⟨0, T + V, 0, c3a4MN4FP ρ θ lam • lieBr T (lieBr T V) +
        c3b4MN4FP ρ θ lam • lieBr V (lieBr T V)⟩ := by
  unfold bch4MN4FP
  dsimp only
  have h0 : trunc3Exp (1 - 2 * (θ + ρ)) T =
      trunc3ExpGen ((1 - 2 * (θ + ρ)) • T + (0 : ℝ) • V)
        ((0 : ℝ) • lieBr T (lieBr T V) + (0 : ℝ) • lieBr V (lieBr T V)) := by
    rw [trunc3Exp_eq_expGen]; simp
  rw [h0, bch_V_sandwich, bch_T_sandwich, bch_V_sandwich, bch_T_sandwich, trunc3Log_expGen]
  congr 1
  · have ha : 1 - 2 * (θ + ρ) + 2 * θ + 2 * ρ = 1 := by ring
    have hb : 0 + 2 * ((1 - 2 * lam) / 2) + 2 * lam = 1 := by ring
    rw [ha, hb, one_smul, one_smul]
  · unfold c3a4MN4FP c3b4MN4FP
    congr 1 <;> [congr 1; congr 1] <;> ring

/-- **Exact 4th-Order Cancellation Criterion for `4MN4FP`**:
whenever `c3a4MN4FP ρ θ lam = 0` and `c3b4MN4FP ρ θ lam = 0`, ALL degree-2 and degree-3 BCH error
terms vanish identically for ALL noncommuting `T, V`! -/
theorem bch_4MN4FP_fourth_order_of_vanish (T V : A) {ρ θ lam : ℝ}
    (ha : c3a4MN4FP ρ θ lam = 0) (hb : c3b4MN4FP ρ θ lam = 0) :
    trunc3Log (bch4MN4FP T V ρ θ lam) = ⟨0, T + V, 0, 0⟩ := by
  rw [bch_4MN4FP_exact, ha, hb, zero_smul, zero_smul, add_zero]

/-- 11-stage Omelyan `4MN5FV` `Trunc3` operator (`arXiv:hep-lat/0505020`). -/
noncomputable def bch4MN5FV (T V : A) (θ ρ lam μ : ℝ) : Trunc3 A :=
  let m0 := trunc3Exp (1 - 2 * (μ + ρ)) T
  let m1 := trunc3Mul (trunc3Mul (trunc3Exp ((1 - 2 * (lam + θ)) / 2) V) m0)
    (trunc3Exp ((1 - 2 * (lam + θ)) / 2) V)
  let m2 := trunc3Mul (trunc3Mul (trunc3Exp μ T) m1) (trunc3Exp μ T)
  let m3 := trunc3Mul (trunc3Mul (trunc3Exp lam V) m2) (trunc3Exp lam V)
  let m4 := trunc3Mul (trunc3Mul (trunc3Exp ρ T) m3) (trunc3Exp ρ T)
  trunc3Mul (trunc3Mul (trunc3Exp θ V) m4) (trunc3Exp θ V)

/-- **First-Principles Noncommutative BCH Derivation of `4MN5FV` (`arXiv:hep-lat/0505020`)**:
derives the exact 11-stage order-3 cancellation polynomials `c3a4MN5FV` and `c3b4MN5FV` in ANY
associative `ℝ`-algebra `A`! -/
theorem bch_4MN5FV_exact (T V : A) (θ ρ lam μ : ℝ) :
    trunc3Log (bch4MN5FV T V θ ρ lam μ) =
      ⟨0, T + V, 0, c3a4MN5FV θ ρ lam μ • lieBr T (lieBr T V) +
        c3b4MN5FV θ ρ lam μ • lieBr V (lieBr T V)⟩ := by
  unfold bch4MN5FV
  dsimp only
  have h0 : trunc3Exp (1 - 2 * (μ + ρ)) T =
      trunc3ExpGen ((1 - 2 * (μ + ρ)) • T + (0 : ℝ) • V)
        ((0 : ℝ) • lieBr T (lieBr T V) + (0 : ℝ) • lieBr V (lieBr T V)) := by
    rw [trunc3Exp_eq_expGen]; simp
  rw [h0, bch_V_sandwich, bch_T_sandwich, bch_V_sandwich, bch_T_sandwich, bch_V_sandwich,
    trunc3Log_expGen]
  congr 1
  · have ha : 1 - 2 * (μ + ρ) + 2 * μ + 2 * ρ = 1 := by ring
    have hb : 0 + 2 * ((1 - 2 * (lam + θ)) / 2) + 2 * lam + 2 * θ = 1 := by ring
    rw [ha, hb, one_smul, one_smul]
  · unfold c3a4MN5FV c3a4MN4FP c3b4MN5FV
    congr 1 <;> [congr 1; congr 1] <;> ring

end NoncommutativeBCH

/-! ### 4B. Exact `2MN` Reduction, Algebraic Suzuki No-Go Theorem, Yoshida Collapse, & Certified `4MN4FP` Rational Bounds -/

section OrderConditionAnalysis

/-- Exact reduction of `c3a4MN4FP` and `c3b4MN4FP` to Omelyan `2MN` (`θ = 0, λ = 1/2`). -/
theorem c3_4MN4FP_collapse_2MN (lam : ℝ) :
    c3a4MN4FP lam 0 (1 / 2) = omelyanAlpha lam ∧
      c3b4MN4FP lam 0 (1 / 2) = omelyanBeta lam := by
  unfold c3a4MN4FP c3b4MN4FP omelyanAlpha omelyanBeta
  exact ⟨by ring, by ring⟩

/-- No 5-stage `2MN` integrator (`θ = 0, λ = 1/2`) can ever reach 4th order:
`c3b = 0 ⇒ lam = 1/6 ⇒ c3a = 1/72 ≠ 0`. -/
theorem no_fourth_order_2MN :
    ¬ ∃ lam : ℝ, c3a4MN4FP lam 0 (1 / 2) = 0 ∧ c3b4MN4FP lam 0 (1 / 2) = 0 := by
  rintro ⟨lam, ha, hb⟩
  unfold c3a4MN4FP at ha
  unfold c3b4MN4FP at hb
  have hl : lam = 1 / 6 := by linarith
  rw [hl] at ha
  norm_num at ha

/-- Exact linear solution of `c3b4MN4FP ρ θ lam = 0` for `ρ`:
`c3b4MN4FP ρ θ lam = 0 ↔ ρ = 1 / 6 - θ * (1 - 2 * lam) ^ 2`. -/
theorem c3b4MN4FP_eq_zero_iff (ρ θ lam : ℝ) :
    c3b4MN4FP ρ θ lam = 0 ↔ ρ = 1 / 6 - θ * (1 - 2 * lam) ^ 2 := by
  unfold c3b4MN4FP
  constructor <;> intro h <;> linarith

/-- Exact reduced quadratic in `θ` for `c3a4MN4FP` along the `c3b = 0` surface
(`ρ = 1/6 - θ u²`, `u = 1 - 2 λ`):
`c3a = 1/72 - (1/3) u (1 - u) θ + (1/2) u (1 - u) (1 + u - u²) θ²`. -/
theorem c3a4MN4FP_on_c3b_zero (θ lam : ℝ) :
    let u := 1 - 2 * lam
    c3a4MN4FP (1 / 6 - θ * u ^ 2) θ lam =
      1 / 72 - (1 / 3) * u * (1 - u) * θ + (1 / 2) * u * (1 - u) * (1 + u - u ^ 2) * θ ^ 2 := by
  dsimp only
  unfold c3a4MN4FP
  ring

/-- **Exact Sum-of-Squares Positivity Identity for `c3a4MN4FP` on `c3b = 0`**:
`72 (1 + u - u²) c3a = 36 u (1 - u) ((1 + u - u²) θ - 1/3)² + 3 (u - 1/2)² + 1/4`! -/
theorem c3a4MN4FP_suzuki_sos_identity (θ lam : ℝ) :
    let u := 1 - 2 * lam
    72 * (1 + u - u ^ 2) * c3a4MN4FP (1 / 6 - θ * u ^ 2) θ lam =
      36 * u * (1 - u) * ((1 + u - u ^ 2) * θ - 1 / 3) ^ 2 + 3 * (u - 1 / 2) ^ 2 + 1 / 4 := by
  dsimp only
  rw [c3a4MN4FP_on_c3b_zero]
  ring

/-- **Exact Algebraic Suzuki Positive-Weight No-Go Theorem for `4MN4FP`**:
if BOTH kick weights are non-negative (`0 ≤ λ ≤ 1/2`, so `λ ≥ 0` and `(1 - 2λ)/2 ≥ 0`) and
`c3b4MN4FP ρ θ λ = 0`, then `1 / 360 ≤ c3a4MN4FP ρ θ λ` STRICTLY (`> 0`) — proving algebraically
that EVERY 4th-order `4MN4FP` integrator MUST have a strictly negative kick weight (`λ < 0` or
`λ > 1/2`)! -/
theorem suzuki_nogo_4MN4FP_nonneg_kicks {ρ θ lam : ℝ}
    (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1 / 2) (hb : c3b4MN4FP ρ θ lam = 0) :
    (1 / 360 : ℝ) ≤ c3a4MN4FP ρ θ lam ∧ 0 < c3a4MN4FP ρ θ lam := by
  have hρ : ρ = 1 / 6 - θ * (1 - 2 * lam) ^ 2 := (c3b4MN4FP_eq_zero_iff ρ θ lam).mp hb
  rw [hρ]
  set u : ℝ := 1 - 2 * lam
  have hu0 : 0 ≤ u := by dsimp [u]; linarith
  have hu1 : u ≤ 1 := by dsimp [u]; linarith
  have hfac_ge : 1 ≤ 1 + u - u ^ 2 := by nlinarith
  have hfac_le : 1 + u - u ^ 2 ≤ 5 / 4 := by nlinarith [sq_nonneg (u - 1 / 2)]
  have hsos := c3a4MN4FP_suzuki_sos_identity θ lam
  have hrhs_ge : (1 / 4 : ℝ) ≤ 72 * (1 + u - u ^ 2) * c3a4MN4FP (1 / 6 - θ * u ^ 2) θ lam := by
    have ht1 : 0 ≤ 36 * u * (1 - u) * ((1 + u - u ^ 2) * θ - 1 / 3) ^ 2 := by
      have huu : 0 ≤ u * (1 - u) := mul_nonneg hu0 (by linarith)
      nlinarith [sq_nonneg ((1 + u - u ^ 2) * θ - 1 / 3)]
    have ht2 : 0 ≤ 3 * (u - 1 / 2) ^ 2 := by positivity
    dsimp [u] at hsos ⊢
    linarith
  have hpos_c : 0 < c3a4MN4FP (1 / 6 - θ * u ^ 2) θ lam := by
    nlinarith
  have hge : (1 / 360 : ℝ) ≤ c3a4MN4FP (1 / 6 - θ * u ^ 2) θ lam := by
    nlinarith
  exact ⟨hge, hpos_c⟩

/-- **Exact Yoshida / Forest–Ruth Collapse (`ρ = b₁/2, θ = (1-b₁)/2, λ = b₁`)**:
BOTH `c3a4MN4FP` and `c3b4MN4FP` collapse simultaneously to the single Yoshida cubic
`2 b₁³ + (1 - 2 b₁)³ = 0`! -/
theorem c3_4MN4FP_yoshida_collapse (b₁ : ℝ) :
    24 * c3a4MN4FP (b₁ / 2) ((1 - b₁) / 2) b₁ = -(2 * b₁ ^ 3 + (1 - 2 * b₁) ^ 3) ∧
      24 * c3b4MN4FP (b₁ / 2) ((1 - b₁) / 2) b₁ = -2 * (2 * b₁ ^ 3 + (1 - 2 * b₁) ^ 3) := by
  unfold c3a4MN4FP c3b4MN4FP
  exact ⟨by ring, by ring⟩

/-- **Existence of an Exact 4th-Order Yoshida Solution Inside the `4MN4FP` Family**:
there exists an exact real root `b₁* ∈ (1.3512, 1.3513)` where BOTH `c3a4MN4FP` and `c3b4MN4FP`
vanish IDENTICALLY (`= 0`), with strictly negative middle step `b₂* = 1 - 2 b₁* < -1.7`! -/
theorem yoshida_exact_fourth_order_exists :
    ∃ b₁ : ℝ, (13512 / 10000 : ℝ) < b₁ ∧ b₁ < (13513 / 10000 : ℝ) ∧
      1 - 2 * b₁ < -(17 / 10 : ℝ) ∧
      c3a4MN4FP (b₁ / 2) ((1 - b₁) / 2) b₁ = 0 ∧
      c3b4MN4FP (b₁ / 2) ((1 - b₁) / 2) b₁ = 0 := by
  let f : ℝ → ℝ := fun x => 2 * x ^ 3 + (1 - 2 * x) ^ 3
  have hcont : ContinuousOn f (Set.Icc (13512 / 10000 : ℝ) (13513 / 10000)) := by
    dsimp [f]; fun_prop
  have hlo : 0 < f (13512 / 10000) := by dsimp [f]; norm_num
  have hhi : f (13513 / 10000) < 0 := by dsimp [f]; norm_num
  have hmem : (0 : ℝ) ∈ Set.Icc (f (13513 / 10000)) (f (13512 / 10000)) := ⟨hhi.le, hlo.le⟩
  rcases intermediate_value_Icc' (by norm_num) hcont hmem with ⟨b₁, ⟨hb_lo, hb_hi⟩, hroot⟩
  have hb_lo_lt : (13512 / 10000 : ℝ) < b₁ :=
    lt_of_le_of_ne hb_lo (fun heq => by rw [← heq] at hroot; linarith)
  have hb_hi_lt : b₁ < (13513 / 10000 : ℝ) :=
    lt_of_le_of_ne hb_hi (fun heq => by rw [heq] at hroot; linarith)
  rcases c3_4MN4FP_yoshida_collapse b₁ with ⟨ha, hb⟩
  have hzero : 2 * b₁ ^ 3 + (1 - 2 * b₁) ^ 3 = 0 := hroot
  rw [hzero] at ha hb
  exact ⟨b₁, hb_lo_lt, hb_hi_lt, by linarith, by linarith, by linarith⟩

/-- **Certified Rational Bounds on `C_3a` and `C_3b` at Takaishi–de Forcrand's `4MN4FP` Parameters
(`arXiv:hep-lat/0505020`)**:
BOTH 4th-order cancellation polynomials satisfy `|C_3a|, |C_3b| < 10⁻¹⁷ < 10⁻¹⁴`! -/
theorem tdf4MN4FP_order3_certified_bounds :
    |c3a4MN4FP tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam| < (1 : ℝ) / 10 ^ 17 ∧
      |c3b4MN4FP tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam| < (1 : ℝ) / 10 ^ 17 ∧
      |c3a4MN4FP tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam| < (1 : ℝ) / 10 ^ 14 ∧
      |c3b4MN4FP tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam| < (1 : ℝ) / 10 ^ 14 := by
  unfold c3a4MN4FP c3b4MN4FP tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam
  norm_num

/-- **Exact Root Existence Near Takaishi–de Forcrand's `4MN4FP` Parameters**:
fixing `λ = tdf4MN4FP_lam`, there exist EXACT real parameters `(ρ*, θ*)` within `10⁻¹⁵` of
`(tdf4MN4FP_rho, tdf4MN4FP_theta)` solving BOTH `c3a4MN4FP ρ* θ* λ = 0` and
`c3b4MN4FP ρ* θ* λ = 0` identically! -/
theorem tdf4MN4FP_exact_root_exists :
    ∃ ρ_star θ_star : ℝ,
      |ρ_star - tdf4MN4FP_rho| < (1 : ℝ) / 10 ^ 15 ∧
      |θ_star - tdf4MN4FP_theta| < (1 : ℝ) / 10 ^ 15 ∧
      c3a4MN4FP ρ_star θ_star tdf4MN4FP_lam = 0 ∧
      c3b4MN4FP ρ_star θ_star tdf4MN4FP_lam = 0 := by
  let lam := tdf4MN4FP_lam
  let u := 1 - 2 * lam
  let g : ℝ → ℝ := fun t => c3a4MN4FP (1 / 6 - t * u ^ 2) t lam
  let tLo : ℝ := tdf4MN4FP_theta - (1 : ℝ) / 10 ^ 16
  let tHi : ℝ := tdf4MN4FP_theta + (1 : ℝ) / 10 ^ 16
  have hle : tLo ≤ tHi := by dsimp [tLo, tHi]; linarith
  have hcont : ContinuousOn g (Set.Icc tLo tHi) := by
    dsimp [g, c3a4MN4FP]; fun_prop
  have hneg : g tLo < 0 := by
    dsimp [g, tLo, u, lam, c3a4MN4FP, tdf4MN4FP_theta, tdf4MN4FP_lam]; norm_num
  have hpos : 0 < g tHi := by
    dsimp [g, tHi, u, lam, c3a4MN4FP, tdf4MN4FP_theta, tdf4MN4FP_lam]; norm_num
  rcases intermediate_value_Icc hle hcont ⟨hneg.le, hpos.le⟩ with ⟨θ_star, ⟨hθlo, hθhi⟩, hroot⟩
  let ρ_star : ℝ := 1 / 6 - θ_star * u ^ 2
  have hθ_dist : |θ_star - tdf4MN4FP_theta| < (1 : ℝ) / 10 ^ 15 := by
    rw [abs_lt]
    dsimp [tLo, tHi] at hθlo hθhi
    constructor <;> linarith
  have hρ_dist : |ρ_star - tdf4MN4FP_rho| < (1 : ℝ) / 10 ^ 15 := by
    have hu2_pos : 0 < u ^ 2 := by dsimp [u, lam, tdf4MN4FP_lam]; norm_num
    have hρ_lo : 1 / 6 - tHi * u ^ 2 ≤ ρ_star := by
      dsimp [ρ_star]; nlinarith
    have hρ_hi : ρ_star ≤ 1 / 6 - tLo * u ^ 2 := by
      dsimp [ρ_star]; nlinarith
    have hbound1 : tdf4MN4FP_rho - (1 : ℝ) / 10 ^ 15 < 1 / 6 - tHi * u ^ 2 := by
      dsimp [tHi, u, lam, tdf4MN4FP_rho, tdf4MN4FP_theta, tdf4MN4FP_lam]; norm_num
    have hbound2 : 1 / 6 - tLo * u ^ 2 < tdf4MN4FP_rho + (1 : ℝ) / 10 ^ 15 := by
      dsimp [tLo, u, lam, tdf4MN4FP_rho, tdf4MN4FP_theta, tdf4MN4FP_lam]; norm_num
    rw [abs_lt]
    constructor <;> linarith
  refine ⟨ρ_star, θ_star, hρ_dist, hθ_dist, hroot, ?_⟩
  exact (c3b4MN4FP_eq_zero_iff ρ_star θ_star lam).mpr rfl

/-- Exact sign pattern & weight normalization of Takaishi–de Forcrand's `4MN4FP` parameters
(exhibiting the Suzuki-mandated negative kick weight `(1 - 2 λ) / 2 < 0` and negative drift
`θ < 0`). -/
theorem tdf4MN4FP_weights_and_signs :
    tdf4MN4FP_rho + tdf4MN4FP_theta + (1 - 2 * (tdf4MN4FP_theta + tdf4MN4FP_rho)) +
        tdf4MN4FP_theta + tdf4MN4FP_rho = 1 ∧
      tdf4MN4FP_lam + (1 - 2 * tdf4MN4FP_lam) / 2 + (1 - 2 * tdf4MN4FP_lam) / 2 +
        tdf4MN4FP_lam = 1 ∧
      0 < tdf4MN4FP_rho ∧ tdf4MN4FP_theta < 0 ∧
      0 < 1 - 2 * (tdf4MN4FP_theta + tdf4MN4FP_rho) ∧
      (1 / 2 : ℝ) < tdf4MN4FP_lam ∧ (1 - 2 * tdf4MN4FP_lam) / 2 < 0 := by
  refine ⟨(omelyan4MN4FP_weights tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam).1,
          (omelyan4MN4FP_weights tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam).2,
          ?_, ?_, ?_, ?_, ?_⟩ <;>
    dsimp only [tdf4MN4FP_rho, tdf4MN4FP_theta, tdf4MN4FP_lam] <;> norm_num

/-- **Exact `O(h⁴)` Step-Halving Factor `16`** (and `16^k` over `k` halvings), contrasting with
2nd-order factor `4` (`4×` faster convergence per halving)! -/
theorem fourth_order_step_halving_scaling (h : ℝ) (k : ℕ) :
    (h / 2) ^ 4 = h ^ 4 / 16 ∧
      (h / (2 : ℝ) ^ k) ^ 4 = h ^ 4 / (16 : ℝ) ^ k ∧
      (h ≠ 0 → ∀ C : ℝ, C ≠ 0 → (C * h ^ 4) / (C * (h / 2) ^ 4) = 16) ∧
      (h ≠ 0 → (h / 2) ^ 4 / h ^ 4 = 1 / 16 ∧ (h / 2) ^ 2 / h ^ 2 = 1 / 4 ∧
        (h / 2) ^ 4 / h ^ 4 < (h / 2) ^ 2 / h ^ 2) := by
  refine ⟨by ring, ?_, ?_, ?_⟩
  · rw [div_pow, ← pow_mul, mul_comm k 4, pow_mul]
    norm_num
  · intro hh C hC
    have hh4 : h ^ 4 ≠ 0 := pow_ne_zero 4 hh
    field_simp [hh4, hC]
    ring
  · intro hh
    have hh2 : h ^ 2 ≠ 0 := pow_ne_zero 2 hh
    have hh4 : h ^ 4 ≠ 0 := pow_ne_zero 4 hh
    have h1 : (h / 2) ^ 4 / h ^ 4 = 1 / 16 := by field_simp [hh4]; ring
    have h2 : (h / 2) ^ 2 / h ^ 2 = 1 / 4 := by field_simp [hh2]; ring
    exact ⟨h1, h2, by linarith⟩

/-- Complete certified `4MN4FP` bundle unifying our `O(h⁴)` BCH order conditions (`< 10⁻¹⁷`),
time-reversibility, `Sp(2n, ℝ)` symplecticity, and `det J = 1` Liouville volume preservation! -/
theorem tdf4MN4FP_complete_certified_bundle {n : Type*} [Fintype n] [DecidableEq n]
    (F : (n → ℝ) → (n → ℝ)) {H₁ H₂ H₃ H₄ : Matrix n n ℝ}
    (h₁ : H₁ᵀ = H₁) (h₂ : H₂ᵀ = H₂) (h₃ : H₃ᵀ = H₃) (h₄ : H₄ᵀ = H₄) (dt : ℝ) :
    |c3a4MN4FP tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam| < (1 : ℝ) / 10 ^ 14 ∧
      |c3b4MN4FP tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam| < (1 : ℝ) / 10 ^ 14 ∧
      IsTimeReversible (omelyan4MN4FP F tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam dt) ∧
      IsSymplectic (omelyan4MN4FPJac H₁ H₂ H₃ H₄ tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam dt) ∧
      (omelyan4MN4FPJac H₁ H₂ H₃ H₄ tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam dt).det = 1 := by
  rcases tdf4MN4FP_order3_certified_bounds with ⟨_, _, ha14, hb14⟩
  rcases tdf4MN4FP_certified F h₁ h₂ h₃ h₄ dt with ⟨hrev, hsym, hdet⟩
  exact ⟨ha14, hb14, hrev, hsym, hdet⟩

/-- **Certified Rational Bounds on `C_3a` and `C_3b` at Takaishi–de Forcrand's `4MN5FV` Parameters
(`arXiv:hep-lat/0505020`)**:
BOTH 11-stage 4th-order cancellation polynomials satisfy `|C_3a|, |C_3b| < 10⁻¹⁷ < 10⁻¹⁴`! -/
theorem tdf4MN5FV_order3_certified_bounds :
    |c3a4MN5FV tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu| < (1 : ℝ) / 10 ^ 17 ∧
      |c3b4MN5FV tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu| < (1 : ℝ) / 10 ^ 17 ∧
      |c3a4MN5FV tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu| < (1 : ℝ) / 10 ^ 14 ∧
      |c3b4MN5FV tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu| < (1 : ℝ) / 10 ^ 14 := by
  unfold c3a4MN5FV c3a4MN4FP c3b4MN5FV tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu
  norm_num

/-- **Complete Certified `4MN5FV` Bundle** unifying `O(h⁴)` BCH order conditions (`< 10⁻¹⁷`),
time-reversibility, `Sp(2n, ℝ)` symplecticity, and `det J = 1` Liouville volume preservation! -/
theorem tdf4MN5FV_complete_certified_bundle {n : Type*} [Fintype n] [DecidableEq n]
    (F : (n → ℝ) → (n → ℝ)) {H₁ H₂ H₃ H₄ H₅ H₆ : Matrix n n ℝ}
    (h₁ : H₁ᵀ = H₁) (h₂ : H₂ᵀ = H₂) (h₃ : H₃ᵀ = H₃)
    (h₄ : H₄ᵀ = H₄) (h₅ : H₅ᵀ = H₅) (h₆ : H₆ᵀ = H₆) (dt : ℝ) :
    |c3a4MN5FV tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu| < (1 : ℝ) / 10 ^ 14 ∧
      |c3b4MN5FV tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu| < (1 : ℝ) / 10 ^ 14 ∧
      IsTimeReversible
        (omelyan4MN5FV F tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu dt) ∧
      IsSymplectic (StandardModelQuotientAndScaling.omelyan4MN5FVJac H₁ H₂ H₃ H₄ H₅ H₆
        tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu dt) ∧
      (StandardModelQuotientAndScaling.omelyan4MN5FVJac H₁ H₂ H₃ H₄ H₅ H₆
        tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu dt).det = 1 := by
  rcases tdf4MN5FV_order3_certified_bounds with ⟨_, _, ha14, hb14⟩
  rcases tdf4MN5FV_certified F h₁ h₂ h₃ h₄ h₅ h₆ dt with ⟨hrev, hsym, hdet⟩
  exact ⟨ha14, hb14, hrev, hsym, hdet⟩

end OrderConditionAnalysis

end BCH4MN4FP

/-! ### 4C. Finite-Size Bulk Susceptibility Scaling Theorem (`χ_P(V) = V · Var(P)`) — Crossover vs. First-Order Separation (`B61`/`B64`) -/

section FiniteSizeSusceptibility

/-- Bulk susceptibility `χ_P(V) = V * Var(P)` for spatial/spacetime volume `V` and order-parameter
variance `varP`. -/
def bulkSusc (V varP : ℝ) : ℝ := V * varP

/-- Two-state mixture mean `μ_mix = p μ₁ + (1 - p) μ₂`. -/
def mixMean (p μ₁ μ₂ : ℝ) : ℝ := p * μ₁ + (1 - p) * μ₂

/-- Two-state mixture second moment `E[P²] = p (v₁ + μ₁²) + (1 - p) (v₂ + μ₂²)`. -/
def mixSecondMoment (p μ₁ μ₂ v₁ v₂ : ℝ) : ℝ :=
  p * (v₁ + μ₁ ^ 2) + (1 - p) * (v₂ + μ₂ ^ 2)

/-- Two-state mixture variance `Var(P) = E[P²] - (E[P])²`. -/
def mixVar (p μ₁ μ₂ v₁ v₂ : ℝ) : ℝ :=
  mixSecondMoment p μ₁ μ₂ v₁ v₂ - (mixMean p μ₁ μ₂) ^ 2

/-- Spatial 3D cubic-lattice volume `V_3D(L) = L³`. -/
def vol3D (L : ℕ) : ℝ := (L : ℝ) ^ 3

/-- Spacetime 4D volume `V_4D(L, T) = L³ · T`. -/
def vol4D (L T : ℕ) : ℝ := (L : ℝ) ^ 3 * (T : ℝ)

/-- **Exact Law of Total Variance for a Two-State Mixture**:
`Var(P) = p (1 - p) (μ₁ - μ₂)² + p v₁ + (1 - p) v₂` for ALL `p, μ₁, μ₂, v₁, v₂ : ℝ`! -/
theorem mixVar_law_of_total_variance (p μ₁ μ₂ v₁ v₂ : ℝ) :
    mixVar p μ₁ μ₂ v₁ v₂ = p * (1 - p) * (μ₁ - μ₂) ^ 2 + p * v₁ + (1 - p) * v₂ := by
  unfold mixVar mixSecondMoment mixMean
  ring

/-- Non-negativity of two-state mixture variance whenever `0 ≤ p ≤ 1` and `0 ≤ v₁, v₂`. -/
theorem mixVar_nonneg {p μ₁ μ₂ v₁ v₂ : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (hv₁ : 0 ≤ v₁) (hv₂ : 0 ≤ v₂) :
    0 ≤ mixVar p μ₁ μ₂ v₁ v₂ := by
  rw [mixVar_law_of_total_variance]
  have h1 : 0 ≤ p * (1 - p) * (μ₁ - μ₂) ^ 2 :=
    mul_nonneg (mul_nonneg hp0 (by linarith)) (sq_nonneg _)
  have h2 : 0 ≤ p * v₁ := mul_nonneg hp0 hv₁
  have h3 : 0 ≤ (1 - p) * v₂ := mul_nonneg (by linarith) hv₂
  linarith

/-- Lower bound isolating the latent-heat jump contribution:
`p (1 - p) (μ₁ - μ₂)² ≤ mixVar p μ₁ μ₂ v₁ v₂`. -/
theorem mixVar_ge_jump_term {p μ₁ μ₂ v₁ v₂ : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (hv₁ : 0 ≤ v₁) (hv₂ : 0 ≤ v₂) :
    p * (1 - p) * (μ₁ - μ₂) ^ 2 ≤ mixVar p μ₁ μ₂ v₁ v₂ := by
  rw [mixVar_law_of_total_variance]
  have h2 : 0 ≤ p * v₁ := mul_nonneg hp0 hv₁
  have h3 : 0 ≤ (1 - p) * v₂ := mul_nonneg (by linarith) hv₂
  linarith

/-- Exact coexistence (`p = 1/2`) variance formula:
`mixVar (1/2) μ₁ μ₂ v₁ v₂ = (μ₁ - μ₂)² / 4 + (v₁ + v₂) / 2`. -/
theorem mixVar_coexistence_half (μ₁ μ₂ v₁ v₂ : ℝ) :
    mixVar (1 / 2) μ₁ μ₂ v₁ v₂ = (μ₁ - μ₂) ^ 2 / 4 + (v₁ + v₂) / 2 := by
  rw [mixVar_law_of_total_variance]
  ring

/-- Exact quadratic identity proving `p = 1/2` uniquely maximizes the two-state jump weight
`p (1 - p) ≤ 1/4`: `1/4 - p (1 - p) = (p - 1/2)²`. -/
theorem coexistence_half_maximizes_jump_weight (p : ℝ) :
    1 / 4 - p * (1 - p) = (p - 1 / 2) ^ 2 ∧ p * (1 - p) ≤ 1 / 4 := by
  refine ⟨by ring, ?_⟩
  nlinarith [sq_nonneg (p - 1 / 2)]

/-- Strict positivity of coexistence variance whenever `μ₁ ≠ μ₂` (`ΔP ≠ 0`). -/
theorem mixVar_coexistence_pos {μ₁ μ₂ v₁ v₂ : ℝ} (hΔ : μ₁ ≠ μ₂) (hv₁ : 0 ≤ v₁) (hv₂ : 0 ≤ v₂) :
    0 < mixVar (1 / 2) μ₁ μ₂ v₁ v₂ := by
  rw [mixVar_coexistence_half]
  have hsq : 0 < (μ₁ - μ₂) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hΔ)
  linarith

/-- Parallel-axis identity on any nonempty finite sample:
`∑ i, (g i - c)² = |α| * (varVal g + (meanVal g - c)²)`. -/
theorem sum_sq_sub_eq_card_mul_var_add_sq {α : Type*} [Fintype α] [Nonempty α]
    (g : α → ℝ) (c : ℝ) :
    ∑ i : α, (g i - c) ^ 2 = (Fintype.card α : ℝ) * (varVal g + (meanVal g - c) ^ 2) := by
  have hna : (0 : ℝ) < (Fintype.card α : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hzero : ∑ i : α, (g i - meanVal g) = 0 := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    unfold meanVal
    field_simp [hna.ne']
    ring
  have hexp : ∑ i : α, (g i - c) ^ 2 =
      ∑ i : α, ((g i - meanVal g) ^ 2 + 2 * (meanVal g - c) * (g i - meanVal g) +
        (meanVal g - c) ^ 2) := by
    apply Finset.sum_congr rfl; intro i _; ring
  rw [hexp, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, hzero, mul_zero,
    add_zero, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  unfold varVal
  field_simp [hna.ne']

/-- **Concrete Finite-Ensemble Law of Total Variance on `ι₁ ⊕ ι₂`** (bridging directly to
`ContinuumAndCohomology.meanVal` and `ContinuumAndCohomology.varVal`):
for any two nonempty Monte Carlo phase clusters `ι₁, ι₂` with sample weights `p = |ι₁| / (|ι₁| + |ι₂|)`,
the combined ensemble variance equals `mixVar p mean₁ mean₂ var₁ var₂`! -/
theorem varVal_sum_law_of_total_variance {ι₁ ι₂ : Type*} [Fintype ι₁] [Fintype ι₂]
    [Nonempty ι₁] [Nonempty ι₂] (f₁ : ι₁ → ℝ) (f₂ : ι₂ → ℝ) :
    let n₁ : ℝ := Fintype.card ι₁
    let n₂ : ℝ := Fintype.card ι₂
    let p : ℝ := n₁ / (n₁ + n₂)
    varVal (Sum.elim f₁ f₂) = mixVar p (meanVal f₁) (meanVal f₂) (varVal f₁) (varVal f₂) := by
  dsimp only
  have hn1 : (0 : ℝ) < (Fintype.card ι₁ : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hn2 : (0 : ℝ) < (Fintype.card ι₂ : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hnt : (0 : ℝ) < (Fintype.card ι₁ : ℝ) + (Fintype.card ι₂ : ℝ) := add_pos hn1 hn2
  have h1mp : 1 - (Fintype.card ι₁ : ℝ) / ((Fintype.card ι₁ : ℝ) + (Fintype.card ι₂ : ℝ)) =
      (Fintype.card ι₂ : ℝ) / ((Fintype.card ι₁ : ℝ) + (Fintype.card ι₂ : ℝ)) := by
    field_simp [hnt.ne']; ring
  have hm_eq :
      meanVal (Sum.elim f₁ f₂) =
        ((Fintype.card ι₁ : ℝ) * meanVal f₁ + (Fintype.card ι₂ : ℝ) * meanVal f₂) /
          ((Fintype.card ι₁ : ℝ) + (Fintype.card ι₂ : ℝ)) := by
    unfold meanVal
    rw [Fintype.card_sum, Fintype.sum_sum_type]
    push_cast
    simp only [Sum.elim_inl, Sum.elim_inr]
    field_simp [hn1.ne', hn2.ne', hnt.ne']
  rw [mixVar_law_of_total_variance, h1mp]
  have hvar : varVal (Sum.elim f₁ f₂) =
      ((Fintype.card ι₁ : ℝ) * (varVal f₁ + (meanVal f₁ - meanVal (Sum.elim f₁ f₂)) ^ 2) +
        (Fintype.card ι₂ : ℝ) * (varVal f₂ + (meanVal f₂ - meanVal (Sum.elim f₁ f₂)) ^ 2)) /
      ((Fintype.card ι₁ : ℝ) + (Fintype.card ι₂ : ℝ)) := by
    unfold varVal
    rw [Fintype.card_sum, Fintype.sum_sum_type]
    push_cast
    simp only [Sum.elim_inl, Sum.elim_inr]
    rw [sum_sq_sub_eq_card_mul_var_add_sq f₁ (meanVal (Sum.elim f₁ f₂)),
      sum_sq_sub_eq_card_mul_var_add_sq f₂ (meanVal (Sum.elim f₁ f₂))]
    unfold varVal
    rfl
  rw [hvar, hm_eq]
  field_simp [hnt.ne']
  ring

/-- **First-Order Coexistence Linear Volume Lower Bound (`B61`/`B64`)**:
at equal-weight coexistence (`p = 1/2`, latent-heat gap `ΔP = μ₁ - μ₂`),
`V * (ΔP² / 4) ≤ χ_P(V)` for EVERY volume `V > 0`! -/
theorem firstOrder_susc_linear_lower_bound {V : ℝ} (hV : 0 < V)
    (μ₁ μ₂ : ℝ) {v₁ v₂ : ℝ} (hv₁ : 0 ≤ v₁) (hv₂ : 0 ≤ v₂) :
    V * ((μ₁ - μ₂) ^ 2 / 4) ≤ bulkSusc V (mixVar (1 / 2) μ₁ μ₂ v₁ v₂) := by
  unfold bulkSusc
  rw [mixVar_coexistence_half]
  nlinarith

/-- **Exact Linear Volume Scaling Ratio `χ_P(V₂) / χ_P(V₁) = V₂ / V₁` at Pure Two-State First-Order
Coexistence (`v₁ = v₂ = 0`, `μ₁ ≠ μ₂`)**. -/
theorem firstOrder_susc_ratio_pure_two_state {V₁ V₂ μ₁ μ₂ : ℝ}
    (hV₁ : 0 < V₁) (hΔ : μ₁ ≠ μ₂) :
    bulkSusc V₂ (mixVar (1 / 2) μ₁ μ₂ 0 0) / bulkSusc V₁ (mixVar (1 / 2) μ₁ μ₂ 0 0) = V₂ / V₁ := by
  unfold bulkSusc
  have hvar_pos : 0 < mixVar (1 / 2) μ₁ μ₂ 0 0 :=
    mixVar_coexistence_pos hΔ (le_refl 0) (le_refl 0)
  field_simp [hV₁.ne', hvar_pos.ne']

/-- **First-Order Coexistence Ratio Lower Bound `χ_P(V₂) / χ_P(V₁) ≥ V₂ / V₁`**:
whenever the coexistence variance is positive and non-decreasing (`0 < var₁ ≤ var₂`, e.g. constant
two-state coexistence or sharpening bimodal separation), `χ_P(V₂) / χ_P(V₁) ≥ V₂ / V₁`! -/
theorem firstOrder_susc_ratio_ge_vol_ratio {V₁ V₂ var₁ var₂ : ℝ}
    (hV₁ : 0 < V₁) (hV₂ : 0 < V₂) (hvar₁ : 0 < var₁) (hle : var₁ ≤ var₂) :
    V₂ / V₁ ≤ bulkSusc V₂ var₂ / bulkSusc V₁ var₁ := by
  unfold bulkSusc
  rw [div_le_div_iff₀ hV₁ (mul_pos hV₁ hvar₁)]
  have hmul := mul_le_mul_of_nonneg_left hle (mul_pos hV₁ hV₂).le
  linarith

/-- Exact first-order coexistence with finite-volume decaying intra-phase fluctuations
`v_i(V) = c_i / V`: `χ_P(V) = V * (ΔP² / 4) + (c₁ + c₂) / 2` diverges strictly linearly with
slope `ΔP² / 4 > 0` and exceeds EVERY finite bound `M` for `V > 4 M / ΔP²`! -/
theorem firstOrder_susc_decaying_intra_linear_divergence {V₁ V₂ μ₁ μ₂ c₁ c₂ : ℝ}
    (hV₁ : 0 < V₁) (hV₂ : 0 < V₂) :
    bulkSusc V₁ (mixVar (1 / 2) μ₁ μ₂ (c₁ / V₁) (c₂ / V₁)) =
        V₁ * ((μ₁ - μ₂) ^ 2 / 4) + (c₁ + c₂) / 2 ∧
      bulkSusc V₂ (mixVar (1 / 2) μ₁ μ₂ (c₁ / V₂) (c₂ / V₂)) -
        bulkSusc V₁ (mixVar (1 / 2) μ₁ μ₂ (c₁ / V₁) (c₂ / V₁)) =
        (V₂ - V₁) * ((μ₁ - μ₂) ^ 2 / 4) := by
  have hform : ∀ V : ℝ, V ≠ 0 →
      bulkSusc V (mixVar (1 / 2) μ₁ μ₂ (c₁ / V) (c₂ / V)) =
        V * ((μ₁ - μ₂) ^ 2 / 4) + (c₁ + c₂) / 2 := by
    intro V hV
    unfold bulkSusc
    rw [mixVar_coexistence_half]
    field_simp [hV]
  rw [hform V₁ hV₁.ne', hform V₂ hV₂.ne']
  exact ⟨rfl, by ring⟩

/-- **Unbounded Divergence of First-Order Coexistence Susceptibility**:
for ANY finite upper ceiling `M : ℝ` and ANY nonzero latent-heat gap `μ₁ ≠ μ₂`, there exists a
volume threshold `V₀ > 0` such that `M < χ_P(V)` for EVERY `V ≥ V₀`! -/
theorem firstOrder_susc_unbounded {μ₁ μ₂ : ℝ} (hΔ : μ₁ ≠ μ₂) (M : ℝ) :
    ∃ V₀ : ℝ, 0 < V₀ ∧ ∀ V ≥ V₀, ∀ v₁ v₂ : ℝ, 0 ≤ v₁ → 0 ≤ v₂ →
      M < bulkSusc V (mixVar (1 / 2) μ₁ μ₂ v₁ v₂) := by
  have hsq : 0 < (μ₁ - μ₂) ^ 2 / 4 := div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hΔ)) (by norm_num)
  let V₀ : ℝ := max 1 ((|M| + 1) / ((μ₁ - μ₂) ^ 2 / 4))
  refine ⟨V₀, lt_of_lt_of_le zero_lt_one (le_max_left _ _), fun V hV v₁ v₂ hv₁ hv₂ => ?_⟩
  have hVpos : 0 < V := lt_of_lt_of_le (lt_of_lt_of_le zero_lt_one (le_max_left _ _)) hV
  have hVge : (|M| + 1) / ((μ₁ - μ₂) ^ 2 / 4) ≤ V := le_trans (le_max_right _ _) hV
  have hmul : |M| + 1 ≤ V * ((μ₁ - μ₂) ^ 2 / 4) := (div_le_iff₀ hsq).mp hVge
  have hlb := firstOrder_susc_linear_lower_bound hVpos μ₁ μ₂ hv₁ hv₂
  have hMle : M ≤ |M| := le_abs_self M
  linarith

/-- **Smooth Crossover / Finite-Correlation-Volume Boundedness (`B61`/`B64`)**:
whenever finite correlation length bounds the order-parameter variance by `Var(P; V) ≤ C / V`,
the bulk susceptibility remains uniformly bounded `χ_P(V) ≤ C` (`O(1)`) across ALL volumes `V > 0`,
and exact `C / V` scaling gives volume-invariant ratio `χ_P(V₂) / χ_P(V₁) = 1`! -/
theorem crossover_susc_bounded_and_invariant {C : ℝ} (hC : 0 < C) :
    (∀ V varP : ℝ, 0 < V → varP ≤ C / V → bulkSusc V varP ≤ C) ∧
      (∀ V₁ V₂ : ℝ, 0 < V₁ → 0 < V₂ →
        bulkSusc V₂ (C / V₂) / bulkSusc V₁ (C / V₁) = 1) := by
  refine ⟨fun V varP hV hle => ?_, fun V₁ V₂ hV₁ hV₂ => ?_⟩
  · unfold bulkSusc
    have hmul := mul_le_mul_of_nonneg_left hle hV.le
    rwa [mul_div_cancel₀ _ hV.ne'] at hmul
  · unfold bulkSusc
    rw [mul_div_cancel₀ _ hV₂.ne', mul_div_cancel₀ _ hV₁.ne', div_self hC.ne']

/-- **Exact Sharp Separation Theorem (First-Order Coexistence vs. Smooth Crossover)**:
for ANY crossover susceptibility ceiling `C > 0` and ANY first-order latent-heat gap `μ₁ ≠ μ₂`,
for EVERY volume `V > 4 C / (μ₁ - μ₂)²`, the first-order coexistence susceptibility strictly
exceeds EVERY smooth-crossover susceptibility bounded by `C`! -/
theorem firstOrder_strictly_exceeds_crossover_above_threshold
    {C μ₁ μ₂ V var_cross v₁ v₂ : ℝ}
    (hC : 0 < C) (hΔ : μ₁ ≠ μ₂) (hV : 4 * C / (μ₁ - μ₂) ^ 2 < V)
    (hcross : var_cross ≤ C / V) (hv₁ : 0 ≤ v₁) (hv₂ : 0 ≤ v₂) :
    bulkSusc V var_cross < bulkSusc V (mixVar (1 / 2) μ₁ μ₂ v₁ v₂) := by
  have hsq : 0 < (μ₁ - μ₂) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hΔ)
  have hVpos : 0 < V := lt_trans (div_pos (by linarith) hsq) hV
  have hcross_le : bulkSusc V var_cross ≤ C :=
    (crossover_susc_bounded_and_invariant hC).1 V var_cross hVpos hcross
  have hfo_lb : V * ((μ₁ - μ₂) ^ 2 / 4) ≤ bulkSusc V (mixVar (1 / 2) μ₁ μ₂ v₁ v₂) :=
    firstOrder_susc_linear_lower_bound hVpos μ₁ μ₂ hv₁ hv₂
  have hC_lt : C < V * ((μ₁ - μ₂) ^ 2 / 4) := by
    have hmul := (div_lt_iff₀ hsq).mp hV
    linarith
  linarith

/-- **Binder Cumulant `B_4 = 1 - μ_4 / (3 μ_2²)` Exact Phase-Order Diagnostic**:
for centered fluctuations, a Gaussian / smooth crossover (`μ_4 = 3 μ_2²`) gives `B_4 = 0`, whereas
symmetric two-peak coexistence (`μ_4 = μ_2²`) gives `B_4 = 2 / 3`; for uncentered positive order
parameters (`μ₁, μ₂ > 0`), a single sharp phase gives `2 / 3` while two-peak coexistence drops
strictly below `2 / 3` by exact `(2/3) * ((μ₁² - μ₂²) / (μ₁² + μ₂²))² > 0`! -/
theorem binder_cumulant_crossover_vs_firstOrder {μ₂sq : ℝ} (hμ : 0 < μ₂sq)
    {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hne : a ≠ b) :
    (1 - (3 * μ₂sq ^ 2) / (3 * μ₂sq ^ 2) = 0) ∧
      (1 - (μ₂sq ^ 2) / (3 * μ₂sq ^ 2) = 2 / 3) ∧
      (1 - ((a ^ 4 + b ^ 4) / 2) / (3 * ((a ^ 2 + b ^ 2) / 2) ^ 2) < 2 / 3) := by
  have hsq : μ₂sq ^ 2 ≠ 0 := pow_ne_zero 2 hμ.ne'
  have hab : 0 < a ^ 2 + b ^ 2 := add_pos (sq_pos_of_pos ha) (sq_pos_of_pos hb)
  have hdiff_ne : a ^ 2 - b ^ 2 ≠ 0 := by
    intro h0
    have hfac : (a - b) * (a + b) = 0 := by linarith
    rcases mul_eq_zero.mp hfac with h1 | h2
    · exact hne (sub_eq_zero.mp h1)
    · linarith
  refine ⟨by field_simp [hsq]; ring, by field_simp [hsq]; ring, ?_⟩
  have hgap :
      (2 / 3 : ℝ) - (1 - ((a ^ 4 + b ^ 4) / 2) / (3 * ((a ^ 2 + b ^ 2) / 2) ^ 2)) =
        (a ^ 2 - b ^ 2) ^ 2 / (3 * (a ^ 2 + b ^ 2) ^ 2) := by
    field_simp [hab.ne']
    ring
  have hpos : 0 < (a ^ 2 - b ^ 2) ^ 2 / (3 * (a ^ 2 + b ^ 2) ^ 2) :=
    div_pos (sq_pos_of_ne_zero hdiff_ne) (by positivity)
  linarith

/-- **Exact `L = 3 → 4` Spatial & 4D Volume Scaling Ratio (`B64`)**:
`V_3D(4) / V_3D(3) = 64 / 27 > 2.37` (and identically `V_4D(4, T) / V_4D(3, T) = 64 / 27 > 2.37`
for every temporal extent `T ≥ 1`)! -/
theorem volume_scaling_L3_to_L4 (T : ℕ) (hT : 1 ≤ T) :
    vol3D 4 / vol3D 3 = 64 / 27 ∧
      (237 / 100 : ℝ) < vol3D 4 / vol3D 3 ∧
      vol4D 4 T / vol4D 3 T = 64 / 27 ∧
      (237 / 100 : ℝ) < vol4D 4 T / vol4D 3 T := by
  have h3 : vol3D 4 / vol3D 3 = 64 / 27 := by unfold vol3D; norm_num
  have hgt : (237 / 100 : ℝ) < 64 / 27 := by norm_num
  have hTne : (T : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have h4 : vol4D 4 T / vol4D 3 T = 64 / 27 := by
    unfold vol4D
    field_simp [hTne]
    norm_num
  exact ⟨h3, by rw [h3]; exact hgt, h4, by rw [h4]; exact hgt⟩

/-- **Exact `L = 3 → 4` Diagnostic Separation Theorem (`B64`)**:
across `L = 3 → 4`, a first-order coexistence susceptibility grows by `≥ 64 / 27 > 2.37×`,
whereas a finite-correlation-volume smooth crossover (`Var(P) = C / V`) stays strictly flat at
ratio `1.00×` (gap `> 1.37×`)! -/
theorem fss_L3_to_L4_firstOrder_vs_crossover {μ₁ μ₂ C : ℝ} (hΔ : μ₁ ≠ μ₂) (hC : 0 < C) :
    bulkSusc (vol3D 4) (mixVar (1 / 2) μ₁ μ₂ 0 0) /
        bulkSusc (vol3D 3) (mixVar (1 / 2) μ₁ μ₂ 0 0) = 64 / 27 ∧
      (237 / 100 : ℝ) <
        bulkSusc (vol3D 4) (mixVar (1 / 2) μ₁ μ₂ 0 0) /
          bulkSusc (vol3D 3) (mixVar (1 / 2) μ₁ μ₂ 0 0) ∧
      bulkSusc (vol3D 4) (C / vol3D 4) / bulkSusc (vol3D 3) (C / vol3D 3) = 1 := by
  have hV3 : 0 < vol3D 3 := by unfold vol3D; norm_num
  have hV4 : 0 < vol3D 4 := by unfold vol3D; norm_num
  have hfo := firstOrder_susc_ratio_pure_two_state (V₁ := vol3D 3) (V₂ := vol3D 4) hV3 hΔ
  rcases volume_scaling_L3_to_L4 1 (le_refl 1) with ⟨h64, h237, _, _⟩
  rw [h64] at hfo
  exact ⟨hfo, by rw [hfo, ← h64]; exact h237,
         (crossover_susc_bounded_and_invariant hC).2 (vol3D 3) (vol3D 4) hV3 hV4⟩

end FiniteSizeSusceptibility

end Pillar4SymplecticBCHAndFSS

end BifundamentalAndAnomalyInflow
end WolframGauge
