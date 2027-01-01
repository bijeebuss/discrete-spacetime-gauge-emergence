import Mathlib.Algebra.Polynomial.Derivative
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Complex.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import WolframGauge.BifundamentalAndAnomalyInflow
import WolframGauge.ChiralSymmetryAndReggeDynamics
import WolframGauge.ContinuumAndCohomology
import WolframGauge.LatticeGaugeCenter
import WolframGauge.StandardModelQuotientAndScaling

/-!
# Universal 1- & 2-Loop Non-Abelian Beta Functions & Scheme Invariance, Banks–Zaks Conformal-Window & IR Fixed-Point Theory, Georgi–Quinn–Weinberg Multi-Scale Running & `sin²θ_W(μ)` Evolution, and `6 × 6` Bifundamental Weak-Isospin Cross-Induction & Hypercharge Cascade Shield Algebra (`B68`)

> **STATUS: PROVED** — All universal 1- & 2-loop gauge beta-function / scheme-invariance /
> asymptotic-scaling, Banks–Zaks conformal-window / IR fixed-point, Georgi–Quinn–Weinberg
> multi-scale running / `sin²θ_W(μ)` evolution / Landau-pole, and `6 × 6` bifundamental
> weak-isospin cross-induction (`d_R, u_R` from `q_L, ℓ_L`) / hypercharge cascade shield
> theorems below are proved with zero `sorry`, zero `native_decide`, and strictly standard Lean
> axioms (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Pillar 1 — Universal 1- & 2-Loop Non-Abelian Gauge Beta Functions (`b_0, b_1`), Exact Scheme
   Invariance, & Continuum Asymptotic Scaling (`arXiv:1510.05018`, `arXiv:hep-lat/9207017`,
   `arXiv:1210.4997`)**:
   - Exact representation-theoretic definitions `b0Gen`, `b1Gen`, `beta0Phys`, `beta1Phys`
     specializing to fundamental `SU(N_c)`, adjoint, 2-index symmetric/antisymmetric
     representations, and Abelian `U(1)` (`C_2(G) = 0 ⇒ b_0 < 0, b_1 < 0`).
   - Exact universal pure Yang–Mills 2-loop exponent `β_1 / (2 β_0²) = 51 / 121` for ALL `N_c ≠ 0`.
   - Exact 2-loop scheme invariance via formal polynomial truncation (`Polynomial ℝ`): under any
     analytic coupling redefinition `g'² = g² + c_1 g⁴ + c_2 g⁶ + O(g⁸)`, `β_0' = β_0` and
     `β_1' = β_1` identically, while `β_2' = β_2 - c_1 β_1 + (c_2 - c_1²) β_0` is scheme-dependent
     (with explicit witness, 't Hooft `β_2' = 0` scheme existence, exact scheme-change group law,
     and Celmaster–Gonsalves `Λ`-ratio shift).
   - Exact 1-loop, asymptotic 2-loop, and exact integrated 2-loop RG scales (`Λ_1loop`, `Λ_2loop`,
     `Λ_2loopExact`), differential RG residuals (`O(g²) → O(g⁴) → 0`), exact log-ratio scaling
     laws, and critical-coupling `β_c(T) = 2 N_c / g²(T)` monotonicity and 2-loop shift contrast.

2. **Pillar 2 — Exact Banks–Zaks Conformal-Window Bounds & IR Fixed-Point Theory (`Banks & Zaks
   1982`, `DeGrand arXiv:1510.05018`)**:
   - Exact asymptotic-freedom upper bound `nfAF(N_c) = 11 N_c / 2` and 2-loop sign-flip lower
     bound `nfBZ(N_c) = 34 N_c³ / (13 N_c² - 3)`, universal positivity `0 < nfBZ(N_c) < nfAF(N_c)`
     for all `N_c ≥ 1` (and `N_c ≥ 2`), exact conformal-window width, and exact Veneziano
     large-`N_c` ratios with explicit finite-`N_c` deviation `102 / (13 (13 N_c² - 3))`.
   - Exact 2-loop Banks–Zaks IR fixed point `g_*² = -16 π² b_0 / b_1` (`α_* = -4 π b_0 / b_1`):
     positivity iff `nfBZ(N_c) < N_f < nfAF(N_c)`, exact root & uniqueness, exact IR attractiveness
     `β_2'(g_*²) > 0` vs. UV Gaussian slope `< 0`, strict `N_f`-monotonicity, arbitrary
     perturbative control as `N_f → nfAF(N_c)⁻`, exact phase trichotomy, integer `SU(2)`/`SU(3)`
     phase classification, `N_c`-independent adjoint conformal window, and SM/MSSM 1-loop signs.

3. **Pillar 3 — Exact Georgi–Quinn–Weinberg (1974) Multi-Scale Running & Weinberg-Angle Evolution
   `sin²θ_W(μ)` (Strict Anti-Numerology)**:
   - Exact 1-loop RG flow `α_i^{-1}(μ) = α_i^{-1}(M_G) - (b_i / (2π)) ln(M_G / μ)` (`b_i > 0` for
     asymptotic freedom), exact `N_gen`-independence of all pairwise running differences for SM and
     MSSM, exact electromagnetic projection `α_EM^{-1} = α_2^{-1} + (5/3) α_1^{-1}` and `b_EM`.
   - Exact closed-form Weinberg-angle evolution `sin²θ_W(μ) = 3/8 - (5/8)((b_2 - b_1)/(2π))
     α_EM(μ) ln(M_G / μ)`, strict `0 < sin²θ_W(μ) < 3/8` bound, exact `B`-ratio `B_SM = 115/218 <
     5/7 = B_MSSM`, exact convexity/concavity trichotomy controlled by `-sign(b_EM)`, and exact
     Landau-pole / IR-confinement scale existence & uniqueness.

4. **Pillar 4 — Exact `6 × 6` Bifundamental Weak-Isospin Cross-Induction (`d_R, u_R` from
   `q_L, ℓ_L`) & Hypercharge Cascade Shield Algebra (`B63` / `B66`)**:
   - Exact `SU(2)` invariant antisymmetric tensor `eps2`, pseudoreality `U₂ᵀ eps2 U₂ = eps2` and
     `eps2 U₂ eps2ᴴ = U₂.map star` for ALL `U₂ ∈ SU(2)`, explicit `3 × 3` adjoint representation
     `Ad(U₂)` and exact character identity `χ_2(U₂)² = 1 + χ_3(U₂)` (`2 ⊗ 2 = 1 ⊕ 3`).
   - Exact weak-isospin contraction operators extracting BOTH `d_R : (1, 3)_{-2}` (`2 ⊗ 2̄ → 1`) and
     `u_R : (1, 3)_{+4}` (`2 ⊗ 2 → 1` via `eps2`) from `q_L : (2, 3)_{+1}` and `(2, 1)_{+3}`,
     exact local `U(1) × SU(2) × SU(3)` gauge covariance (complete `SU(2)` cancellation via
     partial-trace cyclicity!), strict Tong `ℤ_6` invariance, and unitary trace-norm bounds.
   - Exact cubic/quartic hypercharge cascade shield theorems: Gaussian/heat-kernel power law
     `p^{k²} ≤ p^k ≤ p`, `q = 1, 2, 3, 4, 6` cascade hierarchy, exact threshold inversion
     `p^k ≥ τ ↔ p ≥ τ^{1/k}`, Chebyshev multiple-angle & `1 - cos(k θ) ≤ k² (1 - cos θ)` bounds,
     and finite-ensemble Cauchy–Schwarz & Jensen product-channel shield inequalities.
-/

namespace WolframGauge
namespace RenormalizationAndRunning

noncomputable section

open Matrix Polynomial
open scoped Kronecker
open WolframGauge.LatticeGaugeCenter (IsUnitary isUnitary_one isUnitary_conjTranspose
  isUnitary_mul gaugeLink centerMat)
open WolframGauge.ChiralSymmetryAndReggeDynamics (IsUnitMod isUnitMod_ne_zero isUnitMod_one
  isUnitMod_star isUnitMod_mul isUnitMod_zpow prodLink prodLink_isUnitary)
open WolframGauge.ContinuumAndCohomology (beta0OneLoop)
open WolframGauge.StandardModelQuotientAndScaling (IsSU isSU_one isSU_mul isSU_conjTranspose
  isUnitMod_star_eq_inv isUnitMod_pow isUnitMod_iff_norm_eq_one
  zetaN zetaN_isUnitMod zetaN_pow zetaN_pow_N zeta6_sq_eq_zeta3 zeta6_cube_eq_neg_one
  SMRepCharge SatisfiesTongZ6 smCenterPhase smCenterPhase_eq_one_iff_tong
  znAvg znAvgC)
open WolframGauge.BifundamentalAndAnomalyInflow (kronMat kronMat_apply kronMat_one_one
  kronMat_smul_left kronMat_smul_right kronMat_smul_smul kronMat_mul kronMat_conjTranspose
  kronMat_transpose kronMat_trace kronMat_isUnitary
  bifundLink bifundLink_one bifundLink_mul bifundLink_conjTranspose bifundLink_isUnitary
  bifundLink_trace bifundXi6Act bifundLink_qL_xi6_invariant u1LinkGauge bifundGaugeMat
  bifundLink_gauge_covariance ptraceLeft ptraceRight ptrace2 ptrace3
  ptraceLeft_kronMat ptraceLeft_smul ptraceLeft_mul_one_kron
  pauliMat pauliMat_trace_zero pauliMat_anticomm
  smBeta1GUT smBeta2 smBeta3)

/-! ## Pillar 1: Universal 1- & 2-Loop Non-Abelian Gauge Beta Functions (`b_0, b_1`), Exact Scheme Invariance, & Continuum Scaling (`arXiv:1510.05018`, `arXiv:hep-lat/9207017`, `arXiv:1210.4997`) -/

section Pillar1BetaFunctionsAndSchemeInvariance

/-! ### 1A. Representation-Theoretic Casimirs & Universal 1- & 2-Loop Beta Functions -/

section RepCasimirsAndBetaCoeffs

/-- Dimension of the fundamental representation of `SU(N_c)`. -/
def dimFund (Nc : ℝ) : ℝ := Nc

/-- Dimension of the adjoint representation of `SU(N_c)`: `dim(Adj) = N_c² - 1`. -/
def dimAdj (Nc : ℝ) : ℝ := Nc ^ 2 - 1

/-- Dimension of the 2-index symmetric representation `S₂` of `SU(N_c)`: `N_c (N_c + 1) / 2`. -/
def dimSym2 (Nc : ℝ) : ℝ := Nc * (Nc + 1) / 2

/-- Dimension of the 2-index antisymmetric representation `A₂` of `SU(N_c)`: `N_c (N_c - 1) / 2`. -/
def dimAnti2 (Nc : ℝ) : ℝ := Nc * (Nc - 1) / 2

/-- Dynkin index of the fundamental representation of `SU(N_c)`: `T(F) = 1 / 2`. -/
def tFund : ℝ := 1 / 2

/-- Quadratic Casimir of the fundamental representation of `SU(N_c)`:
`C₂(F) = (N_c² - 1) / (2 N_c)`. -/
def c2Fund (Nc : ℝ) : ℝ := (Nc ^ 2 - 1) / (2 * Nc)

/-- Dynkin index of the adjoint representation of `SU(N_c)`: `T(Adj) = N_c`. -/
def tAdj (Nc : ℝ) : ℝ := Nc

/-- Quadratic Casimir of the adjoint representation of `SU(N_c)`: `C₂(Adj) = N_c`. -/
def c2Adj (Nc : ℝ) : ℝ := Nc

/-- Dynkin index of the 2-index symmetric representation `S₂` of `SU(N_c)`: `(N_c + 2) / 2`. -/
def tSym2 (Nc : ℝ) : ℝ := (Nc + 2) / 2

/-- Quadratic Casimir of the 2-index symmetric representation `S₂` of `SU(N_c)`:
`(N_c - 1)(N_c + 2) / N_c`. -/
def c2Sym2 (Nc : ℝ) : ℝ := (Nc - 1) * (Nc + 2) / Nc

/-- Dynkin index of the 2-index antisymmetric representation `A₂` of `SU(N_c)`: `(N_c - 2) / 2`. -/
def tAnti2 (Nc : ℝ) : ℝ := (Nc - 2) / 2

/-- Quadratic Casimir of the 2-index antisymmetric representation `A₂` of `SU(N_c)`:
`(N_c + 1)(N_c - 2) / N_c`. -/
def c2Anti2 (Nc : ℝ) : ℝ := (Nc + 1) * (Nc - 2) / Nc

/-- Universal 1-loop gauge beta-function coefficient `b₀` for `n_f` Dirac fermions in an arbitrary
representation `R` with Dynkin index `T(R)` and gauge-group adjoint Casimir `C₂(G)`:
`b₀ = (11 / 3) C₂(G) - (4 / 3) n_f T(R)`. -/
def b0Gen (C2G nf TR : ℝ) : ℝ :=
  (11 / 3 : ℝ) * C2G - (4 / 3 : ℝ) * nf * TR

/-- Universal 2-loop gauge beta-function coefficient `b₁` (Caswell 1974 / Jones 1974) for `n_f`
Dirac fermions in representation `R`:
`b₁ = (34 / 3) C₂(G)² - n_f T(R) ((20 / 3) C₂(G) + 4 C₂(R))`. -/
def b1Gen (C2G nf TR C2R : ℝ) : ℝ :=
  (34 / 3 : ℝ) * C2G ^ 2 - nf * TR * ((20 / 3 : ℝ) * C2G + 4 * C2R)

/-- Universal 1-loop gauge beta-function coefficient including `n_s` complex scalars in
representation `S` with Dynkin index `T(S)`:
`b₀ = (11 / 3) C₂(G) - (4 / 3) n_f T(R) - (1 / 3) n_s T(S)`. -/
def b0GenWithScalars (C2G nf TR ns TS : ℝ) : ℝ :=
  (11 / 3 : ℝ) * C2G - (4 / 3 : ℝ) * nf * TR - (1 / 3 : ℝ) * ns * TS

/-- Loop-normalized 1-loop beta-function coefficient `β₀ = b₀ / (16 π²)`. -/
noncomputable def beta0Phys (b0 : ℝ) : ℝ :=
  b0 / (16 * Real.pi ^ 2)

/-- Loop-normalized 2-loop beta-function coefficient `β₁ = b₁ / (16 π²)²`. -/
noncomputable def beta1Phys (b1 : ℝ) : ℝ :=
  b1 / (16 * Real.pi ^ 2) ^ 2

/-- Fundamental-representation `SU(N_c)` 1-loop beta coefficient `b₀(N_c, n_f)`. -/
def b0Fund (Nc nf : ℝ) : ℝ := b0Gen Nc nf tFund

/-- Fundamental-representation `SU(N_c)` 2-loop beta coefficient `b₁(N_c, n_f)`. -/
def b1Fund (Nc nf : ℝ) : ℝ := b1Gen Nc nf tFund (c2Fund Nc)

/-- Adjoint-representation `SU(N_c)` 1-loop beta coefficient `b₀^{Adj}(N_c, n_f)`. -/
def b0Adj (Nc nf : ℝ) : ℝ := b0Gen Nc nf (tAdj Nc)

/-- Adjoint-representation `SU(N_c)` 2-loop beta coefficient `b₁^{Adj}(N_c, n_f)`. -/
def b1Adj (Nc nf : ℝ) : ℝ := b1Gen Nc nf (tAdj Nc) (c2Adj Nc)

/-- 2-index symmetric `SU(N_c)` 1-loop beta coefficient `b₀^{S₂}(N_c, n_f)`. -/
def b0Sym2 (Nc nf : ℝ) : ℝ := b0Gen Nc nf (tSym2 Nc)

/-- 2-index symmetric `SU(N_c)` 2-loop beta coefficient `b₁^{S₂}(N_c, n_f)`. -/
def b1Sym2 (Nc nf : ℝ) : ℝ := b1Gen Nc nf (tSym2 Nc) (c2Sym2 Nc)

/-- 2-index antisymmetric `SU(N_c)` 1-loop beta coefficient `b₀^{A₂}(N_c, n_f)`. -/
def b0Anti2 (Nc nf : ℝ) : ℝ := b0Gen Nc nf (tAnti2 Nc)

/-- 2-index antisymmetric `SU(N_c)` 2-loop beta coefficient `b₁^{A₂}(N_c, n_f)`. -/
def b1Anti2 (Nc nf : ℝ) : ℝ := b1Gen Nc nf (tAnti2 Nc) (c2Anti2 Nc)

/-- Fundamental Casimir–Dynkin trace identity `C₂(F) dim(F) = T(F) dim(Adj)` for all `N_c ≠ 0`. -/
theorem casimir_index_identity_fund {Nc : ℝ} (hNc : Nc ≠ 0) :
    c2Fund Nc * dimFund Nc = tFund * dimAdj Nc := by
  unfold c2Fund dimFund tFund dimAdj
  field_simp [hNc]

/-- Adjoint Casimir–Dynkin trace identity `C₂(Adj) dim(Adj) = T(Adj) dim(Adj)`. -/
theorem casimir_index_identity_adj (Nc : ℝ) :
    c2Adj Nc * dimAdj Nc = tAdj Nc * dimAdj Nc := rfl

/-- 2-index symmetric Casimir–Dynkin trace identity `C₂(S₂) dim(S₂) = T(S₂) dim(Adj)`. -/
theorem casimir_index_identity_sym2 {Nc : ℝ} (hNc : Nc ≠ 0) :
    c2Sym2 Nc * dimSym2 Nc = tSym2 Nc * dimAdj Nc := by
  unfold c2Sym2 dimSym2 tSym2 dimAdj
  field_simp [hNc]
  ring

/-- 2-index antisymmetric Casimir–Dynkin trace identity `C₂(A₂) dim(A₂) = T(A₂) dim(Adj)`. -/
theorem casimir_index_identity_anti2 {Nc : ℝ} (hNc : Nc ≠ 0) :
    c2Anti2 Nc * dimAnti2 Nc = tAnti2 Nc * dimAdj Nc := by
  unfold c2Anti2 dimAnti2 tAnti2 dimAdj
  field_simp [hNc]
  ring

/-- Tensor-square `F ⊗ F = S₂ ⊕ A₂` dimension and Dynkin-index additivity for all `N_c : ℝ`. -/
theorem tensor_square_dim_and_index_decomp (Nc : ℝ) :
    dimSym2 Nc + dimAnti2 Nc = Nc ^ 2 ∧ tSym2 Nc + tAnti2 Nc = tAdj Nc := by
  unfold dimSym2 dimAnti2 tSym2 tAnti2 tAdj
  exact ⟨by ring, by ring⟩

/-- Exact low-`N_c` representation coincidences:
for `SU(2)`, `S₂ ≅ Adj` and `A₂ ≅ 1`; for `SU(3)`, `A₂ ≅ F̄` (`dim, T, C₂` coincide). -/
theorem low_Nc_rep_coincidences :
    (dimSym2 2 = dimAdj 2 ∧ tSym2 2 = tAdj 2 ∧ c2Sym2 2 = c2Adj 2) ∧
      (dimAnti2 2 = 1 ∧ tAnti2 2 = 0 ∧ c2Anti2 2 = 0) ∧
      (dimAnti2 3 = dimFund 3 ∧ tAnti2 3 = tFund ∧ c2Anti2 3 = c2Fund 3) := by
  unfold dimSym2 dimAdj tSym2 tAdj c2Sym2 c2Adj dimAnti2 tAnti2 c2Anti2 dimFund tFund c2Fund
  norm_num

/-- Closed-form fundamental `SU(N_c)` 1-loop beta coefficient `b₀(N_c, n_f) = (11/3) N_c - (2/3) n_f`. -/
theorem b0Fund_eq_closed_form (Nc nf : ℝ) :
    b0Fund Nc nf = (11 / 3 : ℝ) * Nc - (2 / 3 : ℝ) * nf := by
  unfold b0Fund b0Gen tFund
  ring

/-- Exact bridge to `ContinuumAndCohomology.beta0OneLoop`. -/
theorem b0Fund_eq_beta0OneLoop (Nc nf : ℝ) :
    b0Fund Nc nf = beta0OneLoop Nc nf := by
  rw [b0Fund_eq_closed_form]
  unfold beta0OneLoop
  ring

/-- Closed-form fundamental `SU(N_c)` 2-loop beta coefficient for ALL `N_c ≠ 0`:
`b₁(N_c, n_f) = (34 / 3) N_c² - n_f * ((13 N_c² - 3) / (3 N_c))`. -/
theorem b1Fund_eq_closed_form {Nc : ℝ} (hNc : Nc ≠ 0) (nf : ℝ) :
    b1Fund Nc nf = (34 / 3 : ℝ) * Nc ^ 2 - nf * ((13 * Nc ^ 2 - 3) / (3 * Nc)) := by
  unfold b1Fund b1Gen tFund c2Fund
  field_simp [hNc]
  ring

/-- Exact `SU(3)` and `SU(2)` fundamental 1- and 2-loop beta-function formulas:
`SU(3)`: `b₀ = 11 - (2/3) n_f`, `b₁ = 102 - (38/3) n_f`;
`SU(2)`: `b₀ = 22/3 - (2/3) n_f`, `b₁ = 136/3 - (49/6) n_f`. -/
theorem b0Fund_b1Fund_su3_su2_exact (nf : ℝ) :
    b0Fund 3 nf = 11 - (2 / 3 : ℝ) * nf ∧
      b1Fund 3 nf = 102 - (38 / 3 : ℝ) * nf ∧
      b0Fund 2 nf = 22 / 3 - (2 / 3 : ℝ) * nf ∧
      b1Fund 2 nf = 136 / 3 - (49 / 6 : ℝ) * nf := by
  rw [b0Fund_eq_closed_form, b0Fund_eq_closed_form,
    b1Fund_eq_closed_form (by norm_num), b1Fund_eq_closed_form (by norm_num)]
  refine ⟨by ring, by ring, by ring, by ring⟩

/-- Closed-form adjoint `SU(N_c)` 1- and 2-loop beta coefficients:
`b₀^{Adj} = ((11 - 4 n_f) / 3) N_c` and `b₁^{Adj} = ((34 - 32 n_f) / 3) N_c²`. -/
theorem b0Adj_b1Adj_closed_form (Nc nf : ℝ) :
    b0Adj Nc nf = ((11 - 4 * nf) / 3) * Nc ∧
      b1Adj Nc nf = ((34 - 32 * nf) / 3) * Nc ^ 2 := by
  unfold b0Adj b1Adj b0Gen b1Gen tAdj c2Adj
  exact ⟨by ring, by ring⟩

/-- Exact `𝒩 = 1` super-Yang–Mills (`n_W = 1` adjoint Weyl gaugino = `n_f = 1 / 2` Dirac):
`b₀ = 3 N_c`, `b₁ = 6 N_c²` (matching exact NSVZ `b₁ / (2 b₀²) = 1 / 3`!). -/
theorem b0Adj_b1Adj_n1_sym (Nc : ℝ) :
    b0Adj Nc (1 / 2) = 3 * Nc ∧ b1Adj Nc (1 / 2) = 6 * Nc ^ 2 ∧
      (Nc ≠ 0 → b1Adj Nc (1 / 2) / (2 * (b0Adj Nc (1 / 2)) ^ 2) = 1 / 3) := by
  rcases b0Adj_b1Adj_closed_form Nc (1 / 2) with ⟨h0, h1⟩
  refine ⟨by rw [h0]; ring, by rw [h1]; ring, fun hNc => ?_⟩
  rw [h0, h1]
  field_simp [hNc]
  ring

/-- Complete `N_c`-independence of adjoint asymptotic-freedom (`n_f < 11 / 4`) and 2-loop
sign-flip (`n_f < 17 / 16`) thresholds for ALL `N_c > 0`. -/
theorem b0Adj_b1Adj_pos_iff_Nc_independent {Nc : ℝ} (hNc : 0 < Nc) (nf : ℝ) :
    (0 < b0Adj Nc nf ↔ nf < 11 / 4) ∧ (0 < b1Adj Nc nf ↔ nf < 17 / 16) := by
  rcases b0Adj_b1Adj_closed_form Nc nf with ⟨h0, h1⟩
  have hNc2 : 0 < Nc ^ 2 := sq_pos_of_pos hNc
  rw [h0, h1]
  constructor
  · rw [mul_pos_iff_of_pos_right hNc]; constructor <;> intro h <;> linarith
  · rw [mul_pos_iff_of_pos_right hNc2]; constructor <;> intro h <;> linarith

/-- Closed-form 2-index symmetric `SU(N_c)` beta coefficients and exact `N_c = 2` coincidence
with the adjoint representation. -/
theorem b0Sym2_b1Sym2_closed_form {Nc : ℝ} (hNc : Nc ≠ 0) (nf : ℝ) :
    b0Sym2 Nc nf = (11 / 3 : ℝ) * Nc - (2 / 3 : ℝ) * nf * (Nc + 2) ∧
      b1Sym2 Nc nf = (34 / 3 : ℝ) * Nc ^ 2 -
        nf * (Nc + 2) * ((16 * Nc ^ 2 + 6 * Nc - 12) / (3 * Nc)) ∧
      b0Sym2 2 nf = b0Adj 2 nf ∧ b1Sym2 2 nf = b1Adj 2 nf := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold b0Sym2 b0Gen tSym2; ring
  · unfold b1Sym2 b1Gen tSym2 c2Sym2; field_simp [hNc]; ring
  · unfold b0Sym2 b0Adj b0Gen tSym2 tAdj; ring
  · unfold b1Sym2 b1Adj b1Gen tSym2 c2Sym2 tAdj c2Adj; ring

/-- Closed-form 2-index antisymmetric `SU(N_c)` beta coefficients, `N_c = 2` singlet decoupling
(reduces identically to pure Yang–Mills!), and `N_c = 3` coincidence with fundamental quarks. -/
theorem b0Anti2_b1Anti2_closed_form {Nc : ℝ} (hNc : Nc ≠ 0) (nf : ℝ) :
    b0Anti2 Nc nf = (11 / 3 : ℝ) * Nc - (2 / 3 : ℝ) * nf * (Nc - 2) ∧
      b1Anti2 Nc nf = (34 / 3 : ℝ) * Nc ^ 2 -
        nf * (Nc - 2) * ((16 * Nc ^ 2 - 6 * Nc - 12) / (3 * Nc)) ∧
      (b0Anti2 2 nf = b0Fund 2 0 ∧ b1Anti2 2 nf = b1Fund 2 0) ∧
      (b0Anti2 3 nf = b0Fund 3 nf ∧ b1Anti2 3 nf = b1Fund 3 nf) := by
  refine ⟨?_, ?_, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · unfold b0Anti2 b0Gen tAnti2; ring
  · unfold b1Anti2 b1Gen tAnti2 c2Anti2; field_simp [hNc]; ring
  · unfold b0Anti2 b0Fund b0Gen tAnti2 tFund; ring
  · unfold b1Anti2 b1Fund b1Gen tAnti2 c2Anti2 tFund c2Fund; ring
  · unfold b0Anti2 b0Fund b0Gen tAnti2 tFund; ring
  · unfold b1Anti2 b1Fund b1Gen tAnti2 c2Anti2 tFund c2Fund; ring

/-- **Abelian `U(1)` Strict Infrared Freedom at BOTH 1-Loop and 2-Loop**:
whenever `C₂(G) = 0` and matter is charged (`n_f > 0, T(R) > 0, C₂(R) > 0`), BOTH `b₀ < 0` and
`b₁ < 0` strictly (Abelian gauge theories can NEVER be asymptotically free or have a 2-loop
Banks–Zaks fixed point!). -/
theorem abelian_u1_strictly_ir_free {nf TR C2R : ℝ}
    (hnf : 0 < nf) (hTR : 0 < TR) (hC2 : 0 < C2R) :
    b0Gen 0 nf TR < 0 ∧ b1Gen 0 nf TR C2R < 0 := by
  unfold b0Gen b1Gen
  constructor
  · have hpos : 0 < (4 / 3 : ℝ) * nf * TR := by positivity
    linarith
  · have hpos : 0 < nf * TR * (4 * C2R) := by positivity
    linarith

/-- Exact 1- and 2-loop QED (`C₂(G) = 0, T(R) = 1, C₂(R) = 1`) beta coefficients for `n_f`
unit-charge Dirac fermions: `b₀ = -(4/3) n_f`, `b₁ = -4 n_f`. -/
theorem qed_one_two_loop_exact (nf : ℝ) :
    b0Gen 0 nf 1 = -(4 / 3 : ℝ) * nf ∧ b1Gen 0 nf 1 1 = -4 * nf := by
  unfold b0Gen b1Gen
  exact ⟨by ring, by ring⟩

/-- Exact cancellation of loop factors `(16 π²)²` in the universal 2-loop scaling exponent:
`β₁ / (2 β₀²) = b₁ / (2 b₀²)`. -/
theorem betaPhys_two_loop_exponent_eq (b0 b1 : ℝ) :
    beta1Phys b1 / (2 * (beta0Phys b0) ^ 2) = b1 / (2 * b0 ^ 2) := by
  unfold beta0Phys beta1Phys
  have hpi : (16 * Real.pi ^ 2 : ℝ) ≠ 0 := by positivity
  field_simp [hpi]

/-- Sign preservation under `(16 π²)` loop normalization: `β₀ > 0 ↔ b₀ > 0`, `β₁ > 0 ↔ b₁ > 0`,
and `β₁ < 0 ↔ b₁ < 0`. -/
theorem betaPhys_sign_iff (b0 b1 : ℝ) :
    (0 < beta0Phys b0 ↔ 0 < b0) ∧ (0 < beta1Phys b1 ↔ 0 < b1) ∧ (beta1Phys b1 < 0 ↔ b1 < 0) := by
  unfold beta0Phys beta1Phys
  have h1 : (0 : ℝ) < 16 * Real.pi ^ 2 := by positivity
  have h2 : (0 : ℝ) < (16 * Real.pi ^ 2) ^ 2 := sq_pos_of_pos h1
  exact ⟨div_pos_iff_of_pos_right h1, div_pos_iff_of_pos_right h2,
         div_neg_iff.trans ⟨fun h => h.elim (fun ⟨_, h'⟩ => by linarith) (fun ⟨h', _⟩ => h'),
           fun h => Or.inr ⟨h, h2⟩⟩⟩

/-- **Universal Pure Yang–Mills 2-Loop Exponent `β₁ / (2 β₀²) = 51 / 121` for ALL `N_c ≠ 0`**:
complete `N_c`-independence (and representation-independence when `n_f = 0`) of the universal
asymptotic-scaling power-law exponent! -/
theorem pureYM_two_loop_exponent_universal {Nc : ℝ} (hNc : Nc ≠ 0) (TR C2R : ℝ) :
    beta1Phys (b1Gen Nc 0 TR C2R) / (2 * (beta0Phys (b0Gen Nc 0 TR)) ^ 2) = 51 / 121 ∧
      beta1Phys (b1Fund Nc 0) / (2 * (beta0Phys (b0Fund Nc 0)) ^ 2) = 51 / 121 := by
  rw [betaPhys_two_loop_exponent_eq, betaPhys_two_loop_exponent_eq]
  unfold b0Fund b1Fund b0Gen b1Gen
  constructor <;> (field_simp [hNc]; ring)

/-- Universal fermion screening monotonicity: for any `T(R) > 0` and `(20/3) C₂(G) + 4 C₂(R) > 0`,
BOTH `b₀` and `b₁` strictly decrease with `n_f`. -/
theorem b0Gen_b1Gen_strictAnti_nf {C2G TR C2R nf₁ nf₂ : ℝ}
    (hTR : 0 < TR) (hpos : 0 < (20 / 3 : ℝ) * C2G + 4 * C2R)
    (hlt : nf₁ < nf₂) :
    b0Gen C2G nf₂ TR < b0Gen C2G nf₁ TR ∧
      b1Gen C2G nf₂ TR C2R < b1Gen C2G nf₁ TR C2R := by
  unfold b0Gen b1Gen
  constructor
  · nlinarith
  · have hprod : 0 < TR * ((20 / 3 : ℝ) * C2G + 4 * C2R) := mul_pos hTR hpos
    nlinarith

/-- Adding complex scalars (`n_s > 0, T(S) > 0`) strictly reduces `b₀` relative to the scalar-free
theory (`b0GenWithScalars < b0Gen`). -/
theorem b0GenWithScalars_lt_b0Gen {C2G nf TR ns TS : ℝ} (hns : 0 < ns) (hTS : 0 < TS) :
    b0GenWithScalars C2G nf TR ns TS < b0Gen C2G nf TR := by
  unfold b0GenWithScalars b0Gen
  have hpos : 0 < (1 / 3 : ℝ) * ns * TS := by positivity
  linarith

end RepCasimirsAndBetaCoeffs

/-! ### 1B. Exact 2-Loop Scheme Invariance Theorem (`Polynomial ℝ` Formal Power-Series Truncation) -/

section TwoLoopSchemeInvariance

/-- Truncated analytic coupling redefinition polynomial `P(u) = u + c₁ u² + c₂ u³ ∈ ℝ[X]`
encoding `g'² = g² + c₁ g⁴ + c₂ g⁶ + O(g⁸)` with `u = g²`. -/
noncomputable def couplingMapPoly (c1 c2 : ℝ) : Polynomial ℝ :=
  X + C c1 * X ^ 2 + C c2 * X ^ 3

/-- Truncated 3-loop beta-function polynomial `B(u) = -2 (β₀ u² + β₁ u³ + β₂ u⁴) ∈ ℝ[X]`
encoding `μ d(g²)/dμ = -2 (β₀ g⁴ + β₁ g⁶ + β₂ g⁸ + O(g¹⁰))`. -/
noncomputable def betaTruncPoly (β0 β1 β2 : ℝ) : Polynomial ℝ :=
  C (-2 : ℝ) * (C β0 * X ^ 2 + C β1 * X ^ 3 + C β2 * X ^ 4)

/-- Exact 3-loop scheme transformation map on `(β₀, β₁, β₂)` induced by `u' = u + c₁ u² + c₂ u³`:
`(β₀, β₁, β₂) ↦ (β₀, β₁, β₂ - c₁ β₁ + (c₂ - c₁²) β₀)`. -/
def schemeTransform (c1 c2 β0 β1 β2 : ℝ) : ℝ × ℝ × ℝ :=
  (β0, β1, β2 - c1 * β1 + (c2 - c1 ^ 2) * β0)

/-- Truncated composition law of two analytic coupling redefinitions
`u' = u + c₁ u² + c₂ u³ + O(u⁴)` followed by `u'' = u' + d₁ u'² + d₂ u'³ + O(u'⁴)`:
`u'' = u + (c₁ + d₁) u² + (c₂ + d₂ + 2 c₁ d₁) u³ + O(u⁴)`. -/
def schemeComp (c1 c2 d1 d2 : ℝ) : ℝ × ℝ :=
  (c1 + d1, c2 + d2 + 2 * c1 * d1)

/-- Exact truncated inverse of a coupling redefinition `(c₁, c₂)`:
`(-c₁, 2 c₁² - c₂)`. -/
def schemeInv (c1 c2 : ℝ) : ℝ × ℝ :=
  (-c1, 2 * c1 ^ 2 - c2)

/-- Exact formal derivative of `couplingMapPoly c1 c2`: `P'(u) = 1 + 2 c₁ u + 3 c₂ u²`. -/
theorem couplingMapPoly_derivative (c1 c2 : ℝ) :
    Polynomial.derivative (couplingMapPoly c1 c2) =
      1 + C (2 * c1) * X + C (3 * c2) * X ^ 2 := by
  unfold couplingMapPoly
  simp only [derivative_add, derivative_X, derivative_mul, derivative_C, zero_mul, zero_add,
    derivative_pow, Nat.cast_ofNat, Nat.reduceSub, pow_one, mul_one, C_mul, C_ofNat]
  ring

/-- Exact coefficient extraction through degree `4` of the chain-rule LHS
`P'(u) * B(u)` in `ℝ[X]`. -/
theorem scheme_lhs_coeffs (c1 c2 β0 β1 β2 : ℝ) :
    let lhs := Polynomial.derivative (couplingMapPoly c1 c2) * betaTruncPoly β0 β1 β2
    lhs.coeff 0 = 0 ∧
      lhs.coeff 1 = 0 ∧
      lhs.coeff 2 = -2 * β0 ∧
      lhs.coeff 3 = -2 * (β1 + 2 * c1 * β0) ∧
      lhs.coeff 4 = -2 * (β2 + 2 * c1 * β1 + 3 * c2 * β0) := by
  dsimp only
  rw [couplingMapPoly_derivative]
  unfold betaTruncPoly
  have hexp :
      (1 + C (2 * c1) * X + C (3 * c2) * X ^ 2) *
          (C (-2 : ℝ) * (C β0 * X ^ 2 + C β1 * X ^ 3 + C β2 * X ^ 4)) =
        C (-2 * β0) * X ^ 2 +
        C (-2 * (β1 + 2 * c1 * β0)) * X ^ 3 +
        C (-2 * (β2 + 2 * c1 * β1 + 3 * c2 * β0)) * X ^ 4 +
        C (-2 * (2 * c1 * β2 + 3 * c2 * β1)) * X ^ 5 +
        C (-2 * (3 * c2 * β2)) * X ^ 6 := by
    simp only [map_mul, map_add, map_neg, map_ofNat]
    ring
  rw [hexp]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
    simp only [coeff_add, coeff_C_mul, coeff_X_pow] <;> norm_num

/-- Exact coefficient extraction through degree `4` of the composed RHS
`B'(P(u))` in `ℝ[X]`. -/
theorem scheme_rhs_coeffs (c1 c2 β0' β1' β2' : ℝ) :
    let rhs := (betaTruncPoly β0' β1' β2').comp (couplingMapPoly c1 c2)
    rhs.coeff 0 = 0 ∧
      rhs.coeff 1 = 0 ∧
      rhs.coeff 2 = -2 * β0' ∧
      rhs.coeff 3 = -2 * (β1' + 2 * c1 * β0') ∧
      rhs.coeff 4 = -2 * (β2' + 3 * c1 * β1' + (c1 ^ 2 + 2 * c2) * β0') := by
  dsimp only
  unfold betaTruncPoly couplingMapPoly
  have hcomp :
      (C (-2 : ℝ) * (C β0' * X ^ 2 + C β1' * X ^ 3 + C β2' * X ^ 4)).comp
          (X + C c1 * X ^ 2 + C c2 * X ^ 3) =
        C (-2 : ℝ) *
          (C β0' * (X + C c1 * X ^ 2 + C c2 * X ^ 3) ^ 2 +
           C β1' * (X + C c1 * X ^ 2 + C c2 * X ^ 3) ^ 3 +
           C β2' * (X + C c1 * X ^ 2 + C c2 * X ^ 3) ^ 4) := by
    simp [Polynomial.mul_comp, Polynomial.add_comp, Polynomial.pow_comp,
      Polynomial.C_comp, Polynomial.X_comp]
  rw [hcomp]
  have hpoly :
      C (-2 : ℝ) *
          (C β0' * (X + C c1 * X ^ 2 + C c2 * X ^ 3) ^ 2 +
           C β1' * (X + C c1 * X ^ 2 + C c2 * X ^ 3) ^ 3 +
           C β2' * (X + C c1 * X ^ 2 + C c2 * X ^ 3) ^ 4) =
        C (-2 * β0') * X ^ 2 +
        C (-2 * (β1' + 2 * c1 * β0')) * X ^ 3 +
        C (-2 * (β2' + 3 * c1 * β1' + (c1 ^ 2 + 2 * c2) * β0')) * X ^ 4 +
        X ^ 5 *
          (C (-2 * (2 * c1 * c2 * β0' + 3 * c1 ^ 2 * β1' + 3 * c2 * β1' + 4 * c1 * β2')) +
           C (-2 * (c2 ^ 2 * β0' + c1 ^ 3 * β1' + 6 * c1 * c2 * β1' +
             6 * c1 ^ 2 * β2' + 4 * c2 * β2')) * X +
           C (-2 * (3 * c1 ^ 2 * c2 * β1' + 3 * c2 ^ 2 * β1' +
             4 * c1 ^ 3 * β2' + 12 * c1 * c2 * β2')) * X ^ 2 +
           C (-2 * (3 * c1 * c2 ^ 2 * β1' + c1 ^ 4 * β2' +
             12 * c1 ^ 2 * c2 * β2' + 6 * c2 ^ 2 * β2')) * X ^ 3 +
           C (-2 * (c2 ^ 3 * β1' + 4 * c1 ^ 3 * c2 * β2' + 12 * c1 * c2 ^ 2 * β2')) * X ^ 4 +
           C (-2 * (6 * c1 ^ 2 * c2 ^ 2 * β2' + 4 * c2 ^ 3 * β2')) * X ^ 5 +
           C (-2 * (4 * c1 * c2 ^ 3 * β2')) * X ^ 6 +
           C (-2 * (c2 ^ 4 * β2')) * X ^ 7) := by
    simp only [map_mul, map_add, map_neg, map_pow, map_ofNat]
    ring
  rw [hpoly]
  have h5 : ∀ k : ℕ, k < 5 → ∀ Q : Polynomial ℝ, (X ^ 5 * Q).coeff k = 0 := by
    intro k hk Q
    rw [Polynomial.coeff_X_pow_mul']
    simp [show ¬ (5 ≤ k) by omega]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
    simp only [coeff_add, coeff_C_mul, coeff_X_pow, h5 0 (by omega), h5 1 (by omega),
      h5 2 (by omega), h5 3 (by omega), h5 4 (by omega)] <;> norm_num

/-- **Exact 2-Loop Scheme Invariance & 3-Loop Scheme Transformation Theorem (`Polynomial ℝ`)**:
for ALL `(c₁, c₂, β₀, β₁, β₂, β₀', β₁', β₂') : ℝ⁸`, the truncated chain-rule equation
`P'(u) B(u) ≡ B'(P(u)) [mod u⁵]` holds IF AND ONLY IF:
1. `β₀' = β₀` (**1-loop scheme invariance**),
2. `β₁' = β₁` (**2-loop scheme invariance**),
3. `β₂' = β₂ - c₁ β₁ + (c₂ - c₁²) β₀` (**3-loop scheme dependence**)! -/
theorem two_loop_scheme_invariance_iff (c1 c2 β0 β1 β2 β0' β1' β2' : ℝ) :
    (∀ k < 5,
      (Polynomial.derivative (couplingMapPoly c1 c2) * betaTruncPoly β0 β1 β2).coeff k =
      ((betaTruncPoly β0' β1' β2').comp (couplingMapPoly c1 c2)).coeff k) ↔
    (β0' = β0 ∧ β1' = β1 ∧ β2' = β2 - c1 * β1 + (c2 - c1 ^ 2) * β0) := by
  rcases scheme_lhs_coeffs c1 c2 β0 β1 β2 with ⟨hl0, hl1, hl2, hl3, hl4⟩
  rcases scheme_rhs_coeffs c1 c2 β0' β1' β2' with ⟨hr0, hr1, hr2, hr3, hr4⟩
  constructor
  · intro h
    have h2 := h 2 (by omega)
    have h3 := h 3 (by omega)
    have h4 := h 4 (by omega)
    rw [hl2, hr2] at h2
    rw [hl3, hr3] at h3
    rw [hl4, hr4] at h4
    have hβ0 : β0' = β0 := by linarith
    have hβ1 : β1' = β1 := by rw [hβ0] at h3; linarith
    have hβ2 : β2' = β2 - c1 * β1 + (c2 - c1 ^ 2) * β0 := by
      rw [hβ0, hβ1] at h4; linarith
    exact ⟨hβ0, hβ1, hβ2⟩
  · rintro ⟨rfl, rfl, rfl⟩ k hk
    interval_cases k
    · rw [hl0, hr0]
    · rw [hl1, hr1]
    · rw [hl2, hr2]
    · rw [hl3, hr3]
    · rw [hl4, hr4]; ring

/-- Direct universal statement of **1- and 2-loop scheme invariance**:
for EVERY `(c₁, c₂) : ℝ²`, the unique transformed coefficients matching `P'(u) B(u) ≡ B'(P(u))
[mod u⁵]` preserve `β₀' = β₀` and `β₁' = β₁` identically! -/
theorem b0_b1_universal_scheme_invariant (c1 c2 β0 β1 β2 β0' β1' β2' : ℝ)
    (hmatch : ∀ k < 5,
      (Polynomial.derivative (couplingMapPoly c1 c2) * betaTruncPoly β0 β1 β2).coeff k =
      ((betaTruncPoly β0' β1' β2').comp (couplingMapPoly c1 c2)).coeff k) :
    β0' = β0 ∧ β1' = β1 := by
  have h := (two_loop_scheme_invariance_iff c1 c2 β0 β1 β2 β0' β1' β2').mp hmatch
  exact ⟨h.1, h.2.1⟩

/-- Direct universal scheme invariance of the 2-loop asymptotic-scaling exponent `β₁ / (2 β₀²)`
and the 2-loop Banks–Zaks fixed-point coupling `-β₀ / β₁`! -/
theorem two_loop_exponent_and_bz_ratio_scheme_invariant (c1 c2 β0 β1 β2 : ℝ) :
    let (β0', β1', _) := schemeTransform c1 c2 β0 β1 β2
    β1' / (2 * β0' ^ 2) = β1 / (2 * β0 ^ 2) ∧ -(β0' / β1') = -(β0 / β1) := by
  dsimp [schemeTransform]
  exact ⟨rfl, rfl⟩

/-- **Explicit 3-Loop Scheme-Dependence Witness**:
whenever `β₀ ≠ 0 ∨ β₁ ≠ 0`, there exists an explicit nonzero 1-loop scheme shift `c₁ ≠ 0`
(specifically `c₁ = 1` or `c₁ = 2`, with `c₂ = 0`) that strictly shifts `β₂' ≠ β₂`! -/
theorem b2_scheme_dependent_witness {β0 β1 β2 : ℝ} (hne : β0 ≠ 0 ∨ β1 ≠ 0) :
    ∃ c1 : ℝ, c1 ≠ 0 ∧ (schemeTransform c1 0 β0 β1 β2).2.2 ≠ β2 := by
  by_cases h1 : (schemeTransform 1 0 β0 β1 β2).2.2 ≠ β2
  · exact ⟨1, one_ne_zero, h1⟩
  · refine ⟨2, by norm_num, ?_⟩
    push Not at h1
    dsimp [schemeTransform] at h1 ⊢
    intro h2
    have heq1 : β1 + β0 = 0 := by linarith
    have heq2 : 2 * β1 + 4 * β0 = 0 := by linarith
    have h0 : β0 = 0 := by linarith
    have h1' : β1 = 0 := by linarith
    rcases hne with hb0 | hb1
    · exact hb0 h0
    · exact hb1 h1'

/-- Explicit pure Yang–Mills 3-loop scheme-dependence witness: for ANY `N_c > 0`, setting
`c₁ = 1, c₂ = 0` strictly decreases `β₂' < β₂`! -/
theorem b2_scheme_dependent_pureYM {Nc : ℝ} (hNc : 0 < Nc) (β2 : ℝ) :
    (schemeTransform 1 0 (beta0Phys (b0Fund Nc 0)) (beta1Phys (b1Fund Nc 0)) β2).2.2 < β2 := by
  dsimp [schemeTransform]
  have hb0 : 0 < beta0Phys (b0Fund Nc 0) := by
    rw [(betaPhys_sign_iff (b0Fund Nc 0) 0).1, b0Fund_eq_closed_form]
    linarith
  have hb1 : 0 < beta1Phys (b1Fund Nc 0) := by
    rw [(betaPhys_sign_iff 0 (b1Fund Nc 0)).2.1, b1Fund_eq_closed_form hNc.ne']
    have hsq : 0 < Nc ^ 2 := sq_pos_of_pos hNc
    linarith
  linarith

/-- **'t Hooft Scheme Existence Theorem**:
for EVERY theory with `β₀ ≠ 0` and arbitrary `(β₁, β₂)`, there exists a coupling redefinition
`(c₁, c₂) = (0, -β₂ / β₀)` that eliminates the 3-loop beta coefficient identically (`β₂' = 0`),
proving `β₂` carries zero scheme-invariant physical content on its own! -/
theorem thooft_scheme_exists {β0 : ℝ} (hβ0 : β0 ≠ 0) (β1 β2 : ℝ) :
    ∃ c1 c2 : ℝ, (schemeTransform c1 c2 β0 β1 β2) = (β0, β1, 0) := by
  refine ⟨0, -(β2 / β0), ?_⟩
  unfold schemeTransform
  congr 1; congr 1
  field_simp [hβ0]
  ring

/-- Associativity of truncated scheme-change composition `(c₁, c₂) ∘ (d₁, d₂)`. -/
theorem schemeComp_assoc (c1 c2 d1 d2 e1 e2 : ℝ) :
    let (cd1, cd2) := schemeComp c1 c2 d1 d2
    let (de1, de2) := schemeComp d1 d2 e1 e2
    schemeComp cd1 cd2 e1 e2 = schemeComp c1 c2 de1 de2 := by
  dsimp [schemeComp]
  ext <;> ring

/-- Exact left and right inverse laws for `schemeInv c1 c2 = (-c₁, 2 c₁² - c₂)`. -/
theorem schemeComp_inv (c1 c2 : ℝ) :
    let (i1, i2) := schemeInv c1 c2
    schemeComp c1 c2 i1 i2 = (0, 0) ∧ schemeComp i1 i2 c1 c2 = (0, 0) := by
  dsimp [schemeComp, schemeInv]
  exact ⟨by ext <;> ring, by ext <;> ring⟩

/-- **Exact Group-Action Law of Scheme Transformations**:
composing two scheme changes `(c₁, c₂)` and `(d₁, d₂)` acts on `(β₀, β₁, β₂)` identically to the
composed redefinition `schemeComp c1 c2 d1 d2`! -/
theorem schemeTransform_group_action (c1 c2 d1 d2 β0 β1 β2 : ℝ) :
    let (β0', β1', β2') := schemeTransform c1 c2 β0 β1 β2
    let (e1, e2) := schemeComp c1 c2 d1 d2
    schemeTransform d1 d2 β0' β1' β2' = schemeTransform e1 e2 β0 β1 β2 := by
  dsimp [schemeTransform, schemeComp]
  congr 1; congr 1
  ring

/-- Exact reversibility: applying `schemeInv c1 c2` after `schemeTransform c1 c2` recovers
`(β₀, β₁, β₂)` identically! -/
theorem schemeTransform_inv_cancel (c1 c2 β0 β1 β2 : ℝ) :
    let (β0', β1', β2') := schemeTransform c1 c2 β0 β1 β2
    let (i1, i2) := schemeInv c1 c2
    schemeTransform i1 i2 β0' β1' β2' = (β0, β1, β2) := by
  dsimp [schemeTransform, schemeInv]
  congr 1; congr 1
  ring

/-- Exact polynomial composition identity modulo `u⁴`:
`(couplingMapPoly d1 d2).comp (couplingMapPoly c1 c2)` has coefficients `0, 1, c₁ + d₁, c₂ + d₂ + 2 c₁ d₁`! -/
theorem couplingMapPoly_comp_coeffs (c1 c2 d1 d2 : ℝ) :
    let comp := (couplingMapPoly d1 d2).comp (couplingMapPoly c1 c2)
    comp.coeff 0 = 0 ∧
      comp.coeff 1 = 1 ∧
      comp.coeff 2 = (schemeComp c1 c2 d1 d2).1 ∧
      comp.coeff 3 = (schemeComp c1 c2 d1 d2).2 := by
  dsimp only [schemeComp]
  unfold couplingMapPoly
  have hcomp :
      (X + C d1 * X ^ 2 + C d2 * X ^ 3).comp (X + C c1 * X ^ 2 + C c2 * X ^ 3) =
        (X + C c1 * X ^ 2 + C c2 * X ^ 3) +
        C d1 * (X + C c1 * X ^ 2 + C c2 * X ^ 3) ^ 2 +
        C d2 * (X + C c1 * X ^ 2 + C c2 * X ^ 3) ^ 3 := by
    simp [Polynomial.add_comp, Polynomial.mul_comp, Polynomial.pow_comp,
      Polynomial.C_comp, Polynomial.X_comp]
  rw [hcomp]
  have hpoly :
      (X + C c1 * X ^ 2 + C c2 * X ^ 3) +
        C d1 * (X + C c1 * X ^ 2 + C c2 * X ^ 3) ^ 2 +
        C d2 * (X + C c1 * X ^ 2 + C c2 * X ^ 3) ^ 3 =
        X + C (c1 + d1) * X ^ 2 + C (c2 + d2 + 2 * c1 * d1) * X ^ 3 +
        X ^ 4 *
          (C (c1 ^ 2 * d1 + 2 * c2 * d1 + 3 * c1 * d2) +
           C (2 * c1 * c2 * d1 + 3 * c1 ^ 2 * d2 + 3 * c2 * d2) * X +
           C (c2 ^ 2 * d1 + c1 ^ 3 * d2 + 6 * c1 * c2 * d2) * X ^ 2 +
           C (3 * c1 ^ 2 * c2 * d2 + 3 * c2 ^ 2 * d2) * X ^ 3 +
           C (3 * c1 * c2 ^ 2 * d2) * X ^ 4 +
           C (c2 ^ 3 * d2) * X ^ 5) := by
    simp only [map_mul, map_add, map_pow, map_ofNat]
    ring
  rw [hpoly]
  have h4 : ∀ k : ℕ, k < 4 → ∀ Q : Polynomial ℝ, (X ^ 4 * Q).coeff k = 0 := by
    intro k hk Q
    rw [Polynomial.coeff_X_pow_mul']
    simp [show ¬ (4 ≤ k) by omega]
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp only [coeff_add, coeff_C_mul, coeff_X_pow, coeff_X, h4 0 (by omega), h4 1 (by omega),
      h4 2 (by omega), h4 3 (by omega)] <;> norm_num

/-- **Celmaster–Gonsalves Exact Finite-Coupling `Λ`-Ratio Shift Identity**:
under a 1-loop scheme shift `u' = u + c₁ u²` (`u > 0, 1 + c₁ u > 0`), the 1-loop exponential
factor shifts by exact `exp(c₁ / (2 β₀ (1 + c₁ u)))` (approaching the exact universal ratio
`Λ' / Λ = exp(c₁ / (2 β₀))` as `u → 0⁺`)! -/
theorem celmaster_gonsalves_lambda_shift {β0 u : ℝ} (c1 : ℝ)
    (hβ0 : β0 ≠ 0) (hu : u ≠ 0) (h1 : 1 + c1 * u ≠ 0) :
    Real.exp (-(1 / (2 * β0 * (u + c1 * u ^ 2)))) / Real.exp (-(1 / (2 * β0 * u))) =
      Real.exp (c1 / (2 * β0 * (1 + c1 * u))) := by
  rw [← Real.exp_sub]
  congr 1
  have hu' : u + c1 * u ^ 2 = u * (1 + c1 * u) := by ring
  rw [hu']
  have h1' : 2 * β0 * (u * (1 + c1 * u)) ≠ 0 :=
    mul_ne_zero (mul_ne_zero (by norm_num) hβ0) (mul_ne_zero hu h1)
  have h2' : 2 * β0 * u ≠ 0 := mul_ne_zero (mul_ne_zero (by norm_num) hβ0) hu
  have h3' : 2 * β0 * (1 + c1 * u) ≠ 0 := mul_ne_zero (mul_ne_zero (by norm_num) hβ0) h1
  rw [neg_sub_neg, div_sub_div _ _ h2' h1', div_eq_div_iff (mul_ne_zero h2' h1') h3']
  ring

end TwoLoopSchemeInvariance

/-! ### 1C. Exact 1-Loop & 2-Loop Asymptotic-Scaling RG Invariance & Critical-Coupling Monotonicity -/

section AsymptoticScalingRG

/-- 1-loop asymptotic-scaling RG invariant scale:
`Λ_{1-loop}(μ, g²) = μ * exp(-1 / (2 β₀ g²))`. -/
noncomputable def lambda1Loop (β0 μ gsq : ℝ) : ℝ :=
  μ * Real.exp (-(1 / (2 * β0 * gsq)))

/-- Standard 2-loop asymptotic-scaling RG invariant scale (`arXiv:hep-lat/9207017`):
`Λ_{2-loop}(μ, g²) = μ * (β₀ g²)^(-β₁ / (2 β₀²)) * exp(-1 / (2 β₀ g²))`. -/
noncomputable def lambda2Loop (β0 β1 μ gsq : ℝ) : ℝ :=
  μ * (β0 * gsq) ^ (-(β1 / (2 * β0 ^ 2))) * Real.exp (-(1 / (2 * β0 * gsq)))

/-- Exact integrated 2-loop RG invariant scale solving `μ d(g²)/dμ = -2 β₀ g⁴ - 2 β₁ g⁶`:
`Λ_{exact}(μ, g²) = μ * (β₀ g² / (1 + (β₁ / β₀) g²))^(-β₁ / (2 β₀²)) * exp(-1 / (2 β₀ g²))`. -/
noncomputable def lambda2LoopExact (β0 β1 μ gsq : ℝ) : ℝ :=
  μ * ((β0 * gsq) / (1 + (β1 / β0) * gsq)) ^ (-(β1 / (2 * β0 ^ 2))) *
    Real.exp (-(1 / (2 * β0 * gsq)))

/-- Log form of the 1-loop scale `ln Λ_{1-loop}(μ, g²)`. -/
noncomputable def logLambda1Loop (β0 μ gsq : ℝ) : ℝ :=
  Real.log μ - 1 / (2 * β0 * gsq)

/-- Log form of the 2-loop asymptotic-scaling scale `ln Λ_{2-loop}(μ, g²)`. -/
noncomputable def logLambda2Loop (β0 β1 μ gsq : ℝ) : ℝ :=
  Real.log μ - (β1 / (2 * β0 ^ 2)) * Real.log (β0 * gsq) - 1 / (2 * β0 * gsq)

/-- Dimensionless 2-loop scaling function `f(u) = 1 / (2 β₀ u) + (β₁ / (2 β₀²)) ln(β₀ u)`,
so that `ln Λ_{2-loop}(μ, u) = ln μ - f(u)`. -/
noncomputable def scalingFn2Loop (β0 β1 u : ℝ) : ℝ :=
  1 / (2 * β0 * u) + (β1 / (2 * β0 ^ 2)) * Real.log (β0 * u)

/-- Lattice inverse gauge coupling `β_c(T) = 2 N_c / g²(T)`. -/
noncomputable def betaCrit (Nc gsq : ℝ) : ℝ :=
  2 * Nc / gsq

/-- Strict positivity of `lambda1Loop` for all `μ > 0`. -/
theorem lambda1Loop_pos (β0 : ℝ) {μ : ℝ} (hμ : 0 < μ) (gsq : ℝ) :
    0 < lambda1Loop β0 μ gsq :=
  mul_pos hμ (Real.exp_pos _)

/-- Strict positivity of `lambda2Loop` for all `μ > 0, β₀ > 0, g² > 0`. -/
theorem lambda2Loop_pos {β0 : ℝ} (β1 : ℝ) {μ gsq : ℝ}
    (hμ : 0 < μ) (hβ0 : 0 < β0) (hg : 0 < gsq) :
    0 < lambda2Loop β0 β1 μ gsq := by
  unfold lambda2Loop
  exact mul_pos (mul_pos hμ (Real.rpow_pos_of_pos (mul_pos hβ0 hg) _)) (Real.exp_pos _)

/-- Strict positivity of `lambda2LoopExact` whenever `μ, β₀, g² > 0` and `1 + (β₁ / β₀) g² > 0`. -/
theorem lambda2LoopExact_pos {β0 β1 μ gsq : ℝ}
    (hμ : 0 < μ) (hβ0 : 0 < β0) (hg : 0 < gsq) (hden : 0 < 1 + (β1 / β0) * gsq) :
    0 < lambda2LoopExact β0 β1 μ gsq := by
  unfold lambda2LoopExact
  exact mul_pos (mul_pos hμ (Real.rpow_pos_of_pos (div_pos (mul_pos hβ0 hg) hden) _))
    (Real.exp_pos _)

/-- Exact logarithm of `lambda1Loop`. -/
theorem log_lambda1Loop (β0 : ℝ) {μ : ℝ} (hμ : 0 < μ) (gsq : ℝ) :
    Real.log (lambda1Loop β0 μ gsq) = logLambda1Loop β0 μ gsq := by
  unfold lambda1Loop logLambda1Loop
  rw [Real.log_mul hμ.ne' (Real.exp_pos _).ne', Real.log_exp]
  ring

/-- Exact logarithm of `lambda2Loop`. -/
theorem log_lambda2Loop {β0 : ℝ} (β1 : ℝ) {μ gsq : ℝ}
    (hμ : 0 < μ) (hβ0 : 0 < β0) (hg : 0 < gsq) :
    Real.log (lambda2Loop β0 β1 μ gsq) = logLambda2Loop β0 β1 μ gsq := by
  unfold lambda2Loop logLambda2Loop
  have hbg : 0 < β0 * gsq := mul_pos hβ0 hg
  have hrp : 0 < (β0 * gsq) ^ (-(β1 / (2 * β0 ^ 2))) := Real.rpow_pos_of_pos hbg _
  rw [Real.log_mul (mul_pos hμ hrp).ne' (Real.exp_pos _).ne',
    Real.log_mul hμ.ne' hrp.ne', Real.log_rpow hbg, Real.log_exp]
  ring

/-- Exact reduction: `lambda2Loop` collapses to `lambda1Loop` when `β₁ = 0`. -/
theorem lambda2Loop_eq_lambda1Loop_when_beta1_zero (β0 μ gsq : ℝ) :
    lambda2Loop β0 0 μ gsq = lambda1Loop β0 μ gsq := by
  unfold lambda2Loop lambda1Loop
  simp

/-- Exact 2-loop-to-1-loop multiplicative correction factor:
`Λ_{2-loop} / Λ_{1-loop} = (β₀ g²)^(-β₁ / (2 β₀²))`. -/
theorem lambda2Loop_div_lambda1Loop (β0 β1 : ℝ) {μ : ℝ} (hμ : 0 < μ) (gsq : ℝ) :
    lambda2Loop β0 β1 μ gsq / lambda1Loop β0 μ gsq = (β0 * gsq) ^ (-(β1 / (2 * β0 ^ 2))) := by
  unfold lambda2Loop lambda1Loop
  have he : Real.exp (-(1 / (2 * β0 * gsq))) ≠ 0 := (Real.exp_pos _).ne'
  field_simp [hμ.ne', he]

/-- Exact 1-loop scale-ratio identity:
`Λ_{1-loop}(T₁, g₁²) = Λ_{1-loop}(T₂, g₂²) ↔ ln(T₂ / T₁) = (1 / (2 β₀)) (1 / g₂² - 1 / g₁²)`. -/
theorem lambda1Loop_scale_ratio_log_iff {β0 T1 T2 g1sq g2sq : ℝ}
    (hβ0 : β0 ≠ 0) (hT1 : 0 < T1) (hT2 : 0 < T2) (hg1 : g1sq ≠ 0) (hg2 : g2sq ≠ 0) :
    lambda1Loop β0 T1 g1sq = lambda1Loop β0 T2 g2sq ↔
      Real.log (T2 / T1) = (1 / (2 * β0)) * (1 / g2sq - 1 / g1sq) := by
  have hlog : lambda1Loop β0 T1 g1sq = lambda1Loop β0 T2 g2sq ↔
      Real.log (lambda1Loop β0 T1 g1sq) = Real.log (lambda1Loop β0 T2 g2sq) :=
    ⟨fun h => congrArg Real.log h,
     fun h => Real.log_injOn_pos (lambda1Loop_pos β0 hT1 g1sq) (lambda1Loop_pos β0 hT2 g2sq) h⟩
  rw [hlog, log_lambda1Loop β0 hT1 g1sq, log_lambda1Loop β0 hT2 g2sq, Real.log_div hT2.ne' hT1.ne']
  unfold logLambda1Loop
  have halg : 1 / (2 * β0 * g2sq) - 1 / (2 * β0 * g1sq) =
      (1 / (2 * β0)) * (1 / g2sq - 1 / g1sq) := by
    field_simp [hβ0, hg1, hg2]
  rw [← halg]
  constructor <;> intro h <;> linarith

/-- **Exact 2-Loop Asymptotic-Scaling Log-Ratio Theorem**:
for `β₀ > 0`, `T₁, T₂ > 0`, `g₁², g₂² > 0`,
`Λ_{2-loop}(T₁, g₁²) = Λ_{2-loop}(T₂, g₂²)` IF AND ONLY IF
`ln(T₂ / T₁) = (1 / (2 β₀)) (1 / g₂² - 1 / g₁²) + (β₁ / (2 β₀²)) ln(g₂² / g₁²)`! -/
theorem lambda2Loop_scale_ratio_log_iff {β0 : ℝ} (β1 : ℝ) {T1 T2 g1sq g2sq : ℝ}
    (hβ0 : 0 < β0) (hT1 : 0 < T1) (hT2 : 0 < T2) (hg1 : 0 < g1sq) (hg2 : 0 < g2sq) :
    lambda2Loop β0 β1 T1 g1sq = lambda2Loop β0 β1 T2 g2sq ↔
      Real.log (T2 / T1) =
        (1 / (2 * β0)) * (1 / g2sq - 1 / g1sq) +
          (β1 / (2 * β0 ^ 2)) * Real.log (g2sq / g1sq) := by
  have hlog : lambda2Loop β0 β1 T1 g1sq = lambda2Loop β0 β1 T2 g2sq ↔
      Real.log (lambda2Loop β0 β1 T1 g1sq) = Real.log (lambda2Loop β0 β1 T2 g2sq) :=
    ⟨fun h => congrArg Real.log h,
     fun h => Real.log_injOn_pos (lambda2Loop_pos β1 hT1 hβ0 hg1)
       (lambda2Loop_pos β1 hT2 hβ0 hg2) h⟩
  rw [hlog, log_lambda2Loop β1 hT1 hβ0 hg1, log_lambda2Loop β1 hT2 hβ0 hg2,
    Real.log_div hT2.ne' hT1.ne', Real.log_div hg2.ne' hg1.ne']
  unfold logLambda2Loop
  rw [Real.log_mul hβ0.ne' hg1.ne', Real.log_mul hβ0.ne' hg2.ne']
  have halg1 : 1 / (2 * β0 * g2sq) - 1 / (2 * β0 * g1sq) =
      (1 / (2 * β0)) * (1 / g2sq - 1 / g1sq) := by
    field_simp [hβ0.ne', hg1.ne', hg2.ne']
  have halg2 : (β1 / (2 * β0 ^ 2)) * (Real.log β0 + Real.log g2sq) -
      (β1 / (2 * β0 ^ 2)) * (Real.log β0 + Real.log g1sq) =
      (β1 / (2 * β0 ^ 2)) * (Real.log g2sq - Real.log g1sq) := by ring
  constructor <;> intro h <;> linarith

/-- **Exact 1-Loop RG Invariance** along the 1-loop flow `u'(t) = -2 β₀ u²`:
`d/dt (t - 1 / (2 β₀ u(t))) = 0` identically! -/
theorem logLambda1Loop_rg_deriv_1loop {β0 : ℝ} (hβ0 : β0 ≠ 0) (u : ℝ → ℝ) {t : ℝ}
    (hu : u t ≠ 0) (hdu : HasDerivAt u (-2 * β0 * (u t) ^ 2) t) :
    HasDerivAt (fun s => s - 1 / (2 * β0 * u s)) 0 t := by
  have h1 : HasDerivAt (fun s => 2 * β0 * u s) (2 * β0 * (-2 * β0 * (u t) ^ 2)) t :=
    hdu.const_mul (2 * β0)
  have hden : 2 * β0 * u t ≠ 0 := mul_ne_zero (mul_ne_zero (by norm_num) hβ0) hu
  have h2 : HasDerivAt (fun s => (2 * β0 * u s)⁻¹)
      (-(2 * β0 * (-2 * β0 * (u t) ^ 2)) / (2 * β0 * u t) ^ 2) t :=
    h1.inv hden
  have h3 : HasDerivAt (fun s => s - (2 * β0 * u s)⁻¹)
      (1 - -(2 * β0 * (-2 * β0 * (u t) ^ 2)) / (2 * β0 * u t) ^ 2) t :=
    (hasDerivAt_id t).sub h2
  have hval : 1 - -(2 * β0 * (-2 * β0 * (u t) ^ 2)) / (2 * β0 * u t) ^ 2 = 0 := by
    field_simp [hβ0, hu]; ring
  rw [hval] at h3
  simpa [one_div] using h3

/-- **1-Loop Scale Residual under 2-Loop RG Flow (`O(g²)`)**:
along `u'(t) = -2 β₀ u² - 2 β₁ u³`, `d/dt (ln Λ_{1-loop}) = -(β₁ / β₀) u(t)`! -/
theorem logLambda1Loop_rg_residual_2loop {β0 : ℝ} (β1 : ℝ) (hβ0 : β0 ≠ 0) (u : ℝ → ℝ) {t : ℝ}
    (hu : u t ≠ 0) (hdu : HasDerivAt u (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3) t) :
    HasDerivAt (fun s => s - 1 / (2 * β0 * u s)) (-(β1 / β0) * u t) t := by
  have h1 : HasDerivAt (fun s => 2 * β0 * u s)
      (2 * β0 * (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3)) t :=
    hdu.const_mul (2 * β0)
  have hden : 2 * β0 * u t ≠ 0 := mul_ne_zero (mul_ne_zero (by norm_num) hβ0) hu
  have h2 : HasDerivAt (fun s => (2 * β0 * u s)⁻¹)
      (-(2 * β0 * (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3)) / (2 * β0 * u t) ^ 2) t :=
    h1.inv hden
  have h3 := (hasDerivAt_id t).sub h2
  have hval : 1 - -(2 * β0 * (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3)) / (2 * β0 * u t) ^ 2 =
      -(β1 / β0) * u t := by
    field_simp [hβ0, hu]; ring
  rw [hval] at h3
  simpa [one_div] using h3

/-- **2-Loop Asymptotic-Scaling Residual under 2-Loop RG Flow (`O(g⁴)`)**:
along `u'(t) = -2 β₀ u² - 2 β₁ u³`, `d/dt (ln Λ_{2-loop}) = (β₁ / β₀)² u(t)²` — strictly
canceling the `O(g²)` 1-loop residual and leaving only `O(g⁴)`! -/
theorem logLambda2Loop_rg_residual_2loop {β0 : ℝ} (β1 : ℝ) (hβ0 : β0 ≠ 0) (u : ℝ → ℝ) {t : ℝ}
    (hu : u t ≠ 0) (hdu : HasDerivAt u (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3) t) :
    HasDerivAt (fun s => s - (β1 / (2 * β0 ^ 2)) * Real.log (β0 * u s) - 1 / (2 * β0 * u s))
      ((β1 / β0) ^ 2 * (u t) ^ 2) t := by
  have hlog : HasDerivAt (fun s => Real.log (β0 * u s))
      ((β0 * (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3)) / (β0 * u t)) t :=
    (hdu.const_mul β0).log (mul_ne_zero hβ0 hu)
  have hlogc := hlog.const_mul (β1 / (2 * β0 ^ 2))
  have hinv : HasDerivAt (fun s => (2 * β0 * u s)⁻¹)
      (-(2 * β0 * (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3)) / (2 * β0 * u t) ^ 2) t :=
    (hdu.const_mul (2 * β0)).inv (mul_ne_zero (mul_ne_zero (by norm_num) hβ0) hu)
  have hcomb := ((hasDerivAt_id t).sub hlogc).sub hinv
  have hval :
      1 - (β1 / (2 * β0 ^ 2)) *
          ((β0 * (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3)) / (β0 * u t)) -
        -(2 * β0 * (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3)) / (2 * β0 * u t) ^ 2 =
      (β1 / β0) ^ 2 * (u t) ^ 2 := by
    field_simp [hβ0, hu]; ring
  rw [hval] at hcomb
  simpa [one_div] using hcomb

/-- **Exact Differential RG Invariance of the Exact Integrated 2-Loop Scale (`d/dt = 0`)**:
along `u'(t) = -2 β₀ u² - 2 β₁ u³`, `d/dt (ln Λ_{exact}) = 0` IDENTICALLY to all orders! -/
theorem logLambda2LoopExact_rg_deriv_zero {β0 : ℝ} (β1 : ℝ) (hβ0 : β0 ≠ 0) (u : ℝ → ℝ) {t : ℝ}
    (hu : u t ≠ 0) (hden : 1 + (β1 / β0) * u t ≠ 0)
    (hdu : HasDerivAt u (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3) t) :
    HasDerivAt
      (fun s => s - (β1 / (2 * β0 ^ 2)) * Real.log (β0 * u s) +
        (β1 / (2 * β0 ^ 2)) * Real.log (1 + (β1 / β0) * u s) - 1 / (2 * β0 * u s))
      0 t := by
  have h1 := logLambda2Loop_rg_residual_2loop β1 hβ0 u hu hdu
  have hlin : HasDerivAt (fun s => 1 + (β1 / β0) * u s)
      ((β1 / β0) * (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3)) t := by
    simpa only [zero_add] using (hasDerivAt_const t (1 : ℝ)).add (hdu.const_mul (β1 / β0))
  have hlog2 : HasDerivAt (fun s => (β1 / (2 * β0 ^ 2)) * Real.log (1 + (β1 / β0) * u s))
      ((β1 / (2 * β0 ^ 2)) *
        (((β1 / β0) * (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3)) / (1 + (β1 / β0) * u t))) t :=
    (hlin.log hden).const_mul (β1 / (2 * β0 ^ 2))
  have htot := h1.add hlog2
  have hden2 : β0 + β1 * u t ≠ 0 := by
    intro h0
    apply hden
    have : 1 + β1 / β0 * u t = (β0 + β1 * u t) / β0 := by field_simp [hβ0]
    rw [this, h0, zero_div]
  have hval :
      (β1 / β0) ^ 2 * (u t) ^ 2 +
        (β1 / (2 * β0 ^ 2)) *
          (((β1 / β0) * (-2 * β0 * (u t) ^ 2 - 2 * β1 * (u t) ^ 3)) / (1 + (β1 / β0) * u t)) = 0 := by
    have hrew : 1 + β1 / β0 * u t = (β0 + β1 * u t) / β0 := by field_simp [hβ0]
    rw [hrew]
    field_simp [hβ0, hden2]
    ring
  rw [hval] at htot
  convert htot using 1
  ext s
  dsimp only [Pi.add_apply]
  ring

/-- Exact derivative of the 2-loop scaling function `scalingFn2Loop β0 β1 u`:
`f'(u) = -(1 - (β₁ / β₀) u) / (2 β₀ u²)`. -/
theorem scalingFn2Loop_hasDerivAt {β0 : ℝ} (β1 : ℝ) (hβ0 : β0 ≠ 0) {u : ℝ} (hu : u ≠ 0) :
    HasDerivAt (scalingFn2Loop β0 β1) (-(1 - (β1 / β0) * u) / (2 * β0 * u ^ 2)) u := by
  unfold scalingFn2Loop
  have hinv : HasDerivAt (fun x : ℝ => (2 * β0 * x)⁻¹)
      (-(2 * β0) / (2 * β0 * u) ^ 2) u := by
    have hlin : HasDerivAt (fun x : ℝ => 2 * β0 * x) (2 * β0) u := by
      simpa using (hasDerivAt_id u).const_mul (2 * β0)
    exact hlin.inv (mul_ne_zero (mul_ne_zero (by norm_num) hβ0) hu)
  have hlog : HasDerivAt (fun x : ℝ => (β1 / (2 * β0 ^ 2)) * Real.log (β0 * x))
      ((β1 / (2 * β0 ^ 2)) * (β0 / (β0 * u))) u := by
    have hlin : HasDerivAt (fun x : ℝ => β0 * x) β0 u := by
      simpa using (hasDerivAt_id u).const_mul β0
    exact (hlin.log (mul_ne_zero hβ0 hu)).const_mul (β1 / (2 * β0 ^ 2))
  have hsum := hinv.add hlog
  have hval : -(2 * β0) / (2 * β0 * u) ^ 2 + (β1 / (2 * β0 ^ 2)) * (β0 / (β0 * u)) =
      -(1 - (β1 / β0) * u) / (2 * β0 * u ^ 2) := by
    field_simp [hβ0, hu]; ring
  rw [hval] at hsum
  simpa [one_div] using hsum

/-- Strict antitonicity of `scalingFn2Loop` on the weak-coupling asymptotic-scaling branch
`{u > 0 | β₁ u < β₀}`: smaller `g²` strictly increases `f(g²)`! -/
theorem scalingFn2Loop_strictAnti_weak {β0 β1 u1 u2 : ℝ}
    (hβ0 : 0 < β0) (hu1 : 0 < u1) (hlt : u1 < u2)
    (hweak : β1 * u2 < β0) :
    scalingFn2Loop β0 β1 u2 < scalingFn2Loop β0 β1 u1 := by
  have hneg : ∀ x ∈ Set.Icc u1 u2, -(1 - (β1 / β0) * x) / (2 * β0 * x ^ 2) < 0 := by
    intro x hx
    have hxpos : 0 < x := lt_of_lt_of_le hu1 hx.1
    have hbx : β1 * x < β0 := by
      by_cases hb1 : 0 ≤ β1
      · nlinarith [hx.2]
      · have : β1 * x ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (le_of_not_ge hb1) hxpos.le
        linarith
    have hnum : 0 < 1 - (β1 / β0) * x := by
      have : (β1 / β0) * x < 1 := by
        rw [div_mul_eq_mul_div, div_lt_one hβ0]
        exact hbx
      linarith
    have hden : 0 < 2 * β0 * x ^ 2 := by positivity
    exact div_neg_of_neg_of_pos (by linarith) hden
  have hcont : ContinuousOn (scalingFn2Loop β0 β1) (Set.Icc u1 u2) := fun x hx =>
    (scalingFn2Loop_hasDerivAt β1 hβ0.ne' (lt_of_lt_of_le hu1 hx.1).ne').continuousAt.continuousWithinAt
  have hderiv : ∀ x ∈ interior (Set.Icc u1 u2),
      deriv (scalingFn2Loop β0 β1) x < 0 := by
    intro x hx
    have hx' : x ∈ Set.Icc u1 u2 := interior_subset hx
    rw [(scalingFn2Loop_hasDerivAt β1 hβ0.ne' (lt_of_lt_of_le hu1 hx'.1).ne').deriv]
    exact hneg x hx'
  exact strictAntiOn_of_deriv_neg (convex_Icc u1 u2) hcont hderiv
    (Set.left_mem_Icc.mpr hlt.le) (Set.right_mem_Icc.mpr hlt.le) hlt

/-- Exact 1-loop critical-coupling shift:
`β_c(T₂) - β_c(T₁) = 4 N_c β₀ ln(T₂ / T₁)`. -/
theorem lambda1Loop_betaCrit_shift {Nc β0 T1 T2 g1sq g2sq : ℝ}
    (hβ0 : β0 ≠ 0) (hT1 : 0 < T1) (hT2 : 0 < T2) (hg1 : g1sq ≠ 0) (hg2 : g2sq ≠ 0)
    (heq : lambda1Loop β0 T1 g1sq = lambda1Loop β0 T2 g2sq) :
    betaCrit Nc g2sq - betaCrit Nc g1sq = 4 * Nc * β0 * Real.log (T2 / T1) := by
  have hlog := (lambda1Loop_scale_ratio_log_iff hβ0 hT1 hT2 hg1 hg2).mp heq
  unfold betaCrit
  rw [hlog]
  field_simp [hβ0, hg1, hg2]
  ring

/-- **1-Loop Critical-Coupling Monotonicity**:
for `N_c > 0, β₀ > 0` (asymptotic freedom) and `0 < T₁ < T₂`, constant `Λ_{1-loop}` implies
`g₂² < g₁²` AND `β_c(T₁) < β_c(T₂)`! -/
theorem lambda1Loop_betaCrit_strictMono_T {Nc β0 T1 T2 g1sq g2sq : ℝ}
    (hNc : 0 < Nc) (hβ0 : 0 < β0) (hT1 : 0 < T1) (hTlt : T1 < T2)
    (hg1 : 0 < g1sq) (hg2 : 0 < g2sq)
    (heq : lambda1Loop β0 T1 g1sq = lambda1Loop β0 T2 g2sq) :
    g2sq < g1sq ∧ betaCrit Nc g1sq < betaCrit Nc g2sq := by
  have hT2 : 0 < T2 := lt_trans hT1 hTlt
  have hshift := lambda1Loop_betaCrit_shift (Nc := Nc) hβ0.ne' hT1 hT2 hg1.ne' hg2.ne' heq
  have hlogpos : 0 < Real.log (T2 / T1) := Real.log_pos ((one_lt_div hT1).mpr hTlt)
  have hβlt : betaCrit Nc g1sq < betaCrit Nc g2sq := by
    have : 0 < 4 * Nc * β0 * Real.log (T2 / T1) := by positivity
    linarith
  refine ⟨?_, hβlt⟩
  unfold betaCrit at hβlt
  have h2Nc : 0 < 2 * Nc := by positivity
  have hinv : 1 / g1sq < 1 / g2sq := by
    have hmul : 2 * Nc * (1 / g1sq) < 2 * Nc * (1 / g2sq) := by
      simpa [div_eq_mul_inv] using hβlt
    exact lt_of_mul_lt_mul_left hmul h2Nc.le
  exact (one_div_lt_one_div hg1 hg2).mp hinv

/-- Exact 1-loop doubling step: doubling temporal extent `T₂ = 2 T₁` increases `β_c` by
exact `4 N_c β₀ ln 2 > 0`. -/
theorem lambda1Loop_doubling_shift {Nc β0 T1 g1sq g2sq : ℝ}
    (hNc : 0 < Nc) (hβ0 : 0 < β0) (hT1 : 0 < T1) (hg1 : 0 < g1sq) (hg2 : 0 < g2sq)
    (heq : lambda1Loop β0 T1 g1sq = lambda1Loop β0 (2 * T1) g2sq) :
    betaCrit Nc g2sq - betaCrit Nc g1sq = 4 * Nc * β0 * Real.log 2 ∧
      0 < 4 * Nc * β0 * Real.log 2 := by
  have hshift := lambda1Loop_betaCrit_shift (Nc := Nc) hβ0.ne' hT1 (by linarith) hg1.ne' hg2.ne' heq
  have hdiv : 2 * T1 / T1 = 2 := by field_simp [hT1.ne']
  rw [hdiv] at hshift
  exact ⟨hshift, mul_pos (by positivity) (Real.log_pos one_lt_two)⟩

/-- **Exact 2-Loop Critical-Coupling Shift Formula**:
`β_c(T₂) - β_c(T₁) = 4 N_c β₀ ln(T₂ / T₁) + (2 N_c β₁ / β₀) ln(β_c(T₂) / β_c(T₁))`! -/
theorem lambda2Loop_betaCrit_shift {Nc β0 : ℝ} (β1 : ℝ) {T1 T2 g1sq g2sq : ℝ}
    (hNc : 0 < Nc) (hβ0 : 0 < β0) (hT1 : 0 < T1) (hT2 : 0 < T2) (hg1 : 0 < g1sq) (hg2 : 0 < g2sq)
    (heq : lambda2Loop β0 β1 T1 g1sq = lambda2Loop β0 β1 T2 g2sq) :
    betaCrit Nc g2sq - betaCrit Nc g1sq =
      4 * Nc * β0 * Real.log (T2 / T1) +
        (2 * Nc * β1 / β0) * Real.log (betaCrit Nc g2sq / betaCrit Nc g1sq) := by
  have hlog := (lambda2Loop_scale_ratio_log_iff β1 hβ0 hT1 hT2 hg1 hg2).mp heq
  have hrat : betaCrit Nc g2sq / betaCrit Nc g1sq = g1sq / g2sq := by
    unfold betaCrit
    field_simp [hNc.ne', hg1.ne', hg2.ne']
  have hlog_inv : Real.log (g2sq / g1sq) = -Real.log (g1sq / g2sq) := by
    rw [Real.log_div hg2.ne' hg1.ne', Real.log_div hg1.ne' hg2.ne']; ring
  rw [hrat]
  unfold betaCrit
  rw [hlog, hlog_inv]
  field_simp [hβ0.ne', hg1.ne', hg2.ne']
  ring

/-- **Exact 2-Loop vs. 1-Loop Shift Contrast (QCD-Like `β₁ > 0` vs. Banks–Zaks `β₁ < 0`)**:
when `β₀ > 0` and `0 < g₂² < g₁²` (`β_c(T₁) < β_c(T₂)`):
- For QCD-like theories (`β₁ > 0`), the 2-loop shift `Δβ_c` is STRICTLY LARGER than the 1-loop
  prediction `4 N_c β₀ ln(T₂ / T₁)`.
- For Banks–Zaks conformal-window theories (`β₁ < 0`), the 2-loop shift `Δβ_c` is STRICTLY SMALLER
  than the 1-loop prediction `4 N_c β₀ ln(T₂ / T₁)`. -/
theorem lambda2Loop_vs_1loop_shift_contrast {Nc β0 β1 T1 T2 g1sq g2sq : ℝ}
    (hNc : 0 < Nc) (hβ0 : 0 < β0) (hT1 : 0 < T1) (hT2 : 0 < T2) (hg2 : 0 < g2sq) (hglt : g2sq < g1sq)
    (heq : lambda2Loop β0 β1 T1 g1sq = lambda2Loop β0 β1 T2 g2sq) :
    (0 < β1 → 4 * Nc * β0 * Real.log (T2 / T1) < betaCrit Nc g2sq - betaCrit Nc g1sq) ∧
      (β1 < 0 → betaCrit Nc g2sq - betaCrit Nc g1sq < 4 * Nc * β0 * Real.log (T2 / T1)) := by
  have hg1 : 0 < g1sq := lt_trans hg2 hglt
  have hshift := lambda2Loop_betaCrit_shift β1 hNc hβ0 hT1 hT2 hg1 hg2 heq
  have hβ1pos : 0 < betaCrit Nc g1sq := div_pos (by positivity) hg1
  have hβlt : betaCrit Nc g1sq < betaCrit Nc g2sq := by
    unfold betaCrit
    exact div_lt_div_of_pos_left (by positivity) hg2 hglt
  have hlogpos : 0 < Real.log (betaCrit Nc g2sq / betaCrit Nc g1sq) :=
    Real.log_pos ((one_lt_div hβ1pos).mpr hβlt)
  constructor
  · intro hβ1
    have hcorr : 0 < (2 * Nc * β1 / β0) * Real.log (betaCrit Nc g2sq / betaCrit Nc g1sq) := by
      positivity
    linarith
  · intro hβ1
    have hfac : 2 * Nc * β1 / β0 < 0 := div_neg_of_neg_of_pos (by nlinarith) hβ0
    have hcorr : (2 * Nc * β1 / β0) * Real.log (betaCrit Nc g2sq / betaCrit Nc g1sq) < 0 :=
      mul_neg_of_neg_of_pos hfac hlogpos
    linarith

/-- **2-Loop Critical-Coupling Monotonicity in `T` on the Weak-Coupling Branch**:
if `0 < T₁ < T₂`, `β₀ > 0`, and `β₁ g₂² < β₀` (automatically satisfied for all `g₂² > 0` when
`β₁ ≤ 0`!), then `Λ_{2-loop}(T₁, g₁²) = Λ_{2-loop}(T₂, g₂²)` forces `g₂² < g₁²` AND
`β_c(T₁) < β_c(T₂)`! -/
theorem lambda2Loop_betaCrit_strictMono_T {Nc β0 β1 T1 T2 g1sq g2sq : ℝ}
    (hNc : 0 < Nc) (hβ0 : 0 < β0) (hT1 : 0 < T1) (hTlt : T1 < T2)
    (hg1 : 0 < g1sq) (hg2 : 0 < g2sq)
    (hw2 : β1 * g2sq < β0)
    (heq : lambda2Loop β0 β1 T1 g1sq = lambda2Loop β0 β1 T2 g2sq) :
    g2sq < g1sq ∧ betaCrit Nc g1sq < betaCrit Nc g2sq := by
  have hT2 : 0 < T2 := lt_trans hT1 hTlt
  have hlog := congrArg Real.log heq
  rw [log_lambda2Loop β1 hT1 hβ0 hg1, log_lambda2Loop β1 hT2 hβ0 hg2] at hlog
  have hfn : scalingFn2Loop β0 β1 g1sq < scalingFn2Loop β0 β1 g2sq := by
    unfold logLambda2Loop at hlog
    unfold scalingFn2Loop
    have hTlog : Real.log T1 < Real.log T2 := Real.log_lt_log hT1 hTlt
    linarith
  have hglt : g2sq < g1sq := by
    by_contra hge
    push Not at hge
    rcases eq_or_lt_of_le hge with rfl | hgt
    · exact lt_irrefl _ hfn
    · have hanti := scalingFn2Loop_strictAnti_weak hβ0 hg1 hgt hw2
      linarith
  refine ⟨hglt, ?_⟩
  unfold betaCrit
  exact div_lt_div_of_pos_left (by positivity) hg2 hglt

end AsymptoticScalingRG

end Pillar1BetaFunctionsAndSchemeInvariance

/-! ## Pillar 2: Exact Banks–Zaks Conformal-Window Bounds & IR Fixed-Point Theory (`Banks & Zaks 1982`, `DeGrand arXiv:1510.05018`) -/

section Pillar2BanksZaksConformalWindow

/-! ### 2A. Exact Conformal-Window Boundaries `nfAF(N_c)`, `nfBZ(N_c)` & Large-`N_c` Veneziano Scaling -/

section BanksZaksBoundaries

/-- Exact 1-loop asymptotic-freedom upper bound on fundamental Dirac flavors in `SU(N_c)`:
`n_f^{AF}(N_c) = 11 N_c / 2`. -/
def nfAF (Nc : ℝ) : ℝ :=
  11 * Nc / 2

/-- Exact 2-loop sign-flip lower bound of the Banks–Zaks conformal window in `SU(N_c)`:
`n_f^{BZ}(N_c) = 34 N_c³ / (13 N_c² - 3)`. -/
def nfBZ (Nc : ℝ) : ℝ :=
  34 * Nc ^ 3 / (13 * Nc ^ 2 - 3)

/-- Width of the 2-loop Banks–Zaks conformal window: `Δn_f(N_c) = n_f^{AF}(N_c) - n_f^{BZ}(N_c)`. -/
def bzWindowWidth (Nc : ℝ) : ℝ :=
  nfAF Nc - nfBZ Nc

/-- Exact benchmark evaluations of `nfAF` and `nfBZ` for `SU(2)`, `SU(3)`, and `SU(4)`. -/
theorem nfAF_nfBZ_benchmarks :
    nfAF 2 = 11 ∧ nfAF 3 = 33 / 2 ∧ nfAF 4 = 22 ∧
      nfBZ 2 = 272 / 49 ∧ nfBZ 3 = 153 / 19 ∧ nfBZ 4 = 2176 / 205 := by
  unfold nfAF nfBZ
  norm_num

/-- Exact integer brackets of `nfBZ(N_c)` for `SU(2)`, `SU(3)`, and `SU(4)`:
`5 < nfBZ(2) < 6`, `8 < nfBZ(3) < 9`, `10 < nfBZ(4) < 11`. -/
theorem nfBZ_integer_brackets :
    (5 < nfBZ 2 ∧ nfBZ 2 < 6) ∧
      (8 < nfBZ 3 ∧ nfBZ 3 < 9) ∧
      (10 < nfBZ 4 ∧ nfBZ 4 < 11) := by
  unfold nfBZ
  norm_num

/-- Exact 1-loop sign characterization: `b₀(N_c, n_f) > 0 ↔ n_f < n_f^{AF}(N_c)`,
`b₀(N_c, n_f) < 0 ↔ n_f^{AF}(N_c) < n_f`, and `b₀(N_c, n_f^{AF}(N_c)) = 0`. -/
theorem b0Fund_sign_iff_nfAF (Nc nf : ℝ) :
    (0 < b0Fund Nc nf ↔ nf < nfAF Nc) ∧
      (b0Fund Nc nf < 0 ↔ nfAF Nc < nf) ∧
      b0Fund Nc (nfAF Nc) = 0 := by
  rw [b0Fund_eq_closed_form, b0Fund_eq_closed_form]
  unfold nfAF
  refine ⟨⟨fun h => by linarith, fun h => by linarith⟩,
          ⟨fun h => by linarith, fun h => by linarith⟩,
          by ring⟩

/-- Positivity of the Banks–Zaks denominator `13 N_c² - 3 > 0` for all `N_c ≥ 1`. -/
theorem bz_denom_pos {Nc : ℝ} (hNc : 1 ≤ Nc) : 0 < 13 * Nc ^ 2 - 3 := by
  nlinarith

/-- Exact 2-loop sign characterization for ALL `N_c ≥ 1`:
`b₁(N_c, n_f) > 0 ↔ n_f < n_f^{BZ}(N_c)`, `b₁(N_c, n_f) < 0 ↔ n_f^{BZ}(N_c) < n_f`,
and `b₁(N_c, n_f^{BZ}(N_c)) = 0`! -/
theorem b1Fund_sign_iff_nfBZ {Nc : ℝ} (hNc : 1 ≤ Nc) (nf : ℝ) :
    (0 < b1Fund Nc nf ↔ nf < nfBZ Nc) ∧
      (b1Fund Nc nf < 0 ↔ nfBZ Nc < nf) ∧
      b1Fund Nc (nfBZ Nc) = 0 := by
  have hNcpos : 0 < Nc := by linarith
  have hden : 0 < 13 * Nc ^ 2 - 3 := bz_denom_pos hNc
  have hfac : 0 < (13 * Nc ^ 2 - 3) / (3 * Nc) := div_pos hden (by positivity)
  have hrew : ∀ x : ℝ, b1Fund Nc x = ((13 * Nc ^ 2 - 3) / (3 * Nc)) * (nfBZ Nc - x) := by
    intro x
    rw [b1Fund_eq_closed_form hNcpos.ne']
    unfold nfBZ
    have h1 : (13 * Nc ^ 2 - 3) / (3 * Nc) * (34 * Nc ^ 3 / (13 * Nc ^ 2 - 3)) =
        (34 / 3 : ℝ) * Nc ^ 2 := by
      have hne : 13 * Nc ^ 2 - 3 ≠ 0 := hden.ne'
      calc
        (13 * Nc ^ 2 - 3) / (3 * Nc) * (34 * Nc ^ 3 / (13 * Nc ^ 2 - 3))
            = (34 * Nc ^ 3) / (3 * Nc) := by
              rw [div_mul_div_comm, mul_comm (13 * Nc ^ 2 - 3) (34 * Nc ^ 3),
                mul_div_mul_right _ _ hne]
        _ = (34 / 3 : ℝ) * Nc ^ 2 := by field_simp [hNcpos.ne']
    rw [mul_sub, h1]
    ring
  refine ⟨?_, ?_, ?_⟩
  · rw [hrew nf, mul_pos_iff_of_pos_left hfac]; constructor <;> intro h <;> linarith
  · rw [hrew nf]
    constructor
    · intro h
      have : nfBZ Nc - nf < 0 := by nlinarith
      linarith
    · intro h
      exact mul_neg_of_pos_of_neg hfac (by linarith)
  · rw [hrew (nfBZ Nc), sub_self, mul_zero]

/-- **Universal Positivity & Ordering `0 < nfBZ(N_c) < nfAF(N_c)` for ALL `N_c ≥ 1` (hence all
`N_c ≥ 2`)**! -/
theorem nfBZ_pos_and_lt_nfAF {Nc : ℝ} (hNc : 1 ≤ Nc) :
    0 < nfBZ Nc ∧ nfBZ Nc < nfAF Nc := by
  have hNcpos : 0 < Nc := by linarith
  have hden : 0 < 13 * Nc ^ 2 - 3 := bz_denom_pos hNc
  refine ⟨div_pos (by positivity) hden, ?_⟩
  unfold nfBZ nfAF
  rw [div_lt_div_iff₀ hden (by norm_num : (0 : ℝ) < 2)]
  nlinarith

/-- Exact closed form and strict positivity of the Banks–Zaks conformal-window width
`bzWindowWidth N_c = N_c (75 N_c² - 33) / (2 (13 N_c² - 3)) > 0` for ALL `N_c ≥ 1`. -/
theorem bzWindowWidth_closed_form_and_pos {Nc : ℝ} (hNc : 1 ≤ Nc) :
    bzWindowWidth Nc = Nc * (75 * Nc ^ 2 - 33) / (2 * (13 * Nc ^ 2 - 3)) ∧
      0 < bzWindowWidth Nc := by
  have hden : 0 < 13 * Nc ^ 2 - 3 := bz_denom_pos hNc
  have hcf : bzWindowWidth Nc = Nc * (75 * Nc ^ 2 - 33) / (2 * (13 * Nc ^ 2 - 3)) := by
    unfold bzWindowWidth nfAF nfBZ
    rw [eq_div_iff (by linarith : 2 * (13 * Nc ^ 2 - 3) ≠ 0)]
    have hmul : 34 * Nc ^ 3 / (13 * Nc ^ 2 - 3) * (2 * (13 * Nc ^ 2 - 3)) = 68 * Nc ^ 3 := by
      rw [show (2 * (13 * Nc ^ 2 - 3) : ℝ) = (13 * Nc ^ 2 - 3) * 2 by ring,
        ← mul_assoc, div_mul_cancel₀ _ hden.ne']
      ring
    rw [sub_mul, hmul]
    ring
  refine ⟨hcf, ?_⟩
  rw [hcf]
  exact div_pos (mul_pos (by linarith) (by nlinarith)) (by linarith)

/-- Exact conformal-window width benchmarks for `SU(2)` and `SU(3)`:
`Δn_f(2) = 267 / 49` and `Δn_f(3) = 321 / 38`. -/
theorem bzWindowWidth_benchmarks :
    bzWindowWidth 2 = 267 / 49 ∧ bzWindowWidth 3 = 321 / 38 := by
  unfold bzWindowWidth nfAF nfBZ
  norm_num

/-- **Exact Large-`N_c` Veneziano Ratios & Finite-`N_c` Error Law**:
- `nfAF(N_c) / N_c = 11 / 2` identically for all `N_c ≠ 0`;
- `nfBZ(N_c) / N_c - 34 / 13 = 102 / (13 (13 N_c² - 3)) > 0`;
- `|nfBZ(N_c) / N_c - 34 / 13| = 102 / (13 (13 N_c² - 3))`! -/
theorem veneziano_ratios_and_exact_error {Nc : ℝ} (hNc : 1 ≤ Nc) :
    nfAF Nc / Nc = 11 / 2 ∧
      nfBZ Nc / Nc - 34 / 13 = 102 / (13 * (13 * Nc ^ 2 - 3)) ∧
      |nfBZ Nc / Nc - 34 / 13| = 102 / (13 * (13 * Nc ^ 2 - 3)) ∧
      34 / 13 < nfBZ Nc / Nc := by
  have hNcpos : 0 < Nc := by linarith
  have hden : 0 < 13 * Nc ^ 2 - 3 := bz_denom_pos hNc
  have hdiff : nfBZ Nc / Nc - 34 / 13 = 102 / (13 * (13 * Nc ^ 2 - 3)) := by
    unfold nfBZ
    have hmul : 34 * Nc ^ 3 / (13 * Nc ^ 2 - 3) / Nc = 34 * Nc ^ 2 / (13 * Nc ^ 2 - 3) := by
      rw [div_div, show 34 * Nc ^ 3 = (34 * Nc ^ 2) * Nc by ring,
        mul_div_mul_right _ _ hNcpos.ne']
    rw [hmul, eq_div_iff (by linarith : 13 * (13 * Nc ^ 2 - 3) ≠ 0), sub_mul]
    have h1 : 34 * Nc ^ 2 / (13 * Nc ^ 2 - 3) * (13 * (13 * Nc ^ 2 - 3)) = 442 * Nc ^ 2 := by
      rw [show (13 * (13 * Nc ^ 2 - 3) : ℝ) = (13 * Nc ^ 2 - 3) * 13 by ring,
        ← mul_assoc, div_mul_cancel₀ _ hden.ne']
      ring
    rw [h1]
    ring
  have herr_pos : 0 < 102 / (13 * (13 * Nc ^ 2 - 3)) := div_pos (by norm_num) (by linarith)
  refine ⟨by unfold nfAF; field_simp [hNcpos.ne'], hdiff, ?_, by linarith⟩
  rw [hdiff, abs_of_pos herr_pos]

/-- Strict monotonic convergence of `nfBZ(N_c) / N_c` downward toward `34 / 13` as `N_c` increases! -/
theorem nfBZ_div_Nc_strictAnti {N1 N2 : ℝ} (h1 : 1 ≤ N1) (hlt : N1 < N2) :
    nfBZ N2 / N2 < nfBZ N1 / N1 := by
  have h2 : 1 ≤ N2 := le_trans h1 hlt.le
  have he1 := (veneziano_ratios_and_exact_error h1).2.1
  have he2 := (veneziano_ratios_and_exact_error h2).2.1
  have hd1 : 0 < 13 * (13 * N1 ^ 2 - 3) := by nlinarith
  have hdlt : 13 * (13 * N1 ^ 2 - 3) < 13 * (13 * N2 ^ 2 - 3) := by nlinarith
  have hdiv := div_lt_div_of_pos_left (by norm_num : (0 : ℝ) < 102) hd1 hdlt
  linarith

/-- Exact Veneziano conformal-window ratio width:
`bzWindowWidth N_c / N_c = 75 / 26 - 102 / (13 (13 N_c² - 3)) < 75 / 26`, strictly increasing
toward `11 / 2 - 34 / 13 = 75 / 26` as `N_c → ∞`! -/
theorem bzWindowWidth_div_Nc_veneziano {Nc : ℝ} (hNc : 1 ≤ Nc) :
    bzWindowWidth Nc / Nc = 75 / 26 - 102 / (13 * (13 * Nc ^ 2 - 3)) ∧
      bzWindowWidth Nc / Nc < 75 / 26 := by
  rcases veneziano_ratios_and_exact_error hNc with ⟨haf, hbz, _, _⟩
  have hden : 0 < 13 * (13 * Nc ^ 2 - 3) := by nlinarith
  have hrew : bzWindowWidth Nc / Nc = nfAF Nc / Nc - nfBZ Nc / Nc := by
    unfold bzWindowWidth; ring
  rw [hrew, haf]
  have herr : 0 < 102 / (13 * (13 * Nc ^ 2 - 3)) := div_pos (by norm_num) hden
  exact ⟨by linarith, by linarith⟩

/-- Constructive large-`N_c` Veneziano convergence theorem: for EVERY `ε > 0`, there exists
`N₀ ≥ 2` such that `|nfBZ(N_c) / N_c - 34 / 13| < ε` for ALL `N_c ≥ N₀`! -/
theorem nfBZ_div_Nc_converges_veneziano {ε : ℝ} (hε : 0 < ε) :
    ∃ N0 : ℝ, 2 ≤ N0 ∧ ∀ Nc : ℝ, N0 ≤ Nc → |nfBZ Nc / Nc - 34 / 13| < ε := by
  refine ⟨max 2 (Real.sqrt (1 / ε) + 1), le_max_left _ _, fun Nc hNc => ?_⟩
  have hNc2 : 2 ≤ Nc := le_trans (le_max_left _ _) hNc
  have hNc1 : 1 ≤ Nc := by linarith
  have hNcsq : 1 / ε < Nc ^ 2 := by
    have h1 : Real.sqrt (1 / ε) + 1 ≤ Nc := le_trans (le_max_right _ _) hNc
    have hsq_nn : 0 ≤ Real.sqrt (1 / ε) := Real.sqrt_nonneg _
    have hlt : Real.sqrt (1 / ε) < Nc := by linarith
    have hpow : (Real.sqrt (1 / ε)) ^ 2 < Nc ^ 2 := by nlinarith
    rwa [Real.sq_sqrt (div_nonneg zero_le_one hε.le)] at hpow
  rw [(veneziano_ratios_and_exact_error hNc1).2.2.1]
  have hden : 0 < 13 * (13 * Nc ^ 2 - 3) := by nlinarith
  rw [div_lt_iff₀ hden]
  have hbound : 102 < ε * (13 * (13 * Nc ^ 2 - 3)) := by
    have h1 : 1 < ε * Nc ^ 2 := by
      have := (div_lt_iff₀ hε).mp hNcsq
      linarith
    have h2 : 102 < 102 * (ε * Nc ^ 2) := by linarith
    have h3 : 4 * 3 ≤ 3 * Nc ^ 2 := by nlinarith
    have h4 : 102 * Nc ^ 2 ≤ 13 * (13 * Nc ^ 2 - 3) := by nlinarith
    have h5 : ε * (102 * Nc ^ 2) ≤ ε * (13 * (13 * Nc ^ 2 - 3)) :=
      mul_le_mul_of_nonneg_left h4 hε.le
    linarith
  exact hbound

/-- Strict `N_c`-monotonicity of `nfBZ(N_c)`: more colors strictly increases the lower edge of the
conformal window (`1 ≤ N₁ < N₂ → nfBZ N₁ < nfBZ N₂`). -/
theorem nfBZ_strictMono_Nc {N1 N2 : ℝ} (h1 : 1 ≤ N1) (hlt : N1 < N2) :
    nfBZ N1 < nfBZ N2 := by
  have hd1 : 0 < 13 * N1 ^ 2 - 3 := bz_denom_pos h1
  have hd2 : 0 < 13 * N2 ^ 2 - 3 := bz_denom_pos (le_trans h1 hlt.le)
  unfold nfBZ
  rw [div_lt_div_iff₀ hd1 hd2]
  have hfac :
      34 * N2 ^ 3 * (13 * N1 ^ 2 - 3) - 34 * N1 ^ 3 * (13 * N2 ^ 2 - 3) =
        34 * (N2 - N1) * (13 * N1 ^ 2 * N2 ^ 2 - 3 * (N1 ^ 2 + N1 * N2 + N2 ^ 2)) := by
    ring
  have hpos2 : 0 < 13 * N1 ^ 2 * N2 ^ 2 - 3 * (N1 ^ 2 + N1 * N2 + N2 ^ 2) := by
    have hN12 : 1 ≤ N1 ^ 2 := by nlinarith
    have hN22 : 1 ≤ N2 ^ 2 := by nlinarith
    nlinarith [sq_nonneg (N2 - N1)]
  have hpos : 0 < 34 * (N2 - N1) * (13 * N1 ^ 2 * N2 ^ 2 - 3 * (N1 ^ 2 + N1 * N2 + N2 ^ 2)) :=
    mul_pos (by linarith) hpos2
  linarith

/-- Exact boundary values of `b₀` at `nfBZ` (strictly positive!) and `b₁` at `nfAF` (strictly
negative!) for ALL `N_c ≥ 1`. -/
theorem b0_at_nfBZ_and_b1_at_nfAF {Nc : ℝ} (hNc : 1 ≤ Nc) :
    b0Fund Nc (nfBZ Nc) = Nc * (75 * Nc ^ 2 - 33) / (3 * (13 * Nc ^ 2 - 3)) ∧
      0 < b0Fund Nc (nfBZ Nc) ∧
      b1Fund Nc (nfAF Nc) = -(75 * Nc ^ 2 - 33) / 6 ∧
      b1Fund Nc (nfAF Nc) < 0 := by
  have hNcpos : 0 < Nc := by linarith
  have hden : 0 < 13 * Nc ^ 2 - 3 := bz_denom_pos hNc
  have hb0 : b0Fund Nc (nfBZ Nc) = Nc * (75 * Nc ^ 2 - 33) / (3 * (13 * Nc ^ 2 - 3)) := by
    rw [b0Fund_eq_closed_form]
    unfold nfBZ
    rw [eq_div_iff (by linarith : 3 * (13 * Nc ^ 2 - 3) ≠ 0), sub_mul]
    have h1 : (2 / 3 : ℝ) * (34 * Nc ^ 3 / (13 * Nc ^ 2 - 3)) * (3 * (13 * Nc ^ 2 - 3)) =
        68 * Nc ^ 3 := by
      calc
        (2 / 3 : ℝ) * (34 * Nc ^ 3 / (13 * Nc ^ 2 - 3)) * (3 * (13 * Nc ^ 2 - 3))
            = 2 * ((34 * Nc ^ 3 / (13 * Nc ^ 2 - 3)) * (13 * Nc ^ 2 - 3)) := by ring
        _ = 2 * (34 * Nc ^ 3) := by rw [div_mul_cancel₀ _ hden.ne']
        _ = 68 * Nc ^ 3 := by ring
    rw [h1]
    ring
  have hb1 : b1Fund Nc (nfAF Nc) = -(75 * Nc ^ 2 - 33) / 6 := by
    rw [b1Fund_eq_closed_form hNcpos.ne']; unfold nfAF; field_simp [hNcpos.ne']; ring
  refine ⟨hb0, ?_, hb1, ?_⟩
  · rw [hb0]; exact div_pos (mul_pos hNcpos (by nlinarith)) (by linarith)
  · rw [hb1]; nlinarith

end BanksZaksBoundaries

/-! ### 2B. Exact 2-Loop Banks–Zaks IR Fixed Point (`g_*²`, `α_*`), Attractiveness & Phase Trichotomy -/

section BanksZaksFixedPoint

/-- 2-loop beta function for the squared coupling `u = g²`:
`β_{2-loop}(u) = -2 β₀ u² - 2 β₁ u³`. -/
def beta2Loop (β0 β1 u : ℝ) : ℝ :=
  -2 * β0 * u ^ 2 - 2 * β1 * u ^ 3

/-- Exact derivative of the 2-loop beta function:
`β'_{2-loop}(u) = -4 β₀ u - 6 β₁ u²`. -/
def beta2LoopDeriv (β0 β1 u : ℝ) : ℝ :=
  -4 * β0 * u - 6 * β1 * u ^ 2

/-- Exact 2-loop Banks–Zaks IR fixed-point squared coupling `g_*² = -16 π² b₀ / b₁`. -/
noncomputable def gStarSq (b0 b1 : ℝ) : ℝ :=
  -(16 * Real.pi ^ 2 * b0 / b1)

/-- Exact 2-loop Banks–Zaks IR fixed-point fine-structure constant `α_* = g_*² / (4 π) = -4 π b₀ / b₁`. -/
noncomputable def alphaStar (b0 b1 : ℝ) : ℝ :=
  -(4 * Real.pi * b0 / b1)

/-- Fundamental `SU(N_c)` Banks–Zaks IR fixed-point squared coupling `g_*²(N_c, n_f)`. -/
noncomputable def gStarSqFund (Nc nf : ℝ) : ℝ :=
  gStarSq (b0Fund Nc nf) (b1Fund Nc nf)

/-- Fundamental `SU(N_c)` Banks–Zaks IR fixed-point coupling `α_*(N_c, n_f)`. -/
noncomputable def alphaStarFund (Nc nf : ℝ) : ℝ :=
  alphaStar (b0Fund Nc nf) (b1Fund Nc nf)

/-- Exact identification `g_*² = -β₀ / β₁` and `α_* = g_*² / (4 π)`. -/
theorem gStarSq_and_alphaStar_identities (b0 b1 : ℝ) :
    gStarSq b0 b1 = -(beta0Phys b0 / beta1Phys b1) ∧
      alphaStar b0 b1 = gStarSq b0 b1 / (4 * Real.pi) := by
  unfold gStarSq alphaStar beta0Phys beta1Phys
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  constructor
  · field_simp [hpi]
  · field_simp [hpi]; ring

/-- Exact analytic derivative certification: `HasDerivAt (beta2Loop β0 β1) (beta2LoopDeriv β0 β1 u) u`. -/
theorem beta2Loop_hasDerivAt (β0 β1 u : ℝ) :
    HasDerivAt (beta2Loop β0 β1) (beta2LoopDeriv β0 β1 u) u := by
  unfold beta2Loop beta2LoopDeriv
  have h1 : HasDerivAt (fun x : ℝ => -2 * β0 * x ^ 2) (-2 * β0 * (2 * u ^ 1)) u :=
    (hasDerivAt_pow 2 u).const_mul (-2 * β0)
  have h2 : HasDerivAt (fun x : ℝ => 2 * β1 * x ^ 3) (2 * β1 * (3 * u ^ 2)) u :=
    (hasDerivAt_pow 3 u).const_mul (2 * β1)
  have hsub := h1.sub h2
  convert hsub using 1
  ring

/-- Gaussian UV fixed point: `beta2Loop β0 β1 0 = 0` and `beta2LoopDeriv β0 β1 0 = 0`. -/
theorem beta2Loop_gaussian_fp (β0 β1 : ℝ) :
    beta2Loop β0 β1 0 = 0 ∧ beta2LoopDeriv β0 β1 0 = 0 := by
  unfold beta2Loop beta2LoopDeriv
  exact ⟨by ring, by ring⟩

/-- **Exact Banks–Zaks Fixed-Point Zero & Uniqueness Theorem**:
for `b₁ ≠ 0`, `beta2Loop (β₀) (β₁) (g_*²) = 0`, and `u = 0, u = g_*²` are the ONLY zeros of the
2-loop beta function! -/
theorem beta2Loop_at_gStarSq_zero_and_unique (b0 : ℝ) {b1 : ℝ} (hb1 : b1 ≠ 0) (u : ℝ) :
    beta2Loop (beta0Phys b0) (beta1Phys b1) (gStarSq b0 b1) = 0 ∧
      (beta2Loop (beta0Phys b0) (beta1Phys b1) u = 0 ↔ u = 0 ∨ u = gStarSq b0 b1) := by
  have hpi : (16 * Real.pi ^ 2 : ℝ) ≠ 0 := by positivity
  have hβ1 : beta1Phys b1 ≠ 0 := div_ne_zero hb1 (pow_ne_zero 2 hpi)
  have hgs : gStarSq b0 b1 = -(beta0Phys b0 / beta1Phys b1) := (gStarSq_and_alphaStar_identities b0 b1).1
  have hfac : ∀ x : ℝ, beta2Loop (beta0Phys b0) (beta1Phys b1) x =
      -2 * beta1Phys b1 * x ^ 2 * (x - gStarSq b0 b1) := by
    intro x
    unfold beta2Loop
    rw [hgs]
    field_simp [hβ1]
    ring
  refine ⟨by rw [hfac, sub_self, mul_zero], ?_⟩
  rw [hfac]
  constructor
  · intro h
    rcases mul_eq_zero.mp h with hleft | hright
    · rcases mul_eq_zero.mp hleft with hcoef | hx2
      · exfalso; exact (mul_ne_zero (by norm_num) hβ1) hcoef
      · exact Or.inl (sq_eq_zero_iff.mp hx2)
    · exact Or.inr (sub_eq_zero.mp hright)
  · rintro (rfl | rfl) <;> simp

/-- **Exact Positivity Characterization of the Banks–Zaks Fixed Point for ALL `N_c ≥ 2`**:
`g_*²(N_c, n_f) > 0 ↔ nfBZ(N_c) < n_f < nfAF(N_c)` (and identically for `α_*(N_c, n_f) > 0`)! -/
theorem gStarSqFund_pos_iff {Nc : ℝ} (hNc : 1 ≤ Nc) (nf : ℝ) :
    (0 < gStarSqFund Nc nf ↔ nfBZ Nc < nf ∧ nf < nfAF Nc) ∧
      (0 < alphaStarFund Nc nf ↔ nfBZ Nc < nf ∧ nf < nfAF Nc) := by
  have hord := (nfBZ_pos_and_lt_nfAF hNc).2
  have hb0 := b0Fund_sign_iff_nfAF Nc nf
  have hb1 := b1Fund_sign_iff_nfBZ hNc nf
  have hmain : 0 < gStarSqFund Nc nf ↔ nfBZ Nc < nf ∧ nf < nfAF Nc := by
    unfold gStarSqFund gStarSq
    have hpi : (0 : ℝ) < 16 * Real.pi ^ 2 := by positivity
    constructor
    · intro h
      have hneg : 16 * Real.pi ^ 2 * b0Fund Nc nf / b1Fund Nc nf < 0 := by linarith
      rcases div_neg_iff.mp hneg with ⟨hp, hn⟩ | ⟨hn, hp⟩
      · have h0 : 0 < b0Fund Nc nf := by nlinarith
        exact ⟨hb1.2.1.mp hn, hb0.1.mp h0⟩
      · exfalso
        have h0 : b0Fund Nc nf < 0 := by nlinarith
        have hgt : nfAF Nc < nf := hb0.2.1.mp h0
        have hlt : nf < nfBZ Nc := hb1.1.mp hp
        linarith
    · rintro ⟨h1, h2⟩
      have h0pos : 0 < b0Fund Nc nf := hb0.1.mpr h2
      have h1neg : b1Fund Nc nf < 0 := hb1.2.1.mpr h1
      have hdiv : 16 * Real.pi ^ 2 * b0Fund Nc nf / b1Fund Nc nf < 0 :=
        div_neg_of_pos_of_neg (mul_pos hpi h0pos) h1neg
      linarith
  refine ⟨hmain, ?_⟩
  rw [← hmain]
  have hal : alphaStarFund Nc nf = gStarSqFund Nc nf / (4 * Real.pi) :=
    (gStarSq_and_alphaStar_identities _ _).2
  rw [hal]
  exact div_pos_iff_of_pos_right (by positivity)

/-- **Exact IR Attractiveness (Critical Exponent `γ_* = β'_{2-loop}(g_*²)`)**:
at the Banks–Zaks fixed point (`b₀ > 0, b₁ < 0`),
`β'_{2-loop}(g_*²) = -2 β₀² / β₁ = 2 β₀ g_*² > 0` strictly! -/
theorem beta2LoopDeriv_at_gStarSq_pos {b0 b1 : ℝ} (hb0 : 0 < b0) (hb1 : b1 < 0) :
    beta2LoopDeriv (beta0Phys b0) (beta1Phys b1) (gStarSq b0 b1) =
        -(2 * (beta0Phys b0) ^ 2 / beta1Phys b1) ∧
      beta2LoopDeriv (beta0Phys b0) (beta1Phys b1) (gStarSq b0 b1) =
        2 * beta0Phys b0 * gStarSq b0 b1 ∧
      0 < beta2LoopDeriv (beta0Phys b0) (beta1Phys b1) (gStarSq b0 b1) := by
  have hβ0 : 0 < beta0Phys b0 := (betaPhys_sign_iff b0 b1).1.mpr hb0
  have hβ1 : beta1Phys b1 < 0 := (betaPhys_sign_iff b0 b1).2.2.mpr hb1
  have hgs : gStarSq b0 b1 = -(beta0Phys b0 / beta1Phys b1) :=
    (gStarSq_and_alphaStar_identities b0 b1).1
  have heq1 : beta2LoopDeriv (beta0Phys b0) (beta1Phys b1) (gStarSq b0 b1) =
      -(2 * (beta0Phys b0) ^ 2 / beta1Phys b1) := by
    unfold beta2LoopDeriv
    rw [hgs]
    field_simp [hβ1.ne]
    ring
  have heq2 : beta2LoopDeriv (beta0Phys b0) (beta1Phys b1) (gStarSq b0 b1) =
      2 * beta0Phys b0 * gStarSq b0 b1 := by
    rw [heq1, hgs]; field_simp [hβ1.ne]
  refine ⟨heq1, heq2, ?_⟩
  rw [heq1]
  have hneg : 2 * (beta0Phys b0) ^ 2 / beta1Phys b1 < 0 :=
    div_neg_of_pos_of_neg (by positivity) hβ1
  linarith

/-- **Global IR-Basin Sign Partition of the 2-Loop Beta Function**:
whenever `β₀ > 0` and `β₁ < 0` with `u_* = -β₀ / β₁ > 0`:
- `0 < u < u_* ⟹ β_{2-loop}(u) < 0` (flows UP toward `u_*` in the IR, DOWN toward `0` in the UV);
- `u_* < u ⟹ β_{2-loop}(u) > 0` (flows DOWN toward `u_*` in the IR);
- `0 < u < (2 / 3) u_* ⟹ β'_{2-loop}(u) < 0` (negative slope near Gaussian UVFP vs. positive
  slope at IRFP!). -/
theorem beta2Loop_global_basin_and_uv_slope {β0 β1 u : ℝ} (hβ0 : 0 < β0) (hβ1 : β1 < 0) :
    let ustar := -(β0 / β1)
    (0 < u → u < ustar → beta2Loop β0 β1 u < 0) ∧
      (ustar < u → 0 < beta2Loop β0 β1 u) ∧
      (0 < u → u < (2 / 3 : ℝ) * ustar → beta2LoopDeriv β0 β1 u < 0) := by
  dsimp only
  have hfac : beta2Loop β0 β1 u = -2 * β1 * u ^ 2 * (u - -(β0 / β1)) := by
    unfold beta2Loop; field_simp [hβ1.ne]; ring
  have hfac' : beta2LoopDeriv β0 β1 u = -6 * β1 * u * (u - (2 / 3 : ℝ) * -(β0 / β1)) := by
    unfold beta2LoopDeriv; field_simp [hβ1.ne]; ring
  refine ⟨fun hu hlt => ?_, fun hgt => ?_, fun hu hlt => ?_⟩
  · rw [hfac]
    have hp : 0 < -2 * β1 * u ^ 2 := by nlinarith [sq_pos_of_pos hu]
    exact mul_neg_of_pos_of_neg hp (by linarith)
  · rw [hfac]
    have hus : 0 < -(β0 / β1) := by
      have : β0 / β1 < 0 := div_neg_of_pos_of_neg hβ0 hβ1
      linarith
    have hu : 0 < u := lt_trans hus hgt
    have hp : 0 < -2 * β1 * u ^ 2 := by nlinarith [sq_pos_of_pos hu]
    exact mul_pos hp (by linarith)
  · rw [hfac']
    have hp : 0 < -6 * β1 * u := by nlinarith
    exact mul_neg_of_pos_of_neg hp (by linarith)

/-- Exact global minimum of `beta2Loop β0 β1 u` on `u ≥ 0` (when `β₀ > 0, β₁ < 0`):
attained at `u_min = (2 / 3) u_*` where `β'(u_min) = 0` and `β(u_min) = -(8 / 27) β₀³ / β₁² < 0`! -/
theorem beta2Loop_global_min_on_nonneg {β0 β1 : ℝ} (hβ0 : 0 < β0) (hβ1 : β1 < 0) :
    let umin := (2 / 3 : ℝ) * (-(β0 / β1))
    beta2LoopDeriv β0 β1 umin = 0 ∧
      beta2Loop β0 β1 umin = -(8 / 27 : ℝ) * β0 ^ 3 / β1 ^ 2 ∧
      beta2Loop β0 β1 umin < 0 ∧
      ∀ u : ℝ, 0 ≤ u → beta2Loop β0 β1 umin ≤ beta2Loop β0 β1 u := by
  dsimp only
  have h1 : beta2LoopDeriv β0 β1 ((2 / 3 : ℝ) * -(β0 / β1)) = 0 := by
    unfold beta2LoopDeriv; field_simp [hβ1.ne]; ring
  have h2 : beta2Loop β0 β1 ((2 / 3 : ℝ) * -(β0 / β1)) = -(8 / 27 : ℝ) * β0 ^ 3 / β1 ^ 2 := by
    unfold beta2Loop; field_simp [hβ1.ne]; ring
  have h3 : -(8 / 27 : ℝ) * β0 ^ 3 / β1 ^ 2 < 0 :=
    div_neg_of_neg_of_pos (by nlinarith [pow_pos hβ0 3]) (sq_pos_of_ne_zero hβ1.ne)
  refine ⟨h1, h2, by rwa [h2], fun u hu => ?_⟩
  rw [h2]
  have hdiff' : beta2Loop β0 β1 u - (-(8 / 27 : ℝ) * β0 ^ 3 / β1 ^ 2) =
      (-2 * β1) * (u - β0 / (3 * β1)) * (u + 2 * β0 / (3 * β1)) ^ 2 := by
    unfold beta2Loop; field_simp [hβ1.ne]; ring
  have hpos1 : 0 < -2 * β1 := by linarith
  have hpos2 : 0 < u - β0 / (3 * β1) := by
    have : β0 / (3 * β1) < 0 := div_neg_of_pos_of_neg hβ0 (by linarith)
    linarith
  have hnn : 0 ≤ (-2 * β1) * (u - β0 / (3 * β1)) * (u + 2 * β0 / (3 * β1)) ^ 2 :=
    mul_nonneg (mul_nonneg hpos1.le hpos2.le) (sq_nonneg _)
  linarith

/-- **Strict `N_f`-Monotonicity of the Banks–Zaks Fixed Point**:
inside the conformal window `nfBZ(N_c) < nf₁ < nf₂ < nfAF(N_c)`, increasing `N_f` strictly
decreases BOTH `g_*²(N_c, N_f)` and `α_*(N_c, N_f)`! -/
theorem gStarSqFund_strictAnti_nf {Nc nf1 nf2 : ℝ} (hNc : 1 ≤ Nc)
    (h1 : nfBZ Nc < nf1) (hlt : nf1 < nf2) (h2 : nf2 < nfAF Nc) :
    gStarSqFund Nc nf2 < gStarSqFund Nc nf1 ∧ alphaStarFund Nc nf2 < alphaStarFund Nc nf1 := by
  have hNcpos : 0 < Nc := by linarith
  have hpi : (0 : ℝ) < 16 * Real.pi ^ 2 := by positivity
  have hb0_2 : 0 < b0Fund Nc nf2 := (b0Fund_sign_iff_nfAF Nc nf2).1.mpr h2
  have hb0_lt : b0Fund Nc nf2 < b0Fund Nc nf1 := by
    rw [b0Fund_eq_closed_form, b0Fund_eq_closed_form]; linarith
  have hb1_1 : b1Fund Nc nf1 < 0 := (b1Fund_sign_iff_nfBZ hNc nf1).2.1.mpr h1
  have hb1_lt : b1Fund Nc nf2 < b1Fund Nc nf1 := by
    rw [b1Fund_eq_closed_form hNcpos.ne', b1Fund_eq_closed_form hNcpos.ne']
    have hfac : 0 < (13 * Nc ^ 2 - 3) / (3 * Nc) := div_pos (bz_denom_pos hNc) (by positivity)
    nlinarith
  have hmain : gStarSqFund Nc nf2 < gStarSqFund Nc nf1 := by
    unfold gStarSqFund gStarSq
    have hneg1 : 0 < -b1Fund Nc nf1 := by linarith
    have hneg2 : 0 < -b1Fund Nc nf2 := by linarith
    have hrew1 : -(16 * Real.pi ^ 2 * b0Fund Nc nf1 / b1Fund Nc nf1) =
        16 * Real.pi ^ 2 * b0Fund Nc nf1 / (-b1Fund Nc nf1) := by ring
    have hrew2 : -(16 * Real.pi ^ 2 * b0Fund Nc nf2 / b1Fund Nc nf2) =
        16 * Real.pi ^ 2 * b0Fund Nc nf2 / (-b1Fund Nc nf2) := by ring
    rw [hrew1, hrew2, div_lt_div_iff₀ hneg2 hneg1]
    have hprod1 : b0Fund Nc nf2 * (-b1Fund Nc nf1) < b0Fund Nc nf1 * (-b1Fund Nc nf2) := by
      nlinarith
    have hprod2 := mul_lt_mul_of_pos_left hprod1 hpi
    linarith
  refine ⟨hmain, ?_⟩
  unfold alphaStarFund
  rw [(gStarSq_and_alphaStar_identities _ _).2, (gStarSq_and_alphaStar_identities _ _).2]
  exact div_lt_div_of_pos_right hmain (by positivity)

/-- **Arbitrary Perturbative Control Near the Upper Edge of the Conformal Window (`Banks & Zaks
1982`)**: for EVERY `N_c ≥ 1` and EVERY `ε > 0`, there exists `n_f ∈ (nfBZ(N_c), nfAF(N_c))`
with `0 < g_*²(N_c, n_f) < ε`! -/
theorem gStarSqFund_perturbative_control {Nc ε : ℝ} (hNc : 1 ≤ Nc) (hε : 0 < ε) :
    ∃ nf : ℝ, nfBZ Nc < nf ∧ nf < nfAF Nc ∧ 0 < gStarSqFund Nc nf ∧ gStarSqFund Nc nf < ε := by
  have hNcpos : 0 < Nc := by linarith
  have hw : 0 < nfAF Nc - nfBZ Nc := by
    have := (nfBZ_pos_and_lt_nfAF hNc).2; linarith
  have hmid_gt : nfBZ Nc < (nfBZ Nc + nfAF Nc) / 2 := by linarith
  have hb1_mid_neg : b1Fund Nc ((nfBZ Nc + nfAF Nc) / 2) < 0 :=
    (b1Fund_sign_iff_nfBZ hNc _).2.1.mpr hmid_gt
  set M : ℝ := -b1Fund Nc ((nfBZ Nc + nfAF Nc) / 2)
  have hM : 0 < M := by linarith
  set δ : ℝ := min ((nfAF Nc - nfBZ Nc) / 2) (ε * M / (32 * Real.pi ^ 2))
  have hδpos : 0 < δ := lt_min (by linarith) (by positivity)
  refine ⟨nfAF Nc - δ, ?_, by linarith, ?_, ?_⟩
  · have hδ1 : δ ≤ (nfAF Nc - nfBZ Nc) / 2 := min_le_left _ _
    linarith
  · exact (gStarSqFund_pos_iff hNc _).1.mpr ⟨by have := min_le_left ((nfAF Nc - nfBZ Nc) / 2) (ε * M / (32 * Real.pi ^ 2)); linarith, by linarith⟩
  · have hδ1 : δ ≤ (nfAF Nc - nfBZ Nc) / 2 := min_le_left _ _
    have hδ2 : δ ≤ ε * M / (32 * Real.pi ^ 2) := min_le_right _ _
    have hge_mid : (nfBZ Nc + nfAF Nc) / 2 ≤ nfAF Nc - δ := by linarith
    have hb1_le : b1Fund Nc (nfAF Nc - δ) ≤ -M := by
      have hMeq : -M = b1Fund Nc ((nfBZ Nc + nfAF Nc) / 2) := by dsimp [M]; ring
      rw [hMeq, b1Fund_eq_closed_form hNcpos.ne', b1Fund_eq_closed_form hNcpos.ne']
      have hfac : 0 < (13 * Nc ^ 2 - 3) / (3 * Nc) := div_pos (bz_denom_pos hNc) (by positivity)
      nlinarith
    have hnegb1 : M ≤ -b1Fund Nc (nfAF Nc - δ) := by linarith
    have hnegb1_pos : 0 < -b1Fund Nc (nfAF Nc - δ) := lt_of_lt_of_le hM hnegb1
    have hb0_eq : b0Fund Nc (nfAF Nc - δ) = (2 / 3 : ℝ) * δ := by
      rw [b0Fund_eq_closed_form]; unfold nfAF; ring
    unfold gStarSqFund gStarSq
    have hrew : -(16 * Real.pi ^ 2 * b0Fund Nc (nfAF Nc - δ) / b1Fund Nc (nfAF Nc - δ)) =
        16 * Real.pi ^ 2 * ((2 / 3 : ℝ) * δ) / (-b1Fund Nc (nfAF Nc - δ)) := by
      rw [hb0_eq]; ring
    rw [hrew, div_lt_iff₀ hnegb1_pos]
    have hpi : (0 : ℝ) < 32 * Real.pi ^ 2 := by positivity
    have h1 : 32 * Real.pi ^ 2 * δ ≤ ε * M := by
      have := (le_div_iff₀ hpi).mp hδ2
      linarith
    have h2 : 16 * Real.pi ^ 2 * ((2 / 3 : ℝ) * δ) = (1 / 3 : ℝ) * (32 * Real.pi ^ 2 * δ) := by ring
    rw [h2]
    nlinarith

/-- **Exact 3-Regime Phase Trichotomy for `SU(N_c)` with `n_f` Fundamental Flavors (`N_c ≥ 1`)**:
- `n_f < nfBZ(N_c)`: QCD-like confining (`b₀ > 0 ∧ b₁ > 0`),
- `nfBZ(N_c) < n_f < nfAF(N_c)`: Banks–Zaks conformal (`b₀ > 0 ∧ b₁ < 0`),
- `nfAF(N_c) < n_f`: IR-free / Landau pole (`b₀ < 0 ∧ b₁ < 0`). -/
theorem suNc_two_loop_phase_trichotomy {Nc : ℝ} (hNc : 1 ≤ Nc) (nf : ℝ) :
    (nf < nfBZ Nc → 0 < b0Fund Nc nf ∧ 0 < b1Fund Nc nf) ∧
      (nfBZ Nc < nf ∧ nf < nfAF Nc → 0 < b0Fund Nc nf ∧ b1Fund Nc nf < 0) ∧
      (nfAF Nc < nf → b0Fund Nc nf < 0 ∧ b1Fund Nc nf < 0) := by
  have hord := (nfBZ_pos_and_lt_nfAF hNc).2
  have hb0 := b0Fund_sign_iff_nfAF Nc nf
  have hb1 := b1Fund_sign_iff_nfBZ hNc nf
  exact ⟨fun h => ⟨hb0.1.mpr (lt_trans h hord), hb1.1.mpr h⟩,
         fun ⟨h1, h2⟩ => ⟨hb0.1.mpr h2, hb1.2.1.mpr h1⟩,
         fun h => ⟨hb0.2.1.mpr h, hb1.2.1.mpr (lt_trans hord h)⟩⟩

/-- **Exact Integer `SU(3)` 2-Loop Phase Classification**:
`n_f ≤ 8` (QCD-like), `9 ≤ n_f ≤ 16` (Banks–Zaks conformal), `17 ≤ n_f` (IR-free)! -/
theorem su3_integer_phase_classification (nf : ℕ) :
    (nf ≤ 8 ↔ 0 < b0Fund 3 (nf : ℝ) ∧ 0 < b1Fund 3 (nf : ℝ)) ∧
      (9 ≤ nf ∧ nf ≤ 16 ↔ 0 < b0Fund 3 (nf : ℝ) ∧ b1Fund 3 (nf : ℝ) < 0) ∧
      (17 ≤ nf ↔ b0Fund 3 (nf : ℝ) < 0 ∧ b1Fund 3 (nf : ℝ) < 0) := by
  rcases b0Fund_b1Fund_su3_su2_exact (nf : ℝ) with ⟨h0, h1, _, _⟩
  rw [h0, h1]
  refine ⟨⟨fun h => ?_, fun ⟨_, h⟩ => ?_⟩,
          ⟨fun ⟨ha, hb⟩ => ?_, fun ⟨ha, hb⟩ => ?_⟩,
          ⟨fun h => ?_, fun ⟨h, _⟩ => ?_⟩⟩
  · have hn : (nf : ℝ) ≤ 8 := by exact_mod_cast h
    exact ⟨by linarith, by linarith⟩
  · have hlt : (nf : ℝ) < 153 / 19 := by linarith
    have hnat : 19 * nf < 153 := by exact_mod_cast (by linarith : (19 : ℝ) * (nf : ℝ) < 153)
    omega
  · have hna : (9 : ℝ) ≤ (nf : ℝ) := by exact_mod_cast ha
    have hnb : (nf : ℝ) ≤ 16 := by exact_mod_cast hb
    exact ⟨by linarith, by linarith⟩
  · have hlt1 : 2 * (nf : ℝ) < 33 := by linarith
    have hgt1 : (153 : ℝ) < 19 * (nf : ℝ) := by linarith
    have hn1 : 2 * nf < 33 := by exact_mod_cast hlt1
    have hn2 : 153 < 19 * nf := by exact_mod_cast hgt1
    omega
  · have hn : (17 : ℝ) ≤ (nf : ℝ) := by exact_mod_cast h
    exact ⟨by linarith, by linarith⟩
  · have hgt : (33 : ℝ) < 2 * (nf : ℝ) := by linarith
    have hnat : 33 < 2 * nf := by exact_mod_cast hgt
    omega

/-- **Exact Integer `SU(2)` 2-Loop Phase Classification**:
`n_f ≤ 5` (QCD-like), `6 ≤ n_f ≤ 10` (Banks–Zaks conformal), `n_f = 11` (exact 1-loop zero
`b₀ = 0, b₁ < 0`), `12 ≤ n_f` (IR-free)! -/
theorem su2_integer_phase_classification (nf : ℕ) :
    (nf ≤ 5 ↔ 0 < b0Fund 2 (nf : ℝ) ∧ 0 < b1Fund 2 (nf : ℝ)) ∧
      (6 ≤ nf ∧ nf ≤ 10 ↔ 0 < b0Fund 2 (nf : ℝ) ∧ b1Fund 2 (nf : ℝ) < 0) ∧
      (b0Fund 2 11 = 0 ∧ b1Fund 2 11 < 0) ∧
      (12 ≤ nf ↔ b0Fund 2 (nf : ℝ) < 0 ∧ b1Fund 2 (nf : ℝ) < 0) := by
  rcases b0Fund_b1Fund_su3_su2_exact (nf : ℝ) with ⟨_, _, h0, h1⟩
  rcases b0Fund_b1Fund_su3_su2_exact 11 with ⟨_, _, h0_11, h1_11⟩
  rw [h0, h1, h0_11, h1_11]
  refine ⟨⟨fun h => ?_, fun ⟨_, h⟩ => ?_⟩,
          ⟨fun ⟨ha, hb⟩ => ?_, fun ⟨ha, hb⟩ => ?_⟩,
          ⟨by norm_num, by norm_num⟩,
          ⟨fun h => ?_, fun ⟨h, _⟩ => ?_⟩⟩
  · have hn : (nf : ℝ) ≤ 5 := by exact_mod_cast h
    exact ⟨by linarith, by linarith⟩
  · have hlt : (49 : ℝ) * (nf : ℝ) < 272 := by linarith
    have hnat : 49 * nf < 272 := by exact_mod_cast hlt
    omega
  · have hna : (6 : ℝ) ≤ (nf : ℝ) := by exact_mod_cast ha
    have hnb : (nf : ℝ) ≤ 10 := by exact_mod_cast hb
    exact ⟨by linarith, by linarith⟩
  · have hlt1 : (nf : ℝ) < 11 := by linarith
    have hgt1 : (272 : ℝ) < 49 * (nf : ℝ) := by linarith
    have hn1 : nf < 11 := by exact_mod_cast hlt1
    have hn2 : 272 < 49 * nf := by exact_mod_cast hgt1
    omega
  · have hn : (12 : ℝ) ≤ (nf : ℝ) := by exact_mod_cast h
    exact ⟨by linarith, by linarith⟩
  · have hgt : (11 : ℝ) < (nf : ℝ) := by linarith
    have hnat : 11 < nf := by exact_mod_cast hgt
    omega

/-- Exact `SU(3)` Banks–Zaks benchmark fixed points at `N_f = 16` (deeply perturbative
`α_* = 2 π / 151`) and `N_f = 12` (`α_* = 6 π / 25`), with `α_*(16) < α_*(12)`! -/
theorem su3_nf16_and_nf12_irfp_benchmarks :
    alphaStarFund 3 16 = 2 * Real.pi / 151 ∧
      alphaStarFund 3 12 = 6 * Real.pi / 25 ∧
      alphaStarFund 3 16 < alphaStarFund 3 12 := by
  have h16 : alphaStarFund 3 16 = 2 * Real.pi / 151 := by
    unfold alphaStarFund alphaStar
    rcases b0Fund_b1Fund_su3_su2_exact 16 with ⟨h0_16, h1_16, _, _⟩
    rw [h0_16, h1_16]; ring
  have h12 : alphaStarFund 3 12 = 6 * Real.pi / 25 := by
    unfold alphaStarFund alphaStar
    rcases b0Fund_b1Fund_su3_su2_exact 12 with ⟨h0_12, h1_12, _, _⟩
    rw [h0_12, h1_12]; ring
  have hpi : 0 < Real.pi := Real.pi_pos
  exact ⟨h16, h12, by rw [h16, h12]; nlinarith⟩

/-- **Exact `N_c`-Independent Adjoint Conformal Window & 't Hooft Coupling `N_c g_*²`**:
for ALL `N_c > 0`, adjoint Dirac fermions lie in the 2-loop Banks–Zaks window iff
`17 / 16 < n_f < 11 / 4`, and the 't Hooft fixed-point coupling
`λ_* = N_c g_*² = 16 π² (11 - 4 n_f) / (32 n_f - 34)` is completely independent of `N_c`! -/
theorem adj_conformal_window_and_thooft_coupling {Nc : ℝ} (hNc : 0 < Nc) (nf : ℝ) :
    (0 < b0Adj Nc nf ∧ b1Adj Nc nf < 0 ↔ 17 / 16 < nf ∧ nf < 11 / 4) ∧
      (nf ≠ 17 / 16 →
        Nc * gStarSq (b0Adj Nc nf) (b1Adj Nc nf) =
          16 * Real.pi ^ 2 * (11 - 4 * nf) / (32 * nf - 34)) := by
  rcases b0Adj_b1Adj_closed_form Nc nf with ⟨h0, h1⟩
  have hNc2 : 0 < Nc ^ 2 := sq_pos_of_pos hNc
  constructor
  · rw [h0, h1]
    constructor
    · rintro ⟨ha, hb⟩
      have h1' : 0 < (11 - 4 * nf) / 3 := (mul_pos_iff_of_pos_right hNc).mp ha
      have h2' : (34 - 32 * nf) / 3 < 0 := by nlinarith
      exact ⟨by linarith, by linarith⟩
    · rintro ⟨ha, hb⟩
      exact ⟨mul_pos (by linarith) hNc, mul_neg_of_neg_of_pos (by linarith) hNc2⟩
  · intro hne
    unfold gStarSq
    rw [h0, h1]
    have hden : 32 * nf - 34 ≠ 0 := by intro h; apply hne; linarith
    rw [show (34 - 32 * nf : ℝ) = -(32 * nf - 34) by ring]
    field_simp [hNc.ne', hden]

end BanksZaksFixedPoint

/-! ### 2C. Standard Model & MSSM 1-Loop Beta-Function Signs for Arbitrary `(N_gen, n_H)` -/

section SMAndMSSMBetaSigns

/-- Real-valued 1-loop Standard Model GUT-normalized `U(1)_Y` beta coefficient:
`b_1^{SM}(N_gen, n_H) = -(4/3) N_gen - (1/10) n_H`. -/
def smB1 (N_gen n_H : ℝ) : ℝ := -(4 / 3 : ℝ) * N_gen - (1 / 10 : ℝ) * n_H

/-- Real-valued 1-loop Standard Model `SU(2)_L` beta coefficient:
`b_2^{SM}(N_gen, n_H) = 22/3 - (4/3) N_gen - (1/6) n_H`. -/
def smB2 (N_gen n_H : ℝ) : ℝ := (22 / 3 : ℝ) - (4 / 3 : ℝ) * N_gen - (1 / 6 : ℝ) * n_H

/-- Real-valued 1-loop Standard Model `SU(3)_c` beta coefficient:
`b_3^{SM}(N_gen) = 11 - (4/3) N_gen`. -/
def smB3 (N_gen : ℝ) : ℝ := 11 - (4 / 3 : ℝ) * N_gen

/-- Real-valued 1-loop MSSM GUT-normalized `U(1)_Y` beta coefficient for `N_gen` generations and
`n_Hp` Higgs doublet pairs `(H_u, H_d)`: `b_1^{MSSM} = -2 N_gen - (3/5) n_Hp`. -/
def mssmB1 (N_gen n_Hp : ℝ) : ℝ := -2 * N_gen - (3 / 5 : ℝ) * n_Hp

/-- Real-valued 1-loop MSSM `SU(2)_L` beta coefficient:
`b_2^{MSSM} = 6 - 2 N_gen - n_Hp`. -/
def mssmB2 (N_gen n_Hp : ℝ) : ℝ := 6 - 2 * N_gen - n_Hp

/-- Real-valued 1-loop MSSM `SU(3)_c` beta coefficient:
`b_3^{MSSM} = 9 - 2 N_gen`. -/
def mssmB3 (N_gen : ℝ) : ℝ := 9 - 2 * N_gen

/-- Exact consistency with `BifundamentalAndAnomalyInflow.smBeta1GUT`, `smBeta2`, `smBeta3`. -/
theorem smB_eq_rat_cast (N_gen n_H : ℕ) :
    smB1 (N_gen : ℝ) (n_H : ℝ) = (smBeta1GUT N_gen n_H : ℝ) ∧
      smB2 (N_gen : ℝ) (n_H : ℝ) = (smBeta2 N_gen n_H : ℝ) ∧
      smB3 (N_gen : ℝ) = (smBeta3 N_gen : ℝ) := by
  unfold smB1 smB2 smB3 smBeta1GUT smBeta2 smBeta3
  push_cast
  exact ⟨by ring, by ring, by ring⟩

/-- Exact physical Standard Model (`N_gen = 3, n_H = 1`) 1-loop beta coefficients and hierarchy:
`b_1 = -41/10 < 0 < b_2 = 19/6 < b_3 = 7`. -/
theorem smB_3gen_1higgs_exact :
    smB3 3 = 7 ∧ smB2 3 1 = 19 / 6 ∧ smB1 3 1 = -(41 / 10) ∧
      smB1 3 1 < 0 ∧ 0 < smB2 3 1 ∧ smB2 3 1 < smB3 3 := by
  unfold smB1 smB2 smB3
  norm_num

/-- Universal `U(1)_Y` infrared freedom in the Standard Model for ALL `(N_gen, n_H) ≥ 0`:
`b_1^{SM} < 0 ↔ N_gen > 0 ∨ n_H > 0`. -/
theorem smB1_neg_iff {N_gen n_H : ℝ} (hN : 0 ≤ N_gen) (hH : 0 ≤ n_H) :
    smB1 N_gen n_H < 0 ↔ 0 < N_gen ∨ 0 < n_H := by
  unfold smB1
  constructor
  · intro h
    by_contra hnone
    push Not at hnone
    have hN0 : N_gen = 0 := le_antisymm hnone.1 hN
    have hH0 : n_H = 0 := le_antisymm hnone.2 hH
    rw [hN0, hH0] at h
    norm_num at h
  · rintro (hNpos | hHpos) <;> linarith

/-- Universal `SU(2)_L` asymptotic-freedom boundary in the Standard Model:
`b_2^{SM}(N_gen, n_H) > 0 ↔ 8 N_gen + n_H < 44`, specializing at `n_H = 1` to `N_gen ≤ 5`! -/
theorem smB2_pos_iff (N_gen n_H : ℝ) :
    (0 < smB2 N_gen n_H ↔ 8 * N_gen + n_H < 44) ∧
      (∀ k : ℕ, 0 < smB2 (k : ℝ) 1 ↔ k ≤ 5) := by
  unfold smB2
  refine ⟨⟨fun h => by linarith, fun h => by linarith⟩, fun k => ?_⟩
  constructor
  · intro h
    have hlt : (8 : ℝ) * (k : ℝ) < 43 := by linarith
    have hnat : 8 * k < 43 := by exact_mod_cast hlt
    omega
  · intro hk
    have hle : (k : ℝ) ≤ 5 := by exact_mod_cast hk
    linarith

/-- Universal `SU(3)_c` asymptotic-freedom boundary in the Standard Model:
`b_3^{SM}(N_gen) > 0 ↔ 4 N_gen < 33` (and for `k : ℕ`, `↔ k ≤ 8`). -/
theorem smB3_pos_iff (N_gen : ℝ) :
    (0 < smB3 N_gen ↔ 4 * N_gen < 33) ∧
      (∀ k : ℕ, 0 < smB3 (k : ℝ) ↔ k ≤ 8) := by
  unfold smB3
  refine ⟨⟨fun h => by linarith, fun h => by linarith⟩, fun k => ?_⟩
  constructor
  · intro h
    have hlt : (4 : ℝ) * (k : ℝ) < 33 := by linarith
    have hnat : 4 * k < 33 := by exact_mod_cast hlt
    omega
  · intro hk
    have hle : (k : ℝ) ≤ 8 := by exact_mod_cast hk
    linarith

/-- Universal Standard Model beta-coefficient ordering `b_1 < b_2 < b_3` for ALL `N_gen : ℝ`
and all `0 ≤ n_H < 110`! -/
theorem smB_ordering_universal (N_gen : ℝ) {n_H : ℝ} (h0 : 0 ≤ n_H) (h110 : n_H < 110) :
    smB1 N_gen n_H < smB2 N_gen n_H ∧ smB2 N_gen n_H < smB3 N_gen := by
  unfold smB1 smB2 smB3
  exact ⟨by linarith, by linarith⟩

/-- Exact physical MSSM (`N_gen = 3, n_Hp = 1`) 1-loop beta coefficients and sign flip of `SU(2)`
relative to the SM (`b_2^{MSSM} = -1 < 0 < 19/6 = b_2^{SM}`). -/
theorem mssmB_3gen_1pair_exact :
    mssmB3 3 = 3 ∧ mssmB2 3 1 = -1 ∧ mssmB1 3 1 = -(33 / 5) ∧
      mssmB1 3 1 < mssmB2 3 1 ∧ mssmB2 3 1 < 0 ∧ 0 < mssmB3 3 ∧
      mssmB2 3 1 < 0 ∧ 0 < smB2 3 1 := by
  unfold mssmB1 mssmB2 mssmB3 smB2
  norm_num

/-- Universal MSSM 1-loop beta-function sign characterizations for arbitrary `(N_gen, n_Hp)`. -/
theorem mssmB_signs_general (N_gen n_Hp : ℝ) :
    (0 < mssmB3 N_gen ↔ 2 * N_gen < 9) ∧
      (0 < mssmB2 N_gen n_Hp ↔ 2 * N_gen + n_Hp < 6) ∧
      (0 ≤ N_gen → 0 ≤ n_Hp → (mssmB1 N_gen n_Hp < 0 ↔ 0 < N_gen ∨ 0 < n_Hp)) := by
  unfold mssmB1 mssmB2 mssmB3
  refine ⟨⟨fun h => by linarith, fun h => by linarith⟩,
          ⟨fun h => by linarith, fun h => by linarith⟩,
          fun hN hH => ?_⟩
  constructor
  · intro h
    by_contra hnone
    push Not at hnone
    have hN0 : N_gen = 0 := le_antisymm hnone.1 hN
    have hH0 : n_Hp = 0 := le_antisymm hnone.2 hH
    rw [hN0, hH0] at h; norm_num at h
  · rintro (hNpos | hHpos) <;> linarith

end SMAndMSSMBetaSigns

/-! ### 2D. Higher-Representation (`S₂`, `A₂`) Conformal Windows, Planar Equivalence, & Mass Anomalous Dimension `γ_m^*` Walking Bound (`DeGrand arXiv:1510.05018`) -/

section HigherRepConformalWindowsAndAnomalousDim

/-- 1-loop asymptotic-freedom upper bound for 2-index symmetric (`S₂`) Dirac fermions in `SU(N_c)`:
`n_f^{AF, S₂}(N_c) = 11 N_c / (2 (N_c + 2))`. -/
def nfAFSym2 (Nc : ℝ) : ℝ :=
  11 * Nc / (2 * (Nc + 2))

/-- 2-loop sign-flip lower bound for 2-index symmetric (`S₂`) Dirac fermions in `SU(N_c)`:
`n_f^{BZ, S₂}(N_c) = 34 N_c³ / ((N_c + 2) (16 N_c² + 6 N_c - 12))`. -/
def nfBZSym2 (Nc : ℝ) : ℝ :=
  34 * Nc ^ 3 / ((Nc + 2) * (16 * Nc ^ 2 + 6 * Nc - 12))

/-- 1-loop asymptotic-freedom upper bound for 2-index antisymmetric (`A₂`) Dirac fermions in
`SU(N_c)` (`N_c > 2`): `n_f^{AF, A₂}(N_c) = 11 N_c / (2 (N_c - 2))`. -/
def nfAFAnti2 (Nc : ℝ) : ℝ :=
  11 * Nc / (2 * (Nc - 2))

/-- 2-loop sign-flip lower bound for 2-index antisymmetric (`A₂`) Dirac fermions in `SU(N_c)`
(`N_c > 2`): `n_f^{BZ, A₂}(N_c) = 34 N_c³ / ((N_c - 2) (16 N_c² - 6 N_c - 12))`. -/
def nfBZAnti2 (Nc : ℝ) : ℝ :=
  34 * Nc ^ 3 / ((Nc - 2) * (16 * Nc ^ 2 - 6 * Nc - 12))

/-- Universal 1-loop fermion mass anomalous dimension `γ_m(g²) = 6 C₂(R) g² / (16 π²)`. -/
def gammaMassOneLoop (C2R gsq : ℝ) : ℝ :=
  6 * C2R * gsq / (16 * Real.pi ^ 2)

/-- Fundamental `SU(N_c)` 1-loop mass anomalous dimension evaluated at the Banks–Zaks IR fixed
point `g_*²(N_c, n_f)`: `γ_m^*(N_c, n_f) = gammaMassOneLoop (c2Fund N_c) (gStarSqFund N_c n_f)`. -/
def gammaMassBZFund (Nc nf : ℝ) : ℝ :=
  gammaMassOneLoop (c2Fund Nc) (gStarSqFund Nc nf)

/-- Exact Schwinger–Dyson chiral-symmetry-breaking / walking threshold `γ_m^* = 1` in the
1-loop-`γ_m` / 2-loop-`β` approximation:
`n_f^{SD}(N_c) = N_c (67 N_c² - 33) / (19 N_c² - 9)`. -/
def nfSD (Nc : ℝ) : ℝ :=
  Nc * (67 * Nc ^ 2 - 33) / (19 * Nc ^ 2 - 9)

/-- Exact `SU(2)`, `SU(3)` sextet (`S₂`), and `SU(4)` antisymmetric (`A₂`) conformal-window
benchmarks (`SU(3)` sextet: `n_f^{BZ} = 153/125 < 2 < 33/10 = n_f^{AF}`). -/
theorem higher_rep_benchmarks :
    nfAFSym2 2 = 11 / 4 ∧ nfBZSym2 2 = 17 / 16 ∧
      nfAFSym2 3 = 33 / 10 ∧ nfBZSym2 3 = 153 / 125 ∧
      nfAFAnti2 3 = 33 / 2 ∧ nfBZAnti2 3 = 153 / 19 ∧
      nfAFAnti2 4 = 11 ∧ nfBZAnti2 4 = 272 / 55 := by
  unfold nfAFSym2 nfBZSym2 nfAFAnti2 nfBZAnti2
  norm_num

/-- Exact 1-loop sign characterization for 2-index symmetric (`S₂`) fermions (`N_c > 0`):
`0 < b₀^{S₂}(N_c, n_f) ↔ n_f < nfAFSym2 N_c`. -/
theorem b0Sym2_pos_iff {Nc : ℝ} (hNc : 0 < Nc) (nf : ℝ) :
    0 < b0Sym2 Nc nf ↔ nf < nfAFSym2 Nc := by
  rw [(b0Sym2_b1Sym2_closed_form hNc.ne' nf).1]
  unfold nfAFSym2
  have hden : 0 < 2 * (Nc + 2) := by linarith
  rw [lt_div_iff₀ hden]
  constructor <;> intro h <;> linarith

/-- Exact 2-loop sign characterization for 2-index symmetric (`S₂`) fermions (`N_c ≥ 1`):
`0 < b₁^{S₂}(N_c, n_f) ↔ n_f < nfBZSym2 N_c`. -/
theorem b1Sym2_pos_iff {Nc : ℝ} (hNc : 1 ≤ Nc) (nf : ℝ) :
    0 < b1Sym2 Nc nf ↔ nf < nfBZSym2 Nc := by
  have hNcpos : 0 < Nc := by linarith
  rw [(b0Sym2_b1Sym2_closed_form hNcpos.ne' nf).2.1]
  unfold nfBZSym2
  have hq : 0 < 16 * Nc ^ 2 + 6 * Nc - 12 := by nlinarith
  have hden : 0 < (Nc + 2) * (16 * Nc ^ 2 + 6 * Nc - 12) := mul_pos (by linarith) hq
  have hfac : 0 < (Nc + 2) * ((16 * Nc ^ 2 + 6 * Nc - 12) / (3 * Nc)) :=
    mul_pos (by linarith) (div_pos hq (by positivity))
  rw [lt_div_iff₀ hden]
  have hmul : (34 / 3 : ℝ) * Nc ^ 2 * (3 * Nc) = 34 * Nc ^ 3 := by ring
  have hsub :
      0 < (34 / 3 : ℝ) * Nc ^ 2 - nf * (Nc + 2) * ((16 * Nc ^ 2 + 6 * Nc - 12) / (3 * Nc)) ↔
        0 < ((34 / 3 : ℝ) * Nc ^ 2 - nf * (Nc + 2) * ((16 * Nc ^ 2 + 6 * Nc - 12) / (3 * Nc))) *
          (3 * Nc) := by
    exact (mul_pos_iff_of_pos_right (by positivity : (0 : ℝ) < 3 * Nc)).symm
  rw [hsub]
  have hexp :
      ((34 / 3 : ℝ) * Nc ^ 2 - nf * (Nc + 2) * ((16 * Nc ^ 2 + 6 * Nc - 12) / (3 * Nc))) *
          (3 * Nc) =
        34 * Nc ^ 3 - nf * ((Nc + 2) * (16 * Nc ^ 2 + 6 * Nc - 12)) := by
    field_simp [hNcpos.ne']
  rw [hexp]
  constructor <;> intro h <;> linarith

/-- **Universal Positivity & Ordering of the 2-Index Symmetric Conformal Window (`N_c ≥ 2`)**:
for ALL `N_c ≥ 2`, `0 < nfBZSym2 N_c < nfAFSym2 N_c < 11 / 2`! -/
theorem nfBZSym2_pos_and_lt_nfAFSym2 {Nc : ℝ} (hNc : 2 ≤ Nc) :
    0 < nfBZSym2 Nc ∧ nfBZSym2 Nc < nfAFSym2 Nc ∧ nfAFSym2 Nc < 11 / 2 := by
  have hq : 0 < 16 * Nc ^ 2 + 6 * Nc - 12 := by nlinarith
  have hd1 : 0 < (Nc + 2) * (16 * Nc ^ 2 + 6 * Nc - 12) := mul_pos (by linarith) hq
  have hd2 : 0 < 2 * (Nc + 2) := by linarith
  refine ⟨div_pos (by positivity) hd1, ?_, ?_⟩
  · unfold nfBZSym2 nfAFSym2
    rw [div_lt_div_iff₀ hd1 hd2]
    have hdiff :
        11 * Nc * ((Nc + 2) * (16 * Nc ^ 2 + 6 * Nc - 12)) -
          34 * Nc ^ 3 * (2 * (Nc + 2)) =
          Nc * (Nc + 2) * (108 * Nc ^ 2 + 66 * Nc - 132) := by ring
    have hpos : 0 < Nc * (Nc + 2) * (108 * Nc ^ 2 + 66 * Nc - 132) :=
      mul_pos (mul_pos (by linarith) (by linarith)) (by nlinarith)
    linarith
  · unfold nfAFSym2
    rw [div_lt_div_iff₀ hd2 (by norm_num : (0 : ℝ) < 2)]
    linarith

/-- **Exact Armoni–Shifman–Veneziano Large-`N_c` Planar-Equivalence Deviations for `S₂` & `A₂`**:
as `N_c → ∞`, BOTH `nfAFSym2(N_c)` and `nfAFAnti2(N_c)` converge to `11 / 2 = 2 * nfAF^{Adj}`
from opposite sides (`nfAFSym2 < 11/2 < nfAFAnti2`), with exact finite-`N_c` deviations
`11 / (N_c + 2)` and `11 / (N_c - 2)`! -/
theorem planar_equivalence_nfAF_sym2_anti2 {Nc : ℝ} (hNc : 2 < Nc) :
    nfAFSym2 Nc = 11 / 2 - 11 / (Nc + 2) ∧
      nfAFAnti2 Nc = 11 / 2 + 11 / (Nc - 2) ∧
      nfAFSym2 Nc < 11 / 2 ∧ 11 / 2 < nfAFAnti2 Nc := by
  have hp : 0 < Nc + 2 := by linarith
  have hm : 0 < Nc - 2 := by linarith
  have h1 : nfAFSym2 Nc = 11 / 2 - 11 / (Nc + 2) := by
    unfold nfAFSym2
    rw [eq_sub_iff_add_eq, div_add_div _ _ (by linarith : 2 * (Nc + 2) ≠ 0) hp.ne',
      div_eq_div_iff (mul_ne_zero (by linarith) hp.ne') (by norm_num)]
    ring
  have h2 : nfAFAnti2 Nc = 11 / 2 + 11 / (Nc - 2) := by
    unfold nfAFAnti2
    rw [div_add_div _ _ (by norm_num : (2 : ℝ) ≠ 0) hm.ne',
      div_eq_div_iff (by linarith : 2 * (Nc - 2) ≠ 0) (mul_ne_zero (by norm_num) hm.ne')]
    ring
  refine ⟨h1, h2, ?_, ?_⟩
  · rw [h1]; have : 0 < 11 / (Nc + 2) := div_pos (by norm_num) hp; linarith
  · rw [h2]; have : 0 < 11 / (Nc - 2) := div_pos (by norm_num) hm; linarith

/-- Exact `SU(3)` sextet (`S₂`) conformal-window membership for `n_f = 2` (the famous minimal
walking technicolor benchmark!): `b₀^{S₂}(3, 2) = 13/3 > 0` and `b₁^{S₂}(3, 2) = -194/3 < 0`! -/
theorem su3_sextet_nf2_in_conformal_window :
    b0Sym2 3 2 = 13 / 3 ∧ b1Sym2 3 2 = -(194 / 3) ∧
      0 < b0Sym2 3 2 ∧ b1Sym2 3 2 < 0 := by
  have h := b0Sym2_b1Sym2_closed_form (Nc := 3) (by norm_num) 2
  rw [h.1, h.2.1]
  norm_num

/-- Exact closed-form Banks–Zaks mass anomalous dimension `γ_m^*(N_c, n_f)` for fundamental
`SU(N_c)` fermions (`N_c ≥ 1`, `n_f ≠ nfBZ N_c`):
`γ_m^*(N_c, n_f) = 3 (N_c² - 1) (11 N_c - 2 n_f) / (n_f (13 N_c² - 3) - 34 N_c³)`! -/
theorem gammaMassBZFund_closed_form {Nc nf : ℝ} (hNc : 1 ≤ Nc) (hne : nf ≠ nfBZ Nc) :
    gammaMassBZFund Nc nf =
      3 * (Nc ^ 2 - 1) * (11 * Nc - 2 * nf) / (nf * (13 * Nc ^ 2 - 3) - 34 * Nc ^ 3) := by
  have hNcpos : 0 < Nc := by linarith
  have hden : 0 < 13 * Nc ^ 2 - 3 := bz_denom_pos hNc
  have hb1_ne : b1Fund Nc nf ≠ 0 := by
    intro h0
    have hpos := (b1Fund_sign_iff_nfBZ hNc nf).1
    have hneg := (b1Fund_sign_iff_nfBZ hNc nf).2.1
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · exact h0.not_gt (hpos.mpr hlt)
    · exact h0.not_lt (hneg.mpr hgt)
  have hden2 : nf * (13 * Nc ^ 2 - 3) - 34 * Nc ^ 3 ≠ 0 := by
    intro h0
    apply hne
    unfold nfBZ
    exact (eq_div_iff hden.ne').mpr (by linarith)
  unfold gammaMassBZFund gammaMassOneLoop c2Fund gStarSqFund gStarSq
  rw [b0Fund_eq_closed_form, b1Fund_eq_closed_form hNcpos.ne']
  have hpi : (16 * Real.pi ^ 2 : ℝ) ≠ 0 := by positivity
  have hb1_eq : (34 / 3 : ℝ) * Nc ^ 2 - nf * ((13 * Nc ^ 2 - 3) / (3 * Nc)) =
      -(nf * (13 * Nc ^ 2 - 3) - 34 * Nc ^ 3) / (3 * Nc) := by
    field_simp [hNcpos.ne']; ring
  rw [hb1_eq]
  field_simp [hNcpos.ne', hpi, hden2]
  ring

/-- **Positivity of the Banks–Zaks Mass Anomalous Dimension** inside the conformal window
(`N_c ≥ 2`, `nfBZ(N_c) < n_f < nfAF(N_c)`): `0 < γ_m^*(N_c, n_f)`! -/
theorem gammaMassBZFund_pos {Nc nf : ℝ} (hNc : 2 ≤ Nc)
    (h1 : nfBZ Nc < nf) (h2 : nf < nfAF Nc) :
    0 < gammaMassBZFund Nc nf := by
  have hgs : 0 < gStarSqFund Nc nf := (gStarSqFund_pos_iff (by linarith) nf).1.mpr ⟨h1, h2⟩
  have hc2 : 0 < c2Fund Nc := by
    unfold c2Fund
    exact div_pos (by nlinarith) (by linarith)
  unfold gammaMassBZFund gammaMassOneLoop
  have hpi : (0 : ℝ) < 16 * Real.pi ^ 2 := by positivity
  positivity

/-- **Strict `N_f`-Antitonicity of `γ_m^*(N_c, n_f)`** across the conformal window:
increasing `n_f` toward `nfAF(N_c)` strictly reduces the IRFP mass anomalous dimension `γ_m^*`! -/
theorem gammaMassBZFund_strictAnti_nf {Nc nf1 nf2 : ℝ} (hNc : 2 ≤ Nc)
    (h1 : nfBZ Nc < nf1) (hlt : nf1 < nf2) (h2 : nf2 < nfAF Nc) :
    gammaMassBZFund Nc nf2 < gammaMassBZFund Nc nf1 := by
  have hgs := (gStarSqFund_strictAnti_nf (by linarith) h1 hlt h2).1
  have hc2 : 0 < c2Fund Nc := div_pos (by nlinarith) (by linarith)
  unfold gammaMassBZFund gammaMassOneLoop
  have hfac : 0 < 6 * c2Fund Nc / (16 * Real.pi ^ 2) := by positivity
  have hrew : ∀ x, 6 * c2Fund Nc * x / (16 * Real.pi ^ 2) =
      (6 * c2Fund Nc / (16 * Real.pi ^ 2)) * x := fun x => by ring
  rw [hrew, hrew]
  exact mul_lt_mul_of_pos_left hgs hfac

/-- Exact `SU(3)` benchmark evaluations of `γ_m^*` and `nfSD`:
`nfSD(3) = 95 / 9`, `γ_m^*(3, 16) = 4 / 151 < 1`, `γ_m^*(3, 12) = 12 / 25 < 1`,
and `γ_m^*(3, 10) = 52 / 37 > 1` (predicting chiral symmetry breaking below `N_f ≈ 10.56`)! -/
theorem su3_gammaMassBZ_and_nfSD_benchmarks :
    nfSD 3 = 95 / 9 ∧
      gammaMassBZFund 3 16 = 4 / 151 ∧
      gammaMassBZFund 3 12 = 12 / 25 ∧
      gammaMassBZFund 3 10 = 52 / 37 ∧
      gammaMassBZFund 3 16 < 1 ∧ gammaMassBZFund 3 12 < 1 ∧ 1 < gammaMassBZFund 3 10 := by
  have h16 := gammaMassBZFund_closed_form (Nc := 3) (nf := 16) (by norm_num)
    (by unfold nfBZ; norm_num)
  have h12 := gammaMassBZFund_closed_form (Nc := 3) (nf := 12) (by norm_num)
    (by unfold nfBZ; norm_num)
  have h10 := gammaMassBZFund_closed_form (Nc := 3) (nf := 10) (by norm_num)
    (by unfold nfBZ; norm_num)
  rw [h16, h12, h10]
  unfold nfSD
  norm_num

/-- **Universal Ordering `nfBZ(N_c) < nfSD(N_c) < nfAF(N_c)` for ALL `N_c ≥ 2`**:
the Schwinger–Dyson walking threshold `γ_m^* = 1` sits strictly INSIDE the 2-loop Banks–Zaks
conformal window for EVERY `SU(N_c)` (`N_c ≥ 2`)! -/
theorem nfSD_strictly_inside_bz_window {Nc : ℝ} (hNc : 2 ≤ Nc) :
    nfBZ Nc < nfSD Nc ∧ nfSD Nc < nfAF Nc := by
  have hd_bz : 0 < 13 * Nc ^ 2 - 3 := bz_denom_pos (by linarith)
  have hd_sd : 0 < 19 * Nc ^ 2 - 9 := by nlinarith
  unfold nfBZ nfSD nfAF
  constructor
  · rw [div_lt_div_iff₀ hd_bz hd_sd]
    have hdiff :
        Nc * (67 * Nc ^ 2 - 33) * (13 * Nc ^ 2 - 3) - 34 * Nc ^ 3 * (19 * Nc ^ 2 - 9) =
          Nc * (Nc ^ 2 - 1) * (225 * Nc ^ 2 - 99) := by ring
    have hpos : 0 < Nc * (Nc ^ 2 - 1) * (225 * Nc ^ 2 - 99) :=
      mul_pos (mul_pos (by linarith) (by nlinarith)) (by nlinarith)
    linarith
  · rw [div_lt_div_iff₀ hd_sd (by norm_num : (0 : ℝ) < 2)]
    have hdiff :
        11 * Nc * (19 * Nc ^ 2 - 9) - Nc * (67 * Nc ^ 2 - 33) * 2 =
          Nc * (75 * Nc ^ 2 - 33) := by ring
    have hpos : 0 < Nc * (75 * Nc ^ 2 - 33) := mul_pos (by linarith) (by nlinarith)
    linarith

/-- **Exact Schwinger–Dyson `γ_m^* = 1` Characterization for ALL `N_c ≥ 2`**:
inside the Banks–Zaks window (`nfBZ(N_c) < n_f < nfAF(N_c)`),
`γ_m^*(N_c, n_f) < 1 ↔ nfSD(N_c) < n_f`, `γ_m^*(N_c, n_f) = 1 ↔ n_f = nfSD(N_c)`, and
`1 < γ_m^*(N_c, n_f) ↔ n_f < nfSD(N_c)`! -/
theorem gammaMassBZFund_lt_one_iff_gt_nfSD {Nc nf : ℝ} (hNc : 2 ≤ Nc)
    (h1 : nfBZ Nc < nf) :
    (gammaMassBZFund Nc nf < 1 ↔ nfSD Nc < nf) ∧
      (gammaMassBZFund Nc nf = 1 ↔ nf = nfSD Nc) ∧
      (1 < gammaMassBZFund Nc nf ↔ nf < nfSD Nc) := by
  have hden_bz : 0 < 13 * Nc ^ 2 - 3 := bz_denom_pos (by linarith)
  have hden_sd : 0 < 19 * Nc ^ 2 - 9 := by nlinarith
  have hpos_den : 0 < nf * (13 * Nc ^ 2 - 3) - 34 * Nc ^ 3 := by
    unfold nfBZ at h1
    have := (div_lt_iff₀ hden_bz).mp h1
    linarith
  rw [gammaMassBZFund_closed_form (by linarith) h1.ne']
  have hident :
      (nf * (13 * Nc ^ 2 - 3) - 34 * Nc ^ 3) - 3 * (Nc ^ 2 - 1) * (11 * Nc - 2 * nf) =
        (19 * Nc ^ 2 - 9) * nf - Nc * (67 * Nc ^ 2 - 33) := by ring
  unfold nfSD
  refine ⟨?_, ?_, ?_⟩
  · rw [div_lt_one hpos_den, div_lt_iff₀ hden_sd]
    constructor <;> intro h <;> linarith
  · rw [div_eq_one_iff_eq hpos_den.ne', eq_div_iff hden_sd.ne']
    constructor <;> intro h <;> linarith
  · rw [one_lt_div hpos_den, lt_div_iff₀ hden_sd]
    constructor <;> intro h <;> linarith

/-- **Exact Large-`N_c` Veneziano Limit of the Walking Threshold `nfSD(N_c) / N_c → 67 / 19`**:
`nfSD(N_c) / N_c = 67 / 19 - 24 / (19 (19 N_c² - 9))`, strictly bounded between `34 / 13` and
`67 / 19 < 11 / 2` for ALL `N_c ≥ 2`! -/
theorem nfSD_div_Nc_veneziano_exact {Nc : ℝ} (hNc : 2 ≤ Nc) :
    nfSD Nc / Nc - 67 / 19 = -(24 / (19 * (19 * Nc ^ 2 - 9))) ∧
      34 / 13 < nfSD Nc / Nc ∧ nfSD Nc / Nc < 67 / 19 ∧ (67 / 19 : ℝ) < 11 / 2 := by
  have hNcpos : 0 < Nc := by linarith
  have hd : 0 < 19 * Nc ^ 2 - 9 := by nlinarith
  have hdiff : nfSD Nc / Nc - 67 / 19 = -(24 / (19 * (19 * Nc ^ 2 - 9))) := by
    unfold nfSD
    have hcancel : Nc * (67 * Nc ^ 2 - 33) / (19 * Nc ^ 2 - 9) / Nc =
        (67 * Nc ^ 2 - 33) / (19 * Nc ^ 2 - 9) := by
      rw [div_div, mul_comm (19 * Nc ^ 2 - 9) Nc, mul_div_mul_left _ _ hNcpos.ne']
    rw [hcancel, eq_neg_iff_add_eq_zero]
    rw [div_sub_div _ _ hd.ne' (by norm_num),
      div_add_div _ _ (mul_ne_zero hd.ne' (by norm_num)) (mul_ne_zero (by norm_num) hd.ne'),
      div_eq_zero_iff]
    left; ring
  have herr_pos : 0 < 24 / (19 * (19 * Nc ^ 2 - 9)) := div_pos (by norm_num) (by linarith)
  have hgt_bz : 34 / 13 < nfSD Nc / Nc := by
    have h1 := (veneziano_ratios_and_exact_error (by linarith : 1 ≤ Nc)).2.2.2
    have h2 : nfBZ Nc / Nc < nfSD Nc / Nc :=
      div_lt_div_of_pos_right (nfSD_strictly_inside_bz_window hNc).1 hNcpos
    linarith
  exact ⟨hdiff, hgt_bz, by linarith, by norm_num⟩

/-- **Exact Quadratic Vanishing & Loop-Factor Cancellation of the IRFP Critical Exponent
`γ_* = β'_{2-loop}(g_*²)`**:
`β'_{2-loop}(g_*²) = -2 b₀² / b₁` (exact cancellation of `(16 π²)²`!), so `γ_*` vanishes
QUADRATICALLY in `b₀` while `g_*²` vanishes LINEARLY in `b₀` as `n_f → nfAF(N_c)⁻`! -/
theorem beta2Loop_irfp_critical_exponent_quadratic (b0 : ℝ) {b1 : ℝ} (hb1 : b1 ≠ 0) :
    beta2LoopDeriv (beta0Phys b0) (beta1Phys b1) (gStarSq b0 b1) =
      -(2 * b0 ^ 2 / b1) := by
  unfold beta2LoopDeriv beta0Phys beta1Phys gStarSq
  have hpi : (16 * Real.pi ^ 2 : ℝ) ≠ 0 := by positivity
  field_simp [hpi, hb1]
  ring

/-- **Exact Ratio of IRFP Critical Slope to Fixed-Point Coupling**:
`β'_{2-loop}(g_*²) / g_*² = 2 β₀ = b₀ / (8 π²)` (independent of `b₁`!)! -/
theorem beta2Loop_irfp_slope_div_gStarSq {b0 b1 : ℝ} (hb0 : b0 ≠ 0) (hb1 : b1 ≠ 0) :
    beta2LoopDeriv (beta0Phys b0) (beta1Phys b1) (gStarSq b0 b1) / gStarSq b0 b1 =
      b0 / (8 * Real.pi ^ 2) := by
  rw [beta2Loop_irfp_critical_exponent_quadratic b0 hb1]
  unfold gStarSq
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp [hb0, hb1, hpi]
  ring

end HigherRepConformalWindowsAndAnomalousDim

end Pillar2BanksZaksConformalWindow

/-! ## Pillar 3: Exact Georgi–Quinn–Weinberg (1974) Multi-Scale Running & Weinberg-Angle Evolution `sin²θ_W(μ)` (Strict Anti-Numerology) -/

section Pillar3GeorgiQuinnWeinbergRunning

/-! ### 3A. Exact 1-Loop RG Running Flow, Semigroup Law, & `N_gen`-Independence -/

section OneLoopRGRunning

/-- Exact 1-loop RG running of inverse fine-structure constant `α⁻¹(t)` as a function of
downward logarithmic RG scale `t = ln(M_G / μ)` (`t > 0` for `μ < M_G`), with asymptotic-freedom
convention `b > 0` (`μ d(α⁻¹)/dμ = +b / (2π)`):
`invAlphaRun invAG b t = invAG - (b / (2π)) * t`. -/
def invAlphaRun (invAG b t : ℝ) : ℝ :=
  invAG - (b / (2 * Real.pi)) * t

/-- Scale-parameterized 1-loop RG running from reference UV/GUT scale `M_G` to scale `μ`:
`α⁻¹(μ) = α⁻¹(M_G) - (b / (2π)) ln(M_G / μ)`. -/
def invAlphaAtScale (invAG b MG μ : ℝ) : ℝ :=
  invAlphaRun invAG b (Real.log (MG / μ))

/-- Exact electromagnetic inverse-coupling projection in GUT hypercharge normalization
(`g₁² = (5/3) g_Y²`, `α_Y⁻¹ = (5/3) α₁⁻¹`):
`α_EM⁻¹ = α₂⁻¹ + (5 / 3) α₁⁻¹`. -/
def invAlphaEM (invA1 invA2 : ℝ) : ℝ :=
  invA2 + (5 / 3 : ℝ) * invA1

/-- Exact 1-loop electromagnetic beta-function coefficient `b_EM = b₂ + (5 / 3) b₁`. -/
def bEM (b1 b2 : ℝ) : ℝ :=
  b2 + (5 / 3 : ℝ) * b1

/-- Exact electroweak mixing parameter `sin²θ_W = α_EM / α₂ = α₂⁻¹ / (α₂⁻¹ + (5/3) α₁⁻¹)`. -/
def sin2ThetaW (invA1 invA2 : ℝ) : ℝ :=
  invA2 / invAlphaEM invA1 invA2

/-- Exact complementary electroweak mixing parameter `cos²θ_W = (5/3) α₁⁻¹ / (α₂⁻¹ + (5/3) α₁⁻¹)`. -/
def cos2ThetaW (invA1 invA2 : ℝ) : ℝ :=
  ((5 / 3 : ℝ) * invA1) / invAlphaEM invA1 invA2

/-- Running `sin²θ_W(t)` starting from unified gauge coupling `α₁⁻¹(0) = α₂⁻¹(0) = invAG` at
`t = 0` (`μ = M_G`). -/
def sin2ThetaWUnified (invAG b1 b2 t : ℝ) : ℝ :=
  sin2ThetaW (invAlphaRun invAG b1 t) (invAlphaRun invAG b2 t)

/-- Exact Georgi–Quinn–Weinberg (1974) unification `B`-ratio:
`B = (b₃ - b₂) / (b₂ - b₁)`. -/
def gqwBRatio (b1 b2 b3 : ℝ) : ℝ :=
  (b3 - b2) / (b2 - b1)

/-- Exact 1-loop pole scale (UV Landau pole for IR-free `b < 0`, IR confinement / dimensional
transmutation scale `Λ_IR` for asymptotically free `b > 0`):
`μ_pole = μ₀ * exp(-2π α₀⁻¹ / b)`. -/
def landauScale (μ0 invA0 b : ℝ) : ℝ :=
  μ0 * Real.exp (-(2 * Real.pi * invA0 / b))

/-- Initial-condition identity: `invAlphaRun invAG b 0 = invAG`. -/
theorem invAlphaRun_zero (invAG b : ℝ) : invAlphaRun invAG b 0 = invAG := by
  unfold invAlphaRun; ring

/-- Exact RG semigroup / additivity law: running by `t₁` then `t₂` equals running by `t₁ + t₂`. -/
theorem invAlphaRun_add (invAG b t1 t2 : ℝ) :
    invAlphaRun (invAlphaRun invAG b t1) b t2 = invAlphaRun invAG b (t1 + t2) := by
  unfold invAlphaRun; ring

/-- Exact identity at the reference scale `μ = M_G > 0`: `invAlphaAtScale invAG b μ μ = invAG`. -/
theorem invAlphaAtScale_self (invAG b : ℝ) {μ : ℝ} (hμ : 0 < μ) :
    invAlphaAtScale invAG b μ μ = invAG := by
  unfold invAlphaAtScale invAlphaRun
  rw [div_self hμ.ne', Real.log_one]
  ring

/-- Exact multi-scale RG transitivity across three arbitrary positive energy scales `μ₁, μ₂, μ₃`:
running `μ₁ → μ₂` then `μ₂ → μ₃` equals direct running `μ₁ → μ₃`! -/
theorem invAlphaAtScale_trans (invAG b : ℝ) {μ1 μ2 μ3 : ℝ}
    (h1 : 0 < μ1) (h2 : 0 < μ2) (h3 : 0 < μ3) :
    invAlphaAtScale (invAlphaAtScale invAG b μ1 μ2) b μ2 μ3 =
      invAlphaAtScale invAG b μ1 μ3 := by
  unfold invAlphaAtScale
  rw [invAlphaRun_add]
  congr 1
  rw [← Real.log_mul (div_pos h1 h2).ne' (div_pos h2 h3).ne']
  congr 1
  field_simp [h2.ne']

/-- Exact derivative with respect to downward RG time `t`:
`d(α⁻¹)/dt = -b / (2π)`. -/
theorem invAlphaRun_hasDerivAt (invAG b t : ℝ) :
    HasDerivAt (invAlphaRun invAG b) (-(b / (2 * Real.pi))) t := by
  unfold invAlphaRun
  have h1 : HasDerivAt (fun x : ℝ => (b / (2 * Real.pi)) * x) (b / (2 * Real.pi)) t := by
    simpa using (hasDerivAt_id t).const_mul (b / (2 * Real.pi))
  simpa using (hasDerivAt_const t invAG).sub h1

/-- Exact physical Callan–Symanzik RG differential equation `μ d(α⁻¹)/dμ = +b / (2π)`:
`HasDerivAt (invAlphaAtScale invAG b MG) (b / (2π μ)) μ` for all `M_G > 0, μ > 0`! -/
theorem invAlphaAtScale_hasDerivAt_mu (invAG b : ℝ) {MG μ : ℝ} (hMG : 0 < MG) (hμ : 0 < μ) :
    HasDerivAt (invAlphaAtScale invAG b MG) (b / (2 * Real.pi * μ)) μ := by
  have hrew : ∀ x > 0, invAlphaAtScale invAG b MG x =
      invAG - (b / (2 * Real.pi)) * Real.log MG + (b / (2 * Real.pi)) * Real.log x := by
    intro x hx
    unfold invAlphaAtScale invAlphaRun
    rw [Real.log_div hMG.ne' hx.ne']
    ring
  have hderiv_rhs : HasDerivAt
      (fun x : ℝ => invAG - (b / (2 * Real.pi)) * Real.log MG + (b / (2 * Real.pi)) * Real.log x)
      ((b / (2 * Real.pi)) * μ⁻¹) μ := by
    have hlog := (Real.hasDerivAt_log hμ.ne').const_mul (b / (2 * Real.pi))
    simpa only [zero_add] using (hasDerivAt_const μ (invAG - (b / (2 * Real.pi)) * Real.log MG)).add hlog
  have heq : (b / (2 * Real.pi)) * μ⁻¹ = b / (2 * Real.pi * μ) := by
    field_simp [Real.pi_ne_zero, hμ.ne']
  rw [heq] at hderiv_rhs
  refine hderiv_rhs.congr_of_eventuallyEq ?_
  filter_upwards [lt_mem_nhds hμ] with x hx
  exact hrew x hx

/-- Exact 1-loop RG direction of flow for `t > 0` (`μ < M_G`):
- Asymptotically free (`b > 0`): `α⁻¹(μ) < α⁻¹(M_G)` (coupling grows toward IR);
- Infrared free (`b < 0`): `α⁻¹(M_G) < α⁻¹(μ)` (coupling weakens toward IR);
- Scale-invariant (`b = 0`): `α⁻¹(μ) = α⁻¹(M_G)`. -/
theorem invAlphaRun_flow_direction (invAG b : ℝ) {t : ℝ} (ht : 0 < t) :
    (0 < b → invAlphaRun invAG b t < invAG) ∧
      (b < 0 → invAG < invAlphaRun invAG b t) ∧
      (b = 0 → invAlphaRun invAG b t = invAG) := by
  unfold invAlphaRun
  have h2pi : 0 < 2 * Real.pi := by positivity
  refine ⟨fun hb => ?_, fun hb => ?_, fun hb => by rw [hb]; ring⟩
  · have hpos : 0 < b / (2 * Real.pi) * t := mul_pos (div_pos hb h2pi) ht
    linarith
  · have hneg : b / (2 * Real.pi) * t < 0 := mul_neg_of_neg_of_pos (div_neg_of_neg_of_pos hb h2pi) ht
    linarith

/-- Exact pairwise running difference formula for arbitrary initial couplings:
`α₁⁻¹(t) - α₂⁻¹(t) = (α₁⁻¹(0) - α₂⁻¹(0)) + ((b₂ - b₁) / (2π)) * t`. -/
theorem invAlphaRun_diff_eq (invA1 invA2 b1 b2 t : ℝ) :
    invAlphaRun invA1 b1 t - invAlphaRun invA2 b2 t =
      (invA1 - invA2) + ((b2 - b1) / (2 * Real.pi)) * t := by
  unfold invAlphaRun; ring

/-- Exact pairwise running difference from a unified coupling `invAG`:
`α₁⁻¹(t) - α₂⁻¹(t) = ((b₂ - b₁) / (2π)) * t` (independent of `invAG`!). -/
theorem invAlphaRun_unified_diff (invAG b1 b2 t : ℝ) :
    invAlphaRun invAG b1 t - invAlphaRun invAG b2 t = ((b2 - b1) / (2 * Real.pi)) * t := by
  rw [invAlphaRun_diff_eq]; ring

/-- Exact IR coupling ordering from unification: if `b₁ < b₂ < b₃` and `t > 0`, then
`α₃⁻¹(t) < α₂⁻¹(t) < α₁⁻¹(t)` (and when `α₃⁻¹(t) > 0`, `α₁(t) < α₂(t) < α₃(t)`!). -/
theorem invAlphaRun_unified_ordering (invAG : ℝ) {b1 b2 b3 t : ℝ}
    (h12 : b1 < b2) (h23 : b2 < b3) (ht : 0 < t) :
    invAlphaRun invAG b3 t < invAlphaRun invAG b2 t ∧
      invAlphaRun invAG b2 t < invAlphaRun invAG b1 t ∧
      (0 < invAlphaRun invAG b3 t →
        (invAlphaRun invAG b1 t)⁻¹ < (invAlphaRun invAG b2 t)⁻¹ ∧
        (invAlphaRun invAG b2 t)⁻¹ < (invAlphaRun invAG b3 t)⁻¹) := by
  have h2pi : 0 < 2 * Real.pi := by positivity
  have d12 : invAlphaRun invAG b1 t - invAlphaRun invAG b2 t = ((b2 - b1) / (2 * Real.pi)) * t :=
    invAlphaRun_unified_diff invAG b1 b2 t
  have d23 : invAlphaRun invAG b2 t - invAlphaRun invAG b3 t = ((b3 - b2) / (2 * Real.pi)) * t :=
    invAlphaRun_unified_diff invAG b2 b3 t
  have hlt2 : invAlphaRun invAG b3 t < invAlphaRun invAG b2 t := by
    have : 0 < (b3 - b2) / (2 * Real.pi) * t := mul_pos (div_pos (by linarith) h2pi) ht
    linarith
  have hlt1 : invAlphaRun invAG b2 t < invAlphaRun invAG b1 t := by
    have : 0 < (b2 - b1) / (2 * Real.pi) * t := mul_pos (div_pos (by linarith) h2pi) ht
    linarith
  refine ⟨hlt2, hlt1, fun h3pos => ?_⟩
  have h2pos : 0 < invAlphaRun invAG b2 t := lt_trans h3pos hlt2
  exact ⟨inv_strictAnti₀ h2pos hlt1, inv_strictAnti₀ h3pos hlt2⟩

/-- **Exact `N_gen`-Independence of ALL Pairwise Standard Model Beta-Function Differences**:
`b₃ - b₂`, `b₂ - b₁`, and `b₃ - b₁` depend ONLY on the Higgs count `n_H`, never on `N_gen`! -/
theorem sm_beta_diffs_Ngen_independent (N_gen n_H : ℝ) :
    smB3 N_gen - smB2 N_gen n_H = 11 / 3 + n_H / 6 ∧
      smB2 N_gen n_H - smB1 N_gen n_H = 22 / 3 - n_H / 15 ∧
      smB3 N_gen - smB1 N_gen n_H = 11 + n_H / 10 := by
  unfold smB1 smB2 smB3
  exact ⟨by ring, by ring, by ring⟩

/-- **Exact `N_gen`-Independence of ALL Pairwise MSSM Beta-Function Differences**:
`b₃ - b₂`, `b₂ - b₁`, and `b₃ - b₁` depend ONLY on the Higgs-pair count `n_Hp`, never on `N_gen`! -/
theorem mssm_beta_diffs_Ngen_independent (N_gen n_Hp : ℝ) :
    mssmB3 N_gen - mssmB2 N_gen n_Hp = 3 + n_Hp ∧
      mssmB2 N_gen n_Hp - mssmB1 N_gen n_Hp = 6 - (2 / 5 : ℝ) * n_Hp ∧
      mssmB3 N_gen - mssmB1 N_gen n_Hp = 9 + (3 / 5 : ℝ) * n_Hp := by
  unfold mssmB1 mssmB2 mssmB3
  exact ⟨by ring, by ring, by ring⟩

/-- **Exact `N_gen`-Independence of ALL Running Inverse-Coupling Differences in the Standard Model**:
for ANY two generation counts `N₁, N₂ : ℝ`, the running differences `α₁⁻¹(μ) - α₂⁻¹(μ)`,
`α₂⁻¹(μ) - α₃⁻¹(μ)`, and `α₁⁻¹(μ) - α₃⁻¹(μ)` from a unified coupling are IDENTICAL! -/
theorem sm_running_diffs_Ngen_independent (invAG n_H N1 N2 t : ℝ) :
    invAlphaRun invAG (smB1 N1 n_H) t - invAlphaRun invAG (smB2 N1 n_H) t =
        invAlphaRun invAG (smB1 N2 n_H) t - invAlphaRun invAG (smB2 N2 n_H) t ∧
      invAlphaRun invAG (smB2 N1 n_H) t - invAlphaRun invAG (smB3 N1) t =
        invAlphaRun invAG (smB2 N2 n_H) t - invAlphaRun invAG (smB3 N2) t ∧
      invAlphaRun invAG (smB1 N1 n_H) t - invAlphaRun invAG (smB3 N1) t =
        invAlphaRun invAG (smB1 N2 n_H) t - invAlphaRun invAG (smB3 N2) t := by
  simp [invAlphaRun_unified_diff, (sm_beta_diffs_Ngen_independent _ _).1,
    (sm_beta_diffs_Ngen_independent _ _).2.1, (sm_beta_diffs_Ngen_independent _ _).2.2]

/-- **Exact `N_gen`-Independence of ALL Running Inverse-Coupling Differences in the MSSM**! -/
theorem mssm_running_diffs_Ngen_independent (invAG n_Hp N1 N2 t : ℝ) :
    invAlphaRun invAG (mssmB1 N1 n_Hp) t - invAlphaRun invAG (mssmB2 N1 n_Hp) t =
        invAlphaRun invAG (mssmB1 N2 n_Hp) t - invAlphaRun invAG (mssmB2 N2 n_Hp) t ∧
      invAlphaRun invAG (mssmB2 N1 n_Hp) t - invAlphaRun invAG (mssmB3 N1) t =
        invAlphaRun invAG (mssmB2 N2 n_Hp) t - invAlphaRun invAG (mssmB3 N2) t ∧
      invAlphaRun invAG (mssmB1 N1 n_Hp) t - invAlphaRun invAG (mssmB3 N1) t =
        invAlphaRun invAG (mssmB1 N2 n_Hp) t - invAlphaRun invAG (mssmB3 N2) t := by
  simp [invAlphaRun_unified_diff, (mssm_beta_diffs_Ngen_independent _ _).1,
    (mssm_beta_diffs_Ngen_independent _ _).2.1, (mssm_beta_diffs_Ngen_independent _ _).2.2]

/-- Exact physical SM (`N_gen = 3, n_H = 1`) and MSSM (`N_gen = 3, n_Hp = 1`) IR ordering
`α₃⁻¹(μ) < α₂⁻¹(μ) < α₁⁻¹(μ)` for ALL `0 < μ < M_G`! -/
theorem sm_and_mssm_unified_ir_hierarchy (invAG : ℝ) {MG μ : ℝ} (hμ : 0 < μ) (hlt : μ < MG) :
    (invAlphaAtScale invAG (smB3 3) MG μ < invAlphaAtScale invAG (smB2 3 1) MG μ ∧
      invAlphaAtScale invAG (smB2 3 1) MG μ < invAlphaAtScale invAG (smB1 3 1) MG μ) ∧
    (invAlphaAtScale invAG (mssmB3 3) MG μ < invAlphaAtScale invAG (mssmB2 3 1) MG μ ∧
      invAlphaAtScale invAG (mssmB2 3 1) MG μ < invAlphaAtScale invAG (mssmB1 3 1) MG μ) := by
  have ht : 0 < Real.log (MG / μ) := Real.log_pos ((one_lt_div hμ).mpr hlt)
  have hsm := invAlphaRun_unified_ordering invAG
    (show smB1 3 1 < smB2 3 1 by unfold smB1 smB2; norm_num)
    (show smB2 3 1 < smB3 3 by unfold smB2 smB3; norm_num) ht
  have hmssm := invAlphaRun_unified_ordering invAG
    (show mssmB1 3 1 < mssmB2 3 1 by unfold mssmB1 mssmB2; norm_num)
    (show mssmB2 3 1 < mssmB3 3 by unfold mssmB2 mssmB3; norm_num) ht
  exact ⟨⟨hsm.1, hsm.2.1⟩, ⟨hmssm.1, hmssm.2.1⟩⟩

end OneLoopRGRunning

/-! ### 3B. Exact Electromagnetic Projection, Weinberg-Angle Running `sin²θ_W(μ)`, & Convexity/Concavity Trichotomy -/

section WeinbergAngleEvolution

/-- Exact trigonometric normalization `sin²θ_W + cos²θ_W = 1` whenever `α_EM⁻¹ ≠ 0`. -/
theorem sin2_add_cos2_eq_one {invA1 invA2 : ℝ} (hEM : invAlphaEM invA1 invA2 ≠ 0) :
    sin2ThetaW invA1 invA2 + cos2ThetaW invA1 invA2 = 1 := by
  unfold sin2ThetaW cos2ThetaW
  rw [← add_div]
  exact div_self hEM

/-- Strict physical unit-interval bounds `0 < sin²θ_W < 1` whenever `α₁⁻¹ > 0` and `α₂⁻¹ > 0`. -/
theorem sin2ThetaW_bounds {invA1 invA2 : ℝ} (h1 : 0 < invA1) (h2 : 0 < invA2) :
    0 < sin2ThetaW invA1 invA2 ∧ sin2ThetaW invA1 invA2 < 1 := by
  unfold sin2ThetaW invAlphaEM
  have hden : 0 < invA2 + (5 / 3 : ℝ) * invA1 := by linarith
  exact ⟨div_pos h2 hden, (div_lt_one hden).mpr (by linarith)⟩

/-- Exact unification values at `α₁⁻¹ = α₂⁻¹ = invAG ≠ 0`:
`α_EM⁻¹ = (8/3) invAG`, `sin²θ_W = 3/8`, and `cos²θ_W = 5/8`! -/
theorem sin2ThetaW_at_unification {invAG : ℝ} (hG : invAG ≠ 0) :
    invAlphaEM invAG invAG = (8 / 3 : ℝ) * invAG ∧
      sin2ThetaW invAG invAG = 3 / 8 ∧
      cos2ThetaW invAG invAG = 5 / 8 := by
  unfold sin2ThetaW cos2ThetaW invAlphaEM
  refine ⟨by ring, ?_, ?_⟩
  · rw [show invAG + (5 / 3 : ℝ) * invAG = (8 / 3 : ℝ) * invAG by ring]
    field_simp [hG]
  · rw [show invAG + (5 / 3 : ℝ) * invAG = (8 / 3 : ℝ) * invAG by ring]
    field_simp [hG]

/-- **Exact Electromagnetic 1-Loop RG Closure**:
`α_EM⁻¹(t) = α₂⁻¹(t) + (5/3) α₁⁻¹(t)` obeys exact 1-loop running with `b_EM = b₂ + (5/3) b₁`! -/
theorem invAlphaEM_running_exact (invA1 invA2 b1 b2 t : ℝ) :
    invAlphaEM (invAlphaRun invA1 b1 t) (invAlphaRun invA2 b2 t) =
      invAlphaRun (invAlphaEM invA1 invA2) (bEM b1 b2) t := by
  unfold invAlphaEM invAlphaRun bEM
  ring

/-- Unified electromagnetic inverse coupling along downward RG time `t`:
`α_EM⁻¹(t) = (8/3) α_G⁻¹ - (b_EM / (2π)) * t`. -/
theorem invAlphaEM_unified_running (invAG b1 b2 t : ℝ) :
    invAlphaEM (invAlphaRun invAG b1 t) (invAlphaRun invAG b2 t) =
      (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t := by
  rw [invAlphaEM_running_exact]
  unfold invAlphaEM invAlphaRun
  ring

/-- Exact QED beta-function coefficient `b_EM = b₂ + (5/3) b₁` in the Standard Model for
arbitrary `(N_gen, n_H)`: `b_EM^{SM} = 22/3 - (32/9) N_gen - (1/3) n_H`, evaluating at `(3, 1)`
to `-11/3 < 0` (IR-free above `M_W`!) vs. `+31/9 > 0` for 1 generation! -/
theorem bEM_sm_exact (N_gen n_H : ℝ) :
    bEM (smB1 N_gen n_H) (smB2 N_gen n_H) = 22 / 3 - (32 / 9 : ℝ) * N_gen - (1 / 3 : ℝ) * n_H ∧
      bEM (smB1 3 1) (smB2 3 1) = -(11 / 3 : ℝ) ∧
      bEM (smB1 1 1) (smB2 1 1) = 31 / 9 := by
  unfold bEM smB1 smB2
  exact ⟨by ring, by norm_num, by norm_num⟩

/-- Exact QED beta-function coefficient `b_EM` in the MSSM for arbitrary `(N_gen, n_Hp)`:
`b_EM^{MSSM} = 6 - (16/3) N_gen - 2 n_Hp`, evaluating at `(3, 1)` to `-12 < 0`! -/
theorem bEM_mssm_exact (N_gen n_Hp : ℝ) :
    bEM (mssmB1 N_gen n_Hp) (mssmB2 N_gen n_Hp) = 6 - (16 / 3 : ℝ) * N_gen - 2 * n_Hp ∧
      bEM (mssmB1 3 1) (mssmB2 3 1) = -12 := by
  unfold bEM mssmB1 mssmB2
  exact ⟨by ring, by norm_num⟩

/-- Exact algebraic shift identity separating `sin²θ_W` from the GUT value `3 / 8`:
`sin²θ_W = 3/8 - (5/8) * (α₁⁻¹ - α₂⁻¹) / α_EM⁻¹`! -/
theorem sin2ThetaW_eq_three_eighths_sub {invA1 invA2 : ℝ} (hEM : invAlphaEM invA1 invA2 ≠ 0) :
    sin2ThetaW invA1 invA2 = 3 / 8 - (5 / 8 : ℝ) * (invA1 - invA2) / invAlphaEM invA1 invA2 := by
  unfold sin2ThetaW
  rw [eq_sub_iff_add_eq, ← add_div, div_eq_iff hEM]
  unfold invAlphaEM
  ring

/-- **Exact Closed-Form Georgi–Quinn–Weinberg Weinberg-Angle Evolution Identity (`t`-Form)**:
from unified `α₁⁻¹(M_G) = α₂⁻¹(M_G) = invAG`, whenever `α_EM⁻¹(t) ≠ 0`,
`sin²θ_W(t) = 3/8 - (5/8) * ((b₂ - b₁) / (2π)) * α_EM(t) * t`! -/
theorem sin2ThetaWUnified_closed_form (invAG b1 b2 t : ℝ)
    (hEM : invAlphaEM (invAlphaRun invAG b1 t) (invAlphaRun invAG b2 t) ≠ 0) :
    sin2ThetaWUnified invAG b1 b2 t =
      3 / 8 - (5 / 8 : ℝ) * ((b2 - b1) / (2 * Real.pi)) *
        (invAlphaEM (invAlphaRun invAG b1 t) (invAlphaRun invAG b2 t))⁻¹ * t := by
  unfold sin2ThetaWUnified
  rw [sin2ThetaW_eq_three_eighths_sub hEM, invAlphaRun_unified_diff]
  ring

/-- **Exact Closed-Form Georgi–Quinn–Weinberg Weinberg-Angle Evolution Identity (`μ`-Scale Form)**:
for unified `α₁(M_G) = α₂(M_G) = α_G`,
`sin²θ_W(μ) = 3/8 - (5/8) * ((b₂ - b₁) / (2π)) * α_EM(μ) * ln(M_G / μ)`! -/
theorem sin2ThetaW_scale_closed_form (invAG b1 b2 MG μ : ℝ)
    (hEM : invAlphaEM (invAlphaAtScale invAG b1 MG μ) (invAlphaAtScale invAG b2 MG μ) ≠ 0) :
    sin2ThetaW (invAlphaAtScale invAG b1 MG μ) (invAlphaAtScale invAG b2 MG μ) =
      3 / 8 - (5 / 8 : ℝ) * ((b2 - b1) / (2 * Real.pi)) *
        (invAlphaEM (invAlphaAtScale invAG b1 MG μ) (invAlphaAtScale invAG b2 MG μ))⁻¹ *
        Real.log (MG / μ) :=
  sin2ThetaWUnified_closed_form invAG b1 b2 (Real.log (MG / μ)) hEM

/-- **Strict Universal Bound `0 < sin²θ_W(μ) < 3 / 8`** for ALL `0 < μ < M_G` whenever
`b₁ < b₂` and `α₂⁻¹(μ) > 0` (automatically implying `α₁⁻¹(μ) > α₂⁻¹(μ) > 0` and `α_EM⁻¹(μ) > 0`)! -/
theorem sin2ThetaW_strict_bounds_below_MG {invAG b1 b2 MG μ : ℝ}
    (hμ : 0 < μ) (hMG : μ < MG) (hb : b1 < b2)
    (hA2 : 0 < invAlphaAtScale invAG b2 MG μ) :
    0 < sin2ThetaW (invAlphaAtScale invAG b1 MG μ) (invAlphaAtScale invAG b2 MG μ) ∧
      sin2ThetaW (invAlphaAtScale invAG b1 MG μ) (invAlphaAtScale invAG b2 MG μ) < 3 / 8 := by
  have ht : 0 < Real.log (MG / μ) := Real.log_pos ((one_lt_div hμ).mpr hMG)
  have hdiff : invAlphaAtScale invAG b1 MG μ - invAlphaAtScale invAG b2 MG μ =
      ((b2 - b1) / (2 * Real.pi)) * Real.log (MG / μ) :=
    invAlphaRun_unified_diff invAG b1 b2 (Real.log (MG / μ))
  have hdiff_pos : 0 < invAlphaAtScale invAG b1 MG μ - invAlphaAtScale invAG b2 MG μ := by
    rw [hdiff]; exact mul_pos (div_pos (by linarith) (by positivity)) ht
  have hA1 : 0 < invAlphaAtScale invAG b1 MG μ := by linarith
  have hEM : 0 < invAlphaEM (invAlphaAtScale invAG b1 MG μ) (invAlphaAtScale invAG b2 MG μ) := by
    unfold invAlphaEM; linarith
  refine ⟨(sin2ThetaW_bounds hA1 hA2).1, ?_⟩
  rw [sin2ThetaW_scale_closed_form invAG b1 b2 MG μ hEM.ne']
  have hshift : 0 < (5 / 8 : ℝ) * ((b2 - b1) / (2 * Real.pi)) *
      (invAlphaEM (invAlphaAtScale invAG b1 MG μ) (invAlphaAtScale invAG b2 MG μ))⁻¹ *
      Real.log (MG / μ) := by
    have h1 : 0 < (b2 - b1) / (2 * Real.pi) := div_pos (by linarith) (by positivity)
    have h2 : 0 < (invAlphaEM (invAlphaAtScale invAG b1 MG μ) (invAlphaAtScale invAG b2 MG μ))⁻¹ :=
      inv_pos.mpr hEM
    positivity
  linarith

/-- Exact first derivative of `sin²θ_W(t)` along downward RG flow `t = ln(M_G / μ)`:
`d(sin²θ_W)/dt = -(5/3) α_G⁻¹ ((b₂ - b₁) / (2π)) / (α_EM⁻¹(t))²`! -/
theorem sin2ThetaWUnified_hasDerivAt (invAG b1 b2 t : ℝ)
    (hD : (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t ≠ 0) :
    HasDerivAt (sin2ThetaWUnified invAG b1 b2)
      (-((5 / 3 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi))) /
        ((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t) ^ 2) t := by
  have hfn : sin2ThetaWUnified invAG b1 b2 =
      fun s => (invAG - (b2 / (2 * Real.pi)) * s) /
        ((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * s) := by
    ext s
    unfold sin2ThetaWUnified sin2ThetaW
    rw [invAlphaEM_unified_running]
    rfl
  rw [hfn]
  have hnum : HasDerivAt (fun s => invAG - (b2 / (2 * Real.pi)) * s)
      (-(b2 / (2 * Real.pi))) t := invAlphaRun_hasDerivAt invAG b2 t
  have hden : HasDerivAt (fun s => (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * s)
      (-(bEM b1 b2 / (2 * Real.pi))) t := invAlphaRun_hasDerivAt ((8 / 3 : ℝ) * invAG) (bEM b1 b2) t
  have hq := hnum.div hden hD
  convert hq using 1
  unfold bEM
  ring

/-- Exact algebraic difference formula for `sin²θ_W(t)` between two RG times `t₁, t₂`:
`sin²θ_W(t₁) - sin²θ_W(t₂) = (5/3) α_G⁻¹ ((b₂ - b₁)/(2π)) (t₂ - t₁) / (D(t₁) D(t₂))`! -/
theorem sin2ThetaWUnified_diff_exact (invAG b1 b2 t1 t2 : ℝ)
    (hD1 : (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t1 ≠ 0)
    (hD2 : (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t2 ≠ 0) :
    sin2ThetaWUnified invAG b1 b2 t1 - sin2ThetaWUnified invAG b1 b2 t2 =
      (5 / 3 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) * (t2 - t1) /
        (((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t1) *
         ((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t2)) := by
  unfold sin2ThetaWUnified sin2ThetaW
  rw [invAlphaEM_unified_running, invAlphaEM_unified_running]
  unfold invAlphaRun
  rw [div_sub_div _ _ hD1 hD2]
  congr 1
  unfold bEM
  ring

/-- **Strict Monotonicity of `sin²θ_W(t)`**:
for `invAG > 0`, `b₁ < b₂`, and `t₁ < t₂` with positive `α_EM⁻¹(t₁), α_EM⁻¹(t₂)`,
`sin²θ_W(t₂) < sin²θ_W(t₁)` (strictly decreasing as energy `μ` drops from `M_G`)! -/
theorem sin2ThetaWUnified_strictAnti_t {invAG b1 b2 t1 t2 : ℝ}
    (hG : 0 < invAG) (hb : b1 < b2) (hlt : t1 < t2)
    (hD1 : 0 < (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t1)
    (hD2 : 0 < (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t2) :
    sin2ThetaWUnified invAG b1 b2 t2 < sin2ThetaWUnified invAG b1 b2 t1 := by
  have hdiff := sin2ThetaWUnified_diff_exact invAG b1 b2 t1 t2 hD1.ne' hD2.ne'
  have hnum : 0 < (5 / 3 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) * (t2 - t1) := by
    have h1 : 0 < (b2 - b1) / (2 * Real.pi) := div_pos (by linarith) (by positivity)
    have h2 : 0 < t2 - t1 := by linarith
    positivity
  have hpos : 0 < sin2ThetaWUnified invAG b1 b2 t1 - sin2ThetaWUnified invAG b1 b2 t2 := by
    rw [hdiff]
    exact div_pos hnum (mul_pos hD1 hD2)
  linarith

/-- Exact second derivative of `sin²θ_W(t)`:
`d²(sin²θ_W)/dt² = -(10/3) α_G⁻¹ ((b₂ - b₁)/(2π)) (b_EM/(2π)) / (α_EM⁻¹(t))³`! -/
theorem sin2ThetaWUnified_second_hasDerivAt (invAG b1 b2 t : ℝ)
    (hD : (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t ≠ 0) :
    HasDerivAt
      (fun s => -((5 / 3 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi))) /
        ((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * s) ^ 2)
      (-((10 / 3 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) * (bEM b1 b2 / (2 * Real.pi))) /
        ((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t) ^ 3) t := by
  set K : ℝ := -((5 / 3 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)))
  set D : ℝ → ℝ := fun s => (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * s
  have hD' : HasDerivAt D (-(bEM b1 b2 / (2 * Real.pi))) t :=
    invAlphaRun_hasDerivAt ((8 / 3 : ℝ) * invAG) (bEM b1 b2) t
  have hDsq : HasDerivAt (fun s => (D s) ^ 2) (2 * (D t) ^ 1 * (-(bEM b1 b2 / (2 * Real.pi)))) t :=
    hD'.pow 2
  have hinv := (hDsq.inv (pow_ne_zero 2 hD)).const_mul K
  have hrew : (fun s => K / (D s) ^ 2) = (fun s => K * ((D s) ^ 2)⁻¹) := by
    ext s; rw [div_eq_mul_inv]
  rw [hrew]
  convert hinv using 1
  dsimp [K, D]
  field_simp [hD]
  ring

/-- **Exact Midpoint Curvature Identity for `sin²θ_W(t)`**:
`(s(t₁) + s(t₂)) / 2 - s((t₁ + t₂) / 2) = -(5/12) α_G⁻¹ ((b₂ - b₁)/(2π)) (b_EM/(2π)) (t₂ - t₁)² / (D(t₁) D(t₂) D((t₁+t₂)/2))`! -/
theorem sin2ThetaWUnified_midpoint_identity (invAG b1 b2 t1 t2 : ℝ)
    (hD1 : (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t1 ≠ 0)
    (hD2 : (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t2 ≠ 0)
    (hDm : (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * ((t1 + t2) / 2) ≠ 0) :
    (sin2ThetaWUnified invAG b1 b2 t1 + sin2ThetaWUnified invAG b1 b2 t2) / 2 -
        sin2ThetaWUnified invAG b1 b2 ((t1 + t2) / 2) =
      -((5 / 12 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) * (bEM b1 b2 / (2 * Real.pi)) *
        (t2 - t1) ^ 2) /
        (((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t1) *
         ((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t2) *
         ((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * ((t1 + t2) / 2))) := by
  have h1 := sin2ThetaWUnified_diff_exact invAG b1 b2 t1 ((t1 + t2) / 2) hD1 hDm
  have h2 := sin2ThetaWUnified_diff_exact invAG b1 b2 ((t1 + t2) / 2) t2 hDm hD2
  have hlhs : (sin2ThetaWUnified invAG b1 b2 t1 + sin2ThetaWUnified invAG b1 b2 t2) / 2 -
      sin2ThetaWUnified invAG b1 b2 ((t1 + t2) / 2) =
      ((sin2ThetaWUnified invAG b1 b2 t1 - sin2ThetaWUnified invAG b1 b2 ((t1 + t2) / 2)) -
       (sin2ThetaWUnified invAG b1 b2 ((t1 + t2) / 2) - sin2ThetaWUnified invAG b1 b2 t2)) / 2 := by
    ring
  rw [hlhs, h1, h2]
  set D1 := (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t1
  set D2 := (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t2
  set Dm := (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * ((t1 + t2) / 2)
  have hDdiff : D2 - D1 = -((bEM b1 b2 / (2 * Real.pi)) * (t2 - t1)) := by
    dsimp [D1, D2]; ring
  rw [div_sub_div _ _ (mul_ne_zero hD1 hDm) (mul_ne_zero hDm hD2), div_div]
  rw [div_eq_div_iff (mul_ne_zero (mul_ne_zero (mul_ne_zero hD1 hDm) (mul_ne_zero hDm hD2)) (by norm_num))
    (mul_ne_zero (mul_ne_zero hD1 hD2) hDm)]
  calc
    ((5 / 3 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) * ((t1 + t2) / 2 - t1) * (Dm * D2) -
        D1 * Dm * ((5 / 3 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) * (t2 - (t1 + t2) / 2))) *
      (D1 * D2 * Dm)
        = (5 / 6 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) * (t2 - t1) * (D2 - D1) *
            (D1 * D2 * Dm ^ 2) := by ring
    _ = -((5 / 12 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) * (bEM b1 b2 / (2 * Real.pi)) *
          (t2 - t1) ^ 2) * (D1 * Dm * (Dm * D2) * 2) := by rw [hDdiff]; ring

/-- **Exact Convexity / Concavity Trichotomy of `sin²θ_W(t)` Controlled by `-sign(b_EM)`**:
for `invAG > 0`, `b₁ < b₂`, `t₁ < t₂`, and positive `α_EM⁻¹` at `t₁, t₂, (t₁ + t₂) / 2`:
- `b_EM < 0 ⟹` **STRICTLY CONVEX** (`s((t₁+t₂)/2) < (s(t₁) + s(t₂)) / 2`) (3-gen SM & MSSM!);
- `0 < b_EM ⟹` **STRICTLY CONCAVE** (`(s(t₁) + s(t₂)) / 2 < s((t₁+t₂)/2)`) (1-gen SM!);
- `b_EM = 0 ⟹` **EXACTLY AFFINE** (`s((t₁+t₂)/2) = (s(t₁) + s(t₂)) / 2`)! -/
theorem sin2ThetaWUnified_convexity_trichotomy {invAG b1 b2 t1 t2 : ℝ}
    (hG : 0 < invAG) (hb : b1 < b2) (hlt : t1 < t2)
    (hD1 : 0 < (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t1)
    (hD2 : 0 < (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t2) :
    (bEM b1 b2 < 0 →
      sin2ThetaWUnified invAG b1 b2 ((t1 + t2) / 2) <
        (sin2ThetaWUnified invAG b1 b2 t1 + sin2ThetaWUnified invAG b1 b2 t2) / 2) ∧
    (0 < bEM b1 b2 →
      (sin2ThetaWUnified invAG b1 b2 t1 + sin2ThetaWUnified invAG b1 b2 t2) / 2 <
        sin2ThetaWUnified invAG b1 b2 ((t1 + t2) / 2)) ∧
    (bEM b1 b2 = 0 →
      sin2ThetaWUnified invAG b1 b2 ((t1 + t2) / 2) =
        (sin2ThetaWUnified invAG b1 b2 t1 + sin2ThetaWUnified invAG b1 b2 t2) / 2) := by
  have hDm : 0 < (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * ((t1 + t2) / 2) := by
    linarith
  have hid := sin2ThetaWUnified_midpoint_identity invAG b1 b2 t1 t2 hD1.ne' hD2.ne' hDm.ne'
  have hden : 0 < ((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t1) *
      ((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t2) *
      ((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * ((t1 + t2) / 2)) :=
    mul_pos (mul_pos hD1 hD2) hDm
  have hfac : 0 < (5 / 12 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) * (t2 - t1) ^ 2 := by
    have h1 : 0 < (b2 - b1) / (2 * Real.pi) := div_pos (by linarith) (by positivity)
    have h2 : 0 < (t2 - t1) ^ 2 := sq_pos_of_pos (by linarith)
    positivity
  refine ⟨fun hneg => ?_, fun hpos => ?_, fun h0 => ?_⟩
  · have hbEM : bEM b1 b2 / (2 * Real.pi) < 0 := div_neg_of_neg_of_pos hneg (by positivity)
    have hnum : 0 < -((5 / 12 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) *
        (bEM b1 b2 / (2 * Real.pi)) * (t2 - t1) ^ 2) := by
      have : (5 / 12 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) *
          (bEM b1 b2 / (2 * Real.pi)) * (t2 - t1) ^ 2 =
          ((5 / 12 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) * (t2 - t1) ^ 2) *
          (bEM b1 b2 / (2 * Real.pi)) := by ring
      rw [this]
      have hneg' := mul_neg_of_pos_of_neg hfac hbEM
      linarith
    have hq := div_pos hnum hden
    linarith
  · have hbEM : 0 < bEM b1 b2 / (2 * Real.pi) := div_pos hpos (by positivity)
    have hnum : -((5 / 12 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) *
        (bEM b1 b2 / (2 * Real.pi)) * (t2 - t1) ^ 2) < 0 := by
      have : (5 / 12 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) *
          (bEM b1 b2 / (2 * Real.pi)) * (t2 - t1) ^ 2 =
          ((5 / 12 : ℝ) * invAG * ((b2 - b1) / (2 * Real.pi)) * (t2 - t1) ^ 2) *
          (bEM b1 b2 / (2 * Real.pi)) := by ring
      rw [this]
      have hpos' := mul_pos hfac hbEM
      linarith
    have hq := div_neg_of_neg_of_pos hnum hden
    linarith
  · rw [h0] at hid
    simp only [zero_div, mul_zero, zero_mul, neg_zero] at hid
    linarith

/-- **Exact Tangent-Line Lower Bound for IR-Free QED (`b_EM < 0`)**:
whenever `invAG > 0`, `b₁ < b₂`, `b_EM < 0`, and `t > 0`, strict convexity of `sin²θ_W(t)`
forces `sin²θ_W(t) > 3/8 - (15/64) ((b₂ - b₁)/(2π)) α_G t`! -/
theorem sin2ThetaWUnified_tangent_lower_bound {invAG b1 b2 t : ℝ}
    (hG : 0 < invAG) (hb : b1 < b2) (hEM : bEM b1 b2 < 0) (ht : 0 < t) :
    3 / 8 - (15 / 64 : ℝ) * ((b2 - b1) / (2 * Real.pi)) * invAG⁻¹ * t <
      sin2ThetaWUnified invAG b1 b2 t := by
  have hDpos : 0 < (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t := by
    have hneg : (bEM b1 b2 / (2 * Real.pi)) * t < 0 :=
      mul_neg_of_neg_of_pos (div_neg_of_neg_of_pos hEM (by positivity)) ht
    linarith
  have hDgt : (8 / 3 : ℝ) * invAG < (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t := by
    have hneg : (bEM b1 b2 / (2 * Real.pi)) * t < 0 :=
      mul_neg_of_neg_of_pos (div_neg_of_neg_of_pos hEM (by positivity)) ht
    linarith
  have hinv_lt : ((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t)⁻¹ <
      ((8 / 3 : ℝ) * invAG)⁻¹ :=
    inv_strictAnti₀ (by positivity) hDgt
  have hcf := sin2ThetaWUnified_closed_form invAG b1 b2 t (by rw [invAlphaEM_unified_running]; exact hDpos.ne')
  rw [hcf, invAlphaEM_unified_running]
  have hfac : 0 < (5 / 8 : ℝ) * ((b2 - b1) / (2 * Real.pi)) * t :=
    mul_pos (mul_pos (by norm_num) (div_pos (by linarith) (by positivity))) ht
  have hcmp : (5 / 8 : ℝ) * ((b2 - b1) / (2 * Real.pi)) *
      ((8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t)⁻¹ * t <
      (5 / 8 : ℝ) * ((b2 - b1) / (2 * Real.pi)) * ((8 / 3 : ℝ) * invAG)⁻¹ * t := by
    have := mul_lt_mul_of_pos_left hinv_lt hfac
    linarith
  have heq : (5 / 8 : ℝ) * ((b2 - b1) / (2 * Real.pi)) * ((8 / 3 : ℝ) * invAG)⁻¹ * t =
      (15 / 64 : ℝ) * ((b2 - b1) / (2 * Real.pi)) * invAG⁻¹ * t := by
    rw [mul_inv]; ring
  linarith

/-- Specialization to the physical 3-generation Standard Model (`N_gen = 3, n_H = 1`):
`sin²θ_W(t)` is strictly decreasing, strictly convex, bounded above by `3/8`, and bounded below
by its GUT tangent line for ALL `t > 0`! -/
theorem sin2ThetaWUnified_sm_3gen_convex_and_bounded {invAG t1 t2 : ℝ}
    (hG : 0 < invAG) (h0 : 0 < t1) (hlt : t1 < t2) :
    sin2ThetaWUnified invAG (smB1 3 1) (smB2 3 1) t2 <
        sin2ThetaWUnified invAG (smB1 3 1) (smB2 3 1) t1 ∧
      sin2ThetaWUnified invAG (smB1 3 1) (smB2 3 1) ((t1 + t2) / 2) <
        (sin2ThetaWUnified invAG (smB1 3 1) (smB2 3 1) t1 +
         sin2ThetaWUnified invAG (smB1 3 1) (smB2 3 1) t2) / 2 ∧
      3 / 8 - (15 / 64 : ℝ) * ((109 / 15 : ℝ) / (2 * Real.pi)) * invAG⁻¹ * t1 <
        sin2ThetaWUnified invAG (smB1 3 1) (smB2 3 1) t1 := by
  have hb : smB1 3 1 < smB2 3 1 := by unfold smB1 smB2; norm_num
  have hEM : bEM (smB1 3 1) (smB2 3 1) < 0 := by
    rw [(bEM_sm_exact 3 1).2.1]; norm_num
  have hD1 : 0 < (8 / 3 : ℝ) * invAG - (bEM (smB1 3 1) (smB2 3 1) / (2 * Real.pi)) * t1 := by
    have : (bEM (smB1 3 1) (smB2 3 1) / (2 * Real.pi)) * t1 < 0 :=
      mul_neg_of_neg_of_pos (div_neg_of_neg_of_pos hEM (by positivity)) h0
    linarith
  have hD2 : 0 < (8 / 3 : ℝ) * invAG - (bEM (smB1 3 1) (smB2 3 1) / (2 * Real.pi)) * t2 := by
    have : (bEM (smB1 3 1) (smB2 3 1) / (2 * Real.pi)) * t2 < 0 :=
      mul_neg_of_neg_of_pos (div_neg_of_neg_of_pos hEM (by positivity)) (lt_trans h0 hlt)
    linarith
  refine ⟨sin2ThetaWUnified_strictAnti_t hG hb hlt hD1 hD2,
          (sin2ThetaWUnified_convexity_trichotomy hG hb hlt hD1 hD2).1 hEM, ?_⟩
  have htan := sin2ThetaWUnified_tangent_lower_bound hG hb hEM h0
  have hdiff : smB2 3 1 - smB1 3 1 = 109 / 15 := by unfold smB1 smB2; norm_num
  rwa [hdiff] at htan

end WeinbergAngleEvolution

/-! ### 3C. Exact GQW Unification `B`-Ratio, Consistency Condition, & Landau-Pole / IR-Pole Theory -/

section GQWUnificationAndLandauPoles

/-- **Exact Georgi–Quinn–Weinberg Unification `B`-Ratio Identity**:
for ANY unified 1-loop trajectory `invAG` and ANY `t ≠ 0` (`μ ≠ M_G`),
`(α₂⁻¹(t) - α₃⁻¹(t)) / (α₁⁻¹(t) - α₂⁻¹(t)) = (b₃ - b₂) / (b₂ - b₁)` identically — eliminating
BOTH `α_G⁻¹` and `ln(M_G / μ)`! -/
theorem gqw_unification_B_ratio_exact (invAG b1 b2 b3 : ℝ) {t : ℝ} (ht : t ≠ 0) :
    (invAlphaRun invAG b2 t - invAlphaRun invAG b3 t) /
        (invAlphaRun invAG b1 t - invAlphaRun invAG b2 t) =
      gqwBRatio b1 b2 b3 := by
  rw [invAlphaRun_unified_diff, invAlphaRun_unified_diff]
  unfold gqwBRatio
  have h2pi : (2 * Real.pi : ℝ) ≠ 0 := by positivity
  field_simp [ht, h2pi]

/-- **Exact 3-Coupling 1-Loop Unification Consistency Theorem**:
for `b₂ ≠ b₁`, three low-energy inverse couplings `(a₁, a₂, a₃)` admit an exact 1-loop
unification point `(invAG, t)` (`invAlphaRun invAG b_i t = a_i` for `i = 1, 2, 3`) IF AND ONLY IF
`(b₂ - b₁) (a₂ - a₃) = (b₃ - b₂) (a₁ - a₂)`! -/
theorem gqw_three_coupling_unification_iff {b1 b2 : ℝ} (hb : b2 - b1 ≠ 0) (b3 a1 a2 a3 : ℝ) :
    (∃ invAG t : ℝ,
      invAlphaRun invAG b1 t = a1 ∧
      invAlphaRun invAG b2 t = a2 ∧
      invAlphaRun invAG b3 t = a3) ↔
    (b2 - b1) * (a2 - a3) = (b3 - b2) * (a1 - a2) := by
  have h2pi : (2 * Real.pi : ℝ) ≠ 0 := by positivity
  constructor
  · rintro ⟨invAG, t, rfl, rfl, rfl⟩
    unfold invAlphaRun; ring
  · intro hcons
    refine ⟨(b2 * a1 - b1 * a2) / (b2 - b1), 2 * Real.pi * (a1 - a2) / (b2 - b1), ?_, ?_, ?_⟩
    · unfold invAlphaRun
      field_simp [hb, h2pi]; ring
    · unfold invAlphaRun
      field_simp [hb, h2pi]; ring
    · unfold invAlphaRun
      have h1 : ((b2 * a1 - b1 * a2) / (b2 - b1) -
          b3 / (2 * Real.pi) * (2 * Real.pi * (a1 - a2) / (b2 - b1))) - a3 =
          ((b2 - b1) * (a2 - a3) - (b3 - b2) * (a1 - a2)) / (b2 - b1) := by
        field_simp [hb, h2pi]; ring
      rw [← sub_eq_zero, h1, hcons, sub_self, zero_div]

/-- Exact reconstruction of `t = ln(M_G / μ)` and `α_G⁻¹` from two running couplings `(a₁, a₂)`
when `b₁ ≠ b₂`! -/
theorem gqw_reconstruct_t_and_invAG {b1 b2 invAG t : ℝ} (hb : b2 - b1 ≠ 0) :
    let a1 := invAlphaRun invAG b1 t
    let a2 := invAlphaRun invAG b2 t
    t = 2 * Real.pi * (a1 - a2) / (b2 - b1) ∧
      invAG = (b2 * a1 - b1 * a2) / (b2 - b1) := by
  dsimp only
  unfold invAlphaRun
  have h2pi : (2 * Real.pi : ℝ) ≠ 0 := by positivity
  constructor
  · field_simp [hb, h2pi]; ring
  · field_simp [hb, h2pi]; ring

/-- **Exact `N_gen`-Independence of the Standard Model GQW `B`-Ratio**:
for ALL `N_gen : ℝ` and `n_H ≠ 110`,
`B_SM(N_gen, n_H) = 5 (22 + n_H) / (2 (110 - n_H))`! -/
theorem gqw_B_sm_Ngen_independent (N_gen : ℝ) {n_H : ℝ} (hnH : n_H ≠ 110) :
    gqwBRatio (smB1 N_gen n_H) (smB2 N_gen n_H) (smB3 N_gen) =
      5 * (22 + n_H) / (2 * (110 - n_H)) := by
  unfold gqwBRatio
  rw [(sm_beta_diffs_Ngen_independent N_gen n_H).1, (sm_beta_diffs_Ngen_independent N_gen n_H).2.1]
  have hne : 110 - n_H ≠ 0 := sub_ne_zero.mpr hnH.symm
  have hne' : (22 / 3 : ℝ) - n_H / 15 ≠ 0 := by intro h; apply hne; linarith
  rw [div_eq_div_iff hne' (mul_ne_zero (by norm_num) hne)]
  ring

/-- **Exact `N_gen`-Independence of the MSSM GQW `B`-Ratio**:
for ALL `N_gen : ℝ` and `n_Hp ≠ 15`,
`B_MSSM(N_gen, n_Hp) = 5 (3 + n_Hp) / (30 - 2 n_Hp)`! -/
theorem gqw_B_mssm_Ngen_independent (N_gen : ℝ) {n_Hp : ℝ} (hnHp : n_Hp ≠ 15) :
    gqwBRatio (mssmB1 N_gen n_Hp) (mssmB2 N_gen n_Hp) (mssmB3 N_gen) =
      5 * (3 + n_Hp) / (30 - 2 * n_Hp) := by
  unfold gqwBRatio
  rw [(mssm_beta_diffs_Ngen_independent N_gen n_Hp).1,
    (mssm_beta_diffs_Ngen_independent N_gen n_Hp).2.1]
  have hne : 30 - 2 * n_Hp ≠ 0 := by intro h; apply hnHp; linarith
  have hne' : (6 : ℝ) - (2 / 5 : ℝ) * n_Hp ≠ 0 := by intro h; apply hnHp; linarith
  rw [div_eq_div_iff hne' hne]
  ring

/-- **Exact GQW `B`-Ratio Comparison (`B_SM = 115 / 218 < 5 / 7 = B_MSSM`, `N_gen`-Independent!)**:
for EVERY generation count `N_gen : ℝ`, `B_SM(N_gen, 1) = 115 / 218`, `B_MSSM(N_gen, 1) = 5 / 7`,
and `B_SM(N_gen, 1) < B_MSSM(N_gen, 1)` strictly! -/
theorem gqw_B_sm_lt_mssm_exact (N_gen : ℝ) :
    gqwBRatio (smB1 N_gen 1) (smB2 N_gen 1) (smB3 N_gen) = 115 / 218 ∧
      gqwBRatio (mssmB1 N_gen 1) (mssmB2 N_gen 1) (mssmB3 N_gen) = 5 / 7 ∧
      gqwBRatio (smB1 N_gen 1) (smB2 N_gen 1) (smB3 N_gen) <
        gqwBRatio (mssmB1 N_gen 1) (mssmB2 N_gen 1) (mssmB3 N_gen) := by
  rw [gqw_B_sm_Ngen_independent N_gen (by norm_num),
    gqw_B_mssm_Ngen_independent N_gen (by norm_num)]
  norm_num

/-- Strict Higgs-count monotonicity of `B_SM(n_H)`: adding extra Higgs doublets (`0 ≤ n₁ < n₂ < 110`)
strictly raises `B_SM`, crossing `5/7` strictly between `n_H = 7` (`145/206 < 5/7`) and `n_H = 8`
(`25/34 > 5/7`)! -/
theorem gqw_B_sm_higgs_monotonicity_and_threshold (N_gen : ℝ) {n1 n2 : ℝ}
    (hlt : n1 < n2) (h2 : n2 < 110) :
    gqwBRatio (smB1 N_gen n1) (smB2 N_gen n1) (smB3 N_gen) <
        gqwBRatio (smB1 N_gen n2) (smB2 N_gen n2) (smB3 N_gen) ∧
      gqwBRatio (smB1 N_gen 7) (smB2 N_gen 7) (smB3 N_gen) < 5 / 7 ∧
      5 / 7 < gqwBRatio (smB1 N_gen 8) (smB2 N_gen 8) (smB3 N_gen) := by
  rw [gqw_B_sm_Ngen_independent N_gen (by linarith),
    gqw_B_sm_Ngen_independent N_gen (by linarith),
    gqw_B_sm_Ngen_independent N_gen (by norm_num),
    gqw_B_sm_Ngen_independent N_gen (by norm_num)]
  have hd1 : 0 < 2 * (110 - n1) := by linarith
  have hd2 : 0 < 2 * (110 - n2) := by linarith
  refine ⟨?_, by norm_num, by norm_num⟩
  rw [div_lt_div_iff₀ hd1 hd2]
  nlinarith

/-- **Exact Georgi–Quinn–Weinberg Master Relation Eliminating `M_G` & `α_G` Simultaneously**:
for ANY unified 1-loop trajectory, `sin²θ_W(t)` is an EXACT linear function of `α_EM(t) / α₃(t)`:
`sin²θ_W(t) = ((b₃ - b₂) + (5/3)(b₂ - b₁) (α₃⁻¹(t) / α_EM⁻¹(t))) / ((8/3) b₃ - b_EM)`! -/
theorem gqw_sin2ThetaW_linear_in_alphaEM_div_alpha3 (invAG b1 b2 b3 t : ℝ)
    (hEM : invAlphaEM (invAlphaRun invAG b1 t) (invAlphaRun invAG b2 t) ≠ 0)
    (hD : (8 / 3 : ℝ) * b3 - bEM b1 b2 ≠ 0) :
    sin2ThetaWUnified invAG b1 b2 t =
      (b3 - b2) / ((8 / 3 : ℝ) * b3 - bEM b1 b2) +
        ((5 / 3 : ℝ) * (b2 - b1) / ((8 / 3 : ℝ) * b3 - bEM b1 b2)) *
          (invAlphaRun invAG b3 t / invAlphaEM (invAlphaRun invAG b1 t) (invAlphaRun invAG b2 t)) := by
  unfold sin2ThetaWUnified sin2ThetaW
  have hEM_eq := invAlphaEM_unified_running invAG b1 b2 t
  rw [hEM_eq] at hEM ⊢
  set EM := (8 / 3 : ℝ) * invAG - (bEM b1 b2 / (2 * Real.pi)) * t
  set D := (8 / 3 : ℝ) * b3 - bEM b1 b2
  have hid : D * invAlphaRun invAG b2 t =
      (b3 - b2) * EM + (5 / 3 : ℝ) * (b2 - b1) * invAlphaRun invAG b3 t := by
    dsimp [D, EM]; unfold invAlphaRun bEM; ring
  have hmul : D * EM ≠ 0 := mul_ne_zero hD hEM
  calc
    invAlphaRun invAG b2 t / EM
        = (D * invAlphaRun invAG b2 t) / (D * EM) := by
          rw [mul_div_mul_left _ _ hD]
    _ = ((b3 - b2) * EM + (5 / 3 : ℝ) * (b2 - b1) * invAlphaRun invAG b3 t) / (D * EM) := by
          rw [hid]
    _ = (b3 - b2) / D + ((5 / 3 : ℝ) * (b2 - b1) / D) * (invAlphaRun invAG b3 t / EM) := by
          rw [add_div, mul_div_mul_right _ _ hEM, div_mul_div_comm]

/-- **Exact `N_gen`-Independent SM and MSSM GQW Master Equations (`sin²θ_W` vs. `α_EM / α₃`)**:
- 1-Higgs SM (for ALL `N_gen : ℝ`): `sin²θ_W(t) = 23/134 + (109/201) (α_EM / α₃)`;
- 1-Pair MSSM (for ALL `N_gen : ℝ`): `sin²θ_W(t) = 1/5 + (7/15) (α_EM / α₃)`! -/
theorem gqw_master_sm_and_mssm_exact (invAG N_gen t : ℝ) :
    (invAlphaEM (invAlphaRun invAG (smB1 N_gen 1) t) (invAlphaRun invAG (smB2 N_gen 1) t) ≠ 0 →
      sin2ThetaWUnified invAG (smB1 N_gen 1) (smB2 N_gen 1) t =
        23 / 134 + (109 / 201 : ℝ) *
          (invAlphaRun invAG (smB3 N_gen) t /
            invAlphaEM (invAlphaRun invAG (smB1 N_gen 1) t) (invAlphaRun invAG (smB2 N_gen 1) t))) ∧
    (invAlphaEM (invAlphaRun invAG (mssmB1 N_gen 1) t) (invAlphaRun invAG (mssmB2 N_gen 1) t) ≠ 0 →
      sin2ThetaWUnified invAG (mssmB1 N_gen 1) (mssmB2 N_gen 1) t =
        1 / 5 + (7 / 15 : ℝ) *
          (invAlphaRun invAG (mssmB3 N_gen) t /
            invAlphaEM (invAlphaRun invAG (mssmB1 N_gen 1) t) (invAlphaRun invAG (mssmB2 N_gen 1) t))) := by
  constructor
  · intro hEM
    have hD : (8 / 3 : ℝ) * smB3 N_gen - bEM (smB1 N_gen 1) (smB2 N_gen 1) = 67 / 3 := by
      unfold smB1 smB2 smB3 bEM; ring
    have h := gqw_sin2ThetaW_linear_in_alphaEM_div_alpha3 invAG (smB1 N_gen 1) (smB2 N_gen 1)
      (smB3 N_gen) t hEM (by rw [hD]; norm_num)
    rw [h, hD, (sm_beta_diffs_Ngen_independent N_gen 1).1,
      (sm_beta_diffs_Ngen_independent N_gen 1).2.1]
    ring
  · intro hEM
    have hD : (8 / 3 : ℝ) * mssmB3 N_gen - bEM (mssmB1 N_gen 1) (mssmB2 N_gen 1) = 20 := by
      unfold mssmB1 mssmB2 mssmB3 bEM; ring
    have h := gqw_sin2ThetaW_linear_in_alphaEM_div_alpha3 invAG (mssmB1 N_gen 1) (mssmB2 N_gen 1)
      (mssmB3 N_gen) t hEM (by rw [hD]; norm_num)
    rw [h, hD, (mssm_beta_diffs_Ngen_independent N_gen 1).1,
      (mssm_beta_diffs_Ngen_independent N_gen 1).2.1]
    ring

/-- Strict positivity of `landauScale μ0 invA0 b` for every `μ₀ > 0`. -/
theorem landauScale_pos {μ0 : ℝ} (hμ0 : 0 < μ0) (invA0 b : ℝ) :
    0 < landauScale μ0 invA0 b :=
  mul_pos hμ0 (Real.exp_pos _)

/-- **Exact Pole Equation**: `invAlphaAtScale invA0 b μ0 (landauScale μ0 invA0 b) = 0`
for EVERY `μ₀ > 0` and `b ≠ 0`! -/
theorem invAlphaAtScale_at_landauScale_zero {μ0 : ℝ} (hμ0 : 0 < μ0) (invA0 : ℝ) {b : ℝ} (hb : b ≠ 0) :
    invAlphaAtScale invA0 b μ0 (landauScale μ0 invA0 b) = 0 := by
  unfold invAlphaAtScale invAlphaRun landauScale
  have hdiv : μ0 / (μ0 * Real.exp (-(2 * Real.pi * invA0 / b))) =
      Real.exp (2 * Real.pi * invA0 / b) := by
    rw [div_mul_eq_div_div, div_self hμ0.ne', one_div, ← Real.exp_neg, neg_neg]
  rw [hdiv, Real.log_exp]
  field_simp [hb, Real.pi_ne_zero]
  ring

/-- **Exact Dimensional-Transmutation Form**:
`α⁻¹(μ) = (b / (2π)) * ln(μ / μ_pole)` for ALL `μ₀ > 0, μ > 0, b ≠ 0`! -/
theorem invAlphaAtScale_eq_log_ratio_landauScale {μ0 μ : ℝ} (hμ0 : 0 < μ0) (hμ : 0 < μ)
    (invA0 : ℝ) {b : ℝ} (hb : b ≠ 0) :
    invAlphaAtScale invA0 b μ0 μ = (b / (2 * Real.pi)) * Real.log (μ / landauScale μ0 invA0 b) := by
  unfold invAlphaAtScale invAlphaRun landauScale
  rw [Real.log_div hμ0.ne' hμ.ne',
    Real.log_div hμ.ne' (mul_pos hμ0 (Real.exp_pos _)).ne',
    Real.log_mul hμ0.ne' (Real.exp_pos _).ne',
    Real.log_exp]
  field_simp [hb, Real.pi_ne_zero]
  ring

/-- **Uniqueness of the 1-Loop Pole Scale**:
for `μ₀ > 0, μ > 0, b ≠ 0`, `α⁻¹(μ) = 0 ↔ μ = landauScale μ0 invA0 b`! -/
theorem invAlphaAtScale_eq_zero_iff_landauScale {μ0 μ : ℝ} (hμ0 : 0 < μ0) (hμ : 0 < μ)
    (invA0 : ℝ) {b : ℝ} (hb : b ≠ 0) :
    invAlphaAtScale invA0 b μ0 μ = 0 ↔ μ = landauScale μ0 invA0 b := by
  rw [invAlphaAtScale_eq_log_ratio_landauScale hμ0 hμ invA0 hb]
  have hb2pi : b / (2 * Real.pi) ≠ 0 := div_ne_zero hb (by positivity)
  have hlp : 0 < landauScale μ0 invA0 b := landauScale_pos hμ0 invA0 b
  constructor
  · intro h
    have hlog0 : Real.log (μ / landauScale μ0 invA0 b) = 0 := (mul_eq_zero.mp h).resolve_left hb2pi
    have hrat1 : μ / landauScale μ0 invA0 b = 1 :=
      Real.log_injOn_pos (Set.mem_Ioi.mpr (div_pos hμ hlp)) (Set.mem_Ioi.mpr one_pos)
        (by rwa [Real.log_one])
    exact (div_eq_one_iff_eq hlp.ne').mp hrat1
  · rintro rfl
    rw [div_self hlp.ne', Real.log_one, mul_zero]

/-- **Exact UV Landau-Pole Theorem for ANY IR-Free Gauge Theory (`b < 0`)**:
given `μ₀ > 0` and `α₀⁻¹ > 0`, the unique Landau pole satisfies `μ_Landau > μ₀ > 0`, and
`α⁻¹(μ) > 0 ↔ μ < μ_Landau` for all `μ > 0`! -/
theorem ir_free_uv_landau_pole_exists {μ0 invA0 b : ℝ}
    (hμ0 : 0 < μ0) (hA0 : 0 < invA0) (hb : b < 0) :
    μ0 < landauScale μ0 invA0 b ∧
      ∀ μ : ℝ, 0 < μ → (0 < invAlphaAtScale invA0 b μ0 μ ↔ μ < landauScale μ0 invA0 b) := by
  have hexp_arg : 0 < -(2 * Real.pi * invA0 / b) := by
    have hneg : 2 * Real.pi * invA0 / b < 0 := div_neg_of_pos_of_neg (by positivity) hb
    linarith
  have hgt : μ0 < landauScale μ0 invA0 b := by
    unfold landauScale
    have h1 : 1 < Real.exp (-(2 * Real.pi * invA0 / b)) := Real.one_lt_exp_iff.mpr hexp_arg
    nlinarith
  refine ⟨hgt, fun μ hμ => ?_⟩
  rw [invAlphaAtScale_eq_log_ratio_landauScale hμ0 hμ invA0 hb.ne]
  have hb2pi : b / (2 * Real.pi) < 0 := div_neg_of_neg_of_pos hb (by positivity)
  have hlp : 0 < landauScale μ0 invA0 b := landauScale_pos hμ0 invA0 b
  constructor
  · intro hpos
    have hlogneg : Real.log (μ / landauScale μ0 invA0 b) < 0 := by nlinarith
    have hlt1 : μ / landauScale μ0 invA0 b < 1 :=
      (Real.log_neg_iff (div_pos hμ hlp)).mp hlogneg
    exact (div_lt_one hlp).mp hlt1
  · intro hlt
    have hlogneg : Real.log (μ / landauScale μ0 invA0 b) < 0 :=
      Real.log_neg (div_pos hμ hlp) ((div_lt_one hlp).mpr hlt)
    exact mul_pos_of_neg_of_neg hb2pi hlogneg

/-- **Exact IR Dimensional-Transmutation / Confinement Scale Theorem for ANY Asymptotically Free
Theory (`b > 0`)**:
given `μ₀ > 0` and `α₀⁻¹ > 0`, the unique pole satisfies `0 < Λ_IR < μ₀`, and `α⁻¹(μ) > 0 ↔
Λ_IR < μ` for ALL `μ > 0` (proving complete absence of any UV Landau pole)! -/
theorem af_ir_confinement_scale_and_no_uv_landau_pole {μ0 invA0 b : ℝ}
    (hμ0 : 0 < μ0) (hA0 : 0 < invA0) (hb : 0 < b) :
    0 < landauScale μ0 invA0 b ∧ landauScale μ0 invA0 b < μ0 ∧
      ∀ μ : ℝ, 0 < μ → (0 < invAlphaAtScale invA0 b μ0 μ ↔ landauScale μ0 invA0 b < μ) := by
  have hexp_arg : -(2 * Real.pi * invA0 / b) < 0 := by
    have hpos : 0 < 2 * Real.pi * invA0 / b := div_pos (by positivity) hb
    linarith
  have hlt : landauScale μ0 invA0 b < μ0 := by
    unfold landauScale
    have h1 : Real.exp (-(2 * Real.pi * invA0 / b)) < 1 := Real.exp_lt_one_iff.mpr hexp_arg
    nlinarith
  refine ⟨landauScale_pos hμ0 invA0 b, hlt, fun μ hμ => ?_⟩
  rw [invAlphaAtScale_eq_log_ratio_landauScale hμ0 hμ invA0 hb.ne']
  have hb2pi : 0 < b / (2 * Real.pi) := div_pos hb (by positivity)
  have hlp : 0 < landauScale μ0 invA0 b := landauScale_pos hμ0 invA0 b
  rw [mul_pos_iff_of_pos_left hb2pi, Real.log_pos_iff (div_pos hμ hlp).le, one_lt_div hlp]

/-- **Exact RG Invariance of the Dimensional-Transmutation / Landau Pole Scale**:
evaluating `landauScale` from ANY intermediate scale `μ₁ > 0` with `α⁻¹(μ₁)` yields the EXACT
same RG-invariant scale `landauScale μ0 invA0 b`! -/
theorem landauScale_rg_invariant {μ0 μ1 : ℝ} (hμ0 : 0 < μ0) (hμ1 : 0 < μ1)
    (invA0 : ℝ) {b : ℝ} (hb : b ≠ 0) :
    landauScale μ1 (invAlphaAtScale invA0 b μ0 μ1) b = landauScale μ0 invA0 b := by
  have hzero : invAlphaAtScale (invAlphaAtScale invA0 b μ0 μ1) b μ1 (landauScale μ0 invA0 b) = 0 := by
    rw [invAlphaAtScale_trans invA0 b hμ0 hμ1 (landauScale_pos hμ0 invA0 b)]
    exact invAlphaAtScale_at_landauScale_zero hμ0 invA0 hb
  exact ((invAlphaAtScale_eq_zero_iff_landauScale hμ1 (landauScale_pos hμ0 invA0 b) _ hb).mp hzero).symm

/-- Direct specialization to Standard Model `U(1)_Y` (any `N_gen > 0` or `n_H > 0`):
every positive coupling at any `μ₀ > 0` encounters a finite UV Landau pole strictly above `μ₀`! -/
theorem sm_u1_landau_pole_exists {μ0 invA0 N_gen n_H : ℝ}
    (hμ0 : 0 < μ0) (hA0 : 0 < invA0) (hN : 0 ≤ N_gen) (hH : 0 ≤ n_H)
    (hmat : 0 < N_gen ∨ 0 < n_H) :
    ∃ μL : ℝ, μ0 < μL ∧ invAlphaAtScale invA0 (smB1 N_gen n_H) μ0 μL = 0 := by
  have hb : smB1 N_gen n_H < 0 := (smB1_neg_iff hN hH).mpr hmat
  exact ⟨landauScale μ0 invA0 (smB1 N_gen n_H),
         (ir_free_uv_landau_pole_exists hμ0 hA0 hb).1,
         invAlphaAtScale_at_landauScale_zero hμ0 invA0 hb.ne⟩

end GQWUnificationAndLandauPoles

end Pillar3GeorgiQuinnWeinbergRunning

/-! ## Pillar 4: Exact `6 × 6` Bifundamental Weak-Isospin Cross-Induction (`d_R, u_R` from `q_L, ℓ_L`) & Hypercharge Cascade Shield Algebra (`B63` / `B66`) -/

section Pillar4CrossInductionAndCascadeShield

/-! ### 4A. Exact `SU(2)` Antisymmetric Tensor `eps2`, Pseudoreality, & `2 ⊗ 2 = 1 ⊕ 3` Character Identity -/

section SU2PseudorealityAndAdjoint

/-- Explicit `2 × 2` antisymmetric `SU(2)`-invariant Levi-Civita tensor `ε₂ = [[0, 1], [-1, 0]]`. -/
def eps2 : Matrix (Fin 2) (Fin 2) ℂ :=
  !![0, 1; -1, 0]

/-- Explicit `3 × 3` adjoint representation matrix `Ad(U)_{ab} = (1/2) Tr(σ_a U σ_b Uᴴ)` on `SU(2)`. -/
def su2AdjointMat (U : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 3) (Fin 3) ℂ :=
  fun a b => (1 / 2 : ℂ) * (pauliMat a * U * pauliMat b * Uᴴ).trace

/-- Exact antisymmetry of `eps2`: `eps2ᵀ = -eps2`. -/
theorem eps2_transpose : eps2ᵀ = -eps2 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [eps2]

/-- Exact skew-Hermiticity of `eps2`: `eps2ᴴ = -eps2`. -/
theorem eps2_conjTranspose : eps2ᴴ = -eps2 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [eps2]

/-- Exact square of `eps2`: `eps2 * eps2 = -1` (`ε₂² = -I₂`). -/
theorem eps2_sq : eps2 * eps2 = -(1 : Matrix (Fin 2) (Fin 2) ℂ) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [eps2, Matrix.mul_apply]

/-- Exact unitarity of `eps2`: `eps2 ∈ U(2)`. -/
theorem eps2_isUnitary : IsUnitary eps2 := by
  constructor
  · rw [eps2_conjTranspose, Matrix.neg_mul, eps2_sq]; ext i j; simp
  · rw [eps2_conjTranspose, Matrix.mul_neg, eps2_sq]; ext i j; simp

/-- Exact determinant `det(eps2) = 1` and tracelessness `Tr(eps2) = 0`. -/
theorem eps2_det_and_trace : eps2.det = 1 ∧ eps2.trace = 0 := by
  constructor
  · simp [eps2, Matrix.det_fin_two]
  · simp [eps2, Matrix.trace, Matrix.diag]

/-- `eps2` belongs to `SU(2)` (`IsSU 2 eps2`). -/
theorem eps2_isSU : IsSU 2 eps2 :=
  ⟨eps2_isUnitary, eps2_det_and_trace.1⟩

/-- Exact Pauli identification: `eps2 = i • σ₂` (`pauliMat 1`). -/
theorem eps2_eq_I_smul_pauli1 : eps2 = Complex.I • pauliMat 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [eps2, pauliMat]

/-- **Universal `2 × 2` Symplectic Determinant Identity (`Aᵀ ε₂ A = (det A) • ε₂`)**:
holds for EVERY `2 × 2` complex matrix `A`! -/
theorem mat2_transpose_mul_eps2_mul (A : Matrix (Fin 2) (Fin 2) ℂ) :
    Aᵀ * eps2 * A = A.det • eps2 := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [eps2, Matrix.mul_apply, Matrix.det_fin_two, Fin.sum_univ_two] <;> ring

/-- **Universal `2 × 2` Right-Transpose Determinant Identity (`A ε₂ Aᵀ = (det A) • ε₂`)**:
holds for EVERY `2 × 2` complex matrix `A`! -/
theorem mat2_mul_eps2_mul_transpose (A : Matrix (Fin 2) (Fin 2) ℂ) :
    A * eps2 * Aᵀ = A.det • eps2 := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [eps2, Matrix.mul_apply, Matrix.det_fin_two, Fin.sum_univ_two] <;> ring

/-- **Exact `SU(2)` Invariance of `eps2`**:
for EVERY `U₂ ∈ SU(2)`, `U₂ᵀ * eps2 * U₂ = eps2` AND `U₂ * eps2 * U₂ᵀ = eps2`! -/
theorem su2_eps2_invariance {U₂ : Matrix (Fin 2) (Fin 2) ℂ} (hU : IsSU 2 U₂) :
    U₂ᵀ * eps2 * U₂ = eps2 ∧ U₂ * eps2 * U₂ᵀ = eps2 := by
  rw [mat2_transpose_mul_eps2_mul, mat2_mul_eps2_mul_transpose, hU.2, one_smul]
  exact ⟨rfl, rfl⟩

/-- Entrywise conjugation identity `(A.map star) * Aᵀ = (A * Aᴴ)ᵀ` for any finite complex matrix. -/
theorem map_star_mul_transpose {n : Type*} [Fintype n] (A : Matrix n n ℂ) :
    A.map star * Aᵀ = (A * Aᴴ)ᵀ := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.map_apply, Matrix.transpose_apply, Matrix.conjTranspose_apply]
  apply Finset.sum_congr rfl
  intro k _
  ring

/-- **Exact `SU(2)` Pseudoreality Theorem (`ε₂ U₂ ε₂ᴴ = U₂*`)**:
for EVERY `U₂ ∈ SU(2)`, conjugating `U₂` by `eps2` yields its entrywise complex conjugate
`U₂.map star`! -/
theorem su2_pseudoreality_conj {U₂ : Matrix (Fin 2) (Fin 2) ℂ} (hU : IsSU 2 U₂) :
    eps2 * U₂ * eps2ᴴ = U₂.map star := by
  have hinv : U₂ᵀ * eps2 * U₂ = eps2 := (su2_eps2_invariance hU).1
  have hleft : U₂.map star * U₂ᵀ = 1 := by
    rw [map_star_mul_transpose, hU.1.2, Matrix.transpose_one]
  have h1 : eps2 * U₂ = U₂.map star * eps2 := by
    calc
      eps2 * U₂ = (U₂.map star * U₂ᵀ) * (eps2 * U₂) := by rw [hleft, Matrix.one_mul]
      _ = U₂.map star * (U₂ᵀ * eps2 * U₂) := by simp [Matrix.mul_assoc]
      _ = U₂.map star * eps2 := by rw [hinv]
  calc
    eps2 * U₂ * eps2ᴴ = U₂.map star * eps2 * eps2ᴴ := by rw [h1]
    _ = U₂.map star * (eps2 * eps2ᴴ) := Matrix.mul_assoc _ _ _
    _ = U₂.map star := by rw [eps2_isUnitary.2, Matrix.mul_one]

/-- **Exact `SU(2)` Pseudoreality Transpose Identity (`(ε₂ U₂ ε₂ᴴ)ᵀ = U₂ᴴ`)**:
for EVERY `U₂ ∈ SU(2)`, transposing `ε₂ U₂ ε₂ᴴ` recovers `U₂ᴴ` identically! -/
theorem su2_pseudoreality_transpose_eq_conjTranspose {U₂ : Matrix (Fin 2) (Fin 2) ℂ} (hU : IsSU 2 U₂) :
    (eps2 * U₂ * eps2ᴴ)ᵀ = U₂ᴴ := by
  rw [su2_pseudoreality_conj hU]
  ext i j
  simp [Matrix.transpose_apply, Matrix.conjTranspose_apply]

/-- **Exact `SU(2)` Adjoint Pseudoreality Identity (`ε₂ U₂ᴴ ε₂ᴴ = U₂ᵀ`)**:
for EVERY `U₂ ∈ SU(2)`, conjugating `U₂ᴴ` by `eps2` yields `U₂ᵀ`! -/
theorem su2_pseudoreality_conjTranspose_conj {U₂ : Matrix (Fin 2) (Fin 2) ℂ} (hU : IsSU 2 U₂) :
    eps2 * U₂ᴴ * eps2ᴴ = U₂ᵀ := by
  have h := su2_pseudoreality_conj (isSU_conjTranspose hU)
  rw [h]
  ext i j
  simp [Matrix.conjTranspose_apply, Matrix.transpose_apply]

/-- **Exact `SU(2)` Entry Parameterization & Reality of the Fundamental Character**:
for EVERY `U₂ ∈ SU(2)`, `U₂ 1 1 = star (U₂ 0 0)`, `U₂ 1 0 = -star (U₂ 0 1)`,
`star (U₂.trace) = U₂.trace`, and `(U₂.trace).im = 0`! -/
theorem su2_entries_and_real_trace {U₂ : Matrix (Fin 2) (Fin 2) ℂ} (hU : IsSU 2 U₂) :
    U₂ 1 1 = star (U₂ 0 0) ∧
      U₂ 1 0 = -star (U₂ 0 1) ∧
      star U₂.trace = U₂.trace ∧
      U₂.trace.im = 0 := by
  have hp := su2_pseudoreality_conj hU
  have h00 := congrFun (congrFun hp 0) 0
  have h01 := congrFun (congrFun hp 0) 1
  simp only [eps2, Matrix.mul_apply, Matrix.conjTranspose_apply, Matrix.map_apply,
    Fin.sum_univ_two, Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one,
    star_zero, star_one, star_neg] at h00 h01
  have e11 : U₂ 1 1 = star (U₂ 0 0) := by linear_combination h00
  have e10 : U₂ 1 0 = -star (U₂ 0 1) := by linear_combination -h01
  have htr : star U₂.trace = U₂.trace := by
    simp only [Matrix.trace, Matrix.diag, Fin.sum_univ_two, star_add, e11, star_star]
    ring
  have him : U₂.trace.im = 0 := by
    have h := congrArg Complex.im htr
    simp only [Complex.star_def, Complex.conj_im] at h
    linarith
  exact ⟨e11, e10, htr, him⟩

/-- **Exact `SU(2)` Pauli Fierz Completeness Identity**:
for ALL `i, j, k, l : Fin 2`,
`(1/2) ∑_{a=0}^2 (σ_a)_{ij} (σ_a)_{kl} = δ_{il} δ_{jk} - (1/2) δ_{ij} δ_{kl}`! -/
theorem pauli_fierz_identity (i j k l : Fin 2) :
    (1 / 2 : ℂ) * ∑ a : Fin 3, pauliMat a i j * pauliMat a k l =
      (if i = l then (1 : ℂ) else 0) * (if j = k then (1 : ℂ) else 0) -
        (1 / 2 : ℂ) * (if i = j then (1 : ℂ) else 0) * (if k = l then (1 : ℂ) else 0) := by
  fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
    simp [Fin.sum_univ_three, pauliMat] <;> ring

/-- Exact trace-Fierz identity for arbitrary `2 × 2` complex matrices `A, B`:
`(1/2) ∑_{a=0}^2 Tr(A σ_a) Tr(σ_a B) = Tr(A B) - (1/2) Tr(A) Tr(B)`. -/
theorem pauli_trace_fierz (A B : Matrix (Fin 2) (Fin 2) ℂ) :
    (1 / 2 : ℂ) * ∑ a : Fin 3, (A * pauliMat a).trace * (pauliMat a * B).trace =
      (A * B).trace - (1 / 2 : ℂ) * A.trace * B.trace := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Fin.sum_univ_two, Fin.sum_univ_three,
    pauliMat, Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one]
  ring_nf
  rw [Complex.I_sq]
  ring

/-- Identity preservation of the explicit `3 × 3` adjoint representation:
`su2AdjointMat 1 = 1` and `Tr(su2AdjointMat 1) = 3`. -/
theorem su2AdjointMat_one :
    su2AdjointMat 1 = 1 ∧ (su2AdjointMat 1).trace = 3 := by
  have h1 : su2AdjointMat 1 = 1 := by
    ext a b
    fin_cases a <;> fin_cases b <;>
      simp [su2AdjointMat, pauliMat, Matrix.trace, Matrix.diag, Matrix.mul_apply, Fin.sum_univ_two] <;>
      norm_num
  refine ⟨h1, ?_⟩
  rw [h1, Matrix.trace_one, Fintype.card_fin]
  norm_num

/-- **Group-Homomorphism Law of the Explicit `3 × 3` Adjoint Representation**:
for ALL unitary `U, V ∈ U(2)`, `su2AdjointMat (U * V) = su2AdjointMat U * su2AdjointMat V`! -/
theorem su2AdjointMat_mul {U V : Matrix (Fin 2) (Fin 2) ℂ} (hU : IsUnitary U) :
    su2AdjointMat (U * V) = su2AdjointMat U * su2AdjointMat V := by
  ext a c
  simp only [su2AdjointMat, Matrix.mul_apply]
  have htrA : (Uᴴ * pauliMat a * U).trace = 0 := by
    rw [Matrix.trace_mul_cycle, hU.2, Matrix.one_mul, pauliMat_trace_zero]
  have hstep : ∀ b : Fin 3,
      (pauliMat a * U * pauliMat b * Uᴴ).trace = ((Uᴴ * pauliMat a * U) * pauliMat b).trace := by
    intro b
    rw [Matrix.trace_mul_comm (pauliMat a * U * pauliMat b) Uᴴ]
    simp only [Matrix.mul_assoc]
  have hstep2 : ∀ b : Fin 3,
      (pauliMat b * V * pauliMat c * Vᴴ).trace = (pauliMat b * (V * pauliMat c * Vᴴ)).trace := by
    intro b
    simp only [Matrix.mul_assoc]
  calc
    (1 / 2 : ℂ) * (pauliMat a * (U * V) * pauliMat c * (U * V)ᴴ).trace
        = (1 / 2 : ℂ) * ((Uᴴ * pauliMat a * U) * (V * pauliMat c * Vᴴ)).trace := by
          rw [Matrix.conjTranspose_mul, ← Matrix.mul_assoc,
            Matrix.trace_mul_comm (pauliMat a * (U * V) * pauliMat c * Vᴴ) Uᴴ]
          simp only [Matrix.mul_assoc]
    _ = (1 / 2 : ℂ) * ((1 / 2 : ℂ) * ∑ b : Fin 3,
          ((Uᴴ * pauliMat a * U) * pauliMat b).trace *
          (pauliMat b * (V * pauliMat c * Vᴴ)).trace) := by
          rw [pauli_trace_fierz, htrA, mul_zero, zero_mul, sub_zero]
    _ = ∑ b : Fin 3,
          (1 / 2 : ℂ) * (pauliMat a * U * pauliMat b * Uᴴ).trace *
          ((1 / 2 : ℂ) * (pauliMat b * V * pauliMat c * Vᴴ).trace) := by
          rw [Finset.mul_sum, Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro b _
          rw [hstep b, hstep2 b]
          ring

/-- **Exact `2 ⊗ 2 = 1 ⊕ 3` Character Identity (`χ₂(U₂)² = 1 + χ₃(U₂)`) for ALL `U₂ ∈ SU(2)`**:
proved directly from the explicit `3 × 3` adjoint matrix `su2AdjointMat U₂`! -/
theorem su2_char_two_tensor_two_eq_one_add_three {U₂ : Matrix (Fin 2) (Fin 2) ℂ} (hU : IsSU 2 U₂) :
    U₂.trace ^ 2 = 1 + (su2AdjointMat U₂).trace := by
  have htr_adj : (su2AdjointMat U₂).trace = U₂.trace * U₂ᴴ.trace - (1 / 2 : ℂ) * (U₂ * U₂ᴴ).trace := by
    simp only [Matrix.trace, Matrix.diag, su2AdjointMat, Matrix.mul_apply,
      Fin.sum_univ_two, Fin.sum_univ_three, pauliMat, Matrix.of_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one]
    ring_nf
    rw [Complex.I_sq]
    ring
  rw [htr_adj, hU.1.2, Matrix.trace_one, Fintype.card_fin]
  have hconj : U₂ᴴ.trace = U₂.trace := by
    rw [Matrix.trace_conjTranspose]
    exact (su2_entries_and_real_trace hU).2.2.1
  rw [hconj]
  norm_num
  ring

end SU2PseudorealityAndAdjoint

/-! ### 4B. Exact Weak-Isospin Cross-Induction Contractions (`d_R : (1, 3)_{-2}` & `u_R : (1, 3)_{+4}`), Local Gauge Covariance, Tong `ℤ_6` Invariance, & Trace-Norm Bounds -/

section WeakIsospinCrossInduction

/-- Exact weak-isospin `2 ⊗ 2̄ → 1` contraction extracting the right-handed down-type quark
channel `d_R : (1, 3)_{-2}` from `q_L : (2, 3)_{+1}` and `L : (2, 1)_{+3}`:
`dRContract W L = Tr_2(W * (Lᴴ ⊗ I_3))`. -/
def dRContract (W : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ)
    (L : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 3) (Fin 3) ℂ :=
  ptraceLeft (W * kronMat Lᴴ (1 : Matrix (Fin 3) (Fin 3) ℂ))

/-- Exact weak-isospin `2 ⊗ 2 → 1` `eps2`-contraction extracting the right-handed up-type quark
channel `u_R : (1, 3)_{+4}` from `q_L : (2, 3)_{+1}` and `L : (2, 1)_{+3}`:
`uRContract W L = Tr_2(W * ((ε₂ L ε₂ᴴ)ᵀ ⊗ I_3))`. -/
def uRContract (W : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ)
    (L : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 3) (Fin 3) ℂ :=
  ptraceLeft (W * kronMat (eps2 * L * eps2ᴴ)ᵀ (1 : Matrix (Fin 3) (Fin 3) ℂ))

/-- Canonical `d_R : (1, 3)_{-2}` color link `z^(-2) • U₃`. -/
def dRLink (z : ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) : Matrix (Fin 3) (Fin 3) ℂ :=
  prodLink (-2) z U₃

/-- Canonical `u_R : (1, 3)_{+4}` color link `z^(+4) • U₃`. -/
def uRLink (z : ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) : Matrix (Fin 3) (Fin 3) ℂ :=
  prodLink 4 z U₃

/-- Canonical `(2, 1)_{+3}` weak doublet link `z^(+3) • U₂` (`H` / charge-conjugate `ℓ_L`). -/
def doubletP3Link (z : ℂ) (U₂ : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 2) (Fin 2) ℂ :=
  prodLink 3 z U₂

/-- Canonical `(2, 1)_{-3}` left-handed lepton doublet link `z^(-3) • U₂` (`ℓ_L`). -/
def doubletM3Link (z : ℂ) (U₂ : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 2) (Fin 2) ℂ :=
  prodLink (-3) z U₂

/-- **Universal Partial-Trace Unitary Conjugation Invariance**:
for ANY unitary `X ∈ U(ι₁)` and ANY `M : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ`,
`ptraceLeft ((X ⊗ I) * M * (Xᴴ ⊗ I)) = ptraceLeft M`! -/
theorem ptraceLeft_conj_kron_one_eq {ι₁ ι₂ : Type*} [Fintype ι₁] [Fintype ι₂]
    [DecidableEq ι₁] [DecidableEq ι₂] {X : Matrix ι₁ ι₁ ℂ} (hX : IsUnitary X)
    (M : Matrix (ι₁ × ι₂) (ι₁ × ι₂) ℂ) :
    ptraceLeft (kronMat X 1 * M * kronMat Xᴴ 1) = ptraceLeft M := by
  ext c d
  simp only [ptraceLeft, Matrix.mul_apply, kronMat_apply, Matrix.one_apply,
    Fintype.sum_prod_type]
  have h1 : ∀ k : ι₁,
      ∑ a : ι₁, ∑ b : ι₂,
          (∑ p : ι₁, ∑ q : ι₂, X k p * (if c = q then (1 : ℂ) else 0) * M (p, q) (a, b)) *
          (Xᴴ a k * (if b = d then (1 : ℂ) else 0)) =
      ∑ a : ι₁, ∑ p : ι₁, (Xᴴ a k * X k p) * M (p, c) (a, d) := by
    intro k
    apply Finset.sum_congr rfl; intro a _
    rw [Finset.sum_eq_single d]
    · simp only [↓reduceIte, mul_one, Finset.sum_mul]
      apply Finset.sum_congr rfl; intro p _
      rw [Finset.sum_eq_single c]
      · simp only [↓reduceIte, mul_one]; ring
      · intro q _ hne; simp [hne.symm]
      · intro h; exact (h (Finset.mem_univ _)).elim
    · intro b _ hne; simp [hne]
    · intro h; exact (h (Finset.mem_univ _)).elim
  simp_rw [h1]
  calc
    ∑ k : ι₁, ∑ a : ι₁, ∑ p : ι₁, Xᴴ a k * X k p * M (p, c) (a, d)
        = ∑ a : ι₁, ∑ p : ι₁, (∑ k : ι₁, Xᴴ a k * X k p) * M (p, c) (a, d) := by
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl; intro a _
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl; intro p _
          rw [Finset.sum_mul]
    _ = ∑ a : ι₁, ∑ p : ι₁, (1 : Matrix ι₁ ι₁ ℂ) a p * M (p, c) (a, d) := by
          apply Finset.sum_congr rfl; intro a _
          apply Finset.sum_congr rfl; intro p _
          have hent := congrFun (congrFun hX.1 a) p
          simp only [Matrix.mul_apply] at hent
          rw [hent]
    _ = ∑ a : ι₁, M (a, c) (a, d) := by
          classical
          apply Finset.sum_congr rfl; intro a _
          rw [Finset.sum_eq_single a]
          · simp
          · intro p _ hne; simp [Ne.symm hne]
          · intro h; exact (h (Finset.mem_univ _)).elim

/-- Exact charge-conjugation equivalence between `(2, 1)_{-3}` (`ℓ_L`) and `(2, 1)_{+3}` (`H`)
for ALL `z ∈ U(1)` and `U₂ ∈ SU(2)`:
`ε₂ * (ℓ_L.map star) * ε₂ᴴ = doubletP3Link z U₂`! -/
theorem doubletP3_eq_chargeConj_doubletM3 {z : ℂ} {U₂ : Matrix (Fin 2) (Fin 2) ℂ}
    (hz : IsUnitMod z) (hU : IsSU 2 U₂) :
    eps2 * (doubletM3Link z U₂).map star * eps2ᴴ = doubletP3Link z U₂ := by
  unfold doubletM3Link doubletP3Link prodLink
  have hmap : (z ^ (-3 : ℤ) • U₂).map star = star (z ^ (-3 : ℤ)) • U₂.map star := by
    ext i j; simp
  have hst : star (z ^ (-3 : ℤ)) = z ^ (3 : ℤ) := by
    rw [star_zpow₀, isUnitMod_star_eq_inv hz, _root_.inv_zpow, ← _root_.zpow_neg, neg_neg]
  rw [hmap, hst, Matrix.mul_smul, Matrix.smul_mul]
  congr 1
  have h1 := su2_pseudoreality_conj hU
  have hsqH : eps2ᴴ * eps2ᴴ = -(1 : Matrix (Fin 2) (Fin 2) ℂ) := by
    rw [eps2_conjTranspose, Matrix.neg_mul, Matrix.mul_neg]
    calc -(-(eps2 * eps2)) = eps2 * eps2 := by ext i j; simp
      _ = -1 := eps2_sq
  calc
    eps2 * U₂.map star * eps2ᴴ = eps2 * (eps2 * U₂ * eps2ᴴ) * eps2ᴴ := by rw [h1]
    _ = (eps2 * eps2) * U₂ * (eps2ᴴ * eps2ᴴ) := by simp only [Matrix.mul_assoc]
    _ = (-1) * U₂ * (-1) := by rw [eps2_sq, hsqH]
    _ = U₂ := by ext i j; simp

/-- **Exact `d_R` Product Factorization (`2 ⊗ 2̄ → 1`)**:
`(z • (U₂ ⊗ U₃)) * ((z³ • U₂)ᴴ ⊗ I₃) = z⁻² • (I₂ ⊗ U₃)` for ALL `z ∈ U(1), U₂ ∈ U(2), U₃`! -/
theorem dR_product_factorization {z : ℂ} {U₂ : Matrix (Fin 2) (Fin 2) ℂ}
    (U₃ : Matrix (Fin 3) (Fin 3) ℂ) (hz : IsUnitMod z) (hU₂ : IsUnitary U₂) :
    bifundLink 1 z U₂ U₃ * kronMat (doubletP3Link z U₂)ᴴ (1 : Matrix (Fin 3) (Fin 3) ℂ) =
      z ^ (-2 : ℤ) • kronMat (1 : Matrix (Fin 2) (Fin 2) ℂ) U₃ := by
  unfold bifundLink doubletP3Link prodLink
  rw [Matrix.conjTranspose_smul, kronMat_smul_left, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
    kronMat_mul, hU₂.2, Matrix.mul_one]
  congr 1
  have hz_ne : z ≠ 0 := isUnitMod_ne_zero hz
  rw [star_zpow₀, isUnitMod_star_eq_inv hz, _root_.inv_zpow, ← _root_.zpow_neg, ← zpow_add₀ hz_ne]
  norm_num

/-- **Exact `d_R : (1, 3)_{-2}` Weak-Isospin Cross-Induction Theorem (`B63`/`B66`)**:
for ALL `z ∈ U(1), U₂ ∈ U(2), U₃`, contracting `q_L : (2, 3)_{+1}` with `(2, 1)_{+3}` extracts
EXACTLY `2 • dRLink z U₃ = 2 • (z⁻² • U₃)` with ZERO bare `d_R` input! -/
theorem dRContract_exact {z : ℂ} {U₂ : Matrix (Fin 2) (Fin 2) ℂ}
    (U₃ : Matrix (Fin 3) (Fin 3) ℂ) (hz : IsUnitMod z) (hU₂ : IsUnitary U₂) :
    dRContract (bifundLink 1 z U₂ U₃) (doubletP3Link z U₂) = (2 : ℂ) • dRLink z U₃ := by
  unfold dRContract dRLink prodLink
  rw [dR_product_factorization U₃ hz hU₂, ptraceLeft_smul, ptraceLeft_kronMat,
    Matrix.trace_one, Fintype.card_fin, smul_smul, smul_smul]
  congr 1
  norm_num; ring

/-- Exact `SU(2)` pseudoreality evaluation on `doubletP3Link z U₂`:
`(ε₂ (z³ U₂) ε₂ᴴ)ᵀ = z³ • U₂ᴴ` for ALL `z : ℂ` and `U₂ ∈ SU(2)`! -/
theorem uR_tilde_doubletP3 (z : ℂ) {U₂ : Matrix (Fin 2) (Fin 2) ℂ} (hU₂ : IsSU 2 U₂) :
    (eps2 * doubletP3Link z U₂ * eps2ᴴ)ᵀ = z ^ (3 : ℤ) • U₂ᴴ := by
  unfold doubletP3Link prodLink
  rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.transpose_smul,
    su2_pseudoreality_transpose_eq_conjTranspose hU₂]

/-- **Exact `u_R` Product Factorization (`2 ⊗ 2 → 1` via `eps2`)**:
`(z • (U₂ ⊗ U₃)) * ((ε₂ (z³ U₂) ε₂ᴴ)ᵀ ⊗ I₃) = z⁺⁴ • (I₂ ⊗ U₃)` for ALL `z ∈ U(1), U₂ ∈ SU(2)`! -/
theorem uR_product_factorization {z : ℂ} {U₂ : Matrix (Fin 2) (Fin 2) ℂ}
    (U₃ : Matrix (Fin 3) (Fin 3) ℂ) (hz : IsUnitMod z) (hU₂ : IsSU 2 U₂) :
    bifundLink 1 z U₂ U₃ *
        kronMat (eps2 * doubletP3Link z U₂ * eps2ᴴ)ᵀ (1 : Matrix (Fin 3) (Fin 3) ℂ) =
      z ^ (4 : ℤ) • kronMat (1 : Matrix (Fin 2) (Fin 2) ℂ) U₃ := by
  rw [uR_tilde_doubletP3 z hU₂]
  unfold bifundLink
  rw [kronMat_smul_left, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
    kronMat_mul, hU₂.1.2, Matrix.mul_one]
  congr 1
  have hz_ne : z ≠ 0 := isUnitMod_ne_zero hz
  rw [← zpow_add₀ hz_ne]
  norm_num

/-- **Exact `u_R : (1, 3)_{+4}` Weak-Isospin Cross-Induction Theorem (`B63`/`B66`)**:
for ALL `z ∈ U(1), U₂ ∈ SU(2), U₃`, the `eps2`-contraction of `q_L : (2, 3)_{+1}` with
`(2, 1)_{+3}` extracts EXACTLY `2 • uRLink z U₃ = 2 • (z⁺⁴ • U₃)` with ZERO bare `u_R` input! -/
theorem uRContract_exact {z : ℂ} {U₂ : Matrix (Fin 2) (Fin 2) ℂ}
    (U₃ : Matrix (Fin 3) (Fin 3) ℂ) (hz : IsUnitMod z) (hU₂ : IsSU 2 U₂) :
    uRContract (bifundLink 1 z U₂ U₃) (doubletP3Link z U₂) = (2 : ℂ) • uRLink z U₃ := by
  unfold uRContract uRLink prodLink
  rw [uR_product_factorization U₃ hz hU₂, ptraceLeft_smul, ptraceLeft_kronMat,
    Matrix.trace_one, Fintype.card_fin, smul_smul, smul_smul]
  congr 1
  norm_num; ring

/-- **Direct Dual Extraction of BOTH `u_R` and `d_R` Directly from `ℓ_L : (2, 1)_{-3}`**:
applying `dRContract` to `(q_L, ℓ_L)` extracts `2 • uRLink z U₃`, while applying `uRContract` to
`(q_L, ℓ_L)` extracts `2 • dRLink z U₃`! -/
theorem cross_induction_direct_from_lL {z : ℂ} {U₂ : Matrix (Fin 2) (Fin 2) ℂ}
    (U₃ : Matrix (Fin 3) (Fin 3) ℂ) (hz : IsUnitMod z) (hU₂ : IsSU 2 U₂) :
    dRContract (bifundLink 1 z U₂ U₃) (doubletM3Link z U₂) = (2 : ℂ) • uRLink z U₃ ∧
      uRContract (bifundLink 1 z U₂ U₃) (doubletM3Link z U₂) = (2 : ℂ) • dRLink z U₃ := by
  have hz_ne : z ≠ 0 := isUnitMod_ne_zero hz
  constructor
  · unfold dRContract bifundLink doubletM3Link uRLink prodLink
    rw [Matrix.conjTranspose_smul, kronMat_smul_left, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
      kronMat_mul, hU₂.1.2, Matrix.mul_one, ptraceLeft_smul, ptraceLeft_kronMat,
      Matrix.trace_one, Fintype.card_fin, smul_smul, smul_smul]
    congr 1
    rw [star_zpow₀, isUnitMod_star_eq_inv hz, _root_.inv_zpow, ← _root_.zpow_neg, neg_neg,
      ← zpow_add₀ hz_ne]
    norm_num; ring
  · unfold uRContract bifundLink doubletM3Link dRLink prodLink
    have htr : (eps2 * (z ^ (-3 : ℤ) • U₂) * eps2ᴴ)ᵀ = z ^ (-3 : ℤ) • U₂ᴴ := by
      rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.transpose_smul,
        su2_pseudoreality_transpose_eq_conjTranspose hU₂]
    rw [htr, kronMat_smul_left, Matrix.smul_mul, Matrix.mul_smul, smul_smul, kronMat_mul,
      hU₂.1.2, Matrix.mul_one, ptraceLeft_smul, ptraceLeft_kronMat, Matrix.trace_one,
      Fintype.card_fin, smul_smul, smul_smul]
    congr 1
    rw [← zpow_add₀ hz_ne]
    norm_num; ring

/-- **Exact Local `U(1) × SU(2) × SU(3)` Gauge Covariance of `dRContract` (Arbitrary `W, L`)**:
under arbitrary local gauge transformations `(g₁, g₂, g₃) ∈ U(1) × U(2) × U(3)`, `SU(2)` cancels
out COMPLETELY and `dRContract W L` transforms purely in the `d_R : (1, 3)_{-2}` representation! -/
theorem dRContract_local_gauge_covariance {V : Type*}
    (g₁ : V → ℂ) (g₂ : V → Matrix (Fin 2) (Fin 2) ℂ) (g₃ : V → Matrix (Fin 3) (Fin 3) ℂ)
    (W : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ) (L : Matrix (Fin 2) (Fin 2) ℂ) (u v : V)
    (h1u : IsUnitMod (g₁ u)) (h1v : IsUnitMod (g₁ v))
    (h2u : IsUnitary (g₂ u)) (h2v : IsUnitary (g₂ v)) :
    dRContract (gaugeLink (bifundGaugeMat 1 g₁ g₂ g₃) W u v)
        (gaugeLink (fun s => prodLink 3 (g₁ s) (g₂ s)) L u v) =
      gaugeLink (fun s => prodLink (-2) (g₁ s) (g₃ s)) (dRContract W L) u v := by
  have h1u_ne : g₁ u ≠ 0 := isUnitMod_ne_zero h1u
  have h1v_ne : g₁ v ≠ 0 := isUnitMod_ne_zero h1v
  unfold dRContract gaugeLink bifundGaugeMat bifundLink prodLink
  have hLadj : ((g₁ u ^ (3 : ℤ) • g₂ u) * L * (g₁ v ^ (3 : ℤ) • g₂ v)ᴴ)ᴴ =
      (g₁ v ^ (3 : ℤ) * star (g₁ u ^ (3 : ℤ))) • (g₂ v * Lᴴ * (g₂ u)ᴴ) := by
    simp only [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
      Matrix.conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, Matrix.mul_assoc,
      StarMul.star_mul, star_star]
    congr 1
    ring
  rw [hLadj, Matrix.conjTranspose_smul, kronMat_conjTranspose, kronMat_smul_left]
  simp only [Matrix.smul_mul, Matrix.mul_smul, smul_smul]
  have hscalar :
      g₁ v ^ (3 : ℤ) * star (g₁ u ^ (3 : ℤ)) * (star (g₁ v ^ (1 : ℤ)) * g₁ u ^ (1 : ℤ)) =
        g₁ u ^ (-2 : ℤ) * star (g₁ v ^ (-2 : ℤ)) := by
    simp only [star_zpow₀, isUnitMod_star_eq_inv h1u, isUnitMod_star_eq_inv h1v,
      _root_.inv_zpow, ← _root_.zpow_neg]
    calc
      g₁ v ^ (3 : ℤ) * g₁ u ^ (-3 : ℤ) * (g₁ v ^ (-1 : ℤ) * g₁ u ^ (1 : ℤ))
          = (g₁ u ^ (1 : ℤ) * g₁ u ^ (-3 : ℤ)) * (g₁ v ^ (3 : ℤ) * g₁ v ^ (-1 : ℤ)) := by ring
      _ = g₁ u ^ (-2 : ℤ) * g₁ v ^ (2 : ℤ) := by
            rw [← zpow_add₀ h1u_ne, ← zpow_add₀ h1v_ne]; norm_num
      _ = g₁ u ^ (-2 : ℤ) * g₁ v ^ (-(-2 : ℤ)) := by norm_num
  have hmat :
      kronMat (g₂ u) (g₃ u) * W * kronMat (g₂ v)ᴴ (g₃ v)ᴴ *
          kronMat (g₂ v * Lᴴ * (g₂ u)ᴴ) 1 =
        kronMat 1 (g₃ u) *
          (kronMat (g₂ u) 1 * (W * kronMat Lᴴ 1) * kronMat (g₂ u)ᴴ 1) *
          kronMat 1 (g₃ v)ᴴ := by
    have hsplit_u : kronMat (g₂ u) (g₃ u) = kronMat 1 (g₃ u) * kronMat (g₂ u) 1 := by
      rw [kronMat_mul, Matrix.one_mul, Matrix.mul_one]
    have hcomm_v : kronMat (g₂ v)ᴴ (g₃ v)ᴴ * kronMat (g₂ v * Lᴴ * (g₂ u)ᴴ) 1 =
        kronMat Lᴴ 1 * kronMat (g₂ u)ᴴ 1 * kronMat 1 (g₃ v)ᴴ := by
      rw [kronMat_mul, kronMat_mul, kronMat_mul, Matrix.mul_one, Matrix.mul_one,
        Matrix.one_mul, Matrix.one_mul]
      congr 1
      calc
        (g₂ v)ᴴ * (g₂ v * Lᴴ * (g₂ u)ᴴ)
            = ((g₂ v)ᴴ * g₂ v) * Lᴴ * (g₂ u)ᴴ := by simp only [Matrix.mul_assoc]
        _ = Lᴴ * (g₂ u)ᴴ := by rw [h2v.1, Matrix.one_mul]
    calc
      kronMat (g₂ u) (g₃ u) * W * kronMat (g₂ v)ᴴ (g₃ v)ᴴ * kronMat (g₂ v * Lᴴ * (g₂ u)ᴴ) 1
          = kronMat (g₂ u) (g₃ u) * W * (kronMat (g₂ v)ᴴ (g₃ v)ᴴ * kronMat (g₂ v * Lᴴ * (g₂ u)ᴴ) 1) := by
            simp only [Matrix.mul_assoc]
      _ = kronMat 1 (g₃ u) * kronMat (g₂ u) 1 * W *
            (kronMat Lᴴ 1 * kronMat (g₂ u)ᴴ 1 * kronMat 1 (g₃ v)ᴴ) := by
            rw [hsplit_u, hcomm_v]
      _ = kronMat 1 (g₃ u) * (kronMat (g₂ u) 1 * (W * kronMat Lᴴ 1) * kronMat (g₂ u)ᴴ 1) *
            kronMat 1 (g₃ v)ᴴ := by simp only [Matrix.mul_assoc]
  rw [hmat, ptraceLeft_smul, (ptraceLeft_mul_one_kron (g₃ v)ᴴ _).2,
    (ptraceLeft_mul_one_kron (g₃ u) _).1, ptraceLeft_conj_kron_one_eq h2u,
    Matrix.conjTranspose_smul, Matrix.mul_smul, smul_smul, hscalar]

/-- **Exact Local `U(1) × SU(2) × SU(3)` Gauge Covariance of `uRContract` (Arbitrary `W, L`)**:
under arbitrary local gauge transformations `(g₁, g₂, g₃) ∈ U(1) × SU(2) × U(3)`, `SU(2)` cancels
out COMPLETELY via `SU(2)` pseudoreality + partial-trace cyclicity, and `uRContract W L`
transforms purely in the `u_R : (1, 3)_{+4}` representation! -/
theorem uRContract_local_gauge_covariance {V : Type*}
    (g₁ : V → ℂ) (g₂ : V → Matrix (Fin 2) (Fin 2) ℂ) (g₃ : V → Matrix (Fin 3) (Fin 3) ℂ)
    (W : Matrix (Fin 2 × Fin 3) (Fin 2 × Fin 3) ℂ) (L : Matrix (Fin 2) (Fin 2) ℂ) (u v : V)
    (h1u : IsUnitMod (g₁ u)) (h1v : IsUnitMod (g₁ v))
    (h2u : IsSU 2 (g₂ u)) (h2v : IsSU 2 (g₂ v)) :
    uRContract (gaugeLink (bifundGaugeMat 1 g₁ g₂ g₃) W u v)
        (gaugeLink (fun s => prodLink 3 (g₁ s) (g₂ s)) L u v) =
      gaugeLink (fun s => prodLink 4 (g₁ s) (g₃ s)) (uRContract W L) u v := by
  have h1u_ne : g₁ u ≠ 0 := isUnitMod_ne_zero h1u
  have h1v_ne : g₁ v ≠ 0 := isUnitMod_ne_zero h1v
  unfold uRContract gaugeLink bifundGaugeMat bifundLink prodLink
  have hLtilde :
      (eps2 * ((g₁ u ^ (3 : ℤ) • g₂ u) * L * (g₁ v ^ (3 : ℤ) • g₂ v)ᴴ) * eps2ᴴ)ᵀ =
        (g₁ u ^ (3 : ℤ) * star (g₁ v ^ (3 : ℤ))) •
          (g₂ v * (eps2 * L * eps2ᴴ)ᵀ * (g₂ u)ᴴ) := by
    have hconj :
        eps2 * (g₂ u * L * (g₂ v)ᴴ) * eps2ᴴ =
          (eps2 * g₂ u * eps2ᴴ) * (eps2 * L * eps2ᴴ) * (eps2 * (g₂ v)ᴴ * eps2ᴴ) := by
      symm
      calc
        (eps2 * g₂ u * eps2ᴴ) * (eps2 * L * eps2ᴴ) * (eps2 * (g₂ v)ᴴ * eps2ᴴ)
            = eps2 * g₂ u * (eps2ᴴ * eps2) * L * (eps2ᴴ * eps2) * (g₂ v)ᴴ * eps2ᴴ := by
              simp only [Matrix.mul_assoc]
        _ = eps2 * (g₂ u * L * (g₂ v)ᴴ) * eps2ᴴ := by
              rw [eps2_isUnitary.1]; simp only [Matrix.mul_one, Matrix.mul_assoc]
    simp only [Matrix.conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
      Matrix.transpose_smul]
    rw [hconj, su2_pseudoreality_conjTranspose_conj h2v, Matrix.transpose_mul,
      Matrix.transpose_mul, Matrix.transpose_transpose,
      su2_pseudoreality_transpose_eq_conjTranspose h2u, ← Matrix.mul_assoc]
    congr 1
    ring
  rw [hLtilde, Matrix.conjTranspose_smul, kronMat_conjTranspose, kronMat_smul_left]
  simp only [Matrix.smul_mul, Matrix.mul_smul, smul_smul]
  have hscalar :
      g₁ u ^ (3 : ℤ) * star (g₁ v ^ (3 : ℤ)) * (star (g₁ v ^ (1 : ℤ)) * g₁ u ^ (1 : ℤ)) =
        g₁ u ^ (4 : ℤ) * star (g₁ v ^ (4 : ℤ)) := by
    simp only [star_zpow₀, isUnitMod_star_eq_inv h1v, _root_.inv_zpow, ← _root_.zpow_neg]
    calc
      g₁ u ^ (3 : ℤ) * g₁ v ^ (-3 : ℤ) * (g₁ v ^ (-1 : ℤ) * g₁ u ^ (1 : ℤ))
          = (g₁ u ^ (3 : ℤ) * g₁ u ^ (1 : ℤ)) * (g₁ v ^ (-3 : ℤ) * g₁ v ^ (-1 : ℤ)) := by ring
      _ = g₁ u ^ (4 : ℤ) * g₁ v ^ (-4 : ℤ) := by
            rw [← zpow_add₀ h1u_ne, ← zpow_add₀ h1v_ne]; norm_num
  have hmat :
      kronMat (g₂ u) (g₃ u) * W * kronMat (g₂ v)ᴴ (g₃ v)ᴴ *
          kronMat (g₂ v * (eps2 * L * eps2ᴴ)ᵀ * (g₂ u)ᴴ) 1 =
        kronMat 1 (g₃ u) *
          (kronMat (g₂ u) 1 * (W * kronMat (eps2 * L * eps2ᴴ)ᵀ 1) * kronMat (g₂ u)ᴴ 1) *
          kronMat 1 (g₃ v)ᴴ := by
    have hsplit_u : kronMat (g₂ u) (g₃ u) = kronMat 1 (g₃ u) * kronMat (g₂ u) 1 := by
      rw [kronMat_mul, Matrix.one_mul, Matrix.mul_one]
    have hcomm_v : kronMat (g₂ v)ᴴ (g₃ v)ᴴ * kronMat (g₂ v * (eps2 * L * eps2ᴴ)ᵀ * (g₂ u)ᴴ) 1 =
        kronMat (eps2 * L * eps2ᴴ)ᵀ 1 * kronMat (g₂ u)ᴴ 1 * kronMat 1 (g₃ v)ᴴ := by
      rw [kronMat_mul, kronMat_mul, kronMat_mul, Matrix.mul_one, Matrix.mul_one,
        Matrix.one_mul, Matrix.one_mul]
      congr 1
      calc
        (g₂ v)ᴴ * (g₂ v * (eps2 * L * eps2ᴴ)ᵀ * (g₂ u)ᴴ)
            = ((g₂ v)ᴴ * g₂ v) * (eps2 * L * eps2ᴴ)ᵀ * (g₂ u)ᴴ := by simp only [Matrix.mul_assoc]
        _ = (eps2 * L * eps2ᴴ)ᵀ * (g₂ u)ᴴ := by rw [h2v.1.1, Matrix.one_mul]
    calc
      kronMat (g₂ u) (g₃ u) * W * kronMat (g₂ v)ᴴ (g₃ v)ᴴ *
          kronMat (g₂ v * (eps2 * L * eps2ᴴ)ᵀ * (g₂ u)ᴴ) 1
          = kronMat (g₂ u) (g₃ u) * W *
              (kronMat (g₂ v)ᴴ (g₃ v)ᴴ * kronMat (g₂ v * (eps2 * L * eps2ᴴ)ᵀ * (g₂ u)ᴴ) 1) := by
            simp only [Matrix.mul_assoc]
      _ = kronMat 1 (g₃ u) * kronMat (g₂ u) 1 * W *
            (kronMat (eps2 * L * eps2ᴴ)ᵀ 1 * kronMat (g₂ u)ᴴ 1 * kronMat 1 (g₃ v)ᴴ) := by
            rw [hsplit_u, hcomm_v]
      _ = kronMat 1 (g₃ u) *
            (kronMat (g₂ u) 1 * (W * kronMat (eps2 * L * eps2ᴴ)ᵀ 1) * kronMat (g₂ u)ᴴ 1) *
            kronMat 1 (g₃ v)ᴴ := by simp only [Matrix.mul_assoc]
  rw [hmat, ptraceLeft_smul, (ptraceLeft_mul_one_kron (g₃ v)ᴴ _).2,
    (ptraceLeft_mul_one_kron (g₃ u) _).1, ptraceLeft_conj_kron_one_eq h2u.1,
    Matrix.conjTranspose_smul, Matrix.mul_smul, smul_smul, hscalar]

/-- Exact Tong `ℤ_6` center invariance of `doubletP3Link : (2, 1)_{+3}`, `dRLink : (1, 3)_{-2}`,
and `uRLink : (1, 3)_{+4}` under `ξ_6^k = (ζ_6^k, (-1)^k I₂, ζ_3^k I₃)` for EVERY `k : ℕ`! -/
theorem doubletP3_dR_uR_xi6_invariant (k : ℕ) (z : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    doubletP3Link ((zetaN 6) ^ k * z) (centerMat 2 ((-1 : ℂ) ^ k) * U₂) = doubletP3Link z U₂ ∧
      dRLink ((zetaN 6) ^ k * z) (centerMat 3 ((zetaN 3) ^ k) * U₃) = dRLink z U₃ ∧
      uRLink ((zetaN 6) ^ k * z) (centerMat 3 ((zetaN 3) ^ k) * U₃) = uRLink z U₃ := by
  have hz6 : zetaN 6 ≠ 0 := isUnitMod_ne_zero (zetaN_isUnitMod 6)
  have h3 : (zetaN 6) ^ (3 : ℤ) = -1 := by simpa [zpow_natCast] using zeta6_cube_eq_neg_one
  have h2 : (zetaN 6) ^ (2 : ℤ) = zetaN 3 := by simpa [zpow_natCast] using zeta6_sq_eq_zeta3
  have h6 : (zetaN 6) ^ (6 : ℤ) = 1 := by simpa [zpow_natCast] using zetaN_pow_N (N := 6) (by omega)
  refine ⟨?_, ?_, ?_⟩
  · unfold doubletP3Link prodLink centerMat
    rw [mul_zpow, Matrix.smul_mul, Matrix.one_mul, smul_smul]
    congr 1
    have hp : ((zetaN 6) ^ k) ^ (3 : ℤ) = (-1 : ℂ) ^ k := by
      rw [← zpow_natCast, ← _root_.zpow_mul, mul_comm (k : ℤ) 3, _root_.zpow_mul, h3, zpow_natCast]
    have hsq : (-1 : ℂ) ^ k * (-1 : ℂ) ^ k = 1 := by rw [← mul_pow]; norm_num
    rw [hp]
    calc (-1 : ℂ) ^ k * z ^ (3 : ℤ) * (-1 : ℂ) ^ k = ((-1 : ℂ) ^ k * (-1 : ℂ) ^ k) * z ^ (3 : ℤ) := by ring
      _ = z ^ (3 : ℤ) := by rw [hsq, one_mul]
  · unfold dRLink prodLink centerMat
    rw [mul_zpow, Matrix.smul_mul, Matrix.one_mul, smul_smul]
    congr 1
    have hp : ((zetaN 6) ^ k) ^ (-2 : ℤ) * (zetaN 3) ^ k = 1 := by
      rw [← h2, ← zpow_natCast, ← zpow_natCast, ← _root_.zpow_mul, ← _root_.zpow_mul,
        ← zpow_add₀ hz6]
      have h0 : (k : ℤ) * (-2) + 2 * (k : ℤ) = 0 := by ring
      rw [h0, zpow_zero]
    calc ((zetaN 6) ^ k) ^ (-2 : ℤ) * z ^ (-2 : ℤ) * (zetaN 3) ^ k
        = (((zetaN 6) ^ k) ^ (-2 : ℤ) * (zetaN 3) ^ k) * z ^ (-2 : ℤ) := by ring
      _ = z ^ (-2 : ℤ) := by rw [hp, one_mul]
  · unfold uRLink prodLink centerMat
    rw [mul_zpow, Matrix.smul_mul, Matrix.one_mul, smul_smul]
    congr 1
    have hp : ((zetaN 6) ^ k) ^ (4 : ℤ) * (zetaN 3) ^ k = 1 := by
      rw [← h2, ← zpow_natCast, ← zpow_natCast, ← _root_.zpow_mul, ← _root_.zpow_mul,
        ← zpow_add₀ hz6]
      have h0 : (k : ℤ) * 4 + 2 * (k : ℤ) = 6 * (k : ℤ) := by ring
      rw [h0, _root_.zpow_mul, h6, _root_.one_zpow]
    calc ((zetaN 6) ^ k) ^ (4 : ℤ) * z ^ (4 : ℤ) * (zetaN 3) ^ k
        = (((zetaN 6) ^ k) ^ (4 : ℤ) * (zetaN 3) ^ k) * z ^ (4 : ℤ) := by ring
      _ = z ^ (4 : ℤ) := by rw [hp, one_mul]

/-- **Exact Tong `ℤ_6` Invariance of BOTH Cross-Induced Contractions `dRContract` & `uRContract`**:
for EVERY `k : ℕ`, simultaneous `ξ_6^k` center action leaves both `dRContract` and `uRContract`
strictly invariant! -/
theorem dRContract_uRContract_xi6_invariant (k : ℕ) (z : ℂ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    dRContract (bifundXi6Act 1 k z U₂ U₃)
        (doubletP3Link ((zetaN 6) ^ k * z) (centerMat 2 ((-1 : ℂ) ^ k) * U₂)) =
      dRContract (bifundLink 1 z U₂ U₃) (doubletP3Link z U₂) ∧
    uRContract (bifundXi6Act 1 k z U₂ U₃)
        (doubletP3Link ((zetaN 6) ^ k * z) (centerMat 2 ((-1 : ℂ) ^ k) * U₂)) =
      uRContract (bifundLink 1 z U₂ U₃) (doubletP3Link z U₂) := by
  rw [bifundLink_qL_xi6_invariant k z U₂ U₃, (doubletP3_dR_uR_xi6_invariant k z U₂ U₃).1]
  exact ⟨rfl, rfl⟩

/-- Unitarity and special-unitary determinant formulas for `dRLink` and `uRLink`. -/
theorem dRLink_uRLink_unitary_and_det {z : ℂ} {U₃ : Matrix (Fin 3) (Fin 3) ℂ}
    (hz : IsUnitMod z) (hU₃ : IsSU 3 U₃) :
    IsUnitary (dRLink z U₃) ∧ IsUnitary (uRLink z U₃) ∧
      (dRLink z U₃).det = z ^ (-6 : ℤ) ∧ (uRLink z U₃).det = z ^ (12 : ℤ) := by
  refine ⟨prodLink_isUnitary (-2) hz hU₃.1, prodLink_isUnitary 4 hz hU₃.1, ?_, ?_⟩
  · unfold dRLink prodLink
    rw [Matrix.det_smul, Fintype.card_fin, hU₃.2, mul_one, ← zpow_natCast, ← _root_.zpow_mul]
    norm_num
  · unfold uRLink prodLink
    rw [Matrix.det_smul, Fintype.card_fin, hU₃.2, mul_one, ← zpow_natCast, ← _root_.zpow_mul]
    norm_num

/-- **Universal Unitary Entry Norm Bound**: for EVERY finite `ι`, unitary `U ∈ U(ι)`, and every
index pair `(i, j)`, `‖U i j‖ ≤ 1`! -/
theorem isUnitary_entry_norm_le_one {ι : Type*} [Fintype ι] [DecidableEq ι]
    {U : Matrix ι ι ℂ} (hU : IsUnitary U) (i j : ι) :
    ‖U i j‖ ≤ 1 := by
  have hdiag := congrFun (congrFun hU.1 j) j
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply, Matrix.one_apply_eq] at hdiag
  have hre := congrArg Complex.re hdiag
  rw [Complex.one_re, Complex.re_sum] at hre
  have hterm : ∀ k : ι, (star (U k j) * U k j).re = ‖U k j‖ ^ 2 := by
    intro k
    rw [mul_comm, Complex.star_def, Complex.mul_conj, Complex.ofReal_re,
      Complex.normSq_eq_norm_sq]
  simp_rw [hterm] at hre
  have hle : ‖U i j‖ ^ 2 ≤ ∑ k : ι, ‖U k j‖ ^ 2 :=
    Finset.single_le_sum (fun k _ => sq_nonneg ‖U k j‖) (Finset.mem_univ i)
  rw [hre] at hle
  nlinarith [norm_nonneg (U i j)]

/-- **Universal Unitary Trace-Norm Bound**:
for EVERY finite `ι` and EVERY unitary `U ∈ U(ι)`, `‖U.trace‖ ≤ Fintype.card ι` and
`|U.trace.re| ≤ Fintype.card ι`! -/
theorem isUnitary_trace_norm_le {ι : Type*} [Fintype ι] [DecidableEq ι]
    {U : Matrix ι ι ℂ} (hU : IsUnitary U) :
    ‖U.trace‖ ≤ (Fintype.card ι : ℝ) ∧ |U.trace.re| ≤ (Fintype.card ι : ℝ) := by
  have h1 : ‖U.trace‖ ≤ (Fintype.card ι : ℝ) := by
    unfold Matrix.trace Matrix.diag
    calc
      ‖∑ i : ι, U i i‖ ≤ ∑ i : ι, ‖U i i‖ := norm_sum_le _ _
      _ ≤ ∑ _i : ι, (1 : ℝ) := Finset.sum_le_sum fun i _ => isUnitary_entry_norm_le_one hU i i
      _ = (Fintype.card ι : ℝ) := by simp
  exact ⟨h1, le_trans (Complex.abs_re_le_norm U.trace) h1⟩

/-- **Exact Trace-Norm Bounds on `W_qL`, `d_R`, `u_R`, and `(2, 1)_{+3}` (`B63`/`B66`)**:
`‖Tr(W_qL)‖ ≤ 6`, `‖Tr(d_R)‖ ≤ 3`, `‖Tr(u_R)‖ ≤ 3`, and `‖Tr(doubletP3)‖ ≤ 2`! -/
theorem bifund_dR_uR_trace_norm_bounds (q : ℤ) {z : ℂ}
    {U₂ : Matrix (Fin 2) (Fin 2) ℂ} {U₃ : Matrix (Fin 3) (Fin 3) ℂ}
    (hz : IsUnitMod z) (hU₂ : IsUnitary U₂) (hU₃ : IsUnitary U₃) :
    ‖(bifundLink q z U₂ U₃).trace‖ ≤ 6 ∧
      ‖(dRLink z U₃).trace‖ ≤ 3 ∧
      ‖(uRLink z U₃).trace‖ ≤ 3 ∧
      ‖(doubletP3Link z U₂).trace‖ ≤ 2 := by
  have h6 := (isUnitary_trace_norm_le (bifundLink_isUnitary q hz hU₂ hU₃)).1
  have hd := (isUnitary_trace_norm_le (prodLink_isUnitary (-2) hz hU₃)).1
  have hu := (isUnitary_trace_norm_le (prodLink_isUnitary 4 hz hU₃)).1
  have hl := (isUnitary_trace_norm_le (prodLink_isUnitary 3 hz hU₂)).1
  simp only [Fintype.card_prod, Fintype.card_fin] at h6 hd hu hl
  norm_num at h6 hd hu hl
  exact ⟨h6, hd, hu, hl⟩

/-- Exact trace-norm bounds on the normalized cross-induced contractions `(1/2) • dRContract`
and `(1/2) • uRContract`: both are bounded by `3`! -/
theorem cross_induced_normalized_trace_bounds {z : ℂ}
    {U₂ : Matrix (Fin 2) (Fin 2) ℂ} {U₃ : Matrix (Fin 3) (Fin 3) ℂ}
    (hz : IsUnitMod z) (hU₂ : IsSU 2 U₂) (hU₃ : IsUnitary U₃) :
    ‖((1 / 2 : ℂ) • dRContract (bifundLink 1 z U₂ U₃) (doubletP3Link z U₂)).trace‖ ≤ 3 ∧
      ‖((1 / 2 : ℂ) • uRContract (bifundLink 1 z U₂ U₃) (doubletP3Link z U₂)).trace‖ ≤ 3 := by
  rw [dRContract_exact U₃ hz hU₂.1, uRContract_exact U₃ hz hU₂, smul_smul, smul_smul]
  have h1 : (1 / 2 : ℂ) * 2 = 1 := by norm_num
  rw [h1, one_smul, one_smul]
  exact ⟨(bifund_dR_uR_trace_norm_bounds 1 hz hU₂.1 hU₃).2.1,
         (bifund_dR_uR_trace_norm_bounds 1 hz hU₂.1 hU₃).2.2.1⟩

end WeakIsospinCrossInduction

/-! ### 4C. Exact Cubic/Quartic Hypercharge Cascade Shield Algebra (`B63` / `B66`) -/

section HyperchargeCascadeShield

/-- Gaussian / heat-kernel `U(1)` charge-`k` plaquette expectation value
`E[cos(k θ)] = exp(-k² σ² / 2)` for phase variance `σsq = σ²`. -/
def hkPlaq (k σsq : ℝ) : ℝ :=
  Real.exp (-(k ^ 2 * σsq / 2))

/-- Finite weighted ensemble expectation `∑_i w_i f_i`. -/
def weightedAvg {ι : Type*} [Fintype ι] (w f : ι → ℝ) : ℝ :=
  ∑ i : ι, w i * f i

/-- Effective induced non-Abelian gauge coupling from a charge-`q` matter channel under Gaussian
phase fluctuations with bare `U(1)` plaquette `p = E[cos θ]`: `κ_eff(q, p) = κ₀ * p^(q²)`. -/
def cascadeEffCoupling (κ0 p : ℝ) (q : ℕ) : ℝ :=
  κ0 * p ^ (q ^ 2)

/-- Strict positivity and unit upper bound of the heat-kernel plaquette `hkPlaq k σsq`. -/
theorem hkPlaq_pos_and_le_one (k σsq : ℝ) :
    0 < hkPlaq k σsq ∧ (0 ≤ σsq → hkPlaq k σsq ≤ 1) := by
  unfold hkPlaq
  refine ⟨Real.exp_pos _, fun hσ => Real.exp_le_one_iff.mpr ?_⟩
  have : 0 ≤ k ^ 2 * σsq / 2 := by positivity
  linarith

/-- **Exact Gaussian / Heat-Kernel `k²` Power Law (Real `rpow` Form)**:
`E[cos(k θ)] = (E[cos θ])^(k²)` for ALL `k, σ² : ℝ`! -/
theorem hkPlaq_power_law_real (k σsq : ℝ) :
    hkPlaq k σsq = (hkPlaq 1 σsq) ^ (k ^ 2) := by
  unfold hkPlaq
  rw [← Real.exp_mul]
  congr 1
  ring

/-- **Exact Gaussian / Heat-Kernel `k²` Power Law (Natural Power Form)**:
`E[cos(k θ)] = (E[cos θ])^(k²)` for ALL `k : ℕ` and `σ² : ℝ`! -/
theorem hkPlaq_power_law_nat (k : ℕ) (σsq : ℝ) :
    hkPlaq (k : ℝ) σsq = (hkPlaq 1 σsq) ^ (k ^ 2) := by
  rw [hkPlaq_power_law_real, show ((k : ℝ) ^ (2 : ℕ)) = ((k ^ 2 : ℕ) : ℝ) by push_cast; rfl,
    Real.rpow_natCast]

/-- **Universal Unit-Interval Cascade Suppression (`p^(k²) ≤ p^k ≤ p`)**:
for ALL `0 ≤ p ≤ 1` and ALL `k ≥ 1`, `p^(k²) ≤ p^k ≤ p` (with strict inequalities whenever
`0 < p < 1` and `k ≥ 2`)! -/
theorem unit_pow_sq_le_pow_le_self {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) {k : ℕ} (hk : 1 ≤ k) :
    p ^ (k ^ 2) ≤ p ^ k ∧ p ^ k ≤ p := by
  have hk2 : k ≤ k ^ 2 := by nlinarith
  exact ⟨pow_le_pow_of_le_one hp0 hp1 hk2, by simpa using pow_le_pow_of_le_one hp0 hp1 hk⟩

/-- Strict cascade suppression `p^(k²) < p^k < p` for ALL `0 < p < 1` and `k ≥ 2`! -/
theorem unit_pow_sq_lt_pow_lt_self {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) {k : ℕ} (hk : 2 ≤ k) :
    p ^ (k ^ 2) < p ^ k ∧ p ^ k < p := by
  have hk2 : k < k ^ 2 := by nlinarith
  exact ⟨pow_lt_pow_right_of_lt_one₀ hp0 hp1 hk2,
         by simpa using pow_lt_pow_right_of_lt_one₀ hp0 hp1 (by omega : 1 < k)⟩

/-- **Complete Standard Model Hypercharge Cascade Hierarchy (`q = 6, 4, 3, 2, 1`)**:
for EVERY `0 < p < 1`,
`0 < p³⁶ < p¹⁶ < p⁹ < p⁴ < p³ < p² < p < 1`! -/
theorem hypercharge_cascade_ordering {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) :
    0 < p ^ 36 ∧ p ^ 36 < p ^ 16 ∧ p ^ 16 < p ^ 9 ∧ p ^ 9 < p ^ 4 ∧
      p ^ 4 < p ^ 3 ∧ p ^ 3 < p ^ 2 ∧ p ^ 2 < p ∧ p < 1 :=
  ⟨pow_pos hp0 36,
   pow_lt_pow_right_of_lt_one₀ hp0 hp1 (by omega),
   pow_lt_pow_right_of_lt_one₀ hp0 hp1 (by omega),
   pow_lt_pow_right_of_lt_one₀ hp0 hp1 (by omega),
   pow_lt_pow_right_of_lt_one₀ hp0 hp1 (by omega),
   pow_lt_pow_right_of_lt_one₀ hp0 hp1 (by omega),
   by simpa using pow_lt_pow_right_of_lt_one₀ hp0 hp1 (by omega : 1 < 2),
   hp1⟩

/-- **Exact Quantitative `q_{ℓ_L} = 3` Nonic Suppression Gap (`B63`/`B66`)**:
- For `0 ≤ p ≤ 1/2`: `p⁹ ≤ 1/512` (`< 0.002`, `≥ 256×` smaller than `p` at `p = 1/2`!) and `p³ ≤ 1/8`;
- Even at `p = 0.65` (`13/20`): `p⁹ < 21/1000` (`< 2.1%` survival)! -/
theorem q_lL_nonic_suppression_gap {p : ℝ} (hp0 : 0 ≤ p) :
    (p ≤ 1 / 2 → p ^ 9 ≤ 1 / 512 ∧ p ^ 3 ≤ 1 / 8) ∧
      (p ≤ 13 / 20 → p ^ 9 < 21 / 1000) := by
  constructor
  · intro hp
    exact ⟨le_trans (pow_le_pow_left₀ hp0 hp 9) (by norm_num),
           le_trans (pow_le_pow_left₀ hp0 hp 3) (by norm_num)⟩
  · intro hp
    exact lt_of_le_of_lt (pow_le_pow_left₀ hp0 hp 9) (by norm_num)

/-- **Exact Threshold Inversion Equivalence (`p^k ≥ τ ↔ p ≥ τ^(1/k)`)**:
for ALL `p ≥ 0`, `τ > 0`, and `k ≥ 1` (`k : ℕ`), `τ ≤ p ^ k ↔ τ ^ (1 / (k : ℝ)) ≤ p`! -/
theorem threshold_pow_iff_rpow {p τ : ℝ} (hp : 0 ≤ p) (hτ : 0 < τ) {k : ℕ} (hk : 1 ≤ k) :
    τ ≤ p ^ k ↔ τ ^ (1 / (k : ℝ)) ≤ p := by
  have hkpos : (0 : ℝ) < (k : ℝ) := by exact_mod_cast (by omega : 0 < k)
  have hinv_pos : (0 : ℝ) < 1 / (k : ℝ) := div_pos one_pos hkpos
  have htau_pow : (τ ^ (1 / (k : ℝ))) ^ k = τ := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hτ.le, one_div_mul_cancel hkpos.ne', Real.rpow_one]
  constructor
  · intro h
    have h1 := Real.rpow_le_rpow hτ.le h hinv_pos.le
    rw [← Real.rpow_natCast, ← Real.rpow_mul hp, mul_one_div_cancel hkpos.ne', Real.rpow_one] at h1
    exact h1
  · intro h
    have h1 := pow_le_pow_left₀ (Real.rpow_nonneg hτ.le _) h k
    rwa [htau_pow] at h1

/-- Explicit cubic (`k = 3`), quartic (`k = 4`), and Gaussian `q = 3` nonic (`k = 9`) threshold
inversion equivalences! -/
theorem threshold_cubic_quartic_nonic_iff {p τ : ℝ} (hp : 0 ≤ p) (hτ : 0 < τ) :
    (τ ≤ p ^ 3 ↔ τ ^ (1 / 3 : ℝ) ≤ p) ∧
      (τ ≤ p ^ 4 ↔ τ ^ (1 / 4 : ℝ) ≤ p) ∧
      (τ ≤ p ^ 9 ↔ τ ^ (1 / 9 : ℝ) ≤ p) := by
  refine ⟨?_, ?_, ?_⟩
  · simpa using threshold_pow_iff_rpow hp hτ (k := 3) (by omega)
  · simpa using threshold_pow_iff_rpow hp hτ (k := 4) (by omega)
  · simpa using threshold_pow_iff_rpow hp hτ (k := 9) (by omega)

/-- **Strict Monotonicity of Shield Thresholds in Charge Exponent**:
for `0 < τ < 1` and `1 ≤ k₁ < k₂`, `τ^(1/k₁) < τ^(1/k₂) < 1` (higher charge strictly raises the
required bare `U(1)` plaquette threshold `p` to turn on the composite channel)! -/
theorem threshold_strictMono_exponent {τ : ℝ} (hτ0 : 0 < τ) (hτ1 : τ < 1) {k1 k2 : ℕ}
    (hk1 : 1 ≤ k1) (hlt : k1 < k2) :
    τ ^ (1 / (k1 : ℝ)) < τ ^ (1 / (k2 : ℝ)) ∧ τ ^ (1 / (k2 : ℝ)) < 1 := by
  have h1 : (0 : ℝ) < (k1 : ℝ) := by exact_mod_cast (by omega : 0 < k1)
  have h2 : (0 : ℝ) < (k2 : ℝ) := by exact_mod_cast (by omega : 0 < k2)
  have hlt_r : (k1 : ℝ) < (k2 : ℝ) := by exact_mod_cast hlt
  have hexp : 1 / (k2 : ℝ) < 1 / (k1 : ℝ) := one_div_lt_one_div_of_lt h1 hlt_r
  exact ⟨Real.rpow_lt_rpow_of_exponent_gt hτ0 hτ1 hexp,
         Real.rpow_lt_one hτ0.le hτ1 (div_pos one_pos h2)⟩

/-- **Certified Deep-Coulomb Shield Threshold Lower Bounds (`B63`/`B66`)**:
exact rational certificates proving bare `P_{U(1)} = p` must cross deep-Coulomb thresholds before
cubic/quartic/nonic hypercharge channels activate:
- `p³ ≥ 1/4 ⟹ p > 0.60`; `p³ ≥ 1/2 ⟹ p > 0.75`;
- `p⁴ ≥ 1/2 ⟹ p > 0.80`;
- `p⁹ ≥ 1/10 ⟹ p > 0.75`; `p⁹ ≥ 1/2 ⟹ p > 0.90`! -/
theorem shield_deep_coulomb_lower_bounds {p : ℝ} (hp : 0 ≤ p) :
    (1 / 4 ≤ p ^ 3 → 3 / 5 < p) ∧
      (1 / 2 ≤ p ^ 3 → 3 / 4 < p) ∧
      (1 / 2 ≤ p ^ 4 → 4 / 5 < p) ∧
      (1 / 10 ≤ p ^ 9 → 3 / 4 < p) ∧
      (1 / 2 ≤ p ^ 9 → 9 / 10 < p) := by
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩ <;>
    (by_contra hle; push Not at hle)
  · have : p ^ 3 ≤ (3 / 5 : ℝ) ^ 3 := pow_le_pow_left₀ hp hle 3
    norm_num at this; linarith
  · have : p ^ 3 ≤ (3 / 4 : ℝ) ^ 3 := pow_le_pow_left₀ hp hle 3
    norm_num at this; linarith
  · have : p ^ 4 ≤ (4 / 5 : ℝ) ^ 4 := pow_le_pow_left₀ hp hle 4
    norm_num at this; linarith
  · have : p ^ 9 ≤ (3 / 4 : ℝ) ^ 9 := pow_le_pow_left₀ hp hle 9
    norm_num at this; linarith
  · have : p ^ 9 ≤ (9 / 10 : ℝ) ^ 9 := pow_le_pow_left₀ hp hle 9
    norm_num at this; linarith

/-- **Exact Chebyshev Polynomial Identities for Harmonics `k = 2, 3, 4`**
(`d_R : q = -2`, `ℓ_L : q = -3`, `u_R : q = +4`):
`cos(2θ) = 2 cos²θ - 1`, `cos(3θ) = 4 cos³θ - 3 cos θ`, `cos(4θ) = 8 cos⁴θ - 8 cos²θ + 1`! -/
theorem chebyshev_cos_2_3_4 (θ : ℝ) :
    Real.cos (2 * θ) = 2 * (Real.cos θ) ^ 2 - 1 ∧
      Real.cos (3 * θ) = 4 * (Real.cos θ) ^ 3 - 3 * Real.cos θ ∧
      Real.cos (4 * θ) = 8 * (Real.cos θ) ^ 4 - 8 * (Real.cos θ) ^ 2 + 1 := by
  have h2 : Real.cos (2 * θ) = 2 * (Real.cos θ) ^ 2 - 1 := Real.cos_two_mul θ
  have h3 : Real.cos (3 * θ) = 4 * (Real.cos θ) ^ 3 - 3 * Real.cos θ := Real.cos_three_mul θ
  have h4 : Real.cos (4 * θ) = 8 * (Real.cos θ) ^ 4 - 8 * (Real.cos θ) ^ 2 + 1 := by
    rw [show 4 * θ = 2 * (2 * θ) by ring, Real.cos_two_mul, h2]; ring
  exact ⟨h2, h3, h4⟩

/-- **Exact Chebyshev Polynomial Identity for the `e_R : (1, 1)_{-6}` Sextuple Harmonic**:
`cos(6θ) = 32 cos⁶θ - 48 cos⁴θ + 18 cos²θ - 1`! -/
theorem chebyshev_cos_6 (θ : ℝ) :
    Real.cos (6 * θ) = 32 * (Real.cos θ) ^ 6 - 48 * (Real.cos θ) ^ 4 + 18 * (Real.cos θ) ^ 2 - 1 := by
  rw [show 6 * θ = 2 * (3 * θ) by ring, Real.cos_two_mul, Real.cos_three_mul]
  ring

/-- Universal sine sub-additivity: `|sin(k α)| ≤ k |sin α|` for ALL `k : ℕ` and `α : ℝ`! -/
theorem abs_sin_nat_mul_le (k : ℕ) (α : ℝ) :
    |Real.sin ((k : ℝ) * α)| ≤ (k : ℝ) * |Real.sin α| := by
  induction k with
  | zero => simp
  | succ k ih =>
    push_cast
    rw [add_mul, one_mul, Real.sin_add]
    have h1 := abs_add_le (Real.sin ((k : ℝ) * α) * Real.cos α)
      (Real.cos ((k : ℝ) * α) * Real.sin α)
    rw [abs_mul, abs_mul] at h1
    have hc1 : |Real.cos α| ≤ 1 := Real.abs_cos_le_one α
    have hc2 : |Real.cos ((k : ℝ) * α)| ≤ 1 := Real.abs_cos_le_one _
    have h2 : |Real.sin ((k : ℝ) * α)| * |Real.cos α| ≤ |Real.sin ((k : ℝ) * α)| :=
      mul_le_of_le_one_right (abs_nonneg _) hc1
    have h3 : |Real.cos ((k : ℝ) * α)| * |Real.sin α| ≤ |Real.sin α| :=
      mul_le_of_le_one_left (abs_nonneg _) hc2
    linarith

/-- **Universal Harmonic Wilson-Action Inequality (`1 - cos(k θ) ≤ k² (1 - cos θ)`)**:
for ALL `k : ℕ` and ALL `θ : ℝ`, the charge-`k` plaquette defect `1 - cos(k θ)` is bounded above
by `k² (1 - cos θ)` (equivalently `cos(k θ) ≥ 1 - k² (1 - cos θ)`)! -/
theorem one_sub_cos_nat_mul_le (k : ℕ) (θ : ℝ) :
    1 - Real.cos ((k : ℝ) * θ) ≤ (k : ℝ) ^ 2 * (1 - Real.cos θ) ∧
      1 - (k : ℝ) ^ 2 * (1 - Real.cos θ) ≤ Real.cos ((k : ℝ) * θ) := by
  have hhalf : ∀ x : ℝ, 1 - Real.cos x = 2 * (Real.sin (x / 2)) ^ 2 := by
    intro x
    have h := Real.cos_two_mul' (x / 2)
    have h2 : 2 * (x / 2) = x := by ring
    rw [h2] at h
    have hs := Real.sin_sq_add_cos_sq (x / 2)
    linarith
  have habs := abs_sin_nat_mul_le k (θ / 2)
  have hsq : (Real.sin ((k : ℝ) * (θ / 2))) ^ 2 ≤ ((k : ℝ) * |Real.sin (θ / 2)|) ^ 2 := by
    rw [← sq_abs (Real.sin ((k : ℝ) * (θ / 2)))]
    exact pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hsq' : (Real.sin ((k : ℝ) * (θ / 2))) ^ 2 ≤ (k : ℝ) ^ 2 * (Real.sin (θ / 2)) ^ 2 := by
    calc (Real.sin ((k : ℝ) * (θ / 2))) ^ 2 ≤ ((k : ℝ) * |Real.sin (θ / 2)|) ^ 2 := hsq
      _ = (k : ℝ) ^ 2 * |Real.sin (θ / 2)| ^ 2 := by ring
      _ = (k : ℝ) ^ 2 * (Real.sin (θ / 2)) ^ 2 := by rw [sq_abs]
  have hmain : 1 - Real.cos ((k : ℝ) * θ) ≤ (k : ℝ) ^ 2 * (1 - Real.cos θ) := by
    rw [hhalf ((k : ℝ) * θ), hhalf θ, show (k : ℝ) * θ / 2 = (k : ℝ) * (θ / 2) by ring]
    linarith
  exact ⟨hmain, by linarith⟩

/-- **Exact Finite-Ensemble Weighted Cauchy–Schwarz Inequality**:
for any finite ensemble `ι` with non-negative weights `w i ≥ 0`,
`(E[x y])² ≤ E[x²] * E[y²]`! -/
theorem weighted_cauchy_schwarz {ι : Type*} [Fintype ι] (w x y : ι → ℝ) (hw : ∀ i, 0 ≤ w i) :
    (weightedAvg w (fun i => x i * y i)) ^ 2 ≤
      weightedAvg w (fun i => x i ^ 2) * weightedAvg w (fun i => y i ^ 2) := by
  set A := weightedAvg w (fun i => x i ^ 2)
  set B := weightedAvg w (fun i => x i * y i)
  set C := weightedAvg w (fun i => y i ^ 2)
  have hquad : ∀ t : ℝ, 0 ≤ A * t ^ 2 + 2 * B * t + C := by
    intro t
    have hsum : A * t ^ 2 + 2 * B * t + C = ∑ i : ι, w i * (x i * t + y i) ^ 2 := by
      dsimp [A, B, C, weightedAvg]
      simp only [Finset.sum_mul, Finset.mul_sum]
      rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl; intro i _; ring
    rw [hsum]
    exact Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)
  have hA : 0 ≤ A := Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)
  by_cases hA0 : A = 0
  · have hB0 : B = 0 := by
      by_contra hBne
      have hneg := hquad (-(C + 1) / (2 * B))
      rw [hA0, zero_mul, zero_add] at hneg
      have hsimp : 2 * B * (-(C + 1) / (2 * B)) + C = -1 := by
        have h2B : 2 * B ≠ 0 := mul_ne_zero (by norm_num) hBne
        field_simp [h2B]; ring
      linarith
    rw [hA0, hB0]; norm_num
  · have hApos : 0 < A := lt_of_le_of_ne hA (Ne.symm hA0)
    have hmin := hquad (-(B / A))
    have hsimp : A * (-(B / A)) ^ 2 + 2 * B * (-(B / A)) + C = (A * C - B ^ 2) / A := by
      field_simp [hApos.ne']; ring
    rw [hsimp, div_nonneg_iff] at hmin
    rcases hmin with ⟨hnum, _⟩ | ⟨_, hneg⟩
    · linarith
    · linarith

/-- Square-root form of weighted Cauchy–Schwarz:
`|E[x y]| ≤ √(E[x²]) * √(E[y²])`. -/
theorem weighted_cauchy_schwarz_sqrt {ι : Type*} [Fintype ι] (w x y : ι → ℝ) (hw : ∀ i, 0 ≤ w i) :
    |weightedAvg w (fun i => x i * y i)| ≤
      Real.sqrt (weightedAvg w (fun i => x i ^ 2)) *
        Real.sqrt (weightedAvg w (fun i => y i ^ 2)) := by
  have hcs := weighted_cauchy_schwarz w x y hw
  have h1 : 0 ≤ weightedAvg w (fun i => x i ^ 2) :=
    Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)
  have h2 : 0 ≤ weightedAvg w (fun i => y i ^ 2) :=
    Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (sq_nonneg _)
  rw [← Real.sqrt_mul h1]
  have habs : |weightedAvg w (fun i => x i * y i)| =
      Real.sqrt ((weightedAvg w (fun i => x i * y i)) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
  rw [habs]
  exact Real.sqrt_le_sqrt hcs

/-- **Product-Channel `L^∞` Shield Domination Bound**:
if `w i ≥ 0`, then:
- whenever `|u_i| ≤ 1` (e.g. normalized `SU(N)` plaquette trace!), `|E[c_i u_i]| ≤ E[|c_i|]`;
- whenever `|c_i| ≤ 1` (e.g. `U(1)` phase `cos(q θ_i)`!), `|E[c_i u_i]| ≤ E[|u_i|]`! -/
theorem weighted_product_channel_domination {ι : Type*} [Fintype ι] (w c u : ι → ℝ)
    (hw : ∀ i, 0 ≤ w i) :
    ((∀ i, |u i| ≤ 1) → |weightedAvg w (fun i => c i * u i)| ≤ weightedAvg w (fun i => |c i|)) ∧
      ((∀ i, |c i| ≤ 1) → |weightedAvg w (fun i => c i * u i)| ≤ weightedAvg w (fun i => |u i|)) := by
  constructor
  · intro hu
    unfold weightedAvg
    calc
      |∑ i : ι, w i * (c i * u i)| ≤ ∑ i : ι, |w i * (c i * u i)| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ i : ι, w i * (|c i| * |u i|) := by
            apply Finset.sum_congr rfl; intro i _
            rw [abs_mul, abs_mul, abs_of_nonneg (hw i)]
      _ ≤ ∑ i : ι, w i * |c i| := Finset.sum_le_sum fun i _ =>
            mul_le_mul_of_nonneg_left (mul_le_of_le_one_right (abs_nonneg _) (hu i)) (hw i)
  · intro hc
    unfold weightedAvg
    calc
      |∑ i : ι, w i * (c i * u i)| ≤ ∑ i : ι, |w i * (c i * u i)| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ i : ι, w i * (|c i| * |u i|) := by
            apply Finset.sum_congr rfl; intro i _
            rw [abs_mul, abs_mul, abs_of_nonneg (hw i)]
      _ ≤ ∑ i : ι, w i * |u i| := Finset.sum_le_sum fun i _ =>
            mul_le_mul_of_nonneg_left (mul_le_of_le_one_left (abs_nonneg _) (hc i)) (hw i)

/-- Elementary power-convexity supporting-line inequality:
for ALL `t ≥ 0, a ≥ 0`, and ALL `k : ℕ`, `a^k + k * a^(k - 1) * (t - a) ≤ t^k` (for `k ≥ 1`)! -/
theorem pow_tangent_line_le {t a : ℝ} (ht : 0 ≤ t) (ha : 0 ≤ a) :
    ∀ k : ℕ, 1 ≤ k → a ^ k + (k : ℝ) * a ^ (k - 1) * (t - a) ≤ t ^ k := by
  intro k hk
  cases k with
  | zero => omega
  | succ m =>
    have hid : t ^ (m + 1) - a ^ (m + 1) - ((m + 1 : ℕ) : ℝ) * a ^ m * (t - a) =
        (t - a) * ∑ j ∈ Finset.range (m + 1), a ^ (m - j) * (t ^ j - a ^ j) := by
      have hgeom : (t - a) * ∑ j ∈ Finset.range (m + 1), t ^ j * a ^ (m - j) =
          t ^ (m + 1) - a ^ (m + 1) := by
        simpa [mul_comm] using geom_sum₂_mul t a (m + 1)
      have hconst : ∑ j ∈ Finset.range (m + 1), a ^ (m - j) * a ^ j =
          ((m + 1 : ℕ) : ℝ) * a ^ m := by
        have hterm : ∀ j ∈ Finset.range (m + 1), a ^ (m - j) * a ^ j = a ^ m := by
          intro j hj
          have hjm : j ≤ m := Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)
          rw [← pow_add, Nat.sub_add_cancel hjm]
        rw [Finset.sum_congr rfl hterm, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      calc
        t ^ (m + 1) - a ^ (m + 1) - ((m + 1 : ℕ) : ℝ) * a ^ m * (t - a)
            = (t - a) * ∑ j ∈ Finset.range (m + 1), t ^ j * a ^ (m - j) -
                (t - a) * ∑ j ∈ Finset.range (m + 1), a ^ (m - j) * a ^ j := by
              rw [hgeom, hconst]; ring
        _ = (t - a) * ∑ j ∈ Finset.range (m + 1), a ^ (m - j) * (t ^ j - a ^ j) := by
              rw [← mul_sub, ← Finset.sum_sub_distrib]
              congr 1; apply Finset.sum_congr rfl; intro j _; ring
    have hnn : 0 ≤ (t - a) * ∑ j ∈ Finset.range (m + 1), a ^ (m - j) * (t ^ j - a ^ j) := by
      rw [Finset.mul_sum]
      apply Finset.sum_nonneg; intro j _
      have hsign : 0 ≤ (t - a) * (t ^ j - a ^ j) := by
        rcases le_total a t with hle | hle
        · exact mul_nonneg (sub_nonneg.mpr hle) (sub_nonneg.mpr (pow_le_pow_left₀ ha hle j))
        · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr hle)
            (sub_nonpos.mpr (pow_le_pow_left₀ ht hle j))
      calc
        0 ≤ a ^ (m - j) * ((t - a) * (t ^ j - a ^ j)) := mul_nonneg (pow_nonneg ha _) hsign
        _ = (t - a) * (a ^ (m - j) * (t ^ j - a ^ j)) := by ring
    simp only [Nat.add_sub_cancel]
    linarith

/-- **Exact Finite-Ensemble Jensen Inequality for Power Functions `x ↦ x^k`**:
for ANY probability weights (`w i ≥ 0`, `∑ w_i = 1`), non-negative observables `x i ≥ 0`, and
ALL `k : ℕ`: `(E[x])^k ≤ E[x^k]`! -/
theorem weighted_jensen_pow {ι : Type*} [Fintype ι] (w x : ι → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hsum1 : ∑ i : ι, w i = 1) (hx : ∀ i, 0 ≤ x i) (k : ℕ) :
    (weightedAvg w x) ^ k ≤ weightedAvg w (fun i => x i ^ k) := by
  cases k with
  | zero =>
    unfold weightedAvg
    simp [hsum1]
  | succ m =>
    set a := weightedAvg w x
    have ha : 0 ≤ a := Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (hx i)
    have hpt : ∀ i : ι, w i * (a ^ (m + 1) + ((m + 1 : ℕ) : ℝ) * a ^ m * (x i - a)) ≤
        w i * (x i) ^ (m + 1) := fun i =>
      mul_le_mul_of_nonneg_left
        (by simpa [Nat.add_sub_cancel] using pow_tangent_line_le (hx i) ha (m + 1) (by omega))
        (hw i)
    have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hpt i
    have hlhs : ∑ i : ι, w i * (a ^ (m + 1) + ((m + 1 : ℕ) : ℝ) * a ^ m * (x i - a)) =
        a ^ (m + 1) := by
      have h1 : ∀ i : ι, w i * (a ^ (m + 1) + ((m + 1 : ℕ) : ℝ) * a ^ m * (x i - a)) =
          w i * a ^ (m + 1) + ((m + 1 : ℕ) : ℝ) * a ^ m * (w i * x i - w i * a) := by
        intro i; ring
      simp_rw [h1, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum,
        Finset.sum_sub_distrib, ← Finset.sum_mul, hsum1, one_mul]
      have ha_def : ∑ i : ι, w i * x i = a := rfl
      rw [ha_def, sub_self, mul_zero, add_zero]
    rw [hlhs] at hsum
    exact hsum

/-- **Exact Effective Induced Coupling Cascade Ratios (`B63`/`B66`)**:
relative to `q = 1` (`q_L`), the effective induced gauge coupling from `q = 3` (`ℓ_L`) is
suppressed by exact factor `p⁸`, and from `q = 4` (`u_R`) by exact factor `p¹⁵`! -/
theorem cascade_eff_coupling_ratios {κ0 p : ℝ} (hκ : κ0 ≠ 0) (hp : p ≠ 0) :
    cascadeEffCoupling κ0 p 3 / cascadeEffCoupling κ0 p 1 = p ^ 8 ∧
      cascadeEffCoupling κ0 p 4 / cascadeEffCoupling κ0 p 1 = p ^ 15 ∧
      cascadeEffCoupling κ0 p 6 / cascadeEffCoupling κ0 p 1 = p ^ 35 := by
  unfold cascadeEffCoupling
  refine ⟨?_, ?_, ?_⟩ <;> field_simp [hκ, hp] <;> ring

/-- **Complete Effective Coupling Cascade Shield Ordering**:
for `κ₀ > 0` and `0 < p < 1`,
`κ_eff(6) < κ_eff(4) < κ_eff(3) < κ_eff(2) < κ_eff(1)` strictly! -/
theorem cascade_eff_coupling_hierarchy {κ0 p : ℝ} (hκ : 0 < κ0) (hp0 : 0 < p) (hp1 : p < 1) :
    cascadeEffCoupling κ0 p 6 < cascadeEffCoupling κ0 p 4 ∧
      cascadeEffCoupling κ0 p 4 < cascadeEffCoupling κ0 p 3 ∧
      cascadeEffCoupling κ0 p 3 < cascadeEffCoupling κ0 p 2 ∧
      cascadeEffCoupling κ0 p 2 < cascadeEffCoupling κ0 p 1 := by
  unfold cascadeEffCoupling
  rcases hypercharge_cascade_ordering hp0 hp1 with ⟨_, h36, h16, h9, _, _, _, _⟩
  have h41 : p ^ 4 < p ^ 1 := by simpa using pow_lt_pow_right_of_lt_one₀ hp0 hp1 (by omega : 1 < 4)
  exact ⟨mul_lt_mul_of_pos_left h36 hκ,
         mul_lt_mul_of_pos_left h16 hκ,
         mul_lt_mul_of_pos_left h9 hκ,
         mul_lt_mul_of_pos_left h41 hκ⟩

/-- **Exact Shield-Breakage Threshold Theorem (`B63`/`B66`)**:
for any bare coupling prefactor `κ₀ > 0`, critical threshold `0 < κ_crit`, non-negative bare
`U(1)` plaquette `p ≥ 0`, and charge `q ≥ 1`, the induced channel activates
(`κ_eff(q, p) ≥ κ_crit`) IF AND ONLY IF `p ≥ (κ_crit / κ₀)^(1 / q²)` — proving analytically why
`q_{ℓ_L} = 3` (`q² = 9`) shields bare `SU(2)` and `SU(3)` until `P_{U(1)}` crosses the
deep-Coulomb threshold! -/
theorem cascade_eff_coupling_shield_threshold {κ0 κcrit p : ℝ}
    (hκ0 : 0 < κ0) (hκc : 0 < κcrit) (hp : 0 ≤ p) {q : ℕ} (hq : 1 ≤ q) :
    κcrit ≤ cascadeEffCoupling κ0 p q ↔
      (κcrit / κ0) ^ (1 / ((q ^ 2 : ℕ) : ℝ)) ≤ p := by
  unfold cascadeEffCoupling
  have hdiv : κcrit ≤ κ0 * p ^ (q ^ 2) ↔ κcrit / κ0 ≤ p ^ (q ^ 2) := by
    rw [div_le_iff₀ hκ0, mul_comm]
  rw [hdiv]
  exact threshold_pow_iff_rpow hp (div_pos hκc hκ0) (by nlinarith : 1 ≤ q ^ 2)

end HyperchargeCascadeShield

end Pillar4CrossInductionAndCascadeShield

end

end RenormalizationAndRunning
end WolframGauge
