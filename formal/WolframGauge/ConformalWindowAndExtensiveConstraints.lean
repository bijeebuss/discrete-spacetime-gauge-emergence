import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Data.Complex.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Periodic
import Mathlib.Order.Filter.AtTopBot.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Topology.Order.IntermediateValue
import WolframGauge.FoliationAndAsymptoticSafety
import WolframGauge.NormalizationBounds
import WolframGauge.RenormalizationAndRunning
import WolframGauge.StandardModelQuotientAndScaling

/-!
# Track 2 (`norm-003`) Formalization: Non-Abelian `SU(2)` Weighted Schwinger–Dyson & Gravity-Modified 2-Loop RG Flow (`N08a`), Real-Space RG Blocking Observer Invariance & `SU(2)` Staggered Conformal-Window Classification (`N08b`), Topological-Sector `O(1/V)` Decoupling vs. Extensive-Constraint Maxwell Pinning (`N09`), and Tong `ℤ_6` `q = 6` Wrapped von Mises Measure & Non-Perturbative `b = 1 → 2` `sin²θ_W` Running (`N01c`)

> **STATUS: PROVED** — All Track 2 (`norm-003`) universal theorems across Pillars 1–4 below are
> proved with zero `sorry`, zero `sorryAx`, zero `native_decide`, and strictly standard Lean axioms
> (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Pillar 1 (`N08a`) — Universal Non-Abelian `SU(2)` Weighted Schwinger–Dyson Identity &
   Gravity-Modified 2-Loop Non-Abelian RG Flow (`arXiv:1810.07615`, `arXiv:1111.4104`)**:
   - Exact `S³` Haar-measure (`sin² ψ dψ`) and general `S^d` weighted Schwinger–Dyson identity
     via integration by parts on `w sin³ ψ exp(β w cos ψ)`: exact vanishing
     `su2SDNum w β - β * su2SDDen w β = 0`, strict positivity `0 < su2SDDen w β`, exact coupling
     recovery `su2BetaSD w β = β` for ALL `w > 0, β : ℝ`, arbitrary positive finite-weight ensemble
     recovery, direct 4D Weyl metric weight (`weylWeight`) invariance & ensemble recovery, and
     exact `SU(2)` quaternion staple identity `‖q * v†‖² = ‖q‖² ‖v‖²` ⇒
     `‖vec(q * v†)‖² = ‖v‖² - (q · v)²` bridged directly to `IsSU 2` `2 × 2` matrices.
   - Exact gravity-modified 2-loop non-Abelian beta function
     `betaGravBZ fg B0 B1 x = -fg * x - B0 * x ^ 2 - B1 * x ^ 3` (`x = g²`): complete root and
     discriminant (`Δ = B0² - 4 fg B1`) classification, including screening/disordering no-go
     (`fg < 0` destroys UV asymptotic freedom even when `B0 > 0`), negative-discriminant &
     same-sign no-positive-FP theorems, exact pure-gravity-zero (`fg = 0`) Banks–Zaks limit
     `x_* = -B0 / B1` with slope `B0² / (-B1) > 0`, anti-screening (`fg > 0`) upward shift
     `x_*(fg) = (-B0 - √(B0² - 4 fg B1)) / (2 B1) > -B0 / B1` with exact IR-attractive slope
     `x_* √Δ > 0`, exact asymptotic-safety equivalence for IR-free theories (`B0 < 0, B1 < 0`),
     and conformal-window screening merger/annihilation at `fg = B0² / (4 B1)`.

2. **Pillar 2 (`N08b`) — Exact Real-Space RG Blocking Fixed-Point Observer Invariance & `SU(2)`
   Staggered Conformal-Window Classification (`arXiv:1111.4104`, `arXiv:2204.04801`)**:
   - Discrete RG blocking map `rgBlockStep β b x = x - (ln b) * β x` and continuous RG ODE flow:
     exact observer-resolution invariance equivalence `rgBlockStep β b x = x ↔ β x = 0` (`b > 1`),
     iterate invariance, exact linear contraction `|R_b'(x_*)| < 1 ↔ 0 < (ln b) β'(x_*) < 2` vs.
     UV-FP expansion `|R_b'(x_*)| > 1` (`β'(x_*) < 0`), local nonlinear contraction/expansion
     bounds, and strict monotonicity of continuous ODE trajectories on zero-free intervals.
   - Complete `SU(2)` (`N_c = 2`, staggered species `N_f = 4 n_eo`) 2-loop classification reusing
     `RenormalizationAndRunning`: exact values at `N_f = 0, 4, 8, 12, 16`, proof that `N_f = 8`
     (`n_eo = 2`) is the UNIQUE staggered species inside `SU(2)`'s 2-loop Banks–Zaks conformal
     window `(272/49, 11)` (contrasted with `SU(3)` having `n_eo ∈ {3, 4}`), exact `SU(2)` `N_f = 8`
     fixed point `g_*² = (8/5) π²`, `α_* = (2/5) π`, `γ_m* = 9/20 < 1`, critical slope `2/5`,
     `b = 2` blocking contraction, and exact gravitational annihilation threshold `fg = -1/20`.

3. **Pillar 3 (`N09`) — Topological-Sector `O(1/V)` Decoupling (`arXiv:hep-lat/0302005`) vs.
   Universal Extensive-Constraint Maxwell Pinning Criterion**:
   - Exact Brower–Chandrasekharan–Negele–Wiese fixed-$Q$ observable expansion, `O(1/V)` upper
     bound, `Filter.Tendsto` vanishing as `V → ∞`, exact zero-crossing at `Q² = χ_t V`, Gaussian
     sector weight `Z_Q` exact integral normalization (`= 1`), exact second moment (`⟨Q²⟩ = V χ_t`),
     exact average shift cancellation `∫ fixedQShift * Z_Q = 0`, and sharp contrast with fixed
     topological density `q_top = Q / V ≠ 0` (`O(1)` shift).
   - Universal Extensive-Constraint Maxwell Pinning Separation unifying energetic plaquette and
     topological monopole density (`Δx > 0` affine Maxwell tie-line with constant `deriv s* = μ_c`),
     contrasted with (a) Decoupled Extensive Constraint No-Go (`Z(β, λ) = Z_gauge(β) * Z_geom(λ)`
     gives zero coupling shift and zero gauge-geometry covariance), (b) Smooth Strictly Convex `C²`
     Crossover No-Go (`f'' > 0` forces strictly increasing conjugate coupling `μ(x)` with zero
     pinning plateau), and (c) Exact Gaussian Penalty Saddle-Point `O(1/γ)` convergence.

4. **Pillar 4 (`N01c`) — Exact Tong `ℤ_6`-Invariant `q = 6` Wrapped von Mises Auxiliary Proposal
   Measure, Non-Perturbative `b = 1 → 2` `sin²θ_W` Running Monotonicity, & `norm-003` Synthesis**:
   - Exact `q`-fold wrapped von Mises density: strict positivity, exact `ℤ_q` (`θ ↦ θ + 2π k / q`)
     and Tong `q = 6` shift invariance, exact `q`-fold periodic change-of-variables Jacobian
     cancellation `∫_{-π}^{π} f(q θ) dθ = ∫_{-π}^{π} f(ψ) dψ` (`1/q * q = 1`), exact unit
     normalization independent of `q` and `φ₀`, `ℤ_2`-symmetrized `cosh` density invariance,
     `ℤ_3`/`ℤ_N`-symmetrized root-of-unity mixture invariance, and combined Tong `ℤ_6` joint
     proposal invariance.
   - Exact non-perturbative `b = 1 → 2` `sin²θ_W` blocking inequality
     `sin²θ_W(b=2) < sin²θ_W(b=1) ↔ β_2(b=2)/β_2(b=1) < β_Y(b=2)/β_Y(b=1)`, exact UV GUT drop
     below `3 / 8`, and unified `norm003_track2_master_synthesis`.
-/

namespace WolframGauge
namespace ConformalWindowAndExtensiveConstraints

noncomputable section

open Matrix
open WolframGauge.LatticeGaugeCenter (IsUnitary centerMat)
open WolframGauge.ChiralSymmetryAndReggeDynamics (IsUnitMod)
open WolframGauge.StandardModelQuotientAndScaling (IsSU zetaN zetaN_isUnitMod zetaN_pow
  zetaN_pow_N zetaN_zpow)
open WolframGauge.RenormalizationAndRunning (b0Fund b1Fund beta0Phys beta1Phys nfAF nfBZ nfSD
  gStarSq gStarSqFund alphaStar alphaStarFund gammaMassBZFund beta2Loop beta2LoopDeriv
  b0Fund_eq_closed_form b1Fund_eq_closed_form b0Fund_b1Fund_su3_su2_exact
  b0Fund_sign_iff_nfAF b1Fund_sign_iff_nfBZ gStarSq_and_alphaStar_identities
  gStarSqFund_pos_iff beta2Loop_hasDerivAt beta2Loop_at_gStarSq_zero_and_unique
  beta2LoopDeriv_at_gStarSq_pos gammaMassBZFund_closed_form betaPhys_sign_iff
  su2_integer_phase_classification su3_integer_phase_classification)
open WolframGauge.NormalizationBounds (mppZ mppF mppProb mppMean mppVar mppZ_pos
  mppProb_pos_and_sum_one twoPhaseFreeEnergy twoPhaseBetaC legendreFenchel
  twoPhaseFreeEnergy_at_betaC twoPhaseFreeEnergy_eq_phase1 twoPhaseFreeEnergy_eq_phase2
  legendreFenchel_twoPhase_eq legendreFenchel_twoPhase_hasDerivAt_betaC
  smooth_crossover_deriv_strictMono smooth_crossover_zero_pinning_plateau
  smooth_crossover_legendreFenchel_eq sin2ThetaWFromInv cos2ThetaWFromInv)
open WolframGauge.FoliationAndAsymptoticSafety (weylDeltaH weylWeight weylWeight_pos
  weylWeight_conformal_invariant)

/-! ## Pillar 1 (`N08a`): Universal Non-Abelian `SU(2)` Weighted Schwinger–Dyson Identity & Gravity-Modified 2-Loop Non-Abelian RG Flow (`arXiv:1810.07615`, `arXiv:1111.4104`) -/

section Pillar1SU2WeightedSDAndGravityRG

/-! ### 1A. Exact `S³` Haar-Measure Weighted `SU(2)` Schwinger–Dyson Identity & `SU(2)` Quaternion Staple Algebra -/

section SU2WeightedSchwingerDyson

/-- General `S^d` (`d ≥ 1`) Haar-measure weighted Schwinger–Dyson numerator on `[0, π]`:
`∫_0^π d * w * cos ψ * sin^(d - 1) ψ * exp(β * w * cos ψ) dψ`. -/
def sphereSDNum (d : ℕ) (w β : ℝ) : ℝ :=
  ∫ ψ in (0 : ℝ)..Real.pi,
    (d : ℝ) * w * Real.cos ψ * Real.sin ψ ^ (d - 1) * Real.exp (β * w * Real.cos ψ)

/-- General `S^d` (`d ≥ 1`) Haar-measure weighted Schwinger–Dyson denominator on `[0, π]`:
`∫_0^π (w * sin ψ)² * sin^(d - 1) ψ * exp(β * w * cos ψ) dψ`. -/
def sphereSDDen (d : ℕ) (w β : ℝ) : ℝ :=
  ∫ ψ in (0 : ℝ)..Real.pi,
    (w * Real.sin ψ) ^ 2 * Real.sin ψ ^ (d - 1) * Real.exp (β * w * Real.cos ψ)

/-- Exact `S³` (`SU(2)`) Haar-measure weighted Schwinger–Dyson numerator:
`∫_0^π 3 * w * cos ψ * sin² ψ * exp(β * w * cos ψ) dψ`. -/
def su2SDNum (w β : ℝ) : ℝ :=
  ∫ ψ in (0 : ℝ)..Real.pi,
    3 * w * Real.cos ψ * Real.sin ψ ^ 2 * Real.exp (β * w * Real.cos ψ)

/-- Exact `S³` (`SU(2)`) Haar-measure weighted Schwinger–Dyson denominator:
`∫_0^π (w * sin ψ)² * sin² ψ * exp(β * w * cos ψ) dψ`. -/
def su2SDDen (w β : ℝ) : ℝ :=
  ∫ ψ in (0 : ℝ)..Real.pi,
    (w * Real.sin ψ) ^ 2 * Real.sin ψ ^ 2 * Real.exp (β * w * Real.cos ψ)

/-- Exact weighted `SU(2)` Schwinger–Dyson coupling estimator
`β_SD^{SU(2)}(w, β) = su2SDNum w β / su2SDDen w β`. -/
def su2BetaSD (w β : ℝ) : ℝ :=
  su2SDNum w β / su2SDDen w β

/-- Exact pointwise derivative underlying the general `S^d` (`d ≥ 1`) Haar-measure weighted
Schwinger–Dyson integration-by-parts identity:
`d/dψ [w * sin^d ψ * exp(β w cos ψ)] = (d w cos ψ - β (w sin ψ)²) sin^(d-1) ψ exp(β w cos ψ)`. -/
theorem sphere_sd_antideriv_hasDerivAt {d : ℕ} (hd : 1 ≤ d) (w β ψ : ℝ) :
    HasDerivAt (fun x : ℝ => w * Real.sin x ^ d * Real.exp (β * w * Real.cos x))
      (((d : ℝ) * w * Real.cos ψ * Real.sin ψ ^ (d - 1) -
          β * ((w * Real.sin ψ) ^ 2 * Real.sin ψ ^ (d - 1))) *
        Real.exp (β * w * Real.cos ψ)) ψ := by
  have hsin_pow : HasDerivAt (fun x : ℝ => Real.sin x ^ d)
      ((d : ℝ) * Real.sin ψ ^ (d - 1) * Real.cos ψ) ψ :=
    (Real.hasDerivAt_sin ψ).pow d
  have h1 : HasDerivAt (fun x : ℝ => w * Real.sin x ^ d)
      (w * ((d : ℝ) * Real.sin ψ ^ (d - 1) * Real.cos ψ)) ψ :=
    hsin_pow.const_mul w
  have hcos : HasDerivAt (fun x : ℝ => β * w * Real.cos x) (β * w * (-Real.sin ψ)) ψ :=
    (Real.hasDerivAt_cos ψ).const_mul (β * w)
  have h2 := hcos.exp
  convert h1.mul h2 using 1
  have hpow : Real.sin ψ ^ d = Real.sin ψ ^ (d - 1) * Real.sin ψ := by
    conv_lhs => rw [← Nat.sub_add_cancel hd, pow_succ]
  rw [hpow]
  ring

/-- **Universal `S^d` (`d ≥ 1`) Weighted Schwinger–Dyson Integral Vanishing**:
for ALL `d ≥ 1`, ALL `w : ℝ`, and ALL `β : ℝ`, `sphereSDNum d w β - β * sphereSDDen d w β = 0`
(specializing at `d = 1` to `U(1)` and at `d = 3` to `SU(2) ≅ S³`)! -/
theorem sphere_sd_integral_eq_zero {d : ℕ} (hd : 1 ≤ d) (w β : ℝ) :
    (∫ ψ in (0 : ℝ)..Real.pi,
      ((d : ℝ) * w * Real.cos ψ * Real.sin ψ ^ (d - 1) -
          β * ((w * Real.sin ψ) ^ 2 * Real.sin ψ ^ (d - 1))) *
        Real.exp (β * w * Real.cos ψ)) = 0 ∧
      sphereSDNum d w β - β * sphereSDDen d w β = 0 := by
  have hcont : Continuous (fun ψ : ℝ =>
      ((d : ℝ) * w * Real.cos ψ * Real.sin ψ ^ (d - 1) -
          β * ((w * Real.sin ψ) ^ 2 * Real.sin ψ ^ (d - 1))) *
        Real.exp (β * w * Real.cos ψ)) := by
    fun_prop
  have hzero :
      (∫ ψ in (0 : ℝ)..Real.pi,
        ((d : ℝ) * w * Real.cos ψ * Real.sin ψ ^ (d - 1) -
            β * ((w * Real.sin ψ) ^ 2 * Real.sin ψ ^ (d - 1))) *
          Real.exp (β * w * Real.cos ψ)) = 0 := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun ψ _ => sphere_sd_antideriv_hasDerivAt hd w β ψ)
      (hcont.intervalIntegrable _ _)]
    have hdne : d ≠ 0 := by omega
    simp [Real.sin_pi, Real.sin_zero, zero_pow hdne]
  refine ⟨hzero, ?_⟩
  have h1 : IntervalIntegrable
      (fun ψ : ℝ => (d : ℝ) * w * Real.cos ψ * Real.sin ψ ^ (d - 1) *
        Real.exp (β * w * Real.cos ψ)) MeasureTheory.volume 0 Real.pi :=
    (by fun_prop : Continuous fun ψ : ℝ =>
      (d : ℝ) * w * Real.cos ψ * Real.sin ψ ^ (d - 1) *
        Real.exp (β * w * Real.cos ψ)).intervalIntegrable _ _
  have h2 : IntervalIntegrable
      (fun ψ : ℝ => β * ((w * Real.sin ψ) ^ 2 * Real.sin ψ ^ (d - 1) *
        Real.exp (β * w * Real.cos ψ))) MeasureTheory.volume 0 Real.pi :=
    (by fun_prop : Continuous fun ψ : ℝ =>
      β * ((w * Real.sin ψ) ^ 2 * Real.sin ψ ^ (d - 1) *
        Real.exp (β * w * Real.cos ψ))).intervalIntegrable _ _
  have hrew :
      (fun ψ : ℝ =>
        ((d : ℝ) * w * Real.cos ψ * Real.sin ψ ^ (d - 1) -
            β * ((w * Real.sin ψ) ^ 2 * Real.sin ψ ^ (d - 1))) *
          Real.exp (β * w * Real.cos ψ)) =
      (fun ψ : ℝ =>
        (d : ℝ) * w * Real.cos ψ * Real.sin ψ ^ (d - 1) * Real.exp (β * w * Real.cos ψ) -
          β * ((w * Real.sin ψ) ^ 2 * Real.sin ψ ^ (d - 1) *
            Real.exp (β * w * Real.cos ψ))) := by
    ext ψ; ring
  rw [hrew, intervalIntegral.integral_sub h1 h2, intervalIntegral.integral_const_mul] at hzero
  exact hzero

/-- Exact `S³` (`SU(2)`) integration-by-parts derivative identity:
`d/dψ [w * sin³ ψ * exp(β w cos ψ)] = 3 w cos ψ sin² ψ exp(β w cos ψ) - β (w sin ψ)² sin² ψ exp(β w cos ψ)`. -/
theorem su2_sd_antideriv_hasDerivAt (w β ψ : ℝ) :
    HasDerivAt (fun x : ℝ => w * Real.sin x ^ 3 * Real.exp (β * w * Real.cos x))
      ((3 * w * Real.cos ψ * Real.sin ψ ^ 2 -
          β * ((w * Real.sin ψ) ^ 2 * Real.sin ψ ^ 2)) *
        Real.exp (β * w * Real.cos ψ)) ψ := by
  simpa using sphere_sd_antideriv_hasDerivAt (d := 3) (by omega) w β ψ

/-- **Exact `S³` Haar-Measure Weighted `SU(2)` Schwinger–Dyson Integral Vanishing (`N08a`)**:
for ALL `w : ℝ` and ALL `β : ℝ`,
`∫_0^π (3 w cos ψ - β (w sin ψ)²) sin² ψ exp(β w cos ψ) dψ = 0`! -/
theorem su2_sd_integral_eq_zero (w β : ℝ) :
    ∫ ψ in (0 : ℝ)..Real.pi,
      (3 * w * Real.cos ψ * Real.sin ψ ^ 2 -
          β * ((w * Real.sin ψ) ^ 2 * Real.sin ψ ^ 2)) *
        Real.exp (β * w * Real.cos ψ) = 0 := by
  simpa using (sphere_sd_integral_eq_zero (d := 3) (by omega) w β).1

/-- **Exact Weighted `SU(2)` Schwinger–Dyson Linear Identity (`N08a`)**:
for ALL `w : ℝ` and ALL `β : ℝ`, `su2SDNum w β - β * su2SDDen w β = 0` and
`su2SDNum w β = β * su2SDDen w β`! -/
theorem su2SDNum_sub_beta_mul_den_eq_zero (w β : ℝ) :
    su2SDNum w β - β * su2SDDen w β = 0 ∧ su2SDNum w β = β * su2SDDen w β := by
  have h := (sphere_sd_integral_eq_zero (d := 3) (by omega) w β).2
  have hnum : sphereSDNum 3 w β = su2SDNum w β := by
    unfold sphereSDNum su2SDNum; norm_num
  have hden : sphereSDDen 3 w β = su2SDDen w β := by
    unfold sphereSDDen su2SDDen; norm_num
  rw [hnum, hden] at h
  exact ⟨h, sub_eq_zero.mp h⟩

/-- **Strict Positivity of the Weighted `SU(2)` Schwinger–Dyson Denominator**:
for ALL `w > 0` and ALL `β : ℝ`, `0 < su2SDDen w β`! -/
theorem su2SDDen_pos {w : ℝ} (hw : 0 < w) (β : ℝ) :
    0 < su2SDDen w β := by
  unfold su2SDDen
  have hcont : Continuous (fun ψ : ℝ =>
      (w * Real.sin ψ) ^ 2 * Real.sin ψ ^ 2 * Real.exp (β * w * Real.cos ψ)) := by
    fun_prop
  refine intervalIntegral.integral_pos Real.pi_pos hcont.continuousOn
    (fun ψ _ => mul_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _)) (Real.exp_pos _).le)
    ⟨Real.pi / 2, ⟨by linarith [Real.pi_pos], by linarith [Real.pi_pos]⟩, ?_⟩
  rw [Real.sin_pi_div_two]
  positivity

/-- **Exact Weight-Independent `SU(2)` Schwinger–Dyson Coupling Recovery (`N08a`)**:
for EVERY `w > 0` and EVERY `β : ℝ`, `su2BetaSD w β = β` identically! -/
theorem su2BetaSD_eq_beta {w : ℝ} (hw : 0 < w) (β : ℝ) :
    su2BetaSD w β = β := by
  unfold su2BetaSD
  rw [(su2SDNum_sub_beta_mul_den_eq_zero w β).2,
    mul_div_cancel_right₀ _ (su2SDDen_pos hw β).ne']

/-- Exact zero-coupling (`β = 0`) Haar-measure evaluations:
`su2SDNum w 0 = 0` and `su2SDDen w 0 = (3 * π / 8) * w²`! -/
theorem su2SD_zero_beta_exact (w : ℝ) :
    su2SDNum w 0 = 0 ∧ su2SDDen w 0 = (3 * Real.pi / 8) * w ^ 2 := by
  have hnum : su2SDNum w 0 = 0 := by
    rw [(su2SDNum_sub_beta_mul_den_eq_zero w 0).2, zero_mul]
  have hden : su2SDDen w 0 = (3 * Real.pi / 8) * w ^ 2 := by
    unfold su2SDDen
    have hrew : (fun ψ : ℝ => (w * Real.sin ψ) ^ 2 * Real.sin ψ ^ 2 *
        Real.exp (0 * w * Real.cos ψ)) =
        (fun ψ : ℝ => w ^ 2 * Real.sin ψ ^ 4) := by
      ext ψ; simp only [zero_mul, Real.exp_zero, mul_one]; ring
    rw [hrew, intervalIntegral.integral_const_mul]
    have hderiv : ∀ ψ : ℝ,
        HasDerivAt (fun x : ℝ => (3 / 8 : ℝ) * x - (1 / 4 : ℝ) * Real.sin (2 * x) +
            (1 / 32 : ℝ) * Real.sin (4 * x)) (Real.sin ψ ^ 4) ψ := by
      intro ψ
      have h1 : HasDerivAt (fun x : ℝ => (3 / 8 : ℝ) * x) (3 / 8 : ℝ) ψ := by
        simpa using (hasDerivAt_id ψ).const_mul (3 / 8 : ℝ)
      have h2 : HasDerivAt (fun x : ℝ => (1 / 4 : ℝ) * Real.sin (2 * x))
          ((1 / 4 : ℝ) * (Real.cos (2 * ψ) * 2)) ψ := by
        have hlin : HasDerivAt (fun x : ℝ => (2 : ℝ) * x) 2 ψ := by
          simpa using (hasDerivAt_id ψ).const_mul (2 : ℝ)
        exact (Real.hasDerivAt_sin (2 * ψ)).comp ψ hlin |>.const_mul (1 / 4 : ℝ)
      have h3 : HasDerivAt (fun x : ℝ => (1 / 32 : ℝ) * Real.sin (4 * x))
          ((1 / 32 : ℝ) * (Real.cos (4 * ψ) * 4)) ψ := by
        have hlin : HasDerivAt (fun x : ℝ => (4 : ℝ) * x) 4 ψ := by
          simpa using (hasDerivAt_id ψ).const_mul (4 : ℝ)
        exact (Real.hasDerivAt_sin (4 * ψ)).comp ψ hlin |>.const_mul (1 / 32 : ℝ)
      convert (h1.sub h2).add h3 using 1
      have hc2 : Real.cos (2 * ψ) = 1 - 2 * Real.sin ψ ^ 2 := by
        linarith [Real.cos_two_mul' ψ, Real.sin_sq_add_cos_sq ψ]
      have hc4 : Real.cos (4 * ψ) = 2 * Real.cos (2 * ψ) ^ 2 - 1 := by
        rw [show (4 * ψ : ℝ) = 2 * (2 * ψ) by ring, Real.cos_two_mul]
      rw [hc4, hc2]
      ring
    have hint : IntervalIntegrable (fun ψ : ℝ => Real.sin ψ ^ 4) MeasureTheory.volume 0 Real.pi :=
      (by fun_prop : Continuous fun ψ : ℝ => Real.sin ψ ^ 4).intervalIntegrable _ _
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun ψ _ => hderiv ψ) hint]
    have hs2 : Real.sin (2 * Real.pi) = 0 := Real.sin_two_pi
    have hs4 : Real.sin (4 * Real.pi) = 0 := by
      rw [show (4 * Real.pi : ℝ) = (4 : ℕ) * Real.pi by norm_num, Real.sin_nat_mul_pi]
    rw [hs2, hs4]
    simp only [mul_zero, Real.sin_zero]
    ring
  exact ⟨hnum, hden⟩

/-- Exact `β`-parity and sign characterization of `su2SDNum` and `su2SDDen`:
`su2SDDen w (-β) = su2SDDen w β` (even), `su2SDNum w (-β) = -su2SDNum w β` (odd), and for
`w > 0`, `0 < su2SDNum w β ↔ 0 < β`! -/
theorem su2SD_parity_and_sign {w : ℝ} (hw : 0 < w) (β : ℝ) :
    su2SDDen w (-β) = su2SDDen w β ∧
      su2SDNum w (-β) = -su2SDNum w β ∧
      (0 < su2SDNum w β ↔ 0 < β) := by
  have hden_even : su2SDDen w (-β) = su2SDDen w β := by
    unfold su2SDDen
    have hsub := intervalIntegral.integral_comp_sub_left
      (fun ψ : ℝ => (w * Real.sin ψ) ^ 2 * Real.sin ψ ^ 2 * Real.exp (β * w * Real.cos ψ))
      Real.pi (a := (0 : ℝ)) (b := Real.pi)
    simp only [sub_zero, sub_self] at hsub
    rw [← hsub]
    apply intervalIntegral.integral_congr
    intro ψ _
    dsimp only
    rw [Real.sin_pi_sub, Real.cos_pi_sub]
    ring_nf
  have hnum_odd : su2SDNum w (-β) = -su2SDNum w β := by
    rw [(su2SDNum_sub_beta_mul_den_eq_zero w (-β)).2,
      (su2SDNum_sub_beta_mul_den_eq_zero w β).2, hden_even]
    ring
  have hsign : 0 < su2SDNum w β ↔ 0 < β := by
    rw [(su2SDNum_sub_beta_mul_den_eq_zero w β).2]
    exact mul_pos_iff_of_pos_right (su2SDDen_pos hw β)
  exact ⟨hden_even, hnum_odd, hsign⟩

/-- **Exact Arbitrary Positive Finite-Weight Ensemble `SU(2)` Schwinger–Dyson Recovery (`N08a`)**:
for ANY nonempty finite index set `ι`, ANY positive weights `p_i > 0` and positive staple/metric
norms `w_i > 0`, the ensemble ratio `(∑ p_i su2SDNum (w_i) β) / (∑ p_i su2SDDen (w_i) β)`
recovers the exact coupling `β` identically! -/
theorem su2SD_ensemble_exact_recovery {ι : Type*} [Fintype ι] [Nonempty ι]
    {p w : ι → ℝ} (hp : ∀ i, 0 < p i) (hw : ∀ i, 0 < w i) (β : ℝ) :
    0 < (∑ i : ι, p i * su2SDDen (w i) β) ∧
      (∑ i : ι, p i * su2SDNum (w i) β) / (∑ i : ι, p i * su2SDDen (w i) β) = β := by
  have hden_pos : 0 < ∑ i : ι, p i * su2SDDen (w i) β :=
    Finset.sum_pos (fun i _ => mul_pos (hp i) (su2SDDen_pos (hw i) β)) Finset.univ_nonempty
  have hnum_eq : (∑ i : ι, p i * su2SDNum (w i) β) = β * ∑ i : ι, p i * su2SDDen (w i) β := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [(su2SDNum_sub_beta_mul_den_eq_zero (w i) β).2]
    ring
  exact ⟨hden_pos, by rw [hnum_eq, mul_div_cancel_right₀ _ hden_pos.ne']⟩

/-- **Direct Coupling of `SU(2)` Schwinger–Dyson to 4D Weyl-Invariant Hodge-Star Metric Weights**:
for ANY four link log-lengths `(h_r, h_s, h_m, h_n)` and ANY conformal shift `c : ℝ`,
`su2BetaSD (weylWeight h_r h_s h_m h_n) β = β` identically and is 100% 4D-Weyl-shift invariant! -/
theorem su2SD_weylWeight_exact_recovery (h_r h_s h_m h_n c β : ℝ) :
    su2BetaSD (weylWeight h_r h_s h_m h_n) β = β ∧
      su2BetaSD (weylWeight (h_r + c) (h_s + c) (h_m + c) (h_n + c)) β = β := by
  refine ⟨su2BetaSD_eq_beta (weylWeight_pos h_r h_s h_m h_n) β, ?_⟩
  rw [weylWeight_conformal_invariant]
  exact su2BetaSD_eq_beta (weylWeight_pos h_r h_s h_m h_n) β

/-- **4D Weyl-Weighted Plaquette Ensemble Exact `SU(2)` Coupling Recovery**:
averaging over an arbitrary fluctuating finite ensemble of 4D Weyl-weighted plaquettes
`w_i = weylWeight (h_r i) (h_s i) (h_m i) (h_n i)` recovers `β` identically! -/
theorem su2SD_weylWeight_ensemble_recovery {ι : Type*} [Fintype ι] [Nonempty ι]
    {p : ι → ℝ} (hp : ∀ i, 0 < p i) (h_r h_s h_m h_n : ι → ℝ) (β : ℝ) :
    (∑ i : ι, p i * su2SDNum (weylWeight (h_r i) (h_s i) (h_m i) (h_n i)) β) /
        (∑ i : ι, p i * su2SDDen (weylWeight (h_r i) (h_s i) (h_m i) (h_n i)) β) = β :=
  (su2SD_ensemble_exact_recovery hp (fun i => weylWeight_pos (h_r i) (h_s i) (h_m i) (h_n i)) β).2

/-- Real 4-component quaternion representation `q = a0 + a1 i + a2 j + a3 k` parametrizing
`SU(2)` links (`‖q‖² = 1`) and unnormalized `SU(2)` lattice staples `V` (`‖v‖² = w²`). -/
@[ext]
structure SU2Quat where
  a0 : ℝ
  a1 : ℝ
  a2 : ℝ
  a3 : ℝ

/-- Hamilton quaternion product `q * v`. -/
def quatMul (q v : SU2Quat) : SU2Quat where
  a0 := q.a0 * v.a0 - q.a1 * v.a1 - q.a2 * v.a2 - q.a3 * v.a3
  a1 := q.a0 * v.a1 + q.a1 * v.a0 + q.a2 * v.a3 - q.a3 * v.a2
  a2 := q.a0 * v.a2 - q.a1 * v.a3 + q.a2 * v.a0 + q.a3 * v.a1
  a3 := q.a0 * v.a3 + q.a1 * v.a2 - q.a2 * v.a1 + q.a3 * v.a0

/-- Quaternion conjugate `v† = (v0, -v1, -v2, -v3)` (matching Hermitian adjoint on `SU(2)`). -/
def quatConj (v : SU2Quat) : SU2Quat where
  a0 := v.a0
  a1 := -v.a1
  a2 := -v.a2
  a3 := -v.a3

/-- Squared Euclidean 4-norm `‖q‖² = a0² + a1² + a2² + a3²`. -/
def quatNormSq (q : SU2Quat) : ℝ :=
  q.a0 ^ 2 + q.a1 ^ 2 + q.a2 ^ 2 + q.a3 ^ 2

/-- Squared pure-imaginary / `su(2)` Lie-algebra vector norm `‖vec(q)‖² = a1² + a2² + a3²`. -/
def quatVecNormSq (q : SU2Quat) : ℝ :=
  q.a1 ^ 2 + q.a2 ^ 2 + q.a3 ^ 2

/-- Euclidean 4D inner product `q · v = q0 v0 + q1 v1 + q2 v2 + q3 v3`. -/
def quatDot (q v : SU2Quat) : ℝ :=
  q.a0 * v.a0 + q.a1 * v.a1 + q.a2 * v.a2 + q.a3 * v.a3

/-- Explicit `2 × 2` complex matrix representation `U(q) = a0 I - i (a1 σ_1 + a2 σ_2 + a3 σ_3)`
of a quaternion `q : SU2Quat` (exact Hamilton algebra homomorphism `(-i σ_a)(-i σ_b) = ε_{abc}(-i σ_c)`). -/
def su2MatOfQuat (q : SU2Quat) : Matrix (Fin 2) (Fin 2) ℂ :=
  !![(q.a0 : ℂ) - (q.a3 : ℂ) * Complex.I, -(q.a2 : ℂ) - (q.a1 : ℂ) * Complex.I;
     (q.a2 : ℂ) - (q.a1 : ℂ) * Complex.I, (q.a0 : ℂ) + (q.a3 : ℂ) * Complex.I]

/-- **Exact Euler Four-Square & Quaternion Conjugate Norm Identities (`‖q * v†‖² = ‖q‖² ‖v‖²`)**:
for ALL `q, v : SU2Quat`, `‖q * v‖² = ‖q‖² ‖v‖²`, `‖v†‖² = ‖v‖²`, and `‖q * v†‖² = ‖q‖² ‖v‖²`! -/
theorem quat_normSq_mul_and_conj (q v : SU2Quat) :
    quatNormSq (quatMul q v) = quatNormSq q * quatNormSq v ∧
      quatNormSq (quatConj v) = quatNormSq v ∧
      quatNormSq (quatMul q (quatConj v)) = quatNormSq q * quatNormSq v := by
  have hmul : ∀ x y : SU2Quat, quatNormSq (quatMul x y) = quatNormSq x * quatNormSq y := by
    intro x y; unfold quatNormSq quatMul; ring
  have hconj : quatNormSq (quatConj v) = quatNormSq v := by
    unfold quatNormSq quatConj; ring
  exact ⟨hmul q v, hconj, by rw [hmul q (quatConj v), hconj]⟩

/-- Exact real-part inner-product identity: `(q * v†).a0 = q · v`. -/
theorem quat_re_mul_conj_eq_dot (q v : SU2Quat) :
    (quatMul q (quatConj v)).a0 = quatDot q v := by
  unfold quatMul quatConj quatDot
  ring

/-- **Exact Algebraic `SU(2)` Quaternion Vector-Norm Identity (`N08a`)**:
for ALL `q, v : SU2Quat`,
`‖vec(q * v†)‖² = ‖q‖² ‖v‖² - (q · v)²`,
specializing for every `q ∈ SU(2)` (`‖q‖² = 1`) to `‖vec(q * v†)‖² = ‖v‖² - (q · v)²`! -/
theorem quat_vecNormSq_mul_conj_exact (q v : SU2Quat) :
    quatVecNormSq (quatMul q (quatConj v)) = quatNormSq q * quatNormSq v - (quatDot q v) ^ 2 ∧
      (quatNormSq q = 1 → quatVecNormSq (quatMul q (quatConj v)) = quatNormSq v - (quatDot q v) ^ 2) := by
  have hsplit : ∀ u : SU2Quat, quatNormSq u = u.a0 ^ 2 + quatVecNormSq u := by
    intro u; unfold quatNormSq quatVecNormSq; ring
  have hmain : quatVecNormSq (quatMul q (quatConj v)) =
      quatNormSq q * quatNormSq v - (quatDot q v) ^ 2 := by
    have h1 := hsplit (quatMul q (quatConj v))
    rw [(quat_normSq_mul_and_conj q v).2.2, quat_re_mul_conj_eq_dot q v] at h1
    linarith
  exact ⟨hmain, fun hq => by rw [hmain, hq, one_mul]⟩

/-- Exact 4D Cauchy–Schwarz inequality and polar `S³` identification:
`(q · v)² ≤ ‖q‖² ‖v‖²`, and when `q ∈ SU(2)` (`‖q‖² = 1`), `‖v‖² = w²`, and `q · v = w cos ψ`,
`‖vec(q * v†)‖² = (w * sin ψ)²` (matching the exact integrand factor of `su2SDDen`!). -/
theorem quat_cauchy_schwarz_and_polar_sin_sq (q v : SU2Quat) :
    (quatDot q v) ^ 2 ≤ quatNormSq q * quatNormSq v ∧
      (∀ w ψ : ℝ, quatNormSq q = 1 → quatNormSq v = w ^ 2 → quatDot q v = w * Real.cos ψ →
        quatVecNormSq (quatMul q (quatConj v)) = (w * Real.sin ψ) ^ 2) := by
  refine ⟨?_, fun w ψ hq hv hdot => ?_⟩
  · have hnn : 0 ≤ quatVecNormSq (quatMul q (quatConj v)) := by
      unfold quatVecNormSq; positivity
    linarith [(quat_vecNormSq_mul_conj_exact q v).1]
  · rw [(quat_vecNormSq_mul_conj_exact q v).2 hq, hv, hdot]
    have hsc := Real.sin_sq_add_cos_sq ψ
    nlinarith

/-- **Exact Matrix Bridge `SU2Quat → Matrix (Fin 2) (Fin 2) ℂ`**:
`su2MatOfQuat` preserves multiplication and Hermitian conjugation, maps `S³` (`‖q‖² = 1`) into
`IsSU 2`, has determinant `‖q‖²`, and satisfies `Re Tr(U(q) U(v)ᴴ) / 2 = q · v`! -/
theorem su2MatOfQuat_hom_and_isSU (q v : SU2Quat) :
    su2MatOfQuat (quatMul q v) = su2MatOfQuat q * su2MatOfQuat v ∧
      su2MatOfQuat (quatConj q) = (su2MatOfQuat q)ᴴ ∧
      (su2MatOfQuat q).det = (quatNormSq q : ℂ) ∧
      (IsSU 2 (su2MatOfQuat q) ↔ quatNormSq q = 1) ∧
      (Matrix.trace (su2MatOfQuat q * (su2MatOfQuat v)ᴴ)).re / 2 = quatDot q v := by
  have hmul : ∀ x y : SU2Quat, su2MatOfQuat (quatMul x y) = su2MatOfQuat x * su2MatOfQuat y := by
    intro x y
    rw [← Matrix.ext_iff]
    simp only [Fin.forall_fin_two, su2MatOfQuat, quatMul, Matrix.mul_apply, Fin.sum_univ_two,
      Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;>
      (push_cast; ring_nf; simp only [Complex.I_sq]; ring)
  have hconj : ∀ x : SU2Quat, su2MatOfQuat (quatConj x) = (su2MatOfQuat x)ᴴ := by
    intro x
    rw [← Matrix.ext_iff]
    simp only [Fin.forall_fin_two, su2MatOfQuat, quatConj, Matrix.conjTranspose_apply,
      Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one,
      Complex.star_def, map_add, map_sub, map_mul, map_neg, Complex.conj_ofReal, Complex.conj_I]
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> (push_cast; ring)
  have hdet : (su2MatOfQuat q).det = (quatNormSq q : ℂ) := by
    simp only [su2MatOfQuat, quatNormSq, Matrix.det_fin_two_of]
    push_cast
    ring_nf
    simp only [Complex.I_sq]
    ring
  have h01 : (0 : Fin 2) ≠ 1 := by decide
  have h10 : (1 : Fin 2) ≠ 0 := by decide
  have hprod_self : (su2MatOfQuat q)ᴴ * su2MatOfQuat q =
      ((quatNormSq q : ℝ) : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
    rw [← hconj q, ← hmul (quatConj q) q, ← Matrix.ext_iff]
    simp only [Fin.forall_fin_two, su2MatOfQuat, quatMul, quatConj, quatNormSq,
      Matrix.smul_apply, smul_eq_mul, Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_fin_one, Matrix.one_apply_eq, Matrix.one_apply_ne h01,
      Matrix.one_apply_ne h10]
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> (push_cast; ring)
  have hprod_self_r : su2MatOfQuat q * (su2MatOfQuat q)ᴴ =
      ((quatNormSq q : ℝ) : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
    rw [← hconj q, ← hmul q (quatConj q), ← Matrix.ext_iff]
    simp only [Fin.forall_fin_two, su2MatOfQuat, quatMul, quatConj, quatNormSq,
      Matrix.smul_apply, smul_eq_mul, Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_fin_one, Matrix.one_apply_eq, Matrix.one_apply_ne h01,
      Matrix.one_apply_ne h10]
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> (push_cast; ring)
  have hisSU : IsSU 2 (su2MatOfQuat q) ↔ quatNormSq q = 1 := by
    constructor
    · intro h
      have hd := h.2
      rw [hdet] at hd
      exact_mod_cast hd
    · intro hq
      refine ⟨?_, by rw [hdet, hq]; norm_num⟩
      refine ⟨?_, ?_⟩
      · rw [hprod_self, hq]; simp
      · rw [hprod_self_r, hq]; simp
  have htr : (Matrix.trace (su2MatOfQuat q * (su2MatOfQuat v)ᴴ)).re / 2 = quatDot q v := by
    rw [← hconj v, ← hmul q (quatConj v)]
    simp only [Matrix.trace, Matrix.diag, Fin.sum_univ_two, su2MatOfQuat, Matrix.of_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]
    have hsum : ((quatMul q (quatConj v)).a0 : ℂ) - ((quatMul q (quatConj v)).a3 : ℂ) * Complex.I +
        (((quatMul q (quatConj v)).a0 : ℂ) + ((quatMul q (quatConj v)).a3 : ℂ) * Complex.I) =
        ((2 * (quatMul q (quatConj v)).a0 : ℝ) : ℂ) := by
      push_cast; ring
    rw [hsum, Complex.ofReal_re, quat_re_mul_conj_eq_dot]
    ring
  exact ⟨hmul q v, hconj q, hdet, hisSU, htr⟩

end SU2WeightedSchwingerDyson

/-! ### 1B. Exact Gravity-Modified 2-Loop Non-Abelian RG Flow (`betaGravBZ fg B0 B1 x`) -/

section GravityModifiedTwoLoopRG

/-- Gravity-modified 2-loop non-Abelian gauge beta function for `x = g²`:
`betaGravBZ fg B0 B1 x = -fg * x - B0 * x ^ 2 - B1 * x ^ 3`
(`fg > 0` quantum-gravity anti-screening, `fg < 0` gravitational screening/disordering,
`B0 = β₀`, `B1 = β₁`). -/
def betaGravBZ (fg B0 B1 x : ℝ) : ℝ :=
  -fg * x - B0 * x ^ 2 - B1 * x ^ 3

/-- Exact quadratic discriminant `Δ = B0² - 4 * fg * B1` of the nontrivial fixed-point equation
`B1 * x² + B0 * x + fg = 0`. -/
def gravBZDisc (fg B0 B1 : ℝ) : ℝ :=
  B0 ^ 2 - 4 * fg * B1

/-- Upper/positive-branch interacting fixed point `x_+(fg) = (-B0 - √(B0² - 4 fg B1)) / (2 B1)`
(strictly positive and unique on `(0, ∞)` whenever `fg > 0` and `B1 < 0`). -/
def gravBZRootPos (fg B0 B1 : ℝ) : ℝ :=
  (-B0 - Real.sqrt (gravBZDisc fg B0 B1)) / (2 * B1)

/-- Companion root `x_-(fg) = (-B0 + √(B0² - 4 fg B1)) / (2 B1)` (negative when `fg > 0, B1 < 0`,
positive UV-attractive when `fg < 0, B1 > 0` or weak screening in the conformal window). -/
def gravBZRootNeg (fg B0 B1 : ℝ) : ℝ :=
  (-B0 + Real.sqrt (gravBZDisc fg B0 B1)) / (2 * B1)

/-- Gaussian fixed point `x = 0`, exact factorization `-x * (B1 x² + B0 x + fg)`, and exact
bridge `beta2Loop B0 B1 x = 2 * betaGravBZ 0 B0 B1 x` to `RenormalizationAndRunning.beta2Loop`. -/
theorem betaGravBZ_zero_and_factor (fg B0 B1 x : ℝ) :
    betaGravBZ fg B0 B1 0 = 0 ∧
      betaGravBZ fg B0 B1 x = -x * (B1 * x ^ 2 + B0 * x + fg) ∧
      beta2Loop B0 B1 x = 2 * betaGravBZ 0 B0 B1 x := by
  unfold betaGravBZ beta2Loop
  exact ⟨by ring, by ring, by ring⟩

/-- Exact first derivative `β'(x) = -fg - 2 B0 x - 3 B1 x²` and Gaussian slope `β'(0) = -fg`. -/
theorem betaGravBZ_hasDerivAt (fg B0 B1 x : ℝ) :
    HasDerivAt (betaGravBZ fg B0 B1) (-fg - 2 * B0 * x - 3 * B1 * x ^ 2) x ∧
      deriv (betaGravBZ fg B0 B1) x = -fg - 2 * B0 * x - 3 * B1 * x ^ 2 ∧
      deriv (betaGravBZ fg B0 B1) 0 = -fg := by
  have hd : ∀ y : ℝ, HasDerivAt (betaGravBZ fg B0 B1) (-fg - 2 * B0 * y - 3 * B1 * y ^ 2) y := by
    intro y
    have h1 : HasDerivAt (fun t : ℝ => -fg * t) (-fg) y := by
      simpa using (hasDerivAt_id y).const_mul (-fg)
    have h2 : HasDerivAt (fun t : ℝ => B0 * t ^ 2) (B0 * (2 * y ^ 1)) y :=
      (hasDerivAt_pow 2 y).const_mul B0
    have h3 : HasDerivAt (fun t : ℝ => B1 * t ^ 3) (B1 * (3 * y ^ 2)) y :=
      (hasDerivAt_pow 3 y).const_mul B1
    unfold betaGravBZ
    convert (h1.sub h2).sub h3 using 1
    ring
  refine ⟨hd x, (hd x).deriv, ?_⟩
  rw [(hd 0).deriv]
  ring

/-- **Exact Linear Stability Classification of the Gaussian Fixed Point `x = 0`**:
anti-screening (`fg > 0`) makes `x = 0` strictly UV-attractive (`deriv < 0`), while screening
(`fg < 0`) makes `x = 0` strictly UV-repulsive (`deriv > 0`) — independent of `B0` and `B1`! -/
theorem betaGravBZ_gaussian_stability_classification (fg B0 B1 : ℝ) :
    (0 < fg ↔ deriv (betaGravBZ fg B0 B1) 0 < 0) ∧
      (fg < 0 ↔ 0 < deriv (betaGravBZ fg B0 B1) 0) := by
  rw [(betaGravBZ_hasDerivAt fg B0 B1 0).2.2]
  exact ⟨⟨fun h => by linarith, fun h => by linarith⟩,
         ⟨fun h => by linarith, fun h => by linarith⟩⟩

/-- **Screening / Disordering Asymptotic-Freedom No-Go (`fg < 0`)**:
for ANY `B0, B1 : ℝ` (EVEN when `B0 > 0` is asymptotically free in pure Yang–Mills!), any
gravitational screening `fg < 0` forces `betaGravBZ fg B0 B1 x > 0` for ALL sufficiently small
`x > 0`, destroying UV asymptotic freedom! -/
theorem betaGravBZ_screening_destroys_AF {fg : ℝ} (hfg : fg < 0) (B0 B1 : ℝ) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ x : ℝ, 0 < x → x < δ → 0 < betaGravBZ fg B0 B1 x := by
  set M : ℝ := |B0| + |B1| + 1
  have hM : 0 < M := by positivity
  set δ : ℝ := min 1 ((-fg) / (2 * M))
  have hδ : 0 < δ := lt_min one_pos (div_pos (by linarith) (by positivity))
  refine ⟨δ, hδ, fun x hx0 hxδ => ?_⟩
  have hx1 : x < 1 := lt_of_lt_of_le hxδ (min_le_left _ _)
  have hxM : x < (-fg) / (2 * M) := lt_of_lt_of_le hxδ (min_le_right _ _)
  have hsq : x ^ 2 ≤ x := by nlinarith
  have hquad : B0 * x + B1 * x ^ 2 ≤ M * x := by
    have h1 : B0 * x ≤ |B0| * x := mul_le_mul_of_nonneg_right (le_abs_self B0) hx0.le
    have h2 : B1 * x ^ 2 ≤ |B1| * x ^ 2 := mul_le_mul_of_nonneg_right (le_abs_self B1) (sq_nonneg x)
    have h3 : |B1| * x ^ 2 ≤ |B1| * x := mul_le_mul_of_nonneg_left hsq (abs_nonneg B1)
    dsimp [M]
    nlinarith
  have hMx : M * x < (-fg) / 2 := by
    have hm := mul_lt_mul_of_pos_left hxM hM
    have hrew : M * ((-fg) / (2 * M)) = (-fg) / 2 := by field_simp [hM.ne']
    linarith
  have hinner : 0 < -fg - B0 * x - B1 * x ^ 2 := by linarith
  have hrew : betaGravBZ fg B0 B1 x = x * (-fg - B0 * x - B1 * x ^ 2) := by
    unfold betaGravBZ; ring
  rw [hrew]
  exact mul_pos hx0 hinner

/-- **Negative-Discriminant No-Fixed-Point Theorem (`B0² < 4 * fg * B1`)**:
whenever `gravBZDisc fg B0 B1 < 0`, `betaGravBZ fg B0 B1 x ≠ 0` for ALL `x ≠ 0` — there is NO
nonzero (in particular, NO positive) real fixed point! -/
theorem betaGravBZ_no_pos_fp_of_disc_neg {fg B0 B1 : ℝ} (hdisc : gravBZDisc fg B0 B1 < 0) :
    (∀ x : ℝ, x ≠ 0 → betaGravBZ fg B0 B1 x ≠ 0) ∧
      ¬ ∃ x > 0, betaGravBZ fg B0 B1 x = 0 := by
  have hne : ∀ x : ℝ, x ≠ 0 → betaGravBZ fg B0 B1 x ≠ 0 := by
    intro x hx h0
    rw [(betaGravBZ_zero_and_factor fg B0 B1 x).2.1] at h0
    have hq : B1 * x ^ 2 + B0 * x + fg = 0 := (mul_eq_zero.mp h0).resolve_left (neg_ne_zero.mpr hx)
    have hcomp : (2 * B1 * x + B0) ^ 2 = gravBZDisc fg B0 B1 + 4 * B1 * (B1 * x ^ 2 + B0 * x + fg) := by
      unfold gravBZDisc; ring
    rw [hq, mul_zero, add_zero] at hcomp
    nlinarith [sq_nonneg (2 * B1 * x + B0)]
  exact ⟨hne, fun ⟨x, hx, h0⟩ => hne x hx.ne' h0⟩

/-- **Screening IR-Free No-Fixed-Point Theorem (`fg < 0, B0 ≤ 0, B1 ≤ 0`)**:
when gravity screens (`fg < 0`) and the gauge theory is IR-free (`B0 ≤ 0, B1 ≤ 0`),
`betaGravBZ fg B0 B1 x > 0` for ALL `x > 0` and NO positive fixed point exists! -/
theorem betaGravBZ_no_pos_fp_screening_irfree {fg B0 B1 : ℝ}
    (hfg : fg < 0) (hB0 : B0 ≤ 0) (hB1 : B1 ≤ 0) :
    (∀ x > 0, 0 < betaGravBZ fg B0 B1 x) ∧ ¬ ∃ x > 0, betaGravBZ fg B0 B1 x = 0 := by
  have hpos : ∀ x > 0, 0 < betaGravBZ fg B0 B1 x := by
    intro x hx
    unfold betaGravBZ
    have h1 : 0 < (-fg) * x := mul_pos (by linarith) hx
    have h2 : 0 ≤ (-B0) * x ^ 2 := mul_nonneg (by linarith) (sq_nonneg x)
    have h3 : 0 ≤ (-B1) * x ^ 3 := mul_nonneg (by linarith) (pow_nonneg hx.le 3)
    linarith
  exact ⟨hpos, fun ⟨x, hx, h0⟩ => (hpos x hx).ne' h0⟩

/-- **Anti-Screening QCD-Like Pure-AF Theorem (`fg > 0, B0 ≥ 0, B1 ≥ 0`)**:
when gravity anti-screens (`fg > 0`) and the gauge theory is QCD-like (`B0 ≥ 0, B1 ≥ 0`),
`betaGravBZ fg B0 B1 x < 0` for ALL `x > 0` and NO positive fixed point exists! -/
theorem betaGravBZ_no_pos_fp_antiscreening_qcd {fg B0 B1 : ℝ}
    (hfg : 0 < fg) (hB0 : 0 ≤ B0) (hB1 : 0 ≤ B1) :
    (∀ x > 0, betaGravBZ fg B0 B1 x < 0) ∧ ¬ ∃ x > 0, betaGravBZ fg B0 B1 x = 0 := by
  have hneg : ∀ x > 0, betaGravBZ fg B0 B1 x < 0 := by
    intro x hx
    unfold betaGravBZ
    have h1 : 0 < fg * x := mul_pos hfg hx
    have h2 : 0 ≤ B0 * x ^ 2 := mul_nonneg hB0 (sq_nonneg x)
    have h3 : 0 ≤ B1 * x ^ 3 := mul_nonneg hB1 (pow_nonneg hx.le 3)
    linarith
  exact ⟨hneg, fun ⟨x, hx, h0⟩ => (hneg x hx).ne h0⟩

/-- **Pure Gravity-Zero Limit (`fg = 0`) Recovering the Exact Banks–Zaks IRFP**:
for `fg = 0` and any nondegenerate 2-loop beta function (`B0 ≠ 0 ∨ B1 ≠ 0`):
1. For `x > 0`, `betaGravBZ 0 B0 B1 x = 0 ↔ B0 * B1 < 0 ∧ x = -B0 / B1`;
2. Inside the conformal window (`B0 > 0, B1 < 0`), `x_* = -B0 / B1 > 0` is the UNIQUE positive
   fixed point, with exact IR-attractive slope `deriv (betaGravBZ 0 B0 B1) (-B0 / B1) = B0² / (-B1) > 0`! -/
theorem betaGravBZ_zero_gravity_bz_exact {B0 B1 : ℝ} (hnd : B0 ≠ 0 ∨ B1 ≠ 0) :
    (∀ x > 0, betaGravBZ 0 B0 B1 x = 0 ↔ B0 * B1 < 0 ∧ x = -B0 / B1) ∧
      (0 < B0 → B1 < 0 →
        0 < -B0 / B1 ∧
        betaGravBZ 0 B0 B1 (-B0 / B1) = 0 ∧
        deriv (betaGravBZ 0 B0 B1) (-B0 / B1) = B0 ^ 2 / (-B1) ∧
        0 < deriv (betaGravBZ 0 B0 B1) (-B0 / B1)) := by
  constructor
  · intro x hx
    have hfac : betaGravBZ 0 B0 B1 x = -x ^ 2 * (B1 * x + B0) := by
      unfold betaGravBZ; ring
    rw [hfac]
    constructor
    · intro h0
      have hlin : B1 * x + B0 = 0 := (mul_eq_zero.mp h0).resolve_left (by nlinarith)
      have hB1 : B1 ≠ 0 := by
        intro hb
        rw [hb, zero_mul, zero_add] at hlin
        exact hnd.elim (fun h => h hlin) (fun h => h hb)
      have hx_eq : x = -B0 / B1 := by
        rw [eq_div_iff hB1]; linarith
      have hprod : B0 * B1 < 0 := by
        have h1 : B0 = -B1 * x := by linarith
        rw [h1]
        have hsq : 0 < B1 ^ 2 := sq_pos_of_ne_zero hB1
        nlinarith
      exact ⟨hprod, hx_eq⟩
    · rintro ⟨hprod, rfl⟩
      have hB1 : B1 ≠ 0 := fun hb => by rw [hb, mul_zero] at hprod; exact lt_irrefl 0 hprod
      field_simp [hB1]
      ring
  · intro hB0 hB1
    have hpos : 0 < -B0 / B1 := div_pos_of_neg_of_neg (by linarith) hB1
    have hzero : betaGravBZ 0 B0 B1 (-B0 / B1) = 0 := by
      unfold betaGravBZ; field_simp [hB1.ne]; ring
    have hderiv : deriv (betaGravBZ 0 B0 B1) (-B0 / B1) = B0 ^ 2 / (-B1) := by
      rw [(betaGravBZ_hasDerivAt 0 B0 B1 (-B0 / B1)).2.1]
      field_simp [hB1.ne]
      ring
    exact ⟨hpos, hzero, hderiv, by rw [hderiv]; exact div_pos (sq_pos_of_pos hB0) (by linarith)⟩

/-- Exact discriminant positivity and root-sign separation under gravitational anti-screening
(`fg > 0`) whenever `B1 < 0` (covering BOTH the conformal window `B0 > 0` AND IR-free theories
`B0 ≤ 0`!): `B0² < Δ`, `|B0| < √Δ`, `0 < gravBZRootPos fg B0 B1`, and `gravBZRootNeg fg B0 B1 < 0`. -/
theorem betaGravBZ_antiscreening_disc_and_roots {fg B0 B1 : ℝ} (hfg : 0 < fg) (hB1 : B1 < 0) :
    B0 ^ 2 < gravBZDisc fg B0 B1 ∧
      0 < gravBZDisc fg B0 B1 ∧
      |B0| < Real.sqrt (gravBZDisc fg B0 B1) ∧
      0 < gravBZRootPos fg B0 B1 ∧
      gravBZRootNeg fg B0 B1 < 0 := by
  have hdisc_gt : B0 ^ 2 < gravBZDisc fg B0 B1 := by
    unfold gravBZDisc; nlinarith
  have hdisc_pos : 0 < gravBZDisc fg B0 B1 := lt_of_le_of_lt (sq_nonneg B0) hdisc_gt
  have habs_lt : |B0| < Real.sqrt (gravBZDisc fg B0 B1) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_lt_sqrt (sq_nonneg B0) hdisc_gt
  have hpos : 0 < gravBZRootPos fg B0 B1 := by
    unfold gravBZRootPos
    have hnum : -B0 - Real.sqrt (gravBZDisc fg B0 B1) < 0 := by
      linarith [neg_le_abs B0]
    exact div_pos_of_neg_of_neg hnum (by linarith)
  have hneg : gravBZRootNeg fg B0 B1 < 0 := by
    unfold gravBZRootNeg
    have hnum : 0 < -B0 + Real.sqrt (gravBZDisc fg B0 B1) := by
      linarith [le_abs_self B0]
    exact div_neg_of_pos_of_neg hnum (by linarith)
  exact ⟨hdisc_gt, hdisc_pos, habs_lt, hpos, hneg⟩

/-- Exact cubic factorization of `betaGravBZ fg B0 B1` whenever `B1 ≠ 0` and `0 ≤ gravBZDisc`:
`betaGravBZ fg B0 B1 x = -B1 * x * (x - gravBZRootPos fg B0 B1) * (x - gravBZRootNeg fg B0 B1)`. -/
theorem betaGravBZ_exact_factorization {fg B0 B1 : ℝ} (hB1 : B1 ≠ 0)
    (hdisc : 0 ≤ gravBZDisc fg B0 B1) (x : ℝ) :
    betaGravBZ fg B0 B1 x =
      -B1 * x * (x - gravBZRootPos fg B0 B1) * (x - gravBZRootNeg fg B0 B1) := by
  unfold betaGravBZ gravBZRootPos gravBZRootNeg
  have hsq : Real.sqrt (gravBZDisc fg B0 B1) ^ 2 = B0 ^ 2 - 4 * fg * B1 := by
    rw [Real.sq_sqrt hdisc]; rfl
  field_simp [hB1]
  linear_combination (-x) * hsq

/-- **Exact Existence & Uniqueness of the Positive Interacting Fixed Point (`fg > 0, B1 < 0`)**:
for ALL `fg > 0`, ALL `B1 < 0`, and EVERY `B0 : ℝ`:
- `x_* = gravBZRootPos fg B0 B1 > 0` is an exact zero of `betaGravBZ fg B0 B1`, and
- it is the UNIQUE strictly positive root on `(0, ∞)`! -/
theorem betaGravBZ_antiscreening_unique_pos_fp {fg B0 B1 : ℝ} (hfg : 0 < fg) (hB1 : B1 < 0) :
    0 < gravBZRootPos fg B0 B1 ∧
      betaGravBZ fg B0 B1 (gravBZRootPos fg B0 B1) = 0 ∧
      (∀ x > 0, betaGravBZ fg B0 B1 x = 0 ↔ x = gravBZRootPos fg B0 B1) ∧
      ∃! x : ℝ, 0 < x ∧ betaGravBZ fg B0 B1 x = 0 := by
  rcases betaGravBZ_antiscreening_disc_and_roots hfg hB1 (B0 := B0) with
    ⟨_, hdisc_pos, _, hpos, hneg⟩
  have hzero : betaGravBZ fg B0 B1 (gravBZRootPos fg B0 B1) = 0 := by
    rw [betaGravBZ_exact_factorization hB1.ne hdisc_pos.le]; ring
  have hiff : ∀ x > 0, betaGravBZ fg B0 B1 x = 0 ↔ x = gravBZRootPos fg B0 B1 := by
    intro x hx
    rw [betaGravBZ_exact_factorization hB1.ne hdisc_pos.le]
    constructor
    · intro h
      have h1 : x - gravBZRootNeg fg B0 B1 ≠ 0 := by linarith
      have h2 : -B1 * x ≠ 0 := by nlinarith
      have h3 : (-B1 * x) * (x - gravBZRootPos fg B0 B1) = 0 :=
        (mul_eq_zero.mp h).resolve_right h1
      have h4 : x - gravBZRootPos fg B0 B1 = 0 := (mul_eq_zero.mp h3).resolve_left h2
      linarith
    · rintro rfl; ring
  exact ⟨hpos, hzero, hiff,
    ⟨gravBZRootPos fg B0 B1, ⟨hpos, hzero⟩, fun x ⟨hx, h0⟩ => (hiff x hx).mp h0⟩⟩

/-- **Exact IR-Attractive Critical Slope at `x_*(fg) = gravBZRootPos fg B0 B1`**:
for ALL `fg > 0, B1 < 0`, and EVERY `B0 : ℝ`:
`deriv (betaGravBZ fg B0 B1) x_* = x_* * √(B0² - 4 fg B1) > 0`! -/
theorem betaGravBZ_antiscreening_ir_attractive_slope {fg B0 B1 : ℝ} (hfg : 0 < fg) (hB1 : B1 < 0) :
    let xStar := gravBZRootPos fg B0 B1
    deriv (betaGravBZ fg B0 B1) xStar = xStar * Real.sqrt (gravBZDisc fg B0 B1) ∧
      0 < deriv (betaGravBZ fg B0 B1) xStar := by
  dsimp only
  rcases betaGravBZ_antiscreening_disc_and_roots hfg hB1 (B0 := B0) with
    ⟨_, hdisc_pos, _, hpos, _⟩
  set s := Real.sqrt (gravBZDisc fg B0 B1)
  have hs_pos : 0 < s := Real.sqrt_pos.mpr hdisc_pos
  have hs_sq : s ^ 2 = B0 ^ 2 - 4 * fg * B1 := by
    dsimp [s]; rw [Real.sq_sqrt hdisc_pos.le]; rfl
  have heq : deriv (betaGravBZ fg B0 B1) (gravBZRootPos fg B0 B1) =
      gravBZRootPos fg B0 B1 * s := by
    rw [(betaGravBZ_hasDerivAt fg B0 B1 (gravBZRootPos fg B0 B1)).2.1]
    unfold gravBZRootPos
    change -fg - 2 * B0 * ((-B0 - s) / (2 * B1)) - 3 * B1 * ((-B0 - s) / (2 * B1)) ^ 2 =
      (-B0 - s) / (2 * B1) * s
    field_simp [hB1.ne]
    linear_combination (-1) * hs_sq
  exact ⟨heq, by rw [heq]; exact mul_pos hpos hs_pos⟩

/-- **Global Sign Partition on `(0, ∞)` under Gravitational Anti-Screening (`fg > 0, B1 < 0`)**:
- `0 < x < x_* ⟹ betaGravBZ fg B0 B1 x < 0` (UV-asymptotically-free basin flowing to `0` in UV
  and to `x_*` in IR);
- `x_* < x ⟹ 0 < betaGravBZ fg B0 B1 x` (supercritical regime flowing down to `x_*` in IR)! -/
theorem betaGravBZ_antiscreening_sign_partition {fg B0 B1 x : ℝ}
    (hfg : 0 < fg) (hB1 : B1 < 0) (hx : 0 < x) :
    (x < gravBZRootPos fg B0 B1 ↔ betaGravBZ fg B0 B1 x < 0) ∧
      (gravBZRootPos fg B0 B1 < x ↔ 0 < betaGravBZ fg B0 B1 x) := by
  rcases betaGravBZ_antiscreening_disc_and_roots hfg hB1 (B0 := B0) with
    ⟨_, hdisc_pos, _, _, hneg⟩
  rw [betaGravBZ_exact_factorization hB1.ne hdisc_pos.le]
  have hfac : 0 < (-B1 * x) * (x - gravBZRootNeg fg B0 B1) :=
    mul_pos (by nlinarith) (by linarith)
  have hrew : -B1 * x * (x - gravBZRootPos fg B0 B1) * (x - gravBZRootNeg fg B0 B1) =
      ((-B1 * x) * (x - gravBZRootNeg fg B0 B1)) * (x - gravBZRootPos fg B0 B1) := by ring
  rw [hrew]
  refine ⟨?_, ?_⟩
  · constructor
    · intro hlt; exact mul_neg_of_pos_of_neg hfac (by linarith)
    · intro hneg'; by_contra hge; push Not at hge
      exact not_lt.mpr (mul_nonneg hfac.le (by linarith)) hneg'
  · constructor
    · intro hgt; exact mul_pos hfac (by linarith)
    · intro hpos'; by_contra hle; push Not at hle
      exact not_lt.mpr (mul_nonpos_of_nonneg_of_nonpos hfac.le (by linarith)) hpos'

/-- **Exact Upward Shift & Strict Monotonicity of the Banks–Zaks IRFP Under Anti-Screening
(`fg > 0`)**:
1. Inside the conformal window (`B0 > 0, B1 < 0`), turning on ANY `fg > 0` STRICTLY shifts the IR
   fixed point UPWARD above the gravity-free Banks–Zaks value:
   `0 < -B0 / B1 < gravBZRootPos fg B0 B1`;
2. For ALL `B0 : ℝ, B1 < 0` and `0 ≤ fg₁ < fg₂`, `gravBZRootPos fg₁ B0 B1 < gravBZRootPos fg₂ B0 B1`! -/
theorem betaGravBZ_antiscreening_shifts_bz_upward {B0 B1 : ℝ} (hB1 : B1 < 0) :
    (0 < B0 → ∀ fg > 0, 0 < -B0 / B1 ∧ -B0 / B1 < gravBZRootPos fg B0 B1) ∧
      (∀ fg₁ fg₂ : ℝ, 0 ≤ fg₁ → fg₁ < fg₂ →
        gravBZRootPos fg₁ B0 B1 < gravBZRootPos fg₂ B0 B1) := by
  constructor
  · intro hB0 fg hfg
    have hbz : 0 < -B0 / B1 := div_pos_of_neg_of_neg (by linarith) hB1
    have habs := (betaGravBZ_antiscreening_disc_and_roots hfg hB1 (B0 := B0)).2.2.1
    have hgt : B0 < Real.sqrt (gravBZDisc fg B0 B1) := by
      rwa [abs_of_pos hB0] at habs
    refine ⟨hbz, ?_⟩
    unfold gravBZRootPos
    have hdiff : (-B0 - Real.sqrt (gravBZDisc fg B0 B1)) / (2 * B1) - (-B0 / B1) =
        (Real.sqrt (gravBZDisc fg B0 B1) - B0) / (-2 * B1) := by
      field_simp [hB1.ne]; ring
    have hpos : 0 < (Real.sqrt (gravBZDisc fg B0 B1) - B0) / (-2 * B1) :=
      div_pos (by linarith) (by linarith)
    linarith
  · intro fg₁ fg₂ hfg₁ hlt
    have hd1_nn : 0 ≤ gravBZDisc fg₁ B0 B1 := by unfold gravBZDisc; nlinarith [sq_nonneg B0]
    have hd_lt : gravBZDisc fg₁ B0 B1 < gravBZDisc fg₂ B0 B1 := by
      unfold gravBZDisc; nlinarith
    have hsqrt_lt : Real.sqrt (gravBZDisc fg₁ B0 B1) < Real.sqrt (gravBZDisc fg₂ B0 B1) :=
      Real.sqrt_lt_sqrt hd1_nn hd_lt
    unfold gravBZRootPos
    have hdiff : (-B0 - Real.sqrt (gravBZDisc fg₂ B0 B1)) / (2 * B1) -
        (-B0 - Real.sqrt (gravBZDisc fg₁ B0 B1)) / (2 * B1) =
        (Real.sqrt (gravBZDisc fg₂ B0 B1) - Real.sqrt (gravBZDisc fg₁ B0 B1)) / (-2 * B1) := by
      field_simp [hB1.ne]; ring
    have hpos : 0 < (Real.sqrt (gravBZDisc fg₂ B0 B1) - Real.sqrt (gravBZDisc fg₁ B0 B1)) /
        (-2 * B1) :=
      div_pos (by linarith) (by linarith)
    linarith

/-- **IR-Free Non-Abelian / QED Asymptotic Safety Dichotomy (`B0 < 0, B1 < 0`)**:
an IR-free theory (`B0 < 0, B1 < 0`, e.g., non-Abelian `N_f > nfAF` or QED) acquires a strictly
positive interacting asymptotic-safety fixed point IF AND ONLY IF quantum gravity is strictly
anti-screening (`fg > 0`)! -/
theorem betaGravBZ_ir_free_asymptotic_safety_iff {fg B0 B1 : ℝ} (hB0 : B0 < 0) (hB1 : B1 < 0) :
    (∃ x > 0, betaGravBZ fg B0 B1 x = 0) ↔ 0 < fg := by
  constructor
  · rintro ⟨x, hx, h0⟩
    by_contra hle
    push Not at hle
    have hpos : 0 < betaGravBZ fg B0 B1 x := by
      unfold betaGravBZ
      have h1 : 0 ≤ (-fg) * x := mul_nonneg (by linarith) hx.le
      have h2 : 0 < (-B0) * x ^ 2 := mul_pos (by linarith) (sq_pos_of_pos hx)
      have h3 : 0 < (-B1) * x ^ 3 := mul_pos (by linarith) (pow_pos hx 3)
      linarith
    exact hpos.ne' h0
  · intro hfg
    exact ⟨gravBZRootPos fg B0 B1, (betaGravBZ_antiscreening_unique_pos_fp hfg hB1).1,
      (betaGravBZ_antiscreening_unique_pos_fp hfg hB1).2.1⟩

/-- **Conformal-Window Screening Merger & Annihilation Classification (`B0 > 0, B1 < 0, fg < 0`)**:
inside the conformal window (`B0 > 0, B1 < 0`), let `fg_crit = B0² / (4 B1) < 0`:
1. (**Strong Screening Annihilation `fg < fg_crit`**): `gravBZDisc < 0`, so the Banks–Zaks fixed
   point is completely annihilated (NO positive real fixed point exists!);
2. (**Weak Screening Bifurcation `fg_crit < fg < 0`**): TWO distinct positive fixed points exist,
   `0 < gravBZRootNeg < -B0 / (2 B1) < gravBZRootPos < -B0 / B1` (a UV-attractive lower root and
   an IR-attractive upper root)! -/
theorem betaGravBZ_conformal_window_screening_classification {fg B0 B1 : ℝ}
    (hB0 : 0 < B0) (hB1 : B1 < 0) :
    (fg < B0 ^ 2 / (4 * B1) → ¬ ∃ x > 0, betaGravBZ fg B0 B1 x = 0) ∧
      (B0 ^ 2 / (4 * B1) < fg → fg < 0 →
        0 < gravBZRootNeg fg B0 B1 ∧
        gravBZRootNeg fg B0 B1 < -B0 / (2 * B1) ∧
        -B0 / (2 * B1) < gravBZRootPos fg B0 B1 ∧
        gravBZRootPos fg B0 B1 < -B0 / B1 ∧
        betaGravBZ fg B0 B1 (gravBZRootNeg fg B0 B1) = 0 ∧
        betaGravBZ fg B0 B1 (gravBZRootPos fg B0 B1) = 0) := by
  constructor
  · intro hlt
    have h4B1 : 4 * B1 < 0 := by linarith
    have hmul : 4 * B1 * fg > B0 ^ 2 := by
      have := mul_lt_mul_of_neg_left hlt h4B1
      rwa [mul_div_cancel₀ _ h4B1.ne] at this
    have hdisc_neg : gravBZDisc fg B0 B1 < 0 := by unfold gravBZDisc; linarith
    exact (betaGravBZ_no_pos_fp_of_disc_neg hdisc_neg).2
  · intro hgt hfg
    have h4B1 : 4 * B1 < 0 := by linarith
    have hmul : 4 * B1 * fg < B0 ^ 2 := by
      have := mul_lt_mul_of_neg_left hgt h4B1
      rwa [mul_div_cancel₀ _ h4B1.ne] at this
    have hdisc_pos : 0 < gravBZDisc fg B0 B1 := by unfold gravBZDisc; linarith
    have hdisc_lt : gravBZDisc fg B0 B1 < B0 ^ 2 := by unfold gravBZDisc; nlinarith
    have hs_pos : 0 < Real.sqrt (gravBZDisc fg B0 B1) := Real.sqrt_pos.mpr hdisc_pos
    have hs_lt : Real.sqrt (gravBZDisc fg B0 B1) < B0 := by
      conv_rhs => rw [← Real.sqrt_sq hB0.le]
      exact Real.sqrt_lt_sqrt hdisc_pos.le hdisc_lt
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · unfold gravBZRootNeg
      exact div_pos_of_neg_of_neg (by linarith) (by linarith)
    · unfold gravBZRootNeg
      have hdiff : -B0 / (2 * B1) - (-B0 + Real.sqrt (gravBZDisc fg B0 B1)) / (2 * B1) =
          Real.sqrt (gravBZDisc fg B0 B1) / (-2 * B1) := by field_simp [hB1.ne]; ring
      have hpos : 0 < Real.sqrt (gravBZDisc fg B0 B1) / (-2 * B1) := div_pos hs_pos (by linarith)
      linarith
    · unfold gravBZRootPos
      have hdiff : (-B0 - Real.sqrt (gravBZDisc fg B0 B1)) / (2 * B1) - -B0 / (2 * B1) =
          Real.sqrt (gravBZDisc fg B0 B1) / (-2 * B1) := by field_simp [hB1.ne]; ring
      have hpos : 0 < Real.sqrt (gravBZDisc fg B0 B1) / (-2 * B1) := div_pos hs_pos (by linarith)
      linarith
    · unfold gravBZRootPos
      have hdiff : -B0 / B1 - (-B0 - Real.sqrt (gravBZDisc fg B0 B1)) / (2 * B1) =
          (B0 - Real.sqrt (gravBZDisc fg B0 B1)) / (-2 * B1) := by field_simp [hB1.ne]; ring
      have hpos : 0 < (B0 - Real.sqrt (gravBZDisc fg B0 B1)) / (-2 * B1) :=
        div_pos (by linarith) (by linarith)
      linarith
    · rw [betaGravBZ_exact_factorization hB1.ne hdisc_pos.le]; ring
    · rw [betaGravBZ_exact_factorization hB1.ne hdisc_pos.le]; ring

/-- **Critical Fixed-Point Collision (`fg = B0² / (4 B1)`)**:
at the exact boundary `fg = B0² / (4 B1)` (`B0 > 0, B1 < 0`), `gravBZDisc = 0` and
`x_coll = -B0 / (2 B1) > 0` is an exact degenerate double fixed point (`β = 0 ∧ β' = 0`)! -/
theorem betaGravBZ_screening_conformal_collision {B0 B1 : ℝ} (hB0 : 0 < B0) (hB1 : B1 < 0) :
    let fg_c := B0 ^ 2 / (4 * B1)
    let x_c := -B0 / (2 * B1)
    gravBZDisc fg_c B0 B1 = 0 ∧
      0 < x_c ∧
      betaGravBZ fg_c B0 B1 x_c = 0 ∧
      deriv (betaGravBZ fg_c B0 B1) x_c = 0 := by
  dsimp only
  refine ⟨?_, div_pos_of_neg_of_neg (by linarith) (by linarith), ?_, ?_⟩
  · unfold gravBZDisc; field_simp [hB1.ne]; ring
  · unfold betaGravBZ; field_simp [hB1.ne]; ring
  · rw [(betaGravBZ_hasDerivAt (B0 ^ 2 / (4 * B1)) B0 B1 (-B0 / (2 * B1))).2.1]
    field_simp [hB1.ne]
    ring

/-- **Screening vs. QCD-Like UV Fixed Point (`fg < 0, B0 > 0, B1 > 0`)**:
when gravitational screening competes against an asymptotically free QCD-like gauge theory
(`B0 > 0, B1 > 0`), `gravBZRootNeg fg B0 B1 > 0` is a unique positive UV-attractive fixed point
with strictly negative slope `deriv = -x_* √Δ < 0`! -/
theorem betaGravBZ_screening_qcd_uvfp {fg B0 B1 : ℝ} (hfg : fg < 0) (hB0 : 0 < B0) (hB1 : 0 < B1) :
    let xStar := gravBZRootNeg fg B0 B1
    0 < xStar ∧
      betaGravBZ fg B0 B1 xStar = 0 ∧
      deriv (betaGravBZ fg B0 B1) xStar = -xStar * Real.sqrt (gravBZDisc fg B0 B1) ∧
      deriv (betaGravBZ fg B0 B1) xStar < 0 := by
  dsimp only
  have hdisc_gt : B0 ^ 2 < gravBZDisc fg B0 B1 := by unfold gravBZDisc; nlinarith
  have hdisc_pos : 0 < gravBZDisc fg B0 B1 := lt_of_le_of_lt (sq_nonneg B0) hdisc_gt
  set s := Real.sqrt (gravBZDisc fg B0 B1)
  have hs_pos : 0 < s := Real.sqrt_pos.mpr hdisc_pos
  have hs_gt : B0 < s := by
    rw [← Real.sqrt_sq hB0.le]; exact Real.sqrt_lt_sqrt (sq_nonneg B0) hdisc_gt
  have hs_sq : s ^ 2 = B0 ^ 2 - 4 * fg * B1 := by
    dsimp [s]; rw [Real.sq_sqrt hdisc_pos.le]; rfl
  have hx_pos : 0 < gravBZRootNeg fg B0 B1 := by
    unfold gravBZRootNeg
    exact div_pos (by linarith) (by linarith)
  have hzero : betaGravBZ fg B0 B1 (gravBZRootNeg fg B0 B1) = 0 := by
    rw [betaGravBZ_exact_factorization hB1.ne' hdisc_pos.le]; ring
  have hd : deriv (betaGravBZ fg B0 B1) (gravBZRootNeg fg B0 B1) =
      -gravBZRootNeg fg B0 B1 * s := by
    rw [(betaGravBZ_hasDerivAt fg B0 B1 (gravBZRootNeg fg B0 B1)).2.1]
    unfold gravBZRootNeg
    change -fg - 2 * B0 * ((-B0 + s) / (2 * B1)) - 3 * B1 * ((-B0 + s) / (2 * B1)) ^ 2 =
      -((-B0 + s) / (2 * B1)) * s
    field_simp [hB1.ne']
    linear_combination (-1) * hs_sq
  exact ⟨hx_pos, hzero, hd, by rw [hd]; nlinarith⟩

end GravityModifiedTwoLoopRG

end Pillar1SU2WeightedSDAndGravityRG

/-! ## Pillar 2 (`N08b`): Exact Real-Space RG Blocking Fixed-Point Observer Invariance & `SU(2)` Staggered Conformal-Window Classification (`arXiv:1111.4104`, `arXiv:2204.04801`) -/

section Pillar2RGBlockingAndSU2ConformalWindow

/-! ### 2A. Exact Real-Space RG Blocking Step Map, Linear Stability, & Continuous ODE Observer-Scale Invariance -/

section RealSpaceRGBlocking

/-- Discrete real-space RG blocking step map `R_b(x) = x - (ln b) * β(x)` at coarse-graining
scale factor `b > 0` generated by a coupling beta function `β : ℝ → ℝ` (`μ dx/dμ = β(x)` so
blocking `a ↦ b a`, `μ ↦ μ / b` shifts `x` by `-(ln b) β(x)`). -/
def rgBlockStep (β : ℝ → ℝ) (b x : ℝ) : ℝ :=
  x - Real.log b * β x

/-- Trivial `b = 1` blocking acts as the identity map `R_1(x) = x`. -/
theorem rgBlockStep_one_eq_id (β : ℝ → ℝ) (x : ℝ) :
    rgBlockStep β 1 x = x := by
  unfold rgBlockStep
  simp

/-- **Exact Observer-Resolution Fixed-Point Equivalence (`N04` / `N08b`)**:
for EVERY nontrivial coarse-graining factor `b > 1` (`ln b > 0`) and EVERY coupling `x : ℝ`,
observer-resolution invariance `R_b(x) = x` holds IF AND ONLY IF `x` is an RG fixed point
`β(x) = 0`! -/
theorem rgBlockStep_fixed_point_iff (β : ℝ → ℝ) {b : ℝ} (hb : 1 < b) (x : ℝ) :
    rgBlockStep β b x = x ↔ β x = 0 := by
  have hlog : 0 < Real.log b := Real.log_pos hb
  unfold rgBlockStep
  constructor
  · intro h
    have hmul : Real.log b * β x = 0 := by linarith
    exact (mul_eq_zero.mp hmul).resolve_left hlog.ne'
  · intro h0
    rw [h0, mul_zero, sub_zero]

/-- Exact iterate preservation: if `β x_* = 0`, then EVERY `n`-fold blocking step
`(rgBlockStep β b)^[n] x_* = x_*` leaves the fixed point strictly invariant! -/
theorem rgBlockStep_iterate_fixed_point {β : ℝ → ℝ} {xStar : ℝ} (hfp : β xStar = 0)
    (b : ℝ) (n : ℕ) :
    (rgBlockStep β b)^[n] xStar = xStar := by
  induction n with
  | zero => rfl
  | succ k ih =>
      rw [Function.iterate_succ_apply', ih]
      unfold rgBlockStep
      rw [hfp, mul_zero, sub_zero]

/-- Exact RG blocking flow direction for `b > 1`:
- `β x < 0` (asymptotically free) `↔ x < R_b(x)` (coupling grows in the IR under blocking);
- `0 < β x` (IR-free / above IRFP) `↔ R_b(x) < x` (coupling shrinks in the IR under blocking)! -/
theorem rgBlockStep_direction_iff (β : ℝ → ℝ) {b : ℝ} (hb : 1 < b) (x : ℝ) :
    (x < rgBlockStep β b x ↔ β x < 0) ∧ (rgBlockStep β b x < x ↔ 0 < β x) := by
  have hlog : 0 < Real.log b := Real.log_pos hb
  unfold rgBlockStep
  constructor
  · constructor
    · intro hlt
      have hneg : Real.log b * β x < 0 := by linarith
      nlinarith
    · intro hneg
      have hmul : Real.log b * β x < 0 := mul_neg_of_pos_of_neg hlog hneg
      linarith
  · constructor
    · intro hlt
      have hpos : 0 < Real.log b * β x := by linarith
      nlinarith
    · intro hpos
      have hmul : 0 < Real.log b * β x := mul_pos hlog hpos
      linarith

/-- Exact derivative of the RG blocking map:
if `HasDerivAt β β' x`, then `HasDerivAt (rgBlockStep β b) (1 - ln b * β') x` and
`deriv (rgBlockStep β b) x = 1 - ln b * β'`. -/
theorem rgBlockStep_hasDerivAt {β : ℝ → ℝ} {β' x : ℝ} (hβ : HasDerivAt β β' x) (b : ℝ) :
    HasDerivAt (rgBlockStep β b) (1 - Real.log b * β') x ∧
      deriv (rgBlockStep β b) x = 1 - Real.log b * β' := by
  have hd : HasDerivAt (rgBlockStep β b) (1 - Real.log b * β') x :=
    (hasDerivAt_id x).sub (hβ.const_mul (Real.log b))
  exact ⟨hd, hd.deriv⟩

/-- **Exact Linear Stability Contraction Criterion at an IR-Attractive Fixed Point (`b > 1`)**:
`|1 - (ln b) * β'| < 1 ↔ 0 < (ln b) * β' ∧ (ln b) * β' < 2`
(equivalently `0 < β' ∧ β' < 2 / ln b`), and `0 < 1 - (ln b) * β' < 1 ↔ 0 < (ln b) * β' < 1`! -/
theorem rgBlockStep_ir_contraction_iff {b : ℝ} (hb : 1 < b) (β' : ℝ) :
    (|1 - Real.log b * β'| < 1 ↔ 0 < Real.log b * β' ∧ Real.log b * β' < 2) ∧
      (|1 - Real.log b * β'| < 1 ↔ 0 < β' ∧ β' < 2 / Real.log b) := by
  have hlog : 0 < Real.log b := Real.log_pos hb
  have h1 : |1 - Real.log b * β'| < 1 ↔ 0 < Real.log b * β' ∧ Real.log b * β' < 2 := by
    rw [abs_lt]
    constructor <;> rintro ⟨ha, hb'⟩ <;> exact ⟨by linarith, by linarith⟩
  refine ⟨h1, h1.trans ?_⟩
  constructor
  · rintro ⟨hp, h2⟩
    refine ⟨by nlinarith, (lt_div_iff₀ hlog).mpr (by linarith)⟩
  · rintro ⟨hp, h2⟩
    have hm : β' * Real.log b < 2 := (lt_div_iff₀ hlog).mp h2
    exact ⟨mul_pos hlog hp, by linarith⟩

/-- **Exact Linear Expansion at a UV-Attractive Fixed Point (`b > 1, β' < 0`)**:
at any UV-attractive fixed point (`β' < 0`), IR coarse-graining (`b > 1`) strictly expands
perturbations: `1 < 1 - (ln b) * β'` and `1 < |1 - (ln b) * β'|`! -/
theorem rgBlockStep_uv_expansion_of_neg_deriv {b β' : ℝ} (hb : 1 < b) (hneg : β' < 0) :
    1 < 1 - Real.log b * β' ∧ 1 < |1 - Real.log b * β'| := by
  have hlog : 0 < Real.log b := Real.log_pos hb
  have hgt : 1 < 1 - Real.log b * β' := by nlinarith
  exact ⟨hgt, by rwa [abs_of_pos (by linarith)]⟩

/-- **Local Nonlinear Contraction Around an IR-Attractive RG Fixed Point**:
if `β x_* = 0`, `HasDerivAt β β' x_*`, `b > 1`, and `0 < (ln b) * β' < 2`, then there exist a
contraction factor `c ∈ (0, 1)` and radius `δ > 0` such that EVERY `x` within `δ` of `x_*` obeys
`|R_b(x) - x_*| ≤ c * |x - x_*|` (strictly contracting for all `x ≠ x_*`)! -/
theorem rgBlockStep_local_contraction {β : ℝ → ℝ} {b xStar β' : ℝ}
    (hb : 1 < b) (hfp : β xStar = 0) (hβ : HasDerivAt β β' xStar)
    (h0 : 0 < Real.log b * β') (h2 : Real.log b * β' < 2) :
    ∃ c : ℝ, 0 < c ∧ c < 1 ∧ ∃ δ : ℝ, 0 < δ ∧
      ∀ x : ℝ, |x - xStar| < δ →
        |rgBlockStep β b x - xStar| ≤ c * |x - xStar| ∧
        (x ≠ xStar → |rgBlockStep β b x - xStar| < |x - xStar|) := by
  set L : ℝ := 1 - Real.log b * β'
  have hL : |L| < 1 := (rgBlockStep_ir_contraction_iff hb β').1.mpr ⟨h0, h2⟩
  set c : ℝ := (1 + |L|) / 2
  have hc0 : 0 < c := by dsimp [c]; linarith [abs_nonneg L]
  have hc1 : c < 1 := by dsimp [c]; linarith
  set ε : ℝ := (1 - |L|) / 2
  have hε : 0 < ε := by dsimp [ε]; linarith
  have hR : HasDerivAt (rgBlockStep β b) L xStar := (rgBlockStep_hasDerivAt hβ b).1
  have hRfp : rgBlockStep β b xStar = xStar := (rgBlockStep_fixed_point_iff β hb xStar).mpr hfp
  have hslope := hasDerivAt_iff_tendsto_slope_zero.mp hR
  have hlim : Filter.Tendsto (fun t : ℝ => t⁻¹ * (rgBlockStep β b (xStar + t) - xStar))
      (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds L) := by
    simpa [smul_eq_mul, hRfp] using hslope
  rcases Metric.tendsto_nhdsWithin_nhds.mp hlim ε hε with ⟨δ, hδ, hball⟩
  refine ⟨c, hc0, hc1, δ, hδ, fun x hx => ?_⟩
  by_cases heq : x = xStar
  · subst heq
    rw [hRfp, sub_self, abs_zero, mul_zero]
    exact ⟨le_rfl, fun h => (h rfl).elim⟩
  · set t : ℝ := x - xStar
    have ht_ne : t ≠ 0 := sub_ne_zero.mpr heq
    have ht_dist : dist t 0 < δ := by
      rw [Real.dist_eq, sub_zero]; exact hx
    have hdist := hball (Set.mem_compl_singleton_iff.mpr ht_ne) ht_dist
    rw [Real.dist_eq] at hdist
    have hxt : xStar + t = x := by dsimp [t]; ring
    rw [hxt] at hdist
    have htri : |t⁻¹ * (rgBlockStep β b x - xStar)| ≤ |L| + ε := by
      have h1 := abs_sub_abs_le_abs_sub (t⁻¹ * (rgBlockStep β b x - xStar)) L
      linarith
    have hmul : |rgBlockStep β b x - xStar| ≤ (|L| + ε) * |t| := by
      rw [abs_mul, abs_inv] at htri
      have ht_pos : 0 < |t| := abs_pos.mpr ht_ne
      have hm := mul_le_mul_of_nonneg_right htri ht_pos.le
      have hcancel : |t|⁻¹ * |rgBlockStep β b x - xStar| * |t| = |rgBlockStep β b x - xStar| := by
        field_simp [ht_pos.ne']
      linarith
    have hceq : |L| + ε = c := by dsimp [c, ε]; ring
    rw [hceq] at hmul
    exact ⟨hmul, fun _ => lt_of_le_of_lt hmul (by nlinarith [abs_pos.mpr ht_ne])⟩

/-- **Local Nonlinear Expansion Around a UV-Attractive RG Fixed Point (`b > 1, β' < 0`)**:
if `β x_* = 0`, `HasDerivAt β β' x_*`, `b > 1`, and `β' < 0`, then there exists `δ > 0` such that
EVERY perturbed coupling `0 < |x - x_*| < δ` is pushed STRICTLY farther away from `x_*` under
coarse-graining `R_b`! -/
theorem rgBlockStep_local_expansion {β : ℝ → ℝ} {b xStar β' : ℝ}
    (hb : 1 < b) (hfp : β xStar = 0) (hβ : HasDerivAt β β' xStar) (hneg : β' < 0) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ x : ℝ, 0 < |x - xStar| → |x - xStar| < δ →
      |x - xStar| < |rgBlockStep β b x - xStar| := by
  set L : ℝ := 1 - Real.log b * β'
  have hL : 1 < L := (rgBlockStep_uv_expansion_of_neg_deriv hb hneg).1
  set ε : ℝ := (L - 1) / 2
  have hε : 0 < ε := by dsimp [ε]; linarith
  have hR : HasDerivAt (rgBlockStep β b) L xStar := (rgBlockStep_hasDerivAt hβ b).1
  have hRfp : rgBlockStep β b xStar = xStar := (rgBlockStep_fixed_point_iff β hb xStar).mpr hfp
  have hslope := hasDerivAt_iff_tendsto_slope_zero.mp hR
  have hlim : Filter.Tendsto (fun t : ℝ => t⁻¹ * (rgBlockStep β b (xStar + t) - xStar))
      (nhdsWithin 0 {(0 : ℝ)}ᶜ) (nhds L) := by
    simpa [smul_eq_mul, hRfp] using hslope
  rcases Metric.tendsto_nhdsWithin_nhds.mp hlim ε hε with ⟨δ, hδ, hball⟩
  refine ⟨δ, hδ, fun x hpos hx => ?_⟩
  set t : ℝ := x - xStar
  have ht_ne : t ≠ 0 := abs_pos.mp hpos
  have ht_dist : dist t 0 < δ := by
    rw [Real.dist_eq, sub_zero]; exact hx
  have hdist := hball (Set.mem_compl_singleton_iff.mpr ht_ne) ht_dist
  rw [Real.dist_eq] at hdist
  have hxt : xStar + t = x := by dsimp [t]; ring
  rw [hxt] at hdist
  have hlow : (L + 1) / 2 < |t⁻¹ * (rgBlockStep β b x - xStar)| := by
    have h1 := abs_sub_abs_le_abs_sub L (t⁻¹ * (rgBlockStep β b x - xStar))
    rw [abs_sub_comm] at hdist
    rw [abs_of_pos (by linarith : 0 < L)] at h1
    dsimp [ε] at hdist
    linarith
  rw [abs_mul, abs_inv] at hlow
  have hm := mul_lt_mul_of_pos_right hlow hpos
  have hcancel : |t|⁻¹ * |rgBlockStep β b x - xStar| * |t| = |rgBlockStep β b x - xStar| := by
    field_simp [hpos.ne']
  have hgt1 : 1 < (L + 1) / 2 := by linarith
  nlinarith

/-- **Continuous RG ODE Fixed-Point Constancy Equivalence**:
the constant RG trajectory `g(t) ≡ x_*` solves the continuous RG flow equation
`∀ t, HasDerivAt g (β (g t)) t` IF AND ONLY IF `β x_* = 0`! -/
theorem rgOde_const_iff_fixed_point (β : ℝ → ℝ) (xStar : ℝ) :
    (∀ t : ℝ, HasDerivAt (fun _ : ℝ => xStar) (β xStar) t) ↔ β xStar = 0 := by
  constructor
  · intro h
    have h0 : HasDerivAt (fun _ : ℝ => xStar) 0 0 := hasDerivAt_const 0 xStar
    exact (h 0).unique h0
  · intro h0 t
    rw [h0]
    exact hasDerivAt_const t xStar

/-- **Strict Monotonicity of Continuous RG Flow on Positive-Beta Intervals**:
if `g` solves `g'(t) = β(g t)` on `(a, c)` and `0 < β (g t)` on `(a, c)`, then `g` is strictly
increasing on `(a, c)` — so any coarse-graining `t ↦ t - ln b` (`b > 1`) strictly shifts `g`! -/
theorem rgOde_strictMono_on_pos_interval {β g : ℝ → ℝ} {a c : ℝ}
    (hode : ∀ t ∈ Set.Ioo a c, HasDerivAt g (β (g t)) t)
    (hpos : ∀ t ∈ Set.Ioo a c, 0 < β (g t)) :
    StrictMonoOn g (Set.Ioo a c) := by
  refine strictMonoOn_of_deriv_pos (convex_Ioo a c) ?_ ?_
  · exact fun t ht => (hode t ht).continuousAt.continuousWithinAt
  · intro t ht
    rw [interior_Ioo] at ht
    rw [(hode t ht).deriv]
    exact hpos t ht

/-- **Strict Anti-Monotonicity of Continuous RG Flow on Negative-Beta Intervals**:
if `g` solves `g'(t) = β(g t)` on `(a, c)` and `β (g t) < 0` on `(a, c)`, then `g` is strictly
decreasing on `(a, c)` (asymptotically free running: coarse-graining `t ↦ t - ln b` strictly
increases `g`)! -/
theorem rgOde_strictAnti_on_neg_interval {β g : ℝ → ℝ} {a c : ℝ}
    (hode : ∀ t ∈ Set.Ioo a c, HasDerivAt g (β (g t)) t)
    (hneg : ∀ t ∈ Set.Ioo a c, β (g t) < 0) :
    StrictAntiOn g (Set.Ioo a c) := by
  refine strictAntiOn_of_deriv_neg (convex_Ioo a c) ?_ ?_
  · exact fun t ht => (hode t ht).continuousAt.continuousWithinAt
  · intro t ht
    rw [interior_Ioo] at ht
    rw [(hode t ht).deriv]
    exact hneg t ht

/-- **Universal Zero-Free Interval Monotonicity Theorem (No Observer-Scale Invariance Away from
Fixed Points)**:
if `β` is continuous and never vanishes on an open coupling interval `(u, v)`, then ANY continuous
RG trajectory `g` solving `g'(t) = β(g t)` inside `(u, v)` on `(a, c)` is strictly monotonic
(either `StrictMonoOn` or `StrictAntiOn`) and hence satisfies `g(t₁) ≠ g(t₂)` for ALL `t₁ ≠ t₂`! -/
theorem rgOde_monotone_on_zero_free_interval {β g : ℝ → ℝ} {a c u v : ℝ}
    (hβcont : ContinuousOn β (Set.Ioo u v))
    (hnozero : ∀ x ∈ Set.Ioo u v, β x ≠ 0)
    (hode : ∀ t ∈ Set.Ioo a c, HasDerivAt g (β (g t)) t)
    (hmem : ∀ t ∈ Set.Ioo a c, g t ∈ Set.Ioo u v) :
    (StrictMonoOn g (Set.Ioo a c) ∨ StrictAntiOn g (Set.Ioo a c)) ∧
      ∀ t₁ ∈ Set.Ioo a c, ∀ t₂ ∈ Set.Ioo a c, t₁ ≠ t₂ → g t₁ ≠ g t₂ := by
  have hsign : (∀ x ∈ Set.Ioo u v, 0 < β x) ∨ (∀ x ∈ Set.Ioo u v, β x < 0) := by
    by_contra hmix
    push Not at hmix
    rcases hmix with ⟨⟨x₁, hx₁, hle1⟩, ⟨x₂, hx₂, hge2⟩⟩
    have hneg1 : β x₁ < 0 := lt_of_le_of_ne hle1 (hnozero x₁ hx₁)
    have hpos2 : 0 < β x₂ := lt_of_le_of_ne hge2 (Ne.symm (hnozero x₂ hx₂))
    have hsub : Set.uIcc x₁ x₂ ⊆ Set.Ioo u v := by
      intro z hz
      rw [Set.mem_uIcc] at hz
      rcases hz with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact ⟨lt_of_lt_of_le hx₁.1 h1, lt_of_le_of_lt h2 hx₂.2⟩
      · exact ⟨lt_of_lt_of_le hx₂.1 h1, lt_of_le_of_lt h2 hx₁.2⟩
    have hcont_seg : ContinuousOn β (Set.uIcc x₁ x₂) := hβcont.mono hsub
    have hzero_mem : (0 : ℝ) ∈ Set.uIcc (β x₁) (β x₂) := by
      rw [Set.mem_uIcc]; exact Or.inl ⟨hneg1.le, hpos2.le⟩
    rcases intermediate_value_uIcc hcont_seg hzero_mem with ⟨z, hz, hβz⟩
    exact hnozero z (hsub hz) hβz
  have hmono : StrictMonoOn g (Set.Ioo a c) ∨ StrictAntiOn g (Set.Ioo a c) := by
    rcases hsign with hpos | hneg
    · exact Or.inl (rgOde_strictMono_on_pos_interval hode fun t ht => hpos (g t) (hmem t ht))
    · exact Or.inr (rgOde_strictAnti_on_neg_interval hode fun t ht => hneg (g t) (hmem t ht))
  refine ⟨hmono, fun t₁ ht₁ t₂ ht₂ hne => ?_⟩
  rcases hmono with hm | ha
  · exact hm.injOn.ne ht₁ ht₂ hne
  · exact ha.injOn.ne ht₁ ht₂ hne

/-- **Banks–Zaks IRFP Blocking Contraction Specialization (`RenormalizationAndRunning.beta2Loop`)**:
for ANY conformal-window theory (`b0 > 0, b1 < 0`), the Banks–Zaks IR fixed point
`u_* = gStarSq b0 b1` is an exact blocking fixed point for ALL `b > 0`, and strictly linearly
contractive (`|deriv (rgBlockStep ...) u_*| < 1`) whenever `0 < ln b * (-2 β₀² / β₁) < 2`! -/
theorem rgBlockStep_beta2Loop_bz_contraction {b0 b1 b : ℝ} (hb0 : 0 < b0) (hb1 : b1 < 0)
    (hb : 1 < b) (hstep : Real.log b * (-(2 * (beta0Phys b0) ^ 2 / beta1Phys b1)) < 2) :
    let β := beta2Loop (beta0Phys b0) (beta1Phys b1)
    let uStar := gStarSq b0 b1
    rgBlockStep β b uStar = uStar ∧
      |deriv (rgBlockStep β b) uStar| < 1 := by
  dsimp only
  set β := beta2Loop (beta0Phys b0) (beta1Phys b1)
  set uStar := gStarSq b0 b1
  have hfp : β uStar = 0 := (beta2Loop_at_gStarSq_zero_and_unique b0 hb1.ne uStar).1
  have hd_val := beta2LoopDeriv_at_gStarSq_pos hb0 hb1
  have hderiv : HasDerivAt β (-(2 * (beta0Phys b0) ^ 2 / beta1Phys b1)) uStar := by
    rw [← hd_val.1]
    exact beta2Loop_hasDerivAt (beta0Phys b0) (beta1Phys b1) uStar
  refine ⟨(rgBlockStep_fixed_point_iff β hb uStar).mpr hfp, ?_⟩
  rw [(rgBlockStep_hasDerivAt hderiv b).2]
  have hpos : 0 < -(2 * (beta0Phys b0) ^ 2 / beta1Phys b1) := by rw [← hd_val.1]; exact hd_val.2.2
  exact (rgBlockStep_ir_contraction_iff hb _).1.mpr ⟨mul_pos (Real.log_pos hb) hpos, hstep⟩

/-- **Gravity-Modified 2-Loop Blocking Stability Specialization (`betaGravBZ`)**:
for `fg > 0, B1 < 0` and `b > 1`:
- At the Gaussian UVFP `x = 0`, `rgBlockStep` fixes `0` and strictly expands (`|deriv| > 1`);
- At the interacting IRFP `x_* = gravBZRootPos fg B0 B1`, `rgBlockStep` fixes `x_*` and strictly
  contracts (`|deriv| < 1`) whenever `Real.log b * (x_* * √Δ) < 2`! -/
theorem rgBlockStep_betaGravBZ_uv_and_ir_stability {fg B0 B1 b : ℝ}
    (hfg : 0 < fg) (hB1 : B1 < 0) (hb : 1 < b)
    (hstep : Real.log b * (gravBZRootPos fg B0 B1 * Real.sqrt (gravBZDisc fg B0 B1)) < 2) :
    let β := betaGravBZ fg B0 B1
    let xStar := gravBZRootPos fg B0 B1
    rgBlockStep β b 0 = 0 ∧
      1 < |deriv (rgBlockStep β b) 0| ∧
      rgBlockStep β b xStar = xStar ∧
      |deriv (rgBlockStep β b) xStar| < 1 := by
  dsimp only
  set β := betaGravBZ fg B0 B1
  set xStar := gravBZRootPos fg B0 B1
  have h0_fp : β 0 = 0 := (betaGravBZ_zero_and_factor fg B0 B1 0).1
  have h0_d : HasDerivAt β (-fg) 0 := by
    convert (betaGravBZ_hasDerivAt fg B0 B1 0).1 using 1; ring
  have hfp := (betaGravBZ_antiscreening_unique_pos_fp hfg hB1 (B0 := B0)).2.1
  have hir := betaGravBZ_antiscreening_ir_attractive_slope hfg hB1 (B0 := B0)
  have hir_d : HasDerivAt β (xStar * Real.sqrt (gravBZDisc fg B0 B1)) xStar := by
    have h1 := (betaGravBZ_hasDerivAt fg B0 B1 xStar).1
    have h2 := (betaGravBZ_hasDerivAt fg B0 B1 xStar).2.1
    rw [← hir.1, h2]
    exact h1
  have hpos_slope : 0 < xStar * Real.sqrt (gravBZDisc fg B0 B1) := by
    rw [← hir.1]; exact hir.2
  refine ⟨(rgBlockStep_fixed_point_iff β hb 0).mpr h0_fp, ?_,
          (rgBlockStep_fixed_point_iff β hb xStar).mpr hfp, ?_⟩
  · rw [(rgBlockStep_hasDerivAt h0_d b).2]
    exact (rgBlockStep_uv_expansion_of_neg_deriv hb (by linarith)).2
  · rw [(rgBlockStep_hasDerivAt hir_d b).2]
    exact (rgBlockStep_ir_contraction_iff hb _).1.mpr ⟨mul_pos (Real.log_pos hb) hpos_slope, hstep⟩

end RealSpaceRGBlocking

/-! ### 2B. Exact `SU(2)` Staggered Conformal-Window Classification (`N_f = 4 n_eo`, `arXiv:1111.4104`, `arXiv:2204.04801`) -/

section SU2StaggeredConformalWindow

/-- Number of continuum fundamental Dirac flavors represented by `n_eo` lattice staggered
fermion species in 4D: `staggeredNf n_eo = 4 * n_eo`. -/
def staggeredNf (n_eo : ℕ) : ℝ :=
  4 * (n_eo : ℝ)

/-- **Exact `SU(2)` 1-Loop Beta Values for Staggered Species `N_f ∈ {0, 4, 8, 12, 16}`**:
`b₀(2, 0) = 22/3 > 0`, `b₀(2, 4) = 14/3 > 0`, `b₀(2, 8) = 2 > 0`,
`b₀(2, 12) = -2/3 < 0`, `b₀(2, 16) = -10/3 < 0`! -/
theorem su2_b0Fund_staggered_exact :
    b0Fund 2 0 = 22 / 3 ∧ 0 < b0Fund 2 0 ∧
      b0Fund 2 4 = 14 / 3 ∧ 0 < b0Fund 2 4 ∧
      b0Fund 2 8 = 2 ∧ 0 < b0Fund 2 8 ∧
      b0Fund 2 12 = -(2 / 3) ∧ b0Fund 2 12 < 0 ∧
      b0Fund 2 16 = -(10 / 3) ∧ b0Fund 2 16 < 0 := by
  have h0 := (b0Fund_b1Fund_su3_su2_exact 0).2.2.1
  have h4 := (b0Fund_b1Fund_su3_su2_exact 4).2.2.1
  have h8 := (b0Fund_b1Fund_su3_su2_exact 8).2.2.1
  have h12 := (b0Fund_b1Fund_su3_su2_exact 12).2.2.1
  have h16 := (b0Fund_b1Fund_su3_su2_exact 16).2.2.1
  rw [h0, h4, h8, h12, h16]
  norm_num

/-- **Exact `SU(2)` 2-Loop Beta Values for Staggered Species `N_f ∈ {0, 4, 8, 12, 16}`**:
`b₁(2, 0) = 136/3 > 0`, `b₁(2, 4) = 38/3 > 0`, `b₁(2, 8) = -20 < 0`,
`b₁(2, 12) = -158/3 < 0`, `b₁(2, 16) = -256/3 < 0`! -/
theorem su2_b1Fund_staggered_exact :
    b1Fund 2 0 = 136 / 3 ∧ 0 < b1Fund 2 0 ∧
      b1Fund 2 4 = 38 / 3 ∧ 0 < b1Fund 2 4 ∧
      b1Fund 2 8 = -20 ∧ b1Fund 2 8 < 0 ∧
      b1Fund 2 12 = -(158 / 3) ∧ b1Fund 2 12 < 0 ∧
      b1Fund 2 16 = -(256 / 3) ∧ b1Fund 2 16 < 0 := by
  have h0 := (b0Fund_b1Fund_su3_su2_exact 0).2.2.2
  have h4 := (b0Fund_b1Fund_su3_su2_exact 4).2.2.2
  have h8 := (b0Fund_b1Fund_su3_su2_exact 8).2.2.2
  have h12 := (b0Fund_b1Fund_su3_su2_exact 12).2.2.2
  have h16 := (b0Fund_b1Fund_su3_su2_exact 16).2.2.2
  rw [h0, h4, h8, h12, h16]
  norm_num

/-- Exact rational endpoints of the `SU(2)` conformal window and Schwinger–Dyson chiral-breaking
threshold: `nfBZ 2 = 272 / 49`, `nfSD 2 = 470 / 67`, `nfAF 2 = 11`, with
`5 < 272 / 49 < 6 < 7 < 470 / 67 < 8 < 11`! -/
theorem su2_conformal_window_exact_endpoints :
    nfBZ 2 = 272 / 49 ∧
      nfSD 2 = 470 / 67 ∧
      nfAF 2 = 11 ∧
      (5 : ℝ) < nfBZ 2 ∧ nfBZ 2 < 6 ∧
      (7 : ℝ) < nfSD 2 ∧ nfSD 2 < 8 := by
  unfold nfBZ nfSD nfAF
  norm_num

/-- **Uniqueness of `N_f = 8` (`n_eo = 2`) Among All `SU(2)` Staggered Species (`N08b`)**:
`N_f = 4 n_eo` lies inside the `SU(2)` 2-loop Banks–Zaks conformal window `(272 / 49, 11)`
IF AND ONLY IF `n_eo = 2` (`N_f = 8`)! -/
theorem su2_nf8_unique_staggered_in_conformal_window (n_eo : ℕ) :
    ((272 / 49 : ℝ) < 4 * (n_eo : ℝ) ∧ 4 * (n_eo : ℝ) < 11 ↔ n_eo = 2) ∧
      (nfBZ 2 < staggeredNf n_eo ∧ staggeredNf n_eo < nfAF 2 ↔ n_eo = 2) := by
  have hmain : (272 / 49 : ℝ) < 4 * (n_eo : ℝ) ∧ 4 * (n_eo : ℝ) < 11 ↔ n_eo = 2 := by
    constructor
    · rintro ⟨h1, h2⟩
      have hn1 : 272 < 196 * n_eo := by
        exact_mod_cast (by linarith : (272 : ℝ) < 196 * (n_eo : ℝ))
      have hn2 : 4 * n_eo < 11 := by
        exact_mod_cast (by linarith : (4 : ℝ) * (n_eo : ℝ) < 11)
      omega
    · rintro rfl
      norm_num
  refine ⟨hmain, ?_⟩
  rcases su2_conformal_window_exact_endpoints with ⟨hbz, _, haf, _⟩
  unfold staggeredNf
  rw [hbz, haf]
  exact hmain

/-- **Complete 3-Regime Phase Classification for ALL `SU(2)` Staggered Species `n_eo : ℕ`**:
- `n_eo ≤ 1` (`N_f ∈ {0, 4}`): QCD-like confining (`b₀ > 0 ∧ b₁ > 0`);
- `n_eo = 2` (`N_f = 8`): UNIQUE Banks–Zaks conformal-window point (`b₀ > 0 ∧ b₁ < 0`);
- `3 ≤ n_eo` (`N_f ∈ {12, 16, ...}`): IR-free / Landau pole (`b₀ < 0 ∧ b₁ < 0`)! -/
theorem su2_staggered_complete_phase_classification (n_eo : ℕ) :
    (n_eo ≤ 1 ↔ 0 < b0Fund 2 (staggeredNf n_eo) ∧ 0 < b1Fund 2 (staggeredNf n_eo)) ∧
      (n_eo = 2 ↔ 0 < b0Fund 2 (staggeredNf n_eo) ∧ b1Fund 2 (staggeredNf n_eo) < 0) ∧
      (3 ≤ n_eo ↔ b0Fund 2 (staggeredNf n_eo) < 0 ∧ b1Fund 2 (staggeredNf n_eo) < 0) := by
  have hcl := su2_integer_phase_classification (4 * n_eo)
  have hcast : ((4 * n_eo : ℕ) : ℝ) = staggeredNf n_eo := by
    unfold staggeredNf; push_cast; rfl
  rw [hcast] at hcl
  refine ⟨?_, ?_, ?_⟩
  · rw [← hcl.1]; omega
  · rw [← hcl.2.1]; omega
  · rw [← hcl.2.2.2]; omega

/-- **Exact `SU(2)` `N_f = 8` 2-Loop Banks–Zaks Fixed Point**:
`g_*²(2, 8) = (8 / 5) * π²` and `α_*(2, 8) = (2 / 5) * π`! -/
theorem su2_nf8_bz_fixed_point_exact :
    gStarSqFund 2 8 = (8 / 5 : ℝ) * Real.pi ^ 2 ∧
      alphaStarFund 2 8 = (2 / 5 : ℝ) * Real.pi ∧
      0 < gStarSqFund 2 8 ∧
      0 < alphaStarFund 2 8 := by
  have hb0 : b0Fund 2 8 = 2 := su2_b0Fund_staggered_exact.2.2.2.2.1
  have hb1 : b1Fund 2 8 = -20 := su2_b1Fund_staggered_exact.2.2.2.2.1
  have hgs : gStarSqFund 2 8 = (8 / 5 : ℝ) * Real.pi ^ 2 := by
    unfold gStarSqFund gStarSq
    rw [hb0, hb1]
    ring
  have hal : alphaStarFund 2 8 = (2 / 5 : ℝ) * Real.pi := by
    unfold alphaStarFund alphaStar
    rw [hb0, hb1]
    ring
  refine ⟨hgs, hal, ?_, ?_⟩
  · rw [hgs]; positivity
  · rw [hal]; positivity

/-- **Exact `SU(2)` `N_f = 8` Mass Anomalous Dimension & Above-SD-Threshold Verification**:
`γ_m*(2, 8) = 9 / 20 < 1` and `nfBZ 2 < nfSD 2 < 8 < nfAF 2` (confirming `N_f = 8` sits well
inside the perturbative conformal window above the Schwinger–Dyson chiral-breaking line)! -/
theorem su2_nf8_gammaMass_and_above_sd :
    gammaMassBZFund 2 8 = 9 / 20 ∧
      gammaMassBZFund 2 8 < 1 ∧
      nfBZ 2 < nfSD 2 ∧ nfSD 2 < 8 ∧ (8 : ℝ) < nfAF 2 := by
  have hgm : gammaMassBZFund 2 8 = 9 / 20 := by
    have hne : (8 : ℝ) ≠ nfBZ 2 := by
      rw [su2_conformal_window_exact_endpoints.1]; norm_num
    rw [gammaMassBZFund_closed_form (by norm_num) hne]
    norm_num
  rcases su2_conformal_window_exact_endpoints with ⟨hbz, hsd, haf, _⟩
  rw [hgm, hbz, hsd, haf]
  norm_num

/-- **Exact Scheme-Invariant `SU(2)` `N_f = 8` IRFP Critical Slopes (Pure Rational, `π`-Free!)**:
`beta2LoopDeriv (β₀(2,8)) (β₁(2,8)) (g_*²(2,8)) = 2 / 5` and
`deriv (betaGravBZ 0 (β₀(2,8)) (β₁(2,8))) (g_*²(2,8)) = 1 / 5`! -/
theorem su2_nf8_critical_slope_exact :
    beta2LoopDeriv (beta0Phys (b0Fund 2 8)) (beta1Phys (b1Fund 2 8)) (gStarSqFund 2 8) = 2 / 5 ∧
      deriv (betaGravBZ 0 (beta0Phys (b0Fund 2 8)) (beta1Phys (b1Fund 2 8))) (gStarSqFund 2 8) =
        1 / 5 := by
  have hb0 : b0Fund 2 8 = 2 := su2_b0Fund_staggered_exact.2.2.2.2.1
  have hb1 : b1Fund 2 8 = -20 := su2_b1Fund_staggered_exact.2.2.2.2.1
  have hpi : (16 * Real.pi ^ 2 : ℝ) ≠ 0 := by positivity
  have h1 : beta2LoopDeriv (beta0Phys (b0Fund 2 8)) (beta1Phys (b1Fund 2 8)) (gStarSqFund 2 8) =
      2 / 5 := by
    unfold gStarSqFund
    rw [(beta2LoopDeriv_at_gStarSq_pos (by rw [hb0]; norm_num) (by rw [hb1]; norm_num)).1,
      hb0, hb1]
    unfold beta0Phys beta1Phys
    field_simp [hpi]
    ring
  have h2 : deriv (betaGravBZ 0 (beta0Phys (b0Fund 2 8)) (beta1Phys (b1Fund 2 8)))
      (gStarSqFund 2 8) = 1 / 5 := by
    have hgs : gStarSqFund 2 8 = -(beta0Phys (b0Fund 2 8)) / (beta1Phys (b1Fund 2 8)) := by
      unfold gStarSqFund
      rw [(gStarSq_and_alphaStar_identities _ _).1]
      ring
    have hβ0_pos : 0 < beta0Phys (b0Fund 2 8) :=
      (betaPhys_sign_iff _ 0).1.mpr (by rw [hb0]; norm_num)
    have hβ1_neg : beta1Phys (b1Fund 2 8) < 0 :=
      (betaPhys_sign_iff 0 _).2.2.mpr (by rw [hb1]; norm_num)
    rw [hgs, (betaGravBZ_zero_gravity_bz_exact (Or.inl hβ0_pos.ne')).2 hβ0_pos hβ1_neg |>.2.2.1,
      hb0, hb1]
    unfold beta0Phys beta1Phys
    field_simp [hpi]
    ring
  exact ⟨h1, h2⟩

/-- **Exact `SU(2)` `N_f = 8` Real-Space RG Blocking Contraction Window (Including `b = 2`!)**:
at `g_*²(2, 8) = (8 / 5) π²`, the `beta2Loop` blocking step `R_b` fixes `g_*²` for all `b > 0`
and is strictly linearly contractive (`|R_b'(g_*²)| < 1`) for EVERY `1 < b < exp 5` — in
particular for standard factor-2 (`b = 2`) blocking! -/
theorem su2_nf8_rg_blocking_contraction_window :
    let β := beta2Loop (beta0Phys (b0Fund 2 8)) (beta1Phys (b1Fund 2 8))
    let uStar := gStarSqFund 2 8
    (∀ b : ℝ, 1 < b → b < Real.exp 5 →
      rgBlockStep β b uStar = uStar ∧ |deriv (rgBlockStep β b) uStar| < 1) ∧
    (rgBlockStep β 2 uStar = uStar ∧ |deriv (rgBlockStep β 2) uStar| < 1) := by
  dsimp only
  have hb0_pos : 0 < b0Fund 2 8 := su2_b0Fund_staggered_exact.2.2.2.2.2.1
  have hb1_neg : b1Fund 2 8 < 0 := su2_b1Fund_staggered_exact.2.2.2.2.2.1
  have hslope_eq : -(2 * (beta0Phys (b0Fund 2 8)) ^ 2 / beta1Phys (b1Fund 2 8)) = 2 / 5 := by
    rw [← (beta2LoopDeriv_at_gStarSq_pos hb0_pos hb1_neg).1]
    exact su2_nf8_critical_slope_exact.1
  have hgen : ∀ b : ℝ, 1 < b → b < Real.exp 5 →
      rgBlockStep (beta2Loop (beta0Phys (b0Fund 2 8)) (beta1Phys (b1Fund 2 8))) b (gStarSqFund 2 8) =
        gStarSqFund 2 8 ∧
      |deriv (rgBlockStep (beta2Loop (beta0Phys (b0Fund 2 8)) (beta1Phys (b1Fund 2 8))) b)
        (gStarSqFund 2 8)| < 1 := by
    intro b hb1 hb5
    have hlog5 : Real.log b < 5 := by
      have := Real.log_lt_log (by linarith) hb5
      rwa [Real.log_exp] at this
    refine rgBlockStep_beta2Loop_bz_contraction hb0_pos hb1_neg hb1 ?_
    rw [hslope_eq]
    linarith
  have h2lt : (2 : ℝ) < Real.exp 5 := by
    have h1 := Real.add_one_le_exp (5 : ℝ)
    linarith
  exact ⟨hgen, hgen 2 (by norm_num) h2lt⟩

/-- **Exact `SU(2)` `N_f = 8` Gravitational Screening Annihilation Threshold (`fg_crit = -1 / 20`)**:
coupling `SU(2)` `N_f = 8` to gravity via `betaGravBZ fg (β₀(2,8)) (β₁(2,8))`:
1. The exact merger threshold is `B0² / (4 B1) = -(1 / 20)` (pure rational, `π`-free!);
2. For ALL `fg < -(1 / 20)`, the Banks–Zaks fixed point is completely annihilated;
3. For ALL `fg > 0`, the unique positive IRFP shifts strictly ABOVE `(8 / 5) * π²`! -/
theorem su2_nf8_gravity_annihilation_and_shift :
    let B0 := beta0Phys (b0Fund 2 8)
    let B1 := beta1Phys (b1Fund 2 8)
    B0 ^ 2 / (4 * B1) = -(1 / 20 : ℝ) ∧
      (∀ fg : ℝ, fg < -(1 / 20 : ℝ) → ¬ ∃ x > 0, betaGravBZ fg B0 B1 x = 0) ∧
      (∀ fg : ℝ, 0 < fg → (8 / 5 : ℝ) * Real.pi ^ 2 < gravBZRootPos fg B0 B1) := by
  dsimp only
  have hb0 : b0Fund 2 8 = 2 := su2_b0Fund_staggered_exact.2.2.2.2.1
  have hb1 : b1Fund 2 8 = -20 := su2_b1Fund_staggered_exact.2.2.2.2.1
  have hB0_pos : 0 < beta0Phys (b0Fund 2 8) :=
    (betaPhys_sign_iff _ 0).1.mpr (by rw [hb0]; norm_num)
  have hB1_neg : beta1Phys (b1Fund 2 8) < 0 :=
    (betaPhys_sign_iff 0 _).2.2.mpr (by rw [hb1]; norm_num)
  have hpi : (16 * Real.pi ^ 2 : ℝ) ≠ 0 := by positivity
  have hcrit : (beta0Phys (b0Fund 2 8)) ^ 2 / (4 * beta1Phys (b1Fund 2 8)) = -(1 / 20 : ℝ) := by
    rw [hb0, hb1]
    unfold beta0Phys beta1Phys
    field_simp [hpi]
    ring
  have hratio : -(beta0Phys (b0Fund 2 8)) / (beta1Phys (b1Fund 2 8)) = (8 / 5 : ℝ) * Real.pi ^ 2 := by
    rw [hb0, hb1]
    unfold beta0Phys beta1Phys
    field_simp [hpi]
    ring
  refine ⟨hcrit, fun fg hfg => ?_, fun fg hfg => ?_⟩
  · apply (betaGravBZ_conformal_window_screening_classification hB0_pos hB1_neg).1
    rwa [hcrit]
  · rw [← hratio]
    exact ((betaGravBZ_antiscreening_shifts_bz_upward hB1_neg).1 hB0_pos fg hfg).2

/-- **IR-Free `SU(2)` `N_f = 12` (`n_eo = 3`) Gravitational Asymptotic-Safety Criterion**:
for `SU(2)` with `N_f = 12` fundamental Dirac flavors, a positive interacting fixed point exists
IF AND ONLY IF gravitational anti-screening is strictly positive (`fg > 0`)! -/
theorem su2_nf12_gravity_asymptotic_safety_iff (fg : ℝ) :
    (∃ x > 0, betaGravBZ fg (beta0Phys (b0Fund 2 12)) (beta1Phys (b1Fund 2 12)) x = 0) ↔ 0 < fg := by
  have hB0 : beta0Phys (b0Fund 2 12) < 0 := by
    have h := su2_b0Fund_staggered_exact.2.2.2.2.2.2.2.1
    unfold beta0Phys
    exact div_neg_of_neg_of_pos h (by positivity)
  have hB1 : beta1Phys (b1Fund 2 12) < 0 :=
    (betaPhys_sign_iff 0 _).2.2.mpr su2_b1Fund_staggered_exact.2.2.2.2.2.2.2.1
  exact betaGravBZ_ir_free_asymptotic_safety_iff hB0 hB1

/-- **`SU(3)` Staggered Contrast (`n_eo ∈ {3, 4}`, i.e. `N_f ∈ {12, 16}`)**:
unlike `SU(2)` (which has the UNIQUE staggered conformal-window species `n_eo = 2, N_f = 8`),
`SU(3)` admits exactly TWO staggered conformal-window species (`n_eo = 3` and `n_eo = 4`)! -/
theorem su3_staggered_conformal_window_contrast (n_eo : ℕ) :
    (nfBZ 3 < staggeredNf n_eo ∧ staggeredNf n_eo < nfAF 3 ↔ n_eo = 3 ∨ n_eo = 4) ∧
      (0 < b0Fund 3 (staggeredNf n_eo) ∧ b1Fund 3 (staggeredNf n_eo) < 0 ↔
        n_eo = 3 ∨ n_eo = 4) := by
  have hcl := (su3_integer_phase_classification (4 * n_eo)).2.1
  have hcast : ((4 * n_eo : ℕ) : ℝ) = staggeredNf n_eo := by
    unfold staggeredNf; push_cast; rfl
  rw [hcast] at hcl
  have h2 : 0 < b0Fund 3 (staggeredNf n_eo) ∧ b1Fund 3 (staggeredNf n_eo) < 0 ↔
      n_eo = 3 ∨ n_eo = 4 := by
    rw [← hcl]; omega
  refine ⟨?_, h2⟩
  rw [← h2]
  have hb0 := (b0Fund_sign_iff_nfAF 3 (staggeredNf n_eo)).1
  have hb1 := (b1Fund_sign_iff_nfBZ (by norm_num : (1 : ℝ) ≤ 3) (staggeredNf n_eo)).2.1
  exact ⟨fun ⟨h1, h2'⟩ => ⟨hb0.mpr h2', hb1.mpr h1⟩, fun ⟨h1, h2'⟩ => ⟨hb1.mp h2', hb0.mp h1⟩⟩

/-- Exact strict descending ordering of both 1-loop and 2-loop `SU(2)` beta coefficients across
staggered flavor numbers `N_f = 0, 4, 8, 12, 16`. -/
theorem su2_staggered_beta_strict_ordering :
    b0Fund 2 16 < b0Fund 2 12 ∧ b0Fund 2 12 < 0 ∧ 0 < b0Fund 2 8 ∧
      b0Fund 2 8 < b0Fund 2 4 ∧ b0Fund 2 4 < b0Fund 2 0 ∧
      b1Fund 2 16 < b1Fund 2 12 ∧ b1Fund 2 12 < b1Fund 2 8 ∧ b1Fund 2 8 < 0 ∧
      0 < b1Fund 2 4 ∧ b1Fund 2 4 < b1Fund 2 0 := by
  rcases su2_b0Fund_staggered_exact with ⟨a0, _, a4, _, a8, _, a12, _, a16, _⟩
  rcases su2_b1Fund_staggered_exact with ⟨b0, _, b4, _, b8, _, b12, _, b16, _⟩
  rw [a0, a4, a8, a12, a16, b0, b4, b8, b12, b16]
  norm_num

end SU2StaggeredConformalWindow

end Pillar2RGBlockingAndSU2ConformalWindow

/-! ## Pillar 3 (`N09`): Topological-Sector `O(1/V)` Decoupling (`arXiv:hep-lat/0302005`) vs. Universal Extensive-Constraint Maxwell Pinning Criterion -/

section Pillar3TopologicalDecouplingAndExtensivePinning

/-! ### 3A. Brower–Chandrasekharan–Negele–Wiese (`arXiv:hep-lat/0302005`) Fixed-$Q$ Decoupling & Exact Gaussian Sector Integrals -/

section FixedQTopologicalDecoupling

/-- Exact Gaussian `θ`-vacuum fixed-$Q$ observable expansion (`arXiv:hep-lat/0302005`):
`fixedQShift O2 chit V Q = (O2 / (2 * chit * V)) * (1 - Q² / (chit * V))`,
where `O2 = ∂²⟨O⟩/∂θ²|_{θ=0}` and `chit = χ_t > 0` is the topological susceptibility. -/
def fixedQShift (O2 chit V Q : ℝ) : ℝ :=
  (O2 / (2 * chit * V)) * (1 - Q ^ 2 / (chit * V))

/-- Exact Gaussian topological-sector weight at volume `V` and susceptibility `χ_t`:
`Z_Q(V, χ_t) = (1 / √(2 π V χ_t)) * exp(-Q² / (2 V χ_t))`. -/
def topoSectorWeight (chit V Q : ℝ) : ℝ :=
  (1 / Real.sqrt (2 * Real.pi * V * chit)) * Real.exp (-(Q ^ 2) / (2 * V * chit))

/-- Exact Gaussian `θ`-vacuum partition function `Z(θ) / Z(0) = exp(-V χ_t θ² / 2)`. -/
def thetaVacuumZ (chit V θ : ℝ) : ℝ :=
  Real.exp (-(V * chit * θ ^ 2 / 2))

/-- Exact `Q = 0` evaluation of the fixed-$Q$ observable shift:
`fixedQShift O2 chit V 0 = O2 / (2 * chit * V)`. -/
theorem fixedQShift_zero_Q (O2 chit V : ℝ) :
    fixedQShift O2 chit V 0 = O2 / (2 * chit * V) := by
  unfold fixedQShift
  simp

/-- Exact `CP` (`Q ↦ -Q`) even symmetry of `fixedQShift`. -/
theorem fixedQShift_even_Q (O2 chit V Q : ℝ) :
    fixedQShift O2 chit V (-Q) = fixedQShift O2 chit V Q := by
  unfold fixedQShift
  ring

/-- **Exact Zero-Crossing Characterization (`Q² = χ_t V`)**:
whenever `O2 ≠ 0`, `chit > 0`, and `V > 0`, `fixedQShift O2 chit V Q = 0 ↔ Q² = chit * V`! -/
theorem fixedQShift_zero_crossing_iff {O2 chit V : ℝ}
    (hO : O2 ≠ 0) (hχ : 0 < chit) (hV : 0 < V) (Q : ℝ) :
    fixedQShift O2 chit V Q = 0 ↔ Q ^ 2 = chit * V := by
  unfold fixedQShift
  have hpref : O2 / (2 * chit * V) ≠ 0 := div_ne_zero hO (by positivity)
  have hden : chit * V ≠ 0 := (mul_pos hχ hV).ne'
  rw [mul_eq_zero]
  constructor
  · intro h
    have h1 : 1 - Q ^ 2 / (chit * V) = 0 := h.resolve_left hpref
    have h2 : Q ^ 2 / (chit * V) = 1 := by linarith
    exact (div_eq_one_iff_eq hden).mp h2
  · intro hQ
    right
    rw [hQ, div_self hden, sub_self]

/-- **Exact Sign Partition of `fixedQShift` Around `Q² = χ_t V`**:
for `O2 > 0, chit > 0, V > 0`, `fixedQShift > 0 ↔ Q² < chit * V` and
`fixedQShift < 0 ↔ chit * V < Q²`! -/
theorem fixedQShift_sign_partition {O2 chit V : ℝ}
    (hO : 0 < O2) (hχ : 0 < chit) (hV : 0 < V) (Q : ℝ) :
    (0 < fixedQShift O2 chit V Q ↔ Q ^ 2 < chit * V) ∧
      (fixedQShift O2 chit V Q < 0 ↔ chit * V < Q ^ 2) := by
  unfold fixedQShift
  have hpref : 0 < O2 / (2 * chit * V) := div_pos hO (by positivity)
  have hden : 0 < chit * V := mul_pos hχ hV
  constructor
  · rw [mul_pos_iff_of_pos_left hpref, sub_pos, div_lt_one hden]
  · constructor
    · intro hneg
      have h1 : 1 - Q ^ 2 / (chit * V) < 0 := by nlinarith
      exact (one_lt_div hden).mp (by linarith)
    · intro hgt
      have h1 : 1 < Q ^ 2 / (chit * V) := (one_lt_div hden).mpr hgt
      exact mul_neg_of_pos_of_neg hpref (by linarith)

/-- **Exact `O(1/V)` Upper Bound on Fixed-$Q$ Shifts (`arXiv:hep-lat/0302005`)**:
for ALL `O2, Q : ℝ`, `chit > 0`, and `V > 0`:
1. Whenever `V ≥ Q² / (2 * chit)` (equivalently `Q² ≤ 2 * chit * V`),
   `|fixedQShift O2 chit V Q| ≤ |O2| / (2 * chit * V)`;
2. Universally for ALL `V > 0`,
   `|fixedQShift O2 chit V Q| ≤ |O2| / (2 * chit * V) + |O2| * Q² / (2 * chit² * V²)`! -/
theorem fixedQShift_inv_V_upper_bound (O2 : ℝ) {chit V : ℝ}
    (hχ : 0 < chit) (hV : 0 < V) (Q : ℝ) :
    (Q ^ 2 / (2 * chit) ≤ V → |fixedQShift O2 chit V Q| ≤ |O2| / (2 * chit * V)) ∧
      |fixedQShift O2 chit V Q| ≤
        |O2| / (2 * chit * V) + |O2| * Q ^ 2 / (2 * chit ^ 2 * V ^ 2) := by
  have hden1 : 0 < 2 * chit * V := by positivity
  have hden2 : 0 < chit * V := mul_pos hχ hV
  have hpref_abs : |O2 / (2 * chit * V)| = |O2| / (2 * chit * V) := by
    rw [abs_div, abs_of_pos hden1]
  constructor
  · intro hVge
    have hQle : Q ^ 2 ≤ 2 * chit * V := by
      have hm := mul_le_mul_of_nonneg_left hVge (by positivity : (0 : ℝ) ≤ 2 * chit)
      rwa [mul_div_cancel₀ _ (by positivity : (2 * chit : ℝ) ≠ 0)] at hm
    have hratio_le : Q ^ 2 / (chit * V) ≤ 2 := (div_le_iff₀ hden2).mpr (by linarith)
    have hratio_nn : 0 ≤ Q ^ 2 / (chit * V) := div_nonneg (sq_nonneg Q) hden2.le
    have habs_le : |1 - Q ^ 2 / (chit * V)| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
    unfold fixedQShift
    rw [abs_mul, hpref_abs]
    calc
      |O2| / (2 * chit * V) * |1 - Q ^ 2 / (chit * V)|
          ≤ |O2| / (2 * chit * V) * 1 :=
            mul_le_mul_of_nonneg_left habs_le (div_nonneg (abs_nonneg O2) hden1.le)
      _ = |O2| / (2 * chit * V) := mul_one _
  · unfold fixedQShift
    rw [abs_mul, hpref_abs]
    have htri : |1 - Q ^ 2 / (chit * V)| ≤ 1 + Q ^ 2 / (chit * V) := by
      have h1 := abs_sub (1 : ℝ) (Q ^ 2 / (chit * V))
      rw [abs_one, abs_of_nonneg (div_nonneg (sq_nonneg Q) hden2.le)] at h1
      exact h1
    calc
      |O2| / (2 * chit * V) * |1 - Q ^ 2 / (chit * V)|
          ≤ |O2| / (2 * chit * V) * (1 + Q ^ 2 / (chit * V)) :=
            mul_le_mul_of_nonneg_left htri (div_nonneg (abs_nonneg O2) hden1.le)
      _ = |O2| / (2 * chit * V) + |O2| * Q ^ 2 / (2 * chit ^ 2 * V ^ 2) := by
            field_simp [hχ.ne', hV.ne']

/-- **Exact Thermodynamic Decoupling of Fixed-$Q$ Topological Sectors (`Filter.Tendsto`)**:
for ALL fixed topological charge `Q : ℝ`, ALL `O2 : ℝ`, and ALL `chit > 0`,
`fixedQShift O2 chit V Q → 0` as `V → +∞`! -/
theorem fixedQShift_tendsto_zero (O2 : ℝ) {chit : ℝ} (hχ : 0 < chit) (Q : ℝ) :
    Filter.Tendsto (fun V : ℝ => fixedQShift O2 chit V Q) Filter.atTop (nhds 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  set V₀ : ℝ := max (Q ^ 2 / (2 * chit) + 1) (|O2| / (2 * chit * ε) + 1)
  refine ⟨V₀, fun V hV => ?_⟩
  have hV_q : Q ^ 2 / (2 * chit) + 1 ≤ V := le_trans (le_max_left _ _) hV
  have hV_o : |O2| / (2 * chit * ε) + 1 ≤ V := le_trans (le_max_right _ _) hV
  have hVpos : 0 < V := lt_of_lt_of_le (by positivity) hV_q
  rw [Real.dist_eq, sub_zero]
  have hbound := (fixedQShift_inv_V_upper_bound O2 hχ hVpos Q).1 (by linarith)
  have hlt : |O2| / (2 * chit * V) < ε := by
    rw [div_lt_iff₀ (by positivity)]
    have h1 : |O2| / (2 * chit * ε) < V := by linarith
    have h2 : |O2| < V * (2 * chit * ε) := (div_lt_iff₀ (by positivity)).mp h1
    linarith
  exact lt_of_le_of_lt hbound hlt

/-- **Exact Leading `1 / V` Asymptotic Coefficient (`V * fixedQShift → O2 / (2 χ_t)`)**:
for ALL fixed `Q, O2 : ℝ` and `chit > 0`, `V * fixedQShift O2 chit V Q` converges to
`O2 / (2 * chit)` as `V → +∞`! -/
theorem fixedQShift_scaled_leading_coeff (O2 : ℝ) {chit : ℝ} (hχ : 0 < chit) (Q : ℝ) :
    Filter.Tendsto (fun V : ℝ => V * fixedQShift O2 chit V Q) Filter.atTop
      (nhds (O2 / (2 * chit))) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  set V₀ : ℝ := |O2| * Q ^ 2 / (2 * chit ^ 2 * ε) + 1
  refine ⟨V₀, fun V hV => ?_⟩
  have hVpos : 0 < V := lt_of_lt_of_le (by positivity) hV
  have hdiff : V * fixedQShift O2 chit V Q - O2 / (2 * chit) =
      -(O2 * Q ^ 2 / (2 * chit ^ 2 * V)) := by
    unfold fixedQShift
    field_simp [hχ.ne', hVpos.ne']
    ring
  rw [Real.dist_eq, hdiff, abs_neg, abs_div, abs_mul, abs_of_nonneg (sq_nonneg Q),
    abs_of_pos (by positivity : (0 : ℝ) < 2 * chit ^ 2 * V)]
  rw [div_lt_iff₀ (by positivity)]
  have h1 : |O2| * Q ^ 2 / (2 * chit ^ 2 * ε) < V := by dsimp [V₀] at hV; linarith
  have h2 : |O2| * Q ^ 2 < V * (2 * chit ^ 2 * ε) := (div_lt_iff₀ (by positivity)).mp h1
  linarith

/-- **Sharp Contrast with Fixed Intensive Topological Density `q_top = Q / V` (`O(1)` Shift!)**:
holding topological charge density `q_top = Q / V` fixed (instead of fixed `Q`) yields
`fixedQShift O2 chit V (q_top * V) = O2 / (2 * chit * V) - O2 * q_top² / (2 * chit²)`
which converges to the NON-VANISHING `O(1)` thermodynamic shift `-O2 * q_top² / (2 * chit²)`! -/
theorem fixedQShift_fixed_density_O1_contrast (O2 : ℝ) {chit : ℝ} (hχ : 0 < chit) (q_top : ℝ) :
    (∀ V : ℝ, V ≠ 0 →
      fixedQShift O2 chit V (q_top * V) =
        O2 / (2 * chit * V) - O2 * q_top ^ 2 / (2 * chit ^ 2)) ∧
      Filter.Tendsto (fun V : ℝ => fixedQShift O2 chit V (q_top * V)) Filter.atTop
        (nhds (-(O2 * q_top ^ 2 / (2 * chit ^ 2)))) := by
  have heq : ∀ V : ℝ, V ≠ 0 →
      fixedQShift O2 chit V (q_top * V) =
        O2 / (2 * chit * V) - O2 * q_top ^ 2 / (2 * chit ^ 2) := by
    intro V hV
    unfold fixedQShift
    field_simp [hχ.ne', hV]
  refine ⟨heq, ?_⟩
  rw [Metric.tendsto_atTop]
  intro ε hε
  refine ⟨|O2| / (2 * chit * ε) + 1, fun V hV => ?_⟩
  have hVpos : 0 < V := lt_of_lt_of_le (by positivity) hV
  rw [Real.dist_eq, heq V hVpos.ne', sub_neg_eq_add, sub_add_cancel, abs_div,
    abs_of_pos (by positivity : (0 : ℝ) < 2 * chit * V)]
  rw [div_lt_iff₀ (by positivity)]
  have h1 : |O2| / (2 * chit * ε) < V := by linarith
  have h2 : |O2| < V * (2 * chit * ε) := (div_lt_iff₀ (by positivity)).mp h1
  linarith

/-- Strict positivity, `CP` even symmetry, and unique strict maximum at `Q = 0` of the Gaussian
topological-sector weight `topoSectorWeight`. -/
theorem topoSectorWeight_pos_even_and_peak {chit V : ℝ} (hχ : 0 < chit) (hV : 0 < V) (Q : ℝ) :
    0 < topoSectorWeight chit V Q ∧
      topoSectorWeight chit V (-Q) = topoSectorWeight chit V Q ∧
      topoSectorWeight chit V Q ≤ topoSectorWeight chit V 0 ∧
      (Q ≠ 0 → topoSectorWeight chit V Q < topoSectorWeight chit V 0) := by
  have hpref : 0 < 1 / Real.sqrt (2 * Real.pi * V * chit) := by positivity
  have hden : 0 < 2 * V * chit := by positivity
  refine ⟨mul_pos hpref (Real.exp_pos _), by unfold topoSectorWeight; ring_nf, ?_, fun hQ => ?_⟩
  · unfold topoSectorWeight
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, neg_zero, zero_div,
      Real.exp_zero, mul_one]
    have hle : Real.exp (-(Q ^ 2) / (2 * V * chit)) ≤ 1 :=
      Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by nlinarith) hden.le)
    nlinarith
  · unfold topoSectorWeight
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, neg_zero, zero_div,
      Real.exp_zero, mul_one]
    have hlt : Real.exp (-(Q ^ 2) / (2 * V * chit)) < 1 :=
      Real.exp_lt_one_iff.mpr (div_neg_of_neg_of_pos (by nlinarith [sq_pos_of_ne_zero hQ]) hden)
    nlinarith

/-- **Exact Gaussian Sector-Weight Integral Normalization**:
for ALL `chit > 0` and ALL `V > 0`, `∫ Q : ℝ, topoSectorWeight chit V Q = 1`! -/
theorem topoSectorWeight_integral_eq_one {chit V : ℝ} (hχ : 0 < chit) (hV : 0 < V) :
    (∫ Q : ℝ, topoSectorWeight chit V Q) = 1 := by
  unfold topoSectorWeight
  rw [MeasureTheory.integral_const_mul]
  set b : ℝ := 1 / (2 * V * chit)
  have hb : 0 < b := by positivity
  have hrew : (fun Q : ℝ => Real.exp (-(Q ^ 2) / (2 * V * chit))) =
      (fun Q : ℝ => Real.exp (-b * Q ^ 2)) := by
    ext Q; dsimp [b]; congr 1; ring
  rw [hrew, integral_gaussian b]
  have harg : Real.pi / b = 2 * Real.pi * V * chit := by
    dsimp [b]; field_simp [hχ.ne', hV.ne']
  rw [harg]
  have hsqrt_pos : 0 < Real.sqrt (2 * Real.pi * V * chit) := by positivity
  field_simp [hsqrt_pos.ne']

/-- **Exact Gaussian Second-Moment Integral Identity**:
for EVERY `b > 0`, `x ↦ x² exp(-b x²)` is Lebesgue integrable on `ℝ` and
`∫ x : ℝ, x ^ 2 * Real.exp (-b * x ^ 2) = √(π / b) / (2 * b)`! -/
theorem gaussian_second_moment_exact {b : ℝ} (hb : 0 < b) :
    MeasureTheory.Integrable (fun x : ℝ => x ^ 2 * Real.exp (-b * x ^ 2)) MeasureTheory.volume ∧
      (∫ x : ℝ, x ^ 2 * Real.exp (-b * x ^ 2)) = Real.sqrt (Real.pi / b) / (2 * b) := by
  have hint : MeasureTheory.Integrable
      (fun x : ℝ => x ^ 2 * Real.exp (-b * x ^ 2)) MeasureTheory.volume := by
    have hdom : MeasureTheory.Integrable
        (fun x : ℝ => (2 / b) * Real.exp (-(b / 2) * x ^ 2)) MeasureTheory.volume :=
      (integrable_exp_neg_mul_sq (by linarith : 0 < b / 2)).const_mul (2 / b)
    refine hdom.mono' (by fun_prop : Continuous fun x : ℝ =>
        x ^ 2 * Real.exp (-b * x ^ 2)).aestronglyMeasurable (Filter.Eventually.of_forall fun x => ?_)
    rw [Real.norm_of_nonneg (mul_nonneg (sq_nonneg x) (Real.exp_pos _).le)]
    have hexp_ge : (b / 2) * x ^ 2 ≤ Real.exp ((b / 2) * x ^ 2) := by
      linarith [Real.add_one_le_exp ((b / 2) * x ^ 2)]
    have hmul := mul_le_mul_of_nonneg_left hexp_ge (by positivity : 0 ≤ (2 / b) * Real.exp (-b * x ^ 2))
    have hlhs : (2 / b) * Real.exp (-b * x ^ 2) * ((b / 2) * x ^ 2) =
        x ^ 2 * Real.exp (-b * x ^ 2) := by
      field_simp [hb.ne']
    have hrhs : (2 / b) * Real.exp (-b * x ^ 2) * Real.exp ((b / 2) * x ^ 2) =
        (2 / b) * Real.exp (-(b / 2) * x ^ 2) := by
      rw [mul_assoc, ← Real.exp_add]
      congr 2
      ring
    linarith
  refine ⟨hint, ?_⟩
  have hderiv : ∀ x : ℝ,
      HasDerivAt (fun t : ℝ => t * Real.exp (-b * t ^ 2))
        (Real.exp (-b * x ^ 2) - (2 * b) * (x ^ 2 * Real.exp (-b * x ^ 2))) x := by
    intro x
    have h1 : HasDerivAt (fun t : ℝ => -b * t ^ 2) (-b * (2 * x ^ 1)) x :=
      (hasDerivAt_pow 2 x).const_mul (-b)
    convert (hasDerivAt_id x).mul h1.exp using 1
    simp only [id_eq]
    ring
  have hint_diff : MeasureTheory.Integrable
      (fun x : ℝ => Real.exp (-b * x ^ 2) - (2 * b) * (x ^ 2 * Real.exp (-b * x ^ 2)))
      MeasureTheory.volume :=
    (integrable_exp_neg_mul_sq hb).sub (hint.const_mul (2 * b))
  have hbound_abs : ∀ x : ℝ, x ≠ 0 → |x * Real.exp (-b * x ^ 2)| ≤ 1 / (b * |x|) := by
    intro x hx
    rw [abs_mul, abs_of_pos (Real.exp_pos _)]
    have h1 : b * x ^ 2 ≤ Real.exp (b * x ^ 2) := by
      linarith [Real.add_one_le_exp (b * x ^ 2)]
    have hbx : 0 < b * x ^ 2 := mul_pos hb (sq_pos_of_ne_zero hx)
    have hinv : Real.exp (-b * x ^ 2) ≤ (b * x ^ 2)⁻¹ := by
      rw [show -b * x ^ 2 = -(b * x ^ 2) by ring, Real.exp_neg]
      exact inv_anti₀ hbx h1
    have hmul := mul_le_mul_of_nonneg_left hinv (abs_nonneg x)
    have hrew : |x| * (b * x ^ 2)⁻¹ = 1 / (b * |x|) := by
      rw [← sq_abs x]
      have hxabs : |x| ≠ 0 := abs_ne_zero.mpr hx
      field_simp [hb.ne', hxabs]
    linarith
  have htop : Filter.Tendsto (fun x : ℝ => x * Real.exp (-b * x ^ 2)) Filter.atTop (nhds 0) := by
    rw [Metric.tendsto_atTop]
    intro ε hε
    refine ⟨1 / (b * ε) + 1, fun x hx => ?_⟩
    have hxpos : 0 < x := lt_of_lt_of_le (by positivity) hx
    rw [Real.dist_eq, sub_zero]
    have hle := hbound_abs x hxpos.ne'
    rw [abs_of_pos hxpos] at hle
    have hlt : 1 / (b * x) < ε := by
      rw [div_lt_iff₀ (mul_pos hb hxpos)]
      have h1 : 1 / (b * ε) < x := by linarith
      have h2 : 1 < x * (b * ε) := (div_lt_iff₀ (mul_pos hb hε)).mp h1
      linarith
    exact lt_of_le_of_lt hle hlt
  have hbot : Filter.Tendsto (fun x : ℝ => x * Real.exp (-b * x ^ 2)) Filter.atBot (nhds 0) := by
    rw [Metric.tendsto_nhds]
    intro ε hε
    rw [Filter.eventually_atBot]
    refine ⟨-(1 / (b * ε) + 1), fun x hx => ?_⟩
    have hxneg : x < 0 := lt_of_le_of_lt hx (by linarith [show (0 : ℝ) < 1 / (b * ε) + 1 by positivity])
    rw [Real.dist_eq, sub_zero]
    have hle := hbound_abs x hxneg.ne
    have habs : 1 / (b * ε) < |x| := by rw [abs_of_neg hxneg]; linarith
    have hlt : 1 / (b * |x|) < ε := by
      rw [div_lt_iff₀ (mul_pos hb (abs_pos.mpr hxneg.ne))]
      have h2 : 1 < |x| * (b * ε) := (div_lt_iff₀ (mul_pos hb hε)).mp habs
      linarith
    exact lt_of_le_of_lt hle hlt
  have hzero := MeasureTheory.integral_of_hasDerivAt_of_tendsto hderiv hint_diff hbot htop
  rw [sub_self, MeasureTheory.integral_sub (integrable_exp_neg_mul_sq hb) (hint.const_mul (2 * b)),
    MeasureTheory.integral_const_mul, integral_gaussian b] at hzero
  have h2b : 2 * b ≠ 0 := by positivity
  rw [eq_div_iff h2b]
  linarith

/-- **Exact Topological Susceptibility Moment Identity (`⟨Q²⟩ = V * χ_t`)**:
for ALL `chit > 0` and ALL `V > 0`,
`∫ Q : ℝ, Q² * topoSectorWeight chit V Q = V * chit`! -/
theorem topoSectorWeight_second_moment_eq_susceptibility {chit V : ℝ}
    (hχ : 0 < chit) (hV : 0 < V) :
    (∫ Q : ℝ, Q ^ 2 * topoSectorWeight chit V Q) = V * chit := by
  set b : ℝ := 1 / (2 * V * chit)
  have hb : 0 < b := by positivity
  have hrew : (fun Q : ℝ => Q ^ 2 * topoSectorWeight chit V Q) =
      (fun Q : ℝ => (1 / Real.sqrt (2 * Real.pi * V * chit)) * (Q ^ 2 * Real.exp (-b * Q ^ 2))) := by
    ext Q; unfold topoSectorWeight; dsimp [b]
    have harg : -(Q ^ 2) / (2 * V * chit) = -(1 / (2 * V * chit)) * Q ^ 2 := by ring
    rw [harg]; ring
  rw [hrew, MeasureTheory.integral_const_mul, (gaussian_second_moment_exact hb).2]
  have harg : Real.pi / b = 2 * Real.pi * V * chit := by
    dsimp [b]; field_simp [hχ.ne', hV.ne']
  rw [harg]
  have hsqrt_pos : 0 < Real.sqrt (2 * Real.pi * V * chit) := by positivity
  dsimp [b]
  field_simp [hsqrt_pos.ne', hχ.ne', hV.ne']

/-- **Exact Brower–Chandrasekharan–Negele–Wiese Continuous Gaussian Sector-Average Cancellation (`arXiv:hep-lat/0302005`)**:
`∫ Q : ℝ, fixedQShift O2 chit V Q * topoSectorWeight chit V Q = 0` identically for ALL
`O2 : ℝ, chit > 0, V > 0`! -/
theorem fixedQShift_gaussian_avg_eq_zero (O2 : ℝ) {chit V : ℝ} (hχ : 0 < chit) (hV : 0 < V) :
    (∫ Q : ℝ, fixedQShift O2 chit V Q * topoSectorWeight chit V Q) = 0 := by
  set b : ℝ := 1 / (2 * V * chit)
  have hb : 0 < b := by positivity
  have hsplit : (fun Q : ℝ => fixedQShift O2 chit V Q * topoSectorWeight chit V Q) =
      (fun Q : ℝ => (O2 / (2 * chit * V)) *
        (topoSectorWeight chit V Q - (1 / (chit * V)) * (Q ^ 2 * topoSectorWeight chit V Q))) := by
    ext Q; unfold fixedQShift; ring
  have hint1 : MeasureTheory.Integrable (topoSectorWeight chit V) MeasureTheory.volume := by
    have hrew : topoSectorWeight chit V =
        fun Q : ℝ => (1 / Real.sqrt (2 * Real.pi * V * chit)) * Real.exp (-b * Q ^ 2) := by
      ext Q; unfold topoSectorWeight; dsimp [b]; congr 2; ring
    rw [hrew]
    exact (integrable_exp_neg_mul_sq hb).const_mul _
  have hint2 : MeasureTheory.Integrable
      (fun Q : ℝ => Q ^ 2 * topoSectorWeight chit V Q) MeasureTheory.volume := by
    have hrew : (fun Q : ℝ => Q ^ 2 * topoSectorWeight chit V Q) =
        fun Q : ℝ => (1 / Real.sqrt (2 * Real.pi * V * chit)) * (Q ^ 2 * Real.exp (-b * Q ^ 2)) := by
      ext Q; unfold topoSectorWeight; dsimp [b]
      have harg : -(Q ^ 2) / (2 * V * chit) = -(1 / (2 * V * chit)) * Q ^ 2 := by ring
      rw [harg]; ring
    rw [hrew]
    exact (gaussian_second_moment_exact hb).1.const_mul _
  rw [hsplit, MeasureTheory.integral_const_mul,
    MeasureTheory.integral_sub hint1 (hint2.const_mul (1 / (chit * V))),
    MeasureTheory.integral_const_mul, topoSectorWeight_integral_eq_one hχ hV,
    topoSectorWeight_second_moment_eq_susceptibility hχ hV]
  have hden : chit * V ≠ 0 := (mul_pos hχ hV).ne'
  field_simp [hden]
  ring

/-- **Exact Discrete Finite-Sector Average Cancellation (`arXiv:hep-lat/0302005`)**:
for ANY finite topological-sector distribution `(p_i, Q_i)` with `∑ p_i = 1` and
`∑ p_i Q_i² = chit * V`, `∑ i, p_i * fixedQShift O2 chit V (Q i) = 0`! -/
theorem fixedQShift_discrete_avg_eq_zero {ι : Type*} [Fintype ι]
    (O2 : ℝ) {chit V : ℝ} (hχ : 0 < chit) (hV : 0 < V) (p Q : ι → ℝ)
    (hsum : ∑ i : ι, p i = 1) (hvar : ∑ i : ι, p i * Q i ^ 2 = chit * V) :
    ∑ i : ι, p i * fixedQShift O2 chit V (Q i) = 0 := by
  have hpt : ∀ i : ι, p i * fixedQShift O2 chit V (Q i) =
      (O2 / (2 * chit * V)) * (p i - (1 / (chit * V)) * (p i * Q i ^ 2)) := by
    intro i; unfold fixedQShift; ring
  simp_rw [hpt]
  rw [← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.mul_sum, hsum, hvar]
  have hden : chit * V ≠ 0 := (mul_pos hχ hV).ne'
  field_simp [hden]
  ring

end FixedQTopologicalDecoupling

/-! ### 3B. Universal Extensive-Constraint Maxwell Pinning Separation Theorem (`N02`, `N09b`, `N09c`, `N09d`) -/

section ExtensiveConstraintMaxwellSeparation

/-- Factorized joint partition function `Z(β, λ) = Z_gauge(β) * Z_geom(λ)` modeling an extensive
geometric constraint (such as `N09d` pure Regge curvature budget) that is statistically decoupled
from the gauge action. -/
def factorizedZ (Z_gauge Z_geom : ℝ → ℝ) (β lam : ℝ) : ℝ :=
  Z_gauge β * Z_geom lam

/-- Log-partition function `log Z(β, λ)` of a decoupled gauge–geometry system. -/
def factorizedLogZ (Z_gauge Z_geom : ℝ → ℝ) (β lam : ℝ) : ℝ :=
  Real.log (factorizedZ Z_gauge Z_geom β lam)

/-- Quadratic Gaussian extensive-constraint penalty `S_pen(x) = (γ / 2) * (x - x*)²`. -/
def gaussPenalty (γ xStar x : ℝ) : ℝ :=
  (γ / 2 : ℝ) * (x - xStar) ^ 2

/-- Moreau–Yosida / Hubbard–Stratonovich dual penalized free energy
`Ψ_γ(μ) = f(μ) - x* * μ + (μ - μ₀)² / (2 γ)` associated with the Gaussian constraint
`S_pen(x) = (γ / 2) (x - x*)²`. -/
def dualPenalizedFreeEnergy (f : ℝ → ℝ) (γ xStar μ0 μ : ℝ) : ℝ :=
  f μ - xStar * μ + (μ - μ0) ^ 2 / (2 * γ)

/-- **General Two-Phase Extensive-Constraint Maxwell Pinning Theorem (`N02` / `N09b`)**:
for ANY extensive variable `x = X / V` with two-phase free energy
`f_two(μ) = max (a₁ + x₁ μ) (a₂ + x₂ μ)` (`x₁ < x₂`, latent gap `Δx = x₂ - x₁ > 0`, critical
conjugate field `μ_c = (a₁ - a₂) / (x₂ - x₁)`):
1. On `[x₁, x₂]`, `s*(x) = x * μ_c - f_two(μ_c)` is exact affine;
2. On the entire open plateau `(x₁, x₂)` of width `Δx > 0`, `deriv s* x = μ_c` is CONSTANT;
3. The second derivative vanishes identically (`deriv (deriv s*) x = 0`, zero pinning drift)! -/
theorem extensive_two_phase_maxwell_pinning_general {a₁ x₁ a₂ x₂ : ℝ} (hx : x₁ < x₂) :
    let f := twoPhaseFreeEnergy a₁ x₁ a₂ x₂
    let μc := twoPhaseBetaC a₁ x₁ a₂ x₂
    0 < x₂ - x₁ ∧
      (∀ x ∈ Set.Icc x₁ x₂, legendreFenchel f x = x * μc - f μc) ∧
      (∀ x ∈ Set.Ioo x₁ x₂, HasDerivAt (legendreFenchel f) μc x ∧
        deriv (legendreFenchel f) x = μc ∧
        deriv (deriv (legendreFenchel f)) x = 0) := by
  dsimp only
  set f := twoPhaseFreeEnergy a₁ x₁ a₂ x₂
  set μc := twoPhaseBetaC a₁ x₁ a₂ x₂
  refine ⟨by linarith, fun x hx' => (legendreFenchel_twoPhase_eq hx hx'.1 hx'.2).2,
    fun x hx' => ?_⟩
  have hd := legendreFenchel_twoPhase_hasDerivAt_betaC (c₁ := a₁) (c₂ := a₂) hx hx'.1 hx'.2
  have hconst : deriv (legendreFenchel f) =ᶠ[nhds x] fun _ => μc := by
    filter_upwards [Ioo_mem_nhds hx'.1 hx'.2] with y hy
    exact (legendreFenchel_twoPhase_hasDerivAt_betaC (c₁ := a₁) (c₂ := a₂) hx hy.1 hy.2).2
  have hd2 : deriv (deriv (legendreFenchel f)) x = 0 := by
    rw [hconst.deriv_eq, deriv_const]
  exact ⟨hd.1, hd.2, hd2⟩

/-- **Unified Plaquette-Energy (`N02`) & Monopole-Density (`N09b`) Maxwell Pinning Corollary**:
for ANY two distinct constraint targets `x, x' ∈ (x₁, x₂)` inside the latent-gap interval —
whether `x = P̄` (energetic plaquette) or `x = ρ_mono` (topological monopole density) — their
effective conjugate couplings coincide identically at `μ_c = (a₁ - a₂) / (x₂ - x₁)`! -/
theorem extensive_two_phase_pinning_plaquette_and_monopole {a₁ x₁ a₂ x₂ x x' : ℝ}
    (hx : x₁ < x₂) (h1 : x₁ < x) (h2 : x < x₂) (h1' : x₁ < x') (h2' : x' < x₂) :
    deriv (legendreFenchel (twoPhaseFreeEnergy a₁ x₁ a₂ x₂)) x =
        deriv (legendreFenchel (twoPhaseFreeEnergy a₁ x₁ a₂ x₂)) x' ∧
      deriv (legendreFenchel (twoPhaseFreeEnergy a₁ x₁ a₂ x₂)) x =
        twoPhaseBetaC a₁ x₁ a₂ x₂ := by
  have hA := (legendreFenchel_twoPhase_hasDerivAt_betaC (c₁ := a₁) (c₂ := a₂) hx h1 h2).2
  have hB := (legendreFenchel_twoPhase_hasDerivAt_betaC (c₁ := a₁) (c₂ := a₂) hx h1' h2').2
  exact ⟨hA.trans hB.symm, hA⟩

/-- Additive log-partition splitting for a decoupled gauge–geometry system:
`factorizedLogZ Z_gauge Z_geom β lam = log (Z_gauge β) + log (Z_geom lam)`. -/
theorem factorizedLogZ_eq_add {Z_gauge Z_geom : ℝ → ℝ} {β lam : ℝ}
    (hg : 0 < Z_gauge β) (hk : 0 < Z_geom lam) :
    factorizedLogZ Z_gauge Z_geom β lam = Real.log (Z_gauge β) + Real.log (Z_geom lam) := by
  unfold factorizedLogZ factorizedZ
  exact Real.log_mul hg.ne' hk.ne'

/-- **Decoupled Extensive Constraint No-Go Theorem (`N09d` Pure Regge Curvature Budget)**:
if the constrained geometric observable `K` is decoupled from the gauge action
(`Z(β, λ) = Z_gauge(β) * Z_geom(λ)` with `Z_gauge β > 0, Z_geom lam > 0`), then
`∂/∂β (ln Z(β, λ)) = ∂/∂β (ln Z_gauge(β))` is **100% INDEPENDENT of `λ` and of the constraint
target `K*`**! -/
theorem decoupled_constraint_zero_coupling_shift {Z_gauge Z_geom : ℝ → ℝ} {Z_gauge' β lam : ℝ}
    (hZ : HasDerivAt Z_gauge Z_gauge' β) (hg : 0 < Z_gauge β) (hk : 0 < Z_geom lam) :
    HasDerivAt (fun b => factorizedLogZ Z_gauge Z_geom b lam) (Z_gauge' / Z_gauge β) β ∧
      deriv (fun b => factorizedLogZ Z_gauge Z_geom b lam) β =
        deriv (fun b => Real.log (Z_gauge b)) β := by
  have hprod : HasDerivAt (fun b => factorizedZ Z_gauge Z_geom b lam) (Z_gauge' * Z_geom lam) β := by
    unfold factorizedZ
    exact hZ.mul_const (Z_geom lam)
  have hlog_prod : HasDerivAt (fun b => factorizedLogZ Z_gauge Z_geom b lam)
      ((Z_gauge' * Z_geom lam) / (Z_gauge β * Z_geom lam)) β :=
    hprod.log (mul_pos hg hk).ne'
  rw [mul_div_mul_right _ _ hk.ne'] at hlog_prod
  have hlog_g : HasDerivAt (fun b => Real.log (Z_gauge b)) (Z_gauge' / Z_gauge β) β :=
    hZ.log hg.ne'
  exact ⟨hlog_prod, hlog_prod.deriv.trans hlog_g.deriv.symm⟩

/-- **Zero Cross-Susceptibility for Decoupled Extensive Constraints (`∂² ln Z / (∂λ ∂β) = 0`)**:
for ALL `lam₁, lam₂` with `Z_geom lam₁ > 0, Z_geom lam₂ > 0`, `∂_β ln Z(β, lam₁) = ∂_β ln Z(β, lam₂)`,
and when `∀ l, 0 < Z_geom l`, the mixed susceptibility `∂_λ (∂_β ln Z(β, λ)) = 0` identically! -/
theorem decoupled_constraint_zero_cross_susceptibility {Z_gauge Z_geom : ℝ → ℝ}
    {Z_gauge' β : ℝ} (hZ : HasDerivAt Z_gauge Z_gauge' β) (hg : 0 < Z_gauge β) :
    (∀ lam₁ lam₂ : ℝ, 0 < Z_geom lam₁ → 0 < Z_geom lam₂ →
      deriv (fun b => factorizedLogZ Z_gauge Z_geom b lam₁) β =
        deriv (fun b => factorizedLogZ Z_gauge Z_geom b lam₂) β) ∧
      ((∀ l : ℝ, 0 < Z_geom l) →
        ∀ lam : ℝ, deriv (fun l => deriv (fun b => factorizedLogZ Z_gauge Z_geom b l) β) lam = 0) := by
  constructor
  · intro l1 l2 h1 h2
    rw [(decoupled_constraint_zero_coupling_shift hZ hg h1).2,
      (decoupled_constraint_zero_coupling_shift hZ hg h2).2]
  · intro hall lam
    have hfun : (fun l : ℝ => deriv (fun b => factorizedLogZ Z_gauge Z_geom b l) β) =
        fun _ => deriv (fun b => Real.log (Z_gauge b)) β :=
      funext fun l => (decoupled_constraint_zero_coupling_shift hZ hg (hall l)).2
    rw [hfun, deriv_const]

/-- Exact finite-product state-space factorization for decoupled gauge × geometry ensembles:
`∑_{(i,j)} w_g(i) w_k(j) exp(β E_g(i) + λ K(j)) = mppZ w_g E_g β * mppZ w_k K λ`. -/
theorem decoupled_product_ensemble_factorization
    {ι κ : Type*} [Fintype ι] [Fintype κ]
    (w_g E_g : ι → ℝ) (w_k K : κ → ℝ) (β lam : ℝ) :
    (∑ p : ι × κ, (w_g p.1 * w_k p.2) * Real.exp (β * E_g p.1 + lam * K p.2)) =
      mppZ w_g E_g β * mppZ w_k K lam := by
  rw [Fintype.sum_prod_type]
  unfold mppZ
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  rw [Real.exp_add]
  ring

/-- **Arbitrary Geometric-Constraint Invariance & Zero Covariance on Decoupled Product Spaces (`N09d`)**:
inserting ANY strictly positive geometric constraint weight `φ : κ → ℝ` (e.g., a Regge curvature
budget penalty `exp(-(γ/2) (K_j - K*)²)`) on a decoupled gauge × geometry product space leaves:
1. the gauge expectation `⟨E_g⟩` 100% IDENTICAL to `mppMean w_g E_g β`;
2. the gauge–geometry covariance `Cov(E_g, K) = 0` identically! -/
theorem decoupled_product_ensemble_constraint_invariance
    {ι κ : Type*} [Fintype ι] [Fintype κ] [Nonempty ι] [Nonempty κ]
    {w_g E_g : ι → ℝ} {φ K : κ → ℝ}
    (hw : ∀ i, 0 < w_g i) (hφ : ∀ j, 0 < φ j) (β : ℝ) :
    let Z_tot := ∑ p : ι × κ, (w_g p.1 * φ p.2) * Real.exp (β * E_g p.1)
    let meanE := (∑ p : ι × κ, E_g p.1 * ((w_g p.1 * φ p.2) * Real.exp (β * E_g p.1))) / Z_tot
    let meanK := (∑ p : ι × κ, K p.2 * ((w_g p.1 * φ p.2) * Real.exp (β * E_g p.1))) / Z_tot
    meanE = mppMean w_g E_g β ∧
      (∑ p : ι × κ, (E_g p.1 - meanE) * (K p.2 - meanK) *
          ((w_g p.1 * φ p.2) * Real.exp (β * E_g p.1))) / Z_tot = 0 := by
  dsimp only
  have hZg : 0 < mppZ w_g E_g β := mppZ_pos hw E_g β
  have hSφ : 0 < ∑ j : κ, φ j := Finset.sum_pos (fun j _ => hφ j) Finset.univ_nonempty
  have hZtot : (∑ p : ι × κ, (w_g p.1 * φ p.2) * Real.exp (β * E_g p.1)) =
      mppZ w_g E_g β * ∑ j : κ, φ j := by
    rw [Fintype.sum_prod_type]
    unfold mppZ
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl; intro i _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro j _
    ring
  have hnumE : (∑ p : ι × κ, E_g p.1 * ((w_g p.1 * φ p.2) * Real.exp (β * E_g p.1))) =
      (∑ i : ι, E_g i * (w_g i * Real.exp (β * E_g i))) * ∑ j : κ, φ j := by
    rw [Fintype.sum_prod_type, Finset.sum_mul]
    apply Finset.sum_congr rfl; intro i _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro j _
    ring
  have hmeanE :
      (∑ p : ι × κ, E_g p.1 * ((w_g p.1 * φ p.2) * Real.exp (β * E_g p.1))) /
          (∑ p : ι × κ, (w_g p.1 * φ p.2) * Real.exp (β * E_g p.1)) =
        mppMean w_g E_g β := by
    rw [hnumE, hZtot, mul_div_mul_right _ _ hSφ.ne']
    unfold mppMean mppProb
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl; intro i _
    ring
  refine ⟨hmeanE, ?_⟩
  rw [hmeanE]
  set mK := (∑ p : ι × κ, K p.2 * ((w_g p.1 * φ p.2) * Real.exp (β * E_g p.1))) /
      (∑ p : ι × κ, (w_g p.1 * φ p.2) * Real.exp (β * E_g p.1))
  have hcov_num :
      (∑ p : ι × κ, (E_g p.1 - mppMean w_g E_g β) * (K p.2 - mK) *
          ((w_g p.1 * φ p.2) * Real.exp (β * E_g p.1))) =
        (∑ i : ι, (E_g i - mppMean w_g E_g β) * (w_g i * Real.exp (β * E_g i))) *
          (∑ j : κ, (K j - mK) * φ j) := by
    rw [Fintype.sum_prod_type, Finset.sum_mul]
    apply Finset.sum_congr rfl; intro i _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro j _
    ring
  have hfirst_zero : ∑ i : ι, (E_g i - mppMean w_g E_g β) * (w_g i * Real.exp (β * E_g i)) = 0 := by
    have hsum1 : ∑ i : ι, mppProb w_g E_g β i = 1 := (mppProb_pos_and_sum_one hw E_g β).2
    have h1 : ∑ i : ι, (E_g i - mppMean w_g E_g β) * (w_g i * Real.exp (β * E_g i)) =
        mppZ w_g E_g β * (∑ i : ι, mppProb w_g E_g β i * E_g i -
          mppMean w_g E_g β * ∑ i : ι, mppProb w_g E_g β i) := by
      rw [mul_sub, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl; intro i _
      unfold mppProb
      have hZne : mppZ w_g E_g β ≠ 0 := hZg.ne'
      field_simp [hZne]
    rw [h1, hsum1, mul_one]
    unfold mppMean
    ring
  rw [hcov_num, hfirst_zero, zero_mul, zero_div]

/-- **Smooth Strictly Convex `C²` Crossover No-Go (`N09c` Fermion-Entropy & `SU(2)` Crossover)**:
for ANY strictly convex `C²` free energy (`f'' > 0` everywhere), EVERY inverse conjugate coupling
map `μ` satisfying `f' (μ x) = x` on `I` is STRICTLY INCREASING (`x < x' → μ x < μ x'`, ZERO
pinning plateau anywhere)! -/
theorem smooth_crossover_conjugate_strictMono {f f' f'' μ : ℝ → ℝ} {I : Set ℝ}
    (hf : ∀ m, HasDerivAt f (f' m) m)
    (hf' : ∀ m, HasDerivAt f' (f'' m) m)
    (hpos : ∀ m, 0 < f'' m)
    (hinv : ∀ x ∈ I, f' (μ x) = x) :
    StrictMonoOn μ I := by
  have hsm : StrictMono f' := (smooth_crossover_deriv_strictMono hf hf' hpos).1
  intro x hx x' hx' hlt
  have hlt' : f' (μ x) < f' (μ x') := by rwa [hinv x hx, hinv x' hx']
  exact hsm.lt_iff_lt.mp hlt'

/-- **Positive Inverse Susceptibility of Smooth `C²` Crossovers (`deriv μ x = 1 / f''(μ x) > 0`)**:
if `μ` is continuous on an open interval `(a, b)` and inverts `f'` (`∀ x ∈ (a, b), f' (μ x) = x`)
for a strictly convex `C²` free energy (`f'' > 0`), then `μ` is differentiable on `(a, b)` with
strictly positive derivative `deriv μ x = 1 / f'' (μ x) > 0`! -/
theorem smooth_crossover_conjugate_hasDerivAt_pos {f f' f'' μ : ℝ → ℝ} {a b x : ℝ}
    (hf : ∀ m, HasDerivAt f (f' m) m)
    (hf' : ∀ m, HasDerivAt f' (f'' m) m)
    (hpos : ∀ m, 0 < f'' m)
    (hinv : ∀ y ∈ Set.Ioo a b, f' (μ y) = y)
    (hcont : ContinuousOn μ (Set.Ioo a b))
    (hx : x ∈ Set.Ioo a b) :
    HasDerivAt μ (1 / f'' (μ x)) x ∧ 0 < deriv μ x := by
  have hsm := smooth_crossover_conjugate_strictMono hf hf' hpos hinv
  have hlim_f' : Filter.Tendsto (fun m : ℝ => (f' m - f' (μ x)) / (m - μ x))
      (nhdsWithin (μ x) {μ x}ᶜ) (nhds (f'' (μ x))) := by
    have hs := hasDerivAt_iff_tendsto_slope.mp (hf' (μ x))
    convert hs using 1
    ext m
    exact (slope_def_field f' (μ x) m).symm
  have hcontAt : ContinuousAt μ x := hcont.continuousAt (Ioo_mem_nhds hx.1 hx.2)
  have hmaps : Filter.Tendsto μ (nhdsWithin x {x}ᶜ) (nhdsWithin (μ x) {μ x}ᶜ) := by
    refine tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _
      (hcontAt.tendsto.mono_left nhdsWithin_le_nhds) ?_
    filter_upwards [mem_nhdsWithin_of_mem_nhds (Ioo_mem_nhds hx.1 hx.2), self_mem_nhdsWithin]
      with y hy hne
    exact hsm.injOn.ne hy hx hne
  have hcomp := hlim_f'.comp hmaps
  have hinv_lim := hcomp.inv₀ (hpos (μ x)).ne'
  have hslope_eq : (fun y : ℝ => ((f' (μ y) - f' (μ x)) / (μ y - μ x))⁻¹) =ᶠ[nhdsWithin x {x}ᶜ]
      slope μ x := by
    filter_upwards [mem_nhdsWithin_of_mem_nhds (Ioo_mem_nhds hx.1 hx.2)] with y hy
    simp only [hinv y hy, hinv x hx, inv_div, slope_def_field]
  have hμ_slope : Filter.Tendsto (slope μ x) (nhdsWithin x {x}ᶜ) (nhds (1 / f'' (μ x))) := by
    rw [one_div]
    exact hinv_lim.congr' hslope_eq
  have hd : HasDerivAt μ (1 / f'' (μ x)) x := hasDerivAt_iff_tendsto_slope.mpr hμ_slope
  exact ⟨hd, by rw [hd.deriv]; exact div_pos one_pos (hpos (μ x))⟩

/-- **Exact Strictly Increasing Legendre–Fenchel Derivative on Smooth `C²` Crossovers**:
contrasting sharply with the flat Maxwell plateau `deriv s* ≡ μ_c` (`deriv² s* = 0`), on any
smooth strictly convex `C²` crossover (`f'' > 0`), `HasDerivAt (legendreFenchel f) (μ x) x`,
`deriv (legendreFenchel f) x = μ x`, and `StrictMonoOn (deriv (legendreFenchel f)) (Set.Ioo a b)`! -/
theorem smooth_crossover_legendre_deriv_strictMono {f f' f'' μ : ℝ → ℝ} {a b : ℝ}
    (hf : ∀ m, HasDerivAt f (f' m) m)
    (hf' : ∀ m, HasDerivAt f' (f'' m) m)
    (hpos : ∀ m, 0 < f'' m)
    (hinv : ∀ y ∈ Set.Ioo a b, f' (μ y) = y)
    (hcont : ContinuousOn μ (Set.Ioo a b)) :
    (∀ x ∈ Set.Ioo a b,
      HasDerivAt (legendreFenchel f) (μ x) x ∧ deriv (legendreFenchel f) x = μ x) ∧
      StrictMonoOn (deriv (legendreFenchel f)) (Set.Ioo a b) := by
  have hhd : ∀ x ∈ Set.Ioo a b,
      HasDerivAt (legendreFenchel f) (μ x) x ∧ deriv (legendreFenchel f) x = μ x := by
    intro x hx
    have hμd := (smooth_crossover_conjugate_hasDerivAt_pos hf hf' hpos hinv hcont hx).1
    have hfμ : HasDerivAt (fun y => f (μ y)) (f' (μ x) * (1 / f'' (μ x))) x :=
      (hf (μ x)).comp x hμd
    have hmul : HasDerivAt (fun y => y * μ y) (1 * μ x + x * (1 / f'' (μ x))) x :=
      (hasDerivAt_id x).mul hμd
    have hsub : HasDerivAt (fun y => y * μ y - f (μ y)) (μ x) x := by
      convert hmul.sub hfμ using 1
      rw [hinv x hx]
      ring
    have hev : (fun y => y * μ y - f (μ y)) =ᶠ[nhds x] legendreFenchel f := by
      filter_upwards [Ioo_mem_nhds hx.1 hx.2] with y hy
      have hleg := (smooth_crossover_legendreFenchel_eq hf hf' hpos (μ y)).2
      rw [hinv y hy] at hleg
      exact hleg.symm
    have hd := hsub.congr_of_eventuallyEq hev.symm
    exact ⟨hd, hd.deriv⟩
  refine ⟨hhd, fun x hx x' hx' hlt => ?_⟩
  rw [(hhd x hx).2, (hhd x' hx').2]
  exact smooth_crossover_conjugate_strictMono hf hf' hpos hinv hx hx' hlt

/-- Elementary properties of the quadratic Gaussian penalty `S_pen(x) = (γ / 2) (x - x*)²`:
non-negativity, unique zero at `x = x*`, and exact derivative `γ * (x - x*)`. -/
theorem gaussPenalty_properties {γ : ℝ} (hγ : 0 < γ) (xStar x : ℝ) :
    0 ≤ gaussPenalty γ xStar x ∧
      (gaussPenalty γ xStar x = 0 ↔ x = xStar) ∧
      HasDerivAt (gaussPenalty γ xStar) (γ * (x - xStar)) x := by
  refine ⟨by unfold gaussPenalty; positivity, ?_, ?_⟩
  · unfold gaussPenalty
    constructor
    · intro h0
      have hsq : (x - xStar) ^ 2 = 0 := (mul_eq_zero.mp h0).resolve_left (by linarith)
      linarith [sq_eq_zero_iff.mp hsq]
    · rintro rfl; ring
  · have hlin : HasDerivAt (fun t : ℝ => t - xStar) 1 x := (hasDerivAt_id x).sub_const xStar
    have hsq : HasDerivAt (fun t : ℝ => (t - xStar) ^ 2) (2 * (x - xStar) ^ 1 * 1) x := hlin.pow 2
    unfold gaussPenalty
    convert hsq.const_mul (γ / 2) using 1
    ring

/-- **Exact Two-Phase Primal Gaussian Penalty Saddle-Point Identity (`O(1/γ)` Target Error & Exact `μ_c` Pinning)**:
for ANY two-phase latent-gap interval `x₁ < x* < x₂` with critical field `μ_c = twoPhaseBetaC a₁ x₁ a₂ x₂`,
margin `d = min (x* - x₁) (x₂ - x*) > 0`, bare coupling `μ₀ : ℝ`, and stiffness `γ > |μ_c - μ₀| / d`:
1. The primal saddle point `x_hat = x* + (μ_c - μ₀) / γ` lies strictly inside `(x₁, x₂)`;
2. Its deviation from `x*` obeys the exact `O(1/γ)` law `|x_hat - x*| = |μ_c - μ₀| / γ`;
3. The effective conjugate field `μ_eff = μ₀ + deriv (gaussPenalty γ x*) x_hat = μ₀ + γ (x_hat - x*)`
   equals `μ_c` IDENTICALLY (and in the Helmholtz convention `F_H(x) = -μ_c x`, `x_hat` is the unique
   global minimizer of `F_H(x) + μ₀ x + gaussPenalty γ x* x` on `[x₁, x₂]`)! -/
theorem gaussPenalty_twoPhase_primal_saddle_exact {a₁ x₁ a₂ x₂ xStar μ₀ γ : ℝ}
    (h1 : x₁ < xStar) (h2 : xStar < x₂) (hγ : 0 < γ)
    (hγ_big : |twoPhaseBetaC a₁ x₁ a₂ x₂ - μ₀| / min (xStar - x₁) (x₂ - xStar) < γ) :
    let μc := twoPhaseBetaC a₁ x₁ a₂ x₂
    let xHat := xStar + (μc - μ₀) / γ
    x₁ < xHat ∧ xHat < x₂ ∧
      |xHat - xStar| = |μc - μ₀| / γ ∧
      μ₀ + deriv (gaussPenalty γ xStar) xHat = μc ∧
      (∀ x : ℝ, x ≠ xHat →
        (-(μc - μ₀) * xHat + gaussPenalty γ xStar xHat) <
          (-(μc - μ₀) * x + gaussPenalty γ xStar x)) := by
  dsimp only
  set μc := twoPhaseBetaC a₁ x₁ a₂ x₂
  set d := min (xStar - x₁) (x₂ - xStar)
  have hd : 0 < d := lt_min (by linarith) (by linarith)
  set xHat := xStar + (μc - μ₀) / γ
  have hshift_lt : |μc - μ₀| / γ < d := by
    have h1' : |μc - μ₀| < γ * d := (div_lt_iff₀ hd).mp hγ_big
    exact (div_lt_iff₀ hγ).mpr (by linarith)
  have hshift_abs : |xHat - xStar| = |μc - μ₀| / γ := by
    have hsub : xHat - xStar = (μc - μ₀) / γ := by dsimp [xHat]; ring
    rw [hsub, abs_div, abs_of_pos hγ]
  have h1_hat : x₁ < xHat := by
    have hle : d ≤ xStar - x₁ := min_le_left _ _
    have hlow : -(|μc - μ₀| / γ) ≤ xHat - xStar := by rw [← hshift_abs]; exact neg_abs_le _
    linarith
  have h2_hat : xHat < x₂ := by
    have hle : d ≤ x₂ - xStar := min_le_right _ _
    have hhi : xHat - xStar ≤ |μc - μ₀| / γ := by rw [← hshift_abs]; exact le_abs_self _
    linarith
  have hμeff : μ₀ + deriv (gaussPenalty γ xStar) xHat = μc := by
    rw [(gaussPenalty_properties hγ xStar xHat).2.2.deriv]
    dsimp [xHat]
    field_simp [hγ.ne']
    ring
  refine ⟨h1_hat, h2_hat, hshift_abs, hμeff, fun x hne => ?_⟩
  have hquad :
      (-(μc - μ₀) * x + gaussPenalty γ xStar x) -
          (-(μc - μ₀) * xHat + gaussPenalty γ xStar xHat) =
        (γ / 2 : ℝ) * (x - xHat) ^ 2 := by
    unfold gaussPenalty
    dsimp [xHat]
    field_simp [hγ.ne']
    ring
  have hpos : 0 < (γ / 2 : ℝ) * (x - xHat) ^ 2 :=
    mul_pos (by linarith) (sq_pos_of_ne_zero (sub_ne_zero.mpr hne))
  linarith

/-- **Exact Two-Phase Dual Moreau–Yosida Pinning Theorem (`μ_hat(γ) = μ_c` Exactly!)**:
for ANY target `x* ∈ (x₁, x₂)` inside a two-phase latent-gap interval (`x₁ < x₂`, margin
`d = min (x* - x₁) (x₂ - x*) > 0`) and ANY penalty stiffness `γ > 0` satisfying
`|μ_c - μ₀| ≤ γ * d`, the dual penalized free energy
`Ψ_γ(μ) = f_two(μ) - x* * μ + (μ - μ₀)² / (2 γ)` attains its **UNIQUE STRICT GLOBAL MINIMUM**
at `μ = μ_c` on ALL of `ℝ`! -/
theorem gaussPenalty_twoPhase_dual_exact_pinning {a₁ x₁ a₂ x₂ xStar μ₀ γ : ℝ}
    (hx : x₁ < x₂) (hγ : 0 < γ)
    (hγ_ge : |twoPhaseBetaC a₁ x₁ a₂ x₂ - μ₀| ≤ γ * min (xStar - x₁) (x₂ - xStar)) :
    let f := twoPhaseFreeEnergy a₁ x₁ a₂ x₂
    let μc := twoPhaseBetaC a₁ x₁ a₂ x₂
    ∀ μ : ℝ, μ ≠ μc →
      dualPenalizedFreeEnergy f γ xStar μ₀ μc < dualPenalizedFreeEnergy f γ xStar μ₀ μ := by
  dsimp only
  set f := twoPhaseFreeEnergy a₁ x₁ a₂ x₂
  set μc := twoPhaseBetaC a₁ x₁ a₂ x₂
  set d := min (xStar - x₁) (x₂ - xStar)
  have hcr := twoPhaseFreeEnergy_at_betaC (c₁ := a₁) (c₂ := a₂) hx
  intro μ hne
  have hf_gap : d * |μ - μc| ≤ (f μ - xStar * μ) - (f μc - xStar * μc) := by
    dsimp only [f]
    rcases le_or_gt μ μc with hle | hgt
    · rw [twoPhaseFreeEnergy_eq_phase1 hx hle, hcr.2, abs_of_nonpos (by linarith)]
      have hd1 : d ≤ xStar - x₁ := min_le_left _ _
      nlinarith
    · rw [twoPhaseFreeEnergy_eq_phase2 hx hgt.le, hcr.2, hcr.1, abs_of_pos (by linarith)]
      have hd2 : d ≤ x₂ - xStar := min_le_right _ _
      nlinarith
  have hpen_diff :
      (μ - μ₀) ^ 2 / (2 * γ) - (μc - μ₀) ^ 2 / (2 * γ) =
        (μ - μc) ^ 2 / (2 * γ) + ((μc - μ₀) / γ) * (μ - μc) := by
    field_simp [hγ.ne']
    ring
  have hlin_bound : -(((μc - μ₀) / γ) * (μ - μc)) ≤ d * |μ - μc| := by
    have h1' : |μc - μ₀| / γ ≤ d := (div_le_iff₀ hγ).mpr (by linarith)
    have h2' : -(((μc - μ₀) / γ) * (μ - μc)) ≤ |((μc - μ₀) / γ) * (μ - μc)| := by
      rw [← abs_neg]; exact le_abs_self _
    rw [abs_mul, abs_div, abs_of_pos hγ] at h2'
    exact le_trans h2' (mul_le_mul_of_nonneg_right h1' (abs_nonneg _))
  have hsq_pos : 0 < (μ - μc) ^ 2 / (2 * γ) :=
    div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hne)) (by positivity)
  have htot :
      dualPenalizedFreeEnergy f γ xStar μ₀ μ - dualPenalizedFreeEnergy f γ xStar μ₀ μc =
        ((f μ - xStar * μ) - (f μc - xStar * μc)) +
          ((μ - μc) ^ 2 / (2 * γ) + ((μc - μ₀) / γ) * (μ - μc)) := by
    unfold dualPenalizedFreeEnergy
    linarith [hpen_diff]
  linarith

/-- **Exact `O(1/γ)` Convergence of Smooth `C²` Gaussian Penalty Saddle Points**:
for ANY strongly convex `C²` free energy (`∀ μ, m ≤ f'' μ`, `m > 0`) with target `x* = f'(μ_c)`,
bare field `μ₀`, and penalty stiffness `γ > 0`: ANY solution `μ_eff` of the exact Gaussian penalty
saddle-point equation `μ_eff = μ₀ + γ * (x* - f'(μ_eff))` obeys
`|μ_eff - μ_c| ≤ |μ₀ - μ_c| / (1 + γ * m) ≤ |μ₀ - μ_c| / (γ * m)`! -/
theorem gaussPenalty_smooth_saddle_inv_gamma_convergence {f' f'' : ℝ → ℝ} {m μ₀ μ_c μ_eff γ : ℝ}
    (hf' : ∀ μ, HasDerivAt f' (f'' μ) μ) (hm : 0 < m) (hcurv : ∀ μ, m ≤ f'' μ)
    (hγ : 0 < γ) (hsaddle : μ_eff = μ₀ + γ * (f' μ_c - f' μ_eff)) :
    |μ_eff - μ_c| ≤ |μ₀ - μ_c| / (1 + γ * m) ∧
      |μ_eff - μ_c| ≤ |μ₀ - μ_c| / (γ * m) := by
  have h1gm : 0 < 1 + γ * m := by positivity
  have hgm : 0 < γ * m := mul_pos hγ hm
  have hmain : |μ_eff - μ_c| ≤ |μ₀ - μ_c| / (1 + γ * m) := by
    by_cases heq : μ_eff = μ_c
    · rw [heq, sub_self, abs_zero]
      exact div_nonneg (abs_nonneg _) h1gm.le
    · rcases lt_or_gt_of_ne heq with hlt | hgt
      · have hmvt := exists_hasDerivAt_eq_slope f' f'' hlt
          (fun x _ => (hf' x).continuousAt.continuousWithinAt) (fun x _ => hf' x)
        rcases hmvt with ⟨ξ, _, hslope⟩
        have hfdiff : f' μ_c - f' μ_eff = f'' ξ * (μ_c - μ_eff) := by
          have hne : μ_c - μ_eff ≠ 0 := sub_ne_zero.mpr hlt.ne'
          exact ((eq_div_iff hne).mp hslope).symm
        have hlin : (1 + γ * f'' ξ) * (μ_c - μ_eff) = μ_c - μ₀ := by
          rw [hfdiff] at hsaddle; linarith
        have hfac : 1 + γ * m ≤ 1 + γ * f'' ξ := by nlinarith [hcurv ξ]
        have hfac_pos : 0 < 1 + γ * f'' ξ := lt_of_lt_of_le h1gm hfac
        rw [abs_sub_comm μ_eff μ_c, abs_sub_comm μ₀ μ_c,
          abs_of_pos (by linarith : 0 < μ_c - μ_eff)]
        have hpos_rhs : 0 < μ_c - μ₀ := by rw [← hlin]; exact mul_pos hfac_pos (by linarith)
        rw [abs_of_pos hpos_rhs, le_div_iff₀ h1gm]
        nlinarith
      · have hmvt := exists_hasDerivAt_eq_slope f' f'' hgt
          (fun x _ => (hf' x).continuousAt.continuousWithinAt) (fun x _ => hf' x)
        rcases hmvt with ⟨ξ, _, hslope⟩
        have hfdiff : f' μ_eff - f' μ_c = f'' ξ * (μ_eff - μ_c) := by
          have hne : μ_eff - μ_c ≠ 0 := sub_ne_zero.mpr hgt.ne'
          exact ((eq_div_iff hne).mp hslope).symm
        have hlin : (1 + γ * f'' ξ) * (μ_eff - μ_c) = μ₀ - μ_c := by
          have hneg : f' μ_c - f' μ_eff = -(f'' ξ * (μ_eff - μ_c)) := by linarith
          rw [hneg] at hsaddle; linarith
        have hfac : 1 + γ * m ≤ 1 + γ * f'' ξ := by nlinarith [hcurv ξ]
        have hfac_pos : 0 < 1 + γ * f'' ξ := lt_of_lt_of_le h1gm hfac
        rw [abs_of_pos (by linarith : 0 < μ_eff - μ_c)]
        have hpos_rhs : 0 < μ₀ - μ_c := by rw [← hlin]; exact mul_pos hfac_pos (by linarith)
        rw [abs_of_pos hpos_rhs, le_div_iff₀ h1gm]
        nlinarith
  refine ⟨hmain, le_trans hmain ?_⟩
  exact div_le_div_of_nonneg_left (abs_nonneg _) hgm (by linarith)

/-- Exact `Filter.Tendsto` `O(1/γ)` vanishing of both `C / γ` and `C / (1 + γ * m)` as `γ → +∞`. -/
theorem gaussPenalty_inv_gamma_tendsto_zero (C : ℝ) {m : ℝ} (hm : 0 < m) :
    Filter.Tendsto (fun γ : ℝ => |C| / γ) Filter.atTop (nhds 0) ∧
      Filter.Tendsto (fun γ : ℝ => |C| / (1 + γ * m)) Filter.atTop (nhds 0) := by
  constructor
  · rw [Metric.tendsto_atTop]
    intro ε hε
    refine ⟨|C| / ε + 1, fun γ hγ => ?_⟩
    have hγpos : 0 < γ := lt_of_lt_of_le (by positivity) hγ
    rw [Real.dist_eq, sub_zero, abs_of_nonneg (div_nonneg (abs_nonneg C) hγpos.le),
      div_lt_iff₀ hγpos]
    have h1 : |C| / ε < γ := by linarith
    have h2 : |C| < γ * ε := (div_lt_iff₀ hε).mp h1
    linarith
  · rw [Metric.tendsto_atTop]
    intro ε hε
    refine ⟨|C| / (m * ε) + 1, fun γ hγ => ?_⟩
    have hγpos : 0 < γ := lt_of_lt_of_le (by positivity) hγ
    have hden : 0 < 1 + γ * m := by positivity
    rw [Real.dist_eq, sub_zero, abs_of_nonneg (div_nonneg (abs_nonneg C) hden.le),
      div_lt_iff₀ hden]
    have h1 : |C| / (m * ε) < γ := by linarith
    have h2 : |C| < γ * (m * ε) := (div_lt_iff₀ (mul_pos hm hε)).mp h1
    nlinarith

/-- **Unified Extensive-Constraint Tri-Regime Separation Theorem (`N09`)**:
combines all three extensive-constraint mechanisms into one crisp dichotomy:
1. **Coupled First-Order Phase Coexistence (`Δx = x₂ - x₁ > 0`, `N02`/`N09b`)**: constant Maxwell
   pinning `deriv s* x = μ_c` across the entire open interval `(x₁, x₂)`;
2. **Decoupled Extensive Constraint (`Z(β, λ) = Z_gauge(β) * Z_geom(λ)`, `N09d`)**: zero coupling
   shift `∂_β ln Z(β, λ) = ∂_β ln Z_gauge(β)` completely independent of `λ`;
3. **Smooth Strictly Convex `C²` Crossover (`f'' > 0`, `N09c`/`SU(2)`)**: strictly increasing
   conjugate coupling `μ(x) < μ(x')` for all `x < x'` (zero pinning plateau)! -/
theorem extensive_constraint_tri_regime_separation
    {a₁ x₁ a₂ x₂ x_p : ℝ} (hx : x₁ < x₂) (hp1 : x₁ < x_p) (hp2 : x_p < x₂)
    {Z_gauge Z_geom : ℝ → ℝ} {Z_gauge' β lam : ℝ}
    (hZ : HasDerivAt Z_gauge Z_gauge' β) (hg : 0 < Z_gauge β) (hk : 0 < Z_geom lam)
    {f f' f'' μ : ℝ → ℝ} {I : Set ℝ}
    (hf : ∀ m, HasDerivAt f (f' m) m) (hf' : ∀ m, HasDerivAt f' (f'' m) m)
    (hpos : ∀ m, 0 < f'' m) (hinv : ∀ y ∈ I, f' (μ y) = y) :
    deriv (legendreFenchel (twoPhaseFreeEnergy a₁ x₁ a₂ x₂)) x_p =
        twoPhaseBetaC a₁ x₁ a₂ x₂ ∧
      deriv (fun b => factorizedLogZ Z_gauge Z_geom b lam) β =
        deriv (fun b => Real.log (Z_gauge b)) β ∧
      StrictMonoOn μ I :=
  ⟨(legendreFenchel_twoPhase_hasDerivAt_betaC hx hp1 hp2).2,
   (decoupled_constraint_zero_coupling_shift hZ hg hk).2,
   smooth_crossover_conjugate_strictMono hf hf' hpos hinv⟩

end ExtensiveConstraintMaxwellSeparation

end Pillar3TopologicalDecouplingAndExtensivePinning

/-! ## Pillar 4 (`N01c`): Exact Tong `ℤ_6`-Invariant `q = 6` Wrapped von Mises Auxiliary Proposal Measure, Non-Perturbative `b = 1 → 2` `sin²θ_W` Running Monotonicity, & `norm-003` Master Synthesis -/

section Pillar4WrappedVonMisesAndSin2Blocking

/-! ### 4A. Exact `q`-Fold Wrapped von Mises Measure, Periodic Change-of-Variables Jacobian Cancellation, & `ℤ_2`/`ℤ_3`/Tong `ℤ_6` Symmetrized Densities -/

section WrappedVonMisesAndCenterSymmetrization

/-- Exact `q`-fold wrapped von Mises auxiliary proposal density on `[-π, π]`:
`wrappedVM q κ φ₀ I₀ θ = exp(κ * cos(q * θ - φ₀)) / (2 * π * I₀)`. -/
def wrappedVM (q : ℕ) (κ φ₀ I₀ θ : ℝ) : ℝ :=
  Real.exp (κ * Real.cos ((q : ℝ) * θ - φ₀)) / (2 * Real.pi * I₀)

/-- Exact modified Bessel normalization constant `I₀(κ) = (1 / (2 π)) ∫_{-π}^{π} exp(κ cos ψ) dψ`. -/
def besselI0Const (κ : ℝ) : ℝ :=
  (1 / (2 * Real.pi)) * ∫ ψ in (-Real.pi)..Real.pi, Real.exp (κ * Real.cos ψ)

/-- Exact `ℤ_2`-symmetrized (`SU(2)` center-invariant) `cosh` density `q2Sym κ x = cosh(κ x)`. -/
def q2Sym (κ x : ℝ) : ℝ :=
  Real.cosh (κ * x)

/-- Exact `ℤ_N`-symmetrized `N`-root-of-unity mixture density on `ℂ`:
`qNSym N κ z = (1 / N) * ∑_{k=0}^{N-1} exp(κ * Re(ζ_N^k * z))`. -/
def qNSym (N : ℕ) (κ : ℝ) (z : ℂ) : ℝ :=
  (1 / (N : ℝ)) * ∑ k : Fin N, Real.exp (κ * ((zetaN N) ^ k.val * z).re)

/-- Exact `ℤ_3`-symmetrized (`SU(3)` center-invariant) 3-root-of-unity mixture density
`q3Sym κ z = qNSym 3 κ z`. -/
def q3Sym (κ : ℝ) (z : ℂ) : ℝ :=
  qNSym 3 κ z

/-- Combined Tong `ℤ_6`-invariant auxiliary proposal density on `U(1) × SU(2) × SU(3)`:
`wrappedVM 6 κ₁ φ₀ I₀ θ * q2Sym κ₂ (Re Tr U₂) * q3Sym κ₃ (Tr U₃)`. -/
def tongJointProposal (κ₁ φ₀ I₀ κ₂ κ₃ θ : ℝ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) : ℝ :=
  wrappedVM 6 κ₁ φ₀ I₀ θ * q2Sym κ₂ (Matrix.trace U₂).re * q3Sym κ₃ (Matrix.trace U₃)

/-- Strict positivity of `wrappedVM q κ φ₀ I₀ θ` for ALL `q : ℕ`, `κ, φ₀, θ : ℝ`, and `I₀ > 0`. -/
theorem wrappedVM_pos (q : ℕ) (κ φ₀ : ℝ) {I₀ : ℝ} (hI : 0 < I₀) (θ : ℝ) :
    0 < wrappedVM q κ φ₀ I₀ θ := by
  unfold wrappedVM
  exact div_pos (Real.exp_pos _) (by positivity)

/-- **Exact `ℤ_q` Shift Invariance of `wrappedVM` (`∀ q ≥ 1, ∀ k : ℤ`)**:
`wrappedVM q κ φ₀ I₀ (θ + 2 π k / q) = wrappedVM q κ φ₀ I₀ θ` identically! -/
theorem wrappedVM_zq_shift_invariant {q : ℕ} (hq : 1 ≤ q) (κ φ₀ I₀ θ : ℝ) (k : ℤ) :
    wrappedVM q κ φ₀ I₀ (θ + 2 * Real.pi * (k : ℝ) / (q : ℝ)) = wrappedVM q κ φ₀ I₀ θ := by
  have hqR : (q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  unfold wrappedVM
  have harg : (q : ℝ) * (θ + 2 * Real.pi * (k : ℝ) / (q : ℝ)) - φ₀ =
      ((q : ℝ) * θ - φ₀) + (k : ℝ) * (2 * Real.pi) := by
    field_simp [hqR]
    ring
  rw [harg, Real.cos_add_int_mul_two_pi]

/-- **Exact Tong `q = 6` `ℤ_6` Auxiliary Proposal Invariance (`N01c`)**:
for ALL `k : ℤ`, `wrappedVM 6 κ φ₀ I₀ (θ + 2 π k / 6) = wrappedVM 6 κ φ₀ I₀ θ` and
`wrappedVM 6 κ φ₀ I₀ (θ + π / 3) = wrappedVM 6 κ φ₀ I₀ θ`! -/
theorem wrappedVM_tong_z6_invariant (κ φ₀ I₀ θ : ℝ) (k : ℤ) :
    wrappedVM 6 κ φ₀ I₀ (θ + 2 * Real.pi * (k : ℝ) / 6) = wrappedVM 6 κ φ₀ I₀ θ ∧
      wrappedVM 6 κ φ₀ I₀ (θ + Real.pi / 3) = wrappedVM 6 κ φ₀ I₀ θ := by
  have h1 := wrappedVM_zq_shift_invariant (q := 6) (by omega) κ φ₀ I₀ θ k
  have h2 := wrappedVM_zq_shift_invariant (q := 6) (by omega) κ φ₀ I₀ θ 1
  simp only [Nat.cast_ofNat] at h1 h2
  refine ⟨h1, ?_⟩
  have harg : θ + 2 * Real.pi * ((1 : ℤ) : ℝ) / 6 = θ + Real.pi / 3 := by push_cast; ring
  rwa [harg] at h2

/-- Exact `2π`-periodicity of `wrappedVM q κ φ₀ I₀` for ALL `q : ℕ`. -/
theorem wrappedVM_two_pi_periodic (q : ℕ) (κ φ₀ I₀ : ℝ) :
    Function.Periodic (wrappedVM q κ φ₀ I₀) (2 * Real.pi) := by
  intro θ
  unfold wrappedVM
  have harg : (q : ℝ) * (θ + 2 * Real.pi) - φ₀ =
      ((q : ℝ) * θ - φ₀) + ((q : ℤ) : ℝ) * (2 * Real.pi) := by
    push_cast; ring
  rw [harg, Real.cos_add_int_mul_two_pi]

/-- Exact uniform upper/lower bounds and `q`-fold mode equality of `wrappedVM`:
for `κ ≥ 0, I₀ > 0`, `exp(-κ) / (2 π I₀) ≤ wrappedVM q κ φ₀ I₀ θ ≤ exp(κ) / (2 π I₀)`, with
the exact peak attained at ALL `q` equivalent modes `θ_k = (φ₀ + 2 π k) / q` (`q ≥ 1, k : ℤ`)! -/
theorem wrappedVM_bounds_and_modes {q : ℕ} (hq : 1 ≤ q) {κ I₀ : ℝ}
    (hκ : 0 ≤ κ) (hI : 0 < I₀) (φ₀ θ : ℝ) (k : ℤ) :
    Real.exp (-κ) / (2 * Real.pi * I₀) ≤ wrappedVM q κ φ₀ I₀ θ ∧
      wrappedVM q κ φ₀ I₀ θ ≤ Real.exp κ / (2 * Real.pi * I₀) ∧
      wrappedVM q κ φ₀ I₀ ((φ₀ + 2 * Real.pi * (k : ℝ)) / (q : ℝ)) =
        Real.exp κ / (2 * Real.pi * I₀) := by
  have hden : 0 < 2 * Real.pi * I₀ := by positivity
  have hqR : (q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  refine ⟨?_, ?_, ?_⟩
  · unfold wrappedVM
    apply div_le_div_of_nonneg_right _ hden.le
    exact Real.exp_le_exp.mpr (by nlinarith [Real.neg_one_le_cos ((q : ℝ) * θ - φ₀)])
  · unfold wrappedVM
    apply div_le_div_of_nonneg_right _ hden.le
    exact Real.exp_le_exp.mpr (by nlinarith [Real.cos_le_one ((q : ℝ) * θ - φ₀)])
  · unfold wrappedVM
    have harg : (q : ℝ) * ((φ₀ + 2 * Real.pi * (k : ℝ)) / (q : ℝ)) - φ₀ =
        0 + (k : ℝ) * (2 * Real.pi) := by
      field_simp [hqR]; ring
    rw [harg, Real.cos_add_int_mul_two_pi, Real.cos_zero, mul_one]

/-- Exact multi-period integral identity for continuous `T`-periodic functions:
`∫ u in a..(a + q * T), f u = q * ∫ u in a..(a + T), f u` for all `q : ℕ`. -/
theorem periodic_integral_mul_nat_shift {f : ℝ → ℝ} {T : ℝ}
    (hper : Function.Periodic f T) (hcont : Continuous f) (a : ℝ) (q : ℕ) :
    (∫ u in a..(a + (q : ℝ) * T), f u) = (q : ℝ) * ∫ u in a..(a + T), f u := by
  induction q with
  | zero => simp
  | succ k ih =>
      have hcast : a + ((k + 1 : ℕ) : ℝ) * T = (a + (k : ℝ) * T) + T := by push_cast; ring
      rw [hcast]
      have hsplit := intervalIntegral.integral_add_adjacent_intervals
        (hcont.intervalIntegrable (μ := MeasureTheory.volume) a (a + (k : ℝ) * T))
        (hcont.intervalIntegrable (μ := MeasureTheory.volume) (a + (k : ℝ) * T) ((a + (k : ℝ) * T) + T))
      rw [← hsplit, ih, hper.intervalIntegral_add_eq (a + (k : ℝ) * T) a]
      push_cast
      ring

/-- **Exact `q`-Fold Periodic Change-of-Variables Integral Identity (`1/q * q = 1` Jacobian Cancellation)**:
for EVERY continuous `2π`-periodic function `f : ℝ → ℝ` and EVERY `q : ℕ` with `1 ≤ q`,
`∫ θ in (-π)..π, f (q * θ) = ∫ ψ in (-π)..π, f ψ`! -/
theorem periodic_integral_comp_mul_nat {f : ℝ → ℝ}
    (hper : Function.Periodic f (2 * Real.pi)) (hcont : Continuous f)
    {q : ℕ} (hq : 1 ≤ q) :
    (∫ θ in (-Real.pi)..Real.pi, f ((q : ℝ) * θ)) = ∫ ψ in (-Real.pi)..Real.pi, f ψ := by
  have hqR : (q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  rw [intervalIntegral.integral_comp_mul_left f hqR]
  simp only [smul_eq_mul]
  have hend : (q : ℝ) * Real.pi = (q : ℝ) * (-Real.pi) + (q : ℝ) * (2 * Real.pi) := by ring
  rw [hend, periodic_integral_mul_nat_shift hper hcont ((q : ℝ) * (-Real.pi)) q]
  rw [hper.intervalIntegral_add_eq ((q : ℝ) * (-Real.pi)) (-Real.pi)]
  have hpi : -Real.pi + 2 * Real.pi = Real.pi := by ring
  rw [hpi, ← mul_assoc, inv_mul_cancel₀ hqR, one_mul]

/-- **Exact Tong `q = 6` Change-of-Variables Jacobian Cancellation (`1/6 * 6 = 1`)**:
for EVERY continuous `2π`-periodic function `f : ℝ → ℝ`,
`∫ θ in (-π)..π, f (6 * θ) = ∫ ψ in (-π)..π, f ψ`! -/
theorem periodic_integral_comp_mul_six {f : ℝ → ℝ}
    (hper : Function.Periodic f (2 * Real.pi)) (hcont : Continuous f) :
    (∫ θ in (-Real.pi)..Real.pi, f (6 * θ)) = ∫ ψ in (-Real.pi)..Real.pi, f ψ := by
  simpa using periodic_integral_comp_mul_nat hper hcont (q := 6) (by omega)

/-- Exact positivity, normalization at `κ = 0` (`I₀(0) = 1`), and evenness `I₀(-κ) = I₀(κ)` of
`besselI0Const`. -/
theorem besselI0Const_pos_zero_and_even (κ : ℝ) :
    0 < besselI0Const κ ∧ besselI0Const 0 = 1 ∧ besselI0Const (-κ) = besselI0Const κ := by
  have hpos : 0 < besselI0Const κ := by
    unfold besselI0Const
    have hcont : Continuous (fun ψ : ℝ => Real.exp (κ * Real.cos ψ)) := by fun_prop
    have hint_pos : 0 < ∫ ψ in (-Real.pi)..Real.pi, Real.exp (κ * Real.cos ψ) :=
      intervalIntegral.integral_pos (by linarith [Real.pi_pos]) hcont.continuousOn
        (fun ψ _ => (Real.exp_pos _).le)
        ⟨0, ⟨by linarith [Real.pi_pos], by linarith [Real.pi_pos]⟩, Real.exp_pos _⟩
    exact mul_pos (by positivity) hint_pos
  have hzero : besselI0Const 0 = 1 := by
    unfold besselI0Const
    simp only [zero_mul, Real.exp_zero, intervalIntegral.integral_const, smul_eq_mul, mul_one]
    have h2pi : 2 * Real.pi ≠ 0 := by positivity
    rw [sub_neg_eq_add, show Real.pi + Real.pi = 2 * Real.pi by ring]
    field_simp [h2pi]
  have heven : besselI0Const (-κ) = besselI0Const κ := by
    unfold besselI0Const
    congr 1
    have hper : Function.Periodic (fun ψ : ℝ => Real.exp (κ * Real.cos ψ)) (2 * Real.pi) := by
      intro ψ; simp only [Real.cos_add_two_pi]
    have hshift :
        (∫ ψ in (-Real.pi)..Real.pi, Real.exp (-κ * Real.cos ψ)) =
          ∫ ψ in (-Real.pi)..Real.pi, Real.exp (κ * Real.cos (ψ + Real.pi)) := by
      apply intervalIntegral.integral_congr
      intro ψ _
      dsimp only
      rw [Real.cos_add_pi]
      ring_nf
    rw [hshift, intervalIntegral.integral_comp_add_right (fun u => Real.exp (κ * Real.cos u)) Real.pi]
    have h1 : -Real.pi + Real.pi = (0 : ℝ) := by ring
    have h2 : Real.pi + Real.pi = (0 : ℝ) + 2 * Real.pi := by ring
    rw [h1, h2, hper.intervalIntegral_add_eq 0 (-Real.pi)]
    have h3 : -Real.pi + 2 * Real.pi = Real.pi := by ring
    rw [h3]
  exact ⟨hpos, hzero, heven⟩

/-- **Exact Unit-Integral Normalization of `wrappedVM` for ALL `q ≥ 1, κ, φ₀`**:
`∫ θ in (-π)..π, wrappedVM q κ φ₀ (besselI0Const κ) θ = 1` — proving the `q`-fold wrapped
von Mises measure is an exact normalized probability density with normalization `2 π I₀(κ)`
completely independent of `q ≥ 1` and phase offset `φ₀`! -/
theorem wrappedVM_integral_eq_one {q : ℕ} (hq : 1 ≤ q) (κ φ₀ : ℝ) :
    (∫ θ in (-Real.pi)..Real.pi, wrappedVM q κ φ₀ (besselI0Const κ) θ) = 1 := by
  have hI_pos : 0 < besselI0Const κ := (besselI0Const_pos_zero_and_even κ).1
  unfold wrappedVM
  rw [intervalIntegral.integral_div]
  have hf_per : Function.Periodic (fun ψ : ℝ => Real.exp (κ * Real.cos (ψ - φ₀))) (2 * Real.pi) := by
    intro ψ
    dsimp only
    have harg : ψ + 2 * Real.pi - φ₀ = (ψ - φ₀) + 2 * Real.pi := by ring
    rw [harg, Real.cos_add_two_pi]
  have hf_cont : Continuous (fun ψ : ℝ => Real.exp (κ * Real.cos (ψ - φ₀))) := by fun_prop
  have hq_cancel := periodic_integral_comp_mul_nat hf_per hf_cont hq
  rw [hq_cancel]
  have hbase_per : Function.Periodic (fun ψ : ℝ => Real.exp (κ * Real.cos ψ)) (2 * Real.pi) := by
    intro ψ; dsimp only; rw [Real.cos_add_two_pi]
  have htrans :
      (∫ ψ in (-Real.pi)..Real.pi, Real.exp (κ * Real.cos (ψ - φ₀))) =
        ∫ ψ in (-Real.pi)..Real.pi, Real.exp (κ * Real.cos ψ) := by
    rw [intervalIntegral.integral_comp_sub_right (fun u => Real.exp (κ * Real.cos u)) φ₀]
    have h1 : Real.pi - φ₀ = (-Real.pi - φ₀) + 2 * Real.pi := by ring
    rw [h1, hbase_per.intervalIntegral_add_eq (-Real.pi - φ₀) (-Real.pi)]
    have h2 : -Real.pi + 2 * Real.pi = Real.pi := by ring
    rw [h2]
  rw [htrans]
  unfold besselI0Const
  have h2pi : 2 * Real.pi ≠ 0 := by positivity
  have hint_ne : (∫ ψ in (-Real.pi)..Real.pi, Real.exp (κ * Real.cos ψ)) ≠ 0 := by
    intro h0
    have : besselI0Const κ = 0 := by unfold besselI0Const; rw [h0, mul_zero]
    exact hI_pos.ne' this
  field_simp [h2pi, hint_ne]

/-- Exact positivity, lower bound `≥ 1`, `ℤ_2` reflection invariance `q2Sym κ (-x) = q2Sym κ x`,
and exponential average identity of `q2Sym`. -/
theorem q2Sym_pos_ge_one_and_neg (κ x : ℝ) :
    0 < q2Sym κ x ∧
      1 ≤ q2Sym κ x ∧
      q2Sym κ (-x) = q2Sym κ x ∧
      q2Sym κ x = (Real.exp (κ * x) + Real.exp (-(κ * x))) / 2 ∧
      q2Sym 0 x = 1 := by
  unfold q2Sym
  refine ⟨Real.cosh_pos _, Real.one_le_cosh _, ?_, Real.cosh_eq _, by simp⟩
  rw [mul_neg, Real.cosh_neg]

/-- Exact `SU(2)` center (`U ↦ -U`) invariance of the `ℤ_2`-symmetrized density `q2Sym`. -/
theorem q2Sym_su2_center_invariant (κ : ℝ) (U : Matrix (Fin 2) (Fin 2) ℂ) :
    q2Sym κ (Matrix.trace ((-1 : ℂ) • U)).re = q2Sym κ (Matrix.trace U).re ∧
      q2Sym κ (Matrix.trace (centerMat 2 (-1) * U)).re = q2Sym κ (Matrix.trace U).re := by
  have h1 : (Matrix.trace ((-1 : ℂ) • U)).re = -(Matrix.trace U).re := by
    rw [Matrix.trace_smul, smul_eq_mul, neg_one_mul, Complex.neg_re]
  have h2 : centerMat 2 (-1) * U = (-1 : ℂ) • U := by
    unfold centerMat; rw [Matrix.smul_mul, Matrix.one_mul]
  rw [h2, h1]
  exact ⟨(q2Sym_pos_ge_one_and_neg κ _).2.2.1, (q2Sym_pos_ge_one_and_neg κ _).2.2.1⟩

/-- **Exact `ℤ_N`-Symmetrized Root-of-Unity Mixture Positivity & Invariance (`∀ N ≥ 1`)**:
for EVERY `N ≥ 1`, `κ : ℝ`, `z : ℂ`:
`0 < qNSym N κ z`, `qNSym N κ (zetaN N * z) = qNSym N κ z`, and
`∀ m : ℕ, qNSym N κ ((zetaN N) ^ m * z) = qNSym N κ z`! -/
theorem qNSym_pos_and_zetaN_invariant {N : ℕ} (hN : 1 ≤ N) (κ : ℝ) (z : ℂ) :
    0 < qNSym N κ z ∧
      qNSym N κ (zetaN N * z) = qNSym N κ z ∧
      ∀ m : ℕ, qNSym N κ ((zetaN N) ^ m * z) = qNSym N κ z := by
  have hNpos : 0 < N := by omega
  have hNR : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hNpos
  have hpos : 0 < qNSym N κ z := by
    unfold qNSym
    haveI : Nonempty (Fin N) := ⟨⟨0, hNpos⟩⟩
    exact mul_pos (div_pos one_pos hNR)
      (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty)
  have hstep : ∀ w : ℂ, qNSym N κ (zetaN N * w) = qNSym N κ w := by
    intro w
    unfold qNSym
    congr 1
    let σ : Fin N ≃ Fin N :=
      { toFun := fun k => ⟨(k.val + 1) % N, Nat.mod_lt _ hNpos⟩
        invFun := fun k => ⟨(k.val + N - 1) % N, Nat.mod_lt _ hNpos⟩
        left_inv := fun k => by
          ext; dsimp only
          have hk : k.val < N := k.isLt
          by_cases hlast : k.val + 1 = N
          · rw [hlast, Nat.mod_self, zero_add, Nat.mod_eq_of_lt (by omega)]; omega
          · rw [Nat.mod_eq_of_lt (by omega : k.val + 1 < N),
              show k.val + 1 + N - 1 = k.val + N by omega, Nat.add_mod_right,
              Nat.mod_eq_of_lt hk]
        right_inv := fun k => by
          ext; dsimp only
          have hk : k.val < N := k.isLt
          by_cases h0 : k.val = 0
          · rw [h0, zero_add, Nat.mod_eq_of_lt (by omega : N - 1 < N),
              show N - 1 + 1 = N by omega, Nat.mod_self]
          · rw [show k.val + N - 1 = (k.val - 1) + N by omega, Nat.add_mod_right,
              Nat.mod_eq_of_lt (by omega : k.val - 1 < N),
              show k.val - 1 + 1 = k.val by omega, Nat.mod_eq_of_lt hk] }
    have hpt : ∀ k : Fin N,
        Real.exp (κ * ((zetaN N) ^ k.val * (zetaN N * w)).re) =
          Real.exp (κ * ((zetaN N) ^ (σ k).val * w).re) := by
      intro k
      have hpow : (zetaN N) ^ k.val * (zetaN N * w) = (zetaN N) ^ (σ k).val * w := by
        rw [← mul_assoc, ← pow_succ]
        congr 1
        dsimp [σ]
        have hk : k.val < N := k.isLt
        by_cases hlast : k.val + 1 = N
        · rw [hlast, Nat.mod_self, zetaN_pow_N hN, pow_zero]
        · rw [Nat.mod_eq_of_lt (by omega : k.val + 1 < N)]
      rw [hpow]
    simp_rw [hpt]
    exact Equiv.sum_comp σ (fun k : Fin N => Real.exp (κ * ((zetaN N) ^ k.val * w).re))
  have hpow_nat : ∀ m : ℕ, qNSym N κ ((zetaN N) ^ m * z) = qNSym N κ z := by
    intro m
    induction m with
    | zero => simp
    | succ k ih =>
        rw [pow_succ', mul_assoc, hstep, ih]
  exact ⟨hpos, hstep z, hpow_nat⟩

/-- **Exact `ℤ_3`-Symmetrized 3-Root-of-Unity Mixture Invariance (`N01c`)**:
`q3Sym κ z` is strictly positive, equals the exact 3-root average
`(exp(κ Re z) + exp(κ Re(ζ_3 z)) + exp(κ Re(ζ_3² z))) / 3`, and is 100% invariant under
`z ↦ ζ_3 * z` and `z ↦ ζ_3 ^ r * z` for ALL `r : ℤ`! -/
theorem q3Sym_pos_and_z3_invariant (κ : ℝ) (z : ℂ) :
    0 < q3Sym κ z ∧
      q3Sym κ (zetaN 3 * z) = q3Sym κ z ∧
      (∀ r : ℤ, q3Sym κ ((zetaN 3) ^ r * z) = q3Sym κ z) ∧
      q3Sym κ z = (Real.exp (κ * z.re) + Real.exp (κ * (zetaN 3 * z).re) +
        Real.exp (κ * ((zetaN 3) ^ 2 * z).re)) / 3 := by
  have hbase := qNSym_pos_and_zetaN_invariant (N := 3) (by omega) κ z
  have hzpow : ∀ r : ℤ, q3Sym κ ((zetaN 3) ^ r * z) = q3Sym κ z := by
    intro r
    have hrem_nn : 0 ≤ r % (3 : ℤ) := Int.emod_nonneg r (by norm_num)
    let m : ℕ := (r % (3 : ℤ)).toNat
    have hm : (m : ℤ) = r % (3 : ℤ) := Int.toNat_of_nonneg hrem_nn
    have hpow_eq : (zetaN 3) ^ r = (zetaN 3) ^ m := by
      have hdiv := Int.mul_ediv_add_emod r 3
      have h3 : (zetaN 3) ^ (3 : ℤ) = 1 := by
        simpa [zpow_natCast] using zetaN_pow_N (N := 3) (by omega)
      calc
        (zetaN 3) ^ r = (zetaN 3) ^ ((3 : ℤ) * (r / 3) + (m : ℤ)) := by rw [hm, hdiv]
        _ = ((zetaN 3) ^ (3 : ℤ)) ^ (r / 3) * (zetaN 3) ^ (m : ℤ) := by
            rw [zpow_add₀ (WolframGauge.ChiralSymmetryAndReggeDynamics.isUnitMod_ne_zero (zetaN_isUnitMod 3)),
              _root_.zpow_mul]
        _ = (zetaN 3) ^ m := by rw [h3, _root_.one_zpow, one_mul, zpow_natCast]
    rw [hpow_eq]
    exact hbase.2.2 m
  have hexp : q3Sym κ z = (Real.exp (κ * z.re) + Real.exp (κ * (zetaN 3 * z).re) +
      Real.exp (κ * ((zetaN 3) ^ 2 * z).re)) / 3 := by
    unfold q3Sym qNSym
    rw [Fin.sum_univ_three]
    simp only [Fin.val_zero, pow_zero, one_mul, Fin.val_one, pow_one, Fin.val_two]
    push_cast
    ring
  exact ⟨hbase.1, hbase.2.1, hzpow, hexp⟩

/-- Exact `SU(3)` center (`U ↦ ζ_3 • U`) invariance of `q3Sym`. -/
theorem q3Sym_su3_center_invariant (κ : ℝ) (U : Matrix (Fin 3) (Fin 3) ℂ) :
    q3Sym κ (Matrix.trace ((zetaN 3) • U)) = q3Sym κ (Matrix.trace U) ∧
      q3Sym κ (Matrix.trace (centerMat 3 (zetaN 3) * U)) = q3Sym κ (Matrix.trace U) := by
  have h1 : Matrix.trace ((zetaN 3) • U) = zetaN 3 * Matrix.trace U := by
    rw [Matrix.trace_smul, smul_eq_mul]
  have h2 : centerMat 3 (zetaN 3) * U = (zetaN 3) • U := by
    unfold centerMat; rw [Matrix.smul_mul, Matrix.one_mul]
  rw [h2, h1]
  exact ⟨(q3Sym_pos_and_z3_invariant κ _).2.1, (q3Sym_pos_and_z3_invariant κ _).2.1⟩

/-- Exact bridge between `qNSym 2` on real numbers and `q2Sym` (`cosh`):
for ALL `κ, x : ℝ`, `qNSym 2 κ (x : ℂ) = q2Sym κ x`! -/
theorem q2Sym_eq_qNSym_two_real (κ x : ℝ) :
    qNSym 2 κ (x : ℂ) = q2Sym κ x := by
  unfold qNSym q2Sym
  rw [Fin.sum_univ_two, Real.cosh_eq]
  simp only [Fin.val_zero, pow_zero, one_mul, Fin.val_one, pow_one, Complex.ofReal_re]
  have hz2 : zetaN 2 = -1 := by
    unfold zetaN
    have harg : (2 * Real.pi / ((2 : ℕ) : ℝ) : ℝ) = Real.pi := by push_cast; ring
    rw [harg, Complex.exp_pi_mul_I]
  rw [hz2, neg_one_mul, Complex.neg_re, Complex.ofReal_re, mul_neg]
  push_cast
  ring

/-- **Exact Combined Tong `ℤ_6` Joint Auxiliary Proposal Invariance (`N01c`)**:
for ALL `I₀ > 0`, `tongJointProposal` is strictly positive and 100% invariant under the Tong `ℤ_6`
center generator `(θ, U₂, U₃) ↦ (θ + 2π / 6, (-1) • U₂, ζ_3 • U₃)` and EVERY integer power `k : ℤ`! -/
theorem tongJointProposal_pos_and_z6_invariant
    (κ₁ φ₀ : ℝ) {I₀ : ℝ} (hI : 0 < I₀) (κ₂ κ₃ θ : ℝ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    0 < tongJointProposal κ₁ φ₀ I₀ κ₂ κ₃ θ U₂ U₃ ∧
      tongJointProposal κ₁ φ₀ I₀ κ₂ κ₃ (θ + 2 * Real.pi / 6) ((-1 : ℂ) • U₂) ((zetaN 3) • U₃) =
        tongJointProposal κ₁ φ₀ I₀ κ₂ κ₃ θ U₂ U₃ ∧
      ∀ k : ℤ,
        tongJointProposal κ₁ φ₀ I₀ κ₂ κ₃ (θ + 2 * Real.pi * (k : ℝ) / 6)
            (((-1 : ℂ) ^ k) • U₂) (((zetaN 3) ^ k) • U₃) =
          tongJointProposal κ₁ φ₀ I₀ κ₂ κ₃ θ U₂ U₃ := by
  have hpos : 0 < tongJointProposal κ₁ φ₀ I₀ κ₂ κ₃ θ U₂ U₃ := by
    unfold tongJointProposal
    exact mul_pos (mul_pos (wrappedVM_pos 6 κ₁ φ₀ hI θ) (q2Sym_pos_ge_one_and_neg κ₂ _).1)
      (q3Sym_pos_and_z3_invariant κ₃ _).1
  have hgen : tongJointProposal κ₁ φ₀ I₀ κ₂ κ₃ (θ + 2 * Real.pi / 6)
      ((-1 : ℂ) • U₂) ((zetaN 3) • U₃) = tongJointProposal κ₁ φ₀ I₀ κ₂ κ₃ θ U₂ U₃ := by
    unfold tongJointProposal
    have hw := (wrappedVM_tong_z6_invariant κ₁ φ₀ I₀ θ 1).1
    have harg : θ + 2 * Real.pi * ((1 : ℤ) : ℝ) / 6 = θ + 2 * Real.pi / 6 := by push_cast; ring
    rw [harg] at hw
    rw [hw, (q2Sym_su2_center_invariant κ₂ U₂).1, (q3Sym_su3_center_invariant κ₃ U₃).1]
  refine ⟨hpos, hgen, fun k => ?_⟩
  unfold tongJointProposal
  rw [(wrappedVM_tong_z6_invariant κ₁ φ₀ I₀ θ k).1]
  have h2 : q2Sym κ₂ (Matrix.trace (((-1 : ℂ) ^ k) • U₂)).re = q2Sym κ₂ (Matrix.trace U₂).re := by
    rw [Matrix.trace_smul, smul_eq_mul]
    rcases Int.even_or_odd k with ⟨m, rfl⟩ | ⟨m, rfl⟩
    · have h1 : (-1 : ℂ) ^ (m + m) = 1 := by
        rw [show m + m = 2 * m by ring, _root_.zpow_mul]
        norm_num
      rw [h1, one_mul]
    · have h1 : (-1 : ℂ) ^ (2 * m + 1) = -1 := by
        rw [zpow_add₀ (by norm_num : (-1 : ℂ) ≠ 0), _root_.zpow_mul, zpow_one]
        norm_num
      rw [h1, neg_one_mul, Complex.neg_re]
      exact (q2Sym_pos_ge_one_and_neg κ₂ _).2.2.1
  have h3 : q3Sym κ₃ (Matrix.trace (((zetaN 3) ^ k) • U₃)) = q3Sym κ₃ (Matrix.trace U₃) := by
    rw [Matrix.trace_smul, smul_eq_mul]
    exact (q3Sym_pos_and_z3_invariant κ₃ _).2.2.1 k
  rw [h2, h3]

end WrappedVonMisesAndCenterSymmetrization

/-! ### 4B. Exact Non-Perturbative `b = 1 → 2` `sin²θ_W` Blocking Monotonicity (`N01c`) -/

section NonPerturbativeSin2Blocking

/-- Exact algebraic difference identity for `sin²θ_W` across two blocking scales `b = 1` and `b = 2`:
`sin²θ_W(2) - sin²θ_W(1) = (invG22_2 * invGY2_1 - invG22_1 * invGY2_2) / ((invGY2_1 + invG22_1) * (invGY2_2 + invG22_2))`. -/
theorem sin2ThetaW_blocking_diff_exact {invGY2_1 invG22_1 invGY2_2 invG22_2 : ℝ}
    (h1 : invGY2_1 + invG22_1 ≠ 0) (h2 : invGY2_2 + invG22_2 ≠ 0) :
    sin2ThetaWFromInv invGY2_2 invG22_2 - sin2ThetaWFromInv invGY2_1 invG22_1 =
      (invG22_2 * invGY2_1 - invG22_1 * invGY2_2) /
        ((invGY2_1 + invG22_1) * (invGY2_2 + invG22_2)) := by
  unfold sin2ThetaWFromInv
  rw [div_sub_div _ _ h2 h1, div_eq_div_iff (mul_ne_zero h2 h1) (mul_ne_zero h1 h2)]
  ring

/-- **Exact Non-Perturbative `b = 1 → 2` `sin²θ_W` Blocking Monotonicity Equivalence (`N01c`)**:
for ALL positive couplings `invGY2_1, invG22_1, invGY2_2, invG22_2 > 0`:
1. `sin²θ_W(b=2) < sin²θ_W(b=1) ↔ invG22_2 / invGY2_2 < invG22_1 / invGY2_1`;
2. `sin²θ_W(b=2) < sin²θ_W(b=1) ↔ invG22_2 / invG22_1 < invGY2_2 / invGY2_1`
   (so `sin²θ_W` strictly decreases under blocking **iff** `SU(2)` lowers `β_2(b=2)/β_2(b=1)`
   strictly faster than `U(1)` `β_Y(b=2)/β_Y(b=1)`)! -/
theorem sin2ThetaW_blocking_lt_iff {invGY2_1 invG22_1 invGY2_2 invG22_2 : ℝ}
    (hY1 : 0 < invGY2_1) (h21 : 0 < invG22_1) (hY2 : 0 < invGY2_2) (h22 : 0 < invG22_2) :
    (sin2ThetaWFromInv invGY2_2 invG22_2 < sin2ThetaWFromInv invGY2_1 invG22_1 ↔
        invG22_2 / invGY2_2 < invG22_1 / invGY2_1) ∧
      (sin2ThetaWFromInv invGY2_2 invG22_2 < sin2ThetaWFromInv invGY2_1 invG22_1 ↔
        invG22_2 / invG22_1 < invGY2_2 / invGY2_1) := by
  have hs1 : 0 < invGY2_1 + invG22_1 := add_pos hY1 h21
  have hs2 : 0 < invGY2_2 + invG22_2 := add_pos hY2 h22
  have hprod : 0 < (invGY2_1 + invG22_1) * (invGY2_2 + invG22_2) := mul_pos hs1 hs2
  have hcore :
      sin2ThetaWFromInv invGY2_2 invG22_2 < sin2ThetaWFromInv invGY2_1 invG22_1 ↔
        invG22_2 * invGY2_1 < invG22_1 * invGY2_2 := by
    rw [← sub_neg, sin2ThetaW_blocking_diff_exact hs1.ne' hs2.ne', div_neg_iff]
    constructor
    · rintro (⟨_, hbad⟩ | ⟨hneg, _⟩) <;> linarith
    · intro hlt; exact Or.inr ⟨by linarith, hprod⟩
  constructor
  · rw [hcore, div_lt_div_iff₀ hY2 hY1]
  · rw [hcore, div_lt_div_iff₀ h21 hY1]
    constructor <;> intro h <;> linarith

/-- Exact equality, reverse-inequality, and complementary `cos²θ_W` increase counterparts of
`sin2ThetaW_blocking_lt_iff`. -/
theorem sin2ThetaW_blocking_eq_and_gt_iff {invGY2_1 invG22_1 invGY2_2 invG22_2 : ℝ}
    (hY1 : 0 < invGY2_1) (h21 : 0 < invG22_1) (hY2 : 0 < invGY2_2) (h22 : 0 < invG22_2) :
    (sin2ThetaWFromInv invGY2_2 invG22_2 = sin2ThetaWFromInv invGY2_1 invG22_1 ↔
        invG22_2 / invGY2_2 = invG22_1 / invGY2_1) ∧
      (sin2ThetaWFromInv invGY2_1 invG22_1 < sin2ThetaWFromInv invGY2_2 invG22_2 ↔
        invG22_1 / invGY2_1 < invG22_2 / invGY2_2) ∧
      (cos2ThetaWFromInv invGY2_1 invG22_1 < cos2ThetaWFromInv invGY2_2 invG22_2 ↔
        invG22_2 / invGY2_2 < invG22_1 / invGY2_1) := by
  have hs1 : 0 < invGY2_1 + invG22_1 := add_pos hY1 h21
  have hs2 : 0 < invGY2_2 + invG22_2 := add_pos hY2 h22
  have hprod : 0 < (invGY2_1 + invG22_1) * (invGY2_2 + invG22_2) := mul_pos hs1 hs2
  have hcos1 : sin2ThetaWFromInv invGY2_1 invG22_1 + cos2ThetaWFromInv invGY2_1 invG22_1 = 1 := by
    unfold sin2ThetaWFromInv cos2ThetaWFromInv
    rw [← add_div, add_comm, div_self hs1.ne']
  have hcos2 : sin2ThetaWFromInv invGY2_2 invG22_2 + cos2ThetaWFromInv invGY2_2 invG22_2 = 1 := by
    unfold sin2ThetaWFromInv cos2ThetaWFromInv
    rw [← add_div, add_comm, div_self hs2.ne']
  refine ⟨?_, (sin2ThetaW_blocking_lt_iff hY2 h22 hY1 h21).1, ?_⟩
  · rw [← sub_eq_zero, sin2ThetaW_blocking_diff_exact hs1.ne' hs2.ne', div_eq_zero_iff,
      div_eq_div_iff hY2.ne' hY1.ne']
    constructor
    · intro h; linarith [h.resolve_right hprod.ne']
    · intro h; exact Or.inl (by linarith)
  · rw [← (sin2ThetaW_blocking_lt_iff hY1 h21 hY2 h22).1]
    constructor <;> intro h <;> linarith

/-- **Exact UV GUT-Boundary `sin²θ_W(b=2) < 3 / 8` Drop Theorem (`N01c`)**:
starting from the exact UV GUT boundary `sin²θ_W(b=1) = 3 / 8`, blocking to `b = 2` drops
`sin²θ_W(b=2)` STRICTLY BELOW `3 / 8` IF AND ONLY IF `invG22_2 / invG22_1 < invGY2_2 / invGY2_1`
(equivalently `invG22_2 / invGY2_2 < 3 / 5`)! -/
theorem sin2ThetaW_blocking_drops_below_gut {invGY2_1 invG22_1 invGY2_2 invG22_2 : ℝ}
    (hY1 : 0 < invGY2_1) (h21 : 0 < invG22_1) (hY2 : 0 < invGY2_2) (h22 : 0 < invG22_2)
    (hgut : sin2ThetaWFromInv invGY2_1 invG22_1 = 3 / 8) :
    (sin2ThetaWFromInv invGY2_2 invG22_2 < 3 / 8 ↔
        invG22_2 / invG22_1 < invGY2_2 / invGY2_1) ∧
      (sin2ThetaWFromInv invGY2_2 invG22_2 < 3 / 8 ↔
        invG22_2 / invGY2_2 < 3 / 5) := by
  have hs1 : 0 < invGY2_1 + invG22_1 := add_pos hY1 h21
  have hratio1 : invG22_1 / invGY2_1 = 3 / 5 := by
    unfold sin2ThetaWFromInv at hgut
    have hmul : invG22_1 * 8 = 3 * (invGY2_1 + invG22_1) := by
      have := (div_eq_iff hs1.ne').mp hgut
      linarith
    rw [div_eq_iff hY1.ne']
    linarith
  have h1 := (sin2ThetaW_blocking_lt_iff hY1 h21 hY2 h22).2
  have h2 := (sin2ThetaW_blocking_lt_iff hY1 h21 hY2 h22).1
  rw [hgut] at h1 h2
  rw [hratio1] at h2
  exact ⟨h1, h2⟩

/-- **Exact Multiplicative Retention-Factor Formula Starting from `sin²θ_W(b=1) = 3 / 8`**:
for ANY baseline `I > 0` and blocking retention factors `r_Y = β_Y(b=2)/β_Y(b=1) > 0`,
`r_2 = β_2(b=2)/β_2(b=1) > 0`:
- `sin²θ_W(b=2) = (3 * r_2) / (5 * r_Y + 3 * r_2)`;
- `3 / 8 - sin²θ_W(b=2) = (15 * (r_Y - r_2)) / (8 * (5 * r_Y + 3 * r_2))`;
- `sin²θ_W(b=2) < 3 / 8 ↔ r_2 < r_Y`! -/
theorem sin2ThetaW_blocking_retention_factor_formula {I r_Y r_2 : ℝ}
    (hI : 0 < I) (hrY : 0 < r_Y) (hr2 : 0 < r_2) :
    sin2ThetaWFromInv (r_Y * ((5 / 3 : ℝ) * I)) (r_2 * I) = (3 * r_2) / (5 * r_Y + 3 * r_2) ∧
      3 / 8 - sin2ThetaWFromInv (r_Y * ((5 / 3 : ℝ) * I)) (r_2 * I) =
        (15 * (r_Y - r_2)) / (8 * (5 * r_Y + 3 * r_2)) ∧
      (sin2ThetaWFromInv (r_Y * ((5 / 3 : ℝ) * I)) (r_2 * I) < 3 / 8 ↔ r_2 < r_Y) := by
  have hden : 0 < 5 * r_Y + 3 * r_2 := by positivity
  have hform : sin2ThetaWFromInv (r_Y * ((5 / 3 : ℝ) * I)) (r_2 * I) =
      (3 * r_2) / (5 * r_Y + 3 * r_2) := by
    unfold sin2ThetaWFromInv
    have hs : r_Y * ((5 / 3 : ℝ) * I) + r_2 * I ≠ 0 := by positivity
    rw [div_eq_div_iff hs hden.ne']
    ring
  have hdrop : 3 / 8 - sin2ThetaWFromInv (r_Y * ((5 / 3 : ℝ) * I)) (r_2 * I) =
      (15 * (r_Y - r_2)) / (8 * (5 * r_Y + 3 * r_2)) := by
    rw [hform]
    field_simp [hden.ne']
    ring
  refine ⟨hform, hdrop, ?_⟩
  rw [← sub_pos, hdrop, div_pos_iff]
  constructor
  · rintro (⟨hp, _⟩ | ⟨_, hbad⟩) <;> linarith
  · intro hlt; exact Or.inl ⟨by linarith, by positivity⟩

/-- **Asymptotic-Freedom vs. IR-Freedom Direct Drop Corollary**:
whenever `SU(2)` asymptotically-free blocking lowers `invG22_2 < invG22_1` while `U(1)` IR-free
blocking raises or preserves `invGY2_1 ≤ invGY2_2`, `sin²θ_W(b=2) < sin²θ_W(b=1)` STRICTLY! -/
theorem sin2ThetaW_blocking_af_vs_irfree_drop {invGY2_1 invG22_1 invGY2_2 invG22_2 : ℝ}
    (hY1 : 0 < invGY2_1) (h21 : 0 < invG22_1) (hY2 : 0 < invGY2_2) (h22 : 0 < invG22_2)
    (hAF : invG22_2 < invG22_1) (hIR : invGY2_1 ≤ invGY2_2) :
    sin2ThetaWFromInv invGY2_2 invG22_2 < sin2ThetaWFromInv invGY2_1 invG22_1 := by
  rw [(sin2ThetaW_blocking_lt_iff hY1 h21 hY2 h22).2]
  have hlt1 : invG22_2 / invG22_1 < 1 := (div_lt_one h21).mpr hAF
  have hge1 : 1 ≤ invGY2_2 / invGY2_1 := (one_le_div hY1).mpr hIR
  linarith

/-- **Multi-Step `b = 2^n` Blocking Chain Strict Monotonicity**:
if the coupling ratio `n ↦ invG22 n / invGY2 n` is strictly decreasing across blocking steps
`n : ℕ`, then `n ↦ sin2ThetaWFromInv (invGY2 n) (invG22 n)` is strictly decreasing at EVERY step! -/
theorem sin2ThetaW_multistep_blocking_strictAnti {invGY2 invG22 : ℕ → ℝ}
    (hY : ∀ n, 0 < invGY2 n) (h2 : ∀ n, 0 < invG22 n)
    (hratio : StrictAnti (fun n => invG22 n / invGY2 n)) :
    StrictAnti (fun n => sin2ThetaWFromInv (invGY2 n) (invG22 n)) := by
  intro m n hmn
  exact (sin2ThetaW_blocking_lt_iff (hY m) (h2 m) (hY n) (h2 n)).1.mpr (hratio hmn)

/-- Exact unit-interval preservation and single-coordinate strict monotonicity of
`sin2ThetaWFromInv`. -/
theorem sin2ThetaW_blocking_unit_interval_and_coord_mono
    {invGY2 invG22 invGY2' invG22' : ℝ}
    (hY : 0 < invGY2) (h2 : 0 < invG22) (hY' : 0 < invGY2') (h2' : 0 < invG22') :
    0 < sin2ThetaWFromInv invGY2 invG22 ∧
      sin2ThetaWFromInv invGY2 invG22 < 1 ∧
      (invG22 < invG22' →
        sin2ThetaWFromInv invGY2 invG22 < sin2ThetaWFromInv invGY2 invG22') ∧
      (invGY2 < invGY2' →
        sin2ThetaWFromInv invGY2' invG22 < sin2ThetaWFromInv invGY2 invG22) := by
  have hs : 0 < invGY2 + invG22 := add_pos hY h2
  refine ⟨div_pos h2 hs, (div_lt_one hs).mpr (by linarith), fun hlt => ?_, fun hlt => ?_⟩
  · exact (sin2ThetaW_blocking_lt_iff hY h2' hY h2).1.mpr (div_lt_div_of_pos_right hlt hY)
  · exact (sin2ThetaW_blocking_lt_iff hY h2 hY' h2).1.mpr (div_lt_div_of_pos_left h2 hY hlt)

end NonPerturbativeSin2Blocking

/-! ### 4C. Unified Track 2 (`norm-003`) Master Synthesis Theorem -/

section Norm003MasterSynthesis

/-- **Unified Track 2 (`norm-003`) Master Synthesis Theorem**:
unifies all four machine-verified pillars of `ConformalWindowAndExtensiveConstraints`:
1. **Pillar 1 (`N08a`)**: Exact `S³` Haar-measure weighted `SU(2)` Schwinger–Dyson recovery
   `su2BetaSD (weylWeight ...) β = β` (4D Weyl-invariant!), exact quaternion staple identity
   `‖vec(q * v†)‖² = ‖v‖² - (q · v)²` for `‖q‖² = 1`, gravitational anti-screening upward shift
   `-B0 / B1 < gravBZRootPos fg B0 B1` inside the conformal window, and gravitational screening
   asymptotic-freedom no-go;
2. **Pillar 2 (`N08b`)**: Exact observer-resolution fixed-point equivalence
   `rgBlockStep β b x = x ↔ β x = 0` (`b > 1`), uniqueness of `N_f = 8` (`n_eo = 2`) inside
   `SU(2)`'s 2-loop staggered conformal window `(272/49, 11)`, exact `SU(2)` `N_f = 8` fixed point
   `g_*² = (8/5) π²`, `α_* = (2/5) π`, and `b = 2` blocking contraction;
3. **Pillar 3 (`N09`)**: Exact fixed-$Q$ `O(1/V)` thermodynamic decoupling
   `fixedQShift O2 chit V Q → 0`, exact Gaussian sector normalization `∫ Z_Q = 1` and average shift
   cancellation `∫ fixedQShift * Z_Q = 0`, contrasted with coupled extensive Maxwell pinning
   `deriv s* x = μ_c`, decoupled Regge zero coupling shift, and smooth `C²` strictly increasing
   conjugate coupling;
4. **Pillar 4 (`N01c`)**: Exact Tong `ℤ_6`-invariant `q = 6` wrapped von Mises density
   normalization `= 1`, `q = 6` periodic Jacobian cancellation `∫ f(6 θ) = ∫ f(ψ)`, combined Tong
   `ℤ_6` joint proposal invariance, and exact non-perturbative `b = 1 → 2` `sin²θ_W` drop below
   `3 / 8` iff `invG22_2 / invG22_1 < invGY2_2 / invGY2_1`! -/
theorem norm003_track2_master_synthesis
    (h_r h_s h_m h_n c_weyl β_su2 : ℝ)
    {q v : SU2Quat} (hq : quatNormSq q = 1)
    {fg B0 B1 : ℝ} (hfg : 0 < fg) (hB0 : 0 < B0) (hB1 : B1 < 0)
    (β_fn : ℝ → ℝ) {b_rg : ℝ} (hb_rg : 1 < b_rg) (x_rg : ℝ) (n_eo : ℕ)
    (O2 Q_top : ℝ) {chit V_top : ℝ} (hχ : 0 < chit) (hV : 0 < V_top)
    {a₁ x₁ a₂ x₂ x_p : ℝ} (hx12 : x₁ < x₂) (hp1 : x₁ < x_p) (hp2 : x_p < x₂)
    {Z_gauge Z_geom : ℝ → ℝ} {Z_gauge' β_g lam_g : ℝ}
    (hZ : HasDerivAt Z_gauge Z_gauge' β_g) (hg_pos : 0 < Z_gauge β_g) (hk_pos : 0 < Z_geom lam_g)
    (κ₁ φ₀ κ₂ κ₃ θ : ℝ) {I₀ : ℝ} (hI₀ : 0 < I₀)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ)
    {invGY2_1 invG22_1 invGY2_2 invG22_2 : ℝ}
    (hY1 : 0 < invGY2_1) (h21 : 0 < invG22_1) (hY2 : 0 < invGY2_2) (h22 : 0 < invG22_2)
    (hgut : sin2ThetaWFromInv invGY2_1 invG22_1 = 3 / 8) :
    -- Pillar 1 (N08a)
    (su2BetaSD (weylWeight (h_r + c_weyl) (h_s + c_weyl) (h_m + c_weyl) (h_n + c_weyl)) β_su2 = β_su2 ∧
      quatVecNormSq (quatMul q (quatConj v)) = quatNormSq v - (quatDot q v) ^ 2 ∧
      -B0 / B1 < gravBZRootPos fg B0 B1 ∧
      betaGravBZ fg B0 B1 (gravBZRootPos fg B0 B1) = 0) ∧
    -- Pillar 2 (N08b)
    ((rgBlockStep β_fn b_rg x_rg = x_rg ↔ β_fn x_rg = 0) ∧
      (nfBZ 2 < staggeredNf n_eo ∧ staggeredNf n_eo < nfAF 2 ↔ n_eo = 2) ∧
      gStarSqFund 2 8 = (8 / 5 : ℝ) * Real.pi ^ 2 ∧
      alphaStarFund 2 8 = (2 / 5 : ℝ) * Real.pi) ∧
    -- Pillar 3 (N09)
    (Filter.Tendsto (fun V : ℝ => fixedQShift O2 chit V Q_top) Filter.atTop (nhds 0) ∧
      (∫ Q : ℝ, topoSectorWeight chit V_top Q) = 1 ∧
      (∫ Q : ℝ, fixedQShift O2 chit V_top Q * topoSectorWeight chit V_top Q) = 0 ∧
      deriv (legendreFenchel (twoPhaseFreeEnergy a₁ x₁ a₂ x₂)) x_p =
        twoPhaseBetaC a₁ x₁ a₂ x₂ ∧
      deriv (fun b => factorizedLogZ Z_gauge Z_geom b lam_g) β_g =
        deriv (fun b => Real.log (Z_gauge b)) β_g) ∧
    -- Pillar 4 (N01c)
    ((∫ θ' in (-Real.pi)..Real.pi, wrappedVM 6 κ₁ φ₀ (besselI0Const κ₁) θ') = 1 ∧
      tongJointProposal κ₁ φ₀ I₀ κ₂ κ₃ (θ + 2 * Real.pi / 6) ((-1 : ℂ) • U₂) ((zetaN 3) • U₃) =
        tongJointProposal κ₁ φ₀ I₀ κ₂ κ₃ θ U₂ U₃ ∧
      (sin2ThetaWFromInv invGY2_2 invG22_2 < 3 / 8 ↔
        invG22_2 / invG22_1 < invGY2_2 / invGY2_1)) := by
  exact ⟨⟨(su2SD_weylWeight_exact_recovery h_r h_s h_m h_n c_weyl β_su2).2,
          (quat_vecNormSq_mul_conj_exact q v).2 hq,
          ((betaGravBZ_antiscreening_shifts_bz_upward hB1).1 hB0 fg hfg).2,
          (betaGravBZ_antiscreening_unique_pos_fp hfg hB1).2.1⟩,
         ⟨rgBlockStep_fixed_point_iff β_fn hb_rg x_rg,
          (su2_nf8_unique_staggered_in_conformal_window n_eo).2,
          su2_nf8_bz_fixed_point_exact.1,
          su2_nf8_bz_fixed_point_exact.2.1⟩,
         ⟨fixedQShift_tendsto_zero O2 hχ Q_top,
          topoSectorWeight_integral_eq_one hχ hV,
          fixedQShift_gaussian_avg_eq_zero O2 hχ hV,
          (legendreFenchel_twoPhase_hasDerivAt_betaC hx12 hp1 hp2).2,
          (decoupled_constraint_zero_coupling_shift hZ hg_pos hk_pos).2⟩,
         ⟨wrappedVM_integral_eq_one (q := 6) (by omega) κ₁ φ₀,
          (tongJointProposal_pos_and_z6_invariant κ₁ φ₀ hI₀ κ₂ κ₃ θ U₂ U₃).2.1,
          (sin2ThetaW_blocking_drops_below_gut hY1 h21 hY2 h22 hgut).1⟩⟩

end Norm003MasterSynthesis

end Pillar4WrappedVonMisesAndSin2Blocking

end
end ConformalWindowAndExtensiveConstraints
end WolframGauge
