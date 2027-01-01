import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Complex.Circle
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Data.Complex.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Order.Filter.AtTopBot.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import WolframGauge.NormalizationBounds

/-!
# Track 2 (`norm-002`) Formalization: Asymptotic Safety RG Flow & 4D Weyl-Invariant Discrete Hodge-Star Gravity Bounds (`N05`), Ruliad / Observer-Foliation Gauge Invariance & Coarse-Graining Contraction (`N04`), and Weak-Coupling GUT-Ratio Probe Asymptotics (`N01b`)

> **STATUS: PROVED** — All Track 2 (`norm-002`) theorems across Pillars 1–3 below are proved
> with zero `sorry`, zero `sorryAx`, zero `native_decide`, and strictly standard Lean axioms
> (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Pillar 1 (`N05`) — Asymptotic Safety `β_g = a g³ − f_g g` Exact RG Flow, Triviality No-Go,
   & 4D Weyl-Invariant Discrete Hodge-Star Gravity Bounds**:
   - Exact root classification of `betaAS a fg g = a * g ^ 3 - fg * g` for `a > 0`: `g = 0` is
     always a Gaussian fixed point, while a strictly positive interacting fixed point
     `gStar a fg = √(fg / a)` exists and is unique on `(0, ∞)` **iff** `fg > 0` (Harst–Reuter
     `arXiv:1101.6007` & Eichhorn–Versteegen `arXiv:1709.07252`).
   - Exact Standard Model `U(1)_Y` hypercharge specialization (`a_SM = 41 / (96 π²)`):
     `gStar a_SM fg = 4 π √(6 fg / 41)` and `α_Y* = (g_Y*)² / (4 π) = (24 π / 41) fg`.
   - Exact **Triviality / Landau-Pole No-Go** when `fg ≤ 0` (`a > 0`): `betaAS a fg g > 0` for
     all `g > 0`, no positive interacting fixed point exists, and the exact pure-QED (`fg = 0`)
     solution `gSqPureQED a g0 t = g0² / (1 - 2 a g0² t)` solves `d(g²)/dt = 2 a (g²)²` on
     `(-∞, 1 / (2 a g0²))` and blows up to `+∞` at the exact Landau pole `t_L = 1 / (2 a g0²)`.
   - Exact **Closed-Form Asymptotic-Safety Flow** (`a > 0, fg > 0`):
     `gSqAS a fg g0 t = fg / (a + (fg / g0² - a) * exp(2 fg t))` solves the exact ODE
     `d(g²)/dt = 2 (a (g²)² - fg g²)` (equivalently `dg/dt = a g³ - fg g`), with linear stability
     exponents `β'(0) = -fg < 0` (UV-attractive Gaussian FP) and `β'(g*) = 2 fg > 0`
     (UV-repulsive / IR-attractive interacting FP), establishing the **Eichhorn–Versteegen
     Upper-Bound Basin Theorem**: for `0 < g0 < g*`, `0 < gSqAS < fg / a` globally on `ℝ`,
     strictly decreasing in `t`, with `gSqAS → 0` as `t → +∞` (UV asymptotic freedom) and
     `gSqAS → fg / a` as `t → -∞` (IR fixed-point convergence), whereas every supercritical
     coupling `g0 > g*` hits a finite UV blowup time `t_pole > 0`.
   - Exact **4D Weyl-Invariant Discrete Hodge-Star Metric Weight**
     `weylDeltaH h_r h_s h_m h_n = (h_r + h_s) - (h_m + h_n)`, `weylWeight = exp(weylDeltaH)`:
     4D conformal shift invariance, strict positivity, sign-flip & Hodge-dual reciprocal duality,
     isotropic flatness, finite-ensemble **Jensen Metric-Rescaling Separation** (`1 < ∑ p_i exp x_i`
     whenever `∑ p_i x_i = 0` and `x` is non-constant, necessitating mean-normalization
     `w̃_p = w_p / ⟨w_p⟩`), positive boundedness of the Maxwell–Metric action
     `β exp(Δh) (1 - cos θ)` vs. unboundedness below of `-β exp(Δh) cos θ`, and the exact
     **Weighted `U(1)` Schwinger–Dyson Identity** recovering `β` independently of `w > 0`.

2. **Pillar 2 (`N04`) — Ruliad / Observer-Foliation Invariance & Computationally Bounded
   Coarse-Graining Bounds**:
   - Universal closed-loop `U(1)` gauge invariance on arbitrary discrete foliations (`F1_orth`,
     `F2_tilt1`, `F3_tilt2`, `F4_wave`, `F5_antichain`, and arbitrary graphs): exact path
     telescoping `walkPhase (u1GaugeTrans θ χ) C = walkPhase θ C + χ v - χ u` and universal
     closed-loop invariance `walkPhase (u1GaugeTrans θ χ) C = walkPhase θ C`.
   - Exact bijective foliation re-indexing invariance (`σ : α ≃ β`) of total Wilson action,
     partition function, free energy, and all ensemble expectations.
   - Coarse-graining / computationally bounded observer contraction bounds (`APE` / `Swendsen`
     blocking): exact unit-circle variance identity
     `1 - ‖∑ p_i e^{i θ_i}‖² = (1/2) ∑_{i,j} p_i p_j ‖e^{i θ_i} - e^{i θ_j}‖²`, proving
     `‖∑ p_i e^{i θ_i}‖ ≤ 1` with equality iff all active phases agree, and `|∑ p_i cos θ_i| ≤ 1`.
   - Exact **Area-Law vs. Perimeter-Law Observer-Scale Dichotomy** (`b × b` blocking): exact
     Creutz-ratio recovery `creutzRatio (wilsonArea σ) b = σ` vs.
     `creutzRatio (wilsonPerim c) b = 0`, perimeter/normalization cancellation, and strict
     exponential ratio collapse `wilsonArea σ b / wilsonPerim c b → 0` as `b → +∞`.

3. **Pillar 3 (`N01b`) — Weak-Coupling GUT-Ratio Probe Asymptotics & Co-Evolving Ratio Bounds**:
   - GUT-probed couplings `probedGY I_Y b0 = I_Y + (5/3) b0`, `probedG2 I_2 b0 = I_2 + b0`,
     `probedG3 I_3 b0 = I_3 + b0`: exact closed-form deviations
     `probedSin2 - 3/8 = (5 I_2 - 3 I_Y) / (8 (I_Y + I_2 + (8/3) b0))` and
     `probedG32 - 1 = (I_2 - I_3) / (I_3 + b0)`, exact strict sign preservation, strict monotone
     contraction in `b0`, explicit `O(1 / b0)` upper bounds, convex-combination sandwich laws,
     and exact `Filter.Tendsto` convergence `probedSin2 → 3/8` and `probedG32 → 1` as `b0 → +∞`.
   - Unified `norm002_track2_master_synthesis` theorem combining Pillars 1–3.
-/

namespace WolframGauge
namespace FoliationAndAsymptoticSafety

noncomputable section

open WolframGauge.NormalizationBounds (sin2ThetaWFromInv cos2ThetaWFromInv g3OverG2SqFromInv
  invAlphaEMFromInv invGY2 invG22 invG32 inducedSin2ThetaW inducedG3OverG2Sq qlSin2 qlG3OverG2Sq
  induced_quark_lepton_reduction ql_heavy_quark_direction_iff)

/-! ## Pillar 1 (`N05`): Asymptotic Safety `β_g = a g³ − f_g g` Exact RG Flow, Triviality No-Go, & 4D Weyl-Invariant Discrete Hodge-Star Gravity Bounds -/

section Pillar1AsymptoticSafetyAndWeylHodgeStar

/-! ### 1A. Asymptotic Safety Beta Function, Fixed-Point Classification, & SM `U(1)_Y` Specialization -/

section AsymptoticSafetyBetaFunction

/-- Asymptotic-safety gauge beta function `β_g(g) = a g³ - f_g g` (Harst–Reuter `arXiv:1101.6007`,
Eichhorn–Versteegen `arXiv:1709.07252`), with 1-loop screening coefficient `a > 0` and quantum
gravity anti-screening parameter `f_g`. -/
def betaAS (a fg g : ℝ) : ℝ :=
  a * g ^ 3 - fg * g

/-- Interacting UV/IR asymptotic-safety fixed point `g_* = √(f_g / a)`. -/
def gStar (a fg : ℝ) : ℝ :=
  Real.sqrt (fg / a)

/-- Standard Model 1-loop `U(1)_Y` hypercharge beta-function coefficient `a_SM = 41 / (96 π²)`
(matching `β_{g_Y} = (41 / (96 π²)) g_Y³ - f_g g_Y` for `N_gen = 3` and one Higgs doublet). -/
def aHyperchargeSM : ℝ :=
  41 / (96 * Real.pi ^ 2)

/-- Fine-structure constant `α = g² / (4 π)` associated with gauge coupling `g`. -/
def alphaFromG (g : ℝ) : ℝ :=
  g ^ 2 / (4 * Real.pi)

/-- Standard Model `U(1)_Y` asymptotic-safety fixed-point fine-structure constant
`α_Y* = (g_Y*)² / (4 π)`. -/
def alphaStarY (fg : ℝ) : ℝ :=
  alphaFromG (gStar aHyperchargeSM fg)

/-- The Gaussian fixed point `g = 0` is ALWAYS a zero of `betaAS a fg` for all `a, fg : ℝ`. -/
theorem betaAS_zero (a fg : ℝ) :
    betaAS a fg 0 = 0 := by
  unfold betaAS
  ring

/-- Exact `ℤ_2` odd symmetry of the asymptotic-safety beta function: `β_g(-g) = -β_g(g)`. -/
theorem betaAS_neg (a fg g : ℝ) :
    betaAS a fg (-g) = -betaAS a fg g := by
  unfold betaAS
  ring

/-- Exact factorization `betaAS a fg g = g * (a * g² - fg)`. -/
theorem betaAS_factor (a fg g : ℝ) :
    betaAS a fg g = g * (a * g ^ 2 - fg) := by
  unfold betaAS
  ring

/-- Strict positivity of the interacting fixed point `gStar a fg > 0` whenever `a > 0` and `fg > 0`. -/
theorem gStar_pos {a fg : ℝ} (ha : 0 < a) (hfg : 0 < fg) :
    0 < gStar a fg :=
  Real.sqrt_pos.mpr (div_pos hfg ha)

/-- Exact squaring identity `(gStar a fg)² = fg / a` for all `a > 0` and `fg ≥ 0`. -/
theorem gStar_sq {a fg : ℝ} (ha : 0 < a) (hfg : 0 ≤ fg) :
    (gStar a fg) ^ 2 = fg / a :=
  Real.sq_sqrt (div_nonneg hfg ha.le)

/-- `gStar a fg` is an exact zero of `betaAS a fg` whenever `a > 0` and `fg ≥ 0`. -/
theorem betaAS_gStar_eq_zero {a fg : ℝ} (ha : 0 < a) (hfg : 0 ≤ fg) :
    betaAS a fg (gStar a fg) = 0 := by
  rw [betaAS_factor, gStar_sq ha hfg, mul_div_cancel₀ _ ha.ne', sub_self, mul_zero]

/-- **Exact Positive-Root Characterization (`betaAS a fg g = 0`)**:
for `a > 0` and `g > 0`, `betaAS a fg g = 0` IF AND ONLY IF `fg > 0` AND `g = gStar a fg`! -/
theorem betaAS_pos_root_iff {a fg g : ℝ} (ha : 0 < a) (hg : 0 < g) :
    betaAS a fg g = 0 ↔ 0 < fg ∧ g = gStar a fg := by
  rw [betaAS_factor]
  constructor
  · intro h
    have hq : a * g ^ 2 - fg = 0 := (mul_eq_zero.mp h).resolve_left hg.ne'
    have hfg_eq : fg = a * g ^ 2 := by linarith
    have hfg_pos : 0 < fg := by rw [hfg_eq]; positivity
    have hsq : g ^ 2 = fg / a := by
      rw [hfg_eq]; field_simp [ha.ne']
    refine ⟨hfg_pos, ?_⟩
    unfold gStar
    rw [← hsq, Real.sqrt_sq hg.le]
  · rintro ⟨hfg, rfl⟩
    rw [gStar_sq ha hfg.le, mul_div_cancel₀ _ ha.ne', sub_self, mul_zero]

/-- **Exact Existence & Uniqueness Classification of the Interacting Fixed Point (`N05`)**:
for every `a > 0`:
1. A strictly positive fixed point `g > 0` with `betaAS a fg g = 0` exists **iff** `fg > 0`;
2. When `fg > 0`, `gStar a fg` is the UNIQUE strictly positive fixed point on `(0, ∞)`! -/
theorem betaAS_pos_fp_classification {a fg : ℝ} (ha : 0 < a) :
    ((∃ g > 0, betaAS a fg g = 0) ↔ 0 < fg) ∧
      (0 < fg → ∃! g : ℝ, 0 < g ∧ betaAS a fg g = 0) := by
  constructor
  · constructor
    · rintro ⟨g, hg, hzero⟩
      exact ((betaAS_pos_root_iff ha hg).mp hzero).1
    · intro hfg
      exact ⟨gStar a fg, gStar_pos ha hfg, betaAS_gStar_eq_zero ha hfg.le⟩
  · intro hfg
    refine ⟨gStar a fg, ⟨gStar_pos ha hfg, betaAS_gStar_eq_zero ha hfg.le⟩, ?_⟩
    rintro g ⟨hg, hzero⟩
    exact ((betaAS_pos_root_iff ha hg).mp hzero).2

/-- **Exact Sign Trichotomy of `betaAS` on `(0, ∞)` (`a > 0, fg > 0`)**:
`β_g(g) < 0` on `(0, g*)` (UV asymptotic freedom), `β_g(g*) = 0`, and `β_g(g) > 0` on `(g*, ∞)`
(UV screening / Landau-pole regime)! -/
theorem betaAS_sign_trichotomy {a fg g : ℝ} (ha : 0 < a) (hfg : 0 < fg) (hg : 0 < g) :
    (g < gStar a fg ↔ betaAS a fg g < 0) ∧
      (g = gStar a fg ↔ betaAS a fg g = 0) ∧
      (gStar a fg < g ↔ 0 < betaAS a fg g) := by
  have hgs : 0 < gStar a fg := gStar_pos ha hfg
  have hsq : (gStar a fg) ^ 2 = fg / a := gStar_sq ha hfg.le
  have hrew : betaAS a fg g = a * g * (g - gStar a fg) * (g + gStar a fg) := by
    unfold betaAS
    have hfg_eq : fg = a * (gStar a fg) ^ 2 := by rw [hsq]; field_simp [ha.ne']
    conv_lhs => rw [hfg_eq]
    ring
  have hfac : 0 < a * g * (g + gStar a fg) := by positivity
  rw [hrew]
  refine ⟨?_, ?_, ?_⟩
  · constructor
    · intro hlt
      have h1 : g - gStar a fg < 0 := by linarith
      nlinarith
    · intro hneg
      by_contra hge
      push Not at hge
      have h1 : 0 ≤ g - gStar a fg := by linarith
      nlinarith
  · constructor
    · intro heq; rw [heq]; ring
    · intro h0
      have hprod : (a * g * (g + gStar a fg)) * (g - gStar a fg) = 0 := by linarith
      have hsub : g - gStar a fg = 0 := (mul_eq_zero.mp hprod).resolve_left hfac.ne'
      linarith
  · constructor
    · intro hgt
      have h1 : 0 < g - gStar a fg := by linarith
      nlinarith
    · intro hpos
      by_contra hle
      push Not at hle
      have h1 : g - gStar a fg ≤ 0 := by linarith
      nlinarith

/-- Exact first derivative of `betaAS a fg`: `β_g'(g) = 3 a g² - f_g`. -/
theorem betaAS_hasDerivAt (a fg g : ℝ) :
    HasDerivAt (betaAS a fg) (3 * a * g ^ 2 - fg) g ∧
      deriv (betaAS a fg) g = 3 * a * g ^ 2 - fg := by
  have h1 : HasDerivAt (fun x : ℝ => a * x ^ 3) (a * (3 * g ^ 2)) g := by
    simpa using ((hasDerivAt_id g).pow 3).const_mul a
  have h2 : HasDerivAt (fun x : ℝ => fg * x) fg g := by
    simpa using (hasDerivAt_id g).const_mul fg
  have h : HasDerivAt (betaAS a fg) (3 * a * g ^ 2 - fg) g := by
    unfold betaAS
    convert h1.sub h2 using 1
    ring
  exact ⟨h, h.deriv⟩

/-- **Exact Linear Stability Exponents at Both Fixed Points (`N05`)**:
for `a > 0` and `fg > 0`:
- At the Gaussian fixed point `g = 0`: `β_g'(0) = -f_g < 0` (UV-attractive / relevant direction);
- At the interacting fixed point `g = g_*`: `β_g'(g_*) = 2 f_g > 0` (UV-repulsive / IR-attractive
  direction, fixing the universal critical exponent ratio `β'(g_*) / (-β'(0)) = 2`)! -/
theorem betaAS_linear_stability_exponents {a fg : ℝ} (ha : 0 < a) (hfg : 0 < fg) :
    deriv (betaAS a fg) 0 = -fg ∧
      deriv (betaAS a fg) 0 < 0 ∧
      deriv (betaAS a fg) (gStar a fg) = 2 * fg ∧
      0 < deriv (betaAS a fg) (gStar a fg) := by
  have h0 : deriv (betaAS a fg) 0 = -fg := by
    rw [(betaAS_hasDerivAt a fg 0).2]; ring
  have hs : deriv (betaAS a fg) (gStar a fg) = 2 * fg := by
    rw [(betaAS_hasDerivAt a fg (gStar a fg)).2, gStar_sq ha hfg.le]
    field_simp [ha.ne']; ring
  exact ⟨h0, by linarith, hs, by linarith⟩

/-- Exact second derivative of `betaAS a fg`: `β_g''(g) = 6 a g` (strictly convex on `(0, ∞)`
for `a > 0`). -/
theorem betaAS_second_deriv (a fg g : ℝ) :
    HasDerivAt (fun x : ℝ => 3 * a * x ^ 2 - fg) (6 * a * g) g ∧
      deriv (deriv (betaAS a fg)) g = 6 * a * g := by
  have hfun : deriv (betaAS a fg) = fun x : ℝ => 3 * a * x ^ 2 - fg :=
    funext fun x => (betaAS_hasDerivAt a fg x).2
  have hsq : HasDerivAt (fun x : ℝ => 3 * a * x ^ 2) (3 * a * (2 * g)) g := by
    simpa using ((hasDerivAt_id g).pow 2).const_mul (3 * a)
  have h : HasDerivAt (fun x : ℝ => 3 * a * x ^ 2 - fg) (6 * a * g) g := by
    convert hsq.sub_const fg using 1
    ring
  exact ⟨h, by rw [hfun, h.deriv]⟩

/-- Exact global minimum of `betaAS a fg` on `[0, ∞)`, attained at `g_min = √(f_g / (3 a))` with
minimum value `-(2 f_g / 3) √(f_g / (3 a))`. -/
theorem betaAS_min_on_nonneg {a fg g : ℝ} (ha : 0 < a) (hfg : 0 < fg) (hg : 0 ≤ g) :
    let g_min := Real.sqrt (fg / (3 * a));
    -(2 * fg / 3) * g_min ≤ betaAS a fg g ∧
      betaAS a fg g_min = -(2 * fg / 3) * g_min := by
  dsimp only
  set m := Real.sqrt (fg / (3 * a))
  have hm_pos : 0 < m := Real.sqrt_pos.mpr (div_pos hfg (by positivity))
  have hm_sq : m ^ 2 = fg / (3 * a) := Real.sq_sqrt (div_nonneg hfg.le (by positivity))
  have hfg_eq : fg = 3 * a * m ^ 2 := by rw [hm_sq]; field_simp [ha.ne']
  have hdiff : betaAS a fg g - (-(2 * fg / 3) * m) = a * (g - m) ^ 2 * (g + 2 * m) := by
    unfold betaAS
    rw [hfg_eq]
    ring
  refine ⟨?_, ?_⟩
  · have hnn : 0 ≤ a * (g - m) ^ 2 * (g + 2 * m) := by positivity
    linarith
  · have h0 : betaAS a fg m - (-(2 * fg / 3) * m) = 0 := by
      unfold betaAS; rw [hfg_eq]; ring
    linarith

/-- Strict positivity of the Standard Model hypercharge coefficient `a_SM = 41 / (96 π²)`. -/
theorem aHyperchargeSM_pos : 0 < aHyperchargeSM := by
  unfold aHyperchargeSM
  positivity

/-- **Exact Eichhorn–Versteegen Standard Model `U(1)_Y` Fixed-Point Coupling Formula**:
for every `fg : ℝ` (in particular every `fg ≥ 0`),
`gStar (41 / (96 π²)) fg = 4 π √(6 fg / 41)`! -/
theorem gStar_sm_hypercharge_exact (fg : ℝ) :
    gStar aHyperchargeSM fg = 4 * Real.pi * Real.sqrt (6 * fg / 41) := by
  unfold gStar aHyperchargeSM
  have harg : fg / (41 / (96 * Real.pi ^ 2)) = (4 * Real.pi) ^ 2 * (6 * fg / 41) := by
    field_simp [Real.pi_ne_zero]
    ring
  rw [harg, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by positivity)]

/-- **Exact Eichhorn–Versteegen Standard Model `U(1)_Y` Fixed-Point Fine-Structure Constant**:
for every `fg ≥ 0`, `α_Y* = (g_Y*)² / (4 π) = (24 π / 41) * fg`! -/
theorem alphaStarY_sm_hypercharge_exact {fg : ℝ} (hfg : 0 ≤ fg) :
    alphaStarY fg = (24 * Real.pi / 41) * fg := by
  unfold alphaStarY alphaFromG
  rw [gStar_sq aHyperchargeSM_pos hfg]
  unfold aHyperchargeSM
  field_simp [Real.pi_ne_zero]
  ring

/-- Strict monotonicity of the SM hypercharge fixed point `(g_Y*, α_Y*)` in `f_g ≥ 0`. -/
theorem sm_hypercharge_fp_strictMono {fg₁ fg₂ : ℝ} (h₁ : 0 ≤ fg₁) (hlt : fg₁ < fg₂) :
    gStar aHyperchargeSM fg₁ < gStar aHyperchargeSM fg₂ ∧
      alphaStarY fg₁ < alphaStarY fg₂ := by
  have h₂ : 0 ≤ fg₂ := le_trans h₁ hlt.le
  constructor
  · unfold gStar
    exact Real.sqrt_lt_sqrt (div_nonneg h₁ aHyperchargeSM_pos.le)
      (div_lt_div_of_pos_right hlt aHyperchargeSM_pos)
  · rw [alphaStarY_sm_hypercharge_exact h₁, alphaStarY_sm_hypercharge_exact h₂]
    exact mul_lt_mul_of_pos_left hlt (by positivity)

end AsymptoticSafetyBetaFunction

/-! ### 1B. Exact Triviality / Landau-Pole No-Go (`fg ≤ 0`) & Pure-QED (`fg = 0`) Exact Flow -/

section TrivialityNoGoAndPureQED

/-- Exact 1-loop pure-QED Landau-pole RG time `t_L = 1 / (2 a g_0²)`. -/
def landauPoleTime (a g0 : ℝ) : ℝ :=
  1 / (2 * a * g0 ^ 2)

/-- Exact pure-QED (`f_g = 0`) squared coupling flow `g²(t) = g_0² / (1 - 2 a g_0² t)`. -/
def gSqPureQED (a g0 t : ℝ) : ℝ :=
  g0 ^ 2 / (1 - 2 * a * g0 ^ 2 * t)

/-- **Exact Triviality / Landau-Pole No-Go Theorem (`fg ≤ 0`)**:
whenever gravity fails to anti-screen (`f_g ≤ 0`, with `a > 0`), `betaAS a fg g > 0` for EVERY
`g > 0` and NO strictly positive interacting fixed point exists! -/
theorem betaAS_triviality_no_go {a fg : ℝ} (ha : 0 < a) (hfg : fg ≤ 0) :
    (∀ g > 0, 0 < betaAS a fg g) ∧ (¬ ∃ g > 0, betaAS a fg g = 0) := by
  have hpos : ∀ g > 0, 0 < betaAS a fg g := by
    intro g hg
    unfold betaAS
    have h1 : 0 < a * g ^ 3 := by positivity
    have h2 : 0 ≤ -(fg * g) := by nlinarith
    linarith
  exact ⟨hpos, fun ⟨g, hg, h0⟩ => (hpos g hg).ne' h0⟩

/-- Strict monotonicity of `betaAS a fg` on all of `ℝ` whenever `a > 0` and `fg ≤ 0`. -/
theorem betaAS_strictMono_of_fg_nonpos {a fg : ℝ} (ha : 0 < a) (hfg : fg ≤ 0) :
    StrictMono (betaAS a fg) := by
  intro g₁ g₂ hlt
  unfold betaAS
  have hdiff : (a * g₂ ^ 3 - fg * g₂) - (a * g₁ ^ 3 - fg * g₁) =
      (g₂ - g₁) * (a * ((g₂ + g₁ / 2) ^ 2 + (3 / 4 : ℝ) * g₁ ^ 2) + (-fg)) := by
    ring
  have hquad : 0 < (g₂ + g₁ / 2) ^ 2 + (3 / 4 : ℝ) * g₁ ^ 2 := by
    by_cases h1 : g₁ = 0
    · subst h1
      have : 0 < g₂ ^ 2 := sq_pos_of_pos hlt
      linarith
    · have : 0 < g₁ ^ 2 := sq_pos_of_ne_zero h1
      nlinarith [sq_nonneg (g₂ + g₁ / 2)]
  have hfac : 0 < a * ((g₂ + g₁ / 2) ^ 2 + (3 / 4 : ℝ) * g₁ ^ 2) + (-fg) := by nlinarith
  have hpos : 0 < (g₂ - g₁) * (a * ((g₂ + g₁ / 2) ^ 2 + (3 / 4 : ℝ) * g₁ ^ 2) + (-fg)) :=
    mul_pos (by linarith) hfac
  linarith

/-- Strict positivity of the Landau-pole time `t_L = 1 / (2 a g_0²) > 0` for `a > 0, g_0 ≠ 0`. -/
theorem landauPoleTime_pos {a g0 : ℝ} (ha : 0 < a) (hg0 : g0 ≠ 0) :
    0 < landauPoleTime a g0 := by
  unfold landauPoleTime
  have : 0 < g0 ^ 2 := sq_pos_of_ne_zero hg0
  positivity

/-- Exact initial condition `gSqPureQED a g0 0 = g0²`. -/
theorem gSqPureQED_at_zero (a g0 : ℝ) :
    gSqPureQED a g0 0 = g0 ^ 2 := by
  unfold gSqPureQED
  simp

/-- Strict positivity of both the denominator `1 - 2 a g_0² t` and `gSqPureQED a g0 t` on the
entire pre-pole interval `(-∞, t_L)`. -/
theorem gSqPureQED_pos_before_pole {a g0 t : ℝ} (ha : 0 < a) (hg0 : g0 ≠ 0)
    (ht : t < landauPoleTime a g0) :
    0 < 1 - 2 * a * g0 ^ 2 * t ∧ 0 < gSqPureQED a g0 t := by
  have h2ag : 0 < 2 * a * g0 ^ 2 := mul_pos (mul_pos (by norm_num) ha) (sq_pos_of_ne_zero hg0)
  have hmul : 2 * a * g0 ^ 2 * t < 1 := by
    have h1 := mul_lt_mul_of_pos_left ht h2ag
    unfold landauPoleTime at h1
    rwa [mul_one_div_cancel h2ag.ne'] at h1
  have hden : 0 < 1 - 2 * a * g0 ^ 2 * t := by linarith
  exact ⟨hden, div_pos (sq_pos_of_ne_zero hg0) hden⟩

/-- **Exact Pure-QED 1-Loop RG Differential Equation**:
`deriv (gSqPureQED a g0) t = 2 * a * (gSqPureQED a g0 t)²` wherever `1 - 2 a g0² t ≠ 0`! -/
theorem gSqPureQED_hasDerivAt {a g0 t : ℝ} (hden : 1 - 2 * a * g0 ^ 2 * t ≠ 0) :
    HasDerivAt (gSqPureQED a g0) (2 * a * (gSqPureQED a g0 t) ^ 2) t ∧
      deriv (gSqPureQED a g0) t = 2 * a * (gSqPureQED a g0 t) ^ 2 := by
  have hlin : HasDerivAt (fun s : ℝ => 1 - 2 * a * g0 ^ 2 * s) (-(2 * a * g0 ^ 2)) t := by
    have h1 : HasDerivAt (fun s : ℝ => 2 * a * g0 ^ 2 * s) (2 * a * g0 ^ 2) t := by
      simpa using (hasDerivAt_id t).const_mul (2 * a * g0 ^ 2)
    simpa using h1.const_sub (1 : ℝ)
  have hinv : HasDerivAt (fun s : ℝ => (1 - 2 * a * g0 ^ 2 * s)⁻¹)
      (-(-(2 * a * g0 ^ 2)) / (1 - 2 * a * g0 ^ 2 * t) ^ 2) t := hlin.inv hden
  have hmul := hinv.const_mul (g0 ^ 2)
  have hrew : gSqPureQED a g0 = fun s => g0 ^ 2 * (1 - 2 * a * g0 ^ 2 * s)⁻¹ := by
    ext s; unfold gSqPureQED; rw [div_eq_mul_inv]
  have hd : HasDerivAt (gSqPureQED a g0) (2 * a * (gSqPureQED a g0 t) ^ 2) t := by
    rw [hrew]
    convert hmul using 1
    dsimp only
    field_simp [hden]
  exact ⟨hd, hd.deriv⟩

/-- Exact coupling-level pure-QED ODE `d(√(g²))/dt = a * (√(g²))³ = betaAS a 0 (√(g²))` on
`(-∞, t_L)`. -/
theorem gSqPureQED_sqrt_hasDerivAt {a g0 t : ℝ} (ha : 0 < a) (hg0 : g0 ≠ 0)
    (ht : t < landauPoleTime a g0) :
    HasDerivAt (fun s => Real.sqrt (gSqPureQED a g0 s))
      (betaAS a 0 (Real.sqrt (gSqPureQED a g0 t))) t := by
  have ⟨hden, hpos⟩ := gSqPureQED_pos_before_pole ha hg0 ht
  have hg := (gSqPureQED_hasDerivAt (a := a) (g0 := g0) (t := t) hden.ne').1
  have hsqrt : HasDerivAt Real.sqrt (1 / (2 * Real.sqrt (gSqPureQED a g0 t))) (gSqPureQED a g0 t) :=
    Real.hasDerivAt_sqrt hpos.ne'
  convert hsqrt.comp t hg using 1
  unfold betaAS
  have hsq : Real.sqrt (gSqPureQED a g0 t) ^ 2 = gSqPureQED a g0 t := Real.sq_sqrt hpos.le
  have hspos : 0 < Real.sqrt (gSqPureQED a g0 t) := Real.sqrt_pos.mpr hpos
  rw [show Real.sqrt (gSqPureQED a g0 t) ^ 3 =
      Real.sqrt (gSqPureQED a g0 t) ^ 2 * Real.sqrt (gSqPureQED a g0 t) by ring, hsq]
  field_simp [hspos.ne']
  rw [hsq]
  ring

/-- Exact linear inverse-squared coupling running: `(g²(t))⁻¹ = (g_0²)⁻¹ - 2 a t`. -/
theorem gSqPureQED_inv_linear {a g0 : ℝ} (hg0 : g0 ≠ 0) (t : ℝ) :
    (gSqPureQED a g0 t)⁻¹ = (g0 ^ 2)⁻¹ - 2 * a * t := by
  unfold gSqPureQED
  have hg2 : g0 ^ 2 ≠ 0 := pow_ne_zero 2 hg0
  rw [inv_div]
  field_simp [hg2]

/-- Strict growth of pure-QED `gSqPureQED a g0` on `(-∞, t_L)`. -/
theorem gSqPureQED_strictMono_before_pole {a g0 t₁ t₂ : ℝ} (ha : 0 < a) (hg0 : g0 ≠ 0)
    (hlt : t₁ < t₂) (ht₂ : t₂ < landauPoleTime a g0) :
    gSqPureQED a g0 t₁ < gSqPureQED a g0 t₂ := by
  have hden2 := (gSqPureQED_pos_before_pole ha hg0 ht₂).1
  have h2ag : 0 < 2 * a * g0 ^ 2 := mul_pos (mul_pos (by norm_num) ha) (sq_pos_of_ne_zero hg0)
  unfold gSqPureQED
  apply div_lt_div_of_pos_left (sq_pos_of_ne_zero hg0) hden2
  nlinarith

/-- **Exact Landau-Pole Blowup (`t → t_L⁻ ⟹ g²(t) → +∞`)**:
for every `a > 0` and `g_0 ≠ 0`, `gSqPureQED a g0 t` diverges to `+∞` as `t` approaches the exact
Landau pole `t_L = 1 / (2 a g_0²)` from below! -/
theorem gSqPureQED_tendsto_atTop_landauPole {a g0 : ℝ} (ha : 0 < a) (hg0 : g0 ≠ 0) :
    Filter.Tendsto (gSqPureQED a g0)
      (nhdsWithin (landauPoleTime a g0) (Set.Iio (landauPoleTime a g0))) Filter.atTop := by
  rw [Filter.tendsto_atTop]
  intro M
  set M' : ℝ := max M 1
  have hM' : 0 < M' := lt_of_lt_of_le one_pos (le_max_right M 1)
  have h2ag : 0 < 2 * a * g0 ^ 2 := mul_pos (mul_pos (by norm_num) ha) (sq_pos_of_ne_zero hg0)
  set δ : ℝ := 1 / (2 * a * M')
  have hδ : 0 < δ := div_pos one_pos (by positivity)
  filter_upwards [mem_nhdsWithin_of_mem_nhds
      (Ioi_mem_nhds (by linarith : landauPoleTime a g0 - δ < landauPoleTime a g0)),
    self_mem_nhdsWithin] with t ht_gt ht_lt
  have hden_pos := (gSqPureQED_pos_before_pole ha hg0 ht_lt).1
  have hden_eq : 1 - 2 * a * g0 ^ 2 * t = 2 * a * g0 ^ 2 * (landauPoleTime a g0 - t) := by
    unfold landauPoleTime
    field_simp [h2ag.ne']
  have hden_lt : 1 - 2 * a * g0 ^ 2 * t < g0 ^ 2 / M' := by
    rw [hden_eq]
    have hgt' : landauPoleTime a g0 - δ < t := Set.mem_Ioi.mp ht_gt
    have hdiff : landauPoleTime a g0 - t < δ := by linarith
    have h1 := mul_lt_mul_of_pos_left hdiff h2ag
    have h2 : 2 * a * g0 ^ 2 * δ = g0 ^ 2 / M' := by
      dsimp [δ]; field_simp [ha.ne', hM'.ne']
    linarith
  have hge_M' : M' ≤ gSqPureQED a g0 t := by
    unfold gSqPureQED
    rw [le_div_iff₀ hden_pos]
    have h1 := mul_lt_mul_of_pos_left hden_lt hM'
    rw [mul_div_cancel₀ _ hM'.ne'] at h1
    linarith
  exact le_trans (le_max_left M 1) hge_M'

/-- Exact IR freedom of pure QED (`t → -∞ ⟹ g²(t) → 0`). -/
theorem gSqPureQED_tendsto_zero_ir {a g0 : ℝ} (ha : 0 < a) (hg0 : g0 ≠ 0) :
    Filter.Tendsto (gSqPureQED a g0) Filter.atBot (nhds 0) := by
  rw [Metric.tendsto_nhds]
  intro ε hε
  rw [Filter.eventually_atBot]
  refine ⟨-(1 / (2 * a * ε)), fun t ht => ?_⟩
  have h2ag : 0 < 2 * a * g0 ^ 2 := mul_pos (mul_pos (by norm_num) ha) (sq_pos_of_ne_zero hg0)
  have ht_lt : t < landauPoleTime a g0 := by
    have hneg : t < 0 := lt_of_le_of_lt ht (neg_lt_zero.mpr (div_pos one_pos (by positivity)))
    exact lt_trans hneg (landauPoleTime_pos ha hg0)
  have ⟨hden_pos, hpos⟩ := gSqPureQED_pos_before_pole ha hg0 ht_lt
  rw [Real.dist_eq, sub_zero, abs_of_pos hpos]
  unfold gSqPureQED
  rw [div_lt_iff₀ hden_pos]
  have h1 : 1 / (2 * a * ε) ≤ -t := by linarith
  have h2 : g0 ^ 2 / ε ≤ -(2 * a * g0 ^ 2 * t) := by
    have hm := mul_le_mul_of_nonneg_left h1 h2ag.le
    have hrew : 2 * a * g0 ^ 2 * (1 / (2 * a * ε)) = g0 ^ 2 / ε := by
      field_simp [ha.ne', hε.ne']
    linarith
  have h3 : g0 ^ 2 ≤ ε * (-(2 * a * g0 ^ 2 * t)) := by
    have hm := mul_le_mul_of_nonneg_left h2 hε.le
    rwa [mul_div_cancel₀ _ hε.ne'] at hm
  nlinarith

/-- Explicit witness that pure-QED flow exceeds any finite threshold `M` prior to `t_L`. -/
theorem gSqPureQED_exceeds_any_bound {a g0 : ℝ} (ha : 0 < a) (hg0 : g0 ≠ 0) (M : ℝ) :
    ∃ t < landauPoleTime a g0, M < gSqPureQED a g0 t := by
  set M' : ℝ := max M 0 + 1
  have hM' : 0 < M' := by positivity
  have hδ : 0 < 1 / (2 * a * M') := div_pos one_pos (by positivity)
  set t : ℝ := landauPoleTime a g0 - 1 / (2 * a * M')
  refine ⟨t, by dsimp [t]; linarith, ?_⟩
  have hval : gSqPureQED a g0 t = M' := by
    unfold gSqPureQED
    dsimp [t]
    unfold landauPoleTime
    have hg2 : g0 ^ 2 ≠ 0 := pow_ne_zero 2 hg0
    have hden : 1 - 2 * a * g0 ^ 2 * (1 / (2 * a * g0 ^ 2) - 1 / (2 * a * M')) = g0 ^ 2 / M' := by
      field_simp [ha.ne', hg2, hM'.ne']
      ring
    rw [hden]
    field_simp [hg2, hM'.ne']
  rw [hval]
  dsimp [M']
  linarith [le_max_left M 0]

end TrivialityNoGoAndPureQED

/-! ### 1C. Exact Closed-Form Asymptotic-Safety Flow (`a > 0, fg > 0`) & Eichhorn–Versteegen Upper-Bound Basin Theorem -/

section AsymptoticSafetyExactFlow

/-- Denominator `D(t) = a + (f_g / g_0² - a) exp(2 f_g t)` of the closed-form asymptotic-safety
RG flow. -/
def gSqASDen (a fg g0 t : ℝ) : ℝ :=
  a + (fg / g0 ^ 2 - a) * Real.exp (2 * fg * t)

/-- Exact closed-form asymptotic-safety squared coupling flow:
`gSqAS a fg g0 t = fg / (a + (fg / g0² - a) * exp(2 * fg * t))`. -/
def gSqAS (a fg g0 t : ℝ) : ℝ :=
  fg / gSqASDen a fg g0 t

/-- Exact closed-form asymptotic-safety coupling flow `g(t) = √(gSqAS a fg g0 t)`. -/
def gAS (a fg g0 t : ℝ) : ℝ :=
  Real.sqrt (gSqAS a fg g0 t)

/-- Exact finite UV blowup time `t_pole = log(a / (a - f_g / g_0²)) / (2 f_g)` for supercritical
couplings `g_0 > gStar a fg`. -/
def uvBlowupTime (a fg g0 : ℝ) : ℝ :=
  Real.log (a / (a - fg / g0 ^ 2)) / (2 * fg)

/-- Exact initial condition `gSqAS a fg g0 0 = g0²` whenever `fg ≠ 0, g0 ≠ 0`. -/
theorem gSqAS_at_zero {a fg g0 : ℝ} (hfg : fg ≠ 0) (hg0 : g0 ≠ 0) :
    gSqAS a fg g0 0 = g0 ^ 2 := by
  unfold gSqAS gSqASDen
  simp only [mul_zero, Real.exp_zero, mul_one, add_sub_cancel]
  have hg2 : g0 ^ 2 ≠ 0 := pow_ne_zero 2 hg0
  field_simp [hfg, hg2]

/-- Exact coupling initial condition `gAS a fg g0 0 = g0` whenever `fg ≠ 0, g0 > 0`. -/
theorem gAS_at_zero {a fg g0 : ℝ} (hfg : fg ≠ 0) (hg0 : 0 < g0) :
    gAS a fg g0 0 = g0 := by
  unfold gAS
  rw [gSqAS_at_zero hfg hg0.ne', Real.sqrt_sq hg0.le]

/-- Exact stationary trajectory at the interacting fixed point `g0 = gStar a fg`:
`gSqAS a fg (gStar a fg) t = fg / a` and `gAS a fg (gStar a fg) t = gStar a fg` for ALL `t : ℝ`. -/
theorem gSqAS_at_gStar_const {a fg : ℝ} (ha : 0 < a) (hfg : 0 < fg) (t : ℝ) :
    gSqAS a fg (gStar a fg) t = fg / a ∧ gAS a fg (gStar a fg) t = gStar a fg := by
  have hsq : (gStar a fg) ^ 2 = fg / a := gStar_sq ha hfg.le
  have hden : gSqASDen a fg (gStar a fg) t = a := by
    unfold gSqASDen
    rw [hsq]
    have hdiv : fg / (fg / a) = a := by field_simp [ha.ne', hfg.ne']
    rw [hdiv, sub_self, zero_mul, add_zero]
  have hg2 : gSqAS a fg (gStar a fg) t = fg / a := by
    unfold gSqAS; rw [hden]
  exact ⟨hg2, by unfold gAS; rw [hg2]; rfl⟩

/-- Global denominator positivity on all of `ℝ` whenever `0 < g0 ≤ gStar a fg`:
`a ≤ gSqASDen a fg g0 t` and `0 < gSqASDen a fg g0 t` for all `t : ℝ`. -/
theorem gSqASDen_pos_of_le_gStar {a fg g0 : ℝ} (ha : 0 < a) (hfg : 0 < fg)
    (hg0 : 0 < g0) (hle : g0 ≤ gStar a fg) (t : ℝ) :
    a ≤ gSqASDen a fg g0 t ∧ 0 < gSqASDen a fg g0 t := by
  have hsq_le : g0 ^ 2 ≤ fg / a := by
    rw [← gStar_sq ha hfg.le]
    exact sq_le_sq' (by linarith [gStar_pos ha hfg]) hle
  have hcoeff : 0 ≤ fg / g0 ^ 2 - a := by
    have h1 : a * g0 ^ 2 ≤ fg := by linarith [(le_div_iff₀ ha).mp hsq_le]
    have h2 : a ≤ fg / g0 ^ 2 := (le_div_iff₀ (sq_pos_of_pos hg0)).mpr (by linarith)
    linarith
  unfold gSqASDen
  have hterm : 0 ≤ (fg / g0 ^ 2 - a) * Real.exp (2 * fg * t) :=
    mul_nonneg hcoeff (Real.exp_pos _).le
  exact ⟨by linarith, by linarith⟩

/-- **Exact Closed-Form Asymptotic-Safety ODE for `g²(t)`**:
`deriv (gSqAS a fg g0) t = 2 * (a * (gSqAS a fg g0 t)² - fg * gSqAS a fg g0 t)`
wherever `gSqASDen a fg g0 t ≠ 0`! -/
theorem gSqAS_hasDerivAt {a fg g0 t : ℝ} (hden : gSqASDen a fg g0 t ≠ 0) :
    HasDerivAt (gSqAS a fg g0)
        (2 * (a * (gSqAS a fg g0 t) ^ 2 - fg * gSqAS a fg g0 t)) t ∧
      deriv (gSqAS a fg g0) t =
        2 * (a * (gSqAS a fg g0 t) ^ 2 - fg * gSqAS a fg g0 t) := by
  have hlin : HasDerivAt (fun s : ℝ => 2 * fg * s) (2 * fg) t := by
    simpa using (hasDerivAt_id t).const_mul (2 * fg)
  have hexp : HasDerivAt (fun s : ℝ => Real.exp (2 * fg * s))
      (Real.exp (2 * fg * t) * (2 * fg)) t := hlin.exp
  have hD : HasDerivAt (gSqASDen a fg g0)
      ((fg / g0 ^ 2 - a) * (Real.exp (2 * fg * t) * (2 * fg))) t := by
    unfold gSqASDen
    exact (hexp.const_mul (fg / g0 ^ 2 - a)).const_add a
  have hinv := (hD.inv hden).const_mul fg
  have hrew : gSqAS a fg g0 = fun s => fg * (gSqASDen a fg g0 s)⁻¹ := by
    ext s; unfold gSqAS; rw [div_eq_mul_inv]
  have hd : HasDerivAt (gSqAS a fg g0)
      (2 * (a * (gSqAS a fg g0 t) ^ 2 - fg * gSqAS a fg g0 t)) t := by
    rw [hrew]
    convert hinv using 1
    have hC : (fg / g0 ^ 2 - a) * (Real.exp (2 * fg * t) * (2 * fg)) =
        (gSqASDen a fg g0 t - a) * (2 * fg) := by
      unfold gSqASDen; ring
    dsimp only
    rw [hC]
    field_simp [hden]
    ring
  exact ⟨hd, hd.deriv⟩

/-- **Exact Closed-Form Asymptotic-Safety ODE for `g(t)` (`dg/dt = a g³ - f_g g = betaAS a fg g`)**:
for `fg > 0` and any `t` where `gSqASDen a fg g0 t > 0`, `gAS a fg g0` solves the exact nonlinear
asymptotic-safety beta-function ODE `deriv (gAS a fg g0) t = betaAS a fg (gAS a fg g0 t)`! -/
theorem gAS_hasDerivAt_betaAS {a fg g0 t : ℝ} (hfg : 0 < fg)
    (hden : 0 < gSqASDen a fg g0 t) :
    HasDerivAt (gAS a fg g0) (betaAS a fg (gAS a fg g0 t)) t ∧
      deriv (gAS a fg g0) t = betaAS a fg (gAS a fg g0 t) := by
  have hg2_pos : 0 < gSqAS a fg g0 t := div_pos hfg hden
  have h1 := (gSqAS_hasDerivAt (a := a) (fg := fg) (g0 := g0) (t := t) hden.ne').1
  have hsqrt : HasDerivAt Real.sqrt (1 / (2 * Real.sqrt (gSqAS a fg g0 t))) (gSqAS a fg g0 t) :=
    Real.hasDerivAt_sqrt hg2_pos.ne'
  have hd : HasDerivAt (gAS a fg g0) (betaAS a fg (gAS a fg g0 t)) t := by
    unfold gAS
    convert hsqrt.comp t h1 using 1
    unfold betaAS
    have hspos : 0 < Real.sqrt (gSqAS a fg g0 t) := Real.sqrt_pos.mpr hg2_pos
    have hsq : Real.sqrt (gSqAS a fg g0 t) ^ 2 = gSqAS a fg g0 t := Real.sq_sqrt hg2_pos.le
    rw [show Real.sqrt (gSqAS a fg g0 t) ^ 3 =
        Real.sqrt (gSqAS a fg g0 t) ^ 2 * Real.sqrt (gSqAS a fg g0 t) by ring, hsq]
    field_simp [hspos.ne']
    rw [hsq]
  exact ⟨hd, hd.deriv⟩

/-- **Global Basin Bounds (`0 < g0 < g* ⟹ ∀ t ∈ ℝ, 0 < g²(t) < f_g / a`)**:
every trajectory starting strictly below the interacting fixed point stays strictly trapped in
`(0, g*)` for ALL UV and IR RG times `t ∈ ℝ`! -/
theorem gSqAS_basin_bounds {a fg g0 : ℝ} (ha : 0 < a) (hfg : 0 < fg)
    (hg0 : 0 < g0) (hlt : g0 < gStar a fg) (t : ℝ) :
    0 < gSqAS a fg g0 t ∧ gSqAS a fg g0 t < fg / a ∧
      0 < gAS a fg g0 t ∧ gAS a fg g0 t < gStar a fg := by
  have hsq_lt : g0 ^ 2 < fg / a := by
    rw [← gStar_sq ha hfg.le]
    exact sq_lt_sq' (by linarith [gStar_pos ha hfg]) hlt
  have hcoeff : 0 < fg / g0 ^ 2 - a := by
    have h1 : a * g0 ^ 2 < fg := by
      have := (lt_div_iff₀ ha).mp hsq_lt
      linarith
    have h2 : a < fg / g0 ^ 2 := (lt_div_iff₀ (sq_pos_of_pos hg0)).mpr (by linarith)
    linarith
  have hden_gt : a < gSqASDen a fg g0 t := by
    unfold gSqASDen
    have hterm : 0 < (fg / g0 ^ 2 - a) * Real.exp (2 * fg * t) :=
      mul_pos hcoeff (Real.exp_pos _)
    linarith
  have hden_pos : 0 < gSqASDen a fg g0 t := lt_trans ha hden_gt
  have hpos : 0 < gSqAS a fg g0 t := div_pos hfg hden_pos
  have hlt_fp : gSqAS a fg g0 t < fg / a := by
    unfold gSqAS
    exact div_lt_div_of_pos_left hfg ha hden_gt
  refine ⟨hpos, hlt_fp, Real.sqrt_pos.mpr hpos, ?_⟩
  unfold gAS gStar
  exact Real.sqrt_lt_sqrt hpos.le hlt_fp

/-- **Strict Decrease of Subcritical Basin Trajectories (`0 < g0 < g*`)**:
both `gSqAS a fg g0` and `gAS a fg g0` are strictly decreasing on all of `ℝ`! -/
theorem gSqAS_basin_strictAnti {a fg g0 : ℝ} (ha : 0 < a) (hfg : 0 < fg)
    (hg0 : 0 < g0) (hlt : g0 < gStar a fg) :
    StrictAnti (gSqAS a fg g0) ∧ StrictAnti (gAS a fg g0) := by
  have hsq_lt : g0 ^ 2 < fg / a := by
    rw [← gStar_sq ha hfg.le]
    exact sq_lt_sq' (by linarith [gStar_pos ha hfg]) hlt
  have hcoeff : 0 < fg / g0 ^ 2 - a := by
    have h1 : a * g0 ^ 2 < fg := by linarith [(lt_div_iff₀ ha).mp hsq_lt]
    have h2 : a < fg / g0 ^ 2 := (lt_div_iff₀ (sq_pos_of_pos hg0)).mpr (by linarith)
    linarith
  have hanti : StrictAnti (gSqAS a fg g0) := by
    intro t₁ t₂ ht
    have hden1 := (gSqASDen_pos_of_le_gStar ha hfg hg0 hlt.le t₁).2
    unfold gSqAS
    apply div_lt_div_of_pos_left hfg hden1
    unfold gSqASDen
    have hexp : Real.exp (2 * fg * t₁) < Real.exp (2 * fg * t₂) :=
      Real.exp_strictMono (mul_lt_mul_of_pos_left ht (by positivity))
    nlinarith
  refine ⟨hanti, fun t₁ t₂ ht => ?_⟩
  unfold gAS
  exact Real.sqrt_lt_sqrt (gSqAS_basin_bounds ha hfg hg0 hlt t₂).1.le (hanti ht)

/-- **Exact RG Semigroup / Autonomous Flow Property**:
evolving by `t₁` and then by `t₂` equals evolving directly by `t₁ + t₂` on the basin `0 < g0 ≤ g*`! -/
theorem gSqAS_semigroup_flow {a fg g0 : ℝ} (ha : 0 < a) (hfg : 0 < fg)
    (hg0 : 0 < g0) (hle : g0 ≤ gStar a fg) (t₁ t₂ : ℝ) :
    gSqAS a fg (gAS a fg g0 t₁) t₂ = gSqAS a fg g0 (t₁ + t₂) := by
  have hden1 : 0 < gSqASDen a fg g0 t₁ := (gSqASDen_pos_of_le_gStar ha hfg hg0 hle t₁).2
  have hg1_pos : 0 < gSqAS a fg g0 t₁ := div_pos hfg hden1
  have hsq1 : (gAS a fg g0 t₁) ^ 2 = gSqAS a fg g0 t₁ := Real.sq_sqrt hg1_pos.le
  unfold gSqAS gSqASDen
  rw [hsq1]
  unfold gSqAS gSqASDen
  have hdiv : fg / (fg / (a + (fg / g0 ^ 2 - a) * Real.exp (2 * fg * t₁))) =
      a + (fg / g0 ^ 2 - a) * Real.exp (2 * fg * t₁) := by
    field_simp [hfg.ne', hden1.ne']
  rw [hdiv]
  have hexp : Real.exp (2 * fg * (t₁ + t₂)) = Real.exp (2 * fg * t₁) * Real.exp (2 * fg * t₂) := by
    rw [mul_add, Real.exp_add]
  rw [hexp]
  ring_nf

/-- **Exact UV Asymptotic Freedom Limit (`t → +∞ ⟹ g²(t) → 0, g(t) → 0`)**:
for every `a > 0, fg > 0`, and `0 < g0 < gStar a fg`, the trajectory flows to the Gaussian fixed
point `0` in the deep UV! -/
theorem gSqAS_tendsto_zero_uv {a fg g0 : ℝ} (ha : 0 < a) (hfg : 0 < fg)
    (hg0 : 0 < g0) (hlt : g0 < gStar a fg) :
    Filter.Tendsto (gSqAS a fg g0) Filter.atTop (nhds 0) ∧
      Filter.Tendsto (gAS a fg g0) Filter.atTop (nhds 0) := by
  have hsq_lt : g0 ^ 2 < fg / a := by
    rw [← gStar_sq ha hfg.le]
    exact sq_lt_sq' (by linarith [gStar_pos ha hfg]) hlt
  have hC : 0 < fg / g0 ^ 2 - a := by
    have h1 : a * g0 ^ 2 < fg := by linarith [(lt_div_iff₀ ha).mp hsq_lt]
    have h2 : a < fg / g0 ^ 2 := (lt_div_iff₀ (sq_pos_of_pos hg0)).mpr (by linarith)
    linarith
  have hsq_lim : Filter.Tendsto (gSqAS a fg g0) Filter.atTop (nhds 0) := by
    rw [Metric.tendsto_atTop]
    intro ε hε
    refine ⟨Real.log (fg / ((fg / g0 ^ 2 - a) * ε) + 1) / (2 * fg), fun t ht => ?_⟩
    have hpos := (gSqAS_basin_bounds ha hfg hg0 hlt t).1
    rw [Real.dist_eq, sub_zero, abs_of_pos hpos]
    have hden_pos := (gSqASDen_pos_of_le_gStar ha hfg hg0 hlt.le t).2
    unfold gSqAS
    rw [div_lt_iff₀ hden_pos]
    have h2fg : 0 < 2 * fg := by positivity
    have harg_le : Real.log (fg / ((fg / g0 ^ 2 - a) * ε) + 1) ≤ 2 * fg * t := by
      have hm := mul_le_mul_of_nonneg_left ht h2fg.le
      rwa [mul_div_cancel₀ _ h2fg.ne'] at hm
    have hexp_ge : fg / ((fg / g0 ^ 2 - a) * ε) + 1 ≤ Real.exp (2 * fg * t) := by
      have h1 := Real.exp_le_exp.mpr harg_le
      rwa [Real.exp_log (by positivity)] at h1
    have hmul : fg / ε + (fg / g0 ^ 2 - a) ≤ (fg / g0 ^ 2 - a) * Real.exp (2 * fg * t) := by
      have hm := mul_le_mul_of_nonneg_left hexp_ge hC.le
      have hrew : (fg / g0 ^ 2 - a) * (fg / ((fg / g0 ^ 2 - a) * ε) + 1) =
          fg / ε + (fg / g0 ^ 2 - a) := by
        rw [mul_add, mul_one, ← mul_div_assoc, div_mul_eq_div_div, mul_div_cancel_left₀ _ hC.ne']
      linarith
    have hden_gt : fg / ε < gSqASDen a fg g0 t := by
      unfold gSqASDen; linarith
    have hfinal := mul_lt_mul_of_pos_left hden_gt hε
    rwa [mul_div_cancel₀ _ hε.ne'] at hfinal
  refine ⟨hsq_lim, ?_⟩
  have hcont : ContinuousAt Real.sqrt 0 := Real.continuous_sqrt.continuousAt
  simpa [gAS, Real.sqrt_zero] using hcont.tendsto.comp hsq_lim

/-- **Exact IR Fixed-Point Convergence Limit (`t → -∞ ⟹ g²(t) → f_g / a, g(t) → g*`)**:
for every `a > 0, fg > 0`, and `0 < g0 < gStar a fg`, the trajectory converges in the IR (`t → -∞`)
to the interacting fixed point `(g*)² = fg / a`! -/
theorem gSqAS_tendsto_fp_ir {a fg g0 : ℝ} (ha : 0 < a) (hfg : 0 < fg)
    (hg0 : 0 < g0) (hlt : g0 < gStar a fg) :
    Filter.Tendsto (gSqAS a fg g0) Filter.atBot (nhds (fg / a)) ∧
      Filter.Tendsto (gAS a fg g0) Filter.atBot (nhds (gStar a fg)) := by
  have hsq_lt : g0 ^ 2 < fg / a := by
    rw [← gStar_sq ha hfg.le]
    exact sq_lt_sq' (by linarith [gStar_pos ha hfg]) hlt
  have hC : 0 < fg / g0 ^ 2 - a := by
    have h1 : a * g0 ^ 2 < fg := by linarith [(lt_div_iff₀ ha).mp hsq_lt]
    have h2 : a < fg / g0 ^ 2 := (lt_div_iff₀ (sq_pos_of_pos hg0)).mpr (by linarith)
    linarith
  have hsq_lim : Filter.Tendsto (gSqAS a fg g0) Filter.atBot (nhds (fg / a)) := by
    rw [Metric.tendsto_nhds]
    intro ε hε
    rw [Filter.eventually_atBot]
    have h2fg : 0 < 2 * fg := by positivity
    set K : ℝ := (fg / g0 ^ 2 - a) * fg / (a ^ 2 * ε) + 1
    have hK : 0 < K := by positivity
    refine ⟨-(Real.log K / (2 * fg)), fun t ht => ?_⟩
    have hlt_fp := (gSqAS_basin_bounds ha hfg hg0 hlt t).2.1
    rw [Real.dist_eq, abs_of_neg (sub_neg.mpr hlt_fp), neg_sub]
    have hden_pos := (gSqASDen_pos_of_le_gStar ha hfg hg0 hlt.le t).2
    have hden_ge := (gSqASDen_pos_of_le_gStar ha hfg hg0 hlt.le t).1
    have hgap : fg / a - gSqAS a fg g0 t =
        fg * ((fg / g0 ^ 2 - a) * Real.exp (2 * fg * t)) / (a * gSqASDen a fg g0 t) := by
      unfold gSqAS
      rw [div_sub_div _ _ ha.ne' hden_pos.ne']
      have hC : gSqASDen a fg g0 t - a = (fg / g0 ^ 2 - a) * Real.exp (2 * fg * t) := by
        unfold gSqASDen; ring
      congr 1
      linear_combination fg * hC
    rw [hgap]
    have harg : 2 * fg * t ≤ -Real.log K := by
      have hm := mul_le_mul_of_nonneg_left ht h2fg.le
      have hrew : 2 * fg * -(Real.log K / (2 * fg)) = -Real.log K := by
        field_simp [h2fg.ne']
      linarith
    have hexp_le : Real.exp (2 * fg * t) ≤ K⁻¹ := by
      calc
        Real.exp (2 * fg * t) ≤ Real.exp (-Real.log K) := Real.exp_le_exp.mpr harg
        _ = (Real.exp (Real.log K))⁻¹ := Real.exp_neg _
        _ = K⁻¹ := by rw [Real.exp_log hK]
    have h1 : fg * ((fg / g0 ^ 2 - a) * Real.exp (2 * fg * t)) / (a * gSqASDen a fg g0 t) ≤
        fg * ((fg / g0 ^ 2 - a) * K⁻¹) / (a * a) := by
      apply div_le_div₀ (by positivity)
      · exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hexp_le hC.le) hfg.le
      · exact mul_pos ha ha
      · exact mul_le_mul_of_nonneg_left hden_ge ha.le
    have h2 : fg * ((fg / g0 ^ 2 - a) * K⁻¹) / (a * a) < ε := by
      have hK_gt : (fg / g0 ^ 2 - a) * fg / (a ^ 2 * ε) < K := by dsimp [K]; linarith
      have hden_a : 0 < a ^ 2 * ε := by positivity
      have hmul : (fg / g0 ^ 2 - a) * fg < K * (a ^ 2 * ε) := (div_lt_iff₀ hden_a).mp hK_gt
      rw [div_lt_iff₀ (mul_pos ha ha)]
      have h3 : fg * ((fg / g0 ^ 2 - a) * K⁻¹) = ((fg / g0 ^ 2 - a) * fg) / K := by
        rw [div_eq_mul_inv]; ring
      rw [h3, div_lt_iff₀ hK]
      linarith
    exact lt_of_le_of_lt h1 h2
  refine ⟨hsq_lim, ?_⟩
  have hcont : ContinuousAt Real.sqrt (fg / a) := Real.continuous_sqrt.continuousAt
  simpa [gAS, gStar] using hcont.tendsto.comp hsq_lim

/-- **Supercritical UV Blowup Time Positivity & Exact Zero Denominator (`g0 > g*`)**:
for `a > 0, fg > 0`, and `gStar a fg < g0`, the finite blowup time `t_pole = uvBlowupTime a fg g0`
satisfies `t_pole > 0` and `gSqASDen a fg g0 t_pole = 0`! -/
theorem uvBlowupTime_pos_and_zero_den {a fg g0 : ℝ} (ha : 0 < a) (hfg : 0 < fg)
    (hgt : gStar a fg < g0) :
    0 < uvBlowupTime a fg g0 ∧ gSqASDen a fg g0 (uvBlowupTime a fg g0) = 0 := by
  have hgs : 0 < gStar a fg := gStar_pos ha hfg
  have hg0 : 0 < g0 := lt_trans hgs hgt
  have hsq_gt : fg / a < g0 ^ 2 := by
    rw [← gStar_sq ha hfg.le]
    exact sq_lt_sq' (by linarith) hgt
  have hlt_a : fg / g0 ^ 2 < a := by
    have h1 : fg < a * g0 ^ 2 := by linarith [(div_lt_iff₀ ha).mp hsq_gt]
    exact (div_lt_iff₀ (sq_pos_of_pos hg0)).mpr (by linarith)
  have hsub_pos : 0 < a - fg / g0 ^ 2 := by linarith
  have hsub_lt : a - fg / g0 ^ 2 < a := by
    have : 0 < fg / g0 ^ 2 := div_pos hfg (sq_pos_of_pos hg0)
    linarith
  have hratio_gt : 1 < a / (a - fg / g0 ^ 2) := (one_lt_div hsub_pos).mpr hsub_lt
  have hlog_pos : 0 < Real.log (a / (a - fg / g0 ^ 2)) := Real.log_pos hratio_gt
  have ht_pos : 0 < uvBlowupTime a fg g0 := div_pos hlog_pos (by positivity)
  have hden0 : gSqASDen a fg g0 (uvBlowupTime a fg g0) = 0 := by
    unfold gSqASDen uvBlowupTime
    have h2fg : 2 * fg ≠ 0 := by positivity
    rw [mul_div_cancel₀ _ h2fg, Real.exp_log (div_pos ha hsub_pos)]
    have hfac : (fg / g0 ^ 2 - a) * (a / (a - fg / g0 ^ 2)) = -a := by
      rw [show fg / g0 ^ 2 - a = -(a - fg / g0 ^ 2) by ring, neg_mul,
        mul_div_cancel₀ _ hsub_pos.ne']
    linarith
  exact ⟨ht_pos, hden0⟩

/-- Supercritical pre-pole positivity & bound `gSqAS > fg / a` for all `t < uvBlowupTime a fg g0`. -/
theorem gSqAS_supercritical_pos_before_pole {a fg g0 t : ℝ} (ha : 0 < a) (hfg : 0 < fg)
    (hgt : gStar a fg < g0) (ht : t < uvBlowupTime a fg g0) :
    0 < gSqASDen a fg g0 t ∧ gSqASDen a fg g0 t < a ∧ fg / a < gSqAS a fg g0 t := by
  have hg0 : 0 < g0 := lt_trans (gStar_pos ha hfg) hgt
  have hsq_gt : fg / a < g0 ^ 2 := by
    rw [← gStar_sq ha hfg.le]
    exact sq_lt_sq' (by linarith [gStar_pos ha hfg]) hgt
  have hlt_a : fg / g0 ^ 2 < a :=
    (div_lt_iff₀ (sq_pos_of_pos hg0)).mpr (by linarith [(div_lt_iff₀ ha).mp hsq_gt])
  have hsub_pos : 0 < a - fg / g0 ^ 2 := by linarith
  have hexp_lt : Real.exp (2 * fg * t) < Real.exp (2 * fg * uvBlowupTime a fg g0) :=
    Real.exp_strictMono (mul_lt_mul_of_pos_left ht (by positivity))
  have hden0 := (uvBlowupTime_pos_and_zero_den ha hfg hgt).2
  have hden_pos : 0 < gSqASDen a fg g0 t := by
    have hdiff : gSqASDen a fg g0 t - gSqASDen a fg g0 (uvBlowupTime a fg g0) =
        (a - fg / g0 ^ 2) * (Real.exp (2 * fg * uvBlowupTime a fg g0) - Real.exp (2 * fg * t)) := by
      unfold gSqASDen; ring
    rw [hden0, sub_zero] at hdiff
    rw [hdiff]
    exact mul_pos hsub_pos (by linarith)
  have hden_lt : gSqASDen a fg g0 t < a := by
    unfold gSqASDen
    have hneg : (fg / g0 ^ 2 - a) * Real.exp (2 * fg * t) < 0 :=
      mul_neg_of_neg_of_pos (by linarith) (Real.exp_pos _)
    linarith
  exact ⟨hden_pos, hden_lt, div_lt_div_of_pos_left hfg hden_pos hden_lt⟩

/-- Strict increase of supercritical flow on `(-∞, uvBlowupTime a fg g0)`. -/
theorem gSqAS_supercritical_strictMono {a fg g0 t₁ t₂ : ℝ} (ha : 0 < a) (hfg : 0 < fg)
    (hgt : gStar a fg < g0) (hlt : t₁ < t₂) (ht₂ : t₂ < uvBlowupTime a fg g0) :
    gSqAS a fg g0 t₁ < gSqAS a fg g0 t₂ := by
  have hg0 : 0 < g0 := lt_trans (gStar_pos ha hfg) hgt
  have hsq_gt : fg / a < g0 ^ 2 := by
    rw [← gStar_sq ha hfg.le]
    exact sq_lt_sq' (by linarith [gStar_pos ha hfg]) hgt
  have hlt_a : fg / g0 ^ 2 < a :=
    (div_lt_iff₀ (sq_pos_of_pos hg0)).mpr (by linarith [(div_lt_iff₀ ha).mp hsq_gt])
  have hden2 := (gSqAS_supercritical_pos_before_pole ha hfg hgt ht₂).1
  unfold gSqAS
  apply div_lt_div_of_pos_left hfg hden2
  unfold gSqASDen
  have hexp : Real.exp (2 * fg * t₁) < Real.exp (2 * fg * t₂) :=
    Real.exp_strictMono (mul_lt_mul_of_pos_left hlt (by positivity))
  nlinarith

/-- **Exact Supercritical UV Landau-Pole Blowup (`g0 > g* ⟹ g²(t) → +∞` as `t → t_pole⁻`)**:
for every supercritical initial coupling `g0 > gStar a fg`, `gSqAS a fg g0 t` blows up to `+∞`
at the finite UV RG time `t_pole = uvBlowupTime a fg g0 > 0`! -/
theorem gSqAS_supercritical_uv_blowup {a fg g0 : ℝ} (ha : 0 < a) (hfg : 0 < fg)
    (hgt : gStar a fg < g0) :
    Filter.Tendsto (gSqAS a fg g0)
      (nhdsWithin (uvBlowupTime a fg g0) (Set.Iio (uvBlowupTime a fg g0))) Filter.atTop := by
  set tp := uvBlowupTime a fg g0
  have hden0 : gSqASDen a fg g0 tp = 0 := (uvBlowupTime_pos_and_zero_den ha hfg hgt).2
  have hcont : ContinuousAt (gSqASDen a fg g0) tp := by
    unfold gSqASDen; fun_prop
  rw [Filter.tendsto_atTop]
  intro M
  set M' : ℝ := max M 1
  have hM' : 0 < M' := lt_of_lt_of_le one_pos (le_max_right M 1)
  have hδ : 0 < fg / M' := div_pos hfg hM'
  have hball : ∀ᶠ t in nhds tp, |gSqASDen a fg g0 t - 0| < fg / M' := by
    have h := Metric.tendsto_nhds.mp hcont.tendsto (fg / M') hδ
    simpa [hden0, Real.dist_eq] using h
  filter_upwards [mem_nhdsWithin_of_mem_nhds hball, self_mem_nhdsWithin] with t ht_close ht_lt
  have hden_pos : 0 < gSqASDen a fg g0 t :=
    (gSqAS_supercritical_pos_before_pole ha hfg hgt ht_lt).1
  rw [sub_zero, abs_of_pos hden_pos] at ht_close
  have hge_M' : M' ≤ gSqAS a fg g0 t := by
    unfold gSqAS
    rw [le_div_iff₀ hden_pos]
    have h1 := mul_lt_mul_of_pos_left ht_close hM'
    rw [mul_div_cancel₀ _ hM'.ne'] at h1
    linarith
  exact le_trans (le_max_left M 1) hge_M'

/-- **Eichhorn–Versteegen Upper-Bound Basin Theorem (`N05` Complete Trichotomy)**:
for every `a > 0` and `fg > 0`:
1. (**Subcritical Basin `0 < g0 < g*`**): `gSqAS a fg g0` is globally bounded in `(0, fg / a)` for
   ALL `t ∈ ℝ`, strictly decreasing, asymptotically free in the UV (`t → +∞ ↦ 0`), and converges
   to `(g*)² = fg / a` in the IR (`t → -∞ ↦ fg / a`);
2. (**Fixed-Point Boundary `g0 = g*`**): `gSqAS a fg (gStar a fg) t = fg / a` identically;
3. (**Supercritical Exclusion `g0 > g*`**): there exists a finite UV blowup time `t_pole > 0`
   at which `gSqAS a fg g0` diverges to `+∞`! -/
theorem eichhorn_versteegen_upper_bound_basin {a fg : ℝ} (ha : 0 < a) (hfg : 0 < fg) :
    (∀ g0, 0 < g0 → g0 < gStar a fg →
      (∀ t : ℝ, 0 < gSqAS a fg g0 t ∧ gSqAS a fg g0 t < fg / a) ∧
      StrictAnti (gSqAS a fg g0) ∧
      Filter.Tendsto (gSqAS a fg g0) Filter.atTop (nhds 0) ∧
      Filter.Tendsto (gSqAS a fg g0) Filter.atBot (nhds (fg / a))) ∧
    (∀ t : ℝ, gSqAS a fg (gStar a fg) t = fg / a) ∧
    (∀ g0, gStar a fg < g0 →
      ∃ t_pole > 0, Filter.Tendsto (gSqAS a fg g0)
        (nhdsWithin t_pole (Set.Iio t_pole)) Filter.atTop) := by
  refine ⟨?_, fun t => (gSqAS_at_gStar_const ha hfg t).1, ?_⟩
  · intro g0 hg0 hlt
    exact ⟨fun t => ⟨(gSqAS_basin_bounds ha hfg hg0 hlt t).1,
                     (gSqAS_basin_bounds ha hfg hg0 hlt t).2.1⟩,
           (gSqAS_basin_strictAnti ha hfg hg0 hlt).1,
           (gSqAS_tendsto_zero_uv ha hfg hg0 hlt).1,
           (gSqAS_tendsto_fp_ir ha hfg hg0 hlt).1⟩
  · intro g0 hgt
    exact ⟨uvBlowupTime a fg g0, (uvBlowupTime_pos_and_zero_den ha hfg hgt).1,
      gSqAS_supercritical_uv_blowup ha hfg hgt⟩

end AsymptoticSafetyExactFlow

/-! ### 1D. 4D Weyl-Invariant Discrete Hodge-Star Metric Weight, Finite-Ensemble Jensen Separation, Action Positivity, & Weighted `U(1)` Schwinger–Dyson Identity -/

section WeylHodgeStarAndWeightedSD

/-- 4D discrete Hodge-star log-length exponent `Δh_p = (h_ρ + h_σ) - (h_μ + h_ν)` for a
plaquette in the `(μ, ν)` plane with orthogonal dual directions `(ρ, σ)`. -/
def weylDeltaH (h_r h_s h_m h_n : ℝ) : ℝ :=
  (h_r + h_s) - (h_m + h_n)

/-- 4D discrete Hodge-star plaquette metric weight `w_p = exp((h_ρ + h_σ) - (h_μ + h_ν))`. -/
def weylWeight (h_r h_s h_m h_n : ℝ) : ℝ :=
  Real.exp (weylDeltaH h_r h_s h_m h_n)

/-- Mean-normalized metric weight `w̃_i = exp(x_i) / (∑_j p_j exp(x_j))` used to separate genuine
gravitational running from bare-`β` Jensen rescaling. -/
def meanNormWeight {ι : Type*} [Fintype ι] (p x : ι → ℝ) (i : ι) : ℝ :=
  Real.exp (x i) / (∑ j : ι, p j * Real.exp (x j))

/-- Positive-bounded 4D Maxwell–Metric plaquette action density `β * exp(Δh) * (1 - cos θ)`. -/
def maxwellMetricAction (beta dh θ : ℝ) : ℝ :=
  beta * Real.exp dh * (1 - Real.cos θ)

/-- Unshifted cosine metric action density `-β * exp(Δh) * cos θ` (unbounded below as `Δh → +∞`). -/
def naiveCosMetricAction (beta dh θ : ℝ) : ℝ :=
  -(beta * Real.exp dh * Real.cos θ)

/-- Metric-weighted compact `U(1)` Schwinger–Dyson numerator:
`∫_{-π}^{π} (w * cos θ) * exp(β * w * cos θ) dθ`. -/
def weightedU1SDNum (w β : ℝ) : ℝ :=
  ∫ θ in (-Real.pi)..Real.pi, (w * Real.cos θ) * Real.exp (β * w * Real.cos θ)

/-- Metric-weighted compact `U(1)` Schwinger–Dyson denominator:
`∫_{-π}^{π} (w² * sin² θ) * exp(β * w * cos θ) dθ`. -/
def weightedU1SDDen (w β : ℝ) : ℝ :=
  ∫ θ in (-Real.pi)..Real.pi, (w ^ 2 * Real.sin θ ^ 2) * Real.exp (β * w * Real.cos θ)

/-- Metric-weighted compact `U(1)` Schwinger–Dyson coupling estimator
`β_SD^{(w)} = weightedU1SDNum w β / weightedU1SDDen w β`. -/
def weightedU1BetaSD (w β : ℝ) : ℝ :=
  weightedU1SDNum w β / weightedU1SDDen w β

/-- **Exact 4D Weyl / Conformal Shift Invariance of `weylDeltaH`**:
shifting all four link log-lengths by any constant `c : ℝ` (`h_α ↦ h_α + c`) leaves `weylDeltaH`
identically unchanged! -/
theorem weylDeltaH_conformal_invariant (h_r h_s h_m h_n c : ℝ) :
    weylDeltaH (h_r + c) (h_s + c) (h_m + c) (h_n + c) = weylDeltaH h_r h_s h_m h_n := by
  unfold weylDeltaH
  ring

/-- **Exact 4D Weyl / Conformal Invariance of `weylWeight`**:
`weylWeight (h_r + c) (h_s + c) (h_m + c) (h_n + c) = weylWeight h_r h_s h_m h_n` for all `c : ℝ`! -/
theorem weylWeight_conformal_invariant (h_r h_s h_m h_n c : ℝ) :
    weylWeight (h_r + c) (h_s + c) (h_m + c) (h_n + c) = weylWeight h_r h_s h_m h_n := by
  unfold weylWeight
  rw [weylDeltaH_conformal_invariant]

/-- Strict positivity `weylWeight > 0` for all real log-lengths. -/
theorem weylWeight_pos (h_r h_s h_m h_n : ℝ) :
    0 < weylWeight h_r h_s h_m h_n :=
  Real.exp_pos _

/-- **Exact Sign-Flip Reciprocal Duality**:
negating all four link log-lengths inverts the discrete Hodge-star metric weight! -/
theorem weylWeight_neg_reciprocal (h_r h_s h_m h_n : ℝ) :
    weylWeight (-h_r) (-h_s) (-h_m) (-h_n) = (weylWeight h_r h_s h_m h_n)⁻¹ := by
  unfold weylWeight weylDeltaH
  rw [← Real.exp_neg]
  congr 1
  ring

/-- **Exact 4D Hodge-Dual Plaquette Reciprocal Duality (`⋆_p · ⋆_{⋆p} = 1`)**:
swapping the plaquette plane `(μ, ν)` with its dual plane `(ρ, σ)` inverts `weylWeight`! -/
theorem weylWeight_dual_swap_reciprocal (h_r h_s h_m h_n : ℝ) :
    weylWeight h_m h_n h_r h_s = (weylWeight h_r h_s h_m h_n)⁻¹ ∧
      weylWeight h_r h_s h_m h_n * weylWeight h_m h_n h_r h_s = 1 := by
  have hinv : weylWeight h_m h_n h_r h_s = (weylWeight h_r h_s h_m h_n)⁻¹ := by
    unfold weylWeight weylDeltaH
    rw [← Real.exp_neg]
    congr 1
    ring
  exact ⟨hinv, by rw [hinv, mul_inv_cancel₀ (weylWeight_pos h_r h_s h_m h_n).ne']⟩

/-- Exact pure-isotropic flatness: `weylDeltaH c c c c = 0` and `weylWeight c c c c = 1` for all
`c : ℝ`! -/
theorem weylWeight_isotropic_eq_one (c : ℝ) :
    weylDeltaH c c c c = 0 ∧ weylWeight c c c c = 1 := by
  unfold weylWeight weylDeltaH
  constructor
  · ring
  · rw [show c + c - (c + c) = 0 by ring, Real.exp_zero]

/-- Exact multiplicative link-length Weyl invariance: for positive lengths `(l_r, l_s, l_m, l_n) > 0`
and ANY global conformal factor `λ > 0`,
`weylWeight (log(λ l_r)) (log(λ l_s)) (log(λ l_m)) (log(λ l_n)) = (l_r * l_s) / (l_m * l_n)`! -/
theorem weylWeight_link_length_conformal_exact {l_r l_s l_m l_n lam : ℝ}
    (hr : 0 < l_r) (hs : 0 < l_s) (hm : 0 < l_m) (hn : 0 < l_n) (hlam : 0 < lam) :
    weylWeight (Real.log (lam * l_r)) (Real.log (lam * l_s))
        (Real.log (lam * l_m)) (Real.log (lam * l_n)) =
      (l_r * l_s) / (l_m * l_n) := by
  rw [Real.log_mul hlam.ne' hr.ne', Real.log_mul hlam.ne' hs.ne',
    Real.log_mul hlam.ne' hm.ne', Real.log_mul hlam.ne' hn.ne']
  have hshift :
      weylWeight (Real.log lam + Real.log l_r) (Real.log lam + Real.log l_s)
          (Real.log lam + Real.log l_m) (Real.log lam + Real.log l_n) =
        weylWeight (Real.log l_r) (Real.log l_s) (Real.log l_m) (Real.log l_n) := by
    simpa only [add_comm] using
      weylWeight_conformal_invariant (Real.log l_r) (Real.log l_s) (Real.log l_m) (Real.log l_n)
        (Real.log lam)
  rw [hshift]
  unfold weylWeight weylDeltaH
  rw [Real.exp_sub, Real.exp_add, Real.exp_add, Real.exp_log hr, Real.exp_log hs,
    Real.exp_log hm, Real.exp_log hn]

/-- Exact strict tangent-line inequality for `exp`: `1 + x ≤ exp x` for all `x : ℝ`, with STRICT
inequality `1 + x < exp x` whenever `x ≠ 0`! -/
theorem one_add_le_exp_and_strict (x : ℝ) :
    1 + x ≤ Real.exp x ∧ (x ≠ 0 → 1 + x < Real.exp x) := by
  constructor
  · linarith [Real.add_one_le_exp x]
  · intro hx
    linarith [Real.add_one_lt_exp hx]

/-- **Finite-Ensemble Exponential Jensen Inequality (`exp (∑ p_i x_i) ≤ ∑ p_i exp x_i`)**:
for any finite probability distribution `(p_i, x_i)` with `p_i ≥ 0` and `∑ p_i = 1`,
`exp (∑ p_i x_i) ≤ ∑ p_i exp x_i`! -/
theorem finite_exp_jensen_le {ι : Type*} [Fintype ι] {p x : ι → ℝ}
    (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i : ι, p i = 1) :
    Real.exp (∑ i : ι, p i * x i) ≤ ∑ i : ι, p i * Real.exp (x i) := by
  set μ : ℝ := ∑ i : ι, p i * x i
  have hpt : ∀ i : ι, p i * (1 + (x i - μ)) ≤ p i * Real.exp (x i - μ) := fun i =>
    mul_le_mul_of_nonneg_left (one_add_le_exp_and_strict (x i - μ)).1 (hp i)
  have h1 : 1 ≤ ∑ i : ι, p i * Real.exp (x i - μ) := by
    calc
      (1 : ℝ) = ∑ i : ι, p i + (∑ i : ι, p i * x i - (∑ i : ι, p i) * μ) := by
        rw [hsum]; ring
      _ = ∑ i : ι, p i * (1 + (x i - μ)) := by
        rw [Finset.sum_mul]
        simp_rw [mul_add, mul_one, mul_sub]
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
      _ ≤ ∑ i : ι, p i * Real.exp (x i - μ) := Finset.sum_le_sum fun i _ => hpt i
  have hmul := mul_le_mul_of_nonneg_left h1 (Real.exp_pos μ).le
  rw [mul_one, Finset.mul_sum] at hmul
  refine le_trans hmul (le_of_eq ?_)
  apply Finset.sum_congr rfl
  intro i _
  rw [mul_left_comm, ← Real.exp_add, add_sub_cancel]

/-- **Strict Finite-Ensemble Exponential Jensen Inequality**:
whenever all weights are strictly positive (`p_i > 0, ∑ p_i = 1`) and `x` is non-constant
(`∃ i j, x i ≠ x j`), the strict inequality `exp (∑ p_i x_i) < ∑ p_i exp x_i` holds! -/
theorem finite_exp_jensen_strict {ι : Type*} [Fintype ι] {p x : ι → ℝ}
    (hp : ∀ i, 0 < p i) (hsum : ∑ i : ι, p i = 1) (hnc : ∃ i j : ι, x i ≠ x j) :
    Real.exp (∑ i : ι, p i * x i) < ∑ i : ι, p i * Real.exp (x i) := by
  set μ : ℝ := ∑ i : ι, p i * x i
  rcases hnc with ⟨i₀, j₀, hne⟩
  have hex : ∃ k : ι, x k ≠ μ := by
    by_cases h : x i₀ = μ
    · exact ⟨j₀, fun hj => hne (h.trans hj.symm)⟩
    · exact ⟨i₀, h⟩
  rcases hex with ⟨k, hk⟩
  have hpt : ∀ i : ι, p i * (1 + (x i - μ)) ≤ p i * Real.exp (x i - μ) := fun i =>
    mul_le_mul_of_nonneg_left (one_add_le_exp_and_strict (x i - μ)).1 (hp i).le
  have hk_lt : p k * (1 + (x k - μ)) < p k * Real.exp (x k - μ) :=
    mul_lt_mul_of_pos_left ((one_add_le_exp_and_strict (x k - μ)).2 (sub_ne_zero.mpr hk)) (hp k)
  have h1 : 1 < ∑ i : ι, p i * Real.exp (x i - μ) := by
    calc
      (1 : ℝ) = ∑ i : ι, p i + (∑ i : ι, p i * x i - (∑ i : ι, p i) * μ) := by
        rw [hsum]; ring
      _ = ∑ i : ι, p i * (1 + (x i - μ)) := by
        rw [Finset.sum_mul]
        simp_rw [mul_add, mul_one, mul_sub]
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
      _ < ∑ i : ι, p i * Real.exp (x i - μ) :=
        Finset.sum_lt_sum (fun i _ => hpt i) ⟨k, Finset.mem_univ k, hk_lt⟩
  have hmul := mul_lt_mul_of_pos_left h1 (Real.exp_pos μ)
  rw [mul_one, Finset.mul_sum] at hmul
  refine lt_of_lt_of_eq hmul ?_
  apply Finset.sum_congr rfl
  intro i _
  rw [mul_left_comm, ← Real.exp_add, add_sub_cancel]

/-- **Finite-Ensemble Jensen Metric-Rescaling Separation Theorem (`N05`)**:
for ANY finite metric-fluctuation ensemble `(p_i, Δh_i)` with `p_i > 0, ∑ p_i = 1`, zero mean
log-weight `∑ p_i Δh_i = 0`, and non-trivial metric fluctuations `∃ i j, Δh_i ≠ Δh_j`, the
unnormalized 4D Hodge-star weight satisfies the STRICT inequality `1 < ∑ p_i exp(Δh_i)` — formally
proving why unnormalized `w_p = exp(Δh_p)` shifts the bare coupling `β_eff = ⟨w_p⟩ β > β` and
requires exact mean-normalization `w̃_p = w_p / ⟨w_p⟩`! -/
theorem jensen_metric_rescaling_separation {ι : Type*} [Fintype ι] {p dh : ι → ℝ}
    (hp : ∀ i, 0 < p i) (hsum : ∑ i : ι, p i = 1)
    (hmean : ∑ i : ι, p i * dh i = 0) (hnc : ∃ i j : ι, dh i ≠ dh j) :
    1 < ∑ i : ι, p i * Real.exp (dh i) := by
  have h := finite_exp_jensen_strict hp hsum hnc
  rwa [hmean, Real.exp_zero] at h

/-- **Exact Unit-Mean Restoration of Mean-Normalized Weights `w̃_i = exp(x_i) / ⟨exp x⟩`**:
every mean-normalized weight is strictly positive and satisfies `∑ i, p i * w̃_i = 1` identically! -/
theorem meanNormWeight_pos_and_mean_one {ι : Type*} [Fintype ι] [Nonempty ι] {p x : ι → ℝ}
    (hp : ∀ i, 0 < p i) :
    (∀ i, 0 < meanNormWeight p x i) ∧ ∑ i : ι, p i * meanNormWeight p x i = 1 := by
  have hden : 0 < ∑ j : ι, p j * Real.exp (x j) :=
    Finset.sum_pos (fun j _ => mul_pos (hp j) (Real.exp_pos _)) Finset.univ_nonempty
  refine ⟨fun i => div_pos (Real.exp_pos _) hden, ?_⟩
  unfold meanNormWeight
  have hrew : (∑ i : ι, p i * (Real.exp (x i) / ∑ j : ι, p j * Real.exp (x j))) =
      (∑ i : ι, p i * Real.exp (x i)) / ∑ j : ι, p j * Real.exp (x j) := by
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro i _
    rw [mul_div_assoc]
  rw [hrew, div_self hden.ne']

/-- Exact constant-shift invariance of mean-normalized weights: shifting `x_i ↦ x_i + c` cancels
identically in `meanNormWeight`. -/
theorem meanNormWeight_shift_invariant {ι : Type*} [Fintype ι] (p x : ι → ℝ) (c : ℝ) (i : ι) :
    meanNormWeight p (fun j => x j + c) i = meanNormWeight p x i := by
  unfold meanNormWeight
  simp_rw [Real.exp_add]
  have hden : (∑ j : ι, p j * (Real.exp (x j) * Real.exp c)) =
      (∑ j : ι, p j * Real.exp (x j)) * Real.exp c := by
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [hden, mul_div_mul_right _ _ (Real.exp_pos c).ne']

/-- **Positive Boundedness of the 4D Maxwell–Metric Action (`0 ≤ β exp(Δh) (1 - cos θ)`)**:
for ALL `β ≥ 0`, ALL `Δh : ℝ`, and ALL plaquette angles `θ : ℝ`,
`0 ≤ maxwellMetricAction β Δh θ ≤ 2 β exp(Δh)`! -/
theorem maxwellMetricAction_nonneg_and_le {beta : ℝ} (hβ : 0 ≤ beta) (dh θ : ℝ) :
    0 ≤ maxwellMetricAction beta dh θ ∧
      maxwellMetricAction beta dh θ ≤ 2 * beta * Real.exp dh := by
  have hcos_le : Real.cos θ ≤ 1 := Real.cos_le_one θ
  have hcos_ge : -1 ≤ Real.cos θ := Real.neg_one_le_cos θ
  have hfac : 0 ≤ beta * Real.exp dh := mul_nonneg hβ (Real.exp_pos _).le
  unfold maxwellMetricAction
  exact ⟨mul_nonneg hfac (by linarith), by nlinarith⟩

/-- Exact ground-state characterization of `maxwellMetricAction`: for `β > 0`,
`maxwellMetricAction β Δh θ = 0 ↔ cos θ = 1`. -/
theorem maxwellMetricAction_eq_zero_iff {beta : ℝ} (hβ : 0 < beta) (dh θ : ℝ) :
    maxwellMetricAction beta dh θ = 0 ↔ Real.cos θ = 1 := by
  unfold maxwellMetricAction
  have hfac : beta * Real.exp dh ≠ 0 := (mul_pos hβ (Real.exp_pos _)).ne'
  rw [mul_eq_zero]
  constructor
  · intro h
    linarith [h.resolve_left hfac]
  · intro h
    exact Or.inr (by linarith)

/-- **Unboundedness Below of the Unshifted Cosine Metric Action `-β exp(Δh) cos θ`**:
for ANY `β > 0`, ANY angle with `cos θ > 0`, and ANY lower bound `M : ℝ`, there exists `Δh : ℝ`
with `naiveCosMetricAction β Δh θ < M` (demonstrating the runaway metric instability avoided by
the positive `1 - cos θ` Maxwell form)! -/
theorem naiveCosMetricAction_unbounded_below {beta θ : ℝ} (hβ : 0 < beta)
    (hcos : 0 < Real.cos θ) (M : ℝ) :
    ∃ dh : ℝ, naiveCosMetricAction beta dh θ < M := by
  set c : ℝ := beta * Real.cos θ
  have hc : 0 < c := mul_pos hβ hcos
  set K : ℝ := (|M| + 1) / c
  have hK : 0 < K := div_pos (by positivity) hc
  refine ⟨Real.log K, ?_⟩
  unfold naiveCosMetricAction
  rw [Real.exp_log hK]
  have hprod : beta * K * Real.cos θ = |M| + 1 := by
    dsimp [K, c]; field_simp [hβ.ne', hcos.ne']
  have hM : -|M| ≤ M := neg_abs_le M
  linarith

/-- Exact pointwise derivative underlying the metric-weighted `U(1)` Schwinger–Dyson identity:
`d/dθ [w sin θ exp(β w cos θ)] = (w cos θ - β w² sin² θ) exp(β w cos θ)`. -/
theorem weighted_u1_sd_antideriv_hasDerivAt (w β θ : ℝ) :
    HasDerivAt (fun x : ℝ => w * Real.sin x * Real.exp (β * w * Real.cos x))
      ((w * Real.cos θ - β * w ^ 2 * Real.sin θ ^ 2) * Real.exp (β * w * Real.cos θ)) θ := by
  have hsin : HasDerivAt (fun x : ℝ => w * Real.sin x) (w * Real.cos θ) θ :=
    (Real.hasDerivAt_sin θ).const_mul w
  have hcos : HasDerivAt (fun x : ℝ => β * w * Real.cos x) (β * w * (-Real.sin θ)) θ :=
    (Real.hasDerivAt_cos θ).const_mul (β * w)
  convert hsin.mul hcos.exp using 1
  ring

/-- **Exact Metric-Weighted `U(1)` Schwinger–Dyson Identity (`N05`)**:
for EVERY metric weight `w : ℝ` and EVERY coupling `β : ℝ`,
`∫_{-π}^{π} (w * cos θ - β * w² * sin² θ) * exp(β * w * cos θ) dθ = 0`! -/
theorem weighted_u1_sd_integral_eq_zero (w β : ℝ) :
    ∫ θ in (-Real.pi)..Real.pi,
      (w * Real.cos θ - β * w ^ 2 * Real.sin θ ^ 2) * Real.exp (β * w * Real.cos θ) = 0 := by
  have hcont : Continuous (fun θ : ℝ =>
      (w * Real.cos θ - β * w ^ 2 * Real.sin θ ^ 2) * Real.exp (β * w * Real.cos θ)) := by
    fun_prop
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun θ _ => weighted_u1_sd_antideriv_hasDerivAt w β θ)
    (hcont.intervalIntegrable _ _)]
  simp [Real.sin_pi, Real.sin_neg]

/-- **Exact Metric-Weight-Independent `U(1)` Schwinger–Dyson Recovery (`β_SD^{(w)} = β`)**:
for EVERY strictly positive metric weight `w > 0` and EVERY `β : ℝ`,
`0 < weightedU1SDDen w β`, `weightedU1SDNum w β = β * weightedU1SDDen w β`, and
`weightedU1BetaSD w β = β` identically — completely independent of `w`! -/
theorem weighted_u1_sd_exact_beta_recovery {w : ℝ} (hw : 0 < w) (β : ℝ) :
    0 < weightedU1SDDen w β ∧
      weightedU1SDNum w β = β * weightedU1SDDen w β ∧
      weightedU1BetaSD w β = β := by
  have hden_pos : 0 < weightedU1SDDen w β := by
    unfold weightedU1SDDen
    have hcont : Continuous (fun θ : ℝ =>
        (w ^ 2 * Real.sin θ ^ 2) * Real.exp (β * w * Real.cos θ)) := by fun_prop
    refine intervalIntegral.integral_pos (by linarith [Real.pi_pos]) hcont.continuousOn
      (fun θ _ => mul_nonneg (mul_nonneg (sq_nonneg w) (sq_nonneg _)) (Real.exp_pos _).le)
      ⟨Real.pi / 2, ⟨by linarith [Real.pi_pos], by linarith [Real.pi_pos]⟩, ?_⟩
    rw [Real.sin_pi_div_two]
    positivity
  have hnum_eq : weightedU1SDNum w β = β * weightedU1SDDen w β := by
    have h1 : IntervalIntegrable
        (fun θ : ℝ => (w * Real.cos θ) * Real.exp (β * w * Real.cos θ))
        MeasureTheory.volume (-Real.pi) Real.pi :=
      (by fun_prop : Continuous fun θ : ℝ =>
        (w * Real.cos θ) * Real.exp (β * w * Real.cos θ)).intervalIntegrable _ _
    have h2 : IntervalIntegrable
        (fun θ : ℝ => β * ((w ^ 2 * Real.sin θ ^ 2) * Real.exp (β * w * Real.cos θ)))
        MeasureTheory.volume (-Real.pi) Real.pi :=
      (by fun_prop : Continuous fun θ : ℝ =>
        β * ((w ^ 2 * Real.sin θ ^ 2) * Real.exp (β * w * Real.cos θ))).intervalIntegrable _ _
    have hzero := weighted_u1_sd_integral_eq_zero w β
    have hrew : (fun θ : ℝ =>
        (w * Real.cos θ - β * w ^ 2 * Real.sin θ ^ 2) * Real.exp (β * w * Real.cos θ)) =
        (fun θ : ℝ => (w * Real.cos θ) * Real.exp (β * w * Real.cos θ) -
          β * ((w ^ 2 * Real.sin θ ^ 2) * Real.exp (β * w * Real.cos θ))) := by
      ext θ; ring
    rw [hrew, intervalIntegral.integral_sub h1 h2, intervalIntegral.integral_const_mul] at hzero
    unfold weightedU1SDNum weightedU1SDDen
    linarith
  refine ⟨hden_pos, hnum_eq, ?_⟩
  unfold weightedU1BetaSD
  rw [hnum_eq, mul_div_cancel_right₀ _ hden_pos.ne']

/-- **Exact Ensemble-Averaged Weighted `U(1)` Schwinger–Dyson Recovery**:
even when averaged over an arbitrary fluctuating finite ensemble of positive metric weights
`w_i > 0` with positive probabilities `p_i > 0`, the ratio of metric-weighted Schwinger–Dyson
expectations `(∑ p_i weightedU1SDNum (w i) β) / (∑ p_i weightedU1SDDen (w i) β)` recovers the
exact coupling `β` identically! -/
theorem weighted_u1_sd_ensemble_exact_recovery {ι : Type*} [Fintype ι] [Nonempty ι]
    {p w : ι → ℝ} (hp : ∀ i, 0 < p i) (hw : ∀ i, 0 < w i) (β : ℝ) :
    (∑ i : ι, p i * weightedU1SDNum (w i) β) /
        (∑ i : ι, p i * weightedU1SDDen (w i) β) = β := by
  have hden_pos : 0 < ∑ i : ι, p i * weightedU1SDDen (w i) β :=
    Finset.sum_pos (fun i _ => mul_pos (hp i) (weighted_u1_sd_exact_beta_recovery (hw i) β).1)
      Finset.univ_nonempty
  have hnum_eq : (∑ i : ι, p i * weightedU1SDNum (w i) β) =
      β * ∑ i : ι, p i * weightedU1SDDen (w i) β := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [(weighted_u1_sd_exact_beta_recovery (hw i) β).2.1]
    ring
  rw [hnum_eq, mul_div_cancel_right₀ _ hden_pos.ne']

end WeylHodgeStarAndWeightedSD

end Pillar1AsymptoticSafetyAndWeylHodgeStar

/-! ## Pillar 2 (`N04`): Ruliad / Observer-Foliation Invariance & Computationally Bounded Coarse-Graining Bounds -/

section Pillar2FoliationInvarianceAndCoarseGraining

/-! ### 2A. Universal Closed-Loop `U(1)` Gauge Invariance on Arbitrary Discrete Foliations -/

section DiscreteFoliationLoopGaugeInvariance

/-- Antisymmetry condition `θ v u = -θ u v` for an oriented compact `U(1)` lattice link field on
an arbitrary vertex set `V`. -/
def IsAntisymLink {V : Type*} (θ : V → V → ℝ) : Prop :=
  ∀ u v : V, θ v u = -θ u v

/-- Local `U(1)` gauge transformation `θ_g(u, v) = θ(u, v) + χ(v) - χ(u)` generated by an
arbitrary vertex scalar field `χ : V → ℝ`. -/
def u1GaugeTrans {V : Type*} (θ : V → V → ℝ) (χ : V → ℝ) (u v : V) : ℝ :=
  θ u v + χ v - χ u

/-- Oriented path phase sum `∑_{(u,v) ∈ C} θ(u, v)` along an arbitrary discrete list of directed
edges `C : List (V × V)` (covering straight inertial `F1_orth`, boosted staircases `F2_tilt1`/
`F3_tilt2`, curved waves `F4_wave`, and arbitrary causal antichains `F5_antichain`). -/
def walkPhase {V : Type*} (θ : V → V → ℝ) : List (V × V) → ℝ
  | [] => 0
  | e :: es => θ e.1 e.2 + walkPhase θ es

/-- Connected directed walk predicate from `start` to `finish` along a list of directed edges. -/
def IsConnectedWalk {V : Type*} : V → V → List (V × V) → Prop
  | start, finish, [] => start = finish
  | start, finish, (u, v) :: es => start = u ∧ IsConnectedWalk v finish es

/-- Closed discrete loop predicate on an arbitrary vertex set / foliation `V`: there exists a
basepoint `v₀ : V` such that `C` is a connected walk from `v₀` back to `v₀`. -/
def IsClosedLoop {V : Type*} (C : List (V × V)) : Prop :=
  ∃ v₀ : V, IsConnectedWalk v₀ v₀ C

/-- Reversed oriented walk obtained by flipping every edge `(u, v) ↦ (v, u)` and reversing order. -/
def reverseWalk {V : Type*} (C : List (V × V)) : List (V × V) :=
  (C.map Prod.swap).reverse

/-- Real Wilson loop observable `cos(walkPhase θ C)` on an arbitrary discrete loop `C`. -/
def u1WilsonPlaq {V : Type*} (θ : V → V → ℝ) (C : List (V × V)) : ℝ :=
  Real.cos (walkPhase θ C)

/-- Complex `U(1)` Wilson loop holonomy `exp(i * walkPhase θ C)` on an arbitrary discrete loop `C`. -/
def u1WilsonLoopComplex {V : Type*} (θ : V → V → ℝ) (C : List (V × V)) : ℂ :=
  Complex.exp (Complex.I * (walkPhase θ C : ℂ))

/-- Local `U(1)` gauge transformations preserve link antisymmetry `θ v u = -θ u v`. -/
theorem u1GaugeTrans_preserves_antisym {V : Type*} {θ : V → V → ℝ} (hθ : IsAntisymLink θ)
    (χ : V → ℝ) :
    IsAntisymLink (u1GaugeTrans θ χ) := by
  intro u v
  unfold u1GaugeTrans
  rw [hθ u v]
  ring

/-- Identity gauge transformation `χ ≡ 0` acts trivially on every link field `θ`. -/
theorem u1GaugeTrans_zero {V : Type*} (θ : V → V → ℝ) :
    u1GaugeTrans θ (fun _ => 0) = θ := by
  funext u v
  unfold u1GaugeTrans
  ring

/-- Abelian group composition law of local `U(1)` gauge transformations:
`u1GaugeTrans (u1GaugeTrans θ χ₁) χ₂ = u1GaugeTrans θ (χ₁ + χ₂)`. -/
theorem u1GaugeTrans_comp {V : Type*} (θ : V → V → ℝ) (χ₁ χ₂ : V → ℝ) :
    u1GaugeTrans (u1GaugeTrans θ χ₁) χ₂ = u1GaugeTrans θ (fun v => χ₁ v + χ₂ v) := by
  funext u v
  unfold u1GaugeTrans
  ring

/-- Global constant gauge shift `χ ≡ c` leaves every link field identically invariant. -/
theorem u1GaugeTrans_const_shift_trivial {V : Type*} (θ : V → V → ℝ) (c : ℝ) :
    u1GaugeTrans θ (fun _ => c) = θ := by
  funext u v
  unfold u1GaugeTrans
  ring

/-- Additivity of `walkPhase` under path concatenation `C₁ ++ C₂`. -/
theorem walkPhase_append {V : Type*} (θ : V → V → ℝ) (C₁ C₂ : List (V × V)) :
    walkPhase θ (C₁ ++ C₂) = walkPhase θ C₁ + walkPhase θ C₂ := by
  induction C₁ with
  | nil => simp [walkPhase]
  | cons e es ih =>
      simp only [List.cons_append, walkPhase, ih]
      ring

/-- Orientation-reversal negation of `walkPhase` for every antisymmetric link field:
`walkPhase θ (reverseWalk C) = -walkPhase θ C`. -/
theorem walkPhase_reverse_antisym {V : Type*} {θ : V → V → ℝ} (hθ : IsAntisymLink θ)
    (C : List (V × V)) :
    walkPhase θ (reverseWalk C) = -walkPhase θ C := by
  induction C with
  | nil => simp [reverseWalk, walkPhase]
  | cons e es ih =>
      rcases e with ⟨u, v⟩
      unfold reverseWalk at ih ⊢
      simp only [List.map_cons, List.reverse_cons, Prod.swap_prod_mk, walkPhase_append, walkPhase]
      rw [ih, hθ u v]
      ring

/-- Concatenation of connected walks `u ⇝ v` and `v ⇝ w` is a connected walk `u ⇝ w`. -/
theorem isConnectedWalk_append {V : Type*} {u v w : V} {C₁ C₂ : List (V × V)}
    (h₁ : IsConnectedWalk u v C₁) (h₂ : IsConnectedWalk v w C₂) :
    IsConnectedWalk u w (C₁ ++ C₂) := by
  induction C₁ generalizing u with
  | nil =>
      simp only [IsConnectedWalk] at h₁
      subst h₁
      simpa using h₂
  | cons e es ih =>
      rcases e with ⟨a, b⟩
      rcases h₁ with ⟨rfl, hrest⟩
      exact ⟨rfl, ih hrest⟩

/-- Reversing a connected walk `u ⇝ v` produces a connected walk `v ⇝ u`. -/
theorem isConnectedWalk_reverse {V : Type*} {u v : V} {C : List (V × V)}
    (h : IsConnectedWalk u v C) :
    IsConnectedWalk v u (reverseWalk C) := by
  induction C generalizing u with
  | nil =>
      simp only [IsConnectedWalk] at h
      subst h
      simp [reverseWalk, IsConnectedWalk]
  | cons e es ih =>
      rcases e with ⟨a, b⟩
      rcases h with ⟨rfl, hrest⟩
      unfold reverseWalk
      simp only [List.map_cons, List.reverse_cons, Prod.swap_prod_mk]
      exact isConnectedWalk_append (ih hrest) ⟨rfl, rfl⟩

/-- **Exact Path Telescoping Identity (`walkPhase (u1GaugeTrans θ χ) C = walkPhase θ C + χ v - χ u`)**:
for ANY connected discrete walk `C` from `u` to `v` on ANY vertex set / foliation `V` and ANY
gauge function `χ : V → ℝ`, all interior vertex phases cancel identically! -/
theorem walkPhase_gaugeTrans_telescope {V : Type*} (θ : V → V → ℝ) (χ : V → ℝ)
    {u v : V} {C : List (V × V)} (hC : IsConnectedWalk u v C) :
    walkPhase (u1GaugeTrans θ χ) C = walkPhase θ C + χ v - χ u := by
  induction C generalizing u with
  | nil =>
      simp only [IsConnectedWalk] at hC
      subst hC
      simp [walkPhase]
  | cons e es ih =>
      rcases e with ⟨a, b⟩
      rcases hC with ⟨rfl, hrest⟩
      simp only [walkPhase, u1GaugeTrans]
      rw [ih hrest]
      ring

/-- **Universal Closed-Loop `U(1)` Gauge Invariance on Arbitrary Foliations (`N04`)**:
for EVERY closed discrete loop `C` (`IsClosedLoop C` — including straight inertial `F1_orth`,
boosted staircases `F2_tilt1`/`F3_tilt2`, curved waves `F4_wave`, and arbitrary causal antichains
`F5_antichain`) and EVERY gauge function `χ : V → ℝ`,
`walkPhase (u1GaugeTrans θ χ) C = walkPhase θ C` identically! -/
theorem loopPhase_gauge_invariant {V : Type*} (θ : V → V → ℝ) (χ : V → ℝ)
    {C : List (V × V)} (hC : IsClosedLoop C) :
    walkPhase (u1GaugeTrans θ χ) C = walkPhase θ C := by
  rcases hC with ⟨v₀, hv₀⟩
  rw [walkPhase_gaugeTrans_telescope θ χ hv₀]
  ring

/-- Universal gauge invariance of both real (`cos`) and complex (`exp(i ·)`) Wilson loop observables
on arbitrary closed discrete loops `C`. -/
theorem u1WilsonLoop_gauge_invariant {V : Type*} (θ : V → V → ℝ) (χ : V → ℝ)
    {C : List (V × V)} (hC : IsClosedLoop C) :
    u1WilsonPlaq (u1GaugeTrans θ χ) C = u1WilsonPlaq θ C ∧
      u1WilsonLoopComplex (u1GaugeTrans θ χ) C = u1WilsonLoopComplex θ C := by
  unfold u1WilsonPlaq u1WilsonLoopComplex
  rw [loopPhase_gauge_invariant θ χ hC]
  exact ⟨rfl, rfl⟩

/-- Orientation-reversal invariance of real Wilson loops and complex conjugation of complex Wilson
loops for antisymmetric link fields. -/
theorem u1WilsonLoop_reverse_antisym {V : Type*} {θ : V → V → ℝ} (hθ : IsAntisymLink θ)
    (C : List (V × V)) :
    u1WilsonPlaq θ (reverseWalk C) = u1WilsonPlaq θ C ∧
      u1WilsonLoopComplex θ (reverseWalk C) = (u1WilsonLoopComplex θ C)⁻¹ := by
  unfold u1WilsonPlaq u1WilsonLoopComplex
  rw [walkPhase_reverse_antisym hθ C, Real.cos_neg]
  refine ⟨rfl, ?_⟩
  rw [Complex.ofReal_neg, mul_neg, Complex.exp_neg]

/-- Concrete instantiation for 4-link orthogonal plaquettes (`F1_orth`) and 6-link boosted
staircase / wave loops (`F2_tilt1`/`F3_tilt2`/`F4_wave`): both are closed loops and identically
`U(1)` gauge invariant! -/
theorem foliation_plaq4_and_staircase6_gauge_invariant {V : Type*} (θ : V → V → ℝ) (χ : V → ℝ)
    (v₀ v₁ v₂ v₃ v₄ v₅ : V) :
    let C4 : List (V × V) := [(v₀, v₁), (v₁, v₂), (v₂, v₃), (v₃, v₀)]
    let C6 : List (V × V) := [(v₀, v₁), (v₁, v₂), (v₂, v₃), (v₃, v₄), (v₄, v₅), (v₅, v₀)]
    IsClosedLoop C4 ∧
      walkPhase (u1GaugeTrans θ χ) C4 = walkPhase θ C4 ∧
      IsClosedLoop C6 ∧
      walkPhase (u1GaugeTrans θ χ) C6 = walkPhase θ C6 := by
  dsimp only
  have h4 : IsClosedLoop [(v₀, v₁), (v₁, v₂), (v₂, v₃), (v₃, v₀)] :=
    ⟨v₀, rfl, rfl, rfl, rfl, rfl⟩
  have h6 : IsClosedLoop [(v₀, v₁), (v₁, v₂), (v₂, v₃), (v₃, v₄), (v₄, v₅), (v₅, v₀)] :=
    ⟨v₀, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  exact ⟨h4, loopPhase_gauge_invariant θ χ h4, h6, loopPhase_gauge_invariant θ χ h6⟩

/-- Pure-gauge flatness across ALL foliations: every pure-gauge field `θ_χ(u, v) = χ v - χ u`
has identically vanishing loop phase `0` and unit Wilson plaquette `1` on EVERY closed loop `C`! -/
theorem pureGauge_closedLoop_flat {V : Type*} (χ : V → ℝ) {C : List (V × V)} (hC : IsClosedLoop C) :
    walkPhase (u1GaugeTrans (fun _ _ => 0) χ) C = 0 ∧
      u1WilsonPlaq (u1GaugeTrans (fun _ _ => 0) χ) C = 1 := by
  have h0 : ∀ L : List (V × V), walkPhase (fun (_ _ : V) => (0 : ℝ)) L = 0 := by
    intro L
    induction L with
    | nil => rfl
    | cons _ _ ih => simp [walkPhase, ih]
  have hp : walkPhase (u1GaugeTrans (fun _ _ => 0) χ) C = 0 := by
    rw [loopPhase_gauge_invariant _ χ hC, h0 C]
  exact ⟨hp, by unfold u1WilsonPlaq; rw [hp, Real.cos_zero]⟩

end DiscreteFoliationLoopGaugeInvariance

/-! ### 2B. Exact Bijective Foliation Re-Indexing Invariance of Actions, Partition Functions, & Expectations -/

section BijectiveFoliationReindexing

/-- Total compact `U(1)` Wilson action `S_W(β, φ) = β * ∑_{p ∈ α} (1 - cos(φ p))` over a finite
plaquette index set `α`. -/
def totalWilsonAction {α : Type*} [Fintype α] (β : ℝ) (φ : α → ℝ) : ℝ :=
  β * ∑ p : α, (1 - Real.cos (φ p))

/-- Finite-ensemble Boltzmann partition function `Z(S) = ∑_{ω ∈ Ω} exp(-S ω)`. -/
def ensemblePartition {Ω : Type*} [Fintype Ω] (S : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, Real.exp (-S ω)

/-- Finite-ensemble Boltzmann expectation value
`⟨O⟩_S = (∑_{ω ∈ Ω} O ω * exp(-S ω)) / Z(S)`. -/
def ensembleExpect {Ω : Type*} [Fintype Ω] (S O : Ω → ℝ) : ℝ :=
  (∑ ω : Ω, O ω * Real.exp (-S ω)) / ensemblePartition S

/-- **Exact Bijective Foliation Re-Indexing Invariance of Total Wilson Action**:
for any bijection (equi-scale foliation relabeling) `σ : α ≃ β`,
`totalWilsonAction b (φ ∘ σ) = totalWilsonAction b φ` identically! -/
theorem totalWilsonAction_reindex_invariant {α β : Type*} [Fintype α] [Fintype β]
    (σ : α ≃ β) (b : ℝ) (φ : β → ℝ) :
    totalWilsonAction b (φ ∘ σ) = totalWilsonAction b φ := by
  unfold totalWilsonAction
  congr 1
  exact Equiv.sum_comp σ (fun p => 1 - Real.cos (φ p))

/-- Non-negativity of the total Wilson action for all `b ≥ 0`. -/
theorem totalWilsonAction_nonneg {α : Type*} [Fintype α] {b : ℝ} (hb : 0 ≤ b) (φ : α → ℝ) :
    0 ≤ totalWilsonAction b φ := by
  unfold totalWilsonAction
  exact mul_nonneg hb (Finset.sum_nonneg fun p _ => by linarith [Real.cos_le_one (φ p)])

/-- Universal gauge invariance of the total Wilson action built from any finite family of closed
foliation loops `loops : α → List (V × V)`. -/
theorem totalWilsonAction_loops_gauge_invariant {α V : Type*} [Fintype α]
    (b : ℝ) (θ : V → V → ℝ) (χ : V → ℝ) (loops : α → List (V × V))
    (hclosed : ∀ p : α, IsClosedLoop (loops p)) :
    totalWilsonAction b (fun p => walkPhase (u1GaugeTrans θ χ) (loops p)) =
      totalWilsonAction b (fun p => walkPhase θ (loops p)) := by
  unfold totalWilsonAction
  congr 1
  apply Finset.sum_congr rfl
  intro p _
  dsimp only
  rw [loopPhase_gauge_invariant θ χ (hclosed p)]

/-- Strict positivity of the finite-ensemble partition function `Z(S) > 0`. -/
theorem ensemblePartition_pos {Ω : Type*} [Fintype Ω] [Nonempty Ω] (S : Ω → ℝ) :
    0 < ensemblePartition S :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

/-- **Exact Bijective Re-Indexing Invariance of Partition Function `Z(S)`**:
for any bijection `σ : Ω₁ ≃ Ω₂`, `ensemblePartition (S ∘ σ) = ensemblePartition S`! -/
theorem ensemblePartition_reindex_invariant {Ω₁ Ω₂ : Type*} [Fintype Ω₁] [Fintype Ω₂]
    (σ : Ω₁ ≃ Ω₂) (S : Ω₂ → ℝ) :
    ensemblePartition (S ∘ σ) = ensemblePartition S :=
  Equiv.sum_comp σ (fun ω => Real.exp (-S ω))

/-- **Exact Bijective Re-Indexing Invariance of Every Expectation Value `⟨O⟩_S`**:
for any bijection `σ : Ω₁ ≃ Ω₂`, `ensembleExpect (S ∘ σ) (O ∘ σ) = ensembleExpect S O`! -/
theorem ensembleExpect_reindex_invariant {Ω₁ Ω₂ : Type*} [Fintype Ω₁] [Fintype Ω₂]
    (σ : Ω₁ ≃ Ω₂) (S O : Ω₂ → ℝ) :
    ensembleExpect (S ∘ σ) (O ∘ σ) = ensembleExpect S O := by
  unfold ensembleExpect
  rw [ensemblePartition_reindex_invariant σ S]
  congr 1
  exact Equiv.sum_comp σ (fun ω => O ω * Real.exp (-S ω))

/-- **Complete Bijective Foliation Statistical Invariance**:
under any bijective foliation re-indexing `σ_P : P₁ ≃ P₂` of plaquettes and `σ_Ω : Ω₁ ≃ Ω₂` of
configurations, total Wilson action, partition function `Z`, free energy `-log Z`, and all
expectation values `⟨O⟩` are identically invariant! -/
theorem foliation_bijection_full_statistical_invariance
    {P₁ P₂ Ω₁ Ω₂ : Type*} [Fintype P₁] [Fintype P₂] [Fintype Ω₁] [Fintype Ω₂]
    (σ_P : P₁ ≃ P₂) (σ_Ω : Ω₁ ≃ Ω₂) (b : ℝ) (φ : P₂ → ℝ) (S O : Ω₂ → ℝ) :
    totalWilsonAction b (φ ∘ σ_P) = totalWilsonAction b φ ∧
      ensemblePartition (S ∘ σ_Ω) = ensemblePartition S ∧
      -Real.log (ensemblePartition (S ∘ σ_Ω)) = -Real.log (ensemblePartition S) ∧
      ensembleExpect (S ∘ σ_Ω) (O ∘ σ_Ω) = ensembleExpect S O := by
  refine ⟨totalWilsonAction_reindex_invariant σ_P b φ,
    ensemblePartition_reindex_invariant σ_Ω S, ?_,
    ensembleExpect_reindex_invariant σ_Ω S O⟩
  rw [ensemblePartition_reindex_invariant σ_Ω S]

end BijectiveFoliationReindexing

/-! ### 2C. Coarse-Graining / Computationally Bounded Observer Contraction Bounds (`APE` / `Swendsen` Blocking) -/

section CoarseGrainingContraction

/-- Unit-circle `U(1)` phase `e^{i θ} = exp(I * θ)`. -/
def unitCirclePhase (θ : ℝ) : ℂ :=
  Complex.exp (Complex.I * (θ : ℂ))

/-- Convex probability average of unit-circle `U(1)` phases `∑ i, p_i * exp(I * θ_i)` modeling
APE smearing / Swendsen coarse-graining of link or plaquette phases. -/
def convexPhaseAvg {ι : Type*} [Fintype ι] (p θ : ι → ℝ) : ℂ :=
  ∑ i : ι, (p i : ℂ) * unitCirclePhase (θ i)

/-- Convex probability average of real plaquette cosines `∑ i, p_i * cos θ_i`. -/
def convexCosAvg {ι : Type*} [Fintype ι] (p θ : ι → ℝ) : ℝ :=
  ∑ i : ι, p i * Real.cos (θ i)

/-- Exact unit modulus `‖exp(I * θ)‖ = 1` and `normSq (exp(I * θ)) = 1`. -/
theorem unitCirclePhase_norm_and_normSq (θ : ℝ) :
    ‖unitCirclePhase θ‖ = 1 ∧ Complex.normSq (unitCirclePhase θ) = 1 := by
  have hn : ‖unitCirclePhase θ‖ = 1 := by
    unfold unitCirclePhase
    rw [mul_comm]
    exact Complex.norm_exp_ofReal_mul_I θ
  exact ⟨hn, by rw [Complex.normSq_eq_norm_sq, hn]; norm_num⟩

/-- Exact real and imaginary parts of `unitCirclePhase θ`: `cos θ` and `sin θ`. -/
theorem unitCirclePhase_re_im (θ : ℝ) :
    (unitCirclePhase θ).re = Real.cos θ ∧ (unitCirclePhase θ).im = Real.sin θ := by
  unfold unitCirclePhase
  rw [mul_comm]
  exact ⟨Complex.exp_ofReal_mul_I_re θ, Complex.exp_ofReal_mul_I_im θ⟩

/-- Exact real-part identity `convexCosAvg p θ = (convexPhaseAvg p θ).re`. -/
theorem convexCosAvg_eq_re_convexPhaseAvg {ι : Type*} [Fintype ι] (p θ : ι → ℝ) :
    convexCosAvg p θ = (convexPhaseAvg p θ).re := by
  unfold convexCosAvg convexPhaseAvg
  rw [Complex.re_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero,
    (unitCirclePhase_re_im (θ i)).1]

/-- **Exact Pairwise Unit-Circle Variance Deficit Identity**:
for ANY weights `p` with `∑ i, p i = 1` and ANY phases `θ : ι → ℝ`,
`1 - Complex.normSq (convexPhaseAvg p θ) = (1 / 2) * ∑_i ∑_j p_i p_j ‖e^{i θ_i} - e^{i θ_j}‖²`! -/
theorem convexPhaseAvg_normSq_deficit_exact {ι : Type*} [Fintype ι] {p θ : ι → ℝ}
    (hsum : ∑ i : ι, p i = 1) :
    1 - Complex.normSq (convexPhaseAvg p θ) =
      (1 / 2 : ℝ) * ∑ i : ι, ∑ j : ι,
        p i * p j * Complex.normSq (unitCirclePhase (θ i) - unitCirclePhase (θ j)) := by
  have hdiff : ∀ i j : ι,
      Complex.normSq (unitCirclePhase (θ i) - unitCirclePhase (θ j)) =
        2 - 2 * ((unitCirclePhase (θ i)).re * (unitCirclePhase (θ j)).re +
          (unitCirclePhase (θ i)).im * (unitCirclePhase (θ j)).im) := by
    intro i j
    have hi : (unitCirclePhase (θ i)).re ^ 2 + (unitCirclePhase (θ i)).im ^ 2 = 1 := by
      have h := (unitCirclePhase_norm_and_normSq (θ i)).2
      rw [Complex.normSq_apply] at h; linarith
    have hj : (unitCirclePhase (θ j)).re ^ 2 + (unitCirclePhase (θ j)).im ^ 2 = 1 := by
      have h := (unitCirclePhase_norm_and_normSq (θ j)).2
      rw [Complex.normSq_apply] at h; linarith
    rw [Complex.normSq_apply, Complex.sub_re, Complex.sub_im]
    linarith
  have hre : (convexPhaseAvg p θ).re = ∑ i : ι, p i * (unitCirclePhase (θ i)).re := by
    unfold convexPhaseAvg
    rw [Complex.re_sum]
    apply Finset.sum_congr rfl
    intro i _
    simp [Complex.mul_re]
  have him : (convexPhaseAvg p θ).im = ∑ i : ι, p i * (unitCirclePhase (θ i)).im := by
    unfold convexPhaseAvg
    rw [Complex.im_sum]
    apply Finset.sum_congr rfl
    intro i _
    simp [Complex.mul_im]
  have hrhs :
      ∑ i : ι, ∑ j : ι,
          p i * p j * Complex.normSq (unitCirclePhase (θ i) - unitCirclePhase (θ j)) =
        2 * (∑ i : ι, p i) * (∑ j : ι, p j) -
          2 * ((∑ i : ι, p i * (unitCirclePhase (θ i)).re) *
              (∑ j : ι, p j * (unitCirclePhase (θ j)).re) +
            (∑ i : ι, p i * (unitCirclePhase (θ i)).im) *
              (∑ j : ι, p j * (unitCirclePhase (θ j)).im)) := by
    simp_rw [hdiff]
    have hsplit : ∀ i j : ι,
        p i * p j * (2 - 2 * ((unitCirclePhase (θ i)).re * (unitCirclePhase (θ j)).re +
          (unitCirclePhase (θ i)).im * (unitCirclePhase (θ j)).im)) =
          2 * (p i * p j) -
            (2 * ((p i * (unitCirclePhase (θ i)).re) * (p j * (unitCirclePhase (θ j)).re)) +
             2 * ((p i * (unitCirclePhase (θ i)).im) * (p j * (unitCirclePhase (θ j)).im))) := by
      intro i j; ring
    simp_rw [hsplit, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul]
    ring
  rw [hrhs, hsum, Complex.normSq_apply, hre, him]
  ring

/-- **Unit-Circle Convex-Average Contraction Bound (`APE / Swendsen Blocking`)**:
for EVERY finite probability distribution (`p_i ≥ 0, ∑ p_i = 1`) and ANY phases `θ : ι → ℝ`,
`‖∑ p_i exp(I * θ_i)‖ ≤ 1`! -/
theorem convexPhaseAvg_norm_le_one {ι : Type*} [Fintype ι] {p θ : ι → ℝ}
    (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i : ι, p i = 1) :
    ‖convexPhaseAvg p θ‖ ≤ 1 := by
  have hdef := convexPhaseAvg_normSq_deficit_exact (θ := θ) hsum
  have hnn : 0 ≤ 1 - Complex.normSq (convexPhaseAvg p θ) := by
    rw [hdef]
    refine mul_nonneg (by norm_num) (Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => ?_)
    exact mul_nonneg (mul_nonneg (hp i) (hp j)) (Complex.normSq_nonneg _)
  rw [Complex.normSq_eq_norm_sq] at hnn
  nlinarith [norm_nonneg (convexPhaseAvg p θ)]

/-- **Exact Equality Characterization of Unit-Circle Contraction**:
`‖∑ p_i exp(I * θ_i)‖ = 1` IF AND ONLY IF all active phases (`p_i > 0, p_j > 0`) agree on the
unit circle (`exp(I * θ_i) = exp(I * θ_j)`)! -/
theorem convexPhaseAvg_norm_eq_one_iff {ι : Type*} [Fintype ι] {p θ : ι → ℝ}
    (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i : ι, p i = 1) :
    ‖convexPhaseAvg p θ‖ = 1 ↔
      ∀ i j : ι, 0 < p i → 0 < p j → unitCirclePhase (θ i) = unitCirclePhase (θ j) := by
  have hdef := convexPhaseAvg_normSq_deficit_exact (θ := θ) hsum
  have hnn_term : ∀ i j : ι,
      0 ≤ p i * p j * Complex.normSq (unitCirclePhase (θ i) - unitCirclePhase (θ j)) :=
    fun i j => mul_nonneg (mul_nonneg (hp i) (hp j)) (Complex.normSq_nonneg _)
  constructor
  · intro h1 i j hpi hpj
    have hzero_def : 1 - Complex.normSq (convexPhaseAvg p θ) = 0 := by
      rw [Complex.normSq_eq_norm_sq, h1]; norm_num
    rw [hzero_def] at hdef
    have hsum0 : ∑ a : ι, ∑ b : ι,
        p a * p b * Complex.normSq (unitCirclePhase (θ a) - unitCirclePhase (θ b)) = 0 := by
      linarith
    have hi0 : ∑ b : ι,
        p i * p b * Complex.normSq (unitCirclePhase (θ i) - unitCirclePhase (θ b)) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun a _ =>
        Finset.sum_nonneg fun b _ => hnn_term a b).mp hsum0 i (Finset.mem_univ i)
    have hij0 : p i * p j * Complex.normSq (unitCirclePhase (θ i) - unitCirclePhase (θ j)) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun b _ => hnn_term i b).mp hi0 j (Finset.mem_univ j)
    have hns0 : Complex.normSq (unitCirclePhase (θ i) - unitCirclePhase (θ j)) = 0 :=
      (mul_eq_zero.mp hij0).resolve_left (mul_pos hpi hpj).ne'
    exact sub_eq_zero.mp (Complex.normSq_eq_zero.mp hns0)
  · intro hall
    have hsum0 : ∑ i : ι, ∑ j : ι,
        p i * p j * Complex.normSq (unitCirclePhase (θ i) - unitCirclePhase (θ j)) = 0 := by
      apply Finset.sum_eq_zero; intro i _
      apply Finset.sum_eq_zero; intro j _
      rcases eq_or_lt_of_le (hp i) with hi0 | hpi
      · rw [← hi0]; ring
      · rcases eq_or_lt_of_le (hp j) with hj0 | hpj
        · rw [← hj0]; ring
        · rw [hall i j hpi hpj, sub_self, map_zero, mul_zero]
    rw [hsum0, mul_zero] at hdef
    have hns1 : ‖convexPhaseAvg p θ‖ ^ 2 = 1 := by
      rw [← Complex.normSq_eq_norm_sq]; linarith
    nlinarith [norm_nonneg (convexPhaseAvg p θ)]

/-- **Strict Contraction Under Phase Dispersion**:
whenever any two active weights (`p_i > 0, p_j > 0`) carry distinct phases
`exp(I * θ_i) ≠ exp(I * θ_j)`, coarse-graining strictly contracts the modulus: `‖∑ p_i e^{i θ_i}‖ < 1`! -/
theorem convexPhaseAvg_norm_lt_one_of_disagree {ι : Type*} [Fintype ι] {p θ : ι → ℝ}
    (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i : ι, p i = 1)
    (hdis : ∃ i j : ι, 0 < p i ∧ 0 < p j ∧ unitCirclePhase (θ i) ≠ unitCirclePhase (θ j)) :
    ‖convexPhaseAvg p θ‖ < 1 := by
  have hle := convexPhaseAvg_norm_le_one (θ := θ) hp hsum
  refine lt_of_le_of_ne hle fun heq => ?_
  rcases hdis with ⟨i, j, hpi, hpj, hne⟩
  exact hne ((convexPhaseAvg_norm_eq_one_iff hp hsum).mp heq i j hpi hpj)

/-- **Cosine Coarse-Graining Bound (`|∑ p_i cos θ_i| ≤ ‖∑ p_i e^{i θ_i}‖ ≤ 1`)**:
for any finite probability weights `p_i ≥ 0, ∑ p_i = 1`, `|convexCosAvg p θ| ≤ 1`! -/
theorem convexCosAvg_abs_le_one {ι : Type*} [Fintype ι] {p θ : ι → ℝ}
    (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i : ι, p i = 1) :
    |convexCosAvg p θ| ≤ ‖convexPhaseAvg p θ‖ ∧ |convexCosAvg p θ| ≤ 1 := by
  have hre : |convexCosAvg p θ| ≤ ‖convexPhaseAvg p θ‖ := by
    rw [convexCosAvg_eq_re_convexPhaseAvg]
    exact Complex.abs_re_le_norm (convexPhaseAvg p θ)
  exact ⟨hre, le_trans hre (convexPhaseAvg_norm_le_one hp hsum)⟩

end CoarseGrainingContraction

/-! ### 2D. Area-Law vs. Perimeter-Law Observer-Scale Dichotomy (`b × b` Blocking & Creutz Ratios) -/

section AreaVsPerimeterObserverDichotomy

/-- Confining area-law `b × b` Wilson loop expectation `W_area(σ, b) = exp(-σ * b²)`. -/
def wilsonArea (σ b : ℝ) : ℝ :=
  Real.exp (-(σ * b ^ 2))

/-- Deconfined perimeter / Coulomb-law `b × b` Wilson loop expectation
`W_perim(c, b) = exp(-4 * c * b)`. -/
def wilsonPerim (c b : ℝ) : ℝ :=
  Real.exp (-(4 * c * b))

/-- Mixed area + perimeter `b × b` Wilson loop `W_mixed(σ, c, b) = exp(-(σ b² + 4 c b))`. -/
def wilsonMixed (σ c b : ℝ) : ℝ :=
  Real.exp (-(σ * b ^ 2 + 4 * c * b))

/-- Scale-`b` square-loop Creutz ratio extracting the string tension via discrete second log
difference: `creutzRatio W b = -(1 / 2) * log((W (b + 1) * W (b - 1)) / (W b)²)`! -/
def creutzRatio (W : ℝ → ℝ) (b : ℝ) : ℝ :=
  -(1 / 2 : ℝ) * Real.log ((W (b + 1) * W (b - 1)) / (W b) ^ 2)

/-- General rectangular `(R, T)` lattice Creutz ratio
`χ(R, T) = -log((W R T * W (R - 1) (T - 1)) / (W R (T - 1) * W (R - 1) T))`. -/
def creutzRatioRect (W : ℝ → ℝ → ℝ) (R T : ℝ) : ℝ :=
  -Real.log ((W R T * W (R - 1) (T - 1)) / (W R (T - 1) * W (R - 1) T))

/-- Positivity and unit upper bound of `wilsonArea σ b` for all `σ ≥ 0`. -/
theorem wilsonArea_pos_and_le_one {σ : ℝ} (hσ : 0 ≤ σ) (b : ℝ) :
    0 < wilsonArea σ b ∧ wilsonArea σ b ≤ 1 := by
  unfold wilsonArea
  exact ⟨Real.exp_pos _, Real.exp_le_one_iff.mpr (by nlinarith [sq_nonneg b])⟩

/-- Positivity and unit upper bound of `wilsonPerim c b` for all `c ≥ 0, b ≥ 0`. -/
theorem wilsonPerim_pos_and_le_one {c b : ℝ} (hc : 0 ≤ c) (hb : 0 ≤ b) :
    0 < wilsonPerim c b ∧ wilsonPerim c b ≤ 1 := by
  unfold wilsonPerim
  exact ⟨Real.exp_pos _, Real.exp_le_one_iff.mpr (by nlinarith)⟩

/-- **Exact Creutz-Ratio Recovery for Area Law (`creutzRatio (wilsonArea σ) b = σ`)**:
for EVERY string tension `σ : ℝ` and EVERY blocking scale `b : ℝ`, the Creutz ratio extracts the
exact scale-independent area-law string tension `σ`! -/
theorem creutzRatio_wilsonArea (σ b : ℝ) :
    creutzRatio (wilsonArea σ) b = σ := by
  unfold creutzRatio wilsonArea
  rw [← Real.exp_add, ← Real.exp_nat_mul, ← Real.exp_sub, Real.log_exp]
  push_cast
  ring

/-- **Exact Vanishing of the Creutz Ratio in Pure Perimeter / Coulomb Law (`creutzRatio (wilsonPerim c) b = 0`)**:
for EVERY perimeter self-energy `c : ℝ` and EVERY blocking scale `b : ℝ`,
`creutzRatio (wilsonPerim c) b = 0` identically! -/
theorem creutzRatio_wilsonPerim (c b : ℝ) :
    creutzRatio (wilsonPerim c) b = 0 := by
  unfold creutzRatio wilsonPerim
  rw [← Real.exp_add, ← Real.exp_nat_mul, ← Real.exp_sub, Real.log_exp]
  push_cast
  ring

/-- **Exact Perimeter Cancellation in Mixed Area + Perimeter Loops**:
`creutzRatio (wilsonMixed σ c) b = σ` for ALL `σ, c, b : ℝ` (canceling the perimeter term `4 c b`
identically)! -/
theorem creutzRatio_wilsonMixed (σ c b : ℝ) :
    creutzRatio (wilsonMixed σ c) b = σ := by
  unfold creutzRatio wilsonMixed
  rw [← Real.exp_add, ← Real.exp_nat_mul, ← Real.exp_sub, Real.log_exp]
  push_cast
  ring

/-- Exact multiplicative wavefunction / corner-renormalization invariance of `creutzRatio`:
multiplying `W` by any constant `A > 0` leaves `creutzRatio` strictly unchanged! -/
theorem creutzRatio_const_mul_invariant {W : ℝ → ℝ} {A : ℝ} (hA : 0 < A) (b : ℝ) :
    creutzRatio (fun x => A * W x) b = creutzRatio W b := by
  unfold creutzRatio
  congr 2
  have hA2 : A ^ 2 ≠ 0 := pow_ne_zero 2 hA.ne'
  rw [mul_pow]
  have hnum : (A * W (b + 1)) * (A * W (b - 1)) = A ^ 2 * (W (b + 1) * W (b - 1)) := by ring
  rw [hnum, mul_div_mul_left _ _ hA2]

/-- **Exact Rectangular Creutz-Ratio Recovery (`Area = σ` vs. `Perimeter = 0`)**:
for arbitrary rectangular `R × T` loops, `creutzRatioRect` recovers `σ` on `exp(-σ R T)` and `0`
on `exp(-2 c (R + T))` identically! -/
theorem creutzRatioRect_area_and_perim (σ c R T : ℝ) :
    creutzRatioRect (fun r t => Real.exp (-(σ * r * t))) R T = σ ∧
      creutzRatioRect (fun r t => Real.exp (-(2 * c * (r + t)))) R T = 0 := by
  unfold creutzRatioRect
  constructor <;> rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_sub, Real.log_exp] <;> ring

/-- Exact closed-form area-to-perimeter ratio:
`wilsonArea σ b / wilsonPerim c b = exp(-b * (σ * b - 4 * c))`. -/
theorem wilsonArea_div_wilsonPerim_eq (σ c b : ℝ) :
    wilsonArea σ b / wilsonPerim c b = Real.exp (-(b * (σ * b - 4 * c))) := by
  unfold wilsonArea wilsonPerim
  rw [← Real.exp_sub]
  congr 1
  ring

/-- **Strict Monotone Ratio Collapse Above the Crossover Scale (`b ≥ 2 c / σ`)**:
for `σ > 0` and any `2 * c / σ ≤ b₁ < b₂`,
`wilsonArea σ b₂ / wilsonPerim c b₂ < wilsonArea σ b₁ / wilsonPerim c b₁` strictly! -/
theorem wilsonArea_div_wilsonPerim_strictAnti {σ c b₁ b₂ : ℝ} (hσ : 0 < σ)
    (h1 : 2 * c / σ ≤ b₁) (hlt : b₁ < b₂) :
    wilsonArea σ b₂ / wilsonPerim c b₂ < wilsonArea σ b₁ / wilsonPerim c b₁ := by
  rw [wilsonArea_div_wilsonPerim_eq, wilsonArea_div_wilsonPerim_eq]
  apply Real.exp_strictMono
  have h2c : 2 * c ≤ σ * b₁ := by
    have := mul_le_mul_of_nonneg_left h1 hσ.le
    rwa [mul_div_cancel₀ _ hσ.ne'] at this
  have hdiff : -(b₁ * (σ * b₁ - 4 * c)) - -(b₂ * (σ * b₂ - 4 * c)) =
      (b₂ - b₁) * (σ * (b₁ + b₂) - 4 * c) := by ring
  have hpos : 0 < (b₂ - b₁) * (σ * (b₁ + b₂) - 4 * c) :=
    mul_pos (by linarith) (by nlinarith)
  linarith

/-- Strict area-law dominance over perimeter law for all blocking scales `b > max 0 (4 c / σ)`. -/
theorem wilsonArea_lt_wilsonPerim_above_scale {σ c b : ℝ} (hσ : 0 < σ)
    (hb0 : 0 < b) (hb : 4 * c / σ < b) :
    wilsonArea σ b < wilsonPerim c b := by
  unfold wilsonArea wilsonPerim
  apply Real.exp_strictMono
  have h1 : 4 * c < σ * b := by
    have := mul_lt_mul_of_pos_left hb hσ
    rwa [mul_div_cancel₀ _ hσ.ne'] at this
  nlinarith

/-- **Exact Asymptotic Ratio Collapse (`wilsonArea σ b / wilsonPerim c b → 0` as `b → +∞`)**:
for EVERY positive string tension `σ > 0` and EVERY perimeter constant `c : ℝ`, the confining
area-law loop vanishes super-exponentially relative to the perimeter-law loop as blocking scale
`b → +∞`! -/
theorem wilsonArea_div_wilsonPerim_tendsto_zero {σ c : ℝ} (hσ : 0 < σ) :
    Filter.Tendsto (fun b : ℝ => wilsonArea σ b / wilsonPerim c b) Filter.atTop (nhds 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  set b₀ : ℝ := max (4 * c / σ + 1) (max 1 (Real.log (1 / ε) / σ + 1))
  refine ⟨b₀, fun b hb => ?_⟩
  have hpos : 0 < wilsonArea σ b / wilsonPerim c b :=
    div_pos (Real.exp_pos _) (Real.exp_pos _)
  rw [Real.dist_eq, sub_zero, abs_of_pos hpos, wilsonArea_div_wilsonPerim_eq]
  have hb_ge1 : 1 ≤ b := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hb
  have hb_ge_cross : 4 * c / σ + 1 ≤ b := le_trans (le_max_left _ _) hb
  have hb_ge_log : Real.log (1 / ε) / σ + 1 ≤ b :=
    le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hb
  have hlin : 4 * c + σ ≤ σ * b := by
    have := mul_le_mul_of_nonneg_left hb_ge_cross hσ.le
    have hrew : σ * (4 * c / σ + 1) = 4 * c + σ := by field_simp [hσ.ne']
    linarith
  have hlog_lt : Real.log (1 / ε) < σ * b := by
    have := mul_le_mul_of_nonneg_left hb_ge_log hσ.le
    have hrew : σ * (Real.log (1 / ε) / σ + 1) = Real.log (1 / ε) + σ := by field_simp [hσ.ne']
    linarith
  have hexp_arg : -(b * (σ * b - 4 * c)) < -Real.log (1 / ε) := by
    have h1 : σ * b ≤ b * (σ * b - 4 * c) := by nlinarith
    linarith
  calc
    Real.exp (-(b * (σ * b - 4 * c))) < Real.exp (-Real.log (1 / ε)) :=
      Real.exp_strictMono hexp_arg
    _ = (Real.exp (Real.log (1 / ε)))⁻¹ := Real.exp_neg _
    _ = (1 / ε)⁻¹ := by rw [Real.exp_log (div_pos one_pos hε)]
    _ = ε := by field_simp [hε.ne']

/-- **Scale-Dependent Effective Action Away from a Fixed Point (`N04` Observer-Scale Corollary)**:
whenever `σ > 0`, coarse-graining observers at distinct blocking scales `0 ≤ b₁ < b₂` measure
strictly decreasing loop expectations `wilsonArea σ b₂ < wilsonArea σ b₁` and strictly increasing
effective log-actions `-log(wilsonArea σ b₁) < -log(wilsonArea σ b₂)`! -/
theorem wilsonArea_observer_scale_dependence {σ b₁ b₂ : ℝ} (hσ : 0 < σ)
    (h1 : 0 ≤ b₁) (hlt : b₁ < b₂) :
    wilsonArea σ b₂ < wilsonArea σ b₁ ∧
      -Real.log (wilsonArea σ b₁) < -Real.log (wilsonArea σ b₂) := by
  have hsq : b₁ ^ 2 < b₂ ^ 2 := by nlinarith
  unfold wilsonArea
  refine ⟨Real.exp_strictMono (by nlinarith), ?_⟩
  rw [Real.log_exp, Real.log_exp]
  nlinarith

end AreaVsPerimeterObserverDichotomy

end Pillar2FoliationInvarianceAndCoarseGraining

/-! ## Pillar 3 (`N01b`): Weak-Coupling GUT-Ratio Probe Asymptotics & Co-Evolving Ratio Bounds -/

section Pillar3WeakCouplingGUTProbeAsymptotics

/-- GUT-probed inverse-squared `U(1)_Y` coupling `I_Y(b_0) = I_Y + (5 / 3) * b_0`. -/
def probedGY (I_Y b0 : ℝ) : ℝ :=
  I_Y + (5 / 3 : ℝ) * b0

/-- GUT-probed inverse-squared `SU(2)_L` coupling `I_2(b_0) = I_2 + b_0`. -/
def probedG2 (I_2 b0 : ℝ) : ℝ :=
  I_2 + b0

/-- GUT-probed inverse-squared `SU(3)_c` coupling `I_3(b_0) = I_3 + b_0`. -/
def probedG3 (I_3 b0 : ℝ) : ℝ :=
  I_3 + b0

/-- GUT-probed electroweak mixing parameter
`probedSin2 I_Y I_2 b0 = sin2ThetaWFromInv (probedGY I_Y b0) (probedG2 I_2 b0)`. -/
def probedSin2 (I_Y I_2 b0 : ℝ) : ℝ :=
  sin2ThetaWFromInv (probedGY I_Y b0) (probedG2 I_2 b0)

/-- GUT-probed complementary electroweak mixing parameter
`probedCos2 I_Y I_2 b0 = cos2ThetaWFromInv (probedGY I_Y b0) (probedG2 I_2 b0)`. -/
def probedCos2 (I_Y I_2 b0 : ℝ) : ℝ :=
  cos2ThetaWFromInv (probedGY I_Y b0) (probedG2 I_2 b0)

/-- GUT-probed strong-to-weak squared coupling ratio
`probedG32 I_2 I_3 b0 = g3OverG2SqFromInv (probedG2 I_2 b0) (probedG3 I_3 b0)`. -/
def probedG32 (I_2 I_3 b0 : ℝ) : ℝ :=
  g3OverG2SqFromInv (probedG2 I_2 b0) (probedG3 I_3 b0)

/-- GUT-probed inverse electromagnetic fine-structure constant
`α_EM⁻¹(b_0) = 4 π (probedGY I_Y b0 + probedG2 I_2 b0)`. -/
def probedInvAlphaEM (I_Y I_2 b0 : ℝ) : ℝ :=
  invAlphaEMFromInv (probedGY I_Y b0) (probedG2 I_2 b0)

/-- Exact zero-probe evaluations recovering the bare `NormalizationBounds` ratios and `α_EM⁻¹`. -/
theorem probed_at_zero (I_Y I_2 I_3 : ℝ) :
    probedSin2 I_Y I_2 0 = sin2ThetaWFromInv I_Y I_2 ∧
      probedCos2 I_Y I_2 0 = cos2ThetaWFromInv I_Y I_2 ∧
      probedG32 I_2 I_3 0 = g3OverG2SqFromInv I_2 I_3 ∧
      probedInvAlphaEM I_Y I_2 0 = invAlphaEMFromInv I_Y I_2 := by
  unfold probedSin2 probedCos2 probedG32 probedInvAlphaEM probedGY probedG2 probedG3
  simp

/-- Exact electroweak sum and affine `α_EM⁻¹` growth law under GUT probing:
`probedGY + probedG2 = I_Y + I_2 + (8/3) b0` and
`probedInvAlphaEM = invAlphaEMFromInv I_Y I_2 + (32 π / 3) b0`. -/
theorem probed_ew_sum_and_invAlphaEM (I_Y I_2 b0 : ℝ) :
    probedGY I_Y b0 + probedG2 I_2 b0 = I_Y + I_2 + (8 / 3 : ℝ) * b0 ∧
      probedInvAlphaEM I_Y I_2 b0 =
        invAlphaEMFromInv I_Y I_2 + (32 * Real.pi / 3 : ℝ) * b0 := by
  unfold probedInvAlphaEM invAlphaEMFromInv probedGY probedG2
  exact ⟨by ring, by ring⟩

/-- Strict positivity and unit-interval normalization of probed couplings whenever
`I_Y > 0, I_2 > 0, I_3 > 0, b0 ≥ 0`. -/
theorem probed_pos_and_normalization {I_Y I_2 I_3 b0 : ℝ}
    (hY : 0 < I_Y) (h2 : 0 < I_2) (h3 : 0 < I_3) (hb : 0 ≤ b0) :
    0 < probedGY I_Y b0 ∧ 0 < probedG2 I_2 b0 ∧ 0 < probedG3 I_3 b0 ∧
      0 < I_Y + I_2 + (8 / 3 : ℝ) * b0 ∧
      probedSin2 I_Y I_2 b0 + probedCos2 I_Y I_2 b0 = 1 := by
  have hGY : 0 < probedGY I_Y b0 := by unfold probedGY; linarith
  have hG2 : 0 < probedG2 I_2 b0 := by unfold probedG2; linarith
  have hG3 : 0 < probedG3 I_3 b0 := by unfold probedG3; linarith
  have hden : 0 < I_Y + I_2 + (8 / 3 : ℝ) * b0 := by linarith
  refine ⟨hGY, hG2, hG3, hden, ?_⟩
  unfold probedSin2 probedCos2 sin2ThetaWFromInv cos2ThetaWFromInv
  rw [(probed_ew_sum_and_invAlphaEM I_Y I_2 b0).1, ← add_div, add_comm]
  rw [← (probed_ew_sum_and_invAlphaEM I_Y I_2 b0).1]
  have hsum : 0 < probedGY I_Y b0 + probedG2 I_2 b0 := add_pos hGY hG2
  exact div_self hsum.ne'

/-- **Exact Closed-Form Electroweak Deviation Identity (`N01b`)**:
`probedSin2 I_Y I_2 b0 - 3 / 8 = (5 * I_2 - 3 * I_Y) / (8 * (I_Y + I_2 + (8 / 3) * b0))`
whenever `I_Y + I_2 + (8 / 3) * b0 ≠ 0`! -/
theorem probedSin2_sub_three_eighths_exact {I_Y I_2 b0 : ℝ}
    (hden : I_Y + I_2 + (8 / 3 : ℝ) * b0 ≠ 0) :
    probedSin2 I_Y I_2 b0 - 3 / 8 =
      (5 * I_2 - 3 * I_Y) / (8 * (I_Y + I_2 + (8 / 3 : ℝ) * b0)) := by
  unfold probedSin2 sin2ThetaWFromInv probedGY probedG2
  have hsum : I_Y + (5 / 3 : ℝ) * b0 + (I_2 + b0) = I_Y + I_2 + (8 / 3 : ℝ) * b0 := by ring
  have h8den : 8 * (I_Y + I_2 + (8 / 3 : ℝ) * b0) ≠ 0 := mul_ne_zero (by norm_num) hden
  rw [hsum, div_sub_div _ _ hden (by norm_num : (8 : ℝ) ≠ 0),
    div_eq_div_iff (mul_ne_zero hden (by norm_num)) h8den]
  ring

/-- **Exact Closed-Form Strong-to-Weak Deviation Identity (`N01b`)**:
`probedG32 I_2 I_3 b0 - 1 = (I_2 - I_3) / (I_3 + b0)` whenever `I_3 + b0 ≠ 0`! -/
theorem probedG32_sub_one_exact {I_2 I_3 b0 : ℝ} (hden : I_3 + b0 ≠ 0) :
    probedG32 I_2 I_3 b0 - 1 = (I_2 - I_3) / (I_3 + b0) := by
  unfold probedG32 g3OverG2SqFromInv probedG2 probedG3
  field_simp [hden]
  ring

/-- Exact complementary cosine deviation:
`probedCos2 I_Y I_2 b0 - 5 / 8 = -(5 * I_2 - 3 * I_Y) / (8 * (I_Y + I_2 + (8 / 3) * b0))`. -/
theorem probedCos2_sub_five_eighths_exact {I_Y I_2 b0 : ℝ}
    (hden : I_Y + I_2 + (8 / 3 : ℝ) * b0 ≠ 0) :
    probedCos2 I_Y I_2 b0 - 5 / 8 =
      -(5 * I_2 - 3 * I_Y) / (8 * (I_Y + I_2 + (8 / 3 : ℝ) * b0)) := by
  unfold probedCos2 cos2ThetaWFromInv probedGY probedG2
  have hsum : I_Y + (5 / 3 : ℝ) * b0 + (I_2 + b0) = I_Y + I_2 + (8 / 3 : ℝ) * b0 := by ring
  have h8den : 8 * (I_Y + I_2 + (8 / 3 : ℝ) * b0) ≠ 0 := mul_ne_zero (by norm_num) hden
  rw [hsum, div_sub_div _ _ hden (by norm_num : (8 : ℝ) ≠ 0),
    div_eq_div_iff (mul_ne_zero hden (by norm_num)) h8den]
  ring

/-- **Exact Strict Sign Preservation for `probedSin2` (`N01b`)**:
whenever `0 < I_Y + I_2 + (8 / 3) * b0`,
- `5 * I_2 < 3 * I_Y ↔ probedSin2 I_Y I_2 b0 < 3 / 8`
- `5 * I_2 = 3 * I_Y ↔ probedSin2 I_Y I_2 b0 = 3 / 8`
- `3 * I_Y < 5 * I_2 ↔ 3 / 8 < probedSin2 I_Y I_2 b0`! -/
theorem probedSin2_sign_preservation {I_Y I_2 b0 : ℝ}
    (hden : 0 < I_Y + I_2 + (8 / 3 : ℝ) * b0) :
    (5 * I_2 < 3 * I_Y ↔ probedSin2 I_Y I_2 b0 < 3 / 8) ∧
      (5 * I_2 = 3 * I_Y ↔ probedSin2 I_Y I_2 b0 = 3 / 8) ∧
      (3 * I_Y < 5 * I_2 ↔ 3 / 8 < probedSin2 I_Y I_2 b0) := by
  have h8 : 0 < 8 * (I_Y + I_2 + (8 / 3 : ℝ) * b0) := by linarith
  have hex := probedSin2_sub_three_eighths_exact hden.ne'
  refine ⟨?_, ?_, ?_⟩
  · conv_rhs => rw [← sub_neg, hex, div_neg_iff]
    constructor
    · intro hlt; exact Or.inr ⟨by linarith, h8⟩
    · rintro (⟨_, hbad⟩ | ⟨hneg, _⟩) <;> linarith
  · conv_rhs => rw [← sub_eq_zero, hex, div_eq_zero_iff]
    constructor
    · intro heq; exact Or.inl (by linarith)
    · intro h; linarith [h.resolve_right h8.ne']
  · conv_rhs => rw [← sub_pos, hex, div_pos_iff]
    constructor
    · intro hgt; exact Or.inl ⟨by linarith, h8⟩
    · rintro (⟨hpos, _⟩ | ⟨_, hbad⟩) <;> linarith

/-- **Exact Strict Sign Preservation for `probedG32` (`N01b`)**:
whenever `0 < I_3 + b0`,
- `I_2 < I_3 ↔ probedG32 I_2 I_3 b0 < 1`
- `I_2 = I_3 ↔ probedG32 I_2 I_3 b0 = 1`
- `I_3 < I_2 ↔ 1 < probedG32 I_2 I_3 b0`! -/
theorem probedG32_sign_preservation {I_2 I_3 b0 : ℝ} (hden : 0 < I_3 + b0) :
    (I_2 < I_3 ↔ probedG32 I_2 I_3 b0 < 1) ∧
      (I_2 = I_3 ↔ probedG32 I_2 I_3 b0 = 1) ∧
      (I_3 < I_2 ↔ 1 < probedG32 I_2 I_3 b0) := by
  have hex := probedG32_sub_one_exact (I_2 := I_2) hden.ne'
  refine ⟨?_, ?_, ?_⟩
  · conv_rhs => rw [← sub_neg, hex, div_neg_iff]
    constructor
    · intro hlt; exact Or.inr ⟨by linarith, hden⟩
    · rintro (⟨_, hbad⟩ | ⟨hneg, _⟩) <;> linarith
  · conv_rhs => rw [← sub_eq_zero, hex, div_eq_zero_iff]
    constructor
    · intro heq; exact Or.inl (by linarith)
    · intro h; linarith [h.resolve_right hden.ne']
  · conv_rhs => rw [← sub_pos, hex, div_pos_iff]
    constructor
    · intro hgt; exact Or.inl ⟨by linarith, hden⟩
    · rintro (⟨hpos, _⟩ | ⟨_, hbad⟩) <;> linarith

/-- **Exact Probe-Invariant Sign Comparison with Bare Ratios (`b0 ≥ 0`)**:
for any positive bare couplings `(I_Y, I_2, I_3) > 0` and ANY probe strength `b0 ≥ 0`,
`probedSin2 < 3/8 ↔ bare sin²θ_W < 3/8` and `probedG32 < 1 ↔ bare g_3²/g_2² < 1`! -/
theorem probed_preserves_bare_sign {I_Y I_2 I_3 b0 : ℝ}
    (hY : 0 < I_Y) (h2 : 0 < I_2) (h3 : 0 < I_3) (hb : 0 ≤ b0) :
    (probedSin2 I_Y I_2 b0 < 3 / 8 ↔ sin2ThetaWFromInv I_Y I_2 < 3 / 8) ∧
      (probedG32 I_2 I_3 b0 < 1 ↔ g3OverG2SqFromInv I_2 I_3 < 1) := by
  have h1 := (probedSin2_sign_preservation (I_Y := I_Y) (I_2 := I_2) (b0 := b0) (by linarith)).1
  have h0 := (probedSin2_sign_preservation (I_Y := I_Y) (I_2 := I_2) (b0 := 0) (by linarith)).1
  have g1 := (probedG32_sign_preservation (I_2 := I_2) (I_3 := I_3) (b0 := b0) (by linarith)).1
  have g0 := (probedG32_sign_preservation (I_2 := I_2) (I_3 := I_3) (b0 := 0) (by linarith)).1
  rw [(probed_at_zero I_Y I_2 I_3).1] at h0
  rw [(probed_at_zero I_Y I_2 I_3).2.2.1] at g0
  exact ⟨h1.symm.trans h0, g1.symm.trans g0⟩

/-- **Exact Derivatives of `probedSin2` and `probedG32` with respect to `b0`**:
- `d(probedSin2)/db0 = -(5 I_2 - 3 I_Y) / (3 (I_Y + I_2 + (8/3) b0)²)`
- `d(probedG32)/db0 = -(I_2 - I_3) / (I_3 + b0)²`! -/
theorem probed_hasDerivAt {I_Y I_2 I_3 b0 : ℝ}
    (hEW : I_Y + I_2 + (8 / 3 : ℝ) * b0 ≠ 0) (h3 : I_3 + b0 ≠ 0) :
    HasDerivAt (probedSin2 I_Y I_2)
        (-(5 * I_2 - 3 * I_Y) / (3 * (I_Y + I_2 + (8 / 3 : ℝ) * b0) ^ 2)) b0 ∧
      HasDerivAt (probedG32 I_2 I_3)
        (-(I_2 - I_3) / (I_3 + b0) ^ 2) b0 := by
  constructor
  · have hnum : HasDerivAt (fun b : ℝ => I_2 + b) 1 b0 := by
      simpa using (hasDerivAt_id b0).const_add I_2
    have hden : HasDerivAt (fun b : ℝ => I_Y + I_2 + (8 / 3 : ℝ) * b) (8 / 3 : ℝ) b0 := by
      simpa using ((hasDerivAt_id b0).const_mul (8 / 3 : ℝ)).const_add (I_Y + I_2)
    have hrew : probedSin2 I_Y I_2 = fun b => (I_2 + b) / (I_Y + I_2 + (8 / 3 : ℝ) * b) := by
      ext b; unfold probedSin2 sin2ThetaWFromInv probedGY probedG2; congr 1; ring
    rw [hrew]
    convert hnum.div hden hEW using 1
    field_simp [hEW]
    ring
  · have hnum : HasDerivAt (fun b : ℝ => I_2 + b) 1 b0 := by
      simpa using (hasDerivAt_id b0).const_add I_2
    have hden : HasDerivAt (fun b : ℝ => I_3 + b) 1 b0 := by
      simpa using (hasDerivAt_id b0).const_add I_3
    have hrew : probedG32 I_2 I_3 = fun b => (I_2 + b) / (I_3 + b) := rfl
    rw [hrew]
    convert hnum.div hden h3 using 1
    field_simp [h3]
    ring

/-- **Exact Monotone Contraction of `|probedSin2 - 3 / 8|` in `b0`**:
for `0 < I_Y + I_2` and `0 ≤ b₁ < b₂`:
- non-increasing in general (`≤`), and
- STRICTLY decreasing (`<`) whenever `5 * I_2 ≠ 3 * I_Y`! -/
theorem probedSin2_abs_dev_strictAnti {I_Y I_2 b₁ b₂ : ℝ}
    (hsum : 0 < I_Y + I_2) (hb₁ : 0 ≤ b₁) (hlt : b₁ < b₂) :
    |probedSin2 I_Y I_2 b₂ - 3 / 8| ≤ |probedSin2 I_Y I_2 b₁ - 3 / 8| ∧
      (5 * I_2 ≠ 3 * I_Y →
        |probedSin2 I_Y I_2 b₂ - 3 / 8| < |probedSin2 I_Y I_2 b₁ - 3 / 8|) := by
  have hd1 : 0 < I_Y + I_2 + (8 / 3 : ℝ) * b₁ := by linarith
  have hd2 : 0 < I_Y + I_2 + (8 / 3 : ℝ) * b₂ := by linarith
  rw [probedSin2_sub_three_eighths_exact hd1.ne', probedSin2_sub_three_eighths_exact hd2.ne',
    abs_div, abs_div, abs_of_pos (by linarith : 0 < 8 * (I_Y + I_2 + (8 / 3 : ℝ) * b₁)),
    abs_of_pos (by linarith : 0 < 8 * (I_Y + I_2 + (8 / 3 : ℝ) * b₂))]
  have hlt_den : 8 * (I_Y + I_2 + (8 / 3 : ℝ) * b₁) < 8 * (I_Y + I_2 + (8 / 3 : ℝ) * b₂) := by
    linarith
  refine ⟨div_le_div_of_nonneg_left (abs_nonneg _) (by linarith) hlt_den.le, fun hne => ?_⟩
  exact div_lt_div_of_pos_left (abs_pos.mpr (sub_ne_zero.mpr hne)) (by linarith) hlt_den

/-- **Exact Monotone Contraction of `|probedG32 - 1|` in `b0`**:
for `0 < I_3` and `0 ≤ b₁ < b₂`:
- non-increasing in general (`≤`), and
- STRICTLY decreasing (`<`) whenever `I_2 ≠ I_3`! -/
theorem probedG32_abs_dev_strictAnti {I_2 I_3 b₁ b₂ : ℝ}
    (h3 : 0 < I_3) (hb₁ : 0 ≤ b₁) (hlt : b₁ < b₂) :
    |probedG32 I_2 I_3 b₂ - 1| ≤ |probedG32 I_2 I_3 b₁ - 1| ∧
      (I_2 ≠ I_3 → |probedG32 I_2 I_3 b₂ - 1| < |probedG32 I_2 I_3 b₁ - 1|) := by
  have hd1 : 0 < I_3 + b₁ := by linarith
  have hd2 : 0 < I_3 + b₂ := by linarith
  rw [probedG32_sub_one_exact hd1.ne', probedG32_sub_one_exact hd2.ne',
    abs_div, abs_div, abs_of_pos hd1, abs_of_pos hd2]
  have hlt_den : I_3 + b₁ < I_3 + b₂ := by linarith
  refine ⟨div_le_div_of_nonneg_left (abs_nonneg _) hd1 hlt_den.le, fun hne => ?_⟩
  exact div_lt_div_of_pos_left (abs_pos.mpr (sub_ne_zero.mpr hne)) hd1 hlt_den

/-- **Explicit `O(1 / b_0)` Upper Bounds for Both GUT-Ratio Deviations (`N01b`)**:
for ALL `I_Y > 0, I_2 > 0, I_3 > 0`, and `b_0 > 0`:
- `|probedSin2 I_Y I_2 b0 - 3 / 8| ≤ (3 * |5 * I_2 - 3 * I_Y|) / (64 * b0)` (strict `<` if `5 I_2 ≠ 3 I_Y`)
- `|probedG32 I_2 I_3 b0 - 1| ≤ |I_2 - I_3| / b0` (strict `<` if `I_2 ≠ I_3`)! -/
theorem probed_inv_b0_upper_bounds {I_Y I_2 I_3 b0 : ℝ}
    (hY : 0 < I_Y) (h2 : 0 < I_2) (h3 : 0 < I_3) (hb : 0 < b0) :
    |probedSin2 I_Y I_2 b0 - 3 / 8| ≤ (3 * |5 * I_2 - 3 * I_Y|) / (64 * b0) ∧
      |probedG32 I_2 I_3 b0 - 1| ≤ |I_2 - I_3| / b0 ∧
      (5 * I_2 ≠ 3 * I_Y →
        |probedSin2 I_Y I_2 b0 - 3 / 8| < (3 * |5 * I_2 - 3 * I_Y|) / (64 * b0)) ∧
      (I_2 ≠ I_3 → |probedG32 I_2 I_3 b0 - 1| < |I_2 - I_3| / b0) := by
  have hEW : 0 < I_Y + I_2 + (8 / 3 : ℝ) * b0 := by linarith
  have h3b : 0 < I_3 + b0 := by linarith
  have h8lt : (64 / 3 : ℝ) * b0 < 8 * (I_Y + I_2 + (8 / 3 : ℝ) * b0) := by linarith
  have h64_pos : 0 < (64 / 3 : ℝ) * b0 := by positivity
  have hrew64 : |5 * I_2 - 3 * I_Y| / ((64 / 3 : ℝ) * b0) =
      (3 * |5 * I_2 - 3 * I_Y|) / (64 * b0) := by
    field_simp [hb.ne']
  rw [probedSin2_sub_three_eighths_exact hEW.ne', probedG32_sub_one_exact h3b.ne',
    abs_div, abs_div, abs_of_pos (by linarith : 0 < 8 * (I_Y + I_2 + (8 / 3 : ℝ) * b0)),
    abs_of_pos h3b]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [← hrew64]
    exact div_le_div_of_nonneg_left (abs_nonneg _) h64_pos h8lt.le
  · exact div_le_div_of_nonneg_left (abs_nonneg _) hb (by linarith)
  · intro hne
    rw [← hrew64]
    exact div_lt_div_of_pos_left (abs_pos.mpr (sub_ne_zero.mpr hne)) h64_pos h8lt
  · intro hne
    exact div_lt_div_of_pos_left (abs_pos.mpr (sub_ne_zero.mpr hne)) hb (by linarith)

/-- **Exact Convex-Combination Representation of Probed Ratios**:
both `probedSin2` and `probedG32` are exact convex combinations of their bare values and the
universal GUT targets `(3/8, 1)` with monotone mixing weights in `[0, 1)`! -/
theorem probed_convex_combination_exact {I_Y I_2 I_3 b0 : ℝ}
    (hY : 0 < I_Y) (h2 : 0 < I_2) (h3 : 0 < I_3) (hb : 0 ≤ b0) :
    let t := ((8 / 3 : ℝ) * b0) / (I_Y + I_2 + (8 / 3 : ℝ) * b0)
    let s := b0 / (I_3 + b0)
    0 ≤ t ∧ t < 1 ∧ 0 ≤ s ∧ s < 1 ∧
      probedSin2 I_Y I_2 b0 = (1 - t) * sin2ThetaWFromInv I_Y I_2 + t * (3 / 8) ∧
      probedG32 I_2 I_3 b0 = (1 - s) * g3OverG2SqFromInv I_2 I_3 + s * 1 := by
  dsimp only
  have hEW : 0 < I_Y + I_2 + (8 / 3 : ℝ) * b0 := by linarith
  have hsum : 0 < I_Y + I_2 := add_pos hY h2
  have h3b : 0 < I_3 + b0 := by linarith
  refine ⟨div_nonneg (by positivity) hEW.le, (div_lt_one hEW).mpr (by linarith),
    div_nonneg hb h3b.le, (div_lt_one h3b).mpr (by linarith), ?_, ?_⟩
  · unfold probedSin2 sin2ThetaWFromInv probedGY probedG2
    have hrew : I_Y + (5 / 3 : ℝ) * b0 + (I_2 + b0) = I_Y + I_2 + (8 / 3 : ℝ) * b0 := by ring
    rw [hrew]
    field_simp [hEW.ne', hsum.ne']
    ring
  · unfold probedG32 g3OverG2SqFromInv probedG2 probedG3
    field_simp [h3b.ne', h3.ne']
    ring

/-- **Exact Co-Evolving Interval Sandwich Bounds**:
for ALL positive bare couplings `(I_Y, I_2, I_3) > 0` and ALL `b0 ≥ 0`:
- `probedSin2 I_Y I_2 b0` stays sandwiched between `sin2ThetaWFromInv I_Y I_2` and `3 / 8`;
- `probedG32 I_2 I_3 b0` stays sandwiched between `g3OverG2SqFromInv I_2 I_3` and `1`! -/
theorem probed_interval_sandwich_bounds {I_Y I_2 I_3 b0 : ℝ}
    (hY : 0 < I_Y) (h2 : 0 < I_2) (h3 : 0 < I_3) (hb : 0 ≤ b0) :
    min (sin2ThetaWFromInv I_Y I_2) (3 / 8) ≤ probedSin2 I_Y I_2 b0 ∧
      probedSin2 I_Y I_2 b0 ≤ max (sin2ThetaWFromInv I_Y I_2) (3 / 8) ∧
      min (g3OverG2SqFromInv I_2 I_3) 1 ≤ probedG32 I_2 I_3 b0 ∧
      probedG32 I_2 I_3 b0 ≤ max (g3OverG2SqFromInv I_2 I_3) 1 := by
  rcases probed_convex_combination_exact hY h2 h3 hb with ⟨ht0, ht1, hs0, hs1, hsin, hg32⟩
  rw [hsin, hg32]
  have h1t : 0 ≤ 1 - ((8 / 3 : ℝ) * b0) / (I_Y + I_2 + (8 / 3 : ℝ) * b0) := by linarith
  have h1s : 0 ≤ 1 - b0 / (I_3 + b0) := by linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · have h1 := mul_le_mul_of_nonneg_left (min_le_left (sin2ThetaWFromInv I_Y I_2) (3 / 8)) h1t
    have h2 := mul_le_mul_of_nonneg_left (min_le_right (sin2ThetaWFromInv I_Y I_2) (3 / 8)) ht0
    linarith
  · have h1 := mul_le_mul_of_nonneg_left (le_max_left (sin2ThetaWFromInv I_Y I_2) (3 / 8)) h1t
    have h2 := mul_le_mul_of_nonneg_left (le_max_right (sin2ThetaWFromInv I_Y I_2) (3 / 8)) ht0
    linarith
  · have h1 := mul_le_mul_of_nonneg_left (min_le_left (g3OverG2SqFromInv I_2 I_3) 1) h1s
    have h2 := mul_le_mul_of_nonneg_left (min_le_right (g3OverG2SqFromInv I_2 I_3) 1) hs0
    linarith
  · have h1 := mul_le_mul_of_nonneg_left (le_max_left (g3OverG2SqFromInv I_2 I_3) 1) h1s
    have h2 := mul_le_mul_of_nonneg_left (le_max_right (g3OverG2SqFromInv I_2 I_3) 1) hs0
    linarith

/-- **Exact Asymptotic Convergence `probedSin2 → 3 / 8` and `probedCos2 → 5 / 8` as `b0 → +∞` (`N01b`)**:
for ANY positive non-perturbative induced couplings `I_Y > 0, I_2 > 0`, weak-coupling GUT probing
drives `sin²θ_W(b_0) → 3 / 8` and `cos²θ_W(b_0) → 5 / 8` as `b_0 → +∞`! -/
theorem probedSin2_cos2_tendsto_gut {I_Y I_2 : ℝ} (hY : 0 < I_Y) (h2 : 0 < I_2) :
    Filter.Tendsto (probedSin2 I_Y I_2) Filter.atTop (nhds (3 / 8)) ∧
      Filter.Tendsto (probedCos2 I_Y I_2) Filter.atTop (nhds (5 / 8)) := by
  have hsin : Filter.Tendsto (probedSin2 I_Y I_2) Filter.atTop (nhds (3 / 8)) := by
    rw [Metric.tendsto_atTop]
    intro ε hε
    set B : ℝ := (3 * |5 * I_2 - 3 * I_Y|) / (64 * ε) + 1
    refine ⟨B, fun b0 hb0 => ?_⟩
    have hb_pos : 0 < b0 := lt_of_lt_of_le (by positivity) hb0
    rw [Real.dist_eq]
    have hbound := (probed_inv_b0_upper_bounds hY h2 one_pos hb_pos).1
    have hlt : (3 * |5 * I_2 - 3 * I_Y|) / (64 * b0) < ε := by
      have hB_lt : (3 * |5 * I_2 - 3 * I_Y|) / (64 * ε) < b0 := by dsimp [B] at hb0; linarith
      rw [div_lt_iff₀ (by positivity)]
      have h1 : 3 * |5 * I_2 - 3 * I_Y| < b0 * (64 * ε) :=
        (div_lt_iff₀ (by positivity)).mp hB_lt
      linarith
    exact lt_of_le_of_lt hbound hlt
  refine ⟨hsin, ?_⟩
  have hcos_eq : ∀ᶠ b0 in Filter.atTop, probedCos2 I_Y I_2 b0 = 1 - probedSin2 I_Y I_2 b0 := by
    filter_upwards [Filter.eventually_ge_atTop (0 : ℝ)] with b0 hb0
    have hnorm := (probed_pos_and_normalization hY h2 one_pos hb0).2.2.2.2
    linarith
  have hlim : Filter.Tendsto (fun b0 => 1 - probedSin2 I_Y I_2 b0) Filter.atTop (nhds (1 - 3 / 8)) :=
    tendsto_const_nhds.sub hsin
  rw [show (1 - 3 / 8 : ℝ) = 5 / 8 by norm_num] at hlim
  exact hlim.congr' (hcos_eq.mono fun _ h => h.symm)

/-- **Exact Asymptotic Convergence `probedG32 → 1` as `b0 → +∞` (`N01b`)**:
for ANY positive non-perturbative induced couplings `I_2 > 0, I_3 > 0`, weak-coupling GUT probing
drives `g_3² / g_2² (b_0) → 1` as `b_0 → +∞`! -/
theorem probedG32_tendsto_one {I_2 I_3 : ℝ} (h2 : 0 < I_2) (h3 : 0 < I_3) :
    Filter.Tendsto (probedG32 I_2 I_3) Filter.atTop (nhds 1) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  set B : ℝ := |I_2 - I_3| / ε + 1
  refine ⟨B, fun b0 hb0 => ?_⟩
  have hb_pos : 0 < b0 := lt_of_lt_of_le (by positivity) hb0
  rw [Real.dist_eq]
  have hbound := (probed_inv_b0_upper_bounds one_pos h2 h3 hb_pos).2.1
  have hlt : |I_2 - I_3| / b0 < ε := by
    have hB_lt : |I_2 - I_3| / ε < b0 := by dsimp [B] at hb0; linarith
    rw [div_lt_iff₀ hb_pos]
    have h1 : |I_2 - I_3| < b0 * ε := (div_lt_iff₀ hε).mp hB_lt
    linarith
  exact lt_of_le_of_lt hbound hlt

/-- Exact linear divergence of the probed inverse fine-structure constant `α_EM⁻¹(b_0) → +∞` as
`b_0 → +∞` (confirming why weak-coupling GUT probing sends ratios to `(3/8, 1)` at the expense of
driving `α_EM → 0`)! -/
theorem probedInvAlphaEM_tendsto_atTop (I_Y I_2 : ℝ) :
    Filter.Tendsto (probedInvAlphaEM I_Y I_2) Filter.atTop Filter.atTop := by
  rw [Filter.tendsto_atTop]
  intro M
  rw [Filter.eventually_atTop]
  have hc : 0 < (32 * Real.pi / 3 : ℝ) := by positivity
  refine ⟨(M - invAlphaEMFromInv I_Y I_2) / (32 * Real.pi / 3), fun b0 hb0 => ?_⟩
  rw [(probed_ew_sum_and_invAlphaEM I_Y I_2 b0).2]
  have h1 : M - invAlphaEMFromInv I_Y I_2 ≤ (32 * Real.pi / 3 : ℝ) * b0 := by
    have hm := mul_le_mul_of_nonneg_left hb0 hc.le
    rwa [mul_div_cancel₀ _ hc.ne'] at hm
  linarith

/-- **Exact Co-Evolution Deviation Ratio Identity**:
whenever `I_2 ≠ I_3`, `I_3 + b0 > 0`, and `I_Y + I_2 + (8/3) b0 > 0`, the ratio of the two probed
deviations obeys the exact finite-`b0` law:
`(probedSin2 - 3/8) / (probedG32 - 1) = ((5 I_2 - 3 I_Y) / (8 (I_2 - I_3))) * ((I_3 + b0) / (I_Y + I_2 + (8/3) b0))`,
converging to the exact asymptotic slope `(3 / 64) * (5 I_2 - 3 I_Y) / (I_2 - I_3)` as `b0 → +∞`! -/
theorem probed_coevolution_ratio_exact {I_Y I_2 I_3 b0 : ℝ}
    (hEW : I_Y + I_2 + (8 / 3 : ℝ) * b0 ≠ 0) (h3 : I_3 + b0 ≠ 0) (hne : I_2 ≠ I_3) :
    (probedSin2 I_Y I_2 b0 - 3 / 8) / (probedG32 I_2 I_3 b0 - 1) =
      ((5 * I_2 - 3 * I_Y) / (8 * (I_2 - I_3))) *
        ((I_3 + b0) / (I_Y + I_2 + (8 / 3 : ℝ) * b0)) := by
  rw [probedSin2_sub_three_eighths_exact hEW, probedG32_sub_one_exact h3]
  have hsub : I_2 - I_3 ≠ 0 := sub_ne_zero.mpr hne
  field_simp [hEW, h3, hsub]

/-- **Bridge to `NormalizationBounds` Quark–Lepton Induced Couplings**:
for any positive generation count `N_gen > 0`, quark/lepton kernels `κ_q, κ_l > 0`, and ANY GUT
probe strength `b_0 ≥ 0`, probing the induced couplings `(invGY2, invG22, invG32)` strictly
preserves the heavy-quark direction equivalence
`κ_q < κ_l ↔ probedSin2 < 3/8 ↔ 1 < probedG32`! -/
theorem probed_induced_quark_lepton_sign_bridge {N_gen κ_q κ_l b0 : ℝ}
    (hN : 0 < N_gen) (hq : 0 < κ_q) (hl : 0 < κ_l) (hb : 0 ≤ b0) :
    let IY := invGY2 N_gen κ_q κ_q κ_q κ_l κ_l
    let I2 := invG22 N_gen κ_q κ_l
    let I3 := invG32 N_gen κ_q κ_q κ_q
    (κ_q < κ_l ↔ probedSin2 IY I2 b0 < 3 / 8) ∧
      (κ_q < κ_l ↔ 1 < probedG32 I2 I3 b0) ∧
      (probedSin2 IY I2 b0 < 3 / 8 ↔ 1 < probedG32 I2 I3 b0) := by
  dsimp only
  set IY := invGY2 N_gen κ_q κ_q κ_q κ_l κ_l
  set I2 := invG22 N_gen κ_q κ_l
  set I3 := invG32 N_gen κ_q κ_q κ_q
  have hIY : 0 < IY := by unfold IY invGY2; positivity
  have hI2 : 0 < I2 := by unfold I2 invG22; positivity
  have hI3 : 0 < I3 := by unfold I3 invG32; positivity
  have hEW : 0 < IY + I2 + (8 / 3 : ℝ) * b0 := by linarith
  have h3b : 0 < I3 + b0 := by linarith
  have hdiffEW : 5 * I2 - 3 * IY = 2 * N_gen * (κ_q - κ_l) := by
    unfold IY I2 invGY2 invG22; ring
  have hdiff32 : I2 - I3 = (1 / 2 : ℝ) * N_gen * (κ_l - κ_q) := by
    unfold I2 I3 invG22 invG32; ring
  have h1 : κ_q < κ_l ↔ probedSin2 IY I2 b0 < 3 / 8 := by
    rw [← (probedSin2_sign_preservation hEW).1]
    constructor <;> intro h <;> nlinarith
  have h2 : κ_q < κ_l ↔ 1 < probedG32 I2 I3 b0 := by
    rw [← (probedG32_sign_preservation h3b).2.2]
    constructor <;> intro h <;> nlinarith
  exact ⟨h1, h2, h1.symm.trans h2⟩

/-- **Unified Track 2 (`norm-002`) Master Synthesis Theorem**:
combines all three `norm-002` pillars into a single machine-verified structural statement:
1. **Pillar 1 (`N05`)**: Asymptotic safety `β_g = a g³ - f_g g` admits a unique positive fixed
   point `g_* = √(f_g / a)` iff `f_g > 0`, with exact SM `U(1)_Y` value
   `α_Y* = (24 π / 41) f_g`, global subcritical RG basin `(0, g_*)` flowing to `0` in the UV and
   `g_*²` in the IR, exact 4D Weyl-invariant Hodge-star weight `weylWeight`, strict Jensen
   rescaling bias `1 < ∑ p_i exp(Δh_i)` for fluctuating zero-mean `Δh_i`, and exact
   metric-weight-independent `U(1)` Schwinger–Dyson recovery `weightedU1BetaSD w β = β`.
2. **Pillar 2 (`N04`)**: Arbitrary closed foliation loops `C` are universally `U(1)` gauge
   invariant, bijective foliation relabelings preserve Wilson actions and expectation values
   identically, convex unit-circle coarse-graining obeys `‖∑ p_i e^{i θ_i}‖ ≤ 1`, and `b × b`
   blocking separates confining area law (`creutzRatio = σ`) from perimeter law
   (`creutzRatio = 0`) with exponential ratio collapse `W_area / W_perim → 0`.
3. **Pillar 3 (`N01b`)**: Weak-coupling GUT probing strictly preserves bare deviation signs while
   contracting `|probedSin2 - 3/8|` and `|probedG32 - 1|` monotonically to `0` at rate `O(1 / b0)`,
   converging to `(3 / 8, 1)` as `b0 → +∞` for ALL positive induced couplings `(I_Y, I_2, I_3)`. -/
theorem norm002_track2_master_synthesis
    {a fg g0 : ℝ} (ha : 0 < a) (hfg : 0 < fg) (hg0 : 0 < g0) (hlt : g0 < gStar a fg)
    (h_r h_s h_m h_n c_weyl w β : ℝ) (hw : 0 < w)
    {ι : Type*} [Fintype ι] {p dh : ι → ℝ} (hp : ∀ i, 0 < p i) (hpsum : ∑ i : ι, p i = 1)
    (hmean : ∑ i : ι, p i * dh i = 0) (hnc : ∃ i j : ι, dh i ≠ dh j)
    {V : Type*} (θ : V → V → ℝ) (χ : V → ℝ) {C : List (V × V)} (hC : IsClosedLoop C)
    (ϕ : ι → ℝ) {σ_t c_p : ℝ} (hσ : 0 < σ_t) (b : ℝ)
    {I_Y I_2 I_3 : ℝ} (hY : 0 < I_Y) (h2 : 0 < I_2) (h3 : 0 < I_3) :
    -- Pillar 1 (N05): Asymptotic safety RG basin, SM hypercharge formula, 4D Weyl & Jensen, Weighted SD
    (alphaStarY fg = (24 * Real.pi / 41) * fg ∧
      Filter.Tendsto (gSqAS a fg g0) Filter.atTop (nhds 0) ∧
      Filter.Tendsto (gSqAS a fg g0) Filter.atBot (nhds (fg / a)) ∧
      weylWeight (h_r + c_weyl) (h_s + c_weyl) (h_m + c_weyl) (h_n + c_weyl) =
        weylWeight h_r h_s h_m h_n ∧
      1 < ∑ i : ι, p i * Real.exp (dh i) ∧
      weightedU1BetaSD w β = β) ∧
    -- Pillar 2 (N04): Universal foliation loop gauge invariance, coarse-graining contraction, Creutz dichotomy
    (walkPhase (u1GaugeTrans θ χ) C = walkPhase θ C ∧
      ‖convexPhaseAvg p ϕ‖ ≤ 1 ∧
      creutzRatio (wilsonArea σ_t) b = σ_t ∧
      creutzRatio (wilsonPerim c_p) b = 0 ∧
      Filter.Tendsto (fun x : ℝ => wilsonArea σ_t x / wilsonPerim c_p x) Filter.atTop (nhds 0)) ∧
    -- Pillar 3 (N01b): Weak-coupling GUT-probe convergence & sign preservation
    (Filter.Tendsto (probedSin2 I_Y I_2) Filter.atTop (nhds (3 / 8)) ∧
      Filter.Tendsto (probedG32 I_2 I_3) Filter.atTop (nhds 1)) := by
  refine ⟨⟨alphaStarY_sm_hypercharge_exact hfg.le,
           (gSqAS_tendsto_zero_uv ha hfg hg0 hlt).1,
           (gSqAS_tendsto_fp_ir ha hfg hg0 hlt).1,
           weylWeight_conformal_invariant h_r h_s h_m h_n c_weyl,
           jensen_metric_rescaling_separation hp hpsum hmean hnc,
           (weighted_u1_sd_exact_beta_recovery hw β).2.2⟩,
          ⟨loopPhase_gauge_invariant θ χ hC,
           convexPhaseAvg_norm_le_one (fun i => (hp i).le) hpsum,
           creutzRatio_wilsonArea σ_t b,
           creutzRatio_wilsonPerim c_p b,
           wilsonArea_div_wilsonPerim_tendsto_zero hσ⟩,
          ⟨(probedSin2_cos2_tendsto_gut hY h2).1,
           probedG32_tendsto_one h2 h3⟩⟩

end Pillar3WeakCouplingGUTProbeAsymptotics

end
end FoliationAndAsymptoticSafety
end WolframGauge
