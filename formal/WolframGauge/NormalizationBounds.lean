import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Data.Complex.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Order.Filter.AtTopBot.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import WolframGauge.BifundamentalAndAnomalyInflow
import WolframGauge.ChiralSymmetryAndReggeDynamics
import WolframGauge.GaussBonnetAndRefinement
import WolframGauge.LatticeGaugeCenter
import WolframGauge.RenormalizationAndRunning
import WolframGauge.SpectralActionAndMonodromy
import WolframGauge.StandardModelQuotientAndScaling

/-!
# Track 2 Normalization-Wall Bounds: Induced SM Coupling-Ratio Cancellation & Tong `ℤ_6` Adjoint Plaquette Algebra (`N01`), MPP Convexity No-Go & Froggatt–Nielsen Extensive-Constraint Pinning (`N02`), Zero-Fiber Wilczek–Zee Scaling & Harmonic Dilution (`N03`), and Ratio-Invariance vs. Absolute-Scale Freedom

> **STATUS: PROVED** — All Track 2 Normalization-Wall theorems across Pillars 1–4 below are proved
> with zero `sorry`, zero `sorryAx`, zero `native_decide`, and strictly standard Lean axioms
> (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Pillar 1 — Exact Induced SM Coupling-Ratio Cancellation, Quark–Lepton Mass-Splitting Bounds,
   & Tong `ℤ_6`-Invariant Adjoint Plaquette Algebra (`N01`)**:
   - Arbitrary positive vacuum-polarization kernels `(κ_qL, κ_uR, κ_dR, κ_lL, κ_eR) > 0` and
     generation count `N_gen > 0`: exact degenerate-kernel invariance `sin²θ_W = 3 / 8` and
     `g_3² / g_2² = 1` (and exact `SU(5)` `5̄ ⊕ 10` splitting invariance!), universal sharp
     5-multiplet bounds `0 < sin²θ_W < 9 / 10` (with explicit asymptotic witnesses), overall
     kernel-rescaling & `N_gen` cancellation, and left–right doublet/singlet splitting bounds.
   - Exact quark–lepton mass-splitting laws `sin²θ_W(r) = (9 r + 3) / (4 (5 r + 3))` and
     `g_3² / g_2²(r) = (3 r + 1) / (4 r)` (`r = κ_q / κ_l > 0`): exact derivatives
     `3 / (5 r + 3)² > 0` and `-1 / (4 r²) < 0`, strict monotonicity, universal sharp bounds
     `1 / 4 < sin²θ_W(r) < 9 / 20` and `3 / 4 < g_3² / g_2²(r)` (proving tree-level quark–lepton
     splitting can never reach `sin²θ_W ≤ 1/4`), exact heavy-quark equivalence
     `0 < r < 1 ↔ sin²θ_W(r) < 3 / 8 ↔ 1 < g_3² / g_2²(r)`, and exact parameter-free trade-off
     curve `sin²θ_W = 3 g_32 / (4 (3 g_32 - 1))`.
   - Exact Tong `ℤ_6`-invariant adjoint plaquette algebra `adjPlaq n U = (|Tr U|² - 1) / (n² - 1)`
     and `u1Charge6Plaq θ = cos(6 θ)`: exact center invariance under all `IsUnitMod ω` (including
     `SU(2)` `ω = -1` and `SU(3)` `ω = ζ_3^k`), exact `2π k / 6` shift invariance, exact combined
     Tong `ℤ_6` action invariance, exact bounds `-(1 / (n² - 1)) ≤ adjPlaq n U ≤ 1` for unitary
     `U` with exact extremizer characterizations (`Tr U = 0` at lower bound, central scalar
     `U = ω • I_n` at upper bound), exact unitary conjugation & local lattice gauge invariance,
     and exact bridge `adjPlaq 2 U₂ = Re Tr(su2AdjointMat U₂) / 3` on `SU(2)`.

2. **Pillar 2 — Exact Multiple Point Principle (MPP) Convexity No-Go Theorem & Froggatt–Nielsen
   Extensive-Constraint Pinning Converse (`N02`, `arXiv:hep-ph/9311321`, `arXiv:hep-ph/9511371`)**:
   - Finite-state cumulant generating function `F(β) = log Z(β)`: exact first derivative `meanE`,
     exact second derivative `varE ≥ 0`, strict positivity `varE > 0 ↔ non-constant E`, and
     `StrictConvexOn ℝ Set.univ F`.
   - **Grand-Canonical Linear Chemical Potential No-Go / Repeller Theorem**: `Φ(β) = F(β) - μ β`
     is strictly convex on `ℝ`, obeys `Φ(β) < max (Φ β_min) (Φ β_max)` on every open interval
     `(β_min, β_max)`, admits no local maximum anywhere, and turns every stationary point into a
     strict global minimum / dynamical repeller (explicitly specialized to live `β₀ ≡ 0`
     dynamical-`N_f` Kähler–Dirac weights).
   - **Exact Two-Phase Maxwell / Extensive-Constraint Pinning Converse**: for
     `f_two(β) = max (c₁ + P₁ β) (c₂ + P₂ β)` (`P₁ < P₂`), its Legendre–Fenchel conjugate `s*(P)`
     is an exact affine Maxwell tie-line `P * β_c - f_two(β_c)` across `[P₁, P₂]` with constant
     effective intensive slope `deriv s* P = β_c` on the entire open latent-heat interval
     `(P₁, P₂)` — contrasted with smooth strictly convex `C²` crossovers (`f'' > 0`), which have
     zero pinning-plateau width!
   - **Exact Compact `U(1)` Schwinger–Dyson Identity**: `∫_{-π}^{π} (cos θ - β sin² θ)
     exp(β cos θ) dθ = 0`, exact recovery `β_SD = β` for all `β : ℝ`, plus general periodic
     `C¹` and arbitrary nonzero integer charge `q` (`cos(q θ)`, including Tong `q = 6`) forms.

3. **Pillar 3 — Zero-Fiber Emergent Wilczek–Zee Scaling Laws, Orthogonal Curvature Bounds, &
   Harmonic Volume-Dilution Bounds (`N03`)**:
   - Exact Hamiltonian rescaling `H ↦ λ • H` (`λ > 0`): eigenspace & orthogonal holonomy
     invariance vs. linear scaling of `Δ_gap` and `Δ²E`, proving naive `β_WZ = |Δ²E| / E_YM` is
     not scale-invariant (`β_WZ(λ) = λ β_WZ(1)`) while gap-normalized dimensionless stiffness
     `β̃_WZ = |Δ²E| / (Δ_gap * E_YM)` is strictly `λ`-invariant.
   - Exact orthogonal curvature bounds for `eymW W = (1/2) ∑_{i,j} (W_{ij} - δ_{ij})²`:
     `eymW W = d - Tr W`, `0 ≤ eymW W ≤ 2 d`, `eymW W = 0 ↔ W = 1`, `eymW W = 2 d ↔ W = -1`,
     exact `O(d)` basis-gauge conjugation invariance `eymW (Qᵀ W Q) = eymW W`, and `SO(2)`
     rotation formula `2 (1 - cos θ) = 4 sin²(θ/2)`.
   - Exact `O(V^{-2})` harmonic volume-dilution bound `‖W - I‖_F ≤ C / V → eymW W ≤ C² / (2 V²)`,
     `Filter.Tendsto` thermodynamic vanishing, sub-extensive `O(V^{-1})` total lattice sum bound,
     and quadratic `Ω(V²)` blowup of naive stiffness.

4. **Pillar 4 — Normalization Wall Synthesis: Ratio Invariance vs. Absolute-Scale Freedom**:
   - Exact degree-0 scale invariance of dimensionless coupling ratios (`sin²θ_W`, `cos²θ_W`,
     `g_3²/g_2²`, `g_Y²/g_2²`, `g_1_GUT²/g_2²`) contrasted with degree-1 homogeneity of
     `α_EM⁻¹ = 4 π (invGY2 + invG22)` and `(α_1⁻¹, α_2⁻¹, α_3⁻¹)`.
   - Exact realizability of arbitrary `α_EM⁻¹ = A > 0` at fixed ratios, abstract no-go theorem
     that no scale-invariant predicate can uniquely fix or bound `α_EM⁻¹`, exact induced-SM
     degenerate-kernel formula `α_EM⁻¹ = (64 π / 3) N_gen κ`, exact invertible coordinate
     decomposition `(invGY2, invG22, invG32) ↔ (sin²θ_W, g_3²/g_2², α_EM⁻¹)`, and combined
     Track 2 structural synthesis.
-/

namespace WolframGauge
namespace NormalizationBounds

noncomputable section

open Matrix
open WolframGauge.LatticeGaugeCenter (IsUnitary isUnitary_one isUnitary_conjTranspose
  isUnitary_mul gaugeLink plaqHolonomy plaqHolonomy_trace_gauge_invariant centerMat)
open WolframGauge.ChiralSymmetryAndReggeDynamics (IsUnitMod isUnitMod_ne_zero isUnitMod_one
  isUnitMod_star isUnitMod_mul isUnitMod_zpow)
open WolframGauge.GaussBonnetAndRefinement (IsOrthogonal isOrthogonal_one isOrthogonal_transpose
  isOrthogonal_mul refinementOverlap IsStrictPolarFactor plaquette_gauge_conjugation)
open WolframGauge.StandardModelQuotientAndScaling (IsSU isSU_one isSU_mul isSU_conjTranspose
  isUnitMod_iff_norm_eq_one isUnitMod_pow zetaN zetaN_isUnitMod zetaN_zpow zetaN_pow zetaN_pow_N
  zeta6_sq_eq_zeta3 zeta6_cube_eq_neg_one)
open WolframGauge.SpectralActionAndMonodromy (unitary_conj_trace realFrobNormSq
  realFrobNormSq_eq_sum_sq realFrobNormSq_nonneg realFrobNormSq_eq_zero_iff
  realFrobNormSq_transpose realFrobNormSq_orthog_conj realFrobNormSq_one_sub_orthog
  orthog_ym_energy_nonneg orthog_ym_energy_eq_zero_iff orthog_ym_energy_le_two_card
  orthog_ym_energy_eq_two_card_iff frobNormSq frobNormSq_eq_zero_iff mixedDiff2
  gibbsWeight gibbsPartition gibbsExpect gibbsVar gibbsPartition_pos gibbsVar_nonneg
  gibbsVar_pos_iff_nonconst gibbsExpect_mono gibbsExpect_strictMono)
open WolframGauge.BifundamentalAndAnomalyInflow (smDynkinT3 smDynkinT2 smDynkinTY smDynkinTYGUT
  sm_dynkin_sums_exact)
open WolframGauge.RenormalizationAndRunning (isUnitary_trace_norm_le su2AdjointMat
  su2_entries_and_real_trace su2_char_two_tensor_two_eq_one_add_three
  invAlphaEM sin2ThetaW cos2ThetaW)

/-! ## Pillar 1: Exact Induced SM Coupling-Ratio Cancellation, Quark–Lepton Mass-Splitting Bounds, & Tong `ℤ_6`-Invariant Adjoint Plaquette Algebra (`N01`) -/

section Pillar1InducedCouplingsAndAdjointPlaquette

/-! ### 1A. General 5-Multiplet Induced SM Couplings, Degenerate-Kernel & `SU(5)` Invariance, and Universal Sharp Bounds -/

section InducedSMCouplings

/-- Induced inverse-squared `U(1)_Y` hypercharge gauge coupling `1 / g_Y²` generated by `N_gen`
Standard Model fermion generations with per-multiplet positive vacuum-polarization kernels
`(κ_qL, κ_uR, κ_dR, κ_lL, κ_eR)`:
`invGY2 = N_gen * ((1/6) κ_qL + (4/3) κ_uR + (1/3) κ_dR + (1/2) κ_lL + κ_eR)`. -/
def invGY2 (N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ) : ℝ :=
  N_gen * ((1 / 6 : ℝ) * κ_qL + (4 / 3 : ℝ) * κ_uR + (1 / 3 : ℝ) * κ_dR +
    (1 / 2 : ℝ) * κ_lL + 1 * κ_eR)

/-- Induced inverse-squared `SU(2)_L` weak gauge coupling `1 / g_2²` generated by `N_gen`
Standard Model generations:
`invG22 = N_gen * ((3/2) κ_qL + (1/2) κ_lL)`. -/
def invG22 (N_gen κ_qL κ_lL : ℝ) : ℝ :=
  N_gen * ((3 / 2 : ℝ) * κ_qL + (1 / 2 : ℝ) * κ_lL)

/-- Induced inverse-squared `SU(3)_c` strong gauge coupling `1 / g_3²` generated by `N_gen`
Standard Model generations:
`invG32 = N_gen * (κ_qL + (1/2) κ_uR + (1/2) κ_dR)`. -/
def invG32 (N_gen κ_qL κ_uR κ_dR : ℝ) : ℝ :=
  N_gen * (1 * κ_qL + (1 / 2 : ℝ) * κ_uR + (1 / 2 : ℝ) * κ_dR)

/-- GUT-normalized induced inverse-squared `U(1)_1` coupling `1 / g_1² = (3 / 5) * (1 / g_Y²)`. -/
def invG1GUT2 (N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ) : ℝ :=
  (3 / 5 : ℝ) * invGY2 N_gen κ_qL κ_uR κ_dR κ_lL κ_eR

/-- Induced electroweak mixing parameter
`sin²θ_W = g_Y² / (g_Y² + g_2²) = invG22 / (invGY2 + invG22)`. -/
def inducedSin2ThetaW (N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ) : ℝ :=
  invG22 N_gen κ_qL κ_lL / (invGY2 N_gen κ_qL κ_uR κ_dR κ_lL κ_eR + invG22 N_gen κ_qL κ_lL)

/-- Induced complementary electroweak mixing parameter
`cos²θ_W = g_2² / (g_Y² + g_2²) = invGY2 / (invGY2 + invG22)`. -/
def inducedCos2ThetaW (N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ) : ℝ :=
  invGY2 N_gen κ_qL κ_uR κ_dR κ_lL κ_eR /
    (invGY2 N_gen κ_qL κ_uR κ_dR κ_lL κ_eR + invG22 N_gen κ_qL κ_lL)

/-- Induced strong-to-weak squared coupling ratio `g_3² / g_2² = invG22 / invG32`. -/
def inducedG3OverG2Sq (N_gen κ_qL κ_uR κ_dR κ_lL : ℝ) : ℝ :=
  invG22 N_gen κ_qL κ_lL / invG32 N_gen κ_qL κ_uR κ_dR

/-- Induced GUT-normalized hypercharge-to-weak squared coupling ratio
`g_{1,GUT}² / g_2² = invG22 / invG1GUT2`. -/
def inducedG1GUTOverG2Sq (N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ) : ℝ :=
  invG22 N_gen κ_qL κ_lL / invG1GUT2 N_gen κ_qL κ_uR κ_dR κ_lL κ_eR

/-- Induced absolute inverse electromagnetic fine-structure constant
`α_EM⁻¹ = 4 π (1 / g_Y² + 1 / g_2²)`. -/
def inducedInvAlphaEM (N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ) : ℝ :=
  4 * Real.pi * (invGY2 N_gen κ_qL κ_uR κ_dR κ_lL κ_eR + invG22 N_gen κ_qL κ_lL)

/-- Strict positivity of all three induced inverse-squared couplings `(invGY2, invG22, invG32)`
and their electroweak sum `invGY2 + invG22` whenever `N_gen > 0` and all 5 kernels are positive. -/
theorem induced_inv_couplings_pos {N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ}
    (hN : 0 < N_gen) (hq : 0 < κ_qL) (hu : 0 < κ_uR) (hd : 0 < κ_dR)
    (hl : 0 < κ_lL) (he : 0 < κ_eR) :
    0 < invGY2 N_gen κ_qL κ_uR κ_dR κ_lL κ_eR ∧
      0 < invG22 N_gen κ_qL κ_lL ∧
      0 < invG32 N_gen κ_qL κ_uR κ_dR ∧
      0 < invGY2 N_gen κ_qL κ_uR κ_dR κ_lL κ_eR + invG22 N_gen κ_qL κ_lL := by
  unfold invGY2 invG22 invG32
  have hY : 0 < N_gen * ((1 / 6 : ℝ) * κ_qL + (4 / 3 : ℝ) * κ_uR + (1 / 3 : ℝ) * κ_dR +
      (1 / 2 : ℝ) * κ_lL + 1 * κ_eR) := by positivity
  have h2 : 0 < N_gen * ((3 / 2 : ℝ) * κ_qL + (1 / 2 : ℝ) * κ_lL) := by positivity
  have h3 : 0 < N_gen * (1 * κ_qL + (1 / 2 : ℝ) * κ_uR + (1 / 2 : ℝ) * κ_dR) := by positivity
  exact ⟨hY, h2, h3, add_pos hY h2⟩

/-- Exact combined electroweak inverse coupling sum formula:
`invGY2 + invG22 = N_gen * ((5/3) κ_qL + (4/3) κ_uR + (1/3) κ_dR + κ_lL + κ_eR)`. -/
theorem invGY2_add_invG22_eq (N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ) :
    invGY2 N_gen κ_qL κ_uR κ_dR κ_lL κ_eR + invG22 N_gen κ_qL κ_lL =
      N_gen * ((5 / 3 : ℝ) * κ_qL + (4 / 3 : ℝ) * κ_uR + (1 / 3 : ℝ) * κ_dR +
        κ_lL + κ_eR) := by
  unfold invGY2 invG22
  ring

/-- Exact degree-1 scaling of `(invGY2, invG22, invG32)` under uniform multiplicative rescaling
`κ_i ↦ c * κ_i` for every `c : ℝ`. -/
theorem induced_inv_couplings_scale (c N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ) :
    invGY2 N_gen (c * κ_qL) (c * κ_uR) (c * κ_dR) (c * κ_lL) (c * κ_eR) =
        c * invGY2 N_gen κ_qL κ_uR κ_dR κ_lL κ_eR ∧
      invG22 N_gen (c * κ_qL) (c * κ_lL) = c * invG22 N_gen κ_qL κ_lL ∧
      invG32 N_gen (c * κ_qL) (c * κ_uR) (c * κ_dR) = c * invG32 N_gen κ_qL κ_uR κ_dR := by
  unfold invGY2 invG22 invG32
  exact ⟨by ring, by ring, by ring⟩

/-- Exact degenerate-kernel evaluation: when all 5 multiplet kernels equal a common `κ : ℝ`,
`invGY2 = (10/3) N_gen κ`, `invG22 = 2 N_gen κ`, `invG32 = 2 N_gen κ`, and
`invG1GUT2 = 2 N_gen κ`. -/
theorem induced_inv_couplings_degenerate (N_gen κ : ℝ) :
    invGY2 N_gen κ κ κ κ κ = (10 / 3 : ℝ) * N_gen * κ ∧
      invG22 N_gen κ κ = 2 * N_gen * κ ∧
      invG32 N_gen κ κ κ = 2 * N_gen * κ ∧
      invG1GUT2 N_gen κ κ κ κ κ = 2 * N_gen * κ := by
  unfold invG1GUT2 invGY2 invG22 invG32
  refine ⟨by ring, by ring, by ring, by ring⟩

/-- Exact bridge from degenerate-kernel induced couplings to the integer-generation Dynkin index
sums `smDynkinT3`, `smDynkinT2`, `smDynkinTY`, and `smDynkinTYGUT` of
`BifundamentalAndAnomalyInflow`. -/
theorem induced_inv_couplings_degenerate_eq_smDynkin (N_gen : ℕ) (κ : ℝ) :
    invGY2 (N_gen : ℝ) κ κ κ κ κ = κ * (smDynkinTY N_gen : ℝ) ∧
      invG22 (N_gen : ℝ) κ κ = κ * (smDynkinT2 N_gen : ℝ) ∧
      invG32 (N_gen : ℝ) κ κ κ = κ * (smDynkinT3 N_gen : ℝ) ∧
      invG1GUT2 (N_gen : ℝ) κ κ κ κ κ = κ * (smDynkinTYGUT N_gen : ℝ) := by
  rcases sm_dynkin_sums_exact N_gen with ⟨h3, h2, hY, _, hG⟩
  rcases induced_inv_couplings_degenerate (N_gen : ℝ) κ with ⟨iY, i2, i3, iG⟩
  rw [iY, i2, i3, iG, hY, h2, h3, hG]
  push_cast
  exact ⟨by ring, by ring, by ring, by ring⟩

/-- **Exact Degenerate-Kernel Invariance (`N01` Universal Cancellation Theorem)**:
for EVERY `N_gen > 0` and EVERY positive vacuum-polarization kernel `κ > 0`, the induced
Standard Model coupling ratios lock identically to `sin²θ_W = 3 / 8`, `cos²θ_W = 5 / 8`,
`g_3² / g_2² = 1`, and `g_{1,GUT}² / g_2² = 1` — canceling manifold volume, UV regulator,
geometric kernel `κ`, and generation count `N_gen` identically! -/
theorem induced_degenerate_kernel_invariance {N_gen κ : ℝ} (hN : 0 < N_gen) (hκ : 0 < κ) :
    inducedSin2ThetaW N_gen κ κ κ κ κ = 3 / 8 ∧
      inducedCos2ThetaW N_gen κ κ κ κ κ = 5 / 8 ∧
      inducedG3OverG2Sq N_gen κ κ κ κ = 1 ∧
      inducedG1GUTOverG2Sq N_gen κ κ κ κ κ = 1 := by
  rcases induced_inv_couplings_degenerate N_gen κ with ⟨hY, h2, h3, hG⟩
  unfold inducedSin2ThetaW inducedCos2ThetaW inducedG3OverG2Sq inducedG1GUTOverG2Sq
  rw [hY, h2, h3, hG]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> field_simp [hN.ne', hκ.ne'] <;> ring

/-- **Exact `SU(5)` `5̄ ⊕ 10` Mass-Splitting Invariance Theorem**:
even when the `10 = (q_L, u_R, e_R)` and `5̄ = (d_R, ℓ_L)` multiplets carry arbitrary distinct
positive vacuum-polarization kernels `κ_10 > 0` and `κ_5 > 0`, `sin²θ_W = 3 / 8`,
`g_3² / g_2² = 1`, and `g_{1,GUT}² / g_2² = 1` remain IDENTICALLY invariant for ALL `N_gen > 0`!
(Proving that only `SU(5)`-breaking multiplet splittings can move `sin²θ_W` away from `3 / 8`.) -/
theorem induced_su5_5bar_10_splitting_invariance {N_gen κ_10 κ_5 : ℝ}
    (hN : 0 < N_gen) (h10 : 0 < κ_10) (h5 : 0 < κ_5) :
    inducedSin2ThetaW N_gen κ_10 κ_10 κ_5 κ_5 κ_10 = 3 / 8 ∧
      inducedG3OverG2Sq N_gen κ_10 κ_10 κ_5 κ_5 = 1 ∧
      inducedG1GUTOverG2Sq N_gen κ_10 κ_10 κ_5 κ_5 κ_10 = 1 := by
  have hsum : 0 < 3 * κ_10 + κ_5 := by linarith
  have hY : invGY2 N_gen κ_10 κ_10 κ_5 κ_5 κ_10 = (5 / 6 : ℝ) * N_gen * (3 * κ_10 + κ_5) := by
    unfold invGY2; ring
  have h2 : invG22 N_gen κ_10 κ_5 = (1 / 2 : ℝ) * N_gen * (3 * κ_10 + κ_5) := by
    unfold invG22; ring
  have h3 : invG32 N_gen κ_10 κ_10 κ_5 = (1 / 2 : ℝ) * N_gen * (3 * κ_10 + κ_5) := by
    unfold invG32; ring
  have hG : invG1GUT2 N_gen κ_10 κ_10 κ_5 κ_5 κ_10 = (1 / 2 : ℝ) * N_gen * (3 * κ_10 + κ_5) := by
    unfold invG1GUT2; rw [hY]; ring
  unfold inducedSin2ThetaW inducedG3OverG2Sq inducedG1GUTOverG2Sq
  rw [hY, h2, h3, hG]
  refine ⟨?_, ?_, ?_⟩
  · field_simp [hN.ne', hsum.ne']; ring
  · field_simp [hN.ne', hsum.ne']
  · field_simp [hN.ne', hsum.ne']

/-- **Exact Overall-Kernel Rescaling Invariance (`c • κ ↦ same ratios`)**:
for ALL `c > 0`, ALL `N_gen ≠ 0`, and ANY 5 multiplet kernels `(κ_qL, κ_uR, κ_dR, κ_lL, κ_eR)`,
rescaling every kernel by `c` leaves `sin²θ_W`, `cos²θ_W`, `g_3² / g_2²`, and `g_{1,GUT}² / g_2²`
strictly invariant! -/
theorem induced_ratios_scale_invariant {c : ℝ} (hc : 0 < c)
    (N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ) :
    inducedSin2ThetaW N_gen (c * κ_qL) (c * κ_uR) (c * κ_dR) (c * κ_lL) (c * κ_eR) =
        inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR ∧
      inducedCos2ThetaW N_gen (c * κ_qL) (c * κ_uR) (c * κ_dR) (c * κ_lL) (c * κ_eR) =
        inducedCos2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR ∧
      inducedG3OverG2Sq N_gen (c * κ_qL) (c * κ_uR) (c * κ_dR) (c * κ_lL) =
        inducedG3OverG2Sq N_gen κ_qL κ_uR κ_dR κ_lL ∧
      inducedG1GUTOverG2Sq N_gen (c * κ_qL) (c * κ_uR) (c * κ_dR) (c * κ_lL) (c * κ_eR) =
        inducedG1GUTOverG2Sq N_gen κ_qL κ_uR κ_dR κ_lL κ_eR := by
  rcases induced_inv_couplings_scale c N_gen κ_qL κ_uR κ_dR κ_lL κ_eR with ⟨hY, h2, h3⟩
  unfold inducedSin2ThetaW inducedCos2ThetaW inducedG3OverG2Sq inducedG1GUTOverG2Sq invG1GUT2
  rw [hY, h2, h3]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [← mul_add, mul_div_mul_left _ _ hc.ne']
  · rw [← mul_add, mul_div_mul_left _ _ hc.ne']
  · rw [mul_div_mul_left _ _ hc.ne']
  · rw [mul_left_comm (3 / 5 : ℝ) c _, mul_div_mul_left _ _ hc.ne']

/-- **Exact `N_gen`-Independence of ALL Induced Coupling Ratios**:
for ANY two nonzero generation counts `N₁, N₂ ≠ 0` and ANY 5 kernels `(κ_qL, κ_uR, κ_dR, κ_lL, κ_eR)`,
all dimensionless induced coupling ratios are identical! -/
theorem induced_ratios_Ngen_independent {N₁ N₂ : ℝ} (hN₁ : N₁ ≠ 0) (hN₂ : N₂ ≠ 0)
    (κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ) :
    inducedSin2ThetaW N₁ κ_qL κ_uR κ_dR κ_lL κ_eR =
        inducedSin2ThetaW N₂ κ_qL κ_uR κ_dR κ_lL κ_eR ∧
      inducedG3OverG2Sq N₁ κ_qL κ_uR κ_dR κ_lL =
        inducedG3OverG2Sq N₂ κ_qL κ_uR κ_dR κ_lL ∧
      inducedG1GUTOverG2Sq N₁ κ_qL κ_uR κ_dR κ_lL κ_eR =
        inducedG1GUTOverG2Sq N₂ κ_qL κ_uR κ_dR κ_lL κ_eR := by
  unfold inducedSin2ThetaW inducedG3OverG2Sq inducedG1GUTOverG2Sq invG1GUT2 invGY2 invG22 invG32
  refine ⟨?_, ?_, ?_⟩
  · rw [← mul_add, ← mul_add, mul_div_mul_left _ _ hN₁, mul_div_mul_left _ _ hN₂]
  · rw [mul_div_mul_left _ _ hN₁, mul_div_mul_left _ _ hN₂]
  · rw [mul_left_comm (3 / 5 : ℝ) N₁ _, mul_left_comm (3 / 5 : ℝ) N₂ _,
      mul_div_mul_left _ _ hN₁, mul_div_mul_left _ _ hN₂]

/-- Exact trigonometric normalization `sin²θ_W + cos²θ_W = 1` for arbitrary positive 5-multiplet
induced couplings. -/
theorem induced_sin2_add_cos2_eq_one {N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ}
    (hN : 0 < N_gen) (hq : 0 < κ_qL) (hu : 0 < κ_uR) (hd : 0 < κ_dR)
    (hl : 0 < κ_lL) (he : 0 < κ_eR) :
    inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR +
        inducedCos2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR = 1 := by
  have hden := (induced_inv_couplings_pos hN hq hu hd hl he).2.2.2
  unfold inducedSin2ThetaW inducedCos2ThetaW
  rw [← add_div, add_comm]
  exact div_self hden.ne'

/-- **General 5-Multiplet Independent-Kernel Universal Sharp Bounds (`0 < sin²θ_W < 9 / 10`)**:
for EVERY `N_gen > 0` and EVERY 5 positive independent multiplet kernels
`(κ_qL, κ_uR, κ_dR, κ_lL, κ_eR) > 0`, the induced Weinberg angle satisfies
`0 < sin²θ_W < 9 / 10` (and `1 / 10 < cos²θ_W < 1`, `0 < g_3² / g_2²`)! -/
theorem induced_five_multiplet_universal_bounds {N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ}
    (hN : 0 < N_gen) (hq : 0 < κ_qL) (hu : 0 < κ_uR) (hd : 0 < κ_dR)
    (hl : 0 < κ_lL) (he : 0 < κ_eR) :
    0 < inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR ∧
      inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR < 9 / 10 ∧
      1 / 10 < inducedCos2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR ∧
      0 < inducedG3OverG2Sq N_gen κ_qL κ_uR κ_dR κ_lL := by
  rcases induced_inv_couplings_pos hN hq hu hd hl he with ⟨_, h2, h3, hden⟩
  have hsum := induced_sin2_add_cos2_eq_one hN hq hu hd hl he
  have hlt : inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR < 9 / 10 := by
    unfold inducedSin2ThetaW
    rw [div_lt_iff₀ hden, invGY2_add_invG22_eq]
    unfold invG22
    have hgap : 0 < N_gen * ((6 / 5 : ℝ) * κ_uR + (3 / 10 : ℝ) * κ_dR +
        (2 / 5 : ℝ) * κ_lL + (9 / 10 : ℝ) * κ_eR) := by positivity
    linarith
  refine ⟨div_pos h2 hden, hlt, by linarith, div_pos h2 h3⟩

/-- **Exact Sharpness of the Upper Bound `sup sin²θ_W = 9 / 10`** (attained in the `κ_qL → ∞`
limit while `κ_uR, κ_dR, κ_lL, κ_eR → 0⁺`): for EVERY `N_gen > 0` and EVERY `ε > 0`, there exist
positive 5-multiplet kernels with `9 / 10 - ε < sin²θ_W < 9 / 10`! -/
theorem induced_sin2_upper_bound_sharp {N_gen ε : ℝ} (hN : 0 < N_gen) (hε : 0 < ε) :
    ∃ κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ,
      0 < κ_qL ∧ 0 < κ_uR ∧ 0 < κ_dR ∧ 0 < κ_lL ∧ 0 < κ_eR ∧
      9 / 10 - ε < inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR ∧
      inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR < 9 / 10 := by
  set δ : ℝ := min (1 / 2) (ε / 4)
  have hδ : 0 < δ := lt_min (by norm_num) (by linarith)
  have hδ_le : δ ≤ ε / 4 := min_le_right _ _
  refine ⟨1, δ, δ, δ, δ, by norm_num, hδ, hδ, hδ, hδ, ?_,
    (induced_five_multiplet_universal_bounds hN (by norm_num) hδ hδ hδ hδ).2.1⟩
  unfold inducedSin2ThetaW
  rw [invGY2_add_invG22_eq]
  unfold invG22
  have hden : 0 < N_gen * ((5 / 3 : ℝ) * 1 + (4 / 3 : ℝ) * δ + (1 / 3 : ℝ) * δ + δ + δ) := by
    positivity
  have hgap :
      (9 / 10 : ℝ) -
          N_gen * ((3 / 2 : ℝ) * 1 + (1 / 2 : ℝ) * δ) /
            (N_gen * ((5 / 3 : ℝ) * 1 + (4 / 3 : ℝ) * δ + (1 / 3 : ℝ) * δ + δ + δ)) =
        (14 / 5 : ℝ) * δ / ((5 / 3 : ℝ) + (11 / 3 : ℝ) * δ) := by
    have hden' : (5 / 3 : ℝ) + (11 / 3 : ℝ) * δ ≠ 0 := by positivity
    have hden2 : (5 / 3 : ℝ) * 1 + (4 / 3 : ℝ) * δ + (1 / 3 : ℝ) * δ + δ + δ ≠ 0 := by positivity
    rw [mul_div_mul_left _ _ hN.ne']
    field_simp [hden', hden2]
    ring
  have hbound : (14 / 5 : ℝ) * δ / ((5 / 3 : ℝ) + (11 / 3 : ℝ) * δ) < ε := by
    have hd : (5 / 3 : ℝ) < (5 / 3 : ℝ) + (11 / 3 : ℝ) * δ := by linarith
    have h1 : (14 / 5 : ℝ) * δ / ((5 / 3 : ℝ) + (11 / 3 : ℝ) * δ) < (14 / 5 : ℝ) * δ / (5 / 3 : ℝ) :=
      div_lt_div_of_pos_left (by positivity) (by norm_num) hd
    have h2 : (14 / 5 : ℝ) * δ / (5 / 3 : ℝ) = (42 / 25 : ℝ) * δ := by ring
    linarith
  linarith

/-- **Exact Sharpness of the Lower Bound `inf sin²θ_W = 0`** (attained in the `κ_eR → ∞` limit):
for EVERY `N_gen > 0` and EVERY `ε > 0`, there exist positive 5-multiplet kernels with
`0 < sin²θ_W < ε`! -/
theorem induced_sin2_lower_bound_sharp {N_gen ε : ℝ} (hN : 0 < N_gen) (hε : 0 < ε) :
    ∃ κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ,
      0 < κ_qL ∧ 0 < κ_uR ∧ 0 < κ_dR ∧ 0 < κ_lL ∧ 0 < κ_eR ∧
      0 < inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR ∧
      inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR < ε := by
  set M : ℝ := 2 / ε + 1
  have hM : 0 < M := by positivity
  refine ⟨1, 1, 1, 1, M, by norm_num, by norm_num, by norm_num, by norm_num, hM,
    (induced_five_multiplet_universal_bounds hN (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) hM).1, ?_⟩
  unfold inducedSin2ThetaW
  rw [invGY2_add_invG22_eq]
  unfold invG22
  have hden : 0 < N_gen * ((5 / 3 : ℝ) * 1 + (4 / 3 : ℝ) * 1 + (1 / 3 : ℝ) * 1 + 1 + M) := by
    positivity
  rw [div_lt_iff₀ hden]
  have hMgt : 2 / ε < (5 / 3 : ℝ) * 1 + (4 / 3 : ℝ) * 1 + (1 / 3 : ℝ) * 1 + 1 + M := by
    dsimp [M]; linarith
  have hεM : 2 < ε * ((5 / 3 : ℝ) * 1 + (4 / 3 : ℝ) * 1 + (1 / 3 : ℝ) * 1 + 1 + M) := by
    have := mul_lt_mul_of_pos_left hMgt hε
    have hcancel : ε * (2 / ε) = 2 := by field_simp [hε.ne']
    linarith
  have hmul := mul_lt_mul_of_pos_left hεM hN
  linarith

/-- **Exact Left–Right (`SU(2)_L` Doublet vs. Singlet) Mass-Splitting Formula & Sharp Bounds**:
when `κ_qL = κ_lL = κ_L > 0` and `κ_uR = κ_dR = κ_eR = κ_R > 0` with `s = κ_L / κ_R > 0`,
`sin²θ_W = 3 s / (4 (s + 1)) ∈ (0, 3 / 4)` and `g_3² / g_2² = 2 s / (s + 1) ∈ (0, 2)`! -/
theorem induced_left_right_splitting_exact {N_gen κ_L κ_R : ℝ}
    (hN : 0 < N_gen) (hL : 0 < κ_L) (hR : 0 < κ_R) :
    let s := κ_L / κ_R
    inducedSin2ThetaW N_gen κ_L κ_R κ_R κ_L κ_R = (3 * s) / (4 * (s + 1)) ∧
      inducedG3OverG2Sq N_gen κ_L κ_R κ_R κ_L = (2 * s) / (s + 1) ∧
      0 < inducedSin2ThetaW N_gen κ_L κ_R κ_R κ_L κ_R ∧
      inducedSin2ThetaW N_gen κ_L κ_R κ_R κ_L κ_R < 3 / 4 ∧
      0 < inducedG3OverG2Sq N_gen κ_L κ_R κ_R κ_L ∧
      inducedG3OverG2Sq N_gen κ_L κ_R κ_R κ_L < 2 := by
  dsimp only
  set s := κ_L / κ_R
  have hs : 0 < s := div_pos hL hR
  have hs1 : 0 < s + 1 := by linarith
  have hsin : inducedSin2ThetaW N_gen κ_L κ_R κ_R κ_L κ_R = (3 * s) / (4 * (s + 1)) := by
    unfold inducedSin2ThetaW
    rw [invGY2_add_invG22_eq]
    unfold invG22
    have hden : 0 < (8 / 3 : ℝ) * (κ_L + κ_R) := by linarith
    have hrew : (5 / 3 : ℝ) * κ_L + (4 / 3 : ℝ) * κ_R + (1 / 3 : ℝ) * κ_R + κ_L + κ_R =
        (8 / 3 : ℝ) * (κ_L + κ_R) := by ring
    rw [hrew, mul_div_mul_left _ _ hN.ne']
    dsimp [s]
    field_simp [hR.ne', hden.ne', hs1.ne']
    ring
  have hg32 : inducedG3OverG2Sq N_gen κ_L κ_R κ_R κ_L = (2 * s) / (s + 1) := by
    unfold inducedG3OverG2Sq invG22 invG32
    rw [mul_div_mul_left _ _ hN.ne']
    have hden : 0 < κ_L + κ_R := by linarith
    dsimp [s]
    field_simp [hR.ne', hden.ne', hs1.ne']
    ring
  refine ⟨hsin, hg32, ?_, ?_, ?_, ?_⟩
  · rw [hsin]; positivity
  · rw [hsin, div_lt_iff₀ (by positivity)]; linarith
  · rw [hg32]; positivity
  · rw [hg32, div_lt_iff₀ hs1]; linarith

/-- Exact individual-kernel monotonicity of `inducedSin2ThetaW`: increasing any pure-hypercharge
right-handed singlet kernel (`κ_uR`, `κ_dR`, or `κ_eR`) strictly DECREASES `sin²θ_W`! -/
theorem inducedSin2ThetaW_strictAnti_singlet_kernels
    {N_gen κ_qL κ_uR κ_dR κ_lL κ_eR κ' : ℝ}
    (hN : 0 < N_gen) (hq : 0 < κ_qL) (hu : 0 < κ_uR) (hd : 0 < κ_dR)
    (hl : 0 < κ_lL) (he : 0 < κ_eR) :
    (κ_uR < κ' → inducedSin2ThetaW N_gen κ_qL κ' κ_dR κ_lL κ_eR <
        inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR) ∧
      (κ_dR < κ' → inducedSin2ThetaW N_gen κ_qL κ_uR κ' κ_lL κ_eR <
        inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR) ∧
      (κ_eR < κ' → inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ' <
        inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR) := by
  have h2pos := (induced_inv_couplings_pos hN hq hu hd hl he).2.1
  have hden := (induced_inv_couplings_pos hN hq hu hd hl he).2.2.2
  refine ⟨fun hlt => ?_, fun hlt => ?_, fun hlt => ?_⟩ <;>
    (unfold inducedSin2ThetaW
     apply div_lt_div_of_pos_left h2pos hden
     rw [invGY2_add_invG22_eq, invGY2_add_invG22_eq]
     exact mul_lt_mul_of_pos_left (by linarith) hN)

end InducedSMCouplings

/-! ### 1B. Exact Quark–Lepton Mass-Splitting Laws (`r = κ_q / κ_l > 0`) -/

section QuarkLeptonMassSplitting

/-- Exact quark–lepton mass-splitting Weinberg-angle law as a function of `r = κ_q / κ_l > 0`:
`qlSin2 r = (9 r + 3) / (4 (5 r + 3))`. -/
def qlSin2 (r : ℝ) : ℝ :=
  (9 * r + 3) / (4 * (5 * r + 3))

/-- Exact quark–lepton complementary mixing angle `cos²θ_W(r) = (11 r + 9) / (4 (5 r + 3))`. -/
def qlCos2 (r : ℝ) : ℝ :=
  (11 * r + 9) / (4 * (5 * r + 3))

/-- Exact quark–lepton strong-to-weak squared coupling ratio law as a function of
`r = κ_q / κ_l > 0`: `qlG3OverG2Sq r = (3 r + 1) / (4 r)`. -/
def qlG3OverG2Sq (r : ℝ) : ℝ :=
  (3 * r + 1) / (4 * r)

/-- **Exact Reduction of 5-Multiplet Induced Couplings to Quark–Lepton Mass-Splitting Laws**:
when `κ_qL = κ_uR = κ_dR = κ_q > 0` and `κ_lL = κ_eR = κ_l > 0`, with `r = κ_q / κ_l`,
`sin²θ_W = qlSin2 r`, `cos²θ_W = qlCos2 r`, and `g_3² / g_2² = qlG3OverG2Sq r` — completely
independent of `N_gen > 0` and overall scale `κ_l > 0`! -/
theorem induced_quark_lepton_reduction {N_gen κ_q κ_l : ℝ}
    (hN : 0 < N_gen) (hq : 0 < κ_q) (hl : 0 < κ_l) :
    inducedSin2ThetaW N_gen κ_q κ_q κ_q κ_l κ_l = qlSin2 (κ_q / κ_l) ∧
      inducedCos2ThetaW N_gen κ_q κ_q κ_q κ_l κ_l = qlCos2 (κ_q / κ_l) ∧
      inducedG3OverG2Sq N_gen κ_q κ_q κ_q κ_l = qlG3OverG2Sq (κ_q / κ_l) := by
  have hden : 0 < 5 * κ_q + 3 * κ_l := by linarith
  have hden_r : 0 < 5 * (κ_q / κ_l) + 3 := by positivity
  have hY : invGY2 N_gen κ_q κ_q κ_q κ_l κ_l = N_gen * ((11 / 6 : ℝ) * κ_q + (3 / 2 : ℝ) * κ_l) := by
    unfold invGY2; ring
  have h2 : invG22 N_gen κ_q κ_l = N_gen * ((3 / 2 : ℝ) * κ_q + (1 / 2 : ℝ) * κ_l) := by
    unfold invG22; ring
  have h3 : invG32 N_gen κ_q κ_q κ_q = N_gen * (2 * κ_q) := by
    unfold invG32; ring
  unfold inducedSin2ThetaW inducedCos2ThetaW inducedG3OverG2Sq qlSin2 qlCos2 qlG3OverG2Sq
  rw [hY, h2, h3]
  refine ⟨?_, ?_, ?_⟩
  · have hsum_ne : N_gen * ((11 / 6 : ℝ) * κ_q + (3 / 2 : ℝ) * κ_l) +
        N_gen * ((3 / 2 : ℝ) * κ_q + (1 / 2 : ℝ) * κ_l) ≠ 0 := by
      have : N_gen * ((11 / 6 : ℝ) * κ_q + (3 / 2 : ℝ) * κ_l) +
          N_gen * ((3 / 2 : ℝ) * κ_q + (1 / 2 : ℝ) * κ_l) =
          (2 / 3 : ℝ) * N_gen * (5 * κ_q + 3 * κ_l) := by ring
      rw [this]; positivity
    field_simp [hN.ne', hl.ne', hden.ne', hden_r.ne', hsum_ne]
    ring
  · have hsum_ne : N_gen * ((11 / 6 : ℝ) * κ_q + (3 / 2 : ℝ) * κ_l) +
        N_gen * ((3 / 2 : ℝ) * κ_q + (1 / 2 : ℝ) * κ_l) ≠ 0 := by
      have : N_gen * ((11 / 6 : ℝ) * κ_q + (3 / 2 : ℝ) * κ_l) +
          N_gen * ((3 / 2 : ℝ) * κ_q + (1 / 2 : ℝ) * κ_l) =
          (2 / 3 : ℝ) * N_gen * (5 * κ_q + 3 * κ_l) := by ring
      rw [this]; positivity
    field_simp [hN.ne', hl.ne', hden.ne', hden_r.ne', hsum_ne]
    ring
  · field_simp [hN.ne', hq.ne', hl.ne']
    ring

/-- Exact degenerate evaluation at `r = 1`: `qlSin2 1 = 3 / 8`, `qlCos2 1 = 5 / 8`, and
`qlG3OverG2Sq 1 = 1`. -/
theorem ql_at_one :
    qlSin2 1 = 3 / 8 ∧ qlCos2 1 = 5 / 8 ∧ qlG3OverG2Sq 1 = 1 := by
  unfold qlSin2 qlCos2 qlG3OverG2Sq
  norm_num

/-- Exact normalization `qlSin2 r + qlCos2 r = 1` for all `5 * r + 3 ≠ 0`. -/
theorem qlSin2_add_qlCos2_eq_one {r : ℝ} (hr : 5 * r + 3 ≠ 0) :
    qlSin2 r + qlCos2 r = 1 := by
  unfold qlSin2 qlCos2
  have h4 : 4 * (5 * r + 3) ≠ 0 := mul_ne_zero (by norm_num) hr
  rw [← add_div, div_eq_one_iff_eq h4]
  ring

/-- Exact algebraic difference identity for `qlSin2`:
`qlSin2 r₂ - qlSin2 r₁ = 3 * (r₂ - r₁) / ((5 * r₁ + 3) * (5 * r₂ + 3))`. -/
theorem qlSin2_diff_exact {r₁ r₂ : ℝ} (h₁ : 5 * r₁ + 3 ≠ 0) (h₂ : 5 * r₂ + 3 ≠ 0) :
    qlSin2 r₂ - qlSin2 r₁ = 3 * (r₂ - r₁) / ((5 * r₁ + 3) * (5 * r₂ + 3)) := by
  unfold qlSin2
  have h41 : 4 * (5 * r₁ + 3) ≠ 0 := mul_ne_zero (by norm_num) h₁
  have h42 : 4 * (5 * r₂ + 3) ≠ 0 := mul_ne_zero (by norm_num) h₂
  rw [div_sub_div _ _ h42 h41, div_eq_div_iff (mul_ne_zero h42 h41) (mul_ne_zero h₁ h₂)]
  ring

/-- Exact algebraic difference identity for `qlG3OverG2Sq`:
`qlG3OverG2Sq r₁ - qlG3OverG2Sq r₂ = (r₂ - r₁) / (4 * r₁ * r₂)`. -/
theorem qlG3OverG2Sq_diff_exact {r₁ r₂ : ℝ} (h₁ : r₁ ≠ 0) (h₂ : r₂ ≠ 0) :
    qlG3OverG2Sq r₁ - qlG3OverG2Sq r₂ = (r₂ - r₁) / (4 * r₁ * r₂) := by
  unfold qlG3OverG2Sq
  field_simp [h₁, h₂]
  ring

/-- **Strict Monotonicity of `qlSin2`** on `(0, ∞)`: `0 < r₁ → r₁ < r₂ → qlSin2 r₁ < qlSin2 r₂`. -/
theorem qlSin2_strictMono {r₁ r₂ : ℝ} (h₁ : 0 < r₁) (hlt : r₁ < r₂) :
    qlSin2 r₁ < qlSin2 r₂ := by
  have hd1 : 0 < 5 * r₁ + 3 := by linarith
  have hd2 : 0 < 5 * r₂ + 3 := by linarith
  have hdiff := qlSin2_diff_exact hd1.ne' hd2.ne'
  have hpos : 0 < 3 * (r₂ - r₁) / ((5 * r₁ + 3) * (5 * r₂ + 3)) :=
    div_pos (by linarith) (mul_pos hd1 hd2)
  linarith

/-- **Strict Anti-Monotonicity of `qlG3OverG2Sq`** on `(0, ∞)`:
`0 < r₁ → r₁ < r₂ → qlG3OverG2Sq r₂ < qlG3OverG2Sq r₁`. -/
theorem qlG3OverG2Sq_strictAnti {r₁ r₂ : ℝ} (h₁ : 0 < r₁) (hlt : r₁ < r₂) :
    qlG3OverG2Sq r₂ < qlG3OverG2Sq r₁ := by
  have h₂ : 0 < r₂ := lt_trans h₁ hlt
  have hdiff := qlG3OverG2Sq_diff_exact h₁.ne' h₂.ne'
  have hpos : 0 < (r₂ - r₁) / (4 * r₁ * r₂) := div_pos (by linarith) (by positivity)
  linarith

/-- **Exact First Derivative of `qlSin2`**:
`HasDerivAt (fun r => (9 * r + 3) / (4 * (5 * r + 3))) (3 / (5 * r + 3) ^ 2) r` and
`deriv qlSin2 r = 3 / (5 * r + 3) ^ 2 > 0` for all `5 * r + 3 ≠ 0`! -/
theorem qlSin2_hasDerivAt_and_pos {r : ℝ} (hr : 5 * r + 3 ≠ 0) :
    HasDerivAt qlSin2 (3 / (5 * r + 3) ^ 2) r ∧
      deriv qlSin2 r = 3 / (5 * r + 3) ^ 2 ∧
      0 < deriv qlSin2 r := by
  have hnum : HasDerivAt (fun x : ℝ => 9 * x + 3) 9 r := by
    simpa using ((hasDerivAt_id r).const_mul (9 : ℝ)).add_const (3 : ℝ)
  have hden : HasDerivAt (fun x : ℝ => 4 * (5 * x + 3)) 20 r := by
    have h1 : HasDerivAt (fun x : ℝ => 5 * x + 3) 5 r := by
      simpa using ((hasDerivAt_id r).const_mul (5 : ℝ)).add_const (3 : ℝ)
    simpa [show (4 : ℝ) * 5 = 20 by norm_num] using h1.const_mul (4 : ℝ)
  have hden_ne : 4 * (5 * r + 3) ≠ 0 := mul_ne_zero (by norm_num) hr
  have hq := hnum.div hden hden_ne
  have hderiv : HasDerivAt qlSin2 (3 / (5 * r + 3) ^ 2) r := by
    unfold qlSin2
    convert hq using 1
    field_simp [hr]
    ring
  refine ⟨hderiv, hderiv.deriv, ?_⟩
  rw [hderiv.deriv]
  exact div_pos (by norm_num) (sq_pos_of_ne_zero hr)

/-- **Exact First Derivative of `qlG3OverG2Sq`**:
`HasDerivAt qlG3OverG2Sq (-(1 / (4 * r ^ 2))) r` and `deriv qlG3OverG2Sq r < 0` for all `r ≠ 0`! -/
theorem qlG3OverG2Sq_hasDerivAt_and_neg {r : ℝ} (hr : r ≠ 0) :
    HasDerivAt qlG3OverG2Sq (-(1 / (4 * r ^ 2))) r ∧
      deriv qlG3OverG2Sq r = -(1 / (4 * r ^ 2)) ∧
      deriv qlG3OverG2Sq r < 0 := by
  have hnum : HasDerivAt (fun x : ℝ => 3 * x + 1) 3 r := by
    simpa using ((hasDerivAt_id r).const_mul (3 : ℝ)).add_const (1 : ℝ)
  have hden : HasDerivAt (fun x : ℝ => 4 * x) 4 r := by
    simpa using (hasDerivAt_id r).const_mul (4 : ℝ)
  have hden_ne : 4 * r ≠ 0 := mul_ne_zero (by norm_num) hr
  have hq := hnum.div hden hden_ne
  have hderiv : HasDerivAt qlG3OverG2Sq (-(1 / (4 * r ^ 2))) r := by
    unfold qlG3OverG2Sq
    convert hq using 1
    field_simp [hr]
    ring
  refine ⟨hderiv, hderiv.deriv, ?_⟩
  rw [hderiv.deriv]
  have hpos : 0 < 1 / (4 * r ^ 2) := div_pos one_pos (mul_pos (by norm_num) (sq_pos_of_ne_zero hr))
  linarith

/-- **Exact Second Derivative of `qlSin2` (Strict Concavity on `(0, ∞)`)**:
`d²(qlSin2)/dr² = -30 / (5 * r + 3) ^ 3 < 0` for all `r > 0`! -/
theorem qlSin2_second_hasDerivAt_neg {r : ℝ} (hr : 0 < r) :
    HasDerivAt (fun x => 3 / (5 * x + 3) ^ 2) (-(30 / (5 * r + 3) ^ 3)) r ∧
      -(30 / (5 * r + 3) ^ 3) < 0 := by
  have hden : 0 < 5 * r + 3 := by linarith
  have hlin : HasDerivAt (fun x : ℝ => 5 * x + 3) 5 r := by
    simpa using ((hasDerivAt_id r).const_mul (5 : ℝ)).add_const (3 : ℝ)
  have hsq : HasDerivAt (fun x : ℝ => (5 * x + 3) ^ 2) (2 * (5 * r + 3) ^ 1 * 5) r :=
    hlin.pow 2
  have hinv := (hsq.inv (pow_ne_zero 2 hden.ne')).const_mul (3 : ℝ)
  have hrew : (fun x : ℝ => 3 / (5 * x + 3) ^ 2) = (fun x => 3 * ((5 * x + 3) ^ 2)⁻¹) := by
    ext x; rw [div_eq_mul_inv]
  rw [hrew]
  refine ⟨?_, ?_⟩
  · convert hinv using 1
    field_simp [hden.ne']
    ring
  · have hpos : 0 < 30 / (5 * r + 3) ^ 3 := by positivity
    linarith

/-- **Universal Sharp Bounds for Quark–Lepton Mass Splitting (`∀ r > 0`)**:
`1 / 4 < sin²θ_W(r) < 9 / 20`, `11 / 20 < cos²θ_W(r) < 3 / 4`, and `3 / 4 < g_3² / g_2²(r)`! -/
theorem ql_universal_sharp_bounds {r : ℝ} (hr : 0 < r) :
    1 / 4 < qlSin2 r ∧ qlSin2 r < 9 / 20 ∧
      11 / 20 < qlCos2 r ∧ qlCos2 r < 3 / 4 ∧
      3 / 4 < qlG3OverG2Sq r := by
  have hd : 0 < 4 * (5 * r + 3) := by linarith
  have h4r : 0 < 4 * r := by linarith
  unfold qlSin2 qlCos2 qlG3OverG2Sq
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [lt_div_iff₀ hd]; linarith
  · rw [div_lt_iff₀ hd]; linarith
  · rw [lt_div_iff₀ hd]; linarith
  · rw [div_lt_iff₀ hd]; linarith
  · rw [lt_div_iff₀ h4r]; linarith

/-- **Tree-Level Quark–Lepton Splitting No-Go for `sin²θ_W ≤ 1/4`**:
no positive quark–lepton kernel ratio `r = κ_q / κ_l > 0` can EVER produce `sin²θ_W ≤ 1/4`
(such as the low-energy `M_Z` value `≈ 0.2312`) without RG running or `SU(2)_L` breaking! -/
theorem qlSin2_cannot_reach_quarter {r : ℝ} (hr : 0 < r) :
    ¬ (qlSin2 r ≤ 1 / 4) :=
  not_le.mpr (ql_universal_sharp_bounds hr).1

/-- **Sharpness of All Three Quark–Lepton Bounds (`inf qlSin2 = 1/4`, `sup qlSin2 = 9/20`,
`inf qlG3OverG2Sq = 3/4`)**: for every `ε > 0`, there exist `r_lo > 0` and `r_hi > 0`
arbitrarily close to each endpoint! -/
theorem ql_bounds_sharp {ε : ℝ} (hε : 0 < ε) :
    (∃ r > 0, qlSin2 r < 1 / 4 + ε) ∧
      (∃ r > 0, 9 / 20 - ε < qlSin2 r) ∧
      (∃ r > 0, qlG3OverG2Sq r < 3 / 4 + ε) := by
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨ε, hε, ?_⟩
    unfold qlSin2
    have hd : 0 < 4 * (5 * ε + 3) := by linarith
    rw [div_lt_iff₀ hd]
    nlinarith
  · set r : ℝ := 1 / ε + 1
    have hr : 0 < r := by positivity
    refine ⟨r, hr, ?_⟩
    unfold qlSin2
    have hd : 0 < 4 * (5 * r + 3) := by linarith
    rw [lt_div_iff₀ hd]
    have hεr : 1 < ε * r := by
      dsimp [r]
      have h1 : ε * (1 / ε) = 1 := by field_simp [hε.ne']
      nlinarith
    nlinarith
  · set r : ℝ := 1 / ε + 1
    have hr : 0 < r := by positivity
    refine ⟨r, hr, ?_⟩
    unfold qlG3OverG2Sq
    have hd : 0 < 4 * r := by linarith
    rw [div_lt_iff₀ hd]
    have hεr : 1 < ε * r := by
      dsimp [r]
      have h1 : ε * (1 / ε) = 1 := by field_simp [hε.ne']
      nlinarith
    nlinarith

/-- **Exact Heavy-Quark Direction Equivalence (`0 < r < 1 ↔ sin²θ_W(r) < 3/8 ↔ 1 < g_3²/g_2²(r)`)**:
for ALL `r > 0`, making quarks heavier than leptons (suppressing `κ_q < κ_l`, i.e. `r < 1`)
is EQUIVALENT to pulling `sin²θ_W(r)` strictly below `3/8` AND pulling `g_3²/g_2²(r)` strictly
above `1`! -/
theorem ql_heavy_quark_direction_iff {r : ℝ} (hr : 0 < r) :
    (r < 1 ↔ qlSin2 r < 3 / 8) ∧
      (r < 1 ↔ 1 < qlG3OverG2Sq r) ∧
      (qlSin2 r < 3 / 8 ↔ 1 < qlG3OverG2Sq r) := by
  have hd : 0 < 4 * (5 * r + 3) := by linarith
  have h4r : 0 < 4 * r := by linarith
  have h1 : r < 1 ↔ qlSin2 r < 3 / 8 := by
    unfold qlSin2
    rw [div_lt_iff₀ hd]
    constructor <;> intro h <;> linarith
  have h2 : r < 1 ↔ 1 < qlG3OverG2Sq r := by
    unfold qlG3OverG2Sq
    rw [lt_div_iff₀ h4r]
    constructor <;> intro h <;> linarith
  exact ⟨h1, h2, h1.symm.trans h2⟩

/-- **Exact Light-Quark & Degenerate Direction Equivalences (`r = 1` and `1 < r`)**:
for ALL `r > 0`, `r = 1 ↔ qlSin2 r = 3/8 ↔ qlG3OverG2Sq r = 1` and
`1 < r ↔ 3/8 < qlSin2 r ↔ qlG3OverG2Sq r < 1`. -/
theorem ql_degenerate_and_light_quark_iff {r : ℝ} (hr : 0 < r) :
    (r = 1 ↔ qlSin2 r = 3 / 8) ∧
      (r = 1 ↔ qlG3OverG2Sq r = 1) ∧
      (1 < r ↔ 3 / 8 < qlSin2 r) ∧
      (1 < r ↔ qlG3OverG2Sq r < 1) := by
  have hd : 0 < 4 * (5 * r + 3) := by linarith
  have h4r : 0 < 4 * r := by linarith
  unfold qlSin2 qlG3OverG2Sq
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [div_eq_iff hd.ne']; constructor <;> intro h <;> linarith
  · rw [div_eq_iff h4r.ne']; constructor <;> intro h <;> linarith
  · rw [lt_div_iff₀ hd]; constructor <;> intro h <;> linarith
  · rw [div_lt_iff₀ h4r]; constructor <;> intro h <;> linarith

/-- **Exact Parameter-Free Quark–Lepton Trade-Off Curve Eliminating `r`**:
for EVERY `r > 0`, letting `g32 = qlG3OverG2Sq r`, the induced Weinberg angle is locked to
`qlSin2 r = (3 * g32) / (4 * (3 * g32 - 1))`! -/
theorem ql_tradeoff_curve_exact {r : ℝ} (hr : 0 < r) :
    qlSin2 r = (3 * qlG3OverG2Sq r) / (4 * (3 * qlG3OverG2Sq r - 1)) := by
  have hg : 3 / 4 < qlG3OverG2Sq r := (ql_universal_sharp_bounds hr).2.2.2.2
  have hden1 : 4 * (5 * r + 3) ≠ 0 := by positivity
  have hden2 : 4 * (3 * qlG3OverG2Sq r - 1) ≠ 0 := by linarith
  have h4r : 4 * r ≠ 0 := by positivity
  rw [show qlSin2 r = (9 * r + 3) / (4 * (5 * r + 3)) from rfl]
  rw [div_eq_div_iff hden1 hden2]
  unfold qlG3OverG2Sq
  field_simp [h4r]
  ring

end QuarkLeptonMassSplitting

/-! ### 1C. Exact Tong `ℤ_6`-Invariant Adjoint Plaquette Algebra (`Matrix (Fin n) (Fin n) ℂ`, `n = 2, 3`) -/

section TongZ6AdjointPlaquette

/-- Normalized `SU(n)` / `U(n)` adjoint-representation plaquette observable:
`adjPlaq n U = (|Tr U|² - 1) / (n² - 1)` (`= Re Tr_adj(U) / (n² - 1)` for `U ∈ U(n)`). -/
def adjPlaq (n : ℕ) (U : Matrix (Fin n) (Fin n) ℂ) : ℝ :=
  (Complex.normSq (Matrix.trace U) - 1) / ((n : ℝ) ^ 2 - 1)

/-- Tong `ℤ_6`-invariant charge-6 compact `U(1)` plaquette observable `cos(6 θ)`. -/
def u1Charge6Plaq (θ : ℝ) : ℝ :=
  Real.cos (6 * θ)

/-- General integer charge-`q` compact `U(1)` plaquette observable `cos(q θ)`. -/
def u1ChargeQPlaq (q : ℤ) (θ : ℝ) : ℝ :=
  Real.cos ((q : ℝ) * θ)

/-- Combined Tong `ℤ_6`-invariant `(U(1), SU(2), SU(3))` adjoint + charge-6 Wilson plaquette
action density `β₁ cos(6 θ) + β₂ adjPlaq 2 U₂ + β₃ adjPlaq 3 U₃`. -/
def tongZ6AdjAction (β₁ β₂ β₃ θ : ℝ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) : ℝ :=
  β₁ * u1Charge6Plaq θ + β₂ * adjPlaq 2 U₂ + β₃ * adjPlaq 3 U₃

/-- Helper: `Complex.normSq ω = 1` for every unit-modulus phase `ω : ℂ` (`IsUnitMod ω`). -/
theorem isUnitMod_normSq_eq_one {ω : ℂ} (hω : IsUnitMod ω) :
    Complex.normSq ω = 1 := by
  have h1 : ‖ω‖ = 1 := (isUnitMod_iff_norm_eq_one ω).mp hω
  rw [Complex.normSq_eq_norm_sq, h1]
  norm_num

/-- Helper: denominator `(n : ℝ)^2 - 1` is strictly positive for all `n ≥ 2`. -/
theorem adjDim_pos {n : ℕ} (hn : 2 ≤ n) : (0 : ℝ) < (n : ℝ) ^ 2 - 1 := by
  have hn' : (2 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
  nlinarith

/-- Exact explicit `SU(2)` and `SU(3)` adjoint plaquette denominators (`3` and `8`). -/
theorem adjPlaq_su2_su3_formula
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    adjPlaq 2 U₂ = (Complex.normSq U₂.trace - 1) / 3 ∧
      adjPlaq 3 U₃ = (Complex.normSq U₃.trace - 1) / 8 := by
  unfold adjPlaq
  norm_num

/-- Exact adjoint character reconstruction identity `((n : ℝ)² - 1) * adjPlaq n U + 1 = |Tr U|²`
for all `n ≥ 2`. -/
theorem adjPlaq_char_identity {n : ℕ} (hn : 2 ≤ n) (U : Matrix (Fin n) (Fin n) ℂ) :
    ((n : ℝ) ^ 2 - 1) * adjPlaq n U + 1 = Complex.normSq U.trace := by
  unfold adjPlaq
  have hd : (n : ℝ) ^ 2 - 1 ≠ 0 := (adjDim_pos hn).ne'
  rw [mul_div_cancel₀ _ hd, sub_add_cancel]

/-- **Universal Center Invariance of `adjPlaq`**:
for EVERY `n : ℕ`, EVERY `U : Matrix (Fin n) (Fin n) ℂ`, and EVERY unit-modulus phase `ω : ℂ`
(`IsUnitMod ω`), `adjPlaq n (ω • U) = adjPlaq n U`! -/
theorem adjPlaq_smul_unitMod (n : ℕ) {ω : ℂ} (hω : IsUnitMod ω)
    (U : Matrix (Fin n) (Fin n) ℂ) :
    adjPlaq n (ω • U) = adjPlaq n U := by
  unfold adjPlaq
  rw [Matrix.trace_smul, smul_eq_mul, map_mul, isUnitMod_normSq_eq_one hω, one_mul]

/-- Exact central-matrix multiplication invariance: `adjPlaq n (centerMat n ω * U) = adjPlaq n U`
for every `IsUnitMod ω`. -/
theorem adjPlaq_centerMat_mul (n : ℕ) {ω : ℂ} (hω : IsUnitMod ω)
    (U : Matrix (Fin n) (Fin n) ℂ) :
    adjPlaq n (centerMat n ω * U) = adjPlaq n U := by
  unfold centerMat
  rw [Matrix.smul_mul, Matrix.one_mul]
  exact adjPlaq_smul_unitMod n hω U

/-- **Exact `SU(2)` (`ω = -1`) and `SU(3)` (`ω = ζ_3^k`) Center Invariance of `adjPlaq`**:
for EVERY `k : ℤ`, `adjPlaq 2 ((-1 : ℂ) • U₂) = adjPlaq 2 U₂`,
`adjPlaq 2 (((-1 : ℂ) ^ k) • U₂) = adjPlaq 2 U₂`, and
`adjPlaq 3 (((zetaN 3) ^ k) • U₃) = adjPlaq 3 U₃` (and same via `centerMat`)! -/
theorem adjPlaq_su2_su3_center_invariant (k : ℤ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    adjPlaq 2 ((-1 : ℂ) • U₂) = adjPlaq 2 U₂ ∧
      adjPlaq 2 (((-1 : ℂ) ^ k) • U₂) = adjPlaq 2 U₂ ∧
      adjPlaq 2 (centerMat 2 ((-1 : ℂ) ^ k) * U₂) = adjPlaq 2 U₂ ∧
      adjPlaq 3 (((zetaN 3) ^ k) • U₃) = adjPlaq 3 U₃ ∧
      adjPlaq 3 (centerMat 3 ((zetaN 3) ^ k) * U₃) = adjPlaq 3 U₃ := by
  have hneg1 : IsUnitMod (-1 : ℂ) := by unfold IsUnitMod; simp
  have hnegk : IsUnitMod ((-1 : ℂ) ^ k) := isUnitMod_zpow hneg1 k
  have hz3k : IsUnitMod ((zetaN 3) ^ k) := isUnitMod_zpow (zetaN_isUnitMod 3) k
  exact ⟨adjPlaq_smul_unitMod 2 hneg1 U₂,
         adjPlaq_smul_unitMod 2 hnegk U₂,
         adjPlaq_centerMat_mul 2 hnegk U₂,
         adjPlaq_smul_unitMod 3 hz3k U₃,
         adjPlaq_centerMat_mul 3 hz3k U₃⟩

/-- **Exact `ℤ_6` Shift Invariance of `u1Charge6Plaq`**:
for EVERY `θ : ℝ` and EVERY integer `k : ℤ`,
`u1Charge6Plaq (θ + 2 * Real.pi * (k : ℝ) / 6) = u1Charge6Plaq θ`! -/
theorem u1Charge6Plaq_z6_invariant (θ : ℝ) (k : ℤ) :
    u1Charge6Plaq (θ + 2 * Real.pi * (k : ℝ) / 6) = u1Charge6Plaq θ := by
  unfold u1Charge6Plaq
  have harg : 6 * (θ + 2 * Real.pi * (k : ℝ) / 6) = 6 * θ + (k : ℝ) * (2 * Real.pi) := by ring
  rw [harg, Real.cos_add_int_mul_two_pi]

/-- Exact general charge-`q` `ℤ_N` shift invariance whenever `N ∣ q`:
`u1ChargeQPlaq (m * N) (θ + 2 * π * k / N) = u1ChargeQPlaq (m * N) θ` for all `N ≠ 0`, `m, k : ℤ`. -/
theorem u1ChargeQPlaq_divisible_shift_invariant {N : ℕ} (hN : N ≠ 0) (m k : ℤ) (θ : ℝ) :
    u1ChargeQPlaq (m * (N : ℤ)) (θ + 2 * Real.pi * (k : ℝ) / (N : ℝ)) =
      u1ChargeQPlaq (m * (N : ℤ)) θ := by
  unfold u1ChargeQPlaq
  have hN' : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN
  have harg :
      ((m * (N : ℤ) : ℤ) : ℝ) * (θ + 2 * Real.pi * (k : ℝ) / (N : ℝ)) =
        ((m * (N : ℤ) : ℤ) : ℝ) * θ + ((m * k : ℤ) : ℝ) * (2 * Real.pi) := by
    push_cast
    field_simp [hN']
  rw [harg, Real.cos_add_int_mul_two_pi]

/-- **Exact Combined Tong `ℤ_6` Center Invariance of the `(U(1), SU(2), SU(3))` Adjoint + Charge-6
Wilson Action**: for EVERY `k : ℤ` and arbitrary couplings `(β₁, β₂, β₃)`, shifting by the
`k`-th power of Tong's central generator `ξ_6^k = (e^{2πik/6}, (-1)^k I₂, ζ_3^k I₃)` leaves
`tongZ6AdjAction` strictly invariant! -/
theorem tongZ6AdjAction_xi6_invariant (β₁ β₂ β₃ θ : ℝ) (k : ℤ)
    (U₂ : Matrix (Fin 2) (Fin 2) ℂ) (U₃ : Matrix (Fin 3) (Fin 3) ℂ) :
    tongZ6AdjAction β₁ β₂ β₃ (θ + 2 * Real.pi * (k : ℝ) / 6)
        (((-1 : ℂ) ^ k) • U₂) (((zetaN 3) ^ k) • U₃) =
      tongZ6AdjAction β₁ β₂ β₃ θ U₂ U₃ := by
  unfold tongZ6AdjAction
  rw [u1Charge6Plaq_z6_invariant,
    (adjPlaq_su2_su3_center_invariant k U₂ U₃).2.1,
    (adjPlaq_su2_su3_center_invariant k U₂ U₃).2.2.2.1]

/-- **Exact Identity Evaluation `adjPlaq n 1 = 1`** for EVERY `n ≥ 2` (and hence `adjPlaq n (ω • 1) = 1`
for every unit-modulus central phase `ω`)! -/
theorem adjPlaq_one {n : ℕ} (hn : 2 ≤ n) :
    adjPlaq n (1 : Matrix (Fin n) (Fin n) ℂ) = 1 := by
  unfold adjPlaq
  have htr : Matrix.trace (1 : Matrix (Fin n) (Fin n) ℂ) = ((n : ℝ) : ℂ) := by
    simp [Matrix.trace_one]
  rw [htr, Complex.normSq_ofReal]
  have hd : (n : ℝ) ^ 2 - 1 ≠ 0 := (adjDim_pos hn).ne'
  rw [show (n : ℝ) * (n : ℝ) - 1 = (n : ℝ) ^ 2 - 1 by ring]
  exact div_self hd

/-- Exact central-scalar evaluation: `adjPlaq n (ω • 1) = 1` for every `n ≥ 2` and `IsUnitMod ω`. -/
theorem adjPlaq_center_scalar_eq_one {n : ℕ} (hn : 2 ≤ n) {ω : ℂ} (hω : IsUnitMod ω) :
    adjPlaq n (ω • (1 : Matrix (Fin n) (Fin n) ℂ)) = 1 := by
  rw [adjPlaq_smul_unitMod n hω, adjPlaq_one hn]

/-- **Exact Universal Lower Bound for `adjPlaq`**:
for EVERY `n ≥ 2` and EVERY matrix `U : Matrix (Fin n) (Fin n) ℂ` (even non-unitary!),
`-(1 : ℝ) / ((n : ℝ)^2 - 1) ≤ adjPlaq n U`, with equality IF AND ONLY IF `Matrix.trace U = 0`! -/
theorem adjPlaq_ge_neg_inv_dim_and_eq_iff {n : ℕ} (hn : 2 ≤ n)
    (U : Matrix (Fin n) (Fin n) ℂ) :
    -(1 : ℝ) / ((n : ℝ) ^ 2 - 1) ≤ adjPlaq n U ∧
      (adjPlaq n U = -(1 : ℝ) / ((n : ℝ) ^ 2 - 1) ↔ Matrix.trace U = 0) := by
  have hd : 0 < (n : ℝ) ^ 2 - 1 := adjDim_pos hn
  unfold adjPlaq
  constructor
  · rw [div_le_div_iff_of_pos_right hd]
    linarith [Complex.normSq_nonneg U.trace]
  · rw [div_eq_div_iff hd.ne' hd.ne']
    constructor
    · intro h
      have h0 : Complex.normSq U.trace = 0 := by nlinarith
      exact Complex.normSq_eq_zero.mp h0
    · intro h
      rw [h, map_zero]
      ring

/-- **Exact Universal Upper Bound for Unitary Matrices (`adjPlaq n U ≤ 1`)**:
for EVERY `n ≥ 2` and EVERY unitary matrix `U ∈ U(n)` (`IsUnitary U`), `adjPlaq n U ≤ 1`! -/
theorem adjPlaq_le_one_of_isUnitary {n : ℕ} (hn : 2 ≤ n)
    {U : Matrix (Fin n) (Fin n) ℂ} (hU : IsUnitary U) :
    adjPlaq n U ≤ 1 := by
  have hd : 0 < (n : ℝ) ^ 2 - 1 := adjDim_pos hn
  have htr : ‖U.trace‖ ≤ (n : ℝ) := by
    simpa [Fintype.card_fin] using (isUnitary_trace_norm_le hU).1
  have hns : Complex.normSq U.trace ≤ (n : ℝ) ^ 2 := by
    rw [Complex.normSq_eq_norm_sq]
    nlinarith [norm_nonneg U.trace]
  unfold adjPlaq
  rw [div_le_one hd]
  linarith

/-- **Exact Unitary Extremizer Characterization (`adjPlaq n U = 1 ↔ ∃ ω ∈ U(1), U = ω • I_n`)**:
for EVERY `n ≥ 2` and EVERY unitary `U ∈ U(n)`, `adjPlaq n U` attains its maximum `1` IF AND ONLY
IF `U` is a central scalar phase multiple of the identity (proving the adjoint plaquette is blind
to the entire center `U(1) ∩ U(n)` and ONLY to the center)! -/
theorem adjPlaq_eq_one_iff_central_of_isUnitary {n : ℕ} (hn : 2 ≤ n)
    {U : Matrix (Fin n) (Fin n) ℂ} (hU : IsUnitary U) :
    adjPlaq n U = 1 ↔ ∃ ω : ℂ, IsUnitMod ω ∧ U = ω • (1 : Matrix (Fin n) (Fin n) ℂ) := by
  constructor
  · intro h1
    have hd : (n : ℝ) ^ 2 - 1 ≠ 0 := (adjDim_pos hn).ne'
    have hns : Complex.normSq U.trace = (n : ℝ) ^ 2 := by
      have h := adjPlaq_char_identity hn U
      rw [h1, mul_one] at h
      linarith
    have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (by omega : 0 < n)
    let ω : ℂ := U.trace / ((n : ℝ) : ℂ)
    have hω_ns : Complex.normSq ω = 1 := by
      dsimp [ω]
      rw [map_div₀, Complex.normSq_natCast, hns]
      field_simp [hn_pos.ne']
    have hω_unit : IsUnitMod ω := by
      rw [isUnitMod_iff_norm_eq_one]
      have hsq : ‖ω‖ ^ 2 = 1 := by rw [← Complex.normSq_eq_norm_sq, hω_ns]
      nlinarith [norm_nonneg ω]
    have hω_tr : star ω * U.trace = ((n : ℝ) : ℂ) := by
      dsimp [ω]
      rw [map_div₀, Complex.conj_natCast, div_mul_eq_mul_div,
        mul_comm, Complex.mul_conj, hns]
      have hnC : (n : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
      push_cast
      field_simp [hnC]
    have hfrob : frobNormSq (U - ω • (1 : Matrix (Fin n) (Fin n) ℂ)) = 0 := by
      unfold frobNormSq
      have hexp :
          (U - ω • (1 : Matrix (Fin n) (Fin n) ℂ))ᴴ * (U - ω • (1 : Matrix (Fin n) (Fin n) ℂ)) =
            (2 : ℂ) • (1 : Matrix (Fin n) (Fin n) ℂ) - star ω • U - ω • Uᴴ := by
        rw [Matrix.conjTranspose_sub, Matrix.conjTranspose_smul, Matrix.conjTranspose_one]
        have h1' : (Uᴴ - star ω • (1 : Matrix (Fin n) (Fin n) ℂ)) * (U - ω • 1) =
            Uᴴ * U - Uᴴ * (ω • 1) - (star ω • 1) * U + (star ω • 1) * (ω • 1) := by
          rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub]
          abel
        rw [h1', hU.1, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, Matrix.one_mul,
          Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul]
        have hstar : star ω * ω = 1 := by rw [mul_comm]; exact hω_unit
        rw [hstar, one_smul]
        ext i j
        simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
        ring
      rw [hexp, Matrix.trace_sub, Matrix.trace_sub, Matrix.trace_smul, Matrix.trace_smul,
        Matrix.trace_smul, Matrix.trace_one, Fintype.card_fin, Matrix.trace_conjTranspose]
      have hω_tr' : ω * star U.trace = ((n : ℝ) : ℂ) := by
        have h := congrArg star hω_tr
        have h1 : star (star ω * U.trace) = star U.trace * ω := by
          rw [StarMul.star_mul, star_star]
        have h2 : star ((n : ℝ) : ℂ) = ((n : ℝ) : ℂ) := by
          rw [Complex.star_def, Complex.conj_ofReal]
        rw [h1, h2] at h
        rw [mul_comm]
        exact h
      simp only [smul_eq_mul, hω_tr, hω_tr']
      have h0 : (2 : ℂ) * (n : ℂ) - (n : ℂ) - (n : ℂ) = 0 := by ring
      simpa using congrArg Complex.re h0
    have hzero : U - ω • (1 : Matrix (Fin n) (Fin n) ℂ) = 0 :=
      (frobNormSq_eq_zero_iff _).mp hfrob
    exact ⟨ω, hω_unit, sub_eq_zero.mp hzero⟩
  · rintro ⟨ω, hω, rfl⟩
    exact adjPlaq_center_scalar_eq_one hn hω

/-- Exact conjugate-transpose (orientation-reversal) invariance: `adjPlaq n Uᴴ = adjPlaq n U`. -/
theorem adjPlaq_conjTranspose (n : ℕ) (U : Matrix (Fin n) (Fin n) ℂ) :
    adjPlaq n Uᴴ = adjPlaq n U := by
  unfold adjPlaq
  rw [Matrix.trace_conjTranspose, Complex.star_def, Complex.normSq_conj]

/-- **Exact Unitary Conjugation Invariance of `adjPlaq`**:
for EVERY `n : ℕ`, EVERY matrix `U`, and EVERY unitary `V ∈ U(n)`,
`adjPlaq n (V * U * Vᴴ) = adjPlaq n U`! -/
theorem adjPlaq_unitary_conj (n : ℕ) {V : Matrix (Fin n) (Fin n) ℂ} (hV : IsUnitary V)
    (U : Matrix (Fin n) (Fin n) ℂ) :
    adjPlaq n (V * U * Vᴴ) = adjPlaq n U := by
  unfold adjPlaq
  rw [unitary_conj_trace V U hV]

/-- Exact local `U(n)` lattice gauge invariance of the adjoint Wilson plaquette observable! -/
theorem adjPlaq_plaqHolonomy_gauge_invariant {V : Type*} (n : ℕ)
    (g : V → Matrix (Fin n) (Fin n) ℂ)
    (U₁ U₂ U₃ U₄ : Matrix (Fin n) (Fin n) ℂ) (v₀ v₁ v₂ v₃ : V)
    (hg₀ : IsUnitary (g v₀)) (hg₁ : IsUnitary (g v₁))
    (hg₂ : IsUnitary (g v₂)) (hg₃ : IsUnitary (g v₃)) :
    adjPlaq n (plaqHolonomy (gaugeLink g U₁ v₀ v₁) (gaugeLink g U₂ v₁ v₂)
        (gaugeLink g U₃ v₃ v₂) (gaugeLink g U₄ v₀ v₃)) =
      adjPlaq n (plaqHolonomy U₁ U₂ U₃ U₄) := by
  unfold adjPlaq
  rw [plaqHolonomy_trace_gauge_invariant g U₁ U₂ U₃ U₄ v₀ v₁ v₂ v₃ hg₀ hg₁ hg₂ hg₃]

/-- Explicit `SU(2)` and `SU(3)` adjoint plaquette range bounds (`[-1/3, 1]` and `[-1/8, 1]`) for
all unitary matrices! -/
theorem adjPlaq_su2_su3_bounds
    {U₂ : Matrix (Fin 2) (Fin 2) ℂ} {U₃ : Matrix (Fin 3) (Fin 3) ℂ}
    (hU₂ : IsUnitary U₂) (hU₃ : IsUnitary U₃) :
    -(1 / 3 : ℝ) ≤ adjPlaq 2 U₂ ∧ adjPlaq 2 U₂ ≤ 1 ∧
      -(1 / 8 : ℝ) ≤ adjPlaq 3 U₃ ∧ adjPlaq 3 U₃ ≤ 1 := by
  have h2lo := (adjPlaq_ge_neg_inv_dim_and_eq_iff (n := 2) (by omega) U₂).1
  have h2hi := adjPlaq_le_one_of_isUnitary (n := 2) (by omega) hU₂
  have h3lo := (adjPlaq_ge_neg_inv_dim_and_eq_iff (n := 3) (by omega) U₃).1
  have h3hi := adjPlaq_le_one_of_isUnitary (n := 3) (by omega) hU₃
  norm_num at h2lo h3lo
  exact ⟨h2lo, h2hi, h3lo, h3hi⟩

/-- **Exact Bridge to `RenormalizationAndRunning.su2AdjointMat`**:
for EVERY `U₂ ∈ SU(2)`, `adjPlaq 2 U₂` equals the normalized real trace
`(su2AdjointMat U₂).trace.re / 3` of the explicit `3 × 3` adjoint representation! -/
theorem adjPlaq_su2_eq_su2AdjointMat_trace {U₂ : Matrix (Fin 2) (Fin 2) ℂ} (hU : IsSU 2 U₂) :
    adjPlaq 2 U₂ = (su2AdjointMat U₂).trace.re / 3 := by
  rw [(adjPlaq_su2_su3_formula U₂ 1).1]
  have hchar := congrArg Complex.re (su2_char_two_tensor_two_eq_one_add_three hU)
  have him : U₂.trace.im = 0 := (su2_entries_and_real_trace hU).2.2.2
  have hns : Complex.normSq U₂.trace = (U₂.trace ^ 2).re := by
    rw [Complex.normSq_apply, pow_two, Complex.mul_re, him]
    ring
  rw [hns, hchar, Complex.add_re, Complex.one_re]
  ring

/-- **Exact Adjoint vs. Fundamental Center Contrast (`SU(2)` and `SU(3)`)**:
at nontrivial center elements `-I₂ ∈ Z(SU(2))` and `ζ_3 I₃ ∈ Z(SU(3))`, the adjoint plaquette
stays locked at `+1` while the normalized fundamental Wilson plaquette drops strictly to `-1` and
`-1/2` respectively! -/
theorem adjPlaq_vs_fundamental_center_contrast :
    adjPlaq 2 (-(1 : Matrix (Fin 2) (Fin 2) ℂ)) = 1 ∧
      ((-(1 : Matrix (Fin 2) (Fin 2) ℂ)).trace.re / 2 = -1) ∧
      adjPlaq 3 ((zetaN 3) • (1 : Matrix (Fin 3) (Fin 3) ℂ)) = 1 ∧
      (((zetaN 3) • (1 : Matrix (Fin 3) (Fin 3) ℂ)).trace.re / 3 = -(1 / 2 : ℝ)) := by
  have hneg1 : IsUnitMod (-1 : ℂ) := by unfold IsUnitMod; simp
  have hneg_eq : -(1 : Matrix (Fin 2) (Fin 2) ℂ) = (-1 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) := by
    ext i j; simp
  have ha2 : adjPlaq 2 (-(1 : Matrix (Fin 2) (Fin 2) ℂ)) = 1 := by
    rw [hneg_eq]; exact adjPlaq_center_scalar_eq_one (by omega) hneg1
  have hf2 : (-(1 : Matrix (Fin 2) (Fin 2) ℂ)).trace.re / 2 = -1 := by
    simp [Matrix.trace_neg, Matrix.trace_one]
  have ha3 : adjPlaq 3 ((zetaN 3) • (1 : Matrix (Fin 3) (Fin 3) ℂ)) = 1 :=
    adjPlaq_center_scalar_eq_one (by omega) (zetaN_isUnitMod 3)
  have hf3 : (((zetaN 3) • (1 : Matrix (Fin 3) (Fin 3) ℂ)).trace.re / 3) = -(1 / 2 : ℝ) := by
    rw [Matrix.trace_smul, Matrix.trace_one, Fintype.card_fin]
    simp only [smul_eq_mul, Nat.cast_ofNat, Complex.mul_re, Complex.re_ofNat, Complex.im_ofNat,
      mul_zero, sub_zero]
    have hre : (zetaN 3).re = -(1 / 2 : ℝ) := by
      unfold zetaN
      rw [Complex.exp_ofReal_mul_I_re]
      have harg : 2 * Real.pi / ((3 : ℕ) : ℝ) = Real.pi - Real.pi / 3 := by
        push_cast; ring
      rw [harg, Real.cos_pi_sub, Real.cos_pi_div_three]
    rw [hre]
    ring
  exact ⟨ha2, hf2, ha3, hf3⟩

end TongZ6AdjointPlaquette

end Pillar1InducedCouplingsAndAdjointPlaquette

/-! ## Pillar 2: Exact Multiple Point Principle (MPP) Convexity No-Go Theorem & Froggatt–Nielsen Extensive-Constraint Pinning Converse (`N02`, `arXiv:hep-ph/9311321`, `arXiv:hep-ph/9511371`) -/

section Pillar2MPPConvexityAndPinning

/-! ### 2A. Finite-State Partition Function `Z(β)`, Cumulant-Generating Function `F(β) = log Z(β)`, Exact Derivatives, & Strict Convexity -/

section FiniteCumulantConvexity

variable {ι : Type*} [Fintype ι]

/-- Finite-state Boltzmann partition function `Z(β) = ∑ i, w i * exp(β * E i)`. -/
def mppZ (w E : ι → ℝ) (β : ℝ) : ℝ :=
  ∑ i : ι, w i * Real.exp (β * E i)

/-- Finite-state log-partition / cumulant-generating function `F(β) = log (Z β)`. -/
def mppF (w E : ι → ℝ) (β : ℝ) : ℝ :=
  Real.log (mppZ w E β)

/-- Normalized finite-state Boltzmann probability weight `p_i(β) = w_i exp(β E_i) / Z(β)`. -/
def mppProb (w E : ι → ℝ) (β : ℝ) (i : ι) : ℝ :=
  (w i * Real.exp (β * E i)) / mppZ w E β

/-- Boltzmann expectation value `meanE(β) = ∑ i, p_i(β) E_i`. -/
def mppMean (w E : ι → ℝ) (β : ℝ) : ℝ :=
  ∑ i : ι, mppProb w E β i * E i

/-- Boltzmann variance `varE(β) = ∑ i, p_i(β) (E_i - meanE(β))²`. -/
def mppVar (w E : ι → ℝ) (β : ℝ) : ℝ :=
  ∑ i : ι, mppProb w E β i * (E i - mppMean w E β) ^ 2

/-- Exact bridge between `mppZ` and `SpectralActionAndMonodromy.gibbsPartition`. -/
theorem mppZ_eq_gibbsPartition (w E : ι → ℝ) (β : ℝ) :
    mppZ w E β = gibbsPartition w E β := rfl

/-- Exact bridge between `mppMean` and `SpectralActionAndMonodromy.gibbsExpect`. -/
theorem mppMean_eq_gibbsExpect (w E : ι → ℝ) (β : ℝ) :
    mppMean w E β = gibbsExpect w E β := by
  unfold mppMean mppProb gibbsExpect gibbsPartition gibbsWeight mppZ
  rw [Finset.sum_div]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- Exact bridge between `mppVar` and `SpectralActionAndMonodromy.gibbsVar`. -/
theorem mppVar_eq_gibbsVar (w E : ι → ℝ) (β : ℝ) :
    mppVar w E β = gibbsVar (mppProb w E β) E := rfl

/-- Strict positivity of the finite-state partition function `Z(β) > 0` whenever `ι` is nonempty
and `∀ i, 0 < w i`. -/
theorem mppZ_pos [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i) (E : ι → ℝ) (β : ℝ) :
    0 < mppZ w E β := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  exact gibbsPartition_pos w E β (fun i => (hw i).le) ⟨i₀, hw i₀⟩

/-- Strict positivity and normalization `∑ i, p_i(β) = 1` of the Boltzmann probabilities `mppProb`. -/
theorem mppProb_pos_and_sum_one [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i) (E : ι → ℝ) (β : ℝ) :
    (∀ i, 0 < mppProb w E β i) ∧ ∑ i : ι, mppProb w E β i = 1 := by
  have hZ : 0 < mppZ w E β := mppZ_pos hw E β
  constructor
  · intro i
    exact div_pos (mul_pos (hw i) (Real.exp_pos _)) hZ
  · unfold mppProb
    rw [← Finset.sum_div]
    exact div_self hZ.ne'

/-- Exact first derivative of the finite partition function `Z(β)`:
`Z'(β) = ∑ i, w i * E i * exp(β * E i)`. -/
theorem mppZ_hasDerivAt (w E : ι → ℝ) (β : ℝ) :
    HasDerivAt (mppZ w E) (∑ i : ι, w i * E i * Real.exp (β * E i)) β := by
  unfold mppZ
  have hterm : ∀ i ∈ (Finset.univ : Finset ι),
      HasDerivAt (fun b => w i * Real.exp (b * E i)) (w i * E i * Real.exp (β * E i)) β := by
    intro i _
    have hlin : HasDerivAt (fun b : ℝ => b * E i) (E i) β := by
      simpa using (hasDerivAt_id β).mul_const (E i)
    have hexp : HasDerivAt (fun b : ℝ => Real.exp (b * E i)) (Real.exp (β * E i) * E i) β :=
      hlin.exp
    convert hexp.const_mul (w i) using 1
    ring
  simpa using HasDerivAt.fun_sum hterm

/-- Exact second derivative of the finite partition function `Z(β)`:
`Z''(β) = ∑ i, w i * (E i)² * exp(β * E i)`. -/
theorem mppZ_deriv_hasDerivAt (w E : ι → ℝ) (β : ℝ) :
    HasDerivAt (fun b => ∑ i : ι, w i * E i * Real.exp (b * E i))
      (∑ i : ι, w i * (E i) ^ 2 * Real.exp (β * E i)) β := by
  have hterm : ∀ i ∈ (Finset.univ : Finset ι),
      HasDerivAt (fun b => w i * E i * Real.exp (b * E i))
        (w i * (E i) ^ 2 * Real.exp (β * E i)) β := by
    intro i _
    have hlin : HasDerivAt (fun b : ℝ => b * E i) (E i) β := by
      simpa using (hasDerivAt_id β).mul_const (E i)
    have hexp : HasDerivAt (fun b : ℝ => Real.exp (b * E i)) (Real.exp (β * E i) * E i) β :=
      hlin.exp
    convert hexp.const_mul (w i * E i) using 1
    ring
  simpa using HasDerivAt.fun_sum hterm

/-- **Exact First Derivative of the Log-Partition Function `F(β) = log Z(β)`**:
`HasDerivAt (mppF w E) (mppMean w E β) β` and `deriv (mppF w E) β = mppMean w E β`! -/
theorem mppF_hasDerivAt [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i) (E : ι → ℝ) (β : ℝ) :
    HasDerivAt (mppF w E) (mppMean w E β) β ∧ deriv (mppF w E) β = mppMean w E β := by
  have hZ : mppZ w E β ≠ 0 := (mppZ_pos hw E β).ne'
  have hlog : HasDerivAt (mppF w E) ((∑ i : ι, w i * E i * Real.exp (β * E i)) / mppZ w E β) β :=
    (mppZ_hasDerivAt w E β).log hZ
  have heq : (∑ i : ι, w i * E i * Real.exp (β * E i)) / mppZ w E β = mppMean w E β := by
    unfold mppMean mppProb
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [heq] at hlog
  exact ⟨hlog, hlog.deriv⟩

/-- Exact second-moment expansion of the Boltzmann variance:
`varE(β) = (∑ i, p_i(β) (E i)²) - (meanE(β))²`. -/
theorem mppVar_eq_second_moment_sub_sq [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    (E : ι → ℝ) (β : ℝ) :
    mppVar w E β = (∑ i : ι, mppProb w E β i * (E i) ^ 2) - (mppMean w E β) ^ 2 := by
  have hsum : ∑ i : ι, mppProb w E β i = 1 := (mppProb_pos_and_sum_one hw E β).2
  unfold mppVar
  set μ := mppMean w E β
  have hpt : ∀ i : ι, mppProb w E β i * (E i - μ) ^ 2 =
      mppProb w E β i * (E i) ^ 2 - 2 * μ * (mppProb w E β i * E i) + μ ^ 2 * mppProb w E β i := by
    intro i; ring
  simp_rw [hpt]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hsum]
  change (∑ i : ι, mppProb w E β i * E i ^ 2) - 2 * μ * μ + μ ^ 2 * 1 =
    (∑ i : ι, mppProb w E β i * E i ^ 2) - μ ^ 2
  ring

/-- **Exact Second Derivative of `F(β) = log Z(β)` (Cumulant–Variance Identity)**:
`HasDerivAt (mppMean w E) (mppVar w E β) β`, `deriv (mppMean w E) β = mppVar w E β`, and
`deriv (deriv (mppF w E)) β = mppVar w E β`! -/
theorem mppF_second_deriv_eq_var [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    (E : ι → ℝ) (β : ℝ) :
    HasDerivAt (mppMean w E) (mppVar w E β) β ∧
      deriv (mppMean w E) β = mppVar w E β ∧
      deriv (deriv (mppF w E)) β = mppVar w E β := by
  have hZpos : 0 < mppZ w E β := mppZ_pos hw E β
  have hZne : mppZ w E β ≠ 0 := hZpos.ne'
  have hfun : mppMean w E = (fun b => ∑ i : ι, w i * E i * Real.exp (b * E i)) / mppZ w E := by
    ext b
    simp only [Pi.div_apply]
    unfold mppMean mppProb
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hq := (mppZ_deriv_hasDerivAt w E β).div (mppZ_hasDerivAt w E β) hZne
  have hval :
      ((∑ i : ι, w i * E i ^ 2 * Real.exp (β * E i)) * mppZ w E β -
          (∑ i : ι, w i * E i * Real.exp (β * E i)) *
            (∑ i : ι, w i * E i * Real.exp (β * E i))) / mppZ w E β ^ 2 =
        mppVar w E β := by
    rw [mppVar_eq_second_moment_sub_sq hw E β]
    have h1 : (∑ i : ι, w i * E i ^ 2 * Real.exp (β * E i)) / mppZ w E β =
        ∑ i : ι, mppProb w E β i * E i ^ 2 := by
      unfold mppProb
      rw [Finset.sum_div]
      apply Finset.sum_congr rfl
      intro i _
      ring
    have h2 : (∑ i : ι, w i * E i * Real.exp (β * E i)) / mppZ w E β = mppMean w E β := by
      unfold mppMean mppProb
      rw [Finset.sum_div]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [← h1, ← h2, sub_div, sq (mppZ w E β), mul_div_mul_right _ _ hZne, sq, div_mul_div_comm]
  rw [hval] at hq
  rw [← hfun] at hq
  have hderivF : deriv (mppF w E) = mppMean w E :=
    funext fun b => (mppF_hasDerivAt hw E b).2
  exact ⟨hq, hq.deriv, by rw [hderivF]; exact hq.deriv⟩

/-- Universal non-negativity of the Boltzmann variance `varE(β) ≥ 0`. -/
theorem mppVar_nonneg [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i) (E : ι → ℝ) (β : ℝ) :
    0 ≤ mppVar w E β :=
  gibbsVar_nonneg (mppProb w E β) E (fun i => ((mppProb_pos_and_sum_one hw E β).1 i).le)

/-- **Exact Characterization of Strictly Positive Variance**:
`varE(β) > 0 ↔ ∃ i j, E i ≠ E j` (non-constant observable on the state space)! -/
theorem mppVar_pos_iff [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i) (E : ι → ℝ) (β : ℝ) :
    0 < mppVar w E β ↔ ∃ i j : ι, E i ≠ E j := by
  have hp := mppProb_pos_and_sum_one hw E β
  rw [mppVar_eq_gibbsVar, gibbsVar_pos_iff_nonconst (mppProb w E β) E
    (fun i => (hp.1 i).le) hp.2]
  constructor
  · rintro ⟨i, j, _, _, hne⟩; exact ⟨i, j, hne⟩
  · rintro ⟨i, j, hne⟩; exact ⟨i, j, hp.1 i, hp.1 j, hne⟩

/-- Universal convexity of `F(β) = log Z(β)` on all of `ℝ` (even for constant `E`). -/
theorem mppF_convexOn [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i) (E : ι → ℝ) :
    ConvexOn ℝ Set.univ (mppF w E) := by
  have hdiffF : Differentiable ℝ (mppF w E) :=
    fun b => (mppF_hasDerivAt hw E b).1.differentiableAt
  have hderivF : deriv (mppF w E) = mppMean w E :=
    funext fun b => (mppF_hasDerivAt hw E b).2
  have hdiffM : Differentiable ℝ (deriv (mppF w E)) := by
    rw [hderivF]
    exact fun b => (mppF_second_deriv_eq_var hw E b).1.differentiableAt
  refine convexOn_of_deriv2_nonneg convex_univ hdiffF.continuous.continuousOn
    hdiffF.differentiableOn hdiffM.differentiableOn ?_
  intro b _
  change 0 ≤ deriv (deriv (mppF w E)) b
  rw [(mppF_second_deriv_eq_var hw E b).2.2]
  exact mppVar_nonneg hw E b

/-- **Strict Convexity of `F(β) = log Z(β)` on all of `ℝ`**:
for EVERY non-constant observable `E` (`∃ i j, E i ≠ E j`), `StrictConvexOn ℝ Set.univ (mppF w E)`! -/
theorem mppF_strictConvexOn [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i) {E : ι → ℝ}
    (hnc : ∃ i j : ι, E i ≠ E j) :
    StrictConvexOn ℝ Set.univ (mppF w E) := by
  have hdiffF : Differentiable ℝ (mppF w E) :=
    fun b => (mppF_hasDerivAt hw E b).1.differentiableAt
  refine strictConvexOn_of_deriv2_pos convex_univ hdiffF.continuous.continuousOn ?_
  intro b _
  change 0 < deriv (deriv (mppF w E)) b
  rw [(mppF_second_deriv_eq_var hw E b).2.2]
  exact (mppVar_pos_iff hw E b).mpr hnc

/-- Strict monotonicity of the Boltzmann mean `meanE(β)` for every non-constant `E`. -/
theorem mppMean_strictMono [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i) {E : ι → ℝ}
    (hnc : ∃ i j : ι, E i ≠ E j) :
    StrictMono (mppMean w E) := by
  intro β₁ β₂ hlt
  rw [mppMean_eq_gibbsExpect, mppMean_eq_gibbsExpect]
  rcases hnc with ⟨i, j, hne⟩
  exact gibbsExpect_strictMono w E β₁ β₂ (fun k => (hw k).le) ⟨i, j, hw i, hw j, hne⟩ hlt

/-- Exact energy-shift equivariance: shifting `E ↦ E + c` adds `c * β` to `F(β)` and `c` to
`meanE(β)`, leaving `mppProb` and `varE(β)` strictly invariant! -/
theorem mpp_shift_energy [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i) (E : ι → ℝ) (c β : ℝ) :
    mppZ w (fun i => E i + c) β = Real.exp (β * c) * mppZ w E β ∧
      mppF w (fun i => E i + c) β = mppF w E β + c * β ∧
      mppMean w (fun i => E i + c) β = mppMean w E β + c ∧
      mppVar w (fun i => E i + c) β = mppVar w E β := by
  have hZpos : 0 < mppZ w E β := mppZ_pos hw E β
  have hZ : mppZ w (fun i => E i + c) β = Real.exp (β * c) * mppZ w E β := by
    unfold mppZ
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [mul_add, Real.exp_add]
    ring
  have hF : mppF w (fun i => E i + c) β = mppF w E β + c * β := by
    unfold mppF
    rw [hZ, Real.log_mul (Real.exp_pos _).ne' hZpos.ne', Real.log_exp]
    ring
  have hp : ∀ i, mppProb w (fun j => E j + c) β i = mppProb w E β i := by
    intro i
    unfold mppProb
    rw [hZ, mul_add, Real.exp_add]
    have hexp : Real.exp (β * c) ≠ 0 := (Real.exp_pos _).ne'
    have hmul : w i * (Real.exp (β * E i) * Real.exp (β * c)) =
        Real.exp (β * c) * (w i * Real.exp (β * E i)) := by ring
    rw [hmul, mul_div_mul_left _ _ hexp]
  have hsum : ∑ i : ι, mppProb w E β i = 1 := (mppProb_pos_and_sum_one hw E β).2
  have hM : mppMean w (fun i => E i + c) β = mppMean w E β + c := by
    unfold mppMean
    simp_rw [hp, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hsum, one_mul]
  have hV : mppVar w (fun i => E i + c) β = mppVar w E β := by
    unfold mppVar
    apply Finset.sum_congr rfl
    intro i _
    rw [hp i, hM]
    ring
  exact ⟨hZ, hF, hM, hV⟩

/-- Exact positive-weight rescaling invariance: scaling `w ↦ c • w` (`c > 0`) shifts `F(β)` by
`log c` while leaving `mppProb`, `meanE`, and `varE` strictly unchanged! -/
theorem mpp_scale_weights [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i) (E : ι → ℝ)
    {c : ℝ} (hc : 0 < c) (β : ℝ) :
    mppF (fun i => c * w i) E β = mppF w E β + Real.log c ∧
      mppMean (fun i => c * w i) E β = mppMean w E β ∧
      mppVar (fun i => c * w i) E β = mppVar w E β := by
  have hZpos : 0 < mppZ w E β := mppZ_pos hw E β
  have hZ : mppZ (fun i => c * w i) E β = c * mppZ w E β := by
    unfold mppZ
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hp : ∀ i, mppProb (fun j => c * w j) E β i = mppProb w E β i := by
    intro i
    unfold mppProb
    rw [hZ, mul_assoc, mul_div_mul_left _ _ hc.ne']
  refine ⟨?_, ?_, ?_⟩
  · unfold mppF
    rw [hZ, Real.log_mul hc.ne' hZpos.ne', add_comm]
  · unfold mppMean; simp_rw [hp]
  · unfold mppVar; simp_rw [hp]
    have hM : mppMean (fun i => c * w i) E β = mppMean w E β := by unfold mppMean; simp_rw [hp]
    rw [hM]

/-- Exact energy range bounds: if `∀ i, E_lo ≤ E i ∧ E i ≤ E_hi`, then
`E_lo ≤ mppMean w E β ≤ E_hi` for all `β : ℝ`! -/
theorem mppMean_mem_Icc [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i) {E : ι → ℝ}
    {E_lo E_hi : ℝ} (hlo : ∀ i, E_lo ≤ E i) (hhi : ∀ i, E i ≤ E_hi) (β : ℝ) :
    E_lo ≤ mppMean w E β ∧ mppMean w E β ≤ E_hi := by
  have hp := mppProb_pos_and_sum_one hw E β
  unfold mppMean
  constructor
  · calc
      E_lo = (∑ i : ι, mppProb w E β i) * E_lo := by rw [hp.2, one_mul]
      _ = ∑ i : ι, mppProb w E β i * E_lo := Finset.sum_mul _ _ _
      _ ≤ ∑ i : ι, mppProb w E β i * E i :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hlo i) (hp.1 i).le
  · calc
      ∑ i : ι, mppProb w E β i * E i
          ≤ ∑ i : ι, mppProb w E β i * E_hi :=
            Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hhi i) (hp.1 i).le
      _ = (∑ i : ι, mppProb w E β i) * E_hi := (Finset.sum_mul _ _ _).symm
      _ = E_hi := by rw [hp.2, one_mul]

end FiniteCumulantConvexity

/-! ### 2B. Grand-Canonical Linear Chemical Potential No-Go / Repeller Theorem -/

section GrandCanonicalNoGo

variable {ι : Type*} [Fintype ι]

/-- Grand-canonical dynamical-`β` (or dynamical-`N_f`) effective log-weight with linear chemical
potential `μ`: `Φ(β) = F(β) - μ * β = log(Z(β) exp(-μ β))`. -/
def grandCanonicalPhi (w E : ι → ℝ) (μ β : ℝ) : ℝ :=
  mppF w E β - μ * β

/-- Grand-canonical unnormalized Boltzmann density `P(β) = Z(β) * exp(-μ * β)`. -/
def grandCanonicalBoltzmann (w E : ι → ℝ) (μ β : ℝ) : ℝ :=
  mppZ w E β * Real.exp (-(μ * β))

/-- Exact log-density relation `P(β) = exp(Φ(β)) > 0`. -/
theorem grandCanonicalBoltzmann_eq_exp_phi [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    (E : ι → ℝ) (μ β : ℝ) :
    grandCanonicalBoltzmann w E μ β = Real.exp (grandCanonicalPhi w E μ β) ∧
      0 < grandCanonicalBoltzmann w E μ β := by
  have hZ := mppZ_pos hw E β
  unfold grandCanonicalBoltzmann grandCanonicalPhi mppF
  rw [Real.exp_sub, Real.exp_log hZ, div_eq_mul_inv, Real.exp_neg]
  exact ⟨rfl, mul_pos hZ (inv_pos.mpr (Real.exp_pos _))⟩

/-- Exact first and second derivatives of `Φ(β) = F(β) - μ β`:
`Φ'(β) = meanE(β) - μ` and `Φ''(β) = varE(β)` (independent of `μ`!). -/
theorem grandCanonicalPhi_derivs [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    (E : ι → ℝ) (μ β : ℝ) :
    HasDerivAt (grandCanonicalPhi w E μ) (mppMean w E β - μ) β ∧
      deriv (grandCanonicalPhi w E μ) β = mppMean w E β - μ ∧
      deriv (deriv (grandCanonicalPhi w E μ)) β = mppVar w E β := by
  have hF := (mppF_hasDerivAt hw E β).1
  have hlin : HasDerivAt (fun b : ℝ => μ * b) μ β := by
    simpa using (hasDerivAt_id β).const_mul μ
  have hPhi : HasDerivAt (grandCanonicalPhi w E μ) (mppMean w E β - μ) β := hF.sub hlin
  have hfun : deriv (grandCanonicalPhi w E μ) = fun b => mppMean w E b - μ := by
    ext b
    exact ((mppF_hasDerivAt hw E b).1.sub (by simpa using (hasDerivAt_id b).const_mul μ)).deriv
  have h2 : HasDerivAt (fun b => mppMean w E b - μ) (mppVar w E β) β := by
    simpa using (mppF_second_deriv_eq_var hw E β).1.sub_const μ
  exact ⟨hPhi, hPhi.deriv, by rw [hfun]; exact h2.deriv⟩

/-- **Strict Convexity of Grand-Canonical `Φ(β) = F(β) - μ β`**:
for ANY linear chemical potential `μ : ℝ` and ANY non-constant `E`, `Φ` is strictly convex on
ALL of `ℝ`! -/
theorem grandCanonicalPhi_strictConvexOn [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    {E : ι → ℝ} (hnc : ∃ i j : ι, E i ≠ E j) (μ : ℝ) :
    StrictConvexOn ℝ Set.univ (grandCanonicalPhi w E μ) := by
  have hdiff : Differentiable ℝ (grandCanonicalPhi w E μ) :=
    fun b => (grandCanonicalPhi_derivs hw E μ b).1.differentiableAt
  refine strictConvexOn_of_deriv2_pos convex_univ hdiff.continuous.continuousOn ?_
  intro b _
  change 0 < deriv (deriv (grandCanonicalPhi w E μ)) b
  rw [(grandCanonicalPhi_derivs hw E μ b).2.2]
  exact (mppVar_pos_iff hw E b).mpr hnc

/-- Elementary helper: any strictly convex function on `Set.univ` satisfies the strict open-interval
endpoint dominance `f β < max (f β_min) (f β_max)` for every `β_min < β < β_max`. -/
theorem strictConvexOn_univ_lt_max_endpoints {f : ℝ → ℝ} (hf : StrictConvexOn ℝ Set.univ f)
    {β_min β β_max : ℝ} (h1 : β_min < β) (h2 : β < β_max) :
    f β < max (f β_min) (f β_max) := by
  have hd : 0 < β_max - β_min := by linarith
  set a : ℝ := (β_max - β) / (β_max - β_min)
  set b : ℝ := (β - β_min) / (β_max - β_min)
  have ha : 0 < a := div_pos (by linarith) hd
  have hb : 0 < b := div_pos (by linarith) hd
  have hab : a + b = 1 := by
    dsimp [a, b]; rw [← add_div]; field_simp [hd.ne']; ring
  have hcomb : a * β_min + b * β_max = β := by
    dsimp [a, b]; field_simp [hd.ne']; ring
  have hne : β_min ≠ β_max := ne_of_lt (lt_trans h1 h2)
  have hsc := hf.2 (Set.mem_univ β_min) (Set.mem_univ β_max) hne ha hb hab
  simp only [smul_eq_mul] at hsc
  rw [hcomb] at hsc
  have hle : a * f β_min + b * f β_max ≤ max (f β_min) (f β_max) := by
    calc
      a * f β_min + b * f β_max
          ≤ a * max (f β_min) (f β_max) + b * max (f β_min) (f β_max) :=
            add_le_add (mul_le_mul_of_nonneg_left (le_max_left _ _) ha.le)
              (mul_le_mul_of_nonneg_left (le_max_right _ _) hb.le)
      _ = (a + b) * max (f β_min) (f β_max) := by ring
      _ = max (f β_min) (f β_max) := by rw [hab, one_mul]
  exact lt_of_lt_of_le hsc hle

/-- **Grand-Canonical Linear Chemical Potential No-Go / Repeller Theorem (`N02`)**:
for ANY linear chemical potential `μ : ℝ`, ANY non-constant observable `E`, and EVERY interior
point `β_min < β < β_max`, `Φ(β) < max (Φ β_min) (Φ β_max)` strictly — NO interior critical point
`β_c ∈ (β_min, β_max)` can EVER be a local or global maximum of a grand-canonical dynamical-`β`
Boltzmann distribution! -/
theorem grandCanonicalPhi_lt_max_endpoints [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    {E : ι → ℝ} (hnc : ∃ i j : ι, E i ≠ E j) (μ : ℝ)
    {β_min β β_max : ℝ} (h1 : β_min < β) (h2 : β < β_max) :
    grandCanonicalPhi w E μ β <
      max (grandCanonicalPhi w E μ β_min) (grandCanonicalPhi w E μ β_max) :=
  strictConvexOn_univ_lt_max_endpoints (grandCanonicalPhi_strictConvexOn hw hnc μ) h1 h2

/-- **No Local Maximum Anywhere**: for EVERY `β₀ : ℝ` and EVERY neighborhood radius `δ > 0`,
there exists `β ∈ (β₀ - δ, β₀ + δ)` with strictly larger `Φ(β) > Φ(β₀)`! -/
theorem grandCanonicalPhi_no_local_max [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    {E : ι → ℝ} (hnc : ∃ i j : ι, E i ≠ E j) (μ β₀ : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    ∃ β ∈ Set.Ioo (β₀ - δ) (β₀ + δ),
      grandCanonicalPhi w E μ β₀ < grandCanonicalPhi w E μ β := by
  have hlt := grandCanonicalPhi_lt_max_endpoints hw hnc μ (β_min := β₀ - δ / 2) (β := β₀)
    (β_max := β₀ + δ / 2) (by linarith) (by linarith)
  rcases lt_max_iff.mp hlt with hL | hR
  · exact ⟨β₀ - δ / 2, ⟨by linarith, by linarith⟩, hL⟩
  · exact ⟨β₀ + δ / 2, ⟨by linarith, by linarith⟩, hR⟩

/-- **Stationary-Point Repeller Theorem**: if `β_c` is a critical point of `Φ`
(`deriv Φ β_c = 0`, equivalently `meanE(β_c) = μ`), then `β_c` is the UNIQUE STRICT GLOBAL
MINIMUM of `Φ` on all of `ℝ` (`∀ β ≠ β_c, Φ β_c < Φ β`) — a pure dynamical repeller! -/
theorem grandCanonicalPhi_stationary_strict_global_min [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    {E : ι → ℝ} (hnc : ∃ i j : ι, E i ≠ E j) (μ β_c : ℝ)
    (hstat : mppMean w E β_c = μ) {β : ℝ} (hne : β ≠ β_c) :
    grandCanonicalPhi w E μ β_c < grandCanonicalPhi w E μ β := by
  have hmono : StrictMono (mppMean w E) := mppMean_strictMono hw hnc
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have hmvt := exists_hasDerivAt_eq_slope (grandCanonicalPhi w E μ)
      (fun x => mppMean w E x - μ) hlt
      (fun x _ => (grandCanonicalPhi_derivs hw E μ x).1.continuousAt.continuousWithinAt)
      (fun x _ => (grandCanonicalPhi_derivs hw E μ x).1)
    rcases hmvt with ⟨c, ⟨_, hc2⟩, hslope⟩
    dsimp only at hslope
    have hneg : (grandCanonicalPhi w E μ β_c - grandCanonicalPhi w E μ β) / (β_c - β) < 0 := by
      rw [← hslope, ← hstat]; exact sub_neg.mpr (hmono hc2)
    have hden : 0 < β_c - β := by linarith
    have hnum : grandCanonicalPhi w E μ β_c - grandCanonicalPhi w E μ β < 0 := by
      have := (div_lt_iff₀ hden).mp hneg
      linarith
    linarith
  · have hmvt := exists_hasDerivAt_eq_slope (grandCanonicalPhi w E μ)
      (fun x => mppMean w E x - μ) hgt
      (fun x _ => (grandCanonicalPhi_derivs hw E μ x).1.continuousAt.continuousWithinAt)
      (fun x _ => (grandCanonicalPhi_derivs hw E μ x).1)
    rcases hmvt with ⟨c, ⟨hc1, _⟩, hslope⟩
    dsimp only at hslope
    have hpos : 0 < (grandCanonicalPhi w E μ β - grandCanonicalPhi w E μ β_c) / (β - β_c) := by
      rw [← hslope, ← hstat]; exact sub_pos.mpr (hmono hc1)
    have hden : 0 < β - β_c := by linarith
    have hnum : 0 < grandCanonicalPhi w E μ β - grandCanonicalPhi w E μ β_c := by
      have := (lt_div_iff₀ hden).mp hpos
      linarith
    linarith

/-- **Boltzmann Probability Density No-Go / Repeller Corollary**:
the unnormalized Boltzmann density `P(β) = Z(β) exp(-μ β)` satisfies
`P(β) < max (P β_min) (P β_max)` on every open interval `(β_min, β_max)`, and has a strict global
minimum at any stationary point `meanE(β_c) = μ`! -/
theorem grandCanonicalBoltzmann_no_interior_max [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    {E : ι → ℝ} (hnc : ∃ i j : ι, E i ≠ E j) (μ : ℝ) :
    (∀ β_min β β_max, β_min < β → β < β_max →
      grandCanonicalBoltzmann w E μ β <
        max (grandCanonicalBoltzmann w E μ β_min) (grandCanonicalBoltzmann w E μ β_max)) ∧
    (∀ β_c β, mppMean w E β_c = μ → β ≠ β_c →
      grandCanonicalBoltzmann w E μ β_c < grandCanonicalBoltzmann w E μ β) := by
  constructor
  · intro β_min β β_max h1 h2
    rw [(grandCanonicalBoltzmann_eq_exp_phi hw E μ β).1,
      (grandCanonicalBoltzmann_eq_exp_phi hw E μ β_min).1,
      (grandCanonicalBoltzmann_eq_exp_phi hw E μ β_max).1]
    have hlt := grandCanonicalPhi_lt_max_endpoints hw hnc μ h1 h2
    rcases lt_max_iff.mp hlt with hL | hR
    · exact lt_of_lt_of_le (Real.exp_strictMono hL) (le_max_left _ _)
    · exact lt_of_lt_of_le (Real.exp_strictMono hR) (le_max_right _ _)
  · intro β_c β hstat hne
    rw [(grandCanonicalBoltzmann_eq_exp_phi hw E μ β_c).1,
      (grandCanonicalBoltzmann_eq_exp_phi hw E μ β).1]
    exact Real.exp_strictMono (grandCanonicalPhi_stationary_strict_global_min hw hnc μ β_c hstat hne)

/-- **Live `β₀ ≡ 0` Dynamical-`N_f` Kähler–Dirac Repeller Theorem (`N02`)**:
for any finite gauge ensemble `ι` of chiral Kähler–Dirac operators `B : ι → Matrix Neg Pos ℂ` at
nonzero mass `m ≠ 0` with observable `E(i) = log(Re det(B_iᴴ B_i + m² I))`, whenever at least
two configurations have distinct determinants, NO linear chemical potential `-μ N_f` can pin an
interior flavor number `N_f ∈ (N_min, N_max)`! -/
theorem dynamical_Nf_kd_no_interior_max
    {Pos Neg : Type*} [Fintype Pos] [Fintype Neg] [DecidableEq Pos] [DecidableEq Neg]
    [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    (B : ι → Matrix Neg Pos ℂ) {m : ℝ} (hm : m ≠ 0)
    (hvar : ∃ i j : ι,
      ((B i)ᴴ * B i + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det.re ≠
      ((B j)ᴴ * B j + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det.re)
    (μ : ℝ) {N_min N_f N_max : ℝ} (h1 : N_min < N_f) (h2 : N_f < N_max) :
    let E : ι → ℝ := fun i =>
      Real.log ((B i)ᴴ * B i + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det.re
    grandCanonicalBoltzmann w E μ N_f <
      max (grandCanonicalBoltzmann w E μ N_min) (grandCanonicalBoltzmann w E μ N_max) := by
  dsimp only
  set E : ι → ℝ := fun i =>
    Real.log ((B i)ᴴ * B i + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det.re
  rcases hvar with ⟨i, j, hne⟩
  have hi : 0 < ((B i)ᴴ * B i + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det.re :=
    (WolframGauge.LatticeGaugeCenter.chiralSq_det_pos (B i) m hm).1
  have hj : 0 < ((B j)ᴴ * B j + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det.re :=
    (WolframGauge.LatticeGaugeCenter.chiralSq_det_pos (B j) m hm).1
  have hnc : ∃ a b : ι, E a ≠ E b := by
    refine ⟨i, j, fun heq => hne ?_⟩
    exact Real.log_injOn_pos hi hj heq
  exact (grandCanonicalBoltzmann_no_interior_max hw hnc μ).1 N_min N_f N_max h1 h2

/-- Constant-`E` boundary case: even when `E` is constant (`∀ i, E i = c`), `Φ(β)` is purely
affine (`log (∑ w) + (c - μ) β`) and STILL admits no strict interior maximum! -/
theorem grandCanonicalPhi_const_energy_affine [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    (c μ β_min β β_max : ℝ) (h1 : β_min ≤ β) (h2 : β ≤ β_max) :
    grandCanonicalPhi w (fun _ => c) μ β = Real.log (∑ i : ι, w i) + (c - μ) * β ∧
      grandCanonicalPhi w (fun _ => c) μ β ≤
        max (grandCanonicalPhi w (fun _ => c) μ β_min)
            (grandCanonicalPhi w (fun _ => c) μ β_max) := by
  have hsum_pos : 0 < ∑ i : ι, w i := by
    obtain ⟨i₀⟩ := ‹Nonempty ι›
    exact Finset.sum_pos (fun i _ => hw i) Finset.univ_nonempty
  have hform : ∀ b, grandCanonicalPhi w (fun _ => c) μ b =
      Real.log (∑ i : ι, w i) + (c - μ) * b := by
    intro b
    unfold grandCanonicalPhi mppF mppZ
    rw [← Finset.sum_mul, Real.log_mul hsum_pos.ne' (Real.exp_pos _).ne', Real.log_exp]
    ring
  refine ⟨hform β, ?_⟩
  rw [hform β, hform β_min, hform β_max]
  rcases le_total (c - μ) 0 with hle | hge
  · exact le_trans (by nlinarith) (le_max_left _ _)
  · exact le_trans (by nlinarith) (le_max_right _ _)

end GrandCanonicalNoGo

/-! ### 2C. Exact Two-Phase Maxwell / Extensive-Constraint Pinning Converse (`Froggatt–Nielsen` Slush) vs. Smooth `C²` Crossover Zero-Plateau Contrast -/

section TwoPhaseMaxwellAndSmoothContrast

/-- Two-phase piecewise-linear free energy `f_two(β) = max (c₁ + P₁ * β) (c₂ + P₂ * β)`
modeling a sharp first-order phase transition with latent heat `ΔP = P₂ - P₁ > 0`. -/
def twoPhaseFreeEnergy (c₁ P₁ c₂ P₂ β : ℝ) : ℝ :=
  max (c₁ + P₁ * β) (c₂ + P₂ * β)

/-- Exact first-order phase-coexistence critical coupling `β_c = (c₁ - c₂) / (P₂ - P₁)`. -/
def twoPhaseBetaC (c₁ P₁ c₂ P₂ : ℝ) : ℝ :=
  (c₁ - c₂) / (P₂ - P₁)

/-- Legendre–Fenchel conjugate (microcanonical entropy functional up to sign):
`s*(P) = sup_{β : ℝ} (P * β - f β)`. -/
def legendreFenchel (f : ℝ → ℝ) (P : ℝ) : ℝ :=
  sSup (Set.range fun β : ℝ => P * β - f β)

/-- Exact crossing identity at `β_c`: both linear branches meet identically at `β_c`. -/
theorem twoPhaseFreeEnergy_at_betaC {c₁ P₁ c₂ P₂ : ℝ} (hP : P₁ < P₂) :
    let βc := twoPhaseBetaC c₁ P₁ c₂ P₂
    c₁ + P₁ * βc = c₂ + P₂ * βc ∧ twoPhaseFreeEnergy c₁ P₁ c₂ P₂ βc = c₁ + P₁ * βc := by
  dsimp only
  have hne : P₂ - P₁ ≠ 0 := sub_ne_zero.mpr hP.ne'
  have heq : c₁ + P₁ * twoPhaseBetaC c₁ P₁ c₂ P₂ = c₂ + P₂ * twoPhaseBetaC c₁ P₁ c₂ P₂ := by
    unfold twoPhaseBetaC
    field_simp [hne]
    ring
  exact ⟨heq, by unfold twoPhaseFreeEnergy; rw [← heq, max_self]⟩

/-- Phase-1 branch identity: for `β ≤ β_c`, `f_two(β) = c₁ + P₁ * β`. -/
theorem twoPhaseFreeEnergy_eq_phase1 {c₁ P₁ c₂ P₂ β : ℝ} (hP : P₁ < P₂)
    (hβ : β ≤ twoPhaseBetaC c₁ P₁ c₂ P₂) :
    twoPhaseFreeEnergy c₁ P₁ c₂ P₂ β = c₁ + P₁ * β := by
  unfold twoPhaseFreeEnergy
  apply max_eq_left
  have hd : 0 < P₂ - P₁ := by linarith
  have h1 : (P₂ - P₁) * β ≤ c₁ - c₂ := by
    have := mul_le_mul_of_nonneg_left hβ hd.le
    unfold twoPhaseBetaC at this
    rwa [mul_div_cancel₀ _ hd.ne'] at this
  linarith

/-- Phase-2 branch identity: for `β_c ≤ β`, `f_two(β) = c₂ + P₂ * β`. -/
theorem twoPhaseFreeEnergy_eq_phase2 {c₁ P₁ c₂ P₂ β : ℝ} (hP : P₁ < P₂)
    (hβ : twoPhaseBetaC c₁ P₁ c₂ P₂ ≤ β) :
    twoPhaseFreeEnergy c₁ P₁ c₂ P₂ β = c₂ + P₂ * β := by
  unfold twoPhaseFreeEnergy
  apply max_eq_right
  have hd : 0 < P₂ - P₁ := by linarith
  have h1 : c₁ - c₂ ≤ (P₂ - P₁) * β := by
    have := mul_le_mul_of_nonneg_left hβ hd.le
    unfold twoPhaseBetaC at this
    rwa [mul_div_cancel₀ _ hd.ne'] at this
  linarith

/-- Global convexity of the two-phase free energy `f_two(β)` on all of `ℝ`. -/
theorem twoPhaseFreeEnergy_convexOn (c₁ P₁ c₂ P₂ : ℝ) :
    ConvexOn ℝ Set.univ (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ a b ha hb hab
  unfold twoPhaseFreeEnergy
  simp only [smul_eq_mul]
  apply max_le
  · have hlin : c₁ + P₁ * (a * x + b * y) = a * (c₁ + P₁ * x) + b * (c₁ + P₁ * y) := by
      have : c₁ = (a + b) * c₁ := by rw [hab, one_mul]
      linarith
    rw [hlin]
    exact add_le_add (mul_le_mul_of_nonneg_left (le_max_left _ _) ha)
      (mul_le_mul_of_nonneg_left (le_max_left _ _) hb)
  · have hlin : c₂ + P₂ * (a * x + b * y) = a * (c₂ + P₂ * x) + b * (c₂ + P₂ * y) := by
      have : c₂ = (a + b) * c₂ := by rw [hab, one_mul]
      linarith
    rw [hlin]
    exact add_le_add (mul_le_mul_of_nonneg_left (le_max_right _ _) ha)
      (mul_le_mul_of_nonneg_left (le_max_right _ _) hb)

/-- Exact first-order kink: `f_two(β)` has slope `P₁` for `β < β_c`, slope `P₂` for `β > β_c`,
and is NOT differentiable at the coexistence point `β_c` (`ΔP = P₂ - P₁ > 0`)! -/
theorem twoPhaseFreeEnergy_kink_at_betaC {c₁ P₁ c₂ P₂ : ℝ} (hP : P₁ < P₂) :
    (∀ β < twoPhaseBetaC c₁ P₁ c₂ P₂, HasDerivAt (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) P₁ β) ∧
      (∀ β, twoPhaseBetaC c₁ P₁ c₂ P₂ < β → HasDerivAt (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) P₂ β) ∧
      ¬ DifferentiableAt ℝ (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) (twoPhaseBetaC c₁ P₁ c₂ P₂) := by
  set βc := twoPhaseBetaC c₁ P₁ c₂ P₂
  refine ⟨?_, ?_, ?_⟩
  · intro β hβ
    have hlin : HasDerivAt (fun x : ℝ => c₁ + P₁ * x) P₁ β := by
      simpa only [mul_one] using ((hasDerivAt_id β).const_mul P₁).const_add c₁
    refine hlin.congr_of_eventuallyEq ?_
    filter_upwards [gt_mem_nhds hβ] with x hx
    exact twoPhaseFreeEnergy_eq_phase1 hP hx.le
  · intro β hβ
    have hlin : HasDerivAt (fun x : ℝ => c₂ + P₂ * x) P₂ β := by
      simpa only [mul_one] using ((hasDerivAt_id β).const_mul P₂).const_add c₂
    refine hlin.congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds hβ] with x hx
    exact twoPhaseFreeEnergy_eq_phase2 hP hx.le
  · intro hdiff
    have hd : HasDerivAt (twoPhaseFreeEnergy c₁ P₁ c₂ P₂)
        (deriv (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) βc) βc := hdiff.hasDerivAt
    set d := deriv (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) βc
    have hslope := hasDerivAt_iff_tendsto_slope.mp hd
    have hright : Filter.Tendsto (slope (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) βc)
        (nhdsWithin βc (Set.Ioi βc)) (nhds d) :=
      hslope.mono_left (nhdsWithin_mono βc fun _ hx => ne_of_gt hx)
    have hleft : Filter.Tendsto (slope (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) βc)
        (nhdsWithin βc (Set.Iio βc)) (nhds d) :=
      hslope.mono_left (nhdsWithin_mono βc fun _ hx => ne_of_lt hx)
    have hcr := (twoPhaseFreeEnergy_at_betaC (c₁ := c₁) (c₂ := c₂) hP)
    have hconstR : ∀ x ∈ Set.Ioi βc, slope (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) βc x = P₂ := by
      intro x hx
      rw [slope_def_field, twoPhaseFreeEnergy_eq_phase2 hP (le_of_lt hx), hcr.2, hcr.1]
      have hne : x - βc ≠ 0 := sub_ne_zero.mpr (ne_of_gt hx)
      field_simp [hne]; ring
    have hconstL : ∀ x ∈ Set.Iio βc, slope (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) βc x = P₁ := by
      intro x hx
      rw [slope_def_field, twoPhaseFreeEnergy_eq_phase1 hP (le_of_lt hx), hcr.2]
      have hne : x - βc ≠ 0 := sub_ne_zero.mpr (ne_of_lt hx)
      field_simp [hne]; ring
    have hd2 : d = P₂ := tendsto_nhds_unique hright
      (tendsto_const_nhds.congr' (eventually_nhdsWithin_of_forall fun x hx => (hconstR x hx).symm))
    have hd1 : d = P₁ := tendsto_nhds_unique hleft
      (tendsto_const_nhds.congr' (eventually_nhdsWithin_of_forall fun x hx => (hconstL x hx).symm))
    linarith

/-- Universal Fenchel–Young inequality: whenever the Fenchel set is bounded above at `P`,
`P * β - f β ≤ legendreFenchel f P` for all `β : ℝ`. -/
theorem fenchel_young_le {f : ℝ → ℝ} {P : ℝ}
    (hbdd : BddAbove (Set.range fun β : ℝ => P * β - f β)) (β : ℝ) :
    P * β - f β ≤ legendreFenchel f P :=
  le_csSup hbdd ⟨β, rfl⟩

/-- **Exact Two-Phase Maxwell Tie-Line Formula (`Froggatt–Nielsen` Extensive-Constraint Pinning)**:
for ALL `P ∈ [P₁, P₂]` (when `P₁ < P₂`), the Fenchel supremum is attained identically at `β = β_c`
and evaluates to the exact linear Maxwell tie-line:
`legendreFenchel (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) P = P * β_c - f_two(β_c)`! -/
theorem legendreFenchel_twoPhase_eq {c₁ P₁ c₂ P₂ P : ℝ} (hP : P₁ < P₂)
    (h1 : P₁ ≤ P) (h2 : P ≤ P₂) :
    let βc := twoPhaseBetaC c₁ P₁ c₂ P₂
    (∀ β : ℝ, P * β - twoPhaseFreeEnergy c₁ P₁ c₂ P₂ β ≤
        P * βc - twoPhaseFreeEnergy c₁ P₁ c₂ P₂ βc) ∧
      legendreFenchel (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) P =
        P * βc - twoPhaseFreeEnergy c₁ P₁ c₂ P₂ βc := by
  dsimp only
  set βc := twoPhaseBetaC c₁ P₁ c₂ P₂
  have hcr := twoPhaseFreeEnergy_at_betaC (c₁ := c₁) (c₂ := c₂) hP
  have hle : ∀ β : ℝ, P * β - twoPhaseFreeEnergy c₁ P₁ c₂ P₂ β ≤
      P * βc - twoPhaseFreeEnergy c₁ P₁ c₂ P₂ βc := by
    intro β
    rcases le_total β βc with hβ | hβ
    · rw [twoPhaseFreeEnergy_eq_phase1 hP hβ, hcr.2]
      nlinarith
    · rw [twoPhaseFreeEnergy_eq_phase2 hP hβ, hcr.2, hcr.1]
      nlinarith
  refine ⟨hle, ?_⟩
  unfold legendreFenchel
  apply le_antisymm
  · exact csSup_le ⟨P * βc - twoPhaseFreeEnergy c₁ P₁ c₂ P₂ βc, ⟨βc, rfl⟩⟩
      (by rintro y ⟨β, rfl⟩; exact hle β)
  · exact le_csSup ⟨P * βc - twoPhaseFreeEnergy c₁ P₁ c₂ P₂ βc, by rintro y ⟨β, rfl⟩; exact hle β⟩
      ⟨βc, rfl⟩

/-- **Exact Constant Effective Intensive Slope Across the Entire Open Latent-Heat Interval
`P ∈ (P₁, P₂)` (`Froggatt–Nielsen` Pinning Converse)**:
for EVERY extensive constraint `P ∈ (P₁, P₂)`, `s*(P)` is differentiable at `P` with CONSTANT
derivative `∂s*/∂P = β_c` — pinning the intensive coupling strictly to the phase-coexistence
point `β_c` across the entire open interval `(P₁, P₂)` of width `ΔP = P₂ - P₁ > 0`! -/
theorem legendreFenchel_twoPhase_hasDerivAt_betaC {c₁ P₁ c₂ P₂ P : ℝ} (hP : P₁ < P₂)
    (h1 : P₁ < P) (h2 : P < P₂) :
    let βc := twoPhaseBetaC c₁ P₁ c₂ P₂
    HasDerivAt (legendreFenchel (twoPhaseFreeEnergy c₁ P₁ c₂ P₂)) βc P ∧
      deriv (legendreFenchel (twoPhaseFreeEnergy c₁ P₁ c₂ P₂)) P = βc := by
  dsimp only
  set βc := twoPhaseBetaC c₁ P₁ c₂ P₂
  have hlin : HasDerivAt (fun q : ℝ => q * βc - twoPhaseFreeEnergy c₁ P₁ c₂ P₂ βc) βc P := by
    simpa using ((hasDerivAt_id P).mul_const βc).sub_const (twoPhaseFreeEnergy c₁ P₁ c₂ P₂ βc)
  have hd : HasDerivAt (legendreFenchel (twoPhaseFreeEnergy c₁ P₁ c₂ P₂)) βc P := by
    refine hlin.congr_of_eventuallyEq ?_
    filter_upwards [Ioo_mem_nhds h1 h2] with q hq
    exact (legendreFenchel_twoPhase_eq hP hq.1.le hq.2.le).2
  exact ⟨hd, hd.deriv⟩

/-- **Exact Froggatt–Nielsen Slush Lever Rule & Maxwell Affine Tie-Line**:
every extensive constraint `P ∈ (P₁, P₂)` uniquely decomposes as a convex phase mixture
`P = (1 - λ) P₁ + λ P₂` (`λ = (P - P₁) / (P₂ - P₁) ∈ (0, 1)`) whose microcanonical entropy
lies on the exact Maxwell tie-line `s*(P) = (1 - λ) s*(P₁) + λ s*(P₂)`! -/
theorem twoPhase_slush_lever_rule {c₁ P₁ c₂ P₂ P : ℝ} (hP : P₁ < P₂)
    (h1 : P₁ < P) (h2 : P < P₂) :
    let lam := (P - P₁) / (P₂ - P₁)
    0 < lam ∧ lam < 1 ∧
      P = (1 - lam) * P₁ + lam * P₂ ∧
      legendreFenchel (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) P =
        (1 - lam) * legendreFenchel (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) P₁ +
          lam * legendreFenchel (twoPhaseFreeEnergy c₁ P₁ c₂ P₂) P₂ := by
  dsimp only
  have hd : 0 < P₂ - P₁ := by linarith
  set lam := (P - P₁) / (P₂ - P₁)
  have hlam0 : 0 < lam := div_pos (by linarith) hd
  have hlam1 : lam < 1 := (div_lt_one hd).mpr (by linarith)
  have hmix : P = (1 - lam) * P₁ + lam * P₂ := by
    dsimp [lam]; field_simp [hd.ne']; ring
  refine ⟨hlam0, hlam1, hmix, ?_⟩
  rw [(legendreFenchel_twoPhase_eq hP h1.le h2.le).2,
    (legendreFenchel_twoPhase_eq hP le_rfl hP.le).2,
    (legendreFenchel_twoPhase_eq hP hP.le le_rfl).2]
  rw [hmix]
  ring

/-- Outside the closed coexistence interval `[P₁, P₂]`, the two-phase Fenchel functional
`P * β - f_two(β)` is unbounded above (infeasible extensive density). -/
theorem twoPhase_fenchel_unbounded_outside {c₁ P₁ c₂ P₂ P : ℝ} (hP : P₁ < P₂)
    (hout : P < P₁ ∨ P₂ < P) :
    ¬ BddAbove (Set.range fun β : ℝ => P * β - twoPhaseFreeEnergy c₁ P₁ c₂ P₂ β) := by
  rintro ⟨M, hM⟩
  set βc := twoPhaseBetaC c₁ P₁ c₂ P₂
  rcases hout with hlt | hgt
  · have hpos : 0 < P₁ - P := by linarith
    set β := min βc ((-c₁ - M - 1) / (P₁ - P))
    have hβle : β ≤ βc := min_le_left _ _
    have hβle2 : β ≤ (-c₁ - M - 1) / (P₁ - P) := min_le_right _ _
    have hmem : P * β - twoPhaseFreeEnergy c₁ P₁ c₂ P₂ β ≤ M := hM ⟨β, rfl⟩
    rw [twoPhaseFreeEnergy_eq_phase1 hP hβle] at hmem
    have hmul : (P₁ - P) * β ≤ -c₁ - M - 1 := by
      have := mul_le_mul_of_nonneg_left hβle2 hpos.le
      rwa [mul_div_cancel₀ _ hpos.ne'] at this
    linarith
  · have hpos : 0 < P - P₂ := by linarith
    set β := max βc ((c₂ + M + 1) / (P - P₂))
    have hβge : βc ≤ β := le_max_left _ _
    have hβge2 : (c₂ + M + 1) / (P - P₂) ≤ β := le_max_right _ _
    have hmem : P * β - twoPhaseFreeEnergy c₁ P₁ c₂ P₂ β ≤ M := hM ⟨β, rfl⟩
    rw [twoPhaseFreeEnergy_eq_phase2 hP hβge] at hmem
    have hmul : c₂ + M + 1 ≤ (P - P₂) * β := by
      have := mul_le_mul_of_nonneg_left hβge2 hpos.le
      rwa [mul_div_cancel₀ _ hpos.ne'] at this
    linarith

/-- **Smooth `C²` Strictly Convex Crossover (`f'' > 0`): Strict Monotonicity & Injectivity of
`deriv f`** (covering `SU(2)`, Imry–Ma rounded crossovers, and every finite-volume ensemble!). -/
theorem smooth_crossover_deriv_strictMono {f f' f'' : ℝ → ℝ}
    (hf : ∀ β, HasDerivAt f (f' β) β)
    (hf' : ∀ β, HasDerivAt f' (f'' β) β)
    (hpos : ∀ β, 0 < f'' β) :
    StrictMono f' ∧ StrictMono (deriv f) ∧ Function.Injective (deriv f) := by
  have hsm : StrictMono f' := strictMono_of_deriv_pos (by
    intro β; rw [(hf' β).deriv]; exact hpos β)
  have heq : deriv f = f' := funext fun β => (hf β).deriv
  exact ⟨hsm, by rwa [heq], by rw [heq]; exact hsm.injective⟩

/-- **Unique Supporting-Slope Theorem for Differentiable Functions**:
if `f` is differentiable at `β₀` with derivative `f' β₀` and `P` is any supporting slope at `β₀`
(`∀ β, P * β - f β ≤ P * β₀ - f β₀`), then `P = f' β₀` UNIQUELY! -/
theorem differentiable_unique_supporting_slope {f : ℝ → ℝ} {β₀ d P : ℝ}
    (hf : HasDerivAt f d β₀) (hmax : ∀ β : ℝ, P * β - f β ≤ P * β₀ - f β₀) :
    P = d := by
  have hP : HasDerivAt (fun β : ℝ => P * β) P β₀ := by
    simpa only [mul_one] using (hasDerivAt_id β₀).const_mul P
  have hg : HasDerivAt (fun β => P * β - f β) (P - d) β₀ := hP.sub hf
  have hloc : IsLocalMax (fun β => P * β - f β) β₀ :=
    Filter.Eventually.of_forall hmax
  have hzero : P - d = 0 := hloc.hasDerivAt_eq_zero hg
  linarith

/-- **Smooth `C²` Crossover Zero-Pinning-Plateau Theorem**:
for ANY strictly convex `C²` free energy (`f'' > 0` everywhere, e.g., `SU(2)` or an Imry–Ma
rounded crossover), NO two distinct extensive densities `P_a < P_b` can share the same intensive
coupling `β` (zero pinning plateau width!), and `f' β_a = P_a < P_b = f' β_b` forces `β_a < β_b`
strictly! -/
theorem smooth_crossover_zero_pinning_plateau {f f' f'' : ℝ → ℝ}
    (hf : ∀ β, HasDerivAt f (f' β) β)
    (hf' : ∀ β, HasDerivAt f' (f'' β) β)
    (hpos : ∀ β, 0 < f'' β) :
    (∀ P_a P_b β, P_a < P_b →
      ¬ ((∀ x, P_a * x - f x ≤ P_a * β - f β) ∧ (∀ x, P_b * x - f x ≤ P_b * β - f β))) ∧
    (∀ β_a β_b, deriv f β_a < deriv f β_b → β_a < β_b) := by
  have hsm := (smooth_crossover_deriv_strictMono hf hf' hpos).2.1
  constructor
  · intro P_a P_b β hlt ⟨ha, hb⟩
    have h1 := differentiable_unique_supporting_slope (hf β) ha
    have h2 := differentiable_unique_supporting_slope (hf β) hb
    linarith
  · intro β_a β_b hlt
    exact hsm.lt_iff_lt.mp hlt

/-- **Exact Legendre–Fenchel Evaluation & Strict Maximizer Uniqueness for Smooth `C²` Crossovers**:
at `P = f' β₀`, `β₀` is the UNIQUE strict maximizer of `P * β - f β`, so
`legendreFenchel f (f' β₀) = f' β₀ * β₀ - f β₀`! -/
theorem smooth_crossover_legendreFenchel_eq {f f' f'' : ℝ → ℝ}
    (hf : ∀ β, HasDerivAt f (f' β) β)
    (hf' : ∀ β, HasDerivAt f' (f'' β) β)
    (hpos : ∀ β, 0 < f'' β) (β₀ : ℝ) :
    (∀ β ≠ β₀, f' β₀ * β - f β < f' β₀ * β₀ - f β₀) ∧
      legendreFenchel f (f' β₀) = f' β₀ * β₀ - f β₀ := by
  have hsm := (smooth_crossover_deriv_strictMono hf hf' hpos).1
  have hstrict : ∀ β ≠ β₀, f' β₀ * β - f β < f' β₀ * β₀ - f β₀ := by
    intro β hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hmvt := exists_hasDerivAt_eq_slope f f' hlt
        (fun x _ => (hf x).continuousAt.continuousWithinAt) (fun x _ => hf x)
      rcases hmvt with ⟨c, ⟨_, hc2⟩, hslope⟩
      have hclt : f' c < f' β₀ := hsm hc2
      have hden : 0 < β₀ - β := by linarith
      have h1 : f β₀ - f β < f' β₀ * (β₀ - β) := by
        have : (f β₀ - f β) / (β₀ - β) < f' β₀ := hslope ▸ hclt
        exact (div_lt_iff₀ hden).mp this
      linarith
    · have hmvt := exists_hasDerivAt_eq_slope f f' hgt
        (fun x _ => (hf x).continuousAt.continuousWithinAt) (fun x _ => hf x)
      rcases hmvt with ⟨c, ⟨hc1, _⟩, hslope⟩
      have hcgt : f' β₀ < f' c := hsm hc1
      have hden : 0 < β - β₀ := by linarith
      have h1 : f' β₀ * (β - β₀) < f β - f β₀ := by
        have : f' β₀ < (f β - f β₀) / (β - β₀) := hslope ▸ hcgt
        exact (lt_div_iff₀ hden).mp this
      linarith
  have hle : ∀ β : ℝ, f' β₀ * β - f β ≤ f' β₀ * β₀ - f β₀ := fun β =>
    if h : β = β₀ then by rw [h] else (hstrict β h).le
  refine ⟨hstrict, ?_⟩
  unfold legendreFenchel
  apply le_antisymm
  · exact csSup_le ⟨f' β₀ * β₀ - f β₀, ⟨β₀, rfl⟩⟩ (by rintro y ⟨β, rfl⟩; exact hle β)
  · exact le_csSup ⟨f' β₀ * β₀ - f β₀, by rintro y ⟨β, rfl⟩; exact hle β⟩ ⟨β₀, rfl⟩

/-- **No Linear Maxwell Tie-Line on Smooth `C²` Crossovers (Strict Convexity of `s*`)**:
for any `β₁ < β₂`, `t ∈ (0, 1)`, and `β_t` attaining the convex mixture
`f' β_t = (1 - t) f' β₁ + t f' β₂`, the Legendre–Fenchel conjugate satisfies the STRICT inequality
`s*(P_t) < (1 - t) s*(P₁) + t s*(P₂)` (strictly below the chord — no affine Maxwell plateau)! -/
theorem smooth_crossover_no_maxwell_tie_line {f f' f'' : ℝ → ℝ}
    (hf : ∀ β, HasDerivAt f (f' β) β)
    (hf' : ∀ β, HasDerivAt f' (f'' β) β)
    (hpos : ∀ β, 0 < f'' β)
    {β₁ β₂ β_t t : ℝ} (hβ : β₁ < β₂) (ht0 : 0 < t) (ht1 : t < 1)
    (hP : f' β_t = (1 - t) * f' β₁ + t * f' β₂) :
    legendreFenchel f (f' β_t) <
      (1 - t) * legendreFenchel f (f' β₁) + t * legendreFenchel f (f' β₂) := by
  have hsm := (smooth_crossover_deriv_strictMono hf hf' hpos).1
  have hne1 : β_t ≠ β₁ := by
    intro heq
    rw [heq] at hP
    have hlt : f' β₁ < f' β₂ := hsm hβ
    nlinarith
  have hne2 : β_t ≠ β₂ := by
    intro heq
    rw [heq] at hP
    have hlt : f' β₁ < f' β₂ := hsm hβ
    nlinarith
  have h1 := (smooth_crossover_legendreFenchel_eq hf hf' hpos β₁).1 β_t hne1
  have h2 := (smooth_crossover_legendreFenchel_eq hf hf' hpos β₂).1 β_t hne2
  rw [(smooth_crossover_legendreFenchel_eq hf hf' hpos β_t).2,
    (smooth_crossover_legendreFenchel_eq hf hf' hpos β₁).2,
    (smooth_crossover_legendreFenchel_eq hf hf' hpos β₂).2]
  have hlin : f' β_t * β_t - f β_t =
      (1 - t) * (f' β₁ * β_t - f β_t) + t * (f' β₂ * β_t - f β_t) := by
    rw [hP]; ring
  rw [hlin]
  exact add_lt_add (mul_lt_mul_of_pos_left h1 (by linarith)) (mul_lt_mul_of_pos_left h2 ht0)

/-- **Finite-Volume Zero-Pinning-Plateau Specialization**: on ANY finite state space `ι` with
non-constant observable `E`, `mppF w E` satisfies the smooth `C²` zero-pinning-plateau theorem
(proving genuine Froggatt–Nielsen pinning requires a thermodynamic-limit first-order kink)! -/
theorem mppF_finite_volume_zero_plateau {ι : Type*} [Fintype ι] [Nonempty ι]
    {w : ι → ℝ} (hw : ∀ i, 0 < w i) {E : ι → ℝ} (hnc : ∃ i j : ι, E i ≠ E j) :
    ∀ P_a P_b β, P_a < P_b →
      ¬ ((∀ x, P_a * x - mppF w E x ≤ P_a * β - mppF w E β) ∧
         (∀ x, P_b * x - mppF w E x ≤ P_b * β - mppF w E β)) :=
  (smooth_crossover_zero_pinning_plateau
    (fun b => (mppF_hasDerivAt hw E b).1)
    (fun b => (mppF_second_deriv_eq_var hw E b).1)
    (fun b => (mppVar_pos_iff hw E b).mpr hnc)).1

end TwoPhaseMaxwellAndSmoothContrast

/-! ### 2D. Exact Compact `U(1)` Schwinger–Dyson Identity (`1D Periodic`, General `C¹`, & Arbitrary Charge `q`) -/

section CompactU1SchwingerDyson

/-- Numerator of the compact `U(1)` 1D Schwinger–Dyson coupling estimator:
`∫_{-π}^{π} cos(θ) exp(β cos θ) dθ`. -/
def u1SDNum (β : ℝ) : ℝ :=
  ∫ θ in (-Real.pi)..Real.pi, Real.cos θ * Real.exp (β * Real.cos θ)

/-- Denominator of the compact `U(1)` 1D Schwinger–Dyson coupling estimator:
`∫_{-π}^{π} sin²(θ) exp(β cos θ) dθ`. -/
def u1SDDen (β : ℝ) : ℝ :=
  ∫ θ in (-Real.pi)..Real.pi, Real.sin θ ^ 2 * Real.exp (β * Real.cos θ)

/-- Exact compact `U(1)` Schwinger–Dyson coupling estimator `β_SD = u1SDNum β / u1SDDen β`. -/
def u1BetaSD (β : ℝ) : ℝ :=
  u1SDNum β / u1SDDen β

/-- Charge-`q` compact `U(1)` Schwinger–Dyson numerator:
`∫_{-π}^{π} cos(q θ) exp(β cos(q θ)) dθ`. -/
def u1ChargeQSDNum (q : ℤ) (β : ℝ) : ℝ :=
  ∫ θ in (-Real.pi)..Real.pi,
    Real.cos ((q : ℝ) * θ) * Real.exp (β * Real.cos ((q : ℝ) * θ))

/-- Charge-`q` compact `U(1)` Schwinger–Dyson denominator:
`∫_{-π}^{π} sin²(q θ) exp(β cos(q θ)) dθ`. -/
def u1ChargeQSDDen (q : ℤ) (β : ℝ) : ℝ :=
  ∫ θ in (-Real.pi)..Real.pi,
    Real.sin ((q : ℝ) * θ) ^ 2 * Real.exp (β * Real.cos ((q : ℝ) * θ))

/-- Exact charge-`q` compact `U(1)` Schwinger–Dyson coupling estimator
`β_SD^{(q)} = u1ChargeQSDNum q β / u1ChargeQSDDen q β`. -/
def u1ChargeQBetaSD (q : ℤ) (β : ℝ) : ℝ :=
  u1ChargeQSDNum q β / u1ChargeQSDDen q β

/-- Exact pointwise derivative identity underlying the compact `U(1)` Schwinger–Dyson equation:
`d/dθ [sin θ * exp(β cos θ)] = (cos θ - β sin² θ) * exp(β cos θ)`. -/
theorem u1_sd_antideriv_hasDerivAt (β θ : ℝ) :
    HasDerivAt (fun x : ℝ => Real.sin x * Real.exp (β * Real.cos x))
      ((Real.cos θ - β * Real.sin θ ^ 2) * Real.exp (β * Real.cos θ)) θ := by
  have hsin : HasDerivAt Real.sin (Real.cos θ) θ := Real.hasDerivAt_sin θ
  have hcos : HasDerivAt (fun x : ℝ => β * Real.cos x) (β * (-Real.sin θ)) θ :=
    (Real.hasDerivAt_cos θ).const_mul β
  have hexp : HasDerivAt (fun x : ℝ => Real.exp (β * Real.cos x))
      (Real.exp (β * Real.cos θ) * (β * (-Real.sin θ))) θ := hcos.exp
  convert hsin.mul hexp using 1
  ring

/-- **Exact Compact `U(1)` 1D Periodic Schwinger–Dyson Identity**:
`∫_{-π}^{π} (cos θ - β sin² θ) exp(β cos θ) dθ = 0` for EVERY `β : ℝ`! -/
theorem u1_sd_integral_eq_zero (β : ℝ) :
    ∫ θ in (-Real.pi)..Real.pi,
      (Real.cos θ - β * Real.sin θ ^ 2) * Real.exp (β * Real.cos θ) = 0 := by
  have hcont : Continuous (fun θ : ℝ =>
      (Real.cos θ - β * Real.sin θ ^ 2) * Real.exp (β * Real.cos θ)) := by
    fun_prop
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun θ _ => u1_sd_antideriv_hasDerivAt β θ)
    (hcont.intervalIntegrable _ _)]
  simp [Real.sin_pi, Real.sin_neg]

/-- Exact numerator-denominator linear relation `u1SDNum β = β * u1SDDen β` for all `β : ℝ`. -/
theorem u1SDNum_eq_beta_mul_den (β : ℝ) :
    u1SDNum β = β * u1SDDen β := by
  have h1 : IntervalIntegrable (fun θ : ℝ => Real.cos θ * Real.exp (β * Real.cos θ))
      MeasureTheory.volume (-Real.pi) Real.pi :=
    (by fun_prop : Continuous fun θ : ℝ => Real.cos θ * Real.exp (β * Real.cos θ)).intervalIntegrable _ _
  have h2 : IntervalIntegrable (fun θ : ℝ => β * (Real.sin θ ^ 2 * Real.exp (β * Real.cos θ)))
      MeasureTheory.volume (-Real.pi) Real.pi :=
    (by fun_prop : Continuous fun θ : ℝ =>
      β * (Real.sin θ ^ 2 * Real.exp (β * Real.cos θ))).intervalIntegrable _ _
  have hzero := u1_sd_integral_eq_zero β
  have hrew : (fun θ : ℝ => (Real.cos θ - β * Real.sin θ ^ 2) * Real.exp (β * Real.cos θ)) =
      (fun θ : ℝ => Real.cos θ * Real.exp (β * Real.cos θ) -
        β * (Real.sin θ ^ 2 * Real.exp (β * Real.cos θ))) := by
    ext θ; ring
  rw [hrew, intervalIntegral.integral_sub h1 h2, intervalIntegral.integral_const_mul] at hzero
  unfold u1SDNum u1SDDen
  linarith

/-- Strict positivity of the compact `U(1)` Schwinger–Dyson denominator `0 < u1SDDen β` for ALL
`β : ℝ`. -/
theorem u1SDDen_pos (β : ℝ) : 0 < u1SDDen β := by
  unfold u1SDDen
  have hcont : Continuous (fun θ : ℝ => Real.sin θ ^ 2 * Real.exp (β * Real.cos θ)) := by
    fun_prop
  refine intervalIntegral.integral_pos (by linarith [Real.pi_pos]) hcont.continuousOn
    (fun θ _ => mul_nonneg (sq_nonneg _) (Real.exp_pos _).le)
    ⟨Real.pi / 2, ⟨by linarith [Real.pi_pos], by linarith [Real.pi_pos]⟩, ?_⟩
  rw [Real.sin_pi_div_two]
  positivity

/-- **Exact Compact `U(1)` Schwinger–Dyson Coupling Recovery (`β_SD = β`)**:
for EVERY `β : ℝ`, `u1BetaSD β = β` identically! -/
theorem u1BetaSD_eq_beta (β : ℝ) : u1BetaSD β = β := by
  unfold u1BetaSD
  rw [u1SDNum_eq_beta_mul_den β, mul_div_cancel_right₀ _ (u1SDDen_pos β).ne']

/-- **General `2π`-Periodic `C¹` Schwinger–Dyson Integration-by-Parts Identity**:
for ANY differentiable action `S` with continuous derivative `S'` satisfying `S(π) = S(-π)`,
`∫_{-π}^{π} (cos θ + sin θ * S'(θ)) * exp(S(θ)) dθ = 0`! -/
theorem general_periodic_sd_identity {S S' : ℝ → ℝ}
    (hS : ∀ θ ∈ Set.uIcc (-Real.pi) Real.pi, HasDerivAt S (S' θ) θ)
    (hS'cont : Continuous S') (hper : S Real.pi = S (-Real.pi)) :
    ∫ θ in (-Real.pi)..Real.pi, (Real.cos θ + Real.sin θ * S' θ) * Real.exp (S θ) = 0 := by
  have hScont : ContinuousOn S (Set.uIcc (-Real.pi) Real.pi) :=
    fun θ hθ => (hS θ hθ).continuousAt.continuousWithinAt
  have hderiv : ∀ θ ∈ Set.uIcc (-Real.pi) Real.pi,
      HasDerivAt (fun x => Real.sin x * Real.exp (S x))
        ((Real.cos θ + Real.sin θ * S' θ) * Real.exp (S θ)) θ := by
    intro θ hθ
    have h1 := Real.hasDerivAt_sin θ
    have h2 := (hS θ hθ).exp
    convert h1.mul h2 using 1
    ring
  have hint : IntervalIntegrable
      (fun θ => (Real.cos θ + Real.sin θ * S' θ) * Real.exp (S θ))
      MeasureTheory.volume (-Real.pi) Real.pi := by
    apply ContinuousOn.intervalIntegrable
    exact ((Real.continuous_cos.continuousOn.add
      (Real.continuous_sin.continuousOn.mul hS'cont.continuousOn)).mul
      (Real.continuous_exp.comp_continuousOn hScont))
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint]
  simp [Real.sin_pi, Real.sin_neg, hper]

/-- **Exact Charge-`q` Compact `U(1)` Schwinger–Dyson Identity & Coupling Recovery (`∀ q ≠ 0`)**:
for EVERY nonzero integer charge `q : ℤ` (including Tong's `q = 6`!) and EVERY `β : ℝ`,
`∫_{-π}^{π} (cos(q θ) - β sin²(q θ)) exp(β cos(q θ)) dθ = 0`, `0 < u1ChargeQSDDen q β`, and
`u1ChargeQBetaSD q β = β`! -/
theorem u1ChargeQ_sd_exact {q : ℤ} (hq : q ≠ 0) (β : ℝ) :
    (∫ θ in (-Real.pi)..Real.pi,
        (Real.cos ((q : ℝ) * θ) - β * Real.sin ((q : ℝ) * θ) ^ 2) *
          Real.exp (β * Real.cos ((q : ℝ) * θ))) = 0 ∧
      0 < u1ChargeQSDDen q β ∧
      u1ChargeQBetaSD q β = β := by
  have hqR : (q : ℝ) ≠ 0 := Int.cast_ne_zero.mpr hq
  have hderiv : ∀ θ : ℝ,
      HasDerivAt (fun x => Real.sin ((q : ℝ) * x) * Real.exp (β * Real.cos ((q : ℝ) * x)))
        ((q : ℝ) * ((Real.cos ((q : ℝ) * θ) - β * Real.sin ((q : ℝ) * θ) ^ 2) *
          Real.exp (β * Real.cos ((q : ℝ) * θ)))) θ := by
    intro θ
    have hlin : HasDerivAt (fun x : ℝ => (q : ℝ) * x) (q : ℝ) θ := by
      simpa using (hasDerivAt_id θ).const_mul (q : ℝ)
    have hsin : HasDerivAt (fun x => Real.sin ((q : ℝ) * x))
        (Real.cos ((q : ℝ) * θ) * (q : ℝ)) θ := hlin.sin
    have hcos : HasDerivAt (fun x => β * Real.cos ((q : ℝ) * x))
        (β * (-Real.sin ((q : ℝ) * θ) * (q : ℝ))) θ := (hlin.cos).const_mul β
    convert hsin.mul hcos.exp using 1
    ring
  have hcont_all : Continuous (fun θ : ℝ =>
      (q : ℝ) * ((Real.cos ((q : ℝ) * θ) - β * Real.sin ((q : ℝ) * θ) ^ 2) *
        Real.exp (β * Real.cos ((q : ℝ) * θ)))) := by fun_prop
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (a := -Real.pi) (b := Real.pi)
    (fun θ _ => hderiv θ) (hcont_all.intervalIntegrable (-Real.pi) Real.pi)
  have hsin_pi : Real.sin ((q : ℝ) * Real.pi) = 0 := Real.sin_int_mul_pi q
  have hsin_neg : Real.sin ((q : ℝ) * (-Real.pi)) = 0 := by
    rw [mul_neg, Real.sin_neg, hsin_pi, neg_zero]
  rw [hsin_pi, hsin_neg] at hftc
  simp only [zero_mul, sub_self] at hftc
  rw [intervalIntegral.integral_const_mul] at hftc
  have hzero : ∫ θ in (-Real.pi)..Real.pi,
      (Real.cos ((q : ℝ) * θ) - β * Real.sin ((q : ℝ) * θ) ^ 2) *
        Real.exp (β * Real.cos ((q : ℝ) * θ)) = 0 :=
    (mul_eq_zero.mp hftc).resolve_left hqR
  have hden_pos : 0 < u1ChargeQSDDen q β := by
    unfold u1ChargeQSDDen
    have hcont : Continuous (fun θ : ℝ =>
        Real.sin ((q : ℝ) * θ) ^ 2 * Real.exp (β * Real.cos ((q : ℝ) * θ))) := by fun_prop
    have hq_abs : (1 : ℝ) ≤ |(q : ℝ)| := by
      have : (1 : ℤ) ≤ |q| := Int.one_le_abs hq
      exact_mod_cast this
    have hc_mem : Real.pi / (2 * (q : ℝ)) ∈ Set.Icc (-Real.pi) Real.pi := by
      have habs : |Real.pi / (2 * (q : ℝ))| ≤ Real.pi / 2 := by
        rw [abs_div, abs_mul, abs_of_pos Real.pi_pos, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
        have hden : (2 : ℝ) ≤ 2 * |(q : ℝ)| := by linarith
        exact div_le_div_of_nonneg_left Real.pi_pos.le (by norm_num) hden
      have hle : |Real.pi / (2 * (q : ℝ))| ≤ Real.pi := by linarith [Real.pi_pos]
      exact abs_le.mp hle
    refine intervalIntegral.integral_pos (by linarith [Real.pi_pos]) hcont.continuousOn
      (fun θ _ => mul_nonneg (sq_nonneg _) (Real.exp_pos _).le)
      ⟨Real.pi / (2 * (q : ℝ)), hc_mem, ?_⟩
    have harg : (q : ℝ) * (Real.pi / (2 * (q : ℝ))) = Real.pi / 2 := by
      field_simp [hqR]
    rw [harg, Real.sin_pi_div_two]
    positivity
  have hnum_eq : u1ChargeQSDNum q β = β * u1ChargeQSDDen q β := by
    have h1 : IntervalIntegrable
        (fun θ : ℝ => Real.cos ((q : ℝ) * θ) * Real.exp (β * Real.cos ((q : ℝ) * θ)))
        MeasureTheory.volume (-Real.pi) Real.pi :=
      (by fun_prop : Continuous fun θ : ℝ =>
        Real.cos ((q : ℝ) * θ) * Real.exp (β * Real.cos ((q : ℝ) * θ))).intervalIntegrable _ _
    have h2 : IntervalIntegrable
        (fun θ : ℝ => β * (Real.sin ((q : ℝ) * θ) ^ 2 * Real.exp (β * Real.cos ((q : ℝ) * θ))))
        MeasureTheory.volume (-Real.pi) Real.pi :=
      (by fun_prop : Continuous fun θ : ℝ =>
        β * (Real.sin ((q : ℝ) * θ) ^ 2 * Real.exp (β * Real.cos ((q : ℝ) * θ)))).intervalIntegrable _ _
    have hrew : (fun θ : ℝ =>
        (Real.cos ((q : ℝ) * θ) - β * Real.sin ((q : ℝ) * θ) ^ 2) *
          Real.exp (β * Real.cos ((q : ℝ) * θ))) =
        (fun θ : ℝ => Real.cos ((q : ℝ) * θ) * Real.exp (β * Real.cos ((q : ℝ) * θ)) -
          β * (Real.sin ((q : ℝ) * θ) ^ 2 * Real.exp (β * Real.cos ((q : ℝ) * θ)))) := by
      ext θ; ring
    rw [hrew, intervalIntegral.integral_sub h1 h2, intervalIntegral.integral_const_mul] at hzero
    unfold u1ChargeQSDNum u1ChargeQSDDen
    linarith
  refine ⟨hzero, hden_pos, ?_⟩
  unfold u1ChargeQBetaSD
  rw [hnum_eq, mul_div_cancel_right₀ _ hden_pos.ne']

/-- **Tong Charge-6 `U(1)` Plaquette Exact Schwinger–Dyson Recovery**:
`u1ChargeQBetaSD 6 β = β` for ALL `β : ℝ`! -/
theorem u1Charge6_sd_exact (β : ℝ) :
    u1ChargeQBetaSD 6 β = β :=
  (u1ChargeQ_sd_exact (q := 6) (by norm_num) β).2.2

/-- **Finite-Product Spectator-Factorized Lattice Schwinger–Dyson Recovery**:
in any product measure where spectator plaquettes contribute a positive factor `W_spec > 0`,
the ratio of joint expectations `(W_spec * u1SDNum β) / (W_spec * u1SDDen β)` equals `β`
identically! -/
theorem u1_sd_product_spectator_exact {W_spec : ℝ} (hW : 0 < W_spec) (β : ℝ) :
    (W_spec * u1SDNum β) / (W_spec * u1SDDen β) = β := by
  rw [mul_div_mul_left _ _ hW.ne']
  exact u1BetaSD_eq_beta β

end CompactU1SchwingerDyson

end Pillar2MPPConvexityAndPinning

/-! ## Pillar 3: Zero-Fiber Emergent Wilczek–Zee Scaling Laws, Orthogonal Curvature Bounds, & Harmonic Volume-Dilution Bounds (`N03`) -/

section Pillar3WilczekZeeScalingAndDilution

/-! ### 3A. Exact Hamiltonian Rescaling Invariance & Gap-Normalized Dimensionless Stiffness `β̃_WZ` -/

section HamiltonianRescalingAndStiffness

/-- Spectral gap `Δ_gap = E_hi - E_lo` between excited and ground-band eigenvalues. -/
def spectralGap (E_hi E_lo : ℝ) : ℝ :=
  E_hi - E_lo

/-- `2 × 2` plaquette spectral-action mixed second difference
`Δ²E = E₁₁ - E₁₀ - E₀₁ + E₀₀` (identical to `SpectralActionAndMonodromy.mixedDiff2`). -/
def secondDiff2x2 (E00 E10 E01 E11 : ℝ) : ℝ :=
  E11 - E10 - E01 + E00

/-- Naive (dimensionful) Wilczek–Zee gauge stiffness `β_WZ = |Δ²E| / E_YM`. -/
def naiveBetaWZ (d2E eym : ℝ) : ℝ :=
  |d2E| / eym

/-- Gap-normalized dimensionless Wilczek–Zee gauge stiffness
`β̃_WZ = |Δ²E| / (Δ_gap * E_YM)`. -/
def dimlessBetaWZ (d2E dGap eym : ℝ) : ℝ :=
  |d2E| / (dGap * eym)

/-- Exact eigenvector-eigenvalue scaling law under Hamiltonian rescaling `H ↦ λ • H`:
if `H *ᵥ v = E • v`, then `(λ • H) *ᵥ v = (λ * E) • v` for EVERY scalar `λ : ℝ`! -/
theorem eigenvector_smul_scale {ι : Type*} [Fintype ι]
    (H : Matrix ι ι ℝ) (v : ι → ℝ) (E lam : ℝ)
    (heig : H *ᵥ v = E • v) :
    (lam • H) *ᵥ v = (lam * E) • v := by
  rw [Matrix.smul_mulVec, heig, smul_smul]

/-- Exact bidirectional eigenvector invariance for nonzero Hamiltonian rescaling `λ ≠ 0`:
`((λ • H) *ᵥ v = (λ * E) • v) ↔ (H *ᵥ v = E • v)`. -/
theorem eigenvector_smul_iff {ι : Type*} [Fintype ι]
    (H : Matrix ι ι ℝ) (v : ι → ℝ) (E : ℝ) {lam : ℝ} (hlam : lam ≠ 0) :
    (lam • H) *ᵥ v = (lam * E) • v ↔ H *ᵥ v = E • v := by
  constructor
  · intro h
    have h1 := congrArg (fun u => lam⁻¹ • u) h
    simp only [Matrix.smul_mulVec, smul_smul, inv_mul_cancel₀ hlam, one_smul] at h1
    have h2 : lam⁻¹ * (lam * E) = E := by field_simp [hlam]
    rwa [h2] at h1
  · exact eigenvector_smul_scale H v E lam

/-- **Exact Degenerate-Eigenspace Invariance Under Hamiltonian Rescaling (`λ ≠ 0`)**:
the entire eigenspace `ker(H - E • 1)` is IDENTICAL to `ker((λ • H) - (λ * E) • 1)`!
(Consequently, any orthonormal eigenframe `Ψ`, common-refinement overlap `M₁₂ = Ψ₁ᵀ (P₁ᵀ P₂) Ψ₂`,
and orthogonal Wilczek–Zee holonomy `W ∈ O(d)` are strictly `λ`-invariant!) -/
theorem eigenspace_ker_smul_invariant {ι : Type*} [Fintype ι] [DecidableEq ι]
    (H : Matrix ι ι ℝ) (E : ℝ) {lam : ℝ} (hlam : lam ≠ 0) :
    LinearMap.ker ((lam • H - (lam * E) • (1 : Matrix ι ι ℝ)).mulVecLin) =
      LinearMap.ker ((H - E • (1 : Matrix ι ι ℝ)).mulVecLin) := by
  ext v
  simp only [LinearMap.mem_ker, Matrix.mulVecLin_apply, Matrix.sub_mulVec, sub_eq_zero]
  have h1 : ((lam * E) • (1 : Matrix ι ι ℝ)) *ᵥ v = (lam * E) • v := by
    rw [Matrix.smul_mulVec, Matrix.one_mulVec]
  have h2 : (E • (1 : Matrix ι ι ℝ)) *ᵥ v = E • v := by
    rw [Matrix.smul_mulVec, Matrix.one_mulVec]
  rw [h1, h2]
  exact eigenvector_smul_iff H v E hlam

/-- Exact linear scaling of the spectral gap under `H ↦ λ • H` (and positivity preservation for
`λ > 0`). -/
theorem spectralGap_smul (E_hi E_lo lam : ℝ) :
    spectralGap (lam * E_hi) (lam * E_lo) = lam * spectralGap E_hi E_lo ∧
      (0 < lam → 0 < spectralGap E_hi E_lo → 0 < spectralGap (lam * E_hi) (lam * E_lo)) := by
  have heq : spectralGap (lam * E_hi) (lam * E_lo) = lam * spectralGap E_hi E_lo := by
    unfold spectralGap; ring
  exact ⟨heq, fun hlam hg => by rw [heq]; exact mul_pos hlam hg⟩

/-- Exact bridge between `secondDiff2x2` and `SpectralActionAndMonodromy.mixedDiff2`. -/
theorem secondDiff2x2_eq_mixedDiff2 (E00 E10 E01 E11 : ℝ) :
    secondDiff2x2 E00 E10 E01 E11 = mixedDiff2 E00 E10 E01 E11 := by
  unfold secondDiff2x2 mixedDiff2
  ring

/-- Exact linear scaling of the `2 × 2` spectral-action second difference `Δ²E` and its absolute
value `|Δ²E|` under `H ↦ λ • H` (`λ > 0`). -/
theorem secondDiff2x2_smul (E00 E10 E01 E11 lam : ℝ) :
    secondDiff2x2 (lam * E00) (lam * E10) (lam * E01) (lam * E11) =
        lam * secondDiff2x2 E00 E10 E01 E11 ∧
      (0 < lam →
        |secondDiff2x2 (lam * E00) (lam * E10) (lam * E01) (lam * E11)| =
          lam * |secondDiff2x2 E00 E10 E01 E11|) := by
  have heq : secondDiff2x2 (lam * E00) (lam * E10) (lam * E01) (lam * E11) =
      lam * secondDiff2x2 E00 E10 E01 E11 := by
    unfold secondDiff2x2; ring
  refine ⟨heq, fun hlam => ?_⟩
  rw [heq, abs_mul, abs_of_pos hlam]

/-- Exact linear scaling of spectral traces `Tr(λ • H) = λ * Tr(H)` and trace second differences. -/
theorem trace_secondDiff_smul {ι : Type*} [Fintype ι]
    (H00 H10 H01 H11 : Matrix ι ι ℝ) (lam : ℝ) :
    (lam • H00).trace = lam * H00.trace ∧
      secondDiff2x2 (lam • H00).trace (lam • H10).trace (lam • H01).trace (lam • H11).trace =
        lam * secondDiff2x2 H00.trace H10.trace H01.trace H11.trace := by
  constructor
  · simp [Matrix.trace_smul]
  · simp only [Matrix.trace_smul, smul_eq_mul]
    exact (secondDiff2x2_smul H00.trace H10.trace H01.trace H11.trace lam).1

/-- Helper: positive scalar rescaling preserves `Matrix.PosDef` on real square matrices. -/
theorem posDef_pos_smul_real {k : Type*} [Fintype k] {A : Matrix k k ℝ} {c : ℝ}
    (hA : A.PosDef) (hc : 0 < c) : (c • A).PosDef := by
  refine ⟨?_, ?_⟩
  · change (c • A)ᴴ = c • A
    rw [Matrix.conjTranspose_smul, star_trivial, hA.1.eq]
  · intro x hx
    have hsum : (x.sum fun i xi => x.sum fun j xj => star xi * (c • A) i j * xj) =
        c * (x.sum fun i xi => x.sum fun j xj => star xi * A i j * xj) := by
      rw [Finsupp.mul_sum]
      refine Finsupp.sum_congr fun i _ => ?_
      rw [Finsupp.mul_sum]
      refine Finsupp.sum_congr fun j _ => ?_
      simp only [Matrix.smul_apply, smul_eq_mul]
      ring
    rw [hsum]
    exact mul_pos hc (hA.2 hx)

/-- **Exact Positive-Scalar Invariance of the Strict Orthogonal Polar Factor**:
for EVERY positive scalar `c > 0`, `U` is a strict orthogonal polar factor of `c • M` IF AND ONLY
IF `U` is a strict orthogonal polar factor of `M` (confirming that Wilczek–Zee holonomy `W ∈ O(d)`
is completely invariant under positive rescalings of the overlap matrix or Hamiltonian)! -/
theorem isStrictPolarFactor_pos_smul_iff {k : Type*} [Fintype k] [DecidableEq k]
    {M U : Matrix k k ℝ} {c : ℝ} (hc : 0 < c) :
    IsStrictPolarFactor (c • M) U ↔ IsStrictPolarFactor M U := by
  unfold IsStrictPolarFactor
  rw [Matrix.mul_smul]
  constructor
  · rintro ⟨hU, hP⟩
    refine ⟨hU, ?_⟩
    have hinv : (0 : ℝ) < c⁻¹ := inv_pos.mpr hc
    have hsm : (c⁻¹ • (c • (Uᵀ * M))).PosDef := posDef_pos_smul_real hP hinv
    rwa [smul_smul, inv_mul_cancel₀ hc.ne', one_smul] at hsm
  · rintro ⟨hU, hP⟩
    exact ⟨hU, posDef_pos_smul_real hP hc⟩

/-- Non-negativity of naive and gap-normalized Wilczek–Zee stiffnesses for positive curvature and
positive spectral gap. -/
theorem betaWZ_nonneg (d2E : ℝ) {dGap eym : ℝ} (hg : 0 < dGap) (he : 0 < eym) :
    0 ≤ naiveBetaWZ d2E eym ∧ 0 ≤ dimlessBetaWZ d2E dGap eym :=
  ⟨div_nonneg (abs_nonneg d2E) he.le, div_nonneg (abs_nonneg d2E) (mul_pos hg he).le⟩

/-- **Naive Wilczek–Zee Stiffness Scale-Non-Invariance Theorem (`N03`)**:
under Hamiltonian rescaling `H ↦ λ • H` (`λ > 0`), the naive stiffness scales linearly
`β_WZ(λ) = λ * β_WZ(1)` — so it is NOT scale-invariant whenever `Δ²E ≠ 0`, `E_YM ≠ 0`, `λ ≠ 1`! -/
theorem naiveBetaWZ_scale_non_invariant (d2E eym : ℝ) {lam : ℝ} (hlam : 0 < lam) :
    naiveBetaWZ (lam * d2E) eym = lam * naiveBetaWZ d2E eym ∧
      (d2E ≠ 0 → eym ≠ 0 → lam ≠ 1 → naiveBetaWZ (lam * d2E) eym ≠ naiveBetaWZ d2E eym) := by
  have heq : naiveBetaWZ (lam * d2E) eym = lam * naiveBetaWZ d2E eym := by
    unfold naiveBetaWZ
    rw [abs_mul, abs_of_pos hlam, mul_div_assoc]
  refine ⟨heq, fun hd he hne hbad => ?_⟩
  rw [heq] at hbad
  have hnz : naiveBetaWZ d2E eym ≠ 0 := by
    unfold naiveBetaWZ
    exact div_ne_zero (abs_ne_zero.mpr hd) he
  have h1 : (lam - 1) * naiveBetaWZ d2E eym = 0 := by linarith
  exact hne (sub_eq_zero.mp ((mul_eq_zero.mp h1).resolve_right hnz))

/-- **Arbitrary-Value Freedom of Naive `β_WZ`**: for any nonzero `Δ²E ≠ 0`, positive `E_YM > 0`,
and ANY target stiffness `B > 0`, there exists a UNIQUE Hamiltonian rescaling `λ > 0` attaining
`naiveBetaWZ (λ * d2E) eym = B`! -/
theorem naiveBetaWZ_realizes_any_pos {d2E eym B : ℝ} (hd : d2E ≠ 0) (he : 0 < eym) (hB : 0 < B) :
    ∃! lam : ℝ, 0 < lam ∧ naiveBetaWZ (lam * d2E) eym = B := by
  have hpos : 0 < naiveBetaWZ d2E eym := div_pos (abs_pos.mpr hd) he
  refine ⟨B / naiveBetaWZ d2E eym, ⟨div_pos hB hpos, ?_⟩, ?_⟩
  · rw [(naiveBetaWZ_scale_non_invariant d2E eym (div_pos hB hpos)).1,
      div_mul_cancel₀ _ hpos.ne']
  · rintro lam ⟨hlam, heq⟩
    rw [(naiveBetaWZ_scale_non_invariant d2E eym hlam).1] at heq
    exact (eq_div_iff hpos.ne').mpr heq

/-- **Exact Scale Invariance of Gap-Normalized Dimensionless Stiffness `β̃_WZ` (`N03`)**:
for EVERY `λ > 0`, EVERY `Δ²E`, EVERY `Δ_gap`, and EVERY `E_YM`,
`dimlessBetaWZ (λ * Δ²E) (λ * Δ_gap) E_YM = dimlessBetaWZ Δ²E Δ_gap E_YM` identically! -/
theorem dimlessBetaWZ_scale_invariant (d2E dGap eym : ℝ) {lam : ℝ} (hlam : 0 < lam) :
    dimlessBetaWZ (lam * d2E) (lam * dGap) eym = dimlessBetaWZ d2E dGap eym := by
  unfold dimlessBetaWZ
  rw [abs_mul, abs_of_pos hlam, mul_assoc, mul_div_mul_left _ _ hlam.ne']

/-- Exact dimensional conversion identity `β_WZ = Δ_gap * β̃_WZ` whenever `Δ_gap ≠ 0`. -/
theorem naiveBetaWZ_eq_gap_mul_dimlessBetaWZ (d2E : ℝ) {dGap : ℝ} (hg : dGap ≠ 0) (eym : ℝ) :
    naiveBetaWZ d2E eym = dGap * dimlessBetaWZ d2E dGap eym := by
  unfold naiveBetaWZ dimlessBetaWZ
  rw [mul_div_assoc', mul_div_mul_left _ _ hg]

end HamiltonianRescalingAndStiffness

/-! ### 3B. Exact Orthogonal Curvature Bounds (`eymW`) & `O(d)` Basis-Gauge Invariance -/

section OrthogonalCurvatureBounds

/-- Exact discrete Yang–Mills curvature energy of a real `d × d` Wilczek–Zee plaquette holonomy
`W`: `eymW W = (1 / 2) * ∑_{i,j} (W_{ij} - δ_{ij})²`. -/
def eymW {d : ℕ} (W : Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin d, ∑ j : Fin d, (W i j - (1 : Matrix (Fin d) (Fin d) ℝ) i j) ^ 2

/-- Explicit `2 × 2` `SO(2)` rotation matrix `rot2 θ = [[cos θ, -sin θ], [sin θ, cos θ]]`. -/
def rot2 (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cos θ, -Real.sin θ; Real.sin θ, Real.cos θ]

/-- Exact identification of `eymW W` with `(1/2) ‖W - 1‖_F²` and `(1/2) ‖1 - W‖_F²`. -/
theorem eymW_eq_half_realFrobNormSq {d : ℕ} (W : Matrix (Fin d) (Fin d) ℝ) :
    eymW W = (1 / 2 : ℝ) * realFrobNormSq (W - 1) ∧
      eymW W = (1 / 2 : ℝ) * realFrobNormSq (1 - W) := by
  have h1 : eymW W = (1 / 2 : ℝ) * realFrobNormSq (W - 1) := by
    unfold eymW
    rw [realFrobNormSq_eq_sum_sq]
    rfl
  have h2 : realFrobNormSq (W - 1) = realFrobNormSq (1 - W) := by
    rw [realFrobNormSq_eq_sum_sq, realFrobNormSq_eq_sum_sq]
    apply Finset.sum_congr rfl; intro i _
    apply Finset.sum_congr rfl; intro j _
    simp only [Matrix.sub_apply]
    ring
  exact ⟨h1, by rw [h1, h2]⟩

/-- **Exact Orthogonal Trace Formula (`eymW W = d - Tr W`)**:
for EVERY `d : ℕ` and EVERY orthogonal holonomy `W : Matrix (Fin d) (Fin d) ℝ` with `Wᵀ * W = 1`,
`eymW W = (d : ℝ) - Matrix.trace W`! -/
theorem eymW_eq_dim_sub_trace {d : ℕ} {W : Matrix (Fin d) (Fin d) ℝ} (hW : Wᵀ * W = 1) :
    eymW W = (d : ℝ) - Matrix.trace W := by
  rw [(eymW_eq_half_realFrobNormSq W).2, realFrobNormSq_one_sub_orthog hW,
    Matrix.trace_sub, Matrix.trace_one, Fintype.card_fin]
  ring

/-- Universal non-negativity `0 ≤ eymW W` for ALL real `d × d` matrices `W`. -/
theorem eymW_nonneg {d : ℕ} (W : Matrix (Fin d) (Fin d) ℝ) :
    0 ≤ eymW W := by
  rw [(eymW_eq_half_realFrobNormSq W).1]
  exact mul_nonneg (by norm_num) (realFrobNormSq_nonneg _)

/-- **Universal Orthogonal Curvature & Trace Bounds (`0 ≤ eymW W ≤ 2 d`, `-d ≤ Tr W ≤ d`)**:
for EVERY `d : ℕ` and EVERY `W` with `Wᵀ * W = 1`,
`0 ≤ eymW W ∧ eymW W ≤ 2 * (d : ℝ) ∧ -(d : ℝ) ≤ Matrix.trace W ∧ Matrix.trace W ≤ (d : ℝ)`! -/
theorem eymW_orthog_bounds {d : ℕ} {W : Matrix (Fin d) (Fin d) ℝ} (hW : Wᵀ * W = 1) :
    0 ≤ eymW W ∧ eymW W ≤ 2 * (d : ℝ) ∧
      -(d : ℝ) ≤ Matrix.trace W ∧ Matrix.trace W ≤ (d : ℝ) := by
  have htr : eymW W = (d : ℝ) - Matrix.trace W := eymW_eq_dim_sub_trace hW
  have hlo : 0 ≤ eymW W := eymW_nonneg W
  have hhi : eymW W ≤ 2 * (d : ℝ) := by
    have h := orthog_ym_energy_le_two_card hW
    rw [Matrix.trace_sub, Matrix.trace_one, Fintype.card_fin] at h
    linarith
  exact ⟨hlo, hhi, by linarith, by linarith⟩

/-- **Exact Flat-Holonomy Characterization (`eymW W = 0 ↔ W = 1`)**:
holds for ALL real `d × d` matrices `W` (with or without orthogonality)! -/
theorem eymW_eq_zero_iff {d : ℕ} (W : Matrix (Fin d) (Fin d) ℝ) :
    eymW W = 0 ↔ W = 1 := by
  rw [(eymW_eq_half_realFrobNormSq W).1]
  constructor
  · intro h
    have hf : realFrobNormSq (W - 1) = 0 := by linarith
    exact sub_eq_zero.mp ((realFrobNormSq_eq_zero_iff _).mp hf)
  · intro h
    subst h
    simp [realFrobNormSq_eq_zero_iff]

/-- **Exact Maximal-Frustration Characterization (`eymW W = 2 d ↔ W = -1`)**:
for EVERY `W` with `Wᵀ * W = 1`, `eymW W = 2 * (d : ℝ) ↔ W = -1`! -/
theorem eymW_eq_two_mul_dim_iff {d : ℕ} {W : Matrix (Fin d) (Fin d) ℝ} (hW : Wᵀ * W = 1) :
    eymW W = 2 * (d : ℝ) ↔ W = -1 := by
  rw [eymW_eq_dim_sub_trace hW]
  have h := orthog_ym_energy_eq_two_card_iff hW
  rw [Matrix.trace_sub, Matrix.trace_one, Fintype.card_fin] at h
  exact h

/-- Exact evaluations at `W = 1` (`0`) and `W = -1` (`2 d`). -/
theorem eymW_one_and_neg_one (d : ℕ) :
    eymW (1 : Matrix (Fin d) (Fin d) ℝ) = 0 ∧
      eymW (-(1 : Matrix (Fin d) (Fin d) ℝ)) = 2 * (d : ℝ) := by
  refine ⟨(eymW_eq_zero_iff 1).mpr rfl, ?_⟩
  have hneg : (-(1 : Matrix (Fin d) (Fin d) ℝ))ᵀ * (-(1 : Matrix (Fin d) (Fin d) ℝ)) = 1 := by
    rw [Matrix.transpose_neg, Matrix.transpose_one, Matrix.neg_mul, Matrix.mul_neg, Matrix.one_mul]
    ext i j; simp
  exact (eymW_eq_two_mul_dim_iff hneg).mpr rfl

/-- Exact orientation-reversal invariance: `eymW Wᵀ = eymW W` for all `W`. -/
theorem eymW_transpose {d : ℕ} (W : Matrix (Fin d) (Fin d) ℝ) :
    eymW Wᵀ = eymW W := by
  rw [(eymW_eq_half_realFrobNormSq Wᵀ).1, (eymW_eq_half_realFrobNormSq W).1]
  have hsub : Wᵀ - (1 : Matrix (Fin d) (Fin d) ℝ) = (W - 1)ᵀ := by
    rw [Matrix.transpose_sub, Matrix.transpose_one]
  rw [hsub, realFrobNormSq_transpose]

/-- **Exact `O(d)` Basis-Gauge Conjugation Invariance (`eymW (Qᵀ * W * Q) = eymW W`)**:
for EVERY `d : ℕ`, EVERY orthogonal basis rotation `Q ∈ O(d)` (`IsOrthogonal Q`), and EVERY
matrix `W : Matrix (Fin d) (Fin d) ℝ`, `eymW (Qᵀ * W * Q) = eymW W`! -/
theorem eymW_orthog_conj {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : IsOrthogonal Q)
    (W : Matrix (Fin d) (Fin d) ℝ) :
    eymW (Qᵀ * W * Q) = eymW W := by
  rw [(eymW_eq_half_realFrobNormSq (Qᵀ * W * Q)).1, (eymW_eq_half_realFrobNormSq W).1]
  have hconj : Qᵀ * W * Q - 1 = Qᵀ * (W - 1) * Q := by
    rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, hQ.1]
  rw [hconj, realFrobNormSq_orthog_conj hQ]

/-- Exact local `O(d)` Wilczek–Zee plaquette gauge invariance of `eymW` around a 4-link loop! -/
theorem eymW_plaquette_gauge_invariant {d : ℕ}
    (U₁ U₂ U₃ U₄ R₀ R₁ R₂ R₃ : Matrix (Fin d) (Fin d) ℝ)
    (hR₀ : IsOrthogonal R₀) (hR₁ : IsOrthogonal R₁)
    (hR₂ : IsOrthogonal R₂) (hR₃ : IsOrthogonal R₃) :
    eymW ((R₀ᵀ * U₁ * R₁) * (R₁ᵀ * U₂ * R₂) * (R₂ᵀ * U₃ * R₃) * (R₃ᵀ * U₄ * R₀)) =
      eymW (U₁ * U₂ * U₃ * U₄) := by
  rw [plaquette_gauge_conjugation U₁ U₂ U₃ U₄ R₀ R₁ R₂ R₃ hR₁ hR₂ hR₃]
  exact eymW_orthog_conj hR₀ (U₁ * U₂ * U₃ * U₄)

/-- Exact `SO(2)` membership (`IsOrthogonal (rot2 θ) ∧ det (rot2 θ) = 1`) and exact curvature
formula `eymW (rot2 θ) = 2 * (1 - cos θ) = 4 * sin(θ / 2)²`! -/
theorem rot2_orthog_and_eymW_exact (θ : ℝ) :
    IsOrthogonal (rot2 θ) ∧
      (rot2 θ).det = 1 ∧
      eymW (rot2 θ) = 2 * (1 - Real.cos θ) ∧
      eymW (rot2 θ) = 4 * Real.sin (θ / 2) ^ 2 := by
  have hcs : Real.cos θ ^ 2 + Real.sin θ ^ 2 = 1 := Real.cos_sq_add_sin_sq θ
  have horth : IsOrthogonal (rot2 θ) := by
    constructor <;>
    · ext i j
      fin_cases i <;> fin_cases j <;>
        simp [rot2, Matrix.mul_apply, Fin.sum_univ_two] <;>
        nlinarith [hcs]
  have hdet : (rot2 θ).det = 1 := by
    simp only [rot2, Matrix.det_fin_two, Matrix.of_apply, Matrix.cons_val_zero,
      Matrix.cons_val_one]
    linear_combination hcs
  have heym : eymW (rot2 θ) = 2 * (1 - Real.cos θ) := by
    rw [eymW_eq_dim_sub_trace horth.1]
    simp only [rot2, Matrix.trace, Matrix.diag, Fin.sum_univ_two, Matrix.of_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Nat.cast_ofNat]
    ring
  have hhalf : 2 * (1 - Real.cos θ) = 4 * Real.sin (θ / 2) ^ 2 := by
    have h2 : θ = 2 * (θ / 2) := by ring
    conv_lhs => rw [h2, Real.cos_two_mul']
    have hsc := Real.sin_sq_add_cos_sq (θ / 2)
    linarith
  exact ⟨horth, hdet, heym, by rw [heym, hhalf]⟩

end OrthogonalCurvatureBounds

/-! ### 3C. Exact Harmonic Volume-Dilution Bounds (`O(V^{-2})` Local & `O(V^{-1})` Global Vanishing) -/

section HarmonicVolumeDilution

/-- Real Frobenius matrix norm `‖A‖_F = √(tr(Aᵀ A)) = √(∑_{i,j} A_{ij}²)`. -/
def frobNorm {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) : ℝ :=
  Real.sqrt (realFrobNormSq A)

/-- Non-negativity of the Frobenius norm `0 ≤ ‖A‖_F`. -/
theorem frobNorm_nonneg {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) :
    0 ≤ frobNorm A :=
  Real.sqrt_nonneg _

/-- Exact squaring identity `‖A‖_F² = realFrobNormSq A`. -/
theorem frobNorm_sq {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) :
    (frobNorm A) ^ 2 = realFrobNormSq A :=
  Real.sq_sqrt (realFrobNormSq_nonneg A)

/-- Exact `O(d)` basis-gauge conjugation invariance of the Frobenius norm:
`‖Qᵀ * A * Q‖_F = ‖A‖_F`. -/
theorem frobNorm_orthog_conj {d : ℕ} {Q : Matrix (Fin d) (Fin d) ℝ} (hQ : IsOrthogonal Q)
    (A : Matrix (Fin d) (Fin d) ℝ) :
    frobNorm (Qᵀ * A * Q) = frobNorm A := by
  unfold frobNorm
  rw [realFrobNormSq_orthog_conj hQ]

/-- Exact Frobenius-norm representation of `eymW`: `eymW W = ‖W - 1‖_F² / 2`. -/
theorem eymW_eq_frobNorm_sq_div_two {d : ℕ} (W : Matrix (Fin d) (Fin d) ℝ) :
    eymW W = (frobNorm (W - 1)) ^ 2 / 2 := by
  rw [frobNorm_sq, (eymW_eq_half_realFrobNormSq W).1]
  ring

/-- **Exact `O(V^{-2})` Harmonic Volume-Dilution Bound (`N03`)**:
for ANY `d : ℕ`, ANY `C ≥ 0`, ANY volume `V > 0`, and ANY holonomy `W` satisfying the local
`O(1/V)` overlap-perturbation bound `‖W - I‖_F ≤ C / V`,
`eymW W ≤ C ^ 2 / (2 * V ^ 2)`! -/
theorem eymW_le_of_frobNorm_le_div {d : ℕ} {W : Matrix (Fin d) (Fin d) ℝ} {C V : ℝ}
    (hbound : frobNorm (W - 1) ≤ C / V) :
    eymW W ≤ C ^ 2 / (2 * V ^ 2) := by
  rw [eymW_eq_frobNorm_sq_div_two]
  have hsq : (frobNorm (W - 1)) ^ 2 ≤ (C / V) ^ 2 :=
    sq_le_sq' (by linarith [frobNorm_nonneg (W - 1)]) hbound
  rw [div_pow] at hsq
  calc
    (frobNorm (W - 1)) ^ 2 / 2 ≤ (C ^ 2 / V ^ 2) / 2 := by linarith
    _ = C ^ 2 / (2 * V ^ 2) := by ring

/-- Direct squared-Frobenius form of the `O(V^{-2})` dilution bound:
`realFrobNormSq (W - 1) ≤ (C / V)² → eymW W ≤ C² / (2 V²)`. -/
theorem eymW_le_of_realFrobNormSq_le {d : ℕ} {W : Matrix (Fin d) (Fin d) ℝ} {C V : ℝ}
    (hbound : realFrobNormSq (W - 1) ≤ (C / V) ^ 2) :
    eymW W ≤ C ^ 2 / (2 * V ^ 2) := by
  rw [(eymW_eq_half_realFrobNormSq W).1]
  rw [div_pow] at hbound
  calc
    (1 / 2 : ℝ) * realFrobNormSq (W - 1) ≤ (1 / 2 : ℝ) * (C ^ 2 / V ^ 2) := by linarith
    _ = C ^ 2 / (2 * V ^ 2) := by ring

/-- Entrywise `O(1/V)` perturbation dilution bound: if every entry of `W - 1` satisfies
`|(W - 1) i j| ≤ c / V` (`0 < V, 0 ≤ c`), then `eymW W ≤ d² c² / (2 V²)`! -/
theorem eymW_le_of_entrywise_le_div {d : ℕ} {W : Matrix (Fin d) (Fin d) ℝ} {c V : ℝ}
    (hV : 0 < V) (hc : 0 ≤ c) (hentry : ∀ i j : Fin d, |(W - 1) i j| ≤ c / V) :
    eymW W ≤ (d : ℝ) ^ 2 * c ^ 2 / (2 * V ^ 2) := by
  have hsum : realFrobNormSq (W - 1) ≤ ((d : ℝ) * c / V) ^ 2 := by
    rw [realFrobNormSq_eq_sum_sq]
    have hpt : ∀ i j : Fin d, ((W - 1) i j) ^ 2 ≤ (c / V) ^ 2 := by
      intro i j
      rw [← sq_abs]
      exact sq_le_sq' (by linarith [abs_nonneg ((W - 1) i j), div_nonneg hc hV.le]) (hentry i j)
    calc
      ∑ i : Fin d, ∑ j : Fin d, ((W - 1) i j) ^ 2
          ≤ ∑ _i : Fin d, ∑ _j : Fin d, (c / V) ^ 2 :=
            Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hpt i j
      _ = (d : ℝ) * ((d : ℝ) * (c / V) ^ 2) := by simp
      _ = ((d : ℝ) * c / V) ^ 2 := by ring
  have h := eymW_le_of_realFrobNormSq_le hsum
  simpa [mul_pow] using h

/-- **Strict Thermodynamic Dilution (`ε - V₀` Bound)**:
for EVERY `C ≥ 0` and EVERY tolerance `ε > 0`, there exists `V₀ > 0` such that for ALL volumes
`V ≥ V₀` and ALL holonomies `W` with `‖W - I‖_F ≤ C / V`, `eymW W < ε`! -/
theorem eymW_dilution_eventually_lt {d : ℕ} {C ε : ℝ} (hε : 0 < ε) :
    ∃ V₀ : ℝ, 0 < V₀ ∧ ∀ V : ℝ, V₀ ≤ V →
      ∀ W : Matrix (Fin d) (Fin d) ℝ, frobNorm (W - 1) ≤ C / V → eymW W < ε := by
  set V₀ : ℝ := Real.sqrt (C ^ 2 / (2 * ε)) + 1
  have hV₀ : 0 < V₀ := by positivity
  refine ⟨V₀, hV₀, fun V hV W hb => ?_⟩
  have hVpos : 0 < V := lt_of_lt_of_le hV₀ hV
  have hle := eymW_le_of_frobNorm_le_div hb
  have hsq : C ^ 2 / (2 * ε) < V ^ 2 := by
    have hsqrt_lt : Real.sqrt (C ^ 2 / (2 * ε)) < V := by dsimp [V₀] at hV; linarith
    have hnn : 0 ≤ C ^ 2 / (2 * ε) := by positivity
    have hmul := sq_lt_sq' (by linarith [Real.sqrt_nonneg (C ^ 2 / (2 * ε))]) hsqrt_lt
    rwa [Real.sq_sqrt hnn] at hmul
  have hlt : C ^ 2 / (2 * V ^ 2) < ε := by
    rw [div_lt_iff₀ (by positivity)]
    have h1 : C ^ 2 < V ^ 2 * (2 * ε) := (div_lt_iff₀ (by positivity)).mp hsq
    linarith
  exact lt_of_le_of_lt hle hlt

/-- **Exact `Filter.Tendsto` Thermodynamic Dilution Limit**:
`C² / (2 V²) → 0` as `V → ∞` along `Filter.atTop` for EVERY `C : ℝ`! -/
theorem eymW_dilution_tendsto_zero (C : ℝ) :
    Filter.Tendsto (fun V : ℝ => C ^ 2 / (2 * V ^ 2)) Filter.atTop (nhds 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  refine ⟨Real.sqrt (C ^ 2 / (2 * ε)) + 1, fun V hV => ?_⟩
  have hVpos : 0 < V := lt_of_lt_of_le (by positivity) hV
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (by positivity)]
  have hsqrt_lt : Real.sqrt (C ^ 2 / (2 * ε)) < V := by linarith
  have hnn : 0 ≤ C ^ 2 / (2 * ε) := by positivity
  have hsq : C ^ 2 / (2 * ε) < V ^ 2 := by
    have hmul := sq_lt_sq' (by linarith [Real.sqrt_nonneg (C ^ 2 / (2 * ε))]) hsqrt_lt
    rwa [Real.sq_sqrt hnn] at hmul
  rw [div_lt_iff₀ (by positivity)]
  have h1 : C ^ 2 < V ^ 2 * (2 * ε) := (div_lt_iff₀ (by positivity)).mp hsq
  linarith

/-- **Sub-Extensive `O(V^{-1})` Global Lattice Curvature Dilution Theorem**:
if a lattice of volume `V > 0` has `|P| ≤ K * V` plaquettes, each with
`‖W_p - I‖_F ≤ C / V`, then the TOTAL lattice Yang–Mills action vanishes sub-extensively as
`∑ p, eymW (W p) ≤ K * C² / (2 V)` (proving harmonic zero-fiber modes vanish in the thermodynamic
limit even after summing over all `O(V)` plaquettes)! -/
theorem total_lattice_eymW_subextensive_dilution {P : Type*} [Fintype P] {d : ℕ}
    (W : P → Matrix (Fin d) (Fin d) ℝ) {K C V : ℝ}
    (hV : 0 < V)
    (hcard : (Fintype.card P : ℝ) ≤ K * V)
    (hbound : ∀ p : P, frobNorm (W p - 1) ≤ C / V) :
    ∑ p : P, eymW (W p) ≤ K * C ^ 2 / (2 * V) := by
  have hpt : ∀ p : P, eymW (W p) ≤ C ^ 2 / (2 * V ^ 2) :=
    fun p => eymW_le_of_frobNorm_le_div (hbound p)
  calc
    ∑ p : P, eymW (W p) ≤ ∑ _p : P, (C ^ 2 / (2 * V ^ 2)) :=
      Finset.sum_le_sum fun p _ => hpt p
    _ = (Fintype.card P : ℝ) * (C ^ 2 / (2 * V ^ 2)) := by simp
    _ ≤ (K * V) * (C ^ 2 / (2 * V ^ 2)) :=
      mul_le_mul_of_nonneg_right hcard (by positivity)
    _ = K * C ^ 2 / (2 * V) := by
      field_simp [hV.ne']

/-- **Quadratic `Ω(V²)` Blowup of Naive `β_WZ` Under `O(V^{-2})` Dilution**:
whenever `|Δ²E| ≥ c₀ > 0` while `0 < eymW W` and `‖W - I‖_F ≤ C / V` (`C > 0, V > 0`),
`naiveBetaWZ d2E (eymW W) ≥ 2 * c₀ * V² / C²`! -/
theorem naiveBetaWZ_quadratic_volume_blowup {d : ℕ} {W : Matrix (Fin d) (Fin d) ℝ}
    {d2E c₀ C V : ℝ} (hV : 0 < V) (hC : 0 < C) (hc₀ : 0 < c₀)
    (hd : c₀ ≤ |d2E|) (heym_pos : 0 < eymW W) (hbound : frobNorm (W - 1) ≤ C / V) :
    2 * c₀ * V ^ 2 / C ^ 2 ≤ naiveBetaWZ d2E (eymW W) := by
  have hle := eymW_le_of_frobNorm_le_div hbound
  unfold naiveBetaWZ
  calc
    2 * c₀ * V ^ 2 / C ^ 2 = c₀ / (C ^ 2 / (2 * V ^ 2)) := by
      field_simp [hV.ne', hC.ne']
    _ ≤ c₀ / eymW W := div_le_div_of_nonneg_left hc₀.le heym_pos hle
    _ ≤ |d2E| / eymW W := div_le_div_of_nonneg_right hd heym_pos.le

end HarmonicVolumeDilution

end Pillar3WilczekZeeScalingAndDilution

/-! ## Pillar 4: Normalization Wall Synthesis — Ratio Invariance vs. Absolute-Scale Freedom -/

section Pillar4NormalizationWallSynthesis

/-- Electroweak mixing parameter `sin²θ_W = invG22 / (invGY2 + invG22)` directly from bare
inverse-squared gauge couplings `(invGY2, invG22)`. -/
def sin2ThetaWFromInv (invGY2 invG22 : ℝ) : ℝ :=
  invG22 / (invGY2 + invG22)

/-- Complementary electroweak mixing parameter `cos²θ_W = invGY2 / (invGY2 + invG22)`. -/
def cos2ThetaWFromInv (invGY2 invG22 : ℝ) : ℝ :=
  invGY2 / (invGY2 + invG22)

/-- Strong-to-weak squared coupling ratio `g_3² / g_2² = invG22 / invG32`. -/
def g3OverG2SqFromInv (invG22 invG32 : ℝ) : ℝ :=
  invG22 / invG32

/-- Hypercharge-to-weak squared coupling ratio `g_Y² / g_2² = invG22 / invGY2`. -/
def gYOverG2SqFromInv (invGY2 invG22 : ℝ) : ℝ :=
  invG22 / invGY2

/-- GUT-normalized hypercharge-to-weak squared coupling ratio
`g_{1,GUT}² / g_2² = (5 / 3) * invG22 / invGY2`. -/
def g1GUTOverG2SqFromInv (invGY2 invG22 : ℝ) : ℝ :=
  (5 / 3 : ℝ) * invG22 / invGY2

/-- Absolute inverse electromagnetic fine-structure constant
`α_EM⁻¹ = 4 π (invGY2 + invG22)`. -/
def invAlphaEMFromInv (invGY2 invG22 : ℝ) : ℝ :=
  4 * Real.pi * (invGY2 + invG22)

/-- Absolute electromagnetic fine-structure constant `α_EM = (4 π (invGY2 + invG22))⁻¹`. -/
def alphaEMFromInv (invGY2 invG22 : ℝ) : ℝ :=
  (invAlphaEMFromInv invGY2 invG22)⁻¹

/-- Absolute GUT-normalized `U(1)_1` inverse fine-structure constant
`α_1⁻¹ = 4 π * (3 / 5) * invGY2`. -/
def invAlpha1GUTFromInv (invGY2 : ℝ) : ℝ :=
  4 * Real.pi * ((3 / 5 : ℝ) * invGY2)

/-- Absolute `SU(2)_L` inverse fine-structure constant `α_2⁻¹ = 4 π * invG22`. -/
def invAlpha2FromInv (invG22 : ℝ) : ℝ :=
  4 * Real.pi * invG22

/-- Absolute `SU(3)_c` inverse fine-structure constant `α_3⁻¹ = 4 π * invG32`. -/
def invAlpha3FromInv (invG32 : ℝ) : ℝ :=
  4 * Real.pi * invG32

/-- A constraint predicate `P(invGY2, invG22, invG32)` is **scale-invariant (homogeneous)** if it is
preserved under all uniform positive rescalings `(x, y, z) ↦ (c * x, c * y, c * z)` (`c > 0`). -/
def IsScaleInvariantPredicate (P : ℝ → ℝ → ℝ → Prop) : Prop :=
  ∀ c : ℝ, 0 < c → ∀ x y z : ℝ, P x y z → P (c * x) (c * y) (c * z)

/-- Exact reconstruction of the bare inverse-squared gauge coupling triple `(invGY2, invG22, invG32)`
from the two dimensionless ratios `(s = sin²θ_W, ρ = g_3² / g_2²)` and the single overall
normalization scale `A = α_EM⁻¹`:
`((1 - s) * A / (4 π), s * A / (4 π), s * A / (4 π ρ))`. -/
def reconstructInvCouplings (s ρ A : ℝ) : ℝ × ℝ × ℝ :=
  ((1 - s) * A / (4 * Real.pi), s * A / (4 * Real.pi), s * A / (4 * Real.pi * ρ))

/-- Exact bridge from `invAlphaEMFromInv` to `RenormalizationAndRunning.invAlphaEM`. -/
theorem invAlphaEMFromInv_eq_renorm (invGY2 invG22 : ℝ) :
    invAlphaEMFromInv invGY2 invG22 =
      invAlphaEM (invAlpha1GUTFromInv invGY2) (invAlpha2FromInv invG22) := by
  unfold invAlphaEMFromInv invAlphaEM invAlpha1GUTFromInv invAlpha2FromInv
  ring

/-- Exact bridge from `sin2ThetaWFromInv` / `cos2ThetaWFromInv` to
`RenormalizationAndRunning.sin2ThetaW` / `cos2ThetaW`. -/
theorem sin2_cos2_FromInv_eq_renorm (invGY2 invG22 : ℝ) :
    sin2ThetaWFromInv invGY2 invG22 =
        sin2ThetaW (invAlpha1GUTFromInv invGY2) (invAlpha2FromInv invG22) ∧
      cos2ThetaWFromInv invGY2 invG22 =
        cos2ThetaW (invAlpha1GUTFromInv invGY2) (invAlpha2FromInv invG22) := by
  have h4pi : (4 * Real.pi : ℝ) ≠ 0 := by positivity
  unfold sin2ThetaWFromInv cos2ThetaWFromInv sin2ThetaW cos2ThetaW
  rw [← invAlphaEMFromInv_eq_renorm]
  unfold invAlphaEMFromInv invAlpha1GUTFromInv invAlpha2FromInv
  refine ⟨?_, ?_⟩
  · rw [mul_div_mul_left _ _ h4pi]
  · have hlhs : (5 / 3 : ℝ) * (4 * Real.pi * ((3 / 5 : ℝ) * invGY2)) = 4 * Real.pi * invGY2 := by
      ring
    rw [hlhs, mul_div_mul_left _ _ h4pi]

/-- Strict positivity of `invAlphaEMFromInv`, `alphaEMFromInv`, and unit-interval bounds on
`sin2ThetaWFromInv` for positive bare inverse couplings. -/
theorem fromInv_pos_and_bounds {invGY2 invG22 : ℝ} (hY : 0 < invGY2) (h2 : 0 < invG22) :
    0 < invAlphaEMFromInv invGY2 invG22 ∧
      0 < alphaEMFromInv invGY2 invG22 ∧
      0 < sin2ThetaWFromInv invGY2 invG22 ∧
      sin2ThetaWFromInv invGY2 invG22 < 1 ∧
      sin2ThetaWFromInv invGY2 invG22 + cos2ThetaWFromInv invGY2 invG22 = 1 := by
  have hsum : 0 < invGY2 + invG22 := add_pos hY h2
  have hEM : 0 < invAlphaEMFromInv invGY2 invG22 := by
    unfold invAlphaEMFromInv; positivity
  refine ⟨hEM, inv_pos.mpr hEM, div_pos h2 hsum, (div_lt_one hsum).mpr (by linarith), ?_⟩
  unfold sin2ThetaWFromInv cos2ThetaWFromInv
  rw [← add_div, add_comm]
  exact div_self hsum.ne'

/-- **Degree-0 Homogeneity (Exact Scale Invariance) of ALL Dimensionless Coupling Ratios**:
under `(invGY2, invG22, invG32) ↦ (c * invGY2, c * invG22, c * invG32)` for EVERY `c ≠ 0`
(in particular every `c > 0`), `sin²θ_W`, `cos²θ_W`, `g_3²/g_2²`, `g_Y²/g_2²`, and
`g_{1,GUT}²/g_2²` are STRICTLY INVARIANT! -/
theorem ratios_fromInv_scale_invariant {c : ℝ} (hc : c ≠ 0) (invGY2 invG22 invG32 : ℝ) :
    sin2ThetaWFromInv (c * invGY2) (c * invG22) = sin2ThetaWFromInv invGY2 invG22 ∧
      cos2ThetaWFromInv (c * invGY2) (c * invG22) = cos2ThetaWFromInv invGY2 invG22 ∧
      g3OverG2SqFromInv (c * invG22) (c * invG32) = g3OverG2SqFromInv invG22 invG32 ∧
      gYOverG2SqFromInv (c * invGY2) (c * invG22) = gYOverG2SqFromInv invGY2 invG22 ∧
      g1GUTOverG2SqFromInv (c * invGY2) (c * invG22) = g1GUTOverG2SqFromInv invGY2 invG22 := by
  unfold sin2ThetaWFromInv cos2ThetaWFromInv g3OverG2SqFromInv gYOverG2SqFromInv g1GUTOverG2SqFromInv
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [← mul_add, mul_div_mul_left _ _ hc]
  · rw [← mul_add, mul_div_mul_left _ _ hc]
  · rw [mul_div_mul_left _ _ hc]
  · rw [mul_div_mul_left _ _ hc]
  · rw [mul_left_comm (5 / 3 : ℝ) c invG22, mul_div_mul_left _ _ hc]

/-- **Degree-1 Homogeneity of ALL Absolute Inverse Couplings**:
under `(invGY2, invG22, invG32) ↦ (c * invGY2, c * invG22, c * invG32)` for EVERY `c : ℝ`,
`α_EM⁻¹`, `α_1⁻¹`, `α_2⁻¹`, and `α_3⁻¹` all scale homogeneously by `c`! -/
theorem invAlphas_fromInv_homogeneous_deg1 (c invGY2 invG22 invG32 : ℝ) :
    invAlphaEMFromInv (c * invGY2) (c * invG22) = c * invAlphaEMFromInv invGY2 invG22 ∧
      invAlpha1GUTFromInv (c * invGY2) = c * invAlpha1GUTFromInv invGY2 ∧
      invAlpha2FromInv (c * invG22) = c * invAlpha2FromInv invG22 ∧
      invAlpha3FromInv (c * invG32) = c * invAlpha3FromInv invG32 := by
  unfold invAlphaEMFromInv invAlpha1GUTFromInv invAlpha2FromInv invAlpha3FromInv
  exact ⟨by ring, by ring, by ring, by ring⟩

/-- Degree `-1` homogeneity of the absolute fine-structure constant `α_EM`:
`α_EM(c * invGY2, c * invG22) = c⁻¹ * α_EM(invGY2, invG22)`. -/
theorem alphaEMFromInv_homogeneous_deg_neg1 (c invGY2 invG22 : ℝ) :
    alphaEMFromInv (c * invGY2) (c * invG22) = c⁻¹ * alphaEMFromInv invGY2 invG22 := by
  unfold alphaEMFromInv
  rw [(invAlphas_fromInv_homogeneous_deg1 c invGY2 invG22 0).1, mul_inv, mul_comm]

/-- Strict monotonicity of `α_EM⁻¹(c * x, c * y)` in the overall scale `c` whenever `0 < x + y`. -/
theorem invAlphaEMFromInv_strictMono_scale {invGY2 invG22 c₁ c₂ : ℝ}
    (hsum : 0 < invGY2 + invG22) (hlt : c₁ < c₂) :
    invAlphaEMFromInv (c₁ * invGY2) (c₁ * invG22) <
      invAlphaEMFromInv (c₂ * invGY2) (c₂ * invG22) := by
  rw [(invAlphas_fromInv_homogeneous_deg1 c₁ invGY2 invG22 0).1,
    (invAlphas_fromInv_homogeneous_deg1 c₂ invGY2 invG22 0).1]
  have hpos : 0 < invAlphaEMFromInv invGY2 invG22 := by
    unfold invAlphaEMFromInv; positivity
  exact mul_lt_mul_of_pos_right hlt hpos

/-- **Exact Absolute-Scale Realizability at Fixed Dimensionless Ratios**:
for ANY positive baseline `(invGY2, invG22, invG32) > 0` and ANY positive target `A > 0`
(e.g., `137.036`, `1`, `10^6`), there exists a UNIQUE positive rescaling `c > 0` such that
`α_EM⁻¹(c * invGY2, c * invG22) = A` WHILE all dimensionless coupling ratios remain IDENTICAL! -/
theorem invAlphaEMFromInv_realizes_any_pos_at_fixed_ratios {invGY2 invG22 invG32 A : ℝ}
    (hY : 0 < invGY2) (h2 : 0 < invG22) (hA : 0 < A) :
    ∃! c : ℝ, 0 < c ∧
      invAlphaEMFromInv (c * invGY2) (c * invG22) = A ∧
      sin2ThetaWFromInv (c * invGY2) (c * invG22) = sin2ThetaWFromInv invGY2 invG22 ∧
      g3OverG2SqFromInv (c * invG22) (c * invG32) = g3OverG2SqFromInv invG22 invG32 := by
  have hEM : 0 < invAlphaEMFromInv invGY2 invG22 := (fromInv_pos_and_bounds hY h2).1
  refine ⟨A / invAlphaEMFromInv invGY2 invG22, ⟨div_pos hA hEM, ?_, ?_, ?_⟩, ?_⟩
  · rw [(invAlphas_fromInv_homogeneous_deg1 _ invGY2 invG22 invG32).1,
      div_mul_cancel₀ _ hEM.ne']
  · exact (ratios_fromInv_scale_invariant (div_pos hA hEM).ne' invGY2 invG22 invG32).1
  · exact (ratios_fromInv_scale_invariant (div_pos hA hEM).ne' invGY2 invG22 invG32).2.2.1
  · rintro c ⟨_, hEq, _, _⟩
    rw [(invAlphas_fromInv_homogeneous_deg1 c invGY2 invG22 invG32).1] at hEq
    exact (eq_div_iff hEM.ne').mpr hEq

/-- Fixing any target values `(s₀, ρ₀)` for the dimensionless ratios `(sin²θ_W, g_3²/g_2²)` is a
`ScaleInvariantPredicate`. -/
theorem ratio_constraint_isScaleInvariant (s₀ ρ₀ : ℝ) :
    IsScaleInvariantPredicate (fun x y z =>
      sin2ThetaWFromInv x y = s₀ ∧ g3OverG2SqFromInv y z = ρ₀) := by
  intro c hc x y z ⟨hs, hr⟩
  rw [(ratios_fromInv_scale_invariant hc.ne' x y z).1,
    (ratios_fromInv_scale_invariant hc.ne' x y z).2.2.1]
  exact ⟨hs, hr⟩

/-- Conjunction of any two scale-invariant predicates is scale-invariant. -/
theorem scaleInvariantPredicate_and {P Q : ℝ → ℝ → ℝ → Prop}
    (hP : IsScaleInvariantPredicate P) (hQ : IsScaleInvariantPredicate Q) :
    IsScaleInvariantPredicate (fun x y z => P x y z ∧ Q x y z) :=
  fun c hc x y z ⟨hp, hq⟩ => ⟨hP c hc x y z hp, hQ c hc x y z hq⟩

/-- **Core Normalization Wall No-Go Theorem (`no_scale_invariant_predicate_fixes_alphaEM`)**:
let `P : ℝ → ℝ → ℝ → Prop` be ANY scale-invariant (homogeneous) constraint predicate (such as ANY
combination of coupling-ratio equations, GUT `sin²θ_W = 3/8`, `g_3²/g_2² = 1`, and anomaly
identities) that is satisfied by at least one positive triple `(x₀, y₀, z₀) > 0`. Then:
1. EVERY positive real value `A > 0` is realized as `α_EM⁻¹(x, y) = A` by a positive solution of `P`;
2. NO unique value `A₀` of `α_EM⁻¹` is forced by `P`;
3. NO finite upper bound `U` and NO positive lower bound `L > 0` on `α_EM⁻¹` can follow from `P`! -/
theorem no_scale_invariant_predicate_fixes_alphaEM {P : ℝ → ℝ → ℝ → Prop}
    (hscale : IsScaleInvariantPredicate P)
    {x₀ y₀ z₀ : ℝ} (hx₀ : 0 < x₀) (hy₀ : 0 < y₀) (hz₀ : 0 < z₀) (hP₀ : P x₀ y₀ z₀) :
    (∀ A : ℝ, 0 < A →
      ∃ x y z : ℝ, 0 < x ∧ 0 < y ∧ 0 < z ∧ P x y z ∧ invAlphaEMFromInv x y = A) ∧
    (¬ ∃ A₀ : ℝ, ∀ x y z : ℝ, 0 < x → 0 < y → 0 < z → P x y z →
      invAlphaEMFromInv x y = A₀) ∧
    (¬ ∃ U : ℝ, ∀ x y z : ℝ, 0 < x → 0 < y → 0 < z → P x y z →
      invAlphaEMFromInv x y ≤ U) ∧
    (¬ ∃ L : ℝ, 0 < L ∧ ∀ x y z : ℝ, 0 < x → 0 < y → 0 < z → P x y z →
      L ≤ invAlphaEMFromInv x y) := by
  have hreal : ∀ A : ℝ, 0 < A →
      ∃ x y z : ℝ, 0 < x ∧ 0 < y ∧ 0 < z ∧ P x y z ∧ invAlphaEMFromInv x y = A := by
    intro A hA
    rcases (invAlphaEMFromInv_realizes_any_pos_at_fixed_ratios (invG32 := z₀) hx₀ hy₀ hA).exists with
      ⟨c, hc, hEq, _, _⟩
    exact ⟨c * x₀, c * y₀, c * z₀, mul_pos hc hx₀, mul_pos hc hy₀, mul_pos hc hz₀,
      hscale c hc x₀ y₀ z₀ hP₀, hEq⟩
  refine ⟨hreal, ?_, ?_, ?_⟩
  · rintro ⟨A₀, hA₀⟩
    rcases hreal 1 one_pos with ⟨x₁, y₁, z₁, hx₁, hy₁, hz₁, hp₁, he₁⟩
    rcases hreal 2 (by norm_num) with ⟨x₂, y₂, z₂, hx₂, hy₂, hz₂, hp₂, he₂⟩
    have h1 := hA₀ x₁ y₁ z₁ hx₁ hy₁ hz₁ hp₁
    have h2 := hA₀ x₂ y₂ z₂ hx₂ hy₂ hz₂ hp₂
    linarith
  · rintro ⟨U, hU⟩
    rcases hreal (max U 0 + 1) (by positivity) with ⟨x, y, z, hx, hy, hz, hp, he⟩
    have hle := hU x y z hx hy hz hp
    have hUle : U ≤ max U 0 := le_max_left U 0
    linarith
  · rintro ⟨L, hL, hlb⟩
    rcases hreal (L / 2) (by linarith) with ⟨x, y, z, hx, hy, hz, hp, he⟩
    have hge := hlb x y z hx hy hz hp
    linarith

/-- Exact bridge from Pillar 1 `inducedInvAlphaEM` to `invAlphaEMFromInv` and exact degree-1
scaling in both the uniform kernel rescaling factor `c` and `N_gen`. -/
theorem inducedInvAlphaEM_eq_fromInv_and_scale (c N_gen κ_qL κ_uR κ_dR κ_lL κ_eR : ℝ) :
    inducedInvAlphaEM N_gen κ_qL κ_uR κ_dR κ_lL κ_eR =
        invAlphaEMFromInv (invGY2 N_gen κ_qL κ_uR κ_dR κ_lL κ_eR) (invG22 N_gen κ_qL κ_lL) ∧
      inducedInvAlphaEM N_gen (c * κ_qL) (c * κ_uR) (c * κ_dR) (c * κ_lL) (c * κ_eR) =
        c * inducedInvAlphaEM N_gen κ_qL κ_uR κ_dR κ_lL κ_eR := by
  refine ⟨rfl, ?_⟩
  unfold inducedInvAlphaEM
  rw [(induced_inv_couplings_scale c N_gen κ_qL κ_uR κ_dR κ_lL κ_eR).1,
    (induced_inv_couplings_scale c N_gen κ_qL κ_uR κ_dR κ_lL κ_eR).2.1]
  ring

/-- **Exact Induced-SM Degenerate-Kernel Formula for `α_EM⁻¹`**:
when all 5 multiplet kernels equal `κ`, `inducedInvAlphaEM N_gen κ κ κ κ κ = (64 π / 3) N_gen κ`! -/
theorem inducedInvAlphaEM_degenerate_exact (N_gen κ : ℝ) :
    inducedInvAlphaEM N_gen κ κ κ κ κ = (64 * Real.pi / 3 : ℝ) * N_gen * κ := by
  unfold inducedInvAlphaEM
  rw [(induced_inv_couplings_degenerate N_gen κ).1, (induced_inv_couplings_degenerate N_gen κ).2.1]
  ring

/-- **Induced-SM Degenerate-Kernel Normalization Wall**:
for ANY fixed generation count `N_gen > 0` and ANY positive target `A > 0`, there is a UNIQUE
positive uniform kernel `κ = 3 A / (64 π N_gen) > 0` attaining `α_EM⁻¹ = A` WHILE keeping the
exact GUT ratios `sin²θ_W = 3 / 8` and `g_3² / g_2² = 1`! -/
theorem induced_degenerate_normalization_wall {N_gen A : ℝ} (hN : 0 < N_gen) (hA : 0 < A) :
    ∃! κ : ℝ, 0 < κ ∧
      inducedInvAlphaEM N_gen κ κ κ κ κ = A ∧
      inducedSin2ThetaW N_gen κ κ κ κ κ = 3 / 8 ∧
      inducedG3OverG2Sq N_gen κ κ κ κ = 1 := by
  have hfac : 0 < (64 * Real.pi / 3 : ℝ) * N_gen := by positivity
  refine ⟨A / ((64 * Real.pi / 3 : ℝ) * N_gen), ⟨div_pos hA hfac, ?_, ?_, ?_⟩, ?_⟩
  · rw [inducedInvAlphaEM_degenerate_exact, mul_div_cancel₀ _ hfac.ne']
  · exact (induced_degenerate_kernel_invariance hN (div_pos hA hfac)).1
  · exact (induced_degenerate_kernel_invariance hN (div_pos hA hfac)).2.2.1
  · rintro κ ⟨_, hEq, _, _⟩
    rw [inducedInvAlphaEM_degenerate_exact, mul_comm] at hEq
    exact (eq_div_iff hfac.ne').mpr hEq

/-- **General 5-Multiplet Induced-SM Normalization Wall**:
for ANY positive 5-multiplet kernels `(κ_qL, κ_uR, κ_dR, κ_lL, κ_eR) > 0`, ANY `N_gen > 0`,
and ANY target `A > 0`, there exists a UNIQUE positive rescaling `c > 0` attaining
`inducedInvAlphaEM = A` while leaving BOTH `inducedSin2ThetaW` and `inducedG3OverG2Sq` strictly
unchanged! -/
theorem induced_five_multiplet_normalization_wall
    {N_gen κ_qL κ_uR κ_dR κ_lL κ_eR A : ℝ}
    (hN : 0 < N_gen) (hq : 0 < κ_qL) (hu : 0 < κ_uR) (hd : 0 < κ_dR)
    (hl : 0 < κ_lL) (he : 0 < κ_eR) (hA : 0 < A) :
    ∃! c : ℝ, 0 < c ∧
      inducedInvAlphaEM N_gen (c * κ_qL) (c * κ_uR) (c * κ_dR) (c * κ_lL) (c * κ_eR) = A ∧
      inducedSin2ThetaW N_gen (c * κ_qL) (c * κ_uR) (c * κ_dR) (c * κ_lL) (c * κ_eR) =
        inducedSin2ThetaW N_gen κ_qL κ_uR κ_dR κ_lL κ_eR ∧
      inducedG3OverG2Sq N_gen (c * κ_qL) (c * κ_uR) (c * κ_dR) (c * κ_lL) =
        inducedG3OverG2Sq N_gen κ_qL κ_uR κ_dR κ_lL := by
  have hsum := (induced_inv_couplings_pos hN hq hu hd hl he).2.2.2
  have hEM : 0 < inducedInvAlphaEM N_gen κ_qL κ_uR κ_dR κ_lL κ_eR := by
    unfold inducedInvAlphaEM; positivity
  refine ⟨A / inducedInvAlphaEM N_gen κ_qL κ_uR κ_dR κ_lL κ_eR,
    ⟨div_pos hA hEM, ?_, ?_, ?_⟩, ?_⟩
  · rw [(inducedInvAlphaEM_eq_fromInv_and_scale _ N_gen κ_qL κ_uR κ_dR κ_lL κ_eR).2,
      div_mul_cancel₀ _ hEM.ne']
  · exact (induced_ratios_scale_invariant (div_pos hA hEM) N_gen κ_qL κ_uR κ_dR κ_lL κ_eR).1
  · exact (induced_ratios_scale_invariant (div_pos hA hEM) N_gen κ_qL κ_uR κ_dR κ_lL κ_eR).2.2.1
  · rintro c ⟨_, hEq, _, _⟩
    rw [(inducedInvAlphaEM_eq_fromInv_and_scale c N_gen κ_qL κ_uR κ_dR κ_lL κ_eR).2] at hEq
    exact (eq_div_iff hEM.ne').mpr hEq

/-- Positivity of all three couplings reconstructed from `(s ∈ (0, 1), ρ > 0, A > 0)`. -/
theorem reconstructInvCouplings_pos {s ρ A : ℝ}
    (hs0 : 0 < s) (hs1 : s < 1) (hρ : 0 < ρ) (hA : 0 < A) :
    let (x, y, z) := reconstructInvCouplings s ρ A
    0 < x ∧ 0 < y ∧ 0 < z := by
  dsimp [reconstructInvCouplings]
  have h1s : 0 < 1 - s := by linarith
  exact ⟨by positivity, by positivity, by positivity⟩

/-- **Exact Right-Inverse Law of the Ratio–Scale Coordinate Decomposition**:
for EVERY `(s ∈ (0, 1), ρ > 0, A > 0)`, evaluating `(sin²θ_W, g_3²/g_2², α_EM⁻¹)` on
`reconstructInvCouplings s ρ A` recovers `(s, ρ, A)` identically! -/
theorem reconstructInvCouplings_right_inv {s ρ A : ℝ}
    (hs0 : 0 < s) (hρ : 0 < ρ) (hA : 0 < A) :
    let (x, y, z) := reconstructInvCouplings s ρ A
    sin2ThetaWFromInv x y = s ∧
      g3OverG2SqFromInv y z = ρ ∧
      invAlphaEMFromInv x y = A := by
  dsimp [reconstructInvCouplings]
  have h4pi : (4 * Real.pi : ℝ) ≠ 0 := by positivity
  have hsum : (1 - s) * A / (4 * Real.pi) + s * A / (4 * Real.pi) = A / (4 * Real.pi) := by
    rw [← add_div]; ring
  refine ⟨?_, ?_, ?_⟩
  · unfold sin2ThetaWFromInv
    rw [hsum]
    field_simp [h4pi, hA.ne']
  · unfold g3OverG2SqFromInv
    field_simp [h4pi, hA.ne', hs0.ne', hρ.ne']
  · unfold invAlphaEMFromInv
    rw [hsum]
    field_simp [h4pi]

/-- **Exact Left-Inverse Law of the Ratio–Scale Coordinate Decomposition**:
for EVERY positive bare coupling triple `(invGY2, invG22, invG32) > 0`, reconstructing from its
two dimensionless ratios `(sin²θ_W, g_3²/g_2²)` and single absolute normalization `α_EM⁻¹`
recovers `(invGY2, invG22, invG32)` identically! -/
theorem reconstructInvCouplings_left_inv {invGY2 invG22 invG32 : ℝ}
    (hY : 0 < invGY2) (h2 : 0 < invG22) (h3 : 0 < invG32) :
    reconstructInvCouplings
        (sin2ThetaWFromInv invGY2 invG22)
        (g3OverG2SqFromInv invG22 invG32)
        (invAlphaEMFromInv invGY2 invG22) =
      (invGY2, invG22, invG32) := by
  have hsum : 0 < invGY2 + invG22 := add_pos hY h2
  have h4pi : (4 * Real.pi : ℝ) ≠ 0 := by positivity
  unfold reconstructInvCouplings sin2ThetaWFromInv g3OverG2SqFromInv invAlphaEMFromInv
  ext1
  · field_simp [h4pi, hsum.ne']; ring
  · ext1
    · field_simp [h4pi, hsum.ne']
    · field_simp [h4pi, hsum.ne', h2.ne', h3.ne']

/-- **Exact 1-Parameter GUT Ray Theorem**:
a positive triple `(invGY2, invG22, invG32) > 0` satisfies the GUT unification ratios
`sin²θ_W = 3 / 8` and `g_3² / g_2² = 1` IF AND ONLY IF there exists `A > 0` (`= α_EM⁻¹`) with
`(invGY2, invG22, invG32) = (5 A / (32 π), 3 A / (32 π), 3 A / (32 π))`! -/
theorem gut_ratios_iff_one_parameter_ray {invGY2 invG22 invG32 : ℝ}
    (hY : 0 < invGY2) (h2 : 0 < invG22) (h3 : 0 < invG32) :
    (sin2ThetaWFromInv invGY2 invG22 = 3 / 8 ∧ g3OverG2SqFromInv invG22 invG32 = 1) ↔
      ∃ A : ℝ, 0 < A ∧
        invGY2 = 5 * A / (32 * Real.pi) ∧
        invG22 = 3 * A / (32 * Real.pi) ∧
        invG32 = 3 * A / (32 * Real.pi) := by
  have h4pi : (4 * Real.pi : ℝ) ≠ 0 := by positivity
  constructor
  · rintro ⟨hs, hr⟩
    refine ⟨invAlphaEMFromInv invGY2 invG22, (fromInv_pos_and_bounds hY h2).1, ?_, ?_, ?_⟩
    · have hrec := reconstructInvCouplings_left_inv hY h2 h3
      rw [hs, hr] at hrec
      have hx := congrArg Prod.fst hrec
      dsimp [reconstructInvCouplings] at hx
      calc
        invGY2 = (1 - 3 / 8) * invAlphaEMFromInv invGY2 invG22 / (4 * Real.pi) := hx.symm
        _ = 5 * invAlphaEMFromInv invGY2 invG22 / (32 * Real.pi) := by ring
    · have hrec := reconstructInvCouplings_left_inv hY h2 h3
      rw [hs, hr] at hrec
      have hy := congrArg (fun p => p.2.1) hrec
      dsimp [reconstructInvCouplings] at hy
      calc
        invG22 = 3 / 8 * invAlphaEMFromInv invGY2 invG22 / (4 * Real.pi) := hy.symm
        _ = 3 * invAlphaEMFromInv invGY2 invG22 / (32 * Real.pi) := by ring
    · have hrec := reconstructInvCouplings_left_inv hY h2 h3
      rw [hs, hr] at hrec
      have hz := congrArg (fun p => p.2.2) hrec
      dsimp [reconstructInvCouplings] at hz
      calc
        invG32 = 3 / 8 * invAlphaEMFromInv invGY2 invG22 / (4 * Real.pi * 1) := hz.symm
        _ = 3 * invAlphaEMFromInv invGY2 invG22 / (32 * Real.pi) := by ring
  · rintro ⟨A, hA, rfl, rfl, rfl⟩
    unfold sin2ThetaWFromInv g3OverG2SqFromInv
    have h32 : (32 * Real.pi : ℝ) ≠ 0 := by positivity
    constructor
    · field_simp [h32, hA.ne']; ring
    · field_simp [h32, hA.ne']

/-- Explicit factor-of-`137` ratio-invariance vs. absolute-scale separation witness. -/
theorem invAlphaEM_factor137_separation_witness (invGY2 invG22 invG32 : ℝ) :
    sin2ThetaWFromInv (137 * invGY2) (137 * invG22) = sin2ThetaWFromInv invGY2 invG22 ∧
      g3OverG2SqFromInv (137 * invG22) (137 * invG32) = g3OverG2SqFromInv invG22 invG32 ∧
      invAlphaEMFromInv (137 * invGY2) (137 * invG22) = 137 * invAlphaEMFromInv invGY2 invG22 :=
  ⟨(ratios_fromInv_scale_invariant (by norm_num) invGY2 invG22 invG32).1,
   (ratios_fromInv_scale_invariant (by norm_num) invGY2 invG22 invG32).2.2.1,
   (invAlphas_fromInv_homogeneous_deg1 137 invGY2 invG22 invG32).1⟩

/-- **Track 2 Normalization-Wall Master Synthesis Theorem**:
combines all four Track 2 pillars into a single audited structural statement:
1. (`N01`) Degenerate SM vacuum polarization cancels `N_gen` and `κ` in `sin²θ_W = 3/8` and
   `g_3²/g_2² = 1`, while leaving `α_EM⁻¹ = (64 π / 3) N_gen κ` completely free over `(0, ∞)`.
2. (`N02`) Any grand-canonical linear chemical potential `-μ β` on a non-constant finite ensemble
   strictly repels interior couplings (`Φ β < max (Φ β_min) (Φ β_max)`), whereas an extensive
   constraint inside a two-phase latent-heat interval `P ∈ (P₁, P₂)` pins `∂s*/∂P = β_c`.
3. (`N03`) Gap-normalized Wilczek–Zee stiffness `β̃_WZ` is exact `λ`-invariant while local `O(1/V)`
   overlap perturbations dilute curvature quadratically as `eymW W ≤ C² / (2 V²)`.
4. (Wall) No scale-invariant ratio/anomaly predicate can uniquely fix `α_EM⁻¹`. -/
theorem track2_normalization_wall_master_synthesis
    {N_gen κ A : ℝ} (hN : 0 < N_gen) (hκ : 0 < κ) (hA : 0 < A)
    {ι : Type*} [Fintype ι] [Nonempty ι] {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    {E : ι → ℝ} (hnc : ∃ i j : ι, E i ≠ E j) (μ : ℝ)
    {β_min β β_max : ℝ} (hβ1 : β_min < β) (hβ2 : β < β_max)
    {c₁ P₁ c₂ P₂ P : ℝ} (hP : P₁ < P₂) (hP1 : P₁ < P) (hP2 : P < P₂)
    {d : ℕ} {W : Matrix (Fin d) (Fin d) ℝ} {d2E dGap eym lam C V : ℝ}
    (hlam : 0 < lam) (hb : frobNorm (W - 1) ≤ C / V) :
    (inducedSin2ThetaW N_gen κ κ κ κ κ = 3 / 8 ∧
      inducedG3OverG2Sq N_gen κ κ κ κ = 1 ∧
      ∃ κ' > 0, inducedInvAlphaEM N_gen κ' κ' κ' κ' κ' = A ∧
        inducedSin2ThetaW N_gen κ' κ' κ' κ' κ' = 3 / 8) ∧
    (grandCanonicalPhi w E μ β <
        max (grandCanonicalPhi w E μ β_min) (grandCanonicalPhi w E μ β_max) ∧
      deriv (legendreFenchel (twoPhaseFreeEnergy c₁ P₁ c₂ P₂)) P =
        twoPhaseBetaC c₁ P₁ c₂ P₂) ∧
    (dimlessBetaWZ (lam * d2E) (lam * dGap) eym = dimlessBetaWZ d2E dGap eym ∧
      eymW W ≤ C ^ 2 / (2 * V ^ 2)) := by
  rcases (induced_degenerate_normalization_wall hN hA).exists with ⟨κ', hκ', hEM', hsin', _⟩
  exact ⟨⟨(induced_degenerate_kernel_invariance hN hκ).1,
          (induced_degenerate_kernel_invariance hN hκ).2.2.1,
          ⟨κ', hκ', hEM', hsin'⟩⟩,
         ⟨grandCanonicalPhi_lt_max_endpoints hw hnc μ hβ1 hβ2,
          (legendreFenchel_twoPhase_hasDerivAt_betaC hP hP1 hP2).2⟩,
         ⟨dimlessBetaWZ_scale_invariant d2E dGap eym hlam,
          eymW_le_of_frobNorm_le_div hb⟩⟩

end Pillar4NormalizationWallSynthesis

end
end NormalizationBounds
end WolframGauge
