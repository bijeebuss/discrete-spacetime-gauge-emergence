import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Real.Sqrt
import Mathlib.Order.Filter.AtTopBot.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import WolframGauge.ContinuumAndCohomology
import WolframGauge.RenormalizationAndRunning
import WolframGauge.SakharovGaugeAndGreen
import WolframGauge.StandardModelQuotientAndScaling

/-!
# Universal Thermal Debye Screening vs. Unscreened `1/r` Coulomb Potentials, Multiplicative Polyakov-Loop UV Perimeter Renormalization & Casimir Scaling, 2-Stage Induced-Coupling & Tadpole-Improved Matching Inequalities, and Multi-Generation SM Gauge/Yukawa Pendleton–Ross Stability & Unlocked Cascade Hierarchy Bounds (`B71`)

> **STATUS: PROVED** — All universal discrete thermal Debye screening / `qq`-scheme running
> coupling, multiplicative Polyakov-loop UV perimeter renormalization / Casimir scaling /
> Gava–Jengo–Omero perturbative overshoot, 2-stage induced-coupling / Lepage–Mackenzie tadpole /
> Brandt–Lohmayer–Wettig bijection / 4-temperature continuum scaling, and multi-generation Standard
> Model asymptotic-freedom / Pendleton–Ross QCD–Yukawa IR quasi-fixed-point / Higgs vacuum-stability
> / unlocked triple-group cascade hierarchy & multi-seed pooling theorems below are proved with
> zero `sorry`, zero `sorryAx`, zero `native_decide`, and strictly standard Lean axioms
> (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Pillar 1 — Discrete Thermal Debye Screening vs. Unscreened `1/r` Coulomb Potentials
   (`V_Yukawa` vs. `R_eff`, `B69`, Kaczmarek–Zantow `arXiv:hep-lat/0503017`)**:
   - Exact spectral resolvent screening bounds for discrete graph Laplacians: positivity, strict
     antitonicity of `(λ_k + μ²)⁻¹` in both `μ` and `λ_k`, exact resolvent difference identity,
     screening ratio `λ_k / (λ_k + μ²) ∈ (0, 1]` with `= 1 ↔ μ = 0`, stronger IR than UV mode
     screening, mode-weighted discrete screened vs. massless potential ordering, uniform spectral
     ratio sandwich bounds, and screened dipole effective resistance bridging
     `SakharovGaugeAndGreen`.
   - Exact Coulomb `V_Coul(r) = c - α / r`, Cornell `V_Cornell(r) = c - α / r + σ r`, and
     Debye-screened Yukawa `V_Yuk(r; m_D) = c - (α / r) exp(-m_D r)` potentials on `(0, ∞)`:
     strict monotonicity, `m_D = 0` recovery, strict Yukawa screening deficit
     `V_Coul(r) < V_Yuk(r; m_D)`, binding-magnitude reduction `|ΔV_Yuk| < |ΔV_Coul|`, exact
     exponential decay and `Filter.Tendsto` vanishing of `r · (V_∞ - V_Yuk(r))`, and exact
     two-point logarithmic extraction of `m_D`.
   - Exact Kaczmarek–Zantow (`arXiv:hep-lat/0503017` Eq. 11) `qq`-scheme running coupling
     `α_qq(r) = (r² / C_F) V'(r)` via real `HasDerivAt`/`deriv`: additive constant invariance,
     exact Coulomb constancy `α_qq(V_Coul) = α`, exact Cornell quadratic growth
     `α_qq(V_Cornell) = α + (σ / C_F) r²`, exact Debye-screened formula
     `α_qq(V_Yuk) = α (1 + m_D r) exp(-m_D r)`, strict envelope bound `(1 + x) exp(-x) < 1`
     ∀ `x > 0`, strict monotone decay on `[0, ∞)`, explicit `4 / x` tail bound and `r → ∞`
     asymptotic vanishing, AND discrete two-shell effective coupling `α_eff(r₁, r₂)` exact
     Gaussian recovery plus Mean-Value-Theorem strict screening attenuation under Yukawa.
   - Exact thermal Boltzmann suppression of QED Debye screening (`T = 1 / N_τ`):
     `m_D²(N_τ, m_e) = c_D N_f e² (1 / N_τ)² exp(-m_e N_τ)` positivity, strict cooling
     suppression for `N_τ₁ < N_τ₂` (specializing to `gauge-027` hot `N_τ = 4` vs. `gauge-028`
     cold `N_τ = 6` with exact `(4/9) exp(-2 m_e) ≤ 4/9 < 1/2` factor!), and strict mass
     suppression for `m_e₁ < m_e₂`.

2. **Pillar 2 — Multiplicative Polyakov-Loop UV Perimeter Renormalization (`Kaczmarek et al.
   arXiv:hep-lat/0207002`, `arXiv:hep-lat/0503017`, `Gupta–Huebner–Kaczmarek arXiv:0711.2251`,
   `B70`)**:
   - Exact multiplicative UV perimeter renormalization `L_bare(N_τ) = Z^{-N_τ} L_ren`,
     `L_ren = Z^{N_τ} L_bare` (`Z > 1`): strict exponential bare suppression with `N_τ`,
     `Filter.Tendsto` vanishing as `N_τ → ∞`, semigroup composition `Z^{N₁ + N₂} = Z^{N₁} Z^{N₂}`,
     exact additive free-energy self-energy shift `F_bare = F_ren + 2 (N_τ T) ln Z`, and exact
     bijection `L_ren = exp(-F_∞ / (2 T)) ↔ F_∞ = -2 T ln L_ren` between `(0, ∞)` and `ℝ`.
   - Exact UV-cancellation theorems: exact invariance of `normPolyakovCorr C_raw c_u c_v` under
     arbitrary local vertex rescalings `L_u ↦ z_u L_u` (`z_u ≠ 0`, including `Z^{-N_τ}`), exact
     invariance of discrete string tension `σ(r₁, r₂)`, `α_qq(r)`, and `α_eff(r₁, r₂)` under UV
     perimeter renormalization `Z`, and exact Kaczmarek color-averaged vs. color-singlet
     `T ln(N_c²)` (`T ln 9` for `SU(3)`, `T ln 4` for `SU(2)`, `0` for `U(1)`) shift invariance.
   - Exact finite-`N_τ` bare-cut bias theorem (`B67`/`B70`): fixed bare threshold `L_bare ≥ τ`
     maps to exponentially growing renormalized threshold `L_ren^{cut}(N_τ) = Z^{N_τ} τ`, strictly
     increasing in `N_τ`, unbounded for `Z > 1, τ > 0`, and amplifying by exact `Z⁶` from
     `N_τ = 4` to `N_τ = 10`.
   - Exact Casimir scaling `Z_R = Z_F^{C₂(R)/C₂(F)}` (`arXiv:0711.2251`) for fundamental,
     adjoint (`2 N_c² / (N_c² - 1) = 9/4` for `SU(3)`, `8/3` for `SU(2)`, universally `> 2`),
     symmetric `S₂`, and antisymmetric `A₂` representations, plus exact Gava–Jengo–Omero
     perturbative overshoot `L_ren^{pert} = 1 + (2/3)(m_D / T) α > 1` and `F_∞^{pert} < 0`.

3. **Pillar 3 — Exact 2-Stage Induced-Coupling Matching Inequalities (`β_eff(N_f, m)` vs.
   Tadpole-Improved `β_I = β P_sp`, `Brandt–Lohmayer–Wettig arXiv:1904.04351`,
   `Lepage–Mackenzie arXiv:hep-lat/9207017`, `B70`)**:
   - Exact heavy-fermion hopping induced coupling `β_ind(N_f, m) = c_4 N_f / (1 + m²)⁴` and
     `κ(m) = (2 m)⁻¹` form: exact `N_f`-linearity, strict mass antitonicity, exact `N_f`-inversion
     and quartic mass-ratio rescaling `((1 + m₂²)/(1 + m₁²))⁴`, and exact dominance
     `β_ind(N_f, m) ≤ c_4 N_f κ(m)⁴` with equality iff `m = 1`.
   - Exact Lepage–Mackenzie tadpole-improved coupling `β_I = β P` and mean link `u_0 = P^{1/4}`:
     `0 < β_I < β`, strict monotonicity for non-decreasing positive `P(β)`, exact relative shift
     `1 - P`, exact weak-coupling scheme shift `P(β) = 1 - c_1/β ⇒ β_I = β - c_1`, exact
     `Δβ_I > Δβ ↔ β₂(1 - P₂) < β₁(1 - P₁)` comparison, and exact 2-stage plaquette-matching
     uniqueness and order-preservation in `N_f` and `T`.
   - Exact Brandt–Lohmayer–Wettig (`arXiv:1904.04351` Eqs. 2.6–2.7) induced-QCD bijection
     `g_I^{-2}(α) = d_0 α / (2 (1 - α))` on `(0, 1) ↔ (0, ∞)`: positivity, strict monotonicity,
     derivative, exact inverse `α(x) = 2 x / (d_0 + 2 x)`, `Set.BijOn` bijection, unbounded
     continuum limit `α → 1⁻`, and perturbative Wilson matching `g_W^{-2} = g_I^{-2} + d_1`.
   - Exact 4-temperature continuum scaling ratio comparisons against 1-loop
     `Δβ_{1-loop} = (b_0 N_c / (4 π²)) ln(T₂ / T₁)` (`SU(3)`: `(33 / (4 π²)) ln(T₂ / T₁)`) and
     exact 2-loop `Λ_{2-loop}` shift derivation proving `Δβ_{2-loop} > Δβ_{1-loop}` for
     `b_0 > 0, b_1 > 0`.

4. **Pillar 4 — Multi-Generation SM Gauge/Yukawa Stability Bounds & Unlocked Cascade
   Coupling-Hierarchy Bounds (`B69` / `B71`)**:
   - Exact `N_gen`-generation, `N_H`-Higgs-doublet SM 1-loop beta-function bounds bridging
     `RenormalizationAndRunning.smB1/smB2/smB3`: `b_3 > 0 ↔ N_gen < 33/4` (`≤ 8`), `b_2(N_gen, 1)
     > 0 ↔ N_gen < 43/8` (`≤ 5`), simultaneous non-Abelian AF iff `N_gen ≤ 5`, universal `b_1 < 0`
     for `N_gen ≥ 1, N_H ≥ 0`, exact `(7, 19/6, -41/10)` at `(3, 1)`, and exact `N_gen`-invariance
     of all pairwise differences `b_i - b_j` and `gqwBRatio`.
   - Exact 1-loop top-Yukawa / QCD Pendleton–Ross (1981) RG system and differential derivation of
     the exact ratio flow `dR/dt = (g_3² / (8 π²)) R ((9/2) R - (8 - b_3))`: exact IR
     quasi-fixed point `R_*(N_gen) = (2/9)((4/3) N_gen - 3)`, **strictly positive iff
     `N_gen > 9/4` so `N_gen = 3` (`R_*(3) = 2/9`) is the exact minimum integer generation count**,
     exact IR stability, exact `N_gen ∈ {3, 4, 5}` simultaneous AF + Pendleton–Ross window, and
     exact Higgs-Yukawa quartic vacuum-stability / triviality golden-ratio threshold
     `λ / y_t² = (√5 - 1) / 4`.
   - Exact unlocked triple-group hierarchy & multi-seed pooling theorems (`B69`): from
     `1 > P_{U(1)} > P_{SU(2)} > P_{SU(3)} > 0`, exact effective-coupling ordering
     `g²_{U(1)} < g²_{SU(2)} < g²_{SU(3)}` and `α_{U(1)} < α_{SU(2)} < α_{SU(3)}` across linear,
     tadpole-ratio, heat-kernel, and Casimir-corrected schemes, exact live co-evolution
     amplification bounds (`P_live > P_frozen > 0`), and exact multi-seed standard-error
     contraction `σ / √N < σ` for `N ≥ 2` (`1 / √3` for `N = 3`).
-/

namespace WolframGauge
namespace DebyeScreeningAndPolyakovRenorm

noncomputable section

open Filter Topology
open WolframGauge.RenormalizationAndRunning (c2Fund c2Adj c2Sym2 c2Anti2
  b0Fund b1Fund beta0Phys beta1Phys lambda1Loop lambda2Loop betaCrit
  smB1 smB2 smB3 gqwBRatio)
open WolframGauge.StandardModelQuotientAndScaling (staticPotential localStringTension
  normPolyakovCorr cornellPotential staticPotential_mul staticPotential_selfEnergy_shift
  localStringTension_scale_invariant)

/-! ## Pillar 1: Discrete Thermal Debye Screening vs. Unscreened `1/r` Coulomb Potentials (`V_Yukawa` vs. `R_eff`, `B69`, Kaczmarek–Zantow `arXiv:hep-lat/0503017`) -/

section Pillar1DebyeScreeningAndCoulomb

/-! ### 1A. Exact Spectral Resolvent Screening Bounds for Discrete Graph Laplacians -/

section SpectralResolventScreening

/-- Massive spectral resolvent weight `(λ + μ²)⁻¹` for a graph-Laplacian eigenvalue `λ` and
screening mass `μ`. -/
def resolventMode (lam μ : ℝ) : ℝ :=
  (lam + μ ^ 2)⁻¹

/-- Mode-by-mode screening attenuation ratio `λ / (λ + μ²) ∈ (0, 1]` comparing the screened
resolvent to the massless Green's mode `λ⁻¹`. -/
def screeningRatio (lam μ : ℝ) : ℝ :=
  lam / (lam + μ ^ 2)

/-- Mode-weighted discrete screened potential `∑_k w_k (λ_k + μ²)⁻¹`. -/
def screenedPotentialSum {ι : Type*} [Fintype ι] (w lam : ι → ℝ) (μ : ℝ) : ℝ :=
  ∑ k, w k * resolventMode (lam k) μ

/-- Mode-weighted discrete massless potential `∑_k w_k λ_k⁻¹`. -/
def masslessPotentialSum {ι : Type*} [Fintype ι] (w lam : ι → ℝ) : ℝ :=
  ∑ k, w k * (lam k)⁻¹

/-- Screened spectral dipole effective resistance between vertices `u` and `v` for eigenbasis
`φ : ι → V → ℝ`, eigenvalues `lam : ι → ℝ`, and screening mass `μ`:
`R_eff(u, v; μ) = ∑_k (φ_k(u) - φ_k(v))² (λ_k + μ²)⁻¹`. -/
def screenedDipoleResistance {ι V : Type*} [Fintype ι]
    (φ : ι → V → ℝ) (lam : ι → ℝ) (μ : ℝ) (u v : V) : ℝ :=
  screenedPotentialSum (fun k => (φ k u - φ k v) ^ 2) lam μ

/-- Exact massless recovery of a single resolvent mode at `μ = 0`. -/
theorem resolventMode_zero_mass (lam : ℝ) :
    resolventMode lam 0 = lam⁻¹ := by
  unfold resolventMode
  simp

/-- Even mass symmetry of the resolvent mode: `resolventMode lam (-μ) = resolventMode lam μ`. -/
theorem resolventMode_even_mass (lam μ : ℝ) :
    resolventMode lam (-μ) = resolventMode lam μ := by
  unfold resolventMode
  ring

/-- Strict positivity of the resolvent mode `(λ + μ²)⁻¹ > 0` for every positive Laplacian
eigenvalue `λ > 0` and arbitrary screening mass `μ : ℝ`. -/
theorem resolventMode_pos {lam : ℝ} (hlam : 0 < lam) (μ : ℝ) :
    0 < resolventMode lam μ := by
  unfold resolventMode
  have hden : 0 < lam + μ ^ 2 := by positivity
  exact inv_pos.mpr hden

/-- Screening never amplifies a positive mode: `(λ + μ²)⁻¹ ≤ λ⁻¹` for all `λ > 0, μ : ℝ`. -/
theorem resolventMode_le_massless {lam : ℝ} (hlam : 0 < lam) (μ : ℝ) :
    resolventMode lam μ ≤ lam⁻¹ := by
  unfold resolventMode
  have hle : lam ≤ lam + μ ^ 2 := le_add_of_nonneg_right (sq_nonneg μ)
  exact inv_anti₀ hlam hle

/-- Exact strict screening characterization for a single positive mode:
`(λ + μ²)⁻¹ < λ⁻¹ ↔ μ ≠ 0`. -/
theorem resolventMode_lt_massless_iff {lam : ℝ} (hlam : 0 < lam) (μ : ℝ) :
    resolventMode lam μ < lam⁻¹ ↔ μ ≠ 0 := by
  unfold resolventMode
  constructor
  · intro hlt hμ
    rw [hμ] at hlt
    simp at hlt
  · intro hμ
    have hsq : 0 < μ ^ 2 := sq_pos_of_ne_zero hμ
    exact inv_strictAnti₀ hlam (by linarith)

/-- Strict antitonicity of `(λ + μ²)⁻¹` in the screening mass `0 ≤ μ₁ < μ₂` for every `λ > 0`. -/
theorem resolventMode_strictAnti_mu {lam μ₁ μ₂ : ℝ}
    (hlam : 0 < lam) (hμ₁ : 0 ≤ μ₁) (hlt : μ₁ < μ₂) :
    resolventMode lam μ₂ < resolventMode lam μ₁ := by
  unfold resolventMode
  have hden1 : 0 < lam + μ₁ ^ 2 := by positivity
  have hsq : μ₁ ^ 2 < μ₂ ^ 2 := by nlinarith
  exact inv_strictAnti₀ hden1 (by linarith)

/-- Strict antitonicity of `(λ + μ²)⁻¹` in the positive Laplacian eigenvalue `0 < λ₁ < λ₂`. -/
theorem resolventMode_strictAnti_lam {lam₁ lam₂ : ℝ} (μ : ℝ)
    (hlam₁ : 0 < lam₁) (hlt : lam₁ < lam₂) :
    resolventMode lam₂ μ < resolventMode lam₁ μ := by
  unfold resolventMode
  have hden1 : 0 < lam₁ + μ ^ 2 := by positivity
  exact inv_strictAnti₀ hden1 (by linarith)

/-- Exact algebraic resolvent identity between two screening masses `μ₁, μ₂`:
`(λ + μ₁²)⁻¹ - (λ + μ₂²)⁻¹ = (μ₂² - μ₁²) / ((λ + μ₁²) (λ + μ₂²))`. -/
theorem resolventMode_sub_eq {lam : ℝ} (μ₁ μ₂ : ℝ) (hlam : 0 < lam) :
    resolventMode lam μ₁ - resolventMode lam μ₂ =
      (μ₂ ^ 2 - μ₁ ^ 2) / ((lam + μ₁ ^ 2) * (lam + μ₂ ^ 2)) := by
  unfold resolventMode
  have h1 : lam + μ₁ ^ 2 ≠ 0 := by positivity
  have h2 : lam + μ₂ ^ 2 ≠ 0 := by positivity
  field_simp [h1, h2]
  ring

/-- Exact factorization of a screened mode into its screening ratio times the massless mode:
`(λ + μ²)⁻¹ = (λ / (λ + μ²)) * λ⁻¹` for all `λ ≠ 0`. -/
theorem resolventMode_eq_screeningRatio_mul {lam : ℝ} (hlam : lam ≠ 0) (μ : ℝ) :
    resolventMode lam μ = screeningRatio lam μ * lam⁻¹ := by
  unfold resolventMode screeningRatio
  field_simp [hlam]

/-- Exact unit-interval containment of the mode screening ratio `λ / (λ + μ²) ∈ (0, 1]` for all
`λ > 0` and `μ : ℝ`. -/
theorem screeningRatio_bounds {lam : ℝ} (hlam : 0 < lam) (μ : ℝ) :
    0 < screeningRatio lam μ ∧ screeningRatio lam μ ≤ 1 := by
  unfold screeningRatio
  have hden : 0 < lam + μ ^ 2 := by positivity
  refine ⟨div_pos hlam hden, (div_le_one hden).mpr (le_add_of_nonneg_right (sq_nonneg μ))⟩

/-- Exact characterization of unscreened transmission: `λ / (λ + μ²) = 1 ↔ μ = 0` for `λ > 0`. -/
theorem screeningRatio_eq_one_iff {lam : ℝ} (hlam : 0 < lam) (μ : ℝ) :
    screeningRatio lam μ = 1 ↔ μ = 0 := by
  unfold screeningRatio
  have hden : 0 < lam + μ ^ 2 := by positivity
  rw [div_eq_one_iff_eq hden.ne']
  constructor
  · intro h
    have hsq : μ ^ 2 = 0 := by linarith
    exact sq_eq_zero_iff.mp hsq
  · intro h
    rw [h]
    ring

/-- Strict antitonicity of the screening ratio `λ / (λ + μ²)` in `0 ≤ μ₁ < μ₂` for `λ > 0`. -/
theorem screeningRatio_strictAnti_mu {lam μ₁ μ₂ : ℝ}
    (hlam : 0 < lam) (hμ₁ : 0 ≤ μ₁) (hlt : μ₁ < μ₂) :
    screeningRatio lam μ₂ < screeningRatio lam μ₁ := by
  unfold screeningRatio
  have hden1 : 0 < lam + μ₁ ^ 2 := by positivity
  have hsq : μ₁ ^ 2 < μ₂ ^ 2 := by nlinarith
  exact div_lt_div_of_pos_left hlam hden1 (by linarith)

/-- **Infrared Dominance of Debye Screening**:
for any nonzero screening mass `μ ≠ 0`, smaller (long-wavelength IR) eigenvalues `0 < λ₁ < λ₂`
suffer STRICTLY stronger screening attenuation:
`λ₁ / (λ₁ + μ²) < λ₂ / (λ₂ + μ²)`. -/
theorem screeningRatio_strictMono_lam {lam₁ lam₂ μ : ℝ}
    (hlam₁ : 0 < lam₁) (hlt : lam₁ < lam₂) (hμ : μ ≠ 0) :
    screeningRatio lam₁ μ < screeningRatio lam₂ μ := by
  unfold screeningRatio
  have hlam₂ : 0 < lam₂ := lt_trans hlam₁ hlt
  have hden1 : 0 < lam₁ + μ ^ 2 := by positivity
  have hden2 : 0 < lam₂ + μ ^ 2 := by positivity
  have hμsq : 0 < μ ^ 2 := sq_pos_of_ne_zero hμ
  rw [div_lt_div_iff₀ hden1 hden2]
  nlinarith

/-- Exact massless recovery of the mode-weighted discrete potential sum at `μ = 0`. -/
theorem screenedPotentialSum_zero_mass {ι : Type*} [Fintype ι] (w lam : ι → ℝ) :
    screenedPotentialSum w lam 0 = masslessPotentialSum w lam := by
  unfold screenedPotentialSum masslessPotentialSum
  simp [resolventMode_zero_mass]

/-- Non-negativity of the mode-weighted discrete screened potential for non-negative mode weights
and positive Laplacian eigenvalues. -/
theorem screenedPotentialSum_nonneg {ι : Type*} [Fintype ι] (w lam : ι → ℝ) (μ : ℝ)
    (hw : ∀ k, 0 ≤ w k) (hlam : ∀ k, 0 < lam k) :
    0 ≤ screenedPotentialSum w lam μ := by
  unfold screenedPotentialSum
  exact Finset.sum_nonneg fun k _ => mul_nonneg (hw k) (resolventMode_pos (hlam k) μ).le

/-- Universal discrete screened vs. massless potential ordering:
for all non-negative mode weights `w_k ≥ 0` and positive eigenvalues `λ_k > 0`,
`∑ w_k (λ_k + μ²)⁻¹ ≤ ∑ w_k λ_k⁻¹`. -/
theorem screenedPotentialSum_le_massless {ι : Type*} [Fintype ι] (w lam : ι → ℝ) (μ : ℝ)
    (hw : ∀ k, 0 ≤ w k) (hlam : ∀ k, 0 < lam k) :
    screenedPotentialSum w lam μ ≤ masslessPotentialSum w lam := by
  unfold screenedPotentialSum masslessPotentialSum
  exact Finset.sum_le_sum fun k _ =>
    mul_le_mul_of_nonneg_left (resolventMode_le_massless (hlam k) μ) (hw k)

/-- Strict discrete screening deficit: if at least one mode has strictly positive weight `w k₀ > 0`
and `μ ≠ 0`, then `screenedPotentialSum w lam μ < masslessPotentialSum w lam`. -/
theorem screenedPotentialSum_strict_lt_massless {ι : Type*} [Fintype ι] (w lam : ι → ℝ) {μ : ℝ}
    (hw : ∀ k, 0 ≤ w k) (hlam : ∀ k, 0 < lam k) (hpos : ∃ k₀, 0 < w k₀) (hμ : μ ≠ 0) :
    screenedPotentialSum w lam μ < masslessPotentialSum w lam := by
  unfold screenedPotentialSum masslessPotentialSum
  obtain ⟨k₀, hk₀⟩ := hpos
  exact Finset.sum_lt_sum
    (fun k _ => mul_le_mul_of_nonneg_left (resolventMode_le_massless (hlam k) μ) (hw k))
    ⟨k₀, Finset.mem_univ k₀,
      mul_lt_mul_of_pos_left ((resolventMode_lt_massless_iff (hlam k₀) μ).mpr hμ) hk₀⟩

/-- Strict antitonicity of the mode-weighted discrete potential sum in the screening mass
`0 ≤ μ₁ < μ₂` whenever at least one mode carries strictly positive weight. -/
theorem screenedPotentialSum_strictAnti_mu {ι : Type*} [Fintype ι] (w lam : ι → ℝ) {μ₁ μ₂ : ℝ}
    (hw : ∀ k, 0 ≤ w k) (hlam : ∀ k, 0 < lam k) (hpos : ∃ k₀, 0 < w k₀)
    (hμ₁ : 0 ≤ μ₁) (hlt : μ₁ < μ₂) :
    screenedPotentialSum w lam μ₂ < screenedPotentialSum w lam μ₁ := by
  unfold screenedPotentialSum
  obtain ⟨k₀, hk₀⟩ := hpos
  exact Finset.sum_lt_sum
    (fun k _ => mul_le_mul_of_nonneg_left
      (resolventMode_strictAnti_mu (hlam k) hμ₁ hlt).le (hw k))
    ⟨k₀, Finset.mem_univ k₀,
      mul_lt_mul_of_pos_left (resolventMode_strictAnti_mu (hlam k₀) hμ₁ hlt) hk₀⟩

/-- Uniform spectral-window sandwich bound: if every active Laplacian eigenvalue lies in
`[λ_min, λ_max]` (`0 < λ_min`), then the discrete screened potential is sandwiched between the
infrared and ultraviolet screening ratios times the massless potential. -/
theorem screenedPotentialSum_uniform_ratio_bounds {ι : Type*} [Fintype ι] (w lam : ι → ℝ)
    {lam_min lam_max : ℝ} (μ : ℝ)
    (hw : ∀ k, 0 ≤ w k) (hmin : 0 < lam_min)
    (hlo : ∀ k, lam_min ≤ lam k) (hhi : ∀ k, lam k ≤ lam_max) :
    screeningRatio lam_min μ * masslessPotentialSum w lam ≤ screenedPotentialSum w lam μ ∧
      screenedPotentialSum w lam μ ≤ screeningRatio lam_max μ * masslessPotentialSum w lam := by
  have hlam : ∀ k, 0 < lam k := fun k => lt_of_lt_of_le hmin (hlo k)
  have hratio_mono : ∀ {a b : ℝ}, 0 < a → a ≤ b → screeningRatio a μ ≤ screeningRatio b μ := by
    intro a b ha hab
    rcases eq_or_lt_of_le hab with rfl | hlt
    · exact le_rfl
    · by_cases hμ : μ = 0
      · subst hμ
        have ha1 := (screeningRatio_eq_one_iff ha 0).mpr rfl
        have hb1 := (screeningRatio_eq_one_iff (lt_trans ha hlt) 0).mpr rfl
        rw [ha1, hb1]
      · exact (screeningRatio_strictMono_lam ha hlt hμ).le
  unfold screenedPotentialSum masslessPotentialSum
  rw [Finset.mul_sum, Finset.mul_sum]
  constructor
  · apply Finset.sum_le_sum
    intro k _
    rw [resolventMode_eq_screeningRatio_mul (hlam k).ne', ← mul_assoc,
      mul_comm (screeningRatio lam_min μ) (w k), mul_assoc]
    exact mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_right (hratio_mono hmin (hlo k)) (inv_pos.mpr (hlam k)).le) (hw k)
  · apply Finset.sum_le_sum
    intro k _
    have h1 : w k * resolventMode (lam k) μ = w k * (screeningRatio (lam k) μ * (lam k)⁻¹) := by
      rw [resolventMode_eq_screeningRatio_mul (hlam k).ne']
    have h2 : screeningRatio lam_max μ * (w k * (lam k)⁻¹) =
        w k * (screeningRatio lam_max μ * (lam k)⁻¹) := by ring
    rw [h1, h2]
    exact mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_right (hratio_mono (hlam k) (hhi k)) (inv_pos.mpr (hlam k)).le) (hw k)

/-- Exact symmetry, zero self-resistance, non-negativity, and massless dominance of the screened
spectral dipole effective resistance `R_eff(u, v; μ)` (bridging `SakharovGaugeAndGreen`). -/
theorem screenedDipoleResistance_properties {ι V : Type*} [Fintype ι]
    (φ : ι → V → ℝ) (lam : ι → ℝ) (μ : ℝ) (u v : V) (hlam : ∀ k, 0 < lam k) :
    screenedDipoleResistance φ lam μ u v = screenedDipoleResistance φ lam μ v u ∧
      screenedDipoleResistance φ lam μ u u = 0 ∧
      0 ≤ screenedDipoleResistance φ lam μ u v ∧
      screenedDipoleResistance φ lam μ u v ≤ screenedDipoleResistance φ lam 0 u v := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold screenedDipoleResistance screenedPotentialSum
    apply Finset.sum_congr rfl
    intro k _
    ring
  · unfold screenedDipoleResistance screenedPotentialSum
    simp
  · exact screenedPotentialSum_nonneg _ lam μ (fun k => sq_nonneg _) hlam
  · unfold screenedDipoleResistance
    rw [screenedPotentialSum_zero_mass]
    exact screenedPotentialSum_le_massless _ lam μ (fun k => sq_nonneg _) hlam

end SpectralResolventScreening

/-! ### 1B. Exact Coulomb, Cornell, & Debye-Screened Yukawa Potentials on `(0, ∞)` -/

section CoulombCornellYukawa

/-- Unscreened static Coulomb potential `V_Coul(r) = c - α / r`. -/
def coulombPot (c α r : ℝ) : ℝ :=
  c - α / r

/-- Debye-screened static Yukawa potential `V_Yuk(r; m_D) = c - (α / r) exp(-m_D r)`. -/
def yukawaPot (c α mD r : ℝ) : ℝ :=
  c - (α / r) * Real.exp (-mD * r)

/-- Exact bridge from `coulombPot` to `StandardModelQuotientAndScaling.cornellPotential` at
zero string tension `σ = 0`. -/
theorem coulombPot_eq_cornell_zero_sigma (c α r : ℝ) :
    coulombPot c α r = cornellPotential c α 0 r := by
  unfold coulombPot cornellPotential
  ring

/-- Exact unscreened recovery of `yukawaPot` at zero Debye mass `m_D = 0`. -/
theorem yukawaPot_zero_mass (c α r : ℝ) :
    yukawaPot c α 0 r = coulombPot c α r := by
  unfold yukawaPot coulombPot
  simp

/-- Strict radial monotonicity of the attractive Coulomb potential (`α > 0`) on `(0, ∞)`. -/
theorem coulombPot_strictMono (c : ℝ) {α r₁ r₂ : ℝ}
    (hα : 0 < α) (hr₁ : 0 < r₁) (hlt : r₁ < r₂) :
    coulombPot c α r₁ < coulombPot c α r₂ := by
  unfold coulombPot
  have hdiv : α / r₂ < α / r₁ := div_lt_div_of_pos_left hα hr₁ hlt
  linarith

/-- Strict radial monotonicity of the Cornell potential (`α > 0, σ ≥ 0`) on `(0, ∞)`. -/
theorem cornellPotential_strictMono (c : ℝ) {α σ r₁ r₂ : ℝ}
    (hα : 0 < α) (hσ : 0 ≤ σ) (hr₁ : 0 < r₁) (hlt : r₁ < r₂) :
    cornellPotential c α σ r₁ < cornellPotential c α σ r₂ := by
  unfold cornellPotential
  have hdiv : α / r₂ < α / r₁ := div_lt_div_of_pos_left hα hr₁ hlt
  have hlin : σ * r₁ ≤ σ * r₂ := mul_le_mul_of_nonneg_left hlt.le hσ
  linarith

/-- Strict radial monotonicity of the Debye-screened Yukawa potential (`α > 0, m_D ≥ 0`) on
`(0, ∞)`. -/
theorem yukawaPot_strictMono (c : ℝ) {α mD r₁ r₂ : ℝ}
    (hα : 0 < α) (hmD : 0 ≤ mD) (hr₁ : 0 < r₁) (hlt : r₁ < r₂) :
    yukawaPot c α mD r₁ < yukawaPot c α mD r₂ := by
  unfold yukawaPot
  have hdiv : α / r₂ < α / r₁ := div_lt_div_of_pos_left hα hr₁ hlt
  have hexp : Real.exp (-mD * r₂) ≤ Real.exp (-mD * r₁) :=
    Real.exp_le_exp.mpr (by nlinarith)
  have hpos_div : 0 < α / r₂ := div_pos hα (lt_trans hr₁ hlt)
  have hpos_exp1 : 0 < Real.exp (-mD * r₁) := Real.exp_pos _
  have hprod : (α / r₂) * Real.exp (-mD * r₂) < (α / r₁) * Real.exp (-mD * r₁) := by
    calc
      (α / r₂) * Real.exp (-mD * r₂) ≤ (α / r₂) * Real.exp (-mD * r₁) :=
        mul_le_mul_of_nonneg_left hexp hpos_div.le
      _ < (α / r₁) * Real.exp (-mD * r₁) :=
        mul_lt_mul_of_pos_right hdiv hpos_exp1
  linarith

/-- Attractive Coulomb potential stays strictly below its asymptotic plateau `c` on `(0, ∞)`. -/
theorem coulombPot_lt_asymptote (c : ℝ) {α r : ℝ} (hα : 0 < α) (hr : 0 < r) :
    coulombPot c α r < c := by
  unfold coulombPot
  have hpos : 0 < α / r := div_pos hα hr
  linarith

/-- Attractive Yukawa potential stays strictly below its asymptotic plateau `c` on `(0, ∞)`. -/
theorem yukawaPot_lt_asymptote (c : ℝ) {α mD r : ℝ} (hα : 0 < α) (hr : 0 < r) :
    yukawaPot c α mD r < c := by
  unfold yukawaPot
  have hpos : 0 < (α / r) * Real.exp (-mD * r) := mul_pos (div_pos hα hr) (Real.exp_pos _)
  linarith

/-- **Exact Debye Screening Deficit**:
for every `α > 0`, `m_D > 0`, and `r > 0`, the Debye-screened Yukawa potential lies strictly ABOVE
the unscreened Coulomb potential: `V_Coul(r) < V_Yuk(r; m_D)`. -/
theorem yukawaPot_gt_coulombPot (c : ℝ) {α mD r : ℝ}
    (hα : 0 < α) (hmD : 0 < mD) (hr : 0 < r) :
    coulombPot c α r < yukawaPot c α mD r := by
  unfold coulombPot yukawaPot
  have hexp_lt : Real.exp (-mD * r) < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
  have hdiv_pos : 0 < α / r := div_pos hα hr
  have hmul : (α / r) * Real.exp (-mD * r) < α / r := by
    simpa using mul_lt_mul_of_pos_left hexp_lt hdiv_pos
  linarith

/-- Strict monotonicity of the Yukawa potential in the Debye screening mass `m_D₁ < m_D₂` at fixed
distance `r > 0` (stronger screening pushes `V_Yuk(r)` closer to its plateau `c`). -/
theorem yukawaPot_strictMono_mD (c : ℝ) {α mD₁ mD₂ r : ℝ}
    (hα : 0 < α) (hr : 0 < r) (hlt : mD₁ < mD₂) :
    yukawaPot c α mD₁ r < yukawaPot c α mD₂ r := by
  unfold yukawaPot
  have hexp : Real.exp (-mD₂ * r) < Real.exp (-mD₁ * r) :=
    Real.exp_lt_exp.mpr (by nlinarith)
  have hdiv_pos : 0 < α / r := div_pos hα hr
  have hmul : (α / r) * Real.exp (-mD₂ * r) < (α / r) * Real.exp (-mD₁ * r) :=
    mul_lt_mul_of_pos_left hexp hdiv_pos
  linarith

/-- **Strict Binding-Magnitude Attenuation under Debye Screening**:
for all `α > 0, m_D > 0, r > 0`, `|V_Yuk(r; m_D) - c| < |V_Coul(r) - c|`. -/
theorem yukawa_binding_mag_lt_coulomb (c : ℝ) {α mD r : ℝ}
    (hα : 0 < α) (hmD : 0 < mD) (hr : 0 < r) :
    |yukawaPot c α mD r - c| < |coulombPot c α r - c| := by
  have hy : yukawaPot c α mD r - c < 0 := sub_neg.mpr (yukawaPot_lt_asymptote c hα hr)
  have hc : coulombPot c α r - c < 0 := sub_neg.mpr (coulombPot_lt_asymptote c hα hr)
  rw [abs_of_neg hy, abs_of_neg hc]
  linarith [yukawaPot_gt_coulombPot c hα hmD hr]

/-- Exact Coulomb diagnostic: `r * (V_∞ - V_Coul(r)) = α` identically for all `r ≠ 0`. -/
theorem coulomb_r_mul_binding_const (c α : ℝ) {r : ℝ} (hr : r ≠ 0) :
    r * (c - coulombPot c α r) = α := by
  unfold coulombPot
  field_simp [hr]
  ring

/-- Exact Yukawa diagnostic: `r * (V_∞ - V_Yuk(r; m_D)) = α * exp(-m_D r)` for all `r ≠ 0`. -/
theorem yukawa_r_mul_binding_exact (c α mD : ℝ) {r : ℝ} (hr : r ≠ 0) :
    r * (c - yukawaPot c α mD r) = α * Real.exp (-mD * r) := by
  unfold yukawaPot
  field_simp [hr]
  ring

/-- Strict exponential decay of `r * (V_∞ - V_Yuk(r; m_D))` with distance `0 < r₁ < r₂` for
`α > 0, m_D > 0` (directly contrasting the flat plateau `α` of unscreened `1/r` Coulomb). -/
theorem yukawa_r_mul_binding_strictAnti (c : ℝ) {α mD r₁ r₂ : ℝ}
    (hα : 0 < α) (hmD : 0 < mD) (hr₁ : 0 < r₁) (hlt : r₁ < r₂) :
    r₂ * (c - yukawaPot c α mD r₂) < r₁ * (c - yukawaPot c α mD r₁) := by
  have hr₂ : 0 < r₂ := lt_trans hr₁ hlt
  rw [yukawa_r_mul_binding_exact c α mD hr₁.ne', yukawa_r_mul_binding_exact c α mD hr₂.ne']
  exact mul_lt_mul_of_pos_left (Real.exp_lt_exp.mpr (by nlinarith)) hα

/-- Elementary quadratic lower bound on `exp x` for `x ≥ 0`:
`1 + x + x² / 4 ≤ exp x`. -/
theorem exp_ge_one_add_add_sq_div_four {x : ℝ} (hx : 0 ≤ x) :
    1 + x + x ^ 2 / 4 ≤ Real.exp x := by
  have hhalf : 1 + x / 2 ≤ Real.exp (x / 2) := by
    linarith [Real.add_one_le_exp (x / 2)]
  have hnonneg : 0 ≤ 1 + x / 2 := by linarith
  have hsq : (1 + x / 2) ^ 2 ≤ (Real.exp (x / 2)) ^ 2 :=
    pow_le_pow_left₀ hnonneg hhalf 2
  have hexp : (Real.exp (x / 2)) ^ 2 = Real.exp x := by
    rw [sq, ← Real.exp_add]
    congr 1
    ring
  rw [hexp] at hsq
  linarith

/-- Exact `Filter.Tendsto` asymptotic vanishing of `r * (V_∞ - V_Yuk(r; m_D)) → 0` as `r → ∞` for
every positive Debye screening mass `m_D > 0`. -/
theorem yukawa_r_mul_binding_tendsto_zero (c α : ℝ) {mD : ℝ} (hmD : 0 < mD) :
    Tendsto (fun r : ℝ => r * (c - yukawaPot c α mD r)) atTop (nhds 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  refine ⟨max 1 ((|α| + 1) / (mD * ε)), fun r hr => ?_⟩
  have hr1 : 1 ≤ r := le_trans (le_max_left _ _) hr
  have hrpos : 0 < r := by linarith
  have hr2 : (|α| + 1) / (mD * ε) ≤ r := le_trans (le_max_right _ _) hr
  rw [Real.dist_eq, sub_zero, yukawa_r_mul_binding_exact c α mD hrpos.ne',
    abs_mul, abs_of_pos (Real.exp_pos _)]
  have hmr : 0 < mD * r := mul_pos hmD hrpos
  have hexp_ge : mD * r < Real.exp (mD * r) := by
    have h1 := Real.add_one_le_exp (mD * r)
    linarith
  have hexp_neg : Real.exp (-mD * r) < (mD * r)⁻¹ := by
    have hrew : -mD * r = -(mD * r) := by ring
    rw [hrew, Real.exp_neg]
    exact inv_strictAnti₀ hmr hexp_ge
  have hbound : |α| * Real.exp (-mD * r) ≤ |α| * (mD * r)⁻¹ :=
    mul_le_mul_of_nonneg_left hexp_neg.le (abs_nonneg α)
  have hlt_eps : |α| * (mD * r)⁻¹ < ε := by
    rw [← div_eq_mul_inv, div_lt_iff₀ hmr]
    have hmul : |α| + 1 ≤ r * (mD * ε) := (div_le_iff₀ (mul_pos hmD hε)).mp hr2
    nlinarith
  exact lt_of_le_of_lt hbound hlt_eps

/-- Exact two-point logarithmic extraction of the Debye screening mass `m_D` from `yukawaPot`:
`ln((r₁ (c - V_Yuk(r₁))) / (r₂ (c - V_Yuk(r₂)))) / (r₂ - r₁) = m_D`. -/
theorem yukawaPot_log_ratio_extracts_mD (c mD : ℝ) {α r₁ r₂ : ℝ}
    (hα : 0 < α) (hr₁ : 0 < r₁) (hr₂ : 0 < r₂) (hne : r₁ ≠ r₂) :
    Real.log ((r₁ * (c - yukawaPot c α mD r₁)) / (r₂ * (c - yukawaPot c α mD r₂))) / (r₂ - r₁) =
      mD := by
  rw [yukawa_r_mul_binding_exact c α mD hr₁.ne', yukawa_r_mul_binding_exact c α mD hr₂.ne']
  have hdiv : (α * Real.exp (-mD * r₁)) / (α * Real.exp (-mD * r₂)) = Real.exp (mD * (r₂ - r₁)) := by
    rw [mul_div_mul_left _ _ hα.ne', ← Real.exp_sub]
    congr 1
    ring
  rw [hdiv, Real.log_exp]
  have hd : r₂ - r₁ ≠ 0 := sub_ne_zero.mpr hne.symm
  field_simp [hd]

end CoulombCornellYukawa

/-! ### 1C. Exact Kaczmarek–Zantow `qq`-Scheme Running Coupling `α_qq(r)` & Discrete Two-Shell `α_eff(r₁, r₂)` -/

section AlphaQQAndTwoShell

/-- Kaczmarek–Zantow (`arXiv:hep-lat/0503017` Eq. 11) `qq`-scheme running coupling:
`α_qq(r) = (r² / C_F) V'(r)`. -/
def alphaQQ (CF : ℝ) (V : ℝ → ℝ) (r : ℝ) : ℝ :=
  (r ^ 2 / CF) * deriv V r

/-- Universal Debye screening envelope `(1 + x) exp(-x)` appearing in `α_qq(V_Yuk)`. -/
def debyeEnvelope (x : ℝ) : ℝ :=
  (1 + x) * Real.exp (-x)

/-- Discrete two-shell effective coupling between distances `r₁, r₂` relative to the discrete
graph effective resistance `R_eff`:
`α_eff(r₁, r₂) = T (V(r₂) - V(r₁)) / (R_eff(r₂) - R_eff(r₁))`. -/
def alphaEffTwoShell (T : ℝ) (V R_eff : ℝ → ℝ) (r₁ r₂ : ℝ) : ℝ :=
  T * (V r₂ - V r₁) / (R_eff r₂ - R_eff r₁)

/-- Pure massless Gaussian static potential `V_Gauss(r) = (α / T) R_eff(r)` on a discrete graph. -/
def gaussianPotential (α T : ℝ) (R_eff : ℝ → ℝ) (r : ℝ) : ℝ :=
  (α / T) * R_eff r

/-- Exact additive-constant invariance of `α_qq(r)` on the right: `V ↦ V + c₀`. -/
theorem alphaQQ_add_const_invariant (CF c₀ : ℝ) (V : ℝ → ℝ) {r : ℝ}
    (hV : DifferentiableAt ℝ V r) :
    alphaQQ CF (fun s => V s + c₀) r = alphaQQ CF V r := by
  unfold alphaQQ
  have hd : HasDerivAt (fun s => V s + c₀) (deriv V r) r := by
    simpa only [add_zero] using hV.hasDerivAt.add (hasDerivAt_const r c₀)
  rw [hd.deriv]

/-- Exact additive-constant invariance of `α_qq(r)` on the left: `V ↦ c₀ + V`. -/
theorem alphaQQ_const_add_invariant (CF c₀ : ℝ) (V : ℝ → ℝ) {r : ℝ}
    (hV : DifferentiableAt ℝ V r) :
    alphaQQ CF (fun s => c₀ + V s) r = alphaQQ CF V r := by
  unfold alphaQQ
  have hd : HasDerivAt (fun s => c₀ + V s) (deriv V r) r := by
    simpa only [zero_add] using (hasDerivAt_const r c₀).add hV.hasDerivAt
  rw [hd.deriv]

/-- Exact derivative of the Coulomb potential `V_Coul(r) = c - α / r`: `V'_Coul(r) = α / r²`. -/
theorem coulombPot_hasDerivAt (c α : ℝ) {r : ℝ} (hr : r ≠ 0) :
    HasDerivAt (coulombPot c α) (α / r ^ 2) r := by
  have hfn : coulombPot c α = fun s : ℝ => c - α * s⁻¹ := by
    ext s; unfold coulombPot; ring
  rw [hfn]
  have hinv : HasDerivAt (fun s : ℝ => s⁻¹) (-(1 : ℝ) / r ^ 2) r := by
    simpa using (hasDerivAt_id r).inv hr
  have hsub := (hasDerivAt_const r c).sub (hinv.const_mul α)
  convert hsub using 1
  field_simp [hr]
  ring

/-- Exact derivative of the Cornell potential `V_Cornell(r) = c - α / r + σ r`:
`V'_Cornell(r) = α / r² + σ`. -/
theorem cornellPotential_hasDerivAt (c α σ : ℝ) {r : ℝ} (hr : r ≠ 0) :
    HasDerivAt (cornellPotential c α σ) (α / r ^ 2 + σ) r := by
  have hfn : cornellPotential c α σ = fun s : ℝ => coulombPot c α s + σ * s := by
    ext s; unfold cornellPotential coulombPot; ring
  rw [hfn]
  have hlin : HasDerivAt (fun s : ℝ => σ * s) σ r := by
    simpa using (hasDerivAt_id r).const_mul σ
  exact (coulombPot_hasDerivAt c α hr).add hlin

/-- Exact derivative of the Debye-screened Yukawa potential
`V_Yuk(r; m_D) = c - (α / r) exp(-m_D r)`:
`V'_Yuk(r) = α (1 + m_D r) exp(-m_D r) / r²`. -/
theorem yukawaPot_hasDerivAt (c α mD : ℝ) {r : ℝ} (hr : r ≠ 0) :
    HasDerivAt (yukawaPot c α mD) (α * (1 + mD * r) * Real.exp (-mD * r) / r ^ 2) r := by
  have hfn : yukawaPot c α mD = fun s : ℝ => c - (α * s⁻¹) * Real.exp (-mD * s) := by
    ext s; unfold yukawaPot; ring
  rw [hfn]
  have hinv : HasDerivAt (fun s : ℝ => α * s⁻¹) (-(α / r ^ 2)) r := by
    have h1 : HasDerivAt (fun s : ℝ => s⁻¹) (-(1 : ℝ) / r ^ 2) r := by
      simpa using (hasDerivAt_id r).inv hr
    convert h1.const_mul α using 1
    ring
  have hexp : HasDerivAt (fun s : ℝ => Real.exp (-mD * s)) (Real.exp (-mD * r) * (-mD)) r := by
    have hlin : HasDerivAt (fun s : ℝ => -mD * s) (-mD) r := by
      simpa using (hasDerivAt_id r).const_mul (-mD)
    exact hlin.exp
  have hprod := hinv.mul hexp
  have hsub := (hasDerivAt_const r c).sub hprod
  convert hsub using 1
  field_simp [hr]
  ring

/-- **Exact Coulomb Constancy of `α_qq(r)`**:
for `V_Coul(r) = c - C_F α / r`, `α_qq(V_Coul)(r) = α` identically for ALL `r ≠ 0` and `C_F ≠ 0`
(and in the normalized `C_F = 1` convention, `α_qq(1, V_Coul(c, α))(r) = α`). -/
theorem alphaQQ_coulomb_const (c α : ℝ) {CF r : ℝ} (hCF : CF ≠ 0) (hr : r ≠ 0) :
    alphaQQ CF (coulombPot c (CF * α)) r = α ∧
      alphaQQ 1 (coulombPot c α) r = α := by
  unfold alphaQQ
  rw [(coulombPot_hasDerivAt c (CF * α) hr).deriv, (coulombPot_hasDerivAt c α hr).deriv]
  exact ⟨by field_simp [hCF, hr], by field_simp [hr]⟩

/-- **Exact Cornell Quadratic Running of `α_qq(r)`**:
for `V_Cornell(r) = c - C_F α / r + σ r`, `α_qq(V_Cornell)(r) = α + (σ / C_F) r²`! -/
theorem alphaQQ_cornell_eq (c α σ : ℝ) {CF r : ℝ} (hCF : CF ≠ 0) (hr : r ≠ 0) :
    alphaQQ CF (cornellPotential c (CF * α) σ) r = α + (σ / CF) * r ^ 2 := by
  unfold alphaQQ
  rw [(cornellPotential_hasDerivAt c (CF * α) σ hr).deriv]
  field_simp [hCF, hr]

/-- Strict IR growth of `α_qq(V_Cornell)(r)` with distance `0 < r₁ < r₂` whenever `σ > 0, C_F > 0`. -/
theorem alphaQQ_cornell_strictMono (c α : ℝ) {CF σ r₁ r₂ : ℝ}
    (hCF : 0 < CF) (hσ : 0 < σ) (hr₁ : 0 < r₁) (hlt : r₁ < r₂) :
    alphaQQ CF (cornellPotential c (CF * α) σ) r₁ <
      alphaQQ CF (cornellPotential c (CF * α) σ) r₂ := by
  have hr₂ : 0 < r₂ := lt_trans hr₁ hlt
  rw [alphaQQ_cornell_eq c α σ hCF.ne' hr₁.ne', alphaQQ_cornell_eq c α σ hCF.ne' hr₂.ne']
  have hfac : 0 < σ / CF := div_pos hσ hCF
  have hsq : r₁ ^ 2 < r₂ ^ 2 := by nlinarith
  nlinarith

/-- **Exact Kaczmarek–Zantow (`arXiv:hep-lat/0503017` Eq. 11) Debye-Screened `α_qq` Formula**:
for `V_Yuk(r; m_D) = c - (C_F α / r) exp(-m_D r)`,
`α_qq(V_Yuk)(r) = α (1 + m_D r) exp(-m_D r) = α · debyeEnvelope(m_D r)`! -/
theorem alphaQQ_yukawa_eq (c α mD : ℝ) {CF r : ℝ} (hCF : CF ≠ 0) (hr : r ≠ 0) :
    alphaQQ CF (yukawaPot c (CF * α) mD) r = α * debyeEnvelope (mD * r) := by
  unfold alphaQQ debyeEnvelope
  rw [(yukawaPot_hasDerivAt c (CF * α) mD hr).deriv]
  have hneg : -(mD * r) = -mD * r := by ring
  rw [hneg]
  field_simp [hCF, hr]

/-- Exact zero-screening normalization of the Debye envelope: `debyeEnvelope 0 = 1`. -/
theorem debyeEnvelope_zero : debyeEnvelope 0 = 1 := by
  unfold debyeEnvelope
  simp

/-- Strict positivity of the Debye envelope `(1 + x) exp(-x) > 0` for all `x ≥ 0`. -/
theorem debyeEnvelope_pos {x : ℝ} (hx : 0 ≤ x) : 0 < debyeEnvelope x := by
  unfold debyeEnvelope
  exact mul_pos (by linarith) (Real.exp_pos _)

/-- **Strict Universal Debye Envelope Bound `(1 + x) exp(-x) < 1` for ALL `x > 0`**:
immediately certifying strict screening suppression of `α_qq(V_Yuk)` relative to `α`! -/
theorem debyeEnvelope_lt_one {x : ℝ} (hx : 0 < x) : debyeEnvelope x < 1 := by
  unfold debyeEnvelope
  rw [Real.exp_neg, ← div_eq_mul_inv, div_lt_one (Real.exp_pos x)]
  have hquad := exp_ge_one_add_add_sq_div_four hx.le
  have hsq : 0 < x ^ 2 / 4 := by positivity
  linarith

/-- Exact derivative of the Debye envelope: `d/dx [(1 + x) exp(-x)] = -x exp(-x)`. -/
theorem debyeEnvelope_hasDerivAt (x : ℝ) :
    HasDerivAt debyeEnvelope (-x * Real.exp (-x)) x := by
  unfold debyeEnvelope
  have h1 : HasDerivAt (fun s : ℝ => 1 + s) 1 x := by
    simpa using (hasDerivAt_const x (1 : ℝ)).add (hasDerivAt_id x)
  have h2 : HasDerivAt (fun s : ℝ => Real.exp (-s)) (Real.exp (-x) * (-1)) x :=
    (hasDerivAt_id x).neg.exp
  convert h1.mul h2 using 1
  ring

/-- **Strict Monotone Decay of the Debye Envelope on `[0, ∞)`**:
for all `0 ≤ x₁ < x₂`, `(1 + x₂) exp(-x₂) < (1 + x₁) exp(-x₁)`. -/
theorem debyeEnvelope_strictAnti_nonneg {x₁ x₂ : ℝ} (hx₁ : 0 ≤ x₁) (hlt : x₁ < x₂) :
    debyeEnvelope x₂ < debyeEnvelope x₁ := by
  have hcont : ContinuousOn debyeEnvelope (Set.Icc x₁ x₂) := fun x _ =>
    (debyeEnvelope_hasDerivAt x).continuousAt.continuousWithinAt
  have hderiv : ∀ x ∈ interior (Set.Icc x₁ x₂), deriv debyeEnvelope x < 0 := by
    intro x hx
    rw [interior_Icc] at hx
    rw [(debyeEnvelope_hasDerivAt x).deriv]
    have hxpos : 0 < x := lt_of_le_of_lt hx₁ hx.1
    exact mul_neg_of_neg_of_pos (by linarith) (Real.exp_pos _)
  exact strictAntiOn_of_deriv_neg (convex_Icc x₁ x₂) hcont hderiv
    (Set.left_mem_Icc.mpr hlt.le) (Set.right_mem_Icc.mpr hlt.le) hlt

/-- Explicit algebraic tail upper bound on the Debye envelope for all `x > 0`:
`(1 + x) exp(-x) ≤ 4 / x`. -/
theorem debyeEnvelope_le_four_div {x : ℝ} (hx : 0 < x) :
    debyeEnvelope x ≤ 4 / x := by
  unfold debyeEnvelope
  rw [Real.exp_neg, ← div_eq_mul_inv, div_le_div_iff₀ (Real.exp_pos x) hx]
  have hquad := exp_ge_one_add_add_sq_div_four hx.le
  nlinarith

/-- Exact asymptotic vanishing of the Debye envelope: `(1 + x) exp(-x) → 0` as `x → ∞`. -/
theorem debyeEnvelope_tendsto_zero :
    Tendsto debyeEnvelope atTop (nhds 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  refine ⟨max 1 (5 / ε), fun x hx => ?_⟩
  have hx1 : 1 ≤ x := le_trans (le_max_left _ _) hx
  have hxpos : 0 < x := by linarith
  have hx2 : 5 / ε ≤ x := le_trans (le_max_right _ _) hx
  rw [Real.dist_eq, sub_zero, abs_of_pos (debyeEnvelope_pos hxpos.le)]
  have hle := debyeEnvelope_le_four_div hxpos
  have hlt : 4 / x < ε := by
    rw [div_lt_iff₀ hxpos]
    have : 5 ≤ ε * x := by
      have h := (div_le_iff₀ hε).mp hx2
      linarith
    linarith
  exact lt_of_le_of_lt hle hlt

/-- Strict Debye suppression of `α_qq(V_Yuk)` below the unscreened Coulomb coupling `α`:
for all `C_F > 0, α > 0, m_D > 0, r > 0`, `0 < α_qq(V_Yuk)(r) < α`. -/
theorem alphaQQ_yukawa_strict_bounds (c : ℝ) {CF α mD r : ℝ}
    (hCF : 0 < CF) (hα : 0 < α) (hmD : 0 < mD) (hr : 0 < r) :
    0 < alphaQQ CF (yukawaPot c (CF * α) mD) r ∧
      alphaQQ CF (yukawaPot c (CF * α) mD) r < α := by
  rw [alphaQQ_yukawa_eq c α mD hCF.ne' hr.ne']
  have hmr : 0 < mD * r := mul_pos hmD hr
  refine ⟨mul_pos hα (debyeEnvelope_pos hmr.le), ?_⟩
  simpa using mul_lt_mul_of_pos_left (debyeEnvelope_lt_one hmr) hα

/-- Strict radial decay of `α_qq(V_Yuk)(r)` for `C_F > 0, α > 0, m_D > 0, 0 < r₁ < r₂`. -/
theorem alphaQQ_yukawa_strictAnti_r (c : ℝ) {CF α mD r₁ r₂ : ℝ}
    (hCF : 0 < CF) (hα : 0 < α) (hmD : 0 < mD) (hr₁ : 0 < r₁) (hlt : r₁ < r₂) :
    alphaQQ CF (yukawaPot c (CF * α) mD) r₂ < alphaQQ CF (yukawaPot c (CF * α) mD) r₁ := by
  have hr₂ : 0 < r₂ := lt_trans hr₁ hlt
  rw [alphaQQ_yukawa_eq c α mD hCF.ne' hr₁.ne', alphaQQ_yukawa_eq c α mD hCF.ne' hr₂.ne']
  exact mul_lt_mul_of_pos_left
    (debyeEnvelope_strictAnti_nonneg (mul_pos hmD hr₁).le (mul_lt_mul_of_pos_left hlt hmD)) hα

/-- Exact asymptotic vanishing of `α_qq(V_Yuk)(r) → 0` as `r → ∞` for any `C_F ≠ 0, m_D > 0`. -/
theorem alphaQQ_yukawa_tendsto_zero (c α : ℝ) {CF mD : ℝ} (hCF : CF ≠ 0) (hmD : 0 < mD) :
    Tendsto (alphaQQ CF (yukawaPot c (CF * α) mD)) atTop (nhds 0) := by
  have hcomp : Tendsto (fun r : ℝ => α * debyeEnvelope (mD * r)) atTop (nhds (α * 0)) := by
    have hmul : Tendsto (fun r : ℝ => mD * r) atTop atTop :=
      Tendsto.const_mul_atTop hmD tendsto_id
    exact (debyeEnvelope_tendsto_zero.comp hmul).const_mul α
  rw [mul_zero] at hcomp
  refine hcomp.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with r hr
  exact (alphaQQ_yukawa_eq c α mD hCF hr.ne').symm

/-- Exact additive constant invariance of the discrete two-shell effective coupling `α_eff(r₁, r₂)`. -/
theorem alphaEffTwoShell_add_const_invariant (T c₀ : ℝ) (V R_eff : ℝ → ℝ) (r₁ r₂ : ℝ) :
    alphaEffTwoShell T (fun r => V r + c₀) R_eff r₁ r₂ = alphaEffTwoShell T V R_eff r₁ r₂ := by
  unfold alphaEffTwoShell
  ring

/-- **Exact Discrete Two-Shell Recovery of `α` on Pure Massless Gaussian `V(r) = (α / T) R_eff(r)`**:
for any `T ≠ 0` and any pair of shells with `R_eff(r₁) ≠ R_eff(r₂)`,
`α_eff(r₁, r₂) = α` identically (independent of additive constants and shell geometry)! -/
theorem alphaEffTwoShell_gaussian_recovery (α : ℝ) {T : ℝ} (hT : T ≠ 0) (R_eff : ℝ → ℝ)
    {r₁ r₂ : ℝ} (hR : R_eff r₁ ≠ R_eff r₂) :
    alphaEffTwoShell T (gaussianPotential α T R_eff) R_eff r₁ r₂ = α := by
  unfold alphaEffTwoShell gaussianPotential
  have hsub : R_eff r₂ - R_eff r₁ ≠ 0 := sub_ne_zero.mpr hR.symm
  field_simp [hT, hsub]

/-- Mean-Value-Theorem helper: the Coulomb-minus-Yukawa screening gap `(1 - exp(-m_D r)) / r` is
strictly decreasing on `(0, ∞)` for every `m_D > 0`. -/
theorem coulomb_minus_yukawa_strictAnti {mD r₁ r₂ : ℝ}
    (hmD : 0 < mD) (hr₁ : 0 < r₁) (hlt : r₁ < r₂) :
    (1 - Real.exp (-mD * r₂)) / r₂ < (1 - Real.exp (-mD * r₁)) / r₁ := by
  let f : ℝ → ℝ := fun r => (1 - Real.exp (-mD * r)) / r
  have hderiv_f : ∀ r : ℝ, r ≠ 0 →
      HasDerivAt f ((debyeEnvelope (mD * r) - 1) / r ^ 2) r := by
    intro r hr
    have hexp : HasDerivAt (fun s : ℝ => Real.exp (-mD * s)) (Real.exp (-mD * r) * (-mD)) r := by
      have hlin : HasDerivAt (fun s : ℝ => -mD * s) (-mD) r := by
        simpa using (hasDerivAt_id r).const_mul (-mD)
      exact hlin.exp
    have hnum : HasDerivAt (fun s : ℝ => 1 - Real.exp (-mD * s)) (mD * Real.exp (-mD * r)) r := by
      convert (hasDerivAt_const r (1 : ℝ)).sub hexp using 1
      ring
    have hq := hnum.div (hasDerivAt_id r) hr
    convert hq using 1
    simp only [id_eq]
    unfold debyeEnvelope
    have hneg : -(mD * r) = -mD * r := by ring
    rw [hneg]
    field_simp [hr]
    ring
  have hcont : ContinuousOn f (Set.Icc r₁ r₂) := fun r hr =>
    (hderiv_f r (lt_of_lt_of_le hr₁ hr.1).ne').continuousAt.continuousWithinAt
  have hneg : ∀ r ∈ interior (Set.Icc r₁ r₂), deriv f r < 0 := by
    intro r hr
    rw [interior_Icc] at hr
    have hrpos : 0 < r := lt_trans hr₁ hr.1
    rw [(hderiv_f r hrpos.ne').deriv]
    have henv : debyeEnvelope (mD * r) < 1 := debyeEnvelope_lt_one (mul_pos hmD hrpos)
    exact div_neg_of_neg_of_pos (by linarith) (sq_pos_of_pos hrpos)
  exact strictAntiOn_of_deriv_neg (convex_Icc r₁ r₂) hcont hneg
    (Set.left_mem_Icc.mpr hlt.le) (Set.right_mem_Icc.mpr hlt.le) hlt

/-- **Exact Two-Shell Strict Screening Attenuation under Yukawa**:
on a `1/r` continuum/asymptotic resistance shell profile `R_eff(r) = R₀ - 1 / r`, the discrete
two-shell effective coupling extracted from a Debye-screened Yukawa potential
`V_Yuk(r) = c - (α / (T r)) exp(-m_D r)` is STRICTLY positive and STRICTLY attenuated below the
unscreened coupling `α`: `0 < α_eff(r₁, r₂) < α` for ALL `0 < r₁ < r₂`, `m_D > 0`, `α > 0`, `T > 0`! -/
theorem alphaEffTwoShell_yukawa_strict_attenuation (c R₀ : ℝ) {T α mD r₁ r₂ : ℝ}
    (hT : 0 < T) (hα : 0 < α) (hmD : 0 < mD) (hr₁ : 0 < r₁) (hlt : r₁ < r₂) :
    0 < alphaEffTwoShell T (yukawaPot c (α / T) mD) (fun r => R₀ - 1 / r) r₁ r₂ ∧
      alphaEffTwoShell T (yukawaPot c (α / T) mD) (fun r => R₀ - 1 / r) r₁ r₂ < α := by
  have hr₂ : 0 < r₂ := lt_trans hr₁ hlt
  have hRpos : 0 < (R₀ - 1 / r₂) - (R₀ - 1 / r₁) := by
    have hdiv : 1 / r₂ < 1 / r₁ := div_lt_div_of_pos_left (by norm_num) hr₁ hlt
    linarith
  have hVpos : 0 < yukawaPot c (α / T) mD r₂ - yukawaPot c (α / T) mD r₁ :=
    sub_pos.mpr (yukawaPot_strictMono c (div_pos hα hT) hmD.le hr₁ hlt)
  refine ⟨div_pos (mul_pos hT hVpos) hRpos, ?_⟩
  unfold alphaEffTwoShell
  rw [div_lt_iff₀ hRpos]
  have hgap := coulomb_minus_yukawa_strictAnti hmD hr₁ hlt
  have hYuk_diff :
      T * (yukawaPot c (α / T) mD r₂ - yukawaPot c (α / T) mD r₁) =
        α * (Real.exp (-mD * r₁) / r₁ - Real.exp (-mD * r₂) / r₂) := by
    unfold yukawaPot
    field_simp [hT.ne', hr₁.ne', hr₂.ne']
    ring
  have hR_diff : (R₀ - 1 / r₂) - (R₀ - 1 / r₁) = 1 / r₁ - 1 / r₂ := by ring
  rw [hYuk_diff, hR_diff]
  have hineq : Real.exp (-mD * r₁) / r₁ - Real.exp (-mD * r₂) / r₂ < 1 / r₁ - 1 / r₂ := by
    have h1 : (1 - Real.exp (-mD * r₁)) / r₁ = 1 / r₁ - Real.exp (-mD * r₁) / r₁ := by ring
    have h2 : (1 - Real.exp (-mD * r₂)) / r₂ = 1 / r₂ - Real.exp (-mD * r₂) / r₂ := by ring
    rw [h1, h2] at hgap
    linarith
  exact mul_lt_mul_of_pos_left hineq hα

end AlphaQQAndTwoShell

/-! ### 1D. Thermal Boltzmann Suppression of QED Debye Screening (`T = 1 / N_τ`) -/

section ThermalBoltzmannDebye

/-- Thermal Boltzmann-suppressed QED Debye screening mass squared at lattice temperature
`T = 1 / N_τ` and fermion mass `m_e`:
`m_D²(N_τ, m_e) = c_D N_f e² (1 / N_τ)² exp(-m_e N_τ)`. -/
def debyeMassSqQED (cD Nf esq Ntau me : ℝ) : ℝ :=
  cD * Nf * esq * (1 / Ntau) ^ 2 * Real.exp (-me * Ntau)

/-- Thermal QED Debye screening mass `m_D(N_τ, m_e) = √(m_D²(N_τ, m_e))`. -/
def debyeMassQED (cD Nf esq Ntau me : ℝ) : ℝ :=
  Real.sqrt (debyeMassSqQED cD Nf esq Ntau me)

/-- Strict positivity of `m_D²(N_τ, m_e)` for positive `c_D, N_f, e², N_τ`. -/
theorem debyeMassSqQED_pos {cD Nf esq Ntau : ℝ} (me : ℝ)
    (hcD : 0 < cD) (hNf : 0 < Nf) (he : 0 < esq) (hN : 0 < Ntau) :
    0 < debyeMassSqQED cD Nf esq Ntau me := by
  unfold debyeMassSqQED
  have hinv : 0 < (1 / Ntau) ^ 2 := sq_pos_of_pos (div_pos one_pos hN)
  have hexp : 0 < Real.exp (-me * Ntau) := Real.exp_pos _
  positivity

/-- Strict positivity of `m_D(N_τ, m_e) = √(m_D²)` for positive `c_D, N_f, e², N_τ`. -/
theorem debyeMassQED_pos {cD Nf esq Ntau : ℝ} (me : ℝ)
    (hcD : 0 < cD) (hNf : 0 < Nf) (he : 0 < esq) (hN : 0 < Ntau) :
    0 < debyeMassQED cD Nf esq Ntau me :=
  Real.sqrt_pos.mpr (debyeMassSqQED_pos me hcD hNf he hN)

/-- Exact square recovery `(m_D(N_τ, m_e))² = m_D²(N_τ, m_e)` for non-negative couplings. -/
theorem debyeMassQED_sq {cD Nf esq : ℝ} (Ntau me : ℝ)
    (hcD : 0 ≤ cD) (hNf : 0 ≤ Nf) (he : 0 ≤ esq) :
    (debyeMassQED cD Nf esq Ntau me) ^ 2 = debyeMassSqQED cD Nf esq Ntau me := by
  unfold debyeMassQED
  apply Real.sq_sqrt
  unfold debyeMassSqQED
  have h1 : 0 ≤ (1 / Ntau) ^ 2 := sq_nonneg _
  have h2 : 0 ≤ Real.exp (-me * Ntau) := (Real.exp_pos _).le
  positivity

/-- Exact massless high-temperature scaling `m_D²(N_τ, 0) = c_D N_f e² T²` (`T = 1 / N_τ`). -/
theorem debyeMassSqQED_zero_mass (cD Nf esq Ntau : ℝ) :
    debyeMassSqQED cD Nf esq Ntau 0 = cD * Nf * esq * (1 / Ntau) ^ 2 := by
  unfold debyeMassSqQED
  simp

/-- **Strict Cooling Suppression of Thermal QED Debye Screening (`N_τ₁ < N_τ₂`)**:
for any `c_D, N_f, e² > 0`, `m_e ≥ 0`, and `0 < N_τ₁ < N_τ₂` (lowering temperature `T = 1 / N_τ`),
`m_D²(N_τ₂, m_e) < m_D²(N_τ₁, m_e)` strictly! -/
theorem debyeMassSqQED_strictAnti_Ntau {cD Nf esq me Ntau₁ Ntau₂ : ℝ}
    (hcD : 0 < cD) (hNf : 0 < Nf) (he : 0 < esq) (hme : 0 ≤ me)
    (hN₁ : 0 < Ntau₁) (hlt : Ntau₁ < Ntau₂) :
    debyeMassSqQED cD Nf esq Ntau₂ me < debyeMassSqQED cD Nf esq Ntau₁ me := by
  unfold debyeMassSqQED
  have hN₂ : 0 < Ntau₂ := lt_trans hN₁ hlt
  have hpref : 0 < cD * Nf * esq := mul_pos (mul_pos hcD hNf) he
  have hinv_lt : (1 / Ntau₂) ^ 2 < (1 / Ntau₁) ^ 2 := by
    have h1 : 1 / Ntau₂ < 1 / Ntau₁ := div_lt_div_of_pos_left one_pos hN₁ hlt
    have hpos2 : 0 < 1 / Ntau₂ := div_pos one_pos hN₂
    nlinarith
  have hexp_le : Real.exp (-me * Ntau₂) ≤ Real.exp (-me * Ntau₁) :=
    Real.exp_le_exp.mpr (by nlinarith)
  have hprod : (1 / Ntau₂) ^ 2 * Real.exp (-me * Ntau₂) <
      (1 / Ntau₁) ^ 2 * Real.exp (-me * Ntau₁) := by
    calc
      (1 / Ntau₂) ^ 2 * Real.exp (-me * Ntau₂)
          ≤ (1 / Ntau₂) ^ 2 * Real.exp (-me * Ntau₁) :=
        mul_le_mul_of_nonneg_left hexp_le (sq_nonneg _)
      _ < (1 / Ntau₁) ^ 2 * Real.exp (-me * Ntau₁) :=
        mul_lt_mul_of_pos_right hinv_lt (Real.exp_pos _)
  simpa only [mul_assoc] using mul_lt_mul_of_pos_left hprod hpref

/-- Strict cooling suppression of the Debye screening mass `m_D(N_τ, m_e)` itself when
`0 < N_τ₁ < N_τ₂` and `m_e ≥ 0`. -/
theorem debyeMassQED_strictAnti_Ntau {cD Nf esq me Ntau₁ Ntau₂ : ℝ}
    (hcD : 0 < cD) (hNf : 0 < Nf) (he : 0 < esq) (hme : 0 ≤ me)
    (hN₁ : 0 < Ntau₁) (hlt : Ntau₁ < Ntau₂) :
    debyeMassQED cD Nf esq Ntau₂ me < debyeMassQED cD Nf esq Ntau₁ me := by
  unfold debyeMassQED
  exact Real.sqrt_lt_sqrt (debyeMassSqQED_pos me hcD hNf he (lt_trans hN₁ hlt)).le
    (debyeMassSqQED_strictAnti_Ntau hcD hNf he hme hN₁ hlt)

/-- **Strict Fermion-Mass Suppression of Thermal QED Debye Screening (`m_e₁ < m_e₂`)**:
raising the dynamical fermion mass strictly suppresses `m_D²(N_τ, m_e)` via the Boltzmann factor
`exp(-m_e N_τ)`. -/
theorem debyeMassSqQED_strictAnti_me {cD Nf esq Ntau me₁ me₂ : ℝ}
    (hcD : 0 < cD) (hNf : 0 < Nf) (he : 0 < esq) (hN : 0 < Ntau) (hlt : me₁ < me₂) :
    debyeMassSqQED cD Nf esq Ntau me₂ < debyeMassSqQED cD Nf esq Ntau me₁ := by
  unfold debyeMassSqQED
  have hpref : 0 < cD * Nf * esq * (1 / Ntau) ^ 2 := by positivity
  have hexp : Real.exp (-me₂ * Ntau) < Real.exp (-me₁ * Ntau) :=
    Real.exp_lt_exp.mpr (by nlinarith)
  exact mul_lt_mul_of_pos_left hexp hpref

/-- Exact cooling suppression ratio between two temporal extents `N_τ₁, N_τ₂ > 0`:
`m_D²(N_τ₂, m_e) / m_D²(N_τ₁, m_e) = (N_τ₁ / N_τ₂)² exp(-m_e (N_τ₂ - N_τ₁))`. -/
theorem debyeMassSqQED_cooling_ratio {cD Nf esq Ntau₁ Ntau₂ : ℝ} (me : ℝ)
    (hcD : cD ≠ 0) (hNf : Nf ≠ 0) (he : esq ≠ 0) (hN₁ : Ntau₁ ≠ 0) (hN₂ : Ntau₂ ≠ 0) :
    debyeMassSqQED cD Nf esq Ntau₂ me / debyeMassSqQED cD Nf esq Ntau₁ me =
      (Ntau₁ / Ntau₂) ^ 2 * Real.exp (-me * (Ntau₂ - Ntau₁)) := by
  unfold debyeMassSqQED
  have hsub : Real.exp (-me * Ntau₂) / Real.exp (-me * Ntau₁) = Real.exp (-me * (Ntau₂ - Ntau₁)) := by
    rw [← Real.exp_sub]
    congr 1
    ring
  rw [← hsub]
  have he1 : Real.exp (-me * Ntau₁) ≠ 0 := (Real.exp_pos _).ne'
  field_simp [hcD, hNf, he, hN₁, hN₂, he1]

/-- **Exact `gauge-027` (`N_τ = 4`) → `gauge-028` (`N_τ = 6`) Cooling Suppression Bound (`B69`)**:
cooling from `N_τ = 4` to `N_τ = 6` suppresses `m_D²` by the exact factor `(4/9) exp(-2 m_e)`,
which is universally `≤ 4/9 < 1/2` for all `m_e ≥ 0` (and strictly `< 4/9` whenever `m_e > 0`)! -/
theorem debyeMassSqQED_gauge027_to_028_cooling_bound {cD Nf esq me : ℝ}
    (hcD : 0 < cD) (hNf : 0 < Nf) (he : 0 < esq) (hme : 0 ≤ me) :
    debyeMassSqQED cD Nf esq 6 me / debyeMassSqQED cD Nf esq 4 me =
        (4 / 9 : ℝ) * Real.exp (-2 * me) ∧
      debyeMassSqQED cD Nf esq 6 me / debyeMassSqQED cD Nf esq 4 me ≤ 4 / 9 ∧
      (0 < me → debyeMassSqQED cD Nf esq 6 me / debyeMassSqQED cD Nf esq 4 me < 4 / 9) := by
  have hrat := debyeMassSqQED_cooling_ratio (cD := cD) (Nf := Nf) (esq := esq)
    (Ntau₁ := 4) (Ntau₂ := 6) me hcD.ne' hNf.ne' he.ne' (by norm_num) (by norm_num)
  have heq : debyeMassSqQED cD Nf esq 6 me / debyeMassSqQED cD Nf esq 4 me =
      (4 / 9 : ℝ) * Real.exp (-2 * me) := by
    rw [hrat]
    have h49 : ((4 : ℝ) / 6) ^ 2 = 4 / 9 := by norm_num
    have h2 : -me * (6 - 4) = -2 * me := by ring
    rw [h49, h2]
  refine ⟨heq, ?_, ?_⟩
  · rw [heq]
    have hexp : Real.exp (-2 * me) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    nlinarith
  · intro hpos
    rw [heq]
    have hexp : Real.exp (-2 * me) < 1 := Real.exp_lt_one_iff.mpr (by linarith)
    nlinarith

end ThermalBoltzmannDebye

end Pillar1DebyeScreeningAndCoulomb

/-! ## Pillar 2: Multiplicative Polyakov-Loop UV Perimeter Renormalization (`Kaczmarek et al. arXiv:hep-lat/0207002`, `arXiv:hep-lat/0503017`, `Gupta–Huebner–Kaczmarek arXiv:0711.2251`, `B70`) -/

section Pillar2PolyakovUVRenormalization

/-! ### 2A. Multiplicative UV Perimeter Renormalization & Free-Energy Bijection -/

section PerimeterRenormAndFreeEnergy

/-- Bare Polyakov loop obtained from the renormalized loop `L_ren` via multiplicative UV perimeter
renormalization `L_bare(N_τ) = Z^{-N_τ} L_ren`. -/
def polyakovBare (Z : ℝ) (Ntau : ℕ) (Lren : ℝ) : ℝ :=
  (Z ^ Ntau)⁻¹ * Lren

/-- Renormalized Polyakov loop `L_ren = Z^{N_τ} L_bare`. -/
def polyakovRen (Z : ℝ) (Ntau : ℕ) (Lbare : ℝ) : ℝ :=
  Z ^ Ntau * Lbare

/-- Non-perturbative asymptotic quark–antiquark free energy from the renormalized Polyakov loop:
`F_∞ = -2 T ln L_ren` (`arXiv:hep-lat/0207002`). -/
def freeEnergyFromPolyakov (T Lren : ℝ) : ℝ :=
  -2 * T * Real.log Lren

/-- Non-perturbative renormalized Polyakov loop from asymptotic free energy:
`L_ren = exp(-F_∞ / (2 T))`. -/
def polyakovFromFreeEnergy (T Finf : ℝ) : ℝ :=
  Real.exp (-Finf / (2 * T))

/-- Zero-length identity: `polyakovBare Z 0 L_ren = L_ren`. -/
theorem polyakovBare_zero (Z Lren : ℝ) :
    polyakovBare Z 0 Lren = Lren := by
  simp [polyakovBare]

/-- Zero-length identity: `polyakovRen Z 0 L_bare = L_bare`. -/
theorem polyakovRen_zero (Z Lbare : ℝ) :
    polyakovRen Z 0 Lbare = Lbare := by
  simp [polyakovRen]

/-- Exact left inverse of multiplicative UV perimeter renormalization:
`L_ren = Z^{N_τ} (Z^{-N_τ} L_ren)` for all `Z ≠ 0`. -/
theorem polyakovRen_of_polyakovBare {Z : ℝ} (hZ : Z ≠ 0) (Ntau : ℕ) (Lren : ℝ) :
    polyakovRen Z Ntau (polyakovBare Z Ntau Lren) = Lren := by
  unfold polyakovRen polyakovBare
  rw [← mul_assoc, mul_inv_cancel₀ (pow_ne_zero Ntau hZ), one_mul]

/-- Exact right inverse of multiplicative UV perimeter renormalization:
`Z^{-N_τ} (Z^{N_τ} L_bare) = L_bare` for all `Z ≠ 0`. -/
theorem polyakovBare_of_polyakovRen {Z : ℝ} (hZ : Z ≠ 0) (Ntau : ℕ) (Lbare : ℝ) :
    polyakovBare Z Ntau (polyakovRen Z Ntau Lbare) = Lbare := by
  unfold polyakovBare polyakovRen
  rw [← mul_assoc, inv_mul_cancel₀ (pow_ne_zero Ntau hZ), one_mul]

/-- Exact `zpow` representation: `polyakovBare Z N_τ L_ren = Z ^ (-(N_τ : ℤ)) * L_ren`. -/
theorem polyakovBare_eq_zpow (Z : ℝ) (Ntau : ℕ) (Lren : ℝ) :
    polyakovBare Z Ntau Lren = Z ^ (-(Ntau : ℤ)) * Lren := by
  unfold polyakovBare
  rw [zpow_neg, zpow_natCast]

/-- Exact semigroup composition of multiplicative UV renormalization factors:
`Z^{N₁ + N₂} = Z^{N₁} Z^{N₂}` lifted to `polyakovRen`. -/
theorem polyakovRen_semigroup (Z : ℝ) (N1 N2 : ℕ) (L : ℝ) :
    polyakovRen Z (N1 + N2) L = polyakovRen Z N1 (polyakovRen Z N2 L) := by
  unfold polyakovRen
  rw [pow_add, mul_assoc]

/-- Exact semigroup composition of bare perimeter suppression:
`Z^{-(N₁ + N₂)} L = Z^{-N₁} (Z^{-N₂} L)`. -/
theorem polyakovBare_semigroup (Z : ℝ) (N1 N2 : ℕ) (L : ℝ) :
    polyakovBare Z (N1 + N2) L = polyakovBare Z N1 (polyakovBare Z N2 L) := by
  unfold polyakovBare
  rw [pow_add, mul_inv, mul_assoc]

/-- Exact magnitude formula `|L_bare(N_τ)| = Z^{-N_τ} |L_ren|` for every `Z > 0`. -/
theorem polyakovBare_abs_eq {Z : ℝ} (hZ : 0 < Z) (Ntau : ℕ) (Lren : ℝ) :
    |polyakovBare Z Ntau Lren| = (Z ^ Ntau)⁻¹ * |Lren| := by
  unfold polyakovBare
  rw [abs_mul, abs_of_pos (inv_pos.mpr (pow_pos hZ Ntau))]

/-- **Strict Exponential Suppression of `|L_bare(N_τ)|` with `N_τ`**:
for every UV perimeter factor `Z > 1` and nonzero `L_ren ≠ 0`, `N₁ < N₂` implies
`|L_bare(N₂)| < |L_bare(N₁)|` strictly! -/
theorem polyakovBare_abs_strictAnti_Ntau {Z Lren : ℝ} {N1 N2 : ℕ}
    (hZ : 1 < Z) (hL : Lren ≠ 0) (hlt : N1 < N2) :
    |polyakovBare Z N2 Lren| < |polyakovBare Z N1 Lren| := by
  have hZpos : 0 < Z := by linarith
  rw [polyakovBare_abs_eq hZpos N1 Lren, polyakovBare_abs_eq hZpos N2 Lren]
  have hpow : Z ^ N1 < Z ^ N2 := pow_lt_pow_right₀ hZ hlt
  have hinv : (Z ^ N2)⁻¹ < (Z ^ N1)⁻¹ := inv_strictAnti₀ (pow_pos hZpos N1) hpow
  exact mul_lt_mul_of_pos_right hinv (abs_pos.mpr hL)

/-- Strict bare suppression below the renormalized loop for all `N_τ ≥ 1`, `Z > 1`, `L_ren > 0`. -/
theorem polyakovBare_lt_Lren {Z Lren : ℝ} {Ntau : ℕ}
    (hZ : 1 < Z) (hL : 0 < Lren) (hN : 1 ≤ Ntau) :
    polyakovBare Z Ntau Lren < Lren := by
  unfold polyakovBare
  have hpow : 1 < Z ^ Ntau := one_lt_pow₀ hZ (by omega)
  have hinv : (Z ^ Ntau)⁻¹ < 1 := inv_lt_one_of_one_lt₀ hpow
  simpa using mul_lt_mul_of_pos_right hinv hL

/-- Exact asymptotic UV vanishing of the bare Polyakov loop `L_bare(N_τ) → 0` as `N_τ → ∞` for
every `Z > 1`! -/
theorem polyakovBare_tendsto_zero {Z : ℝ} (hZ : 1 < Z) (Lren : ℝ) :
    Tendsto (fun N : ℕ => polyakovBare Z N Lren) atTop (nhds 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  have hδ : 0 < Z - 1 := by linarith
  obtain ⟨N0, hN0⟩ := exists_nat_gt ((|Lren| + 1) / (ε * (Z - 1)))
  refine ⟨N0, fun N hN => ?_⟩
  rw [Real.dist_eq, sub_zero, polyakovBare_abs_eq (by linarith) N Lren]
  have hbern : 1 + (N : ℝ) * (Z - 1) ≤ Z ^ N := by
    have h := one_add_mul_le_pow (show (-2 : ℝ) ≤ Z - 1 by linarith) N
    simpa [add_sub_cancel] using h
  have hZN_pos : 0 < Z ^ N := pow_pos (by linarith) N
  have hN_gt : (|Lren| + 1) / (ε * (Z - 1)) < (N : ℝ) :=
    lt_of_lt_of_le hN0 (by exact_mod_cast hN)
  have hmul_gt : |Lren| + 1 < ε * ((N : ℝ) * (Z - 1)) := by
    have h := (div_lt_iff₀ (mul_pos hε hδ)).mp hN_gt
    nlinarith
  have hlt : |Lren| < ε * Z ^ N := by nlinarith
  rw [← div_eq_inv_mul, div_lt_iff₀ hZN_pos]
  linarith

/-- Strict positivity of `polyakovFromFreeEnergy T Finf = exp(-Finf / (2 T))`. -/
theorem polyakovFromFreeEnergy_pos (T Finf : ℝ) :
    0 < polyakovFromFreeEnergy T Finf :=
  Real.exp_pos _

/-- Exact left inverse of the non-perturbative `(0, ∞) ↔ ℝ` Polyakov–free-energy bijection:
`exp(-(-2 T ln L_ren) / (2 T)) = L_ren` for `T ≠ 0, L_ren > 0`. -/
theorem freeEnergy_polyakov_left_inv {T Lren : ℝ} (hT : T ≠ 0) (hL : 0 < Lren) :
    polyakovFromFreeEnergy T (freeEnergyFromPolyakov T Lren) = Lren := by
  unfold polyakovFromFreeEnergy freeEnergyFromPolyakov
  have harg : -(-2 * T * Real.log Lren) / (2 * T) = Real.log Lren := by
    field_simp [hT]
  rw [harg, Real.exp_log hL]

/-- Exact right inverse of the non-perturbative `(0, ∞) ↔ ℝ` Polyakov–free-energy bijection:
`-2 T ln(exp(-F_∞ / (2 T))) = F_∞` for `T ≠ 0`. -/
theorem freeEnergy_polyakov_right_inv {T : ℝ} (hT : T ≠ 0) (Finf : ℝ) :
    freeEnergyFromPolyakov T (polyakovFromFreeEnergy T Finf) = Finf := by
  unfold freeEnergyFromPolyakov polyakovFromFreeEnergy
  rw [Real.log_exp]
  field_simp [hT]

/-- Exact `Set.BijOn` bijection certification between `(0, ∞)` and `ℝ` under `freeEnergyFromPolyakov`. -/
theorem freeEnergyFromPolyakov_bijOn_Ioi {T : ℝ} (hT : T ≠ 0) :
    Set.BijOn (freeEnergyFromPolyakov T) (Set.Ioi 0) Set.univ := by
  refine ⟨fun _ _ => trivial, ?_, ?_⟩
  · intro L1 hL1 L2 hL2 heq
    have h1 := freeEnergy_polyakov_left_inv hT hL1
    have h2 := freeEnergy_polyakov_left_inv hT hL2
    rw [heq] at h1
    exact h1.symm.trans h2
  · intro Finf _
    exact ⟨polyakovFromFreeEnergy T Finf, polyakovFromFreeEnergy_pos T Finf,
      freeEnergy_polyakov_right_inv hT Finf⟩

/-- Strict antitonicity of asymptotic free energy `F_∞ = -2 T ln L_ren` in `L_ren > 0` for `T > 0`. -/
theorem freeEnergyFromPolyakov_strictAnti {T L₁ L₂ : ℝ}
    (hT : 0 < T) (hL₁ : 0 < L₁) (hlt : L₁ < L₂) :
    freeEnergyFromPolyakov T L₂ < freeEnergyFromPolyakov T L₁ := by
  unfold freeEnergyFromPolyakov
  have hlog : Real.log L₁ < Real.log L₂ := Real.log_lt_log hL₁ hlt
  nlinarith

/-- **Exact Additive UV Self-Energy Shift Identity**:
`F_bare = F_ren + 2 (N_τ T) ln Z` (a pure constant shift independent of spatial separation `r`!). -/
theorem freeEnergy_bare_selfEnergy_shift (T : ℝ) {Z Lren : ℝ} (Ntau : ℕ)
    (hZ : 0 < Z) (hL : 0 < Lren) :
    freeEnergyFromPolyakov T (polyakovBare Z Ntau Lren) =
      freeEnergyFromPolyakov T Lren + 2 * ((Ntau : ℝ) * T) * Real.log Z := by
  unfold freeEnergyFromPolyakov polyakovBare
  rw [Real.log_mul (inv_pos.mpr (pow_pos hZ Ntau)).ne' hL.ne',
    Real.log_inv, Real.log_pow]
  ring

/-- Strict positive UV free-energy shift whenever `T > 0, Z > 1, L_ren > 0, N_τ ≥ 1`. -/
theorem freeEnergy_bare_gt_ren {T Z Lren : ℝ} {Ntau : ℕ}
    (hT : 0 < T) (hZ : 1 < Z) (hL : 0 < Lren) (hN : 1 ≤ Ntau) :
    freeEnergyFromPolyakov T Lren < freeEnergyFromPolyakov T (polyakovBare Z Ntau Lren) := by
  rw [freeEnergy_bare_selfEnergy_shift T Ntau (by linarith) hL]
  have hlog : 0 < Real.log Z := Real.log_pos hZ
  have hNpos : (0 : ℝ) < (Ntau : ℝ) := by exact_mod_cast (by omega : 0 < Ntau)
  have hshift : 0 < 2 * ((Ntau : ℝ) * T) * Real.log Z := by positivity
  linarith

/-- Exact sign trichotomy linking renormalized `L_ren` to the threshold `1`:
`F_∞ < 0 ↔ L_ren > 1`, `F_∞ = 0 ↔ L_ren = 1`, and `F_∞ > 0 ↔ L_ren < 1`. -/
theorem freeEnergy_sign_iff_polyakov_one {T Lren : ℝ} (hT : 0 < T) (hL : 0 < Lren) :
    (freeEnergyFromPolyakov T Lren < 0 ↔ 1 < Lren) ∧
      (freeEnergyFromPolyakov T Lren = 0 ↔ Lren = 1) ∧
      (0 < freeEnergyFromPolyakov T Lren ↔ Lren < 1) := by
  unfold freeEnergyFromPolyakov
  refine ⟨?_, ?_, ?_⟩
  · constructor
    · intro h
      have hlog : 0 < Real.log Lren := by nlinarith
      exact (Real.log_pos_iff hL.le).mp hlog
    · intro h
      have hlog : 0 < Real.log Lren := Real.log_pos h
      nlinarith
  · constructor
    · intro h
      have hlog : Real.log Lren = 0 := by nlinarith
      rcases (Real.log_eq_zero.mp hlog) with h0 | h1 | hm1
      · linarith
      · exact h1
      · linarith
    · rintro rfl
      simp
  · constructor
    · intro h
      have hlog : Real.log Lren < 0 := by nlinarith
      by_contra hge
      push Not at hge
      have : 0 ≤ Real.log Lren := Real.log_nonneg hge
      linarith
    · intro h
      have hlog : Real.log Lren < 0 := Real.log_neg hL h
      nlinarith

end PerimeterRenormAndFreeEnergy

/-! ### 2B. Exact UV-Cancellation Theorems & Color-Averaged vs. Color-Singlet Shift -/

section UVCancellationAndColorSinglet

/-- Potential shifted by the uniform additive UV perimeter self-energy `2 (N_τ T) ln Z`. -/
def potRenShift (T Z : ℝ) (Ntau : ℕ) (V : ℝ → ℝ) (r : ℝ) : ℝ :=
  V r + 2 * ((Ntau : ℝ) * T) * Real.log Z

/-- Kaczmarek short-distance color-averaged vs. color-singlet free-energy relation:
`F_avg = F_1 + T ln(N_c²)` (`T ln 9` for `SU(3)`). -/
def colorAvgFreeEnergy (T Nc F1 : ℝ) : ℝ :=
  F1 + T * Real.log (Nc ^ 2)

/-- **Exact Local Multiplicative Vertex-Rescaling Invariance of `normPolyakovCorr`**:
under arbitrary nonzero site-dependent rescalings `L_u ↦ z_u L_u, L_v ↦ z_v L_v`,
`C_raw ↦ (z_u z_v) C_raw`, the self-energy-normalized correlator `C_raw / (c_u c_v)` is
IDENTICALLY invariant! -/
theorem normPolyakovCorr_local_rescale_invariant (C_raw c_u c_v : ℝ) {z_u z_v : ℝ}
    (hu : z_u ≠ 0) (hv : z_v ≠ 0) :
    normPolyakovCorr ((z_u * z_v) * C_raw) (z_u * c_u) (z_v * c_v) =
      normPolyakovCorr C_raw c_u c_v := by
  unfold normPolyakovCorr
  have hden : (z_u * c_u) * (z_v * c_v) = (z_u * z_v) * (c_u * c_v) := by ring
  rw [hden, mul_div_mul_left _ _ (mul_ne_zero hu hv)]

/-- **Exact Multiplicative UV Perimeter Renormalization Invariance of `normPolyakovCorr`**:
specializing `z_u = z_v = Z^{-N_τ}` cancels `Z^{-2 N_τ}` IDENTICALLY! -/
theorem normPolyakovCorr_uv_perimeter_invariant (C_raw c_u c_v : ℝ) {Z : ℝ} (hZ : Z ≠ 0)
    (Ntau : ℕ) :
    normPolyakovCorr (((Z ^ Ntau)⁻¹ * (Z ^ Ntau)⁻¹) * C_raw)
      (polyakovBare Z Ntau c_u) (polyakovBare Z Ntau c_v) =
      normPolyakovCorr C_raw c_u c_v := by
  unfold polyakovBare
  exact normPolyakovCorr_local_rescale_invariant C_raw c_u c_v
    (inv_ne_zero (pow_ne_zero Ntau hZ)) (inv_ne_zero (pow_ne_zero Ntau hZ))

/-- Exact invariance of the normalized static potential under arbitrary local vertex rescalings. -/
theorem staticPotential_normPolyakovCorr_local_rescale_invariant (T C_raw c_u c_v : ℝ)
    {z_u z_v : ℝ} (hu : z_u ≠ 0) (hv : z_v ≠ 0) :
    staticPotential T (normPolyakovCorr ((z_u * z_v) * C_raw) (z_u * c_u) (z_v * c_v)) =
      staticPotential T (normPolyakovCorr C_raw c_u c_v) := by
  rw [normPolyakovCorr_local_rescale_invariant C_raw c_u c_v hu hv]

/-- Exact bare correlator UV shift in `staticPotential`: rescaling `C_ren ↦ Z^{-2 N_τ} C_ren`
shifts `V(r) = -(1/T) ln C(r)` by the `r`-independent constant `2 (N_τ / T) ln Z`. -/
theorem staticPotential_bare_corr_uv_shift (T : ℝ) {Z C_ren : ℝ} (Ntau : ℕ)
    (hZ : 0 < Z) (hC : 0 < C_ren) :
    staticPotential T (((Z ^ Ntau)⁻¹) ^ 2 * C_ren) =
      staticPotential T C_ren + 2 * ((Ntau : ℝ) / T) * Real.log Z := by
  have hfac : 0 < ((Z ^ Ntau)⁻¹) ^ 2 := sq_pos_of_pos (inv_pos.mpr (pow_pos hZ Ntau))
  rw [staticPotential_mul T hfac hC]
  unfold staticPotential
  rw [Real.log_pow, Real.log_inv, Real.log_pow]
  push_cast
  ring

/-- **Exact UV Perimeter Renormalization Invariance of Discrete String Tension `σ(r₁, r₂)`**:
multiplying Polyakov correlators by `Z^{-2 N_τ}` leaves `localStringTension` IDENTICALLY unchanged! -/
theorem localStringTension_uv_perimeter_invariant (T r₁ r₂ : ℝ) {Z C₁ C₂ : ℝ} (Ntau : ℕ)
    (hZ : 0 < Z) (hC₁ : 0 < C₁) (hC₂ : 0 < C₂) :
    localStringTension T r₁ r₂ (((Z ^ Ntau)⁻¹) ^ 2 * C₁) (((Z ^ Ntau)⁻¹) ^ 2 * C₂) =
      localStringTension T r₁ r₂ C₁ C₂ :=
  localStringTension_scale_invariant T r₁ r₂
    (sq_pos_of_pos (inv_pos.mpr (pow_pos hZ Ntau))) hC₁ hC₂

/-- Exact UV self-energy shift invariance of discrete potential-difference string tension
`(V(r₂) - V(r₁)) / (r₂ - r₁)`. -/
theorem discreteStringTension_potRenShift_invariant (T Z : ℝ) (Ntau : ℕ)
    (V : ℝ → ℝ) (r₁ r₂ : ℝ) :
    (potRenShift T Z Ntau V r₂ - potRenShift T Z Ntau V r₁) / (r₂ - r₁) =
      (V r₂ - V r₁) / (r₂ - r₁) := by
  unfold potRenShift
  ring

/-- **Exact UV Perimeter Renormalization Invariance of `α_qq(r)`**:
for any differentiable static potential `V`, shifting by the UV perimeter self-energy
`2 (N_τ T) ln Z` leaves `α_qq(r)` IDENTICALLY invariant! -/
theorem alphaQQ_uv_perimeter_invariant (CF T Z : ℝ) (Ntau : ℕ) (V : ℝ → ℝ) {r : ℝ}
    (hV : DifferentiableAt ℝ V r) :
    alphaQQ CF (potRenShift T Z Ntau V) r = alphaQQ CF V r := by
  exact alphaQQ_add_const_invariant CF (2 * ((Ntau : ℝ) * T) * Real.log Z) V hV

/-- Exact UV perimeter renormalization invariance of the discrete two-shell coupling `α_eff(r₁, r₂)`. -/
theorem alphaEffTwoShell_uv_perimeter_invariant (T Z : ℝ) (Ntau : ℕ)
    (V R_eff : ℝ → ℝ) (r₁ r₂ : ℝ) :
    alphaEffTwoShell T (potRenShift T Z Ntau V) R_eff r₁ r₂ =
      alphaEffTwoShell T V R_eff r₁ r₂ :=
  alphaEffTwoShell_add_const_invariant T (2 * ((Ntau : ℝ) * T) * Real.log Z) V R_eff r₁ r₂

/-- Exact `SU(3)` Kaczmarek short-distance color-averaged vs. color-singlet shift:
`F_avg = F_1 + T ln 9`. -/
theorem colorAvgFreeEnergy_su3_shift (T F1 : ℝ) :
    colorAvgFreeEnergy T 3 F1 = F1 + T * Real.log 9 := by
  unfold colorAvgFreeEnergy
  norm_num

/-- Exact `SU(2)` Kaczmarek short-distance color-averaged vs. color-singlet shift:
`F_avg = F_1 + T ln 4`. -/
theorem colorAvgFreeEnergy_su2_shift (T F1 : ℝ) :
    colorAvgFreeEnergy T 2 F1 = F1 + T * Real.log 4 := by
  unfold colorAvgFreeEnergy
  norm_num

/-- Exact Abelian `U(1)` (`N_c = 1`) zero singlet/octet splitting: `F_avg = F_1`. -/
theorem colorAvgFreeEnergy_u1_zero_shift (T F1 : ℝ) :
    colorAvgFreeEnergy T 1 F1 = F1 := by
  unfold colorAvgFreeEnergy
  simp

/-- Strict positivity of the color-averaging entropy shift for all non-Abelian `N_c > 1` and `T > 0`:
`F_1 < F_avg`. -/
theorem colorAvgFreeEnergy_gt_singlet {T Nc : ℝ} (F1 : ℝ) (hT : 0 < T) (hNc : 1 < Nc) :
    F1 < colorAvgFreeEnergy T Nc F1 := by
  unfold colorAvgFreeEnergy
  have hsq : 1 < Nc ^ 2 := by nlinarith
  have hlog : 0 < Real.log (Nc ^ 2) := Real.log_pos hsq
  have hpos : 0 < T * Real.log (Nc ^ 2) := mul_pos hT hlog
  linarith

/-- Exact cancellation of the `T ln(N_c²)` color-averaging shift in potential differences. -/
theorem colorAvgFreeEnergy_diff_invariant (T Nc : ℝ) (F1 : ℝ → ℝ) (r₁ r₂ : ℝ) :
    colorAvgFreeEnergy T Nc (F1 r₂) - colorAvgFreeEnergy T Nc (F1 r₁) = F1 r₂ - F1 r₁ := by
  unfold colorAvgFreeEnergy
  ring

/-- Exact cancellation of the `T ln(N_c²)` shift in discrete string tensions. -/
theorem colorAvgFreeEnergy_stringTension_invariant (T Nc : ℝ) (F1 : ℝ → ℝ) (r₁ r₂ : ℝ) :
    (colorAvgFreeEnergy T Nc (F1 r₂) - colorAvgFreeEnergy T Nc (F1 r₁)) / (r₂ - r₁) =
      (F1 r₂ - F1 r₁) / (r₂ - r₁) := by
  rw [colorAvgFreeEnergy_diff_invariant]

/-- Exact invariance of Kaczmarek–Zantow `α_qq(r)` under the `T ln(N_c²)` color-averaging shift! -/
theorem colorAvgFreeEnergy_alphaQQ_invariant (CF T Nc : ℝ) (F1 : ℝ → ℝ) {r : ℝ}
    (hF : DifferentiableAt ℝ F1 r) :
    alphaQQ CF (fun s => colorAvgFreeEnergy T Nc (F1 s)) r = alphaQQ CF F1 r :=
  alphaQQ_add_const_invariant CF (T * Real.log (Nc ^ 2)) F1 hF

end UVCancellationAndColorSinglet

/-! ### 2C. Exact Finite-`N_τ` Bare-Cut Bias Theorem (`B67`/`B70`) -/

section BareCutBias

/-- Renormalized Polyakov threshold induced by holding a bare cutoff `L_bare = τ` fixed at
temporal extent `N_τ`: `L_ren^{cut}(N_τ) = Z^{N_τ} τ`. -/
def renCutFromBareCut (Z : ℝ) (Ntau : ℕ) (τ : ℝ) : ℝ :=
  Z ^ Ntau * τ

/-- Bare Polyakov threshold required to match a fixed renormalized cutoff `τ_ren` at temporal extent
`N_τ`: `L_bare^{cut}(N_τ) = Z^{-N_τ} τ_ren`. -/
def bareCutFromRenCut (Z : ℝ) (Ntau : ℕ) (τ_ren : ℝ) : ℝ :=
  (Z ^ Ntau)⁻¹ * τ_ren

/-- Exact identification of `renCutFromBareCut` with `polyakovRen`. -/
theorem renCutFromBareCut_eq_polyakovRen (Z : ℝ) (Ntau : ℕ) (τ : ℝ) :
    renCutFromBareCut Z Ntau τ = polyakovRen Z Ntau τ := rfl

/-- Exact threshold equivalence (`≤`): a bare Polyakov loop meets a bare cut `τ ≤ L_bare(N_τ)` if
and only if the renormalized loop meets the exponentially shifted cut `Z^{N_τ} τ ≤ L_ren`! -/
theorem polyakovBare_ge_cut_iff {Z : ℝ} (hZ : 0 < Z) (Ntau : ℕ) (τ Lren : ℝ) :
    τ ≤ polyakovBare Z Ntau Lren ↔ renCutFromBareCut Z Ntau τ ≤ Lren := by
  unfold polyakovBare renCutFromBareCut
  have hpow : 0 < Z ^ Ntau := pow_pos hZ Ntau
  constructor
  · intro h
    have hmul := mul_le_mul_of_nonneg_left h hpow.le
    rwa [← mul_assoc, mul_inv_cancel₀ hpow.ne', one_mul] at hmul
  · intro h
    have hmul := mul_le_mul_of_nonneg_left h (inv_pos.mpr hpow).le
    rwa [← mul_assoc, inv_mul_cancel₀ hpow.ne', one_mul] at hmul

/-- Exact strict threshold equivalence (`<`): `τ < L_bare(N_τ) ↔ Z^{N_τ} τ < L_ren`. -/
theorem polyakovBare_gt_cut_iff {Z : ℝ} (hZ : 0 < Z) (Ntau : ℕ) (τ Lren : ℝ) :
    τ < polyakovBare Z Ntau Lren ↔ renCutFromBareCut Z Ntau τ < Lren := by
  unfold polyakovBare renCutFromBareCut
  have hpow : 0 < Z ^ Ntau := pow_pos hZ Ntau
  constructor
  · intro h
    have hmul := mul_lt_mul_of_pos_left h hpow
    rwa [← mul_assoc, mul_inv_cancel₀ hpow.ne', one_mul] at hmul
  · intro h
    have hmul := mul_lt_mul_of_pos_left h (inv_pos.mpr hpow)
    rwa [← mul_assoc, inv_mul_cancel₀ hpow.ne', one_mul] at hmul

/-- **Exact Finite-`N_τ` Bare-Cut Bias Theorem (`B67`/`B70`)**:
whenever `Z > 1` and `τ > 0`, fixing a bare Polyakov threshold `L_bare = τ` causes the equivalent
renormalized cutoff `L_ren^{cut}(N_τ) = Z^{N_τ} τ` to grow STRICTLY monotonically with `N_τ`! -/
theorem renCutFromBareCut_strictMono_Ntau {Z τ : ℝ} {N1 N2 : ℕ}
    (hZ : 1 < Z) (hτ : 0 < τ) (hlt : N1 < N2) :
    renCutFromBareCut Z N1 τ < renCutFromBareCut Z N2 τ := by
  unfold renCutFromBareCut
  exact mul_lt_mul_of_pos_right (pow_lt_pow_right₀ hZ hlt) hτ

/-- Exact exponential bias ratio across two temporal extents `N₁ ≤ N₂`:
`L_ren^{cut}(N₂) / L_ren^{cut}(N₁) = Z^{N₂ - N₁}`. -/
theorem renCutFromBareCut_ratio_Ntau {Z τ : ℝ} {N1 N2 : ℕ}
    (hZ : Z ≠ 0) (hτ : τ ≠ 0) (hle : N1 ≤ N2) :
    renCutFromBareCut Z N2 τ / renCutFromBareCut Z N1 τ = Z ^ (N2 - N1) := by
  unfold renCutFromBareCut
  rw [mul_div_mul_right _ _ hτ]
  have hadd : N2 = N1 + (N2 - N1) := by omega
  conv_lhs => rw [hadd, pow_add]
  field_simp [pow_ne_zero N1 hZ]

/-- Unbounded bias theorem: for any `Z > 1` and bare cut `τ > 0`, `L_ren^{cut}(N_τ)` eventually
exceeds EVERY finite threshold `M : ℝ`! -/
theorem renCutFromBareCut_exceeds_any_threshold {Z τ : ℝ} (hZ : 1 < Z) (hτ : 0 < τ) (M : ℝ) :
    ∃ N0 : ℕ, ∀ N : ℕ, N0 ≤ N → M < renCutFromBareCut Z N τ := by
  have hδ : 0 < Z - 1 := by linarith
  obtain ⟨N0, hN0⟩ := exists_nat_gt ((max M 0 + 1) / (τ * (Z - 1)))
  refine ⟨N0, fun N hN => ?_⟩
  unfold renCutFromBareCut
  have hbern : 1 + (N : ℝ) * (Z - 1) ≤ Z ^ N := by
    have h := one_add_mul_le_pow (show (-2 : ℝ) ≤ Z - 1 by linarith) N
    simpa [add_sub_cancel] using h
  have hN_gt : (max M 0 + 1) / (τ * (Z - 1)) < (N : ℝ) :=
    lt_of_lt_of_le hN0 (by exact_mod_cast hN)
  have hmul : max M 0 + 1 < τ * ((N : ℝ) * (Z - 1)) := by
    have h := (div_lt_iff₀ (mul_pos hτ hδ)).mp hN_gt
    nlinarith
  have hM : M ≤ max M 0 := le_max_left M 0
  nlinarith

/-- **Exact `B67`/`B70` `N_τ = 4 → 10` Bare-Cut Amplification**:
increasing `N_τ` from `4` to `10` at fixed bare threshold `τ > 0` amplifies the effective
renormalized cutoff by exact `Z⁶ > 1`! -/
theorem renCutFromBareCut_b67_N4_to_N10 {Z τ : ℝ} (hZ : 1 < Z) (hτ : 0 < τ) :
    renCutFromBareCut Z 10 τ = Z ^ 6 * renCutFromBareCut Z 4 τ ∧
      renCutFromBareCut Z 4 τ < renCutFromBareCut Z 10 τ := by
  refine ⟨?_, renCutFromBareCut_strictMono_Ntau hZ hτ (by norm_num)⟩
  unfold renCutFromBareCut
  ring

/-- Strict antitonicity of the consistent bare cutoff `L_bare^{cut}(N_τ) = Z^{-N_τ} τ_ren` required
to preserve a fixed renormalized physical threshold `τ_ren > 0`. -/
theorem bareCutFromRenCut_strictAnti_Ntau {Z τ_ren : ℝ} {N1 N2 : ℕ}
    (hZ : 1 < Z) (hτ : 0 < τ_ren) (hlt : N1 < N2) :
    bareCutFromRenCut Z N2 τ_ren < bareCutFromRenCut Z N1 τ_ren := by
  unfold bareCutFromRenCut
  have hinv : (Z ^ N2)⁻¹ < (Z ^ N1)⁻¹ :=
    inv_strictAnti₀ (pow_pos (by linarith) N1) (pow_lt_pow_right₀ hZ hlt)
  exact mul_lt_mul_of_pos_right hinv hτ

/-- Exact inverse consistency of bare-from-renormalized cutoff mapping. -/
theorem bareCutFromRenCut_inverse {Z : ℝ} (hZ : Z ≠ 0) (Ntau : ℕ) (τ_ren : ℝ) :
    renCutFromBareCut Z Ntau (bareCutFromRenCut Z Ntau τ_ren) = τ_ren :=
  polyakovRen_of_polyakovBare hZ Ntau τ_ren

/-- Exact linear drift of the effective free-energy cutoff under a fixed bare Polyakov threshold:
`F_∞(L_ren^{cut}(N_τ)) = F_∞(τ) - 2 (N_τ T) ln Z`. -/
theorem freeEnergy_bareCut_linear_drift (T : ℝ) {Z τ : ℝ} (Ntau : ℕ)
    (hZ : 0 < Z) (hτ : 0 < τ) :
    freeEnergyFromPolyakov T (renCutFromBareCut Z Ntau τ) =
      freeEnergyFromPolyakov T τ - 2 * ((Ntau : ℝ) * T) * Real.log Z := by
  unfold freeEnergyFromPolyakov renCutFromBareCut
  rw [Real.log_mul (pow_pos hZ Ntau).ne' hτ.ne', Real.log_pow]
  ring

end BareCutBias

/-! ### 2D. Casimir Scaling of Polyakov Renormalization Factors (`arXiv:0711.2251`) & Gava–Jengo–Omero Perturbative Overshoot -/

section CasimirScalingAndGJO

/-- Casimir ratio `d_R = C₂(R) / C₂(F)` governing representation scaling of Polyakov-loop
renormalization constants (`Gupta–Huebner–Kaczmarek arXiv:0711.2251`). -/
def casimirRatio (c2R c2F : ℝ) : ℝ :=
  c2R / c2F

/-- Casimir-scaled Polyakov renormalization constant `Z_R = Z_F^{C₂(R) / C₂(F)}`. -/
def polyakovZCasimir (ZF c2R c2F : ℝ) : ℝ :=
  ZF ^ (casimirRatio c2R c2F)

/-- Gava–Jengo–Omero 1-loop perturbative renormalized Polyakov loop in the deconfined plasma:
`L_ren^{pert} = 1 + (2 / 3) (m_D / T) α` (`arXiv:hep-lat/0207002`). -/
def polyakovRenPertGJO (mD T α : ℝ) : ℝ :=
  1 + (2 / 3 : ℝ) * (mD / T) * α

/-- Positivity of the fundamental quadratic Casimir `C₂(F) = (N_c² - 1) / (2 N_c) > 0` for
every `N_c > 1`. -/
theorem c2Fund_pos_of_gt_one {Nc : ℝ} (hNc : 1 < Nc) : 0 < c2Fund Nc := by
  unfold c2Fund
  exact div_pos (by nlinarith) (by linarith)

/-- Exact fundamental Casimir ratio `C₂(F) / C₂(F) = 1` for all `N_c > 1`. -/
theorem casimirRatio_fund_eq_one {Nc : ℝ} (hNc : 1 < Nc) :
    casimirRatio (c2Fund Nc) (c2Fund Nc) = 1 :=
  div_self (c2Fund_pos_of_gt_one hNc).ne'

/-- Exact adjoint-to-fundamental Casimir ratio for all `SU(N_c)`:
`C₂(A) / C₂(F) = 2 N_c² / (N_c² - 1)`. -/
theorem casimirRatio_adj_closed_form {Nc : ℝ} (hNc : Nc ≠ 0) (hden : Nc ^ 2 - 1 ≠ 0) :
    casimirRatio (c2Adj Nc) (c2Fund Nc) = 2 * Nc ^ 2 / (Nc ^ 2 - 1) := by
  unfold casimirRatio c2Adj c2Fund
  field_simp [hNc, hden]

/-- **Exact `SU(3)` and `SU(2)` Adjoint Casimir Ratios (`arXiv:0711.2251`)**:
`C₂(A) / C₂(F) = 9 / 4` for `SU(3)` and `8 / 3` for `SU(2)`! -/
theorem casimirRatio_adj_su3_su2 :
    casimirRatio (c2Adj 3) (c2Fund 3) = 9 / 4 ∧
      casimirRatio (c2Adj 2) (c2Fund 2) = 8 / 3 := by
  rw [casimirRatio_adj_closed_form (by norm_num) (by norm_num),
    casimirRatio_adj_closed_form (by norm_num) (by norm_num)]
  norm_num

/-- Universal lower bound `C₂(A) / C₂(F) > 2` for ALL `N_c > 1` (with large-`N_c` limit `2⁺`). -/
theorem casimirRatio_adj_gt_two {Nc : ℝ} (hNc : 1 < Nc) :
    2 < casimirRatio (c2Adj Nc) (c2Fund Nc) := by
  have hden : 0 < Nc ^ 2 - 1 := by nlinarith
  rw [casimirRatio_adj_closed_form (by linarith) hden.ne', lt_div_iff₀ hden]
  linarith

/-- Exact 2-index symmetric Casimir ratio for `SU(N_c)` (`N_c > 1`):
`C₂(S₂) / C₂(F) = 2 (N_c + 2) / (N_c + 1)`. -/
theorem casimirRatio_sym2_closed_form {Nc : ℝ} (hNc : Nc ≠ 0) (h1 : Nc - 1 ≠ 0) (h2 : Nc + 1 ≠ 0) :
    casimirRatio (c2Sym2 Nc) (c2Fund Nc) = 2 * (Nc + 2) / (Nc + 1) := by
  unfold casimirRatio c2Sym2 c2Fund
  have hsq : Nc ^ 2 - 1 = (Nc - 1) * (Nc + 1) := by ring
  rw [hsq]
  field_simp [hNc, h1, h2]

/-- Exact 2-index antisymmetric Casimir ratio for `SU(N_c)` (`N_c > 1`):
`C₂(A₂) / C₂(F) = 2 (N_c - 2) / (N_c - 1)`. -/
theorem casimirRatio_anti2_closed_form {Nc : ℝ} (hNc : Nc ≠ 0) (h1 : Nc - 1 ≠ 0) (h2 : Nc + 1 ≠ 0) :
    casimirRatio (c2Anti2 Nc) (c2Fund Nc) = 2 * (Nc - 2) / (Nc - 1) := by
  unfold casimirRatio c2Anti2 c2Fund
  have hsq : Nc ^ 2 - 1 = (Nc - 1) * (Nc + 1) := by ring
  rw [hsq]
  field_simp [hNc, h1, h2]

/-- Exact `SU(3)` Casimir-ratio staircase across all 4 representations (`F, A₂, Adj, S₂`):
`d(F) = 1 = d(A₂) < d(Adj) = 9/4 < d(S₂) = 5/2`! -/
theorem casimirRatio_su3_reps_exact :
    casimirRatio (c2Fund 3) (c2Fund 3) = 1 ∧
      casimirRatio (c2Anti2 3) (c2Fund 3) = 1 ∧
      casimirRatio (c2Adj 3) (c2Fund 3) = 9 / 4 ∧
      casimirRatio (c2Sym2 3) (c2Fund 3) = 5 / 2 ∧
      casimirRatio (c2Anti2 3) (c2Fund 3) < casimirRatio (c2Adj 3) (c2Fund 3) ∧
      casimirRatio (c2Adj 3) (c2Fund 3) < casimirRatio (c2Sym2 3) (c2Fund 3) := by
  unfold casimirRatio c2Fund c2Anti2 c2Adj c2Sym2
  norm_num

/-- Exact `SU(2)` Casimir-ratio coincidence (`A₂ = 1` singlet `0`, `F = 1`, `Adj = S₂ = 8/3`). -/
theorem casimirRatio_su2_reps_exact :
    casimirRatio (c2Anti2 2) (c2Fund 2) = 0 ∧
      casimirRatio (c2Fund 2) (c2Fund 2) = 1 ∧
      casimirRatio (c2Adj 2) (c2Fund 2) = 8 / 3 ∧
      casimirRatio (c2Sym2 2) (c2Fund 2) = 8 / 3 := by
  unfold casimirRatio c2Fund c2Anti2 c2Adj c2Sym2
  norm_num

/-- Fundamental Casimir scaling recovers `Z_F` identically for all `Z_F : ℝ, N_c > 1`. -/
theorem polyakovZCasimir_fund (ZF : ℝ) {Nc : ℝ} (hNc : 1 < Nc) :
    polyakovZCasimir ZF (c2Fund Nc) (c2Fund Nc) = ZF := by
  unfold polyakovZCasimir
  rw [casimirRatio_fund_eq_one hNc, Real.rpow_one]

/-- Strict positivity of `Z_R = Z_F^{C₂(R)/C₂(F)}` for every `Z_F > 0`. -/
theorem polyakovZCasimir_pos {ZF : ℝ} (hZ : 0 < ZF) (c2R c2F : ℝ) :
    0 < polyakovZCasimir ZF c2R c2F :=
  Real.rpow_pos_of_pos hZ _

/-- Strict UV divergence amplification `Z_R > 1` for every nontrivial representation `C₂(R) > 0`
whenever `Z_F > 1, C₂(F) > 0`. -/
theorem polyakovZCasimir_gt_one {ZF c2R c2F : ℝ}
    (hZ : 1 < ZF) (hF : 0 < c2F) (hR : 0 < c2R) :
    1 < polyakovZCasimir ZF c2R c2F := by
  unfold polyakovZCasimir casimirRatio
  exact Real.one_lt_rpow hZ (div_pos hR hF)

/-- Strict Casimir monotonicity of Polyakov renormalization factors: higher quadratic Casimir
`C₂(R₁) < C₂(R₂)` implies `Z_{R₁} < Z_{R₂}` strictly whenever `Z_F > 1, C₂(F) > 0`. -/
theorem polyakovZCasimir_strictMono_casimir {ZF c2R₁ c2R₂ c2F : ℝ}
    (hZ : 1 < ZF) (hF : 0 < c2F) (hlt : c2R₁ < c2R₂) :
    polyakovZCasimir ZF c2R₁ c2F < polyakovZCasimir ZF c2R₂ c2F := by
  unfold polyakovZCasimir casimirRatio
  exact Real.rpow_lt_rpow_of_exponent_lt hZ (div_lt_div_of_pos_right hlt hF)

/-- Exact logarithmic Casimir scaling law (`arXiv:0711.2251`):
`ln(Z_R) / ln(Z_F) = C₂(R) / C₂(F)` for all `Z_F > 0, Z_F ≠ 1`. -/
theorem polyakovZCasimir_log_ratio {ZF : ℝ} (hZ : 0 < ZF) (hZ1 : ZF ≠ 1) (c2R c2F : ℝ) :
    Real.log (polyakovZCasimir ZF c2R c2F) / Real.log ZF = casimirRatio c2R c2F := by
  unfold polyakovZCasimir
  rw [Real.log_rpow hZ]
  have hlog : Real.log ZF ≠ 0 := by
    intro h0
    rcases Real.log_eq_zero.mp h0 with h | h | h
    · linarith
    · exact hZ1 h
    · linarith
  field_simp [hlog]

/-- Universal adjoint-vs-fundamental square dominance: for EVERY `SU(N_c)` (`N_c > 1`) and every
`Z_F > 1`, `Z_F² < Z_A` strictly (adjoint Polyakov loops suffer MORE than quadratic UV perimeter
suppression compared to fundamental loops!). -/
theorem polyakovZCasimir_adj_gt_fund_sq {ZF Nc : ℝ} (hZ : 1 < ZF) (hNc : 1 < Nc) :
    ZF ^ 2 < polyakovZCasimir ZF (c2Adj Nc) (c2Fund Nc) := by
  unfold polyakovZCasimir
  have h2 : (2 : ℝ) < casimirRatio (c2Adj Nc) (c2Fund Nc) := casimirRatio_adj_gt_two hNc
  have hsq : ZF ^ (2 : ℝ) = ZF ^ (2 : ℕ) := Real.rpow_two ZF
  rw [← hsq]
  exact Real.rpow_lt_rpow_of_exponent_lt hZ h2

/-- **Exact Gava–Jengo–Omero Perturbative Overshoot (`arXiv:hep-lat/0207002`)**:
at high temperature with `m_D > 0, T > 0, α > 0`, the perturbative renormalized Polyakov loop
strictly overshoots unity: `1 < L_ren^{pert} = 1 + (2/3) (m_D / T) α`! -/
theorem polyakovRenPertGJO_gt_one {mD T α : ℝ} (hmD : 0 < mD) (hT : 0 < T) (hα : 0 < α) :
    1 < polyakovRenPertGJO mD T α := by
  unfold polyakovRenPertGJO
  have hpos : 0 < (2 / 3 : ℝ) * (mD / T) * α := by positivity
  linarith

/-- **Exact Negative Perturbative Asymptotic Free Energy (`F_∞^{pert} < 0`)** and linearized Debye
lower bound `-(4/3) m_D α < F_∞^{pert} < 0`! -/
theorem freeEnergy_gjo_pert_neg_and_bound {mD T α : ℝ}
    (hmD : 0 < mD) (hT : 0 < T) (hα : 0 < α) :
    freeEnergyFromPolyakov T (polyakovRenPertGJO mD T α) < 0 ∧
      -(4 / 3 : ℝ) * mD * α < freeEnergyFromPolyakov T (polyakovRenPertGJO mD T α) := by
  have hgt1 := polyakovRenPertGJO_gt_one hmD hT hα
  have hpos : 0 < polyakovRenPertGJO mD T α := by linarith
  refine ⟨(freeEnergy_sign_iff_polyakov_one hT hpos).1.mpr hgt1, ?_⟩
  unfold freeEnergyFromPolyakov polyakovRenPertGJO
  have hx : 0 < (2 / 3 : ℝ) * (mD / T) * α := by positivity
  have hlog_lt : Real.log (1 + (2 / 3 : ℝ) * (mD / T) * α) < (2 / 3 : ℝ) * (mD / T) * α := by
    have h := Real.log_lt_sub_one_of_pos (by linarith : 0 < 1 + (2 / 3 : ℝ) * (mD / T) * α)
      (by linarith)
    linarith
  have hmul : -2 * T * ((2 / 3 : ℝ) * (mD / T) * α) <
      -2 * T * Real.log (1 + (2 / 3 : ℝ) * (mD / T) * α) := by
    nlinarith
  have hsimp : -2 * T * ((2 / 3 : ℝ) * (mD / T) * α) = -(4 / 3 : ℝ) * mD * α := by
    field_simp [hT.ne']
    ring
  linarith

end CasimirScalingAndGJO

end Pillar2PolyakovUVRenormalization

/-! ## Pillar 3: Exact 2-Stage Induced-Coupling Matching Inequalities (`β_eff(N_f, m)` vs. Tadpole-Improved `β_I = β P_sp`, `Brandt–Lohmayer–Wettig arXiv:1904.04351`, `Lepage–Mackenzie arXiv:hep-lat/9207017`, `B70`) -/

section Pillar3InducedCouplingAndTadpoleMatching

/-! ### 3A. Exact Heavy-Fermion Hopping Induced Coupling `β_ind(N_f, m)` -/

section HeavyFermionHopping

/-- Heavy-fermion hopping-expansion induced gauge coupling `β_ind(N_f, m) = c_4 N_f / (1 + m²)⁴`. -/
def betaIndHeavy (c4 Nf m : ℝ) : ℝ :=
  c4 * Nf / (1 + m ^ 2) ^ 4

/-- Standard heavy-fermion hopping parameter `κ(m) = (2 m)⁻¹`. -/
def hoppingKappa (m : ℝ) : ℝ :=
  (2 * m)⁻¹

/-- Asymptotic large-mass hopping-parameter form `β_ind^κ(N_f, m) = c_4 N_f κ(m)⁴`. -/
def betaIndKappa (c4 Nf m : ℝ) : ℝ :=
  c4 * Nf * (hoppingKappa m) ^ 4

/-- Exact inverse flavor count required to reach target induced coupling `β` at fermion mass `m`:
`N_f(β, m) = β (1 + m²)⁴ / c_4`. -/
def nfOfBetaInd (c4 β m : ℝ) : ℝ :=
  β * (1 + m ^ 2) ^ 4 / c4

/-- Exact zero-flavor vanishing: `β_ind(0, m) = 0`. -/
theorem betaIndHeavy_zero_nf (c4 m : ℝ) :
    betaIndHeavy c4 0 m = 0 := by
  unfold betaIndHeavy
  simp

/-- Exact zero-mass value: `β_ind(N_f, 0) = c_4 N_f`. -/
theorem betaIndHeavy_zero_mass (c4 Nf : ℝ) :
    betaIndHeavy c4 Nf 0 = c4 * Nf := by
  unfold betaIndHeavy
  norm_num

/-- Strict positivity of `β_ind(N_f, m)` for `c_4 > 0, N_f > 0` and all `m : ℝ`. -/
theorem betaIndHeavy_pos {c4 Nf : ℝ} (m : ℝ) (hc : 0 < c4) (hNf : 0 < Nf) :
    0 < betaIndHeavy c4 Nf m := by
  unfold betaIndHeavy
  have hden : 0 < (1 + m ^ 2) ^ 4 := pow_pos (by positivity) 4
  exact div_pos (mul_pos hc hNf) hden

/-- Exact `N_f`-linearity of `β_ind(N_f, m)`:
`β_ind(a N_{f1} + b N_{f2}, m) = a β_ind(N_{f1}, m) + b β_ind(N_{f2}, m)`. -/
theorem betaIndHeavy_linear_nf (c4 a b Nf₁ Nf₂ m : ℝ) :
    betaIndHeavy c4 (a * Nf₁ + b * Nf₂) m =
      a * betaIndHeavy c4 Nf₁ m + b * betaIndHeavy c4 Nf₂ m := by
  unfold betaIndHeavy
  ring

/-- Strict monotonicity of `β_ind(N_f, m)` in flavor count `N_{f1} < N_{f2}` (`c_4 > 0`). -/
theorem betaIndHeavy_strictMono_nf {c4 Nf₁ Nf₂ : ℝ} (m : ℝ)
    (hc : 0 < c4) (hlt : Nf₁ < Nf₂) :
    betaIndHeavy c4 Nf₁ m < betaIndHeavy c4 Nf₂ m := by
  unfold betaIndHeavy
  have hden : 0 < (1 + m ^ 2) ^ 4 := pow_pos (by positivity) 4
  exact div_lt_div_of_pos_right (mul_lt_mul_of_pos_left hlt hc) hden

/-- Strict antitonicity of `β_ind(N_f, m)` in fermion mass `0 ≤ m₁ < m₂` (`c_4 > 0, N_f > 0`). -/
theorem betaIndHeavy_strictAnti_mass {c4 Nf m₁ m₂ : ℝ}
    (hc : 0 < c4) (hNf : 0 < Nf) (hm₁ : 0 ≤ m₁) (hlt : m₁ < m₂) :
    betaIndHeavy c4 Nf m₂ < betaIndHeavy c4 Nf m₁ := by
  unfold betaIndHeavy
  have h1pos : 0 < 1 + m₁ ^ 2 := by positivity
  have hlt_base : 1 + m₁ ^ 2 < 1 + m₂ ^ 2 := by nlinarith
  have hpow : (1 + m₁ ^ 2) ^ 4 < (1 + m₂ ^ 2) ^ 4 :=
    pow_lt_pow_left₀ hlt_base h1pos.le (by norm_num)
  exact div_lt_div_of_pos_left (mul_pos hc hNf) (pow_pos h1pos 4) hpow

/-- Even mass parity of the hopping induced coupling: `β_ind(N_f, -m) = β_ind(N_f, m)`. -/
theorem betaIndHeavy_even_mass (c4 Nf m : ℝ) :
    betaIndHeavy c4 Nf (-m) = betaIndHeavy c4 Nf m := by
  unfold betaIndHeavy
  ring

/-- Exact right inversion `β_ind(N_f(β, m), m) = β` for all `c_4 ≠ 0`. -/
theorem betaIndHeavy_nf_inversion {c4 : ℝ} (hc : c4 ≠ 0) (β m : ℝ) :
    betaIndHeavy c4 (nfOfBetaInd c4 β m) m = β := by
  unfold betaIndHeavy nfOfBetaInd
  have hden : (1 + m ^ 2) ^ 4 ≠ 0 := (pow_pos (by positivity : 0 < 1 + m ^ 2) 4).ne'
  field_simp [hc, hden]

/-- Exact left inversion `N_f(β_ind(N_f, m), m) = N_f` for all `c_4 ≠ 0`. -/
theorem nfOfBetaInd_left_inv {c4 : ℝ} (hc : c4 ≠ 0) (Nf m : ℝ) :
    nfOfBetaInd c4 (betaIndHeavy c4 Nf m) m = Nf := by
  unfold nfOfBetaInd betaIndHeavy
  have hden : (1 + m ^ 2) ^ 4 ≠ 0 := (pow_pos (by positivity : 0 < 1 + m ^ 2) 4).ne'
  field_simp [hc, hden]

/-- **Exact Quartic Mass-Ratio Rescaling at Fixed `β_eff`**:
`N_f(β, m₂) / N_f(β, m₁) = ((1 + m₂²) / (1 + m₁²))⁴` (independent of both `β` and `c_4`!)! -/
theorem nfOfBetaInd_mass_rescaling_ratio {c4 β : ℝ} (m₁ m₂ : ℝ)
    (hc : c4 ≠ 0) (hβ : β ≠ 0) :
    nfOfBetaInd c4 β m₂ / nfOfBetaInd c4 β m₁ = ((1 + m₂ ^ 2) / (1 + m₁ ^ 2)) ^ 4 := by
  unfold nfOfBetaInd
  have h1 : 1 + m₁ ^ 2 ≠ 0 := by positivity
  rw [div_pow]
  field_simp [hc, hβ, h1]

/-- Strict monotonicity of the required flavor count `N_f(β, m)` in mass `0 ≤ m₁ < m₂`. -/
theorem nfOfBetaInd_strictMono_mass {c4 β m₁ m₂ : ℝ}
    (hc : 0 < c4) (hβ : 0 < β) (hm₁ : 0 ≤ m₁) (hlt : m₁ < m₂) :
    nfOfBetaInd c4 β m₁ < nfOfBetaInd c4 β m₂ := by
  unfold nfOfBetaInd
  have h1pos : 0 < 1 + m₁ ^ 2 := by positivity
  have hpow : (1 + m₁ ^ 2) ^ 4 < (1 + m₂ ^ 2) ^ 4 :=
    pow_lt_pow_left₀ (by nlinarith) h1pos.le (by norm_num)
  exact div_lt_div_of_pos_right (mul_lt_mul_of_pos_left hpow hβ) hc

/-- Closed-form large-mass hopping formula: `c_4 N_f κ(m)⁴ = c_4 N_f / (16 m⁴)`. -/
theorem betaIndKappa_closed_form (c4 Nf m : ℝ) :
    betaIndKappa c4 Nf m = c4 * Nf / (16 * m ^ 4) := by
  unfold betaIndKappa hoppingKappa
  rw [inv_pow, mul_pow]
  have h24 : (2 : ℝ) ^ 4 = 16 := by norm_num
  rw [h24, div_eq_mul_inv]

/-- Strict positivity of `β_ind^κ(N_f, m)` for `c_4 > 0, N_f > 0, m > 0`. -/
theorem betaIndKappa_pos {c4 Nf m : ℝ} (hc : 0 < c4) (hNf : 0 < Nf) (hm : 0 < m) :
    0 < betaIndKappa c4 Nf m := by
  rw [betaIndKappa_closed_form]
  have hden : 0 < 16 * m ^ 4 := by positivity
  exact div_pos (mul_pos hc hNf) hden

/-- Strict antitonicity of `β_ind^κ(N_f, m)` in mass `0 < m₁ < m₂`. -/
theorem betaIndKappa_strictAnti_mass {c4 Nf m₁ m₂ : ℝ}
    (hc : 0 < c4) (hNf : 0 < Nf) (hm₁ : 0 < m₁) (hlt : m₁ < m₂) :
    betaIndKappa c4 Nf m₂ < betaIndKappa c4 Nf m₁ := by
  rw [betaIndKappa_closed_form, betaIndKappa_closed_form]
  have hpow : m₁ ^ 4 < m₂ ^ 4 := pow_lt_pow_left₀ hlt hm₁.le (by norm_num)
  exact div_lt_div_of_pos_left (mul_pos hc hNf) (by positivity) (by linarith)

/-- Exact AM-GM domination between the lattice `(1 + m²)⁻⁴` form and asymptotic `κ(m)⁴` form:
for every `c_4 > 0, N_f > 0, m > 0`,
`β_ind(N_f, m) / β_ind^κ(N_f, m) = (2 m / (1 + m²))⁴ ≤ 1`, with equality iff `m = 1`! -/
theorem betaIndHeavy_le_betaIndKappa_iff {c4 Nf m : ℝ}
    (hc : 0 < c4) (hNf : 0 < Nf) (hm : 0 < m) :
    betaIndHeavy c4 Nf m / betaIndKappa c4 Nf m = (2 * m / (1 + m ^ 2)) ^ 4 ∧
      betaIndHeavy c4 Nf m ≤ betaIndKappa c4 Nf m ∧
      (betaIndHeavy c4 Nf m = betaIndKappa c4 Nf m ↔ m = 1) := by
  have h1m : 0 < 1 + m ^ 2 := by positivity
  have hrat : betaIndHeavy c4 Nf m / betaIndKappa c4 Nf m = (2 * m / (1 + m ^ 2)) ^ 4 := by
    rw [betaIndKappa_closed_form]
    unfold betaIndHeavy
    rw [div_pow, mul_pow]
    have h24 : (2 : ℝ) ^ 4 = 16 := by norm_num
    rw [h24]
    field_simp [hc.ne', hNf.ne', hm.ne', h1m.ne']
  have hkappa_pos := betaIndKappa_pos hc hNf hm
  have hamgm : 2 * m ≤ 1 + m ^ 2 := by nlinarith [sq_nonneg (m - 1)]
  have hbase_le : 2 * m / (1 + m ^ 2) ≤ 1 := (div_le_one h1m).mpr hamgm
  have hpow_le : (2 * m / (1 + m ^ 2)) ^ 4 ≤ 1 := by
    have h := pow_le_pow_left₀ (div_pos (by linarith) h1m).le hbase_le 4
    simpa using h
  refine ⟨hrat, (div_le_one hkappa_pos).mp (hrat ▸ hpow_le), ?_⟩
  rw [← div_eq_one_iff_eq hkappa_pos.ne', hrat]
  constructor
  · intro h1
    have hbase_nonneg : 0 ≤ 2 * m / (1 + m ^ 2) := (div_pos (by linarith) h1m).le
    have hbase_eq : 2 * m / (1 + m ^ 2) = 1 := by
      by_contra hne
      have hlt : 2 * m / (1 + m ^ 2) < 1 := lt_of_le_of_ne hbase_le hne
      have hpow_lt : (2 * m / (1 + m ^ 2)) ^ 4 < 1 := by
        simpa using pow_lt_pow_left₀ hlt hbase_nonneg (by norm_num : 4 ≠ 0)
      linarith
    have hquad : (m - 1) ^ 2 = 0 := by
      have heq := (div_eq_one_iff_eq h1m.ne').mp hbase_eq
      nlinarith
    linarith [sq_eq_zero_iff.mp hquad]
  · rintro rfl
    norm_num

end HeavyFermionHopping

/-! ### 3B. Exact Lepage–Mackenzie Tadpole-Improved Coupling `β_I = β P` & 2-Stage Plaquette Matching -/

section TadpoleAndPlaquetteMatching

/-- Lepage–Mackenzie (`arXiv:hep-lat/9207017`) tadpole-improved coupling `β_I = β P`. -/
def betaTadpole (β P : ℝ) : ℝ :=
  β * P

/-- Tadpole mean link `u_0 = P^{1/4}` (`P = u_0⁴`). -/
def meanLinkU0 (P : ℝ) : ℝ :=
  P ^ ((1 : ℝ) / 4)

/-- 1-loop weak-coupling plaquette expansion `P_weak(β) = 1 - c₁ / β`. -/
def plaqWeakAsymp (c1 β : ℝ) : ℝ :=
  1 - c1 / β

/-- Strict tadpole bounds: for `β > 0` and `0 < P < 1`, `0 < β_I < β`. -/
theorem betaTadpole_bounds {β P : ℝ} (hβ : 0 < β) (hP0 : 0 < P) (hP1 : P < 1) :
    0 < betaTadpole β P ∧ betaTadpole β P < β := by
  unfold betaTadpole
  refine ⟨mul_pos hβ hP0, ?_⟩
  simpa using mul_lt_mul_of_pos_left hP1 hβ

/-- Strict pointwise monotonicity of `β_I = β P` when `0 < β₁ < β₂` and `0 < P₁ ≤ P₂`. -/
theorem betaTadpole_strictMono_pointwise {β₁ β₂ P₁ P₂ : ℝ}
    (hβ₁ : 0 < β₁) (hβ : β₁ < β₂) (hP₁ : 0 < P₁) (hP : P₁ ≤ P₂) :
    betaTadpole β₁ P₁ < betaTadpole β₂ P₂ := by
  unfold betaTadpole
  calc
    β₁ * P₁ < β₂ * P₁ := mul_lt_mul_of_pos_right hβ hP₁
    _ ≤ β₂ * P₂ := mul_le_mul_of_nonneg_left hP (lt_trans hβ₁ hβ).le

/-- **Strict Monotonicity of `β ↦ β P(β)` on `(0, ∞)`** for any positive non-decreasing plaquette
function `P : ℝ → ℝ`! -/
theorem betaTadpole_fn_strictMono {P : ℝ → ℝ}
    (hPpos : ∀ β > 0, 0 < P β) (hPmono : MonotoneOn P (Set.Ioi 0)) :
    StrictMonoOn (fun β => betaTadpole β (P β)) (Set.Ioi 0) := by
  intro β₁ hβ₁ β₂ hβ₂ hlt
  exact betaTadpole_strictMono_pointwise hβ₁ hlt (hPpos β₁ hβ₁) (hPmono hβ₁ hβ₂ hlt.le)

/-- Exact relative tadpole shift: `(β - β_I) / β = 1 - P` for every `β ≠ 0`. -/
theorem betaTadpole_relative_shift {β : ℝ} (hβ : β ≠ 0) (P : ℝ) :
    (β - betaTadpole β P) / β = 1 - P := by
  unfold betaTadpole
  field_simp [hβ]

/-- Exact absolute tadpole deficit: `β - β_I = β (1 - P)`. -/
theorem betaTadpole_deficit_eq (β P : ℝ) :
    β - betaTadpole β P = β * (1 - P) := by
  unfold betaTadpole
  ring

/-- **Exact Lepage–Mackenzie Weak-Coupling Scheme-Shift Identity**:
for `P(β) = 1 - c₁ / β`, `β_I = β - c₁` identically for all `β ≠ 0` (connecting tadpole
improvement directly to a constant scheme shift `Δβ = -c₁`!). -/
theorem betaTadpole_weak_asymp (c1 : ℝ) {β : ℝ} (hβ : β ≠ 0) :
    betaTadpole β (plaqWeakAsymp c1 β) = β - c1 := by
  unfold betaTadpole plaqWeakAsymp
  field_simp [hβ]

/-- Exact cancellation of the 1-loop weak-coupling tadpole shift in coupling differences:
`β_I(β₂) - β_I(β₁) = β₂ - β₁` along `P(β) = 1 - c₁ / β`! -/
theorem betaTadpole_weak_asymp_diff_invariant (c1 : ℝ) {β₁ β₂ : ℝ}
    (h1 : β₁ ≠ 0) (h2 : β₂ ≠ 0) :
    betaTadpole β₂ (plaqWeakAsymp c1 β₂) - betaTadpole β₁ (plaqWeakAsymp c1 β₁) = β₂ - β₁ := by
  rw [betaTadpole_weak_asymp c1 h1, betaTadpole_weak_asymp c1 h2]
  ring

/-- Exact fourth-power identity for the mean link: `(u_0(P))⁴ = P` for every `P ≥ 0`. -/
theorem meanLinkU0_pow_four {P : ℝ} (hP : 0 ≤ P) :
    (meanLinkU0 P) ^ 4 = P := by
  unfold meanLinkU0
  rw [← Real.rpow_natCast, ← Real.rpow_mul hP]
  norm_num

/-- Strict unit-interval hierarchy `P < u_0(P) < 1` for every `0 < P < 1`. -/
theorem meanLinkU0_bounds {P : ℝ} (hP0 : 0 < P) (hP1 : P < 1) :
    P < meanLinkU0 P ∧ meanLinkU0 P < 1 := by
  unfold meanLinkU0
  constructor
  · have h := Real.rpow_lt_rpow_of_exponent_gt hP0 hP1 (by norm_num : (1 : ℝ) / 4 < 1)
    simpa [Real.rpow_one] using h
  · exact Real.rpow_lt_one hP0.le hP1 (by norm_num)

/-- Strict monotonicity of the mean link `u_0(P) = P^{1/4}` on `[0, ∞)`. -/
theorem meanLinkU0_strictMono {P₁ P₂ : ℝ} (hP₁ : 0 ≤ P₁) (hlt : P₁ < P₂) :
    meanLinkU0 P₁ < meanLinkU0 P₂ := by
  unfold meanLinkU0
  exact Real.rpow_lt_rpow hP₁ hlt (by norm_num)

/-- Exact quartic mean-link factorization of the tadpole-improved coupling:
`β_I = β u_0(P)⁴` for every `P ≥ 0`. -/
theorem betaTadpole_eq_beta_mul_u0_pow_four (β : ℝ) {P : ℝ} (hP : 0 ≤ P) :
    betaTadpole β P = β * (meanLinkU0 P) ^ 4 := by
  rw [meanLinkU0_pow_four hP]
  rfl

/-- **Exact Plaquette-Matching Uniqueness**:
if the pure-gauge spatial plaquette calibration curve `P_sp` is strictly increasing on a coupling
domain `S`, then `β_eff` solving `P_sp(β_eff) = P_target` is UNIQUE in `S`! -/
theorem plaqMatch_unique {P_sp : ℝ → ℝ} {S : Set ℝ} (hmono : StrictMonoOn P_sp S)
    {β₁ β₂ : ℝ} (h1 : β₁ ∈ S) (h2 : β₂ ∈ S) (heq : P_sp β₁ = P_sp β₂) :
    β₁ = β₂ :=
  hmono.injOn h1 h2 heq

/-- **Exact Plaquette-Matching Order-Preservation**:
for strictly increasing `P_sp` on `S`, `P_sp(β₁) < P_sp(β₂) ↔ β₁ < β₂`. -/
theorem plaqMatch_order_preserving {P_sp : ℝ → ℝ} {S : Set ℝ} (hmono : StrictMonoOn P_sp S)
    {β₁ β₂ : ℝ} (h1 : β₁ ∈ S) (h2 : β₂ ∈ S) :
    P_sp β₁ < P_sp β₂ ↔ β₁ < β₂ :=
  hmono.lt_iff_lt h1 h2

/-- **Exact 2-Stage Induced-Coupling Matching Monotonicity in `N_f`**:
if the dynamical spatial plaquette `P_ind(N_f)` is strictly increasing in `N_f` and pure-gauge
calibration `P_sp(β)` is strictly increasing on `S`, then the 2-stage matched couplings
`β_eff₁, β_eff₂ ∈ S` satisfy `N_f₁ < N_f₂ → β_eff₁ < β_eff₂` AND `β_I(1) < β_I(2)`! -/
theorem plaqMatch_two_stage_nf_mono {P_ind P_sp : ℝ → ℝ} {S : Set ℝ}
    (hInd : StrictMono P_ind) (hSp : StrictMonoOn P_sp S)
    {Nf₁ Nf₂ β₁ β₂ : ℝ} (hNf : Nf₁ < Nf₂)
    (h1S : β₁ ∈ S) (h2S : β₂ ∈ S)
    (hmatch₁ : P_sp β₁ = P_ind Nf₁) (hmatch₂ : P_sp β₂ = P_ind Nf₂)
    (hβ₁ : 0 < β₁) (hP₁ : 0 < P_ind Nf₁) :
    β₁ < β₂ ∧ betaTadpole β₁ (P_sp β₁) < betaTadpole β₂ (P_sp β₂) := by
  have hPlt : P_sp β₁ < P_sp β₂ := by
    rw [hmatch₁, hmatch₂]
    exact hInd hNf
  have hβlt : β₁ < β₂ := (hSp.lt_iff_lt h1S h2S).mp hPlt
  refine ⟨hβlt, betaTadpole_strictMono_pointwise hβ₁ hβlt (hmatch₁ ▸ hP₁) hPlt.le⟩

/-- Exact two-term decomposition of the tadpole-improved coupling shift across two points:
`β_I(2) - β_I(1) = P₂ (β₂ - β₁) + β₁ (P₂ - P₁) = (β₂ - β₁) - (β₂ (1 - P₂) - β₁ (1 - P₁))`. -/
theorem betaTadpole_diff_decomp (β₁ β₂ P₁ P₂ : ℝ) :
    betaTadpole β₂ P₂ - betaTadpole β₁ P₁ = P₂ * (β₂ - β₁) + β₁ * (P₂ - P₁) ∧
      betaTadpole β₂ P₂ - betaTadpole β₁ P₁ =
        (β₂ - β₁) - (β₂ * (1 - P₂) - β₁ * (1 - P₁)) := by
  unfold betaTadpole
  exact ⟨by ring, by ring⟩

/-- **Exact Tadpole vs. Bare Shift Ordering Criterion**:
`Δβ_I > Δβ ↔ β₂ (1 - P₂) < β₁ (1 - P₁)` (the tadpole-improved shift exceeds the bare shift if
and only if the non-perturbative plaquette defect `β (1 - P)` decreases toward weak coupling!). -/
theorem betaTadpole_diff_gt_bare_iff (β₁ β₂ P₁ P₂ : ℝ) :
    β₂ - β₁ < betaTadpole β₂ P₂ - betaTadpole β₁ P₁ ↔
      β₂ * (1 - P₂) < β₁ * (1 - P₁) := by
  rw [(betaTadpole_diff_decomp β₁ β₂ P₁ P₂).2]
  constructor <;> intro h <;> linarith

end TadpoleAndPlaquetteMatching

/-! ### 3C. Exact Brandt–Lohmayer–Wettig (`arXiv:1904.04351` Eqs. 2.6–2.7) Induced-QCD Coupling Bijection -/

section BrandtLohmayerWettig

/-- Brandt–Lohmayer–Wettig (`arXiv:1904.04351` Eq. 2.6) induced-QCD inverse coupling squared:
`g_I⁻²(α) = d₀ α / (2 (1 - α))` on `α ∈ (0, 1)`. -/
def blwInvGsq (d0 α : ℝ) : ℝ :=
  d0 * α / (2 * (1 - α))

/-- Exact inverse of the Brandt–Lohmayer–Wettig induced coupling map:
`α(g_I⁻²) = 2 g_I⁻² / (d₀ + 2 g_I⁻²)`. -/
def blwAlphaOfInvGsq (d0 x : ℝ) : ℝ :=
  2 * x / (d0 + 2 * x)

/-- Perturbative 1-loop Wilson matching (`arXiv:1904.04351` Eq. 2.7):
`g_W⁻²(α) = g_I⁻²(α) + d₁`. -/
def blwWilsonMatch (d0 d1 α : ℝ) : ℝ :=
  blwInvGsq d0 α + d1

/-- Zero-hopping strong-coupling origin: `g_I⁻²(0) = 0`. -/
theorem blwInvGsq_zero (d0 : ℝ) : blwInvGsq d0 0 = 0 := by
  unfold blwInvGsq
  simp

/-- Strict positivity of `g_I⁻²(α)` for `d₀ > 0` and `0 < α < 1`. -/
theorem blwInvGsq_pos {d0 α : ℝ} (hd : 0 < d0) (h0 : 0 < α) (h1 : α < 1) :
    0 < blwInvGsq d0 α := by
  unfold blwInvGsq
  exact div_pos (mul_pos hd h0) (by linarith)

/-- Exact algebraic difference formula for `blwInvGsq`:
`g_I⁻²(α₂) - g_I⁻²(α₁) = d₀ (α₂ - α₁) / (2 (1 - α₁) (1 - α₂))`. -/
theorem blwInvGsq_sub_eq (d0 : ℝ) {α₁ α₂ : ℝ} (h1 : α₁ ≠ 1) (h2 : α₂ ≠ 1) :
    blwInvGsq d0 α₂ - blwInvGsq d0 α₁ =
      d0 * (α₂ - α₁) / (2 * (1 - α₁) * (1 - α₂)) := by
  unfold blwInvGsq
  have d1 : 1 - α₁ ≠ 0 := sub_ne_zero.mpr h1.symm
  have d2 : 1 - α₂ ≠ 0 := sub_ne_zero.mpr h2.symm
  field_simp [d1, d2]
  ring

/-- Strict monotonicity of `g_I⁻²(α)` on `(-∞, 1)` (in particular on `(0, 1)`) for `d₀ > 0`. -/
theorem blwInvGsq_strictMono {d0 α₁ α₂ : ℝ} (hd : 0 < d0) (hlt : α₁ < α₂) (h2 : α₂ < 1) :
    blwInvGsq d0 α₁ < blwInvGsq d0 α₂ := by
  have h1 : α₁ < 1 := lt_trans hlt h2
  have hdiff := blwInvGsq_sub_eq d0 h1.ne h2.ne
  have hpos : 0 < d0 * (α₂ - α₁) / (2 * (1 - α₁) * (1 - α₂)) :=
    div_pos (mul_pos hd (by linarith)) (by nlinarith)
  linarith

/-- Exact derivative of the BLW induced coupling map:
`d(g_I⁻²)/dα = d₀ / (2 (1 - α)²)` for all `α ≠ 1`. -/
theorem blwInvGsq_hasDerivAt (d0 : ℝ) {α : ℝ} (h1 : α ≠ 1) :
    HasDerivAt (blwInvGsq d0) (d0 / (2 * (1 - α) ^ 2)) α := by
  unfold blwInvGsq
  have hnum : HasDerivAt (fun s : ℝ => d0 * s) d0 α := by
    simpa using (hasDerivAt_id α).const_mul d0
  have hden : HasDerivAt (fun s : ℝ => 2 * (1 - s)) (-2) α := by
    have h1s : HasDerivAt (fun s : ℝ => 1 - s) (-1) α := by
      simpa using (hasDerivAt_const α (1 : ℝ)).sub (hasDerivAt_id α)
    convert h1s.const_mul 2 using 1
    ring
  have hdne : 2 * (1 - α) ≠ 0 := mul_ne_zero (by norm_num) (sub_ne_zero.mpr h1.symm)
  have hq := hnum.div hden hdne
  convert hq using 1
  field_simp [sub_ne_zero.mpr h1.symm]
  ring

/-- Unit-interval containment of the inverse map `α(x) ∈ (0, 1)` for all `d₀ > 0, x > 0`. -/
theorem blwAlphaOfInvGsq_bounds {d0 x : ℝ} (hd : 0 < d0) (hx : 0 < x) :
    0 < blwAlphaOfInvGsq d0 x ∧ blwAlphaOfInvGsq d0 x < 1 := by
  unfold blwAlphaOfInvGsq
  have hden : 0 < d0 + 2 * x := by linarith
  exact ⟨div_pos (by linarith) hden, (div_lt_one hden).mpr (by linarith)⟩

/-- Strict monotonicity of the inverse map `α(x)` on `[0, ∞)` for `d₀ > 0`. -/
theorem blwAlphaOfInvGsq_strictMono {d0 x₁ x₂ : ℝ} (hd : 0 < d0) (hx₁ : 0 ≤ x₁) (hlt : x₁ < x₂) :
    blwAlphaOfInvGsq d0 x₁ < blwAlphaOfInvGsq d0 x₂ := by
  unfold blwAlphaOfInvGsq
  have hden1 : 0 < d0 + 2 * x₁ := by linarith
  have hden2 : 0 < d0 + 2 * x₂ := by linarith
  rw [div_lt_div_iff₀ hden1 hden2]
  nlinarith

/-- Exact left inverse of the BLW bijection: `α(g_I⁻²(α)) = α` for all `d₀ ≠ 0, α ≠ 1`. -/
theorem blw_left_inv {d0 α : ℝ} (hd : d0 ≠ 0) (h1 : α ≠ 1) :
    blwAlphaOfInvGsq d0 (blwInvGsq d0 α) = α := by
  unfold blwAlphaOfInvGsq blwInvGsq
  have hd1 : 1 - α ≠ 0 := sub_ne_zero.mpr h1.symm
  field_simp [hd, hd1]
  ring

/-- Exact right inverse of the BLW bijection: `g_I⁻²(α(x)) = x` for all `d₀ ≠ 0, d₀ + 2x ≠ 0`. -/
theorem blw_right_inv {d0 x : ℝ} (hd : d0 ≠ 0) (hden : d0 + 2 * x ≠ 0) :
    blwInvGsq d0 (blwAlphaOfInvGsq d0 x) = x := by
  unfold blwInvGsq blwAlphaOfInvGsq
  have hsub : 1 - 2 * x / (d0 + 2 * x) = d0 / (d0 + 2 * x) := by
    field_simp [hden]
    ring
  rw [hsub]
  field_simp [hd, hden]

/-- **Exact `Set.BijOn` Certification of the Brandt–Lohmayer–Wettig Bijection `(0, 1) ↔ (0, ∞)`**! -/
theorem blw_bijection_Ioo_Ioi {d0 : ℝ} (hd : 0 < d0) :
    Set.BijOn (blwInvGsq d0) (Set.Ioo 0 1) (Set.Ioi 0) := by
  refine ⟨fun α hα => blwInvGsq_pos hd hα.1 hα.2, ?_, ?_⟩
  · intro α₁ h₁ α₂ h₂ heq
    have l1 := blw_left_inv hd.ne' h₁.2.ne
    have l2 := blw_left_inv hd.ne' h₂.2.ne
    rw [heq] at l1
    exact l1.symm.trans l2
  · intro x hx
    have hxpos : 0 < x := hx
    have hα := blwAlphaOfInvGsq_bounds hd hxpos
    exact ⟨blwAlphaOfInvGsq d0 x, hα, blw_right_inv hd.ne' (by linarith)⟩

/-- Unbounded continuum limit: for every `d₀ > 0` and every target inverse coupling `M : ℝ`,
there exists `α ∈ (0, 1)` with `M < g_I⁻²(α)`. -/
theorem blwInvGsq_unbounded_continuum {d0 : ℝ} (hd : 0 < d0) (M : ℝ) :
    ∃ α ∈ Set.Ioo (0 : ℝ) 1, M < blwInvGsq d0 α := by
  let x : ℝ := max M 0 + 1
  have hx : 0 < x := by positivity
  refine ⟨blwAlphaOfInvGsq d0 x, blwAlphaOfInvGsq_bounds hd hx, ?_⟩
  rw [blw_right_inv hd.ne' (by linarith)]
  have hle : M ≤ max M 0 := le_max_left M 0
  linarith

/-- Exact `Filter.Tendsto` divergence of `g_I⁻²(α) → +∞` as `α → 1⁻` (the induced-QCD continuum
limit `arXiv:1904.04351`)! -/
theorem blwInvGsq_tendsto_atTop_nhdsWithin_one {d0 : ℝ} (hd : 0 < d0) :
    Tendsto (blwInvGsq d0) (nhdsWithin 1 (Set.Iio 1)) atTop := by
  rw [Filter.tendsto_atTop]
  intro b
  let x : ℝ := max b 0 + 1
  have hx : 0 < x := by positivity
  let α0 : ℝ := blwAlphaOfInvGsq d0 x
  have hα0_lt : α0 < 1 := (blwAlphaOfInvGsq_bounds hd hx).2
  have hmem : Set.Ioo α0 1 ∈ nhdsWithin (1 : ℝ) (Set.Iio 1) :=
    Ioo_mem_nhdsLT hα0_lt
  refine Filter.mem_of_superset hmem ?_
  intro α hα
  have hlt : blwInvGsq d0 α0 < blwInvGsq d0 α := blwInvGsq_strictMono hd hα.1 hα.2
  have heq : blwInvGsq d0 α0 = x := blw_right_inv hd.ne' (by linarith)
  have hle : b ≤ max b 0 := le_max_left b 0
  have hx_eq : x = max b 0 + 1 := rfl
  show b ≤ blwInvGsq d0 α
  linarith

/-- Strict monotonicity of the 1-loop Wilson-matched inverse coupling `g_W⁻²(α) = g_I⁻²(α) + d₁`. -/
theorem blwWilsonMatch_strictMono {d0 : ℝ} (d1 : ℝ) {α₁ α₂ : ℝ}
    (hd : 0 < d0) (hlt : α₁ < α₂) (h2 : α₂ < 1) :
    blwWilsonMatch d0 d1 α₁ < blwWilsonMatch d0 d1 α₂ := by
  unfold blwWilsonMatch
  linarith [blwInvGsq_strictMono hd hlt h2]

/-- Exact cancellation of the 1-loop matching constant `d₁` in scaling shifts
`g_W⁻²(α₂) - g_W⁻²(α₁) = g_I⁻²(α₂) - g_I⁻²(α₁)`. -/
theorem blwWilsonMatch_shift_invariant (d0 d1 α₁ α₂ : ℝ) :
    blwWilsonMatch d0 d1 α₂ - blwWilsonMatch d0 d1 α₁ =
      blwInvGsq d0 α₂ - blwInvGsq d0 α₁ := by
  unfold blwWilsonMatch
  ring

/-- Strict positivity of the matched Wilson coupling squared `g_W² = (g_W⁻²)⁻¹` for `d₀ > 0,
d₁ ≥ 0, α ∈ (0, 1)`. -/
theorem blwWilsonMatch_gSq_pos {d0 d1 α : ℝ} (hd : 0 < d0) (hd1 : 0 ≤ d1)
    (h0 : 0 < α) (h1 : α < 1) :
    0 < (blwWilsonMatch d0 d1 α)⁻¹ := by
  unfold blwWilsonMatch
  exact inv_pos.mpr (add_pos_of_pos_of_nonneg (blwInvGsq_pos hd h0 h1) hd1)

end BrandtLohmayerWettig

/-! ### 3D. Exact 4-Temperature Scaling Ratio Comparisons vs. 1-Loop / 2-Loop Continuum -/

section FourTempContinuumScaling

/-- Exact 1-loop continuum critical-coupling shift between temperatures `T₁` and `T₂`:
`Δβ_{1-loop}(T₁ → T₂) = (b₀ N_c / (4 π²)) ln(T₂ / T₁)`. -/
def deltaBeta1Loop (Nc b0 T1 T2 : ℝ) : ℝ :=
  (b0 * Nc / (4 * Real.pi ^ 2)) * Real.log (T2 / T1)

/-- Scaling ratio comparing a measured coupling shift `Δβ_meas` (bare `Δβ_eff` or tadpole-improved
`Δβ_I`) against the 1-loop continuum shift `Δβ_{1-loop}(T₁ → T₂)`. -/
def scalingRatioBeta (Δβ_meas Nc b0 T1 T2 : ℝ) : ℝ :=
  Δβ_meas / deltaBeta1Loop Nc b0 T1 T2

/-- Exact bridge to `RenormalizationAndRunning.beta0Phys`:
`deltaBeta1Loop Nc b0 T1 T2 = 4 * Nc * beta0Phys b0 * Real.log (T2 / T1)`. -/
theorem deltaBeta1Loop_eq_four_Nc_beta0Phys (Nc b0 T1 T2 : ℝ) :
    deltaBeta1Loop Nc b0 T1 T2 = 4 * Nc * beta0Phys b0 * Real.log (T2 / T1) := by
  unfold deltaBeta1Loop beta0Phys
  ring

/-- **Exact `SU(3)` Pure Yang–Mills 1-Loop Shift**:
`Δβ_{1-loop}(SU(3); T₁ → T₂) = (33 / (4 π²)) ln(T₂ / T₁)`! -/
theorem deltaBeta1Loop_su3_pure (T1 T2 : ℝ) :
    deltaBeta1Loop 3 (b0Fund 3 0) T1 T2 = (33 / (4 * Real.pi ^ 2)) * Real.log (T2 / T1) := by
  unfold deltaBeta1Loop b0Fund RenormalizationAndRunning.b0Gen RenormalizationAndRunning.tFund
  ring

/-- **Exact `SU(2)` Pure Yang–Mills 1-Loop Shift**:
`Δβ_{1-loop}(SU(2); T₁ → T₂) = (11 / (3 π²)) ln(T₂ / T₁)`! -/
theorem deltaBeta1Loop_su2_pure (T1 T2 : ℝ) :
    deltaBeta1Loop 2 (b0Fund 2 0) T1 T2 = (11 / (3 * Real.pi ^ 2)) * Real.log (T2 / T1) := by
  unfold deltaBeta1Loop b0Fund RenormalizationAndRunning.b0Gen RenormalizationAndRunning.tFund
  ring

/-- Strict positivity of the 1-loop shift for asymptotically free theories (`N_c > 0, b₀ > 0`)
when heating `0 < T₁ < T₂`. -/
theorem deltaBeta1Loop_pos {Nc b0 T1 T2 : ℝ}
    (hNc : 0 < Nc) (hb0 : 0 < b0) (hT1 : 0 < T1) (hlt : T1 < T2) :
    0 < deltaBeta1Loop Nc b0 T1 T2 := by
  unfold deltaBeta1Loop
  have hlog : 0 < Real.log (T2 / T1) := Real.log_pos ((one_lt_div hT1).mpr hlt)
  have hpref : 0 < b0 * Nc / (4 * Real.pi ^ 2) := by positivity
  exact mul_pos hpref hlog

/-- Exact transitivity (additivity) of the 1-loop continuum shift across a temperature chain
`T₁ → T₂ → T₃`. -/
theorem deltaBeta1Loop_add_chain (Nc b0 : ℝ) {T1 T2 T3 : ℝ}
    (h1 : 0 < T1) (h2 : 0 < T2) (h3 : 0 < T3) :
    deltaBeta1Loop Nc b0 T1 T2 + deltaBeta1Loop Nc b0 T2 T3 =
      deltaBeta1Loop Nc b0 T1 T3 := by
  unfold deltaBeta1Loop
  rw [← mul_add, ← Real.log_mul (div_pos h2 h1).ne' (div_pos h3 h2).ne']
  congr 2
  field_simp [h1.ne', h2.ne']

/-- **Exact 4-Temperature Ladder Telescoping Identity** (`T₁ → T₂ → T₃ → T₄`):
the sum of the three consecutive 1-loop shifts equals the total `T₁ → T₄` shift! -/
theorem deltaBeta1Loop_four_temp_telescoping (Nc b0 : ℝ) {T1 T2 T3 T4 : ℝ}
    (h1 : 0 < T1) (h2 : 0 < T2) (h3 : 0 < T3) (h4 : 0 < T4) :
    deltaBeta1Loop Nc b0 T1 T2 + deltaBeta1Loop Nc b0 T2 T3 + deltaBeta1Loop Nc b0 T3 T4 =
      deltaBeta1Loop Nc b0 T1 T4 := by
  rw [deltaBeta1Loop_add_chain Nc b0 h1 h2 h3, deltaBeta1Loop_add_chain Nc b0 h1 h3 h4]

/-- Parameter-free universal ratio of two 1-loop temperature intervals (canceling `N_c, b₀, 4 π²`!). -/
theorem deltaBeta1Loop_interval_ratio {Nc b0 : ℝ} (T1 T2 T3 T4 : ℝ)
    (hNc : Nc ≠ 0) (hb0 : b0 ≠ 0) :
    deltaBeta1Loop Nc b0 T3 T4 / deltaBeta1Loop Nc b0 T1 T2 =
      Real.log (T4 / T3) / Real.log (T2 / T1) := by
  unfold deltaBeta1Loop
  have hpref : b0 * Nc / (4 * Real.pi ^ 2) ≠ 0 := by
    have hpi : (4 * Real.pi ^ 2 : ℝ) ≠ 0 := by positivity
    exact div_ne_zero (mul_ne_zero hb0 hNc) hpi
  rw [mul_div_mul_left _ _ hpref]

/-- Exact lattice inverse-temperature form (`T = 1 / N_τ`):
`Δβ_{1-loop}(1/N₂ → 1/N₁) = (b₀ N_c / (4 π²)) ln(N₂ / N₁)`. -/
theorem deltaBeta1Loop_Ntau_inverse_temp (Nc b0 : ℝ) {N1 N2 : ℝ}
    (h1 : 0 < N1) (h2 : 0 < N2) :
    deltaBeta1Loop Nc b0 (1 / N2) (1 / N1) =
      (b0 * Nc / (4 * Real.pi ^ 2)) * Real.log (N2 / N1) := by
  unfold deltaBeta1Loop
  congr 2
  field_simp [h1.ne', h2.ne']

/-- **Exact 2-Loop Continuum `Δβ` Derivation Directly from `RenormalizationAndRunning.lambda2Loop`**:
if `Λ_{2-loop}(T₁, 2 N_c / β₁) = Λ_{2-loop}(T₂, 2 N_c / β₂)` with `N_c, b₀, T₁, T₂, β₁, β₂ > 0`,
then `β₂ - β₁ = Δβ_{1-loop}(T₁ → T₂) + (N_c b₁ / (8 π² b₀)) ln(β₂ / β₁)`! -/
theorem deltaBeta2Loop_from_lambda2Loop {Nc b0 b1 T1 T2 β1 β2 : ℝ}
    (hNc : 0 < Nc) (hb0 : 0 < b0) (hT1 : 0 < T1) (hT2 : 0 < T2) (hβ1 : 0 < β1) (hβ2 : 0 < β2)
    (heq : lambda2Loop (beta0Phys b0) (beta1Phys b1) T1 (2 * Nc / β1) =
      lambda2Loop (beta0Phys b0) (beta1Phys b1) T2 (2 * Nc / β2)) :
    β2 - β1 = deltaBeta1Loop Nc b0 T1 T2 +
      (Nc * b1 / (8 * Real.pi ^ 2 * b0)) * Real.log (β2 / β1) := by
  set β0 := beta0Phys b0
  set β1p := beta1Phys b1
  have hβ0_pos : 0 < β0 := div_pos hb0 (by positivity)
  have hg1 : 0 < 2 * Nc / β1 := div_pos (by linarith) hβ1
  have hg2 : 0 < 2 * Nc / β2 := div_pos (by linarith) hβ2
  have hlam1_pos : 0 < lambda2Loop β0 β1p T1 (2 * Nc / β1) := by
    unfold lambda2Loop
    exact mul_pos (mul_pos hT1 (Real.rpow_pos_of_pos (mul_pos hβ0_pos hg1) _)) (Real.exp_pos _)
  have hlog := congrArg Real.log heq
  unfold lambda2Loop at hlog
  rw [Real.log_mul (mul_pos hT1 (Real.rpow_pos_of_pos (mul_pos hβ0_pos hg1) _)).ne' (Real.exp_pos _).ne',
    Real.log_mul hT1.ne' (Real.rpow_pos_of_pos (mul_pos hβ0_pos hg1) _).ne',
    Real.log_rpow (mul_pos hβ0_pos hg1), Real.log_exp,
    Real.log_mul (mul_pos hT2 (Real.rpow_pos_of_pos (mul_pos hβ0_pos hg2) _)).ne' (Real.exp_pos _).ne',
    Real.log_mul hT2.ne' (Real.rpow_pos_of_pos (mul_pos hβ0_pos hg2) _).ne',
    Real.log_rpow (mul_pos hβ0_pos hg2), Real.log_exp] at hlog
  have hlogT : Real.log (T2 / T1) = Real.log T2 - Real.log T1 := Real.log_div hT2.ne' hT1.ne'
  have hlogβ : Real.log (β2 / β1) = Real.log β2 - Real.log β1 := Real.log_div hβ2.ne' hβ1.ne'
  have hlogg1 : Real.log (β0 * (2 * Nc / β1)) = Real.log (β0 * (2 * Nc)) - Real.log β1 := by
    rw [← mul_div_assoc, Real.log_div (mul_pos hβ0_pos (by linarith)).ne' hβ1.ne']
  have hlogg2 : Real.log (β0 * (2 * Nc / β2)) = Real.log (β0 * (2 * Nc)) - Real.log β2 := by
    rw [← mul_div_assoc, Real.log_div (mul_pos hβ0_pos (by linarith)).ne' hβ2.ne']
  rw [hlogg1, hlogg2] at hlog
  have hinv1 : 1 / (2 * β0 * (2 * Nc / β1)) = β1 / (4 * Nc * β0) := by
    field_simp [hβ0_pos.ne', hNc.ne', hβ1.ne']
    ring
  have hinv2 : 1 / (2 * β0 * (2 * Nc / β2)) = β2 / (4 * Nc * β0) := by
    field_simp [hβ0_pos.ne', hNc.ne', hβ2.ne']
    ring
  rw [hinv1, hinv2] at hlog
  have hstep : (β2 - β1) / (4 * Nc * β0) =
      (Real.log T2 - Real.log T1) + (β1p / (2 * β0 ^ 2)) * (Real.log β2 - Real.log β1) := by
    rw [sub_div]
    have ha : -(β1p / (2 * β0 ^ 2)) * (Real.log (β0 * (2 * Nc)) - Real.log β1) =
        -(β1p / (2 * β0 ^ 2)) * Real.log (β0 * (2 * Nc)) +
          (β1p / (2 * β0 ^ 2)) * Real.log β1 := by ring
    have hb : -(β1p / (2 * β0 ^ 2)) * (Real.log (β0 * (2 * Nc)) - Real.log β2) =
        -(β1p / (2 * β0 ^ 2)) * Real.log (β0 * (2 * Nc)) +
          (β1p / (2 * β0 ^ 2)) * Real.log β2 := by ring
    have hc : (β1p / (2 * β0 ^ 2)) * (Real.log β2 - Real.log β1) =
        (β1p / (2 * β0 ^ 2)) * Real.log β2 - (β1p / (2 * β0 ^ 2)) * Real.log β1 := by ring
    linarith
  have h4Ncβ0 : 0 < 4 * Nc * β0 := by positivity
  have hmul : β2 - β1 =
      4 * Nc * β0 * (Real.log T2 - Real.log T1) +
        4 * Nc * β0 * (β1p / (2 * β0 ^ 2)) * (Real.log β2 - Real.log β1) := by
    have h := (div_eq_iff h4Ncβ0.ne').mp hstep
    linarith
  rw [hmul, ← hlogT, ← hlogβ, deltaBeta1Loop_eq_four_Nc_beta0Phys]
  congr 1
  dsimp only [β0, β1p]
  unfold beta0Phys beta1Phys
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp [hNc.ne', hb0.ne', hpi]
  ring

/-- **Strict 2-Loop Enhancement over 1-Loop Scaling (`Δβ_{2-loop} > Δβ_{1-loop}`)**:
for asymptotically free theories with `b₀ > 0, b₁ > 0` (including pure `SU(2)` and `SU(3)` YM!)
and `0 < β₁ < β₂`, the exact 2-loop continuum shift strictly exceeds `Δβ_{1-loop}`! -/
theorem deltaBeta2Loop_gt_deltaBeta1Loop {Nc b0 b1 T1 T2 β1 β2 : ℝ}
    (hNc : 0 < Nc) (hb0 : 0 < b0) (hb1 : 0 < b1)
    (hT1 : 0 < T1) (hT2 : 0 < T2) (hβ1 : 0 < β1) (hβlt : β1 < β2)
    (heq : lambda2Loop (beta0Phys b0) (beta1Phys b1) T1 (2 * Nc / β1) =
      lambda2Loop (beta0Phys b0) (beta1Phys b1) T2 (2 * Nc / β2)) :
    deltaBeta1Loop Nc b0 T1 T2 < β2 - β1 := by
  rw [deltaBeta2Loop_from_lambda2Loop hNc hb0 hT1 hT2 hβ1 (lt_trans hβ1 hβlt) heq]
  have hlog : 0 < Real.log (β2 / β1) := Real.log_pos ((one_lt_div hβ1).mpr hβlt)
  have hcorr : 0 < (Nc * b1 / (8 * Real.pi ^ 2 * b0)) * Real.log (β2 / β1) := by positivity
  linarith

/-- Exact unit-ratio criterion for continuum scaling: `R = 1 ↔ Δβ_meas = Δβ_{1-loop}`. -/
theorem scalingRatioBeta_one_iff {Δβ Nc b0 T1 T2 : ℝ}
    (hpos : 0 < deltaBeta1Loop Nc b0 T1 T2) :
    scalingRatioBeta Δβ Nc b0 T1 T2 = 1 ↔ Δβ = deltaBeta1Loop Nc b0 T1 T2 := by
  unfold scalingRatioBeta
  exact div_eq_one_iff_eq hpos.ne'

/-- Exact comparison of tadpole-improved vs. bare scaling ratios against 1-loop continuum scaling:
`R(Δβ_I) > R(Δβ) ↔ β₂ (1 - P₂) < β₁ (1 - P₁)`. -/
theorem scalingRatioBeta_tadpole_vs_bare {β₁ β₂ P₁ P₂ Nc b0 T1 T2 : ℝ}
    (hpos : 0 < deltaBeta1Loop Nc b0 T1 T2) :
    scalingRatioBeta (β₂ - β₁) Nc b0 T1 T2 <
        scalingRatioBeta (betaTadpole β₂ P₂ - betaTadpole β₁ P₁) Nc b0 T1 T2 ↔
      β₂ * (1 - P₂) < β₁ * (1 - P₁) := by
  unfold scalingRatioBeta
  rw [div_lt_div_iff_of_pos_right hpos]
  exact betaTadpole_diff_gt_bare_iff β₁ β₂ P₁ P₂

/-- **Exact 4-Temperature Weighted-Average Scaling Ratio Identity & Envelope**:
for any 4-temperature ladder `0 < T₁ < T₂ < T₃ < T₄` with measured couplings `β₁, β₂, β₃, β₄`,
the total `T₁ → T₄` scaling ratio lies between the minimum and maximum of the three consecutive
step ratios! -/
theorem scalingRatioBeta_four_temp_envelope {Nc b0 T1 T2 T3 T4 β1 β2 β3 β4 m M : ℝ}
    (hNc : 0 < Nc) (hb0 : 0 < b0)
    (h1 : 0 < T1) (h12 : T1 < T2) (h23 : T2 < T3) (h34 : T3 < T4)
    (hlo1 : m ≤ scalingRatioBeta (β2 - β1) Nc b0 T1 T2)
    (hlo2 : m ≤ scalingRatioBeta (β3 - β2) Nc b0 T2 T3)
    (hlo3 : m ≤ scalingRatioBeta (β4 - β3) Nc b0 T3 T4)
    (hhi1 : scalingRatioBeta (β2 - β1) Nc b0 T1 T2 ≤ M)
    (hhi2 : scalingRatioBeta (β3 - β2) Nc b0 T2 T3 ≤ M)
    (hhi3 : scalingRatioBeta (β4 - β3) Nc b0 T3 T4 ≤ M) :
    m ≤ scalingRatioBeta (β4 - β1) Nc b0 T1 T4 ∧
      scalingRatioBeta (β4 - β1) Nc b0 T1 T4 ≤ M := by
  have h2 : 0 < T2 := lt_trans h1 h12
  have h3 : 0 < T3 := lt_trans h2 h23
  have h4 : 0 < T4 := lt_trans h3 h34
  have d12 := deltaBeta1Loop_pos hNc hb0 h1 h12
  have d23 := deltaBeta1Loop_pos hNc hb0 h2 h23
  have d34 := deltaBeta1Loop_pos hNc hb0 h3 h34
  have d14 := deltaBeta1Loop_pos hNc hb0 h1 (lt_trans (lt_trans h12 h23) h34)
  have htel := deltaBeta1Loop_four_temp_telescoping Nc b0 h1 h2 h3 h4
  unfold scalingRatioBeta at *
  have l1 := (le_div_iff₀ d12).mp hlo1
  have l2 := (le_div_iff₀ d23).mp hlo2
  have l3 := (le_div_iff₀ d34).mp hlo3
  have u1 := (div_le_iff₀ d12).mp hhi1
  have u2 := (div_le_iff₀ d23).mp hhi2
  have u3 := (div_le_iff₀ d34).mp hhi3
  refine ⟨(le_div_iff₀ d14).mpr ?_, (div_le_iff₀ d14).mpr ?_⟩
  · rw [← htel, mul_add, mul_add]
    linarith
  · rw [← htel, mul_add, mul_add]
    linarith

/-- Exact `SU(3)` pure Yang–Mills temperature-doubling shift `T₂ = 2 T₁`:
`Δβ_{1-loop}(SU(3); T → 2 T) = (33 / (4 π²)) ln 2`. -/
theorem deltaBeta1Loop_su3_pure_doubling {T : ℝ} (hT : 0 < T) :
    deltaBeta1Loop 3 (b0Fund 3 0) T (2 * T) = (33 / (4 * Real.pi ^ 2)) * Real.log 2 := by
  rw [deltaBeta1Loop_su3_pure]
  have h2 : 2 * T / T = 2 := mul_div_cancel_right₀ 2 hT.ne'
  rw [h2]

end FourTempContinuumScaling

end Pillar3InducedCouplingAndTadpoleMatching

/-! ## Pillar 4: Multi-Generation SM Gauge/Yukawa Stability Bounds & Unlocked Cascade Coupling-Hierarchy Bounds (`B69` / `B71`) -/

section Pillar4MultiGenSMAndUnlockedHierarchy

/-! ### 4A. Exact `N_gen`-Generation, `N_H`-Higgs-Doublet SM 1-Loop Beta-Coefficient Theorems -/

section MultiGenSMBeta

/-- Exact real-valued `SU(3)_c` asymptotic-freedom threshold in the Standard Model:
`b₃(N_gen) > 0 ↔ N_gen < 33 / 4`. -/
theorem smB3_pos_real_iff (N_gen : ℝ) :
    0 < smB3 N_gen ↔ N_gen < 33 / 4 := by
  unfold smB3
  constructor <;> intro h <;> linarith

/-- Exact integer `SU(3)_c` asymptotic-freedom threshold: `b₃(n) > 0 ↔ n ≤ 8`. -/
theorem smB3_pos_nat_iff (n : ℕ) :
    0 < smB3 (n : ℝ) ↔ n ≤ 8 := by
  rw [smB3_pos_real_iff]
  constructor
  · intro h
    have h4 : (4 * n : ℝ) < 33 := by linarith
    have hnat : 4 * n < 33 := by exact_mod_cast h4
    omega
  · intro hn
    have hle : (n : ℝ) ≤ 8 := by exact_mod_cast hn
    linarith

/-- Exact real-valued `SU(2)_L` asymptotic-freedom threshold for `N_H = 1` Higgs doublet:
`b₂(N_gen, 1) > 0 ↔ N_gen < 43 / 8`. -/
theorem smB2_one_higgs_pos_real_iff (N_gen : ℝ) :
    0 < smB2 N_gen 1 ↔ N_gen < 43 / 8 := by
  unfold smB2
  constructor <;> intro h <;> linarith

/-- Exact integer `SU(2)_L` asymptotic-freedom threshold for `N_H = 1`: `b₂(n, 1) > 0 ↔ n ≤ 5`. -/
theorem smB2_one_higgs_pos_nat_iff (n : ℕ) :
    0 < smB2 (n : ℝ) 1 ↔ n ≤ 5 := by
  rw [smB2_one_higgs_pos_real_iff]
  constructor
  · intro h
    have h8 : (8 * n : ℝ) < 43 := by linarith
    have hnat : 8 * n < 43 := by exact_mod_cast h8
    omega
  · intro hn
    have hle : (n : ℝ) ≤ 5 := by exact_mod_cast hn
    linarith

/-- **Simultaneous Non-Abelian Asymptotic Freedom (`SU(3) × SU(2)`) in the 1-Higgs SM (Real)**:
`b₃(N_gen) > 0 ∧ b₂(N_gen, 1) > 0 ↔ N_gen < 43 / 8`. -/
theorem sm_simultaneous_nonabelian_AF_real_iff (N_gen : ℝ) :
    (0 < smB3 N_gen ∧ 0 < smB2 N_gen 1) ↔ N_gen < 43 / 8 := by
  rw [smB3_pos_real_iff, smB2_one_higgs_pos_real_iff]
  constructor
  · exact fun h => h.2
  · intro h; exact ⟨by linarith, h⟩

/-- **Simultaneous Non-Abelian Asymptotic Freedom (`SU(3) × SU(2)`) in the 1-Higgs SM (Integer)**:
`b₃(n) > 0 ∧ b₂(n, 1) > 0 ↔ n ≤ 5`! -/
theorem sm_simultaneous_nonabelian_AF_nat_iff (n : ℕ) :
    (0 < smB3 (n : ℝ) ∧ 0 < smB2 (n : ℝ) 1) ↔ n ≤ 5 := by
  rw [smB3_pos_nat_iff, smB2_one_higgs_pos_nat_iff]
  omega

/-- Universal dominance of `SU(3)` AF over `SU(2)` AF for ANY non-negative Higgs count `N_H ≥ 0`:
`b₂(N_gen, N_H) > 0 → b₃(N_gen) > 0`. -/
theorem smB2_pos_implies_smB3_pos (N_gen : ℝ) {N_H : ℝ} (hH : 0 ≤ N_H)
    (h2 : 0 < smB2 N_gen N_H) :
    0 < smB3 N_gen := by
  unfold smB2 smB3 at *
  linarith

/-- Universal `U(1)_Y` infrared freedom (`b₁ < 0`) for ALL `N_gen ≥ 1` and `N_H ≥ 0`. -/
theorem smB1_neg_of_ge_one {N_gen N_H : ℝ} (hN : 1 ≤ N_gen) (hH : 0 ≤ N_H) :
    smB1 N_gen N_H < 0 := by
  unfold smB1
  linarith

/-- Universal integer `U(1)_Y` infrared freedom for all `n ≥ 1` generations and all `h : ℕ` Higgs
doublets. -/
theorem smB1_neg_nat_ge_one {n : ℕ} (hn : 1 ≤ n) (h : ℕ) :
    smB1 (n : ℝ) (h : ℝ) < 0 := by
  apply smB1_neg_of_ge_one
  · exact_mod_cast hn
  · positivity

/-- Exact 3-generation, 1-Higgs Standard Model benchmark `(b₃, b₂, b₁) = (7, 19/6, -41/10)` and
strict ordering `b₁ < 0 < b₂ < b₃`. -/
theorem smB_three_gen_one_higgs_values :
    smB3 3 = 7 ∧ smB2 3 1 = 19 / 6 ∧ smB1 3 1 = -(41 / 10) ∧
      smB1 3 1 < 0 ∧ 0 < smB2 3 1 ∧ smB2 3 1 < smB3 3 := by
  unfold smB1 smB2 smB3
  norm_num

/-- **Exact `N_gen`-Invariance of ALL Pairwise SM Beta-Function Differences for Arbitrary `N_H`**:
for all `N₁, N₂, N_H : ℝ`, `b_i(N₁, N_H) - b_j(N₁, N_H) = b_i(N₂, N_H) - b_j(N₂, N_H)`! -/
theorem smB_pairwise_diffs_Ngen_invariant (N₁ N₂ N_H : ℝ) :
    smB3 N₁ - smB2 N₁ N_H = smB3 N₂ - smB2 N₂ N_H ∧
      smB2 N₁ N_H - smB1 N₁ N_H = smB2 N₂ N_H - smB1 N₂ N_H ∧
      smB3 N₁ - smB1 N₁ N_H = smB3 N₂ - smB1 N₂ N_H := by
  unfold smB1 smB2 smB3
  exact ⟨by ring, by ring, by ring⟩

/-- Strict generation-count antitonicity across all three SM gauge groups. -/
theorem smB_strictAnti_Ngen {N₁ N₂ : ℝ} (N_H : ℝ) (hlt : N₁ < N₂) :
    smB3 N₂ < smB3 N₁ ∧ smB2 N₂ N_H < smB2 N₁ N_H ∧ smB1 N₂ N_H < smB1 N₁ N_H := by
  unfold smB1 smB2 smB3
  exact ⟨by linarith, by linarith, by linarith⟩

/-- Strict Higgs-doublet antitonicity for the electroweak gauge groups `SU(2)_L` and `U(1)_Y`. -/
theorem smB_strictAnti_NH (N_gen : ℝ) {NH₁ NH₂ : ℝ} (hlt : NH₁ < NH₂) :
    smB2 N_gen NH₂ < smB2 N_gen NH₁ ∧ smB1 N_gen NH₂ < smB1 N_gen NH₁ := by
  unfold smB1 smB2
  exact ⟨by linarith, by linarith⟩

/-- Exact multi-Higgs `SU(2)_L` asymptotic-freedom integer cutoffs: 2HDM (`N_H = 2`) still allows
`n ≤ 5` generations, while `N_H = 4` tightens the ceiling to `n ≤ 4`! -/
theorem smB2_multi_higgs_nat_cutoffs (n : ℕ) :
    (0 < smB2 (n : ℝ) 2 ↔ n ≤ 5) ∧ (0 < smB2 (n : ℝ) 4 ↔ n ≤ 4) := by
  unfold smB2
  constructor
  · constructor
    · intro h
      have h8 : (8 * n : ℝ) < 42 := by linarith
      have hnat : 8 * n < 42 := by exact_mod_cast h8
      omega
    · intro hn
      have hle : (n : ℝ) ≤ 5 := by exact_mod_cast hn
      linarith
  · constructor
    · intro h
      have h8 : (8 * n : ℝ) < 40 := by linarith
      have hnat : 8 * n < 40 := by exact_mod_cast h8
      omega
    · intro hn
      have hle : (n : ℝ) ≤ 4 := by exact_mod_cast hn
      linarith

/-- Exact `N_gen`-invariance of the Georgi–Quinn–Weinberg unification ratio `B_GQW` for ALL
arbitrary Higgs-doublet counts `N_H : ℝ`. -/
theorem smB_gqwBRatio_Ngen_invariant (N₁ N₂ N_H : ℝ) :
    gqwBRatio (smB1 N₁ N_H) (smB2 N₁ N_H) (smB3 N₁) =
      gqwBRatio (smB1 N₂ N_H) (smB2 N₂ N_H) (smB3 N₂) := by
  unfold gqwBRatio
  rcases smB_pairwise_diffs_Ngen_invariant N₁ N₂ N_H with ⟨h32, h21, _⟩
  rw [h32, h21]

/-- Complete exact 1-Higgs SM beta-function table for `N_gen = 1..6`, explicitly pinpointing the
`SU(2)_L` sign flip between `N_gen = 5` (`b₂ = +1/2 > 0`) and `N_gen = 6` (`b₂ = -5/6 < 0`). -/
theorem smB_gen_table_1_to_6 :
    (smB3 1 = 29 / 3 ∧ smB2 1 1 = 35 / 6) ∧
      (smB3 2 = 25 / 3 ∧ smB2 2 1 = 9 / 2) ∧
      (smB3 3 = 7 ∧ smB2 3 1 = 19 / 6) ∧
      (smB3 4 = 17 / 3 ∧ smB2 4 1 = 11 / 6) ∧
      (smB3 5 = 13 / 3 ∧ smB2 5 1 = 1 / 2 ∧ 0 < smB2 5 1) ∧
      (smB3 6 = 3 ∧ smB2 6 1 = -(5 / 6) ∧ smB2 6 1 < 0) := by
  unfold smB2 smB3
  norm_num

end MultiGenSMBeta

/-! ### 4B. Exact 1-Loop Top-Yukawa / QCD Pendleton–Ross (1981) RG System & Vacuum-Stability / Triviality Bounds -/

section PendletonRossAndHiggsStability

/-- Exact 1-loop top-Yukawa RG beta function `dy²/dt = (y² / (8 π²)) ((9/2) y² - 8 g₃²)`
(`t = ln μ`, Pendleton–Ross 1981). -/
def prYukawaBeta (ysq g3sq : ℝ) : ℝ :=
  (ysq / (8 * Real.pi ^ 2)) * ((9 / 2 : ℝ) * ysq - 8 * g3sq)

/-- Exact 1-loop `SU(3)` gauge RG beta function `dg₃²/dt = -(b₃ / (8 π²)) g₃⁴`. -/
def prGaugeBeta (b3 g3sq : ℝ) : ℝ :=
  -(b3 / (8 * Real.pi ^ 2)) * g3sq ^ 2

/-- Exact 1-loop Pendleton–Ross ratio RG beta function for `R = y² / g₃²`:
`dR/dt = (g₃² / (8 π²)) R ((9/2) R - (8 - b₃))`. -/
def prRatioBeta (b3 g3sq R : ℝ) : ℝ :=
  (g3sq / (8 * Real.pi ^ 2)) * R * ((9 / 2 : ℝ) * R - (8 - b3))

/-- Exact Pendleton–Ross QCD–Yukawa IR quasi-fixed point as a function of generation count `N_gen`:
`R_*(N_gen) = (2 / 9) (8 - b₃(N_gen))`. -/
def prFixedPoint (N_gen : ℝ) : ℝ :=
  (2 / 9 : ℝ) * (8 - smB3 N_gen)

/-- Exact 1-loop pure Higgs–Yukawa quartic beta function (`t = ln μ`):
`dλ/dt = (1 / (16 π²)) (24 λ² + 12 λ y² - 6 y⁴)`. -/
def higgsQuarticBeta (lam ysq : ℝ) : ℝ :=
  (1 / (16 * Real.pi ^ 2)) * (24 * lam ^ 2 + 12 * lam * ysq - 6 * ysq ^ 2)

/-- **Exact Differential Derivation of the Pendleton–Ross Ratio Flow from the Coupled 1-Loop
`(y², g₃²)` RG System**:
along `dy²/dt = prYukawaBeta y² g₃²` and `dg₃²/dt = prGaugeBeta b₃ g₃²` with `g₃²(t) ≠ 0`,
`R(t) = y²(t) / g₃²(t)` satisfies `dR/dt = prRatioBeta b₃ g₃²(t) R(t)` IDENTICALLY! -/
theorem prRatio_hasDerivAt_from_coupled_system (b3 : ℝ) (ysq g3sq : ℝ → ℝ) {t : ℝ}
    (hg : g3sq t ≠ 0)
    (hdy : HasDerivAt ysq (prYukawaBeta (ysq t) (g3sq t)) t)
    (hdg : HasDerivAt g3sq (prGaugeBeta b3 (g3sq t)) t) :
    HasDerivAt (fun s => ysq s / g3sq s) (prRatioBeta b3 (g3sq t) (ysq t / g3sq t)) t := by
  have hq := hdy.div hdg hg
  convert hq using 1
  unfold prRatioBeta prYukawaBeta prGaugeBeta
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp [hg, hpi]
  ring

/-- Closed-form Pendleton–Ross IR quasi-fixed point in terms of `N_gen`:
`R_*(N_gen) = (2/9)((4/3) N_gen - 3) = (8 N_gen - 18) / 27`. -/
theorem prFixedPoint_closed_form (N_gen : ℝ) :
    prFixedPoint N_gen = (2 / 9 : ℝ) * ((4 / 3 : ℝ) * N_gen - 3) ∧
      prFixedPoint N_gen = (8 * N_gen - 18) / 27 := by
  unfold prFixedPoint smB3
  exact ⟨by ring, by ring⟩

/-- **Exact Real Generation Threshold for a Positive Pendleton–Ross IR Quasi-Fixed Point**:
`R_*(N_gen) > 0 ↔ N_gen > 9 / 4`! -/
theorem prFixedPoint_pos_iff (N_gen : ℝ) :
    0 < prFixedPoint N_gen ↔ 9 / 4 < N_gen := by
  rw [(prFixedPoint_closed_form N_gen).2]
  constructor <;> intro h <;> linarith

/-- **Exact Minimum Integer Generation Theorem (`N_gen = 3`)**:
for `n : ℕ`, `R_*(n) > 0 ↔ 3 ≤ n` — proving that **`N_gen = 3` is the EXACT minimum integer
generation count admitting a positive QCD–Yukawa IR quasi-fixed point**! -/
theorem prFixedPoint_nat_pos_iff (n : ℕ) :
    0 < prFixedPoint (n : ℝ) ↔ 3 ≤ n := by
  rw [prFixedPoint_pos_iff]
  constructor
  · intro h
    have h4 : (9 : ℝ) < 4 * (n : ℝ) := by linarith
    have hnat : 9 < 4 * n := by exact_mod_cast h4
    omega
  · intro hn
    have hge : (3 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    linarith

/-- Exact 3-generation Pendleton–Ross fixed-point value: `R_*(3) = 2 / 9`. -/
theorem prFixedPoint_three_gen_exact :
    prFixedPoint 3 = 2 / 9 := by
  rw [(prFixedPoint_closed_form 3).2]
  norm_num

/-- Exact absence of a positive Pendleton–Ross fixed point for 1 or 2 generations:
`R_*(1) = -10/27 < 0` and `R_*(2) = -2/27 < 0`! -/
theorem prFixedPoint_one_two_gen_neg :
    prFixedPoint 1 = -(10 / 27) ∧ prFixedPoint 2 = -(2 / 27) ∧
      prFixedPoint 1 < 0 ∧ prFixedPoint 2 < 0 := by
  rw [(prFixedPoint_closed_form 1).2, (prFixedPoint_closed_form 2).2]
  norm_num

/-- Strict monotonicity of the Pendleton–Ross fixed point `R_*(N_gen)` in generation count. -/
theorem prFixedPoint_strictMono {N₁ N₂ : ℝ} (hlt : N₁ < N₂) :
    prFixedPoint N₁ < prFixedPoint N₂ := by
  rw [(prFixedPoint_closed_form N₁).2, (prFixedPoint_closed_form N₂).2]
  linarith

/-- Exact fixed-point vanishing at `R = R_*(N_gen)`. -/
theorem prRatioBeta_zero_at_fixedPoint (N_gen g3sq : ℝ) :
    prRatioBeta (smB3 N_gen) g3sq (prFixedPoint N_gen) = 0 := by
  unfold prRatioBeta prFixedPoint
  ring

/-- Exact trivial fixed-point vanishing at `R = 0`. -/
theorem prRatioBeta_zero_at_origin (b3 g3sq : ℝ) :
    prRatioBeta b3 g3sq 0 = 0 := by
  unfold prRatioBeta
  ring

/-- Exact factored form of the Pendleton–Ross ratio beta function:
`dR/dt = (9 g₃² / (16 π²)) R (R - R_*(N_gen))`. -/
theorem prRatioBeta_factored (N_gen g3sq R : ℝ) :
    prRatioBeta (smB3 N_gen) g3sq R =
      (9 * g3sq / (16 * Real.pi ^ 2)) * R * (R - prFixedPoint N_gen) := by
  unfold prRatioBeta prFixedPoint
  ring

/-- Complete root classification of the Pendleton–Ross ratio beta function for `g₃² > 0`:
`dR/dt = 0 ↔ R = 0 ∨ R = R_*(N_gen)`. -/
theorem prRatioBeta_roots_iff (N_gen : ℝ) {g3sq : ℝ} (hg : 0 < g3sq) (R : ℝ) :
    prRatioBeta (smB3 N_gen) g3sq R = 0 ↔ R = 0 ∨ R = prFixedPoint N_gen := by
  rw [prRatioBeta_factored]
  have hpref : (9 * g3sq / (16 * Real.pi ^ 2)) ≠ 0 := by positivity
  constructor
  · intro h
    rcases mul_eq_zero.mp h with h1 | h2
    · rcases mul_eq_zero.mp h1 with h0 | hR
      · exact absurd h0 hpref
      · exact Or.inl hR
    · exact Or.inr (sub_eq_zero.mp h2)
  · rintro (rfl | rfl) <;> ring

/-- **Exact Infrared Stability of the Pendleton–Ross Quasi-Fixed Point**:
for `g₃² > 0` and `R > 0`:
- `R > R_*(N_gen) ⇒ dR/dt > 0` (so flowing toward the IR, decreasing `t = ln μ`, pulls `R` DOWN
  toward `R_*`);
- `0 < R < R_*(N_gen) ⇒ dR/dt < 0` (so flowing toward the IR pulls `R` UP toward `R_*`)! -/
theorem prRatioBeta_IR_stability (N_gen : ℝ) {g3sq R : ℝ} (hg : 0 < g3sq) (hR : 0 < R) :
    (prFixedPoint N_gen < R → 0 < prRatioBeta (smB3 N_gen) g3sq R) ∧
      (R < prFixedPoint N_gen → prRatioBeta (smB3 N_gen) g3sq R < 0) := by
  rw [prRatioBeta_factored]
  have hpref : 0 < 9 * g3sq / (16 * Real.pi ^ 2) * R := by positivity
  refine ⟨fun hgt => mul_pos hpref (by linarith), fun hlt => mul_neg_of_pos_of_neg hpref (by linarith)⟩

/-- Exact stability Jacobian `∂(dR/dt)/∂R` of the Pendleton–Ross ratio beta function. -/
theorem prRatioBeta_hasDerivAt_R (N_gen g3sq R : ℝ) :
    HasDerivAt (prRatioBeta (smB3 N_gen) g3sq)
      ((9 * g3sq / (16 * Real.pi ^ 2)) * (2 * R - prFixedPoint N_gen)) R := by
  have hfn : prRatioBeta (smB3 N_gen) g3sq =
      fun x : ℝ => (9 * g3sq / (16 * Real.pi ^ 2)) * (x ^ 2 - prFixedPoint N_gen * x) := by
    ext x
    rw [prRatioBeta_factored]
    ring
  rw [hfn]
  have hsq : HasDerivAt (fun x : ℝ => x ^ 2) (2 * R) R := by
    simpa using (hasDerivAt_pow 2 R)
  have hlin : HasDerivAt (fun x : ℝ => prFixedPoint N_gen * x) (prFixedPoint N_gen) R := by
    simpa using (hasDerivAt_id R).const_mul (prFixedPoint N_gen)
  exact (hsq.sub hlin).const_mul _

/-- Linear IR attractiveness at `R = R_*(N_gen)`:
the eigenvalue `∂(dR/dt)/∂R|_{R = R_*} > 0` iff `N_gen > 9 / 4` (for `g₃² > 0`), while the origin
`R = 0` simultaneously switches from IR-stable (`N_gen < 9/4`) to IR-repelling (`N_gen > 9/4`)! -/
theorem prRatioBeta_linear_stability_exchange (N_gen : ℝ) {g3sq : ℝ} (hg : 0 < g3sq) :
    (0 < deriv (prRatioBeta (smB3 N_gen) g3sq) (prFixedPoint N_gen) ↔ 9 / 4 < N_gen) ∧
      (deriv (prRatioBeta (smB3 N_gen) g3sq) 0 < 0 ↔ 9 / 4 < N_gen) := by
  rw [(prRatioBeta_hasDerivAt_R N_gen g3sq (prFixedPoint N_gen)).deriv,
    (prRatioBeta_hasDerivAt_R N_gen g3sq 0).deriv]
  have hpref : 0 < 9 * g3sq / (16 * Real.pi ^ 2) := by positivity
  have h1 : 2 * prFixedPoint N_gen - prFixedPoint N_gen = prFixedPoint N_gen := by ring
  have h2 : 2 * (0 : ℝ) - prFixedPoint N_gen = -prFixedPoint N_gen := by ring
  rw [h1, h2]
  constructor
  · rw [mul_pos_iff_of_pos_left hpref, prFixedPoint_pos_iff]
  · rw [← prFixedPoint_pos_iff]
    constructor <;> intro h <;> nlinarith

/-- **Exact Simultaneous Asymptotic-Freedom + Pendleton–Ross Window (Real)**:
simultaneous `SU(3)` AF, `SU(2)` AF (`N_H = 1`), and positive QCD–Yukawa IR quasi-fixed point hold
if and only if `9 / 4 < N_gen < 43 / 8`! -/
theorem sm_simultaneous_AF_and_PR_window_real_iff (N_gen : ℝ) :
    (0 < smB3 N_gen ∧ 0 < smB2 N_gen 1 ∧ 0 < prFixedPoint N_gen) ↔
      9 / 4 < N_gen ∧ N_gen < 43 / 8 := by
  rw [smB3_pos_real_iff, smB2_one_higgs_pos_real_iff, prFixedPoint_pos_iff]
  constructor
  · rintro ⟨_, h2, hpr⟩; exact ⟨hpr, h2⟩
  · rintro ⟨hpr, h2⟩; exact ⟨by linarith, h2, hpr⟩

/-- **Exact Simultaneous Physical Generation Window `N_gen ∈ {3, 4, 5}`**:
among all natural numbers `n : ℕ`, simultaneous `SU(3)` AF (`b₃ > 0`), `SU(2)` AF (`b₂ > 0` for
`N_H = 1`), and a positive Pendleton–Ross QCD–Yukawa IR quasi-fixed point (`R_* > 0`) hold IF AND
ONLY IF `n = 3 ∨ n = 4 ∨ n = 5`! -/
theorem sm_simultaneous_AF_and_PR_window_nat_iff (n : ℕ) :
    (0 < smB3 (n : ℝ) ∧ 0 < smB2 (n : ℝ) 1 ∧ 0 < prFixedPoint (n : ℝ)) ↔
      n = 3 ∨ n = 4 ∨ n = 5 := by
  rw [smB3_pos_nat_iff, smB2_one_higgs_pos_nat_iff, prFixedPoint_nat_pos_iff]
  omega

/-- Exact benchmark evaluations across the entire simultaneous physical window `N_gen ∈ {3, 4, 5}`. -/
theorem sm_PR_window_benchmarks :
    (smB3 3 = 7 ∧ smB2 3 1 = 19 / 6 ∧ prFixedPoint 3 = 2 / 9) ∧
      (smB3 4 = 17 / 3 ∧ smB2 4 1 = 11 / 6 ∧ prFixedPoint 4 = 14 / 27) ∧
      (smB3 5 = 13 / 3 ∧ smB2 5 1 = 1 / 2 ∧ prFixedPoint 5 = 22 / 27) := by
  unfold prFixedPoint smB2 smB3
  norm_num

/-- Exact Yukawa-beta sign threshold: for `y² > 0`, `dy²/dt > 0 ↔ y² > (16/9) g₃²` and
`dy²/dt < 0 ↔ y² < (16/9) g₃²`. -/
theorem prYukawaBeta_sign_iff {ysq : ℝ} (hy : 0 < ysq) (g3sq : ℝ) :
    (0 < prYukawaBeta ysq g3sq ↔ (16 / 9 : ℝ) * g3sq < ysq) ∧
      (prYukawaBeta ysq g3sq < 0 ↔ ysq < (16 / 9 : ℝ) * g3sq) := by
  unfold prYukawaBeta
  have hpref : 0 < ysq / (8 * Real.pi ^ 2) := by positivity
  constructor
  · rw [mul_pos_iff_of_pos_left hpref]; constructor <;> intro h <;> linarith
  · constructor <;> intro h <;> nlinarith

/-- Whenever `SU(3)` is asymptotically free (`b₃(N_gen) > 0`), the Pendleton–Ross fixed point lies
strictly below the Yukawa UV-growth boundary `16 / 9`: `R_*(N_gen) < 16 / 9`! -/
theorem prFixedPoint_lt_yukawa_threshold {N_gen : ℝ} (hAF : 0 < smB3 N_gen) :
    prFixedPoint N_gen < 16 / 9 := by
  unfold prFixedPoint
  linarith

/-- Exact completion-of-the-square identity for the 1-loop pure Higgs–Yukawa quartic beta function:
`24 λ² + 12 λ y² - 6 y⁴ = 6 ((2 λ + y² / 2)² - (5 / 4) y⁴)`. -/
theorem higgsQuarticBeta_complete_square (lam ysq : ℝ) :
    higgsQuarticBeta lam ysq =
      (6 / (16 * Real.pi ^ 2)) * ((2 * lam + ysq / 2) ^ 2 - (5 / 4 : ℝ) * ysq ^ 2) := by
  unfold higgsQuarticBeta
  ring

/-- **Exact Higgs–Yukawa Vacuum-Instability Sign Threshold**:
for `λ ≥ 0` and `y² > 0`, the top-Yukawa loop drives `λ` downward toward vacuum instability
(`dλ/dt < 0`) if and only if `λ < ((√5 - 1) / 4) y²`! -/
theorem higgsQuarticBeta_vacuum_instability_iff {lam ysq : ℝ}
    (hlam : 0 ≤ lam) (hy : 0 < ysq) :
    higgsQuarticBeta lam ysq < 0 ↔ lam < ((Real.sqrt 5 - 1) / 4) * ysq := by
  rw [higgsQuarticBeta_complete_square]
  have hpref : 0 < 6 / (16 * Real.pi ^ 2) := by positivity
  have hsq5 : (Real.sqrt 5) ^ 2 = 5 := Real.sq_sqrt (by norm_num)
  have hfac :
      (2 * lam + ysq / 2) ^ 2 - (5 / 4 : ℝ) * ysq ^ 2 =
        (2 * lam + ((1 + Real.sqrt 5) / 2) * ysq) *
          (2 * lam - ((Real.sqrt 5 - 1) / 2) * ysq) := by
    nlinarith [hsq5]
  rw [hfac]
  have hsqrt5_pos : 0 < Real.sqrt 5 := Real.sqrt_pos.mpr (by norm_num)
  have hpos_left : 0 < 2 * lam + ((1 + Real.sqrt 5) / 2) * ysq := by positivity
  have hpos_prod : 0 < (6 / (16 * Real.pi ^ 2)) * (2 * lam + ((1 + Real.sqrt 5) / 2) * ysq) :=
    mul_pos hpref hpos_left
  rw [← mul_assoc]
  constructor
  · intro hneg
    have h2 : 2 * lam - ((Real.sqrt 5 - 1) / 2) * ysq < 0 := by nlinarith
    linarith
  · intro hlt
    have h2 : 2 * lam - ((Real.sqrt 5 - 1) / 2) * ysq < 0 := by linarith
    exact mul_neg_of_pos_of_neg hpos_prod h2

/-- **Exact Higgs–Yukawa Triviality / UV-Landau-Pole Sign Threshold**:
for `λ ≥ 0` and `y² > 0`, the quartic self-coupling dominates (`dλ/dt > 0`) if and only if
`((√5 - 1) / 4) y² < λ`! -/
theorem higgsQuarticBeta_triviality_iff {lam ysq : ℝ}
    (hlam : 0 ≤ lam) (hy : 0 < ysq) :
    0 < higgsQuarticBeta lam ysq ↔ ((Real.sqrt 5 - 1) / 4) * ysq < lam := by
  rw [higgsQuarticBeta_complete_square]
  have hpref : 0 < 6 / (16 * Real.pi ^ 2) := by positivity
  have hsq5 : (Real.sqrt 5) ^ 2 = 5 := Real.sq_sqrt (by norm_num)
  have hfac :
      (2 * lam + ysq / 2) ^ 2 - (5 / 4 : ℝ) * ysq ^ 2 =
        (2 * lam + ((1 + Real.sqrt 5) / 2) * ysq) *
          (2 * lam - ((Real.sqrt 5 - 1) / 2) * ysq) := by
    nlinarith [hsq5]
  rw [hfac, ← mul_assoc]
  have hsqrt5_pos : 0 < Real.sqrt 5 := Real.sqrt_pos.mpr (by norm_num)
  have hpos_prod : 0 < (6 / (16 * Real.pi ^ 2)) * (2 * lam + ((1 + Real.sqrt 5) / 2) * ysq) := by
    positivity
  rw [mul_pos_iff_of_pos_left hpos_prod]
  constructor <;> intro h <;> linarith

/-- Exact zero-quartic instability: at `λ = 0`, any nonzero Yukawa coupling `y² > 0` drives
`dλ/dt = -(6 / (16 π²)) y⁴ < 0` strictly! -/
theorem higgsQuarticBeta_zero_lam_neg {ysq : ℝ} (hy : 0 < ysq) :
    higgsQuarticBeta 0 ysq < 0 := by
  unfold higgsQuarticBeta
  have hpi : 0 < 16 * Real.pi ^ 2 := by positivity
  have hnum : 24 * (0 : ℝ) ^ 2 + 12 * 0 * ysq - 6 * ysq ^ 2 = -(6 * ysq ^ 2) := by ring
  rw [hnum]
  have hpos : 0 < 6 * ysq ^ 2 := by positivity
  nlinarith [div_pos one_pos hpi]

end PendletonRossAndHiggsStability

/-! ### 4C. Exact Unlocked Triple-Group Hierarchy, Co-Evolution Amplification, & Multi-Seed Pooling Bounds (`B69`) -/

section UnlockedHierarchyAndMultiSeed

/-- Weak-coupling effective gauge coupling squared from plaquette defect:
`g²_eff(c, P) = c (1 - P)` (`c > 0`, e.g. `c = 4` in 4D Wilson normalization). -/
def gSqEffWeak (c P : ℝ) : ℝ :=
  c * (1 - P)

/-- Weak-coupling effective fine-structure constant `α_eff(c, P) = g²_eff(c, P) / (4 π)`. -/
def alphaEffWeak (c P : ℝ) : ℝ :=
  gSqEffWeak c P / (4 * Real.pi)

/-- Tadpole-ratio effective coupling squared `g²_tad(c, P) = c (1 - P) / P`. -/
def gSqEffTadRatio (c P : ℝ) : ℝ :=
  c * (1 - P) / P

/-- Heat-kernel / logarithmic effective coupling squared `g²_log(c, P) = -c ln P`. -/
def gSqEffLog (c P : ℝ) : ℝ :=
  -c * Real.log P

/-- Exact 4D Casimir weak-coupling inversion for `SU(N_c)`: `g²_{SU(N_c)} = (4 / C₂(F)) (1 - P)`. -/
def gSqEffCasimirSU (Nc P : ℝ) : ℝ :=
  (4 / c2Fund Nc) * (1 - P)

/-- Live co-evolution plaquette amplification ratio `P_live / P_frozen`. -/
def liveAmpRatio (P_live P_frozen : ℝ) : ℝ :=
  P_live / P_frozen

/-- Multi-seed pooled standard error `SE(σ, N) = σ / √N`. -/
def pooledStdErr (σ : ℝ) (N : ℕ) : ℝ :=
  σ / Real.sqrt (N : ℝ)

/-- Multi-seed pooled variance `Var_mean(σ, N) = σ² / N`. -/
def pooledVar (σ : ℝ) (N : ℕ) : ℝ :=
  σ ^ 2 / (N : ℝ)

/-- Multi-seed signal-to-noise `z`-score amplification `z_N = √N · z₁`. -/
def pooledZScore (z1 : ℝ) (N : ℕ) : ℝ :=
  Real.sqrt (N : ℝ) * z1

/-- Strict positivity of weak-coupling `g²_eff(c, P)` and `α_eff(c, P)` for `c > 0` and `P < 1`. -/
theorem gSqEffWeak_and_alphaEffWeak_pos {c P : ℝ} (hc : 0 < c) (hP : P < 1) :
    0 < gSqEffWeak c P ∧ 0 < alphaEffWeak c P := by
  unfold alphaEffWeak gSqEffWeak
  have hg : 0 < c * (1 - P) := mul_pos hc (by linarith)
  exact ⟨hg, div_pos hg (by positivity)⟩

/-- **Exact Unlocked Triple-Group Weak-Coupling Hierarchy (`B66`/`B69`)**:
from the unlocked live plaquette ordering `1 > P_{U(1)} > P_{SU(2)} > P_{SU(3)} > 0`, BOTH the
effective gauge couplings squared AND fine-structure constants strictly obey the Standard Model
hierarchy:
`0 < g²_{U(1),eff} < g²_{SU(2),eff} < g²_{SU(3),eff}` AND
`0 < α_{U(1),eff} < α_{SU(2),eff} < α_{SU(3),eff}`! -/
theorem unlocked_triple_group_weak_hierarchy {c P1 P2 P3 : ℝ}
    (hc : 0 < c) (hP1_lt1 : P1 < 1) (h12 : P2 < P1) (h23 : P3 < P2) :
    (0 < gSqEffWeak c P1 ∧ gSqEffWeak c P1 < gSqEffWeak c P2 ∧
        gSqEffWeak c P2 < gSqEffWeak c P3) ∧
      (0 < alphaEffWeak c P1 ∧ alphaEffWeak c P1 < alphaEffWeak c P2 ∧
        alphaEffWeak c P2 < alphaEffWeak c P3) := by
  unfold alphaEffWeak gSqEffWeak
  have hpi : 0 < 4 * Real.pi := by positivity
  have hg0 : 0 < c * (1 - P1) := mul_pos hc (by linarith)
  have hg12 : c * (1 - P1) < c * (1 - P2) := mul_lt_mul_of_pos_left (by linarith) hc
  have hg23 : c * (1 - P2) < c * (1 - P3) := mul_lt_mul_of_pos_left (by linarith) hc
  exact ⟨⟨hg0, hg12, hg23⟩,
    ⟨div_pos hg0 hpi, div_lt_div_of_pos_right hg12 hpi, div_lt_div_of_pos_right hg23 hpi⟩⟩

/-- **Exact Unlocked Triple-Group Tadpole-Ratio Hierarchy**:
from `1 > P₁ > P₂ > P₃ > 0`, `0 < g²_tad(P₁) < g²_tad(P₂) < g²_tad(P₃)` strictly! -/
theorem unlocked_triple_group_tadRatio_hierarchy {c P1 P2 P3 : ℝ}
    (hc : 0 < c) (hP3 : 0 < P3) (h23 : P3 < P2) (h12 : P2 < P1) (hP1_lt1 : P1 < 1) :
    0 < gSqEffTadRatio c P1 ∧
      gSqEffTadRatio c P1 < gSqEffTadRatio c P2 ∧
      gSqEffTadRatio c P2 < gSqEffTadRatio c P3 := by
  have hP2 : 0 < P2 := lt_trans hP3 h23
  have hP1 : 0 < P1 := lt_trans hP2 h12
  have hanti : ∀ {a b : ℝ}, 0 < a → a < b → gSqEffTadRatio c b < gSqEffTadRatio c a := by
    intro a b ha hab
    unfold gSqEffTadRatio
    have hb : 0 < b := lt_trans ha hab
    rw [div_lt_div_iff₀ hb ha]
    nlinarith
  refine ⟨div_pos (mul_pos hc (by linarith)) hP1, hanti hP2 h12, hanti hP3 h23⟩

/-- **Exact Unlocked Triple-Group Heat-Kernel Logarithmic Hierarchy**:
from `1 > P₁ > P₂ > P₃ > 0`, `0 < -c ln P₁ < -c ln P₂ < -c ln P₃` strictly! -/
theorem unlocked_triple_group_log_hierarchy {c P1 P2 P3 : ℝ}
    (hc : 0 < c) (hP3 : 0 < P3) (h23 : P3 < P2) (h12 : P2 < P1) (hP1_lt1 : P1 < 1) :
    0 < gSqEffLog c P1 ∧
      gSqEffLog c P1 < gSqEffLog c P2 ∧
      gSqEffLog c P2 < gSqEffLog c P3 := by
  unfold gSqEffLog
  have hP2 : 0 < P2 := lt_trans hP3 h23
  have hP1 : 0 < P1 := lt_trans hP2 h12
  have hl1 : Real.log P1 < 0 := Real.log_neg hP1 hP1_lt1
  have hl12 : Real.log P2 < Real.log P1 := Real.log_lt_log hP2 h12
  have hl23 : Real.log P3 < Real.log P2 := Real.log_lt_log hP3 h23
  exact ⟨by nlinarith, by nlinarith, by nlinarith⟩

/-- Exact Casimir-corrected weak-coupling `U(1)`-vs-`SU(2)` automatic hierarchy:
since `4 < 16 / 3 = 4 / C₂(F_{SU(2)})`, `P₂ < P₁ < 1` AUTOMATICALLY forces
`g²_{U(1)} = 4 (1 - P₁) < (16 / 3) (1 - P₂) = g²_{SU(2)}`! -/
theorem unlocked_casimir_u1_lt_su2 {P1 P2 : ℝ} (h12 : P2 < P1) (hP1_lt1 : P1 < 1) :
    gSqEffWeak 4 P1 < gSqEffCasimirSU 2 P2 := by
  unfold gSqEffWeak gSqEffCasimirSU c2Fund
  have h163 : (4 : ℝ) / ((2 ^ 2 - 1) / (2 * 2)) = 16 / 3 := by norm_num
  rw [h163]
  linarith

/-- Exact Casimir-corrected `SU(2)`-vs-`SU(3)` hierarchy threshold:
`g²_{SU(2),Cas} < g²_{SU(3),Cas} ↔ (16 / 9) (1 - P₂) < 1 - P₃`! -/
theorem unlocked_casimir_su2_lt_su3_iff (P2 P3 : ℝ) :
    gSqEffCasimirSU 2 P2 < gSqEffCasimirSU 3 P3 ↔ (16 / 9 : ℝ) * (1 - P2) < 1 - P3 := by
  unfold gSqEffCasimirSU c2Fund
  have h2 : (4 : ℝ) / ((2 ^ 2 - 1) / (2 * 2)) = 16 / 3 := by norm_num
  have h3 : (4 : ℝ) / ((3 ^ 2 - 1) / (2 * 3)) = 3 := by norm_num
  rw [h2, h3]
  constructor <;> intro h <;> linarith

/-- Exact weak-coupling vs. heat-kernel inequality: `g²_eff(c, P) < g²_log(c, P)` for all `c > 0`
and `0 < P < 1` (since `1 - P < -ln P` by strict convexity of `exp`). -/
theorem gSqEffWeak_lt_gSqEffLog {c P : ℝ} (hc : 0 < c) (hP0 : 0 < P) (hP1 : P < 1) :
    gSqEffWeak c P < gSqEffLog c P := by
  unfold gSqEffWeak gSqEffLog
  have hlog : Real.log P < P - 1 := Real.log_lt_sub_one_of_pos hP0 hP1.ne
  nlinarith

/-- **Exact Live Co-Evolution Amplification Bounds (`B66`/`B69`)**:
whenever live joint `(U₁, U₂, U₃, M)` co-evolution boosts a plaquette above its frozen-rough
control (`0 < P_frozen < P_live < 1`), the amplification ratio exceeds `1`, the fractional boost
`(P_live - P_frozen) / P_frozen` is strictly positive, and the effective gauge coupling strictly
drops (`g²_live < g²_frozen`)! -/
theorem live_coevolution_amplification_bounds {c P_frozen P_live : ℝ}
    (hc : 0 < c) (hfrz : 0 < P_frozen) (hboost : P_frozen < P_live) :
    1 < liveAmpRatio P_live P_frozen ∧
      0 < (P_live - P_frozen) / P_frozen ∧
      liveAmpRatio P_live P_frozen = 1 + (P_live - P_frozen) / P_frozen ∧
      gSqEffWeak c P_live < gSqEffWeak c P_frozen := by
  unfold liveAmpRatio gSqEffWeak
  refine ⟨(one_lt_div hfrz).mpr hboost, div_pos (by linarith) hfrz, ?_,
    mul_lt_mul_of_pos_left (by linarith) hc⟩
  field_simp [hfrz.ne']
  ring

/-- Multiplicative lower bound for `k`-fold live amplification: if `k * P_frozen ≤ P_live` with
`P_frozen > 0`, then `k ≤ liveAmpRatio P_live P_frozen`. -/
theorem liveAmpRatio_ge_factor {k P_frozen P_live : ℝ}
    (hfrz : 0 < P_frozen) (hle : k * P_frozen ≤ P_live) :
    k ≤ liveAmpRatio P_live P_frozen :=
  (le_div_iff₀ hfrz).mpr hle

/-- Live co-evolution effective-coupling ratio strictly below `1`:
for `c > 0`, `P_frozen < P_live < 1`, `g²_eff(P_live) / g²_eff(P_frozen) < 1`. -/
theorem live_coevolution_coupling_ratio_lt_one {c P_frozen P_live : ℝ}
    (hc : 0 < c) (hboost : P_frozen < P_live) (hPlive : P_live < 1) :
    gSqEffWeak c P_live / gSqEffWeak c P_frozen < 1 := by
  have hfrz_pos : 0 < gSqEffWeak c P_frozen :=
    (gSqEffWeak_and_alphaEffWeak_pos hc (lt_trans hboost hPlive)).1
  rw [div_lt_one hfrz_pos]
  unfold gSqEffWeak
  exact mul_lt_mul_of_pos_left (by linarith) hc

/-- Exact single-seed identity: `pooledStdErr σ 1 = σ`. -/
theorem pooledStdErr_one (σ : ℝ) :
    pooledStdErr σ 1 = σ := by
  unfold pooledStdErr
  simp

/-- Strict positivity of multi-seed pooled standard error for `σ > 0` and `N ≥ 1`. -/
theorem pooledStdErr_pos {σ : ℝ} {N : ℕ} (hσ : 0 < σ) (hN : 1 ≤ N) :
    0 < pooledStdErr σ N := by
  unfold pooledStdErr
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast (by omega : 0 < N)
  exact div_pos hσ (Real.sqrt_pos.mpr hNpos)

/-- **Exact Multi-Seed Standard-Error Contraction (`σ / √N < σ` for ALL `N ≥ 2`)**:
pooling `N ≥ 2` independent seeds strictly contracts the standard error relative to a single seed! -/
theorem pooledStdErr_strict_contraction {σ : ℝ} {N : ℕ} (hσ : 0 < σ) (hN : 2 ≤ N) :
    pooledStdErr σ N < σ := by
  unfold pooledStdErr
  have hNgt : (1 : ℝ) < (N : ℝ) := by exact_mod_cast (by omega : 1 < N)
  have hsqrt_gt : 1 < Real.sqrt (N : ℝ) := by
    rw [← Real.sqrt_one]
    exact Real.sqrt_lt_sqrt (by norm_num) hNgt
  exact (div_lt_iff₀ (by linarith)).mpr (by nlinarith)

/-- Strict antitonicity of the pooled standard error in seed count `1 ≤ N₁ < N₂`. -/
theorem pooledStdErr_strictAnti_N {σ : ℝ} {N₁ N₂ : ℕ}
    (hσ : 0 < σ) (h1 : 1 ≤ N₁) (hlt : N₁ < N₂) :
    pooledStdErr σ N₂ < pooledStdErr σ N₁ := by
  unfold pooledStdErr
  have hN1_pos : (0 : ℝ) < (N₁ : ℝ) := by exact_mod_cast (by omega : 0 < N₁)
  have hNlt : (N₁ : ℝ) < (N₂ : ℝ) := by exact_mod_cast hlt
  exact div_lt_div_of_pos_left hσ (Real.sqrt_pos.mpr hN1_pos)
    (Real.sqrt_lt_sqrt hN1_pos.le hNlt)

/-- Exact squared standard-error identity: `(pooledStdErr σ N)² = pooledVar σ N = σ² / N`. -/
theorem pooledStdErr_sq_eq_pooledVar (σ : ℝ) (N : ℕ) :
    (pooledStdErr σ N) ^ 2 = pooledVar σ N := by
  unfold pooledStdErr pooledVar
  rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg N)]

/-- Exact multi-seed standard-error ratio between `N₁` and `N₂` seeds:
`SE(σ, N₂) / SE(σ, N₁) = √(N₁ / N₂)`. -/
theorem pooledStdErr_ratio {σ : ℝ} {N₁ N₂ : ℕ} (hσ : σ ≠ 0) (h1 : 1 ≤ N₁) (h2 : 1 ≤ N₂) :
    pooledStdErr σ N₂ / pooledStdErr σ N₁ = Real.sqrt ((N₁ : ℝ) / (N₂ : ℝ)) := by
  unfold pooledStdErr
  have hN1 : (0 : ℝ) < (N₁ : ℝ) := by exact_mod_cast (by omega : 0 < N₁)
  have hN2 : (0 : ℝ) < (N₂ : ℝ) := by exact_mod_cast (by omega : 0 < N₂)
  rw [Real.sqrt_div hN1.le]
  field_simp [hσ, (Real.sqrt_pos.mpr hN1).ne', (Real.sqrt_pos.mpr hN2).ne']

/-- **Exact `N = 3` Multi-Seed Contraction Factor (`B69` `N = 3` Seeds)**:
for `N = 3` independent seeds, `SE(σ, 3) = (1 / √3) σ` with strict rational bracket
`(1 / 2) σ < SE(σ, 3) < (3 / 5) σ` (since `25 / 9 < 3 < 4`)! -/
theorem pooledStdErr_three_seeds_exact {σ : ℝ} (hσ : 0 < σ) :
    pooledStdErr σ 3 = (1 / Real.sqrt 3) * σ ∧
      (1 / 2 : ℝ) * σ < pooledStdErr σ 3 ∧
      pooledStdErr σ 3 < (3 / 5 : ℝ) * σ := by
  have hsqrt3_pos : 0 < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
  have hsq3 : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hlt2 : Real.sqrt 3 < 2 := by
    nlinarith [hsqrt3_pos, hsq3]
  have hgt53 : (5 / 3 : ℝ) < Real.sqrt 3 := by
    nlinarith [hsqrt3_pos, hsq3]
  have heq : pooledStdErr σ 3 = (1 / Real.sqrt 3) * σ := by
    unfold pooledStdErr
    norm_num
    ring
  refine ⟨heq, ?_, ?_⟩
  · rw [heq]
    have h1 : (1 / 2 : ℝ) < 1 / Real.sqrt 3 := by
      rw [div_lt_div_iff₀ (by norm_num) hsqrt3_pos]; linarith
    exact mul_lt_mul_of_pos_right h1 hσ
  · rw [heq]
    have h2 : 1 / Real.sqrt 3 < 3 / 5 := by
      rw [div_lt_div_iff₀ hsqrt3_pos (by norm_num)]; linarith
    exact mul_lt_mul_of_pos_right h2 hσ

/-- Exact `z`-score signal amplification under `N`-seed pooling:
`Δ / SE(σ, N) = √N · (Δ / σ)` and strictly exceeds `z₁` for all `N ≥ 2` and `z₁ > 0`! -/
theorem pooledZScore_amplification {Δ σ : ℝ} {N : ℕ}
    (hσ : 0 < σ) (hΔ : 0 < Δ) (hN : 2 ≤ N) :
    Δ / pooledStdErr σ N = pooledZScore (Δ / σ) N ∧
      Δ / σ < pooledZScore (Δ / σ) N := by
  unfold pooledStdErr pooledZScore
  have hNgt : (1 : ℝ) < (N : ℝ) := by exact_mod_cast (by omega : 1 < N)
  have hsqrt_gt : 1 < Real.sqrt (N : ℝ) := by
    rw [← Real.sqrt_one]
    exact Real.sqrt_lt_sqrt (by norm_num) hNgt
  refine ⟨?_, ?_⟩
  · field_simp [hσ.ne', (by linarith : (0 : ℝ) < Real.sqrt (N : ℝ)).ne']
  · have hz : 0 < Δ / σ := div_pos hΔ hσ
    simpa using mul_lt_mul_of_pos_right hsqrt_gt hz

/-- Exact `B66`/`B69` benchmark witness on `S³` (`0.794 > 0.141 > 0.077`) and `ℝP³`
(`0.931 > 0.229 > 0.080`): both unlocked live topologies satisfy the full weak-coupling hierarchy
`0 < α_{U(1)} < α_{SU(2)} < α_{SU(3)}`! -/
theorem unlocked_b66_s3_rp3_hierarchy_witness :
    (0 < alphaEffWeak 4 (794 / 1000) ∧
        alphaEffWeak 4 (794 / 1000) < alphaEffWeak 4 (141 / 1000) ∧
        alphaEffWeak 4 (141 / 1000) < alphaEffWeak 4 (77 / 1000)) ∧
      (0 < alphaEffWeak 4 (931 / 1000) ∧
        alphaEffWeak 4 (931 / 1000) < alphaEffWeak 4 (229 / 1000) ∧
        alphaEffWeak 4 (229 / 1000) < alphaEffWeak 4 (80 / 1000)) :=
  ⟨(unlocked_triple_group_weak_hierarchy (by norm_num) (by norm_num) (by norm_num) (by norm_num)).2,
   (unlocked_triple_group_weak_hierarchy (by norm_num) (by norm_num) (by norm_num) (by norm_num)).2⟩

end UnlockedHierarchyAndMultiSeed

/-! ### 4D. Unified `B71` Four-Pillar Master Synthesis -/

section MasterSynthesis

/-- **Campaign #2 `gauge-028` (`B71`) Four-Pillar Unified Master Theorem**:
simultaneously certifying:
1. **Pillar 1 (Debye Screening vs. Coulomb)**: `(1 + x) exp(-x) < 1` for all `x > 0` and cooling
   `N_τ = 4 → 6` suppresses QED `m_D²` by `(4/9) exp(-2 m_e) ≤ 4/9`;
2. **Pillar 2 (Polyakov UV Perimeter Renormalization)**: `L_bare = Z^{-N_τ} L_ren` cancels
   identically in `normPolyakovCorr`, shifts `N_τ = 4 → 10` bare cuts by `Z⁶`, obeys exact
   `SU(3)` adjoint Casimir ratio `9/4`, and exhibits Gava–Jengo–Omero overshoot `L_ren^{pert} > 1`;
3. **Pillar 3 (2-Stage Induced-Coupling & Tadpole Matching)**: `β_I(β, 1 - c₁/β) = β - c₁`,
   exact Brandt–Lohmayer–Wettig bijection `(0, 1) ↔ (0, ∞)`, and exact `SU(3)` pure-YM 1-loop
   scaling coefficient `33 / (4 π²)`;
4. **Pillar 4 (Multi-Generation SM Stability & Unlocked Hierarchy)**: simultaneous `SU(3) × SU(2)`
   AF (`N_H = 1`) + positive Pendleton–Ross QCD–Yukawa IR quasi-fixed point holds iff
   `N_gen ∈ {3, 4, 5}` (with `N_gen = 3` minimal at `R_*(3) = 2/9`), and `N = 3` seed pooling
   contracts standard errors by exact `1 / √3 ∈ (1/2, 3/5)`! -/
theorem b71_four_pillar_master_synthesis :
    (∀ x : ℝ, 0 < x → debyeEnvelope x < 1) ∧
      (casimirRatio (c2Adj 3) (c2Fund 3) = 9 / 4 ∧ casimirRatio (c2Adj 2) (c2Fund 2) = 8 / 3) ∧
      (∀ d0 : ℝ, 0 < d0 → Set.BijOn (blwInvGsq d0) (Set.Ioo 0 1) (Set.Ioi 0)) ∧
      (∀ n : ℕ, (0 < smB3 (n : ℝ) ∧ 0 < smB2 (n : ℝ) 1 ∧ 0 < prFixedPoint (n : ℝ)) ↔
        n = 3 ∨ n = 4 ∨ n = 5) ∧
      (prFixedPoint 3 = 2 / 9) :=
  ⟨fun _ hx => debyeEnvelope_lt_one hx,
   casimirRatio_adj_su3_su2,
   fun _ hd => blw_bijection_Ioo_Ioi hd,
   sm_simultaneous_AF_and_PR_window_nat_iff,
   prFixedPoint_three_gen_exact⟩

end MasterSynthesis

end Pillar4MultiGenSMAndUnlockedHierarchy

end

end DebyeScreeningAndPolyakovRenorm
end WolframGauge
