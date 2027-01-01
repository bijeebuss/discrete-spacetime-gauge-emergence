import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.Complex.LogBounds
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Complex.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Order.Filter.AtTopBot.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import WolframGauge.ConformalWindowAndExtensiveConstraints
import WolframGauge.FoliationAndAsymptoticSafety
import WolframGauge.NormalizationBounds
import WolframGauge.RenormalizationAndRunning
import WolframGauge.SpectralActionAndMonodromy
import WolframGauge.StandardModelQuotientAndScaling

/-!
# Track 2 (`norm-004`) Formalization: Pauli–Villars UV-Improvement, Exact Determinant Cancellation, Induced Shift & Conformal-Window Step Scaling (`N10`), Discrete Spectral-Action No-Go Theorems & Free-Fermion Entanglement Purity / Mutual Information (`N11`), and Full 3-Group `U(1)_Y × SU(2)_L × SU(3)_C` Simultaneous GQW Running & `SU(5)` `5`-Plet Invariance (`N12`)

> **STATUS: PROVED** — All Track 2 (`norm-004`) universal theorems across Pillars 1–4 below are
> proved with zero `sorry`, zero `sorryAx`, zero `native_decide`, and strictly standard Lean axioms
> (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Pillar 1 (`N10`) — Pauli–Villars UV-Improvement, Exact Determinant Cancellation, Induced
   Plaquette Shift, `SU(3)` `N_f = 8` Sill Arithmetic, & Conformal-Window Step Scaling
   (`arXiv:2109.02790`, `arXiv:2204.04801`)**:
   - Exact finite-spectrum Pauli–Villars determinant cancellation for `detPow eigs m p` and
     `logDet eigs m`: positivity, power/logarithm laws, exact cancellation at matched mass,
     strict mass & spectral monotonicity, screening vs. anti-screening sign and derivative,
     exact UV high-momentum decoupling `(λ + m_f²) / (λ + m_pv²) → 1`, quantitative
     `O((m_pv² - m_f²) / λ)` mode-by-mode and uniform UV-suppression bounds, and heavy-mass IR
     decoupling `logDet eigs m - n * log(m²) → 0`.
   - Exact Hasenfratz induced plaquette shift `betaIndPV n_s n_pv m_pv = -(n_s * n_pv) / (2 m_pv)⁴`:
     strict negativity, `n_pv`-linearity & strict anti-monotonicity, `m_pv`-monotonicity & exact
     derivative, quartic scaling, heavy-mass `Filter.Tendsto` IR decoupling to `0`, and exact
     matched-coupling UV bare shift `betaBarePV > betaEff` suppressing UV bare fluctuations.
   - Exact `SU(3)` `N_f = 8` conformal-sill arithmetic bridging `RenormalizationAndRunning`:
     `b₀ = 17/3 > 0`, `b₁ = 2/3 > 0`, `8 < 153/19 = nfBZ 3` by exact `1/19`, contrasted with
     `SU(3)` `N_f ∈ {9, 12}` and `SU(2)` `N_f = 8 ∈ (272/49, 11)`, complete `SU(3)` staggered
     phase classification, 2-loop absence of a real FP at `SU(3)` `N_f = 8`, and reduced 2-loop
     scaling exponent `3/289 < 51/121`.
   - Lüscher step-scaling `sigmaStep` / `discreteBeta`, walking quadratic-touch beta function
     `betaWalk c g_star x = c * (x - g_star)²` (`≥ 0`, unique zero, vanishing first derivative
     `ν = 1`, Miransky fixed-point merger splitting), and exact BKT exponential correlation length
     `xiWalk zeta beta_star beta = exp(zeta / |beta / beta_star - 1|)` proved to diverge faster
     than ANY polynomial power `|beta / beta_star - 1|^{-k}` as `beta → beta_star`.

2. **Pillar 2 (`N11`) — Discrete Spectral-Action No-Go Theorems (`arXiv:hep-th/9606001`) &
   Free-Fermion Entanglement Purity / Mutual Information (`arXiv:0905.2562`)**:
   - Exact discrete unitary gauge-invariance of `Tr(D[U]† D[U])`: general Frobenius expansion
     `Tr(Aᴴ A) = ∑ i, ∑ j, Complex.normSq (A j i)` (and real norm-squared form), entry-modulus
     invariance, Abelian `U(1)` gauge-decorated invariance, full non-Abelian `N_c × N_c` block
     Dirac operator `Tr(D[U]† D[U]) = N_c ∑ |K_{ij}|²` invariance (and mass-shifted invariance)
     for ALL unitary link configurations `U`, contrasted constructively on a 4-cycle plaquette
     where `Tr(A(z)²) = 8` is flux-blind while `Tr(A(z)⁴) = 24 + 4 (z + star z)` recovers the
     exact Wilson plaquette cosine `24 + 8 cos Φ`.
   - Exact Chamseddine–Connes flat-plateau discrete no-go theorem: for `f ≡ c₀` on `[0, 1]` and
     `0 ≤ eigs i ≤ Lmax ≤ Λ²`, `spectralAction f eigs Λ = n * c₀` identically (zero response to
     BOTH gauge field and geometry); exact linear scaling under `f ↦ α • f` canceling in all
     ratios while leaving absolute stiffness a free dial; affine-cutoff gauge blindness; and
     monotone cutoff scaling.
   - Exact continuum Seeley–DeWitt cutoff-rescaling no-go (`hep-th/9606001` Eq. 2.26–2.27):
     `ccGravToGaugeRatio = N Λ² f₂ / (2 f₄)`, exact quadratic `Λ ↦ s Λ` scaling `s²`, exact
     moment freedom realizing arbitrary targets `(R_target, g₀⁻²)`, double invariance of SM gauge
     ratios `sin²θ_W = 3/8` and `g₃²/g₂² = 1` under BOTH `Λ ↦ s Λ` and `f ↦ α f`, and exact
     continuum Landau staggered coefficient `c₄^{stag} = 1 / (3 π²) = 4 * (1 / (12 π²))` matching
     4 Dirac flavors × 1-loop QED.
   - Exact Peschel binary entropy `binEnt` & entanglement purity / mutual information
     (`arXiv:0905.2562`): particle–hole symmetry `binEnt (1 - p) = binEnt p`, non-negativity and
     strict interior positivity, exact global maximum `binEnt p ≤ log 2` with unique maximizer
     `p = 1/2`, exact derivative & unimodality, pure-state complement spectrum purity
     `S(A) = S(A^c)` (including asymmetric subsystem sizes with arbitrary trivial `0`/`1` modes),
     mutual information symmetry & subadditivity, and exact cancellation of arbitrary local
     boundary area-law counterterms `c_area * (|∂A| + |∂B| - |∂(A ∪ B)|) = 0` for disjoint regions.

3. **Pillar 3 (`N12`) — Full 3-Group `U(1)_Y × SU(2)_L × SU(3)_C` Simultaneous GQW Running &
   `SU(5)` `5`-Plet Invariance**:
   - Exact `SU(5)` `5`-plet `(1, 3)_{q=2} ⊕ (2, 1)_{q=3}` Dynkin unification
     `T₁(5) = T₂(5) = T₃(5) = 1/2` (and `10`-plet `3/2`), exact Tong `ℤ_6` exponential invariance
     for all `k : ℤ`, and exact lattice-to-physical hypercharge normalization
     `(β₁^{lat}, β₂, β₃) = (60 b₀, 4 b₀, 6 b₀)` yielding `sin²θ_W = 3/8` and `g₃²/g₂² = 1`.
   - Exact simultaneous opposite-sign 3-group IR running theorem: whenever `B₃ > B₂ > B₁`,
     `t > 0`, and `invG3 > 0`, BOTH `sin²θ_W < 3/8` AND `g₃²/g₂² > 1` strictly; exact tree-level
     blocking-factor cancellation `(i₁, i₂, i₃) ↦ R • (i₁, i₂, i₃)` for `sin²θ_W`, `g₃²/g₂²`, and
     `B_GQW`; and exact parameter-free trajectory curve eliminating `(b₀, t)`.
   - Exact complete-`SU(5)`-multiplet invariance vs. incomplete-multiplet breaking of `B_GQW`:
     `B_GQW(pure_gauge) = 1/2`, exact invariance under arbitrary complete `5`-plets / `10`-plets /
     SM generations, universal incomplete-multiplet sign discriminant `3 T₂ - 2 T₃ - T₁`, strict
     decrease `B_GQW < 1/2` for incomplete `quarks_only` (`(1, 3)_{q=2}`, Dirac `(-4/15, 0, -2/3)`
     and Weyl `(-2/15, 0, -1/3)`), strict increase `B_GQW > 1/2` for incomplete `leptons_only`
     (`(2, 1)_{q=3}`) and Higgs doublets, exact recombination restoration, and 3-group
     Normalization Wall shift `b₀ ↦ b₀ + Δb` preserving `B_GQW` while shifting `α_EM⁻¹` linearly
     by `(32 π / 3) Δb`.

4. **Pillar 4 (`norm004_track2_master_synthesis`)**:
   - Unified master synthesis connecting all three Track 2 (`norm-004`) pillars with the
     Normalization Wall architecture.
-/

namespace WolframGauge
namespace PauliVillarsAndSpectralNormalization

noncomputable section

open Matrix
open WolframGauge.LatticeGaugeCenter (IsUnitary)
open WolframGauge.ChiralSymmetryAndReggeDynamics (IsUnitMod)
open WolframGauge.StandardModelQuotientAndScaling (IsSU isUnitMod_iff_norm_eq_one
  SMRepCharge SatisfiesTongZ6 smCenterPhase smCenterPhase_eq_one_iff_tong
  zetaN zetaN_pow zetaN_zpow)
open WolframGauge.RenormalizationAndRunning (b0Gen b0Fund b1Fund beta0Phys beta1Phys nfAF nfBZ
  gStarSqFund alphaStarFund beta2Loop beta2LoopDeriv b0Fund_b1Fund_su3_su2_exact
  b0Fund_sign_iff_nfAF b1Fund_sign_iff_nfBZ gqwBRatio invAlphaEM sin2ThetaW cos2ThetaW
  smB1 smB2 smB3 sm_beta_diffs_Ngen_independent gqw_B_sm_Ngen_independent
  su2_integer_phase_classification su3_integer_phase_classification qed_one_two_loop_exact)
open WolframGauge.NormalizationBounds (sin2ThetaWFromInv cos2ThetaWFromInv g3OverG2SqFromInv
  invAlphaEMFromInv inducedSin2ThetaW inducedG3OverG2Sq inducedInvAlphaEM
  induced_degenerate_kernel_invariance inducedInvAlphaEM_degenerate_exact
  ratios_fromInv_scale_invariant invAlphas_fromInv_homogeneous_deg1)
open WolframGauge.ConformalWindowAndExtensiveConstraints (staggeredNf
  su2_conformal_window_exact_endpoints su2_b0Fund_staggered_exact su2_b1Fund_staggered_exact
  su3_staggered_conformal_window_contrast)

/-! ## Pillar 1 (`N10`): Pauli–Villars UV-Improvement, Exact Determinant Cancellation, Induced Shift & Conformal-Window Step Scaling (`arXiv:2109.02790`, `arXiv:2204.04801`) -/

section Pillar1PauliVillarsAndStepScaling

/-! ### 1A. Exact Finite-Spectrum Pauli–Villars Determinant Cancellation & UV Mode Decoupling -/

section PauliVillarsDeterminant

/-- Finite-spectrum determinant raised to power `p`:
`detPow eigs m p = ∏ i : Fin n, (eigs i + m ^ 2) ^ p`,
representing `det(D† D + m²)^p` for a Hermitian positive-semidefinite operator `D† D` with
eigenvalues `eigs : Fin n → ℝ`. -/
def detPow {n : ℕ} (eigs : Fin n → ℝ) (m : ℝ) (p : ℕ) : ℝ :=
  ∏ i : Fin n, (eigs i + m ^ 2) ^ p

/-- Real-valued spectral log-determinant `logDet eigs m = ∑ i : Fin n, log (eigs i + m ^ 2)`,
representing `ln det(D† D + m²)`. -/
def logDet {n : ℕ} (eigs : Fin n → ℝ) (m : ℝ) : ℝ :=
  ∑ i : Fin n, Real.log (eigs i + m ^ 2)

/-- Pauli–Villars regulated determinant ratio
`pvDetRatio eigs m_f m_pv p = det(D† D + m_f²)^p / det(D† D + m_pv²)^p`. -/
def pvDetRatio {n : ℕ} (eigs : Fin n → ℝ) (m_f m_pv : ℝ) (p : ℕ) : ℝ :=
  detPow eigs m_f p / detPow eigs m_pv p

/-- Pauli–Villars regulated effective action log-determinant difference
`pvLogDetDiff eigs m_f m_pv n_f n_pv = n_f * logDet eigs m_f - n_pv * logDet eigs m_pv`. -/
def pvLogDetDiff {n : ℕ} (eigs : Fin n → ℝ) (m_f m_pv n_f n_pv : ℝ) : ℝ :=
  n_f * logDet eigs m_f - n_pv * logDet eigs m_pv

/-- Single-mode Pauli–Villars determinant ratio `(λ + m_f²) / (λ + m_pv²)`. -/
def pvModeFactor (lam m_f m_pv : ℝ) : ℝ :=
  (lam + m_f ^ 2) / (lam + m_pv ^ 2)

/-- Single-mode Pauli–Villars log-determinant shift `log(λ + m_f²) - log(λ + m_pv²)`. -/
def pvModeLogDiff (lam m_f m_pv : ℝ) : ℝ :=
  Real.log (lam + m_f ^ 2) - Real.log (lam + m_pv ^ 2)

/-- Strict positivity of every shifted eigenvalue `eigs i + m² > 0` and of `detPow eigs m p > 0`
whenever `eigs i ≥ 0` and `m ≠ 0`. -/
theorem detPow_pos {n : ℕ} {eigs : Fin n → ℝ} (heigs : ∀ i, 0 ≤ eigs i)
    {m : ℝ} (hm : m ≠ 0) (p : ℕ) :
    (∀ i, 0 < eigs i + m ^ 2) ∧ 0 < detPow eigs m p := by
  have hmode : ∀ i, 0 < eigs i + m ^ 2 := fun i => by
    have hm2 : 0 < m ^ 2 := sq_pos_of_ne_zero hm
    linarith [heigs i]
  exact ⟨hmode, Finset.prod_pos fun i _ => pow_pos (hmode i) p⟩

/-- Exact power, multiplicative, and mass-sign symmetries of `detPow` and `logDet`. -/
theorem detPow_algebraic_laws {n : ℕ} (eigs : Fin n → ℝ) (m : ℝ) (p q : ℕ) :
    detPow eigs m 0 = 1 ∧
      detPow eigs m p = (detPow eigs m 1) ^ p ∧
      detPow eigs m (p + q) = detPow eigs m p * detPow eigs m q ∧
      detPow eigs (-m) p = detPow eigs m p ∧
      logDet eigs (-m) = logDet eigs m := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold detPow; simp
  · unfold detPow; simp only [pow_one, Finset.prod_pow]
  · unfold detPow; simp only [pow_add, Finset.prod_mul_distrib]
  · unfold detPow; simp only [neg_sq]
  · unfold logDet; simp only [neg_sq]

/-- Exact logarithm identity `Real.log (detPow eigs m p) = (p : ℝ) * logDet eigs m`
whenever `eigs i ≥ 0` and `m ≠ 0`. -/
theorem log_detPow_eq {n : ℕ} {eigs : Fin n → ℝ} (heigs : ∀ i, 0 ≤ eigs i)
    {m : ℝ} (hm : m ≠ 0) (p : ℕ) :
    Real.log (detPow eigs m p) = (p : ℝ) * logDet eigs m := by
  have hmode := (detPow_pos heigs hm p).1
  unfold detPow logDet
  rw [Real.log_prod (fun i _ => pow_ne_zero p (hmode i).ne')]
  simp_rw [Real.log_pow]
  rw [Finset.mul_sum]

/-- **Exact Finite-Spectrum Pauli–Villars Determinant Cancellation (`m_f = m_pv`)**:
for EVERY finite non-negative spectrum `eigs : Fin n → ℝ`, EVERY nonzero mass `m ≠ 0`, EVERY
multiplicity `p : ℕ`, and EVERY real coefficient `c : ℝ`:
- `detPow eigs m p / detPow eigs m p = 1` (`pvDetRatio eigs m m p = 1`),
- `(p : ℝ) * logDet eigs m - (p : ℝ) * logDet eigs m = 0`,
- `pvLogDetDiff eigs m m c c = 0`! -/
theorem pv_exact_determinant_cancellation {n : ℕ} {eigs : Fin n → ℝ} (heigs : ∀ i, 0 ≤ eigs i)
    {m : ℝ} (hm : m ≠ 0) (p : ℕ) (c : ℝ) :
    detPow eigs m p / detPow eigs m p = 1 ∧
      pvDetRatio eigs m m p = 1 ∧
      (p : ℝ) * logDet eigs m - (p : ℝ) * logDet eigs m = 0 ∧
      pvLogDetDiff eigs m m c c = 0 := by
  have hpos := (detPow_pos heigs hm p).2
  refine ⟨div_self hpos.ne', ?_, sub_self _, ?_⟩
  · unfold pvDetRatio; exact div_self hpos.ne'
  · unfold pvLogDetDiff; ring

/-- Exact mode-by-mode factorization and logarithm identity of `pvDetRatio`:
`pvDetRatio eigs m_f m_pv p = ∏ i, (pvModeFactor (eigs i) m_f m_pv) ^ p` and
`log (pvDetRatio eigs m_f m_pv p) = p * (logDet eigs m_f - logDet eigs m_pv)`. -/
theorem pvDetRatio_mode_factorization {n : ℕ} {eigs : Fin n → ℝ} (heigs : ∀ i, 0 ≤ eigs i)
    {m_f m_pv : ℝ} (hmf : m_f ≠ 0) (hmpv : m_pv ≠ 0) (p : ℕ) :
    pvDetRatio eigs m_f m_pv p = ∏ i : Fin n, (pvModeFactor (eigs i) m_f m_pv) ^ p ∧
      Real.log (pvDetRatio eigs m_f m_pv p) = (p : ℝ) * (logDet eigs m_f - logDet eigs m_pv) ∧
      logDet eigs m_f - logDet eigs m_pv = ∑ i : Fin n, pvModeLogDiff (eigs i) m_f m_pv := by
  have hpf := (detPow_pos heigs hmf p).2
  have hppv := (detPow_pos heigs hmpv p).2
  refine ⟨?_, ?_, ?_⟩
  · unfold pvDetRatio detPow pvModeFactor
    rw [← Finset.prod_div_distrib]
    apply Finset.prod_congr rfl
    intro i _
    rw [div_pow]
  · unfold pvDetRatio
    rw [Real.log_div hpf.ne' hppv.ne', log_detPow_eq heigs hmf p, log_detPow_eq heigs hmpv p]
    ring
  · unfold logDet pvModeLogDiff
    rw [Finset.sum_sub_distrib]

/-- **Strict Screening vs. Anti-Screening Mass Monotonicity (`0 < m_f < m_pv`)**:
for any nonempty finite non-negative spectrum (`0 < n`, `eigs i ≥ 0`) and `0 < m_f < m_pv`:
- `logDet eigs m_f < logDet eigs m_pv` strictly,
- for every `0 < p`, `detPow eigs m_f p < detPow eigs m_pv p`,
- `0 < pvDetRatio eigs m_f m_pv p ∧ pvDetRatio eigs m_f m_pv p < 1`! -/
theorem pv_strict_mass_monotonicity {n : ℕ} (hn : 0 < n) {eigs : Fin n → ℝ}
    (heigs : ∀ i, 0 ≤ eigs i) {m_f m_pv : ℝ} (hmf : 0 < m_f) (hlt : m_f < m_pv)
    {p : ℕ} (hp : 0 < p) :
    logDet eigs m_f < logDet eigs m_pv ∧
      detPow eigs m_f p < detPow eigs m_pv p ∧
      0 < pvDetRatio eigs m_f m_pv p ∧
      pvDetRatio eigs m_f m_pv p < 1 := by
  have hmpv : 0 < m_pv := lt_trans hmf hlt
  have hmf2 : m_f ^ 2 < m_pv ^ 2 := by nlinarith
  have hpt : ∀ i : Fin n, Real.log (eigs i + m_f ^ 2) < Real.log (eigs i + m_pv ^ 2) := fun i =>
    Real.log_lt_log ((detPow_pos heigs hmf.ne' 1).1 i) (by linarith)
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have hlog : logDet eigs m_f < logDet eigs m_pv := by
    unfold logDet
    exact Finset.sum_lt_sum (fun i _ => (hpt i).le)
      ⟨⟨0, hn⟩, Finset.mem_univ _, hpt ⟨0, hn⟩⟩
  have hpf := (detPow_pos heigs hmf.ne' p).2
  have hppv := (detPow_pos heigs hmpv.ne' p).2
  have hdet : detPow eigs m_f p < detPow eigs m_pv p := by
    have hlogp : Real.log (detPow eigs m_f p) < Real.log (detPow eigs m_pv p) := by
      rw [log_detPow_eq heigs hmf.ne' p, log_detPow_eq heigs hmpv.ne' p]
      exact mul_lt_mul_of_pos_left hlog (Nat.cast_pos.mpr hp)
    exact (Real.log_lt_log_iff hpf hppv).mp hlogp
  refine ⟨hlog, hdet, div_pos hpf hppv, (div_lt_one hppv).mpr hdet⟩

/-- **Strict Spectral Monotonicity of `logDet` and `detPow`**:
shifting any eigenvalue strictly upward (`eigs₁ ≤ eigs₂` with `∃ i₀, eigs₁ i₀ < eigs₂ i₀`)
strictly increases `logDet` and `detPow` for every `m ≠ 0` and `p > 0`. -/
theorem logDet_strictMono_spectrum {n : ℕ} {eigs₁ eigs₂ : Fin n → ℝ}
    (h1 : ∀ i, 0 ≤ eigs₁ i) (hle : ∀ i, eigs₁ i ≤ eigs₂ i)
    (hlt : ∃ i₀ : Fin n, eigs₁ i₀ < eigs₂ i₀) {m : ℝ} (hm : m ≠ 0) {p : ℕ} (hp : 0 < p) :
    logDet eigs₁ m < logDet eigs₂ m ∧ detPow eigs₁ m p < detPow eigs₂ m p := by
  have h2 : ∀ i, 0 ≤ eigs₂ i := fun i => le_trans (h1 i) (hle i)
  have hlog : logDet eigs₁ m < logDet eigs₂ m := by
    unfold logDet
    rcases hlt with ⟨i₀, hi₀⟩
    exact Finset.sum_lt_sum
      (fun i _ => Real.log_le_log ((detPow_pos h1 hm 1).1 i) (by linarith [hle i]))
      ⟨i₀, Finset.mem_univ _, Real.log_lt_log ((detPow_pos h1 hm 1).1 i₀) (by linarith)⟩
  have hp1 := (detPow_pos h1 hm p).2
  have hp2 := (detPow_pos h2 hm p).2
  have hdet : detPow eigs₁ m p < detPow eigs₂ m p := by
    have hlogp : Real.log (detPow eigs₁ m p) < Real.log (detPow eigs₂ m p) := by
      rw [log_detPow_eq h1 hm p, log_detPow_eq h2 hm p]
      exact mul_lt_mul_of_pos_left hlog (Nat.cast_pos.mpr hp)
    exact (Real.log_lt_log_iff hp1 hp2).mp hlogp
  exact ⟨hlog, hdet⟩

/-- Exact screening vs. anti-screening sign of `pvLogDetDiff` for `0 < m_f < m_pv`:
with matched multiplicities `n_f = n_pv = c`, `pvLogDetDiff < 0` for `c > 0` (fermions screened by
heavier PV bosons) and `pvLogDetDiff > 0` for `c < 0` (opposite sign!). -/
theorem pvLogDetDiff_sign_dichotomy {n : ℕ} (hn : 0 < n) {eigs : Fin n → ℝ}
    (heigs : ∀ i, 0 ≤ eigs i) {m_f m_pv : ℝ} (hmf : 0 < m_f) (hlt : m_f < m_pv) (c : ℝ) :
    (0 < c → pvLogDetDiff eigs m_f m_pv c c < 0) ∧
      (c < 0 → 0 < pvLogDetDiff eigs m_f m_pv c c) := by
  have hlog : logDet eigs m_f < logDet eigs m_pv :=
    (pv_strict_mass_monotonicity hn heigs hmf hlt (p := 1) (by omega)).1
  have hrew : pvLogDetDiff eigs m_f m_pv c c = c * (logDet eigs m_f - logDet eigs m_pv) := by
    unfold pvLogDetDiff; ring
  rw [hrew]
  exact ⟨fun hc => mul_neg_of_pos_of_neg hc (by linarith),
         fun hc => mul_pos_of_neg_of_neg hc (by linarith)⟩

/-- Exact mass derivative of `logDet` (`d/dm [ln det(D† D + m²)] = 2 m Tr((D† D + m²)⁻¹) > 0`
for `m > 0`, `n > 0`): exact analytical spectral screening rate! -/
theorem logDet_hasDerivAt_mass {n : ℕ} {eigs : Fin n → ℝ} (heigs : ∀ i, 0 ≤ eigs i)
    {m : ℝ} (hm : m ≠ 0) :
    HasDerivAt (fun x : ℝ => logDet eigs x) (∑ i : Fin n, (2 * m) / (eigs i + m ^ 2)) m ∧
      (0 < n → 0 < m → 0 < deriv (fun x : ℝ => logDet eigs x) m) := by
  have hmode := (detPow_pos heigs hm 1).1
  have hpt : ∀ i : Fin n,
      HasDerivAt (fun x : ℝ => Real.log (eigs i + x ^ 2)) ((2 * m) / (eigs i + m ^ 2)) m := by
    intro i
    have hsq : HasDerivAt (fun x : ℝ => eigs i + x ^ 2) (2 * m) m := by
      have h1 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * m ^ 1) m := hasDerivAt_pow 2 m
      simpa using h1.const_add (eigs i)
    exact hsq.log (hmode i).ne'
  have hsum : HasDerivAt (fun x : ℝ => logDet eigs x)
      (∑ i : Fin n, (2 * m) / (eigs i + m ^ 2)) m := by
    unfold logDet
    simpa using HasDerivAt.fun_sum (u := Finset.univ)
      (A := fun i x => Real.log (eigs i + x ^ 2))
      (A' := fun i => (2 * m) / (eigs i + m ^ 2))
      (fun i _ => hpt i)
  refine ⟨hsum, fun hn hmpos => ?_⟩
  rw [hsum.deriv]
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  exact Finset.sum_pos (fun i _ => div_pos (by positivity) (hmode i)) Finset.univ_nonempty

/-- Exact single-mode Pauli–Villars ratio identities & strict monotonicity in eigenvalue `λ ≥ 0`:
IR modes (`λ ≪ m_pv²`) are suppressed while UV modes (`λ ≫ m_pv²`) approach `1` monotonically! -/
theorem pvModeFactor_bounds_and_strictMono {m_f m_pv : ℝ} (hmf : 0 < m_f) (hlt : m_f < m_pv) :
    (∀ lam : ℝ, 0 ≤ lam →
      0 < pvModeFactor lam m_f m_pv ∧
      pvModeFactor lam m_f m_pv < 1 ∧
      1 - pvModeFactor lam m_f m_pv = (m_pv ^ 2 - m_f ^ 2) / (lam + m_pv ^ 2)) ∧
    (∀ lam₁ lam₂ : ℝ, 0 ≤ lam₁ → lam₁ < lam₂ →
      pvModeFactor lam₁ m_f m_pv < pvModeFactor lam₂ m_f m_pv) := by
  have hmpv : 0 < m_pv := lt_trans hmf hlt
  have hsq : m_f ^ 2 < m_pv ^ 2 := by nlinarith
  constructor
  · intro lam hlam
    have hnum : 0 < lam + m_f ^ 2 := by positivity
    have hden : 0 < lam + m_pv ^ 2 := by positivity
    unfold pvModeFactor
    refine ⟨div_pos hnum hden, (div_lt_one hden).mpr (by linarith), ?_⟩
    field_simp [hden.ne']
    ring
  · intro lam₁ lam₂ h1 h12
    have h2 : 0 ≤ lam₂ := le_trans h1 h12.le
    have hd1 : 0 < lam₁ + m_pv ^ 2 := by positivity
    have hd2 : 0 < lam₂ + m_pv ^ 2 := by positivity
    unfold pvModeFactor
    rw [div_lt_div_iff₀ hd1 hd2]
    nlinarith

/-- **Exact UV-Cutoff Cancellation of High-Momentum Modes (`λ → +∞`)**:
for ALL masses `m_f, m_pv : ℝ`, high-momentum modes decouple completely from the Pauli–Villars
regulated determinant:
- `Filter.Tendsto (fun lam => (lam + m_f²) / (lam + m_pv²)) atTop (nhds 1)`,
- `Filter.Tendsto (fun lam => log(lam + m_f²) - log(lam + m_pv²)) atTop (nhds 0)`! -/
theorem pvModeFactor_uv_decoupling_tendsto_one (m_f m_pv : ℝ) :
    Filter.Tendsto (fun lam : ℝ => pvModeFactor lam m_f m_pv) Filter.atTop (nhds 1) ∧
      Filter.Tendsto (fun lam : ℝ => pvModeLogDiff lam m_f m_pv) Filter.atTop (nhds 0) := by
  have hrat : Filter.Tendsto (fun lam : ℝ => pvModeFactor lam m_f m_pv) Filter.atTop (nhds 1) := by
    rw [Metric.tendsto_atTop]
    intro ε hε
    refine ⟨|m_pv ^ 2 - m_f ^ 2| / ε + 1, fun lam hlam => ?_⟩
    have hlam_pos : 0 < lam := lt_of_lt_of_le (by positivity) hlam
    have hden : 0 < lam + m_pv ^ 2 := by positivity
    have hdiff : pvModeFactor lam m_f m_pv - 1 = -(m_pv ^ 2 - m_f ^ 2) / (lam + m_pv ^ 2) := by
      unfold pvModeFactor
      field_simp [hden.ne']
      ring
    rw [Real.dist_eq, hdiff, abs_div, abs_neg, abs_of_pos hden, div_lt_iff₀ hden]
    have h1 : |m_pv ^ 2 - m_f ^ 2| / ε < lam := by linarith
    have h2 : |m_pv ^ 2 - m_f ^ 2| < ε * lam := by
      have hm := mul_lt_mul_of_pos_left h1 hε
      rwa [mul_div_cancel₀ _ hε.ne'] at hm
    have h3 : 0 ≤ ε * m_pv ^ 2 := by positivity
    linarith
  have hlog : Filter.Tendsto (fun lam : ℝ => pvModeLogDiff lam m_f m_pv) Filter.atTop (nhds 0) := by
    have hcont : ContinuousAt Real.log 1 := Real.continuousAt_log one_ne_zero
    have hcomp : Filter.Tendsto (fun lam : ℝ => Real.log (pvModeFactor lam m_f m_pv))
        Filter.atTop (nhds (Real.log 1)) := hcont.tendsto.comp hrat
    rw [Real.log_one] at hcomp
    refine hcomp.congr' ?_
    filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with lam hlam
    have h1 : 0 < lam + m_f ^ 2 := by positivity
    have h2 : 0 < lam + m_pv ^ 2 := by positivity
    unfold pvModeFactor pvModeLogDiff
    exact Real.log_div h1.ne' h2.ne'
  exact ⟨hrat, hlog⟩

/-- **Quantitative `O((m_pv² - m_f²) / λ)` UV Mode-Suppression Bound**:
for ALL `lam ≥ 0` and `0 < m_f ≤ m_pv`,
`0 ≤ log(λ + m_pv²) - log(λ + m_f²) ≤ (m_pv² - m_f²) / (λ + m_f²)`! -/
theorem pvModeLogDiff_uv_decay_bound {lam m_f m_pv : ℝ}
    (hlam : 0 ≤ lam) (hmf : 0 < m_f) (hle : m_f ≤ m_pv) :
    0 ≤ -pvModeLogDiff lam m_f m_pv ∧
      -pvModeLogDiff lam m_f m_pv ≤ (m_pv ^ 2 - m_f ^ 2) / (lam + m_f ^ 2) := by
  have hmpv : 0 < m_pv := lt_of_lt_of_le hmf hle
  have h1 : 0 < lam + m_f ^ 2 := by positivity
  have h2 : 0 < lam + m_pv ^ 2 := by positivity
  have hsq : m_f ^ 2 ≤ m_pv ^ 2 := by nlinarith
  have hrew : -pvModeLogDiff lam m_f m_pv = Real.log ((lam + m_pv ^ 2) / (lam + m_f ^ 2)) := by
    unfold pvModeLogDiff
    rw [Real.log_div h2.ne' h1.ne']
    ring
  rw [hrew]
  refine ⟨Real.log_nonneg ((one_le_div h1).mpr (by linarith)), ?_⟩
  have hsub := Real.log_le_sub_one_of_pos (div_pos h2 h1)
  have hcalc : (lam + m_pv ^ 2) / (lam + m_f ^ 2) - 1 = (m_pv ^ 2 - m_f ^ 2) / (lam + m_f ^ 2) := by
    field_simp [h1.ne']
    ring
  linarith

/-- **Uniform High-Momentum Spectral UV-Suppression Theorem**:
for ANY spectrum lying above a UV scale `L ≤ eigs i` (`0 ≤ L`, `0 < m_f ≤ m_pv`),
the total Pauli–Villars log-determinant difference is uniformly bounded by
`n * (m_pv² - m_f²) / (L + m_f²)`, and the determinant ratio satisfies
`((L + m_f²) / (L + m_pv²)) ^ (n * p) ≤ pvDetRatio eigs m_f m_pv p ≤ 1`! -/
theorem pvDetRatio_uv_uniform_suppression {n : ℕ} {eigs : Fin n → ℝ} {L m_f m_pv : ℝ}
    (hL : 0 ≤ L) (hlow : ∀ i, L ≤ eigs i) (hmf : 0 < m_f) (hle : m_f ≤ m_pv) (p : ℕ) :
    logDet eigs m_pv - logDet eigs m_f ≤ (n : ℝ) * (m_pv ^ 2 - m_f ^ 2) / (L + m_f ^ 2) ∧
      ((L + m_f ^ 2) / (L + m_pv ^ 2)) ^ (n * p) ≤ pvDetRatio eigs m_f m_pv p ∧
      pvDetRatio eigs m_f m_pv p ≤ 1 := by
  have heigs : ∀ i, 0 ≤ eigs i := fun i => le_trans hL (hlow i)
  have hmpv : 0 < m_pv := lt_of_lt_of_le hmf hle
  have hsq : m_f ^ 2 ≤ m_pv ^ 2 := by nlinarith
  have hLm : 0 < L + m_f ^ 2 := by positivity
  have hLpv : 0 < L + m_pv ^ 2 := by positivity
  have hlog_bound :
      logDet eigs m_pv - logDet eigs m_f ≤ (n : ℝ) * (m_pv ^ 2 - m_f ^ 2) / (L + m_f ^ 2) := by
    have hdiff : logDet eigs m_pv - logDet eigs m_f =
        ∑ i : Fin n, -pvModeLogDiff (eigs i) m_f m_pv := by
      unfold logDet pvModeLogDiff
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl; intro i _; ring
    rw [hdiff]
    calc
      ∑ i : Fin n, -pvModeLogDiff (eigs i) m_f m_pv
          ≤ ∑ i : Fin n, (m_pv ^ 2 - m_f ^ 2) / (eigs i + m_f ^ 2) :=
            Finset.sum_le_sum fun i _ => (pvModeLogDiff_uv_decay_bound (heigs i) hmf hle).2
      _ ≤ ∑ _i : Fin n, (m_pv ^ 2 - m_f ^ 2) / (L + m_f ^ 2) :=
            Finset.sum_le_sum fun i _ =>
              div_le_div_of_nonneg_left (by linarith) hLm (by linarith [hlow i])
      _ = (n : ℝ) * (m_pv ^ 2 - m_f ^ 2) / (L + m_f ^ 2) := by
            simp [mul_div_assoc]
  have hpt_le : ∀ i : Fin n,
      (L + m_f ^ 2) / (L + m_pv ^ 2) ≤ pvModeFactor (eigs i) m_f m_pv := by
    intro i
    unfold pvModeFactor
    have hi_pv : 0 < eigs i + m_pv ^ 2 := add_pos_of_nonneg_of_pos (heigs i) (sq_pos_of_pos hmpv)
    rw [div_le_div_iff₀ hLpv hi_pv]
    nlinarith [hlow i]
  have hpt_one : ∀ i : Fin n, pvModeFactor (eigs i) m_f m_pv ≤ 1 := by
    intro i
    unfold pvModeFactor
    have hi_pv : 0 < eigs i + m_pv ^ 2 := add_pos_of_nonneg_of_pos (heigs i) (sq_pos_of_pos hmpv)
    exact (div_le_one hi_pv).mpr (by linarith)
  have hpt_nn : ∀ i : Fin n, 0 ≤ pvModeFactor (eigs i) m_f m_pv := fun i =>
    div_nonneg (add_pos_of_nonneg_of_pos (heigs i) (sq_pos_of_pos hmf)).le
      (add_pos_of_nonneg_of_pos (heigs i) (sq_pos_of_pos hmpv)).le
  have hratio_lb : ((L + m_f ^ 2) / (L + m_pv ^ 2)) ^ (n * p) ≤ pvDetRatio eigs m_f m_pv p := by
    rw [(pvDetRatio_mode_factorization heigs hmf.ne' hmpv.ne' p).1]
    calc
      ((L + m_f ^ 2) / (L + m_pv ^ 2)) ^ (n * p)
          = ∏ _i : Fin n, ((L + m_f ^ 2) / (L + m_pv ^ 2)) ^ p := by
            rw [Finset.prod_const, Finset.card_fin, ← pow_mul, mul_comm]
      _ ≤ ∏ i : Fin n, (pvModeFactor (eigs i) m_f m_pv) ^ p :=
            Finset.prod_le_prod (fun _ _ => pow_nonneg (div_nonneg hLm.le hLpv.le) p)
              (fun i _ => pow_le_pow_left₀ (div_nonneg hLm.le hLpv.le) (hpt_le i) p)
  have hratio_ub : pvDetRatio eigs m_f m_pv p ≤ 1 := by
    rw [(pvDetRatio_mode_factorization heigs hmf.ne' hmpv.ne' p).1]
    calc
      ∏ i : Fin n, (pvModeFactor (eigs i) m_f m_pv) ^ p
          ≤ ∏ _i : Fin n, (1 : ℝ) :=
            Finset.prod_le_prod
              (fun i _ => pow_nonneg (hpt_nn i) p)
              (fun i _ => pow_le_one₀ (hpt_nn i) (hpt_one i))
      _ = 1 := by simp
  exact ⟨hlog_bound, hratio_lb, hratio_ub⟩

/-- **Exact Heavy-Mass Pauli–Villars IR Decoupling of the Spectral Log-Determinant**:
as the Pauli–Villars mass `m_pv → +∞`, the subtracted heavy-boson log-determinant
`logDet eigs m_pv - n * log(m_pv²)` converges to `0`, leaving the infrared fermion physics
`logDet eigs m_f` completely unperturbed! -/
theorem logDet_heavy_mass_ir_decoupling {n : ℕ} {eigs : Fin n → ℝ} (heigs : ∀ i, 0 ≤ eigs i) :
    Filter.Tendsto (fun m : ℝ => logDet eigs m - (n : ℝ) * Real.log (m ^ 2))
      Filter.atTop (nhds 0) := by
  have hmode : ∀ i : Fin n,
      Filter.Tendsto (fun m : ℝ => Real.log (eigs i + m ^ 2) - Real.log (m ^ 2))
        Filter.atTop (nhds 0) := by
    intro i
    rw [Metric.tendsto_atTop]
    intro ε hε
    refine ⟨Real.sqrt (eigs i / ε) + 1, fun m hm => ?_⟩
    have hm_pos : 0 < m := lt_of_lt_of_le (by positivity) hm
    have hm2 : 0 < m ^ 2 := sq_pos_of_pos hm_pos
    have hsum_pos : 0 < eigs i + m ^ 2 := by linarith [heigs i]
    have hdiff : Real.log (eigs i + m ^ 2) - Real.log (m ^ 2) =
        Real.log ((eigs i + m ^ 2) / m ^ 2) := (Real.log_div hsum_pos.ne' hm2.ne').symm
    rw [Real.dist_eq, sub_zero, hdiff]
    have hnn : 0 ≤ Real.log ((eigs i + m ^ 2) / m ^ 2) :=
      Real.log_nonneg ((one_le_div hm2).mpr (by linarith [heigs i]))
    rw [abs_of_nonneg hnn]
    have hle := Real.log_le_sub_one_of_pos (div_pos hsum_pos hm2)
    have hcalc : (eigs i + m ^ 2) / m ^ 2 - 1 = eigs i / m ^ 2 := by
      field_simp [hm2.ne']; ring
    have hsq_gt : eigs i / ε < m ^ 2 := by
      have hlt : Real.sqrt (eigs i / ε) < m := by linarith
      have h1 : (Real.sqrt (eigs i / ε)) ^ 2 < m ^ 2 :=
        sq_lt_sq' (by linarith [Real.sqrt_nonneg (eigs i / ε)]) hlt
      rwa [Real.sq_sqrt (div_nonneg (heigs i) hε.le)] at h1
    have hlt_eps : eigs i / m ^ 2 < ε := by
      rw [div_lt_iff₀ hm2]
      have := (div_lt_iff₀ hε).mp hsq_gt
      linarith
    linarith
  have hsum := tendsto_finset_sum (Finset.univ : Finset (Fin n)) (fun i _ => hmode i)
  simp only [Finset.sum_const_zero] at hsum
  refine hsum.congr (fun m => ?_)
  unfold logDet
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_fin, nsmul_eq_mul]

end PauliVillarsDeterminant

/-! ### 1B. Exact Hasenfratz Induced Plaquette Shift & Matched-Coupling Bare Shift (`arXiv:2109.02790`) -/

section HasenfratzInducedPlaquetteShift

/-- Exact Hasenfratz leading-order Pauli–Villars induced plaquette coupling shift
(`arXiv:2109.02790`):
`betaIndPV n_s n_pv m_pv = -(n_s * n_pv) / (2 * m_pv) ^ 4`. -/
def betaIndPV (n_s n_pv m_pv : ℝ) : ℝ :=
  -(n_s * n_pv) / (2 * m_pv) ^ 4

/-- Exact matched-coupling bare lattice gauge coupling required to keep IR physics fixed at
`betaEff` in the presence of `n_pv` Pauli–Villars bosons of mass `m_pv`:
`betaBarePV betaEff n_s n_pv m_pv = betaEff - betaIndPV n_s n_pv m_pv`. -/
def betaBarePV (betaEff n_s n_pv m_pv : ℝ) : ℝ :=
  betaEff - betaIndPV n_s n_pv m_pv

/-- Closed-form algebraic expansion, zero-flavor decoupling, and mass-sign symmetry of `betaIndPV`. -/
theorem betaIndPV_closed_form_and_symm (n_s n_pv m_pv : ℝ) :
    betaIndPV n_s n_pv m_pv = -(n_s * n_pv) / (16 * m_pv ^ 4) ∧
      betaIndPV n_s 0 m_pv = 0 ∧
      betaIndPV 0 n_pv m_pv = 0 ∧
      betaIndPV n_s n_pv (-m_pv) = betaIndPV n_s n_pv m_pv := by
  unfold betaIndPV
  refine ⟨?_, by simp, by simp, ?_⟩
  · congr 1; ring
  · congr 1; ring

/-- **Strict Negativity of the Hasenfratz Induced Plaquette Shift (`betaIndPV < 0`)**:
for ALL `n_s > 0`, `n_pv > 0`, and `m_pv > 0` (in fact any `m_pv ≠ 0`),
`betaIndPV n_s n_pv m_pv < 0`! -/
theorem betaIndPV_neg {n_s n_pv m_pv : ℝ} (hs : 0 < n_s) (hpv : 0 < n_pv) (hm : 0 < m_pv) :
    betaIndPV n_s n_pv m_pv < 0 := by
  rw [(betaIndPV_closed_form_and_symm n_s n_pv m_pv).1]
  exact div_neg_of_neg_of_pos (by nlinarith) (by positivity)

/-- **Exact Linearity & Strict Monotonicity of `betaIndPV` in `n_pv` and `m_pv`**:
- Additive in `n_pv`: `betaIndPV n_s (n₁ + n₂) m_pv = betaIndPV n_s n₁ m_pv + betaIndPV n_s n₂ m_pv`;
- Strictly decreasing in `n_pv` (more PV bosons give a more negative induced shift);
- Strictly increasing in `m_pv > 0` (heavier PV bosons reduce the shift magnitude toward `0`)! -/
theorem betaIndPV_monotonicity {n_s : ℝ} (hs : 0 < n_s) :
    (∀ n1 n2 m_pv : ℝ,
      betaIndPV n_s (n1 + n2) m_pv = betaIndPV n_s n1 m_pv + betaIndPV n_s n2 m_pv) ∧
    (∀ n1 n2 m_pv : ℝ, 0 < m_pv → n1 < n2 →
      betaIndPV n_s n2 m_pv < betaIndPV n_s n1 m_pv) ∧
    (∀ n_pv m1 m2 : ℝ, 0 < n_pv → 0 < m1 → m1 < m2 →
      betaIndPV n_s n_pv m1 < betaIndPV n_s n_pv m2) := by
  refine ⟨fun n1 n2 m => ?_, fun n1 n2 m hm hlt => ?_, fun npv m1 m2 hnpv hm1 hlt => ?_⟩
  · unfold betaIndPV; ring
  · rw [(betaIndPV_closed_form_and_symm n_s n1 m).1,
      (betaIndPV_closed_form_and_symm n_s n2 m).1]
    exact div_lt_div_of_pos_right (by nlinarith) (by positivity)
  · rw [(betaIndPV_closed_form_and_symm n_s npv m1).1,
      (betaIndPV_closed_form_and_symm n_s npv m2).1]
    have hpow : m1 ^ 4 < m2 ^ 4 := pow_lt_pow_left₀ hlt hm1.le (by omega)
    have hpos : (n_s * npv) / (16 * m2 ^ 4) < (n_s * npv) / (16 * m1 ^ 4) :=
      div_lt_div_of_pos_left (mul_pos hs hnpv) (by positivity) (by linarith)
    linarith [neg_div (16 * m1 ^ 4) (n_s * npv), neg_div (16 * m2 ^ 4) (n_s * npv)]

/-- Exact mass derivative of `betaIndPV`:
`HasDerivAt (fun m => betaIndPV n_s n_pv m) (n_s * n_pv / (4 * m ^ 5)) m` (`m ≠ 0`),
strictly positive for `n_s, n_pv, m > 0`. -/
theorem betaIndPV_hasDerivAt_mass (n_s n_pv : ℝ) {m : ℝ} (hm : m ≠ 0) :
    HasDerivAt (fun x : ℝ => betaIndPV n_s n_pv x) (n_s * n_pv / (4 * m ^ 5)) m ∧
      (0 < n_s → 0 < n_pv → 0 < m → 0 < deriv (fun x : ℝ => betaIndPV n_s n_pv x) m) := by
  have hpow : HasDerivAt (fun x : ℝ => x ^ 4) (4 * m ^ 3) m := by
    simpa using hasDerivAt_pow 4 m
  have hinv := (hpow.inv (pow_ne_zero 4 hm)).const_mul (-(n_s * n_pv) / 16)
  have hrew : (fun x : ℝ => betaIndPV n_s n_pv x) =
      (fun x : ℝ => (-(n_s * n_pv) / 16) * (x ^ 4)⁻¹) := by
    ext x
    rw [(betaIndPV_closed_form_and_symm n_s n_pv x).1]
    ring
  have hd : HasDerivAt (fun x : ℝ => betaIndPV n_s n_pv x) (n_s * n_pv / (4 * m ^ 5)) m := by
    rw [hrew]
    convert hinv using 1
    field_simp [hm]
    ring
  refine ⟨hd, fun hs hpv hmpos => ?_⟩
  rw [hd.deriv]
  exact div_pos (mul_pos hs hpv) (by positivity)

/-- Exact quartic mass-scaling law of `betaIndPV`:
rescaling `m_pv ↦ c * m_pv` (`c ≠ 0`) suppresses `betaIndPV` by exact `1 / c⁴`! -/
theorem betaIndPV_quartic_scaling (n_s n_pv m_pv : ℝ) {c : ℝ} (hc : c ≠ 0) :
    betaIndPV n_s n_pv (c * m_pv) = betaIndPV n_s n_pv m_pv / c ^ 4 := by
  rw [(betaIndPV_closed_form_and_symm n_s n_pv (c * m_pv)).1,
    (betaIndPV_closed_form_and_symm n_s n_pv m_pv).1, mul_pow]
  field_simp [hc]

/-- **Exact Heavy-Mass IR Decoupling of `betaIndPV` (`m_pv → +∞ ⟹ betaIndPV → 0`)**:
for ALL `n_s, n_pv : ℝ`, `Filter.Tendsto (fun m => betaIndPV n_s n_pv m) atTop (nhds 0)`! -/
theorem betaIndPV_heavy_mass_ir_decoupling (n_s n_pv : ℝ) :
    Filter.Tendsto (fun m : ℝ => betaIndPV n_s n_pv m) Filter.atTop (nhds 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  refine ⟨max 1 (|n_s * n_pv| / (16 * ε) + 1), fun m hm => ?_⟩
  have hm1 : 1 ≤ m := le_trans (le_max_left _ _) hm
  have hm2 : |n_s * n_pv| / (16 * ε) + 1 ≤ m := le_trans (le_max_right _ _) hm
  have hm_pos : 0 < m := lt_of_lt_of_le one_pos hm1
  have hm_le_pow4 : m ≤ m ^ 4 := by
    have h1 : m ≤ m ^ 2 := by nlinarith
    have h2 : m ^ 2 ≤ m ^ 4 := by nlinarith
    linarith
  rw [Real.dist_eq, sub_zero, (betaIndPV_closed_form_and_symm n_s n_pv m).1,
    abs_div, abs_neg, abs_of_pos (by positivity : (0 : ℝ) < 16 * m ^ 4),
    div_lt_iff₀ (by positivity)]
  have hlt1 : |n_s * n_pv| / (16 * ε) < m := by linarith
  have hlt2 : |n_s * n_pv| < 16 * ε * m := by
    have h := mul_lt_mul_of_pos_left hlt1 (by positivity : (0 : ℝ) < 16 * ε)
    rwa [mul_div_cancel₀ _ (by positivity : (16 * ε : ℝ) ≠ 0)] at h
  have hle3 : 16 * ε * m ≤ 16 * ε * m ^ 4 :=
    mul_le_mul_of_nonneg_left hm_le_pow4 (by positivity)
  linarith

/-- **Exact Matched-Coupling UV Bare Shift (`betaBarePV > betaEff`)**:
keeping the IR effective coupling fixed at `betaEff` in the presence of `n_pv > 0` Pauli–Villars
bosons (`n_s > 0, m_pv > 0`) shifts the bare lattice coupling STRICTLY UPWARD (`betaBarePV > betaEff`),
suppressing UV bare gauge fluctuations while matching `betaBarePV + betaIndPV = betaEff` identically! -/
theorem betaBarePV_gt_betaEff_and_matching (betaEff : ℝ) {n_s n_pv m_pv : ℝ}
    (hs : 0 < n_s) (hpv : 0 < n_pv) (hm : 0 < m_pv) :
    betaBarePV betaEff n_s n_pv m_pv = betaEff + (n_s * n_pv) / (16 * m_pv ^ 4) ∧
      betaBarePV betaEff n_s n_pv m_pv + betaIndPV n_s n_pv m_pv = betaEff ∧
      betaEff < betaBarePV betaEff n_s n_pv m_pv := by
  have hneg := betaIndPV_neg hs hpv hm
  unfold betaBarePV
  refine ⟨?_, by ring, by linarith⟩
  rw [(betaIndPV_closed_form_and_symm n_s n_pv m_pv).1]
  ring

/-- Strict monotonicity (`n_pv`-increasing, `m_pv`-decreasing) and heavy-mass decoupling
`betaBarePV → betaEff` as `m_pv → +∞`. -/
theorem betaBarePV_monotone_and_decoupling (betaEff : ℝ) {n_s : ℝ} (hs : 0 < n_s) :
    (∀ n1 n2 m_pv : ℝ, 0 < m_pv → n1 < n2 →
      betaBarePV betaEff n_s n1 m_pv < betaBarePV betaEff n_s n2 m_pv) ∧
    (∀ n_pv m1 m2 : ℝ, 0 < n_pv → 0 < m1 → m1 < m2 →
      betaBarePV betaEff n_s n_pv m2 < betaBarePV betaEff n_s n_pv m1) ∧
    (∀ n_pv : ℝ,
      Filter.Tendsto (fun m : ℝ => betaBarePV betaEff n_s n_pv m) Filter.atTop (nhds betaEff)) := by
  refine ⟨fun n1 n2 m hm hlt => ?_, fun npv m1 m2 hnpv hm1 hlt => ?_, fun npv => ?_⟩
  · unfold betaBarePV
    linarith [(betaIndPV_monotonicity hs).2.1 n1 n2 m hm hlt]
  · unfold betaBarePV
    linarith [(betaIndPV_monotonicity hs).2.2 npv m1 m2 hnpv hm1 hlt]
  · have h := (tendsto_const_nhds (x := betaEff)).sub (betaIndPV_heavy_mass_ir_decoupling n_s npv)
    simpa only [sub_zero] using h

/-- **Exact UV Bare-Fluctuation Suppression Ratio (`g_bare² / g_eff² < 1`)**:
since `g² ∝ 1 / β`, the upward bare shift `betaBarePV > betaEff > 0` strictly suppresses the
weak-coupling UV bare squared coupling ratio `betaEff / betaBarePV < 1`! -/
theorem betaBarePV_uv_fluctuation_suppression {betaEff n_s n_pv m_pv : ℝ}
    (hb : 0 < betaEff) (hs : 0 < n_s) (hpv : 0 < n_pv) (hm : 0 < m_pv) :
    0 < betaBarePV betaEff n_s n_pv m_pv ∧
      0 < betaEff / betaBarePV betaEff n_s n_pv m_pv ∧
      betaEff / betaBarePV betaEff n_s n_pv m_pv < 1 ∧
      betaEff / betaBarePV betaEff n_s n_pv m_pv =
        1 / (1 + (n_s * n_pv) / (16 * betaEff * m_pv ^ 4)) := by
  have hgt := (betaBarePV_gt_betaEff_and_matching betaEff hs hpv hm).2.2
  have hpos : 0 < betaBarePV betaEff n_s n_pv m_pv := lt_trans hb hgt
  refine ⟨hpos, div_pos hb hpos, (div_lt_one hpos).mpr hgt, ?_⟩
  rw [(betaBarePV_gt_betaEff_and_matching betaEff hs hpv hm).1]
  have hden : 16 * betaEff * m_pv ^ 4 ≠ 0 := by positivity
  have hsum : betaEff + n_s * n_pv / (16 * m_pv ^ 4) ≠ 0 := by positivity
  field_simp [hb.ne', hden, hsum]

end HasenfratzInducedPlaquetteShift

/-! ### 1C. Exact `SU(3)` `N_f = 8` Conformal-Sill Arithmetic vs. `SU(2)` (`RenormalizationAndRunning`) -/

section SU3Nf8ConformalSill

/-- **Exact `SU(3)` `N_f = 8` Conformal-Sill Arithmetic (`N10`)**:
for `N_c = 3, N_f = 8`:
- `b₀(3, 8) = 17 / 3 > 0`,
- `b₁(3, 8) = 2 / 3 > 0` (`102 - 304 / 3 = (38 / 3) * (1 / 19) = 2 / 3`),
- `nfBZ 3 = 153 / 19`, `nfAF 3 = 33 / 2`,
- `8 < 153 / 19 = nfBZ 3` with exact sill gap `nfBZ 3 - 8 = 1 / 19`! -/
theorem su3_nf8_conformal_sill_exact :
    b0Fund 3 8 = 17 / 3 ∧ 0 < b0Fund 3 8 ∧
      b1Fund 3 8 = 2 / 3 ∧ 0 < b1Fund 3 8 ∧
      nfBZ 3 = 153 / 19 ∧ nfAF 3 = 33 / 2 ∧
      (8 : ℝ) < nfBZ 3 ∧ nfBZ 3 - 8 = 1 / 19 := by
  rcases b0Fund_b1Fund_su3_su2_exact 8 with ⟨h0, h1, _, _⟩
  rw [h0, h1]
  unfold nfBZ nfAF
  norm_num

/-- **Exact `SU(3)` `N_f = 9` and `N_f = 12` Conformal-Window Benchmarks**:
immediately above the `N_f = 8` sill, `N_f = 9 > 153 / 19` (by `18 / 19`) and
`N_f = 12 ∈ (153 / 19, 33 / 2)` both lie strictly inside the 2-loop Banks–Zaks window, with
exact `b₀(3, 9) = 5, b₁(3, 9) = -12`, `b₀(3, 12) = 3, b₁(3, 12) = -50`, and
`g_*²(3, 12) = (24 / 25) π²`, `α_*(3, 12) = (6 / 25) π`! -/
theorem su3_nf9_and_nf12_in_conformal_window :
    nfBZ 3 < 9 ∧ (9 : ℝ) < nfAF 3 ∧ 9 - nfBZ 3 = 18 / 19 ∧
      b0Fund 3 9 = 5 ∧ b1Fund 3 9 = -12 ∧
      nfBZ 3 < 12 ∧ (12 : ℝ) < nfAF 3 ∧
      b0Fund 3 12 = 3 ∧ b1Fund 3 12 = -50 ∧
      gStarSqFund 3 12 = (24 / 25 : ℝ) * Real.pi ^ 2 ∧
      alphaStarFund 3 12 = 6 * Real.pi / 25 := by
  rcases b0Fund_b1Fund_su3_su2_exact 9 with ⟨h0_9, h1_9, _, _⟩
  rcases b0Fund_b1Fund_su3_su2_exact 12 with ⟨h0_12, h1_12, _, _⟩
  have hgs : gStarSqFund 3 12 = (24 / 25 : ℝ) * Real.pi ^ 2 := by
    unfold gStarSqFund RenormalizationAndRunning.gStarSq
    rw [h0_12, h1_12]; ring
  have hal : alphaStarFund 3 12 = 6 * Real.pi / 25 := by
    unfold alphaStarFund RenormalizationAndRunning.alphaStar
    rw [h0_12, h1_12]; ring
  rw [h0_9, h1_9, h0_12, h1_12, hgs, hal]
  unfold nfBZ nfAF
  norm_num

/-- **Exact `SU(3)` vs. `SU(2)` `N_f = 8` Conformal-Sill Contrast**:
at the SAME flavor count `N_f = 8`:
- `SU(3)` sits just BELOW its 2-loop Banks–Zaks lower edge by `1 / 19` (`8 < 153 / 19`, `b₁ > 0`);
- `SU(2)` sits strictly INSIDE its 2-loop Banks–Zaks window `(272 / 49, 11)` (above `nfBZ 2` by
  `120 / 49`, with `b₀ = 2 > 0, b₁ = -20 < 0`)! -/
theorem su3_vs_su2_nf8_conformal_sill_contrast :
    ((8 : ℝ) < nfBZ 3 ∧ nfBZ 3 - 8 = 1 / 19 ∧ 0 < b0Fund 3 8 ∧ 0 < b1Fund 3 8) ∧
      (nfBZ 2 < 8 ∧ (8 : ℝ) < nfAF 2 ∧ 8 - nfBZ 2 = 120 / 49 ∧
        0 < b0Fund 2 8 ∧ b1Fund 2 8 < 0) := by
  refine ⟨⟨su3_nf8_conformal_sill_exact.2.2.2.2.2.2.1,
           su3_nf8_conformal_sill_exact.2.2.2.2.2.2.2,
           su3_nf8_conformal_sill_exact.2.1,
           su3_nf8_conformal_sill_exact.2.2.2.1⟩, ?_⟩
  rcases su2_conformal_window_exact_endpoints with ⟨hbz2, _, haf2, _⟩
  refine ⟨?_, ?_, ?_, su2_b0Fund_staggered_exact.2.2.2.2.2.1,
    su2_b1Fund_staggered_exact.2.2.2.2.2.1⟩
  · rw [hbz2]; norm_num
  · rw [haf2]; norm_num
  · rw [hbz2]; norm_num

/-- Complete 3-regime phase classification for ALL `SU(3)` staggered species `n_eo : ℕ`
(`N_f = 4 n_eo`): `n_eo ≤ 2` (`N_f = 0, 4, 8`) QCD-like / sill, `n_eo ∈ {3, 4}` (`N_f = 12, 16`)
Banks–Zaks conformal window, `5 ≤ n_eo` (`N_f ≥ 20`) IR-free! -/
theorem su3_staggered_complete_phase_classification (n_eo : ℕ) :
    (n_eo ≤ 2 ↔ 0 < b0Fund 3 (staggeredNf n_eo) ∧ 0 < b1Fund 3 (staggeredNf n_eo)) ∧
      (n_eo = 3 ∨ n_eo = 4 ↔
        0 < b0Fund 3 (staggeredNf n_eo) ∧ b1Fund 3 (staggeredNf n_eo) < 0) ∧
      (5 ≤ n_eo ↔ b0Fund 3 (staggeredNf n_eo) < 0 ∧ b1Fund 3 (staggeredNf n_eo) < 0) := by
  have hcl := su3_integer_phase_classification (4 * n_eo)
  have hcast : ((4 * n_eo : ℕ) : ℝ) = staggeredNf n_eo := by
    unfold staggeredNf; push_cast; rfl
  rw [hcast] at hcl
  refine ⟨?_, ?_, ?_⟩
  · rw [← hcl.1]; omega
  · exact (su3_staggered_conformal_window_contrast n_eo).2.symm
  · rw [← hcl.2.2]; omega

/-- **No Perturbative 2-Loop Real Fixed Point at `SU(3)` `N_f = 8`**:
for EVERY `u > 0`, `beta2Loop (β₀(3,8)) (β₁(3,8)) u < 0`, so 2-loop perturbation theory produces
NO positive Banks–Zaks fixed point at `SU(3)` `N_f = 8`! -/
theorem su3_nf8_two_loop_no_positive_fp :
    (∀ u : ℝ, 0 < u → beta2Loop (beta0Phys (b0Fund 3 8)) (beta1Phys (b1Fund 3 8)) u < 0) ∧
      ¬ ∃ u > 0, beta2Loop (beta0Phys (b0Fund 3 8)) (beta1Phys (b1Fund 3 8)) u = 0 := by
  have hβ0 : 0 < beta0Phys (b0Fund 3 8) := by
    rw [su3_nf8_conformal_sill_exact.1]; unfold beta0Phys; positivity
  have hβ1 : 0 < beta1Phys (b1Fund 3 8) := by
    rw [su3_nf8_conformal_sill_exact.2.2.1]; unfold beta1Phys; positivity
  have hneg : ∀ u : ℝ, 0 < u →
      beta2Loop (beta0Phys (b0Fund 3 8)) (beta1Phys (b1Fund 3 8)) u < 0 := by
    intro u hu
    unfold beta2Loop
    have h1 : 0 < 2 * beta0Phys (b0Fund 3 8) * u ^ 2 := by positivity
    have h2 : 0 < 2 * beta1Phys (b1Fund 3 8) * u ^ 3 := by positivity
    linarith
  exact ⟨hneg, fun ⟨u, hu, h0⟩ => (hneg u hu).ne h0⟩

/-- Exact `SU(3)` `N_f = 8` 2-loop asymptotic-scaling exponent vs. pure Yang–Mills:
`b₁(3, 8) / (2 b₀(3, 8)²) = 3 / 289 < 51 / 121` (40× suppressed 2-loop term right on the
conformal sill)! -/
theorem su3_nf8_two_loop_exponent_vs_pureYM :
    b1Fund 3 8 / (2 * (b0Fund 3 8) ^ 2) = 3 / 289 ∧
      b1Fund 3 8 / (2 * (b0Fund 3 8) ^ 2) < b1Fund 3 0 / (2 * (b0Fund 3 0) ^ 2) := by
  have h0_8 := su3_nf8_conformal_sill_exact.1
  have h1_8 := su3_nf8_conformal_sill_exact.2.2.1
  rcases b0Fund_b1Fund_su3_su2_exact 0 with ⟨h0_0, h1_0, _, _⟩
  rw [h0_8, h1_8, h0_0, h1_0]
  norm_num

end SU3Nf8ConformalSill

/-! ### 1D. Lüscher Step-Scaling & Walking BKT Essential-Singularity Scaling (`arXiv:2204.04801`) -/

section StepScalingAndWalkingBKT

/-- Lüscher finite-volume step-scaling increment `sigmaStep g2_L g2_sL = g2_sL - g2_L`
measuring the change of renormalized coupling from linear box size `L` to `s L`. -/
def sigmaStep (g2_L g2_sL : ℝ) : ℝ :=
  g2_sL - g2_L

/-- Discrete step-scaling beta function `β_s(g²(L)) = (g²(s L) - g²(L)) / log(s²)`. -/
def discreteBeta (s g2_L g2_sL : ℝ) : ℝ :=
  sigmaStep g2_L g2_sL / Real.log (s ^ 2)

/-- Miransky / BKT walking quadratic-touch beta function:
`betaWalk c g_star x = c * (x - g_star) ^ 2` (`c > 0`), touching zero quadratically at `g_star`
(corresponding to merged UV/IR fixed points and walking exponent `ν = 1`). -/
def betaWalk (c g_star x : ℝ) : ℝ :=
  c * (x - g_star) ^ 2

/-- Deformed Miransky / Kaplan–Lee–Son–Stephanov fixed-point merger family
`betaWalkShift c g_star eps x = c * (x - g_star) ^ 2 - eps`:
`eps > 0` splits into two real fixed points, `eps = 0` is `betaWalk`, `eps < 0` opens the
walking corridor with no real zeros! -/
def betaWalkShift (c g_star eps x : ℝ) : ℝ :=
  c * (x - g_star) ^ 2 - eps

/-- Exact BKT / Miransky walking exponential correlation length:
`xiWalk zeta beta_star beta = Real.exp (zeta / |beta / beta_star - 1|)`. -/
def xiWalk (zeta beta_star beta : ℝ) : ℝ :=
  Real.exp (zeta / |beta / beta_star - 1|)

/-- Exact sign, fixed-point characterization, and telescoping additivity of `sigmaStep`. -/
theorem sigmaStep_sign_and_telescoping (g2_1 g2_2 g2_3 : ℝ) :
    (sigmaStep g2_1 g2_2 = 0 ↔ g2_2 = g2_1) ∧
      (0 < sigmaStep g2_1 g2_2 ↔ g2_1 < g2_2) ∧
      (sigmaStep g2_1 g2_2 < 0 ↔ g2_2 < g2_1) ∧
      sigmaStep g2_1 g2_2 + sigmaStep g2_2 g2_3 = sigmaStep g2_1 g2_3 := by
  unfold sigmaStep
  exact ⟨sub_eq_zero, sub_pos, sub_neg, by ring⟩

/-- Exact fixed-point equivalence, sign preservation, and 2-step average law for the Lüscher
discrete beta function `discreteBeta s` (`s > 1`). -/
theorem discreteBeta_sign_and_two_step_avg {s : ℝ} (hs : 1 < s) (g2_1 g2_2 g2_3 : ℝ) :
    (discreteBeta s g2_1 g2_2 = 0 ↔ g2_2 = g2_1) ∧
      (0 < discreteBeta s g2_1 g2_2 ↔ g2_1 < g2_2) ∧
      discreteBeta (s ^ 2) g2_1 g2_3 =
        (discreteBeta s g2_1 g2_2 + discreteBeta s g2_2 g2_3) / 2 := by
  have hs2 : 1 < s ^ 2 := by nlinarith
  have hlog : 0 < Real.log (s ^ 2) := Real.log_pos hs2
  have hlog4 : Real.log ((s ^ 2) ^ 2) = 2 * Real.log (s ^ 2) := by
    rw [Real.log_pow]; norm_num
  unfold discreteBeta sigmaStep
  refine ⟨?_, ?_, ?_⟩
  · rw [div_eq_zero_iff]
    exact ⟨fun h => sub_eq_zero.mp (h.resolve_right hlog.ne'), fun h => Or.inl (sub_eq_zero.mpr h)⟩
  · rw [div_pos_iff_of_pos_right hlog, sub_pos]
  · rw [hlog4]
    field_simp [hlog.ne']
    ring

/-- **Non-Negativity & Unique Zero of `betaWalk c g_star`** (`c > 0`):
`0 ≤ betaWalk c g_star x` for all `x : ℝ`, `betaWalk c g_star g_star = 0`,
`betaWalk c g_star x = 0 ↔ x = g_star`, and `0 < betaWalk c g_star x ↔ x ≠ g_star`! -/
theorem betaWalk_nonneg_and_unique_zero {c : ℝ} (hc : 0 < c) (g_star x : ℝ) :
    0 ≤ betaWalk c g_star x ∧
      betaWalk c g_star g_star = 0 ∧
      (betaWalk c g_star x = 0 ↔ x = g_star) ∧
      (0 < betaWalk c g_star x ↔ x ≠ g_star) := by
  unfold betaWalk
  refine ⟨mul_nonneg hc.le (sq_nonneg _), by ring, ?_, ?_⟩
  · rw [mul_eq_zero, sq_eq_zero_iff, sub_eq_zero]
    exact ⟨fun h => h.resolve_left hc.ne', fun h => Or.inr h⟩
  · rw [mul_pos_iff_of_pos_left hc, sq_pos_iff, sub_ne_zero]

/-- **Exact Quadratic-Touch Derivative Identity (`deriv (betaWalk c g_star) g_star = 0`)**:
for ALL `c, g_star, x : ℝ`:
- `HasDerivAt (betaWalk c g_star) (2 * c * (x - g_star)) x`,
- `deriv (betaWalk c g_star) g_star = 0` (vanishing linear critical slope: walking scaling!),
- `HasDerivAt (fun y => 2 * c * (y - g_star)) (2 * c) g_star` (nonzero second derivative `2 c`)! -/
theorem betaWalk_hasDerivAt_and_quadratic_touch (c g_star x : ℝ) :
    HasDerivAt (betaWalk c g_star) (2 * c * (x - g_star)) x ∧
      deriv (betaWalk c g_star) x = 2 * c * (x - g_star) ∧
      deriv (betaWalk c g_star) g_star = 0 ∧
      HasDerivAt (fun y : ℝ => 2 * c * (y - g_star)) (2 * c) g_star := by
  have hsub : ∀ y : ℝ, HasDerivAt (fun t : ℝ => t - g_star) 1 y := fun y =>
    (hasDerivAt_id y).sub_const g_star
  have h1 : ∀ y : ℝ, HasDerivAt (betaWalk c g_star) (2 * c * (y - g_star)) y := by
    intro y
    unfold betaWalk
    convert ((hsub y).pow 2).const_mul c using 1
    ring
  have h2 : HasDerivAt (fun y : ℝ => 2 * c * (y - g_star)) (2 * c) g_star := by
    simpa using (hsub g_star).const_mul (2 * c)
  refine ⟨h1 x, (h1 x).deriv, ?_, h2⟩
  rw [(h1 g_star).deriv]; ring

/-- **Exact Miransky Fixed-Point Annihilation & Pair-Splitting Trichotomy**:
for `c > 0`:
- `eps < 0` (walking corridor): `0 < betaWalkShift c g_star eps x` for ALL `x : ℝ` (no real FP!);
- `eps = 0` (critical merger): unique double zero at `g_star`;
- `eps > 0` (conformal window): exact pair of distinct real fixed points `g_star ± √(eps / c)`
  with opposite slopes `±2 √(c * eps)`! -/
theorem betaWalkShift_merger_trichotomy {c : ℝ} (hc : 0 < c) (g_star eps : ℝ) :
    (eps < 0 → ∀ x : ℝ, 0 < betaWalkShift c g_star eps x) ∧
      (eps = 0 → ∀ x : ℝ, betaWalkShift c g_star eps x = betaWalk c g_star x) ∧
      (0 < eps →
        let δ := Real.sqrt (eps / c)
        0 < δ ∧
        betaWalkShift c g_star eps (g_star - δ) = 0 ∧
        betaWalkShift c g_star eps (g_star + δ) = 0 ∧
        (∀ x : ℝ, betaWalkShift c g_star eps x = 0 ↔ x = g_star - δ ∨ x = g_star + δ)) := by
  refine ⟨fun hneg x => ?_, fun h0 x => by unfold betaWalkShift betaWalk; rw [h0, sub_zero],
    fun hpos => ?_⟩
  · unfold betaWalkShift
    have hnn : 0 ≤ c * (x - g_star) ^ 2 := mul_nonneg hc.le (sq_nonneg _)
    linarith
  · dsimp only
    set δ := Real.sqrt (eps / c)
    have hδ : 0 < δ := Real.sqrt_pos.mpr (div_pos hpos hc)
    have hδ2 : δ ^ 2 = eps / c := Real.sq_sqrt (div_nonneg hpos.le hc.le)
    have hfac : ∀ x : ℝ, betaWalkShift c g_star eps x =
        c * ((x - (g_star - δ)) * (x - (g_star + δ))) := by
      intro x
      unfold betaWalkShift
      have hce : c * δ ^ 2 = eps := by rw [hδ2]; field_simp [hc.ne']
      calc
        c * (x - g_star) ^ 2 - eps = c * (x - g_star) ^ 2 - c * δ ^ 2 := by rw [hce]
        _ = c * ((x - (g_star - δ)) * (x - (g_star + δ))) := by ring
    refine ⟨hδ, by rw [hfac]; ring, by rw [hfac]; ring, fun x => ?_⟩
    rw [hfac, mul_eq_zero, mul_eq_zero, sub_eq_zero, sub_eq_zero]
    exact ⟨fun h => h.resolve_left hc.ne', fun h => Or.inr h⟩

/-- Positivity and exact reflection symmetry around `beta_star` of `xiWalk`. -/
theorem xiWalk_pos_and_symm (zeta beta_star beta : ℝ) :
    0 < xiWalk zeta beta_star beta ∧
      xiWalk zeta beta_star (2 * beta_star - beta) = xiWalk zeta beta_star beta := by
  refine ⟨Real.exp_pos _, ?_⟩
  unfold xiWalk
  congr 2
  by_cases hbs : beta_star = 0
  · subst hbs; simp
  · have harg : (2 * beta_star - beta) / beta_star - 1 = -(beta / beta_star - 1) := by
      field_simp [hbs]; ring
    rw [harg, abs_neg]

/-- Strict anti-monotonicity of `xiWalk` in distance `|beta / beta_star - 1|` (`zeta > 0`):
approaching `beta_star` from either side strictly increases `xiWalk`! -/
theorem xiWalk_strictAnti_dist {zeta beta_star beta₁ beta₂ : ℝ} (hζ : 0 < zeta)
    (h1 : 0 < |beta₁ / beta_star - 1|)
    (hlt : |beta₁ / beta_star - 1| < |beta₂ / beta_star - 1|) :
    xiWalk zeta beta_star beta₂ < xiWalk zeta beta_star beta₁ := by
  unfold xiWalk
  exact Real.exp_strictMono (div_lt_div_of_pos_left hζ h1 hlt)

/-- Elementary Taylor lower bound `u ^ (k + 1) / (k + 1)! ≤ exp u` for ALL `u ≥ 0` and `k : ℕ`. -/
theorem pow_div_factorial_le_exp_of_nonneg {u : ℝ} (hu : 0 ≤ u) (k : ℕ) :
    u ^ (k + 1) / ((k + 1).factorial : ℝ) ≤ Real.exp u := by
  have hsum := Real.sum_le_exp_of_nonneg hu (k + 2)
  have hmem : k + 1 ∈ Finset.range (k + 2) := Finset.mem_range.mpr (by omega)
  have hterm : u ^ (k + 1) / ((k + 1).factorial : ℝ) ≤
      ∑ i ∈ Finset.range (k + 2), u ^ i / (i.factorial : ℝ) :=
    Finset.single_le_sum (fun i _ => div_nonneg (pow_nonneg hu i) (Nat.cast_nonneg _)) hmem
  exact le_trans hterm hsum

/-- **Exact BKT Essential-Singularity Divergence of `xiWalk` (`beta → beta_star`)**:
for ALL `zeta > 0` and `beta_star ≠ 0`, `xiWalk zeta beta_star beta → +∞` as `beta → beta_star`
(`beta ≠ beta_star`)! -/
theorem xiWalk_tendsto_atTop {zeta beta_star : ℝ} (hζ : 0 < zeta) (hbs : beta_star ≠ 0) :
    Filter.Tendsto (xiWalk zeta beta_star)
      (nhdsWithin beta_star ({beta_star}ᶜ)) Filter.atTop := by
  rw [Filter.tendsto_atTop]
  intro M
  set M' : ℝ := max M 1
  have hM' : 0 < M' := lt_of_lt_of_le one_pos (le_max_right M 1)
  set δ : ℝ := zeta * |beta_star| / (Real.log M' + 1)
  have hlog_nn : 0 ≤ Real.log M' := Real.log_nonneg (le_max_right M 1)
  have hδ : 0 < δ := div_pos (mul_pos hζ (abs_pos.mpr hbs)) (by linarith)
  filter_upwards [mem_nhdsWithin_of_mem_nhds (Metric.ball_mem_nhds beta_star hδ),
    self_mem_nhdsWithin] with beta hball hne
  have hne' : beta ≠ beta_star := Set.mem_compl_singleton_iff.mp hne
  have hdist : |beta - beta_star| < δ := by
    simpa [Metric.mem_ball, Real.dist_eq] using hball
  have hrat_eq : |beta / beta_star - 1| = |beta - beta_star| / |beta_star| := by
    have h1 : beta / beta_star - 1 = (beta - beta_star) / beta_star := by
      field_simp [hbs]
    rw [h1, abs_div]
  have hrat_pos : 0 < |beta / beta_star - 1| := by
    rw [hrat_eq]
    exact div_pos (abs_pos.mpr (sub_ne_zero.mpr hne')) (abs_pos.mpr hbs)
  have hrat_lt : |beta / beta_star - 1| < zeta / (Real.log M' + 1) := by
    rw [hrat_eq, div_lt_iff₀ (abs_pos.mpr hbs)]
    have heq : zeta / (Real.log M' + 1) * |beta_star| = δ := by dsimp [δ]; ring
    linarith
  have harg_gt : Real.log M' < zeta / |beta / beta_star - 1| := by
    have h1 : Real.log M' + 1 < zeta / |beta / beta_star - 1| := by
      rw [lt_div_iff₀ hrat_pos]
      have h2 := mul_lt_mul_of_pos_left hrat_lt (by linarith : 0 < Real.log M' + 1)
      rwa [mul_div_cancel₀ _ (by linarith : Real.log M' + 1 ≠ 0)] at h2
    linarith
  have hexp : M' < xiWalk zeta beta_star beta := by
    unfold xiWalk
    calc
      M' = Real.exp (Real.log M') := (Real.exp_log hM').symm
      _ < Real.exp (zeta / |beta / beta_star - 1|) := Real.exp_strictMono harg_gt
  exact le_trans (le_max_left M 1) hexp.le

/-- **Exact BKT Essential-Singularity Super-Polynomial Divergence Theorem (`N10`)**:
for EVERY `zeta > 0`, EVERY `beta_star ≠ 0`, and EVERY polynomial degree `k : ℕ`:
1. `Filter.Tendsto (fun beta => |beta / beta_star - 1| ^ k * xiWalk zeta beta_star beta) (nhdsWithin beta_star {beta_star}ᶜ) atTop`;
2. For EVERY constant `C : ℝ`, there exists `δ > 0` such that for all `beta` with
   `0 < |beta - beta_star| < δ`, `C / |beta / beta_star - 1| ^ k < xiWalk zeta beta_star beta`
   (proving `xiWalk` diverges strictly faster than ANY power law `|β / β_* - 1|^{-k}`!)! -/
theorem xiWalk_dominates_any_power {zeta beta_star : ℝ} (hζ : 0 < zeta) (hbs : beta_star ≠ 0)
    (k : ℕ) :
    Filter.Tendsto (fun beta : ℝ => |beta / beta_star - 1| ^ k * xiWalk zeta beta_star beta)
        (nhdsWithin beta_star ({beta_star}ᶜ)) Filter.atTop ∧
      ∀ C : ℝ, ∃ δ : ℝ, 0 < δ ∧ ∀ beta : ℝ,
        0 < |beta - beta_star| → |beta - beta_star| < δ →
        C / |beta / beta_star - 1| ^ k < xiWalk zeta beta_star beta := by
  have htend :
      Filter.Tendsto (fun beta : ℝ => |beta / beta_star - 1| ^ k * xiWalk zeta beta_star beta)
        (nhdsWithin beta_star ({beta_star}ᶜ)) Filter.atTop := by
    rw [Filter.tendsto_atTop]
    intro M
    set M' : ℝ := max M 1
    have hM' : 0 < M' := lt_of_lt_of_le one_pos (le_max_right M 1)
    have hfac_pos : (0 : ℝ) < ((k + 1).factorial : ℝ) :=
      Nat.cast_pos.mpr (Nat.factorial_pos (k + 1))
    set δ : ℝ := zeta ^ (k + 1) * |beta_star| / (M' * ((k + 1).factorial : ℝ) + 1)
    have hδ : 0 < δ := div_pos (mul_pos (pow_pos hζ (k + 1)) (abs_pos.mpr hbs)) (by positivity)
    filter_upwards [mem_nhdsWithin_of_mem_nhds (Metric.ball_mem_nhds beta_star hδ),
      self_mem_nhdsWithin] with beta hball hne
    have hne' : beta ≠ beta_star := Set.mem_compl_singleton_iff.mp hne
    have hdist : |beta - beta_star| < δ := by
      simpa [Metric.mem_ball, Real.dist_eq] using hball
    have hrat_eq : |beta / beta_star - 1| = |beta - beta_star| / |beta_star| := by
      have h1 : beta / beta_star - 1 = (beta - beta_star) / beta_star := by field_simp [hbs]
      rw [h1, abs_div]
    have hrat_pos : 0 < |beta / beta_star - 1| := by
      rw [hrat_eq]
      exact div_pos (abs_pos.mpr (sub_ne_zero.mpr hne')) (abs_pos.mpr hbs)
    set r : ℝ := |beta / beta_star - 1|
    set u : ℝ := zeta / r
    have hu_pos : 0 < u := div_pos hζ hrat_pos
    have hlow := pow_div_factorial_le_exp_of_nonneg hu_pos.le k
    have hmul : r ^ k * (u ^ (k + 1) / ((k + 1).factorial : ℝ)) ≤ r ^ k * xiWalk zeta beta_star beta :=
      mul_le_mul_of_nonneg_left hlow (pow_nonneg hrat_pos.le k)
    have hsimp : r ^ k * (u ^ (k + 1) / ((k + 1).factorial : ℝ)) =
        zeta ^ (k + 1) / (r * ((k + 1).factorial : ℝ)) := by
      dsimp [u]
      rw [div_pow, pow_succ (a := r)]
      field_simp [hrat_pos.ne', hfac_pos.ne']
    have hr_lt : r < zeta ^ (k + 1) / (M' * ((k + 1).factorial : ℝ) + 1) := by
      rw [hrat_eq, div_lt_iff₀ (abs_pos.mpr hbs)]
      have heq : zeta ^ (k + 1) / (M' * ((k + 1).factorial : ℝ) + 1) * |beta_star| = δ := by
        dsimp [δ]; ring
      linarith
    have hM'_lt : M' < zeta ^ (k + 1) / (r * ((k + 1).factorial : ℝ)) := by
      rw [lt_div_iff₀ (mul_pos hrat_pos hfac_pos)]
      have hden_pos : 0 < M' * ((k + 1).factorial : ℝ) + 1 := by positivity
      have h1 := mul_lt_mul_of_pos_left hr_lt hden_pos
      rw [mul_div_cancel₀ _ hden_pos.ne'] at h1
      have h2 : M' * (r * ((k + 1).factorial : ℝ)) < (M' * ((k + 1).factorial : ℝ) + 1) * r := by
        nlinarith
      linarith
    have hge : M' ≤ r ^ k * xiWalk zeta beta_star beta := by
      rw [hsimp] at hmul
      linarith
    exact le_trans (le_max_left M 1) hge
  refine ⟨htend, fun C => ?_⟩
  have hev := (Filter.tendsto_atTop.mp htend) (C + 1)
  rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
  rcases hev with ⟨δ, hδ, hprop⟩
  refine ⟨δ, hδ, fun beta hpos hlt => ?_⟩
  have hne : beta ∈ ({beta_star}ᶜ : Set ℝ) := by
    rw [Set.mem_compl_singleton_iff]
    intro heq
    rw [heq, sub_self, abs_zero] at hpos
    exact lt_irrefl 0 hpos
  have hge := hprop (by simpa [Real.dist_eq] using hlt) hne
  have hrat_pos : 0 < |beta / beta_star - 1| := by
    have h1 : beta / beta_star - 1 = (beta - beta_star) / beta_star := by field_simp [hbs]
    rw [h1, abs_div]
    exact div_pos hpos (abs_pos.mpr hbs)
  have hpow_pos : 0 < |beta / beta_star - 1| ^ k := pow_pos hrat_pos k
  rw [div_lt_iff₀ hpow_pos]
  linarith

end StepScalingAndWalkingBKT

end Pillar1PauliVillarsAndStepScaling

/-! ## Pillar 2 (`N11`): Discrete Spectral-Action No-Go Theorems (`arXiv:hep-th/9606001`) & Free-Fermion Entanglement Purity / Mutual Information (`arXiv:0905.2562`) -/

section Pillar2SpectralActionNoGoAndEntanglement

/-! ### 2A. Exact Discrete Unitary Gauge-Invariance of `Tr(D[U]† D[U])` & 4-Cycle Plaquette Contrast -/

section DiscreteTraceGaugeInvariance

/-- **Exact Complex Matrix `Tr(Aᴴ A)` Frobenius Norm-Squared Expansion**:
for ANY finite index set `ι` and ANY complex matrix `A : Matrix ι ι ℂ`:
1. `Matrix.trace (Aᴴ * A) = ∑ i : ι, ∑ j : ι, (Complex.normSq (A j i) : ℂ)` (and symmetrically
   `∑ i, ∑ j, (Complex.normSq (A i j) : ℂ)`),
2. `(Matrix.trace (Aᴴ * A)).re = ∑ i : ι, ∑ j : ι, ‖A j i‖ ^ 2`,
3. `(Matrix.trace (Aᴴ * A)).im = 0`! -/
theorem trace_conjTranspose_mul_eq_sum_normSq {ι : Type*} [Fintype ι] (A : Matrix ι ι ℂ) :
    Matrix.trace (Aᴴ * A) = ∑ i : ι, ∑ j : ι, (Complex.normSq (A j i) : ℂ) ∧
      Matrix.trace (Aᴴ * A) = ∑ i : ι, ∑ j : ι, (Complex.normSq (A i j) : ℂ) ∧
      (Matrix.trace (Aᴴ * A)).re = ∑ i : ι, ∑ j : ι, ‖A j i‖ ^ 2 ∧
      (Matrix.trace (Aᴴ * A)).im = 0 := by
  have h1 : Matrix.trace (Aᴴ * A) = ∑ i : ι, ∑ j : ι, (Complex.normSq (A j i) : ℂ) := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.conjTranspose_apply]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    rw [mul_comm, Complex.star_def, Complex.mul_conj]
  have h2 : Matrix.trace (Aᴴ * A) = ∑ i : ι, ∑ j : ι, (Complex.normSq (A i j) : ℂ) := by
    rw [h1, Finset.sum_comm]
  have hre : (Matrix.trace (Aᴴ * A)).re = ∑ i : ι, ∑ j : ι, ‖A j i‖ ^ 2 := by
    rw [h1]
    simp only [Complex.re_sum, Complex.ofReal_re, Complex.normSq_eq_norm_sq]
  have him : (Matrix.trace (Aᴴ * A)).im = 0 := by
    rw [h1]
    simp only [Complex.im_sum, Complex.ofReal_im, Finset.sum_const_zero]
  exact ⟨h1, h2, hre, him⟩

/-- **Exact Entrywise-Norm Invariance of `Tr(D_Uᴴ * D_U)`**:
if two finite complex operators `D_U, D_0 : Matrix ι ι ℂ` have identical entry moduli
`∀ i j, ‖D_U i j‖ = ‖D_0 i j‖`, then `Tr(D_Uᴴ * D_U) = Tr(D_0ᴴ * D_0)` IDENTICALLY! -/
theorem trace_conjTranspose_mul_eq_of_norm_eq {ι : Type*} [Fintype ι]
    (D_U D_0 : Matrix ι ι ℂ) (hnorm : ∀ i j : ι, ‖D_U i j‖ = ‖D_0 i j‖) :
    Matrix.trace (D_Uᴴ * D_U) = Matrix.trace (D_0ᴴ * D_0) := by
  rw [(trace_conjTranspose_mul_eq_sum_normSq D_U).1, (trace_conjTranspose_mul_eq_sum_normSq D_0).1]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  simp only [Complex.normSq_eq_norm_sq, hnorm j i]

/-- Abelian `U(1)` gauge-decorated finite operator `D_U i j = u i j * D_0 i j`. -/
def u1DecoratedOp {ι : Type*} (u : ι → ι → ℂ) (D_0 : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  Matrix.of fun i j => u i j * D_0 i j

/-- **Exact Abelian `U(1)` Discrete No-Go for `Tr(D[U]† D[U])`**:
for ANY finite operator `D_0` and ANY `U(1)` gauge link field `u : ι → ι → ℂ` with
`∀ i j, ‖u i j‖ = 1` (equivalently `IsUnitMod (u i j)`),
`Matrix.trace ((u1DecoratedOp u D_0)ᴴ * u1DecoratedOp u D_0) = Matrix.trace (D_0ᴴ * D_0)`
IDENTICALLY for ALL gauge configurations `u`! -/
theorem trace_conjTranspose_mul_u1_gauge_invariant {ι : Type*} [Fintype ι]
    (u : ι → ι → ℂ) (D_0 : Matrix ι ι ℂ) (hu : ∀ i j : ι, ‖u i j‖ = 1) :
    Matrix.trace ((u1DecoratedOp u D_0)ᴴ * u1DecoratedOp u D_0) = Matrix.trace (D_0ᴴ * D_0) := by
  apply trace_conjTranspose_mul_eq_of_norm_eq
  intro i j
  simp [u1DecoratedOp, hu i j]

/-- Exact `IsUnitMod` wrapper for Abelian `U(1)` gauge-decorated `Tr(D[U]† D[U])` invariance. -/
theorem trace_conjTranspose_mul_u1_unitMod_invariant {ι : Type*} [Fintype ι]
    (u : ι → ι → ℂ) (D_0 : Matrix ι ι ℂ) (hu : ∀ i j : ι, IsUnitMod (u i j)) :
    Matrix.trace ((u1DecoratedOp u D_0)ᴴ * u1DecoratedOp u D_0) = Matrix.trace (D_0ᴴ * D_0) :=
  trace_conjTranspose_mul_u1_gauge_invariant u D_0 fun i j =>
    (isUnitMod_iff_norm_eq_one (u i j)).mp (hu i j)

/-- Non-Abelian `N_c × N_c` block gauge-decorated discrete Dirac / hopping operator:
`(blockDiracOp K U) (i, a) (j, b) = K i j * (U i j) a b`. -/
def blockDiracOp {ι : Type*} {Nc : ℕ} (K : ι → ι → ℂ)
    (U : ι → ι → Matrix (Fin Nc) (Fin Nc) ℂ) : Matrix (ι × Fin Nc) (ι × Fin Nc) ℂ :=
  Matrix.of fun p q => K p.1 q.1 * U p.1 q.1 p.2 q.2

/-- Exact block-matrix trace decomposition of `Tr(D[U]† D[U])`:
`Tr((blockDiracOp K U)ᴴ * blockDiracOp K U) = ∑ i, ∑ j, |K i j|² * Tr((U i j)ᴴ * U i j)`. -/
theorem blockDiracOp_trace_sq_eq_sum_blocks {ι : Type*} [Fintype ι] {Nc : ℕ}
    (K : ι → ι → ℂ) (U : ι → ι → Matrix (Fin Nc) (Fin Nc) ℂ) :
    Matrix.trace ((blockDiracOp K U)ᴴ * blockDiracOp K U) =
      ∑ i : ι, ∑ j : ι, (Complex.normSq (K i j) : ℂ) * Matrix.trace ((U i j)ᴴ * U i j) := by
  rw [(trace_conjTranspose_mul_eq_sum_normSq (blockDiracOp K U)).2.1]
  simp only [Fintype.sum_prod_type, blockDiracOp, Matrix.of_apply, Complex.normSq_mul,
    Complex.ofReal_mul]
  calc
    ∑ i : ι, ∑ a : Fin Nc, ∑ j : ι, ∑ b : Fin Nc,
        (Complex.normSq (K i j) : ℂ) * (Complex.normSq (U i j a b) : ℂ)
        = ∑ i : ι, ∑ j : ι, ∑ a : Fin Nc, ∑ b : Fin Nc,
            (Complex.normSq (K i j) : ℂ) * (Complex.normSq (U i j a b) : ℂ) := by
          apply Finset.sum_congr rfl; intro i _; exact Finset.sum_comm
    _ = ∑ i : ι, ∑ j : ι, (Complex.normSq (K i j) : ℂ) *
          ∑ a : Fin Nc, ∑ b : Fin Nc, (Complex.normSq (U i j a b) : ℂ) := by
          apply Finset.sum_congr rfl; intro i _
          apply Finset.sum_congr rfl; intro j _
          simp only [Finset.mul_sum]
    _ = ∑ i : ι, ∑ j : ι, (Complex.normSq (K i j) : ℂ) * Matrix.trace ((U i j)ᴴ * U i j) := by
          apply Finset.sum_congr rfl; intro i _
          apply Finset.sum_congr rfl; intro j _
          rw [(trace_conjTranspose_mul_eq_sum_normSq (U i j)).2.1]

/-- For ANY `N_c × N_c` unitary (or isometric) gauge link `Uᴴ * U = 1`,
`Tr(Uᴴ * U) = N_c`. -/
theorem unitary_block_trace_eq_Nc {Nc : ℕ} {U : Matrix (Fin Nc) (Fin Nc) ℂ}
    (hU : Uᴴ * U = 1) :
    Matrix.trace (Uᴴ * U) = (Nc : ℂ) := by
  rw [hU, Matrix.trace_one, Fintype.card_fin]

/-- **Exact Non-Abelian `U(N_c)` / `SU(N_c)` Discrete No-Go Theorem for `Tr(D[U]† D[U])` (`N11`)**:
for ANY finite geometric hopping kernel `K : ι → ι → ℂ`, ANY color rank `N_c : ℕ`, and ANY
assignment of unitary gauge links `U i j : Matrix (Fin Nc) (Fin Nc) ℂ` with `(U i j)ᴴ * U i j = 1`:
1. `Tr(D[U]ᴴ D[U]) = N_c * ∑ i, ∑ j, |K i j|²`;
2. `Tr(D[U]ᴴ D[U]) = Tr(D[1]ᴴ D[1])` **IDENTICALLY FOR ALL GAUGE CONFIGURATIONS `U`**
   (proving that the first spectral moment `Tr(D† D)` is 100% blind to Abelian and Non-Abelian
   gauge curvature)! -/
theorem blockDiracOp_trace_sq_gauge_invariant {ι : Type*} [Fintype ι] {Nc : ℕ}
    (K : ι → ι → ℂ) (U : ι → ι → Matrix (Fin Nc) (Fin Nc) ℂ)
    (hU : ∀ i j : ι, (U i j)ᴴ * U i j = 1) :
    Matrix.trace ((blockDiracOp K U)ᴴ * blockDiracOp K U) =
        (Nc : ℂ) * ∑ i : ι, ∑ j : ι, (Complex.normSq (K i j) : ℂ) ∧
      Matrix.trace ((blockDiracOp K U)ᴴ * blockDiracOp K U) =
        Matrix.trace ((blockDiracOp K (fun _ _ => (1 : Matrix (Fin Nc) (Fin Nc) ℂ)))ᴴ *
          blockDiracOp K (fun _ _ => (1 : Matrix (Fin Nc) (Fin Nc) ℂ))) := by
  have hgen : ∀ V : ι → ι → Matrix (Fin Nc) (Fin Nc) ℂ,
      (∀ i j : ι, (V i j)ᴴ * V i j = 1) →
      Matrix.trace ((blockDiracOp K V)ᴴ * blockDiracOp K V) =
        (Nc : ℂ) * ∑ i : ι, ∑ j : ι, (Complex.normSq (K i j) : ℂ) := by
    intro V hV
    rw [blockDiracOp_trace_sq_eq_sum_blocks]
    simp_rw [unitary_block_trace_eq_Nc (hV _ _), mul_comm _ (Nc : ℂ), ← Finset.mul_sum]
  have h1 := hgen U hU
  have htriv : ∀ i j : ι, ((1 : Matrix (Fin Nc) (Fin Nc) ℂ))ᴴ * 1 = 1 := fun _ _ => by simp
  have h2 := hgen (fun _ _ => (1 : Matrix (Fin Nc) (Fin Nc) ℂ)) htriv
  exact ⟨h1, h1.trans h2.symm⟩

/-- Exact mass-shifted non-Abelian `Tr(D[U]† D[U] + m² I)` gauge blindness for ALL unitary links
and ALL masses `m : ℝ`. -/
theorem blockDiracOp_shifted_trace_gauge_invariant {ι : Type*} [Fintype ι] [DecidableEq ι]
    {Nc : ℕ} (K : ι → ι → ℂ) (U : ι → ι → Matrix (Fin Nc) (Fin Nc) ℂ)
    (hU : ∀ i j : ι, (U i j)ᴴ * U i j = 1) (m : ℝ) :
    Matrix.trace ((blockDiracOp K U)ᴴ * blockDiracOp K U + ((m ^ 2 : ℝ) : ℂ) • 1) =
      Matrix.trace ((blockDiracOp K (fun _ _ => (1 : Matrix (Fin Nc) (Fin Nc) ℂ)))ᴴ *
        blockDiracOp K (fun _ _ => (1 : Matrix (Fin Nc) (Fin Nc) ℂ)) +
        ((m ^ 2 : ℝ) : ℂ) • 1) := by
  simp only [Matrix.trace_add]
  rw [(blockDiracOp_trace_sq_gauge_invariant K U hU).2]

/-- Explicit 4-site square plaquette Hermitian hopping operator with Abelian flux `z ∈ U(1)`
threaded around the plaquette: `A(z)_{01}=A_{12}=A_{23}=1`, `A(z)_{30}=z` (and Hermitian
conjugates). -/
def cycle4Op (z : ℂ) : Matrix (Fin 4) (Fin 4) ℂ :=
  !![0, 1, 0, star z;
     1, 0, 1, 0;
     0, 1, 0, 1;
     z, 0, 1, 0]

/-- **Sharp Constructive Contrast (`k = 1` Blindness vs. `k = 2` Plaquette Wilson Action)**:
on the 4-site plaquette `cycle4Op z` with arbitrary `U(1)` flux `z ∈ U(1)` (`IsUnitMod z`):
1. `cycle4Op z` is Hermitian (`(cycle4Op z)ᴴ = cycle4Op z`);
2. `Tr(D[z]ᴴ D[z]) = 8` is **100% blind** to the plaquette flux `z` (matching `Tr(D[1]ᴴ D[1]) = 8`);
3. `Tr((D[z]ᴴ D[z])²) = 24 + 4 (z + star z) = 24 + 8 Re z` **directly measures the Wilson
   plaquette** (`32` at `z = 1` vs. `16` at `z = -1`, and `24 + 8 cos Φ` at `z = exp(i Φ)`!)! -/
theorem cycle4Op_second_blind_vs_fourth_wilson {z : ℂ} (hz : IsUnitMod z) :
    (cycle4Op z)ᴴ = cycle4Op z ∧
      Matrix.trace ((cycle4Op z)ᴴ * cycle4Op z) = 8 ∧
      Matrix.trace (((cycle4Op z)ᴴ * cycle4Op z) ^ 2) = 24 + 4 * (z + star z) ∧
      (Matrix.trace (((cycle4Op z)ᴴ * cycle4Op z) ^ 2)).re = 24 + 8 * z.re := by
  have hzz : z * (starRingEnd ℂ) z = 1 := by simpa [Complex.star_def] using hz
  have hzz' : (starRingEnd ℂ) z * z = 1 := by rw [mul_comm]; exact hzz
  have hherm : (cycle4Op z)ᴴ = cycle4Op z := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [cycle4Op, Matrix.conjTranspose_apply]
  have hsq : cycle4Op z * cycle4Op z =
      !![2, 0, 1 + star z, 0;
         0, 2, 0, 1 + star z;
         1 + z, 0, 2, 0;
         0, 1 + z, 0, 2] := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      (simp [cycle4Op, Matrix.mul_apply, Fin.sum_univ_four, hzz, hzz']; try norm_num; try ring)
  have htr2 : Matrix.trace ((cycle4Op z)ᴴ * cycle4Op z) = 8 := by
    rw [hherm, hsq]
    simp [Matrix.trace, Matrix.diag, Fin.sum_univ_four]
    norm_num
  have htr4 : Matrix.trace (((cycle4Op z)ᴴ * cycle4Op z) ^ 2) = 24 + 4 * (z + star z) := by
    rw [hherm, pow_two, hsq]
    simp [Matrix.trace, Matrix.diag, Matrix.mul_apply, Fin.sum_univ_four]
    linear_combination 2 * hzz + 2 * hzz'
  have hre4 : (Matrix.trace (((cycle4Op z)ᴴ * cycle4Op z) ^ 2)).re = 24 + 8 * z.re := by
    rw [htr4]
    simp only [Complex.add_re, Complex.mul_re, Complex.re_ofNat, Complex.im_ofNat, Complex.star_def,
      Complex.conj_re]
    ring
  exact ⟨hherm, htr2, htr4, hre4⟩

end DiscreteTraceGaugeInvariance

/-! ### 2B. Exact Chamseddine–Connes Flat-Plateau Discrete No-Go Theorem -/

section FlatPlateauDiscreteNoGo

/-- Discrete Chamseddine–Connes spectral action evaluated on finite spectrum `eigs : Fin n → ℝ`
at UV cutoff `Lam`: `spectralAction f eigs Lam = ∑ i : Fin n, f (eigs i / Lam ^ 2)`. -/
def spectralAction {n : ℕ} (f : ℝ → ℝ) (eigs : Fin n → ℝ) (Lam : ℝ) : ℝ :=
  ∑ i : Fin n, f (eigs i / Lam ^ 2)

/-- **Exact Chamseddine–Connes Flat-Plateau Discrete No-Go Theorem (`N11`)**:
if the cutoff profile `f` has a flat plateau `∀ u ∈ [0, 1], f u = c0`, and every eigenvalue lies
in `[0, Lmax]`, then for EVERY cutoff `Lam > 0` with `Lmax ≤ Lam ^ 2`:
`spectralAction f eigs Lam = (n : ℝ) * c0` — **100% independent of BOTH gauge field AND
geometry (and cutoff `Lam`)**! -/
theorem spectralAction_flat_plateau_no_go {n : ℕ} {f : ℝ → ℝ} {c0 Lmax Lam : ℝ}
    (hflat : ∀ u ∈ Set.Icc (0 : ℝ) 1, f u = c0)
    (eigs : Fin n → ℝ) (heigs : ∀ i, 0 ≤ eigs i ∧ eigs i ≤ Lmax)
    (hLam : 0 < Lam) (hcut : Lmax ≤ Lam ^ 2) :
    spectralAction f eigs Lam = (n : ℝ) * c0 := by
  have hLam2 : 0 < Lam ^ 2 := sq_pos_of_pos hLam
  unfold spectralAction
  have hpt : ∀ i : Fin n, f (eigs i / Lam ^ 2) = c0 := by
    intro i
    apply hflat
    refine ⟨div_nonneg (heigs i).1 hLam2.le, (div_le_one hLam2).mpr (le_trans (heigs i).2 hcut)⟩
  simp_rw [hpt]
  simp

/-- **Zero Gauge-and-Geometry Response on the Flat Plateau**:
for ANY two bounded finite spectra `eigs₁, eigs₂ : Fin n → ℝ` in `[0, Lmax]` (representing any
two gauge/metric configurations) and ANY cutoffs `Lam₁, Lam₂ > 0` above `√Lmax`,
`spectralAction f eigs₁ Lam₁ - spectralAction f eigs₂ Lam₂ = 0`! -/
theorem spectralAction_flat_plateau_zero_response {n : ℕ} {f : ℝ → ℝ} {c0 Lmax Lam₁ Lam₂ : ℝ}
    (hflat : ∀ u ∈ Set.Icc (0 : ℝ) 1, f u = c0)
    (eigs₁ eigs₂ : Fin n → ℝ)
    (h1 : ∀ i, 0 ≤ eigs₁ i ∧ eigs₁ i ≤ Lmax) (h2 : ∀ i, 0 ≤ eigs₂ i ∧ eigs₂ i ≤ Lmax)
    (hL1 : 0 < Lam₁) (hL2 : 0 < Lam₂) (hc1 : Lmax ≤ Lam₁ ^ 2) (hc2 : Lmax ≤ Lam₂ ^ 2) :
    spectralAction f eigs₁ Lam₁ - spectralAction f eigs₂ Lam₂ = 0 := by
  rw [spectralAction_flat_plateau_no_go hflat eigs₁ h1 hL1 hc1,
    spectralAction_flat_plateau_no_go hflat eigs₂ h2 hL2 hc2, sub_self]

/-- Exact linearity and profile-scaling homogeneity of `spectralAction`:
under `f ↦ α • f`, `spectralAction (fun u => α * f u) eigs Lam = α * spectralAction f eigs Lam`. -/
theorem spectralAction_profile_scale_and_add {n : ℕ} (f g : ℝ → ℝ) (α : ℝ)
    (eigs : Fin n → ℝ) (Lam : ℝ) :
    spectralAction (fun u => α * f u) eigs Lam = α * spectralAction f eigs Lam ∧
      spectralAction (fun u => f u + g u) eigs Lam =
        spectralAction f eigs Lam + spectralAction g eigs Lam := by
  unfold spectralAction
  exact ⟨(Finset.mul_sum _ _ _).symm, Finset.sum_add_distrib⟩

/-- **Exact Profile-Rescaling Ratio Cancellation vs. Absolute Stiffness Freedom (`f ↦ α • f`)**:
1. For ANY `α ≠ 0`, rescaling `f ↦ α • f` cancels identically in EVERY ratio of spectral actions
   and EVERY ratio of spectral-action responses `(S₁ - S₀) / (S₂ - S₀)`;
2. Conversely, for ANY nonzero spectral response `ΔS > 0` and ANY target absolute stiffness
   `T > 0`, there exists a UNIQUE positive profile scale `α > 0` dialing `α * ΔS = T`! -/
theorem spectralAction_ratio_cancels_scale_vs_stiffness_dial {n : ℕ} (f : ℝ → ℝ)
    (eigs₀ eigs₁ eigs₂ : Fin n → ℝ) (Lam₀ Lam₁ Lam₂ : ℝ) :
    (∀ α : ℝ, α ≠ 0 →
      spectralAction (fun u => α * f u) eigs₁ Lam₁ /
          spectralAction (fun u => α * f u) eigs₂ Lam₂ =
        spectralAction f eigs₁ Lam₁ / spectralAction f eigs₂ Lam₂) ∧
    (∀ α : ℝ, α ≠ 0 →
      (spectralAction (fun u => α * f u) eigs₁ Lam₁ -
          spectralAction (fun u => α * f u) eigs₀ Lam₀) /
        (spectralAction (fun u => α * f u) eigs₂ Lam₂ -
          spectralAction (fun u => α * f u) eigs₀ Lam₀) =
      (spectralAction f eigs₁ Lam₁ - spectralAction f eigs₀ Lam₀) /
        (spectralAction f eigs₂ Lam₂ - spectralAction f eigs₀ Lam₀)) ∧
    (∀ ΔS T : ℝ, 0 < ΔS → 0 < T → ∃! α : ℝ, 0 < α ∧ α * ΔS = T) := by
  refine ⟨fun α hα => ?_, fun α hα => ?_, fun ΔS T hΔ hT => ?_⟩
  · rw [(spectralAction_profile_scale_and_add f f α eigs₁ Lam₁).1,
      (spectralAction_profile_scale_and_add f f α eigs₂ Lam₂).1,
      mul_div_mul_left _ _ hα]
  · rw [(spectralAction_profile_scale_and_add f f α eigs₁ Lam₁).1,
      (spectralAction_profile_scale_and_add f f α eigs₀ Lam₀).1,
      (spectralAction_profile_scale_and_add f f α eigs₂ Lam₂).1,
      ← mul_sub, ← mul_sub, mul_div_mul_left _ _ hα]
  · refine ⟨T / ΔS, ⟨div_pos hT hΔ, div_mul_cancel₀ T hΔ.ne'⟩, ?_⟩
    rintro α ⟨_, hEq⟩
    exact (eq_div_iff hΔ.ne').mpr hEq

/-- Joint spectrum–cutoff scale invariance: rescaling `eigs ↦ s² • eigs` and `Lam ↦ s * Lam`
(`s ≠ 0`) leaves `spectralAction` strictly invariant. -/
theorem spectralAction_joint_scale_invariant {n : ℕ} (f : ℝ → ℝ) (eigs : Fin n → ℝ)
    {s : ℝ} (hs : s ≠ 0) (Lam : ℝ) :
    spectralAction f (fun i => s ^ 2 * eigs i) (s * Lam) = spectralAction f eigs Lam := by
  unfold spectralAction
  apply Finset.sum_congr rfl
  intro i _
  rw [mul_pow, mul_div_mul_left _ _ (pow_ne_zero 2 hs)]

/-- **Affine-Profile Spectral-Action Gauge Blindness**:
for ANY affine cutoff profile `f u = c0 + c1 * u`, `spectralAction f eigs Lam = n * c0 +
(c1 / Lam²) * ∑ i, eigs i`, so whenever two gauge configurations share the same first moment
`∑ i, eigs₁ i = ∑ i, eigs₂ i` (as guaranteed universally for `Tr(D[U]† D[U])` by Pillar 2A!),
their affine spectral actions are IDENTICAL! -/
theorem spectralAction_affine_profile_gauge_blind {n : ℕ} (c0 c1 Lam : ℝ)
    (eigs₁ eigs₂ : Fin n → ℝ) :
    spectralAction (fun u => c0 + c1 * u) eigs₁ Lam =
        (n : ℝ) * c0 + (c1 / Lam ^ 2) * ∑ i : Fin n, eigs₁ i ∧
      ((∑ i : Fin n, eigs₁ i = ∑ i : Fin n, eigs₂ i) →
        spectralAction (fun u => c0 + c1 * u) eigs₁ Lam =
          spectralAction (fun u => c0 + c1 * u) eigs₂ Lam) := by
  have hform : ∀ eigs : Fin n → ℝ,
      spectralAction (fun u => c0 + c1 * u) eigs Lam =
        (n : ℝ) * c0 + (c1 / Lam ^ 2) * ∑ i : Fin n, eigs i := by
    intro eigs
    unfold spectralAction
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_fin, nsmul_eq_mul, Finset.mul_sum]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    ring
  exact ⟨hform eigs₁, fun hsum => by rw [hform eigs₁, hform eigs₂, hsum]⟩

/-- Monotonicity of `spectralAction` in the UV cutoff `Lam > 0` for any antitone (decreasing)
cutoff function `f` on `[0, ∞)` (e.g., heat-kernel `exp(-u)` or smooth step). -/
theorem spectralAction_mono_in_Lam_of_antitone {n : ℕ} {f : ℝ → ℝ}
    (hanti : AntitoneOn f (Set.Ici 0)) {eigs : Fin n → ℝ} (heigs : ∀ i, 0 ≤ eigs i)
    {Lam₁ Lam₂ : ℝ} (hL1 : 0 < Lam₁) (hle : Lam₁ ≤ Lam₂) :
    spectralAction f eigs Lam₁ ≤ spectralAction f eigs Lam₂ := by
  have hL2 : 0 < Lam₂ := lt_of_lt_of_le hL1 hle
  have hsq : Lam₁ ^ 2 ≤ Lam₂ ^ 2 := by nlinarith
  unfold spectralAction
  refine Finset.sum_le_sum fun i _ => hanti ?_ ?_ ?_
  · exact Set.mem_Ici.mpr (div_nonneg (heigs i) (sq_nonneg Lam₂))
  · exact Set.mem_Ici.mpr (div_nonneg (heigs i) (sq_nonneg Lam₁))
  · exact div_le_div_of_nonneg_left (heigs i) (sq_pos_of_pos hL1) hsq

end FlatPlateauDiscreteNoGo

/-! ### 2C. Exact Continuum Seeley–DeWitt Cutoff-Rescaling No-Go (`hep-th/9606001` Eq. 2.26–2.27) -/

section ContinuumSeeleyDeWittNoGo

/-- Continuum Chamseddine–Connes induced inverse Newton constant (`hep-th/9606001` Eq. 2.26):
`ccInvG0 N f2 Lam = N * Lam ^ 2 * f2 / (24 * π ^ 2)` (with `f₂ = ∫ f(u) du`). -/
def ccInvG0 (N f2 Lam : ℝ) : ℝ :=
  N * Lam ^ 2 * f2 / (24 * Real.pi ^ 2)

/-- Continuum Chamseddine–Connes induced inverse squared gauge coupling (`hep-th/9606001` Eq. 2.27):
`ccInvGsq f4 = f4 / (12 * π ^ 2)` (with `f₄ = f(0)`). -/
def ccInvGsq (f4 : ℝ) : ℝ :=
  f4 / (12 * Real.pi ^ 2)

/-- Dimensionless gravity-to-gauge coupling ratio in the continuum spectral action:
`ccGravToGaugeRatio N f2 f4 Lam = ccInvG0 N f2 Lam / ccInvGsq f4`. -/
def ccGravToGaugeRatio (N f2 f4 Lam : ℝ) : ℝ :=
  ccInvG0 N f2 Lam / ccInvGsq f4

/-- Exact continuum Landau heat-kernel Seeley–DeWitt coefficient for 4D staggered fermions:
`ccStagC4 = 1 / (3 * π ^ 2)`. -/
def ccStagC4 : ℝ :=
  1 / (3 * Real.pi ^ 2)

/-- Exact 1-loop QED continuum coefficient per single Dirac flavor: `1 / (12 * π ^ 2)`. -/
def ccDiracOneLoopQED : ℝ :=
  1 / (12 * Real.pi ^ 2)

/-- **Exact Algebraic Simplification of `ccGravToGaugeRatio` (`π²` Cancellation)**:
for ALL `N, f2, f4, Lam : ℝ`,
`ccGravToGaugeRatio N f2 f4 Lam = (N * Lam ^ 2 * f2) / (2 * f4)`! -/
theorem ccGravToGaugeRatio_exact (N f2 f4 Lam : ℝ) :
    ccGravToGaugeRatio N f2 f4 Lam = (N * Lam ^ 2 * f2) / (2 * f4) := by
  unfold ccGravToGaugeRatio ccInvG0 ccInvGsq
  have hpi : Real.pi ^ 2 ≠ 0 := pow_ne_zero 2 Real.pi_ne_zero
  by_cases hf4 : f4 = 0
  · subst hf4; simp
  · field_simp [hpi, hf4]
    ring

/-- **Exact Quadratic Cutoff-Rescaling Law (`Λ ↦ s * Λ`)**:
rescaling the spectral-action UV cutoff `Lam ↦ s * Lam` rescales `ccInvG0` AND
`ccGravToGaugeRatio` by exact `s²`, while leaving `ccInvGsq f4` completely invariant! -/
theorem ccGravToGaugeRatio_cutoff_rescaling (N f2 f4 Lam s : ℝ) :
    ccInvG0 N f2 (s * Lam) = s ^ 2 * ccInvG0 N f2 Lam ∧
      ccGravToGaugeRatio N f2 f4 (s * Lam) = s ^ 2 * ccGravToGaugeRatio N f2 f4 Lam := by
  constructor
  · unfold ccInvG0; ring
  · rw [ccGravToGaugeRatio_exact, ccGravToGaugeRatio_exact]; ring

/-- **Exact Profile-Rescaling Homogeneity vs. Gravity-to-Gauge Invariance**:
under `f ↦ α • f` (`(f2, f4) ↦ (α * f2, α * f4)`):
- `ccInvG0` and `ccInvGsq` both scale linearly by `α`;
- `ccGravToGaugeRatio` cancels `α` identically for all `α ≠ 0`! -/
theorem cc_profile_rescaling_laws (N f2 f4 Lam α : ℝ) :
    ccInvG0 N (α * f2) Lam = α * ccInvG0 N f2 Lam ∧
      ccInvGsq (α * f4) = α * ccInvGsq f4 ∧
      (α ≠ 0 → ccGravToGaugeRatio N (α * f2) (α * f4) Lam = ccGravToGaugeRatio N f2 f4 Lam) := by
  refine ⟨by unfold ccInvG0; ring, by unfold ccInvGsq; ring, fun hα => ?_⟩
  rw [ccGravToGaugeRatio_exact, ccGravToGaugeRatio_exact]
  have hlhs : N * Lam ^ 2 * (α * f2) = α * (N * Lam ^ 2 * f2) := by ring
  have hrhs : 2 * (α * f4) = α * (2 * f4) := by ring
  rw [hlhs, hrhs, mul_div_mul_left _ _ hα]

/-- **Exact Profile-Moment Freedom for `ccGravToGaugeRatio` (`f₂` Dial)**:
for ANY target gravity-to-gauge ratio `R_target > 0`, ANY `N > 0`, `Lam > 0`, and `f4 > 0`,
there exists a UNIQUE positive moment `f2 > 0` achieving `ccGravToGaugeRatio N f2 f4 Lam = R_target`! -/
theorem ccGravToGaugeRatio_moment_freedom {N Lam f4 R_target : ℝ}
    (hN : 0 < N) (hLam : 0 < Lam) (hf4 : 0 < f4) (hR : 0 < R_target) :
    ∃! f2 : ℝ, 0 < f2 ∧ ccGravToGaugeRatio N f2 f4 Lam = R_target := by
  have hden : 0 < N * Lam ^ 2 := by positivity
  refine ⟨2 * f4 * R_target / (N * Lam ^ 2), ⟨by positivity, ?_⟩, ?_⟩
  · rw [ccGravToGaugeRatio_exact]
    field_simp [hN.ne', hLam.ne', hf4.ne']
  · rintro f2 ⟨_, hEq⟩
    rw [ccGravToGaugeRatio_exact] at hEq
    have hmul : N * Lam ^ 2 * f2 = R_target * (2 * f4) :=
      (div_eq_iff (by positivity : 2 * f4 ≠ 0)).mp hEq
    exact (eq_div_iff hden.ne').mpr (by linarith)

/-- **Exact Profile-Moment Freedom for `ccInvGsq` (`f₄` Dial) & Simultaneous `(f₂, f₄)` Realizability**:
1. For ANY target `g0_inv_sq > 0`, there exists a UNIQUE `f4 > 0` (`= 12 π² g0_inv_sq`) achieving
   `ccInvGsq f4 = g0_inv_sq`;
2. For ANY pair of positive targets `(invG0_target, invGsq_target) > 0` (`N > 0, Lam > 0`), there
   exists a UNIQUE positive pair `(f2, f4)` realizing BOTH `ccInvG0 N f2 Lam = invG0_target` AND
   `ccInvGsq f4 = invGsq_target` simultaneously! -/
theorem ccInvGsq_and_joint_moment_freedom :
    (∀ g0_inv_sq : ℝ, 0 < g0_inv_sq → ∃! f4 : ℝ, 0 < f4 ∧ ccInvGsq f4 = g0_inv_sq) ∧
    (∀ N Lam invG0_target invGsq_target : ℝ,
      0 < N → 0 < Lam → 0 < invG0_target → 0 < invGsq_target →
      ∃ f2 f4 : ℝ, 0 < f2 ∧ 0 < f4 ∧
        ccInvG0 N f2 Lam = invG0_target ∧ ccInvGsq f4 = invGsq_target) := by
  have h12 : (0 : ℝ) < 12 * Real.pi ^ 2 := by positivity
  have h24 : (0 : ℝ) < 24 * Real.pi ^ 2 := by positivity
  constructor
  · intro g0 hg0
    refine ⟨12 * Real.pi ^ 2 * g0, ⟨by positivity, ?_⟩, ?_⟩
    · unfold ccInvGsq; field_simp [h12.ne']
    · rintro f4 ⟨_, hEq⟩
      unfold ccInvGsq at hEq
      have h1 := (div_eq_iff h12.ne').mp hEq
      linarith
  · intro N Lam G0 Gsq hN hLam hG0 hGsq
    refine ⟨24 * Real.pi ^ 2 * G0 / (N * Lam ^ 2), 12 * Real.pi ^ 2 * Gsq,
      by positivity, by positivity, ?_, ?_⟩
    · unfold ccInvG0; field_simp [hN.ne', hLam.ne', h24.ne']
    · unfold ccInvGsq; field_simp [h12.ne']

/-- **Exact Cutoff-Freedom No-Go**:
for any fixed positive `N, f2, f4 > 0` and ANY target ratio `R_target > 0`, there exists a UNIQUE
cutoff `Lam > 0` achieving `ccGravToGaugeRatio N f2 f4 Lam = R_target` (proving `G_N / g²` is
entirely determined by the free cutoff scale `Λ`!). -/
theorem ccGravToGaugeRatio_cutoff_freedom {N f2 f4 R_target : ℝ}
    (hN : 0 < N) (hf2 : 0 < f2) (hf4 : 0 < f4) (hR : 0 < R_target) :
    ∃! Lam : ℝ, 0 < Lam ∧ ccGravToGaugeRatio N f2 f4 Lam = R_target := by
  set L0 : ℝ := Real.sqrt (2 * f4 * R_target / (N * f2))
  have harg : 0 < 2 * f4 * R_target / (N * f2) := by positivity
  have hL0 : 0 < L0 := Real.sqrt_pos.mpr harg
  refine ⟨L0, ⟨hL0, ?_⟩, ?_⟩
  · rw [ccGravToGaugeRatio_exact]
    have hsq : L0 ^ 2 = 2 * f4 * R_target / (N * f2) := Real.sq_sqrt harg.le
    rw [hsq]
    field_simp [hN.ne', hf2.ne', hf4.ne']
  · rintro Lam ⟨hLam, hEq⟩
    rw [ccGravToGaugeRatio_exact] at hEq
    have hsq : Lam ^ 2 = 2 * f4 * R_target / (N * f2) := by
      have h1 : N * Lam ^ 2 * f2 = R_target * (2 * f4) :=
        (div_eq_iff (by positivity : 2 * f4 ≠ 0)).mp hEq
      rw [eq_div_iff (by positivity : N * f2 ≠ 0)]
      linarith
    calc
      Lam = Real.sqrt (Lam ^ 2) := (Real.sqrt_sq hLam.le).symm
      _ = L0 := by rw [hsq]

/-- **Exact Gauge-to-Gauge SM Ratio Double Invariance Under BOTH `Lam ↦ s * Lam` AND `f ↦ α * f`**:
evaluating the induced SM couplings of `NormalizationBounds` with Chamseddine–Connes kernel
`κ = ccInvGsq f4`:
1. `sin²θ_W = 3 / 8` and `g₃² / g₂² = 1` are **100% invariant** under BOTH cutoff rescaling
   `Lam ↦ s * Lam` AND profile rescaling `f4 ↦ α * f4` (`α > 0`);
2. Meanwhile `α_EM⁻¹ = (16 / (9 π)) * N_gen * f4` scales linearly with `f4` (Normalization Wall
   dial!) and realizes ANY `A > 0` via unique `f4 > 0`! -/
theorem cc_sm_gauge_ratios_double_invariance {N_gen f4 α : ℝ}
    (hN : 0 < N_gen) (hf4 : 0 < f4) (hα : 0 < α) (Lam s : ℝ) :
    let κ := ccInvGsq f4
    let κ' := ccInvGsq (α * f4)
    inducedSin2ThetaW N_gen κ κ κ κ κ = 3 / 8 ∧
      inducedG3OverG2Sq N_gen κ κ κ κ = 1 ∧
      inducedSin2ThetaW N_gen κ' κ' κ' κ' κ' = 3 / 8 ∧
      inducedG3OverG2Sq N_gen κ' κ' κ' κ' = 1 ∧
      inducedInvAlphaEM N_gen κ κ κ κ κ = (16 / (9 * Real.pi)) * N_gen * f4 ∧
      inducedInvAlphaEM N_gen κ' κ' κ' κ' κ' = α * inducedInvAlphaEM N_gen κ κ κ κ κ ∧
      (∀ f2 : ℝ, ccInvG0 N_gen f2 (s * Lam) = s ^ 2 * ccInvG0 N_gen f2 Lam) := by
  dsimp only
  have hκ : 0 < ccInvGsq f4 := by unfold ccInvGsq; positivity
  have hκ' : 0 < ccInvGsq (α * f4) := by unfold ccInvGsq; positivity
  have hEM : inducedInvAlphaEM N_gen (ccInvGsq f4) (ccInvGsq f4) (ccInvGsq f4) (ccInvGsq f4)
      (ccInvGsq f4) = (16 / (9 * Real.pi)) * N_gen * f4 := by
    rw [inducedInvAlphaEM_degenerate_exact]
    unfold ccInvGsq
    field_simp [Real.pi_ne_zero]
    ring
  have hEM' : inducedInvAlphaEM N_gen (ccInvGsq (α * f4)) (ccInvGsq (α * f4)) (ccInvGsq (α * f4))
      (ccInvGsq (α * f4)) (ccInvGsq (α * f4)) =
      α * inducedInvAlphaEM N_gen (ccInvGsq f4) (ccInvGsq f4) (ccInvGsq f4) (ccInvGsq f4)
        (ccInvGsq f4) := by
    rw [inducedInvAlphaEM_degenerate_exact, inducedInvAlphaEM_degenerate_exact]
    unfold ccInvGsq
    ring
  exact ⟨(induced_degenerate_kernel_invariance hN hκ).1,
         (induced_degenerate_kernel_invariance hN hκ).2.2.1,
         (induced_degenerate_kernel_invariance hN hκ').1,
         (induced_degenerate_kernel_invariance hN hκ').2.2.1,
         hEM, hEM', fun f2 => (ccGravToGaugeRatio_cutoff_rescaling N_gen f2 f4 Lam s).1⟩

/-- **Exact Continuum Landau Heat-Kernel Seeley–DeWitt Coefficient for Staggered Fermions**:
`ccStagC4 = 1 / (3 * π²) = 4 * (1 / (12 * π²)) = ccInvGsq 4`, matching 4 continuum Dirac tastes ×
1-loop QED `1 / (12 * π²)`, and matching `-beta0Phys (b0Gen 0 4 1)` from `RenormalizationAndRunning`! -/
theorem cc_continuum_landau_staggered_c4_exact :
    ccStagC4 = 4 * ccDiracOneLoopQED ∧
      ccStagC4 = ccInvGsq 4 ∧
      ccDiracOneLoopQED = ccInvGsq 1 ∧
      ccStagC4 = -beta0Phys (b0Gen 0 4 1) ∧
      ccDiracOneLoopQED = -beta0Phys (b0Gen 0 1 1) := by
  unfold ccStagC4 ccDiracOneLoopQED ccInvGsq beta0Phys
  rw [(qed_one_two_loop_exact 4).1, (qed_one_two_loop_exact 1).1]
  have hpi : Real.pi ^ 2 ≠ 0 := pow_ne_zero 2 Real.pi_ne_zero
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> (field_simp [hpi]; try ring)

end ContinuumSeeleyDeWittNoGo

/-! ### 2D. Exact Peschel Binary Entropy, Entanglement Purity, & Mutual-Information Area-Law Cancellation (`arXiv:0905.2562`) -/

section PeschelEntanglementAndMutualInfo

/-- Peschel free-fermion single-mode binary entanglement entropy (`arXiv:0905.2562`):
`binEnt p = -(p log p + (1 - p) log (1 - p))` for `p ∈ (0, 1)`, and `0` for `p ≤ 0 ∨ 1 ≤ p`. -/
def binEnt (p : ℝ) : ℝ :=
  if p ≤ 0 ∨ 1 ≤ p then 0 else -(p * Real.log p + (1 - p) * Real.log (1 - p))

/-- Total Peschel entanglement entropy of a correlation-matrix eigenvalue spectrum `nu : Fin n → ℝ`:
`peschelEntropy nu = ∑ i : Fin n, binEnt (nu i)`. -/
def peschelEntropy {n : ℕ} (nu : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, binEnt (nu i)

/-- Bipartite mutual information `I(A, B) = S(A) + S(B) - S(A ∪ B)`. -/
def mutualInfo (S_A S_B S_AB : ℝ) : ℝ :=
  S_A + S_B - S_AB

/-- Exact boundary and outside-interval vanishing of `binEnt`: `binEnt 0 = 0`, `binEnt 1 = 0`,
and `binEnt p = 0` whenever `p ≤ 0 ∨ 1 ≤ p`. -/
theorem binEnt_endpoints_and_trivial (p : ℝ) :
    binEnt 0 = 0 ∧ binEnt 1 = 0 ∧ (p ≤ 0 ∨ 1 ≤ p → binEnt p = 0) := by
  unfold binEnt
  refine ⟨by norm_num, by norm_num, fun h => if_pos h⟩

/-- **Exact Particle–Hole / Complement Symmetry (`binEnt (1 - p) = binEnt p`)**:
for EVERY real `p : ℝ`, `binEnt (1 - p) = binEnt p`! -/
theorem binEnt_symm (p : ℝ) :
    binEnt (1 - p) = binEnt p := by
  unfold binEnt
  by_cases h : p ≤ 0 ∨ 1 ≤ p
  · have h' : 1 - p ≤ 0 ∨ 1 ≤ 1 - p := by
      rcases h with hle | hge
      · exact Or.inr (by linarith)
      · exact Or.inl (by linarith)
    rw [if_pos h', if_pos h]
  · have h' : ¬ (1 - p ≤ 0 ∨ 1 ≤ 1 - p) := by
      push Not at h ⊢
      exact ⟨by linarith, by linarith⟩
    rw [if_neg h', if_neg h]
    have hsub : 1 - (1 - p) = p := by ring
    rw [hsub]
    ring

/-- **Exact Non-Negativity & Strict Interior Positivity of `binEnt`**:
`0 ≤ binEnt p` for ALL `p : ℝ`, and `0 < binEnt p ↔ 0 < p ∧ p < 1`! -/
theorem binEnt_nonneg_and_pos_iff (p : ℝ) :
    0 ≤ binEnt p ∧ (0 < binEnt p ↔ 0 < p ∧ p < 1) := by
  unfold binEnt
  by_cases h : p ≤ 0 ∨ 1 ≤ p
  · rw [if_pos h]
    refine ⟨le_refl 0, ⟨fun h0 => (lt_irrefl 0 h0).elim, fun ⟨hp0, hp1⟩ => ?_⟩⟩
    rcases h with hle | hge <;> linarith
  · rw [if_neg h]
    push Not at h
    rcases h with ⟨hp0, hp1⟩
    have h1p0 : 0 < 1 - p := by linarith
    have h1p1 : 1 - p < 1 := by linarith
    have hlog1 : Real.log p < 0 := Real.log_neg hp0 hp1
    have hlog2 : Real.log (1 - p) < 0 := Real.log_neg h1p0 h1p1
    have hpos : 0 < -(p * Real.log p + (1 - p) * Real.log (1 - p)) := by
      have ha : p * Real.log p < 0 := mul_neg_of_pos_of_neg hp0 hlog1
      have hb : (1 - p) * Real.log (1 - p) < 0 := mul_neg_of_pos_of_neg h1p0 hlog2
      linarith
    exact ⟨hpos.le, ⟨fun _ => ⟨hp0, hp1⟩, fun _ => hpos⟩⟩

/-- Exact evaluation at the maximally entangled eigenvalue `p = 1 / 2`: `binEnt (1 / 2) = log 2`. -/
theorem binEnt_at_half :
    binEnt (1 / 2) = Real.log 2 := by
  unfold binEnt
  have hnot : ¬ ((1 / 2 : ℝ) ≤ 0 ∨ 1 ≤ (1 / 2 : ℝ)) := by norm_num
  rw [if_neg hnot]
  have hhalf : (1 : ℝ) - 1 / 2 = 1 / 2 := by norm_num
  rw [hhalf, show (1 / 2 : ℝ) = (2 : ℝ)⁻¹ by norm_num, Real.log_inv]
  ring

/-- **Exact Upper Bound `binEnt p ≤ log 2` & Unique Maximizer `p = 1 / 2` (`N11`)**:
for EVERY `p : ℝ`:
1. `binEnt p ≤ Real.log 2`;
2. `binEnt p = Real.log 2 ↔ p = 1 / 2`! -/
theorem binEnt_le_log_two_and_eq_iff (p : ℝ) :
    binEnt p ≤ Real.log 2 ∧ (binEnt p = Real.log 2 ↔ p = 1 / 2) := by
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  by_cases h : p ≤ 0 ∨ 1 ≤ p
  · have hb0 : binEnt p = 0 := (binEnt_endpoints_and_trivial p).2.2 h
    rw [hb0]
    refine ⟨hlog2_pos.le, ⟨fun h0 => (hlog2_pos.ne h0).elim, fun hp => ?_⟩⟩
    rw [hp] at h; norm_num at h
  · push Not at h
    rcases h with ⟨hp0, hp1⟩
    have h1p0 : 0 < 1 - p := by linarith
    have h2p : 0 < 2 * p := by positivity
    have h21p : 0 < 2 * (1 - p) := by positivity
    have hval : binEnt p = -(p * Real.log p + (1 - p) * Real.log (1 - p)) := by
      unfold binEnt; rw [if_neg (by push Not; exact ⟨hp0, hp1⟩)]
    have hgap :
        Real.log 2 - binEnt p =
          -(p * Real.log ((2 * p)⁻¹) + (1 - p) * Real.log ((2 * (1 - p))⁻¹)) := by
      rw [hval, Real.log_inv, Real.log_inv,
        Real.log_mul (by norm_num) hp0.ne',
        Real.log_mul (by norm_num) h1p0.ne']
      ring
    have hkl_le : p * Real.log ((2 * p)⁻¹) + (1 - p) * Real.log ((2 * (1 - p))⁻¹) ≤ 0 := by
      have ha := Real.log_le_sub_one_of_pos (inv_pos.mpr h2p)
      have hb := Real.log_le_sub_one_of_pos (inv_pos.mpr h21p)
      have hpa : p * Real.log ((2 * p)⁻¹) ≤ p * ((2 * p)⁻¹ - 1) :=
        mul_le_mul_of_nonneg_left ha hp0.le
      have hpb : (1 - p) * Real.log ((2 * (1 - p))⁻¹) ≤ (1 - p) * ((2 * (1 - p))⁻¹ - 1) :=
        mul_le_mul_of_nonneg_left hb h1p0.le
      have hsum0 : p * ((2 * p)⁻¹ - 1) + (1 - p) * ((2 * (1 - p))⁻¹ - 1) = 0 := by
        field_simp [hp0.ne', h1p0.ne']; ring
      linarith
    refine ⟨by linarith, ⟨fun heq => ?_, fun hp => by rw [hp, binEnt_at_half]⟩⟩
    by_contra hne
    have hinv_ne : (2 * p)⁻¹ ≠ 1 := by
      intro h1
      have h2 : 2 * p = 1 := inv_eq_one.mp h1
      apply hne; linarith
    have ha_lt : Real.log ((2 * p)⁻¹) < (2 * p)⁻¹ - 1 :=
      Real.log_lt_sub_one_of_pos (inv_pos.mpr h2p) hinv_ne
    have hb_le : Real.log ((2 * (1 - p))⁻¹) ≤ (2 * (1 - p))⁻¹ - 1 :=
      Real.log_le_sub_one_of_pos (inv_pos.mpr h21p)
    have hpa : p * Real.log ((2 * p)⁻¹) < p * ((2 * p)⁻¹ - 1) :=
      mul_lt_mul_of_pos_left ha_lt hp0
    have hpb : (1 - p) * Real.log ((2 * (1 - p))⁻¹) ≤ (1 - p) * ((2 * (1 - p))⁻¹ - 1) :=
      mul_le_mul_of_nonneg_left hb_le h1p0.le
    have hsum0 : p * ((2 * p)⁻¹ - 1) + (1 - p) * ((2 * (1 - p))⁻¹ - 1) = 0 := by
      field_simp [hp0.ne', h1p0.ne']; ring
    linarith

/-- Exact first derivative `d(binEnt)/dp = log ((1 - p) / p)` on `(0, 1)`, positive on
`(0, 1 / 2)`, zero at `1 / 2`, and negative on `(1 / 2, 1)`. -/
theorem binEnt_hasDerivAt_and_slope_signs {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) :
    HasDerivAt binEnt (Real.log ((1 - p) / p)) p ∧
      deriv binEnt p = Real.log ((1 - p) / p) ∧
      (p < 1 / 2 → 0 < deriv binEnt p) ∧
      (p = 1 / 2 → deriv binEnt p = 0) ∧
      (1 / 2 < p → deriv binEnt p < 0) := by
  have h1p : 0 < 1 - p := by linarith
  have hcore : HasDerivAt (fun x : ℝ => -(x * Real.log x + (1 - x) * Real.log (1 - x)))
      (Real.log ((1 - p) / p)) p := by
    have h1 : HasDerivAt (fun x : ℝ => x * Real.log x) (1 * Real.log p + p * p⁻¹) p :=
      (hasDerivAt_id p).mul (Real.hasDerivAt_log hp0.ne')
    have h1sub : HasDerivAt (fun x : ℝ => 1 - x) (-1) p := by
      simpa using (hasDerivAt_id p).const_sub (1 : ℝ)
    have hlog1sub : HasDerivAt (fun x : ℝ => Real.log (1 - x)) (-1 / (1 - p)) p :=
      h1sub.log h1p.ne'
    have h2 : HasDerivAt (fun x : ℝ => (1 - x) * Real.log (1 - x))
        ((-1) * Real.log (1 - p) + (1 - p) * (-1 / (1 - p))) p :=
      h1sub.mul hlog1sub
    convert (h1.add h2).neg using 1
    rw [Real.log_div h1p.ne' hp0.ne']
    field_simp [hp0.ne', h1p.ne']
    ring
  have hd : HasDerivAt binEnt (Real.log ((1 - p) / p)) p := by
    refine hcore.congr_of_eventuallyEq ?_
    filter_upwards [Ioo_mem_nhds hp0 hp1] with x hx
    unfold binEnt
    rw [if_neg (by push Not; exact hx)]
  refine ⟨hd, hd.deriv, fun hlt => ?_, fun heq => ?_, fun hgt => ?_⟩
  · rw [hd.deriv]; exact Real.log_pos ((one_lt_div hp0).mpr (by linarith))
  · rw [hd.deriv, heq]; norm_num
  · rw [hd.deriv]; exact Real.log_neg (div_pos h1p hp0) ((div_lt_one hp0).mpr (by linarith))

/-- Universal Peschel entanglement entropy bounds: `0 ≤ S(A) ≤ n * log 2`, and `S(A) = 0` for
every pure product spectrum (`∀ i, nu i = 0 ∨ nu i = 1`). -/
theorem peschelEntropy_bounds_and_pure_product {n : ℕ} (nu : Fin n → ℝ) :
    0 ≤ peschelEntropy nu ∧
      peschelEntropy nu ≤ (n : ℝ) * Real.log 2 ∧
      ((∀ i : Fin n, nu i ≤ 0 ∨ 1 ≤ nu i) → peschelEntropy nu = 0) := by
  unfold peschelEntropy
  refine ⟨Finset.sum_nonneg fun i _ => (binEnt_nonneg_and_pos_iff (nu i)).1, ?_, fun htriv => ?_⟩
  · calc
      ∑ i : Fin n, binEnt (nu i) ≤ ∑ _i : Fin n, Real.log 2 :=
        Finset.sum_le_sum fun i _ => (binEnt_le_log_two_and_eq_iff (nu i)).1
      _ = (n : ℝ) * Real.log 2 := by simp
  · apply Finset.sum_eq_zero
    intro i _
    exact (binEnt_endpoints_and_trivial (nu i)).2.2 (htriv i)

/-- **Exact Equal-Size Complement Spectrum Purity Theorem (`S(A) = S(A^c)`)**:
if `nu_B i = 1 - nu_A i` for all `i : Fin n`, then `peschelEntropy nu_B = peschelEntropy nu_A`! -/
theorem peschelEntropy_complement_purity {n : ℕ} (nu_A nu_B : Fin n → ℝ)
    (hcomp : ∀ i : Fin n, nu_B i = 1 - nu_A i) :
    peschelEntropy nu_B = peschelEntropy nu_A := by
  unfold peschelEntropy
  apply Finset.sum_congr rfl
  intro i _
  rw [hcomp i, binEnt_symm]

/-- **General Asymmetric-Size Pure-State Complement Purity Theorem (`|A| ≠ |A^c|`, `arXiv:0905.2562`)**:
if subsystem `A` (`nA` modes) and complement `A^c` (`nB` modes) share `k` paired nontrivial modes
(`ι_A : Fin k ↪ Fin nA`, `ι_B : Fin k ↪ Fin nB`) with complementary eigenvalues
`nu_B (ι_B j) = 1 - nu_A (ι_A j)`, while all remaining modes are trivial (`≤ 0` or `≥ 1`, e.g.
pure `0`/`1` modes), then **`peschelEntropy nu_A = peschelEntropy nu_B` IDENTICALLY**! -/
theorem peschelEntropy_complement_purity_with_trivial_modes {nA nB k : ℕ}
    (nu_A : Fin nA → ℝ) (nu_B : Fin nB → ℝ)
    (ι_A : Fin k ↪ Fin nA) (ι_B : Fin k ↪ Fin nB)
    (hpair : ∀ j : Fin k, nu_B (ι_B j) = 1 - nu_A (ι_A j))
    (htrivA : ∀ i : Fin nA, i ∉ Finset.univ.map ι_A → nu_A i ≤ 0 ∨ 1 ≤ nu_A i)
    (htrivB : ∀ i : Fin nB, i ∉ Finset.univ.map ι_B → nu_B i ≤ 0 ∨ 1 ≤ nu_B i) :
    peschelEntropy nu_A = peschelEntropy nu_B := by
  have hA : peschelEntropy nu_A = ∑ j : Fin k, binEnt (nu_A (ι_A j)) := by
    unfold peschelEntropy
    rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.map ι_A))
      (fun i _ hni => (binEnt_endpoints_and_trivial (nu_A i)).2.2 (htrivA i hni)),
      Finset.sum_map]
  have hB : peschelEntropy nu_B = ∑ j : Fin k, binEnt (nu_B (ι_B j)) := by
    unfold peschelEntropy
    rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.map ι_B))
      (fun i _ hni => (binEnt_endpoints_and_trivial (nu_B i)).2.2 (htrivB i hni)),
      Finset.sum_map]
  rw [hA, hB]
  apply Finset.sum_congr rfl
  intro j _
  rw [hpair j, binEnt_symm]

/-- Exact basis-permutation invariance of Peschel entanglement entropy. -/
theorem peschelEntropy_perm_invariant {n : ℕ} (nu : Fin n → ℝ) (σ : Fin n ≃ Fin n) :
    peschelEntropy (nu ∘ σ) = peschelEntropy nu := by
  unfold peschelEntropy
  exact Equiv.sum_comp σ (fun i => binEnt (nu i))

/-- Exact mutual information symmetry, subadditivity equivalence, and pure-state doubling
`I(A, A^c) = 2 S(A)`. -/
theorem mutualInfo_symm_subadditivity_and_pure_state (S_A S_B S_AB : ℝ) :
    mutualInfo S_A S_B S_AB = mutualInfo S_B S_A S_AB ∧
      (0 ≤ mutualInfo S_A S_B S_AB ↔ S_AB ≤ S_A + S_B) ∧
      (S_B = S_A → S_AB = 0 → mutualInfo S_A S_B S_AB = 2 * S_A) := by
  unfold mutualInfo
  refine ⟨by ring, ⟨fun h => by linarith, fun h => by linarith⟩,
    fun h1 h2 => by rw [h1, h2]; ring⟩

/-- **Exact Cancellation of Arbitrary Local Boundary Area-Law Counterterms in Mutual Information**:
for ANY UV area-law coefficient `c_area : ℝ` and ANY disjoint regions `A, B` (whose boundaries
satisfy `∂(A ∪ B) = ∂A ⊔ ∂B`):
1. Scalar form: `c_area * (bdry_A + bdry_B - (bdry_A + bdry_B)) = 0` and
   `mutualInfo (S_A + c_area * bdry_A) (S_B + c_area * bdry_B) (S_AB + c_area * (bdry_A + bdry_B)) = mutualInfo S_A S_B S_AB`;
2. Finite-set form: for ANY disjoint finite boundary edge/plaquette sets `dA dB : Finset α`,
   `c_area * ((dA.card : ℝ) + (dB.card : ℝ) - ((dA ∪ dB).card : ℝ)) = 0` and
   `mutualInfo (S_A + c_area * dA.card) (S_B + c_area * dB.card) (S_AB + c_area * (dA ∪ dB).card) = mutualInfo S_A S_B S_AB`! -/
theorem mutualInfo_area_law_counterterm_cancellation {α : Type*} [DecidableEq α]
    (S_A S_B S_AB c_area bdry_A bdry_B : ℝ)
    {dA dB : Finset α} (hdisj : Disjoint dA dB) :
    c_area * (bdry_A + bdry_B - (bdry_A + bdry_B)) = 0 ∧
      mutualInfo (S_A + c_area * bdry_A) (S_B + c_area * bdry_B)
        (S_AB + c_area * (bdry_A + bdry_B)) = mutualInfo S_A S_B S_AB ∧
      c_area * ((dA.card : ℝ) + (dB.card : ℝ) - ((dA ∪ dB).card : ℝ)) = 0 ∧
      mutualInfo (S_A + c_area * (dA.card : ℝ)) (S_B + c_area * (dB.card : ℝ))
        (S_AB + c_area * ((dA ∪ dB).card : ℝ)) = mutualInfo S_A S_B S_AB := by
  have hcard : ((dA ∪ dB).card : ℝ) = (dA.card : ℝ) + (dB.card : ℝ) := by
    rw [Finset.card_union_of_disjoint hdisj, Nat.cast_add]
  unfold mutualInfo
  refine ⟨by ring, by ring, ?_, ?_⟩
  · rw [hcard]; ring
  · rw [hcard]; ring

/-- Simultaneous cancellation of BOTH arbitrary volume-law (`c_vol * |V|`) AND arbitrary
boundary area-law (`c_area * |∂V|`) UV-divergent counterterms in bipartite mutual information
for disjoint regions `A ∩ B = ∅, ∂A ∩ ∂B = ∅`. -/
theorem mutualInfo_vol_and_area_counterterm_cancellation
    (S_A S_B S_AB c_vol c_area vol_A vol_B bdry_A bdry_B : ℝ) :
    mutualInfo
        (S_A + c_vol * vol_A + c_area * bdry_A)
        (S_B + c_vol * vol_B + c_area * bdry_B)
        (S_AB + c_vol * (vol_A + vol_B) + c_area * (bdry_A + bdry_B)) =
      mutualInfo S_A S_B S_AB := by
  unfold mutualInfo
  ring

end PeschelEntanglementAndMutualInfo

end Pillar2SpectralActionNoGoAndEntanglement

/-! ## Pillar 3 (`N12`): Full 3-Group `U(1)_Y × SU(2)_L × SU(3)_C` Simultaneous GQW Running & `SU(5)` `5`-Plet Invariance -/

section Pillar3ThreeGroupGQWAndSU5Invariance

/-! ### 3A. Exact `SU(5)` `5`-Plet & `10`-Plet Unification, Tong `ℤ_6` Exponential Invariance, & Lattice Normalization -/

section SU5AndLatticeNormalization

/-- GUT-normalized `U(1)_1` Dynkin index of the color-triplet quark component `(1, 3)_{q=2}`
(`Y = 2 / 6 = 1 / 3`, dimension `3`): `(3 / 5) * (3 * (2 / 6)²) = 1 / 5`. -/
def dynkinT1Quark5 : ℝ :=
  (3 / 5 : ℝ) * (3 * (2 / 6 : ℝ) ^ 2)

/-- GUT-normalized `U(1)_1` Dynkin index of the weak-doublet lepton component `(2, 1)_{q=3}`
(`Y = 3 / 6 = 1 / 2`, dimension `2`): `(3 / 5) * (2 * (3 / 6)²) = 3 / 10`. -/
def dynkinT1Lepton5 : ℝ :=
  (3 / 5 : ℝ) * (2 * (3 / 6 : ℝ) ^ 2)

/-- Total GUT-normalized `U(1)_1` Dynkin index of the complete `SU(5)` fundamental `5`-plet
`(1, 3)_{q=2} ⊕ (2, 1)_{q=3}`: `(3 / 5) * (3 * (2 / 6)² + 2 * (3 / 6)²) = 1 / 2`. -/
def dynkinT1_5plet : ℝ :=
  (3 / 5 : ℝ) * (3 * (2 / 6 : ℝ) ^ 2 + 2 * (3 / 6 : ℝ) ^ 2)

/-- `SU(2)_L` Dynkin index of the complete `SU(5)` fundamental `5`-plet (`= 1 / 2`). -/
def dynkinT2_5plet : ℝ := 1 / 2

/-- `SU(3)_C` Dynkin index of the complete `SU(5)` fundamental `5`-plet (`= 1 / 2`). -/
def dynkinT3_5plet : ℝ := 1 / 2

/-- GUT-normalized `U(1)_1` Dynkin index of the `SU(5)` antisymmetric `10`-plet
`(2, 3)_{q=1} ⊕ (1, 3̄)_{q=-4} ⊕ (1, 1)_{q=6}`:
`(3 / 5) * (6 * (1 / 6)² + 3 * (-4 / 6)² + 1 * (6 / 6)²) = 3 / 2`. -/
def dynkinT1_10plet : ℝ :=
  (3 / 5 : ℝ) * (6 * (1 / 6 : ℝ) ^ 2 + 3 * (-(4 / 6) : ℝ) ^ 2 + 1 * (6 / 6 : ℝ) ^ 2)

/-- `SU(2)_L` Dynkin index of the `SU(5)` `10`-plet (`3 * (1 / 2) = 3 / 2`). -/
def dynkinT2_10plet : ℝ := 3 * (1 / 2 : ℝ)

/-- `SU(3)_C` Dynkin index of the `SU(5)` `10`-plet (`2 * (1 / 2) + 1 * (1 / 2) = 3 / 2`). -/
def dynkinT3_10plet : ℝ := 2 * (1 / 2 : ℝ) + 1 * (1 / 2 : ℝ)

/-- Bare lattice `U(1)` coupling at GUT unification with Tong `ℤ_6` integer hypercharge
normalization (`q = 6 Y`): `β₁^{lat}(b₀) = 60 * b₀`. -/
def latBeta1 (b0 : ℝ) : ℝ := 60 * b0

/-- Bare lattice `SU(2)` Wilson coupling at GUT unification: `β₂(b₀) = 4 * b₀`. -/
def latBeta2 (b0 : ℝ) : ℝ := 4 * b0

/-- Bare lattice `SU(3)` Wilson coupling at GUT unification: `β₃(b₀) = 6 * b₀`. -/
def latBeta3 (b0 : ℝ) : ℝ := 6 * b0

/-- Physical inverse-squared hypercharge coupling from integer-normalized `U(1)` lattice coupling:
`g_Y⁻² = β₁^{lat} / 36`. -/
def physInvGY2 (beta1 : ℝ) : ℝ := beta1 / 36

/-- Physical GUT-normalized `U(1)_1` inverse-squared coupling:
`g₁^{GUT,-2} = (3 / 5) * g_Y⁻² = β₁^{lat} / 60`. -/
def physInvG1GUT (beta1 : ℝ) : ℝ := (3 / 5 : ℝ) * physInvGY2 beta1

/-- Physical `SU(2)_L` inverse-squared coupling from Wilson coupling `β₂ = 4 / g₂²`:
`g₂⁻² = β₂ / 4`. -/
def physInvG22 (beta2 : ℝ) : ℝ := beta2 / 4

/-- Physical `SU(3)_C` inverse-squared coupling from Wilson coupling `β₃ = 6 / g₃²`:
`g₃⁻² = β₃ / 6`. -/
def physInvG32 (beta3 : ℝ) : ℝ := beta3 / 6

/-- **Exact `SU(5)` Fundamental `5`-Plet `(1, 3)_{q=2} ⊕ (2, 1)_{q=3}` Dynkin Unification (`N12`)**:
`T₁(5) = (3/5) * (3 * (2/6)² + 2 * (3/6)²) = 1 / 2 = T₂(5) = T₃(5)`,
splitting cleanly into `T₁(quark) = 1 / 5` and `T₁(lepton) = 3 / 10` (`1 / 5 + 3 / 10 = 1 / 2`)! -/
theorem su5_5plet_dynkin_unification :
    dynkinT1Quark5 = 1 / 5 ∧
      dynkinT1Lepton5 = 3 / 10 ∧
      dynkinT1Quark5 + dynkinT1Lepton5 = dynkinT1_5plet ∧
      dynkinT1_5plet = 1 / 2 ∧
      dynkinT1_5plet = dynkinT2_5plet ∧
      dynkinT2_5plet = dynkinT3_5plet := by
  unfold dynkinT1Quark5 dynkinT1Lepton5 dynkinT1_5plet dynkinT2_5plet dynkinT3_5plet
  norm_num

/-- **Exact `SU(5)` `10`-Plet & Complete SM Generation (`5̄ ⊕ 10`) Dynkin Unification**:
`T₁(10) = T₂(10) = T₃(10) = 3 / 2`, and `T_i(5) + T_i(10) = 2` for all `i = 1, 2, 3`! -/
theorem su5_10plet_and_full_gen_unification :
    dynkinT1_10plet = 3 / 2 ∧
      dynkinT1_10plet = dynkinT2_10plet ∧
      dynkinT2_10plet = dynkinT3_10plet ∧
      dynkinT1_5plet + dynkinT1_10plet = 2 ∧
      dynkinT2_5plet + dynkinT2_10plet = 2 ∧
      dynkinT3_5plet + dynkinT3_10plet = 2 := by
  unfold dynkinT1_10plet dynkinT2_10plet dynkinT3_10plet
    dynkinT1_5plet dynkinT2_5plet dynkinT3_5plet
  norm_num

/-- Exact 1-loop Dirac (`Δb_i = -(4 / 3) T_i`) and Weyl (`Δb_i = -(2 / 3) T_i`) beta-function
shifts of the `5`-plet components `(1, 3)_{q=2}` and `(2, 1)_{q=3}`:
- Dirac `(1, 3)_{q=2}`: `(-4 / 15, 0, -2 / 3)`; Dirac `(2, 1)_{q=3}`: `(-2 / 5, -2 / 3, 0)`;
  sum = `(-2 / 3, -2 / 3, -2 / 3)`;
- Weyl `(1, 3)_{q=2}`: `(-2 / 15, 0, -1 / 3)`; Weyl `(2, 1)_{q=3}`: `(-1 / 5, -1 / 3, 0)`;
  sum = `(-1 / 3, -1 / 3, -1 / 3)`! -/
theorem su5_5plet_dirac_and_weyl_beta_shifts :
    (-(4 / 3 : ℝ) * dynkinT1Quark5 = -(4 / 15 : ℝ) ∧
      -(4 / 3 : ℝ) * dynkinT1Lepton5 = -(2 / 5 : ℝ) ∧
      -(4 / 3 : ℝ) * dynkinT1_5plet = -(2 / 3 : ℝ) ∧
      -(4 / 3 : ℝ) * dynkinT1Quark5 + -(4 / 3 : ℝ) * dynkinT1Lepton5 = -(2 / 3 : ℝ)) ∧
    (-(2 / 3 : ℝ) * dynkinT1Quark5 = -(2 / 15 : ℝ) ∧
      -(2 / 3 : ℝ) * dynkinT1Lepton5 = -(1 / 5 : ℝ) ∧
      -(2 / 3 : ℝ) * dynkinT1_5plet = -(1 / 3 : ℝ) ∧
      -(2 / 3 : ℝ) * dynkinT1Quark5 + -(2 / 3 : ℝ) * dynkinT1Lepton5 = -(1 / 3 : ℝ)) := by
  unfold dynkinT1Quark5 dynkinT1Lepton5 dynkinT1_5plet
  norm_num

/-- **Exact Tong `ℤ_6` Exponential Invariance for EVERY `k : ℤ` (`N12`)**:
for ALL integers `k : ℤ`:
1. `exp(i * 2 * (2π k / 6)) * exp(-i * 2π k / 3) = 1` (and conjugate `q = -2` with `+2π k / 3`);
2. `exp(i * 3 * (2π k / 6)) * (-1)^k = 1` (and conjugate `q = -3` with `(-1)^k`)! -/
theorem tong_z6_5plet_exp_invariance (k : ℤ) :
    Complex.exp (Complex.I * 2 * (2 * (Real.pi : ℂ) * (k : ℂ) / 6)) *
        Complex.exp (-Complex.I * 2 * (Real.pi : ℂ) * (k : ℂ) / 3) = 1 ∧
      Complex.exp (Complex.I * (-2) * (2 * (Real.pi : ℂ) * (k : ℂ) / 6)) *
        Complex.exp (Complex.I * 2 * (Real.pi : ℂ) * (k : ℂ) / 3) = 1 ∧
      Complex.exp (Complex.I * 3 * (2 * (Real.pi : ℂ) * (k : ℂ) / 6)) * (-1 : ℂ) ^ k = 1 ∧
      Complex.exp (Complex.I * (-3) * (2 * (Real.pi : ℂ) * (k : ℂ) / 6)) * (-1 : ℂ) ^ k = 1 := by
  have hq1 :
      Complex.exp (Complex.I * 2 * (2 * (Real.pi : ℂ) * (k : ℂ) / 6)) *
        Complex.exp (-Complex.I * 2 * (Real.pi : ℂ) * (k : ℂ) / 3) = 1 := by
    rw [← Complex.exp_add]
    have h0 : Complex.I * 2 * (2 * (Real.pi : ℂ) * (k : ℂ) / 6) +
        -Complex.I * 2 * (Real.pi : ℂ) * (k : ℂ) / 3 = 0 := by ring
    rw [h0, Complex.exp_zero]
  have hq2 :
      Complex.exp (Complex.I * (-2) * (2 * (Real.pi : ℂ) * (k : ℂ) / 6)) *
        Complex.exp (Complex.I * 2 * (Real.pi : ℂ) * (k : ℂ) / 3) = 1 := by
    rw [← Complex.exp_add]
    have h0 : Complex.I * (-2) * (2 * (Real.pi : ℂ) * (k : ℂ) / 6) +
        Complex.I * 2 * (Real.pi : ℂ) * (k : ℂ) / 3 = 0 := by ring
    rw [h0, Complex.exp_zero]
  have hl1 :
      Complex.exp (Complex.I * 3 * (2 * (Real.pi : ℂ) * (k : ℂ) / 6)) * (-1 : ℂ) ^ k = 1 := by
    have harg : Complex.I * 3 * (2 * (Real.pi : ℂ) * (k : ℂ) / 6) =
        (k : ℂ) * ((Real.pi : ℂ) * Complex.I) := by ring
    rw [harg, Complex.exp_int_mul, Complex.exp_pi_mul_I, ← mul_zpow]
    norm_num
  have hl2 :
      Complex.exp (Complex.I * (-3) * (2 * (Real.pi : ℂ) * (k : ℂ) / 6)) * (-1 : ℂ) ^ k = 1 := by
    have harg : Complex.I * (-3) * (2 * (Real.pi : ℂ) * (k : ℂ) / 6) =
        (-k : ℤ) * ((Real.pi : ℂ) * Complex.I) := by push_cast; ring
    rw [harg, Complex.exp_int_mul, Complex.exp_pi_mul_I, _root_.zpow_neg, inv_mul_cancel₀]
    exact zpow_ne_zero k (by norm_num)
  exact ⟨hq1, hq2, hl1, hl2⟩

/-- Direct bridge to `StandardModelQuotientAndScaling.SatisfiesTongZ6` and `smCenterPhase`:
all components of both the `SU(5)` `5`-plet (`(1, 3̄)_{q=2}`, `(2, 1)_{q=3}`) and `5̄`-plet
(`(1, 3)_{q=-2}`, `(2, 1)_{q=-3}`) satisfy `SatisfiesTongZ6` and have trivial `ℤ_6` center
phase `smCenterPhase r k = 1` for EVERY `k : ℕ`! -/
theorem tong_z6_5plet_components_satisfy_tong (k : ℕ) :
    let rep_5q : SMRepCharge := ⟨0, -1, 2⟩
    let rep_5l : SMRepCharge := ⟨1, 0, 3⟩
    let rep_5bq : SMRepCharge := ⟨0, 1, -2⟩
    let rep_5bl : SMRepCharge := ⟨1, 0, -3⟩
    (SatisfiesTongZ6 rep_5q ∧ smCenterPhase rep_5q k = 1) ∧
      (SatisfiesTongZ6 rep_5l ∧ smCenterPhase rep_5l k = 1) ∧
      (SatisfiesTongZ6 rep_5bq ∧ smCenterPhase rep_5bq k = 1) ∧
      (SatisfiesTongZ6 rep_5bl ∧ smCenterPhase rep_5bl k = 1) := by
  have h5q : SatisfiesTongZ6 ⟨0, -1, 2⟩ := by unfold SatisfiesTongZ6; decide
  have h5l : SatisfiesTongZ6 ⟨1, 0, 3⟩ := by unfold SatisfiesTongZ6; decide
  have h5bq : SatisfiesTongZ6 ⟨0, 1, -2⟩ := by unfold SatisfiesTongZ6; decide
  have h5bl : SatisfiesTongZ6 ⟨1, 0, -3⟩ := by unfold SatisfiesTongZ6; decide
  have hpow : ∀ r : SMRepCharge, SatisfiesTongZ6 r → smCenterPhase r k = 1 := by
    intro r hr
    have h1 : smCenterPhase r 1 = 1 := (smCenterPhase_eq_one_iff_tong r).mpr hr
    unfold smCenterPhase at h1 ⊢
    rw [pow_one] at h1
    rw [h1, one_pow]
  exact ⟨⟨h5q, hpow ⟨0, -1, 2⟩ h5q⟩,
         ⟨h5l, hpow ⟨1, 0, 3⟩ h5l⟩,
         ⟨h5bq, hpow ⟨0, 1, -2⟩ h5bq⟩,
         ⟨h5bl, hpow ⟨1, 0, -3⟩ h5bl⟩⟩

/-- Exact Tong `ℤ_6` charge-quantization characterization for color triplets and weak doublets:
`SatisfiesTongZ6 ⟨0, -1, q⟩ ↔ q ≡ 2 [ZMOD 6]` and `SatisfiesTongZ6 ⟨1, 0, q⟩ ↔ q ≡ 3 [ZMOD 6]`
(proving `q = 2` and `q = 3` are the minimal positive `ℤ_6`-consistent hypercharges!). -/
theorem tong_z6_5plet_charge_quantization_iff (q : ℤ) :
    (SatisfiesTongZ6 ⟨0, -1, q⟩ ↔ q ≡ 2 [ZMOD 6]) ∧
      (SatisfiesTongZ6 ⟨1, 0, q⟩ ↔ q ≡ 3 [ZMOD 6]) := by
  unfold SatisfiesTongZ6
  simp

/-- **Exact Lattice-to-Physical Hypercharge Normalization at GUT Unification (`N12`)**:
for ALL `b0 > 0`, setting `β₁^{lat} = 60 b₀, β₂ = 4 b₀, β₃ = 6 b₀` with
`g_Y⁻² = β₁^{lat} / 36, g₂⁻² = β₂ / 4, g₃⁻² = β₃ / 6` yields:
1. `g_Y⁻² = (5 / 3) b₀`, `g₁^{GUT,-2} = g₂⁻² = g₃⁻² = b₀`;
2. **Exact `sin²θ_W = 3 / 8`** and **exact `g₃² / g₂² = 1`**;
3. **Exact `α_EM⁻¹ = (32 π / 3) b₀`**! -/
theorem lattice_to_physical_gut_normalization {b0 : ℝ} (hb0 : 0 < b0) :
    physInvGY2 (latBeta1 b0) = (5 / 3 : ℝ) * b0 ∧
      physInvG1GUT (latBeta1 b0) = b0 ∧
      physInvG22 (latBeta2 b0) = b0 ∧
      physInvG32 (latBeta3 b0) = b0 ∧
      sin2ThetaWFromInv (physInvGY2 (latBeta1 b0)) (physInvG22 (latBeta2 b0)) = 3 / 8 ∧
      g3OverG2SqFromInv (physInvG22 (latBeta2 b0)) (physInvG32 (latBeta3 b0)) = 1 ∧
      invAlphaEMFromInv (physInvGY2 (latBeta1 b0)) (physInvG22 (latBeta2 b0)) =
        (32 * Real.pi / 3 : ℝ) * b0 := by
  simp only [physInvG1GUT, physInvGY2, physInvG22, physInvG32, latBeta1, latBeta2, latBeta3,
    sin2ThetaWFromInv, g3OverG2SqFromInv, invAlphaEMFromInv]
  refine ⟨by ring, by ring, by ring, by ring, ?_, ?_, by ring⟩
  · field_simp [hb0.ne']; ring
  · field_simp [hb0.ne']

/-- **Exact Converse Characterization of the GUT Bare Lattice Coupling Ray `(60, 4, 6)`**:
positive bare lattice couplings `(β₁, β₂, β₃) > 0` yield exact `(sin²θ_W = 3 / 8 ∧ g₃² / g₂² = 1)`
IF AND ONLY IF `β₁ = 15 * β₂ ∧ β₃ = (3 / 2) * β₂` (equivalently
`∃ b₀ > 0, β₁ = latBeta1 b₀ ∧ β₂ = latBeta2 b₀ ∧ β₃ = latBeta3 b₀`)! -/
theorem lattice_beta_gut_ratios_iff {beta1 beta2 beta3 : ℝ}
    (h1 : 0 < beta1) (h2 : 0 < beta2) (h3 : 0 < beta3) :
    (sin2ThetaWFromInv (physInvGY2 beta1) (physInvG22 beta2) = 3 / 8 ∧
        g3OverG2SqFromInv (physInvG22 beta2) (physInvG32 beta3) = 1) ↔
      (beta1 = 15 * beta2 ∧ beta3 = (3 / 2 : ℝ) * beta2) := by
  unfold sin2ThetaWFromInv g3OverG2SqFromInv physInvGY2 physInvG22 physInvG32
  have hsum : 0 < beta1 / 36 + beta2 / 4 := by positivity
  have hb3 : 0 < beta3 / 6 := by positivity
  rw [div_eq_iff hsum.ne', div_eq_one_iff_eq hb3.ne']
  constructor
  · rintro ⟨hs, hr⟩
    exact ⟨by linarith, by linarith⟩
  · rintro ⟨rfl, rfl⟩
    exact ⟨by ring, by ring⟩

/-- Exact lattice-coupling rescaling law: scaling `(β₁, β₂, β₃) ↦ c • (β₁, β₂, β₃)` (`c > 0`)
preserves BOTH `sin²θ_W` and `g₃² / g₂²` identically while scaling `α_EM⁻¹` linearly by `c`! -/
theorem lattice_beta_scale_invariance_vs_alphaEM {c : ℝ} (hc : 0 < c) (beta1 beta2 beta3 : ℝ) :
    sin2ThetaWFromInv (physInvGY2 (c * beta1)) (physInvG22 (c * beta2)) =
        sin2ThetaWFromInv (physInvGY2 beta1) (physInvG22 beta2) ∧
      g3OverG2SqFromInv (physInvG22 (c * beta2)) (physInvG32 (c * beta3)) =
        g3OverG2SqFromInv (physInvG22 beta2) (physInvG32 beta3) ∧
      invAlphaEMFromInv (physInvGY2 (c * beta1)) (physInvG22 (c * beta2)) =
        c * invAlphaEMFromInv (physInvGY2 beta1) (physInvG22 beta2) := by
  have hY : physInvGY2 (c * beta1) = c * physInvGY2 beta1 := by unfold physInvGY2; ring
  have h2 : physInvG22 (c * beta2) = c * physInvG22 beta2 := by unfold physInvG22; ring
  have h3 : physInvG32 (c * beta3) = c * physInvG32 beta3 := by unfold physInvG32; ring
  rw [hY, h2, h3]
  exact ⟨(ratios_fromInv_scale_invariant hc.ne' (physInvGY2 beta1) (physInvG22 beta2)
            (physInvG32 beta3)).1,
         (ratios_fromInv_scale_invariant hc.ne' (physInvGY2 beta1) (physInvG22 beta2)
            (physInvG32 beta3)).2.2.1,
         (invAlphas_fromInv_homogeneous_deg1 c (physInvGY2 beta1) (physInvG22 beta2)
            (physInvG32 beta3)).1⟩

end SU5AndLatticeNormalization

/-! ### 3B. Exact Simultaneous Opposite-Sign 3-Group IR Running & Blocking-Factor Cancellation -/

section ThreeGroupSimultaneousRunning

/-- 1-loop 3-group IR running of GUT-normalized `U(1)_1` inverse squared coupling:
`invG1 b0 B1 t = b0 - B1 * t`. -/
def invG1 (b0 B1 t : ℝ) : ℝ := b0 - B1 * t

/-- 1-loop 3-group IR running of `SU(2)_L` inverse squared coupling:
`invG2 b0 B2 t = b0 - B2 * t`. -/
def invG2 (b0 B2 t : ℝ) : ℝ := b0 - B2 * t

/-- 1-loop 3-group IR running of `SU(3)_C` inverse squared coupling:
`invG3 b0 B3 t = b0 - B3 * t`. -/
def invG3 (b0 B3 t : ℝ) : ℝ := b0 - B3 * t

/-- Electroweak mixing angle `sin²θ_W` from GUT-normalized `(i1 = g₁^{GUT,-2}, i2 = g₂⁻²)`:
`sin2ThetaW_3g i1 i2 = i2 / ((5 / 3) * i1 + i2)`. -/
def sin2ThetaW_3g (i1 i2 : ℝ) : ℝ :=
  i2 / ((5 / 3 : ℝ) * i1 + i2)

/-- Complementary electroweak mixing angle `cos²θ_W` from GUT-normalized `(i1, i2)`:
`cos2ThetaW_3g i1 i2 = ((5 / 3) * i1) / ((5 / 3) * i1 + i2)`. -/
def cos2ThetaW_3g (i1 i2 : ℝ) : ℝ :=
  ((5 / 3 : ℝ) * i1) / ((5 / 3 : ℝ) * i1 + i2)

/-- Strong-to-weak squared coupling ratio `g₃² / g₂² = i2 / i3` from `(i2 = g₂⁻², i3 = g₃⁻²)`. -/
def g32_ratio_3g (i2 i3 : ℝ) : ℝ :=
  i2 / i3

/-- Georgi–Quinn–Weinberg coupling-difference slope ratio `B_GQW = (i2 - i3) / (i1 - i2)`. -/
def bGQW_3g (i1 i2 i3 : ℝ) : ℝ :=
  (i2 - i3) / (i1 - i2)

/-- Absolute electromagnetic inverse fine-structure constant in GUT-normalized 3-group variables:
`invAlphaEM_3g i1 i2 = 4 * π * ((5 / 3) * i1 + i2)`. -/
def invAlphaEM_3g (i1 i2 : ℝ) : ℝ :=
  4 * Real.pi * ((5 / 3 : ℝ) * i1 + i2)

/-- Exact UV boundary evaluations at `t = 0` (`b0 > 0`) and exact bridges to
`NormalizationBounds` and `RenormalizationAndRunning`. -/
theorem three_group_uv_boundary_and_bridges {b0 : ℝ} (hb0 : 0 < b0) (B1 B2 B3 i1 i2 i3 : ℝ) :
    (sin2ThetaW_3g (invG1 b0 B1 0) (invG2 b0 B2 0) = 3 / 8 ∧
      cos2ThetaW_3g (invG1 b0 B1 0) (invG2 b0 B2 0) = 5 / 8 ∧
      g32_ratio_3g (invG2 b0 B2 0) (invG3 b0 B3 0) = 1 ∧
      invAlphaEM_3g (invG1 b0 B1 0) (invG2 b0 B2 0) = (32 * Real.pi / 3 : ℝ) * b0) ∧
    (sin2ThetaW_3g i1 i2 = sin2ThetaWFromInv ((5 / 3 : ℝ) * i1) i2 ∧
      sin2ThetaW_3g i1 i2 = sin2ThetaW i1 i2 ∧
      g32_ratio_3g i2 i3 = g3OverG2SqFromInv i2 i3 ∧
      invAlphaEM_3g i1 i2 = invAlphaEMFromInv ((5 / 3 : ℝ) * i1) i2) := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨rfl, ?_, rfl, rfl⟩⟩
  · unfold sin2ThetaW_3g invG1 invG2; simp only [mul_zero, sub_zero]
    field_simp [hb0.ne']; ring
  · unfold cos2ThetaW_3g invG1 invG2; simp only [mul_zero, sub_zero]
    field_simp [hb0.ne']; ring
  · unfold g32_ratio_3g invG2 invG3; simp only [mul_zero, sub_zero]
    exact div_self hb0.ne'
  · unfold invAlphaEM_3g invG1 invG2; simp only [mul_zero, sub_zero]; ring
  · unfold sin2ThetaW_3g sin2ThetaW invAlphaEM; rw [add_comm]

/-- **Exact Simultaneous Opposite-Sign 3-Group IR Running Theorem (`N12`)**:
whenever `B1 < B2`, `B2 < B3`, `t > 0`, and `invG3 b0 B3 t > 0`:
1. Strict inverse-coupling hierarchy `0 < invG3 < invG2 < invG1`;
2. **Strict downward electroweak running**: `0 < sin2ThetaW_3g < 3 / 8` (and `5 / 8 < cos2ThetaW_3g < 1`);
3. **Strict upward strong-to-weak running**: `1 < g32_ratio_3g`! -/
theorem three_group_simultaneous_opposite_sign_ir_running {b0 B1 B2 B3 t : ℝ}
    (h12 : B1 < B2) (h23 : B2 < B3) (ht : 0 < t) (h3 : 0 < invG3 b0 B3 t) :
    (0 < invG3 b0 B3 t ∧ invG3 b0 B3 t < invG2 b0 B2 t ∧ invG2 b0 B2 t < invG1 b0 B1 t) ∧
      (0 < sin2ThetaW_3g (invG1 b0 B1 t) (invG2 b0 B2 t) ∧
        sin2ThetaW_3g (invG1 b0 B1 t) (invG2 b0 B2 t) < 3 / 8) ∧
      (5 / 8 < cos2ThetaW_3g (invG1 b0 B1 t) (invG2 b0 B2 t) ∧
        cos2ThetaW_3g (invG1 b0 B1 t) (invG2 b0 B2 t) < 1) ∧
      1 < g32_ratio_3g (invG2 b0 B2 t) (invG3 b0 B3 t) := by
  have h32 : invG3 b0 B3 t < invG2 b0 B2 t := by unfold invG3 invG2; nlinarith
  have h21 : invG2 b0 B2 t < invG1 b0 B1 t := by unfold invG2 invG1; nlinarith
  have h2 : 0 < invG2 b0 B2 t := lt_trans h3 h32
  have h1 : 0 < invG1 b0 B1 t := lt_trans h2 h21
  have hden : 0 < (5 / 3 : ℝ) * invG1 b0 B1 t + invG2 b0 B2 t := by positivity
  refine ⟨⟨h3, h32, h21⟩, ⟨div_pos h2 hden, ?_⟩, ⟨?_, ?_⟩, ?_⟩
  · unfold sin2ThetaW_3g
    rw [div_lt_iff₀ hden]; linarith
  · unfold cos2ThetaW_3g
    rw [lt_div_iff₀ hden]; linarith
  · unfold cos2ThetaW_3g
    rw [div_lt_one hden]; linarith
  · unfold g32_ratio_3g
    exact (one_lt_div h3).mpr h32

/-- Exact closed-form deviations of `sin2ThetaW_3g` below `3 / 8` and `g32_ratio_3g` above `1`
along 1-loop 3-group IR running. -/
theorem three_group_exact_deviations_from_gut (b0 B1 B2 B3 t : ℝ)
    (hden : (5 / 3 : ℝ) * invG1 b0 B1 t + invG2 b0 B2 t ≠ 0) (h3 : invG3 b0 B3 t ≠ 0) :
    3 / 8 - sin2ThetaW_3g (invG1 b0 B1 t) (invG2 b0 B2 t) =
        (5 * (B2 - B1) * t) / (8 * ((5 / 3 : ℝ) * invG1 b0 B1 t + invG2 b0 B2 t)) ∧
      g32_ratio_3g (invG2 b0 B2 t) (invG3 b0 B3 t) - 1 =
        ((B3 - B2) * t) / invG3 b0 B3 t := by
  refine ⟨?_, ?_⟩
  · unfold sin2ThetaW_3g
    have h8 : 8 * ((5 / 3 : ℝ) * invG1 b0 B1 t + invG2 b0 B2 t) ≠ 0 :=
      mul_ne_zero (by norm_num) hden
    rw [div_sub_div _ _ (by norm_num) hden, div_eq_div_iff h8 h8]
    unfold invG1 invG2
    ring
  · unfold g32_ratio_3g
    rw [eq_div_iff h3, sub_mul, div_mul_cancel₀ _ h3, one_mul]
    unfold invG2 invG3
    ring

/-- **Strict Monotonicity Along 3-Group IR Flow (`t₁ < t₂`)**:
for `B1 < B2 < B3`, `b0 > 0`, `0 ≤ t₁ < t₂`, and `0 < invG3 b0 B3 t₂`:
- `sin2ThetaW_3g` strictly DECREASES from `t₁` to `t₂`,
- `g32_ratio_3g` strictly INCREASES from `t₁` to `t₂`! -/
theorem three_group_strict_monotonicity_in_t {b0 B1 B2 B3 t₁ t₂ : ℝ}
    (hb0 : 0 < b0) (h12 : B1 < B2) (h23 : B2 < B3)
    (ht1 : 0 ≤ t₁) (hlt : t₁ < t₂) (h3_2 : 0 < invG3 b0 B3 t₂) :
    sin2ThetaW_3g (invG1 b0 B1 t₂) (invG2 b0 B2 t₂) <
        sin2ThetaW_3g (invG1 b0 B1 t₁) (invG2 b0 B2 t₁) ∧
      g32_ratio_3g (invG2 b0 B2 t₁) (invG3 b0 B3 t₁) <
        g32_ratio_3g (invG2 b0 B2 t₂) (invG3 b0 B3 t₂) := by
  have ht2 : 0 < t₂ := lt_of_le_of_lt ht1 hlt
  have h3_1 : 0 < invG3 b0 B3 t₁ := by
    unfold invG3 at h3_2 ⊢
    by_cases hB3 : 0 ≤ B3
    · nlinarith
    · nlinarith
  have h2_1 : 0 < invG2 b0 B2 t₁ := by
    have : invG3 b0 B3 t₁ ≤ invG2 b0 B2 t₁ := by unfold invG3 invG2; nlinarith
    linarith
  have h1_1 : 0 < invG1 b0 B1 t₁ := by
    have : invG2 b0 B2 t₁ ≤ invG1 b0 B1 t₁ := by unfold invG2 invG1; nlinarith
    linarith
  have h2_2 : 0 < invG2 b0 B2 t₂ := by
    have : invG3 b0 B3 t₂ < invG2 b0 B2 t₂ := by unfold invG3 invG2; nlinarith
    linarith
  have h1_2 : 0 < invG1 b0 B1 t₂ := by
    have : invG2 b0 B2 t₂ < invG1 b0 B1 t₂ := by unfold invG2 invG1; nlinarith
    linarith
  have hd1 : 0 < (5 / 3 : ℝ) * invG1 b0 B1 t₁ + invG2 b0 B2 t₁ := by positivity
  have hd2 : 0 < (5 / 3 : ℝ) * invG1 b0 B1 t₂ + invG2 b0 B2 t₂ := by positivity
  constructor
  · unfold sin2ThetaW_3g
    rw [div_lt_div_iff₀ hd2 hd1]
    have hdiff :
        invG2 b0 B2 t₁ * ((5 / 3 : ℝ) * invG1 b0 B1 t₂ + invG2 b0 B2 t₂) -
          invG2 b0 B2 t₂ * ((5 / 3 : ℝ) * invG1 b0 B1 t₁ + invG2 b0 B2 t₁) =
          (5 / 3 : ℝ) * b0 * (B2 - B1) * (t₂ - t₁) := by
      unfold invG1 invG2; ring
    have hpos : 0 < (5 / 3 : ℝ) * b0 * (B2 - B1) * (t₂ - t₁) := by
      have : 0 < B2 - B1 := by linarith
      have : 0 < t₂ - t₁ := by linarith
      positivity
    linarith
  · unfold g32_ratio_3g
    rw [div_lt_div_iff₀ h3_1 h3_2]
    have hdiff :
        invG2 b0 B2 t₂ * invG3 b0 B3 t₁ - invG2 b0 B2 t₁ * invG3 b0 B3 t₂ =
          b0 * (B3 - B2) * (t₂ - t₁) := by
      unfold invG2 invG3; ring
    have hpos : 0 < b0 * (B3 - B2) * (t₂ - t₁) := by
      have : 0 < B3 - B2 := by linarith
      have : 0 < t₂ - t₁ := by linarith
      positivity
    linarith

/-- Exact 3-group RG semigroup composition law across all three gauge sectors simultaneously. -/
theorem three_group_semigroup_flow (b0 B1 B2 B3 t1 t2 : ℝ) :
    invG1 (invG1 b0 B1 t1) B1 t2 = invG1 b0 B1 (t1 + t2) ∧
      invG2 (invG2 b0 B2 t1) B2 t2 = invG2 b0 B2 (t1 + t2) ∧
      invG3 (invG3 b0 B3 t1) B3 t2 = invG3 b0 B3 (t1 + t2) := by
  unfold invG1 invG2 invG3
  exact ⟨by ring, by ring, by ring⟩

/-- **Exact Tree-Level Blocking-Factor Cancellation (`(i₁, i₂, i₃) ↦ R • (i₁, i₂, i₃)`) (`N12`)**:
for ANY nonzero blocking factor `R ≠ 0` (in particular any `R > 0`) and ALL `(i1, i2, i3) : ℝ³`:
1. `sin2ThetaW_3g (R * i1) (R * i2) = sin2ThetaW_3g i1 i2`,
2. `cos2ThetaW_3g (R * i1) (R * i2) = cos2ThetaW_3g i1 i2`,
3. `g32_ratio_3g (R * i2) (R * i3) = g32_ratio_3g i2 i3`,
4. `bGQW_3g (R * i1) (R * i2) (R * i3) = bGQW_3g i1 i2 i3` (**100% INVARIANT!**),
5. while `invAlphaEM_3g (R * i1) (R * i2) = R * invAlphaEM_3g i1 i2`! -/
theorem three_group_blocking_factor_cancellation {R : ℝ} (hR : R ≠ 0) (i1 i2 i3 : ℝ) :
    sin2ThetaW_3g (R * i1) (R * i2) = sin2ThetaW_3g i1 i2 ∧
      cos2ThetaW_3g (R * i1) (R * i2) = cos2ThetaW_3g i1 i2 ∧
      g32_ratio_3g (R * i2) (R * i3) = g32_ratio_3g i2 i3 ∧
      bGQW_3g (R * i1) (R * i2) (R * i3) = bGQW_3g i1 i2 i3 ∧
      invAlphaEM_3g (R * i1) (R * i2) = R * invAlphaEM_3g i1 i2 := by
  unfold sin2ThetaW_3g cos2ThetaW_3g g32_ratio_3g bGQW_3g invAlphaEM_3g
  refine ⟨?_, ?_, ?_, ?_, by ring⟩
  · rw [show (5 / 3 : ℝ) * (R * i1) + R * i2 = R * ((5 / 3 : ℝ) * i1 + i2) by ring,
      mul_div_mul_left _ _ hR]
  · rw [show (5 / 3 : ℝ) * (R * i1) = R * ((5 / 3 : ℝ) * i1) by ring,
      show R * ((5 / 3 : ℝ) * i1) + R * i2 = R * ((5 / 3 : ℝ) * i1 + i2) by ring,
      mul_div_mul_left _ _ hR]
  · rw [mul_div_mul_left _ _ hR]
  · rw [← mul_sub, ← mul_sub, mul_div_mul_left _ _ hR]

/-- **Exact GQW Slope-Ratio Identity (`bGQW_3g = gqwBRatio`)**:
along ANY unified 1-loop 3-group trajectory (`t ≠ 0`), `bGQW_3g` equals `gqwBRatio B1 B2 B3`
identically — canceling BOTH `b0` AND `t` AND any overall loop normalization `c ≠ 0`! -/
theorem three_group_bGQW_equals_gqwBRatio (b0 B1 B2 B3 : ℝ) {t c : ℝ} (ht : t ≠ 0) (hc : c ≠ 0) :
    bGQW_3g (invG1 b0 B1 t) (invG2 b0 B2 t) (invG3 b0 B3 t) = gqwBRatio B1 B2 B3 ∧
      gqwBRatio (c * B1) (c * B2) (c * B3) = gqwBRatio B1 B2 B3 := by
  unfold bGQW_3g invG1 invG2 invG3 gqwBRatio
  constructor
  · have hnum : b0 - B2 * t - (b0 - B3 * t) = (B3 - B2) * t := by ring
    have hden : b0 - B1 * t - (b0 - B2 * t) = (B2 - B1) * t := by ring
    rw [hnum, hden, mul_div_mul_right _ _ ht]
  · rw [← mul_sub, ← mul_sub, mul_div_mul_left _ _ hc]

/-- Exact converse characterization of opposite-sign deviations from GUT `(3 / 8, 1)` for
arbitrary positive 3-group inverse couplings `(i1, i2, i3) > 0`. -/
theorem three_group_opposite_sign_iff {i1 i2 i3 : ℝ} (h1 : 0 < i1) (h2 : 0 < i2) (h3 : 0 < i3) :
    (sin2ThetaW_3g i1 i2 < 3 / 8 ↔ i2 < i1) ∧
      (1 < g32_ratio_3g i2 i3 ↔ i3 < i2) ∧
      (sin2ThetaW_3g i1 i2 = 3 / 8 ↔ i2 = i1) ∧
      (g32_ratio_3g i2 i3 = 1 ↔ i3 = i2) := by
  have hden : 0 < (5 / 3 : ℝ) * i1 + i2 := by positivity
  unfold sin2ThetaW_3g g32_ratio_3g
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [div_lt_iff₀ hden]; constructor <;> intro h <;> linarith
  · rw [one_lt_div h3]
  · rw [div_eq_iff hden.ne']; constructor <;> intro h <;> linarith
  · rw [div_eq_one_iff_eq h3.ne']; exact eq_comm

/-- **Exact Parameter-Free 3-Group RG Trajectory Curve Eliminating `(b₀, t)`**:
for any 3-group triple `(i1, i2, i3)` with `i1 ≠ i2`, `i3 ≠ 0`, `B = bGQW_3g i1 i2 i3 ≠ 0`,
and `g32 = g32_ratio_3g i2 i3`:
`sin2ThetaW_3g i1 i2 = (3 * B * g32) / ((8 * B + 5) * g32 - 5)`,
specializing at `B = 1 / 2` (pure gauge or complete `SU(5)` multiplets!) to
`sin2ThetaW_3g i1 i2 = (3 * g32) / (18 * g32 - 10)`! -/
theorem three_group_parameter_free_trajectory_curve {i1 i2 i3 : ℝ}
    (h12 : i1 - i2 ≠ 0) (h23 : i2 - i3 ≠ 0) (h3 : i3 ≠ 0)
    (hden : (5 / 3 : ℝ) * i1 + i2 ≠ 0) :
    let B := bGQW_3g i1 i2 i3
    let g32 := g32_ratio_3g i2 i3
    sin2ThetaW_3g i1 i2 = (3 * B * g32) / ((8 * B + 5) * g32 - 5) ∧
      (B = 1 / 2 → sin2ThetaW_3g i1 i2 = (3 * g32) / (18 * g32 - 10)) := by
  dsimp only
  set B := bGQW_3g i1 i2 i3
  set g32 := g32_ratio_3g i2 i3
  have hB_ne : B ≠ 0 := div_ne_zero h23 h12
  have hB_eq : B * (i1 - i2) = i2 - i3 := div_mul_cancel₀ (i2 - i3) h12
  have hden2 : (8 * B + 5) * g32 - 5 ≠ 0 := by
    intro h0
    have hcalc : ((8 * B + 5) * g32 - 5) * i3 = 3 * B * ((5 / 3 : ℝ) * i1 + i2) := by
      dsimp [g32]; unfold g32_ratio_3g
      have hsub : (8 * B + 5) * (i2 / i3) * i3 = (8 * B + 5) * i2 := by
        rw [mul_assoc, div_mul_cancel₀ _ h3]
      calc
        ((8 * B + 5) * (i2 / i3) - 5) * i3 = (8 * B + 5) * (i2 / i3) * i3 - 5 * i3 := by ring
        _ = (8 * B + 5) * i2 - 5 * i3 := by rw [hsub]
        _ = 8 * B * i2 + 5 * (i2 - i3) := by ring
        _ = 8 * B * i2 + 5 * (B * (i1 - i2)) := by rw [hB_eq]
        _ = 3 * B * ((5 / 3 : ℝ) * i1 + i2) := by ring
    rw [h0, zero_mul] at hcalc
    exact mul_ne_zero (mul_ne_zero (by norm_num) hB_ne) hden hcalc.symm
  have hmain : sin2ThetaW_3g i1 i2 = (3 * B * g32) / ((8 * B + 5) * g32 - 5) := by
    unfold sin2ThetaW_3g
    rw [div_eq_div_iff hden hden2]
    dsimp [g32]; unfold g32_ratio_3g
    field_simp [h3]
    linear_combination -5 * i2 * hB_eq
  refine ⟨hmain, fun hBhalf => ?_⟩
  rw [hmain, hBhalf]
  have h18 : 18 * g32 - 10 ≠ 0 := by
    rw [hBhalf] at hden2
    have heq : 18 * g32 - 10 = 2 * ((8 * (1 / 2 : ℝ) + 5) * g32 - 5) := by ring
    rw [heq]
    exact mul_ne_zero (by norm_num) hden2
  have h9 : (8 * (1 / 2 : ℝ) + 5) * g32 - 5 ≠ 0 := by rwa [hBhalf] at hden2
  rw [div_eq_div_iff h9 h18]
  ring

/-- Concrete instantiation of simultaneous opposite-sign 3-group IR running for BOTH pure gauge
`(0, 22/3, 11)` AND the `N_gen`-generation 1-Higgs Standard Model `(smB1, smB2, smB3)`. -/
theorem three_group_pure_gauge_and_sm_opposite_sign (b0 N_gen : ℝ) {t : ℝ} (ht : 0 < t) :
    (0 < invG3 b0 11 t →
      sin2ThetaW_3g (invG1 b0 0 t) (invG2 b0 (22 / 3) t) < 3 / 8 ∧
      1 < g32_ratio_3g (invG2 b0 (22 / 3) t) (invG3 b0 11 t)) ∧
    (0 < invG3 b0 (smB3 N_gen) t →
      sin2ThetaW_3g (invG1 b0 (smB1 N_gen 1) t) (invG2 b0 (smB2 N_gen 1) t) < 3 / 8 ∧
      1 < g32_ratio_3g (invG2 b0 (smB2 N_gen 1) t) (invG3 b0 (smB3 N_gen) t)) := by
  constructor
  · intro h3
    have h := three_group_simultaneous_opposite_sign_ir_running (b0 := b0)
      (by norm_num : (0 : ℝ) < 22 / 3) (by norm_num : (22 / 3 : ℝ) < 11) ht h3
    exact ⟨h.2.1.2, h.2.2.2⟩
  · intro h3
    have h12 : smB1 N_gen 1 < smB2 N_gen 1 := by unfold smB1 smB2; linarith
    have h23 : smB2 N_gen 1 < smB3 N_gen := by unfold smB2 smB3; linarith
    have h := three_group_simultaneous_opposite_sign_ir_running (b0 := b0) h12 h23 ht h3
    exact ⟨h.2.1.2, h.2.2.2⟩

/-- **Exact `SU(3)`-Confinement Floor on `sin²θ_W`**:
along any unified 3-group IR trajectory (`B1 < B2 < B3`, `t > 0`, `0 < invG3`) with
`B = gqwBRatio B1 B2 B3 > 0`, `sin2ThetaW_3g` stays strictly ABOVE the exact `g₃⁻² → 0⁺` floor
`3 * B / (8 * B + 5)` (equal to `1 / 6` for pure gauge / complete `SU(5)` multiplets, and
`23 / 134` for 1-Higgs SM)! -/
theorem three_group_sin2_strict_confinement_floor {b0 B1 B2 B3 t : ℝ}
    (h12 : B1 < B2) (h23 : B2 < B3) (ht : 0 < t) (h3 : 0 < invG3 b0 B3 t) :
    let B := gqwBRatio B1 B2 B3
    3 * B / (8 * B + 5) < sin2ThetaW_3g (invG1 b0 B1 t) (invG2 b0 B2 t) ∧
      (B = 1 / 2 → 1 / 6 < sin2ThetaW_3g (invG1 b0 B1 t) (invG2 b0 B2 t)) := by
  dsimp only
  set B := gqwBRatio B1 B2 B3
  have hord := (three_group_simultaneous_opposite_sign_ir_running h12 h23 ht h3).1
  have h2 : 0 < invG2 b0 B2 t := lt_trans hord.1 hord.2.1
  have h1 : 0 < invG1 b0 B1 t := lt_trans h2 hord.2.2
  have hden : 0 < (5 / 3 : ℝ) * invG1 b0 B1 t + invG2 b0 B2 t := by positivity
  have hB_pos : 0 < B := div_pos (by linarith) (by linarith)
  have h8B5 : 0 < 8 * B + 5 := by positivity
  have hB_eq : B * (invG1 b0 B1 t - invG2 b0 B2 t) = invG2 b0 B2 t - invG3 b0 B3 t := by
    have hbg := (three_group_bGQW_equals_gqwBRatio b0 B1 B2 B3 ht.ne' one_ne_zero).1
    unfold bGQW_3g at hbg
    dsimp [B]
    rw [← hbg]
    exact div_mul_cancel₀ _ (by linarith)
  have hlt : 3 * B / (8 * B + 5) < sin2ThetaW_3g (invG1 b0 B1 t) (invG2 b0 B2 t) := by
    unfold sin2ThetaW_3g
    rw [div_lt_div_iff₀ h8B5 hden]
    have hdiff :
        invG2 b0 B2 t * (8 * B + 5) - 3 * B * ((5 / 3 : ℝ) * invG1 b0 B1 t + invG2 b0 B2 t) =
          5 * invG3 b0 B3 t := by
      linear_combination -5 * hB_eq
    linarith
  refine ⟨hlt, fun hBhalf => ?_⟩
  rw [hBhalf] at hlt
  linarith

end ThreeGroupSimultaneousRunning

/-! ### 3C. Complete-`SU(5)`-Multiplet Invariance vs. Incomplete-Multiplet Breaking of `B_GQW` & 3-Group Normalization Wall -/

section CompleteSU5InvarianceAndNormalizationWall

/-- **Exact Pure-Gauge GQW Slope Ratio (`B_GQW(pure_gauge) = 1 / 2`)**:
for pure Yang–Mills `U(1) × SU(2) × SU(3)` (`b₁ = 0, b₂ = 22 / 3, b₃ = 11`),
`gqwBRatio 0 (22 / 3) 11 = (11 - 22 / 3) / (22 / 3 - 0) = 1 / 2`! -/
theorem gqwBRatio_pure_gauge_eq_half :
    gqwBRatio 0 (22 / 3) 11 = 1 / 2 := by
  unfold gqwBRatio
  norm_num

/-- **Universal Complete-Multiplet Uniform-Shift Invariance of `B_GQW`**:
shifting `(b₁, b₂, b₃) ↦ (b₁ - δ, b₂ - δ, b₃ - δ)` by ANY common `δ : ℝ` (as produced by any
complete `SU(5)` representation with `T₁ = T₂ = T₃`) leaves `gqwBRatio` **100% INVARIANT**! -/
theorem gqwBRatio_uniform_shift_invariant (b1 b2 b3 δ : ℝ) :
    gqwBRatio (b1 - δ) (b2 - δ) (b3 - δ) = gqwBRatio b1 b2 b3 := by
  unfold gqwBRatio
  congr 1 <;> ring

/-- **Exact Complete-`SU(5)`-Multiplet Invariance (`B_GQW = 1 / 2`) (`N12`)**:
adding ANY number `n5` of complete `SU(5)` `5`-plets (Dirac: `δ = (2 / 3) n5`, Weyl: `δ = (1 / 3) n5`),
ANY `n10` complete `10`-plets, OR ANY `N_gen` complete Standard Model fermion generations
(`δ = (4 / 3) N_gen`) to pure gauge `(0, 22 / 3, 11)` leaves **`B_GQW = 1 / 2` IDENTICALLY INVARIANT**! -/
theorem gqwBRatio_complete_su5_multiplets_invariant (n5 n10 N_gen : ℝ) :
    gqwBRatio (-(2 / 3 : ℝ) * n5) (22 / 3 - (2 / 3 : ℝ) * n5) (11 - (2 / 3 : ℝ) * n5) = 1 / 2 ∧
      gqwBRatio (-(1 / 3 : ℝ) * n5) (22 / 3 - (1 / 3 : ℝ) * n5) (11 - (1 / 3 : ℝ) * n5) = 1 / 2 ∧
      gqwBRatio (-(4 / 3 : ℝ) * N_gen) (22 / 3 - (4 / 3 : ℝ) * N_gen)
        (11 - (4 / 3 : ℝ) * N_gen) = 1 / 2 ∧
      gqwBRatio (-((2 / 3 : ℝ) * n5 + 2 * n10)) (22 / 3 - ((2 / 3 : ℝ) * n5 + 2 * n10))
        (11 - ((2 / 3 : ℝ) * n5 + 2 * n10)) = 1 / 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · simpa using (gqwBRatio_uniform_shift_invariant 0 (22 / 3) 11 ((2 / 3 : ℝ) * n5)).trans
      gqwBRatio_pure_gauge_eq_half
  · simpa using (gqwBRatio_uniform_shift_invariant 0 (22 / 3) 11 ((1 / 3 : ℝ) * n5)).trans
      gqwBRatio_pure_gauge_eq_half
  · simpa using (gqwBRatio_uniform_shift_invariant 0 (22 / 3) 11 ((4 / 3 : ℝ) * N_gen)).trans
      gqwBRatio_pure_gauge_eq_half
  · simpa using (gqwBRatio_uniform_shift_invariant 0 (22 / 3) 11 ((2 / 3 : ℝ) * n5 + 2 * n10)).trans
      gqwBRatio_pure_gauge_eq_half

/-- **Universal Incomplete-Multiplet `B_GQW` Breaking Discriminant (`3 T₂ - 2 T₃ - T₁`)**:
adding ANY matter sector with Dynkin triple `(T₁, T₂, T₃)` and positive loop-count factor `c > 0`
to pure gauge `(0, 22 / 3, 11)` (with positive denominator `0 < 22 / 3 - c * (T₂ - T₁)`) shifts
`B_GQW` away from `1 / 2` by the exact formula
`gqwBRatio (-c T₁) (22/3 - c T₂) (11 - c T₃) - 1 / 2 = c * (3 T₂ - 2 T₃ - T₁) / (2 * (22/3 - c (T₂ - T₁)))`:
- `< 1 / 2 ↔ 3 T₂ < 2 T₃ + T₁`,
- `= 1 / 2 ↔ 3 T₂ = 2 T₃ + T₁`,
- `> 1 / 2 ↔ 2 T₃ + T₁ < 3 T₂`! -/
theorem gqwBRatio_universal_incomplete_multiplet_criterion {c T1 T2 T3 : ℝ}
    (hc : 0 < c) (hden : 0 < (22 / 3 : ℝ) - c * (T2 - T1)) :
    let B := gqwBRatio (-c * T1) (22 / 3 - c * T2) (11 - c * T3)
    B - 1 / 2 = c * (3 * T2 - 2 * T3 - T1) / (2 * ((22 / 3 : ℝ) - c * (T2 - T1))) ∧
      (B < 1 / 2 ↔ 3 * T2 < 2 * T3 + T1) ∧
      (B = 1 / 2 ↔ 3 * T2 = 2 * T3 + T1) ∧
      (1 / 2 < B ↔ 2 * T3 + T1 < 3 * T2) := by
  dsimp only
  have hshift :
      gqwBRatio (-c * T1) (22 / 3 - c * T2) (11 - c * T3) - 1 / 2 =
        c * (3 * T2 - 2 * T3 - T1) / (2 * ((22 / 3 : ℝ) - c * (T2 - T1))) := by
    unfold gqwBRatio
    have hd1 : (22 / 3 : ℝ) - c * T2 - -c * T1 = (22 / 3 : ℝ) - c * (T2 - T1) := by ring
    rw [hd1, div_sub_div _ _ hden.ne' (by norm_num),
      div_eq_div_iff (mul_ne_zero hden.ne' (by norm_num)) (mul_ne_zero (by norm_num) hden.ne')]
    ring
  have h2d : 0 < 2 * ((22 / 3 : ℝ) - c * (T2 - T1)) := by linarith
  refine ⟨hshift, ?_, ?_, ?_⟩
  · rw [← sub_neg, hshift, div_neg_iff]
    constructor
    · rintro (⟨_, hbad⟩ | ⟨hneg, _⟩)
      · linarith
      · nlinarith
    · intro hlt; exact Or.inr ⟨by nlinarith, h2d⟩
  · rw [← sub_eq_zero, hshift, div_eq_zero_iff]
    constructor
    · intro h
      have hnum : c * (3 * T2 - 2 * T3 - T1) = 0 := h.resolve_right h2d.ne'
      have h0 : 3 * T2 - 2 * T3 - T1 = 0 := (mul_eq_zero.mp hnum).resolve_left hc.ne'
      linarith
    · intro heq; left; rw [show 3 * T2 - 2 * T3 - T1 = 0 by linarith, mul_zero]
  · rw [← sub_pos, hshift, div_pos_iff]
    constructor
    · rintro (⟨hpos, _⟩ | ⟨_, hbad⟩)
      · nlinarith
      · linarith
    · intro hgt; exact Or.inl ⟨by nlinarith, h2d⟩

/-- **Exact Incomplete `quarks_only` (`(1, 3)_{q=2}`) Breaking Theorem (`B_GQW < 1 / 2`) (`N12`)**:
adding `nq > 0` Dirac color-triplet quarks `(1, 3)_{q=2}` (shifting `b₁` by `-4 / 15`, `b₂` by `0`,
`b₃` by `-2 / 3` per Dirac flavor, with `T₁ = 1 / 5, T₂ = 0, T₃ = 1 / 2`):
1. Exact closed form: `gqwBRatio (-(4 / 15) * nq) (22 / 3) (11 - (2 / 3) * nq) = (55 - 10 * nq) / (110 + 4 * nq)`;
2. Exact negative shift: `B_GQW - 1 / 2 = -(12 * nq) / (110 + 4 * nq) < 0`, so **`B_GQW < 1 / 2` STRICTLY** for ALL `nq > 0`!
3. Identical strict decrease `< 1 / 2` for Weyl `(1, 3)_{q=2}` quarks (`Δb = (-2 / 15, 0, -1 / 3)`)! -/
theorem gqwBRatio_incomplete_quarks_only_lt_half {nq : ℝ} (hnq : 0 < nq) :
    gqwBRatio (-(4 / 15 : ℝ) * nq) (22 / 3) (11 - (2 / 3 : ℝ) * nq) =
        (55 - 10 * nq) / (110 + 4 * nq) ∧
      gqwBRatio (-(4 / 15 : ℝ) * nq) (22 / 3) (11 - (2 / 3 : ℝ) * nq) - 1 / 2 =
        -(12 * nq) / (110 + 4 * nq) ∧
      gqwBRatio (-(4 / 15 : ℝ) * nq) (22 / 3) (11 - (2 / 3 : ℝ) * nq) < 1 / 2 ∧
      gqwBRatio (-(2 / 15 : ℝ) * nq) (22 / 3) (11 - (1 / 3 : ℝ) * nq) < 1 / 2 := by
  have hd : 0 < 110 + 4 * nq := by linarith
  have hform : gqwBRatio (-(4 / 15 : ℝ) * nq) (22 / 3) (11 - (2 / 3 : ℝ) * nq) =
      (55 - 10 * nq) / (110 + 4 * nq) := by
    unfold gqwBRatio
    have h1 : (22 / 3 : ℝ) - -(4 / 15 : ℝ) * nq ≠ 0 := by linarith
    rw [div_eq_div_iff h1 hd.ne']; ring
  have hshift : gqwBRatio (-(4 / 15 : ℝ) * nq) (22 / 3) (11 - (2 / 3 : ℝ) * nq) - 1 / 2 =
      -(12 * nq) / (110 + 4 * nq) := by
    rw [hform]; field_simp [hd.ne']; ring
  have hlt_dirac : gqwBRatio (-(4 / 15 : ℝ) * nq) (22 / 3) (11 - (2 / 3 : ℝ) * nq) < 1 / 2 := by
    have hneg : -(12 * nq) / (110 + 4 * nq) < 0 := div_neg_of_neg_of_pos (by linarith) hd
    linarith
  have hlt_weyl : gqwBRatio (-(2 / 15 : ℝ) * nq) (22 / 3) (11 - (1 / 3 : ℝ) * nq) < 1 / 2 := by
    have h := (gqwBRatio_universal_incomplete_multiplet_criterion
      (c := (2 / 3 : ℝ) * nq) (T1 := 1 / 5) (T2 := 0) (T3 := 1 / 2)
      (by positivity) (by linarith)).2.1
    have hrew1 : -((2 / 3 : ℝ) * nq) * (1 / 5 : ℝ) = -(2 / 15 : ℝ) * nq := by ring
    have hrew2 : (22 / 3 : ℝ) - (2 / 3 : ℝ) * nq * 0 = 22 / 3 := by ring
    have hrew3 : (11 : ℝ) - (2 / 3 : ℝ) * nq * (1 / 2 : ℝ) = 11 - (1 / 3 : ℝ) * nq := by ring
    rw [hrew1, hrew2, hrew3] at h
    exact h.mpr (by norm_num)
  exact ⟨hform, hshift, hlt_dirac, hlt_weyl⟩

/-- **Exact Incomplete `leptons_only` (`(2, 1)_{q=3}`) Breaking Theorem (`B_GQW > 1 / 2`) (`N12`)**:
adding `0 < nl < 55 / 2` Dirac weak-doublet leptons `(2, 1)_{q=3}` (`T₁ = 3 / 10, T₂ = 1 / 2, T₃ = 0`,
shifting `b₁` by `-2 / 5`, `b₂` by `-2 / 3`, `b₃` by `0` per Dirac flavor):
1. Exact closed form: `gqwBRatio (-(2 / 5) * nl) (22 / 3 - (2 / 3) * nl) 11 = (55 + 10 * nl) / (110 - 4 * nl)`;
2. Exact positive shift: `B_GQW - 1 / 2 = (12 * nl) / (110 - 4 * nl) > 0`, so **`1 / 2 < B_GQW` STRICTLY**!
3. Identical strict increase `> 1 / 2` for Weyl `(2, 1)_{q=3}` leptons (`0 < nl < 55`)! -/
theorem gqwBRatio_incomplete_leptons_only_gt_half {nl : ℝ} (hnl0 : 0 < nl) (hnl : nl < 55 / 2) :
    gqwBRatio (-(2 / 5 : ℝ) * nl) (22 / 3 - (2 / 3 : ℝ) * nl) 11 =
        (55 + 10 * nl) / (110 - 4 * nl) ∧
      gqwBRatio (-(2 / 5 : ℝ) * nl) (22 / 3 - (2 / 3 : ℝ) * nl) 11 - 1 / 2 =
        (12 * nl) / (110 - 4 * nl) ∧
      1 / 2 < gqwBRatio (-(2 / 5 : ℝ) * nl) (22 / 3 - (2 / 3 : ℝ) * nl) 11 ∧
      1 / 2 < gqwBRatio (-(1 / 5 : ℝ) * nl) (22 / 3 - (1 / 3 : ℝ) * nl) 11 := by
  have hd : 0 < 110 - 4 * nl := by linarith
  have hform : gqwBRatio (-(2 / 5 : ℝ) * nl) (22 / 3 - (2 / 3 : ℝ) * nl) 11 =
      (55 + 10 * nl) / (110 - 4 * nl) := by
    unfold gqwBRatio
    have h1 : (22 / 3 : ℝ) - (2 / 3 : ℝ) * nl - -(2 / 5 : ℝ) * nl ≠ 0 := by linarith
    rw [div_eq_div_iff h1 hd.ne']; ring
  have hshift : gqwBRatio (-(2 / 5 : ℝ) * nl) (22 / 3 - (2 / 3 : ℝ) * nl) 11 - 1 / 2 =
      (12 * nl) / (110 - 4 * nl) := by
    rw [hform, div_sub_div _ _ hd.ne' (by norm_num),
      div_eq_div_iff (mul_ne_zero hd.ne' (by norm_num)) hd.ne']
    ring
  have hgt_dirac : 1 / 2 < gqwBRatio (-(2 / 5 : ℝ) * nl) (22 / 3 - (2 / 3 : ℝ) * nl) 11 := by
    have hpos : 0 < (12 * nl) / (110 - 4 * nl) := div_pos (by linarith) hd
    linarith
  have hgt_weyl : 1 / 2 < gqwBRatio (-(1 / 5 : ℝ) * nl) (22 / 3 - (1 / 3 : ℝ) * nl) 11 := by
    have h := (gqwBRatio_universal_incomplete_multiplet_criterion
      (c := (2 / 3 : ℝ) * nl) (T1 := 3 / 10) (T2 := 1 / 2) (T3 := 0)
      (by positivity) (by linarith)).2.2.2
    have hrew1 : -((2 / 3 : ℝ) * nl) * (3 / 10 : ℝ) = -(1 / 5 : ℝ) * nl := by ring
    have hrew2 : (22 / 3 : ℝ) - (2 / 3 : ℝ) * nl * (1 / 2 : ℝ) = 22 / 3 - (1 / 3 : ℝ) * nl := by ring
    have hrew3 : (11 : ℝ) - (2 / 3 : ℝ) * nl * 0 = 11 := by ring
    rw [hrew1, hrew2, hrew3] at h
    exact h.mpr (by norm_num)
  exact ⟨hform, hshift, hgt_dirac, hgt_weyl⟩

/-- **Exact Opposite-Sign Incomplete Breaking & `5`-Plet Recombination Restoration**:
for any `0 < n < 55 / 2`, `quarks_only` pulls `B_GQW` strictly BELOW `1 / 2`, `leptons_only`
pulls `B_GQW` strictly ABOVE `1 / 2`, and recombining equal numbers `n` of quarks and leptons
into `n` complete `SU(5)` `5`-plets cancels both shifts and restores `B_GQW = 1 / 2` identically! -/
theorem gqwBRatio_quarks_vs_leptons_and_recombination {n : ℝ} (hn0 : 0 < n) (hn : n < 55 / 2) :
    gqwBRatio (-(4 / 15 : ℝ) * n) (22 / 3) (11 - (2 / 3 : ℝ) * n) < 1 / 2 ∧
      1 / 2 < gqwBRatio (-(2 / 5 : ℝ) * n) (22 / 3 - (2 / 3 : ℝ) * n) 11 ∧
      gqwBRatio (-(4 / 15 : ℝ) * n - (2 / 5 : ℝ) * n) (22 / 3 - (2 / 3 : ℝ) * n)
        (11 - (2 / 3 : ℝ) * n) = 1 / 2 := by
  refine ⟨(gqwBRatio_incomplete_quarks_only_lt_half hn0).2.2.1,
          (gqwBRatio_incomplete_leptons_only_gt_half hn0 hn).2.2.1, ?_⟩
  have hsum : -(4 / 15 : ℝ) * n - (2 / 5 : ℝ) * n = -(2 / 3 : ℝ) * n := by ring
  rw [hsum]
  exact (gqwBRatio_complete_su5_multiplets_invariant n 0 0).1

/-- **Exact Higgs-Doublet Incomplete-Multiplet Shift Above `1 / 2` (Bridge to SM `B_SM = 115 / 218`)**:
for ALL `N_gen : ℝ` and `0 < n_H < 110`, adding `n_H` electroweak Higgs doublets `(2, 1)_{q=3}`
breaks `B_GQW` strictly ABOVE `1 / 2` by exact `(3 * n_H) / (110 - n_H)` (`3 / 109` at `n_H = 1`)! -/
theorem gqwBRatio_higgs_doublet_breaks_above_half (N_gen : ℝ) {n_H : ℝ}
    (h0 : 0 < n_H) (h110 : n_H < 110) :
    gqwBRatio (smB1 N_gen n_H) (smB2 N_gen n_H) (smB3 N_gen) - 1 / 2 =
        (3 * n_H) / (110 - n_H) ∧
      1 / 2 < gqwBRatio (smB1 N_gen n_H) (smB2 N_gen n_H) (smB3 N_gen) ∧
      gqwBRatio (smB1 N_gen 1) (smB2 N_gen 1) (smB3 N_gen) - 1 / 2 = 3 / 109 := by
  have hd : 0 < 110 - n_H := by linarith
  have h1 : gqwBRatio (smB1 N_gen n_H) (smB2 N_gen n_H) (smB3 N_gen) - 1 / 2 =
      (3 * n_H) / (110 - n_H) := by
    rw [gqw_B_sm_Ngen_independent N_gen (by linarith)]
    field_simp [hd.ne']; ring
  have h2 : 1 / 2 < gqwBRatio (smB1 N_gen n_H) (smB2 N_gen n_H) (smB3 N_gen) := by
    have hpos : 0 < (3 * n_H) / (110 - n_H) := div_pos (by linarith) hd
    linarith
  have h3 : gqwBRatio (smB1 N_gen 1) (smB2 N_gen 1) (smB3 N_gen) - 1 / 2 = 3 / 109 := by
    rw [gqw_B_sm_Ngen_independent N_gen (by norm_num)]; norm_num
  exact ⟨h1, h2, h3⟩

/-- Complete-`SU(5)` background invariance for incomplete-multiplet breaking: adding ANY `n5`
complete `SU(5)` `5`-plets (or `N_gen` SM generations) on top of incomplete `quarks_only` or
`leptons_only` leaves `B_GQW` strictly unchanged! -/
theorem gqwBRatio_incomplete_with_su5_background (n5 nq nl : ℝ) :
    gqwBRatio (-(4 / 15 : ℝ) * nq - (2 / 3 : ℝ) * n5) (22 / 3 - (2 / 3 : ℝ) * n5)
        (11 - (2 / 3 : ℝ) * nq - (2 / 3 : ℝ) * n5) =
        gqwBRatio (-(4 / 15 : ℝ) * nq) (22 / 3) (11 - (2 / 3 : ℝ) * nq) ∧
      gqwBRatio (-(2 / 5 : ℝ) * nl - (2 / 3 : ℝ) * n5) (22 / 3 - (2 / 3 : ℝ) * nl - (2 / 3 : ℝ) * n5)
        (11 - (2 / 3 : ℝ) * n5) =
        gqwBRatio (-(2 / 5 : ℝ) * nl) (22 / 3 - (2 / 3 : ℝ) * nl) 11 := by
  exact ⟨gqwBRatio_uniform_shift_invariant _ _ _ ((2 / 3 : ℝ) * n5),
         gqwBRatio_uniform_shift_invariant _ _ _ ((2 / 3 : ℝ) * n5)⟩

/-- **Exact 3-Group Normalization Wall Scale-Freedom Theorem (`b₀ ↦ b₀ + Δb`) (`N12`)**:
shifting the UV boundary coupling `b₀ ↦ b₀ + Δb` at ANY fixed `(B1, B2, B3, t)`:
1. Preserves BOTH pairwise running differences `i1 - i2` and `i2 - i3`, and preserves
   `bGQW_3g` **IDENTICALLY**;
2. Shifts `invAlphaEM_3g = 4 π ((5 / 3) i1 + i2)` linearly by EXACT **`(32 π / 3) * Δb`**! -/
theorem three_group_uv_boundary_shift_normalization_wall (b0 Δb B1 B2 B3 t : ℝ) :
    invG1 (b0 + Δb) B1 t - invG2 (b0 + Δb) B2 t = invG1 b0 B1 t - invG2 b0 B2 t ∧
      invG2 (b0 + Δb) B2 t - invG3 (b0 + Δb) B3 t = invG2 b0 B2 t - invG3 b0 B3 t ∧
      bGQW_3g (invG1 (b0 + Δb) B1 t) (invG2 (b0 + Δb) B2 t) (invG3 (b0 + Δb) B3 t) =
        bGQW_3g (invG1 b0 B1 t) (invG2 b0 B2 t) (invG3 b0 B3 t) ∧
      invAlphaEM_3g (invG1 (b0 + Δb) B1 t) (invG2 (b0 + Δb) B2 t) =
        invAlphaEM_3g (invG1 b0 B1 t) (invG2 b0 B2 t) + (32 * Real.pi / 3 : ℝ) * Δb := by
  unfold bGQW_3g invAlphaEM_3g invG1 invG2 invG3
  refine ⟨by ring, by ring, ?_, by ring⟩
  congr 1 <;> ring

/-- **Exact 3-Group `α_EM⁻¹` Realizability at Fixed `B_GQW`**:
for ANY `(b0, B1, B2, B3, t)` and ANY target value `A_target : ℝ`, there exists a UNIQUE UV
boundary shift `Δb : ℝ` dialing `invAlphaEM_3g = A_target` while keeping `bGQW_3g` 100% invariant! -/
theorem three_group_uv_boundary_realizes_any_alphaEM (b0 B1 B2 B3 t A_target : ℝ) :
    ∃! Δb : ℝ,
      invAlphaEM_3g (invG1 (b0 + Δb) B1 t) (invG2 (b0 + Δb) B2 t) = A_target ∧
      bGQW_3g (invG1 (b0 + Δb) B1 t) (invG2 (b0 + Δb) B2 t) (invG3 (b0 + Δb) B3 t) =
        bGQW_3g (invG1 b0 B1 t) (invG2 b0 B2 t) (invG3 b0 B3 t) := by
  have hcoeff : (32 * Real.pi / 3 : ℝ) ≠ 0 := by positivity
  set Δb₀ : ℝ :=
    (A_target - invAlphaEM_3g (invG1 b0 B1 t) (invG2 b0 B2 t)) / (32 * Real.pi / 3)
  refine ⟨Δb₀, ⟨?_, (three_group_uv_boundary_shift_normalization_wall b0 Δb₀ B1 B2 B3 t).2.2.1⟩, ?_⟩
  · rw [(three_group_uv_boundary_shift_normalization_wall b0 Δb₀ B1 B2 B3 t).2.2.2]
    dsimp [Δb₀]
    rw [mul_div_cancel₀ _ hcoeff]
    ring
  · rintro Δb ⟨hEq, _⟩
    rw [(three_group_uv_boundary_shift_normalization_wall b0 Δb B1 B2 B3 t).2.2.2] at hEq
    dsimp [Δb₀]
    rw [eq_div_iff hcoeff]
    linarith

/-- **Weak-Coupling Probe Contraction Under Positive UV Shift (`Δb > 0`)**:
increasing `b0 ↦ b0 + Δb` (`Δb > 0`) at fixed `(B1 < B2 < B3, t > 0, 0 < invG3)` strictly pulls
`sin2ThetaW_3g` UP closer to `3 / 8` and strictly pulls `g32_ratio_3g` DOWN closer to `1`, while
leaving `bGQW_3g` identically unchanged! -/
theorem three_group_uv_shift_weak_coupling_contraction {b0 Δb B1 B2 B3 t : ℝ}
    (h12 : B1 < B2) (h23 : B2 < B3) (ht : 0 < t) (h3 : 0 < invG3 b0 B3 t) (hΔ : 0 < Δb) :
    sin2ThetaW_3g (invG1 b0 B1 t) (invG2 b0 B2 t) <
        sin2ThetaW_3g (invG1 (b0 + Δb) B1 t) (invG2 (b0 + Δb) B2 t) ∧
      sin2ThetaW_3g (invG1 (b0 + Δb) B1 t) (invG2 (b0 + Δb) B2 t) < 3 / 8 ∧
      1 < g32_ratio_3g (invG2 (b0 + Δb) B2 t) (invG3 (b0 + Δb) B3 t) ∧
      g32_ratio_3g (invG2 (b0 + Δb) B2 t) (invG3 (b0 + Δb) B3 t) <
        g32_ratio_3g (invG2 b0 B2 t) (invG3 b0 B3 t) := by
  have h3' : 0 < invG3 (b0 + Δb) B3 t := by unfold invG3 at h3 ⊢; linarith
  have hrun := three_group_simultaneous_opposite_sign_ir_running h12 h23 ht h3
  have hrun' := three_group_simultaneous_opposite_sign_ir_running h12 h23 ht h3'
  have hd : 0 < (5 / 3 : ℝ) * invG1 b0 B1 t + invG2 b0 B2 t := by
    have h2 : 0 < invG2 b0 B2 t := lt_trans hrun.1.1 hrun.1.2.1
    have h1 : 0 < invG1 b0 B1 t := lt_trans h2 hrun.1.2.2
    positivity
  have hd' : 0 < (5 / 3 : ℝ) * invG1 (b0 + Δb) B1 t + invG2 (b0 + Δb) B2 t := by
    have h2' : 0 < invG2 (b0 + Δb) B2 t := lt_trans hrun'.1.1 hrun'.1.2.1
    have h1' : 0 < invG1 (b0 + Δb) B1 t := lt_trans h2' hrun'.1.2.2
    positivity
  refine ⟨?_, hrun'.2.1.2, hrun'.2.2.2, ?_⟩
  · unfold sin2ThetaW_3g
    rw [div_lt_div_iff₀ hd hd']
    have hdiff :
        invG2 (b0 + Δb) B2 t * ((5 / 3 : ℝ) * invG1 b0 B1 t + invG2 b0 B2 t) -
          invG2 b0 B2 t * ((5 / 3 : ℝ) * invG1 (b0 + Δb) B1 t + invG2 (b0 + Δb) B2 t) =
          (5 / 3 : ℝ) * Δb * (B2 - B1) * t := by
      unfold invG1 invG2; ring
    have hpos : 0 < (5 / 3 : ℝ) * Δb * (B2 - B1) * t := by
      have : 0 < B2 - B1 := by linarith
      positivity
    linarith
  · unfold g32_ratio_3g
    rw [div_lt_div_iff₀ h3' h3]
    have hdiff :
        invG2 b0 B2 t * invG3 (b0 + Δb) B3 t - invG2 (b0 + Δb) B2 t * invG3 b0 B3 t =
          Δb * (B3 - B2) * t := by
      unfold invG2 invG3; ring
    have hpos : 0 < Δb * (B3 - B2) * t := by
      have : 0 < B3 - B2 := by linarith
      positivity
    linarith

/-- **Full 4-Way Invariance Symmetry of `bGQW_3g`**:
`bGQW_3g` is simultaneously invariant under (1) UV boundary shift `b₀ ↦ b₀ + Δb`,
(2) tree-level blocking factor `R ≠ 0`, (3) nonzero RG time `t ≠ 0`, and
(4) arbitrary complete `SU(5)` multiplet shift `(B₁, B₂, B₃) ↦ (B₁ - δ, B₂ - δ, B₃ - δ)`! -/
theorem three_group_bGQW_full_four_way_invariance (b0 Δb B1 B2 B3 δ : ℝ)
    {R t : ℝ} (hR : R ≠ 0) (ht : t ≠ 0) :
    bGQW_3g
        (R * invG1 (b0 + Δb) (B1 - δ) t)
        (R * invG2 (b0 + Δb) (B2 - δ) t)
        (R * invG3 (b0 + Δb) (B3 - δ) t) =
      gqwBRatio B1 B2 B3 := by
  rw [(three_group_blocking_factor_cancellation hR _ _ _).2.2.2.1,
    (three_group_bGQW_equals_gqwBRatio (b0 + Δb) (B1 - δ) (B2 - δ) (B3 - δ) ht one_ne_zero).1,
    gqwBRatio_uniform_shift_invariant]

end CompleteSU5InvarianceAndNormalizationWall

end Pillar3ThreeGroupGQWAndSU5Invariance

/-! ## Pillar 4 (`norm004_track2_master_synthesis`): Unified Track 2 (`norm-004`) Synthesis -/

section Pillar4Norm004MasterSynthesis

/-- **Cross-Pillar Normalization-Wall Unification (`N10` + `N11` + `N12`)**:
synthesizes the three complementary mechanisms of Track 2 (`norm-004`):
1. Pauli–Villars UV improvement shifts the bare coupling strictly upward (`betaBarePV > betaEff`)
   at matched IR physics while decoupling as `m_pv → ∞`;
2. Chamseddine–Connes continuum spectral action locks `sin²θ_W = 3 / 8` and `g₃² / g₂² = 1`
   under BOTH `Λ ↦ s Λ` and `f ↦ α f`, while `(f₂, f₄)` freely dial `(G_N⁻¹, g₀⁻²)` and `α_EM⁻¹`;
3. 3-group GQW running preserves `B_GQW = 1 / 2` under complete `SU(5)` multiplets, blocking
   factors `R ≠ 0`, and UV boundary shifts `Δb`, while shifting `α_EM⁻¹` linearly by `(32 π / 3) Δb`! -/
theorem pv_spectral_and_3g_normalization_wall_unification
    {betaEff n_s n_pv m_pv N_gen f2 f4 α Lam s R_target g0_target : ℝ}
    (hs : 0 < n_s) (hpv : 0 < n_pv) (hm : 0 < m_pv)
    (hN : 0 < N_gen) (hf4 : 0 < f4) (hα : 0 < α) (hLam : 0 < Lam)
    (hR : 0 < R_target) (hg0 : 0 < g0_target)
    (b0 Δb n5 : ℝ) {R t : ℝ} (hRne : R ≠ 0) (ht : t ≠ 0) :
    (betaEff < betaBarePV betaEff n_s n_pv m_pv ∧
      betaBarePV betaEff n_s n_pv m_pv + betaIndPV n_s n_pv m_pv = betaEff) ∧
    (ccGravToGaugeRatio N_gen f2 f4 (s * Lam) = s ^ 2 * ccGravToGaugeRatio N_gen f2 f4 Lam ∧
      (∃! f2' : ℝ, 0 < f2' ∧ ccGravToGaugeRatio N_gen f2' f4 Lam = R_target) ∧
      (∃! f4' : ℝ, 0 < f4' ∧ ccInvGsq f4' = g0_target) ∧
      inducedSin2ThetaW N_gen (ccInvGsq (α * f4)) (ccInvGsq (α * f4)) (ccInvGsq (α * f4))
        (ccInvGsq (α * f4)) (ccInvGsq (α * f4)) = 3 / 8) ∧
    (bGQW_3g (R * invG1 (b0 + Δb) (-(2 / 3 : ℝ) * n5) t)
        (R * invG2 (b0 + Δb) (22 / 3 - (2 / 3 : ℝ) * n5) t)
        (R * invG3 (b0 + Δb) (11 - (2 / 3 : ℝ) * n5) t) = 1 / 2 ∧
      invAlphaEM_3g (invG1 (b0 + Δb) (-(2 / 3 : ℝ) * n5) t)
        (invG2 (b0 + Δb) (22 / 3 - (2 / 3 : ℝ) * n5) t) =
        invAlphaEM_3g (invG1 b0 (-(2 / 3 : ℝ) * n5) t)
          (invG2 b0 (22 / 3 - (2 / 3 : ℝ) * n5) t) + (32 * Real.pi / 3 : ℝ) * Δb) := by
  refine ⟨⟨(betaBarePV_gt_betaEff_and_matching betaEff hs hpv hm).2.2,
           (betaBarePV_gt_betaEff_and_matching betaEff hs hpv hm).2.1⟩,
          ⟨(ccGravToGaugeRatio_cutoff_rescaling N_gen f2 f4 Lam s).2,
           ccGravToGaugeRatio_moment_freedom hN hLam hf4 hR,
           ccInvGsq_and_joint_moment_freedom.1 g0_target hg0,
           (cc_sm_gauge_ratios_double_invariance hN hf4 hα Lam s).2.2.1⟩,
          ⟨?_, (three_group_uv_boundary_shift_normalization_wall b0 Δb
            (-(2 / 3 : ℝ) * n5) (22 / 3 - (2 / 3 : ℝ) * n5) (11 - (2 / 3 : ℝ) * n5) t).2.2.2⟩⟩
  have h4 := three_group_bGQW_full_four_way_invariance b0 Δb 0 (22 / 3) 11 ((2 / 3 : ℝ) * n5) hRne ht
  simpa only [zero_sub, neg_mul, gqwBRatio_pure_gauge_eq_half] using h4

/-- **Spectral-Action Blindness vs. Entanglement Counterterm Cancellation Duality (`N11`)**:
combines the discrete spectral-action no-go results (non-Abelian `Tr(D[U]† D[U])` gauge blindness,
4-cycle `k = 1` vs. `k = 2` Wilson plaquette contrast, and flat-plateau zero response) with
free-fermion Peschel entanglement purity (`S(A) = S(A^c)`) and exact mutual-information boundary
area-law counterterm cancellation! -/
theorem spectral_action_vs_entanglement_uv_duality
    {ι α : Type*} [Fintype ι] [DecidableEq α] {Nc n m : ℕ}
    (K : ι → ι → ℂ) (U : ι → ι → Matrix (Fin Nc) (Fin Nc) ℂ)
    (hU : ∀ i j : ι, (U i j)ᴴ * U i j = 1)
    {f : ℝ → ℝ} {c0 Lmax Lam : ℝ} (hflat : ∀ u ∈ Set.Icc (0 : ℝ) 1, f u = c0)
    (eigs : Fin n → ℝ) (heigs : ∀ i, 0 ≤ eigs i ∧ eigs i ≤ Lmax)
    (hLam : 0 < Lam) (hcut : Lmax ≤ Lam ^ 2)
    (nu_A nu_B : Fin m → ℝ) (hcomp : ∀ i : Fin m, nu_B i = 1 - nu_A i)
    (S_A S_B S_AB c_area : ℝ) {dA dB : Finset α} (hdisj : Disjoint dA dB) :
    Matrix.trace ((blockDiracOp K U)ᴴ * blockDiracOp K U) =
        Matrix.trace ((blockDiracOp K (fun _ _ => (1 : Matrix (Fin Nc) (Fin Nc) ℂ)))ᴴ *
          blockDiracOp K (fun _ _ => (1 : Matrix (Fin Nc) (Fin Nc) ℂ))) ∧
      spectralAction f eigs Lam = (n : ℝ) * c0 ∧
      peschelEntropy nu_B = peschelEntropy nu_A ∧
      mutualInfo (S_A + c_area * (dA.card : ℝ)) (S_B + c_area * (dB.card : ℝ))
        (S_AB + c_area * ((dA ∪ dB).card : ℝ)) = mutualInfo S_A S_B S_AB :=
  ⟨(blockDiracOp_trace_sq_gauge_invariant K U hU).2,
   spectralAction_flat_plateau_no_go hflat eigs heigs hLam hcut,
   peschelEntropy_complement_purity nu_A nu_B hcomp,
   (mutualInfo_area_law_counterterm_cancellation S_A S_B S_AB c_area 0 0 hdisj).2.2.2⟩

/-- **Unified Track 2 (`norm-004`) Master Synthesis Theorem (`norm004_track2_master_synthesis`)**:
unifies all three machine-verified pillars of `PauliVillarsAndSpectralNormalization`:
1. **Pillar 1 (`N10`)**: Exact Pauli–Villars determinant cancellation (`detPow / detPow = 1`),
   Hasenfratz negative induced shift (`betaIndPV < 0`) & matched-coupling UV bare shift
   (`betaBarePV > betaEff`) with heavy-mass IR decoupling (`→ 0`), exact `SU(3)` `N_f = 8` sill
   `b₀ = 17 / 3, b₁ = 2 / 3`, `1 / 19` below `153 / 19` vs. `SU(2)` `N_f = 8 ∈ (272 / 49, 11)`,
   walking quadratic touch `deriv (betaWalk c g_star) g_star = 0`, and BKT super-polynomial
   divergence of `xiWalk`;
2. **Pillar 2 (`N11`)**: Exact non-Abelian `Tr(D[U]† D[U])` gauge invariance, Chamseddine–Connes
   flat-plateau discrete no-go `spectralAction = n * c0`, continuum `Λ²` cutoff rescaling &
   `c₄^{stag} = 1 / (3 π²) = 4 * (1 / (12 π²))`, Peschel `binEnt` symmetry & `≤ log 2` bound,
   complement spectrum purity `S(A) = S(A^c)`, and mutual-information area-law cancellation;
3. **Pillar 3 (`N12`)**: Exact `SU(5)` `5`-plet unification `T₁(5) = T₂(5) = T₃(5) = 1 / 2`,
   Tong `ℤ_6` exponential invariance for all `k : ℤ`, lattice GUT normalization
   `(60 b₀, 4 b₀, 6 b₀) ↦ (sin²θ_W = 3 / 8, g₃² / g₂² = 1)`, simultaneous opposite-sign 3-group
   IR running (`sin²θ_W < 3 / 8 ∧ g₃² / g₂² > 1`), tree-level blocking-factor cancellation,
   complete-`SU(5)` `B_GQW = 1 / 2` invariance vs. `quarks_only < 1 / 2 < leptons_only` breaking,
   and the 3-group `(32 π / 3) Δb` Normalization Wall! -/
theorem norm004_track2_master_synthesis
    -- Pillar 1 parameters
    {n_pv : ℕ} {eigs_pv : Fin n_pv → ℝ} (heigs_pv : ∀ i, 0 ≤ eigs_pv i)
    {m_pv0 : ℝ} (hm_pv0 : m_pv0 ≠ 0) (p_pv : ℕ)
    (betaEff : ℝ) {n_s npv_f m_pv : ℝ} (hs : 0 < n_s) (hnpv : 0 < npv_f) (hmpv : 0 < m_pv)
    (c_walk g_star : ℝ) {zeta beta_star : ℝ} (hζ : 0 < zeta) (hbs : beta_star ≠ 0) (k_pow : ℕ)
    -- Pillar 2 parameters
    {ι α : Type*} [Fintype ι] [DecidableEq α] {Nc n_sa m_ent : ℕ}
    (K : ι → ι → ℂ) (U : ι → ι → Matrix (Fin Nc) (Fin Nc) ℂ)
    (hU : ∀ i j : ι, (U i j)ᴴ * U i j = 1)
    {f_sa : ℝ → ℝ} {c0 Lmax Lam_sa : ℝ} (hflat : ∀ u ∈ Set.Icc (0 : ℝ) 1, f_sa u = c0)
    (eigs_sa : Fin n_sa → ℝ) (heigs_sa : ∀ i, 0 ≤ eigs_sa i ∧ eigs_sa i ≤ Lmax)
    (hLam_sa : 0 < Lam_sa) (hcut : Lmax ≤ Lam_sa ^ 2)
    (N_cc f2_cc f4_cc Lam_cc s_cc p_ent : ℝ)
    (nu_A nu_B : Fin m_ent → ℝ) (hcomp : ∀ i : Fin m_ent, nu_B i = 1 - nu_A i)
    (S_A S_B S_AB c_area : ℝ) {dA dB : Finset α} (hdisj : Disjoint dA dB)
    -- Pillar 3 parameters
    (k_z6 : ℤ) {b0_lat b0_run B1 B2 B3 t_run R_blk n_inc : ℝ}
    (hb0_lat : 0 < b0_lat) (hB12 : B1 < B2) (hB23 : B2 < B3) (ht : 0 < t_run)
    (h3 : 0 < invG3 b0_run B3 t_run) (hR : R_blk ≠ 0) (hn0 : 0 < n_inc) (hn55 : n_inc < 55 / 2)
    (n5_su5 Δb_uv : ℝ) :
    -- Pillar 1 (N10)
    (pvDetRatio eigs_pv m_pv0 m_pv0 p_pv = 1 ∧
      betaIndPV n_s npv_f m_pv < 0 ∧
      betaEff < betaBarePV betaEff n_s npv_f m_pv ∧
      Filter.Tendsto (fun m : ℝ => betaIndPV n_s npv_f m) Filter.atTop (nhds 0) ∧
      (b0Fund 3 8 = 17 / 3 ∧ b1Fund 3 8 = 2 / 3 ∧ nfBZ 3 - 8 = 1 / 19 ∧
        nfBZ 2 < 8 ∧ (8 : ℝ) < nfAF 2) ∧
      deriv (betaWalk c_walk g_star) g_star = 0 ∧
      Filter.Tendsto (fun beta : ℝ => |beta / beta_star - 1| ^ k_pow * xiWalk zeta beta_star beta)
        (nhdsWithin beta_star ({beta_star}ᶜ)) Filter.atTop) ∧
    -- Pillar 2 (N11)
    (Matrix.trace ((blockDiracOp K U)ᴴ * blockDiracOp K U) =
        Matrix.trace ((blockDiracOp K (fun _ _ => (1 : Matrix (Fin Nc) (Fin Nc) ℂ)))ᴴ *
          blockDiracOp K (fun _ _ => (1 : Matrix (Fin Nc) (Fin Nc) ℂ))) ∧
      spectralAction f_sa eigs_sa Lam_sa = (n_sa : ℝ) * c0 ∧
      ccGravToGaugeRatio N_cc f2_cc f4_cc (s_cc * Lam_cc) =
        s_cc ^ 2 * ccGravToGaugeRatio N_cc f2_cc f4_cc Lam_cc ∧
      ccStagC4 = 4 * ccDiracOneLoopQED ∧
      (binEnt (1 - p_ent) = binEnt p_ent ∧ 0 ≤ binEnt p_ent ∧ binEnt p_ent ≤ Real.log 2) ∧
      peschelEntropy nu_B = peschelEntropy nu_A ∧
      mutualInfo (S_A + c_area * (dA.card : ℝ)) (S_B + c_area * (dB.card : ℝ))
        (S_AB + c_area * ((dA ∪ dB).card : ℝ)) = mutualInfo S_A S_B S_AB) ∧
    -- Pillar 3 (N12)
    ((dynkinT1_5plet = 1 / 2 ∧ dynkinT1_5plet = dynkinT2_5plet ∧
        dynkinT2_5plet = dynkinT3_5plet) ∧
      (Complex.exp (Complex.I * 2 * (2 * (Real.pi : ℂ) * (k_z6 : ℂ) / 6)) *
          Complex.exp (-Complex.I * 2 * (Real.pi : ℂ) * (k_z6 : ℂ) / 3) = 1 ∧
        Complex.exp (Complex.I * 3 * (2 * (Real.pi : ℂ) * (k_z6 : ℂ) / 6)) * (-1 : ℂ) ^ k_z6 = 1) ∧
      (sin2ThetaWFromInv (physInvGY2 (latBeta1 b0_lat)) (physInvG22 (latBeta2 b0_lat)) = 3 / 8 ∧
        g3OverG2SqFromInv (physInvG22 (latBeta2 b0_lat)) (physInvG32 (latBeta3 b0_lat)) = 1) ∧
      (sin2ThetaW_3g (invG1 b0_run B1 t_run) (invG2 b0_run B2 t_run) < 3 / 8 ∧
        1 < g32_ratio_3g (invG2 b0_run B2 t_run) (invG3 b0_run B3 t_run)) ∧
      bGQW_3g (R_blk * invG1 b0_run B1 t_run) (R_blk * invG2 b0_run B2 t_run)
        (R_blk * invG3 b0_run B3 t_run) = gqwBRatio B1 B2 B3 ∧
      (gqwBRatio (-(2 / 3 : ℝ) * n5_su5) (22 / 3 - (2 / 3 : ℝ) * n5_su5)
          (11 - (2 / 3 : ℝ) * n5_su5) = 1 / 2 ∧
        gqwBRatio (-(4 / 15 : ℝ) * n_inc) (22 / 3) (11 - (2 / 3 : ℝ) * n_inc) < 1 / 2 ∧
        1 / 2 < gqwBRatio (-(2 / 5 : ℝ) * n_inc) (22 / 3 - (2 / 3 : ℝ) * n_inc) 11) ∧
      invAlphaEM_3g (invG1 (b0_run + Δb_uv) B1 t_run) (invG2 (b0_run + Δb_uv) B2 t_run) =
        invAlphaEM_3g (invG1 b0_run B1 t_run) (invG2 b0_run B2 t_run) +
          (32 * Real.pi / 3 : ℝ) * Δb_uv) := by
  exact ⟨⟨(pv_exact_determinant_cancellation heigs_pv hm_pv0 p_pv 0).2.1,
          betaIndPV_neg hs hnpv hmpv,
          (betaBarePV_gt_betaEff_and_matching betaEff hs hnpv hmpv).2.2,
          betaIndPV_heavy_mass_ir_decoupling n_s npv_f,
          ⟨su3_nf8_conformal_sill_exact.1,
           su3_nf8_conformal_sill_exact.2.2.1,
           su3_nf8_conformal_sill_exact.2.2.2.2.2.2.2,
           su3_vs_su2_nf8_conformal_sill_contrast.2.1,
           su3_vs_su2_nf8_conformal_sill_contrast.2.2.1⟩,
          (betaWalk_hasDerivAt_and_quadratic_touch c_walk g_star g_star).2.2.1,
          (xiWalk_dominates_any_power hζ hbs k_pow).1⟩,
         ⟨(blockDiracOp_trace_sq_gauge_invariant K U hU).2,
          spectralAction_flat_plateau_no_go hflat eigs_sa heigs_sa hLam_sa hcut,
          (ccGravToGaugeRatio_cutoff_rescaling N_cc f2_cc f4_cc Lam_cc s_cc).2,
          cc_continuum_landau_staggered_c4_exact.1,
          ⟨binEnt_symm p_ent,
           (binEnt_nonneg_and_pos_iff p_ent).1,
           (binEnt_le_log_two_and_eq_iff p_ent).1⟩,
          peschelEntropy_complement_purity nu_A nu_B hcomp,
          (mutualInfo_area_law_counterterm_cancellation S_A S_B S_AB c_area 0 0 hdisj).2.2.2⟩,
         ⟨⟨su5_5plet_dynkin_unification.2.2.2.1,
           su5_5plet_dynkin_unification.2.2.2.2.1,
           su5_5plet_dynkin_unification.2.2.2.2.2⟩,
          ⟨(tong_z6_5plet_exp_invariance k_z6).1,
           (tong_z6_5plet_exp_invariance k_z6).2.2.1⟩,
          ⟨(lattice_to_physical_gut_normalization hb0_lat).2.2.2.2.1,
           (lattice_to_physical_gut_normalization hb0_lat).2.2.2.2.2.1⟩,
          ⟨(three_group_simultaneous_opposite_sign_ir_running hB12 hB23 ht h3).2.1.2,
           (three_group_simultaneous_opposite_sign_ir_running hB12 hB23 ht h3).2.2.2⟩,
          by rw [(three_group_blocking_factor_cancellation hR _ _ _).2.2.2.1,
                 (three_group_bGQW_equals_gqwBRatio b0_run B1 B2 B3 ht.ne' one_ne_zero).1],
          ⟨(gqwBRatio_complete_su5_multiplets_invariant n5_su5 0 0).1,
           (gqwBRatio_incomplete_quarks_only_lt_half hn0).2.2.1,
           (gqwBRatio_incomplete_leptons_only_gt_half hn0 hn55).2.2.1⟩,
          (three_group_uv_boundary_shift_normalization_wall b0_run Δb_uv B1 B2 B3 t_run).2.2.2⟩⟩

end Pillar4Norm004MasterSynthesis

end
end PauliVillarsAndSpectralNormalization
end WolframGauge
