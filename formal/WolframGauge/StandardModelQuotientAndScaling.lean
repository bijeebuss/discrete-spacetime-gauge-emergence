import Mathlib.Analysis.Complex.Order
import Mathlib.Analysis.SpecialFunctions.Complex.Arg
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Data.Complex.Basic
import Mathlib.Data.Int.ModEq
import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Topology.Order.IntermediateValue
import WolframGauge.ChiralSymmetryAndReggeDynamics
import WolframGauge.ContinuumAndCohomology
import WolframGauge.LatticeGaugeCenter
import WolframGauge.SmokeTest

/-!
# Universal Standard Model Global Gauge Quotients `(U(1) × SU(N)) / ℤ_N ≅ U(N)` & `(U(1) × SU(2) × SU(3)) / ℤ_6`, Local `ℤ_N` / `ℤ_6` Selection Rules & Lepton Quotient-Breaking, Omelyan `2MN`/`4MN` Symplectic Integrators & Hasenbusch Condition-Number Reduction, and Asymptotic-Freedom / Real-Space Static Potential / Finite-Temperature Banks–Casher Inequalities (`B62`)

> **STATUS: PROVED** — All universal Standard Model center-quotient, local `ℤ_N`/`ℤ_6`
> character-orthogonality and lepton quotient-breaking, Omelyan `2MN`/`4MN` minimum-norm
> symplectic integrator & Hasenbusch condition-number reduction, and real-space static potential /
> asymptotic-freedom / finite-temperature Banks–Casher & `ℤ_2`-torsion theorems below are proved
> with zero `sorry`, zero `native_decide`, and strictly standard Lean axioms
> (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Pillar 1 — Standard Model Global Gauge Group Center Quotients `(U(1) × SU(N)) / ℤ_N ≅ U(N)`
   & `(U(1) × SU(2) × SU(3)) / ℤ_6` (`Tong arXiv:1705.01853`, `B57`/`B60`)**:
   - Exact product map `phiUN : (z, U) ↦ z • U` from `U(1) × SU(N)` into `U(N)`: unitarity,
     multiplicativity, adjoint, `det(z • U) = z ^ N`, exact kernel characterization
     `z • U = 1 ↔ U = z⁻¹ • 1 ∧ z ^ N = 1`, exact coset-fiber equivalence, surjectivity onto
     `U(N)` via `N`-th root of `det W`, exact quotient bijection
     `(U(1) × SU(N)) / ℤ_N ≃ U(N)`, and universal quotient factorization property.
   - Standard Model triple-product group `U(1) × SU(2) × SU(3)` and all five fermion
     representations (`q_L`, `u_R`, `d_R`, `l_L`, `e_R`), Higgs `(2, 1)_{+3}`, and `ν_R`: exact
     Tong congruence `q ≡ 3 z₂ - 2 z₃ [ZMOD 6]` (CRT equivalent to `q ≡ z₂ [ZMOD 2] ∧ q ≡ z₃
     [ZMOD 3]`), exact `ℤ_6` generator `ξ_6 = (e^{2πi/6}, -I₂, e^{2πi/3} I₃)` order-6 proof,
     exact subgroup lattice `{1, ℤ_2 = ⟨ξ_6^3⟩, ℤ_3 = ⟨ξ_6^2⟩, ℤ_6 = ⟨ξ_6⟩}`, exact invariance of
     every SM representation under `ξ_6`, exact Dirac quantization condition
     `3 z₂ᵉ z₂ᵐ + 2 z₃ᵉ z₃ᵐ - 6 q g ≡ 0 [ZMOD 6]`, EWSB color-singlet electric-charge
     integrality, and coprime `gcd(2, 3) = 1` breaking upon adding a unit-charge `q₁ = 1` singlet.

2. **Pillar 2 — Exact Local `ℤ_N` & `ℤ_6` Quotient Selection Rules & Lepton Quotient-Breaking
   (`B57` Part C / `B60`)**:
   - Exact finite cyclic root-of-unity character orthogonality (complex exponential and real
     `cos`/`sin` shifted forms) for all `N ≥ 1` and `r : ℤ`.
   - Exact local `ℤ_N` (`N ≥ 2`) quotient vanishing of bare `U(1)` plaquettes and bare `SU(N)`
     fundamental plaquettes, contrasted with exact invariance of both the unified `U(N)` product
     plaquette `W_p = e^{i θ_p} • U_p` and the determinant phase `cos(N θ_p) = Re det(W_p)`.
   - Exact local `ℤ_6` triple-product selection rule for `(q₃, q₂, q₁) = (-2, 3, 6)`: vanishing
     of all bare `U(1)` harmonics `r ∈ {1, 2, 3, 4, 5}`, bare `SU(2)` and bare `SU(3)`
     plaquettes, and exact `ℤ_6` invariance of `cos(6 θ_p)`, `W_{2,p} = e^{3iθ_p} U_{2,p}`,
     `W_{3,p} = e^{-2iθ_p} U_{3,p}`, and the `q_L` tensor-product plaquette.
   - Exact lepton quotient-breaking: a unit-charge `q₁ = 1` Abelian singlet transforms
     nontrivially under `ξ_N` (`N ≥ 2`) and every nontrivial `ξ_6^k` (`1 ≤ k ≤ 5`), breaking both
     complex and real-cosine local quotient invariance.

3. **Pillar 3 — Omelyan `2MN`/`4MN` Symplectic Integrators (`arXiv:hep-lat/0505020`) & Hasenbusch
   Condition-Number Reduction (`arXiv:hep-lat/0107019`, `B57`/`B61`)**:
   - Exact Omelyan `2MN` error functions `α(λ) = (1 - 6λ + 6λ²)/12`, `β(λ) = (1 - 6λ)/24`,
     exact leapfrog error norm `Err₃(1/2)² = 5/576`, exact stationarity cubic
     `48 λ³ - 72 λ² + 38 λ - 5 = 0` with exact sum-of-squares global-minimization identity and
     certified rational bound `Err₃(0.1931833275037836)² < (1/118) * Err₃(1/2)² < (1/115) *
     Err₃(1/2)²` (`> 10.7×` reduction).
   - Universal 4th-order palindromic symplectic integrators `4MN4FP` (9-stage) and `4MN5FV`
     (11-stage): exact drift/kick weight normalization, exact time-reversibility (`momFlip`),
     exact symplecticity in `Sp(2n, ℝ)` and exact Liouville volume preservation (`det J = 1`) for
     arbitrary `m`-step trajectories.
   - Exact Hasenbusch condition-number factorization `κ_UV * κ_IR = κ_bare`, strict double
     improvement `1 < κ_UV, κ_IR < κ_bare`, exact equalization mass
     `m₁* = √(m₀² + m₀ √(Λ + m₀²))` yielding `κ_UV = κ_IR = √(κ_bare)`, exact minimax optimality
     `max(κ_UV, κ_IR) ≥ √(κ_bare)`, geometric-mean chiral-limit bound, and `k`-level ladder
     factorization.

4. **Pillar 4 — Asymptotic-Freedom Scaling, Real-Space Static Potential `V(r)` / String Tension,
   & Finite-Temperature Banks–Casher Inequalities (`B60`/`B61`)**:
   - Exact real-space Polyakov-correlator static potential `V(r) = -(1/T) ln C(r)` and local
     string tension `σ(r₁, r₂)`: non-negativity, strict positivity under strict decay, exact
     telescoping additivity, self-energy normalization invariance `(C_{uv} / (c_u c_v))`, and
     exact Cornell Coulomb-vs-linear concavity/slope separation.
   - Exact 1-loop QCD / Kähler–Dirac asymptotic-freedom threshold (`b₀(N_c, N_f)`): `SU(3)`
     boundary `N_f ≤ 16` (`4` continuum 4-taste KD flavors), `SU(2)` boundary `N_f ≤ 10`, QED
     (`N_c = 0`) IR-freedom, and strict `T`-monotonicity of the antiperiodic Matsubara thermal
     gap `sin(π / T₁) > sin(π / T₂)` (`2 ≤ T₁ < T₂`) and its Banks–Casher thermal ceiling.
   - Exact UV-subtracted Banks–Casher inequalities, Abelian `ℤ_2`-torsion gap-lifting
     suppression, and exact algebraic link to `WolframGauge.hom_zmod2_zmod3_trivial` and the
     `ℝP³` `ℤ_2 ⊂ ℤ_6` selection rule.
-/

namespace WolframGauge
namespace StandardModelQuotientAndScaling

open Matrix
open WolframGauge.LatticeGaugeCenter (IsUnitary isUnitary_one isUnitary_conjTranspose
  isUnitary_mul isUnitary_det_mul_conjTranspose centerMat centerMat_det centerMat_unitary
  centerMat_comm plaqHolonomy)
open WolframGauge.ContinuumAndCohomology (beta0OneLoop beta0OneLoop_pos_iff
  beta0OneLoop_su2_pos_iff beta0OneLoop_su3_pos_iff beta0OneLoop_strictAnti_Nf)
open WolframGauge.ChiralSymmetryAndReggeDynamics (IsUnitMod isUnitMod_ne_zero isUnitMod_one
  isUnitMod_star isUnitMod_mul isUnitMod_zpow prodLink prodLink_isUnitary prodLink_det
  prodLink_det_of_su prodLink_one prodLink_mul prodLink_conjTranspose
  bcCondensate bcCondensate_zero_mass bcCondensate_neg_mass bcCondensate_nonneg
  bcCondensate_pos bcCondensate_antitone_abs bcCondensate_strictAnti_gap_collapse
  bcCondensate_le_of_spectral_gap bcCondensate_matsubara_gap_bound
  matsubara_gap_pos sin_pi_div_strictAnti
  driftStep kickStep momFlip IsTimeReversible driftStep_add driftStep_zero
  kickStep_add kickStep_zero driftStep_isTimeReversible kickStep_isTimeReversible
  isTimeReversible_sandwich isTimeReversible_five_stage isTimeReversible_iterate
  isTimeReversible_bijective leapfrogStep omelyan2MN
  IsSymplectic isSymplectic_one isSymplectic_mul isSymplectic_pow
  det_one_mul det_one_pow driftJac driftJac_isSymplectic driftJac_det
  kickJac kickJac_isSymplectic kickJac_det list_trajectory_symplectic_and_det)

/-! ## Pillar 1: Standard Model Global Gauge Group Center Quotients `(U(1) × SU(N)) / ℤ_N ≅ U(N)` & `(U(1) × SU(2) × SU(3)) / ℤ_6` (`Tong arXiv:1705.01853`, `B57`/`B60`) -/

section Pillar1StandardModelQuotients

/-! ### 1A. Unit-Modulus `U(1)` Helpers, Primitive Roots `ζ_N`, & Exact Quotient `(U(1) × SU(N)) / ℤ_N ≅ U(N)` -/

section ProductMapUN

/-- Special unitary matrix predicate `SU(N)`: unitary with determinant `1`. -/
def IsSU (N : ℕ) (U : Matrix (Fin N) (Fin N) ℂ) : Prop :=
  IsUnitary U ∧ U.det = 1

/-- The identity matrix belongs to `SU(N)`. -/
theorem isSU_one (N : ℕ) : IsSU N (1 : Matrix (Fin N) (Fin N) ℂ) :=
  ⟨isUnitary_one, Matrix.det_one⟩

/-- `SU(N)` is closed under matrix multiplication. -/
theorem isSU_mul {N : ℕ} {U₁ U₂ : Matrix (Fin N) (Fin N) ℂ}
    (h₁ : IsSU N U₁) (h₂ : IsSU N U₂) : IsSU N (U₁ * U₂) :=
  ⟨isUnitary_mul h₁.1 h₂.1, by rw [Matrix.det_mul, h₁.2, h₂.2, mul_one]⟩

/-- `SU(N)` is closed under conjugate transpose (group inverse). -/
theorem isSU_conjTranspose {N : ℕ} {U : Matrix (Fin N) (Fin N) ℂ} (hU : IsSU N U) :
    IsSU N Uᴴ := by
  refine ⟨isUnitary_conjTranspose hU.1, ?_⟩
  rw [Matrix.det_conjTranspose, hU.2, star_one]

/-- Every central matrix `centerMat N ω = ω • I_N` with `ω ∈ U(1)` and `ω ^ N = 1` lies in
`SU(N)`. -/
theorem isSU_centerMat {N : ℕ} {ω : ℂ} (hω : IsUnitMod ω) (hpow : ω ^ N = 1) :
    IsSU N (centerMat N ω) :=
  ⟨centerMat_unitary N ω hω, centerMat_det N ω hpow⟩

/-- Complex conjugate of a pure phase `exp(i θ)` is `exp(-i θ)`. -/
theorem star_exp_mul_I (θ : ℝ) :
    star (Complex.exp ((θ : ℂ) * Complex.I)) = Complex.exp ((-(θ : ℂ)) * Complex.I) := by
  rw [Complex.star_def, ← Complex.exp_conj]
  congr 1
  simp [Complex.conj_ofReal]

/-- Every pure complex exponential `exp(i θ)` lies in `U(1)` (`IsUnitMod`). -/
theorem isUnitMod_exp_mul_I (θ : ℝ) :
    IsUnitMod (Complex.exp ((θ : ℂ) * Complex.I)) := by
  unfold IsUnitMod
  rw [star_exp_mul_I, ← Complex.exp_add]
  have h0 : (θ : ℂ) * Complex.I + -(θ : ℂ) * Complex.I = 0 := by ring
  rw [h0, Complex.exp_zero]

/-- For unit-modulus `z ∈ U(1)`, complex conjugation equals multiplicative inversion:
`star z = z⁻¹`. -/
theorem isUnitMod_star_eq_inv {z : ℂ} (hz : IsUnitMod z) : star z = z⁻¹ := by
  have hne : z ≠ 0 := isUnitMod_ne_zero hz
  have h1 : z * star z = 1 := hz
  calc
    star z = z⁻¹ * (z * star z) := by rw [← mul_assoc, inv_mul_cancel₀ hne, one_mul]
    _ = z⁻¹ := by rw [h1, mul_one]

/-- `IsUnitMod z` is closed under natural-number powers. -/
theorem isUnitMod_pow {z : ℂ} (hz : IsUnitMod z) (k : ℕ) : IsUnitMod (z ^ k) := by
  simpa using isUnitMod_zpow hz (k : ℤ)

/-- `IsUnitMod z` is equivalent to unit Euclidean norm `‖z‖ = 1`. -/
theorem isUnitMod_iff_norm_eq_one (z : ℂ) : IsUnitMod z ↔ ‖z‖ = 1 := by
  unfold IsUnitMod
  have hns : z * star z = ((Complex.normSq z : ℝ) : ℂ) := by
    rw [Complex.star_def, Complex.mul_conj]
  rw [hns]
  constructor
  · intro h
    have hre := congrArg Complex.re h
    simp only [Complex.ofReal_re, Complex.one_re] at hre
    rw [Complex.norm_def, hre, Real.sqrt_one]
  · intro h
    have hsq : Complex.normSq z = 1 := by
      have h1 : ‖z‖ ^ 2 = 1 := by rw [h]; norm_num
      rw [← Complex.normSq_eq_norm_sq] at h1
      exact h1
    rw [hsq]
    simp

/-- The determinant of any unitary matrix `W ∈ U(N)` lies in `U(1)` (`IsUnitMod W.det`). -/
theorem isUnitary_det_unitMod {N : ℕ} {W : Matrix (Fin N) (Fin N) ℂ} (hW : IsUnitary W) :
    IsUnitMod W.det := by
  unfold IsUnitMod
  have h := isUnitary_det_mul_conjTranspose hW
  rw [Matrix.det_conjTranspose] at h
  simpa [Complex.star_def] using h

/-- Canonical primitive `N`-th root of unity `ζ_N = exp(2π i / N)`. -/
noncomputable def zetaN (N : ℕ) : ℂ :=
  Complex.exp (((2 * Real.pi / (N : ℝ) : ℝ) : ℂ) * Complex.I)

/-- `ζ_N` has unit modulus for every `N : ℕ`. -/
theorem zetaN_isUnitMod (N : ℕ) : IsUnitMod (zetaN N) :=
  isUnitMod_exp_mul_I (2 * Real.pi / (N : ℝ))

/-- Exact integer-power formula for `ζ_N`: `ζ_N ^ r = exp(i * 2π r / N)`. -/
theorem zetaN_zpow (N : ℕ) (r : ℤ) :
    (zetaN N) ^ r = Complex.exp (((2 * Real.pi * (r : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I) := by
  unfold zetaN
  rw [← Complex.exp_int_mul]
  congr 1
  push_cast
  ring

/-- Exact natural-power formula for `ζ_N`: `ζ_N ^ k = exp(i * 2π k / N)`. -/
theorem zetaN_pow (N k : ℕ) :
    (zetaN N) ^ k = Complex.exp (((2 * Real.pi * (k : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I) := by
  simpa [zpow_natCast] using zetaN_zpow N (k : ℤ)

/-- Exact root-of-unity divisibility characterization: for `N ≥ 1`,
`(ζ_N) ^ r = 1 ↔ (N : ℤ) ∣ r`. -/
theorem zetaN_zpow_eq_one_iff {N : ℕ} (hN : 1 ≤ N) (r : ℤ) :
    (zetaN N) ^ r = 1 ↔ (N : ℤ) ∣ r := by
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast (by omega : 0 < N)
  rw [zetaN_zpow, Complex.exp_eq_one_iff]
  constructor
  · rintro ⟨m, hm⟩
    have him := congrArg Complex.im hm
    simp only [Complex.mul_im, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
      Complex.I_re, Complex.I_im, Complex.intCast_re, Complex.intCast_im,
      Complex.re_ofNat, Complex.im_ofNat] at him
    have hpi : (2 : ℝ) * Real.pi ≠ 0 := by positivity
    have h1 : (2 * Real.pi) * ((r : ℝ) / (N : ℝ)) = (2 * Real.pi) * (m : ℝ) := by
      ring_nf at him ⊢; linarith
    have h2 : (r : ℝ) / (N : ℝ) = (m : ℝ) := mul_left_cancel₀ hpi h1
    have hreal : (r : ℝ) = (N : ℝ) * (m : ℝ) := by
      rw [(div_eq_iff hNpos.ne').mp h2, mul_comm]
    have hint : r = (N : ℤ) * m := by exact_mod_cast hreal
    exact ⟨m, hint⟩
  · rintro ⟨m, rfl⟩
    refine ⟨m, ?_⟩
    have hreal : 2 * Real.pi * (((N : ℤ) * m : ℤ) : ℝ) / (N : ℝ) = (m : ℝ) * (2 * Real.pi) := by
      push_cast
      field_simp [hNpos.ne']
    rw [hreal]
    push_cast
    ring

/-- Exact `N`-th power identity: `(ζ_N) ^ N = 1` for every `N ≥ 1`. -/
theorem zetaN_pow_N {N : ℕ} (hN : 1 ≤ N) : (zetaN N) ^ N = 1 := by
  rw [← zpow_natCast, zetaN_zpow_eq_one_iff hN]

/-- Exact primitivity of `ζ_N`: `(ζ_N) ^ k ≠ 1` for all `1 ≤ k < N`. -/
theorem zetaN_pow_ne_one {N k : ℕ} (hk1 : 1 ≤ k) (hkN : k < N) :
    (zetaN N) ^ k ≠ 1 := by
  have hN : 1 ≤ N := by omega
  intro heq
  rw [← zpow_natCast, zetaN_zpow_eq_one_iff hN] at heq
  have hdvd_nat : N ∣ k := Int.natCast_dvd_natCast.mp heq
  have hle : N ≤ k := Nat.le_of_dvd (by omega) hdvd_nat
  omega

/-- For every `N ≥ 2`, `ζ_N ≠ 1`. -/
theorem zetaN_ne_one_of_ge_two {N : ℕ} (hN : 2 ≤ N) : zetaN N ≠ 1 := by
  simpa using zetaN_pow_ne_one (N := N) (k := 1) (by omega) (by omega)

/-- Exact classification of all complex `N`-th roots of unity: for `N ≥ 1`, every `ω : ℂ` with
`ω ^ N = 1` equals `(ζ_N) ^ k` for some `k : Fin N`. -/
theorem exists_eq_zetaN_pow_of_pow_eq_one {N : ℕ} (hN : 1 ≤ N) {ω : ℂ} (hω : ω ^ N = 1) :
    ∃ k : Fin N, ω = (zetaN N) ^ k.val := by
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast (by omega : 0 < N)
  have hnorm_pow : ‖ω‖ ^ N = 1 := by
    rw [← norm_pow, hω, norm_one]
  have hnorm : ‖ω‖ = 1 := by
    have hnn : 0 ≤ ‖ω‖ := norm_nonneg ω
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have : ‖ω‖ ^ N < 1 ^ N := pow_lt_pow_left₀ hlt hnn (by omega)
      simp at this
      linarith
    · have : 1 ^ N < ‖ω‖ ^ N := pow_lt_pow_left₀ hgt zero_le_one (by omega)
      simp at this
      linarith
  have hpolar : ω = Complex.exp ((ω.arg : ℂ) * Complex.I) := by
    have h := Complex.norm_mul_exp_arg_mul_I ω
    rw [hnorm] at h
    simpa using h.symm
  have hexpN : Complex.exp (((N : ℝ) * ω.arg : ℝ) * Complex.I) = 1 := by
    have h1 : Complex.exp (((N : ℝ) * ω.arg : ℝ) * Complex.I) =
        (Complex.exp ((ω.arg : ℂ) * Complex.I)) ^ N := by
      rw [← Complex.exp_nat_mul]
      congr 1
      push_cast
      ring
    rw [h1, ← hpolar, hω]
  rw [Complex.exp_eq_one_iff] at hexpN
  rcases hexpN with ⟨m, hm⟩
  have him := congrArg Complex.im hm
  simp only [Complex.mul_im, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
    Complex.I_re, Complex.I_im, Complex.intCast_re, Complex.intCast_im,
    Complex.re_ofNat, Complex.im_ofNat] at him
  have harg_eq : ω.arg = 2 * Real.pi * (m : ℝ) / (N : ℝ) := by
    have h1 : (N : ℝ) * ω.arg = (m : ℝ) * (2 * Real.pi) := by linarith
    exact (eq_div_iff hNpos.ne').mpr (by linarith)
  have hNint : (0 : ℤ) < (N : ℤ) := by exact_mod_cast (by omega : 0 < N)
  let r : ℤ := m % (N : ℤ)
  have hr_nonneg : 0 ≤ r := Int.emod_nonneg m hNint.ne'
  have hr_lt : r < (N : ℤ) := Int.emod_lt_of_pos m hNint
  let k : Fin N := ⟨r.toNat, by omega⟩
  refine ⟨k, ?_⟩
  have hk_cast : (k.val : ℤ) = r := Int.toNat_of_nonneg hr_nonneg
  have hdiff : (N : ℤ) ∣ (m - (k.val : ℤ)) := by
    rw [hk_cast]
    have hdiv := Int.mul_ediv_add_emod m (N : ℤ)
    refine ⟨m / (N : ℤ), ?_⟩
    dsimp [r]
    linarith
  have hpow_eq : (zetaN N) ^ m = (zetaN N) ^ (k.val : ℤ) := by
    have hne : (zetaN N) ^ (k.val : ℤ) ≠ 0 := by
      rw [zetaN_zpow]
      exact Complex.exp_ne_zero _
    have hquot : (zetaN N) ^ (m - (k.val : ℤ)) = 1 :=
      (zetaN_zpow_eq_one_iff hN _).mpr hdiff
    rw [zpow_sub₀ (isUnitMod_ne_zero (zetaN_isUnitMod N))] at hquot
    exact eq_of_div_eq_one hquot
  rw [hpolar, harg_eq, ← zetaN_zpow, hpow_eq, zpow_natCast]

/-- Exact product homomorphism `Φ_N : U(1) × SU(N) → U(N)` given by `(z, U) ↦ z • U`. -/
def phiUN {N : ℕ} (z : ℂ) (U : Matrix (Fin N) (Fin N) ℂ) : Matrix (Fin N) (Fin N) ℂ :=
  z • U

/-- Direct link to `ChiralSymmetryAndReggeDynamics.prodLink` at unit Abelian charge `q = 1`. -/
theorem phiUN_eq_prodLink_one {N : ℕ} (z : ℂ) (U : Matrix (Fin N) (Fin N) ℂ) :
    phiUN z U = prodLink 1 z U := by
  simp [phiUN, prodLink]

/-- `Φ_N` preserves the identity element: `Φ_N(1, I_N) = I_N`. -/
theorem phiUN_one (N : ℕ) : phiUN (1 : ℂ) (1 : Matrix (Fin N) (Fin N) ℂ) = 1 := by
  simp [phiUN]

/-- Exact multiplicativity of `Φ_N : U(1) × SU(N) → U(N)`:
`Φ_N(z₁ z₂, U₁ U₂) = Φ_N(z₁, U₁) * Φ_N(z₂, U₂)`. -/
theorem phiUN_mul {N : ℕ} (z₁ z₂ : ℂ) (U₁ U₂ : Matrix (Fin N) (Fin N) ℂ) :
    phiUN (z₁ * z₂) (U₁ * U₂) = phiUN z₁ U₁ * phiUN z₂ U₂ := by
  unfold phiUN
  rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul]

/-- Exact adjoint / group-inverse equivariance of `Φ_N`: `(Φ_N(z, U))ᴴ = Φ_N(star z, Uᴴ)`. -/
theorem phiUN_conjTranspose {N : ℕ} (z : ℂ) (U : Matrix (Fin N) (Fin N) ℂ) :
    (phiUN z U)ᴴ = phiUN (star z) Uᴴ := by
  simp [phiUN, Matrix.conjTranspose_smul]

/-- Exact natural-power equivariance of `Φ_N`: `Φ_N(z^k, U^k) = Φ_N(z, U)^k`. -/
theorem phiUN_pow {N : ℕ} (z : ℂ) (U : Matrix (Fin N) (Fin N) ℂ) (k : ℕ) :
    phiUN (z ^ k) (U ^ k) = (phiUN z U) ^ k := by
  induction k with
  | zero => simp [phiUN]
  | succ k ih => rw [pow_succ, pow_succ, pow_succ, phiUN_mul, ih]

/-- `Φ_N` maps `U(1) × U(N)` (and in particular `U(1) × SU(N)`) into `U(N)`. -/
theorem phiUN_isUnitary {N : ℕ} {z : ℂ} {U : Matrix (Fin N) (Fin N) ℂ}
    (hz : IsUnitMod z) (hU : IsUnitary U) : IsUnitary (phiUN z U) := by
  rw [phiUN_eq_prodLink_one]
  exact prodLink_isUnitary 1 hz hU

/-- Exact determinant formula for `Φ_N`: `det(z • U) = z ^ N * det U`. -/
theorem phiUN_det {N : ℕ} (z : ℂ) (U : Matrix (Fin N) (Fin N) ℂ) :
    (phiUN z U).det = z ^ N * U.det := by
  simp [phiUN]

/-- Exact determinant formula on `U(1) × SU(N)`: `det(z • U) = z ^ N` whenever `U ∈ SU(N)`. -/
theorem phiUN_det_of_isSU {N : ℕ} (z : ℂ) {U : Matrix (Fin N) (Fin N) ℂ} (hU : IsSU N U) :
    (phiUN z U).det = z ^ N := by
  rw [phiUN_det, hU.2, mul_one]

/-- **Exact Kernel Characterization of `Φ_N : U(1) × SU(N) → U(N)` (Conjugate Form)**:
for `z ∈ U(1)` and `U ∈ SU(N)`, `z • U = 1 ↔ U = (star z) • 1 ∧ z ^ N = 1`. -/
theorem phiUN_kernel_iff {N : ℕ} {z : ℂ} {U : Matrix (Fin N) (Fin N) ℂ}
    (hz : IsUnitMod z) (hU : IsSU N U) :
    phiUN z U = 1 ↔ U = (star z) • (1 : Matrix (Fin N) (Fin N) ℂ) ∧ z ^ N = 1 := by
  constructor
  · intro h
    have hUeq : U = (star z) • (1 : Matrix (Fin N) (Fin N) ℂ) := by
      calc
        U = (1 : ℂ) • U := (one_smul ℂ U).symm
        _ = (star z * z) • U := by rw [mul_comm, hz]
        _ = (star z) • (z • U) := by rw [smul_smul]
        _ = (star z) • (phiUN z U) := rfl
        _ = (star z) • (1 : Matrix (Fin N) (Fin N) ℂ) := by rw [h]
    have hdet : z ^ N = 1 := by
      rw [← phiUN_det_of_isSU z hU, h, Matrix.det_one]
    exact ⟨hUeq, hdet⟩
  · rintro ⟨hUeq, _⟩
    unfold phiUN
    rw [hUeq, smul_smul, hz, one_smul]

/-- **Exact Kernel Characterization of `Φ_N : U(1) × SU(N) → U(N)` (Inverse Form)**:
for `z ∈ U(1)` and `U ∈ SU(N)`, `z • U = 1 ↔ U = z⁻¹ • 1 ∧ z ^ N = 1`. -/
theorem phiUN_kernel_inv_iff {N : ℕ} {z : ℂ} {U : Matrix (Fin N) (Fin N) ℂ}
    (hz : IsUnitMod z) (hU : IsSU N U) :
    phiUN z U = 1 ↔ U = z⁻¹ • (1 : Matrix (Fin N) (Fin N) ℂ) ∧ z ^ N = 1 := by
  rw [← isUnitMod_star_eq_inv hz]
  exact phiUN_kernel_iff hz hU

/-- Exact membership characterization of `ker Φ_N ≅ ℤ_N` inside `U(1) × SU(N)`:
for `z ∈ U(1)`, `(IsSU N U ∧ phiUN z U = 1) ↔ (U = (star z) • 1 ∧ z ^ N = 1)`. -/
theorem phiUN_kernel_mem_iff {N : ℕ} {z : ℂ} (hz : IsUnitMod z)
    (U : Matrix (Fin N) (Fin N) ℂ) :
    (IsSU N U ∧ phiUN z U = 1) ↔ U = (star z) • (1 : Matrix (Fin N) (Fin N) ℂ) ∧ z ^ N = 1 := by
  constructor
  · rintro ⟨hU, hphi⟩
    exact (phiUN_kernel_iff hz hU).mp hphi
  · rintro ⟨rfl, hpow⟩
    have hstar_pow : (star z) ^ N = 1 := by
      have h1 : star (z ^ N) = (star z) ^ N := by simp
      rw [← h1, hpow, star_one]
    have hsu : IsSU N ((star z) • (1 : Matrix (Fin N) (Fin N) ℂ)) :=
      isSU_centerMat (isUnitMod_star hz) hstar_pow
    exact ⟨hsu, (phiUN_kernel_iff hz hsu).mpr ⟨rfl, hpow⟩⟩

/-- **Exact `ℤ_N` Coset-Fiber Characterization of `Φ_N` (`B57`/`B60`)**:
two pairs `(z₁, U₁), (z₂, U₂) ∈ U(1) × SU(N)` map to the same `U(N)` matrix if and only if they
differ by a central `ℤ_N` element `(ω, ω⁻¹ I_N)` with `ω ^ N = 1`. -/
theorem phiUN_fiber_iff {N : ℕ} {z₁ z₂ : ℂ} {U₁ U₂ : Matrix (Fin N) (Fin N) ℂ}
    (hz₁ : IsUnitMod z₁) (hz₂ : IsUnitMod z₂) (hU₁ : IsSU N U₁) (hU₂ : IsSU N U₂) :
    phiUN z₁ U₁ = phiUN z₂ U₂ ↔
      ∃ ω : ℂ, IsUnitMod ω ∧ ω ^ N = 1 ∧ z₂ = ω * z₁ ∧ U₂ = (star ω) • U₁ := by
  constructor
  · intro heq
    let ω : ℂ := z₂ * star z₁
    have hω_unit : IsUnitMod ω := isUnitMod_mul hz₂ (isUnitMod_star hz₁)
    have hz₂_eq : z₂ = ω * z₁ := by
      change z₂ = (z₂ * star z₁) * z₁
      rw [mul_assoc, mul_comm (star z₁) z₁, hz₁, mul_one]
    have hU₂_eq : U₂ = (star ω) • U₁ := by
      have hstar_ω : star ω = star z₂ * z₁ := by
        change star (z₂ * star z₁) = star z₂ * z₁
        rw [StarMul.star_mul, star_star, mul_comm]
      calc
        U₂ = (1 : ℂ) • U₂ := (one_smul ℂ U₂).symm
        _ = (star z₂ * z₂) • U₂ := by rw [mul_comm, hz₂]
        _ = (star z₂) • (phiUN z₂ U₂) := by simp [phiUN, smul_smul]
        _ = (star z₂) • (phiUN z₁ U₁) := by rw [heq]
        _ = (star z₂ * z₁) • U₁ := by simp [phiUN, smul_smul]
        _ = (star ω) • U₁ := by rw [hstar_ω]
    have hdet : ω ^ N = 1 := by
      have h1 : z₁ ^ N = z₂ ^ N := by
        rw [← phiUN_det_of_isSU z₁ hU₁, ← phiUN_det_of_isSU z₂ hU₂, heq]
      rw [hz₂_eq, mul_pow] at h1
      have hz₁_pow_ne : z₁ ^ N ≠ 0 := pow_ne_zero N (isUnitMod_ne_zero hz₁)
      exact mul_right_cancel₀ hz₁_pow_ne (by rw [one_mul]; exact h1.symm)
    exact ⟨ω, hω_unit, hdet, hz₂_eq, hU₂_eq⟩
  · rintro ⟨ω, hω, _, rfl, rfl⟩
    unfold phiUN
    rw [smul_smul]
    have hcancel : ω * z₁ * star ω = z₁ := by
      calc
        ω * z₁ * star ω = (ω * star ω) * z₁ := by ring
        _ = z₁ := by rw [hω, one_mul]
    rw [hcancel]

/-- **Exact Surjectivity of `Φ_N : U(1) × SU(N) → U(N)` (`N ≥ 1`)**:
every unitary matrix `W ∈ U(N)` factors as `W = z • U` with `z ∈ U(1)` and `U ∈ SU(N)` by
taking `z = exp(i arg(det W) / N)` and `U = (star z) • W`. -/
theorem phiUN_surjective {N : ℕ} (hN : 1 ≤ N) {W : Matrix (Fin N) (Fin N) ℂ} (hW : IsUnitary W) :
    ∃ (z : ℂ) (U : Matrix (Fin N) (Fin N) ℂ), IsUnitMod z ∧ IsSU N U ∧ phiUN z U = W := by
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast (by omega : 0 < N)
  have hdet_unit : IsUnitMod W.det := isUnitary_det_unitMod hW
  have hdet_norm : ‖W.det‖ = 1 := (isUnitMod_iff_norm_eq_one W.det).mp hdet_unit
  have hdet_polar : W.det = Complex.exp ((W.det.arg : ℂ) * Complex.I) := by
    have h := Complex.norm_mul_exp_arg_mul_I W.det
    rw [hdet_norm] at h
    simpa using h.symm
  let z : ℂ := Complex.exp (((W.det.arg / (N : ℝ) : ℝ) : ℂ) * Complex.I)
  let U : Matrix (Fin N) (Fin N) ℂ := (star z) • W
  have hz : IsUnitMod z := isUnitMod_exp_mul_I (W.det.arg / (N : ℝ))
  have hz_pow : z ^ N = W.det := by
    have hreal : (N : ℝ) * (W.det.arg / (N : ℝ)) = W.det.arg := mul_div_cancel₀ _ hNpos.ne'
    calc
      z ^ N = Complex.exp ((N : ℂ) * (((W.det.arg / (N : ℝ) : ℝ) : ℂ) * Complex.I)) := by
            dsimp [z]
            rw [← Complex.exp_nat_mul]
      _ = Complex.exp ((((N : ℝ) * (W.det.arg / (N : ℝ)) : ℝ) : ℂ) * Complex.I) := by
            congr 1; push_cast; ring
      _ = Complex.exp ((W.det.arg : ℂ) * Complex.I) := by rw [hreal]
      _ = W.det := hdet_polar.symm
  have hU_unit : IsUnitary U := phiUN_isUnitary (isUnitMod_star hz) hW
  have hU_det : U.det = 1 := by
    change ((star z) • W).det = 1
    rw [Matrix.det_smul, Fintype.card_fin]
    have hstar_pow : (star z) ^ N = star (z ^ N) := by simp
    rw [hstar_pow, hz_pow, mul_comm, hdet_unit]
  refine ⟨z, U, hz, ⟨hU_unit, hU_det⟩, ?_⟩
  change z • ((star z) • W) = W
  rw [smul_smul, hz, one_smul]

/-- Exact `ℤ_N` coset equivalence relation on `U(1) × SU(N)` pairs. -/
def znQuotientSetoid (N : ℕ) :
    Setoid {p : ℂ × Matrix (Fin N) (Fin N) ℂ // IsUnitMod p.1 ∧ IsSU N p.2} where
  r a b := phiUN a.1.1 a.1.2 = phiUN b.1.1 b.1.2
  iseqv := ⟨fun _ => rfl, fun h => h.symm, fun h1 h2 => h1.trans h2⟩

/-- **Exact Quotient Bijection `(U(1) × SU(N)) / ℤ_N ≃ U(N)` (`N ≥ 1`, `Tong arXiv:1705.01853`)**:
the product map `Φ_N` descends to a bijection from the `ℤ_N`-coset quotient of `U(1) × SU(N)` onto
`U(N)`. -/
noncomputable def u1_suN_quotient_zN_equiv_uN {N : ℕ} (hN : 1 ≤ N) :
    Quotient (znQuotientSetoid N) ≃ {W : Matrix (Fin N) (Fin N) ℂ // IsUnitary W} :=
  Equiv.ofBijective
    (Quotient.lift
      (fun a => ⟨phiUN a.1.1 a.1.2, phiUN_isUnitary a.2.1 a.2.2.1⟩)
      (fun _ _ hab => Subtype.ext hab))
    ⟨by
      intro q₁ q₂ hq
      refine Quotient.inductionOn₂ q₁ q₂ (fun a b hab => ?_) hq
      apply Quotient.sound
      exact congrArg Subtype.val hab,
     by
      rintro ⟨W, hW⟩
      rcases phiUN_surjective hN hW with ⟨z, U, hz, hU, hphi⟩
      exact ⟨Quotient.mk _ ⟨(z, U), ⟨hz, hU⟩⟩, Subtype.ext hphi⟩⟩

/-- **Universal Quotient Factorization & Uniqueness for `(U(1) × SU(N)) / ℤ_N ≅ U(N)`**:
for `N ≥ 1`, every `ℤ_N`-invariant map `f : U(1) × SU(N) → α` factors through a UNIQUE map
`g : U(N) → α` along `Φ_N`. -/
theorem phiUN_quotient_factorization {N : ℕ} (hN : 1 ≤ N) {α : Type*}
    (f : ℂ → Matrix (Fin N) (Fin N) ℂ → α)
    (hinv : ∀ z U ω, IsUnitMod z → IsSU N U → IsUnitMod ω → ω ^ N = 1 →
      f (ω * z) ((star ω) • U) = f z U) :
    ∃! g : {W : Matrix (Fin N) (Fin N) ℂ // IsUnitary W} → α,
      ∀ z U (hz : IsUnitMod z) (hU : IsSU N U),
        g ⟨phiUN z U, phiUN_isUnitary hz hU.1⟩ = f z U := by
  let g₀ : {W : Matrix (Fin N) (Fin N) ℂ // IsUnitary W} → α := fun W =>
    let h := phiUN_surjective hN W.2
    f h.choose h.choose_spec.choose
  refine ⟨g₀, ?_, ?_⟩
  · intro z U hz hU
    dsimp [g₀]
    set h := phiUN_surjective hN (phiUN_isUnitary hz hU.1)
    have hspec := h.choose_spec.choose_spec
    have hfib := (phiUN_fiber_iff hz hspec.1 hU hspec.2.1).mp hspec.2.2.symm
    rcases hfib with ⟨ω, hω, hωN, hz_eq, hU_eq⟩
    exact (congrArg₂ f hz_eq hU_eq).trans (hinv z U ω hz hU hω hωN)
  · intro g hg
    funext ⟨W, hW⟩
    rcases phiUN_surjective hN hW with ⟨z, U, hz, hU, hphi⟩
    have hW_eq : (⟨W, hW⟩ : {W : Matrix (Fin N) (Fin N) ℂ // IsUnitary W}) =
        ⟨phiUN z U, phiUN_isUnitary hz hU.1⟩ := Subtype.ext hphi.symm
    rw [hW_eq, hg z U hz hU]
    dsimp [g₀]
    set h := phiUN_surjective hN (phiUN_isUnitary hz hU.1)
    have hspec := h.choose_spec.choose_spec
    have hfib := (phiUN_fiber_iff hz hspec.1 hU hspec.2.1).mp hspec.2.2.symm
    rcases hfib with ⟨ω, hω, hωN, hz_eq, hU_eq⟩
    exact ((congrArg₂ f hz_eq hU_eq).trans (hinv z U ω hz hU hω hωN)).symm

/-- Exact group-multiplication compatibility of the quotient isomorphism `(U(1) × SU(N)) / ℤ_N ≃ U(N)`. -/
theorem u1_suN_quotient_mul {N : ℕ} (hN : 1 ≤ N)
    (a b : {p : ℂ × Matrix (Fin N) (Fin N) ℂ // IsUnitMod p.1 ∧ IsSU N p.2}) :
    (u1_suN_quotient_zN_equiv_uN hN
        (Quotient.mk _ ⟨(a.1.1 * b.1.1, a.1.2 * b.1.2),
          ⟨isUnitMod_mul a.2.1 b.2.1, isSU_mul a.2.2 b.2.2⟩⟩)).val =
      (u1_suN_quotient_zN_equiv_uN hN (Quotient.mk _ a)).val *
        (u1_suN_quotient_zN_equiv_uN hN (Quotient.mk _ b)).val := by
  simp [u1_suN_quotient_zN_equiv_uN, phiUN_mul]

/-- Exact cyclic kernel generator `(ζ_N, ζ_N⁻¹ I_N)` lies in `ker Φ_N` and has exact order `N`
for every `N ≥ 1`. -/
theorem znKernelGen_order {N : ℕ} (hN : 1 ≤ N) :
    IsUnitMod (zetaN N) ∧
      IsSU N (centerMat N (star (zetaN N))) ∧
      phiUN (zetaN N) (centerMat N (star (zetaN N))) = 1 ∧
      ((zetaN N) ^ N = 1 ∧ (centerMat N (star (zetaN N))) ^ N = 1) ∧
      (∀ k : ℕ, 1 ≤ k → k < N → (zetaN N) ^ k ≠ 1) := by
  have hz : IsUnitMod (zetaN N) := zetaN_isUnitMod N
  have hpow : (zetaN N) ^ N = 1 := zetaN_pow_N hN
  have hstar_pow : (star (zetaN N)) ^ N = 1 := by
    have h1 : star ((zetaN N) ^ N) = (star (zetaN N)) ^ N := by simp
    rw [← h1, hpow, star_one]
  have hsu : IsSU N (centerMat N (star (zetaN N))) := isSU_centerMat (isUnitMod_star hz) hstar_pow
  refine ⟨hz, hsu, ?_, ⟨hpow, ?_⟩, fun k hk1 hkN => zetaN_pow_ne_one hk1 hkN⟩
  · exact (phiUN_kernel_iff hz hsu).mpr ⟨rfl, hpow⟩
  · unfold centerMat
    rw [smul_pow, one_pow, hstar_pow, one_smul]

end ProductMapUN

/-! ### 1B. Standard Model Triple-Product Group `(U(1) × SU(2) × SU(3)) / ℤ_6` (`Tong arXiv:1705.01853`) -/

section StandardModelZ6

/-- An element `(z, U₂, U₃)` of the triple-product gauge group `U(1) × SU(2) × SU(3)`. -/
structure SMTriple where
  z : ℂ
  U2 : Matrix (Fin 2) (Fin 2) ℂ
  U3 : Matrix (Fin 3) (Fin 3) ℂ

/-- Predicate asserting that an `SMTriple` lies in `U(1) × SU(2) × SU(3)`. -/
def SMTriple.InGroup (g : SMTriple) : Prop :=
  IsUnitMod g.z ∧ IsSU 2 g.U2 ∧ IsSU 3 g.U3

/-- Identity element of `U(1) × SU(2) × SU(3)`. -/
noncomputable def smOne : SMTriple :=
  ⟨1, 1, 1⟩

/-- Group multiplication on `U(1) × SU(2) × SU(3)`. -/
noncomputable def smMul (g₁ g₂ : SMTriple) : SMTriple :=
  ⟨g₁.z * g₂.z, g₁.U2 * g₂.U2, g₁.U3 * g₂.U3⟩

/-- Natural-number power on `U(1) × SU(2) × SU(3)`. -/
noncomputable def smPow (g : SMTriple) (k : ℕ) : SMTriple :=
  ⟨g.z ^ k, g.U2 ^ k, g.U3 ^ k⟩

theorem smOne_inGroup : smOne.InGroup :=
  ⟨isUnitMod_one, isSU_one 2, isSU_one 3⟩

theorem smMul_inGroup {g₁ g₂ : SMTriple} (h₁ : g₁.InGroup) (h₂ : g₂.InGroup) :
    (smMul g₁ g₂).InGroup :=
  ⟨isUnitMod_mul h₁.1 h₂.1, isSU_mul h₁.2.1 h₂.2.1, isSU_mul h₁.2.2 h₂.2.2⟩

theorem smPow_zero (g : SMTriple) : smPow g 0 = smOne := by
  simp [smPow, smOne]

theorem smPow_add (g : SMTriple) (a b : ℕ) :
    smPow g (a + b) = smMul (smPow g a) (smPow g b) := by
  simp [smPow, smMul, pow_add]

theorem smPow_mul (g : SMTriple) (a b : ℕ) :
    smPow (smPow g a) b = smPow g (a * b) := by
  simp [smPow, pow_mul]

/-- Canonical Tong `ℤ_6` central generator `ξ_6 = (e^{2πi/6}, -I₂, e^{2πi/3} I₃)` inside
`U(1) × SU(2) × SU(3)`. -/
noncomputable def xi6 : SMTriple :=
  ⟨zetaN 6, centerMat 2 (-1), centerMat 3 (zetaN 3)⟩

/-- Exact square of the primitive 6th root equals the primitive 3rd root: `ζ_6 ^ 2 = ζ_3`. -/
theorem zeta6_sq_eq_zeta3 : (zetaN 6) ^ 2 = zetaN 3 := by
  rw [zetaN_pow, zetaN]
  congr 1
  push_cast
  ring

/-- Exact cube of the primitive 6th root equals `-1`: `ζ_6 ^ 3 = -1`. -/
theorem zeta6_cube_eq_neg_one : (zetaN 6) ^ 3 = -1 := by
  rw [zetaN_pow]
  have h : (((2 * Real.pi * (3 : ℕ) / (6 : ℕ) : ℝ) : ℂ) * Complex.I) =
      (Real.pi : ℂ) * Complex.I := by
    push_cast
    ring
  rw [h, Complex.exp_pi_mul_I]

/-- `ξ_6` lies in the group `U(1) × SU(2) × SU(3)`. -/
theorem xi6_inGroup : xi6.InGroup := by
  refine ⟨zetaN_isUnitMod 6, ?_, ?_⟩
  · exact isSU_centerMat (by simp [IsUnitMod]) (by norm_num)
  · exact isSU_centerMat (zetaN_isUnitMod 3) (zetaN_pow_N (by omega))

/-- Explicit formula for `smPow xi6 k` for every `k : ℕ`. -/
theorem smPow_xi6 (k : ℕ) :
    smPow xi6 k = ⟨(zetaN 6) ^ k, centerMat 2 ((-1 : ℂ) ^ k), centerMat 3 ((zetaN 3) ^ k)⟩ := by
  unfold smPow xi6 centerMat
  simp only [smul_pow, one_pow]

/-- Exact closure: `ξ_6 ^ 6 = 1` in `U(1) × SU(2) × SU(3)`. -/
theorem xi6_pow_six : smPow xi6 6 = smOne := by
  rw [smPow_xi6]
  have h6 : (zetaN 6) ^ 6 = 1 := zetaN_pow_N (by omega)
  have h2 : (-1 : ℂ) ^ 6 = 1 := by norm_num
  have h3 : (zetaN 3) ^ 6 = 1 := by
    rw [show (6 : ℕ) = 3 * 2 by norm_num, pow_mul, zetaN_pow_N (by omega), one_pow]
  simp [smOne, centerMat, h6, h2, h3]

/-- **Exact Order-6 Proof for `ξ_6` (`Tong arXiv:1705.01853`)**:
`ξ_6 ^ 6 = 1` and `ξ_6 ^ k ≠ 1` for every `0 < k < 6`. -/
theorem xi6_order_six :
    smPow xi6 6 = smOne ∧ ∀ k : ℕ, 0 < k → k < 6 → smPow xi6 k ≠ smOne := by
  refine ⟨xi6_pow_six, fun k hk0 hk6 heq => ?_⟩
  have hz : (smPow xi6 k).z = smOne.z := congrArg SMTriple.z heq
  exact zetaN_pow_ne_one hk0 hk6 hz

/-- Exact evaluation of the `ℤ_2` subgroup generator `ξ_6 ^ 3 = (-1, -I₂, I₃)`. -/
theorem xi6_cube_eq : smPow xi6 3 = ⟨-1, centerMat 2 (-1), 1⟩ := by
  rw [smPow_xi6, zeta6_cube_eq_neg_one, zetaN_pow_N (by omega)]
  have h2 : (-1 : ℂ) ^ 3 = -1 := by norm_num
  simp [centerMat, h2]

/-- Exact order-2 proof for the `ℤ_2` subgroup generator `ξ_6 ^ 3`:
`(ξ_6 ^ 3) ^ 2 = 1` and `ξ_6 ^ 3 ≠ 1`. -/
theorem xi6_cube_order_two :
    smPow (smPow xi6 3) 2 = smOne ∧ smPow xi6 3 ≠ smOne := by
  refine ⟨?_, ?_⟩
  · rw [smPow_mul]
    exact xi6_pow_six
  · exact xi6_order_six.2 3 (by omega) (by omega)

/-- Exact evaluation of the `ℤ_3` subgroup generator `ξ_6 ^ 2 = (ζ_3, I₂, ζ_3² I₃)`. -/
theorem xi6_sq_eq : smPow xi6 2 = ⟨zetaN 3, 1, centerMat 3 ((zetaN 3) ^ 2)⟩ := by
  rw [smPow_xi6, zeta6_sq_eq_zeta3]
  have h2 : (-1 : ℂ) ^ 2 = 1 := by norm_num
  simp [centerMat, h2]

/-- Exact order-3 proof for the `ℤ_3` subgroup generator `ξ_6 ^ 2`:
`(ξ_6 ^ 2) ^ 3 = 1` and `(ξ_6 ^ 2) ^ k ≠ 1` for `k = 1, 2`. -/
theorem xi6_sq_order_three :
    smPow (smPow xi6 2) 3 = smOne ∧
      smPow (smPow xi6 2) 1 ≠ smOne ∧
      smPow (smPow xi6 2) 2 ≠ smOne := by
  refine ⟨?_, ?_, ?_⟩
  · rw [smPow_mul]; exact xi6_pow_six
  · rw [smPow_mul]; exact xi6_order_six.2 2 (by omega) (by omega)
  · rw [smPow_mul]; exact xi6_order_six.2 4 (by omega) (by omega)

/-- Exact subgroup-lattice intersection `⟨ξ_6 ^ 3⟩ ∩ ⟨ξ_6 ^ 2⟩ = {1}` inside `ℤ_6`. -/
theorem xi6_z2_inter_z3_trivial (a : Fin 2) (b : Fin 3)
    (heq : smPow (smPow xi6 3) a.val = smPow (smPow xi6 2) b.val) :
    smPow (smPow xi6 3) a.val = smOne := by
  rw [smPow_mul, smPow_mul] at heq
  have hz : (zetaN 6) ^ (3 * a.val) = (zetaN 6) ^ (2 * b.val) := congrArg SMTriple.z heq
  have ha : a.val = 0 ∨ a.val = 1 := by omega
  rcases ha with ha0 | ha1
  · rw [smPow_mul, ha0, mul_zero, smPow_zero]
  · exfalso
    rw [ha1] at hz
    have hb : b.val = 0 ∨ b.val = 1 ∨ b.val = 2 := by omega
    rcases hb with hb0 | hb1 | hb2
    · rw [hb0] at hz
      exact zetaN_pow_ne_one (N := 6) (k := 3) (by omega) (by omega) (by simpa using hz)
    · rw [hb1] at hz
      have h1 : (zetaN 6) ^ 2 * zetaN 6 = (zetaN 6) ^ 2 * 1 := by
        rw [← pow_succ, mul_one]; simpa using hz
      have hz1 : zetaN 6 = 1 :=
        mul_left_cancel₀ (pow_ne_zero 2 (isUnitMod_ne_zero (zetaN_isUnitMod 6))) h1
      exact zetaN_ne_one_of_ge_two (N := 6) (by omega) hz1
    · rw [hb2] at hz
      have h1 : (zetaN 6) ^ 3 * zetaN 6 = (zetaN 6) ^ 3 * 1 := by
        rw [← pow_succ, mul_one]; simpa using hz.symm
      have hz1 : zetaN 6 = 1 :=
        mul_left_cancel₀ (pow_ne_zero 3 (isUnitMod_ne_zero (zetaN_isUnitMod 6))) h1
      exact zetaN_ne_one_of_ge_two (N := 6) (by omega) hz1

/-- Exact coprime direct-product factorization `ℤ_6 = ℤ_2 × ℤ_3`:
`ξ_6 = (ξ_6 ^ 3) * (ξ_6 ^ 2) ^ 2` (since `3 + 4 = 7 ≡ 1 (mod 6)`). -/
theorem xi6_eq_z2_mul_z3_sq :
    smMul (smPow xi6 3) (smPow (smPow xi6 2) 2) = xi6 := by
  rw [smPow_mul, ← smPow_add]
  have h7 : smPow xi6 7 = smMul (smPow xi6 6) (smPow xi6 1) := smPow_add xi6 6 1
  rw [show 3 + 2 * 2 = 7 by norm_num, h7, xi6_pow_six]
  simp [smMul, smOne, smPow]

/-- Charge label `(z₂, z₃, q)` of a representation of `U(1) × SU(2) × SU(3)` under the center
`ℤ_2 × ℤ_3` and integer-normalized hypercharge `q = 6 Y` (`Tong arXiv:1705.01853`). -/
structure SMRepCharge where
  z2 : ℤ
  z3 : ℤ
  q : ℤ

/-- Left-handed quark doublet `q_L : (2, 3)_{+1}`. -/
def rep_qL : SMRepCharge := ⟨1, 1, 1⟩

/-- Right-handed up-type quark `u_R : (1, 3)_{+4}`. -/
def rep_uR : SMRepCharge := ⟨0, 1, 4⟩

/-- Right-handed down-type quark `d_R : (1, 3)_{-2}`. -/
def rep_dR : SMRepCharge := ⟨0, 1, -2⟩

/-- Left-handed lepton doublet `l_L : (2, 1)_{-3}`. -/
def rep_lL : SMRepCharge := ⟨1, 0, -3⟩

/-- Right-handed charged lepton `e_R : (1, 1)_{-6}`. -/
def rep_eR : SMRepCharge := ⟨0, 0, -6⟩

/-- Electroweak Higgs doublet `H : (2, 1)_{+3}`. -/
def rep_Higgs : SMRepCharge := ⟨1, 0, 3⟩

/-- Sterile right-handed neutrino `ν_R : (1, 1)_0`. -/
def rep_nuR : SMRepCharge := ⟨0, 0, 0⟩

/-- Unit-charge Abelian singlet `(1, 1)_{+1}` (quotient-breaking probe / millicharged lepton). -/
def rep_singlet1 : SMRepCharge := ⟨0, 0, 1⟩

/-- Exact Tong `ℤ_6` charge congruence: `q ≡ 3 z₂ - 2 z₃ [ZMOD 6]`. -/
def SatisfiesTongZ6 (r : SMRepCharge) : Prop :=
  r.q ≡ 3 * r.z2 - 2 * r.z3 [ZMOD 6]

/-- Exact central phase acquired by representation `r = (z₂, z₃, q)` under `ξ_6 ^ k`:
`χ_r(ξ_6 ^ k) = (ζ_6 ^ q * (-1) ^ z₂ * ζ_3 ^ z₃) ^ k`. -/
noncomputable def smCenterPhase (r : SMRepCharge) (k : ℕ) : ℂ :=
  ((zetaN 6) ^ r.q * (-1 : ℂ) ^ r.z2 * (zetaN 3) ^ r.z3) ^ k

/-- Exact rewrite of the `ξ_6` representation phase as a single power of `ζ_6`:
`ζ_6 ^ q * (-1) ^ z₂ * ζ_3 ^ z₃ = ζ_6 ^ (q + 3 z₂ + 2 z₃)`. -/
theorem smCenterPhase_one_eq_zeta6 (r : SMRepCharge) :
    smCenterPhase r 1 = (zetaN 6) ^ (r.q + 3 * r.z2 + 2 * r.z3) := by
  have hz6 : zetaN 6 ≠ 0 := isUnitMod_ne_zero (zetaN_isUnitMod 6)
  unfold smCenterPhase
  rw [pow_one]
  have hneg : (-1 : ℂ) = (zetaN 6) ^ (3 : ℤ) := by
    simpa [zpow_natCast] using zeta6_cube_eq_neg_one.symm
  have hz3 : zetaN 3 = (zetaN 6) ^ (2 : ℤ) := by
    simpa [zpow_natCast] using zeta6_sq_eq_zeta3.symm
  rw [hneg, hz3, ← _root_.zpow_mul, ← _root_.zpow_mul, ← zpow_add₀ hz6, ← zpow_add₀ hz6]

/-- Exact Chinese Remainder Theorem (`gcd(2, 3) = 1`) characterization of Tong's `ℤ_6` congruence:
`q ≡ 3 z₂ - 2 z₃ [ZMOD 6] ↔ q ≡ z₂ [ZMOD 2] ∧ q ≡ z₃ [ZMOD 3]`. -/
theorem satisfiesTongZ6_iff_mod2_mod3 (r : SMRepCharge) :
    SatisfiesTongZ6 r ↔ (r.q ≡ r.z2 [ZMOD 2] ∧ r.q ≡ r.z3 [ZMOD 3]) := by
  unfold SatisfiesTongZ6
  rw [Int.modEq_iff_dvd, Int.modEq_iff_dvd, Int.modEq_iff_dvd]
  constructor
  · rintro ⟨k, hk⟩
    exact ⟨⟨3 * k - r.z2 + r.z3, by linarith⟩, ⟨2 * k - r.z2 + r.z3, by linarith⟩⟩
  · rintro ⟨⟨a, ha⟩, ⟨b, hb⟩⟩
    exact ⟨a - b, by omega⟩

/-- **Exact Equivalence between Tong Congruence and `ξ_6` Invariance**:
a representation `r = (z₂, z₃, q)` is invariant under `ξ_6` (`smCenterPhase r 1 = 1`) if and only
if it satisfies Tong's exact congruence `q ≡ 3 z₂ - 2 z₃ [ZMOD 6]`. -/
theorem smCenterPhase_eq_one_iff_tong (r : SMRepCharge) :
    smCenterPhase r 1 = 1 ↔ SatisfiesTongZ6 r := by
  rw [smCenterPhase_one_eq_zeta6, zetaN_zpow_eq_one_iff (by omega)]
  unfold SatisfiesTongZ6
  rw [Int.modEq_iff_dvd]
  constructor
  · rintro ⟨k, hk⟩
    exact ⟨r.z2 - k, by omega⟩
  · rintro ⟨k, hk⟩
    exact ⟨r.z2 - k, by omega⟩

/-- Exact `ξ_6 ^ k` invariance for all `k : ℕ` whenever `SatisfiesTongZ6 r` holds. -/
theorem smCenterPhase_pow_eq_one_of_tong {r : SMRepCharge} (hr : SatisfiesTongZ6 r) (k : ℕ) :
    smCenterPhase r k = 1 := by
  have h1 : smCenterPhase r 1 = 1 := (smCenterPhase_eq_one_iff_tong r).mpr hr
  unfold smCenterPhase at h1 ⊢
  rw [pow_one] at h1
  rw [h1, one_pow]

/-- Exact `ℤ_2`-subgroup (`ξ_6 ^ 3`) invariance characterization:
`smCenterPhase r 3 = 1 ↔ r.q ≡ r.z2 [ZMOD 2]`. -/
theorem smCenterPhase_cube_eq_one_iff (r : SMRepCharge) :
    smCenterPhase r 3 = 1 ↔ r.q ≡ r.z2 [ZMOD 2] := by
  have h1 : smCenterPhase r 3 = (smCenterPhase r 1) ^ 3 := by
    unfold smCenterPhase; rw [pow_one]
  rw [h1, smCenterPhase_one_eq_zeta6, ← zpow_natCast, ← _root_.zpow_mul,
    zetaN_zpow_eq_one_iff (by omega), Int.modEq_iff_dvd]
  constructor
  · rintro ⟨k, hk⟩
    exact ⟨2 * r.z2 + r.z3 - k, by omega⟩
  · rintro ⟨k, hk⟩
    exact ⟨2 * r.z2 + r.z3 - k, by omega⟩

/-- Exact `ℤ_3`-subgroup (`ξ_6 ^ 2`) invariance characterization:
`smCenterPhase r 2 = 1 ↔ r.q ≡ r.z3 [ZMOD 3]`. -/
theorem smCenterPhase_sq_eq_one_iff (r : SMRepCharge) :
    smCenterPhase r 2 = 1 ↔ r.q ≡ r.z3 [ZMOD 3] := by
  have h1 : smCenterPhase r 2 = (smCenterPhase r 1) ^ 2 := by
    unfold smCenterPhase; rw [pow_one]
  rw [h1, smCenterPhase_one_eq_zeta6, ← zpow_natCast, ← _root_.zpow_mul,
    zetaN_zpow_eq_one_iff (by omega), Int.modEq_iff_dvd]
  constructor
  · rintro ⟨k, hk⟩
    exact ⟨r.z2 + r.z3 - k, by omega⟩
  · rintro ⟨k, hk⟩
    exact ⟨r.z2 + r.z3 - k, by omega⟩

/-- Exact Tong `ℤ_6` congruence for all 5 Standard Model fermion representations, Higgs, and `ν_R`. -/
theorem rep_qL_tong : SatisfiesTongZ6 rep_qL := by unfold SatisfiesTongZ6 rep_qL; decide
theorem rep_uR_tong : SatisfiesTongZ6 rep_uR := by unfold SatisfiesTongZ6 rep_uR; decide
theorem rep_dR_tong : SatisfiesTongZ6 rep_dR := by unfold SatisfiesTongZ6 rep_dR; decide
theorem rep_lL_tong : SatisfiesTongZ6 rep_lL := by unfold SatisfiesTongZ6 rep_lL; decide
theorem rep_eR_tong : SatisfiesTongZ6 rep_eR := by unfold SatisfiesTongZ6 rep_eR; decide
theorem rep_Higgs_tong : SatisfiesTongZ6 rep_Higgs := by unfold SatisfiesTongZ6 rep_Higgs; decide
theorem rep_nuR_tong : SatisfiesTongZ6 rep_nuR := by unfold SatisfiesTongZ6 rep_nuR; decide

/-- **Complete Standard Model Matter `ℤ_6` Invariance Theorem (`Tong arXiv:1705.01853`)**:
every Standard Model fermion representation (`q_L, u_R, d_R, l_L, e_R`), the Higgs doublet, and
`ν_R` are strictly invariant under `ξ_6 ^ k` for EVERY `k : ℕ`. -/
theorem standard_model_all_reps_xi6_invariant (k : ℕ) :
    smCenterPhase rep_qL k = 1 ∧
      smCenterPhase rep_uR k = 1 ∧
      smCenterPhase rep_dR k = 1 ∧
      smCenterPhase rep_lL k = 1 ∧
      smCenterPhase rep_eR k = 1 ∧
      smCenterPhase rep_Higgs k = 1 ∧
      smCenterPhase rep_nuR k = 1 :=
  ⟨smCenterPhase_pow_eq_one_of_tong rep_qL_tong k,
   smCenterPhase_pow_eq_one_of_tong rep_uR_tong k,
   smCenterPhase_pow_eq_one_of_tong rep_dR_tong k,
   smCenterPhase_pow_eq_one_of_tong rep_lL_tong k,
   smCenterPhase_pow_eq_one_of_tong rep_eR_tong k,
   smCenterPhase_pow_eq_one_of_tong rep_Higgs_tong k,
   smCenterPhase_pow_eq_one_of_tong rep_nuR_tong k⟩

/-- **General `(q₃, q₂, q₁)` Triple-Product Link `ξ_6`-Invariance Classification**:
for arbitrary integer hypercharges `(q₃, q₂, q₁)` and non-degenerate links (`z ≠ 0`, `U₂ ≠ 0`,
`U₃ ≠ 0`), the triple-product link embedding `(prodLink q3 z U3, prodLink q2 z U2, z ^ q1)` is
invariant under `ξ_6 = (ζ_6, -I₂, ζ_3 I₃)` if and only if `q₃ ≡ -2 [ZMOD 6]`, `q₂ ≡ 3 [ZMOD 6]`,
and `q₁ ≡ 0 [ZMOD 6]`. -/
theorem sm_triple_link_xi6_invariant_iff (q3 q2 q1 : ℤ)
    {z : ℂ} (hz : z ≠ 0)
    {U2 : Matrix (Fin 2) (Fin 2) ℂ} (hU2 : U2 ≠ 0)
    {U3 : Matrix (Fin 3) (Fin 3) ℂ} (hU3 : U3 ≠ 0) :
    (prodLink q3 (zetaN 6 * z) (centerMat 3 (zetaN 3) * U3) = prodLink q3 z U3 ∧
      prodLink q2 (zetaN 6 * z) (centerMat 2 (-1) * U2) = prodLink q2 z U2 ∧
      (zetaN 6 * z) ^ q1 = z ^ q1) ↔
    (q3 ≡ -2 [ZMOD 6] ∧ q2 ≡ 3 [ZMOD 6] ∧ q1 ≡ 0 [ZMOD 6]) := by
  have hz6 : zetaN 6 ≠ 0 := isUnitMod_ne_zero (zetaN_isUnitMod 6)
  have hneg : (-1 : ℂ) = (zetaN 6) ^ (3 : ℤ) := by
    simpa [zpow_natCast] using zeta6_cube_eq_neg_one.symm
  have hz3 : zetaN 3 = (zetaN 6) ^ (2 : ℤ) := by
    simpa [zpow_natCast] using zeta6_sq_eq_zeta3.symm
  have hscalar_eq : ∀ {M : Type} [AddCommGroup M] [Module ℂ M] {v : M} (hv : v ≠ 0)
      {a b : ℂ}, a • v = b • v ↔ a = b := by
    intro M _ _ v hv a b
    constructor
    · intro h
      have hsub : (a - b) • v = 0 := by rw [sub_smul, h, sub_self]
      rcases smul_eq_zero.mp hsub with h0 | hv0
      · exact sub_eq_zero.mp h0
      · exact (hv hv0).elim
    · rintro rfl; rfl
  have h3 :
      prodLink q3 (zetaN 6 * z) (centerMat 3 (zetaN 3) * U3) = prodLink q3 z U3 ↔
        q3 ≡ -2 [ZMOD 6] := by
    unfold prodLink centerMat
    rw [mul_zpow, Matrix.smul_mul, Matrix.one_mul, smul_smul, hscalar_eq hU3]
    have hrew : (zetaN 6) ^ q3 * z ^ q3 * zetaN 3 = ((zetaN 6) ^ (q3 + 2)) * z ^ q3 := by
      rw [hz3, zpow_add₀ hz6]; ring
    rw [hrew]
    have hzq3 : z ^ q3 ≠ 0 := zpow_ne_zero q3 hz
    constructor
    · intro h
      have h1 : (zetaN 6) ^ (q3 + 2) = 1 :=
        mul_right_cancel₀ hzq3 (by rw [one_mul]; exact h)
      have hdvd := (zetaN_zpow_eq_one_iff (by omega) _).mp h1
      rw [Int.modEq_iff_dvd]
      rcases hdvd with ⟨k, hk⟩
      exact ⟨-k, by omega⟩
    · intro hmod
      rw [Int.modEq_iff_dvd] at hmod
      rcases hmod with ⟨k, hk⟩
      have h1 : (zetaN 6) ^ (q3 + 2) = 1 :=
        (zetaN_zpow_eq_one_iff (by omega) _).mpr ⟨-k, by omega⟩
      rw [h1, one_mul]
  have h2 :
      prodLink q2 (zetaN 6 * z) (centerMat 2 (-1) * U2) = prodLink q2 z U2 ↔
        q2 ≡ 3 [ZMOD 6] := by
    unfold prodLink centerMat
    rw [mul_zpow, Matrix.smul_mul, Matrix.one_mul, smul_smul, hscalar_eq hU2]
    have hrew : (zetaN 6) ^ q2 * z ^ q2 * (-1 : ℂ) = ((zetaN 6) ^ (q2 + 3)) * z ^ q2 := by
      rw [hneg, zpow_add₀ hz6]; ring
    rw [hrew]
    have hzq2 : z ^ q2 ≠ 0 := zpow_ne_zero q2 hz
    constructor
    · intro h
      have h1 : (zetaN 6) ^ (q2 + 3) = 1 :=
        mul_right_cancel₀ hzq2 (by rw [one_mul]; exact h)
      have hdvd := (zetaN_zpow_eq_one_iff (by omega) _).mp h1
      rw [Int.modEq_iff_dvd]
      rcases hdvd with ⟨k, hk⟩
      exact ⟨1 - k, by omega⟩
    · intro hmod
      rw [Int.modEq_iff_dvd] at hmod
      rcases hmod with ⟨k, hk⟩
      have h1 : (zetaN 6) ^ (q2 + 3) = 1 :=
        (zetaN_zpow_eq_one_iff (by omega) _).mpr ⟨1 - k, by omega⟩
      rw [h1, one_mul]
  have h1 : (zetaN 6 * z) ^ q1 = z ^ q1 ↔ q1 ≡ 0 [ZMOD 6] := by
    rw [mul_zpow]
    have hzq1 : z ^ q1 ≠ 0 := zpow_ne_zero q1 hz
    constructor
    · intro h
      have hone : (zetaN 6) ^ q1 = 1 :=
        mul_right_cancel₀ hzq1 (by rw [one_mul]; exact h)
      have hdvd := (zetaN_zpow_eq_one_iff (by omega) _).mp hone
      rw [Int.modEq_iff_dvd]
      rcases hdvd with ⟨k, hk⟩
      exact ⟨-k, by omega⟩
    · intro hmod
      rw [Int.modEq_iff_dvd] at hmod
      rcases hmod with ⟨k, hk⟩
      have hone : (zetaN 6) ^ q1 = 1 :=
        (zetaN_zpow_eq_one_iff (by omega) _).mpr ⟨-k, by omega⟩
      rw [hone, one_mul]
  exact ⟨fun ⟨a, b, c⟩ => ⟨h3.mp a, h2.mp b, h1.mp c⟩,
         fun ⟨a, b, c⟩ => ⟨h3.mpr a, h2.mpr b, h1.mpr c⟩⟩

/-- **Exact Standard Model Triple-Product Link Embedding `(q₃, q₂, q₁)` Invariance under `ξ_6`**:
given links `(z, U₂, U₃)` embedded as `(prodLink q3 z U3, prodLink q2 z U2, z ^ q1)`, the
`ξ_6`-transformed links equal the untransformed links for EVERY `(z, U₂, U₃)` (when `z ≠ 0`) if
and only if `q₃ ≡ -2 [ZMOD 6]`, `q₂ ≡ 3 [ZMOD 6]`, and `q₁ ≡ 0 [ZMOD 6]` — in particular satisfied
by our canonical Standard Model embedding `(q₃, q₂, q₁) = (-2, 3, 6)`! -/
theorem sm_triple_link_xi6_invariant (z : ℂ) (U2 : Matrix (Fin 2) (Fin 2) ℂ)
    (U3 : Matrix (Fin 3) (Fin 3) ℂ) (k : ℕ) :
    prodLink (-2) ((zetaN 6) ^ k * z) (centerMat 3 ((zetaN 3) ^ k) * U3) = prodLink (-2) z U3 ∧
      prodLink 3 ((zetaN 6) ^ k * z) (centerMat 2 ((-1 : ℂ) ^ k) * U2) = prodLink 3 z U2 ∧
      ((zetaN 6) ^ k * z) ^ (6 : ℤ) = z ^ (6 : ℤ) := by
  have hz6 : zetaN 6 ≠ 0 := isUnitMod_ne_zero (zetaN_isUnitMod 6)
  refine ⟨?_, ?_, ?_⟩
  · unfold prodLink centerMat
    rw [mul_zpow, Matrix.smul_mul, Matrix.one_mul, smul_smul]
    have hcancel : ((zetaN 6) ^ k) ^ (-2 : ℤ) * z ^ (-2 : ℤ) * (zetaN 3) ^ k = z ^ (-2 : ℤ) := by
      rw [← zeta6_sq_eq_zeta3, ← pow_mul, ← zpow_natCast, ← _root_.zpow_mul,
        ← zpow_natCast]
      have hprod : (zetaN 6) ^ ((k : ℤ) * (-2)) * (zetaN 6) ^ ((2 * k : ℕ) : ℤ) = 1 := by
        rw [← zpow_add₀ hz6]
        have hexp : (k : ℤ) * (-2) + ((2 * k : ℕ) : ℤ) = 0 := by push_cast; ring
        rw [hexp, zpow_zero]
      calc
        (zetaN 6) ^ ((k : ℤ) * (-2)) * z ^ (-2 : ℤ) * (zetaN 6) ^ ((2 * k : ℕ) : ℤ)
            = ((zetaN 6) ^ ((k : ℤ) * (-2)) * (zetaN 6) ^ ((2 * k : ℕ) : ℤ)) * z ^ (-2 : ℤ) := by
              ring
        _ = z ^ (-2 : ℤ) := by rw [hprod, one_mul]
    rw [hcancel]
  · unfold prodLink centerMat
    rw [mul_zpow, Matrix.smul_mul, Matrix.one_mul, smul_smul]
    have hcancel : ((zetaN 6) ^ k) ^ (3 : ℤ) * z ^ (3 : ℤ) * (-1 : ℂ) ^ k = z ^ (3 : ℤ) := by
      have h1 : ((zetaN 6) ^ k) ^ (3 : ℤ) = (-1 : ℂ) ^ k := by
        rw [show (3 : ℤ) = ((3 : ℕ) : ℤ) by rfl, zpow_natCast, ← pow_mul, mul_comm k 3, pow_mul,
          zeta6_cube_eq_neg_one]
      have hsq : (-1 : ℂ) ^ k * (-1 : ℂ) ^ k = 1 := by
        rw [← mul_pow]
        norm_num
      rw [h1]
      calc
        (-1 : ℂ) ^ k * z ^ (3 : ℤ) * (-1 : ℂ) ^ k = ((-1 : ℂ) ^ k * (-1 : ℂ) ^ k) * z ^ (3 : ℤ) := by
          ring
        _ = z ^ (3 : ℤ) := by rw [hsq, one_mul]
    rw [hcancel]
  · rw [mul_zpow]
    have h6 : ((zetaN 6) ^ k) ^ (6 : ℤ) = 1 := by
      rw [show (6 : ℤ) = ((6 : ℕ) : ℤ) by rfl, zpow_natCast, ← pow_mul, mul_comm k 6, pow_mul,
        zetaN_pow_N (by omega), one_pow]
    rw [h6, one_mul]

/-- Exact Tong Dirac quantization condition between electric charges `(z₂ᵉ, z₃ᵉ, q)` and magnetic
charges `(z₂ᵐ, z₃ᵐ, g₆)` where `g₆ = 6 g ∈ ℤ`:
`3 z₂ᵉ z₂ᵐ + 2 z₃ᵉ z₃ᵐ - q g₆ ≡ 0 [ZMOD 6]` (`Tong arXiv:1705.01853`, eq. (3.1)). -/
def DiracQuantSM (z2e z3e q z2m z3m g6 : ℤ) : Prop :=
  3 * z2e * z2m + 2 * z3e * z3m - q * g6 ≡ 0 [ZMOD 6]

/-- Exact integer-`g` specialization (`g₆ = 6 g`):
`3 z₂ᵉ z₂ᵐ + 2 z₃ᵉ z₃ᵐ - 6 q g ≡ 0 [ZMOD 6]`. -/
def DiracQuantSMInt (z2e z3e q z2m z3m g : ℤ) : Prop :=
  3 * z2e * z2m + 2 * z3e * z3m - 6 * q * g ≡ 0 [ZMOD 6]

/-- Exact equivalence between Tong's integer congruence `DiracQuantSM` and the complex Aharonov–Bohm
Dirac phase condition `(-1)^{z₂ᵉ z₂ᵐ} (ζ₃)^{z₃ᵉ z₃ᵐ} exp(-2πi q (g₆ / 6)) = 1`. -/
theorem diracQuantSM_iff_complex_phase (z2e z3e q z2m z3m g6 : ℤ) :
    DiracQuantSM z2e z3e q z2m z3m g6 ↔
      (-1 : ℂ) ^ (z2e * z2m) * (zetaN 3) ^ (z3e * z3m) *
        Complex.exp ((-(2 * Real.pi * (q : ℝ) * ((g6 : ℝ) / 6) : ℝ) : ℂ) * Complex.I) = 1 := by
  have hz6 : zetaN 6 ≠ 0 := isUnitMod_ne_zero (zetaN_isUnitMod 6)
  have hneg : (-1 : ℂ) = (zetaN 6) ^ (3 : ℤ) := by
    simpa [zpow_natCast] using zeta6_cube_eq_neg_one.symm
  have hz3 : zetaN 3 = (zetaN 6) ^ (2 : ℤ) := by
    simpa [zpow_natCast] using zeta6_sq_eq_zeta3.symm
  have hexp :
      Complex.exp ((-(2 * Real.pi * (q : ℝ) * ((g6 : ℝ) / 6) : ℝ) : ℂ) * Complex.I) =
        (zetaN 6) ^ (-(q * g6)) := by
    rw [zetaN_zpow]
    congr 1
    push_cast
    ring
  rw [hneg, hz3, hexp, ← _root_.zpow_mul, ← _root_.zpow_mul, ← zpow_add₀ hz6, ← zpow_add₀ hz6,
    zetaN_zpow_eq_one_iff (by omega)]
  unfold DiracQuantSM
  rw [Int.modEq_iff_dvd]
  have hrew : 3 * (z2e * z2m) + 2 * (z3e * z3m) + -(q * g6) =
      3 * z2e * z2m + 2 * z3e * z3m - q * g6 := by ring
  rw [hrew, zero_sub, dvd_neg]
  rfl

/-- **Exact Coprime `gcd(2, 3) = 1` Splitting of Integer-`g` Dirac Quantization**:
when `g ∈ ℤ`, `3 z₂ᵉ z₂ᵐ + 2 z₃ᵉ z₃ᵐ - 6 q g ≡ 0 [ZMOD 6] ↔ 2 ∣ (z₂ᵉ z₂ᵐ) ∧ 3 ∣ (z₃ᵉ z₃ᵐ)`. -/
theorem diracQuantSMInt_iff_dvd (z2e z3e q z2m z3m g : ℤ) :
    DiracQuantSMInt z2e z3e q z2m z3m g ↔ (2 : ℤ) ∣ (z2e * z2m) ∧ (3 : ℤ) ∣ (z3e * z3m) := by
  unfold DiracQuantSMInt
  rw [Int.modEq_iff_dvd, zero_sub, dvd_neg]
  constructor
  · rintro ⟨k, hk⟩
    exact ⟨⟨3 * k + 3 * q * g - z3e * z3m - z2e * z2m, by linarith⟩,
           ⟨z3e * z3m + z2e * z2m - 2 * k - 2 * q * g, by linarith⟩⟩
  · rintro ⟨⟨a, ha⟩, ⟨b, hb⟩⟩
    refine ⟨a + b - q * g, ?_⟩
    linarith

/-- **Exact Tong `Γ = ℤ_6` Magnetic Monopole Compatibility Theorem**:
for EVERY representation `r` satisfying Tong's `ℤ_6` congruence (`q ≡ 3 z₂ᵉ - 2 z₃ᵉ [ZMOD 6]`) and
EVERY magnetic line satisfying `g₆ ≡ 3 z₂ᵐ + 2 z₃ᵐ [ZMOD 6]` (including the minimal fractional
monopoles `(1, 0, 3)`, `(0, 1, 2)`, and minimal EM monopole `(1, 2, 1)` with `g = 1/6`), Dirac
quantization holds identically! -/
theorem diracQuantSM_of_tongZ6 {r : SMRepCharge} (hr : SatisfiesTongZ6 r)
    (z2m z3m g6 : ℤ) (hmag : g6 ≡ 3 * z2m + 2 * z3m [ZMOD 6]) :
    DiracQuantSM r.z2 r.z3 r.q z2m z3m g6 := by
  unfold SatisfiesTongZ6 at hr
  unfold DiracQuantSM
  rw [Int.modEq_iff_dvd] at hr hmag ⊢
  rcases hr with ⟨a, ha⟩
  rcases hmag with ⟨b, hb⟩
  have hq : r.q = 3 * r.z2 - 2 * r.z3 - 6 * a := by linarith
  have hg : g6 = 3 * z2m + 2 * z3m - 6 * b := by linarith
  rw [hq, hg]
  refine ⟨r.z2 * z2m + r.z2 * z3m - r.z3 * z2m - r.z3 * z3m -
    (3 * r.z2 - 2 * r.z3) * b - a * (3 * z2m + 2 * z3m) + 6 * a * b, ?_⟩
  ring

/-- Concrete verification of Tong's three minimal fractional magnetic monopoles under `Γ = ℤ_6`:
`(z₂ᵐ, z₃ᵐ, g₆) = (1, 0, 3)` (`g = 1/2`), `(0, 1, 2)` (`g = 1/3`), and `(1, 2, 1)` (`g = 1/6`). -/
theorem tongZ6_minimal_monopoles {r : SMRepCharge} (hr : SatisfiesTongZ6 r) :
    DiracQuantSM r.z2 r.z3 r.q 1 0 3 ∧
      DiracQuantSM r.z2 r.z3 r.q 0 1 2 ∧
      DiracQuantSM r.z2 r.z3 r.q 1 2 1 :=
  ⟨diracQuantSM_of_tongZ6 hr 1 0 3 (by decide),
   diracQuantSM_of_tongZ6 hr 0 1 2 (by decide),
   diracQuantSM_of_tongZ6 hr 1 2 1 (by decide)⟩

/-- **Exact EWSB Electric Charge Quantization from `ℤ_6` (`Tong arXiv:1705.01853`)**:
with `6 Q = q + 3 λ₂` where `λ₂ ≡ z₂ [ZMOD 2]` (twice weak isospin `2 T₃`), every Standard Model
representation obeys `6 Q ≡ -2 z₃ [ZMOD 6]`, hence `2 ∣ 6 Q` (`Q ∈ (1/3) ℤ`), and every color
singlet (`3 ∣ z₃`) has **integer electric charge** (`6 ∣ (q + 3 λ₂)`). -/
theorem ewsb_charge_quantization_of_tongZ6 {r : SMRepCharge} (hr : SatisfiesTongZ6 r)
    (lam2 : ℤ) (hlam : lam2 ≡ r.z2 [ZMOD 2]) :
    (r.q + 3 * lam2 ≡ -2 * r.z3 [ZMOD 6]) ∧
      ((3 : ℤ) ∣ r.z3 → (6 : ℤ) ∣ (r.q + 3 * lam2)) := by
  unfold SatisfiesTongZ6 at hr
  rw [Int.modEq_iff_dvd] at hr hlam
  rcases hr with ⟨a, ha⟩
  rcases hlam with ⟨b, hb⟩
  have h1' : r.q + 3 * lam2 ≡ -2 * r.z3 [ZMOD 6] := by
    rw [Int.modEq_iff_dvd]
    exact ⟨a + b - r.z2, by omega⟩
  refine ⟨h1', fun ⟨c, hc⟩ => ?_⟩
  exact ⟨r.z2 - a - b - c, by omega⟩

/-- **Exact Coprime `gcd(2, 3) = 1` Breaking by a Unit-Charge `q₁ = 1` Abelian Singlet**:
adding `rep_singlet1 = (0, 0, 1)` breaks ALL THREE nontrivial subgroups `ℤ_6`, `ℤ_2`, `ℤ_3`
simultaneously, and via Dirac quantization forces `6 ∣ g₆` (`g ∈ ℤ`), eliminating every fractional
magnetic monopole! -/
theorem unit_charge_singlet_breaks_all_z6_subgroups :
    Nat.Coprime 2 3 ∧
      ¬ SatisfiesTongZ6 rep_singlet1 ∧
      smCenterPhase rep_singlet1 1 ≠ 1 ∧
      smCenterPhase rep_singlet1 2 ≠ 1 ∧
      smCenterPhase rep_singlet1 3 ≠ 1 ∧
      (∀ z2m z3m g6 : ℤ, DiracQuantSM 0 0 1 z2m z3m g6 ↔ (6 : ℤ) ∣ g6) := by
  refine ⟨by decide, by unfold SatisfiesTongZ6 rep_singlet1; decide, ?_, ?_, ?_, ?_⟩
  · intro h; rw [smCenterPhase_eq_one_iff_tong] at h
    unfold SatisfiesTongZ6 rep_singlet1 at h; revert h; decide
  · intro h; rw [smCenterPhase_sq_eq_one_iff] at h
    unfold rep_singlet1 at h; revert h; decide
  · intro h; rw [smCenterPhase_cube_eq_one_iff] at h
    unfold rep_singlet1 at h; revert h; decide
  · intro z2m z3m g6
    unfold DiracQuantSM
    rw [Int.modEq_iff_dvd]
    simp only [mul_zero, zero_mul, zero_add, zero_sub, one_mul, neg_neg]

end StandardModelZ6

end Pillar1StandardModelQuotients

/-! ## Pillar 2: Exact Local `ℤ_N` & `ℤ_6` Quotient Selection Rules & Lepton Quotient-Breaking (`B57` Part C / `B60`) -/

section Pillar2QuotientSelectionRules

/-! ### 2A. Exact Finite Cyclic Root-of-Unity Character Orthogonality -/

section CharacterOrthogonality

/-- Exact geometric-series identity over `Fin N` for any complex number `ω`:
`(ω - 1) * ∑ k : Fin N, ω ^ k.val = ω ^ N - 1`. -/
theorem geom_sum_fin_mul (N : ℕ) (ω : ℂ) :
    (ω - 1) * ∑ k : Fin N, ω ^ k.val = ω ^ N - 1 := by
  rw [Fin.sum_univ_eq_sum_range (fun k => ω ^ k) N, mul_comm]
  exact geom_sum_mul ω N

/-- **Exact Root-of-Unity Vanishing Sum**:
if `ω ^ N = 1` and `ω ≠ 1`, then `∑ k : Fin N, ω ^ k.val = 0`. -/
theorem sum_pow_root_of_unity_eq_zero {N : ℕ} {ω : ℂ} (hpow : ω ^ N = 1) (hne : ω ≠ 1) :
    ∑ k : Fin N, ω ^ k.val = 0 := by
  have h := geom_sum_fin_mul N ω
  rw [hpow, sub_self] at h
  exact (mul_eq_zero.mp h).resolve_left (sub_ne_zero.mpr hne)

/-- Exact trivial root-of-unity sum: `∑ k : Fin N, (1 : ℂ) ^ k.val = N`. -/
theorem sum_pow_one_eq_card (N : ℕ) :
    ∑ k : Fin N, (1 : ℂ) ^ k.val = (N : ℂ) := by
  simp

/-- Finite cyclic character `χ_r(k) = exp(2π i r k / N)` on `Fin N`. -/
noncomputable def znChar (N : ℕ) (r : ℤ) (k : Fin N) : ℂ :=
  Complex.exp (((2 * Real.pi * (r : ℝ) * (k.val : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I)

/-- Identification of `znChar N r k` with `((ζ_N) ^ r) ^ k.val`. -/
theorem znChar_eq_zpow_pow (N : ℕ) (r : ℤ) (k : Fin N) :
    znChar N r k = ((zetaN N) ^ r) ^ k.val := by
  rw [zetaN_zpow, ← Complex.exp_nat_mul]
  unfold znChar
  congr 1
  push_cast
  ring

/-- **Exact Complex Character Orthogonality (Vanishing Case)**:
for `N ≥ 1` and any integer frequency `r` not divisible by `N`,
`∑ k : Fin N, exp(2π i r k / N) = 0`. -/
theorem znChar_sum_eq_zero_of_not_dvd {N : ℕ} (hN : 1 ≤ N) {r : ℤ} (hndvd : ¬ ((N : ℤ) ∣ r)) :
    ∑ k : Fin N, znChar N r k = 0 := by
  simp_rw [znChar_eq_zpow_pow]
  apply sum_pow_root_of_unity_eq_zero
  · rw [← zpow_natCast, ← _root_.zpow_mul, mul_comm, _root_.zpow_mul, zpow_natCast,
      zetaN_pow_N hN, _root_.one_zpow]
  · intro heq
    exact hndvd ((zetaN_zpow_eq_one_iff hN r).mp heq)

/-- Exact complex character vanishing for `1 ≤ r < N`. -/
theorem znChar_sum_eq_zero_of_lt {N r : ℕ} (hr1 : 1 ≤ r) (hrN : r < N) :
    ∑ k : Fin N, znChar N (r : ℤ) k = 0 := by
  apply znChar_sum_eq_zero_of_not_dvd (by omega)
  intro hdvd
  have hnat : N ∣ r := Int.natCast_dvd_natCast.mp hdvd
  have hle : N ≤ r := Nat.le_of_dvd (by omega) hnat
  omega

/-- **Exact Complex Character Orthogonality (Resonant Case)**:
for `N ≥ 1` and `(N : ℤ) ∣ r`, `∑ k : Fin N, exp(2π i r k / N) = N`. -/
theorem znChar_sum_eq_N_of_dvd {N : ℕ} (hN : 1 ≤ N) {r : ℤ} (hdvd : (N : ℤ) ∣ r) :
    ∑ k : Fin N, znChar N r k = (N : ℂ) := by
  simp_rw [znChar_eq_zpow_pow]
  rw [(zetaN_zpow_eq_one_iff hN r).mpr hdvd]
  exact sum_pow_one_eq_card N

/-- Exact complex character inner-product orthogonality relation on `Fin N`:
`(1 / N) ∑ k, star(χ_{r₁}(k)) * χ_{r₂}(k) = if N ∣ (r₂ - r₁) then 1 else 0`. -/
theorem znChar_inner_product {N : ℕ} (hN : 1 ≤ N) (r₁ r₂ : ℤ) :
    (1 / (N : ℂ)) * ∑ k : Fin N, star (znChar N r₁ k) * znChar N r₂ k =
      if (N : ℤ) ∣ (r₂ - r₁) then 1 else 0 := by
  have hNne : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hprod : ∀ k : Fin N, star (znChar N r₁ k) * znChar N r₂ k = znChar N (r₂ - r₁) k := by
    intro k
    unfold znChar
    rw [star_exp_mul_I, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  simp_rw [hprod]
  split_ifs with hdvd
  · rw [znChar_sum_eq_N_of_dvd hN hdvd]
    field_simp [hNne]
  · rw [znChar_sum_eq_zero_of_not_dvd hN hdvd, mul_zero]

/-- Shifted complex exponential sum factorization:
`∑ k : Fin N, exp(i (θ + 2π r k / N)) = exp(i θ) * ∑ k : Fin N, znChar N r k`. -/
theorem sum_exp_shift_eq_mul_znChar (N : ℕ) (r : ℤ) (θ : ℝ) :
    ∑ k : Fin N,
        Complex.exp (((θ + 2 * Real.pi * (r : ℝ) * (k.val : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I) =
      Complex.exp ((θ : ℂ) * Complex.I) * ∑ k : Fin N, znChar N r k := by
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  unfold znChar
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

/-- **Exact Real Cosine Shift Vanishing**:
for `N ≥ 1`, any `θ : ℝ`, and any `r : ℤ` with `¬ (N ∣ r)`,
`∑ k : Fin N, cos(θ + 2π r k / N) = 0`. -/
theorem sum_cos_shift_eq_zero_of_not_dvd {N : ℕ} (hN : 1 ≤ N) {r : ℤ}
    (hndvd : ¬ ((N : ℤ) ∣ r)) (θ : ℝ) :
    ∑ k : Fin N, Real.cos (θ + 2 * Real.pi * (r : ℝ) * (k.val : ℝ) / (N : ℝ)) = 0 := by
  have h := congrArg Complex.re (sum_exp_shift_eq_mul_znChar N r θ)
  rw [znChar_sum_eq_zero_of_not_dvd hN hndvd, mul_zero, Complex.zero_re, Complex.re_sum] at h
  rw [← h]
  apply Finset.sum_congr rfl
  intro k _
  rw [Complex.exp_ofReal_mul_I_re]

/-- **Exact Real Sine Shift Vanishing**:
for `N ≥ 1`, any `θ : ℝ`, and any `r : ℤ` with `¬ (N ∣ r)`,
`∑ k : Fin N, sin(θ + 2π r k / N) = 0`. -/
theorem sum_sin_shift_eq_zero_of_not_dvd {N : ℕ} (hN : 1 ≤ N) {r : ℤ}
    (hndvd : ¬ ((N : ℤ) ∣ r)) (θ : ℝ) :
    ∑ k : Fin N, Real.sin (θ + 2 * Real.pi * (r : ℝ) * (k.val : ℝ) / (N : ℝ)) = 0 := by
  have h := congrArg Complex.im (sum_exp_shift_eq_mul_znChar N r θ)
  rw [znChar_sum_eq_zero_of_not_dvd hN hndvd, mul_zero, Complex.zero_im, Complex.im_sum] at h
  rw [← h]
  apply Finset.sum_congr rfl
  intro k _
  rw [Complex.exp_ofReal_mul_I_im]

/-- **Exact Real Cosine Shift Resonance**:
when `(N : ℤ) ∣ r`, `∑ k : Fin N, cos(θ + 2π r k / N) = N * cos θ`. -/
theorem sum_cos_shift_eq_N_mul_of_dvd {N : ℕ} (hN : 1 ≤ N) {r : ℤ}
    (hdvd : (N : ℤ) ∣ r) (θ : ℝ) :
    ∑ k : Fin N, Real.cos (θ + 2 * Real.pi * (r : ℝ) * (k.val : ℝ) / (N : ℝ)) =
      (N : ℝ) * Real.cos θ := by
  have h := congrArg Complex.re (sum_exp_shift_eq_mul_znChar N r θ)
  rw [znChar_sum_eq_N_of_dvd hN hdvd, Complex.re_sum] at h
  simp only [Complex.exp_ofReal_mul_I_re, Complex.mul_re, Complex.natCast_re,
    Complex.natCast_im, mul_zero, sub_zero] at h
  linarith

/-- **Exact Real Sine Shift Resonance**:
when `(N : ℤ) ∣ r`, `∑ k : Fin N, sin(θ + 2π r k / N) = N * sin θ`. -/
theorem sum_sin_shift_eq_N_mul_of_dvd {N : ℕ} (hN : 1 ≤ N) {r : ℤ}
    (hdvd : (N : ℤ) ∣ r) (θ : ℝ) :
    ∑ k : Fin N, Real.sin (θ + 2 * Real.pi * (r : ℝ) * (k.val : ℝ) / (N : ℝ)) =
      (N : ℝ) * Real.sin θ := by
  have h := congrArg Complex.im (sum_exp_shift_eq_mul_znChar N r θ)
  rw [znChar_sum_eq_N_of_dvd hN hdvd, Complex.im_sum] at h
  simp only [Complex.exp_ofReal_mul_I_im, Complex.mul_im, Complex.natCast_re,
    Complex.natCast_im, mul_zero, zero_add] at h
  linarith

/-- Scaled-harmonic cosine shift vanishing: for `¬ (N ∣ r)`,
`∑ k : Fin N, cos(r * (θ + 2π k / N)) = 0`. -/
theorem sum_cos_mul_shift_eq_zero_of_not_dvd {N : ℕ} (hN : 1 ≤ N) {r : ℤ}
    (hndvd : ¬ ((N : ℤ) ∣ r)) (θ : ℝ) :
    ∑ k : Fin N, Real.cos ((r : ℝ) * (θ + 2 * Real.pi * (k.val : ℝ) / (N : ℝ))) = 0 := by
  have h := sum_cos_shift_eq_zero_of_not_dvd hN hndvd ((r : ℝ) * θ)
  convert h using 2 with k
  congr 1
  ring

/-- Scaled-harmonic cosine shift resonance: when `(N : ℤ) ∣ r`,
`∑ k : Fin N, cos(r * (θ + 2π k / N)) = N * cos(r * θ)`. -/
theorem sum_cos_mul_shift_eq_N_mul_of_dvd {N : ℕ} (hN : 1 ≤ N) {r : ℤ}
    (hdvd : (N : ℤ) ∣ r) (θ : ℝ) :
    ∑ k : Fin N, Real.cos ((r : ℝ) * (θ + 2 * Real.pi * (k.val : ℝ) / (N : ℝ))) =
      (N : ℝ) * Real.cos ((r : ℝ) * θ) := by
  have h := sum_cos_shift_eq_N_mul_of_dvd hN hdvd ((r : ℝ) * θ)
  convert h using 2 with k
  congr 1
  ring

end CharacterOrthogonality

/-! ### 2B. Exact Local `ℤ_N` Quotient Vanishing & Invariant Survivors (`B57` Part C / `B60`) -/

section LocalZNSelection

/-- Real finite `ℤ_N` orbit average `(1 / N) ∑_{k : Fin N} f k`. -/
noncomputable def znAvg (N : ℕ) (f : Fin N → ℝ) : ℝ :=
  (1 / (N : ℝ)) * ∑ k : Fin N, f k

/-- Complex finite `ℤ_N` orbit average `(1 / N) ∑_{k : Fin N} f k`. -/
noncomputable def znAvgC (N : ℕ) (f : Fin N → ℂ) : ℂ :=
  (1 / (N : ℂ)) * ∑ k : Fin N, f k

/-- Any `ℤ_N`-invariant real observable survives `znAvg` identically unchanged (`N ≥ 1`). -/
theorem znAvg_const {N : ℕ} (hN : 1 ≤ N) (c : ℝ) :
    znAvg N (fun _ => c) = c := by
  have hNne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  unfold znAvg
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [hNne]

/-- Any `ℤ_N`-invariant complex observable survives `znAvgC` identically unchanged (`N ≥ 1`). -/
theorem znAvgC_const {N : ℕ} (hN : 1 ≤ N) (c : ℂ) :
    znAvgC N (fun _ => c) = c := by
  have hNne : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  unfold znAvgC
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [hNne]

/-- **Exact Bare `U(1)` Plaquette Vanishing under Local `ℤ_N` Quotient (`N ≥ 2`)**:
`znAvg N (fun k => cos(θ_p + 2π k / N)) = 0`. -/
theorem znAvg_bare_u1_plaq_eq_zero {N : ℕ} (hN : 2 ≤ N) (θ_p : ℝ) :
    znAvg N (fun k => Real.cos (θ_p + 2 * Real.pi * (k.val : ℝ) / (N : ℝ))) = 0 := by
  unfold znAvg
  have hndvd : ¬ ((N : ℤ) ∣ (1 : ℤ)) := by
    intro hdvd
    have hnat : N ∣ 1 := Int.natCast_dvd_natCast.mp hdvd
    have hle : N ≤ 1 := Nat.le_of_dvd one_pos hnat
    omega
  have hsum := sum_cos_shift_eq_zero_of_not_dvd (by omega : 1 ≤ N) hndvd θ_p
  have hrw :
      ∑ k : Fin N, Real.cos (θ_p + 2 * Real.pi * (k.val : ℝ) / (N : ℝ)) =
        ∑ k : Fin N, Real.cos (θ_p + 2 * Real.pi * ((1 : ℤ) : ℝ) * (k.val : ℝ) / (N : ℝ)) := by
    apply Finset.sum_congr rfl
    intro k _
    congr 1
    push_cast
    ring
  rw [hrw, hsum, mul_zero]

/-- Exact complex bare `U(1)` plaquette vanishing under local `ℤ_N` averaging (`N ≥ 2`). -/
theorem znAvgC_bare_u1_plaq_eq_zero {N : ℕ} (hN : 2 ≤ N) (θ_p : ℝ) :
    znAvgC N (fun k =>
        Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I)) = 0 := by
  unfold znAvgC
  have hndvd : ¬ ((N : ℤ) ∣ (1 : ℤ)) := by
    intro hdvd
    have hnat : N ∣ 1 := Int.natCast_dvd_natCast.mp hdvd
    have hle : N ≤ 1 := Nat.le_of_dvd one_pos hnat
    omega
  have hrw :
      ∑ k : Fin N,
          Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I) =
        ∑ k : Fin N,
          Complex.exp (((θ_p + 2 * Real.pi * ((1 : ℤ) : ℝ) * (k.val : ℝ) / (N : ℝ) : ℝ) : ℂ) *
            Complex.I) := by
    apply Finset.sum_congr rfl
    intro k _
    congr 2
    push_cast
    ring
  rw [hrw, sum_exp_shift_eq_mul_znChar, znChar_sum_eq_zero_of_not_dvd (by omega) hndvd,
    mul_zero, mul_zero]

/-- **Exact Bare `SU(N)` Fundamental Plaquette Vanishing under Local `ℤ_N` Quotient (`N ≥ 2`)**:
averaging `Tr(e^{-2π i k / N} U_p)` over `k : Fin N` gives identically `0`. -/
theorem znAvgC_bare_suN_plaq_eq_zero {N : ℕ} (hN : 2 ≤ N) (U_p : Matrix (Fin N) (Fin N) ℂ) :
    znAvgC N (fun k => (((star (zetaN N)) ^ k.val) • U_p).trace) = 0 := by
  unfold znAvgC
  have htr : ∀ k : Fin N, (((star (zetaN N)) ^ k.val) • U_p).trace =
      ((star (zetaN N)) ^ k.val) * U_p.trace := by
    intro k; rw [Matrix.trace_smul, smul_eq_mul]
  simp_rw [htr, ← Finset.sum_mul]
  have hpow : (star (zetaN N)) ^ N = 1 := by
    have h1 : star ((zetaN N) ^ N) = (star (zetaN N)) ^ N := by simp
    rw [← h1, zetaN_pow_N (by omega), star_one]
  have hne : star (zetaN N) ≠ 1 := by
    intro heq
    have h1 : zetaN N = 1 := by
      have h2 := congrArg star heq
      simpa using h2
    exact zetaN_ne_one_of_ge_two hN h1
  rw [sum_pow_root_of_unity_eq_zero hpow hne, zero_mul, mul_zero]

/-- **Exact Bare `SU(N)` Real-Trace Wilson Plaquette Vanishing under Local `ℤ_N` Quotient (`N ≥ 2`)**:
`znAvg N (fun k => Re Tr(e^{-2π i k / N} U_p)) = 0`. -/
theorem znAvg_bare_suN_plaq_re_eq_zero {N : ℕ} (hN : 2 ≤ N) (U_p : Matrix (Fin N) (Fin N) ℂ) :
    znAvg N (fun k => ((((star (zetaN N)) ^ k.val) • U_p).trace).re) = 0 := by
  have hc := congrArg Complex.re (znAvgC_bare_suN_plaq_eq_zero hN U_p)
  unfold znAvgC at hc
  unfold znAvg
  have hdiv : (1 / (N : ℂ)) = (((1 / (N : ℝ) : ℝ) : ℂ)) := by push_cast; rfl
  rw [hdiv, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero,
    Complex.re_sum, Complex.zero_re] at hc
  exact hc

/-- **Exact `ℤ_N` Invariance of the Unified `U(N)` Product Plaquette `W_p = e^{i θ_p} • U_p`**:
simultaneous shifts `θ_p ↦ θ_p + 2π k / N` and `U_p ↦ ζ_N^{-k} • U_p` leave `W_p` strictly
invariant for EVERY `k : Fin N`. -/
theorem unified_uN_plaq_zN_invariant (N : ℕ) (θ_p : ℝ) (U_p : Matrix (Fin N) (Fin N) ℂ)
    (k : Fin N) :
    phiUN
        (Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I))
        (((star (zetaN N)) ^ k.val) • U_p) =
      phiUN (Complex.exp ((θ_p : ℂ) * Complex.I)) U_p := by
  unfold phiUN
  rw [smul_smul]
  have hsplit :
      Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I) =
        Complex.exp ((θ_p : ℂ) * Complex.I) * (zetaN N) ^ k.val := by
    rw [zetaN_pow, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  rw [hsplit, mul_assoc, ← mul_pow, zetaN_isUnitMod N, one_pow, mul_one]

/-- The unified `U(N)` product plaquette real trace survives `ℤ_N` averaging identically unchanged. -/
theorem znAvg_unified_uN_plaq_re_invariant {N : ℕ} (hN : 1 ≤ N) (θ_p : ℝ)
    (U_p : Matrix (Fin N) (Fin N) ℂ) :
    znAvg N (fun k =>
        ((phiUN
            (Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / (N : ℝ) : ℝ) : ℂ) * Complex.I))
            (((star (zetaN N)) ^ k.val) • U_p)).trace).re) =
      ((phiUN (Complex.exp ((θ_p : ℂ) * Complex.I)) U_p).trace).re := by
  simp_rw [unified_uN_plaq_zN_invariant]
  exact znAvg_const hN _

/-- **Exact `ℤ_N` Invariance of the Determinant Phase `cos(N θ_p)`**:
`cos(N * (θ_p + 2π k / N)) = cos(N θ_p)` for EVERY `k : Fin N` (`N ≥ 1`). -/
theorem cos_N_theta_zN_invariant {N : ℕ} (hN : 1 ≤ N) (θ_p : ℝ) (k : Fin N) :
    Real.cos ((N : ℝ) * (θ_p + 2 * Real.pi * (k.val : ℝ) / (N : ℝ))) =
      Real.cos ((N : ℝ) * θ_p) := by
  have hNne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have harg : (N : ℝ) * (θ_p + 2 * Real.pi * (k.val : ℝ) / (N : ℝ)) =
      (N : ℝ) * θ_p + (k.val : ℝ) * (2 * Real.pi) := by
    field_simp [hNne]
  rw [harg]
  exact Real.cos_add_nat_mul_two_pi ((N : ℝ) * θ_p) k.val

/-- Exact identification of `Re det(W_p)` with `cos(N θ_p)` for `W_p = e^{i θ_p} • U_p` with
`U_p ∈ SU(N)`. -/
theorem unified_uN_plaq_det_re_eq_cos {N : ℕ} (θ_p : ℝ) {U_p : Matrix (Fin N) (Fin N) ℂ}
    (hdet : U_p.det = 1) :
    ((phiUN (Complex.exp ((θ_p : ℂ) * Complex.I)) U_p).det).re = Real.cos ((N : ℝ) * θ_p) := by
  rw [phiUN_det, hdet, mul_one, ← Complex.exp_nat_mul]
  have harg : (N : ℂ) * ((θ_p : ℂ) * Complex.I) = (((N : ℝ) * θ_p : ℝ) : ℂ) * Complex.I := by
    push_cast; ring
  rw [harg, Complex.exp_ofReal_mul_I_re]

/-- The determinant phase `cos(N θ_p)` survives `ℤ_N` averaging identically unchanged. -/
theorem znAvg_cos_N_theta_invariant {N : ℕ} (hN : 1 ≤ N) (θ_p : ℝ) :
    znAvg N (fun k => Real.cos ((N : ℝ) * (θ_p + 2 * Real.pi * (k.val : ℝ) / (N : ℝ)))) =
      Real.cos ((N : ℝ) * θ_p) := by
  simp_rw [cos_N_theta_zN_invariant hN]
  exact znAvg_const hN _

/-- Exact `ℤ_N` invariance of the adjoint `SU(N)` plaquette observable `|Tr(U_p)|²` for every
`k : Fin N`. -/
theorem adjoint_suN_plaq_zN_invariant (N : ℕ) (U_p : Matrix (Fin N) (Fin N) ℂ) (k : Fin N) :
    Complex.normSq ((((star (zetaN N)) ^ k.val) • U_p).trace) = Complex.normSq U_p.trace := by
  rw [Matrix.trace_smul, smul_eq_mul, map_mul]
  have hunit : IsUnitMod ((star (zetaN N)) ^ k.val) :=
    isUnitMod_pow (isUnitMod_star (zetaN_isUnitMod N)) k.val
  have hnorm : ‖(star (zetaN N)) ^ k.val‖ = 1 :=
    (isUnitMod_iff_norm_eq_one _).mp hunit
  rw [Complex.normSq_eq_norm_sq, hnorm]
  norm_num

end LocalZNSelection

/-! ### 2C. Exact Local `ℤ_6` Triple-Product Selection Rule for `(q₃, q₂, q₁) = (-2, 3, 6)` -/

section LocalZ6Selection

/-- **Exact Local `ℤ_6` Vanishing of All Bare `U(1)` Harmonics `r ∈ {1, 2, 3, 4, 5}`**:
`∑ k : Fin 6, cos(r * (θ_p + 2π k / 6)) = 0` for every `1 ≤ r ≤ 5`. -/
theorem z6_sum_cos_harmonics_eq_zero {r : ℤ} (hr1 : 1 ≤ r) (hr5 : r ≤ 5) (θ_p : ℝ) :
    ∑ k : Fin 6, Real.cos ((r : ℝ) * (θ_p + 2 * Real.pi * (k.val : ℝ) / 6)) = 0 := by
  have hndvd : ¬ ((6 : ℤ) ∣ r) := by
    rintro ⟨m, hm⟩
    omega
  simpa using sum_cos_mul_shift_eq_zero_of_not_dvd (N := 6) (by omega) hndvd θ_p

/-- Explicit `znAvg 6` vanishing for all five bare `U(1)` harmonics `r = 1, 2, 3, 4, 5`. -/
theorem z6_avg_cos_harmonics_1_to_5_eq_zero (θ_p : ℝ) :
    znAvg 6 (fun k => Real.cos (1 * (θ_p + 2 * Real.pi * (k.val : ℝ) / 6))) = 0 ∧
      znAvg 6 (fun k => Real.cos (2 * (θ_p + 2 * Real.pi * (k.val : ℝ) / 6))) = 0 ∧
      znAvg 6 (fun k => Real.cos (3 * (θ_p + 2 * Real.pi * (k.val : ℝ) / 6))) = 0 ∧
      znAvg 6 (fun k => Real.cos (4 * (θ_p + 2 * Real.pi * (k.val : ℝ) / 6))) = 0 ∧
      znAvg 6 (fun k => Real.cos (5 * (θ_p + 2 * Real.pi * (k.val : ℝ) / 6))) = 0 := by
  have h1 := z6_sum_cos_harmonics_eq_zero (r := 1) (by omega) (by omega) θ_p
  have h2 := z6_sum_cos_harmonics_eq_zero (r := 2) (by omega) (by omega) θ_p
  have h3 := z6_sum_cos_harmonics_eq_zero (r := 3) (by omega) (by omega) θ_p
  have h4 := z6_sum_cos_harmonics_eq_zero (r := 4) (by omega) (by omega) θ_p
  have h5 := z6_sum_cos_harmonics_eq_zero (r := 5) (by omega) (by omega) θ_p
  unfold znAvg
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simpa using congrArg ((1 / (6 : ℝ)) * ·) h1
  · simpa using congrArg ((1 / (6 : ℝ)) * ·) h2
  · simpa using congrArg ((1 / (6 : ℝ)) * ·) h3
  · simpa using congrArg ((1 / (6 : ℝ)) * ·) h4
  · simpa using congrArg ((1 / (6 : ℝ)) * ·) h5

/-- **Exact Bare `SU(2)` Plaquette Vanishing under Local `ℤ_6` Averaging**:
`∑ k : Fin 6, Tr((-1)^k • U₂) = 0` and its real part vanishes identically. -/
theorem z6_bare_su2_plaq_sum_eq_zero (U2_p : Matrix (Fin 2) (Fin 2) ℂ) :
    ∑ k : Fin 6, (((-1 : ℂ) ^ k.val) • U2_p).trace = 0 ∧
      znAvg 6 (fun k => ((((-1 : ℂ) ^ k.val) • U2_p).trace).re) = 0 := by
  have hsum : ∑ k : Fin 6, (((-1 : ℂ) ^ k.val) • U2_p).trace = 0 := by
    have htr : ∀ k : Fin 6, (((-1 : ℂ) ^ k.val) • U2_p).trace = ((-1 : ℂ) ^ k.val) * U2_p.trace :=
      fun k => by rw [Matrix.trace_smul, smul_eq_mul]
    simp_rw [htr, ← Finset.sum_mul]
    rw [sum_pow_root_of_unity_eq_zero (by norm_num) (by norm_num), zero_mul]
  refine ⟨hsum, ?_⟩
  unfold znAvg
  have hre := congrArg Complex.re hsum
  rw [Complex.re_sum, Complex.zero_re] at hre
  rw [hre, mul_zero]

/-- **Exact Bare `SU(3)` Plaquette Vanishing under Local `ℤ_6` Averaging**:
`∑ k : Fin 6, Tr(ζ₃^k • U₃) = 0` and its real part vanishes identically. -/
theorem z6_bare_su3_plaq_sum_eq_zero (U3_p : Matrix (Fin 3) (Fin 3) ℂ) :
    ∑ k : Fin 6, (((zetaN 3) ^ k.val) • U3_p).trace = 0 ∧
      znAvg 6 (fun k => ((((zetaN 3) ^ k.val) • U3_p).trace).re) = 0 := by
  have hsum : ∑ k : Fin 6, (((zetaN 3) ^ k.val) • U3_p).trace = 0 := by
    have htr : ∀ k : Fin 6, (((zetaN 3) ^ k.val) • U3_p).trace =
        ((zetaN 3) ^ k.val) * U3_p.trace :=
      fun k => by rw [Matrix.trace_smul, smul_eq_mul]
    simp_rw [htr, ← Finset.sum_mul]
    have h6 : (zetaN 3) ^ 6 = 1 := by
      rw [show (6 : ℕ) = 3 * 2 by norm_num, pow_mul, zetaN_pow_N (by omega), one_pow]
    rw [sum_pow_root_of_unity_eq_zero h6 (zetaN_ne_one_of_ge_two (by omega)), zero_mul]
  refine ⟨hsum, ?_⟩
  unfold znAvg
  have hre := congrArg Complex.re hsum
  rw [Complex.re_sum, Complex.zero_re] at hre
  rw [hre, mul_zero]

/-- **Exact `ℤ_6` Invariance of `cos(6 θ_p)`**:
`cos(6 * (θ_p + 2π k / 6)) = cos(6 θ_p)` for every `k : Fin 6`, surviving `znAvg 6` unchanged. -/
theorem z6_cos_six_theta_invariant (θ_p : ℝ) :
    (∀ k : Fin 6, Real.cos (6 * (θ_p + 2 * Real.pi * (k.val : ℝ) / 6)) = Real.cos (6 * θ_p)) ∧
      znAvg 6 (fun k => Real.cos (6 * (θ_p + 2 * Real.pi * (k.val : ℝ) / 6))) =
        Real.cos (6 * θ_p) := by
  refine ⟨fun k => by simpa using cos_N_theta_zN_invariant (N := 6) (by omega) θ_p k,
          by simpa using znAvg_cos_N_theta_invariant (N := 6) (by omega) θ_p⟩

/-- **Exact `ℤ_6` Invariance of the Electroweak Product Plaquette `W_{2,p} = e^{3 i θ_p} • U_{2,p}`**
for every `k : Fin 6`. -/
theorem z6_W2_plaq_invariant (θ_p : ℝ) (U2_p : Matrix (Fin 2) (Fin 2) ℂ) (k : Fin 6) :
    prodLink 3
        (Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / 6 : ℝ) : ℂ) * Complex.I))
        (((-1 : ℂ) ^ k.val) • U2_p) =
      prodLink 3 (Complex.exp ((θ_p : ℂ) * Complex.I)) U2_p := by
  have hsplit :
      Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / 6 : ℝ) : ℂ) * Complex.I) =
        (zetaN 6) ^ k.val * Complex.exp ((θ_p : ℂ) * Complex.I) := by
    rw [zetaN_pow, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  rw [hsplit]
  have h := (sm_triple_link_xi6_invariant (Complex.exp ((θ_p : ℂ) * Complex.I)) U2_p 1 k.val).2.1
  simpa [centerMat, Matrix.smul_mul] using h

/-- **Exact `ℤ_6` Invariance of the Color-Hypercharge Product Plaquette `W_{3,p} = e^{-2 i θ_p} • U_{3,p}`**
for every `k : Fin 6`. -/
theorem z6_W3_plaq_invariant (θ_p : ℝ) (U3_p : Matrix (Fin 3) (Fin 3) ℂ) (k : Fin 6) :
    prodLink (-2)
        (Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / 6 : ℝ) : ℂ) * Complex.I))
        (((zetaN 3) ^ k.val) • U3_p) =
      prodLink (-2) (Complex.exp ((θ_p : ℂ) * Complex.I)) U3_p := by
  have hsplit :
      Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / 6 : ℝ) : ℂ) * Complex.I) =
        (zetaN 6) ^ k.val * Complex.exp ((θ_p : ℂ) * Complex.I) := by
    rw [zetaN_pow, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  rw [hsplit]
  have h := (sm_triple_link_xi6_invariant (Complex.exp ((θ_p : ℂ) * Complex.I)) 1 U3_p k.val).1
  simpa [centerMat, Matrix.smul_mul] using h

/-- Kronecker tensor product `(A ⊗ B)_{(i₁, i₂), (j₁, j₂)} = A_{i₁, j₁} * B_{i₂, j₂}` for
product representations such as the left-handed quark doublet `(2, 3)_{+1}`. -/
def kronProd {m₁ n₁ m₂ n₂ : Type*} (A : Matrix m₁ n₁ ℂ) (B : Matrix m₂ n₂ ℂ) :
    Matrix (m₁ × m₂) (n₁ × n₂) ℂ :=
  fun i j => A i.1 j.1 * B i.2 j.2

/-- **Exact `ℤ_6` Invariance of the Left-Handed Quark Doublet `q_L` Tensor-Product Plaquette**
`e^{i θ_p} • (U_{2,p} ⊗ U_{3,p})` for every `k : Fin 6`. -/
theorem z6_qL_kronecker_plaq_invariant (θ_p : ℝ)
    (U2_p : Matrix (Fin 2) (Fin 2) ℂ) (U3_p : Matrix (Fin 3) (Fin 3) ℂ) (k : Fin 6) :
    Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / 6 : ℝ) : ℂ) * Complex.I) •
        kronProd (((-1 : ℂ) ^ k.val) • U2_p) (((zetaN 3) ^ k.val) • U3_p) =
      Complex.exp ((θ_p : ℂ) * Complex.I) • kronProd U2_p U3_p := by
  have hsplit :
      Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / 6 : ℝ) : ℂ) * Complex.I) =
        Complex.exp ((θ_p : ℂ) * Complex.I) * (zetaN 6) ^ k.val := by
    rw [zetaN_pow, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  have hphase : (zetaN 6) ^ k.val * (-1 : ℂ) ^ k.val * (zetaN 3) ^ k.val = 1 := by
    have h1 := (standard_model_all_reps_xi6_invariant k.val).1
    unfold smCenterPhase rep_qL at h1
    simp only [zpow_one] at h1
    rw [mul_pow, mul_pow] at h1
    exact h1
  ext ⟨i2, i3⟩ ⟨j2, j3⟩
  simp only [Matrix.smul_apply, kronProd, smul_eq_mul, hsplit]
  calc
    Complex.exp ((θ_p : ℂ) * Complex.I) * (zetaN 6) ^ k.val *
        ((-1 : ℂ) ^ k.val * U2_p i2 j2 * ((zetaN 3) ^ k.val * U3_p i3 j3))
        = ((zetaN 6) ^ k.val * (-1 : ℂ) ^ k.val * (zetaN 3) ^ k.val) *
            (Complex.exp ((θ_p : ℂ) * Complex.I) * (U2_p i2 j2 * U3_p i3 j3)) := by ring
    _ = Complex.exp ((θ_p : ℂ) * Complex.I) * (U2_p i2 j2 * U3_p i3 j3) := by rw [hphase, one_mul]

/-- Both `W_{2,p}` and `W_{3,p}` real traces survive `ℤ_6` averaging identically unchanged. -/
theorem z6_avg_W2_W3_survive (θ_p : ℝ)
    (U2_p : Matrix (Fin 2) (Fin 2) ℂ) (U3_p : Matrix (Fin 3) (Fin 3) ℂ) :
    znAvg 6 (fun k =>
        ((prodLink 3
            (Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / 6 : ℝ) : ℂ) * Complex.I))
            (((-1 : ℂ) ^ k.val) • U2_p)).trace).re) =
        ((prodLink 3 (Complex.exp ((θ_p : ℂ) * Complex.I)) U2_p).trace).re ∧
      znAvg 6 (fun k =>
        ((prodLink (-2)
            (Complex.exp (((θ_p + 2 * Real.pi * (k.val : ℝ) / 6 : ℝ) : ℂ) * Complex.I))
            (((zetaN 3) ^ k.val) • U3_p)).trace).re) =
        ((prodLink (-2) (Complex.exp ((θ_p : ℂ) * Complex.I)) U3_p).trace).re := by
  simp_rw [z6_W2_plaq_invariant, z6_W3_plaq_invariant]
  exact ⟨znAvg_const (by omega) _, znAvg_const (by omega) _⟩

end LocalZ6Selection

/-! ### 2D. Exact Lepton Quotient-Breaking by a Unit-Charge `q₁ = 1` Abelian Singlet (`B57`/`B60`) -/

section LeptonQuotientBreaking

/-- **Exact Complex Loop Quotient-Breaking (`N ≥ 2`)**:
for any `N ≥ 2`, any nonzero complex Wilson loop `W ≠ 0`, and any charge `q : ℤ` not divisible by
`N` (in particular `q = 1`), the local `ℤ_N` transformation acts nontrivially:
`(ζ_N) ^ q * W ≠ W`. -/
theorem lepton_breaks_zN_complex_loop {N : ℕ} (hN : 2 ≤ N) {q : ℤ}
    (hndvd : ¬ ((N : ℤ) ∣ q)) {W : ℂ} (hW : W ≠ 0) :
    (zetaN N) ^ q * W ≠ W := by
  intro heq
  have h1 : (zetaN N) ^ q = 1 := mul_right_cancel₀ hW (by rw [one_mul]; exact heq)
  exact hndvd ((zetaN_zpow_eq_one_iff (by omega) q).mp h1)

/-- Specialization to unit-charge `q₁ = 1` Abelian singlet under `ξ_N` (`N ≥ 2`):
`ζ_N * W ≠ W` for every nonzero Wilson loop `W ≠ 0`. -/
theorem lepton_q1_breaks_zN_complex_loop {N : ℕ} (hN : 2 ≤ N) {W : ℂ} (hW : W ≠ 0) :
    zetaN N * W ≠ W := by
  have hndvd : ¬ ((N : ℤ) ∣ (1 : ℤ)) := by
    intro hdvd
    have hle : N ≤ 1 := Nat.le_of_dvd one_pos (Int.natCast_dvd_natCast.mp hdvd)
    omega
  simpa using lepton_breaks_zN_complex_loop hN hndvd hW

/-- **Exact Complex Plaquette Breaking under Every Nontrivial `ξ_6 ^ k` (`1 ≤ k ≤ 5`)**:
for EVERY real plaquette angle `θ_p : ℝ` and EVERY `1 ≤ k ≤ 5`, the `q₁ = 1` Abelian plaquette
phase changes strictly under `ξ_6 ^ k`. -/
theorem lepton_q1_breaks_z6_complex_plaq (θ_p : ℝ) {k : ℕ} (hk1 : 1 ≤ k) (hk5 : k ≤ 5) :
    Complex.exp (((θ_p + 2 * Real.pi * (k : ℝ) / 6 : ℝ) : ℂ) * Complex.I) ≠
      Complex.exp ((θ_p : ℂ) * Complex.I) := by
  have hsplit :
      Complex.exp (((θ_p + 2 * Real.pi * (k : ℝ) / 6 : ℝ) : ℂ) * Complex.I) =
        (zetaN 6) ^ k * Complex.exp ((θ_p : ℂ) * Complex.I) := by
    rw [zetaN_pow, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  rw [hsplit]
  intro heq
  have h1 : (zetaN 6) ^ k = 1 :=
    mul_right_cancel₀ (Complex.exp_ne_zero _) (by rw [one_mul]; exact heq)
  exact zetaN_pow_ne_one hk1 (by omega) h1

/-- **Exact Real Cosine Plaquette Breaking under `ℤ_N` (`N ≥ 2`, `cos θ_p ≠ 0`)**:
whenever `cos θ_p ≠ 0`, there exists `k : Fin N` such that `cos(θ_p + 2π k / N) ≠ cos θ_p`. -/
theorem lepton_q1_breaks_zN_cos_of_cos_ne_zero {N : ℕ} (hN : 2 ≤ N) {θ_p : ℝ}
    (hcos : Real.cos θ_p ≠ 0) :
    ∃ k : Fin N, Real.cos (θ_p + 2 * Real.pi * (k.val : ℝ) / (N : ℝ)) ≠ Real.cos θ_p := by
  by_contra hall
  push Not at hall
  have havg := znAvg_bare_u1_plaq_eq_zero hN θ_p
  simp_rw [hall] at havg
  rw [znAvg_const (by omega)] at havg
  exact hcos havg

/-- **Universal Real Cosine Plaquette Breaking under `ℤ_N` (`N ≥ 3`, ALL `θ_p : ℝ`)**:
for every `N ≥ 3` and EVERY plaquette angle `θ_p : ℝ` (with zero exceptions!), there exists
`k : Fin N` such that `cos(θ_p + 2π k / N) ≠ cos θ_p`. -/
theorem lepton_q1_breaks_zN_cos_universal {N : ℕ} (hN : 3 ≤ N) (θ_p : ℝ) :
    ∃ k : Fin N, Real.cos (θ_p + 2 * Real.pi * (k.val : ℝ) / (N : ℝ)) ≠ Real.cos θ_p := by
  by_cases hcos : Real.cos θ_p ≠ 0
  · exact lepton_q1_breaks_zN_cos_of_cos_ne_zero (by omega) hcos
  · push Not at hcos
    refine ⟨⟨1, by omega⟩, ?_⟩
    have harg : θ_p + 2 * Real.pi * ((1 : ℕ) : ℝ) / (N : ℝ) = θ_p + 2 * Real.pi / (N : ℝ) := by
      push_cast; ring
    rw [harg, Real.cos_add, hcos, zero_mul, zero_sub]
    have hsin_sq : Real.sin θ_p ^ 2 = 1 := by
      have h := Real.sin_sq_add_cos_sq θ_p
      rw [hcos] at h
      linarith
    have hsin_ne : Real.sin θ_p ≠ 0 := by
      intro h0; rw [h0] at hsin_sq; norm_num at hsin_sq
    have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast (by omega : 0 < N)
    have hNge3 : (3 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
    have h2pi_pos : 0 < 2 * Real.pi / (N : ℝ) := by positivity
    have h2pi_lt : 2 * Real.pi / (N : ℝ) < Real.pi := by
      rw [div_lt_iff₀ hNpos]
      nlinarith [Real.pi_pos]
    have hsin2_pos : 0 < Real.sin (2 * Real.pi / (N : ℝ)) :=
      Real.sin_pos_of_pos_of_lt_pi h2pi_pos h2pi_lt
    exact neg_ne_zero.mpr (mul_ne_zero hsin_ne hsin2_pos.ne')

/-- **Universal Real Cosine Plaquette Breaking under `ℤ_6`**:
for EVERY plaquette angle `θ_p : ℝ`, a unit-charge `q₁ = 1` Abelian singlet breaks local `ℤ_6`
invariance on the cosine Wilson plaquette. -/
theorem lepton_q1_breaks_z6_cos_universal (θ_p : ℝ) :
    ∃ k : Fin 6, Real.cos (θ_p + 2 * Real.pi * (k.val : ℝ) / 6) ≠ Real.cos θ_p := by
  simpa using lepton_q1_breaks_zN_cos_universal (N := 6) (by omega) θ_p

/-- Exact stabilizer triviality for any charge `q₁` coprime to `N`:
if `Nat.Coprime q₁ N` and `k < N`, then `(ζ_N) ^ (k * q₁) = 1 ↔ k = 0`. -/
theorem coprime_charge_trivial_stabilizer {N q₁ k : ℕ} (hcop : Nat.Coprime q₁ N) (hk : k < N) :
    (zetaN N) ^ (k * q₁) = 1 ↔ k = 0 := by
  have hN : 1 ≤ N := by omega
  rw [← zpow_natCast, zetaN_zpow_eq_one_iff hN]
  constructor
  · intro hdvd
    have hnat : N ∣ k * q₁ := Int.natCast_dvd_natCast.mp hdvd
    have hdvd_k : N ∣ k := hcop.symm.dvd_of_dvd_mul_right hnat
    exact Nat.eq_zero_of_dvd_of_lt hdvd_k hk
  · rintro rfl
    simp

end LeptonQuotientBreaking

end Pillar2QuotientSelectionRules

/-! ## Pillar 3: Omelyan `2MN`/`4MN` Symplectic Integrators (`arXiv:hep-lat/0505020`) & Hasenbusch Condition-Number Reduction (`arXiv:hep-lat/0107019`, `B57`/`B61`) -/

section Pillar3OmelyanAndHasenbusch

/-! ### 3A. Exact Omelyan `2MN` Error Functions, Stationarity Cubic, Strong Convexity, & Certified Improvement Bounds -/

section Omelyan2MNError

/-- Leading `[T, [V, T]]` error coefficient `α(λ) = (1 - 6λ + 6λ²) / 12` of the Omelyan `2MN`
integrator (`Takaishi & de Forcrand, arXiv:hep-lat/0505020`, eq. (25)). -/
noncomputable def omelyanAlpha (lam : ℝ) : ℝ :=
  (1 - 6 * lam + 6 * lam ^ 2) / 12

/-- Leading `[V, [V, T]]` error coefficient `β(λ) = (1 - 6λ) / 24` of the Omelyan `2MN`
integrator (`Takaishi & de Forcrand, arXiv:hep-lat/0505020`, eq. (26)). -/
noncomputable def omelyanBeta (lam : ℝ) : ℝ :=
  (1 - 6 * lam) / 24

/-- Squared `O(Δt³)` minimum-norm error functional `Err₃(λ)² = α(λ)² + β(λ)²`. -/
noncomputable def omelyanErr3Sq (lam : ℝ) : ℝ :=
  (omelyanAlpha lam) ^ 2 + (omelyanBeta lam) ^ 2

/-- Euclidean norm of the `O(Δt³)` leading error coefficients `Err₃(λ) = √(α(λ)² + β(λ)²)`. -/
noncomputable def omelyanErr3 (lam : ℝ) : ℝ :=
  Real.sqrt (omelyanErr3Sq lam)

/-- Exact stationarity cubic `P(λ) = 48 λ³ - 72 λ² + 38 λ - 5` governing `d/dλ Err₃(λ)² = P(λ)/48`. -/
def omelyan2MNCubic (lam : ℝ) : ℝ :=
  48 * lam ^ 3 - 72 * lam ^ 2 + 38 * lam - 5

/-- Canonical Takaishi–de Forcrand optimal `2MN` parameter `λ_c = 0.1931833275037836`. -/
noncomputable def omelyanLamOpt : ℝ :=
  (1931833275037836 : ℝ) / 10000000000000000

/-- Tight certified lower bracket `0.1931833275037835` bracketing the unique real root of
`48 λ³ - 72 λ² + 38 λ - 5 = 0` to `10⁻¹⁶`. -/
noncomputable def omelyanLamLo : ℝ :=
  (1931833275037835 : ℝ) / 10000000000000000

/-- Non-negativity of `Err₃(λ)²` for all `λ : ℝ`. -/
theorem omelyanErr3Sq_nonneg (lam : ℝ) : 0 ≤ omelyanErr3Sq lam :=
  add_nonneg (sq_nonneg _) (sq_nonneg _)

/-- Exact strict positivity of `Err₃(λ)²` for ALL `λ : ℝ`: no 2nd-order 5-stage `2MN` integrator
can cancel both `α(λ)` and `β(λ)` simultaneously. -/
theorem omelyanErr3Sq_pos (lam : ℝ) : 0 < omelyanErr3Sq lam := by
  have hnn := omelyanErr3Sq_nonneg lam
  rcases lt_or_eq_of_le hnn with hpos | hzero
  · exact hpos
  · exfalso
    unfold omelyanErr3Sq omelyanAlpha omelyanBeta at hzero
    have ha : ((1 - 6 * lam + 6 * lam ^ 2) / 12) ^ 2 = 0 := by nlinarith [sq_nonneg ((1 - 6 * lam) / 24)]
    have hb : ((1 - 6 * lam) / 24) ^ 2 = 0 := by nlinarith [sq_nonneg ((1 - 6 * lam + 6 * lam ^ 2) / 12)]
    have hb0 : 1 - 6 * lam = 0 := by
      have h1 := sq_eq_zero_iff.mp hb
      linarith
    have ha0 : 1 - 6 * lam + 6 * lam ^ 2 = 0 := by
      have h1 := sq_eq_zero_iff.mp ha
      linarith
    nlinarith

/-- Strict positivity of `Err₃(λ)` for all `λ : ℝ`. -/
theorem omelyanErr3_pos (lam : ℝ) : 0 < omelyanErr3 lam :=
  Real.sqrt_pos.mpr (omelyanErr3Sq_pos lam)

/-- Exact Leapfrog (`λ = 1/2`) error coefficients and norm:
`α(1/2) = -1/24`, `β(1/2) = -1/12`, `Err₃(1/2)² = 5/576`. -/
theorem omelyanErr3Sq_leapfrog :
    omelyanAlpha (1 / 2) = -(1 / 24 : ℝ) ∧
      omelyanBeta (1 / 2) = -(1 / 12 : ℝ) ∧
      omelyanErr3Sq (1 / 2) = 5 / 576 := by
  unfold omelyanErr3Sq omelyanAlpha omelyanBeta
  norm_num

/-- Exact endpoint symmetry: `Err₃(0)² = 5/576 = Err₃(1/2)²`. -/
theorem omelyanErr3Sq_zero : omelyanErr3Sq 0 = 5 / 576 := by
  unfold omelyanErr3Sq omelyanAlpha omelyanBeta
  norm_num

/-- Exact closed forms at rational benchmarks `λ = 1/6` (pure-`β` cancellation, `Err₃(1/6)² = 1/5184`)
and `λ = 1/5` (`Err₃(1/5)² = 29/360000`). -/
theorem omelyanErr3Sq_benchmarks :
    omelyanBeta (1 / 6) = 0 ∧
      omelyanErr3Sq (1 / 6) = 1 / 5184 ∧
      omelyanErr3Sq (1 / 5) = 29 / 360000 := by
  unfold omelyanErr3Sq omelyanAlpha omelyanBeta
  norm_num

/-- **Exact Derivative of `Err₃(λ)²`**:
`d/dλ Err₃(λ)² = (48 λ³ - 72 λ² + 38 λ - 5) / 48 = omelyan2MNCubic lam / 48`. -/
theorem omelyanErr3Sq_hasDerivAt (lam : ℝ) :
    HasDerivAt omelyanErr3Sq (omelyan2MNCubic lam / 48) lam := by
  have hpoly : omelyanErr3Sq = fun x : ℝ =>
      ((1 - 6 * x + 6 * x ^ 2) / 12) ^ 2 + ((1 - 6 * x) / 24) ^ 2 := rfl
  rw [hpoly]
  have h1 : HasDerivAt (fun x : ℝ => (1 - 6 * x + 6 * x ^ 2) / 12) (lam - 1 / 2) lam := by
    have hnum : HasDerivAt (fun x : ℝ => 1 - 6 * x + 6 * x ^ 2) (-6 + 12 * lam) lam := by
      have ha : HasDerivAt (fun x : ℝ => (1 : ℝ) - 6 * x) (0 - 6 * 1) lam :=
        (hasDerivAt_const lam (1 : ℝ)).sub ((hasDerivAt_id lam).const_mul 6)
      have hb : HasDerivAt (fun x : ℝ => 6 * x ^ 2) (6 * (2 * lam ^ 1)) lam :=
        ((hasDerivAt_pow 2 lam).const_mul 6)
      convert ha.add hb using 1
      ring
    convert hnum.div_const 12 using 1
    ring
  have h2 : HasDerivAt (fun x : ℝ => (1 - 6 * x) / 24) (-(1 / 4 : ℝ)) lam := by
    have hnum : HasDerivAt (fun x : ℝ => (1 : ℝ) - 6 * x) (0 - 6 * 1) lam :=
      (hasDerivAt_const lam (1 : ℝ)).sub ((hasDerivAt_id lam).const_mul 6)
    convert hnum.div_const 24 using 1
    ring
  have hsq1 := h1.pow 2
  have hsq2 := h2.pow 2
  convert hsq1.add hsq2 using 1
  unfold omelyan2MNCubic
  ring

/-- **Exact Sum-of-Squares Taylor Expansion of `Err₃(λ)²` around ANY `λ₀ : ℝ`**:
`Err₃(λ)² - Err₃(λ₀)² = (P(λ₀) / 48) (λ - λ₀) + (λ - λ₀)² [(1/4)(λ + λ₀ - 1)² + (1/2)(λ₀ - 1/2)² + 1/48]`,
proving global `1/24`-strong convexity purely algebraically! -/
theorem omelyanErr3Sq_taylor_sos (lam lam₀ : ℝ) :
    omelyanErr3Sq lam - omelyanErr3Sq lam₀ =
      (omelyan2MNCubic lam₀ / 48) * (lam - lam₀) +
        (lam - lam₀) ^ 2 *
          ((1 / 4 : ℝ) * (lam + lam₀ - 1) ^ 2 + (1 / 2 : ℝ) * (lam₀ - 1 / 2) ^ 2 + 1 / 48) := by
  unfold omelyanErr3Sq omelyanAlpha omelyanBeta omelyan2MNCubic
  ring

/-- Exact sum-of-squares difference factorization of the stationarity cubic `P(λ)`:
`P(b) - P(a) = (b - a) * (24 (a + b - 1)² + 24 (a - 1/2)² + 24 (b - 1/2)² + 2)`. -/
theorem omelyan2MNCubic_diff_sos (a b : ℝ) :
    omelyan2MNCubic b - omelyan2MNCubic a =
      (b - a) * (24 * (a + b - 1) ^ 2 + 24 * (a - 1 / 2) ^ 2 + 24 * (b - 1 / 2) ^ 2 + 2) := by
  unfold omelyan2MNCubic
  ring

/-- **Global Strict Monotonicity of the Omelyan `2MN` Stationarity Cubic** (slope `≥ 2` everywhere):
`a < b → omelyan2MNCubic a < omelyan2MNCubic b`. -/
theorem omelyan2MNCubic_strictMono : StrictMono omelyan2MNCubic := by
  intro a b hab
  have hdiff := omelyan2MNCubic_diff_sos a b
  have hfac : 0 < 24 * (a + b - 1) ^ 2 + 24 * (a - 1 / 2) ^ 2 + 24 * (b - 1 / 2) ^ 2 + 2 := by
    positivity
  have hpos : 0 < (b - a) *
      (24 * (a + b - 1) ^ 2 + 24 * (a - 1 / 2) ^ 2 + 24 * (b - 1 / 2) ^ 2 + 2) :=
    mul_pos (sub_pos.mpr hab) hfac
  linarith

/-- Exact depressed-cubic reduction (`t = 1/2 - λ`):
`48 λ³ - 72 λ² + 38 λ - 5 = -2 * (24 t³ + t - 1)`, explaining the exact Cardano radical
`√(163)` / `√326` in Takaishi–de Forcrand eq. (24). -/
theorem omelyan2MNCubic_depressed_form (lam : ℝ) :
    omelyan2MNCubic lam = -2 * (24 * (1 / 2 - lam) ^ 3 + (1 / 2 - lam) - 1) := by
  unfold omelyan2MNCubic
  ring

/-- **Global Strong-Convexity Minimality at Any Root of `48 λ³ - 72 λ² + 38 λ - 5 = 0`**:
if `omelyan2MNCubic lam₀ = 0`, then `Err₃(λ₀)² + (1/48) (λ - λ₀)² ≤ Err₃(λ)²` for ALL `λ : ℝ`. -/
theorem omelyanErr3Sq_strong_global_min_of_cubic_zero {lam₀ : ℝ}
    (hroot : omelyan2MNCubic lam₀ = 0) (lam : ℝ) :
    omelyanErr3Sq lam₀ + (1 / 48 : ℝ) * (lam - lam₀) ^ 2 ≤ omelyanErr3Sq lam := by
  have ht := omelyanErr3Sq_taylor_sos lam lam₀
  rw [hroot, zero_div, zero_mul, zero_add] at ht
  have hq : (1 / 48 : ℝ) ≤
      (1 / 4 : ℝ) * (lam + lam₀ - 1) ^ 2 + (1 / 2 : ℝ) * (lam₀ - 1 / 2) ^ 2 + 1 / 48 := by
    have h1 : 0 ≤ (1 / 4 : ℝ) * (lam + lam₀ - 1) ^ 2 := by positivity
    have h2 : 0 ≤ (1 / 2 : ℝ) * (lam₀ - 1 / 2) ^ 2 := by positivity
    linarith
  have hmul := mul_le_mul_of_nonneg_left hq (sq_nonneg (lam - lam₀))
  linarith

/-- Strict global minimality at any root of `omelyan2MNCubic`:
`omelyan2MNCubic lam₀ = 0 → lam ≠ lam₀ → omelyanErr3Sq lam₀ < omelyanErr3Sq lam`. -/
theorem omelyanErr3Sq_strict_global_min_of_cubic_zero {lam₀ : ℝ}
    (hroot : omelyan2MNCubic lam₀ = 0) {lam : ℝ} (hne : lam ≠ lam₀) :
    omelyanErr3Sq lam₀ < omelyanErr3Sq lam := by
  have h := omelyanErr3Sq_strong_global_min_of_cubic_zero hroot lam
  have hsq : 0 < (lam - lam₀) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  linarith

/-- **Exact Stationarity Characterization of the Global Minimizer of `Err₃(λ)²`**:
`λ₀` minimizes `Err₃(λ)²` globally on `ℝ` if and only if `48 λ₀³ - 72 λ₀² + 38 λ₀ - 5 = 0`. -/
theorem omelyanErr3Sq_global_min_iff_cubic_zero (lam₀ : ℝ) :
    (∀ lam : ℝ, omelyanErr3Sq lam₀ ≤ omelyanErr3Sq lam) ↔ omelyan2MNCubic lam₀ = 0 := by
  constructor
  · intro hmin
    by_contra hne
    set c : ℝ := omelyan2MNCubic lam₀ / 48
    have hc : c ≠ 0 := div_ne_zero hne (by norm_num)
    have hc2 : 0 < c ^ 2 := sq_pos_of_ne_zero hc
    set M : ℝ := (2 * lam₀ - 1) ^ 2 + 2
    have hM : 2 ≤ M := by dsimp [M]; linarith [sq_nonneg (2 * lam₀ - 1)]
    have hD_pos : 0 < |c| + M := by linarith [abs_nonneg c]
    set t : ℝ := -c / (2 * (|c| + M))
    have ht_abs : |t| ≤ 1 / 2 := by
      dsimp [t]
      rw [abs_div, abs_neg, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_pos hD_pos]
      rw [div_le_div_iff₀ (by positivity) (by norm_num)]
      linarith
    have ht2 : t ^ 2 ≤ 1 / 4 := by
      have h1 : |t| ^ 2 ≤ (1 / 2 : ℝ) ^ 2 := pow_le_pow_left₀ (abs_nonneg t) ht_abs 2
      rw [sq_abs] at h1
      linarith
    set Q : ℝ := (1 / 4 : ℝ) * ((lam₀ + t) + lam₀ - 1) ^ 2 + (1 / 2 : ℝ) * (lam₀ - 1 / 2) ^ 2 + 1 / 48
    have hQ_lt : Q < |c| + M := by
      have hsq_bound : ((lam₀ + t) + lam₀ - 1) ^ 2 ≤ 2 * t ^ 2 + 2 * (2 * lam₀ - 1) ^ 2 := by
        have h1 : 0 ≤ (t - (2 * lam₀ - 1)) ^ 2 := sq_nonneg _
        nlinarith
      have hhalf_sq : (lam₀ - 1 / 2) ^ 2 = (1 / 4 : ℝ) * (2 * lam₀ - 1) ^ 2 := by ring
      have hQ_le : Q ≤ (1 / 2 : ℝ) * t ^ 2 + (5 / 8 : ℝ) * (2 * lam₀ - 1) ^ 2 + 1 / 48 := by
        dsimp [Q]
        rw [hhalf_sq]
        linarith
      have hpos_c : 0 < |c| := abs_pos.mpr hc
      dsimp [M] at *
      nlinarith [sq_nonneg (2 * lam₀ - 1)]
    have ht_pos : 0 < t ^ 2 := by
      apply sq_pos_of_ne_zero
      dsimp [t]
      exact div_ne_zero (neg_ne_zero.mpr hc) (by positivity)
    have hdiff := omelyanErr3Sq_taylor_sos (lam₀ + t) lam₀
    have hge : 0 ≤ omelyanErr3Sq (lam₀ + t) - omelyanErr3Sq lam₀ := sub_nonneg.mpr (hmin (lam₀ + t))
    have hsimp : (lam₀ + t) - lam₀ = t := by ring
    rw [hsimp] at hdiff
    have hct : c * t = -(c ^ 2 / (2 * (|c| + M))) := by
      dsimp [t]; ring
    have ht2Q : t ^ 2 * Q < c ^ 2 / (4 * (|c| + M)) := by
      have h1 : t ^ 2 * Q < t ^ 2 * (|c| + M) := mul_lt_mul_of_pos_left hQ_lt ht_pos
      have h2 : t ^ 2 * (|c| + M) = c ^ 2 / (4 * (|c| + M)) := by
        dsimp [t]
        field_simp [hD_pos.ne']
        ring
      linarith
    have hlt0 : c * t + t ^ 2 * Q < 0 := by
      have hpos : 0 < c ^ 2 / (4 * (|c| + M)) := div_pos hc2 (by positivity)
      have h2x : c ^ 2 / (2 * (|c| + M)) = 2 * (c ^ 2 / (4 * (|c| + M))) := by
        field_simp [hD_pos.ne']
        ring
      linarith
    have hdiff_eq : omelyanErr3Sq (lam₀ + t) - omelyanErr3Sq lam₀ = c * t + t ^ 2 * Q := hdiff
    linarith
  · intro hroot lam
    have h := omelyanErr3Sq_strong_global_min_of_cubic_zero hroot lam
    have hsq : 0 ≤ (1 / 48 : ℝ) * (lam - lam₀) ^ 2 := by positivity
    linarith

/-- Certified `10⁻¹⁶`-precision sign change of the stationarity cubic on
`[0.1931833275037835, 0.1931833275037836]`. -/
theorem omelyan2MNCubic_sign_change :
    omelyan2MNCubic omelyanLamLo < 0 ∧ 0 < omelyan2MNCubic omelyanLamOpt := by
  unfold omelyan2MNCubic omelyanLamLo omelyanLamOpt
  norm_num

/-- **Existence and Uniqueness of the Exact Omelyan `2MN` Optimal Parameter `λ_*`**:
there exists a UNIQUE real root `λ_*` of `48 λ³ - 72 λ² + 38 λ - 5 = 0`, lying strictly in
`(0.1931833275037835, 0.1931833275037836)`. -/
theorem omelyan2MNCubic_existsUnique_root :
    ∃! lam_star : ℝ, omelyan2MNCubic lam_star = 0 ∧
      omelyanLamLo < lam_star ∧ lam_star < omelyanLamOpt := by
  have hle : omelyanLamLo ≤ omelyanLamOpt := by
    unfold omelyanLamLo omelyanLamOpt; norm_num
  have hcont : ContinuousOn omelyan2MNCubic (Set.Icc omelyanLamLo omelyanLamOpt) := by
    unfold omelyan2MNCubic
    fun_prop
  rcases omelyan2MNCubic_sign_change with ⟨hneg, hpos⟩
  have hmem : (0 : ℝ) ∈ Set.Icc (omelyan2MNCubic omelyanLamLo) (omelyan2MNCubic omelyanLamOpt) :=
    ⟨hneg.le, hpos.le⟩
  rcases intermediate_value_Icc hle hcont hmem with ⟨lam_star, ⟨hlo, hhi⟩, hroot⟩
  have hlo_lt : omelyanLamLo < lam_star :=
    lt_of_le_of_ne hlo (fun heq => by rw [← heq] at hroot; linarith)
  have hhi_lt : lam_star < omelyanLamOpt :=
    lt_of_le_of_ne hhi (fun heq => by rw [heq] at hroot; linarith)
  refine ⟨lam_star, ⟨hroot, hlo_lt, hhi_lt⟩, ?_⟩
  rintro lam' ⟨hroot', _, _⟩
  exact omelyan2MNCubic_strictMono.injective (hroot'.trans hroot.symm)

/-- **Certified Rational Improvement Bound (`> 115×` in `Err₃²`)**:
`Err₃(0.1931833275037836)² < (1 / 115) * Err₃(1/2)²`. -/
theorem omelyanErr3Sq_opt_lt_inv_115 :
    omelyanErr3Sq omelyanLamOpt < (1 / 115 : ℝ) * omelyanErr3Sq (1 / 2) := by
  unfold omelyanErr3Sq omelyanAlpha omelyanBeta omelyanLamOpt
  norm_num

/-- **Sharper Certified Rational Improvement Bound (`> 118×` in `Err₃²`)**:
`Err₃(0.1931833275037836)² < (1 / 118) * Err₃(1/2)²`. -/
theorem omelyanErr3Sq_opt_lt_inv_118 :
    omelyanErr3Sq omelyanLamOpt < (1 / 118 : ℝ) * omelyanErr3Sq (1 / 2) := by
  unfold omelyanErr3Sq omelyanAlpha omelyanBeta omelyanLamOpt
  norm_num

/-- **Certified `> 10.7×` Leading Error-Norm Reduction (`Takaishi & de Forcrand`)**:
`(10.7) * Err₃(0.1931833275037836) < Err₃(1/2)`. -/
theorem omelyanErr3_opt_gt_ten_point_seven :
    (107 / 10 : ℝ) * omelyanErr3 omelyanLamOpt < omelyanErr3 (1 / 2) := by
  have hsq : ((107 / 10 : ℝ) * omelyanErr3 omelyanLamOpt) ^ 2 < (omelyanErr3 (1 / 2)) ^ 2 := by
    rw [mul_pow, omelyanErr3, omelyanErr3,
      Real.sq_sqrt (omelyanErr3Sq_nonneg omelyanLamOpt),
      Real.sq_sqrt (omelyanErr3Sq_nonneg (1 / 2))]
    have h115 := omelyanErr3Sq_opt_lt_inv_115
    have hpos := omelyanErr3Sq_pos omelyanLamOpt
    nlinarith
  have hnn1 : 0 ≤ (107 / 10 : ℝ) * omelyanErr3 omelyanLamOpt := by
    exact mul_nonneg (by norm_num) (Real.sqrt_nonneg _)
  have hnn2 : 0 ≤ omelyanErr3 (1 / 2) := Real.sqrt_nonneg _
  nlinarith

/-- **Sharp Certified `> 10.86×` Leading Error-Norm Reduction**:
`(10.86) * Err₃(0.1931833275037836) < Err₃(1/2)`. -/
theorem omelyanErr3_opt_gt_ten_point_eight_six :
    (1086 / 100 : ℝ) * omelyanErr3 omelyanLamOpt < omelyanErr3 (1 / 2) := by
  have hsq : ((1086 / 100 : ℝ) * omelyanErr3 omelyanLamOpt) ^ 2 < (omelyanErr3 (1 / 2)) ^ 2 := by
    rw [mul_pow, omelyanErr3, omelyanErr3,
      Real.sq_sqrt (omelyanErr3Sq_nonneg omelyanLamOpt),
      Real.sq_sqrt (omelyanErr3Sq_nonneg (1 / 2))]
    have h118 := omelyanErr3Sq_opt_lt_inv_118
    have hpos := omelyanErr3Sq_pos omelyanLamOpt
    nlinarith
  have hnn1 : 0 ≤ (1086 / 100 : ℝ) * omelyanErr3 omelyanLamOpt :=
    mul_nonneg (by norm_num) (Real.sqrt_nonneg _)
  have hnn2 : 0 ≤ omelyanErr3 (1 / 2) := Real.sqrt_nonneg _
  nlinarith

/-- At the exact global minimizer `λ_*` (`omelyan2MNCubic λ_* = 0`), the reduction strictly exceeds
`10.86×`: `(10.86) * Err₃(λ_*) < Err₃(1/2)`. -/
theorem omelyanErr3_global_min_gt_ten_point_eight_six {lam_star : ℝ}
    (hroot : omelyan2MNCubic lam_star = 0) :
    (1086 / 100 : ℝ) * omelyanErr3 lam_star < omelyanErr3 (1 / 2) := by
  have hle : omelyanErr3Sq lam_star ≤ omelyanErr3Sq omelyanLamOpt :=
    (omelyanErr3Sq_global_min_iff_cubic_zero lam_star).mpr hroot omelyanLamOpt
  have hsqrt : omelyanErr3 lam_star ≤ omelyanErr3 omelyanLamOpt :=
    Real.sqrt_le_sqrt hle
  linarith [omelyanErr3_opt_gt_ten_point_eight_six]

end Omelyan2MNError

/-! ### 3B. Universal 4th-Order Palindromic Symplectic Integrators `4MN4FP` (9-Stage) & `4MN5FV` (11-Stage) (`arXiv:hep-lat/0505020`) -/

section Omelyan4MN

section PalindromicSteps

variable {n : Type*}

/-- General 7-stage palindromic composition `A ∘ B ∘ C ∘ D ∘ C ∘ B ∘ A` is time-reversible. -/
theorem isTimeReversible_seven_stage
    {A B C D : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ))}
    (hA : IsTimeReversible A) (hB : IsTimeReversible B)
    (hC : IsTimeReversible C) (hD : IsTimeReversible D) :
    IsTimeReversible (A ∘ B ∘ C ∘ D ∘ C ∘ B ∘ A) := by
  have hmid : IsTimeReversible (B ∘ C ∘ D ∘ C ∘ B) :=
    isTimeReversible_five_stage hB hC hD
  simpa [Function.comp_assoc] using isTimeReversible_sandwich hA hmid

/-- General 9-stage palindromic composition `A ∘ B ∘ C ∘ D ∘ E ∘ D ∘ C ∘ B ∘ A` is time-reversible. -/
theorem isTimeReversible_nine_stage
    {A B C D E : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ))}
    (hA : IsTimeReversible A) (hB : IsTimeReversible B)
    (hC : IsTimeReversible C) (hD : IsTimeReversible D) (hE : IsTimeReversible E) :
    IsTimeReversible (A ∘ B ∘ C ∘ D ∘ E ∘ D ∘ C ∘ B ∘ A) := by
  have hmid : IsTimeReversible (B ∘ C ∘ D ∘ E ∘ D ∘ C ∘ B) :=
    isTimeReversible_seven_stage hB hC hD hE
  simpa [Function.comp_assoc] using isTimeReversible_sandwich hA hmid

/-- General 11-stage palindromic composition `A ∘ B ∘ C ∘ D ∘ E ∘ G ∘ E ∘ D ∘ C ∘ B ∘ A` is
time-reversible. -/
theorem isTimeReversible_eleven_stage
    {A B C D E G : ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ))}
    (hA : IsTimeReversible A) (hB : IsTimeReversible B)
    (hC : IsTimeReversible C) (hD : IsTimeReversible D)
    (hE : IsTimeReversible E) (hG : IsTimeReversible G) :
    IsTimeReversible (A ∘ B ∘ C ∘ D ∘ E ∘ G ∘ E ∘ D ∘ C ∘ B ∘ A) := by
  have hmid : IsTimeReversible (B ∘ C ∘ D ∘ E ∘ G ∘ E ∘ D ∘ C ∘ B) :=
    isTimeReversible_nine_stage hB hC hD hE hG
  simpa [Function.comp_assoc] using isTimeReversible_sandwich hA hmid

/-- **Universal 9-Stage 4th-Order Position Minimum-Norm Integrator `4MN4FP`**
(`Takaishi & de Forcrand, arXiv:hep-lat/0505020`, eq. (28)), parameterized over general
`(ρ, θ, λ : ℝ)`. -/
noncomputable def omelyan4MN4FP (F : (n → ℝ) → (n → ℝ)) (ρ θ lam dt : ℝ) :
    ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ)) :=
  driftStep (ρ * dt) ∘
    kickStep F (lam * dt) ∘
    driftStep (θ * dt) ∘
    kickStep F ((1 - 2 * lam) * dt / 2) ∘
    driftStep ((1 - 2 * (θ + ρ)) * dt) ∘
    kickStep F ((1 - 2 * lam) * dt / 2) ∘
    driftStep (θ * dt) ∘
    kickStep F (lam * dt) ∘
    driftStep (ρ * dt)

/-- **Universal 11-Stage 4th-Order Velocity Minimum-Norm Integrator `4MN5FV`**
(`Takaishi & de Forcrand, arXiv:hep-lat/0505020`, eq. (27)), parameterized over general
`(θ, ρ, λ, μ : ℝ)`. -/
noncomputable def omelyan4MN5FV (F : (n → ℝ) → (n → ℝ)) (θ ρ lam μ dt : ℝ) :
    ((n → ℝ) × (n → ℝ)) → ((n → ℝ) × (n → ℝ)) :=
  kickStep F (θ * dt) ∘
    driftStep (ρ * dt) ∘
    kickStep F (lam * dt) ∘
    driftStep (μ * dt) ∘
    kickStep F ((1 - 2 * (lam + θ)) * dt / 2) ∘
    driftStep ((1 - 2 * (μ + ρ)) * dt) ∘
    kickStep F ((1 - 2 * (lam + θ)) * dt / 2) ∘
    driftStep (μ * dt) ∘
    kickStep F (lam * dt) ∘
    driftStep (ρ * dt) ∘
    kickStep F (θ * dt)

/-- Exact drift and kick weight normalization for `4MN4FP` (`∑ c_i = 1`, `∑ d_i = 1`) for EVERY
`(ρ, θ, λ : ℝ)`. -/
theorem omelyan4MN4FP_weights (ρ θ lam : ℝ) :
    ρ + θ + (1 - 2 * (θ + ρ)) + θ + ρ = 1 ∧
      lam + (1 - 2 * lam) / 2 + (1 - 2 * lam) / 2 + lam = 1 := by
  constructor <;> ring

/-- Exact `dt`-scaled step-weight conservation for `4MN4FP`. -/
theorem omelyan4MN4FP_step_weights (ρ θ lam dt : ℝ) :
    ρ * dt + θ * dt + (1 - 2 * (θ + ρ)) * dt + θ * dt + ρ * dt = dt ∧
      lam * dt + (1 - 2 * lam) * dt / 2 + (1 - 2 * lam) * dt / 2 + lam * dt = dt := by
  constructor <;> ring

/-- Exact drift and kick weight normalization for `4MN5FV` (`∑ c_i = 1`, `∑ d_i = 1`) for EVERY
`(θ, ρ, λ, μ : ℝ)`. -/
theorem omelyan4MN5FV_weights (θ ρ lam μ : ℝ) :
    ρ + μ + (1 - 2 * (μ + ρ)) + μ + ρ = 1 ∧
      θ + lam + (1 - 2 * (lam + θ)) / 2 + (1 - 2 * (lam + θ)) / 2 + lam + θ = 1 := by
  constructor <;> ring

/-- Exact `dt`-scaled step-weight conservation for `4MN5FV`. -/
theorem omelyan4MN5FV_step_weights (θ ρ lam μ dt : ℝ) :
    ρ * dt + μ * dt + (1 - 2 * (μ + ρ)) * dt + μ * dt + ρ * dt = dt ∧
      θ * dt + lam * dt + (1 - 2 * (lam + θ)) * dt / 2 +
        (1 - 2 * (lam + θ)) * dt / 2 + lam * dt + θ * dt = dt := by
  constructor <;> ring

/-- **Exact Time-Reversibility of `4MN4FP`** for arbitrary `(ρ, θ, λ, dt : ℝ)`. -/
theorem omelyan4MN4FP_isTimeReversible (F : (n → ℝ) → (n → ℝ)) (ρ θ lam dt : ℝ) :
    IsTimeReversible (omelyan4MN4FP F ρ θ lam dt) :=
  isTimeReversible_nine_stage
    (driftStep_isTimeReversible _)
    (kickStep_isTimeReversible F _)
    (driftStep_isTimeReversible _)
    (kickStep_isTimeReversible F _)
    (driftStep_isTimeReversible _)

/-- Exact `m`-step trajectory time-reversibility and bijectivity for `4MN4FP`. -/
theorem omelyan4MN4FP_iterate_reversible_bijective (F : (n → ℝ) → (n → ℝ))
    (ρ θ lam dt : ℝ) (m : ℕ) :
    IsTimeReversible ((omelyan4MN4FP F ρ θ lam dt)^[m]) ∧
      Function.Bijective ((omelyan4MN4FP F ρ θ lam dt)^[m]) := by
  have h := isTimeReversible_iterate (omelyan4MN4FP_isTimeReversible F ρ θ lam dt) m
  exact ⟨h, isTimeReversible_bijective h⟩

/-- **Exact Time-Reversibility of `4MN5FV`** for arbitrary `(θ, ρ, λ, μ, dt : ℝ)`. -/
theorem omelyan4MN5FV_isTimeReversible (F : (n → ℝ) → (n → ℝ)) (θ ρ lam μ dt : ℝ) :
    IsTimeReversible (omelyan4MN5FV F θ ρ lam μ dt) :=
  isTimeReversible_eleven_stage
    (kickStep_isTimeReversible F _)
    (driftStep_isTimeReversible _)
    (kickStep_isTimeReversible F _)
    (driftStep_isTimeReversible _)
    (kickStep_isTimeReversible F _)
    (driftStep_isTimeReversible _)

/-- Exact `m`-step trajectory time-reversibility and bijectivity for `4MN5FV`. -/
theorem omelyan4MN5FV_iterate_reversible_bijective (F : (n → ℝ) → (n → ℝ))
    (θ ρ lam μ dt : ℝ) (m : ℕ) :
    IsTimeReversible ((omelyan4MN5FV F θ ρ lam μ dt)^[m]) ∧
      Function.Bijective ((omelyan4MN5FV F θ ρ lam μ dt)^[m]) := by
  have h := isTimeReversible_iterate (omelyan4MN5FV_isTimeReversible F θ ρ lam μ dt) m
  exact ⟨h, isTimeReversible_bijective h⟩

/-- Exact reduction sanity check: `4MN4FP` at `(ρ, θ, λ) = (0, 0, 1/2)` collapses identically to
Velocity-Verlet / Leapfrog! -/
theorem omelyan4MN4FP_collapse_leapfrog (F : (n → ℝ) → (n → ℝ)) (dt : ℝ) :
    omelyan4MN4FP F 0 0 (1 / 2) dt = leapfrogStep F dt := by
  unfold omelyan4MN4FP leapfrogStep
  have h0 : (0 : ℝ) * dt = 0 := zero_mul dt
  have hmid_k : (1 - 2 * (1 / 2 : ℝ)) * dt / 2 = 0 := by ring
  have hmid_d : (1 - 2 * ((0 : ℝ) + 0)) * dt = dt := by ring
  have hhalf : (1 / 2 : ℝ) * dt = dt / 2 := by ring
  rw [h0, hmid_k, hmid_d, hhalf, driftStep_zero, kickStep_zero]
  rfl

/-- Exact reduction sanity check: `4MN5FV` at `(θ, ρ, λ, μ) = (lam, 1/2, 0, 0)` collapses
identically to Omelyan `2MN`! -/
theorem omelyan4MN5FV_collapse_2MN (F : (n → ℝ) → (n → ℝ)) (lam dt : ℝ) :
    omelyan4MN5FV F lam (1 / 2) 0 0 dt = omelyan2MN F lam dt := by
  unfold omelyan4MN5FV omelyan2MN
  have h0 : (0 : ℝ) * dt = 0 := zero_mul dt
  have hrho : (1 / 2 : ℝ) * dt = dt / 2 := by ring
  have hmid_d : (1 - 2 * ((0 : ℝ) + 1 / 2)) * dt = 0 := by ring
  have hmid_k : (1 - 2 * ((0 : ℝ) + lam)) * dt / 2 = ((1 - 2 * lam) * dt) / 2 := by ring
  rw [h0, hrho, hmid_d, hmid_k, driftStep_zero, kickStep_zero]
  funext z
  have hkick := congrFun (kickStep_add F (((1 - 2 * lam) * dt) / 2) (((1 - 2 * lam) * dt) / 2))
    (driftStep (dt / 2) (kickStep F (lam * dt) z))
  simp only [Function.comp_apply, id_eq] at hkick ⊢
  rw [show ((1 - 2 * lam) * dt) / 2 + ((1 - 2 * lam) * dt) / 2 = (1 - 2 * lam) * dt by ring] at hkick
  rw [hkick]

end PalindromicSteps

section Linearized4MN

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Linearized Jacobian matrix of one 9-stage `4MN4FP` step with stage Hessians `H₁, H₂, H₃, H₄`. -/
noncomputable def omelyan4MN4FPJac (H₁ H₂ H₃ H₄ : Matrix n n ℝ) (ρ θ lam dt : ℝ) :
    Matrix (n ⊕ n) (n ⊕ n) ℝ :=
  driftJac (ρ * dt) *
    kickJac H₄ (lam * dt) *
    driftJac (θ * dt) *
    kickJac H₃ ((1 - 2 * lam) * dt / 2) *
    driftJac ((1 - 2 * (θ + ρ)) * dt) *
    kickJac H₂ ((1 - 2 * lam) * dt / 2) *
    driftJac (θ * dt) *
    kickJac H₁ (lam * dt) *
    driftJac (ρ * dt)

/-- Linearized Jacobian matrix of one 11-stage `4MN5FV` step with stage Hessians
`H₁, H₂, H₃, H₄, H₅, H₆`. -/
noncomputable def omelyan4MN5FVJac (H₁ H₂ H₃ H₄ H₅ H₆ : Matrix n n ℝ) (θ ρ lam μ dt : ℝ) :
    Matrix (n ⊕ n) (n ⊕ n) ℝ :=
  kickJac H₆ (θ * dt) *
    driftJac (ρ * dt) *
    kickJac H₅ (lam * dt) *
    driftJac (μ * dt) *
    kickJac H₄ ((1 - 2 * (lam + θ)) * dt / 2) *
    driftJac ((1 - 2 * (μ + ρ)) * dt) *
    kickJac H₃ ((1 - 2 * (lam + θ)) * dt / 2) *
    driftJac (μ * dt) *
    kickJac H₂ (lam * dt) *
    driftJac (ρ * dt) *
    kickJac H₁ (θ * dt)

/-- **Exact Symplecticity in `Sp(2n, ℝ)` & Liouville Volume Preservation (`det J = 1`) of `4MN4FP`**
for arbitrary `(ρ, θ, λ, dt : ℝ)` and symmetric Hessians `H₁, H₂, H₃, H₄`. -/
theorem omelyan4MN4FPJac_symplectic_and_det {H₁ H₂ H₃ H₄ : Matrix n n ℝ}
    (h₁ : H₁ᵀ = H₁) (h₂ : H₂ᵀ = H₂) (h₃ : H₃ᵀ = H₃) (h₄ : H₄ᵀ = H₄)
    (ρ θ lam dt : ℝ) :
    IsSymplectic (omelyan4MN4FPJac H₁ H₂ H₃ H₄ ρ θ lam dt) ∧
      (omelyan4MN4FPJac H₁ H₂ H₃ H₄ ρ θ lam dt).det = 1 := by
  unfold omelyan4MN4FPJac
  refine ⟨?_, ?_⟩
  · exact isSymplectic_mul
      (isSymplectic_mul
        (isSymplectic_mul
          (isSymplectic_mul
            (isSymplectic_mul
              (isSymplectic_mul
                (isSymplectic_mul
                  (isSymplectic_mul (driftJac_isSymplectic _) (kickJac_isSymplectic h₄ _))
                  (driftJac_isSymplectic _))
                (kickJac_isSymplectic h₃ _))
              (driftJac_isSymplectic _))
            (kickJac_isSymplectic h₂ _))
          (driftJac_isSymplectic _))
        (kickJac_isSymplectic h₁ _))
      (driftJac_isSymplectic _)
  · exact det_one_mul
      (det_one_mul
        (det_one_mul
          (det_one_mul
            (det_one_mul
              (det_one_mul
                (det_one_mul
                  (det_one_mul (driftJac_det _) (kickJac_det _ _))
                  (driftJac_det _))
                (kickJac_det _ _))
              (driftJac_det _))
            (kickJac_det _ _))
          (driftJac_det _))
        (kickJac_det _ _))
      (driftJac_det _)

/-- Exact `m`-step trajectory symplecticity & volume preservation (`det = 1`) for `4MN4FP`. -/
theorem omelyan4MN4FPJac_pow_symplectic_and_det {H₁ H₂ H₃ H₄ : Matrix n n ℝ}
    (h₁ : H₁ᵀ = H₁) (h₂ : H₂ᵀ = H₂) (h₃ : H₃ᵀ = H₃) (h₄ : H₄ᵀ = H₄)
    (ρ θ lam dt : ℝ) (m : ℕ) :
    IsSymplectic ((omelyan4MN4FPJac H₁ H₂ H₃ H₄ ρ θ lam dt) ^ m) ∧
      ((omelyan4MN4FPJac H₁ H₂ H₃ H₄ ρ θ lam dt) ^ m).det = 1 := by
  have h := omelyan4MN4FPJac_symplectic_and_det h₁ h₂ h₃ h₄ ρ θ lam dt
  exact ⟨isSymplectic_pow h.1 m, det_one_pow h.2 m⟩

/-- **Exact Symplecticity in `Sp(2n, ℝ)` & Liouville Volume Preservation (`det J = 1`) of `4MN5FV`**
for arbitrary `(θ, ρ, λ, μ, dt : ℝ)` and symmetric Hessians `H₁, …, H₆`. -/
theorem omelyan4MN5FVJac_symplectic_and_det {H₁ H₂ H₃ H₄ H₅ H₆ : Matrix n n ℝ}
    (h₁ : H₁ᵀ = H₁) (h₂ : H₂ᵀ = H₂) (h₃ : H₃ᵀ = H₃)
    (h₄ : H₄ᵀ = H₄) (h₅ : H₅ᵀ = H₅) (h₆ : H₆ᵀ = H₆)
    (θ ρ lam μ dt : ℝ) :
    IsSymplectic (omelyan4MN5FVJac H₁ H₂ H₃ H₄ H₅ H₆ θ ρ lam μ dt) ∧
      (omelyan4MN5FVJac H₁ H₂ H₃ H₄ H₅ H₆ θ ρ lam μ dt).det = 1 := by
  unfold omelyan4MN5FVJac
  refine ⟨?_, ?_⟩
  · exact isSymplectic_mul
      (isSymplectic_mul
        (isSymplectic_mul
          (isSymplectic_mul
            (isSymplectic_mul
              (isSymplectic_mul
                (isSymplectic_mul
                  (isSymplectic_mul
                    (isSymplectic_mul
                      (isSymplectic_mul (kickJac_isSymplectic h₆ _) (driftJac_isSymplectic _))
                      (kickJac_isSymplectic h₅ _))
                    (driftJac_isSymplectic _))
                  (kickJac_isSymplectic h₄ _))
                (driftJac_isSymplectic _))
              (kickJac_isSymplectic h₃ _))
            (driftJac_isSymplectic _))
          (kickJac_isSymplectic h₂ _))
        (driftJac_isSymplectic _))
      (kickJac_isSymplectic h₁ _)
  · exact det_one_mul
      (det_one_mul
        (det_one_mul
          (det_one_mul
            (det_one_mul
              (det_one_mul
                (det_one_mul
                  (det_one_mul
                    (det_one_mul
                      (det_one_mul (kickJac_det _ _) (driftJac_det _))
                      (kickJac_det _ _))
                    (driftJac_det _))
                  (kickJac_det _ _))
                (driftJac_det _))
              (kickJac_det _ _))
            (driftJac_det _))
          (kickJac_det _ _))
        (driftJac_det _))
      (kickJac_det _ _)

/-- Exact `m`-step trajectory symplecticity & volume preservation (`det = 1`) for `4MN5FV`. -/
theorem omelyan4MN5FVJac_pow_symplectic_and_det {H₁ H₂ H₃ H₄ H₅ H₆ : Matrix n n ℝ}
    (h₁ : H₁ᵀ = H₁) (h₂ : H₂ᵀ = H₂) (h₃ : H₃ᵀ = H₃)
    (h₄ : H₄ᵀ = H₄) (h₅ : H₅ᵀ = H₅) (h₆ : H₆ᵀ = H₆)
    (θ ρ lam μ dt : ℝ) (m : ℕ) :
    IsSymplectic ((omelyan4MN5FVJac H₁ H₂ H₃ H₄ H₅ H₆ θ ρ lam μ dt) ^ m) ∧
      ((omelyan4MN5FVJac H₁ H₂ H₃ H₄ H₅ H₆ θ ρ lam μ dt) ^ m).det = 1 := by
  have h := omelyan4MN5FVJac_symplectic_and_det h₁ h₂ h₃ h₄ h₅ h₆ θ ρ lam μ dt
  exact ⟨isSymplectic_pow h.1 m, det_one_pow h.2 m⟩

/-- Exact Takaishi–de Forcrand canonical `4MN4FP` parameter values (`arXiv:hep-lat/0505020`). -/
noncomputable def tdf4MN4FP_rho : ℝ := 1786178958448091 / 10000000000000000
noncomputable def tdf4MN4FP_theta : ℝ := -(6626458266981843 / 100000000000000000)
noncomputable def tdf4MN4FP_lam : ℝ := 7123418310626056 / 10000000000000000

/-- Exact Takaishi–de Forcrand canonical `4MN5FV` parameter values (`arXiv:hep-lat/0505020`). -/
noncomputable def tdf4MN5FV_theta : ℝ := 8398315262876693 / 100000000000000000
noncomputable def tdf4MN5FV_rho : ℝ := 2539785108410595 / 10000000000000000
noncomputable def tdf4MN5FV_lam : ℝ := 6822365335719091 / 10000000000000000
noncomputable def tdf4MN5FV_mu : ℝ := -(3230286765269967 / 100000000000000000)

/-- Certified `4MN4FP` canonical Takaishi–de Forcrand bundle (exact weights, reversibility,
symplecticity, and `det = 1`). -/
theorem tdf4MN4FP_certified (F : (n → ℝ) → (n → ℝ)) {H₁ H₂ H₃ H₄ : Matrix n n ℝ}
    (h₁ : H₁ᵀ = H₁) (h₂ : H₂ᵀ = H₂) (h₃ : H₃ᵀ = H₃) (h₄ : H₄ᵀ = H₄) (dt : ℝ) :
    IsTimeReversible (omelyan4MN4FP F tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam dt) ∧
      IsSymplectic (omelyan4MN4FPJac H₁ H₂ H₃ H₄ tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam dt) ∧
      (omelyan4MN4FPJac H₁ H₂ H₃ H₄ tdf4MN4FP_rho tdf4MN4FP_theta tdf4MN4FP_lam dt).det = 1 :=
  ⟨omelyan4MN4FP_isTimeReversible F _ _ _ dt,
   omelyan4MN4FPJac_symplectic_and_det h₁ h₂ h₃ h₄ _ _ _ dt⟩

/-- Certified `4MN5FV` canonical Takaishi–de Forcrand bundle (exact weights, reversibility,
symplecticity, and `det = 1`). -/
theorem tdf4MN5FV_certified (F : (n → ℝ) → (n → ℝ)) {H₁ H₂ H₃ H₄ H₅ H₆ : Matrix n n ℝ}
    (h₁ : H₁ᵀ = H₁) (h₂ : H₂ᵀ = H₂) (h₃ : H₃ᵀ = H₃)
    (h₄ : H₄ᵀ = H₄) (h₅ : H₅ᵀ = H₅) (h₆ : H₆ᵀ = H₆) (dt : ℝ) :
    IsTimeReversible
        (omelyan4MN5FV F tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu dt) ∧
      IsSymplectic (omelyan4MN5FVJac H₁ H₂ H₃ H₄ H₅ H₆
        tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu dt) ∧
      (omelyan4MN5FVJac H₁ H₂ H₃ H₄ H₅ H₆
        tdf4MN5FV_theta tdf4MN5FV_rho tdf4MN5FV_lam tdf4MN5FV_mu dt).det = 1 :=
  ⟨omelyan4MN5FV_isTimeReversible F _ _ _ _ dt,
   omelyan4MN5FVJac_symplectic_and_det h₁ h₂ h₃ h₄ h₅ h₆ _ _ _ _ dt⟩

end Linearized4MN

end Omelyan4MN

/-! ### 3C. Exact Hasenbusch Spectral Condition-Number Reduction (`arXiv:hep-lat/0107019`, `B57`/`B61`) -/

section HasenbuschConditionNumber

/-- Bare squared-Dirac spectral condition number `κ_bare(Λ, m₀) = (Λ + m₀²) / m₀²`. -/
noncomputable def kappaBare (Λ m₀ : ℝ) : ℝ :=
  (Λ + m₀ ^ 2) / m₀ ^ 2

/-- Heavy UV Hasenbusch factor condition number `κ_UV(Λ, m₁) = (Λ + m₁²) / m₁²`. -/
noncomputable def kappaUV (Λ m₁ : ℝ) : ℝ :=
  (Λ + m₁ ^ 2) / m₁ ^ 2

/-- Light IR Hasenbusch ratio condition number `κ_IR(Λ, m₀, m₁) = ((Λ + m₀²) m₁²) / ((Λ + m₁²) m₀²)`. -/
noncomputable def kappaIR (Λ m₀ m₁ : ℝ) : ℝ :=
  ((Λ + m₀ ^ 2) * m₁ ^ 2) / ((Λ + m₁ ^ 2) * m₀ ^ 2)

/-- Exact equalization Hasenbusch preconditioner mass `m₁* = √(m₀² + m₀ √(Λ + m₀²))` achieving
exact square-root condition-number equalization `κ_UV(Λ, m₁*) = κ_IR(Λ, m₀, m₁*) = √(κ_bare)`. -/
noncomputable def hasenbuschOptMass (Λ m₀ : ℝ) : ℝ :=
  Real.sqrt (m₀ ^ 2 + m₀ * Real.sqrt (Λ + m₀ ^ 2))

/-- Chiral-limit geometric-mean Hasenbusch mass `m₁_geo = √(m₀ √(Λ + m₀²))`. -/
noncomputable def hasenbuschGeoMass (Λ m₀ : ℝ) : ℝ :=
  Real.sqrt (m₀ * Real.sqrt (Λ + m₀ ^ 2))

/-- Exact `1 + Λ / m₀²` form of `kappaBare`. -/
theorem kappaBare_eq_one_add (Λ : ℝ) {m₀ : ℝ} (hm₀ : m₀ ≠ 0) :
    kappaBare Λ m₀ = 1 + Λ / m₀ ^ 2 := by
  unfold kappaBare
  have hm2 : m₀ ^ 2 ≠ 0 := pow_ne_zero 2 hm₀
  field_simp [hm2]
  ring

/-- Exact `1 + Λ / m₁²` form of `kappaUV`. -/
theorem kappaUV_eq_one_add (Λ : ℝ) {m₁ : ℝ} (hm₁ : m₁ ≠ 0) :
    kappaUV Λ m₁ = 1 + Λ / m₁ ^ 2 := by
  unfold kappaUV
  have hm2 : m₁ ^ 2 ≠ 0 := pow_ne_zero 2 hm₁
  field_simp [hm2]
  ring

/-- `1 < kappaBare Λ m₀` for every `Λ > 0` and `m₀ ≠ 0`. -/
theorem kappaBare_gt_one {Λ m₀ : ℝ} (hΛ : 0 < Λ) (hm₀ : m₀ ≠ 0) :
    1 < kappaBare Λ m₀ := by
  rw [kappaBare_eq_one_add Λ hm₀]
  have hpos : 0 < Λ / m₀ ^ 2 := div_pos hΛ (sq_pos_of_ne_zero hm₀)
  linarith

/-- `1 < kappaUV Λ m₁` for every `Λ > 0` and `m₁ ≠ 0`. -/
theorem kappaUV_gt_one {Λ m₁ : ℝ} (hΛ : 0 < Λ) (hm₁ : m₁ ≠ 0) :
    1 < kappaUV Λ m₁ := by
  rw [kappaUV_eq_one_add Λ hm₁]
  have hpos : 0 < Λ / m₁ ^ 2 := div_pos hΛ (sq_pos_of_ne_zero hm₁)
  linarith

/-- Strict positivity of `kappaIR Λ m₀ m₁` for `Λ > 0, m₀ ≠ 0, m₁ ≠ 0`. -/
theorem kappaIR_pos {Λ m₀ m₁ : ℝ} (hΛ : 0 < Λ) (hm₀ : m₀ ≠ 0) (hm₁ : m₁ ≠ 0) :
    0 < kappaIR Λ m₀ m₁ := by
  unfold kappaIR
  have h1 : 0 < Λ + m₀ ^ 2 := add_pos_of_pos_of_nonneg hΛ (sq_nonneg _)
  have h2 : 0 < Λ + m₁ ^ 2 := add_pos_of_pos_of_nonneg hΛ (sq_nonneg _)
  exact div_pos (mul_pos h1 (sq_pos_of_ne_zero hm₁)) (mul_pos h2 (sq_pos_of_ne_zero hm₀))

/-- At equal mass `m₁ = m₀`, `kappaIR Λ m₀ m₀ = 1`. -/
theorem kappaIR_self {Λ m₀ : ℝ} (hΛ : 0 < Λ) (hm₀ : m₀ ≠ 0) :
    kappaIR Λ m₀ m₀ = 1 := by
  unfold kappaIR
  have hden : (Λ + m₀ ^ 2) * m₀ ^ 2 ≠ 0 :=
    mul_ne_zero (add_pos_of_pos_of_nonneg hΛ (sq_nonneg _)).ne' (pow_ne_zero 2 hm₀)
  exact div_self hden

/-- **Exact Multiplicative Hasenbusch Condition-Number Factorization (`arXiv:hep-lat/0107019`)**:
`κ_UV(Λ, m₁) * κ_IR(Λ, m₀, m₁) = κ_bare(Λ, m₀)` for every `Λ > 0`, `m₀ ≠ 0`, `m₁ ≠ 0`. -/
theorem hasenbusch_kappa_factorization {Λ m₀ m₁ : ℝ} (hΛ : 0 < Λ) (hm₀ : m₀ ≠ 0) (hm₁ : m₁ ≠ 0) :
    kappaUV Λ m₁ * kappaIR Λ m₀ m₁ = kappaBare Λ m₀ := by
  unfold kappaUV kappaIR kappaBare
  have h1 : Λ + m₁ ^ 2 ≠ 0 := (add_pos_of_pos_of_nonneg hΛ (sq_nonneg _)).ne'
  have hm0 : m₀ ^ 2 ≠ 0 := pow_ne_zero 2 hm₀
  have hm1 : m₁ ^ 2 ≠ 0 := pow_ne_zero 2 hm₁
  field_simp [h1, hm0, hm1]

/-- `kappaUV Λ m₁` strictly decreases as `m₁ > 0` increases. -/
theorem hasenbusch_kappaUV_strictAnti {Λ m₁ m₂ : ℝ} (hΛ : 0 < Λ) (hm₁ : 0 < m₁) (hlt : m₁ < m₂) :
    kappaUV Λ m₂ < kappaUV Λ m₁ := by
  have hm₂ : 0 < m₂ := lt_trans hm₁ hlt
  rw [kappaUV_eq_one_add Λ hm₁.ne', kappaUV_eq_one_add Λ hm₂.ne']
  have hsq : m₁ ^ 2 < m₂ ^ 2 := by nlinarith
  have hdiv : Λ / m₂ ^ 2 < Λ / m₁ ^ 2 := div_lt_div_of_pos_left hΛ (sq_pos_of_pos hm₁) hsq
  linarith

/-- `kappaIR Λ m₀ m₁` strictly increases as `m₁ > 0` increases. -/
theorem hasenbusch_kappaIR_strictMono {Λ m₀ m₁ m₂ : ℝ} (hΛ : 0 < Λ) (hm₀ : 0 < m₀)
    (hm₁ : 0 < m₁) (hlt : m₁ < m₂) :
    kappaIR Λ m₀ m₁ < kappaIR Λ m₀ m₂ := by
  have hm₂ : 0 < m₂ := lt_trans hm₁ hlt
  unfold kappaIR
  have hnum_pos : 0 < (Λ + m₀ ^ 2) / m₀ ^ 2 := div_pos (by positivity) (sq_pos_of_pos hm₀)
  have hd1 : 0 < Λ + m₁ ^ 2 := by positivity
  have hd2 : 0 < Λ + m₂ ^ 2 := by positivity
  have hrew1 : ((Λ + m₀ ^ 2) * m₁ ^ 2) / ((Λ + m₁ ^ 2) * m₀ ^ 2) =
      ((Λ + m₀ ^ 2) / m₀ ^ 2) * (m₁ ^ 2 / (Λ + m₁ ^ 2)) := by
    field_simp [hm₀.ne', hd1.ne']
  have hrew2 : ((Λ + m₀ ^ 2) * m₂ ^ 2) / ((Λ + m₂ ^ 2) * m₀ ^ 2) =
      ((Λ + m₀ ^ 2) / m₀ ^ 2) * (m₂ ^ 2 / (Λ + m₂ ^ 2)) := by
    field_simp [hm₀.ne', hd2.ne']
  rw [hrew1, hrew2]
  apply mul_lt_mul_of_pos_left _ hnum_pos
  rw [div_lt_div_iff₀ hd1 hd2]
  have hsq : m₁ ^ 2 < m₂ ^ 2 := by nlinarith
  nlinarith [hsq, hΛ]

/-- For `0 < m₀ < m₁` and `Λ > 0`, `1 < kappaIR Λ m₀ m₁`. -/
theorem hasenbusch_kappaIR_gt_one {Λ m₀ m₁ : ℝ} (hΛ : 0 < Λ) (hm₀ : 0 < m₀) (hlt : m₀ < m₁) :
    1 < kappaIR Λ m₀ m₁ := by
  rw [← kappaIR_self hΛ hm₀.ne']
  exact hasenbusch_kappaIR_strictMono hΛ hm₀ hm₀ hlt

/-- **Exact Strict Double Condition-Number Improvement (`arXiv:hep-lat/0107019`, `B57`/`B61`)**:
for EVERY `0 < m₀ < m₁` and EVERY spectral upper bound `Λ > 0`, BOTH the heavy UV factor and the
light IR ratio factor strictly beat the bare condition number:
`1 < κ_UV < κ_bare` AND `1 < κ_IR < κ_bare`. -/
theorem hasenbusch_strict_double_improvement {Λ m₀ m₁ : ℝ}
    (hΛ : 0 < Λ) (hm₀ : 0 < m₀) (hlt : m₀ < m₁) :
    1 < kappaUV Λ m₁ ∧ kappaUV Λ m₁ < kappaBare Λ m₀ ∧
      1 < kappaIR Λ m₀ m₁ ∧ kappaIR Λ m₀ m₁ < kappaBare Λ m₀ := by
  have hm₁ : 0 < m₁ := lt_trans hm₀ hlt
  have hUV1 : 1 < kappaUV Λ m₁ := kappaUV_gt_one hΛ hm₁.ne'
  have hIR1 : 1 < kappaIR Λ m₀ m₁ := hasenbusch_kappaIR_gt_one hΛ hm₀ hlt
  have hfac : kappaUV Λ m₁ * kappaIR Λ m₀ m₁ = kappaBare Λ m₀ :=
    hasenbusch_kappa_factorization hΛ hm₀.ne' hm₁.ne'
  refine ⟨hUV1, ?_, hIR1, ?_⟩
  · nlinarith
  · nlinarith

/-- Exact spectral monotonicity of the Hasenbusch ratio eigenvalue `μ ↦ (μ + m₀²) / (μ + m₁²)` for
`0 < m₀ < m₁`: strictly increasing on `[0, ∞)`. -/
theorem hasenbusch_ratio_eig_strictMono {m₀ m₁ μ₁ μ₂ : ℝ}
    (hm₀ : 0 < m₀) (hlt : m₀ < m₁) (hμ₁ : 0 ≤ μ₁) (hμ : μ₁ < μ₂) :
    (μ₁ + m₀ ^ 2) / (μ₁ + m₁ ^ 2) < (μ₂ + m₀ ^ 2) / (μ₂ + m₁ ^ 2) := by
  have hm₁ : 0 < m₁ := lt_trans hm₀ hlt
  have hd1 : 0 < μ₁ + m₁ ^ 2 := by positivity
  have hd2 : 0 < μ₂ + m₁ ^ 2 := by nlinarith
  rw [div_lt_div_iff₀ hd1 hd2]
  have hsq : m₀ ^ 2 < m₁ ^ 2 := by nlinarith
  nlinarith [hsq, hμ]

/-- Exact spectral enclosure and condition-number identification for the Hasenbusch ratio operator:
for every eigenvalue `0 ≤ μ ≤ Λ` of `Bᴴ B` and `0 < m₀ < m₁`,
`m₀² / m₁² ≤ (μ + m₀²) / (μ + m₁²) ≤ (Λ + m₀²) / (Λ + m₁²) < 1`, and the ratio of upper to lower
spectral endpoint equals `kappaIR Λ m₀ m₁` identically! -/
theorem hasenbusch_ratio_eig_bounds {Λ m₀ m₁ μ : ℝ}
    (hΛ : 0 < Λ) (hm₀ : 0 < m₀) (hlt : m₀ < m₁) (hμ0 : 0 ≤ μ) (hμΛ : μ ≤ Λ) :
    m₀ ^ 2 / m₁ ^ 2 ≤ (μ + m₀ ^ 2) / (μ + m₁ ^ 2) ∧
      (μ + m₀ ^ 2) / (μ + m₁ ^ 2) ≤ (Λ + m₀ ^ 2) / (Λ + m₁ ^ 2) ∧
      (Λ + m₀ ^ 2) / (Λ + m₁ ^ 2) < 1 ∧
      ((Λ + m₀ ^ 2) / (Λ + m₁ ^ 2)) / (m₀ ^ 2 / m₁ ^ 2) = kappaIR Λ m₀ m₁ := by
  have hm₁ : 0 < m₁ := lt_trans hm₀ hlt
  have h1 : m₀ ^ 2 / m₁ ^ 2 ≤ (μ + m₀ ^ 2) / (μ + m₁ ^ 2) := by
    rcases eq_or_lt_of_le hμ0 with rfl | hpos
    · simp
    · simpa using (hasenbusch_ratio_eig_strictMono hm₀ hlt (le_refl 0) hpos).le
  have h2 : (μ + m₀ ^ 2) / (μ + m₁ ^ 2) ≤ (Λ + m₀ ^ 2) / (Λ + m₁ ^ 2) := by
    rcases eq_or_lt_of_le hμΛ with rfl | hlt'
    · exact le_refl _
    · exact (hasenbusch_ratio_eig_strictMono hm₀ hlt hμ0 hlt').le
  have h3 : (Λ + m₀ ^ 2) / (Λ + m₁ ^ 2) < 1 := by
    rw [div_lt_one (by positivity)]
    nlinarith
  have h4 : ((Λ + m₀ ^ 2) / (Λ + m₁ ^ 2)) / (m₀ ^ 2 / m₁ ^ 2) = kappaIR Λ m₀ m₁ := by
    unfold kappaIR
    have hd1 : Λ + m₁ ^ 2 ≠ 0 := by positivity
    have hd2 : m₀ ^ 2 ≠ 0 := (sq_pos_of_pos hm₀).ne'
    have hd3 : m₁ ^ 2 ≠ 0 := (sq_pos_of_pos hm₁).ne'
    field_simp [hd1, hd2, hd3]
  exact ⟨h1, h2, h3, h4⟩

/-- Strict positivity and squared closed form of the exact equalization mass
`m₁* = √(m₀² + m₀ √(Λ + m₀²))`. -/
theorem hasenbuschOptMass_spec {Λ m₀ : ℝ} (hΛ : 0 < Λ) (hm₀ : 0 < m₀) :
    0 < hasenbuschOptMass Λ m₀ ∧
      (hasenbuschOptMass Λ m₀) ^ 2 = m₀ ^ 2 + m₀ * Real.sqrt (Λ + m₀ ^ 2) ∧
      m₀ < hasenbuschOptMass Λ m₀ := by
  have harg : 0 < m₀ ^ 2 + m₀ * Real.sqrt (Λ + m₀ ^ 2) := by
    have hsq : 0 < Real.sqrt (Λ + m₀ ^ 2) := Real.sqrt_pos.mpr (by positivity)
    positivity
  have hpos : 0 < hasenbuschOptMass Λ m₀ := Real.sqrt_pos.mpr harg
  have hsq : (hasenbuschOptMass Λ m₀) ^ 2 = m₀ ^ 2 + m₀ * Real.sqrt (Λ + m₀ ^ 2) :=
    Real.sq_sqrt harg.le
  have hgt : m₀ < hasenbuschOptMass Λ m₀ := by
    have hsr : 0 < Real.sqrt (Λ + m₀ ^ 2) := Real.sqrt_pos.mpr (by positivity)
    nlinarith
  exact ⟨hpos, hsq, hgt⟩

/-- **Exact Square-Root Condition-Number Equalization Theorem (`B57`/`B61`)**:
at `m₁* = √(m₀² + m₀ √(Λ + m₀²))`, BOTH Hasenbusch factors equal `√(κ_bare)` identically:
`κ_UV(Λ, m₁*) = √(κ_bare(Λ, m₀))` AND `κ_IR(Λ, m₀, m₁*) = √(κ_bare(Λ, m₀))`. -/
theorem hasenbusch_exact_equalization {Λ m₀ : ℝ} (hΛ : 0 < Λ) (hm₀ : 0 < m₀) :
    kappaUV Λ (hasenbuschOptMass Λ m₀) = Real.sqrt (kappaBare Λ m₀) ∧
      kappaIR Λ m₀ (hasenbuschOptMass Λ m₀) = Real.sqrt (kappaBare Λ m₀) := by
  rcases hasenbuschOptMass_spec hΛ hm₀ with ⟨hm1_pos, hm1_sq, _⟩
  set R : ℝ := Real.sqrt (Λ + m₀ ^ 2)
  have hR_pos : 0 < R := Real.sqrt_pos.mpr (by positivity)
  have hR_sq : R ^ 2 = Λ + m₀ ^ 2 := Real.sq_sqrt (by positivity)
  have hsqrt_bare : Real.sqrt (kappaBare Λ m₀) = R / m₀ := by
    unfold kappaBare
    rw [Real.sqrt_div (by positivity), Real.sqrt_sq hm₀.le]
  have hUV : kappaUV Λ (hasenbuschOptMass Λ m₀) = Real.sqrt (kappaBare Λ m₀) := by
    unfold kappaUV
    rw [hm1_sq, hsqrt_bare]
    have hnum : Λ + (m₀ ^ 2 + m₀ * R) = R * (R + m₀) := by nlinarith
    have hden : m₀ ^ 2 + m₀ * R = m₀ * (R + m₀) := by ring
    rw [hnum, hden]
    have hRp : R + m₀ ≠ 0 := by linarith
    field_simp [hm₀.ne', hRp]
  have hIR : kappaIR Λ m₀ (hasenbuschOptMass Λ m₀) = Real.sqrt (kappaBare Λ m₀) := by
    have hfac := hasenbusch_kappa_factorization hΛ hm₀.ne' hm1_pos.ne'
    rw [hUV] at hfac
    have hsb_pos : 0 < Real.sqrt (kappaBare Λ m₀) :=
      Real.sqrt_pos.mpr (lt_trans zero_lt_one (kappaBare_gt_one hΛ hm₀.ne'))
    have hsb_sq : Real.sqrt (kappaBare Λ m₀) * Real.sqrt (kappaBare Λ m₀) = kappaBare Λ m₀ :=
      Real.mul_self_sqrt (lt_trans zero_lt_one (kappaBare_gt_one hΛ hm₀.ne')).le
    exact mul_left_cancel₀ hsb_pos.ne' (hfac.trans hsb_sq.symm)
  exact ⟨hUV, hIR⟩

/-- **Exact Minimax Optimality of `√(κ_bare)` (`B57`/`B61`)**:
for EVERY preconditioner mass `m₁ > 0`, `√(κ_bare(Λ, m₀)) ≤ max(κ_UV(Λ, m₁), κ_IR(Λ, m₀, m₁))`. -/
theorem hasenbusch_minimax_lower_bound {Λ m₀ m₁ : ℝ}
    (hΛ : 0 < Λ) (hm₀ : 0 < m₀) (hm₁ : 0 < m₁) :
    Real.sqrt (kappaBare Λ m₀) ≤ max (kappaUV Λ m₁) (kappaIR Λ m₀ m₁) := by
  have hfac := hasenbusch_kappa_factorization hΛ hm₀.ne' hm₁.ne'
  have hUV_pos : 0 < kappaUV Λ m₁ := lt_trans zero_lt_one (kappaUV_gt_one hΛ hm₁.ne')
  have hIR_pos : 0 < kappaIR Λ m₀ m₁ := kappaIR_pos hΛ hm₀.ne' hm₁.ne'
  set M := max (kappaUV Λ m₁) (kappaIR Λ m₀ m₁)
  have hM_nn : 0 ≤ M := le_trans hUV_pos.le (le_max_left _ _)
  have hsq : kappaBare Λ m₀ ≤ M ^ 2 := by
    rw [← hfac, pow_two]
    exact mul_le_mul (le_max_left _ _) (le_max_right _ _) hIR_pos.le hM_nn
  calc
    Real.sqrt (kappaBare Λ m₀) ≤ Real.sqrt (M ^ 2) := Real.sqrt_le_sqrt hsq
    _ = M := Real.sqrt_sq hM_nn

/-- **Uniqueness of the Minimax-Optimal Hasenbusch Mass**:
for `m₁ > 0`, `max(κ_UV(Λ, m₁), κ_IR(Λ, m₀, m₁)) = √(κ_bare(Λ, m₀)) ↔ m₁ = hasenbuschOptMass Λ m₀`. -/
theorem hasenbusch_minimax_eq_iff {Λ m₀ m₁ : ℝ}
    (hΛ : 0 < Λ) (hm₀ : 0 < m₀) (hm₁ : 0 < m₁) :
    max (kappaUV Λ m₁) (kappaIR Λ m₀ m₁) = Real.sqrt (kappaBare Λ m₀) ↔
      m₁ = hasenbuschOptMass Λ m₀ := by
  rcases hasenbuschOptMass_spec hΛ hm₀ with ⟨hmopt_pos, _, _⟩
  rcases hasenbusch_exact_equalization hΛ hm₀ with ⟨hUV_opt, hIR_opt⟩
  constructor
  · intro heq
    rcases lt_trichotomy m₁ (hasenbuschOptMass Λ m₀) with hlt | rfl | hgt
    · have hUV_gt : kappaUV Λ (hasenbuschOptMass Λ m₀) < kappaUV Λ m₁ :=
        hasenbusch_kappaUV_strictAnti hΛ hm₁ hlt
      rw [hUV_opt] at hUV_gt
      linarith [le_max_left (kappaUV Λ m₁) (kappaIR Λ m₀ m₁)]
    · rfl
    · have hIR_gt : kappaIR Λ m₀ (hasenbuschOptMass Λ m₀) < kappaIR Λ m₀ m₁ :=
        hasenbusch_kappaIR_strictMono hΛ hm₀ hmopt_pos hgt
      rw [hIR_opt] at hIR_gt
      linarith [le_max_right (kappaUV Λ m₁) (kappaIR Λ m₀ m₁)]
  · rintro rfl
    rw [hUV_opt, hIR_opt, max_self]

/-- **Chiral-Limit Geometric-Mean Preconditioner Bounds (`m₁_geo = √(m₀ √(Λ + m₀²))`)**:
proves `m₀ < m₁_geo < m₁*`, `κ_IR(m₁_geo) < √(κ_bare) < κ_UV(m₁_geo) < √(κ_bare) + 1`,
quantifying the exact `O(m₀ / √Λ)` shift between the chiral-limit geometric mean and the exact
equalization mass `m₁*`! -/
theorem hasenbusch_geoMass_chiral_bounds {Λ m₀ : ℝ} (hΛ : 0 < Λ) (hm₀ : 0 < m₀) :
    m₀ < hasenbuschGeoMass Λ m₀ ∧
      hasenbuschGeoMass Λ m₀ < hasenbuschOptMass Λ m₀ ∧
      kappaIR Λ m₀ (hasenbuschGeoMass Λ m₀) < Real.sqrt (kappaBare Λ m₀) ∧
      Real.sqrt (kappaBare Λ m₀) < kappaUV Λ (hasenbuschGeoMass Λ m₀) ∧
      kappaUV Λ (hasenbuschGeoMass Λ m₀) < Real.sqrt (kappaBare Λ m₀) + 1 := by
  set R : ℝ := Real.sqrt (Λ + m₀ ^ 2)
  have hR_pos : 0 < R := Real.sqrt_pos.mpr (by positivity)
  have hR_sq : R ^ 2 = Λ + m₀ ^ 2 := Real.sq_sqrt (by positivity)
  have hR_gt : m₀ < R := by nlinarith
  have hgeo_arg : 0 < m₀ * R := mul_pos hm₀ hR_pos
  have hgeo_pos : 0 < hasenbuschGeoMass Λ m₀ := Real.sqrt_pos.mpr hgeo_arg
  have hgeo_sq : (hasenbuschGeoMass Λ m₀) ^ 2 = m₀ * R := Real.sq_sqrt hgeo_arg.le
  rcases hasenbuschOptMass_spec hΛ hm₀ with ⟨hmopt_pos, hmopt_sq, _⟩
  have h1 : m₀ < hasenbuschGeoMass Λ m₀ := by nlinarith
  have h2 : hasenbuschGeoMass Λ m₀ < hasenbuschOptMass Λ m₀ := by nlinarith
  rcases hasenbusch_exact_equalization hΛ hm₀ with ⟨hUV_opt, hIR_opt⟩
  have h3 : kappaIR Λ m₀ (hasenbuschGeoMass Λ m₀) < Real.sqrt (kappaBare Λ m₀) := by
    rw [← hIR_opt]
    exact hasenbusch_kappaIR_strictMono hΛ hm₀ hgeo_pos h2
  have h4 : Real.sqrt (kappaBare Λ m₀) < kappaUV Λ (hasenbuschGeoMass Λ m₀) := by
    rw [← hUV_opt]
    exact hasenbusch_kappaUV_strictAnti hΛ hgeo_pos h2
  have h5 : kappaUV Λ (hasenbuschGeoMass Λ m₀) < Real.sqrt (kappaBare Λ m₀) + 1 := by
    have hsqrt_bare : Real.sqrt (kappaBare Λ m₀) = R / m₀ := by
      unfold kappaBare
      rw [Real.sqrt_div (by positivity), Real.sqrt_sq hm₀.le]
    rw [kappaUV_eq_one_add Λ hgeo_pos.ne', hgeo_sq, hsqrt_bare]
    have hlt : Λ / (m₀ * R) < R / m₀ := by
      rw [div_lt_div_iff₀ (mul_pos hm₀ hR_pos) hm₀]
      have h1 : Λ * m₀ < (Λ + m₀ ^ 2) * m₀ := by nlinarith [sq_pos_of_pos hm₀]
      have h2 : (Λ + m₀ ^ 2) * m₀ = R * (m₀ * R) := by rw [← hR_sq]; ring
      linarith
    linarith
  exact ⟨h1, h2, h3, h4, h5⟩

/-- **Exact `k`-Level Telescopic Hasenbusch Condition-Number Factorization**:
for any positive mass ladder `ms : ℕ → ℝ` (`∀ j ≤ k, 0 < ms j`),
`κ_UV(Λ, ms k) * ∏_{j < k} κ_IR(Λ, ms j, ms (j + 1)) = κ_bare(Λ, ms 0)`. -/
theorem hasenbusch_k_level_kappa_factorization {Λ : ℝ} (hΛ : 0 < Λ) (ms : ℕ → ℝ) (k : ℕ)
    (hms : ∀ j ≤ k, 0 < ms j) :
    kappaUV Λ (ms k) * ∏ j ∈ Finset.range k, kappaIR Λ (ms j) (ms (j + 1)) =
      kappaBare Λ (ms 0) := by
  induction k with
  | zero =>
    simp [kappaUV, kappaBare]
  | succ k ih =>
    have hms_k : ∀ j ≤ k, 0 < ms j := fun j hj => hms j (by omega)
    have hk : 0 < ms k := hms k (by omega)
    have hnext : 0 < ms (k + 1) := hms (k + 1) (le_refl _)
    rw [Finset.prod_range_succ]
    have hstep := hasenbusch_kappa_factorization hΛ hk.ne' hnext.ne'
    have hrew : kappaUV Λ (ms (k + 1)) *
        ((∏ j ∈ Finset.range k, kappaIR Λ (ms j) (ms (j + 1))) *
          kappaIR Λ (ms k) (ms (k + 1))) =
        (kappaUV Λ (ms (k + 1)) * kappaIR Λ (ms k) (ms (k + 1))) *
          ∏ j ∈ Finset.range k, kappaIR Λ (ms j) (ms (j + 1)) := by ring
    rw [hrew, hstep]
    change kappaUV Λ (ms k) * ∏ j ∈ Finset.range k, kappaIR Λ (ms j) (ms (j + 1)) =
      kappaBare Λ (ms 0)
    exact ih hms_k

/-- Exact `k`-level Hasenbusch minimax lower bound: if all `k + 1` preconditioned factors have
condition number `≤ M`, then `κ_bare(Λ, ms 0) ≤ M ^ (k + 1)`. -/
theorem hasenbusch_k_level_minimax_bound {Λ M : ℝ} (hΛ : 0 < Λ) (ms : ℕ → ℝ) (k : ℕ)
    (hms : ∀ j ≤ k, 0 < ms j) (hM : 0 ≤ M)
    (hUV : kappaUV Λ (ms k) ≤ M)
    (hIR : ∀ j < k, kappaIR Λ (ms j) (ms (j + 1)) ≤ M) :
    kappaBare Λ (ms 0) ≤ M ^ (k + 1) := by
  rw [← hasenbusch_k_level_kappa_factorization hΛ ms k hms, pow_succ']
  have hprod_le : ∏ j ∈ Finset.range k, kappaIR Λ (ms j) (ms (j + 1)) ≤ M ^ k := by
    calc
      ∏ j ∈ Finset.range k, kappaIR Λ (ms j) (ms (j + 1))
          ≤ ∏ _j ∈ Finset.range k, M := by
            apply Finset.prod_le_prod
            · intro j hj
              have hjk : j < k := Finset.mem_range.mp hj
              exact (kappaIR_pos hΛ (hms j (by omega)).ne' (hms (j + 1) (by omega)).ne').le
            · intro j hj
              exact hIR j (Finset.mem_range.mp hj)
      _ = M ^ k := by simp
  have hprod_nn : 0 ≤ ∏ j ∈ Finset.range k, kappaIR Λ (ms j) (ms (j + 1)) :=
    Finset.prod_nonneg fun j hj =>
      have hjk : j < k := Finset.mem_range.mp hj
      (kappaIR_pos hΛ (hms j (by omega)).ne' (hms (j + 1) (by omega)).ne').le
  exact mul_le_mul hUV hprod_le hprod_nn hM

end HasenbuschConditionNumber

end Pillar3OmelyanAndHasenbusch

/-! ## Pillar 4: Asymptotic-Freedom Scaling, Real-Space Static Potential `V(r)` / String Tension, & Finite-Temperature Banks–Casher Inequalities (`B60`/`B61`) -/

section Pillar4ScalingStaticPotentialAndBanksCasher

/-! ### 4A. Exact Real-Space Polyakov-Correlator Static Potential `V(r)`, String Tension `σ(r₁, r₂)`, Self-Energy Invariance, & Cornell Concavity Separation -/

section StaticPotentialAndStringTension

/-- Real-space Polyakov-correlator static quark–antiquark potential `V(r) = -(1 / T) ln C(r)`. -/
noncomputable def staticPotential (T C : ℝ) : ℝ :=
  -(1 / T) * Real.log C

/-- Two-point real-space effective string tension `σ(r₁, r₂) = (V(r₂) - V(r₁)) / (r₂ - r₁)`. -/
noncomputable def localStringTension (T r₁ r₂ C₁ C₂ : ℝ) : ℝ :=
  (staticPotential T C₂ - staticPotential T C₁) / (r₂ - r₁)

/-- Self-energy-normalized connected Polyakov correlator `C_norm(u, v) = C_{uv} / (c_u * c_v)`. -/
noncomputable def normPolyakovCorr (C_uv c_u c_v : ℝ) : ℝ :=
  C_uv / (c_u * c_v)

/-- Cornell static potential `V_Cornell(r) = V₀ - α / r + σ r`. -/
noncomputable def cornellPotential (V₀ α σ r : ℝ) : ℝ :=
  V₀ - α / r + σ * r

/-- Quotient form: `staticPotential T C = -Real.log C / T`. -/
theorem staticPotential_eq_neg_log_div (T C : ℝ) :
    staticPotential T C = -Real.log C / T := by
  unfold staticPotential; ring

/-- Exact zero potential at unit correlator `C = 1`: `staticPotential T 1 = 0`. -/
theorem staticPotential_one (T : ℝ) : staticPotential T 1 = 0 := by
  simp [staticPotential]

/-- Non-negativity of `V(r)` for `T > 0` and `0 < C ≤ 1`. -/
theorem staticPotential_nonneg {T C : ℝ} (hT : 0 < T) (hC0 : 0 < C) (hC1 : C ≤ 1) :
    0 ≤ staticPotential T C := by
  rw [staticPotential_eq_neg_log_div]
  have hlog : Real.log C ≤ 0 := Real.log_nonpos hC0.le hC1
  exact div_nonneg (by linarith) hT.le

/-- Strict positivity of `V(r)` for `T > 0` and `0 < C < 1`. -/
theorem staticPotential_pos {T C : ℝ} (hT : 0 < T) (hC0 : 0 < C) (hC1 : C < 1) :
    0 < staticPotential T C := by
  rw [staticPotential_eq_neg_log_div]
  have hlog : Real.log C < 0 := Real.log_neg hC0 hC1
  exact div_pos (by linarith) hT

/-- Exact exponential inversion: `staticPotential T (exp(-T * V)) = V` for every `T ≠ 0`. -/
theorem staticPotential_exp_decay {T : ℝ} (hT : T ≠ 0) (V : ℝ) :
    staticPotential T (Real.exp (-T * V)) = V := by
  rw [staticPotential_eq_neg_log_div, Real.log_exp]
  field_simp [hT]

/-- Antitonicity of `V(r)` in `C(r)`: monotone decaying correlators (`0 < C₂ ≤ C₁`) produce
monotone increasing static potential (`V₁ ≤ V₂`). -/
theorem staticPotential_anti {T C₁ C₂ : ℝ} (hT : 0 < T) (hC₂ : 0 < C₂) (hle : C₂ ≤ C₁) :
    staticPotential T C₁ ≤ staticPotential T C₂ := by
  rw [staticPotential_eq_neg_log_div, staticPotential_eq_neg_log_div]
  have hlog : Real.log C₂ ≤ Real.log C₁ := Real.log_le_log hC₂ hle
  exact div_le_div_of_nonneg_right (by linarith) hT.le

/-- Strict antitonicity of `V(r)`: strictly decaying correlators (`0 < C₂ < C₁`) produce strictly
increasing static potential (`V₁ < V₂`). -/
theorem staticPotential_strictAnti {T C₁ C₂ : ℝ} (hT : 0 < T) (hC₂ : 0 < C₂) (hlt : C₂ < C₁) :
    staticPotential T C₁ < staticPotential T C₂ := by
  rw [staticPotential_eq_neg_log_div, staticPotential_eq_neg_log_div]
  have hlog : Real.log C₂ < Real.log C₁ := Real.log_lt_log hC₂ hlt
  exact div_lt_div_of_pos_right (by linarith) hT

/-- Multiplicative-to-additive conversion of `staticPotential`:
`V(C₁ * C₂) = V(C₁) + V(C₂)` for `C₁ > 0, C₂ > 0`. -/
theorem staticPotential_mul (T : ℝ) {C₁ C₂ : ℝ} (h₁ : 0 < C₁) (h₂ : 0 < C₂) :
    staticPotential T (C₁ * C₂) = staticPotential T C₁ + staticPotential T C₂ := by
  unfold staticPotential
  rw [Real.log_mul h₁.ne' h₂.ne']
  ring

/-- Exact self-energy shift identity:
`V(C_{uv} / (c_u c_v)) = V(C_{uv}) - V(c_u) - V(c_v)` for `C_{uv}, c_u, c_v > 0`. -/
theorem staticPotential_selfEnergy_shift (T : ℝ) {C_uv c_u c_v : ℝ}
    (hC : 0 < C_uv) (hu : 0 < c_u) (hv : 0 < c_v) :
    staticPotential T (normPolyakovCorr C_uv c_u c_v) =
      staticPotential T C_uv - staticPotential T c_u - staticPotential T c_v := by
  unfold staticPotential normPolyakovCorr
  rw [Real.log_div hC.ne' (mul_pos hu hv).ne', Real.log_mul hu.ne' hv.ne']
  ring

/-- Exact log-ratio formula for local string tension:
`σ(r₁, r₂) = log(C₁ / C₂) / (T * (r₂ - r₁))`. -/
theorem localStringTension_eq_log_ratio {T r₁ r₂ C₁ C₂ : ℝ}
    (hT : T ≠ 0) (hC₁ : 0 < C₁) (hC₂ : 0 < C₂) :
    localStringTension T r₁ r₂ C₁ C₂ = Real.log (C₁ / C₂) / (T * (r₂ - r₁)) := by
  unfold localStringTension staticPotential
  rw [Real.log_div hC₁.ne' hC₂.ne']
  field_simp [hT]
  ring

/-- **Exact Non-Negativity of Local String Tension** for monotone decaying correlators
(`T > 0`, `r₁ < r₂`, `0 < C₂ ≤ C₁`). -/
theorem localStringTension_nonneg {T r₁ r₂ C₁ C₂ : ℝ}
    (hT : 0 < T) (hr : r₁ < r₂) (hC₂ : 0 < C₂) (hle : C₂ ≤ C₁) :
    0 ≤ localStringTension T r₁ r₂ C₁ C₂ := by
  unfold localStringTension
  exact div_nonneg (sub_nonneg.mpr (staticPotential_anti hT hC₂ hle)) (sub_pos.mpr hr).le

/-- **Exact Strict Positivity of Local String Tension** under strict correlator decay
(`T > 0`, `r₁ < r₂`, `0 < C₂ < C₁`). -/
theorem localStringTension_pos {T r₁ r₂ C₁ C₂ : ℝ}
    (hT : 0 < T) (hr : r₁ < r₂) (hC₂ : 0 < C₂) (hlt : C₂ < C₁) :
    0 < localStringTension T r₁ r₂ C₁ C₂ := by
  unfold localStringTension
  exact div_pos (sub_pos.mpr (staticPotential_strictAnti hT hC₂ hlt)) (sub_pos.mpr hr)

/-- Exact area-law recovery: if `C(r) = A * exp(-T * σ * r)` with `A > 0, T > 0`, then
`localStringTension T r₁ r₂ (C r₁) (C r₂) = σ` identically for all `r₁ ≠ r₂`. -/
theorem localStringTension_exp_area_law {T r₁ r₂ A : ℝ} (σ : ℝ)
    (hT : 0 < T) (hr : r₁ ≠ r₂) (hA : 0 < A) :
    localStringTension T r₁ r₂ (A * Real.exp (-T * σ * r₁)) (A * Real.exp (-T * σ * r₂)) = σ := by
  unfold localStringTension
  rw [staticPotential_mul T hA (Real.exp_pos _), staticPotential_mul T hA (Real.exp_pos _)]
  have h1 : -T * σ * r₁ = -T * (σ * r₁) := by ring
  have h2 : -T * σ * r₂ = -T * (σ * r₂) := by ring
  rw [h1, h2, staticPotential_exp_decay hT.ne', staticPotential_exp_decay hT.ne']
  have hne : r₂ - r₁ ≠ 0 := sub_ne_zero.mpr hr.symm
  field_simp [hne]
  ring

/-- Exact invariance of `localStringTension` under overall multiplicative rescaling `C ↦ λ * C`
(`λ > 0`). -/
theorem localStringTension_scale_invariant (T r₁ r₂ : ℝ) {lam C₁ C₂ : ℝ}
    (hlam : 0 < lam) (hC₁ : 0 < C₁) (hC₂ : 0 < C₂) :
    localStringTension T r₁ r₂ (lam * C₁) (lam * C₂) = localStringTension T r₁ r₂ C₁ C₂ := by
  unfold localStringTension
  rw [staticPotential_mul T hlam hC₁, staticPotential_mul T hlam hC₂]
  ring

/-- **Exact Self-Energy Normalization Invariance (`C_{uv} / (c_u c_v)`)**:
normalizing Polyakov correlators by uniform site self-energies `c > 0` leaves the local string
tension `σ(r₁, r₂)` strictly invariant! -/
theorem localStringTension_selfEnergy_uniform_invariant (T r₁ r₂ : ℝ) {C₁ C₂ c : ℝ}
    (hC₁ : 0 < C₁) (hC₂ : 0 < C₂) (hc : 0 < c) :
    localStringTension T r₁ r₂ (normPolyakovCorr C₁ c c) (normPolyakovCorr C₂ c c) =
      localStringTension T r₁ r₂ C₁ C₂ := by
  unfold localStringTension
  rw [staticPotential_selfEnergy_shift T hC₁ hc hc,
    staticPotential_selfEnergy_shift T hC₂ hc hc]
  ring

/-- Exact site-dependent self-energy invariance for any fixed source anchor `c_u > 0` and equal
sink normalizations `c_v > 0`. -/
theorem localStringTension_selfEnergy_anchored_invariant (T r₁ r₂ : ℝ) {C₁ C₂ c_u c_v : ℝ}
    (hC₁ : 0 < C₁) (hC₂ : 0 < C₂) (hu : 0 < c_u) (hv : 0 < c_v) :
    localStringTension T r₁ r₂ (normPolyakovCorr C₁ c_u c_v) (normPolyakovCorr C₂ c_u c_v) =
      localStringTension T r₁ r₂ C₁ C₂ := by
  unfold localStringTension
  rw [staticPotential_selfEnergy_shift T hC₁ hu hv,
    staticPotential_selfEnergy_shift T hC₂ hu hv]
  ring

/-- Exact deconfined screening criterion: when a Polyakov correlator factorizes into disconnected
one-point expectations `C_{uv} = c_u * c_v`, the self-energy-normalized static potential vanishes
identically (`V_norm = 0`). -/
theorem normPolyakovCorr_disconnected_zero_potential (T : ℝ) {c_u c_v : ℝ}
    (hu : 0 < c_u) (hv : 0 < c_v) :
    staticPotential T (normPolyakovCorr (c_u * c_v) c_u c_v) = 0 := by
  unfold normPolyakovCorr
  rw [div_self (mul_pos hu hv).ne', staticPotential_one]

/-- **Exact Three-Point Telescoping Additivity of Local String Tension**:
`(r₂ - r₁) σ(r₁, r₂) + (r₃ - r₂) σ(r₂, r₃) = (r₃ - r₁) σ(r₁, r₃)`. -/
theorem localStringTension_telescoping_three (T : ℝ) {r₁ r₂ r₃ : ℝ}
    (h12 : r₁ ≠ r₂) (h23 : r₂ ≠ r₃) (h13 : r₁ ≠ r₃) (C₁ C₂ C₃ : ℝ) :
    (r₂ - r₁) * localStringTension T r₁ r₂ C₁ C₂ +
        (r₃ - r₂) * localStringTension T r₂ r₃ C₂ C₃ =
      (r₃ - r₁) * localStringTension T r₁ r₃ C₁ C₃ := by
  unfold localStringTension
  have d12 : r₂ - r₁ ≠ 0 := sub_ne_zero.mpr h12.symm
  have d23 : r₃ - r₂ ≠ 0 := sub_ne_zero.mpr h23.symm
  have d13 : r₃ - r₁ ≠ 0 := sub_ne_zero.mpr h13.symm
  rw [mul_div_cancel₀ _ d12, mul_div_cancel₀ _ d23, mul_div_cancel₀ _ d13]
  ring

/-- Exact `k`-interval telescoping sum identity:
`∑_{j < k} (r_{j+1} - r_j) σ(r_j, r_{j+1}) = V(r_k) - V(r_0)`. -/
theorem staticPotential_telescoping_sum (T : ℝ) (r C : ℕ → ℝ) (k : ℕ)
    (hr : ∀ j < k, r j ≠ r (j + 1)) :
    ∑ j ∈ Finset.range k, (r (j + 1) - r j) * localStringTension T (r j) (r (j + 1)) (C j) (C (j + 1)) =
      staticPotential T (C k) - staticPotential T (C 0) := by
  induction k with
  | zero =>
    simp
  | succ k ih =>
    rw [Finset.sum_range_succ, ih (fun j hj => hr j (by omega))]
    unfold localStringTension
    have hne : r (k + 1) - r k ≠ 0 := sub_ne_zero.mpr (hr k (Nat.lt_succ_self k)).symm
    rw [mul_div_cancel₀ _ hne]
    ring

/-- Exact chord-slope identity for the Cornell potential `V(r) = V₀ - α / r + σ r`:
`(V(r₂) - V(r₁)) / (r₂ - r₁) = σ + α / (r₁ * r₂)` for all `0 < r₁, r₂` with `r₁ ≠ r₂`. -/
theorem cornellPotential_slope_eq (V₀ α σ : ℝ) {r₁ r₂ : ℝ}
    (hr₁ : r₁ ≠ 0) (hr₂ : r₂ ≠ 0) (hne : r₁ ≠ r₂) :
    (cornellPotential V₀ α σ r₂ - cornellPotential V₀ α σ r₁) / (r₂ - r₁) =
      σ + α / (r₁ * r₂) := by
  unfold cornellPotential
  have hd : r₂ - r₁ ≠ 0 := sub_ne_zero.mpr hne.symm
  field_simp [hr₁, hr₂, hd]
  ring

/-- **Exact Pure-Linear (`α = 0`) Constant-Slope & Midpoint Linearity Theorem**:
for `α = 0`, the effective string tension equals `σ` identically across all distances and the
potential is strictly affine. -/
theorem cornellPotential_linear_constant_slope (V₀ σ : ℝ) {r₁ r₂ : ℝ}
    (hr₁ : r₁ ≠ 0) (hr₂ : r₂ ≠ 0) (hne : r₁ ≠ r₂) :
    (cornellPotential V₀ 0 σ r₂ - cornellPotential V₀ 0 σ r₁) / (r₂ - r₁) = σ ∧
      cornellPotential V₀ 0 σ ((r₁ + r₂) / 2) =
        (cornellPotential V₀ 0 σ r₁ + cornellPotential V₀ 0 σ r₂) / 2 := by
  refine ⟨?_, ?_⟩
  · rw [cornellPotential_slope_eq V₀ 0 σ hr₁ hr₂ hne]; ring
  · unfold cornellPotential; ring

/-- **Exact Coulomb-vs-Linear Second-Difference Separation Identity**:
for any `0 < r₁ < r₂ < r₃`, the effective string-tension change across consecutive intervals is
`slope(r₂, r₃) - slope(r₁, r₂) = -α * (r₃ - r₁) / (r₁ * r₂ * r₃)`. -/
theorem cornellPotential_slope_diff_eq (V₀ α σ : ℝ) {r₁ r₂ r₃ : ℝ}
    (hr₁ : 0 < r₁) (h12 : r₁ < r₂) (h23 : r₂ < r₃) :
    (cornellPotential V₀ α σ r₃ - cornellPotential V₀ α σ r₂) / (r₃ - r₂) -
        (cornellPotential V₀ α σ r₂ - cornellPotential V₀ α σ r₁) / (r₂ - r₁) =
      -α * (r₃ - r₁) / (r₁ * r₂ * r₃) := by
  have hr₂ : 0 < r₂ := lt_trans hr₁ h12
  have hr₃ : 0 < r₃ := lt_trans hr₂ h23
  rw [cornellPotential_slope_eq V₀ α σ hr₂.ne' hr₃.ne' h23.ne,
    cornellPotential_slope_eq V₀ α σ hr₁.ne' hr₂.ne' h12.ne]
  field_simp [hr₁.ne', hr₂.ne', hr₃.ne']
  ring

/-- **Exact Coulomb-vs-Linear Concavity Characterization**:
for `0 < r₁ < r₂ < r₃`, the effective string tension strictly decreases with distance (`strict
concavity`) if and only if the Coulomb coupling is strictly positive (`α > 0`), and is constant if
and only if `α = 0`! -/
theorem cornellPotential_coulomb_concavity_iff (V₀ α σ : ℝ) {r₁ r₂ r₃ : ℝ}
    (hr₁ : 0 < r₁) (h12 : r₁ < r₂) (h23 : r₂ < r₃) :
    ((cornellPotential V₀ α σ r₃ - cornellPotential V₀ α σ r₂) / (r₃ - r₂) <
        (cornellPotential V₀ α σ r₂ - cornellPotential V₀ α σ r₁) / (r₂ - r₁) ↔ 0 < α) ∧
      ((cornellPotential V₀ α σ r₃ - cornellPotential V₀ α σ r₂) / (r₃ - r₂) =
        (cornellPotential V₀ α σ r₂ - cornellPotential V₀ α σ r₁) / (r₂ - r₁) ↔ α = 0) := by
  have hr₂ : 0 < r₂ := lt_trans hr₁ h12
  have hr₃ : 0 < r₃ := lt_trans hr₂ h23
  have hdiff := cornellPotential_slope_diff_eq V₀ α σ hr₁ h12 h23
  have hfac_pos : 0 < (r₃ - r₁) / (r₁ * r₂ * r₃) :=
    div_pos (by linarith) (mul_pos (mul_pos hr₁ hr₂) hr₃)
  have hrew : -α * (r₃ - r₁) / (r₁ * r₂ * r₃) = -α * ((r₃ - r₁) / (r₁ * r₂ * r₃)) := by ring
  rw [hrew] at hdiff
  constructor
  · constructor
    · intro hlt
      have hneg : -α * ((r₃ - r₁) / (r₁ * r₂ * r₃)) < 0 := by linarith
      nlinarith
    · intro hα
      have hneg : -α * ((r₃ - r₁) / (r₁ * r₂ * r₃)) < 0 := by nlinarith
      linarith
  · constructor
    · intro heq
      have hzero : -α * ((r₃ - r₁) / (r₁ * r₂ * r₃)) = 0 := by linarith
      have ha0 : -α = 0 := (mul_eq_zero.mp hzero).resolve_right hfac_pos.ne'
      linarith
    · rintro rfl
      linarith

/-- **Exact Strict Midpoint Concavity of the Cornell Potential** for `α > 0` and `0 < r₁ < r₂`:
`V((r₁ + r₂) / 2) > (V(r₁) + V(r₂)) / 2`. -/
theorem cornellPotential_coulomb_strict_concave_midpoint (V₀ σ : ℝ) {α r₁ r₂ : ℝ}
    (hα : 0 < α) (hr₁ : 0 < r₁) (hlt : r₁ < r₂) :
    (cornellPotential V₀ α σ r₁ + cornellPotential V₀ α σ r₂) / 2 <
      cornellPotential V₀ α σ ((r₁ + r₂) / 2) := by
  have hr₂ : 0 < r₂ := lt_trans hr₁ hlt
  have hsum : 0 < r₁ + r₂ := by linarith
  unfold cornellPotential
  have hdiff :
      (V₀ - α / ((r₁ + r₂) / 2) + σ * ((r₁ + r₂) / 2)) -
          ((V₀ - α / r₁ + σ * r₁) + (V₀ - α / r₂ + σ * r₂)) / 2 =
        α * (r₂ - r₁) ^ 2 / (2 * r₁ * r₂ * (r₁ + r₂)) := by
    field_simp [hr₁.ne', hr₂.ne', hsum.ne']
    ring
  have hpos : 0 < α * (r₂ - r₁) ^ 2 / (2 * r₁ * r₂ * (r₁ + r₂)) :=
    div_pos (mul_pos hα (sq_pos_of_pos (sub_pos.mpr hlt))) (by positivity)
  linarith

/-- For `α > 0`, every finite-distance effective string tension strictly overestimates the
asymptotic string tension `σ` by exact `α / (r₁ * r₂) > 0`. -/
theorem cornellPotential_slope_gt_sigma (V₀ σ : ℝ) {α r₁ r₂ : ℝ}
    (hα : 0 < α) (hr₁ : 0 < r₁) (hlt : r₁ < r₂) :
    σ < (cornellPotential V₀ α σ r₂ - cornellPotential V₀ α σ r₁) / (r₂ - r₁) := by
  have hr₂ : 0 < r₂ := lt_trans hr₁ hlt
  rw [cornellPotential_slope_eq V₀ α σ hr₁.ne' hr₂.ne' hlt.ne]
  have hpos : 0 < α / (r₁ * r₂) := div_pos hα (mul_pos hr₁ hr₂)
  linarith

end StaticPotentialAndStringTension

/-! ### 4B. Exact 1-Loop QCD / Kähler–Dirac Asymptotic-Freedom Threshold & Antiperiodic Matsubara Thermal-Gap Monotonicity -/

section AsymptoticFreedomAndThermalGap

/-- Natural-number 1-loop asymptotic-freedom characterization:
`b₀(N_c, N_f) > 0 ↔ 2 N_f < 11 N_c`. -/
theorem beta0OneLoop_nat_pos_iff (N_c N_f : ℕ) :
    0 < beta0OneLoop (N_c : ℝ) (N_f : ℝ) ↔ 2 * N_f < 11 * N_c := by
  rw [beta0OneLoop_pos_iff]
  exact_mod_cast Iff.rfl

/-- **Exact `SU(3)` Asymptotic-Freedom Boundary**:
for `N_f : ℕ`, `b₀(3, N_f) > 0 ↔ N_f ≤ 16`. -/
theorem beta0OneLoop_su3_nat_pos_iff (N_f : ℕ) :
    0 < beta0OneLoop 3 (N_f : ℝ) ↔ N_f ≤ 16 := by
  have h := beta0OneLoop_nat_pos_iff 3 N_f
  have hcast : ((3 : ℕ) : ℝ) = 3 := by norm_num
  rw [hcast] at h
  rw [h]
  omega

/-- **Exact `SU(3)` 4-Taste Continuum Kähler–Dirac Asymptotic-Freedom Boundary (`B60`/`B61`)**:
with `N_f = 4 * n_KD` Dirac flavors from `n_KD` Kähler–Dirac species,
`b₀(3, 4 n_KD) > 0 ↔ n_KD ≤ 4` (exactly `4` continuum 4-taste KD flavors = `16` Dirac flavors,
while `n_KD = 5` gives `N_f = 20` and loses asymptotic freedom!). -/
theorem beta0OneLoop_su3_kd_four_taste_pos_iff (n_KD : ℕ) :
    0 < beta0OneLoop 3 ((4 * n_KD : ℕ) : ℝ) ↔ n_KD ≤ 4 := by
  rw [beta0OneLoop_su3_nat_pos_iff]
  omega

/-- Exact `SU(3)` one-loop `b₀` values at benchmark flavor counts `N_f = 0, 4, 6, 8, 12, 16, 17, 20`. -/
theorem beta0OneLoop_su3_benchmarks :
    beta0OneLoop 3 0 = 11 ∧
      beta0OneLoop 3 4 = 25 / 3 ∧
      beta0OneLoop 3 6 = 7 ∧
      beta0OneLoop 3 8 = 17 / 3 ∧
      beta0OneLoop 3 12 = 3 ∧
      beta0OneLoop 3 16 = 1 / 3 ∧
      beta0OneLoop 3 17 = -(1 / 3 : ℝ) ∧
      beta0OneLoop 3 20 = -(7 / 3 : ℝ) := by
  unfold beta0OneLoop
  norm_num

/-- **Exact `SU(2)` Asymptotic-Freedom Boundary**:
for `N_f : ℕ`, `b₀(2, N_f) > 0 ↔ N_f ≤ 10`. -/
theorem beta0OneLoop_su2_nat_pos_iff (N_f : ℕ) :
    0 < beta0OneLoop 2 (N_f : ℝ) ↔ N_f ≤ 10 := by
  have h := beta0OneLoop_nat_pos_iff 2 N_f
  have hcast : ((2 : ℕ) : ℝ) = 2 := by norm_num
  rw [hcast] at h
  rw [h]
  omega

/-- **Exact `SU(2)` 4-Taste Continuum Kähler–Dirac Asymptotic-Freedom Boundary**:
`b₀(2, 4 n_KD) > 0 ↔ n_KD ≤ 2` (at most `2` continuum 4-taste KD flavors = `8` Dirac flavors). -/
theorem beta0OneLoop_su2_kd_four_taste_pos_iff (n_KD : ℕ) :
    0 < beta0OneLoop 2 ((4 * n_KD : ℕ) : ℝ) ↔ n_KD ≤ 2 := by
  rw [beta0OneLoop_su2_nat_pos_iff]
  omega

/-- **Exact QED (`N_c = 0`) Infrared-Freedom Theorem**:
for EVERY real `N_f > 0`, `b₀(0, N_f) = -(2/3) N_f < 0`. -/
theorem beta0OneLoop_qed_neg {N_f : ℝ} (hNf : 0 < N_f) :
    beta0OneLoop 0 N_f < 0 := by
  unfold beta0OneLoop
  linarith

/-- Natural-number QED (`N_c = 0`) IR-freedom for every `N_f ≥ 1`. -/
theorem beta0OneLoop_qed_nat_neg {N_f : ℕ} (hNf : 1 ≤ N_f) :
    beta0OneLoop 0 (N_f : ℝ) < 0 := by
  have hpos : (0 : ℝ) < (N_f : ℝ) := by exact_mod_cast (by omega : 0 < N_f)
  exact beta0OneLoop_qed_neg hpos

/-- Gluon anti-screening monotonicity: increasing `N_c` strictly increases `b₀(N_c, N_f)`. -/
theorem beta0OneLoop_strictMono_Nc {N_c₁ N_c₂ N_f : ℝ} (hlt : N_c₁ < N_c₂) :
    beta0OneLoop N_c₁ N_f < beta0OneLoop N_c₂ N_f := by
  unfold beta0OneLoop
  linarith

/-- **Strict `T`-Monotonicity of the Antiperiodic Matsubara Thermal Gap (`B60`/`B61`)**:
for ALL `2 ≤ T₁ < T₂`, `sin(π / T₁) > sin(π / T₂) > 0`. -/
theorem matsubara_thermal_gap_strictAnti {T₁ T₂ : ℕ} (hT₁ : 2 ≤ T₁) (hlt : T₁ < T₂) :
    Real.sin (Real.pi / (T₁ : ℝ)) > Real.sin (Real.pi / (T₂ : ℝ)) ∧
      0 < Real.sin (Real.pi / (T₂ : ℝ)) :=
  ⟨sin_pi_div_strictAnti hT₁ hlt, matsubara_gap_pos (by omega)⟩

/-- Strict `T`-monotonicity of the squared Matsubara thermal gap `sin(π / T)²`. -/
theorem matsubara_thermal_gap_sq_strictAnti {T₁ T₂ : ℕ} (hT₁ : 2 ≤ T₁) (hlt : T₁ < T₂) :
    (Real.sin (Real.pi / (T₂ : ℝ))) ^ 2 < (Real.sin (Real.pi / (T₁ : ℝ))) ^ 2 := by
  rcases matsubara_thermal_gap_strictAnti hT₁ hlt with ⟨hgt, hpos2⟩
  nlinarith

/-- **Exact Finite-Temperature Banks–Casher Ceiling Monotonicity (`B60`/`B61`)**:
for all `2 ≤ T₁ < T₂` and every bare mass `m > 0`, lowering temperature (increasing `T` from `T₁`
to `T₂`) strictly raises the free-fermion Matsubara Banks–Casher ceiling
`m / (sin(π / T)² + m²)`. -/
theorem matsubara_thermal_bc_ceiling_strictMono {T₁ T₂ : ℕ} (hT₁ : 2 ≤ T₁) (hlt : T₁ < T₂)
    {m : ℝ} (hm : 0 < m) :
    m / ((Real.sin (Real.pi / (T₁ : ℝ))) ^ 2 + m ^ 2) <
      m / ((Real.sin (Real.pi / (T₂ : ℝ))) ^ 2 + m ^ 2) := by
  have hsq := matsubara_thermal_gap_sq_strictAnti hT₁ hlt
  have hden2 : 0 < (Real.sin (Real.pi / (T₂ : ℝ))) ^ 2 + m ^ 2 :=
    add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hm)
  exact div_lt_div_of_pos_left hm hden2 (by linarith)

/-- Exact continuum-limit upper bound: `sin(π / T) < π / T` for every `T ≥ 2`. -/
theorem matsubara_gap_lt_pi_div_T {T : ℕ} (hT : 2 ≤ T) :
    Real.sin (Real.pi / (T : ℝ)) < Real.pi / (T : ℝ) := by
  have hTpos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast (by omega : 0 < T)
  exact Real.sin_lt (div_pos Real.pi_pos hTpos)

/-- Exact closed-form benchmark Matsubara gaps at `T = 2, 4, 6`. -/
theorem matsubara_gap_exact_T2_T4_T6 :
    Real.sin (Real.pi / 2) = 1 ∧
      Real.sin (Real.pi / 4) = Real.sqrt 2 / 2 ∧
      Real.sin (Real.pi / 6) = 1 / 2 :=
  ⟨Real.sin_pi_div_two, Real.sin_pi_div_four, Real.sin_pi_div_six⟩

end AsymptoticFreedomAndThermalGap

/-! ### 4C. Exact Banks–Casher UV-Subtraction, `ℤ_2`-Torsion Gap-Lifting Suppression, & `ℝP³` Link to `hom_zmod2_zmod3_trivial` -/

section BanksCasherSubtractionAndTorsion

variable {ι : Type*} [Fintype ι]

/-- UV-subtracted spontaneous chiral condensate `Δ⟨ψ̄ψ⟩(m) = bcCondensate m σ - bcCondensate m σ_free`. -/
noncomputable def bcSubtracted (m : ℝ) (σ σ_free : ι → ℝ) : ℝ :=
  bcCondensate m σ - bcCondensate m σ_free

/-- Exact vanishing of UV-subtracted condensate on the free background: `bcSubtracted m σ σ = 0`. -/
theorem bcSubtracted_self (m : ℝ) (σ : ι → ℝ) :
    bcSubtracted m σ σ = 0 :=
  sub_self _

/-- Exact vanishing of UV-subtracted condensate at zero mass. -/
theorem bcSubtracted_zero_mass (σ σ_free : ι → ℝ) :
    bcSubtracted 0 σ σ_free = 0 := by
  simp [bcSubtracted, bcCondensate_zero_mass]

/-- Exact odd mass parity of the UV-subtracted condensate:
`bcSubtracted (-m) σ σ_free = -bcSubtracted m σ σ_free`. -/
theorem bcSubtracted_neg_mass (m : ℝ) (σ σ_free : ι → ℝ) :
    bcSubtracted (-m) σ σ_free = -bcSubtracted m σ σ_free := by
  unfold bcSubtracted
  rw [bcCondensate_neg_mass, bcCondensate_neg_mass]
  ring

/-- **Strict Positivity of UV-Subtracted Spontaneous Condensate under Gap Collapse**:
if every interacting mode satisfies `|σ i| ≤ |σ_free i|` and at least one mode strictly collapses
below the free spectrum (`|σ i₀| < |σ_free i₀|`), then `0 < bcSubtracted m σ σ_free` for every `m > 0`. -/
theorem bcSubtracted_pos_of_gap_collapse {m : ℝ} (hm : 0 < m) (σ σ_free : ι → ℝ)
    (hle : ∀ i, |σ i| ≤ |σ_free i|) (hstrict : ∃ i₀ : ι, |σ i₀| < |σ_free i₀|) :
    0 < bcSubtracted m σ σ_free := by
  unfold bcSubtracted
  exact sub_pos.mpr (bcCondensate_strictAnti_gap_collapse hm σ σ_free hle hstrict)

/-- Weak monotonicity of the UV-subtracted condensate under spectral magnitude comparison. -/
theorem bcSubtracted_antitone_abs {m : ℝ} (hm : 0 < m) (σ₁ σ₂ σ_free : ι → ℝ)
    (hle : ∀ i, |σ₁ i| ≤ |σ₂ i|) :
    bcSubtracted m σ₂ σ_free ≤ bcSubtracted m σ₁ σ_free := by
  unfold bcSubtracted
  linarith [bcCondensate_antitone_abs hm σ₁ σ₂ hle]

/-- **Strict Monotonicity of UV-Subtracted Spontaneous Condensate under Gap Collapse (`B60`/`B61`)**:
for any fixed UV reference spectrum `σ_free` and `m > 0`, if `∀ i, |σ₁ i| ≤ |σ₂ i|` and
`∃ i₀, |σ₁ i₀| < |σ₂ i₀|`, then `bcSubtracted m σ₂ σ_free < bcSubtracted m σ₁ σ_free`. -/
theorem bcSubtracted_strictAnti_gap_collapse {m : ℝ} (hm : 0 < m) (σ₁ σ₂ σ_free : ι → ℝ)
    (hle : ∀ i, |σ₁ i| ≤ |σ₂ i|) (hstrict : ∃ i₀ : ι, |σ₁ i₀| < |σ₂ i₀|) :
    bcSubtracted m σ₂ σ_free < bcSubtracted m σ₁ σ_free := by
  unfold bcSubtracted
  linarith [bcCondensate_strictAnti_gap_collapse hm σ₁ σ₂ hle hstrict]

/-- **Exact UV-Tail Cancellation Identity**:
if `σ` and `σ_free` share identical spectral magnitudes on a UV subset `S_UV : Finset ι`
(`∀ i ∈ S_UV, |σ i| = |σ_free i|`), then `bcSubtracted m σ σ_free` localizes strictly onto the
IR complement `S_UVᶜ`! -/
theorem bcSubtracted_uv_tail_cancel [DecidableEq ι] (m : ℝ) (σ σ_free : ι → ℝ)
    (S_UV : Finset ι) (hUV : ∀ i ∈ S_UV, |σ i| = |σ_free i|) :
    bcSubtracted m σ σ_free =
      (1 / (Fintype.card ι : ℝ)) *
        ∑ i ∈ S_UVᶜ, (m / ((σ i) ^ 2 + m ^ 2) - m / ((σ_free i) ^ 2 + m ^ 2)) := by
  unfold bcSubtracted bcCondensate
  rw [← mul_sub, ← Finset.sum_sub_distrib]
  congr 1
  rw [← Finset.sum_add_sum_compl S_UV]
  have hzero : ∑ i ∈ S_UV, (m / ((σ i) ^ 2 + m ^ 2) - m / ((σ_free i) ^ 2 + m ^ 2)) = 0 := by
    apply Finset.sum_eq_zero
    intro i hi
    have hsq : (σ i) ^ 2 = (σ_free i) ^ 2 := by
      rw [← sq_abs (σ i), ← sq_abs (σ_free i), hUV i hi]
    rw [hsq, sub_self]
  rw [hzero, zero_add]

/-- Single-mode gap-lifting suppression: for `m > 0` and `0 ≤ λ₀ < λ_tw`,
`m / (λ_tw² + m²) < m / (λ₀² + m²)`. -/
theorem bcMode_strictAnti_gap_lift {m lam₀ lam_tw : ℝ}
    (hm : 0 < m) (h0 : 0 ≤ lam₀) (hlift : lam₀ < lam_tw) :
    m / (lam_tw ^ 2 + m ^ 2) < m / (lam₀ ^ 2 + m ^ 2) := by
  have hden0 : 0 < lam₀ ^ 2 + m ^ 2 := add_pos_of_nonneg_of_pos (sq_nonneg _) (sq_pos_of_pos hm)
  have hsq : lam₀ ^ 2 < lam_tw ^ 2 := by nlinarith
  exact div_lt_div_of_pos_left hm hden0 (by linarith)

/-- **Exact Abelian `ℤ_2`-Torsion Gap-Lifting Suppression (`B60`/`B61`)**:
when a `ℤ_2` torsion twist lifts singular values `|σ₀ i| ≤ |σ_tw i|` with strict lifting on at
least one low mode (`∃ i₀, |σ₀ i₀| < |σ_tw i₀|`), BOTH the bare and UV-subtracted Banks–Casher
condensates are strictly suppressed! -/
theorem bcCondensate_z2_torsion_gap_lifting {m : ℝ} (hm : 0 < m) (σ₀ σ_tw σ_free : ι → ℝ)
    (hle : ∀ i, |σ₀ i| ≤ |σ_tw i|) (hlift : ∃ i₀ : ι, |σ₀ i₀| < |σ_tw i₀|) :
    bcCondensate m σ_tw < bcCondensate m σ₀ ∧
      bcSubtracted m σ_tw σ_free < bcSubtracted m σ₀ σ_free :=
  ⟨bcCondensate_strictAnti_gap_collapse hm σ₀ σ_tw hle hlift,
   bcSubtracted_strictAnti_gap_collapse hm σ₀ σ_tw σ_free hle hlift⟩

/-- Constant-spectrum `ℤ_2`-torsion gap-lifting form: for any nonempty finite index set `ι`,
`m > 0`, and `0 ≤ lam₀ < lam_tw`, `bcCondensate m (fun _ => lam_tw) < bcCondensate m (fun _ => lam₀)`. -/
theorem bcCondensate_const_gap_lifting [Nonempty ι] {m lam₀ lam_tw : ℝ}
    (hm : 0 < m) (h0 : 0 ≤ lam₀) (hlift : lam₀ < lam_tw) :
    bcCondensate m (fun _ : ι => lam_tw) < bcCondensate m (fun _ : ι => lam₀) := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  apply bcCondensate_strictAnti_gap_collapse hm
  · intro _
    rw [abs_of_nonneg h0, abs_of_nonneg (lt_of_le_of_lt h0 hlift).le]
    exact hlift.le
  · refine ⟨i₀, ?_⟩
    rw [abs_of_nonneg h0, abs_of_nonneg (lt_of_le_of_lt h0 hlift).le]
    exact hlift

/-- Uniform spectral gap-lift suppression: adding any positive torsion shift `δ > 0` to every
spectral magnitude strictly lowers `bcCondensate` on any nonempty finite volume. -/
theorem bcCondensate_uniform_gap_lift [Nonempty ι] {m δ : ℝ} (hm : 0 < m) (hδ : 0 < δ)
    (σ : ι → ℝ) :
    bcCondensate m (fun i => |σ i| + δ) < bcCondensate m σ := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  apply bcCondensate_strictAnti_gap_collapse hm σ (fun i => |σ i| + δ)
  · intro i
    rw [abs_of_nonneg (add_nonneg (abs_nonneg _) hδ.le)]
    linarith
  · refine ⟨i₀, ?_⟩
    rw [abs_of_nonneg (add_nonneg (abs_nonneg _) hδ.le)]
    linarith

/-- Witness that `H₁(ℝP³; ℤ) = ℤ/2ℤ` admits a nontrivial `ℤ_2` holonomy twist (`id ≠ 0 : ZMod 2 →+ ZMod 2`). -/
theorem zmod2_id_ne_zero : AddMonoidHom.id (ZMod 2) ≠ 0 := by
  intro h
  have h1 := congrArg (fun f : ZMod 2 →+ ZMod 2 => f 1) h
  revert h1
  decide

/-- Witness that `ℤ/2ℤ` admits an explicit nontrivial `U(1)` character sending the non-contractible
`ℝP³` torsion generator `1 : ZMod 2` to `-1 ≠ 1` (`(-1)² = 1`). -/
theorem zmod2_nontrivial_u1_character :
    ∃ χ : ZMod 2 → ℂ,
      χ 0 = 1 ∧ χ 1 = -1 ∧ χ 1 ≠ 1 ∧
        (∀ x y : ZMod 2, χ (x + y) = χ x * χ y) ∧
        (∀ x : ZMod 2, IsUnitMod (χ x)) := by
  refine ⟨fun x => (-1 : ℂ) ^ x.val, ?_, ?_, ?_, ?_, ?_⟩
  · simp
  · have h1 : (1 : ZMod 2).val = 1 := rfl
    simp [h1]
  · dsimp only
    have h1 : (1 : ZMod 2).val = 1 := rfl
    rw [h1, pow_one]
    norm_num
  · intro x y
    dsimp only
    have hmod : ∀ n : ℕ, (-1 : ℂ) ^ (n % 2) = (-1 : ℂ) ^ n := by
      intro n
      have h := Nat.div_add_mod n 2
      conv_rhs => rw [← h]
      rw [pow_add, pow_mul]
      norm_num
    rw [ZMod.val_add, hmod, pow_add]
  · intro x
    exact isUnitMod_pow (by simp [IsUnitMod]) x.val

/-- **Exact `ℝP³` Torsion Selection Rule Bridge to `WolframGauge.hom_zmod2_zmod3_trivial` (`B27`/`B60`/`B61`)**:
on `ℝP³` (`H₁ = ℤ/2ℤ`):
1. Nontrivial `ℤ_2` Abelian / `SU(2)` flat twists exist (`AddMonoidHom.id (ZMod 2) ≠ 0`),
2. EVERY pure `SU(3)` center twist `f : ZMod 2 →+ ZMod 3` vanishes identically
   (`WolframGauge.hom_zmod2_zmod3_trivial`),
3. More generally, for EVERY odd `N` (`Nat.Coprime 2 N`), EVERY `f : ZMod 2 →+ ZMod N` is `0`! -/
theorem rp3_z2_torsion_su3_center_trivial :
    (AddMonoidHom.id (ZMod 2) ≠ 0) ∧
      (∀ f : ZMod 2 →+ ZMod 3, f = 0) ∧
      (∀ N : ℕ, Nat.Coprime 2 N → ∀ f : ZMod 2 →+ ZMod N, f = 0) :=
  ⟨zmod2_id_ne_zero,
   WolframGauge.hom_zmod2_zmod3_trivial,
   fun _ hcop => WolframGauge.hom_zmod_eq_zero_of_coprime hcop⟩

/-- **Exact `ℝP³` Standard Model `ℤ_6`-Center Restriction (`B60`/`B61`)**:
every flat `ℝP³` twist into the Standard Model center `f : ZMod 2 →+ ZMod 6` satisfies
`f 1 = 0 ∨ f 1 = 3` — proving that `ℝP³` `ℤ_2`-torsion twists can ONLY excite the electroweak
`ℤ_2 = {0, 3} ⊂ ℤ_6` subgroup (`ξ_6^3 = (-1, -I₂, I₃)`), NEVER the color `ℤ_3` sector! -/
theorem rp3_z2_torsion_z6_image_electroweak_only (f : ZMod 2 →+ ZMod 6) :
    f 1 = 0 ∨ f 1 = 3 := by
  have h2 : f 1 + f 1 = 0 := by
    rw [← map_add]
    have h11 : (1 : ZMod 2) + 1 = 0 := by decide
    rw [h11, map_zero]
  have hval : f 1 = 0 ∨ f 1 = 1 ∨ f 1 = 2 ∨ f 1 = 3 ∨ f 1 = 4 ∨ f 1 = 5 :=
    (by decide : ∀ x : ZMod 6, x = 0 ∨ x = 1 ∨ x = 2 ∨ x = 3 ∨ x = 4 ∨ x = 5) (f 1)
  rcases hval with h | h | h | h | h | h
  · exact Or.inl h
  · rw [h] at h2; exfalso; revert h2; decide
  · rw [h] at h2; exfalso; revert h2; decide
  · exact Or.inr h
  · rw [h] at h2; exfalso; revert h2; decide
  · rw [h] at h2; exfalso; revert h2; decide

end BanksCasherSubtractionAndTorsion

end Pillar4ScalingStaticPotentialAndBanksCasher

end StandardModelQuotientAndScaling
end WolframGauge
