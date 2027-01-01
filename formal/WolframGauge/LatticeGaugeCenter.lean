import Mathlib.Analysis.Complex.Order
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Complex.Basic
import Mathlib.Data.List.FinRange
import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import WolframGauge.KahlerDiracPairing

/-!
# Universal Lattice Gauge Invariance, `ℤ_N` Center Symmetry, `S¹(T=4)` Fundamental-Fermion Center Breaking, and Multi-Flavor `β₀ = 0` Induced Gauge Positivity (`B44`)

> **STATUS: PROVED** — All universal `U(1)` / `U(N)` / `SU(N)` gauge-invariance, `ℤ_N` center
> symmetry, exact `S¹(T = 4)` fermion-determinant center-breaking, and multi-flavor `N_f`
> Kähler–Dirac positivity/factorization theorems below are proved with zero `sorry`, zero
> `native_decide`, and strictly standard Lean axioms (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Universal `U(1)` & Matrix-Group (`U(N)/SU(N)`) Wilson Plaquette & Closed-Loop Gauge
   Invariance**:
   - Abelian `U(1)` compact lattice plaquette invariance (`u1PlaqAngle_gauge_invariant`,
     `u1OrientedPlaqAngle_gauge_invariant`, `u1WilsonAction_gauge_invariant`,
     `u1ClosedLoopAngle_gauge_invariant`).
   - General unitary matrix-group local gauge link transformation `gaugeLink g U u v = g u * U * (g v)ᴴ`,
     plaquette holonomy `W = U₁ * U₂ * U₃ᴴ * U₄ᴴ`, and arbitrary finite closed-loop path holonomy:
     exact conjugation covariance (`plaqHolonomy_gauge_conjugation`, `closedLoop_gauge_conjugation`),
     trace invariance (`plaqHolonomy_trace_gauge_invariant`, `closedLoop_trace_gauge_invariant`),
     real-part Wilson plaquette action invariance (`wilsonPlaqAction_gauge_invariant`,
     `closedLoop_wilsonAction_gauge_invariant`), and determinant invariance
     (`plaqHolonomy_det_gauge_invariant`, `closedLoop_det_gauge_invariant`).

2. **Universal `ℤ_N` Center Symmetry of Pure `SU(N)` Wilson Action & Polyakov Loop Rotation
   (`B09` / `B10` / `B27`)**:
   - Central scalar matrix `centerMat N ω = ω • 1` lies in `SU(N)` whenever `ω ^ N = 1` and
     `ω * star ω = 1` (`centerMat_det`, `centerMat_unitary`, `centerMat_comm`).
   - Global `ℤ_N` center transformation `centerTransform ω Ut` on temporal slice `t = 0 : ZMod T`
     leaves spatial plaquettes and every timelike plaquette strictly invariant
     (`spatialPlaq_center_invariant`, `timelikePlaq_center_invariant`,
     `timelikeWilsonPlaq_center_invariant`).
   - Temporal Polyakov loop `polyakovLoop Ut v` rotates by exact scalar factor `ω` for all `T ≥ 1`
     (`polyakovLoop_centerTransform`, `polyakovTrace_centerTransform`), leaving `(tr L)^N`
     (`polyakovTrace_pow_N_center_invariant`) and for `N = 3` the `ℤ_3` sector observable
     `Re((tr L)^3)` (`polyakovTrace_cube_re_center_invariant`) strictly center-invariant.

3. **Exact Fundamental-Fermion Determinant Explicit `ℤ_3` & `ℤ_2` Center-Symmetry Breaking on
   `S¹(T = 4)` (`B10` / `B32` / `B35` / `B37`)**:
   - Exact closed-form determinant of the `4 × 4` antiperiodic temporal Kähler–Dirac operator
     `temporalDiracT4 P m` for any unit-modulus Polyakov phase `P` (`P * star P = 1`):
     `det = (P + star P + 16 m⁴ + 16 m² + 2) / 16 = (8 m⁴ + 8 m² + Re P + 1) / 8`
     (`temporalDiracT4_det_formula`, `temporalDiracT4_det_ofReal`,
     `temporalDiracT4_det_sq_formula`).
   - Exact sector evaluations for `P = 1` (`(2 m² + 1)⁴ / 16`), complex `ℤ_3` center phases
     `Re P = -1/2` (`(16 m⁴ + 16 m² + 1)² / 256`, witnessed by explicit primitive cube roots
     `omega3_pos`, `omega3_neg`), and anti-aligned `ℤ_2` phase `P = -1` (`m⁴ (m² + 1)²`).
   - Exact universal strict gaps for ALL `m : ℝ`:
     `temporalDiracT4_z3_gap` (`3 (32 m⁴ + 32 m² + 5) / 256 > 0`),
     `temporalDiracT4_z2_gap` (`(8 m⁴ + 8 m² + 1) / 16 > 0`), and universal real-positive
     dominance `temporalDiracT4_real_positive_strict_max` (`|det(P)|² < |det(1)|²` for every
     unit-modulus `P ≠ 1` and every `m : ℝ`).

4. **Multi-Flavor `N_f` Kähler–Dirac Determinant Factorization & Strict Positivity at Bare
   Coupling `β₀ = 0` (`B45`)**:
   - Strict Hermitian positive-definiteness `chiralSq_posDef` and strictly positive real
     determinant `chiralSq_det_pos` of `Bᴴ B + m² I` for ALL gauge configurations `B` and `m ≠ 0`.
   - Multi-flavor determinant square-factorization `multiflavor_kd_det_factorization` and strict
     positivity `multiflavor_kd_det_pos` via `WolframGauge.KahlerDiracPairing.D4_chiral_det_square_pairing`.
   - Exact chiral gauge invariance `chiralSq_gauge_invariant_det` and
     `multiflavor_effective_action_gauge_invariant`, certifying that the induced zero-bare-coupling
     (`β₀ = 0`) multi-flavor effective action `S_eff[U] = -N_f log det(B(U)ᴴ B(U) + m²)` is
     strictly real, finite, and gauge-invariant for all gauge configurations `U`.
-/

namespace WolframGauge
namespace LatticeGaugeCenter

open Matrix

/-! ## 1. Universal `U(1)` & Matrix-Group (`U(N)/SU(N)`) Wilson Plaquette & Closed-Loop Gauge Invariance -/

section Section1U1

variable {V : Type*}

/-- Endpoint vertex of a finite vertex-list path starting at `u`. -/
def pathEnd : V → List V → V
  | u, [] => u
  | _, v :: rest => pathEnd v rest

/-- Local `U(1)` gauge transformation on real link angles: `θ'(u, v) = θ(u, v) + α(u) - α(v)`. -/
def u1GaugeTransform (α : V → ℝ) (θ : V → V → ℝ) (u v : V) : ℝ :=
  θ u v + α u - α v

/-- Compact `U(1)` plaquette angle around a 4-cycle `(v₀, v₁, v₂, v₃)`:
`θ_p = θ(v₀, v₁) + θ(v₁, v₂) + θ(v₂, v₃) + θ(v₃, v₀)`. -/
def u1PlaqAngle (θ : V → V → ℝ) (v₀ v₁ v₂ v₃ : V) : ℝ :=
  θ v₀ v₁ + θ v₁ v₂ + θ v₂ v₃ + θ v₃ v₀

/-- Oriented lattice-edge `U(1)` plaquette angle
`θ(v₀, v₁) + θ(v₁, v₂) - θ(v₃, v₂) - θ(v₀, v₃)` (two forward edges, two reversed edges). -/
def u1OrientedPlaqAngle (θ : V → V → ℝ) (v₀ v₁ v₂ v₃ : V) : ℝ :=
  θ v₀ v₁ + θ v₁ v₂ - θ v₃ v₂ - θ v₀ v₃

/-- Cumulative `U(1)` phase angle along an arbitrary finite path starting at `u`. -/
def u1PathAngle (θ : V → V → ℝ) : V → List V → ℝ
  | _, [] => 0
  | u, v :: rest => θ u v + u1PathAngle θ v rest

/-- Exact `U(1)` plaquette angle gauge invariance on any 4-cycle `(v₀, v₁, v₂, v₃)`. -/
theorem u1PlaqAngle_gauge_invariant (α : V → ℝ) (θ : V → V → ℝ) (v₀ v₁ v₂ v₃ : V) :
    u1PlaqAngle (u1GaugeTransform α θ) v₀ v₁ v₂ v₃ = u1PlaqAngle θ v₀ v₁ v₂ v₃ := by
  unfold u1PlaqAngle u1GaugeTransform
  ring

/-- Exact `U(1)` oriented-plaquette angle gauge invariance on any 4-plaquette `(v₀, v₁, v₂, v₃)`. -/
theorem u1OrientedPlaqAngle_gauge_invariant (α : V → ℝ) (θ : V → V → ℝ) (v₀ v₁ v₂ v₃ : V) :
    u1OrientedPlaqAngle (u1GaugeTransform α θ) v₀ v₁ v₂ v₃ =
      u1OrientedPlaqAngle θ v₀ v₁ v₂ v₃ := by
  unfold u1OrientedPlaqAngle u1GaugeTransform
  ring

/-- Exact `U(1)` Wilson cosine plaquette action and complex holonomy phase gauge invariance:
`cos θ_p' = cos θ_p` and `exp(i θ_p') = exp(i θ_p)`. -/
theorem u1WilsonAction_gauge_invariant (α : V → ℝ) (θ : V → V → ℝ) (v₀ v₁ v₂ v₃ : V) :
    Real.cos (u1PlaqAngle (u1GaugeTransform α θ) v₀ v₁ v₂ v₃) =
        Real.cos (u1PlaqAngle θ v₀ v₁ v₂ v₃) ∧
      Complex.exp (Complex.I * (u1PlaqAngle (u1GaugeTransform α θ) v₀ v₁ v₂ v₃ : ℂ)) =
        Complex.exp (Complex.I * (u1PlaqAngle θ v₀ v₁ v₂ v₃ : ℂ)) := by
  rw [u1PlaqAngle_gauge_invariant]
  exact ⟨rfl, rfl⟩

/-- `U(1)` path angle transforms strictly by endpoint gauge difference `α(u) - α(end)`. -/
theorem u1PathAngle_gauge_transform (α : V → ℝ) (θ : V → V → ℝ) (u : V) (vs : List V) :
    u1PathAngle (u1GaugeTransform α θ) u vs =
      u1PathAngle θ u vs + α u - α (pathEnd u vs) := by
  induction vs generalizing u with
  | nil =>
    simp [u1PathAngle, pathEnd]
  | cons v rest ih =>
    simp only [u1PathAngle, pathEnd, u1GaugeTransform, ih v]
    ring

/-- Exact `U(1)` closed-loop angle invariance for any finite closed loop (`pathEnd u vs = u`). -/
theorem u1ClosedLoopAngle_gauge_invariant (α : V → ℝ) (θ : V → V → ℝ)
    (u : V) (vs : List V) (hclosed : pathEnd u vs = u) :
    u1PathAngle (u1GaugeTransform α θ) u vs = u1PathAngle θ u vs := by
  rw [u1PathAngle_gauge_transform, hclosed]
  ring

end Section1U1

section Section1MatrixGroup

variable {R : Type*} [CommRing R] [StarRing R]
variable {ι : Type*} [Fintype ι] [DecidableEq ι]
variable {V : Type*}

/-- Unitary matrix predicate `Uᴴ * U = 1 ∧ U * Uᴴ = 1` over any commutative star ring `R`
(specializing to `U(N)` / `SU(N)` over `ℂ`). -/
def IsUnitary (U : Matrix ι ι R) : Prop :=
  Uᴴ * U = 1 ∧ U * Uᴴ = 1

theorem isUnitary_one : IsUnitary (1 : Matrix ι ι R) := by
  simp [IsUnitary]

theorem isUnitary_conjTranspose {U : Matrix ι ι R} (hU : IsUnitary U) : IsUnitary Uᴴ :=
  ⟨by simpa using hU.2, by simpa using hU.1⟩

theorem isUnitary_mul {U W : Matrix ι ι R} (hU : IsUnitary U) (hW : IsUnitary W) :
    IsUnitary (U * W) := by
  constructor
  · calc
      (U * W)ᴴ * (U * W) = Wᴴ * (Uᴴ * U) * W := by
        simp [Matrix.conjTranspose_mul, Matrix.mul_assoc]
      _ = Wᴴ * W := by rw [hU.1, Matrix.mul_one]
      _ = 1 := hW.1
  · calc
      (U * W) * (U * W)ᴴ = U * (W * Wᴴ) * Uᴴ := by
        simp [Matrix.conjTranspose_mul, Matrix.mul_assoc]
      _ = U * Uᴴ := by rw [hW.2, Matrix.mul_one]
      _ = 1 := hU.2

theorem isUnitary_det_mul_conjTranspose {U : Matrix ι ι R} (hU : IsUnitary U) :
    U.det * Uᴴ.det = 1 := by
  rw [← Matrix.det_mul, hU.2, Matrix.det_one]

/-- Local matrix-group gauge transformation on a directed link `(u → v)`:
`U'(u, v) = g(u) * U(u, v) * g(v)ᴴ` (where `g(v)ᴴ = g(v)⁻¹` for unitary `g(v)`). -/
def gaugeLink (g : V → Matrix ι ι R) (U : Matrix ι ι R) (u v : V) : Matrix ι ι R :=
  g u * U * (g v)ᴴ

/-- Oriented 4-link lattice Wilson plaquette holonomy `W = U₁ * U₂ * U₃ᴴ * U₄ᴴ` around
`(v₀ → v₁ → v₂ ← v₃ ← v₀)` where `U₁ : v₀→v₁`, `U₂ : v₁→v₂`, `U₃ : v₃→v₂`, `U₄ : v₀→v₃`. -/
def plaqHolonomy (U₁ U₂ U₃ U₄ : Matrix ι ι R) : Matrix ι ι R :=
  U₁ * U₂ * U₃ᴴ * U₄ᴴ

/-- Ordered matrix path holonomy along an arbitrary finite sequence of vertices starting at `u`. -/
def pathHolonomy (U : V → V → Matrix ι ι R) : V → List V → Matrix ι ι R
  | _, [] => 1
  | u, v :: rest => U u v * pathHolonomy U v rest

/-- Exact basepoint conjugation covariance of the 4-link Wilson plaquette holonomy under
local unitary gauge transformations: `W' = g(v₀) * W * g(v₀)ᴴ`. -/
theorem plaqHolonomy_gauge_conjugation (g : V → Matrix ι ι R)
    (U₁ U₂ U₃ U₄ : Matrix ι ι R) (v₀ v₁ v₂ v₃ : V)
    (hg₁ : IsUnitary (g v₁)) (hg₂ : IsUnitary (g v₂)) (hg₃ : IsUnitary (g v₃)) :
    plaqHolonomy (gaugeLink g U₁ v₀ v₁) (gaugeLink g U₂ v₁ v₂)
        (gaugeLink g U₃ v₃ v₂) (gaugeLink g U₄ v₀ v₃) =
      g v₀ * plaqHolonomy U₁ U₂ U₃ U₄ * (g v₀)ᴴ := by
  unfold plaqHolonomy gaugeLink
  calc
    g v₀ * U₁ * (g v₁)ᴴ * (g v₁ * U₂ * (g v₂)ᴴ) *
        (g v₃ * U₃ * (g v₂)ᴴ)ᴴ * (g v₀ * U₄ * (g v₃)ᴴ)ᴴ
        = g v₀ * U₁ * ((g v₁)ᴴ * g v₁) * U₂ * ((g v₂)ᴴ * g v₂) * U₃ᴴ *
            ((g v₃)ᴴ * g v₃) * U₄ᴴ * (g v₀)ᴴ := by
          simp [Matrix.conjTranspose_mul, Matrix.mul_assoc]
    _ = g v₀ * U₁ * 1 * U₂ * 1 * U₃ᴴ * 1 * U₄ᴴ * (g v₀)ᴴ := by
          rw [hg₁.1, hg₂.1, hg₃.1]
    _ = g v₀ * (U₁ * U₂ * U₃ᴴ * U₄ᴴ) * (g v₀)ᴴ := by
          simp [Matrix.mul_assoc]

/-- Exact trace invariance of the 4-link matrix Wilson plaquette holonomy under local unitary
gauge transformations. -/
theorem plaqHolonomy_trace_gauge_invariant (g : V → Matrix ι ι R)
    (U₁ U₂ U₃ U₄ : Matrix ι ι R) (v₀ v₁ v₂ v₃ : V)
    (hg₀ : IsUnitary (g v₀)) (hg₁ : IsUnitary (g v₁))
    (hg₂ : IsUnitary (g v₂)) (hg₃ : IsUnitary (g v₃)) :
    (plaqHolonomy (gaugeLink g U₁ v₀ v₁) (gaugeLink g U₂ v₁ v₂)
        (gaugeLink g U₃ v₃ v₂) (gaugeLink g U₄ v₀ v₃)).trace =
      (plaqHolonomy U₁ U₂ U₃ U₄).trace := by
  rw [plaqHolonomy_gauge_conjugation g U₁ U₂ U₃ U₄ v₀ v₁ v₂ v₃ hg₁ hg₂ hg₃]
  rw [Matrix.trace_mul_comm (g v₀ * plaqHolonomy U₁ U₂ U₃ U₄) (g v₀)ᴴ]
  rw [← Matrix.mul_assoc, hg₀.1, Matrix.one_mul]

/-- Exact determinant invariance of the 4-link matrix Wilson plaquette holonomy under local
unitary gauge transformations. -/
theorem plaqHolonomy_det_gauge_invariant (g : V → Matrix ι ι R)
    (U₁ U₂ U₃ U₄ : Matrix ι ι R) (v₀ v₁ v₂ v₃ : V)
    (hg₀ : IsUnitary (g v₀)) (hg₁ : IsUnitary (g v₁))
    (hg₂ : IsUnitary (g v₂)) (hg₃ : IsUnitary (g v₃)) :
    (plaqHolonomy (gaugeLink g U₁ v₀ v₁) (gaugeLink g U₂ v₁ v₂)
        (gaugeLink g U₃ v₃ v₂) (gaugeLink g U₄ v₀ v₃)).det =
      (plaqHolonomy U₁ U₂ U₃ U₄).det := by
  rw [plaqHolonomy_gauge_conjugation g U₁ U₂ U₃ U₄ v₀ v₁ v₂ v₃ hg₁ hg₂ hg₃]
  rw [Matrix.det_mul, Matrix.det_mul]
  have hdet : (g v₀).det * (g v₀)ᴴ.det = 1 := isUnitary_det_mul_conjTranspose hg₀
  calc
    (g v₀).det * (plaqHolonomy U₁ U₂ U₃ U₄).det * (g v₀)ᴴ.det
        = ((g v₀).det * (g v₀)ᴴ.det) * (plaqHolonomy U₁ U₂ U₃ U₄).det := by ring
    _ = (plaqHolonomy U₁ U₂ U₃ U₄).det := by rw [hdet, one_mul]

/-- Exact real-part Wilson plaquette action gauge invariance over `ℂ`:
`Re Tr(1 - W') = Re Tr(1 - W)` for arbitrary unitary gauge transformations on `Matrix ι ι ℂ`. -/
theorem wilsonPlaqAction_gauge_invariant (g : V → Matrix ι ι ℂ)
    (U₁ U₂ U₃ U₄ : Matrix ι ι ℂ) (v₀ v₁ v₂ v₃ : V)
    (hg₀ : IsUnitary (g v₀)) (hg₁ : IsUnitary (g v₁))
    (hg₂ : IsUnitary (g v₂)) (hg₃ : IsUnitary (g v₃)) :
    ((1 - plaqHolonomy (gaugeLink g U₁ v₀ v₁) (gaugeLink g U₂ v₁ v₂)
        (gaugeLink g U₃ v₃ v₂) (gaugeLink g U₄ v₀ v₃)).trace).re =
      ((1 - plaqHolonomy U₁ U₂ U₃ U₄).trace).re := by
  simp only [Matrix.trace_sub,
    plaqHolonomy_trace_gauge_invariant g U₁ U₂ U₃ U₄ v₀ v₁ v₂ v₃ hg₀ hg₁ hg₂ hg₃]

/-- Endpoint gauge covariance of an arbitrary finite matrix path product under unitary site
gauge transformations `g : V → U(N)`. -/
theorem pathHolonomy_gauge_covariant (g : V → Matrix ι ι R) (hg : ∀ v, IsUnitary (g v))
    (U : V → V → Matrix ι ι R) (u : V) (vs : List V) :
    pathHolonomy (fun a b => gaugeLink g (U a b) a b) u vs =
      g u * pathHolonomy U u vs * (g (pathEnd u vs))ᴴ := by
  induction vs generalizing u with
  | nil =>
    simp [pathHolonomy, pathEnd, (hg u).2]
  | cons v rest ih =>
    simp only [pathHolonomy, pathEnd]
    rw [ih v]
    simp only [gaugeLink]
    calc
      g u * U u v * (g v)ᴴ * (g v * pathHolonomy U v rest * (g (pathEnd v rest))ᴴ)
          = g u * U u v * ((g v)ᴴ * g v) * pathHolonomy U v rest * (g (pathEnd v rest))ᴴ := by
            simp [Matrix.mul_assoc]
      _ = g u * U u v * 1 * pathHolonomy U v rest * (g (pathEnd v rest))ᴴ := by
            rw [(hg v).1]
      _ = g u * (U u v * pathHolonomy U v rest) * (g (pathEnd v rest))ᴴ := by
            simp [Matrix.mul_assoc]

/-- Basepoint conjugation covariance for any finite closed Wilson loop (`pathEnd u vs = u`). -/
theorem closedLoop_gauge_conjugation (g : V → Matrix ι ι R) (hg : ∀ v, IsUnitary (g v))
    (U : V → V → Matrix ι ι R) (u : V) (vs : List V) (hclosed : pathEnd u vs = u) :
    pathHolonomy (fun a b => gaugeLink g (U a b) a b) u vs =
      g u * pathHolonomy U u vs * (g u)ᴴ := by
  rw [pathHolonomy_gauge_covariant g hg U u vs, hclosed]

/-- Exact trace gauge invariance for any finite closed matrix Wilson loop. -/
theorem closedLoop_trace_gauge_invariant (g : V → Matrix ι ι R) (hg : ∀ v, IsUnitary (g v))
    (U : V → V → Matrix ι ι R) (u : V) (vs : List V) (hclosed : pathEnd u vs = u) :
    (pathHolonomy (fun a b => gaugeLink g (U a b) a b) u vs).trace =
      (pathHolonomy U u vs).trace := by
  rw [closedLoop_gauge_conjugation g hg U u vs hclosed]
  rw [Matrix.trace_mul_comm (g u * pathHolonomy U u vs) (g u)ᴴ]
  rw [← Matrix.mul_assoc, (hg u).1, Matrix.one_mul]

/-- Exact determinant gauge invariance for any finite closed matrix Wilson loop. -/
theorem closedLoop_det_gauge_invariant (g : V → Matrix ι ι R) (hg : ∀ v, IsUnitary (g v))
    (U : V → V → Matrix ι ι R) (u : V) (vs : List V) (hclosed : pathEnd u vs = u) :
    (pathHolonomy (fun a b => gaugeLink g (U a b) a b) u vs).det =
      (pathHolonomy U u vs).det := by
  rw [closedLoop_gauge_conjugation g hg U u vs hclosed]
  rw [Matrix.det_mul, Matrix.det_mul]
  have hdet : (g u).det * (g u)ᴴ.det = 1 := isUnitary_det_mul_conjTranspose (hg u)
  calc
    (g u).det * (pathHolonomy U u vs).det * (g u)ᴴ.det
        = ((g u).det * (g u)ᴴ.det) * (pathHolonomy U u vs).det := by ring
    _ = (pathHolonomy U u vs).det := by rw [hdet, one_mul]

/-- Exact real-part Wilson loop action gauge invariance over `ℂ` for any finite closed loop. -/
theorem closedLoop_wilsonAction_gauge_invariant (g : V → Matrix ι ι ℂ) (hg : ∀ v, IsUnitary (g v))
    (U : V → V → Matrix ι ι ℂ) (u : V) (vs : List V) (hclosed : pathEnd u vs = u) :
    ((1 - pathHolonomy (fun a b => gaugeLink g (U a b) a b) u vs).trace).re =
      ((1 - pathHolonomy U u vs).trace).re := by
  simp only [Matrix.trace_sub, closedLoop_trace_gauge_invariant g hg U u vs hclosed]

end Section1MatrixGroup

/-! ## 2. Universal `ℤ_N` Center Symmetry of Pure `SU(N)` Wilson Action & Polyakov Loop Rotation (`B09` / `B10` / `B27`) -/

section Section2CenterSymmetry

variable {V : Type*}

/-- Central scalar matrix `z = ω • I_N` in `SU(N)` for an `N`-th root of unity `ω`. -/
def centerMat (N : ℕ) (ω : ℂ) : Matrix (Fin N) (Fin N) ℂ :=
  ω • (1 : Matrix (Fin N) (Fin N) ℂ)

/-- `det(ω • I_N) = 1` whenever `ω ^ N = 1` (confirming `centerMat N ω ∈ SL(N, ℂ)`). -/
theorem centerMat_det (N : ℕ) (ω : ℂ) (hω : ω ^ N = 1) :
    (centerMat N ω).det = 1 := by
  simp [centerMat, hω]

/-- `centerMat N ω` is unitary (`(ω • I_N)ᴴ * (ω • I_N) = 1` and `(ω • I_N) * (ω • I_N)ᴴ = 1`)
whenever `ω * star ω = 1`, hence `centerMat N ω ∈ SU(N)` together with `centerMat_det`. -/
theorem centerMat_unitary (N : ℕ) (ω : ℂ) (hω : ω * star ω = 1) :
    IsUnitary (centerMat N ω) := by
  have hωc : ω * (starRingEnd ℂ) ω = 1 := by simpa [Complex.star_def] using hω
  have hωc' : (starRingEnd ℂ) ω * ω = 1 := by simpa [mul_comm] using hωc
  constructor
  · simp [centerMat, Matrix.conjTranspose_smul, smul_smul, hωc]
  · simp [centerMat, Matrix.conjTranspose_smul, smul_smul, hωc']

/-- `centerMat N ω` commutes with every `N × N` matrix (lies in the center `Z(SU(N)) ≅ ℤ_N`). -/
theorem centerMat_comm (N : ℕ) (ω : ℂ) (A : Matrix (Fin N) (Fin N) ℂ) :
    centerMat N ω * A = A * centerMat N ω := by
  simp [centerMat]

/-- Global `ℤ_N` center transformation acting on temporal links `Ut : V → ZMod T → M_N(ℂ)`:
multiplies every temporal link on the distinguished time slice `t = 0` by `centerMat N ω` and
leaves all `t ≠ 0` temporal links (and all spatial links `Us`) untouched. -/
noncomputable def centerTransform {N T : ℕ} (ω : ℂ)
    (Ut : V → ZMod T → Matrix (Fin N) (Fin N) ℂ) :
    V → ZMod T → Matrix (Fin N) (Fin N) ℂ :=
  fun v t => if t = 0 then centerMat N ω * Ut v t else Ut v t

/-- Full pure `SU(N)` lattice gauge configuration `(Us, Ut)` on spatial vertices `V` and
periodic Euclidean time slices `ZMod T`. -/
structure LatticeGaugeConfig (V : Type*) (N T : ℕ) where
  Us : V → V → ZMod T → Matrix (Fin N) (Fin N) ℂ
  Ut : V → ZMod T → Matrix (Fin N) (Fin N) ℂ

/-- Global `ℤ_N` center action on a full lattice gauge configuration `(Us, Ut)`: leaves all
spatial links `Us` unchanged and applies `centerTransform ω` to temporal links `Ut`. -/
noncomputable def centerAction {N T : ℕ} (ω : ℂ) (cfg : LatticeGaugeConfig V N T) :
    LatticeGaugeConfig V N T where
  Us := cfg.Us
  Ut := centerTransform ω cfg.Ut

/-- Spatial Wilson plaquette at time slice `t : ZMod T`. -/
noncomputable def spatialPlaq {N T : ℕ}
    (Us : V → V → ZMod T → Matrix (Fin N) (Fin N) ℂ)
    (v₀ v₁ v₂ v₃ : V) (t : ZMod T) : Matrix (Fin N) (Fin N) ℂ :=
  plaqHolonomy (Us v₀ v₁ t) (Us v₁ v₂ t) (Us v₃ v₂ t) (Us v₀ v₃ t)

/-- Timelike Wilson plaquette on spatial edge `(u, v)` at time slice `t : ZMod T`:
`W_{u,v;t} = U_s(u, v, t) * U_t(v, t) * U_s(u, v, t + 1)ᴴ * U_t(u, t)ᴴ`. -/
noncomputable def timelikePlaq {N T : ℕ}
    (Us : V → V → ZMod T → Matrix (Fin N) (Fin N) ℂ)
    (Ut : V → ZMod T → Matrix (Fin N) (Fin N) ℂ)
    (u v : V) (t : ZMod T) : Matrix (Fin N) (Fin N) ℂ :=
  Us u v t * Ut v t * (Us u v (t + 1))ᴴ * (Ut u t)ᴴ

/-- Spatial plaquettes are strictly invariant under the global `ℤ_N` center action
`(Us, Ut) ↦ (Us, centerTransform ω Ut)` (since spatial links `Us` are untouched). -/
theorem spatialPlaq_center_invariant {N T : ℕ} (ω : ℂ) (cfg : LatticeGaugeConfig V N T)
    (v₀ v₁ v₂ v₃ : V) (t : ZMod T) :
    spatialPlaq (centerAction ω cfg).Us v₀ v₁ v₂ v₃ t =
      spatialPlaq cfg.Us v₀ v₁ v₂ v₃ t :=
  rfl

/-- Universal timelike plaquette invariance under global `ℤ_N` center transformation (`B09`/`B10`):
for EVERY spatial edge `(u, v)` and EVERY time slice `t : ZMod T`, `ω` and `star ω` cancel
identically on `t = 0` (`ω * star ω = 1`) and links are unchanged for `t ≠ 0`. -/
theorem timelikePlaq_center_invariant {N T : ℕ} (ω : ℂ) (hω : ω * star ω = 1)
    (Us : V → V → ZMod T → Matrix (Fin N) (Fin N) ℂ)
    (Ut : V → ZMod T → Matrix (Fin N) (Fin N) ℂ)
    (u v : V) (t : ZMod T) :
    timelikePlaq Us (centerTransform ω Ut) u v t = timelikePlaq Us Ut u v t := by
  unfold timelikePlaq centerTransform
  by_cases ht : t = 0
  · subst ht
    simp only [ite_true, centerMat, Matrix.smul_mul, Matrix.one_mul,
      Matrix.conjTranspose_smul, Matrix.mul_smul, smul_smul]
    rw [mul_comm (star ω) ω, hω, one_smul]
  · simp [ht]

/-- Universal invariance of every timelike Wilson plaquette action `Re Tr(1 - W_{u,v;t})`
under global `ℤ_N` center transformation. -/
theorem timelikeWilsonPlaq_center_invariant {N T : ℕ} (ω : ℂ) (hω : ω * star ω = 1)
    (Us : V → V → ZMod T → Matrix (Fin N) (Fin N) ℂ)
    (Ut : V → ZMod T → Matrix (Fin N) (Fin N) ℂ)
    (u v : V) (t : ZMod T) :
    ((1 - timelikePlaq Us (centerTransform ω Ut) u v t).trace).re =
      ((1 - timelikePlaq Us Ut u v t).trace).re := by
  rw [timelikePlaq_center_invariant ω hω Us Ut u v t]

/-- Full-configuration timelike plaquette invariance under `centerAction ω`. -/
theorem timelikePlaq_centerAction_invariant {N T : ℕ} (ω : ℂ) (hω : ω * star ω = 1)
    (cfg : LatticeGaugeConfig V N T) (u v : V) (t : ZMod T) :
    timelikePlaq (centerAction ω cfg).Us (centerAction ω cfg).Ut u v t =
      timelikePlaq cfg.Us cfg.Ut u v t :=
  timelikePlaq_center_invariant ω hω cfg.Us cfg.Ut u v t

/-- Temporal Polyakov loop winding around the compact Euclidean time circle `S¹(T)` at spatial
site `v`: `L(v) = ∏_{k=0}^{T-1} U_t(v, k)`. -/
noncomputable def polyakovLoop {N T : ℕ}
    (Ut : V → ZMod T → Matrix (Fin N) (Fin N) ℂ) (v : V) : Matrix (Fin N) (Fin N) ℂ :=
  (List.finRange T).foldl (fun acc k => acc * Ut v (k.val : ZMod T)) 1

/-- Left-multiplication scalar linearity of matrix `List.foldl` products. -/
private theorem foldl_mul_smul {α : Type*} {N : ℕ} (l : List α)
    (f : α → Matrix (Fin N) (Fin N) ℂ) (ω : ℂ) (init : Matrix (Fin N) (Fin N) ℂ) :
    l.foldl (fun acc x => acc * f x) (ω • init) =
      ω • l.foldl (fun acc x => acc * f x) init := by
  induction l generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons, Matrix.smul_mul]
    exact ih (init * f x)

/-- Congruence for `List.foldl` when two link functions agree on every element of the list. -/
private theorem foldl_mul_congr {α : Type*} {N : ℕ} (l : List α)
    (f g : α → Matrix (Fin N) (Fin N) ℂ) (init : Matrix (Fin N) (Fin N) ℂ)
    (h : ∀ x ∈ l, f x = g x) :
    l.foldl (fun acc x => acc * f x) init = l.foldl (fun acc x => acc * g x) init := by
  induction l generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [h x (List.mem_cons_self ..)]
    exact ih (init * g x) (fun y hy => h y (List.mem_cons_of_mem x hy))

/-- Exact Polyakov loop center rotation (`B09` / `B10` / `B27`): for any temporal extent `T ≥ 1`
(`[NeZero T]`), the global `ℤ_N` center transformation rotates `polyakovLoop Ut v` by exact
scalar factor `ω`. -/
theorem polyakovLoop_centerTransform {N T : ℕ} [NeZero T] (ω : ℂ)
    (Ut : V → ZMod T → Matrix (Fin N) (Fin N) ℂ) (v : V) :
    polyakovLoop (centerTransform ω Ut) v = ω • polyakovLoop Ut v := by
  cases T with
  | zero => exact (NeZero.ne 0 rfl).elim
  | succ n =>
    unfold polyakovLoop
    rw [List.finRange_succ, List.foldl_cons, List.foldl_cons]
    have h0 : centerTransform ω Ut v ((0 : Fin (n + 1)).val : ZMod (n + 1)) =
        ω • Ut v ((0 : Fin (n + 1)).val : ZMod (n + 1)) := by
      simp [centerTransform, centerMat]
    rw [h0, Matrix.mul_smul]
    have hrest :
        ∀ k ∈ (List.finRange n).map Fin.succ,
          centerTransform ω Ut v (k.val : ZMod (n + 1)) = Ut v (k.val : ZMod (n + 1)) := by
      intro k hk
      rcases List.mem_map.mp hk with ⟨j, _, rfl⟩
      have hne : ((j.succ).val : ZMod (n + 1)) ≠ 0 := by
        intro hzero
        have hdvd : (n + 1) ∣ (j.succ).val := (ZMod.natCast_eq_zero_iff _ _).mp hzero
        have hpos : 0 < (j.succ).val := Nat.succ_pos j.val
        have hlt : (j.succ).val < n + 1 := j.succ.isLt
        have hzero_val : (j.succ).val = 0 := Nat.eq_zero_of_dvd_of_lt hdvd hlt
        omega
      simp only [centerTransform, hne, ite_false]
    rw [foldl_mul_congr _ _ _ _ hrest]
    exact foldl_mul_smul _ _ ω _

/-- Exact Polyakov loop trace center rotation: `Tr L'(v) = ω * Tr L(v)`. -/
theorem polyakovTrace_centerTransform {N T : ℕ} [NeZero T] (ω : ℂ)
    (Ut : V → ZMod T → Matrix (Fin N) (Fin N) ℂ) (v : V) :
    (polyakovLoop (centerTransform ω Ut) v).trace = ω * (polyakovLoop Ut v).trace := by
  rw [polyakovLoop_centerTransform, Matrix.trace_smul, smul_eq_mul]

/-- Universal `ℤ_N` center invariance of the `N`-th power of the Polyakov loop trace:
`(Tr L'(v))^N = (Tr L(v))^N` whenever `ω ^ N = 1`. -/
theorem polyakovTrace_pow_N_center_invariant {N T : ℕ} [NeZero T] (ω : ℂ) (hω : ω ^ N = 1)
    (Ut : V → ZMod T → Matrix (Fin N) (Fin N) ℂ) (v : V) :
    ((polyakovLoop (centerTransform ω Ut) v).trace) ^ N =
      ((polyakovLoop Ut v).trace) ^ N := by
  rw [polyakovTrace_centerTransform, mul_pow, hω, one_mul]

/-- `SU(3)` specialization (`N = 3`): exact `ℤ_3` center invariance of the sector order parameter
`Re((Tr L)^3)` (proportional to `|Tr L|^3 cos(3 arg L)`), certifying our `B09`/`B10`/`B27`
`cos(3 arg L)` deconfinement diagnostic. -/
theorem polyakovTrace_cube_re_center_invariant {T : ℕ} [NeZero T] (ω : ℂ) (hω : ω ^ 3 = 1)
    (Ut : V → ZMod T → Matrix (Fin 3) (Fin 3) ℂ) (v : V) :
    (((polyakovLoop (centerTransform ω Ut) v).trace) ^ 3).re =
      (((polyakovLoop Ut v).trace) ^ 3).re :=
  congrArg Complex.re (polyakovTrace_pow_N_center_invariant ω hω Ut v)

end Section2CenterSymmetry

/-! ## 3. Exact Fundamental-Fermion Determinant Explicit `ℤ_3` & `ℤ_2` Center-Symmetry Breaking on `S¹(T = 4)` (`B10` / `B32` / `B35` / `B37`) -/

section Section3TemporalDiracT4

/-- Exact `4 × 4` antiperiodic temporal Kähler–Dirac operator on `S¹(T = 4)` with hopping `1/2`,
antiperiodic boundary sign `-1` on `(3 → 0)`, and Polyakov loop phase `P` concentrated on link
`(0 → 1)` (inverse `star P` on `(1 → 0)`). -/
noncomputable def temporalDiracT4 (P : ℂ) (m : ℝ) : Matrix (Fin 4) (Fin 4) ℂ :=
  !![(m : ℂ),              (1 / 2 : ℂ) * P, 0,             (1 / 2 : ℂ);
     -(1 / 2 : ℂ) * star P, (m : ℂ),        (1 / 2 : ℂ),   0;
     0,                    -(1 / 2 : ℂ),    (m : ℂ),       (1 / 2 : ℂ);
     -(1 / 2 : ℂ),         0,              -(1 / 2 : ℂ),   (m : ℂ)]

/-- Exact polynomial determinant expansion of `temporalDiracT4 P m` for arbitrary `P : ℂ`. -/
theorem temporalDiracT4_det_general (P : ℂ) (m : ℝ) :
    (temporalDiracT4 P m).det =
      (P + star P + 16 * (m : ℂ) ^ 4 + 12 * (m : ℂ) ^ 2 +
        4 * (P * star P) * (m : ℂ) ^ 2 + P * star P + 1) / 16 := by
  unfold temporalDiracT4
  rw [Matrix.det_succ_row_zero]
  simp [Fin.sum_univ_four, Matrix.det_fin_three, Fin.succAbove]
  ring

/-- Exact closed-form determinant formula for `temporalDiracT4 P m` for any unit-modulus
Polyakov phase `P` (`P * star P = 1`):
`det(D_t(P, m)) = (P + star P + 16 m⁴ + 16 m² + 2) / 16`. -/
theorem temporalDiracT4_det_formula (P : ℂ) (m : ℝ) (hP : P * star P = 1) :
    (temporalDiracT4 P m).det =
      (P + star P + 16 * (m : ℂ) ^ 4 + 16 * (m : ℂ) ^ 2 + 2) / 16 := by
  rw [temporalDiracT4_det_general, hP]
  ring

/-- Exact real-cast closed-form determinant formula for unit-modulus `P` (`P * star P = 1`):
`det(D_t(P, m)) = ((8 m⁴ + 8 m² + P.re + 1) / 8 : ℝ)`. -/
theorem temporalDiracT4_det_ofReal (P : ℂ) (m : ℝ) (hP : P * star P = 1) :
    (temporalDiracT4 P m).det = (((8 * m ^ 4 + 8 * m ^ 2 + P.re + 1) / 8 : ℝ) : ℂ) := by
  rw [temporalDiracT4_det_formula P m hP]
  have hsum : P + star P = ((2 * P.re : ℝ) : ℂ) := by
    have hc := Complex.add_conj P
    simpa [Complex.star_def, mul_comm] using hc
  rw [hsum]
  push_cast
  ring

/-- Exact squared-modulus formula `|det(D_t(P, m))|² = (8 m⁴ + 8 m² + Re P + 1)² / 64` for every
unit-modulus Polyakov phase `P` (`P * star P = 1`) and every real mass `m : ℝ`. -/
theorem temporalDiracT4_det_sq_formula (P : ℂ) (m : ℝ) (hP : P * star P = 1) :
    Complex.normSq (temporalDiracT4 P m).det =
      (8 * m ^ 4 + 8 * m ^ 2 + P.re + 1) ^ 2 / 64 := by
  rw [temporalDiracT4_det_ofReal P m hP, Complex.normSq_ofReal]
  ring

/-- Exact real-positive Polyakov sector (`P = 1`):
`|det(D_t(1, m))|² = (2 m² + 1)⁴ / 16`. -/
theorem temporalDiracT4_det_sq_one (m : ℝ) :
    Complex.normSq (temporalDiracT4 1 m).det = (2 * m ^ 2 + 1) ^ 4 / 16 := by
  have h1 : (1 : ℂ) * star (1 : ℂ) = 1 := by simp
  rw [temporalDiracT4_det_sq_formula 1 m h1]
  simp only [Complex.one_re]
  ring

/-- Exact complex `ℤ_3` center sectors (`P * star P = 1` and `Re P = -1/2`, satisfied by
`ω₃ = -1/2 ± (√3 / 2) i`): `|det(D_t(P, m))|² = (16 m⁴ + 16 m² + 1)² / 256`. -/
theorem temporalDiracT4_det_sq_z3 (P : ℂ) (m : ℝ)
    (hP : P * star P = 1) (hre : P.re = -(1 / 2 : ℝ)) :
    Complex.normSq (temporalDiracT4 P m).det =
      (16 * m ^ 4 + 16 * m ^ 2 + 1) ^ 2 / 256 := by
  rw [temporalDiracT4_det_sq_formula P m hP, hre]
  ring

/-- Exact anti-aligned `ℤ_2` Polyakov sector (`P = -1`):
`|det(D_t(-1, m))|² = m⁴ (m² + 1)²`. -/
theorem temporalDiracT4_det_sq_neg_one (m : ℝ) :
    Complex.normSq (temporalDiracT4 (-1) m).det = m ^ 4 * (m ^ 2 + 1) ^ 2 := by
  have hm1 : (-1 : ℂ) * star (-1 : ℂ) = 1 := by simp
  rw [temporalDiracT4_det_sq_formula (-1) m hm1]
  simp only [Complex.neg_re, Complex.one_re]
  ring

/-- Explicit witness of the upper-half-plane primitive cube root of unity
`ω₃ = -1/2 + (√3 / 2) i`, certifying `ω₃³ = 1`, `ω₃ * star ω₃ = 1`, and `Re(ω₃) = -1/2`. -/
noncomputable def omega3Pos : ℂ :=
  ⟨-(1 / 2 : ℝ), Real.sqrt 3 / 2⟩

/-- Explicit witness of the lower-half-plane primitive cube root of unity
`ω₃* = -1/2 - (√3 / 2) i`, certifying `(ω₃*)³ = 1`, `ω₃* * star ω₃* = 1`, and `Re(ω₃*) = -1/2`. -/
noncomputable def omega3Neg : ℂ :=
  ⟨-(1 / 2 : ℝ), -(Real.sqrt 3 / 2)⟩

theorem omega3Pos_spec :
    omega3Pos ^ 3 = 1 ∧ omega3Pos * star omega3Pos = 1 ∧ omega3Pos.re = -(1 / 2 : ℝ) := by
  have hsq : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hcube : Real.sqrt 3 ^ 3 = 3 * Real.sqrt 3 := by
    rw [pow_succ, hsq, mul_comm]
  refine ⟨?_, ?_, rfl⟩
  · apply Complex.ext
    · simp only [pow_succ, pow_zero, one_mul, Complex.mul_re, Complex.mul_im,
        Complex.one_re, omega3Pos]
      ring_nf
      rw [hsq]
      ring
    · simp only [pow_succ, pow_zero, one_mul, Complex.mul_re, Complex.mul_im,
        Complex.one_im, omega3Pos]
      ring_nf
      rw [hcube]
      ring
  · apply Complex.ext
    · simp only [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im,
        Complex.one_re, omega3Pos]
      ring_nf
      rw [hsq]
      ring
    · simp only [Complex.star_def, Complex.mul_im, Complex.conj_re, Complex.conj_im,
        Complex.one_im, omega3Pos]
      ring

theorem omega3Neg_spec :
    omega3Neg ^ 3 = 1 ∧ omega3Neg * star omega3Neg = 1 ∧ omega3Neg.re = -(1 / 2 : ℝ) := by
  have hsq : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hcube : Real.sqrt 3 ^ 3 = 3 * Real.sqrt 3 := by
    rw [pow_succ, hsq, mul_comm]
  refine ⟨?_, ?_, rfl⟩
  · apply Complex.ext
    · simp only [pow_succ, pow_zero, one_mul, Complex.mul_re, Complex.mul_im,
        Complex.one_re, omega3Neg]
      ring_nf
      rw [hsq]
      ring
    · simp only [pow_succ, pow_zero, one_mul, Complex.mul_re, Complex.mul_im,
        Complex.one_im, omega3Neg]
      ring_nf
      rw [hcube]
      ring
  · apply Complex.ext
    · simp only [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im,
        Complex.one_re, omega3Neg]
      ring_nf
      rw [hsq]
      ring
    · simp only [Complex.star_def, Complex.mul_im, Complex.conj_re, Complex.conj_im,
        Complex.one_im, omega3Neg]
      ring

/-- Exact algebraic `ℤ_3` center-symmetry-breaking determinant gap on `S¹(T = 4)` (`B10`/`B32`/`B35`):
`|det(1)|² - |det(ω₃)|² = 3 (32 m⁴ + 32 m² + 5) / 256` for every `m : ℝ`. -/
theorem temporalDiracT4_z3_gap (P : ℂ) (m : ℝ)
    (hP : P * star P = 1) (hre : P.re = -(1 / 2 : ℝ)) :
    Complex.normSq (temporalDiracT4 1 m).det - Complex.normSq (temporalDiracT4 P m).det =
      3 * (32 * m ^ 4 + 32 * m ^ 2 + 5) / 256 := by
  rw [temporalDiracT4_det_sq_one, temporalDiracT4_det_sq_z3 P m hP hre]
  ring

/-- Universal strict positivity of the `ℤ_3` center-breaking gap for ALL `m : ℝ`:
fundamental antiperiodic fermions strictly favor the real-positive `P = 1` Polyakov sector
over both complex `ℤ_3` sectors `ω₃, ω₃*`. -/
theorem temporalDiracT4_z3_gap_pos (P : ℂ) (m : ℝ)
    (hP : P * star P = 1) (hre : P.re = -(1 / 2 : ℝ)) :
    0 < Complex.normSq (temporalDiracT4 1 m).det - Complex.normSq (temporalDiracT4 P m).det := by
  rw [temporalDiracT4_z3_gap P m hP hre]
  have hm2 : 0 ≤ m ^ 2 := sq_nonneg m
  have hm4 : 0 ≤ m ^ 4 := by positivity
  linarith

/-- Exact algebraic `ℤ_2` center-symmetry-breaking determinant gap on `S¹(T = 4)` (`B37`):
`|det(1)|² - |det(-1)|² = (8 m⁴ + 8 m² + 1) / 16` for every `m : ℝ`. -/
theorem temporalDiracT4_z2_gap (m : ℝ) :
    Complex.normSq (temporalDiracT4 1 m).det - Complex.normSq (temporalDiracT4 (-1) m).det =
      (8 * m ^ 4 + 8 * m ^ 2 + 1) / 16 := by
  rw [temporalDiracT4_det_sq_one, temporalDiracT4_det_sq_neg_one]
  ring

/-- Universal strict positivity of the `ℤ_2` center-breaking gap for ALL `m : ℝ`. -/
theorem temporalDiracT4_z2_gap_pos (m : ℝ) :
    0 < Complex.normSq (temporalDiracT4 1 m).det - Complex.normSq (temporalDiracT4 (-1) m).det := by
  rw [temporalDiracT4_z2_gap]
  have hm2 : 0 ≤ m ^ 2 := sq_nonneg m
  have hm4 : 0 ≤ m ^ 4 := by positivity
  linarith

/-- Universal strict maximality of the real-positive Polyakov sector `P = 1` across the entire
unit circle `S¹` (`B10`/`B32`/`B35`/`B37`): for EVERY unit-modulus `P ≠ 1` and EVERY `m : ℝ`,
`|det(D_t(1, m))|² > |det(D_t(P, m))|²`. -/
theorem temporalDiracT4_real_positive_strict_max (P : ℂ) (m : ℝ)
    (hP : P * star P = 1) (hne : P ≠ 1) :
    Complex.normSq (temporalDiracT4 1 m).det > Complex.normSq (temporalDiracT4 P m).det := by
  have h1 : (1 : ℂ) * star (1 : ℂ) = 1 := by simp
  rw [temporalDiracT4_det_sq_formula 1 m h1, temporalDiracT4_det_sq_formula P m hP]
  simp only [Complex.one_re]
  have hnorm : P.re ^ 2 + P.im ^ 2 = 1 := by
    have hre := congrArg Complex.re hP
    simp only [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im,
      Complex.one_re] at hre
    linarith
  have hre_ge : -1 ≤ P.re := by nlinarith [sq_nonneg P.im]
  have hre_le : P.re ≤ 1 := by nlinarith [sq_nonneg P.im]
  have hre_lt : P.re < 1 := by
    by_contra hge
    have hre_eq : P.re = 1 := le_antisymm hre_le (not_lt.mp hge)
    have him_sq : P.im ^ 2 = 0 := by nlinarith
    have him_eq : P.im = 0 := by nlinarith
    apply hne
    apply Complex.ext <;> simp [hre_eq, him_eq]
  have hm2 : 0 ≤ m ^ 2 := sq_nonneg m
  have hm4 : 0 ≤ m ^ 4 := by positivity
  have hA_gt_B : 8 * m ^ 4 + 8 * m ^ 2 + P.re + 1 < 8 * m ^ 4 + 8 * m ^ 2 + 1 + 1 := by linarith
  have hB_nonneg : 0 ≤ 8 * m ^ 4 + 8 * m ^ 2 + P.re + 1 := by linarith
  have hsum_pos : 0 < (8 * m ^ 4 + 8 * m ^ 2 + 1 + 1) + (8 * m ^ 4 + 8 * m ^ 2 + P.re + 1) := by
    linarith
  have hdiff_pos : 0 < (8 * m ^ 4 + 8 * m ^ 2 + 1 + 1) - (8 * m ^ 4 + 8 * m ^ 2 + P.re + 1) := by
    linarith
  nlinarith

end Section3TemporalDiracT4

/-! ## 4. Multi-Flavor `N_f` Kähler–Dirac Determinant Factorization & Strict Positivity at Bare Coupling `β₀ = 0` (`B45`) -/

section Section4MultiFlavorKD

open scoped ComplexOrder

variable {Pos Neg : Type*} [Fintype Pos] [Fintype Neg] [DecidableEq Pos]

/-- Universal strict Hermitian positive-definiteness of the chiral squared Kähler–Dirac operator
`Bᴴ * B + m² • 1` for EVERY gauge configuration `B : Matrix Neg Pos ℂ` and EVERY nonzero real
mass `m ≠ 0` (`B45`). -/
theorem chiralSq_posDef (B : Matrix Neg Pos ℂ) (m : ℝ) (hm : m ≠ 0) :
    (Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).PosDef := by
  have hpsd : (Bᴴ * B).PosSemidef := Matrix.posSemidef_conjTranspose_mul_self B
  have hm2 : 0 < m * m := mul_self_pos.mpr hm
  have hmass_real : ((m * m : ℝ) • (1 : Matrix Pos Pos ℂ)).PosDef :=
    (Matrix.PosDef.one (R := ℂ) (n := Pos)).smul hm2
  have hmass : (((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).PosDef := by
    have heq : (((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)) =
        ((m * m : ℝ) • (1 : Matrix Pos Pos ℂ)) := by
      ext i j
      simp [Complex.real_smul]
    rw [heq]
    exact hmass_real
  exact Matrix.PosDef.posSemidef_add hpsd hmass

/-- Any complex Hermitian positive-definite matrix has a strictly positive, purely real
determinant (`0 < (det A).re` and `(det A).im = 0`). -/
theorem posDef_det_pos_and_im_zero {ι : Type*} [Fintype ι] [DecidableEq ι]
    {A : Matrix ι ι ℂ} (hA : A.PosDef) :
    0 < (A.det).re ∧ (A.det).im = 0 := by
  have hdet : A.det = ((∏ i, hA.isHermitian.eigenvalues i : ℝ) : ℂ) := by
    rw [hA.isHermitian.det_eq_prod_eigenvalues]
    simp
  rw [hdet, Complex.ofReal_re, Complex.ofReal_im]
  exact ⟨Finset.prod_pos fun i _ => hA.eigenvalues_pos i, rfl⟩

/-- Strict positivity and exact reality of `det(Bᴴ * B + m² • 1)` for EVERY gauge configuration
`B : Matrix Neg Pos ℂ` and EVERY `m ≠ 0` (`B45`):
`0 < (det(Bᴴ * B + m² • 1)).re` and `(det(Bᴴ * B + m² • 1)).im = 0`. -/
theorem chiralSq_det_pos (B : Matrix Neg Pos ℂ) (m : ℝ) (hm : m ≠ 0) :
    0 < ((Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det).re ∧
      ((Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det).im = 0 :=
  posDef_det_pos_and_im_zero (chiralSq_posDef B m hm)

variable [DecidableEq Neg]

/-- Universal multi-flavor `N_f` Kähler–Dirac determinant factorization (`B45`):
whenever `|Pos| = |Neg|` (balanced chiral sectors), for EVERY gauge configuration `B`, EVERY real
mass `m : ℝ`, and EVERY flavor count `N_f : ℕ`,
`det((D₄(B) + m • 1)ᴴ (D₄(B) + m • 1)) ^ N_f = det(Bᴴ B + m² • 1) ^ (2 * N_f)`. -/
theorem multiflavor_kd_det_factorization (B : Matrix Neg Pos ℂ)
    (hsq : Fintype.card Pos = Fintype.card Neg) (m : ℝ) (N_f : ℕ) :
    (((KahlerDiracPairing.D4 B + (m : ℂ) • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ))ᴴ *
        (KahlerDiracPairing.D4 B + (m : ℂ) • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ))).det) ^ N_f =
      ((Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det) ^ (2 * N_f) := by
  have hm_star : star (m : ℂ) = (m : ℂ) := Complex.conj_ofReal m
  have h1 := KahlerDiracPairing.D4_chiral_det_square_pairing B hsq (m : ℂ) hm_star
  rw [show (m : ℂ) * (m : ℂ) = ((m * m : ℝ) : ℂ) by push_cast; rfl] at h1
  rw [h1, ← pow_mul]

/-- Universal strict positivity and exact reality of the `N_f`-flavor Kähler–Dirac fermion
determinant weight `det((D₄(B) + m)ᴴ (D₄(B) + m)) ^ N_f` for EVERY gauge configuration `B`,
EVERY nonzero real mass `m ≠ 0`, and EVERY `N_f : ℕ` (guaranteeing a strictly real, finite,
sign-problem-free Monte Carlo weight at bare gauge coupling `β₀ = 0`). -/
theorem multiflavor_kd_det_pos (B : Matrix Neg Pos ℂ)
    (hsq : Fintype.card Pos = Fintype.card Neg) (m : ℝ) (hm : m ≠ 0) (N_f : ℕ) :
    0 < ((((KahlerDiracPairing.D4 B + (m : ℂ) • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ))ᴴ *
          (KahlerDiracPairing.D4 B + (m : ℂ) • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ))).det) ^ N_f).re ∧
      ((((KahlerDiracPairing.D4 B + (m : ℂ) • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ))ᴴ *
          (KahlerDiracPairing.D4 B + (m : ℂ) • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) ℂ))).det) ^ N_f).im = 0 := by
  rw [multiflavor_kd_det_factorization B hsq m N_f]
  rcases chiralSq_det_pos B m hm with ⟨hre, him⟩
  let z : ℂ := (Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det
  have hz : z = (z.re : ℂ) := by
    apply Complex.ext
    · simp
    · simpa [z] using him
  have hpow : z ^ (2 * N_f) = ((z.re ^ (2 * N_f) : ℝ) : ℂ) := by
    rw [hz]
    push_cast
    rfl
  change 0 < (z ^ (2 * N_f)).re ∧ (z ^ (2 * N_f)).im = 0
  rw [hpow, Complex.ofReal_re, Complex.ofReal_im]
  exact ⟨pow_pos hre (2 * N_f), rfl⟩

/-- Exact chiral gauge conjugation of `Bᴴ B + x • 1` under local chiral unitary gauge
transformations `B' = G_neg * B * G_posᴴ`. -/
theorem chiralSq_gauge_conjugation (B : Matrix Neg Pos ℂ)
    (G_neg : Matrix Neg Neg ℂ) (G_pos : Matrix Pos Pos ℂ)
    (hGn : IsUnitary G_neg) (hGp : IsUnitary G_pos) (x : ℂ) :
    (G_neg * B * G_posᴴ)ᴴ * (G_neg * B * G_posᴴ) + x • (1 : Matrix Pos Pos ℂ) =
      G_pos * (Bᴴ * B + x • (1 : Matrix Pos Pos ℂ)) * G_posᴴ := by
  have hBB :
      (G_neg * B * G_posᴴ)ᴴ * (G_neg * B * G_posᴴ) = G_pos * (Bᴴ * B) * G_posᴴ := by
    calc
      (G_neg * B * G_posᴴ)ᴴ * (G_neg * B * G_posᴴ)
          = G_pos * Bᴴ * (G_negᴴ * G_neg) * B * G_posᴴ := by
            simp [Matrix.conjTranspose_mul, Matrix.mul_assoc]
      _ = G_pos * Bᴴ * B * G_posᴴ := by rw [hGn.1, Matrix.mul_one]
      _ = G_pos * (Bᴴ * B) * G_posᴴ := by simp [Matrix.mul_assoc]
  rw [hBB, Matrix.mul_add, Matrix.add_mul]
  congr 1
  simp [hGp.2]

/-- Exact chiral gauge invariance of `det(Bᴴ B + x • 1)` under local unitary gauge
transformations `B' = G_neg * B * G_posᴴ` (`B45`):
`det(B'ᴴ B' + x • 1) = det(Bᴴ B + x • 1)` for all `x : ℂ`. -/
theorem chiralSq_gauge_invariant_det (B : Matrix Neg Pos ℂ)
    (G_neg : Matrix Neg Neg ℂ) (G_pos : Matrix Pos Pos ℂ)
    (hGn : IsUnitary G_neg) (hGp : IsUnitary G_pos) (x : ℂ) :
    ((G_neg * B * G_posᴴ)ᴴ * (G_neg * B * G_posᴴ) + x • (1 : Matrix Pos Pos ℂ)).det =
      (Bᴴ * B + x • (1 : Matrix Pos Pos ℂ)).det := by
  rw [chiralSq_gauge_conjugation B G_neg G_pos hGn hGp x]
  rw [Matrix.det_mul, Matrix.det_mul]
  have hdet : G_pos.det * G_posᴴ.det = 1 := isUnitary_det_mul_conjTranspose hGp
  calc
    G_pos.det * (Bᴴ * B + x • (1 : Matrix Pos Pos ℂ)).det * G_posᴴ.det
        = (G_pos.det * G_posᴴ.det) * (Bᴴ * B + x • (1 : Matrix Pos Pos ℂ)).det := by ring
    _ = (Bᴴ * B + x • (1 : Matrix Pos Pos ℂ)).det := by rw [hdet, one_mul]

/-- Exact gauge invariance of the induced zero-bare-coupling (`β₀ = 0`) multi-flavor Kähler–Dirac
effective gauge action `S_eff[B] = -N_f log Re det(Bᴴ B + m² • 1)` (`B45`): combined with
`chiralSq_det_pos`, `S_eff[B]` is strictly real, finite, and invariant under arbitrary local
chiral unitary gauge transformations `B ↦ G_neg * B * G_posᴴ`. -/
theorem multiflavor_effective_action_gauge_invariant (B : Matrix Neg Pos ℂ)
    (G_neg : Matrix Neg Neg ℂ) (G_pos : Matrix Pos Pos ℂ)
    (hGn : IsUnitary G_neg) (hGp : IsUnitary G_pos) (m : ℝ) (N_f : ℕ) :
    -(N_f : ℝ) *
        Real.log (((G_neg * B * G_posᴴ)ᴴ * (G_neg * B * G_posᴴ) +
          ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det).re =
      -(N_f : ℝ) *
        Real.log ((Bᴴ * B + ((m * m : ℝ) : ℂ) • (1 : Matrix Pos Pos ℂ)).det).re := by
  rw [chiralSq_gauge_invariant_det B G_neg G_pos hGn hGp ((m * m : ℝ) : ℂ)]

end Section4MultiFlavorKD

end LatticeGaugeCenter
end WolframGauge
