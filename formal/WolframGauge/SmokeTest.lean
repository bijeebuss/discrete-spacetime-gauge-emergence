import Mathlib.Data.ZMod.Basic
import InfraFormalization.DiscreteGaugeField
import InfraFormalization.KnillEulerCharIdentity
import InfraFormalization.KnillThreeManifold

/-!
# WolframGauge Smoke Verification Suite

End-to-end verification that `wolfram-physics-lean:local` imports both `Mathlib`
and Wolfram Institute's prebuilt `InfraFormalization` library cleanly, fast (<10s),
with zero `sorry` and strictly standard Lean axioms (`propext`, `Classical.choice`,
`Quot.sound`).

Theorems proved here connect directly to our Wolfram Physics gauge campaign:
1. **Coprime torsion universality (`gauge-015` `B27`)**:
   `Nat.Coprime m n → ∀ f : ZMod m →+ ZMod n, f = 0`, specialized to
   `Hom(ℤ/2ℤ, ℤ/3ℤ) ≃ Unit` (proving no nontrivial flat `ℤ/3ℤ` center-symmetry
   twist exists on `ℝP³` with `H₁(ℝP³; ℤ) = ℤ/2ℤ`).
2. **Discrete gauge covariance & backtrack-exact holonomy (`gauge-013`–`gauge-015` `B20`/`B23`/`B25`)**:
   Built directly on `InfraFormalization.DiscreteGaugeField`:
   - Local gauge transformation covariance of parallel transport and loop holonomy
     (exact invariance for Abelian `G`, conjugation covariance & flatness invariance for
     arbitrary non-Abelian `G`).
   - Exact backtrack cancellation `gaugeHolonomy A (p.append p.reverse) = 1` for
     every symmetric discrete gauge field `A`.
3. **Knill discrete Gauss–Bonnet & 3D Pachner Euler-characteristic invariance (`gauge-005`–`gauge-013`)**:
   Built on `InfraFormalization.KnillEulerCharIdentity`:
   - `knillEulerScaled H = 0 ↔ eulerChar H = 0` universally for every `ExecHG ℕ`.
   - Algebraic invariance of 3D Euler characteristic `V - E + F - T` under `2 → 3`
     and `1 → 4` Pachner moves.
-/

namespace WolframGauge

open InfraFormalization
open InfraFormalization.DiscreteGaugeField

/-! ## 1. Coprime Torsion Universality (`gauge-015` `B27`) -/

/-- If `m` and `n` are coprime, every additive group homomorphism `ℤ/mℤ →+ ℤ/nℤ` is zero. -/
theorem hom_zmod_eq_zero_of_coprime {m n : ℕ} (h : Nat.Coprime m n)
    (f : ZMod m →+ ZMod n) : f = 0 := by
  ext x
  have hm : (m : ℤ) • f x = 0 := by
    rw [← map_zsmul]
    have hx : (m : ℤ) • x = 0 := by
      rw [zsmul_eq_mul]
      norm_cast
      simp
    rw [hx, map_zero]
  have hn : (n : ℤ) • f x = 0 := by
    rw [zsmul_eq_mul]
    norm_cast
    simp
  have hbez : (1 : ℤ) = (m : ℤ) * Nat.gcdA m n + (n : ℤ) * Nat.gcdB m n := by
    have hg := Nat.gcd_eq_gcd_ab m n
    rw [h.gcd_eq_one] at hg
    simpa using hg
  calc
    f x = (1 : ℤ) • f x := (one_zsmul (f x)).symm
    _ = ((m : ℤ) * Nat.gcdA m n + (n : ℤ) * Nat.gcdB m n) • f x := by rw [← hbez]
    _ = ((m : ℤ) * Nat.gcdA m n) • f x + ((n : ℤ) * Nat.gcdB m n) • f x :=
      add_zsmul _ _ _
    _ = Nat.gcdA m n • ((m : ℤ) • f x) + Nat.gcdB m n • ((n : ℤ) • f x) := by
      rw [mul_comm (m : ℤ), mul_zsmul, mul_comm (n : ℤ), mul_zsmul]
    _ = 0 := by rw [hm, hn, smul_zero, smul_zero, add_zero]

/-- `gauge-015` (`B27`): every group homomorphism `ℤ/2ℤ →+ ℤ/3ℤ` is trivial. -/
theorem hom_zmod2_zmod3_trivial (f : ZMod 2 →+ ZMod 3) : f = 0 :=
  hom_zmod_eq_zero_of_coprime (by decide) f

/-- `Hom(ℤ/2ℤ, ℤ/3ℤ)` has a unique element (the trivial homomorphism), i.e., `|Hom(ℤ/2ℤ, ℤ/3ℤ)| = 1`. -/
instance hom_zmod2_zmod3_unique : Unique (ZMod 2 →+ ZMod 3) where
  default := 0
  uniq := hom_zmod2_zmod3_trivial

theorem hom_zmod2_zmod3_subsingleton : Subsingleton (ZMod 2 →+ ZMod 3) :=
  ⟨fun f g => by rw [hom_zmod2_zmod3_trivial f, hom_zmod2_zmod3_trivial g]⟩

/-! ## 2. `InfraFormalization.DiscreteGaugeField` Gauge Covariance & Backtrack Exactness -/

section GaugeField

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- Local site gauge transformation `A'(u, w) = g(u) * A(u, w) * g(w)⁻¹` of a discrete gauge field. -/
def gaugeTransform {G : Type*} [Group G] {H : Hypergraph V}
    (g : V → G) (A : DiscreteGaugeField H G) : DiscreteGaugeField H G where
  transport := fun {u w} h => g u * A.transport h * (g w)⁻¹

/-- Parallel transport transforms covariantly at the walk endpoints under any local gauge transformation. -/
theorem gaugeTransport_gaugeTransform {G : Type*} [Group G] {H : Hypergraph V}
    (g : V → G) (A : DiscreteGaugeField H G)
    {u v : V} (p : H.toSimpleGraph.Walk u v) :
    gaugeTransport (gaugeTransform g A) p = g u * gaugeTransport A p * (g v)⁻¹ := by
  induction p with
  | nil =>
    simp [gaugeTransport, HypergraphConnection.transportWalk]
  | cons h p' ih =>
    rename_i a b c
    change (g a * A.transport h * (g b)⁻¹) * gaugeTransport (gaugeTransform g A) p' =
      g a * (A.transport h * gaugeTransport A p') * (g c)⁻¹
    rw [ih]
    group

/-- Loop holonomy transforms by conjugation at the basepoint under any local gauge transformation. -/
theorem gaugeHolonomy_gaugeTransform {G : Type*} [Group G] {H : Hypergraph V}
    (g : V → G) (A : DiscreteGaugeField H G)
    {v : V} (loop : H.toSimpleGraph.Walk v v) :
    gaugeHolonomy (gaugeTransform g A) loop = g v * gaugeHolonomy A loop * (g v)⁻¹ :=
  gaugeTransport_gaugeTransform g A loop

/-- For any Abelian gauge group `G`, Wilson loop holonomy is strictly gauge-invariant. -/
theorem gaugeHolonomy_gaugeTransform_abelian {G : Type*} [CommGroup G] {H : Hypergraph V}
    (g : V → G) (A : DiscreteGaugeField H G)
    {v : V} (loop : H.toSimpleGraph.Walk v v) :
    gaugeHolonomy (gaugeTransform g A) loop = gaugeHolonomy A loop := by
  rw [gaugeHolonomy_gaugeTransform, mul_comm (g v), mul_assoc, mul_inv_cancel, mul_one]

/-- Flatness (`IsFlat`) is invariant under arbitrary (including non-Abelian) local gauge transformations. -/
theorem isFlat_gaugeTransform_iff {G : Type*} [Group G] {H : Hypergraph V}
    (g : V → G) (A : DiscreteGaugeField H G) :
    IsFlat (gaugeTransform g A) ↔ IsFlat A := by
  constructor
  · intro hflat v loop
    have h1 : gaugeHolonomy (gaugeTransform g A) loop = 1 := hflat loop
    rw [gaugeHolonomy_gaugeTransform] at h1
    have h2 : (g v)⁻¹ * (g v * gaugeHolonomy A loop * (g v)⁻¹) * g v = (g v)⁻¹ * 1 * g v := by
      rw [h1]
    simpa [mul_assoc] using h2
  · intro hflat v loop
    change gaugeHolonomy (gaugeTransform g A) loop = 1
    rw [gaugeHolonomy_gaugeTransform]
    have h1 : gaugeHolonomy A loop = 1 := hflat loop
    rw [h1, mul_one, mul_inv_cancel]

/-- For a symmetric discrete gauge field (`A(w, u) = A(u, w)⁻¹`), reversing a walk inverts transport. -/
theorem gaugeTransport_reverse_of_isSymmetric {G : Type*} [Group G] {H : Hypergraph V}
    (A : DiscreteGaugeField H G) (hsym : A.IsSymmetric)
    {u v : V} (p : H.toSimpleGraph.Walk u v) :
    gaugeTransport A p.reverse = (gaugeTransport A p)⁻¹ := by
  induction p with
  | nil =>
    simp [gaugeTransport, HypergraphConnection.transportWalk]
  | cons h p' ih =>
    rw [SimpleGraph.Walk.reverse_cons]
    change A.transportWalk (p'.reverse.append (SimpleGraph.Walk.cons h.symm SimpleGraph.Walk.nil)) =
      (A.transport h * A.transportWalk p')⁻¹
    rw [HypergraphConnection.transportWalk_append,
        HypergraphConnection.transportWalk_cons,
        HypergraphConnection.transportWalk_nil,
        mul_one]
    have hrev : A.transport h.symm = (A.transport h)⁻¹ := hsym h
    rw [hrev]
    change gaugeTransport A p'.reverse * (A.transport h)⁻¹ = (A.transport h * gaugeTransport A p')⁻¹
    rw [ih, mul_inv_rev]

/-- Exact backtrack cancellation: any symmetric discrete gauge field has trivial holonomy on `p.append p.reverse`. -/
theorem gaugeHolonomy_backtrack_eq_one {G : Type*} [Group G] {H : Hypergraph V}
    (A : DiscreteGaugeField H G) (hsym : A.IsSymmetric)
    {u v : V} (p : H.toSimpleGraph.Walk u v) :
    gaugeHolonomy A (p.append p.reverse) = 1 := by
  change A.transportWalk (p.append p.reverse) = 1
  rw [HypergraphConnection.transportWalk_append]
  change gaugeTransport A p * gaugeTransport A p.reverse = 1
  rw [gaugeTransport_reverse_of_isSymmetric A hsym p, mul_inv_cancel]

end GaugeField

/-! ## 3. `InfraFormalization.KnillEulerCharIdentity` & 3D Pachner Euler Invariance -/

/-- Universal Knill zero-Euler equivalence: for every executable hypergraph `H : ExecHG ℕ`,
`knillEulerScaled H = 0` if and only if `eulerChar H = 0`. -/
theorem knillEulerScaled_zero_iff_eulerChar_zero (H : MultiwayExec.ExecHG ℕ) :
    KnillDiscreteGaussBonnet.knillEulerScaled H = 0 ↔
      KnillEulerCharIdentity.eulerChar H = 0 := by
  rw [KnillEulerCharIdentity.knill_eq_six_euler_char H]
  omega

/-- Simplicial 3-manifold Euler characteristic `χ₃(V, E, F, T) = V - E + F - T`. -/
def eulerChar3 (V E F T : ℤ) : ℤ := V - E + F - T

/-- A local 3D `2 → 3` Pachner move (`ΔV = 0, ΔE = +1, ΔF = +2, ΔT = +1`) preserves `χ₃`. -/
theorem pachner23_eulerChar3_invariant (V E F T : ℤ) :
    eulerChar3 V (E + 1) (F + 2) (T + 1) = eulerChar3 V E F T := by
  unfold eulerChar3
  ring

/-- A local 3D `1 → 4` Pachner move (`ΔV = +1, ΔE = +4, ΔF = +6, ΔT = +3`) preserves `χ₃`. -/
theorem pachner14_eulerChar3_invariant (V E F T : ℤ) :
    eulerChar3 (V + 1) (E + 4) (F + 6) (T + 3) = eulerChar3 V E F T := by
  unfold eulerChar3
  ring

end WolframGauge
