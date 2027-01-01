import WolframGauge.SusyHodgeDet

/-!
# Exact 3D/4D Kähler–Dirac Operator Algebra, Gross–Neveu `ℤ₂` Mirror Symmetry, and Chiral Block Pairing

> **STATUS: PROVED** — All universal operator, Gross–Neveu `ℤ₂`, and 4D skew-Hermitian chiral
> block-factorization determinant identities below are proved with zero `sorry` and strictly
> standard Lean axioms (`{propext, Classical.choice, Quot.sound}`).

## Mathematical Summary

1. **Exact 3D Kähler–Dirac operator in Even/Odd `(V ⊕ F) ⊕ (E ⊕ T)` grading (`B26`)**:
   For any finite 3-dimensional cochain complex `K : SusyHodgeDet.FiniteCochain3 R V E F T`
   over a commutative ring `R`, define:
   - `oddEvenOp K : Matrix (E ⊕ T) (V ⊕ F) R := Matrix.fromBlocks K.d0 K.d1ᵀ 0 K.d2`
   - `D_KD K := Matrix.fromBlocks 0 (oddEvenOp K)ᵀ (oddEvenOp K) 0`
   - `gamma3 := Matrix.fromBlocks 1 0 0 (-1)`

   We prove:
   - `D_KD_transpose`: `(D_KD K)ᵀ = D_KD K` (exact symmetry)
   - `D_KD_anticomm_gamma3`: `D_KD K * gamma3 + gamma3 * D_KD K = 0` (chiral anticommutation)
   - `D_KD_sq_eq_hodge`: `D_KD K * D_KD K = diag(Δ₀, Δ₂, Δ₁, Δ₃)` (exact Hodge block-diagonalization)
   - `D_KD_sq_det_eq_susy_sq`: direct matrix-level bridge to
     `SusyHodgeDet.FiniteCochain3.kahler_dirac_sq_det_chi_zero` (and a domain-free, `x = 0`-inclusive
     generalization `D_KD_sq_det_eq_susy_sq_all`).

2. **Exact Gross–Neveu `ℤ₂` Chiral Mirror Symmetry (`B28` / `B31` / `B36`)**:
   For any block-diagonal even/odd scalar mass operator `M = diag(M_e, -M_o)` and
   `gnHam K M_e M_o := D_KD K + Matrix.fromBlocks M_e 0 0 (-M_o)`:
   - `gamma3_mul_gnHam_mul_gamma3`: `gamma3 * gnHam K M_e M_o * gamma3 = - gnHam K (-M_e) (-M_o)`
   - `gnHam_sq_z2_conj`: `gamma3 * (H * H) * gamma3 = H' * H'`
   - `gnHam_det_sq_z2_sym`: `(H' * H' + x • 1).det = (H * H + x • 1).det` (universal `E(-φ) = E(+φ)`
     spectral invariance).

3. **Exact 4D Skew-Hermitian Chiral Block Factorization (`B07` / `B10` / `B32` / `B35`)**:
   Over any commutative star ring `R` (`[CommRing R] [StarRing R]`) and finite chiral sectors
   `Pos, Neg` with `B : Matrix Neg Pos R`, define:
   - `D4 B := Matrix.fromBlocks 0 (-Bᴴ) B 0`
   - `gamma4 := Matrix.fromBlocks 1 0 0 (-1)`

   We prove:
   - `D4_conjTranspose`: `(D4 B)ᴴ = - D4 B` (exact skew-Hermiticity)
   - `D4_anticomm_gamma4`: `D4 B * gamma4 + gamma4 * D4 B = 0` (4D chiral anticommutation)
   - `D4_add_mass_normal`: for any self-adjoint scalar `m` (`star m = m`),
     `(D4 B + m • 1)ᴴ * (D4 B + m • 1) = diag(Bᴴ * B + (m * m) • 1, B * Bᴴ + (m * m) • 1)`
   - `sylvester_det_mul` & `sylvester_det_conjTranspose_mul_eq`: when `|Pos| = |Neg|`,
     `(Bᴴ * B + x • 1).det = (B * Bᴴ + x • 1).det` for ALL `x : R` (via the polynomial trick!)
   - `D4_chiral_det_square_pairing`: when `|Pos| = |Neg|` and `star m = m`, for ALL `m : R`,
     `((D4 B + m • 1)ᴴ * (D4 B + m • 1)).det = ((Bᴴ * B + (m * m) • 1).det) ^ 2`.
-/

namespace WolframGauge
namespace KahlerDiracPairing

open Matrix
open WolframGauge.SusyHodgeDet

/-! ## 1. Exact 3D Kähler–Dirac Operator in Even/Odd `(V ⊕ F) ⊕ (E ⊕ T)` Grading -/

section ThreeDKahlerDirac

variable {R : Type*} [CommRing R]
variable {V E F T : Type*} [Fintype V] [Fintype E] [Fintype F] [Fintype T]
variable [DecidableEq V] [DecidableEq E] [DecidableEq F] [DecidableEq T]

/-- The even-to-odd Kähler–Dirac block operator `Ω_even = C⁰ ⊕ C² → Ω_odd = C¹ ⊕ C³`:
`[[d₀, d₁ᵀ], [0, d₂]]`. -/
def oddEvenOp (K : FiniteCochain3 R V E F T) : Matrix (E ⊕ T) (V ⊕ F) R :=
  Matrix.fromBlocks K.d0 K.d1ᵀ 0 K.d2

/-- The full 3D Kähler–Dirac operator in Even/Odd `(V ⊕ F) ⊕ (E ⊕ T)` grading:
`D_KD = [[0, oddEvenOpᵀ], [oddEvenOp, 0]]`. -/
def D_KD (K : FiniteCochain3 R V E F T) :
    Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R :=
  Matrix.fromBlocks 0 (oddEvenOp K)ᵀ (oddEvenOp K) 0

/-- The Even/Odd `ℤ₂` chiral grading involution `Γ₃ = diag(+I_{V⊕F}, -I_{E⊕T})`. -/
def gamma3 {R : Type*} [CommRing R]
    {V E F T : Type*} [DecidableEq V] [DecidableEq E] [DecidableEq F] [DecidableEq T] :
    Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R :=
  Matrix.fromBlocks (1 : Matrix (V ⊕ F) (V ⊕ F) R) 0 0 (-1 : Matrix (E ⊕ T) (E ⊕ T) R)

/-- `Γ₃` is an involution: `Γ₃² = 1`. -/
theorem gamma3_sq :
    (gamma3 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R) * gamma3 = 1 := by
  have hneg : - -(1 : Matrix (E ⊕ T) (E ⊕ T) R) = 1 := by ext i j; simp
  simp [gamma3, Matrix.fromBlocks_multiply, hneg]

/-- Exact symmetry of the 3D Kähler–Dirac operator: `D_KDᵀ = D_KD`. -/
theorem D_KD_transpose (K : FiniteCochain3 R V E F T) :
    (D_KD K)ᵀ = D_KD K := by
  simp [D_KD, Matrix.fromBlocks_transpose]

/-- Universal chiral anticommutation of the 3D Kähler–Dirac operator: `D_KD Γ₃ + Γ₃ D_KD = 0`. -/
theorem D_KD_anticomm_gamma3 (K : FiniteCochain3 R V E F T) :
    D_KD K * gamma3 + gamma3 * D_KD K = 0 := by
  simp [D_KD, gamma3, Matrix.fromBlocks_multiply, Matrix.fromBlocks_add, Matrix.fromBlocks_zero]

/-- Even-sector Hodge block identity: `(oddEvenOp K)ᵀ * oddEvenOp K = diag(Δ₀, Δ₂)`. -/
theorem oddEvenOp_transpose_mul_self (K : FiniteCochain3 R V E F T) :
    (oddEvenOp K)ᵀ * oddEvenOp K = Matrix.fromBlocks K.delta0 0 0 K.delta2 := by
  have h01 : K.d0ᵀ * K.d1ᵀ = 0 := by
    rw [← Matrix.transpose_mul, K.d1_mul_d0, Matrix.transpose_zero]
  simp [oddEvenOp, FiniteCochain3.delta0, FiniteCochain3.delta2,
    Matrix.fromBlocks_transpose, Matrix.fromBlocks_multiply, h01, K.d1_mul_d0]

/-- Odd-sector Hodge block identity: `oddEvenOp K * (oddEvenOp K)ᵀ = diag(Δ₁, Δ₃)`. -/
theorem oddEvenOp_mul_transpose_self (K : FiniteCochain3 R V E F T) :
    oddEvenOp K * (oddEvenOp K)ᵀ = Matrix.fromBlocks K.delta1 0 0 K.delta3 := by
  have h12 : K.d1ᵀ * K.d2ᵀ = 0 := by
    rw [← Matrix.transpose_mul, K.d2_mul_d1, Matrix.transpose_zero]
  simp [oddEvenOp, FiniteCochain3.delta1, FiniteCochain3.delta3,
    Matrix.fromBlocks_transpose, Matrix.fromBlocks_multiply, h12, K.d2_mul_d1]

/-- Exact Hodge block-diagonalization of the squared 3D Kähler–Dirac operator:
`D_KD² = diag(diag(Δ₀, Δ₂), diag(Δ₁, Δ₃))`. -/
theorem D_KD_sq_eq_hodge (K : FiniteCochain3 R V E F T) :
    D_KD K * D_KD K =
      Matrix.fromBlocks (Matrix.fromBlocks K.delta0 0 0 K.delta2) 0
        0 (Matrix.fromBlocks K.delta1 0 0 K.delta3) := by
  rw [D_KD, Matrix.fromBlocks_multiply]
  simp [oddEvenOp_transpose_mul_self, oddEvenOp_mul_transpose_self]

/-- Determinant factorization of `D_KD² + x • 1` into the product of the four Hodge Laplacian
shifted determinants. -/
theorem D_KD_sq_add_smul_det (K : FiniteCochain3 R V E F T) (x : R) :
    (D_KD K * D_KD K + x • (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R)).det =
      (K.delta0 + x • (1 : Matrix V V R)).det *
      (K.delta1 + x • (1 : Matrix E E R)).det *
      (K.delta2 + x • (1 : Matrix F F R)).det *
      (K.delta3 + x • (1 : Matrix T T R)).det := by
  rw [D_KD_sq_eq_hodge]
  have h1 :
      (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R) =
        Matrix.fromBlocks
          (Matrix.fromBlocks (1 : Matrix V V R) 0 0 (1 : Matrix F F R)) 0
          0 (Matrix.fromBlocks (1 : Matrix E E R) 0 0 (1 : Matrix T T R)) := by
    simp [Matrix.fromBlocks_one]
  rw [h1]
  simp only [Matrix.fromBlocks_smul, smul_zero, Matrix.fromBlocks_add, add_zero]
  rw [Matrix.det_fromBlocks_zero₂₁, Matrix.det_fromBlocks_zero₂₁, Matrix.det_fromBlocks_zero₂₁]
  ring

/-- Direct matrix-level bridge to `SusyHodgeDet.FiniteCochain3.kahler_dirac_sq_det_chi_zero`:
over any integral domain `R`, whenever `|V| + |F| = |E| + |T|` (`χ = 0`) and `x ≠ 0`,
`det (D_KD² + x • 1) = (det (Δ₁ + x • 1) * det (Δ₃ + x • 1)) ^ 2`. -/
theorem D_KD_sq_det_eq_susy_sq {R : Type*} [CommRing R] [IsDomain R]
    (K : FiniteCochain3 R V E F T)
    (hchi : Fintype.card V + Fintype.card F = Fintype.card E + Fintype.card T)
    (x : R) (hx : x ≠ 0) :
    (D_KD K * D_KD K + x • (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R)).det =
      ((K.delta1 + x • (1 : Matrix E E R)).det * (K.delta3 + x • (1 : Matrix T T R)).det) ^ 2 := by
  rw [D_KD_sq_add_smul_det]
  exact K.kahler_dirac_sq_det_chi_zero hchi x hx

/-! ## 2. Exact Gross–Neveu `ℤ₂` Chiral Mirror Symmetry (`B28` / `B31` / `B36`) -/

/-- The 3D Gross–Neveu Kähler–Dirac Hamiltonian with arbitrary even/odd block mass operators
`M_e` and `M_o`: `H_GN(K, M_e, M_o) = D_KD(K) + diag(M_e, -M_o)`. -/
def gnHam (K : FiniteCochain3 R V E F T)
    (M_e : Matrix (V ⊕ F) (V ⊕ F) R) (M_o : Matrix (E ⊕ T) (E ⊕ T) R) :
    Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R :=
  D_KD K + Matrix.fromBlocks M_e 0 0 (-M_o)

/-- Exact `ℤ₂` chiral mirror conjugation of the Gross–Neveu Hamiltonian:
`Γ₃ * H_GN(K, M_e, M_o) * Γ₃ = - H_GN(K, -M_e, -M_o)`. -/
theorem gamma3_mul_gnHam_mul_gamma3 (K : FiniteCochain3 R V E F T)
    (M_e : Matrix (V ⊕ F) (V ⊕ F) R) (M_o : Matrix (E ⊕ T) (E ⊕ T) R) :
    gamma3 * gnHam K M_e M_o * gamma3 = - gnHam K (-M_e) (-M_o) := by
  simp [gnHam, D_KD, gamma3, Matrix.fromBlocks_add, Matrix.fromBlocks_multiply,
    Matrix.fromBlocks_neg]
  ext i j
  simp

/-- Exact `ℤ₂` conjugation equivalence of the squared Gross–Neveu Hamiltonian:
`Γ₃ * H_GN(M_e, M_o)² * Γ₃ = H_GN(-M_e, -M_o)²`. -/
theorem gnHam_sq_z2_conj (K : FiniteCochain3 R V E F T)
    (M_e : Matrix (V ⊕ F) (V ⊕ F) R) (M_o : Matrix (E ⊕ T) (E ⊕ T) R) :
    gamma3 * (gnHam K M_e M_o * gnHam K M_e M_o) * gamma3 =
      gnHam K (-M_e) (-M_o) * gnHam K (-M_e) (-M_o) := by
  have hconj := gamma3_mul_gnHam_mul_gamma3 K M_e M_o
  have hsq : (gamma3 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R) * gamma3 = 1 :=
    gamma3_sq
  calc
    gamma3 * (gnHam K M_e M_o * gnHam K M_e M_o) * gamma3
        = gamma3 * gnHam K M_e M_o * (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R) *
            gnHam K M_e M_o * gamma3 := by
              simp [Matrix.mul_assoc]
    _ = gamma3 * gnHam K M_e M_o * (gamma3 * gamma3) * gnHam K M_e M_o * gamma3 := by
          rw [hsq]
    _ = (gamma3 * gnHam K M_e M_o * gamma3) * (gamma3 * gnHam K M_e M_o * gamma3) := by
          simp [Matrix.mul_assoc]
    _ = (- gnHam K (-M_e) (-M_o)) * (- gnHam K (-M_e) (-M_o)) := by
          rw [hconj]
    _ = gnHam K (-M_e) (-M_o) * gnHam K (-M_e) (-M_o) := by
          rw [neg_mul_neg]

/-- Universal Gross–Neveu `ℤ₂` spectral/determinant invariance (`E(-φ) = E(+φ)`):
for every scalar `x : R` and arbitrary block mass operators `M_e, M_o`,
`det (H_GN(-M_e, -M_o)² + x • 1) = det (H_GN(M_e, M_o)² + x • 1)`. -/
theorem gnHam_det_sq_z2_sym (K : FiniteCochain3 R V E F T)
    (M_e : Matrix (V ⊕ F) (V ⊕ F) R) (M_o : Matrix (E ⊕ T) (E ⊕ T) R) (x : R) :
    ((gnHam K (-M_e) (-M_o)) * (gnHam K (-M_e) (-M_o)) +
        x • (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R)).det =
      ((gnHam K M_e M_o) * (gnHam K M_e M_o) +
        x • (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R)).det := by
  let G : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R := gamma3
  have hsq : G * G = 1 := gamma3_sq
  have hshift :
      G * (gnHam K M_e M_o * gnHam K M_e M_o +
            x • (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R)) * G =
        gnHam K (-M_e) (-M_o) * gnHam K (-M_e) (-M_o) +
          x • (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R) := by
    calc
      G * (gnHam K M_e M_o * gnHam K M_e M_o +
            x • (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R)) * G
          = G * (gnHam K M_e M_o * gnHam K M_e M_o) * G +
              x • (G * (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R) * G) := by
                simp [Matrix.mul_add, Matrix.add_mul]
      _ = gnHam K (-M_e) (-M_o) * gnHam K (-M_e) (-M_o) +
            x • (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R) := by
              rw [gnHam_sq_z2_conj K M_e M_o, Matrix.mul_one, hsq]
  rw [← hshift, Matrix.det_mul, Matrix.det_mul]
  have hGdet : G.det * G.det = 1 := by
    rw [← Matrix.det_mul, hsq, Matrix.det_one]
  calc
    G.det * (gnHam K M_e M_o * gnHam K M_e M_o +
        x • (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R)).det * G.det
        = (G.det * G.det) * (gnHam K M_e M_o * gnHam K M_e M_o +
            x • (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R)).det := by ring
    _ = (gnHam K M_e M_o * gnHam K M_e M_o +
          x • (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R)).det := by
            rw [hGdet, one_mul]

end ThreeDKahlerDirac

/-! ## 3. Exact 4D Skew-Hermitian Chiral Block Factorization (`B07` / `B10` / `B32` / `B35`) -/

section FourDSylvester

variable {R : Type*} [CommRing R]

/-- General rectangular Sylvester determinant identity over an arbitrary commutative ring `R`
(zero division): for any `A : Matrix m n R`, `C : Matrix n m R`, and `x : R`,
`x ^ |m| * det (C * A + x • 1) = x ^ |n| * det (A * C + x • 1)`. -/
theorem sylvester_det_mul {m n : Type*} [Fintype m] [Fintype n]
    [DecidableEq m] [DecidableEq n]
    (A : Matrix m n R) (C : Matrix n m R) (x : R) :
    x ^ Fintype.card m * (C * A + x • (1 : Matrix n n R)).det =
      x ^ Fintype.card n * (A * C + x • (1 : Matrix m m R)).det := by
  let M : Matrix (m ⊕ n) (m ⊕ n) R :=
    Matrix.fromBlocks (x • (1 : Matrix m m R)) A (-C) (1 : Matrix n n R)
  let U : Matrix (m ⊕ n) (m ⊕ n) R :=
    Matrix.fromBlocks (1 : Matrix m m R) 0 C (1 : Matrix n n R)
  let L : Matrix (m ⊕ n) (m ⊕ n) R :=
    Matrix.fromBlocks (1 : Matrix m m R) 0 C (x • (1 : Matrix n n R))
  have hMU : M * U =
      Matrix.fromBlocks (A * C + x • (1 : Matrix m m R)) A
        (0 : Matrix n m R) (1 : Matrix n n R) := by
    dsimp [M, U]
    simp [Matrix.fromBlocks_multiply, add_comm]
  have hLM : L * M =
      Matrix.fromBlocks (x • (1 : Matrix m m R)) A
        (0 : Matrix n m R) (C * A + x • (1 : Matrix n n R)) := by
    dsimp [L, M]
    simp [Matrix.fromBlocks_multiply, add_comm]
  have hMdet : M.det = (A * C + x • (1 : Matrix m m R)).det := by
    have h := congrArg Matrix.det hMU
    rw [Matrix.det_mul] at h
    have hU : U.det = 1 := by
      simp [U, Matrix.det_fromBlocks_zero₁₂]
    rw [hU, mul_one] at h
    simpa [Matrix.det_fromBlocks_zero₂₁] using h
  have hLdet : x ^ Fintype.card n * M.det =
      x ^ Fintype.card m * (C * A + x • (1 : Matrix n n R)).det := by
    have h := congrArg Matrix.det hLM
    rw [Matrix.det_mul] at h
    have hL : L.det = x ^ Fintype.card n := by
      simp [L, Matrix.det_fromBlocks_zero₁₂]
    rw [hL] at h
    simpa [Matrix.det_fromBlocks_zero₂₁, Matrix.det_smul, mul_comm,
      mul_left_comm, mul_assoc] using h
  rw [hMdet] at hLdet
  simpa [mul_comm] using hLdet.symm

/-- Equal-dimension Sylvester identity for ALL `x : R` (including `x = 0`) over ANY commutative
ring `R` (via polynomial lifting and coefficient cancellation of `X ^ k`):
if `|m| = |n|`, then `det (C * A + x • 1) = det (A * C + x • 1)`. -/
theorem sylvester_det_mul_of_card_eq {m n : Type*} [Fintype m] [Fintype n]
    [DecidableEq m] [DecidableEq n]
    (A : Matrix m n R) (C : Matrix n m R)
    (hsq : Fintype.card m = Fintype.card n) (x : R) :
    (C * A + x • (1 : Matrix n n R)).det =
      (A * C + x • (1 : Matrix m m R)).det := by
  let AP : Matrix m n (Polynomial R) := A.map Polynomial.C
  let CP : Matrix n m (Polynomial R) := C.map Polynomial.C
  let X : Polynomial R := Polynomial.X
  have hmul :
      X ^ Fintype.card m * (CP * AP + X • (1 : Matrix n n (Polynomial R))).det =
      X ^ Fintype.card m * (AP * CP + X • (1 : Matrix m m (Polynomial R))).det := by
    have hs := sylvester_det_mul AP CP X
    simpa [hsq] using hs
  have hpoly :
      (CP * AP + X • (1 : Matrix n n (Polynomial R))).det =
      (AP * CP + X • (1 : Matrix m m (Polynomial R))).det := by
    apply Polynomial.ext
    intro i
    have hc := congrArg (fun f : Polynomial R => f.coeff (i + Fintype.card m)) hmul
    change (X ^ Fintype.card m * (CP * AP + X • (1 : Matrix n n (Polynomial R))).det).coeff
        (i + Fintype.card m) =
      (X ^ Fintype.card m * (AP * CP + X • (1 : Matrix m m (Polynomial R))).det).coeff
        (i + Fintype.card m) at hc
    rw [Polynomial.coeff_X_pow_mul _ (Fintype.card m) i,
      Polynomial.coeff_X_pow_mul _ (Fintype.card m) i] at hc
    exact hc
  let ev := Polynomial.evalRingHom x
  have hmapA : AP.map ev = A := by
    ext i j
    simp [AP, ev, Matrix.map_apply]
  have hmapC : CP.map ev = C := by
    ext i j
    simp [CP, ev, Matrix.map_apply]
  have hmapXn : (X • (1 : Matrix n n (Polynomial R))).map ev = x • (1 : Matrix n n R) := by
    ext i j
    by_cases hij : i = j <;> simp [X, ev, hij]
  have hmapXm : (X • (1 : Matrix m m (Polynomial R))).map ev = x • (1 : Matrix m m R) := by
    ext i j
    by_cases hij : i = j <;> simp [X, ev, hij]
  have hevalL :
      ev.mapMatrix (CP * AP + X • (1 : Matrix n n (Polynomial R))) =
        C * A + x • (1 : Matrix n n R) := by
    rw [RingHom.mapMatrix_apply,
      Matrix.map_add (fun a => ev a) (fun a b => map_add ev a b),
      Matrix.map_mul, hmapC, hmapA, hmapXn]
  have hevalR :
      ev.mapMatrix (AP * CP + X • (1 : Matrix m m (Polynomial R))) =
        A * C + x • (1 : Matrix m m R) := by
    rw [RingHom.mapMatrix_apply,
      Matrix.map_add (fun a => ev a) (fun a b => map_add ev a b),
      Matrix.map_mul, hmapA, hmapC, hmapXm]
  have heval := congrArg ev hpoly
  rw [RingHom.map_det, RingHom.map_det, hevalL, hevalR] at heval
  exact heval

/-- Domain-free, `x = 0`-inclusive strengthening of `D_KD_sq_det_eq_susy_sq`:
over ANY commutative ring `R`, whenever `|V| + |F| = |E| + |T|` (`χ = 0`), for ALL `x : R`
(including `x = 0`), `det (D_KD² + x • 1) = (det (Δ₁ + x • 1) * det (Δ₃ + x • 1)) ^ 2`. -/
theorem D_KD_sq_det_eq_susy_sq_all {V E F T : Type*}
    [Fintype V] [Fintype E] [Fintype F] [Fintype T]
    [DecidableEq V] [DecidableEq E] [DecidableEq F] [DecidableEq T]
    (K : FiniteCochain3 R V E F T)
    (hchi : Fintype.card V + Fintype.card F = Fintype.card E + Fintype.card T)
    (x : R) :
    (D_KD K * D_KD K + x • (1 : Matrix ((V ⊕ F) ⊕ (E ⊕ T)) ((V ⊕ F) ⊕ (E ⊕ T)) R)).det =
      ((K.delta1 + x • (1 : Matrix E E R)).det * (K.delta3 + x • (1 : Matrix T T R)).det) ^ 2 := by
  have hcard : Fintype.card (E ⊕ T) = Fintype.card (V ⊕ F) := by
    simp [Fintype.card_sum, hchi]
  have hsylv := sylvester_det_mul_of_card_eq (oddEvenOp K) (oddEvenOp K)ᵀ hcard x
  rw [oddEvenOp_transpose_mul_self, oddEvenOp_mul_transpose_self] at hsylv
  have h1VF :
      (1 : Matrix (V ⊕ F) (V ⊕ F) R) =
        Matrix.fromBlocks (1 : Matrix V V R) 0 0 (1 : Matrix F F R) := by
    simp [Matrix.fromBlocks_one]
  have h1ET :
      (1 : Matrix (E ⊕ T) (E ⊕ T) R) =
        Matrix.fromBlocks (1 : Matrix E E R) 0 0 (1 : Matrix T T R) := by
    simp [Matrix.fromBlocks_one]
  rw [h1VF, h1ET] at hsylv
  simp only [Matrix.fromBlocks_smul, smul_zero, Matrix.fromBlocks_add, add_zero,
    Matrix.det_fromBlocks_zero₂₁] at hsylv
  rw [D_KD_sq_add_smul_det]
  calc
    (K.delta0 + x • (1 : Matrix V V R)).det *
        (K.delta1 + x • (1 : Matrix E E R)).det *
        (K.delta2 + x • (1 : Matrix F F R)).det *
        (K.delta3 + x • (1 : Matrix T T R)).det
        = ((K.delta0 + x • (1 : Matrix V V R)).det *
            (K.delta2 + x • (1 : Matrix F F R)).det) *
          ((K.delta1 + x • (1 : Matrix E E R)).det *
            (K.delta3 + x • (1 : Matrix T T R)).det) := by ring
    _ = ((K.delta1 + x • (1 : Matrix E E R)).det *
            (K.delta3 + x • (1 : Matrix T T R)).det) ^ 2 := by
          rw [hsylv]
          ring

end FourDSylvester

section FourDSkewHermitian

variable {R : Type*} [CommRing R] [StarRing R]
variable {Pos Neg : Type*}

/-- The 4D chiral skew-Hermitian Dirac operator on `Pos ⊕ Neg`:
`D₄(B) = [[0, -Bᴴ], [B, 0]]`. -/
def D4 (B : Matrix Neg Pos R) : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R :=
  Matrix.fromBlocks (0 : Matrix Pos Pos R) (-Bᴴ) B (0 : Matrix Neg Neg R)

/-- The 4D chiral grading involution `Γ₄ = diag(+I_Pos, -I_Neg)`. -/
def gamma4 {R : Type*} [CommRing R]
    {Pos Neg : Type*} [DecidableEq Pos] [DecidableEq Neg] :
    Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R :=
  Matrix.fromBlocks (1 : Matrix Pos Pos R) 0 0 (-1 : Matrix Neg Neg R)

/-- Exact skew-Hermiticity of the 4D chiral Dirac operator: `(D₄ B)ᴴ = - D₄ B`. -/
theorem D4_conjTranspose (B : Matrix Neg Pos R) :
    (D4 B)ᴴ = - D4 B := by
  simp [D4, Matrix.fromBlocks_conjTranspose, Matrix.fromBlocks_neg]
  ext i j
  simp

variable [Fintype Pos] [Fintype Neg] [DecidableEq Pos] [DecidableEq Neg]

/-- Exact 4D chiral anticommutation: `D₄(B) Γ₄ + Γ₄ D₄(B) = 0`. -/
theorem D4_anticomm_gamma4 (B : Matrix Neg Pos R) :
    D4 B * gamma4 + gamma4 * D4 B = 0 := by
  simp [D4, gamma4, Matrix.fromBlocks_multiply, Matrix.fromBlocks_add, Matrix.fromBlocks_zero]

/-- Exact chiral block-diagonalization of the massive 4D Hermitian operator
`(D₄(B) + m • 1)ᴴ * (D₄(B) + m • 1)` for any self-adjoint scalar mass `m` (`star m = m`). -/
theorem D4_add_mass_normal (B : Matrix Neg Pos R) (m : R) (hm : star m = m) :
    (D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R))ᴴ *
      (D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R)) =
    Matrix.fromBlocks
      (Bᴴ * B + (m * m) • (1 : Matrix Pos Pos R)) 0
      0 (B * Bᴴ + (m * m) • (1 : Matrix Neg Neg R)) := by
  have h1 :
      (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R) =
        Matrix.fromBlocks (1 : Matrix Pos Pos R) 0 0 (1 : Matrix Neg Neg R) := by
    simp [Matrix.fromBlocks_one]
  have hconj :
      (D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R))ᴴ =
        - D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R) := by
    rw [Matrix.conjTranspose_add, D4_conjTranspose, Matrix.conjTranspose_smul,
      Matrix.conjTranspose_one, hm]
  have hsq :
      (- D4 B) * (D4 B) =
        Matrix.fromBlocks (Bᴴ * B) 0 0 (B * Bᴴ) := by
    simp [D4, Matrix.fromBlocks_neg, Matrix.fromBlocks_multiply]
    constructor <;> (ext i j; simp)
  calc
    (D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R))ᴴ *
        (D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R))
        = (- D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R)) *
            (D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R)) := by
              rw [hconj]
    _ = (- D4 B) * (D4 B) + (m * m) • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R) := by
          simp [Matrix.add_mul, Matrix.mul_add, smul_smul, add_assoc]
    _ = Matrix.fromBlocks (Bᴴ * B) 0 0 (B * Bᴴ) +
          (m * m) • Matrix.fromBlocks (1 : Matrix Pos Pos R) 0 0 (1 : Matrix Neg Neg R) := by
            rw [hsq, h1]
    _ = Matrix.fromBlocks
          (Bᴴ * B + (m * m) • (1 : Matrix Pos Pos R)) 0
          0 (B * Bᴴ + (m * m) • (1 : Matrix Neg Neg R)) := by
            simp only [Matrix.fromBlocks_smul, smul_zero, Matrix.fromBlocks_add, add_zero]

/-- Exact chiral sector determinant equality for any balanced 4D chiral block `B : Matrix Neg Pos R`
(`|Pos| = |Neg|`) and ANY scalar shift `x : R` (including `x = 0`):
`det (Bᴴ * B + x • 1) = det (B * Bᴴ + x • 1)`. -/
theorem sylvester_det_conjTranspose_mul_eq (B : Matrix Neg Pos R)
    (hsq : Fintype.card Pos = Fintype.card Neg) (x : R) :
    (Bᴴ * B + x • (1 : Matrix Pos Pos R)).det =
      (B * Bᴴ + x • (1 : Matrix Neg Neg R)).det :=
  sylvester_det_mul_of_card_eq B Bᴴ hsq.symm x

/-- Exact 4D chiral determinant square pairing (`B07` / `B10` / `B32` / `B35`):
over any commutative star ring `R`, when `|Pos| = |Neg|` (preserved on every time-evolving
4D Pachner spacetime slice since `2 ↔ 3` moves preserve `χ = 0`) and `star m = m`, for ALL `m : R`:
`det ((D₄(B) + m • 1)ᴴ * (D₄(B) + m • 1)) = (det (Bᴴ * B + (m * m) • 1)) ^ 2`. -/
theorem D4_chiral_det_square_pairing (B : Matrix Neg Pos R)
    (hsq : Fintype.card Pos = Fintype.card Neg) (m : R) (hm : star m = m) :
    ((D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R))ᴴ *
      (D4 B + m • (1 : Matrix (Pos ⊕ Neg) (Pos ⊕ Neg) R))).det =
    ((Bᴴ * B + (m * m) • (1 : Matrix Pos Pos R)).det) ^ 2 := by
  rw [D4_add_mass_normal B m hm, Matrix.det_fromBlocks_zero₂₁,
    ← sylvester_det_conjTranspose_mul_eq B hsq (m * m)]
  ring

end FourDSkewHermitian

end KahlerDiracPairing
end WolframGauge
