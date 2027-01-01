# Emergent Standard Model Gauge Structure, Coupling Normalization Bounds, and Testable Phenomenology on Dynamically Rewritten Discrete Spacetimes

**Author:** Michael C Welnick  
**Version:** 1.0.1 — 2027-01-01  
**Code & Formal Proofs License:** Apache-2.0 · **Report & Data License:** CC-BY-4.0  
**Verification Backbone:** `2,136` append-only experimental ledger records (`34` sweeps), `29` Wolfram Engine 14.3 symbolic/60–80-digit cross-checks, and `17` Lean 4 / Mathlib `v4.29.1` modules (`2,167` audited declarations / `2,106` explicit theorems & lemmas, `37,651` lines, `0 sorryAx`, `0 native_decide`).

---

## Abstract

We present a reproducible computational and formally verified investigation of gauge-field emergence, chiral matter dynamics, gauge-coupling normalization bounds, and falsifiable phenomenology on irregular, dynamically rewritten 3+1-dimensional discrete simplicial spacetimes (closed orientable 3-manifolds $T^3$, $S^3$, $\mathbb{R}P^3$, and $\Sigma_2 \times S^1$ evolving under local Pachner moves). The study is organized into three coupled pillars:

1. **Emergent Gauge Structure & Zero-Dial Co-Evolution (Track 1):** We identify the exact structural conditions—zero-boundary topology (`bdyF = 0`) and local coordination regulation (`CV ≤ 0.355`)—under which irregular and actively time-evolving 4D simplicial spacetimes sustain a sharp deconfined compact $U(1)$ Coulomb phase (`R² = 0.99995–0.99999` vs. exact 3D $1/r$, exact zero Ewald photon mass `m_γ = 0.000`) simultaneously alongside confining 2-color $SU(2)$ and 3-color $SU(3)$ Yang–Mills sectors (`8.9×–19.7×` cold-$T$ string-tension ratios, exact $\mathbb{Z}_3$ center symmetry, and monotonic asymptotic-freedom $T$-scaling). Removing all bare gauge couplings ($\beta_0 \equiv 0$), all bare gravitational action ($\lambda_R \equiv 0$), and all hard coordination caps, we demonstrate that unquenched Kähler–Dirac fermions simultaneously self-heal chaotic manifolds and co-evolve the full 5-multiplet 1-generation Standard Model gauge structure $(U(1)\times SU(2)\times SU(3))/\mathbb{Z}_6$ out of pure disorder—exhibiting both the exact Tong $\mathbb{Z}_6$ global quotient and the liberated force hierarchy $U(1) > SU(2) > SU(3)$ (`+5.3σ` to `+49.9σ` over matched nulls across $S^3$ and $\mathbb{Z}_2$-torsion $\mathbb{R}P^3$). In parallel, pure-emergence (zero gauge-fiber) chiral rewrite rules and self-consistent Gross–Neveu solitons produce localized non-Abelian $SO(3)/SO(4)/SO(6)/SO(8)$ Wilczek–Zee curvature and `100%` gapless-mediated 2D/3D dynamical gravitational mergers across four closed 3-manifolds.
2. **Gauge-Coupling Normalization Bounds & Selection No-Go Theorems (Track 2):** We prove computationally and formally in Lean 4 a sharp separation between **dimensionless gauge ratios**—exact weak-coupling $\sin^2\theta_W = 3/8$, $g_3^2/g_2^2 = 1$, and simultaneous 2-step `L = 8⁴` Georgi–Quinn–Weinberg running (`dB_GQW = 0.55 ± 0.05` vs. exact 1-loop `1/2` for an $SU(5)$ `5`-plet)—and the **unconstrained overall UV gauge normalization**. We rigorously falsify five prominent parameter-free coupling-selection proposals (`N-DE#1`–`#5`): local grand-canonical Multiple Point Principle (MPP) self-tuning, zero-fiber Wilczek–Zee stiffness rigidity, discrete 4D Weyl spin-2 gravity-induced asymptotic safety across all three Standard Model gauge groups ($U(1), SU(2), SU(3)$), and discrete spectral-action scale locking / free-fermion mutual-information universality.
3. **Most Promising Physical Experiments & Real-World Constraints (Track 3):** Mapping discrete-spacetime observables directly onto verified 2020–2025 experimental bounds (BMV, KamLAND-Zen 800, LEGEND-200, HL-LHC/FCC, NA64, Belle II, milliQan, MoEDAL, LHAASO 2024, IXPE, MICROSCOPE 2022, and PSI nEDM), we establish seven dimensionless phenomenological predictions and exclusions (`PH1`–`PH7`), including an exact BMV entanglement threshold ($\mathcal{W} = 2\eta, \eta_{\text{crit}} = 1/2$), a 14-order-of-magnitude MICROSCOPE exclusion of scalar condensate-depletion gravity, LHAASO's mandate for geometric barycentric DEC Hodge stars (`★₁, ★₂`), an anti-MSSM / BSM light-scalar ceiling from zero-gravity spacetime stability, zero-dial Holdom dark-photon & Tong $\mathbb{Z}_6$ millicharge portals, and 16-state $SO(10)$ Majorana $\nu_R$ Type-I seesaw condensation.

### Explicit Scope Boundaries

- **Unfixed UV scale:** Dimensionless gauge ratios and scaling signs are fixed, while the absolute UV lattice spacing $a$ and overall bare gauge normalization remain unconstrained inputs (formally proved in `NormalizationBounds.lean` and `PauliVillarsAndSpectralNormalization.lean`). Consequently, this work makes **no** unanchored GeV-scale particle-mass predictions.
- **Gauge fibers & fermion representations:** Zero-dial ($\beta_0 \equiv 0, \lambda_R \equiv 0$) co-evolution removes bare Yang–Mills and Einstein–Hilbert actions, while gauge link groups and anomaly-free fermion representations are specified in $D_{\text{KD}}[U_1, U_2, U_3, M]$. Pure zero-fiber emergent curvature fails coupling rigidity (`N-DE#2`).
- **Open negative results:** All 43 falsified hypotheses and dead ends encountered during this investigation are reported transparently in [`docs/FALSIFICATIONS.md`](./docs/FALSIFICATIONS.md).

---

## 1. Framework & Verification Standards

### 1.1 Discrete Simplicial Spacetime & Matter Operators

We model 3+1D discrete spacetimes as closed, consistently oriented simplicial 3-manifolds $M^3$ ($\partial M^3 = \emptyset$, Euler characteristic $\chi(M^3) = 0$) crossed with a discrete Euclidean time circle $S^1(T)$—including both static-slice stacks and actively time-evolving 4D histories (`dyn4d`) where `12%–26.5%` of 3D tetrahedra rewrite via local `2↔3` Pachner moves between consecutive slices. Tested topologies span the 3-torus $T^3$ ($\beta_1 = 3$), the simply connected 3-sphere $S^3$ ($\beta_1 = 0$), pure $\mathbb{Z}_2$-torsion real projective space $\mathbb{R}P^3$ ($H_1 = \mathbb{Z}_2$), and higher-genus $\Sigma_2 \times S^1$ ($\beta_1 = 5$).

Key discrete operators used across all three tracks include:
- **Discrete Exterior Calculus (DEC):** Coboundary operators $d_0, d_1, d_2$ ($d_{k+1} d_k = 0$), Hodge Laplacians $\Delta_k = d_k^\dagger d_k + d_{k-1} d_{k-1}^\dagger$, metric-weighted barycentric Hodge stars $(\star_1, \star_2)$, and the alternating Alexander–Whitney `CochainCup` product for exact Chern–Simons helicity $\mathcal{H} = \int A \cup dA$ and topological charge $Q_{\text{top}} = \int F \cup F$.
- **Simplicial Kähler–Dirac Fermions:** The exact cochain Dirac operator $D_{3+1}(U) = \bigoplus_t D_{\text{KD}}^{(3)}(U_s(t)) + \Gamma_3 \otimes \nabla_t(U_t)$ acting on $\Omega^\bullet(M^3)$ with exact chiral anticommutation $\{D_{3+1}, \Gamma_4\} = 0$ and the exact closed-3-manifold determinant identity (`SusyHodgeDet.lean`):
  $$\ln\det(D_{\text{KD}}^2 + m^2) = 2\big[\ln\det(\Delta_1 + m^2) + \ln\det(\Delta_3 + m^2)\big].$$
- **Exact Dynamical Algorithms:** Vectorized compact $U(1)$, $SU(2)$ (quaternion), and $SU(3)$ (Cabibbo–Marinari + Gram–Schmidt) Monte Carlo; velocity-Verlet, Hasenbusch mass-preconditioned, Omelyan `2MN`, and 4th-order `4MN4FP_in2` Hybrid Monte Carlo (HMC); and exact-detailed-balance (`revErr = 0.0`) `2↔3` Reversible-Jump MCMC (RJ-MCMC) for dynamical geometry backreaction.

### 1.2 Four-Gate Promotion Standard

Every headline claim in Sections 2–4 passed all four mandatory gates (detailed in [`docs/METHODOLOGY.md`](./docs/METHODOLOGY.md)):
1. **Exact Calibration & $>5\sigma$ Null Dominance:** Passes machine-precision gauge invariance (`< 1e-13`), analytic/FD gradient, symplectic reversibility, Creutz ($\langle e^{-\Delta H}\rangle \approx 1$), and RJ-MCMC detailed balance gates, and beats matched stratified nulls (exact-$(P/L, \text{CV})$ random 2-complexes, `nswap = 150,000` Maslov–Sneppen rewired graphs, random-orientation complexes, or classical LOCC baselines) by **$>5\sigma$**.
2. **Multi-Scale / Multi-Topology Survival:** Persists or sharpens across $\ge 3$ system sizes, temporal extents, or closed 3-manifold topologies.
3. **Independent Cross-Validation:** Confirmed by a second independent observable, an independent **Wolfram Engine 14.3** symbolic/60–80-digit calculation (`data/wolfram_crosschecks/`), and/or a machine-checked **Lean 4** proof (`formal/WolframGauge/`).
4. **Honest Scope Boundary:** Strictly dimensionless observables with explicit input/caveat accounting.

---

## 2. Track 1 — Emergent Gauge Theory, Chiral Matter, and Spacetime Co-Evolution

Across 28 sweeps (`1,326` ledger records, `23` Wolfram Engine 14.3 cross-checks, and `13` Lean 4 modules totaling `1,642` audited declarations), Track 1 establishes five major structural pillars:

### 2.1 Necessary & Sufficient Conditions for 4D Photons and Non-Abelian Confinement
After `0 / 36` open-boundary 4-ary foams (`bdyF = 58%–88%`) survived Imry–Ma disorder rounding, `gauge-005`–`gauge-012` isolated the exact structural threshold for 4D gauge survival on irregular dynamically rewritten spacetimes:
- **Exact Structural Criterion:** **(1) Zero-boundary closed 3-manifold topology (`bdyF = 0.000`, $\chi = 0$)** AND **(2) local coordination-tail regulation (`CV ≤ 0.355`)**, achievable via strictly local degree bounds (`local_strict_ke8_zv16_T3`, zero global annealing), cap-free 4D Regge gravity (`B22`), or zero-gravity unquenched Kähler–Dirac fermions (`B26`, `B54`).
- **4D Compact $U(1)$ Coulomb Survival & Exact 5-Nine $1/r$ Law:** On `local_strict_ke8_zv16_T3` (`77%` rewritten), specific heat diverges monotonically across 3 sizes (`C_V^{max} = 3.40 → 5.77 → 11.87`, `30.1×` DeGrand–Toussaint monopole collapse, `+265.4σ` over exact-$(P/L,\text{CV})$ nulls). Dividing out exact single-site Polyakov self-energies yields the exact 3D slice $1/r$ Coulomb potential to five nines (**`R² = 0.99995–0.99999`**, `+15.3σ..+18.0σ`, zero anomalous scale running `L/S ≈ 1.00`, WL 14.3 `1.11e-16`). Volume-matched 14-neighbor Freudenthal Ewald fitting confirms exact zero photon mass **`m_γ = 0.000`** (`R² = 0.999977`, `ΔAIC_exp = +54.8`, WL 14.3 `2.21e-17`) alongside gapless transverse Hodge-1 scaling and conserved $H^1$ cohomology.
- **Simultaneous Abelian Deconfinement vs. Non-Abelian $SU(2)$ & 3-Color $SU(3)$ Confinement:** On the **exact same** irregular and actively time-evolving 4D complexes, Abelian $U(1)$ stays locked at a bulk transition ($\beta_c \approx 0.645$) and deconfines, whereas $SU(2)$ and 3-color $SU(3)$ confine with monotonic asymptotic-freedom $T$-scaling (`T = 4 → 12` for $SU(2)$; `T = 4 → 10` for $SU(3)$: $\beta_{\text{deconf}}^{SU(3)} = 3.73 \to 5.18$ on `local_strict` and `3.74 → 5.35` on time-evolving `dyn4d`), exact $\mathbb{Z}_3$ center locking ($\cos(3\arg L) \to 0.9996$, WL 14.3 `4.4e-17`), and cold-$T=8$ resolved string-tension ratios of **`8.9×–19.7×`** ($SU(3)$) and **`10×–34×`** ($SU(2)$). Unregulated hub-heavy controls (`CV = 0.48`) fail **both** sectors—collapsing $U(1)$ $C_V^{\max}$ (`3.59 → 1.16`) and leaking $SU(3)$ confinement (`+7.14σ` upward `|L|` drift).
- **Topological Charge Split (`CochainCup`):** Exact Alexander–Whitney `Q_top = (1/4π²) ∫ F ∪ F` (matching `InfraGeometry` `DifferentialForms.wl` to `0.0` in WL 14.3) collapses by `16,531×` to `>35,000×` in the $U(1)$ Coulomb phase while surviving in non-Abelian $SU(2)$ (`~1,000×` excess at weak coupling).

### 2.2 Live Unquenched Kähler–Dirac Matter Across Topologies & Time-Evolving 4D Spacetimes
Exact unquenched HMC (`U(1)`, `SU(2)`, and 3-color `SU(3)`—verified to `< 1e-13` reversibility, Creutz `0.994–1.011`, and 80-digit WL 14.3 identities) demonstrates:
- **Dynamical Vacuum-Polarization Screening & Chiral Restoration:** Live $U(1)$ fermions shift $\beta_c$ downward (`Δβ_c = -0.078` to `-0.104`, `+10.3σ..+15.2σ` over rewired HMC nulls) across 3 volumes, toward the chiral limit (`m = 0.20 → 0.08`), and **even while `13.8%–22.4%` of 3D tetrahedra actively rewrite between time slices** (`5/5 STRUCTURAL_SIGNAL`, WL 14.3 `3.14e-16`).
- **Non-Abelian Banks–Casher Mass Generation & Opposite $\mathbb{Z}_2$-Torsion Response:** Across $T^3$, $S^3$, $\Sigma_2\times S^1$, and pure $\mathbb{Z}_2$-torsion $\mathbb{R}P^3$, confining $SU(2)$ and $SU(3)$ collapse the cold-$T=10$ Dirac gap (`5.95×–103.4×`) and generate spontaneous chiral condensates, while live quarks explicitly break $\mathbb{Z}_2$/$\mathbb{Z}_3$ center symmetry (`+17.7σ` to `+254.6σ`). On $\mathbb{Z}_2$-twisted $\mathbb{R}P^3$, flat torsion gaps Abelian QED (`3.22×`, `ρ(0)` down `20×`, exact rational WL 14.3 proof) while confining QCD remains `100%` immune (`ρ(0) = 0.004805`).

### 2.3 Cap-Free Self-Healing Gravity & Pure-Emergence Non-Abelian Holonomy
- **Cap-Free 4D Regge Gravity (`B22`) & Zero-Gravity Fermion Smoothing (`B26`):** Purely local 4D hinge curvature (`revErr = 0.0`, zero caps) heals rough manifolds (`CV: 0.43–0.61 → 0.336–0.348`, `-11.4σ..-39.6σ`) and simultaneously restores 4D $U(1)$ photons (`+148.5σ`, `448×` monopole drop) and 3-color $SU(3)$ confinement (`7.14×` leak cure). Remarkably, **even with zero bare gravity ($\lambda_R \equiv 0$)**, unquenched Kähler–Dirac fermions alone heal rough hubs across $T^3$, $\mathbb{R}P^3$, and $S^3$ (`-9.6σ` to `-30.9σ`), cutting $SU(3)$ hub leakage `3.90×` (`-7.8σ`).
- **Pure-Emergence Non-Abelian Holonomy (Zero Gauge Dials):**
  - *Discrete:* The 4-cycle chiral swap `cyc4_twist_swap` generates manifold-selective non-Abelian spatial-loop holonomy (`|G| ≥ 240`, WL 14.3 `{6, 24, 120}`) on irregular closed $T^2$ (`+14.97σ`) and irregular 3D $T^3$ (`+9.17σ`) while rewired random nulls decay as $O(1/V)$.
  - *Continuous & Zero-Scaffold:* Closed local `2↔3` Pachner loops span full continuous $\mathfrak{so}(3)$ and $\mathfrak{so}(5)$ Wilczek–Zee holonomy on $\mathcal{H}^1(M^3)$; self-consistent translation-invariant 2D and 3D Gross–Neveu solitons (zero external mass walls) generate localized non-Abelian $SO(3)$, $SO(4)$, $SO(6) \cong SU(4)$ (`15/15` gens, `607.9M×`), and composite dimer $SO(8)$ (`28/28` gens, `2.71M×`) curvature, sculpt positive-curvature wells out of flat space (`128/128` chains, $p < 10^{-38}$), and undergo **`100%` (`24/24`) gapless-mediated dynamical 3D two-soliton gravitational mergers** across $T^3$ (`3×3×3`, `3×3×6`, `4×4×4`) and $\mathbb{R}P^3$ (`-49σ` to `-1,429σ` vs. massive/entropic/repulsive controls).

### 2.4 Simultaneous Zero-Dial (`β₀ ≡ 0, λ_R ≡ 0`, Zero Caps) Standard Model Co-Evolution Out of Chaos
Eliminating **both** bare Yang–Mills couplings ($\beta_0 \equiv 0$) and bare gravity ($\lambda_R \equiv 0$) without hard coordination caps (`gauge-020`–`gauge-028`):
- **Single-Group Sakharov Emergence:** Purely fermion-induced dynamics at $\beta_0 \equiv 0$ births a deconfined $U(1)$ Coulomb phase (`R² = 0.99996` on $L=4$, `130×–33,329×` monopole collapse), confining $SU(2)$ and 3-color $SU(3)$ (`L = 4, T = 6` string tension $\sigma_{12} = +0.0199 \pm 0.0035$ [`+5.71σ`], $\sigma_{13} = +0.0370 \pm 0.0050$ [`+7.39σ`]), `4/4` cold-$T=10$ Banks–Casher observables (`5.6σ–27.8σ`), multi-$T$ (`T = 4 → 10`) asymptotic-freedom scaling with live `N_f = 38` deconfinement tunneling matching pure Yang–Mills to `0.5%` (`5.461` vs. `5.490`), and smooth volume-invariant crossovers verified down to `m = 0.10` (`32/32` Hasenbusch+`2MN` chains).
- **Full 5-Multiplet 1-Generation SM & Tong $\mathbb{Z}_6$ Global Quotient (`B60`, `B63`, `B66`, `B69`):** Starting from chaotic `(M_rough, U_Haar)` on both $S^3$ and $\mathbb{Z}_2$-torsion $\mathbb{R}P^3$, exact alternating joint `(U_1, U_2, U_3, M)` RJ-MCMC simultaneously heals spacetime (`cv_zv` paired `-71.57σ`) and lights up all five Standard Model fermion channels `(q_L, u_R, d_R, ℓ_L, e_R)` (`+6.4σ..+37.6σ` vs. tight-Creutz nulls):
  - Under exact Tong (`arXiv:1705.01853`) hypercharges, all three bare non-$\mathbb{Z}_6$ plaquettes stay identically zero (`|z| ≤ 2.4σ`) while all $\mathbb{Z}_6$-invariant SM composites condense—dynamically realizing the exact $(U(1)\times SU(2)\times SU(3))/\mathbb{Z}_6$ global gauge quotient.
  - Breaking the $\mathbb{Z}_6$ quotient unlocks a sharp cascade knee (`P_{U(1)} ≈ 0.62–0.65`) and simultaneously liberates all three bare forces in the exact physical hierarchy **`U(1) > SU(2) > SU(3)`** across `N = 3` matched seeds (`S³`: `U(1) 0.787 [+45.2σ] > SU(2) 0.146 [+11.9σ] > SU(3) 0.063 [+5.6σ]`; `ℝP³`: `U(1) 0.897 [+49.9σ, up to 22,584× mono] > SU(2) 0.204 [+14.2σ] > SU(3) 0.086 [+11.1σ]`, with `+57%` to `+90%` live spacetime-healing amplification over frozen rough controls and colder-$T=6$ 4-shell `1/r` Coulomb closure `R² = 0.9873` on healed $\mathbb{R}P^3$).

---

## 3. Track 2 — Gauge-Coupling Normalization Bounds & Selection No-Go Theorems

Track 2 (`norm-001`–`norm-004`, `469` ledger records, `4` Wolfram Engine 14.3 cross-checks, `4` Lean 4 modules totaling `525` audited declarations) investigates whether any parameter-free discrete mechanism fixes absolute gauge couplings—cleanly separating what symmetry/RG dynamics *does* fix from what it *cannot* fix.

### 3.1 Positive Normalization & Non-Perturbative Running Results
1. **Exact Weak-Coupling Ratios vs. Strong-Coupling Shielding (`NH3`, `NH7`):** Across 6 closed 3-manifolds ($S^3, \mathbb{R}P^3$, Freudenthal, `pachner_2rule`, `local_strict`, rough), degenerate-mass induced SM couplings satisfy exact perturbative ratios $\sin^2\theta_W = 3/8$ and $g_3^2/g_2^2 = 1$ to `5.6e-17`. At strong coupling ($\beta_0 \equiv 0$), live 5-multiplet HMC exhibits `-9.0σ` to `-18.2σ` cross-group shielding compressing $\sin^2\theta_W \in [0.319, 0.393]$ and depressing $g_3^2/g_2^2 \approx 0.51\text{–}0.65$; crossing the non-Abelian crossover ($b_0 > 0.45$) snaps both $S^3$ and $\mathbb{R}P^3$ straight onto exact `(3/8, 1.0)`.
2. **Simultaneous Non-Perturbative 3-Group Georgi–Quinn–Weinberg Running (`NH11`, `NH15`):** Starting from exact bare `(3/8, 1.0)` on $L = 8^4$, 2-step real-space blocking (`b = 1 → 2 → 4`) drives **$\sin^2\theta_W$ strictly downward (`-5.3σ..-53.5σ`) AND $g_3^2/g_2^2$ strictly upward (`+6.2σ..+66.0σ`)** simultaneously. With a live $SU(5)$-complete `5`-plet `(1,3)_{q=2} ⊕ (2,1)_{q=3}`, the running ratio hits **`dB_GQW(1→2) = 0.551 ± 0.052`** (within `1.0σ` of exact 1-loop `1/2`, cleanly separated from incomplete `quarks_only` and `leptons_only`), while $\alpha_{\text{EM}}^{-1}(b=4)$ shifts strictly linearly with the bare UV coupling $b_0$ (`32.2 → 101.8`)—directly exposing the UV Normalization Wall.
3. **Observer-Foliation Dichotomy (`NH6`):** On identical 4D gauge configurations, equi-scale causal foliations (`F1..F5`, real `setreplace` DAGs `OSI = 0.73%–3.94%`, bounded simplicial slicings) preserve $\alpha_{\text{eff}}$ (`|z| ≤ 2.7σ`), whereas coarse-graining observers (`b = 1 → 2 → 4`) break invariance by `-17.6σ` to `-298.8σ` unless tuned to a scale-invariant fixed point.
4. **Pauli–Villars UV Taming & Conformal-Window Step Scaling (`NH13`):** Hasenfratz bosonic Pauli–Villars fields (`4PV/8PV`) boost bare plaquettes `+9.2%..+15.8%` and cut CG iterations `-18%..-23%` across $SU(2)$ and $SU(3)$; paired hot+cold $L = 4, 6, 8$ step-scaling isolates disjoint confining $N_f = 4$ blowup (`>22σ`), equilibrates IR-free $N_f = 12$ at $L=4$ (`0.75σ`), and quantifies the $\tau_{\text{IR}} \propto L^2$ thermalization wall at $N_f = 8$.
5. **Extensive-Constraint Origin Map (`NH1`, `NH10`):** Pinning to a phase boundary via Froggatt–Nielsen extensive constraints works for both plaquette energy (`+6.0σ..+9.6σ`) and quantized topological monopole density (`L = 8⁴`, razor-flat tie-line `span = 0.0173`, `1.66×` slab coexistence), fails for fixed global $Q_{\text{top}}$ ($O(1/V)$ decoupling), pure Regge geometry (`< 0.63%`), and smooth $\beta_0 \equiv 0$ crossovers (`+61σ..+124σ` monotone drift)—proving pinning strictly requires an extensive order parameter coupled to a genuine first-order latent heat.

### 3.2 Five Rigorously Falsified Coupling-Selection Mechanisms (`N-DE#1`–`N-DE#5`)

| No-Go ID | Candidate Parameter-Free Selection Principle | Outcome | Key Quantitative & Formal Proof |
|---|---|---|---|
| **`N-DE#1`** | Local grand-canonical MPP self-tuning (`hep-ph/9311321`) | **FALSIFIED** | `0/100` chains pinned (`100/100` boundary runaway); Lean 4 `grandCanonicalPhi_no_interior_max`. |
| **`N-DE#2`** | Zero-fiber Wilczek–Zee curvature stiffness rigidity | **FALSIFIED** | $H^1(T^3)$ `V⁻⁴` dilution (`345×–1,577×`); GN `6.15σ` drift & `20×–70×` rule jump; Lean 4 `eymW_dilution_tendsto_zero`. |
| **`N-DE#3`** | Discrete 4D Weyl spin-2 gravity asymptotic safety ($U(1)$ QED, `1709.07252`) | **FALSIFIED** | Mean-normalized spin-2 fluctuations universally screen/disorder QED (`-19.8σ..-210.4σ`, $\beta_c$ shifts upward `0.988 → 1.153`); Lean 4 `betaAS_triviality_no_go`. |
| **`N-DE#4`** | Universal discrete 4D Weyl spin-2 asymptotic safety ($SU(2), SU(3)$, `1810.07615`) | **FALSIFIED** | `17/17` runs screen & strengthen confinement (`-23.5σ..-174.1σ`, `χ_2x2` `2×–4×`); raw `exact_hodge` also raises `χ_2x2` (`+8.8σ..+9.3σ`); Lean 4 `betaGravBZ_screening_destroys_AF`. |
| **`N-DE#5`** | Discrete Chamseddine–Connes spectral-action scale locking & free-fermion MI universality | **FALSIFIED** | `Tr(D_KD²)` identically flux-blind (`0.0–2.2e-16`), `κ_YM(Λ)` collapses `54×–228×`, `flat_cc ≡ 0` above `Λ_c` (`9/9`), `gauss2` ghost `<0` (`9/9`), MI flips sign `+32σ / -51σ / ±22σ`; Lean 4 `spectralAction_flat_plateau_no_go`. |

---

## 4. Most Promising Physical Experiments & Real-World Constraints

Track 3 (`pheno-001`–`pheno-002`, `341` ledger records, `8/8` calibration gates `PASS`, `2/2` Wolfram Engine 14.3 `all_pass: true`) extracts seven dimensionless predictions and real-world exclusions (`PH1`–`PH7`). Full experimental breakdowns live in [`docs/EXPERIMENTAL_PROPOSALS.md`](./docs/EXPERIMENTAL_PROPOSALS.md).

### 4.1 Master Experimental Summary Table

| ID | Target Physical Experiment(s) | Verified Real-World Bound (2020–2025) | Discrete-Spacetime Observable & Quantitative Finding | Status / Outcome |
|---|---|---|---|---|
| **`PH7a`** | **BMV Tabletop Quantum Gravity** (nanodiamond interferometry) | Bose et al. (*PRL* 2017, `1707.06050v1`): $\mathcal{W} > 1$ certifies entanglement | Classical LOCC `C ≡ 0` (`25/25`); quantum Hodge-0 gravity stays entangled (`C = 0.90–0.98`) even under 20% shared foam; **branch-dependent ("which-path") rewrites kill entanglement sharply at exact symbolic threshold $\eta_{\text{crit}} = 1/2$ ($\mathcal{W} = 2\eta$)**. | **Top Near-Term Prospective Test** |
| **`PH6`** | **KamLAND-Zen 800, LEGEND-200/1000, nEXO** ($0\nu\beta\beta$), **LHC/FCC $Z'$** | KamLAND-Zen (*PRL* 2025, `2406.11438v2`): $T_{1/2}^{0\nu} > 3.8\times 10^{26}\,\text{yr}$, $\langle m_{\beta\beta}\rangle < 28\text{–}122\,\text{meV}$ | 16-state $SO(10)/\mathrm{Cl}(6)$ simplicial Kähler–Dirac matter requires sterile $\nu_R$; Majorana $M_R > 0$ Higgses $Z'$ (`m_{Z'}^2 = 35–71`), preserves exact massless $U(1)_Y$ (`0.00e+00`), obeys exact Type-I seesaw (`4.0e-15`, `0.999822`), and brackets $3 \le N_g \lesssim 4\text{–}8$. | **Prospective Discovery Prediction** |
| **`PH1`** | **HL-LHC, FCC-hh** (sfermion / BSM scalar & Higgs-portal searches) | LHC Run 2–3 SUSY & scalar-portal bounds | Zero-gravity (`λ_R ≡ 0`) multi-spin RJ-MCMC: Spin-0 & transverse Spin-1 crumple space; only Spin-1/2 smooths. 3-gen SM heals space & boosts live 4D $U(1)$ photon coherence (`+6.86σ → +7.36σ`), whereas **exact MSSM crumples space rougher than pure gravity (`+10.1σ..+13.0σ`)** and `ΔN_s ≳ 12` extra scalars cross `CV = 0.355`. | **Prospective BSM Exclusion** |
| **`PH5`** | **NA64, Belle II, milliQan (LHC), MoEDAL** | Fabbrichesi et al. (`2005.01515v3`): dark-photon $\epsilon$ & fractional-charge limits | Zero-dial (`β_V0 = β_D0 = ε₀ ≡ 0`) HMC: exact dark-$C$ null (`0.0` at $M_1=M_2$), universal Holdom mixing (`+10.2σ..+24.2σ`, screened `~2×` below 1-loop), and fractional $1/6$ millicharge portal breaking Tong $\mathbb{Z}_6$ (`3.5×` boost on $\mathbb{R}P^3$, `+9.13σ` on `local_strict`). | **Prospective Portal Prediction** |
| **`PH4`** | **LHAASO, CTAO, Fermi-LAT, IXPE/GRB polarimetry** | **LHAASO** (*PRL* 2024, `2402.06009v3`): $E_{\text{QG},1} > 8.2\,E_{\text{Pl}}$, $E_{\text{QG},2} > 6.9\times 10^{11}\,\text{GeV}$ | True geometric barycentric DEC Hodge stars (`★₁, ★₂`) eliminate linear LIV ($\xi_1 = 0$, `20×` RSS preference for pure $O(k^2)$), predict **quadratic dispersion** $\xi_2 \approx -0.022$ ($E_{\text{QG},2} \approx 6.7\,E_{\text{Pl}}$ at $a = \ell_{\text{Pl}}$), and drive chiral splitting down `15×` as $L^{-2.9} \sim 1/V$. | **Selection Rule + Quadratic Prediction** |
| **`PH7b`** | **MICROSCOPE Final, Eöt-Wash** (Weak Equivalence Principle) | **MICROSCOPE** (*PRL* 2022, `2209.15487v1`): $\|\eta\| < 2.7\times 10^{-15}$ | Exact local Hamiltonian $T_{00}(v)$ coupling satisfies WEP to `\|η_T00\| ≤ 6.7×10⁻¹⁶`; **scalar condensate-depletion gravity violates WEP by `16.1%–52.6%`—ruled out by 14 orders of magnitude**. | **Active Experimental Exclusion** |
| **`PH2`** | **Astrophysical photon coherence & LHAASO** | LHAASO (*PRL* 2024) + cosmic photon propagation | Uncorrelated active `dyn4d` vacuum rewriting induces IR-flat decoherence $\Gamma_0 \propto p_{\text{rw}}$ (`+10.9σ`, `R² = 0.997`), ruling out Planck-rate random foam; unweighted combinatorial Maxwell retains $O(0.15)$ linear $1/L$ shift (`E_QG,1 ~ 6.5 E_Pl`). | **Active Experimental Exclusion** |
| **`PH3`** | **PSI nEDM / n2EDM, ADMX, MADMAX** (Strong CP) | PSI nEDM (*PRL* 2020): $\|\bar{\theta}\| < 10^{-10}$ | Full 3-color $SU(3)$ `CochainCup` $\chi_{\text{top}}$ is invariant across all 6 topologies including rough `CV = 0.48` and $\mathbb{Z}_2$-torsion $\mathbb{R}P^3$ (closing naive geometric/torsion "axionless" loopholes); APE cooling unmasks `+6.54σ` dynamical Kähler–Dirac suppression. | **Continuum Universality No-Go** |

### 4.2 High-Value Open Experimental Follow-Ups
Two immediate next tests follow directly from this program (explicitly marked as open future work, not completed claims):
1. **Order of the Spacetime-Birth Transition (`P07` — *LISA / NANOGrav*):** Measuring finite-size Binder cumulants $B_4(V)$ and susceptibility $\chi_{\text{CV}}(V)$ across the `CV ≈ 0.355` crumpled-to-smooth transition to test whether early-universe discrete spacetime smoothing is first-order (sourcing primordial gravitational waves) or a smooth crossover.
2. **Dynamical Binding-Energy WEP (`B74` — *MICROSCOPE / torsion balances*):** Building on the binding-energy gravitational equivalence ($M_g = M_i$) motivation in Hutchinson [21] (Paper V) and our static WEP filter (`PH7`), testing whether composite bound 3D `SO(8)` soliton dimers coupled via WEP-safe $T_{00}(v)$ gravity attract in exact proportion to bound mass-energy $2 M_1 - |E_{\text{bind}}|$ vs. bare constituent count $2 M_1$.

*(Motivation note: Track 3's multi-spin induced-gravity stability test [`PH1`], 16-state $\mathrm{Cl}(6)/SO(10)$ unification & generation-window test [`PH6`], and composite binding-energy WEP test [`PH7`, `B74`] were partially motivated by leads in L. Hutchinson's open-source preprint series `lukehutch/gr-qc` [21]—specifically Papers III and V—and anchored quantitatively to peer-reviewed primary sources [3, 13, 17, 19].)*

---

## 5. Machine-Checked Formal Verification in Lean 4

All 17 modules in [`formal/WolframGauge/`](./formal/WolframGauge/) compile cleanly under Lean `v4.29.1` + Mathlib `v4.29.1` (`37,651` lines total) and were audited offline (`--network none`) via [`scripts/lean_check.py`](./scripts/lean_check.py) (`axioms --forbid-native-decide`) to depend strictly on `{propext, Classical.choice, Quot.sound}` with **zero `sorryAx`** and **zero `native_decide`**.

| Module (`formal/WolframGauge/`) | Lines | Explicit Thms/Lemmas | Audited Decls | Core Mathematical Scope |
|---|---:|---:|---:|---|
| `SmokeTest.lean` | 195 | 12 | 12 | Bridge to `InfraFormalization` (`DiscreteGaugeField`, `KnillEulerCharIdentity`) |
| `SusyHodgeDet.lean` | 430 | 9 | 14 | Exact closed 3-manifold $\chi = 0$ Hodge-determinant factorization for $D_{\text{KD}}^2$ |
| `KahlerDiracPairing.lean` | 481 | 19 | 20 | 3D Hodge diagonalization, Gross–Neveu $\mathbb{Z}_2$ mirror invariance, 4D chiral pairing |
| `GaussBonnetAndRefinement.lean` | 749 | 42 | 57 | 2D `2↔2` Gauss–Bonnet dipole conservation, 3D `2↔3` incidence, polar factor, non-Abelian Stokes |
| `LatticeGaugeCenter.lean` | 873 | 53 | 55 | $U(1)/U(N)/SU(N)$ Wilson gauge invariance, $\mathbb{Z}_N$ center symmetry, fundamental center breaking |
| `SakharovGaugeAndGreen.lean` | 1,115 | 59 | 69 | Graph Laplacian Green's identities, DeGrand–Toussaint monopole conservation, $\beta_0=0$ positivity |
| `ContinuumAndCohomology.lean` | 1,791 | 109 | 109 | Discrete Hodge decomposition, Poincaré duality $\implies \chi = 0$, $1/N_c$ Casimir/AF, Regge convexity |
| `SpectralActionAndMonodromy.lean` | 2,153 | 148 | 149 | Spectral-action moments, pure-braid monodromy, alternating `(U, M)` RJ-MCMC stationarity |
| `ChiralSymmetryAndReggeDynamics.lean` | 3,090 | 199 | 207 | Banks–Casher & $\sin(\pi/T)$ Matsubara bounds, 4D Regge update, Hasenbusch/`2MN` symplecticity |
| `StandardModelQuotientAndScaling.lean` | 3,460 | 230 | 236 | Tong $(U(1)\times SU(2)\times SU(3))/\mathbb{Z}_6$ quotient, `2MN`/`4MN`/Hasenbusch minimax |
| `BifundamentalAndAnomalyInflow.lean` | 3,839 | 237 | 245 | `(2,3)_{+1}` bifundamental, SM perturbative & Witten anomalies, KD index/inflow, `4MN4FP` BCH |
| `RenormalizationAndRunning.lean` | 4,287 | 221 | 221 | 1-/2-loop $\beta$-functions, Banks–Zaks window, GQW convexity, bifundamental cascade law |
| `NormalizationBounds.lean` | 3,206 | 162 | 162 | Track 2: SM ratio invariance, MPP convexity no-go, WZ dilution, scale-freedom Normalization Wall |
| `FoliationAndAsymptoticSafety.lean` | 2,530 | 127 | 127 | Track 2: Asymptotic-safety Landau-pole no-go, 4D Weyl/Jensen split, foliation invariance, GUT probes |
| `ConformalWindowAndExtensiveConstraints.lean` | 3,246 | 119 | 124 | Track 2: $SU(2)$ Haar weighted SD, gravity-BZ flow, `O(1/V)` fixed-$Q_{\text{top}}$ decoupling, `q=6` von Mises |
| `PauliVillarsAndSpectralNormalization.lean` | 2,992 | 112 | 112 | Track 2: Pauli–Villars UV cancellation, `Tr(D²)` flux blindness, `flat_cc` no-go, 3-group GQW `5`-plet |
| `DebyeScreeningAndPolyakovRenorm.lean` | 3,214 | 248 | 248 | Debye vs. $1/r$ Coulomb screening, Kaczmarek Polyakov UV perimeter renormalization, 2-loop matching |
| **Total (`17` modules)** | **37,651** | **2,106** | **2,167** | **Zero `sorryAx`, zero `native_decide`, standard Lean axioms only** |

*(Note: 16 of the 17 modules depend strictly on Mathlib `v4.29.1` and can be built standalone via `formal/lakefile.standalone.toml`; only `SmokeTest.lean` imports `InfraFormalization`, which `docker/Dockerfile.lean` fetches automatically at pinned commit `cb5a3e866cc5c7383dfcf98dabff1df4e22f4268`.)*

---

## 6. Reproducibility & Artifact Traceability

Every numerical claim in this report traces directly to code in [`simulations/`](./simulations/), archived outputs in [`data/ledgers/`](./data/ledgers/), Wolfram Engine 14.3 cross-checks in [`data/wolfram_crosschecks/`](./data/wolfram_crosschecks/), and formal theorems in [`formal/WolframGauge/`](./formal/WolframGauge/). See [`docs/CLAIM_TRACEABILITY.md`](./docs/CLAIM_TRACEABILITY.md) for the full finding-by-finding table and [`repro/reproduce.py`](./repro/reproduce.py) for the unified 3-tier verification runner:

- **Tier 0 (`python3 repro/reproduce.py --verify-ledgers`):** Instant stdlib audit of all `2,136` primary ledger rows, `29` Wolfram Engine cross-checks, and `17` Lean 4 files (zero `sorry` outside comments).
- **Tier 1 (`repro/reproduce.py --tier1` inside Docker):** Live execution of mandatory calibration gates across all three tracks into an isolated output directory.
- **Tier 2 (`repro/reproduce.py --tier2 --workers 4` inside Docker):** Fixed-seed execution of representative flagship simulations (`PH4`, `PH6`, `PH7`, `N01`, `N11`, `exp4`) with automated comparison against `data/ledgers/`.
- **Tier 3 (`repro/reproduce.py --list-profiles`):** Exact multi-core commands to reproduce all 34 sweep profiles (`gauge-001..028`, `norm-001..004`, `pheno-001..002`).

---

## 7. Primary Literature References

1. D. Bennett & H. B. Nielsen, *Predictions for non-Abelian fine structure constants from multicriticality*, Int. J. Mod. Phys. A **9**, 5155 (1994), `arXiv:hep-ph/9311321`.
2. C. D. Froggatt & H. B. Nielsen, *Standard model criticality prediction: top mass $173 \pm 5$ GeV and Higgs mass $135 \pm 9$ GeV*, Phys. Lett. B **368**, 96 (1996), `arXiv:hep-ph/9511371`.
3. D. Kabat, *Black hole entropy and entropy of entanglement*, Nucl. Phys. B **453**, 281 (1995), `arXiv:hep-th/9503016`.
4. A. H. Chamseddine & A. Connes, *The Spectral Action Principle*, Commun. Math. Phys. **186**, 731 (1997), `arXiv:hep-th/9606001`; A. H. Chamseddine, A. Connes & M. Marcolli, `arXiv:hep-th/0610241`.
5. P. Hasenfratz & A. Hasenfratz, *The equivalence of the $SU(N)$ Yang–Mills theory with a purely fermionic model*, Phys. Lett. B **297**, 166 (1992), `arXiv:hep-lat/9207017`.
6. M. Hasenbusch, *Speeding up the Hybrid-Monte-Carlo algorithm for dynamical fermions*, Phys. Lett. B **519**, 177 (2001), `arXiv:hep-lat/0107019`; T. Takaishi & P. de Forcrand, *Testing and tuning new symplectic integrators for Hybrid Monte Carlo algorithm in lattice QCD*, Phys. Rev. E **73**, 036706 (2006), `arXiv:hep-lat/0505020`.
7. R. Brower, S. Chandrasekharan, J. W. Negele & U.-J. Wiese, *QCD at fixed topology*, Phys. Lett. B **560**, 64 (2003), `arXiv:hep-lat/0302005`.
8. H. Casini & M. Huerta, *Entanglement entropy in free quantum field theory*, J. Phys. A **42**, 504007 (2009), `arXiv:0905.2562`.
9. U. Harst & M. Reuter, *QED coupled to QEG*, JHEP **05**, 119 (2011), `arXiv:1101.6007`; A. Eichhorn & F. Versteegen, *Upper bound on the Abelian gauge coupling from asymptotic safety*, JHEP **01**, 030 (2018), `arXiv:1709.07252`; A. Eichhorn, *An asymptotically safe guide to quantum gravity and matter*, Front. Astron. Space Sci. **5**, 47 (2019), `arXiv:1810.07615`.
10. T. Karavirta, J. Rantaharju, K. Rummukainen & K. Tuominen, *Determining the conformal window: $SU(2)$ gauge theory with $N_f = 4, 6$ and $10$ fermion flavours*, JHEP **05**, 003 (2012), `arXiv:1111.4104`.
11. D. Tong, *Line Operators in the Standard Model*, JHEP **07**, 104 (2017), `arXiv:1705.01853`.
12. S. Bose et al., *Spin Entanglement Witness for Quantum Gravity*, Phys. Rev. Lett. **119**, 240401 (2017), `arXiv:1707.06050`.
13. S. Catterall, *Chiral lattice fermions from staggered fields*, Phys. Rev. D **104**, 014503 (2021), `arXiv:2101.01026`.
14. M. Fabbrichesi, E. Gabrielli & G. Lanfranchi, *The Dark Photon*, SpringerBriefs in Physics (2020), `arXiv:2005.01515`.
15. C. Abel et al. (nEDM Collaboration), *Measurement of the Permanent Electric Dipole Moment of the Neutron*, Phys. Rev. Lett. **124**, 081803 (2020).
16. A. Hasenfratz, Y. Shamir & B. Svetitsky, *Taming lattice artifacts with Pauli–Villars fields*, Phys. Rev. D **104**, 074509 (2021), `arXiv:2109.02790`; A. Hasenfratz, *Emergent strongly coupled ultraviolet fixed point in four dimensions with eight Kähler–Dirac flavors*, Phys. Rev. D **106**, 014513 (2022), `arXiv:2204.04801`.
17. P. Touboul et al. (MICROSCOPE Collaboration), *MICROSCOPE Mission: Final Results of the Test of the Equivalence Principle*, Phys. Rev. Lett. **129**, 121102 (2022), `arXiv:2209.15487`.
18. Z. Cao et al. (LHAASO Collaboration), *Stringent Tests of Lorentz Invariance Violation from LHAASO Observations of GRB 221009A*, Phys. Rev. Lett. **133**, 071501 (2024), `arXiv:2402.06009`.
19. S. Abe et al. (KamLAND-Zen Collaboration), *Search for Majorana Neutrinos with the Complete KamLAND-Zen Dataset*, Phys. Rev. Lett. **135**, 262501 (2025), `arXiv:2406.11438`.
20. H. Georgi, H. R. Quinn & S. Weinberg, *Hierarchy of Interactions in Unified Gauge Theories*, Phys. Rev. Lett. **33**, 451 (1974).
21. L. Hutchinson, *Papers on General Relativity, Quantum Mechanics, Cosmology, and Particle Theory* (including Paper III, `03_dynamical_fields`: *Dynamical Field Equations from Vacuum Bandwidth*, and Paper V, `05_particle_theory`: *Quaternionic–Octonionic Particle Theory*), open-source preprint & Lean 4 repository, `https://github.com/lukehutch/gr-qc` (motivating reference for multi-spin Kabat stability [`PH1`], 16-state $\mathrm{Cl}(6)/SO(10)$ unification & generation-window bounds [`PH6`], and composite binding-energy gravitational equivalence $M_g = M_i$ [`PH7`, `B74`]).
