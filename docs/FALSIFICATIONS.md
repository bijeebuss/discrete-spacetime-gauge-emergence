# Cleanly Falsified Hypotheses & Negative Results (`43` Pruned Paths)

**Author:** Michael C Welnick  

Documenting negative results rigorously is essential to avoid selection bias in discrete-spacetime research. Every hypothesis below was tested against calibrated controls and permanently eliminated after failing falsification gates.

---

## Part I — Landmark Coupling-Selection No-Go Theorems (Track 2: `N-DE#1`–`N-DE#5`)

Each of these five mechanisms corresponds to a prominent published or widely discussed proposal for fixing gauge couplings without free parameters; each was decisively falsified both computationally (`>5σ`) and via machine-checked Lean 4 theorems.

| ID | Hypothesis Tested | Primary Literature Context | Quantitative Falsification Evidence | Lean 4 / Formal Proof |
|---|---|---|---|---|
| **`N-DE#1`** | **Local Grand-Canonical Multiple Point Principle (MPP) Self-Tuning** (`(U, β)` and live `β₀ ≡ 0` `(U, N_f)` RJ-MCMC) | Bennett & Nielsen (1993, `hep-ph/9311321`); Froggatt & Nielsen (1995, `hep-ph/9511371`) | **`0 / 100` chains pinned; `100 / 100` ran away to boundary extrema** `{0.05, 1.80}` or `{0, 22}` across 4 manifolds. Strictly convex $\ln Z(\beta)$ has no interior maximum under linear $\mu\beta$. (Extensive-constraint converse *does* pin `U(1)` slush at `+6.0σ..+9.6σ`, shifting the problem to the origin of the global constraint.) | [`NormalizationBounds.lean`](../formal/WolframGauge/NormalizationBounds.lean) (`grandCanonicalPhi_no_interior_max`, `dynamical_Nf_kd_no_interior_max`) |
| **`N-DE#2`** | **Zero-Fiber Emergent Wilczek–Zee Stiffness Rigidity** ($H^1(T^3)$ and 2D/3D Gross–Neveu soliton bundles) | Emergent Berry/WZ gauge proposals | $H^1(T^3)$ curvature dilutes to zero as $E_{\text{YM}}(\square) \propto V^{-\eta}$ (`η = 3.78–4.80`, `345×–1,577×` drop across all 3 rewrite rules); GN soliton stiffness drifts `6.15σ` on paired 2D squares and jumps `20×–70×` across rules/dimensions. | [`NormalizationBounds.lean`](../formal/WolframGauge/NormalizationBounds.lean) (`dimlessBetaWZ_scale_invariant`, `eymW_dilution_tendsto_zero`) |
| **`N-DE#3`** | **Discrete 4D Weyl Spin-2 Gravity-Induced Asymptotic Safety ($f_g > 0$) for Compact $U(1)$ QED** | Harst & Reuter (`1101.6007`); Eichhorn & Versteegen (`1709.07252`) | Removing trivial Jensen rescaling (`⟨w̃_p⟩ ≡ 1`), 4D Weyl spin-2 fluctuations universally **screen/disorder** QED (`f_g ≤ 0`): `L = 4..10` (`z_βSD = -19.8σ → -94.8σ`), massless limit `m_h = 0.05` (`-210.4σ`, `90×–282×` monopoles), critical $\beta_c(G_N)$ shifts strictly **upward** (`0.988 → 1.153`). | [`FoliationAndAsymptoticSafety.lean`](../formal/WolframGauge/FoliationAndAsymptoticSafety.lean) (`betaAS_triviality_no_go`, `jensen_metric_rescaling_separation`) |
| **`N-DE#4`** | **Universal Discrete 4D Weyl Spin-2 Gravity Asymptotic Safety for Non-Abelian $SU(2)$ & $SU(3)$ Yang–Mills** | Eichhorn (`1810.07615`) | Across `17/17` `mean_norm` and `live_unit_mean` runs (`L = 4, 6, 8`; `m_h = 0.25 → 0.05`), spin-2 fluctuations universally strengthen confinement (`SU(2)`: `-39.3σ..-122.4σ`, `χ_2x2` up to `3.22×`; `SU(3)`: `-23.5σ..-174.1σ`, `χ_2x2` up to `4.04×`). Raw unnormalized `exact_hodge` still raises string tension `+8.8σ..+9.3σ`. | [`ConformalWindowAndExtensiveConstraints.lean`](../formal/WolframGauge/ConformalWindowAndExtensiveConstraints.lean) (`betaGravBZ_screening_destroys_AF`) |
| **`N-DE#5`** | **Discrete Spectral-Action (`Tr f(D_KD²/Λ²)`) Absolute-Scale Locking & Free-Fermion Mutual-Information Universality** | Chamseddine & Connes (`hep-th/9606001`); Casini & Huerta (`0905.2562`) | Across `7/7` curved 3+1D complexes, `Tr(D_KD²)` is identically flux-blind (`0.0–2.2e-16`), while absolute `κ_YM(Λ)` collapses `54×–228×`, `R_gY` drifts `14×–495×`, `flat_cc` vanishes identically (`0.0`) above `Λ_c` (`9/9`), and `gauss2`/`fermi_cc` flip ghost-negative (`9/9`). Free-fermion MI flips sign wildly across distances (`+32σ / -51σ / ±22σ`) and topologies (`5.3×` spread). | [`PauliVillarsAndSpectralNormalization.lean`](../formal/WolframGauge/PauliVillarsAndSpectralNormalization.lean) (`blockDiracOp_trace_sq_gauge_invariant`, `spectralAction_flat_plateau_no_go`) |

---

## Part II — Real-World Phenomenology Exclusions & Methodological Boundaries (Track 3: `P-DE#1`–`P-DE#5`)

| ID | Mechanism / Model Class | Real-World Bound or Test | Result |
|---|---|---|---|
| **`P-DE#1`** | Uncooled coarse-coupling ($\beta = 1.50$) Kähler–Dirac topological suppression | `P04` Strong CP `CochainCup` HMC | UV plaquette noise masks chiral suppression (`1.3×`, `z < 1.8σ`); gauge-covariant APE cooling is mandatory (`+6.54σ` unmasked). |
| **`P-DE#2`** | Small-volume ($V_4 \le 1632$) QCD instanton kurtosis $b_2$ extraction | `P04` $\theta$-vacuum non-Gaussianity | Sub-instanton volume floor (`rms Q_c8 ~ 0.007–0.012`); resolving continuum $b_2 \approx -1/12$ requires $L \ge 6, T \ge 8$. |
| **`P-DE#3`** | Single symmetric `2→3` Pachner move as chiral birefringence source | `P01` photon helicity splitting | Preserves mirror symmetry identically (`chiral_split = 0.0`); nonzero local chirality requires $\ge 3$ asymmetric moves. |
| **`P-DE#4`** | Topological degree-normalized Hodge weights (`deg_norm`) without metric edge lengths | **LHAASO (*PRL* 2024):** $E_{\text{QG},1} > 8.2\,E_{\text{Pl}}$ | Fails to eliminate the $O(0.12\text{–}0.18)$ linear $1/L$ photon speed shift on irregular Pachner meshes; true geometric barycentric Hodge stars (`★₁, ★₂`) are required (`PH4`). |
| **`P-DE#5`** | Scalar condensate-depletion (`q_v`, `d_v`) emergent gravity couplings | **MICROSCOPE (*PRL* 2022):** $|\eta| < 2.7\times 10^{-15}$ | Violates WEP by **`16.1%–52.6%`** across all 5 closed 3-manifolds—**categorically excluded by 14 orders of magnitude**; forces exact local Hamiltonian $T_{00}(v)$ coupling (`|η_T00| ≤ 6.7×10⁻¹⁶`). |

---

## Part III — Structural, Topological & Algorithmic Dead Ends in Discrete Gauge Emergence (Track 1: `#1`–`#33`)

### A. Spacetime Substrate & Disorder Failures (`#1`–`#13`)
1. **Spatial Voronoi fibration holonomy (`exp1`):** `0/47` rules; `48%–81%` fiber defect prevents clean gauge transport.
2. **Truncated branchial RG (`cap <= 500`, `exp2`):** `0/20` rules; `38%–111%` beam-truncation artifact dominates.
3. **Unconstrained single-rule ternary `2₃→3₃` / `2₃→4₃` Hodge-1:** `0/22` shatter (`dual_gc ≤ 0.02`).
4. **High-disorder ($\text{CV} \gtrsim 0.45$) irregular 3+1D stacks for 4D $U(1)$:** Imry–Ma disorder rounds away the Coulomb transition.
5. **Open-boundary 4-ary foams (`bdyF = 58%–88%`, $\text{CV} \ge 0.39$):** Flat $C_V$ even at high plaquette density $P/L > 8$.
6. **1D tetrahedral chains/tubes ($d_H \approx 0.90$):** Degenerate quasi-1D geometries excluded by bulk dimension cuts ($d_H \ge 1.85, d_{S0} \ge 1.65$).
7. **`sim4_55` & `s4v_4_258` Hodge-1 photon candidates:** Falsified at $V = 5,000$ ($\nu \le 0.09$).
8. **Local edge-token lifetime protection on rewritten toroidal handles:** $H^1$ protection is strictly global cohomology ($\beta_1 = 3$); local edge turnover remains `1.00×`.
9. **Updating-order invariance (`OSI = 0`) on `sim4_68`, `m2_sim4_166_22`, `m1_sim4_68_e0s0v4`:** Trivial edge-disjointness (`0/251` overlaps); all break on 3/5 critical pairs.
10. **Small-$R \le 2$ Wilson-loop string-tension fits:** Contaminated by perimeter leakage; replaced by self-energy-normalized Polyakov correlators $\tilde{C}_P(r)$.
11. **Unregulated closed-$T^3$ growth (`bdyF = 0`, $\text{CV} \approx 0.48$):** Monotonically collapses $U(1)$ $C_V^{\max}$ (`3.59 → 1.16`), leaks 3-color $SU(3)$ confinement (`+7.1σ..+24.9σ`), and fails `CochainCup` Stokes coherence.
12. **Raw antipodal `C_P(r_max)/C_P(1)` ratios:** Biased by extremal vertex degrees at `r = diam`; use bulk plateau normalization.
13. **Positive-LHS `setreplace` `2↔3` moves without a negative-application condition (`NAC`):** Accumulates `2.0%–3.1%` non-manifold pinch/branch faces.

### B. Pure-Emergence & Multiway Holonomy Dead Ends (`#15`, `#16`, `#19`, `#22`, `#23`, `#25`, `#27`, `#28`, `#29`)
15. **Causal-edge-count Bargmann $U(1)$ flux (`exp8B`):** Drops from `+4.4σ` to `-0.26σ` after degree stratification.
16. **Bare entropic multiway path counting as smoothness regulator (`exp8C`):** Amplifies hubs 5:1 (`15` rougher vs. `3` smoother, $p = 0.0075$).
19. **Naive 2-rule mixtures combining high-branching growth with `conf_c1`/`conf_c2`:** Commuting growth floods state caps (`0/16` active plaquettes).
22. **3-cycle-anchored 2-ary swaps, diagonal-adding 4-cycle twists, and under-sized `ball_size = 8` on 3D $T^3$:** `0/24` active; 3D cubic $T^3$ requires `ball_size >= 12`.
23. **4-cycle chiral swaps directly on dense pure-triangle 3D simplicial 1-skeletons:** Gives exact `0.0` (`|G| = 1`); dense triangles (`avg deg ≈ 14`) drown out chordless 4-cycles (requires quadrangulated/cubulated 2-skeleton).
25. **Shallow fixed-cap BFS over permutation words for continuous $U(1)$ emergence:** Hits `n!` combinatorial wall near `max_order = 5–6`; superseded by continuous Wilczek–Zee holonomy.
27. **Directed-graph scalar ground-state Pancharatnam–Berry phase under `cyc4_twist_swap`:** Indistinguishable from nulls (`z = -1.02..+1.27`); continuous emergent curvature requires a manifold-protected degenerate eigenbundle.
28. **Pure massless ($M \equiv 0$) 2D Kähler–Dirac fermions on `5–7` disclinations:** Modes delocalize (`ipr = 0.004`, `NEAR/FAR = 1.19×–1.56×`); localized non-Abelian curvature requires a bulk mass gap (solved zero-scaffold by Gross–Neveu spontaneous chiral breaking).
29. **Naive static degree-coupled mass `M_geom(v) = m_bulk - α|6 - z_v|`:** Self-defeating (`NEAR/FAR = 0.24×`) because remote `2↔2` flips create extraneous `deg ∈ {5,7}` defects.

### C. Dynamical Backreaction, Gravity & Measurement Pitfalls (`#14`, `#17`, `#18`, `#20`, `#21`, `#24`, `#26`, `#30`–`#33`)
14. **Under-mixed graph rewiring (`nswap <= 4000` for $E > 4,000$):** Left 86% of edges unrewired; fixed permanently to `nswap = 150,000`.
17. **Short-$T \in \{4, 6\}$ $SU(2)$-vs-$U(1)$ chiral contrast at $\beta_{SU(2)} = 1.50$:** Already thermally deconfined; requires cold $T \ge 10$ or $\beta \in [1.15, 1.35]$.
18. **6-neighbor cubic Ewald template applied to 14-neighbor simplicial triangulations:** `0.3%` metric-shape mismatch mimics fake photon mass `m ~ 0.17`; fixed by exact 14-neighbor Freudenthal FFT Ewald.
20. **Raw unsubtracted `m = 0.04` chiral ratios at $L = 3$:** Bare-mass UV floor compresses `5.8×` spontaneous breaking to `1.40×`; use `m = 0.015` + direct Banks–Casher Dirac spectra.
21. **Matching Ewald `L_eff` to Pachner-compressed BFS diameter instead of `round(V^{1/3})`:** Introduces `m ~ 0.20` periodic wrap-around artifact.
24. **Unnormalized Polyakov correlators on irregular foams:** Vertex-degree self-energies distort $1/r$ fits (`R² = 0.78`, fake scale running `7.5×`); exact $c_u c_v$ division restores `R² = 0.99999`, `L/S ≈ 1.00`.
26. **Pure $U(1)$ Wilson gauge backreaction alone as a cap-free smoothness regulator:** Leaves rough `CV ≈ 0.55` unchanged (`6/7 CLEAN_NEGATIVE`, `z = +1.31`) because closed-$T^3$ `2↔3` moves conserve $P/L = 8.0$ identically; solved by local 4D Regge and unquenched Kähler–Dirac fermions.
30. **Naive additive lowering of critical Regge coupling $\lambda_R^c$ via fermions on flat $T^3$:** Sign-flip dichotomy—fermions crush hubs strongly at $\lambda_R = 0$ (`-5.58σ / -11.31σ`), but once classical Regge already crystallizes vertices (`CV(z_v) ≈ 0.11`), fermions slightly raise edge-incidence disorder (`+5.00σ`).
31. **Short-range 2D Gross–Neveu two-soliton gravitational merger without a gapless mediator:** Fails to merge (`z = -1.09σ..+0.40σ`) because $\xi \approx 0.25$ and the Lean-proved Gauss–Bonnet dipole moat screen $d \ge 3$ by `200×`; long-range mergers strictly require a gapless mediator (solved in 2D and 3D with `100%` merger).
32. **Unpreconditioned Stage-1 `dt >= 0.020` cold-start (`U = I`) HMC warmup on large-volume `β₀ ≡ 0` $SU(3)$:** Near-zero free-Dirac eigenvalues reject 100% of warmup trajectories, mimicking fake `ΔP_sp ≈ +0.30` hysteresis; cured by `dt = 0.008` + Hasenbusch/Omelyan `2MN` (`16/16` + `16/16` smooth-crossover closure).
33. **Short-`T_MD` hot-start `4MN4FP_in2` (`n_out = 3` at $N_f \ge 56$) on $L = 4, T = 10$ $SU(3)$:** Loses symplectic stability above $\beta_{\text{eff}} \gtrsim 5.5$ and lags Polyakov tunneling; resolved by paired hot+cold `n_out = 4` chains capturing live `N_f = 38` deconfinement tunneling to `96%–99.5%` of pure-YM.
