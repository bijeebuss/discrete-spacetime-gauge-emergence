# Most Promising Physical Experiments & Real-World Constraints

**Author:** Michael C Welnick  
**Simulation Code:** [`simulations/pheno/pheno_sweep.py`](../simulations/pheno/pheno_sweep.py) (`exp_pheno001.py`, `exp_pheno001_w2.py`, `exp_pheno002.py`)  
**Archived Ledger & Cross-Checks:** [`data/ledgers/pheno_results.jsonl`](../data/ledgers/pheno_results.jsonl) (`341` rows, `8/8` calibration gates `PASS`), [`data/wolfram_crosschecks/track3/`](../data/wolfram_crosschecks/track3/) (`all_pass: true`)

---

## Executive Framing

A central obstacle in discrete-spacetime and quantum-gravity research is **infrared concealment**: below the smoothness threshold (`CV ≤ 0.355`), irregular closed triangulations reproduce continuum $1/r$ electromagnetism to five nines (`R² = 0.99999`), exact zero photon mass (`m_γ = 0.000`), and equi-scale causal foliation invariance (`OSI = 0.7%–4.2%`). Furthermore, Track 2's Normalization Wall proves that scale-invariant ratio laws leave the absolute UV lattice spacing $a$ unfixed.

Even **without** knowing $a$, however, dynamically rewritten discrete spacetimes yield **sharp, dimensionless, falsifiable predictions**—and collide directly with active 2020–2025 experimental bounds—across seven concrete frontiers. Below, we rank the **most promising physical experiments** in order of near-term experimental sharpness and structural decisiveness, followed by the **already-active real-world exclusions** that filter viable discrete-spacetime models today.

---

## Part I — Ranked Prospective Physical Experiments

### 1. Tabletop BMV Quantum-Gravity Entanglement Interferometry (`PH7`)
- **Experiments:** **BMV** (Bose–Marletto–Vedral) levitated nanodiamond / mesoscopic spin-interferometry platforms (`arXiv:1707.06050v1`).
- **Why This Is the Sharpest Near-Term Test:** It requires no Planck-energy accelerator and yields an **exact, parameter-free critical phase boundary** separating classical gravity, shared quantum spacetime foam, and branch-distinguishable microscopic rewriting.
- **Quantitative Predictions (`5` closed 3-manifolds × `5` rewrite rates):**
  - **Classical LOCC quenched gravity:** Exact zero entanglement across `25/25` runs (`C_LOCC === 0.00000`, witness $\mathcal{W} < 1$).
  - **Quantum-coherent discrete Hodge-0 gravity under shared stochastic foam (`branch_overlap = 1`):** Surprisingly resilient—concurrence remains `C = 0.900–0.983` even at extreme `p_rw = 20%` slice-to-slice rewrite turnover (`C = 1.000` at static `p_rw = 0%`).
  - **Branch-distinguishable ("which-path") microscopic rewriting:** Collapses BMV concurrence cleanly to zero (`1.000 → 0.82 → 0.56 → 0.24 → 0.000` on $S^3$ and $\mathbb{R}P^3$) at the exact critical microstate overlap:
    $$\mathcal{W}(\Delta\phi = \pi) = 2\eta, \qquad \eta_{\text{crit}} = \frac{1}{2}$$
    *(independently proved symbolically in Wolfram Engine 14.3 alongside exact concurrence $C(\Delta\phi) \equiv \sin(\Delta\phi/2)$).*
- **Experimental Takeaway:** Detecting gravitationally induced entanglement ($\mathcal{W} > 1$) in a tabletop BMV apparatus simultaneously rules out classical LOCC gravity **and** proves that any underlying discrete spacetime dynamics maintains microscopic branch overlap $\eta > 1/2$ across macroscopically superposed mass paths.
- **Caveat:** Raw unaligned spin-witness projections drop on irregular backgrounds with nonzero single-qubit phases (as noted in `arXiv:1707.06050v1`), so local single-qubit phase calibration is required to saturate $\mathcal{W} = 2\eta$.

---

### 2. Neutrinoless Double-Beta Decay ($0\nu\beta\beta$) & Heavy $Z'$ Searches (`PH6`)
- **Experiments:** **KamLAND-Zen 800** (*PRL* 135, 262501, 2025, `arXiv:2406.11438v2`: $T_{1/2}^{0\nu}(^{136}\text{Xe}) > 3.8\times 10^{26}\,\text{yr}$, $\langle m_{\beta\beta}\rangle < 28\text{–}122\,\text{meV}$), **LEGEND-200 / LEGEND-1000**, **nEXO**, and **LHC / FCC $Z'$ resonance searches**.
- **Physical Mechanism:** Native simplicial Kähler–Dirac matter on closed 3-manifolds realizes a 16-state $SO(10)/\mathrm{Cl}(6)$ multiplet per generation (all 9 anomaly sums verified symbolically `= 0` in Wolfram Engine 14.3), **mandating a 16th sterile right-handed neutrino $\nu_R$** (anchored to Catterall `arXiv:2101.01026` and motivated in part by the 16-state unification and generation-window discussion in L. Hutchinson, `github.com/lukehutch/gr-qc`, Paper V `05_particle_theory`).
- **Quantitative Predictions (`6` closed 3-manifolds + live 3-color $SU(3)$ HMC):**
  - Turning on a Majorana condensate $M_R > 0$ strictly in the 16th $\nu_R$ channel **Higgses $U(1)_{Z'}$** (`m_{Z'}^2 = 0.00 → 34.7–70.6` across $S^3$, $\mathbb{R}P^3$, and $T^3$) while leaving **Standard Model hypercharge $U(1)_Y$ identically massless (`|m_Y^2| = 0.00e+00`)**.
  - The simplicial Nambu–Gorkov Kähler–Dirac operator satisfies $H_{\text{seesaw}}^2 \equiv D^2\otimes I_2 + I_N \otimes M_{\text{seesaw}}^2$ identically on arbitrary irregular and $\mathbb{Z}_2$-torsion manifolds, enforcing the exact **Type-I seesaw law** $m_\nu = (\sqrt{M_R^2 + 4 m_D^2} - M_R)/2 \to m_D^2/M_R$ (`ratio = 0.999822` at $M_R = 6$, `4.00e-15` spectral match).
  - Combining `PH1`'s zero-gravity smoothness lower bound (**$N_g \ge 3$**) with live 3-color $SU(3)$ quark-screening chiral suppression (`-6.17σ` to `-8.58σ`, deconfinement at $N_f^D = 20 > 16.5$) brackets generation count inside a finite Goldilocks window (`3 ≤ N_g ≲ 4–8`).
- **Experimental Takeaway:** Simplicial 16-state unification favors **Majorana neutrinos** (discoverable in next-generation ton-scale $0\nu\beta\beta$ detectors targeting the inverted and normal-ordering bands) together with a broken $U(1)_{Z'}$ sector.

---

### 3. Absence of Low-Energy Supersymmetry & BSM Light-Scalar Ceiling (`PH1`)
- **Experiments:** **HL-LHC**, **FCC-hh**, **Higgs invisible / portal scalar searches**, and **sfermion/squark searches**.
- **Physical Mechanism:** Extending D. Kabat's continuum 1-loop induced-gravity balance ($6 c_1^{\text{SM}} = N_s + N_{\text{Weyl}} - 4 N_v = 4 + 45 - 48 = +1$, `arXiv:hep-th/9503016v3`; also motivated by the multi-spin induced-gravity audit in L. Hutchinson, `github.com/lukehutch/gr-qc`, Paper III `03_dynamical_fields`) to non-perturbative zero-gravity (`λ_R ≡ 0`, zero hard caps) exact-Cholesky `2↔3` Pachner RJ-MCMC reveals a striking discrete spin-sign hierarchy:
  - **Spin-0 real scalars ($\Delta_0$):** Crumple spacetime (`+5.30σ` CV / `+7.21σ` `ke²` on $S^3$ — *opposite sign to continuum perturbative Kabat*).
  - **Ghost-subtracted transverse Spin-1 vectors ($\Delta_1/\Delta_0$):** Crumple spacetime universally (`+6.15σ..+8.20σ` across $S^3$ and $\mathbb{R}P^3$), with Faddeev–Popov ghost subtraction reducing crumpling in `9/9` paired comparisons.
  - **Spin-1/2 Kähler–Dirac fermions:** The **only** spin species that smooths discrete spacetime (`-5.49σ` $S^3$, `-5.43σ` $\mathbb{R}P^3$).
- **Quantitative Predictions (`3` volumes × `3` topologies × `2` masses + live 4D $U(1)$ cross-check):**
  - The 3-generation Standard Model (`4, 12, 45`) crosses cleanly below the `CV = 0.355` photon cliff (`CV = 0.3359`, **`-17.84σ`** vs. pure gravity) and boosts live 4D $U(1)$ photon coherence by **`+6.86σ → +7.36σ`** (`T = 140 → 220`).
  - Adding light BSM scalars monotonically roughens SM spacetime, crossing `CV = 0.355` near **`N_s = 16` ($\Delta N_s \approx 12$ extra real scalars)**.
  - **Exact MSSM (`N_s = 98, N_v = 12, N_f = 61 Weyl`) obliterates SM smoothness across every tested topology, volume, and mass** (`+10.08σ` to `+13.03σ` rougher than SM; rougher than pure gravity at `T = 140, 220`) and degrades live 4D $U(1)$ photon coherence (`-6.86σ` to `-7.36σ`).
- **Experimental Takeaway:** Zero-gravity discrete spacetime stability predicts **no light supersymmetric scalar partners (MSSM)** and disfavors scalar-heavy dark sectors (while permitting fermionic dark sectors).
- **Honest Caveat:** The exact numerical scalar threshold (`ΔN_s ≈ 12`) depends on cochain vs. continuum-DOF mode normalization (`sm_dof_norm` softens amplitude while remaining `-2.5σ..-6.3σ` smoother than pure gravity), and entropic baseline `CV` drifts slowly with volume; however, the **SM-heals vs. MSSM-crumples sign dichotomy and live 4D photon advantage strengthen with volume**.

---

### 4. Dark-Photon Kinetic Mixing & Fractional-$1/6$ Millicharge Portals (`PH5`)
- **Experiments:** **NA64**, **Belle II**, **milliQan (LHC)**, **MoEDAL**, and **SHiP / LDMX** (anchored to Fabbrichesi–Gabrielli–Lanfranchi, `arXiv:2005.01515v3`).
- **Quantitative Predictions (`5` closed 3-manifolds × `2` volumes `L = 3, 4`, strict `β_V0 = β_D0 = ε₀ ≡ 0`):**
  - Degenerate visible-dark portal fermions ($M_1 = M_2$) cancel kinetic mixing to exact `0.0` analytically (verified symbolically in WL 14.3) and statistically in live two-$U(1)$ HMC (`|z| ≤ 2.1σ` on $L=4, S^3, \mathbb{R}P^3$).
  - Splitting portal masses ($M_2/M_1 = 1.5 \to 2.5 \to 4.0 \to \infty$) monotonically generates universal non-perturbative Holdom kinetic mixing across all 5 topologies including rough `CV = 0.48` and $\mathbb{Z}_2$-torsion $\mathbb{R}P^3$ (**`+10.2σ` to `+24.2σ`**), universally screened **`~2×` below naive 1-loop** by strong-coupling plaquette fluctuations.
  - **Tong $\mathbb{Z}_6$ Millicharge Portal Signature:** When visible matter obeys the SM global quotient $(U(1)\times SU(2)\times SU(3))/\mathbb{Z}_6$ (`q_vis = 6`), an integer-charge portal (`q_portal_v = 6`) keeps fundamental mixing suppressed, whereas a **fractional $1/6$-charge portal (`q_portal_v = 1`)** breaks Tong's $\mathbb{Z}_6$ quotient and amplifies fundamental mixing **`3.5×` on $\mathbb{R}P^3$** and to **`+9.13σ` (`+12.2σ` vs. sym) on `local_strict`**.
- **Experimental Takeaway:** Links milliQan/MoEDAL fractional-charge searches directly to the global $\mathbb{Z}_6$ quotient structure of the Standard Model gauge group and provides a non-perturbative `~2×` screening factor for strongly coupled UV Holdom portals.

---

### 5. Quadratic Lorentz-Invariance Violation & Stochastic Depolarization (`PH2` + `PH4`)
- **Experiments:** **LHAASO** (*PRL* 133, 071501, 2024, `arXiv:2402.06009v3`: $E_{\text{QG},1} > 1.0\times 10^{20}\,\text{GeV} \approx 8.2\,E_{\text{Pl}}$, $E_{\text{QG},2} > 6.9\times 10^{11}\,\text{GeV}$), **CTAO**, **Fermi-LAT**, and **IXPE / GRB energy-resolved polarimetry**.
- **Quantitative Predictions (`5` scales `L = 4, 5, 6, 8, 10`):**
  - Equipping irregular 3D triangulations (`geom_perturbed_T3`, jitter `0.14` and `0.22`) with exact **barycentric geometric DEC Hodge stars (`★₁ = |V_e*|/|e|, ★₂ = |e_f*|/|f|`)** eliminates linear LIV ($\xi_1 = 0$, preferring pure even $O(k^2)$ dispersion by **`20×`** at `j = 0.14` and **`10×`** at `j = 0.22`), passing LHAASO's linear bound and predicting **subluminal quadratic dispersion** $\xi_2 \approx -0.022 \implies E_{\text{QG},2} \approx 6.7\,E_{\text{Pl}}$ (at $a = \ell_{\text{Pl}}$).
  - Local parity-breaking chiral splitting has **zero global handedness** (`signed ≈ 0`) and self-averages rapidly as **`L^{-2.9} ~ 1/V`** (`15×` drop from `L = 4` to `L = 10`), replacing coherent vacuum birefringence with heavily suppressed stochastic depolarization.
- **Experimental Takeaway:** Viable discrete-spacetime electrodynamics predicts **zero coherent linear LIV ($\xi_1 = 0$)** and **zero coherent vacuum birefringence**, pushing any surviving dispersion signature into the quadratic $O((E/E_{\text{QG},2})^2)$ channel targeted by LHAASO/CTAO.

---

### 6. Early-Universe Spacetime-Birth Phase Transition (`P07` — Active Next Frontier)
- **Experiments:** **LISA** (mHz stochastic gravitational-wave background), **NANOGrav / IPTA** (nHz pulsar timing arrays), **CMB-S4**.
- **Open Experimental Question:** Both Track 1 and Track 3 establish a sharp `CV ≈ 0.355` smooth-vs-crumpled boundary governing photon and QCD survival. Measuring finite-size Binder cumulants $B_4(V)$ and susceptibility $\chi_{\text{CV}}(V)$ across the coupled `(U, M)` spacetime-birth transition will determine whether discrete spacetime smoothing is **first-order** (capable of sourcing a primordial stochastic GW background) or a smooth crossover. *(Explicitly flagged as an active open test rather than a completed claim.)*

---

## Part II — Real-World Exclusions Already Imposed Today

Three major discrete-spacetime mechanisms are **already excluded** by existing precision data:

| Excluded Discrete Mechanism | Constraining Experiment & Verified Bound | Quantitative Violation Found | Mandatory Design Rule Forced |
|---|---|---|---|
| **Scalar condensate-depletion emergent gravity** (`q_v`, `d_v` couplings) (`PH7`) | **MICROSCOPE Final** (*PRL* 129, 121102, 2022, `arXiv:2209.15487v1`): $\|\eta(\text{Ti}, \text{Pt})\| < 2.7\times 10^{-15}$ | Violates WEP by **`16.1%–52.6%`** across all 5 closed 3-manifolds (**excluded by 14 orders of magnitude!**) | Emergent gravity must couple to exact local Hamiltonian energy density $T_{00}(v)$ (`\|η_T00\| ≤ 6.7×10⁻¹⁶`), motivating the dynamical $M_g = M_i$ binding-energy follow-up (`B74`; cf. Hutchinson `github.com/lukehutch/gr-qc`, Paper V). |
| **Uncorrelated active Planck-rate vacuum rewriting** (`dyn4d` random `2↔3` foam) (`PH2`) | Astrophysical cosmic photon coherence + **LHAASO** (*PRL* 2024) | Induces IR-unsuppressed decoherence $\Gamma_0 \propto p_{\text{rw}}$ (`+10.9σ` Stouffer across `L = 4, 5, 6`, `R² = 0.997`) | Vacuum rewriting must be frozen ($p_{\text{rw}}^{\text{vac}} \ll 10^{-40}$) or strictly Lorentz-covariant / diffeomorphism-preserving. |
| **Purely combinatorial / topological-degree Maxwell** (`unweighted` or `deg_norm` without metric lengths) (`PH2`, `PH4`) | **LHAASO** (*PRL* 2024): $E_{\text{QG},1} > 8.2\,E_{\text{Pl}}$ | Produces subluminal linear $1/L$ speed shift $\xi_1 \in [-0.18, -0.12]$ (`E_QG,1 ~ 6.5 E_Pl` at $a = \ell_{\text{Pl}}$) | True geometric metric Hodge stars (`★₁, ★₂`) are mandatory for Lorentz survival (`PH4`). |
| **Geometric disorder or $\mathbb{Z}_2$-torsion ($\mathbb{R}P^3$) "axionless" Strong CP solution** (`PH3`) | **PSI nEDM** (*PRL* 2020): $\|\bar{\theta}\| < 10^{-10}$; **n2EDM / ADMX** | Full 3-color $SU(3)$ `CochainCup` $\chi_{\text{top}}$ is invariant across all 6 topologies including rough `CV = 0.48` and $\mathbb{R}P^3$ | Discrete spacetime still requires a standard Strong CP solution (e.g., Peccei–Quinn axion or massless quark); APE cooling confirms `+6.54σ` dynamical fermion suppression. |
