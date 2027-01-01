# Emergent Standard Model Gauge Structure, Coupling Normalization Bounds, and Testable Phenomenology on Dynamically Rewritten Discrete Spacetimes

**Author:** Michael C Welnick  
**Version:** 1.0.1 (2027-01-01)  
**License:** Code & Lean 4 proofs under [Apache-2.0](./LICENSE-APACHE); Report, Docs & Data under [CC-BY-4.0](./LICENSE-CC-BY-4.0) (see [LICENSE](./LICENSE))

---

## Overview

Can irregular, dynamically rewritten 3+1D discrete simplicial spacetimes—with **zero bare Yang–Mills coupling ($\beta_0 \equiv 0$)**, **zero bare gravitational action ($\lambda_R \equiv 0$)**, and **zero hard coordination caps**—simultaneously sustain emergent $U(1)$ electromagnetism, $SU(2)$ and 3-color $SU(3)$ confinement and asymptotic freedom, chiral mass generation, and spacetime self-healing? Where do parameter-free gauge-coupling selection mechanisms succeed or fail? And which **real-world physical experiments** most sharply test or constrain discrete spacetime models?

This repository packages the complete reproducible simulation codebase, append-only experimental data ledgers (`2,136` primary records across 34 sweeps), independent Wolfram Engine 14.3 symbolic/high-precision cross-checks (`29` audit files), and machine-checked **Lean 4 / Mathlib** formal proofs (`17` modules, `2,167` audited declarations / `2,106` explicit theorems & lemmas, `37,651` lines, `0 sorryAx`, `0 native_decide`).

> **Read the full standalone technical report:** [`REPORT.md`](./REPORT.md)  
> **Read the dedicated experimental roadmap:** [`docs/EXPERIMENTAL_PROPOSALS.md`](./docs/EXPERIMENTAL_PROPOSALS.md)  
> **Read all 43 cleanly falsified hypotheses:** [`docs/FALSIFICATIONS.md`](./docs/FALSIFICATIONS.md)

---

## Summary of Principal Results

| Research Pillar | Core Findings | Verification Backbone |
|---|---|---|
| **I. Gauge, Matter & Spacetime Co-Evolution** (`simulations/gauge_sweep.py`) | • Closed zero-boundary (`bdyF = 0`) locally degree-regulated (`CV ≤ 0.355`) rewritten 3+1D complexes sustain a sharp 4D compact $U(1)$ Coulomb phase matching exact 3D $1/r$ to `R² = 0.99995–0.99999` and exact zero Ewald photon mass (`m_γ = 0.000`).<br>• On identical irregular & actively time-evolving 4D spacetimes, $U(1)$ deconfines while $SU(2)$ and 3-color $SU(3)$ confine (`8.9×–19.7×` string-tension ratios, exact $\mathbb{Z}_3$ center, monotonic $T$-scaling).<br>• Zero-dial (`β₀ ≡ 0, λ_R ≡ 0`, zero hard caps) unquenched Kähler–Dirac fermions simultaneously heal chaotic manifolds and co-evolve the full 5-multiplet 1-generation Standard Model `(U(1) × SU(2) × SU(3))/ℤ₆` (Tong quotient vs. liberated hierarchy `U(1) > SU(2) > SU(3)` across $S^3$ and $\mathbb{Z}_2$-torsion $\mathbb{R}P^3$, `+5.3σ` to `+49.9σ` vs. nulls).<br>• Pure-emergence (zero gauge fiber) chiral rewrite rules & self-consistent Gross–Neveu solitons generate localized non-Abelian $SO(3)/SO(4)/SO(6)/SO(8)$ Wilczek–Zee curvature and 2D/3D gapless-mediated dynamical gravitational mergers (`100%` merger across 4 closed 3-manifolds). | `1,326` ledger records (`data/ledgers/gauge_results.jsonl`), `23` WL 14.3 cross-checks, `13` Lean 4 modules (`1,642` decls) |
| **II. Coupling Normalization Bounds & Selection No-Go Theorems** (`simulations/norm/norm_sweep.py`) | • Separates **dimensionless gauge ratios**—exact weak-coupling $\sin^2\theta_W = 3/8$, $g_3^2/g_2^2 = 1$, and simultaneous 2-step `L = 8⁴` Georgi–Quinn–Weinberg running (`B_GQW = 0.55 ± 0.05` vs. exact 1-loop `1/2` for an $SU(5)$ `5`-plet)—from the unconstrained overall UV coupling normalization.<br>• Rigorously falsifies **5 published parameter-free coupling-selection mechanisms**: (1) local grand-canonical MPP self-tuning (`0/100` chains pinned), (2) zero-fiber Wilczek–Zee stiffness rigidity (`V⁻⁴` dilution), (3–4) discrete 4D Weyl spin-2 gravity-induced asymptotic safety across ALL three SM gauge groups (`U(1), SU(2), SU(3)`: `-19.8σ` to `-210.4σ`), and (5) discrete spectral-action scale locking & free-fermion mutual-information universality.<br>• Quantifies the observer-foliation dichotomy: equi-scale causal foliations preserve $\alpha_{\text{eff}}$ (`OSI = 0.7%–4.2%`), while coarse-graining resolution shifts it (`-17.6σ` to `-298.8σ`). | `469` ledger records (`data/ledgers/norm_results.jsonl`), `4` WL 14.3 cross-checks, `4` Lean 4 modules (`525` decls) |
| **III. Real-World Phenomenology & Experimental Exclusions** (`simulations/pheno/pheno_sweep.py`) | • Maps discrete-spacetime dynamics directly onto verified 2020–2025 experimental limits (BMV, KamLAND-Zen 800, LEGEND-200, HL-LHC/FCC, NA64/Belle II/milliQan/MoEDAL, LHAASO 2024, IXPE, MICROSCOPE 2022, PSI nEDM) across **7 promoted phenomenology results (`PH1`–`PH7`)**. | `341` ledger records (`data/ledgers/pheno_results.jsonl`), `2` WL 14.3 cross-checks (`all_pass: true`) |

---

## Most Promising Physical Experiments

Even without fixing an absolute UV lattice spacing $a$, discrete dynamically rewritten spacetimes make sharp, dimensionless predictions and confront active experiments. Full quantitative details and caveats live in [`REPORT.md` §4](./REPORT.md#4-most-promising-physical-experiments--real-world-constraints) and [`docs/EXPERIMENTAL_PROPOSALS.md`](./docs/EXPERIMENTAL_PROPOSALS.md).

### Prospective Discovery Targets
1. **Tabletop BMV Quantum-Gravity Entanglement (`PH7` — *BMV nanodiamond interferometers*):** Classical LOCC quenched gravity yields exact `C ≡ 0`; quantum-coherent discrete Hodge-0 gravity sustains high concurrence (`C = 0.90–0.98`) even under 20% shared stochastic foam; **branch-distinguishable ("which-path") microscopic rewrites kill entanglement sharply below the exact symbolic threshold $\eta_{\text{crit}} = 1/2$ ($\mathcal{W} = 2\eta$)**. Observing BMV entanglement ($\mathcal{W} > 1$) simultaneously certifies quantum gravity and microscopic branch overlap $\eta > 1/2$.
2. **Neutrinoless Double-Beta Decay ($0\nu\beta\beta$) & Heavy $Z'$ Searches (`PH6` — *KamLAND-Zen 800, LEGEND-200/1000, nEXO, LHC/FCC*):** Anomaly-free 16-state $SO(10)/\mathrm{Cl}(6)$ simplicial Kähler–Dirac matter requires a 16th sterile $\nu_R$. Majorana condensation $M_R > 0$ Higgses $U(1)_{Z'}$ (`m_{Z'}^2 = 35–71`) while keeping SM hypercharge $U(1)_Y$ identically massless (`0.00e+00`) and obeying the exact simplicial Type-I seesaw (`4.0e-15`), favoring **Majorana neutrinos** alongside a bounded generation window (`N_g ≥ 3` smoothness floor vs. QCD screening ceiling).
3. **Absence of Low-Energy SUSY & BSM Scalar Ceiling (`PH1` — *HL-LHC, FCC-hh, Higgs portal searches*):** Under zero-gravity (`λ_R ≡ 0`) multi-spin backreaction, only Spin-1/2 fermions smooth discrete spacetime while Spin-0 scalars and ghost-subtracted transverse Spin-1 gauge vectors crumple it. The 3-generation SM stabilizes spacetime and enhances live 4D $U(1)$ photon coherence (`+6.86σ → +7.36σ`), whereas **exact MSSM crumples spacetime rougher than pure gravity (`+10.1σ..+13.0σ`)** and `ΔN_s ≳ 12` extra scalars cross the `CV = 0.355` photon cliff.
4. **Dark-Photon Kinetic Mixing & Fractional-$1/6$ Millicharge Portals (`PH5` — *NA64, Belle II, milliQan, MoEDAL*):** Live zero-dial (`β_V0 = β_D0 = ε₀ ≡ 0`) two-$U(1)$ HMC turns on universal Holdom kinetic mixing (`+10.2σ..+24.2σ` across 5 topologies, `~2×` non-perturbatively screened below bare 1-loop), while a fractional $1/6$-charge portal breaks Tong's $\mathbb{Z}_6$ global quotient (`3.5×` mixing amplification on $\mathbb{R}P^3$, `+9.13σ` on `local_strict`).
5. **Quadratic Lorentz-Invariance Violation & Depolarization (`PH2`, `PH4` — *LHAASO, CTAO, IXPE/GRB polarimetry*):** True 3D metric-weighted barycentric DEC Hodge stars (`★₁, ★₂`) eliminate linear LIV ($\xi_1 = 0$, clearing LHAASO 2024's $E_{\text{QG},1} > 8.2\,E_{\text{Pl}}$ bound) and predict **pure parity-even quadratic dispersion** ($\xi_2 \approx -0.022 \implies E_{\text{QG},2} \approx 6.7\,E_{\text{Pl}}$ at $a = \ell_{\text{Pl}}$) plus $1/V$-suppressed stochastic depolarization.

### Real-World Exclusions Already Imposed on Discrete Spacetime Models
- **MICROSCOPE (2022) WEP Filter (`PH7`):** Scalar condensate-depletion emergent gravity violates WEP by **`16%–53%`**—ruled out by **14 orders of magnitude** against MICROSCOPE (`|η| < 2.7×10⁻¹⁵`)—proving viable discrete gravity must couple to exact local Hamiltonian energy density $T_{00}(v)$ (`|η_T00| ≤ 6.7×10⁻¹⁶`).
- **LHAASO (2024) & Astrophysical Photon Coherence (`PH2`, `PH4`):** Categorically excludes uncorrelated Planck-rate active vacuum rewriting (`+10.9σ` IR-flat photon decoherence $\Gamma \propto p_{\text{rw}}$) and unweighted combinatorial/topological-only discrete Maxwell (`O(0.15)` linear $1/L$ shift).
- **PSI nEDM / Strong CP (`PH3`):** Full 3-color $SU(3)$ `CochainCup` $\chi_{\text{top}}$ is invariant across all 6 tested manifolds including rough `CV = 0.48` and $\mathbb{Z}_2$-torsion $\mathbb{R}P^3$, closing naive geometric/torsion "axionless" Strong CP loopholes.

---

## Explicit Scope Boundaries (What This Work Does *Not* Claim)

- **No derived UV scale or absolute electromagnetic coupling:** Track 2 formally proves (in Lean 4 and live 3-group HMC) that dimensionless gauge ratios are constrained while the overall UV bare coupling / lattice spacing $a$ remains a free input.
- **No GeV-scale mass predictions without $a$:** All phenomenology claims are strictly dimensionless ratios, symmetry selections, or sign/order exclusions.
- **Gauge fibers & SM multiplets are inputs in $D_{\text{KD}}$:** Zero-dial ($\beta_0 \equiv 0$) co-evolution removes all bare Yang–Mills and gravitational actions, while the gauge link groups and anomaly-free fermion representations are specified in the discrete Dirac operator (pure zero-fiber Wilczek–Zee curvature fails coupling rigidity, `N-DE#2`).
- **Published negatives:** 43 falsified hypotheses and dead ends are documented openly in [`docs/FALSIFICATIONS.md`](./docs/FALSIFICATIONS.md).

---

## Reproducibility Quickstart (3-Tier Verification Ladder)

All simulations run cleanly inside Docker with single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`) and zero host package installs.

### Build the Simulation Container
```bash
docker build -f docker/Dockerfile.playground -t discrete-spacetime-sim:v1 .
```

### Tier 0 — Instant Ledger, Cross-Check & Proof Integrity Audit (~2 seconds, pure Python stdlib)
Works directly on any host with Python 3 (no Docker required):
```bash
python3 repro/reproduce.py --verify-ledgers
```

### Tier 1 — Live Analytical, Symmetry & Reversibility Calibration Suite (~3–8 minutes)
Runs mandatory calibration gates across Tracks 1, 2, and 3 into an isolated `repro_out/tier1/` directory:
```bash
docker run --rm -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v "$PWD:/workspace" discrete-spacetime-sim:v1 \
  python3 /workspace/repro/reproduce.py --tier1
```

### Tier 2 — Fixed-Seed Flagship Phenomenology & Emergence Demo (~15–35 minutes on 4–8 cores)
Reproduces representative headline shards (`PH4` DEC vs LHAASO, `PH6` 16-state $SO(10)$ seesaw, `PH7` MICROSCOPE WEP & BMV entanglement, `N01`/`N11` exact ratios & spectral no-go, `exp4` 4D compact $U(1)$ gate) and diffs against `data/ledgers/`:
```bash
docker run --rm -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v "$PWD:/workspace" discrete-spacetime-sim:v1 \
  python3 /workspace/repro/reproduce.py --tier2 --workers 4
```

### Tier 3 — Full Multi-Core Sweep Profiles
List all 34 sweep profiles (`gauge-001..028`, `norm-001..004`, `pheno-001..002`) and exact commands:
```bash
python3 repro/reproduce.py --list-profiles
```

### Independent Lean 4 Formal Proof Verification (`2,167` declarations, `0 sorryAx`)
**Option A — Self-contained Docker container (all 17 modules including `SmokeTest.lean`):**
```bash
docker build -f docker/Dockerfile.lean -t discrete-spacetime-lean:v1 .
docker run --rm --network none -v "$PWD:/workspace" discrete-spacetime-lean:v1 \
  python3 /workspace/repro/reproduce.py --verify-lean
```
**Option B — Native `elan` / Lean `v4.29.1` (all 16 standalone Mathlib physics modules, no Docker):**
```bash
cd formal
lake -f lakefile.standalone.toml exe cache get
lake -f lakefile.standalone.toml build WolframGaugeStandalone
```

---

## Methodology & AI-Assisted Research Disclosure

This investigation was conducted as a human-directed, AI-assisted computational physics and formal verification campaign. Every scientific claim is designed to be evaluated **strictly on independent verifiable artifacts**, not narrative provenance: deterministic Dockerized simulation code, mandatory machine-precision calibration gates, $>5\sigma$ null-control dominance across $\ge 3$ scales, `29` independent Wolfram Engine 14.3 symbolic/high-precision cross-checks, and `17` machine-checked Lean 4 / Mathlib proof modules verified offline with zero `sorryAx` and zero `native_decide`. See [`docs/METHODOLOGY.md`](./docs/METHODOLOGY.md) for full details.

---

## Repository Map

- [`REPORT.md`](./REPORT.md) — Complete standalone technical report
- [`docs/EXPERIMENTAL_PROPOSALS.md`](./docs/EXPERIMENTAL_PROPOSALS.md) — Detailed ranking of the most promising physical experiments & current bounds
- [`docs/FALSIFICATIONS.md`](./docs/FALSIFICATIONS.md) — Catalog of all 43 falsified hypotheses and dead ends
- [`docs/CLAIM_TRACEABILITY.md`](./docs/CLAIM_TRACEABILITY.md) — Exact mapping from findings to ledger records, code, Lean theorems, and Wolfram checks
- [`docs/METHODOLOGY.md`](./docs/METHODOLOGY.md) — 4-gate promotion standard, statistical protocol, and verification rules
- [`repro/reproduce.py`](./repro/reproduce.py) — Unified CLI for Tiers 0–3 and Lean axiom auditing
- [`simulations/`](./simulations/) — Full Python simulation solvers (`gauge_lib/`, `gauge_sweep.py`, `norm/`, `pheno/`)
- [`formal/`](./formal/) — 17 Lean 4 / Mathlib `v4.29.1` formalization modules (`37,651` lines)
- [`data/ledgers/`](./data/ledgers/) — Append-only JSONL ledgers (`2,136` records + `303` geometric archive substrates)
- [`data/wolfram_crosschecks/`](./data/wolfram_crosschecks/) — `29` Wolfram Engine 14.3 audit JSONs
- [`docker/`](./docker/) — Self-contained `Dockerfile.playground`, `Dockerfile.lean`, and `Dockerfile.hre-cuda`

---

## Archival Integrity & OpenTimestamps

Release archives include deterministic ZIP bundles and `SHA256SUMS.txt` manifests suitable for cryptographic timestamping via [OpenTimestamps](https://opentimestamps.org/) and permanent archival DOI minting via [Zenodo](https://zenodo.org/). The original `v1.0.0` release manifest ([`SHA256SUMS.v1.0.0.txt`](./SHA256SUMS.v1.0.0.txt)) and its Bitcoin-anchored proof ([`SHA256SUMS.v1.0.0.txt.ots`](./SHA256SUMS.v1.0.0.txt.ots), confirmed in Bitcoin mainnet blocks `#982526` and `#982527`) are preserved verbatim alongside the current `SHA256SUMS.txt`.

## Citation

See [`CITATION.cff`](./CITATION.cff).
