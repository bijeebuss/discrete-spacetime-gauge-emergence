# Methodology, Statistical Standards & Verification Protocol

**Author:** Michael C Welnick  
**Applies to:** All computational results (`data/ledgers/*.jsonl`), independent cross-checks (`data/wolfram_crosschecks/`), and Lean 4 formalizations (`formal/WolframGauge/`).

---

## 1. Strict 4-Gate Promotion Standard

Across all three research tracks, no simulation finding is promoted to the headline results in [`REPORT.md`](../REPORT.md) unless it clears **all four** independent gates:

1. **Mandatory Calibration & $>5\sigma$ Null Dominance:**
   - Every experiment class must first pass an automated calibration gate (`CALIBRATION_PASS`) verifying exact analytical benchmarks, local gauge invariance (`< 1e-13`), finite-difference vs. analytic HMC forces (`< 1e-7`), symplectic reversibility (`< 1e-11`), Creutz identity ($\langle e^{-\Delta H}\rangle \approx 1$), or exact RJ-MCMC detailed balance (`revErr = 0.0`).
   - Production observables must exceed matched null controls—degree- and coordination-matched random 2-complexes, Maslov–Sneppen rewired graphs (`nswap = 150,000`), random-orientation complexes, classical LOCC baselines, or symmetric zero-effect arms—by **$>5\sigma$**.
2. **Multi-Scale / Multi-Topology Survival ($\ge 3$ Scales):**
   - Signals must survive or sharpen across at least three distinct system sizes, temporal extents, coupling points, or closed 3-manifold topologies ($T^3$, $S^3$, $\mathbb{R}P^3$, $\Sigma_2 \times S^1$) rather than washing out as finite-size artifacts.
3. **Independent Cross-Validation:**
   - Every promoted finding is confirmed by at least one independent secondary check: a distinct physical observable (e.g., specific heat + Binder cumulant + DeGrand–Toussaint monopole collapse + normalized Polyakov string tension), an independent **Wolfram Engine 14.3** symbolic / 60–80-digit calculation (`data/wolfram_crosschecks/`), and/or a machine-checked **Lean 4** universal theorem (`formal/WolframGauge/`).
4. **Structural Physics Milestone & Honest Scope Boundary:**
   - Claims are restricted to dimensionless structural thresholds, scaling laws, symmetry selections, or rigorous falsifications. No unanchored GeV mass estimates or digit-matching numerology are permitted. Every result explicitly states its inputs and remaining limitations.

---

## 2. Append-Only Data Ledgers & Superseded Runs

All simulation outputs are recorded in append-only JSON Lines ledgers under [`data/ledgers/`](../data/ledgers/):
- `gauge_results.jsonl`: `1,326` records across 28 sweeps (`gauge-001`–`gauge-028`)
- `norm_results.jsonl`: `469` records (`438` unique `(rule_key, exp_id, scale_tag)` keys) across 4 sweeps (`norm-001`–`norm-004`)
- `pheno_results.jsonl`: `341` records (`339` unique keys) across 2 sweeps (`pheno-001`–`pheno-002`)
- `results.jsonl` + `gauge003_survivors.json`: `303` archived discrete-geometry substrates + Stage-1 simplicial screening catalog

Because ledgers are strictly **append-only**, early calibration iterations (`v1` gates tightened or refined into `v2`/`v3`) and cleanly falsified hypotheses (`CLEAN_NEGATIVE`) remain permanently preserved in the ledgers rather than deleted. Running `python3 repro/reproduce.py --verify-ledgers` audits every row, schema field, and calibration pass status automatically.

---

## 3. Formal Verification Standard (Lean 4 / Mathlib `v4.29.1`)

Universal algebraic, geometric, cohomological, group-theoretic, and renormalization-group identities supporting the simulations are formalized in [`formal/WolframGauge/`](../formal/WolframGauge/):
- **17 modules**, **37,651 lines**, **2,167 audited declarations** (`2,106` explicit `theorem`/`lemma` declarations).
- **Strict Axiom Audit (`scripts/lean_check.py axioms --forbid-native-decide`):** Every module is audited offline (`--network none`) to depend **strictly** on Lean's three standard foundational axioms `{propext, Classical.choice, Quot.sound}`—with **zero `sorryAx`**, **zero custom axioms**, and **zero `native_decide` (`Lean.ofReduceBool` / `Lean.trustCompiler`)**.
- **Scope Clarity:** Lean 4 proofs establish exact universal mathematical theorems (e.g., gauge covariance, Hodge cancellation, anomaly sums, symplectic reversibility, convexity no-go bounds, RG monotonicity, and BMV witness thresholds). Empirical phase boundaries and Monte Carlo expectations are established statistically by the Dockerized simulations, not claimed as formal proofs.

---

## 4. Independent Wolfram Engine 14.3 Cross-Checks

Across 29 sweeps (`23` in Track 1, `4` in Track 2, `2` in Track 3), critical algebraic operators—exterior derivatives $d_0, d_1, d_2$, Alexander–Whitney `CochainCup`, barycentric DEC Hodge stars, Kähler–Dirac operators $D_{3+1}(A)$, $SU(2)/SU(3)$ gauge covariance & $\mathbb{Z}_3$ center identities, Tong $\mathbb{Z}_6$ quotients, $SO(10)$ 16-state anomalies, Holdom dark-$C$ cancellation, and BMV entanglement witnesses—were independently reconstructed in **Wolfram Engine 14.3** (including cross-checks against Wolfram Institute's `InfraGeometry` and `InfraGaugeTheory` packages) at exact symbolic or 60–80-digit arbitrary precision. All 29 audit JSONs are preserved in [`data/wolfram_crosschecks/`](../data/wolfram_crosschecks/).

---

## 5. Human-Directed, AI-Assisted Workflow Disclosure

This research program was conducted using an iterative, human-directed, AI-assisted computational and formalization workflow (combining human research direction, experimental prioritization, and architectural review with AI-assisted solver implementation, multi-core sweep execution, primary-literature verification against arXiv LaTeX sources, and Lean 4 proof engineering).

In accordance with open-science best practices, **no result relies on trust in how the code or proofs were authored**:
- Every simulation runs deterministically inside pinned Docker containers (`docker/Dockerfile.playground`) with single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`).
- Every formal theorem is mechanically type-checked and axiom-audited by Lean 4 (`docker/Dockerfile.lean` or standalone `lake build`).
- Every negative result and dead end encountered during the program is reported openly in [`docs/FALSIFICATIONS.md`](./FALSIFICATIONS.md).
