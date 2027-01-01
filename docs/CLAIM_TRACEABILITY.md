# Claim-to-Artifact Traceability Matrix

Every headline claim in [`REPORT.md`](../REPORT.md) and [`docs/EXPERIMENTAL_PROPOSALS.md`](./EXPERIMENTAL_PROPOSALS.md) maps directly to archived JSONL ledger records, Python simulation modules, Wolfram Engine 14.3 audit JSONs, and machine-checked Lean 4 theorems. All ledger keys below are verified programmatically by `python3 repro/reproduce.py --verify-ledgers`.

---

## Track 1 — Emergent Gauge Structure, Matter & Spacetime Co-Evolution

| Finding | Representative Verified Ledger Key `(rule_key, exp_id, scale_tag)` | Simulation Module & Profile | WL 14.3 Cross-Check | Lean 4 Formalization |
|---|---|---|---|---|
| **4D $U(1)$ Coulomb survival (`bdyF = 0, CV ≤ 0.355`)** | `('g5_pachner_2rule_ergodic_T3', 'exp4_compact_u1_lgt', 'closed_T3_3size_highstat_g5')` | `simulations/gauge_lib/sweeps/exp_gauge005.py` (`--profile gauge-005`) | `track1/gauge005_wl_crosscheck.json` | `LatticeGaugeCenter.lean` |
| **5-nine real-space $1/r$ Coulomb & zero anomalous running** | `('g11_w2_b08_selfnorm_local_strict_ke8_zv16_T3', 'exp4_compact_u1_lgt', 'L6_T6_alpha_eff_selfnorm_null5_w2_g11')` | `exp_gauge011.py` (`--profile gauge-011-wave2`) | `track1/gauge011_wl_crosscheck.json` | `SakharovGaugeAndGreen.lean` |
| **Live 4D Kähler–Dirac QED & $SU(2)$ HMC** | `('g6_kd_local_strict_ke7_zv16_T3', 'exp7_kahler_dirac_u1', 'L3_T4_kd4d_plus_L4_slice_g6')`, `('g12w2_b10_su2_hmc_local_strict_T4_m25', 'exp7_kahler_dirac_u1', 'L3_T4_m25_su2_dynamical_HMC_v2_g12')` | `exp_gauge006.py`, `exp_gauge012.py` | `track1/gauge006_wl_crosscheck.json`, `gauge012_wl_crosscheck.json` | `KahlerDiracPairing.lean`, `ChiralSymmetryAndReggeDynamics.lean` |
| **3-Color $SU(3)$ confinement, $\mathbb{Z}_3$ center & AF scaling** | `('g11_b09_su3_tscale_local_strict_ke8_zv16_T3', 'exp6_su2_vs_u1_lgt', 'L4_T4_6_8_10_su3_asymptotic_freedom_g11')` | `exp_gauge011.py`, `exp_gauge012.py` | `track1/gauge011_wl_crosscheck.json` | `LatticeGaugeCenter.lean`, `ContinuumAndCohomology.lean` |
| **Exact `CochainCup` $Q_{\text{top}} = \int F \cup F$ split** | `('g12_b11_qtop_local_strict_ke8_zv16_T3', 'exp4_compact_u1_lgt', 'L3_L4_T4_cup_chi_top_u1_vs_su2_g12')` | `exp_gauge012.py` (`--profile gauge-012`) | `track1/gauge012_wl_crosscheck.json` | `ContinuumAndCohomology.lean` |
| **Pure-emergence manifold-selective non-Abelian holonomy** | `('exp8D_w2_cyc4_twist_swap_T2', 'exp8_emergent_multiway_gauge', 'blind_bfs_plus_wilson_loop_null20_w2_g10')`, `('exp8D_w2_cyc4_twist_swap_T3_b12', 'exp8_emergent_multiway_gauge', 'blind_bfs_plus_wilson_loop_null20_w2_g10')` | `exp_gauge010.py`, `exp_gauge011.py` | `track1/gauge010_wl_crosscheck.json` | `SpectralActionAndMonodromy.lean` |
| **Localized continuous WZ curvature & cap-free 4D Regge** | `('g14_b23_local_wz_3d_T3_L4_L5', 'exp8_emergent_multiway_gauge', 'b23_localized_wz_so4_3d_L4_L5_g14')`, `('cal_b22_3stage_regge_su3_g14', 'exp4_compact_u1_lgt', 'b22_regge_3stage_gate_g14')` | `exp_gauge014.py` (`--profile gauge-014`) | `track1/gauge014_wl_crosscheck.json` | `GaussBonnetAndRefinement.lean`, `ChiralSymmetryAndReggeDynamics.lean` |
| **Zero-gravity fermion smoothing (`λ_R = 0`) & `SusyHodgeDet`** | `('cal_b45_zero_dial_induced_u1_hmc_g20', 'exp7_kahler_dirac_u1', 'b45_zero_dial_induced_u1_gate_v2_g20')` | `exp_gauge015.py`–`exp_gauge020.py` | `track1/gauge015_wl_crosscheck.json`–`gauge020_wl_crosscheck.json` | `SusyHodgeDet.lean`, `SakharovGaugeAndGreen.lean` |
| **Zero-dial (`β₀ ≡ 0`) 3-group emergence & 3D gapless mergers** | `('g22_b50_su3_loc_L4_T4_m025_Nf32_cold', 'exp7_kahler_dirac_u1', 'b50_tight_creutz_su3_loc_L4_T4_m025_Nf32_cold_g22')`, `('cal_b51_3d_gapless_2sol_merger_g22', 'exp8_emergent_multiway_gauge', 'b51_3d_gapless_2sol_merger_gate_v5_g22')` | `exp_gauge020.py`–`exp_gauge022.py` | `track1/gauge022_wl_crosscheck.json` | `SakharovGaugeAndGreen.lean`, `ContinuumAndCohomology.lean` |
| **Full 5-multiplet 1-gen SM, Tong $\mathbb{Z}_6$ & live liberation** | `('g25_b60_triple_z6m236_S3_T76_s1', 'exp7_kahler_dirac_u1', 'b60_triple_sm_joint_um_z6m236_S3_T76_s1_g25')`, `('g25_b60_triple_lib111_S3_T76_s2', 'exp7_kahler_dirac_u1', 'b60_triple_sm_joint_um_lib111_S3_T76_s2_g25')` | `exp_gauge025.py`–`exp_gauge028.py` | `track1/gauge025_wl_crosscheck.json`–`gauge028_wl_crosscheck.json` | `StandardModelQuotientAndScaling.lean`, `BifundamentalAndAnomalyInflow.lean`, `RenormalizationAndRunning.lean`, `DebyeScreeningAndPolyakovRenorm.lean` |

---

## Track 2 — Coupling Normalization Bounds & Selection No-Go Theorems

| Finding | Representative Verified Ledger Key `(rule_key, exp_id, scale_tag)` | Simulation Module & Profile | WL 14.3 Cross-Check | Lean 4 Formalization |
|---|---|---|---|---|
| **`NH1`–`NH4`: SM ratios, MPP no-go, WZ rigidity no-go** | `('n02_slush_U1_local_strict_L4_T5', 'n02_mpp_attractor', 'n02_extensive_slush_pinning_n01')`, `('cal_n01_sm_coupling_ratios_g01', 'n01_sm_coupling_ratios', 'n01_sm_ratios_calibration_gate_v2_n01')` | `simulations/norm/sweeps/exp_norm001.py` (`--profile norm-001`) | `track2/norm001_wl_crosscheck.json` | `NormalizationBounds.lean` (`162` decls) |
| **`NH5`–`NH8`: QED spin-2 AS no-go, foliation dichotomy, GUT probe** | `('cal_n05_gravity_asymptotic_safety_g02', 'n05_asymptotic_safety_flow', 'n05_gravity_as_calibration_gate_n02')`, `('n04_fol4d_L6_trans', 'n04_foliation_invariance', 'n04_foliation_4d_axisAB_n02')` | `exp_norm002.py` (`--profile norm-002`) | `track2/norm002_wl_crosscheck.json` | `FoliationAndAsymptoticSafety.lean` (`127` decls) |
| **`NH9`–`NH12`: Universal $SU(2)/SU(3)$ spin-2 AS no-go, extensive origin, GQW running** | `('cal_n08_nonabelian_grav_and_bz_g03', 'n08_nonabelian_grav_and_bz', 'n08_nonabelian_grav_bz_calibration_gate_v2_n03')`, `('cal_n09_extensive_constraint_origin_g03', 'n09_extensive_constraint_origin', 'n09_extensive_constraint_calibration_gate_v2_n03')` | `exp_norm003.py` (`--profile norm-003`) | `track2/norm003_wl_crosscheck.json` | `ConformalWindowAndExtensiveConstraints.lean` (`124` decls) |
| **`NH13`–`NH16`: Pauli–Villars taming, spectral-action no-go, 3-group GQW `5`-plet** | `('n12_3grp_pure_gauge_L8_b0_85', 'n12_three_group_gqw_running', 'n12_three_group_gqw_running_n04')`, `('n10_SU3_L6_Nf8_pv4_mpv50_b620_m12', 'n10_pv_conformal_step_scaling', 'n10_pv_conformal_step_scaling_n04')` | `exp_norm004.py` (`--profile norm-004`) | `track2/norm004_wl_crosscheck.json` | `PauliVillarsAndSpectralNormalization.lean` (`112` decls) |

---

## Track 3 — Real-World Phenomenology & Experimental Exclusions

| Finding | Representative Verified Ledger Key `(rule_key, exp_id, scale_tag)` | Simulation Module & Profile | WL 14.3 Cross-Check |
|---|---|---|---|
| **`PH1`: Multi-spin spacetime stability, MSSM crumpling & scalar ceiling** | `('cal_p03a_multispin_kabat_rjmcmc_p01', 'p03a_multispin_kabat_stability', 'p03a_multispin_calibration_gate_v2_p01')` | `simulations/pheno/sweeps/exp_pheno001.py`, `exp_pheno001_w2.py` (`--profile pheno-001`, `pheno-001-wave2`) | `track3/pheno001_wl_crosscheck.json` (`all_pass: true`) |
| **`PH2`: Active `dyn4d` photon decoherence & combinatorial LIV tension** | `('cal_p01_maxwell_helicity_liv_p01', 'p01_photon_liv_birefringence', 'p01_liv_birefringence_calibration_gate_p01')` | `exp_pheno001.py`, `exp_pheno001_w2.py` | `track3/pheno001_wl_crosscheck.json` |
| **`PH3`: 3-Color $SU(3)$ Strong CP universality & APE-cooled suppression** | `('p04_su3_theta_freudenthal_reg_T3_L4_T4', 'p04_strong_cp_su3_theta', 'p04_su3_theta_vacua_p01')`, `('cal_p04_su3_cup_strong_cp_p01', 'p04_strong_cp_su3_theta', 'p04_strong_cp_calibration_gate_p01')` | `exp_pheno001.py`, `exp_pheno001_w2.py` | `track3/pheno001_wl_crosscheck.json` |
| **`PH4`: Barycentric DEC Hodge stars rescue LHAASO 2024** | `('cal_p01w3_dec_hodge_star_p02', 'p01_photon_liv_birefringence', 'p01w3_dec_calibration_gate_p02')` | `exp_pheno002.py` (`--profile pheno-002`) | `track3/pheno002_wl_crosscheck.json` (`all_pass: true`) |
| **`PH5`: Zero-dial Holdom dark-photon mixing & Tong $\mathbb{Z}_6$ millicharge** | `('cal_p03b_dark_photon_holdom_p02', 'p03b_dark_photon_kinetic_mixing', 'p03b_holdom_calibration_gate_v2_p02')` | `exp_pheno002.py` (`--profile pheno-002`) | `track3/pheno002_wl_crosscheck.json` |
| **`PH6`: 16-State $SO(10)$ Majorana $\nu_R$ seesaw & generation window** | `('cal_p02_cl6_majorana_seesaw_p02', 'p02_cl6_majorana_seesaw_and_generations', 'p02_majorana_calibration_gate_v2_p02')`, `('p02_ngwin_local_strict_ke8_zv16_T3_Ng3_T4_b435', 'p02_cl6_majorana_seesaw_and_generations', 'p02_generation_window_qcd_v2_p02')` | `exp_pheno002.py` (`--profile pheno-002`) | `track3/pheno002_wl_crosscheck.json` |
| **`PH7`: MICROSCOPE WEP exclusion (14 OOM) & BMV entanglement threshold** | `('cal_p05_wep_bmv_entanglement_p02', 'p05_wep_and_bmv_entanglement', 'p05_wep_bmv_calibration_gate_v2_p02')` | `exp_pheno002.py` (`--profile pheno-002`) | `track3/pheno002_wl_crosscheck.json` |
