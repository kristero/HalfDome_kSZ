# fullsnap_production_v2: extraction schema 5 (2026-11-25; schema 4 of 2026-11-24 plus BB S5)

**Read this section first.** This runner is a copy of `../fullsnap_production/` (left unchanged: its code hashes
are part of the identities of every existing product), extended with the user decisions of 2026-11-16/18
(`../overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/inventory/DECISIONS_20261116.md`, "Added 2026-11-18"; D1 in
`../overlap_covariance_L1_m9_0077_20261012/BC_power_split_cuts_models_20261111/DECISIONS_20261112.md`).
Details per file: `CHANGELOG.md`. Gate, numbers and launch command: `../overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/H2_production_v2/`
(`RESULTS.json`, `NOTES.txt`). **No campaign has been launched with this runner.**

**Schema 5 (BB S5_schema5, 2026-11-25; section "Schema 5" below). This is the current extraction schema.** User 2026-11-25
(`DECISIONS_20261116.md`, "Added 2026-11-25 (second block)"): (a) X-ray sums, "I need the density and pressure, as that is
the focus. Temperature is not needed in this case, nor luminosity alone": sum L_X T is dropped; sum L_X, sum L_X n_e and
sum L_X n_e T are kept. (b) Per-shell particle-noise sums, "Add per-shell sum w^2 (Recommended)": per halo, A2-ii side,
binding class and storage shell the sums of squared particle contributions S2_y = sum_p y_p^2 and S2_e = sum_p N_e,p^2
(`noise_sums`), and post-processing subtracts the resulting particle noise from the Lau+25 covariance (`C_intrinsic`, next
to the unchanged uncorrected `C`). In the same revision: the `mass_flat_hist` weights of small subsets are fixed
(`stacking.mass_flat.small_subset`), the complete-case exclusion of the covariance is documented, and the operational
settings of BB L0 `LAUNCH_PLAN.md` are in `config.json` (scratch on `/data1`, `scratch_batch_GiB` 4.25) and in the run plan
below. The six production sums, the kept X-ray sums, the histograms and the catalogue are bitwise unchanged (maas gate);
the extraction and grid identities are new, so the campaign uses the fresh output root `fullsnap_v2_schema5`.

**Lau covariance noise fix (BB C1_lau_covariance_fix, 2026-11-26; section "Lau covariance noise fix (BB C1)" below).**
Post-processing only (`postrules.py`; no identity, stored sum, `fitting_inputs.hdf5` or uncorrected `C` changes). BB
S5_schema5c_check found the schema-5 `C_intrinsic` = C - diag(N) invalid on real data (negative eigenvalues, same-shell
pressure-density |correlation| up to 2.1). `lau_covariance` now also subtracts the same-shell pressure-density particle-noise
covariance (stored-sum approximation), repairs and flags a non-positive-definite result, and keeps only the diagonal
`sigma_intrinsic` when there are fewer than 3 haloes per dimension. For Lau+25 eq. 29 draws of the intrinsic scatter use
`C_intrinsic` only where `covariance_determined` is true. Stage-0 `stack_statistics.hdf5` files written by the S5 runner copy
must be regenerated with this runner (re-run `--stage prepare`).

**Schema 4 (BB V1_v2_xray_grid_update, 2026-11-24; section "Schema 4" below).** Two changes on top of schema 3:
(a) the gas grid keeps only the not recently AGN-heated gas (the `recent_AGN` mesh is dropped; user 2026-11-24 "Why do you
want to include recently heated AGN gas? In the literature it is excluded."); (b) the X-ray sums gain sum L_X n_e T, so the
X-ray-weighted pressure P_X = k_B sum(L_X n_e T) / sum(L_X) is exact (user 2026-11-24 "x-ray weighting: Yes, it is completely
different, but save it anyways"). Everything else (six production sums, first three X-ray sums, histograms, catalogue,
fit/storage grids) is unchanged; the extraction and grid identities are new, so use a fresh output root (`fullsnap_v2_schema4`
at that time; schema 5 uses `fullsnap_v2_schema5`).

**Gas-grid sums of w^2 (BB V3_w2_wording, 2026-11-25; section "Sums of squared weights" under "Gas grid").** User 2026-11-25
("Ok, add it"): every gas-grid file stores, per field, the sum of squared particle weights sum_p w_p^2, and `gas_grid.hdf5`
stores the per-file values and their file-order sum, so the Poisson shot noise of a gas auto spectrum can be subtracted.
Of the code modules only `gas_grid.py` changed (the grid identity is new; also `test_gas_grid.py`, config help and docs);
`pipeline.py`, the halo extraction identity and every mesh value are unchanged (maas gate passed; all 58 runner tests pass
on maas with none skipped). The same entry corrects wording flagged by BB T1_inner16c_check (fit agreement, shell count,
CPU-noise source).

**Post-processing options: mass-flattening weights, median stacks, scatter/covariance (BB R1_postprocessing_weights_median_scatter,
2026-11-25; section "Post-processing options (BB R1)" below).** User 2026-11-25 ("put the weights in the runner"; "add median
stacks as a post-processing option"; "make sure that the scatter can be computed ... a covariance will be needed for each bin -
M and z ... Erwin Lau 2025"). Three options, all in post-processing (`prepare_inputs.py`, `postprocess.py`, `postrules.py`, config
blocks `stacking` and `scatter_covariance`); with the defaults (unit weights, mean) every archived value is reproduced exactly,
while new keys, the `weights/` group of `fitting_inputs.hdf5` (so its sha256 changes) and `stack_statistics.hdf5` are added
(wording corrected by BB RUNc_check; earlier text said the outputs were reproduced bitwise). Nothing is
added at extraction: BB Q1 found every Lau+25 input already stored, so `pipeline.py`, `gas_grid.py`, `physics.py` and every
extraction and grid identity are unchanged (`physics.py` is hashed into the extraction identity, so the new numerics live in
`postrules.py`). New per-output product `stack_statistics.hdf5`. Neither option is adopted: the statistic and the weights stay
user choices (Q1: B12 fitted a Y-weighted mean, not a median; S2: weights provisional).

## What changed and why

| Change | Where | Why (BB test) |
|---|---|---|
| Measured-halo floor M200c >= 5e11 Msun (`log_mass_min` 11.7, was 12.5). The A2-ii painted-competitor census stays M200c >= 6.6e12. | extraction | User 2026-11-18. F3: 5.0-22x more haloes (2,125,140 extra at z = 0); G2: low-mass stacks measured with production conventions. |
| X-ray-weighted shell sums `xray_sums` (schema 5: sum L_X, sum L_X n_e and sum L_X n_e T; schema 3 stored sum L_X T, schema 4 added sum L_X n_e T, schema 5 dropped sum L_X T) over the hot phase SFR <= 0, T >= 1e5 K of the retained gas. One band taken by name (ROSAT, 0.5-2.0 keV, the Braspenning+24 band). Same A2-ii x binding x storage-shell axes (109 shells since BB T1; 114 in BB K4/V1). | extraction (`xray_io.py`, `pipeline.accumulate_xray`) | User q-2 2026-11-16. F3 sizes, T14/G2 definitions. |
| The extraction identity also records SOAP Code/git hash, the full AGN heating window, the membership source, the particle source, the X-ray band metadata and the library versions. | extraction (`pipeline.provenance`) | T12a: none of these were in the fingerprint. |
| A file task reads each cell once. Scratch rows are kept only for haloes still "open" (released after their last cell), and the 64 MiB chunk cache replaces the 16 MiB one. | extraction (performance only) | H2 gate: about 3,000 open haloes of 46,479 per file. Values are bit-identical to the batched variant and to production. |
| Merged top mass bin: the F2 `adaptive_merged` rule (< 1 % 64-block jackknife error of P and E stacks in the tSZ band and over the fit range; unit weights; node = mean log M). | post-processing (`postrules.py`, `prepare_inputs.rule_products`, `postprocess.fit_bins`) | User 2026-11-18. F2 recommended_binning; G1: merged laws equal interpolated laws. |
| Gas grid per snapshot `gas_grid.hdf5` (not recently AGN-heated gas): Compton-y and sigma_T x electron number of every gas particle that SOAP does not flag as recently AGN-heated, on N = 128 interlaced CIC meshes with fold factors 1-256 (L1) or 1-1024 (L2p8) (schema 4; the recently heated mesh of J2 was dropped in BB V1; heated particles are read and counted, never deposited). Since BB V3_w2_wording each file also stores sum_p w_p^2 per field (`particle_sums_w2`; merged: per file and the file-order sum `particle_sums_w2_total`) for the gas auto-spectrum shot noise. Separate module and identity; halo products unchanged. | extraction, own stages `grid` and `grid_merge` (`gas_grid.py`) | User 2026-11-19: 2-halo amplitude (halo x gas cross spectrum, not-recently-heated gas since schema 4) for every snapshot by post-processing. BB J2_v2_gas_grid. |
| Per-halo per-shell particle-noise sums `noise_sums` (schema 5): S2_y = sum_p y_p^2 [physical Mpc^4] and S2_e = sum_p N_e,p^2 over the particles of the matching y and electron sums, same A2-ii x binding x storage-shell axes; `noise_var/{P,E}/a2ii` in `fitting_inputs.hdf5`; the Lau+25 covariance gains the particle-noise-corrected `C_intrinsic` (delta method; since BB C1 with the same-shell pressure-density cross-noise term, a positive-definiteness guard and a halo-count rule). | extraction (`pipeline.accumulate`, `extract_file`, `merge`; `cleanup_checkpoints` conservation) and post-processing (`prepare_inputs.make_basis/stack_products`, `postrules.rebin_noise_var/noise_covariance/lau_covariance`) | User 2026-11-25 ("Add per-shell sum w^2 (Recommended)"); BB RUNc_check (inner-shell pressure scatter dominated by particle noise), BB S5_schema5. |
| B32 = FIRST drop below 32 % (`b32_crossing_rule`). Both crossings are recorded, and the frozen fixed radii stay unchanged. | post-processing (`truncation.measure`) | D1 2026-11-12; T9. |
| Inner edge = Braspenning+24 rule: at most 16 % of haloes may have an empty shell, in every shell from the edge to the last shell inside the cut. It replaces the provisional 95 %/strict rule for now. | post-processing (`postprocess.trusted_mask`, `postrules.b24_edge`) | User 2026-11-16; F4, G1. |
| Storage shell [0, 0.025 R200c) split into 8 inner shells on the fit-grid log step (edges 0.025/10^(0.0693 k), k = 1..8, down to 0.006974 R200c) plus a central sphere [0, 0.006974); 101 -> 109 storage shells. Every old edge kept; fit, cut and fixed-cut grids unchanged. | extraction (`config.storage_edges`; no code change) | User 2026-11-23 ("split more if there are particles in such small radii shells even"), BB K4_inner_split (13 shells to 0.003140 by the median >= 1 rule); user 2026-11-25 ("If there is no difference between 16% rule and the 1 inner shell rule for the overall profiles and the conequent fits, work with the 16% rule"): BB T1_inner16 found no difference, so the Braspenning+24 16 % rule (8 shells) is used. |
| Post-processing options (defaults = archived baseline): `stacking.weights` 'unit' or 'mass_flat_hist' (mass-flattening inclusion weights, one column per binning, N_eff recorded and used), `stacking.statistic` 'mean', 'median' or 'median_nonzero' (fit target and held-out truth), and the per-(M, z) scatter/covariance product of Lau+25 (`scatter_covariance`), saved with jackknife and bootstrap errors in `stack_statistics.hdf5`. | post-processing (`postrules.py` section 4-6, `prepare_inputs.weight_columns/stack_products`, `postprocess.fit_bin`) | User 2026-11-25; BB S2/S2c, P1/P1c, Q1; BB R1_postprocessing_weights_median_scatter. |

Everything else is identical: the storage shells to 6 R200c (101 old shells kept as exact unions; 109 since BB T1, 114 in BB K4/V1), the smoothing histograms, A2-ii ownership against
the >= 6.6e12 census, the binding axes, not_recent_AGN only, unit halo weights, and both fixed radius options.

## Verification (BB H2_production_v2, maas, 0077 file 17; numbers from its RESULTS.json)
- Haloes >= 10^12.5: catalogue columns, painted neighbours and membership map match production bitwise. The 7,799
  halo parts of file 17 have bit-identical sums and histograms to the production checkpoint.
- Independent brute force: 20 low-mass and 10 X-ray-phase haloes agree within 3.5e-15 (sums and X-ray), with histograms exact.
  The 51 G2 haloes in the file agree in X-ray sums and production sums within 2e-15.
- Reproductions from the saved products: F2 recommended binning 11/11 outputs, F4 B24 edges 36/36, and the T9 first
  crossings plus G1 cuts and edges 94/94.

## Inner split of the central sphere (BB K4_inner_split, 2026-11-23/24)

Measured on L1_m9 z = 0, 0.5, 1, 2. B24-selection gas inside 0.025 R200c is present in the median halo down to
0.0031 R200c only for the 50 most massive haloes at z = 0. In the 0.2-dex bins below 10^13.5 the median halo has a particle in at most
the outer 3 inner shells (down to 0.0155 R200c), and >= 16 % of haloes already have the first inner shell (0.0213-0.025) empty. Gate on 0077 file 17 with old and new grids: outer shells bitwise
equal, inner closure <= 7e-16, rebinned fitting inputs within 1.6e-13, CPU +3.3 %, RSS +7.5 %, checkpoint +2.5 %. Details and
numbers: `CHANGELOG.md` and `../overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/K4_inner_split/`
(`RESULTS.json`). The inner shells are below the smoothing length and the centring offset for most haloes; they are stored
because the user wants them; any use in a fit is a later post-processing choice.

## Inner split by the 16 % rule (BB T1_inner16, 2026-11-24 UTC)

User 2026-11-25 (`DECISIONS_20261116.md`, "Added 2026-11-25"): "If there is no difference between 16% rule and the 1 inner
shell rule for the overall profiles and the conequent fits, work with the 16% rule." `storage_edges` now has 110 edges
(109 shells): the 8 inner edges 0.025/q^k, k = 1..8 (q = 10^0.0693060, the fit-grid step), down to 0.006974 R200c, and a
central sphere [0, 0.006974). The five K4 edges 0.003140-0.005945 (k = 9..13) are removed; nothing else changes.
Symbols: x = r/R200c; Y and N_e = sums of ComptonYParameters and of n_e m/rho over the gas particles; P_e/P200 and n_e/n_sc =
the v2 normalised pressure and electron density (`prepare_inputs.make_basis`).

What T1 measured (numbers in `../overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/T1_inner16/RESULTS.json`):
- Profiles (P1 haloes, z = 0, 0.5, 1, 2; groups 10^12.9-13.1, 10^13.4-13.6 and clusters; K4's 13 mass classes inside
  0.025): every stored shell outside 0.006974 R200c is bitwise identical, per halo and stacked, for pressure and electron density;
  the 8-shell central sphere equals the volume-weighted merge of the six 13-shell cells inside 0.006974 to <= 4.8e-16.
  Integrated Y and N_e inside 0.025, 0.1, R500c and R200c agree to <= 4.4e-16 (per halo) on the two grids.
- Fits: the v2 fit (`postprocess.fit_bin`) on 48 stacks (4 z x 3 classes x P/E x 2 cuts) and on 19 file-17 mass bins gives
  parameters that agree to <= 1.6e-7 relative (often bitwise); masks, acceptance and pass/fail are identical; held-out scores
  agree to <= 1.2e-6 percentage points (BB T1_inner16c_check `out/c1_check.json`: D1_fits_p1, D2_fits_gate; T1 itself found
  bitwise parameters on its inputs, but the cumulative-sum rebinning carries the rounding of the merged inner cells into
  every fit shell, so least_squares can stop at a slightly different point). The fit grid's first shell is [0, 0.025) and `kmin` = 1, so no
  storage shell inside 0.025 is a fit input. The Braspenning+24 edge on the 35-shell grid, and on an extended grid with every
  inner storage edge, is the same on both splits (innermost 0.006974, the 50 most massive haloes at z = 0).
- What is lost: the resolved profile inside 0.006974 R200c. There the next K4 shell inward (0.005945-0.006974) already has
  more than 16 % of haloes without a particle in every measured class and redshift, and the shells are below the SPH smoothing
  length and the centring offset (BB K4). It holds <= 0.94 % of
  Y(< R200c) in the P1 groups at z = 0 and <= 0.003 % in clusters (sum over the merged cells).
- Gate on 0077 chunk file 17 (old config vs new, fresh roots): 46,479 rows; sums, all four X-ray sums and histograms of every
  shell outside 0.006974 bitwise; the merged inner sphere closes to the 13-shell sums within 5.3e-16 (X-ray 2.5e-16, histograms
  exact); fitting inputs: storage columns bitwise, 35/67-shell rebinning <= 6.4e-15 / 1.4e-14 (counts exact as direct sums). Cost: process
  CPU 872 -> 886 s (+1.6 %, run-to-run noise: 114-shell extractions of file 17 took 871.9-890.0 s, namely T1 old 871.9,
  V1 new 881.8, K4 new 885.0, V1 old 890.0; K4's 856.7 s was its 101-shell run; BB T1_inner16c_check), RSS 3.40 -> 3.30 GiB, checkpoint -0.6 %, scratch 755,136 -> 722,016 bytes per
  open halo.

## Schema 4 (BB V1_v2_xray_grid_update, 2026-11-24)

User 2026-11-24 (`DECISIONS_20261116.md`, "Added 2026-11-24"): "x-ray weighting: Yes, it is completely different, but save
it anyways." and "Why do you want to include recently heated AGN gas? In the literature it is excluded."

Definitions. i = a gas particle of the halo's extraction sphere in the hot X-ray phase (SFR_i <= 0 and T_i >= 1e5 K) of the
retained, not recently AGN-heated gas; L_i = ROSAT 0.5-2 keV luminosity [erg/s]; n_e,i = electron number density
[physical Mpc^-3]; T_i = temperature [K]; k_B = 1.380649e-23 J/K. Each sum runs over the particles i of one
(A2-ii side, binding class, storage shell) cell of `xray_sums`.

1. X-ray sums: `xray_sums[..., q, :]` holds q = 0 sum L_i, 1 sum L_i n_e,i, 2 sum L_i T_i and (new) 3 sum L_i n_e,i T_i
   [erg/s Mpc^-3 K]. The X-ray-weighted electron pressure P_X = k_B sum(L n_e T) / sum(L) [J per physical Mpc^3] is now exact;
   k_B n_X T_X with n_X = sum L n_e / sum L and T_X = sum L T / sum L differs from it when n_e and T are correlated in the cell
   (inside R200c of the 60 gate haloes n_X T_X / P_X = `B_bruteforce.haloes[].nXTX_over_PX_inside_R200c`).
2. Gas grid: only `not_recent_AGN` gas is deposited (section "Gas grid"); the J2 `recent_AGN` mesh is gone.

Gate (maas, 0077 chunk file 17, runner before and after V1 in fresh roots; V1 `out/gate_checks.json`, passed): the six sums, the
histograms and q = 0-2 are bitwise equal for all 46,479 rows; q = 3 equals an independent brute force for 60 haloes
(10^11.73-10^14.30 Msun) to 4.8e-15 (tolerance 1e-12); the not_recent_AGN mesh is bitwise the J2 mesh; a 2-file merge is
bitwise the file-order sum. After the gate only the preflight `storage_note` string changed in `pipeline.py` ('three' ->
'four X-ray-weighted quantities'); V1 `code/v1_ast_identity.py` shows the two syntax trees are otherwise equal.

Cost (V1 `out/v1_cost.json:extrapolation`): file-17 checkpoint +8.3 % (259,557,709 -> 281,068,129 bytes), CPU change below
run-to-run noise (890.0 -> 881.8 s). Per L1 output + 1.36 GB checkpoints and + 1.18 GB `shell_sums.hdf5`, at most + 0.22 CPU h;
per L2p8 output + 29.7 GB and + 25.8 GB, at most + 4.8 CPU h. Hot-phase volume sums (hot-phase count, y, N_e; not stored, so
hot-phase volume-weighted profiles cannot be made) were priced and NOT added: + 2.25 / + 1.95 GB per L1 and + 49 / + 43 GB per
L2p8 (checkpoints / shell_sums, proxy estimate), <= 0.06 CPU h per L1.

## Schema 5 (BB S5_schema5, 2026-11-25)

User 2026-11-25 (`DECISIONS_20261116.md`, "Added 2026-11-25 (second block)"): row "X-ray sums", "Save only one per shell,
which will be the most general solution for X-ray observational comparison" and "I need the density and pressure, as that is
the focus. Temperature is not needed in this case, nor luminosity alone"; row "Per-shell particle-noise sums", "Add per-shell
sum w^2 (Recommended)", bundled with the X-ray change into one schema change and one gate. Details and numbers:
`../overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/S5_schema5/` (`RESULTS.json`, `NOTES.txt`).

Definitions. A cell is (halo h, A2-ii side a, binding class b, storage shell j). p = a retained (not recently AGN-heated) gas
particle of the cell; y_p = ComptonYParameters [physical Mpc^2]; N_e,p = n_e,p m_p / rho_p [electrons]. For the X-ray sums,
i = a particle of the cell in the hot phase (SFR_i <= 0 and T_i >= 1e5 K); L_i = ROSAT 0.5-2 keV luminosity [erg/s];
n_e,i = electron number density [physical Mpc^-3]; T_i = temperature [K]; k_B = 1.380649e-23 J/K.

1. X-ray sums: `xray_sums[..., q, :]`, q = 0 sum L_i, 1 sum L_i n_e,i, 2 sum L_i n_e,i T_i (the schema-4 columns 0, 1, 3,
   computed by the unchanged statements). X-ray-weighted electron density n_X = sum L n_e / sum L [physical Mpc^-3] and
   pressure P_X = k_B sum L n_e T / sum L [J per physical Mpc^3]. T_X = sum L T / sum L is no longer available.
2. Noise sums: `noise_sums[h, a, b, 0, k, j]` = S2 = sum_p q_p^2 with q = y (k = 0, `S2_y_Mpc4`, physical Mpc^4) or
   q = N_e (k = 1, `S2_electrons`), over exactly the particles of `sums[h, a, b, 0, 3 or 4, j]`. They are written to the file
   checkpoints and `shell_sums.hdf5` (attributes `noise_quantities`, `noise_axes`, `noise_units`), conserved by
   `cleanup_checkpoints`, and the `noise_sums` config key is part of the extraction identity.
3. Fitting inputs: `noise_var/P/a2ii` and `noise_var/E/a2ii` (units of (P/a2ii)^2 and (E/a2ii)^2), var_hj = S2_hj / D_hj^2,
   with S2 summed over the kept side and every binding class (the particles of P/a2ii and E/a2ii) and D_hj the profile
   denominator: V_j r200c^3 P200 / PE_PER_Y_VOLUME (P) or V_j r200c^3 n_sc (E), V_j = 4 pi / 3 (x_{j+1}^3 - x_j^3). On a
   coarser shell k (the union of storage shells j): var_k = sum_{j in k} var_j V_j^2 / V_k^2, exactly (`postrules.rebin_noise_var`).
4. Particle-noise correction of the Lau+25 covariance (`postrules.noise_covariance`, `lau_covariance(noise_var=...)`,
   config `scatter_covariance.noise_correction`, default true). For one halo-shell let X = sum_p q_p and f = X / D (D
   deterministic). The particles are one realisation of a marked Poisson process, so Var(X) = E[sum_p q_p^2] (Campbell's
   theorem), estimated by S2. A first-order Taylor expansion of ln X about its mean mu, ln X = ln mu + (X - mu)/mu -
   (X - mu)^2/(2 mu^2) + ..., gives the delta-method noise variance of ln f:
   v = Var(ln f) ~ Var(X) / mu^2 ~ S2 / X^2 = var / f^2 (relative error O(v); for equal weights v = 1/c with c the particle
   count, the stored equal-weight diagnostic <1/c>). Distinct shells hold distinct particles and haloes are independent, so
   the noise is diagonal. For the measured covariance C = sum_h w_h r_h r_h^T / (W - sum_h w_h^2 / W) (W = sum_h w_h, r_h
   the residual about the weighted mean) of y_hi = ln f_hi + e_hi with independent noise e_hi of variance v_hi,
   E[C_ij] = C_int,ij + delta_ij N_i with N_i = (sum_h w_h v_hi - sum_h w_h^2 v_hi / W) / (W - sum_h w_h^2 / W) (unit weights:
   the mean of v_hi over the used haloes); about the KLLR trend this holds to O(1/N_K), N_K = haloes inside one kernel.
   Stored next to the unchanged C, corr and sigma: `noise_diag` (N), `noise_share` (N / diag C), `C_intrinsic` = C - diag(N),
   `sigma_intrinsic`, `corr_intrinsic` (NaN where C_int,ii <= 0), `n_negative_intrinsic_variance`, their jackknife errors
   (N recomputed in each replicate), `noise_rel_var_mean` and `noise_effective_particles_median` (median X^2 / S2 of the
   used haloes). In S5 the same-shell P-n_e element was not corrected (it needs sum_p y_p N_e,p, not stored); BB
   S5_schema5c_check found the resulting `C_intrinsic` indefinite with |corr_intrinsic| > 1 on real data. **Superseded by BB
   C1** (section "Lau covariance noise fix (BB C1)"): `C_intrinsic_raw` = C minus the full noise matrix (diagonal plus the
   same-shell P-n_e cross term) and `C_intrinsic` = its positive-definite repair, or diagonal only for too few haloes.
   Validity of the first-order term (S5 Monte Carlo, `code/s5_synthetic.py`: Poisson particles with log-normal weights of
   scatter sigma_q; `out/s5_synthetic_maas.json:item_3`): with >= 40 particles per halo-shell and log-normal weight scatter sigma_q = 0.14 or 0.8 the correction leaves at
   most about 6 % of the noise bias of the diagonal (Monte Carlo errors up to about 5 % of the small bias at 400 particles);
   with 5-20 particles it leaves 1-31 % (sigma_q <= 0.8), and for heavy-tailed weights (sigma_q = 1.5) 9-63 % (400 down to 5
   particles), because the plug-in mean of S2 / X^2 is below the exact Var(ln X): 0.68-0.79 of it at 3-10 particles for
   sigma_q = 0.8 and 0.34-0.50 for 1.5 (at 3 equal-weight particles it is 1.33 of it, since the complete case drops empty
   shells). In the 0077 file-17 checkpoint the particle weights inside one cell scatter little: S2 / (S1^2 / c) has median
   1.065 and 90th percentile 2.0 for y, and 1.0001 and 1.04 for N_e, over the occupied cells of the first 2,000 rows
   (S5 `out/gate_checks.json:A_halo_files.S2_over_S1sq_per_count_first2000rows`; for log-normal weights this ratio is
   exp(sigma_q^2), i.e. sigma_q of about 0.25 (median) to 0.83 (90th percentile) for y).
   On real data (S5 mini output: 3,380 complete haloes >= 10^12.7 of 0077 file 17, `out/mini_compare.json:covariance_noise`):
   the particle noise N_i / C_ii is 8-42 % of the measured ln P variance and 14-75 % of the ln n_e variance in the
   10^12.7-13.7 fit bin (2,661 of 3,106 haloes complete on 0.27-1.34 R200c), 1-28 % and 3-92 % in 10^13.7-14.1 (172 of
   206; 0.047-1.34 R200c) and 0.3-38 % and 1-82 % in 10^14.1-15.1 (61 of 68; 0.025-1.34 R200c), largest in the inner shells
   (KLLR trend; the delta-method noise of ln P is 1.06-1.64 times the equal-weight floor <1/c>). In the innermost shells the median
   halo has only 2-7 effective particles (`noise_effective_particles_median`), outside the validity range above, so
   C_intrinsic there is indicative only. With the correction sigma(ln P) of the innermost shell goes from 0.98 to 0.81,
   1.86 to 1.72 and 2.40 to 2.30 in the three bins; no intrinsic variance is negative. The pressure scatter is therefore
   not noise-dominated anywhere in these bins (share <= 42 %), while the inner electron-density scatter is (up to 92 %).
5. Small subsets of mass-flattened bins (BB RUNc_check recommendation): `stacking.mass_flat.small_subset` `parent`
   (default) gives a training or held-out fold, a leave-one-fold-out B32 stack or a jackknife replicate with fewer than
   `unit_below` (20) haloes of a bin with >= 20 the bin's own weights restricted to it, w_h = parent_h N_s / sum c parent
   (N_s = haloes in the subset); `unit` keeps the R1 fallback to unit weights. Unit weights (the default `stacking.weights`)
   are unaffected.
6. Complete-case covariance (BB RUNc_check): the exclusion of haloes with an empty shell is selective (12-35 % in the 0077
   demo) and is now documented in `lau_covariance`, `_parameter_help.scatter_covariance` and the R1 section;
   `max_excluded_fraction` limits it (validated in [0, 1)).
7. Operational settings (B2 of BB L0 `LAUNCH_PLAN.md`): `scratch_root` `/data1/nagainis_fullsnap_v2_schema5`,
   `scratch_batch_GiB` 4.25 (re-derived for the schema-5 slot of 727,248 bytes: 1,476.4 slots per GiB, 6,274 slots at
   4.25 GiB, above the largest measured L1 open-halo peak 5,964), `workers` 1 per lane; section "Run plan on maas".

Gate (maas, 0077 chunk file 17, the runner at the R1 receipt (schema 4) and this runner (schema 5) in fresh roots;
S5 `out/gate_checks.json`, passed): 46,479 halo parts; rows equal; the six sums, both histograms and the kept X-ray sums (new q = 0, 1, 2 vs old
q = 0, 1, 3) bitwise equal (0 rows differ); sum L_X T is absent (quantity list, X-ray shape (46,479, 2, 3, 1, 3, 109),
attributes); `noise_sums` has shape (46,479, 2, 3, 1, 2, 109), is zero exactly where the matching sum is zero (71,245 of
2,319,017 occupied cells per field hold only particles with zero y and N_e; the first run of the check wrongly required
an empty cell there and was recomputed with stage `recheck_a`), satisfies S1^2 / c <= S2 <= S1^2 everywhere and has no
negative or non-finite value; the identities differ. Independent brute force (own h5py reader, `np.add.at`) for 60 haloes
of 10^11.70-10^14.65 Msun: S2_y within 3.0e-16, S2_e within 5.6e-15, the six sums within 7.6e-15 and the X-ray sums
within 5.6e-15 (tolerance 1e-12), zero patterns equal, histograms exact. Resources old -> new: process CPU 882.6 ->
900.5 s (+2.0 %; writing +15.9 s), peak RSS 3.30 -> 3.32 GiB, checkpoint 279,320,192 -> 310,054,396 bytes (+11.0 %;
`xray_sums` -21,369,589 bytes, `noise_sums` +46,883,592 bytes), peak scratch 2.127 -> 2.142 GB for 2,946 open haloes in
one pass, 722,016 -> 727,248 scratch bytes per open halo (1,487.1 -> 1,476.4 slots per GiB). `/data1` had 48.78 GiB
available.

Serial stages (S5 `out/mini_compare.json`; the runner's own merge, make_basis, prepare with stack products and cleanup
`--verify-only` on the one-file mini output, old vs new): 3,380 complete haloes >= 10^12.7 (3 adaptive fit bins); the SOAP aperture gate passed in both; merged sums,
histograms and kept X-ray sums bitwise; all 52 datasets of the old `fitting_inputs.hdf5` are bitwise equal in the new
one, the only new datasets are `noise_var/P/a2ii` and `noise_var/E/a2ii` (equal to an own S2 / D^2 recomputation within
8.8e-16); all 524 datasets of the old `stack_statistics.hdf5` are bitwise equal (the mass_flat_hist products too), plus
60 new covariance datasets; `radius_comparison.json`: 72,398 of 72,403 old leaves identical, the 5 others are code and
file hashes, 59 new leaves; the conservation check passed in both (new noise sums: relative difference 0). CPU old ->
new: merge 46.2 -> 47.1 s, make_basis 23.7 -> 25.1 s, rest of prepare 29.6 -> 27.6 s and conservation check 19.6 ->
18.2 s (the last two within run-to-run noise); 0.51 GiB peak RSS; `shell_sums.hdf5` 42.4 -> 45.6 MB (+7.5 %),
`fitting_inputs.hdf5` 15.08 -> 19.32 MB (+28 %).

Cost (S5 `RESULTS.json:cost`; method in S5 `code/build_results.py`): per L1 output (0077 numbers scaled by 2,942,806 halo parts and 2,547,008 haloes): checkpoints + 1.95 GB
(noise sums + 2.97 GB, dropped sum L_X T - 1.35 GB), `shell_sums.hdf5` + 1.68 GB, `fitting_inputs.hdf5` <= + 3.2 GB (an
upper estimate from the >= 10^12.7 mini haloes), extraction + 0.32 CPU h (file-17 difference x 64, + 2.0 %), serial stages
about + 0.65 h (merge + 0.22, make_basis + 0.29, conservation check + 0.14 h; + 3 % of about 23 h). Per L2p8 output
(H2 L2p8/L1 storage ratios, gas-particle ratio 21.95): + 42 GB checkpoints, + 37 GB `shell_sums.hdf5`, about + 5-7 CPU h
of extraction. The preflight estimate of uncompressed sums at 0077 grows from 124.1 to 136.5 GiB.

Tests: runner tests on maas from a hash-checked copy (22 code files equal to the laptop runner): 76 ran, 0 skipped, all OK
(test_contract 55 incl. the new class `SchemaFive` (10 tests), `StackingR1`, `InnerSplit` and `MaasReproduction`;
test_campaign 4; test_gas_grid 17); laptop: 76 ran, OK, the 3 maas-only tests skipped by design. Negative control: the
new `SchemaFive` on the old runner fails all 10 (maas and laptop). Independent synthetic checks with own code (S5
`code/s5_synthetic.py`, laptop and maas): X-ray sums vs a particle loop within 2.8e-16 and bitwise the old columns 0, 1, 3;
S2 vs a particle loop within 5.2e-16; six sums and histograms bitwise the old runner; runner covariance, noise diagonal and
C_intrinsic equal to an own implementation within 7.3e-15. Receipt: `receipts/runner_s5_schema5_20261126T061928Z.sha256` (the newest at that time).

## Lau covariance noise fix (BB C1_lau_covariance_fix, 2026-11-26)

Post-processing only: `postrules.py` (outside every extraction and grid identity, and not among the functions the fast tools
validate), its tests, this README, `CHANGELOG.md` and `_parameter_help.scatter_covariance`. `prepare_inputs.py` is unchanged
(it is hashed into `fitting_inputs.hdf5` and its `make_basis` text is validated by the fast tools), so the stored sums,
`fitting_inputs.hdf5`, every identity and the uncorrected `C`, `corr`, `sigma` are unchanged. Details and numbers:
`../overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/C1_lau_covariance_fix/` (`RESULTS.json`, `NOTES.txt`).

**Why.** BB S5_schema5c_check (`RESULTS.json:must_fix_before_the_covariance_product_is_used`) found the S5 product
`C_intrinsic` = C - diag(N) invalid on real data (0077 chunk file 17, all three fit bins, both mass-trend modes): negative
eigenvalues (KLLR: 9, 24 and 32) and same-shell pressure-density |corr_intrinsic| up to 1.50, 2.10 and 1.51. Two causes.
(1) The same particles carry y_p and N_e,p, so the particle noise of ln f^P and ln f^E in one shell is almost fully
correlated (correlation coefficient median 0.995 / 0.984 / 0.907 inside 0.1 / 0.1-1 / 1-4 R200c; S5c
`out/c5_bf.json:cross_term`), and that covariance was not subtracted. (2) C - diag(N) of a sample covariance with few
haloes per dimension (172 haloes for 42 dimensions, 61 for 50) need not be positive semi-definite.

**What.** Symbols: halo h of one fit bin, weight w_h, W = sum_h w_h; fit shell k of the covariance shells S; joint vector
[ln f^P(S), ln f^E(S)] with f^P = P/a2ii, f^E = E/a2ii; for the particles p of one halo-shell S1_y = sum_p y_p,
S1_e = sum_p N_e,p, S2_y = sum_p y_p^2, S2_e = sum_p N_e,p^2, S_ye = sum_p y_p N_e,p; v_hk = S2 / S1^2 the delta-method
noise variance of ln f (schema 5); dim = 2 x len(S).
1. Cross term (`cross_noise_var`, `_noise_matrix`). For a marked Poisson particle set Cov(S1_y, S1_e) = E[sum_p y_p N_e,p]
   (Campbell's theorem), so per halo Cov(ln f^P_hk, ln f^E_hk) ~ v^PE_hk = S_ye / (S1_y S1_e) (delta method). S_ye is not
   stored. Approximation: y_p = N_e,p t_p with t_p proportional to the particle temperature, t_p replaced by its N_e-weighted
   shell mean S1_y / S1_e, so S_ye ~ (S1_y / S1_e) S2_e and v^PE_hk ~ S2_e / S1_e^2 = v^E_hk. Validated against exact
   particle sums by S5c (33 haloes of 10^11.7-10^15.1 Msun, storage shells, `out/c5_bf.json:cross_term`): approximation /
   exact median 1.000 / 1.001 / 1.000, 10-90 % range 0.966-1.026 / 0.990-1.031 / 0.974-1.008 inside 0.1 / 0.1-1 / 1-4
   R200c. `lau_covariance` receives only fit-shell values, so it applies the approximation on the fit shells; on real data
   that is 0.996-1.024 times the storage-shell form `rebin_noise_var(cross_noise_var(f^P_j, f^E_j, var^E_j))` (56 shells of
   the three demo bins) and moves C_intrinsic_raw by at most 0.17 jackknife standard errors (C1 `out/c1_demo.json`,
   `bins.<label>.<mode>.cross_term`). Noise matrix N: N_ii = (sum_h w_h v_hi - sum_h w_h^2 v_hi / W) / (W - sum_h w_h^2 / W)
   as in S5; for the same-shell pair (P_k, E_k), N_{P_k,E_k} = N_{E_k,P_k} = N_c,k, the same formula applied to v^PE_hk;
   all other elements 0 (distinct shells hold distinct particles; haloes are independent). `C_intrinsic_raw` = C - N, the
   unbiased moment estimate (it can still be indefinite). An optional input `noise_var['PE']` (per-halo Cov(f^P, f^E), e.g.
   the storage-shell form above, or exact sums if they are ever stored) replaces the approximation. Option
   `noise_cross_term` (default true; false is the S5 model, for comparison only).
2. Positivity guard (`psd_repair`). Eigendecomposition of C_intrinsic_raw = U diag(lambda) U^T; floor = `psd_floor_relative`
   (1e-6) x mean_i |C_int,ii|. If some lambda_i < floor: B = U diag(max(lambda_i, floor)) U^T (eigenvalue clipping; at
   floor -> 0 the Frobenius-nearest positive semi-definite matrix, Higham 1988, Linear Algebra Appl. 103, 103), then
   R = S B S with S = diag(sqrt(t_i / B_ii)), t_i = max(C_int,ii, floor), so the intrinsic diagonal is kept. R is positive
   definite, `corr_intrinsic` is computed from it and |corr| <= 1 is checked (RuntimeError otherwise). Never silent:
   `psd_repaired`, `psd_n_clipped`, `psd_clipped_fraction` = sum over clipped i of (floor - lambda_i) / sum_i |lambda_i|,
   `psd_relative_change` = ||R - C_int,raw||_F / ||C_int,raw||_F, `eigenvalues_raw`, `eigenvalues` (after),
   `n_negative_eigenvalues_raw`, `psd_floor`.
3. Halo count. `covariance_determined` = N_eff >= `min_haloes_per_dimension` (3) x dim, N_eff = Kish effective number of
   the used haloes (= `n_used` for unit weights). Otherwise "covariance not determined": `C_intrinsic` and `corr_intrinsic`
   are NaN off the diagonal (diagonal sigma_intrinsic^2 and 1); only `sigma_intrinsic` is kept.
4. Unchanged: C, corr, sigma (+ `_jk_se`), `noise_diag`, `noise_share`, `sigma_intrinsic` (the diagonal is not touched by
   the cross term) and `n_negative_intrinsic_variance`.

**Which product for Lau+25 eq. 29 draws** (ln f = trend(M) + delta, delta ~ N(0, Sigma)):
- intrinsic halo-to-halo scatter (what painting needs): Sigma = `C_intrinsic` where `covariance_determined` is true; check
  `psd_repaired` and `psd_clipped_fraction` (a large value means the off-diagonal structure is poorly measured);
- where `covariance_determined` is false only `sigma_intrinsic` is measured; the shell-to-shell correlation must come from
  elsewhere (a decision, e.g. a determined neighbouring bin's `corr_intrinsic`); `C_intrinsic` is NaN off the diagonal on
  purpose; never draw from `C_intrinsic_raw` (diagnostic only);
- FLAMINGO's own scatter including its particle noise: Sigma = C (a sample covariance, positive semi-definite).

**Where.** `stack_statistics.hdf5` `bins/<label>/covariance/<mode>/`: new `C_intrinsic_raw` (+ `_jk_se`),
`corr_intrinsic_raw`, `noise_cross` (N_c), `noise_cross_share` (N_c / C[P_k, E_k]), `covariance_determined`,
`min_haloes_required`, `eigenvalues_raw`, `eigenvalues`, `n_negative_eigenvalues_raw`, `psd_repaired`, `psd_n_clipped`,
`psd_clipped_fraction`, `psd_relative_change`, `psd_floor`; changed meaning: `C_intrinsic`, `corr_intrinsic` (+ `_jk_se`,
jackknife replicates repaired the same way). The attribute `noise_correction` of `bins/<label>/covariance`, and the
`noise_correction` field of the per-bin summary in `radius_comparison.json`, names the noise model and states per mode
"positive definite as estimated", "PSD-REPAIRED (k of m eigenvalues clipped, clipped fraction x)" or "NOT DETERMINED"; the
other flags are only in the HDF5 file (`prepare_inputs.py`, which writes the summary, is unchanged).

**Demo** (C1 `out/c1_demo.json`; the S5 gate checkpoint of 0077 chunk file 17, 3,380 complete haloes >= 10^12.7, the S5
covariance shells, unit weights, KLLR mass trend; the bin-mean numbers are in RESULTS.json):

| Fit bin | Haloes / dims | S5 product: negative eigenvalues, max off-diagonal abs(corr) | After the cross term (before repair) | Stored product |
|---|---|---|---|---|
| 10^12.7-13.7 | 2,661 / 20 | 9; 1.505 | 3 (smallest -0.015); 0.988 | repaired: 3 eigenvalues clipped, clipped fraction 0.9 %, relative change 1.7 %; same-shell pressure-density corr 0.31-0.89 |
| 10^13.7-14.1 | 172 / 42 | 24; 2.099 | 15 (smallest -0.095); 1.839 | repaired: 15 clipped, 2.5 %, 6.3 %; same-shell corr 0.50-0.96 |
| 10^14.1-15.1 | 61 / 50 | 32; 1.513 | 24 (smallest -0.176); 1.407 | not determined (61 < 150): `sigma_intrinsic` only |

The cross term is 10-77 %, 1.5-61 % and 0.5-81 % of the measured same-shell pressure-density covariance in the three bins.
In 10^13.7-14.1, 89 of 861 element pairs (inner, noise-dominated shells: the n_e noise share reaches 92 %) still exceed
|corr| = 1 before the repair, and the repair moves the innermost same-shell correlation from 0.82 to 0.50: the
off-diagonal structure of that bin's inner shells is poorly determined even with 4.1 haloes per dimension. With
`noise_cross_term` false the new code reproduces the S5 `C_intrinsic` within 1e-14 and S5c's counts of negative eigenvalues
and |corr| > 1 exactly; `sigma_intrinsic` and the uncorrected C are bitwise unchanged. Figures (rendered on maas):
`tests/C1_lau_covariance_fix/figures/c1_v3_blocks.png` (pressure-pressure, density-density and pressure-density blocks of
the intrinsic correlation, and their differences) and `c1_v3_before_after.png` (eigenvalues and same-shell correlation before
and after).

**Stage-0 products.** A `stack_statistics.hdf5` written by the S5 runner copy (the campaign's prepare stage) carries the S5
`C_intrinsic` (invalid off the diagonal; attribute `code_sha256_postrules` = c72ca0ad...). Regenerate it with this runner:
`pipeline.py --stage prepare` reuses the existing `fitting_inputs.hdf5` after its hash checks (prepare_inputs.py and the
identity inputs are unchanged), recreates `weights/` and `views/` and rewrites `stack_statistics.hdf5` and
`radius_comparison.json`. That route reruns every stack (4.4-22.8 CPU h per output, BB V0 anomaly A1) and opens
`fitting_inputs.hdf5` in r+ mode, so its sha256 changes (anomaly A2). Use the covariance-only entry point below instead.

### Covariance-only regeneration (BB RG2_cov_regen, 2026-11-30)

`regen_lau_covariance.py` recomputes only `bins/<label>/covariance` of `stack_statistics.hdf5` with this runner's
`postrules.lau_covariance`. The per-halo inputs come from `fitting_inputs.hdf5`, opened read-only. The covariance code is
the covariance block of `prepare_inputs.stack_products`, statement for statement. Every other object of the old file
(stacks, errors, `halo_index`, edges, attributes) is copied with HDF5 H5Ocopy, so its stored bytes are unchanged. At the
root, `covariance_options` becomes the C1 options (the S5 options plus `noise_cross_term`, `min_haloes_per_dimension`
and `psd_floor_relative` at their defaults). `covariance_code_sha256_postrules` and `covariance_regeneration` are added.
`code_sha256_postrules` keeps the S5 value: those postrules wrote the stacks, and C1 did not change the stacking code.

    python regen_lau_covariance.py regen --root <output_root> --snapshot <SS> --config <config.json> [--swap] [--out <copy.json>]
    python regen_lau_covariance.py swap --root <output_root> --snapshot <SS>
    python regen_lau_covariance.py delete-backup --root <output_root> --snapshot <SS> --verification <verify.json>

Run it on maas at nice 19 (`guard()`). Before it writes anything, `regen` checks:

- the module hashes match the C1 receipt;
- the old file's sha256 matches `radius_comparison.json`;
- the old file was written by the S5 postrules;
- the configuration's stacking and covariance options, inner-edge rule and cuts match those recorded in the old file and in `radius_comparison.json`;
- bin membership matches the stored `halo_index`.

`regen` then writes `stack_statistics.c1_new.hdf5` and compares it with the old file. Every non-covariance object must
be bitwise equal. The covariance datasets whose meaning C1 kept (`C`, `corr`, `sigma`, their jackknife errors,
`noise_diag`, `noise_share`, `sigma_intrinsic`, trends) must also be bitwise equal, and the C1 flags must be consistent.
`regen` also re-hashes `fitting_inputs.hdf5`, which must still equal `radius_comparison.json:fitting_inputs_sha256`.

With `--swap` (or a later `swap`), the old file becomes `stack_statistics.s5_invalid.hdf5` and the new file becomes
`stack_statistics.hdf5`. The receipt `stack_statistics.c1_regen_receipt.json` in the output folder records:

- the old and new sha256;
- the recorded and re-hashed `fitting_inputs` sha256;
- the code and configuration hashes;
- every check;
- `radius_comparison_summary_c1`, the per-bin summary a full C1 prepare would write;
- a history of the steps.

`radius_comparison.json` is not rewritten. Its `stacking.stack_statistics.sha256` still names the S5 file, and the
receipt maps it to the new one. `delete-backup` removes the `.s5_invalid` file only after an independent verification
passes. It re-checks both hashes and records the deletion in the receipt.

Results on the stage-0 and stage-1 outputs: Eleven outputs were regenerated on 2026-11-30: the nine stage-0 outputs and stage-1 0027 and 0017 (BB RG2 `RESULTS.json`). Stage-1 0075 waits for its tail; the exact commands are in RG2 RESULTS `pending_0075`.

Proof on 0077:

- 1,838 non-covariance datasets and 396 covariance datasets with an unchanged meaning are bitwise equal in the old and new files.
- Running the C1 `prepare_inputs.stack_products` itself on three fit bins (10^13.9-14.1, 10^14.5-14.7 and 10^14.9-15.5) wrote covariance groups bitwise equal to the regenerated ones (71 datasets per bin), with an equal per-bin summary.
- An independent recomputation of the bin-mean C, the noise terms and `C_intrinsic_raw` from `fitting_inputs.hdf5` agrees to <= 2e-13 (C) and <= 3e-14 (in the runner's cumulative-sum order).

All 11 outputs passed the independent check (RG2 `verify/verify_regen.py`), and `fitting_inputs.hdf5` is unchanged (its sha256 still equals the recorded one). Of the 94 bins x 2 mass-trend modes:

- 180 are determined, and every one of them needed the positivity repair: 2-20 eigenvalues clipped, a clipped fraction of 0.4-5.8 % and a relative change of 0.8-15 %.
- The 8 not determined are the four 0017 (z = 3) bins: 16-102 complete haloes against the 138-150 required.

The S5 products had 8-36 negative eigenvalues and 9-134 pairs with |corr| > 1. The `.s5_invalid` backups were deleted after verification, with receipts. The whole regeneration took 0.83 CPU h on maas (regeneration, verification and reference). A rerun of prepare would take 157.6 CPU h.

Caveat: in the innermost covariance shell of the low-mass bins at z >= 1.5, the estimated electron-density noise exceeds the measured variance (noise share up to 3-11, so `sigma_intrinsic` is 0 there). The repaired same-shell pressure-density correlation in that shell can then be strongly negative (down to -0.91). Check `noise_share` and `n_negative_intrinsic_variance` before drawing from those shells.

**Verification.** Runner tests on maas from a hash-checked copy (the 28 .py/.json files equal to this receipt's lines; the whole run pinned to one CPU): 91 ran, 0 skipped, all OK (test_contract 61 incl. the new class `CovarianceC1` (6 tests), `SchemaFive`, `StackingR1`, `InnerSplit` and `MaasReproduction`; test_gas_grid 17; test_campaign 4; test_fast_tools 9; C1 `out/c1_tests_maas.json`); laptop: 91 ran, OK, the 3 maas-only tests skipped by design (C1 `logs/local_test_*.log`). Mutants (one deliberate defect each; classes `SchemaFive` + `CovarianceC1`): cross-term sign, cross term dropped, no rescaling to the diagonal, halo-count rule ignored, wrong cross formula, S5 noise denominator: 6 of 6 caught. Negative control: the 8 new or changed tests fail on the pre-C1 runner (C1 `logs/local_negative_control.log`). Demo checks with the final code (`out/c1_demo_final.json`; numbers identical to the first demo run): S5 failure reproduced, S5 model reproduced with the cross term off, stored matrices valid, in all 6 bin x mode cases. Receipt: `receipts/runner_c1_laucov_20261126T094139Z.sha256` (the newest).

## Gas grid (BB J2_v2_gas_grid, 2026-11-19; one selection since BB V1, 2026-11-24)

Purpose: the halo x gas cross spectrum of the not recently AGN-heated gas (the 2-halo amplitude, BC step 3 `A_2h^FT`, and the projected-profile
estimator D2) can later be computed by post-processing for every snapshot, without another particle pass.
Code: `gas_grid.py` (a separate module: `pipeline.py` and the halo extraction identity are unchanged, so shell sums,
X-ray sums, histograms and catalogue are bitwise the same). Config: block `gas_grid`, explained in `_parameter_help.gas_grid`.

Definitions. p is a gas particle; r_p its comoving position [cMpc] taken modulo the box side L [cMpc];
Y_p = ComptonYParameters [physical Mpc^2]; N_e,p = n_e,p m_p / rho_p (ElectronNumberDensities x Masses / Densities);
sigma_T = 6.6524587321e-25 cm^2. Deposited weight w_p = Y_p (field `y_Mpc2`) or sigma_T N_e,p (field `sigmaT_Ne_Mpc2`),
both physical Mpc^2. N = mesh points per side, F = fold factor, H_F = L / (F N) = mesh spacing, s = 0, 1 = interlacing index.
Cloud in cell: u = (r_p mod L) F N / L - s/2 per axis, i0 = floor(u) mod N, i1 = (i0 + 1) mod N, t = u - floor(u); the 8 nodes
{i0, i1}^3 receive w_p times the product of the per-axis weights (1 - t at i0, t at i1). A node holds a sum of w_p (no division
by the cell volume). The folded mesh F is the CIC mesh of r mod L/F. Fourier convention (as BC step 1 / lane B): D_s = DFT of
mesh s; delta(k) = [D_0 + exp(-i (k_x + k_y + k_z) H_F / 2) D_1] / 2 / prod_i sinc^2(k_i H_F / 2), k = 2 pi F m / L, m integer;
P_ab = <Re delta_a delta_b^*> / L^3 (full box volume for every fold).

| | L1 (L = 1000 cMpc) | L2p8 (L = 2800 cMpc) |
|---|---|---|
| N, folds | 128; 1, 4, 16, 64, 256 (= BC step 1) | 128; 1, 4, 16, 64, 256, 1024 |
| k_fund = 2 pi / L | 0.0063 cMpc^-1 | 0.0022 cMpc^-1 |
| Nyquist pi F N / L per fold | 0.40, 1.61, 6.43, 25.7, 102.9 cMpc^-1 | 0.14, 0.57, 2.30, 9.19, 36.8, 147 cMpc^-1 |
| merged mesh, raw float64 (one selection, schema 4) | 335.5 MB (671 MB with two selections in J2) | 402.7 MB (805 MB in J2) |

L2p8 keeps N = 128 (same mesh code and memory) and adds fold 1024 so that its small-scale reach (147 cMpc^-1) covers
the L1 one (103) at the same particle mass; its fold 1 reaches 2.8 times larger scales.

Reading notes for the post-processor (BB J2c_review, 2026-11-19; documentation only, no code or value changed):
- sinc(x) = sin(x)/x (unnormalised; `numpy.sinc(x)` is sin(pi x)/(pi x), so use `numpy.sinc(x/pi)`).
- m is the signed integer index of `numpy.fft.fftfreq` (rfft axis: 0..N/2); the phase exp(-i (k_x+k_y+k_z) H_F/2) uses
  the signed k. With the opposite sign the transform is wrong by 14-19 % (J2c synthetic test).
- L is the snapshot header box side (`grid_convention.box_cmpc`, 1000.0000004828763 cMpc for L1 0077), used for the
  deposit and for k; positions and k are comoving, the node values are physical Mpc^2. A density per comoving volume
  is node / H_F^3.
- A folded mesh only holds k = 2 pi F m / L. Neighbouring folds agree on shared k to |P_F / P_4F - 1| <= 5e-5 at
  k <= k_Ny(F)/4 and <= 3e-4 up to k_Ny(F)/2 (0077 files 17+18; J2c_review out/j2c_checks.json:e_spectra.fold_agreement).
- (J2c note, superseded by BB V3_w2_wording) The J2/V1 grid did not store sum_p w_p^2. It does now: see "Sums of squared
  weights and the auto-spectrum shot noise" below. The halo x gas cross spectrum has no shot-noise term.

Sums of squared weights and the auto-spectrum shot noise (BB V3_w2_wording, 2026-11-25). User 2026-11-25
(`DECISIONS_20261116.md`, "Added 2026-11-25"): "Ok, add it" (per-file sums of w^2 per field in the gas grid for the
auto-spectrum shot noise; grid identity changes; J2-style re-gate).
- Stored. For field a (a = 0 `y_Mpc2`, w_a,p = Y_p; a = 1 `sigmaT_Ne_Mpc2`, w_a,p = sigma_T N_e,p; both physical Mpc^2) and
  the deposited (not recently AGN-heated) particles p of one chunk file: `particle_sums_w2[0, a]` = sum_p w_a,p^2 [physical
  Mpc^4], computed like `particle_sums` (numpy sum of w^2 per buffered block of `block_particles`, then math.fsum over the
  blocks) and also written to the file receipt, which is kept when the file mesh is deleted. `gas_grid.hdf5` keeps the
  per-file values `particle_sums_w2` (n, 1, 2) and `particle_sums_w2_total` (1, 2): the per-file values added to a zero
  float64 array in file order 0, 1, ..., n-1, as the meshes. S2_a = `particle_sums_w2_total[0, a]`.
  `gas_grid_verification.json` records the total and its relative difference from math.fsum of the per-file values
  (`particle_sums_w2_file_order_vs_fsum_max_rel`, must be < `conservation_rtol`).
- Shot-noise term. Symbols as above: L box side [cMpc]; N mesh points per side; F fold factor; H_F = L / (F N);
  W(k) = prod_i sinc^2(k_i H_F / 2), sinc(x) = sin(x)/x; delta_a(k) the deconvolved interlaced transform of field a at
  k = 2 pi F m / L (m a signed integer vector); P_aa(k) = |delta_a(k)|^2 / L^3. For a Poisson (unclustered) particle set
  with these weights, at every k != 0

      <P_aa(k)> = N_a(k) = A_F(k) S2_a / L^3,
      A_F(k) = sum over integer vectors n = (n_x, n_y, n_z) with n_x + n_y + n_z even of W(k + 2 pi n / H_F)^2 / W(k)^2.

  N_a has the units of P_aa (physical Mpc^4 per comoving Mpc^3). A_F is the CIC aliasing of white noise: interlacing
  removes the images with odd n_x + n_y + n_z, A_F = 1 at k -> 0 and A_F - 1 <= 0.0023 for every |k_i| <= k_Ny/2
  (k_Ny = pi / H_F; V3 `out/gate_checks.json`: E_shot_noise.rows[*].alias_max_minus_1; up to A_F - 1 = 3.17 at the corner
  of the full k cube, alias_max_minus_1_all_k). The shot-noise-subtracted gas auto spectrum is P_aa(k) - N_a(k). Folding keeps every
  particle, so S2_a is the same for every fold (A_F uses that fold's H_F). Derivation: with the module convention,
  delta_a(k) = sum over even n of [W(k + 2 pi n/H_F) / W(k)] sum_p w_a,p exp(-i (k + 2 pi n/H_F).r_p); for positions
  independent and uniform in the box, the expectation of |delta_a|^2 keeps only the terms with p = p' and n = n'.
- Not stored: sum_p Y_p sigma_T N_e,p, the shot noise of the y x sigma_T N_e cross spectrum of the same gas (BC step 1 kept it
  as `sumye`); adding it is a separate user decision. The halo x gas cross spectrum has no shot-noise term.
- Size on real gas (0077 file 17, V3 gate (B)): S2 = 9.8446e-13 Mpc^4 (y) and 5.2763e-07 Mpc^4 (sigma_T N_e) over
  82,409,242 deposited particles; S2 / (S1^2 / n_dep) = (rms w / mean w)^2 = 9.52 (y) and 1.02 (sigma_T N_e)
  (`B_bruteforce_w2.files.17.rms_weight_over_mean` 3.086, 1.010). So the equal-weight guess S1^2 / n_dep would
  underestimate the y shot noise about tenfold; S1_a = sum_p w_a,p (`particle_sums`), n_dep = deposited particles.
- Gate and tests (BB `tests/V3_w2_wording/`, RESULTS.json; maas, 0077 chunk files 17 and 18, fresh roots; old = the runner
  at `receipts/runner_t1_inner16_20261124T191138Z.sha256`, new = this runner; `out/gate_checks.json`, passed):
  (A) file 17 old vs new: all 41,943,040 mesh elements, `particle_sums`, `particle_counts`, the excluded count and
  `mesh_sums` bitwise equal (also equal to the V1 gate's file-17 mesh); `pipeline.py` unchanged (sha256 b9a9e2e4...), so the
  halo extraction identity is unchanged; the grid identity is new; `grid_convention` gains only `shot_noise`; the compressed
  file grows by 272 bytes (215,097,791 -> 215,098,063). (B) stored `particle_sums_w2` vs an independent h5py reader (raw
  datasets x their physical CGS factor, own heating mask, math.fsum): relative difference <= 2.1e-16 for both fields in
  files 17 and 18 (tolerance 1e-12); the receipt JSON equals the HDF5 value. (C) 2-file merge (17, 18): per-file values
  bitwise, `particle_sums_w2_total` bitwise the file-order sum and equal to math.fsum (relative difference 0), merged mesh
  bitwise the file-order sum, conservation 1.1e-15, verification passed; retain_file_meshes false deleted only the merge
  root's file meshes. (D) cost of file 17: process CPU 420.6 -> 421.6 s (noise), peak RSS 0.953 -> 0.951 GiB.
  (E) synthetic Poisson particles (40,000 positions uniform in a box L = 10, log-normal(0, 1) weights, N = 32, folds 1 and 4,
  three seeds; 4,912 modes with 0 < max|m_i| <= N/4 each): mean of P_aa / N_a = 0.978-1.034, within 1.7 standard errors
  (about 0.020) of 1; the equal-weight normalisation (sum w)^2 / n / L^3 is off by 2.63-2.76 (about e, as expected for
  these weights). Figure `figures/v3_shot_noise.png` (8 seeds, 12 bins of |k| / k_Ny up to sqrt(3)): measured / predicted
  consistent with 1, chi-square 16.6 (fold 1) and 10.2 (fold 4) for 12 bins (`out/v3_fig_data.json`).
  Runner tests: maas 58 ran, 0 skipped, all OK (test_contract 37 incl. InnerSplit and MaasReproduction, test_campaign 4,
  test_gas_grid 17; `out/v3_tests_maas.json`); laptop 58 ran, all OK, the 3 maas-only MaasReproduction tests skipped by
  design (`out/v3_tests_local.json`). Negative control: the new `test_gas_grid.py` on the old runner fails exactly the 3
  tests that check the sums of w^2. The pre-V3 outputs of a synthetic 2-file run (meshes, particle sums, counts, mesh sums)
  hash to the same digest 3d245aa5... with the old and the new runner, on the laptop and on maas (numpy 1.26.4 and 2.2.6);
  it is pinned as `test_gas_grid.PRE_V3_GRID_DIGEST`. Receipt: `receipts/runner_v3_w2_20261125T101426Z.sha256`.

Selection (schema 4, BB V1 2026-11-24). Only `not_recent_AGN` = gas that SOAP's `Parameters/RecentlyHeatedGasFilter` does
not flag is deposited: the same gas as the shell sums (and BC step-1 'kept' totals), so the grid matches the shell sums' gas.
Recently AGN-heated gas is excluded, as in the literature and in every halo profile (user 2026-11-24; AGENTS.md "Do not retain
the second AGN phase"). Its particles are still read (the flag needs their temperature and last AGN scale factor) and counted
(`excluded_recent_AGN_count`; deposited + excluded = header particle number), never deposited or summed. The grid is therefore
NOT all gas, and an all-gas spectrum cannot be made from it. The J2 grid (schema 3) had a second `recent_AGN` mesh and the
statement "all gas = the sum of the two meshes"; both are gone. The mesh keeps a selection axis of length 1, so `mesh[0]` is
read as before. No gas-mass or matter grid. A bias check needs the matter
field, which is DM + gas + stars (+ neutrinos): a matter grid would read every particle type (several times the gas I/O). The
large-scale halo bias can be checked without particles from the halo catalogue and FLAMINGO's own matter power spectra
(P_mm files exist for every snapshot): b_h^2 = P_hh / P_mm with P_hh from catalogue positions. A gas-mass grid would add only
the gas-mass field, which is neither the matter field nor the y / electron field the 2-halo term needs.

Products in each output root: `grid_files/gas_grid_NNN.{hdf5,json}` per chunk file (deposit in fixed cell order, blocks of
`block_particles`), then `gas_grid.hdf5` = the file meshes added to a zero float64 mesh in file order 0, 1, ..., n-1
(deterministic), with per-file particle sums, sums of squared weights (and, since BB V3, their file-order total
`particle_sums_w2_total`) and counts, attributes `identity`, `grid_convention` (axes, N, folds, spacing,
k ranges, units, deposit and Fourier convention), `heating` and `sources` (per-file sha256), and `gas_grid_verification.json`
(particle count = header, |mesh total - particle sum| / particle sum < `conservation_rtol` = 1e-12 for every mesh). With
`retain_file_meshes` false (default) the grid is stored once per snapshot: the per-file meshes are deleted after a verified
merge (each receipt is marked first and keeps sha256, particle sums and, since BB V3, sums of squared weights). The grid identity (sha256 of the grid config,
gas_grid/pipeline/xray_io/legacy code hashes and provenance) is separate from the halo identity, so later halo-only config
changes do not invalidate it. `run_campaign.py` runs the stages `grid` and `grid_merge` after the halo `merge` and skips them
when `gas_grid_verification.json` matches the current grid identity and merged sha256.

Gate (maas, 0077, fresh root; BB tests/J2_v2_gas_grid/RESULTS.json): halo parts >= 10^12.5 of file 17 bitwise equal to
production; mesh totals = brute-force particle sums within 1.2e-15 (files 17, 18); file-17 per-file scalars equal BC
step-1 `files/file_017.json`, and its fold-1 nodes that only file-17 gas reaches equal the step-1 full-snapshot mesh exactly;
a 2-file merge is bitwise the file-order sum; reruns are bitwise reproducible.

Cost (0077 files 17 and 18, numba kernel): 5.1-5.4 CPU microseconds per gas particle (about 62 % reading, 33 % deposit,
5 % writing), 1.0 GiB RSS per worker, no node-local scratch (a `.tmp` of the file size on the output disk), about 217 MB per
compressed file mesh (J2, two selections; schema 4 with one selection: 215.1 MB for file 17, -0.8 %, 0.95 GiB RSS, 431 CPU s; BB V1
out/gate_checks.json:E_grid_resources). Per L1 output (5,271,821,058 gas particles): 7.5-7.9 CPU h (+51-54 % of the 14.6 CPU h halo extraction),
merge about 0.3 CPU h (2-file merge 32.9 CPU s, scaled) and about 0.9 GiB RSS (mesh + one slab), about 14 GB of file meshes until the merge, then about 0.28-0.39 GB kept
(`gas_grid.hdf5`). Per L2p8 output (115,725,787,852 gas particles, 960 files; estimates): about 184 CPU h, merge about 5 CPU h,
about 0.2 TB of file meshes until the merge (run_campaign's admission asks for (n_files + 1) x raw size + 5 GiB = 961 x 0.375 GiB + 5 GiB
= about 365 GiB free with the one selection of schema 4; it was 726 GiB with the two J2 selections, BB V1),
then about 0.33-0.47 GB kept.

## Post-processing options (BB R1_postprocessing_weights_median_scatter, 2026-11-25)

Post-processing only; no particle reread; the extraction identity, the grid identity and every stored sum are unchanged.
With the defaults every archived value is reproduced exactly (pin below); the files are not bitwise identical, because new
keys, the `weights/` group of `fitting_inputs.hdf5` and `stack_statistics.hdf5` are added. Code: `postrules.py` section 4-6 (`mass_flat_weights`,
`bin_weights`, `weighted_quantiles`, `stack_with_errors`, `kllr_trend`, `lau_covariance`), `prepare_inputs.py`
(`weight_columns`, `stack_products`, the weights in `measurements`, `save_views` and `rule_products`), `postprocess.py`
(`fit_bin`, `heldout_noise`, the weights check in `analyse`). Config: `stacking`, `scatter_covariance` (help in
`_parameter_help`). Details and numbers: `../overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/R1_postprocessing_weights_median_scatter/`
(`RESULTS.json`, `NOTES.txt`).

| Option | Values (default first) | What it changes |
|---|---|---|
| `stacking.weights` | `unit`, `mass_flat_hist` | Weights of every stack: B32 measurements and views (prepare), fit target, folds, node mass. Bins are fixed first by the unit-weight merging rule; masks, empty fractions and particle counts stay unweighted. `analyse` refuses a value different from the one `prepare` used. |
| `stacking.statistic` | `mean`, `median`, `median_nonzero` | The fitted stack and the held-out truth only (B32 keeps mean stacks, its definition). |
| `stacking.products` | enabled, `n_boot` 100, seed 20261125, grids fit and storage | `stack_statistics.hdf5`: every statistic for both weightings, with errors. |
| `stacking.mass_flat.small_subset` (BB S5) | `parent`, `unit` | A subset (fold, jackknife replicate) with fewer than `unit_below` haloes of a flattened bin: `parent` = the bin's own weights restricted to the subset (renormalised to sum w = N_subset), `unit` = the R1 fallback to unit weights. |
| `scatter_covariance` | enabled, fields P and E, shells `b24_global_fixed`, mass trend `kllr` and `bin_mean`, kernel 0.2 dex, nodes 0.01 dex, weights `unit`, `complete_case`, `max_excluded_fraction` null, `noise_correction` true (BB S5), `noise_cross_term` true, `min_haloes_per_dimension` 3, `psd_floor_relative` 1e-6 (BB C1) | The Lau+25 covariance per fit bin, in `stack_statistics.hdf5`; since schema 5 also the particle-noise-corrected `C_intrinsic` (BB C1: cross-noise term, positive-definite repair with flags, diagonal only below 3 haloes per dimension). |

Definitions (one stacking bin [lo, hi) in x = log10(M200c/Msun), membership lo - 1e-10 <= x < hi - 1e-10; halo h = 1..N;
v_hk = per-halo normalised value in shell k: P/a2ii = P_e/P200 or E/a2ii = n_e mu_XGP/(rho_crit f_b); c_h = multiplicity
of halo h in one estimate (1; 0 for a jackknife-deleted halo; the bootstrap count in a draw); u_h = c_h w_h):
- **Mass-flattening weights** (user 2026-11-24: "larger weight for the high mass haloes to even out" an uneven mass
  distribution; BB S2 histogram estimator, checked by S2c): w_h proportional to 1/n(x_h), n = haloes per dex in the bin.
  Sub-bins of 0.025 dex from lo up to h_T = min(hi, max x_h) (a top sliver < 0.0125 dex joins its neighbour) are merged
  from the top into groups g of >= 10 haloes (a remainder at the bottom joins the group above); with n_g = sum_{h in g} c_h
  and D_g = the group width [dex], w_h = (D_g / n_g) N / (h_T - lo), N = sum_h c_h, renormalised to sum_h c_h w_h = N, so
  sum_{h in g} c_h w_h = N D_g / (h_T - lo): the weighted haloes are uniform in x at group resolution. Bins with N < 20
  haloes keep unit weights. No cap. N_eff = (sum_h u_h)^2 / sum_h u_h^2 (Kish).
- **One weight column per binning**: `fitting_inputs.hdf5` `weights/reference_0p2/` (the frozen 0.2-dex bins of the B32
  remeasurement and views) and `weights/adaptive_merged/` (the fit bins): `mass_flat_hist[h]` (NaN outside every bin) and
  `bin_index[h]` (-1 outside); per-bin N, N_eff, N_eff/N (flag < 0.5), h_T, groups, unit and weighted node, weight range in
  `radius_comparison.json` `stacking.weight_columns`. Written whatever `stacking.weights` is.
- **Folds and errors use the weights of their own subset**: the weights are recomputed on every stacked subset (each
  training fold, each held-out fold, each jackknife replicate, each bootstrap draw); a subset with fewer than 20 haloes
  of a bin that has >= 20 keeps the bin's own weights restricted to it (`mass_flat.small_subset` `parent`, BB S5; R1 fell
  back to unit weights there, so a held-out truth and the fitted stack were weighted differently). N_eff enters (i) the gate,
  min(N, N_eff) >= `minimum_validation_haloes` (N_eff = N for unit weights, so the archived gate is unchanged), and (ii) the
  held-out noise `heldout_noise_RMS_percent` of every fold, 100 sqrt(sum_k l_k se_k^2 / sum_k l_k) over the validation
  shells, l_k = ln(x_{k+1}/x_k), se_k = s_k / sqrt(N_eff,test) for the mean (s_k = weighted sd / mean of the held-out
  haloes) and sqrt(pi/2) (q84_k - q16_k) / (2 median_k) / sqrt(N_eff,test) for a median (Gaussian asymptotic efficiency, an
  approximation that diverges where the held-out median is close to 0). The record holds `n_eff`, `n_eff_over_n`,
  `stack35` (the fitted stack), `node_log_mass` = sum w x / sum w, and per fold `n_eff_train`, `n_eff_test`.
- **Weighted median and quantiles**: per shell, sorted values v_(1) <= ... <= v_(n) with weights u_(i), U = sum u,
  C_i = sum_{j <= i} u_(j); median = (v_(a) + v_(b)) / 2 with a = min{i: C_i >= U/2}, b = min{i: C_i > U/2} (unit weights:
  the ordinary median); quantile q = v_(i), i = min{i: C_i >= q U}. A median is not additive, so a fit-shell median is the
  median of the per-halo fit-shell values (volume-exact per-halo coarsening), never a coarsened storage-shell median.
- **Empty shells**: a halo without halo-assigned gas in a shell has the value 0 (also when its particles there carry
  y = N_e = 0, BB P2). `mean` and `median` include it (every halo of the bin counts, the archived convention);
  `median_nonzero` uses only haloes with v > 0; the zero fraction (weighted share of v <= 0) is stored per shell. A median
  equal to 0 drops that shell from a fit (the fit requires a positive stack).
- **Errors**: 64-block jackknife (delete one spatial block, recompute weights and estimate; se^2 = (G-1)/G sum_g
  (theta_g - mean theta)^2 over the G blocks holding haloes) and halo bootstrap (`n_boot` draws, weights recomputed per
  draw; standard deviation and 16/84 % percentiles of the draws) for the mean, median and median_nonzero.
- **Scatter/covariance** (Lau et al. 2025, ApJ 980, 122, Sec. II.4 eq. 26-29, BB Q1): per fit bin of an output (one (M, z)
  bin), C(r_i, r_j) = <(ln f_i - <ln f_i>)(ln f_j - <ln f_j>)> for the joint vector y_h = [ln P/P200 on S, ln n_e/n_sc on
  S], i.e. the P-P, n_e-n_e and cross P-n_e blocks (Lau uses rho_gas; n_e is the painted kSZ/DM quantity; in fully ionised
  gas the two differ by a constant factor). `kllr`: <ln f> is the kernel-localised linear regression (Farahi, Anbajagane &
  Evrard 2022) of ln f on log10 M200c at the halo's mass: at a node t, kernel K_h = w_h exp(-(x_h - t)^2 / (2 (0.2 dex)^2)),
  b(t) = cov_K(x, y) / var_K(x), a(t) = <y>_K + b(t)(t - <x>_K); nodes every <= 0.01 dex, linear interpolation of a(t)
  between nodes (error ~ step^2/8 |a''|, below 2.1e-5 sigma_i sigma_j against an exact per-halo KLLR on the demo). Lau
  removes the mass trend for pressure; here both fields. `bin_mean`: the bin mean. C = sum_h w_h r_h r_h^T /
  (W - sum w^2 / W) (unit weights: the 1/(n-1) sample covariance). S = `b24_global_fixed`: the fit shells from the
  Braspenning+24 edge to the last fit shell inside the shared frozen z = 0 cut, common to both fields (or `[x_low, x_high]`).
  Complete case: a halo enters only if every value on S is > 0 (ln undefined otherwise); `n_excluded_nonpositive` and the
  zero fraction per shell are stored. The exclusion is not random (BB RUNc_check: 12-35 % of the haloes of the 0077 demo
  bins, selectively those with an empty inner shell, i.e. few particles and probably low core pressure), so the inner-shell
  scatter describes haloes with gas in every shell of S. `max_excluded_fraction` (off by default; a value in [0, 1))
  limits it by dropping the innermost shell of S until at most that fraction is excluded (at least 2 shells are kept). Jackknife over the 64 blocks for every element of C, the correlation and sigma (trend refitted per
  replicate). Diagnostic shot noise <1/c_hk> (equal-weight particles; a lower bound for pressure, whose particle weights
  differ). Since schema 5 the per-shell sums of w^2 are stored and the particle noise is subtracted (`C_intrinsic`,
  section "Schema 5"; since BB C1 with the cross-noise term, positivity guard and halo-count rule). Draws: ln f = trend(M) +
  delta, delta ~ N(0, Sigma) (Lau eq. 29) with Sigma = `C_intrinsic` for the intrinsic scatter, only where
  `covariance_determined` is true (section "Lau covariance noise fix (BB C1)"); Sigma = C reproduces FLAMINGO's scatter
  including its particle noise.

`stack_statistics.hdf5` (per output, next to `fitting_inputs.hdf5`; sha256 in `radius_comparison.json` `stacking.stack_statistics`):
`bins/<label>/<grid>/<field>/<weights>/` with grid `fit` (35) or `storage` (109), field P or E, weights `unit` or
`mass_flat_hist`: `mean, median, median_nonzero, q16, q84, zero_fraction, sd_rel` and `<statistic>_jk_se`,
`<statistic>_boot_se`, `<statistic>_boot_q16/_q84` (attrs n_eff, node, n_blocks, n_boot); `bins/<label>/halo_index`;
`bins/<label>/covariance/` with `shells`, `shell_edges`, `zero_fraction_<field>`, `poisson_var_equal_weight`,
`count_median`, and `kllr/`, `bin_mean/` holding `C, corr, sigma` (+ `_jk_se`) and `trend_at_node` (`kllr` also
`slope_at_node`). The demo product for 4 bins is 1.1 MB. Schema 5 and BB C1 add the noise-corrected datasets listed in
section "Lau covariance noise fix (BB C1)".

Pre-existing failure fixed on the way: a merged-bin record could hold NaN (an empty criterion band, e.g. no trusted shell
inside 0.5185 R200c, gives a 0/0 jackknife error) and `write_json` (allow_nan=False) then stopped `prepare` at its last
step. `prepare` now writes such values as null (`prepare_inputs.json_safe`; finite values unchanged). Test
`test_prepare_writes_null_for_an_empty_criterion_band`.

Verification (BB R1, numbers from its RESULTS.json):
- Runner tests: maas 67 ran, 0 skipped, all OK (test_contract 46 incl. the new class `StackingR1` (9 tests with known
  answers: exact group weights, flattening of a power law, weighted median = numpy median and expanded-sample median,
  jackknife = the F2 merged-bin jackknife, median fit recovers the law while the mean carries the log-normal factor, the
  flattened fit equals the weighted mean and the gate uses N_eff, Lau covariance recovers a known C and slope, the
  prepare/analyse wiring, the NaN fix), InnerSplit and MaasReproduction; test_campaign 4; test_gas_grid 17); laptop the same
  with the 3 maas-only MaasReproduction tests skipped by design. Negative control: the new `StackingR1` on the old runner
  fails all 9. `test_gas_grid.H3_FINAL` keeps the extraction-code hashes; the three changed post-processing modules are
  pinned in `R1_POSTPROCESSING`.
- Baseline pin (old runner = V3 receipt state vs this runner, default options, synthetic 420-halo root, prepare + analyse
  of all four schemes): 195,418 JSON values identical (only code hashes, the fitting_inputs sha256 and the added config
  keys differ), 48/48 `fitting_inputs.hdf5` datasets bitwise equal, new datasets only under `weights/`; laptop and maas.
  On real data (0077 file-17 demo) the old runner's measurements, fit bins and fits (52,102 values) equal the new
  unit/mean outputs.
- Demo (0077 chunk file 17, the T1 gate checkpoint; 3,805 haloes >= 10^12.7 complete within 6 R200c by exact particle counts
  against the production view; 4 adaptive fit bins because one chunk file has 1/64 of the haloes; jackknife over the 7-9
  blocks that file 17 touches): median / mean stack inside the trusted range 0.85-0.90 (pressure) and 0.91-0.96 (electrons)
  in 10^12.7-13.5, down to 0.58 in the innermost trusted pressure shell of 10^13.5-13.9; mass-flattened / unit mean 1.13-1.29
  (pressure) and 1.18-1.21 (electrons) in the wide merged 10^12.7-13.5 bin, 0.90-1.42 (pressure) in the 1-dex top bin
  (N_eff/N = 0.39);
  ln P scatter after the KLLR trend 0.10-3.13 (largest in the innermost trusted shells), ln n_e 0.07-0.73, same-shell P-n_e correlation 0.44-0.96, complete-case
  exclusions 12-35 %. Independent check (own numpy, S2's s2_lib weights, exact per-halo KLLR, explicit jackknife loops):
  weights equal S2 exactly, stacks within 5.9e-13, covariance within 1.5e-13 (bin mean) and 2.1e-5 sigma_i sigma_j (KLLR).
  Figures in the test folder: `figures/fig_{a_stacks,b_correlation,c_scatter,d_weights}_v4.png`.
- Cost on maas (3,805 haloes, 4 bins): prepare with products 55.0 CPU s (35.6 s without products), each analyse 11.5-13.7
  CPU s; the products scale with N x (2 x 144 columns) x (64 + n_boot) replicates per weighting.
- Receipt: `receipts/runner_r1_postproc_20261125T113707Z.sha256` (24 files; against the V3 receipt exactly CHANGELOG.md, README.md, config.json, postprocess.py,
  postrules.py, prepare_inputs.py, test_contract.py and test_gas_grid.py differ).

## Run plan on maas (not launched)

The stage-0 plan (nine L1_m9 outputs 77, 74, 73, 71, 67, 61, 57, 47, 37; z = 3 has no full particles on maas) with its
reasons, exact commands, gates, monitoring, restart rules and deletion policy is BB L0 `LAUNCH_PLAN.md`
(`../overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/L0_launch_readiness/LAUNCH_PLAN.md`).
Schema 5 clears its blockers B1 (drop sum L_X T), B2 (operational settings in the runner) and B3 (per-shell noise sums);
B4 (maas courtesy: up to nine busy processes of ours for 2-3 days) needs the orchestrator's or the user's go. Use the
newest receipt (`receipts/runner_s5_schema5_*.sha256`) and the output root `fullsnap_v2_schema5` in place of the
`fullsnap_v2_schema4` paths printed in LAUNCH_PLAN, and rerun the preflight (the extraction identity is new). For 0077 the
gate acceptance of LAUNCH_PLAN step 4 becomes: sums and hsml_hist bitwise equal to a schema-4 file-17 checkpoint
(BB T1_inner16 or S5 gate), xray_sums equal to its columns [0, 1, 3], noise_sums present (BB S5 gate).

Operational settings (user 2026-11-25: "Operational settings - leaving that to you for now"; BB L0, written into
`config.json` and `_parameter_help` by BB S5; none of these keys is part of an identity):
- Layout: nine lanes, one `guarded_run.py --rss-stop-gib 16` + `run_campaign.py --snapshots S --run` tree per output, run
  at the same time, `workers` = 1 per lane; launch order 61, 67, 57, 71, 73, 74, 77, 47, 37 (longest lane first). Reason:
  the serial stages (at 0077 merge about 11.2 h, make_basis 5.3 h, rest of prepare 1.7 h, conservation check 3.8 h; about
  22.8 h per output, L0 `out/l0_model.json:per_output.77.serial_s`) dominate, so nine lanes take about 2.0-2.8 days against
  9.8-13 days for one lane with 8 workers, at the same peak of about nine busy processes. Fallback: 3 lanes x 3 workers
  ({61, 74, 77}, {67, 73, 47}, {57, 71, 37}) with a launch config copy that has `workers` 3 (4.0-5.3 days).
- Launch admission: available RAM >= 134.4 GiB (= max(5, 0.12 x 187) + 112, the AK/AH rule) and 1-min load < 36.
- Scratch: `scratch_root` `/data1/nagainis_fullsnap_v2_schema5` (maas `/tmp` has 20 GB; `/data1` had 48.8 GiB available
  on 2026-11-25), `scratch_batch_GiB` 4.25 = 6,274 open-halo slots of 727,248 bytes (schema 5), above the largest measured
  L1 open-halo peak of 5,964 (BB H3, z = 0.5), so every L1 file is one pass; nine tasks at the bound need 9 x 4.25 + 5 =
  43.3 GiB. A typical 0077 file task opens about 3,000 haloes (2.2 GB).
- Monitoring: L0 `code/campaign_status.sh` and one idle watcher (LAUNCH_PLAN section 5); maas does not notify.

Measured costs. One file task of 0077 file 17: 885.8 CPU s and 3.30 GiB peak RSS at schema 4 with 109 shells (BB T1;
the H2 value 834 CPU s / 3.1 GiB was measured with 101 shells and three X-ray sums); schema 5 in section "Schema 5".
Per L1 output: extraction about 15.5 CPU h on one worker, gas grid about 7.7 CPU h, serial stages about 23 h (L0), plus
the schema-5 additions listed in section "Schema 5". Storage per L1 output about 36-49 GB kept (checkpoints,
`shell_sums.hdf5`, `fitting_inputs.hdf5`; L0 `out/l0_model.json:per_output.*.kept_GB`, schema 4), plus the schema-5 noise
sums. The run_campaign disk admission (2 x the uncompressed sums + histograms) is very conservative.

```bash
PY=/home/nagainis/HalfDome/flamingo_pressure_calibration/profile_test_L1_m9_0077_20261007/venv/bin/python
R=/net/schelde/data2/nagainis/HalfDome_runtime/fullsnap_v2_schema5; C=$R/code/fullsnap_production_v2
SNAPS="61 67 57 71 73 74 77 47 37"
cd $C && sha256sum -c receipts/runner_s5_schema5_20261126T061928Z.sha256 | grep -vc ': OK$'      # must print 0
for t in test_contract test_gas_grid test_campaign; do OMP_NUM_THREADS=1 nice -n 19 $PY -B $t.py || break; done
$PY -B guarded_run.py --log-root $R/logs/preflight --rss-stop-gib 4 -- $PY -B run_campaign.py --snapshots $SNAPS --preflight --run
# gates (catalogue + file 17 per output) and their inspection: LAUNCH_PLAN section 4, steps 3-4
free -g | awk '/Mem:/{exit !($7 >= 135)}' && awk '{exit !($1 < 36)}' /proc/loadavg && echo ADMIT
for S in $SNAPS; do mkdir -p $R/logs/lane_$S
  setsid nohup $PY -B $C/guarded_run.py --log-root $R/logs/lane_$S --rss-stop-gib 16 -- \
    $PY -B $C/run_campaign.py --snapshots $S --run > $R/logs/lane_$S.out 2>&1 < /dev/null &
  sleep 5; done
```
`run_campaign.py --run` runs, per lane, catalogue, extract, merge, the SOAP aperture gate, grid, grid_merge, prepare and
cleanup `--verify-only`. (The single-tree plan of BB H2/H3 is superseded by LAUNCH_PLAN.)

---

# Inherited schema-2 README (fullsnap_production, kept for context)

**Historical text: its commands, snapshot lists and output paths belong to `../fullsnap_production/` and its products. Do not run them from this folder.**

# Full-snapshot B32 run: fixed references and a seven-redshift pilot

**Current reviewed runtime, 20 October:**
`../overlap_covariance_L1_m9_0077_20261012/AH_review_fixes_20261020/`
is deployed under supervisor **929713**. Two snapshot-analysis lanes share sixteen
slots with extraction under the 112 GiB guard and the original shared-node guards.
It preserves frozen particle code, cuts, selection, baseline fitting loss and data.
Required held-out shells cannot disappear; every fold/full fit and degeneracy
diagnostic is saved. The 5% gate also checks physical integrated signal. The
low-mass resolved-shape/core-integral control is separate from the S400 baseline.
Use `painting_reviewed.load` for hash-bound independent-completion checks.
Earlier fit JSON is archived in each output's `review_v2_20261020/baseline/`.
The real verifier measured 9.81 versus 34.08 minutes and exact stratified row
agreement. Read AH README/status.py for current lanes, proofs and report path.
The full scientific campaign is still running.

For later saved snapshots, `run_reviewed_postprocess.py` is the stable entry
point for the reviewed stages, accepting any `--snap` list and the matching
frozen `--production` directory. Run it through `guarded_run.py`; the default
stages are prepare, analyse and verify (add merge when needed). Do not launch
it against the active pilot's output while its controller owns that snapshot.
Import `painting_reviewed`, rather than the legacy status-only loader, when
opening a reviewed calibration for painting.

**Earlier runtime, superseded above:** the user authorized the deadline optimizations
and up to **16 workers if possible**. The separate
`../overlap_covariance_L1_m9_0077_20261012/AG_deadline_acceleration_20261020/`
runtime now runs under supervisor909130. It caches compact arrays, buffers
cut-view writes, creates bases in bounded blocks, merges four halo ranges
with the original per-halo addition order, and overlaps stages with extraction.
The first0074 preparation and four-policy analysis took147.3s and110.9s from
the existing basis, saving112 profile-fit records with scientific flags retained.
Independent conservation subsequently passed in 2,044.8 s. The eight/sixteen-worker
trial uses retained 0067 checkpoints and selected **16**: 83.922 GiB peak tree
RSS and 1.95245 times the eight-worker throughput (16 files in 612.985 s).
The independent runtime audit passed all 85 checks, including payload hashes.
The new tree cap is112GiB; owned disk and RAM-backed scratch each have aggregate
reservations. Nice19/ionice7, one numerical thread and node free-memory/load
admission remain. Use the new status.py; do not resume old anchors manually.
Scientific source files and physical settings below remain unchanged.

**Earlier runtime, superseded by the paragraph above:** eight workers were selected after measuring42.593GiB peak
RAM and1.990times four-worker throughput. AC `benchmark_verification.json`
checks all14benchmark payloads/receipts. `AD_overlap_extraction_20261020/` now
extracts missing0071files alongside the existing0074serial preparation, with
at most8particle workers and a64GiB tree guard. Supervisor889865 holds the
idle AC parent854479 and safely releases it after a batch when preparation
finishes. Use AD `status.py`; do not manually resume that held parent. All
scientific code, fixed cuts, data retention and downstream dependencies remain.

**20 October eight-worker follow-up:** the completed four-worker test used
21.038GiB and delivered1.913times two-worker throughput. The user then asked
about eight and instructed continuation. `AC_eight_worker_continuation_20261020/`
tests eight retained file tasks under a64GiB tree cap, with the original node
memory/load guards and8worker ceiling. Supervisor854477 replaces the idle AB
scheduler, preserving all work/dependencies. Select eight only after the RAM
and throughput tests; see AC `live_status.json` and `worker_decision.json`.

**20 October follow-up:** the10.7GiB two-worker total was accepted by the user.
The new `AB_four_worker_continuation_20261020/` now tests four workers under
the24GiB hard cap, supervised by848030. It replaces the idle AA scheduler,
preserving every scientific child and downstream dependency. Eight workers
have not been used. Check AB `live_status.json` and `worker_decision.json`.

**20 October initial runtime update:** the user has authorized the guarded parallel
continuation in
`../overlap_covariance_L1_m9_0077_20261012/AA_guarded_parallel_speedup_20261020/`.
It benchmarks two then four file workers on owned `/data1` scratch and keeps
the measured worker choice within the unchanged 24 GiB tree cap. Supervisor
841881 preserves completed work and the report/evolution dependency chain.
Read that directory's `README.md`, `live_status.json`, and remote
`worker_decision.json` for the actual state; pending benchmarks are not gains.
The frozen science and original single-worker configurations remain intact.

The current pilot is **0074, 0071, 0067, 0061, 0057, 0037, 0017**:
**z = 0.15, 0.3, 0.5, 0.8, 1, 2, 3**. This list supersedes the earlier
nine-output default. The campaign is running on maas; see the launch and retention section below and the dated `T_full_pilot_launch_20261019` status records.

The two production fitting options are fixed across snapshots, as requested:

* `per_mass_bin`: existing z=0 B32 pressure/electron radii in each original
  0.2-dex bin, 12.7-15.5 in log10(M200c/Msun).
* `global_fixed`: pressure **1.4292318223876546 R200c** and electrons
  **1.434838668836682 R200c**, independent of mass and redshift.

Source: `radius_references.json:per_mass_bin` and `global_fixed`, copied from
`../overlap_covariance_L1_m9_0077_20261012/L_halo_truncation/inputs/l2_config.json`;
the source path, SHA256 and exact source fields are embedded in the reference.
These historical shared radii are family-weighted B32 means, not a newly
optimized all-redshift physical boundary. Their older observable weights used
a 4R target. The other old optimal-radius candidates are preserved as provenance
and are not substituted for the user's selected values.

For this pilot, two additional comparisons are prepared: `per_mass_bin_recomputed`
and `global_recomputed`. They never overwrite either fixed reference. A shared
recomputed radius uses the original frozen family weights. Empty high-mass bins
are flagged; the comparison additionally uses common mass support across outputs.
It does not infer the absent high-mass population or silently change weights.

## Physics and what is saved

B32 is the last downward crossing of **own-host-bound / all-gas** shell means
through 0.32, outside 0.3R. Host bound includes the central's own satellites.
This is the adopted '1 sigma' convention, not a fitted Gaussian uncertainty or
C68 enclosed-budget radius. Pressure and electron density have separate cuts.
The physical halo component is **A2-ii gas inside its chosen cut**, including
interior unbound gas. The positive underlying law is fitted on trusted interior
shells and cut inside the spherical line-of-sight integral. Matching unbound
field gas near 4R is not an accuracy requirement. All-gas and bound profiles
through 6R remain stored for diagnostics.

The particle pass stores linear sums in **101 shells through 6R200c** (109 since BB T1_inner16: the central sphere is split into 8 shells and a sphere [0, 0.006974), every old edge kept; 114 in BB K4/V1). It includes
all 28 per-bin and two shared fixed cuts as exact edges. Therefore both fixed
truncations retain exact particle budgets, with no fractional-shell assumption.
A newly recomputed radius can fall inside a stored shell: its diagnostics use
uniform density within that shell and report `exact_stored_edge=false`. Exact
particle re-cutting at an arbitrary new radius would require finer storage or
a particle reread. A larger storage domain alone does not make arbitrary cuts
exact. The uncut sums always remain available for later choices.

The B32 remeasurement first coarsens back to the **original 67 shells through
4R**, with the original low-mass S400 count grouping and hydro/1R/2R boundaries.
This avoids mistaking newly inserted storage edges for physical evolution.
The smoothing histograms introduce a finite, recorded log-h bin-centre error;
the 28-reference regression uses the original stored smoothing measurements.
Spatial leave-one-fold-out radius changes describe one-box variation, not
independent-mock uncertainties. Redshift comparisons concern mass-selected
populations; they do not track the same halo lineage through time.

Per output:

| Product | Purpose |
| --- | --- |
| `shell_sums.hdf5` | Raw float64 sums; independent A2ii ownership and host/other/unbound membership; only not_recent_AGN phase; uint64 smoothing histograms |
| `catalogue.npz`, `catalogue.json` | Complete central census, mass/radius/normalization, unit weights, spatial blocks, exact extraction identity |
| `extraction_verification.json` | All file checksums and independent SOAP Y200 aperture gate |
| `fitting_inputs.hdf5` | Six uncut geometric profiles P/E x A2ii/all/host-bound, counts, resolution medians and halo metadata saved once |
| `fitting_inputs.hdf5:views/<scheme>/<P,E>/...` | Per-halo cut and dimensionless/physical integrated signal, for each fixed and diagnostic policy |
| `radius_comparison.json` | B32 measurements/fold diagnostics, coverage, shell fractions, projected curves and signal changes |
| `profiles_for_painting_<scheme>.json` | Optional later B12/B16 fits, held-out errors and release status for the selected policy |

The default acquisition ends at **prepare**, before fitting. A poor model or
optimizer failure cannot remove the two fitting-data options. No extra tSZ mass
weight enters a within-bin halo mean; the complete census has unit inclusion
weights. Observable-family weights enter only the explicitly labelled shared
radius diagnostic. Pressure integrals use particle Compton-Y area (Mpc^2);
electron integrals use measured electron counts. The whole 0.2-dex calibration
bin is retained, including its portion below the painting mass threshold.

## Files that run

| File | Job |
| --- | --- |
| `config.json`, `radius_references.json` | Seven outputs, fixed cuts, provenance, grids and resource settings |
| `pipeline.py` | Input preflight, catalogue, one particle pass, merge, independent aperture gate and CLI |
| `truncation.py` | Fixed policies, original-grid B32 measurement and matched-support shared radii |
| `prepare_inputs.py` | Stream compact fitting basis; save all cut views and comparison curves before fits |
| `postprocess.py` | Explicit later fitting, four spatial folds, radial/projected/integral validation |
| `compare_snapshots.py` | Cross-output comparison JSON/CSV/PNG/SVG; includes optional fitted parameter changes |
| `painting.py` | Reference finite-sphere evaluator; preserves the chosen per-bin step or shared cut |
| `physics.py` | Reused units, coarsening, B12/B16 shell averages, positive PCHIP and LOS geometry |
| `guarded_run.py`, `run_campaign.py` | Resource guards and sequential, resumable commands |
| `test_contract.py` | Conservation, policy, support, recovery, projection and failure-preservation checks |

`painting.py` is a reference adapter, not an installed Julia/XGPaint integration.
It interpolates positive uncut profile shapes within supported mass nodes;
per-bin cut steps remain exactly the supplied cuts. No endpoint or redshift
extrapolation is silently applied. Density painting assumes halo bulk velocity
for kSZ; particle internal momentum is not stored.

## Run plan on maas

Work in the deployed `flamingo_pressure_calibration/fullsnap_production` under
`/home/nagainis/HalfDome_runtime/overlap_covariance_tests/HalfDome`.
Use this Python environment and log root:

```bash
PY=/home/nagainis/HalfDome/flamingo_pressure_calibration/profile_test_L1_m9_0077_20261007/venv/bin/python
LOG=/home/nagainis/HalfDome_runtime/fullsnap_B32_no_recent_AGN_20261019/logs
```

1. Review the seven-output configuration and the frozen radius table. Print
   the entire stage chain and run the small contract checks.

```bash
$PY -B test_contract.py
$PY -B run_campaign.py --plan
```

2. Preflight each available output. This reads headers and SOAP selection
   columns, not gas particle payloads. Require complete HBT membership and
   inspect disk/memory before launching a full pass.

```bash
$PY -B guarded_run.py --log-root "$LOG" -- $PY -B run_campaign.py --preflight --snapshots 74 71 67 61 57 37 --run
```

3. Start with z=0.15. Catalogue the complete central population and run a
   nonempty single-file gate. File zero is an example; if its receipt has
   `n_halo_parts=0`, select a touched file instead. Inspect elapsed time,
   compressed bytes, whole-process RSS and scratch use before the full pass.

```bash
$PY -B guarded_run.py --log-root "$LOG" -- $PY -B pipeline.py --snap 74 --stage catalogue
$PY -B guarded_run.py --log-root "$LOG" --rss-stop-gib 24 -- $PY -B pipeline.py --snap 74 --stage extract --file 0
$PY -B guarded_run.py --log-root "$LOG" --rss-stop-gib 24 -- $PY -B run_campaign.py --snapshots 74 --run
```

The chain is catalogue -> extract -> merge/verify -> prepare -> verify/clean checkpoints. It never launches
fits automatically. Use one worker initially; at most eight on maas, nice19,
ionice7, free-memory floor at least5GiB and node-local scratch. The acquisition
runner requires a current preflight and a completed nonempty file gate. The
full-census gate is still required even though the three-halo code regression
passes. Files already extracted with matching identity/hashes resume.

4. Repeat the reviewed file gate and full-output chain for **71, 67, 61, 57,
   37**, sequentially. Keep 17 in the pilot plan, but admit it only after the
   missing z=3 full particles are staged and preflight passes. Do not replace
   it with SOAP-only, a reduced snapshot, or snapshot27 (which is z=2.5).

5. Fit later, from the saved inputs. The first command fits only the two fixed
   choices; the second additionally fits both recomputed diagnostic choices.
   Both are alternatives, not steps to run twice.

```bash
$PY -B guarded_run.py --log-root "$LOG" -- $PY -B run_campaign.py --fit-only --truncation-scheme both --run
$PY -B guarded_run.py --log-root "$LOG" -- $PY -B run_campaign.py --fit-only --truncation-scheme all --run
```

6. Once all seven data preparations exist, compare them without another
   particle read. Optional fit files are included if available. The default
   rejects incomplete pilots and restricted three-halo gate data.

```bash
$PY -B guarded_run.py --log-root "$LOG" -- $PY -B compare_snapshots.py --output /home/nagainis/HalfDome_runtime/fullsnap_B32_no_recent_AGN_20261019/comparison
```

The comparison records per-bin radius shifts, integrated signal changes and
projected changes at fixed b/R200c. The local 3D profile is unchanged inside
both hard cuts; its projected column changes because it includes outer gas
along that same line of sight. Shared-radius evolution is compared on identical
mass support and fixed weights. Parameter shifts are conditional on model fits,
not evidence that either physical boundary is correct. Publish the verified
comparison figures/tables to the website and render/inspect its PDF report only
after the full data exist; no all-redshift scientific result is claimed here.

## Availability and resource gate

Live maas check: full particles, SOAP and HBT membership exist at z=0.15, 0.3,
0.5, 0.8, 1 and 2. At **z=3 (0017)** SOAP and membership exist but the full
particle top file is missing. `pipeline.py --stage preflight --snap 17` writes
`MISSING_PARTICLE_INPUT`, then stops without a transfer. The earlier COSMA
inventory lists the full z=3 source; its archived SWIFT files total about
364.3GiB. That is an archived source size, not a fresh transfer budget or an
approved download. The current acquisition backend expects local SWIFT chunks
and separate membership. A staged source and renewed resource check are needed
before z=3 can run.

The new101-shell schema is larger: live `S.../results/preflights.json:74`
reports11.57GiB uncompressed sums and246.75GiB uint64 merged histograms for
426,952 centrals. The present admission reserve is twice their sum plus5GiB,
about521.6GiB for the first output, excluding other outputs and source staging.
Actual compression, checkpoint overlap and compact-basis overhead must be
measured with the full-census single-file gate. Do not assume seven outputs fit
merely because one does. Check each output's persistent and node-local disk
again; guard RSS at24GiB. This was the preparation admission estimate. The authorized campaign is now running on the quota-safe private disk described below.

## Most important user checks

1. Fixed per-bin and shared P/E radii really stay fixed in R200c units at every
   output; recomputation is a comparison, not an automatic replacement.
2. Missing/sparse high-mass bins, covered original family weight and common
   mass support are visible at z2/3. A conditioned mean is not an all-mass optimum.
3. Interior fit range, common resolution masks and provisional5% held-out gate
   remain separate from the physical cut. Current z0 tests have failures; no
   universal model is certified. No automatic top-bin pooling is enabled.
4. Fixed-cut particle budgets are exact; newly split-shell diagnostics are
   approximations. Projection uses a finite sphere, including the cut inside
   the LOS integral; a2D crop cannot undo already projected outer gas.
5. Check per-halo normalization, SOAP aperture agreement, all file hashes,
   membership completeness, unresolved-core contributions and map-level units
   before using parameters. Spatial folds are one-box variation, not cosmological
   covariance. `DO_NOT_PAINT` remains a hard release failure.

## Parameter guide and measured planning budget

`config.json:_parameter_help` explains the settings directly beside the code.
`tolerance_percent=5` gates each held-out fold's radial log-RMS, projected
log-RMS and absolute integrated-signal error; it does not change the gas,
optimizer tolerance or B32=0.32. `minimum_validation_haloes=10` replaces the
misleading `minimum_pool_haloes` name. Bins remain separate. Ten is an admission
floor, not a precision claim, and every other validation gate must still pass.

`lowmass_log10_upper=13.5` selects the conditional stack-level treatment below
3.16e13 Msun. It does not select or remove haloes. The low-mass fit mask needs
400 retained particles in a parent stack shell and its inner/softening floor;
higher bins require every halo to pass count, 2h, 4epsilon and inner-radius
checks. `hsml` is SPH smoothing length h, distinct from gravitational softening.
`hsml_edges` bins h/R200c (384 bins); `storage_edges` and `fit_edges` bin radius
r/R200c (101 stored, 109 since BB T1 / 35 fitting shells). Keeping the smoothing distributions
allows later radial regrouping and recomputation of resolution masks.

Only not_recent_AGN is now retained. The two histograms describe all geometric
gas and A2ii gas, each after AGN removal. Phase removal halves linear sums, not
this histogram layout. Histograms are saved with lossless compression and read
in bounded pieces. They are not all loaded into RAM.

The completed 33-halo mass-stratified benchmark gives about 29GiB retained data
for the seven outputs; allow 50GiB for planning. Compressed histograms contribute
about 4GiB of that total. The logical uncompressed raw arrays total 1347.7GiB,
which is not their predicted physical disk usage. These estimates exclude
checkpoints, node-local scratch and z3 source staging (archived full SWIFT
source about 364.3GiB). The uncompressed admission guard remains about 521.6GiB
free for z0.15 until a complete-census chunk proves compression and scratch use.

CPU point estimate is about 123 core-hours; use a broad 61-369 core-hour planning
envelope before the full-census file gate. It scales a real z0 sample by gas
counts and mass-bin population. This is a heuristic range, not a confidence
interval or a wall-time promise. I/O, shared-node priority and serial merge/
preparation limit parallel speedup. The estimate predates a cache-only HDF5
optimization whose output is exactly equal in 24 real basis arrays, so retain
it conservatively until the full-census chunk is timed.

Exact sources: `S_full_run_two_radius_options_20261019/results/` under the study:
`pilot_storage_estimate.json:outputs,pilot_*`,
`pilot_resource_estimate.json:estimates,mass_bin_CPU_costs`, and
`basis_cache_verification.json:datasets_equal`. Website explanations and the
preparation PDF are on `pilot_radius_evolution.html`. No full-output extraction
or z3 staging has started.

## Approved launch and unconditional data retention (2026-10-19)

The seven-output pilot has been launched on maas. After the initial home-quota failure, all products were relocated and verified in the private `/net/schelde/data2/nagainis/HalfDome_runtime/` tree. The configured old output path is a compatibility symlink to that tree. Filesystem free space alone does not test the3.9GB home quota. The immutable deployment,
launch receipts, code hashes and live-status reader are in the study's
`T_full_pilot_launch_20261019/`. This supersedes the preparation-only status
and the checkpoint-deletion assumption in the earlier budget paragraphs above.

`execute_pilot.py` processes the six available outputs sequentially, starting
with0074. It checks actual halo/file overlap storage, measures the largest
nonempty full-census file first, then continues extraction, merge, preparation
and all four cut-policy fits. Each output saves its fit errors and parameters.
A failed provisional5% gate becomes `DO_NOT_PAINT`; it neither deletes data nor
stops the next output. Input/integrity failures remain technical errors and
preserve products for diagnosis. The fixed physical B32 cuts and the recomputed
comparison cuts retain their agreed meanings.

`retain_file_checkpoints=true` also keeps redundant per-file HDF5 payloads.
The checkpoint conservation stage now receives `--verify-only`. Thus the
earlier29GiB estimate remains the estimate for merged/compact products alone;
it excludes the now-retained checkpoints, whose full-census size is being
measured. No raw histogram, failed-fit product or successful measured shell
sum is deleted based on model accuracy.

`stage_z3.py` stages the original COSMA SWIFT HDF5 files into the private runtime
source directory, preserving source bytes, compression and particle order. It
checks all64 membership lengths before transfer, then verifies sizes, local
hashes and independent server slices. Shared SOAP/membership are linked read-only.
This adds the previously disclosed approximately364.3GiB source archive. The
service does not support byte-range resume: verified complete files are reused,
while an interrupted transport file restarts. After staging, z3 extraction waits
for the main campaign to finish to avoid competing preflight writes. It then
uses the same extraction and fitting code and regenerates the radius comparison.

The current commands are frozen in `main_retry_launch_receipt.json` and
`z3_roundoff_launch_receipt.json`; the original launch receipts remain historical. Run `T_full_pilot_launch_20261019/status.py` locally
through the two-thread WSL Python command to refresh small status metadata only.
Neither a successful launch nor passing the23 code/retention/source checks is
scientific validation of the fitted profiles. Website/PDF numerical results
must await the completed measured campaign and independent verification.

## Two extra outputs authorized after the pilot

The study's `W_adaptive_two_snapshot_extension_20261019/README.md` documents
guarded wrapper732437. It waits for the current pilot and report before
measuring0077 (full-census z0 reference check) plus one intermediate output,
0047 or0073, selected from measured pilot boundary/fit stress. Exactly two
new outputs, one worker/thread,24GiB tree RSS cap, guarded node RAM and scratch,
and conservative combined disk admission. Candidate original inputs already
exist; no transfer is added. The frozen science code and all four cut policies
are unchanged. The original seven-output configuration/report stays separate;
the new combined view links its products read-only for comparisons. See W's
selection record and status reader, and do not duplicate the queued job.

## Current lossless I/O runtime and seven-output report

The resumed main/z3 wrappers are721310 /721311. See the study's
`V_full_census_io_20261019/campaign_launch.json` for exact frozen commands and
runtime hashes. An opt-in external HDF5 layout adapter uses one-halo chunks for
sums/histograms. Every recovered first-file scientific value was checked bit
for bit against its completed scratch arrays; that checkpoint was reused.
This storage correction changes no gas, radial, ownership, B32 or fit choice.
First-file per-halo CPU attribution is unavailable, but total worker CPU is
retained. The full-census admission gate has passed; measurements continue.

The user wants the report to cover the seven measured outputs. The study's
`U_seven_snapshot_results_report_20261019/` provides the audit/report watcher,
PDF renderer, publication figures and complete numeric exports. It refuses a
restricted benchmark or missing output in normal reporting mode. Failed5%
fits are reported, not excluded. Its internal watermarked layout tests are not
seven-snapshot scientific results. Run its `status.py` to refresh the current
measurement/report state, and inspect its launch receipt before submitting
anything. Final rendered pages require visual review before publication.

## Verified checkpoint cleanup

`cleanup_checkpoints.py` is the final conservation stage after prepare. It
checks raw/prepared/catalogue/source hashes, independently streams the sums of
all quantities and every histogram bin, and compares source versus merged
products. Histogram counts must agree exactly; floating sums must agree within
5e-11 relative tolerance. This numerical conservation tolerance is separate
from the provisional 5% profile-fit accuracy target.

With `retain_file_checkpoints=false`, after all checks pass, it removes only
the per-file HDF5 checkpoint payloads. The approved launch sets this true and
therefore runs `--verify-only`, retaining those payloads too.
It preserves `shell_sums.hdf5`, `fitting_inputs.hdf5`, all JSON receipts and
`performance_totals.npz`. It supports interrupted-cleanup recovery from a saved
conservation proof. A verified existing merge skips catalogue/extract/merge on
campaign resume, so cleaned checkpoints do not trigger another particle pass.
`--verify-only` retains every checkpoint; use it for audit benchmarks.
The retained 29GiB / planning 50GiB estimate assumes this cleanup; temporary
checkpoints and node-local scratch still need their own peak-space checks.
Final independent verification adds about 9 core-hours in the conservative
small-sample scaling, for about 123 core-hours total (roughly 60-370 for planning).
# Joint mass and redshift evolution (20 October 2026)

The active runner below fits each bin/snapshot independently after extraction,
merge and preparation. Complete-profile assembly and fitting are automatic
postprocessing steps; file checkpoints alone are partial halo sums.

The added joint stage is documented in
`../overlap_covariance_L1_m9_0077_20261012/Y_joint_mass_redshift_20261020/README.md`.
It uses saved fitting inputs to calibrate A=A0*(M200c/1e14Msun)^alpha_M*(1+z)^alpha_z
for P0/xc/beta (pressure) and n0/alpha/beta (electrons), preserving the current
B32-interior target, XGPaint conventions and all four separate cut policies.
Guarded maas wrapper827125 waits for the existing seven plus two extra outputs;
one thread,6GiB cap,no additional particle pass. Eight implementation tests
pass; actual joint evolution results remain pending. It saves spatial and
withheld-redshift checks, common-support sensitivity,9output candidate
coefficients, source audits and publication plots. See that stage's live
status reader; do not run the historical fullsnap_calibration fitter against
the new data schema or silently replace the active radius choices.

