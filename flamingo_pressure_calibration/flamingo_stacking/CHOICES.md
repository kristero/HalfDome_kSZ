# Analysis choices of the FLAMINGO stacking runner

This file lists every choice of the runner `runner/fullsnap_production_v2` (extraction schema 5). It covers each key of
its `config.json`, plus the choices that have no key and live in the code. `python -B tools/show_choices.py [CONFIG]`
prints the values of any config in the same grouping. `python -B tools/configure.py` builds a changed config and says
what has to be recomputed.

## How to read this file

**Level.** The level of a key says what must be recomputed when that key changes. The levels were read from the
runner code. The tools re-derive the two identity key lists from the source (`tools/choices_catalog.py:code_identity`),
and `tests/test_tools.py` checks the table against them.

| Tag | Level | What a change needs | Where the runner decides it |
|---|---|---|---|
| E | extraction identity | A new particle pass in a fresh `output_root`. The catalogue stage refuses a directory whose `catalogue.json` has another identity. | `pipeline.identity`: the config keys `schema_version, data_root, run, log_mass_min, paint_mass_min_Msun, seed, storage_edges, hsml_edges, agn_selection, xray, noise_sums`; the sha256 of `pipeline.py, physics.py, xray_io.py` and the legacy `common.py, flamingo_io.py, catalogue_stage.py`; and the input provenance (SOAP code, header and heating window, membership files, particle files, X-ray band metadata, library versions). |
| G | gas-grid identity | The `grid` and `grid_merge` stages again. `gas_grid.py` refuses old grid checkpoints of another identity. | `gas_grid.grid_identity`: `schema_version, data_root, run`, the `gas_grid` block without `retain_file_meshes`, the sha256 of `gas_grid.py, pipeline.py, xray_io.py, common.py, flamingo_io.py`, and the same provenance. Through the provenance, `xray.band_*` also reaches this identity. |
| B | fitting-input basis | `fitting_inputs.hdf5` must be rebuilt, with no particle reread. `prepare` reuses an existing basis after checking only the raw, catalogue and prepare-code hashes, so it does not notice this change: move the file aside first. | `prepare_inputs.make_basis` |
| P | post-processing, prepare stage | Rerun `pipeline.py --stage prepare` (or the fast `prepare_parallel`). | `prepare_inputs.prepare`, `postrules.py`, `truncation.py` |
| A | post-processing, fit stage | Rerun `run_campaign.py --fit-only`. | `postprocess.analyse` |
| O | operational | Nothing: no product value changes (paths, workers, retention). | |
| D | documentation | Nothing: the stage chain does not read the key. | |

`[locked]` means the runner refuses any other value (`pipeline.load_config`, `postrules.*_options` or a later stage),
so changing the key means changing code.

**Who decided.** Decision records are cited by file, block and row:
- D16 = `../overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/inventory/DECISIONS_20261116.md`
  (user decisions 2026-11-16 to 2026-11-30, one block per date);
- D12 = `../overlap_covariance_L1_m9_0077_20261012/BC_power_split_cuts_models_20261111/DECISIONS_20261112.md`;
- AGENTS = the repository's `AGENTS.md`, section "Halo profiles";
- SYN = `../overlap_covariance_L1_m9_0077_20261012/SYNTHESIS.md` (the L1_m9 z = 0 study, Tests A-G, 2026-10-13).

"BB <name>" is a test folder in
`../overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/` (BB is the shell-base pre-flight
study of 2026-11). On 2026-12-02 the decision records and the BB folders are in the working tree but not in the public
repository (`git ls-files`). SYN and AGENTS are public.

**Numbers** quoted for z = 0 come from the L1_m9 output 0077 catalogue receipt
`BB V1_v2_xray_grid_update/out/gate_old_root/0077/catalogue.json` (fields named in the text) and from
`runner/fullsnap_production_v2/radius_references.json`.

---

## C01 Simulation, run and snapshots

| Key | Value | Level |
|---|---|---|
| `data_root` | `/net/hypernova/data2/FLAMINGO` (STRW, read-only) | E G |
| `run` | `L1000N1800/HYDRO_FIDUCIAL` (L1_m9, fiducial feedback; box side 1000 cMpc, `catalogue.json:box_cmpc`) | E G |
| `snapshots` | `[77, 74, 73, 71, 67, 61, 57, 47, 37]` | O |
| `pilot_redshifts` | output number to redshift: 77 to 0.0, 74 to 0.15, 73 to 0.2, 71 to 0.3, 67 to 0.5, 61 to 0.8, 57 to 1.0, 47 to 1.5, 37 to 2.0, 17 to 3.0 | D |
| `snapshot_input_notes` | z = 3 (0017): maas has SOAP-HBT and membership but no particles | D |

- **Meaning.** The inputs per output S are:
  - the particle top file `data_root/run/snapshots/flamingo_00SS/flamingo_00SS.hdf5` and its chunk files;
  - the SOAP-HBT catalogue `data_root/run/SOAP-HBT/halo_properties_00SS.hdf5`;
  - the HBT membership files `data_root/run/SOAP-HBT/membership_00SS/` (`pipeline.paths`).

  `snapshots` is only the default list for `run_campaign.py`.
- **Decided.**
  - The FLAMINGO data on `/net/hypernova` are read-only (AGENTS, "Cluster use").
  - Stage 0 is the nine L1_m9 outputs above (D16, block "Added 2026-11-25 (second block)", row "Launch").
  - After L1_m9 the same runner goes to L1_m8 (same block, row "Plan L1_m9 then L1_m8").
  - Outputs without particles on maas are streamed from COSMA. Only the gas fields are read, and they are not kept (same block, row "COSMA reads"; see `cosma_route/`).
- **If changed.**
  - `data_root` or `run`: a different input, so a new extraction and a new grid identity.
  - Another box, such as L2p8 (2.8 Gpc): it needs a `gas_grid.presets` entry for that box, and the fast tools are not cleared for it (`fast_tools/README.md`).
  - `snapshots`: changes only which outputs a campaign runs (at most 20; `run_campaign.py`).

## C02 Runner contract (schema and fixed policy flags)

| Key | Value | Level |
|---|---|---|
| `schema_version` | `5` | E G [locked] |
| `physical_cut` | `"B32_host_bound_over_all"` | A [locked] |
| `pool_sparse_tail` | `false` | D [locked] |

- **Meaning.**
  - Schema 5 fixes the stored arrays: six production sums, three X-ray sums, two noise sums and two smoothing histograms per cell (METHOD.md section 2).
  - `physical_cut` names the truncation contract (C20).
  - `pool_sparse_tail` was an old option that pooled sparse high-mass bins during extraction. It must stay off: top bins are merged in post-processing instead (C16).
- **Decided.**
  - Schema 5 comes from D16, "Added 2026-11-25 (second block)", rows "X-ray sums" and "Per-shell particle-noise sums". BB S5_schema5 is the test that built and gated schema 5.
  - The B32 contract and "automatic high-mass pooling remains disabled" come from AGENTS.
- **If changed.** `pipeline.load_config` refuses every other value; a new schema needs a new runner.

## C03 Halo catalogue and centre

No config key; the choices live in the code (`pipeline.catalogue`, `pipeline.central_selection`). Level E: the sha256
of `pipeline.py` is part of the extraction identity.

- **Meaning.**
  - Haloes are SOAP-HBT centrals (`InputHalos/IsCentral == 1`) with R200c > 0.
  - The centre is `InputHalos/HaloCentre`, the position of the HBT most-bound particle.
  - Mass and radius are M200c = `SO/200_crit/TotalMass` and R200c = `SO/200_crit/SORadius` (physical Mpc).
  - The catalogue also stores R200m, M500c, R500c, `SO/200_crit/ComptonYWithoutRecentAGNHeating`, `SO/200_crit/ComptonY` and `SO/200_crit/NumberOfGasParticles`. These are used for the aperture gate (README "Verify a run").
- **Decided.** User, 2026-11-24: take the SOAP centres; centre-of-mass variants are not stored (D16, "Added 2026-11-24", row "Centre").
- **If changed.** Edit `pipeline.py`: a new extraction identity.

## C04 Measured-halo mass floor

| Key | Value | Level |
|---|---|---|
| `log_mass_min` | `11.7`, so M200c >= 10^11.7 Msun = 5.0e11 Msun | E |

- **Meaning.**
  - Every central at or above the floor is measured.
  - At z = 0 that is 2,547,008 haloes (`catalogue.json:n_haloes`), of which 2,125,140 lie below 10^12.5 (`n_haloes_below_12p5`).
  - The runner's own stacks start at 10^12.7 (code constant `postrules.I127`, C16). Haloes from 10^11.7 to 10^12.7 are stored in `shell_sums.hdf5` and `fitting_inputs.hdf5` for user stacks (METHOD.md section 8).
- **Decided.**
  - User, 2026-11-18, adopted the 5e11 floor (D16, "Added 2026-11-18", row "Merged high-mass bins and the 5e11 floor").
  - User, 2026-11-23, kept it for stacking (D16, "Added 2026-11-23", row "Measured-halo floor").
  - The minimum mass for FITS is a post-processing choice (same block, row "Fit floor"). It is planned from the L1_m8 comparison (D16, "Added 2026-11-25 (second block)", row "Plan L1_m9 then L1_m8").
- **If changed.**
  - A new extraction.
  - `pipeline.load_config` requires 10^`log_mass_min` <= `paint_mass_min_Msun`.
  - Lowering the floor adds haloes with few particles: check the resolution first (BB K1_mass_floor tested the floor).

## C05 Ownership competitors (painted-neighbour census)

| Key | Value | Level |
|---|---|---|
| `paint_mass_min_Msun` | `6.6e12` | E |

- **Meaning.**
  - Only haloes with M200c >= 6.6e12 Msun ("painted" haloes) compete for gas in the ownership rule (C06). At z = 0 there are 201,678 of them (`catalogue.json:n_painted_competitors`).
  - A halo below this mass is still measured, but it never takes gas from another halo.
- **Decided.**
  - The value comes from the z = 0 ownership study, where neighbours are "another painted halo (M200c >= 6.6e12)" (SYN, table row "Ownership against painted neighbours").
  - It has been unchanged since schema 2 (runner README, "What changed and why"; config `_parameter_help.paint_mass_min_Msun`).
- **If changed.** A new extraction: the kept / given-away split changes for every halo that has a painted neighbour within 6 (R_h + R_n).

## C06 Ownership rule (A2-ii) and binding classes

No config key (`pipeline.extract_file`, `pipeline.accumulate`). Level E.

- **Meaning.**
  - Ownership (A2-ii). Each halo h collects the gas particles within 6 R200c of its centre. Such a particle is kept by h when no painted competitor is closer in scaled distance: r_n / R200c,n >= r_h / R200c,h for every painted halo n != h whose centre lies within 6 (R200c,h + R200c,n) of h (physical, periodic distances). Otherwise it is given away. METHOD.md section 2 states this as an equation.
  - Binding classes. Each particle is in exactly one class:
    - own_host_bound: HBT-bound to a subhalo whose host SOAP row is h (`PartType0/GroupNr_bound` mapped to `SOAP/HostHaloIndex`; a central is its own host);
    - other_host_bound: bound to another host;
    - unbound: `GroupNr_bound = -1`.
  - The two axes are independent and both are stored, so every combination can be rebuilt later.
- **Decided.**
  - Paint all gas with A2-ii ownership (Test A of the L1_m9 z = 0 study, 2026-10-13: SYN row "Ownership against painted neighbours" and "So: paint ALL with A2-ii ownership").
  - The binding axis serves the B32 cut (host-bound / all; AGENTS "Halo profiles").
- **If changed.** Edit `pipeline.py`: a new extraction identity.

## C07 Radial storage grid

| Key | Value | Level |
|---|---|---|
| `storage_edges` | 110 edges, 109 shells in x = r/R200c from 0 to 6 | E |

- **Meaning.**
  - The grid starts with a central sphere [0, 0.006974).
  - Next come 8 inner shells with edges 0.025 / q^k (k = 8, ..., 1). Here q = 10^0.0693 is the log step of the fit grid (config `_parameter_help.storage_edges`).
  - Then come the 100 older shells from 0.025 to 6 (last edges 4, 4.5, 5, 6); the schema-2 grid had 101 including [0, 0.025). In all 1 + 8 + 100 = 109 shells.
  - Exact edges include every fit edge (C08), the 68 edges of the B32 measurement grid (`radius_references.json:measurement_edges`), the 28 per-mass-bin frozen cuts and the 2 shared frozen cuts (C20).
- **Decided.**
  - User, 2026-11-23: split the old central sphere [0, 0.025) where particles exist (D16, "Added 2026-11-23", row "Central sphere").
  - BB K4_inner_split tested a 13-shell split with the rule "median >= 1 particle". BB T1_inner16 tested an 8-shell split with the Braspenning et al. 2024 16 % rule and found no difference.
  - The user then chose the 16 % rule (D16, "Added 2026-11-25", row "Inner storage edges") and confirmed the 8 shells (D16, "Added 2026-11-25 (second block)", row "8 inner shells").
  - Shell-number convergence: D16 "Added 2026-11-20", row "Shell number"; BB K3_shell_convergence.
- **If changed.**
  - A new extraction.
  - `pipeline.load_config` requires every frozen cut and every measurement edge to be an exact storage edge, and `tools/configure.py` also requires fit edges to be storage edges.
  - Scratch per open halo grows with the shell count (`scratch_batch_GiB`, C25).

## C08 Fit grid

| Key | Value | Level |
|---|---|---|
| `fit_edges` | 36 edges, 35 shells: [0, 0.025), then 0.025 ... 4 R200c | B A |

- **Meaning.**
  - The coarser grid for the B24 inner edge, the merged-bin criterion, the covariance and the fits.
  - Per-halo values are coarsened from the storage shells with exact volume weighting (METHOD.md eq. 9).
- **Decided.** Inherited from the schema-2 production runner (config `_parameter_help.fit_edges`). It was not changed by the v2 decisions: the runner README ("What changed and why") says "fit, cut and fixed-cut grids unchanged".
- **If changed.**
  - It must be a subset of `storage_edges`.
  - Rebuild `fitting_inputs.hdf5` (move it aside: `prepare` does not detect the change), then run prepare and the fits. No particle reread.

## C09 Smoothing-length histogram grid

| Key | Value | Level |
|---|---|---|
| `hsml_edges` | 385 edges: 384 bins of 1/64 dex in h/R200c from 1e-4 to 100 | E |

- **Meaning.**
  - h is the SPH smoothing length of a gas particle in physical units.
  - For every halo and storage shell, two histograms of h/R200c are stored: all retained gas, and A2-ii-kept retained gas.
  - They feed the resolution masks (C22) and the low-mass grouping of the B32 measurement (C20).
  - The extraction refuses values outside the grid; nothing is clipped.
- **Decided.** Inherited from schema 2 (config `_parameter_help.hsml_edges`).
- **If changed.** A new extraction.

## C10 Gas selection: recently AGN-heated gas

| Key | Value | Level |
|---|---|---|
| `agn_selection` | `"not_recent_AGN"` | E [locked] |

- **Meaning.**
  - Gas recently heated by AGN is removed from every sum and histogram. A particle counts as recently heated when a_AGN >= a_lim and T_min <= T <= T_max.
    - a_AGN is `LastAGNFeedbackScaleFactors`.
    - T is the particle temperature.
    - The window comes from SOAP's `Parameters/RecentlyHeatedGasFilter` of the same output (`common.recently_heated`).
  - At z = 0 in L1_m9 (`catalogue.json:frozen.provenance.soap.heating_window`):
    - a_lim = 0.99896 (`delta_time_in_Myr` = 15);
    - T_min = 8.80e6 K = 10^-1 x ΔT_AGN;
    - T_max = 1.756e8 K = 10^0.3 x ΔT_AGN;
    - ΔT_AGN = 8.80e7 K.
  - The window is part of the extraction identity through the provenance.
  - The aperture gate compares with SOAP's `ComptonYWithoutRecentAGNHeating`.
- **Decided.**
  - "Save only the literature not_recent_AGN selection ... Do not retain the second AGN phase" (AGENTS).
  - User, 2026-10-19 (config `_comments`).
  - User, 2026-11-24: recently heated gas stays excluded everywhere (D16, "Added 2026-11-24", row "Recently AGN-heated gas").
- **If changed.** Locked: a code change.

## C11 Star-forming and cold gas

No config key (`pipeline.accumulate`). Level E.

- **Meaning.**
  - The production sums (count, mass, volume, y, N_e, N_e k_B T) include every retained particle, star-forming and cold gas included. There is no SFR or temperature cut.
  - SWIFT's stored `ComptonYParameters` and `ElectronNumberDensities` are used as they are.
  - Only the X-ray-weighted sums are restricted, to the hot phase SFR <= 0 and T >= 1e5 K (C12). No hot-phase-only volume sums are stored.
- **Decided.**
  - User, 2026-11-25: do not store hot-gas-only sums; tSZ, kSZ and DM use all gas (D16, "Added 2026-11-25", row "Hot-phase volume sums").
  - User, 2026-11-23: all gas is counted for electrons, as for pressure (D16, "Added 2026-11-23", row "Sub-threshold electrons (DM/kSZ)").
- **If changed.** Edit `pipeline.accumulate`: a new extraction identity.

## C12 X-ray-weighted sums

| Key | Value | Level |
|---|---|---|
| `xray.band_column` | `"ROSAT"` (column of `SubgridScheme/NamedColumns/XrayLuminosities`) | E G |
| `xray.band_keV` | `[0.5, 2.0]` | E G |
| `xray.band_note` | text describing the column | E G |
| `xray.quantities` | `["LX_erg_s", "LX_ne_erg_s_per_Mpc3", "LX_ne_T_erg_s_K_per_Mpc3"]` | E [locked] |
| `xray.hot_phase.sfr_max` | `0.0` | E [locked] |
| `xray.hot_phase.temperature_min_K` | `1e5` | E [locked] |

- **Meaning.**
  - For every cell (halo, A2-ii side, binding class, storage shell) the extraction stores sum L, sum L n_e and sum L n_e T. These run over hot-phase retained gas; L is the band luminosity.
  - They give the X-ray-weighted density and pressure (METHOD.md eq. 5).
- **Decided.**
  - User, 2026-11-16: save the X-ray-weighted sums (D16, row "q-2 X-ray-weighted sums").
  - User, 2026-11-24: keep them (D16, "Added 2026-11-24", row "X-ray weighting").
  - User, 2026-11-25: one band for now; mission bands later (D16, "Added 2026-11-25", row "X-ray band").
  - User, 2026-11-25: keep only what density and pressure need, so sum L T was dropped (D16, "Added 2026-11-25 (second block)", row "X-ray sums").
- **If changed.**
  - The band: a new extraction and a new grid identity, since the band metadata enters the provenance of both.
  - Quantities and hot phase: locked.

## C13 Per-shell particle-noise sums

| Key | Value | Level |
|---|---|---|
| `noise_sums.quantities` | `["S2_y_Mpc4", "S2_electrons"]` | E [locked] |

- **Meaning.**
  - Per cell, S2_y = sum of y_p^2 and S2_e = sum of N_e,p^2, over the same particles as the y and N_e sums.
  - They estimate the particle (Poisson) noise variance of every shell sum, which the covariance correction uses (METHOD.md eq. 19).
- **Decided.**
  - User, 2026-11-25 (D16, "Added 2026-11-25 (second block)", row "Per-shell particle-noise sums").
  - The reason was BB RUNc_check, a review that found the inner-shell pressure scatter dominated by particle noise (runner README).
- **If changed.** Locked.

## C14 Gas grid (meshes for the 2-halo term)

| Key | Value | Level |
|---|---|---|
| `gas_grid.presets` | box 1000.0 cMpc: `mesh_n` 128, `folds` [1, 4, 16, 64, 256]; box 2800.0: 128, [1, 4, 16, 64, 256, 1024] | G |
| `gas_grid.selections` | `["not_recent_AGN"]` | G [locked] |
| `gas_grid.fields` | `["y_Mpc2", "sigmaT_Ne_Mpc2"]` | G [locked] |
| `gas_grid.block_particles` | `2000000` (particles per deposit block) | G |
| `gas_grid.gzip_level` | `4` | G |
| `gas_grid.conservation_rtol` | `1e-12` (tolerance of the sum check) | G |

`gas_grid.retain_file_meshes` is operational (C25).

- **Meaning.**
  - Per output, cloud-in-cell meshes of Y_p and sigma_T N_e,p of all retained gas.
    - Each mesh has N^3 = 128^3 points and two interlaced copies.
    - Mesh F is the CIC mesh of the positions folded into a box of side L/F, which reaches smaller scales.
    - Each file also stores the sums of w_p and w_p^2 for the shot noise.
  - Their purpose is the halo x gas cross spectrum (2-halo term) without another particle pass. They are not used by the stacks.
  - The preset is chosen by the box side, and `mesh_n` must be a power of 2 (`gas_grid.preset`).
- **Decided.**
  - User, 2026-11-19 (runner README; BB J2_v2_gas_grid, the test that built and gated the grid).
  - Not recently heated gas only (D16, "Added 2026-11-24", row "Recently AGN-heated gas").
  - Sums of w^2 (D16, "Added 2026-11-25", row "Sum of w^2 in the gas grid").
- **If changed.**
  - A new grid identity: rerun `grid` and `grid_merge`.
  - `block_particles` and `gzip_level` do not change the values, but they are hashed with the block.

## C15 Spatial blocks, folds and seed

| Key | Value | Level |
|---|---|---|
| `seed` | `20261019` | E |

- **Meaning.**
  - Each halo is put in one of 64 spatial blocks, the 4^3 cubes of side L/4, by its centre.
  - The blocks define the 64-block jackknife (METHOD.md eq. 12 and 15).
  - The fold of a halo is fold = pi(block) mod 8, where pi is a permutation of 0..63 drawn by numpy `default_rng(seed)` (`pipeline.catalogue`).
  - prepare uses fold mod 4 for the leave-one-fold-out B32 checks; the fits use the same 4 held-out folds.
- **Decided.** Inherited from the schema-2 runner (2026-10-19 launch, `fullsnap_production`).
- **If changed.**
  - The runner treats it as a new extraction, because `seed` is an identity key and the folds are stored in `catalogue.npz`. The shell sums themselves would not change.
  - The block size has no key (code).

## C16 Mass binning (adaptive merged top bin)

| Key | Value | Level |
|---|---|---|
| `mass_binning.use_for_fits` | `true`: fit the adaptive bins (false: the 14 reference 0.2-dex bins of `radius_references.json`) | P A |
| `mass_binning.merge_steps_dex` | `[0.2, 0.4, 0.6, 0.8, 1.0]` (multiples of 0.05) | P |
| `mass_binning.target_relative_error` | `0.01` | P |
| `mass_binning.criterion_bands` | `["middle", "full"]` | P |
| `mass_binning.criterion_mask` | `"F2_strict_S400"` (or `"B24"`) | P |
| `mass_binning.criterion_cut` | `"global_fixed"` | P [locked] |
| `mass_binning.rule`, `mass_binning.tsz_band_R200c`, `mass_binning.jackknife`, `mass_binning.weights`, `mass_binning.node`, `mass_binning.lowest_edge_log10M`, `mass_binning.subbin_dex` | descriptive copies of code constants | D |

- **Meaning.** The procedure is (METHOD.md section 4):
  1. Mass is cut into 0.05-dex sub-bins of log10 M200c starting at 12.5.
  2. Starting at the top edge T, the first 0.2-dex production edge 12.7 + 0.2 m at or above the upper edge of the highest populated sub-bin (`postrules.Sums.top_index`; 15.5 at z = 0), and going down to 10^12.7, each bin takes the narrowest width in `merge_steps_dex` that passes the criterion.
  3. The criterion: the 64-block jackknife relative error of the unit-weight stack is below `target_relative_error`, for both pressure and electron density, in every criterion band. The bands are "middle", the tSZ band 0.5185-1.0 R200c, and "full", from the inner edge to the shared frozen cut.
  4. If no width passes, the widest is taken; a bottom remainder narrower than 0.2 dex joins the bin above.
  - The constants 12.5, 0.05, 12.7 and the tSZ band are code (`postrules.GRID0, STEP, I127, TSZ`). The descriptive keys above copy them and change nothing.
  - At z = 0 the result is 12 fit bins holding 97,982 down to 154 haloes (`BB SP_stackstats_speedup/RESULTS.json:gate.0077.fit_bins`).
- **Decided.**
  - User, 2026-11-16: re-test merged bins with the 1-halo + 2-halo fit (D16, row "q-3 merging high-mass bins"; BB G1_merged_bins_2halo).
  - User, 2026-11-18: adopted (D16, "Added 2026-11-18", row "Merged high-mass bins and the 5e11 floor").
  - The rule was proposed by BB F2_bins_weights.
- **If changed.** Prepare level.

## C17 Stacking weights

| Key | Value | Level |
|---|---|---|
| `stacking.weights` | `"unit"` (or `"mass_flat_hist"`) | P A |
| `stacking.mass_flat.sub_dex` | `0.025` (width of the mass sub-bins, dex) | P A |
| `stacking.mass_flat.min_group` | `10` (minimum haloes per sub-bin group) | P A |
| `stacking.mass_flat.unit_below` | `20` (bins with fewer haloes keep unit weights) | P A |
| `stacking.mass_flat.small_subset` | `"parent"` (or `"unit"`) | P A |

- **Meaning.**
  - Unit weights: every halo of a bin counts once. This is the archived baseline.
  - `mass_flat_hist`: weights proportional to 1 / (local number of haloes per dex), so that the weighted haloes are uniform in log M across the bin (METHOD.md eq. 13).
  - `small_subset`: a subset with fewer than `unit_below` haloes (a fold, a jackknife replicate) keeps its bin's own weights.
  - `stack_statistics.hdf5` always holds both weightings. This key decides which one the B32 measurements, the covariance (if `scatter_covariance.weights` is `"stacking"`) and the fits use.
- **Decided.**
  - User, 2026-11-16: conditional preference (D16, row "q-9 inclusion weights").
  - User, 2026-11-24: definition (D16, "Added 2026-11-24", rows "Stacking statistic" and "Inclusion weights (definition)").
  - User, 2026-11-25: in the runner as an option (D16, "Added 2026-11-25 (second block)", row "Weights in the runner").
  - The default stays unit. BB R1_postprocessing_weights_median_scatter, the test that added these options, reproduces the archive bit for bit with the defaults.
- **If changed.** Prepare, then the fits. The fit stage refuses a weighting that differs from the prepared one.

## C18 Stack statistic

| Key | Value | Level |
|---|---|---|
| `stacking.statistic` | `"mean"` (or `"median"`, `"median_nonzero"`) | A |

- **Meaning.**
  - This is the stack that the fits use as target and as held-out truth.
  - `median_nonzero` ignores haloes with an empty shell.
  - `stack_statistics.hdf5` always holds all three statistics.
- **Decided.**
  - User, 2026-11-25: conditional on the literature (D16, "Added 2026-11-25 (second block)", row "Statistic").
  - User, 2026-11-25: then "use mean" (same block, row "Stacking statistic"). BB P2_median_nonzero, the median-without-zeros test, showed that the nonzero median overshoots in cores.
- **If changed.** Fit stage only.

## C19 Stack errors and stored stack products

| Key | Value | Level |
|---|---|---|
| `stacking.products.enabled` | `true` | P |
| `stacking.products.n_boot` | `100` (0 = no bootstrap) | P |
| `stacking.products.seed` | `20261125` (bootstrap random numbers) | P |
| `stacking.products.grids` | `["fit", "storage"]` | P |

- **Meaning.**
  - `stack_statistics.hdf5` stores, per fit bin, field, grid and weighting: mean, median, median_nonzero, 16/84 % quantiles, zero fraction and relative scatter.
  - Errors are 64-block jackknife standard errors and halo-bootstrap standard errors with their 16/84 % percentiles (METHOD.md eq. 14-15).
  - The file also holds the covariance (C23).
- **Decided.**
  - BB R1 (2026-11-25) implemented it.
  - It follows D16, "Added 2026-11-25 (second block)", rows "Statistic", "Scatter" and "Weights in the runner".
- **If changed.** Prepare level. The fast `stack_statistics` tool writes the stack products into a NEW file (`fast_tools/`).

## C20 B32 truncation radius

| Key | Value | Level |
|---|---|---|
| `b32_crossing_rule` | `"first"` (or `"last"`) | P |
| `radius_reference_file` | `"radius_references.json"` (relative paths resolve to the runner directory) | B P |
| `active_truncation_scheme` | `"per_mass_bin"` (or `"global_fixed"`, `"per_mass_bin_recomputed"`, `"global_recomputed"`) | A |
| `recompute_radii_for_pilot` | `true` | P |
| `truncation_schemes`, `diagnostic_truncation_schemes`, `radii_fixed_across_snapshots` | descriptive (read only by the older pilot scripts `execute_pilot.py`, `stage_z3.py`) | D |

- **Meaning.**
  - B32 is the radius where the host-bound fraction of a stack falls below 0.32, searched outside 0.3 R200c (METHOD.md eq. 17). The 0.32 and 0.3 are code constants in `truncation.measure`.
  - Two FROZEN z = 0 options are used at every output (`radius_references.json`):
    - `global_fixed`: one cut for all masses, P 1.4292318 and E 1.4348387 R200c;
    - `per_mass_bin`: 14 bins from 12.7 to 15.5, with P cuts from 1.2509 to 1.6954 R200c.
  - The prepare stage also re-measures B32 per output for comparison (`recompute_radii_for_pilot`), with the `b32_crossing_rule`. The frozen radii were made with the old "last" rule and are never replaced.
  - `active_truncation_scheme` selects which fit file becomes `profiles_for_painting.json`.
- **Decided.**
  - User, 2026-10-19: keep two fixed z = 0 options; the re-measurement only compares (AGENTS).
  - User, 2026-11-12: the first drop below 32 % ("D1 crossing rule", D12 table "BB decisions"). BB T9 was the crossing-rule test.
  - Electrons also stop at B32 for now (D12, row "D4 electron target").
- **If changed.**
  - The crossing rule: prepare level.
  - The reference file: basis and prepare, because the B32 measurement edges are stored in the basis. Every cut in it must be a storage edge.

## C21 Inner edge of the trusted range

| Key | Value | Level |
|---|---|---|
| `inner_edge_rule.rule` | `"B24_empty_fraction"` (or `"production_strict_S400"`, C22); takes effect at the fit stage only: prepare records it and always computes the B24 edges | P A |
| `inner_edge_rule.max_empty_fraction` | `0.16` | P A |
| `inner_edge_rule.empty_below_particles` | `0.5` (a shell with no halo-assigned particle is empty) | P A |
| `inner_edge_rule.kmin` | `1` (the innermost fit shell [0, 0.025) is never trusted) | P A |

- **Meaning.** The rule follows Braspenning et al. 2024 (METHOD.md eq. 16).
  - The first trusted fit shell is the innermost shell k >= `kmin` for which every fit shell from k out to the last one inside the cut has at most 16 % of the stack's haloes empty.
  - The trusted range ends at the cut.
- **Decided.**
  - User, 2026-11-16: use Braspenning et al. 2024 rather than the maximum of literature rules. This replaced the provisional 95 % rule of D12 row "D3 resolution rule" (D16, row "q-13/14/15 inner edge").
  - User, 2026-11-20: keep it, with a literature comparison (D16, "Added 2026-11-20", row "Inner edge"; BB K2_inner_edge_literature, BB F4_inner_edges).
  - The final inner fitting radius waits for L1_m8 (D16, "Added 2026-11-25 (second block)", row "Plan L1_m9 then L1_m8").
- **If changed.** Prepare (covariance shells, and the merged-bin criterion if `criterion_mask` is `"B24"`), then the fits.

## C22 Resolution masks (merging criterion and legacy rule)

| Key | Value | Level |
|---|---|---|
| `strict_particle_min` | `20` particles per halo and shell | P A |
| `hsml_factor` | `2.0` (shell lower edge >= 2 x median smoothing length / R200c) | P A |
| `softening_factor` | `4.0` (shell lower edge >= 4 x gravitational softening / R200c) | P A |
| `x_min` | `0.04` R200c | P A |
| `lowmass_log10_upper` | `13.5` (bins with upper edge <= 10^13.5 use the stack-level rule) | P A |
| `lowmass_stack_particles` | `400` stacked particles per shell | P A |
| `resolution_fraction` | `1.0` (share of haloes that must pass, legacy rule only) | A |

- **Meaning.** These keys define the "F2_strict_S400" mask of the merged-bin criterion (C16) and the legacy inner-edge rule `"production_strict_S400"`.
  - Low-mass bins: lower edge >= max(`x_min`, the median of 4 eps/R200c), and >= 400 stacked particles in the shell.
  - Higher bins: every halo needs >= 20 particles, lower edge >= 2 h, lower edge >= 4 eps and lower edge >= 0.04 (`postrules.mask_F2`, `postprocess.trusted_mask`). Here h is the halo's median smoothing length in the shell, in units of R200c.
  - eps is the gravitational softening in physical units.
- **Decided.**
  - These are schema-2 production rules ("Retain S400 as baseline", AGENTS).
  - For the trusted range they are replaced by B24 (C21). They still define the merged-bin criterion that BB F2 adopted.
- **If changed.** Prepare (merged bins) and the fits (legacy rule).

## C23 Scatter and covariance (Lau+25)

| Key | Value | Level |
|---|---|---|
| `scatter_covariance.enabled` | `true` | P |
| `scatter_covariance.fields` | `["P", "E"]` (pressure, electron density) | P |
| `scatter_covariance.shells` | `"b24_global_fixed"` (or `[x_low, x_high]` in R200c) | P |
| `scatter_covariance.mass_trend` | `["kllr", "bin_mean"]` | P |
| `scatter_covariance.kllr_width_dex` | `0.2` | P |
| `scatter_covariance.kllr_node_step_dex` | `0.01` | P |
| `scatter_covariance.weights` | `"unit"` (or `"stacking"`) | P |
| `scatter_covariance.empty_rule` | `"complete_case"` | P [locked] |
| `scatter_covariance.max_excluded_fraction` | `null` (or a number in [0, 1)) | P |
| `scatter_covariance.noise_correction` | `true` | P |
| `scatter_covariance.noise_cross_term` | absent, code default `true` | P |
| `scatter_covariance.min_haloes_per_dimension` | absent, code default `3.0` | P |
| `scatter_covariance.psd_floor_relative` | absent, code default `1e-6` | P |

- **Meaning.**
  - The covariance of ln P/P200 and ln n_e/n_ref across the fit shells, per (mass, redshift) bin, following Lau et al. 2025 (ApJ 980, 122, eq. 26-29).
  - The mean trend is removed with a kernel-localised linear regression on log M (`kllr`) or with the bin mean.
  - It is computed with and without the particle-noise correction.
  - Shells `b24_global_fixed` run from the B24 inner edge to the shared frozen cut, common to both fields.
  - METHOD.md eq. 18-20; `postrules.lau_covariance`.
- **Decided.**
  - User, 2026-11-25: per (M, z) bin, as in Lau 2025 (D16, "Added 2026-11-25 (second block)", row "Scatter"), plus the noise sums (same block, row "Per-shell particle-noise sums").
  - BB R1 implemented it. BB C1_lau_covariance_fix (2026-11-26) added the pressure-density cross-noise term, the positive-definiteness guard and the halo-count rule. BB RG2_cov_regen regenerated the stored covariance.
- **If changed.** Prepare level, or `runner/fullsnap_production_v2/regen_lau_covariance.py` (covariance only, in place, with backup), or the fast `stack_statistics` into a new file.

## C24 Profile fits downstream of the stacks

| Key | Value | Level |
|---|---|---|
| `pressure_fit_extent` | `"cut"` (or `"B32"`, or `"<x>R"` such as `"4R"`) | A |
| `electron_fit_extent` | `"cut"` | A |
| `objective` | `"scatter"` (or `"radial"`, `"volume"`) | A |
| `tolerance_percent` | `5.0` | A |
| `minimum_validation_haloes` | `10` | A |

- **Meaning.** These keys are not part of the stacking; they are listed so that the whole config is covered.
  - The fit stage fits the three-parameter B12 pressure or B16 electron shape (`physics.shape`) per bin to the trusted shells, up to the cut or to a fixed radius.
  - `scatter` weights each shell by 1 / (relative halo scatter)^2.
  - A fit is released when 4 held-out folds pass the 5 % gate and the bin holds >= 10 haloes (both N and N_eff).
- **Decided.**
  - "Minimum validation count is 10" (AGENTS).
  - The 5 % gate is provisional (config `_parameter_help.tolerance_percent`).
  - Fit choices are post-processing and were not decided before the launch (D16, "Added 2026-11-23", rows "Scope before launch" and "Fit floor").
- **If changed.** Fit stage only.

## C25 Operational settings

| Key | Value | Level |
|---|---|---|
| `output_root` | `/net/schelde/data2/nagainis/HalfDome_runtime/fullsnap_v2_schema5` (one `00SS/` directory per output) | O |
| `scratch_root` | `/data1/nagainis_fullsnap_v2_schema5` (must start with `/tmp`, `/scratch`, `/local`, `/var/tmp` or `/data1`) | O |
| `scratch_batch_GiB` | `4.25` (= 6,274 open-halo slots of 727,248 bytes) | O |
| `workers` | `1` (file tasks in parallel per run_campaign tree; 1 to 8) | O |
| `retain_file_checkpoints` | `true` (cleanup runs with `--verify-only`) | O |
| `gas_grid.retain_file_meshes` | `false` (per-file meshes deleted after the merge) | O |

- **Meaning.** These keys only set where and how the stages run; none is part of an identity. A new `output_root` starts a new tree.
- **Decided.**
  - User, 2026-11-25: "leaving that to you" (D16, "Added 2026-11-25 (second block)", row "Operational settings").
  - The values come from BB L0_launch_readiness, the launch plan (config `_parameter_help.workers`, `_parameter_help.scratch_batch_GiB`).
  - Checkpoints of complete outputs may be deleted later (D16, "Added 2026-11-30", row "Disk cleanup").
- **If changed.** No product value changes.

## C26 Documentation-only keys

| Key | Value | Level |
|---|---|---|
| `_comments` | list of notes | D |
| `_parameter_help` | one help text per key | D |

Other keys that the stage chain does not read are listed in their own sections: `pilot_redshifts` and
`snapshot_input_notes` (C01), `pool_sparse_tail` (C02, locked), the descriptive `mass_binning.*` keys (C16), and
`truncation_schemes`, `diagnostic_truncation_schemes` and `radii_fixed_across_snapshots` (C20).

---

## Counts

There are 26 sections. The shipped config has 92 leaf keys; each free map (`gas_grid.presets`, `pilot_redshifts`,
`snapshot_input_notes`, `_parameter_help`) and the `_comments` list counts as one key. With the 3 code-default keys of
C23 that makes 95 keys. Source: `tools/choices_catalog.py` applied to `runner/fullsnap_production_v2/config.json`, the
same rows `tools/show_choices.py --json` prints.

Each key falls into exactly one of these combinations:

| Combination | Keys | Meaning |
|---|---|---|
| E only | 10 | new extraction |
| E and G | 6 | new extraction and new grid (`schema_version`, `data_root`, `run`, `xray.band_*`) |
| G only | 6 | new gas grid only |
| B (with A or P) | 2 | rebuild the fitting-input basis (`fit_edges`, `radius_reference_file`) |
| P only | 24 | post-processing, prepare |
| P and A | 16 | post-processing, prepare and fits |
| A only | 9 | post-processing, fits |
| O | 7 | operational |
| D | 15 | documentation only |

12 keys are locked. In total, 16 keys need a new extraction (E), 12 enter the gas-grid identity (G, 6 of them shared
with E), and 51 are post-processing only (B, P or A). The sections without a config key (C03, C06, C11) and the code
parts of C10 and C15 are extraction-level code. The code constants of C16 and C20 act at the prepare level.
