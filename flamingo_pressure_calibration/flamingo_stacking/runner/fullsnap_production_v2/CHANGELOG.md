# CHANGELOG: fullsnap_production_v2

## Schema 3, 2026-11-18 (BB test H2_production_v2)

Copied from `../fullsnap_production/` on 2026-11-18. The original runner is unchanged: its code hashes belong to
the identities of all existing products. The three legacy modules are still imported read-only from
`../fullsnap_calibration/` (common.py, flamingo_io.py, catalogue_stage.py). Their sha256 values match the
production 0077 identity. Receipts:
`receipts/copied_from_fullsnap_production_20261118.sha256` and `receipts/legacy_imported_readonly_20261118.sha256`.

### Extraction (needs a fresh output root; new identity)
- `config.json`: `schema_version` 3, `log_mass_min` 11.7 (M200c >= 5e11 Msun; was 12.5). The A2-ii painted-competitor
  census `paint_mass_min_Msun` stays 6.6e12. Haloes below it are measured but never take gas from another halo.
  User decision 2026-11-18. Basis: BB F3 and G2.
- New `xray` block. The X-ray sums are sum L_X, sum L_X n_e and sum L_X T. They cover the hot phase (SFR <= 0, T >= 1e5 K) of
  the retained, not recently AGN-heated gas. They use one band, taken by name: ROSAT, 0.5-2.0 keV, the Braspenning+24 band, as in T14 and G2.
  They have the same (A2-ii side, binding class, 101 shells) axes as the production sums. They are stored as `xray_sums` in the file checkpoints
  and in `shell_sums.hdf5`, and cleanup_checkpoints checks that they are conserved. User decision 2026-11-16 (q-2).
- New module `xray_io.py`, a subclass of the legacy Snapshot. It reads `StarFormationRates` and the named
  `XrayLuminosities` column and converts them with the physical CGS factor. It refuses auxiliary-file links when reading from chunks.
- `pipeline.provenance()` is part of the extraction identity. It records the SOAP Code/git hash and header date,
  the full RecentlyHeatedGasFilter (the AGN heating window), the membership source (resolved directory, file sizes and mtimes),
  the particle source and SWIFT code attributes, the X-ray band metadata and the library versions. This is the T12a finding.
- A file task reads each cell once, in read order. A halo gets a zeroed scratch slot at its first cell and is written and released after its
  last cell in the file. On 0077 that means about 3,000 open haloes of about 46,000 per file, or 2 GB. Passes over halo subsets happen only if the open set exceeds
  `scratch_batch_GiB` (default 6). The chunk cache is 64 MiB (it was 16 MiB, smaller than the 24 MiB Coordinates and XrayLuminosities chunks).
  Per-halo cell order is unchanged, so every value is unchanged: the H2 gate found the run-1 (batched) and run-2 (slot) checkpoints bitwise equal.
  `/data1` is accepted as node-local scratch.
- `prepare_inputs.read_rows` reads row subsets in contiguous blocks instead of h5py point selection (same values; much faster).
- `central_selection()` and `painted_mask()` are factored out for tests. The selection logic is unchanged apart from the floor.

### Post-processing options (prepare/postprocess; no particle reread)
- `postrules.py` (new) holds three rules:
  - the adaptive merged top bin. It is the F2 `adaptive_merged` rule: from the top edge down, the narrowest width in 0.2-1.0 dex
    whose 64-block jackknife error of the unit-weight P/a2ii and E/a2ii stacks is < 1 % in the tSZ band and over the
    fit range. Unit weights; stack mass = node = mean log M. User adoption 2026-11-18. Basis: F2 recommended_binning, G1.
  - the Braspenning+24 inner edge. At most 16 % of the haloes may have an empty shell, in every shell from the edge to the last shell inside the cut. User decision 2026-11-16.
  - helpers to compute these rules from linear block x 0.05-dex sums.
- `truncation.measure(..., rule)`. `config.b32_crossing_rule = 'first'` (D1 2026-11-12, T9). Both crossings are recorded,
  and the frozen fixed radii are never replaced.
- `prepare_inputs.rule_products()` writes `mass_binning` and `fit_bins` into `radius_comparison.json`. For each fit bin and field
  it records the first and last crossing and the B24 edge, both for the shared fixed cut and for the bin's own measured cut.
- `postprocess.trusted_mask()` applies the B24 rule by default (`inner_edge_rule`). With `mass_binning.use_for_fits`, fits use the
  prepared bins. A merged bin's `per_mass_bin` cut is the frozen radius of the reference bin that holds its node.

### Tests
- `test_contract.py` covers:
  - the X-ray accumulation against a particle-loop brute force, with production sums unchanged;
  - the 5e11 selection and the unchanged competitor census;
  - first versus last crossing;
  - the B24 edge and mask;
  - the merged-bin rule against a brute-force jackknife (synthetic);
  - the maas-only `MaasReproduction` class, which reproduces F2 recommended_binning (11/11 outputs), the F4 B24 edges (36/36),
    the T9 first crossings and the G1 cuts and B24 edges (94/94, max relative difference 7.8e-15). Source: BB tests/H2_production_v2/out/maas_reproduction.json.

## H3 review fixes, 2026-11-18 (BB test H3_v2_review)

- `pipeline.extract_file` (3 lines after the pass loop header): the release position of each halo is recomputed on
  the pass's own cell list (`pass_cells`). Reason: `_plan_passes` returns last-cell positions in the FULL file order,
  but the loop index `i` runs over `pass_cells`, which in a multi-pass file holds only the cells of that pass's
  haloes. With the old line every multi-pass file task stopped with 'Haloes left open after their last cell'
  (or popped an empty free-slot list); it never wrote wrong values (the guards caught it). A single pass has
  `pass_cells` equal to the full read order (stable lexsort of the same cells), so its positions and values are
  unchanged. Multi-pass happens only when a file's peak open-halo count exceeds `scratch_batch_GiB` / 0.66 MB
  (9,699 slots at 6 GiB). Measured peaks over all 64 files (BB H3 out/h3_probe_open.json): 4,860 at z = 0 (median 2,751; the
  'about 3,000' above came from 4 files), 5,964 at z = 0.5, 5,406 at z = 1, 4,495 at z = 2, i.e. L1 stays one pass at the
  default (margin 1.6-2.2x, up to 4.0 GB scratch per task), but a smaller `scratch_batch_GiB` or L2p8-sized files reach
  the multi-pass branch. pipeline.py sha256 20e1f31e... -> 56bc2dcc...,
  so the extraction identity changes; no product was made with the old code except the H2 gate (deleted).
- `test_contract.py`: new `SchemaThree.test_extract_file_multi_pass_equals_single_pass` runs `extract_file` on a
  synthetic six-cell file at three slot capacities (one pass, capacity 2, capacity 1) and requires bit-identical
  `sums`, `xray_sums`, `hsml_hist`. It fails on the H2 code and passes on the fixed code
  (BB tests/H3_v2_review/logs/local_newtest_on_H2_code.log, logs/local_contract_fixed.log).
- maas gate of the fixed code (BB tests/H3_v2_review/out/h3_checks.json): 0077 file 17 in one pass and in 18 passes
  (`scratch_batch_GiB` 0.5, capacity 808) give bit-identical products; the halo parts >= 10^12.5 are bit-identical to production.
- `README.md` run plan: the campaign command needs a preflight, a catalogue and one inspected gate file task for EVERY
  snapshot (run_campaign refuses a snapshot without `preflight.json` and without a gate receipt); the old plan did this
  for 0077 only and would have stopped at 0074.

## Total-gas grid, 2026-11-19 (BB test J2_v2_gas_grid; user approval 2026-11-19)

Adds a total-gas Compton-y and sigma_T N_e grid per snapshot for the later halo x total-gas cross spectrum (2-halo amplitude
A_2h^FT and projected estimator D2) without another particle pass. No existing output changes: `pipeline.py`, `physics.py`,
`xray_io.py`, `postprocess.py` and the legacy modules are byte-identical to the H3 final receipt, and the halo identity keys do not include
the new block (test `test_halo_identity_ignores_gas_grid_block`).
- `gas_grid.py` (new): per chunk file, every gas particle is read once and deposited with interlaced CIC on N = 128 meshes,
  fold factors 1, 4, 16, 64, 256 for L1 (as BC step 1) and 1, ..., 1024 for L2p8 (box 2800 cMpc; k 0.0022-147 cMpc^-1).
  Axes (selection not_recent_AGN / recent_AGN, field y_Mpc2 / sigmaT_Ne_Mpc2, fold, interlace, N, N, N), float64.
  The production deposit is a sequential numba kernel in the BC step-1 operation order (`deposit`); an independent numpy
  version (`deposit_reference`) is kept for tests. `merge` adds the file meshes in file order to a zero float64 mesh, checks
  sum conservation (1e-12) and the particle count, writes `gas_grid.hdf5` + `gas_grid_verification.json`, and (with
  `retain_file_meshes` false, the default) then deletes the per-file meshes, marking each receipt before the unlink.
- `config.json`: block `gas_grid` (presets by box side, selections, fields, block_particles, gzip_level, conservation_rtol,
  retain_file_meshes) and `_parameter_help.gas_grid`. The grid has its own identity (`gas_grid.grid_identity`).
- `run_campaign.py`: stages `grid` and `grid_merge` after the halo `merge`, with their own skip test (verification identity and
  merged sha256) and a disk admission of (n_files + 1) x the raw mesh size.
- `test_gas_grid.py` (new, 14 tests): deposit vs a per-particle Python loop with periodic wrap, positions outside [0, L) and
  folding; numba vs numpy; sum conservation; interlacing as a half-cell shift and the Fourier phase convention; merge
  additivity and order; file task + merge end to end on a fake two-file snapshot (selections, counts, resume, only the grid
  files are added, existing halo files unchanged); retain=false deletion; a crash between receipt mark and unlink; conservation
  failure stops the task; the plan adds the grid stages; halo code hashes equal H3 final; halo identity ignores the block.
- maas gate (0077 files 17, 18, fresh root; BB tests/J2_v2_gas_grid/out/j2_checks.json): halo parts >= 10^12.5 bitwise equal
  to production and to the H3 content hashes; mesh totals vs brute-force particle sums <= 1.25e-15; file-17 scalars equal BC
  step-1 `files/file_017.json` (kept rel <= 1.5e-15, heated count 796); 20,165 / 24,376 fold-1 nodes reached only by file-17 gas
  equal the step-1 full-snapshot mesh exactly; 2-file merge bitwise; rerun bitwise; 445.7 CPU s and 1.01 GiB per file task.

## J2c review, 2026-11-19 (BB test J2c_review)

- `README.md` only: reading notes under "Total-gas grid" (unnormalised sinc, signed m and phase sign, header box side,
  comoving k vs physical node units, measured fold agreement, no sum of w^2 for auto-spectrum shot noise). No code,
  config or value changed; `gas_grid.py` and the grid identity are unchanged.

## Inner split of the central storage sphere, 2026-11-23/24 (BB test K4_inner_split)

User 2026-11-23 (`DECISIONS_20261116.md`, "Added 2026-11-23"): "ok, split more if there are particles in such small
radii shells even". Extraction choice: needs a fresh output root (new identity); no product exists with the old grid
except gate roots.
- `config.json`: `storage_edges` 102 -> 115 boundaries (101 -> 114 shells). The old shell [0, 0.025) is split at
  e_k = 0.025 / q^k, k = 1..13, with q = fit_edges[2] / fit_edges[1] = 10^0.0693061 (the 35-shell fit grid's log step), so the
  inner edges run from 0.02131 down to 0.003140 R200c; [0, 0.003140) stays one central sphere. Every old edge is kept: the
  35 fit, 67 cut and fixed-cut grids remain exact rebinnings and `fit_edges` is unchanged (an inward extension of the fit grid is a
  later post-processing choice that the stored shells now allow).
  `_parameter_help.storage_edges` states the rule; `_parameter_help.scratch_batch_GiB` the new 0.75 MB per open halo; one `_comments` line.
- Rule (K4 RESULTS.json `rule`): measured on L1_m9 z = 0, 0.5, 1, 2 (z = 3 has no full particles on maas) in 11 mass bins
  10^11.7-10^14 (<= 300 haloes each, file 17) plus all sampled haloes >= 10^14 and the 50 most massive haloes per redshift,
  with the v2 B24 particle selection (A2-ii kept, not recently AGN-heated, all binding classes). Shells are added inward
  while in at least one (z, bin) with >= 10 haloes the median halo has >= 1 particle in the shell (13 shells; carried at the end by the 50
  most massive haloes at z = 0). The stricter Braspenning+24 reading (<= 16 % of haloes empty) would stop at 0.00697
  (8 shells). Doubling the step would give 7 shells to 0.00268; the fit-grid step was kept so the fit grid can later be extended exactly.
- No code change: every module already reads the grid from `storage_edges` (storage shell 0 is only ever reached
  through fit shell 0, which the B24 rule never trusts, `kmin` = 1). The identity records `storage_edges`, so it changes; `schema_version`
  stays 3 (same axes, longer shell axis; the merged `shell_sums.hdf5` stores its `edges`).
- `test_contract.py`: new class `InnerSplit` (3 tests). The old grid recovered from the new one hashes to the pre-K4 grid
  (sha256 of float64 bytes d4dbbf89...). The inner edges are the fit-grid step. `accumulate`/`accumulate_xray`:
  the inner shells sum to the old sphere (rtol 1e-12) and every outer shell is bitwise unchanged, histograms exact. Fit, cut and fixed-cut
  rebinning, coarsened histograms and fixed-cut integrals are unchanged. Laptop 51 tests OK (3 maas-only skipped);
  maas 33 + 4 + 14 OK, none skipped (BB K4 out/k4_contract_tests.json).
- maas gate, 0077 chunk file 17, old and new config in fresh roots (BB K4 out/gate_checks.json, passed). Same 46,479 rows. Sums, X-ray
  sums and histograms of every shell outside 0.025 are bitwise equal. The new inner shells sum to the old sphere: maximum relative difference
  5.6e-16 (sums), 6.9e-16 (X-ray), histograms exact. make_basis on 3,915 rows: storage columns outside 0.025 bitwise, halo arrays
  and smoothing medians bitwise. Rebinned to 35 fit / 67 cut shells: P <= 5.3e-14 / 1.6e-13, E <= 7.1e-15 / 1.3e-14, counts exact as direct
  sums. These rebinned fitting inputs are not bitwise, because `physics.rebin_density` differences cumulative sums.
  Cost: process CPU 856.7 -> 885.0 s (+3.3 %), peak RSS 3.14 -> 3.38 GiB (+7.5 %),
  checkpoint 253.3 -> 259.6 MB (+2.5 %), scratch per open halo 0.66 -> 0.75 MB (single pass kept: capacity 8,593 at 6 GiB vs
  measured L1 peak 5,964). Independent K4 particle counts equal the production-path counts in the new inner shells for 3,065
  haloes (BB K4 out/k4_verify.json V5).

## Schema 4, 2026-11-24 (BB test V1_v2_xray_grid_update)

User 2026-11-24 (`DECISIONS_20261116.md`, "Added 2026-11-24"): "x-ray weighting: Yes, it is completely different, but save
it anyways." and "Why do you want to include recently heated AGN gas? In the literature it is excluded." Extraction and
grid choice: needs a fresh output root (new identities; config `output_root` is now `.../fullsnap_v2_schema4`). No product
exists with schema 4 except the V1 gate roots. Folder: `../overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/V1_v2_xray_grid_update/`
(`RESULTS.json`, `NOTES.txt`, `out/gate_checks.json`, `out/v1_cost.json`, `out/v1_contract_tests.json`).

Symbols: i = gas particle of a halo's extraction sphere in the hot X-ray phase (SFR_i <= 0, T_i >= 1e5 K) of the retained,
not recently AGN-heated gas; L_i = ROSAT 0.5-2 keV luminosity [erg/s]; n_e,i = electron number density [physical Mpc^-3];
T_i = temperature [K]; k_B = 1.380649e-23 J/K. Sums run over i in one (A2-ii side, binding class, storage shell) cell.

### Extraction
- `pipeline.py`: `XRAY_QUANTITIES` gains `LX_ne_T_erg_s_K_per_Mpc3` = sum L_i n_e,i T_i [erg/s Mpc^-3 K], computed as
  (L_i n_e,i) T_i; `xray_sums` is now (n, 2, 3, 1, 4, 114). The X-ray-weighted electron pressure per cell is exact:
  P_X = k_B sum(L n_e T) / sum(L) [J per physical Mpc^3], which differs from k_B n_X T_X (n_X = sum L n_e / sum L,
  T_X = sum L T / sum L) when n_e and T are correlated in the cell. The first three sums are computed as before (each bincount
  is independent), so they are bitwise unchanged. Schema-4 checks in `load_config`; merged `xray_units` attribute states P_X.
  The preflight `storage_note` now says "four X-ray-weighted quantities" (V1c review). sha256 56bc2dcc... (K4) -> cbfb9317...
  (gated code) -> b9a9e2e4... (note string only: the syntax trees are equal except that one string constant,
  V1 `code/v1_ast_identity.py`, `out/v1_contract_tests.json:ast_identity`). The extraction identity changes with the hash.
- `config.json`: `schema_version` 4, `xray.quantities` with the fourth sum, `output_root`/`scratch_root` `*_schema4`, one
  `_comments` line. `_parameter_help.scratch_batch_GiB`: 755,136 bytes per open halo (was 749,664), 8,531 slots at 6 GiB
  (was 8,593); measured L1 peak 5,964 open haloes (BB H3), so one pass is kept.

### Gas grid
- `gas_grid.py`: `SELECTIONS = ['not_recent_AGN']`. Recently AGN-heated particles are still read (the flag needs their
  temperature and last AGN scale factor) and counted (`excluded_recent_AGN_count`; deposited + excluded = header count), never
  deposited. Mesh axes (1 selection, 2 fields, folds, 2 interlace, N^3); `mesh[0]` is read as before. sha256 8c514d1c... -> 2ca8f21b....
  The grid is therefore not all gas.
- `config.json`: `gas_grid.selections` = ["not_recent_AGN"]; `_parameter_help.gas_grid`: the raw float64 mesh halves
  (671,088,640 -> 335,544,320 bytes) but the compressed file mesh shrinks only 0.8 % (216,852,228 -> 215,097,791 bytes, file 17),
  because the dropped recently heated mesh was nearly empty; "total-gas" wording replaced.
- `run_campaign.py`: the grid disk admission uses len(gas_grid.SELECTIONS) x len(gas_grid.FIELDS) instead of a fixed 2 x 2
  (V1c review): (n_files + 1) x raw mesh + 5 GiB = 25.3 GiB for L1 (was 45.6) and 365.4 GiB for L2p8 (was 725.8).

### Tests and README
- `test_contract.py`: class `SchemaFour` (config/axes; sum L n_e T against a per-particle brute force and the exact P_X;
  the first three X-ray sums bitwise equal to a frozen schema-3 copy of `accumulate_xray`); shape updates.
- `test_gas_grid.py`: one-selection tests, `test_heated_gas_is_never_deposited` (changing heated particles' weights leaves
  every mesh bitwise unchanged), pinned pipeline.py hash = b9a9e2e4....
- `README.md`: section "Schema 4"; "total-gas" / "every gas particle" wording -> not recently AGN-heated gas; L2p8 grid
  admission 365 GiB.

### Gate (maas, 0077 chunk file 17, old and new runner in fresh roots; V1 `out/gate_checks.json`, passed)
- (A) 46,479 rows; sums, histograms and the first three X-ray sums bitwise equal (0 rows differ); identity changed.
- (B) 60 haloes 10^11.73-10^14.30, independent reader and np.add.at brute force: worst relative difference 4.8e-15 for
  sum L n_e T (tolerance 1e-12), 7.7e-15 for the first three, 8.9e-15 for the six sums; zero patterns equal, histograms exact.
- (C) Grid file 17: the not_recent_AGN mesh bitwise equal to the J2 mesh; 82,409,242 deposited, 796 excluded; mesh totals vs
  own-reader particle sums <= 9.5e-16.
- (D) 2-file merge (files 17, 18) bitwise the file-order sum; conservation 1.1e-15; 1,558 excluded; retain=false deletion; halo
  products untouched.
- (E) Cost of file 17: process CPU 890.0 -> 881.8 s (difference below run-to-run noise), RSS 3.43 -> 3.44 GiB, checkpoint
  259,557,709 -> 281,068,129 bytes (+8.3 %; xray_sums 67.2 -> 88.7 MB). Grid file task 427 -> 431 CPU s, RSS 1.01 -> 0.95 GiB.

### Cost per output (V1 `out/v1_cost.json:extrapolation`, `out/v1_cost_micro2.json`)
- Fourth X-ray sum: + 1.36 GB checkpoints and + 1.18 GB `shell_sums.hdf5` per L1 output (+8.3 % / +8.8 %); + 29.7 GB and
  + 25.8 GB per L2p8 output. CPU at most 0.02-0.22 h per L1 (<= 1.5 % of 14.6 h) and 0.4-4.8 h per L2p8 (upper bound:
  every retained halo-particle pair priced at the micro-benchmark cost).
- Hot-phase volume sums (count, y, N_e over the hot X-ray phase; would make hot-phase volume-weighted profiles possible,
  BB P1 "E_hot_volume: NOT RECOVERABLE from v2"): priced, NOT added. Proxy storage + 2.25 GB checkpoints, + 1.95 GB shell_sums
  per L1 (+13.7 % / +14.6 %), + 49 GB / + 43 GB per L2p8; CPU <= 0.06 h per L1 and <= 1.4 h per L2p8; scratch 771,552 bytes
  per open halo (8,349 slots at 6 GiB).

## Inner split by the Braspenning+24 16 % rule, 2026-11-24 UTC (BB test T1_inner16)

User 2026-11-25 (`DECISIONS_20261116.md`, "Added 2026-11-25"): "If there is no difference between 16% rule and the 1 inner
shell rule for the overall profiles and the conequent fits, work with the 16% rule." T1 found no difference, so the split of
[0, 0.025) follows the 16 % rule. Extraction choice: new extraction identity (the identity records `storage_edges`);
`schema_version` stays 4 and `output_root`/`scratch_root` are unchanged (no schema-4 campaign product exists; the gate roots are
T1's own). Folder: `../overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/T1_inner16/` (`RESULTS.json`, `NOTES.txt`,
`out/t1_compare.json`, `out/gate_checks.json`, `out/t1_verify.json`, `out/t1_contract_tests.json`).

- `config.json`: `storage_edges` 115 -> 110 boundaries (114 -> 109 shells). Removed: the five K4 edges 0.025/q^k, k = 9..13
  (0.003140, 0.003684, 0.004321, 0.005069, 0.005945 R200c), q = fit_edges[2]/fit_edges[1] = 10^0.0693060. Inner edges are
  now 0.025/q^k, k = 1..8, down to 0.006974 R200c; [0, 0.006974) is one central sphere. Every edge >= 0.006974 is kept, so
  the 35 fit, 67 cut and fixed-cut grids are unchanged exact rebinnings and `fit_edges` is unchanged.
  `_parameter_help.storage_edges` states the rule and the T1 result; `_parameter_help.scratch_batch_GiB` 722,016 bytes per open
  halo (6,624 bytes per storage shell), 8,922 slots at 6 GiB; one `_comments` line. No code module changed.
- Comparison (T1 `out/t1_compare.json`; P1 per-halo sums out to 2 R200c for groups 10^12.9-13.1, 10^13.4-13.6 and clusters at
  z = 0, 0.5, 1, 2, and K4 per-halo sums inside 0.025 for 13 mass classes per redshift): every stored shell outside 0.006974 is
  bitwise identical, per halo and stacked (pressure, electron density, the X-ray sums); the stacked central sphere equals the
  volume-weighted merge of the six 13-shell cells to <= 4.8e-16; integrated Y and N_e inside 0.025, 0.1, R500c and R200c agree
  to <= 4.4e-16 per halo. `postprocess.fit_bin` on 48 stacks (P/E, global_fixed and per_mass_bin cuts): parameters agree to
  <= 1.6e-7 relative (often bitwise); masks, acceptance and pass/fail identical; held-out scores <= 1.2e-6 percentage points
  (wording corrected 2026-11-25 by BB V3_w2_wording from BB T1_inner16c_check `out/c1_check.json` D1_fits_p1, D2_fits_gate:
  T1's own 48 fits happened to be bitwise, but the cumulative-sum rebinning carries the rounding of the merged inner cells
  into every fit shell, so bitwise equality is input-specific). B24 edges on the 35-shell grid
  (kmin 1 and 0) and on an extended grid with every inner storage edge (kmin 1) are identical on both splits.
- `test_contract.py`: `N_INNER_EDGES` = 8 (was `K4_N_INNER_EDGES` = 13), 110 edges asserted, innermost edge 0.006974;
  new test `InnerSplit.test_k4_13_shell_grid_merges_onto_t1_grid`: the K4 grid (T1 grid + `K4_EXTRA_EDGES`) hashes to the pre-T1
  grid (sha256 of float64 bytes 514a0bab...); accumulate/accumulate_xray on the K4 grid merge onto the T1 central sphere
  (rtol 1e-12, histograms exact) with every other shell bitwise; fit and cut rebinning and coarsened histograms unchanged. The
  new tests fail on the pre-T1 config (negative control, 2 of 4 InnerSplit tests).
- maas gate, 0077 chunk file 17, pre-T1 config vs T1 config in fresh roots (T1 `out/gate_checks.json`, passed): same 46,479 rows
  and catalogue; sums, all four X-ray sums and histograms of every shell outside 0.006974 bitwise; merged inner sphere vs the
  13-shell sums: 5.3e-16 (sums), 2.5e-16 (X-ray; per quantity 2.0e-16, 2.4e-16, 2.2e-16, 2.5e-16), histograms exact.
  make_basis on a row subset: storage columns outside 0.006974, halo arrays and smoothing medians bitwise; 35/67-shell
  rebinning <= 6.4e-15 / 1.4e-14 (P, E), counts exact as direct sums. fit_bin on the two bases (0.2-dex bins with >= 10 subset haloes, P/E, both
  fixed cuts): 19 fits whose parameters agree to <= 1.6e-7 relative (often bitwise; bitwise on this row subset), with
  masks, acceptance and pass/fail identical and held-out scores <= 1.2e-6 percentage points (3.1e-7 on this subset); the
  21 other attempts fail with identical messages on both. Cost: process CPU 871.9 -> 885.8 s (+1.6 %, run-to-run noise:
  114-shell extractions of file 17 took 871.9-890.0 s, namely T1 old 871.9, V1 new 881.8, K4 new 885.0, V1 old 890.0;
  K4's 856.7 s was its 101-shell run; BB T1_inner16c_check), peak RSS 3.40 -> 3.30 GiB, compressed checkpoint -0.6 %,
  scratch 755,136 -> 722,016 bytes per open halo.

## Sums of squared weights in the gas grid, 2026-11-25 (BB test V3_w2_wording; user "Ok, add it")

User 2026-11-25 (`DECISIONS_20261116.md`, "Added 2026-11-25"): per-file sums of w^2 per gas-grid field for the gas
auto-spectrum shot noise. Symbols: p = deposited (not recently AGN-heated) gas particle of a chunk file; field a = 0
`y_Mpc2` (w_a,p = Y_p, ComptonYParameters) or a = 1 `sigmaT_Ne_Mpc2` (w_a,p = sigma_T N_e,p = sigma_T n_e,p m_p / rho_p),
both physical Mpc^2; S2_a = sum_p w_a,p^2 [physical Mpc^4].
- `gas_grid.py`: each file task stores `particle_sums_w2` (1, 2) = S2_a (per buffered block of `block_particles` a numpy
  sum of w^2, then math.fsum over the blocks, as `particle_sums`) in the file HDF5 and in the file receipt JSON (kept when
  the file mesh is deleted). The merge stores the per-file values `particle_sums_w2` (n, 1, 2) and `particle_sums_w2_total`
  (1, 2), their sum added to a zero float64 array in file order 0, 1, ..., n-1 (as the meshes);
  `gas_grid_verification.json` records the total and `particle_sums_w2_file_order_vs_fsum_max_rel`, which must be
  < `conservation_rtol` for `passed`. `grid_convention` gains the entry `shot_noise`. The deposit, every mesh and every
  pre-V3 dataset are unchanged. The grid identity is new (gas_grid.py sha256 2ca8f21b... -> a650a31a...); `pipeline.py`
  (b9a9e2e4...) and the halo extraction identity are unchanged.
- Shot-noise term (module docstring, README "Sums of squared weights and the auto-spectrum shot noise", config help): for
  the estimator P_aa(k) = |delta_a(k)|^2 / L^3 and a Poisson particle set, N_a(k) = A_F(k) S2_a / L^3 with
  A_F(k) = sum over integer n with even n_x + n_y + n_z of W(k + 2 pi n / H_F)^2 / W(k)^2, W(k) = prod_i sinc^2(k_i H_F / 2),
  H_F = L / (F N) (L box side, N mesh points per side, F fold factor). Not stored: sum_p Y_p sigma_T N_e,p (the y x N_e
  cross-spectrum shot noise); a separate user decision.
- `test_gas_grid.py` (17 tests): new `test_sum_w2_three_files_merge_is_file_order_sum` and
  `test_shot_noise_term_of_auto_spectrum`; `test_file_tasks_merge_end_to_end_and_nothing_else_changes` checks the sums of
  w^2 against brute force and the pinned digest `PRE_V3_GRID_DIGEST` (3d245aa5...) of every pre-V3 output;
  `test_heated_gas_is_never_deposited` also covers the sums of w^2. Negative control: on the old runner the new file fails
  exactly these 3 tests that read `particle_sums_w2`.
- `config.json`: `_parameter_help.gas_grid` (sums of w^2 and the shot-noise term) and a `_comments` entry; no parameter changed.
- Wording corrections from BB T1_inner16c_check (documentation only): fit agreement "bitwise identical parameters" ->
  "parameters agree to <= 1.6e-7 relative (often bitwise); masks, acceptance and pass/fail identical; held-out scores
  <= 1.2e-6 percentage points" (README T1 section, the T1 entry above, `_parameter_help.storage_edges`); the stale shell
  count in `_parameter_help.xray` and in the README X-ray row (114 -> 109 since BB T1, 114 in K4/V1); the CPU-noise source
  (871.9-890.0 s measured for 114-shell extractions of file 17: T1 old, V1 new, K4 new, V1 old; K4's 856.7 s was its 101-shell run).
- maas gate (BB V3 `out/gate_checks.json`, passed; 0077 files 17, 18, fresh roots): (A) file 17 old vs new: 41,943,040 mesh
  elements, particle sums, counts, excluded count and mesh sums bitwise; (B) stored S2 vs an independent h5py reader
  <= 2.1e-16 relative (files 17, 18); (C) 2-file merge: per-file and total sums of w^2 bitwise the file values and their
  file-order sum, mesh bitwise, conservation 1.1e-15; (D) file-17 CPU 420.6 -> 421.6 s, RSS 0.953 -> 0.951 GiB, +272 bytes
  compressed; (E) synthetic Poisson particles: mean P_aa / N_a = 0.978-1.034 (within 1.7 standard errors of 1, 3 seeds x
  folds 1, 4). Runner tests: maas 58 ran, 0 skipped, all OK; laptop 58 ran, all OK, 3 maas-only tests skipped by design.
  Receipt `receipts/runner_v3_w2_20261125T101426Z.sha256`.

## Post-processing options: weights, medians, scatter/covariance, 2026-11-25 (BB test R1_postprocessing_weights_median_scatter)

User 2026-11-25 (`DECISIONS_20261116.md`, "Added 2026-11-25 (second block)"): "It seems fine to to put the weights in the
runner"; "If most of the fits has been done with the median (including B12), then I also have to use median" (BB Q1: they
were not; B12 fitted a Y-weighted linear mean; median option added, not adopted); "Make sure that the scatter can be computed
with the existing outputs ... a covariance will be needed for each bin - M and z ... Erwin Lau 2025" (BB Q1: every input is
stored; the product is added to post-processing).

### Extraction
- Unchanged. `pipeline.py`, `gas_grid.py`, `physics.py`, `xray_io.py` and every extraction and grid identity are byte-identical
  to the V3 receipt. No re-gate needed (BB Q1: no quantity must be stored at extraction; the per-shell halo sums of w^2 stay an
  optional, unrequested schema-5 item). `physics.py` is part of the extraction identity, so the new numerics are in `postrules.py`.

### Post-processing (with the defaults every archived value is reproduced exactly)
(Wording corrected by BB RUNc_check / S5_schema5; it said "bitwise": the files are not bitwise identical, because new keys,
the `weights/` group of `fitting_inputs.hdf5`, whose sha256 therefore changes, and `stack_statistics.hdf5` are added.)
- `postrules.py`: section 4-6: `stacking_options`, `covariance_options`, `mass_flat_weights` (BB S2 histogram estimator: 0.025-dex
  sub-bins merged from the top into >= 10-halo groups, unit weights below 20 haloes, sum w = N), `bin_weights` (unit = catalogue
  weights unchanged), `neff`, `sort_columns`, `weighted_quantiles` (weighted median with the mid-point rule, inverted-CDF
  quantiles, optional positive-only), `stack_estimates`, `stack_target`, `stack_with_errors` (64-block jackknife and halo
  bootstrap, weights recomputed per replicate), `kllr_trend` (Gaussian-kernel local linear regression on log10 M200c, node grid
  + linear interpolation), `weighted_covariance`, `covariance_shells`, `lau_covariance` (Lau+25 eq. 26: joint [ln P, ln n_e]
  covariance on the trusted fit shells, KLLR or bin-mean trend, complete-case empty rule, jackknife errors, shot-noise diagnostic).
- `prepare_inputs.py`: `weight_columns` writes `weights/reference_0p2/` and `weights/adaptive_merged/` (`mass_flat_hist`,
  `bin_index`) into `fitting_inputs.hdf5`; `measurements`, `save_views` and `rule_products` use `stacking.weights` (unit = the old
  code path; bins stay fixed by the unit-weight merging rule; masks/counts unweighted; `rule_products` adds `stacking_weights`,
  `n_eff`, `node_stack`); `stack_products` writes `stack_statistics.hdf5`; `radius_comparison.json` gains `stacking`
  (options, fit binning, weight-column summaries, fold rule, covariance options, product sha256 and per-bin summary);
  `json_safe` writes non-finite floats as null (pre-existing failure: an empty merged-bin criterion band gave NaN and stopped
  `prepare` in `write_json`).
- `postprocess.py`: `fit_bin` uses `stacking.statistic` (mean / median / median_nonzero; fit target and held-out truth; median
  fit-shell truths are medians of per-halo fit-shell values) and `stacking.weights` (recomputed on every subset); the gate needs
  min(N, N_eff) >= `minimum_validation_haloes`; records gain `statistic`, `stacking_weights`, `n_eff`, `n_eff_over_n`, `stack35`,
  and per fold `n_eff_train`, `n_eff_test`, `heldout_noise_RMS_percent` (`heldout_noise`); `fit_bins` takes the weighted node
  (`node_stack`) for the per_mass_bin home bin; `analyse` refuses a weights option different from the prepared one;
  products record `stacking`.
- `config.json`: new blocks `stacking` and `scatter_covariance` with `_parameter_help` entries; every other key unchanged.

### Tests
- `test_contract.py`: new class `StackingR1` (9 synthetic tests with known answers) and helper `r1_synthetic_snapshot`.
- `test_gas_grid.py`: `H3_FINAL` keeps the extraction-code hashes; the R1 post-processing hashes are pinned in `R1_POSTPROCESSING`
  (H3/V3 values postprocess 781a91ca..., postrules 8b254328..., prepare_inputs 7985dcb3...).
- maas: 67 ran, 0 skipped, all OK; laptop: 67 ran, 3 maas-only skipped by design, all OK; negative control: `StackingR1` on the
  old runner fails all 9 (BB R1 `out/r1_tests_maas.json`, `out/r1_tests_local_final.json`).
- Baseline pin (BB R1 `code/r1_pin.py`, `out/pin_laptop.json`, `out/pin_maas.json`): old (V3 receipt) and new runner with default
  options on one synthetic root: 195,418 JSON values identical, 48/48 fitting_inputs datasets bitwise, new datasets only under
  `weights/`. Real data (0077 file-17 demo, `verify/r1_verify.py` V7): the old runner reproduces the new unit/mean measurements,
  fit bins and fits (52,102 values).
- Demo and independent verification: BB R1 `RESULTS.json` (`out/r1_demo.json`, `out/r1_verify.json`, figures `*_v4`).
- Receipt `receipts/runner_r1_postproc_20261125T113707Z.sha256`.

## Schema 5, 2026-11-25 (BB test S5_schema5)

User 2026-11-25 (`DECISIONS_20261116.md`, "Added 2026-11-25 (second block)"): row "X-ray sums" ("Save only one per shell,
which will be the most general solution for X-ray observational comparison" + "I need the density and pressure, as that is
the focus. Temperature is not needed in this case, nor luminosity alone"), row "Per-shell particle-noise sums" ("Add
per-shell sum w^2 (Recommended)"; bundled into one schema change and one gate), row "Operational settings" ("leaving that
to you for now"). Also the cheap recommended fixes of BB RUNc_check.

### Extraction (needs a fresh output root; new extraction and grid identities)
- `config.json`: `schema_version` 5; `xray.quantities` = [LX_erg_s, LX_ne_erg_s_per_Mpc3, LX_ne_T_erg_s_K_per_Mpc3]
  (sum L_X T dropped); new block `noise_sums` (quantities S2_y_Mpc4, S2_electrons; part of the extraction identity);
  `output_root` .../fullsnap_v2_schema5, `scratch_root` /data1/nagainis_fullsnap_v2_schema5, `scratch_batch_GiB` 4.25.
- `pipeline.py`: `XRAY_QUANTITIES` without sum L_X T (`accumulate_xray` keeps the unchanged statements for the three kept
  sums, so they are bitwise the schema-4 columns 0, 1, 3); `NOISE_QUANTITIES`, `NOISE_AXES`, `NOISE_UNITS`;
  `accumulate(..., noise=True)` adds two bincounts of y_p^2 and N_e,p^2 with the same cell code as the production sums
  (the six sums and histograms come from the unchanged statements); `extract_file` keeps a noise scratch slot per open
  halo and writes `noise_sums` (n, 2, 3, 1, 2, nb) into the checkpoint; `merge` writes the file-order sum to
  `shell_sums.hdf5` with attributes `noise_quantities`, `noise_axes`, `noise_units`; `load_config` requires schema 5, the
  three X-ray quantities and the noise block; `identity` hashes the `noise_sums` key; preflight sizes include the noise sums.
- `cleanup_checkpoints.py`: the conservation check also covers `noise_sums` (`max_relative_noise_sum_difference`).
- gas grid: `gas_grid.py` unchanged; its identity changes through `schema_version` only; mesh values unchanged.

### Post-processing
- `prepare_inputs.make_basis`: `noise_var/P/a2ii`, `noise_var/E/a2ii` = S2 / D^2 on the storage shells (S2 over the kept
  side, all binding classes; D the profile denominator); `prepare` refuses fitting inputs without `noise_var`.
- `postrules.py` section 7: `rebin_noise_var` (exact V^2-weighted coarsening), `noise_covariance` (delta-method noise
  diagonal N_i of the weighted covariance; derivation in its docstring), `_intrinsic`; `lau_covariance(noise_var=...)`
  stores `noise_diag`, `noise_share`, `C_intrinsic`, `corr_intrinsic`, `sigma_intrinsic` (+ jackknife errors with N
  recomputed per replicate), `n_negative_intrinsic_variance`, `noise_rel_var_mean`, `noise_effective_particles_median`;
  C, corr and sigma are unchanged. Config `scatter_covariance.noise_correction` (default true). `covariance_options`
  checks `max_excluded_fraction` in [0, 1) and the boolean option. The complete-case exclusion bias is documented.
- `prepare_inputs.stack_products` passes the rebinned noise variances and writes the new datasets/summary keys.
- Small subsets (RUNc recommendation): `postrules.bin_weights(parent=...)`, `stacking.mass_flat.small_subset` 'parent'
  (default) or 'unit' (R1 behaviour); used for training/held-out folds (`postprocess.fit_bin`), leave-one-fold-out B32
  stacks (`prepare_inputs.measurements`) and jackknife replicates (`postrules.stack_with_errors`). Unit weights (the
  default) are unaffected.
- Wording (RUNc): "reproduce the archived outputs bitwise" -> "every archived value is reproduced exactly; new keys, the
  weights/ group (fitting_inputs sha256 changes) and stack_statistics.hdf5 are added" (README top and R1 section,
  `_parameter_help.stacking`, the R1 heading below).
- Operational settings (B2 of BB L0 `LAUNCH_PLAN.md`): `_parameter_help.workers`, `scratch_root`, `scratch_batch_GiB`;
  README run plan points to LAUNCH_PLAN.

### Tests
- `test_contract.py`: new class `SchemaFive` (10 tests); `SchemaFour` adapted (sum L_X n_e T is X-ray column 2; the kept
  sums bitwise a frozen schema-4 copy); schema-3 X-ray brute force with 3 quantities; cleanup test with noise sums and a
  corrupted-noise case; the H3 multi-pass test also compares `noise_sums` (its fixture is now the module helpers
  `synthetic_file_fixture` / `run_synthetic_file_task`); `r1_synthetic_snapshot` writes noise sums; the R1 test of the
  held-out N_eff follows the `parent` rule and checks that 'unit' keeps the R1 value.
- `test_gas_grid.py`: `S5_SCHEMA5` pins pipeline.py, cleanup_checkpoints.py, postprocess.py, postrules.py, prepare_inputs.py.

### Gate and checks (maas; BB S5_schema5 `out/gate_checks.json` and `out/mini_compare.json`, both passed)
- (A) 0077 chunk file 17, R1-receipt runner (schema 4) vs this runner, fresh roots: 46,479 halo parts; six sums, both
  histograms and the kept X-ray sums (new 0, 1, 2 = old 0, 1, 3) bitwise equal; sum L_X T absent; `noise_sums`
  (46,479, 2, 3, 1, 2, 109) zero exactly where the matching sum is zero (71,245 of 2,319,017 occupied cells per field hold
  only zero-weight particles; the first run of the check wrongly required an empty cell and was recomputed, stage
  `recheck_a`), Cauchy-Schwarz bounds hold everywhere; identities differ.
- (B) Independent brute force (own h5py reader, `np.add.at`), 60 haloes of 10^11.70-10^14.65 Msun: S2_y <= 3.0e-16,
  S2_e <= 5.6e-15, six sums <= 7.6e-15, X-ray sums <= 5.6e-15 relative (tolerance 1e-12); histograms exact.
- Serial stages on a one-file mini output (3,380 complete haloes >= 10^12.7 of file 17; the runner's own merge, make_basis,
  prepare with stack products and cleanup --verify-only, old vs new): all 52 old `fitting_inputs.hdf5` datasets and all 524
  old `stack_statistics.hdf5` datasets bitwise equal; new only `noise_var/{P,E}/a2ii` (= own S2/D^2 within 8.8e-16) and
  60 covariance datasets; `radius_comparison.json` 72,398 of 72,403 old leaves identical (the 5 others are hashes);
  conservation passed (noise sums: relative difference 0). Particle-noise share of the measured variance on the
  covariance shells: ln P 8-42 % (10^12.7-13.7), 1-28 % (10^13.7-14.1), 0.3-38 % (10^14.1-15.1); ln n_e 14-75 %, 3-92 %,
  1-82 %; innermost shells hold 2-7 effective particles (outside the validity range of the first-order term).
- Validity of the correction (own Monte Carlo, `code/s5_synthetic.py`): >= 40 particles per halo-shell and weight scatter
  <= 0.8 leave <= about 6 % of the noise bias; fewer particles or heavy-tailed weights leave 1-63 % (README "Schema 5").
- Cost: file 17 CPU 882.6 -> 900.5 s (+2.0 %), RSS 3.30 -> 3.32 GiB, checkpoint +11.0 % (279,320,192 -> 310,054,396 bytes),
  scratch 722,016 -> 727,248 bytes per open halo (1,476.4 slots per GiB; 6,274 at 4.25 GiB). Per L1 output + 1.95 GB
  checkpoints, + 1.68 GB shell_sums, <= + 3.2 GB fitting_inputs, + 0.32 CPU h extraction, about + 0.65 h serial; per L2p8
  output + 42 GB / + 37 GB, about + 5-7 CPU h.
- Runner tests: maas 76 ran, 0 skipped, all OK (hash-checked copy); laptop 76 ran, 3 maas-only skipped by design; negative
  control: `SchemaFive` on the old runner fails all 10. V3 gate roots on maas deleted with a receipt (BB S5
  `receipts/v3_gate_roots_deleted.sha256`, 10 files, 871,912,569 bytes).
- Receipt `receipts/runner_s5_schema5_20261126T061928Z.sha256` (the newest at that time).

## Lau covariance noise fix, 2026-11-26 (BB test C1_lau_covariance_fix)

BB S5_schema5c_check, `must_fix_before_the_covariance_product_is_used`: the S5 `C_intrinsic` = C - diag(N) was not a valid
covariance on real data (negative eigenvalues; same-shell pressure-density |corr_intrinsic| up to 2.1), because the
same-shell pressure-density particle-noise covariance was not subtracted and C - diag(N) with few haloes per dimension is
not positive semi-definite. Post-processing only; no extraction or grid identity, stored sum or `fitting_inputs.hdf5`
changes; `prepare_inputs.py` is unchanged (hashed into `fitting_inputs.hdf5`, `make_basis` validated by the fast tools).

### Post-processing (`postrules.py`)
- `cross_noise_var` (new): per-halo noise covariance of f^P and f^E of the same halo-shell from the stored sums,
  var^PE ~ f^P var^E / f^E, i.e. S_ye = sum_p y_p N_e,p ~ (S1_y / S1_e) S2_e (approximation; S5c validation: ratio to the
  exact particle value median 1.000, 10-90 % range 0.966-1.031); rebinned exactly by `rebin_noise_var` when computed on
  storage shells.
- `lau_covariance`: noise matrix = diagonal N (S5) plus the same-shell pressure-density cross term N_c (the weighted mean
  of v^PE = var^PE / (f^P f^E), `noise_covariance`, which now documents the general element); `C_intrinsic_raw` = C - N
  (diagnostic); `C_intrinsic` = `psd_repair(C_intrinsic_raw)` when N_eff >= `min_haloes_per_dimension` x dim, else NaN
  off the diagonal ("covariance not determined", only `sigma_intrinsic` kept); `corr_intrinsic` from the repaired
  matrix with |corr| <= 1 checked; flags and diagnostics `noise_cross`, `noise_cross_share`, `covariance_determined`,
  `min_haloes_required`, `eigenvalues_raw`, `eigenvalues`, `n_negative_eigenvalues_raw`, `psd_repaired`, `psd_n_clipped`,
  `psd_clipped_fraction`, `psd_relative_change`, `psd_floor`, `corr_intrinsic_raw`, `C_intrinsic_raw_jk_se`; jackknife
  replicates repaired the same way. The `noise_correction` string (HDF5 attribute and per-bin JSON summary) names the noise
  model and the per-mode outcome. Optional `noise_var['PE']` replaces the approximation. Docstring: which product to use for
  Lau+25 eq. 29 draws. C, corr, sigma, `noise_diag`, `noise_share`, `sigma_intrinsic` unchanged.
- `psd_repair` (new): eigenvalue clipping at floor = `psd_floor_relative` x mean |diagonal|, then diagonal rescaling to the
  intrinsic variances (max(C_int,ii, floor)); returns the input unchanged when it is already positive definite.
- `covariance_options`: new keys `noise_cross_term` (true), `min_haloes_per_dimension` (3, >= 1), `psd_floor_relative`
  (1e-6, in (0, 1)), validated.

### Config and docs
- `_parameter_help.scatter_covariance`: the cross term, the guard, the halo-count rule, the new keys, which product for draws.
- README: top paragraph, section "Lau covariance noise fix (BB C1)" (why, what, which product, datasets, demo, stage-0
  regeneration), Schema 5 item 4 and the R1 scatter text point to it.

### Tests
- `test_contract.py`: new class `CovarianceC1` (6 tests: shared-particle Monte Carlo with a known intrinsic covariance and
  correlated pressure/electron particle noise recovered within errors with the approximation and with exact cross sums, PSD
  and |corr| <= 1; negative control without the cross term reproduces the S5 failure and the guard repairs and flags it; psd_repair
  known answers; halo-count rule incl. Kish N_eff; storage-shell rebinning of the cross term exact for shell-wise constant
  temperature; option validation); `SchemaFive.test_noise_corrected_lau_covariance_recovers_intrinsic_scatter` (independent
  particle sets: exact cross covariance 0 given as `noise_var['PE']`) and
  `SchemaFive.test_prepare_writes_intrinsic_covariance_next_to_the_uncorrected_one` (C_intrinsic_raw = C - diagonal -
  cross term; PSD or NaN off-diagonal) follow the new definitions.
- `test_gas_grid.py`: `C1_LAU_COVARIANCE` pins the new postrules.py hash (overrides S5).
- Verification (BB C1 `RESULTS.json`): maas 91 ran, 0 skipped, all OK (hash-checked copy, one CPU; `out/c1_tests_maas.json`);
  laptop 91 ran, 3 maas-only skipped by design; 6 of 6 mutants caught; negative control: the 8 new or changed tests fail on
  the pre-C1 runner; demo on the S5 gate data (0077 chunk file 17, 3 fit bins) passed (`out/c1_demo_final.json`, figures
  `figures/c1_v3_*`).
- Stage-0 note: a `stack_statistics.hdf5` written by the S5 runner copy (campaign prepare) holds the S5 `C_intrinsic`;
  regenerate it with this runner (`pipeline.py --stage prepare` reuses `fitting_inputs.hdf5`).
- Receipt `receipts/runner_c1_laucov_20261126T094139Z.sha256` (the newest).

## Covariance-only regeneration, 2026-11-30 (BB test RG2_cov_regen)

New entry point `regen_lau_covariance.py`. It replaces the invalid S5 covariance in the campaign's
`stack_statistics.hdf5` without rerunning the prepare stage. That rerun would take 4.4-22.8 CPU h per output and would
rewrite `fitting_inputs.hdf5` in place (BB V0 anomalies A1, A2). No other runner file changed. The C1 receipt's 31 files
are unchanged.
- `regen` recomputes `bins/<label>/covariance` with the C1 `postrules.lau_covariance`. It uses the covariance statements
  of `prepare_inputs.stack_products` and reads the inputs from `fitting_inputs.hdf5`, opened read-only. Every other
  object is copied with H5Ocopy. At the root, `covariance_options` becomes the C1 options, and
  `covariance_code_sha256_postrules` and `covariance_regeneration` are added. The new file is written next to the old one
  and checked against it. Non-covariance objects and the covariance datasets whose meaning C1 kept must be bitwise equal.
  The C1 flags must be consistent, and the `fitting_inputs` sha256 must be unchanged. `--swap` or `swap` then keeps the
  old file as `stack_statistics.s5_invalid.hdf5`. `delete-backup` removes that file after an independent verification.
  The receipt is `stack_statistics.c1_regen_receipt.json`.
- README: "Covariance-only regeneration (BB RG2_cov_regen)" after the C1 section.
- Verification and results (BB RG2 `RESULTS.json`): 11 outputs regenerated: the nine stage-0 outputs and stage-1 0027 and 0017 (0075 pending its tail). On 0077, non-covariance objects and unchanged covariance parts are bitwise equal, and covariance groups on three bins are bitwise equal to C1 `stack_products`. Independent checks A-D passed on all 11 and `fitting_inputs` is unchanged. Of 188 bin x mode cases, 180 are determined (all PSD-repaired, clipped fraction 0.4-5.8 %) and 8 are not determined (0017). Backups deleted with receipts. Cost: 0.83 CPU h.
