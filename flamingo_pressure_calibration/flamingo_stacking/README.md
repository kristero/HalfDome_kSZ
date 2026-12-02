# Stacking gas profiles of FLAMINGO haloes

This package shows how the HalfDome project measures stacked gas pressure and electron-density profiles of haloes in
the FLAMINGO simulations, with every analysis choice written down and adjustable. It contains:
- the production runner as it was used for the L1_m9 campaign of November 2026;
- the faster exact tools and the lane driver that ran that campaign;
- the equations of the method;
- one section per analysis choice, with its value, who decided it, and what a change costs;
- tools that print the choices and build a changed configuration safely.

The package holds code and documentation only, no data. The runner reads FLAMINGO snapshots and SOAP-HBT catalogues,
and it refuses to run its stages on hosts other than the project clusters ("Paths to adapt" below).

| Path | Contents |
|---|---|
| `runner/fullsnap_production_v2/` | the runner (extraction schema 5), an exact copy; `runner/COPY_NOTE.md` gives its provenance and checksums |
| `runner/fullsnap_calibration/` | the three legacy modules the runner imports (`common.py`, `flamingo_io.py`, `catalogue_stage.py`) |
| `runner/PACKAGE_SHA256SUMS` | sha256 of all 48 runner files |
| `fast_tools/fast_tools_v2/` | exact faster versions of the merge and prepare stages (`fast_tools/README.md`) |
| `lane_driver/` | a restartable driver that runs one output through all stages (`lane_driver/README.md`) |
| `cosma_route/` | the route that streams particles from COSMA, gated for L1_m9 fgas-8sigma on leukermeer (`cosma_route/README.md`, `ROUTE_PLAN.md`) |
| `METHOD.md` | the equations, eq. 1-21, every symbol defined |
| `CHOICES.md` | every analysis choice (26 sections, 95 keys) |
| `SPEED_OPTIONS.md` | where the CPU goes, measured compression and COSMA rates, and the options to make a run faster |
| `tools/show_choices.py` | prints the choices of any config, grouped as in CHOICES.md |
| `tools/configure.py` | builds a changed config, validates it with the runner's own code and says what must be recomputed |
| `tools/choices_catalog.py` | the key-to-level table that both tools use |
| `tests/test_tools.py` | tests of the tools and of the runner copy (standard library plus the runner) |

## 1. What is measured

For every central halo h in the SOAP-HBT catalogue with M200c >= 10^11.7 Msun (`log_mass_min`), the runner collects
the gas particles within 6 R200c of its centre. At z = 0 in L1_m9 that is 2,547,008 haloes
(`catalogue.json:n_haloes` of output 0077, `BB V1_v2_xray_grid_update/out/gate_old_root/0077/catalogue.json`).

Equations R1-R6 are this file's; "METHOD.md eq. N" refers to the full method (eq. 1-21).

Each particle p is sorted along three axes.
- **Ownership (A2-ii).** A particle stays with h ("kept") unless a painted neighbour n is closer in units of its own
  radius. Painted neighbours are haloes with M200c >= 6.6 x 10^12 Msun (`paint_mass_min_Msun`) within 6 (R_h + R_n):

  $$p \text{ kept by } h \iff \frac{|r_p - c_n|}{R_n} \ge \frac{|r_p - c_h|}{R_h} \text{ for every painted neighbour } n. \tag{R1}$$

  r_p is the particle position, c_h and c_n the halo centres, R_h and R_n their R200c; distances are physical and
  periodic.
- **Binding class.** own_host_bound (bound to a subhalo of h), other_host_bound (bound to a subhalo of another host),
  unbound (METHOD.md eq. 2).
- **Radial shell.** 109 storage shells j = [x_j, x_{j+1}) in x = r/R200c from 0 to 6 (`storage_edges`).

Recently AGN-heated particles are left out with SOAP's own filter (CHOICES.md C10). For each cell (h, side, class,
shell) the runner stores linear sums only:

$$\big(N,\ M,\ V,\ Y,\ N_e,\ K\big) = \sum_p \big(1,\ m_p,\ m_p/\rho_p,\ y_p,\ N_{e,p},\ N_{e,p}\,k_B T_p\big), \tag{R2}$$

where m_p is the particle mass, rho_p its density, y_p its Compton-y volume (`ComptonYParameters`, physical Mpc^2),
N_e,p = n_e,p m_p / rho_p its electron number (n_e,p is `ElectronNumberDensities`), T_p its temperature and k_B the
Boltzmann constant. Alongside these it stores:
- X-ray-weighted sums of the hot phase: sum L, sum L n_e and sum L n_e T, with L the X-ray luminosity of one band
  (METHOD.md eq. 5);
- particle-noise sums: sum y_p^2 and sum N_e,p^2 (METHOD.md eq. 4);
- smoothing-length histograms (CHOICES.md C09).

No ratio, interpolation or stack is formed at this stage, so any profile, bin or weighting can be built later from the
stored sums.

**Per-halo profiles** (built in the prepare stage). With the dimensionless shell volume V_j = (4 pi / 3)(x_{j+1}^3 -
x_j^3):

$$p_{hj} = \frac{Y_{hj}\; m_e c^2/\sigma_T}{V_j R_h^3\, P_{200,h}}, \qquad e_{hj} = \frac{N_{e,hj}}{V_j R_h^3\, n_{{\rm ref},h}},
\qquad P_{200,h} = \frac{G M_h \rho_{200} f_b}{2 R_h}, \qquad n_{{\rm ref},h} = \frac{\rho_{200}}{200}\,\frac{f_b}{\mu_{\rm XGP}}. \tag{R3}$$

- Y_hj and N_e,hj are the kept-side sums over all binding classes.
- m_e is the electron mass, c the speed of light, sigma_T the Thomson cross-section and G the gravitational constant.
- M_h is M200c, rho_200 = M_h / (4 pi R_h^3 / 3), and f_b is the cosmic baryon fraction of the snapshot.
- mu_XGP = (m_e + 2 m_p / 1.76) / 0.9, with m_p the proton mass (the XGPaint convention).

p_hj is the electron pressure in units of P_200 and e_hj the electron density in units of n_ref. METHOD.md gives all
21 equations; section 3 gives the coarsening of the 109 storage shells to the 35 fit shells.

## 2. Stage chain

Each output (one snapshot) runs these stages in order. `run_campaign.py --plan` prints the exact commands and
`run_campaign.py --run` runs them; the lane driver runs the same commands one at a time. All products go to
`<output_root>/<SSSS>/` (SSSS is the four-digit snapshot number).

| Stage | Command | Reads | Writes | Check |
|---|---|---|---|---|
| preflight | `pipeline.py --stage preflight` (via `run_campaign.py --preflight --run`) | metadata only | `preflight.json` | inputs present, membership files complete, disk estimate; `admitted` must be true for every later stage |
| catalogue | `pipeline.py --stage catalogue` | SOAP-HBT, membership | `catalogue.npz`, `catalogue.json`, `painted_neighbours.npz`, `membership_map.npz` | refuses a directory whose `catalogue.json` has another identity |
| extract | `pipeline.py --stage extract [--file N]` | gas particles, one chunk file per task | `files/file_NNN.hdf5` and `files/file_NNN.json` | a file with a matching receipt is reused; `run_campaign` requires one full-census gate file first |
| merge | `pipeline.py --stage merge` | checkpoints | `shell_sums.hdf5`, `extraction_verification.json` | SOAP aperture gate: median abs(Y/Y200 - 1) < 0.001 and 99th percentile < 0.05 |
| grid | `gas_grid.py --stage extract [--file N]` | gas particles | `grid_files/gas_grid_NNN.hdf5` and `.json` | per-file conservation |
| grid_merge | `gas_grid.py --stage merge` | grid files | `gas_grid.hdf5`, `gas_grid_verification.json` | particle count equals the header N_gas; conservation below `conservation_rtol`; file meshes deleted with receipts |
| prepare | `pipeline.py --stage prepare` | `shell_sums.hdf5`, catalogue | `fitting_inputs.hdf5`, `stack_statistics.hdf5`, `radius_comparison.json` | refuses unless the merge verification passed for the current `shell_sums.hdf5` |
| cleanup | `cleanup_checkpoints.py --snap S [--verify-only]` | checkpoints, `shell_sums.hdf5`, `fitting_inputs.hdf5` | `checkpoint_conservation.json`, `performance_totals.npz` | sums agree within 5e-11 and histograms exactly; with `retain_file_checkpoints` true the checkpoints are kept |

The gas grid (`gas_grid.py`) deposits all retained gas on folded meshes for the 2-halo term (METHOD.md eq. 21). The
stacks do not use it. An optional fit stage, `run_campaign.py --fit-only` (`pipeline.py --stage analyse`), fits
profile laws and writes `profiles_for_painting_<scheme>.json`. This package documents its choices (CHOICES.md C24)
but its subject is the stacks.

Two identities protect the products. The **extraction identity** (`pipeline.identity`) hashes the extraction config
keys, the code of `pipeline.py`, `physics.py`, `xray_io.py` and the three legacy modules, the input provenance and the
library versions (python, numpy, scipy, h5py, HDF5, psutil). The **gas-grid identity** (`gas_grid.grid_identity`) does
the same for the grid. A stage refuses products of another identity, so a changed extraction choice needs a fresh
`output_root` (CHOICES.md, "How to read this file").

## 3. Stacking in post-processing

All stacks are made after extraction, from `fitting_inputs.hdf5`, which holds the per-halo profiles of every
measured halo on the storage grid. The prepare stage does the following (METHOD.md sections 4-7):

1. **Mass bins.** Adaptive bins from 10^12.7 Msun up. Each bin takes the narrowest width in `merge_steps_dex` (0.2 to
   1.0 dex) for which the 64-block jackknife relative error of the band-mean pressure and electron density is below
   1 %, in both the tSZ band 0.5185 <= x < 1.0 and the full trusted range (METHOD.md eq. 10-12). At z = 0 this
   gives 12 bins, from 12.7-12.9 to 14.9-15.5 (`BB V0_stage0_verify/RESULTS.json:lanes.77.prepare.fit_bins`).
2. **Stack.** In bin B, with weights w_h and the per-halo profile f_hj (p_hj or e_hj),

   $$\bar F_j = \frac{\sum_{h \in B} w_h f_{hj}}{\sum_{h \in B} w_h}. \tag{R4}$$

   w_h = 1 by default (`stacking.weights` = `unit`), or weights that flatten the mass distribution inside the bin
   (`mass_flat_hist`, METHOD.md eq. 13). The median and the 16 % and 84 % quantiles are stored next to the mean
   (METHOD.md eq. 14). A halo with an empty shell enters with 0.
3. **Errors.** 64-block jackknife (blocks of side L/4, L the box side) and a 100-draw bootstrap (METHOD.md eq. 15).
4. **Trusted range** of every stack (section 4 below).
5. **Scatter and covariance** of ln p and ln e between shells, after Lau et al. (2025), with the particle noise
   subtracted (METHOD.md eq. 18-20).

The results go to `stack_statistics.hdf5`, on the 35 fit shells and on the 109 storage shells. To use other bins, other
weights or masses below 10^12.7, restack from `fitting_inputs.hdf5` with the runner's own functions: METHOD.md
section 8 has a worked example. No particle is read again. Only extraction-level choices (CHOICES.md, level E) need a
new particle pass.

## 4. Trusted range

A stacked profile is used between an inner edge and an outer cut, both in units of R200c.

**Outer cut: B32.** The first radius, outside 0.3 R200c, where the host-bound share of the gas falls below 32 %:

$$\phi_J = \frac{H_J}{A_J}, \qquad x_{\rm cut} = \exp\!\Big[\ln \bar x_J + t\,\ln\frac{\bar x_{J+1}}{\bar x_J}\Big], \quad
t = \frac{\phi_J - 0.32}{\phi_J - \phi_{J+1}}, \tag{R5}$$

- H_J and A_J are the stacked own_host_bound profile and the stacked profile of all gas (both A2-ii sides, all
  classes) in shell J of the 67-shell measurement grid;
- x-bar_J is the volume-weighted mean radius of shell J;
- J is the first shell with x-bar_J >= 0.3 at which phi_J >= 0.32 and phi_{J+1} < 0.32 (`b32_crossing_rule` =
  `first`; user decision of 2026-11-12).

The cuts actually applied are two FROZEN z = 0 options, the same at every output (`radius_references.json`). They
were measured with the historical "last" crossing rule and are never replaced (CHOICES.md C20):
- `global_fixed`: P 1.4292 R200c and E 1.4348 R200c for all masses;
- `per_mass_bin`: one cut per 0.2-dex bin from 10^12.7 (P from 1.2509 to 1.6954 R200c).

The prepare stage re-measures B32 at each output, with leave-one-fold-out values, and stores them in
`radius_comparison.json` for comparison only (METHOD.md eq. 17, CHOICES.md C20).

**Inner edge: B24.** The rule of Braspenning et al. (2024): the innermost fit shell k_in >= 1 such that, in every fit
shell from k_in out to the cut, at most 16 % of the stacked haloes are empty:

$$E_k = \frac{1}{N}\sum_{h} \mathbf{1}\big[c_{hk} < 0.5\big], \qquad k_{\rm in} = \min\{\, k \ge 1:\ E_{k'} \le 0.16 \ \ \forall\, k' \in [k, k_c] \,\}. \tag{R6}$$

c_hk is the kept-side particle count of halo h in fit shell k, N the number of haloes in the stack, and k_c the last
fit shell inside the cut. If shell k_c itself fails, the stack has no trusted range (METHOD.md eq. 16, CHOICES.md C21).

## 5. Outputs and sizes

Measured on the nine L1_m9 outputs of stage 0, z = 0 to 2 (`BB V0_stage0_verify/RESULTS.json:lanes.*.disk.parts_GB`;
GB = 10^9 bytes):

| Product | Per output | What it is |
|---|---|---|
| `files/file_NNN.hdf5` (64 checkpoints) | 19.5-26.6 GB | per-file sums; kept because `retain_file_checkpoints` is true, otherwise deleted by cleanup after the conservation check |
| `shell_sums.hdf5` | 19.4-26.5 GB | all per-halo sums (R2), X-ray and noise sums, histograms; the raw product everything else is built from |
| `fitting_inputs.hdf5` | 9.8-13.4 GB | per-halo profiles, counts, noise variances, weights and the halo table |
| `gas_grid.hdf5` | 0.27 GB | the merged gas meshes |
| `catalogue.npz` | 0.16-0.22 GB | the measured haloes |
| `membership_map.npz` | 0.07-0.08 GB | particle ID to host row |
| `stack_statistics.hdf5` | 4-7 MB | the stacks, errors, quantiles, scatter and covariance |
| JSON receipts | small | identities, hashes, verification results |
| **kept per output** | **49.2-67.1 GB** | 530.6 GB for the nine outputs (`derived.kept_GB`) |

At z = 0 the four arrays of `shell_sums.hdf5` take 8.3 GB (sums), 3.4 GB (histograms), 4.2 GB (X-ray sums) and
2.9 GB (noise sums) as stored (`lanes.77.disk.shell_sums_stored_chunk_GB`). Without checkpoints, an output keeps
about 30-40 GB.

## 6. Quickstart: L1_m9 on STRW maas

The FLAMINGO data on `/net/hypernova` are read-only. Nothing below writes there. The stages run at nice 19 through
`guarded_run.py`, which applies the priority itself.

```bash
PKG=/path/to/flamingo_stacking                    # this package, on maas
PY=/path/to/venv/bin/python                       # numpy, h5py, scipy, psutil, numba
C=$PKG/runner/fullsnap_production_v2
R=/path/to/your/output_root                       # a NEW directory with enough space (section 5)
CFG=$PKG/my_config.json                           # outside the runner directory

# 0. The runner copy is intact.
cd $C && sha256sum -c ../PACKAGE_SHA256SUMS | grep -vc ': OK$'        # must print 0

# 1. Your own config: only paths and the snapshot change (all are operational keys).
$PY -B $PKG/tools/configure.py --set output_root=$R --set scratch_root=/tmp/$USER/fullsnap_scratch \
    --set 'snapshots=[77]' --out $CFG
$PY -B $PKG/tools/show_choices.py $CFG --validate

# 2. The runner's own tests (under a minute; 8 tests need the maas reference products and skip elsewhere).
for t in test_contract test_gas_grid test_campaign; do OMP_NUM_THREADS=1 nice -n 19 $PY -B $t.py || break; done

# 3. Preflight: inputs, membership and a disk estimate.
$PY -B guarded_run.py --log-root $R/logs/preflight --rss-stop-gib 4 -- \
    $PY -B run_campaign.py --config $CFG --snapshots 77 --preflight --run
# read $R/0077/preflight.json: "admitted": true

# 4. Gate: the full catalogue, then one file. Inspect files/file_017.json before going on.
$PY -B guarded_run.py --log-root $R/logs/gate --rss-stop-gib 16 -- $PY -B pipeline.py --config $CFG --snap 77 --stage catalogue
$PY -B guarded_run.py --log-root $R/logs/gate --rss-stop-gib 16 -- $PY -B pipeline.py --config $CFG --snap 77 --stage extract --file 17

# 5a. The whole chain in one guarded process ...
mkdir -p $R/logs/lane_77
setsid nohup $PY -B guarded_run.py --log-root $R/logs/lane_77 --rss-stop-gib 16 -- \
    $PY -B run_campaign.py --config $CFG --snapshots 77 --run > $R/logs/lane_77.out 2>&1 < /dev/null &

# 5b. ... or the lane driver: one guarded receipt per stage, restartable, fast tools at merge and prepare.
mkdir -p $R/logs/drivers
setsid nohup nice -n 19 $PY -B $PKG/lane_driver/lane_driver.py --runner $C --config $CFG \
    --receipt ../../PACKAGE_SHA256SUMS --fast-dir /path/to/fast_tools_v2 --snap 77 \
    > $R/logs/drivers/lane_77.out 2>&1 < /dev/null &
```

- `scratch_root` must be node-local: it must start with `/tmp`, `/scratch`, `/local`, `/var/tmp` or `/data1`
  (`pipeline.SCRATCH_PREFIXES`). maas `/tmp` has about 20 GB, and each extraction task needs up to
  `scratch_batch_GiB` = 4.25 GiB.
- `run_campaign.py --run` checks the preflight admission and a disk admission of 2 x (uncompressed sums + histograms)
  + 5 GiB before the catalogue/extraction stages, and a separate disk check before the grid stage
  (`run_campaign.py` lines 80-88); it does not check before every stage.
- With the shipped config, `--set` of `output_root` and `scratch_root` gives the same extraction identity as the
  November campaign, as long as the inputs and library versions are the same.
- Several outputs: one lane per snapshot (the November campaign ran nine at once; runner README, "Run plan on maas").
- maas has no scheduler and does not notify. Watch `$R/logs/` and the driver's `lane_77_status.json`.
- Before running the lane driver, deploy the fast tools with a `FAST_READY.json` of your own (`fast_tools/README.md`).
  Without one, the driver waits `--fast-wait-s` (2 h by default) and then runs the standard stages.
  Minimal flag (the keys `lane_driver.Driver.fast_choice` reads; `sha256sums_sha256` = `sha256sum SHA256SUMS` of the
  deployed directory, and every file listed in SHA256SUMS must match):

  ```json
  {"ready": true,
   "tools_dir": "/your/deploy/fast_tools_v2",
   "sha256sums_sha256": "<sha256 of /your/deploy/fast_tools_v2/SHA256SUMS>",
   "tools": {"prepare_parallel": {"ready": true}, "fast_merge": {"ready": true},
             "stack_statistics": {"ready": true}, "fast_conservation": {"ready": true}}}
  ```

## 7. Quickstart: streamed outputs

Some outputs have SOAP-HBT catalogues and membership files on maas but no particles. For them the particles are
streamed from the COSMA data service one chunk file at a time, into a temporary replica that is deleted after use.
The runner is not changed; a mirror directory plays the role of `data_root`:

1. **Mirror.** Copy the COSMA top file and write a chunk-0 stub; link SOAP-HBT and membership into the FLAMINGO layout.
2. **Config.** Change only `data_root` (to the mirror), `output_root`, `scratch_root`, `snapshots`,
   `pilot_redshifts` and `snapshot_input_notes`. `data_root` is part of the extraction identity, so `configure.py`
   stops with exit 2 when `output_root` is unchanged. Pass `--allow-same-output-root` only when the new snapshots
   have no directory there yet: the identity is checked per output directory.
3. **Preflight and catalogue** as in section 6.
4. **Per chunk file:** stream the ten gas fields into a replica, run `pipeline.py --stage extract --file f` and
   `gas_grid.py --stage extract --file f`, verify the checkpoint, delete the replica.
5. **Tail:** `run_campaign.py --run` or the lane driver. Merge, grid merge, prepare and cleanup read no particles.

The code for steps 1 and 4, and the supervisor that runs them, is in `cosma_route/code/` (gated for L1_m9 fgas-8sigma on
leukermeer, 2026-12-02; `cosma_route/ROUTE_PLAN.md`). Three L1_m9 outputs (0075, 0027,
0017) were made this way on 2026-11-29/30: 1.413 TB streamed, 976 tasks, 29.3 h from first task to last tail
(`cosma_route/README.md` gives the sources).

## 8. Measured costs per output

Stage 0 on STRW maas, 2026-11-26 to 2026-11-28: nine L1_m9 outputs run as nine lanes at once, one worker each, merge
and prepare through the first fast tools. CPU hours per stage are from `BB V0_stage0_verify/out/timing_table.json:
rows.<snap>.cpu_h`; lane wall from `rows.<snap>.wall_lane_h`; kept size from `RESULTS.json:lanes.<snap>.disk.kept_GB`.

| Output | z | Haloes | Extract | Grid | Merge | Basis | Rest of prepare | Conservation | CPU total | Lane wall | Kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0077 | 0 | 2,547,008 | 15.9 | 7.4 | 10.1 | 3.5 | 22.9 | 2.8 | 62.6 h | 63.5 h | 50.3 GB |
| 0074 | 0.15 | 2,661,781 | 16.6 | 7.6 | 10.8 | 4.0 | 21.7 | 2.8 | 63.4 h | 65.9 h | 55.6 GB |
| 0073 | 0.2 | 2,695,848 | 16.8 | 7.6 | 11.1 | 3.9 | 22.1 | 3.0 | 64.5 h | 65.3 h | 57.1 GB |
| 0071 | 0.3 | 2,757,367 | 17.2 | 7.6 | 11.3 | 3.8 | 22.2 | 3.1 | 65.1 h | 66.0 h | 59.9 GB |
| 0067 | 0.5 | 2,844,057 | 17.3 | 7.6 | 11.4 | 4.0 | 20.3 | 3.1 | 63.8 h | 66.7 h | 64.1 GB |
| 0061 | 0.8 | 2,882,382 | 17.5 | 7.6 | 11.1 | 3.9 | 20.2 | 3.2 | 63.6 h | 59.0 h | 67.1 GB |
| 0057 | 1.0 | 2,845,385 | 17.4 | 7.7 | 11.8 | 3.7 | 16.0 | 3.2 | 59.8 h | 61.7 h | 66.8 GB |
| 0047 | 1.5 | 2,568,988 | 16.1 | 7.9 | 10.6 | 3.8 | 7.9 | 2.9 | 49.3 h | 51.7 h | 60.7 GB |
| 0037 | 2.0 | 2,114,800 | 14.4 | 7.9 | 8.3 | 2.9 | 4.4 | 3.4 | 41.3 h | 38.3 h | 49.2 GB |

All nine: 533.4 CPU h and 66.74 h wall (`RESULTS.json:derived.cpu_total_h`, `derived.campaign_wall_h`).

- **Peak memory** of a stage's process tree (`lanes.*.stages.*.peak_tree_RSS_GiB`): extract 4.3-5.4 GiB, merge
  1.2-2.2 GiB, grid 1.0-1.1 GiB, grid merge 0.6-0.7 GiB, prepare 1.2-1.8 GiB, cleanup 0.2 GiB.
- **The rest of prepare is now much faster.** The stacking statistics ran serially in stage 0 and set the campaign
  wall time. The v2 fast tools in this package reduce it to 1131 s wall (1135 CPU s) at 0077 and 613 s wall (527 CPU
  s) at 0037 (`BB SP_stackstats_speedupc_check/RESULTS.json:timing.<snap>.fast_rest_wall_s`, `fast_rest_cpu_s`;
  `fast_tools/README.md`). Putting these in place of the stage-0 values gives 40.1 CPU h at 0077 and 37.0 CPU h at
  0037. That is arithmetic on the cited fields, not a measured run of a full output.
- The catalogue stage itself is short (98 s and 1.0 GiB for the 0075 gate catalogue,
  `BB S1P_stage1_prep/STAGE1_PLAN.md`, section 5).
- Per-output ranges (CPU h for extraction, wall h for the other stages): `RESULTS.json:derived` (`extraction_cpu_h` 14.43-17.45, `grid_wall_h`
  7.87-8.41, `merge_wall_h` 4.49-11.89, `basis_wall_h` 1.42-3.81, `prepare_rest_wall_h` 4.44-22.81,
  `conservation_wall_h` 3.03-3.67).

These numbers hold for L1 (1 Gpc box, 1800^3 gas particles initially) at the shipped binning. A larger box, a finer grid or a lower
stacked mass changes memory and time (`fast_tools/README.md`, "Scope").

## 9. How to verify a run

1. **Code.** `cd runner/fullsnap_production_v2 && sha256sum -c ../PACKAGE_SHA256SUMS` prints 48 OK. The runner tests
   pass (section 6, step 2).
2. **Per output**, in `<output_root>/<SSSS>/`:
   - `preflight.json`: `admitted` true, `missing_membership` empty;
   - `catalogue.json`: `identity` equals `pipeline.identity(cfg, snap)[0]` for your config;
   - `files/file_NNN.json`: one per chunk file, each with the same `identity` and the `sha256` of its checkpoint;
   - `extraction_verification.json`: `passed` true, `merged_sha256` equals the sha256 of `shell_sums.hdf5`,
     `median_abs_Y200_error` < 0.001, `p99_abs_Y200_error` < 0.05;
   - `gas_grid_verification.json`: `passed` true, `particles` equals `header_n_gas`, `conservation_max_rel` below
     `conservation_rtol`;
   - `radius_comparison.json`: `fitting_inputs_sha256` equals the sha256 of `fitting_inputs.hdf5`, and
     `stack_statistics.sha256` that of `stack_statistics.hdf5`;
   - `checkpoint_conservation.json`: `passed` true, `raw_sha256` and `prepared_sha256` equal the current files.
3. **Lane.** With the lane driver, `logs/drivers/lane_S_status.json` has `state` DONE and every stage rc 0; the
   guarded receipts in `logs/lane_S/` have no `guard_stop`.
4. **Independent check.** Recompute a few stacks from `shell_sums.hdf5` or `fitting_inputs.hdf5` with your own code
   (METHOD.md eq. 3, 8-9, 14, 16-17) and compare with `stack_statistics.hdf5` and `radius_comparison.json`. Stage 0
   did this for 0077, 0057 and 0037 (three bins, 334,948 haloes): per-halo profiles agreed within 1.3e-15, stacks
   within 2.7e-14, B32 cuts within 6e-15 R200c, and the B24 edges were identical (`BB V0_stage0_verify/RESULTS.json:
   summary`).

## 10. Changing a choice

Never edit the runner copy: every stage takes `--config`, and an edit to the hashed modules changes the extraction
identity.

```bash
python -B tools/show_choices.py                        # the shipped choices, grouped as in CHOICES.md
python -B tools/show_choices.py my_config.json --level extraction --validate
python -B tools/configure.py --set stacking.weights=mass_flat_hist --dry-run      # what would change?
python -B tools/configure.py --set log_mass_min=12.0 --set output_root=/new/root --out my_config.json
```

`configure.py` refuses unknown keys and type changes, validates the result with the runner's own `load_config`,
option parsers and grid presets, and reports for every changed key whether a new extraction (E), a new gas grid (G),
a new fitting-input basis (B), a new prepare (P) or new fits (A) are needed. It exits with 2 when the extraction
identity changes but `output_root` does not. CHOICES.md lists all 95 keys with these levels: 16 need a new particle
pass, 12 enter the gas-grid identity (6 of them also the extraction identity), and 51 are post-processing only.

Tests of the tools and the runner copy, on any machine (26 tests, 8 s and 0.14 GB on the laptop; no data):

```bash
OMP_NUM_THREADS=2 python -B tests/test_tools.py        # scipy may need LD_LIBRARY_PATH=<env>/lib
```

## 11. Paths to adapt

Every machine-specific value that a run uses is listed here. Override it; do not edit the copied files. (The
copied runner and tool documentation also mention maas paths; those are records of the November runs.)

| Where | Value as shipped | How to adapt |
|---|---|---|
| `config.json` `data_root` | `/net/hypernova/data2/FLAMINGO` (STRW, read-only) | `--set data_root=...`. Extraction and grid identity. The runner expects `<data_root>/<run>/snapshots/flamingo_SSSS/flamingo_SSSS.hdf5` with chunk files `flamingo_SSSS.<i>.hdf5` next to it or in `swift_snapshot_SSSS/`, `<data_root>/<run>/SOAP-HBT/halo_properties_SSSS.hdf5` and `<data_root>/<run>/SOAP-HBT/membership_SSSS/membership_SSSS.<i>.hdf5`. |
| `config.json` `run` | `L1000N1800/HYDRO_FIDUCIAL` | `--set run=...`. Extraction and grid identity. |
| `config.json` `output_root` | `/net/schelde/data2/nagainis/HalfDome_runtime/fullsnap_v2_schema5` | `--set output_root=...` (operational). |
| `config.json` `scratch_root` | `/data1/nagainis_fullsnap_v2_schema5` | `--set scratch_root=...` (operational); node-local, starting with `/tmp`, `/scratch`, `/local`, `/var/tmp` or `/data1`. |
| `config.json` `snapshot_input_notes`, `_comments`, `_parameter_help` | text naming maas paths | documentation only |
| `pipeline.guard()` (code) | stages run only on hosts whose name contains `maas`, `idark`, `luhpc` or `strw`, at nice 19 on maas, with at least 5 GiB free | cannot be overridden. Another cluster needs a new runner version, and `pipeline.py` is hashed into the extraction identity. |
| `pipeline.SCRATCH_PREFIXES` (code) | `/tmp`, `/scratch`, `/local`, `/var/tmp`, `/data1` | as above |
| `guarded_run.py` (code) | refuses to start below max(5 GiB, 12 % of RAM) free or at a 1-min load >= 0.75 x CPUs; stops the tree at `--rss-stop-gib` | the RSS stop is an argument; the other limits are code |
| Python environment | the November runs used `/home/nagainis/HalfDome/flamingo_pressure_calibration/profile_test_L1_m9_0077_20261007/venv/bin/python` on maas (python 3.11.13, numpy 2.2.6, scipy 1.15.2, h5py 3.11.0, HDF5 1.14.2, psutil 7.2.2, from the 0077 `catalogue.json`) | any Python with numpy, h5py, scipy, psutil and numba. The library versions enter the extraction identity, so a different environment gives a new identity even with equal values. |
| fast-tool wrappers, line 6 | `PY=${FAST_TOOLS_PYTHON:-/home/nagainis/.../venv/bin/python}` | `export FAST_TOOLS_PYTHON=...` |
| `fast_tools_cli_v2.py --runner` | `ROOT/code/fullsnap_production_v2` | pass `--runner $PKG/runner/fullsnap_production_v2 --config $CFG` |
| `fast_tools_v2/FAST_READY.json` `tools_dir` | `/net/schelde/data2/nagainis/HalfDome_runtime/BB_shell_base_preflight_20261109/fast_tools_v2` | write a new `FAST_READY.json` next to your deployed tools (`fast_tools/README.md`) |
| lane driver `--fast-dir` | the same `/net/schelde/...` directory | `--fast-dir /path/to/your/fast_tools_v2` |
| lane driver `--receipt` | `runner_s5_schema5_20261126T061928Z.sha256` (does not match this copy) | `--receipt ../../PACKAGE_SHA256SUMS` |
| lane driver constants | `FLOOR_GiB` 22.4, `MARGIN_GiB` 20, `LOAD_MAX` 36, `BUDGET_GiB` 112 (maas: 48 cores, 187 GiB) | `--max-fast-procs 1` on other machines (`lane_driver/README.md`) |
| `radius_references.json` `source`, `weight_source` | repository-relative paths of the z = 0 study | provenance only; the runner reads the numbers in the file itself |

## 12. Provenance

- The runner is `flamingo_pressure_calibration/fullsnap_production_v2/` of the project's working tree as of
  2026-12-02 (not tracked in git on that day), copied byte for byte (`runner/COPY_NOTE.md`). Its own `README.md` and
  `CHANGELOG.md` record every change and its gate.
- The choices were made by the user between October and November 2026. CHOICES.md cites each decision by record,
  block and row. The decision records (`DECISIONS_20261112.md`, `DECISIONS_20261116.md`) and the BB test folders
  (`BB <name>` in this package) are in the project's working tree but not in the public repository. `SYNTHESIS.md`
  and `AGENTS.md` are public.
- Every number in this README names its source file and field.
