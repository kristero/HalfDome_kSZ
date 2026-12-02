# Fast exact serial stages for fullsnap_production_v2 (schema 5)

BB F1_fast_merge_prepare, 2026-11-26. User (2026-11-25): "Apply 1st and 2nd step, as it was already tested on L2p8".
Step 1 = fast merge (sorted block writes instead of per-row HDF5 writes; vectorised conservation sums); step 2 = parallel
prepare (halo rows split across processes). Both were verified bit-identical on the L2p8 pilot
(`overlap_covariance_L1_m9_0077_20261012/AW_l2p8_pilot_z0_20261101/fastmerge/{README.md,PREPARE.md}`,
`verify_fastmerge_20261105/README.md`). This file documents their port to the v2 runner at extraction schema 5.

These are NEW files. No existing runner module was edited; the runner receipt
`receipts/runner_s5_schema5_20261126T061928Z.sha256` (24 files) still matches.

| file | reproduces | writes (same completion markers as) |
|---|---|---|
| `fastmerge_v2.py` | `pipeline.merge` (merge + SOAP aperture gate) | `00SS/shell_sums.hdf5`, `00SS/extraction_verification.json` (`pipeline.py --stage merge`) |
| `prepare_parallel_v2.py` | `prepare_inputs.make_basis`, then calls the UNCHANGED `prepare_inputs.prepare` | `00SS/fitting_inputs.hdf5`, `radius_comparison.json`, `stack_statistics.hdf5` (`pipeline.py --stage prepare`) |
| `conservation_fast_v2.py` | `cleanup_checkpoints.clean(verify_only=True)` and `totals` | `00SS/checkpoint_conservation.json`, `performance_totals.npz` (`cleanup_checkpoints.py --verify-only`) |
| `fast_common_v2.py` | runner check, process pool, receipts | |
| `fast_tools_cli.py` | the command line | tool receipt `R/logs/fast_tools/00SS_<tool>.json` |
| `test_fast_tools.py` | synthetic bit-identity tests against the runner functions (9 tests) | |

## Commands

```bash
# on maas, under guarded_run.py (nice 19; pipeline.guard() refuses otherwise). R = config output_root.
FT=/net/schelde/data2/nagainis/HalfDome_runtime/BB_shell_base_preflight_20261109/fast_tools
$FT/fast_merge        --root R --snapshot S --procs 4        # [--block 1024]
$FT/prepare_parallel  --root R --snapshot S --procs 4        # [--part-rows 8192] [--block 256]
$FT/fast_conservation --root R --snapshot S --procs 4        # [--range-rows 16384]
# options of all three: --runner D (default R/code/fullsnap_production_v2), --config C (default D/config.json; its
# output_root must equal R), --receipt J (default R/logs/fast_tools/00SS_<tool>.json)
```

`--procs` is the number of worker processes; the main process mostly waits (fast_merge: it writes the encoded chunks).

## What each tool does (symbols)

**fast_merge.** Production, for each checkpoint f = 0 .. n_files-1 in order and each row k of f, with h = rows_f[k]:
D[h] = D[h] + D_f[k] for D in sums, hsml_hist, xray_sums, noise_sums (start: fill value 0; float64 + float64, uint64 +
uint32 -> uint64), one HDF5 row write (and chunk recompression) per contributing file; then the gate reads every merged row
h: measured_y = sums[h][:, :, 0, 3, :end].sum(), measured_n = sums[h][:, :, :, 0, :end].sum(), end =
searchsorted(storage_edges, 1); e_h = measured_y / Y200_noagn,h - 1 over Y200_noagn > 0; pass if median |e| < 1e-3 and the
99th percentile < 0.05. The tool: halo rows in partitions [lo, hi) of --block rows; a worker visits the files in ascending
f and runs acc[idx] += D_f[k0:k1] (rows strictly increasing within a file, checked), i.e. the same IEEE operation in the same
file order; it evaluates the gate expressions on a fresh copy of every row (zeros for untouched rows, as the fill value);
it encodes the touched rows with HDF5's own filters (in-memory file, production chunk shape, gzip 4, shuffle) and returns
the stored chunks; the main process creates the file with production's statements and attribute order, writes the chunks
with write_direct_chunk (untouched rows stay unallocated), renames, re-reads a sample of rows to confirm the gate sums, and
runs the production gate statements (same qa dictionary, written with pipeline.write_json).

**prepare_parallel.** make_basis per halo row h, with a = sums[h], V = P.volume(fine), q = 3 (P) or 4 (E), norm =
p200[h]/PE_PER_Y_VOLUME (P) or ne_scale[h] (E), D = V r200c[h]^3 norm: counts/a2ii = a[0, :, 0, 0].sum(0), counts/hb =
a[:, 0, 0, 0].sum(0), F/a2ii = a[0, :, 0, q].sum(0)/D, F/all = a[:, :, 0, q].sum((0, 1))/D, F/hb = a[:, 0, 0, q].sum(0)/D,
noise_var/F/a2ii = noise_sums[h][0, :, 0, q-3].sum(0)/D^2, smoothing medians = histogram_median(coarsen_hist(hsml_hist[h,
1 or 0], fine, grid)). The tool: partitions of --part-rows rows starting on multiples of the output chunk (c = min(128, n)
rows; a tail shorter than c joins the previous partition); workers read --block rows at a time and run the float statements
verbatim per row; medians through the production functions on whole blocks (integer operations element-wise; the first row
of every block is re-checked with the per-row call); each partition is encoded with prepare_inputs.dataset in memory; the
main process writes the file with make_basis's statements and order and copies the chunks. No extra attribute is written,
so the unchanged prepare() then accepts the basis (raw/catalogue/code hash attributes) and writes the rest exactly as usual.
The rest of prepare (weights, measurements, views, rule and stack products) is NOT parallelised.

**fast_conservation.** totals(D) = sum over 32-row blocks B_t of np.sum(D[B_t], axis=0), added in t order. Source side =
per-checkpoint totals added in qa['sources'] order; merged side = totals of shell_sums.hdf5; pass if the largest relative
difference < 5e-11 and the histograms are equal. The tool runs the unchanged totals() per checkpoint in workers and adds the
results in file order; it splits the merged rows into ranges of whole 32-row blocks, returns the float block sums (the
production statement on the same 32 rows) and adds them in t order; histograms (uint64) are exact in any order. The record
differs from production only in verification_CPU_seconds (main + workers here) and verification_wall_seconds. Verify-only:
it never removes checkpoints (deletion stays with cleanup_checkpoints.py).

## Guarantees and refusals

* Bitwise: every dataset value, dataset creation property and attribute that the standard stage writes; shell_sums.hdf5
  also has the same allocated chunk set and the same stored chunk bytes. Whole-file sha256 values differ where the file
  byte layout differs (chunk allocation order): `extraction_verification.json:merged_sha256`, and therefore
  `fitting_inputs.hdf5` attribute `raw_sha256`, `radius_comparison.json:{raw_sha256, fitting_inputs_sha256}` and
  `checkpoint_conservation.json:{raw_sha256, prepared_sha256}`. Each such hash is the sha256 of that tree's own file.
* `fast_common_v2.check_runner` hashes the source text of the reproduced runner functions (pipeline.merge,
  prepare_inputs.make_basis/dataset/coarsen_hist/histogram_median, cleanup_checkpoints.clean/totals) and refuses to run if
  any differs from the validated S5 texts. A runner revision that changes one of them needs a new bitwise gate.
* Same refusals as the standard stages (stale/incomplete checkpoints, existing shell_sums.hdf5, failed gate, changed hashes,
  identity mismatch), plus: checkpoint rows not strictly increasing, unexpected dataset dtype/shape, config output_root not
  equal to --root.

## Integration with a lane

run_campaign.py runs merge, prepare and cleanup itself. To use the fast tools, a lane runs the stages explicitly (each under
guarded_run.py --rss-stop-gib 16), after the same preflight admission as run_campaign:

```bash
$PY -B $C/pipeline.py --snap S --stage catalogue && $PY -B $C/pipeline.py --snap S --stage extract
$FT/fast_merge --root $R --snapshot S --procs 4
$PY -B $C/gas_grid.py --snap S --stage extract && $PY -B $C/gas_grid.py --snap S --stage merge
$FT/prepare_parallel --root $R --snapshot S --procs 4
$FT/fast_conservation --root $R --snapshot S --procs 4
```

If run_campaign --run is started after fast_merge, it skips catalogue/extract/merge (verified merge), but its prepare stage
would redo the rest of prepare (the basis is reused) and its cleanup would redo the serial conservation check.

## Gate on real data and costs (BB F1, 2026-11-26)

Source: `overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/F1_fast_merge_prepare/` (RESULTS.json;
out/compare.json, out/compare_order3.json, out/extrapolation.json; figure figures/f1_timing_v2.png).

* Input: fresh schema-5 extraction of 0077 chunk files 16, 17, 18 (44,932 / 46,479 / 43,980 halo parts; file 17 is
  byte-identical, chunk by chunk, to the S5 gate checkpoint). Mini output: 24,000 haloes complete in these files
  (10^11.70-10^15.14 Msun, 2,384 above 10^12.7, 152 in two files), 24,152 checkpoint rows.
* Standard chain (merge, make_basis + prepare, cleanup --verify-only) vs fast chain (fast_merge, prepare_parallel,
  fast_conservation, 4 worker processes each), plus prepare_parallel + fast_conservation on the standard merged sums:
  every dataset, property and attribute bitwise; shell_sums.hdf5 96,000 of 96,000 stored chunks byte-identical; JSON
  products identical except own-file hashes and CPU/wall seconds; performance_totals.npz bitwise.
* Multi-touch test (files 16, 17, 16 again, 18; 605 rows merged twice, 152 three times): bitwise; another summation order
  would change 40 (sums), 37 (xray_sums), 29 (noise_sums) of the 152 three-touch rows, so the comparison sees order.
* Time per halo (standard: run time of its one process -> fast: CPU summed over the 4 workers and the main process):
  merge + aperture check 14.7 -> 13.9 ms; profile table (make_basis) 7.5 -> 5.1 ms; rest of prepare 3.1 -> 3.2 ms
  (unchanged code); conservation 5.8 -> 5.9 ms. Wall on the gate: merge 354 -> 88 s, profile table 180 -> 32 s,
  conservation 138 -> 43 s. The gain is parallelism; the CPU is about the same (zlib encoding of the 0.67 MB histogram
  row dominates the merge in both routes).
* Peak memory (whole process tree, 4 workers): fast_merge 3.7 GiB (block 1024; one worker 0.91 GiB), prepare_parallel
  1.4 GiB (basis phase), fast_conservation 0.6 GiB. Worker memory does not grow with the census (bounded by --block /
  --part-rows / 32-row blocks); the unchanged rest of prepare is the same as in the standard stage.
* Extrapolated per L1 output (L0 rates for the standard stages; gate rates for the fast tools, 4 workers): 0077
  22.5 h -> 6.9 h (merge 11.6 -> 2.8 h, profile table 5.3 -> 1.0 h, rest 1.7 h unchanged, conservation 3.8 -> 1.4 h);
  nine outputs 207 h -> 61 h of serial-stage wall time (186 CPU h).
