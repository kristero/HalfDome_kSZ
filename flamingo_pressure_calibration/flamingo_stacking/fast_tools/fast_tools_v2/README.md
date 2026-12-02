# Fast exact tools v2 for fullsnap_production_v2 (schema 5)

BB SP_stackstats_speedup, 2026-11-30. New files only; no runner module and no deployed runner copy is edited.
Test folder (code, gate, receipts, figures): `overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/SP_stackstats_speedup/`
(RESULTS.json there holds every number below with its source file and field).

## Why the stage-0 "rest of prepare" took 4.4-22.8 h

`prepare_inputs.prepare` after the profile table (weights, B32 measurements, views, merged bins, stack statistics) is
serial. Profiling one stage-0 output (0077, read-only) gives:

| part | cost on maas | calls per output | source |
|---|---|---|---|
| `save_views`: h5py point selections `basis['haloes/p200'][rows]` (3 reads) and `view[name][rows] = values` (3 writes) per scheme x field x reference bin | one selection of k scattered rows: write 3.6 / 16.2 / 70.9 s for k = 8,000 / 16,000 / 32,000; read 1.5 / 7.4 / 38.1 s (about k^2) | 4 x 2 x 14 x 6 | out/profile2_0077.json, out/bench_point_reads.json |
| `read_rows`: every call decompresses the WHOLE 1.15 GB dataset, whatever the bin size | 20.5-20.9 s CPU (profiles), 10.8 s (counts), 14.5 s (smoothing) | 340 at z = 0, 184 at z = 2 | out/profile1_0077.json |
| `stack_with_errors`: 2 weightings x (1 + 64 + 100) estimates of 7 statistics on k x 288 columns | 2.95 s per estimate at k = 97,982 | 330 per bin | out/profile1_0077.json |
| `lau_covariance` (C1) | 10 s at k = 97,982 | 1 per bin | out/profile1_0077.json |

A cost model built from these unit costs (code/sp_model.py, out/model_nine.json) gives 16.2 CPU h for 0077 (13.8 h of it
point selections in `save_views`, 0.65 h stacks) against 22.9 h measured in the campaign, and observed/model = 1.22-1.58 for
all nine outputs (the unit costs were measured at load 2-10, the campaign ran nine lanes at load about 36). The
point selections are 64-86 % of the modelled time; their cost grows as the square of the bin size, which is why the
time per halo grew with the bin size (V0 anomaly A1).

## What the tools do

| tool (wrapper name = `fast_tools_cli_v2.py` subcommand) | reproduces | writes |
|---|---|---|
| `prepare_parallel` | `pipeline.py --stage prepare`: F1 parallel profile table (only if `fitting_inputs.hdf5` is absent), then the UNCHANGED `prepare_inputs.prepare` with three helpers replaced during the call | `00SS/fitting_inputs.hdf5` (weights/, views/), `radius_comparison.json`, `stack_statistics.hdf5` (same markers as the standard stage and the F1 tool) |
| `stack_statistics` | the `stack_statistics.hdf5` that `prepare` of the given runner would write, from an EXISTING `fitting_inputs.hdf5` opened read-only, for the fit binning recorded in `radius_comparison.json` | a NEW file (`--out`, never the live product) + per-bin summary JSON (`--summary`) |
| `fast_merge`, `fast_conservation` | BB F1 tools, byte-identical copies of `fastmerge_v2.py`, `conservation_fast_v2.py`, `fast_common_v2.py`, `prepare_parallel_v2.py` | as F1 |

The three replacements (`stackstats_fast_v2.py`; symbols in its docstring):

1. `read_rows` -> `RowCache`: the first request for a dataset calls the original `read_rows` once for every halo with
   log10 M200c >= the lowest bin edge (12.7) and keeps those rows (2.29 GiB at z = 0, cap `--cache-gib`, LRU); later
   requests are served by numpy indexing (identical stored float64 values). 11 whole-dataset reads instead of 340 (z = 0) or 184 (z = 2).
2. `save_views` -> `save_views_fast`: same statements; haloes/* read whole once, each view column assembled in memory
   (NaN, then the bins in the same order) and written once after the dataset's `ds[:] = NaN`.
3. `stack_products` -> `stack_products_fast`: same statements; `sort_columns` once per bin (shared by the two
   weightings); a jackknife/bootstrap replicate computes only the three statistics that are kept (mean, median,
   median_nonzero) with the same floating-point operations: `mean = (u @ v)/U`; the medians from the sequential
   cumulative weight sums along the contiguous halo axis of column-major copies of the presorted arrays, the lower/upper
   middle index by `searchsorted` (equal to the first-index `argmax` of the serial code because the cumulative sums are
   non-decreasing). The same rng draws in the same order; `lau_covariance` (S5 or C1, whichever runner) is called
   unchanged.

`check_runner_sp` hashes the source text of every reproduced runner function (`prepare_inputs.read_rows, save_views,
stack_products, prepare`; `postrules.stack_with_errors, stack_estimates, weighted_quantiles, sort_columns`;
`validated_sources_sp.json`, identical in the S5 and C1 runners) and refuses a runner where one differs; the F1 check
(`fast_common_v2.check_runner`) also runs. A runner revision that changes one of them needs a new bitwise gate.

## Gate (full census, two stage-0 outputs)

0077 (z = 0, 2,547,008 haloes, 12 fit bins up to 97,982 haloes) and 0037 (z = 2, 2,114,800 haloes), C1 runner
(receipt `runner_c1_laucov_20261126T094139Z.sha256`), fast `prepare_parallel` on a gate root (links to the stage-0
inputs + an exact copy of `fitting_inputs.hdf5`), one process:

* `fitting_inputs.hdf5` (weights/, views/, haloes/, edges: every value; the 12 large per-halo datasets: every stored
  chunk byte), `radius_comparison.json` (every leaf except the 18 expected C1/hash leaves) and the non-covariance part of
  `stack_statistics.hdf5` (1,838 datasets at 0077) equal the stage-0 serial products bit for bit;
* the whole `stack_statistics.hdf5` (covariance included) equals the C1 file of BB RG2_cov_regen (covariance-only
  regeneration) and the C1 per-bin summaries equal RG2's; for 0037 the file is byte-identical (sha256 7c1dea36...) to a
  full serial C1 `stack_products` run on the stage-0 inputs;
* `stack_statistics` (stack-only) on the stage-0 root gives a byte-identical file at both outputs.
* Speed (rest of prepare, wall): 0077 22.81 h -> 1131 s (x73), 0037 4.44 h -> 613 s (x26); peak RSS 3.84 / 1.56 GiB
  (one process; the cache dominates). CPU of the whole fast stage 1239 / 660 s including the pre-check hashes.
* Unit tests `test_stackstats_fast.py` (9) pass; 6 of 6 mutants are caught; a mini serial-vs-fast run of the whole r+
  block of `prepare` on a 9,051-halo subset of 0037 gives identical JSON (54,482 leaves), basis and stack file.

## Commands (on maas, under guarded_run.py, nice 19)

```bash
FT=/net/schelde/data2/nagainis/HalfDome_runtime/BB_shell_base_preflight_20261109/fast_tools_v2
$FT/prepare_parallel --root R --snapshot S [--procs 4] [--cache-gib 8]     # same arguments as the F1 tool (+ --cache-gib, --chunk)
$FT/stack_statistics --root R --snapshot S --runner D --config C --out NEW.hdf5 --summary NEW.json --receipt J
$FT/fast_merge --root R --snapshot S --procs 4 ;  $FT/fast_conservation --root R --snapshot S --procs 4     # F1, unchanged
```
`--runner` (default R/code/fullsnap_production_v2) and `--config` (default its config.json) as in F1; the config's
output_root must equal R. Receipts: R/logs/fast_tools/00SS_<tool>.json (stack_statistics: ..._stack_statistics_<UTC>.json)
unless `--receipt` is given; the prepare receipt has per-step wall/CPU (`rest_of_prepare.steps`) and the cache statistics.
`--procs` only matters when the profile table is built (F1 workers); the rest of prepare is one process.

## How lanes use it (stage 2, L1_m8)

* The lane driver runs `bash <fast_dir>/prepare_parallel --root R --snapshot S --procs P --runner <campaign runner>
  --config <campaign config>` when `<fast_dir>/FAST_READY.json` says ready and every file matches `<fast_dir>/SHA256SUMS`.
  Use the driver copy of BB FT2_fast_tools_v2_enable (`tests/FT2_fast_tools_v2_enable/code/lane_driver.py`, or a later
  copy of it): its duplicate-process guard also recognises `fast_tools_cli_v2.py` and its `--fast-dir` defaults to
  `fast_tools_v2`, which gives the fast merge (unchanged F1) and the fast prepare (F1 basis + SP rest). The older copies
  (LAUNCH_stage0, ST1) must not be pointed here: their guard does not see a running v2 tool (SP_stackstats_speedupc_check
  must-change 1). `FAST_READY.json` was set ready on 2026-12-02 by BB FT2 after that fix, for L1-size outputs only.
* Not yet for L2p8-size outputs: the memory guidance below must first be corrected (SP_stackstats_speedupc_check
  must-change 2: peak of the rest of prepare is about cache + 60 B x n_bin x n_columns, 288 columns; a 2.2e6-halo bin needs
  about 38 GB).
* Memory for the driver's admission: the rest of prepare is one process; peak 3.84 GiB at z = 0 for L1 boxes (cache
  2.29 GiB for 265,402 haloes >= 10^12.7). L1_m8 has the same box, so the memory is about the same ONLY with the same
  binning (lowest stacked edge 10^12.7) and the same storage grid; a finer grid or a lower minimum mass (both planned for
  L1_m8, DECISIONS_20261116) needs the per-largest-bin memory check of SP_stackstats_speedupc_check must-change 2 first; an L2p8 (2.8 Gpc) output has about 22x more haloes: keep `--cache-gib` <= 8 (LRU eviction falls back to
  the original reads, still exact) or raise the lane RSS stop accordingly. Basis workers as F1 (0.4 GiB each).
* Runner: a stage-2 / L1_m8 campaign deploys the C1 runner (or later) as its campaign runner; the tools refuse a runner
  whose reproduced functions differ from the validated texts. With the S5 runner (stage 0/1) the tool reproduces the S5
  product (S5 covariance), exactly as the standard stage would.
* C1 covariance for existing products: BB RG2_cov_regen regenerated the covariance in place for the stage-0 outputs and
  0017/0027 (S5 originals deleted after its check). Stage-1 0075 (prepare still running on the S5 runner) needs the same
  afterwards: RG2's `regen_lau_covariance.py` (covariance-only, in place, with backup) or `stack_statistics --runner <C1
  runner>` into a new file followed by a separately checked swap. `stack_statistics` never rewrites fitting_inputs.hdf5,
  so the fitting_inputs -> radius_comparison/checkpoint_conservation hash chain stays intact.
