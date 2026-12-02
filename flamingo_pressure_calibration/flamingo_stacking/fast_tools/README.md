# Fast exact tools (fast_tools_v2)

`fast_tools_v2/` is a byte copy of the deployed directory
`/net/schelde/data2/nagainis/HalfDome_runtime/BB_shell_base_preflight_20261109/fast_tools_v2` on STRW maas. It was
fetched read-only on 2026-12-02, after that day's scope correction (16:03Z), and nothing in it was edited. Its
`README.md` (the tools' own documentation) is part of its checksum list and stays unchanged; this file is the
package-level note.

| File | sha256 |
|---|---|
| `fast_tools_v2/README.md` | `533993cf27a5547187c66690db82b09f7a130f58e49c02585c7ff078439c634c` |
| `fast_tools_v2/SHA256SUMS` (15 files: README, 4 wrappers, 10 Python/JSON files) | `8caa8ffc3021d701771e67ed4b531764528161031d574275744afc467ffbce90` |
| `fast_tools_v2/FAST_READY.json` (the deployed flag, `enabled_utc` 20261202T155117Z) | `c0a81ddf255fa726a063ab830b7e9125e70d0e242f2e53cdd1026f5d72a7e805` |

`cd fast_tools/fast_tools_v2 && sha256sum -c SHA256SUMS` passes for all 15 files. The three `DEPLOY_CHECK_*.txt`
files are the deployment's own `sha256sum -c` outputs.

## What they do

The tools reproduce runner stages exactly, only faster:

| Tool | Reproduces | Cost on maas |
|---|---|---|
| `fast_merge` | `pipeline.py --stage merge`, with partitions in parallel | Stage 0 measured 4.49-11.89 h wall with 1-2 processes, as the load admission allowed (`BB V0_stage0_verify/RESULTS.json:derived.merge_wall_h`, `derived.merge_procs`). V0's model gives 2.34-3.19 h with 4 processes, against 9.61-13.1 h for the standard stage (`derived.merge_F1_fast4_h`, `derived.merge_L0_standard_h`). |
| `prepare_parallel` | `pipeline.py --stage prepare`: a parallel `fitting_inputs.hdf5` basis, then the unchanged `prepare_inputs.prepare` with three helpers replaced (row cache, in-memory views, shared sorting) | Basis 1.42-3.81 h measured in stage 0 (`derived.basis_wall_h`). Rest of prepare: 0077 went from 22.81 h to 1131 s and 0037 from 4.44 h to 613 s, peak RSS 3.84 / 1.56 GiB (`BB SP_stackstats_speedupc_check/RESULTS.json:timing.0077`, `timing.0037`). |
| `stack_statistics` | `stack_statistics.hdf5` of a given runner, from an existing `fitting_inputs.hdf5` opened read-only, written into a NEW file | Peak RSS 2.48 GiB at 0077 (`FAST_READY.json:measured_peak_rss_GiB_info_only.stack_statistics`) |
| `fast_conservation` | the conservation check of `cleanup_checkpoints.py --verify-only` | Not used by the lane driver, which runs fast tools only for merge and prepare. V0's model gives 1.13-1.55 h with 4 processes; the standard check measured 3.03-3.67 h (`derived.conservation_F1_fast4_h`, `derived.conservation_wall_h`). |

The tests that built and gated these tools are BB F1_fast_merge_prepare (merge and basis) and BB SP_stackstats_speedup
(rest of prepare). Their gates are in the tools' own README.

Before running, every tool checks the runner. `fast_common_v2.check_runner` and `stackstats_fast_v2.check_runner_sp`
hash the source text of every runner function they reproduce, and the tool refuses a runner where one differs. The
runner copy in this package (`runner/`) is the one they were gated against (BB C1 / RG2 state;
`runner/COPY_NOTE.md`); `tests/test_tools.py:Package.test_fast_tools_accept_runner_copy` runs both checks on it.
A runner change to `prepare_inputs.read_rows`, `save_views`, `stack_products`, `prepare` or
`postrules.stack_with_errors`, `stack_estimates`, `weighted_quantiles`, `sort_columns` needs a new gate.

## Scope

From `FAST_READY.json:scope`: "L1_m9-size lanes: L1 (1 Gpc) outputs with the v2 binning (lowest stacked edge 10^12.7)
and the 109-shell storage grid (L1_m9 stages, L1_m9 feedback variations)".
- L1_m8 is covered only with the same binning and storage grid.
- A finer grid, a lower minimum stacked mass, or any L2p8-size output first needs the per-largest-bin memory check
  of `BB SP_stackstats_speedupc_check`, must-change 2. Its estimate of the rest of prepare is about
  cache + 60 B x n_bin x 288 columns: a 2.2e6-halo bin needs about 38 GB.
- Use them only through the FT2 lane driver (`lane_driver/`). Older driver copies do not recognise a running v2 tool.

## Cluster paths in these tools

The main README lists every machine-specific value of the package in one place (`../README.md`, section 11,
"Paths to adapt"). For the fast tools in detail (do not edit the files, override the values):

| Where | Value | How to change without editing |
|---|---|---|
| wrappers `prepare_parallel`, `stack_statistics`, `fast_merge`, `fast_conservation`, line 6 | `PY=${FAST_TOOLS_PYTHON:-/home/nagainis/HalfDome/flamingo_pressure_calibration/profile_test_L1_m9_0077_20261007/venv/bin/python}` | `export FAST_TOOLS_PYTHON=/path/to/python` (needs numpy, h5py, scipy and psutil, the modules the runner imports; the venv on maas has them) |
| `fast_tools_cli_v2.py --runner` | default `ROOT/code/fullsnap_production_v2` (ROOT = `--root`) | pass `--runner <path to runner/fullsnap_production_v2>` and `--config <config>` (the config's `output_root` must equal `--root`) |
| `FAST_READY.json:tools_dir` | `/net/schelde/.../fast_tools_v2` (the lane driver runs `<tools_dir>/<tool>`) | when you deploy the tools elsewhere, write a NEW flag file in the new directory with your `tools_dir`. `FAST_READY.json` is not in `SHA256SUMS`, and the driver checks only `sha256sums_sha256` against `SHA256SUMS`. Without `tools_dir`, the driver uses `--fast-dir`. |
| `FAST_READY.json:ready` | `true` | set `false` (or remove the file) to make the lane driver use the standard stages |

The tools run under `guarded_run.py` at nice 19, as the runner does (`pipeline.guard()` refuses otherwise on maas).
