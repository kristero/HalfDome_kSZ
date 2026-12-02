# Lane driver

`lane_driver.py` runs ONE output (one snapshot, called a "lane") through the runner's seven stages, one stage at a
time, and can be restarted at any point. It is a byte copy of the FT2 driver
(`BB FT2_fast_tools_v2_enable`, 2026-12-02), which itself is the stage-0 driver (`BB LAUNCH_stage0`, sha256
e473723e...) with two changes: it recognises the v2 fast-tool CLI as a running process of ours, and `--fast-dir`
defaults to the `fast_tools_v2` directory. Nothing in this copy was edited.

| File | sha256 |
|---|---|
| `lane_driver.py` | `d7af0929fa3e2c27467cb51de2e5406a46f8b2527270c18f5772c3f24c6e6600` |

`cd lane_driver && sha256sum -c SHA256SUMS` checks it.

The driver is optional. `run_campaign.py --run` in the runner does the same work for several snapshots in one process
(`runner/fullsnap_production_v2/README.md`). The driver adds restartable lanes, one guarded receipt per stage, and the
fast tools at merge and prepare.

## What it does

The module docstring (`python -B lane_driver.py --help`) is the full description. In short, for snapshot S:

1. It runs `run_campaign.py --config C --snapshots S --plan`, checks that the plan has the seven stage commands in the
   expected order (`catalogue`, `extract`, `merge` of `pipeline.py`; `extract`, `merge` of `gas_grid.py`; `prepare`;
   `cleanup_checkpoints.py`), and runs them in that order.
2. Before each stage it applies the checks of `run_campaign.py --run`, with the runner modules imported read-only:
   - catalogue, extract and merge are skipped when `extraction_verification.json` passed for the current identity
     and `shell_sums.hdf5` hash;
   - grid and grid merge are skipped when `gas_grid_verification.json` passed for the current grid identity and
     `gas_grid.hdf5` hash;
   - prepare is skipped when `radius_comparison.json` matches the current `fitting_inputs.hdf5`, raw, catalogue and
     prepare-code hashes; cleanup when `checkpoint_conservation.json` passed for the current hashes;
   - every stage that runs needs the preflight admission; extract needs one file-gate receipt.
3. Every stage runs under the runner's `guarded_run.py` (process-tree RSS stop, one JSON receipt per stage in
   `<output_root>/logs/lane_S/`). A load or memory refusal of `guarded_run.py` is retried every `--fast-poll-s`
   for up to `--admission-wait-s`. A transient failure (scratch or memory guard) is retried after `--retry-wait-s`,
   at most `--max-retries` times.
4. At merge and prepare it reads `<fast-dir>/FAST_READY.json`:
   - `ready: true`: it runs the fast tool (`fast_merge` or `prepare_parallel`) with 4, 2 or 1 processes, as the
     memory and load admission below allows;
   - `ready` not true: it runs the standard stage;
   - no file: it polls every `--fast-poll-s` for up to `--fast-wait-s`, then runs the standard stage.

   A failed fast stage falls back to the standard stage, unless it left a merged product without a passing
   verification. The lane then stops.
5. It logs every decision to `<output_root>/logs/drivers/lane_S.log` and keeps
   `<output_root>/logs/drivers/lane_S_status.json` (state, stage, path used, receipts, restart command).

**Fast-tool admission** (`Driver.choose_procs`). p workers are admitted when all three hold:
- MemAvailable - R_m - (p w + m) >= FLOOR + MARGIN;
- the RSS of all our processes + R_m + (p w + m) <= BUDGET;
- load1 + R_l + (p - 1) < LOAD_MAX.

Here w and m are the worker and main-process RSS, taken from `FAST_READY.json` or `DEFAULT_MEM`. R_m and R_l are the
memory and the extra workers reserved by other lanes in the last 300 s. The constants are module-level, measured on
STRW maas (48 cores, 187 GiB):

| Constant | Value | Meaning |
|---|---|---|
| `FLOOR_GiB` | 22.4 | `guarded_run.py` machine floor, max(5 GiB, 0.12 x 187 GiB) |
| `MARGIN_GiB` | 20.0 | extra free RAM required before adding workers |
| `LOAD_MAX` | 36.0 | 0.75 x 48 cores, `guarded_run.py`'s own limit |
| `BUDGET_GiB` | 112.0 | budget for all our processes together (AK/AH tree guard) |

On a different machine these constants are wrong. Lower `--max-fast-procs` (1 disables parallel workers) rather than
editing the file.

## Arguments

| Argument | Default | Meaning |
|---|---|---|
| `--runner` | required | the runner directory, e.g. `runner/fullsnap_production_v2` of this package |
| `--config` | `<runner>/config.json` | the configuration (write your own with `tools/configure.py`) |
| `--snap` | required | snapshot number, e.g. 77 |
| `--python` | the Python running the driver | Python for the stages (numpy, h5py, scipy, psutil; numba for the gas grid). The driver itself imports `pipeline` and `gas_grid`, so its own Python needs the same modules. |
| `--receipt` | `runner_s5_schema5_20261126T061928Z.sha256` | runner checksum file, resolved as `<runner>/receipts/<value>`. **With this package pass `--receipt ../../PACKAGE_SHA256SUMS`** (see below). |
| `--fast-dir` | `/net/schelde/data2/nagainis/HalfDome_runtime/BB_shell_base_preflight_20261109/fast_tools_v2` | directory holding `FAST_READY.json` |
| `--rss-stop-gib` | 16 | `guarded_run.py` RSS stop for standard stages |
| `--fast-rss-cap-gib` | 32 | upper limit of the RSS stop for a fast tool (1.25 x its memory bound, at least `--rss-stop-gib`) |
| `--max-fast-procs` | 4 | most fast-tool processes |
| `--fast-wait-s`, `--fast-poll-s` | 7200, 600 | wait for a missing `FAST_READY.json` |
| `--admission-wait-s` | 86400 | longest wait for a guarded_run admission (polled every `--fast-poll-s`) |
| `--retry-wait-s`, `--max-retries` | 900, 3 | retries after a transient failure (`TRANSIENT` messages) |
| `--dry-run` | off | plan plus every pre-stage check on the real output; runs no stage |

**Receipt.** The driver refuses to start unless every file listed in the receipt has the listed sha256
(`Driver.check_runner`). Its default receipt belongs to the stage-0 runner state of 2026-11-26. Six files have changed
since then (`runner/COPY_NOTE.md`), so with the default this copy stops with "runner files differ". The receipt path is
joined to `<runner>/receipts/`, so `--receipt ../../PACKAGE_SHA256SUMS` points to `runner/PACKAGE_SHA256SUMS`, and its
`../fullsnap_calibration/` entries resolve to the legacy modules. An absolute path also works. The test
`tests/test_tools.py:Package.test_lane_driver_receipt_check` calls the driver's own `check_runner` with both receipts:
the package receipt passes (48 files) and the default one stops.

The restart command that the driver writes into its status file does not repeat `--receipt`. Add it again when you
restart.

## Usage (on STRW maas)

```bash
R=/path/to/output_root                      # = config output_root
PKG=/path/to/flamingo_stacking
PY=/path/to/venv/bin/python
mkdir -p $R/logs/drivers
setsid nohup nice -n 19 $PY -B $PKG/lane_driver/lane_driver.py \
    --runner $PKG/runner/fullsnap_production_v2 --config $PKG/my_config.json \
    --receipt ../../PACKAGE_SHA256SUMS --fast-dir /path/to/deployed/fast_tools_v2 --snap 77 \
    > $R/logs/drivers/lane_77.out 2>&1 < /dev/null &
```

- On maas the driver refuses to start without `nice -n 19`.
- One lane per snapshot. A second driver for the same snapshot, or another process of ours already working on it,
  makes the driver exit.
- Stop a lane cleanly with `kill -TERM <driver pid>`: the driver stops the running stage's process group, then exits.
  The same command restarts it, and finished work is reused.
- Run `--dry-run` first: it prints the plan, the skip flags and every admission check as JSON.
- The fast tools need a `FAST_READY.json` in `--fast-dir` whose `tools_dir` points to where the tools are on your
  machine (`fast_tools/README.md`, "Cluster paths in these tools"). The shipped flag points to the November deployment
  on `/net/schelde`; where that directory does not exist, the driver logs "missing" and runs the standard stage. Without
  any flag the driver waits `--fast-wait-s` and then uses the standard stages. Set `--fast-wait-s 0` to skip the wait.
- The driver passes `--runner` and `--config` to the fast tools, and the tools require the config's `output_root`.

## Cluster paths in the driver

These values are also in the package's single list of machine-specific values (`../README.md`, section 11,
"Paths to adapt").


| Where | Value in the code | How to change without editing |
|---|---|---|
| `--fast-dir` default | `/net/schelde/data2/nagainis/HalfDome_runtime/BB_shell_base_preflight_20261109/fast_tools_v2` | pass `--fast-dir` |
| `--receipt` default | `runner_s5_schema5_20261126T061928Z.sha256` (fails for this copy) | pass `--receipt ../../PACKAGE_SHA256SUMS` |
| `FLOOR_GiB`, `MARGIN_GiB`, `LOAD_MAX`, `BUDGET_GiB` | maas values | `--max-fast-procs 1`; the standard stages use only `guarded_run.py`'s own admission |
| output logs | `<output_root>/logs/drivers/`, `<output_root>/logs/lane_S/` | follow the config's `output_root` |

Not included: the stage-1 precondition script (`st1_preconditions.py`) and the stage-0 supervisor of the BB launch.
They are specific to the maas campaign of November 2026.
