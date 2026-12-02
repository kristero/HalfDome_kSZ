# VR1 route plan: FLAMINGO v2 stacked-profile extraction, L1_m9 fgas-8sigma, on STRW leukermeer

**Status: NOT LAUNCHED.** The route is built, deployed and gated (G1, G2, G3 below), and its independent verification has
passed (`verify/vr1_verify_results.json`, all_passed true). Before the launch:

1. Book leukermeer (16 cores, about 160 GB) in the group sheet.
2. Get the user's go.
3. Settle the open decisions at the end of this file.

## 1. What runs where

| item | value (plan `code/vr1_fgas8_production.json`) |
|---|---|
| run | `L1000N1800/HYDRO_STRONGEST_AGN` (hypernova) = COSMA `FLAMINGO/L1_m9/fgas-8sigma` (yml `flamingo_L1000N1800_hydro_strongest_agn.yml`; `LS8_fgas-8sigma` is a different run) |
| outputs (T3r grid) | 0077, 0075, 0073, 0071, 0067, 0062, 0057, 0047, 0037, 0017 |
| particles | 0077 from hypernova (symlinks to the compressed chunks: the only grid output with full particles there); 9 outputs streamed from COSMA as gas-only replicas, one chunk at a time |
| SOAP-HBT | hypernova symlink for 0077, 0075, 0067, 0057, 0047, 0037, 0017; COSMA whole-file download for 0073 (39.49 GB), 0071 (40.25 GB), 0062 (45.31 GB) |
| HBT membership | COSMA whole-file downloads for every output: 64 files of about 12.5 GB, staged before preflight. They are deleted with a receipt after the output's tail is complete, because the runner identity records each file's size and mtime. The mtime is set to COSMA `last_modified`, so a re-download gives the same identity |
| X-ray | option (a) `chunk_values`: the COSMA top has only the `PartType0/XrayLuminosities` auxiliary-file link removed (hypernova tops have no links) |
| runner | `/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8/code/fullsnap_production_v2`. 32 files equal to receipt `runner_vr1_fgas8_20261202T173718Z.sha256` (sha256 7a320a84…), which equals RG2 except `test_contract.py`; legacy modules 3/3 in `../fullsnap_calibration`. fast_tools_v2 `check_runner` and `check_runner_sp` accept this runner |
| route code | `/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8_route/code` (= `VR1/code`, manifest `receipts/route_code_deploy_*.sha256`) |
| products | `/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8/00SS` (leukermeer local /data2) |
| state, receipts, mirror, logs | `/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8_route/{state,receipts,mirror,logs}` |
| replicas, extraction scratch | NVMe `/data1/nagainis_fgas8_replicas/SSSS`, `/data1/nagainis_fullsnap_v2_fgas8` |
| locks, COSMA slots | `/tmp/nagainis_vr1_fgas8_locks`, `/tmp/nagainis_cosma_slots` (4 flock slots = the AW cap) |
| tails | FT2 lane driver copy (`lane_driver.py`, generalised), with fast tools from `W/fast_tools_v2` (FAST_READY ready, SHA256SUMS 8caa8ffc…, at most 4 fast processes per tail) |

The booking limits come from the plan `limits`:

- `max_busy_procs` 16: busy python processes of ours. The waiting wrappers (supervisor, task wrappers, guarded_run, lane drivers, status writer) are not counted.
- `ours_rss_cap_gib` 150.
- Memory floor and load limit follow guarded_run's machine rule. On leukermeer the floor is max(5, 0.12 × MemTotal) = 60.4 GiB and the load limit is 0.75 × 128 = 96.
- COSMA: `n_slots` 4, `max_builds` 2 × `streams_per_build` 2. Membership and SOAP staging use 2 streams from the same pool.
- Chunk tasks: `max_tasks_alone` 12.
- Verification: `max_verifies` 2 at `verify_rss_gib` 28 (G1 measured a 23.2 GiB peak; 24 before the VR1c check).
- `max_tails` 2.
- `max_replicas` 6.
- Free-space floors: `replica_min_free_gib` 60 on /data1 and `output_min_free_gib` 4000 on /data2. The runner's own extraction admission needs 3,614 GiB.

## 2. Gate results (2026-12-02; leukermeer, nice 19, at most 4 busy processes of ours)

All gate numbers below come from `out/fetched/...` receipts (see `RESULTS.json`).

**G1 passed.** Output 0077: particles and SOAP from hypernova, membership from COSMA; supervisor run with `--files 17 --no-tail`, which exited COMPLETE.

| step | wall s | CPU s | peak RSS GiB |
|---|---|---|---|
| COSMA setup | 1.0 | 0.3 | 0.07 |
| membership (64 files, 12,792,197,134 B, 148.3 MB/s, 2 streams) | 86.8 | 35.9 | 0.10 |
| mirror setup | 3.2 | 2.9 | 0.48 |
| preflight | 4.2 | 3.3 | 0.42 |
| catalogue (full census, 2,664,306 haloes) | 54.5 | 53.5 | 1.46 |
| extract chunk 17 | 241.5 | 238.5 | 3.07 |
| grid chunk 17 | 127.4 | 115.6 | 0.94 |
| verify chunk 17 | 70.4 | 70.0 | 23.19 |

Content gate (SOAP aperture): 35,436 haloes, median \|Y/Y200−1\| = 3.43e-4 (limit 1e-3), p99 = 3.01e-3 (limit 0.05).

The independent recomputation reads `ComptonYWithoutRecentAGNHeating` directly from SOAP and gives the same n, median and p99.

**G2: 9 of 10 fields are bitwise equal.** The test streams the ten v2 gas fields of 0077 chunk 17 from COSMA exactly as the route does (gate B build), then compares them with the hypernova chunk.

- Build: 104.6 s wall, 6,858,087,348 B decoded in 390 requests of 2^21 rows on 2 streams, 73.0 MB/s. Wire bytes: 6,865,324,558 B. The window check passed.
- Bitwise equal to the hypernova chunk: Masses, Densities, SmoothingLengths, ComptonYParameters, ElectronNumberDensities, Temperatures, LastAGNFeedbackScaleFactors, StarFormationRates and the XrayLuminosities chunk values (all 3 columns). Dataset attributes are also equal.
- **Coordinates differ** by at most 2 ulp: 99.2 M of 244.9 M elements, \|Δ\| ≤ 2.27e-13 cMpc. The stored values are quantised at 1e-5 cMpc (scale-offset filter, D = 5).
- This is the COSMA server's scale-offset decoding. Local HDF5 1.14.2 and HDF5 2.0.0 both reproduce the hypernova values. BB G1 step 6 and G1c B1 already found the same effect.

**End-to-end consequence.** Gate A (hypernova particles) and gate B (COSMA replica) were compared for chunk 17:

- rows, counts and the catalogue are bitwise equal;
- the float sums differ at 6.9e-15 (relative, element-wise), the X-ray sums at 3.8e-15 and the noise sums at 3.4e-15;
- the gas mesh differs at 8.7e-15 of the maximum node and the mesh sums at 5.5e-16.

**G3 (numbers only; the runner was not changed).**

- **(a) Aggregate COSMA throughput.** Coordinates were read in 2^21-row slices (50 MB requests), about 30 s per case:
  - 1 stream: 74.4 MB/s;
  - 2 streams: 152.1 MB/s;
  - 4 streams: 254.6 MB/s.

  A route build of all ten fields reaches only 73.0 MB/s on 2 streams. Its 4-byte fields arrive as 8 MB requests, and a request costs about 0.37 s plus bytes / 170 MB/s (fit to the two measurements).
- **(b) Content-Encoding and wire bytes.** No Content-Encoding is ever sent, for any Accept-Encoding, on slices or on `/download`. Wire bytes / decoded bytes = 1.00103 for slices and 1.00008 for whole files. `/download` ignores Range requests, so a download cannot resume.
- **(c) ROSAT-only X-ray slice.** `XrayLuminosities[a:b, 2]` (ROSAT only) works and equals column 2 of a full read, at 0.3333 of the wire bytes. This could save 16 of the 84 B per particle (about −19 % of COSMA bytes). It would need a replica that the runner still reads correctly (NamedColumns), which means a route change and a re-gate; it is not done.
- **(d) Extract and grid from the /data1 replica vs the compressed hypernova chunk** (chunk 17, CPU s):

  | task | replica | hypernova chunk |
  |---|---|---|
  | extract | 141.2 (145.0 s wall) | 231.5 (241.5 s wall) |
  | grid | 48.7 | 111.6 |

  Decoding on hypernova costs 153 CPU s per chunk (1.88 µs per particle). Scratch peak: 1.88 GB per extraction.
- **(e) Other checks:**
  - leukermeer is 3.9× faster per process than maas on the same task (extract 0.257 and grid 0.263 of the maas CPU, decode route);
  - verify uses a 23.2 GiB peak RSS. The supervisor now admits verification by memory; this is a route fix, not a runner change;
  - the probe venv (h5py 3.16, HDF5 2.0) reads the SOAP columns and membership used for the window checks;
  - the membership whole-file route needs 12.79 GB for 0077, against 3.3× that to stream `PartType0/GroupNr_bound` alone.

**COSMA bytes for all gates:** 33.400 GB on the wire, within the 40 GB budget. It splits as:

- gate A membership: 12.793 GB;
- gate B setup and build: 6.871 GB;
- G3a: 13.614 GB;
- probes and listings: 0.12 GB;
- preconditions: 0.25 MB;
- unmeasured listings: 0.17 MB, recorded as estimates.

The ledgers are `W/tests/VR1_fgas8_leukermeer_route/probe_ledger.jsonl`, `vr1_gate/{A,B}/receipts/cosma_ledger.jsonl` (process_total lines) and the preconditions ledgers.

**Deletion.** Everything raw that we created has been deleted with receipts:

- the gate B replica (6,870,355,912 B; `vr1_gate/B/receipts/deletion/0077_017.json`);
- the gate A membership (64 files, 12,785,897,486 B; `vr1_gate/A/receipts/deletion/0077_inputs.json`);
- the stub, top copies and diagnostic decodes (`vr1_gate/cleanup/*.json`).

`/data1/nagainis_vr1` is empty. The gate products `vr1_gate/{A,B}_out` (749 MB each) are kept for review.

## 3. Expected cost for the 10-output run on 16 cores (`out/cost_model.json`, model `code/model/cost_model.py`)

The per-output chunk-phase CPU is the measured leukermeer chunk-17 CPU scaled by the maas per-output totals for the same route. Sources: `out/maas_reference.json`, the fiducial campaign.

| output | particles / SOAP | chunk-phase CPU h (extract + grid + verify + build) | COSMA GB (particles + membership + SOAP) | streaming h at 146–122 MB/s |
|---|---|---|---|---|
| 0077 | hypernova / hypernova | 7.34 (4.09 + 1.93 + 1.32 + 0) | 12.8 (membership only) | 0 |
| 0075 | COSMA / hypernova | 5.09 | 452.3 | 0.84–1.00 |
| 0073 | COSMA / COSMA | 5.22 | 492.9 | 0.84–1.00 |
| 0071 | COSMA / COSMA | 5.27 | 495.5 | 0.84–1.01 |
| 0067 | COSMA / hypernova | 5.30 | 458.8 | 0.85–1.01 |
| 0062 | COSMA / COSMA | 5.32 | 509.9 | 0.86–1.03 |
| 0057 | COSMA / hypernova | 5.33 | 468.6 | 0.87–1.04 |
| 0047 | COSMA / hypernova | 5.14 | 478.0 | 0.89–1.06 |
| 0037 | COSMA / hypernova | 4.88 | 485.5 | 0.90–1.08 |
| 0017 | COSMA / hypernova | 3.86 | 493.7 | 0.92–1.09 |
| **total** | | **52.8 CPU h** | **4,348 GB** (4,098 particles + 125 membership + 125 SOAP) | **7.8–9.3 h** |

**Chunk phase.** It is COSMA-bound: 8.1–9.9 h wall at 2 concurrent builds (4 streams). On average it needs only 5.3 of the 16 cores.

- 0077 runs on CPU from the start, in about 0.7-1.5 h (12 readers of the compressed hypernova chunks over NFS; VR1c h).
- Each COSMA output then takes about 0.9–1.2 h (COSMA-bound 0.94 h; the `max_replicas` 6 cap with a 391 s replica lifetime gives 1.16 h; VR1c d).

**Tails** (merge, grid merge, prepare, conservation) were not measured on leukermeer, because a tail needs a complete output.

- maas stage-0 lane walls: 6.3–8.3 h per output. The merge term 2.3-3.2 h in `code/model/cost_model.py` is not traceable to a
  receipt (VR1c d): the receipts give 4.5-13.1 h for the stage-0 merges on a loaded maas (V0) and 0.63-1.55 h for the
  stage-1 merges (V1S).
- Scaled by the leukermeer/maas CPU ratio: 1.6–2.1 h per output. The ratio 0.257 compares one process on an idle
  leukermeer with maas at load ~36 and is optimistic; the replica-path ratios 0.444 / 0.396 are fairer (VR1c 5).
- With 2 tails at a time, the tails dominate the wall time.

**Total wall time:**

| scenario | tail per output | total wall |
|---|---|---|
| optimistic | 1.6 h | **12 h** |
| central | 4.2 h | **23 h** |
| pessimistic | 8.3 h | **43 h** |

**Disk.**

- /data2 products: about 59 GB per output, about 590 GB in total (stage 0: 530.6 GB for 9 outputs). The runner admits extraction only with 3,614 GiB free; /data2 had 28,156 GiB free on 2026-12-02.
- Transient on /data2: membership of at most 4 staged outputs (51 GB) plus SOAP downloads (125 GB in total, deleted after each tail).
- /data1: replicas at most 41 GB plus scratch of 1.9 GB per extraction (the admission reserves 9.7 GiB each); 236 GiB free.

**Memory peak.** An estimate for 8 extractions (3.1 GiB each), 3 grids (1.0 each), 2 verifies (23.2 each) and 2 tails (about 13 each) is about 100 GiB. The supervisor enforces the 150 GiB cap.

## 4. Commands

Run everything on leukermeer through `ssh.exe strw-leukermeer 'bash -s' <<'EOF' … EOF`. The login shell is tcsh, so `nice -n 19` must go through bash. Set `RT=/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8_route` and `PLAN=$RT/code/vr1_fgas8_production.json`.

**Setup (done 2026-12-02; redo only after a code change).**

- On the laptop: `bash VR1/code/st1_deploy.sh` deploys the route code and plans with a manifest check.
- `--runner` additionally deploys the runner and legacy modules. It refuses to overwrite an existing runner.

**Before the launch (each time).**

- maas must not stream from COSMA at the same time. The slot pool is per host, so the AW 4-stream cap holds only on one host. On the laptop: `ssh.exe strw-maas "pgrep -c -u nagainis -f '[h]dfstream|[s]1_cosma|[h]c_fetch'"` must print 0; pass the UTC of that check as `--maas-clear=<UTC>` (leukermeer has no ssh key for maas, so the launch script cannot check it itself; it refuses without the flag and writes it into the launch record).
- Check `df -h /data1` just before the launch: the preconditions need 218.6 of the 235.6 GiB free there (17 GiB margin). If it is short, lower `max_replicas` to 5 (frees 7.1 GiB) rather than the floor (VR1c f).
- The booking must be confirmed.

**Launch.** Run `bash $RT/code/vr1_launch.sh --maas-clear=<UTC>`. The script:

- refuses without `--maas-clear`, or if a supervisor of this plan holds its lock;
- records load, memory, disks and `ps -u nagainis` in `$RT/logs/launch_<UTC>.txt`;
- runs `st1_preconditions.py`, which must report all_passed;
- starts the supervisor (`s1_supervisor.py --plan $PLAN --tick 30`) and the status writer (600 s) detached at nice 19.

**Status.**

- `bash $RT/code/s1_status.sh $PLAN` shows the lock holder, phase and chunk counts per output, running tasks, admission notes, failures, COSMA decoded and wire bytes, disks and our processes.
- `$RT/logs/st1_status.json` is rewritten every 600 s; the history is in `st1_status.jsonl`.
- Tail lanes report in `/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8/logs/drivers/lane_S_status.json`.

**Stop.**

- `kill -TERM $(cat $RT/logs/supervisor.pid)` stops the supervisor only. Running chunk tasks finish their current chunk in their own sessions.
- To stop a tail, run `kill -TERM <driver_pid>` with the PID from `lane_S_status.json`. The driver stops its running stage.
- Hard stop of chunk tasks: `pkill -TERM -u nagainis -f "$RT/code/s1_task.py --plan $PLAN"`, then `pkill -TERM -u nagainis -f "fullsnap_v2_fgas8/code/fullsnap_production_v2/(pipeline|gas_grid).py"` and `pkill -TERM -u nagainis -f "$RT/code/s1_cosma.py"`.
- Unfinished downloads and builds are deleted with receipts at the next start.

**Restart or retry.**

- `bash $RT/code/vr1_launch.sh --maas-clear=<UTC> --resume` restarts. Every state is read back from receipts.
- After fixing the cause of a failure, `--resume --retry-failed` clears the failure marks.
- The exit codes are 2 (COSMA failure, pauses builds 10–60 min), 3 (local failure; 3 in a row gives BLOCKED_LOCAL_IO), 5 (lock held) and 75 (admission refused).

**Cleanup and deletion** (our own data only; /net/hypernova is read-only and only symlinked).

- Each gas-only replica is deleted right after its chunk's extract, grid and verification pass (`receipts/deletion/SSSS_FFF.json`). A failed verification keeps the replica for diagnosis.
- An output's staged membership and COSMA SOAP are deleted after `receipts/complete_SSSS.json` (`receipts/deletion/SSSS_inputs.json`, task `SSSS_inputsdel`).
- Unfinished downloads and builds are deleted with receipts at supervisor start.
- At the end, remove the empty folders `/data1/nagainis_fgas8_replicas` and `/data1/nagainis_fullsnap_v2_fgas8`, and `/tmp/nagainis_vr1_fgas8_locks` and `/tmp/nagainis_cosma_slots` once no lock is held.
- Products stay on leukermeer /data2. Nothing is copied from COSMA except the listed gas fields, membership and SOAP files.

## 5. Open decisions for the user

1. **Booking and go.** Book leukermeer (16 cores, about 160 GB) in the group sheet and give the go.
2. **Coordinates decoding.** The 9 COSMA-particle outputs get COSMA server-decoded Coordinates (≤ 2 ulp, product effect ≤ 1e-14 relative). This is the same as fiducial stage 1, so accepting it is the default. The alternative downloads whole chunk files and decodes them locally, giving hypernova-identical values. That costs about 25 % more COSMA bytes (about +1 TB, 548 vs 440 GB per output), about +2.7 CPU h per output to decode, and more /data1 space. It needs a route change and a re-gate.
3. **Inputs after each tail.** `delete_after_tail` = membership + SOAP is the default, which saves about 250 GB on /data2. Keeping them lets you recompute the identity without a re-download.
4. **Number of tails.** `max_tails` 2 follows the work order. Tails dominate the wall time (12–43 h). Allowing 3–4 tails once the chunk phase ends (after about 10 h) would shorten the pessimistic case to about 30 h within the 16-process cap.
5. **Gate products.** `vr1_gate/{A,B}_out` (2 × 749 MB) can be kept or deleted.
6. **Physics (not a route question).** The launch config keeps the fiducial z = 0 B32 radius references (`radius_reference_file`, `radii_fixed_across_snapshots`) for this feedback variation. Recomputed radii are written as diagnostics. VR1 changed nothing here.
7. **Possible later speed-ups** (each needs a route change and a re-gate): larger requests for the 4-byte fields (builds reach 73 MB/s per 2 streams, against 152 MB/s for 50 MB requests), and the ROSAT-only X-ray column (−19 % COSMA bytes).

## 6. Independent check VR1c and the changes after it (2026-12-02)

`tests/VR1_fgas8_leukermeer_routec_check/` (separate agent, own code, RESULTS.json): every verdict PASS or PASS with
note, no must-change item. It recomputed the gates from the receipts (G1 median 3.4296e-4, p99 3.0079e-3 over 35,436
haloes; G2 9/10 fields hash-equal, Coordinates <= 2 ulp; A vs B sums <= 6.9e-15), the COSMA ledger (33.40 GB) and the
cost model (52.76 CPU h chunk phase, 4,348 GB, 12.2/22.9/43.4 h scenarios). Its own range on leukermeer: CPU 96-191 h
(central about 120 h), wall 10-38 h (central 13-20 h); booking 16 cores, 160 GB, 3 days, /data2 about 1 TB used (the
admission needs >= 4 TB free), /data1 about 0.1 TB.

Should-change items and what was done (main session, 18:50-18:55Z; receipts/before_check_fixes_*.sha256 holds the
hashes before the edits):

| item | change |
|---|---|
| a | `s1_supervisor.py`: the busy-process count of the tick is kept in `self.m` and `launch()` adds 1 per launch, so particle builds cannot exceed `max_busy_procs` within a tick |
| b | plan `limits.verify_rss_gib` 24 -> 28 |
| c | plan `expected_redshift` (T3r grid: 77 0, 75 0.1, 73 0.2, 71 0.3, 67 0.5, 62 0.75, 57 1.0, 47 1.5, 37 2.0, 17 3.0); `s1_local.make_config` refuses a header redshift more than 1e-3 away |
| d, h | section 3 text: merge term untraceable (V0 4.5-13.1 h, V1S 0.63-1.55 h), replica cap 1.16 h per output, 0077 phase 0.7-1.5 h; the cost-model code is unchanged |
| e | the six VR1 probe leftovers in leukermeer /tmp (ours) removed 18:53Z |
| f | pre-launch `df /data1` step in section 4 |
| g | `vr1_launch.sh` requires `--maas-clear=<UTC>` (laptop-side check, logged); an ssh check from leukermeer is impossible (no key for maas: "Host key verification failed") |
| i | `st1_deploy.sh`: scratch `${TMPDIR:-/tmp}/vr1_deploy_$$` instead of a laptop session path |

Redeployed 18:52:54Z (`receipts/route_code_deploy_20261202T185254Z.sha256`, 15 files OK on leukermeer); preconditions
afterwards: all_passed true (`$RT/deploy_receipts/preconditions_after_vr1c_20261202T185321Z.json`). None of these
changes touches the runner or a science product; no gate was rerun.
