# COSMA streaming route

This folder holds the route that streams FLAMINGO gas particles from the COSMA data service (hdfstream), one chunk file
at a time, into the unchanged runner. It was built and gated for the L1_m9 feedback variation fgas-8sigma
(HYDRO_STRONGEST_AGN) on the STRW machine leukermeer on 2026-12-02 (BB test `VR1_fgas8_leukermeer_route`, independent
check `VR1_fgas8_leukermeer_routec_check`). It generalises the stage-1 code of `BB S1P_stage1_prep` / `BB ST1_stage1_launch`
(any host, any run, one source policy per output). **Status: deployed and gated, not launched.**

| Path | Contents |
|---|---|
| `ROUTE_PLAN.md` | the fgas-8sigma plan: what runs where, gate results, cost, commands, open decisions, the independent check |
| `code/vr1_fgas8_production.json` | the production plan: run, outputs, per-output source policy, roots, `limits`, `expected_redshift` |
| `code/s1_supervisor.py` | the supervisor: admission (cores, memory, disks, COSMA slots), one launch per tick, retries |
| `code/s1_cosma.py` | COSMA setup, whole-file downloads (membership, SOAP), replica builds with window checks |
| `code/s1_local.py` | mirror `data_root`, runner config, per-chunk gate, verify (content gate), deletions with receipts |
| `code/s1_task.py`, `s1_common.py` | task wrapper, locks, the cross-process COSMA stream-slot pool (4 slots per host) |
| `code/lane_driver.py`, `st1_tail.sh` | the per-output tail (merge, grid merge, prepare, conservation) with the fast tools |
| `code/st1_preconditions.py` | the pre-launch checks (runner and route hashes, disks, memory, fresh state, no other campaign) |
| `code/vr1_launch.sh`, `st1_deploy.sh`, `s1_status.sh`, `st1_status_writer.py`, `vr1_runpy.sh` | launch, deploy, status |
| `code/vr1_gate{A,B}.json`, `code/gates/` | the gate plans and scripts (G1 one chunk end to end; G2 COSMA vs hypernova bytes; G3 speed) |
| `code/model/` | the cost model |
| `code/probes/` | read-only machine, layout and COSMA metadata probes |
| `ROUTE_SHA256SUMS` | sha256 of every file here; the 15 deployed files equal the leukermeer deploy manifest `route_code_deploy_20261202T185254Z` |

**Using it for another run or machine.** Copy `code/vr1_fgas8_production.json` and change `host`, `run`,
`hypernova_run_root`, `cosma_run`, `outputs`, `expected_redshift`, `policy` (per output: particles hypernova|cosma,
soap hypernova|cosma, membership cosma), the roots and `limits`; then run the gates (`code/gates/gate_launch.sh` with
plans like `vr1_gate{A,B}.json`) before any production launch. The cluster paths in the plans and scripts are the
project's own (see the main README, "Paths to adapt").

**Measured on leukermeer (VR1, 2026-12-02).** COSMA 74.4 / 152.1 / 254.6 MB/s with 1 / 2 / 4 streams (no compression
on the wire); a COSMA-built replica gives products equal to the hypernova chunk within 6.9e-15 (the server decodes
Coordinates to within 2 ulp, the other 9 fields are bit-identical); reading the uncompressed replica costs 141 vs 232
CPU s (extraction) and 49 vs 112 CPU s (grid) per chunk. Cost of the 10-output fgas-8sigma run: 4.35 TB from COSMA,
about 90-190 CPU h, 12-43 h wall (ROUTE_PLAN.md sections 3 and 6).

## Where the route fits

The route does not change the runner. It only builds, for one output at a time, a `data_root` that looks to the runner
like the FLAMINGO directory tree, and feeds it one chunk file at a time:

1. **Metadata.** Download the COSMA top file and write a chunk-0 stub: header, cell tables and the ten gas datasets
   the runner reads, with shapes but no data.
2. **Mirror.** Build the runner's `data_root` in the FLAMINGO layout:
   - the top file;
   - the stub;
   - SOAP-HBT and the membership files (local symlinks or downloaded copies).
3. **Runner preflight and catalogue**, as for a local output.
4. **Per chunk file f:**
   - stream the ten gas fields of `flamingo_SSSS.f.hdf5` into an uncompressed replica, with a byte-identical re-read
     of random windows and a sha256;
   - run `pipeline.py --stage extract --file f` and `gas_grid.py --stage extract --file f`;
   - verify the checkpoints, including the content gate: median |Y/Y200 - 1| < 1e-3 and 99th percentile < 0.05 over
     at least 500 haloes;
   - delete the replica, with a receipt.
5. **Tail.** `run_campaign.py --snapshots S --run`, or the lane driver: merge, aperture gate, grid merge, prepare and
   the conservation check. None of these read particles.

Only `data_root`, `output_root`, `scratch_root`, `snapshots`, `pilot_redshifts` and `snapshot_input_notes` differ
from a local configuration. `data_root` is part of the extraction identity, so a streamed output has its own
identity. That is allowed, because the identity is checked per output directory (`<output_root>/<SSSS>/`); see the
main README, "Streamed outputs".

**X-ray values.** The COSMA top files link `PartType0/XrayLuminosities` to recalculated auxiliary files, and the runner
refuses such a link. Stage 1 used the user-approved option (a): it copies the COSMA top file whole and removes only
the attribute `auxiliary file` of `PartType0/XrayLuminosities`. The runner then reads the X-ray values stored in the
chunk files, as it does for the local outputs.

## Measured cost of stage 1 (three L1_m9 outputs, 0075, 0027 and 0017, 2026-11-29/30)

| Quantity | Value | Source |
|---|---|---|
| COSMA transfer, decoded gas fields | 1.413 TB in total; 0.444 / 0.483 / 0.486 TB per output | `BB V1S_stage1_verify/out/v1s_collect.json:cosma_ledger` |
| Replica on disk (one chunk file) | 6.94-7.59 GB | `BB S1P_stage1_prep/STAGE1_PLAN.md`, section 3 |
| Tasks | 976, all exit code 0 | `v1s_collect.json:tasks`, V1S `NOTES.txt` step 3 |
| Wall time, first task to last tail | 2026-11-29T09:30Z to 2026-11-30T14:47Z (29.3 h) | `v1s_collect.json:tasks.named` |
| Tail wall time (lane driver) | 0075: 21.2 h; 0027: 4.2 h; 0017: 2.3 h | `v1s_collect.json:lanes.*.{started_utc, finished_utc}` |

The 0075 tail used the stage-0 prepare (the rest of prepare ran serially). The v2 fast tools in `fast_tools/` shorten
that part (`fast_tools/README.md`).

**Access.** The route needs read access to the COSMA data service. For the extra outputs (L1_m9 outputs missing on maas,
later L1_m8 and feedback variations) the user allowed COSMA reads of the gas fields on the condition that nothing raw
is kept: "Yes, they must be re-read from COSMA, but of course not saved." (decision
record `DECISIONS_20261116.md`, block "Added 2026-11-25 (second block)", row "COSMA reads"; not in the public
repository). Only the v2 products are kept, and every replica is deleted with a receipt.
