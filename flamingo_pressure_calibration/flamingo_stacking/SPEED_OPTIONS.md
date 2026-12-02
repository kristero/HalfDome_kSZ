<!-- Copy of BB SPD1_speed_options/SPEED_OPTIONS.md (2026-12-02). "B/" paths are BB test folders (overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/), which are not in the public repository. -->

# SPD1: options to make the v2 stacking run faster (2026-12-02)

User request (2026-12-02): "Explore the options to make the code even faster. Then give the final details of the costs."
Scope: the v2 runner (`fullsnap_production_v2`, schema 5) as used for L1_m9 stage 0 (maas) and now for the
L1_m9 fgas-8sigma variation (HYDRO_STRONGEST_AGN), with COSMA streaming on STRW leukermeer (route: test VR1).
Nothing in this folder changes a runner, a fast tool or a deployed copy. B = `BB_shell_base_preflight_20261109/tests`.

## Symbols

* CPU h: process CPU hours (user + system as recorded by the stage receipts), per simulation output.
* E, G, M, Bs, C, Pr: CPU of extraction, gas grid, merge, basis (profile table), conservation check and the
  rest of prepare (weights, B32 cuts, views, stack statistics) for one output.
* M_enc: the part of M spent in the gzip encode of the merged `shell_sums.hdf5`.
* phi_c, phi_h, phi_w: fractions of E spent on cell preparation (reading and sorting gas into cells), halo work
  (shell sums), and writing the per-file checkpoint (T2 symbols, from H2 file 17).
* r_w(f), r_r(f), r_b(f): write CPU, read CPU and file bytes under HDF5 filter f, each divided by the value
  for gzip level 4 + shuffle (the runner's current filter; h5py's default gzip level is 4).
* B_gas: decoded bytes per gas particle sent by the COSMA hdfstream service for the ten v2 fields.
* N_gas: number of gas particles in one output.
* V = B_gas N_gas: COSMA transfer volume of one output's gas.

## 1. Where the CPU goes now (fast tools on)

Measured on maas for the nine L1_m9 HYDRO_FIDUCIAL stage-0 outputs (z = 0-2), range over outputs.

| stage | CPU h per output | share of the nine-output sum | source |
|---|---|---|---|
| extraction E | 14.43-17.45 | 40 % | B/V0_stage0_verify/out/timing_table.json: rows.*.cpu_h.extract |
| merge M | 8.29-11.75 (of which M_enc 5.75-7.75) | 26 % | rows.*.cpu_h.merge, rows.*.merge_encode_cpu_h |
| gas grid G | 7.42-7.94 | 18 % | rows.*.cpu_h.grid |
| basis Bs (F1 fast) | 2.88-4.02 | 9 % | rows.*.cpu_h.basis |
| conservation C | 2.78-3.39 | 7 % | rows.*.cpu_h.conservation |
| rest of prepare Pr, SP fast tool | 0.146 (z = 2) - 0.315 (z = 0) | < 1 % | B/SP_stackstats_speedup/RESULTS.json: gate.0037/0077.fast.rest_of_prepare_cpu_s = 527 / 1135 s |
| **total** | **about 37-44** | | sum of the rows above (V0 rows excluding prepare_rest: 36.89-43.84) |

Before the SP tool, Pr was 4.4-22.9 CPU h (rows.*.cpu_h.prepare_rest); it is now negligible. Inside the two largest
stages:

* extraction (H2 file 17, 833.6 CPU s): phi_c = 0.48, phi_h = 0.23, phi_w = 0.29
  (B/T2_snapshot_inventory/RESULTS.json: symbols.phi_*, sources.constants.H2_file17_*). T2 adjusted these shares for
  the fourth X-ray sum; H2's raw write share is 256.0/833.6 = 0.307. Checkpoint writing is therefore
  W_x = phi_w E = 4.17-5.04 CPU h per output. W_x also holds work that is not the HDF5 filter (assembling the arrays),
  so W_x (1 - r_w) below is an upper bound on a filter saving.
* gas grid (J2 files 17 and 18): read 265-276 s, deposit 141-145 s, write 20 s of 431-446 s per file
  (B/J2_v2_gas_grid/RESULTS.json: e_cost.per_file.*) -> reading the gas again is 61-62 % of G (4.6-4.9 CPU h).

## 2. Compression benchmark (measured in this test)

`code/bench_compression.py`, run by `code/run_bench.sh` on leukermeer (nice 19, one thread, private /tmp scratch
removed by the script; h5py 3.11.0, HDF5 1.14.2). Data: every 2000th halo row (1,274 of 2,547,008) of the stage-0
`0077/shell_sums.hdf5` (sums, hsml_hist, xray_sums, noise_sums), written with the runner's layout (one halo per chunk)
under each filter and read back. Every filter returned values equal to the source (`all_equal: true`).

| filter f | r_w(f) | r_r(f) | r_b(f) |
|---|---|---|---|
| gzip 4 + shuffle (runner today) | 1 | 1 | 1 |
| gzip 1 + shuffle | 0.597 | 0.435 | 1.36 |
| lzf + shuffle | 0.299 | 0.806 | 2.11 |
| lzf | 0.216 | 0.697 | 1.90 |
| none | 0.247 | 0.072 | 92.2 |

Source: out/bench_compression_0077.json: relative_to_gzip4_shuffle (absolute CPU seconds and bytes in results.*).
The histogram (`hsml_hist`, 99.3 % zeros) carries 2.9 of the 3.5 s gzip-4 write CPU; "none" is not usable (a
merged file would be 92x larger, about 1.8 TB at z = 0). The checkpoint stores the histogram as uint32, the merged
file as uint64. The independent check (B/PK1_SPD1_check/out/bench_recheck_0077.json, different rows, two repetitions)
reproduced the table within 0.002 (r_w, r_r) and 1.6 % (r_b), and measured the checkpoint layout (uint32 histogram)
separately: gzip 1 + shuffle r_w 0.626, r_r 0.475, r_b 1.23; lzf r_w 0.239, r_r 0.683, r_b 1.46
(ratios_checkpoint_layout_uint32_hist). Options G and H below use these checkpoint ratios for the checkpoints.

## 3. Options

Savings are per output, in CPU h, from the measured parts above; "wall" means the option changes elapsed time
but not CPU. A "new gate" means a runner (and fast-tool) revision whose products must be shown value-identical to the
current ones before use; the F1/SP fast tools check the runner's source text and refuse a changed runner.

| # | option | what changes | saving | cost / risk | new gate? | fgas-8sigma now? |
|---|---|---|---|---|---|---|
| A | SP fast rest of prepare, F1 fast merge/basis/conservation | already switched on (FT2) | Pr 4.4-22.9 -> 0.15-0.32 | none | done (SP, FT2) | **yes (on)** |
| B | more concurrent chunk tasks and lanes | route limits only | wall: CPU per output / cores used | shares the machine with others; bounded by the COSMA rate | no | **yes** |
| C | 0077 particles from hypernova (on disk at STRW) | route input | -1 of 10 outputs' COSMA gas (about -10 %) | none | byte check (VR1 G2) | **yes** |
| D | membership as whole-file downloads | route (AW `hc_fetch` method) | 200.6 MB per file instead of 659 MB decoded `GroupNr_bound` (x3.3 fewer bytes) | none; exact file bytes | VR1 G1 | **yes** |
| E | only the ROSAT X-ray column | replica builder | -16 of B_gas = 84 B (-19 % of V) | needs a one-column slice from the service and a runner that reads only that column | one-chunk bitwise checkpoint test | only if VR1 G3 shows the slice works |
| F | compressed transfer | - | would be x2.9 (84 vs 28.7 B/gas stored) | the service never sends Content-Encoding (VR1 NOTES step 1) | - | not possible |
| G | gzip level 1 for checkpoints and merged sums | runner + fast merge | up to W_x (1-0.626) = 1.6-1.9 (extraction) + M_enc (1-0.597) = 2.3-3.1 (merge) + up to (1-0.475)(M-M_enc) = 1.3-2.1 from faster decode in merge -> about 4-7 (10-17 %) | +37 % merged bytes (shell_sums 19.4-26.5 -> 26.6-36.3 GB) and +23 % checkpoint bytes (19.5-26.6 -> 24.0-32.7 GB; the runner keeps checkpoints, `retain_file_checkpoints: true`, until a separate cleanup such as BB D1) | yes | no (later campaigns) |
| H | lzf for the per-file checkpoints only | extraction write + merge read | up to W_x (1-0.239) = 3.2-3.8, plus up to (1-0.683)(M-M_enc) = 0.8-1.3 in the merge decode | checkpoints x1.46 (19.5-26.6 -> 28.5-38.9 GB per output); they are retained by default (`retain_file_checkpoints: true`), so +9-12 GB per output stays until a cleanup | yes | no |
| I | build the gas grid during extraction (one gas read) | runner | up to the grid's read share, 4.6-4.9 | larger code change, more memory per task | yes | no |
| J | conservation check inside the merge pass | runner | up to C (2.8-3.4) | code change; removes the separate, independent conservation pass that AGENTS.md's independent-verification rule relies on | yes | no |
| K | parallel stack statistics across mass bins | SP tool | minutes (stack_products 724 s of 1131 s at 0077) | none | yes | not worth it |

Combining H (lzf checkpoints) with G for the merged file only (M_enc (1-0.597) = 2.3-3.1), the firmest part is H's
write saving plus the merged-file encode, about 5.5-7.0 CPU h (H's term is itself bounded above, because W_x includes
work that is not the filter); the lzf decode in the merge (up to 0.8-1.3),
I (up to 4.6-4.9) and J (up to 2.8-3.4) are upper bounds. Together: between about 5.5 CPU h (H and merged-file G) and
16.5 CPU h (every term at its upper bound) of the 37-44 per output (15-40 %). For L1_m8 (8x the
particles, T3r `L1_m8_resolution_branch`) that is of order 45-130 CPU h per output, which justifies the revision
there. For fgas-8sigma they are not recommended: the variation is used as a ratio to the L1_m9 fiducial
(T3r `7_variation_branch_costed.grid`), and running it with the same runner code as the fiducial (the VR1 deploy,
receipt `runner_vr1_fgas8_20261202T173718Z.sha256`, differs from the RG2 runner only in `test_contract.py`) keeps that
ratio free of code differences.

## 4. What sets the wall time on leukermeer

With 16-32 of leukermeer's 128 cores, the CPU of all ten outputs (about 37-44 x 10 = 370-440 CPU h) takes
12-28 h at maas speed, while the COSMA gas of the nine streamed outputs takes V_total / R, where R is the
aggregate service rate (V_total about 4.1 TB). On maas (R = 22.7-39.2 MB/s) the transfer would take 29-50 h and set
the elapsed time. On leukermeer R is about 3-6x higher and the per-process CPU about 2-4x lower (section 5), so the chunk
phase takes only 8-10 h and the per-output tails set the elapsed time.

## 5. COSMA rates and final cost (from VR1, 2026-12-02)

V1 = `B/VR1_fgas8_leukermeer_route/RESULTS.json`, C1 = `B/VR1_fgas8_leukermeer_route/out/cost_model.json`.

**Measured on leukermeer (VR1 G3).**
* COSMA rate R: 74.4, 152.1 and 254.6 MB/s with 1, 2 and 4 streams; wire bytes = 1.001 x decoded bytes
  (V1 gates.G3.a_throughput). The route's own replica build reached 73.0 MB/s on 2 streams. On maas the AW and stage-1
  aggregates were 39.24 and 22.7 MB/s, so leukermeer streams about 3-6x faster (cost-model rate 122-146 MB/s,
  C1 inputs.R_cosma_MB_s, is 3.1-6.4x the maas rates; the 2-stream replica build alone is 1.9-3.2x).
* No compression on the wire and no Range resume (V1 gates.G3.b_encoding): option F is closed.
* ROSAT-only X-ray column: the slice works and equals the full read, at 0.333 of the X-ray wire bytes
  (V1 gates.G3.c_xray_column) -> option E is possible (-16 of 84 B, -19 % of COSMA bytes); not adopted for this run
  (route change + re-gate, and the chunk phase is not what sets the wall time; see below).
* Same chunk (0077 file 17), same machine: extraction 141.2 vs 231.5 CPU s and grid 48.7 vs 111.6 CPU s when reading
  an uncompressed local replica instead of the compressed hypernova chunk (V1 gates.G3.d_replica_vs_compressed).
  Decoding the compressed SWIFT fields is 39 % of extraction and 56 % of grid CPU on that path, and the runner
  decodes every chunk twice (extraction, then grid). New option L: decode each hypernova chunk once into a local
  uncompressed replica (as the COSMA route already does), a route change only, no runner change. Saving at most
  (111.6 - 48.7) s x 64 chunks = 1.1 CPU h per hypernova output on leukermeer (assumes the replica build costs no
  more than the extraction's own decode and ignores the replica write), more on a loaded machine; it needs about
  6.9 GB of local scratch per chunk in flight. Not needed
  for fgas-8sigma (only 0077 comes from hypernova); worth a gate before an L1_m8 or full hypernova campaign.
* Per process, leukermeer took 0.257 (extraction) and 0.263 (grid) of maas's stage-0 CPU on the same chunk
  (V1 gates.G3.e_extras.leukermeer_over_maas_cpu). Part of this factor is the load on maas during stage 0
  (about 36 on 48 threads), so it is optimistic for leukermeer under 16 busy processes.

**Cost of the 10-output fgas-8sigma run (16 cores).**

| item | value | source |
|---|---|---|
| COSMA transfer | 4.35 TB = 4.10 TB gas (9 outputs) + 0.125 TB membership (10) + 0.125 TB SOAP (3) | C1 totals.cosma_* |
| chunk phase (build, extract, grid, verify) | 52.8 CPU h; 8.1-9.9 h wall; about 5.3 busy cores on average | C1 totals.chunk_phase_cpu_h, chunk_phase_wall_h |
| tails (merge, basis, rest of prepare, conservation; fast tools) | 14.7-19.0 CPU h per output on maas (V0 rows merge + basis + conservation 14.56-18.70, + SP 0.15-0.32) x 0.257-0.444 (leukermeer factors ext_dec, ext_rep, borrowed from the chunk-17 extraction comparison, not measured on tails) = 3.8-8.4 per output, 38-84 in all; 1.6-8.3 h wall per output (not measured on leukermeer) | V0 timing_table rows.*.cpu_h; C1 tail |
| total CPU | about 90-140 CPU h (52.8 + 38-84). At maas speed: 258-301 CPU h on this route (replica reads), or 387-457 if every output were decoded from compressed files (37-44 x 10 + verify 13.2 + build 3.6) | sum of the two rows above |
| total wall, 2 tails at a time | 12 h (optimistic), 23 h (central), 43 h (pessimistic) | C1 scenarios |
| peak memory | route cap 150 GiB of our processes (verify peaks 23.2 GiB per task, at most 2 at once) | B/VR1_fgas8_leukermeer_route/code/vr1_fgas8_production.json: limits.ours_rss_cap_gib, verify_rss_gib, max_verifies |
| disk, kept | about 590 GB on leukermeer /data2 (59 GB per output) | C1 disk.products_per_output_GB |
| disk, transient | <= 51 GB membership + 125 GB SOAP on /data2, <= 41 GB replicas on /data1 | C1 disk |

So the run is now set by the tails, not by COSMA or the chunk CPU. The cheapest further speed-up is
allowing 3-4 tails at once after the chunk phase (a route limit, VR1 open decision 4); the code options G and J would
shorten the tails by 16-44 % (only the merged-file encode part, 16-17 %, is firm; H and I act on the chunk phase).
