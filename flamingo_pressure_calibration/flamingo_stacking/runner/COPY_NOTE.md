# Runner copy: provenance and checks

`runner/` holds exact byte copies, made on 2026-12-02; nothing in them was edited.

| Package path | Copied from (repository working tree) | Files |
|---|---|---|
| `runner/fullsnap_production_v2/` | `flamingo_pressure_calibration/fullsnap_production_v2/`, every file except `__pycache__/` | 45 (31 code/config/docs + 13 receipts + `radius_references.json`) |
| `runner/fullsnap_calibration/` | `flamingo_pressure_calibration/fullsnap_calibration/{common.py, flamingo_io.py, catalogue_stage.py}` | 3 |

**Why this layout.** `pipeline.py` and `gas_grid.py` import the three legacy modules read-only from
`Path(__file__).resolve().parent.parent/'fullsnap_calibration'` (`pipeline.LEGACY`). Keeping the two folders side by
side makes that import work with no code change. The folder name `fullsnap_production_v2` is the name that the fast
tools (`--runner` default `ROOT/code/fullsnap_production_v2`) and the lane driver expect.

**Checksums.** `runner/PACKAGE_SHA256SUMS` lists all 48 files with their sha256. Paths in it are relative to
`runner/fullsnap_production_v2/`, so the legacy files appear as `../fullsnap_calibration/<name>`. That one file
therefore serves both `sha256sum -c` and the lane driver's receipt check (`lane_driver/README.md`):

```bash
cd runner/fullsnap_production_v2 && sha256sum -c ../PACKAGE_SHA256SUMS | grep -vc ': OK$'     # must print 0
```

On 2026-12-02 the same command run in the source folder `flamingo_pressure_calibration/fullsnap_production_v2/` also
printed 0. The copy is therefore byte-identical to the source runner and legacy modules of that day.

**Which receipt the copy matches.**

| Receipt | Files listed | Match |
|---|---|---|
| `receipts/runner_rg2_covregen_20261130T083857Z.sha256` (BB RG2_cov_regen, the covariance-regeneration step of 2026-11-30; newest receipt) | 32 | 31 of 32. `test_contract.py` differs: the copy is e096d7df... |
| `tests/V1S_stage1_verify/receipts/runner_t_maasrepro_code_manifest.sha256` (BB V1S_stage1_verify, the stage-1 verification of 2026-11-30) | 29 (.py and .json) | 29 of 29 |
| `receipts/legacy_imported_readonly_20261118.sha256` | 3 legacy modules | 3 of 3 |
| `receipts/runner_s5_schema5_20261126T061928Z.sha256` (stage-0 launch receipt, the lane driver's default `--receipt`) | 24 | 18 of 24. `postrules.py` (C1 covariance fix), `config.json` (C1 keys), `README.md`, `CHANGELOG.md`, `test_contract.py` and `test_gas_grid.py` changed after the launch. |

A later receipt, `receipts/runner_vr1_fgas8_20261202T173718Z.sha256` (sha256 7a320a84..., 32 files), was added to the
source folder by another test (BB VR1_fgas8_leukermeer_route) after this copy was made. It is not copied here, so
`runner/fullsnap_production_v2/receipts/` has 13 receipts and the source has 14. All 32 files it lists match this copy.

Why `test_contract.py` differs: BB V1S_stage1_verify changed only this test file. It split the maas-only reproduction
class per historical output and added `test_v2_b32_cuts_and_b24_edges`. Its manifest
(`flamingo_pressure_calibration/overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/V1S_stage1_verify/receipts/runner_t_maasrepro_code_manifest.sha256`)
records that "only test_contract.py differs from RG2 receipt" (V1S `NOTES.txt`, step 1). Every runner module is
identical to the RG2 receipt.

The receipts of the older runner states (`runner_*` in `receipts/`) are kept as copied. They record which file
changed at which step (see `fullsnap_production_v2/CHANGELOG.md`).

**Checks run on this copy (2026-12-02, laptop, 2 threads).**
- `python -B -c "import pipeline"` and `pipeline.load_config('config.json')` work from `runner/fullsnap_production_v2/`.
  `pipeline.LEGACY` resolves to `runner/fullsnap_calibration/` (`tests/test_tools.py:Package.test_import_from_package_layout`).
- The runner's own tests, run from the copy with `python -B`. The 8 maas-only reproduction tests skip off maas, as
  in BB V1S (`out/rt_tests_local.json`).

  | Test file | Result | Wall time | Peak RSS |
  |---|---|---|---|
  | `test_contract.py` | 66 ran, OK, 8 skipped | 15.1 s | 0.43 GB |
  | `test_campaign.py` | 4 OK | 0.6 s | |
  | `test_gas_grid.py` | 17 OK | 1.4 s | |
  | `test_fast_tools.py` | 9 OK | 18.9 s | 0.43 GB |

  The work log lists these numbers: `flamingo_pressure_calibration/overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/PK1_stacking_package/RESULTS.json`
  (a BB folder: in the working tree, not in the public repository).
- After the tests, `sha256sum -c ../PACKAGE_SHA256SUMS` printed 0 failures and no `__pycache__` was written.

The stage functions themselves (catalogue, extract, merge, grid, prepare, cleanup) call `pipeline.guard()`. It refuses
hosts whose name does not contain maas, idark, luhpc or strw, and on maas it requires nice 19. So they cannot run on a
laptop, by design.

**Do not edit files here.** To change a choice, write a new config with `tools/configure.py --out NEW.json` and pass
`--config NEW.json` to every stage. A code change belongs in a new runner version with its own receipt and gate. Any
edit to `pipeline.py`, `physics.py`, `xray_io.py` or the legacy modules changes the extraction identity.
