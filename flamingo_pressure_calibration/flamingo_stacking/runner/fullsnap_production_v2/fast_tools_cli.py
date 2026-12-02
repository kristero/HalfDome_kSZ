"""CLI of the fast exact serial-stage tools for fullsnap_production_v2 schema 5 (BB F1_fast_merge_prepare, 2026-11-26).

    fast_tools_cli.py fast_merge        --root R --snapshot S [--procs 4] [--block 1024]
    fast_tools_cli.py prepare_parallel  --root R --snapshot S [--procs 4] [--part-rows 8192] [--block 256]
    fast_tools_cli.py fast_conservation --root R --snapshot S [--procs 4] [--range-rows 16384]

R is the campaign output root (config.json:output_root; the output of snapshot S is R/00SS). By default the runner is
R/code/fullsnap_production_v2 (the LAUNCH_PLAN deploy layout) and the config is its config.json; --runner and --config
override them, and the config's output_root must equal R. The runner's reproduced functions must match the validated texts
(fast_common_v2.check_runner), otherwise the tool refuses.

Completion markers (identical to the standard stages; run_campaign skips merge when extraction_verification.json passed and
its merged_sha256 matches shell_sums.hdf5):
    fast_merge        = pipeline.py --stage merge         -> 00SS/shell_sums.hdf5, 00SS/extraction_verification.json
    prepare_parallel  = pipeline.py --stage prepare       -> 00SS/fitting_inputs.hdf5, radius_comparison.json, stack_statistics.hdf5
    fast_conservation = cleanup_checkpoints.py --verify-only -> 00SS/checkpoint_conservation.json, performance_totals.npz
Tool receipt: --receipt, default R/logs/fast_tools/00SS_<tool>.json (status RUNNING / DONE / FAILED with the error).
Run under guarded_run.py (nice 19): pipeline.guard() refuses otherwise on maas. --procs counts worker processes; the main
process mostly waits (fast_merge: it writes the encoded chunks).
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv=None):
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '1'
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('tool', choices=['fast_merge', 'prepare_parallel', 'fast_conservation'])
    parser.add_argument('--root', type=Path, required=True, help='campaign output root (config output_root)')
    parser.add_argument('--snapshot', type=int, required=True)
    parser.add_argument('--procs', type=int, default=4)
    parser.add_argument('--runner', type=Path, help='default: ROOT/code/fullsnap_production_v2')
    parser.add_argument('--config', type=Path, help='default: RUNNER/config.json')
    parser.add_argument('--receipt', type=Path, help='default: ROOT/logs/fast_tools/00SS_<tool>.json')
    parser.add_argument('--block', type=int, help='fast_merge: halo rows per partition (1024); prepare_parallel: rows per read block (256)')
    parser.add_argument('--part-rows', type=int, default=8192, help='prepare_parallel: halo rows per partition')
    parser.add_argument('--range-rows', type=int, default=16384, help='fast_conservation: merged rows per task (multiple of 32)')
    args = parser.parse_args(argv)
    if not 1 <= args.procs <= 16:
        raise SystemExit('--procs must be 1..16')
    root = args.root.resolve()
    runner = (args.runner or root/'code'/'fullsnap_production_v2').resolve()
    if not (runner/'pipeline.py').exists():
        raise SystemExit(f'runner not found: {runner}')
    for p in (str(runner), str(HERE)):           # tools first (no runner module lives there), then the runner
        while p in sys.path:
            sys.path.remove(p)
    sys.path[0:0] = [str(HERE), str(runner)]
    import fast_common_v2 as FC
    provenance = FC.check_runner(runner)
    import pipeline as S
    if Path(S.__file__).resolve().parent != runner:
        raise SystemExit(f'imported pipeline from {S.__file__}, expected {runner}')
    config = (args.config or runner/'config.json').resolve()
    cfg = S.load_config(config)
    if Path(cfg['output_root']).resolve() != root:
        raise SystemExit(f"config output_root {cfg['output_root']} differs from --root {root}")
    receipt = args.receipt or root/'logs'/'fast_tools'/f'{args.snapshot:04d}_{args.tool}.json'
    base = dict(argv=sys.argv, config=str(config), config_sha256=FC.sha256_file(config), runner_provenance=provenance)
    t0 = time.time()
    try:
        if args.tool == 'fast_merge':
            import fastmerge_v2 as M
            rec = M.fast_merge(cfg, args.snapshot, procs=args.procs, block=args.block or 1024, receipt=receipt)
        elif args.tool == 'prepare_parallel':
            import prepare_parallel_v2 as PP
            rec = PP.prepare_parallel(cfg, args.snapshot, procs=args.procs, part_rows=args.part_rows,
                                      block=args.block or 256, receipt=receipt)
        else:
            import conservation_fast_v2 as CF
            rec = CF.fast_conservation(cfg, args.snapshot, procs=args.procs, range_rows=args.range_rows, receipt=receipt)
            full = json.loads(Path(receipt).read_text()) if Path(receipt).exists() else {}
            if full.get('status') != 'DONE':          # resume path of clean(): the saved record was returned unchanged
                full.update(status='DONE', note='saved conservation record returned (checkpoints already verified)')
            rec = dict(full, conservation_record=rec)
    except BaseException as exc:
        old = json.loads(Path(receipt).read_text()) if Path(receipt).exists() else {}
        FC.write_json(receipt, dict(old, **base, status='FAILED', error=repr(exc), traceback=traceback.format_exc(),
                                    failed_after_s=time.time()-t0, failed_utc=FC.utc_now()))
        raise
    FC.write_json(receipt, dict(rec, **base))
    print(json.dumps({k: rec.get(k) for k in ('tool', 'status', 'wall_s', 'cpu_s', 'rss_GiB')}, default=str), flush=True)


if __name__ == '__main__':
    main()
