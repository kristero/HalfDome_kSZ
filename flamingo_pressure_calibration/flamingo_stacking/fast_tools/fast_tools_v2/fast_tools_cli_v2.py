"""CLI of the fast exact serial-stage tools v2 for fullsnap_production_v2 schema 5 (BB SP_stackstats_speedup, 2026-11-30).

    fast_tools_cli_v2.py prepare_parallel  --root R --snapshot S [--procs 4] [--part-rows 8192] [--block 256] [--cache-gib 8]
    fast_tools_cli_v2.py stack_statistics  --root R --snapshot S --out NEW.hdf5 [--summary NEW.json] [--cache-gib 8]
    fast_tools_cli_v2.py fast_merge        --root R --snapshot S [--procs 4] [--block 1024]          (BB F1, unchanged)
    fast_tools_cli_v2.py fast_conservation --root R --snapshot S [--procs 4] [--range-rows 16384]    (BB F1, unchanged)

prepare_parallel (v2) = BB F1 parallel profile table (only if fitting_inputs.hdf5 is absent) + the unchanged
prepare_inputs.prepare with the SP exact fast rest of prepare (stackstats_fast_v2). Same completion markers as
`pipeline.py --stage prepare` (00SS/fitting_inputs.hdf5, radius_comparison.json, stack_statistics.hdf5), same arguments
as the F1 tool, so a lane driver whose --fast-dir points here runs it unchanged.
stack_statistics = stack products of this runner (e.g. the C1 covariance) from an existing fitting_inputs.hdf5 opened
read-only, into a NEW file (never the live stack_statistics.hdf5), plus the per-bin JSON summary.

R is the campaign output root (config.json:output_root; output of snapshot S is R/00SS). Runner default R/code/
fullsnap_production_v2, config default its config.json; --runner/--config override, and the config's output_root must
equal R. The runner functions reproduced by the tools must match their validated texts (F1: fast_common_v2.check_runner;
SP: stackstats_fast_v2.check_runner_sp), otherwise the tool refuses. Tool receipt: --receipt, default
R/logs/fast_tools/00SS_<tool>.json (prepare_parallel/fast_merge/fast_conservation) or R/logs/fast_tools/00SS_stack_statistics_<UTC>.json.
Run under guarded_run.py (nice 19): pipeline.guard() refuses otherwise on maas.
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
    parser.add_argument('tool', choices=['prepare_parallel', 'stack_statistics', 'fast_merge', 'fast_conservation'])
    parser.add_argument('--root', type=Path, required=True, help='campaign output root (config output_root)')
    parser.add_argument('--snapshot', type=int, required=True)
    parser.add_argument('--procs', type=int, default=4)
    parser.add_argument('--runner', type=Path, help='default: ROOT/code/fullsnap_production_v2')
    parser.add_argument('--config', type=Path, help='default: RUNNER/config.json')
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--block', type=int, help='fast_merge: halo rows per partition (1024); prepare_parallel: rows per read block (256)')
    parser.add_argument('--part-rows', type=int, default=8192, help='prepare_parallel: halo rows per basis partition')
    parser.add_argument('--range-rows', type=int, default=16384, help='fast_conservation: merged rows per task (multiple of 32)')
    parser.add_argument('--cache-gib', type=float, default=8.0, help='prepare_parallel/stack_statistics: row-cache cap (GiB)')
    parser.add_argument('--chunk', type=int, default=8, help='prepare_parallel/stack_statistics: columns per median chunk')
    parser.add_argument('--out', type=Path, help='stack_statistics: NEW output file')
    parser.add_argument('--summary', type=Path, help='stack_statistics: NEW per-bin summary JSON')
    args = parser.parse_args(argv)
    if not 1 <= args.procs <= 16:
        raise SystemExit('--procs must be 1..16')
    if not 0.5 <= args.cache_gib <= 14:
        raise SystemExit('--cache-gib must be 0.5..14 (lane RSS stop 16 GiB)')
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
    if args.tool in ('prepare_parallel', 'stack_statistics'):
        import postrules as R
        import stackstats_fast_v2 as SF
        provenance['sp'] = SF.check_runner_sp(runner, R)
    config = (args.config or runner/'config.json').resolve()
    cfg = S.load_config(config)
    if Path(cfg['output_root']).resolve() != root:
        raise SystemExit(f"config output_root {cfg['output_root']} differs from --root {root}")
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    default_name = (f'{args.snapshot:04d}_stack_statistics_{stamp}.json' if args.tool == 'stack_statistics'
                    else f'{args.snapshot:04d}_{args.tool}.json')
    receipt = args.receipt or root/'logs'/'fast_tools'/default_name
    base = dict(argv=sys.argv, config=str(config), config_sha256=FC.sha256_file(config), runner_provenance=provenance)
    t0 = time.time()
    try:
        if args.tool == 'prepare_parallel':
            import prepare_fast_v2 as PF
            rec = PF.prepare_fast(cfg, args.snapshot, procs=args.procs, part_rows=args.part_rows, block=args.block or 256,
                                  receipt=receipt, cache_gib=args.cache_gib, chunk=args.chunk)
        elif args.tool == 'stack_statistics':
            if args.out is None:
                raise SystemExit('stack_statistics needs --out (a NEW file)')
            import prepare_fast_v2 as PF
            rec = PF.stack_statistics_only(cfg, args.snapshot, args.out, summary_path=args.summary, receipt=receipt,
                                           cache_gib=args.cache_gib, chunk=args.chunk)
        elif args.tool == 'fast_merge':
            import fastmerge_v2 as M
            rec = M.fast_merge(cfg, args.snapshot, procs=args.procs, block=args.block or 1024, receipt=receipt)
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
    print(json.dumps({k: rec.get(k) for k in ('tool', 'status', 'wall_s', 'cpu_s', 'rss_GiB', 'maxrss_GiB')}, default=str), flush=True)


if __name__ == '__main__':
    main()
