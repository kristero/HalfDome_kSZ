"""Fast exact prepare stage for fullsnap_production_v2 schema 5 (BB SP_stackstats_speedup, 2026-11-30; NEW file).

prepare_fast(cfg, snap) = the checks of prepare_inputs.prepare, the parallel profile table of BB F1
(prepare_parallel_v2.parallel_basis, only if fitting_inputs.hdf5 does not exist yet), then the UNCHANGED
prepare_inputs.prepare(cfg, snap) with its slow helpers replaced, for the duration of the call, by the exact fast versions
of stackstats_fast_v2 (read_rows -> RowCache, save_views -> save_views_fast, stack_products -> stack_products_fast).
Products and completion markers are those of `pipeline.py --stage prepare`: fitting_inputs.hdf5 (weights/, views/),
radius_comparison.json, stack_statistics.hdf5.

stack_statistics_only(cfg, snap, out) = stack_products_fast on an EXISTING fitting_inputs.hdf5 opened read-only (never
rewritten), for the fit binning recorded in radius_comparison.json: the stack_statistics.hdf5 that `pipeline.py --stage
prepare` with this runner would write, to a NEW path, plus the per-bin JSON summary that prepare would put under
radius_comparison.json stacking.stack_statistics.bins. Used to replace the S5 covariance by the C1 one without rewriting
fitting_inputs.hdf5 (V0 anomaly A2: the hash chain fitting_inputs -> checkpoint_conservation/radius_comparison stays).
"""
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np

import fast_common_v2 as FC
import stackstats_fast_v2 as SF

SP_TOOL_FILES = ('stackstats_fast_v2.py', 'prepare_fast_v2.py', 'fast_tools_cli_v2.py', 'validated_sources_sp.json')


def tool_hashes():
    here = Path(__file__).resolve().parent
    return {n: FC.sha256_file(here/n) for n in FC.TOOL_FILES+SP_TOOL_FILES if (here/n).exists()}


def _modules():
    import physics as P
    import pipeline as S
    import postrules as R
    import prepare_inputs as I
    import truncation as T
    return S, I, R, P, T


def prepare_fast(cfg, snap, procs=4, part_rows=8192, block=256, receipt=None, cache_gib=8.0, chunk=8, skip_guard=False):
    """Checks of prepare(), parallel_basis (if fitting_inputs.hdf5 does not exist yet), then prepare() with the fast
    rest (stackstats_fast_v2.fast_rest_of_prepare)."""
    S, I, R, P, T = _modules()
    SF.check_runner_sp(Path(I.__file__).resolve().parent, R)
    t_start = time.time()
    S.guard()
    root = S.output(cfg, snap)
    rec = dict(tool='prepare_parallel', implementation='SP prepare_fast_v2 (F1 parallel basis + SP exact fast rest of prepare)',
               snapshot=snap, root=str(root), procs=procs, part_rows=part_rows, block=block, cache_gib=cache_gib,
               chunk=chunk, started_utc=FC.utc_now(), host=os.uname()[1], pid=os.getpid(), tool_sha256=tool_hashes(),
               versions=dict(numpy=np.__version__, h5py=h5py.__version__, hdf5=h5py.version.hdf5_version))
    if receipt:
        FC.write_json(receipt, dict(rec, status='RUNNING'))
    meta = json.loads((root/'catalogue.json').read_text())
    verification = json.loads((root/'extraction_verification.json').read_text())
    # the same refusals as prepare_inputs.prepare, before any work
    if not verification['passed'] or verification['merged_sha256'] != S.sha(root/'shell_sums.hdf5'):
        raise ValueError('Independent extraction checks and raw hash must pass before preparing views')
    if meta['identity'] != S.identity(cfg, snap)[0]:
        raise ValueError('Extraction identity changed; do not reinterpret incompatible raw shells')
    with FC.TreeRSS() as tree:
        t0, c0 = time.time(), FC.rusage()
        basis = None
        if not (root/'fitting_inputs.hdf5').exists():
            import prepare_parallel_v2 as PP
            basis = PP.parallel_basis(cfg, snap, procs, part_rows, block, skip_guard)
        c1, t1 = FC.rusage(), time.time()
        with SF.fast_rest_of_prepare(I, R, P, T, cfg, cache_gib=cache_gib, chunk=chunk) as state:
            result = I.prepare(cfg, snap)
        c2, t2 = FC.rusage(), time.time()
    st = basis['stats'] if basis else []
    rec.update(status='DONE', finished_utc=FC.utc_now(), basis_built=basis is not None,
               basis={k: v for k, v in basis.items() if k != 'stats'} if basis else None,
               wall_s=dict(total=time.time()-t_start, basis=t1-t0, prepare_rest=t2-t1),
               cpu_s=dict(basis_main=c1['main_cpu_s']-c0['main_cpu_s'], basis_workers=c1['children_cpu_s']-c0['children_cpu_s'],
                          prepare_rest=c2['main_cpu_s']-c1['main_cpu_s'],
                          workers_read=float(sum(s['cpu_read_s'] for s in st)),
                          workers_rows=float(sum(s['cpu_rows_s'] for s in st)),
                          workers_medians=float(sum(s['cpu_medians_s'] for s in st)),
                          workers_encode=float(sum(s['cpu_encode_s'] for s in st))),
               rss_GiB=dict(peak_tree=tree.peak_GiB, main_max=c2['main_maxrss_GiB'],
                            worker_max=max([s['maxrss_GiB'] for s in st], default=None)),
               spot_checks=int(sum(s['spot_checks'] for s in st)),
               rest_of_prepare=dict(steps=state['timings'], cache=state.get('cache_stats')),
               products=dict(fitting_inputs_sha256=result['fitting_inputs_sha256'], status=result['status'],
                             stack_statistics=(result['stacking']['stack_statistics'] or {}).get('sha256')))
    if receipt:
        FC.write_json(receipt, rec)
    return rec


def stack_statistics_only(cfg, snap, out, summary_path=None, receipt=None, cache_gib=8.0, chunk=8, check_hash=True):
    """stack_statistics.hdf5 of this runner from an existing fitting_inputs.hdf5 (read-only) into the NEW file `out`."""
    S, I, R, P, T = _modules()
    SF.check_runner_sp(Path(I.__file__).resolve().parent, R)
    S.guard()
    root = S.output(cfg, snap)
    out = Path(out).resolve()
    if out.exists() or out.with_suffix('.tmp').exists():
        raise FileExistsError(f'{out} (or its .tmp) exists: choose a new path, nothing is overwritten')
    if out.parent.resolve() == root.resolve() and out.name == 'stack_statistics.hdf5':
        raise ValueError('stack_statistics_only never writes the live stack_statistics.hdf5; give a new name')
    t0, c0 = time.time(), time.process_time()
    rc = json.loads((root/'radius_comparison.json').read_text())
    target = root/'fitting_inputs.hdf5'
    rec = dict(tool='stack_statistics', snapshot=snap, root=str(root), out=str(out), started_utc=FC.utc_now(),
               host=os.uname()[1], pid=os.getpid(), tool_sha256=tool_hashes(),
               versions=dict(numpy=np.__version__, h5py=h5py.__version__, hdf5=h5py.version.hdf5_version))
    if receipt:
        FC.write_json(receipt, dict(rec, status='RUNNING'))
    fi_sha = S.sha(target) if check_hash else None
    if check_hash and rc.get('fitting_inputs_sha256') != fi_sha:
        raise ValueError('radius_comparison.json does not belong to the current fitting_inputs.hdf5 (sha256 differs)')
    ref = T.references(cfg)
    if json.dumps(rc['radius_references']['global_fixed'], sort_keys=True) != json.dumps(I.json_safe(ref['global_fixed']), sort_keys=True):
        raise ValueError('runner radius_references global_fixed differs from the one recorded in radius_comparison.json')
    fit_binning = rc['stacking']['fit_binning']
    if fit_binning == 'adaptive_merged':
        bins = [(b['label'], b['log_mass_low'], b['log_mass_high']) for b in rc['fit_bins']]
    else:
        bins = [(b['label'], b['log_mass_low'], b['log_mass_high']) for b in ref['per_mass_bin']]
    timings = {}
    with h5py.File(target, 'r') as f, SF.fast_rest_of_prepare(I, R, P, T, cfg, cache_gib=cache_gib, chunk=chunk,
                                                              timings=timings) as state:
        if 'noise_var' not in f:
            raise ValueError('Schema-5 fitting inputs need noise_var')
        summary = I.stack_products(cfg, f, bins, ref['global_fixed'], out)
    summary = I.json_safe(summary)
    rec.update(status='DONE', finished_utc=FC.utc_now(), fit_binning=fit_binning, bins=[b[0] for b in bins],
               fitting_inputs_sha256_checked=fi_sha, out_sha256=S.sha(out),
               code_sha256={p.name: S.sha(p) for p in (Path(I.__file__), Path(R.__file__))},
               wall_s=time.time()-t0, cpu_s=time.process_time()-c0, steps=timings, cache=state.get('cache_stats'),
               maxrss_GiB=FC.rusage()['main_maxrss_GiB'])
    if summary_path:
        FC.write_json(summary_path, dict(file=out.name, sha256=rec['out_sha256'], bins=summary,
                                         note='radius_comparison.json stacking.stack_statistics equivalent (file, sha256, bins)'))
        rec['summary'] = str(summary_path)
    if receipt:
        FC.write_json(receipt, rec)
    return rec
