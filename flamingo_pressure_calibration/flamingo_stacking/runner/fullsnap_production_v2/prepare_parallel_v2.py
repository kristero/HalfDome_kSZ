"""Parallel exact prepare for fullsnap_production_v2, extraction schema 5 (BB F1_fast_merge_prepare, 2026-11-26; NEW file).

prepare_inputs.prepare(cfg, snap) = checks, make_basis (one halo row at a time; most of the serial prepare time), then the
rest (weights, measurements, views, rule products, stack products, radius_comparison.json). Here make_basis is replaced by
parallel_basis, which splits the halo rows over worker processes and writes the same fitting_inputs.hdf5 (every dataset,
attribute and chunk layout); then the UNCHANGED prepare_inputs.prepare(cfg, snap) runs, finds fitting_inputs.hdf5, checks
its raw/catalogue/code hash attributes as it always does, and writes the rest. Completion markers are therefore those of
`pipeline.py --stage prepare`: fitting_inputs.hdf5, radius_comparison.json, stack_statistics.hdf5. Ported from the L2p8
pilot tool AW_l2p8_pilot_z0_20261101/fastmerge/code/pp_basis.py (bit-identity test, full 0078 run and independent check
passed, 2026-11-05) to schema 5 (noise_var datasets and attributes).

make_basis statements (validated text: fast_common_v2.VALIDATED_SOURCES['prepare_inputs.py:make_basis']), per halo row h,
with a = sums[h] (2, 3, 1, 6, nb), V = P.volume(fine), q = 3 (P, y) or 4 (E, electrons), norm = p200[h]/PE_PER_Y_VOLUME
(P) or ne_scale[h] (E), D = V*r200c[h]**3*norm:
    counts/a2ii = a[0, :, 0, 0].sum(0);  counts/hb = a[:, 0, 0, 0].sum(0)
    F/a2ii = a[0, :, 0, q].sum(0)/D;  F/all = a[:, :, 0, q].sum((0, 1))/D;  F/hb = a[:, 0, 0, q].sum(0)/D
    noise_var/F/a2ii = noise_sums[h][0, :, 0, q-3].sum(0)/D**2
    smoothing/selected35, smoothing/all_legacy = histogram_median(coarsen_hist(hsml_hist[h, 1 or 0], fine, grid), hsml_edges)
Here:
  1. Partitions [lo, hi) of --part-rows rows; every lo is a multiple of the output chunk rows c = min(128, n); a tail
     shorter than c joins the previous partition.
  2. Workers read blocks of --block rows (read_direct into C-contiguous arrays) and run the float statements verbatim, one
     row at a time, on a = a_blk[i] (same shape and strides as production's raw_sums[h]). The medians call the production
     functions coarsen_hist and histogram_median on the whole block (halo axis behind the shell axis): uint64 additions,
     cumulative sums, a first-index argmax and a gather act element-wise, so every row equals the per-row result; the first
     row of every block is also recomputed with the per-row call and must agree bitwise.
  3. Each worker writes its partition into an in-memory HDF5 file with prepare_inputs.dataset (the production layout:
     float64, chunks (c, ncol), gzip 4, shuffle) and returns the stored chunks.
  4. The main process creates fitting_inputs.tmp with make_basis's statements and order (root attributes, edges, haloes/*,
     the profile/count/noise_var/smoothing datasets via prepare_inputs.dataset, the noise_var attributes), writes every chunk
     with write_direct_chunk at row lo + k c, checks that every dataset has ceil(n/c) allocated chunks, and renames the file.
No extra attribute is written, so the unchanged prepare() accepts the file exactly as one written by make_basis.
"""
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np

import fast_common_v2 as FC
import physics as P
import pipeline as S
import prepare_inputs as I
import truncation as T

NOISE_DEFINITION = (
    'var_hj = S2_hj / D_hj^2: particle-noise variance of the halo-assigned profile value f_hj = X_hj / D_hj '
    '(P/a2ii: X = sum_p y_p, D = V_j r200c^3 P200 / PE_PER_Y_VOLUME; E/a2ii: X = sum_p N_e,p, D = V_j r200c^3 ne_scale) '
    'with S2_hj = sum_p q_p^2 over the same particles (shell_sums noise_sums, kept side, all binding classes). '
    'Delta method: Var(ln f_hj) ~ var_hj / f_hj^2. Coarser shells: postrules.rebin_noise_var.')
NOISE_SOURCE = 'shell_sums.hdf5 noise_sums[h, 0, :, 0, q].sum(binding), q = 0 (S2_y) for P, 1 (S2_electrons) for E'
HALO_KEYS = ('halo_index', 'm200c', 'r200c', 'r200m', 'r500c', 'p200', 'ne_scale', 'weight', 'block', 'fold',
             'eps_over_r200c')


def names_and_widths(nb, ncoarse, nlegacy, has_noise):
    """Datasets in make_basis creation order, with their column counts."""
    out = [(f'{field}/{selection}', nb) for field in ('P', 'E') for selection in ('a2ii', 'all', 'hb')]
    out += [(f'counts/{selection}', nb) for selection in ('a2ii', 'hb')]
    if has_noise:
        out += [(f'noise_var/{field}/a2ii', nb) for field in ('P', 'E')]
    out += [('smoothing/selected35', ncoarse), ('smoothing/all_legacy', nlegacy)]
    return out


def partitions(n, chunk_rows, part_rows):
    part_rows = max(chunk_rows, part_rows//chunk_rows*chunk_rows)
    bounds = list(range(0, n, part_rows))+[n]
    if len(bounds) > 2 and bounds[-1]-bounds[-2] < chunk_rows:
        del bounds[-2]
    return list(zip(bounds[:-1], bounds[1:]))


def basis_work(task):
    lo, hi, root, fine, coarse, legacy, hsml_edges, n, block, has_noise, p200, ne_scale, r200c = task
    S.guard()
    c0, w0 = time.process_time(), time.time()
    m, nb = hi-lo, len(fine)-1
    widths = names_and_widths(nb, len(coarse)-1, len(legacy)-1, has_noise)
    res = {name: np.empty((m, w)) for name, w in widths}
    t_read = t_rows = t_med = 0.
    spot_checks = 0
    with h5py.File(Path(root)/'shell_sums.hdf5', 'r') as raw:
        raw_sums, raw_hist = raw['sums'], raw['hsml_hist']
        raw_noise = raw['noise_sums'] if has_noise else None
        for b0 in range(lo, hi, block):
            S.guard()
            b1 = min(b0+block, hi)
            ta = time.process_time()
            a_blk = np.empty((b1-b0,)+raw_sums.shape[1:], raw_sums.dtype)
            raw_sums.read_direct(a_blk, np.s_[b0:b1])
            h_blk = np.empty((b1-b0,)+raw_hist.shape[1:], raw_hist.dtype)
            raw_hist.read_direct(h_blk, np.s_[b0:b1])
            if has_noise:
                n_blk = np.empty((b1-b0,)+raw_noise.shape[1:], raw_noise.dtype)
                raw_noise.read_direct(n_blk, np.s_[b0:b1])
            tb = time.process_time()
            for i in range(b1-b0):
                j = b0+i-lo
                a = a_blk[i]
                res['counts/a2ii'][j] = a[0, :, 0, 0].sum(axis=0)
                res['counts/hb'][j] = a[:, 0, 0, 0].sum(axis=0)
                noise = n_blk[i] if has_noise else None
                for field, q in [('P', 3), ('E', 4)]:
                    norm = p200[j]/P.PE_PER_Y_VOLUME if field == 'P' else ne_scale[j]
                    denominator = P.volume(fine)*r200c[j]**3*norm
                    for selection, values in [('a2ii', a[0, :, 0, q].sum(axis=0)),
                                               ('all', a[:, :, 0, q].sum(axis=(0, 1))),
                                               ('hb', a[:, 0, 0, q].sum(axis=0))]:
                        res[f'{field}/{selection}'][j] = values/denominator
                    if noise is not None:
                        res[f'noise_var/{field}/a2ii'][j] = noise[0, :, 0, q-3].sum(axis=0)/denominator**2
            tc = time.process_time()
            for selection, grid, name in [(1, coarse, 'selected35'), (0, legacy, 'all_legacy')]:
                med = I.histogram_median(I.coarsen_hist(np.moveaxis(h_blk[:, selection], 0, 1), fine, grid), hsml_edges)
                res[f'smoothing/{name}'][b0-lo:b1-lo] = med.T
                one = I.histogram_median(I.coarsen_hist(h_blk[0, selection], fine, grid), hsml_edges)
                if not np.array_equal(one.view(np.uint64), res[f'smoothing/{name}'][b0-lo].view(np.uint64)):
                    raise RuntimeError(f'block median differs from the per-row median at row {b0}')
                spot_checks += 1
            td = time.process_time()
            t_read, t_rows, t_med = t_read+tb-ta, t_rows+tc-tb, t_med+td-tc
    te = time.process_time()
    chunks = {}
    with h5py.File(f'f1_basis_core_{os.getpid()}_{lo}', 'w', driver='core', backing_store=False) as g:
        for name, w in widths:
            d = I.dataset(g, name, (m, w))
            if d.chunks != (min(128, n), w):
                raise RuntimeError(f'partition {lo}-{hi}: {name} chunks {d.chunks} differ from the final layout')
            d[...] = res[name]
            c = d.chunks[0]
            chunks[name] = [d.id.read_direct_chunk((k*c, 0)) for k in range(-(-m//c))]
    tf = time.process_time()
    stats = dict(lo=lo, hi=hi, rows=m, cpu_read_s=t_read, cpu_rows_s=t_rows, cpu_medians_s=t_med, cpu_encode_s=tf-te,
                 cpu_total_s=tf-c0, wall_s=time.time()-w0, spot_checks=spot_checks,
                 bytes=int(sum(len(x[1]) for v in chunks.values() for x in v)), **FC.worker_rusage())
    return lo, hi, chunks, stats


def parallel_basis(cfg, snap, procs=4, part_rows=8192, block=256, skip_guard=False):
    """Write <output>/fitting_inputs.hdf5 as prepare_inputs.make_basis does, using `procs` worker processes."""
    root = S.output(cfg, snap)
    meta = json.loads((root/'catalogue.json').read_text())
    verification = json.loads((root/'extraction_verification.json').read_text())
    ref = T.references(cfg)
    fine = np.asarray(cfg['storage_edges'])
    legacy, coarse = np.asarray(ref['measurement_edges']), np.asarray(cfg['fit_edges'])
    target = root/'fitting_inputs.hdf5'
    temporary = target.with_suffix('.tmp')
    cat = dict(np.load(root/'catalogue.npz'))
    n, nb = len(cat['m200c']), len(fine)-1
    if n == 0:
        raise ValueError('No selected haloes; no empty fitting product is released')
    with h5py.File(root/'shell_sums.hdf5', 'r') as raw:
        has_noise = 'noise_sums' in raw
    chunk_rows = min(128, n)
    parts = partitions(n, chunk_rows, part_rows)
    widths = names_and_widths(nb, len(coarse)-1, len(legacy)-1, has_noise)
    stats = []
    with FC.pool(procs, skip_guard) as pool, h5py.File(temporary, 'w') as out:
        arrays = {}
        out.attrs['raw_sha256'] = verification['merged_sha256']
        out.attrs['catalogue_sha256'] = S.sha(root/'catalogue.npz')
        out.attrs['identity'] = meta['identity']
        out.attrs['preparation_code_sha256'] = S.sha(Path(I.__file__))
        out.attrs['redshift'] = meta['redshift']
        out.attrs['smoothing_max_log_error'] = float(np.max(np.diff(np.log(cfg['hsml_edges'])))/2)
        out['edges'], out['fit_edges'], out['measurement_edges'] = fine, coarse, legacy
        halos = out.create_group('haloes')
        for key in HALO_KEYS:
            halos.create_dataset(key, data=cat[key], compression='gzip', shuffle=True)
        for field in ('P', 'E'):
            for selection in ('a2ii', 'all', 'hb'):
                name = f'{field}/{selection}'
                arrays[name] = I.dataset(out, name, (n, nb))
        for selection in ('a2ii', 'hb'):
            name = f'counts/{selection}'
            arrays[name] = I.dataset(out, name, (n, nb))
        if has_noise:
            for field in ('P', 'E'):
                name = f'noise_var/{field}/a2ii'
                arrays[name] = I.dataset(out, name, (n, nb))
            out['noise_var'].attrs['definition'] = NOISE_DEFINITION
            out['noise_var'].attrs['source'] = NOISE_SOURCE
        out.attrs['noise_var_available'] = has_noise
        arrays['smoothing/selected35'] = I.dataset(out, 'smoothing/selected35', (n, len(coarse)-1))
        arrays['smoothing/all_legacy'] = I.dataset(out, 'smoothing/all_legacy', (n, len(legacy)-1))
        if [k for k, _ in widths] != list(arrays):
            raise RuntimeError('dataset list differs from make_basis')
        tasks = [(lo, hi, str(root), fine, coarse, legacy, cfg['hsml_edges'], n, block, has_noise,
                  cat['p200'][lo:hi], cat['ne_scale'][lo:hi], cat['r200c'][lo:hi]) for lo, hi in parts]
        expected = 0
        for lo, hi, chunks, st in pool.imap(basis_work, tasks, chunksize=1):
            if (lo, hi) != parts[expected]:
                raise RuntimeError('partitions out of order')
            expected += 1
            for name, ds in arrays.items():
                if ds.chunks[0] != chunk_rows or len(chunks[name]) != -(-(hi-lo)//chunk_rows):
                    raise RuntimeError(f'{name}: unexpected chunk layout')
                for k, (mask, data) in enumerate(chunks[name]):
                    ds.id.write_direct_chunk((lo+k*chunk_rows, 0), data, mask)
            stats.append(st)
        for name, ds in arrays.items():
            if ds.id.get_num_chunks() != -(-n//chunk_rows):
                raise RuntimeError(f'{name}: {ds.id.get_num_chunks()} chunks allocated, {-(-n//chunk_rows)} expected')
    temporary.replace(target)
    return dict(n_haloes=n, partitions=len(parts), part_rows=part_rows, block=block, chunk_rows=chunk_rows,
                has_noise=has_noise, datasets=[k for k, _ in widths], stats=stats)


def prepare_parallel(cfg, snap, procs=4, part_rows=8192, block=256, receipt=None, skip_guard=False):
    """Checks of prepare(), parallel_basis (if fitting_inputs.hdf5 does not exist yet), then the unchanged prepare()."""
    t_start = time.time()
    S.guard()
    root = S.output(cfg, snap)
    rec = dict(tool='prepare_parallel', snapshot=snap, root=str(root), procs=procs, part_rows=part_rows, block=block,
               started_utc=FC.utc_now(), host=os.uname()[1], pid=os.getpid(), tool_sha256=FC.tool_hashes(),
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
            basis = parallel_basis(cfg, snap, procs, part_rows, block, skip_guard)
        c1, t1 = FC.rusage(), time.time()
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
               products=dict(fitting_inputs_sha256=result['fitting_inputs_sha256'], status=result['status'],
                             stack_statistics=(result['stacking']['stack_statistics'] or {}).get('sha256')))
    if receipt:
        FC.write_json(receipt, rec)
    return rec
