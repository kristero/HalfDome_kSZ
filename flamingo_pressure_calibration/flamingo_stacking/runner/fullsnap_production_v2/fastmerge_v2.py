"""Fast exact merge for fullsnap_production_v2, extraction schema 5 (BB F1_fast_merge_prepare, 2026-11-26; NEW file).

Reproduces pipeline.merge (validated function text: fast_common_v2.VALIDATED_SOURCES['pipeline.py:merge']) and writes the
same completion markers: <output>/shell_sums.hdf5 and <output>/extraction_verification.json. Ported from the L2p8 pilot
tool AW_l2p8_pilot_z0_20261101/fastmerge/code/fm_merge.py (bit-identity test and full 0078 run passed, 2026-11-04/05) to the
four schema-5 datasets.

Production (pipeline.merge), for each checkpoint file f = 0 .. n_files-1 in order and each row k of f, with h = rows_f[k]:
    D[h] = D[h] + D_f[k]   for D in sums, hsml_hist, xray_sums, noise_sums
(D starts at the HDF5 fill value 0; float64 + float64, and uint64 + uint32 -> uint64 for hsml_hist), one HDF5 row write per
contributing file (each write recompresses that halo's 1-row chunk). Then the SOAP aperture gate reads every merged row h
and forms measured_y = sums[h][:, :, 0, 3, :end].sum(), measured_n = sums[h][:, :, :, 0, :end].sum(), end =
searchsorted(storage_edges, 1).

Here:
  1. Partition. Halo rows are cut into contiguous partitions [lo, hi) of --block rows.
  2. Accumulate (worker processes). A worker visits the files in ascending f, reads the contiguous slice of each file's rows
     inside [lo, hi) in sub-blocks, and runs acc[idx] += D_f[k0:k1]. Rows are strictly increasing within a file (checked),
     so each element sees the same IEEE operation D[h] + D_f[k], in the same file order.
  3. Aperture sums. The worker evaluates the production expressions on a fresh copy of every row of [lo, hi) (untouched
     rows are zeros, as the fill value read by production).
  4. Encode. The worker writes the touched rows into an in-memory HDF5 file (driver 'core') with production's dataset
     creation statements (chunk = one row, gzip 4, shuffle) and returns each stored chunk (read_direct_chunk), so HDF5's
     own filter pipeline encodes, as in production.
  5. Write. The main process creates shell_sums.tmp with production's statements and attribute order and writes the chunks
     with write_direct_chunk in partition order; rows that no file touches stay unallocated (fill value), as in production.
     Then it renames to shell_sums.hdf5, re-reads a sample of rows to confirm the aperture sums, and runs the production gate
     statements on the per-row sums: same qa dictionary and pass rule, written with pipeline.write_json.
Source checks are production's (receipt identity == pipeline.identity, receipt sha256 == sha256 of the file; hashed in
parallel). Refuses when shell_sums.hdf5 exists. The whole-file sha256 differs from a production merge by construction
(chunk allocation order); every dataset, attribute and stored chunk is identical (BB F1 gate).
"""
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np

import fast_common_v2 as FC
import pipeline as S

DATASETS = ('sums', 'hsml_hist', 'xray_sums', 'noise_sums')
XRAY_UNITS = ('L_X erg/s (physical CGS factor of the chosen band); n_e physical Mpc^-3; T K; '
              'n_X = sum(L_X n_e) / sum(L_X) in physical Mpc^-3; '
              'P_X = k_B sum(L_X n_e T) / sum(L_X) in J per physical Mpc^3 with k_B = 1.380649e-23 J/K')
COUNT_SCOPE = ('Retained not_recent_AGN gas versus SOAP all-phase gas count; removed heated particles contribute to this '
               'diagnostic difference. Y200 uses the matching AGN-removed SOAP field.')


def layout(cfg):
    """{dataset: (row shape, checkpoint dtype, merged dtype)} of the schema-5 merge."""
    nb, nh = len(cfg['storage_edges'])-1, len(cfg['hsml_edges'])-1
    nph, nx, nn = len(S.AXES['phase']), len(S.XRAY_QUANTITIES), len(S.NOISE_QUANTITIES)
    return dict(sums=((2, 3, nph, 6, nb), 'float64', 'float64'),
                hsml_hist=((2, nb, nh), 'uint32', 'uint64'),
                xray_sums=((2, 3, nph, nx, nb), 'float64', 'float64'),
                noise_sums=((2, 3, nph, nn, nb), 'float64', 'float64'))


def work(task):
    """One partition [lo, hi): accumulate in file order, aperture sums per row, encode touched rows with HDF5's filters."""
    p, lo, hi, slices, root, lay, end, sub = task
    S.guard()
    c0, w0 = time.process_time(), time.time()
    m = hi-lo
    acc = {k: np.zeros((m,)+tuple(shape), dtype=mdt) for k, (shape, cdt, mdt) in lay.items()}
    touched = np.zeros(m, bool)
    previous = -1
    file_rows = 0
    for f, k0, k1 in slices:                          # ascending file order (checked)
        if f <= previous:
            raise RuntimeError(f'partition {p}: files not in ascending order')
        previous = f
        with h5py.File(Path(root)/'files'/f'file_{f:03d}.hdf5', 'r') as part:
            rows = part['rows'][k0:k1].astype(np.int64)
            if not len(rows) or rows[0] < lo or rows[-1] >= hi or np.any(np.diff(rows) <= 0):
                raise RuntimeError(f'partition {p}, file {f}: rows differ from the plan')
            for a in range(0, k1-k0, sub):
                b = min(a+sub, k1-k0)
                idx = rows[a:b]-lo
                for k, (shape, cdt, mdt) in lay.items():
                    x = part[k][k0+a:k0+b]
                    if x.dtype != np.dtype(cdt) or x.shape[1:] != tuple(shape):
                        raise RuntimeError(f'file {f}: {k} has dtype/shape {x.dtype} {x.shape}, expected {cdt} {shape}')
                    acc[k][idx] += x                  # == acc[h] + D_f[k] (unique idx), file order
                touched[idx] = True
            file_rows += k1-k0
    c1 = time.process_time()
    measured_y, measured_n = np.empty(m), np.empty(m)
    for i in range(m):
        a = np.array(acc['sums'][i])                  # fresh C-contiguous row, as f['sums'][h] in production
        measured_y[i] = a[:, :, 0, 3, :end].sum()
        measured_n[i] = a[:, :, :, 0, :end].sum()
    c2 = time.process_time()
    rows_t = np.flatnonzero(touched)
    chunks = {}
    nbytes = {}
    with h5py.File(f'f1_core_{os.getpid()}_{p}', 'w', driver='core', backing_store=False) as g:
        for k, (shape, cdt, mdt) in lay.items():
            shape = tuple(shape)
            if not len(rows_t):
                chunks[k], nbytes[k] = [], 0
                continue
            d = g.create_dataset(k, shape=(len(rows_t),)+shape, dtype=mdt, chunks=(1,)+shape, compression='gzip',
                                 shuffle=True)
            for a in range(0, len(rows_t), 128):
                d[a:a+128] = acc[k][rows_t[a:a+128]]
            zero = (0,)*len(shape)
            chunks[k] = [d.id.read_direct_chunk((j,)+zero) for j in range(len(rows_t))]
            nbytes[k] = int(sum(len(c[1]) for c in chunks[k]))
        del acc
    c3 = time.process_time()
    stats = dict(p=p, lo=lo, hi=hi, rows_touched=int(len(rows_t)), slices=len(slices), file_rows=int(file_rows),
                 cpu_accumulate_s=c1-c0, cpu_aperture_s=c2-c1, cpu_encode_s=c3-c2, wall_s=time.time()-w0,
                 bytes=nbytes, **FC.worker_rusage())
    return p, lo, rows_t+lo, chunks, measured_y, measured_n, stats


def plan(root, n_files, n, block, lay):
    """Rows of every checkpoint (strictly increasing, inside [0, n)), slices per partition, xray_band attrs in file order."""
    rows, bands = [], []
    for i in range(n_files):
        with h5py.File(root/'files'/f'file_{i:03d}.hdf5', 'r') as f:
            r = f['rows'][:].astype(np.int64)
            bands.append(f.attrs['xray_band'])
            for k, (shape, cdt, mdt) in lay.items():
                if f[k].shape != (len(r),)+tuple(shape) or f[k].dtype != np.dtype(cdt):
                    raise RuntimeError(f'file {i}: {k} has dtype/shape {f[k].dtype} {f[k].shape}, expected {cdt} {shape}')
        if len(r) and (np.any(np.diff(r) <= 0) or r[0] < 0 or r[-1] >= n):
            raise RuntimeError(f'file {i}: rows not strictly increasing or outside the catalogue')
        rows.append(r)
    bounds = np.unique(np.r_[np.arange(0, n, block), n]).astype(np.int64)
    per = [[] for _ in range(len(bounds)-1)]
    for i, r in enumerate(rows):
        k = np.searchsorted(r, bounds)
        for q in np.flatnonzero(np.diff(k) > 0):
            per[q].append((i, int(k[q]), int(k[q+1])))
    mult = np.zeros(n, np.int32)
    for r in rows:
        mult[r] += 1
    return bounds, per, rows, bands, mult


def fast_merge(cfg, snap, procs=4, block=1024, sub=128, readback=2000, receipt=None, skip_guard=False):
    """pipeline.merge with block accumulation in `procs` worker processes. Returns the tool receipt (dict)."""
    t_start = time.time()
    S.guard()
    root = S.output(cfg, snap)
    meta = json.loads((root/'catalogue.json').read_text())
    n, nb, nh = meta['n_haloes'], len(cfg['storage_edges'])-1, len(cfg['hsml_edges'])-1
    target = root/'shell_sums.hdf5'
    if target.exists():
        raise ValueError('Merged product exists; preserve it and use analyse for post-processing')
    if block < 1 or sub < 1 or procs < 1:
        raise ValueError('block, sub and procs must be positive')
    lay = layout(cfg)
    end = int(np.searchsorted(cfg['storage_edges'], 1.))
    ident = S.identity(cfg, snap)[0]
    rec = dict(tool='fast_merge', snapshot=snap, root=str(root), procs=procs, block=block, sub=sub, n_haloes=n,
               n_files=meta['n_files'], identity=ident, started_utc=FC.utc_now(), host=os.uname()[1], pid=os.getpid(),
               tool_sha256=FC.tool_hashes(),
               versions=dict(numpy=np.__version__, h5py=h5py.__version__, hdf5=h5py.version.hdf5_version))
    if receipt:
        FC.write_json(receipt, dict(rec, status='RUNNING'))
    with FC.TreeRSS() as tree, FC.pool(procs, skip_guard) as pool:
        # 1. sources: production's identity and sha256 checks (hashes in parallel)
        t0 = time.time()
        paths = [root/'files'/f'file_{i:03d}.hdf5' for i in range(meta['n_files'])]
        receipts = [json.loads(path.with_suffix('.json').read_text()) for path in paths]
        digests = pool.map(FC.sha_task, [str(path) for path in paths], chunksize=1)
        sources = {}
        for i, (path, r, (_, digest, _)) in enumerate(zip(paths, receipts, digests)):
            if r['identity'] != ident or r['sha256'] != digest:
                raise ValueError(f'Incomplete or stale file task {i}')
            sources[path.name] = r['sha256']
        hash_wall = time.time()-t0
        # 2. plan
        t0 = time.time()
        bounds, per, rows, bands, mult = plan(root, meta['n_files'], n, block, lay)
        tasks = [(q, int(bounds[q]), int(bounds[q+1]), per[q], str(root), lay, end, sub)
                 for q in range(len(per)) if per[q]]
        planned = int(sum(k1-k0 for t in tasks for _, k0, k1 in t[3]))
        total = int(sum(len(r) for r in rows))
        if planned != total:
            raise RuntimeError(f'plan covers {planned} of {total} checkpoint rows')
        touched = int((mult > 0).sum())
        plan_wall = time.time()-t0
        # 3. merge: workers accumulate/encode, the main process writes chunks in partition order
        t0 = time.time()
        measured_y, measured_n = np.zeros(n), np.zeros(n)        # untouched rows read as the fill value 0 in production
        stats, written = [], 0
        tmp = target.with_suffix('.tmp')
        with h5py.File(tmp, 'w') as out:
            out.attrs['identity'] = meta['identity']
            out.create_dataset('edges', data=cfg['storage_edges'])
            out.create_dataset('hsml_edges', data=cfg['hsml_edges'])
            sums = out.create_dataset('sums', shape=(n, 2, 3, len(S.AXES['phase']), 6, nb), dtype='float64',
                                      chunks=(1, 2, 3, len(S.AXES['phase']), 6, nb), compression='gzip', shuffle=True)
            hist = out.create_dataset('hsml_hist', shape=(n, 2, nb, nh), dtype='uint64',
                                      chunks=(1, 2, nb, nh), compression='gzip', shuffle=True)
            nx = len(S.XRAY_QUANTITIES)
            xsums = out.create_dataset('xray_sums', shape=(n, 2, 3, len(S.AXES['phase']), nx, nb), dtype='float64',
                                       chunks=(1, 2, 3, len(S.AXES['phase']), nx, nb), compression='gzip', shuffle=True)
            out.attrs['xray_quantities'] = json.dumps(S.XRAY_QUANTITIES)
            out.attrs['xray_axes'] = json.dumps(S.XRAY_AXES)
            out.attrs['xray_units'] = XRAY_UNITS
            nn = len(S.NOISE_QUANTITIES)
            nsums = out.create_dataset('noise_sums', shape=(n, 2, 3, len(S.AXES['phase']), nn, nb), dtype='float64',
                                       chunks=(1, 2, 3, len(S.AXES['phase']), nn, nb), compression='gzip', shuffle=True)
            out.attrs['noise_quantities'] = json.dumps(S.NOISE_QUANTITIES)
            out.attrs['noise_axes'] = json.dumps(S.NOISE_AXES)
            out.attrs['noise_units'] = S.NOISE_UNITS
            for band in bands:                                   # production sets it once per file, in file order
                out.attrs['xray_band'] = band
            ids = dict(sums=sums.id, hsml_hist=hist.id, xray_sums=xsums.id, noise_sums=nsums.id)
            zeros = {k: (0,)*len(lay[k][0]) for k in DATASETS}
            expected = 0
            last = time.time()
            for p, lo, rows_t, chunks, my, mn, st in pool.imap(work, tasks, chunksize=1):
                if p != tasks[expected][0]:
                    raise RuntimeError('results out of partition order')
                expected += 1
                S.guard()
                for j, h in enumerate(rows_t.tolist()):
                    for k in DATASETS:
                        mask, data = chunks[k][j]
                        ids[k].write_direct_chunk((h,)+zeros[k], data, mask)
                measured_y[lo:lo+len(my)] = my
                measured_n[lo:lo+len(mn)] = mn
                written += len(rows_t)
                stats.append(st)
                if receipt and time.time()-last > 60:
                    last = time.time()
                    FC.write_json(receipt, dict(rec, status='RUNNING', partitions_done=expected, partitions=len(tasks),
                                                rows_written=written, rows_touched=touched,
                                                elapsed_merge_s=time.time()-t0))
        if written != touched or expected != len(tasks):
            raise RuntimeError(f'wrote {written} of {touched} touched rows')
        tmp.replace(target)
        merge_wall = time.time()-t0
        # 4. read-back check of the aperture sums on a sample of stored rows (touched and untouched)
        t0 = time.time()
        rng = np.random.default_rng(20261126)
        sample = np.unique(np.r_[rng.choice(n, size=min(readback, n), replace=False), np.flatnonzero(mult > 1)[:readback]])
        bad = 0
        with h5py.File(target, 'r') as f:
            for h in sample.tolist():
                a = f['sums'][h]
                if not (a[:, :, 0, 3, :end].sum() == measured_y[h] and a[:, :, :, 0, :end].sum() == measured_n[h]):
                    bad += 1
        if bad:
            raise RuntimeError(f'{bad} of {len(sample)} re-read rows give different aperture sums')
        readback_wall = time.time()-t0
        # 5. production SOAP aperture gate statements on the per-row sums
        t0 = time.time()
        cat = np.load(root/'catalogue.npz')
        y200, ngas200 = cat['Y200_noagn'], cat['Ngas200']
        rel, count_delta = [], []
        for h in range(n):
            if y200[h] > 0:
                rel.append(measured_y[h]/y200[h]-1)
            count_delta.append(measured_n[h]-ngas200[h])
        qa = dict(identity=meta['identity'], sources=sources, merged_sha256=S.sha(target),
                  median_abs_Y200_error=float(np.median(np.abs(rel))) if rel else None,
                  p99_abs_Y200_error=float(np.quantile(np.abs(rel), .99)) if rel else None,
                  max_abs_count_delta=float(np.max(np.abs(count_delta))))
        qa['count_difference_scope'] = COUNT_SCOPE
        qa['passed'] = bool(rel and qa['median_abs_Y200_error'] < .001 and qa['p99_abs_Y200_error'] < .05)
        S.write_json(root/'extraction_verification.json', qa)
        gate_wall = time.time()-t0
    ru = FC.rusage()
    rec.update(status='DONE' if qa['passed'] else 'GATE_FAILED', finished_utc=FC.utc_now(),
               sources_checked=len(sources), checkpoint_rows=total, partitions=len(tasks), haloes_touched=touched,
               haloes_untouched=int(n-touched), rows_written=written, multiplicity_hist=np.bincount(mult).tolist(),
               readback_rows=int(len(sample)), readback_mismatches=bad,
               wall_s=dict(total=time.time()-t_start, hash=hash_wall, plan=plan_wall, merge=merge_wall,
                           readback=readback_wall, gate=gate_wall),
               cpu_s=dict(main=ru['main_cpu_s'], children=ru['children_cpu_s'],
                          workers_accumulate=float(sum(s['cpu_accumulate_s'] for s in stats)),
                          workers_aperture=float(sum(s['cpu_aperture_s'] for s in stats)),
                          workers_encode=float(sum(s['cpu_encode_s'] for s in stats)),
                          workers_hash=float(sum(d[2] for d in digests))),
               rss_GiB=dict(peak_tree=tree.peak_GiB, main_max=ru['main_maxrss_GiB'],
                            worker_max=max([s['maxrss_GiB'] for s in stats], default=None)),
               output=dict(path=str(target), size_bytes=target.stat().st_size, merged_sha256=qa['merged_sha256']),
               stored_chunk_bytes={k: int(sum(s['bytes'][k] for s in stats)) for k in DATASETS},
               gate=dict(passed=qa['passed'], median_abs_Y200_error=qa['median_abs_Y200_error'],
                         p99_abs_Y200_error=qa['p99_abs_Y200_error'], max_abs_count_delta=qa['max_abs_count_delta']))
    if receipt:
        FC.write_json(receipt, rec)
    if not qa['passed']:
        raise RuntimeError('SOAP aperture gate failed; measurements retained for diagnosis')
    return rec
