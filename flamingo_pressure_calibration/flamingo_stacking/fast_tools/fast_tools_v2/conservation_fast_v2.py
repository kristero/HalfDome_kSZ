"""Parallel exact conservation check for fullsnap_production_v2, extraction schema 5 (BB F1_fast_merge_prepare, 2026-11-26;
NEW file).

Reproduces cleanup_checkpoints.clean(cfg, snap, verify_only=True) (validated texts: fast_common_v2.VALIDATED_SOURCES
['cleanup_checkpoints.py:clean'] and [':totals']) and writes the same products: <output>/checkpoint_conservation.json and
<output>/performance_totals.npz. Checkpoints are never removed here (the campaign keeps them: retain_file_checkpoints);
deleting payloads stays with the standard cleanup_checkpoints.py.

Production sums, with totals(D) = sum over blocks B_t = rows [32 t, 32 t + 32) of np.sum(D[B_t], axis=0) added in t order:
    source side  X_src = ((totals(D_f0) + totals(D_f1)) + ...) over the checkpoints f in qa['sources'] order
    merged side  X_mrg = totals(D_merged)
for D in sums, hsml_hist, xray_sums, noise_sums; pass if max relative difference < 5e-11 (floats) and the histograms
are equal. Here (all bitwise equal to production):
  * every checkpoint's totals() is the UNCHANGED cleanup_checkpoints.totals run in a worker; the main process adds the
    per-file results in qa['sources'] order with production's statements;
  * the merged side is split into ranges of whole 32-row blocks; a worker returns, for each float dataset, the block sums
    np.sum(D[B_t], axis=0) of its range (the production statement on the same 32 rows), and the main process adds them in t
    order into a zero array (production's result += ...). The uint64 histogram is exact in any order, so a worker returns
    its range total;
  * sha256 of the checkpoints and of the three products is computed in parallel; every other statement is production's.
The record differs from production only in verification_CPU_seconds (here main + worker CPU) and
verification_wall_seconds.
"""
import json
import os
import re
import time
from pathlib import Path

import h5py
import numpy as np

import cleanup_checkpoints as CL
import fast_common_v2 as FC
import pipeline as S

FLOAT_DATASETS = ('sums', 'xray_sums', 'noise_sums')


def file_task(path):
    """totals() of one checkpoint (unchanged production function) and its per-halo CPU columns."""
    S.guard()
    c0 = time.process_time()
    with h5py.File(path) as part:
        a, h, xr = CL.totals(part['sums']), CL.totals(part['hsml_hist']), CL.totals(part['xray_sums'])
        ns = CL.totals(part['noise_sums'])
        perf = ((part['rows'][:], part['halo_cpu_seconds'][:], part['write_cpu_seconds'][:])
                if 'halo_cpu_seconds' in part else None)
    return str(path), a, h, xr, ns, perf, dict(task_cpu_s=time.process_time()-c0, **FC.worker_rusage())


def merged_task(task):
    """Block sums of the merged file over [lo, hi) (lo, hi multiples of 32, or hi = n)."""
    path, lo, hi = task
    S.guard()
    c0 = time.process_time()
    out = {}
    with h5py.File(path) as merged:
        for name in FLOAT_DATASETS+('hsml_hist',):
            dataset = merged[name]
            dtype = np.uint64 if dataset.dtype.kind in 'ui' else np.float64
            if dtype is np.uint64:
                total = np.zeros(dataset.shape[1:], dtype=dtype)
                for start in range(lo, hi, 32):
                    S.guard()
                    total += np.sum(dataset[start:start+32], axis=0, dtype=dtype)
                out[name] = total
            else:
                blocks = np.empty((len(range(lo, hi, 32)),)+dataset.shape[1:], dtype=dtype)
                for t, start in enumerate(range(lo, hi, 32)):
                    S.guard()
                    blocks[t] = np.sum(dataset[start:start+32], axis=0, dtype=dtype)
                out[name] = blocks
    return lo, hi, out, dict(task_cpu_s=time.process_time()-c0, **FC.worker_rusage())


def fast_conservation(cfg, snap, procs=4, range_rows=16384, verify_only=True, receipt=None, skip_guard=False):
    if not verify_only:
        raise ValueError('fast_conservation only verifies; remove checkpoint payloads with cleanup_checkpoints.py')
    if range_rows % 32:
        raise ValueError('range_rows must be a multiple of 32 (the totals() block)')
    started_cpu, started_wall = FC.rusage(), time.time()
    S.guard()
    root = S.output(cfg, snap).resolve()
    rec = dict(tool='fast_conservation', snapshot=snap, root=str(root), procs=procs, range_rows=range_rows,
               started_utc=FC.utc_now(), host=os.uname()[1], pid=os.getpid(), tool_sha256=FC.tool_hashes(),
               versions=dict(numpy=np.__version__, h5py=h5py.__version__, hdf5=h5py.version.hdf5_version))
    if receipt:
        FC.write_json(receipt, dict(rec, status='RUNNING'))
    meta = json.loads((root/'catalogue.json').read_text())
    qa = json.loads((root/'extraction_verification.json').read_text())
    prepared = json.loads((root/'radius_comparison.json').read_text())
    with FC.TreeRSS() as tree, FC.pool(procs, skip_guard) as pool:
        if not qa['passed'] or meta['identity'] != S.identity(cfg, snap)[0]:
            raise ValueError('A successful current extraction is required before cleanup')
        files = [root/'files'/name for name in qa['sources']]
        products = [root/'shell_sums.hdf5', root/'fitting_inputs.hdf5', root/'catalogue.npz']
        present = [p for p in files if p.exists()]
        digest = {Path(p).name: d for p, d, _ in pool.map(FC.sha_task, [str(p) for p in products+present], chunksize=1)}
        if (qa['merged_sha256'] != digest['shell_sums.hdf5'] or
            prepared['fitting_inputs_sha256'] != digest['fitting_inputs.hdf5'] or
            prepared['catalogue_sha256'] != digest['catalogue.npz']):
            raise ValueError('Raw/prepared/catalogue hash changed; no checkpoints removed')
        previous = root/'checkpoint_cleanup.json'
        for path in files:
            if not path.resolve().is_relative_to(root/'files') or not re.fullmatch(r'file_\d{3}\.hdf5', path.name):
                raise ValueError('Checkpoint path is outside the intended output')
        if previous.exists() and all(not p.exists() for p in files):
            record = json.loads(previous.read_text())
            if record['passed'] and record['raw_sha256'] == qa['merged_sha256']:
                return record
        proof = root/'checkpoint_conservation.json'
        if any(not p.exists() for p in files):
            record = json.loads(proof.read_text()) if proof.exists() else {}
            if (not record.get('passed') or record.get('raw_sha256') != qa['merged_sha256']
                or record.get('source_sha256') != qa['sources']):
                raise ValueError('Missing checkpoint without a valid saved conservation proof')
            remaining = [p for p in files if p.exists()]
            if any(digest[p.name] != qa['sources'][p.name] for p in remaining):
                raise ValueError('A remaining checkpoint changed after verification')
            record['resumed_from_saved_conservation'] = True
            return record                                   # verify_only: nothing removed
        n = meta['n_haloes']
        for path in files:
            receipt_ = json.loads(path.with_suffix('.json').read_text())
            if (receipt_['identity'] != meta['identity'] or receipt_['sha256'] != qa['sources'][path.name]
                or digest[path.name] != qa['sources'][path.name]):
                raise ValueError('Checkpoint changed; no cleanup allowed')
        t0 = time.time()
        with h5py.File(root/'shell_sums.hdf5') as merged:
            n_rows = merged['sums'].shape[0]
            shapes = {k: merged[k].shape[1:] for k in FLOAT_DATASETS+('hsml_hist',)}
        ranges = [(str(root/'shell_sums.hdf5'), lo, min(lo+range_rows, n_rows)) for lo in range(0, n_rows, range_rows)]
        # checkpoint tasks are queued first and consumed first, so merged results are never held for long
        file_results = pool.imap(file_task, [str(p) for p in files], chunksize=1)
        merged_iter = pool.imap(merged_task, ranges, chunksize=1)
        source_sums, source_hist, source_xray, source_noise = None, None, None, None
        cpu, writing = np.zeros(n), np.zeros(n)
        sizes, wstats = {}, []
        for path, (p, a, h, xr, ns, perf, st) in zip(files, file_results):
            if p != str(path):
                raise RuntimeError('checkpoint results out of order')
            source_sums = a if source_sums is None else source_sums+a
            source_hist = h if source_hist is None else source_hist+h
            source_xray = xr if source_xray is None else source_xray+xr
            source_noise = ns if source_noise is None else source_noise+ns
            if perf is not None:
                np.add.at(cpu, perf[0], perf[1])
                np.add.at(writing, perf[0], perf[2])
            sizes[path.name] = path.stat().st_size
            wstats.append(st)
        file_wall = time.time()-t0
        totals = {k: np.zeros(shapes[k], dtype=np.uint64 if k == 'hsml_hist' else np.float64)
                  for k in FLOAT_DATASETS+('hsml_hist',)}
        expected = 0
        for lo, hi, out, st in merged_iter:
            if (lo, hi) != ranges[expected][1:]:
                raise RuntimeError('merged ranges out of order')
            expected += 1
            for k in FLOAT_DATASETS:
                for block_sum in out[k]:
                    totals[k] += block_sum                   # production: result += np.sum(block, axis=0), t order
            totals['hsml_hist'] += out['hsml_hist']
            wstats.append(st)
        merged_wall = time.time()-t0-file_wall
        sums, hist, xsums, nsums = totals['sums'], totals['hsml_hist'], totals['xray_sums'], totals['noise_sums']
    if source_sums is None:
        raise ValueError('No checkpoint sources recorded')
    relative = np.abs(source_sums-sums)/np.maximum(np.abs(source_sums), 1e-100)
    xrelative = np.abs(source_xray-xsums)/np.maximum(np.abs(source_xray), 1e-300)
    nrelative = np.abs(source_noise-nsums)/np.maximum(np.abs(source_noise), 1e-300)
    relative = np.r_[relative.ravel(), xrelative.ravel(), nrelative.ravel()]
    passed = bool(np.max(relative) < 5e-11 and np.array_equal(source_hist, hist))
    if not passed:
        if receipt:
            FC.write_json(receipt, dict(rec, status='FAILED', max_relative=float(np.max(relative)),
                                        histogram_counts_exact=bool(np.array_equal(source_hist, hist))))
        raise ValueError('Independent global sum/histogram conservation failed; every checkpoint retained')
    np.savez_compressed(root/'performance_totals.npz', halo_CPU_seconds=cpu, writing_CPU_seconds=writing)
    ended = FC.rusage()
    record = dict(passed=True, max_relative_sum_difference=float(relative.max()), histogram_counts_exact=True,
        max_relative_noise_sum_difference=float(nrelative.max()),
        verification_CPU_seconds=(ended['main_cpu_s']+ended['children_cpu_s']
                                  - started_cpu['main_cpu_s']-started_cpu['children_cpu_s']),
        verification_wall_seconds=time.time()-started_wall,
        source_sha256=qa['sources'], raw_sha256=qa['merged_sha256'], prepared_sha256=prepared['fitting_inputs_sha256'],
        checkpoint_bytes=sum(sizes.values()), payloads_removed=not verify_only,
        retained='Raw merged sums, fitting basis, JSON receipts and performance totals',
        scope='Independent aggregate conservation and checksums; fit accuracy is a separate gate')
    S.write_json(root/'checkpoint_conservation.json', record)
    rec.update(status='DONE', finished_utc=FC.utc_now(), passed=True, files=len(files), merged_rows=n_rows,
               merged_ranges=len(ranges), wall_s=dict(total=time.time()-started_wall, files=file_wall, merged=merged_wall),
               cpu_s=dict(main=ended['main_cpu_s']-started_cpu['main_cpu_s'],
                          children=ended['children_cpu_s']-started_cpu['children_cpu_s']),
               rss_GiB=dict(peak_tree=tree.peak_GiB, main_max=ended['main_maxrss_GiB'],
                            worker_max=max([s['maxrss_GiB'] for s in wstats], default=None)),
               record=dict(max_relative_sum_difference=record['max_relative_sum_difference'],
                           max_relative_noise_sum_difference=record['max_relative_noise_sum_difference']))
    if receipt:
        FC.write_json(receipt, rec)
    return record
