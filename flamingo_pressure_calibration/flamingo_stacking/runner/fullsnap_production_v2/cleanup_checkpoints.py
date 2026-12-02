"""Independently verify a merged output, then remove redundant file payloads.

Conservation covers the six sums, the X-ray sums, the noise sums (schema 5, BB S5_schema5) and the histograms.

Keep raw shell_sums.hdf5, the prepared basis, all JSON receipts and per-halo
performance totals. Only this output's file_NNN.hdf5 checkpoints are removed.
--verify-only performs every check while retaining those payloads. This step
keeps the quoted retained-storage budget from accumulating a second raw copy.
"""
import argparse
import json
from pathlib import Path
import re
import time
import h5py
import numpy as np
import pipeline as S


def totals(dataset):
    """Stream bounded blocks; integers stay exact in the global histogram sum."""
    dtype = np.uint64 if dataset.dtype.kind in 'ui' else np.float64
    result = np.zeros(dataset.shape[1:], dtype=dtype)
    for start in range(0, len(dataset), 32):
        S.guard()
        result += np.sum(dataset[start:start+32], axis=0, dtype=dtype)
    return result


def clean(cfg, snap, verify_only=False):
    started_cpu, started_wall = time.process_time(), time.time()
    S.guard()
    root = S.output(cfg, snap).resolve()
    meta = json.loads((root/'catalogue.json').read_text())
    qa = json.loads((root/'extraction_verification.json').read_text())
    prepared = json.loads((root/'radius_comparison.json').read_text())
    if not qa['passed'] or meta['identity'] != S.identity(cfg, snap)[0]:
        raise ValueError('A successful current extraction is required before cleanup')
    if (qa['merged_sha256'] != S.sha(root/'shell_sums.hdf5') or
        prepared['fitting_inputs_sha256'] != S.sha(root/'fitting_inputs.hdf5') or
        prepared['catalogue_sha256'] != S.sha(root/'catalogue.npz')):
        raise ValueError('Raw/prepared/catalogue hash changed; no checkpoints removed')
    previous = root/'checkpoint_cleanup.json'
    files = [root/'files'/name for name in qa['sources']]
    for path in files:
        if not path.resolve().is_relative_to(root/'files') or not re.fullmatch(r'file_\d{3}\.hdf5', path.name):
            raise ValueError('Checkpoint path is outside the intended output')
    if previous.exists() and all(not p.exists() for p in files):
        record = json.loads(previous.read_text())
        if record['passed'] and record['raw_sha256'] == qa['merged_sha256']:
            return record
    # A guard interruption can occur between individual unlinks. Resume only
    # from the previously saved, complete conservation proof and unchanged raw
    # product; recheck every remaining payload before removing any of them.
    proof = root/'checkpoint_conservation.json'
    if any(not p.exists() for p in files):
        record = json.loads(proof.read_text()) if proof.exists() else {}
        if (not record.get('passed') or record.get('raw_sha256') != qa['merged_sha256']
            or record.get('source_sha256') != qa['sources']):
            raise ValueError('Missing checkpoint without a valid saved conservation proof')
        remaining = [p for p in files if p.exists()]
        if any(S.sha(p) != qa['sources'][p.name] for p in remaining):
            raise ValueError('A remaining checkpoint changed after verification')
        record['resumed_from_saved_conservation'] = True
        if not verify_only:
            for path in remaining:
                path.unlink()
            record['payloads_removed'] = True
            S.write_json(previous, record)
        return record
    source_sums, source_hist, source_xray, source_noise = None, None, None, None
    n = meta['n_haloes']
    cpu, writing = np.zeros(n), np.zeros(n)
    sizes = {}
    # Verify ALL files before deleting ANY of them. Each source identity/hash
    # is also checked independently of the aggregate conservation check.
    for path in files:
        receipt = json.loads(path.with_suffix('.json').read_text())
        if (receipt['identity'] != meta['identity'] or receipt['sha256'] != qa['sources'][path.name]
            or S.sha(path) != qa['sources'][path.name]):
            raise ValueError('Checkpoint changed; no cleanup allowed')
        with h5py.File(path) as part:
            a, h, xr = totals(part['sums']), totals(part['hsml_hist']), totals(part['xray_sums'])
            ns = totals(part['noise_sums'])          # schema 5: per-shell S2 of y and N_e
            source_sums = a if source_sums is None else source_sums+a
            source_hist = h if source_hist is None else source_hist+h
            source_xray = xr if source_xray is None else source_xray+xr
            source_noise = ns if source_noise is None else source_noise+ns
            if 'halo_cpu_seconds' in part:
                np.add.at(cpu, part['rows'][:], part['halo_cpu_seconds'][:])
                np.add.at(writing, part['rows'][:], part['write_cpu_seconds'][:])
        sizes[path.name] = path.stat().st_size
    with h5py.File(root/'shell_sums.hdf5') as merged:
        sums, hist, xsums = totals(merged['sums']), totals(merged['hsml_hist']), totals(merged['xray_sums'])
        nsums = totals(merged['noise_sums'])
    if source_sums is None:
        raise ValueError('No checkpoint sources recorded')
    relative = np.abs(source_sums-sums)/np.maximum(np.abs(source_sums), 1e-100)
    xrelative = np.abs(source_xray-xsums)/np.maximum(np.abs(source_xray), 1e-300)
    nrelative = np.abs(source_noise-nsums)/np.maximum(np.abs(source_noise), 1e-300)
    relative = np.r_[relative.ravel(), xrelative.ravel(), nrelative.ravel()]
    passed = bool(np.max(relative) < 5e-11 and np.array_equal(source_hist, hist))
    if not passed:
        raise ValueError('Independent global sum/histogram conservation failed; every checkpoint retained')
    np.savez_compressed(root/'performance_totals.npz', halo_CPU_seconds=cpu, writing_CPU_seconds=writing)
    record = dict(passed=True, max_relative_sum_difference=float(relative.max()), histogram_counts_exact=True,
        max_relative_noise_sum_difference=float(nrelative.max()),
        verification_CPU_seconds=time.process_time()-started_cpu, verification_wall_seconds=time.time()-started_wall,
        source_sha256=qa['sources'], raw_sha256=qa['merged_sha256'], prepared_sha256=prepared['fitting_inputs_sha256'],
        checkpoint_bytes=sum(sizes.values()), payloads_removed=not verify_only,
        retained='Raw merged sums, fitting basis, JSON receipts and performance totals',
        scope='Independent aggregate conservation and checksums; fit accuracy is a separate gate')
    S.write_json(root/'checkpoint_conservation.json', record)
    if not verify_only:
        for path in files:
            path.unlink()
        S.write_json(previous, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    parser.add_argument('--snap', type=int, required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    result = clean(S.load_config(args.config), args.snap, args.verify_only)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
