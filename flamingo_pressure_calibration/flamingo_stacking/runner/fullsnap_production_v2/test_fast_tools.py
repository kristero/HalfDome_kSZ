"""Synthetic bit-identity tests of the fast serial-stage tools against the runner's own functions (BB F1, 2026-11-26).

    fastmerge_v2.fast_merge           vs pipeline.merge
    prepare_parallel_v2.parallel_basis vs prepare_inputs.make_basis
    prepare_parallel_v2.prepare_parallel vs prepare_inputs.prepare (whole product: basis, weights, views, stack statistics)
    conservation_fast_v2.fast_conservation vs cleanup_checkpoints.clean(verify_only=True)
    fast_common_v2.check_runner refuses a runner whose reproduced function text changed

Every float dataset is compared as a uint64 bit pattern (signed zeros, NaN payloads), integers exactly, plus dataset
creation properties, attributes of every object and (shell_sums) the allocated chunk set and the raw stored chunk bytes.
No simulation data; worker processes are spawned (2), pipeline.guard is disabled in them by the Python-level test hook.
Run locally with 2 threads: python -B test_fast_tools.py
"""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

import cleanup_checkpoints as CL
import conservation_fast_v2 as CF
import fast_common_v2 as FC
import fastmerge_v2 as FM
import pipeline
import prepare_inputs as I
import prepare_parallel_v2 as PP

HERE = Path(__file__).resolve().parent
_REAL_PROVENANCE = pipeline.provenance


def setUpModule():
    pipeline.provenance = lambda cfg, snap: dict(synthetic=True, snapshot=snap)
    pipeline._IDENTITY_CACHE.clear()


def tearDownModule():
    pipeline.provenance = _REAL_PROVENANCE


# ----------------------------------------------------------------------------------------------- comparison helpers
def walk(f):
    out = {}
    f.visititems(lambda name, obj: out.__setitem__(name, obj))
    return out


def bits(a):
    a = np.asarray(a)
    return a.view(np.uint64) if a.dtype == np.float64 else a


def props(d):
    return (d.shape, d.dtype.str, d.chunks, d.compression, d.compression_opts, d.shuffle, d.fletcher32, d.scaleoffset,
            d.maxshape, None if d.fillvalue is None else bits(np.asarray(d.fillvalue)).tolist())


def attrs(obj):
    out = {}
    for k, v in obj.attrs.items():
        v = np.asarray(v)
        out[k] = (v.dtype.str, bits(v).tolist() if v.dtype.kind != 'O' else v.tolist())
    return out


def compare_h5(pa, pb, raw_chunks=False, ignore_root_attrs=()):
    """Every object, dataset property, attribute and value bitwise; optionally allocated chunk sets and stored bytes."""
    diffs = []
    with h5py.File(pa, 'r') as a, h5py.File(pb, 'r') as b:
        oa, ob = walk(a), walk(b)
        if sorted(oa) != sorted(ob):
            diffs.append(('objects', sorted(set(oa) ^ set(ob))))
        ra, rb = attrs(a), attrs(b)
        for k in set(ra) | set(rb):
            if k not in ignore_root_attrs and ra.get(k) != rb.get(k):
                diffs.append(('root_attr', k))
        for name in sorted(set(oa) & set(ob)):
            x, y = oa[name], ob[name]
            if attrs(x) != attrs(y):
                diffs.append(('attrs', name))
            if isinstance(x, h5py.Dataset):
                if props(x) != props(y):
                    diffs.append(('props', name, props(x), props(y)))
                    continue
                if x.shape and x.shape[0] > 0 and x.ndim > 1:
                    for lo in range(0, x.shape[0], 64):
                        if not np.array_equal(bits(x[lo:lo+64]), bits(y[lo:lo+64])):
                            diffs.append(('values', name, lo))
                            break
                elif not np.array_equal(bits(x[()]), bits(y[()])):
                    diffs.append(('values', name))
                if raw_chunks and x.chunks:
                    ca, cb = {}, {}
                    x.id.chunk_iter(lambda c: ca.__setitem__(c.chunk_offset, c.size))
                    y.id.chunk_iter(lambda c: cb.__setitem__(c.chunk_offset, c.size))
                    if sorted(ca) != sorted(cb):
                        diffs.append(('allocated_chunks', name))
                    else:
                        for off in ca:
                            if x.id.read_direct_chunk(off) != y.id.read_direct_chunk(off):
                                diffs.append(('chunk_bytes', name, off))
                                break
    return diffs


def json_diff(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in set(a) | set(b):
            out += json_diff(a.get(k, '<missing>'), b.get(k, '<missing>'), f'{path}/{k}')
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in json_diff(x, y, f'{path}[{i}]')]
    return [] if a == b else [path]


# ----------------------------------------------------------------------------------------------- synthetic merge tree
def write_checkpoint(path, rows, rng, nb, nh, empty=False):
    """A checkpoint written with pipeline.extract_file's create_dataset statements (values with spread exponents)."""
    n = 0 if empty else len(rows)
    shape = (n, 2, 3, 1, 6, nb)
    xshape, nshape, hshape = (n, 2, 3, 1, 3, nb), (n, 2, 3, 1, 2, nb), (n, 2, nb, nh)
    with h5py.File(path, 'w') as out:
        out.attrs['identity'] = 'ID'
        out.attrs['xray_band'] = json.dumps(dict(band=path.name))
        out.attrs['xray_quantities'] = json.dumps(pipeline.XRAY_QUANTITIES)
        out.attrs['noise_quantities'] = json.dumps(pipeline.NOISE_QUANTITIES)
        out.attrs['passes'] = 1
        out.create_dataset('rows', data=np.asarray(rows if n else [], dtype=np.int64))
        for name, s, dt in (('sums', shape, 'float64'), ('hsml_hist', hshape, 'uint32'), ('xray_sums', xshape, 'float64'),
                            ('noise_sums', nshape, 'float64')):
            d = out.create_dataset(name, shape=s, dtype=dt, compression='gzip', shuffle=True,
                                   chunks=(1,)+s[1:] if n else None)
            if n:
                if dt == 'uint32':
                    v = (rng.random(s) < .02)*rng.integers(0, 50, s)
                else:
                    v = rng.random(s)*10**rng.uniform(-8, 8, s)*(rng.random(s) < .7)
                d[...] = v.astype(dt)
        out.create_dataset('halo_cpu_seconds', data=rng.random(n))
        out.create_dataset('write_cpu_seconds', data=rng.random(n)*1e-3)
    pipeline.write_json(path.with_suffix('.json'), dict(identity='ID', sha256=pipeline.sha(path), file=path.name))


def merge_tree(work, name, cfg, seed=4, n=60, gate_ok=True):
    """Tree with 4 checkpoints: overlapping rows (one halo in 3 files), one empty file, untouched rows."""
    rng = np.random.default_rng(seed)
    nb, nh = len(cfg['storage_edges'])-1, len(cfg['hsml_edges'])-1
    root = Path(work)/name/'0001'
    (root/'files').mkdir(parents=True)
    rows = [np.array([0, 2, 3, 7, 11, 12, 20, 33, 40]), np.array([1, 2, 7, 13, 33, 41, 42, 58]), None,
            np.array([2, 5, 33, 44, 45, 59])]
    for i, r in enumerate(rows):
        write_checkpoint(root/'files'/f'file_{i:03d}.hdf5', r if r is not None else [], rng, nb, nh, empty=r is None)
    end = int(np.searchsorted(cfg['storage_edges'], 1.))
    merged = np.zeros((n, 2, 3, 1, 6, nb))
    for i, r in enumerate(rows):
        if r is None:
            continue
        with h5py.File(root/'files'/f'file_{i:03d}.hdf5', 'r') as f:
            for k, h in enumerate(r):
                merged[h] = merged[h]+f['sums'][k]
    y = np.array([merged[h][:, :, 0, 3, :end].sum() for h in range(n)])
    touched = np.isin(np.arange(n), np.concatenate([r for r in rows if r is not None]))
    y200 = np.where(touched, y*(1+(0 if gate_ok else .2)), 0.)
    np.savez(root/'catalogue.npz', Y200_noagn=y200, Ngas200=rng.integers(0, 1000, n))
    pipeline.write_json(root/'catalogue.json', dict(identity='ID', n_haloes=n, n_files=len(rows)))
    return root


class Base(unittest.TestCase):
    def setUp(self):
        self.cfg = pipeline.load_config(HERE/'config.json')
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)
        self.patches = [patch.object(pipeline, 'guard', lambda: None),
                        patch.object(pipeline, 'identity', lambda c, s: ('ID', {}))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def cfg_for(self, name):
        return dict(self.cfg, output_root=str(self.work/name))


class FastMerge(Base):
    def run_both(self, gate_ok=True, block=7):
        for name in ('std', 'fast'):
            merge_tree(self.work, name, self.cfg, gate_ok=gate_ok)
        outcome = {}
        for name, call in (('std', lambda: pipeline.merge(self.cfg_for('std'), 1)),
                           ('fast', lambda: FM.fast_merge(self.cfg_for('fast'), 1, procs=2, block=block, sub=3,
                                                          readback=50, skip_guard=True))):
            try:
                call()
                outcome[name] = 'ok'
            except RuntimeError as exc:
                outcome[name] = str(exc)
        return outcome

    def check_trees(self):
        a, b = self.work/'std'/'0001', self.work/'fast'/'0001'
        self.assertEqual(compare_h5(a/'shell_sums.hdf5', b/'shell_sums.hdf5', raw_chunks=True), [])
        qa, qb = (json.loads((r/'extraction_verification.json').read_text()) for r in (a, b))
        self.assertEqual(json_diff(qa, qb), ['/merged_sha256'])
        self.assertEqual(qa['merged_sha256'], pipeline.sha(a/'shell_sums.hdf5'))
        self.assertEqual(qb['merged_sha256'], pipeline.sha(b/'shell_sums.hdf5'))
        return qa

    def test_fast_merge_is_bitwise_the_production_merge(self):
        for block in (7, 16, 1024):
            with self.subTest(block=block):
                outcome = self.run_both(block=block)
                self.assertEqual(outcome, dict(std='ok', fast='ok'))
                qa = self.check_trees()
                self.assertTrue(qa['passed'])
                shutil.rmtree(self.work/'std')
                shutil.rmtree(self.work/'fast')

    def test_failed_gate_gives_the_same_verification_and_error(self):
        outcome = self.run_both(gate_ok=False)
        self.assertEqual(outcome['std'], outcome['fast'])
        self.assertIn('SOAP aperture gate failed', outcome['fast'])
        self.assertFalse(self.check_trees()['passed'])

    def test_file_order_matters_and_is_kept(self):
        """The test can see a summation-order change: reversed file order changes some merged bits."""
        root = merge_tree(self.work, 'order', self.cfg)
        parts = {}
        for i in (0, 1, 3):
            with h5py.File(root/'files'/f'file_{i:03d}.hdf5', 'r') as f:
                parts[i] = dict(zip(f['rows'][:].tolist(), f['sums'][:]))
        h = 33                                                   # in files 0, 1 and 3
        forward = ((0+parts[0][h])+parts[1][h])+parts[3][h]
        reverse = ((0+parts[3][h])+parts[1][h])+parts[0][h]
        self.assertFalse(np.array_equal(bits(forward), bits(reverse)))
        FM.fast_merge(self.cfg_for('order'), 1, procs=2, block=5, readback=10, skip_guard=True)
        with h5py.File(root/'shell_sums.hdf5', 'r') as f:
            self.assertTrue(np.array_equal(bits(f['sums'][h]), bits(forward)))

    def test_refusals(self):
        root = merge_tree(self.work, 'ref', self.cfg)
        cfg = self.cfg_for('ref')
        rec = json.loads((root/'files'/'file_001.json').read_text())
        pipeline.write_json(root/'files'/'file_001.json', dict(rec, identity='OTHER'))
        with self.assertRaisesRegex(ValueError, 'Incomplete or stale file task 1'):
            FM.fast_merge(cfg, 1, procs=2, skip_guard=True)
        pipeline.write_json(root/'files'/'file_001.json', rec)
        (root/'shell_sums.hdf5').write_bytes(b'x')
        with self.assertRaisesRegex(ValueError, 'Merged product exists'):
            FM.fast_merge(cfg, 1, procs=2, skip_guard=True)
        (root/'shell_sums.hdf5').unlink()
        with h5py.File(root/'files'/'file_000.hdf5', 'r+') as f:      # duplicate row: production would add twice
            f['rows'][1] = 0
        pipeline.write_json(root/'files'/'file_000.json', dict(identity='ID', sha256=pipeline.sha(root/'files'/'file_000.hdf5')))
        with self.assertRaisesRegex(RuntimeError, 'strictly increasing'):
            FM.fast_merge(cfg, 1, procs=2, skip_guard=True)


# ----------------------------------------------------------------------------------------------- basis / prepare
def basis_tree(work, name, cfg, n, seed=9):
    rng = np.random.default_rng(seed)
    nb, nh = len(cfg['storage_edges'])-1, len(cfg['hsml_edges'])-1
    root = Path(work)/name/'0001'
    root.mkdir(parents=True)
    sums = rng.random((n, 2, 3, 1, 6, nb))*10**rng.uniform(-6, 6, (n, 2, 3, 1, 6, nb))*(rng.random((n, 2, 3, 1, 6, nb)) < .8)
    hist = np.zeros((n, 2, nb, nh), np.uint64)
    flat = rng.integers(0, hist.size, hist.size//100)
    hist.reshape(-1)[flat] = rng.integers(1, 9, len(flat)).astype(np.uint64)
    hist[:3] = 0                                                 # empty shells -> NaN medians
    noise = rng.random((n, 2, 3, 1, 2, nb))*1e-3
    cat = dict(halo_index=np.arange(n)*3, m200c=10**rng.uniform(11.7, 15, n), r200c=rng.uniform(.1, 2, n),
               r200m=rng.uniform(.2, 3, n), r500c=rng.uniform(.05, 1, n), p200=rng.uniform(1e-4, 1e-1, n),
               ne_scale=rng.uniform(1, 100, n), weight=np.ones(n), block=rng.integers(0, 64, n), fold=rng.integers(0, 64, n),
               eps_over_r200c=rng.uniform(1e-4, 1e-2, n), Y200_noagn=np.ones(n), Ngas200=np.ones(n))
    np.savez(root/'catalogue.npz', **cat)
    with h5py.File(root/'shell_sums.hdf5', 'w') as f:
        for k, v, c in (('sums', sums, (1, 2, 3, 1, 6, nb)), ('hsml_hist', hist, (1, 2, nb, nh)),
                        ('noise_sums', noise, (1, 2, 3, 1, 2, nb))):
            f.create_dataset(k, data=v, chunks=c, compression='gzip', shuffle=True)
    sha = pipeline.sha(root/'shell_sums.hdf5')
    (root/'catalogue.json').write_text(json.dumps(dict(identity='ID', redshift=0.5, n_haloes=n)))
    (root/'extraction_verification.json').write_text(json.dumps(dict(passed=True, merged_sha256=sha)))
    return root, cat


class ParallelBasis(Base):
    def test_parallel_basis_is_bitwise_make_basis(self):
        for n, part_rows, block in ((300, 128, 50), (100, 128, 33), (384, 256, 256), (129, 128, 7)):
            with self.subTest(n=n, part_rows=part_rows, block=block):
                ra, cat = basis_tree(self.work, f'a{n}', self.cfg, n)
                rb, _ = basis_tree(self.work, f'b{n}', self.cfg, n)
                meta = json.loads((ra/'catalogue.json').read_text())
                I.make_basis(self.cfg, ra, dict(np.load(ra/'catalogue.npz')), meta,
                             json.loads((ra/'extraction_verification.json').read_text()))
                info = PP.parallel_basis(self.cfg_for(f'b{n}'), 1, procs=2, part_rows=part_rows, block=block, skip_guard=True)
                self.assertEqual(info['chunk_rows'], min(128, n))
                self.assertEqual(compare_h5(ra/'fitting_inputs.hdf5', rb/'fitting_inputs.hdf5'), [])
                with h5py.File(rb/'fitting_inputs.hdf5', 'r') as f:
                    self.assertGreater(np.isnan(f['smoothing/selected35'][:3]).sum(), 0)

    def test_prepare_parallel_whole_product_equals_prepare(self):
        from test_contract import r1_synthetic_snapshot
        cfg = dict(self.cfg)
        cfg['stacking'] = dict(products=dict(n_boot=8))
        roots = {}
        for name in ('std', 'par'):
            c = dict(cfg, output_root=str(self.work/name))
            roots[name] = self.work/name/'0001'
            r1_synthetic_snapshot(roots[name], c)
        I.prepare(dict(cfg, output_root=str(self.work/'std')), 1)
        rec = PP.prepare_parallel(dict(cfg, output_root=str(self.work/'par')), 1, procs=2, part_rows=128, block=40,
                                  skip_guard=True)
        self.assertTrue(rec['basis_built'])
        self.assertEqual(rec['basis']['partitions'], 3)              # 420 rows: 128, 128, 164 (tail of 36 joined)
        a, b = roots['std'], roots['par']
        self.assertEqual(compare_h5(a/'fitting_inputs.hdf5', b/'fitting_inputs.hdf5'), [])
        self.assertEqual(compare_h5(a/'stack_statistics.hdf5', b/'stack_statistics.hdf5'), [])
        ja, jb = (json.loads((r/'radius_comparison.json').read_text()) for r in (a, b))
        diff = json_diff(ja, jb)
        self.assertTrue(set(diff) <= {'/fitting_inputs_sha256', '/stacking/stack_statistics/sha256'}, diff)
        self.assertEqual(jb['fitting_inputs_sha256'], pipeline.sha(b/'fitting_inputs.hdf5'))


# ----------------------------------------------------------------------------------------------- conservation
class FastConservation(Base):
    def prepared_tree(self, name):
        root = merge_tree(self.work, name, self.cfg)
        pipeline.merge(self.cfg_for(name), 1)
        (root/'fitting_inputs.hdf5').write_bytes(b'not a real basis; only its hash is checked by cleanup')
        pipeline.write_json(root/'radius_comparison.json', dict(fitting_inputs_sha256=pipeline.sha(root/'fitting_inputs.hdf5'),
                                                                catalogue_sha256=pipeline.sha(root/'catalogue.npz')))
        return root

    def test_fast_conservation_record_equals_clean_verify_only(self):
        a = self.prepared_tree('std')
        b = self.work/'fast'/'0001'
        shutil.copytree(a, b)
        ra = CL.clean(self.cfg_for('std'), 1, verify_only=True)
        rb = CF.fast_conservation(self.cfg_for('fast'), 1, procs=2, range_rows=32, skip_guard=True)
        self.assertEqual(sorted(json_diff(ra, rb)), ['/verification_CPU_seconds', '/verification_wall_seconds'])
        for k in ('halo_CPU_seconds', 'writing_CPU_seconds'):
            self.assertTrue(np.array_equal(bits(np.load(a/'performance_totals.npz')[k]),
                                           bits(np.load(b/'performance_totals.npz')[k])))
        self.assertTrue(all(p.exists() for p in (b/'files').glob('file_*.hdf5')))
        self.assertGreater(ra['max_relative_sum_difference'], 0)     # the float association order is visible

    def test_fast_conservation_refuses_like_clean(self):
        a = self.prepared_tree('std')
        b = self.work/'fast'/'0001'
        shutil.copytree(a, b)
        for root in (a, b):
            with h5py.File(root/'files'/'file_003.hdf5', 'r+') as f:
                f['sums'][0, 0, 0, 0, 3, 5] += 1.
        with self.assertRaisesRegex(ValueError, 'Checkpoint changed'):
            CL.clean(self.cfg_for('std'), 1, verify_only=True)
        with self.assertRaisesRegex(ValueError, 'Checkpoint changed'):
            CF.fast_conservation(self.cfg_for('fast'), 1, procs=2, skip_guard=True)
        with self.assertRaisesRegex(ValueError, 'only verifies'):
            CF.fast_conservation(self.cfg_for('fast'), 1, verify_only=False)


class RunnerCheck(unittest.TestCase):
    def test_validated_runner_passes_and_a_changed_function_is_refused(self):
        self.assertEqual(FC.check_runner(HERE)['function_sha256'], FC.VALIDATED_SOURCES)
        with tempfile.TemporaryDirectory() as work:
            for n in ('pipeline.py', 'prepare_inputs.py', 'cleanup_checkpoints.py'):
                shutil.copy(HERE/n, work)
            text = (Path(work)/'pipeline.py').read_text()
            (Path(work)/'pipeline.py').write_text(text.replace('    """Merge file products', '    # changed\n    """Merge file products', 1))
            with self.assertRaisesRegex(RuntimeError, 'pipeline.py:merge'):
                FC.check_runner(work)


if __name__ == '__main__':
    unittest.main(verbosity=2)
