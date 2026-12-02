"""Bit-identity tests of stackstats_fast_v2 against the runner functions it reproduces (BB SP_stackstats_speedup).

    SP_RUNNER=<runner dir> python -B test_stackstats_fast.py        (default runner: ../runner_c1/fullsnap_production_v2)

Every comparison is on the uint64 bit patterns (NaN included).
"""
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = Path(os.environ.get('SP_RUNNER', HERE.parent/'runner_c1'/'fullsnap_production_v2')).resolve()
sys.path[0:0] = [str(HERE), str(RUNNER)]
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import postrules as R  # noqa: E402
import prepare_inputs as I  # noqa: E402
import stackstats_fast_v2 as SF  # noqa: E402


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind == 'f':
        return np.array_equal(a.view(np.uint64 if a.dtype.itemsize == 8 else np.uint32),
                              b.view(np.uint64 if b.dtype.itemsize == 8 else np.uint32))
    return np.array_equal(a, b)


def same_tree(x, y, path=''):
    if isinstance(x, dict):
        assert isinstance(y, dict) and set(x) == set(y), f'{path}: keys {sorted(x)} vs {sorted(y)}'
        for k in x:
            same_tree(x[k], y[k], f'{path}/{k}')
        return
    if isinstance(x, (np.ndarray, np.floating)) or isinstance(y, (np.ndarray, np.floating)):
        assert same(x, y), f'{path}: arrays differ'
        return
    if isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y):
        return
    assert x == y and type(x) is type(y), f'{path}: {x!r} vs {y!r}'


def values(rng, n, m, zero=0.3, ties=True):
    v = rng.lognormal(0, 1.5, (n, m))
    v[rng.random((n, m)) < zero] = 0.0
    if ties:
        v[rng.random((n, m)) < 0.1] = 1.0                      # exact ties
        v[:, 0] = 2.5                                          # one constant column
    if m > 2:
        v[:, 1] = 0.0                                          # no positive value: median_nonzero NaN
        v[rng.random(n) < 0.2, 2] = -1e-3                      # negative values
    return v


def weight_sets(rng, n, logm, lo, hi, st):
    out = dict(unit=np.ones(n), jk=(rng.integers(0, 5, n) != 0).astype(float),
               boot=np.bincount(rng.integers(0, n, n), minlength=n).astype(float))
    o = dict(st, weights='mass_flat_hist')
    w0 = R.bin_weights(o, logm, lo, hi, mult=np.ones(n))
    out['flat'] = w0
    out['flat_jk'] = R.bin_weights(o, logm, lo, hi, mult=out['jk'], parent=w0)*out['jk']
    out['flat_boot'] = R.bin_weights(o, logm, lo, hi, mult=out['boot'], parent=w0)*out['boot']
    out['zeros'] = np.zeros(n)
    out['random'] = rng.random(n)*(rng.random(n) < 0.7)
    return out


class Medians(unittest.TestCase):
    def test_column_medians_equal_weighted_quantiles(self):
        rng = np.random.default_rng(1)
        st = R.stacking_options({})
        for n, m in [(1, 3), (2, 5), (3, 9), (57, 17), (600, 33), (2001, 8)]:
            v = values(rng, n, m)
            logm = np.sort(rng.uniform(12.7, 12.9, n))
            pre = R.sort_columns(v)
            pre_t = SF.presort_transposed(pre)
            for name, u in weight_sets(rng, n, logm, 12.7, 12.9, st).items():
                for nonzero in (False, True):
                    ref = R.weighted_quantiles(pre[1], pre[0], u, quantiles=(), nonzero=nonzero)[0]
                    for chunk in (1, 3, 8, 64):
                        got = SF.column_medians(pre_t[1], pre_t[0], u, nonzero, chunk)
                        self.assertTrue(same(ref, got), f'n={n} m={m} {name} nonzero={nonzero} chunk={chunk}')

    def test_replicate_estimates_equal_stack_estimates(self):
        rng = np.random.default_rng(2)
        st = R.stacking_options({})
        for n, m in [(2, 4), (300, 21), (1500, 40)]:
            v = values(rng, n, m)
            logm = np.sort(rng.uniform(13.1, 13.3, n))
            pre = R.sort_columns(v)
            pre_t = SF.presort_transposed(pre)
            for name, u in weight_sets(rng, n, logm, 13.1, 13.3, st).items():
                if not u.sum() > 0:
                    continue
                ref = R.stack_estimates(v, u, pre)
                got = SF.replicate_estimates(v, u, pre_t)
                for key in R.ERROR_KEYS:
                    self.assertTrue(same(ref[key], got[key]), f'n={n} {name} {key}')


class StackWithErrors(unittest.TestCase):
    def run_case(self, n, m, nblocks, n_boot, seed, lo=13.5, hi=13.7, logm_span=None):
        rng = np.random.default_rng(seed)
        v = values(rng, n, m)
        logm = np.sort(rng.uniform(lo, hi if logm_span is None else lo+logm_span, n))
        block = rng.integers(0, nblocks, n)
        st = R.stacking_options({})
        for kind in R.WEIGHTS:
            r1 = np.random.default_rng(99)
            r2 = np.random.default_rng(99)
            ref = R.stack_with_errors(v, logm, lo, hi, block, st, kind, n_boot, r1)
            got = SF.fast_stack_with_errors(R, v, logm, lo, hi, block, st, kind, n_boot, r2)
            same_tree(ref, got, f'n={n} kind={kind}')
            self.assertEqual(r1.bit_generator.state, r2.bit_generator.state)
            # shared presort, as stack_products_fast uses it
            pre = R.sort_columns(v)
            r3 = np.random.default_rng(99)
            got2 = SF.fast_stack_with_errors(R, v, logm, lo, hi, block, st, kind, n_boot, r3, pre=pre,
                                             pre_t=SF.presort_transposed(pre), chunk=5)
            same_tree(ref, got2, f'n={n} kind={kind} shared presort')

    def test_typical(self):
        self.run_case(700, 30, 64, 12, 3)

    def test_small_bin_below_unit_below(self):
        self.run_case(15, 12, 6, 9, 4)                       # mass_flat keeps unit weights (N < 20)

    def test_jackknife_replicates_below_unit_below(self):
        self.run_case(26, 10, 3, 5, 5)                       # replicates with N_s < 20 take the parent weights

    def test_single_block_and_single_halo(self):
        self.run_case(40, 6, 1, 4, 6)                        # no jackknife (one block)
        self.run_case(1, 6, 1, 4, 7)                         # no bootstrap (n = 1)

    def test_narrow_mass_range(self):
        self.run_case(300, 9, 20, 6, 8, logm_span=0.01)


class Cache(unittest.TestCase):
    def test_row_cache_equals_read_rows(self):
        rng = np.random.default_rng(9)
        n, w = 130_001, 7
        with h5py.File('sp_test_core', 'w', driver='core', backing_store=False) as f:
            ds = I.dataset(f, 'x', (n, w))
            ds[...] = rng.normal(size=(n, w))
            other = I.dataset(f, 'y', (n, 3))
            other[...] = rng.normal(size=(n, 3))
            cached = np.sort(rng.choice(n, 20_000, replace=False))
            cache = SF.RowCache(I.read_rows, cached, cap_bytes=20_000*w*8+10)
            for k in range(6):
                rows = np.sort(rng.choice(cached, 3_000, replace=False)) if k % 2 == 0 else np.sort(rng.choice(n, 500, replace=False))
                for d in (ds, other, ds):
                    self.assertTrue(same(I.read_rows(d, rows), cache.read_rows(d, rows)))
            self.assertTrue(same(I.read_rows(ds, np.array([], int)), cache.read_rows(ds, np.array([], int))))
            self.assertGreater(cache.stats['hits'], 0)
            self.assertGreater(cache.stats['evictions'], 0)        # the cap holds one (n_cached x 7) dataset at a time
            self.assertGreater(cache.stats['misses_outside'], 0)


class Sources(unittest.TestCase):
    def test_runner_functions_are_the_validated_texts(self):
        SF.check_runner_sp(RUNNER, R)


if __name__ == '__main__':
    unittest.main(verbosity=2)
