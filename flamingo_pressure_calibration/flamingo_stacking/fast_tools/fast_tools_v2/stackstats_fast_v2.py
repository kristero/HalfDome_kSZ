"""Exact fast 'rest of prepare' for fullsnap_production_v2 (BB SP_stackstats_speedup, 2026-11-30; NEW file, no runner
module is edited).

Where the serial time goes (SP profile, 0077, out/profile{1,2}_0077.json; model check over the nine stage-0 outputs in
RESULTS.json): prepare_inputs.save_views reads three per-halo columns with h5py point selections
(basis['haloes/p200'][rows], ...) and writes three views with point selections (view[name][rows] = values) for each of
4 schemes x 2 fields x 14 reference bins; an h5py point selection of k scattered rows costs ~k^2 (16,000 rows: 16 s,
32,000 rows: 71 s), so the 97,982-halo bin alone costs hours. Next: every read_rows call decompresses the WHOLE 1.15 GB
dataset (20 s CPU) whatever the bin size (about 290 calls per output), and stack_with_errors recomputes all seven
statistics for each of the 2 x (64 + 100) replicates, with column sorts per weighting and strided axis-0 cumulative sums.

This module reproduces, statement for statement, the runner functions listed in VALIDATED_SOURCES and changes only how
the same numbers are obtained:

1. RowCache.read_rows (for prepare_inputs.read_rows): on the first request for a dataset it calls the ORIGINAL read_rows
   once for the cache rows (every halo with log10 M200c >= the lowest bin edge), then serves any later request whose rows
   are all cached by numpy indexing of that array (identical float64 values: the same stored values, no conversion).
   Requests outside the cache, or beyond the memory cap, go to the original read_rows.
2. save_views_fast (for prepare_inputs.save_views): the same statements, except that haloes/{p200, ne_scale, r200c,
   weight} are read once whole and indexed in memory, and each view column is assembled in memory (NaN, then the bins'
   rows in the same order) and written once with ds[:] = column after the dataset's ds[:] = NaN, instead of one h5py point
   selection per bin. Final dataset values, dataset properties and attributes are the same.
3. stack_products_fast (for prepare_inputs.stack_products): the same statements, except that
   a. sort_columns is computed once per bin and shared by the two weightings (it is deterministic: stable argsort);
   b. fast_stack_with_errors replaces postrules.stack_with_errors: the full-sample estimate is the unchanged
      postrules.stack_estimates; a jackknife or bootstrap replicate only needs mean, median and median_nonzero (the
      ERROR_KEYS; the other statistics of a replicate are discarded by stack_with_errors), computed by
      replicate_estimates with the same floating-point operations:
        mean   = (u @ v)/U, U = u.sum()                                          (same statements, same arrays)
        median: per column j with the presorted values s_(1..n) and weights W_i = u[order_ij] (nonzero: W_i * [s_i > 0]),
                C_i = sequential cumulative sum of W (np.cumsum along the halo axis; the same IEEE additions in the same
                order whether the halo axis is axis 0 or the contiguous axis 1), U_j = C_n,
                a = first i with C_i >= U_j/2 = searchsorted(C, U_j/2, 'left'), b = first i with C_i > U_j/2 =
                searchsorted(C, U_j/2, 'right') (C is non-decreasing because W >= 0, so the first index where the
                comparison holds equals the number of entries where it fails), median = 0.5*(s_a + s_b), NaN if U_j <= 0
                (postrules.weighted_quantiles with quantiles=()); computed on transposed (column-major) copies of the
                presorted arrays in column chunks, so the cumulative sums run over contiguous memory;
      the replicate loop, the bootstrap draws (the same rng, in the same order) and the jackknife/bootstrap aggregation
      statements are those of stack_with_errors.
   lau_covariance (postrules, whichever runner is imported: S5 or C1) is called unchanged with the same arguments.
The output files are written with the same statements in the same order, so every dataset value, property and attribute
is the same as the serial stage writes (checked bitwise: test_stackstats_fast.py and the SP gate on full stage-0 outputs).
"""
import ast
import hashlib
import json
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np

# sha256 of ast.get_source_segment(<file text>, <top-level def>) in the C1 runner (receipt
# runner_c1_laucov_20261126T094139Z.sha256: prepare_inputs.py cca427e3..., postrules.py ca0225b2...); the same texts are in
# the S5 runner (postrules.py c72ca0ad...; only the covariance functions differ, and those are called, not reproduced).
VALIDATED_SOURCES = {
    'prepare_inputs.py:read_rows': None,
    'prepare_inputs.py:save_views': None,
    'prepare_inputs.py:stack_products': None,
    'prepare_inputs.py:prepare': None,
    'postrules.py:stack_with_errors': None,
    'postrules.py:stack_estimates': None,
    'postrules.py:weighted_quantiles': None,
    'postrules.py:sort_columns': None,
}
VALIDATED_SOURCES_FILE = Path(__file__).resolve().parent/'validated_sources_sp.json'
if VALIDATED_SOURCES_FILE.exists():
    VALIDATED_SOURCES.update(json.loads(VALIDATED_SOURCES_FILE.read_text())['function_sha256'])


def function_source(path, name):
    text = Path(path).read_text()
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise KeyError(f'{name} not found in {path}')


def function_hashes(runner):
    out = {}
    for key in VALIDATED_SOURCES:
        fname, func = key.split(':')
        out[key] = hashlib.sha256(function_source(Path(runner)/fname, func).encode()).hexdigest()
    return out


def check_runner_sp(runner, R=None):
    """Refuse a runner whose reproduced functions differ from the validated texts (then re-gate). Returns provenance."""
    got = function_hashes(runner)
    bad = sorted(k for k in VALIDATED_SOURCES if VALIDATED_SOURCES[k] is None or got[k] != VALIDATED_SOURCES[k])
    if bad:
        raise RuntimeError('Runner functions reproduced by stackstats_fast_v2 changed since their validation (BB SP): '
                           + ', '.join(bad) + '; re-run the bitwise gate before using the fast rest of prepare')
    if R is not None and (tuple(R.ERROR_KEYS) != ('mean', 'median', 'median_nonzero')
                          or tuple(R.WEIGHTS) != ('unit', 'mass_flat_hist')):
        raise RuntimeError('postrules ERROR_KEYS/WEIGHTS changed since the SP validation')
    return dict(runner=str(Path(runner).resolve()), function_sha256=got)


# ----------------------------------------------------------------------------------------------- 1. cached row reads
class RowCache:
    """Exact replacement of prepare_inputs.read_rows for one open basis file (see module docstring, item 1).

    orig: the original read_rows; rows_cached: sorted row indices kept in memory; cap_bytes: memory cap of the cache
    (least recently used datasets are dropped first)."""

    def __init__(self, orig, rows_cached, cap_bytes=8*2**30):
        self.orig = orig
        self.rows = np.asarray(rows_cached)
        self.cap = int(cap_bytes)
        self.store = {}
        self.order = []
        self.stats = dict(hits=0, misses_outside=0, fills=0, fill_cpu_s=0.0, fill_wall_s=0.0, evictions=0, bypass_cap=0,
                          peak_bytes=0)

    def _key(self, ds):
        return (ds.file.filename, ds.name, ds.shape, str(ds.dtype))

    def _bytes(self):
        return sum(a.nbytes for a in self.store.values())

    def read_rows(self, ds, rows, block=50_000):
        rows = np.asarray(rows)
        key = self._key(ds)
        if block != 50_000 or not len(rows) or len(self.rows) == 0:
            self.stats['misses_outside'] += 1
            return self.orig(ds, rows, block) if block != 50_000 else self.orig(ds, rows)
        idx = np.searchsorted(self.rows, rows)
        inside = bool(np.all(idx < len(self.rows)) and np.array_equal(self.rows[np.minimum(idx, len(self.rows)-1)], rows))
        if not inside:
            self.stats['misses_outside'] += 1
            return self.orig(ds, rows)
        if key not in self.store:
            need = len(self.rows)*int(np.prod(ds.shape[1:], dtype=np.int64))*ds.dtype.itemsize
            while self.order and self._bytes()+need > self.cap:
                del self.store[self.order.pop(0)]
                self.stats['evictions'] += 1
            if need > self.cap:
                self.stats['bypass_cap'] += 1
                return self.orig(ds, rows)
            c, w = time.process_time(), time.time()
            self.store[key] = self.orig(ds, self.rows)
            self.stats['fill_cpu_s'] += time.process_time()-c
            self.stats['fill_wall_s'] += time.time()-w
            self.stats['fills'] += 1
            self.stats['peak_bytes'] = max(self.stats['peak_bytes'], self._bytes())
        else:
            self.order.remove(key)
        self.order.append(key)
        self.stats['hits'] += 1
        return self.store[key][idx]


def cache_rows_for(logm, ref, extra_lows=(12.7,)):
    """Rows held by the cache: every halo with log10 M200c >= the lowest reference-bin (or extra) lower edge, with the
    production membership tolerance (lo - 1e-10). Any bin of the reference or adaptive binning lies inside."""
    lo = min([b['log_mass_low'] for b in ref['per_mass_bin']]+list(extra_lows))
    return np.flatnonzero(np.asarray(logm) >= lo-1e-10)


# ----------------------------------------------------------------------------------------------- 3b. replicate statistics
def presort_transposed(pre):
    """Column-major copies of postrules.sort_columns output: order_t (m, n) int32 (int64 if n >= 2^31), vs_t (m, n)."""
    order, vs = pre
    it = np.int32 if order.shape[0] < 2**31-1 else np.int64
    return np.ascontiguousarray(order.T, dtype=it), np.ascontiguousarray(vs.T)


def column_medians(vs_t, order_t, u, nonzero=False, chunk=8):
    """postrules.weighted_quantiles(vs, order, u, quantiles=(), nonzero)[0], exactly (module docstring, item 3b)."""
    u = np.asarray(u, float)
    m, n = vs_t.shape
    med = np.empty(m)
    Uall = np.empty(m)
    for j0 in range(0, m, chunk):
        j1 = min(m, j0+chunk)
        W = np.take(u, order_t[j0:j1])
        if nonzero:
            W = W*(vs_t[j0:j1] > 0)
        np.cumsum(W, axis=1, out=W)
        for r in range(j1-j0):
            C = W[r]
            U = C[-1]
            t = U/2
            a = int(np.searchsorted(C, t, 'left'))
            b = int(np.searchsorted(C, t, 'right'))
            s = vs_t[j0+r]
            med[j0+r] = 0.5*(s[min(a, n-1)]+s[min(b, n-1)])
            Uall[j0+r] = U
    med[~(Uall > 0)] = np.nan
    return med


def replicate_estimates(v, u, pre_t, chunk=8):
    """mean, median, median_nonzero of postrules.stack_estimates(v, u, pre) (the ERROR_KEYS), exactly."""
    v = np.asarray(v, float)
    u = np.asarray(u, float)
    order_t, vs_t = pre_t
    U = u.sum()
    mean = (u @ v)/U
    return dict(mean=mean, median=column_medians(vs_t, order_t, u, False, chunk),
                median_nonzero=column_medians(vs_t, order_t, u, True, chunk))


def fast_stack_with_errors(R, values, logm, lo, hi, block, opts, kind, n_boot=0, rng=None, pre=None, pre_t=None, chunk=8):
    """postrules.stack_with_errors (R = the runner's postrules module), exactly; pre = R.sort_columns(values) may be
    given (shared between weightings), pre_t = presort_transposed(pre)."""
    v = np.asarray(values, float)
    x = np.asarray(logm, float)
    n = len(x)
    o = dict(opts, weights=kind)
    pre = R.sort_columns(v) if pre is None else pre
    pre_t = presort_transposed(pre) if pre_t is None else pre_t

    ones = np.ones(n)
    w0 = R.bin_weights(o, x, lo, hi, mult=ones)

    def weights(mult):
        # a replicate below unit_below haloes keeps the full bin's weights (small_subset 'parent'; bootstrap draws keep N)
        return R.bin_weights(o, x, lo, hi, mult=mult, parent=w0)*mult

    u0 = weights(ones)
    full = R.stack_estimates(v, u0, pre)
    out = dict(full=full, n=n, n_eff=R.neff(u0), node=float(u0 @ x/u0.sum()), jk_se={}, boot_se={}, boot_q16={},
               boot_q84={}, n_blocks=0, n_boot=0)
    blocks = np.asarray(block)
    present = np.unique(blocks)
    reps = []
    if len(present) >= 2:
        for g in present:
            mult = (blocks != g).astype(float)
            reps.append(replicate_estimates(v, weights(mult), pre_t, chunk))
    out['n_blocks'] = len(reps)
    for key in R.ERROR_KEYS:
        if reps:
            th = np.array([r[key] for r in reps])
            G = len(reps)
            with np.errstate(invalid='ignore'):
                out['jk_se'][key] = np.sqrt((G - 1)/G*np.sum((th - th.mean(0))**2, axis=0))
        else:
            out['jk_se'][key] = np.full(v.shape[1], np.nan)
    if n_boot and n >= 2:
        rng = np.random.default_rng(0) if rng is None else rng
        draws = {key: np.empty((n_boot, v.shape[1])) for key in R.ERROR_KEYS}
        for b in range(n_boot):
            mult = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            est = replicate_estimates(v, weights(mult), pre_t, chunk)
            for key in R.ERROR_KEYS:
                draws[key][b] = est[key]
        for key in R.ERROR_KEYS:
            with np.errstate(invalid='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)        # all-NaN columns (no positive value) stay NaN
                out['boot_se'][key] = np.nanstd(draws[key], axis=0, ddof=1)
                q = np.nanpercentile(draws[key], [16, 84], axis=0)
            out['boot_q16'][key], out['boot_q84'][key] = q[0], q[1]
        out['n_boot'] = n_boot
    return out


# ----------------------------------------------------------------------------------------------- 3. stack products
def make_stack_products_fast(I, R, P, timings=None, chunk=8):
    """Return stack_products_fast(cfg, basis, bins, cuts, target) for the runner modules I (prepare_inputs), R
    (postrules), P (physics): the statements of prepare_inputs.stack_products with items 3a/3b of the module docstring.
    read_rows is looked up on I at call time (the RowCache when installed)."""
    import h5py
    _finite, _range = I._finite, I._range

    def stack_products_fast(cfg, basis, bins, cuts, target):
        from pipeline import guard, sha
        t_start, c_start = time.time(), time.process_time()
        st, co = R.stacking_options(cfg), R.covariance_options(cfg)
        fine, coarse = basis['edges'][:], basis['fit_edges'][:]
        logm = np.log10(basis['haloes/m200c'][:])
        block = basis['haloes/block'][:]
        if not np.all(basis['haloes/weight'][:] == 1):
            raise ValueError('Stack products are defined on unit catalogue weights')
        ie = {**dict(max_empty_fraction=0.16, empty_below_particles=0.5, kmin=1),
              **{k: v for k, v in cfg['inner_edge_rule'].items() if k != 'rule'}}
        n_boot = int(st['products']['n_boot'])
        rng = np.random.default_rng(st['products']['seed'])
        grids = list(st['products']['grids'])
        temporary = target.with_suffix('.tmp')
        summary = []
        per_bin = []
        with h5py.File(temporary, 'w') as out:
            out['storage_edges'], out['fit_edges'] = fine, coarse
            out.attrs['stacking_options'] = json.dumps(st)
            out.attrs['covariance_options'] = json.dumps(co)
            out.attrs['code_sha256_postrules'] = sha(Path(R.__file__))
            for lab, lo, hi in bins:
                guard()
                tb, cb = time.time(), time.process_time()
                rows = np.flatnonzero((logm >= lo-1e-10) & (logm < hi-1e-10))
                g = out.create_group(f'bins/{lab}')
                g.attrs['log_mass_low'], g.attrs['log_mass_high'], g.attrs['n_haloes'] = lo, hi, len(rows)
                rec = dict(label=lab, log_mass_low=lo, log_mass_high=hi, n_haloes=int(len(rows)))
                summary.append(rec)
                if not len(rows):
                    continue
                g['halo_index'] = basis['haloes/halo_index'][:][rows]
                prof = {f: I.read_rows(basis[f'{f}/a2ii'], rows) for f in ('P', 'E')}
                blocks, columns = [], []
                for f in ('P', 'E'):
                    for grid in grids:
                        v = prof[f] if grid == 'storage' else P.rebin_density(prof[f], fine, coarse)
                        blocks.append((grid, f, sum(c.shape[1] for c in columns), v.shape[1]))
                        columns.append(v)
                values = np.hstack(columns)
                pre = R.sort_columns(values)                                       # 3a: once per bin
                pre_t = presort_transposed(pre)
                t_stack = time.process_time()
                for kind in R.WEIGHTS:
                    r = fast_stack_with_errors(R, values, logm[rows], lo, hi, block[rows], st, kind, n_boot, rng,
                                               pre=pre, pre_t=pre_t, chunk=chunk)
                    rec[kind] = dict(n_eff=r['n_eff'], node=r['node'], n_blocks=r['n_blocks'], n_boot=r['n_boot'])
                    for grid, f, a, k in blocks:
                        h = g.create_group(f'{grid}/{f}/{kind}')
                        h.attrs.update(n_eff=r['n_eff'], node_log10_M200c=r['node'], n_blocks=r['n_blocks'], n_boot=r['n_boot'])
                        for key, arr in r['full'].items():
                            h[key] = arr[a:a+k]
                        for key in R.ERROR_KEYS:
                            h[f'{key}_jk_se'] = r['jk_se'][key][a:a+k]
                            if r['n_boot']:
                                h[f'{key}_boot_se'] = r['boot_se'][key][a:a+k]
                                h[f'{key}_boot_q16'] = r['boot_q16'][key][a:a+k]
                                h[f'{key}_boot_q84'] = r['boot_q84'][key][a:a+k]
                        if grid == 'fit':
                            with np.errstate(divide='ignore', invalid='ignore'):
                                ratio = r['full']['median'][a:a+k]/r['full']['mean'][a:a+k]
                            rec[kind][f'{f}_median_over_mean_fit_range'] = _range(ratio)
                del pre, pre_t
                t_cov = time.process_time()
                if co['enabled']:
                    counts = I.read_rows(basis['counts/a2ii'], rows)
                    c35 = P.rebin_density(counts/P.volume(fine), fine, coarse)*P.volume(coarse)
                    S, sinfo = R.covariance_shells(co, counts, fine, coarse, cuts, ie)
                    w = np.ones(len(rows)) if co['weights'] == 'unit' else R.bin_weights(st, logm[rows], lo, hi)
                    prof35 = {f: P.rebin_density(prof[f], fine, coarse) for f in co['fields']}
                    # BB S5_schema5: per-halo particle-noise variance of f on the fit shells (exact V^2 rebinning of S2)
                    nv35 = ({f: R.rebin_noise_var(I.read_rows(basis[f'noise_var/{f}/a2ii'], rows), fine, coarse) for f in co['fields']}
                            if 'noise_var' in basis else None)
                    cov = R.lau_covariance(logm[rows], prof35, c35, block[rows], S, co, w, noise_var=nv35)
                    h = g.create_group('covariance')
                    h.attrs['shell_rule'] = json.dumps(sinfo)
                    h.attrs['fields'] = json.dumps(cov['fields'])
                    h.attrs['status'] = cov['status']
                    h.attrs['noise_correction'] = cov['noise_correction']
                    h['shells'] = np.asarray(cov['shells'], int)
                    h['shell_edges'] = coarse[np.r_[cov['shells'], cov['shells'][-1]+1]] if cov['shells'] else np.zeros(0)
                    crec = dict(status=cov['status'], shell_rule=sinfo, n_used=cov.get('n_used'),
                                n_excluded_nonpositive=cov.get('n_excluded_nonpositive'),
                                excluded_fraction=_finite(cov['excluded_fraction']) if 'excluded_fraction' in cov else None,
                                shells_R200c=[float(coarse[cov['shells'][0]]), float(coarse[cov['shells'][-1]+1])] if cov['shells'] else None)
                    for key in ('n_all', 'n_used', 'n_excluded_nonpositive', 'n_eff', 'node_log10_M200c', 'excluded_fraction'):
                        if key in cov:
                            h.attrs[key] = cov[key]
                    for key in ('zero_fraction',):
                        for f, arr in cov.get(key, {}).items():
                            h[f'{key}_{f}'] = np.asarray(arr)
                    for key in ('poisson_var_equal_weight', 'count_median', 'noise_rel_var_mean', 'noise_effective_particles_median'):
                        if key in cov:
                            h[key] = np.asarray(cov[key])
                    crec['noise_correction'] = cov['noise_correction']
                    if cov['status'] == 'ok':
                        ns = len(cov['shells'])
                        for mode in co['mass_trend']:
                            item = cov[mode]
                            hm = h.create_group(mode)
                            hm.attrs['n_blocks'] = item['n_blocks']
                            for key, arr in item.items():
                                if key != 'n_blocks':
                                    hm[key] = np.asarray(arr)
                            sig = np.asarray(item['sigma'])
                            corr = np.asarray(item['corr'])
                            crec[mode] = {f'sigma_ln{f}': _range(sig[i*ns:(i+1)*ns]) for i, f in enumerate(cov['fields'])}
                            if len(cov['fields']) == 2:
                                crec[mode]['corr_same_shell_PE'] = _range([corr[i, ns+i] for i in range(ns)])
                            if 'C_intrinsic' in item:
                                si, sh = np.asarray(item['sigma_intrinsic']), np.asarray(item['noise_share'])
                                crec[mode].update({f'sigma_intrinsic_ln{f}': _range(si[i*ns:(i+1)*ns]) for i, f in enumerate(cov['fields'])})
                                crec[mode].update({f'noise_share_ln{f}': _range(sh[i*ns:(i+1)*ns]) for i, f in enumerate(cov['fields'])})
                                crec[mode]['n_negative_intrinsic_variance'] = item['n_negative_intrinsic_variance']
                        # equal-weight particle shot noise <1/c> over the measured variance of the first field
                        # (first mass_trend mode); a lower bound of the noise share for pressure
                        first = cov[co['mass_trend'][0]]['sigma'][:ns]
                        crec['shot_noise_share_first_field_max'] = _finite(np.max(np.asarray(cov['poisson_var_equal_weight'])
                                                                                  / np.asarray(first)**2))
                    rec['covariance'] = crec
                per_bin.append(dict(label=lab, n=int(len(rows)), wall_s=time.time()-tb, cpu_s=time.process_time()-cb,
                                    stack_cpu_s=t_cov-t_stack, covariance_cpu_s=time.process_time()-t_cov))
        temporary.replace(target)
        if timings is not None:
            timings['stack_products'] = dict(wall_s=time.time()-t_start, cpu_s=time.process_time()-c_start, bins=per_bin)
        return summary

    return stack_products_fast


# ----------------------------------------------------------------------------------------------- 2. views
def make_save_views_fast(I, R, P, T):
    """Return save_views_fast(cfg, basis, ref, measured): the statements of prepare_inputs.save_views with item 2 of the
    module docstring (whole-column reads of haloes/*, one whole-column write per view dataset)."""
    dataset = I.dataset

    def save_views_fast(cfg, basis, ref, measured):
        """Per-halo cut/budget arrays plus small per-bin curves for later comparison (prepare_inputs.save_views)."""
        logm = np.log10(basis['haloes/m200c'][:])
        fine, volume = basis['edges'][:], P.volume(basis['edges'][:])
        n = len(logm)
        schemes = list(T.FIXED)+(list(T.RECOMPUTED) if cfg.get('recompute_radii_for_pilot') else [])
        st = R.stacking_options(cfg)
        if 'views' in basis:
            del basis['views']
        curves = []
        from pipeline import guard
        whole = {}

        def col(name):                      # basis['haloes/<name>'][rows] == col(name)[rows] (same stored values)
            if name not in whole:
                whole[name] = basis[f'haloes/{name}'][:]
            return whole[name]
        for scheme in schemes:
            for field in ('P', 'E'):
                view = basis.require_group(f'views/{scheme}/{field}')
                view.attrs['fixed_across_snapshots'] = scheme in T.FIXED
                view.attrs['partial_shell_rule'] = 'uniform shell density; fixed cuts lie on exact particle-pass edges'
                memory = {}
                for name in ('cut_R200c', 'integral_dimensionless', 'integral_physical'):
                    ds = dataset(view, name, (n,))
                    ds[:] = np.nan  # below-reference mass range remains explicitly unavailable
                    memory[name] = np.full(n, np.nan)
                view.attrs['physical_unit'] = 'Mpc^2 (spherical integrated Compton-y)' if field == 'P' else 'electron count'
                for b in ref['per_mass_bin']:
                    guard()
                    rows = np.flatnonzero((logm >= b['log_mass_low']-1e-10) & (logm < b['log_mass_high']-1e-10))
                    cut = T.radius_for_bin(ref, measured, scheme, b['label'], field)
                    if not len(rows) or cut is None:
                        continue
                    fraction = T.shell_fraction(fine, cut)
                    profiles = I.read_rows(basis[f'{field}/a2ii'], rows)
                    integral = profiles @ (volume*fraction)
                    norm = (col('p200')[rows]/P.PE_PER_Y_VOLUME if field == 'P'
                            else col('ne_scale')[rows])
                    physical = integral*norm*col('r200c')[rows]**3
                    for name, values in [('cut_R200c', cut), ('integral_dimensionless', integral), ('integral_physical', physical)]:
                        memory[name][rows] = values
                    w = R.bin_weights(st, logm[rows], b['log_mass_low'], b['log_mass_high'], col('weight')[rows])
                    mean = np.average(profiles, weights=w, axis=0)
                    # A common impact grid including both cut locations, so edge
                    # losses are visible instead of hidden by redefining x/cut.
                    impact = np.unique(np.r_[np.geomspace(.04, 4., 90), cut, b[field]['raw']])
                    cols = P.column(fine, mean, impact, cut)
                    reference = P.column(fine, mean, impact, b[field]['raw'])
                    curves.append(dict(scheme=scheme, field=field, label=b['label'], n_haloes=len(rows), cut=cut,
                        fixed_cut=b[field]['raw'], exact_stored_edge=bool(np.any(fine == cut)),
                        mean_profile=mean.tolist(), shell_volume_fraction=fraction.tolist(), impact=impact.tolist(),
                        column=cols.tolist(), reference_column=reference.tolist(),
                        mean_dimensionless_integral=float(np.average(integral, weights=w)),
                        total_physical_signal=float(physical.sum()),
                        integral_change_percent=float(100*(P.integral(fine, mean, cut)/P.integral(fine, mean, b[field]['raw'])-1))))
                for name in ('cut_R200c', 'integral_dimensionless', 'integral_physical'):
                    view[name][:] = memory[name]
        return curves

    return save_views_fast


# ----------------------------------------------------------------------------------------------- installation
@contextmanager
def fast_rest_of_prepare(I, R, P, T, cfg, cache_gib=8.0, chunk=8, timings=None):
    """Within the block, prepare_inputs.{read_rows, save_views, stack_products} are the exact fast versions, and
    weight_columns/measurements/rule_products are wrapped by timers (they only measure). Everything is restored
    afterwards. Yields a state dict: timings, and after the block cache_stats."""
    timings = {} if timings is None else timings
    state = dict(timings=timings)
    names = ('read_rows', 'save_views', 'stack_products', 'weight_columns', 'measurements', 'rule_products')
    saved = {k: getattr(I, k) for k in names}
    orig_read_rows = saved['read_rows']
    ref = T.references(cfg)
    holder = dict(cache=None, file=None)

    def read_rows(ds, rows, block=50_000):
        if holder['cache'] is None:
            holder['file'] = ds.file.filename
            logm = np.log10(ds.file['haloes/m200c'][:])
            holder['cache'] = RowCache(orig_read_rows, cache_rows_for(logm, ref), cap_bytes=int(cache_gib*2**30))
        if ds.file.filename != holder['file']:
            return orig_read_rows(ds, rows, block)
        return holder['cache'].read_rows(ds, rows, block)

    def timed(name, fn):
        def wrapper(*a, **k):
            c, w = time.process_time(), time.time()
            try:
                return fn(*a, **k)
            finally:
                rec = timings.setdefault(name, dict(calls=0, cpu_s=0.0, wall_s=0.0))
                rec['calls'] += 1
                rec['cpu_s'] += time.process_time()-c
                rec['wall_s'] += time.time()-w
        return wrapper
    I.read_rows = read_rows
    I.save_views = timed('save_views', make_save_views_fast(I, R, P, T))
    I.stack_products = make_stack_products_fast(I, R, P, timings=timings, chunk=chunk)
    I.weight_columns = timed('weight_columns', saved['weight_columns'])
    I.measurements = timed('measurements', saved['measurements'])
    I.rule_products = timed('rule_products', saved['rule_products'])
    try:
        yield state
    finally:
        for k, f in saved.items():
            setattr(I, k, f)
        if holder['cache'] is not None:
            state['cache_stats'] = dict(holder['cache'].stats, rows_cached=int(len(holder['cache'].rows)),
                                        cap_bytes=holder['cache'].cap)
            holder['cache'].store.clear()
