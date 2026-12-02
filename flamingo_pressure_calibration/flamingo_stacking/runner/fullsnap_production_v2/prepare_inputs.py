"""Save reusable fitting data BEFORE fitting; compare four explicit cut policies.

The large ownership/phase tensor stays in shell_sums.hdf5. This compact basis
stores six geometric profiles, count diagnostics, smoothing medians and halo
normalizations once. Policy views contain cut fractions and integrated signals,
not four copies of the particle data. Failed fits cannot erase either fixed
radius option. All profiles below have recently AGN-heated particles removed.

BB R1 (2026-11-25): one mass-flattening weight column per binning (fitting_inputs.hdf5 weights/<binning>/), the
configured stacking weights in the B32 measurements and views (unit = archived baseline, bitwise), and the stack
statistics product stack_statistics.hdf5 (mean/median stacks with jackknife and bootstrap errors for unit and
mass-flattening weights, and the Lau+25 scatter/covariance per (M, z) bin). See postrules.py section 4-6.

BB S5_schema5 (2026-11-25, extraction schema 5): make_basis also stores the per-halo particle-noise variance of the
halo-assigned profiles, noise_var/P/a2ii and noise_var/E/a2ii [same units as (P/a2ii)^2 and (E/a2ii)^2] on the storage
shells, var_hj = S2_hj / D_hj^2 from the schema-5 noise sums (S2 = sum_p q_p^2 over the kept side, every binding class,
the same particles as P/a2ii and E/a2ii; D_hj the denominator of that profile), and stack_products adds the
particle-noise-corrected covariance (C_intrinsic, postrules.noise_covariance) next to the unchanged uncorrected one.
Every pre-existing dataset is computed by the unchanged statements.
"""
import json
from pathlib import Path
import h5py
import numpy as np
import physics as P
import postrules as R
import truncation as T


def histogram_median(hist, edges):
    """Upper sample median represented by a logarithmic histogram-bin centre.

    The half-bin error in log h is retained as metadata; empty shells are NaN.
    Taking medians of medians would not allow exact later shell coarsening.
    """
    total = hist.sum(axis=-1)
    rank = total//2+1
    index = np.argmax(np.cumsum(hist, axis=-1) >= rank[..., None], axis=-1)
    middle = np.sqrt(np.asarray(edges[:-1])*np.asarray(edges[1:]))
    return np.where(total > 0, middle[index], np.nan)


def coarsen_hist(hist, fine, coarse):
    index = np.searchsorted(fine, coarse)
    if not np.all(np.asarray(fine)[index] == coarse):
        raise ValueError('Histogram coarsening requires exact stored edges')
    return np.stack([hist[i:j].sum(axis=0) for i, j in zip(index[:-1], index[1:])])


def read_rows(ds, rows, block=50_000):
    """ds[rows] for sorted row indices, read in contiguous blocks (h5py point selection of ~1e5 scattered rows is
    very slow). Values are identical to fancy indexing."""
    rows = np.asarray(rows)
    out = np.empty((len(rows),)+ds.shape[1:], ds.dtype)
    if not len(rows):
        return out
    for lo in range(int(rows[0])//block*block, int(rows[-1])+1, block):
        sel = (rows >= lo) & (rows < lo+block)
        if sel.any():
            out[sel] = ds[lo:min(lo+block, ds.shape[0])][rows[sel]-lo]
    return out


def dataset(group, name, shape):
    return group.create_dataset(name, shape=shape, dtype='f8', chunks=(min(128, shape[0]), *shape[1:]),
                                compression='gzip', shuffle=True)


def make_basis(cfg, root, cat, meta, verification):
    """One-halo-at-a-time HDF conversion, so memory does not grow with census."""
    from pipeline import guard, sha
    ref = T.references(cfg)
    fine = np.asarray(cfg['storage_edges'])
    legacy, coarse = np.asarray(ref['measurement_edges']), np.asarray(cfg['fit_edges'])
    target = root/'fitting_inputs.hdf5'
    temporary = target.with_suffix('.tmp')
    n, nb = len(cat['m200c']), len(fine)-1
    if n == 0:
        raise ValueError('No selected haloes; no empty fitting product is released')
    with h5py.File(root/'shell_sums.hdf5') as raw, h5py.File(temporary, 'w') as out:
        # Keep Dataset handles open across the halo loop. Reopening a dataset
        # for every row closes its chunk cache and can recompress a 128-row
        # output chunk after each individual halo.
        raw_sums, raw_hist = raw['sums'], raw['hsml_hist']
        raw_noise = raw['noise_sums'] if 'noise_sums' in raw else None      # schema 5 (BB S5_schema5)
        arrays = {}
        out.attrs['raw_sha256'] = verification['merged_sha256']
        out.attrs['catalogue_sha256'] = sha(root/'catalogue.npz')
        out.attrs['identity'] = meta['identity']
        out.attrs['preparation_code_sha256'] = sha(Path(__file__))
        out.attrs['redshift'] = meta['redshift']
        out.attrs['smoothing_max_log_error'] = float(np.max(np.diff(np.log(cfg['hsml_edges'])))/2)
        out['edges'], out['fit_edges'], out['measurement_edges'] = fine, coarse, legacy
        halos = out.create_group('haloes')
        for key in ('halo_index', 'm200c', 'r200c', 'r200m', 'r500c', 'p200', 'ne_scale',
                    'weight', 'block', 'fold', 'eps_over_r200c'):
            halos.create_dataset(key, data=cat[key], compression='gzip', shuffle=True)
        for field in ('P', 'E'):
            for selection in ('a2ii', 'all', 'hb'):
                name = f'{field}/{selection}'
                arrays[name] = dataset(out, name, (n, nb))
        for selection in ('a2ii', 'hb'):
            name = f'counts/{selection}'
            arrays[name] = dataset(out, name, (n, nb))
        if raw_noise is not None:
            for field in ('P', 'E'):
                name = f'noise_var/{field}/a2ii'
                arrays[name] = dataset(out, name, (n, nb))
            out['noise_var'].attrs['definition'] = (
                'var_hj = S2_hj / D_hj^2: particle-noise variance of the halo-assigned profile value f_hj = X_hj / D_hj '
                '(P/a2ii: X = sum_p y_p, D = V_j r200c^3 P200 / PE_PER_Y_VOLUME; E/a2ii: X = sum_p N_e,p, D = V_j r200c^3 ne_scale) '
                'with S2_hj = sum_p q_p^2 over the same particles (shell_sums noise_sums, kept side, all binding classes). '
                'Delta method: Var(ln f_hj) ~ var_hj / f_hj^2. Coarser shells: postrules.rebin_noise_var.')
            out['noise_var'].attrs['source'] = 'shell_sums.hdf5 noise_sums[h, 0, :, 0, q].sum(binding), q = 0 (S2_y) for P, 1 (S2_electrons) for E'
        out.attrs['noise_var_available'] = raw_noise is not None
        arrays['smoothing/selected35'] = dataset(out, 'smoothing/selected35', (n, len(coarse)-1))
        arrays['smoothing/all_legacy'] = dataset(out, 'smoothing/all_legacy', (n, len(legacy)-1))
        for h in range(n):
            if h % 1000 == 0:
                guard()
            a = raw_sums[h]
            arrays['counts/a2ii'][h] = a[0, :, 0, 0].sum(axis=0)
            arrays['counts/hb'][h] = a[:, 0, 0, 0].sum(axis=0)
            noise = raw_noise[h] if raw_noise is not None else None
            for field, q in [('P', 3), ('E', 4)]:
                norm = cat['p200'][h]/P.PE_PER_Y_VOLUME if field == 'P' else cat['ne_scale'][h]
                denominator = P.volume(fine)*cat['r200c'][h]**3*norm
                for selection, values in [('a2ii', a[0, :, 0, q].sum(axis=0)),
                                           ('all', a[:, :, 0, q].sum(axis=(0, 1))),
                                           ('hb', a[:, 0, 0, q].sum(axis=0))]:
                    arrays[f'{field}/{selection}'][h] = values/denominator
                if noise is not None:                    # S2 of the same particles as P/a2ii or E/a2ii
                    arrays[f'noise_var/{field}/a2ii'][h] = noise[0, :, 0, q-3].sum(axis=0)/denominator**2
            for selection, grid, name in [(1, coarse, 'selected35'), (0, legacy, 'all_legacy')]:
                hist = coarsen_hist(raw_hist[h, selection], fine, grid)
                arrays[f'smoothing/{name}'][h] = histogram_median(hist, cfg['hsml_edges'])
    temporary.replace(target)


def measurements(cfg, basis, ref):
    """Remeasure on the original grid, with leave-one-spatial-fold diagnostics."""
    fine, edges = basis['edges'][:], basis['measurement_edges'][:]
    logm = np.log10(basis['haloes/m200c'][:])
    weights, folds = basis['haloes/weight'][:], basis['haloes/fold'][:]%4
    st = R.stacking_options(cfg)
    result = dict(bins={}, global_estimator='original frozen family weights on stated mass support',
                  stacking_weights=st['weights'])
    from pipeline import guard
    for b in ref['per_mass_bin']:
        guard()
        rows = np.flatnonzero((logm >= b['log_mass_low']-1e-10) & (logm < b['log_mass_high']-1e-10))
        item = dict(n_haloes=len(rows), log_mass_low=b['log_mass_low'], log_mass_high=b['log_mass_high'])
        # Stacking weights of a subset `take` of the bin: unit = the catalogue weights (archived baseline);
        # mass_flat_hist = recomputed on exactly these haloes (so every leave-one-fold-out stack is flattened itself);
        # a subset below mass_flat.unit_below haloes keeps the bin's own weights (small_subset 'parent', BB S5/RUNc).
        w_bin = (R.bin_weights(st, logm[rows], b['log_mass_low'], b['log_mass_high'], weights[rows])
                 if st['weights'] != 'unit' and len(rows) else None)
        w_of = (lambda take, rows=rows, b=b, w_bin=w_bin: R.bin_weights(
            st, logm[rows][take], b['log_mass_low'], b['log_mass_high'], weights[rows][take],
            parent=None if w_bin is None else w_bin[take]))
        if st['weights'] != 'unit' and len(rows):
            item['n_eff'] = R.neff(w_of(np.ones(len(rows), bool)))
        result['bins'][b['label']] = item
        if not len(rows):
            for field in ('P', 'E'):
                item[field] = dict(cut=None, status='empty', leave_one_fold_out=[])
            continue
        # Counts stay additive. Multiplying by volume before rebinning makes
        # this identical to summing the original fine-shell particle counts.
        count = P.rebin_density(read_rows(basis['counts/hb'], rows)/P.volume(fine), fine, edges)*P.volume(edges)
        smoothing = read_rows(basis['smoothing/all_legacy'], rows)
        for field in ('P', 'E'):
            bound = P.rebin_density(read_rows(basis[f'{field}/hb'], rows), fine, edges)
            total = P.rebin_density(read_rows(basis[f'{field}/all'], rows), fine, edges)
            def one(take):
                w = w_of(take)
                return T.measure(edges, np.average(bound[take], weights=w, axis=0),
                                 np.average(total[take], weights=w, axis=0),
                                 count[take].sum(axis=0), smoothing[take], b['log_mass_high'] <= 13.5+1e-9,
                                 rule=cfg['b32_crossing_rule'])
            item[field] = one(np.ones(len(rows), bool))
            item[field]['leave_one_fold_out'] = [dict(fold=f, **one(folds[rows] != f))
                for f in range(4) if np.any(folds[rows] != f) and np.any(folds[rows] == f)]
            item[field]['fixed_cut'] = b[field]['raw']
            item[field]['radius_change_percent'] = (100*(item[field]['cut']/b[field]['raw']-1)
                                                    if item[field]['cut'] is not None else None)
    result['global'] = {field: T.shared_radius(ref, result['bins'], field) for field in ('P', 'E')}
    return result


def label(lo, hi):
    return f'{lo:.4g}-{hi:.4g}'


def rule_products(cfg, basis, ref):
    """Schema-3 post-processing rules from the saved basis (no particle reread).

    1. adaptive merged top bin (postrules.adaptive_bins, F2 rule, unit weights, node = mean log M);
    2. per fit bin and field: B32 measured with the configured crossing rule (first) on that bin's stack, both
       crossings recorded, and the B24 inner edge for the shared fixed cut and for the bin's own measured cut.
    """
    from pipeline import guard
    mb, ie = cfg['mass_binning'], cfg['inner_edge_rule']
    fine, coarse, meas = basis['edges'][:], basis['fit_edges'][:], basis['measurement_edges'][:]
    logm = np.log10(basis['haloes/m200c'][:])
    block, eps = basis['haloes/block'][:], basis['haloes/eps_over_r200c'][:]
    weights = basis['haloes/weight'][:]
    if not np.all(weights == 1):
        raise ValueError('The adopted rules use unit halo weights')
    sums, n = None, len(logm)
    for a in range(0, n, 50_000):
        guard()
        b = min(a+50_000, n)
        prof = np.stack([basis['P/a2ii'][a:b], basis['E/a2ii'][a:b]], axis=1)
        sums = R.build_sums(logm[a:b], block[a:b], prof, fine, coarse, basis['counts/a2ii'][a:b],
                            basis['smoothing/selected35'][a:b], eps[a:b], cfg, sums=sums)
    R.finish_sums(sums)
    cuts = (ref['global_fixed']['P'], ref['global_fixed']['E'])
    if mb['criterion_cut'] != 'global_fixed':
        raise ValueError('Only the shared frozen z=0 cut is implemented as the merging criterion cut (F2)')
    masks = (lambda i0, i1, d: R.b24_mask_from_sums(sums, i0, i1, cuts[d], ie['max_empty_fraction']))
    steps = tuple(int(round(w/R.STEP)) for w in mb['merge_steps_dex'])
    bins = R.adaptive_bins(sums, cuts, cfg, steps=steps, bands=tuple(mb['criterion_bands']),
                           target=mb['target_relative_error'], mask_rule=mb['criterion_mask'], b24_masks=masks)
    binning = dict(rule='adaptive merged top bin (F2), widths ' + ', '.join(f'{w:g}' for w in mb['merge_steps_dex']) + ' dex',
                   criterion=f"64-block jackknife relative error < {mb['target_relative_error']} for P/a2ii AND E/a2ii in "
                             f"bands {mb['criterion_bands']} (middle = tSZ band 0.5185-1.0 R200c, full = fit range)",
                   criterion_mask=mb['criterion_mask'], criterion_cut=dict(P=cuts[0], E=cuts[1]),
                   weights='unit', node='mean log10 M200c', bins=sorted(bins, key=lambda r: r['lo']),
                   summary=R.binning_summary(bins))
    fit_bins = []
    count_fine = basis['counts/a2ii']
    st = R.stacking_options(cfg)
    for r in binning['bins']:
        guard()
        lo, hi = r['lo'], r['hi']
        rows = np.flatnonzero((logm >= lo-1e-10) & (logm < hi-1e-10))
        item = dict(label=label(lo, hi), log_mass_low=lo, log_mass_high=hi, n_haloes=len(rows), node=r['node'],
                    merged=bool(hi-lo > 0.2+1e-9), measured={}, inner_edge_B24={})
        fit_bins.append(item)
        if not len(rows):
            continue
        # Bins are FIXED above with the unit-weight merging rule (S2c); stacking weights act only after that.
        w = None if st['weights'] == 'unit' else R.bin_weights(st, logm[rows], lo, hi)
        item['stacking_weights'] = st['weights']
        item['n_eff'] = float(len(rows)) if w is None else R.neff(w)
        item['node_stack'] = r['node'] if w is None else float(np.average(logm[rows], weights=w))
        counts_a2ii = read_rows(count_fine, rows)
        count = P.rebin_density(read_rows(basis['counts/hb'], rows)/P.volume(fine), fine, meas)*P.volume(meas)
        smoothing = read_rows(basis['smoothing/all_legacy'], rows)
        for field, cut_fixed in zip(('P', 'E'), cuts):
            if w is None:
                bound = P.rebin_density(read_rows(basis[f'{field}/hb'], rows), fine, meas).mean(axis=0)
                total = P.rebin_density(read_rows(basis[f'{field}/all'], rows), fine, meas).mean(axis=0)
            else:
                bound = np.average(P.rebin_density(read_rows(basis[f'{field}/hb'], rows), fine, meas), weights=w, axis=0)
                total = np.average(P.rebin_density(read_rows(basis[f'{field}/all'], rows), fine, meas), weights=w, axis=0)
            m = T.measure(meas, bound, total, count.sum(axis=0), smoothing, hi <= 13.5+1e-9, rule=cfg['b32_crossing_rule'])
            item['measured'][field] = {k: m[k] for k in ('cut', 'status', 'n_downcrossings', 'rule', 'first', 'last', 'hydro_edge_index')}
            edges_b24 = {}
            for name, cut in (('global_fixed', cut_fixed), ('recomputed', m['cut'])):
                if cut is None:
                    edges_b24[name] = None
                    continue
                e = R.b24_edge(counts_a2ii, fine, coarse, cut, ie['max_empty_fraction'], ie['empty_below_particles'], ie['kmin'])
                edges_b24[name] = dict(cut=cut, edge=e['edge'], k=e['k'], kc=e['kc'])
            item['inner_edge_B24'][field] = edges_b24
    return binning, fit_bins


def save_views(cfg, basis, ref, measured):
    """Per-halo cut/budget arrays plus small per-bin curves for later comparison.

    Under a hard 3D cut, the local density at retained r is unchanged. The
    projected column changes even well inside the cut because the removed
    outer shells used to contribute along that same line of sight.
    """
    logm = np.log10(basis['haloes/m200c'][:])
    fine, volume = basis['edges'][:], P.volume(basis['edges'][:])
    n = len(logm)
    schemes = list(T.FIXED)+(list(T.RECOMPUTED) if cfg.get('recompute_radii_for_pilot') else [])
    st = R.stacking_options(cfg)
    if 'views' in basis:
        del basis['views']
    curves = []
    from pipeline import guard
    for scheme in schemes:
        for field in ('P', 'E'):
            view = basis.require_group(f'views/{scheme}/{field}')
            view.attrs['fixed_across_snapshots'] = scheme in T.FIXED
            view.attrs['partial_shell_rule'] = 'uniform shell density; fixed cuts lie on exact particle-pass edges'
            for name in ('cut_R200c', 'integral_dimensionless', 'integral_physical'):
                ds = dataset(view, name, (n,))
                ds[:] = np.nan  # below-reference mass range remains explicitly unavailable
            view.attrs['physical_unit'] = 'Mpc^2 (spherical integrated Compton-y)' if field == 'P' else 'electron count'
            for b in ref['per_mass_bin']:
                guard()
                rows = np.flatnonzero((logm >= b['log_mass_low']-1e-10) & (logm < b['log_mass_high']-1e-10))
                cut = T.radius_for_bin(ref, measured, scheme, b['label'], field)
                if not len(rows) or cut is None:
                    continue
                fraction = T.shell_fraction(fine, cut)
                profiles = read_rows(basis[f'{field}/a2ii'], rows)
                integral = profiles @ (volume*fraction)
                norm = (basis['haloes/p200'][rows]/P.PE_PER_Y_VOLUME if field == 'P'
                        else basis['haloes/ne_scale'][rows])
                physical = integral*norm*basis['haloes/r200c'][rows]**3
                for name, values in [('cut_R200c', cut), ('integral_dimensionless', integral), ('integral_physical', physical)]:
                    view[name][rows] = values
                w = R.bin_weights(st, logm[rows], b['log_mass_low'], b['log_mass_high'], basis['haloes/weight'][rows])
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
    return curves


def _finite(value):
    """JSON-safe float (write_json refuses NaN): NaN/inf -> None."""
    value = float(value)
    return value if np.isfinite(value) else None


def json_safe(value):
    """Copy with every non-finite float replaced by None (pipeline.write_json refuses NaN). BB R1 found that the
    schema-3 merged-bin record can hold NaN (an empty criterion band, e.g. no trusted shell inside 0.5185 R200c, gives
    a 0/0 jackknife error), which made prepare() fail at the very end. Finite values are unchanged (same JSON text)."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _range(values):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    return [float(a.min()), float(a.max())] if len(a) else None


def weight_columns(cfg, basis, name, bins):
    """One mass-flattening weight column per binning (user 2026-11-25 'put the weights in the runner'; S2c: 'Weights
    need one column per binning'): weights/<name>/mass_flat_hist[h] = w_h of postrules.mass_flat_weights inside the bin
    of `bins` that holds halo h (NaN outside every bin), weights/<name>/bin_index[h] = that bin's position (-1 outside).
    Written whatever stacking.weights is, so unit and flattened stacks can always be compared. Returns per-bin N, N_eff,
    nodes and the weight range."""
    st = R.stacking_options(cfg)
    m = st['mass_flat']
    logm = np.log10(basis['haloes/m200c'][:])
    group = basis.require_group('weights')
    if name in group:
        del group[name]
    g = group.create_group(name)
    column, index, info = np.full(len(logm), np.nan), np.full(len(logm), -1, np.int32), []
    for i, (lab, lo, hi) in enumerate(bins):
        rows = np.flatnonzero((logm >= lo-1e-10) & (logm < hi-1e-10))
        rec = dict(label=lab, log_mass_low=lo, log_mass_high=hi, n_haloes=int(len(rows)))
        if len(rows):
            if np.any(index[rows] >= 0):
                raise ValueError('Overlapping bins cannot share one weight column')
            w, wi = R.mass_flat_weights(logm[rows], lo, hi, None, m['sub_dex'], m['min_group'], m['unit_below'])
            column[rows], index[rows] = w, i
            rec.update(n_eff=wi['n_eff'], n_eff_over_n=wi['n_eff']/len(rows), flag_n_eff_below_half=bool(wi['n_eff'] < 0.5*len(rows)),
                       h_T=wi['h_T'], n_groups=wi['n_groups'], unit_weights=wi['unit'], node_unit=float(logm[rows].mean()),
                       node_mass_flat=float(np.average(logm[rows], weights=w)), w_min=float(w.min()), w_max=float(w.max()))
        info.append(rec)
    g['mass_flat_hist'], g['bin_index'] = column, index
    g.attrs['estimator'] = (f"histogram, {m['sub_dex']} dex sub-bins merged from the top into groups of >= {m['min_group']} "
                            f"haloes; unit weights below {m['unit_below']} haloes; normalised to sum w = N per bin (postrules.mass_flat_weights)")
    g.attrs['bins'] = json.dumps([[lab, lo, hi] for lab, lo, hi in bins])
    return info


def stack_products(cfg, basis, bins, cuts, target):
    """BB R1 stack statistics per bin of the FIT binning and field, written to `target` (stack_statistics.hdf5):

    bins/<label>/<grid>/<field>/<weights>/: mean, median (zeros included), median_nonzero, q16, q84, zero_fraction,
      sd_rel, and <statistic>_jk_se (64-block jackknife), <statistic>_boot_se/_boot_q16/_boot_q84 (halo bootstrap) for
      statistic in mean, median, median_nonzero; grid 'fit' (35 fit shells, volume-exact per-halo rebinning) and 'storage'
      (109 storage shells); weights 'unit' and 'mass_flat_hist' (recomputed in every replicate: postrules.stack_with_errors).
    bins/<label>/covariance/<mass_trend>/: C, corr, sigma (+ _jk_se), trend_at_node (Lau+25 eq. 26-29,
      postrules.lau_covariance) on the shells S (bins/<label>/covariance attrs). Per-halo values are P/a2ii and E/a2ii.
      Schema 5 (BB S5_schema5, scatter_covariance.noise_correction): also noise_diag, noise_share, C_intrinsic,
      corr_intrinsic, sigma_intrinsic (+ _jk_se) and n_negative_intrinsic_variance per mode, and noise_rel_var_mean,
      noise_effective_particles_median per covariance group; C, corr and sigma are the unchanged uncorrected product.
    Empty shells: a halo with no gas in a shell has the value 0; the mean and median include it (the archived
    convention: every halo of the bin counts), median_nonzero and the covariance (ln) exclude it (zero_fraction and
    n_excluded_nonpositive are stored). Returns the per-bin JSON summary."""
    from pipeline import guard, sha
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
    with h5py.File(temporary, 'w') as out:
        out['storage_edges'], out['fit_edges'] = fine, coarse
        out.attrs['stacking_options'] = json.dumps(st)
        out.attrs['covariance_options'] = json.dumps(co)
        out.attrs['code_sha256_postrules'] = sha(Path(R.__file__))
        for lab, lo, hi in bins:
            guard()
            rows = np.flatnonzero((logm >= lo-1e-10) & (logm < hi-1e-10))
            g = out.create_group(f'bins/{lab}')
            g.attrs['log_mass_low'], g.attrs['log_mass_high'], g.attrs['n_haloes'] = lo, hi, len(rows)
            rec = dict(label=lab, log_mass_low=lo, log_mass_high=hi, n_haloes=int(len(rows)))
            summary.append(rec)
            if not len(rows):
                continue
            g['halo_index'] = basis['haloes/halo_index'][:][rows]
            prof = {f: read_rows(basis[f'{f}/a2ii'], rows) for f in ('P', 'E')}
            blocks, columns = [], []
            for f in ('P', 'E'):
                for grid in grids:
                    v = prof[f] if grid == 'storage' else P.rebin_density(prof[f], fine, coarse)
                    blocks.append((grid, f, sum(c.shape[1] for c in columns), v.shape[1]))
                    columns.append(v)
            values = np.hstack(columns)
            for kind in R.WEIGHTS:
                r = R.stack_with_errors(values, logm[rows], lo, hi, block[rows], st, kind, n_boot, rng)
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
            if co['enabled']:
                counts = read_rows(basis['counts/a2ii'], rows)
                c35 = P.rebin_density(counts/P.volume(fine), fine, coarse)*P.volume(coarse)
                S, sinfo = R.covariance_shells(co, counts, fine, coarse, cuts, ie)
                w = np.ones(len(rows)) if co['weights'] == 'unit' else R.bin_weights(st, logm[rows], lo, hi)
                prof35 = {f: P.rebin_density(prof[f], fine, coarse) for f in co['fields']}
                # BB S5_schema5: per-halo particle-noise variance of f on the fit shells (exact V^2 rebinning of S2)
                nv35 = ({f: R.rebin_noise_var(read_rows(basis[f'noise_var/{f}/a2ii'], rows), fine, coarse) for f in co['fields']}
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
    temporary.replace(target)
    return summary


def prepare(cfg, snap):
    from pipeline import guard, output, identity, sha, write_json
    guard()
    root = output(cfg, snap)
    meta = json.loads((root/'catalogue.json').read_text())
    verification = json.loads((root/'extraction_verification.json').read_text())
    if not verification['passed'] or verification['merged_sha256'] != sha(root/'shell_sums.hdf5'):
        raise ValueError('Independent extraction checks and raw hash must pass before preparing views')
    if meta['identity'] != identity(cfg, snap)[0]:
        raise ValueError('Extraction identity changed; do not reinterpret incompatible raw shells')
    ref = T.references(cfg)
    target = root/'fitting_inputs.hdf5'
    if target.exists():
        with h5py.File(target) as f:
            expected = (verification['merged_sha256'], sha(root/'catalogue.npz'), sha(Path(__file__)))
            actual = tuple(f.attrs[k] for k in ('raw_sha256', 'catalogue_sha256', 'preparation_code_sha256'))
            if actual != expected:
                raise ValueError('Prepared basis has changed inputs/code; select a fresh output root')
    else:
        make_basis(cfg, root, dict(np.load(root/'catalogue.npz')), meta, verification)
    with h5py.File(target, 'r') as f:
        if 'noise_var' not in f:
            # schema 5 (BB S5_schema5): the merged shell sums carry noise_sums, so the basis must carry noise_var
            raise ValueError('Schema-5 fitting inputs need noise_var (shell_sums.hdf5 without noise_sums?)')
    st, co = R.stacking_options(cfg), R.covariance_options(cfg)
    reference_bins = [(b['label'], b['log_mass_low'], b['log_mass_high']) for b in ref['per_mass_bin']]
    with h5py.File(target, 'r+') as f:
        columns = dict(reference_0p2=weight_columns(cfg, f, 'reference_0p2', reference_bins))
        measured = measurements(cfg, f, ref)
        curves = save_views(cfg, f, ref, measured)
        binning, fit_bins = rule_products(cfg, f, ref)
        adaptive_bins = [(b['label'], b['log_mass_low'], b['log_mass_high']) for b in fit_bins]
        columns['adaptive_merged'] = weight_columns(cfg, f, 'adaptive_merged', adaptive_bins)
        fit_binning = 'adaptive_merged' if cfg['mass_binning'].get('use_for_fits') else 'reference_0p2'
        products = None
        if st['products']['enabled']:
            products = stack_products(cfg, f, adaptive_bins if fit_binning == 'adaptive_merged' else reference_bins,
                                      ref['global_fixed'], root/'stack_statistics.hdf5')
    stacking = dict(options=st, fit_binning=fit_binning, weight_columns=columns,
                    folds='mass_flat_hist weights are recomputed on every subset that is stacked (each training fold, each '
                          'held-out fold, each jackknife replicate and bootstrap draw); bins are fixed first by the unit-weight '
                          'merging rule; masks and empty counts are unweighted',
                    scatter_covariance=co,
                    stack_statistics=None if products is None else dict(file='stack_statistics.hdf5',
                                                                        sha256=sha(root/'stack_statistics.hdf5'), bins=products))
    result = dict(snapshot=snap, redshift=meta['redshift'], status='DATA_PREPARED_NOT_FIT_VALIDATED',
                  radius_references=ref, measured=measured, curves=curves, storage_edges=cfg['storage_edges'],
                  b32_crossing_rule=cfg['b32_crossing_rule'], inner_edge_rule=cfg['inner_edge_rule'],
                  mass_binning=binning, fit_bins=fit_bins, stacking=stacking,
                  fitting_inputs_sha256=sha(target), raw_sha256=verification['merged_sha256'],
                  catalogue_sha256=sha(root/'catalogue.npz'), code_sha256={p.name: sha(p) for p in
                      (Path(__file__), Path(T.__file__), Path(R.__file__))},
                  scope='Recomputed radii are comparisons. No fixed reference is replaced; no sky or model accuracy is certified.')
    result = json_safe(result)
    write_json(root/'radius_comparison.json', result)
    print(json.dumps(dict(snapshot=snap, prepared_schemes=list(T.FIXED)+list(T.RECOMPUTED),
                          output=str(target), global_comparison=measured['global']), indent=2))
    return result
