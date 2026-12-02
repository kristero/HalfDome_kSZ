"""Fit explicitly selected radius views, retaining prepared data if fits fail.

The default acquisition ends at prepare_inputs.py. Analyse is a later stage:
choose per_mass_bin or global_fixed, or compare both with recomputed policies.
Release remains conditional on the existing held-out 5% gate.
"""
import json
from pathlib import Path
import numpy as np
import h5py
from scipy.integrate import quad
import physics as P
import postrules as R
import truncation as T
from prepare_inputs import histogram_median, read_rows


def trusted_mask(cfg, edges, count, smoothing, epsilon, lowmass, cut=None):
    """A COMMON mask per stack: never change the halo sample with radius.

    Schema 3 default (inner_edge_rule B24_empty_fraction, user 2026-11-16):
    shells from the Braspenning+24 edge (innermost shell from which every
    shell up to the last one inside the cut has <= 16 % of haloes with an
    empty shell, count < 0.5) to the last shell inside the cut. The
    historical rule below stays available as 'production_strict_S400'.

    Strict bins require every halo to pass counts, 2h, 4epsilon and x>=.04.
    Lower masses use a declared S400 stack-level rule, since every individual
    halo is not resolved. This is conditional lower-resolution calibration.
    """
    lo = edges[:-1]
    rule = cfg.get('inner_edge_rule', {}).get('rule', 'production_strict_S400')
    if rule == 'B24_empty_fraction':
        ie = cfg['inner_edge_rule']
        if cut is None:
            raise ValueError('The B24 inner edge needs the cut (contiguity to the last shell inside it)')
        frac = np.mean(count < ie['empty_below_particles'], axis=0)
        kc = R.last_shell_inside(edges, cut)
        k = R.first_edge(frac <= ie['max_empty_fraction']+1e-12, kc, ie['kmin'])
        mask = np.zeros(len(lo), bool)
        if k is not None:
            mask[k:kc+1] = True
        return mask
    if lowmass:
        inner = max(cfg['x_min'], float(np.median(cfg['softening_factor']*epsilon)))
        return (lo >= inner) & (count.sum(axis=0) >= cfg['lowmass_stack_particles'])
    per_halo = ((count >= cfg['strict_particle_min']) &
                (lo >= cfg['hsml_factor']*smoothing) &
                (lo >= cfg['softening_factor']*epsilon[:, None]) & (lo >= cfg['x_min']))
    fraction = float(cfg.get('resolution_fraction', 1.))
    if not 0 < fraction <= 1:
        raise ValueError('resolution_fraction must lie in (0,1]')
    return np.mean(per_halo, axis=0) >= fraction



def heldout_noise(values35, w, statistic, use, widths):
    """Expected sampling error of a held-out stack, propagated with N_eff = (sum w)^2 / sum w^2 (BB R1):
      mean:   se_k = s_k / sqrt(N_eff),  s_k = weighted standard deviation / mean of the per-halo values in shell k;
      median: se_k = sqrt(pi/2) s'_k / sqrt(N_eff),  s'_k = (q84_k - q16_k) / (2 median_k) (Gaussian asymptotic
              efficiency of the median; an approximation for skewed shells).
    Returns 100 sqrt(sum_k l_k se_k^2 / sum_k l_k) over the validation shells (l_k = ln of the shell edge ratio, the
    radial_RMS weighting), in percent."""
    e = R.stack_estimates(values35, w)
    n_eff = R.neff(w)
    if statistic == 'mean':
        rel = e['sd_rel']
    else:
        centre = e['median'] if statistic == 'median' else e['median_nonzero']
        with np.errstate(divide='ignore', invalid='ignore'):
            rel = np.sqrt(np.pi/2)*(e['q84']-e['q16'])/(2*centre)
    se, wid = rel[use]**2/n_eff, np.asarray(widths)[use]
    good = np.isfinite(se) & np.isfinite(wid)
    return float(100*np.sqrt(np.average(se[good], weights=wid[good]))) if good.any() else None


def fit_bin(cfg, field, scheme, cut, low, high, data, counts, smoothing, cat, fine, coarse):
    """All rows here belong to ONE bin. Fits never change that halo population.

    BB R1 options (config 'stacking'; defaults reproduce the archived fit bitwise): statistic 'mean' | 'median' |
    'median_nonzero' is the fitted stack and the held-out truth; weights 'unit' | 'mass_flat_hist'. Flattening weights
    are recomputed on every stacked subset (full bin, each training fold, each held-out fold; a fold with fewer than
    mass_flat.unit_below haloes keeps the bin's own weights, small_subset 'parent'). The 'scatter' loss
    weights stay the weighted relative halo scatter sd/mean for every statistic. The gate needs
    min(N, N_eff) >= minimum_validation_haloes (N_eff = N for unit weights)."""
    rows = np.arange(len(data))
    st = R.stacking_options(cfg)
    statistic = st['statistic']
    logm = np.log10(cat['m200c'])

    w_all = R.bin_weights(st, logm[rows], low, high, cat['weight'][rows])

    def weights(take):
        # BB S5_schema5 (RUNc recommendation): a training or held-out fold below mass_flat.unit_below haloes keeps the
        # bin's own mass_flat_hist weights (small_subset 'parent'), so truth and fitted stack use the same weighting
        return R.bin_weights(st, logm[take], low, high, cat['weight'][take],
                             parent=None if st['weights'] == 'unit' else w_all[take])
    n_eff = R.neff(w_all)
    lowmass = high <= cfg['lowmass_log10_upper']+1e-9
    mean, scatter = P.mean_scatter(P.rebin_density(data, fine, coarse), w_all)
    target = mean if statistic == 'mean' else R.stack_target(P.rebin_density(data, fine, coarse), w_all, statistic)
    cc = P.rebin_density(counts/P.volume(fine), fine, coarse)*P.volume(coarse)
    mask = trusted_mask(cfg, coarse, cc, smoothing,
                        cat['eps_over_r200c'], lowmass, cut)
    extent = cfg['pressure_fit_extent'] if field == 'P' else cfg['electron_fit_extent']
    limit = cut if extent in ('cut', 'B32') else float(extent.removesuffix('R'))
    fitted_mask = mask & (coarse[1:] <= limit)
    fit = P.fit_profile(field, target, fitted_mask, coarse, scatter, cfg['objective'])
    fold_scores = []
    # Refit each spatial training fold. The full-sample B32 is held
    # fixed in this score, so boundary uncertainty is reported
    # separately and cannot masquerade as profile-model accuracy.
    for fold in range(4):
        train = rows[cat['fold'][rows] % 4 != fold]
        test = rows[cat['fold'][rows] % 4 == fold]
        if len(train) < 3 or len(test) == 0:
            continue
        w_train, w_test = weights(train), weights(test)
        tm, ts = P.mean_scatter(P.rebin_density(data[train], fine, coarse), w_train)
        if statistic != 'mean':
            tm = R.stack_target(P.rebin_density(data[train], fine, coarse), w_train, statistic)
        tf = P.fit_profile(field, tm, fitted_mask, coarse, ts, cfg['objective'])
        if statistic == 'mean':
            truth = np.average(data[test], weights=w_test, axis=0)
        else:
            truth = R.stack_target(data[test], w_test, statistic)
        prediction = P.shell_model(field, tf['parameters'], fine)
        parent = np.clip(np.searchsorted(coarse, fine[:-1], side='right')-1, 0, len(coarse)-2)
        good = mask[parent] & (fine[1:] <= cut) & (fine[:-1] > 0) & (truth > 0)
        if not np.any(good):
            raise ValueError('No resolved positive held-out shells inside cut')
        fine_radial = 100*np.sqrt(np.average(np.log(prediction[good]/truth[good])**2,
                                             weights=np.log(fine[1:][good]/fine[:-1][good])))
        # Trusted PARENT shells define the primary validation
        # grid. A fine child can have too few particles even when
        # its parent passes S400; fine-grid RMS is diagnostic.
        # A median is not additive: its fit-shell truth is the median of the per-halo fit-shell values.
        truth35 = (P.rebin_density(truth, fine, coarse) if statistic == 'mean'
                   else R.stack_target(P.rebin_density(data[test], fine, coarse), w_test, statistic))
        prediction35 = P.shell_model(field, tf['parameters'], coarse)
        use35 = mask & (coarse[1:] <= cut) & (truth35 > 0)
        if np.count_nonzero(use35) < 2:
            raise ValueError('Insufficient resolved held-out parent shells')
        radial = 100*np.sqrt(np.average(np.log(prediction35[use35]/truth35[use35])**2,
                                        weights=np.log(coarse[1:][use35]/coarse[:-1][use35])))
        model_total = 4*np.pi*quad(lambda x: float(P.shape(field, x, tf['parameters']))*x*x, 0, cut)[0]
        err = 100*(model_total/P.integral(fine, truth, cut)-1)
        rmin = max(float(coarse[:-1][use35].min()), .1)
        if rmin >= .9*cut:
            raise ValueError('Insufficient resolved projected radial range')
        impact = np.geomspace(rmin, .9*cut, 40)
        t, qw = np.polynomial.legendre.leggauss(96)
        length = np.sqrt(cut**2-impact**2)
        z = (t[None, :]+1)*length[:, None]/2
        column = np.sum(P.shape(field, np.sqrt(impact[:, None]**2+z*z), tf['parameters'])*qw*length[:, None], axis=1)
        observed = P.column(fine, truth, impact, cut)
        projected = 100*np.sqrt(np.mean(np.log(column/observed)**2))
        core = coarse[:-1][use35].min()
        core_total = 4*np.pi*quad(lambda x: float(P.shape(field, x, tf['parameters']))*x*x, 0, core)[0]
        fold_scores.append(dict(fold=fold, n_test=len(test), radial_RMS_percent=float(radial),
            fine_grid_RMS_percent=float(fine_radial), projected_RMS_percent=float(projected),
            integral_error_percent=float(err), model_unresolved_core_fraction=float(core_total/model_total),
            numerical_pass=tf['accepted'], n_eff_test=R.neff(w_test), n_eff_train=R.neff(w_train),
            heldout_noise_RMS_percent=heldout_noise(P.rebin_density(data[test], fine, coarse), w_test, statistic, use35,
                                                    np.log(coarse[1:]/np.maximum(coarse[:-1], 1e-300)))))
    tolerance = cfg['tolerance_percent']
    passed = bool(fit['accepted'] and len(fold_scores) == 4 and min(len(rows), n_eff) >= cfg['minimum_validation_haloes']
                  and all(q['numerical_pass'] and q['radial_RMS_percent'] <= tolerance
                          and q['projected_RMS_percent'] <= tolerance
                          and abs(q['integral_error_percent']) <= tolerance for q in fold_scores))
    return dict(field=field, log_mass_low=low, log_mass_high=high, n_haloes=len(rows),
        node_log_mass=float(np.average(logm, weights=w_all)),
        statistic=statistic, stacking_weights=st['weights'], n_eff=n_eff, n_eff_over_n=n_eff/len(rows),
        stack35=np.asarray(target).tolist(),
        cut_R200c=cut, B32=cut, truncation_scheme=scheme, fit_extent=extent, **fit, mask35=fitted_mask.tolist(),
        mean35=mean.tolist(), mean67=np.average(data[rows], weights=w_all, axis=0).tolist(),
        resolution=(cfg['inner_edge_rule']['rule'] if cfg.get('inner_edge_rule', {}).get('rule') == 'B24_empty_fraction'
                    else 'S400_stack_level' if lowmass else 'strict_common_selected_gas'),
        heldout=fold_scores, passes_configured_gate=passed)


def fit_bins(cfg, comparison):
    """Bins and cuts to fit. With mass_binning.use_for_fits the prepared adaptive bins (merged top bin) are used;
    a merged bin's per_mass_bin cut is the frozen per-bin radius of the reference bin holding the merged node, its
    recomputed cut is measured on the merged stack (first crossing). Otherwise the reference 0.2-dex bins."""
    ref, measured = comparison['radius_references'], comparison['measured']
    if not cfg['mass_binning'].get('use_for_fits') or 'fit_bins' not in comparison:
        return [dict(label=b['label'], low=b['log_mass_low'], high=b['log_mass_high'],
                     cut=lambda scheme, field, lab=b['label']: T.radius_for_bin(ref, measured, scheme, lab, field))
                for b in ref['per_mass_bin']]
    out = []
    for b in comparison['fit_bins']:
        node = b.get('node_stack', b['node'])      # BB R1: the weighted node when the stack is flattened
        home = next((r['label'] for r in ref['per_mass_bin'] if node is not None
                     and r['log_mass_low']-1e-10 <= node < r['log_mass_high']-1e-10), None)

        def cut(scheme, field, b=b, home=home):
            if scheme == 'global_fixed':
                return ref['global_fixed'][field]
            if scheme == 'per_mass_bin':
                return None if home is None else T.radius_for_bin(ref, measured, scheme, home, field)
            if scheme == 'per_mass_bin_recomputed':
                return b['measured'].get(field, {}).get('cut')
            if scheme == 'global_recomputed':
                return measured['global'][field]['cut']
            raise ValueError(scheme)
        out.append(dict(label=b['label'], low=b['log_mass_low'], high=b['log_mass_high'], cut=cut))
    return out


def analyse_one(cfg, snap, scheme, comparison):
    from pipeline import guard, output, sha, write_json
    guard()
    root = output(cfg, snap)
    ref, measured = comparison['radius_references'], comparison['measured']
    records, errors = [], []
    fine, coarse = np.array(cfg['storage_edges']), np.array(cfg['fit_edges'])
    with h5py.File(root/'fitting_inputs.hdf5') as basis:
        cat = {k: basis['haloes'][k][:] for k in basis['haloes']}
        log_mass = np.log10(cat['m200c'])
        for b in fit_bins(cfg, comparison):
            low, high = b['low'], b['high']
            rows = np.flatnonzero((log_mass >= low-1e-10) & (log_mass < high-1e-10))
            if not len(rows):
                continue
            local_cat = {k: v[rows] for k, v in cat.items()}
            for field in ('P', 'E'):
                guard()
                try:
                    cut = b['cut'](scheme, field)
                    if cut is None:
                        raise ValueError('This recomputed cut is unavailable; fixed options remain saved')
                    if cut > coarse[-1]:
                        raise ValueError('Physical cut exceeds fit grid; review extended measurements')
                    records.append(fit_bin(cfg, field, scheme, cut, low, high,
                        read_rows(basis[f'{field}/a2ii'], rows), read_rows(basis['counts/a2ii'], rows),
                        read_rows(basis['smoothing/selected35'], rows), local_cat, fine, coarse))
                except (ValueError, FloatingPointError) as exc:
                    errors.append(dict(field=field, mass_bin=[low, high], reason=str(exc)))
    complete = all(measured['global'][f]['complete_mass_support'] for f in ('P', 'E'))
    release = bool(records and not errors and all(r['passes_configured_gate'] for r in records)
                   and (scheme != 'global_recomputed' or complete))
    result = dict(snapshot=snap, redshift=comparison['redshift'],
                  status='VALIDATED_Z_SNAPSHOT' if release else 'DO_NOT_PAINT',
                  validation_scope='spatial folds at this snapshot; no cross-redshift or sky-likelihood certification',
                  physical_cut=cfg['physical_cut'], truncation_scheme=scheme,
                  radius_references=ref, measured_radii=measured,
                  tolerance_percent=cfg['tolerance_percent'], storage_edges=fine.tolist(), fit_edges=coarse.tolist(),
                  records=records, failures=errors, analysis_config=cfg, stacking=R.stacking_options(cfg),
                  analysis_code_sha256=sha(Path(__file__)),
                  sources={'fitting_inputs': comparison['fitting_inputs_sha256'],
                           'raw_sums': comparison['raw_sha256'], 'catalogue': comparison['catalogue_sha256']})
    write_json(root/f'profiles_for_painting_{scheme}.json', result)
    if scheme == cfg['active_truncation_scheme']:
        write_json(root/'profiles_for_painting.json', result)
    print(json.dumps(dict(scheme=scheme, status=result['status'], bins=len(records), failures=errors), indent=2))
    return result


def analyse(cfg, snap, scheme='both'):
    from pipeline import output, sha
    root = output(cfg, snap)
    comparison = json.loads((root/'radius_comparison.json').read_text())
    if comparison['fitting_inputs_sha256'] != sha(root/'fitting_inputs.hdf5'):
        raise ValueError('Prepared fitting data hash changed; rerun prepare and review it')
    if comparison['catalogue_sha256'] != sha(root/'catalogue.npz'):
        raise ValueError('Catalogue changed after preparation')
    if comparison['radius_references'] != T.references(cfg):
        raise ValueError('Radius references changed after preparation')
    prepared = comparison.get('stacking', {}).get('options', {}).get('weights', 'unit')
    if prepared != R.stacking_options(cfg)['weights']:
        raise ValueError(f"Prepared with stacking weights '{prepared}' (B32 measurements, views): rerun prepare with "
                         'the same weights option before fitting')
    selected = list(T.FIXED) if scheme == 'both' else list(T.FIXED+T.RECOMPUTED) if scheme == 'all' else [scheme]
    return [analyse_one(cfg, snap, name, comparison) for name in selected]
