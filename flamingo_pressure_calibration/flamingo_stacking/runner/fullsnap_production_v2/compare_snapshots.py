"""Compare the seven-output pilot without rereading any simulation particles.

Requires all configured outputs by default. --allow-incomplete is explicitly
diagnostic and never labels a partial result a completed seven-output test.
CSV/JSON preserve every bin, including missing/sparse bins. Plots compare
radius evolution, the retained 3D signal and finite-sphere projected columns.
Fitted parameter comparisons are included only when later fit files exist.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pipeline
import truncation as T


def summarize(products, minimum_haloes=10):
    """Match mass support before comparing any shared-radius evolution."""
    ref = products[0]['radius_references']
    if any(p['radius_references'] != ref for p in products):
        raise ValueError('Fixed reference definitions differ between outputs')
    common = {}
    shared = []
    rows = []
    for field in ('P', 'E'):
        common[field] = [b['label'] for b in ref['per_mass_bin'] if all(
            p['measured']['bins'][b['label']][field]['status'] == 'ok' and
            p['measured']['bins'][b['label']]['n_haloes'] >= minimum_haloes for p in products)]
        for p in products:
            shared.append(dict(snapshot=p['snapshot'], redshift=p['redshift'], field=field,
                **T.shared_radius(ref, p['measured']['bins'], field, common[field])))
            for b in ref['per_mass_bin']:
                item = p['measured']['bins'][b['label']]
                measurement = item[field]
                row = dict(snapshot=p['snapshot'], redshift=p['redshift'], field=field, label=b['label'],
                    log_mass=(b['log_mass_low']+b['log_mass_high'])/2, n_haloes=item['n_haloes'],
                    sparse=item['n_haloes'] < minimum_haloes, status=measurement['status'],
                    fixed_cut=b[field]['raw'], recomputed_cut=measurement['cut'],
                    radius_change_percent=measurement.get('radius_change_percent'),
                    common_mass_support=b['label'] in common[field])
                curves = [c for c in p['curves'] if c['field'] == field and c['label'] == b['label']]
                for c in curves:
                    row[c['scheme']+'_integral_change_percent'] = c['integral_change_percent']
                    cut = min(c['cut'], c['fixed_cut'])
                    impact = np.asarray(c['impact'])
                    a, bcol = np.asarray(c['column']), np.asarray(c['reference_column'])
                    valid = (impact >= .1) & (impact <= .9*cut) & (a > 0) & (bcol > 0)
                    row[c['scheme']+'_projected_log_RMS_percent'] = (
                        float(100*np.sqrt(np.mean(np.log(a[valid]/bcol[valid])**2))) if valid.any() else None)
                rows.append(row)
    return dict(common_mass_labels=common, shared_on_common_support=shared, mass_bins=rows,
                support_rule=f'Valid B32 crossing and at least {minimum_haloes} haloes in every included output',
                scope='Changes of the same stored halo component under different cuts; not sky-power or likelihood validation')


def fitted_comparison(roots):
    records = []
    missing = []
    for root in roots:
        files = {s: root/f'profiles_for_painting_{s}.json' for s in T.FIXED+T.RECOMPUTED}
        available = {s: json.loads(p.read_text()) for s, p in files.items() if p.is_file()}
        missing.extend(str(p) for p in files.values() if not p.is_file())
        baseline = {(r['field'], r['log_mass_low']): r for r in available.get('per_mass_bin', {}).get('records', [])}
        for scheme, product in available.items():
            for r in product['records']:
                base = baseline.get((r['field'], r['log_mass_low']))
                records.append(dict(snapshot=product['snapshot'], scheme=scheme, field=r['field'],
                    log_mass_low=r['log_mass_low'], parameters=r['parameters'],
                    parameter_change_percent=(100*(np.asarray(r['parameters'])/base['parameters']-1)).tolist() if base else None,
                    numerical_accepted=r['accepted'], passes_5_percent_gate=r['passes_configured_gate']))
    return dict(records=records, missing_files=missing,
                scope='Optional later per-bin fit comparison; parameter shifts alone do not establish model adequacy')


def figures(summary, products, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 15, 'axes.labelsize': 17, 'axes.titlesize': 17,
                         'legend.fontsize': 11, 'xtick.labelsize': 13, 'ytick.labelsize': 13})
    paths = []
    for field, name in [('P', 'Pressure'), ('E', 'Electrons')]:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
        for p in sorted(products, key=lambda p: p['redshift']):
            rows = [r for r in summary['mass_bins'] if r['snapshot'] == p['snapshot'] and r['field'] == field]
            good = [r for r in rows if r['recomputed_cut'] is not None]
            xx = [r['log_mass'] for r in good]
            ax[0].plot(xx, [r['radius_change_percent'] for r in good], '.-', label=f"z={p['redshift']:.2g}")
            ax[1].plot(xx, [r.get('per_mass_bin_recomputed_integral_change_percent', np.nan) for r in good], '.-')
        for a in ax:
            a.axhline(0, color='.4', lw=1)
            a.set_xlabel(r'$\log_{10}(M_{200c}/M_\odot)$')
            a.grid(alpha=.2)
        ax[0].set_ylabel('B32 radius change [%]')
        ax[1].set_ylabel('Retained signal change [%]')
        ax[0].set_title(name+' boundary')
        ax[1].set_title(name+' within its cut')
        ax[0].legend(ncol=2)
        path = output/f'{field}_radius_and_budget.png'
        fig.savefig(path, dpi=190); fig.savefig(path.with_suffix('.svg')); plt.close(fig)
        paths.append(path)
        # Projected curves keep b/R200c fixed. Never align each curve by b/Rt:
        # that would move the observable and obscure the nonlinear edge effect.
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
        for ax, label in zip(axes, ('13.3-13.5', '14.3-14.5')):
            for p in sorted(products, key=lambda p: p['redshift']):
                curves = [c for c in p['curves'] if c['scheme'] == 'per_mass_bin_recomputed'
                          and c['field'] == field and c['label'] == label]
                if not curves:
                    continue
                c = curves[0]
                impact, a, b = np.asarray(c['impact']), np.asarray(c['column']), np.asarray(c['reference_column'])
                use = (b > 0) & (impact >= .05)
                ax.semilogx(impact[use], 100*(a[use]/b[use]-1), label=f"z={p['redshift']:.2g}")
            ax.axhline(0, color='.4', lw=1)
            ax.set_xlabel(r'$b/R_{200c}$')
            ax.set_ylabel('Column change [%]')
            ax.set_title(name+', '+label+' dex')
            ax.grid(alpha=.2)
        axes[0].legend(ncol=2)
        path = output/f'{field}_projected_changes.png'
        fig.savefig(path, dpi=190); fig.savefig(path.with_suffix('.svg')); plt.close(fig)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args()
    cfg = pipeline.load_config(args.config)
    products, roots, missing = [], [], []
    for snap in cfg['snapshots']:
        root = pipeline.output(cfg, snap)
        path = root/'radius_comparison.json'
        if not path.is_file():
            missing.append(snap)
            continue
        if json.loads((root/'catalogue.json').read_text())['gate_ids'] is not None:
            raise ValueError('A restricted halo gate is not a full-output pilot measurement')
        product = json.loads(path.read_text())
        if product['fitting_inputs_sha256'] != pipeline.sha(root/'fitting_inputs.hdf5'):
            raise ValueError(f'Prepared-data hash mismatch at {snap:04d}')
        if abs(product['redshift']-cfg['pilot_redshifts'][str(snap)]) > 1e-6:
            raise ValueError(f'Wrong redshift at {snap:04d}')
        products.append(product); roots.append(root)
    if not products or (missing and not args.allow_incomplete):
        raise ValueError(f'Pilot incomplete. Missing full-output preparations: {missing}')
    args.output.mkdir(parents=True, exist_ok=True)
    result = summarize(products, cfg['minimum_validation_haloes'])
    result.update(status='COMPLETE_RADIUS_COMPARISON' if not missing else 'INCOMPLETE_DIAGNOSTIC',
                  missing_snapshots=missing, snapshots=[p['snapshot'] for p in products],
                  sources={str(root/'radius_comparison.json'): pipeline.sha(root/'radius_comparison.json') for root in roots},
                  fitted_parameters=fitted_comparison(roots), code_sha256=pipeline.sha(Path(__file__)))
    pipeline.write_json(args.output/'comparison.json', result)
    keys = sorted(set().union(*(row.keys() for row in result['mass_bins'])))
    with (args.output/'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader(); writer.writerows(result['mass_bins'])
    figures(result, products, args.output)
    print(json.dumps(dict(status=result['status'], snapshots=result['snapshots'], output=str(args.output)), indent=2))


if __name__ == '__main__':
    main()
