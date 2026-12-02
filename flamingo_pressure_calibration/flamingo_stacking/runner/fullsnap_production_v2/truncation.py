"""Radius policies and the controlled remeasurement of the original B32 rule.

P and E have different boundaries. Fixed references are never overwritten by
new measurements. 'Global recomputed' uses the ORIGINAL observable-family
weights, so changes do not mix radius evolution with evolving sky weights.
It is conditional when some original mass bins are absent at high redshift.
"""
import json
from pathlib import Path
import warnings
import numpy as np
import physics as P

HERE = Path(__file__).resolve().parent
FIXED = ('per_mass_bin', 'global_fixed')
RECOMPUTED = ('per_mass_bin_recomputed', 'global_recomputed')


def references(cfg):
    path = Path(cfg['radius_reference_file'])
    if not path.is_absolute():
        path = HERE/path
    ref = json.loads(path.read_text())
    edges = np.asarray(cfg['storage_edges'])
    cuts = list(ref['global_fixed'].values())
    cuts += [b[f]['raw'] for b in ref['per_mass_bin'] for f in ('P', 'E')]
    if any(not np.any(edges == c) for c in cuts):
        raise ValueError('Every fixed cut must be an exact stored shell edge')
    P.rebin_density(np.ones(len(edges)-1), edges, ref['measurement_edges'])
    return ref


def greedy_groups(counts, breaks, minimum=400):
    """Original S400 grouping; never merge across hydro, 1R or 2R breaks."""
    groups = []
    for low, high in zip(breaks[:-1], breaks[1:]):
        segment, start, number = [], low, 0.
        for s in range(low, high):
            number += counts[s]
            if number >= minimum:
                segment.append((start, s+1))
                start, number = s+1, 0.
        if start < high:
            if segment:
                segment[-1] = (segment[-1][0], high)
            else:
                segment.append((start, high))
        groups.extend(segment)
    return groups


def measure(edges, bound, total, bound_count, smoothing=None, lowmass=False, rule='last'):
    """Measure the downcross of host-bound/all through 0.32 outside 0.3R.

    rule='last' is the historical production rule (frozen radii were made with
    it); rule='first' is the adopted rule (D1, 2026-11-12; BB T9): the FIRST
    drop below 32 %. Both crossings are always returned ('first', 'last').

    Densities are already inclusion-weighted stack means. Counts are summed
    WITHOUT inclusion weights for the particle-resolution grouping. Smoothing
    is per-halo upper-median all-gas h/R on this same original shell grid.
    Empty/always-below/above cases are recorded rather than invented crossings.
    """
    edges = np.asarray(edges)
    n = len(edges)-1
    groups = [(i, i+1) for i in range(n)]
    hydro = None
    if lowmass:
        if smoothing is None:
            raise ValueError('Low-mass B32 needs the original-grid smoothing medians')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            med = np.nanmedian(2*np.asarray(smoothing), axis=0)
        resolved = np.flatnonzero(edges[:-1] >= np.where(np.isfinite(med), med, np.inf))
        hydro = int(resolved[0]) if len(resolved) else n
        breaks = sorted({0, hydro, n, *[int(np.flatnonzero(edges == x)[0]) for x in (1., 2.)]})
        groups = greedy_groups(bound_count, breaks)
    group_edges = np.array([edges[0]]+[edges[j] for _, j in groups])
    b = P.rebin_density(bound, edges, group_edges)
    a = P.rebin_density(total, edges, group_edges)
    x = .75*(group_edges[1:]**4-group_edges[:-1]**4)/(group_edges[1:]**3-group_edges[:-1]**3)
    fraction = np.divide(b, a, out=np.full_like(b, np.nan), where=a > 0)
    valid = (x >= .3) & np.isfinite(fraction)
    xx, yy = x[valid], fraction[valid]
    down = np.flatnonzero((yy[:-1] >= .32) & (yy[1:] < .32))
    status = 'empty' if not len(yy) else ('above' if yy[-1] >= .32 else ('ok' if len(down) else 'below'))
    if rule not in ('first', 'last'):
        raise ValueError(f'Unknown B32 crossing rule {rule}')
    crossings = []
    for i in down:
        t = (yy[i]-.32)/(yy[i]-yy[i+1])
        crossings.append(float(np.exp(np.log(xx[i])+t*np.log(xx[i+1]/xx[i]))))
    cut = None
    if status == 'ok':
        cut = crossings[-1] if rule == 'last' else crossings[0]
    return dict(cut=cut, status=status, n_downcrossings=len(down), hydro_edge_index=hydro, rule=rule,
                first=crossings[0] if crossings else None, last=crossings[-1] if crossings else None,
                groups=groups, group_radius=x.tolist(), bound_fraction=[float(y) if np.isfinite(y) else None for y in fraction])


def shared_radius(ref, measurements, field, labels=None):
    """Frozen-weight mean on available support, with its matched fixed control.

    Missing high-mass bins must not masquerade as redshift evolution. Both
    means below use exactly the same normalized weights and mass support.
    """
    bins = {b['label']: b for b in ref['per_mass_bin']}
    weights = ref['frozen_family_weights'][field]
    allowed = set(labels) if labels is not None else set(weights)
    good = [k for k in weights if k in allowed and measurements.get(k, {}).get(field, {}).get('status') == 'ok']
    covered = sum(weights[k] for k in good)
    result = dict(labels=good, covered_original_weight=covered, complete_mass_support=len(good) == len(weights),
                  cut=None, matched_fixed_cut=None, missing_labels=[k for k in weights if k not in good])
    if covered > 0:
        result['cut'] = sum(weights[k]*measurements[k][field]['cut'] for k in good)/covered
        result['matched_fixed_cut'] = sum(weights[k]*bins[k][field]['raw'] for k in good)/covered
    return result


def radius_for_bin(ref, measured, scheme, label, field):
    """Return a cut and scope; no implicit fallback between radius policies."""
    if scheme == 'global_fixed':
        return ref['global_fixed'][field]
    if scheme == 'per_mass_bin':
        return next(b[field]['raw'] for b in ref['per_mass_bin'] if b['label'] == label)
    if scheme == 'per_mass_bin_recomputed':
        return measured['bins'][label][field]['cut']
    if scheme == 'global_recomputed':
        return measured['global'][field]['cut']
    raise ValueError(f'Unknown truncation scheme {scheme}')


def shell_fraction(edges, cut):
    """Fraction of shell volume inside cut, for shell-constant diagnostics.

    Fixed cuts give exactly zero or one: their edges were stored explicitly.
    Recomputed cuts can split one shell; that approximation is labelled in
    every prepared view and does not destroy the underlying uncut data.
    """
    edges = np.asarray(edges)
    if cut is None or not 0 < cut <= edges[-1]:
        raise ValueError('Unavailable or out-of-domain radius')
    return (np.minimum(edges[1:], cut)**3-np.minimum(edges[:-1], cut)**3)/(edges[1:]**3-edges[:-1]**3)
