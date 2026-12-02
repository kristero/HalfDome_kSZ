"""Post-processing rules adopted 2026-11-16/18 (schema 3). None of them changes the particle pass.

Every rule works on saved per-halo profiles (fitting_inputs.hdf5) or on linear sums of them, so it can be
re-run, changed or compared without rereading particles.

Notation (one output; x = r/R200c; storage shells j on 'edges' (101); fit shells k on 'fit_edges' (35)):
  p_hj        per-halo shell value of dataset d: P/a2ii = P_e/P200, E/a2ii = n_e mu_XGP/(rho_crit f_b) (halo-assigned gas)
  c_hk        per-halo particle count of halo-assigned gas in fit shell k (counts/a2ii, volume-exact coarsening)
  V_j         4 pi/3 (x_{j+1}^3 - x_j^3)
  g           one of the 64 production spatial blocks (catalogue 'block', 4^3 cubes of box/4)
  sub-bin i   0.05-dex M200c bin [12.5 + 0.05 i, 12.5 + 0.05 (i+1)), production edge rule lo-1e-10 <= log M < hi-1e-10

1. Adaptive merged top bin (F2 'adaptive_merged', adopted 2026-11-18; tests/F2_bins_weights, G1_merged_bins_2halo):
   starting at the production edge (12.7 + 0.2 n) above the most massive halo, each bin takes the narrowest width
   in 0.2, 0.4, ..., 1.0 dex whose 64-block jackknife relative error of the unit-weight stack is < 1 % for BOTH
   P/a2ii and E/a2ii in the tSZ band [0.5185, 1.0) AND over the fit range [x_in, cut).
     stack F_j = sum_{h in bin} p_hj / N ; node = sum log10 M_h / N (unit weights)
     band mean F_band = sum_{j in band, trusted} V_j F_j / sum V_j
     jackknife theta_g = (S_tot - S_g)/(N_tot - N_g) over the G blocks holding haloes of the bin (and not all of them),
       se^2 = (G-1)/G sum_g (theta_g - mean theta)^2 ; relative error = se / F_band
     x_in = first trusted fit edge of the criterion mask; criterion mask 'F2_strict_S400' (F2 trusted_mask): bins with
       upper edge <= 10^13.5 use the S400 stack rule (lo >= max(0.04, largest 4 eps median of the overlapped 0.2-dex
       bins) and >= 400 stacked particles); other bins require every halo to pass c >= 20, lo >= 2h, lo >= 4 eps,
       lo >= 0.04; cut = shared frozen z=0 B32 radius per field (P 1.4292, E 1.4348 R200c).
2. Inner edge, Braspenning et al. 2024 (B24, adopted 2026-11-16, replaces the provisional 95 % rule for now):
   first trusted fit shell = innermost k >= 1 such that every fit shell k..kc has at most 16 % of the stack's haloes
   with an empty shell (c_hk < 0.5); kc = last fit shell inside the cut (F4 f4_analyse / G1 g1_lib definition).
3. B32 crossing rule: FIRST downward crossing of host-bound/all through 0.32 outside 0.3 R200c (truncation.measure,
   rule='first'; D1 2026-11-12, T9).

Options added by BB R1_postprocessing_weights_median_scatter (2026-11-25; config 'stacking' and 'scatter_covariance';
section "Stacking statistics and scatter" below). Every default reproduces the archived baseline (unit weights, mean):
4. Mass-flattening inclusion weights (user 2026-11-24 definition; 2026-11-25 "put the weights in the runner"; S2/S2c).
5. Median stacks and errors (user 2026-11-25 "add median stacks as a post-processing option"; Q1 part b).
6. Scatter/covariance product per (M, z) bin following Lau et al. 2025 (ApJ 980, 122, Sec. II.4 eq. 26-29; Q1 part a).
These functions are deliberately NOT in physics.py: physics.py is hashed into the extraction identity
(pipeline.identity), postrules.py is not, so none of these options changes any extraction identity.

BB S5_schema5 (2026-11-25; user "Add per-shell sum w^2 (Recommended)"):
7. Particle-noise correction of the Lau+25 covariance from the schema-5 per-halo noise sums S2 (noise_covariance,
   rebin_noise_var; lau_covariance(noise_var=...)). The uncorrected covariance stays unchanged next to it.
8. mass_flat_hist on small subsets (BB RUNc_check recommendation): a subset (training/held-out fold, leave-one-fold-out
   stack, jackknife replicate) with fewer than unit_below haloes of a bin that itself has >= unit_below haloes takes the
   bin's own weights restricted to the subset (mass_flat.small_subset 'parent', default) instead of falling back to unit
   weights ('unit', the R1 behaviour), so the held-out truth and the fitted stack use the same weighting.

BB C1_lau_covariance_fix (2026-11-26; BB S5_schema5c_check must-fix: the S5 C_intrinsic had negative eigenvalues and
same-shell |corr_intrinsic| up to 2.1 on real data):
9. Same-shell P-n_e particle-noise covariance subtracted (cross_noise_var, stored-sum approximation
   S_ye ~ (S1_y / S1_e) S2_e), PSD guard (psd_repair: eigenvalue clipping at a small floor, then rescaling to the
   intrinsic diagonal, flagged with the clipped fraction), and a minimum halo count per dimension (else 'covariance not
   determined': only the diagonal sigma_intrinsic). lau_covariance docstring: which product to use for Lau eq. 29 draws.
"""
import warnings

import numpy as np

import physics as P

GRID0, STEP, N_SUB = 12.5, 0.05, 70
SUBBIN_EDGES = np.round(GRID0 + STEP*np.arange(N_SUB + 1), 10)
BIN_EDGES = np.round(np.arange(12.5, 15.51, 0.2), 10)          # 15 closed 0.2-dex bins 12.5-15.5 (eps4 medians)
I127 = 4                                                         # grid index of 12.7, the lowest fitted edge
TSZ = (0.5185, 1.0)
BANDS = ('inner', 'middle', 'outer', 'full')
MERGED_STEPS = (4, 8, 12, 16, 20)                                # 0.2 ... 1.0 dex in 0.05-dex steps


def ge(i):
    return round(GRID0 + STEP*i, 4)


def gi(logm):
    return int(round((logm - GRID0)/STEP))


def subbin_index(logm):
    """0..69 or -1 (outside 12.5-16.0)."""
    i = np.searchsorted(SUBBIN_EDGES - 1e-10, np.atleast_1d(np.asarray(logm, float)), side='right') - 1
    return np.where((i < 0) | (i >= N_SUB), -1, i)


def bin02_index(logm):
    """0..14 closed 0.2-dex bins 12.5-15.5, 15 = open top, -1 below 12.5 (bb_common.bin_index rule)."""
    i = np.searchsorted(BIN_EDGES - 1e-10, np.atleast_1d(np.asarray(logm, float)), side='right') - 1
    i[i < 0] = -1
    i[i >= len(BIN_EDGES) - 1] = len(BIN_EDGES) - 1
    return i


# ----------------------------------------------------------------------------------------------- sums
class Sums:
    """Linear per-block x per-sub-bin sums (the T0/F2 'blocksub' layout) plus resolution summaries.

    n[g, i], slogm[g, i], S1[g, i, d, j] (d = 0 P/a2ii, 1 E/a2ii); res_n[i], res_pass[i, k] (haloes passing all four
    per-halo tests in fit shell k), res_cnt[i, j] (summed counts/a2ii), eps4 per 0.2-dex bin (median of 4 eps/R200c)."""

    def __init__(self, n, slogm, S1, edges, fit_edges, res_n=None, res_pass=None, res_cnt=None, eps4=None,
                 res_empty=None):
        self.n, self.slogm, self.S1 = np.asarray(n, float), np.asarray(slogm, float), np.asarray(S1, float)
        self.edges, self.fit_edges = np.asarray(edges, float), np.asarray(fit_edges, float)
        self.res_n, self.res_pass, self.res_cnt, self.eps4 = res_n, res_pass, res_cnt, eps4
        self.res_empty = res_empty          # (70, 35) haloes with an empty fit shell (c < 0.5), for B24 masks

    def block_sums(self, i0, i1):
        return self.n[:, i0:i1].sum(1), self.slogm[:, i0:i1].sum(1), self.S1[:, i0:i1].sum(1)

    def top_index(self):
        """Grid index of the production edge (12.7 + 0.2 k) above the most massive halo (F2 BS.top_index)."""
        k = int(np.flatnonzero(self.n.sum(0) > 0).max())
        return I127 + int(np.ceil((k + 1 - I127)/4))*4


def build_sums(logm, block, profiles, edges, fit_edges, counts=None, smoothing35=None, eps=None, cfg=None,
               n_blocks=64, sums=None):
    """Accumulate one block of haloes into Sums (create it when sums is None). profiles: (n, 2, nb) P/a2ii, E/a2ii.
    counts (n, nb) counts/a2ii, smoothing35 (n, 35), eps (n,) eps/R200c feed the F2 resolution summaries."""
    edges, fit_edges = np.asarray(edges), np.asarray(fit_edges)
    nb, nk = len(edges) - 1, len(fit_edges) - 1
    if sums is None:
        sums = Sums(np.zeros((n_blocks, N_SUB)), np.zeros((n_blocks, N_SUB)), np.zeros((n_blocks, N_SUB, 2, nb)),
                    edges, fit_edges, np.zeros(N_SUB), np.zeros((N_SUB, nk)), np.zeros((N_SUB, nb)), None,
                    np.zeros((N_SUB, nk)))
        sums._eps_lists = {b: [] for b in range(len(BIN_EDGES))}
    i = subbin_index(logm)
    ok = i >= 0
    code = np.asarray(block)[ok]*N_SUB + i[ok]
    size = n_blocks*N_SUB
    sums.n += np.bincount(code, minlength=size).reshape(n_blocks, N_SUB)
    sums.slogm += np.bincount(code, weights=np.asarray(logm)[ok], minlength=size).reshape(n_blocks, N_SUB)
    pr = np.asarray(profiles)[ok]
    for d in range(2):
        for j in range(nb):
            sums.S1[:, :, d, j] += np.bincount(code, weights=pr[:, d, j], minlength=size).reshape(n_blocks, N_SUB)
    if counts is not None:
        c = np.asarray(counts)[ok]
        ii = i[ok]
        sums.res_n += np.bincount(ii, minlength=N_SUB)
        for j in range(nb):
            sums.res_cnt[:, j] += np.bincount(ii, weights=c[:, j], minlength=N_SUB)
        c35 = P.rebin_density(c/P.volume(edges), edges, fit_edges)*P.volume(fit_edges)
        lo35 = fit_edges[:-1]
        with np.errstate(invalid='ignore'):
            t2 = lo35[None, :] >= cfg['hsml_factor']*np.asarray(smoothing35)[ok]
        e = np.asarray(eps)[ok]
        allf = ((c35 >= cfg['strict_particle_min']) & t2 & (lo35[None, :] >= cfg['softening_factor']*e[:, None])
                & (lo35[None, :] >= cfg['x_min']))
        for k in range(nk):
            sums.res_pass[:, k] += np.bincount(ii, weights=allf[:, k].astype(float), minlength=N_SUB)
            sums.res_empty[:, k] += np.bincount(ii, weights=(c35[:, k] < 0.5).astype(float), minlength=N_SUB)
        b02 = bin02_index(np.asarray(logm)[ok])
        for b in np.unique(b02[(b02 >= 0) & (b02 < len(BIN_EDGES) - 1)]):
            sums._eps_lists[int(b)].append(cfg['softening_factor']*e[b02 == b])
    return sums


def finish_sums(sums):
    """Turn the collected eps lists into the per-0.2-dex-bin medians of 4 eps/R200c (T0 resolution/eps4_median)."""
    lists = getattr(sums, '_eps_lists', None)
    if lists is not None:
        sums.eps4 = np.array([float(np.median(np.concatenate(lists[b]))) if lists.get(b) else np.nan
                              for b in range(len(BIN_EDGES))])
        del sums._eps_lists
    return sums


# ----------------------------------------------------------------------------------------------- masks and bands
def mask_F2(sums, i0, i1, cfg):
    """35-shell trusted mask of the union of sub-bins [i0, i1) used by the merging criterion (F2 trusted_mask)."""
    lo, hi = ge(i0), ge(i1)
    fe = sums.fit_edges
    if hi <= cfg['lowmass_log10_upper'] + 1e-9:
        bins = [b for b in range(len(BIN_EDGES) - 1) if BIN_EDGES[b] < hi - 1e-9 and BIN_EDGES[b + 1] > lo + 1e-9]
        eps4 = max(float(sums.eps4[b]) for b in bins)
        inner = max(cfg['x_min'], eps4)
        cnt = sums.res_cnt[i0:i1].sum(0)
        c35 = P.rebin_density(cnt/P.volume(sums.edges), sums.edges, fe)*P.volume(fe)
        return (fe[:-1] >= inner) & (c35 >= cfg['lowmass_stack_particles']), 'S400'
    ps = sums.res_pass[i0:i1].sum(0)
    n = sums.res_n[i0:i1].sum()
    return ((ps >= n) if n else np.zeros(len(fe) - 1, bool)), 'strict'


def storage_fit_map(edges, fit_edges):
    return np.searchsorted(fit_edges, np.asarray(edges)[:-1] + 1e-12, side='right') - 1


def band_matrix(edges, fit_edges, mask35, cut):
    """Unnormalised storage-shell volume weights of the bands inner/middle(tSZ)/outer/full (F2 band_matrix)."""
    V = P.volume(edges)
    k = storage_fit_map(edges, fit_edges)
    trusted = np.zeros(len(V), bool)
    ok = k < len(fit_edges) - 1
    trusted[ok] = mask35[k[ok]]
    lo, hi = np.asarray(edges)[:-1], np.asarray(edges)[1:]
    tol = 1e-6
    sel = dict(inner=trusted & (hi <= TSZ[0] + 1e-4), middle=trusted & (lo >= TSZ[0] - 1e-4) & (hi <= TSZ[1] + tol),
               outer=trusted & (lo >= 1 - tol) & (hi <= cut + tol), full=trusted & (hi <= cut + tol))
    inner_edge = float(np.asarray(fit_edges)[:-1][mask35][0]) if mask35.any() else np.nan
    return np.array([np.where(sel[b], V, 0.) for b in BANDS]), inner_edge


def jk_rel(N, Sb):
    """Relative 64-block jackknife error of band sums Sb (G, nb) with halo counts N (G,) (F2 jk_rel)."""
    Nt, St = N.sum(), Sb.sum(0)
    keep = (N > 0) & (Nt - N > 0)
    G = int(keep.sum())
    out = np.full(Sb.shape[1], np.nan)
    if G < 2:
        return out, G
    th = (St[None, :] - Sb[keep])/(Nt - N[keep])[:, None]
    se = np.sqrt((G - 1)/G*np.sum((th - th.mean(0))**2, axis=0))
    with np.errstate(invalid='ignore', divide='ignore'):
        out = se/(St/Nt)
    return out, G


def bin_errors(sums, i0, i1, cuts, cfg, mask_rule='F2_strict_S400', b24_masks=None):
    N, Lm, S = sums.block_sums(i0, i1)
    Nt = N.sum()
    rec = dict(lo=ge(i0), hi=ge(i1), width=round(STEP*(i1 - i0), 4), n=int(Nt),
               node=float(Lm.sum()/Nt) if Nt else None, n_blocks=int((N > 0).sum()))
    if Nt == 0:
        return rec
    for d, ds in enumerate(('P/a2ii', 'E/a2ii')):
        if mask_rule == 'F2_strict_S400':
            mask, rule = mask_F2(sums, i0, i1, cfg)
        elif mask_rule == 'B24':
            mask, rule = b24_masks(i0, i1, d), 'B24'
        else:
            raise ValueError(mask_rule)
        Wm, inner = band_matrix(sums.edges, sums.fit_edges, mask, cuts[d])
        rel, G = jk_rel(N, S[:, d] @ Wm.T)
        rec['mask_rule'] = rule
        rec[ds] = dict(rel=dict(zip(BANDS, rel.tolist())), groups=G, inner_edge=inner)
    return rec


def passes(rec, bands=('middle', 'full'), target=0.01):
    try:
        return bool(all(rec[ds]['rel'][b] < target for ds in ('P/a2ii', 'E/a2ii') for b in bands))
    except (KeyError, TypeError):
        return False


def adaptive_bins(sums, cuts, cfg, steps=MERGED_STEPS, bands=('middle', 'full'), target=0.01,
                  mask_rule='F2_strict_S400', b24_masks=None):
    """F2 'adaptive_merged' from the top edge down to 12.7 (tests/F2_bins_weights/code/f2_analyse.py:adaptive)."""
    bins, i1 = [], sums.top_index()
    while i1 - 4 >= I127:
        tried, chosen = [], None
        for s in steps:
            i0 = i1 - s
            if i0 < I127:
                break
            r = bin_errors(sums, i0, i1, cuts, cfg, mask_rule, b24_masks)
            ok = bool(r['n']) and passes(r, bands, target)
            tried.append(dict(width=r['width'], n=r['n'], passes=ok))
            if ok:
                chosen = i0
                break
        if chosen is None:
            chosen = max(i1 - steps[-1], I127)
        i0 = chosen
        if i0 - I127 < 4 and i0 > I127:
            i0 = I127
        r = bin_errors(sums, i0, i1, cuts, cfg, mask_rule, b24_masks)
        r['status'] = 'pass' if passes(r, bands, target) else 'not_reached'
        r['criterion_bands'] = list(bands)
        r['tried'] = tried
        bins.append(r)
        i1 = i0
    return bins


def binning_summary(bins):
    """F2 'recommended_binning'-style summary: ascending edges, top bin, pass flags."""
    asc = sorted(bins, key=lambda r: r['lo'])
    top = asc[-1]
    return dict(bin_edges_log10M=[r['lo'] for r in asc] + [top['hi']], top_bin=[top['lo'], top['hi']],
                top_bin_width_dex=round(top['hi'] - top['lo'], 4), top_bin_n=top['n'],
                top_bin_node=top['node'], all_bins_pass=all(r['status'] == 'pass' for r in asc),
                top_bin_rel_err_pct={ds: {b: 100*top[ds]['rel'][b] for b in BANDS} for ds in ('P/a2ii', 'E/a2ii')
                                     if ds in top})


# ----------------------------------------------------------------------------------------------- inner edge (B24)
def first_edge(mask, kc, kmin=1):
    """Innermost k >= kmin such that every shell k..kc passes; None if shell kc fails (F4 f4_lib.first_edge)."""
    m = np.asarray(mask, bool)
    if kc is None or kc < 0 or not m[kc]:
        return None
    k = kc
    while k - 1 >= kmin and m[k - 1]:
        k -= 1
    return k


def last_shell_inside(grid, cut, tol=1e-6):
    """Index of the last shell of `grid` whose outer edge is <= cut."""
    inside = np.flatnonzero(np.asarray(grid)[1:] <= cut + tol)
    return int(inside[-1]) if len(inside) else None


def empty_fraction(counts_storage, edges, grid, empty_below=0.5):
    """Fraction of haloes with an empty grid shell; counts_storage (n, nb) per-halo counts on the storage edges."""
    c = P.rebin_density(np.asarray(counts_storage)/P.volume(edges), edges, grid)*P.volume(grid)
    return np.mean(c < empty_below, axis=0)


def b24_edge(counts_storage, edges, grid, cut, max_empty=0.16, empty_below=0.5, kmin=1):
    """B24 inner edge on `grid` (35 fit shells, or G1's gcut grid) for a stack's haloes. Returns dict."""
    frac = empty_fraction(counts_storage, edges, grid, empty_below)
    kc = last_shell_inside(grid, cut)
    k = first_edge(frac <= max_empty + 1e-12, kc, kmin)
    return dict(k=k, edge=None if k is None else float(np.asarray(grid)[k]), kc=kc, empty_fraction=frac.tolist(),
                rule=f'<= {max_empty:.2f} of haloes empty (< {empty_below} particles) in every shell from the edge to '
                     f'the last shell inside the cut (Braspenning+24 Sec. 4)')


def b24_mask_from_sums(sums, i0, i1, cut, max_empty=0.16, kmin=1):
    """B24 mask on the 35 fit shells for the union of sub-bins [i0, i1), from the per-sub-bin empty counts."""
    n = sums.res_n[i0:i1].sum()
    m = np.zeros(len(sums.fit_edges) - 1, bool)
    if not n:
        return m
    frac = sums.res_empty[i0:i1].sum(0)/n
    kc = last_shell_inside(sums.fit_edges, cut)
    k = first_edge(frac <= max_empty + 1e-12, kc, kmin)
    if k is not None:
        m[k:kc + 1] = True
    return m


def b24_mask(counts_storage, edges, grid, cut, **kw):
    """Boolean mask on `grid`: shells from the B24 edge up to the last shell inside the cut."""
    r = b24_edge(counts_storage, edges, grid, cut, **kw)
    m = np.zeros(len(grid) - 1, bool)
    if r['k'] is not None:
        m[r['k']:r['kc'] + 1] = True
    return m, r


# ----------------------------------------------------------------------------------------------- stacking statistics and scatter
# BB R1_postprocessing_weights_median_scatter, 2026-11-25. Symbols used in this section (one stacking bin [lo, hi) in
# x = log10(M200c/Msun), production membership lo - 1e-10 <= x < hi - 1e-10):
#   x_h      log10 M200c of halo h of the bin, h = 1..N
#   c_h      multiplicity of halo h: 1 for the sample itself, 0 for a jackknife-deleted halo, the bootstrap count in a draw
#   v_hk     per-halo normalised shell value (P/a2ii = P_e/P200 or E/a2ii = n_e mu_XGP/(rho_crit f_b)) in shell k
#   w_h      stacking weight of halo h (unit: w_h = 1; mass_flat_hist: definition below)
#   u_h      = c_h w_h, the total weight of halo h in one estimate; U = sum_h u_h
#   N_eff    Kish effective number of haloes (sum_h u_h)^2 / sum_h u_h^2 (= N for unit weights and c_h = 1)
STACKING_DEFAULTS = dict(statistic='mean', weights='unit',
                         mass_flat=dict(sub_dex=0.025, min_group=10, unit_below=20, small_subset='parent'),
                         products=dict(enabled=True, n_boot=100, seed=20261125, grids=['fit', 'storage']))
COVARIANCE_DEFAULTS = dict(enabled=True, fields=['P', 'E'], shells='b24_global_fixed', mass_trend=['kllr', 'bin_mean'],
                           kllr_width_dex=0.2, kllr_node_step_dex=0.01, weights='unit', empty_rule='complete_case',
                           max_excluded_fraction=None, noise_correction=True,
                           # BB C1_lau_covariance_fix (2026-11-26), section (7) below
                           noise_cross_term=True, min_haloes_per_dimension=3.0, psd_floor_relative=1e-6)
STATISTICS = ('mean', 'median', 'median_nonzero')
WEIGHTS = ('unit', 'mass_flat_hist')


def stacking_options(cfg):
    """cfg['stacking'] merged onto STACKING_DEFAULTS (missing block = archived baseline: unit weights, mean)."""
    given = dict(cfg.get('stacking') or {})
    out = dict(STACKING_DEFAULTS, **{k: v for k, v in given.items() if k not in ('mass_flat', 'products') and not k.startswith('_')})
    out['mass_flat'] = dict(STACKING_DEFAULTS['mass_flat'], **(given.get('mass_flat') or {}))
    out['products'] = dict(STACKING_DEFAULTS['products'], **(given.get('products') or {}))
    if out['statistic'] not in STATISTICS:
        raise ValueError(f"stacking.statistic must be one of {STATISTICS}")
    if out['weights'] not in WEIGHTS:
        raise ValueError(f"stacking.weights must be one of {WEIGHTS}")
    m = out['mass_flat']
    if not (m['sub_dex'] > 0 and m['min_group'] >= 1 and m['unit_below'] >= 0):
        raise ValueError('stacking.mass_flat needs sub_dex > 0, min_group >= 1, unit_below >= 0')
    if m['small_subset'] not in ('parent', 'unit'):
        raise ValueError("stacking.mass_flat.small_subset must be 'parent' or 'unit'")
    if int(out['products']['n_boot']) < 0:
        raise ValueError('stacking.products.n_boot must be >= 0')
    return out


def covariance_options(cfg):
    given = dict(cfg.get('scatter_covariance') or {})
    out = dict(COVARIANCE_DEFAULTS, **{k: v for k, v in given.items() if not k.startswith('_')})
    if not set(out['mass_trend']) <= {'kllr', 'bin_mean'} or not out['mass_trend']:
        raise ValueError("scatter_covariance.mass_trend: non-empty subset of ['kllr', 'bin_mean']")
    if out['weights'] not in ('unit', 'stacking') or out['empty_rule'] != 'complete_case':
        raise ValueError("scatter_covariance.weights unit|stacking; empty_rule complete_case")
    if not set(out['fields']) <= {'P', 'E'} or not out['fields']:
        raise ValueError("scatter_covariance.fields: non-empty subset of ['P', 'E']")
    if out['shells'] != 'b24_global_fixed' and not (isinstance(out['shells'], (list, tuple)) and len(out['shells']) == 2):
        raise ValueError("scatter_covariance.shells: 'b24_global_fixed' or [x_low, x_high] in R200c")
    if not (out['kllr_width_dex'] > 0 and out['kllr_node_step_dex'] > 0):
        raise ValueError('scatter_covariance kernel width and node step must be > 0')
    if out['max_excluded_fraction'] is not None and not 0 <= out['max_excluded_fraction'] < 1:
        raise ValueError('scatter_covariance.max_excluded_fraction: null or in [0, 1)')
    if not isinstance(out['noise_correction'], bool):
        raise ValueError('scatter_covariance.noise_correction must be true or false')
    if not isinstance(out['noise_cross_term'], bool):
        raise ValueError('scatter_covariance.noise_cross_term must be true or false')
    m = out['min_haloes_per_dimension']
    if isinstance(m, bool) or not isinstance(m, (int, float)) or not m >= 1:
        raise ValueError('scatter_covariance.min_haloes_per_dimension must be a number >= 1')
    f = out['psd_floor_relative']
    if isinstance(f, bool) or not isinstance(f, (int, float)) or not 0 < f < 1:
        raise ValueError('scatter_covariance.psd_floor_relative must be in (0, 1)')
    return out


# ---- (4) mass-flattening inclusion weights
def flat_sub_edges(lo, h_top, sub):
    """Sub-bin edges lo, lo + sub, ..., ending exactly at h_top; a top sliver narrower than sub/2 joins its neighbour."""
    n = max(1, int(np.ceil((h_top - lo)/sub - 1e-9)))
    e = lo + sub*np.arange(n + 1)
    e[-1] = h_top
    if n > 1 and e[-1] - e[-2] < 0.5*sub:
        e = np.r_[e[:-2], h_top]
    return e


def flat_groups(counts, min_group):
    """Group id per sub-bin (ids increase with mass): adjacent sub-bins merged from the TOP until each group holds
    >= min_group haloes; an unclosed bottom remainder joins the group above; fewer than 2 min_group haloes = one group."""
    k = len(counts)
    gid = np.empty(k, int)
    if counts.sum() < 2*min_group:
        gid[:] = 0
        return gid
    g, acc = 0, 0.0
    for j in range(k - 1, -1, -1):
        gid[j] = g
        acc += counts[j]
        if acc >= min_group:
            g += 1
            acc = 0.0
    if gid[0] == g and g > 0:
        gid[gid == g] = g - 1
    return gid.max() - gid


def mass_flat_weights(logm, lo, hi, mult=None, sub_dex=0.025, min_group=10, unit_below=20):
    """Mass-flattening inclusion weights of the haloes of ONE stacking bin (user 2026-11-24: 'larger weight for the high
    mass haloes to even out' a non-uniform mass distribution; BB S2 histogram estimator, checked by S2c).

    w_h proportional to 1/n(x_h), n = local number density of haloes per dex in x = log10 M200c, so that the weighted
    haloes are uniform in x over [lo, h_T], h_T = min(hi, max_{h: c_h > 0} x_h) (no weight for an empty mass range):
      sub-bins of width sub_dex from lo (flat_sub_edges), grouped by flat_groups (>= min_group haloes per group);
      n_g = sum_{h in g} c_h, D_g = summed width of group g [dex]:   w_h = (D_g / n_g) N / (h_T - lo),  N = sum_h c_h,
      renormalised so that sum_h c_h w_h = N.  Then sum_{h in g} c_h w_h = N D_g / (h_T - lo): uniform at group resolution.
    Bins with N < unit_below haloes (default 20 = 2 min_group, as S2) keep unit weights. No cap (a cap would undo the
    definition). Returns (w, info) with w for every row (rows with c_h = 0 get a weight that is never used)."""
    x = np.asarray(logm, float)
    c = np.ones(len(x)) if mult is None else np.asarray(mult, float)
    n_tot = float(c.sum())
    if n_tot <= 0:
        raise ValueError('mass_flat_weights needs at least one halo')
    h_top = float(min(hi, x[c > 0].max()))
    span = h_top - lo
    if n_tot < unit_below or not span > 0:
        w = np.ones(len(x))
        return w, dict(h_T=h_top, n_sub=1, n_groups=1, unit=True, n_eff=neff(w, c))
    e = flat_sub_edges(lo, h_top, sub_dex)
    k = np.clip(np.searchsorted(e, x, side='right') - 1, 0, len(e) - 2)
    cnt = np.bincount(k, weights=c, minlength=len(e) - 1)
    gid = flat_groups(cnt, min_group)
    ng = np.bincount(gid, weights=cnt)
    dg = np.bincount(gid, weights=np.diff(e))
    g = gid[k]
    with np.errstate(divide='ignore', invalid='ignore'):
        w = np.where(ng[g] > 0, dg[g]/ng[g], 0.0)*n_tot/span
    w = w*n_tot/float((c*w).sum())
    return w, dict(h_T=h_top, n_sub=len(e) - 1, n_groups=int(gid.max() + 1), unit=False, n_eff=neff(w, c))


def neff(w, mult=None):
    """Kish effective sample size (sum u)^2 / sum u^2 with u = c w."""
    u = np.asarray(w, float)*(1.0 if mult is None else np.asarray(mult, float))
    return float(u.sum()**2/(u*u).sum()) if (u*u).sum() > 0 else 0.0


def bin_weights(opts, logm, lo, hi, base=None, mult=None, parent=None):
    """Stacking weights w_h of the haloes of one bin. 'unit' returns the catalogue weights `base` unchanged (archived
    baseline, bitwise) or ones; 'mass_flat_hist' recomputes mass_flat_weights on exactly these haloes (and multiplicities),
    so a fold, a jackknife replicate or a bootstrap draw gets its own flattening.

    Small subsets (BB S5_schema5, RUNc recommendation): `parent` = the full bin's mass_flat_hist weights of the SAME rows.
    If the subset holds fewer than mass_flat.unit_below haloes (sum of multiplicities N_s < unit_below), recomputing would
    return unit weights while the full bin (N >= unit_below) is flattened, so a held-out truth or a training stack would
    use a different weighting than the fitted stack. With mass_flat.small_subset = 'parent' (default) such a subset takes
    w_h = parent_h N_s / sum_h c_h parent_h (the bin's own weights restricted to the subset, renormalised to sum c w = N_s);
    'unit' keeps the R1 behaviour (unit weights). Subsets with N_s >= unit_below are recomputed as before."""
    n = len(np.asarray(logm))
    if opts['weights'] == 'unit':
        return np.ones(n) if base is None else np.asarray(base, float)
    if base is not None and not np.all(np.asarray(base) == 1):
        raise ValueError('mass_flat_hist weights are defined on unit catalogue weights')
    m = opts['mass_flat']
    c = np.ones(n) if mult is None else np.asarray(mult, float)
    if parent is not None and m.get('small_subset', 'parent') == 'parent' and c.sum() < m['unit_below']:
        p = np.asarray(parent, float)
        if len(p) != n:
            raise ValueError('parent weights must belong to the same rows as the subset')
        total = float((c*p).sum())
        if total > 0:
            return p*c.sum()/total
    return mass_flat_weights(logm, lo, hi, mult, m['sub_dex'], m['min_group'], m['unit_below'])[0]


# ---- (5) weighted mean, median and quantiles of per-halo profiles
def sort_columns(values):
    """Column-wise sort once (ties keep row order); reused by every jackknife/bootstrap estimate."""
    v = np.asarray(values, float)
    order = np.argsort(v, axis=0, kind='stable')
    return order, np.take_along_axis(v, order, axis=0)


def weighted_quantiles(sorted_values, order, u, quantiles=(0.16, 0.84), nonzero=False):
    """Weighted median and quantiles of every column from presorted values.

    Column values sorted v_(1) <= ... <= v_(n) with weights u_(i) >= 0 (zero-weight rows ignored), U = sum u,
    C_i = sum_{j <= i} u_(j):
      median = (v_(a) + v_(b)) / 2,  a = min{i: C_i >= U/2},  b = min{i: C_i > U/2}
               (unit weights: the ordinary sample median, mean of the two middle values for even n);
      quantile q = v_(i), i = min{i: C_i >= q U}  (inverted empirical CDF; unit weights = numpy 'inverted_cdf').
    nonzero=True drops rows whose value is <= 0 in that column (median over haloes with a positive shell value).
    Columns with U = 0 give NaN."""
    W = np.asarray(u, float)[order]
    if nonzero:
        W = W*(sorted_values > 0)
    C = np.cumsum(W, axis=0)
    U = C[-1]
    cols = np.arange(sorted_values.shape[1])
    a = np.argmax(C >= U/2, axis=0)
    b = np.argmax(C > U/2, axis=0)
    med = 0.5*(sorted_values[a, cols] + sorted_values[b, cols])
    qs = [sorted_values[np.argmax(C >= q*U, axis=0), cols] for q in quantiles]
    empty = ~(U > 0)
    for arr in [med] + qs:
        arr[empty] = np.nan
    return med, qs


def stack_estimates(values, u, presorted=None):
    """All stack statistics of one estimate (weights u = c w): mean, median (zeros included), median over positive
    values, 16/84 % weighted quantiles (halo-to-halo band), zero fraction (weighted share of v <= 0) and the relative
    weighted standard deviation sd/mean. values (n, m) -> dict of (m,) arrays."""
    v = np.asarray(values, float)
    u = np.asarray(u, float)
    order, vs = presorted if presorted is not None else sort_columns(v)
    U = u.sum()
    mean = (u @ v)/U
    med, (q16, q84) = weighted_quantiles(vs, order, u)
    medz, _ = weighted_quantiles(vs, order, u, quantiles=(), nonzero=True)
    sd = np.sqrt(np.maximum((u @ (v - mean)**2)/U, 0.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        sd_rel = np.where(mean > 0, sd/mean, np.nan)
    return dict(mean=mean, median=med, median_nonzero=medz, q16=q16, q84=q84, zero_fraction=(u @ (v <= 0))/U,
                sd_rel=sd_rel)


def stack_target(values, w, statistic):
    """The stack a fit uses: weighted mean (np.average, the archived baseline), median or median over positive values."""
    v = np.asarray(values, float)
    if statistic == 'mean':
        return np.average(v, weights=w, axis=0)
    order, vs = sort_columns(v)
    return weighted_quantiles(vs, order, w, quantiles=(), nonzero=(statistic == 'median_nonzero'))[0]


ERROR_KEYS = ('mean', 'median', 'median_nonzero')


def stack_with_errors(values, logm, lo, hi, block, opts, kind, n_boot=0, rng=None):
    """Stack statistics with 64-block jackknife and halo-bootstrap errors; weights recomputed in every replicate
    (a jackknife replicate with fewer than mass_flat.unit_below haloes keeps the bin's weights: bin_weights, small_subset).

    kind: 'unit' or 'mass_flat_hist' (opts = stacking_options). Jackknife: for every spatial block g that holds haloes
    of the bin (and not all of them), delete it (c_h = 0 for h in g), recompute the weights and the estimate theta_g;
      se_JK = sqrt((G-1)/G sum_g (theta_g - mean_g theta_g)^2).
    Bootstrap: n_boot draws of N haloes with replacement (c_h = multinomial counts), weights recomputed per draw;
      se_boot = standard deviation of the draws (ddof 1); 16/84 % percentiles of the draws are also returned.
    Returns dict(full=..., jk_se={key: (m,)}, n_blocks=G, boot_se=..., boot_q16=..., boot_q84=..., n_eff, node)."""
    v = np.asarray(values, float)
    x = np.asarray(logm, float)
    n = len(x)
    o = dict(opts, weights=kind)
    pre = sort_columns(v)

    ones = np.ones(n)
    w0 = bin_weights(o, x, lo, hi, mult=ones)

    def weights(mult):
        # a replicate below unit_below haloes keeps the full bin's weights (small_subset 'parent'; bootstrap draws keep N)
        return bin_weights(o, x, lo, hi, mult=mult, parent=w0)*mult

    u0 = weights(ones)
    full = stack_estimates(v, u0, pre)
    out = dict(full=full, n=n, n_eff=neff(u0), node=float(u0 @ x/u0.sum()), jk_se={}, boot_se={}, boot_q16={},
               boot_q84={}, n_blocks=0, n_boot=0)
    blocks = np.asarray(block)
    present = np.unique(blocks)
    reps = []
    if len(present) >= 2:
        for g in present:
            mult = (blocks != g).astype(float)
            reps.append(stack_estimates(v, weights(mult), pre))
    out['n_blocks'] = len(reps)
    for key in ERROR_KEYS:
        if reps:
            th = np.array([r[key] for r in reps])
            G = len(reps)
            with np.errstate(invalid='ignore'):
                out['jk_se'][key] = np.sqrt((G - 1)/G*np.sum((th - th.mean(0))**2, axis=0))
        else:
            out['jk_se'][key] = np.full(v.shape[1], np.nan)
    if n_boot and n >= 2:
        rng = np.random.default_rng(0) if rng is None else rng
        draws = {key: np.empty((n_boot, v.shape[1])) for key in ERROR_KEYS}
        for b in range(n_boot):
            mult = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            est = stack_estimates(v, weights(mult), pre)
            for key in ERROR_KEYS:
                draws[key][b] = est[key]
        for key in ERROR_KEYS:
            with np.errstate(invalid='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)        # all-NaN columns (no positive value) stay NaN
                out['boot_se'][key] = np.nanstd(draws[key], axis=0, ddof=1)
                q = np.nanpercentile(draws[key], [16, 84], axis=0)
            out['boot_q16'][key], out['boot_q84'][key] = q[0], q[1]
        out['n_boot'] = n_boot
    return out


# ---- (6) scatter/covariance per (M, z) bin, Lau et al. 2025 eq. 26-29
def kllr_trend(u, Y, w=None, width=0.2, step=0.01, exact=False):
    """Kernel-localised linear regression (KLLR; Farahi, Anbajagane & Evrard 2022; used by Lau+25 Sec. II.4 for the mass
    trend of each radial bin) of every column of Y on u = log10 M200c.

    At a node t: kernel K_h(t) = w_h exp(-(u_h - t)^2 / (2 width^2)); weighted least squares of y_h = a + b (u_h - t);
      b(t) = cov_K(u, y) / var_K(u) (0 if var_K(u) = 0), a(t) = <y>_K + b(t) (t - <u>_K): trend(t) = a(t), slope b(t).
    Nodes t_j: equally spaced over [min u, max u] with spacing <= step (at least 2); the trend at u_h is the linear
    interpolation of a(t_j) between nodes (exact=True evaluates a(t) at every u_h directly, O(n^2), for tests).
    Returns trend (n, p), dict(nodes, a (J, p), b (J, p))."""
    u = np.asarray(u, float)
    Y = np.asarray(Y, float)
    w = np.ones(len(u)) if w is None else np.asarray(w, float)
    shift = float(np.average(u, weights=w))
    uc = u - shift
    if exact:
        nodes = uc.copy()
    else:
        span = uc.max() - uc.min()
        J = max(2, int(np.ceil(span/step - 1e-9)) + 1)
        nodes = np.linspace(uc.min(), uc.max(), J)
    K = w[None, :]*np.exp(-0.5*((uc[None, :] - nodes[:, None])/width)**2)
    S0 = K.sum(1)
    um = (K @ uc)/S0
    yw = (K @ Y)/S0[:, None]
    cuy = (K @ (uc[:, None]*Y))/S0[:, None] - um[:, None]*yw
    vu = (K @ (uc*uc))/S0 - um*um
    with np.errstate(divide='ignore', invalid='ignore'):
        b = np.where(vu[:, None] > 1e-14, cuy/vu[:, None], 0.0)
    a = yw + b*(nodes - um)[:, None]
    if exact:
        trend = a
    else:
        j = np.clip(np.searchsorted(nodes, uc, side='right') - 1, 0, len(nodes) - 2)
        f = (uc - nodes[j])/(nodes[j + 1] - nodes[j])
        trend = (1 - f)[:, None]*a[j] + f[:, None]*a[j + 1]
    return trend, dict(nodes=nodes + shift, a=a, b=b)


def weighted_covariance(R, w=None):
    """C = sum_h w_h r_h r_h^T / (W - sum_h w_h^2 / W), W = sum_h w_h (reliability weights; unit weights give the usual
    1/(n-1) sample covariance, np.cov(R, rowvar=False, ddof=1), for residuals about the sample mean)."""
    R = np.asarray(R, float)
    w = np.ones(len(R)) if w is None else np.asarray(w, float)
    W = w.sum()
    return (R*w[:, None]).T @ R/(W - (w*w).sum()/W)


def _cov_one(mode, logm, Y, w, opts):
    if mode == 'bin_mean':
        mu = np.average(Y, axis=0, weights=w)
        R = Y - mu
        info = dict(mean=mu)
    else:
        trend, info = kllr_trend(logm, Y, w, opts['kllr_width_dex'], opts['kllr_node_step_dex'])
        R = Y - trend
    C = weighted_covariance(R, w)
    sd = np.sqrt(np.maximum(np.diag(C), 0))
    with np.errstate(divide='ignore', invalid='ignore'):
        corr = C/np.outer(sd, sd)
    return C, corr, sd, info


def covariance_shells(opts, counts_storage, edges, fit_edges, cuts, inner_rule):
    """Fit-shell indices S of the covariance. 'b24_global_fixed': from the Braspenning+24 edge to the last fit shell inside
    the cut, for each requested field's shared frozen z=0 cut; S = intersection over the fields (common shells, so the
    cross-field block is defined). [x_low, x_high]: every fit shell with x_low <= lower edge and upper edge <= x_high."""
    fe = np.asarray(fit_edges)
    if opts['shells'] == 'b24_global_fixed':
        ks, kcs = [], []
        for field in opts['fields']:
            e = b24_edge(counts_storage, edges, fe, cuts[field], inner_rule['max_empty_fraction'],
                         inner_rule['empty_below_particles'], inner_rule['kmin'])
            if e['k'] is None:
                return np.array([], int), dict(rule='b24_global_fixed', edge=None)
            ks.append(e['k'])
            kcs.append(e['kc'])
        k0, k1 = max(ks), min(kcs)
        return np.arange(k0, k1 + 1), dict(rule='b24_global_fixed', edge=float(fe[k0]), last_shell_outer_edge=float(fe[k1 + 1]))
    lo, hi = opts['shells']
    S = np.flatnonzero((fe[:-1] >= lo - 1e-9) & (fe[1:] <= hi + 1e-9))
    return S, dict(rule=f'range [{lo}, {hi}] R200c')


# ---- (7) particle-noise correction of the covariance (BB S5_schema5; schema-5 noise sums)
def rebin_noise_var(var, edges, target):
    """Per-halo noise variance of a normalised profile value on coarser shells.

    var_j = S2_j / D_j^2 is the variance of f_j = X_j / D_j on storage shell j (X_j = sum_p q_p, S2_j = sum_p q_p^2,
    D_j = V_j r^3 n, V_j = 4 pi/3 (x_{j+1}^3 - x_j^3), n the halo normalisation). A coarse shell k is the union of the
    storage shells j in k, so X_k = sum_j X_j, S2_k = sum_j S2_j and D_k = V_k r^3 n, hence
      var_k = S2_k / D_k^2 = sum_{j in k} var_j V_j^2 / V_k^2   (exact; the volume-weighted f_k of physics.rebin_density
    has variance var_k because distinct shells hold distinct particles). Coarse edges must be stored edges."""
    edges, target = np.asarray(edges), np.asarray(target)
    index = np.searchsorted(edges, target)
    if np.any(index >= len(edges)) or not np.array_equal(edges[index], target):
        raise ValueError('Coarse edges must be an exact subset of stored edges')
    v = np.asarray(var, float)
    cumulative = np.concatenate([np.zeros(v.shape[:-1]+(1,)), np.cumsum(v*P.volume(edges)**2, axis=-1)], axis=-1)
    return np.diff(cumulative[..., index], axis=-1)/P.volume(target)**2


def noise_covariance(V, w=None):
    """Expected particle-noise part of the measured covariance diagonal (delta method; BB S5_schema5).

    Derivation. For halo h and shell i, X_hi = sum_p q_p (q = y_p or N_e,p) and f_hi = X_hi / D_hi with a deterministic
    normalisation D_hi. The particles are treated as one realisation of a marked Poisson process, so the particle noise
    of the sum has Var(X_hi) = E[sum_p q_p^2] (Campbell's theorem), estimated without bias by S2_hi = sum_p q_p^2.
    First-order Taylor expansion of ln X about its expectation mu: ln X = ln mu + (X - mu)/mu - (X - mu)^2/(2 mu^2) + ...,
    so the noise of ln f has variance
      v_hi = Var(ln f_hi) ~ Var(X_hi)/mu_hi^2 ~ S2_hi / X_hi^2 = var_hi / f_hi^2        (delta method for ln of a sum)
    with the plug-in mu ~ X. Its relative error is O(v_hi): valid when the effective particle number n_hi = X_hi^2/S2_hi
    >> 1 (equal weights: n_hi = the particle count c_hi and v_hi = 1/c_hi, the equal-weight diagnostic <1/c>).
    Validity (BB S5_schema5 Monte Carlo of Poisson particles with log-normal weights of scatter sigma_q, s5_synthetic.py):
    with >= 40 particles per halo-shell and sigma_q <= 0.8 the correction removes 92-100 % of the noise bias of the
    diagonal (Monte Carlo errors of a few %); with 3-10 particles the plug-in mean of S2/X^2 is 0.68-0.79 of the exact
    Var(ln X) for sigma_q = 0.8 and 0.34-0.50 for heavy-tailed sigma_q = 1.5 (C_int then stays biased high), and 1.33 for 3
    equal-weight particles (complete case drops empty shells), so judge each shell by noise_effective_particles_median.
    Distinct shells hold distinct particles and haloes are independent, so the noise is uncorrelated between shells of a
    field and between haloes. The same shell of the two fields holds the SAME particles (y_p and N_e,p of one particle),
    so the P and n_e noise of one halo-shell is correlated (BB S5_schema5c_check: correlation coefficient median 0.995 /
    0.984 / 0.907 inside 0.1 / 0.1-1 / 1-4 R200c); lau_covariance subtracts that element with the per-halo cross values
    of cross_noise_var (BB C1), using this same function, which is linear in V.
    The measured covariance (weighted_covariance: C = sum_h w_h r_h r_h^T / (W - sum w^2/W), W = sum w) of
    y_hi = ln f_hi + e_hi, e_h independent between haloes with Cov(e_hi, e_hj) = v_hij, about the weighted mean has
    expectation
      E[C_ij] = C_int,ij + N_ij,   N_ij = (sum_h w_h v_hij - sum_h w_h^2 v_hij / W) / (W - sum_h w_h^2 / W),
    exactly (unit weights: N_ij = mean_h v_hij). About the KLLR trend the same N holds up to O(1/N_K) (N_K = haloes
    inside one kernel). V: (n, m) per-halo values v_h (the variances v_hii, or the cross values v_hij of m element pairs);
    returns N (m,)."""
    V = np.asarray(V, float)
    w = np.ones(len(V)) if w is None else np.asarray(w, float)
    W = w.sum()
    W2 = (w*w).sum()
    return (w @ V - (w*w) @ V/W)/(W - W2/W)


def cross_noise_var(prof_P, prof_E, var_E):
    """Per-halo particle-noise covariance of the pressure and electron profile values of the SAME halo-shell
    (BB C1_lau_covariance_fix), stored-sum approximation.

    Symbols (one halo h, one shell j; the particles p of P/a2ii and E/a2ii, i.e. the kept A2-ii side, all binding classes):
      y_p     ComptonYParameters of particle p [physical Mpc^2];  N_e,p = n_e,p m_p / rho_p its electron number
      S1_y = sum_p y_p, S1_e = sum_p N_e,p, S2_e = sum_p N_e,p^2 (stored: sums q = 3, 4 and noise_sums q = 1)
      S_ye = sum_p y_p N_e,p (NOT stored by the extraction)
      D^P, D^E  the deterministic profile denominators (prepare_inputs.make_basis): f^P = S1_y / D^P = P/a2ii,
                f^E = S1_e / D^E = E/a2ii; var^E = S2_e / (D^E)^2 = noise_var/E/a2ii
    For a marked Poisson particle set Cov(S1_y, S1_e) = E[sum_p y_p N_e,p] (Campbell's theorem), estimated by S_ye, so
      var^PE = Cov(f^P, f^E) = S_ye / (D^P D^E)   and, delta method, Cov(ln f^P, ln f^E) ~ S_ye / (S1_y S1_e).
    S_ye is not stored. Approximation: y_p = N_e,p t_p with t_p proportional to the particle temperature; replacing t_p by
    its N_e-weighted shell mean S1_y / S1_e gives
      S_ye ~ (S1_y / S1_e) S2_e,   hence   var^PE ~ f^P var^E / f^E   and   Cov(ln f^P, ln f^E) ~ S2_e / S1_e^2 = v^E,
    exact when y_p / N_e,p is constant in the shell. Validation on real particles (BB S5_schema5c_check
    out/c5_bf.json:cross_term, 33 haloes 10^11.7-10^15.1 of 0077 chunk file 17, per storage shell, kept side): ratio of
    the approximation to the exact S_ye median 1.000 / 1.001 / 1.000 and 10-90 % range 0.966-1.026 / 0.990-1.031 /
    0.974-1.008 inside 0.1 / 0.1-1 / 1-4 R200c (161 / 394 / 618 halo-shells).
    Applied on the 109 storage shells and then coarsened with rebin_noise_var (the covariance of the volume-weighted
    coarse values obeys the same V^2 rule, since distinct storage shells hold distinct particles), it is the validated
    form. lau_covariance, which receives only fit-shell values, applies it on the coarse shells (t_p replaced by its mean
    over the whole fit shell). On real data the two agree: on the 56 covariance shells of the three 0077 file-17 fit
    bins the fit-shell cross term is 0.996-1.024 times the storage-shell one, which moves C_intrinsic_raw by at most
    0.17 jackknife standard errors (BB C1 out/c1_demo.json: bins.<label>.<mode>.cross_term.fit_over_storage_ratio and
    C_intrinsic_raw_fit_vs_storage_max_over_jk_se).
    prof_P, prof_E, var_E: arrays of equal shape (any shells); returns var^PE (0 where f^E <= 0, where there is no
    particle)."""
    fP, fE, vE = (np.asarray(a, float) for a in (prof_P, prof_E, var_E))
    out = np.zeros(np.broadcast_shapes(fP.shape, fE.shape, vE.shape))
    pos = fE > 0
    out[pos] = (fP*vE)[pos]/fE[pos]
    return out


def psd_repair(C, floor_relative=1e-6):
    """Nearest positive-definite version of a symmetric matrix with its diagonal kept (BB C1_lau_covariance_fix).

    A = (C + C^T)/2 = U diag(lam) U^T (eigendecomposition); floor = floor_relative * mean_i |A_ii|. If every lam_i >= floor
    and every A_ii > 0, C is returned unchanged (a copy; repaired False). Otherwise:
      1. clip: B = U diag(max(lam_i, floor)) U^T (eigenvalue clipping; at floor -> 0 this is the Frobenius-nearest
         symmetric PSD matrix, Higham 1988, Linear Algebra Appl. 103, 103);
      2. rescale: R = S B S with S = diag(sqrt(t_i / B_ii)), t_i = max(A_ii, floor), so R_ii = t_i, i.e. the intrinsic
         diagonal is kept wherever it is positive. R is positive definite (a congruence of B), so its correlation
         R_ij / sqrt(R_ii R_jj) = B_ij / sqrt(B_ii B_jj) has |corr| <= 1.
    Returns R and info: repaired (flag), eigenvalues_before (lam, ascending), eigenvalues_after, n_negative (lam_i <
    -1e-12 max|lam|), n_clipped (lam_i < floor), clipped_fraction = sum_{clipped} (floor - lam_i) / sum_i |lam_i| (the share
    of the absolute eigenvalue sum moved by the clipping), relative_change = ||R - A||_F / ||A||_F, floor."""
    C = np.asarray(C, float)
    A = 0.5*(C + C.T)
    d = np.diag(A).copy()
    lam, U = np.linalg.eigh(A)
    scale = float(np.mean(np.abs(d)))
    floor = floor_relative*(scale if scale > 0 else 1.0)
    clipped = lam < floor
    info = dict(eigenvalues_before=lam, n_negative=int(np.sum(lam < -1e-12*np.max(np.abs(lam)))),
                n_clipped=int(clipped.sum()), floor=floor)
    if not clipped.any() and np.all(d > 0):
        info.update(repaired=False, eigenvalues_after=lam, clipped_fraction=0.0, relative_change=0.0)
        return C.copy(), info
    B = (U*np.where(clipped, floor, lam)) @ U.T
    s = np.sqrt(np.maximum(d, floor)/np.diag(B))
    R = B*np.outer(s, s)
    R = 0.5*(R + R.T)
    np.fill_diagonal(R, np.maximum(d, floor))
    info.update(repaired=True, eigenvalues_after=np.linalg.eigvalsh(R),
                clipped_fraction=float(np.sum(floor - lam[clipped])/np.sum(np.abs(lam))),
                relative_change=float(np.linalg.norm(R - A)/np.linalg.norm(A)))
    return R, info


def _corr(M):
    """Correlation of a covariance matrix; NaN in rows/columns whose variance is <= 0. Returns corr, sqrt(max(diag, 0))."""
    d = np.diag(M)
    sd = np.sqrt(np.maximum(d, 0))
    with np.errstate(divide='ignore', invalid='ignore'):
        corr = M/np.outer(sd, sd)
    bad = ~(d > 0)
    corr[bad, :] = np.nan
    corr[:, bad] = np.nan
    return corr, sd


def _noise_matrix(Vn, Vc, w, pairs):
    """Noise matrix N (m x m) of lau_covariance: N_ii = noise_covariance of the per-halo variances Vn (n, m); for each
    same-shell P-n_e pair (a, b) in `pairs` (index a = P shell, b = the n_e value of the same shell),
    N_ab = N_ba = noise_covariance of the per-halo cross values Vc[:, k] (k = pair number). Returns N, cross (len(pairs),)."""
    N = np.diag(noise_covariance(Vn, w))
    cross = noise_covariance(Vc, w) if len(pairs) else np.zeros(0)
    for k, (a, b) in enumerate(pairs):
        N[a, b] = N[b, a] = cross[k]
    return N, cross


def _intrinsic(C, Nm, determined, floor_relative):
    """Intrinsic covariance products from the measured C and the noise matrix Nm (BB C1_lau_covariance_fix):
      C_intrinsic_raw = C - Nm (unbiased moment estimate; may be indefinite), corr_intrinsic_raw (NaN where
      C_int,ii <= 0), sigma_intrinsic = sqrt(max(C_int,ii, 0));
      determined: C_intrinsic = psd_repair(C_intrinsic_raw), corr_intrinsic its correlation (|corr| <= 1 checked);
      not determined: C_intrinsic and corr_intrinsic NaN off the diagonal, diagonal sigma_intrinsic^2 and 1 (NaN where
      sigma_intrinsic = 0): only the diagonal is kept."""
    raw = np.asarray(C, float) - Nm
    corr_raw, sd = _corr(raw)
    out = dict(C_intrinsic_raw=raw, corr_intrinsic_raw=corr_raw, sigma_intrinsic=sd)
    if determined:
        Ci, info = psd_repair(raw, floor_relative)
        corr = _corr(Ci)[0]
        off = ~np.eye(len(Ci), dtype=bool)
        worst = float(np.max(np.abs(corr[off]))) if off.any() else 0.0
        if not np.all(np.isfinite(corr)) or worst > 1 + 1e-9:
            raise RuntimeError(f'psd_repair left |corr_intrinsic| = {worst} > 1 or a non-finite value')
        corr = np.clip(corr, -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        out.update(C_intrinsic=Ci, corr_intrinsic=corr, info=info)
    else:
        Ci = np.full(raw.shape, np.nan)
        np.fill_diagonal(Ci, sd**2)
        corr = np.full(raw.shape, np.nan)
        np.fill_diagonal(corr, np.where(sd > 0, 1.0, np.nan))
        lam = np.linalg.eigvalsh(0.5*(raw + raw.T))
        out.update(C_intrinsic=Ci, corr_intrinsic=corr,
                   info=dict(repaired=False, eigenvalues_before=lam, eigenvalues_after=np.full(len(lam), np.nan),
                             n_negative=int(np.sum(lam < -1e-12*np.max(np.abs(lam)))), n_clipped=0,
                             clipped_fraction=np.nan, relative_change=np.nan, floor=np.nan))
    return out


def lau_covariance(logm, profiles, counts_fit, block, shells, opts, w=None, noise_var=None):
    """Scatter/covariance of ln f across the shells S for the haloes of ONE (M, z) bin (Lau+25 eq. 26):
      C(r_i, r_j) = < (ln f_i - <ln f_i>) (ln f_j - <ln f_j>) >,  f = P/P200 (P/a2ii) and n_e/n_sc (E/a2ii),
    joint vector y_h = [ln f^P_h(S), ln f^E_h(S)] (order of opts['fields']), so C holds the P-P, E-E and cross P-E blocks.
    <ln f> is either the KLLR mass trend at the halo's M200c ('kllr', Lau's mass-trend removal, here for both fields) or
    the bin mean ('bin_mean'). Empty/zero rule (complete case): a halo is used only if every f in S is > 0 (ln undefined
    otherwise); the excluded haloes are counted, and the zero fraction is reported per shell. Optional
    max_excluded_fraction drops the innermost shell of S until at most that fraction is excluded. The complete-case
    selection is not random: haloes with an empty shell in S (few particles, typically low-pressure inner shells) are
    dropped, so the inner-shell scatter describes haloes with gas there (BB RUNc: 12-35 % excluded in the 0077 demo).
    Errors: delete-one-block 64-block jackknife of every element (trend refitted per replicate).
    Shot noise (diagnostic only): <1/c_hk>, the variance of ln f from c_hk equal-weight particles (a lower bound for
    pressure, whose particle weights differ); the measured diagonal of C contains it.

    Particle-noise correction (BB S5_schema5 diagonal; BB C1_lau_covariance_fix cross term, PSD guard, halo count;
    opts['noise_correction'] and noise_var given). noise_var[field] (n, shells) = per-halo noise variance var_hk of f_hk
    from the schema-5 noise sums (rebin_noise_var); optional noise_var['PE'] (n, shells) = per-halo noise covariance
    var^PE_hk of f^P_hk and f^E_hk (e.g. rebin_noise_var(cross_noise_var(...)) of storage-shell values, or exact sums);
    without it var^PE = cross_noise_var(f^P, f^E, var^E) on the shells S (stored-sum approximation; its docstring).
    Per used halo (delta method, noise_covariance): v_hk = var_hk / f_hk^2 and v^PE_hk = var^PE_hk / (f^P_hk f^E_hk).
    Noise matrix Nm: diagonal N = noise_covariance(v, w); same-shell P-n_e elements Nm[P_k, E_k] = Nm[E_k, P_k] =
    Nc_k = noise_covariance(v^PE, w) (opts['noise_cross_term'], default true; false reproduces the S5 noise model, for
    comparison only); every other element 0 (distinct shells hold distinct particles, haloes are independent).
    Products per mode (and their 64-block jackknife errors, Nm recomputed per replicate):
      C_intrinsic_raw = C - Nm      unbiased moment estimate of the intrinsic covariance; it can be indefinite
                                    (sampling noise of C, noise-dominated shells), DIAGNOSTIC ONLY; corr_intrinsic_raw;
      sigma_intrinsic               sqrt(max(diag C_intrinsic_raw, 0)); n_negative_intrinsic_variance counts the zeros;
      covariance_determined         N_eff >= min_haloes_per_dimension x dim (N_eff = Kish effective number of the used
                                    haloes, = n_used for unit weights; dim = len(fields) x len(S); default 3);
      C_intrinsic, corr_intrinsic   determined: psd_repair(C_intrinsic_raw) (eigenvalues below psd_floor_relative x the
                                    mean |diagonal| clipped, then rescaled to the intrinsic diagonal; |corr| <= 1
                                    checked) with psd_repaired, psd_n_clipped, psd_clipped_fraction, psd_relative_change,
                                    eigenvalues_raw, eigenvalues (after), n_negative_eigenvalues_raw; NOT determined:
                                    NaN off the diagonal (only sigma_intrinsic is kept);
      noise_diag, noise_share = N / diag C, noise_cross = Nc, noise_cross_share = Nc / C[P_k, E_k].
    res['noise_correction'] states the noise model and, per mode, determined / PSD-repaired (k of m eigenvalues clipped).
    C, corr and sigma (uncorrected) are unchanged by all of this.

    Which product for Lau+25 eq. 29 draws, ln f = trend(M) + delta, delta ~ N(0, Sigma):
      * intrinsic halo-to-halo scatter (painting): Sigma = C_intrinsic where covariance_determined is true (positive
        definite; check psd_repaired / psd_clipped_fraction: a large clipped fraction means the off-diagonal structure is
        poorly measured). Where covariance_determined is false, C_intrinsic has NaN off the diagonal ON PURPOSE: only
        sigma_intrinsic is measured, and the shell-to-shell correlation must come from elsewhere (a decision, e.g. a
        determined neighbouring bin's corr_intrinsic); never draw from C_intrinsic_raw;
      * the scatter of FLAMINGO's own particle realisation (including its particle noise): Sigma = C (a sample
        covariance, positive semi-definite)."""
    S = np.asarray(shells, int)
    fields = list(opts['fields'])
    n = len(np.asarray(logm))
    w = np.ones(n) if w is None else np.asarray(w, float)
    res = dict(n_all=int(n), fields=fields, shells=S.tolist(), weights=opts['weights'])
    use_noise = bool(opts.get('noise_correction', True)) and noise_var is not None
    res['noise_correction'] = ('applied' if use_noise else
                               'off (scatter_covariance.noise_correction false)' if noise_var is not None else
                               'unavailable (no per-halo noise variances given)')
    if len(S) < 1:
        res.update(status='no_shells', n_used=0)
        return res
    while True:
        F = np.hstack([np.asarray(profiles[f], float)[:, S] for f in fields])
        ok = np.all(F > 0, axis=1)
        frac = 1 - ok.mean()
        mx = opts.get('max_excluded_fraction')
        if mx is None or frac <= mx or len(S) <= 2:
            break
        S = S[1:]
    res['shells'] = S.tolist()
    res['zero_fraction'] = {f: np.mean(np.asarray(profiles[f], float)[:, S] <= 0, axis=0).tolist() for f in fields}
    res['n_used'] = int(ok.sum())
    res['n_excluded_nonpositive'] = int(n - ok.sum())
    res['excluded_fraction'] = float(frac)
    if ok.sum() < 3:
        res['status'] = 'too_few_complete_haloes'
        return res
    Y = np.log(F[ok])
    lm, wk, bk = np.asarray(logm, float)[ok], w[ok], np.asarray(block)[ok]
    c = np.asarray(counts_fit, float)[ok][:, S]
    with np.errstate(divide='ignore'):
        res['poisson_var_equal_weight'] = (np.average(1/np.maximum(c, 0.5), axis=0, weights=wk)).tolist()
    res['count_median'] = np.median(c, axis=0).tolist()
    res['n_eff'] = neff(wk)
    node = float(np.average(lm, weights=wk))
    res['node_log10_M200c'] = node
    present = np.unique(bk)
    ns, dim = len(S), Y.shape[1]
    if use_noise:
        Vn = np.hstack([np.asarray(noise_var[f], float)[:, S] for f in fields])[ok]/F[ok]**2   # v_hk, delta method
        res['noise_rel_var_mean'] = np.average(Vn, axis=0, weights=wk).tolist()
        with np.errstate(divide='ignore'):
            res['noise_effective_particles_median'] = np.median(1/Vn, axis=0).tolist()
        # BB C1: same-shell P-n_e cross noise (pairs (P_k, E_k) of the joint vector)
        pairs, Vc = [], np.zeros((int(ok.sum()), 0))
        cross_note = 'no cross term (one field)'
        if {'P', 'E'} <= set(fields) and opts.get('noise_cross_term', True):
            iP, iE = fields.index('P'), fields.index('E')
            pairs = [(iP*ns + k, iE*ns + k) for k in range(ns)]
            FP, FE = F[ok][:, iP*ns:(iP+1)*ns], F[ok][:, iE*ns:(iE+1)*ns]
            if 'PE' in noise_var:
                VPE = np.asarray(noise_var['PE'], float)[:, S][ok]
                cross_note = 'same-shell P-n_e cross term from the given noise_var["PE"]'
            else:
                VPE = cross_noise_var(FP, FE, np.asarray(noise_var['E'], float)[:, S][ok])
                cross_note = ('same-shell P-n_e cross term, stored-sum approximation S_ye ~ (S1_y/S1_e) S2_e on the '
                              'covariance shells')
            Vc = VPE/(FP*FE)                                                                    # v^PE_hk, delta method
        elif {'P', 'E'} <= set(fields):
            cross_note = 'NO same-shell P-n_e cross term (noise_cross_term false; S5 noise model, comparison only)'
        need = float(opts.get('min_haloes_per_dimension', 3.0))*dim
        determined = bool(res['n_eff'] >= need)
        floor_rel = float(opts.get('psd_floor_relative', 1e-6))
        res['noise_correction'] = f'applied (BB C1: diagonal + {cross_note})'
        notes = []
    for mode in opts['mass_trend']:
        C, corr, sd, info = _cov_one(mode, lm, Y, wk, opts)
        item = dict(C=C, corr=corr, sigma=sd)
        if mode == 'kllr':
            item['trend_at_node'] = np.array([np.interp(node, info['nodes'], info['a'][:, j]) for j in range(Y.shape[1])])
            item['slope_at_node'] = np.array([np.interp(node, info['nodes'], info['b'][:, j]) for j in range(Y.shape[1])])
        else:
            item['trend_at_node'] = info['mean']
        if use_noise:
            Nm, Nc = _noise_matrix(Vn, Vc, wk, pairs)
            Nd = np.diag(Nm).copy()
            it = _intrinsic(C, Nm, determined, floor_rel)
            pinfo = it.pop('info')
            with np.errstate(divide='ignore', invalid='ignore'):
                share = Nd/np.diag(C)
                cshare = Nc/np.array([C[a, b] for a, b in pairs]) if pairs else np.zeros(0)
            item.update(noise_diag=Nd, noise_share=share, noise_cross=Nc, noise_cross_share=cshare, **it,
                        n_negative_intrinsic_variance=int(np.sum(~(np.diag(it['C_intrinsic_raw']) > 0))),
                        covariance_determined=determined, min_haloes_required=need,
                        eigenvalues_raw=pinfo['eigenvalues_before'], eigenvalues=pinfo['eigenvalues_after'],
                        n_negative_eigenvalues_raw=pinfo['n_negative'], psd_repaired=bool(pinfo['repaired']),
                        psd_n_clipped=pinfo['n_clipped'], psd_clipped_fraction=pinfo['clipped_fraction'],
                        psd_relative_change=pinfo['relative_change'], psd_floor=pinfo['floor'])
            if not determined:
                notes.append(f'{mode}: C_intrinsic NOT DETERMINED (N_eff {res["n_eff"]:.0f} < {need:g} = '
                             f'{need/dim:g} x {dim} dimensions), diagonal sigma_intrinsic only')
            elif pinfo['repaired']:
                notes.append(f'{mode}: C_intrinsic PSD-REPAIRED ({pinfo["n_clipped"]} of {dim} eigenvalues clipped, '
                             f'clipped fraction {pinfo["clipped_fraction"]:.3g})')
            else:
                notes.append(f'{mode}: C_intrinsic positive definite as estimated')
        reps, ireps = [], []
        if len(present) >= 2:
            for g in present:
                keep = bk != g
                if keep.sum() >= 3:
                    one = _cov_one(mode, lm[keep], Y[keep], wk[keep], opts)[:3]
                    reps.append(one)
                    if use_noise:
                        Nr = _noise_matrix(Vn[keep], Vc[keep], wk[keep], pairs)[0]
                        ireps.append(_intrinsic(one[0], Nr, determined, floor_rel))
        G = len(reps)
        item['n_blocks'] = G
        for name, idx in (('C', 0), ('corr', 1), ('sigma', 2)):
            if G >= 2:
                th = np.array([r[idx] for r in reps])
                with np.errstate(invalid='ignore'):
                    item[name + '_jk_se'] = np.sqrt((G - 1)/G*np.sum((th - th.mean(0))**2, axis=0))
            else:
                item[name + '_jk_se'] = np.full(np.shape(item[name]), np.nan)
        if use_noise:
            for name in ('C_intrinsic_raw', 'C_intrinsic', 'corr_intrinsic', 'sigma_intrinsic'):
                if G >= 2:
                    th = np.array([r[name] for r in ireps])
                    with np.errstate(invalid='ignore'):
                        item[name + '_jk_se'] = np.sqrt((G - 1)/G*np.sum((th - th.mean(0))**2, axis=0))
                else:
                    item[name + '_jk_se'] = np.full(np.shape(item[name]), np.nan)
        res[mode] = item
    if use_noise:
        res['noise_correction'] += '; ' + '; '.join(notes)
    res['status'] = 'ok'
    return res
