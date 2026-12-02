# Stacking method

This file gives the equations of the runner in `runner/fullsnap_production_v2`. Every symbol is defined where it first
appears. The function that implements each step is named in brackets. The configuration keys are in CHOICES.md.

## 1. Symbols and units

| Symbol | Meaning | Unit |
|---|---|---|
| h | a measured halo (SOAP-HBT central, M200c >= 10^`log_mass_min` Msun) | |
| c_h, M_h, R_h | its centre `InputHalos/HaloCentre`, mass `SO/200_crit/TotalMass`, radius `SO/200_crit/SORadius` | physical Mpc, Msun, physical Mpc |
| p | a gas particle (`PartType0`) | |
| r_p | particle position | physical Mpc |
| m_p, rho_p | `Masses`, `Densities` | Msun, Msun per physical Mpc^3 |
| y_p | `ComptonYParameters`: sigma_T / (m_e c^2) times the particle's electron pressure times its volume | physical Mpc^2 |
| n_e,p | `ElectronNumberDensities` | physical Mpc^-3 |
| N_e,p | electron number n_e,p m_p / rho_p | dimensionless |
| T_p | `Temperatures` | K |
| L_p | X-ray luminosity of the chosen band (`XrayLuminosities`, column `xray.band_column`) | erg/s |
| x_p | r_p measured from c_h, in units of R_h: x_p = abs(r_p - c_h) / R_h (periodic) | |
| x_j | storage edges (`storage_edges`), j = 0..109; storage shell j = [x_j, x_{j+1}) | |
| x_k | fit edges (`fit_edges`), k = 0..35; fit shell k = [x_k, x_{k+1}) | |
| k_B, sigma_T, m_e, c, G | Boltzmann constant, Thomson cross-section, electron mass, speed of light, gravitational constant (scipy.constants) | SI |
| f_b | cosmic baryon fraction of the snapshot (`catalogue.json:baryon_fraction`; 0.1588235 for L1_m9 at z = 0 in `BB V1_v2_xray_grid_update/out/gate_old_root/0077/catalogue.json`, CHOICES.md "Who decided" gives the BB path) | |

The particles p that enter every sum below are "retained". A retained particle is one that SOAP's recently-heated
filter does not flag (`common.recently_heated`). The filter flags a particle when a_AGN,p >= a_lim and
T_min <= T_p <= T_max. Here a_AGN,p is `LastAGNFeedbackScaleFactors`, and a_lim, T_min, T_max are the values in
`Parameters/RecentlyHeatedGasFilter` (CHOICES.md C10).

## 2. What is measured per halo

Each halo h collects the retained particles with x_p <= 6, the last storage edge.

**Ownership (A2-ii)** [`pipeline.extract_file`]. Let P be the set of painted competitors, the haloes with
M_n >= `paint_mass_min_Msun`. The neighbours of h are

$$\mathcal{N}_h = \{\, n \in \mathcal{P} :\ n \neq h,\ |c_n - c_h| < 6\,(R_h + R_n) \,\}.$$

Particle p is **kept** by h when no neighbour is closer in scaled distance, and **given away** otherwise:

$$a_{hp} = \text{kept} \iff \frac{|r_p - c_n|}{R_n} \ \ge\ \frac{|r_p - c_h|}{R_h}\quad \text{for every } n \in \mathcal{N}_h. \tag{1}$$

All distances are physical and periodic.

**Binding class** [`pipeline.accumulate`]. Let g_p be the HBT ID in `PartType0/GroupNr_bound`, with g_p = -1 when p is
unbound. Let H(g) be the SOAP row of the host of subhalo g (`SOAP/HostHaloIndex`; a central is its own host). Then

$$b_{hp} = \begin{cases} \text{own\_host\_bound} & g_p \ge 0 \text{ and } H(g_p) = \text{row}(h) \\ \text{unbound} & g_p = -1 \\ \text{other\_host\_bound} & \text{otherwise.}\end{cases} \tag{2}$$

**Cells and sums.** A cell is (h, a, b, j): halo, A2-ii side, binding class and storage shell. Its particle set
S_habj holds the retained particles of h with a_hp = a, b_hp = b and x_j <= x_p < x_{j+1}. The last shell also
includes x_p = 6. For every cell the extraction stores six linear sums, the array `sums[h, a, b, 0, q, j]`:

$$\big(N,\ M,\ V,\ Y,\ N_e,\ K\big)_{habj} = \sum_{p \in S_{habj}} \big(1,\ m_p,\ m_p/\rho_p,\ y_p,\ N_{e,p},\ N_{e,p}\,k_B T_p\big). \tag{3}$$

Here N is the particle count, M the gas mass, V the particle volume, Y the Compton-Y volume and N_e the electron
count; K is in J.

**Particle-noise sums** (schema 5) [`pipeline.accumulate`, `noise=True`], stored as `noise_sums[h, a, b, 0, q, j]`.
They run over the same particles as Y and N_e:

$$S2_{y,habj} = \sum_{p \in S_{habj}} y_p^2, \qquad S2_{e,habj} = \sum_{p \in S_{habj}} N_{e,p}^2. \tag{4}$$

**X-ray-weighted sums** [`pipeline.accumulate_xray`], stored as `xray_sums[h, a, b, 0, q, j]`. They run over the hot
phase X_habj, the particles of S_habj with SFR_p <= 0 and T_p >= 1e5 K, where SFR_p is `StarFormationRates`:

$$\Big(\sum L_p,\ \sum L_p n_{e,p},\ \sum L_p n_{e,p} T_p\Big)_{p \in X_{habj}}, \qquad
n_X = \frac{\sum L_p n_{e,p}}{\sum L_p}, \quad P_X = k_B\,\frac{\sum L_p n_{e,p} T_p}{\sum L_p}. \tag{5}$$

n_X is the X-ray-weighted electron density (physical Mpc^-3) and P_X the X-ray-weighted electron pressure
(J per physical Mpc^3).

**Smoothing-length histograms** `hsml_hist[h, s, j, i]` count the particles of shell j whose smoothing length lies in
bin i of `hsml_edges`, in units of R_h. Selection s = 0 is all retained gas and s = 1 the kept side.

Sums are taken in float64 per particle-file task and then added over the files in file order (`pipeline.merge`).
Nothing is a ratio or an interpolation at this stage.

## 3. Per-halo profiles and normalisations

The dimensionless shell volume is

$$V_j = \tfrac{4\pi}{3}\,\big(x_{j+1}^3 - x_j^3\big), \tag{6}$$

so shell j of halo h has the physical volume V_j R_h^3.

The normalisations follow the XGPaint convention [`physics.scales`]. Let rho_200 = M_h / (4 pi R_h^3 / 3), which is
200 times the critical density. Then

$$P_{200,h} = \frac{G\,M_h\,\rho_{200}\,f_b}{2R_h}, \qquad n_{\rm ref,h} = \frac{\rho_{200}}{200}\,\frac{f_b}{\mu_{\rm XGP}}, \qquad
\mu_{\rm XGP} = \frac{m_e + 2m_p/1.76}{0.9}. \tag{7}$$

Here m_p in mu_XGP is the proton mass. P_200 is in Pa and n_ref in physical Mpc^-3.

**Per-halo profiles** [`prepare_inputs.make_basis`, stored in `fitting_inputs.hdf5`]. The pressure profile
`P/a2ii` is the mean electron pressure in the shell over P_200. The electron profile `E/a2ii` is the mean electron
density over n_ref. Both take the kept side and all binding classes:

$$p_{hj} = \frac{\big(\sum_b Y_{h,\text{kept},b,j}\big)\; m_e c^2/\sigma_T}{V_j\,R_h^3\,P_{200,h}}, \qquad
e_{hj} = \frac{\sum_b N_{e,h,\text{kept},b,j}}{V_j\,R_h^3\,n_{\rm ref,h}}. \tag{8}$$

The factor m_e c^2 / sigma_T (`physics.PE_PER_Y_VOLUME` = m_e c^2 / sigma_T / Mpc) turns Y in Mpc^2 into the volume
integral of the electron pressure. Two more selections are stored with the same denominators:
- `all`: both A2-ii sides and all binding classes;
- `hb`: both sides, own_host_bound only.

Counts are `counts/a2ii` (kept side, all binding) and `counts/hb`. The particle-noise variance of p_hj
(`noise_var/P/a2ii`, eq. 4) is S2_y (m_e c^2 / sigma_T)^2 / (V_j R_h^3 P_200,h)^2. For e_hj (`noise_var/E/a2ii`)
it is S2_e / (V_j R_h^3 n_ref,h)^2.

**Coarsening** [`physics.rebin_density`]. A coarse shell K is a union of storage shells; its edges must be storage
edges, and no interpolation is done. The coarse value is the volume-weighted mean

$$f_{hK} = \frac{\sum_{j \in K} V_j\, f_{hj}}{V_K}, \qquad \mathrm{var}_{hK} = \frac{\sum_{j\in K} V_j^2\,\mathrm{var}_{hj}}{V_K^2}. \tag{9}$$

f_hj is any of the profiles of eq. 8, and var_hj its noise variance [`postrules.rebin_noise_var`]. Counts add up
exactly.

## 4. Mass bins (adaptive merged top bin)

[`postrules.adaptive_bins`, `prepare_inputs.rule_products`]. Let l_h = log10 M_h. Sub-bin i covers
[12.5 + 0.05 i, 12.5 + 0.05 (i + 1)). Every bin edge is applied as lo - 1e-10 <= l_h < hi - 1e-10:

$$i(h) = \max\{\, i:\ 12.5 + 0.05\,i - 10^{-10} \le l_h \,\}. \tag{10}$$

For a candidate bin B (a union of sub-bins) and a band beta, the unit-weight stack is F_j = (1/N_B) sum over h in B
of f_hj, and its band mean is

$$F_\beta = \frac{\sum_{j \in \beta,\ \text{trusted}} V_j F_j}{\sum_{j \in \beta,\ \text{trusted}} V_j}. \tag{11}$$

The two bands are "middle", the storage shells inside the tSZ band 0.5185 <= x < 1.0, and "full", every trusted shell
up to the shared frozen cut. "Trusted" is the criterion mask of `mass_binning.criterion_mask` (CHOICES.md C22, or
B24, eq. 16). The relative error of F_beta comes from the 64-block jackknife [`postrules.jk_rel`]:

$$\theta_g = \frac{S - S_g}{N - N_g},\qquad \mathrm{se}^2 = \frac{G-1}{G}\sum_g (\theta_g - \bar\theta)^2, \qquad \text{rel} = \mathrm{se}/(S/N). \tag{12}$$

- S and N are the band sum and halo count of the bin; S_g and N_g are those of spatial block g alone.
- The sum over g runs over the G blocks that hold haloes of the bin but not all of them.
- theta-bar is the mean of the theta_g.

Bins are built downwards from the top edge T, the first 0.2-dex production edge 12.7 + 0.2 m at or above the upper
edge of the highest populated sub-bin (`postrules.Sums.top_index`; T = 15.5 at z = 0):
1. Each bin takes the narrowest width in `merge_steps_dex` for which rel < `target_relative_error` holds for BOTH
   p and e in EVERY band of `criterion_bands`.
2. If no width passes, the bin takes the widest.
3. The last bin stops at 10^12.7; a remainder narrower than 0.2 dex is added to the bin above it.

The stack mass ("node") of a bin is the mean of l_h.

## 5. Stacks and their errors

**Weights** [`postrules.mass_flat_weights`, `bin_weights`]. With `stacking.weights` = `unit`, w_h = 1. With
`mass_flat_hist`, inside a bin [lo, hi):
1. Let h_T = min(hi, max l_h).
2. Cut [lo, h_T] into sub-bins of `sub_dex`, the top sliver joining its neighbour when it is narrower than half a
   sub-bin.
3. Merge adjacent sub-bins from the top into groups g that each hold >= `min_group` haloes.
4. Let n_g be the number of haloes in group g, D_g its width in dex and N_bin the number of haloes of the bin. Then

$$w_h = \frac{D_{g(h)}}{n_{g(h)}}\,\frac{N_{\rm bin}}{h_T - lo}, \qquad \text{renormalised so that } \sum_h w_h = N_{\rm bin}. \tag{13}$$

The weighted haloes are then uniform in log M at group resolution: the sum of w_h over group g is N_bin D_g / (h_T - lo).
Bins with fewer than `unit_below` haloes keep unit weights. With `small_subset` = `parent`, a subset smaller than that
(a fold or a replicate) keeps its bin's weights. The Kish effective number N_eff = (sum_h c_h w_h)^2 / sum_h (c_h w_h)^2 is recorded
(`postrules.neff`; c_h is the multiplicity defined below).

**Statistics** [`postrules.stack_estimates`]. Let u_h = c_h w_h. The multiplicity c_h is 1 for the full bin, 0 for a
halo deleted in a jackknife replicate, and the draw count in a bootstrap draw. Let U = sum u_h and f_hj a per-halo
profile value. Then

$$\bar F_j = \frac{\sum_h u_h f_{hj}}{U}, \qquad \mathrm{med}_j = \tfrac12\big(f_{(a)j} + f_{(b)j}\big),\ a = \min\{i: C_i \ge U/2\},\ b = \min\{i: C_i > U/2\}. \tag{14}$$

- f_(i)j are the values sorted in increasing order, and C_i is the running sum of the matching u.
- Quantile q is f_(i)j with i = min{i: C_i >= q U}; the 16 % and 84 % quantiles are stored.
- `median_nonzero` drops the haloes with f_hj <= 0 from that column.
- `zero_fraction` is the u-weighted share of f_hj <= 0.
- `sd_rel` is the weighted standard deviation over the mean.

A halo with an empty shell enters the mean and the median with the value 0.

**Errors** [`postrules.stack_with_errors`]. The jackknife deletes one spatial block g at a time (c_h = 0 for h in g),
recomputes the weights and the estimate theta_g, and

$$\mathrm{se}_{\rm JK} = \Big[\frac{G-1}{G}\sum_g(\theta_g - \bar\theta)^2\Big]^{1/2}, \qquad
\mathrm{se}_{\rm boot} = \mathrm{std}_{b=1..B}(\theta_b). \tag{15}$$

- G is the number of blocks that hold haloes of the bin.
- The bootstrap makes B = `stacking.products.n_boot` draws of N haloes with replacement (c_h = multinomial counts,
  seed `stacking.products.seed`), recomputes the weights and gives the estimate theta_b. std uses ddof = 1. The
  16 % and 84 % percentiles of the draws are also stored.
- Blocks are the 64 cubes of side L/4 (`catalogue.npz:block`; L is the box side).

These quantities are written to `stack_statistics.hdf5` [`prepare_inputs.stack_products`] for every fit bin, for
p and e, on the fit grid (35 shells, eq. 9) and the storage grid (109 shells), for both weightings.

## 6. Trusted range: inner edge and B32 cut

**Inner edge, Braspenning et al. 2024 (B24)** [`postrules.b24_edge`]. Let c_hk be the kept-side particle count of
fit shell k (eq. 9 applied to counts) and

$$E_k = \frac{1}{N}\sum_{h} \mathbf{1}\big[c_{hk} < 0.5\big], \qquad k_{\rm in} = \min\{\, k \ge k_{\min}:\ E_{k'} \le 0.16 \ \ \forall\, k' \in [k, k_c] \,\}. \tag{16}$$

- E_k is the fraction of the stack's N haloes that are empty in shell k (`empty_below_particles` = 0.5).
- k_c is the last fit shell with x_{k+1} <= x_cut, the last shell inside the cut.
- k_min is `inner_edge_rule.kmin` = 1, and 0.16 is `max_empty_fraction`.
- The trusted range is fit shells k_in .. k_c. If shell k_c itself fails, there is no trusted range.

**B32 cut** [`truncation.measure`, `prepare_inputs.measurements`].
1. On the 67-shell measurement grid (`radius_references.json:measurement_edges`) build the stacks H_J and A_J. H_J is
   the weighted mean of the `hb` profile and A_J that of the `all` profile, for pressure or electrons, in shell J.
2. Bins with upper edge <= 10^13.5 group shells greedily until each group holds >= 400 host-bound particles. A group
   never crosses the hydrodynamic edge (the first shell with lower edge >= the median of 2 h/R200c), 1 R200c or
   2 R200c.
3. Each shell or group J = [x_lo, x_hi) gets its volume-weighted mean radius and the host-bound fraction

$$\bar x_J = \frac{3}{4}\,\frac{x_{hi}^4 - x_{lo}^4}{x_{hi}^3 - x_{lo}^3},\qquad \phi_J = H_J/A_J,$$

$$x_{\rm cut} = \exp\!\Big[\ln \bar x_J + t\,\ln\frac{\bar x_{J+1}}{\bar x_J}\Big],\quad t = \frac{\phi_J - 0.32}{\phi_J - \phi_{J+1}}. \tag{17}$$

J is the first (`b32_crossing_rule` = `first`) or last index, among the groups with x-bar >= 0.3 and A_J > 0, at
which phi_J >= 0.32 and phi_{J+1} < 0.32. If there is no such crossing, the status is recorded as empty, above or
below, and no radius is invented.

The cuts actually applied are the FROZEN z = 0 radii of `radius_references.json`: `global_fixed` or `per_mass_bin`.
They are exact storage edges. The re-measured x_cut, with leave-one-fold-out values, is stored for comparison in
`radius_comparison.json`.

## 7. Scatter and covariance (Lau et al. 2025, eq. 26-29)

[`postrules.lau_covariance`]. For one fit bin, let S be the covariance fit shells. With `b24_global_fixed`, S runs
from the larger B24 edge of the two fields to the smaller last shell inside the two shared frozen cuts. Each halo
then has the vector

$$\mathbf y_h = \big[\ln p_{hk},\ \ln e_{hk}\big]_{k \in S}, \qquad
C = \frac{\sum_h w_h\, \mathbf r_h \mathbf r_h^{\rm T}}{W - \sum_h w_h^2/W}, \quad \mathbf r_h = \mathbf y_h - \boldsymbol\mu(l_h), \quad W = \sum_h w_h. \tag{18}$$

- Only haloes with every value positive enter ("complete case"); the excluded count is stored.
- mu(l) is the bin mean (`bin_mean`) or the kernel-localised linear regression on l = log10 M (`kllr`): a Gaussian
  kernel of width `kllr_width_dex`, with nodes every `kllr_node_step_dex` and linear interpolation between nodes.
- w_h is 1 (`scatter_covariance.weights` = `unit`) or the stacking weights.

**Particle-noise correction** (`noise_correction`). Per halo, the delta method gives the noise variance of ln f as
v_hk = var_hk / f_hk^2 (eq. 8 and 9). For the same shell of the two fields it gives the cross term
v^PE_hk ~ var^E_hk / e_hk^2. That cross term rests on the approximation sum y_p N_e,p ~ (Y/N_e) S2_e; see
`postrules.cross_noise_var`, `noise_cross_term`. Then

$$\mathcal N_{kk} = \frac{\sum_h w_h v_{hk} - \sum_h w_h^2 v_{hk}/W}{W - \sum_h w_h^2/W}, \qquad C_{\rm int,raw} = C - \mathcal N. \tag{19}$$

The noise matrix calligraphic N has these diagonal values and the same-shell P-n_e cross values; every other element is 0, because distinct shells
hold distinct particles.

**Intrinsic covariance.** C_int,raw can be indefinite. The covariance counts as determined when

$$N_{\rm eff} \ge m \cdot \dim \mathbf y, \qquad C_{\rm int} = \mathrm{psd\_repair}(C_{\rm int,raw}). \tag{20}$$

- m is `min_haloes_per_dimension`.
- `psd_repair` clips the eigenvalues below `psd_floor_relative` times the mean absolute diagonal, then rescales the
  diagonal back to the intrinsic variances.
- When the covariance is not determined, only sigma_int = sqrt(max(diag C_int,raw, 0)) is kept and the off-diagonal
  elements are NaN on purpose.
- Every element has a 64-block jackknife error.

## 8. Your own stacks (other bins, lower masses)

The runner's adaptive bins start at 10^12.7, but `fitting_inputs.hdf5` holds every measured halo down to
10^`log_mass_min`. A stack of any bin can be made with the runner's own functions. This is not laptop work: one
`read_rows` call decompresses the whole per-halo dataset (1.15 GB at z = 0, `BB SP_stackstats_speedup/RESULTS.json:
where_the_time_goes.profile_0077.read_rows_full_scan_cpu_s.dataset_storage_bytes`), so run it on the cluster.

```python
import sys, h5py, numpy as np
sys.path.insert(0, 'runner/fullsnap_production_v2')        # this package's runner copy
import postrules as R, physics as P
from prepare_inputs import read_rows
cfg = {'stacking': {}}                                      # code defaults = archived baseline (unit weights, mean)
with h5py.File('<output_root>/0077/fitting_inputs.hdf5', 'r') as f:
    logm = np.log10(f['haloes/m200c'][:]); block = f['haloes/block'][:]
    lo, hi = 12.0, 12.2
    rows = np.flatnonzero((logm >= lo - 1e-10) & (logm < hi - 1e-10))
    fine, coarse = f['edges'][:], f['fit_edges'][:]
    p35 = P.rebin_density(read_rows(f['P/a2ii'], rows), fine, coarse)          # eq. 8-9
    out = R.stack_with_errors(p35, logm[rows], lo, hi, block[rows], R.stacking_options(cfg), 'unit', n_boot=100,
                              rng=np.random.default_rng(1))                     # eq. 13-15
    mean, se_jk = out['full']['mean'], out['jk_se']['mean']
    counts = read_rows(f['counts/a2ii'], rows)
    edge = R.b24_edge(counts, fine, coarse, cut=1.4292318223876546)              # eq. 16, shared frozen P cut
```

Below 10^12.7 there are no frozen B32 radii: the per-mass-bin references start at 12.7 (`radius_references.json`).
Choose and document a cut, or re-measure B32 with `truncation.measure` (eq. 17).

## 9. Gas grid (2-halo term inputs)

[`gas_grid.py`; not used by the stacks]. Every retained gas particle of every chunk file is deposited with
interlaced cloud-in-cell weights on N^3 meshes of the box folded by F (positions taken modulo L/F), for each F in the
preset's `folds`. The weights are w_p = y_p (field `y_Mpc2`) or sigma_T N_e,p (`sigmaT_Ne_Mpc2`). Each file stores
sum_p w_p and

$$S2_a = \sum_p w_{a,p}^2, \qquad N_a(k) = A_F(k)\,S2_a / L^3, \tag{21}$$

which give the shot noise N_a(k) of a gas auto spectrum. Here A_F is the interlaced-CIC aliasing factor (-> 1 for
k << pi / H_F, H_F = L / (F N)). The `gas_grid.py` docstring defines the Fourier convention.

## References

- Braspenning J. et al. 2024, MNRAS 533, 2656, "The FLAMINGO project: galaxy clusters in comparison to X-ray
  observations" (B24 inner edge, section 5 above).
- Lau E. T. et al. 2025, ApJ 980, 122, Sec. II.4, eq. 26-29 (scatter and covariance of ln profiles, section 7).
- Farahi A. et al. 2022, KLLR, kernel-localised linear regression (the `kllr` option of section 7).
- Higham N. J. 1988, Linear Algebra Appl. 103, 103, nearest symmetric positive semi-definite matrix (`psd_repair`).
- Schaye J. et al. 2023, MNRAS 526, 4978, "The FLAMINGO project: cosmological hydrodynamical simulations for
  large-scale structure and galaxy cluster surveys".
