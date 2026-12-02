"""Small independent physical-contract tests; no simulation download needed.

The expensive scientific validation is R_final_methodology_20261019. These
checks protect units, ownership bookkeeping, finite projection and restarts.

Schema 3 (v2, 2026-11-18) adds: X-ray accumulation vs brute force, the merged-bin
rule, the Braspenning+24 inner edge, the first-crossing B32 and the 5e11 catalogue
selection on tiny synthetic data. Schema 4 (BB V1_v2_xray_grid_update, 2026-11-24) adds the class
SchemaFour: the fourth X-ray sum sum L_X n_e T against a particle loop, the exact X-ray-weighted pressure, and the
first three X-ray sums bitwise equal to a frozen copy of the schema-3 accumulation. The class MaasReproduction reproduces the BB
results (F2 recommended_binning, F4/G1 B24 edges, T9 first crossings) from the
real saved products; it runs only on STRW maas (it skips elsewhere). Since BB V1S_stage1_verify (2026-11-30) it also
reproduces the B32 cuts and B24 edges of the schema-5 v2 products (0077, 0057, 0037: runner recomputation = product = BB V0
own-code values), and each historical test whose input lived in the pre-v2 tree fullsnap_B32_no_recent_AGN_20261019 (deleted
by BB D1_disk_cleanup on 2026-11-30) skips with that reason. The class StackingR1 (BB
R1_postprocessing_weights_median_scatter, 2026-11-25) checks the post-processing options on synthetic data with known
answers: mass-flattening weights, weighted median/quantiles, jackknife/bootstrap errors, median and flattened fits,
the Lau+25 covariance and the prepare/analyse wiring. The class SchemaFive (BB S5_schema5, 2026-11-25) checks extraction
schema 5: sum L_X T dropped (the three kept X-ray sums bitwise a frozen schema-4 copy), the per-halo per-shell noise sums
S2_y = sum_p y_p^2 and S2_e = sum_p N_e,p^2 against particle loops (accumulate and a whole synthetic file task), their merge
and conservation, noise_var in the fitting inputs, the exact V^2 rebinning, the delta-method particle-noise correction of the
Lau+25 covariance (expectation and a Poisson-particle Monte Carlo), and the small-subset mass_flat_hist weights. The class
CovarianceC1 (BB C1_lau_covariance_fix, 2026-11-26) checks the same-shell P-n_e particle-noise cross term (shared-particle
Monte Carlo with a known intrinsic covariance: recovered within errors, PSD, |corr| <= 1; negative control: without the
cross term the S5 failure reappears), the PSD repair (known answers), the minimum halo count per dimension, the
stored-sum approximation and its storage-shell rebinning, and the new options.
Run locally with 2 threads: python -B test_contract.py
"""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import tempfile
import h5py
import numpy as np
from scipy.integrate import quad
import physics as P
import pipeline
import postprocess
import painting
import truncation as T
import prepare_inputs as I
import compare_snapshots as CS
import cleanup_checkpoints as CC
import postrules as R

_REAL_PROVENANCE = pipeline.provenance


def setUpModule():
    # Synthetic tests never open simulation files; the real provenance is
    # exercised by the maas gate (tests/H2_production_v2/code/gate_extract.py).
    pipeline.provenance = lambda cfg, snap: dict(synthetic=True, snapshot=snap)
    pipeline._IDENTITY_CACHE.clear()


def tearDownModule():
    pipeline.provenance = _REAL_PROVENANCE


class Contract(unittest.TestCase):
    def test_checkpoint_cleanup_requires_conservation_and_preserves_raw(self):
        for corrupt in (False, True, 'noise'):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as work, patch.object(pipeline, 'guard'):
                cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
                cfg['output_root'] = work
                root = Path(work)/'0001'; (root/'files').mkdir(parents=True)
                token = pipeline.identity(cfg, 1)[0]
                np.savez(root/'catalogue.npz', halo_index=[1, 2])
                with h5py.File(root/'fitting_inputs.hdf5', 'w') as f:
                    f['test'] = [1, 2]
                sources = {}
                for i, value in enumerate((2., 3.)):
                    path = root/'files'/f'file_{i:03d}.hdf5'
                    with h5py.File(path, 'w') as f:
                        f['rows'] = [i]
                        f['sums'] = np.ones((1, 2, 3, 1, 6, 2))*value
                        f['hsml_hist'] = np.ones((1, 2, 2, 3), dtype='u4')*int(value)
                        f['xray_sums'] = np.ones((1, 2, 3, 1, 3, 2))*value
                        f['noise_sums'] = np.ones((1, 2, 3, 1, 2, 2))*value**2
                    sources[path.name] = pipeline.sha(path)
                    pipeline.write_json(path.with_suffix('.json'), dict(identity=token, sha256=sources[path.name]))
                with h5py.File(root/'shell_sums.hdf5', 'w') as f:
                    f['sums'] = np.stack([np.ones((2, 3, 1, 6, 2))*2, np.ones((2, 3, 1, 6, 2))*3])
                    f['xray_sums'] = np.stack([np.ones((2, 3, 1, 3, 2))*2, np.ones((2, 3, 1, 3, 2))*3])
                    f['noise_sums'] = np.stack([np.ones((2, 3, 1, 2, 2))*4, np.ones((2, 3, 1, 2, 2))*(9.5 if corrupt == 'noise' else 9)])
                    f['hsml_hist'] = np.stack([np.ones((2, 2, 3), dtype='u8')*2,
                                              np.ones((2, 2, 3), dtype='u8')*(4 if corrupt is True else 3)])
                raw = pipeline.sha(root/'shell_sums.hdf5')
                pipeline.write_json(root/'catalogue.json', dict(identity=token, n_haloes=2))
                pipeline.write_json(root/'extraction_verification.json', dict(passed=True, sources=sources, merged_sha256=raw))
                pipeline.write_json(root/'radius_comparison.json', dict(
                    fitting_inputs_sha256=pipeline.sha(root/'fitting_inputs.hdf5'), catalogue_sha256=pipeline.sha(root/'catalogue.npz')))
                if corrupt:
                    with self.assertRaisesRegex(ValueError, 'conservation'):
                        CC.clean(cfg, 1)
                    self.assertEqual(len(list((root/'files').glob('*.hdf5'))), 2)
                else:
                    record = CC.clean(cfg, 1, verify_only=True)
                    self.assertTrue(record['passed'])
                    self.assertEqual(record['max_relative_noise_sum_difference'], 0.)
                    self.assertEqual(len(list((root/'files').glob('*.hdf5'))), 2)
                    (root/'files/file_000.hdf5').unlink()  # interruption after first verified removal
                    CC.clean(cfg, 1)
                    self.assertEqual(len(list((root/'files').glob('*.hdf5'))), 0)
                    self.assertEqual(len(list((root/'files').glob('*.json'))), 2)
                    self.assertEqual(pipeline.sha(root/'shell_sums.hdf5'), raw)
                    self.assertTrue(CC.clean(cfg, 1)['passed'])  # no particle reread on resume

    def test_refactored_fit_recovers_known_law_in_all_spatial_folds(self):
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        cfg['inner_edge_rule'] = dict(rule='production_strict_S400')  # historical strict mask (B24 tested below)
        fine, coarse = np.asarray(cfg['storage_edges']), np.asarray(cfg['fit_edges'])
        cat = dict(weight=np.ones(40), m200c=np.ones(40)*10**14.2, fold=np.arange(40)%4,
                   eps_over_r200c=np.ones(40)*.0001)
        for field, pars in [('P', [18., .5, 4.]), ('E', [4000., .8, 3.8])]:
            data = np.tile(P.shell_model(field, pars, fine), (40, 1))
            out = postprocess.fit_bin(cfg, field, 'global_fixed', 1.43, 14.1, 14.3, data,
                np.ones_like(data)*1000, np.ones((40, len(coarse)-1))*.001, cat, fine, coarse)
            self.assertTrue(out['passes_configured_gate'], out)
            np.testing.assert_allclose(out['parameters'], pars, rtol=1e-5)

    def test_cross_redshift_summary_excludes_sparse_support_from_both_means(self):
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        ref = T.references(cfg)
        products = []
        for snap, z in [(74, .15), (17, 3.)]:
            bins = {}
            for i, b in enumerate(ref['per_mass_bin']):
                bins[b['label']] = dict(n_haloes=100 if snap == 74 or i < 5 else 2,
                    **{f: dict(status='ok', cut=b[f]['raw']*1.1, radius_change_percent=10.) for f in ('P', 'E')})
            products.append(dict(snapshot=snap, redshift=z, radius_references=ref,
                                 measured=dict(bins=bins), curves=[]))
        result = CS.summarize(products)
        self.assertEqual(len(result['common_mass_labels']['P']), 5)
        for value in result['shared_on_common_support']:
            self.assertAlmostEqual(value['cut']/value['matched_fixed_cut'], 1.1)

    def test_both_fixed_policies_use_exact_edges_and_original_values(self):
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        ref = T.references(cfg)
        for field in ('P', 'E'):
            for b in ref['per_mass_bin']:
                for scheme in T.FIXED:
                    cut = T.radius_for_bin(ref, {}, scheme, b['label'], field)
                    fraction = T.shell_fraction(cfg['storage_edges'], cut)
                    self.assertTrue(np.all((fraction == 0) | (fraction == 1)))
                self.assertEqual(T.radius_for_bin(ref, {}, 'per_mass_bin', b['label'], field), b[field]['raw'])
                self.assertEqual(T.radius_for_bin(ref, {}, 'global_fixed', b['label'], field), ref['global_fixed'][field])

    def test_missing_mass_support_gets_matched_fixed_control(self):
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        ref = T.references(cfg)
        labels = ref['per_mass_bin'][:3]
        measured = {b['label']: {'P': dict(cut=1.1*b['P']['raw'], status='ok')} for b in labels}
        result = T.shared_radius(ref, measured, 'P')
        self.assertFalse(result['complete_mass_support'])
        self.assertLess(result['covered_original_weight'], 1)
        self.assertAlmostEqual(result['cut']/result['matched_fixed_cut'], 1.1)

    def test_median_is_upper_order_statistic_and_empty_is_nan(self):
        h = np.array([[1, 1, 0], [0, 0, 0]])
        got = I.histogram_median(h, [1., 2., 4., 8.])
        self.assertEqual(got[0], np.sqrt(8.))
        self.assertTrue(np.isnan(got[1]))

    def test_prepared_fixed_views_match_direct_particle_budgets_and_survive_failed_fit(self):
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        ref = T.references(cfg)
        edges = np.asarray(cfg['storage_edges'])
        rng = np.random.default_rng(17)
        x = rng.uniform(0, 6, 700)
        data = dict(Masses=rng.uniform(.5, 2, len(x)), Densities=np.ones(len(x))*2,
            ElectronNumberDensities=np.ones(len(x))*3, ComptonYParameters=rng.uniform(1, 3, len(x)),
            Temperatures=np.ones(len(x))*1e6, SmoothingLengths=np.ones(len(x))*.01,
            recently_heated=np.zeros(len(x), bool))
        sums, hist = pipeline.accumulate(data, np.full(len(x), -1), 7, np.ones(len(x), bool),
                                         x, edges, cfg['hsml_edges'], 1.)
        cat = {k: np.ones(2) for k in ['r200c', 'r200m', 'r500c', 'ne_scale', 'weight', 'block', 'fold', 'eps_over_r200c']}
        cat.update(m200c=np.ones(2)*10**14.2, p200=np.ones(2)*P.PE_PER_Y_VOLUME,
                   halo_index=np.array([7, 8]), fold=np.array([0, 1]), eps_over_r200c=np.ones(2)*.001)
        with tempfile.TemporaryDirectory() as work, patch.object(pipeline, 'guard'):
            root = Path(work)/'0001'; root.mkdir()
            np.savez(root/'catalogue.npz', **cat)
            with h5py.File(root/'shell_sums.hdf5', 'w') as f:
                f['sums'] = np.stack([sums, sums])
                f['hsml_hist'] = np.stack([hist, hist])
            rawsha = pipeline.sha(root/'shell_sums.hdf5')
            I.make_basis(cfg, root, cat, dict(identity='test', redshift=2), dict(merged_sha256=rawsha))
            with h5py.File(root/'fitting_inputs.hdf5', 'r+') as f:
                measured = I.measurements(cfg, f, ref)
                curves = I.save_views(cfg, f, ref, measured)
                for scheme in T.FIXED:
                    for field in ('P', 'E'):
                        cut = f[f'views/{scheme}/{field}/cut_R200c'][0]
                        q = data['ComptonYParameters'] if field == 'P' else data['ElectronNumberDensities']*data['Masses']/data['Densities']
                        self.assertAlmostEqual(f[f'views/{scheme}/{field}/integral_physical'][0], q[x < cut].sum(), places=10)
                self.assertTrue(curves)
            before = pipeline.sha(root/'fitting_inputs.hdf5')
            cfg['output_root'] = work
            comparison = dict(radius_references=ref, measured=measured, redshift=2,
                              fitting_inputs_sha256=before, raw_sha256=rawsha,
                              catalogue_sha256=pipeline.sha(root/'catalogue.npz'))
            with patch.object(P, 'fit_profile', side_effect=ValueError('deliberate test failure')):
                for scheme in T.FIXED:
                    out = postprocess.analyse_one(cfg, 1, scheme, comparison)
                    self.assertEqual(out['status'], 'DO_NOT_PAINT')
                    self.assertTrue(out['failures'])
            self.assertEqual(before, pipeline.sha(root/'fitting_inputs.hdf5'))

    def test_painting_preserves_global_and_piecewise_per_bin_cut(self):
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        ref = T.references(cfg)
        records = [dict(field='P', node_log_mass=m, parameters=[18., .5, 4.], B32=1.5) for m in [13., 14., 15.]]
        product = dict(records=records, radius_references=ref, measured_radii={}, truncation_scheme='global_fixed')
        for mass in [13.1, 13.8, 14.2]:
            _, cut = painting.profile(product, 'P', mass, [.1])
            self.assertEqual(cut, ref['global_fixed']['P'])
        product['truncation_scheme'] = 'per_mass_bin'
        for b in ref['per_mass_bin'][3:7]:
            mass = (b['log_mass_low']+b['log_mass_high'])/2
            _, cut = painting.profile(product, 'P', mass, [.1])
            self.assertEqual(cut, b['P']['raw'])

    def test_additive_ownership_phase_budget(self):
        x = np.array([.2, .4, .8, 1.1, 1.2, 1.6])
        data = dict(Masses=np.arange(1., 7.), Densities=np.ones(6)*2,
                    ElectronNumberDensities=np.ones(6)*3, ComptonYParameters=np.arange(6.),
                    Temperatures=np.ones(6)*1e6, SmoothingLengths=np.ones(6)*.01,
                    recently_heated=np.array([False, True, False, True, False, False]))
        edges = np.array([0., .5, 1., 2.])
        keep = np.array([True, False, True, False, True, False])
        host = np.array([7, 7, 9, 9, -1, -1])
        sums, hist = pipeline.accumulate(data, host, 7, keep, x, edges, np.geomspace(.001, 1., 20), 1.)
        # Independent direct particle sum, with all 12 categories recombined.
        retained = ~data['recently_heated']
        np.testing.assert_allclose(sums[:, :, :, 3].sum((0, 1, 2)), np.histogram(x[retained], edges, weights=data['ComptonYParameters'][retained])[0])
        self.assertEqual(sums.shape[2], 1)
        self.assertEqual(hist[0].sum(), 4)
        self.assertEqual(hist[1].sum(), 3)
        self.assertEqual(sums[:, 0, :, 0].sum(), 1)
        self.assertEqual(sums[:, 2, :, 0].sum(), 2)
        self.assertEqual(sums[0, :, 0, 4].sum(), 3/2*(1+3+5))

    def test_exact_volume_coarsening(self):
        edges = np.array([0., .2, .5, 1., 2.])
        fine = np.array([4., 3., 2., 1.])
        coarse = edges[[0, 2, 4]]
        rebinned = P.rebin_density(fine, edges, coarse)
        self.assertAlmostEqual(P.integral(edges, fine, 2), P.integral(coarse, rebinned, 2))
        with self.assertRaises(ValueError):
            P.rebin_density(fine, edges, np.array([0., .3, 2.]))

    def test_finite_uniform_sphere_column(self):
        r = np.array([0., .3, 1., 1.49, 1.5, 2.])
        got = P.column(np.array([0., 1., 2.]), np.array([7., 7.]), r, 1.5)
        expected = 14*np.sqrt(np.maximum(1.5**2-r*r, 0.))
        np.testing.assert_allclose(got, expected, atol=1e-14)
        # Integral of the projected sphere is its 3D volume integral.
        projected = quad(lambda b: 2*np.pi*b*P.column(np.array([0., 1., 2.]), [7., 7.], [b], 1.5)[0], 0, 1.5)[0]
        self.assertAlmostEqual(projected/P.integral(np.array([0., 1., 2.]), [7., 7.], 1.5), 1., places=11)

    def test_shell_quadrature_independent(self):
        edges = np.array([0., .04, .1, .5, 1., 1.7, 4.])
        for field, pars in [('P', [18., .5, 4.]), ('E', [4000., .8, 3.8])]:
            model = P.shell_model(field, pars, edges)
            for i in range(1, len(model)):
                q = 3*quad(lambda x: P.shape(field, x, pars)*x*x, edges[i], edges[i+1], epsabs=1e-9)[0]/(edges[i+1]**3-edges[i]**3)
                self.assertAlmostEqual(model[i]/q, 1., places=11)

    def test_b32_uses_bound_over_all_last_crossing(self):
        edges = np.array([0., .5, 1., 1.5, 2., 3.])
        bound = np.array([.9, .5, .2, .6, .1])
        rt = P.b32(edges, bound, np.ones(5))
        self.assertGreater(rt, 1.5)
        with self.assertRaises(ValueError):
            P.b32(edges, np.ones(5), np.ones(5))

    def test_mass_interpolation_and_endpoint_guard(self):
        nodes = np.array([13., 14., 15.])
        profiles = np.array([[1., 9.], [2., 4.], [5., 3.]])
        q = P.mass_interpolate(nodes, profiles, np.linspace(13., 15., 101))
        self.assertTrue(np.all(q > 0))
        self.assertLessEqual(q[:, 0].max(), 5.+1e-12)
        with self.assertRaises(ValueError):
            P.mass_interpolate(nodes, profiles, 15.4)

    def test_no_implicit_mass_signal_weights(self):
        mean, _ = P.mean_scatter(np.array([[1., 4.], [3., 2.]]), [1., 3.])
        np.testing.assert_allclose(mean, [2.5, 2.5])

    def test_mask_never_changes_stack_members(self):
        cfg = dict(strict_particle_min=20, hsml_factor=2., softening_factor=4., x_min=.04,
                   lowmass_stack_particles=400, inner_edge_rule=dict(rule='production_strict_S400'))
        edges = np.array([0., .1, .2, .5])
        counts = np.array([[100, 100, 100], [0, 100, 100]])
        mask = postprocess.trusted_mask(cfg, edges, counts, np.ones((2, 3))*.02, np.array([.001, .001]), False)
        np.testing.assert_array_equal(mask, [False, True, True])

    def test_painting_is_cut_inside_los(self):
        rows = [dict(field='P', node_log_mass=m, parameters=[18., .5, 4.], B32=1.5) for m in [13., 14., 15.]]
        product = dict(records=rows)
        values, rt = painting.profile(product, 'P', 14., [.1, 1., 1.5, 2.])
        self.assertTrue(np.all(values[:2] > 0))
        np.testing.assert_array_equal(values[2:], [0., 0.])
        columns, _ = painting.projected(product, 'P', 14., [1., 1.5, 2.])
        self.assertGreater(columns[0], 0)
        np.testing.assert_array_equal(columns[1:], [0., 0.])

    def test_postprocessing_does_not_invalidate_particle_cache(self):
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        baseline = pipeline.identity(cfg, 77)[0]
        cfg['pressure_fit_extent'] = '2R'
        cfg['tolerance_percent'] = 2.
        self.assertEqual(baseline, pipeline.identity(cfg, 77)[0])
        cfg['storage_edges'] = cfg['storage_edges']+[7.]
        self.assertNotEqual(baseline, pipeline.identity(cfg, 77)[0])

    def test_frac95_changes_mask_but_not_population(self):
        cfg = dict(strict_particle_min=20, hsml_factor=2., softening_factor=4., x_min=.04,
                   lowmass_stack_particles=400, resolution_fraction=.95,
                   inner_edge_rule=dict(rule='production_strict_S400'))
        counts = np.ones((20, 2))*100
        counts[0, 1] = 0
        edges = np.array([0., .1, .2])
        out = postprocess.trusted_mask(cfg, edges, counts, np.ones((20, 2))*.02, np.ones(20)*.001, False)
        np.testing.assert_array_equal(out, [False, True])
        cfg['resolution_fraction'] = 1.
        strict = postprocess.trusted_mask(cfg, edges, counts, np.ones((20, 2))*.02, np.ones(20)*.001, False)
        np.testing.assert_array_equal(strict, [False, False])


def synthetic_file_fixture(seed=11):
    """Tiny synthetic file task (6 cells along x, read order != cell-id order, 9 haloes, 3 painted competitors,
    HBT membership with hosts) used by the H3 multi-pass test and the schema-5 noise-sum brute force."""
    from types import SimpleNamespace
    rng = np.random.default_rng(seed)
    n_cell, size, n_h = 6, 10., 9
    offsets = np.array([3, 0, 5, 1, 4, 2])                  # read order differs from cell-id order
    counts = rng.integers(40, 80, n_cell)
    by_off = np.argsort(offsets)
    start = np.zeros(n_cell, np.int64)
    start[by_off] = np.concatenate([[0], np.cumsum(counts[by_off])[:-1]])
    total = int(counts.sum())
    centres = np.stack([size*(np.arange(n_cell)+.5), np.full(n_cell, 5.), np.full(n_cell, 5.)], 1)
    coords = np.zeros((total, 3))
    for c in range(n_cell):
        coords[start[c]:start[c]+counts[c]] = centres[c]+rng.uniform(-size/2, size/2, (counts[c], 3))
    parts = dict(Coordinates=coords, Masses=rng.uniform(.5, 2, total), Densities=rng.uniform(1, 3, total),
                 ElectronNumberDensities=rng.uniform(1, 5, total), ComptonYParameters=rng.uniform(1, 3, total),
                 Temperatures=10**rng.uniform(3.5, 8, total), SmoothingLengths=rng.uniform(.01, .5, total),
                 recently_heated=rng.random(total) < .1)
    lx = 10**rng.uniform(36, 41, total)
    sfr = np.where(rng.random(total) < .2, rng.uniform(.01, 1, total), 0.)
    hc = np.stack([rng.uniform(0, n_cell*size, n_h), rng.uniform(2, 8, n_h), rng.uniform(2, 8, n_h)], 1)
    r200 = rng.uniform(.6, 1.6, n_h)                       # 6 R200c reaches 1-3 cells along x
    rows = {c: np.flatnonzero(np.abs(hc[:, 0]-centres[c, 0]) < size/2+6*r200) for c in range(n_cell)}
    csr_cells = np.array([c for c in range(n_cell) if len(rows[c])], np.int64)
    cat = dict(csr_cells=csr_cells, csr_ptr=np.concatenate([[0], np.cumsum([len(rows[c]) for c in csr_cells])]),
               csr_halo=np.concatenate([rows[c] for c in csr_cells]), r200c=r200, centre_cmpc=hc,
               centre_mpc=hc, soap_row=np.arange(n_h), halo_index=np.arange(n_h)+1000)
    pop = dict(halo_index=np.array([1000, 1003, 5000]), centre_mpc=np.vstack([hc[[0, 3]], [[31., 5., 5.]]]),
               r200c=np.array([r200[0], r200[3], 1.2]))
    mmap = dict(id=np.array([100, 101, 102]), host_row=np.array([0, 3, 7]))
    member = rng.choice([-1, 100, 101, 102], total)

    class Snap:
        a, box_size_cmpc, xray_meta = 1., n_cell*size, {}
        cell_file, cell_offset, cell_centres_cmpc = np.zeros(n_cell, np.int64), start, centres

        def __init__(self):
            self.counts = counts

        def read_order(self, cells):
            cells = np.asarray(cells, np.int64)
            return cells[np.argsort(offsets[cells], kind='stable')]

        def _chunk(self, file_id):
            return {'PartType0/Masses': np.zeros(total)}

        def read_cell(self, c, heating=None):
            return {k: v[start[c]:start[c]+counts[c]] for k, v in parts.items()}

        def read_xray(self, c):
            return lx[start[c]:start[c]+counts[c]], sfr[start[c]:start[c]+counts[c]]

        def close(self):
            pass

    def write_membership(work):
        with h5py.File(Path(work)/'membership_0077.0.hdf5', 'w') as f:
            f['PartType0/GroupNr_bound'] = member
    return SimpleNamespace(n_cell=n_cell, size=size, counts=counts, start=start, parts=parts, lx=lx, sfr=sfr, rows=rows,
                           cat=cat, pop=pop, mmap=mmap, member=member, Snap=Snap, write_membership=write_membership)


def run_synthetic_file_task(fx, base_cfg, work, name, gib):
    """pipeline.extract_file of the synthetic file 0 in root work/name with scratch_batch_GiB = gib.
    Returns (receipt, {rows, sums, xray_sums, noise_sums, hsml_hist})."""
    from types import SimpleNamespace
    work = Path(work)
    root = work/name
    (root/'files').mkdir(parents=True)
    np.savez(root/'catalogue.npz', **fx.cat)
    np.savez(root/'painted_neighbours.npz', **fx.pop)
    np.savez(root/'membership_map.npz', **fx.mmap)
    (root/'catalogue.json').write_text(json.dumps(dict(identity='ID', heating={})))
    cfg = dict(base_cfg, scratch_root=str(work/'scratch'), scratch_batch_GiB=gib)
    with patch.object(pipeline, 'output', lambda c, s, root=root: root), \
            patch.object(pipeline, 'identity', lambda c, s: ('ID', {})), \
            patch.object(pipeline, 'snapshot', lambda c, s: fx.Snap()), \
            patch.object(pipeline, 'paths', lambda c, s: (None, None, work)), \
            patch.object(pipeline, 'guard', lambda: None), \
            patch.object(pipeline.shutil, 'disk_usage', lambda p: SimpleNamespace(free=2**50)):
        r = pipeline.extract_file((cfg, 77, 0))
    with h5py.File(root/'files'/'file_000.hdf5', 'r') as f:
        return r, {k: f[k][:] for k in ('rows', 'sums', 'xray_sums', 'noise_sums', 'hsml_hist')}


class SchemaThree(unittest.TestCase):
    """Schema-3 additions on tiny synthetic data (laptop-safe)."""

    def setUp(self):
        self.cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        self.edges = np.asarray(self.cfg['storage_edges'])
        self.fit = np.asarray(self.cfg['fit_edges'])

    def particles(self, n=900, seed=3):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 6, n)
        data = dict(Masses=rng.uniform(.5, 2, n), Densities=rng.uniform(1, 3, n),
                    ElectronNumberDensities=rng.uniform(1, 5, n)*1e70, ComptonYParameters=rng.uniform(1, 3, n),
                    Temperatures=10**rng.uniform(3.5, 8, n), SmoothingLengths=rng.uniform(.002, .05, n),
                    recently_heated=rng.random(n) < .1, lx=10**rng.uniform(36, 41, n),
                    sfr=np.where(rng.random(n) < .2, rng.uniform(.01, 1, n), -rng.uniform(0, 1, n)))
        host = rng.choice([-1, 7, 9], n)
        keep = rng.random(n) < .8
        return data, host, keep, x

    def test_accumulate_xray_matches_bruteforce_and_leaves_production_sums_unchanged(self):
        data, host, keep, x = self.particles()
        got = pipeline.accumulate_xray(data, host, 7, keep, x, self.edges, self.cfg['xray'])
        self.assertEqual(got.shape, (2, 3, 1, 3, len(self.edges)-1))     # schema 5: sum L, sum L n_e, sum L n_e T
        want = np.zeros_like(got)
        for i in range(len(x)):          # explicit particle loop, independent of the vectorised code
            if data['recently_heated'][i] or data['sfr'][i] > 0 or data['Temperatures'][i] < 1e5:
                continue
            j = min(int(np.searchsorted(self.edges, x[i], side='right'))-1, len(self.edges)-2)
            o = 0 if keep[i] else 1
            b = 0 if host[i] == 7 else (2 if host[i] < 0 else 1)
            L = data['lx'][i]
            want[o, b, 0, 0, j] += L
            want[o, b, 0, 1, j] += L*data['ElectronNumberDensities'][i]
            want[o, b, 0, 2, j] += L*data['ElectronNumberDensities'][i]*data['Temperatures'][i]
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)
        self.assertGreater(np.count_nonzero(got[:, :, 0, 0]), 10)
        # the six production quantities and histograms are bit-for-bit unchanged by the extra fields
        plain = {k: v for k, v in data.items() if k not in ('lx', 'sfr')}
        a = pipeline.accumulate(plain, host, 7, keep, x, self.edges, self.cfg['hsml_edges'], 1.)
        b = pipeline.accumulate(data, host, 7, keep, x, self.edges, self.cfg['hsml_edges'], 1.)
        self.assertTrue(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
        # hot-phase L_X never exceeds the retained total
        retained = ~data['recently_heated']
        self.assertLessEqual(got[:, :, 0, 0].sum(), data['lx'][retained].sum()*(1+1e-12))

    def test_lowmass_catalogue_selection(self):
        sel = pipeline.central_selection(self.cfg)
        m = np.array([10**11.69, 10**11.7, 5.1e11, 10**12.5, 6.6e12, 1e15, 1e13, 1e13])
        d = dict(is_central=np.array([1, 1, 1, 1, 1, 1, 0, 1]), m200c_msun=m,
                 r_200_crit_mpc=np.array([.2, .2, .2, .3, .5, 2., .6, 0.]))
        np.testing.assert_array_equal(sel(d), [False, True, True, True, True, True, False, False])
        np.testing.assert_array_equal(pipeline.painted_mask(self.cfg, m), m >= 6.6e12)
        self.assertEqual(self.cfg['paint_mass_min_Msun'], 6.6e12)
        old = dict(self.cfg, log_mass_min=12.5)
        np.testing.assert_array_equal(pipeline.central_selection(old)(d), [False, False, False, True, True, True, False, False])
        bad = dict(self.cfg, log_mass_min=13.)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/'c.json'
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'painted competitor'):
                pipeline.load_config(path)

    def test_first_crossing_b32_differs_from_last_only_with_a_second_drop(self):
        edges = self.edges[np.searchsorted(self.edges, 0.):np.searchsorted(self.edges, 4.)+1]
        xm = .75*(edges[1:]**4-edges[:-1]**4)/(edges[1:]**3-edges[:-1]**3)
        frac = np.clip(1.2-0.7*xm, .01, 1)                     # single smooth drop through 0.32 at x = 1.257
        bump = frac.copy()
        bump[(xm > 2.6) & (xm < 3.)] = .5                        # a bound companion: rise and second drop
        for f, n_down in ((frac, 1), (bump, 2)):
            first = T.measure(edges, f, np.ones_like(f), np.ones_like(f)*1e3, rule='first')
            last = T.measure(edges, f, np.ones_like(f), np.ones_like(f)*1e3, rule='last')
            self.assertEqual(first['n_downcrossings'], n_down)
            self.assertAlmostEqual(first['cut'], first['first'])
            self.assertAlmostEqual(last['cut'], last['last'])
            self.assertAlmostEqual(first['first'], last['first'])
            self.assertTrue(1.2 < first['cut'] < 1.32)
        self.assertGreater(last['cut'], 2.6)
        with self.assertRaises(ValueError):
            T.measure(edges, frac, np.ones_like(frac), np.ones_like(frac), rule='middle')

    def test_b24_inner_edge(self):
        fine, fit = self.edges, self.fit
        rng = np.random.default_rng(5)
        n = 50
        counts35 = np.full((n, len(fit)-1), 30.)
        counts35[:, :6] = 0                               # shells 0-5 empty for every halo
        counts35[:9, 6] = 0                               # shell 6: 18 % empty -> fails
        counts35[:8, 7] = 0                               # shell 7: 16 % empty -> passes (<= 16 %)
        counts35[:20, 3] = 30                             # shell 3 non-empty for 40 %: still fails
        # place the fit-shell counts in their first storage shell (exact coarsening is volume-additive)
        k_of = R.storage_fit_map(fine, fit)
        counts = np.zeros((n, len(fine)-1))
        for k in range(len(fit)-1):
            j = int(np.flatnonzero(k_of == k)[0])
            counts[:, j] = counts35[:, k]
        e = R.b24_edge(counts, fine, fit, 1.4292318223876546)
        self.assertEqual(e['k'], 7)
        self.assertEqual(e['edge'], fit[7])
        self.assertEqual(e['kc'], 25)                     # shell 25 (1.1516-1.34) is the last inside the shared cut
        np.testing.assert_allclose(e['empty_fraction'][6:8], [.18, .16])
        counts35[:9, 20] = 0                               # a failing shell further out moves the edge outward
        counts[:, int(np.flatnonzero(k_of == 20)[0])] = counts35[:, 20]
        self.assertEqual(R.b24_edge(counts, fine, fit, 1.4292318223876546)['k'], 21)
        # postprocess.trusted_mask applies the same rule on per-halo fit-shell counts
        mask = postprocess.trusted_mask(self.cfg, fit, R.P.rebin_density(counts/R.P.volume(fine), fine, fit)*R.P.volume(fit),
                                        None, np.ones(n)*1e-3, False, 1.4292318223876546)
        self.assertEqual(int(np.flatnonzero(mask)[0]), 21)
        self.assertEqual(int(np.flatnonzero(mask)[-1]), 25)
        self.assertIsNone(R.first_edge(np.zeros(30, bool), 25))

    def test_open_halo_slot_plan(self):
        order = np.array([10, 11, 12, 13])
        cell_rows = {10: np.array([0, 1]), 11: np.array([1, 2]), 12: np.array([0, 3]), 13: np.array([4])}
        (subset, last, peak), = pipeline._plan_passes(order, cell_rows, np.arange(5), capacity=10)
        self.assertEqual(peak, 3)                       # haloes 0, 1, 2 open together at cell 11 (0 stays open to 12)
        self.assertEqual(last, {0: 2, 1: 1, 2: 1, 3: 2, 4: 3})
        passes = pipeline._plan_passes(order, cell_rows, np.arange(5), capacity=2)
        self.assertTrue(all(pk <= 2 for _, _, pk in passes))
        self.assertEqual(sorted(h for sub, _, _ in passes for h in sub), list(range(5)))

    def test_extract_file_multi_pass_equals_single_pass(self):
        """H3 review (2026-11-18): when the open haloes of a file exceed the slot capacity, extract_file splits them
        into passes. Each pass must release a halo's slot at its last cell IN THAT PASS, and the products must be
        bit-identical to one pass. The H2 code (pipeline.py sha256 20e1f31e...) used the full-file release positions
        inside passes and raised 'Haloes left open' or popped an empty free-slot list."""
        fx = synthetic_file_fixture()
        with tempfile.TemporaryDirectory(dir='/tmp') as work:
            work = Path(work)
            fx.write_membership(work)
            results = {name: run_synthetic_file_task(fx, self.cfg, work, name, gib)
                       for name, gib in (('single', 6.), ('two', 2*664176/2**30), ('one', 1e-9))}
        self.assertEqual(results['single'][0]['passes'], 1)
        self.assertGreater(results['single'][0]['slots'], 2)
        self.assertGreater(results['single'][1]['sums'][..., 0, :].sum(), 0)
        for name in ('two', 'one'):
            self.assertGreater(results[name][0]['passes'], 1)
            self.assertGreater(results[name][0]['cells_read'], results['single'][0]['cells_read'])
            for k, v in results['single'][1].items():
                self.assertTrue(np.array_equal(v, results[name][1][k]), f'{name}: {k} differs from the single pass')

    def test_block_row_reader_equals_fancy_indexing(self):
        with tempfile.TemporaryDirectory() as work:
            with h5py.File(Path(work)/'x.h5', 'w') as f:
                f.create_dataset('d', data=np.arange(1300*3.).reshape(1300, 3), chunks=(128, 3))
                rows = np.sort(np.random.default_rng(1).choice(1300, 211, replace=False))
                np.testing.assert_array_equal(I.read_rows(f['d'], rows, block=100), f['d'][rows])
                self.assertEqual(I.read_rows(f['d'], rows[:0]).shape, (0, 3))

    def synthetic_sums(self, seed=11):
        """Population with a steep mass function: sparse top bins. Profiles = power law x lognormal scatter."""
        rng = np.random.default_rng(seed)
        logm = 12.7+rng.exponential(.35, 6000)
        logm = logm[logm < 15.45]
        n = len(logm)
        block = rng.integers(0, 64, n)
        xm = .75*(self.edges[1:]**4-self.edges[:-1]**4)/np.maximum(self.edges[1:]**3-self.edges[:-1]**3, 1e-300)
        base = np.where(xm > 0, (xm+.01)**-2., 0)
        scatter = np.exp(rng.normal(0, .25, (n, 1)))*np.exp(rng.normal(0, .1, (n, len(xm))))
        prof = np.stack([base*scatter, .5*base*scatter], axis=1)
        counts = np.full((n, len(xm)), 500.)
        sm = np.full((n, len(self.fit)-1), 1e-3)
        eps = np.full(n, 1e-3)
        sums = R.finish_sums(R.build_sums(logm, block, prof, self.edges, self.fit, counts, sm, eps, self.cfg))
        return sums, logm, block, prof

    def test_merged_bin_rule_reproduces_bruteforce_jackknife(self):
        sums, logm, block, prof = self.synthetic_sums()
        cuts = (1.4292318223876546, 1.434838668836682)
        bins = R.adaptive_bins(sums, cuts, self.cfg)
        asc = sorted(bins, key=lambda r: r['lo'])
        self.assertEqual(asc[0]['lo'], 12.7)
        self.assertTrue(all(abs(a['hi']-b['lo']) < 1e-9 for a, b in zip(asc[:-1], asc[1:])))
        top = asc[-1]
        self.assertGreater(top['hi']-top['lo'], .2+1e-9)        # the sparse top bin is merged
        V = R.P.volume(self.edges)
        for r in bins:                                          # brute-force jackknife of each chosen bin
            rows = (logm >= r['lo']-1e-10) & (logm < r['hi']-1e-10)
            self.assertEqual(rows.sum(), r['n'])
            self.assertAlmostEqual(logm[rows].mean(), r['node'], places=12)
            lo, hi = self.edges[:-1], self.edges[1:]
            band = (lo >= .5185-1e-4) & (hi <= 1+1e-6)
            for d, ds in enumerate(('P/a2ii', 'E/a2ii')):
                F = lambda take: (prof[take][:, d][:, band]*V[band]).sum()/V[band].sum()/take.sum()  # noqa: E731
                groups = [g for g in range(64) if (rows & (block == g)).any() and (rows & (block != g)).any()]
                th = np.array([F(rows & (block != g)) for g in groups])
                G = len(th)
                rel = np.sqrt((G-1)/G*np.sum((th-th.mean())**2))/F(rows)
                self.assertAlmostEqual(rel, r[ds]['rel']['middle'], places=10)
            if r['status'] == 'pass':
                self.assertTrue(all(r[ds]['rel'][b] < .01 for ds in ('P/a2ii', 'E/a2ii') for b in ('middle', 'full')))
        # narrower candidates of the merged top bin were tried and failed
        self.assertTrue(all(not t['passes'] for t in top['tried'][:-1]))
        s = R.binning_summary(bins)
        self.assertEqual(s['bin_edges_log10M'][-1], top['hi'])
        self.assertEqual(s['top_bin'], [top['lo'], top['hi']])


# sha256 of the float64 bytes of the 102 schema-3 storage edges before BB K4 (101 shells, central sphere [0, 0.025)).
OLD_STORAGE_SHA256 = 'd4dbbf89e9fe9dfd71fcbd0eef341cc82fec81a074571b0051c1488ccc5cb511'
# Inner edges inside 0.025 (BB T1_inner16, 2026-11-24 UTC: Braspenning+24 16 % rule, 0.025/q^k, k = 1..8, down to 0.006974;
# BB K4 had 13, k = 1..13, down to 0.003140, by the median >= 1 particle rule).
N_INNER_EDGES = 8
# The five K4 edges k = 9..13 that T1 removed (exact float64 values of the pre-T1 config) and the sha256 of the float64
# bytes of the 115 pre-T1 (K4/V1, schema 4) storage edges.
K4_EXTRA_EDGES = (0.003140230075420069, 0.003683557981010377, 0.004320893397484633, 0.005068501662977814,
                  0.005945462371870567)
K4_STORAGE_SHA256 = '514a0babb1c28c9c4974c5c2e4abc655ff80a373c46bd6e40beeeadf3682c3c6'


def schema3_accumulate_xray(data, member_host, host_row, keep, x, edges, xray):
    """FROZEN copy of the schema-3 pipeline.accumulate_xray body (pipeline.py sha256 56bc2dcc..., BB K4 receipt),
    kept here only to prove that later schemas leave sum L_X and sum L_X n_e bitwise unchanged."""
    import xray_io as X
    retained = ~np.asarray(data['recently_heated'], bool)
    hot = retained & X.hot_phase(data['sfr'], data['Temperatures'], xray['hot_phase']['sfr_max'],
                                 xray['hot_phase']['temperature_min_K'])
    nb = len(edges)-1
    x = np.asarray(x)[hot]
    shell = np.minimum(np.searchsorted(edges, x, side='right')-1, nb-1)
    member_host, keep = np.asarray(member_host)[hot], np.asarray(keep)[hot]
    binding = np.where(member_host == host_row, 0, np.where(member_host < 0, 2, 1))
    code = ((~keep).astype(int)*3+binding)*nb+shell
    lx = np.asarray(data['lx'])[hot]
    quantities = [lx, lx*np.asarray(data['ElectronNumberDensities'])[hot], lx*np.asarray(data['Temperatures'])[hot]]
    return np.stack([np.bincount(code, weights=q, minlength=2*3*nb).reshape(2, 3, 1, nb) for q in quantities], axis=-2)


def schema4_accumulate_xray(data, member_host, host_row, keep, x, edges, xray):
    """FROZEN copy of the schema-4 pipeline.accumulate_xray body (pipeline.py sha256 b9a9e2e4..., R1 receipt; four sums
    sum L, sum L n_e, sum L T, sum L n_e T), kept only to prove that schema 5 keeps its columns 0, 1, 3 bitwise."""
    import xray_io as X
    retained = ~np.asarray(data['recently_heated'], bool)
    hot = retained & X.hot_phase(data['sfr'], data['Temperatures'], xray['hot_phase']['sfr_max'],
                                 xray['hot_phase']['temperature_min_K'])
    nb = len(edges)-1
    x = np.asarray(x)[hot]
    shell = np.minimum(np.searchsorted(edges, x, side='right')-1, nb-1)
    member_host, keep = np.asarray(member_host)[hot], np.asarray(keep)[hot]
    binding = np.where(member_host == host_row, 0, np.where(member_host < 0, 2, 1))
    code = ((~keep).astype(int)*3+binding)*nb+shell
    lx = np.asarray(data['lx'])[hot]
    lx_ne = lx*np.asarray(data['ElectronNumberDensities'])[hot]
    quantities = [lx, lx_ne, lx*np.asarray(data['Temperatures'])[hot], lx_ne*np.asarray(data['Temperatures'])[hot]]
    return np.stack([np.bincount(code, weights=q, minlength=2*3*nb).reshape(2, 3, 1, nb) for q in quantities], axis=-2)


def schema4_accumulate(data, member_host, host_row, keep, x, edges, hs_edges, scale):
    """FROZEN copy of the schema-4 pipeline.accumulate body (R1 receipt), kept only to prove that the six production sums
    and both histograms of schema 5 are bitwise the schema-4 values."""
    from scipy.constants import Boltzmann
    retained = ~np.asarray(data['recently_heated'], bool)
    data = {k: np.asarray(v)[retained] for k, v in data.items()}
    member_host, keep, x = member_host[retained], keep[retained], x[retained]
    shell = np.minimum(np.searchsorted(edges, x, side='right')-1, len(edges)-2)
    binding = np.where(member_host == host_row, 0, np.where(member_host < 0, 2, 1))
    code = ((~keep).astype(int)*3+binding)*(len(edges)-1)+shell
    volume = data['Masses']/data['Densities']
    electrons = data['ElectronNumberDensities']*volume
    quantities = [np.ones(len(x)), data['Masses'], volume, data['ComptonYParameters'],
                  electrons, electrons*Boltzmann*data['Temperatures']]
    sums = np.stack([np.bincount(code, weights=q, minlength=2*3*(len(edges)-1))
                     .reshape(2, 3, 1, len(edges)-1) for q in quantities], axis=-2)
    hs = data['SmoothingLengths']*scale
    bins = np.searchsorted(hs_edges, hs, side='right')-1
    hcode = shell*(len(hs_edges)-1)+bins
    hist = np.stack([np.bincount(hcode[sel], minlength=(len(edges)-1)*(len(hs_edges)-1))
                     .reshape(len(edges)-1, len(hs_edges)-1)
                     for sel in [np.ones(len(x), bool), keep]])
    return sums, hist


def xray_particles(n=3000, seed=24):
    """Synthetic halo particles with n_e anticorrelated with T, 200 of them inside 0.025 R200c."""
    rng = np.random.default_rng(seed)
    x = np.r_[rng.uniform(0, 6, n-200), 10**rng.uniform(-3.5, np.log10(0.025), 200)]
    T = 10**rng.uniform(4.5, 8.5, n)
    data = dict(Masses=rng.uniform(.5, 2, n), Densities=rng.uniform(1, 3, n),
                ElectronNumberDensities=10**rng.uniform(-6, -1, n)*2.9379989e73*(T/1e7)**-0.7,
                ComptonYParameters=rng.uniform(1, 3, n)*10**rng.uniform(-1, 1, n), Temperatures=T,
                SmoothingLengths=rng.uniform(.002, .05, n),
                recently_heated=rng.random(n) < .1, lx=10**rng.uniform(36, 44, n),
                sfr=np.where(rng.random(n) < .2, rng.uniform(.01, 1, n), -rng.uniform(0, 1, n)))
    return data, rng.choice([-1, 7, 9], n), rng.random(n) < .8, x


class SchemaFour(unittest.TestCase):
    """Schema 4 (BB V1_v2_xray_grid_update, 2026-11-24): sum L_X n_e T, kept in schema 5 as X-ray column 2. Symbols:
    particle i, band luminosity L_i [erg/s], electron number density n_e,i [physical Mpc^-3], temperature T_i [K],
    k_B = 1.380649e-23 J/K; P_X = k_B sum_i L_i n_e,i T_i / sum_i L_i over the hot (SFR <= 0, T >= 1e5 K), not recently
    AGN-heated particles of one (A2-ii side, binding class, shell) cell."""

    def setUp(self):
        self.cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        self.edges = np.asarray(self.cfg['storage_edges'])

    def test_lx_ne_t_equals_bruteforce_particle_sum_and_gives_exact_pressure(self):
        data, host, keep, x = xray_particles()
        got = pipeline.accumulate_xray(data, host, 7, keep, x, self.edges, self.cfg['xray'])
        nb = len(self.edges)-1
        want = np.zeros((2, 3, nb))
        pairs = {}
        for i in range(len(x)):           # explicit Python loop over particles, Python floats, own shell search
            if data['recently_heated'][i] or not (data['sfr'][i] <= 0 and data['Temperatures'][i] >= 1e5):
                continue
            j = nb-1 if x[i] >= self.edges[-2] else max(k for k in range(nb) if self.edges[k] <= x[i])
            o, b = (0 if keep[i] else 1), (0 if host[i] == 7 else (2 if host[i] < 0 else 1))
            L, ne, T = float(data['lx'][i]), float(data['ElectronNumberDensities'][i]), float(data['Temperatures'][i])
            want[o, b, j] += L*ne*T
            pairs.setdefault((o, b, j), []).append((L, ne, T))
        np.testing.assert_allclose(got[:, :, 0, 2], want, rtol=1e-12, atol=0)
        self.assertTrue(np.array_equal(got[:, :, 0, 2] == 0, want == 0))
        self.assertGreater(np.count_nonzero(want), 100)
        # P_X from the stored sums equals the particle-level L-weighted mean of k_B n_e T, and differs from k_B n_X T_X
        # (T_X = sum L T / sum L is no longer stored in schema 5; here it is taken from the particles)
        kb = 1.380649e-23
        worst, gap = 0., []
        for (o, b, j), rows in pairs.items():
            if len(rows) < 5:
                continue
            arr = np.array(rows)
            direct = kb*np.sum(arr[:, 0]*arr[:, 1]*arr[:, 2])/np.sum(arr[:, 0])
            g = got[o, b, 0, :, j]
            px = kb*g[2]/g[0]
            worst = max(worst, abs(px/direct-1))
            tx = np.sum(arr[:, 0]*arr[:, 2])/np.sum(arr[:, 0])
            gap.append(abs(kb*(g[1]/g[0])*tx/px-1))
        self.assertLess(worst, 1e-12)
        self.assertGreater(max(gap), 0.05)          # n_X T_X is not the X-ray-weighted pressure here

    def test_kept_xray_sums_bitwise_equal_schema_three_and_four(self):
        for seed in (24, 25):
            data, host, keep, x = xray_particles(seed=seed)
            for edges in (self.edges, np.r_[0., self.edges[self.edges >= 0.025]]):
                new = pipeline.accumulate_xray(data, host, 7, keep, x, edges, self.cfg['xray'])
                old3 = schema3_accumulate_xray(data, host, 7, keep, x, edges, self.cfg['xray'])
                old4 = schema4_accumulate_xray(data, host, 7, keep, x, edges, self.cfg['xray'])
                self.assertEqual(new.shape[-2], 3)
                self.assertTrue(np.array_equal(new[..., :2, :], old3[..., :2, :]))
                self.assertTrue(np.array_equal(new, old4[..., [0, 1, 3], :]))
        # the production sums and histograms do not see the X-ray fields at all
        plain = {k: v for k, v in data.items() if k not in ('lx', 'sfr')}
        a = pipeline.accumulate(plain, host, 7, keep, x, self.edges, self.cfg['hsml_edges'], 1.)
        b = pipeline.accumulate(data, host, 7, keep, x, self.edges, self.cfg['hsml_edges'], 1.)
        self.assertTrue(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))


def noise_mc_profiles(n, lam, rng, sigma_q=0.8, ns=3, mass_slope=0.0):
    """Monte Carlo of BB S5_schema5: per halo h and shell k the intrinsic profile ln f_true = mu + delta (delta ~ N(0, C_int),
    joint over P and E shells) and a particle realisation: N_hk ~ Poisson(lam_k) particles with log-normal weights q
    (sigma_q), X_hk = f_true sum_p q_p / (lam_k E[q]) (so E[X | f_true] = f_true, Var(X | f_true) = f_true^2 lam E[q^2] /
    (lam E[q])^2), S2_hk = f_true^2 sum_p q_p^2 / (lam_k E[q])^2 (its unbiased estimate). Returns u, profiles, noise
    variances (D = 1), counts, C_int."""
    u = rng.uniform(13.0, 13.4, n)
    A = rng.normal(size=(2*ns, 2*ns))*.12
    Cint = A @ A.T+np.diag(np.full(2*ns, .01))
    mu = rng.normal(size=2*ns)*.3
    lnf = mu+mass_slope*(u-13.2)[:, None]+rng.multivariate_normal(np.zeros(2*ns), Cint, n)
    lam = np.tile(np.asarray(lam, float), 2)
    Eq = np.exp(sigma_q**2/2)
    N = rng.poisson(lam, (n, 2*ns))
    S1, S2 = np.zeros((n, 2*ns)), np.zeros((n, 2*ns))
    for (h, k), m in np.ndenumerate(N):
        q = np.exp(sigma_q*rng.standard_normal(m))
        S1[h, k], S2[h, k] = q.sum(), (q*q).sum()
    f = np.exp(lnf)
    X = f*S1/(lam*Eq)
    V = f**2*S2/(lam*Eq)**2
    prof = dict(P=X[:, :ns], E=X[:, ns:])
    nvar = dict(P=V[:, :ns], E=V[:, ns:])
    return u, prof, nvar, N[:, :ns].astype(float), Cint


class SchemaFive(unittest.TestCase):
    """Extraction schema 5 (BB S5_schema5, 2026-11-25; DECISIONS_20261116.md 'Added 2026-11-25 (second block)', rows
    'X-ray sums' and 'Per-shell particle-noise sums'). Symbols: particle p of one (A2-ii side a, binding class b, storage
    shell j) cell of halo h; y_p = ComptonYParameters [Mpc^2]; N_e,p = n_e,p m_p / rho_p [electrons];
    S1_q = sum_p q_p, S2_q = sum_p q_p^2 (q = y or N_e); f = S1 / D the normalised profile (D deterministic);
    var = S2 / D^2 its particle-noise variance; v = var / f^2 = S2 / S1^2 the delta-method variance of ln f."""

    def setUp(self):
        self.cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        self.edges = np.asarray(self.cfg['storage_edges'])

    def test_config_axes_and_identity_are_schema_five(self):
        self.assertEqual(self.cfg['schema_version'], 5)
        self.assertEqual(pipeline.XRAY_QUANTITIES, ['LX_erg_s', 'LX_ne_erg_s_per_Mpc3', 'LX_ne_T_erg_s_K_per_Mpc3'])
        self.assertNotIn('LX_T_erg_s_K', pipeline.XRAY_QUANTITIES)
        self.assertEqual(self.cfg['xray']['quantities'], pipeline.XRAY_QUANTITIES)
        self.assertEqual(pipeline.NOISE_QUANTITIES, ['S2_y_Mpc4', 'S2_electrons'])
        self.assertEqual(self.cfg['noise_sums']['quantities'], pipeline.NOISE_QUANTITIES)
        self.assertEqual(pipeline.NOISE_AXES['a2ii'], pipeline.AXES['a2ii'])
        self.assertEqual(pipeline.NOISE_AXES['binding'], pipeline.AXES['binding'])
        self.assertTrue(self.cfg['output_root'].endswith('_schema5') and 'schema5' in self.cfg['scratch_root'])
        self.assertTrue(self.cfg['scratch_root'].startswith(pipeline.SCRATCH_PREFIXES))
        four = dict(self.cfg['xray'], quantities=['LX_erg_s', 'LX_ne_erg_s_per_Mpc3', 'LX_T_erg_s_K', 'LX_ne_T_erg_s_K_per_Mpc3'])
        bad = [dict(self.cfg, schema_version=4), dict(self.cfg, xray=four),
               {k: v for k, v in self.cfg.items() if k != 'noise_sums'},
               dict(self.cfg, noise_sums=dict(quantities=['S2_y_Mpc4']))]
        with tempfile.TemporaryDirectory() as work:
            for cfg in bad:
                path = Path(work)/'c.json'
                path.write_text(json.dumps(cfg))
                with self.assertRaises(ValueError):
                    pipeline.load_config(path)
        # noise_sums is part of the extraction identity
        pipeline._IDENTITY_CACHE.clear()
        a = pipeline.identity(self.cfg, 77)[0]
        pipeline._IDENTITY_CACHE.clear()
        b = pipeline.identity(dict(self.cfg, noise_sums=dict(quantities=['S2_electrons', 'S2_y_Mpc4'])), 77)[0]
        pipeline._IDENTITY_CACHE.clear()
        self.assertNotEqual(a, b)

    def test_noise_sums_equal_particle_loop_and_production_sums_unchanged(self):
        data, host, keep, x = xray_particles(seed=31)
        nb = len(self.edges)-1
        hs = self.cfg['hsml_edges']
        sums, hist, noise = pipeline.accumulate(data, host, 7, keep, x, self.edges, hs, 1., noise=True)
        self.assertEqual(noise.shape, (2, 3, 1, 2, nb))
        s4, h4 = schema4_accumulate(data, host, 7, keep, x, self.edges, hs, 1.)
        plain = pipeline.accumulate(data, host, 7, keep, x, self.edges, hs, 1.)
        self.assertEqual(len(plain), 2)
        for got in ((sums, hist), plain):
            self.assertTrue(np.array_equal(got[0], s4) and np.array_equal(got[1], h4))
        want, s1 = np.zeros((2, 3, 2, nb)), np.zeros((2, 3, 2, nb))
        for i in range(len(x)):           # explicit particle loop, Python floats, own shell search
            if data['recently_heated'][i]:
                continue
            j = nb-1 if x[i] >= self.edges[-2] else max(k for k in range(nb) if self.edges[k] <= x[i])
            o, b = (0 if keep[i] else 1), (0 if host[i] == 7 else (2 if host[i] < 0 else 1))
            y = float(data['ComptonYParameters'][i])
            ne = float(data['ElectronNumberDensities'][i])*float(data['Masses'][i])/float(data['Densities'][i])
            want[o, b, 0, j] += y*y
            want[o, b, 1, j] += ne*ne
            s1[o, b, 0, j] += y
            s1[o, b, 1, j] += ne
        np.testing.assert_allclose(noise[:, :, 0], want, rtol=1e-12, atol=0)
        np.testing.assert_allclose(sums[:, :, 0, 3:5], s1, rtol=1e-12, atol=0)   # S2 and S1 run over the same particles
        count = sums[:, :, 0, 0]
        for q in range(2):
            self.assertTrue(np.array_equal(noise[:, :, 0, q] == 0, count == 0))
            occupied = count > 0
            S1, S2 = sums[:, :, 0, 3+q][occupied], noise[:, :, 0, q][occupied]
            self.assertTrue(np.all(S2 <= S1**2*(1+1e-12)) and np.all(S2 >= S1**2/count[occupied]*(1-1e-12)))
            single = count[occupied] == 1
            self.assertGreater(single.sum(), 5)
            np.testing.assert_allclose(S2[single], S1[single]**2, rtol=1e-12)

    def test_extract_file_noise_sums_equal_bruteforce_over_cells(self):
        """Whole synthetic file task (ownership against painted competitors, binding via the HBT host map, periodic
        distances, recently heated gas removed) vs an explicit particle loop over each halo's CSR cells."""
        fx = synthetic_file_fixture()
        with tempfile.TemporaryDirectory(dir='/tmp') as work:
            work = Path(work)
            fx.write_membership(work)
            r, got = run_synthetic_file_task(fx, self.cfg, work, 'single', 6.)
        self.assertEqual(r['scratch_bytes_per_halo_part'],
                         (2*3*1*(6+3+2)*(len(self.edges)-1)+2*(len(self.edges)-1)*(len(self.cfg['hsml_edges'])-1))*8)
        nb, box, a = len(self.edges)-1, fx.n_cell*fx.size, 1.
        host_of = {int(i): int(hr) for i, hr in zip(fx.mmap['id'], fx.mmap['host_row'])}
        pr = fx.parts
        want = np.zeros(got['noise_sums'].shape)
        s1 = np.zeros(got['noise_sums'].shape)
        for i, h in enumerate(got['rows']):
            h = int(h)
            r200, c = float(fx.cat['r200c'][h]), fx.cat['centre_cmpc'][h]
            for cell in range(fx.n_cell):
                if h not in fx.rows[cell]:
                    continue
                for p in range(int(fx.start[cell]), int(fx.start[cell]+fx.counts[cell])):
                    if pr['recently_heated'][p]:
                        continue
                    d = pr['Coordinates'][p]-c
                    d = d-box*np.rint(d/box)
                    x = float(np.sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]))*a/r200
                    if x > self.edges[-1]:
                        continue
                    keep = True
                    for k in range(len(fx.pop['halo_index'])):
                        if fx.pop['halo_index'][k] == fx.cat['halo_index'][h]:
                            continue
                        dn = pr['Coordinates'][p]*a-fx.pop['centre_mpc'][k]
                        dn = dn-box*a*np.rint(dn/(box*a))
                        if float(np.sqrt(dn[0]*dn[0]+dn[1]*dn[1]+dn[2]*dn[2]))/fx.pop['r200c'][k] < x:
                            keep = False
                    m = int(fx.member[p])
                    hr = host_of[m] if m >= 0 else -1
                    b = 0 if hr == int(fx.cat['soap_row'][h]) else (2 if hr < 0 else 1)
                    j = nb-1 if x >= self.edges[-2] else max(k for k in range(nb) if self.edges[k] <= x)
                    y = float(pr['ComptonYParameters'][p])
                    ne = float(pr['ElectronNumberDensities'][p])*float(pr['Masses'][p])/float(pr['Densities'][p])
                    o = 0 if keep else 1
                    want[i, o, b, 0, 0, j] += y*y
                    want[i, o, b, 0, 1, j] += ne*ne
                    s1[i, o, b, 0, 0, j] += y
                    s1[i, o, b, 0, 1, j] += ne
        self.assertGreater(np.count_nonzero(want[:, 1]), 0)        # some gas is given away to a painted competitor
        self.assertGreater(np.count_nonzero(want[:, :, 1]), 0)     # some gas is bound to another host
        np.testing.assert_allclose(got['noise_sums'], want, rtol=1e-12, atol=0)
        np.testing.assert_allclose(got['sums'][..., 3:5, :], s1, rtol=1e-12, atol=0)
        self.assertTrue(np.array_equal(got['noise_sums'][..., 0, :] == 0, got['sums'][..., 0, :] == 0))

    def test_merge_stores_file_order_sum_of_noise_sums(self):
        rng = np.random.default_rng(8)
        nb = len(self.edges)-1
        end = int(np.searchsorted(self.edges, 1.))
        with tempfile.TemporaryDirectory() as work, patch.object(pipeline, 'guard'), \
                patch.object(pipeline, 'identity', lambda c, s: ('ID', {})):
            cfg = dict(self.cfg, output_root=work)
            root = Path(work)/'0001'
            (root/'files').mkdir(parents=True)
            rows = [np.array([0, 2]), np.array([1, 2])]          # halo 2 spans both files
            parts = []
            for i, rr in enumerate(rows):
                sums = rng.uniform(1, 2, (len(rr), 2, 3, 1, 6, nb))
                part = dict(rows=rr, sums=sums, xray_sums=rng.uniform(1, 2, (len(rr), 2, 3, 1, 3, nb)),
                            noise_sums=rng.uniform(1, 2, (len(rr), 2, 3, 1, 2, nb))*1e-3,
                            hsml_hist=rng.integers(0, 9, (len(rr), 2, nb, len(self.cfg['hsml_edges'])-1)).astype('u4'))
                path = root/'files'/f'file_{i:03d}.hdf5'
                with h5py.File(path, 'w') as f:
                    f.attrs['xray_band'] = '{}'
                    for k, v in part.items():
                        f[k] = v
                pipeline.write_json(path.with_suffix('.json'), dict(identity='ID', sha256=pipeline.sha(path)))
                parts.append(part)
            # the SOAP aperture check compares with the merged y inside R200c, so give it the merged values
            merged_y = np.array([(parts[0]['sums'][0][:, :, 0, 3, :end]).sum(), (parts[1]['sums'][0][:, :, 0, 3, :end]).sum(),
                                 ((0+parts[0]['sums'][1])+parts[1]['sums'][1])[:, :, 0, 3, :end].sum()])
            np.savez(root/'catalogue.npz', Y200_noagn=merged_y, Ngas200=np.zeros(3))
            pipeline.write_json(root/'catalogue.json', dict(identity='ID', n_haloes=3, n_files=2))
            pipeline.merge(cfg, 1)
            with h5py.File(root/'shell_sums.hdf5', 'r') as f:
                self.assertEqual(json.loads(f.attrs['noise_quantities']), pipeline.NOISE_QUANTITIES)
                self.assertEqual(json.loads(f.attrs['noise_axes']), pipeline.NOISE_AXES)
                self.assertIn('physical Mpc^4', f.attrs['noise_units'])
                ns = f['noise_sums'][:]
                self.assertEqual(ns.shape, (3, 2, 3, 1, 2, nb))
                self.assertTrue(np.array_equal(ns[0], 0+parts[0]['noise_sums'][0]))
                self.assertTrue(np.array_equal(ns[1], 0+parts[1]['noise_sums'][0]))
                self.assertTrue(np.array_equal(ns[2], (0+parts[0]['noise_sums'][1])+parts[1]['noise_sums'][1]))
                self.assertEqual(f['xray_sums'].shape[-2], 3)
            self.assertTrue(json.loads((root/'extraction_verification.json').read_text())['passed'])

    def test_make_basis_noise_var_and_exact_rebinning(self):
        rng = np.random.default_rng(12)
        n, nb = 5, len(self.edges)-1
        fine, coarse = self.edges, np.asarray(self.cfg['fit_edges'])
        sums = rng.uniform(1, 2, (n, 2, 3, 1, 6, nb))
        noise = rng.uniform(.1, 1, (n, 2, 3, 1, 2, nb))
        hist = rng.integers(0, 5, (n, 2, nb, len(self.cfg['hsml_edges'])-1)).astype('u8')
        cat = dict(halo_index=np.arange(n), m200c=10**rng.uniform(13, 14.5, n), r200c=rng.uniform(.5, 2, n),
                   r200m=np.ones(n)*2, r500c=np.ones(n)*.6, p200=rng.uniform(1e-3, 1e-2, n), ne_scale=rng.uniform(10, 100, n),
                   weight=np.ones(n), block=np.arange(n), fold=np.arange(n), eps_over_r200c=np.ones(n)*1e-3)
        with tempfile.TemporaryDirectory() as work, patch.object(pipeline, 'guard'):
            root = Path(work)/'0001'
            root.mkdir()
            np.savez(root/'catalogue.npz', **cat)
            with h5py.File(root/'shell_sums.hdf5', 'w') as f:
                f['sums'], f['hsml_hist'], f['noise_sums'] = sums, hist, noise
            I.make_basis(self.cfg, root, cat, dict(identity='t', redshift=0.), dict(merged_sha256='x'))
            with h5py.File(root/'fitting_inputs.hdf5', 'r') as f:
                self.assertTrue(f.attrs['noise_var_available'])
                got = {q: f[f'noise_var/{q}/a2ii'][:] for q in ('P', 'E')}
                prof = {q: f[f'{q}/a2ii'][:] for q in ('P', 'E')}
        V = 4*np.pi/3*(fine[1:]**3-fine[:-1]**3)
        for q, k, norm in (('P', 0, cat['p200']/P.PE_PER_Y_VOLUME), ('E', 1, cat['ne_scale'])):
            D = V[None, :]*(cat['r200c']**3*norm)[:, None]
            np.testing.assert_allclose(got[q], noise[:, 0, :, 0, k].sum(1)/D**2, rtol=1e-13)
            np.testing.assert_allclose(prof[q], sums[:, 0, :, 0, 3+k].sum(1)/D, rtol=1e-13)
            # coarse shells: S2 and D summed directly over the storage shells of each fit shell
            idx = np.searchsorted(fine, coarse)
            S2c = np.stack([noise[:, 0, :, 0, k].sum(1)[:, i:j].sum(1) for i, j in zip(idx[:-1], idx[1:])], 1)
            Dc = np.stack([D[:, i:j].sum(1) for i, j in zip(idx[:-1], idx[1:])], 1)
            np.testing.assert_allclose(R.rebin_noise_var(got[q], fine, coarse), S2c/Dc**2, rtol=1e-10)
        with self.assertRaises(ValueError):
            R.rebin_noise_var(got['P'], fine, np.r_[coarse[:3], 0.5*(coarse[3]+coarse[4]), coarse[4:]])

    def test_prepare_refuses_shell_sums_without_noise_sums(self):
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        cfg['stacking'] = dict(products=dict(enabled=False))
        with tempfile.TemporaryDirectory() as work, patch.object(pipeline, 'guard'):
            cfg['output_root'] = work
            r1_synthetic_snapshot(Path(work)/'0001', cfg, noise=False)
            with self.assertRaisesRegex(ValueError, 'noise_var'):
                I.prepare(cfg, 1)

    def test_noise_covariance_is_the_expected_noise_diagonal(self):
        """E[C_ii] of pure heteroscedastic noise e_hi ~ N(0, v_hi) about the weighted mean = noise_covariance(V, w)."""
        rng = np.random.default_rng(3)
        n, m, reps = 40, 3, 20000
        V = rng.uniform(.01, .5, (n, m))
        for w in (np.ones(n), rng.uniform(.2, 3, n)):
            e = rng.standard_normal((reps, n, m))*np.sqrt(V)
            W, W2 = w.sum(), (w*w).sum()
            mu = np.einsum('h,rhm->rm', w, e)/W
            c = np.einsum('h,rhm->rm', w, (e-mu[:, None, :])**2)/(W-W2/W)
            want = R.noise_covariance(V, w)
            se = c.std(0)/np.sqrt(reps)
            self.assertLess(np.max(np.abs(c.mean(0)-want)/se), 5)
            one = R.weighted_covariance(e[0]-np.average(e[0], axis=0, weights=w), w)
            np.testing.assert_allclose(np.diag(one), c[0], rtol=1e-12)
        np.testing.assert_allclose(R.noise_covariance(V), V.mean(0), rtol=1e-14)    # unit weights: mean_h v_hi

    def test_noise_corrected_lau_covariance_recovers_intrinsic_scatter(self):
        rng = np.random.default_rng(17)
        n = 4000
        u, prof, nvar, counts, Cint = noise_mc_profiles(n, (400, 120, 40), rng)
        block = rng.integers(0, 64, n)
        opts = R.covariance_options({})
        # noise_mc_profiles draws P and n_e from INDEPENDENT particle sets, so the exact same-shell cross noise is 0
        # (BB C1: given as noise_var['PE']; the shared-particle case is CovarianceC1)
        nvar = dict(nvar, PE=np.zeros_like(nvar['E']))
        out = R.lau_covariance(u, prof, counts, block, [0, 1, 2], opts, noise_var=nvar)
        base = R.lau_covariance(u, prof, counts, block, [0, 1, 2], opts)
        self.assertTrue(out['noise_correction'].startswith('applied') and 'given noise_var["PE"]' in out['noise_correction'])
        self.assertEqual(base['noise_correction'], 'unavailable (no per-halo noise variances given)')
        se = np.sqrt((np.outer(np.diag(Cint), np.diag(Cint))+Cint**2)/(n-1))
        for mode in ('bin_mean', 'kllr'):
            item = out[mode]
            for key in ('C', 'corr', 'sigma', 'C_jk_se'):
                self.assertTrue(np.array_equal(item[key], base[mode][key]), key)     # uncorrected product unchanged
            np.testing.assert_allclose(item['C_intrinsic_raw'], item['C']-np.diag(item['noise_diag']), rtol=0, atol=1e-15)
            np.testing.assert_array_equal(item['noise_cross'], np.zeros(3))
            self.assertTrue(item['covariance_determined'])           # 4000 haloes >= 3 x 6
            if not item['psd_repaired']:
                np.testing.assert_array_equal(item['C_intrinsic'], item['C_intrinsic_raw'])
            self.assertGreaterEqual(np.min(np.linalg.eigvalsh(item['C_intrinsic'])), 0)
            d_raw = np.diag(item['C'])-np.diag(Cint)
            d_int = np.diag(item['C_intrinsic'])-np.diag(Cint)
            self.assertLess(np.max(np.abs(d_raw-item['noise_diag'])/np.diag(se)), 5)   # the raw excess is the noise term
            self.assertGreater(np.min((d_raw/np.diag(se))[[2, 5]]), 5)  # 40-particle shells: raw diagonal biased high
            self.assertLess(np.max(np.abs(d_int)/np.diag(se)), 5)     # corrected: consistent with the intrinsic C
            off = ~np.eye(len(Cint), dtype=bool)
            self.assertLess(np.max(np.abs(item['C_intrinsic']-Cint)[off]/se[off]), 5)
            self.assertEqual(item['n_negative_intrinsic_variance'], 0)
            self.assertTrue(np.all(np.isfinite(item['sigma_intrinsic_jk_se'])))
            np.testing.assert_allclose(item['noise_share'], item['noise_diag']/np.diag(item['C']), rtol=1e-14)
        # the noise diagonal is the mean delta-method variance S2 / S1^2 of the used haloes
        F = np.hstack([prof['P'], prof['E']])
        v = np.hstack([nvar['P'], nvar['E']])/F**2
        np.testing.assert_allclose(out['bin_mean']['noise_diag'], v.mean(0), rtol=1e-12)
        off = R.lau_covariance(u, prof, counts, block, [0, 1, 2], dict(opts, noise_correction=False), noise_var=nvar)
        self.assertTrue(off['noise_correction'].startswith('off') and 'C_intrinsic' not in off['kllr'])
        for bad in (dict(noise_correction='yes'), dict(max_excluded_fraction=1.5)):
            with self.assertRaises(ValueError):
                R.covariance_options(dict(scatter_covariance=bad))

    def test_prepare_writes_intrinsic_covariance_next_to_the_uncorrected_one(self):
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        cfg['stacking'] = dict(products=dict(n_boot=4))
        fine, coarse = np.asarray(cfg['storage_edges']), np.asarray(cfg['fit_edges'])
        with tempfile.TemporaryDirectory() as work, patch.object(pipeline, 'guard'):
            cfg['output_root'] = work
            root = Path(work)/'0001'
            cat = r1_synthetic_snapshot(root, cfg)
            out = I.prepare(cfg, 1)
            logm = np.log10(cat['m200c'])
            with h5py.File(root/'fitting_inputs.hdf5') as f, h5py.File(root/'stack_statistics.hdf5') as s, \
                    h5py.File(root/'shell_sums.hdf5') as raw:
                np.testing.assert_allclose(f['noise_var/P/a2ii'][:], raw['noise_sums'][:, 0, :, 0, 0].sum(1)/P.volume(fine)**2,
                                           rtol=1e-13)
                checked = 0
                for b in out['fit_bins']:
                    g = s[f"bins/{b['label']}/covariance"] if f"bins/{b['label']}/covariance" in s else None
                    if g is None or g.attrs['status'] != 'ok':
                        continue
                    self.assertTrue(g.attrs['noise_correction'].startswith('applied (BB C1: diagonal + same-shell P-n_e'))
                    rows = np.flatnonzero((logm >= b['log_mass_low']-1e-10) & (logm < b['log_mass_high']-1e-10))
                    S = g['shells'][:]
                    F = np.hstack([P.rebin_density(f[f'{q}/a2ii'][:][rows], fine, coarse)[:, S] for q in ('P', 'E')])
                    Vn = np.hstack([R.rebin_noise_var(f[f'noise_var/{q}/a2ii'][:][rows], fine, coarse)[:, S] for q in ('P', 'E')])
                    ok = np.all(F > 0, axis=1)
                    want = (Vn[ok]/F[ok]**2).mean(0)
                    ns = len(S)
                    noise = np.diag(want)                    # BB C1: same-shell P-n_e cross term = the n_e noise term
                    for k in range(ns):
                        noise[k, ns+k] = noise[ns+k, k] = want[ns+k]
                    for mode in ('kllr', 'bin_mean'):
                        np.testing.assert_allclose(g[f'{mode}/noise_diag'][:], want, rtol=1e-10)
                        np.testing.assert_allclose(g[f'{mode}/noise_cross'][:], want[ns:], rtol=1e-10)
                        np.testing.assert_allclose(g[f'{mode}/C_intrinsic_raw'][:], g[f'{mode}/C'][:]-noise, rtol=1e-9, atol=1e-15)
                        Ci = g[f'{mode}/C_intrinsic'][:]
                        if g[f'{mode}/covariance_determined'][()]:
                            self.assertGreater(np.min(np.linalg.eigvalsh(Ci)), 0)
                            self.assertTrue(np.all(np.abs(g[f'{mode}/corr_intrinsic'][:]) <= 1))
                            if not g[f'{mode}/psd_repaired'][()]:
                                np.testing.assert_array_equal(Ci, g[f'{mode}/C_intrinsic_raw'][:])
                        else:
                            self.assertTrue(np.all(np.isnan(Ci[~np.eye(2*ns, dtype=bool)])))
                    summary = next(r for r in out['stacking']['stack_statistics']['bins'] if r['label'] == b['label'])
                    self.assertEqual(summary['covariance']['noise_correction'], g.attrs['noise_correction'])
                    self.assertIn('sigma_intrinsic_lnP', summary['covariance']['kllr'])
                    self.assertIn('noise_share_lnE', summary['covariance']['bin_mean'])
                    checked += 1
                self.assertGreater(checked, 0)
            # the uncorrected covariance is the one computed with the correction switched off
            cfg2 = dict(cfg, scatter_covariance=dict(noise_correction=False))
            root2 = Path(work)/'0002'
            cfg2['output_root'] = work
            r1_synthetic_snapshot(root2, cfg2, snap=2)
            I.prepare(cfg2, 2)
            with h5py.File(root/'stack_statistics.hdf5') as s1, h5py.File(root2/'stack_statistics.hdf5') as s2:
                for lab in s1['bins']:
                    if 'covariance/kllr/C' in s1[f'bins/{lab}']:
                        self.assertTrue(np.array_equal(s1[f'bins/{lab}/covariance/kllr/C'][:], s2[f'bins/{lab}/covariance/kllr/C'][:]))
                        self.assertNotIn('C_intrinsic', s2[f'bins/{lab}/covariance/kllr'])

    def test_small_subsets_keep_the_bins_mass_flat_weights(self):
        rng = np.random.default_rng(4)
        x = np.sort(rng.uniform(13.0, 13.2, 30)**1.0)
        st = R.stacking_options(dict(stacking=dict(weights='mass_flat_hist')))
        self.assertEqual(st['mass_flat']['small_subset'], 'parent')
        w = R.bin_weights(st, x, 13.0, 13.2)
        np.testing.assert_array_equal(w, R.mass_flat_weights(x, 13.0, 13.2)[0])
        self.assertFalse(np.allclose(w, 1))
        take = rng.permutation(30)[:15]                      # 15 < unit_below = 20
        got = R.bin_weights(st, x[take], 13.0, 13.2, parent=w[take])
        np.testing.assert_allclose(got, w[take]*15/w[take].sum(), rtol=1e-14)
        unit = dict(st, mass_flat=dict(st['mass_flat'], small_subset='unit'))
        np.testing.assert_array_equal(R.bin_weights(unit, x[take], 13.0, 13.2, parent=w[take]), np.ones(15))
        big = rng.permutation(30)[:24]                       # >= unit_below: recomputed on the subset itself
        np.testing.assert_array_equal(R.bin_weights(st, x[big], 13.0, 13.2, parent=w[big]),
                                      R.mass_flat_weights(x[big], 13.0, 13.2)[0])
        # jackknife replicate below unit_below inside stack_with_errors: the bin's weights restricted to the replicate
        block = np.r_[np.zeros(12, int), np.ones(18, int)]
        v = rng.uniform(1, 2, (30, 2))
        r = R.stack_with_errors(v, x, 13.0, 13.2, block, st, 'mass_flat_hist')
        keep = block != 0                                    # deleting block 0 leaves 18 < 20 haloes
        u = w*keep*18/(w*keep).sum()
        mean_minus0 = (u[:, None]*v).sum(0)/u.sum()
        keep1 = block != 1
        u1 = w*keep1*12/(w*keep1).sum()
        mean_minus1 = (u1[:, None]*v).sum(0)/u1.sum()
        th = np.array([mean_minus0, mean_minus1])
        np.testing.assert_allclose(r['jk_se']['mean'], np.sqrt(.5*np.sum((th-th.mean(0))**2, axis=0)), rtol=1e-12)
        with self.assertRaises(ValueError):
            R.stacking_options(dict(stacking=dict(mass_flat=dict(small_subset='other'))))


def shared_particle_profiles(n, lam, rng, sig=(0.10, 0.12, 0.15), rho_pe=0.6, rho_r=0.6, sigma_t=0.5, sigma_n=0.1):
    """Monte Carlo of BB C1_lau_covariance_fix: pressure and electrons of one halo-shell come from the SAME particles.
    Intrinsic: ln f_true = mu + delta, delta ~ N(0, C_int) over [P shells, n_e shells], C_int = s_i s_j R_ij with
    R = [[1, rho_pe], [rho_pe, 1]] (x) T, T_kl = rho_r^|k-l| (positive definite), s = [sig, 1.2 sig].
    Particles: N_hk ~ Poisson(lam_k) per halo-shell; N_e,p = exp(sigma_n g_p), t_p = exp(sigma_t g'_p) (temperature
    proxy), y_p = N_e,p t_p. Sums S1_e = sum N_e, S1_y = sum y, S2_e, S2_y and the exact cross sum S_ye = sum y N_e;
    profile f^P = S1_y / D^P, f^E = S1_e / D^E with D^P = lam E[y] / f^P_true, D^E = lam E[N_e] / f^E_true (so
    E[f | f_true] = f_true); var = S2 / D^2 and the exact cross covariance var^PE = S_ye / (D^P D^E).
    Returns u, profiles, noise variances {P, E}, exact var^PE, counts, C_int."""
    ns = len(lam)
    sig = np.asarray(sig, float)
    T = rho_r**np.abs(np.subtract.outer(np.arange(ns), np.arange(ns)))
    s = np.r_[sig, 1.2*sig]
    Cint = np.kron(np.array([[1., rho_pe], [rho_pe, 1.]]), T)*np.outer(s, s)
    u = rng.uniform(13.0, 13.4, n)
    lnf = rng.normal(size=2*ns)*.3+rng.multivariate_normal(np.zeros(2*ns), Cint, n)
    cnt = rng.poisson(np.asarray(lam, float), (n, ns))
    idx = np.repeat(np.arange(n*ns), cnt.ravel())
    Ne = np.exp(sigma_n*rng.standard_normal(len(idx)))
    y = Ne*np.exp(sigma_t*rng.standard_normal(len(idx)))

    def per_cell(v):
        return np.bincount(idx, v, minlength=n*ns).reshape(n, ns)
    S1e, S1y, S2e, S2y, Sye = per_cell(Ne), per_cell(y), per_cell(Ne*Ne), per_cell(y*y), per_cell(y*Ne)
    lamv, EN = np.asarray(lam, float), np.exp(sigma_n**2/2)
    Ey = EN*np.exp(sigma_t**2/2)
    DP, DE = lamv*Ey/np.exp(lnf[:, :ns]), lamv*EN/np.exp(lnf[:, ns:])
    return (u, dict(P=S1y/DP, E=S1e/DE), dict(P=S2y/DP**2, E=S2e/DE**2), Sye/(DP*DE), cnt.astype(float), Cint)


class CovarianceC1(unittest.TestCase):
    """BB C1_lau_covariance_fix (2026-11-26): the BB S5_schema5c_check must-fix. On real data the S5 C_intrinsic =
    C - diag(N) was indefinite with same-shell |corr_intrinsic| up to 2.1, because (1) the same-shell P-n_e particle
    noise (the same particles carry y_p and N_e,p) was not subtracted and (2) C - diag(N) of a sample covariance with
    few haloes per dimension is not positive semi-definite. Symbols: v_hk = S2 / S1^2 (delta-method noise variance of
    ln f), v^PE_hk = S_ye / (S1_y S1_e) (cross), N and N_c their weighted means (postrules.noise_covariance);
    C_intrinsic_raw = C - Nm, C_intrinsic = psd_repair(C_intrinsic_raw) when N_eff >= 3 x dim."""

    def setUp(self):
        self.rng = np.random.default_rng(26)
        self.n = 6000
        self.u, self.prof, self.nvar, self.exact, self.counts, self.Cint = shared_particle_profiles(
            self.n, (400, 100, 40), self.rng)
        self.block = self.rng.integers(0, 64, self.n)
        self.opts = R.covariance_options({})

    @staticmethod
    def wishart_se(C, n):
        """Sampling standard error of a sample covariance element, sqrt((C_ii C_jj + C_ij^2) / (n - 1)) (Gaussian)."""
        return np.sqrt((np.outer(np.diag(C), np.diag(C))+C**2)/(n-1))

    def test_cross_term_recovers_intrinsic_covariance_with_correlated_noise(self):
        out = R.lau_covariance(self.u, self.prof, self.counts, self.block, [0, 1, 2], self.opts, noise_var=self.nvar)
        exact = R.lau_covariance(self.u, self.prof, self.counts, self.block, [0, 1, 2], self.opts,
                                 noise_var=dict(self.nvar, PE=self.exact))
        self.assertIn('stored-sum approximation', out['noise_correction'])
        self.assertIn('given noise_var["PE"]', exact['noise_correction'])
        ns = 3
        F = np.hstack([self.prof['P'], self.prof['E']])
        v = np.hstack([self.nvar['P'], self.nvar['E']])/F**2
        vpe_exact = self.exact/(self.prof['P']*self.prof['E'])
        for mode in ('bin_mean', 'kllr'):
            for res in (out, exact):
                item = res[mode]
                se = self.wishart_se(item['C'], self.n)
                # the corrected matrix recovers the input intrinsic covariance in every element (P-P, n_e-n_e, P-n_e)
                self.assertLess(np.max(np.abs(item['C_intrinsic_raw']-self.Cint)/se), 5)
                self.assertLess(np.max(np.abs(item['C_intrinsic']-self.Cint)/se), 5)
                # exact bookkeeping: C_intrinsic_raw = C - diag(N) - N_c on the same-shell P-n_e elements only
                noise = np.diag(item['noise_diag'])
                for k in range(ns):
                    noise[k, ns+k] = noise[ns+k, k] = item['noise_cross'][k]
                np.testing.assert_allclose(item['C_intrinsic_raw'], item['C']-noise, rtol=0, atol=1e-15)
                np.testing.assert_allclose(item['noise_cross_share'], item['noise_cross']/np.diag(item['C'][:ns, ns:]), rtol=1e-14)
                # PSD and |corr| <= 1 hold for the product; it equals the estimate when no repair was needed
                self.assertTrue(item['covariance_determined'])
                self.assertGreaterEqual(np.min(np.linalg.eigvalsh(item['C_intrinsic'])), 0)
                self.assertTrue(np.all(np.abs(item['corr_intrinsic']) <= 1))
                np.testing.assert_array_equal(np.diag(item['corr_intrinsic']), np.ones(2*ns))
                if not item['psd_repaired']:
                    np.testing.assert_array_equal(item['C_intrinsic'], item['C_intrinsic_raw'])
                for key in ('C_intrinsic', 'corr_intrinsic', 'sigma_intrinsic', 'C_intrinsic_raw'):
                    self.assertTrue(np.all(np.isfinite(item[key+'_jk_se'])), key)
            # unit weights: N_c is the mean per-halo cross value; with the exact sums it is the exact mean
            np.testing.assert_allclose(exact[mode]['noise_cross'], vpe_exact.mean(0), rtol=1e-12)
            # the stored-sum approximation of the per-halo cross value is v^E (fit-shell form): N_c = N_E
            np.testing.assert_allclose(out[mode]['noise_cross'], v[:, ns:].mean(0), rtol=1e-12)
            # ... and agrees with the exact cross term to a few per cent (temperature scatter sigma_t = 0.5)
            self.assertLess(np.max(np.abs(out[mode]['noise_cross']/exact[mode]['noise_cross']-1)), .03)
        # the cross term is a large part of the measured same-shell P-n_e covariance in the 40-particle shell
        self.assertGreater(out['kllr']['noise_cross_share'][2], .5)

    def test_without_the_cross_term_the_s5_failure_reappears(self):
        """Negative control: the S5 noise model (diagonal only) on the same data biases the same-shell P-n_e elements by
        +N_c, gives |corr_intrinsic_raw| > 1 and a negative eigenvalue; the PSD guard flags and repairs it."""
        old = R.lau_covariance(self.u, self.prof, self.counts, self.block, [0, 1, 2],
                               dict(self.opts, noise_cross_term=False), noise_var=self.nvar)
        new = R.lau_covariance(self.u, self.prof, self.counts, self.block, [0, 1, 2], self.opts, noise_var=self.nvar)
        self.assertIn('NO same-shell P-n_e cross term', old['noise_correction'])
        self.assertIn('PSD-REPAIRED', old['noise_correction'])
        ns = 3
        for mode in ('bin_mean', 'kllr'):
            o, nw = old[mode], new[mode]
            # the S5 product C - diag(N), recomputed here from the stored pieces
            np.testing.assert_allclose(o['C_intrinsic_raw'], o['C']-np.diag(o['noise_diag']), rtol=0, atol=1e-15)
            self.assertEqual(len(o['noise_cross']), 0)
            se = self.wishart_se(o['C'], self.n)
            bias = np.array([(o['C_intrinsic_raw'][k, ns+k]-self.Cint[k, ns+k])/se[k, ns+k] for k in range(ns)])
            self.assertGreater(bias[2], 10)                      # 40-particle shell: biased high by N_c
            np.testing.assert_allclose([o['C_intrinsic_raw'][k, ns+k]-nw['C_intrinsic_raw'][k, ns+k] for k in range(ns)],
                                       nw['noise_cross'], rtol=1e-10)
            off = ~np.eye(2*ns, dtype=bool)
            self.assertGreater(np.nanmax(np.abs(o['corr_intrinsic_raw'][off])), 1)     # the S5c symptom
            self.assertGreater(o['n_negative_eigenvalues_raw'], 0)
            self.assertLess(o['eigenvalues_raw'][0], 0)
            # the guard: flagged, positive definite, intrinsic diagonal kept, |corr| <= 1
            self.assertTrue(o['psd_repaired'])
            self.assertGreater(o['psd_n_clipped'], 0)
            self.assertGreater(o['psd_clipped_fraction'], 0)
            self.assertGreater(np.min(np.linalg.eigvalsh(o['C_intrinsic'])), 0)
            np.testing.assert_allclose(np.diag(o['C_intrinsic']), np.diag(o['C_intrinsic_raw']), rtol=1e-12)
            self.assertTrue(np.all(np.abs(o['corr_intrinsic']) <= 1))
            # with the cross term the same data need no repair
            self.assertEqual(nw['n_negative_eigenvalues_raw'], 0)
            self.assertLessEqual(np.nanmax(np.abs(nw['corr_intrinsic_raw'][off])), 1)

    def test_psd_repair_known_answers(self):
        # positive definite input: returned unchanged (a copy), not flagged
        A = np.array([[2., .5, .1], [.5, 1., .3], [.1, .3, .5]])
        same, info = R.psd_repair(A)
        np.testing.assert_array_equal(same, A)
        self.assertFalse(info['repaired'])
        self.assertEqual((info['n_clipped'], info['n_negative'], info['clipped_fraction']), (0, 0, 0.0))
        # 2 x 2 with |corr| = 1.5: eigenvalues 2.5 and -0.5; clipping at the floor and rescaling to the unit diagonal
        # gives corr = (2.5 - f)/(2.5 + f) for floor f, i.e. just below 1
        B = np.array([[1., 1.5], [1.5, 1.]])
        rep, info = R.psd_repair(B, floor_relative=1e-6)
        f = 1e-6
        self.assertTrue(info['repaired'])
        np.testing.assert_allclose(info['eigenvalues_before'], [-.5, 2.5], rtol=1e-14)
        self.assertEqual((info['n_negative'], info['n_clipped']), (1, 1))
        np.testing.assert_allclose(info['floor'], f, rtol=1e-14)
        np.testing.assert_allclose(info['clipped_fraction'], (f+.5)/3., rtol=1e-12)
        np.testing.assert_array_equal(np.diag(rep), [1., 1.])
        np.testing.assert_allclose(rep[0, 1], (2.5-f)/(2.5+f), rtol=1e-12)
        self.assertLessEqual(rep[0, 1], 1.)
        np.testing.assert_allclose(info['relative_change'], np.linalg.norm(rep-B)/np.linalg.norm(B), rtol=1e-14)
        # a larger indefinite matrix with one negative diagonal element: positive definite afterwards, the positive
        # diagonal kept exactly, the negative one raised to the floor
        rng = np.random.default_rng(8)
        M = rng.normal(size=(8, 8))
        M = M @ M.T/8+np.diag(rng.uniform(.01, .1, 8))
        M[2, 5] = M[5, 2] = 3*np.sqrt(M[2, 2]*M[5, 5])
        M[7, 7] = -.02
        rep, info = R.psd_repair(M, floor_relative=1e-6)
        self.assertTrue(info['repaired'])
        self.assertGreater(np.min(np.linalg.eigvalsh(rep)), 0)
        np.testing.assert_allclose(info['eigenvalues_after'], np.linalg.eigvalsh(rep), rtol=1e-12, atol=1e-15)
        np.testing.assert_array_equal(np.diag(rep)[:7], np.diag(M)[:7])
        self.assertEqual(rep[7, 7], info['floor'])
        corr = rep/np.sqrt(np.outer(np.diag(rep), np.diag(rep)))
        self.assertLessEqual(np.max(np.abs(corr[~np.eye(8, dtype=bool)])), 1)
        np.testing.assert_allclose(rep, rep.T, rtol=0, atol=0)

    def test_minimum_halo_count_per_dimension(self):
        """N_eff < min_haloes_per_dimension x dim: 'covariance not determined', only the diagonal sigma_intrinsic."""
        rng = np.random.default_rng(31)
        dim = 6
        for n, want in ((17, False), (18, True)):            # 3 x 6 = 18
            u, prof, nvar, _, cnt, _ = shared_particle_profiles(n, (400, 100, 40), rng)
            out = R.lau_covariance(u, prof, cnt, rng.integers(0, 4, n), [0, 1, 2], self.opts, noise_var=nvar)
            for mode in ('bin_mean', 'kllr'):
                item = out[mode]
                self.assertEqual(bool(item['covariance_determined']), want)
                self.assertEqual(item['min_haloes_required'], 3*dim)
                d = np.diag(item['C_intrinsic_raw'])
                np.testing.assert_array_equal(item['sigma_intrinsic'], np.sqrt(np.maximum(d, 0)))
                off = ~np.eye(dim, dtype=bool)
                if want:
                    self.assertTrue(np.all(np.isfinite(item['C_intrinsic'])))
                    self.assertGreater(np.min(np.linalg.eigvalsh(item['C_intrinsic'])), 0)
                else:
                    self.assertTrue(np.all(np.isnan(item['C_intrinsic'][off])) and np.all(np.isnan(item['corr_intrinsic'][off])))
                    np.testing.assert_array_equal(np.diag(item['C_intrinsic']), item['sigma_intrinsic']**2)
                    self.assertIn(f'{mode}: C_intrinsic NOT DETERMINED', out['noise_correction'])
                    self.assertFalse(item['psd_repaired'])
                    self.assertTrue(np.all(np.isfinite(item['eigenvalues_raw'])))
                for key in ('C', 'corr', 'sigma'):                 # the uncorrected product is never touched
                    self.assertTrue(np.all(np.isfinite(item[key])), key)
        # weights: the Kish effective number counts, not the number of haloes
        u, prof, nvar, _, cnt, _ = shared_particle_profiles(40, (400, 100, 40), rng)
        w = np.r_[np.full(10, 10.), np.ones(30)]               # N_eff = 130^2 / 1030 = 16.4 < 18 = 3 x 6 <= 40 haloes
        out = R.lau_covariance(u, prof, cnt, rng.integers(0, 4, 40), [0, 1, 2], dict(self.opts, weights='stacking'),
                               w=w, noise_var=nvar)
        self.assertEqual(out['n_used'], 40)
        np.testing.assert_allclose(out['n_eff'], 130**2/1030, rtol=1e-14)
        self.assertFalse(out['kllr']['covariance_determined'])
        ok = R.lau_covariance(u, prof, cnt, rng.integers(0, 4, 40), [0, 1, 2], dict(self.opts, min_haloes_per_dimension=1),
                              noise_var=nvar)
        self.assertTrue(ok['kllr']['covariance_determined'])

    def test_cross_noise_var_and_storage_rebinning(self):
        """The approximation S_ye ~ (S1_y / S1_e) S2_e is exact when y_p / N_e,p is constant in a shell: on storage
        shells with a shell-wise constant temperature proxy t_j, rebin_noise_var(cross_noise_var(...)) equals the exact
        coarse cross covariance S_ye,k / (D^P_k D^E_k); the fit-shell form (one t per coarse shell) does not."""
        rng = np.random.default_rng(12)
        fine = np.array([.1, .2, .3, .45, .6, .8, 1.])
        coarse = fine[[0, 3, 6]]
        V, Vc = P.volume(fine), P.volume(coarse)
        n, nb = 5, len(fine)-1
        t = np.exp(rng.normal(size=(n, nb)))                   # temperature proxy, constant within a storage shell
        S1e, S2e, S1y, S2y, Sye = (np.zeros((n, nb)) for _ in range(5))
        for h in range(n):
            for j in range(nb):
                Ne = np.exp(.3*rng.standard_normal(rng.integers(5, 30)))
                y = t[h, j]*Ne
                S1e[h, j], S2e[h, j], S1y[h, j], S2y[h, j], Sye[h, j] = Ne.sum(), (Ne*Ne).sum(), y.sum(), (y*y).sum(), (y*Ne).sum()
        nP, nE = rng.uniform(1, 2, n)[:, None], rng.uniform(1, 2, n)[:, None]   # r^3 x normalisation per halo
        DP, DE = V*nP, V*nE
        fP, fE, vE = S1y/DP, S1e/DE, S2e/DE**2
        np.testing.assert_allclose(R.cross_noise_var(fP, fE, vE), Sye/(DP*DE), rtol=1e-12)
        got = R.rebin_noise_var(R.cross_noise_var(fP, fE, vE), fine, coarse)
        idx = np.searchsorted(fine, coarse)
        Syek = np.add.reduceat(Sye, idx[:-1], axis=1)
        want = Syek/((Vc*nP)*(Vc*nE))
        np.testing.assert_allclose(got, want, rtol=1e-12)
        fPk, fEk = P.rebin_density(fP, fine, coarse), P.rebin_density(fE, fine, coarse)
        vEk = R.rebin_noise_var(vE, fine, coarse)
        coarse_form = R.cross_noise_var(fPk, fEk, vEk)
        self.assertGreater(np.max(np.abs(coarse_form/want-1)), 1e-3)
        np.testing.assert_allclose(coarse_form, fPk*vEk/fEk, rtol=1e-14)
        # no particle (f^E = 0): zero cross term, not NaN
        np.testing.assert_array_equal(R.cross_noise_var(np.zeros(2), np.zeros(2), np.zeros(2)), np.zeros(2))

    def test_covariance_options_c1_keys(self):
        o = R.covariance_options({})
        self.assertEqual((o['noise_cross_term'], o['min_haloes_per_dimension'], o['psd_floor_relative']), (True, 3.0, 1e-6))
        for bad in (dict(noise_cross_term='yes'), dict(min_haloes_per_dimension=.5), dict(min_haloes_per_dimension=True),
                    dict(psd_floor_relative=0), dict(psd_floor_relative=1.), dict(psd_floor_relative='small')):
            with self.assertRaises(ValueError, msg=str(bad)):
                R.covariance_options(dict(scatter_covariance=bad))


class InnerSplit(unittest.TestCase):
    """BB K4 (2026-11-23): the old central storage sphere [0, 0.025) is split into finer inner shells; BB T1_inner16
    (2026-11-24 UTC): 8 inner edges (16 % rule) instead of K4's 13.

    new = storage_edges; old = [0] + new[new >= 0.025] (must hash to OLD_STORAGE_SHA256); k = number of new shells
    inside 0.025 minus 1 (new shells 0..k split old shell 0; new shell k+1+j = old shell 1+j).
    """

    def setUp(self):
        self.cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        self.new = np.asarray(self.cfg['storage_edges'], np.float64)
        self.old = np.r_[0., self.new[self.new >= 0.025]]
        self.k = int(np.searchsorted(self.new, 0.025))-1
        self.fit = np.asarray(self.cfg['fit_edges'], np.float64)

    def particles(self, seed=11):
        rng = np.random.default_rng(seed)
        x = np.r_[rng.uniform(0, 6, 600), 10**rng.uniform(-4, np.log10(0.025), 600), [0., 0.025], self.new[1:self.k+1]]
        n = len(x)
        data = dict(Masses=rng.uniform(.5, 2, n), Densities=rng.uniform(1, 3, n),
                    ElectronNumberDensities=rng.uniform(1, 5, n)*1e70, ComptonYParameters=rng.uniform(1, 3, n),
                    Temperatures=10**rng.uniform(3.5, 8, n), SmoothingLengths=10**rng.uniform(-3.5, -1, n),
                    recently_heated=rng.random(n) < .1, lx=10**rng.uniform(36, 41, n),
                    sfr=np.where(rng.random(n) < .2, rng.uniform(.01, 1, n), -rng.uniform(0, 1, n)))
        member = rng.choice([-1, 5, 7], n)
        keep = rng.random(n) < .9
        return data, member, keep, x

    def test_grid_is_old_grid_plus_inner_edges_on_the_fit_step(self):
        import hashlib
        self.assertEqual(hashlib.sha256(self.old.tobytes()).hexdigest(), OLD_STORAGE_SHA256)
        self.assertEqual(len(self.old), 102)
        inner = self.new[1:self.k+1]
        self.assertEqual(len(inner), N_INNER_EDGES)
        self.assertEqual(len(self.new), 110)
        self.assertEqual(self.new[0], 0.)
        self.assertTrue(np.all(np.diff(self.new) > 0))
        q = self.fit[2]/self.fit[1]
        np.testing.assert_allclose(inner[::-1], 0.025/q**np.arange(1, len(inner)+1), rtol=1e-14, atol=0)
        np.testing.assert_allclose(self.new[1], 0.006974156302152826, rtol=1e-15, atol=0)   # innermost edge, 16 % rule
        # fit grid unchanged (36 edges, first shell [0, 0.025)) and an exact subset; cut grid and fixed cuts too
        self.assertEqual(len(self.fit), 36)
        self.assertEqual(self.fit[1], 0.025)
        self.assertTrue(np.all(np.isin(self.fit, self.new)))
        ref = T.references(self.cfg)
        self.assertTrue(np.all(np.isin(ref['measurement_edges'], self.new)))
        # every new inner storage shell belongs to fit shell 0, every old shell keeps its fit parent
        k_new, k_old = R.storage_fit_map(self.new, self.fit), R.storage_fit_map(self.old, self.fit)
        np.testing.assert_array_equal(k_new[:self.k+1], 0)
        np.testing.assert_array_equal(k_new[self.k+1:], k_old[1:])

    def test_inner_shells_sum_to_old_sphere_and_outer_shells_bitwise(self):
        data, member, keep, x = self.particles()
        he = self.cfg['hsml_edges']
        sn, hn = pipeline.accumulate(data, member, 7, keep, x, self.new, he, 1.)
        so, ho = pipeline.accumulate(data, member, 7, keep, x, self.old, he, 1.)
        np.testing.assert_array_equal(sn[..., self.k+1:], so[..., 1:])
        np.testing.assert_allclose(sn[..., :self.k+1].sum(-1), so[..., 0], rtol=1e-12, atol=0)
        self.assertGreaterEqual(int(np.count_nonzero(sn[0, :, 0, 0, :self.k+1].sum(0))), self.k)  # split is populated
        np.testing.assert_array_equal(hn[:, self.k+1:], ho[:, 1:])
        np.testing.assert_array_equal(hn[:, :self.k+1].sum(1), ho[:, 0])
        xr = self.cfg['xray']
        xn = pipeline.accumulate_xray(data, member, 7, keep, x, self.new, xr)
        xo = pipeline.accumulate_xray(data, member, 7, keep, x, self.old, xr)
        np.testing.assert_array_equal(xn[..., self.k+1:], xo[..., 1:])
        np.testing.assert_allclose(xn[..., :self.k+1].sum(-1), xo[..., 0], rtol=1e-12, atol=0)
        # particles exactly on a new inner edge go outward (searchsorted 'right'), as on every other edge
        for j, e in enumerate(self.new[1:self.k+1]):
            self.assertEqual(int(np.searchsorted(self.new, e, side='right'))-1, j+1)

    def test_k4_13_shell_grid_merges_onto_t1_grid(self):
        """BB T1: the K4 grid (T1 grid + K4_EXTRA_EDGES) hashes to the pre-T1 grid; its six innermost cells sum to the
        T1 central sphere [0, 0.006974) (rtol 1e-12, histograms exact) and every other shell is bitwise unchanged."""
        import hashlib
        k4 = np.sort(np.r_[self.new, K4_EXTRA_EDGES])
        self.assertEqual(len(k4), 115)
        self.assertEqual(hashlib.sha256(k4.tobytes()).hexdigest(), K4_STORAGE_SHA256)
        self.assertTrue(np.all(np.asarray(K4_EXTRA_EDGES) < self.new[1]))
        m = len(K4_EXTRA_EDGES)
        data, member, keep, x = self.particles(seed=13)
        x = np.r_[x, K4_EXTRA_EDGES]                     # particles exactly on the K4 edges go outward
        n = len(x)
        rng = np.random.default_rng(13)
        data = {k: np.r_[v, v[rng.integers(0, len(v), n-len(v))]] for k, v in data.items()}
        member = np.r_[member, np.full(n-len(member), 7)]
        keep = np.r_[keep, np.ones(n-len(keep), bool)]
        he = self.cfg['hsml_edges']
        sn, hn = pipeline.accumulate(data, member, 7, keep, x, self.new, he, 1.)
        sk, hk = pipeline.accumulate(data, member, 7, keep, x, k4, he, 1.)
        np.testing.assert_array_equal(sn[..., 1:], sk[..., m+1:])
        np.testing.assert_allclose(sn[..., 0], sk[..., :m+1].sum(-1), rtol=1e-12, atol=0)
        self.assertGreaterEqual(int(np.count_nonzero(sk[0, :, 0, 0, :m+1].sum(0))), m)   # K4 inner cells populated
        np.testing.assert_array_equal(hn[:, 1:], hk[:, m+1:])
        np.testing.assert_array_equal(hn[:, 0], hk[:, :m+1].sum(1))
        xr = self.cfg['xray']
        xn = pipeline.accumulate_xray(data, member, 7, keep, x, self.new, xr)
        xk = pipeline.accumulate_xray(data, member, 7, keep, x, k4, xr)
        np.testing.assert_array_equal(xn[..., 1:], xk[..., m+1:])
        np.testing.assert_allclose(xn[..., 0], xk[..., :m+1].sum(-1), rtol=1e-12, atol=0)
        for grid in (self.fit, np.asarray(T.references(self.cfg)['measurement_edges'])):
            a = P.rebin_density(sn/P.volume(self.new), self.new, grid)
            b = P.rebin_density(sk/P.volume(k4), k4, grid)
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)
            np.testing.assert_array_equal(I.coarsen_hist(hn[0], self.new, grid), I.coarsen_hist(hk[0], k4, grid))

    def test_fit_cut_and_fixed_cut_rebinning_unchanged(self):
        data, member, keep, x = self.particles(seed=12)
        he = self.cfg['hsml_edges']
        sn, hn = pipeline.accumulate(data, member, 7, keep, x, self.new, he, 1.)
        so, ho = pipeline.accumulate(data, member, 7, keep, x, self.old, he, 1.)
        ref = T.references(self.cfg)
        for grid in (self.fit, np.asarray(ref['measurement_edges'])):
            a = P.rebin_density(sn/P.volume(self.new), self.new, grid)
            b = P.rebin_density(so/P.volume(self.old), self.old, grid)
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)
            np.testing.assert_array_equal(I.coarsen_hist(hn[0], self.new, grid), I.coarsen_hist(ho[0], self.old, grid))
        for b_ in ref['per_mass_bin']:
            for field in ('P', 'E'):
                for cut in (b_[field]['raw'], ref['global_fixed'][field]):
                    fn, fo = T.shell_fraction(self.new, cut), T.shell_fraction(self.old, cut)
                    self.assertTrue(np.all((fn == 0) | (fn == 1)))
                    np.testing.assert_array_equal(fn[self.k+1:], fo[1:])
                    np.testing.assert_array_equal(fn[:self.k+1], fo[0])
                    y = sn[0, :, 0, 3].sum(0)/P.volume(self.new)
                    yo = so[0, :, 0, 3].sum(0)/P.volume(self.old)
                    self.assertAlmostEqual(P.integral(self.new, y, cut)/P.integral(self.old, yo, cut), 1., delta=1e-12)


def r1_synthetic_snapshot(root, cfg, n=420, seed=5, count_norm=2e5, noise=True, snap=1):
    """Tiny synthetic output root for prepare/analyse (BB R1): A2-ii kept side only; own-host-bound share
    1/(1 + (x/1.5)^4) of every quantity (the rest unbound); P/a2ii = B12 law x A_h, E/a2ii = B16 law x A_h (r200c = 1,
    p200 = PE_PER_Y_VOLUME, ne_scale = 1, so the stored sums are law x shell volume); counts = 3000 (M/1e14) x shell
    volume x E law / 4000 x count_norm/3000 ... (count_norm 2e5 default; 3000 leaves the 12.7-13.7 bin without a
    strict-trusted shell); log-normal amplitude A_h = exp(0.15 g_h) 10^(0.3 (x_h - 13.6)); smoothing lengths 1e-4 R200c.
    Schema 5 (noise=True): noise sums of c equal-weight particles per cell, S2 = k X^2 / c (k = 1.5 for y, as if the particle
    weights scatter, 1 for N_e; 0 where c = 0); noise=False writes a schema-4-like file without noise_sums."""
    rng = np.random.default_rng(seed)
    edges = np.asarray(cfg['storage_edges'])
    nb, nh = len(edges)-1, len(cfg['hsml_edges'])-1
    logm = np.sort(np.r_[rng.uniform(12.7, 14.1, n-20), rng.uniform(14.1, 14.6, 20)])
    amp = np.exp(.15*rng.standard_normal(n))*10**(.3*(logm-13.6))
    V = P.volume(edges)
    x = np.sqrt(np.maximum(edges[:-1], 1e-4)*edges[1:])
    bound = 1/(1+(x/1.5)**4)
    lawP, lawE = P.shell_model('P', [18., .5, 4.], edges), P.shell_model('E', [4000., .8, 3.8], edges)
    sums = np.zeros((n, 2, 3, 1, 6, nb))
    counts = np.floor(count_norm*10**(logm[:, None]-14)*V*lawE/4000)
    for q, base in ((0, counts), (1, counts*1e8), (2, np.tile(V, (n, 1))), (3, amp[:, None]*lawP*V),
                    (4, amp[:, None]*lawE*V), (5, amp[:, None]*lawP*V)):
        sums[:, 0, 0, 0, q] = base*bound
        sums[:, 0, 2, 0, q] = base*(1-bound)
    sums[:, :, :, :, 0] = np.round(sums[:, :, :, :, 0])
    hist = np.zeros((n, 2, nb, nh), np.uint64)
    hist[:, :, :, 0] = np.round(counts).astype(np.uint64)[:, None, :]
    cat = dict(halo_index=np.arange(n), m200c=10**logm, r200c=np.ones(n), r200m=np.ones(n)*1.6, r500c=np.ones(n)*.65,
               p200=np.ones(n)*P.PE_PER_Y_VOLUME, ne_scale=np.ones(n), weight=np.ones(n), block=rng.integers(0, 64, n),
               fold=rng.integers(0, 64, n), eps_over_r200c=np.ones(n)*1e-3)
    root.mkdir(parents=True, exist_ok=True)
    np.savez(root/'catalogue.npz', **cat)
    with h5py.File(root/'shell_sums.hdf5', 'w') as f:
        f['sums'], f['hsml_hist'] = sums, hist
        if noise:
            c = sums[:, :, :, :, 0]
            with np.errstate(divide='ignore', invalid='ignore'):
                f['noise_sums'] = np.stack([np.where(c > 0, k*sums[:, :, :, :, q]**2/np.maximum(c, 1), 0.)
                                            for q, k in ((3, 1.5), (4, 1.))], axis=-2)
    (root/'catalogue.json').write_text(json.dumps(dict(identity=pipeline.identity(cfg, snap)[0], redshift=0.0)))
    (root/'extraction_verification.json').write_text(json.dumps(dict(passed=True, merged_sha256=pipeline.sha(root/'shell_sums.hdf5'))))
    return cat


class StackingR1(unittest.TestCase):
    """BB R1_postprocessing_weights_median_scatter (2026-11-25): mass-flattening weights, weighted median/quantiles,
    jackknife/bootstrap errors, median and weighted fits, Lau+25 covariance and the prepare/analyse wiring, on synthetic
    data with known answers."""

    def test_mass_flat_weights_exact_group_answer(self):
        lo, hi = 13.0, 13.2
        counts = [40, 30, 20, 15, 10, 10, 10, 10]
        x = np.concatenate([13.0+.025*k+.025*(np.arange(c)+.5)/c for k, c in enumerate(counts)])
        x[-1] = 13.199
        w, info = R.mass_flat_weights(x, lo, hi)
        N, L = len(x), 13.199-lo
        self.assertEqual((info['n_sub'], info['n_groups'], info['unit']), (8, 8, False))
        self.assertAlmostEqual(w.sum(), N, places=10)
        e = R.flat_sub_edges(lo, 13.199, .025)
        k = np.clip(np.searchsorted(e, x, side='right')-1, 0, len(e)-2)
        for j in range(8):
            # sum of weights in each group = N D_g / (h_T - lo): uniform in log M at group resolution
            np.testing.assert_allclose(w[k == j].sum(), N*(e[j+1]-e[j])/L, rtol=1e-12)
        self.assertAlmostEqual(R.neff(w), w.sum()**2/(w*w).sum(), places=12)
        # sparse top sub-bins merge from the top until a group holds >= 10 haloes
        x2 = np.r_[np.full(50, 13.01), np.full(3, 13.035), np.full(4, 13.06), np.full(5, 13.085)]
        w2, i2 = R.mass_flat_weights(x2, 13.0, 13.1)
        self.assertEqual(i2['n_groups'], 2)
        np.testing.assert_allclose(w2[:50].sum(), 62*.025/.085, rtol=1e-12)
        np.testing.assert_allclose(w2[50:], w2[-1])
        # fewer than 20 haloes: unit weights; multiplicities equal an expanded sample
        np.testing.assert_array_equal(R.mass_flat_weights(x[:15], lo, hi)[0], np.ones(15))
        c = np.random.default_rng(3).integers(0, 4, len(x)).astype(float)
        wc, _ = R.mass_flat_weights(x, lo, hi, c)
        we, _ = R.mass_flat_weights(np.repeat(x, c.astype(int)), lo, hi)
        np.testing.assert_allclose(np.repeat(wc, c.astype(int)), we, rtol=1e-12)
        self.assertAlmostEqual(float((c*wc).sum()), c.sum(), places=9)

    def test_mass_flat_weights_flatten_a_power_law(self):
        rng = np.random.default_rng(11)
        lo, hi, s = 13.5, 13.7, -2.5
        u = rng.uniform(size=20000)
        x = lo+np.log10(1+u*(10**(s*(hi-lo))-1))/s           # inverse CDF of dn/dx proportional to 10^(s x)
        w, info = R.mass_flat_weights(x, lo, hi)
        e = R.flat_sub_edges(lo, info['h_T'], .025)
        k = np.clip(np.searchsorted(e, x, side='right')-1, 0, len(e)-2)
        dens = np.bincount(k, weights=w)/np.diff(e)
        np.testing.assert_allclose(dens, len(x)/(info['h_T']-lo), rtol=1e-12)
        self.assertLess(abs(np.average(x, weights=w)-(lo+info['h_T'])/2), 1e-3)
        self.assertLess(abs(x.mean()-(lo+info['h_T'])/2+0.0137), 0.01)   # unit node sits low (steep mass function)
        self.assertTrue(.85 < R.neff(w)/len(x) < 1)

    def test_weighted_median_and_quantiles_known_answers(self):
        rng = np.random.default_rng(7)
        for n in (101, 100):
            v = rng.lognormal(size=(n, 5))
            v[:7, 2] = 0.
            order, vs = R.sort_columns(v)
            med, (q16, q84) = R.weighted_quantiles(vs, order, np.ones(n))
            np.testing.assert_array_equal(med, np.median(v, axis=0))
            np.testing.assert_array_equal(q16, np.percentile(v, 16, axis=0, method='inverted_cdf'))
            np.testing.assert_array_equal(q84, np.percentile(v, 84, axis=0, method='inverted_cdf'))
            c = rng.integers(0, 4, n).astype(float)
            mc, _ = R.weighted_quantiles(vs, order, c, quantiles=())
            np.testing.assert_array_equal(mc, np.median(np.repeat(v, c.astype(int), axis=0), axis=0))
            mz, _ = R.weighted_quantiles(vs, order, np.ones(n), quantiles=(), nonzero=True)
            self.assertEqual(mz[2], np.median(v[7:, 2]))
            np.testing.assert_array_equal(R.stack_target(v, np.ones(n), 'median'), np.median(v, axis=0))
        z = np.zeros((10, 1))
        o, zs = R.sort_columns(z)
        self.assertEqual(R.weighted_quantiles(zs, o, np.ones(10), ())[0][0], 0.)
        self.assertTrue(np.isnan(R.weighted_quantiles(zs, o, np.ones(10), (), nonzero=True)[0][0]))

    def test_jackknife_and_bootstrap_errors(self):
        rng = np.random.default_rng(9)
        n = 600
        block = rng.integers(0, 64, n)
        v = rng.lognormal(size=(n, 3))
        x = rng.uniform(14.1, 14.3, n)
        opts = R.stacking_options({})
        out = R.stack_with_errors(v, x, 14.1, 14.3, block, opts, 'unit', n_boot=300, rng=np.random.default_rng(1))
        N = np.bincount(block, minlength=64).astype(float)
        S = np.stack([np.bincount(block, weights=v[:, j], minlength=64) for j in range(3)], axis=1)
        rel, G = R.jk_rel(N, S)                                   # the F2 merging-rule jackknife (independent code)
        np.testing.assert_allclose(out['jk_se']['mean']/out['full']['mean'], rel, rtol=1e-10)
        self.assertEqual(out['n_blocks'], G)
        np.testing.assert_allclose(out['boot_se']['mean'], v.std(0, ddof=1)/np.sqrt(n), rtol=.15)
        self.assertTrue(np.all(out['boot_se']['median'] > 0) and np.all(np.isfinite(out['jk_se']['median'])))
        flat = R.stack_with_errors(v, x, 14.1, 14.3, block, opts, 'mass_flat_hist')
        w, _ = R.mass_flat_weights(x, 14.1, 14.3)
        np.testing.assert_allclose(flat['full']['mean'], w @ v/w.sum(), rtol=1e-12)
        self.assertAlmostEqual(flat['n_eff'], R.neff(w), places=9)

    def _fit(self, cfg, field, pars, data, logm):
        n = len(data)
        cat = dict(weight=np.ones(n), m200c=10**logm, fold=np.arange(n) % 4, eps_over_r200c=np.ones(n)*1e-4)
        fine, coarse = np.asarray(cfg['storage_edges']), np.asarray(cfg['fit_edges'])
        return postprocess.fit_bin(cfg, field, 'global_fixed', 1.43, 14.1, 14.3, data, np.ones_like(data)*1000,
                                   np.ones((n, len(coarse)-1))*1e-3, cat, fine, coarse)

    def test_median_fit_recovers_law_and_mean_carries_lognormal_bias(self):
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        fine = np.asarray(cfg['storage_edges'])
        eps = np.linspace(-2, 2, 41)
        logm = np.full(41, 14.2)
        for field, pars in [('P', [18., .5, 4.]), ('E', [4000., .8, 3.8])]:
            data = P.shell_model(field, pars, fine)[None, :]*np.exp(.05*eps)[:, None]
            cfg['stacking'] = dict(statistic='median')
            med = self._fit(cfg, field, pars, data, logm)
            np.testing.assert_allclose(med['parameters'], pars, rtol=1e-5)
            self.assertTrue(med['passes_configured_gate'] and med['statistic'] == 'median')
            cfg['stacking'] = dict(statistic='mean')
            mean = self._fit(cfg, field, pars, data, logm)
            np.testing.assert_allclose(mean['parameters'][0], pars[0]*np.exp(.05*eps).mean(), rtol=1e-5)
            np.testing.assert_allclose(mean['parameters'][1:], pars[1:], rtol=1e-5)
            np.testing.assert_allclose(mean['stack35'], mean['mean35'], rtol=0)
            self.assertTrue(all(q['heldout_noise_RMS_percent'] > 0 for q in mean['heldout'] + med['heldout']))

    def test_mass_flat_fit_is_the_weighted_mean_and_gate_uses_neff(self):
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        fine = np.asarray(cfg['storage_edges'])
        logm = np.r_[np.linspace(14.101, 14.199, 32), np.linspace(14.201, 14.299, 8)]
        amp = 10**(.5*(logm-14.2))
        pars = [18., .5, 4.]
        data = P.shell_model('P', pars, fine)[None, :]*amp[:, None]
        cfg['stacking'] = dict(weights='mass_flat_hist')
        out = self._fit(cfg, 'P', pars, data, logm)
        w, _ = R.mass_flat_weights(logm, 14.1, 14.3)
        np.testing.assert_allclose(out['parameters'][0], pars[0]*np.average(amp, weights=w), rtol=1e-5)
        self.assertAlmostEqual(out['n_eff'], R.neff(w), places=9)
        self.assertAlmostEqual(out['node_log_mass'], float(np.average(logm, weights=w)), places=12)
        for q in out['heldout']:
            test = np.arange(40) % 4 == q['fold']
            # 10 held-out haloes < unit_below = 20: the fold keeps the bin's own weights restricted to it (BB S5_schema5,
            # small_subset 'parent', the default); R1 recomputed them on the fold, which fell back to unit weights
            self.assertAlmostEqual(q['n_eff_test'], R.neff(w[test]), places=9)
            self.assertLess(q['n_eff_test'], 10)
        unit = dict(cfg, stacking=dict(weights='mass_flat_hist', mass_flat=dict(small_subset='unit')))
        for q in self._fit(unit, 'P', pars, data, logm)['heldout']:   # the R1 behaviour stays available
            test = np.arange(40) % 4 == q['fold']
            self.assertAlmostEqual(q['n_eff_test'], R.neff(R.mass_flat_weights(logm[test], 14.1, 14.3)[0]), places=9)
            self.assertAlmostEqual(q['n_eff_test'], 10., places=9)
        self.assertTrue(out['n_eff'] < 40)
        cfg['minimum_validation_haloes'] = int(np.floor(out['n_eff']))+1          # between N_eff and N
        self.assertFalse(self._fit(cfg, 'P', pars, data, logm)['passes_configured_gate'])
        cfg['stacking'] = dict(weights='unit')
        self.assertTrue(self._fit(cfg, 'P', pars, data, logm)['passes_configured_gate'])

    def test_lau_covariance_known_answers(self):
        rng = np.random.default_rng(21)
        n, ns = 3000, 3
        u = rng.uniform(13.0, 13.4, n)
        block = rng.integers(0, 64, n)
        A = rng.normal(size=(2*ns, 2*ns))*.1
        Ct = A @ A.T+np.diag(np.full(2*ns, .01))
        mu, beta = rng.normal(size=2*ns), rng.normal(size=2*ns)
        delta = rng.multivariate_normal(np.zeros(2*ns), Ct, n)
        Y = mu+beta*(u-13.2)[:, None]+delta
        prof = dict(P=np.c_[np.ones((n, 1)), np.exp(Y[:, :ns])], E=np.c_[np.ones((n, 1)), np.exp(Y[:, ns:])])
        counts = np.full((n, ns+1), 100.)
        opts = R.covariance_options({})
        out = R.lau_covariance(u, prof, counts, block, [1, 2, 3], opts)
        self.assertEqual((out['status'], out['n_used']), ('ok', n))
        se = np.sqrt((np.outer(np.diag(Ct), np.diag(Ct))+Ct**2)/(n-1))
        self.assertLess(np.max(np.abs(out['kllr']['C']-Ct)/se), 5)
        Cb = Ct+np.outer(beta, beta)*u.var(ddof=1)
        self.assertLess(np.max(np.abs(out['bin_mean']['C']-Cb)/np.sqrt(se**2+(np.outer(beta, beta)*u.var()*.06)**2)), 5)
        np.testing.assert_allclose(out['bin_mean']['C'], np.cov(Y, rowvar=False, ddof=1), rtol=1e-10, atol=1e-14)
        ratio = np.diag(out['kllr']['C_jk_se'])/np.diag(se)
        self.assertTrue(np.all((ratio > .6) & (ratio < 1.6)), ratio)
        # local slope at the node: kernel 0.2 dex over a 0.4-dex bin, so about half the haloes and sd(u) ~ 0.1 dex
        self.assertTrue(np.all(np.abs(out['kllr']['slope_at_node']-beta) < 5*np.sqrt(np.diag(Ct))/(np.sqrt(n/2)*.1)))
        np.testing.assert_allclose(np.diag(out['kllr']['corr']), 1, rtol=1e-12)
        # a purely linear trend leaves no scatter after KLLR
        lin = dict(P=np.exp(mu[:ns]+beta[:ns]*(u-13.2)[:, None]), E=np.exp(mu[ns:]+beta[ns:]*(u-13.2)[:, None]))
        z = R.lau_covariance(u, lin, counts[:, 1:], block, [0, 1, 2], opts)
        self.assertLess(np.max(np.abs(z['kllr']['C'])), 1e-20)
        # grid KLLR equals the exact per-halo KLLR for a curved trend
        q = np.c_[(u-13.2)**2, np.sin(8*u)]
        tg, _ = R.kllr_trend(u, q, None, .2, .01)
        te, _ = R.kllr_trend(u, q, None, .2, .01, exact=True)
        self.assertLess(np.max(np.abs(tg-te)/q.std(0)), 1e-3)   # node interpolation error ~ step^2/8 |trend''|
        # complete case: one zero value removes that halo; the trimming option drops a sparse inner shell
        prof['E'][5, 2] = 0.
        one = R.lau_covariance(u, prof, counts, block, [1, 2, 3], opts)
        self.assertEqual((one['n_used'], one['n_excluded_nonpositive']), (n-1, 1))
        prof['P'][:900, 1] = 0.
        trim = R.lau_covariance(u, prof, counts, block, [1, 2, 3], dict(opts, max_excluded_fraction=.05))
        self.assertEqual(trim['shells'], [2, 3])
        self.assertEqual(trim['n_used'], n-1)

    def test_prepare_and_analyse_with_stacking_options(self):
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        cfg['stacking'] = dict(products=dict(n_boot=8))
        with tempfile.TemporaryDirectory() as work, patch.object(pipeline, 'guard'):
            cfg['output_root'] = work
            root = Path(work)/'0001'
            cat = r1_synthetic_snapshot(root, cfg)
            out = I.prepare(cfg, 1)
            st = out['stacking']
            self.assertEqual(st['options']['weights'], 'unit')
            self.assertEqual(st['fit_binning'], 'adaptive_merged')
            logm = np.log10(cat['m200c'])
            fine, coarse = np.asarray(cfg['storage_edges']), np.asarray(cfg['fit_edges'])
            with h5py.File(root/'fitting_inputs.hdf5') as f, h5py.File(root/'stack_statistics.hdf5') as s:
                for name, info in st['weight_columns'].items():
                    col = f[f'weights/{name}/mass_flat_hist'][:]
                    for b in info:
                        rows = np.flatnonzero((logm >= b['log_mass_low']-1e-10) & (logm < b['log_mass_high']-1e-10))
                        if len(rows):
                            np.testing.assert_array_equal(col[rows], R.mass_flat_weights(logm[rows], b['log_mass_low'], b['log_mass_high'])[0])
                b = next(b for b in out['fit_bins'] if b['n_haloes'] >= 30)
                rows = np.flatnonzero((logm >= b['log_mass_low']-1e-10) & (logm < b['log_mass_high']-1e-10))
                g = s[f"bins/{b['label']}"]
                v35 = P.rebin_density(f['P/a2ii'][:][rows], fine, coarse)
                np.testing.assert_allclose(g['fit/P/unit/mean'][:], v35.mean(0), rtol=1e-12)
                np.testing.assert_array_equal(g['fit/P/unit/median'][:], np.median(v35, axis=0))
                np.testing.assert_allclose(g['storage/E/unit/mean'][:], f['E/a2ii'][:][rows].mean(0), rtol=1e-12)
                self.assertEqual(g['covariance'].attrs['status'], 'ok')
                C = g['covariance/kllr/C'][:]
                self.assertEqual(C.shape, (2*len(g['covariance/shells'][:]),)*2)
                self.assertTrue(np.all(np.linalg.eigvalsh(C) > -1e-12))
            for statistic in ('mean', 'median'):
                cfg['stacking'] = dict(statistic=statistic, products=dict(n_boot=8))
                res = postprocess.analyse(cfg, 1, 'global_fixed')[0]
                self.assertTrue(res['records'])
                self.assertTrue(all(r['statistic'] == statistic for r in res['records']))
            r = next(r for r in res['records'] if r['log_mass_low'] == b['log_mass_low'] and r['field'] == 'P')
            with h5py.File(root/'stack_statistics.hdf5') as s:
                np.testing.assert_array_equal(r['stack35'], s[f"bins/{b['label']}/fit/P/unit/median"][:])
            cfg['stacking'] = dict(weights='mass_flat_hist')
            with self.assertRaises(ValueError):
                postprocess.analyse(cfg, 1, 'global_fixed')
            # flattened preparation: B32 measurements and fits use the weights; nodes move up in every populated bin
            cfg['stacking'] = dict(weights='mass_flat_hist', products=dict(enabled=False))
            out2 = I.prepare(cfg, 1)
            for a, c in zip(out['fit_bins'], out2['fit_bins']):
                if a['n_haloes'] >= 20:
                    self.assertGreaterEqual(c['node_stack'], a['node']-1e-12)
                    self.assertLessEqual(c['n_eff'], a['n_haloes']+1e-9)
            res2 = postprocess.analyse(cfg, 1, 'global_fixed')[0]
            self.assertTrue(all(r['stacking_weights'] == 'mass_flat_hist' for r in res2['records']))

    def test_prepare_writes_null_for_an_empty_criterion_band(self):
        """Pre-existing failure found by BB R1: few particles leave a merged bin without trusted shells; its 0/0
        jackknife error (NaN) used to stop prepare() in write_json. It is now written as null."""
        cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        cfg['stacking'] = dict(products=dict(enabled=False))
        with tempfile.TemporaryDirectory() as work, patch.object(pipeline, 'guard'):
            cfg['output_root'] = work
            r1_synthetic_snapshot(Path(work)/'0001', cfg, count_norm=3000)
            out = I.prepare(cfg, 1)
            self.assertTrue(any(b['P/a2ii']['rel']['full'] is None for b in out['mass_binning']['bins'] if 'P/a2ii' in b))
            text = (Path(work)/'0001'/'radius_comparison.json').read_text()
            self.assertNotIn('NaN', text)


W = Path('/net/schelde/data2/nagainis/HalfDome_runtime/BB_shell_base_preflight_20261109')
REFS = Path(__file__).resolve().parent.parent/'refs'
V2_ROOT = Path('/net/schelde/data2/nagainis/HalfDome_runtime/fullsnap_v2_schema5')
# BB V1S_stage1_verify (2026-11-30): four of the historical inputs below lived in the pre-v2 production tree
# fullsnap_B32_no_recent_AGN_20261019, which BB D1_disk_cleanup deleted on 2026-11-30 at the user's request.
DELETED_TREE = 'fullsnap_B32_no_recent_AGN_20261019'
DELETED_REASON = (f'its input fitting_inputs.hdf5 was in {DELETED_TREE}, deleted 2026-11-30 by BB D1_disk_cleanup (user request; '
                  'receipt tests/D1_disk_cleanup/receipts/tree_delete_fullsnap_B32_no_recent_AGN_20261019.json). The frozen BB '
                  'reference values were measured on that pre-v2 product and cannot be recomputed from another one; the '
                  'schema-5 v2 products are reproduced by test_v2_b32_cuts_and_b24_edges.')


@unittest.skipUnless(W.is_dir() and REFS.is_dir(), 'maas-only reproduction of the BB results')
class MaasReproduction(unittest.TestCase):
    """Reproduce F2 recommended_binning (from the T0/F2 sums), F4 and G1 B24 edges and T9 first crossings on the pre-v2
    products that still exist, and (BB V1S_stage1_verify, 2026-11-30) the B32 cuts and B24 edges of the schema-5 v2 products.

    Historical part: one test per BB reference output. A test whose input product is absent is SKIPPED with the reason
    (DELETED_REASON when it was in the tree that BB D1_disk_cleanup removed); it never passes silently.
    v2 part: test_v2_b32_cuts_and_b24_edges recomputes, with the runner functions (truncation.measure, postrules.b24_edge, the
    calls of prepare_inputs.rule_products), the first-crossing B32 cut of every chosen fit bin from the saved per-halo
    profiles of fitting_inputs.hdf5 and the B24 inner edge for the recomputed and the shared fixed cut, and compares them with
    (a) radius_comparison.json fit_bins (the product) and (b) the independent recomputation of BB V0_stage0_verify (own code
    from the raw shell sums, no runner module; refs/V0_v2_reference.json, built from V0 out/verify_z{0,1,2}.json).
    """

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(W/'common'))
        import bb_common as B
        import bb_cache as BC
        cls.B, cls.BC = B, BC
        cls.cfg = pipeline.load_config(Path(__file__).with_name('config.json'))
        cls.report = {}

    def need(self, key):
        """Skip (with the reason) when the historical input of BB output `key` is absent."""
        path = self.B.paths(key)['fit']
        if not path.exists():
            reason = DELETED_REASON if DELETED_TREE in str(path) else 'its input is absent'
            self.report.setdefault('skipped', {})[f'{self.id().split(".")[-1]}:{key}'] = f'{path}: {reason}'
            _dump(self.report)
            self.skipTest(f'{key} ({path}) absent: {reason}')

    def test_f2_recommended_binning(self):
        rec = json.loads((REFS/'F2_RESULTS.json').read_text())['recommended_binning']
        cuts = (1.4292318223876546, 1.434838668836682)
        out = {}
        for want in rec:
            key = want['output']
            z = np.load(W/'tests/F2_bins_weights/out'/f'blocksub_{key}.npz')
            c = self.BC.load(key)
            ia, ie = self.BC.DATASETS.index('counts/a2ii'), self.BC.RES_TESTS.index('all_four')
            sums = R.Sums(z['n'], z['slogm'], z['S1'], z['edges'], c.fit_edges,
                          res_n=np.asarray(c._small('subbin/n'), float),
                          res_pass=np.asarray(c._small('resolution/pass_subbin'))[:, ie].astype(float),
                          res_cnt=np.asarray(c.read('subbin/S1', (slice(0, R.N_SUB), ia)), float),
                          eps4=np.asarray(c._small('resolution/eps4_median'), float))
            got = R.binning_summary(R.adaptive_bins(sums, cuts, self.cfg))
            ok = (np.allclose(got['bin_edges_log10M'], want['bin_edges_log10M'], atol=1e-9)
                  and got['top_bin_n'] == want['top_bin_n'] and abs(got['top_bin_node']-want['top_bin_node']) < 5e-5
                  and all(abs(got['top_bin_rel_err_pct'][ds][b]-want['top_bin_rel_err_pct'][ds][b]) < 5e-3
                          for ds in ('P/a2ii', 'E/a2ii') for b in ('inner', 'middle', 'outer', 'full'))
                  and got['all_bins_pass'] == want['all_bins_pass'])
            out[key] = dict(equal=bool(ok), got=got['bin_edges_log10M'][-3:], want=want['bin_edges_log10M'][-3:],
                            top_n=[got['top_bin_n'], want['top_bin_n']], node=[got['top_bin_node'], want['top_bin_node']])
        self.report['F2'] = out
        _dump(self.report)
        self.assertTrue(all(v['equal'] for v in out.values()), out)

    _data = {}

    def arrays(self, key):
        """Full per-halo arrays of one output (production fitting_inputs, canonical bb_common product)."""
        if key not in self._data:
            self._data.clear()
            names = ['P/hb', 'P/all', 'E/hb', 'E/all', 'counts/hb', 'counts/a2ii', 'smoothing/all_legacy']
            with h5py.File(self.B.paths(key)['fit'], 'r') as f:
                a = {nm: np.concatenate([f[nm][i:i+100_000] for i in range(0, f[nm].shape[0], 100_000)]) for nm in names}
                a['logm'] = np.log10(f['haloes/m200c'][:])
                a['edges'], a['fit'], a['meas'] = f['edges'][:], f['fit_edges'][:], f['measurement_edges'][:]
            self._data[key] = a
        return self._data[key]

    def f4_b24_edges(self, key):
        self.need(key)
        want_all = json.loads((REFS/'F4_summary.json').read_text())['edges']
        out = {}
        a = self.arrays(key)
        idx = self.B.bin_index(a['logm'])
        for lab, want in want_all[key].items():
            b = next(i for i in range(self.B.N_BINS) if self.B.bin_label(i) == lab)
            rows = idx == b
            if not rows.any():
                continue
            e = R.b24_edge(a['counts/a2ii'][rows], a['edges'], a['fit'], 1.4292318223876546)
            got = None if e['edge'] is None else round(e['edge'], 4)
            out[f'{key}:{lab}'] = dict(got=got, want=want['B24'], equal=got == want['B24'], n=int(rows.sum()))
        self.report.setdefault('F4_B24', {}).update(out)
        _dump(self.report)
        self.assertTrue(out, f'no F4 bin compared for {key}')
        self.assertTrue(all(v['equal'] for v in out.values()), {k: v for k, v in out.items() if not v['equal']})

    def test_f4_b24_edges_L1_z0(self):
        self.f4_b24_edges('L1_z0')

    def test_f4_b24_edges_L1_z1(self):
        self.f4_b24_edges('L1_z1')

    def test_f4_b24_edges_L1_z2(self):
        self.f4_b24_edges('L1_z2')

    def t9_first_crossing(self, key, with_g1=False):
        self.need(key)
        out, worst = {}, 0.
        a = self.arrays(key)
        t9 = json.loads((W/'tests/T9/out'/f'stack_{key}.json').read_text())['bins']
        fine, meas = a['edges'], a['meas']
        for lab, item in t9.items():
            lo, hi = (float(v) for v in lab.split('-'))
            rows = (a['logm'] >= lo-1e-10) & (a['logm'] < hi-1e-10)
            if not rows.any():
                continue
            cnt = R.P.rebin_density(a['counts/hb'][rows].sum(0)/R.P.volume(fine), fine, meas)*R.P.volume(meas)
            low = hi <= 13.5+1e-9
            for F in ('P', 'E'):
                bd = R.P.rebin_density(a[f'{F}/hb'][rows].mean(0), fine, meas)
                tt = R.P.rebin_density(a[f'{F}/all'][rows].mean(0), fine, meas)
                m = T.measure(meas, bd, tt, cnt, a['smoothing/all_legacy'][rows] if low else None, low, rule='first')
                want = item[F]['production']['first']
                rel = None if want is None or m['cut'] is None else abs(m['cut']/want-1)
                ok = (want is None and m['cut'] is None) or (rel is not None and rel < 1e-10)
                worst = max(worst, rel or 0.)
                out[f'T9:{key}:{lab}:{F}'] = dict(got=m['cut'], want=want, last=m['last'], equal=bool(ok))
        if with_g1:
            g1 = json.loads((W/'tests/G1_merged_bins_2halo/out/g1_L1_z0.json').read_text())['entries']
            for name, e in g1.items():
                if e['kind'] not in ('bin', 'merged'):
                    continue                                   # equal-weight variant uses other weights
                rows = (a['logm'] >= e['lo']-1e-10) & (a['logm'] < e['hi']-1e-10)
                cnt = R.P.rebin_density(a['counts/hb'][rows].sum(0)/R.P.volume(fine), fine, meas)*R.P.volume(meas)
                for F, fe in e['fields'].items():
                    bd = R.P.rebin_density(a[f'{F}/hb'][rows].mean(0), fine, meas)
                    tt = R.P.rebin_density(a[f'{F}/all'][rows].mean(0), fine, meas)
                    m = T.measure(meas, bd, tt, cnt, None, False, rule='first')
                    gcut = np.asarray(fe['gcut'])
                    frac = R.empty_fraction(a['counts/a2ii'][rows], fine, gcut)
                    k = R.first_edge(frac <= .16+1e-12, len(gcut)-2, 1)
                    edge = None if k is None else float(gcut[k])
                    rel = abs(m['cut']/fe['cut']['cut']-1)
                    worst = max(worst, rel)
                    ok = (rel < 1e-10 and edge == fe['inner_edges']['B24']
                          and np.allclose(frac, fe['empty_fraction_gcut'], rtol=0, atol=1e-15))
                    out[f'G1:{name}:{F}'] = dict(cut=[m['cut'], fe['cut']['cut']], B24=[edge, fe['inner_edges']['B24']],
                                                 equal=bool(ok), n=int(rows.sum()))
        rep = self.report.setdefault('T9_G1', dict(worst_relative_cut_difference=0., cells={}))
        rep['worst_relative_cut_difference'] = max(rep['worst_relative_cut_difference'], worst)
        rep['cells'].update(out)
        _dump(self.report)
        self.assertTrue(out, f'no T9 bin compared for {key}')
        self.assertTrue(all(v['equal'] for v in out.values()), {k: v for k, v in out.items() if not v['equal']})

    def test_t9_first_crossing_and_g1_cuts_and_edges_L1_z0(self):
        self.t9_first_crossing('L1_z0', with_g1=True)

    def test_t9_first_crossing_L1_z0p15(self):
        self.t9_first_crossing('L1_z0.15')

    def test_t9_first_crossing_L1_z0p3(self):
        self.t9_first_crossing('L1_z0.3')

    @staticmethod
    def rows_of(f, names, rows, block=51_200):
        """f[name][rows] for sorted rows, read in row blocks (one pass per dataset; no h5py point selection)."""
        out = {}
        for nm in names:
            ds = f[nm]
            buf = np.empty((len(rows),)+ds.shape[1:], ds.dtype)
            for lo in range(int(rows[0]) - int(rows[0]) % block, int(rows[-1])+1, block):
                hi = min(lo+block, ds.shape[0])
                j0, j1 = np.searchsorted(rows, [lo, hi])
                if j1 > j0:
                    buf[j0:j1] = ds[lo:hi][rows[j0:j1]-lo]
            out[nm] = buf
        return out

    def test_v2_b32_cuts_and_b24_edges(self):
        # Schema-5 v2 outputs (BB V1S_stage1_verify): runner recomputation = product = BB V0 own-code values.
        ref_path = REFS/'V0_v2_reference.json'
        if not ref_path.exists() or not V2_ROOT.is_dir():
            self.skipTest(f'v2 reference {ref_path} or v2 output root {V2_ROOT} absent')
        ref = json.loads(ref_path.read_text())
        ie = self.cfg['inner_edge_rule']
        names = ['P/hb', 'P/all', 'E/hb', 'E/all', 'counts/hb', 'counts/a2ii', 'smoothing/all_legacy']
        out, worst = {}, dict(vs_product=0., vs_v0=0.)
        for snap, item in ref['outputs'].items():
            root = V2_ROOT/f'{int(snap):04d}'
            if not (root/'fitting_inputs.hdf5').exists():
                self.fail(f'v2 product {root}/fitting_inputs.hdf5 is missing')
            rc = json.loads((root/'radius_comparison.json').read_text())
            rcb = {b['label']: b for b in rc['fit_bins']}
            with h5py.File(root/'fitting_inputs.hdf5', 'r') as f:
                logm = np.log10(f['haloes/m200c'][:])
                fine, fit, meas = f['edges'][:], f['fit_edges'][:], f['measurement_edges'][:]
                sel = {lab: np.flatnonzero((logm >= b['lo']-1e-10) & (logm < b['hi']-1e-10)) for lab, b in item['bins'].items()}
                allrows = np.unique(np.concatenate(list(sel.values())))
                a = self.rows_of(f, names, allrows)
            for lab, b in item['bins'].items():
                p = np.searchsorted(allrows, sel[lab])
                self.assertEqual(len(p), rcb[lab]['n_haloes'])
                self.assertEqual(len(p), b['n_haloes'])
                cnt = R.P.rebin_density(a['counts/hb'][p]/R.P.volume(fine), fine, meas)*R.P.volume(meas)
                low = b['hi'] <= 13.5+1e-9
                for F in ('P', 'E'):
                    bd = R.P.rebin_density(a[f'{F}/hb'][p], fine, meas).mean(axis=0)
                    tt = R.P.rebin_density(a[f'{F}/all'][p], fine, meas).mean(axis=0)
                    m = T.measure(meas, bd, tt, cnt.sum(axis=0), a['smoothing/all_legacy'][p], low, rule=self.cfg['b32_crossing_rule'])
                    prod, v0 = rcb[lab]['measured'][F]['cut'], b[F]['B32_own']
                    r_prod = abs(m['cut']/prod-1)
                    r_v0 = abs(m['cut']-v0)
                    worst['vs_product'] = max(worst['vs_product'], r_prod)
                    worst['vs_v0'] = max(worst['vs_v0'], r_v0)
                    edges = {}
                    for name, cut in (('recomputed', m['cut']), ('global_fixed', rcb[lab]['inner_edge_B24'][F]['global_fixed']['cut'])):
                        e = R.b24_edge(a['counts/a2ii'][p], fine, fit, cut, ie['max_empty_fraction'], ie['empty_below_particles'], ie['kmin'])
                        pe = rcb[lab]['inner_edge_B24'][F][name]
                        edges[name] = dict(k=e['k'], kc=e['kc'], product_k=pe['k'], product_kc=pe['kc'], v0_own_k=b[F]['B24_own_k'][name],
                                           equal=e['k'] == pe['k'] and e['kc'] == pe['kc'] and e['k'] == b[F]['B24_own_k'][name])
                    ok = r_prod < 1e-10 and r_v0 < 1e-9 and all(v['equal'] for v in edges.values())
                    out[f'v2:{int(snap):04d}:{lab}:{F}'] = dict(cut=m['cut'], product=prod, v0_own=v0, rel_vs_product=r_prod, abs_vs_v0=r_v0,
                                                                B24=edges, n=int(len(p)), equal=bool(ok))
        self.report['v2_B32_B24'] = dict(source=ref['source'], worst=worst, cells=out)
        _dump(self.report)
        self.assertEqual(len(out), 2*sum(len(i['bins']) for i in ref['outputs'].values()))
        self.assertTrue(all(v['equal'] for v in out.values()), {k: v for k, v in out.items() if not v['equal']})


def _dump(report):
    import os
    path = Path(os.environ.get('V2_REPRO_OUT', REFS.parent.parent/'out'/'maas_reproduction.json'))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, default=float))


if __name__ == '__main__':
    unittest.main(verbosity=2)
