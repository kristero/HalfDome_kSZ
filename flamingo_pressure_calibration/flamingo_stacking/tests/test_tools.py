"""Tests of the package tools (show_choices.py, configure.py, choices_catalog.py) and of the runner copy.

Standard library + the runner's own modules (imported from runner/fullsnap_production_v2 of this package).
Light: about a minute on a laptop with 2 threads and < 1 GB RAM; no data, no cluster.
  OMP_NUM_THREADS=2 python -B tests/test_tools.py        (scipy may need LD_LIBRARY_PATH=<env>/lib)
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parents[1]
TOOLS = PACKAGE/'tools'
RUNNER = PACKAGE/'runner'/'fullsnap_production_v2'
sys.path.insert(0, str(TOOLS))
import choices_catalog as K  # noqa: E402

ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
           MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2', NUMBA_NUM_THREADS='2')


def run(*args, cwd=PACKAGE):
    return subprocess.run([sys.executable, '-B', *map(str, args)], cwd=cwd, env=ENV, capture_output=True, text=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_sums(sums_file, base):
    bad = []
    for line in Path(sums_file).read_text().splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            if sha(Path(base)/name.strip().lstrip('*')) != digest:
                bad.append(name)
    return bad


class Catalogue(unittest.TestCase):
    """The level table agrees with the identity functions parsed from the runner code."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = K.load_json(K.DEFAULT_CONFIG)
        cls.ids = K.code_identity()
        cls.leaves = ['.'.join(p) for p in K.leaf_paths(cls.cfg)]

    def test_identity_keys_from_code(self):
        self.assertEqual(self.ids['extraction']['keys'],
                         ['schema_version', 'data_root', 'run', 'log_mass_min', 'paint_mass_min_Msun', 'seed',
                          'storage_edges', 'hsml_edges', 'agn_selection', 'xray', 'noise_sums'])
        self.assertEqual(self.ids['grid']['keys'], ['schema_version', 'data_root', 'run'])
        self.assertEqual(self.ids['grid']['block'], 'gas_grid')
        self.assertEqual(self.ids['grid']['block_excluded'], ['retain_file_meshes'])

    def test_extraction_level_iff_identity_key(self):
        keys = self.ids['extraction']['keys']
        for path in self.leaves + list(K.CODE_DEFAULT_KEYS):
            in_identity = path.split('.')[0] in keys
            self.assertEqual(K.EXTRACTION in K.levels_for(path), in_identity, path)

    def test_grid_level_iff_grid_identity(self):
        keys = self.ids['grid']['keys']
        for path in self.leaves + list(K.CODE_DEFAULT_KEYS):
            top = path.split('.')
            in_grid = top[0] in keys or (top[0] == 'gas_grid' and top[1] not in self.ids['grid']['block_excluded'])
            via_provenance = path.startswith('xray.band_')          # pipeline.provenance, hashed by grid_identity
            self.assertEqual(K.GRID in K.levels_for(path), in_grid or via_provenance, path)

    def test_every_key_has_a_rule_and_a_section(self):
        for path in self.leaves + list(K.CODE_DEFAULT_KEYS):
            self.assertIsNotNone(K.rule_for(path), path)
            self.assertIsNotNone(K.section_of(path), path)

    def test_section_keys_exist(self):
        known = set(self.leaves) | set(K.CODE_DEFAULT_KEYS)
        for s in K.SECTIONS:
            for key in s['keys']:
                self.assertTrue(any(p == key or p.startswith(key + '.') for p in known), key)

    def test_sections_documented_in_choices_md(self):
        text = (PACKAGE/'CHOICES.md').read_text()
        for s in K.SECTIONS:
            self.assertIn(f"## {s['id']} {s['title']}", text, s['id'])
        for path in self.leaves:
            if not path.startswith(('_parameter_help', '_comments', 'pilot_redshifts', 'snapshot_input_notes',
                                    'gas_grid.presets')):
                self.assertIn(f'`{path}`', text, path)


class ShowChoices(unittest.TestCase):
    def test_text(self):
        r = run(TOOLS/'show_choices.py', '--validate')
        self.assertEqual(r.returncode, 0, r.stderr)
        for s in K.SECTIONS:
            self.assertIn(s['id'], r.stdout)
        self.assertIn('pipeline.load_config: OK', r.stdout)
        self.assertIn('E [locked]   agn_selection', r.stdout)

    def test_level_filter_and_json(self):
        r = run(TOOLS/'show_choices.py', '--level', 'extraction', '--json')
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout)
        paths = {row['path'] for row in d['rows']}
        self.assertIn('log_mass_min', paths)
        self.assertNotIn('stacking.weights', paths)
        self.assertTrue(all('extraction' in row['levels'] for row in d['rows']))

    def test_unknown_key_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = K.load_json(K.DEFAULT_CONFIG)
            cfg['made_up_key'] = 1
            path = Path(tmp)/'c.json'
            path.write_text(json.dumps(cfg))
            r = run(TOOLS/'show_choices.py', path)
            self.assertEqual(r.returncode, 1)
            self.assertIn('UNKNOWN keys', r.stdout)


class Configure(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def configure(self, *args):
        rep = self.dir/'report.json'
        r = run(TOOLS/'configure.py', '--report', rep, *args)
        return r, (json.loads(rep.read_text()) if rep.exists() else None)

    def test_noop_is_byte_identical(self):
        out = self.dir/'same.json'
        r, rep = self.configure('--out', out)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(out.read_bytes(), K.DEFAULT_CONFIG.read_bytes())
        self.assertEqual(rep['changed'], [])

    def test_postprocessing_only(self):
        out = self.dir/'w.json'
        r, rep = self.configure('--out', out, '--set', 'stacking.weights=mass_flat_hist',
                                '--set', 'scatter_covariance.min_haloes_per_dimension=5')
        self.assertEqual(r.returncode, 0, r.stderr)
        i = rep['identities']
        self.assertFalse(i['extraction_identity_changes'] or i['grid_identity_changes'] or i['basis_changes'])
        self.assertTrue(i['prepare_changes'])
        new = json.loads(out.read_text())
        self.assertEqual(new['stacking']['weights'], 'mass_flat_hist')
        self.assertEqual(new['scatter_covariance']['min_haloes_per_dimension'], 5)

    def test_fit_stage_only(self):
        r, rep = self.configure('--dry-run', '--set', 'stacking.statistic=median')
        self.assertEqual(r.returncode, 0, r.stderr)
        i = rep['identities']
        self.assertTrue(i['analyse_changes'])
        self.assertFalse(i['prepare_changes'] or i['extraction_identity_changes'])

    def test_extraction_needs_fresh_output_root(self):
        r, rep = self.configure('--dry-run', '--set', 'log_mass_min=12.0')
        self.assertEqual(r.returncode, 2)
        self.assertTrue(rep['identities']['fresh_output_root_required'])
        out = self.dir/'floor.json'
        r, rep = self.configure('--out', out, '--set', 'log_mass_min=12.0', '--set', f'output_root={self.dir/"new"}')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(rep['identities']['extraction_identity_changes'])
        self.assertNotEqual(rep['identities']['fingerprints']['base']['extraction_config_sha256'],
                            rep['identities']['fingerprints']['new']['extraction_config_sha256'])

    def test_grid_only(self):
        r, rep = self.configure('--dry-run', '--set', 'gas_grid.presets.1000.0.mesh_n=256')
        self.assertEqual(r.returncode, 0, r.stderr)
        i = rep['identities']
        self.assertTrue(i['grid_identity_changes'])
        self.assertFalse(i['extraction_identity_changes'])

    def test_basis(self):
        r, rep = self.configure('--dry-run', '--set', 'fit_edges=[0, 0.025, 1.0, 4.0]')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(rep['identities']['basis_changes'])
        r, _ = self.configure('--dry-run', '--set', 'fit_edges=[0, 0.026, 1.0, 4.0]')   # 0.026 is no storage edge
        self.assertEqual(r.returncode, 1)
        self.assertIn('subset of storage_edges', r.stderr)

    def test_unknown_keys_refused(self):
        r, _ = self.configure('--dry-run', '--set', 'stacking.wieghts=unit')
        self.assertEqual(r.returncode, 1)
        self.assertIn('unknown key', r.stderr)
        overlay = self.dir/'overlay.json'
        overlay.write_text(json.dumps({'stacking': {'mass_flat': {'sub_dex': 0.05, 'typo': 1}}}))
        r, _ = self.configure('--dry-run', '--overlay', overlay)
        self.assertEqual(r.returncode, 1)
        self.assertIn("unknown key 'stacking.mass_flat.typo'", r.stderr)

    def test_overlay(self):
        overlay = self.dir/'overlay.json'
        overlay.write_text(json.dumps({'stacking': {'mass_flat': {'sub_dex': 0.05}}, 'b32_crossing_rule': 'last'}))
        r, rep = self.configure('--dry-run', '--overlay', overlay)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual({c['path'] for c in rep['changed']}, {'stacking.mass_flat.sub_dex', 'b32_crossing_rule'})

    def test_runner_validation(self):
        for setting, origin in [('b32_crossing_rule=middle', 'pipeline.load_config'),
                                ('agn_selection=all', 'pipeline.load_config'),
                                ('schema_version=4', 'pipeline.load_config'),
                                ('workers=9', 'pipeline.load_config'),
                                ('stacking.statistic=mode', 'postrules.stacking_options'),
                                ('scatter_covariance.empty_rule=impute', 'postrules.covariance_options'),
                                ('gas_grid.presets.1000.0.mesh_n=100', 'gas_grid.preset'),
                                ('mass_binning.merge_steps_dex=[0.23]', 'mass_binning.merge_steps_dex')]:
            r, _ = self.configure('--dry-run', '--set', setting, '--set', f'output_root={self.dir/"x"}')
            self.assertEqual(r.returncode, 1, setting)
            self.assertIn(origin, r.stderr, setting)

    def test_type_change_refused(self):
        r, _ = self.configure('--dry-run', '--set', 'workers=two')
        self.assertEqual(r.returncode, 1)
        r, rep = self.configure('--dry-run', '--set', 'scatter_covariance.shells=[0.1, 1.0]')
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_refuses_runner_directory(self):
        r, _ = self.configure('--out', RUNNER/'my_config.json', '--set', 'workers=2')
        self.assertEqual(r.returncode, 1)
        self.assertFalse((RUNNER/'my_config.json').exists())


class Package(unittest.TestCase):
    def test_runner_copy_byte_identical(self):
        self.assertEqual(check_sums(PACKAGE/'runner'/'PACKAGE_SHA256SUMS', RUNNER), [])
        listed = {l.split(None, 1)[1].strip() for l in (PACKAGE/'runner'/'PACKAGE_SHA256SUMS').read_text().splitlines()}
        present = {str(p.relative_to(RUNNER)) for p in RUNNER.rglob('*') if p.is_file()}
        present |= {f'../fullsnap_calibration/{p.name}' for p in (PACKAGE/'runner'/'fullsnap_calibration').iterdir()}
        self.assertEqual(listed, present)

    def test_fast_tools_and_lane_driver_sums(self):
        self.assertEqual(check_sums(PACKAGE/'fast_tools'/'fast_tools_v2'/'SHA256SUMS', PACKAGE/'fast_tools'/'fast_tools_v2'), [])
        self.assertEqual(check_sums(PACKAGE/'lane_driver'/'SHA256SUMS', PACKAGE/'lane_driver'), [])

    def test_lane_driver_receipt_check(self):
        """The driver's own check_runner accepts the package receipt and refuses its default (stage-0) receipt."""
        import importlib.util
        import types
        spec = importlib.util.spec_from_file_location('lane_driver_pk', PACKAGE/'lane_driver'/'lane_driver.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ok = mod.Driver.check_runner(types.SimpleNamespace(runner=RUNNER, a=types.SimpleNamespace(receipt='../../PACKAGE_SHA256SUMS')))
        self.assertEqual(ok['files'], 48)
        with self.assertRaises(mod.Stop):
            mod.Driver.check_runner(types.SimpleNamespace(runner=RUNNER, a=types.SimpleNamespace(
                receipt='runner_s5_schema5_20261126T061928Z.sha256')))

    def test_fast_tools_accept_runner_copy(self):
        """The fast tools' own runner checks (source hashes of every reproduced function) pass on this runner copy."""
        here = PACKAGE/'fast_tools'/'fast_tools_v2'
        code = ('import sys, json; sys.path[0:0] = [sys.argv[1], sys.argv[2]]; import fast_common_v2 as FC; '
                'a = FC.check_runner(sys.argv[2]); import postrules as R, stackstats_fast_v2 as SF; '
                'b = SF.check_runner_sp(sys.argv[2], R); '
                'print(json.dumps(dict(fc=FC.__file__, n=len(a["function_sha256"]), m=len(b["function_sha256"]))))')
        r = run('-c', code, here, RUNNER, cwd=PACKAGE)
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(Path(d['fc']).parent, here)
        self.assertGreater(d['n'], 0)
        self.assertGreater(d['m'], 0)

    def test_import_from_package_layout(self):
        code = ('import pipeline, json, sys; import common, flamingo_io, catalogue_stage, postrules, prepare_inputs, '
                'postprocess, gas_grid, truncation; cfg = pipeline.load_config(pipeline.HERE/"config.json"); '
                'print(json.dumps(dict(legacy=str(pipeline.LEGACY), common=common.__file__, n=len(cfg["storage_edges"]))))')
        r = run('-c', code, cwd=RUNNER)
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(Path(d['legacy']), PACKAGE/'runner'/'fullsnap_calibration')
        self.assertEqual(Path(d['common']).parent, PACKAGE/'runner'/'fullsnap_calibration')
        self.assertEqual(d['n'], 110)

    def test_no_bytecode_or_data(self):
        self.assertEqual([p for p in PACKAGE.rglob('__pycache__')], [])
        data = [p for p in PACKAGE.rglob('*') if p.suffix in ('.hdf5', '.h5', '.npz', '.npy', '.fits', '.pkl', '.pyc')]
        self.assertEqual(data, [])
        self.assertEqual([p for p in PACKAGE.rglob('*') if p.is_file() and p.stat().st_size > 2**20], [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
