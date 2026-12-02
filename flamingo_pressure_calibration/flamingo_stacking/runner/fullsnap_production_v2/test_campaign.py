"""Launch-policy checks; these do not certify the astrophysical fits."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import execute_pilot
import pipeline
import run_campaign
import stage_z3
import h5py
import numpy as np


class LaunchPolicy(unittest.TestCase):
    def test_staged_complete_file_resumes_without_network_or_rewrite(self):
        with tempfile.TemporaryDirectory() as work:
            p = Path(work)/'source.hdf5'
            with h5py.File(p, 'w') as f:
                f.create_group('Header').attrs['Redshift'] = [3.]
            receipt = dict(sha256=pipeline.sha(p), size_bytes=p.stat().st_size)
            p.with_suffix('.receipt.json').write_text(json.dumps(receipt))
            # No connection is supplied: a verified boundary must not download.
            self.assertEqual(stage_z3.copy_file(None, 'remote', p, p.stat().st_size,
                                              Path(work)/'progress.json'), receipt)
            p.with_suffix('.partial').write_bytes(p.read_bytes())
            p.unlink()
            self.assertEqual(stage_z3.copy_file(None, 'remote', p, receipt['size_bytes'],
                                              Path(work)/'progress.json'), receipt)
            self.assertEqual(pipeline.sha(p), receipt['sha256'])

    def test_independent_source_check_rejects_wrong_membership_and_values(self):
        with tempfile.TemporaryDirectory() as work:
            p, m = Path(work)/'source.hdf5', Path(work)/'membership.hdf5'
            remote = {}
            with h5py.File(p, 'w') as f, h5py.File(m, 'w') as member:
                for field in (*pipeline.F.GAS_FIELDS, 'ParticleIDs'):
                    array = (np.arange(40, dtype='uint64') if field == 'ParticleIDs'
                             else np.ones((40, 3) if field == 'Coordinates' else 40))
                    f['PartType0/'+field] = array
                    remote['PartType0/'+field] = array.copy()
                member['PartType0/GroupNr_bound'] = np.zeros(40)
            self.assertTrue(stage_z3.verify_chunk(p, remote, m)['passed'])
            # Cross-platform scale/offset decoding differs at roundoff only.
            remote['PartType0/Coordinates'][0, 0] += 2*np.finfo(float).eps
            proof = stage_z3.verify_chunk(p, remote, m)
            self.assertFalse(proof['comparisons']['Coordinates'][0]['exact'])
            self.assertTrue(proof['passed'])
            remote['PartType0/ParticleIDs'][0] += 1
            with self.assertRaisesRegex(ValueError, 'ParticleIDs'):
                stage_z3.verify_chunk(p, remote, m)
            remote['PartType0/ParticleIDs'][0] -= 1
            remote['PartType0/Masses'][0] = 2.
            with self.assertRaisesRegex(ValueError, 'slice mismatch'):
                stage_z3.verify_chunk(p, remote, m)
            remote['PartType0/Masses'][0] = 1.
            with h5py.File(m, 'a') as member:
                del member['PartType0/GroupNr_bound']
                member['PartType0/GroupNr_bound'] = np.zeros(39)
            with self.assertRaisesRegex(ValueError, 'membership'):
                stage_z3.verify_chunk(p, remote, m)

    def test_failed_scientific_gate_is_reported_and_preserved(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            data = root/'shell_sums.hdf5'
            data.write_bytes(b'preserved measurements')
            product = root/'profiles_for_painting_per_mass_bin.json'
            product.write_text(json.dumps(dict(status='DO_NOT_PAINT',
                records=[dict(passes_configured_gate=False)], failures=[])))
            original = product.read_bytes()
            result = execute_pilot.fit_status(root, ['per_mass_bin'])
            self.assertEqual(result['per_mass_bin']['failed_gate'], 1)
            self.assertEqual(data.read_bytes(), b'preserved measurements')
            self.assertEqual(product.read_bytes(), original)

    def test_retention_reaches_checkpoint_verifier(self):
        # Exercise the actual command builder. No source reads or deletion run.
        with tempfile.TemporaryDirectory() as work:
            cfg = dict(output_root=work, snapshots=[74], retain_file_checkpoints=True)
            with patch.object(pipeline, 'load_config', return_value=cfg), \
                 patch('sys.argv', ['run_campaign.py', '--plan']), patch('builtins.print') as printed:
                run_campaign.main()
            commands = [call.args[0] for call in printed.call_args_list if call.args]
            cleanup = [c for c in commands if 'cleanup_checkpoints.py' in c]
            self.assertEqual(len(cleanup), 1)
            self.assertIn('--verify-only', cleanup[0])


if __name__ == '__main__':
    unittest.main()
