"""Print or run the exact sequential all-snapshot stage chain.

No scheduler submission and no COSMA transfer occurs here. Use --plan to
review the commands. Execute preflight separately before an expensive pass;
--run intentionally requires a matching per-snapshot preflight admission file.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pipeline
import gas_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    parser.add_argument('--snapshots', nargs='+', type=int)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--preflight', action='store_true', help='Only the metadata/catalogue resource estimates')
    parser.add_argument('--fit-only', action='store_true', help='Fit already prepared data; no particle reread')
    parser.add_argument('--truncation-scheme', default='both',
                        choices=['both', 'all', 'per_mass_bin', 'global_fixed',
                                 'per_mass_bin_recomputed', 'global_recomputed'])
    args = parser.parse_args()
    cfg = pipeline.load_config(args.config)
    snapshots = args.snapshots or cfg['snapshots']
    if len(snapshots) > 20:
        raise ValueError('A campaign is limited to 20 snapshots; review larger batches with the user')
    for snap in snapshots:
        root = pipeline.output(cfg, snap)
        merged_verified = False
        if args.run and not args.preflight and not args.fit_only and (root/'extraction_verification.json').exists():
            qa = json.loads((root/'extraction_verification.json').read_text())
            meta = json.loads((root/'catalogue.json').read_text())
            merged_verified = bool(qa['passed'] and meta['identity'] == pipeline.identity(cfg, snap)[0]
                                   and qa['merged_sha256'] == pipeline.sha(root/'shell_sums.hdf5'))
        grid_verified = False   # total-gas grid (gas_grid.py, J2 2026-11-19): own identity and verification
        if args.run and not args.preflight and not args.fit_only and (root/'gas_grid_verification.json').exists():
            gqa = json.loads((root/'gas_grid_verification.json').read_text())
            grid_verified = bool(gqa['passed'] and gqa['identity'] == gas_grid.grid_identity(cfg, snap)[0]
                                 and gqa['merged_sha256'] == pipeline.sha(root/'gas_grid.hdf5'))
        stages = (['preflight'] if args.preflight else ['analyse'] if args.fit_only
                  else ['catalogue', 'extract', 'merge', 'grid', 'grid_merge', 'prepare', 'cleanup'])
        for stage in stages:
            command = [sys.executable, '-B', str(Path(__file__).with_name('pipeline.py')),
                       '--config', str(args.config.resolve()), '--snap', str(snap), '--stage', stage]
            if stage in ('grid', 'grid_merge'):
                command = [sys.executable, '-B', str(Path(__file__).with_name('gas_grid.py')),
                           '--config', str(args.config.resolve()), '--snap', str(snap),
                           '--stage', 'extract' if stage == 'grid' else 'merge']
            if stage == 'cleanup':
                command = [sys.executable, '-B', str(Path(__file__).with_name('cleanup_checkpoints.py')),
                           '--config', str(args.config.resolve()), '--snap', str(snap)]
                if cfg.get('retain_file_checkpoints', False):
                    # Conservation still gets checked. The user's launch policy
                    # keeps these redundant payloads as well as the merged data.
                    command.append('--verify-only')
            if stage == 'analyse':
                command += ['--truncation-scheme', args.truncation_scheme]
            print(' '.join(command), flush=True)
            if args.run:
                if merged_verified and stage in ('catalogue', 'extract', 'merge'):
                    continue  # checkpoints may have been cleaned; never reread particles
                if grid_verified and stage in ('grid', 'grid_merge'):
                    continue
                if stage in ('preflight', 'analyse'):
                    subprocess.run(command, check=True)
                    continue
                admission = json.loads((root/'preflight.json').read_text())
                if (not admission.get('admitted', False) or
                    admission['identity'] != pipeline.identity(cfg, snap)[0] or admission['missing_membership']):
                    raise ValueError('Run a current, successful metadata/catalogue preflight first')
                # Both persistent products and file checkpoints exist until
                # merge is verified, so allow twice the uncompressed estimate.
                estimate = 2*(admission['uncompressed_sums_GiB']+admission['uncompressed_histograms_GiB'])
                if stage in ('catalogue', 'extract') and shutil.disk_usage(root).free/2**30 < estimate+5:
                    raise RuntimeError(f'Insufficient disk: conservative admission requires {estimate+5:.1f} GiB free')
                if stage == 'grid':
                    n_grid, folds = gas_grid.preset(cfg['gas_grid'], json.loads((root/'catalogue.json').read_text())['box_cmpc'])
                    # raw float64 mesh (selection, field, fold, interlace, N, N, N) per file + the merged one;
                    # schema 4 (BB V1): one selection, so about 365 GiB for L2p8 instead of 726 GiB
                    grid_gib = ((admission['n_files']+1)*len(gas_grid.SELECTIONS)*len(gas_grid.FIELDS)*len(folds)*2
                                * n_grid**3*8/2**30)
                    if shutil.disk_usage(root).free/2**30 < grid_gib+5:
                        raise RuntimeError(f'Insufficient disk for the gas grid: {grid_gib+5:.1f} GiB free required')
                if stage == 'merge' and (root/'extraction_verification.json').exists():
                    qa = json.loads((root/'extraction_verification.json').read_text())
                    if qa['passed'] and qa['merged_sha256'] == pipeline.sha(root/'shell_sums.hdf5'):
                        continue
                if stage == 'extract':
                    gates = []
                    for receipt in (root/'files').glob('file_*.json'):
                        record = json.loads(receipt.read_text())
                        if record['identity'] == admission['identity'] and record['n_halo_parts'] > 0:
                            gates.append(record)
                    if not gates:
                        raise RuntimeError('Run and inspect one full-census --stage extract --file N gate first; see README')
                subprocess.run(command, check=True)
    if not args.run:
        print('Plan only. Run each preflight, review its budget, then use guarded_run.py with --run.')


if __name__ == '__main__':
    main()
