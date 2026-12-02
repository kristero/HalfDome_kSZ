"""Run the approved seven-output pilot sequentially on a guarded cluster node.

Particle measurements are independent of model adequacy: a failed 5% fit is
saved as DO_NOT_PAINT and never removes data or stops the next snapshot.
Missing input and technical errors are recorded separately. This driver does
not download missing snapshots, change a physical cut, or release sky maps.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pipeline

HERE = Path(__file__).resolve().parent


def run_step(config, snap, script, *arguments):
    """Use a fresh process for each stage to release HDF5 caches and RAM."""
    command = [sys.executable, '-u', '-B', str(HERE/script),
               '--config', str(config), *map(str, arguments)]
    print(json.dumps(dict(snapshot=snap, command=command)), flush=True)
    subprocess.run(command, check=True)


def scratch_audit(cfg, snap):
    """Count actual halo/file overlaps, including the largest file's work arrays.

    A halo can overlap multiple source files. Dividing the total halo count by
    64 would underestimate this temporary storage. Match extract_file exactly.
    """
    root = pipeline.output(cfg, snap)
    with np.load(root/'catalogue.npz') as archive:
        cat = {name: archive[name] for name in ('csr_cells', 'csr_ptr', 'csr_halo')}
        snapshot = pipeline.snapshot(cfg, snap)
        try:
            file_for_cell = snapshot.cell_file[cat['csr_cells']]
            counts = []
            for file_id in range(snapshot.n_chunks):
                cells = np.flatnonzero(file_for_cell == file_id)
                rows = [cat['csr_halo'][cat['csr_ptr'][j]:cat['csr_ptr'][j+1]] for j in cells]
                counts.append(len(np.unique(np.concatenate(rows))) if rows else 0)
        finally:
            snapshot.close()
    nb, nh = len(cfg['storage_edges'])-1, len(cfg['hsml_edges'])-1
    bytes_per_row = (2*3*len(pipeline.AXES['phase'])*6*nb+2*nb*nh)*8
    needed = np.array(counts)*bytes_per_row*1.1
    scratch = Path(cfg['scratch_root'])
    scratch.mkdir(parents=True, exist_ok=True)
    available = shutil.disk_usage(scratch).free
    gate_file = int(np.argmax(needed))
    result = dict(halo_parts_per_file=counts, gate_file=gate_file,
                  maximum_work_GiB=float(needed.max()/2**30),
                  free_GiB=available/2**30, reserve_GiB=5.,
                  admitted=bool(counts[gate_file] and needed.max()+5*2**30 < available))
    pipeline.write_json(root/'full_census_scratch_audit.json', result)
    if not result['admitted']:
        raise RuntimeError('Full-census file scratch exceeds available space; data retained')
    return gate_file


def fit_status(root, schemes):
    """Report scientific failures without turning them into acquisition failures."""
    result = {}
    for scheme in schemes:
        product = json.loads((root/f'profiles_for_painting_{scheme}.json').read_text())
        result[scheme] = dict(status=product['status'], records=len(product['records']),
                              failed_gate=sum(not r['passes_configured_gate'] for r in product['records']),
                              fit_errors=len(product['failures']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'config.json')
    parser.add_argument('--snapshots', nargs='+', type=int)
    args = parser.parse_args()
    args.config = args.config.resolve()
    cfg = pipeline.load_config(args.config)
    pipeline.guard()
    snapshots = args.snapshots or cfg['snapshots']
    if not 1 <= len(snapshots) <= 20:
        raise ValueError('One campaign may include at most 20 outputs')
    if not cfg.get('retain_file_checkpoints'):
        raise ValueError('This approved launch retains file checkpoints as well as merged data')
    state_path = Path(cfg['output_root'])/'campaign_state.json'
    state = dict(started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                 status='RUNNING', snapshots=snapshots, outputs={},
                 retention='All measured data and fit products retained, regardless of 5% gate',
                 config_sha256=pipeline.sha(args.config), driver_sha256=pipeline.sha(Path(__file__)))
    pipeline.write_json(state_path, state)
    errors = []
    for snap in snapshots:
        key, root = str(snap), pipeline.output(cfg, snap)
        state['current_snapshot'] = snap
        state['outputs'][key] = dict(status='PREFLIGHT')
        pipeline.write_json(state_path, state)
        try:
            # Record a missing source explicitly; never replace it with SOAP or
            # a reduced-particle output. Other available outputs can continue.
            if not (Path(cfg['data_root'])/pipeline.paths(cfg, snap)[0]).is_file():
                try:
                    pipeline.preflight(cfg, snap)
                except FileNotFoundError:
                    state['outputs'][key] = dict(status='MISSING_PARTICLE_INPUT')
                    continue
            run_step(args.config, snap, 'pipeline.py', '--snap', snap, '--stage', 'preflight')
            if not (root/'extraction_verification.json').exists():
                run_step(args.config, snap, 'pipeline.py', '--snap', snap, '--stage', 'catalogue')
                gate_file = scratch_audit(cfg, snap)
                state['outputs'][key] = dict(status='FULL_CENSUS_FILE_GATE', file=gate_file)
                pipeline.write_json(state_path, state)
                started = time.time()
                run_step(args.config, snap, 'pipeline.py', '--snap', snap,
                         '--stage', 'extract', '--file', gate_file)
                gate = json.loads((root/'files'/f'file_{gate_file:03d}.json').read_text())
                if gate['n_halo_parts'] <= 0 or gate['identity'] != pipeline.identity(cfg, snap)[0]:
                    raise ValueError('Full-census file gate is empty or has the wrong extraction identity')
                pipeline.write_json(root/'full_census_gate.json',
                                    dict(passed=True, file=gate_file, wall_seconds=time.time()-started,
                                         receipt=gate, scratch_audit='full_census_scratch_audit.json'))
            state['outputs'][key] = dict(status='MEASURING_AND_PREPARING')
            pipeline.write_json(state_path, state)
            run_step(args.config, snap, 'run_campaign.py', '--snapshots', snap, '--run')
            state['outputs'][key] = dict(status='FITTING_ALL_FOUR_CUT_POLICIES')
            pipeline.write_json(state_path, state)
            run_step(args.config, snap, 'run_campaign.py', '--snapshots', snap, '--run',
                     '--fit-only', '--truncation-scheme', 'all')
            schemes = cfg['truncation_schemes']+cfg['diagnostic_truncation_schemes']
            state['outputs'][key] = dict(status='DATA_AND_FITS_RETAINED', fits=fit_status(root, schemes))
        except Exception as exc:
            # Do not delete or overwrite a failed product. Technical errors
            # require diagnosis, whereas saved DO_NOT_PAINT fits do not raise.
            state['outputs'][key] = dict(status='TECHNICAL_ERROR_DATA_RETAINED', error=str(exc))
            errors.append(snap)
            print(f'Snapshot {snap:04d}: {exc}', flush=True)
        finally:
            pipeline.write_json(state_path, state)
    prepared = [n for n in cfg['snapshots'] if (pipeline.output(cfg, n)/'radius_comparison.json').is_file()]
    if prepared:
        comparison = Path(cfg['output_root'])/'comparison'
        command = [sys.executable, '-u', '-B', str(HERE/'compare_snapshots.py'),
                   '--config', str(args.config), '--output', str(comparison)]
        if len(prepared) != len(cfg['snapshots']):
            command.append('--allow-incomplete')
        subprocess.run(command, check=True)
    state['status'] = ('TECHNICAL_ERRORS_DATA_RETAINED' if errors else
                       'COMPLETE' if len(prepared) == len(cfg['snapshots']) else 'AVAILABLE_OUTPUTS_COMPLETE_INPUTS_PENDING')
    state['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    state.pop('current_snapshot', None)
    pipeline.write_json(state_path, state)
    raise SystemExit(bool(errors))


if __name__ == '__main__':
    main()
