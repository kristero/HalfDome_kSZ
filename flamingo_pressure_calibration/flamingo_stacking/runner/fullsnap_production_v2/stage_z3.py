"""Stage exact COSMA z=3 SWIFT files in private storage, then run the pilot.

The user approved the seven-output full-particle run after its source-storage
estimate. Shared FLAMINGO files remain read-only. Downloads preserve the source
HDF5 bytes, units, order and compression; no particle subsampling is introduced.
The service does not support byte ranges, so restart is at a verified file
boundary. A partial file is never exposed to the extractor.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np

import pipeline
from execute_pilot import scratch_audit, fit_status, run_step

HERE = Path(__file__).resolve().parent
REMOTE = '/FLAMINGO/L1_m9/L1_m9/snapshots/flamingo_0017'


def copy_file(conn, source, target, size, progress):
    """Stream a bounded buffer; preserve verified complete files on restart."""
    receipt = target.with_suffix('.receipt.json')
    if target.exists():
        saved = json.loads(receipt.read_text())
        if target.stat().st_size != size or pipeline.sha(target) != saved['sha256']:
            raise ValueError(f'Existing staged source hash mismatch: {target}')
        return saved
    temporary = target.with_suffix('.partial')
    target.parent.mkdir(parents=True, exist_ok=True)
    if receipt.exists() and temporary.exists():
        saved = json.loads(receipt.read_text())
        if temporary.stat().st_size == size and pipeline.sha(temporary) == saved['sha256']:
            temporary.replace(target)
            return saved
    if shutil.disk_usage(target.parent).free < size+5*2**30:
        raise RuntimeError('Insufficient private disk for source staging')
    for attempt in range(3):
        try:
            # HTTP range probes returned 200 rather than 206. Restart this
            # incomplete transport file, while retaining every completed file.
            with conn.session.get(conn.server+'/download/'+source.lstrip('/'),
                    headers={'Accept-Encoding': 'identity'}, stream=True,
                    timeout=(30, 90)) as response:
                response.raise_for_status()
                if int(response.headers.get('Content-Length', size)) != size:
                    raise ValueError('COSMA source size changed after admission')
                received, last = 0, time.monotonic()
                with temporary.open('wb') as stream:
                    for block in response.iter_content(chunk_size=8*2**20):
                        pipeline.guard()
                        stream.write(block)
                        received += len(block)
                        if time.monotonic()-last > 30:
                            pipeline.write_json(progress, dict(status='DOWNLOADING', source=source,
                                received_bytes=received, expected_bytes=size, attempt=attempt+1))
                            last = time.monotonic()
                if received != size:
                    raise ValueError(f'Incomplete source: {received} of {size} bytes')
            digest = pipeline.sha(temporary)
            # HDF5 must open before the name becomes visible to preflight.
            with h5py.File(temporary, 'r') as check:
                if abs(float(np.asarray(check['Header'].attrs['Redshift']).ravel()[0])-3.) > 1e-6:
                    raise ValueError('Downloaded file is not the requested z=3 snapshot')
            saved = dict(source=source, size_bytes=size, sha256=digest,
                         verified_redshift=3., transfer='exact original HDF5 bytes')
            pipeline.write_json(receipt, saved)
            temporary.replace(target)
            return saved
        except Exception as exc:
            pipeline.write_json(progress, dict(status='TRANSFER_RETRY', source=source,
                                               attempt=attempt+1, error=str(exc)))
            if attempt == 2:
                raise
            time.sleep(5)


def verify_chunk(local, remote, membership):
    """Compare original bytes decoded by two HDF5 builds, plus HBT dimensions.

    SWIFT scale/offset decompression can differ by a few floating-point ulps
    between the COSMA and maas HDF5 builds. Bound that arithmetic roundoff
    explicitly; integers and particle IDs must match exactly. This has no
    connection to the scientific5% fit gate and never alters staged values.
    """
    comparisons = {}
    with h5py.File(local, 'r') as f, h5py.File(membership, 'r') as m:
        count = len(f['PartType0/Masses'])
        if count != len(m['PartType0/GroupNr_bound']):
            raise ValueError('COSMA gas count differs from local membership file')
        for field in (*pipeline.F.GAS_FIELDS, 'ParticleIDs'):
            name = 'PartType0/'+field
            a, b = f[name], remote[name]
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError(f'Source shape/dtype mismatch: {name}')
            diagnostics = []
            for start in (0, count//2, max(0, count-32)):
                x, y = a[start:start+32], b[start:start+32]
                exact = np.array_equal(x, y, equal_nan=True)
                absolute, tolerance = 0., 0.
                equal = exact
                if np.issubdtype(a.dtype, np.floating):
                    finite = np.isfinite(x) & np.isfinite(y)
                    scale = max(np.max(np.abs(x[finite]), initial=0.),
                                np.max(np.abs(y[finite]), initial=0.))
                    epsilon = np.finfo(a.dtype).eps
                    tolerance = float(8*epsilon*scale)
                    absolute = float(np.max(np.abs(x[finite]-y[finite]), initial=0.))
                    equal = np.allclose(x, y, rtol=8*epsilon, atol=tolerance, equal_nan=True)
                if not equal:
                    raise ValueError(f'Independent COSMA slice mismatch: {name}, {start}')
                diagnostics.append(dict(start=start, exact=exact, max_absolute_difference=absolute,
                                        absolute_roundoff_tolerance=tolerance))
            comparisons[field] = diagnostics
    return dict(passed=True, gas_particles=count, fields=len(comparisons), comparisons=comparisons,
                samples_per_field=3, membership_count_equal=True,
                integer_IDs_exact=True, float_comparison='8 dtype eps relative plus8 eps times sample scale absolute',
                limitation='Same-run original file ordering; membership contains no particle IDs for an independent ID match')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--dependencies', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    args = parser.parse_args()
    pipeline.guard()
    sys.path.insert(0, str(args.dependencies))
    import hdfstream
    from hdfstream.connection import Connection
    cfg = pipeline.load_config(args.config)
    original_root = Path(cfg['data_root'])
    source_root = args.source_root.resolve()
    private_namespace = Path('/net/schelde/data2/nagainis/HalfDome_runtime').resolve()
    if not source_root.is_relative_to(private_namespace):
        raise ValueError('Staging must stay in the private large-disk runtime tree')
    if private_namespace.stat().st_uid != os.getuid():
        raise ValueError('Staging namespace is not owned by the current user')
    source_root.mkdir(parents=True, exist_ok=True)
    state_path = Path(cfg['output_root'])/'z3_stage_state.json'
    conn = Connection.new('cosma', None, None)
    directory = hdfstream.open('cosma', REMOTE+'/swift_snapshot_0017', max_depth=0, data_size_limit=0)
    top = hdfstream.open('cosma', REMOTE+'/flamingo_0017.hdf5', max_depth=0, data_size_limit=0)
    names = [f'flamingo_0017.{i}.hdf5' for i in range(64)]
    expected = sum(directory.files[name].size for name in names)+top.size
    # This bound is the already disclosed ~364.3 GiB SWIFT source, with modest
    # room for metadata drift. Never include X-ray or duplicate membership.
    if expected > 400*2**30 or shutil.disk_usage(source_root).free < expected+50*2**30:
        raise RuntimeError('Source size or free-disk admission failed')
    inventory = dict(status='STAGING_ADMITTED', source=REMOTE, files=64,
                     expected_bytes=expected, free_bytes=shutil.disk_usage(source_root).free,
                     source_limit_GiB=400, data_retained_on_fit_failure=True, chunks={})
    # Verify all membership lengths from metadata before the large transfer.
    member_dir = original_root/cfg['run']/'SOAP-HBT/membership_0017'
    for i, name in enumerate(names):
        f = directory.files[name]
        header = f['Header'].attrs
        if abs(float(np.asarray(header['Redshift']).ravel()[0])-3.) > 1e-6:
            raise ValueError('Incorrect source redshift')
        count = int(np.asarray(header['NumPart_ThisFile'])[0])
        with h5py.File(member_dir/f'membership_0017.{i}.hdf5', 'r') as m:
            if len(m['PartType0/GroupNr_bound']) != count:
                raise ValueError(f'Membership length mismatch before transfer: {i}')
        inventory['chunks'][name] = dict(size_bytes=f.size, gas_particles=count)
    pipeline.write_json(source_root/'source_inventory.json', inventory)
    pipeline.write_json(state_path, inventory)
    run_root = source_root/cfg['run']
    soap_link = run_root/'SOAP-HBT'
    run_root.mkdir(parents=True, exist_ok=True)
    if soap_link.exists():
        if soap_link.resolve() != (original_root/cfg['run']/'SOAP-HBT').resolve():
            raise ValueError('Unexpected SOAP source link')
    else:
        soap_link.symlink_to(original_root/cfg['run']/'SOAP-HBT', target_is_directory=True)
    target = run_root/'snapshots/flamingo_0017'
    copy_file(conn, REMOTE+'/flamingo_0017.hdf5', target/'flamingo_0017.hdf5', top.size, state_path)
    for i, name in enumerate(names):
        local = target/'swift_snapshot_0017'/name
        copy_file(conn, REMOTE+'/swift_snapshot_0017/'+name, local,
                  inventory['chunks'][name]['size_bytes'], state_path)
        pipeline.write_json(state_path, dict(status='VERIFYING_SOURCE', file=i, source=REMOTE+'/'+name))
        try:
            proof = verify_chunk(local, directory.files[name], member_dir/f'membership_0017.{i}.hdf5')
        except Exception as exc:
            pipeline.write_json(state_path, dict(status='SOURCE_CHECK_FAILED_DATA_RETAINED', file=i, error=str(exc)))
            raise
        pipeline.write_json(local.with_suffix('.independent_check.json'), proof)
    cfg['data_root'] = str(source_root)
    cfg['snapshot_input_notes']['17'] = 'Exact original COSMA SWIFT files staged privately; local same-run SOAP and membership retained'
    config_path = source_root/'z3_config.json'
    pipeline.write_json(config_path, cfg)
    # Source transfer can overlap the six local outputs. Keep their particle
    # extraction sequential, and avoid two drivers writing 0017/preflight.json
    # with different local source roots at the same time.
    main_state = Path(cfg['output_root'])/'campaign_state.json'
    while main_state.exists() and json.loads(main_state.read_text())['status'] == 'RUNNING':
        pipeline.write_json(state_path, dict(status='STAGED_VERIFIED_WAITING_FOR_MAIN_CAMPAIGN',
                                             source_root=str(source_root)))
        pipeline.guard()
        time.sleep(30)
    pipeline.write_json(state_path, dict(status='STAGED_VERIFIED_STARTING_EXTRACTION', source_root=str(source_root)))
    run_step(config_path, 17, 'pipeline.py', '--snap', 17, '--stage', 'preflight')
    run_step(config_path, 17, 'pipeline.py', '--snap', 17, '--stage', 'catalogue')
    gate_file = scratch_audit(cfg, 17)
    run_step(config_path, 17, 'pipeline.py', '--snap', 17, '--stage', 'extract', '--file', gate_file)
    run_step(config_path, 17, 'run_campaign.py', '--snapshots', 17, '--run')
    run_step(config_path, 17, 'run_campaign.py', '--snapshots', 17, '--run',
             '--fit-only', '--truncation-scheme', 'all')
    schemes = cfg['truncation_schemes']+cfg['diagnostic_truncation_schemes']
    pipeline.write_json(state_path, dict(status='DATA_AND_FITS_RETAINED',
        fits=fit_status(pipeline.output(cfg, 17), schemes), source_root=str(source_root)))
    command = [sys.executable, '-u', '-B', str(HERE/'compare_snapshots.py'),
               '--config', str(args.config), '--output', str(Path(cfg['output_root'])/'comparison')]
    if not all((pipeline.output(cfg, n)/'radius_comparison.json').is_file() for n in cfg['snapshots']):
        command.append('--allow-incomplete')
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
